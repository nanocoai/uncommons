/**
 * Parallel, resumable, content-addressed model pack store (Mission 2c.2).
 *
 * Reads the shared pack manifest (schemaVersion 1, written by scripts/pack-inkling-r2.ts): small files plus uniform
 * <= 64 MiB shards, one SHA-256 each. Objects download in a small worker pool, are verified before they are
 * committed, and are stored by digest, so:
 *  - an interrupted download resumes by skipping committed objects, and a dropped connection resumes mid-object
 *    with an HTTP Range request for the remaining bytes;
 *  - a warm reload issues zero object requests (size check only; objects are verified before commit);
 *  - any mirror can serve any object: the digest, not the source, decides validity.
 * Storage is injectable (`ChunkStorage`) so the logic runs under Bun with an in-memory store.
 */

const MAX_SHARD_BYTES = 64 * 1024 * 1024;
const MAX_MANIFEST_BYTES = 16 * 1024 * 1024;
const OPFS_MANIFEST_FILE = "manifest.json";
const HEX64 = /^[a-f0-9]{64}$/;
const TEXT_ENCODER = new TextEncoder();

export interface PackObject {
	/** Path relative to the source base URL, e.g. "shards/shard-0000-<sha12>.bin". */
	file: string;
	bytes: number;
	sha256: string;
}

export interface PackShard extends PackObject {
	index: number;
}

/** Wire format shared with 2c.3/2c.4. Fields this module does not use are passed through untouched. */
export interface PackManifest {
	schemaVersion: 1;
	modelId: string;
	profile: string;
	shardBytes: number;
	files: Record<string, PackObject>;
	shards: PackShard[];
	tensors?: unknown[];
	runtimeConfig?: Record<string, unknown>;
	source?: Record<string, unknown>;
	[extra: string]: unknown;
}

export interface PackSource {
	/** Base URL ending in "/"; the manifest is read from `${base}manifest.json` unless `manifestUrl` is given. */
	base: string;
	manifestUrl?: string;
}

export interface ChunkStorage {
	/** Open one committed file snapshot for bounded recovery after an OPFS write-lock failure. */
	openRecoverySnapshot?(digest: string): Promise<Pick<File, "size" | "slice">>;
	/** Stored byte length of a committed object, or undefined. */
	size(digest: string): Promise<number | undefined>;
	read(digest: string): Promise<Uint8Array>;
	/** Read a bounded region while checking the committed object's complete size on the same snapshot. */
	readRange?(digest: string, expectedBytes: number, offset: number, length: number): Promise<Uint8Array>;
	/** Optional bounded byte-range read from a committed object (avoids loading a full 64 MiB shard). */
	readSlice?(digest: string, offset: number, length: number): Promise<Uint8Array>;
	/** Must commit atomically: a reader never sees a partial object. */
	write(digest: string, bytes: Uint8Array): Promise<void>;
	/** Identity required for manifest persistence and recovery in a profile-specific store. */
	readonly manifestIdentity?: Readonly<Pick<PackManifest, "modelId" | "profile">>;
	/** Read the last verified pack manifest JSON stored for this profile, or undefined. */
	readManifest?(): Promise<Uint8Array | undefined>;
	/** Persist a verified pack manifest JSON atomically for this profile. */
	writeManifest?(bytes: Uint8Array): Promise<void>;
	/** Bytes the storage can still take (for OPFS, the browser's quota minus its usage), or undefined when unknown. */
	freeBytes?(): Promise<number | undefined>;
}

export interface PackProgress {
	bytesLoaded: number;
	totalBytes: number;
	cachedBytes: number;
	networkBytes: number;
	mbPerSec: number;
	etaSec: number;
	/** True when every byte came from the local cache. */
	cached: boolean;
	done: boolean;
}

export interface PackCacheState {
	totalShards: number;
	cachedShards: number;
	totalShardBytes: number;
	cachedShardBytes: number;
	backgroundRunning: boolean;
	backgroundPaused: boolean;
	complete: boolean;
}

export interface BackgroundFillOptions {
	concurrency?: number;
	signal?: AbortSignal;
	onShardCached?: (shardIndex: number, state: PackCacheState) => void;
	onProgress?: (state: PackCacheState) => void;
	onError?: (err: unknown) => void;
}

export interface BackgroundFillHandle {
	readonly done: Promise<PackCacheState>;
	pause(): void;
	resume(): void;
	stop(): void;
	getState(): PackCacheState;
}

export interface HydrateAllOptions {
	/** Max concurrent full-shard downloads (default 4, clamped to [1, 6]). */
	concurrency?: number;
	signal?: AbortSignal;
	onShardCached?: (shardIndex: number, state: PackCacheState) => void;
	onProgress?: (state: PackCacheState) => void;
}

export interface EnsurePackOptions {
	sources: readonly PackSource[];
	storage: ChunkStorage;
	/** Shared content-addressed storage for metadata digests that are not also weight shards. */
	metadataStorage?: ChunkStorage;
	/** Another profile's verified metadata to migrate before it is cleaned up. */
	legacyMetadata?: Pick<ChunkStorage, "size" | "read">;
	/** Serialize metadata migration across documents without holding the lock through weight downloads. */
	withMetadataMigrationLock?: <T>(run: () => Promise<T>) => Promise<T>;
	concurrency?: number;
	/**
	 * Extra attempts per object after a network error, server error or digest mismatch (rotating sources), and extra
	 * rounds for the manifest after a connection drop, stall, 5xx or 429.
	 */
	retries?: number;
	/**
	 * When true (progressive boot), download only `manifest.files` upfront and probe which shards are
	 * already committed in `storage`. Reads over uncached shards use strict HTTP `Range` requests without
	 * committing partial data to `storage`, while `startBackgroundFill()` streams & SHA-256-verifies full
	 * shards into `storage` in the background. Default false.
	 */
	progressive?: boolean;
	fetch?: typeof fetch;
	signal?: AbortSignal;
	onProgress?: (p: PackProgress) => void;
	now?: () => number;
	/**
	 * Abort and retry (resuming with HTTP Range) any request that delivers no bytes for this long; 0 disables.
	 * Without it a connection that stops mid-body leaves the download waiting forever. Default 30 000 ms.
	 */
	stallTimeoutMs?: number;
}

/** Default `stallTimeoutMs`: a pack request that delivers no bytes for this long is aborted and retried. */
export const PACK_STALL_TIMEOUT_MS = 30_000;

/** Resolves after `ms`, or rejects with the signal's reason if it aborts first. */
function delay(ms: number, signal: AbortSignal): Promise<void> {
	return new Promise((resolve, reject) => {
		if (signal.aborted) return reject(signal.reason);
		const onAbort = () => {
			clearTimeout(timer);
			reject(signal.reason);
		};
		const timer = setTimeout(() => {
			signal.removeEventListener("abort", onAbort);
			resolve();
		}, ms);
		signal.addEventListener("abort", onAbort, { once: true });
	});
}

/**
 * Chrome 133 and later reports a site's quota as its usage plus 10 GiB, not the real figure, so free space reads
 * as exactly 10 GiB however much room the disk has. Such a reading cannot rule out a pack larger than 10 GiB.
 */
const CHROME_REPORTED_FREE_BYTES = 10 * 1024 ** 3;
/** Whether the browser's free-space reading `freeBytes` shows that `neededBytes` can't fit. */
function tooFullFor(neededBytes: number, freeBytes: number | undefined): freeBytes is number {
	return freeBytes !== undefined && freeBytes < neededBytes && freeBytes !== CHROME_REPORTED_FREE_BYTES;
}

function errorName(err: unknown): string {
	return typeof (err as { name?: unknown } | null)?.name === "string" ? (err as { name: string }).name : "";
}

function isQuotaExceededError(err: unknown): boolean {
	return errorName(err) === "QuotaExceededError";
}

function isNotFoundError(err: unknown): boolean {
	return errorName(err) === "NotFoundError";
}

function isStaleOpfsFileError(err: unknown): boolean {
	const name = errorName(err);
	return name === "NotFoundError" || name === "NotReadableError";
}

class CachedShardUnavailableError extends Error {
	constructor(
		readonly shardIndex: number,
		cause: unknown,
	) {
		super(cause instanceof Error ? cause.message : String(cause));
		this.name = "CachedShardUnavailableError";
	}
}

/** A pack that can't fit: named like the browser's own quota error, with the sizes in plain words. */
function storageFullError(neededBytes: number, freeBytes: number | undefined): DOMException {
	// "Needs" rounds up and "allows" rounds down, so they never read the same. "Allows" is left out when it isn't
	// smaller: the browser's estimate can claim room that a write then didn't have.
	const size = (n: number, round: (x: number) => number) =>
		n >= 1073741824 ? `${(round((n * 10) / 1073741824) / 10).toFixed(1)} GiB` : `${round(n / 1048576)} MiB`;
	return new DOMException(
		`Not enough disk space for the local model: it needs ${size(neededBytes, Math.ceil)} more` +
			(tooFullFor(neededBytes, freeBytes) ? `, and the browser allows ${size(freeBytes, Math.floor)} more` : "") +
			". Free up disk space, then try again.",
		"QuotaExceededError",
	);
}

/**
 * A signal for one request that also aborts when the response stops delivering bytes for `stallMs` (0 disables).
 * Call `touch()` whenever bytes arrive and `done()` when the request settles.
 */
function stallGuard(outer: AbortSignal | undefined, stallMs: number, url: string) {
	const ctl = new AbortController();
	const onOuter = () => ctl.abort(outer!.reason);
	if (outer?.aborted) ctl.abort(outer.reason);
	else outer?.addEventListener("abort", onOuter, { once: true });
	let timer: ReturnType<typeof setTimeout> | undefined;
	const touch = () => {
		if (stallMs <= 0) return;
		clearTimeout(timer);
		timer = setTimeout(() => ctl.abort(new Error(`No data from ${url} for ${stallMs} ms`)), Math.min(stallMs, 0x7fffffff));
	};
	touch();
	return {
		signal: ctl.signal,
		abort: () => ctl.abort(),
		touch,
		done: () => {
			clearTimeout(timer);
			outer?.removeEventListener("abort", onOuter);
		},
	};
}

/**
 * Drain `body` through `onChunk`, waking promptly on `guard.signal` aborts (stall timeout or caller cancel)
 * and cancelling incomplete streams once without blocking on slow or hanging underlying stream cleanup.
 */
async function readResponseStream(
	body: ReadableStream<Uint8Array>,
	guard: ReturnType<typeof stallGuard>,
	outerSignal: AbortSignal | undefined,
	onChunk: (chunk: Uint8Array) => void,
): Promise<void> {
	if (guard.signal.aborted) {
		void body.cancel().catch(() => {});
		outerSignal?.throwIfAborted();
		throw guard.signal.reason;
	}
	const reader = body.getReader();
	let completed = false;
	let cancelled = false;
	const cancelStream = () => {
		if (cancelled || completed) return;
		cancelled = true;
		void reader.cancel().catch(() => {});
	};
	guard.signal.addEventListener("abort", cancelStream, { once: true });
	try {
		if (guard.signal.aborted) {
			cancelStream();
			outerSignal?.throwIfAborted();
			throw guard.signal.reason;
		}
		for (;;) {
			const { done, value } = await reader.read();
			if (guard.signal.aborted) {
				cancelStream();
				outerSignal?.throwIfAborted();
				throw guard.signal.reason;
			}
			if (done) {
				completed = true;
				break;
			}
			if (value.byteLength > 0) guard.touch();
			onChunk(value);
		}
	} finally {
		guard.signal.removeEventListener("abort", cancelStream);
		cancelStream();
		try {
			reader.releaseLock();
		} catch {
			// Already released or stream errored.
		}
	}
}

export interface OpenPack {
	manifest: PackManifest;
	source: PackSource;
	progress: PackProgress;
	/** Bytes of one of `manifest.files` (by key, e.g. "tokenizer") or a shard (by index). */
	readObject(which: string | number): Promise<Uint8Array>;
	/** Bytes of the virtual shard stream (shard i covers [i*shardBytes, i*shardBytes + bytes)), e.g. a tensor's globalOffset. */
	readGlobal(globalOffset: number, length: number): Promise<Uint8Array>;
	/** Bounded byte-range read (from OPFS if shard is cached, else direct HTTP Range fetch with failover; never writes partial ranges to storage). */
	readTensorSlice?(globalOffset: number, length: number, opts?: { signal?: AbortSignal }): Promise<Uint8Array>;
	/** True iff shard `shardIndex` is verified and committed in `storage`. */
	isShardCached?(shardIndex: number): boolean;
	/** Snapshot of local OPFS shard cache & background fill state. */
	getCacheState?(): PackCacheState;
	/** Start (or return active) pausable background full-shard OPFS filler (full SHA-256 verified before commit). */
	startBackgroundFill?(opts?: BackgroundFillOptions): BackgroundFillHandle;
	/** Foreground parallel full-shard OPFS hydration (ignores background pause, shares in-flight downloads, abort-safe). */
	hydrateAll?(opts?: HydrateAllOptions): Promise<PackCacheState>;
	/** Foreground parallel hydration of a specific subset of shards into OPFS (ignores background pause, shares in-flight downloads, abort-safe). */
	hydrateShards?(shardIndices: readonly number[], opts?: HydrateAllOptions): Promise<PackCacheState>;
}

function checkObject(o: PackObject, what: string, maxBytes: number): void {
	if (!o || typeof o.file !== "string" || !o.file || o.file.startsWith("/") || o.file.split("/").includes("..") || /[?#\\]/.test(o.file)) {
		throw new Error(`Unsafe ${what} path: ${String(o?.file)}`);
	}
	if (!Number.isSafeInteger(o.bytes) || o.bytes <= 0 || o.bytes > maxBytes) throw new RangeError(`Bad byte size for ${what}`);
	if (typeof o.sha256 !== "string" || !HEX64.test(o.sha256)) throw new Error(`Invalid SHA-256 for ${what}`);
}

export function validatePackManifest(m: unknown): PackManifest {
	const x = m as PackManifest;
	if (!x || x.schemaVersion !== 1) throw new Error("Manifest schemaVersion must be 1");
	if (typeof x.modelId !== "string" || !x.modelId || typeof x.profile !== "string" || !x.profile) {
		throw new Error("Manifest needs modelId and profile");
	}
	if (!Number.isSafeInteger(x.shardBytes) || x.shardBytes < 1 || x.shardBytes > MAX_SHARD_BYTES) {
		throw new RangeError("Manifest shardBytes must be between 1 byte and 64 MiB");
	}
	if (!x.files || typeof x.files !== "object" || Array.isArray(x.files) || !Array.isArray(x.shards) || x.shards.length === 0) {
		throw new Error("Manifest needs files and at least one shard");
	}
	const paths = new Set<string>();
	const digestBytes = new Map<string, number>();
	const seenPath = (o: PackObject) => {
		if (paths.has(o.file)) throw new Error(`Duplicate manifest path: ${o.file}`);
		paths.add(o.file);
		const prev = digestBytes.get(o.sha256);
		if (prev !== undefined && prev !== o.bytes) throw new Error(`Conflicting sizes for object ${o.sha256}`);
		digestBytes.set(o.sha256, o.bytes);
	};
	for (const [key, o] of Object.entries(x.files)) {
		checkObject(o, `file ${key}`, MAX_SHARD_BYTES);
		seenPath(o);
	}
	x.shards.forEach((s, i) => {
		if (s?.index !== i) throw new Error(`Shard indexes must run 0..n-1 (got ${String(s?.index)} at ${i})`);
		checkObject(s, `shard ${i}`, x.shardBytes);
		if (i < x.shards.length - 1 && s.bytes !== x.shardBytes) throw new RangeError(`Shard ${i} must be exactly shardBytes`);
		seenPath(s);
	});
	return x;
}

function matchesManifestIdentity(manifest: PackManifest, identity: ChunkStorage["manifestIdentity"]): boolean {
	return !identity || (manifest.modelId === identity.modelId && manifest.profile === identity.profile);
}

/**
 * Try each source's manifest in order; the first valid one wins. Each is revalidated, so a republished pack is picked up.
 * When that request fails (network error, stall, 5xx or 429), the browser's HTTP cache and then (when `storage.readManifest`
 * is provided) the last OPFS-stored manifest for this profile are tried before retrying the network: one dropped request or
 * cleared HTTP cache must not make a fully stored pack unusable.
 * A fresh 4xx other than 429 is final. A cached 4xx cannot rule out recovery on a fresh request.
 * While a source can't be reached (dropped, stalled, 5xx or 429), the sources are asked again after 1, 4 and 16 s. If one
 * still can't after those, the pack may yet be delivered: this throws InklingPackNetworkError, so the caller stops
 * instead of taking another pack.
 */
export async function resolvePackManifest(
	sources: readonly PackSource[],
	opts: {
		fetch?: typeof fetch;
		signal?: AbortSignal;
		stallTimeoutMs?: number;
		retries?: number;
		storage?: Pick<ChunkStorage, "readManifest" | "manifestIdentity">;
	} = {},
): Promise<{ manifest: PackManifest; source: PackSource; fromStorage?: boolean }> {
	if (opts.retries !== undefined && !Number.isFinite(opts.retries)) throw new RangeError("resolvePackManifest retries must be a finite number");
	if (opts.stallTimeoutMs !== undefined && !Number.isFinite(opts.stallTimeoutMs)) throw new RangeError("resolvePackManifest stallTimeoutMs must be a finite number");
	const f = opts.fetch ?? fetch;
	const retries = Math.max(0, opts.retries ?? 3);
	const errors = new Map<string, string>(); // each request's latest failure
	const answered = new Set<PackSource>(); // the server said 4xx (not 429): no cached copy over its answer
	for (let round = 0; ; round++) {
		let busy = false; // a request dropped, stalled, or answered 5xx or 429 in this round
		// Only the first round asks for the cached copy: had the browser one, that round would have used it.
		const modes: readonly ("no-cache" | "force-cache")[] = round === 0 ? ["no-cache", "force-cache"] : ["no-cache"];
		for (const { source, cache } of sources.flatMap((source) => modes.map((cache) => ({ source, cache })))) {
			if (answered.has(source)) continue;
			const url = source.manifestUrl ?? `${source.base}manifest.json`;
			const guard = stallGuard(opts.signal, opts.stallTimeoutMs ?? PACK_STALL_TIMEOUT_MS, url);
			let status = 0;
			try {
				const res = await f(url, { signal: guard.signal, cache });
				status = res.status;
				if (!res.ok) {
					guard.abort();
					void res.body?.cancel().catch(() => {});
					throw new Error(`HTTP ${res.status}`);
				}
				let rawText = "";
				if (res.body) {
					const decoder = new TextDecoder();
					let totalBytes = 0;
					await readResponseStream(res.body, guard, opts.signal, (chunk) => {
						totalBytes += chunk.byteLength;
						if (totalBytes > MAX_MANIFEST_BYTES) {
							throw new Error(`Manifest at ${url} exceeded ${MAX_MANIFEST_BYTES} bytes`);
						}
						rawText += decoder.decode(chunk, { stream: true });
					});
					rawText += decoder.decode();
				} else if (typeof res.text === "function") {
					rawText = await res.text();
					if (guard.signal.aborted) {
						opts.signal?.throwIfAborted();
						throw guard.signal.reason;
					}
					if (TEXT_ENCODER.encode(rawText).byteLength > MAX_MANIFEST_BYTES) {
						throw new Error(`Manifest at ${url} exceeded ${MAX_MANIFEST_BYTES} bytes`);
					}
				} else if (typeof res.json === "function") {
					const parsed = await res.json();
					if (guard.signal.aborted) {
						opts.signal?.throwIfAborted();
						throw guard.signal.reason;
					}
					return { manifest: validatePackManifest(parsed), source };
				}
				return { manifest: validatePackManifest(JSON.parse(rawText)), source };
			} catch (e) {
				opts.signal?.throwIfAborted();
				errors.set(`${url}${cache === "force-cache" ? " (cached copy)" : ""}`, (e as Error).message);
				// For non-OK HTTP responses the loader itself aborts the guard before canceling the body.
				const interrupted = status < 300 && (guard.signal.aborted || e instanceof TypeError);
				if (status >= 500 || status === 429 || interrupted) busy = true;
				else if (status >= 400 && cache === "no-cache") answered.add(source);
			} finally {
				guard.done();
			}
		}
		if (!busy) {
			const message = `No usable pack manifest (${[...errors].map(([request, why]) => `${request}: ${why}`).join("; ")})`;
			throw new Error(message);
		}
		if (round === 0 && sources.length > 0 && opts.storage?.readManifest) {
			opts.signal?.throwIfAborted();
			try {
				const storedBytes = await opts.storage.readManifest();
				opts.signal?.throwIfAborted();
				if (storedBytes && storedBytes.byteLength > MAX_MANIFEST_BYTES) {
					throw new Error(`Stored manifest exceeded ${MAX_MANIFEST_BYTES} bytes`);
				}
				if (storedBytes && storedBytes.byteLength > 0) {
					const manifest = validatePackManifest(JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(storedBytes)));
					if (!matchesManifestIdentity(manifest, opts.storage.manifestIdentity)) {
						throw new Error("Stored manifest identity does not match the OPFS pack profile");
					}
					const fallbackSource = sources.find((s) => !answered.has(s)) ?? sources[0]!;
					return { manifest, source: fallbackSource, fromStorage: true };
				}
			} catch (e) {
				opts.signal?.throwIfAborted();
				errors.set(`opfs://${OPFS_MANIFEST_FILE}`, e instanceof Error ? e.message : String(e));
			}
		}
		const message = `No usable pack manifest (${[...errors].map(([request, why]) => `${request}: ${why}`).join("; ")})`;
		if (round >= retries) throw new InklingPackNetworkError(message);
		await delay(1000 * 4 ** Math.min(round, 2), opts.signal ?? new AbortController().signal);
	}
}

async function matchesVerifiedShard(
	openSnapshot: () => Promise<Pick<File, "size" | "slice">>,
	expected: Uint8Array,
	signal: AbortSignal,
): Promise<boolean> {
	const sliceBytes = 64 * 1024;
	signal.throwIfAborted();
	const file = await openSnapshot();
	signal.throwIfAborted();
	if (file.size !== expected.byteLength) return false;

	for (let offset = 0; offset < expected.byteLength; offset += sliceBytes) {
		const end = Math.min(offset + sliceBytes, expected.byteLength);
		const actual = new Uint8Array(await file.slice(offset, end).arrayBuffer());
		signal.throwIfAborted();
		if (actual.byteLength !== end - offset) return false;

		const expectedOffset = expected.byteOffset + offset;
		let compared = 0;
		if (((expectedOffset | actual.byteOffset) & 3) === 0) {
			const words = actual.byteLength >>> 2;
			const actualWords = new Uint32Array(actual.buffer, actual.byteOffset, words);
			const expectedWords = new Uint32Array(expected.buffer, expectedOffset, words);
			for (let i = 0; i < words; i++) {
				if (actualWords[i] !== expectedWords[i]) return false;
			}
			compared = words * 4;
		}
		for (let i = compared; i < actual.byteLength; i++) {
			if (actual[i] !== expected[offset + i]) return false;
		}
	}
	return true;
}

export async function sha256Hex(bytes: Uint8Array): Promise<string> {
	const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes as Uint8Array<ArrayBuffer>));
	return Array.from(hash, (b) => b.toString(16).padStart(2, "0")).join("");
}

/**
 * Fetch or response-body failure, or no data within the stall limit, while downloading a pack object, before writing it
 * to storage. Also a source that still answers 5xx or 429 for an object, or can't be reached for the manifest, after the
 * retry waits. Either way the pack may yet be delivered: the caller should stop and resume this pack later, not take
 * another one.
 */
export class InklingPackNetworkError extends TypeError {
	override name = "InklingPackNetworkError";
}

/** The source answered 5xx or 429 for a pack object: it may recover, so it gets a wait before it is asked again. */
class PackServerBusyError extends Error {}
class PackObjectMissingError extends Error {}
class RangeServerBusyError extends InklingPackNetworkError {}

/** Fill `buf` from byte `state.got` onward; on failure `state.got` keeps the bytes already received for a Range resume. */
async function fetchInto(
	f: typeof fetch,
	url: string,
	buf: Uint8Array,
	state: { got: number },
	signal: AbortSignal,
	onBytes: (n: number) => void,
	stallMs = PACK_STALL_TIMEOUT_MS,
) {
	const total = buf.byteLength;
	const start = state.got;
	const guard = stallGuard(signal, stallMs, url);
	try {
		const res = await f(url, { headers: { Range: `bytes=${start}-${total - 1}` }, signal: guard.signal });
		const body = res.body;
		const ok = res.status === 200 || (res.status === 206 && res.headers.get("Content-Range") === `bytes ${start}-${total - 1}/${total}`);
		if (!body || !ok) {
			void body?.cancel().catch(() => {});
			const message = `Unexpected response for ${url} from byte ${start} (HTTP ${res.status})`;
			if (res.status >= 500 || res.status === 429) throw new PackServerBusyError(message);
			if (res.status === 404) throw new PackObjectMissingError(message);
			throw new Error(message);
		}
		// A mirror may ignore Range and send the entire object. Replace the partial bytes before hashing.
		if (res.status === 200) state.got = 0;
		await readResponseStream(body, guard, signal, (value) => {
			if (value.byteLength > total - state.got) throw new Error(`Response for ${url} exceeded its size`);
			buf.set(value, state.got);
			state.got += value.byteLength;
			onBytes(value.byteLength);
		});
	} catch (e) {
		signal.throwIfAborted();
		if (guard.signal.aborted || e instanceof TypeError) {
			throw new InklingPackNetworkError(e instanceof Error ? e.message : String(e), { cause: e });
		}
		throw e;
	} finally {
		guard.done();
	}
	if (state.got !== total) throw new InklingPackNetworkError(`Response for ${url} ended at byte ${state.got} of ${total}`);
}

/** Fetch an exact byte range `[from, from + length)` of an object without writing partial bytes to storage. */
async function fetchRangeExact(
	f: typeof fetch,
	url: string,
	totalObjectBytes: number,
	from: number,
	length: number,
	signal?: AbortSignal,
	stallMs = PACK_STALL_TIMEOUT_MS,
): Promise<Uint8Array> {
	if (length === 0) return new Uint8Array(0);
	const end = from + length - 1;
	const guard = stallGuard(signal, stallMs, url);
	const buf = new Uint8Array(length);
	let got = 0;
	try {
		const res = await f(url, { headers: { Range: `bytes=${from}-${end}` }, signal: guard.signal });
		const body = res.body;
		const ok206 = res.status === 206 && res.headers.get("Content-Range") === `bytes ${from}-${end}/${totalObjectBytes}`;
		const ok200 = res.status === 200 && from === 0 && length === totalObjectBytes;
		if (!body || (!ok206 && !ok200)) {
			void body?.cancel().catch(() => {});
			const message = `Unexpected range response for ${url} [${from}-${end}/${totalObjectBytes}] (HTTP ${res.status})`;
			throw res.status >= 500 || res.status === 429 ? new RangeServerBusyError(message) : new Error(message);
		}
		await readResponseStream(body, guard, signal, (value) => {
			if (value.byteLength > length - got) throw new Error(`Range response for ${url} exceeded requested ${length} bytes`);
			buf.set(value, got);
			got += value.byteLength;
		});
	} catch (e) {
		signal?.throwIfAborted();
		if (!(e instanceof InklingPackNetworkError) && (guard.signal.aborted || e instanceof TypeError)) {
			throw new InklingPackNetworkError(e instanceof Error ? e.message : String(e), { cause: e });
		}
		throw e;
	} finally {
		guard.done();
	}
	if (got !== length) throw new InklingPackNetworkError(`Range response for ${url} ended at byte ${got} of ${length}`);
	return buf;
}

/** Resolve the manifest, download missing objects (or only metadata files when `progressive: true`), and return a pack reader. */
export async function ensureInklingPack(opts: EnsurePackOptions): Promise<OpenPack> {
	if (opts.concurrency !== undefined && !Number.isFinite(opts.concurrency)) throw new RangeError("ensureInklingPack concurrency must be a finite number");
	if (opts.retries !== undefined && !Number.isFinite(opts.retries)) throw new RangeError("ensureInklingPack retries must be a finite number");
	if (opts.stallTimeoutMs !== undefined && !Number.isFinite(opts.stallTimeoutMs)) throw new RangeError("ensureInklingPack stallTimeoutMs must be a finite number");
	const f = opts.fetch ?? fetch;
	const now = opts.now ?? (() => performance.now());
	const concurrency = Math.max(1, Math.min(16, opts.concurrency ?? 6));
	const retries = Math.max(0, opts.retries ?? 3);
	const progressive = opts.progressive === true;
	const stallMs = Math.max(0, opts.stallTimeoutMs ?? PACK_STALL_TIMEOUT_MS);
	const { manifest, source, fromStorage } = await resolvePackManifest(opts.sources, {
		fetch: f,
		signal: opts.signal,
		stallTimeoutMs: stallMs,
		retries,
		storage: opts.storage,
	});
	const bases = [source, ...opts.sources.filter((s) => s !== source)].map((s) => s.base);
	const fileObjects: PackObject[] = Object.values(manifest.files);
	const allObjects: PackObject[] = [...fileObjects, ...manifest.shards];
	const metadataStorage = opts.metadataStorage;
	const metadataDigests = new Set(metadataStorage ? fileObjects.map(object => object.sha256) : []);
	for (const shard of manifest.shards) metadataDigests.delete(shard.sha256);
	const storageForDigest = (digest: string): ChunkStorage =>
		metadataStorage && metadataDigests.has(digest) ? metadataStorage : opts.storage;

	const invalidSharedMetadata = new Set<string>();
	const prepareMetadata = async () => {
		if (!metadataStorage) return;
		// Hold at most one metadata object in memory, even when aliases share a digest.
		const seen = new Set<string>();
		for (const object of fileObjects) {
			if (!metadataDigests.has(object.sha256) || seen.has(object.sha256)) continue;
			seen.add(object.sha256);
			opts.signal?.throwIfAborted();
			const readVerified = async (store: Pick<ChunkStorage, "size" | "read">): Promise<Uint8Array | undefined> => {
				try {
					if (await store.size(object.sha256) !== object.bytes) return undefined;
					const candidate = await store.read(object.sha256);
					return await sha256Hex(candidate) === object.sha256 ? candidate : undefined;
				} catch (error) {
					opts.signal?.throwIfAborted();
					if (isNotFoundError(error)) return undefined;
					throw error;
				}
			};
			let sharedSize: number | undefined;
			try {
				sharedSize = await metadataStorage.size(object.sha256);
			} catch (error) {
				opts.signal?.throwIfAborted();
				if (errorName(error) !== "TypeMismatchError") throw error;
				metadataDigests.delete(object.sha256);
				continue;
			}
			if (sharedSize === object.bytes) {
				if (await readVerified(metadataStorage)) continue;
				invalidSharedMetadata.add(object.sha256);
			}
			let existing: Uint8Array | undefined;
			for (const store of [opts.storage, opts.legacyMetadata]) {
				if (!store) continue;
				existing = await readVerified(store);
				if (existing) break;
			}
			if (!existing) continue;
			opts.signal?.throwIfAborted();
			try {
				await metadataStorage.write(object.sha256, existing);
				invalidSharedMetadata.delete(object.sha256);
			} catch (error) {
				opts.signal?.throwIfAborted();
				if (!isQuotaExceededError(error) && errorName(error) !== "NoModificationAllowedError") throw error;
				if (!(await readVerified(opts.storage))) await opts.storage.write(object.sha256, existing);
				metadataDigests.delete(object.sha256);
				invalidSharedMetadata.delete(object.sha256);
			}
		}
	};
	if (metadataStorage) {
		if (opts.withMetadataMigrationLock) await opts.withMetadataMigrationLock(prepareMetadata);
		else await prepareMetadata();
	}

	const totalBytes = allObjects.reduce((s, o) => s + o.bytes, 0);
	const totalShardBytes = manifest.shards.reduce((s, o) => s + o.bytes, 0);
	const t0 = now();
	const p: PackProgress = { bytesLoaded: 0, totalBytes, cachedBytes: 0, networkBytes: 0, mbPerSec: 0, etaSec: 0, cached: true, done: false };
	const report = () => {
		const sec = (now() - t0) / 1000;
		p.mbPerSec = sec > 0 ? p.networkBytes / 1048576 / sec : 0;
		p.etaSec = p.mbPerSec > 0 ? (totalBytes - p.bytesLoaded) / 1048576 / p.mbPerSec : 0;
		p.done = p.bytesLoaded === totalBytes;
		opts.onProgress?.({ ...p });
	};

	// Resume: committed objects (same digest => same bytes) are skipped without any network request.
	// Probe unique digests with bounded parallelism so warm resume checks 140+ shards in ~10 waves instead of serially.
	const cachedShards = new Array<boolean>(manifest.shards.length).fill(false);
	let cachedShardCount = 0;
	let cachedShardBytes = 0;
	const pending: PackObject[] = [];
	const uncachedByDigest = new Map<string, number>();
	const uniqueDigests: string[] = [];
	const seenDigests = new Set<string>();
	for (const o of allObjects) {
		if (!seenDigests.has(o.sha256)) {
			seenDigests.add(o.sha256);
			uniqueDigests.push(o.sha256);
		}
	}
	const probedSizes = new Map<string, number | undefined>();
	const scanConcurrency = Math.min(16, Math.max(1, uniqueDigests.length));
	let scanCursor = 0;
	let scanFailed = false;
	const scanWorker = async () => {
		while (!scanFailed) {
			opts.signal?.throwIfAborted();
			const idx = scanCursor++;
			if (idx >= uniqueDigests.length) return;
			const digest = uniqueDigests[idx]!;
			const sz = invalidSharedMetadata.has(digest) ? undefined : await storageForDigest(digest).size(digest);
			probedSizes.set(digest, sz);
		}
	};
	const scanWorkers = Array.from({ length: scanConcurrency }, scanWorker);
	try {
		await Promise.all(scanWorkers);
	} catch (err) {
		scanFailed = true;
		await Promise.allSettled(scanWorkers);
		throw err;
	}
	opts.signal?.throwIfAborted();
	for (const o of fileObjects) {
		if (probedSizes.get(o.sha256) === o.bytes) {
			p.bytesLoaded += o.bytes;
			p.cachedBytes += o.bytes;
		} else {
			pending.push(o);
			uncachedByDigest.set(o.sha256, o.bytes);
		}
	}
	for (let i = 0; i < manifest.shards.length; i++) {
		const s = manifest.shards[i]!;
		if (probedSizes.get(s.sha256) === s.bytes) {
			cachedShards[i] = true;
			cachedShardCount++;
			cachedShardBytes += s.bytes;
			p.bytesLoaded += s.bytes;
			p.cachedBytes += s.bytes;
		} else {
			p.cached = false;
			uncachedByDigest.set(s.sha256, s.bytes);
			if (!progressive) pending.push(s);
		}
	}
	report();
	opts.signal?.throwIfAborted();

	// Fail in seconds, not gigabytes in, when the rest can't fit: a download that fills the browser's storage also
	// stops the OS from saving its data disk. Objects that share a digest are stored once.
	const freeBytes = async () => await opts.storage.freeBytes?.().catch(() => undefined);
	const remainingUncachedBytes = (minBytes: number) => {
		let sum = 0;
		for (const n of uncachedByDigest.values()) sum += n;
		return Math.max(minBytes, sum);
	};
	const neededBytes = [...new Map(pending.map((o) => [o.sha256, o.bytes])).values()].reduce((s, n) => s + n, 0);
	if (neededBytes > 0) {
		const free = await freeBytes();
		// Chrome's fixed 10 GiB reading lets the download start; a write that runs out of room still stops it.
		if (tooFullFor(neededBytes, free)) throw storageFullError(neededBytes, free);
		opts.signal?.throwIfAborted();
	}

	const downloadFullObject = async (o: PackObject, signal: AbortSignal, onBytes?: (n: number) => void) => {
		let store = storageForDigest(o.sha256);
		const buf = new Uint8Array(o.bytes);
		const state = { got: 0 };
		let last: unknown;
		let verified = false;
		let interrupted: { base: string; error: InklingPackNetworkError } | undefined;
		const busy = new Map<string, PackServerBusyError>(); // sources whose last answer for this object was 5xx or 429
		for (let attempt = 0; attempt <= retries; attempt++) {
			signal.throwIfAborted();
			const base = bases[attempt % bases.length]!;
			const wasBusy = busy.delete(base);
			// A dropped connection (Wi-Fi drop, network switch) fails every request at once with a TypeError. Give it
			// 1, 4, then 16 s to come back before the next try, so a short outage doesn't fail the whole pack within a
			// second. A request the stall limit ended waits the same, and so does a source that answered 5xx or 429
			// before it is asked again; another source is tried at once. Other errors retry at once, as before.
			if (last instanceof TypeError || wasBusy) await delay(1000 * 4 ** Math.min(attempt - 1, 2), signal);
			const url = `${base}${o.file}`;
			try {
				if (!verified) {
					await fetchInto(f, url, buf, state, signal, (n) => onBytes?.(n), stallMs);
					if ((await sha256Hex(buf)) !== o.sha256) {
						state.got = 0; // corrupt bytes: start over (from the next source)
						throw new Error(`SHA-256 mismatch for ${o.file} from ${url}`);
					}
					verified = true;
				}
				signal.throwIfAborted();
				await store.write(o.sha256, buf);
				uncachedByDigest.delete(o.sha256);
				return;
			} catch (e) {
				if (signal.aborted) throw e;
				if (verified && store === metadataStorage && (isQuotaExceededError(e) || errorName(e) === "NoModificationAllowedError")) {
					metadataDigests.delete(o.sha256);
					store = opts.storage;
					try {
						await store.write(o.sha256, buf);
						uncachedByDigest.delete(o.sha256);
						return;
					} catch (fallbackError) {
						e = fallbackError;
					}
				}
				// Retrying can't make room: stop, and say how much is missing.
				if (isQuotaExceededError(e)) {
					throw storageFullError(remainingUncachedBytes(o.bytes), await freeBytes());
				}
				if (verified && errorName(e) === "NoModificationAllowedError" && store.openRecoverySnapshot) {
					const matches = await matchesVerifiedShard(() => store.openRecoverySnapshot!(o.sha256), buf, signal).catch(() => false);
					signal.throwIfAborted();
					if (matches) {
						uncachedByDigest.delete(o.sha256);
						return;
					}
				}
				// A failed attempt can already have filled the buffer. Restart rather
				// than requesting an empty range beyond the object's final byte.
				if (state.got === buf.byteLength) state.got = 0;
				if (e instanceof PackServerBusyError) busy.set(base, e);
				if (e instanceof InklingPackNetworkError) {
					interrupted = { base, error: e };
				} else if (!(e instanceof PackObjectMissingError) || interrupted?.base === base) {
					interrupted = undefined;
				}
				last = e;
			}
		}
		// A source that still answers 5xx or 429 may yet deliver this object: fail like a dropped connection, so the
		// caller resumes this pack instead of taking another one. A 404 or a bad object from every source is not that.
		const [stillBusy] = busy.values();
		if (stillBusy) throw new InklingPackNetworkError(stillBusy.message, { cause: stillBusy });
		// An alternate's 404 does not make the interrupted source permanently unavailable.
		if (last instanceof PackObjectMissingError && interrupted) throw interrupted.error;
		throw last;
	};

	const inner = new AbortController();
	const onAbort = () => inner.abort(opts.signal?.reason);
	opts.signal?.addEventListener("abort", onAbort, { once: true });
	const inflight = new Map<string, Promise<void>>(); // repeated digests share one download

	const pendingFileDigests = new Set(progressive ? pending.map(object => object.sha256) : []);
	const progressiveShardAliases = new Map<string, PackShard[]>();
	for (const shard of manifest.shards) {
		if (!pendingFileDigests.has(shard.sha256)) continue;
		const aliases = progressiveShardAliases.get(shard.sha256);
		if (aliases) aliases.push(shard);
		else progressiveShardAliases.set(shard.sha256, [shard]);
	}
	let next = 0;
	const worker = async () => {
		while (next < pending.length) {
			if (inner.signal.aborted) return;
			const o = pending[next++]!;
			let job = inflight.get(o.sha256);
			if (!job) {
				job = downloadFullObject(o, inner.signal, (n) => (p.networkBytes += n));
				inflight.set(o.sha256, job);
			}
			await job;
			if (inner.signal.aborted) return;
			p.bytesLoaded += o.bytes;
			p.cached = false;
			if ("index" in o && typeof (o as PackShard).index === "number") {
				const idx = (o as PackShard).index;
				if (!cachedShards[idx]) {
					cachedShards[idx] = true;
					cachedShardCount++;
					cachedShardBytes += o.bytes;
				}
			}
			for (const shard of progressiveShardAliases.get(o.sha256) ?? []) {
				if (cachedShards[shard.index] || shard.bytes !== o.bytes) continue;
				cachedShards[shard.index] = true;
				cachedShardCount++;
				cachedShardBytes += shard.bytes;
				p.bytesLoaded += shard.bytes;
			}
			report();
		}
	};
	const workers = Array.from({ length: Math.min(concurrency, pending.length) }, worker);
	try {
		await Promise.all(workers);
	} catch (e) {
		inner.abort(e);
		await Promise.allSettled(workers);
		throw e;
	} finally {
		opts.signal?.removeEventListener("abort", onAbort);
	}
	opts.signal?.throwIfAborted();
	if (!fromStorage && opts.storage.writeManifest && matchesManifestIdentity(manifest, opts.storage.manifestIdentity)) {
		const encodedManifest = TEXT_ENCODER.encode(JSON.stringify(manifest));
		if (encodedManifest.byteLength <= MAX_MANIFEST_BYTES) {
			try {
				let unchanged = false;
				if (opts.storage.readManifest) {
					const prev = await opts.storage.readManifest().catch(() => undefined);
					opts.signal?.throwIfAborted();
					if (prev && prev.byteLength === encodedManifest.byteLength) {
						unchanged = true;
						for (let i = 0; i < prev.byteLength; i++) {
							if (prev[i] !== encodedManifest[i]) {
								unchanged = false;
								break;
							}
						}
					}
				}
				if (!unchanged) {
					opts.signal?.throwIfAborted();
					await opts.storage.writeManifest(encodedManifest);
				}
			} catch {
				opts.signal?.throwIfAborted();
				// Best-effort offline manifest persistence: never fail an online load on quota or write-lock contention.
			}
		}
		opts.signal?.throwIfAborted();
	}

	const readObject = async (which: string | number) => {
		const o =
			typeof which === "number"
				? (Number.isInteger(which) ? manifest.shards[which] : undefined)
				: (Object.hasOwn(manifest.files, which) ? manifest.files[which] : undefined);
		if (!o) throw new Error(`Unknown pack object: ${which}`);
		const verifyMetadata = which === "config" || which === "tokenizer";
		const signal = verifyMetadata ? opts.signal : undefined;
		signal?.throwIfAborted();
		let bytes: Uint8Array | undefined;
		try {
			bytes = await storageForDigest(o.sha256).read(o.sha256);
		} catch (error) {
			signal?.throwIfAborted();
			if (!verifyMetadata || !isNotFoundError(error)) throw error;
		}
		// The cache scan only checks sizes, so verify metadata before parsing it.
		if (!bytes || (verifyMetadata && (await sha256Hex(bytes)) !== o.sha256)) {
			await downloadFullObject(o, signal ?? new AbortController().signal);
			bytes = await storageForDigest(o.sha256).read(o.sha256);
			if ((await sha256Hex(bytes)) !== o.sha256) {
				throw new Error(`Stored object ${o.file} does not match the pack manifest`);
			}
		}
		signal?.throwIfAborted();
		if (bytes.byteLength !== o.bytes) throw new Error(`Stored object ${o.file} has ${bytes.byteLength} bytes, expected ${o.bytes}`);
		return bytes;
	};

	const readShardRangeFromStorageOrNet = async (idx: number, from: number, take: number, signal?: AbortSignal, sources?: number | Map<number, number>): Promise<Uint8Array> => {
		const shard = manifest.shards[idx];
		if (!shard) throw new RangeError(`Unknown shard index: ${idx}`);
		if (from < 0 || take < 0 || from + take > shard.bytes) {
			throw new RangeError(`Shard ${idx} slice [${from}, ${from + take}) out of bounds (${shard.bytes})`);
		}
		if (take === 0) return new Uint8Array(0);
		if (cachedShards[idx]) {
			try {
				if (opts.storage.readRange) {
					const slice = await opts.storage.readRange(shard.sha256, shard.bytes, from, take);
					if (slice.byteLength !== take) {
						throw new Error(`Stored object ${shard.file} returned ${slice.byteLength} bytes, expected range of ${take}`);
					}
					return slice;
				}
				if (opts.storage.readSlice) {
					const storedSize = await opts.storage.size(shard.sha256);
					if (storedSize !== shard.bytes) {
						throw new Error(`Stored object ${shard.file} has ${String(storedSize)} bytes, expected ${shard.bytes}`);
					}
					const slice = await opts.storage.readSlice(shard.sha256, from, take);
					if (slice.byteLength !== take) {
						throw new Error(`Stored slice ${shard.file}[${from}+${take}] returned ${slice.byteLength} bytes`);
					}
					return slice;
				}
				const full = await readObject(idx);
				return full.subarray(from, from + take);
			} catch (err) {
				if (signal?.aborted || bases.length === 0) throw err;
				throw new CachedShardUnavailableError(idx, err);
			}
		}
		const sourceOffset = typeof sources === "number" ? sources : sources?.get(idx) ?? 0;
		let last: unknown;
		const networkFailures = new Map<number, InklingPackNetworkError>();
		for (let attempt = 0; attempt <= retries; attempt++) {
			signal?.throwIfAborted();
			const sourceIdx = (sourceOffset + attempt) % bases.length;
			const hadNetworkFailure = networkFailures.delete(sourceIdx);
			// A busy mirror can cool down while a healthy alternate serves the range.
			// Connection, stall and short-body failures still back off before every retry.
			if (hadNetworkFailure || (last instanceof TypeError && !(last instanceof RangeServerBusyError))) {
				await delay(1000 * 4 ** Math.min(attempt - 1, 2), signal ?? new AbortController().signal);
			}
			const url = `${bases[sourceIdx]}${shard.file}`;
			try {
				const bytes = await fetchRangeExact(f, url, shard.bytes, from, take, signal, stallMs);
				if (typeof sources !== "number") sources?.set(idx, (sourceIdx + 1) % bases.length);
				return bytes;
			} catch (e) {
				if (signal?.aborted) throw e;
				// Any network failure, busy or not, makes the next visit to this mirror wait, even after an alternate fails.
				if (e instanceof InklingPackNetworkError) networkFailures.set(sourceIdx, e);
				last = e;
			}
		}
		// A permanent failure on one mirror does not make another mirror’s outage permanent.
		throw last instanceof InklingPackNetworkError ? last : networkFailures.values().next().value ?? last;
	};

	const streamBytes = (manifest.shards.length - 1) * manifest.shardBytes + manifest.shards.at(-1)!.bytes;
	// Range reads of uncached shards skip the whole-shard hash, so check them against the manifest's per-tensor
	// sha256 (and optional per-expert `expertSha256` / per-chunk `chunkSha256`) whenever a read covers exactly one hashed range.
	// Hashed ranges at the finest granularity the manifest gives (per expert slice, per chunk, else whole tensor),
	// sorted and non-overlapping, so a read of any shape is checked against every hashed range it touches.
	type HashedRange = { start: number; end: number; sha256: string };
	let hashedRanges: HashedRange[] | null = null;
	const getHashedRanges = (): HashedRange[] => {
		if (hashedRanges) return hashedRanges;
		const all: HashedRange[] = [];
		for (const raw of manifest.tensors ?? []) {
			const t = raw as { globalOffset?: unknown; bytes?: unknown; sha256?: unknown; expertSha256?: unknown; chunkSha256?: unknown; chunkBytes?: unknown } | null;
			if (!t || !Number.isSafeInteger(t.globalOffset) || !Number.isSafeInteger(t.bytes) || (t.bytes as number) <= 0) continue;
			const off = t.globalOffset as number;
			const bytes = t.bytes as number;
			const sub: HashedRange[] = [];
			const add = (from: number, len: number, h: unknown) => {
				if (typeof h === "string" && HEX64.test(h)) sub.push({ start: off + from, end: off + from + len, sha256: h });
			};
			if (Array.isArray(t.expertSha256) && t.expertSha256.length > 0 && bytes % t.expertSha256.length === 0) {
				const per = bytes / t.expertSha256.length;
				t.expertSha256.forEach((h, e) => add(e * per, per, h));
			} else if (Array.isArray(t.chunkSha256) && Number.isSafeInteger(t.chunkBytes) && (t.chunkBytes as number) > 0) {
				const cb = t.chunkBytes as number;
				t.chunkSha256.forEach((h, i) => {
					if (i * cb < bytes) add(i * cb, Math.min(cb, bytes - i * cb), h);
				});
			}
			if (sub.length > 0) all.push(...sub);
			else if (typeof t.sha256 === "string" && HEX64.test(t.sha256)) all.push({ start: off, end: off + bytes, sha256: t.sha256 });
		}
		all.sort((a, b) => a.start - b.start);
		hashedRanges = [];
		let lastEnd = -1;
		for (const r of all) {
			if (r.start < lastEnd) continue; // overlapping entries in a malformed manifest: keep the first
			hashedRanges.push(r);
			lastEnd = r.end;
		}
		return hashedRanges;
	};
	const rangesTouching = (from: number, to: number): HashedRange[] => {
		const rs = getHashedRanges();
		let lo = 0;
		let hi = rs.length;
		while (lo < hi) {
			const mid = (lo + hi) >> 1;
			if (rs[mid]!.end <= from) lo = mid + 1;
			else hi = mid;
		}
		const out: HashedRange[] = [];
		for (let i = lo; i < rs.length && rs[i]!.start < to; i++) out.push(rs[i]!);
		return out;
	};
	// A read that cuts into a hashed range (e.g. the loader's 8 MiB halves of a 16 MiB chunk) is widened to cover it.
	const WIDEN_MAX_BYTES = 32 * 1024 * 1024;
	// Bounded cache of verified widened reads (<= 32 MiB total) plus in-flight deduplication so concurrent readers
	// hitting halves of the same 16 MiB chunk share one network fetch and one SHA-256 verification.
	const VERIFIED_WINDOW_CACHE_MAX_BYTES = 32 * 1024 * 1024;
	const verifiedWindows: Array<{ start: number; data: Uint8Array }> = [];
	let verifiedWindowBytes = 0;
	const cacheVerifiedWindow = (start: number, data: Uint8Array): void => {
		if (data.byteLength === 0 || data.byteLength > VERIFIED_WINDOW_CACHE_MAX_BYTES) return;
		for (let i = verifiedWindows.length - 1; i >= 0; i--) {
			const w = verifiedWindows[i]!;
			if (w.start === start && w.data.byteLength === data.byteLength) {
				verifiedWindows.splice(i, 1);
				verifiedWindowBytes -= w.data.byteLength;
			}
		}
		verifiedWindows.push({ start, data });
		verifiedWindowBytes += data.byteLength;
		while (verifiedWindowBytes > VERIFIED_WINDOW_CACHE_MAX_BYTES && verifiedWindows.length > 1) {
			const evicted = verifiedWindows.shift()!;
			verifiedWindowBytes -= evicted.data.byteLength;
		}
		if (verifiedWindowBytes > VERIFIED_WINDOW_CACHE_MAX_BYTES) {
			verifiedWindows.length = 0;
			verifiedWindowBytes = 0;
		}
	};
	const lookupVerifiedWindow = (globalOffset: number, end: number): Uint8Array | null => {
		for (let i = verifiedWindows.length - 1; i >= 0; i--) {
			const w = verifiedWindows[i]!;
			if (globalOffset >= w.start && end <= w.start + w.data.byteLength) {
				if (i !== verifiedWindows.length - 1) {
					verifiedWindows.splice(i, 1);
					verifiedWindows.push(w);
				}
				return w.data.slice(globalOffset - w.start, end - w.start);
			}
		}
		return null;
	};
	interface SharedWidenedRead {
		promise: Promise<Uint8Array>;
		abort: AbortController;
		waiters: number;
		done: boolean;
	}
	const inflightWidened = new Map<string, SharedWidenedRead>();
	const waitForWidenedRead = async (key: string, job: SharedWidenedRead, signal?: AbortSignal): Promise<Uint8Array> => {
		job.waiters++;
		let onWaitAbort: (() => void) | undefined;
		try {
			if (signal) {
				return await new Promise<Uint8Array>((resolve, reject) => {
					job.promise.then(resolve, reject);
					if (signal.aborted) {
						reject(signal.reason);
						return;
					}
					onWaitAbort = () => reject(signal.reason);
					signal.addEventListener("abort", onWaitAbort, { once: true });
				});
			}
			return await job.promise;
		} finally {
			if (onWaitAbort) signal!.removeEventListener("abort", onWaitAbort);
			job.waiters--;
			if (job.waiters === 0 && !job.done) {
				job.abort.abort();
				if (inflightWidened.get(key) === job) inflightWidened.delete(key);
			}
		}
	};

	const checkTensorRange = (globalOffset: number, length: number): void => {
		if (!Number.isSafeInteger(globalOffset) || !Number.isSafeInteger(length) || globalOffset < 0 || length < 0 || globalOffset + length > streamBytes) {
			throw new RangeError(`Range ${globalOffset}+${length} is outside the ${streamBytes}-byte shard stream`);
		}
	};

	const readTensorSlice = async (globalOffset: number, length: number, sliceOpts?: { signal?: AbortSignal }): Promise<Uint8Array> => {
		const requestSignal = sliceOpts?.signal;
		const signal = opts.signal && requestSignal && opts.signal !== requestSignal
			? AbortSignal.any([opts.signal, requestSignal])
			: opts.signal ?? requestSignal;
		signal?.throwIfAborted();
		const readWithSignal = async (offset: number, count: number, readSig?: AbortSignal, sources?: number | Map<number, number>) => {
			const bytes = await readTensorSliceUnchecked(offset, count, { signal: readSig, sources });
			readSig?.throwIfAborted();
			return bytes;
		};
		checkTensorRange(globalOffset, length);
		if (length === 0) return readWithSignal(globalOffset, length, signal);
		const end = globalOffset + length;
		const cached = lookupVerifiedWindow(globalOffset, end);
		if (cached) return cached;
		// Shards already committed to storage were verified whole; only network-served bytes need range hashes.
		const firstIdx = Math.floor(globalOffset / manifest.shardBytes);
		const lastIdx = Math.floor((end - 1) / manifest.shardBytes);
		const invalidatedShards = new Set<number>();
		for (;;) {
			try {
				let fromNetwork = false;
				for (let i = firstIdx; i <= lastIdx && i < cachedShards.length; i++) if (!cachedShards[i]) fromNetwork = true;
				const checks = fromNetwork
					? rangesTouching(globalOffset, end).filter((r) => (r.start >= globalOffset && r.end <= end) || r.end - r.start <= WIDEN_MAX_BYTES)
					: [];
				if (checks.length === 0) return await readWithSignal(globalOffset, length, signal);
				const readStart = Math.min(globalOffset, checks[0]!.start);
				const readEnd = Math.max(end, checks[checks.length - 1]!.end);
				const widened = readStart !== globalOffset || readEnd !== end;
				// A widened response can also include unverified prefixes, suffixes, or gaps.
				// Share and cache it only when the digests cover every byte in [readStart, readEnd).
				const fullyVerified =
					checks[0]!.start === readStart &&
					checks.at(-1)!.end === readEnd &&
					checks.every((range, i) => i === 0 || checks[i - 1]!.end === range.start);
				// With two mirrors, independent cursors can alternate out of phase after a transient shard failure.
				// Keep one retry start for the full cross-shard window (including any digest widening).
				const sharedStart = bases.length === 2 &&
					Math.floor(readStart / manifest.shardBytes) !== Math.floor((readEnd - 1) / manifest.shardBytes);
				const fetchAndVerify = async (readSig?: AbortSignal): Promise<Uint8Array> => {
					const nextSources = !sharedStart && bases.length > 1 && retries > 0 ? new Map<number, number>() : undefined;
					for (let attempt = 0; ; attempt++) {
						const buf = await readWithSignal(readStart, readEnd - readStart, readSig, sharedStart ? attempt : nextSources);
						let bad: HashedRange | null = null;
						for (const r of checks) {
							if ((await sha256Hex(buf.subarray(r.start - readStart, r.end - readStart))) !== r.sha256) {
								bad = r;
								break;
							}
						}
						readSig?.throwIfAborted();
						if (!bad) return buf;
						if (attempt >= retries) {
							throw new Error(`Integrity check failed for range ${bad.start}+${bad.end - bad.start}: SHA-256 does not match the pack manifest`);
						}
					}
				};
				if (widened && fullyVerified) {
					const key = `${readStart}:${readEnd}`;
					let job = inflightWidened.get(key);
					if (!job) {
						const jobAbort = new AbortController();
						const jobSignal = opts.signal ? AbortSignal.any([opts.signal, jobAbort.signal]) : jobAbort.signal;
						const created: SharedWidenedRead = {
							promise: Promise.resolve(new Uint8Array(0)),
							abort: jobAbort,
							waiters: 0,
							done: false,
						};
						created.promise = fetchAndVerify(jobSignal)
							.then((buf) => {
								cacheVerifiedWindow(readStart, buf);
								return buf;
							})
							.finally(() => {
								created.done = true;
								if (inflightWidened.get(key) === created) inflightWidened.delete(key);
							});
						created.promise.catch(() => {});
						inflightWidened.set(key, created);
						job = created;
					}
					const buf = await waitForWidenedRead(key, job, signal);
					return buf.slice(globalOffset - readStart, end - readStart);
				}
				const buf = await fetchAndVerify(signal);
				if (!widened) return buf;
				return buf.slice(globalOffset - readStart, end - readStart);
			} catch (err) {
				if (err instanceof CachedShardUnavailableError && !invalidatedShards.has(err.shardIndex) && !signal?.aborted) {
					invalidatedShards.add(err.shardIndex);
					invalidateCachedShard(err.shardIndex);
					continue;
				}
				throw err;
			}
		}
	};

	const readTensorSliceUnchecked = async (globalOffset: number, length: number, sliceOpts?: { signal?: AbortSignal; sources?: number | Map<number, number> }): Promise<Uint8Array> => {
		checkTensorRange(globalOffset, length);
		sliceOpts?.signal?.throwIfAborted();
		if (length === 0) return new Uint8Array(0);
		const firstIdx = Math.floor(globalOffset / manifest.shardBytes);
		const lastIdx = Math.floor((globalOffset + length - 1) / manifest.shardBytes);
		if (firstIdx === lastIdx) {
			const from = globalOffset - firstIdx * manifest.shardBytes;
			return await readShardRangeFromStorageOrNet(firstIdx, from, length, sliceOpts?.signal, sliceOpts?.sources);
		}
		const segments: Array<{ idx: number; from: number; take: number; dstOffset: number }> = [];
		let allCached = true;
		for (let pos = globalOffset; pos < globalOffset + length; ) {
			const idx = Math.floor(pos / manifest.shardBytes);
			const from = pos - idx * manifest.shardBytes;
			const shardEnd = idx * manifest.shardBytes + manifest.shards[idx]!.bytes;
			const take = Math.min(shardEnd - pos, globalOffset + length - pos);
			if (!cachedShards[idx]) allCached = false;
			segments.push({ idx, from, take, dstOffset: pos - globalOffset });
			pos += take;
		}
		const out = new Uint8Array(length);
		if (allCached) {
			// Read cached cross-shard segments with bounded parallelism and copy straight into `out` to bound peak RAM.
			const readConc = Math.min(4, segments.length);
			let cursor = 0;
			let failed = false;
			const workers = Array.from({ length: readConc }, async () => {
				while (!failed) {
					sliceOpts?.signal?.throwIfAborted();
					const pos = cursor++;
					if (pos >= segments.length) return;
					const seg = segments[pos]!;
					const chunk = await readShardRangeFromStorageOrNet(seg.idx, seg.from, seg.take, sliceOpts?.signal);
					out.set(chunk, seg.dstOffset);
				}
			});
			try {
				await Promise.all(workers);
			} catch (err) {
				failed = true;
				await Promise.allSettled(workers);
				throw err;
			}
			return out;
		}
		for (const seg of segments) {
			const chunk = await readShardRangeFromStorageOrNet(seg.idx, seg.from, seg.take, sliceOpts?.signal, sliceOpts?.sources);
			out.set(chunk, seg.dstOffset);
		}
		return out;
	};

	let bgRunning = false;
	let bgPauseCount = 0;
	let bgHandle: BackgroundFillHandle | null = null;
	const bgResumeWaiters: Array<() => void> = [];
	const bgShardListeners = new Set<(shardIndex: number, state: PackCacheState) => void>();
	const bgProgressListeners = new Set<(state: PackCacheState) => void>();
	const bgErrorListeners = new Set<(err: unknown) => void>();
	const hydrateShardListeners = new Set<(shardIndex: number, state: PackCacheState) => void>();
	const hydrateProgressListeners = new Set<(state: PackCacheState) => void>();

	interface SharedShardDownload {
		promise: Promise<void>;
		abort: AbortController;
		waiters: number;
		done: boolean;
	}
	const shardInflight = new Map<string, SharedShardDownload>();

	const getCacheState = (): PackCacheState => ({
		totalShards: manifest.shards.length,
		cachedShards: cachedShardCount,
		totalShardBytes,
		cachedShardBytes,
		backgroundRunning: bgRunning,
		backgroundPaused: bgPauseCount > 0,
		complete: cachedShardCount === manifest.shards.length,
	});

	const commitVerifiedShard = (sha256: string): void => {
		const newlyCached: number[] = [];
		for (let j = 0; j < manifest.shards.length; j++) {
			if (!cachedShards[j] && manifest.shards[j]!.sha256 === sha256) {
				cachedShards[j] = true;
				cachedShardCount++;
				cachedShardBytes += manifest.shards[j]!.bytes;
				p.bytesLoaded += manifest.shards[j]!.bytes;
				p.cached = false;
				newlyCached.push(j);
			}
		}
		if (newlyCached.length === 0) return;
		const state = getCacheState();
		for (const j of newlyCached) {
			for (const fn of bgShardListeners) fn(j, state);
			for (const fn of hydrateShardListeners) fn(j, state);
		}
		for (const fn of bgProgressListeners) fn(state);
		for (const fn of hydrateProgressListeners) fn(state);
	};

	const invalidateCachedShard = (idx: number): void => {
		const shard = manifest.shards[idx];
		if (!shard) return;
		let changed = false;
		for (let j = 0; j < manifest.shards.length; j++) {
			if (cachedShards[j] && manifest.shards[j]!.sha256 === shard.sha256) {
				cachedShards[j] = false;
				cachedShardCount = Math.max(0, cachedShardCount - 1);
				cachedShardBytes = Math.max(0, cachedShardBytes - manifest.shards[j]!.bytes);
				p.bytesLoaded = Math.max(0, p.bytesLoaded - manifest.shards[j]!.bytes);
				p.cached = false;
				uncachedByDigest.set(manifest.shards[j]!.sha256, manifest.shards[j]!.bytes);
				changed = true;
			}
		}
		if (!changed) return;
		const state = getCacheState();
		for (const fn of bgProgressListeners) fn(state);
		for (const fn of hydrateProgressListeners) fn(state);
	};

	const waitForShardDownload = async (sha256: string, job: SharedShardDownload, signal?: AbortSignal): Promise<void> => {
		job.waiters++;
		let onWaitAbort: (() => void) | undefined;
		try {
			if (signal) {
				await new Promise<void>((resolve, reject) => {
					job.promise.then(resolve, reject);
					if (signal.aborted) {
						reject(signal.reason);
						return;
					}
					onWaitAbort = () => reject(signal.reason);
					signal.addEventListener("abort", onWaitAbort, { once: true });
				});
			} else {
				await job.promise;
			}
		} finally {
			if (onWaitAbort) signal!.removeEventListener("abort", onWaitAbort);
			job.waiters--;
			if (job.waiters === 0 && !job.done) {
				job.abort.abort();
				if (shardInflight.get(sha256) === job) shardInflight.delete(sha256);
			}
		}
	};

	const downloadShardShared = async (shard: PackShard, signal?: AbortSignal): Promise<void> => {
		signal?.throwIfAborted();
		opts.signal?.throwIfAborted();
		if (cachedShards[shard.index]) return;
		let job = shardInflight.get(shard.sha256);
		if (!job) {
			const jobAbort = new AbortController();
			const readSignal = opts.signal ? AbortSignal.any([opts.signal, jobAbort.signal]) : jobAbort.signal;
			const created: SharedShardDownload = {
				promise: Promise.resolve(),
				abort: jobAbort,
				waiters: 0,
				done: false,
			};
			created.promise = downloadFullObject(shard, readSignal, (n) => (p.networkBytes += n))
				.then(() => {
					commitVerifiedShard(shard.sha256);
				})
				.finally(() => {
					created.done = true;
					if (shardInflight.get(shard.sha256) === created) shardInflight.delete(shard.sha256);
				});
			// Prevent unhandled rejection when all waiters detach and abort the shared download.
			created.promise.catch(() => {});
			shardInflight.set(shard.sha256, created);
			job = created;
		}
		await waitForShardDownload(shard.sha256, job, signal);
	};

	const wakeBgWaiters = () => {
		while (bgResumeWaiters.length > 0) {
			bgResumeWaiters.shift()!();
		}
	};

	const waitIfPaused = async (signal: AbortSignal): Promise<void> => {
		while (bgPauseCount > 0 && !signal.aborted) {
			await new Promise<void>((resolve) => {
				bgResumeWaiters.push(resolve);
			});
		}
	};

	const missingShardBytes = (indices: readonly number[]): number => {
		const unique = new Map<string, number>();
		for (const idx of indices) {
			const s = manifest.shards[idx]!;
			if (!cachedShards[idx] && !unique.has(s.sha256)) unique.set(s.sha256, s.bytes);
		}
		let sum = 0;
		for (const n of unique.values()) sum += n;
		return sum;
	};

	const startBackgroundFill = (fillOpts: BackgroundFillOptions = {}): BackgroundFillHandle => {
		if (fillOpts.concurrency !== undefined && !Number.isFinite(fillOpts.concurrency)) {
			throw new RangeError("startBackgroundFill concurrency must be a finite number");
		}
		// An observer failure goes to that caller's onError; it must not reject the shared shard job.
		const local = <A extends unknown[]>(fn: ((...args: A) => void) | undefined) => fn && ((...args: A) => {
			try { fn(...args); } catch (error) { try { fillOpts.onError?.(error); } catch {} }
		});
		const onShardCached = local(fillOpts.onShardCached);
		const onProgress = local(fillOpts.onProgress);
		if (opts.signal?.aborted || fillOpts.signal?.aborted) {
			const snap = getCacheState();
			onProgress?.(snap);
			return { done: Promise.resolve(snap), pause: () => {}, resume: () => {}, stop: () => {}, getState: getCacheState };
		}
		const missingIndices: number[] = [];
		if (!bgHandle) {
			for (let i = 0; i < manifest.shards.length; i++) {
				if (!cachedShards[i]) missingIndices.push(i);
			}
			if (missingIndices.length === 0) {
				const snap = getCacheState();
				onProgress?.(snap);
				return { done: Promise.resolve(snap), pause: () => {}, resume: () => {}, stop: () => {}, getState: getCacheState };
			}
		}

		if (onShardCached) bgShardListeners.add(onShardCached);
		if (onProgress) bgProgressListeners.add(onProgress);
		if (fillOpts.onError) bgErrorListeners.add(fillOpts.onError);
		if (bgHandle) {
			if (fillOpts.signal) {
				const detach = () => {
					if (onShardCached) bgShardListeners.delete(onShardCached);
					if (onProgress) bgProgressListeners.delete(onProgress);
					if (fillOpts.onError) bgErrorListeners.delete(fillOpts.onError);
				};
				fillOpts.signal.addEventListener("abort", detach, { once: true });
				void bgHandle.done.finally(() => fillOpts.signal!.removeEventListener("abort", detach));
			}
			onProgress?.(getCacheState());
			return bgHandle;
		}

		const bgConc = Math.max(1, Math.min(6, fillOpts.concurrency ?? 2));
		const ctrl = new AbortController();
		const signals = [ctrl.signal];
		if (opts.signal) signals.push(opts.signal);
		if (fillOpts.signal) signals.push(fillOpts.signal);
		const signal = AbortSignal.any(signals);
		signal.addEventListener("abort", wakeBgWaiters, { once: true });
		bgRunning = true;
		let cursor = 0;
		let quotaStopped = false;
		const notifyBgError = (err: unknown) => {
			for (const fn of bgErrorListeners) {
				try { fn(err); } catch {}
			}
		};

		const bgWorker = async () => {
			while (!signal.aborted) {
				await waitIfPaused(signal);
				if (signal.aborted) return;
				const pos = cursor++;
				if (pos >= missingIndices.length) return;
				const idx = missingIndices[pos]!;
				if (cachedShards[idx]) continue;
				const shard = manifest.shards[idx]!;
				try {
					await downloadShardShared(shard, signal);
				} catch (err) {
					if (signal.aborted) return;
					// Storage full cannot be solved by trying the next shard: stop all background workers at once.
					if (isQuotaExceededError(err)) {
						if (!quotaStopped) {
							quotaStopped = true;
							notifyBgError(err);
							ctrl.abort(err);
						}
						return;
					}
					// A listener failure must not stop other listeners or abandon the remaining shards.
					notifyBgError(err);
					continue;
				}
			}
		};

		const runBgFill = async () => {
			const free = await freeBytes();
			if (signal.aborted) return;
			const needed = missingShardBytes(missingIndices);
			if (tooFullFor(needed, free)) {
				const err = storageFullError(needed, free);
				quotaStopped = true;
				notifyBgError(err);
				ctrl.abort(err);
				return;
			}
			await Promise.all(Array.from({ length: Math.min(bgConc, missingIndices.length) }, bgWorker));
		};

		const done = runBgFill().finally(() => {
			bgRunning = false;
			bgPauseCount = 0;
			bgHandle = null;
			signal.removeEventListener("abort", wakeBgWaiters);
			const finalState = getCacheState();
			const finalProgressListeners = [...bgProgressListeners];
			bgShardListeners.clear();
			bgProgressListeners.clear();
			bgErrorListeners.clear();
			for (const fn of finalProgressListeners) fn(finalState);
		}).then(() => getCacheState());

		const handle: BackgroundFillHandle = {
			done,
			pause: () => {
				if (bgHandle === handle) bgPauseCount++;
			},
			resume: () => {
				if (bgHandle !== handle) return;
				bgPauseCount = Math.max(0, bgPauseCount - 1);
				if (bgPauseCount === 0) wakeBgWaiters();
			},
			stop: () => ctrl.abort(),
			getState: getCacheState,
		};
		bgHandle = handle;
		for (const fn of bgProgressListeners) fn(getCacheState());
		return handle;
	};

	const hydrateShardIndices = async (targetIndices: readonly number[], hydrateOpts: HydrateAllOptions = {}): Promise<PackCacheState> => {
		if (hydrateOpts.concurrency !== undefined && !Number.isFinite(hydrateOpts.concurrency)) throw new RangeError("hydrateAll concurrency must be a finite number");
		hydrateOpts.signal?.throwIfAborted();
		opts.signal?.throwIfAborted();
		const seen = new Set<number>();
		const missingIndices: number[] = [];
		for (const idx of targetIndices) {
			if (!Number.isInteger(idx) || idx < 0 || idx >= manifest.shards.length) {
				throw new RangeError(`Shard index ${idx} out of bounds [0, ${manifest.shards.length})`);
			}
			if (seen.has(idx)) continue;
			seen.add(idx);
			if (!cachedShards[idx]) missingIndices.push(idx);
		}
		if (missingIndices.length === 0) {
			const snap = getCacheState();
			hydrateOpts.onProgress?.(snap);
			return snap;
		}
		const free = await freeBytes();
		hydrateOpts.signal?.throwIfAborted();
		opts.signal?.throwIfAborted();
		// Another fill may have committed shards while the quota estimate was pending.
		const needed = missingShardBytes(missingIndices);
		if (tooFullFor(needed, free)) throw storageFullError(needed, free);

		const conc = Math.max(1, Math.min(6, hydrateOpts.concurrency ?? 6));
		const failAbort = new AbortController();
		const signals: AbortSignal[] = [failAbort.signal];
		if (opts.signal) signals.push(opts.signal);
		if (hydrateOpts.signal) signals.push(hydrateOpts.signal);
		const workerSignal = AbortSignal.any(signals);

		// Keep a separate registration for each caller, even when callbacks are shared.
		// A caller's observer failure must not reject another caller's shared shard job.
		const local = <A extends unknown[]>(fn: ((...args: A) => void) | undefined) => fn && ((...args: A) => {
			if (workerSignal.aborted) return;
			try { fn(...args); } catch (error) { failAbort.abort(error); }
		});
		const onShardCached = local(hydrateOpts.onShardCached);
		const onProgress = local(hydrateOpts.onProgress);
		if (onShardCached) hydrateShardListeners.add(onShardCached);
		if (onProgress) hydrateProgressListeners.add(onProgress);
		let cursor = 0;

		const hWorker = async () => {
			while (!workerSignal.aborted) {
				const pos = cursor++;
				if (pos >= missingIndices.length) return;
				const idx = missingIndices[pos]!;
				if (cachedShards[idx]) continue;
				const shard = manifest.shards[idx]!;
				await downloadShardShared(shard, workerSignal);
			}
		};

		const workers = Array.from({ length: Math.min(conc, missingIndices.length) }, hWorker);
		try {
			await Promise.all(workers);
			workerSignal.throwIfAborted();
			const snap = getCacheState();
			hydrateOpts.onProgress?.(snap);
			return snap;
		} catch (err) {
			failAbort.abort(err);
			await Promise.allSettled(workers);
			throw err;
		} finally {
			if (onShardCached) hydrateShardListeners.delete(onShardCached);
			if (onProgress) hydrateProgressListeners.delete(onProgress);
		}
	};

	const hydrateAll = (hydrateOpts: HydrateAllOptions = {}): Promise<PackCacheState> => {
		const allIndices = Array.from({ length: manifest.shards.length }, (_, i) => i);
		return hydrateShardIndices(allIndices, hydrateOpts);
	};

	const hydrateShards = (shardIndices: readonly number[], hydrateOpts: HydrateAllOptions = {}): Promise<PackCacheState> =>
		hydrateShardIndices(shardIndices, hydrateOpts);

	return {
		manifest,
		source,
		progress: { ...p },
		readObject,
		readGlobal: (globalOffset, length) => readTensorSlice(globalOffset, length),
		readTensorSlice,
		isShardCached: (shardIndex) => cachedShards[shardIndex] === true,
		getCacheState,
		startBackgroundFill,
		hydrateAll,
		hydrateShards,
	};
}

function assertOpfsSegment(name: string): void {
	if (!/^[A-Za-z0-9._-]+$/.test(name) || name === "." || name === "..") {
		throw new Error(`Unsafe OPFS path segment: ${name}`);
	}
}

const heldOpfsPackLocks = new WeakMap<LockManager, Map<string, Promise<void>>>();

function opfsPackLockName(model: string, profile: string): string {
	return `inkling-opfs-pack:${model}:${profile}`;
}

async function holdSharedOpfsPackLock(model: string, profile: string, locksOverride?: LockManager): Promise<void> {
	const locks = locksOverride ?? (typeof navigator !== "undefined" ? navigator.locks : undefined);
	if (!locks || typeof locks.request !== "function") return;
	const name = opfsPackLockName(model, profile);
	let held = heldOpfsPackLocks.get(locks);
	if (!held) {
		held = new Map<string, Promise<void>>();
		heldOpfsPackLocks.set(locks, held);
	}
	const existing = held.get(name);
	if (existing) return existing;
	let settled = false;
	let resolvePending!: () => void;
	const pending = new Promise<void>((resolve) => {
		resolvePending = resolve;
	});
	const done = (acquired: boolean) => {
		if (settled) return;
		settled = true;
		if (!acquired && held!.get(name) === pending) held!.delete(name);
		resolvePending();
	};
	held.set(name, pending);
	try {
		void locks
			.request(name, { mode: "shared" }, () => {
				done(true);
				// Hold shared lock for this document's lifetime so no sibling tab deletes
				// this pack while this document is still reading OPFS handles from it.
				return new Promise<void>(() => {});
			})
			.catch(() => done(false));
	} catch {
		done(false);
	}
	return pending;
}

export type RemoveOpfsPackResult = {
	removed: boolean;
	reason?: "not-found" | "in-use" | "lock-error";
};

/**
 * Remove a cached pack profile directory (`models/<model>/<profile>`) from OPFS.
 * Acquires an exclusive `ifAvailable` Web Lock first so it never deletes a pack currently
 * open in this or another tab; a tab opening the pack mid-delete waits until removal ends.
 */
export async function removeOpfsPackProfile(
	model: string,
	profile: string,
	root?: FileSystemDirectoryHandle,
	opts?: { locks?: LockManager },
): Promise<RemoveOpfsPackResult> {
	assertOpfsSegment(model);
	assertOpfsSegment(profile);
	const doDelete = async (): Promise<RemoveOpfsPackResult> => {
		const base = root ?? (await navigator.storage.getDirectory());
		let modelDir: FileSystemDirectoryHandle;
		try {
			const modelsDir = await base.getDirectoryHandle("models", { create: false });
			modelDir = await modelsDir.getDirectoryHandle(model, { create: false });
		} catch (e) {
			if (isNotFoundError(e)) {
				return { removed: false, reason: "not-found" };
			}
			throw e;
		}
		try {
			await modelDir.removeEntry(profile, { recursive: true });
			return { removed: true };
		} catch (e) {
			if (isNotFoundError(e)) {
				return { removed: false, reason: "not-found" };
			}
			throw e;
		}
	};

	const locks = opts?.locks ?? (!root && typeof navigator !== "undefined" ? navigator.locks : undefined);
	if (!locks || typeof locks.request !== "function") {
		return doDelete();
	}
	try {
		return await locks.request(
			opfsPackLockName(model, profile),
			{ mode: "exclusive", ifAvailable: true },
			async (lock) => {
				if (!lock) return { removed: false, reason: "in-use" };
				return doDelete();
			},
		);
	} catch {
		return { removed: false, reason: "lock-error" };
	}
}

/** OPFS-backed object store under `models/<model>/<profile>/chunks/` (createWritable commits atomically on close). */
export async function openOpfsChunkStorage(
	model: string,
	profile: string,
	root?: FileSystemDirectoryHandle,
	opts?: { locks?: LockManager; sharedLock?: boolean },
): Promise<ChunkStorage> {
	assertOpfsSegment(model);
	assertOpfsSegment(profile);
	if (opts?.sharedLock !== false && (!root || opts?.locks)) {
		await holdSharedOpfsPackLock(model, profile, opts?.locks);
	}
	let profileDir = root ?? (await navigator.storage.getDirectory());
	for (const name of ["models", model, profile]) {
		assertOpfsSegment(name);
		profileDir = await profileDir.getDirectoryHandle(name, { create: true });
	}
	const dir = await profileDir.getDirectoryHandle("chunks", { create: true });
	// Content-addressed shards are immutable once committed; cache handles and non-empty File snapshots
	// to skip per-read dir.getFileHandle() + handle.getFile() IPCs, while invalidating on write/stale read.
	const handleCache = new Map<string, FileSystemFileHandle>();
	const fileCache = new Map<string, File>();
	const inFlightHandles = new Map<string, Promise<FileSystemFileHandle | undefined>>();
	const inFlightFiles = new Map<string, Promise<File | undefined>>();
	const writeEpoch = new Map<string, number>();

	const bumpEpoch = (digest: string): number => {
		const next = (writeEpoch.get(digest) ?? 0) + 1;
		writeEpoch.set(digest, next);
		handleCache.delete(digest);
		fileCache.delete(digest);
		inFlightHandles.delete(digest);
		inFlightFiles.delete(digest);
		return next;
	};

	const getFreshHandle = async (digest: string): Promise<FileSystemFileHandle | undefined> => {
		if (!HEX64.test(digest)) throw new Error("Invalid object digest");
		try {
			return await dir.getFileHandle(digest);
		} catch (e) {
			if (isNotFoundError(e)) return undefined;
			throw e;
		}
	};

	const getHandle = async (digest: string): Promise<FileSystemFileHandle | undefined> => {
		if (!HEX64.test(digest)) throw new Error("Invalid object digest");
		const cached = handleCache.get(digest);
		if (cached) return cached;
		const pending = inFlightHandles.get(digest);
		if (pending) return pending;
		const epoch = writeEpoch.get(digest) ?? 0;
		const job = getFreshHandle(digest)
			.then((h) => {
				if (h && (writeEpoch.get(digest) ?? 0) === epoch) handleCache.set(digest, h);
				return h;
			})
			.finally(() => {
				if (inFlightHandles.get(digest) === job) inFlightHandles.delete(digest);
			});
		inFlightHandles.set(digest, job);
		return job;
	};

	const getFile = async (digest: string, forceFresh = false): Promise<File | undefined> => {
		if (!HEX64.test(digest)) throw new Error("Invalid object digest");
		if (forceFresh) {
			handleCache.delete(digest);
			fileCache.delete(digest);
		} else {
			const cached = fileCache.get(digest);
			if (cached) return cached;
			const pending = inFlightFiles.get(digest);
			if (pending) return pending;
		}
		const epoch = writeEpoch.get(digest) ?? 0;
		const load = async (): Promise<File | undefined> => {
			let h = forceFresh ? await getFreshHandle(digest) : await getHandle(digest);
			if (!h) return undefined;
			let file: File;
			try {
				file = await h.getFile();
			} catch (e) {
				if (!isStaleOpfsFileError(e)) throw e;
				handleCache.delete(digest);
				fileCache.delete(digest);
				h = await getFreshHandle(digest);
				if (!h) return undefined;
				try {
					file = await h.getFile();
				} catch (retryErr) {
					if (isNotFoundError(retryErr)) return undefined;
					throw retryErr;
				}
			}
			if ((writeEpoch.get(digest) ?? 0) === epoch) {
				handleCache.set(digest, h);
				if (file.size > 0) fileCache.set(digest, file);
			}
			return file;
		};
		if (forceFresh) return load();
		const job = load().finally(() => {
			if (inFlightFiles.get(digest) === job) inFlightFiles.delete(digest);
		});
		inFlightFiles.set(digest, job);
		return job;
	};

	const readFileRangeWithRetry = async (
		digest: string,
		offset: number,
		length: number,
		expectedBytes?: number,
	): Promise<Uint8Array> => {
		for (let attempt = 0; attempt < 2; attempt++) {
			const forceFresh = attempt === 1;
			const hadCached =
				!forceFresh &&
				(fileCache.has(digest) || handleCache.has(digest) || inFlightFiles.has(digest) || inFlightHandles.has(digest));
			const file = await getFile(digest, forceFresh);
			if (!file) throw new Error(`Missing object ${digest}`);
			if (expectedBytes !== undefined && file.size !== expectedBytes) {
				if (hadCached) continue;
				bumpEpoch(digest);
				throw new Error(`Stored object ${digest} has ${file.size} bytes, expected ${expectedBytes}`);
			}
			if (expectedBytes === undefined && offset + length > file.size) {
				if (hadCached) continue;
				bumpEpoch(digest);
				throw new RangeError(`Slice [${offset}, ${offset + length}) exceeds stored size ${file.size}`);
			}
			if (length === 0) return new Uint8Array(0);
			try {
				const slice = offset === 0 && length === file.size ? file : file.slice(offset, offset + length);
				return new Uint8Array(await slice.arrayBuffer());
			} catch (e) {
				if (isStaleOpfsFileError(e)) {
					bumpEpoch(digest);
					if (!forceFresh) continue;
				}
				throw e;
			}
		}
		throw new Error(`Missing object ${digest}`);
	};

	return {
		async size(digest) {
			// Always probe fresh so external deletions/truncations are reflected immediately while still warming the cache.
			return (await getFile(digest, true))?.size;
		},
		async openRecoverySnapshot(digest) {
			const handle = await getFreshHandle(digest);
			if (!handle) throw new Error(`Missing object ${digest}`);
			return handle.getFile();
		},
		async read(digest) {
			for (let attempt = 0; attempt < 2; attempt++) {
				const forceFresh = attempt === 1;
				const file = await getFile(digest, forceFresh);
				if (!file) throw new DOMException(`Missing object ${digest}`, "NotFoundError");
				try {
					return new Uint8Array(await file.arrayBuffer());
				} catch (e) {
					if (isStaleOpfsFileError(e)) {
						bumpEpoch(digest);
						if (!forceFresh) continue;
					}
					throw e;
				}
			}
			throw new Error(`Missing object ${digest}`);
		},
		async readRange(digest, expectedBytes, offset, length) {
			if (
				!Number.isSafeInteger(expectedBytes) ||
				expectedBytes < 0 ||
				!Number.isSafeInteger(offset) ||
				!Number.isSafeInteger(length) ||
				offset < 0 ||
				length < 0 ||
				offset + length > expectedBytes
			) {
				throw new RangeError("Invalid stored object byte range");
			}
			return readFileRangeWithRetry(digest, offset, length, expectedBytes);
		},
		async readSlice(digest, offset, length) {
			if (!Number.isSafeInteger(offset) || !Number.isSafeInteger(length) || offset < 0 || length < 0) {
				throw new RangeError(`Invalid slice [${offset}, ${offset + length})`);
			}
			return readFileRangeWithRetry(digest, offset, length);
		},
		async freeBytes() {
			const est = await navigator.storage?.estimate?.();
			return est?.quota !== undefined && est.usage !== undefined ? Math.max(0, est.quota - est.usage) : undefined;
		},
		async write(digest, bytes) {
			if (!HEX64.test(digest)) throw new Error("Invalid object digest");
			bumpEpoch(digest);
			const handle = await dir.getFileHandle(digest, { create: true });
			let w: FileSystemWritableFileStream | null = null;
			try {
				w = await handle.createWritable();
				await w.write(bytes as Uint8Array<ArrayBuffer>);
				await w.close();
			} catch (e) {
				if (w) await w.abort().catch(() => {});
				if (errorName(e) !== "NoModificationAllowedError") {
					const orphan = await handle.getFile().catch(() => null);
					if (orphan && orphan.size === 0) {
						await dir.removeEntry(digest).catch(() => {});
					}
				}
				bumpEpoch(digest);
				throw e;
			}
			bumpEpoch(digest);
			handleCache.set(digest, handle);
		},
		manifestIdentity: { modelId: model, profile },
		async readManifest() {
			for (let attempt = 0; attempt < 2; attempt++) {
				let handle: FileSystemFileHandle;
				try {
					handle = await profileDir.getFileHandle(OPFS_MANIFEST_FILE);
				} catch (e) {
					if (isNotFoundError(e)) return undefined;
					throw e;
				}
				try {
					const file = await handle.getFile();
					if (file.size === 0 || file.size > MAX_MANIFEST_BYTES) return undefined;
					return new Uint8Array(await file.arrayBuffer());
				} catch (e) {
					if (isNotFoundError(e)) return undefined;
					if (isStaleOpfsFileError(e) && attempt === 0) continue;
					throw e;
				}
			}
			return undefined;
		},
		async writeManifest(bytes) {
			if (bytes.byteLength === 0 || bytes.byteLength > MAX_MANIFEST_BYTES) {
				throw new RangeError(`Invalid manifest size: ${bytes.byteLength}`);
			}
			const handle = await profileDir.getFileHandle(OPFS_MANIFEST_FILE, { create: true });
			let w: FileSystemWritableFileStream | null = null;
			try {
				w = await handle.createWritable();
				await w.write(bytes as Uint8Array<ArrayBuffer>);
				await w.close();
			} catch (e) {
				if (w) await w.abort().catch(() => {});
				if (errorName(e) !== "NoModificationAllowedError") {
					const orphan = await handle.getFile().catch(() => null);
					if (orphan && orphan.size === 0) {
						await profileDir.removeEntry(OPFS_MANIFEST_FILE).catch(() => {});
					}
				}
				throw e;
			}
		},
	};
}

/** Default sources: same-origin R2 mirror. Callers may append further mirrors. */
export function defaultInklingPackSources(profile: string, origin = ""): PackSource[] {
	if (!/^[A-Za-z0-9._-]+$/.test(profile) || profile === "." || profile === "..") {
		throw new Error(`Unsafe profile name: ${profile}`);
	}
	return [{ base: `${origin}/mirror/models/inkling-2-mini/${profile}/` }];
}
