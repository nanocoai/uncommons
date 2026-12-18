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
export const MAX_MANIFEST_BYTES = 16 * 1024 * 1024;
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

export interface ChunkByteRangeRequest {
	digest: string;
	expectedBytes?: number;
	offset: number;
	length: number;
}

export interface TensorSliceRequest {
	globalOffset: number;
	length: number;
}

export interface OpenBulkReaderOptions {
	maxWorkers?: number;
	/** Max open read-only SyncAccessHandles cached per worker LRU (default 24, clamped [1, 64]). */
	maxOpenHandles?: number;
	/** Optional idle auto-reap timeout in ms: terminates idle workers & closes all handles when quiescent (0/omitted = manual close only). */
	idleCloseMs?: number;
	/** Optional per-task worker stall timeout in ms before terminating wedged SAH workers and draining to File fallback (default 10000, clamped [50, 600000]; 0 disables). */
	taskTimeoutMs?: number;
	/** Optional total byte budget for recycled transfer ArrayBuffers (default 8 MiB, clamped [0, 64 MiB]; 0 disables recycling). */
	maxSpareBytes?: number;
	/** Optional max byte length of an individual recycled transfer ArrayBuffer (default 2 MiB, clamped [0, 16 MiB]; 0 disables recycling). */
	maxRecycleBufferBytes?: number;
}

export interface ChunkBulkReader {
	/** Store-wide count of completed bulk File fallback ranges. Callable unbound after this reader closes. */
	fallbackRangeCount?(this: void): number;
	/** Relinquish a complete batch after its last use. Future reads may detach its backing buffers. */
	recycleBatch?(chunks: readonly Uint8Array[]): void;
	readRange(
		digest: string,
		expectedBytes: number,
		offset: number,
		length: number,
		opts?: { signal?: AbortSignal },
	): Promise<Uint8Array>;
	/** Optional batched scatter-gather range read across the warm worker pool. */
	readRanges?(
		requests: readonly ChunkByteRangeRequest[],
		opts?: { signal?: AbortSignal },
	): Promise<Uint8Array[]>;
	close(): void;
}

export interface PackBulkReader {
	/** Store-wide count of completed bulk File fallback ranges. Callable unbound after this reader closes. */
	fallbackRangeCount?(this: void): number;
	/** Relinquish all views from one readTensorSlices call together, after their last use. */
	recycleBatch?(chunks: readonly Uint8Array[]): void;
	readTensorSlice(globalOffset: number, length: number, opts?: { signal?: AbortSignal }): Promise<Uint8Array>;
	/** Read cached ranges in bulk. Set cachedOnly to forbid falling back to mirror requests. */
	readTensorSlices?(
		slices: readonly TensorSliceRequest[],
		opts?: { signal?: AbortSignal; cachedOnly?: boolean },
	): Promise<Uint8Array[]>;
	close(): void;
}

export interface ChunkStorage {
	/** Open one committed file snapshot for bounded recovery after an OPFS write-lock failure. */
	openRecoverySnapshot?(digest: string): Promise<Pick<File, "size" | "slice">>;
	/** Stored byte length of a committed object, or undefined. */
	size(digest: string, signal?: AbortSignal): Promise<number | undefined>;
	read(digest: string, signal?: AbortSignal): Promise<Uint8Array>;
	/** Read a bounded region while checking the committed object's complete size on the same snapshot. */
	readRange?(digest: string, expectedBytes: number, offset: number, length: number, opts?: { signal?: AbortSignal }): Promise<Uint8Array>;
	/** Optional bounded byte-range read from a committed object (avoids loading a full 64 MiB shard). */
	readSlice?(digest: string, offset: number, length: number, signal?: AbortSignal): Promise<Uint8Array>;
	/** Optional batch scatter-gather range read across committed objects (e.g. Worker read-only SyncAccessHandle pool). */
	readRanges?(requests: readonly ChunkByteRangeRequest[], opts?: { signal?: AbortSignal }): Promise<Uint8Array[]>;
	/** Optional session-scoped bulk range reader (e.g. lazy 1-4 Worker read-only SyncAccessHandle pool; call close() in finally). */
	openBulkReader?(opts?: OpenBulkReaderOptions): ChunkBulkReader;
	/** Must commit atomically: a reader never sees a partial object. */
	write(digest: string, bytes: Uint8Array): Promise<void>;
	/**
	 * Optional cross-tab exclusive lock for downloading/committing one content-addressed digest.
	 * When `ifAvailable` is true, returns `{ acquired: false }` immediately if another holder owns the lock
	 * so sibling workers can work-steal uncontended objects instead of blocking or duplicating downloads.
	 */
	withObjectLock?<T>(
		digest: string,
		run: () => Promise<T>,
		opts?: { signal?: AbortSignal; ifAvailable?: boolean },
	): Promise<{ acquired: true; value: T } | { acquired: false }>;
	/** Expected manifest identity for a profile-specific store. */
	readonly manifestIdentity?: Readonly<Pick<PackManifest, "modelId" | "profile">>;
	/**
	 * When true, `resolvePackManifest` trusts the store's pre-verified `readManifest()` directly
	 * without hitting network `sources` (used exclusively by manifest-pinned read-only local
	 * checkpoint providers; always omitted/false for default OPFS reuse, #22553).
	 */
	readonly preferStoredManifest?: boolean;
	/** Read the last verified pack manifest JSON stored for this profile, or undefined. */
	readManifest?(opts?: { signal?: AbortSignal; onProgress?: () => void }): Promise<Uint8Array | undefined>;
	/** Persist a verified pack manifest JSON atomically for this profile. */
	writeManifest?(bytes: Uint8Array, signal?: AbortSignal): Promise<void>;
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

/** Rejects with the caller's abort reason if `signal` fires before `pending` settles. */
function raceAbort<T>(pending: Promise<T>, signal: AbortSignal): Promise<T> {
	if (signal.aborted) {
		pending.catch(() => {});
		return Promise.reject(signal.reason);
	}
	return new Promise((resolve, reject) => {
		const onAbort = () => {
			pending.catch(() => {});
			reject(signal.reason);
		};
		signal.addEventListener("abort", onAbort, { once: true });
		pending.then(
			(value) => {
				signal.removeEventListener("abort", onAbort);
				if (signal.aborted) reject(signal.reason);
				else resolve(value);
			},
			(error) => {
				signal.removeEventListener("abort", onAbort);
				if (signal.aborted) reject(signal.reason);
				else reject(error);
			},
		);
	});
}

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
 * Run up to `workerCount` concurrent workers, aborting sibling work synchronously on the first async rejection
 * or synchronous throw and draining all started workers before rethrowing the exact first error.
 */
async function runFailFastPool(
	workerCount: number,
	signal: AbortSignal | undefined,
	step: (runSignal: AbortSignal) => Promise<boolean> | boolean,
	externalFailAbort?: AbortController,
): Promise<void> {
	signal?.throwIfAborted();
	if (workerCount <= 0) return;
	const failAbort = externalFailAbort ?? new AbortController();
	const runSignal = signal
		? signal === failAbort.signal
			? signal
			: AbortSignal.any([signal, failAbort.signal])
		: failAbort.signal;
	let hasFailed = false;
	let firstError: unknown;
	const recordFail = (err: unknown) => {
		if (!hasFailed) {
			hasFailed = true;
			firstError = err;
		}
		if (!failAbort.signal.aborted) failAbort.abort(err);
	};
	const workers: Promise<void>[] = [];
	for (let i = 0; i < Math.floor(workerCount); i++) {
		if (runSignal.aborted || hasFailed) break;
		workers.push(
			(async () => {
				try {
					while (!runSignal.aborted && !hasFailed) {
						const more = await step(runSignal);
						if (!more) return;
					}
				} catch (err) {
					recordFail(err);
				}
			})(),
		);
	}
	await Promise.allSettled(workers);
	if (hasFailed) throw firstError;
	runSignal.throwIfAborted();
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

async function readStoredManifest(storage: Pick<ChunkStorage, "readManifest">, signal?: AbortSignal, stallMs = PACK_STALL_TIMEOUT_MS) {
	const guard = stallGuard(signal, stallMs, OPFS_MANIFEST_FILE);
	try {
		return await storage.readManifest?.({ signal: guard.signal, onProgress: guard.touch });
	} finally {
		guard.done();
	}
}

export interface OpenPack {
	manifest: PackManifest;
	/** Lowercase 64-hex SHA-256 of the raw `manifest.json` bytes loaded for this pack (#27947). */
	manifestSha256?: string;
	source: PackSource;
	progress: PackProgress;
	/** Bytes of one of `manifest.files` (by key, e.g. "tokenizer") or a shard (by index). */
	readObject(which: string | number, opts?: { signal?: AbortSignal }): Promise<Uint8Array>;
	/** Bytes of the virtual shard stream (shard i covers [i*shardBytes, i*shardBytes + bytes)), e.g. a tensor's globalOffset. */
	readGlobal(globalOffset: number, length: number, opts?: { signal?: AbortSignal }): Promise<Uint8Array>;
	/** Bounded byte-range read (from OPFS if shard is cached, else direct HTTP Range fetch with failover; never writes partial ranges to storage). */
	readTensorSlice?(globalOffset: number, length: number, opts?: { signal?: AbortSignal }): Promise<Uint8Array>;
	/** Optional batch scatter-gather read for multiple byte slices (uses ChunkStorage.readRanges on cached shards, else readTensorSlice). */
	readTensorSlices?(slices: readonly TensorSliceRequest[], opts?: { signal?: AbortSignal }): Promise<Uint8Array[]>;
	/** Optional session-scoped bulk tensor-slice reader for warm/post-idle reloads and bounded expert reads (always call close() in finally/stop). */
	openBulkReader?(opts?: OpenBulkReaderOptions): PackBulkReader;
	wasMetadataVerified?(which: string): boolean;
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

/** Names both sides, so a caller that opened storage under a different model or profile is visible in the error. */
function manifestIdentityMismatch(what: string, manifest: PackManifest, identity: ChunkStorage["manifestIdentity"]): Error {
	return new Error(`${what} ${manifest.modelId}/${manifest.profile} does not match the requested pack profile ${identity?.modelId}/${identity?.profile}`);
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
		storage?: Pick<ChunkStorage, "readManifest" | "manifestIdentity" | "preferStoredManifest">;
	} = {},
): Promise<{ manifest: PackManifest; manifestSha256: string; manifestBytes: Uint8Array; source: PackSource; fromStorage?: boolean }> {
	if (opts.retries !== undefined && !Number.isFinite(opts.retries)) throw new RangeError("resolvePackManifest retries must be a finite number");
	if (opts.stallTimeoutMs !== undefined && !Number.isFinite(opts.stallTimeoutMs)) throw new RangeError("resolvePackManifest stallTimeoutMs must be a finite number");
	opts.signal?.throwIfAborted();
	if (opts.storage?.preferStoredManifest === true) {
		if (!opts.storage.readManifest) {
			throw new Error("Read-only pinned checkpoint storage is missing readManifest()");
		}
		const storedBytes = await readStoredManifest(opts.storage, opts.signal, opts.stallTimeoutMs);
		opts.signal?.throwIfAborted();
		if (!storedBytes || storedBytes.byteLength === 0) {
			throw new Error("Read-only pinned checkpoint storage returned an empty manifest");
		}
		if (storedBytes.byteLength > MAX_MANIFEST_BYTES) {
			throw new Error(`Stored manifest exceeded ${MAX_MANIFEST_BYTES} bytes`);
		}
		const manifest = validatePackManifest(JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(storedBytes)));
		if (!matchesManifestIdentity(manifest, opts.storage.manifestIdentity)) {
			throw manifestIdentityMismatch("Stored manifest identity", manifest, opts.storage.manifestIdentity);
		}
		const manifestSha256 = await sha256Hex(storedBytes);
		return { manifest, manifestSha256, manifestBytes: storedBytes, source: sources[0] ?? { base: "local-verified://" }, fromStorage: true };
	}
	const f = opts.fetch ?? fetch;
	const retries = Math.max(0, opts.retries ?? 3);
	const errors = new Map<string, string>(); // each request's latest failure
	const answered = new Set<PackSource>(); // the server said 4xx (not 429): no cached copy over its answer
	const validateSourceManifest = (raw: unknown): PackManifest => {
		const manifest = validatePackManifest(raw);
		if (!matchesManifestIdentity(manifest, opts.storage?.manifestIdentity)) {
			throw manifestIdentityMismatch("Manifest identity", manifest, opts.storage?.manifestIdentity);
		}
		return manifest;
	};
	for (let round = 0; ; round++) {
		let busy = false; // a request dropped, stalled, or answered 5xx or 429 in this round
		// Only the first round asks for the cached copy: had the browser one, that round would have used it.
		const modes: readonly ("no-cache" | "force-cache")[] = round === 0 ? ["no-cache", "force-cache"] : ["no-cache"];
		for (const { source, cache } of sources.flatMap((source) => modes.map((cache) => ({ source, cache })))) {
			opts.signal?.throwIfAborted();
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
				let rawBytes: Uint8Array | null = null;
				if (res.body) {
					const decoder = new TextDecoder("utf-8", { fatal: true });
					const decode = (chunk?: Uint8Array) => {
						try {
							return decoder.decode(chunk, { stream: chunk !== undefined });
						} catch (cause) {
							// TextDecoder throws TypeError, which the retry loop otherwise treats as a network failure.
							throw new Error(`Manifest at ${url} contains invalid UTF-8`, { cause });
						}
					};
					let totalBytes = 0;
					const chunks: Uint8Array[] = [];
					await readResponseStream(res.body, guard, opts.signal, (chunk) => {
						totalBytes += chunk.byteLength;
						if (totalBytes > MAX_MANIFEST_BYTES) {
							throw new Error(`Manifest at ${url} exceeded ${MAX_MANIFEST_BYTES} bytes`);
						}
						const copy = new Uint8Array(chunk.byteLength);
						copy.set(chunk);
						chunks.push(copy);
						rawText += decode(copy);
					});
					rawText += decode();
					rawBytes = new Uint8Array(totalBytes);
					let pos = 0;
					for (const c of chunks) {
						rawBytes.set(c, pos);
						pos += c.byteLength;
					}
				} else if (typeof res.text === "function") {
					rawText = await res.text();
					if (guard.signal.aborted) {
						opts.signal?.throwIfAborted();
						throw guard.signal.reason;
					}
					rawBytes = TEXT_ENCODER.encode(rawText);
					if (rawBytes.byteLength > MAX_MANIFEST_BYTES) {
						throw new Error(`Manifest at ${url} exceeded ${MAX_MANIFEST_BYTES} bytes`);
					}
				} else if (typeof res.json === "function") {
					const parsed = await res.json();
					if (guard.signal.aborted) {
						opts.signal?.throwIfAborted();
						throw guard.signal.reason;
					}
					const manifest = validateSourceManifest(parsed);
					const manifestBytes = TEXT_ENCODER.encode(JSON.stringify(manifest));
					const manifestSha256 = await sha256Hex(manifestBytes);
					return { manifest, manifestSha256, manifestBytes, source };
				}
				const manifest = validateSourceManifest(JSON.parse(rawText));
				const manifestBytes = rawBytes ?? TEXT_ENCODER.encode(rawText);
				const manifestSha256 = await sha256Hex(manifestBytes);
				return { manifest, manifestSha256, manifestBytes, source };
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
				const storedBytes = await readStoredManifest(opts.storage, opts.signal, opts.stallTimeoutMs);
				opts.signal?.throwIfAborted();
				if (storedBytes && storedBytes.byteLength > MAX_MANIFEST_BYTES) {
					throw new Error(`Stored manifest exceeded ${MAX_MANIFEST_BYTES} bytes`);
				}
				if (storedBytes && storedBytes.byteLength > 0) {
					const manifest = validatePackManifest(JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(storedBytes)));
					if (!matchesManifestIdentity(manifest, opts.storage.manifestIdentity)) {
						throw manifestIdentityMismatch("Stored manifest identity", manifest, opts.storage.manifestIdentity);
					}
					const fallbackSource = sources.find((s) => !answered.has(s)) ?? sources[0]!;
					const manifestSha256 = await sha256Hex(storedBytes);
					return { manifest, manifestSha256, manifestBytes: storedBytes, source: fallbackSource, fromStorage: true };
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
	// Native snapshot and slice reads cannot be cancelled. Stop waiting so startup can return.
	const file = await raceAbort(openSnapshot(), signal);
	signal.throwIfAborted();
	if (file.size !== expected.byteLength) return false;

	for (let offset = 0; offset < expected.byteLength; offset += sliceBytes) {
		signal.throwIfAborted();
		const end = Math.min(offset + sliceBytes, expected.byteLength);
		const actual = new Uint8Array(await raceAbort(file.slice(offset, end).arrayBuffer(), signal));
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
		// Omit Range when fetching from byte 0 so cross-origin CDN downloads stay CORS-simple (zero OPTIONS preflights),
		// allow automatic edge compression on JSON metadata (e.g. 26 MiB tokenizer.json -> ~3.8 MiB), and hit primary CDN cache entries.
		const res = await f(
			url,
			start > 0
				? { headers: { Range: `bytes=${start}-${total - 1}` }, signal: guard.signal }
				: { signal: guard.signal },
		);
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
		const res = await f(
			url,
			from === 0 && length === totalObjectBytes
				? { signal: guard.signal }
				: { headers: { Range: `bytes=${from}-${end}` }, signal: guard.signal },
		);
		const body = res.body;
		const ok206 = res.status === 206 && res.headers.get("Content-Range") === `bytes ${from}-${end}/${totalObjectBytes}`;
		const ok200 = res.status === 200 && from === 0 && length === totalObjectBytes;
		if (!body || (!ok206 && !ok200)) {
			void body?.cancel().catch(() => {});
			const message = `Unexpected range response for ${url} [${from}-${end}/${totalObjectBytes}] (HTTP ${res.status})`;
			throw res.status >= 500 || res.status === 429 ? new InklingPackNetworkError(message) : new Error(message);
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
	opts.signal?.throwIfAborted();
	const f = opts.fetch ?? fetch;
	const now = opts.now ?? (() => performance.now());
	const concurrency = Math.max(1, Math.min(16, opts.concurrency ?? 8));
	const retries = Math.max(0, opts.retries ?? 3);
	const progressive = opts.progressive === true;
	const stallMs = Math.max(0, opts.stallTimeoutMs ?? PACK_STALL_TIMEOUT_MS);
	const { manifest, manifestSha256, manifestBytes, source, fromStorage } = await resolvePackManifest(opts.sources, {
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

	const verifiedMetadata = new Set<string>();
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
					if (await store.size(object.sha256, opts.signal) !== object.bytes) return undefined;
					const candidate = await store.read(object.sha256, opts.signal);
					return await sha256Hex(candidate) === object.sha256 ? candidate : undefined;
				} catch (error) {
					opts.signal?.throwIfAborted();
					if (isStaleOpfsFileError(error)) return undefined;
					throw error;
				}
			};
			let sharedSize: number | undefined;
			try {
				sharedSize = await metadataStorage.size(object.sha256, opts.signal);
			} catch (error) {
				opts.signal?.throwIfAborted();
				if (errorName(error) !== "TypeMismatchError") throw error;
				metadataDigests.delete(object.sha256);
				continue;
			}
			if (sharedSize === object.bytes) {
				if (await readVerified(metadataStorage)) {
					verifiedMetadata.add(object.sha256);
					continue;
				}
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
				verifiedMetadata.add(object.sha256);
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
	let committedBytesLoaded = 0;
	const inFlightBytesByDigest = new Map<string, number>();
	let totalInFlightBytes = 0;
	let lastLiveReportAt = t0;
	const p: PackProgress = { bytesLoaded: 0, totalBytes, cachedBytes: 0, networkBytes: 0, mbPerSec: 0, etaSec: 0, cached: true, done: false };
	const report = () => {
		const t = now();
		lastLiveReportAt = t;
		const sec = (t - t0) / 1000;
		const liveLoaded = committedBytesLoaded === totalBytes
			? totalBytes
			: Math.min(totalBytes, committedBytesLoaded + totalInFlightBytes);
		p.bytesLoaded = liveLoaded;
		p.mbPerSec = sec > 0 ? p.networkBytes / 1048576 / sec : 0;
		p.etaSec = p.mbPerSec > 0 ? Math.max(0, totalBytes - liveLoaded) / 1048576 / p.mbPerSec : 0;
		p.done = committedBytesLoaded === totalBytes;
		opts.onProgress?.({ ...p });
	};
	const setInFlightBytes = (digest: string, bytes: number, emitLive: boolean) => {
		const prev = inFlightBytesByDigest.get(digest) ?? 0;
		const next = Math.max(0, bytes);
		if (next === 0) inFlightBytesByDigest.delete(digest);
		else inFlightBytesByDigest.set(digest, next);
		totalInFlightBytes += next - prev;
		if (emitLive && opts.onProgress) {
			const t = now();
			if (t - lastLiveReportAt >= 250) {
				lastLiveReportAt = t;
				report();
			}
		}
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
	await runFailFastPool(scanConcurrency, opts.signal, (runSignal) => {
		runSignal.throwIfAborted();
		const idx = scanCursor++;
		if (idx >= uniqueDigests.length) return false;
		const digest = uniqueDigests[idx]!;
		if (invalidSharedMetadata.has(digest)) {
			probedSizes.set(digest, undefined);
			return true;
		}
		return storageForDigest(digest)
			.size(digest, runSignal)
			.then((sz) => {
				probedSizes.set(digest, sz);
				return true;
			});
	});
	opts.signal?.throwIfAborted();
	for (const o of fileObjects) {
		if (probedSizes.get(o.sha256) === o.bytes) {
			committedBytesLoaded += o.bytes;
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
			committedBytesLoaded += s.bytes;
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
	const freeBytes = async (signal?: AbortSignal): Promise<number | undefined> => {
		signal?.throwIfAborted();
		const estimate = opts.storage.freeBytes?.().catch(() => undefined);
		if (!signal || !estimate) return estimate;
		// The browser's storage estimate has no cancellation API.
		let onAbort!: () => void;
		const aborted = new Promise<never>((_, reject) => {
			onAbort = () => reject(signal.reason);
			signal.addEventListener("abort", onAbort, { once: true });
		});
		try {
			signal.throwIfAborted();
			return await Promise.race([estimate, aborted]);
		} finally {
			signal.removeEventListener("abort", onAbort);
		}
	};
	const remainingUncachedBytes = (minBytes: number) => {
		let sum = 0;
		for (const n of uncachedByDigest.values()) sum += n;
		return Math.max(minBytes, sum);
	};
	const neededBytes = [...new Map(pending.map((o) => [o.sha256, o.bytes])).values()].reduce((s, n) => s + n, 0);
	if (neededBytes > 0) {
		const free = await freeBytes(opts.signal);
		opts.signal?.throwIfAborted();
		// Chrome's fixed 10 GiB reading lets the download start; a write that runs out of room still stops it.
		if (tooFullFor(neededBytes, free)) throw storageFullError(neededBytes, free);
	}

	type DownloadObjectOutcome = "downloaded" | "cached";

	const isCommittedUnderLock = async (
		store: ChunkStorage,
		o: PackObject,
		verifyExisting: boolean,
		signal: AbortSignal,
	): Promise<boolean> => {
		signal.throwIfAborted();
		let sz: number | undefined;
		try {
			sz = await store.size(o.sha256, signal);
		} catch (e) {
			signal.throwIfAborted();
			if (isNotFoundError(e)) return false;
			throw e;
		}
		signal.throwIfAborted();
		if (sz !== o.bytes) return false;
		if (!verifyExisting) return true;
		try {
			const existing = await store.read(o.sha256, signal);
			signal.throwIfAborted();
			return existing.byteLength === o.bytes && (await sha256Hex(existing)) === o.sha256;
		} catch (e) {
			signal.throwIfAborted();
			if (isStaleOpfsFileError(e)) return false;
			throw e;
		}
	};

	const downloadFullObjectBody = async (
		o: PackObject,
		initialStore: ChunkStorage,
		signal: AbortSignal,
		onBytes?: (n: number, got: number) => void,
		verifyExisting = false,
		checkCommittedFirst = false,
	): Promise<DownloadObjectOutcome> => {
		let store = initialStore;
		if (checkCommittedFirst && (await isCommittedUnderLock(store, o, verifyExisting, signal))) {
			if (store === metadataStorage) verifiedMetadata.add(o.sha256);
			invalidSharedMetadata.delete(o.sha256);
			uncachedByDigest.delete(o.sha256);
			return "cached";
		}
		const buf = new Uint8Array(o.bytes);
		const state = { got: 0 };
		let last: unknown;
		let verified = false;
		let interrupted: { base: string; error: InklingPackNetworkError } | undefined;
		const busy = new Map<string, PackServerBusyError>(); // sources whose last answer for this object was 5xx or 429
		const networkFailures = new Set<string>();
		try {
			for (let attempt = 0; attempt <= retries; attempt++) {
				signal.throwIfAborted();
				const base = bases[attempt % bases.length]!;
				const wasBusy = busy.delete(base);
				const hadNetworkFailure = networkFailures.delete(base);
				// A dropped connection (Wi-Fi drop, network switch) fails every request at once with a TypeError. Give it
				// 1, 4, then 16 s to come back before the next try, so a short outage doesn't fail the whole pack within a
				// second. A request the stall limit ended waits the same, and so does a source that answered 5xx or 429
				// before it is asked again; another source is tried at once. A transient OPFS write-lock conflict backs off
				// briefly without re-fetching verified bytes. Other errors retry at once, as before.
				if (hadNetworkFailure || wasBusy || (last instanceof TypeError && !(last instanceof InklingPackNetworkError))) {
					await delay(1000 * 4 ** Math.min(attempt - 1, 2), signal);
				} else if (errorName(last) === "NoModificationAllowedError") await delay(25 * 2 ** Math.min(attempt - 1, 3), signal);
				const url = `${base}${o.file}`;
				try {
					if (!verified) {
						await fetchInto(f, url, buf, state, signal, (n) => onBytes?.(n, state.got), stallMs);
						if ((await sha256Hex(buf)) !== o.sha256) {
							state.got = 0; // corrupt bytes: start over (from the next source)
							onBytes?.(0, 0);
							throw new Error(`SHA-256 mismatch for ${o.file} from ${url}`);
						}
						verified = true;
						// Only storage retries remain. Earlier source failures must not delay or mask them.
						if (attempt > 0) {
							busy.clear();
							networkFailures.clear();
						}
					}
					signal.throwIfAborted();
					await store.write(o.sha256, buf);
					if (store === metadataStorage) verifiedMetadata.add(o.sha256);
					invalidSharedMetadata.delete(o.sha256);
					uncachedByDigest.delete(o.sha256);
					return "downloaded";
				} catch (e) {
					if (signal.aborted) throw e;
					if (verified && store === metadataStorage && errorName(e) === "NoModificationAllowedError" && store.openRecoverySnapshot) {
						const matches = await matchesVerifiedShard(() => store.openRecoverySnapshot!(o.sha256), buf, signal).catch(() => false);
						signal.throwIfAborted();
						if (matches) {
							verifiedMetadata.add(o.sha256);
							invalidSharedMetadata.delete(o.sha256);
							uncachedByDigest.delete(o.sha256);
							return "downloaded";
						}
					}
					if (verified && store === metadataStorage && (isQuotaExceededError(e) || errorName(e) === "NoModificationAllowedError")) {
						metadataDigests.delete(o.sha256);
						store = opts.storage;
						try {
							await store.write(o.sha256, buf);
							invalidSharedMetadata.delete(o.sha256);
							uncachedByDigest.delete(o.sha256);
							return "downloaded";
						} catch (fallbackError) {
							e = fallbackError;
						}
					}
					// Retrying can't make room: stop, and say how much is missing.
					if (isQuotaExceededError(e)) {
						const needed = remainingUncachedBytes(o.bytes);
						const free = await freeBytes(signal);
						signal.throwIfAborted();
						throw storageFullError(needed, free);
					}
					if (verified && errorName(e) === "NoModificationAllowedError" && store.openRecoverySnapshot) {
						const matches = await matchesVerifiedShard(() => store.openRecoverySnapshot!(o.sha256), buf, signal).catch(() => false);
						signal.throwIfAborted();
						if (matches) {
							invalidSharedMetadata.delete(o.sha256);
							uncachedByDigest.delete(o.sha256);
							return "downloaded";
						}
					}
					// A failed attempt can already have filled the buffer. Restart rather
					// than requesting an empty range beyond the object's final byte.
					if (state.got === buf.byteLength) {
						state.got = 0;
						onBytes?.(0, 0);
					}
					if (e instanceof PackServerBusyError) busy.set(base, e);
					if (e instanceof InklingPackNetworkError) {
						networkFailures.add(base);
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
		} finally {
			if (onBytes) setInFlightBytes(o.sha256, 0, false);
		}
	};

	const tryDownloadFullObject = async (
		o: PackObject,
		signal: AbortSignal,
		onBytes?: (n: number, got: number) => void,
		dlOpts?: { ifAvailable?: boolean; verifyExisting?: boolean },
	): Promise<DownloadObjectOutcome | "contended"> => {
		const store = storageForDigest(o.sha256);
		const verifyExisting = dlOpts?.verifyExisting === true || store === metadataStorage || invalidSharedMetadata.has(o.sha256);
		if (store.withObjectLock) {
			const res = await store.withObjectLock(
				o.sha256,
				() => downloadFullObjectBody(o, store, signal, onBytes, verifyExisting, true),
				{ signal, ifAvailable: dlOpts?.ifAvailable },
			);
			return res.acquired ? res.value : "contended";
		}
		return await downloadFullObjectBody(o, store, signal, onBytes, verifyExisting, false);
	};

	const downloadFullObject = async (
		o: PackObject,
		signal: AbortSignal,
		onBytes?: (n: number, got: number) => void,
		dlOpts?: { verifyExisting?: boolean },
	): Promise<DownloadObjectOutcome> => {
		const outcome = await tryDownloadFullObject(o, signal, onBytes, dlOpts);
		return outcome === "contended" ? "downloaded" : outcome;
	};

	const inflight = new Map<string, Promise<DownloadObjectOutcome | "contended">>(); // repeated digests share one download
	const deferred: PackObject[] = [];
	const deferredInflight = new Map<string, Promise<DownloadObjectOutcome>>();

	const pendingFileDigests = new Set(progressive ? pending.map(object => object.sha256) : []);
	const progressiveShardAliases = new Map<string, PackShard[]>();
	for (const shard of manifest.shards) {
		if (!pendingFileDigests.has(shard.sha256)) continue;
		const aliases = progressiveShardAliases.get(shard.sha256);
		if (aliases) aliases.push(shard);
		else progressiveShardAliases.set(shard.sha256, [shard]);
	}
	const markPendingObjectLoaded = (o: PackObject, outcome: DownloadObjectOutcome) => {
		setInFlightBytes(o.sha256, 0, false);
		committedBytesLoaded += o.bytes;
		if (outcome === "cached") p.cachedBytes += o.bytes;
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
			committedBytesLoaded += shard.bytes;
			if (outcome === "cached") p.cachedBytes += shard.bytes;
		}
		report();
	};
	const recordDownloadBytes = (o: PackObject) => (n: number, got: number) => {
		if (n > 0) p.networkBytes += n;
		setInFlightBytes(o.sha256, Math.min(o.bytes, got), n > 0);
	};
	let next = 0;
	let deferredNext = 0;
	await runFailFastPool(Math.min(concurrency, pending.length), opts.signal, async (runSignal) => {
		if (next < pending.length) {
			const o = pending[next++]!;
			let job = inflight.get(o.sha256);
			if (!job) {
				job = tryDownloadFullObject(o, runSignal, recordDownloadBytes(o), { ifAvailable: true });
				inflight.set(o.sha256, job);
			}
			const outcome = await job;
			if (runSignal.aborted) return false;
			if (outcome === "contended") {
				deferred.push(o);
				return true;
			}
			markPendingObjectLoaded(o, outcome);
			return true;
		}
		if (deferredNext < deferred.length) {
			const o = deferred[deferredNext++]!;
			let job = deferredInflight.get(o.sha256);
			if (!job) {
				job = downloadFullObject(o, runSignal, recordDownloadBytes(o));
				deferredInflight.set(o.sha256, job);
			}
			const outcome = await job;
			if (runSignal.aborted) return false;
			markPendingObjectLoaded(o, outcome);
			return true;
		}
		return false;
	});
	opts.signal?.throwIfAborted();
	if (!fromStorage && opts.storage.writeManifest && matchesManifestIdentity(manifest, opts.storage.manifestIdentity)) {
		const encodedManifest = manifestBytes.byteLength > 0 ? manifestBytes : TEXT_ENCODER.encode(JSON.stringify(manifest));
		if (encodedManifest.byteLength <= MAX_MANIFEST_BYTES) {
			try {
				let unchanged = false;
				if (opts.storage.readManifest) {
					const prev = await readStoredManifest(opts.storage, opts.signal, stallMs).catch(() => undefined);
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
					const guard = stallGuard(opts.signal, stallMs, OPFS_MANIFEST_FILE);
					const { signal } = guard;
					let onAbort: (() => void) | undefined;
					try {
						signal.throwIfAborted();
						const cancelled = new Promise<never>((_, reject) => {
							onAbort = () => reject(signal.reason);
							signal.addEventListener("abort", onAbort, { once: true });
						});
						const save = Promise.resolve().then(() => {
							signal.throwIfAborted();
							return opts.storage.writeManifest!(encodedManifest, signal);
						});
						await Promise.race([save, cancelled]);
					} finally {
						if (onAbort) signal.removeEventListener("abort", onAbort);
						guard.done();
					}
				}
			} catch {
				opts.signal?.throwIfAborted();
				// Best-effort offline manifest persistence: never fail an online load on quota or write-lock contention.
			}
		}
		opts.signal?.throwIfAborted();
	}

	const readObject = async (which: string | number, readOpts?: { signal?: AbortSignal }) => {
		const o =
			typeof which === "number"
				? (Number.isInteger(which) ? manifest.shards[which] : undefined)
				: (Object.hasOwn(manifest.files, which) ? manifest.files[which] : undefined);
		if (!o) throw new Error(`Unknown pack object: ${which}`);
		const verifyMetadata =
			which === "config" || which === "tokenizer" || which === "draftVocab" ||
			which === "quantizationConfig" || which === "hf_quant_config";
		const packSignal = verifyMetadata ? opts.signal : undefined;
		const requestSignal = readOpts?.signal;
		const signal = packSignal && requestSignal && packSignal !== requestSignal
			? AbortSignal.any([packSignal, requestSignal])
			: requestSignal ?? packSignal;
		signal?.throwIfAborted();
		let bytes: Uint8Array | undefined;
		try {
			bytes = await storageForDigest(o.sha256).read(o.sha256, signal);
		} catch (error) {
			signal?.throwIfAborted();
			if (!verifyMetadata || !isStaleOpfsFileError(error)) throw error;
		}
		// The cache scan only checks sizes, so verify metadata before parsing it.
		if (!bytes || (verifyMetadata && (await sha256Hex(bytes)) !== o.sha256)) {
			await downloadFullObject(o, signal ?? new AbortController().signal, undefined, { verifyExisting: verifyMetadata });
			bytes = await storageForDigest(o.sha256).read(o.sha256, signal);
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
					const slice = await opts.storage.readRange(shard.sha256, shard.bytes, from, take, signal ? { signal } : undefined);
					signal?.throwIfAborted();
					if (slice.byteLength !== take) {
						throw new Error(`Stored object ${shard.file} returned ${slice.byteLength} bytes, expected range of ${take}`);
					}
					return slice;
				}
				if (opts.storage.readSlice) {
					const storedSize = await opts.storage.size(shard.sha256, signal);
					signal?.throwIfAborted();
					if (storedSize !== shard.bytes) {
						throw new Error(`Stored object ${shard.file} has ${String(storedSize)} bytes, expected ${shard.bytes}`);
					}
					const slice = await opts.storage.readSlice(shard.sha256, from, take, signal);
					signal?.throwIfAborted();
					if (slice.byteLength !== take) {
						throw new Error(`Stored slice ${shard.file}[${from}+${take}] returned ${slice.byteLength} bytes`);
					}
					return slice;
				}
				const full = await readObject(idx, { signal });
				return full.subarray(from, from + take);
			} catch (err) {
				signal?.throwIfAborted();
				if (bases.length === 0) throw err;
				throw new CachedShardUnavailableError(idx, err);
			}
		}
		const sourceOffset = typeof sources === "number" ? sources : sources?.get(idx) ?? 0;
		let last: unknown;
		const networkFailures = new Map<number, InklingPackNetworkError>();
		for (let attempt = 0; attempt <= retries; attempt++) {
			signal?.throwIfAborted();
			const sourceIdx = (sourceOffset + attempt) % bases.length;
			// Let a failed source cool down while an alternate serves the range.
			if (networkFailures.delete(sourceIdx)) {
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
		let released = false;
		const releaseWaiter = (abortReason?: { value: unknown }) => {
			if (released) return;
			released = true;
			job.waiters--;
			if (job.waiters === 0 && !job.done) {
				if (abortReason) job.abort.abort(abortReason.value);
				else job.abort.abort();
				if (inflightWidened.get(key) === job) inflightWidened.delete(key);
			}
		};
		let onWaitAbort: (() => void) | undefined;
		try {
			if (signal) {
				return await new Promise<Uint8Array>((resolve, reject) => {
					const detachAbort = () => {
						if (onWaitAbort) {
							signal.removeEventListener("abort", onWaitAbort);
							onWaitAbort = undefined;
						}
					};
					job.promise.then(
						(val) => {
							detachAbort();
							resolve(val);
						},
						(err) => {
							detachAbort();
							reject(err);
						},
					);
					if (signal.aborted) {
						releaseWaiter({ value: signal.reason });
						reject(signal.reason);
						return;
					}
					onWaitAbort = () => {
						onWaitAbort = undefined;
						releaseWaiter({ value: signal.reason });
						reject(signal.reason);
					};
					signal.addEventListener("abort", onWaitAbort, { once: true });
				});
			}
			return await job.promise;
		} finally {
			if (onWaitAbort) signal!.removeEventListener("abort", onWaitAbort);
			releaseWaiter();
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
		const areUncachedBytesCovered = (checks: readonly HashedRange[]): boolean => {
			for (let idx = firstIdx; idx <= lastIdx && idx < cachedShards.length; idx++) {
				if (cachedShards[idx]) continue;
				const segStart = Math.max(globalOffset, idx * manifest.shardBytes);
				const segEnd = Math.min(end, idx * manifest.shardBytes + manifest.shards[idx]!.bytes);
				let cursor = segStart;
				for (const r of checks) {
					if (r.end <= cursor) continue;
					if (r.start > cursor) return false;
					cursor = Math.max(cursor, r.end);
					if (cursor >= segEnd) break;
				}
				if (cursor < segEnd) return false;
			}
			return true;
		};
		for (;;) {
			try {
				let fromNetwork = false;
				for (let i = firstIdx; i <= lastIdx && i < cachedShards.length; i++) if (!cachedShards[i]) fromNetwork = true;
				if (!fromNetwork) return await readWithSignal(globalOffset, length, signal);
				const checks = rangesTouching(globalOffset, end).filter(
					(r) => (r.start >= globalOffset && r.end <= end) || r.end - r.start <= WIDEN_MAX_BYTES,
				);
				// Fail closed on uncached network reads: EVERY network-served byte consumed in [globalOffset, end)
				// must be contiguously covered by SHA-256 digests in the pack manifest (no missing digests or gaps).
				if (checks.length === 0 || !areUncachedBytesCovered(checks)) {
					throw new Error(
						`Integrity check failed for uncached network range ${globalOffset}+${length}: pack manifest lacks contiguous SHA-256 digest coverage`,
					);
				}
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
			await runFailFastPool(readConc, sliceOpts?.signal, async (runSignal) => {
				const pos = cursor++;
				if (pos >= segments.length) return false;
				const seg = segments[pos]!;
				const chunk = await readShardRangeFromStorageOrNet(seg.idx, seg.from, seg.take, runSignal);
				if (runSignal.aborted) return false;
				out.set(chunk, seg.dstOffset);
				return true;
			});
			return out;
		}
		for (const seg of segments) {
			const chunk = await readShardRangeFromStorageOrNet(seg.idx, seg.from, seg.take, sliceOpts?.signal, sliceOpts?.sources);
			out.set(chunk, seg.dstOffset);
		}
		return out;
	};

	const readTensorSlices = async (
		slices: readonly TensorSliceRequest[],
		sliceOpts?: { signal?: AbortSignal },
	): Promise<Uint8Array[]> => {
		const requestSignal = sliceOpts?.signal;
		const signal = opts.signal && requestSignal && opts.signal !== requestSignal
			? AbortSignal.any([opts.signal, requestSignal])
			: opts.signal ?? requestSignal;
		signal?.throwIfAborted();
		if (slices.length === 0) return [];
		for (let i = 0; i < slices.length; i++) {
			const s = slices[i]!;
			checkTensorRange(s.globalOffset, s.length);
		}
		const results = new Array<Uint8Array>(slices.length);
		const fallbackIndices: number[] = [];

		if (opts.storage.readRanges) {
			const shardReqs: ChunkByteRangeRequest[] = [];
			const singleBindings: Array<{ sliceIdx: number; reqIdx: number }> = [];
			const multiBindings: Array<{
				sliceIdx: number;
				totalLength: number;
				parts: Array<{ reqIdx: number; dstOffset: number; length: number }>;
			}> = [];
			const batchedSliceIndices: number[] = [];

			for (let sIdx = 0; sIdx < slices.length; sIdx++) {
				const s = slices[sIdx]!;
				if (s.length === 0) {
					results[sIdx] = new Uint8Array(0);
					continue;
				}
				const end = s.globalOffset + s.length;
				const cachedWin = lookupVerifiedWindow(s.globalOffset, end);
				if (cachedWin) {
					results[sIdx] = cachedWin;
					continue;
				}
				const firstIdx = Math.floor(s.globalOffset / manifest.shardBytes);
				const lastIdx = Math.floor((end - 1) / manifest.shardBytes);
				let allCached = true;
				for (let idx = firstIdx; idx <= lastIdx; idx++) {
					if (!cachedShards[idx]) {
						allCached = false;
						break;
					}
				}
				if (!allCached) {
					fallbackIndices.push(sIdx);
					continue;
				}
				batchedSliceIndices.push(sIdx);
				if (firstIdx === lastIdx) {
					const sh = manifest.shards[firstIdx]!;
					const reqIdx = shardReqs.length;
					shardReqs.push({
						digest: sh.sha256,
						expectedBytes: sh.bytes,
						offset: s.globalOffset - firstIdx * manifest.shardBytes,
						length: s.length,
					});
					singleBindings.push({ sliceIdx: sIdx, reqIdx });
				} else {
					const parts: Array<{ reqIdx: number; dstOffset: number; length: number }> = [];
					for (let pos = s.globalOffset; pos < end; ) {
						const idx = Math.floor(pos / manifest.shardBytes);
						const sh = manifest.shards[idx]!;
						const from = pos - idx * manifest.shardBytes;
						const take = Math.min(idx * manifest.shardBytes + sh.bytes - pos, end - pos);
						const reqIdx = shardReqs.length;
						shardReqs.push({
							digest: sh.sha256,
							expectedBytes: sh.bytes,
							offset: from,
							length: take,
						});
						parts.push({ reqIdx, dstOffset: pos - s.globalOffset, length: take });
						pos += take;
					}
					multiBindings.push({ sliceIdx: sIdx, totalLength: s.length, parts });
				}
			}

			if (shardReqs.length > 0) {
				let batchOk = false;
				try {
					const fetched = await opts.storage.readRanges(shardReqs, signal ? { signal } : undefined);
					signal?.throwIfAborted();
					if (fetched.length !== shardReqs.length) {
						throw new Error(`Batch range read returned ${fetched.length} chunks, expected ${shardReqs.length}`);
					}
					for (const b of singleBindings) {
						const chunk = fetched[b.reqIdx]!;
						const expectedLen = shardReqs[b.reqIdx]!.length;
						if (chunk.byteLength !== expectedLen) {
							throw new Error(`Stored batch slice returned ${chunk.byteLength} bytes, expected ${expectedLen}`);
						}
						results[b.sliceIdx] = chunk;
					}
					for (const m of multiBindings) {
						const merged = new Uint8Array(m.totalLength);
						for (const part of m.parts) {
							const chunk = fetched[part.reqIdx]!;
							if (chunk.byteLength !== part.length) {
								throw new Error(`Stored batch slice returned ${chunk.byteLength} bytes, expected ${part.length}`);
							}
							merged.set(chunk, part.dstOffset);
						}
						results[m.sliceIdx] = merged;
					}
					batchOk = true;
				} catch (err) {
					if (signal?.aborted) throw err;
					// Fall back to per-slice readTensorSlice so CachedShardUnavailableError can invalidate & recover from mirrors.
					for (const sIdx of batchedSliceIndices) fallbackIndices.push(sIdx);
				}
				if (batchOk && fallbackIndices.length === 0) return results;
			}
		} else {
			for (let sIdx = 0; sIdx < slices.length; sIdx++) {
				if (slices[sIdx]!.length === 0) results[sIdx] = new Uint8Array(0);
				else fallbackIndices.push(sIdx);
			}
		}

		if (fallbackIndices.length > 0) {
			let cursor = 0;
			await runFailFastPool(Math.min(8, fallbackIndices.length), signal, async (runSignal) => {
				const pos = cursor++;
				if (pos >= fallbackIndices.length) return false;
				const sIdx = fallbackIndices[pos]!;
				const s = slices[sIdx]!;
				results[sIdx] = await readTensorSlice(s.globalOffset, s.length, { signal: runSignal });
				return true;
			});
		}
		return results;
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
		promise: Promise<DownloadObjectOutcome | "contended">;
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

	const commitVerifiedShard = (sha256: string, fromPeerCache = false): void => {
		const newlyCached: number[] = [];
		for (let j = 0; j < manifest.shards.length; j++) {
			if (!cachedShards[j] && manifest.shards[j]!.sha256 === sha256) {
				cachedShards[j] = true;
				cachedShardCount++;
				cachedShardBytes += manifest.shards[j]!.bytes;
				p.bytesLoaded += manifest.shards[j]!.bytes;
				if (fromPeerCache) p.cachedBytes += manifest.shards[j]!.bytes;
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

	const waitForShardDownload = async (
		sha256: string,
		job: SharedShardDownload,
		signal?: AbortSignal,
	): Promise<DownloadObjectOutcome | "contended"> => {
		job.waiters++;
		let released = false;
		const releaseWaiter = (abortReason?: { value: unknown }) => {
			if (released) return;
			released = true;
			job.waiters--;
			if (job.waiters === 0 && !job.done) {
				if (abortReason) job.abort.abort(abortReason.value);
				else job.abort.abort();
				if (shardInflight.get(sha256) === job) shardInflight.delete(sha256);
			}
		};
		let onWaitAbort: (() => void) | undefined;
		try {
			if (signal) {
				return await new Promise<DownloadObjectOutcome | "contended">((resolve, reject) => {
					const detachAbort = () => {
						if (onWaitAbort) {
							signal.removeEventListener("abort", onWaitAbort);
							onWaitAbort = undefined;
						}
					};
					job.promise.then(
						(val) => {
							detachAbort();
							resolve(val);
						},
						(err) => {
							detachAbort();
							reject(err);
						},
					);
					if (signal.aborted) {
						releaseWaiter({ value: signal.reason });
						reject(signal.reason);
						return;
					}
					onWaitAbort = () => {
						onWaitAbort = undefined;
						releaseWaiter({ value: signal.reason });
						reject(signal.reason);
					};
					signal.addEventListener("abort", onWaitAbort, { once: true });
				});
			}
			return await job.promise;
		} finally {
			if (onWaitAbort) signal!.removeEventListener("abort", onWaitAbort);
			releaseWaiter();
		}
	};

	const downloadShardShared = async (shard: PackShard, signal?: AbortSignal, ifAvailable = false): Promise<boolean> => {
		for (;;) {
			signal?.throwIfAborted();
			opts.signal?.throwIfAborted();
			if (cachedShards[shard.index]) return true;
			let job = shardInflight.get(shard.sha256);
			if (!job) {
				const jobAbort = new AbortController();
				const readSignal = opts.signal ? AbortSignal.any([opts.signal, jobAbort.signal]) : jobAbort.signal;
				const created: SharedShardDownload = {
					promise: Promise.resolve("downloaded"),
					abort: jobAbort,
					waiters: 0,
					done: false,
				};
				created.promise = tryDownloadFullObject(shard, readSignal, (n) => (p.networkBytes += n), { ifAvailable })
					.then((outcome) => {
						if (outcome !== "contended") commitVerifiedShard(shard.sha256, outcome === "cached");
						return outcome;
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
			const outcome = await waitForShardDownload(shard.sha256, job, signal);
			if (outcome !== "contended") return true;
			if (ifAvailable) return false;
		}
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

		const bgConc = Math.max(1, Math.min(8, fillOpts.concurrency ?? 4));
		const ctrl = new AbortController();
		const signals = [ctrl.signal];
		if (opts.signal) signals.push(opts.signal);
		if (fillOpts.signal) signals.push(fillOpts.signal);
		const signal = AbortSignal.any(signals);
		signal.addEventListener("abort", wakeBgWaiters, { once: true });
		bgRunning = true;
		let cursor = 0;
		const deferredIndices: number[] = [];
		let deferredCursor = 0;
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
				let idx: number;
				let ifAvailable: boolean;
				if (cursor < missingIndices.length) {
					idx = missingIndices[cursor++]!;
					ifAvailable = true;
				} else if (deferredCursor < deferredIndices.length) {
					idx = deferredIndices[deferredCursor++]!;
					ifAvailable = false;
				} else {
					return;
				}
				if (cachedShards[idx]) continue;
				const shard = manifest.shards[idx]!;
				try {
					const done = await downloadShardShared(shard, signal, ifAvailable);
					if (!done) deferredIndices.push(idx);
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
			let free: number | undefined;
		try {
			free = await freeBytes(signal);
		} catch (error) {
			if (signal.aborted) return;
			throw error;
		}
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
		const callerSignal = opts.signal && hydrateOpts.signal && opts.signal !== hydrateOpts.signal
			? AbortSignal.any([opts.signal, hydrateOpts.signal])
			: opts.signal ?? hydrateOpts.signal;
		const free = await freeBytes(callerSignal);
		callerSignal?.throwIfAborted();
		// Another fill may have committed shards while the quota estimate was pending.
		const needed = missingShardBytes(missingIndices);
		if (tooFullFor(needed, free)) throw storageFullError(needed, free);

		const conc = Math.max(1, Math.min(8, hydrateOpts.concurrency ?? 8));
		const failAbort = new AbortController();
		const workerSignal = callerSignal ? AbortSignal.any([callerSignal, failAbort.signal]) : failAbort.signal;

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
		const deferredIndices: number[] = [];
		let deferredCursor = 0;

		try {
			await runFailFastPool(
				Math.min(conc, missingIndices.length),
				callerSignal,
				async (runSignal) => {
					let idx: number;
					let ifAvailable: boolean;
					if (cursor < missingIndices.length) {
						idx = missingIndices[cursor++]!;
						ifAvailable = true;
					} else if (deferredCursor < deferredIndices.length) {
						idx = deferredIndices[deferredCursor++]!;
						ifAvailable = false;
					} else {
						return false;
					}
					if (cachedShards[idx]) return true;
					const shard = manifest.shards[idx]!;
					const done = await downloadShardShared(shard, runSignal, ifAvailable);
					if (!done) deferredIndices.push(idx);
					return true;
				},
				failAbort,
			);
			const snap = getCacheState();
			hydrateOpts.onProgress?.(snap);
			return snap;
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

	const openBulkReader = opts.storage.openBulkReader
		? (readerOpts?: OpenBulkReaderOptions): PackBulkReader => {
				const storageReader = opts.storage.openBulkReader!(readerOpts);
				const closeController = new AbortController();
				const closeSignal = closeController.signal;
				return {
					fallbackRangeCount: storageReader.fallbackRangeCount,
					recycleBatch: storageReader.recycleBatch?.bind(storageReader),
					async readTensorSlice(globalOffset, length, readOpts) {
						const requestSignal = readOpts?.signal;
						const callerSignal =
							opts.signal && requestSignal && opts.signal !== requestSignal
								? AbortSignal.any([opts.signal, requestSignal])
								: opts.signal ?? requestSignal;
						callerSignal?.throwIfAborted();
						if (closeSignal.aborted) return readTensorSlice(globalOffset, length, readOpts);
						const signal = callerSignal ? AbortSignal.any([callerSignal, closeSignal]) : closeSignal;
						if (!Number.isSafeInteger(globalOffset) || !Number.isSafeInteger(length) || globalOffset < 0 || length < 0) {
							throw new RangeError(`Invalid slice [${globalOffset}, ${globalOffset + length})`);
						}
						if (length === 0) return new Uint8Array(0);
						const end = globalOffset + length;
						if (end > totalShardBytes) {
							throw new RangeError(`Range [${globalOffset}, ${end}) exceeds pack size ${totalShardBytes}`);
						}
						const firstIdx = Math.floor(globalOffset / manifest.shardBytes);
						const lastIdx = Math.floor((end - 1) / manifest.shardBytes);
						for (let s = firstIdx; s <= lastIdx; s++) {
							if (!cachedShards[s]) return readTensorSlice(globalOffset, length, { signal });
						}
						try {
							if (firstIdx === lastIdx) {
								const sh = manifest.shards[firstIdx]!;
								const chunk = await storageReader.readRange(
									sh.sha256,
									sh.bytes,
									globalOffset - firstIdx * manifest.shardBytes,
									length,
									{ signal },
								);
								signal.throwIfAborted();
								if (chunk.byteLength !== length) {
									throw new Error(`Stored bulk slice returned ${chunk.byteLength} bytes, expected ${length}`);
								}
								return chunk;
							}
							const out = new Uint8Array(length);
							for (let pos = globalOffset; pos < end; ) {
								signal.throwIfAborted();
								const idx = Math.floor(pos / manifest.shardBytes);
								const sh = manifest.shards[idx]!;
								const from = pos - idx * manifest.shardBytes;
								const take = Math.min(idx * manifest.shardBytes + sh.bytes - pos, end - pos);
								const chunk = await storageReader.readRange(
									sh.sha256,
									sh.bytes,
									from,
									take,
									{ signal },
								);
								signal.throwIfAborted();
								if (chunk.byteLength !== take) {
									throw new Error(`Stored bulk slice returned ${chunk.byteLength} bytes, expected ${take}`);
								}
								out.set(chunk, pos - globalOffset);
								storageReader.recycleBatch?.([chunk]);
								pos += take;
							}
							return out;
						} catch {
							signal.throwIfAborted();
							// Fall back to readTensorSlice so CachedShardUnavailableError can invalidate & recover from mirrors.
							return readTensorSlice(globalOffset, length, { signal });
						}
					},
					async readTensorSlices(slices, readOpts) {
						const requestSignal = readOpts?.signal;
						const callerSignal =
							opts.signal && requestSignal && opts.signal !== requestSignal
								? AbortSignal.any([opts.signal, requestSignal])
								: opts.signal ?? requestSignal;
						callerSignal?.throwIfAborted();
						if (slices.length === 0) return [];
						if (readOpts?.cachedOnly && (closeSignal.aborted || !storageReader.readRanges)) {
							throw new Error("Cached batch reader unavailable");
						}
						if (closeSignal.aborted) {
							return readTensorSlices(slices, readOpts);
						}
						const signal = callerSignal ? AbortSignal.any([callerSignal, closeSignal]) : closeSignal;
						if (!storageReader.readRanges) return readTensorSlices(slices, { signal });
						for (let i = 0; i < slices.length; i++) {
							const s = slices[i]!;
							checkTensorRange(s.globalOffset, s.length);
						}
						const results = new Array<Uint8Array>(slices.length);
						const shardReqs: ChunkByteRangeRequest[] = [];
						const singleBindings: Array<{ sliceIdx: number; reqIdx: number }> = [];
						const multiBindings: Array<{
							sliceIdx: number;
							totalLength: number;
							parts: Array<{ reqIdx: number; dstOffset: number; length: number }>;
						}> = [];
						const batchedSliceIndices: number[] = [];
						const fallbackIndices: number[] = [];

						for (let sIdx = 0; sIdx < slices.length; sIdx++) {
							const s = slices[sIdx]!;
							if (s.length === 0) {
								results[sIdx] = new Uint8Array(0);
								continue;
							}
							const end = s.globalOffset + s.length;
							const cachedWin = lookupVerifiedWindow(s.globalOffset, end);
							if (cachedWin) {
								results[sIdx] = cachedWin;
								continue;
							}
							const firstIdx = Math.floor(s.globalOffset / manifest.shardBytes);
							const lastIdx = Math.floor((end - 1) / manifest.shardBytes);
							let allCached = true;
							for (let idx = firstIdx; idx <= lastIdx; idx++) {
								if (!cachedShards[idx]) {
									allCached = false;
									break;
								}
							}
							if (!allCached) {
								if (readOpts?.cachedOnly) throw new Error("Batch requires an uncached shard");
								fallbackIndices.push(sIdx);
								continue;
							}
							batchedSliceIndices.push(sIdx);
							if (firstIdx === lastIdx) {
								const sh = manifest.shards[firstIdx]!;
								const reqIdx = shardReqs.length;
								shardReqs.push({
									digest: sh.sha256,
									expectedBytes: sh.bytes,
									offset: s.globalOffset - firstIdx * manifest.shardBytes,
									length: s.length,
								});
								singleBindings.push({ sliceIdx: sIdx, reqIdx });
							} else {
								const parts: Array<{ reqIdx: number; dstOffset: number; length: number }> = [];
								for (let pos = s.globalOffset; pos < end; ) {
									const idx = Math.floor(pos / manifest.shardBytes);
									const sh = manifest.shards[idx]!;
									const from = pos - idx * manifest.shardBytes;
									const take = Math.min(idx * manifest.shardBytes + sh.bytes - pos, end - pos);
									const reqIdx = shardReqs.length;
									shardReqs.push({
										digest: sh.sha256,
										expectedBytes: sh.bytes,
										offset: from,
										length: take,
									});
									parts.push({ reqIdx, dstOffset: pos - s.globalOffset, length: take });
									pos += take;
								}
								multiBindings.push({ sliceIdx: sIdx, totalLength: s.length, parts });
							}
						}

						const waveAbort = new AbortController();
						const waveSignal = AbortSignal.any([signal, waveAbort.signal]);

						const runFallbackSlices = async (indices: readonly number[]): Promise<void> => {
							if (indices.length === 0) return;
							let cursor = 0;
							await runFailFastPool(
								Math.min(8, indices.length),
								signal,
								async (runSignal) => {
									const pos = cursor++;
									if (pos >= indices.length) return false;
									const sIdx = indices[pos]!;
									const s = slices[sIdx]!;
									results[sIdx] = await readTensorSlice(s.globalOffset, s.length, { signal: runSignal });
									return true;
								},
								waveAbort,
							);
						};

						const batchTask =
							shardReqs.length > 0
								? (async () => {
										try {
											const fetched = await storageReader.readRanges!(shardReqs, { signal: waveSignal });
											waveSignal.throwIfAborted();
											if (fetched.length !== shardReqs.length) {
												throw new Error(`Bulk batch range read returned ${fetched.length} chunks, expected ${shardReqs.length}`);
											}
											for (const b of singleBindings) {
												const chunk = fetched[b.reqIdx]!;
												const expectedLen = shardReqs[b.reqIdx]!.length;
												if (chunk.byteLength !== expectedLen) {
													throw new Error(`Stored bulk batch slice returned ${chunk.byteLength} bytes, expected ${expectedLen}`);
												}
												results[b.sliceIdx] = chunk;
											}
											for (const m of multiBindings) {
												const merged = new Uint8Array(m.totalLength);
												for (const part of m.parts) {
													const chunk = fetched[part.reqIdx]!;
													if (chunk.byteLength !== part.length) {
														throw new Error(`Stored bulk batch slice returned ${chunk.byteLength} bytes, expected ${part.length}`);
													}
													merged.set(chunk, part.dstOffset);
												}
												results[m.sliceIdx] = merged;
											}
											if (multiBindings.length > 0 && storageReader.recycleBatch) {
												const returnedBufs = new Set<ArrayBufferLike>();
												for (const b of singleBindings) returnedBufs.add(results[b.sliceIdx]!.buffer);
												const recyclableParts: Uint8Array[] = [];
												for (const m of multiBindings) {
													for (const part of m.parts) {
														const chunk = fetched[part.reqIdx]!;
														if (!returnedBufs.has(chunk.buffer)) recyclableParts.push(chunk);
													}
												}
												if (recyclableParts.length > 0) storageReader.recycleBatch(recyclableParts);
											}
										} catch (err) {
											if (waveSignal.aborted || readOpts?.cachedOnly) throw err;
											// Fall back to per-slice readTensorSlice so CachedShardUnavailableError can invalidate & recover from mirrors.
											await runFallbackSlices(batchedSliceIndices);
										}
									})()
								: Promise.resolve();

						const uncachedTask = runFallbackSlices(fallbackIndices);
						try {
							await Promise.all([batchTask, uncachedTask]);
						} catch (err) {
							waveAbort.abort(err);
							await Promise.allSettled([batchTask, uncachedTask]);
							throw err;
						}
						signal.throwIfAborted();
						return results;
					},
					close() {
						if (closeSignal.aborted) return;
						closeController.abort(new DOMException("Pack bulk reader closed", "AbortError"));
						storageReader.close();
					},
				};
			}
		: undefined;

	return {
		manifest,
		manifestSha256,
		source,
		progress: { ...p },
		readObject,
		readGlobal: (globalOffset, length, readOpts) => readTensorSlice(globalOffset, length, readOpts),
		readTensorSlice,
		readTensorSlices,
		...(openBulkReader ? { openBulkReader } : {}),
		wasMetadataVerified: (which) => Object.hasOwn(manifest.files, which) && verifiedMetadata.has(manifest.files[which]!.sha256),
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

const OPFS_SAH_READ_MIN_REQUESTS = 24;
const OPFS_SAH_READ_MAX_WORKERS = 4;
const OPFS_SAH_READ_MAX_WORKER_BYTES = 4 * 1024 * 1024;
const OPFS_SAH_READ_MAX_WAVE_BYTES = OPFS_SAH_READ_MAX_WORKERS * OPFS_SAH_READ_MAX_WORKER_BYTES;
const OPFS_SAH_WRITE_MIN_BYTES = 4 * 1024 * 1024;
const OPFS_SAH_WRITE_CHUNK_BYTES = 8 * 1024 * 1024;
const OPFS_SAH_BULK_DEFAULT_HANDLES = 24;
const OPFS_SAH_BULK_MAX_HANDLES = 64;
const OPFS_SAH_BULK_BATCH_MAX_BYTES = 32 * 1024 * 1024;
const OPFS_SAH_BULK_MIN_IDLE_MS = 50;
const OPFS_SAH_BULK_MAX_IDLE_MS = 600_000;
const OPFS_SAH_BULK_DEFAULT_TIMEOUT_MS = 10_000;
const OPFS_SAH_BULK_MIN_TIMEOUT_MS = 50;
const OPFS_SAH_BULK_MAX_TIMEOUT_MS = 600_000;
const OPFS_SAH_BULK_DEFAULT_MAX_SPARE_BYTES = 8 * 1024 * 1024;
const OPFS_SAH_BULK_HARD_MAX_SPARE_BYTES = 64 * 1024 * 1024;
const OPFS_SAH_BULK_DEFAULT_MAX_RECYCLE_BUF_BYTES = 2 * 1024 * 1024;
const OPFS_SAH_BULK_HARD_MAX_RECYCLE_BUF_BYTES = 16 * 1024 * 1024;
const OPFS_WRITE_LOCK_RETRY_MS = [15, 35, 75, 150, 250] as const;
const OPFS_PEER_RELEASE_HOLD_MS = 350;

function opfsLeaseChannelName(model: string, profile: string): string {
	return `inkling-opfs-lease:${model}:${profile}`;
}

function makeDomError(name: string, message: string): Error {
	if (typeof DOMException === "function") return new DOMException(message, name);
	const err = new Error(message);
	err.name = name;
	return err;
}

const OPFS_SAH_BULK_READ_WORKER_SOURCE = `
let dir;
const handles = new Map();
const closeDigest = (digest) => {
	const entry = handles.get(digest);
	if (!entry) return;
	handles.delete(digest);
	try { entry.sah.close(); } catch {}
};
const closeAll = () => {
	for (const entry of handles.values()) {
		try { entry.sah.close(); } catch {}
	}
	handles.clear();
};
const listOpenDigests = () => Array.from(handles.keys());
const openEntry = async (dir, digest, maxHandles) => {
	const existing = handles.get(digest);
	if (existing) {
		handles.delete(digest);
		handles.set(digest, existing);
		return { ok: true, entry: existing };
	}
	let h;
	try {
		h = await dir.getFileHandle(digest);
	} catch (err) {
		const name = err && typeof err.name === "string" ? err.name : "";
		if (name === "NotFoundError") return { ok: false, code: "not_found", digest };
		return { ok: false, code: "io_error", digest, name, message: err && err.message ? err.message : String(err) };
	}
	if (!h || typeof h.createSyncAccessHandle !== "function") {
		return { ok: false, code: "sah_unsupported", message: "createSyncAccessHandle unavailable" };
	}
	const limit = maxHandles > 0 ? maxHandles : 24;
	while (handles.size >= limit) {
		const oldestKey = handles.keys().next().value;
		closeDigest(oldestKey);
	}
	let sah;
	try {
		sah = await h.createSyncAccessHandle({ mode: "read-only" });
	} catch (err) {
		const name = err && typeof err.name === "string" ? err.name : "";
		if (name === "NoModificationAllowedError") return { ok: false, code: "lock_busy", digest, name, message: err && err.message ? err.message : String(err) };
		if (name === "NotFoundError") return { ok: false, code: "not_found", digest };
		if (name === "TypeError" || name === "NotSupportedError" || name === "NotAllowedError" || name === "SecurityError") {
			return { ok: false, code: "sah_unsupported", name, message: err && err.message ? err.message : String(err) };
		}
		return { ok: false, code: "io_error", digest, name, message: err && err.message ? err.message : String(err) };
	}
	let size;
	try {
		size = sah.getSize();
	} catch (err) {
		try { sah.close(); } catch {}
		throw err;
	}
	const entry = { sah, size };
	handles.set(digest, entry);
	return { ok: true, entry };
};
self.onmessage = async (ev) => {
	const msg = ev.data;
	try {
		const id = msg.id;
		if (msg.op === "close_digest") {
			closeDigest(msg.digest);
			self.postMessage({ id, ok: true, openDigests: listOpenDigests() });
			return;
		}
		dir ??= msg.dir;
		if (msg.op === "batch") {
			const { maxHandles, totalBytes, groups } = msg;
			const ab = msg.spare && msg.spare.byteLength >= totalBytes ? msg.spare : new ArrayBuffer(totalBytes);
			const u8 = new Uint8Array(ab, 0, totalBytes);
			for (let gi = 0; gi < groups.length; gi++) {
				const g = groups[gi];
				const res = await openEntry(dir, g.digest, maxHandles);
				if (!res.ok) {
					self.postMessage({ id, ok: false, code: res.code, digest: res.digest, name: res.name, message: res.message, openDigests: listOpenDigests() });
					return;
				}
				const entry = res.entry;
				if (g.expectedBytes >= 0 && entry.size !== g.expectedBytes) {
					const actual = entry.size;
					closeDigest(g.digest);
					self.postMessage({ id, ok: false, code: "size_mismatch", digest: g.digest, actual, expected: g.expectedBytes, openDigests: listOpenDigests() });
					return;
				}
				if (g.maxEnd > entry.size) {
					const actual = entry.size;
					closeDigest(g.digest);
					self.postMessage({ id, ok: false, code: "range_exceeds", digest: g.digest, actual, end: g.maxEnd, openDigests: listOpenDigests() });
					return;
				}
				const segs = g.segs;
				for (let si = 0; si < segs.length; si += 3) {
					const off = segs[si];
					const len = segs[si + 1];
					const dst = segs[si + 2];
					let got = 0;
					while (got < len) {
						const n = entry.sah.read(u8.subarray(dst + got, dst + len), { at: off + got });
						if (!(n > 0)) break;
						got += n;
					}
					if (got !== len) {
						closeDigest(g.digest);
						self.postMessage({ id, ok: false, code: "short_read", digest: g.digest, got, expected: len, openDigests: listOpenDigests() });
						return;
					}
				}
			}
			self.postMessage({ id, ok: true, buffer: ab, openDigests: listOpenDigests() }, [ab]);
			return;
		}
		const { maxHandles, digest, expectedBytes, offset, length } = msg;
		const res = await openEntry(dir, digest, maxHandles);
		if (!res.ok) {
			self.postMessage({ id, ok: false, code: res.code, digest: res.digest, name: res.name, message: res.message, openDigests: listOpenDigests() });
			return;
		}
		const entry = res.entry;
		if (expectedBytes >= 0 && entry.size !== expectedBytes) {
			const actual = entry.size;
			closeDigest(digest);
			self.postMessage({ id, ok: false, code: "size_mismatch", digest, actual, expected: expectedBytes, openDigests: listOpenDigests() });
			return;
		}
		if (offset + length > entry.size) {
			const actual = entry.size;
			closeDigest(digest);
			self.postMessage({ id, ok: false, code: "range_exceeds", digest, actual, end: offset + length, openDigests: listOpenDigests() });
			return;
		}
		const ab = msg.spare && msg.spare.byteLength === length ? msg.spare : new ArrayBuffer(length);
		const u8 = new Uint8Array(ab);
		let got = 0;
		while (got < length) {
			const n = entry.sah.read(u8.subarray(got), { at: offset + got });
			if (!(n > 0)) break;
			got += n;
		}
		if (got !== length) {
			closeDigest(digest);
			self.postMessage({ id, ok: false, code: "short_read", digest, got, expected: length, openDigests: listOpenDigests() });
			return;
		}
		self.postMessage({ id, ok: true, buffer: ab, openDigests: listOpenDigests() }, [ab]);
	} catch (err) {
		closeAll();
		const name = err && typeof err.name === "string" ? err.name : "";
		self.postMessage({ id: msg && msg.id, ok: false, code: "io_error", digest: msg && msg.digest, name, message: err && err.message ? err.message : String(err), openDigests: listOpenDigests() });
	}
};
`;

const OPFS_SAH_WRITE_WORKER_SOURCE = `
let active = null;
const cleanup = async () => {
	if (!active) return;
	const { dir, tmpName, sah } = active;
	active = null;
	if (sah) {
		try { sah.close(); } catch {}
	}
	await dir.removeEntry(tmpName).catch(() => {});
};
const classifyWriteErr = (err) => {
	const name = err && typeof err.name === "string" ? err.name : "";
	const message = err && err.message ? err.message : String(err);
	if (name === "QuotaExceededError" || /quota/i.test(message)) return { code: "quota_exceeded", name: "QuotaExceededError", message };
	if (name === "NoModificationAllowedError") return { code: "lock_busy", name, message };
	if (name === "TypeError" || name === "NotSupportedError" || name === "NotAllowedError" || name === "SecurityError") {
		return { code: "sah_unsupported", name, message };
	}
	return { code: "io_error", name, message };
};
const handleMessage = async (ev) => {
	const msg = ev.data;
	try {
		if (msg.op === "begin") {
			const tmpHandle = await msg.dir.getFileHandle(msg.tmpName, { create: true });
			if (!tmpHandle || typeof tmpHandle.createSyncAccessHandle !== "function" || typeof tmpHandle.move !== "function") {
				await msg.dir.removeEntry(msg.tmpName).catch(() => {});
				self.postMessage({ id: msg.id, ok: false, code: "sah_unsupported", message: "SyncAccessHandle or move unavailable" });
				return;
			}
			let sah;
			try {
				sah = await tmpHandle.createSyncAccessHandle();
			} catch (err) {
				await msg.dir.removeEntry(msg.tmpName).catch(() => {});
				const info = classifyWriteErr(err);
				self.postMessage({ id: msg.id, ok: false, ...info });
				return;
			}
			active = { dir: msg.dir, digest: msg.digest, tmpName: msg.tmpName, tmpHandle, sah };
			sah.truncate(0);
			self.postMessage({ id: msg.id, ok: true });
			return;
		}
		if (msg.op === "chunk") {
			if (!active) throw new Error("Write session not initialized");
			const u8 = new Uint8Array(msg.buffer);
			let written = 0;
			while (written < u8.byteLength) {
				const n = active.sah.write(u8.subarray(written), { at: msg.offset + written });
				if (!(n > 0)) throw new Error("Short OPFS SyncAccessHandle write");
				written += n;
			}
			if (written !== u8.byteLength) throw new Error("Short OPFS SyncAccessHandle write");
			self.postMessage({ id: msg.id, ok: true });
			return;
		}
		if (msg.op === "commit") {
			if (!active) throw new Error("Write session not initialized");
			const cur = active;
			if (cur.sah) {
				try {
					cur.sah.flush();
				} finally {
					try { cur.sah.close(); } catch {}
					cur.sah = null;
				}
			}
			try {
				await cur.tmpHandle.move(cur.digest);
			} catch (err) {
				const info = classifyWriteErr(err);
				if (info.code === "lock_busy") {
					// Keep staged tmpHandle intact so caller can coordinate handle release and retry move without re-streaming.
					self.postMessage({ id: msg.id, ok: false, ...info });
					return;
				}
				active = null;
				await cur.dir.removeEntry(cur.tmpName).catch(() => {});
				throw err;
			}
			active = null;
			self.postMessage({ id: msg.id, ok: true });
			return;
		}
		if (msg.op === "abort") {
			await cleanup();
			self.postMessage({ id: msg.id, ok: true });
			return;
		}
		throw new Error("Unknown write op");
	} catch (err) {
		await cleanup();
		const info = classifyWriteErr(err);
		self.postMessage({ id: msg && msg.id, ok: false, ...info });
	}
};
let messageChain = Promise.resolve();
self.onmessage = (ev) => {
	const next = messageChain.then(() => handleMessage(ev));
	messageChain = next.catch(() => {});
	return next;
};
`;

const OPFS_SAH_READ_WORKER_SOURCE = `
self.onmessage = async (ev) => {
	const msg = ev.data;
	try {
		const dir = msg.dir;
		const groups = msg.groups;
		const outBuf = new ArrayBuffer(msg.totalBytes);
		const outU8 = new Uint8Array(outBuf);
		for (let gi = 0; gi < groups.length; gi++) {
			const g = groups[gi];
			let h;
			try {
				h = await dir.getFileHandle(g.digest);
			} catch (err) {
				const name = err && typeof err.name === "string" ? err.name : "";
				if (name === "NotFoundError") {
					self.postMessage({ id: msg.id, ok: false, code: "not_found", digest: g.digest });
					return;
				}
				self.postMessage({ id: msg.id, ok: false, code: "io_error", digest: g.digest, name, message: err && err.message ? err.message : String(err) });
				return;
			}
			if (!h || typeof h.createSyncAccessHandle !== "function") {
				self.postMessage({ id: msg.id, ok: false, code: "sah_unsupported", message: "createSyncAccessHandle unavailable" });
				return;
			}
			let sah;
			try {
				sah = await h.createSyncAccessHandle({ mode: "read-only" });
			} catch (err) {
				const name = err && typeof err.name === "string" ? err.name : "";
				if (name === "NoModificationAllowedError") {
					self.postMessage({ id: msg.id, ok: false, code: "lock_busy", digest: g.digest, name, message: err && err.message ? err.message : String(err) });
					return;
				}
				if (name === "NotFoundError") {
					self.postMessage({ id: msg.id, ok: false, code: "not_found", digest: g.digest });
					return;
				}
				if (name === "TypeError" || name === "NotSupportedError" || name === "NotAllowedError" || name === "SecurityError") {
					self.postMessage({ id: msg.id, ok: false, code: "sah_unsupported", name, message: err && err.message ? err.message : String(err) });
					return;
				}
				self.postMessage({ id: msg.id, ok: false, code: "io_error", digest: g.digest, name, message: err && err.message ? err.message : String(err) });
				return;
			}
			try {
				const sz = sah.getSize();
				if (g.expectedBytes >= 0 && sz !== g.expectedBytes) {
					self.postMessage({ id: msg.id, ok: false, code: "size_mismatch", digest: g.digest, actual: sz, expected: g.expectedBytes });
					return;
				}
				if (g.expectedBytes < 0 && g.maxEnd > sz) {
					self.postMessage({ id: msg.id, ok: false, code: "range_exceeds", digest: g.digest, actual: sz, end: g.maxEnd });
					return;
				}
				const segs = g.segs;
				for (let si = 0; si < segs.length; si += 3) {
					const off = segs[si];
					const len = segs[si + 1];
					const dst = segs[si + 2];
					let got = 0;
					while (got < len) {
						const n = sah.read(outU8.subarray(dst + got, dst + len), { at: off + got });
						if (!(n > 0)) break;
						got += n;
					}
					if (got !== len) {
						self.postMessage({ id: msg.id, ok: false, code: "short_read", digest: g.digest, got, expected: len });
						return;
					}
				}
			} finally {
				try { sah.close(); } catch {}
			}
		}
		self.postMessage({ id: msg.id, ok: true, buffer: outBuf }, [outBuf]);
	} catch (err) {
		const name = err && typeof err.name === "string" ? err.name : "";
		self.postMessage({ id: msg.id, ok: false, code: "io_error", name, message: err && err.message ? err.message : String(err) });
	}
};
`;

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
	const doDelete = async (retryBusy = false): Promise<RemoveOpfsPackResult> => {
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
			// Chrome can briefly retain worker file handles after bulk reader close.
			// Only retry while the exclusive lock prevents another tab reopening the profile.
			if (retryBusy && errorName(e) === "NoModificationAllowedError") {
				return doDelete();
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
				return doDelete(true);
			},
		);
	} catch {
		return { removed: false, reason: "lock-error" };
	}
}

function validateOpfsBatchRanges(requests: readonly ChunkByteRangeRequest[]): Map<string, number> {
	const expectedByDigest = new Map<string, number>();
	for (const r of requests) {
		if (!HEX64.test(r.digest)) throw new Error("Invalid object digest");
		if (
			!Number.isSafeInteger(r.offset) ||
			!Number.isSafeInteger(r.length) ||
			r.offset < 0 ||
			r.length < 0 ||
			!Number.isSafeInteger(r.offset + r.length) ||
			(r.expectedBytes !== undefined &&
				(!Number.isSafeInteger(r.expectedBytes) || r.expectedBytes < 0 || r.offset + r.length > r.expectedBytes))
		) {
			throw new RangeError("Invalid stored object byte range");
		}
		if (r.expectedBytes !== undefined) {
			const prevExpected = expectedByDigest.get(r.digest);
			if (prevExpected !== undefined && prevExpected !== r.expectedBytes) {
				throw new RangeError(
					`Conflicting expectedBytes for ${r.digest}: ${prevExpected} vs ${r.expectedBytes}`,
				);
			}
			expectedByDigest.set(r.digest, r.expectedBytes);
		}
	}
	for (const r of requests) {
		if (r.expectedBytes === undefined) {
			const expected = expectedByDigest.get(r.digest);
			if (expected !== undefined && r.offset + r.length > expected) {
				throw new RangeError("Invalid stored object byte range");
			}
		}
	}
	return expectedByDigest;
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
	const locks = opts?.locks ?? (!root && typeof navigator !== "undefined" ? navigator.locks : undefined);
	if (opts?.sharedLock !== false && (!root || opts?.locks)) {
		await holdSharedOpfsPackLock(model, profile, locks);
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
	let sahBatchReadDisabled = false;
	let sahBulkReadDisabled = false;
	/** Store-wide count of bulk-reader ranges served by File reads instead of worker SAHs. */
	let bulkFallbackRanges = 0;
	const fallbackRangeCount = () => bulkFallbackRanges;
	let sahWriteDisabled = false;
	let sahWriteNonce = 0;
	let sahWriteMsgNonce = 0;
	const OPFS_SAH_WRITE_POOL_MAX = 4;
	const OPFS_SAH_WRITE_IDLE_MS = 15_000;
	let sahWriteWorkerUrl: string | null = null;
	const idleSahWriteWorkers: Worker[] = [];
	let sahWriteIdleTimer: ReturnType<typeof setTimeout> | null = null;
	const reapIdleSahWriteWorkers = () => {
		if (sahWriteIdleTimer !== null) {
			clearTimeout(sahWriteIdleTimer);
			sahWriteIdleTimer = null;
		}
		while (idleSahWriteWorkers.length > 0) {
			const w = idleSahWriteWorkers.pop()!;
			try {
				w.terminate();
			} catch {
				// Ignore teardown error.
			}
		}
		if (sahWriteWorkerUrl) {
			try {
				URL.revokeObjectURL(sahWriteWorkerUrl);
			} catch {
				// Ignore revoke error.
			}
			sahWriteWorkerUrl = null;
		}
	};
	const scheduleSahWriteReap = () => {
		if (sahWriteIdleTimer !== null) clearTimeout(sahWriteIdleTimer);
		if (idleSahWriteWorkers.length === 0) {
			sahWriteIdleTimer = null;
			return;
		}
		sahWriteIdleTimer = setTimeout(reapIdleSahWriteWorkers, OPFS_SAH_WRITE_IDLE_MS);
		if (typeof (sahWriteIdleTimer as unknown as { unref?: () => void }).unref === "function") {
			(sahWriteIdleTimer as unknown as { unref: () => void }).unref();
		}
	};
	const acquireSahWriteWorker = (): Worker => {
		const pooled = idleSahWriteWorkers.pop();
		if (pooled) {
			if (idleSahWriteWorkers.length === 0 && sahWriteIdleTimer !== null) {
				clearTimeout(sahWriteIdleTimer);
				sahWriteIdleTimer = null;
			}
			return pooled;
		}
		if (!sahWriteWorkerUrl) {
			sahWriteWorkerUrl = URL.createObjectURL(new Blob([OPFS_SAH_WRITE_WORKER_SOURCE], { type: "text/javascript" }));
		}
		return new Worker(sahWriteWorkerUrl);
	};
	const releaseSahWriteWorker = (w: Worker, healthy: boolean) => {
		if (!healthy || sahWriteDisabled || idleSahWriteWorkers.length >= OPFS_SAH_WRITE_POOL_MAX) {
			try {
				w.terminate();
			} catch {
				// Ignore teardown error.
			}
			if (sahWriteDisabled && idleSahWriteWorkers.length === 0) {
				reapIdleSahWriteWorkers();
			}
			return;
		}
		idleSahWriteWorkers.push(w);
		scheduleSahWriteReap();
	};
	let leaseReqNonce = 0;
	const leaseChannelName = opfsLeaseChannelName(model, profile);
	const committingDigests = new Map<string, number>();
	const activeBulkReaders = new Set<{
		releaseDigest(digest: string): Promise<void>;
		resumeDigest(digest: string): void;
		drain(): void;
	}>();

	const isDigestCommitting = (digest: string): boolean => (committingDigests.get(digest) ?? 0) > 0;

	const withLocalCommitBarrier = async <T>(digest: string, run: () => Promise<T>): Promise<T> => {
		committingDigests.set(digest, (committingDigests.get(digest) ?? 0) + 1);
		try {
			if (activeBulkReaders.size > 0) {
				await Promise.all([...activeBulkReaders].map((r) => r.releaseDigest(digest)));
			}
			return await run();
		} finally {
			const left = (committingDigests.get(digest) ?? 0) - 1;
			if (left <= 0) committingDigests.delete(digest);
			else committingDigests.set(digest, left);
			if (left <= 0 && activeBulkReaders.size > 0) {
				for (const r of activeBulkReaders) r.resumeDigest(digest);
			}
		}
	};

	const createPeerReleaseCoordinator = (digest: string) => {
		let ch: BroadcastChannel | null = null;
		const ensureChannel = (): BroadcastChannel | null => {
			if (ch) return ch;
			if (typeof BroadcastChannel !== "function") return null;
			try {
				ch = new BroadcastChannel(leaseChannelName);
				return ch;
			} catch {
				return null;
			}
		};
		return {
			async requestRelease(waitMs: number): Promise<void> {
				const bc = ensureChannel();
				if (!bc) {
					await new Promise<void>((r) => setTimeout(r, waitMs));
					return;
				}
				const reqId = `${Date.now().toString(36)}-${++leaseReqNonce}-${Math.random().toString(36).slice(2, 8)}`;
				await new Promise<void>((resolve) => {
					let done = false;
					const finish = () => {
						if (done) return;
						done = true;
						clearTimeout(timer);
						bc.removeEventListener("message", onMsg);
						resolve();
					};
					const onMsg = (ev: MessageEvent) => {
						const d = ev.data as { type?: unknown; reqId?: unknown } | null;
						if (d && d.type === "release_digest_ack" && d.reqId === reqId) {
							finish();
						}
					};
					const timer = setTimeout(finish, waitMs);
					bc.addEventListener("message", onMsg);
					try {
						bc.postMessage({ type: "release_digest", digest, reqId });
					} catch {
						finish();
					}
				});
			},
			close(): void {
				if (!ch) return;
				const activeCh = ch;
				ch = null;
				try {
					activeCh.postMessage({ type: "release_digest_done", digest });
				} catch {
					// Ignore teardown postMessage failure.
				}
				try {
					activeCh.close();
				} catch {
					// Ignore teardown close failure.
				}
			},
		};
	};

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

	const getFile = async (digest: string, forceFresh = false, signal?: AbortSignal): Promise<File | undefined> => {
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
			signal?.throwIfAborted();
			if (!h) return undefined;
			let file: File;
			try {
				file = await h.getFile();
			} catch (e) {
				signal?.throwIfAborted();
				if (!isStaleOpfsFileError(e)) throw e;
				// A detached lookup may still retry for its readers, but it no
				// longer owns the cache populated by the next lookup.
				if ((writeEpoch.get(digest) ?? 0) === epoch) {
					handleCache.delete(digest);
					fileCache.delete(digest);
				}
				h = await getFreshHandle(digest);
				signal?.throwIfAborted();
				if (!h) return undefined;
				try {
					file = await h.getFile();
				} catch (retryErr) {
					if (isNotFoundError(retryErr)) return undefined;
					throw retryErr;
				}
			}
			signal?.throwIfAborted();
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

	// File snapshots can be shared across callers. Cancel only this caller's wait.
	const waitForRangeRead = async <T>(pending: Promise<T>, signal?: AbortSignal, lookupDigest?: string): Promise<T> => {
		if (!signal) return pending;
		const job = lookupDigest && inFlightFiles.get(lookupDigest);
		let cancel!: () => void;
		const aborted = new Promise<never>((_, reject) => {
			cancel = () => {
				// Existing readers retain the promise. Let retries start a new lookup
				// and keep late results from replacing the newer snapshot.
				if (lookupDigest && job && inFlightFiles.get(lookupDigest) === job && !fileCache.has(lookupDigest)) {
					bumpEpoch(lookupDigest);
				}
				reject(signal.reason);
			};
			if (signal.aborted) cancel();
			else signal.addEventListener("abort", cancel, { once: true });
		});
		try {
			return await Promise.race([pending, aborted]);
		} finally {
			signal.removeEventListener("abort", cancel);
		}
	};

	const readFileRangeWithRetry = async (
		digest: string,
		offset: number,
		length: number,
		expectedBytes?: number,
		signal?: AbortSignal,
		kind?: "bulk",
	): Promise<Uint8Array> => {
		signal?.throwIfAborted();
		for (let attempt = 0; attempt < 2; attempt++) {
			signal?.throwIfAborted();
			const forceFresh = attempt === 1;
			const hadCached =
				!forceFresh &&
				(fileCache.has(digest) || handleCache.has(digest) || inFlightFiles.has(digest) || inFlightHandles.has(digest));
			const file = await waitForRangeRead(getFile(digest, forceFresh), signal, forceFresh ? undefined : digest);
			signal?.throwIfAborted();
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
				const bytes = new Uint8Array(await waitForRangeRead(slice.arrayBuffer(), signal));
				signal?.throwIfAborted();
				if (kind === "bulk") bulkFallbackRanges++;
				return bytes;
			} catch (e) {
				signal?.throwIfAborted();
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
		async size(digest, signal) {
			// Always probe fresh so external deletions/truncations are reflected immediately while still warming the cache.
			if (!signal) return (await getFile(digest, true))?.size;
			signal.throwIfAborted();
			// Native OPFS calls cannot be cancelled. Stop waiting and prevent late cache updates.
			let onAbort!: () => void;
			const aborted = new Promise<never>((_, reject) => {
				onAbort = () => reject(signal.reason);
				signal.addEventListener("abort", onAbort, { once: true });
			});
			try {
				return (await Promise.race([getFile(digest, true, signal), aborted]))?.size;
			} finally {
				signal.removeEventListener("abort", onAbort);
			}
		},
		async openRecoverySnapshot(digest) {
			const handle = await getFreshHandle(digest);
			if (!handle) throw new Error(`Missing object ${digest}`);
			return handle.getFile();
		},
		async read(digest, signal) {
			signal?.throwIfAborted();
			for (let attempt = 0; attempt < 2; attempt++) {
				signal?.throwIfAborted();
				const forceFresh = attempt === 1;
				// Shared lookups detach on cancel the same way range reads do.
				// The byte read passes no digest, so a stalled body does not drop the snapshot.
				const file = await waitForRangeRead(getFile(digest, forceFresh), signal, forceFresh ? undefined : digest);
				signal?.throwIfAborted();
				if (!file) throw new DOMException(`Missing object ${digest}`, "NotFoundError");
				try {
					const bytes = new Uint8Array(await waitForRangeRead(file.arrayBuffer(), signal));
					signal?.throwIfAborted();
					return bytes;
				} catch (e) {
					signal?.throwIfAborted();
					if (isStaleOpfsFileError(e)) {
						bumpEpoch(digest);
						if (!forceFresh) continue;
					}
					throw e;
				}
			}
			throw new Error(`Missing object ${digest}`);
		},
		async readRange(digest, expectedBytes, offset, length, readOpts) {
			const signal = readOpts?.signal;
			signal?.throwIfAborted();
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
			return readFileRangeWithRetry(digest, offset, length, expectedBytes, signal);
		},
		async readSlice(digest, offset, length, signal) {
			if (!Number.isSafeInteger(offset) || !Number.isSafeInteger(length) || offset < 0 || length < 0) {
				throw new RangeError(`Invalid slice [${offset}, ${offset + length})`);
			}
			return readFileRangeWithRetry(digest, offset, length, undefined, signal);
		},
		async readRanges(requests, readOpts) {
			const signal = readOpts?.signal;
			signal?.throwIfAborted();
			if (requests.length === 0) return [];
			const expectedByDigest = validateOpfsBatchRanges(requests);

			const readIndicesFallback = async (indices: readonly number[], out: Uint8Array[]): Promise<void> => {
				if (indices.length === 0) return;
				let cursor = 0;
				await runFailFastPool(Math.min(8, indices.length), signal, async (runSignal) => {
					const pos = cursor++;
					if (pos >= indices.length) return false;
					const idx = indices[pos]!;
					const r = requests[idx]!;
					const chunk = await readFileRangeWithRetry(
						r.digest,
						r.offset,
						r.length,
						r.expectedBytes ?? expectedByDigest.get(r.digest),
						runSignal,
					);
					runSignal.throwIfAborted();
					out[idx] = chunk;
					return true;
				});
			};

			const out = new Array<Uint8Array>(requests.length);
			const smallIndices: number[] = [];
			const largeIndices: number[] = [];
			let smallNonEmptyCount = 0;
			for (let i = 0; i < requests.length; i++) {
				const r = requests[i]!;
				if (r.length > OPFS_SAH_READ_MAX_WORKER_BYTES) {
					largeIndices.push(i);
				} else {
					smallIndices.push(i);
					if (r.length > 0) smallNonEmptyCount++;
				}
			}

			const canUseSah =
				!sahBatchReadDisabled &&
				smallNonEmptyCount >= OPFS_SAH_READ_MIN_REQUESTS &&
				typeof Worker === "function" &&
				typeof Blob === "function" &&
				typeof URL !== "undefined" &&
				typeof URL.createObjectURL === "function";

			if (!canUseSah) {
				const allIndices = Array.from({ length: requests.length }, (_, i) => i);
				await readIndicesFallback(allIndices, out);
				return out;
			}

			// Group small requests by digest, sort offsets ascending per digest, and chunk each digest to <= 4 MiB sub-groups.
			interface SubGroupItem {
				reqIdx: number;
				offset: number;
				length: number;
			}
			interface SubGroup {
				digest: string;
				expectedBytes: number; // -1 when unspecified
				maxEnd: number;
				totalBytes: number;
				items: SubGroupItem[];
			}
			const byDigest = new Map<string, { expectedBytes: number; items: SubGroupItem[] }>();
			for (const reqIdx of smallIndices) {
				const r = requests[reqIdx]!;
				let entry = byDigest.get(r.digest);
				if (!entry) {
					entry = { expectedBytes: expectedByDigest.get(r.digest) ?? -1, items: [] };
					byDigest.set(r.digest, entry);
				}
				entry.items.push({ reqIdx, offset: r.offset, length: r.length });
			}

			const subGroups: SubGroup[] = [];
			for (const [digest, entry] of byDigest) {
				entry.items.sort((a, b) => a.offset - b.offset);
				let curItems: SubGroupItem[] = [];
				let curBytes = 0;
				let curMaxEnd = 0;
				for (const item of entry.items) {
					if (curItems.length > 0 && curBytes + item.length > OPFS_SAH_READ_MAX_WORKER_BYTES) {
						subGroups.push({
							digest,
							expectedBytes: entry.expectedBytes,
							maxEnd: curMaxEnd,
							totalBytes: curBytes,
							items: curItems,
						});
						curItems = [];
						curBytes = 0;
						curMaxEnd = 0;
					}
					curItems.push(item);
					curBytes += item.length;
					if (item.offset + item.length > curMaxEnd) curMaxEnd = item.offset + item.length;
				}
				if (curItems.length > 0) {
					subGroups.push({
						digest,
						expectedBytes: entry.expectedBytes,
						maxEnd: curMaxEnd,
						totalBytes: curBytes,
						items: curItems,
					});
				}
			}

			// Pack sub-groups into bounded <= 16 MiB waves and <= 4 balanced worker buckets per wave.
			subGroups.sort((a, b) => b.totalBytes - a.totalBytes);
			const waves: SubGroup[][][] = [];
			let curWaveBytes = 0;
			let curWaveGroups: SubGroup[] = [];
			const flushWave = () => {
				if (curWaveGroups.length === 0) return;
				const bucketCount = Math.min(OPFS_SAH_READ_MAX_WORKERS, curWaveGroups.length);
				const buckets: SubGroup[][] = Array.from({ length: bucketCount }, () => []);
				const bucketBytes = new Array<number>(bucketCount).fill(0);
				for (const sg of curWaveGroups) {
					let minI = 0;
					for (let i = 1; i < bucketCount; i++) {
						if (bucketBytes[i]! < bucketBytes[minI]!) minI = i;
					}
					buckets[minI]!.push(sg);
					bucketBytes[minI]! += sg.totalBytes;
				}
				waves.push(buckets);
				curWaveGroups = [];
				curWaveBytes = 0;
			};
			for (const sg of subGroups) {
				if (curWaveGroups.length > 0 && curWaveBytes + sg.totalBytes > OPFS_SAH_READ_MAX_WAVE_BYTES) {
					flushWave();
				}
				curWaveGroups.push(sg);
				curWaveBytes += sg.totalBytes;
			}
			flushWave();

			const maxWorkers = waves.reduce((m, w) => Math.max(m, w.length), 1);
			type SahReply =
				| { id: number; ok: true; buffer: ArrayBuffer }
				| {
						id: number;
						ok: false;
						code: string;
						digest?: string;
						name?: string;
						message?: string;
						actual?: number;
						expected?: number;
						end?: number;
						got?: number;
				  };
			class SahFallbackSignal extends Error {
				constructor(readonly disablePermanently: boolean) {
					super("SAH batch read fallback");
				}
			}

			let blobUrl: string | null = null;
			const workers: Worker[] = [];
			const workerFailed = new WeakSet<Worker>();
			const workerFailListeners = new Map<Worker, (ev: Event) => void>();
			const abortRejectors = new Set<(err: unknown) => void>();
			const terminateAll = () => {
				while (workers.length > 0) {
					const w = workers.pop()!;
					const onFail = workerFailListeners.get(w);
					if (onFail) {
						w.removeEventListener("error", onFail);
						w.removeEventListener("messageerror", onFail);
						workerFailListeners.delete(w);
					}
					try {
						w.terminate();
					} catch {
						// ignore
					}
				}
				if (blobUrl) {
					URL.revokeObjectURL(blobUrl);
					blobUrl = null;
				}
			};
			const onAbort = () => {
				terminateAll();
				const reason = signal?.reason ?? new DOMException("Aborted", "AbortError");
				for (const rej of abortRejectors) rej(reason);
				abortRejectors.clear();
			};
			signal?.addEventListener("abort", onAbort, { once: true });

			let fallbackMode: "none" | "transient" | "permanent" = "none";
			try {
				signal?.throwIfAborted();
				try {
					blobUrl = URL.createObjectURL(new Blob([OPFS_SAH_READ_WORKER_SOURCE], { type: "text/javascript" }));
					for (let i = 0; i < maxWorkers; i++) {
						const w = new Worker(blobUrl);
						const onFail = (ev: Event) => {
							if (typeof ev.preventDefault === "function") ev.preventDefault();
							workerFailed.add(w);
						};
						workerFailListeners.set(w, onFail);
						w.addEventListener("error", onFail);
						w.addEventListener("messageerror", onFail);
						workers.push(w);
					}
				} catch {
					throw new SahFallbackSignal(true);
				}

				const runWorkerBucket = (w: Worker, bucket: SubGroup[], reqId: number): Promise<void> => {
					let bucketTotal = 0;
					const wireGroups = bucket.map((sg) => {
						const segs: number[] = [];
						const baseOff = bucketTotal;
						let rel = 0;
						for (const item of sg.items) {
							if (item.length > 0) {
								segs.push(item.offset, item.length, baseOff + rel);
								rel += item.length;
							}
						}
						bucketTotal += rel;
						return {
							digest: sg.digest,
							expectedBytes: sg.expectedBytes,
							maxEnd: sg.maxEnd,
							segs,
							baseOff,
							sg,
						};
					});

					return new Promise<void>((resolve, reject) => {
						if (signal?.aborted) {
							reject(signal.reason);
							return;
						}
						if (workerFailed.has(w)) {
							reject(new SahFallbackSignal(true));
							return;
						}
						let settled = false;
						const finish = (err?: unknown) => {
							if (settled) return;
							settled = true;
							abortRejectors.delete(finish);
							w.removeEventListener("message", onMessage);
							w.removeEventListener("error", onError);
							w.removeEventListener("messageerror", onError);
							if (err !== undefined) reject(err);
							else resolve();
						};
						abortRejectors.add(finish);
						const onMessage = (ev: MessageEvent<SahReply>) => {
							const d = ev.data as SahReply | null;
							if (!d || typeof d !== "object" || typeof d.id !== "number" || typeof d.ok !== "boolean") {
								workerFailed.add(w);
								finish(new SahFallbackSignal(true));
								return;
							}
							if (d.id !== reqId) return;
							if (d.ok) {
								if (!(d.buffer instanceof ArrayBuffer) || d.buffer.byteLength !== bucketTotal) {
									workerFailed.add(w);
									finish(new SahFallbackSignal(true));
									return;
								}
								const bufU8 = new Uint8Array(d.buffer);
								for (const wg of wireGroups) {
									let rel = 0;
									for (const item of wg.sg.items) {
										if (item.length === 0) {
											out[item.reqIdx] = new Uint8Array(0);
										} else {
											out[item.reqIdx] = bufU8.subarray(wg.baseOff + rel, wg.baseOff + rel + item.length);
											rel += item.length;
										}
									}
								}
								finish();
								return;
							}
							if (d.code === "sah_unsupported") {
								finish(new SahFallbackSignal(true));
								return;
							}
							if (d.code === "lock_busy") {
								finish(new SahFallbackSignal(false));
								return;
							}
							if (d.digest) bumpEpoch(d.digest);
							if (d.code === "not_found") {
								finish(new Error(`Missing object ${d.digest}`));
								return;
							}
							if (d.code === "size_mismatch") {
								finish(new Error(`Stored object ${d.digest} has ${d.actual} bytes, expected ${d.expected}`));
								return;
							}
							if (d.code === "range_exceeds") {
								finish(new RangeError(`Slice end ${d.end} exceeds stored size ${d.actual}`));
								return;
							}
							if (d.code === "short_read") {
								finish(new Error(`Short OPFS read on ${d.digest}: got ${d.got} bytes, expected ${d.expected}`));
								return;
							}
							finish(new SahFallbackSignal(false));
						};
						const onError = (ev: Event) => {
							if (typeof ev.preventDefault === "function") ev.preventDefault();
							finish(new SahFallbackSignal(true));
						};
						w.addEventListener("message", onMessage);
						w.addEventListener("error", onError);
						w.addEventListener("messageerror", onError);
						try {
							w.postMessage({
								id: reqId,
								dir,
								totalBytes: bucketTotal,
								groups: wireGroups.map((wg) => ({
									digest: wg.digest,
									expectedBytes: wg.expectedBytes,
									maxEnd: wg.maxEnd,
									segs: wg.segs,
								})),
							});
						} catch {
							// e.g. DataCloneError on a mock/non-cloneable FileSystemDirectoryHandle: disable SAH for this instance only.
							finish(new SahFallbackSignal(true));
						}
					});
				};

				let nextId = 1;
				for (const wave of waves) {
					signal?.throwIfAborted();
					await Promise.all(wave.map((bucket, bi) => runWorkerBucket(workers[bi]!, bucket, nextId++)));
				}
			} catch (err) {
				if (err instanceof SahFallbackSignal) {
					fallbackMode = err.disablePermanently ? "permanent" : "transient";
				} else {
					throw err;
				}
			} finally {
				signal?.removeEventListener("abort", onAbort);
				abortRejectors.clear();
				terminateAll();
			}

			if (fallbackMode !== "none") {
				if (fallbackMode === "permanent") sahBatchReadDisabled = true;
				const allIndices = Array.from({ length: requests.length }, (_, i) => i);
				await readIndicesFallback(allIndices, out);
				return out;
			}

			if (largeIndices.length > 0) {
				await readIndicesFallback(largeIndices, out);
			}
			return out;
		},
		openBulkReader(readerOpts) {
			const requestedMax = readerOpts?.maxWorkers;
			const maxWorkers =
				typeof requestedMax === "number" && Number.isFinite(requestedMax)
					? Math.max(1, Math.min(OPFS_SAH_READ_MAX_WORKERS, Math.floor(requestedMax)))
					: OPFS_SAH_READ_MAX_WORKERS;
			const requestedHandles = readerOpts?.maxOpenHandles;
			const maxOpenHandles =
				typeof requestedHandles === "number" && Number.isFinite(requestedHandles)
					? Math.max(1, Math.min(OPFS_SAH_BULK_MAX_HANDLES, Math.floor(requestedHandles)))
					: OPFS_SAH_BULK_DEFAULT_HANDLES;
			const requestedIdle = readerOpts?.idleCloseMs;
			const idleCloseMs =
				typeof requestedIdle === "number" && Number.isFinite(requestedIdle) && requestedIdle > 0
					? Math.max(OPFS_SAH_BULK_MIN_IDLE_MS, Math.min(OPFS_SAH_BULK_MAX_IDLE_MS, Math.floor(requestedIdle)))
					: 0;
			const requestedTimeout = readerOpts?.taskTimeoutMs;
			const taskTimeoutMs =
				requestedTimeout === 0
					? 0
					: typeof requestedTimeout === "number" && Number.isFinite(requestedTimeout) && requestedTimeout > 0
						? Math.max(OPFS_SAH_BULK_MIN_TIMEOUT_MS, Math.min(OPFS_SAH_BULK_MAX_TIMEOUT_MS, Math.floor(requestedTimeout)))
						: OPFS_SAH_BULK_DEFAULT_TIMEOUT_MS;
			const requestedMaxSpare = readerOpts?.maxSpareBytes;
			const maxSpareBytes =
				requestedMaxSpare === 0
					? 0
					: typeof requestedMaxSpare === "number" && Number.isFinite(requestedMaxSpare) && requestedMaxSpare > 0
						? Math.min(OPFS_SAH_BULK_HARD_MAX_SPARE_BYTES, Math.floor(requestedMaxSpare))
						: OPFS_SAH_BULK_DEFAULT_MAX_SPARE_BYTES;
			const requestedMaxRecycleBuf = readerOpts?.maxRecycleBufferBytes;
			const maxRecycleBufferBytes =
				requestedMaxRecycleBuf === 0
					? 0
					: typeof requestedMaxRecycleBuf === "number" && Number.isFinite(requestedMaxRecycleBuf) && requestedMaxRecycleBuf > 0
						? Math.min(OPFS_SAH_BULK_HARD_MAX_RECYCLE_BUF_BYTES, Math.floor(requestedMaxRecycleBuf))
						: OPFS_SAH_BULK_DEFAULT_MAX_RECYCLE_BUF_BYTES;

			type BulkReply =
				| { id: number; ok: true; buffer?: ArrayBuffer; openDigests?: string[] }
				| {
						id: number;
						ok: false;
						code: string;
						digest?: string;
						name?: string;
						message?: string;
						actual?: number;
						expected?: number;
						end?: number;
						got?: number;
						openDigests?: string[];
				  };
			interface BatchItemRef {
				reqIdx: number;
				digest: string;
				expectedBytes: number;
				offset: number;
				length: number;
				dstOffset: number;
			}
			interface BatchWireGroup {
				digest: string;
				expectedBytes: number;
				maxEnd: number;
				segs: number[];
			}
			type BulkTask =
				| {
						kind: "single";
						digest: string;
						expectedBytes: number;
						offset: number;
						length: number;
						signal?: AbortSignal;
						settled: boolean;
						onAbort?: () => void;
						resolve: (u8: Uint8Array) => void;
						reject: (err: unknown) => void;
				  }
				| {
						kind: "batch";
						preferredSlotIdx: number;
						totalBytes: number;
						groups: BatchWireGroup[];
						items: BatchItemRef[];
						out: Uint8Array[];
						signal?: AbortSignal;
						settled: boolean;
						onAbort?: () => void;
						resolve: () => void;
						reject: (err: unknown) => void;
				  }
				| {
						kind: "close_digest";
						pinnedSlotIdx: number;
						digest: string;
						settled: boolean;
						resolve: () => void;
				  };
			interface WorkerSlot {
				slotIdx: number;
				worker: Worker;
				busy: boolean;
				initialDir?: FileSystemDirectoryHandle;
				openDigests: Set<string>;
				activeTask: BulkTask | null;
				activeId: number;
				timeoutTimer: ReturnType<typeof setTimeout> | null;
				onMessage: (ev: MessageEvent<BulkReply>) => void;
				onError: (ev: Event) => void;
			}

			let closed = false;
			let workerUrl: string | null = null;
			let leaseChannel: BroadcastChannel | null = null;
			let idleTimer: ReturnType<typeof setTimeout> | null = null;
			let nextReqId = 1;
			let nextAffinitySlot = 0;
			const digestAffinity = new Map<string, number>();
			const peerHeldDigests = new Map<string, ReturnType<typeof setTimeout>>();
			const slots: Array<WorkerSlot | null> = new Array(maxWorkers).fill(null);
			const queue: BulkTask[] = [];
			// Only recycle transferred buffers returned by this reader. Single reads reuse exact sizes so
			// buffer.byteLength === length; batch reads (which always return subarrays) reuse smallest-fit
			// buffers >= totalBytes so variable shard-split runs stay allocation-free up to maxSpareBytes.
			let owned = new WeakSet<ArrayBuffer>();
			const sparePool: ArrayBuffer[] = [];
			let spareBytes = 0;
			const takeSpareExact = (needBytes: number): ArrayBuffer | undefined => {
				for (let i = sparePool.length - 1; i >= 0; i--) {
					const ab = sparePool[i]!;
					if (ab.byteLength === needBytes) {
						sparePool.splice(i, 1);
						spareBytes -= needBytes;
						return ab;
					}
				}
				return undefined;
			};
			const takeSpareBatch = (needBytes: number): ArrayBuffer | undefined => {
				let bestIdx = -1;
				let bestLen = Infinity;
				for (let i = sparePool.length - 1; i >= 0; i--) {
					const len = sparePool[i]!.byteLength;
					if (len === needBytes) {
						bestIdx = i;
						bestLen = len;
						break;
					}
					if (len > needBytes && len < bestLen) {
						bestIdx = i;
						bestLen = len;
					}
				}
				if (bestIdx < 0) return undefined;
				const ab = sparePool.splice(bestIdx, 1)[0]!;
				spareBytes -= ab.byteLength;
				return ab;
			};

			const isDigestBlockedForSah = (digest: string): boolean =>
				isDigestCommitting(digest) || peerHeldDigests.has(digest);

			const taskTouchesBlockedDigest = (task: BulkTask): boolean => {
				if (task.kind === "close_digest") return false;
				if (task.kind === "single") return isDigestBlockedForSah(task.digest);
				return task.groups.some((g) => isDigestBlockedForSah(g.digest));
			};

			const clearPeerHold = (digest: string) => {
				const timer = peerHeldDigests.get(digest);
				if (timer !== undefined) {
					clearTimeout(timer);
					peerHeldDigests.delete(digest);
				}
			};

			const clearAllPeerHolds = () => {
				for (const timer of peerHeldDigests.values()) clearTimeout(timer);
				peerHeldDigests.clear();
			};

			const holdDigestForPeer = (digest: string) => {
				const prev = peerHeldDigests.get(digest);
				if (prev !== undefined) clearTimeout(prev);
				const timer = setTimeout(() => {
					peerHeldDigests.delete(digest);
					if (!closed) {
						pump();
						scheduleIdleReap();
					}
				}, OPFS_PEER_RELEASE_HOLD_MS);
				peerHeldDigests.set(digest, timer);
			};

			const closeLeaseChannel = () => {
				clearAllPeerHolds();
				if (!leaseChannel) return;
				const ch = leaseChannel;
				leaseChannel = null;
				try {
					ch.close();
				} catch {
					// Ignore teardown error.
				}
			};

			const ensureLeaseChannel = () => {
				if (leaseChannel || closed || typeof BroadcastChannel !== "function") return;
				try {
					const ch = new BroadcastChannel(leaseChannelName);
					ch.addEventListener("message", (ev: MessageEvent) => {
						if (closed) return;
						const d = ev.data as { type?: unknown; digest?: unknown; reqId?: unknown } | null;
						if (!d || typeof d.digest !== "string" || !HEX64.test(d.digest)) return;
						if (d.type === "release_digest") {
							const digest = d.digest;
							const reqId = typeof d.reqId === "string" ? d.reqId : "";
							holdDigestForPeer(digest);
							void readerHandle.releaseDigest(digest).then(() => {
								if (closed || !leaseChannel || !reqId) return;
								try {
									leaseChannel.postMessage({ type: "release_digest_ack", reqId });
								} catch {
									// Ignore teardown race.
								}
							});
							return;
						}
						if (d.type === "release_digest_done") {
							if (peerHeldDigests.has(d.digest)) {
								clearPeerHold(d.digest);
								pump();
								scheduleIdleReap();
							}
						}
					});
					leaseChannel = ch;
				} catch {
					// BroadcastChannel unavailable in this environment.
				}
			};

			const getAffinitySlot = (digest: string): number => {
				const existing = digestAffinity.get(digest);
				if (existing !== undefined) return existing;
				if (digestAffinity.size >= 512) digestAffinity.clear();
				const assigned = nextAffinitySlot % maxWorkers;
				nextAffinitySlot = (nextAffinitySlot + 1) % maxWorkers;
				digestAffinity.set(digest, assigned);
				return assigned;
			};

			const markSlotPendingDigest = (slot: WorkerSlot, digest: string) => {
				// Conservatively track in-flight digests without guessing LRU eviction; onMessage syncs exact worker state.
				slot.openDigests.add(digest);
			};

			const syncSlotOpenDigests = (slot: WorkerSlot, openDigests?: readonly string[]) => {
				if (!Array.isArray(openDigests)) return false;
				slot.openDigests.clear();
				for (const dig of openDigests) slot.openDigests.add(dig);
				return true;
			};

			const cancelIdleReap = () => {
				if (idleTimer !== null) {
					clearTimeout(idleTimer);
					idleTimer = null;
				}
			};

			const hasAnyLiveSlot = (): boolean => {
				for (const s of slots) {
					if (s !== null) return true;
				}
				return false;
			};

			const hasAnyBusySlot = (): boolean => {
				for (const s of slots) {
					if (s !== null && s.busy) return true;
				}
				return false;
			};

			const finishTask = (task: BulkTask, ok: boolean, val?: unknown) => {
				if (task.settled) return;
				task.settled = true;
				if (task.kind === "close_digest") {
					task.resolve();
					return;
				}
				if (task.onAbort && task.signal) {
					task.signal.removeEventListener("abort", task.onAbort);
					task.onAbort = undefined;
				}
				if (task.kind === "single") {
					if (ok) task.resolve(val as Uint8Array);
					else task.reject(val);
				} else {
					if (ok) task.resolve();
					else task.reject(val);
				}
			};

			const clearSlotTimeout = (slot: WorkerSlot) => {
				if (slot.timeoutTimer !== null) {
					clearTimeout(slot.timeoutTimer);
					slot.timeoutTimer = null;
				}
			};

			const destroyPool = () => {
				owned = new WeakSet();
				sparePool.length = 0;
				spareBytes = 0;
				cancelIdleReap();
				closeLeaseChannel();
				for (let i = 0; i < slots.length; i++) {
					const slot = slots[i];
					if (!slot) continue;
					slots[i] = null;
					clearSlotTimeout(slot);
					slot.worker.removeEventListener("message", slot.onMessage);
					slot.worker.removeEventListener("error", slot.onError);
					slot.worker.removeEventListener("messageerror", slot.onError);
					slot.busy = false;
					slot.openDigests.clear();
					slot.activeTask = null;
					slot.activeId = 0;
					try {
						slot.worker.terminate();
					} catch {
						// Ignore worker teardown error.
					}
				}
				if (workerUrl) {
					URL.revokeObjectURL(workerUrl);
					workerUrl = null;
				}
			};

			const scheduleIdleReap = () => {
				if (idleCloseMs <= 0 || closed || idleTimer !== null) return;
				if (!hasAnyLiveSlot() || queue.length > 0 || hasAnyBusySlot()) return;
				idleTimer = setTimeout(() => {
					idleTimer = null;
					if (closed || queue.length > 0 || hasAnyBusySlot()) return;
					destroyPool();
				}, idleCloseMs);
			};

			const runFallbackTask = (task: BulkTask) => {
				if (task.settled) return;
				if (task.kind === "close_digest") {
					finishTask(task, true);
					return;
				}
				if (task.signal?.aborted) {
					finishTask(task, false, task.signal.reason);
					return;
				}
				if (task.kind === "single") {
					readFileRangeWithRetry(task.digest, task.offset, task.length, task.expectedBytes, task.signal, "bulk").then(
						(u8) => {
							if (task.signal?.aborted) finishTask(task, false, task.signal.reason);
							else finishTask(task, true, u8);
						},
						(err) => finishTask(task, false, err),
					);
					return;
				}
				(async () => {
					let cursor = 0;
					const items = task.items;
					await runFailFastPool(Math.min(4, items.length), task.signal, async (runSignal) => {
						const pos = cursor++;
						if (pos >= items.length) return false;
						const it = items[pos]!;
						const u8 = await readFileRangeWithRetry(
							it.digest,
							it.offset,
							it.length,
							it.expectedBytes >= 0 ? it.expectedBytes : undefined,
							runSignal,
							"bulk",
						);
						runSignal.throwIfAborted();
						task.out[it.reqIdx] = u8;
						return true;
					});
				})().then(
					() => finishTask(task, true),
					(err) => finishTask(task, false, err),
				);
			};

			const drainReader = () => {
				const stranded: BulkTask[] = [];
				for (const slot of slots) {
					if (slot?.activeTask && !slot.activeTask.settled) stranded.push(slot.activeTask);
				}
				destroyPool();
				while (queue.length > 0) {
					const q = queue.shift()!;
					if (!q.settled) stranded.push(q);
				}
				for (const t of stranded) runFallbackTask(t);
			};

			const disableSahAndDrain = () => {
				sahBulkReadDisabled = true;
				for (const reader of activeBulkReaders) reader.drain();
			};

			const spawnSlotAt = (slotIdx: number): WorkerSlot | null => {
				if (closed || sahBulkReadDisabled) return null;
				const existing = slots[slotIdx];
				if (existing) return existing;
				try {
					workerUrl ??= URL.createObjectURL(new Blob([OPFS_SAH_BULK_READ_WORKER_SOURCE], { type: "text/javascript" }));
					const worker = new Worker(workerUrl);
					const slot: WorkerSlot = {
						slotIdx,
						worker,
						busy: false,
						initialDir: dir,
						openDigests: new Set<string>(),
						activeTask: null,
						activeId: 0,
						timeoutTimer: null,
						onMessage: (ev) => {
							const d = ev.data as BulkReply | null;
							if (!d || typeof d !== "object" || typeof d.id !== "number" || typeof d.ok !== "boolean") {
								if (closed) return;
								disableSahAndDrain();
								return;
							}
							if (d.id !== slot.activeId) return;
							clearSlotTimeout(slot);
							const task = slot.activeTask;
							slot.activeTask = null;
							slot.activeId = 0;
							slot.busy = false;
							if (closed) return;
							const synced = syncSlotOpenDigests(slot, d.openDigests);
							if (!d.ok) {
								if (!synced) {
									if (d.digest) slot.openDigests.delete(d.digest);
									else slot.openDigests.clear();
								}
								if (d.code === "sah_unsupported") {
									if (task && !task.settled) {
										slot.activeTask = task;
									}
									disableSahAndDrain();
									return;
								}
								if (task && !task.settled) {
									if (task.kind === "close_digest") {
										finishTask(task, true);
									} else if (d.code === "lock_busy" || d.code === "io_error") {
										runFallbackTask(task);
									} else {
										if (d.digest) bumpEpoch(d.digest);
										if (d.code === "not_found") {
											finishTask(task, false, new Error(`Missing object ${d.digest}`));
										} else if (d.code === "size_mismatch") {
											finishTask(
												task,
												false,
												new Error(`Stored object ${d.digest} has ${d.actual} bytes, expected ${d.expected}`),
											);
										} else if (d.code === "range_exceeds") {
											finishTask(task, false, new RangeError(`Slice end ${d.end} exceeds stored size ${d.actual}`));
										} else if (d.code === "short_read") {
											finishTask(
												task,
												false,
												new Error(`Short OPFS read on ${d.digest}: got ${d.got} bytes, expected ${d.expected}`),
											);
										} else {
											runFallbackTask(task);
										}
									}
								}
								pump();
								scheduleIdleReap();
								return;
							}
							if (task && !task.settled) {
								if (task.kind === "close_digest") {
									if (!synced) slot.openDigests.delete(task.digest);
									finishTask(task, true);
								} else if (task.signal?.aborted) {
									finishTask(task, false, task.signal.reason);
								} else if (task.kind === "single") {
									if (!(d.buffer instanceof ArrayBuffer) || d.buffer.byteLength !== task.length) {
										slot.activeTask = task;
										disableSahAndDrain();
										return;
									}
									if (d.buffer.byteLength <= maxRecycleBufferBytes && maxSpareBytes > 0) owned.add(d.buffer);
									finishTask(task, true, new Uint8Array(d.buffer));
								} else {
									if (!(d.buffer instanceof ArrayBuffer) || d.buffer.byteLength < task.totalBytes) {
										slot.activeTask = task;
										disableSahAndDrain();
										return;
									}
									if (d.buffer.byteLength <= maxRecycleBufferBytes && maxSpareBytes > 0) owned.add(d.buffer);
									const bufU8 = new Uint8Array(d.buffer, 0, task.totalBytes);
									for (const item of task.items) {
										task.out[item.reqIdx] = bufU8.subarray(item.dstOffset, item.dstOffset + item.length);
									}
									finishTask(task, true);
								}
							}
							pump();
							scheduleIdleReap();
						},
						onError: (ev) => {
							if (typeof ev.preventDefault === "function") ev.preventDefault();
							if (closed) return;
							disableSahAndDrain();
						},
					};
					worker.addEventListener("message", slot.onMessage);
					worker.addEventListener("error", slot.onError);
					worker.addEventListener("messageerror", slot.onError);
					slots[slotIdx] = slot;
					ensureLeaseChannel();
					return slot;
				} catch {
					// Callers already run the store-wide drain when spawn returns null.
					// Setting the shared flag here would drop this reader's tasks and skip every sibling.
					return null;
				}
			};

			const armSlotTimeout = (slot: WorkerSlot, reqId: number) => {
				if (taskTimeoutMs <= 0 || closed || sahBulkReadDisabled || slot.activeId !== reqId) return;
				slot.timeoutTimer = setTimeout(() => {
					slot.timeoutTimer = null;
					if (closed || sahBulkReadDisabled || slot.activeId !== reqId) return;
					disableSahAndDrain();
				}, taskTimeoutMs);
			};

			const dispatchToSlot = (slot: WorkerSlot, task: BulkTask) => {
				cancelIdleReap();
				clearSlotTimeout(slot);
				const reqId = nextReqId++;
				slot.busy = true;
				slot.activeTask = task;
				slot.activeId = reqId;
				try {
					if (task.kind === "close_digest") {
						slot.worker.postMessage({
							id: reqId,
							op: "close_digest",
							digest: task.digest,
						});
						armSlotTimeout(slot, reqId);
						return;
					}
					// Each worker serves one directory. Clone the handle only on its first read.
					const dir = slot.initialDir;
					slot.initialDir = undefined;
					if (task.kind === "batch") {
						for (const g of task.groups) markSlotPendingDigest(slot, g.digest);
						const spare = takeSpareBatch(task.totalBytes);
						slot.worker.postMessage({
							id: reqId,
							op: "batch",
							dir,
							maxHandles: maxOpenHandles,
							totalBytes: task.totalBytes,
							groups: task.groups,
							spare,
						}, spare ? [spare] : []);
						armSlotTimeout(slot, reqId);
						return;
					}
					markSlotPendingDigest(slot, task.digest);
					const spare = takeSpareExact(task.length);
					slot.worker.postMessage({
						id: reqId,
						op: "single",
						dir,
						maxHandles: maxOpenHandles,
						digest: task.digest,
						expectedBytes: task.expectedBytes,
						offset: task.offset,
						length: task.length,
						spare,
					}, spare ? [spare] : []);
					armSlotTimeout(slot, reqId);
				} catch {
					// e.g. DataCloneError on a mock/non-cloneable FileSystemDirectoryHandle: disable SAH for this instance only.
					disableSahAndDrain();
				}
			};

			const pump = () => {
				if (closed || sahBulkReadDisabled) return;
				while (queue.length > 0) {
					// Drop any already-settled tasks first.
					for (let qi = 0; qi < queue.length; qi++) {
						if (queue[qi]!.settled) queue.splice(qi--, 1);
					}
					if (queue.length === 0) break;

					let chosenSlot: WorkerSlot | null = null;
					let chosenIdx = -1;

					// 1. Prioritize pinned close_digest tasks on idle slots.
					for (let qi = 0; qi < queue.length; qi++) {
						const t = queue[qi]!;
						if (t.kind === "close_digest") {
							const s = slots[t.pinnedSlotIdx];
							if (!s) {
								queue.splice(qi--, 1);
								finishTask(t, true);
								continue;
							}
							if (!s.busy) {
								chosenSlot = s;
								chosenIdx = qi;
								break;
							}
						}
					}

					// 2. Prefer an idle slot that already holds the digest (single) or matches preferredSlotIdx (batch).
					if (!chosenSlot) {
						for (let qi = 0; qi < queue.length; qi++) {
							const t = queue[qi]!;
							if (t.kind === "close_digest" || taskTouchesBlockedDigest(t)) continue;
							if (t.kind === "batch") {
								const pref = slots[t.preferredSlotIdx];
								if (pref && !pref.busy) {
									chosenSlot = pref;
									chosenIdx = qi;
									break;
								}
								if (!pref) {
									const spawned = spawnSlotAt(t.preferredSlotIdx);
									if (!spawned) {
										disableSahAndDrain();
										return;
									}
									chosenSlot = spawned;
									chosenIdx = qi;
									break;
								}
								continue;
							}
							for (const s of slots) {
								if (s && !s.busy && s.openDigests.has(t.digest)) {
									chosenSlot = s;
									chosenIdx = qi;
									break;
								}
							}
							if (chosenSlot) break;
						}
					}

					// 3. Fall back to any idle slot or lazily spawn an unused slot index for single/batch tasks.
					if (!chosenSlot) {
						for (let qi = 0; qi < queue.length; qi++) {
							const t = queue[qi]!;
							if (t.kind === "close_digest" || taskTouchesBlockedDigest(t)) continue;
							for (const s of slots) {
								if (s && !s.busy) {
									chosenSlot = s;
									chosenIdx = qi;
									break;
								}
							}
							if (chosenSlot) break;
							for (let si = 0; si < maxWorkers; si++) {
								if (slots[si] === null) {
									const spawned = spawnSlotAt(si);
									if (!spawned) {
										disableSahAndDrain();
										return;
									}
									chosenSlot = spawned;
									chosenIdx = qi;
									break;
								}
							}
							if (chosenSlot) break;
						}
					}

					if (!chosenSlot) return;
					const task = queue.splice(chosenIdx, 1)[0]!;
					if (task.settled) continue;
					dispatchToSlot(chosenSlot, task);
				}
			};

			const canUseBulkSah = (): boolean =>
				!closed &&
				!sahBulkReadDisabled &&
				typeof Worker === "function" &&
				typeof Blob === "function" &&
				typeof URL !== "undefined" &&
				typeof URL.createObjectURL === "function";

			const readerHandle = {
				releaseDigest(digest: string): Promise<void> {
					if (closed) return Promise.resolve();
					const waits: Promise<void>[] = [];
					for (let si = 0; si < slots.length; si++) {
						const s = slots[si];
						if (!s || !s.openDigests.has(digest)) continue;
						waits.push(
							new Promise<void>((resolve) => {
								queue.unshift({
									kind: "close_digest",
									pinnedSlotIdx: si,
									digest,
									settled: false,
									resolve,
								});
							}),
						);
					}
					if (waits.length === 0) return Promise.resolve();
					cancelIdleReap();
					pump();
					return Promise.all(waits).then(() => {
						scheduleIdleReap();
					});
				},
				resumeDigest(_digest: string): void {
					if (closed) return;
					pump();
					scheduleIdleReap();
				},
				drain(): void {
					drainReader();
				},
			};
			activeBulkReaders.add(readerHandle);

			return {
				fallbackRangeCount,
				recycleBatch(chunks) {
					if (closed || maxSpareBytes <= 0 || maxRecycleBufferBytes <= 0) return;
					for (const { buffer } of chunks) {
						if (!(buffer instanceof ArrayBuffer) || !owned.delete(buffer)) continue;
						const size = buffer.byteLength;
						if (!size || size > maxRecycleBufferBytes || size > maxSpareBytes) continue;
						while (sparePool.length >= 16 || spareBytes + size > maxSpareBytes) {
							const oldest = sparePool.shift()!;
							spareBytes -= oldest.byteLength;
						}
						sparePool.push(buffer);
						spareBytes += size;
					}
				},
				readRange(digest, expectedBytes, offset, length, readOpts) {
					const signal = readOpts?.signal;
					if (signal?.aborted) return Promise.reject(signal.reason);
					if (
						!Number.isSafeInteger(expectedBytes) ||
						expectedBytes < 0 ||
						!Number.isSafeInteger(offset) ||
						!Number.isSafeInteger(length) ||
						offset < 0 ||
						length < 0 ||
						offset + length > expectedBytes
					) {
						return Promise.reject(new RangeError("Invalid stored object byte range"));
					}
					if (!HEX64.test(digest)) return Promise.reject(new Error("Invalid object digest"));
					if (length === 0) return Promise.resolve(new Uint8Array(0));
					if (!canUseBulkSah()) {
						return readFileRangeWithRetry(digest, offset, length, expectedBytes, signal, "bulk");
					}
					cancelIdleReap();
					return new Promise<Uint8Array>((resolve, reject) => {
						const task: BulkTask = {
							kind: "single",
							digest,
							expectedBytes,
							offset,
							length,
							signal,
							settled: false,
							resolve,
							reject,
						};
						if (signal) {
							task.onAbort = () => {
								const qi = queue.indexOf(task);
								if (qi >= 0) queue.splice(qi, 1);
								finishTask(task, false, signal.reason);
								scheduleIdleReap();
							};
							signal.addEventListener("abort", task.onAbort, { once: true });
						}
						queue.push(task);
						pump();
					});
				},
				async readRanges(requests, readOpts) {
					const signal = readOpts?.signal;
					signal?.throwIfAborted();
					if (requests.length === 0) return [];
					const expectedByDigest = validateOpfsBatchRanges(requests);
					const out = new Array<Uint8Array>(requests.length);
					const nonEmpty: Array<{
						reqIdx: number;
						digest: string;
						expectedBytes: number;
						offset: number;
						length: number;
					}> = [];
					for (let i = 0; i < requests.length; i++) {
						const r = requests[i]!;
						if (r.length === 0) {
							out[i] = new Uint8Array(0);
							continue;
						}
						nonEmpty.push({
							reqIdx: i,
							digest: r.digest,
							expectedBytes: r.expectedBytes ?? expectedByDigest.get(r.digest) ?? -1,
							offset: r.offset,
							length: r.length,
						});
					}
					if (nonEmpty.length === 0) return out;
					if (!canUseBulkSah()) {
						let cursor = 0;
						await runFailFastPool(Math.min(4, nonEmpty.length), signal, async (runSignal) => {
							const pos = cursor++;
							if (pos >= nonEmpty.length) return false;
							const it = nonEmpty[pos]!;
							const u8 = await readFileRangeWithRetry(
								it.digest,
								it.offset,
								it.length,
								it.expectedBytes >= 0 ? it.expectedBytes : undefined,
								runSignal,
								"bulk",
							);
							runSignal.throwIfAborted();
							out[it.reqIdx] = u8;
							return true;
						});
						return out;
					}

					// Group requests by sticky worker affinity -> digest so each worker gets <= 1 message per <= 32 MiB bucket.
					const bySlot = new Map<
						number,
						Map<string, { expectedBytes: number; items: typeof nonEmpty }>
					>();
					for (const it of nonEmpty) {
						const slotIdx = getAffinitySlot(it.digest);
						let slotMap = bySlot.get(slotIdx);
						if (!slotMap) {
							slotMap = new Map();
							bySlot.set(slotIdx, slotMap);
						}
						let dg = slotMap.get(it.digest);
						if (!dg) {
							dg = { expectedBytes: it.expectedBytes, items: [] };
							slotMap.set(it.digest, dg);
						} else if (dg.expectedBytes < 0 && it.expectedBytes >= 0) {
							dg.expectedBytes = it.expectedBytes;
						}
						dg.items.push(it);
					}

					cancelIdleReap();
					const failAbort = new AbortController();
					const batchSignal = signal ? AbortSignal.any([signal, failAbort.signal]) : failAbort.signal;
					const bucketPromises: Promise<void>[] = [];
					const enqueueBucket = (
						preferredSlotIdx: number,
						groups: BatchWireGroup[],
						items: BatchItemRef[],
						totalBytes: number,
					) => {
						bucketPromises.push(
							new Promise<void>((resolve, reject) => {
								const task: BulkTask = {
									kind: "batch",
									preferredSlotIdx,
									totalBytes,
									groups,
									items,
									out,
									signal: batchSignal,
									settled: false,
									resolve,
									reject: (err) => {
										// Abort queued sibling buckets synchronously before slot.onMessage calls pump().
										if (!failAbort.signal.aborted) failAbort.abort(err);
										reject(err);
									},
								};
								task.onAbort = () => {
									const qi = queue.indexOf(task);
									if (qi >= 0) queue.splice(qi, 1);
									finishTask(task, false, batchSignal.reason);
									scheduleIdleReap();
								};
								batchSignal.addEventListener("abort", task.onAbort, { once: true });
								queue.push(task);
							}),
						);
					};

					for (const [slotIdx, slotMap] of bySlot.entries()) {
						let curGroups: BatchWireGroup[] = [];
						let curItems: BatchItemRef[] = [];
						let curBytes = 0;

						const flushBucket = () => {
							if (curGroups.length === 0) return;
							enqueueBucket(slotIdx, curGroups, curItems, curBytes);
							curGroups = [];
							curItems = [];
							curBytes = 0;
						};

						for (const [digest, dg] of slotMap.entries()) {
							let segs: number[] = [];
							let maxEnd = 0;
							const flushGroup = () => {
								if (segs.length === 0) return;
								curGroups.push({ digest, expectedBytes: dg.expectedBytes, maxEnd, segs });
								segs = [];
								maxEnd = 0;
							};
							for (const it of dg.items) {
								if (curBytes > 0 && curBytes + it.length > OPFS_SAH_BULK_BATCH_MAX_BYTES) {
									flushGroup();
									flushBucket();
								}
								const dstOffset = curBytes;
								segs.push(it.offset, it.length, dstOffset);
								if (it.offset + it.length > maxEnd) maxEnd = it.offset + it.length;
								curItems.push({
									reqIdx: it.reqIdx,
									digest: it.digest,
									expectedBytes: it.expectedBytes,
									offset: it.offset,
									length: it.length,
									dstOffset,
								});
								curBytes += it.length;
							}
							flushGroup();
						}
						flushBucket();
					}

					pump();
					try {
						await Promise.all(bucketPromises);
					} catch (err) {
						if (!failAbort.signal.aborted) failAbort.abort(err);
						await Promise.allSettled(bucketPromises);
						throw err;
					}
					signal?.throwIfAborted();
					return out;
				},
				close() {
					if (closed) return;
					closed = true;
					activeBulkReaders.delete(readerHandle);
					const closeErr = makeDomError("AbortError", "OPFS bulk reader closed");
					const pending: BulkTask[] = [];
					for (const slot of slots) {
						if (slot?.activeTask && !slot.activeTask.settled) pending.push(slot.activeTask);
					}
					while (queue.length > 0) {
						const q = queue.shift()!;
						if (!q.settled) pending.push(q);
					}
					destroyPool();
					for (const t of pending) {
						if (t.kind === "close_digest") finishTask(t, true);
						else finishTask(t, false, t.signal?.aborted ? t.signal.reason : closeErr);
					}
				},
			};
		},
		async freeBytes() {
			const est = await navigator.storage?.estimate?.();
			return est?.quota !== undefined && est.usage !== undefined ? Math.max(0, est.quota - est.usage) : undefined;
		},
		async write(digest, bytes) {
			if (!HEX64.test(digest)) throw new Error("Invalid object digest");
			bumpEpoch(digest);
			const canUseSahWrite =
				!sahWriteDisabled &&
				bytes.byteLength >= OPFS_SAH_WRITE_MIN_BYTES &&
				typeof Worker === "function" &&
				typeof Blob === "function" &&
				typeof URL !== "undefined" &&
				typeof URL.createObjectURL === "function";
			if (canUseSahWrite) {
				type WriteReply = { id: number; ok: boolean; code?: string; name?: string; message?: string };
				class SahWriteFallback extends Error {
					constructor(readonly disablePermanently: boolean) {
						super("SAH write fallback");
					}
				}
				let worker: Worker | null = null;
				let detachWorkerListeners: (() => void) | null = null;
				const teardownWriteWorker = (healthy: boolean) => {
					if (detachWorkerListeners) {
						detachWorkerListeners();
						detachWorkerListeners = null;
					}
					if (worker) {
						const active = worker;
						worker = null;
						releaseSahWriteWorker(active, healthy);
					}
				};
				const tmpName = `.tmp-${digest.slice(0, 16)}-${++sahWriteNonce}-${Math.random().toString(36).slice(2, 8)}`;
				let fallbackToWritable = false;
				let committed = false;
				try {
					try {
						worker = acquireSahWriteWorker();
					} catch {
						throw new SahWriteFallback(true);
					}
					const activeWorker = worker;
					const pending = new Map<number, { resolve: () => void; reject: (err: unknown) => void }>();
					let workerFailure: SahWriteFallback | null = null;
					const failAll = (err: unknown) => {
						for (const entry of pending.values()) entry.reject(err);
						pending.clear();
					};
					const onMessage = (ev: MessageEvent<WriteReply>) => {
						const d = ev.data as WriteReply | null;
						if (!d || typeof d !== "object" || typeof d.id !== "number" || typeof d.ok !== "boolean") {
							if (!workerFailure) workerFailure = new SahWriteFallback(true);
							failAll(workerFailure);
							return;
						}
						const entry = pending.get(d.id);
						if (!entry) return;
						pending.delete(d.id);
						if (d.ok) {
							entry.resolve();
							return;
						}
						if (d.code === "quota_exceeded") {
							entry.reject(makeDomError("QuotaExceededError", d.message || "OPFS quota exceeded"));
							return;
						}
						if (d.code === "lock_busy") {
							entry.reject(makeDomError("NoModificationAllowedError", d.message || "OPFS file locked"));
							return;
						}
						if (d.code === "sah_unsupported") {
							entry.reject(new SahWriteFallback(true));
							return;
						}
						entry.reject(new SahWriteFallback(false));
					};
					const onWorkerFailure = (ev: Event) => {
						if (typeof ev.preventDefault === "function") ev.preventDefault();
						if (!workerFailure) workerFailure = new SahWriteFallback(true);
						failAll(workerFailure);
					};
					activeWorker.addEventListener("message", onMessage);
					activeWorker.addEventListener("error", onWorkerFailure);
					activeWorker.addEventListener("messageerror", onWorkerFailure);
					detachWorkerListeners = () => {
						activeWorker.removeEventListener("message", onMessage);
						activeWorker.removeEventListener("error", onWorkerFailure);
						activeWorker.removeEventListener("messageerror", onWorkerFailure);
					};
					const sendMsg = (payload: Record<string, unknown>, transfers: Transferable[] = []): Promise<void> =>
						new Promise<void>((resolve, reject) => {
							if (workerFailure) {
								reject(workerFailure);
								return;
							}
							const id = payload.id as number;
							pending.set(id, { resolve, reject });
							try {
								activeWorker.postMessage(payload, transfers);
							} catch {
								pending.delete(id);
								// e.g. DataCloneError on a mock/non-cloneable FileSystemDirectoryHandle: disable SAH write for this instance only.
								reject(new SahWriteFallback(true));
							}
						});

					await sendMsg({ id: ++sahWriteMsgNonce, op: "begin", dir, digest, tmpName });
					let prevP: Promise<void> | null = null;
					for (let off = 0; off < bytes.byteLength; off += OPFS_SAH_WRITE_CHUNK_BYTES) {
						const end = Math.min(bytes.byteLength, off + OPFS_SAH_WRITE_CHUNK_BYTES);
						const copy = bytes.slice(off, end);
						const curP = sendMsg(
							{ id: ++sahWriteMsgNonce, op: "chunk", offset: off, buffer: copy.buffer },
							[copy.buffer],
						);
						if (prevP) {
							try {
								await prevP;
							} catch (err) {
								void curP.catch(() => {});
								throw err;
							}
						}
						prevP = curP;
					}
					if (prevP) await prevP;
					let peerRelease: ReturnType<typeof createPeerReleaseCoordinator> | null = null;
					try {
						let attempt = 0;
						for (;;) {
							let lockErr: unknown = null;
							const ok = await withLocalCommitBarrier(digest, async () => {
								try {
									await sendMsg({ id: ++sahWriteMsgNonce, op: "commit" });
									return true;
								} catch (err) {
									if (errorName(err) === "NoModificationAllowedError") {
										lockErr = err;
										return false;
									}
									throw err;
								}
							});
							if (ok) {
								committed = true;
								break;
							}
							if (attempt >= OPFS_WRITE_LOCK_RETRY_MS.length) {
								throw lockErr;
							}
							peerRelease ??= createPeerReleaseCoordinator(digest);
							await peerRelease.requestRelease(OPFS_WRITE_LOCK_RETRY_MS[attempt++]!);
						}
					} finally {
						peerRelease?.close();
					}
				} catch (err) {
					if (err instanceof SahWriteFallback) {
						if (err.disablePermanently) sahWriteDisabled = true;
						fallbackToWritable = true;
					} else {
						bumpEpoch(digest);
						teardownWriteWorker(false);
						await dir.removeEntry(tmpName).catch(() => {});
						throw err;
					}
				} finally {
					teardownWriteWorker(committed && !fallbackToWritable && !sahWriteDisabled);
				}
				if (committed) {
					bumpEpoch(digest);
					return;
				}
				if (fallbackToWritable) {
					await dir.removeEntry(tmpName).catch(() => {});
				}
			}

			let fallbackPeerRelease: ReturnType<typeof createPeerReleaseCoordinator> | null = null;
			try {
				let attempt = 0;
				for (;;) {
					let lockErr: unknown = null;
					let writtenHandle: FileSystemFileHandle | null = null;
					const ok = await withLocalCommitBarrier(digest, async () => {
						const handle = await dir.getFileHandle(digest, { create: true });
						let w: FileSystemWritableFileStream | null = null;
						try {
							w = await handle.createWritable();
							await w.write(bytes as Uint8Array<ArrayBuffer>);
							await w.close();
							writtenHandle = handle;
							return true;
						} catch (e) {
							if (w) await w.abort().catch(() => {});
							if (errorName(e) === "NoModificationAllowedError") {
								lockErr = e;
								return false;
							}
							const orphan = await handle.getFile().catch(() => null);
							if (orphan && orphan.size === 0) {
								await dir.removeEntry(digest).catch(() => {});
							}
							bumpEpoch(digest);
							throw e;
						}
					});
					if (ok) {
						bumpEpoch(digest);
						if (writtenHandle) handleCache.set(digest, writtenHandle);
						return;
					}
					if (attempt >= OPFS_WRITE_LOCK_RETRY_MS.length) {
						bumpEpoch(digest);
						throw lockErr;
					}
					fallbackPeerRelease ??= createPeerReleaseCoordinator(digest);
					await fallbackPeerRelease.requestRelease(OPFS_WRITE_LOCK_RETRY_MS[attempt++]!);
				}
			} finally {
				fallbackPeerRelease?.close();
			}
		},
		...(locks && typeof locks.request === "function"
			? {
					async withObjectLock<T>(
						digest: string,
						run: () => Promise<T>,
						lockOpts?: { signal?: AbortSignal; ifAvailable?: boolean },
					): Promise<{ acquired: true; value: T } | { acquired: false }> {
						if (!HEX64.test(digest)) throw new Error("Invalid object digest");
						const lockName = `inkling-opfs-obj:${model}:${profile}:${digest}`;
						if (lockOpts?.ifAvailable) {
							lockOpts.signal?.throwIfAborted();
							return await locks.request(lockName, { mode: "exclusive", ifAvailable: true }, async (lock) => {
								if (!lock) return { acquired: false as const };
								return { acquired: true as const, value: await run() };
							});
						}
						lockOpts?.signal?.throwIfAborted();
						const reqOpts: LockOptions = lockOpts?.signal
							? { mode: "exclusive", signal: lockOpts.signal }
							: { mode: "exclusive" };
						return await locks.request(lockName, reqOpts, async () => ({
							acquired: true as const,
							value: await run(),
						}));
					},
				}
			: {}),
		manifestIdentity: { modelId: model, profile },
		async readManifest(readOpts) {
			const signal = readOpts?.signal;
			// OPFS file operations do not accept AbortSignal. Stop waiting on abort and
			// check between operations so a late completion cannot start another read.
			const read = async (): Promise<Uint8Array | undefined> => {
				for (let attempt = 0; attempt < 2; attempt++) {
					signal?.throwIfAborted();
					let handle: FileSystemFileHandle;
					try {
						handle = await profileDir.getFileHandle(OPFS_MANIFEST_FILE);
					} catch (e) {
						signal?.throwIfAborted();
						if (isNotFoundError(e)) return undefined;
						throw e;
					}
					signal?.throwIfAborted();
					readOpts?.onProgress?.();
					try {
						const file = await handle.getFile();
						signal?.throwIfAborted();
						if (file.size === 0 || file.size > MAX_MANIFEST_BYTES) return undefined;
						readOpts?.onProgress?.();
						const bytes = await file.arrayBuffer();
						signal?.throwIfAborted();
						return new Uint8Array(bytes);
					} catch (e) {
						signal?.throwIfAborted();
						if (isNotFoundError(e)) return undefined;
						if (isStaleOpfsFileError(e) && attempt === 0) continue;
						throw e;
					}
				}
				return undefined;
			};
			if (!signal) return read();
			signal.throwIfAborted();
			let onAbort!: () => void;
			const aborted = new Promise<never>((_, reject) => {
				onAbort = () => reject(signal.reason);
				signal.addEventListener("abort", onAbort, { once: true });
			});
			try {
				return await Promise.race([read(), aborted]);
			} finally {
				signal.removeEventListener("abort", onAbort);
			}
		},
		async writeManifest(bytes, signal) {
			if (bytes.byteLength === 0 || bytes.byteLength > MAX_MANIFEST_BYTES) {
				throw new RangeError(`Invalid manifest size: ${bytes.byteLength}`);
			}
			signal?.throwIfAborted();
			const handle = await profileDir.getFileHandle(OPFS_MANIFEST_FILE, { create: true });
			signal?.throwIfAborted();
			let w: FileSystemWritableFileStream | null = null;
			try {
				w = await handle.createWritable();
				signal?.throwIfAborted();
				await w.write(bytes as Uint8Array<ArrayBuffer>);
				signal?.throwIfAborted();
				await w.close();
			} catch (e) {
				if (w) await w.abort().catch(() => {});
				// Readers ignore an empty placeholder. Removing it could delete a manifest another tab just committed.
				throw e;
			}
		},
	};
}

/**
 * Read-through layered ChunkStorage (#24516): serves content-addressed digests from `primary`
 * first, falling back read-only to sibling OPFS profile stores (e.g. base `16gb-q25-v1` shards
 * reused by a LoRA checkpoint_pack with its own `profile_id`), while sending all writes and
 * manifest persistence exclusively to `primary`.
 */
export function createLayeredChunkStorage(
	primary: ChunkStorage,
	readOnlyFallbacks: readonly ChunkStorage[],
): ChunkStorage {
	const fallbacks = readOnlyFallbacks.filter((s) => Boolean(s) && s !== primary);
	if (fallbacks.length === 0) return primary;

	const ownerByDigest = new Map<string, ChunkStorage>();

	const stores = [primary, ...fallbacks];
	const probe = async (digest: string, signal?: AbortSignal) => {
		for (const store of stores) {
			const size = await store.size(digest, signal);
			// Pack objects are nonempty. An interrupted write can leave a zero-byte OPFS placeholder.
			if (size === undefined || size === 0) continue;
			ownerByDigest.set(digest, store);
			return { store, size };
		}
		ownerByDigest.delete(digest);
		return undefined;
	};

	const resolveOwner = async (digest: string, signal?: AbortSignal): Promise<ChunkStorage> =>
		ownerByDigest.get(digest) ?? (await probe(digest, signal))?.store ?? primary;

	const readRangeFromStore = async (
		store: ChunkStorage,
		digest: string,
		expectedBytes: number | undefined,
		offset: number,
		length: number,
		opts?: { signal?: AbortSignal },
	): Promise<Uint8Array> => {
		if (expectedBytes !== undefined && store.readRange) {
			return await store.readRange(digest, expectedBytes, offset, length, opts);
		}
		if (store.readSlice) return await store.readSlice(digest, offset, length, opts?.signal);
		const full = await store.read(digest, opts?.signal);
		return full.subarray(offset, offset + length);
	};

	const hasReadRanges = primary.readRanges !== undefined || fallbacks.some((fb) => fb.readRanges !== undefined);
	const hasOpenBulkReader = primary.openBulkReader !== undefined || fallbacks.some((fb) => fb.openBulkReader !== undefined);

	const layered: ChunkStorage = {
		manifestIdentity: primary.manifestIdentity,
		preferStoredManifest: primary.preferStoredManifest,
		async size(digest, signal) {
			return (await probe(digest, signal))?.size;
		},
		async read(digest, signal) {
			const owner = await resolveOwner(digest, signal);
			return await owner.read(digest, signal);
		},
		async readRange(digest, expectedBytes, offset, length, opts) {
			const owner = await resolveOwner(digest, opts?.signal);
			return await readRangeFromStore(owner, digest, expectedBytes, offset, length, opts);
		},
		async readSlice(digest, offset, length, signal) {
			const owner = await resolveOwner(digest, signal);
			if (owner.readSlice) return await owner.readSlice(digest, offset, length, signal);
			const full = await owner.read(digest, signal);
			return full.subarray(offset, offset + length);
		},
		async write(digest, bytes) {
			await primary.write(digest, bytes);
			ownerByDigest.set(digest, primary);
		},
		...(primary.openRecoverySnapshot ? { openRecoverySnapshot: (digest) => primary.openRecoverySnapshot!(digest) } : {}),
		...(primary.withObjectLock
			? { withObjectLock: <T>(digest: string, run: () => Promise<T>, opts?: { signal?: AbortSignal; ifAvailable?: boolean }) => primary.withObjectLock!(digest, run, opts) }
			: {}),
		...(primary.readManifest ? { readManifest: (opts) => primary.readManifest!(opts) } : {}),
		...(primary.writeManifest ? { writeManifest: (bytes, signal) => primary.writeManifest!(bytes, signal) } : {}),
		...(primary.freeBytes ? { freeBytes: () => primary.freeBytes!() } : {}),
	};

	if (hasReadRanges) {
		layered.readRanges = async (requests, opts) => {
			if (requests.length === 0) return [];
			const owners = await Promise.all(requests.map((r) => resolveOwner(r.digest, opts?.signal)));
			const groups = new Map<ChunkStorage, { indices: number[]; reqs: ChunkByteRangeRequest[] }>();
			for (let i = 0; i < requests.length; i++) {
				const st = owners[i]!;
				let g = groups.get(st);
				if (!g) {
					g = { indices: [], reqs: [] };
					groups.set(st, g);
				}
				g.indices.push(i);
				g.reqs.push(requests[i]!);
			}
			const out = new Array<Uint8Array>(requests.length);
			await Promise.all(
				Array.from(groups.entries()).map(async ([st, g]) => {
					const vals = st.readRanges
						? await st.readRanges(g.reqs, opts)
						: await Promise.all(
								g.reqs.map((r) => readRangeFromStore(st, r.digest, r.expectedBytes, r.offset, r.length, opts)),
							);
					for (let j = 0; j < g.indices.length; j++) out[g.indices[j]!] = vals[j]!;
				}),
			);
			return out;
		};
	}

	if (hasOpenBulkReader) {
		layered.openBulkReader = (readerOpts) => {
			const opened = new Map<ChunkStorage, ChunkBulkReader>();
			// Decode splits plane reads into per-expert subarrays before returning the batch.
			let ownersByBuffer = new WeakMap<ArrayBufferLike, ChunkBulkReader>();
			const getReader = (st: ChunkStorage): ChunkBulkReader | null => {
				if (!st.openBulkReader) return null;
				let r = opened.get(st);
				if (!r) {
					r = st.openBulkReader(readerOpts);
					opened.set(st, r);
				}
				return r;
			};
			return {
				recycleBatch(chunks) {
					const groups = new Map<ChunkBulkReader, Uint8Array[]>();
					for (const chunk of chunks) {
						const reader = ownersByBuffer.get(chunk.buffer);
						if (!reader) continue;
						const group = groups.get(reader);
						if (group) group.push(chunk);
						else groups.set(reader, [chunk]);
					}
					for (const [reader, group] of groups) {
						for (const chunk of group) ownersByBuffer.delete(chunk.buffer);
						reader.recycleBatch!(group);
					}
				},
				fallbackRangeCount() {
					let sum = 0;
					for (const r of opened.values()) {
						if (typeof r.fallbackRangeCount === "function") sum += r.fallbackRangeCount();
					}
					return sum;
				},
				async readRange(digest, expectedBytes, offset, length, opts) {
					const owner = await resolveOwner(digest, opts?.signal);
					const reader = getReader(owner);
					if (reader) {
						const chunk = await reader.readRange(digest, expectedBytes, offset, length, opts);
						if (reader.recycleBatch) ownersByBuffer.set(chunk.buffer, reader);
						return chunk;
					}
					return await readRangeFromStore(owner, digest, expectedBytes, offset, length, opts);
				},
				async readRanges(requests, opts) {
					if (requests.length === 0) return [];
					const owners = await Promise.all(requests.map((r) => resolveOwner(r.digest, opts?.signal)));
					const groups = new Map<ChunkStorage, { indices: number[]; reqs: ChunkByteRangeRequest[] }>();
					for (let i = 0; i < requests.length; i++) {
						const st = owners[i]!;
						let g = groups.get(st);
						if (!g) {
							g = { indices: [], reqs: [] };
							groups.set(st, g);
						}
						g.indices.push(i);
						g.reqs.push(requests[i]!);
					}
					const out = new Array<Uint8Array>(requests.length);
					await Promise.all(
						Array.from(groups.entries()).map(async ([st, g]) => {
							const reader = getReader(st);
							const vals = reader?.readRanges
								? await reader.readRanges(g.reqs, opts)
								: reader
									? await Promise.all(
											g.reqs.map((r) =>
												r.expectedBytes !== undefined
													? reader.readRange(r.digest, r.expectedBytes, r.offset, r.length, opts)
													: readRangeFromStore(st, r.digest, undefined, r.offset, r.length, opts),
											),
										)
									: st.readRanges
										? await st.readRanges(g.reqs, opts)
										: await Promise.all(
												g.reqs.map((r) => readRangeFromStore(st, r.digest, r.expectedBytes, r.offset, r.length, opts)),
											);
							for (let j = 0; j < g.indices.length; j++) {
								const chunk = vals[j]!;
								out[g.indices[j]!] = chunk;
								if (reader?.recycleBatch) ownersByBuffer.set(chunk.buffer, reader);
							}
						}),
					);
					return out;
				},
				close() {
					for (const r of opened.values()) r.close();
					opened.clear();
					ownersByBuffer = new WeakMap();
				},
			};
		};
	}

	return layered;
}

/** Dedicated public model weights & PrefixStatePack CDN origin (`uncommons-models`). */
export const DEFAULT_MODELS_CDN_ORIGIN = "https://models.uncommons-sandbox.dev";

function isUncommonsProdOrigin(origin: string): boolean {
	if (!origin) return false;
	try {
		const u = new URL(origin);
		if (u.protocol !== "https:") return false;
		const h = u.hostname.toLowerCase();
		return h === "uncommons.dev" || h === "uncommons-sandbox.dev" || h.endsWith(".uncommons-sandbox.dev");
	} catch {
		return false;
	}
}

/**
 * Default model pack sources:
 * - On production Uncommons origins (`uncommons.dev` / `*.uncommons-sandbox.dev`), prefer the dedicated
 *   edge-cached CDN (`https://models.uncommons-sandbox.dev/inkling-2-mini/<profile>/`) with automatic
 *   same-origin `/mirror/models/...` fallback.
 * - On localhost/test/custom origins, keep `${origin}/mirror/models/...` so local dev & E2E stay offline-capable.
 */
export function defaultInklingPackSources(profile: string, origin = ""): PackSource[] {
	if (!/^[A-Za-z0-9._-]+$/.test(profile) || profile === "." || profile === "..") {
		throw new Error(`Unsafe profile name: ${profile}`);
	}
	const mirrorSource: PackSource = { base: `${origin}/mirror/models/inkling-2-mini/${profile}/` };
	if (isUncommonsProdOrigin(origin)) {
		return [{ base: `${DEFAULT_MODELS_CDN_ORIGIN}/inkling-2-mini/${profile}/` }, mirrorSource];
	}
	return [mirrorSource];
}
