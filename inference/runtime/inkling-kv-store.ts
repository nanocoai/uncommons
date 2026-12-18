// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Persistent prompt-prefix KV store: keeps exported decode states (inkling-kv-checkpoints.ts) for token prefixes
// that agent sessions share (tools + system prompt), so a reloaded page resumes from disk instead of re-reading
// thousands of prompt tokens. Storage is pluggable (OPFS in the browser OS, memory or files elsewhere).
//
// Entry file (little-endian): "IKVP0001" | u32 headerBytes | header JSON | u32 tokens[] | parts...
// The header carries the model key, the state tree with part lengths, and a SHA-256 of all parts, which is checked
// before anything is loaded into an engine.

import type {
	InklingCheckpointable,
	InklingDeltaExportedState,
	InklingExportedState,
	InklingKvCheckpoints,
	InklingStateImportHeader,
	InklingStatePrefixMark,
	InklingStateSnapshot,
	InklingStateStreamWriter,
} from "./inkling-kv-checkpoints.ts";

/** Byte storage for prefix entries. `read` without a range returns the whole entry. */
export interface InklingKvStorage {
	list(): Promise<string[]>;
	read(name: string, start?: number, end?: number): Promise<Uint8Array | undefined>;
	write(name: string, chunks: readonly Uint8Array[]): Promise<void>;
	/**
	 * Optional bulk writer for brand-new content-addressed block files not yet referenced by any manifest.
	 * Must clean up partial orphan files it creates on failure; stores fall back to `write()` when omitted.
	 */
	writeBlocks?(items: readonly { name: string; chunks: readonly Uint8Array[] }[]): Promise<void>;
	remove(name: string): Promise<void>;
	/** Serialize model-level admission across cooperating store instances. */
	withAdmission?<T>(modelKey: string, run: () => Promise<T>, signal?: AbortSignal): Promise<T>;
}

export interface InklingKvRemoteResolveEvent {
	readonly kind: "hit" | "miss" | "error";
	readonly modelKey: string;
	readonly entryName: string;
	readonly tokens: number;
	readonly bytes?: number;
	readonly url?: string;
	readonly error?: string;
	readonly elapsedMs: number;
}

export interface InklingKvRemoteResolver {
	/** Ordered query-free base URLs hosting immutable content-addressed `<40hex>.ikvp` entries for this modelKey. */
	readonly baseUrls: readonly string[];
	readonly fetch?: typeof fetch;
	readonly rangeConcurrency?: number;
	readonly rangeMinBytes?: number;
	/** Abort an HTTP request with no progress for this long. Default 30,000 ms. */
	readonly stallTimeoutMs?: number;
	/** Timeout for fast existence `HEAD` probes in ms. Default 8,000 ms. */
	readonly headTimeoutMs?: number;
	/** Negative-lookup (404) memoization TTL in ms so ad-hoc prompts never spam CDN. Default 300,000 ms (5 min). */
	readonly missTtlMs?: number;
	readonly onEvent?: (event: InklingKvRemoteResolveEvent) => void;
}

export interface InklingKvRestoreOptions {
	/** Candidate canonical Layer 1 prefix lengths (e.g. `preambleEnd`, `stableCutPos`) to probe remotely on local miss. */
	readonly candidateLengths?: readonly number[];
	/** Only replace live GPU KV when a stored or remote prefix strictly exceeds this token count. */
	readonly minRestoreTokens?: number;
	/** After a failed import clears the live prefix, allow shorter local saves without lowering the download threshold. */
	readonly allowShorterAfterReset?: boolean;
	/** Skip a second wait for incoming transfers when retrying with local backups. */
	readonly skipIncomingWait?: boolean;
	/** A rejected streamed upgrade left the entire live prefix usable. */
	readonly onUnchangedAfterFailure?: (tokens: number) => void;
	/** Reports whether the restored prefix came from local OPFS or an on-demand remote CDN fetch. */
	readonly onSource?: (source: "opfs" | "cdn_fetched", meta: { tokens: number; entryName: string; url?: string }) => void;
	/** Fires when an on-demand CDN prefix download begins (`true`) and settles (`false`). */
	readonly onRemoteFetchState?: (fetching: boolean) => void;
}

export interface InklingKvPrefixStoreOptions {
	/** Identifies the weights and engine the states belong to; entries with another key are never loaded. */
	modelKey: string;
	/** Most bytes kept across entries (the one least recently saved or restored is evicted first). Default 1 GiB. */
	maxBytes?: number;
	/** Most entries kept. Default 8. */
	maxEntries?: number;
	/** Shortest stored prefix worth loading. Default 256 tokens. */
	minTokens?: number;
	/** Fixed token block size for chained deduplicated global-KV blocks (multiple of 8; 0 disables v2 blocks). Default 64. */
	blockTokens?: number;
	/** Optional first-class on-demand content-addressed CDN resolver probed before cold prefill on local miss. */
	remoteResolver?: InklingKvRemoteResolver;
}

interface StateShape {
	engine: string;
	layout: string;
	position: number;
	partLengths: number[];
	children?: StateShape[];
}

interface BlockRef {
	name: string;
	sha256: string;
	bytes: number;
}

interface EntryHeaderV1 {
	version: 1;
	modelKey: string;
	tokens: number;
	state: StateShape;
	partsSha256: string;
	createdAt: number;
	/** A whole chat rather than a prompt that sessions share. */
	chat?: boolean;
	/** Saved only into free room (an optional prompt end): chat saves may push it out. */
	optional?: boolean;
}

interface EntryHeaderV2 {
	version: 2;
	modelKey: string;
	tokens: number;
	blockTokens: number;
	globalPartCount: number;
	globalStrides: number[];
	/** When 0, deduplicates `state.children[0]` global parts on composed exports with empty root `parts` (e.g. InklingSpecLoop). */
	dedupChildIndex?: 0;
	state: StateShape;
	partsSha256: string;
	/** Hashed with `piecesSha256Hex`. Saves from older builds use a plain hash, whatever the size. */
	pieceHash?: true;
	blocks: BlockRef[];
	tail: BlockRef;
	createdAt: number;
	chat?: boolean;
	/** Saved only into free room (an optional prompt end): chat saves may push it out. */
	optional?: boolean;
}

interface EntryHeaderV3 {
	version: 3;
	modelKey: string;
	tokens: number;
	blockTokens: number;
	globalPartCount: number;
	globalStrides: number[];
	/** When 0, deduplicates `state.children[0]` global parts on composed exports with empty root `parts` (e.g. InklingSpecLoop). */
	dedupChildIndex?: 0;
	state: StateShape;
	/** Merkle SHA-256 over `blocks[]` and `tail` descriptors (single-pass save & restore without re-hashing full state). */
	partsSha256: string;
	/** Final chained block hash after `blocks[blocks.length - 1]`, enabling O(1) incremental delta chaining. */
	lastBlockChainHash: string;
	blocks: BlockRef[];
	tail: BlockRef;
	createdAt: number;
	chat?: boolean;
	/** Saved only into free room (an optional prompt end): chat saves may push it out. */
	optional?: boolean;
}

type EntryHeader = EntryHeaderV1 | EntryHeaderV2 | EntryHeaderV3;

/** Metadata receipt of a verified or committed v3 entry for incremental delta saves. */
export interface InklingKvV3Commit {
	readonly version: 3;
	readonly tokens: number;
	readonly blockTokens: number;
	readonly engine: string;
	readonly layout: string;
	readonly child0Layout?: string;
	readonly globalPartCount: number;
	readonly globalStrides: readonly number[];
	readonly blocks: readonly BlockRef[];
	readonly lastBlockChainHash: string;
}

/** Result of an incremental delta save (`saveDelta`). */
export type InklingKvDeltaSaveResult =
	| { readonly status: "saved"; readonly commit: InklingKvV3Commit }
	| { readonly status: "skipped" }
	| { readonly status: "needs_full_export" };

/** Composed streaming import coordinator (validates secondary children such as drafter before streaming child 0). */
export interface InklingComposedStreamContext {
	validateChildren(children: readonly InklingExportedState[]): void;
	streamChild0(stream: (writer: InklingStateStreamWriter) => Promise<void>): Promise<void>;
	finishChildren(): Promise<void>;
}

interface IndexEntry {
	name: string;
	header: EntryHeader;
	tokens: Uint32Array;
	/** Logical size of manifest + payload bytes. */
	bytes: number;
	/** Physical size of the manifest file itself. */
	manifestBytes: number;
}

interface BlockWritePlan {
	ref: BlockRef;
	chunks: Uint8Array[];
}

const MAGIC = "IKVP0001";
const MAGIC_V2 = "IKVP0002";
const MAGIC_V3 = "IKVP0003";
const SUFFIX = ".ikvp";
// Older stores sweep unknown magic for .ikvp files. Keep v2/v3 outside their scan.
const V2_SUFFIX = ".ikvp2";
// Flat-v2 readers sweep unknown manifests and unreferenced blocks.
const COMPOSED_SUFFIX = ".ikvp2c";
// v3 Merkle-block format: isolated from v1/v2 scanners & orphan sweepers so stale tabs never touch .ikvp3/.ikvb3.
const V3_SUFFIX = ".ikvp3";
const BLOCK_SUFFIX = ".ikvb";
const COMPOSED_BLOCK_SUFFIX = ".ikvbc";
const V3_BLOCK_SUFFIX = ".ikvb3";
const REVISION_SUFFIX = ".ikvr";
// Per-model side file: when each entry was last restored. Older stores never read or remove it.
const USES_SUFFIX = ".ikvu";
/** Restore times kept in the side file (well above the entry limits). */
const MAX_USES = 64;
const MAX_INDEX_AGE_MS = 5_000;
const DEFAULT_BLOCK_TOKENS = 64;
/** Chats kept besides the shared prompts (supports Looping + Workspace + Companion + 1 spare concurrently). */
const MAX_STORED_CHATS = 4;
/** A chat is saved each time it has grown this much so short/medium Companion & Workspace threads persist across reloads. */
const CHAT_SAVE_TOKENS = 1024;
/**
 * Longest chat saved in full: a full save reads all of it back into RAM. Longer chats can be saved only as deltas
 * on top of their stored blocks (`InklingKvPersistence.longChatFits`).
 */
const MAX_CHAT_TOKENS = 65_536;
/** Longest wait for a pre-computed prompt still downloading. Reading the fx prompt fresh took 35–92 s on tested Macs. */
const INCOMING_WAIT_MS = 30_000;
const HEX64_RE = /^[0-9a-f]{64}$/;
const BLOCK_NAME_RE = /^[0-9a-f]{16}-[0-9a-f]{40}\.ikvb$/;
const COMPOSED_BLOCK_NAME_RE = /^[0-9a-f]{16}-[0-9a-f]{40}\.ikvbc$/;
const V3_BLOCK_NAME_RE = /^[0-9a-f]{16}-[0-9a-f]{40}\.ikvb3$/;
const enc = new TextEncoder();
const dec = new TextDecoder();

async function sha256Hex(chunks: readonly Uint8Array[]): Promise<string> {
	// Consecutive views of one buffer (a state read back or loaded in one piece) are hashed in place, without a joined copy.
	const first = chunks[0];
	const last = chunks[chunks.length - 1];
	if (first && last && chunks.every((c, i) => c.buffer === first.buffer && (i === 0 || c.byteOffset === chunks[i - 1]!.byteOffset + chunks[i - 1]!.byteLength))) {
		return sha256BufferHex(new Uint8Array(first.buffer, first.byteOffset, last.byteOffset + last.byteLength - first.byteOffset));
	}
	let total = 0;
	for (const c of chunks) total += c.byteLength;
	const all = new Uint8Array(total);
	let off = 0;
	for (const c of chunks) {
		all.set(c, off);
		off += c.byteLength;
	}
	return sha256BufferHex(all);
}

const HASH_PIECE_BYTES = 16 << 20;
const BLOCK_IO_CONCURRENCY = 8;
const LARGE_BLOCK_WRITE_BYTES = 4 << 20;
const OPFS_WRITE_COALESCE_BYTES = 4 << 20;
const V2_SCAN_PREFETCH_BYTES = 2 << 20;
const MAX_VERIFIED_BLOCKS = 8192;
const HASH_WORKER = `onmessage = async ({ data }) => {
	if (data instanceof Uint8Array) {
		const digest = await crypto.subtle.digest("SHA-256", data).catch(() => null);
		postMessage([digest, data], [data.buffer]);
		return;
	}
	const { buf, lengths } = data;
	const jobs = new Array(lengths.length);
	let off = 0;
	for (let i = 0; i < lengths.length; i++) {
		const len = lengths[i];
		jobs[i] = crypto.subtle.digest("SHA-256", buf.subarray(off, off + len)).catch(() => null);
		off += len;
	}
	const digests = await Promise.all(jobs);
	for (let i = 0; i < digests.length; i++) {
		if (!digests[i]) { postMessage([null, buf], [buf.buffer]); return; }
	}
	postMessage([digests, buf], [buf.buffer]);
}`;

type Hash = (chunks: readonly Uint8Array[]) => Promise<string>;
interface PieceHasher {
	hash: Hash;
	hashMany(items: readonly (readonly Uint8Array[])[]): Promise<string[]>;
}

/** Run `fn` over `items` with bounded concurrency, stopping new starts on first error and draining all in-flight tasks before rethrowing. */
async function runPool<T>(
	items: readonly T[],
	concurrency: number,
	fn: (item: T, index: number) => Promise<void>,
): Promise<void> {
	if (items.length === 0) return;
	const workers = Math.min(Math.max(1, concurrency), items.length);
	let next = 0;
	let firstErrIndex = Infinity;
	let firstErr: unknown;
	const worker = async (): Promise<void> => {
		for (;;) {
			if (firstErrIndex < Infinity) return;
			const idx = next++;
			if (idx >= items.length) return;
			try {
				await fn(items[idx]!, idx);
			} catch (err) {
				if (idx < firstErrIndex) {
					firstErrIndex = idx;
					firstErr = err;
				}
				return;
			}
		}
	};
	await Promise.allSettled(Array.from({ length: workers }, worker));
	if (firstErrIndex < Infinity) throw firstErr;
}

const inlinePieceHasher: PieceHasher = {
	hash: sha256Hex,
	async hashMany(items) {
		let maxLen = 0;
		const sizes = new Uint32Array(items.length);
		for (let i = 0; i < items.length; i++) {
			let len = 0;
			for (const c of items[i]!) len += c.byteLength;
			sizes[i] = len;
			if (len > maxLen) maxLen = len;
		}
		const scratch = maxLen > 0 ? new Uint8Array(maxLen) : null;
		let allSingle = true;
		for (let i = 0; i < items.length; i++) {
			if (items[i]!.length !== 1) { allSingle = false; break; }
		}
		if (allSingle) return Promise.all(items.map((chunks) => sha256BufferHex(chunks[0]!)));
		const out = new Array<string>(items.length);
		const lanes = maxLen > 0 ? Math.min(4, items.length, Math.max(1, Math.floor((4 << 20) / maxLen))) : 1;
		if (lanes <= 1 || !scratch) {
			for (let i = 0; i < items.length; i++) {
				const chunks = items[i]!;
				const len = sizes[i]!;
				if (chunks.length === 1) {
					out[i] = await sha256BufferHex(chunks[0]!);
				} else if (len === 0 || !scratch) {
					out[i] = await sha256BufferHex(new Uint8Array(0));
				} else {
					let off = 0;
					for (const c of chunks) {
						scratch.set(c, off);
						off += c.byteLength;
					}
					out[i] = await sha256BufferHex(scratch.subarray(0, len));
				}
			}
			return out;
		}
		const scratches = [scratch, ...Array.from({ length: lanes - 1 }, () => new Uint8Array(maxLen))];
		let next = 0;
		await Promise.all(
			scratches.map(async (buf) => {
				for (;;) {
					const i = next++;
					if (i >= items.length) return;
					const chunks = items[i]!;
					const len = sizes[i]!;
					if (chunks.length === 1) {
						out[i] = await sha256BufferHex(chunks[0]!);
					} else if (len === 0) {
						out[i] = await sha256BufferHex(new Uint8Array(0));
					} else {
						let off = 0;
						for (const c of chunks) {
							buf.set(c, off);
							off += c.byteLength;
						}
						out[i] = await sha256BufferHex(buf.subarray(0, len));
					}
				}
			}),
		);
		return out;
	},
};

/**
 * Run `run` with a hash that takes neither much RAM nor the page's thread (Chrome hashes on the calling one): a worker
 * gets up to 16 MB at a time, in one buffer passed back and forth (batched for small blocks, streamed for >16 MB items).
 * Past 16 MB, the result is the hash of the pieces' hashes. Concurrent callers share one serialized queue.
 */
async function withPieceHash<T>(run: (hasher: PieceHasher) => Promise<T>): Promise<T> {
	let piece = new Uint8Array(HASH_PIECE_BYTES);
	let worker: Worker | null = null;
	let url: string | null = null;
	let closed = false;
	let workerDead = false;
	let rejectInFlight: ((err: Error) => void) | null = null;
	let queue: Promise<void> = Promise.resolve();
	const serialize = <R>(fn: () => Promise<R>): Promise<R> => {
		const res = queue.then(fn, fn);
		queue = res.then(() => {}, () => {});
		return res;
	};
	const revokeUrl = () => {
		if (!url) return;
		const toRevoke = url;
		url = null;
		try {
			URL.revokeObjectURL(toRevoke);
		} catch {}
	};
	const disableWorker = (reallocatePiece = true) => {
		workerDead = true;
		const pending = rejectInFlight;
		rejectInFlight = null;
		const w = worker;
		worker = null;
		if (w) {
			w.onmessage = null;
			w.onerror = null;
			w.onmessageerror = null;
			try {
				w.terminate();
			} catch {}
		}
		if (pending) pending(new Error(closed ? "hash worker closed" : "hash worker failed"));
		if (reallocatePiece && !closed && piece.buffer.byteLength < HASH_PIECE_BYTES) {
			piece = new Uint8Array(HASH_PIECE_BYTES);
		}
	};
	const hashPiece = (bytes: number): Promise<string> => {
		if (closed) return Promise.reject(new Error("hash worker closed"));
		const w = worker;
		if (!w) return sha256BufferHex(piece.subarray(0, bytes));
		if (workerDead) return Promise.reject(new Error("hash worker failed"));
		return new Promise((resolve, reject) => {
			rejectInFlight = reject;
			w.onmessage = ({ data }: MessageEvent<unknown>) => {
				rejectInFlight = null;
				w.onmessage = null;
				if (Array.isArray(data) && data[1] instanceof Uint8Array && data[1].buffer.byteLength >= HASH_PIECE_BYTES) {
					piece = new Uint8Array(data[1].buffer as ArrayBuffer);
					if (data[0] instanceof ArrayBuffer) {
						resolve(hex(data[0]));
						return;
					}
				}
				reject(new Error("hash worker failed"));
			};
			try {
				w.postMessage(piece.subarray(0, bytes), [piece.buffer]);
			} catch {
				rejectInFlight = null;
				w.onmessage = null;
				reject(new Error("hash worker failed"));
			}
		});
	};
	const hashBatchBuf = async (bytes: number, lengths: Uint32Array): Promise<string[]> => {
		if (closed) throw new Error("hash worker closed");
		const w = worker;
		if (!w) {
			const jobs = new Array<Promise<string>>(lengths.length);
			let off = 0;
			for (let i = 0; i < lengths.length; i++) {
				const len = lengths[i]!;
				jobs[i] = sha256BufferHex(piece.subarray(off, off + len));
				off += len;
			}
			return Promise.all(jobs);
		}
		if (workerDead) throw new Error("hash worker failed");
		return new Promise((resolve, reject) => {
			rejectInFlight = reject;
			w.onmessage = ({ data }: MessageEvent<unknown>) => {
				rejectInFlight = null;
				w.onmessage = null;
				if (Array.isArray(data) && data[1] instanceof Uint8Array && data[1].buffer.byteLength >= HASH_PIECE_BYTES) {
					piece = new Uint8Array(data[1].buffer as ArrayBuffer);
					const digests = data[0];
					if (
						Array.isArray(digests) &&
						digests.length === lengths.length &&
						digests.every((d): d is ArrayBuffer => d instanceof ArrayBuffer)
					) {
						resolve(digests.map(hex));
						return;
					}
				}
				reject(new Error("hash worker failed"));
			};
			try {
				w.postMessage({ buf: piece.subarray(0, bytes), lengths }, [piece.buffer]);
			} catch {
				rejectInFlight = null;
				w.onmessage = null;
				reject(new Error("hash worker failed"));
			}
		});
	};
	const hashSingleUnlocked: Hash = async (chunks) => {
		const hashes: string[] = [];
		let filled = 0;
		for (const c of chunks) {
			for (let off = 0; off < c.byteLength; ) {
				if (closed) throw new Error("hash worker closed");
				if (filled === HASH_PIECE_BYTES) {
					hashes.push(await hashPiece(filled));
					filled = 0;
				}
				const n = Math.min(c.byteLength - off, HASH_PIECE_BYTES - filled);
				piece.set(c.subarray(off, off + n), filled);
				off += n;
				filled += n;
			}
		}
		hashes.push(await hashPiece(filled));
		return hashes.length === 1 ? hashes[0]! : sha256BufferHex(enc.encode(hashes.join("\n")));
	};
	const hashUnlocked: Hash = async (chunks) => {
		if (closed) throw new Error("hash worker closed");
		if (workerDead && worker) disableWorker();
		try {
			return await hashSingleUnlocked(chunks);
		} catch (err) {
			if (closed || !worker) throw err;
			disableWorker();
			return hashSingleUnlocked(chunks);
		}
	};
	const hashManyUnlocked = async (items: readonly (readonly Uint8Array[])[]): Promise<string[]> => {
		if (closed) throw new Error("hash worker closed");
		if (workerDead && worker) disableWorker();
		const out = new Array<string>(items.length);
		let batchStart = 0;
		while (batchStart < items.length) {
			if (closed) throw new Error("hash worker closed");
			if (workerDead && worker) disableWorker();
			let firstLen = 0;
			for (const c of items[batchStart]!) firstLen += c.byteLength;
			if (firstLen > HASH_PIECE_BYTES) {
				out[batchStart] = await hashUnlocked(items[batchStart]!);
				batchStart++;
				continue;
			}
			const lengths: number[] = [];
			let filled = 0;
			let idx = batchStart;
			while (idx < items.length) {
				let itemLen = 0;
				for (const c of items[idx]!) itemLen += c.byteLength;
				if (itemLen > HASH_PIECE_BYTES || (lengths.length > 0 && filled + itemLen > HASH_PIECE_BYTES)) break;
				for (const c of items[idx]!) {
					piece.set(c, filled);
					filled += c.byteLength;
				}
				lengths.push(itemLen);
				idx++;
			}
			const lenArr = Uint32Array.from(lengths);
			let digests: string[];
			try {
				digests = await hashBatchBuf(filled, lenArr);
			} catch (err) {
				if (closed || !worker) throw err;
				disableWorker();
				// Refill piece after worker loss and hash this batch inline.
				let off = 0;
				for (let k = batchStart; k < idx; k++) {
					for (const c of items[k]!) {
						piece.set(c, off);
						off += c.byteLength;
					}
				}
				digests = await hashBatchBuf(filled, lenArr);
			}
			for (let k = 0; k < digests.length; k++) out[batchStart + k] = digests[k]!;
			batchStart = idx;
		}
		return out;
	};
	if (
		typeof Worker === "function" &&
		typeof Blob === "function" &&
		typeof URL !== "undefined" &&
		typeof URL.createObjectURL === "function"
	) {
		try {
			url = URL.createObjectURL(new Blob([HASH_WORKER], { type: "text/javascript" }));
			const w = new Worker(url);
			w.onerror = (ev: Event) => {
				ev?.preventDefault?.();
				workerDead = true;
				const pending = rejectInFlight;
				rejectInFlight = null;
				w.onmessage = null;
				pending?.(new Error("hash worker failed"));
			};
			w.onmessageerror = () => {
				workerDead = true;
				const pending = rejectInFlight;
				rejectInFlight = null;
				w.onmessage = null;
				pending?.(new Error("hash worker failed"));
			};
			worker = w;
		} catch {
			revokeUrl();
			worker = null;
			// Hash it here instead.
		}
	}
	const hasher: PieceHasher = {
		hash: (chunks) => serialize(() => hashUnlocked(chunks)),
		hashMany: (items) => serialize(() => hashManyUnlocked(items)),
	};
	try {
		return await run(hasher);
	} finally {
		closed = true;
		disableWorker(false);
		piece = new Uint8Array(0);
		revokeUrl();
	}
}

function hex(digest: ArrayBuffer): string {
	return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

async function sha256BufferHex(bytes: Uint8Array): Promise<string> {
	const buffer = bytes.buffer;
	const input = buffer instanceof ArrayBuffer ? new Uint8Array(buffer, bytes.byteOffset, bytes.byteLength) : bytes.slice();
	return hex(await crypto.subtle.digest("SHA-256", input));
}

/** The same hash for one item, without a worker if it is small. */
const piecesSha256Hex: Hash = (chunks) =>
	chunks.reduce((s, c) => s + c.byteLength, 0) <= HASH_PIECE_BYTES ? sha256Hex(chunks) : withPieceHash(({ hash }) => hash(chunks));

function flattenParts(state: InklingExportedState, out: Uint8Array[] = []): Uint8Array[] {
	out.push(...state.parts);
	for (const c of state.children ?? []) flattenParts(c, out);
	return out;
}

function shapeOf(state: InklingExportedState): StateShape {
	return {
		engine: state.engine,
		layout: state.layout,
		position: state.position,
		partLengths: state.parts.map((p) => p.byteLength),
		...(state.children?.length ? { children: state.children.map(shapeOf) } : {}),
	};
}

function shapeOfDelta(delta: InklingDeltaExportedState): StateShape {
	return {
		engine: delta.engine,
		layout: delta.layout,
		position: delta.position,
		partLengths: [...delta.fullPartLengths],
		...(delta.children?.length
			? { children: delta.children.map((c) => ("fullPartLengths" in c ? shapeOfDelta(c) : shapeOf(c))) }
			: {}),
	};
}

async function computeV3PartsSha256(blocks: readonly BlockRef[], tail: BlockRef): Promise<string> {
	const lines = new Array<string>(blocks.length + 2);
	lines[0] = "IKVP0003-PARTS";
	for (let i = 0; i < blocks.length; i++) {
		const b = blocks[i]!;
		lines[i + 1] = `${b.name}:${b.bytes}:${b.sha256}`;
	}
	lines[blocks.length + 1] = `TAIL:${tail.name}:${tail.bytes}:${tail.sha256}`;
	return sha256BufferHex(enc.encode(lines.join("\n")));
}

async function recomputeChainHash(
	modelKey: string,
	layoutKey: string,
	tokensU32: Uint32Array,
	blockTokens: number,
	blocks: readonly BlockRef[],
): Promise<string> {
	const chainPrefix = enc.encode(`IKVB0001\n${modelKey}\n${layoutKey}\n`);
	const tokByteLen = blockTokens * 4;
	const chainScratch = new Uint8Array(chainPrefix.byteLength + 64 + 1 + tokByteLen + 1 + 64);
	chainScratch.set(chainPrefix, 0);
	let parentHash = "root";
	for (let b = 0; b < blocks.length; b++) {
		const sha256 = blocks[b]!.sha256;
		const tokSlice = new Uint8Array(tokensU32.buffer, tokensU32.byteOffset + b * tokByteLen, tokByteLen);
		let off = chainPrefix.byteLength;
		for (let i = 0; i < parentHash.length; i++) chainScratch[off++] = parentHash.charCodeAt(i);
		chainScratch[off++] = 10; // '\n'
		chainScratch.set(tokSlice, off);
		off += tokByteLen;
		chainScratch[off++] = 10; // '\n'
		for (let i = 0; i < sha256.length; i++) chainScratch[off++] = sha256.charCodeAt(i);
		parentHash = await sha256BufferHex(chainScratch.subarray(0, off));
	}
	return parentHash;
}

async function verifyV3TokenChain(modelKey: string, modelTag: string, tokensU32: Uint32Array, hdr: EntryHeaderV3): Promise<boolean> {
	const layoutKey = hdr.dedupChildIndex === 0 ? `${hdr.state.layout}\nchild0:${hdr.state.children![0]!.layout}` : hdr.state.layout;
	const chainPrefix = enc.encode(`IKVB0001\n${modelKey}\n${layoutKey}\n`);
	const tokByteLen = hdr.blockTokens * 4;
	const chainScratch = new Uint8Array(chainPrefix.byteLength + 64 + 1 + tokByteLen + 1 + 64);
	chainScratch.set(chainPrefix, 0);
	let parentHash = "root";
	for (let b = 0; b < hdr.blocks.length; b++) {
		const ref = hdr.blocks[b]!;
		const tokSlice = new Uint8Array(tokensU32.buffer, tokensU32.byteOffset + b * tokByteLen, tokByteLen);
		let off = chainPrefix.byteLength;
		for (let i = 0; i < parentHash.length; i++) chainScratch[off++] = parentHash.charCodeAt(i);
		chainScratch[off++] = 10;
		chainScratch.set(tokSlice, off);
		off += tokByteLen;
		chainScratch[off++] = 10;
		for (let i = 0; i < ref.sha256.length; i++) chainScratch[off++] = ref.sha256.charCodeAt(i);
		parentHash = await sha256BufferHex(chainScratch.subarray(0, off));
		if (ref.name !== `${modelTag}-${parentHash.slice(0, 40)}${V3_BLOCK_SUFFIX}`) return false;
	}
	if (parentHash !== hdr.lastBlockChainHash) return false;
	const tailTokens = tokensU32.subarray(hdr.blocks.length * hdr.blockTokens);
	const tailHash = await sha256Hex([
		enc.encode(`IKVT0001\n${modelKey}\n${layoutKey}\n${parentHash}\n`),
		new Uint8Array(tailTokens.buffer, tailTokens.byteOffset, tailTokens.byteLength),
		enc.encode(`\n${hdr.tail.sha256}`),
	]);
	return hdr.tail.name === `${modelTag}-${tailHash.slice(0, 40)}${V3_BLOCK_SUFFIX}`;
}

function v3CommitFromHeader(hdr: EntryHeaderV3): InklingKvV3Commit {
	return {
		version: 3,
		tokens: hdr.tokens,
		blockTokens: hdr.blockTokens,
		engine: hdr.state.engine,
		layout: hdr.state.layout,
		...(hdr.dedupChildIndex === 0 && hdr.state.children?.[0] ? { child0Layout: hdr.state.children[0].layout } : {}),
		globalPartCount: hdr.globalPartCount,
		globalStrides: [...hdr.globalStrides],
		blocks: hdr.blocks.map((b) => ({ ...b })),
		lastBlockChainHash: hdr.lastBlockChainHash,
	};
}

class CorruptEntryError extends Error {
	constructor(
		readonly reason: string,
		readonly combinedMismatch = false,
	) {
		super(reason);
	}
}

function rebuild(shape: StateShape, parts: Uint8Array[], cursor: { i: number }): InklingExportedState {
	const own = shape.partLengths.map(() => parts[cursor.i++]!);
	const children = shape.children?.map((c) => rebuild(c, parts, cursor));
	return { engine: shape.engine, layout: shape.layout, position: shape.position, parts: own, ...(children ? { children } : {}) };
}

function totalPartBytes(shape: StateShape): number {
	let sum = 0;
	for (const n of shape.partLengths) {
		if (!Number.isSafeInteger(n) || n < 0 || sum > Number.MAX_SAFE_INTEGER - n) return Number.POSITIVE_INFINITY;
		sum += n;
	}
	for (const c of shape.children ?? []) {
		const child = totalPartBytes(c);
		if (!Number.isSafeInteger(child) || sum > Number.MAX_SAFE_INTEGER - child) return Number.POSITIVE_INFINITY;
		sum += child;
	}
	return sum;
}

function validShape(s: unknown, depth = 0): s is StateShape {
	if (depth > 4 || !s || typeof s !== "object") return false;
	const o = s as StateShape;
	return (
		typeof o.engine === "string" &&
		typeof o.layout === "string" &&
		Number.isSafeInteger(o.position) &&
		o.position >= 0 &&
		Array.isArray(o.partLengths) &&
		o.partLengths.every((n) => Number.isSafeInteger(n) && n >= 0) &&
		(o.children === undefined || (Array.isArray(o.children) && o.children.every((c) => validShape(c, depth + 1))))
	);
}

function validBlockRef(r: unknown, modelTag?: string, kind: "v2" | "v2c" | "v3" = "v2"): r is BlockRef {
	if (!r || typeof r !== "object") return false;
	const b = r as BlockRef;
	const re = kind === "v3" ? V3_BLOCK_NAME_RE : kind === "v2c" ? COMPOSED_BLOCK_NAME_RE : BLOCK_NAME_RE;
	return (
		typeof b.name === "string" &&
		re.test(b.name) &&
		(!modelTag || b.name.startsWith(`${modelTag}-`)) &&
		typeof b.sha256 === "string" &&
		HEX64_RE.test(b.sha256) &&
		Number.isSafeInteger(b.bytes) &&
		b.bytes >= 0
	);
}

function validBlockedHeaderCommon(o: EntryHeaderV2 | EntryHeaderV3, modelTag: string | undefined, refKind: "v2" | "v2c" | "v3"): boolean {
	if (
		typeof o.modelKey !== "string" ||
		!Number.isSafeInteger(o.tokens) ||
		o.tokens < 1 ||
		!Number.isSafeInteger(o.tokens * 4) ||
		!Number.isSafeInteger(o.blockTokens) ||
		o.blockTokens < 8 ||
		o.blockTokens % 8 !== 0 ||
		!validShape(o.state) ||
		o.state.position !== o.tokens ||
		typeof o.partsSha256 !== "string" ||
		!HEX64_RE.test(o.partsSha256) ||
		!Number.isFinite(o.createdAt) ||
		(o.chat !== undefined && typeof o.chat !== "boolean") ||
		(o.optional !== undefined && typeof o.optional !== "boolean")
	) {
		return false;
	}
	if (o.dedupChildIndex !== undefined && o.dedupChildIndex !== 0) return false;
	if (o.dedupChildIndex === 0) {
		if (
			o.state.partLengths.length !== 0 ||
			!Array.isArray(o.state.children) ||
			o.state.children.length < 1 ||
			o.state.children[0]!.position !== o.tokens
		) {
			return false;
		}
	}
	const targetShape = o.dedupChildIndex === 0 ? o.state.children![0]! : o.state;
	if (
		!Number.isSafeInteger(o.globalPartCount) ||
		o.globalPartCount < 1 ||
		o.globalPartCount !== targetShape.partLengths.length - 1 ||
		!Array.isArray(o.globalStrides) ||
		o.globalStrides.length !== o.globalPartCount ||
		!o.globalStrides.every((s) => Number.isSafeInteger(s) && s >= 1)
	) {
		return false;
	}
	const completeBlocks = Math.floor(o.tokens / o.blockTokens);
	if (completeBlocks < 1 || !Array.isArray(o.blocks) || o.blocks.length !== completeBlocks) return false;
	const strideSum = o.globalStrides.reduce((a, b) => a + b, 0);
	const expectedBlockBytes = o.blockTokens * strideSum;
	if (!Number.isSafeInteger(strideSum) || !Number.isSafeInteger(expectedBlockBytes) || !Number.isSafeInteger(completeBlocks * expectedBlockBytes)) {
		return false;
	}
	for (let i = 0; i < o.globalPartCount; i++) {
		if (completeBlocks * o.blockTokens * o.globalStrides[i]! > targetShape.partLengths[i]!) return false;
	}
	for (const b of o.blocks) {
		if (!validBlockRef(b, modelTag, refKind) || b.bytes !== expectedBlockBytes) return false;
	}
	const totalBytes = totalPartBytes(o.state);
	if (!Number.isSafeInteger(totalBytes)) return false;
	const expectedTailBytes = totalBytes - completeBlocks * expectedBlockBytes;
	return validBlockRef(o.tail, modelTag, refKind) && o.tail.bytes === expectedTailBytes;
}

function validHeaderV2(h: unknown, modelTag?: string): h is EntryHeaderV2 {
	if (!h || typeof h !== "object") return false;
	const o = h as EntryHeaderV2;
	if (o.version !== 2) return false;
	if (o.pieceHash !== undefined && o.pieceHash !== true) return false;
	return validBlockedHeaderCommon(o, modelTag, o.dedupChildIndex === 0 ? "v2c" : "v2");
}

function validHeaderV3(h: unknown, modelTag?: string): h is EntryHeaderV3 {
	if (!h || typeof h !== "object") return false;
	const o = h as EntryHeaderV3;
	if (o.version !== 3) return false;
	if (typeof o.lastBlockChainHash !== "string" || !HEX64_RE.test(o.lastBlockChainHash)) return false;
	return validBlockedHeaderCommon(o, modelTag, "v3");
}

function entryBlockRefs(header: EntryHeader): BlockRef[] {
	return header.version === 2 || header.version === 3 ? [...header.blocks, header.tail] : [];
}

function collectReferencedBlocks(entries: readonly IndexEntry[]): Map<string, number> {
	const refs = new Map<string, number>();
	for (const e of entries) {
		for (const b of entryBlockRefs(e.header)) refs.set(b.name, b.bytes);
	}
	return refs;
}

/** When an entry was last saved or restored: eviction keeps the most recent. */
function lastUse(e: IndexEntry, uses: ReadonlyMap<string, number>): number {
	return Math.max(e.header.createdAt, uses.get(e.name) ?? 0);
}

function physicalBytesOf(entries: readonly IndexEntry[]): number {
	let total = 0;
	for (const e of entries) total += e.manifestBytes;
	for (const bytes of collectReferencedBlocks(entries).values()) total += bytes;
	return total;
}

function deriveGlobalStrides(state: InklingExportedState, tokensLen: number): number[] | null {
	if (state.parts.length < 2) return null;
	const globalPartCount = state.parts.length - 1;
	const paddedPos = Math.ceil(tokensLen / 8) * 8;
	if (state.globalPartStrides !== undefined) {
		if (state.globalPartStrides.length !== globalPartCount) return null;
		const explicit: number[] = [];
		for (let i = 0; i < globalPartCount; i++) {
			const stride = state.globalPartStrides[i]!;
			const len = state.parts[i]!.byteLength;
			if (!Number.isSafeInteger(stride) || stride < 1 || !Number.isSafeInteger(paddedPos * stride)) return null;
			if (len < tokensLen * stride || len > paddedPos * stride || len % stride !== 0) return null;
			explicit.push(stride);
		}
		return explicit;
	}
	const strides: number[] = [];
	for (let i = 0; i < globalPartCount; i++) {
		const len = state.parts[i]!.byteLength;
		if (len <= 0) return null;
		if (len % paddedPos === 0) strides.push(len / paddedPos);
		else if (len % tokensLen === 0) strides.push(len / tokensLen);
		else return null;
	}
	return strides;
}

async function buildV3Plan(
	modelKey: string,
	modelTag: string,
	tokensU32: Uint32Array,
	state: InklingExportedState,
	blockTokens: number,
	hasher: PieceHasher,
): Promise<{
	globalPartCount: number;
	globalStrides: number[];
	dedupChildIndex?: 0;
	blockPlans: BlockWritePlan[];
	tailPlan: BlockWritePlan;
	lastBlockChainHash: string;
	partsSha256: string;
} | null> {
	if (blockTokens <= 0 || tokensU32.length < blockTokens) return null;
	let target: InklingExportedState;
	let dedupChildIndex: 0 | undefined;
	if (state.parts.length >= 2) {
		target = state;
	} else if (
		state.parts.length === 0 &&
		state.children &&
		state.children.length >= 1 &&
		state.children[0]!.position === tokensU32.length &&
		state.children[0]!.parts.length >= 2
	) {
		target = state.children[0]!;
		dedupChildIndex = 0;
	} else {
		return null;
	}
	const globalStrides = deriveGlobalStrides(target, tokensU32.length);
	if (!globalStrides) return null;
	const globalPartCount = globalStrides.length;
	const completeBlocks = Math.floor(tokensU32.length / blockTokens);
	if (completeBlocks < 1) return null;
	for (let i = 0; i < globalPartCount; i++) {
		if (completeBlocks * blockTokens * globalStrides[i]! > target.parts[i]!.byteLength) return null;
	}

	const layoutKey = dedupChildIndex === 0 ? `${state.layout}\nchild0:${target.layout}` : state.layout;
	const blockChunkLists: Uint8Array[][] = new Array(completeBlocks);
	const blockSizes = new Array<number>(completeBlocks);
	for (let b = 0; b < completeBlocks; b++) {
		const chunks: Uint8Array[] = new Array(globalPartCount);
		let bytes = 0;
		for (let i = 0; i < globalPartCount; i++) {
			const blkBytes = blockTokens * globalStrides[i]!;
			const slice = target.parts[i]!.subarray(b * blkBytes, (b + 1) * blkBytes);
			chunks[i] = slice;
			bytes += slice.byteLength;
		}
		blockChunkLists[b] = chunks;
		blockSizes[b] = bytes;
	}
	const blockShas = await hasher.hashMany(blockChunkLists);
	const tailChunks: Uint8Array[] = [];
	let tailBytes = 0;
	for (let i = 0; i < globalPartCount; i++) {
		const off = completeBlocks * blockTokens * globalStrides[i]!;
		const tailSlice = target.parts[i]!.subarray(off);
		if (tailSlice.byteLength > 0) {
			tailChunks.push(tailSlice);
			tailBytes += tailSlice.byteLength;
		}
	}
	const snap = target.parts[globalPartCount]!;
	tailChunks.push(snap);
	tailBytes += snap.byteLength;
	for (const child of target.children ?? []) {
		for (const cp of flattenParts(child)) {
			tailChunks.push(cp);
			tailBytes += cp.byteLength;
		}
	}
	if (dedupChildIndex === 0) {
		for (let c = 1; c < state.children!.length; c++) {
			for (const cp of flattenParts(state.children![c]!)) {
				tailChunks.push(cp);
				tailBytes += cp.byteLength;
			}
		}
	}
	// Overlap off-main-thread tail SHA-256 with the serial per-block chain hash loop.
	const tailShaP = hasher.hash(tailChunks).then(
		(value) => ({ ok: true as const, value }),
		(error) => ({ ok: false as const, error }),
	);
	const chainPrefix = enc.encode(`IKVB0001\n${modelKey}\n${layoutKey}\n`);
	const tokByteLen = blockTokens * 4;
	const chainScratch = new Uint8Array(chainPrefix.byteLength + 64 + 1 + tokByteLen + 1 + 64);
	chainScratch.set(chainPrefix, 0);
	const blockPlans: BlockWritePlan[] = new Array(completeBlocks);
	let parentHash = "root";
	for (let b = 0; b < completeBlocks; b++) {
		const sha256 = blockShas[b]!;
		const tokSlice = new Uint8Array(tokensU32.buffer, tokensU32.byteOffset + b * tokByteLen, tokByteLen);
		let off = chainPrefix.byteLength;
		for (let i = 0; i < parentHash.length; i++) chainScratch[off++] = parentHash.charCodeAt(i);
		chainScratch[off++] = 10; // '\n'
		chainScratch.set(tokSlice, off);
		off += tokByteLen;
		chainScratch[off++] = 10; // '\n'
		for (let i = 0; i < sha256.length; i++) chainScratch[off++] = sha256.charCodeAt(i);
		const chainHash = await sha256BufferHex(chainScratch.subarray(0, off));
		parentHash = chainHash;
		blockPlans[b] = {
			ref: { name: `${modelTag}-${chainHash.slice(0, 40)}${V3_BLOCK_SUFFIX}`, sha256, bytes: blockSizes[b]! },
			chunks: blockChunkLists[b]!,
		};
	}

	const tailRes = await tailShaP;
	if (!tailRes.ok) throw tailRes.error;
	const tailSha = tailRes.value;
	const tailTokSlice = new Uint8Array(
		tokensU32.buffer,
		tokensU32.byteOffset + completeBlocks * blockTokens * 4,
		(tokensU32.length - completeBlocks * blockTokens) * 4,
	);
	const tailHash = await sha256Hex([
		enc.encode(`IKVT0001\n${modelKey}\n${layoutKey}\n${parentHash}\n`),
		tailTokSlice,
		enc.encode(`\n${tailSha}`),
	]);
	const tailPlan: BlockWritePlan = {
		ref: { name: `${modelTag}-${tailHash.slice(0, 40)}${V3_BLOCK_SUFFIX}`, sha256: tailSha, bytes: tailBytes },
		chunks: tailChunks,
	};
	const partsSha256 = await computeV3PartsSha256(blockPlans.map((p) => p.ref), tailPlan.ref);
	return {
		globalPartCount,
		globalStrides,
		...(dedupChildIndex === 0 ? { dedupChildIndex: 0 as const } : {}),
		blockPlans,
		tailPlan,
		lastBlockChainHash: parentHash,
		partsSha256,
	};
}

async function buildV3DeltaPlan(
	modelKey: string,
	modelTag: string,
	tokensU32: Uint32Array,
	delta: InklingDeltaExportedState,
	blockTokens: number,
	reusedBlocks: readonly BlockRef[],
	startParentHash: string,
	hasher: PieceHasher,
): Promise<{
	globalPartCount: number;
	globalStrides: number[];
	dedupChildIndex?: 0;
	allBlocks: BlockRef[];
	newBlockPlans: BlockWritePlan[];
	tailPlan: BlockWritePlan;
	lastBlockChainHash: string;
	partsSha256: string;
} | null> {
	if (blockTokens <= 0 || reusedBlocks.length < 1 || !HEX64_RE.test(startParentHash)) return null;
	const baseBlocks = reusedBlocks.length;
	const basePos = baseBlocks * blockTokens;
	if (tokensU32.length < basePos) return null;
	let target: InklingDeltaExportedState;
	let dedupChildIndex: 0 | undefined;
	if (delta.parts.length >= 2) {
		target = delta;
	} else if (
		delta.parts.length === 0 &&
		delta.children &&
		delta.children.length >= 1 &&
		"fullPartLengths" in delta.children[0]! &&
		delta.children[0].position === tokensU32.length &&
		delta.children[0].parts.length >= 2
	) {
		target = delta.children[0];
		dedupChildIndex = 0;
	} else {
		return null;
	}
	if (target.startPosition !== basePos || target.position !== tokensU32.length) return null;
	const globalPartCount = target.parts.length - 1;
	if (target.globalPartStrides.length !== globalPartCount || target.fullPartLengths.length !== target.parts.length) return null;
	const globalStrides = [...target.globalPartStrides];
	if (!globalStrides.every((s) => Number.isSafeInteger(s) && s >= 1)) return null;
	const expectedBlockBytes = blockTokens * globalStrides.reduce((a, b) => a + b, 0);
	if (!Number.isSafeInteger(expectedBlockBytes) || expectedBlockBytes <= 0) return null;
	for (const ref of reusedBlocks) {
		if (!validBlockRef(ref, modelTag, "v3") || ref.bytes !== expectedBlockBytes) return null;
	}
	const completeBlocks = Math.floor(tokensU32.length / blockTokens);
	if (completeBlocks < baseBlocks) return null;
	const newBlockCount = completeBlocks - baseBlocks;
	for (let i = 0; i < globalPartCount; i++) {
		const baseBytes = basePos * globalStrides[i]!;
		if (target.fullPartLengths[i]! !== baseBytes + target.parts[i]!.byteLength) return null;
		if (newBlockCount * blockTokens * globalStrides[i]! > target.parts[i]!.byteLength) return null;
	}
	if (target.fullPartLengths[globalPartCount]! !== target.parts[globalPartCount]!.byteLength) return null;

	const layoutKey = dedupChildIndex === 0 ? `${delta.layout}\nchild0:${target.layout}` : delta.layout;
	const newBlockChunkLists: Uint8Array[][] = new Array(newBlockCount);
	for (let k = 0; k < newBlockCount; k++) {
		const chunks: Uint8Array[] = new Array(globalPartCount);
		for (let i = 0; i < globalPartCount; i++) {
			const blkBytes = blockTokens * globalStrides[i]!;
			chunks[i] = target.parts[i]!.subarray(k * blkBytes, (k + 1) * blkBytes);
		}
		newBlockChunkLists[k] = chunks;
	}
	const tailChunks: Uint8Array[] = [];
	let tailBytes = 0;
	for (let i = 0; i < globalPartCount; i++) {
		const off = newBlockCount * blockTokens * globalStrides[i]!;
		const tailSlice = target.parts[i]!.subarray(off);
		if (tailSlice.byteLength > 0) {
			tailChunks.push(tailSlice);
			tailBytes += tailSlice.byteLength;
		}
	}
	const snap = target.parts[globalPartCount]!;
	tailChunks.push(snap);
	tailBytes += snap.byteLength;
	if (dedupChildIndex === 0) {
		for (let c = 1; c < delta.children!.length; c++) {
			const child = delta.children![c]!;
			if ("fullPartLengths" in child) return null;
			for (const cp of flattenParts(child)) {
				tailChunks.push(cp);
				tailBytes += cp.byteLength;
			}
		}
	}
	const newBlockShas = newBlockCount > 0 ? await hasher.hashMany(newBlockChunkLists) : [];
	const tailShaP = hasher.hash(tailChunks).then(
		(value) => ({ ok: true as const, value }),
		(error) => ({ ok: false as const, error }),
	);
	const chainPrefix = enc.encode(`IKVB0001\n${modelKey}\n${layoutKey}\n`);
	const tokByteLen = blockTokens * 4;
	const chainScratch = new Uint8Array(chainPrefix.byteLength + 64 + 1 + tokByteLen + 1 + 64);
	chainScratch.set(chainPrefix, 0);
	const newBlockPlans: BlockWritePlan[] = new Array(newBlockCount);
	let parentHash = startParentHash;
	for (let k = 0; k < newBlockCount; k++) {
		const b = baseBlocks + k;
		const sha256 = newBlockShas[k]!;
		const tokSlice = new Uint8Array(tokensU32.buffer, tokensU32.byteOffset + b * tokByteLen, tokByteLen);
		let off = chainPrefix.byteLength;
		for (let i = 0; i < parentHash.length; i++) chainScratch[off++] = parentHash.charCodeAt(i);
		chainScratch[off++] = 10; // '\n'
		chainScratch.set(tokSlice, off);
		off += tokByteLen;
		chainScratch[off++] = 10; // '\n'
		for (let i = 0; i < sha256.length; i++) chainScratch[off++] = sha256.charCodeAt(i);
		const chainHash = await sha256BufferHex(chainScratch.subarray(0, off));
		parentHash = chainHash;
		newBlockPlans[k] = {
			ref: { name: `${modelTag}-${chainHash.slice(0, 40)}${V3_BLOCK_SUFFIX}`, sha256, bytes: expectedBlockBytes },
			chunks: newBlockChunkLists[k]!,
		};
	}

	const tailRes = await tailShaP;
	if (!tailRes.ok) throw tailRes.error;
	const tailSha = tailRes.value;
	const tailTokSlice = new Uint8Array(
		tokensU32.buffer,
		tokensU32.byteOffset + completeBlocks * blockTokens * 4,
		(tokensU32.length - completeBlocks * blockTokens) * 4,
	);
	const tailHash = await sha256Hex([
		enc.encode(`IKVT0001\n${modelKey}\n${layoutKey}\n${parentHash}\n`),
		tailTokSlice,
		enc.encode(`\n${tailSha}`),
	]);
	const tailPlan: BlockWritePlan = {
		ref: { name: `${modelTag}-${tailHash.slice(0, 40)}${V3_BLOCK_SUFFIX}`, sha256: tailSha, bytes: tailBytes },
		chunks: tailChunks,
	};
	const allBlocks = [...reusedBlocks.map((b) => ({ ...b })), ...newBlockPlans.map((p) => p.ref)];
	const partsSha256 = await computeV3PartsSha256(allBlocks, tailPlan.ref);
	return {
		globalPartCount,
		globalStrides,
		...(dedupChildIndex === 0 ? { dedupChildIndex: 0 as const } : {}),
		allBlocks,
		newBlockPlans,
		tailPlan,
		lastBlockChainHash: parentHash,
		partsSha256,
	};
}

function v2ManifestName(v1Name: string, composed = false): string {
	return v1Name.slice(0, -SUFFIX.length) + (composed ? COMPOSED_SUFFIX : V2_SUFFIX);
}

function v3ManifestName(v1Name: string): string {
	return v1Name.slice(0, -SUFFIX.length) + V3_SUFFIX;
}

function matchesManifestName(candidate: string, name: string): boolean {
	return (
		candidate === name ||
		(name.endsWith(SUFFIX) &&
			(candidate === v2ManifestName(name) || candidate === v2ManifestName(name, true) || candidate === v3ManifestName(name)))
	);
}

function isManifestFilename(name: string): boolean {
	return name.endsWith(SUFFIX) || name.endsWith(V2_SUFFIX) || name.endsWith(COMPOSED_SUFFIX) || name.endsWith(V3_SUFFIX);
}

function extractManifestNames(listed: Iterable<string>): Set<string> {
	const out = new Set<string>();
	for (const name of listed) if (isManifestFilename(name)) out.add(name);
	return out;
}

function sameNameSet(a: ReadonlySet<string>, b: ReadonlySet<string>): boolean {
	if (a.size !== b.size) return false;
	for (const name of a) if (!b.has(name)) return false;
	return true;
}

/** Canonical v1 or seed filename, also used to look up v2 manifests. */
export async function inklingKvEntryName(modelKey: string, tokens: ArrayLike<number>): Promise<string> {
	const tokenBytes = tokens instanceof Uint32Array
		? new Uint8Array(tokens.buffer, tokens.byteOffset, tokens.byteLength)
		: new Uint8Array(Uint32Array.from(tokens).buffer);
	const key = await sha256Hex([enc.encode(modelKey + "\n"), tokenBytes]);
	return key.slice(0, 40) + SUFFIX;
}

/** Saved decode states for token prefixes, one file each; loads verify the model key, shape and SHA-256. */
export class InklingKvPrefixStore {
	readonly modelKey: string;
	readonly maxBytes: number;
	readonly maxEntries: number;
	readonly minTokens: number;
	readonly blockTokens: number;
	private index: Promise<IndexEntry[]> | null = null;
	private indexRevision: string | null = null;
	private indexScannedAt = 0;
	/**
	 * Coherent snapshot cached exclusively while holding `withAdmission`. Reused on subsequent admitted writes
	 * only when both the on-disk `.ikvr` revision file (read directly post-lock) and the exact manifest filename
	 * set from a single `storage.list()` still match verbatim.
	 */
	private admittedIndex: IndexEntry[] | null = null;
	private admittedRevision: string | null = null;
	private admittedManifestNames: Set<string> | null = null;
	private readonly revisionName: Promise<string>;
	private readonly usesName: Promise<string>;
	private revisionCheck: Promise<string | null> | null = null;
	private freshness: Promise<IndexEntry[]> | null = null;
	private modelTagP: Promise<string> | null = null;
	private writes: Promise<void> = Promise.resolve();
	private readonly remoteResolver?: InklingKvRemoteResolver;
	/** Entries being downloaded and imported, by name: their token count and when the import settles. */
	private readonly incoming = new Map<string, { tokens: number; settled: Promise<void> }>();
	/** Negative-lookup TTL cache (`entryName -> expiresAtMs`) so ad-hoc prompts never spam CDN HEAD requests. */
	private readonly remoteMisses = new Map<string, number>();
	/** In-flight on-demand CDN fetches deduplicated by canonical entry name. */
	private readonly activeRemoteFetches = new Map<string, Promise<{ imported: boolean; entryName?: string; tokens?: number; url?: string }>>();
	/** Strictly increasing creation stamps, so eviction order is exact even for saves within one millisecond. */
	private lastCreatedAt = 0;
	/** Content-addressed blocks written or cryptographically verified by this store instance. */
	private readonly verifiedBlocks = new Map<string, { bytes: number; sha256: string }>();
	private readonly retainedDeltaBlocks = new Map<string, number>();
	private readonly deferredDeltaBlockRemovals = new Set<string>();

	retainDeltaBlocks(refs: readonly BlockRef[]): () => void {
		const names = [...new Set(refs.map((ref) => ref.name))];
		for (const name of names) this.retainedDeltaBlocks.set(name, (this.retainedDeltaBlocks.get(name) ?? 0) + 1);
		let released = false;
		return () => {
			if (released) return;
			released = true;
			const deferred: string[] = [];
			for (const name of names) {
				const count = this.retainedDeltaBlocks.get(name) ?? 0;
				if (count <= 1) {
					this.retainedDeltaBlocks.delete(name);
					if (this.deferredDeltaBlockRemovals.has(name)) deferred.push(name);
				} else {
					this.retainedDeltaBlocks.set(name, count - 1);
				}
			}
			if (deferred.length === 0) return;
			const cleanup = () => this.admit(async () => {
				const snapshot = await this.writableSnapshot(true);
				if (!snapshot) return;
				const live = collectReferencedBlocks(snapshot.list);
				for (const name of deferred) {
					if (this.retainedDeltaBlocks.has(name)) continue;
					if (!live.has(name) && snapshot.listed.has(name)) {
						this.verifiedBlocks.delete(name);
						await this.storage.remove(name);
					}
					this.deferredDeltaBlockRemovals.delete(name);
				}
			});
			this.writes = this.writes.then(cleanup, cleanup).catch(() => {});
		};
	}

	private rememberVerifiedBlock(ref: BlockRef): void {
		if (this.verifiedBlocks.size >= MAX_VERIFIED_BLOCKS && !this.verifiedBlocks.has(ref.name)) {
			const oldest = this.verifiedBlocks.keys().next().value;
			if (oldest !== undefined) this.verifiedBlocks.delete(oldest);
		}
		this.verifiedBlocks.set(ref.name, { bytes: ref.bytes, sha256: ref.sha256 });
	}

	constructor(
		private readonly storage: InklingKvStorage,
		opts: InklingKvPrefixStoreOptions,
	) {
		this.modelKey = opts.modelKey;
		this.maxBytes = opts.maxBytes ?? 1024 ** 3;
		this.maxEntries = opts.maxEntries ?? 8;
		this.minTokens = opts.minTokens ?? 256;
		this.blockTokens = opts.blockTokens ?? DEFAULT_BLOCK_TOKENS;
		this.remoteResolver = opts.remoteResolver;
		if (!this.modelKey) throw new RangeError("InklingKvPrefixStore needs a modelKey");
		if (!Number.isSafeInteger(this.maxBytes) || this.maxBytes < 0) {
			throw new RangeError("InklingKvPrefixStore maxBytes must be a non-negative safe integer");
		}
		if (!Number.isSafeInteger(this.maxEntries) || this.maxEntries < 0) {
			throw new RangeError("InklingKvPrefixStore maxEntries must be a non-negative safe integer");
		}
		if (!Number.isSafeInteger(this.minTokens) || this.minTokens < 0) {
			throw new RangeError("InklingKvPrefixStore minTokens must be a non-negative safe integer");
		}
		if (!Number.isSafeInteger(this.blockTokens) || this.blockTokens < 0 || (this.blockTokens > 0 && this.blockTokens % 8 !== 0)) {
			throw new RangeError("InklingKvPrefixStore blockTokens must be 0 or a positive multiple of 8");
		}
		this.revisionName = sha256BufferHex(enc.encode(`revision\n${this.modelKey}`)).then((hash) => hash + REVISION_SUFFIX);
		this.usesName = sha256BufferHex(enc.encode(`uses\n${this.modelKey}`)).then((hash) => hash + USES_SUFFIX);
	}

	private getModelTag(): Promise<string> {
		return (this.modelTagP ??= sha256BufferHex(enc.encode(this.modelKey)).then((h) => h.slice(0, 16)));
	}

	/** Separate metadata (manifests) and deduplicated payload (blocks + v1 bodies) byte counts for this model. */
	async storageStats(): Promise<{ manifests: number; blocks: number; metadataBytes: number; payloadBytes: number }> {
		const list = await this.entries();
		let metadataBytes = 0;
		let payloadBytes = 0;
		for (const e of list) {
			if (e.header.version === 2 || e.header.version === 3) {
				metadataBytes += e.manifestBytes;
			} else {
				const partBytes = totalPartBytes(e.header.state);
				metadataBytes += e.manifestBytes - partBytes;
				payloadBytes += partBytes;
			}
		}
		const blocks = collectReferencedBlocks(list);
		for (const b of blocks.values()) payloadBytes += b;
		return { manifests: list.length, blocks: blocks.size, metadataBytes, payloadBytes };
	}

	/** Lengths of the stored prefixes for this model, longest first. */
	async storedPrefixLengths(): Promise<number[]> {
		return (await this.entries()).map((e) => e.tokens.length).sort((a, b) => b - a);
	}

	/**
	 * Whether an imported entry of `bytes`, created at `createdAt` (ms), would fit by evicting only entries saved and
	 * last restored before it. Imports never displace newer entries, so a seed that the user's own saves pushed out is
	 * not downloaded again on every load.
	 */
	async hasRoomForImport(bytes: number, createdAt: number): Promise<boolean> {
		await this.writes;
		const check = async (admitted: boolean) => {
			if (admitted) {
				const snap = await this.writableSnapshot(true);
				return snap !== null && this.roomForImport(snap.list, bytes, createdAt, await this.readUses(snap.listed));
			}
			const list = await this.writableEntries(false);
			return list !== null && this.roomForImport(list, bytes, createdAt, await this.readUses());
		};
		return this.storage.withAdmission
			? this.storage.withAdmission(this.modelKey, () => check(true))
			: check(false);
	}

	/**
	 * Whether `bytes` more (across `count` new shared entries) fit beside every stored entry, evicting none. An estimate:
	 * pending writes and block sharing are not counted.
	 */
	async fitsFreeRoom(bytes: number, count = 1): Promise<boolean> {
		const list = await this.entries();
		return list.filter((e) => !e.header.chat).length + count <= this.maxEntries && physicalBytesOf(list) + bytes <= this.maxBytes;
	}

	private roomForImport(
		list: readonly IndexEntry[],
		bytes: number,
		createdAt: number,
		uses: ReadonlyMap<string, number>,
		chat = false,
		tokens?: Uint32Array,
	): boolean {
		if (!Number.isSafeInteger(bytes) || bytes < 0 || bytes > this.maxBytes || !Number.isFinite(createdAt)) return false;
		const isOlder = (e: IndexEntry) => lastUse(e, uses) < createdAt;
		if (!chat) {
			const newer = list.filter((e) => !isOlder(e));
			return newer.filter((e) => !e.header.chat).length + 1 <= this.maxEntries && physicalBytesOf(newer) + bytes <= this.maxBytes;
		}
		const continues = (e: IndexEntry) =>
			e.header.chat === true &&
			tokens !== undefined &&
			e.tokens.every((id, i) => id === tokens[i]);
		if (list.some((e) => continues(e) && !isOlder(e))) return false;
		const keep = list
			.filter((e) => !continues(e))
			.sort((a, b) => lastUse(b, uses) - lastUse(a, uses) || b.header.createdAt - a.header.createdAt);
		const sameKind = (e: IndexEntry) => e.header.chat === true;
		const optional = (e: IndexEntry) => !e.header.chat && e.header.optional === true;
		if (physicalBytesOf(keep.filter((e) => !e.header.chat && !optional(e))) + bytes > this.maxBytes) return false;
		if (tokens && tokens.length > MAX_CHAT_TOKENS && (
			keep.filter(sameKind).length >= MAX_STORED_CHATS ||
			physicalBytesOf(keep.filter((e) => !optional(e))) + bytes > this.maxBytes
		)) return false;
		const evict = (allowed: (e: IndexEntry) => boolean) => {
			const idx = keep.findLastIndex(allowed);
			return idx >= 0 ? keep.splice(idx, 1)[0] : undefined;
		};
		while (keep.length && physicalBytesOf(keep) + bytes > this.maxBytes) {
			const victim = evict(keep.some(optional) ? optional : sameKind);
			if (!victim || !isOlder(victim)) return false;
		}
		while (keep.some(sameKind) && keep.filter(sameKind).length + 1 > MAX_STORED_CHATS) {
			const victim = evict(sameKind);
			if (!victim || !isOlder(victim)) return false;
		}
		return true;
	}

	/** Record that entry `name`, `tokens` long, is queued or being downloaded and imported until `job` settles. */
	trackImport(name: string, tokens: number, job: Promise<unknown>): void {
		if (!Number.isSafeInteger(tokens) || tokens < this.minTokens) return;
		const entry = { tokens, settled: job.then(() => {}, () => {}) };
		this.incoming.set(name, entry);
		void entry.settled.then(() => {
			if (this.incoming.get(name) === entry) this.incoming.delete(name);
		});
	}

	/**
	 * Wait at most `maxMs` for a matching queued seed if it is longer than the best local hit. Returns whether it waited.
	 */
	async awaitIncoming(prompt: readonly number[], maxMs: number, signal?: AbortSignal, localTokens = 0): Promise<boolean> {
		signal?.throwIfAborted();
		if (!Number.isFinite(maxMs) || maxMs <= 0) return false;
		for (const [name, entry] of [...this.incoming]) {
			if (entry.tokens <= localTokens || entry.tokens >= prompt.length) continue;
			if ((await inklingKvEntryName(this.modelKey, prompt.slice(0, entry.tokens))) !== name) continue;
			signal?.throwIfAborted();
			let timer: ReturnType<typeof setTimeout> | undefined;
			let onAbort: (() => void) | undefined;
			let timedOut = false;
			try {
				await Promise.race([entry.settled, new Promise<void>((resolve) => {
					timer = setTimeout(() => { timedOut = true; resolve(); }, maxMs);
					onAbort = resolve;
					signal?.addEventListener("abort", onAbort, { once: true });
				})]);
			} finally {
				clearTimeout(timer);
				if (onAbort) signal?.removeEventListener("abort", onAbort);
			}
			signal?.throwIfAborted();
			// A download that outlasted one full wait may be stalled: later requests read the prompt instead of waiting again.
			if (timedOut && this.incoming.get(name) === entry) this.incoming.delete(name);
			return true;
		}
		return false;
	}

	/**
	 * On-demand, fail-closed content-addressed CDN prefix resolver.
	 * Probes immutable `<baseUrl>/<40hex>.ikvp` entries for canonical candidate prefix lengths strictly longer
	 * than `localTokens`, downloads and verifies the longest available match, and imports it into storage before
	 * cold prefill runs. Negative 404s memoize for `missTtlMs` so ad-hoc prompts add at most one fast `HEAD`.
	 */
	async resolveRemotePrefix(
		prompt: readonly number[],
		candidateLengths: readonly number[],
		signal?: AbortSignal,
		localTokens = 0,
		onRemoteFetchState?: (fetching: boolean) => void,
	): Promise<{ imported: boolean; entryName?: string; tokens?: number; url?: string }> {
		signal?.throwIfAborted();
		const resolver = this.remoteResolver;
		if (!resolver || resolver.baseUrls.length === 0 || candidateLengths.length === 0) {
			return { imported: false };
		}
		const uniqueCuts = [...new Set(candidateLengths)]
			.filter((cut) => Number.isSafeInteger(cut) && cut >= this.minTokens && cut < prompt.length && cut > localTokens)
			.sort((a, b) => b - a);
		if (uniqueCuts.length === 0) return { imported: false };

		const doFetch = resolver.fetch ?? fetch;
		const rangeConcurrency = resolver.rangeConcurrency ?? SEED_RANGE_CONCURRENCY;
		const rangeMinBytes = resolver.rangeMinBytes ?? SEED_RANGE_MIN_BYTES;
		const stallMs = resolver.stallTimeoutMs ?? SEED_STALL_TIMEOUT_MS;
		const headTimeoutMs = resolver.headTimeoutMs ?? 8_000;
		const missTtlMs = resolver.missTtlMs ?? 300_000;

		const rememberMiss = (entryName: string) => {
			if (missTtlMs <= 0) return;
			if (this.remoteMisses.size >= 256 && !this.remoteMisses.has(entryName)) {
				const oldest = this.remoteMisses.keys().next().value;
				if (oldest !== undefined) this.remoteMisses.delete(oldest);
			}
			this.remoteMisses.set(entryName, Date.now() + missTtlMs);
		};

		const ENTRY_NAME_RE = /^[0-9a-f]{40}\.ikvp$/;
		const PREFIX_PATH_RE = /^\/(?:mirror\/models\/)?prefixes\/[0-9a-f]{16,64}$/;
		const LEGACY_KV_PATH_RE = /^\/(?:mirror\/models\/)?[a-z0-9-]+\/[a-z0-9-]+\/kv-prefix$/;
		const isAllowedRemoteBase = (rawBase: string): string | null => {
			const trimmed = rawBase.trim().replace(/\/+$/, "");
			if (!trimmed || trimmed.includes("?") || trimmed.includes("#")) return null;
			try {
				const u = new URL(trimmed);
				const host = u.hostname.toLowerCase();
				const isPinnedCdn = u.protocol === "https:" && host === "models.uncommons-sandbox.dev";
				const isLoopback =
					(u.protocol === "http:" || u.protocol === "https:") &&
					(host === "127.0.0.1" || host === "localhost" || host === "[::1]");
				const isSameHostHttps =
					u.protocol === "https:" &&
					(host === "uncommons.dev" || host === "uncommons-sandbox.dev" || host.endsWith(".uncommons-sandbox.dev"));
				if (!isPinnedCdn && !isLoopback && !isSameHostHttps) return null;
				if (!PREFIX_PATH_RE.test(u.pathname) && !LEGACY_KV_PATH_RE.test(u.pathname)) return null;
				return trimmed;
			} catch {
				return null;
			}
		};

		for (const cut of uniqueCuts) {
			signal?.throwIfAborted();
			const prefixTokens = prompt.slice(0, cut);
			const entryName = await inklingKvEntryName(this.modelKey, prefixTokens);
			if (!ENTRY_NAME_RE.test(entryName)) continue;
			signal?.throwIfAborted();
			if (await this.hasEntryName(entryName)) {
				return { imported: false };
			}
			const existing = this.activeRemoteFetches.get(entryName);
			if (existing) {
				const joined = signal ? await awaitWithAbortSignal(existing, signal) : await existing;
				if (joined.imported) return joined;
				continue;
			}
			const missUntil = this.remoteMisses.get(entryName);
			if (missUntil !== undefined) {
				if (missUntil > Date.now()) continue;
				this.remoteMisses.delete(entryName);
			}

			const runFetch = async (): Promise<{ imported: boolean; entryName?: string; tokens?: number; url?: string }> => {
				const startedAt = Date.now();
				let sawNotFound = false;
				let sawTransientError = false;
				let sawInvalidRemote = false;

				for (const rawBase of resolver.baseUrls) {
					signal?.throwIfAborted();
					const base = isAllowedRemoteBase(rawBase);
					if (!base) continue;
					const url = `${base}/${entryName}`;
					let expectedBytes: number | null = null;
					try {
						const headRes = await fetchSeedResponse(
							doFetch,
							url,
							{ method: "HEAD", signal },
							headTimeoutMs,
							async (res, readSignal) => {
								void res.body?.cancel().catch(() => {});
								readSignal.throwIfAborted();
								return {
									status: res.status,
									ok: res.ok,
									contentLength: parseStrictContentLength(res.headers.get("content-length")),
								};
							},
						);
						if (headRes.status === 404 || headRes.status === 410) {
							sawNotFound = true;
							continue;
						}
						if (!headRes.ok) {
							sawTransientError = true;
							continue;
						}
						if (
							headRes.contentLength === null ||
							headRes.contentLength === "invalid" ||
							headRes.contentLength <= 0 ||
							headRes.contentLength > this.maxBytes
						) {
							sawInvalidRemote = true;
							resolver.onEvent?.({
								kind: "error",
								modelKey: this.modelKey,
								entryName,
								tokens: cut,
								url,
								error: `Invalid or oversized Content-Length (${String(headRes.contentLength)})`,
								elapsedMs: Date.now() - startedAt,
							});
							continue;
						}
						expectedBytes = headRes.contentLength;
					} catch (err) {
						if (signal?.aborted) throw err;
						sawTransientError = true;
						continue;
					}

					onRemoteFetchState?.(true);
					try {
						const file = await fetchSeedFile(
							doFetch,
							url,
							expectedBytes,
							signal,
							rangeMinBytes,
							rangeConcurrency,
							stallMs,
						);
						signal?.throwIfAborted();
						if (!file || file.byteLength !== expectedBytes) {
							sawInvalidRemote = true;
							resolver.onEvent?.({
								kind: "error",
								modelKey: this.modelKey,
								entryName,
								tokens: cut,
								url,
								error: `Downloaded byte length mismatch (got ${file?.byteLength ?? 0}, expected ${expectedBytes})`,
								elapsedMs: Date.now() - startedAt,
							});
							continue;
						}
						const written = await this.importEntry(file, entryName, signal, { onDemand: true });
						if (written || (await this.hasEntryName(entryName))) {
							this.invalidateIndex();
							resolver.onEvent?.({
								kind: "hit",
								modelKey: this.modelKey,
								entryName,
								tokens: cut,
								bytes: expectedBytes,
								url,
								elapsedMs: Date.now() - startedAt,
							});
							return { imported: true, entryName, tokens: cut, url };
						}
						sawInvalidRemote = true;
						resolver.onEvent?.({
							kind: "error",
							modelKey: this.modelKey,
							entryName,
							tokens: cut,
							url,
							error: "Remote prefix entry rejected (modelKey mismatch or storage admission refused)",
							elapsedMs: Date.now() - startedAt,
						});
					} catch (err) {
						if (signal?.aborted) throw err;
						sawInvalidRemote = true;
						resolver.onEvent?.({
							kind: "error",
							modelKey: this.modelKey,
							entryName,
							tokens: cut,
							url,
							error: err instanceof Error ? err.message : String(err),
							elapsedMs: Date.now() - startedAt,
						});
					} finally {
						onRemoteFetchState?.(false);
					}
				}

				if ((sawNotFound || sawInvalidRemote) && !sawTransientError) {
					rememberMiss(entryName);
					if (!sawInvalidRemote) {
						resolver.onEvent?.({
							kind: "miss",
							modelKey: this.modelKey,
							entryName,
							tokens: cut,
							elapsedMs: Date.now() - startedAt,
						});
					}
				}
				return { imported: false };
			};

			const job = runFetch();
			this.activeRemoteFetches.set(entryName, job);
			this.trackImport(entryName, cut, job);
			try {
				const res = await job;
				if (res.imported) return res;
			} finally {
				if (this.activeRemoteFetches.get(entryName) === job) {
					this.activeRemoteFetches.delete(entryName);
				}
			}
		}
		return { imported: false };
	}

	/** Whether an entry file with this name is stored for this model. */
	async hasEntryName(name: string): Promise<boolean> {
		return (await this.entries()).some((e) => matchesManifestName(e.name, name));
	}

	async has(tokens: readonly number[]): Promise<boolean> {
		const name = await inklingKvEntryName(this.modelKey, tokens);
		return (await this.entries()).some((e) => matchesManifestName(e.name, name));
	}

	/**
	 * Save `state` for `tokens` (`state.position === tokens.length`). Writes are serialized; the returned promise
	 * settles when this one is on storage. Evicts the entries least recently saved or restored beyond the count and byte budgets. A `chat`
	 * replaces the saves it continues and evicts only other chats.
	 */
	save(tokens: readonly number[], state: InklingExportedState, chat = false): Promise<void> {
		return this.saveV3(tokens, state, chat).then(() => undefined);
	}

	/** Save `state` (writing v3 `.ikvp3`/`.ikvb3` when deduplication applies) and return the committed v3 receipt, if any. */
	saveV3(tokens: readonly number[], state: InklingExportedState, chat = false, noEviction = false): Promise<InklingKvV3Commit | null> {
		const run = async (): Promise<InklingKvV3Commit | null> => {
			if (state.position !== tokens.length) throw new RangeError("Exported state position must equal the token count");
			const tokensU32 = Uint32Array.from(tokens);
			const [name, snap] = await Promise.all([
				inklingKvEntryName(this.modelKey, tokensU32),
				this.writableSnapshot(true),
			]);
			if (!snap) return null;
			const { list, listed } = snap;
			const existing = list.find((e) => matchesManifestName(e.name, name));
			if (existing) {
				await this.publishRevision(list, true, listed);
				return existing.header.version === 3 ? v3CommitFromHeader(existing.header) : null;
			}
			const parts = flattenParts(state);
			for (const e of list) this.lastCreatedAt = Math.max(this.lastCreatedAt, e.header.createdAt);
			this.lastCreatedAt = Math.max(Date.now(), this.lastCreatedAt + 1);
			const tokenBytes = new Uint8Array(tokensU32.buffer);
			const modelTag = await this.getModelTag();
			const totalPayloadBytes = parts.reduce((s, p) => s + p.byteLength, 0);
			const planAndHash = async (hasher: PieceHasher) => {
				const dedup = await buildV3Plan(this.modelKey, modelTag, tokensU32, state, this.blockTokens, hasher);
				if (dedup) return { dedup, partsSha256: dedup.partsSha256 };
				return { dedup: null, partsSha256: await sha256Hex(parts) };
			};
			const { dedup, partsSha256 } = totalPayloadBytes > HASH_PIECE_BYTES
				? await withPieceHash(planAndHash)
				: await planAndHash(inlinePieceHasher);
			if (dedup) {
				const header: EntryHeaderV3 = {
					version: 3,
					modelKey: this.modelKey,
					tokens: tokens.length,
					blockTokens: this.blockTokens,
					globalPartCount: dedup.globalPartCount,
					globalStrides: dedup.globalStrides,
					...(dedup.dedupChildIndex === 0 ? { dedupChildIndex: 0 as const } : {}),
					state: shapeOf(state),
					partsSha256,
					lastBlockChainHash: dedup.lastBlockChainHash,
					blocks: dedup.blockPlans.map((p) => p.ref),
					tail: dedup.tailPlan.ref,
					createdAt: this.lastCreatedAt,
					...(chat ? { chat } : {}),
					...(noEviction && !chat ? { optional: true as const } : {}),
				};
				const headerBytes = enc.encode(JSON.stringify(header));
				const prefix = new Uint8Array(12);
				prefix.set(enc.encode(MAGIC_V3), 0);
				new DataView(prefix.buffer).setUint32(8, headerBytes.byteLength, true);
				const manifestBytes = 12 + headerBytes.byteLength + tokenBytes.byteLength;
				const payloadBytes = dedup.blockPlans.reduce((s, p) => s + p.ref.bytes, 0) + dedup.tailPlan.ref.bytes;
				const published = await this.commit(
					list,
					{ name: v3ManifestName(name), header, tokens: tokensU32, bytes: manifestBytes + payloadBytes, manifestBytes },
					[prefix, headerBytes, tokenBytes],
					[...dedup.blockPlans, dedup.tailPlan],
					undefined,
					noEviction,
					listed,
				);
				return published ? v3CommitFromHeader(header) : null;
			}
			const header: EntryHeaderV1 = {
				version: 1,
				modelKey: this.modelKey,
				tokens: tokens.length,
				state: shapeOf(state),
				partsSha256,
				createdAt: this.lastCreatedAt,
				...(chat ? { chat } : {}),
				...(noEviction && !chat ? { optional: true as const } : {}),
			};
			const headerBytes = enc.encode(JSON.stringify(header));
			const prefix = new Uint8Array(12);
			prefix.set(enc.encode(MAGIC), 0);
			new DataView(prefix.buffer).setUint32(8, headerBytes.byteLength, true);
			const bytes = 12 + headerBytes.byteLength + tokenBytes.byteLength + parts.reduce((s, p) => s + p.byteLength, 0);
			await this.commit(
				list,
				{ name, header, tokens: tokensU32, bytes, manifestBytes: bytes },
				[prefix, headerBytes, tokenBytes, ...parts],
				undefined,
				undefined,
				noEviction,
				listed,
			);
			return null;
		};
		const admit = () => this.admit(run);
		const p = this.writes.then(admit, admit);
		this.writes = p.then(() => {}, () => {});
		return p;
	}

	/** Fast non-locking preflight: true iff every reused v3 block filename currently exists in storage. */
	async hasLiveBlocks(refs: readonly BlockRef[]): Promise<boolean> {
		if (refs.length === 0) return false;
		try {
			const listed = new Set(await this.storage.list());
			for (const ref of refs) {
				if (!listed.has(ref.name)) return false;
			}
			return true;
		} catch {
			return false;
		}
	}

	/**
	 * Incrementally save a v3 entry by reusing verified prefix blocks `reusedBlocks` and hashing/writing only
	 * newly grown blocks and tail from `delta`. Re-verifies every reused block under admission; returns
	 * `{ status: "needs_full_export" }` without writing anything if any reused block disappeared concurrently.
	 */
	saveDelta(
		tokens: readonly number[],
		delta: InklingDeltaExportedState,
		reusedBlocks: readonly BlockRef[],
		startParentHash: string,
		chat = false,
		noEviction = false,
	): Promise<InklingKvDeltaSaveResult> {
		return this.enqueueDelta(tokens, delta, () => ({ reusedBlocks, startParentHash }), chat, noEviction);
	}

	/**
	 * Like `saveDelta`, but resolves `reusedBlocks` and `startParentHash` after earlier queued writes finish.
	 * Returns `{ status: "needs_full_export" }` without acquiring admission when `resolveBase()` returns `null`.
	 */
	saveDeferredDelta(
		tokens: readonly number[],
		delta: InklingDeltaExportedState,
		resolveBase: () => Promise<{ reusedBlocks: readonly BlockRef[]; startParentHash: string } | null>,
		chat = false,
		noEviction = false,
	): Promise<InklingKvDeltaSaveResult> {
		return this.enqueueDelta(tokens, delta, resolveBase, chat, noEviction);
	}

	private enqueueDelta(
		tokens: readonly number[],
		delta: InklingDeltaExportedState,
		resolveBase: () =>
			| { reusedBlocks: readonly BlockRef[]; startParentHash: string }
			| Promise<{ reusedBlocks: readonly BlockRef[]; startParentHash: string } | null>,
		chat: boolean,
		noEviction: boolean,
	): Promise<InklingKvDeltaSaveResult> {
		let reusedBlocks: readonly BlockRef[] = [];
		let startParentHash = "";
		const run = async (): Promise<InklingKvDeltaSaveResult> => {
			if (delta.position !== tokens.length) throw new RangeError("Delta state position must equal the token count");
			const tokensU32 = Uint32Array.from(tokens);
			const tokenBytes = new Uint8Array(tokensU32.buffer);
			const modelTag = await this.getModelTag();
			const deltaPayloadBytes =
				delta.parts.reduce((s, p) => s + p.byteLength, 0) +
				(delta.children ?? []).reduce((s, c) => s + c.parts.reduce((acc, p) => acc + p.byteLength, 0), 0);
			const buildPlan = (hasher: PieceHasher) =>
				buildV3DeltaPlan(this.modelKey, modelTag, tokensU32, delta, this.blockTokens, reusedBlocks, startParentHash, hasher);
			// For inline-sized deltas (<=16 MiB, zero worker spawn), overlap pure WebCrypto block/tail hashing
			// with the single OPFS directory listing + revision read inside writableSnapshot(true).
			type DeltaPlanOutcome =
				| { ok: true; value: Awaited<ReturnType<typeof buildV3DeltaPlan>> }
				| { ok: false; error: unknown };
			const overlappedPlanP: Promise<DeltaPlanOutcome> | null =
				deltaPayloadBytes <= HASH_PIECE_BYTES
					? buildPlan(inlinePieceHasher).then(
							(value) => ({ ok: true as const, value }),
							(error) => ({ ok: false as const, error }),
						)
					: null;
			const [name, snap] = await Promise.all([
				inklingKvEntryName(this.modelKey, tokensU32),
				this.writableSnapshot(true),
			]);
			if (!snap) return { status: "skipped" };
			const { list, listed } = snap;
			const existing = list.find((e) => matchesManifestName(e.name, name));
			if (existing) {
				await this.publishRevision(list, true, listed);
				return existing.header.version === 3
					? { status: "saved", commit: v3CommitFromHeader(existing.header) }
					: { status: "skipped" };
			}
			const liveRefs = collectReferencedBlocks(list);
			const unverified: BlockRef[] = [];
			for (const ref of reusedBlocks) {
				if (!listed.has(ref.name)) return { status: "needs_full_export" };
				const known = this.verifiedBlocks.get(ref.name);
				if (!(known && known.bytes === ref.bytes && known.sha256 === ref.sha256 && liveRefs.has(ref.name))) {
					unverified.push(ref);
				}
			}
			if (unverified.length > 0) {
				let missingOrCorrupt = false;
				await runPool(unverified, BLOCK_IO_CONCURRENCY, async (ref) => {
					if (missingOrCorrupt) return;
					const blk = await this.storage.read(ref.name);
					if (!blk || blk.byteLength !== ref.bytes || (await piecesSha256Hex([blk])) !== ref.sha256) {
						missingOrCorrupt = true;
						return;
					}
					this.rememberVerifiedBlock(ref);
				});
				if (missingOrCorrupt) return { status: "needs_full_export" };
			}
			for (const e of list) this.lastCreatedAt = Math.max(this.lastCreatedAt, e.header.createdAt);
			this.lastCreatedAt = Math.max(Date.now(), this.lastCreatedAt + 1);
			let plan: Awaited<ReturnType<typeof buildV3DeltaPlan>>;
			if (overlappedPlanP) {
				const outcome = await overlappedPlanP;
				if (!outcome.ok) throw outcome.error;
				plan = outcome.value;
			} else {
				plan = await withPieceHash(buildPlan);
			}
			if (!plan) return { status: "needs_full_export" };
			const header: EntryHeaderV3 = {
				version: 3,
				modelKey: this.modelKey,
				tokens: tokens.length,
				blockTokens: this.blockTokens,
				globalPartCount: plan.globalPartCount,
				globalStrides: plan.globalStrides,
				...(plan.dedupChildIndex === 0 ? { dedupChildIndex: 0 as const } : {}),
				state: shapeOfDelta(delta),
				partsSha256: plan.partsSha256,
				lastBlockChainHash: plan.lastBlockChainHash,
				blocks: plan.allBlocks,
				tail: plan.tailPlan.ref,
				createdAt: this.lastCreatedAt,
				...(chat ? { chat } : {}),
				...(noEviction && !chat ? { optional: true as const } : {}),
			};
			const headerBytes = enc.encode(JSON.stringify(header));
			const prefix = new Uint8Array(12);
			prefix.set(enc.encode(MAGIC_V3), 0);
			new DataView(prefix.buffer).setUint32(8, headerBytes.byteLength, true);
			const manifestBytes = 12 + headerBytes.byteLength + tokenBytes.byteLength;
			const payloadBytes = plan.allBlocks.reduce((s, b) => s + b.bytes, 0) + plan.tailPlan.ref.bytes;
			const published = await this.commit(
				list,
				{ name: v3ManifestName(name), header, tokens: tokensU32, bytes: manifestBytes + payloadBytes, manifestBytes },
				[prefix, headerBytes, tokenBytes],
				[...plan.newBlockPlans, plan.tailPlan],
				undefined,
				noEviction,
				listed,
			);
			return published ? { status: "saved", commit: v3CommitFromHeader(header) } : { status: "skipped" };
		};
		const admit = async (): Promise<InklingKvDeltaSaveResult> => {
			const base = await resolveBase();
			if (!base) return { status: "needs_full_export" };
			reusedBlocks = base.reusedBlocks;
			startParentHash = base.startParentHash;
			return this.admit(run);
		};
		const p = this.writes.then(admit, admit);
		this.writes = p.then(() => {}, () => {});
		return p;
	}

	/**
	 * Add a complete entry file produced by another store with the same model key (for example a pre-computed seed
	 * downloaded with the model). The file is fully verified first: magic, header, model key, entry name, state
	 * shape and the SHA-256 of all parts. Resolves true when written, false when it is already stored, belongs to
	 * another model, or would only fit by evicting newer entries; rejects on a malformed or corrupt file. Writes are
	 * serialized with `save` and keep the file's createdAt, so a seed is evicted before anything saved after it.
	 * `expectedName` (a seed's published file name) must equal the entry's canonical name, so a file listed under
	 * another name cannot slip past the already-stored check. `signal` is checked when the queued write starts and
	 * after the checksum, up to the start of any eviction. Once eviction has begun the replacement is finished, so an
	 * abort after that point still writes the entry (`seedKvPrefixStore` then reports the abort to its caller).
	 */
	importEntry(file: Uint8Array, expectedName?: string, signal?: AbortSignal, opts?: { onDemand?: boolean }): Promise<boolean> {
		const run = async (): Promise<boolean> => {
			signal?.throwIfAborted();
			const info = parseKvEntryHeader(file);
			if (info.header.modelKey !== this.modelKey) return false;
			const tokens = info.tokens;
			const name = await inklingKvEntryName(this.modelKey, tokens);
			if (expectedName !== undefined && name !== expectedName) throw new Error("KV entry name does not match its tokens");
			if (info.bytes !== file.byteLength) throw new Error("KV entry length does not match its header");
			const buf = file.buffer;
			const payload = buf instanceof ArrayBuffer
				? new Uint8Array(buf, file.byteOffset + info.tokenEnd, file.byteLength - info.tokenEnd)
				: file.slice(info.tokenEnd);
			const digest = await sha256BufferHex(payload);
			if (digest !== info.header.partsSha256) throw new Error("KV entry checksum mismatch");
			signal?.throwIfAborted();
			const snap = await this.writableSnapshot(true);
			if (!snap) return false;
			const { list, listed } = snap;
			if (list.some((e) => matchesManifestName(e.name, name))) {
				await this.publishRevision(list, true, listed);
				return false;
			}
			const admissionAt = opts?.onDemand ? Math.max(info.header.createdAt, Date.now()) : info.header.createdAt;
			if (!this.roomForImport(list, info.bytes, admissionAt, await this.readUses(listed), info.header.chat === true, tokens)) return false;
			signal?.throwIfAborted();
			return await this.commit(
				list,
				{ name, header: info.header, tokens, bytes: info.bytes, manifestBytes: info.bytes },
				[file],
				undefined,
				signal,
				false,
				listed,
			);
		};
		let started = false;
		const admit = () => {
			started = true;
			signal?.throwIfAborted();
			return this.admit(run, signal);
		};
		const p = this.writes.then(admit, admit);
		this.writes = p.then(() => {}, () => {});
		if (!signal) return p;
		return new Promise<boolean>((resolve, reject) => {
			const cancelled = () => { if (!started) reject(signal.reason); };
			signal.addEventListener("abort", cancelled, { once: true });
			if (signal.aborted) cancelled();
			const clear = () => signal.removeEventListener("abort", cancelled);
			void p.then((value) => { clear(); resolve(value); }, (error) => { clear(); reject(error); });
		});
	}

	private admit<T>(run: () => Promise<T>, signal?: AbortSignal): Promise<T> {
		if (!this.storage.withAdmission) return run();
		return this.storage.withAdmission(this.modelKey, () => {
			this.index = null;
			this.indexRevision = null;
			return run();
		}, signal);
	}

	private async removeUnreferencedBlocks(victim: IndexEntry, retained: readonly IndexEntry[], listed?: Set<string>): Promise<void> {
		if (victim.header.version !== 2 && victim.header.version !== 3) return;
		const live = collectReferencedBlocks(retained);
		const toRemove: string[] = [];
		const seen = new Set<string>();
		for (const ref of entryBlockRefs(victim.header)) {
			if (live.has(ref.name) || seen.has(ref.name)) continue;
			if (this.retainedDeltaBlocks.has(ref.name)) {
				this.deferredDeltaBlockRemovals.add(ref.name);
				continue;
			}
			seen.add(ref.name);
			toRemove.push(ref.name);
		}
		await runPool(toRemove, BLOCK_IO_CONCURRENCY, async (name) => {
			this.verifiedBlocks.delete(name);
			listed?.delete(name);
			await this.storage.remove(name);
		});
	}

	private async sweepOrphanBlocks(retained: readonly IndexEntry[], listed?: Set<string>): Promise<void> {
		const modelTag = await this.getModelTag();
		const prefix = `${modelTag}-`;
		const live = collectReferencedBlocks(retained);
		const names = listed ? [...listed] : await this.storage.list();
		const orphans: string[] = [];
		for (const name of names) {
			if (
				!name.startsWith(prefix) ||
				(!name.endsWith(BLOCK_SUFFIX) && !name.endsWith(COMPOSED_BLOCK_SUFFIX) && !name.endsWith(V3_BLOCK_SUFFIX))
			) continue;
			if (live.has(name)) continue;
			if (this.retainedDeltaBlocks.has(name)) this.deferredDeltaBlockRemovals.add(name);
			else orphans.push(name);
		}
		await runPool(orphans, BLOCK_IO_CONCURRENCY, async (name) => {
			this.verifiedBlocks.delete(name);
			listed?.delete(name);
			await this.storage.remove(name).catch(() => {});
		});
	}

	/** Write one entry, using reference-aware deduplicated byte budgets and evicting oldest entries beyond budgets. */
	private async commit(
		list: IndexEntry[],
		entry: IndexEntry,
		chunks: readonly Uint8Array[],
		blockPlans?: readonly BlockWritePlan[],
		signal?: AbortSignal,
		noEviction = false,
		initialListed?: Set<string>,
	): Promise<boolean> {
		if (physicalBytesOf([entry]) > this.maxBytes) return false;
		signal?.throwIfAborted();
		const chat = entry.header.chat === true;
		if (noEviction && (
			physicalBytesOf([...list, entry]) > this.maxBytes ||
			list.filter((e) => (e.header.chat === true) === chat).length >= (chat ? MAX_STORED_CHATS : this.maxEntries)
		)) return false;
		const continues = (e: IndexEntry) => chat && e.header.chat === true && e.tokens.every((id, i) => id === entry.tokens[i]);
		const deferredVictims = list.filter(continues);
		const listed = initialListed ?? ((blockPlans || this.storage.withAdmission) ? new Set(await this.storage.list()) : undefined);
		const uses = await this.readUses(listed);
		const keep = list.filter((e) => !continues(e))
			.sort((a, b) => lastUse(b, uses) - lastUse(a, uses) || b.header.createdAt - a.header.createdAt);
		const sameKind = (e: IndexEntry) => (e.header.chat === true) === chat;
		const evict = (allowed: (e: IndexEntry) => boolean) => keep.splice(keep.findLastIndex(allowed), 1)[0]!;
		// Optional prompt-end entries only borrow free room: a chat save may push them out.
		const optional = (e: IndexEntry) => !e.header.chat && e.header.optional === true;
		if (chat && physicalBytesOf([...keep.filter((e) => !e.header.chat && !optional(e)), entry]) > this.maxBytes) return false;
		// A chat past MAX_CHAT_TOKENS (saved as deltas, see InklingKvPersistence.longChatFits) takes only free room: it can
		// replace its own shorter save, never push out another entry (#13900).
		if (chat && entry.tokens.length > MAX_CHAT_TOKENS && (
			keep.filter(sameKind).length >= MAX_STORED_CHATS ||
			physicalBytesOf([...keep.filter((e) => !optional(e)), entry]) > this.maxBytes
		)) return false;
		let published = false;
		let nextKeep: IndexEntry[] = [];
		// A tab closed mid-save leaves blocks no manifest names, outside the byte budget. `list` is a complete admitted
		// scan, so reclaim them here; keep any this entry will reuse.
		if (this.storage.withAdmission) await this.sweepOrphanBlocks([...list, entry], listed).catch(() => {});
		signal?.throwIfAborted();
		try {
			// Free physical byte headroom first if needed; defer count-only evictions until after publication so a failed write keeps existing entries.
			while (keep.length && physicalBytesOf([...keep, entry]) > this.maxBytes) {
				const victim = evict(chat && keep.some(optional) ? optional : (e) => !chat || sameKind(e));
				listed?.delete(victim.name);
				await this.storage.remove(victim.name);
				await this.removeUnreferencedBlocks(victim, [...keep, ...deferredVictims, entry], listed);
			}
			const limit = chat ? MAX_STORED_CHATS : this.maxEntries;
			while (keep.some(sameKind) && keep.filter(sameKind).length + 1 > limit) {
				deferredVictims.push(evict(sameKind));
			}
			if (blockPlans) {
				const liveRefs = collectReferencedBlocks([...keep, ...deferredVictims]);
				const seen = new Set<string>();
				const smallPlans: BlockWritePlan[] = [];
				const largePlans: BlockWritePlan[] = [];
				const newBulkPlans: BlockWritePlan[] = [];
				const useBulkWriter = typeof this.storage.writeBlocks === "function" && listed !== undefined;
				for (const plan of blockPlans) {
					if (seen.has(plan.ref.name)) continue;
					seen.add(plan.ref.name);
					if (useBulkWriter && !listed.has(plan.ref.name)) {
						newBulkPlans.push(plan);
					} else if (plan.ref.bytes > LARGE_BLOCK_WRITE_BYTES) {
						largePlans.push(plan);
					} else {
						smallPlans.push(plan);
					}
				}
				const writeOrVerify = async (plan: BlockWritePlan): Promise<void> => {
					const exists = listed ? listed.has(plan.ref.name) : true;
					if (exists) {
						const known = this.verifiedBlocks.get(plan.ref.name);
						if (known && known.bytes === plan.ref.bytes && known.sha256 === plan.ref.sha256 && liveRefs.has(plan.ref.name)) {
							return;
						}
						// Reuse existing verified content-addressed block without overwriting (protects concurrent readers).
						const existing = await this.storage.read(plan.ref.name);
						if (existing && existing.byteLength === plan.ref.bytes && (await piecesSha256Hex([existing])) === plan.ref.sha256) {
							this.rememberVerifiedBlock(plan.ref);
							return;
						}
					}
					this.verifiedBlocks.delete(plan.ref.name);
					await this.storage.write(plan.ref.name, plan.chunks);
					this.rememberVerifiedBlock(plan.ref);
					listed?.add(plan.ref.name);
				};
				const writeExisting = async (): Promise<void> => {
					await runPool(smallPlans, BLOCK_IO_CONCURRENCY, writeOrVerify);
					for (const plan of largePlans) await writeOrVerify(plan);
				};
				if (newBulkPlans.length > 0 && this.storage.writeBlocks) {
					const writeNewBulk = async (): Promise<void> => {
						for (const plan of newBulkPlans) this.verifiedBlocks.delete(plan.ref.name);
						await this.storage.writeBlocks!(
							newBulkPlans.map((plan) => ({ name: plan.ref.name, chunks: plan.chunks })),
						);
						for (const plan of newBulkPlans) {
							this.rememberVerifiedBlock(plan.ref);
							listed?.add(plan.ref.name);
						}
					};
					const settled = await Promise.allSettled([writeExisting(), writeNewBulk()]);
					for (const res of settled) {
						if (res.status === "rejected") throw res.reason;
					}
				} else {
					await writeExisting();
				}
			}
			await this.storage.write(entry.name, chunks);
			listed?.add(entry.name);
			published = true;
			nextKeep = [...keep, entry];
			for (const victim of deferredVictims) {
				listed?.delete(victim.name);
				await this.storage.remove(victim.name);
				await this.removeUnreferencedBlocks(victim, nextKeep, listed);
			}
			this.index = Promise.resolve(nextKeep);
		} catch (err) {
			// A failure after publication must not delete the replacement.
			if (!published) {
				await this.storage.remove(entry.name).catch(() => {});
				await this.sweepOrphanBlocks([...keep, ...deferredVictims]).catch(() => {});
			}
			this.verifiedBlocks.clear();
			this.clearAdmittedCache();
			this.index = null;
			this.indexRevision = null;
			throw err;
		}
		try {
			await this.publishRevision(nextKeep, false, listed);
		} catch (err) {
			this.clearAdmittedCache();
			this.indexRevision = null;
			throw err;
		}
		return true;
	}

	private async publishRevision(entries: readonly IndexEntry[], checkExisting = false, listed?: ReadonlySet<string>): Promise<void> {
		const revision = await sha256Hex([enc.encode(entries.map((e) => JSON.stringify([e.name, e.header.createdAt, e.header.partsSha256])).sort().join("\n"))]);
		if (!checkExisting || (await this.readRevisionDirect()) !== revision) {
			await this.storage.write(await this.revisionName, [enc.encode(revision)]);
		}
		const snapshot = [...entries];
		this.index = Promise.resolve(snapshot);
		this.indexRevision = revision;
		this.indexScannedAt = Date.now();
		if (this.storage.withAdmission && listed) {
			this.admittedIndex = snapshot;
			this.admittedRevision = revision;
			this.admittedManifestNames = extractManifestNames(listed);
		}
	}

	/**
	 * The longest stored prefix of `prompt` (at least `minTokens`, leaving at least one prompt token to prefill),
	 * or null. `load()` reads and verifies the entry; a corrupt entry is deleted and `load()` rejects.
	 * For v3 entries, `restoreInto()` streams verified blocks directly into a streaming target in bounded RAM.
	 * Call `recordRestore()` after the engine successfully imports the entry.
	 */
	async findLongestPrefix(prompt: readonly number[]): Promise<{
		readonly name: string;
		tokens: number;
		chat: boolean;
		v3Commit?: InklingKvV3Commit;
		load(signal?: AbortSignal): Promise<InklingExportedState>;
		restoreInto?(
			target: InklingPersistable,
			prefixTokens: readonly number[],
			signal?: AbortSignal,
			preserveSnapshotsThrough?: number,
		): Promise<InklingKvV3Commit>;
		recordRestore(): Promise<void>;
	} | null> {
		let best: IndexEntry | null = null;
		for (const e of await this.entries()) {
			const n = e.tokens.length;
			if (n < this.minTokens || n > prompt.length - 1 || (best && n <= best.tokens.length)) continue;
			let i = 0;
			while (i < n && e.tokens[i] === prompt[i]) i++;
			if (i === n) best = e;
		}
		if (!best) return null;
		const entry = best;
		return {
			name: entry.name,
			tokens: entry.tokens.length,
			chat: entry.header.chat === true,
			...(entry.header.version === 3 ? { v3Commit: v3CommitFromHeader(entry.header) } : {}),
			load: (signal) => this.loadEntry(entry, signal),
			...(entry.header.version === 3
				? {
						restoreInto: (
							target: InklingPersistable,
							prefixTokens: readonly number[],
							signal?: AbortSignal,
							preserveSnapshotsThrough?: number,
						) => this.restoreEntryInto(entry, target, prefixTokens, signal, preserveSnapshotsThrough),
					}
				: {}),
			recordRestore: () => this.recordUse(entry.name),
		};
	}

	/** Last restore time (ms) of each entry, by name, from the side file. Missing or damaged: none, the old order. */
	private async readUses(listed?: ReadonlySet<string>): Promise<Map<string, number>> {
		const uses = new Map<string, number>();
		try {
			const usesFile = await this.usesName;
			if (listed && !listed.has(usesFile)) return uses;
			const bytes = await this.storage.read(usesFile);
			const parsed: unknown = bytes && bytes.byteLength <= 1 << 16 ? JSON.parse(dec.decode(bytes)) : null;
			if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
				for (const [name, at] of Object.entries(parsed)) if (typeof at === "number" && Number.isFinite(at)) uses.set(name, at);
			}
		} catch {
			// A damaged side file only loses restore times.
		}
		return uses;
	}

	/** Queue a restore before later admission requests, without delaying the restored prompt. */
	private async recordUse(name: string): Promise<void> {
		const at = Date.now();
		const run = async () => {
			// List names only: a scan here could ask for this same lock (to remove a damaged entry) and wait on itself.
			const live = new Set(await this.storage.list());
			if (!live.has(name)) return;
			const uses = await this.readUses(live);
			for (const stale of uses.keys()) if (!live.has(stale)) uses.delete(stale);
			uses.set(name, Math.max(at, uses.get(name) ?? 0));
			const kept = [...uses].sort((a, b) => b[1] - a[1]).slice(0, MAX_USES);
			await this.storage.write(await this.usesName, [enc.encode(JSON.stringify(Object.fromEntries(kept)))]);
		};
		// Request the shared lock now: a later cross-tab import must not overtake this record
		// while this store is waiting for one of its earlier writes.
		const record = (async () => this.storage.withAdmission
			? this.storage.withAdmission(this.modelKey, run)
			: this.writes.then(run))();
		this.writes = Promise.allSettled([this.writes, record]).then(() => {});
		await this.writes;
	}

	/** The token ids of each saved chat. */
	async chats(): Promise<number[][]> {
		return (await this.entries()).filter((e) => e.header.chat).map((e) => [...e.tokens]);
	}

	/**
	 * How many leading tokens `prompt` shares with the stored entry it agrees with longest (0 when none). Unlike
	 * `findLongestPrefix`, the entry need not be a whole prefix of `prompt`: a stored session that diverges from
	 * `prompt` part-way (for example at a date in its system prompt) still marks where their shared text ends.
	 */
	async longestSharedPrefix(prompt: readonly number[]): Promise<number> {
		let best = 0;
		for (const e of await this.entries()) {
			const n = Math.min(e.tokens.length, prompt.length);
			if (n <= best) continue;
			let i = 0;
			while (i < n && e.tokens[i] === prompt[i]) i++;
			if (i > best) best = i;
		}
		return best;
	}

	/**
	 * Whether a chat entry for `tokens` could fit, before accounting for its JSON header. Chats never push out shared prompts (optional ones excepted), so its
	 * state (`stateBytes(n)` bytes at `n` tokens) has to fit beside them, less the blocks it would share with them.
	 * If `unlessStored` is supplied, also reject an existing entry in that same index read.
	 * An estimate only: actual block content and the admitted storage revision can differ.
	 */
	async chatFits(tokens: readonly number[], stateBytes: (position: number) => number, unlessStored?: string): Promise<boolean> {
		// Both entry formats store a 12-byte prefix and one uint32 per token. The JSON header is extra.
		const bytes = stateBytes(tokens.length) + 12 + tokens.length * 4;
		if (bytes > this.maxBytes) return false;
		const entries = await this.entries();
		if (unlessStored && entries.some((e) => matchesManifestName(e.name, unlessStored))) return false;
		// Optional prompt-end entries only borrow free room (commit() may push them out), so they don't count here.
		const shared = entries.filter((e) => !e.header.chat && e.header.optional !== true);
		let reusedBlocks = 0;
		if (this.blockTokens > 0) {
			for (const e of shared) {
				if (e.header.version !== 3 || e.header.blockTokens !== this.blockTokens) continue;
				const n = Math.min(e.tokens.length, tokens.length);
				let i = 0;
				while (i < n && e.tokens[i] === tokens[i]) i++;
				reusedBlocks = Math.max(reusedBlocks, Math.min(Math.floor(i / this.blockTokens), e.header.blocks.length));
			}
		}
		const reused = reusedBlocks > 0 ? Math.max(0, stateBytes(reusedBlocks * this.blockTokens) - stateBytes(0)) : 0;
		return physicalBytesOf(shared) + bytes - reused <= this.maxBytes;
	}

	/**
	 * Whether shared entries for `prefixes` fit in free room, less the blocks each would share with a stored entry
	 * or with a shorter planned entry in `prefixes`. Prefixes already stored (or repeated in `prefixes`) need no new
	 * entry or bytes. `stateBytes(n)` estimates the state at `n` tokens. An estimate only: commit() still checks exact
	 * bytes before a save that may not evict.
	 */
	async prefixesFitFreeRoom(prefixes: readonly (readonly number[])[], stateBytes: (position: number) => number): Promise<boolean> {
		const list = await this.entries();
		const sorted = [...prefixes].sort((a, b) => a.length - b.length);
		const planned: (readonly number[])[] = [];
		let newShared = 0;
		let need = 0;
		for (const tokens of sorted) {
			const sameTokens = (other: readonly number[] | Uint32Array) => {
				if (other.length !== tokens.length) return false;
				for (let i = 0; i < tokens.length; i++) if (other[i] !== tokens[i]) return false;
				return true;
			};
			if (list.some((e) => sameTokens(e.tokens)) || planned.some(sameTokens)) continue;
			newShared++;
			let reusedBlocks = 0;
			if (this.blockTokens > 0) {
				for (const prev of planned) {
					const n = Math.min(prev.length, tokens.length);
					let i = 0;
					while (i < n && prev[i] === tokens[i]) i++;
					reusedBlocks = Math.max(reusedBlocks, Math.floor(i / this.blockTokens));
				}
				for (const e of list) {
					if (e.header.version !== 3 || e.header.blockTokens !== this.blockTokens) continue;
					const n = Math.min(e.tokens.length, tokens.length);
					let i = 0;
					while (i < n && e.tokens[i] === tokens[i]) i++;
					reusedBlocks = Math.max(reusedBlocks, Math.min(Math.floor(i / this.blockTokens), e.header.blocks.length));
				}
			}
			const reused = reusedBlocks > 0 ? Math.max(0, stateBytes(reusedBlocks * this.blockTokens) - stateBytes(0)) : 0;
			need += Math.max(0, stateBytes(tokens.length) - reused) + 12 + tokens.length * 4;
			planned.push(tokens);
		}
		if (list.filter((e) => !e.header.chat).length + newShared > this.maxEntries) return false;
		return Number.isFinite(need) && physicalBytesOf(list) + need <= this.maxBytes;
	}

	/** Forget the in-memory index, verified-block cache, and last observed storage revision. */
	invalidateIndex(): void {
		this.clearAdmittedCache();
		this.index = null;
		this.indexRevision = null;
		this.verifiedBlocks.clear();
	}

	private async verifyV2ManifestAndBlocks(
		name: string,
		current: Uint8Array,
	): Promise<{ valid: boolean }> {
		const modelTag = await this.getModelTag();
		if (current.byteLength < 12 || dec.decode(current.subarray(0, 8)) !== MAGIC_V2) return { valid: false };
		const headerBytes = new DataView(current.buffer, current.byteOffset, 12).getUint32(8, true);
		if (headerBytes > 1 << 20 || 12 + headerBytes > current.byteLength) return { valid: false };
		let header: unknown;
		try {
			header = JSON.parse(dec.decode(current.subarray(12, 12 + headerBytes)));
		} catch {
			return { valid: false };
		}
		if (!validHeaderV2(header, modelTag) || header.modelKey !== this.modelKey) return { valid: false };
		const tokenEnd = 12 + headerBytes + header.tokens * 4;
		if (!Number.isSafeInteger(tokenEnd) || tokenEnd !== current.byteLength) return { valid: false };
		const tokens = new Uint32Array(current.slice(12 + headerBytes, tokenEnd).buffer);
		// Let operational digest rejections propagate so caller aborts best-effort cleanup without deleting.
		const canonical = await inklingKvEntryName(this.modelKey, tokens);
		if (name !== v2ManifestName(canonical, header.dedupChildIndex === 0) &&
			(header.dedupChildIndex === 0 || name !== canonical)) return { valid: false };
		for (const ref of entryBlockRefs(header)) {
			const blk = await this.storage.read(ref.name);
			// A listed block with an unavailable read is not proof of corruption.
			if (!blk) {
				if ((await this.storage.list()).includes(ref.name)) throw new Error("unavailable KV block");
				return { valid: false };
			}
			if (blk.byteLength !== ref.bytes) return { valid: false };
			if ((await (header.pieceHash ? piecesSha256Hex : sha256Hex)([blk])) !== ref.sha256) return { valid: false };
		}
		return { valid: true };
	}

	private async verifyV3ManifestAndBlocks(
		name: string,
		current: Uint8Array,
	): Promise<{ valid: boolean }> {
		const modelTag = await this.getModelTag();
		if (current.byteLength < 12 || dec.decode(current.subarray(0, 8)) !== MAGIC_V3) return { valid: false };
		const headerBytes = new DataView(current.buffer, current.byteOffset, 12).getUint32(8, true);
		if (headerBytes > 1 << 20 || 12 + headerBytes > current.byteLength) return { valid: false };
		let header: unknown;
		try {
			header = JSON.parse(dec.decode(current.subarray(12, 12 + headerBytes)));
		} catch {
			return { valid: false };
		}
		if (!validHeaderV3(header, modelTag) || header.modelKey !== this.modelKey) return { valid: false };
		const tokenEnd = 12 + headerBytes + header.tokens * 4;
		if (!Number.isSafeInteger(tokenEnd) || tokenEnd !== current.byteLength) return { valid: false };
		const tokens = new Uint32Array(current.slice(12 + headerBytes, tokenEnd).buffer);
		const canonical = await inklingKvEntryName(this.modelKey, tokens);
		if (name !== v3ManifestName(canonical)) return { valid: false };
		if ((await computeV3PartsSha256(header.blocks, header.tail)) !== header.partsSha256) return { valid: false };
		if (!(await verifyV3TokenChain(this.modelKey, modelTag, tokens, header))) return { valid: false };
		for (const ref of entryBlockRefs(header)) {
			const blk = await this.storage.read(ref.name);
			if (!blk) {
				if ((await this.storage.list()).includes(ref.name)) throw new Error("unavailable KV block");
				return { valid: false };
			}
			if (blk.byteLength !== ref.bytes) return { valid: false };
			if ((await piecesSha256Hex([blk])) !== ref.sha256) return { valid: false };
		}
		return { valid: true };
	}

	private async cleanupCorruptEntry(
		entry: IndexEntry,
		all: Uint8Array | undefined,
		why: string,
		combinedChecksumMismatch = false,
	): Promise<never> {
		this.verifiedBlocks.clear();
		this.clearAdmittedCache();
		// Missing or stale reads do not prove that the current file is corrupt.
		if (all) {
			await this.admit(async () => {
				const current = await this.storage.read(entry.name);
				if (!current) return;
				const magic = current.byteLength >= 8 ? dec.decode(current.subarray(0, 8)) : "";
				if (magic === MAGIC_V2 || magic === MAGIC_V3) {
					// An identical manifest names the same verified blocks and the same incorrect combined checksum.
					const unchangedMismatch = combinedChecksumMismatch && current.byteLength === all.byteLength &&
						current.every((byte, i) => byte === all[i]);
					const verified = magic === MAGIC_V3
						? await this.verifyV3ManifestAndBlocks(entry.name, current)
						: await this.verifyV2ManifestAndBlocks(entry.name, current);
					if (unchangedMismatch || !verified.valid) {
						await this.storage.remove(entry.name);
						const surviving = await this.scan(true);
						if (!this.partialIndexes.has(surviving)) await this.sweepOrphanBlocks(surviving);
					}
					return;
				}
				let info: ReturnType<typeof parseKvEntryHeader>;
				try {
					info = parseKvEntryHeader(current);
				} catch {
					await this.storage.remove(entry.name);
					return;
				}
				// A rejected digest is not a mismatch. Let it abort best-effort cleanup.
				const valid = info.header.modelKey === this.modelKey &&
					info.bytes === current.byteLength &&
					(await inklingKvEntryName(this.modelKey, info.tokens)) === entry.name &&
					(await sha256BufferHex(current.slice(info.tokenEnd))) === info.header.partsSha256;
				if (!valid) await this.storage.remove(entry.name);
			}).catch(() => {});
		}
		this.clearAdmittedCache();
		this.index = null;
		throw new CorruptEntryError(`KV prefix entry ${entry.name} rejected: ${why}`, combinedChecksumMismatch);
	}

	private verifyManifestBytes(entry: IndexEntry, all: Uint8Array | undefined): string | null {
		if (!all || all.byteLength !== entry.manifestBytes) return "length mismatch";
		const headerBytes = new DataView(all.buffer, all.byteOffset, all.byteLength).getUint32(8, true);
		const tokenOffset = 12 + headerBytes;
		const magic = entry.header.version === 3 ? MAGIC_V3 : entry.header.version === 2 ? MAGIC_V2 : MAGIC;
		if (dec.decode(all.subarray(0, 8)) !== magic || headerBytes > 1 << 20 || tokenOffset > all.byteLength) {
			return "manifest format mismatch";
		}
		let currentHeader: unknown;
		try {
			currentHeader = JSON.parse(dec.decode(all.subarray(12, tokenOffset)));
		} catch {
			return "invalid manifest header";
		}
		if (JSON.stringify(currentHeader) !== JSON.stringify(entry.header)) return "manifest header changed";
		const tokenEnd = tokenOffset + entry.tokens.length * 4;
		const indexedTokens = new Uint8Array(entry.tokens.buffer, entry.tokens.byteOffset, entry.tokens.byteLength);
		if (tokenEnd > all.byteLength || indexedTokens.some((byte, i) => byte !== all[tokenOffset + i])) {
			return "token prefix mismatch";
		}
		if ((entry.header.version === 2 || entry.header.version === 3) && tokenEnd !== all.byteLength) {
			return "manifest format mismatch";
		}
		return null;
	}

	/**
	 * Stream a v3 entry directly into `target` in adaptive bounded waves (up to 16 blocks / <= 4 MiB,
	 * peak JS heap ~= max(tail, 2*wave) instead of the entire 64K state), verifying every block & tail off-main-thread via SHA-256.
	 */
	private async restoreEntryInto(
		entry: IndexEntry,
		target: InklingPersistable,
		prefixTokens: readonly number[],
		signal?: AbortSignal,
		preserveSnapshotsThrough?: number,
	): Promise<InklingKvV3Commit> {
		signal?.throwIfAborted();
		if (entry.header.version !== 3) throw new Error("restoreEntryInto requires a v3 entry");
		const hdr = entry.header;
		const all = await this.storage.read(entry.name);
		signal?.throwIfAborted();
		const manifestErr = this.verifyManifestBytes(entry, all);
		if (manifestErr !== null) return this.cleanupCorruptEntry(entry, all, manifestErr);
		const expectedPartsSha = await computeV3PartsSha256(hdr.blocks, hdr.tail);
		signal?.throwIfAborted();
		if (expectedPartsSha !== hdr.partsSha256) {
			return this.cleanupCorruptEntry(entry, all, "v3 parts merkle checksum mismatch", true);
		}
		if (!(await verifyV3TokenChain(this.modelKey, await this.getModelTag(), entry.tokens, hdr))) {
			return this.cleanupCorruptEntry(entry, all, "v3 token chain mismatch", true);
		}

		const completeBlocks = hdr.blocks.length;
		const globalParts = hdr.globalPartCount;
		const targetShape = hdr.dedupChildIndex === 0 ? hdr.state.children![0]! : hdr.state;
		const totalPayloadBytes = totalPartBytes(hdr.state);

		const maxBlockBytes = completeBlocks > 0 ? hdr.blocks.reduce((m, b) => Math.max(m, b.bytes), 0) : 0;
		const waveSize =
			maxBlockBytes > 0 && maxBlockBytes <= 512 * 1024
				? Math.min(16, Math.max(BLOCK_IO_CONCURRENCY, Math.floor((4 << 20) / maxBlockBytes)))
				: BLOCK_IO_CONCURRENCY;

		type WaveReadResult = { ok: true; bufs: (Uint8Array | undefined)[] } | { ok: false; err: unknown };
		const startWaveRead = (start: number): Promise<WaveReadResult> => {
			const end = Math.min(completeBlocks, start + waveSize);
			const refs = hdr.blocks.slice(start, end);
			return Promise.all(refs.map((ref) => this.storage.read(ref.name))).then(
				(bufs): WaveReadResult => ({ ok: true, bufs }),
				(err): WaveReadResult => ({ ok: false, err }),
			);
		};

		type TailResult = { ok: true; tail: Uint8Array } | { ok: false; err: unknown };
		const readAndVerifyTail = async (hasher: PieceHasher, isCancelled?: () => boolean): Promise<Uint8Array> => {
			signal?.throwIfAborted();
			const tail = await this.storage.read(hdr.tail.name);
			signal?.throwIfAborted();
			if (isCancelled?.()) return new Uint8Array(0);
			if (!tail || tail.byteLength !== hdr.tail.bytes) {
				throw new CorruptEntryError(`missing or truncated tail ${hdr.tail.name}`);
			}
			const digest = await hasher.hash([tail]);
			signal?.throwIfAborted();
			if (isCancelled?.()) return new Uint8Array(0);
			if (digest !== hdr.tail.sha256) {
				throw new CorruptEntryError(`tail checksum mismatch ${hdr.tail.name}`);
			}
			return tail;
		};
		const startTailVerify = (hasher: PieceHasher, isCancelled: () => boolean): Promise<TailResult> =>
			readAndVerifyTail(hasher, isCancelled).then(
				(tail): TailResult => ({ ok: true, tail }),
				(err): TailResult => ({ ok: false, err }),
			);

		const streamBlocksAndTargetTail = async (
			hasher: PieceHasher,
			writer: InklingStateStreamWriter,
			opts?: { preVerifiedTail?: Uint8Array; prefetchedWave0?: Promise<WaveReadResult> | null },
		): Promise<void> => {
			let cancelled = false;
			const isCancelled = () => cancelled;
			// Start reading + hashing the tail concurrently with block waves so neither stalls the other.
			const tailJob: Promise<TailResult> | null = opts?.preVerifiedTail ? null : startTailVerify(hasher, isCancelled);
			let curReadsP: Promise<WaveReadResult> | null =
				completeBlocks > 0 ? (opts?.prefetchedWave0 ?? startWaveRead(0)) : null;
			let nextReadsP: Promise<WaveReadResult> | null = null;
			try {
				for (let start = 0; start < completeBlocks; start += waveSize) {
					signal?.throwIfAborted();
					const end = Math.min(completeBlocks, start + waveSize);
					const refs = hdr.blocks.slice(start, end);
					const readRes = await curReadsP!;
					curReadsP = null;
					signal?.throwIfAborted();
					if (!readRes.ok) throw readRes.err;
					const bufs = readRes.bufs;
					// Prefetch next wave from OPFS while hashing & streaming the current wave.
					if (end < completeBlocks) nextReadsP = startWaveRead(end);
					const items: Uint8Array[][] = new Array(refs.length);
					for (let k = 0; k < refs.length; k++) {
						const blk = bufs[k];
						const ref = refs[k]!;
						if (!blk || blk.byteLength !== ref.bytes) {
							throw new CorruptEntryError(`missing or truncated block ${ref.name}`);
						}
						items[k] = [blk];
					}
					const digests = await hasher.hashMany(items);
					signal?.throwIfAborted();
					for (let k = 0; k < refs.length; k++) {
						const ref = refs[k]!;
						if (digests[k] !== ref.sha256) {
							throw new CorruptEntryError(`block checksum mismatch ${ref.name}`);
						}
					}
					for (let k = 0; k < refs.length; k++) {
						signal?.throwIfAborted();
						const blk = bufs[k]!;
						const blockIdx = start + k;
						// Only interrupt a block if the next boundary would abort. A composed import
						// with a preverified tail finishes both models once its last block starts.
						const blockSignal = opts?.preVerifiedTail && blockIdx + 1 === completeBlocks ? undefined : signal;
						let bOff = 0;
						for (let i = 0; i < globalParts; i++) {
							const sliceLen = hdr.blockTokens * hdr.globalStrides[i]!;
							await writer.writeGlobalSlice(i, blockIdx * sliceLen, blk.subarray(bOff, bOff + sliceLen), blockSignal);
							bOff += sliceLen;
						}
						if (bOff !== blk.byteLength) throw new CorruptEntryError("block slice lengths do not add up");
					}
					curReadsP = nextReadsP;
					nextReadsP = null;
				}
				let tail: Uint8Array;
				if (opts?.preVerifiedTail) {
					tail = opts.preVerifiedTail;
				} else {
					const tailRes = await tailJob!;
					signal?.throwIfAborted();
					if (!tailRes.ok) throw tailRes.err;
					tail = tailRes.tail;
				}
				let tOff = 0;
				for (let i = 0; i < globalParts; i++) {
					const base = completeBlocks * hdr.blockTokens * hdr.globalStrides[i]!;
					const rem = targetShape.partLengths[i]! - base;
					if (rem > 0) {
						if (tOff + rem > tail.byteLength) throw new CorruptEntryError("tail part lengths do not add up");
						await writer.writeGlobalSlice(i, base, tail.subarray(tOff, tOff + rem));
						tOff += rem;
					}
				}
				const snapLen = targetShape.partLengths[globalParts]!;
				if (tOff + snapLen > tail.byteLength) throw new CorruptEntryError("tail snapshot length mismatch");
				if (hdr.dedupChildIndex !== 0 && tOff + snapLen !== tail.byteLength) {
					throw new CorruptEntryError("tail part lengths do not add up");
				}
				await writer.writeSnapshot(tail.subarray(tOff, tOff + snapLen));
			} finally {
				cancelled = true;
				// In-flight prefetch jobs wrap rejections into tagged results; touch them so nothing stays unobserved.
				if (curReadsP) void curReadsP.catch(() => {});
				if (nextReadsP) void nextReadsP.catch(() => {});
				if (tailJob) void tailJob.catch(() => {});
			}
		};

		const runStream = async (hasher: PieceHasher): Promise<void> => {
			if (hdr.dedupChildIndex === 0) {
				if (!target.importComposedStateStream || (targetShape.children?.length ?? 0) > 0) {
					throw new Error("composed streaming restore unsupported by target");
				}
				// Overlap wave 0 OPFS reads with tail read & verification; target GPU KV stays untouched until validateChildren passes.
				const wave0P = completeBlocks > 0 ? startWaveRead(0) : null;
				let tail: Uint8Array;
				try {
					tail = await readAndVerifyTail(hasher);
				} catch (err) {
					if (wave0P) void wave0P.catch(() => {});
					throw err;
				}
				let tOff = 0;
				for (let i = 0; i < globalParts; i++) {
					const base = completeBlocks * hdr.blockTokens * hdr.globalStrides[i]!;
					tOff += targetShape.partLengths[i]! - base;
				}
				tOff += targetShape.partLengths[globalParts]!;
				const extraChildren: InklingExportedState[] = [];
				for (let c = 1; c < hdr.state.children!.length; c++) {
					const childShape = hdr.state.children![c]!;
					const lengths: number[] = [];
					const walk = (s: StateShape) => {
						lengths.push(...s.partLengths);
						for (const sub of s.children ?? []) walk(sub);
					};
					walk(childShape);
					const childParts: Uint8Array[] = [];
					for (const len of lengths) {
						if (tOff + len > tail.byteLength) {
							if (wave0P) void wave0P.catch(() => {});
							throw new CorruptEntryError("tail child part lengths do not add up");
						}
						childParts.push(tail.subarray(tOff, tOff + len));
						tOff += len;
					}
					extraChildren.push(rebuild(childShape, childParts, { i: 0 }));
				}
				if (tOff !== tail.byteLength) {
					if (wave0P) void wave0P.catch(() => {});
					throw new CorruptEntryError("tail part lengths do not add up");
				}
				try {
					await target.importComposedStateStream(
						hdr.state,
						async (ctx) => {
							ctx.validateChildren(extraChildren);
							await ctx.streamChild0((writer) =>
								streamBlocksAndTargetTail(hasher, writer, { preVerifiedTail: tail, prefetchedWave0: wave0P }),
							);
							await ctx.finishChildren();
						},
						prefixTokens,
						preserveSnapshotsThrough,
					);
				} catch (err) {
					if (wave0P) void wave0P.catch(() => {});
					throw err;
				}
				return;
			}
			if (!target.importStateStream) throw new Error("streaming restore unsupported by target");
			await target.importStateStream(
				hdr.state,
				(writer) => streamBlocksAndTargetTail(hasher, writer),
				prefixTokens,
				preserveSnapshotsThrough,
			);
		};

		try {
			if (totalPayloadBytes > HASH_PIECE_BYTES || hdr.tail.bytes > HASH_PIECE_BYTES) {
				await withPieceHash(runStream);
			} else {
				await runStream(inlinePieceHasher);
			}
		} catch (err) {
			if (signal?.aborted) throw err;
			if (err instanceof CorruptEntryError) {
				return this.cleanupCorruptEntry(entry, all, err.reason, err.combinedMismatch);
			}
			throw err;
		}
		for (const ref of entryBlockRefs(hdr)) this.rememberVerifiedBlock(ref);
		return v3CommitFromHeader(hdr);
	}

	private async loadEntry(entry: IndexEntry, signal?: AbortSignal): Promise<InklingExportedState> {
		signal?.throwIfAborted();
		const all = await this.storage.read(entry.name);
		signal?.throwIfAborted();
		const fail = (why: string, combinedChecksumMismatch = false): Promise<never> =>
			this.cleanupCorruptEntry(entry, all, why, combinedChecksumMismatch);
		const manifestErr = this.verifyManifestBytes(entry, all);
		if (manifestErr !== null) return fail(manifestErr);
		const headerBytes = new DataView(all!.buffer, all!.byteOffset, all!.byteLength).getUint32(8, true);
		const tokenEnd = 12 + headerBytes + entry.tokens.length * 4;
		if (entry.header.version === 2 || entry.header.version === 3) {
			const hdr = entry.header;
			const isV3 = hdr.version === 3;
			if (isV3 && (await computeV3PartsSha256(hdr.blocks, hdr.tail)) !== hdr.partsSha256) {
				return fail("v3 parts merkle checksum mismatch", true);
			}
			if (isV3 && !(await verifyV3TokenChain(this.modelKey, await this.getModelTag(), entry.tokens, hdr))) {
				return fail("v3 token chain mismatch", true);
			}
			const completeBlocks = hdr.blocks.length;
			const globalParts = hdr.globalPartCount;
			// All parts in flattenParts order, as consecutive views of one buffer. A composed state has no parts of its
			// own, so the target's global parts come first and its snapshot, then every child part, follow them as in the
			// tail. Blocks are copied in and dropped batch by batch.
			const lengths: number[] = [];
			const walk = (s: StateShape) => {
				lengths.push(...s.partLengths);
				for (const c of s.children ?? []) walk(c);
			};
			walk(hdr.state);
			const whole = new Uint8Array(lengths.reduce((s, n) => s + n, 0));
			const parts: Uint8Array[] = [];
			for (let i = 0, at = 0; i < lengths.length; at += lengths[i]!, i++) parts.push(whole.subarray(at, at + lengths[i]!));
			const usePieceHash = isV3 || Boolean(hdr.pieceHash);
			const needsPieceWorker = Boolean(
				usePieceHash &&
					(whole.byteLength > HASH_PIECE_BYTES ||
						hdr.tail.bytes > HASH_PIECE_BYTES ||
						hdr.blocks.some((ref) => ref.bytes > HASH_PIECE_BYTES)),
			);
			const verifyBlocked = async (hasher: PieceHasher): Promise<string | undefined> => {
				const checkHash: Hash = usePieceHash
					? (chunks) =>
							chunks.reduce((s, c) => s + c.byteLength, 0) <= HASH_PIECE_BYTES ? sha256Hex(chunks) : hasher.hash(chunks)
					: sha256Hex;
				const totalItems = completeBlocks + 1;
				const problems = new Array<string | undefined>(totalItems);
				const rejects = new Array<{ err: unknown } | undefined>(totalItems);
				let stopAt = totalItems;
				let nextOrder = 0;
				const workers = Math.min(BLOCK_IO_CONCURRENCY, totalItems);
				// Schedule the large tail (sliding KV + conv snapshot) first so it overlaps with small block reads
				// instead of becoming a serial straggler, while preserving exact manifest-order error precedence.
				const readOne = async (): Promise<void> => {
					for (;;) {
						if (signal?.aborted) return;
						const order = nextOrder++;
						if (order >= totalItems) return;
						const idx = order === 0 ? completeBlocks : order - 1;
						if (idx >= stopAt) continue;
						const isTail = idx === completeBlocks;
						const ref = isTail ? hdr.tail : hdr.blocks[idx]!;
						try {
							const blk = await this.storage.read(ref.name);
							if (signal?.aborted) return;
							if (!blk || blk.byteLength !== ref.bytes) {
								problems[idx] = isTail ? `missing or truncated tail ${ref.name}` : `missing or truncated block ${ref.name}`;
								if (idx < stopAt) stopAt = idx;
								if (!isTail) return;
								continue;
							}
							const digest = blk.byteLength <= HASH_PIECE_BYTES
								? (isV3 && needsPieceWorker ? (await hasher.hashMany([[blk]]))[0]! : await sha256BufferHex(blk))
								: await checkHash([blk]);
							if (signal?.aborted) return;
							if (digest !== ref.sha256) {
								problems[idx] = isTail ? `tail checksum mismatch ${ref.name}` : `block checksum mismatch ${ref.name}`;
								if (idx < stopAt) stopAt = idx;
								if (!isTail) return;
								continue;
							}
							if (!isTail) {
								let bOff = 0;
								for (let i = 0; i < globalParts; i++) {
									const sliceLen = hdr.blockTokens * hdr.globalStrides[i]!;
									parts[i]!.set(blk.subarray(bOff, bOff + sliceLen), idx * sliceLen);
									bOff += sliceLen;
								}
								if (bOff !== blk.byteLength) {
									problems[idx] = "block slice lengths do not add up";
									if (idx < stopAt) stopAt = idx;
									return;
								}
							} else {
								let tOff = 0;
								for (let i = 0; i < globalParts; i++) {
									const base = completeBlocks * hdr.blockTokens * hdr.globalStrides[i]!;
									const rem = parts[i]!.byteLength - base;
									if (rem > 0) {
										parts[i]!.set(blk.subarray(tOff, tOff + rem), base);
										tOff += rem;
									}
								}
								const rest = parts[globalParts]!.byteOffset;
								if (blk.byteLength - tOff !== whole.byteLength - rest) {
									problems[idx] = "tail part lengths do not add up";
									if (idx < stopAt) stopAt = idx;
									continue;
								}
								whole.set(blk.subarray(tOff), rest);
							}
						} catch (err) {
							rejects[idx] = { err };
							if (idx < stopAt) stopAt = idx;
							if (!isTail) return;
						}
					}
				};
				await Promise.allSettled(Array.from({ length: workers }, readOne));
				signal?.throwIfAborted();
				for (let idx = 0; idx < totalItems; idx++) {
					if (rejects[idx] !== undefined) throw rejects[idx]!.err;
					if (problems[idx] !== undefined) return problems[idx];
				}
				if (!isV3) {
					const combinedDigest = await checkHash(parts);
					signal?.throwIfAborted();
					if (combinedDigest !== hdr.partsSha256) return "reconstructed state checksum mismatch";
				}
				return undefined;
			};
			const problem = needsPieceWorker
				? await withPieceHash(verifyBlocked)
				: await verifyBlocked(inlinePieceHasher);
			if (problem !== undefined) return fail(problem, problem === "reconstructed state checksum mismatch");
			for (const ref of entryBlockRefs(hdr)) this.rememberVerifiedBlock(ref);
			return rebuild(hdr.state, parts, { i: 0 });
		}
		let off = tokenEnd;
		const parts: Uint8Array[] = [];
		const lengths: number[] = [];
		const walk = (s: StateShape) => {
			lengths.push(...s.partLengths);
			for (const c of s.children ?? []) walk(c);
		};
		walk(entry.header.state);
		for (const n of lengths) {
			parts.push(all!.subarray(off, off + n));
			off += n;
		}
		if (off !== all!.byteLength) return fail("part lengths do not add up");
		// The verified part ranges are consecutive views of the entry payload.
		// WebCrypto requires ordinary backing storage, so keep the copy for shared-buffer adapters.
		const digest = all!.buffer instanceof ArrayBuffer
			? await sha256BufferHex(new Uint8Array(all!.buffer, all!.byteOffset + tokenEnd, all!.byteLength - tokenEnd))
			: await sha256Hex(parts);
		if (digest !== entry.header.partsSha256) return fail("checksum mismatch");
		return rebuild(entry.header.state, parts, { i: 0 });
	}

	private readonly partialIndexes = new WeakSet<IndexEntry[]>();

	private clearAdmittedCache(): void {
		this.admittedIndex = null;
		this.admittedRevision = null;
		this.admittedManifestNames = null;
	}

	private async writableEntries(admitted = false): Promise<IndexEntry[] | null> {
		for (let attempt = 0; attempt < 2; attempt++) {
			const index = this.entries(admitted);
			const list = await index;
			if (!this.partialIndexes.has(list)) return list;
			// A partial snapshot never admits writes. Drop it (a reader may have cached it before storage recovered)
			// and rescan once before deferring this write.
			if (this.index === index) this.index = null;
		}
		return null;
	}

	/**
	 * Fetch a coherent admitted `(list, listed)` pair using a single `storage.list()` call.
	 * When holding `withAdmission`, reuses the cached `admittedIndex` iff both the direct post-lock
	 * revision read and the exact manifest filename set in `listed` match verbatim; otherwise rescans
	 * from `listed` without listing storage a second time.
	 */
	private async writableSnapshot(admitted: boolean): Promise<{ list: IndexEntry[]; listed: Set<string> } | null> {
		for (let attempt = 0; attempt < 2; attempt++) {
			let names: string[];
			let revision: string | null = null;
			const canReuseAdmitted =
				admitted &&
				Boolean(this.storage.withAdmission) &&
				this.admittedIndex !== null &&
				this.admittedRevision !== null &&
				this.admittedManifestNames !== null;
			try {
				if (canReuseAdmitted) {
					const [listRes, revRes] = await Promise.all([this.storage.list(), this.readRevisionDirect()]);
					names = listRes;
					revision = revRes;
				} else {
					names = await this.storage.list();
				}
			} catch {
				this.clearAdmittedCache();
				continue;
			}
			const listed = new Set(names);
			if (
				canReuseAdmitted &&
				this.admittedIndex !== null &&
				this.admittedRevision !== null &&
				this.admittedManifestNames !== null &&
				revision !== null &&
				revision === this.admittedRevision &&
				sameNameSet(extractManifestNames(listed), this.admittedManifestNames)
			) {
				return { list: [...this.admittedIndex], listed };
			}
			if (admitted) this.clearAdmittedCache();
			let scanned: IndexEntry[];
			try {
				scanned = await this.scan(admitted, listed);
			} catch {
				continue;
			}
			if (!this.partialIndexes.has(scanned)) {
				return { list: scanned, listed };
			}
		}
		return null;
	}

	private async readRevisionDirect(): Promise<string | null> {
		try {
			const bytes = await this.storage.read(await this.revisionName, 0, 64);
			const revision = bytes ? dec.decode(bytes) : "";
			return HEX64_RE.test(revision) ? revision : "";
		} catch {
			return null;
		}
	}

	private readRevision(): Promise<string | null> {
		return (this.revisionCheck ??= this.readRevisionDirect().finally(() => {
			this.revisionCheck = null;
		}));
	}

	private entries(admitted = false): Promise<IndexEntry[]> {
		const scan = () => this.scan(admitted).catch(() => {
			const list: IndexEntry[] = [];
			this.partialIndexes.add(list);
			return list;
		});
		if (admitted) return scan();
		if (this.freshness) return this.freshness;
		const cached = this.index;
		const checking = (async () => {
			const revision = await this.readRevision();
			const age = Date.now() - this.indexScannedAt;
			// Publication and its revision are separate writes. A periodic rescan
			// recovers from interrupted revision writes and older writers.
			if (cached && this.index === cached && age >= 0 && age < MAX_INDEX_AGE_MS &&
				(revision === null || revision === this.indexRevision)) return cached;
			const next = scan();
			this.index = next;
			this.indexRevision = revision;
			this.indexScannedAt = Date.now();
			const list = await next;
			if (this.index === next && this.partialIndexes.has(list)) this.index = null;
			return list;
		})();
		this.freshness = checking;
		const clear = () => { if (this.freshness === checking) this.freshness = null; };
		void checking.then(clear, clear);
		return checking;
	}

	// Keep the common scan metadata-only. Unavailable reads and digests reject without proving corruption.
	private async scanEntry(name: string): Promise<IndexEntry | "malformed" | undefined> {
		const isBlockedFile = name.endsWith(V2_SUFFIX) || name.endsWith(COMPOSED_SUFFIX) || name.endsWith(V3_SUFFIX);
		const wholeManifest = isBlockedFile ? await this.storage.read(name, 0, V2_SCAN_PREFETCH_BYTES) : undefined;
		if (isBlockedFile && !wholeManifest) throw new Error("unavailable prefix");
		const head = wholeManifest ? wholeManifest.subarray(0, Math.min(12, wholeManifest.byteLength)) : await this.storage.read(name, 0, 12);
		if (!head) throw new Error("unavailable prefix");
		if (head.byteLength < 12) return "malformed";
		const magic = dec.decode(head.subarray(0, 8));
		if (magic !== MAGIC && magic !== MAGIC_V2 && magic !== MAGIC_V3) return "malformed";
		const headerBytes = new DataView(head.buffer, head.byteOffset, 12).getUint32(8, true);
		if (headerBytes > 1 << 20) return "malformed";
		const hb = wholeManifest
			? (12 + headerBytes <= wholeManifest.byteLength ? wholeManifest.subarray(12, 12 + headerBytes) : wholeManifest.subarray(12))
			: await this.storage.read(name, 12, 12 + headerBytes);
		if (!hb) throw new Error("unavailable header");
		if (hb.byteLength !== headerBytes) return "malformed";
		let header: EntryHeader;
		try { header = JSON.parse(dec.decode(hb)) as EntryHeader; }
		catch { return "malformed"; }
		if (!header || typeof header !== "object" || Array.isArray(header) || typeof header.modelKey !== "string") return "malformed";
		if (header.modelKey !== this.modelKey) return undefined;
		if (magic === MAGIC) {
			if (
				header.version !== 1 ||
				!Number.isSafeInteger(header.tokens) ||
				header.tokens < 1 ||
				!validShape(header.state) ||
				typeof header.partsSha256 !== "string" ||
				!HEX64_RE.test(header.partsSha256) ||
				!Number.isFinite(header.createdAt) ||
				(header.chat !== undefined && typeof header.chat !== "boolean") ||
				(header.optional !== undefined && typeof header.optional !== "boolean")
			) return "malformed";
		} else if (magic === MAGIC_V3) {
			const modelTag = await this.getModelTag();
			if (!validHeaderV3(header, modelTag)) return "malformed";
		} else {
			const modelTag = await this.getModelTag();
			if (!validHeaderV2(header, modelTag)) return "malformed";
		}
		const tokenStart = 12 + headerBytes;
		const tokenBytes = header.tokens * 4;
		const tokenEnd = tokenStart + tokenBytes;
		if (!Number.isSafeInteger(tokenBytes) || !Number.isSafeInteger(tokenEnd)) return "malformed";
		const tb = wholeManifest && (tokenEnd <= wholeManifest.byteLength || wholeManifest.byteLength < V2_SCAN_PREFETCH_BYTES)
			? (tokenEnd <= wholeManifest.byteLength ? wholeManifest.subarray(tokenStart, tokenEnd) : wholeManifest.subarray(tokenStart))
			: await this.storage.read(name, tokenStart, tokenEnd);
		if (!tb) throw new Error("unavailable tokens");
		if (tb.byteLength !== header.tokens * 4) return "malformed";
		const tokens = new Uint32Array(tb.slice().buffer);
		const canonical = await inklingKvEntryName(this.modelKey, tokens);
		const nameMatches = header.version === 3
			? name === v3ManifestName(canonical)
			: header.version === 2 && header.dedupChildIndex === 0
				? name === v2ManifestName(canonical, true)
				: name === canonical || (header.version === 2 && name === v2ManifestName(canonical));
		if (!nameMatches || header.state.position !== header.tokens) return "malformed";
		const manifestBytes = tokenEnd;
		const payloadBytes = totalPartBytes(header.state);
		const bytes = manifestBytes + payloadBytes;
		if (!Number.isSafeInteger(payloadBytes) || !Number.isSafeInteger(bytes)) return "malformed";
		if (header.version === 2 || header.version === 3) {
			return { name, header, tokens, bytes, manifestBytes };
		}
		return { name, header, tokens, bytes, manifestBytes: bytes };
	}

	private async scan(admitted: boolean, prelisted?: Set<string>): Promise<IndexEntry[]> {
		const rawNames = prelisted ? [...prelisted] : await this.storage.list();
		const names = rawNames.filter(isManifestFilename);
		const results = new Array<IndexEntry | undefined>(names.length);
		let partial = false;
		await runPool(names, BLOCK_IO_CONCURRENCY, async (name, idx) => {
			try {
				let entry = await this.scanEntry(name).catch(() => "unavailable" as const);
				if (entry === "malformed" || entry === "unavailable") {
					// Re-read a coherent generation before cleanup. Save and import already hold admission.
					const retry = async (mayRemove: boolean) => {
						const current = await this.scanEntry(name);
						if (current !== "malformed") return current;
						if (!mayRemove) throw new Error("cleanup requires admission");
						await this.storage.remove(name);
						prelisted?.delete(name);
						return undefined;
					};
					entry = !admitted && this.storage.withAdmission
						? await this.storage.withAdmission(this.modelKey, () => retry(true))
						: await retry(admitted);
				}
				if (entry) results[idx] = entry;
			} catch {
				partial = true;
			}
		});
		const out: IndexEntry[] = [];
		for (const entry of results) if (entry) out.push(entry);
		if (partial) this.partialIndexes.add(out);
		return out;
	}
}

/** Parse and sanity-check an entry file's fixed prefix, header and token list (not the parts checksum). */
export function parseKvEntryHeader(file: Uint8Array): { header: EntryHeaderV1; tokens: Uint32Array; tokenEnd: number; bytes: number } {
	if (file.byteLength < 12 || dec.decode(file.subarray(0, 8)) !== MAGIC) throw new Error("not a KV prefix entry");
	const headerBytes = new DataView(file.buffer, file.byteOffset, 12).getUint32(8, true);
	if (headerBytes > 1 << 20 || 12 + headerBytes > file.byteLength) throw new Error("bad KV entry header length");
	const header = JSON.parse(dec.decode(file.subarray(12, 12 + headerBytes))) as EntryHeader;
	if (
		!header ||
		typeof header !== "object" ||
		Array.isArray(header) ||
		header.version !== 1 ||
		typeof header.modelKey !== "string" ||
		!Number.isSafeInteger(header.tokens) ||
		header.tokens < 1 ||
		!validShape(header.state) ||
		!Number.isFinite(header.createdAt) ||
		(header.chat !== undefined && typeof header.chat !== "boolean") ||
		(header.optional !== undefined && typeof header.optional !== "boolean")
	) {
		throw new Error("bad KV entry header");
	}
	if (header.state.position !== header.tokens) throw new Error("KV entry position mismatch");
	if (typeof header.partsSha256 !== "string" || !/^[0-9a-f]{64}$/.test(header.partsSha256)) throw new Error("bad KV entry checksum field");
	const tokenBytes = header.tokens * 4;
	const tokenEnd = 12 + headerBytes + tokenBytes;
	if (!Number.isSafeInteger(tokenBytes) || !Number.isSafeInteger(tokenEnd)) throw new Error("bad KV entry size");
	if (tokenEnd > file.byteLength) throw new Error("short KV entry token list");
	const payloadBytes = totalPartBytes(header.state);
	const bytes = tokenEnd + payloadBytes;
	if (!Number.isSafeInteger(payloadBytes) || !Number.isSafeInteger(bytes)) throw new Error("bad KV entry size");
	const tokens = new Uint32Array(file.slice(12 + headerBytes, tokenEnd).buffer);
	return { header, tokens, tokenEnd, bytes };
}

/** One downloadable seed entry in a `kv-prefix/index.json`. */
export interface InklingKvSeedIndexEntry {
	/** Entry file name relative to the index (`<40 hex>.ikvp`). */
	name: string;
	modelKey: string;
	/**
	 * Optional build tag of the engine that produced it. A tagged entry is imported only by a caller passing the same
	 * `engineTag`; an untagged entry is matched by `modelKey` alone (the restore still checks the state layout).
	 */
	engineTag?: string;
	tokens: number;
	bytes: number;
	/** The entry's header createdAt (ms); lets clients skip the download when it would not fit. Missing = oldest. */
	createdAt?: number;
	/** SHA-256 of the whole file. */
	sha256: string;
}

export interface InklingKvSeedIndex {
	version: 1;
	entries: InklingKvSeedIndexEntry[];
}

export interface InklingKvSeedResult {
	considered: number;
	imported: number;
	skipped: number;
	failed: number;
}

/** Largest seed index body read; real indexes are a few hundred bytes per entry. */
const SEED_INDEX_MAX_BYTES = 1 << 20;
/** Minimum seed file size to split across parallel HTTP Range requests (keeps small test fixtures on single GET). */
const SEED_RANGE_MIN_BYTES = 16 << 20;
/** Parallel HTTP Range connections used for large `.ikvp` prefix seeds (matches pack loader concurrency). */
const SEED_RANGE_CONCURRENCY = 6;
const SEED_STALL_TIMEOUT_MS = 30_000;

const RANGE_FALLBACK = Symbol("seed-range-fallback");

function parseStrictContentLength(raw: string | null): number | null | "invalid" {
	if (raw === null) return null;
	const trimmed = raw.trim();
	if (!/^\d+$/.test(trimmed)) return "invalid";
	const n = Number(trimmed);
	return Number.isSafeInteger(n) ? n : "invalid";
}

function seedAbortReason(signal: AbortSignal): unknown {
	return signal.reason !== undefined ? signal.reason : new DOMException("Aborted", "AbortError");
}

function awaitWithAbortSignal<T>(promise: Promise<T>, signal: AbortSignal): Promise<T> {
	if (signal.aborted) {
		promise.catch(() => {});
		return Promise.reject(seedAbortReason(signal));
	}
	return new Promise<T>((resolve, reject) => {
		let settled = false;
		const onAbort = () => {
			if (settled) return;
			settled = true;
			promise.catch(() => {});
			reject(seedAbortReason(signal));
		};
		signal.addEventListener("abort", onAbort, { once: true });
		promise.then(
			(value) => {
				if (settled) return;
				settled = true;
				signal.removeEventListener("abort", onAbort);
				if (signal.aborted) reject(seedAbortReason(signal));
				else resolve(value);
			},
			(err) => {
				if (settled) return;
				settled = true;
				signal.removeEventListener("abort", onAbort);
				reject(signal.aborted ? seedAbortReason(signal) : err);
			},
		);
	});
}

async function readArrayBufferWithSignal(res: Response, signal: AbortSignal): Promise<ArrayBuffer> {
	signal.throwIfAborted();
	let pending: Promise<ArrayBuffer>;
	try {
		pending = Promise.resolve(res.arrayBuffer());
	} catch (err) {
		return Promise.reject(signal.aborted ? seedAbortReason(signal) : err);
	}
	return awaitWithAbortSignal(pending, signal);
}

/** Bound one request's idle time, including the wait for headers. Active downloads can take longer. */
async function fetchSeedResponse<T>(
	doFetch: typeof fetch,
	url: string,
	init: RequestInit,
	stallMs: number,
	read: (res: Response, signal: AbortSignal, touch: () => void) => Promise<T>,
): Promise<T> {
	if (init.signal?.aborted) init.signal.throwIfAborted();
	const idle = new AbortController();
	const onOuterAbort = () => idle.abort(init.signal ? seedAbortReason(init.signal) : undefined);
	init.signal?.addEventListener("abort", onOuterAbort, { once: true });
	const signal = idle.signal;
	let timer: ReturnType<typeof setTimeout> | undefined;
	const touch = () => {
		clearTimeout(timer);
		if (!Number.isFinite(stallMs) || stallMs <= 0) return;
		timer = setTimeout(() => idle.abort(new Error("Prompt seed download stalled")), stallMs);
	};
	touch();
	let res: Response | null = null;
	let adoptedRes = false;
	let readStarted = false;
	try {
		const fetchP = Promise.resolve().then(() => doFetch(url, { ...init, signal }));
		fetchP.then(
			(lateRes) => {
				if (!adoptedRes && signal.aborted && lateRes?.body && !lateRes.body.locked) {
					void lateRes.body.cancel(seedAbortReason(signal)).catch(() => {});
				}
			},
			() => {},
		);
		res = await awaitWithAbortSignal(fetchP, signal);
		adoptedRes = true;
		if (signal.aborted) {
			if (res.body && !res.body.locked) {
				void res.body.cancel(seedAbortReason(signal)).catch(() => {});
			}
			signal.throwIfAborted();
		}
		touch();
		readStarted = true;
		return await read(res, signal, touch);
	} catch (err) {
		if (!readStarted && res?.body && !res.body.locked) {
			void res.body.cancel(signal.aborted ? seedAbortReason(signal) : undefined).catch(() => {});
		}
		if (init.signal?.aborted) init.signal.throwIfAborted();
		if (signal.aborted) signal.throwIfAborted();
		throw err;
	} finally {
		clearTimeout(timer);
		init.signal?.removeEventListener("abort", onOuterAbort);
	}
}

// Seed response cleanup requests cancellation without waiting for the underlying source to finish.
/**
 * Stream a bounded response body directly into `dst` starting at `offset`, returning the exact number of bytes read
 * or `null` if the body exceeds `limit`.
 */
async function readBodyInto(
	res: Response,
	dst: Uint8Array<ArrayBuffer>,
	offset: number,
	limit: number,
	signal: AbortSignal,
	touch: () => void,
): Promise<number | null> {
	if (signal.aborted) {
		void res.body?.cancel(seedAbortReason(signal)).catch(() => {});
		signal.throwIfAborted();
	}
	const declared = parseStrictContentLength(res.headers.get("content-length"));
	if (!res.headers.get("content-encoding") && (declared === "invalid" || (declared !== null && declared !== limit))) {
		void res.body?.cancel().catch(() => {});
		return null;
	}
	if (!res.body) {
		const all = new Uint8Array(await readArrayBufferWithSignal(res, signal));
		signal.throwIfAborted();
		if (all.byteLength > limit) return null;
		dst.set(all, offset);
		return all.byteLength;
	}
	const reader = res.body.getReader();
	let complete = false;
	let cancelled = false;
	const cancelOnce = (reason?: unknown) => {
		if (cancelled) return;
		cancelled = true;
		void reader.cancel(reason).catch(() => {});
	};
	const abort = () => cancelOnce(seedAbortReason(signal));
	signal.addEventListener("abort", abort, { once: true });
	try {
		signal.throwIfAborted();
		let total = 0;
		for (;;) {
			const { done, value } = await awaitWithAbortSignal(reader.read(), signal);
			signal.throwIfAborted();
			if (done) {
				complete = true;
				return total;
			}
			if (!value || value.byteLength === 0) continue;
			touch();
			if (value.byteLength > limit - total) return null;
			dst.set(value, offset + total);
			total += value.byteLength;
		}
	} finally {
		signal.removeEventListener("abort", abort);
		if (!complete) cancelOnce(signal.aborted ? seedAbortReason(signal) : undefined);
		try {
			reader.releaseLock();
		} catch {
			// Ignore pending-read lock errors when abort/stall interrupted a stalled reader.
		}
	}
}

/**
 * Download one `.ikvp` seed file. Large entries (>= `rangeMinBytes`) use parallel HTTP `Range` requests directly into
 * a single `expectedBytes` buffer; if the server ignores `Range` (HTTP 200/416/501), fall back cleanly to one GET.
 */
async function fetchSeedFile(
	doFetch: typeof fetch,
	url: string,
	expectedBytes: number,
	signal: AbortSignal | undefined,
	rangeMinBytes: number,
	rangeConcurrency: number,
	stallMs: number,
): Promise<Uint8Array<ArrayBuffer> | null> {
	const fetchSingle = () => fetchSeedResponse(doFetch, url, { signal }, stallMs, async (res, readSignal, touch) => {
		if (!res.ok) {
			void res.body?.cancel().catch(() => {});
			readSignal.throwIfAborted();
			throw new Error(`HTTP ${res.status}`);
		}
		return readBodyBounded(res, expectedBytes, readSignal, touch);
	});

	if (!Number.isFinite(rangeMinBytes) || expectedBytes < rangeMinBytes || !Number.isFinite(rangeConcurrency) || rangeConcurrency <= 1) {
		return fetchSingle();
	}

	const parts = Math.min(Math.floor(rangeConcurrency), expectedBytes);
	const chunkSize = Math.ceil(expectedBytes / parts);
	const ranges: Array<{ start: number; end: number }> = [];
	for (let start = 0; start < expectedBytes; start += chunkSize) {
		ranges.push({ start, end: Math.min(expectedBytes - 1, start + chunkSize - 1) });
	}
	if (ranges.length <= 1) return fetchSingle();

	if (signal?.aborted) {
		signal.throwIfAborted();
	}
	const out = new Uint8Array(expectedBytes);
	const rangeAbort = new AbortController();
	const onOuterAbort = () => rangeAbort.abort(signal?.reason);
	signal?.addEventListener("abort", onOuterAbort, { once: true });
	const rangeFetch: typeof fetch = ((input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
		try {
			return Promise.resolve(doFetch(input, init)).catch((err) => {
				if (!signal?.aborted) rangeAbort.abort(err);
				throw err;
			});
		} catch (err) {
			if (!signal?.aborted) rangeAbort.abort(err);
			return Promise.reject(err);
		}
	}) as typeof fetch;
	const jobs = ranges.map(({ start, end }) => fetchSeedResponse(
		rangeFetch,
		url,
		{
			signal: rangeAbort.signal,
			headers: { Range: `bytes=${start}-${end}` },
		},
		stallMs,
		async (res, readSignal, touch) => {
			if (readSignal.aborted) {
				void res.body?.cancel(readSignal.reason).catch(() => {});
				readSignal.throwIfAborted();
			}
			if (res.status === 200 || res.status === 416 || res.status === 501) {
				rangeAbort.abort(RANGE_FALLBACK);
				void res.body?.cancel().catch(() => {});
				throw RANGE_FALLBACK;
			}
			if (res.status !== 206) {
				const err = new Error(`HTTP ${res.status}`);
				rangeAbort.abort(err);
				void res.body?.cancel().catch(() => {});
				throw err;
			}
			const cr = res.headers.get("content-range");
			if (!cr || cr.trim() !== `bytes ${start}-${end}/${expectedBytes}`) {
				rangeAbort.abort(RANGE_FALLBACK);
				void res.body?.cancel().catch(() => {});
				throw RANGE_FALLBACK;
			}
			const wantLen = end - start + 1;
			let read: number | null;
			try {
				read = await readBodyInto(res, out, start, wantLen, readSignal, touch);
			} catch (err) {
				if (!signal?.aborted) rangeAbort.abort(err);
				throw err;
			}
			if (read !== wantLen) {
				const err = new Error("seed range length mismatch");
				rangeAbort.abort(err);
				throw err;
			}
		},
	).catch((err) => {
		if (err !== RANGE_FALLBACK && !signal?.aborted) rangeAbort.abort(err);
		throw err;
	}));
	try {
		await Promise.all(jobs);
		signal?.throwIfAborted();
		return out;
	} catch (err) {
		// Abort and settle all sibling range requests before falling back or rethrowing so none keep writing into `out`.
		rangeAbort.abort(signal?.aborted ? signal.reason : err);
		await Promise.allSettled(jobs);
		signal?.throwIfAborted();
		if (rangeAbort.signal.reason === RANGE_FALLBACK) {
			return fetchSingle();
		}
		throw err === RANGE_FALLBACK ? rangeAbort.signal.reason : err;
	} finally {
		signal?.removeEventListener("abort", onOuterAbort);
	}
}

/**
 * Read a response body of at most `limit` bytes. Returns null (and cancels the stream) as soon as the body is
 * longer, so an oversized or misdeclared download costs at most `limit` + one chunk.
 */
async function readBodyBounded(
	res: Response,
	limit: number,
	signal: AbortSignal,
	touch: () => void,
): Promise<Uint8Array<ArrayBuffer> | null> {
	if (signal.aborted) {
		void res.body?.cancel(seedAbortReason(signal)).catch(() => {});
		signal.throwIfAborted();
	}
	// Fetch exposes decoded bytes, while Content-Length can describe the compressed body.
	const declared = parseStrictContentLength(res.headers.get("content-length"));
	if (!res.headers.get("content-encoding") && (declared === "invalid" || (declared !== null && declared > limit))) {
		void res.body?.cancel().catch(() => {});
		return null;
	}
	if (!res.body) {
		const all = new Uint8Array(await readArrayBufferWithSignal(res, signal));
		signal.throwIfAborted();
		return all.byteLength > limit ? null : all;
	}
	const reader = res.body.getReader();
	let complete = false;
	let cancelled = false;
	const cancelOnce = (reason?: unknown) => {
		if (cancelled) return;
		cancelled = true;
		void reader.cancel(reason).catch(() => {});
	};
	const abort = () => cancelOnce(seedAbortReason(signal));
	signal.addEventListener("abort", abort, { once: true });
	try {
		signal.throwIfAborted();
		const out = new Uint8Array(limit);
		let total = 0;
		for (;;) {
			const { done, value } = await awaitWithAbortSignal(reader.read(), signal);
			signal.throwIfAborted();
			if (done) {
				complete = true;
				return out.subarray(0, total);
			}
			if (!value || value.byteLength === 0) continue;
			touch();
			if (value.byteLength > limit - total) return null;
			out.set(value, total);
			total += value.byteLength;
		}
	} finally {
		signal.removeEventListener("abort", abort);
		if (!complete) cancelOnce(signal.aborted ? seedAbortReason(signal) : undefined);
		try {
			reader.releaseLock();
		} catch {
			// Ignore pending-read lock errors when abort/stall interrupted a stalled reader.
		}
	}
}

/**
 * Download pre-computed prefix entries listed in `indexUrl` that match `store.modelKey` (and, for entries that carry
 * an engineTag, equal `opts.engineTag`), verify each file's SHA-256, and import them. A missing, oversized or invalid
 * index, a failed or oversized download, a file listed under a name that is not its canonical one, or a corrupt file
 * is skipped, never thrown; only an abort rejects, and an abort before the storage write prevents it. Entries already stored, or
 * that would only fit by evicting newer entries, are not downloaded. The index is revalidated (mirrors serve it as
 * immutable); entries are content-addressed, so they may come from cache.
 */
export async function seedKvPrefixStore(
	store: InklingKvPrefixStore,
	indexUrl: string,
	opts: {
		fetch?: typeof fetch;
		signal?: AbortSignal;
		engineTag?: string;
		maxEntries?: number;
		rangeConcurrency?: number;
		rangeMinBytes?: number;
		/** Abort an HTTP request with no progress for this long. Default 30,000 ms. */
		stallTimeoutMs?: number;
	} = {},
): Promise<InklingKvSeedResult> {
	opts.signal?.throwIfAborted();
	const doFetch = opts.fetch ?? fetch;
	const rangeConcurrency = opts.rangeConcurrency ?? SEED_RANGE_CONCURRENCY;
	const rangeMinBytes = opts.rangeMinBytes ?? SEED_RANGE_MIN_BYTES;
	const stallMs = opts.stallTimeoutMs ?? SEED_STALL_TIMEOUT_MS;
	const result: InklingKvSeedResult = { considered: 0, imported: 0, skipped: 0, failed: 0 };
	let index: InklingKvSeedIndex;
	try {
		const body = await fetchSeedResponse(doFetch, indexUrl, { signal: opts.signal, cache: "no-cache" }, stallMs, async (res, signal, touch) => {
			if (res.ok) return readBodyBounded(res, SEED_INDEX_MAX_BYTES, signal, touch);
			void res.body?.cancel().catch(() => {});
			signal.throwIfAborted();
			return null;
		});
		if (!body) return result;
		index = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(body)) as InklingKvSeedIndex;
	} catch (err) {
		if (opts.signal?.aborted) opts.signal.throwIfAborted();
		return result;
	}
	if (!index || index.version !== 1 || !Array.isArray(index.entries)) return result;
	const rawMaxEntries = opts.maxEntries ?? store.maxEntries;
	const maxEntries = Number.isFinite(rawMaxEntries) ? Math.max(0, Math.floor(rawMaxEntries)) : 0;
	const wanted = index.entries
		.filter((e) =>
			e && typeof e.name === "string" && /^[0-9a-f]{40}\.ikvp$/.test(e.name) && e.modelKey === store.modelKey &&
			(e.engineTag === undefined || e.engineTag === opts.engineTag) &&
			Number.isSafeInteger(e.tokens) && e.tokens >= 1 &&
			Number.isSafeInteger(e.bytes) && e.bytes > 0 && e.bytes <= store.maxBytes &&
			typeof e.sha256 === "string" && HEX64_RE.test(e.sha256))
		.sort((a, b) => b.tokens - a.tokens)
		.slice(0, maxEntries);
	if (wanted.length) store.invalidateIndex();
	// A request whose prompt starts with one of these entries waits for its turn below rather than reading the prompt
	// fresh, even while an earlier entry downloads. Each is released when its turn ends, or all at once on abort.
	const turns = new Map<string, () => void>();
	const remainingTurns = new Map<string, number>();
	for (const e of wanted) {
		if (opts.signal?.aborted) break;
		remainingTurns.set(e.name, (remainingTurns.get(e.name) ?? 0) + 1);
		if (turns.has(e.name) || (await store.hasEntryName(e.name).catch(() => false))) continue;
		if (opts.signal?.aborted) break;
		store.trackImport?.(e.name, e.tokens, new Promise<void>((resolve) => turns.set(e.name, resolve)));
	}
	const releaseAll = () => { for (const release of turns.values()) release(); };
	opts.signal?.addEventListener("abort", releaseAll, { once: true });
	if (opts.signal?.aborted) releaseAll();
	try {
		for (const e of wanted) {
			opts.signal?.throwIfAborted();
			result.considered++;
			try {
				const createdAt = Number.isFinite(e.createdAt) ? (e.createdAt as number) : 0;
				if ((await store.hasEntryName(e.name)) || !(await store.hasRoomForImport(e.bytes, createdAt))) {
					result.skipped++;
					continue;
				}
				const job = (async () => {
					const file = await fetchSeedFile(
						doFetch,
						new URL(e.name, indexUrl).toString(),
						e.bytes,
						opts.signal,
						rangeMinBytes,
						rangeConcurrency,
						stallMs,
					);
					if (!file || file.byteLength !== e.bytes || (await sha256BufferHex(file)) !== e.sha256) throw new Error("seed file checksum mismatch");
					opts.signal?.throwIfAborted();
					return store.importEntry(file, e.name, opts.signal);
				})();
				if (await job) result.imported++;
				else result.skipped++;
			} catch (err) {
				if (opts.signal?.aborted) opts.signal.throwIfAborted();
				result.failed++;
			} finally {
				const left = (remainingTurns.get(e.name) ?? 1) - 1;
				remainingTurns.set(e.name, left);
				if (left <= 0) turns.get(e.name)?.();
			}
		}
	} finally {
		releaseAll();
		opts.signal?.removeEventListener("abort", releaseAll);
	}
	opts.signal?.throwIfAborted();
	return result;
}

/** In-memory storage (tests and environments without OPFS). */
export function createMemoryKvStorage(): InklingKvStorage & { files: Map<string, Uint8Array> } {
	const files = new Map<string, Uint8Array>();
	return {
		files,
		async list() {
			return [...files.keys()];
		},
		async read(name, start, end) {
			const f = files.get(name);
			if (!f) return undefined;
			return start === undefined ? f.slice() : f.slice(start, end);
		},
		async write(name, chunks) {
			const total = chunks.reduce((s, c) => s + c.byteLength, 0);
			const out = new Uint8Array(total);
			let off = 0;
			for (const c of chunks) {
				out.set(c, off);
				off += c.byteLength;
			}
			files.set(name, out);
		},
		async remove(name) {
			files.delete(name);
		},
	};
}

function isOpfsNotFoundError(error: unknown): boolean {
	return error !== null && typeof error === "object" && (error as { name?: unknown }).name === "NotFoundError";
}

function isOpfsLockError(error: unknown): boolean {
	return error !== null && typeof error === "object" && (error as { name?: unknown }).name === "NoModificationAllowedError";
}

const OPFS_SAH_BATCH_BYTES = 4 << 20;
const OPFS_SAH_MAX_WORKERS = 4;
const OPFS_WRITE_WORKER = `let dirHandle = null;
let largeSah = null;
let largeName = "";
let largeExisted = true;
function errFields(err) {
	return {
		errName: err && typeof err.name === "string" ? err.name : "",
		message: err && typeof err.message === "string" ? err.message : String(err),
	};
}
function closeLargeQuiet() {
	if (largeSah) {
		try { largeSah.close(); } catch {}
		largeSah = null;
	}
}
async function openFileTrackExisted(name) {
	let existed = true;
	let handle;
	try {
		handle = await dirHandle.getFileHandle(name);
	} catch (err) {
		if (!err || err.name !== "NotFoundError") throw err;
		existed = false;
		handle = await dirHandle.getFileHandle(name, { create: true });
	}
	return { handle, existed };
}
async function createSah(handle) {
	if (typeof handle.createSyncAccessHandle !== "function") {
		const err = new Error("SyncAccessHandle is not supported");
		err.name = "NotSupportedError";
		throw err;
	}
	return await handle.createSyncAccessHandle();
}
onmessage = async ({ data }) => {
	const id = data.id;
	try {
		if (data.op === "init") {
			dirHandle = data.dir;
			const supported =
				typeof FileSystemFileHandle !== "undefined" &&
				typeof FileSystemFileHandle.prototype?.createSyncAccessHandle === "function";
			postMessage({ id, ok: true, supported });
			return;
		}
		if (data.op === "writeBatch") {
			const { names, buf, offsets, lengths } = data;
			const created = [];
			for (let i = 0; i < names.length; i++) {
				const name = names[i];
				const len = lengths[i];
				let sah = null;
				let existed = true;
				let trackedNew = false;
				try {
					const opened = await openFileTrackExisted(name);
					existed = opened.existed;
					if (!existed) {
						created.push(name);
						trackedNew = true;
						postMessage({ id, creating: name });
					}
					sah = await createSah(opened.handle);
					sah.truncate(0);
					let written = 0;
					const view = new Uint8Array(buf, offsets[i], len);
					while (written < len) {
						const n = sah.write(view.subarray(written), { at: written });
						if (n <= 0) throw new Error("Short SyncAccessHandle write");
						written += n;
					}
					const closing = sah;
					sah = null;
					closing.close();
				} catch (err) {
					if (sah) { try { sah.close(); } catch {} }
					const f = errFields(err);
					if (!existed && f.errName !== "NoModificationAllowedError") {
						await dirHandle.removeEntry(name).catch(() => {});
					}
					if (trackedNew && created[created.length - 1] === name) created.pop();
					postMessage({ id, ok: false, failedIndex: i, failedExisted: existed, errName: f.errName, message: f.message, created, buf }, [buf]);
					return;
				}
			}
			postMessage({ id, ok: true, created, buf }, [buf]);
			return;
		}
		if (data.op === "openLarge") {
			closeLargeQuiet();
			largeName = data.name;
			largeExisted = true;
			try {
				const opened = await openFileTrackExisted(largeName);
				largeExisted = opened.existed;
				if (!largeExisted) postMessage({ id, creating: largeName });
				largeSah = await createSah(opened.handle);
				largeSah.truncate(0);
				postMessage({ id, ok: true, existed: largeExisted });
			} catch (err) {
				closeLargeQuiet();
				const f = errFields(err);
				const rm = largeName;
				const existed = largeExisted;
				largeName = "";
				largeExisted = true;
				if (rm && !existed && f.errName !== "NoModificationAllowedError") {
					await dirHandle.removeEntry(rm).catch(() => {});
				}
				postMessage({ id, ok: false, existed, errName: f.errName, message: f.message });
			}
			return;
		}
		if (data.op === "writeLargeChunk") {
			const { buf, length, at } = data;
			try {
				if (!largeSah) throw new Error("SyncAccessHandle not open");
				const view = new Uint8Array(buf, 0, length);
				let written = 0;
				while (written < length) {
					const n = largeSah.write(view.subarray(written), { at: at + written });
					if (n <= 0) throw new Error("Short SyncAccessHandle write");
					written += n;
				}
				postMessage({ id, ok: true, buf }, [buf]);
			} catch (err) {
				closeLargeQuiet();
				const f = errFields(err);
				const rm = largeName;
				const existed = largeExisted;
				largeName = "";
				largeExisted = true;
				if (rm && !existed && f.errName !== "NoModificationAllowedError") {
					await dirHandle.removeEntry(rm).catch(() => {});
				}
				postMessage({ id, ok: false, errName: f.errName, message: f.message, buf }, [buf]);
			}
			return;
		}
		if (data.op === "closeLarge") {
			const sah = largeSah;
			const rm = largeName;
			const existed = largeExisted;
			largeSah = null;
			largeName = "";
			largeExisted = true;
			try {
				if (sah) sah.close();
				postMessage({ id, ok: true });
			} catch (err) {
				const f = errFields(err);
				if (rm && !existed && f.errName !== "NoModificationAllowedError") {
					await dirHandle.removeEntry(rm).catch(() => {});
				}
				postMessage({ id, ok: false, errName: f.errName, message: f.message });
			}
			return;
		}
		if (data.op === "abortLarge") {
			closeLargeQuiet();
			const rm = largeName;
			const existed = largeExisted;
			largeName = "";
			largeExisted = true;
			if (rm && !existed) await dirHandle.removeEntry(rm).catch(() => {});
			postMessage({ id, ok: true });
			return;
		}
	} catch (err) {
		const f = errFields(err);
		postMessage({ id, ok: false, errName: f.errName, message: f.message });
	}
};`;

function isSahCapabilityErrorName(name: string): boolean {
	return name === "NotSupportedError" || name === "SecurityError";
}

function reconstructWorkerError(errName: string, message: string): Error {
	if (
		errName === "QuotaExceededError" ||
		errName === "NoModificationAllowedError" ||
		errName === "NotSupportedError" ||
		errName === "SecurityError" ||
		errName === "AbortError" ||
		errName === "NotFoundError"
	) {
		return new DOMException(message, errName);
	}
	if (errName === "TypeError") return new TypeError(message);
	const err = new Error(message);
	if (errName) err.name = errName;
	return err;
}

/** OPFS-backed storage in one directory (browser main thread or worker). */
export function createOpfsKvStorage(getDir: () => Promise<FileSystemDirectoryHandle>): InklingKvStorage {
	let dirP: Promise<FileSystemDirectoryHandle> | null = null;
	let sahSupported: boolean | null = null;
	const dir = () => (dirP ??= getDir().catch((error) => {
		dirP = null;
		throw error;
	}));
	const writeOneTracked = async (
		name: string,
		chunks: readonly Uint8Array[],
		createdNames?: Set<string>,
		assumeNew = false,
	): Promise<void> => {
		const d = await dir();
		let existed = !assumeNew;
		let handle: FileSystemFileHandle;
		try {
			handle = await d.getFileHandle(name);
		} catch (err) {
			if (!isOpfsNotFoundError(err)) throw err;
			existed = false;
			handle = await d.getFileHandle(name, { create: true });
		}
		let w: FileSystemWritableFileStream | null = null;
		try {
			w = await handle.createWritable();
			let smallTotal = 0;
			let nonEmpty = 0;
			let only: Uint8Array | undefined;
			for (const c of chunks) {
				if (c.byteLength === 0) continue;
				if (c.byteLength < OPFS_WRITE_COALESCE_BYTES) smallTotal += c.byteLength;
				nonEmpty++;
				only = c;
			}
			if (nonEmpty === 1 && only) {
				const buf = only.buffer instanceof ArrayBuffer ? only as Uint8Array<ArrayBuffer> : only.slice();
				await w.write(buf);
			} else if (nonEmpty > 1) {
				let scratch: Uint8Array<ArrayBuffer> | null = null;
				let filled = 0;
				const flush = async () => {
					if (filled === 0 || !scratch) return;
					await w!.write(scratch.subarray(0, filled));
					filled = 0;
				};
				for (const c of chunks) {
					if (c.byteLength === 0) continue;
					if (c.byteLength >= OPFS_WRITE_COALESCE_BYTES) {
						await flush();
						const buf = c.buffer instanceof ArrayBuffer ? c as Uint8Array<ArrayBuffer> : c.slice();
						await w.write(buf);
						continue;
					}
					if (!scratch) scratch = new Uint8Array(Math.min(smallTotal, OPFS_WRITE_COALESCE_BYTES));
					if (filled + c.byteLength > scratch.byteLength) await flush();
					scratch.set(c, filled);
					filled += c.byteLength;
				}
				await flush();
			}
			await w.close();
			if (!existed) createdNames?.add(name);
		} catch (err) {
			if (w) await w.abort().catch(() => {});
			if (!existed && !isOpfsLockError(err)) await d.removeEntry(name).catch(() => {});
			throw err;
		}
	};
	const writeOne = (name: string, chunks: readonly Uint8Array[]): Promise<void> => writeOneTracked(name, chunks);
	const writeFallback = async (
		items: readonly { name: string; chunks: readonly Uint8Array[] }[],
		createdNames?: Set<string>,
	): Promise<void> => {
		const small: { name: string; chunks: readonly Uint8Array[] }[] = [];
		const large: { name: string; chunks: readonly Uint8Array[] }[] = [];
		for (const item of items) {
			const len = item.chunks.reduce((s, c) => s + c.byteLength, 0);
			if (len > LARGE_BLOCK_WRITE_BYTES) large.push(item);
			else small.push(item);
		}
		await runPool(small, BLOCK_IO_CONCURRENCY, (item) => writeOneTracked(item.name, item.chunks, createdNames));
		for (const item of large) await writeOneTracked(item.name, item.chunks, createdNames);
	};
	return {
		...(typeof navigator !== "undefined" && navigator.locks ? {
			async withAdmission<T>(key: string, run: () => Promise<T>, signal?: AbortSignal): Promise<T> {
				return await navigator.locks.request(`inkling-kv-budget:${key}`, signal ? { signal } : {}, run);
			},
		} : {}),
		async list() {
			const names: string[] = [];
			for await (const [name, handle] of (await dir()) as unknown as AsyncIterable<[string, FileSystemHandle]>) {
				if (handle.kind === "file") names.push(name);
			}
			return names;
		},
		async read(name, start, end) {
			try {
				const file = await (await (await dir()).getFileHandle(name)).getFile();
				const blob = start === undefined ? file : file.slice(start, end);
				return new Uint8Array(await blob.arrayBuffer());
			} catch {
				return undefined;
			}
		},
		write: writeOne,
		async writeBlocks(items) {
			if (items.length === 0) return;
			const createdNames = new Set<string>();
			const cleanupCreated = async (): Promise<void> => {
				if (createdNames.size === 0) return;
				const d = await dir().catch(() => null);
				if (!d) return;
				await Promise.allSettled([...createdNames].map((name) => d.removeEntry(name).catch(() => {})));
				createdNames.clear();
			};
			if (
				sahSupported === false ||
				typeof Worker !== "function" ||
				typeof Blob !== "function" ||
				typeof URL === "undefined" ||
				typeof URL.createObjectURL !== "function"
			) {
				try {
					await writeFallback(items, createdNames);
				} catch (err) {
					await cleanupCreated();
					throw err;
				}
				return;
			}
			const d = await dir();
			const sized = items.map((item) => ({
				item,
				len: item.chunks.reduce((s, c) => s + c.byteLength, 0),
			}));
			const largeEntries = sized.filter((e) => e.len > OPFS_SAH_BATCH_BYTES);
			const smallEntries = sized.filter((e) => e.len <= OPFS_SAH_BATCH_BYTES);
			const hw =
				typeof navigator !== "undefined" &&
				typeof navigator.hardwareConcurrency === "number" &&
				Number.isFinite(navigator.hardwareConcurrency)
					? Math.floor(navigator.hardwareConcurrency)
					: OPFS_SAH_MAX_WORKERS;
			const maxW = Math.max(1, Math.min(OPFS_SAH_MAX_WORKERS, hw));
			const targetWorkers =
				items.length <= 2
					? Math.min(maxW, items.length)
					: items.length <= 24
						? Math.min(maxW, 2)
						: items.length <= 64
							? Math.min(maxW, 3)
							: maxW;

			type BulkTask =
				| { kind: "large"; item: { name: string; chunks: readonly Uint8Array[] }; len: number }
				| { kind: "batch"; entries: { item: { name: string; chunks: readonly Uint8Array[] }; len: number }[]; totalBytes: number };

			const tasks: BulkTask[] = [];
			// Schedule large tails first so one worker streams the tail while sibling workers write small block batches.
			for (const e of largeEntries) tasks.push({ kind: "large", item: e.item, len: e.len });
			const maxBatchFiles = Math.min(24, Math.max(4, Math.ceil(smallEntries.length / Math.max(1, targetWorkers * 4))));
			let si = 0;
			while (si < smallEntries.length) {
				const batch: typeof smallEntries = [];
				let totalBytes = 0;
				while (si < smallEntries.length && batch.length < maxBatchFiles) {
					const next = smallEntries[si]!;
					if (batch.length > 0 && totalBytes + next.len > OPFS_SAH_BATCH_BYTES) break;
					batch.push(next);
					totalBytes += next.len;
					si++;
				}
				tasks.push({ kind: "batch", entries: batch, totalBytes });
			}
			const workerCount = Math.min(targetWorkers, tasks.length);

			let url = "";
			const workers: Worker[] = [];
			const completed = new Set<string>();
			let fallbackToWritable = false;

			interface WorkerReply {
				id: number;
				ok?: boolean;
				creating?: string;
				supported?: boolean;
				existed?: boolean;
				created?: string[];
				failedIndex?: number;
				failedExisted?: boolean;
				errName?: string;
				message?: string;
				buf?: ArrayBuffer;
			}
			const makeRpc = (w: Worker, onCreating: (name: string) => void) => {
				let nextId = 1;
				let fatalError: Error | null = null;
				let inFlight: {
					id: number;
					resolve: (reply: WorkerReply) => void;
					reject: (err: unknown) => void;
				} | null = null;
				const failWorker = (err: Error) => {
					if (!fatalError) fatalError = err;
					const pending = inFlight;
					inFlight = null;
					pending?.reject(fatalError);
				};
				const onMessage = (ev: MessageEvent<WorkerReply>) => {
					const pending = inFlight;
					const raw = ev.data as unknown;
					if (!pending || raw === null || typeof raw !== "object" || Array.isArray(raw)) return;
					const msg = raw as WorkerReply;
					if (msg.id !== pending.id) return;
					if (msg.creating !== undefined) {
						if (typeof msg.creating === "string" && msg.creating.length > 0) {
							onCreating(msg.creating);
						}
						return;
					}
					if (typeof msg.ok !== "boolean") {
						failWorker(new Error("Malformed OPFS write worker reply"));
						return;
					}
					inFlight = null;
					pending.resolve(msg);
				};
				const onError = (ev: ErrorEvent) => {
					ev?.preventDefault?.();
					failWorker(new Error(ev?.message || "OPFS write worker error"));
				};
				const onMsgErr = () => {
					failWorker(new Error("OPFS write worker message deserialization error"));
				};
				w.addEventListener("message", onMessage);
				w.addEventListener("error", onError);
				w.addEventListener("messageerror", onMsgErr);
				const dispose = () => {
					try { w.removeEventListener("message", onMessage); } catch {}
					try { w.removeEventListener("error", onError); } catch {}
					try { w.removeEventListener("messageerror", onMsgErr); } catch {}
					failWorker(new Error("OPFS write worker terminated"));
				};
				const rpc = (msg: Record<string, unknown>, transfer?: Transferable[]): Promise<WorkerReply> => {
					if (fatalError) return Promise.reject(fatalError);
					return new Promise<WorkerReply>((resolve, reject) => {
						const id = nextId++;
						inFlight = { id, resolve, reject };
						try {
							w.postMessage({ ...msg, id }, transfer ?? []);
						} catch (err) {
							if (inFlight?.id === id) inFlight = null;
							reject(err);
						}
					});
				};
				return { rpc, dispose };
			};

			type RpcHandle = ReturnType<typeof makeRpc>;
			const handles: RpcHandle[] = [];
			let terminalError: unknown = null;
			try {
				let spawnFailed = false;
				try {
					url = URL.createObjectURL(new Blob([OPFS_WRITE_WORKER], { type: "text/javascript" }));
					for (let i = 0; i < workerCount; i++) {
						const w = new Worker(url);
						workers.push(w);
						handles.push(makeRpc(w, (name) => createdNames.add(name)));
					}
				} catch (err) {
					spawnFailed = true;
					const name = err instanceof Error ? err.name : "";
					if (sahSupported === null || isSahCapabilityErrorName(name)) sahSupported = false;
					fallbackToWritable = true;
				}
				if (!spawnFailed) {
				const rpcs = handles.map((h) => h.rpc);
				const inits = await Promise.allSettled(rpcs.map((rpc) => rpc({ op: "init", dir: d })));
				const unsupported = inits.some((res) => res.status === "fulfilled" &&
					((res.value.ok && res.value.supported === false) ||
					 (!res.value.ok && isSahCapabilityErrorName(res.value.errName ?? ""))));
				const allRejected = inits.every((res) => res.status === "rejected");
				const ready = inits.every((res) => res.status === "fulfilled" && res.value.ok && res.value.supported);
				if (!ready) {
					if (unsupported || (sahSupported === null && allRejected)) sahSupported = false;
					fallbackToWritable = true;
				} else {
					sahSupported = true;
					let cursor = 0;
					let hardError: unknown = null;
					const hasHardError = () => hardError !== null || fallbackToWritable;

					const runWorker = async (rpc: RpcHandle["rpc"]): Promise<void> => {
						let buf: ArrayBuffer | null = null;
						const ensureBuf = (minBytes: number): ArrayBuffer => {
							const want = Math.max(1, minBytes);
							if (!buf || buf.byteLength < want) buf = new ArrayBuffer(want);
							return buf;
						};
						const runBatchEntries = async (
							entries: { item: { name: string; chunks: readonly Uint8Array[] }; len: number }[],
						): Promise<void> => {
							let startIdx = 0;
							while (startIdx < entries.length && !hasHardError()) {
								const slice = entries.slice(startIdx);
								const totalBytes = slice.reduce((s, e) => s + e.len, 0);
								const ab = ensureBuf(totalBytes);
								const u8 = new Uint8Array(ab);
								const names = new Array<string>(slice.length);
								const offsets = new Uint32Array(slice.length);
								const lengths = new Uint32Array(slice.length);
								let pos = 0;
								for (let i = 0; i < slice.length; i++) {
									const entry = slice[i]!;
									names[i] = entry.item.name;
									offsets[i] = pos;
									lengths[i] = entry.len;
									for (const c of entry.item.chunks) {
										if (c.byteLength === 0) continue;
										u8.set(c, pos);
										pos += c.byteLength;
									}
								}
								buf = null;
								const reply = await rpc({ op: "writeBatch", names, buf: ab, offsets, lengths }, [ab]);
								if (reply.buf instanceof ArrayBuffer) buf = reply.buf;
								if (Array.isArray(reply.created)) {
									for (const name of reply.created) {
										if (typeof name === "string" && name.length > 0) createdNames.add(name);
									}
								}
								if (reply.ok) {
									for (const entry of slice) completed.add(entry.item.name);
									return;
								}
								const rawFailedAt = reply.failedIndex;
								const hasValidFailedIndex =
									typeof rawFailedAt === "number" &&
									Number.isInteger(rawFailedAt) &&
									rawFailedAt >= 0 &&
									rawFailedAt < slice.length;
								const failedAt = hasValidFailedIndex ? rawFailedAt : 0;
								for (let i = 0; i < failedAt; i++) completed.add(slice[i]!.item.name);
								const errName = typeof reply.errName === "string" ? reply.errName : "";
								const message = typeof reply.message === "string" && reply.message ? reply.message : "OPFS SyncAccessHandle write failed";
								if (hasValidFailedIndex && reply.failedExisted === false) {
									createdNames.delete(slice[failedAt]!.item.name);
								}
								if (isSahCapabilityErrorName(errName)) {
									sahSupported = false;
									fallbackToWritable = true;
									return;
								}
								if (!hasValidFailedIndex) {
									throw new Error(`Malformed OPFS write worker failedIndex: ${String(rawFailedAt)}`);
								}
								if (errName === "NoModificationAllowedError") {
									const failedEntry = slice[failedAt]!;
									const assumeNew = reply.failedExisted === false;
									await writeOneTracked(failedEntry.item.name, failedEntry.item.chunks, createdNames, assumeNew);
									completed.add(failedEntry.item.name);
									startIdx += failedAt + 1;
									continue;
								}
								throw reconstructWorkerError(errName, message);
							}
						};

						const runLargeEntry = async (item: { name: string; chunks: readonly Uint8Array[] }): Promise<void> => {
							const openReply = await rpc({ op: "openLarge", name: item.name });
							if (!openReply.ok) {
								const errName = typeof openReply.errName === "string" ? openReply.errName : "";
								const message = typeof openReply.message === "string" && openReply.message ? openReply.message : "OPFS SyncAccessHandle open failed";
								if (openReply.existed === false) createdNames.delete(item.name);
								if (isSahCapabilityErrorName(errName)) {
									sahSupported = false;
									fallbackToWritable = true;
									return;
								}
								if (errName === "NoModificationAllowedError") {
									const assumeNew = openReply.existed === false;
									await writeOneTracked(item.name, item.chunks, createdNames, assumeNew);
									completed.add(item.name);
									return;
								}
								throw reconstructWorkerError(errName, message);
							}
							if (openReply.existed === false) createdNames.add(item.name);
							let writtenAt = 0;
							let filled = 0;
							const flushLarge = async (): Promise<boolean> => {
								if (filled === 0) return true;
								const ab = buf!;
								buf = null;
								const reply = await rpc({ op: "writeLargeChunk", buf: ab, length: filled, at: writtenAt }, [ab]);
								if (reply.buf instanceof ArrayBuffer) buf = reply.buf;
								if (!reply.ok) {
									const errName = typeof reply.errName === "string" ? reply.errName : "";
									const message = typeof reply.message === "string" && reply.message ? reply.message : "OPFS SyncAccessHandle write failed";
									if (isSahCapabilityErrorName(errName)) {
										sahSupported = false;
										fallbackToWritable = true;
										return false;
									}
									throw reconstructWorkerError(errName, message);
								}
								writtenAt += filled;
								filled = 0;
								return true;
							};
							for (const c of item.chunks) {
								let cOff = 0;
								while (cOff < c.byteLength) {
									if (hasHardError()) {
										await rpc({ op: "abortLarge" }).catch(() => {});
										return;
									}
									const ab = ensureBuf(OPFS_SAH_BATCH_BYTES);
									const u8 = new Uint8Array(ab);
									const take = Math.min(c.byteLength - cOff, ab.byteLength - filled);
									u8.set(c.subarray(cOff, cOff + take), filled);
									filled += take;
									cOff += take;
									if (filled >= OPFS_SAH_BATCH_BYTES) {
										if (!(await flushLarge())) return;
									}
								}
							}
							if (hasHardError()) {
								await rpc({ op: "abortLarge" }).catch(() => {});
								return;
							}
							if (!(await flushLarge())) return;
							if (hasHardError()) {
								await rpc({ op: "abortLarge" }).catch(() => {});
								return;
							}
							const closeReply = await rpc({ op: "closeLarge" });
							if (!closeReply.ok) {
								const errName = typeof closeReply.errName === "string" ? closeReply.errName : "";
								const message = typeof closeReply.message === "string" && closeReply.message ? closeReply.message : "OPFS SyncAccessHandle close failed";
								if (isSahCapabilityErrorName(errName)) {
									sahSupported = false;
									fallbackToWritable = true;
									return;
								}
								throw reconstructWorkerError(errName, message);
							}
							completed.add(item.name);
						};

						while (!hasHardError()) {
							const idx = cursor++;
							if (idx >= tasks.length) return;
							const task = tasks[idx]!;
							try {
								if (task.kind === "large") await runLargeEntry(task.item);
								else await runBatchEntries(task.entries);
							} catch (err) {
								if (hardError === null) hardError = err;
								return;
							}
						}
					};

					const settled = await Promise.allSettled(rpcs.map((rpc) => runWorker(rpc)));
					if (hardError !== null) throw hardError;
					for (const res of settled) {
						if (res.status === "rejected") {
							const err = res.reason;
							const name = err instanceof Error ? err.name : "";
							if (isSahCapabilityErrorName(name)) {
								sahSupported = false;
								fallbackToWritable = true;
								break;
							}
							throw err;
						}
					}
				}
				}
			} catch (err) {
				const name = err instanceof Error ? err.name : "";
				if (isSahCapabilityErrorName(name)) {
					sahSupported = false;
					fallbackToWritable = true;
				} else {
					terminalError = err;
				}
			} finally {
				for (const h of handles) {
					try { h.dispose(); } catch {}
				}
				for (const w of workers) {
					try { w.terminate(); } catch {}
				}
				if (url) {
					try { URL.revokeObjectURL(url); } catch {}
				}
			}

			if (terminalError !== null) {
				await cleanupCreated();
				throw terminalError;
			}
			if (fallbackToWritable) {
				const remaining = items.filter((item) => !completed.has(item.name));
				if (remaining.length > 0) {
					try {
						await writeFallback(remaining, createdNames);
					} catch (err) {
						await cleanupCreated();
						throw err;
					}
				}
			}
		},
		async remove(name) {
			try {
				await (await dir()).removeEntry(name);
			} catch (error) {
				if (!isOpfsNotFoundError(error)) throw error;
			}
		},
	};
}

/** An engine (or target + drafter pair) whose checkpoints can be exported and imported. */
export interface InklingPersistable extends InklingCheckpointable {
	reset(): void;
	/** Engines can reject a known oversized export before reading GPU buffers. */
	exportState(snapshot: InklingStateSnapshot, maxStateBytes?: number): Promise<InklingExportedState>;
	importState(state: InklingExportedState, prefixTokens?: readonly number[], preserveSnapshotsThrough?: number): void | Promise<void>;
	/** Bytes `exportState` returns for a snapshot at `position`, if known without reading it back. */
	exportBytes?(position: number): number;
	/** Exact target-plus-child export size for a captured snapshot, if available without reading it back. */
	exportSnapshotBytes?(snapshot: InklingStateSnapshot): number | undefined;
	/** Optional prefix-intactness mark for fail-closed incremental delta KV export. */
	getPrefixMark?(): InklingStatePrefixMark | undefined;
	isPrefixIntact?(mark: InklingStatePrefixMark, position: number): boolean;
	/** Optional delta export reading back only global-KV ranges `[startPosition .. snapshot.position)` + snapshot. */
	exportStateDelta?(
		snapshot: InklingStateSnapshot,
		startPosition: number,
		maxStateBytes?: number,
	): Promise<InklingDeltaExportedState>;
	/** Optional bounded-RAM streaming import for flat engines (e.g. InklingRealEngine, InklingSpecEngine). */
	importStateStream?(
		header: InklingStateImportHeader,
		stream: (writer: InklingStateStreamWriter) => Promise<void>,
		prefixTokens?: readonly number[],
		preserveSnapshotsThrough?: number,
	): Promise<void>;
	/** Optional bounded-RAM streaming import for composed engines (e.g. InklingSpecLoop: target + drafter). */
	importComposedStateStream?(
		header: InklingStateImportHeader,
		run: (ctx: InklingComposedStreamContext) => Promise<void>,
		prefixTokens?: readonly number[],
		preserveSnapshotsThrough?: number,
	): Promise<void>;
}

interface PersistedV3Anchor {
	mark: InklingStatePrefixMark;
	tokens: Uint32Array;
	commit: InklingKvV3Commit;
}

interface InFlightV3Anchor {
	mark: InklingStatePrefixMark;
	tokens: Uint32Array;
	blockTokens: number;
	baseBlocks: number;
	/** Settles to the committed v3 receipt once this entry's initial queued store write finishes (or null). */
	initialDone: Promise<InklingKvV3Commit | null>;
}

interface CommittedDeltaExport {
	anchor: PersistedV3Anchor;
	delta: InklingDeltaExportedState;
	reusedBlocks: readonly BlockRef[];
	startParentHash: string;
	releaseBlocks?: () => void;
}

interface DeferredDeltaExport {
	parent: InFlightV3Anchor;
	reusableBlocks: number;
	delta: InklingDeltaExportedState;
	releaseBlocks?: Promise<() => void>;
}

type BaselineExport =
	| { kind: "full"; state: InklingExportedState }
	| { kind: "committedDelta"; committedDelta: CommittedDeltaExport; snapshot: InklingStateSnapshot; maxStateBytes: number }
	| { kind: "deferredDelta"; deferredDelta: DeferredDeltaExport; snapshot: InklingStateSnapshot; maxStateBytes: number };

/** Least gain over the last kept entry worth saving a first prompt's end for (as the handler's branch points). */
const PROMPT_END_SAVE_GAP = 256;

/**
 * Persistence policy over a backend's KV checkpoints: after a turn, store the shared-prefix checkpoints of the
 * current session (branch points inside its first prompt, the last periodic checkpoint at least 256 tokens
 * before that prompt's end — or a nearer one still stored after this turn's saves, otherwise that same periodic,
 * copied before this call returns —
 * and with saveChats the prompt's end itself when it is 256+ tokens past them and fits in free room),
 * and optionally the latest prompt of a chat that has grown well past it; on a cold start, load the longest stored
 * prefix of the new prompt.
 */
export interface InklingKvPersistOptions {
	/**
	 * Run a background `needs_full_export` fallback readback inside the caller's serialized GPU slot.
	 * Return `undefined` without invoking `run` when the slot is busy or the runtime was released.
	 */
	runFallbackExport?: <T>(run: () => Promise<T>) => Promise<T | undefined>;
}

export class InklingKvPersistence {
	private readonly pendingExports = new Map<string, Promise<void>>();
	private firstPromptEnd = 0;
	private sessionStart = true;
	private savingChat = false;
	private persistedAnchor: PersistedV3Anchor | null = null;
	private readonly inFlightAnchors = new Set<InFlightV3Anchor>();
	private activeBaselines = 0;

	constructor(
		private readonly target: InklingPersistable,
		private readonly checkpoints: InklingKvCheckpoints,
		readonly store: InklingKvPrefixStore,
		/** Also save long chats (more RAM and storage): up to `maxChatTokens` in full, then as deltas. */
		private readonly saveChats = false,
		private readonly maxChatTokens = MAX_CHAT_TOKENS,
		/** Longest first prompt saved as a shared prompt. A longer one is a reopened chat; saving it costs as much RAM. */
		private readonly maxSharedTokens = Number.POSITIVE_INFINITY,
		/**
		 * Longest chat saved as deltas past `maxChatTokens` (see `longChatFits`). In a store with no room for a chat this long
		 * beside the others, it only pushes them out. `maxChatTokens` turns delta-only chat saves off.
		 */
		private readonly maxDeltaChatTokens = 2 * maxChatTokens,
		/**
		 * Growth worth saving when the save can be a delta on the chat's stored blocks (only the new blocks are read
		 * back). Below `CHAT_SAVE_TOKENS`, the store keeps more of each chat's latest turns.
		 */
		private readonly deltaSaveTokens = CHAT_SAVE_TOKENS,
	) {}

	/** Call after the KV was reset: the next prefill starts a new session. */
	onReset(): void {
		this.firstPromptEnd = 0;
		this.sessionStart = true;
		this.persistedAnchor = null;
		this.inFlightAnchors.clear();
	}

	/** Call after a rewind to `position`: rewinding into the first prompt means a new session shares its prefix. */
	onRewind(position: number): void {
		if (position < this.firstPromptEnd) this.sessionStart = true;
		if (this.persistedAnchor) {
			const keptBlocks = Math.min(
				this.persistedAnchor.commit.blocks.length,
				Math.floor(Math.max(0, position) / this.persistedAnchor.commit.blockTokens),
			);
			if (keptBlocks < 1) {
				this.persistedAnchor = null;
			} else if (keptBlocks < this.persistedAnchor.commit.blocks.length) {
				const keptTokens = keptBlocks * this.persistedAnchor.commit.blockTokens;
				this.persistedAnchor = {
					mark: this.persistedAnchor.mark,
					tokens: this.persistedAnchor.tokens.slice(0, keptTokens),
					commit: {
						...this.persistedAnchor.commit,
						tokens: keptTokens,
						blocks: this.persistedAnchor.commit.blocks.slice(0, keptBlocks),
						lastBlockChainHash: "",
					},
				};
			}
		}
		for (const entry of [...this.inFlightAnchors]) {
			const keptBlocks = Math.min(
				entry.baseBlocks,
				Math.floor(Math.max(0, position) / entry.blockTokens),
			);
			if (keptBlocks < 1) {
				this.inFlightAnchors.delete(entry);
			} else if (keptBlocks < entry.baseBlocks) {
				entry.baseBlocks = keptBlocks;
				entry.tokens = entry.tokens.slice(0, keptBlocks * entry.blockTokens);
			}
		}
	}

	/** Call after loading a whole chat: nothing that follows it is a shared prompt. */
	onChatLoaded(): void {
		this.firstPromptEnd = 0;
		this.sessionStart = false;
		this.persistedAnchor = null;
		this.inFlightAnchors.clear();
	}

	/** Call after each completed prefill. */
	onPrefill(): void {
		if (!this.sessionStart) return;
		this.firstPromptEnd = this.target.currentPosition;
		this.sessionStart = false;
	}

	private recordAnchor(mark: InklingStatePrefixMark | undefined, tokens: readonly number[], commit: InklingKvV3Commit | null): void {
		if (!mark || !commit || commit.blocks.length < 1 || !this.target.isPrefixIntact) return;
		const anchorPos = commit.blocks.length * commit.blockTokens;
		if (!this.target.isPrefixIntact(mark, anchorPos)) return;
		if (
			this.persistedAnchor &&
			this.target.isPrefixIntact(this.persistedAnchor.mark, this.persistedAnchor.commit.blocks.length * this.persistedAnchor.commit.blockTokens) &&
			this.persistedAnchor.commit.blocks.length > commit.blocks.length
		) {
			return;
		}
		this.persistedAnchor = {
			mark,
			tokens: Uint32Array.from(tokens.slice(0, commit.tokens)),
			commit,
		};
	}

	private resetTargetAndState(preservePrimaryError: boolean, alreadyCleared = false): void {
		let firstErr: unknown;
		let hasErr = false;
		try {
			this.checkpoints.clear();
		} catch (err) {
			firstErr = err;
			hasErr = true;
		}
		try {
			if (!alreadyCleared) this.target.reset();
		} catch (err) {
			if (!hasErr) {
				firstErr = err;
				hasErr = true;
			}
		}
		this.onReset();
		if (hasErr && !preservePrimaryError) throw firstErr;
	}

	/**
	 * Load the longest readable, verified prefix of `prompt` and record it as a checkpoint; returns its length,
	 * or 0. If an entry fails to import, reset before trying the next shorter prefix. When `activeTokens` describes
	 * the live KV state, valid GPU checkpoints inside the shared leading prefix are preserved across the import.
	 */
	async restorePrefix(
		prompt: readonly number[],
		signal?: AbortSignal,
		activeTokens?: readonly number[],
		opts?: InklingKvRestoreOptions,
	): Promise<number> {
		signal?.throwIfAborted();
		let lookup = [...prompt];
		let liveTokens: readonly number[] | undefined = activeTokens;
		let refreshed = false;
		let waitedForSeed = false;
		let triedRemote = false;
		let remoteHitEntryName: string | undefined;
		let remoteHitUrl: string | undefined;
		const minRestoreTokens = opts?.minRestoreTokens ?? 0;
		for (;;) {
			const hit = await this.store.findLongestPrefix(lookup);
			signal?.throwIfAborted();
			if (!waitedForSeed && !opts?.skipIncomingWait) {
				waitedForSeed = await this.store.awaitIncoming?.(lookup, INCOMING_WAIT_MS, signal, Math.max(hit?.tokens ?? 0, minRestoreTokens)) ?? false;
				signal?.throwIfAborted();
				if (waitedForSeed) continue;
			}
			if (!triedRemote && opts?.candidateLengths && opts.candidateLengths.length > 0) {
				const floorTokens = Math.max(hit?.tokens ?? 0, minRestoreTokens);
				const hasLongerCandidate = opts.candidateLengths.some((cut) => cut > floorTokens && cut < lookup.length);
				if (hasLongerCandidate) {
					triedRemote = true;
					const remote = await this.store.resolveRemotePrefix(
						lookup,
						opts.candidateLengths,
						signal,
						floorTokens,
						opts.onRemoteFetchState,
					);
					signal?.throwIfAborted();
					if (remote.imported) {
						remoteHitEntryName = remote.entryName;
						remoteHitUrl = remote.url;
						continue;
					}
				}
			}
			const lostLivePrefix = opts?.allowShorterAfterReset && activeTokens?.length && !liveTokens;
			if (!hit || (hit.tokens <= minRestoreTokens && !lostLivePrefix)) return 0;
			const prefixTokens = lookup.slice(0, hit.tokens);
			let keepPrefix = 0;
			if (liveTokens && liveTokens.length > 0 && liveTokens.length === this.target.currentPosition) {
				const maxCommon = Math.min(liveTokens.length, prefixTokens.length);
				while (keepPrefix < maxCommon && liveTokens[keepPrefix] === prefixTokens[keepPrefix]) keepPrefix++;
			}
			const canStreamV3 = Boolean(
				hit.restoreInto &&
					hit.v3Commit &&
					(hit.v3Commit.child0Layout !== undefined
						? this.target.importComposedStateStream
						: this.target.importStateStream),
			);
			let restoredCommit: InklingKvV3Commit | null = null;
			if (canStreamV3) {
				const beforePos = this.target.currentPosition;
				const beforeMark = this.target.getPrefixMark?.();
				try {
					restoredCommit = await hit.restoreInto!(this.target, prefixTokens, signal, keepPrefix);
				} catch (err) {
					// A mid-stream abort or corrupt block can fire after importStateStream/importComposedStateStream
					// already invalidated snapshots and rolled back GPU KV; reset persistence state when touched so
					// neither checkpoints nor firstPromptEnd/persistedAnchor stay stale on an empty engine.
					const moved = this.target.currentPosition !== beforePos;
					const intact = !moved && beforeMark !== undefined
						? this.target.isPrefixIntact?.(beforeMark, beforePos)
						: undefined;
					const touchedTarget = moved || intact === false;
					if (touchedTarget) {
						liveTokens = undefined;
						// Only a confirmed rollback of this flat import can replace a second full clear.
						// Composed targets still need their draft cache and history reset together.
						let alreadyCleared = false;
						if (beforeMark && hit.v3Commit?.child0Layout === undefined && this.target.currentPosition === 0) {
							try {
								const from = this.target.getPrefixMark?.()?.rolledBackFrom;
								alreadyCleared = from !== undefined && from === beforeMark.generation;
							} catch {
								// If the failed target cannot report its state, reset it normally.
							}
						}
						this.resetTargetAndState(Boolean(signal?.aborted), alreadyCleared);
					}
					if (signal?.aborted) throw err;
					const keptLive = intact && beforePos > 0 && keepPrefix === beforePos;
					if (keptLive) opts?.onUnchangedAfterFailure?.(hit.tokens);
					if (err instanceof CorruptEntryError) {
						if (!refreshed) {
							refreshed = true;
							this.store.invalidateIndex();
							continue;
						}
						lookup = lookup.slice(0, hit.tokens);
						continue;
					}
					// A rejected read can leave the entire live prefix intact. Require proof beyond the cursor.
					if (!touchedTarget && !keptLive) {
						liveTokens = undefined;
						this.resetTargetAndState(false);
					}
					lookup = lookup.slice(0, hit.tokens);
					continue;
				}
			} else {
				let state: InklingExportedState;
				try {
					state = await hit.load(signal);
				} catch {
					signal?.throwIfAborted();
					// A different writer may have replaced this entry before publishing its revision.
					if (!refreshed) {
						refreshed = true;
						this.store.invalidateIndex();
						continue;
					}
					// Lookups always leave one token to prefill, so this excludes the failed entry.
					lookup = lookup.slice(0, hit.tokens);
					continue;
				}
				// Once import begins, let it settle so cancellation can't leave the engine half restored.
				signal?.throwIfAborted();
				try {
					await this.target.importState(state, prefixTokens, keepPrefix);
				} catch {
					// A rejected import can have queued writes without advancing currentPosition.
					// Reset before reusing the engine, but keep the entry for other compatible runtimes.
					liveTokens = undefined;
					this.resetTargetAndState(false);
					lookup = lookup.slice(0, hit.tokens);
					continue;
				}
				restoredCommit = hit.v3Commit ?? null;
			}
			if (keepPrefix > 0) this.checkpoints.clearAbove(keepPrefix, hit.tokens);
			else this.checkpoints.clear();
			this.firstPromptEnd = 0;
			// Nothing that follows a whole chat is a shared prompt.
			this.sessionStart = !hit.chat;
			this.persistedAnchor = null;
			this.inFlightAnchors.clear();
			if (restoredCommit) {
				const mark = this.target.getPrefixMark?.();
				this.recordAnchor(mark, prefixTokens, restoredCommit);
			}
			this.checkpoints.save("branch");
			void hit.recordRestore();
			const restoreSource = remoteHitEntryName && hit.name === remoteHitEntryName ? "cdn_fetched" : "opfs";
			opts?.onSource?.(restoreSource, {
				tokens: this.target.currentPosition,
				entryName: hit.name,
				...(restoreSource === "cdn_fetched" && remoteHitUrl ? { url: remoteHitUrl } : {}),
			});
			return this.target.currentPosition;
		}
	}

	/** Leading tokens `prompt` shares with any stored entry (see `InklingKvPrefixStore.longestSharedPrefix`). */
	sharedStoredPrefix(prompt: readonly number[]): Promise<number> {
		return this.store.longestSharedPrefix(prompt);
	}

	/** Length of the stored prefix of `prompt` that `restorePrefix` tries first (0 when none), without loading it. */
	async storedPrefixLength(prompt: readonly number[]): Promise<number> {
		return (await this.store.findLongestPrefix(prompt))?.tokens ?? 0;
	}

	/**
	 * If a nearer checkpoint is absent once this turn's saves have finished, store the baseline periodic.
	 * `exported` was copied (as a delta when a committed/in-flight anchor was intact, else full) before `persist`
	 * returned, while the caller still held the GPU slot. A delta's reused blocks stay retained until its save settles,
	 * so evicting the old anchor manifest cannot force a denied late readback. With no delta anchor, the full copy
	 * preserves the baseline even when a later `runFallbackExport` would be denied for a queued turn.
	 * The check waits for this turn's saves: the nearer entry is optional, so an evicting save may push it out,
	 * and a save still queued ahead of it can make the no-eviction commit refuse.
	 */
	private keepBaselineIfNearestMissed(
		nearestSettled: Promise<unknown>,
		turnSettled: Promise<void>,
		turnSaves: readonly Promise<unknown>[],
		nearestName: string,
		fallbackName: string,
		prefix: readonly number[],
		exported: BaselineExport,
		mark: InklingStatePrefixMark | undefined,
		opts?: InklingKvPersistOptions,
	): void {
		this.activeBaselines++;
		const retainedBlocks = exported.kind === "full"
			? undefined
			: Promise.resolve(exported.kind === "committedDelta" ? exported.committedDelta.releaseBlocks : exported.deferredDelta.releaseBlocks);
		void nearestSettled
			.catch(() => undefined)
			.then(() => turnSettled)
			.then(async () => {
				await Promise.all(turnSaves.map((p) => p.catch(() => undefined)));
				for (;;) {
					const existing = this.pendingExports.get(fallbackName);
					if (existing) {
						await existing.catch(() => undefined);
						continue;
					}
					this.store.invalidateIndex();
					if (nearestName && await this.store.hasEntryName(nearestName)) return;
					if (await this.store.hasEntryName(fallbackName)) return;
					if (!this.pendingExports.has(fallbackName)) break;
				}
				let complete!: () => void;
				this.pendingExports.set(fallbackName, new Promise<void>((resolve) => { complete = resolve; }));
				try {
					if (exported.kind === "full") {
						const commit = await this.store.saveV3(prefix, exported.state, false, false);
						this.recordAnchor(mark, prefix, commit);
						return;
					}
					const committedAnchor = exported.kind === "committedDelta" ? exported.committedDelta.anchor : null;
					const res = exported.kind === "committedDelta"
						? await this.store.saveDelta(
								prefix,
								exported.committedDelta.delta,
								exported.committedDelta.reusedBlocks,
								exported.committedDelta.startParentHash,
								false,
								false,
							)
						: await this.store.saveDeferredDelta(
								prefix,
								exported.deferredDelta.delta,
								async () => {
									const parentCommit = await exported.deferredDelta.parent.initialDone;
									return parentCommit ? this.resolveDeltaBase(parentCommit, prefix, exported.deferredDelta.reusableBlocks) : null;
								},
								false,
								false,
							);
					if (res.status === "saved") {
						this.recordAnchor(mark, prefix, res.commit);
					} else if (res.status === "needs_full_export") {
						if (committedAnchor && this.persistedAnchor === committedAnchor) this.persistedAnchor = null;
						if (exported.snapshot.valid) {
							const exportFull = async () => {
								if (!exported.snapshot.valid) return undefined;
								return await this.target.exportState(exported.snapshot, exported.maxStateBytes);
							};
							const full = opts?.runFallbackExport
								? await opts.runFallbackExport(exportFull)
								: await exportFull();
							if (full) {
								const commit = await this.store.saveV3(prefix, full, false, false).catch(() => null);
								this.recordAnchor(mark, prefix, commit);
							}
						}
					}
				} finally {
					this.pendingExports.delete(fallbackName);
					complete();
				}
			})
			.catch(() => undefined)
			.finally(() => {
				if (retainedBlocks) void retainedBlocks.then((release) => release?.());
				this.activeBaselines--;
			});
	}

	/**
	 * Export and store the current session's shared-prefix checkpoints. `tokens` are the tokens in the KV, so
	 * `tokens.slice(0, p)` describes the checkpoint at `p`. Returns once exports are copied to the CPU; an interrupted
	 * prefill also waits until its retained checkpoint is on storage. Other storage writes continue in the background.
	 */
	async persist(tokens: readonly number[], retainedCheckpoint = false, opts?: InklingKvPersistOptions): Promise<void> {
		const end = retainedCheckpoint ? this.target.currentPosition : this.firstPromptEnd;
		if (retainedCheckpoint && (end <= 0 || end !== tokens.length)) return;
		// Past the first prompt, the chat's own save covers an interrupted prefill. Saving that here would push out a shared prompt.
		if (retainedCheckpoint && this.saveChats && !this.sessionStart) return;
		const usable = this.checkpoints.list().filter((c) => c.position <= tokens.length);
		const list = usable.filter((c) => c.position <= end && c.position <= this.maxSharedTokens);
		const picks = retainedCheckpoint
			? list.filter((c) => c.position === end)
			: list.filter((c) => c.kind === "branch");
		let optionalPromptEnd: (typeof list)[number] | undefined;
		let optionalNearest: (typeof list)[number] | undefined;
		let fallbackPeriodic: (typeof list)[number] | undefined;
		if (!retainedCheckpoint) {
			const periodic = list.filter((c) => c.kind === "periodic" && c.position <= end - 256).pop();
			if (periodic) picks.push(periodic);
			// A chat's next prompt can diverge right after its first prompt (a client that drops the reply's reasoning).
			// Without the prompt end, such a prompt finds only the periodic entry and re-reads everything past it.
			// It goes only into free room: after a chat switch the "first prompt" is the whole chat, and evicting other
			// chats for it costs more re-reading than it saves.
			const promptEnd = this.saveChats ? list.find((c) => c.kind === "turn" && c.position === end) : undefined;
			const kept = picks.reduce((m, c) => Math.max(m, c.position), 0);
			const bytesOf = this.target.exportSnapshotBytes
				? (c: (typeof list)[number]) => this.target.exportSnapshotBytes!(c.snapshot)
				: this.target.exportBytes
					? (c: (typeof list)[number]) => this.target.exportBytes!(c.position)
					: undefined;
			if (promptEnd && end - kept >= PROMPT_END_SAVE_GAP && bytesOf) {
				// Saved state grows linearly with position on top of fixed state: two captured checkpoints give the line, so
				// blocks already stored are not charged again. Without two, every entry is charged in full.
				const sized = list.map((c) => ({ position: c.position, bytes: bytesOf(c) }))
					.filter((x): x is { position: number; bytes: number } => x.bytes !== undefined && Number.isFinite(x.bytes));
				const lo = sized.reduce<(typeof sized)[number] | undefined>((m, x) => (!m || x.position < m.position ? x : m), undefined);
				const hi = sized.reduce<(typeof sized)[number] | undefined>((m, x) => (!m || x.position > m.position ? x : m), undefined);
				const perToken = lo && hi && hi.position > lo.position ? (hi.bytes - lo.bytes) / (hi.position - lo.position) : undefined;
				const fits = async (adds: (typeof list)[number][]) => {
					if (perToken !== undefined && perToken >= 0 && lo) {
						const fixed = Math.max(0, lo.bytes - perToken * lo.position);
						return this.store.prefixesFitFreeRoom(adds.map((c) => tokens.slice(0, c.position)), (n) => fixed + perToken * n);
					}
					const bytes = adds.map(bytesOf);
					const need = adds.reduce((sum, c, i) => sum + (bytes[i] ?? Infinity) + 12 + c.position * 4, 0);
					return Number.isFinite(need) && await this.store.fitsFreeRoom(need, adds.length);
				};
				if (await fits([...picks, promptEnd])) {
					optionalPromptEnd = promptEnd;
					picks.push(promptEnd);
				} else {
					// The prompt end did not fit. A nearer periodic is useful only when it commits without
					// evicting; if that save is refused, the baseline periodic is stored afterwards.
					const nearest = list.filter((c) => c.kind === "periodic").pop();
					if (nearest && nearest !== periodic && await fits([...picks.filter((c) => c !== periodic), nearest])) {
						if (periodic) {
							const at = picks.indexOf(periodic);
							if (at >= 0) picks.splice(at, 1);
							fallbackPeriodic = periodic;
						}
						optionalNearest = nearest;
						picks.push(nearest);
					}
				}
			}
		}
		const chat = retainedCheckpoint || !this.saveChats ? undefined : usable.filter((c) => c.kind === "turn").pop();
		// A chat can displace the optional nearest checkpoint. Only that choice needs an early fit check.
		const checkFitEarly = optionalNearest !== undefined;
		const chatSave = chat ? await this.chatSaveMode(tokens, chat.position, end, chat.snapshot, checkFitEarly) : null;
		if (chat && chatSave) picks.push(chat);
		if (chat && chatSave && optionalNearest) {
			picks.splice(picks.indexOf(optionalNearest), 1);
			if (fallbackPeriodic) picks.push(fallbackPeriodic);
			optionalNearest = undefined;
			fallbackPeriodic = undefined;
		}
		if (picks.length > 1) picks.sort((a, b) => a.position - b.position);
		const blockTokens = this.store.blockTokens;
		let markTurnSettled!: () => void;
		const turnSettled = new Promise<void>((resolve) => { markTurnSettled = resolve; });
		const turnSaves: Promise<unknown>[] = [];
		const tryExportDelta = async (
			snapshot: InklingStateSnapshot,
			position: number,
			prefix: readonly number[],
			maxStateBytes: number | undefined,
			allowInFlight: boolean,
			retainBaselineBlocks = false,
		): Promise<{ committedDelta: CommittedDeltaExport | null; deferredDelta: DeferredDeltaExport | null }> => {
			let committedDelta: CommittedDeltaExport | null = null;
			let deferredDelta: DeferredDeltaExport | null = null;
			if (blockTokens > 0 && this.target.exportStateDelta && this.target.isPrefixIntact) {
				let bestCommitted: { anchor: PersistedV3Anchor; reusableBlocks: number; basePos: number } | null = null;
				const anchor = this.persistedAnchor;
				if (anchor && anchor.commit.blockTokens === blockTokens) {
					const maxCommon = Math.min(anchor.tokens.length, prefix.length);
					let shared = 0;
					while (shared < maxCommon && anchor.tokens[shared] === prefix[shared]) shared++;
					const reusableBlocks = Math.min(anchor.commit.blocks.length, Math.floor(shared / blockTokens));
					const basePos = reusableBlocks * blockTokens;
					if (reusableBlocks >= 1 && basePos <= position && this.target.isPrefixIntact(anchor.mark, basePos)) {
						bestCommitted = { anchor, reusableBlocks, basePos };
					}
				}
				let bestInFlight: { anchor: InFlightV3Anchor; reusableBlocks: number; basePos: number } | null = null;
				if (allowInFlight) {
					for (const inflight of this.inFlightAnchors) {
						if (inflight.blockTokens !== blockTokens) continue;
						const maxCommon = Math.min(inflight.tokens.length, prefix.length);
						let shared = 0;
						while (shared < maxCommon && inflight.tokens[shared] === prefix[shared]) shared++;
						const reusableBlocks = Math.min(inflight.baseBlocks, Math.floor(shared / blockTokens));
						const basePos = reusableBlocks * blockTokens;
						if (
							reusableBlocks >= 1 &&
							basePos <= position &&
							reusableBlocks > (bestCommitted?.reusableBlocks ?? 0) &&
							reusableBlocks > (bestInFlight?.reusableBlocks ?? 0) &&
							this.target.isPrefixIntact(inflight.mark, basePos)
						) {
							bestInFlight = { anchor: inflight, reusableBlocks, basePos };
						}
					}
				}
				if (bestInFlight) {
					const delta = await this.target.exportStateDelta(snapshot, bestInFlight.basePos, maxStateBytes);
					if (this.target.isPrefixIntact(bestInFlight.anchor.mark, bestInFlight.basePos)) {
						deferredDelta = { parent: bestInFlight.anchor, reusableBlocks: bestInFlight.reusableBlocks, delta };
					}
				} else if (bestCommitted) {
					// No storage listing here: this runs while the GPU slot is held. saveDelta re-verifies the reused blocks
					// under admission and answers needs_full_export, and the background fallback below exports in full.
					const releaseBlocks = retainBaselineBlocks
						? this.store.retainDeltaBlocks(bestCommitted.anchor.commit.blocks.slice(0, bestCommitted.reusableBlocks))
						: undefined;
					try {
						const delta = await this.target.exportStateDelta(snapshot, bestCommitted.basePos, maxStateBytes);
						if (this.target.isPrefixIntact(bestCommitted.anchor.mark, bestCommitted.basePos)) {
							const base = await this.resolveDeltaBase(bestCommitted.anchor.commit, prefix, bestCommitted.reusableBlocks);
							if (base) {
								committedDelta = {
									anchor: bestCommitted.anchor,
									delta,
									reusedBlocks: base.reusedBlocks,
									startParentHash: base.startParentHash,
									releaseBlocks,
								};
							}
						}
					} catch (error) {
						releaseBlocks?.();
						throw error;
					}
					if (!committedDelta) releaseBlocks?.();
				}
			}
			return { committedDelta, deferredDelta };
		};
		const hasEvictingWork = (pickIdx: number, ownOptionalName?: string): boolean => {
			if (this.activeBaselines > 0) return true;
			for (const k of this.pendingExports.keys()) {
				if (k !== ownOptionalName) return true;
			}
			for (let j = pickIdx + 1; j < picks.length; j++) {
				if (picks[j] !== optionalNearest) return true;
			}
			return false;
		};
		let baselineScheduled = false;
		const scheduleBaseline = async (
			nearestDone: Promise<unknown>,
			nearestName: string,
			pickIdx: number,
			ownOptionalName?: string,
		) => {
			if (baselineScheduled || !fallbackPeriodic) return;
			baselineScheduled = true;
			const prefix = tokens.slice(0, fallbackPeriodic.position);
			if (prefix.length < this.store.minTokens) return;
			try {
				const fallbackName = await inklingKvEntryName(this.store.modelKey, Uint32Array.from(prefix));
				if (
					!hasEvictingWork(pickIdx, ownOptionalName) &&
					await this.store.hasEntryName(fallbackName) &&
					!hasEvictingWork(pickIdx, ownOptionalName)
				) {
					return;
				}
				await fallbackPeriodic.snapshot.ready;
				if (!fallbackPeriodic.snapshot.valid) return;
				const maxStateBytes = this.store.maxBytes - prefix.length * 4 - 12;
				const mark = this.target.getPrefixMark?.();
				const { committedDelta, deferredDelta } = await tryExportDelta(
					fallbackPeriodic.snapshot,
					fallbackPeriodic.position,
					prefix,
					maxStateBytes,
					true,
					true,
				);
				if (deferredDelta) {
					const parent = deferredDelta.parent;
					deferredDelta.releaseBlocks = parent.initialDone.then(async (parentCommit) => {
						if (!parentCommit) return () => {};
						const base = await this.resolveDeltaBase(parentCommit, prefix, deferredDelta.reusableBlocks);
						return base ? this.store.retainDeltaBlocks(base.reusedBlocks) : () => {};
					});
				}
				const exported: BaselineExport = committedDelta
					? { kind: "committedDelta", committedDelta, snapshot: fallbackPeriodic.snapshot, maxStateBytes }
					: deferredDelta
						? { kind: "deferredDelta", deferredDelta, snapshot: fallbackPeriodic.snapshot, maxStateBytes }
						: { kind: "full", state: await this.target.exportState(fallbackPeriodic.snapshot, maxStateBytes) };
				this.keepBaselineIfNearestMissed(
					nearestDone,
					turnSettled,
					turnSaves,
					nearestName,
					fallbackName,
					prefix,
					exported,
					mark,
					opts,
				);
			} catch {
				// The copy did not finish while the slot was held. A later export can be denied, so skip it.
			}
		};
		try {
		for (let pickIdx = 0; pickIdx < picks.length; pickIdx++) {
			const c = picks[pickIdx]!;
			const prefix = tokens.slice(0, c.position);
			if (prefix.length < this.store.minTokens) {
				if (c === optionalNearest) await scheduleBaseline(Promise.resolve(), "", pickIdx);
				continue;
			}
			const name = await inklingKvEntryName(this.store.modelKey, Uint32Array.from(prefix));
			let pending = this.pendingExports.get(name);
			while (pending && retainedCheckpoint) {
				await pending;
				pending = this.pendingExports.get(name);
			}
			if (pending) {
				if (c === optionalNearest) await scheduleBaseline(pending, name, pickIdx);
				continue;
			}
			let complete!: () => void;
			this.pendingExports.set(name, new Promise<void>((resolve) => { complete = resolve; }));
			const isChat = chatSave !== null && c === chat;
			const noEviction = (c === optionalPromptEnd || c === optionalNearest) && !isChat;
			if (isChat) this.savingChat = true;
			const finish = () => {
				if (isChat) this.savingChat = false;
				this.pendingExports.delete(name);
				complete();
			};
			let handedOff = false;
			try {
				const skip = isChat && !checkFitEarly
					? !(await this.canSaveChat(prefix, c.snapshot, name))
					: await this.store.hasEntryName(name);
				if (skip) {
					if (c === optionalNearest && hasEvictingWork(pickIdx, name)) {
						await scheduleBaseline(Promise.resolve(), name, pickIdx, name);
					}
					continue;
				}
				await c.snapshot.ready;
				if (!c.snapshot.valid) {
					if (c === optionalNearest) await scheduleBaseline(Promise.resolve(), name, pickIdx, name);
					continue;
				}
				// Every entry holds its token IDs and the 12-byte envelope, before JSON or KV data.
				const maxStateBytes = isChat ? undefined : this.store.maxBytes - prefix.length * 4 - 12;
				const saveMark = this.target.getPrefixMark?.();

				// Past maxChatTokens a chat is saved only as a delta, never exported in full (see longChatFits).
				const longChat = isChat && c.position > this.maxChatTokens;
				const deltaOnly = longChat || (isChat && chatSave === "early-delta");
				if (longChat && !this.longChatFits(c.position, this.deltaBase(prefix))) continue;

				// Try fail-closed incremental delta export from either a live committed v3 anchor on OPFS or
				// a longer non-optional in-flight save already queued ahead of this entry on `store.writes`.
				// Keep deltaOnly fail-closed on committed anchors and keep retainedCheckpoint free of in-flight chains.
				const { committedDelta, deferredDelta } = await tryExportDelta(
					c.snapshot,
					c.position,
					prefix,
					maxStateBytes,
					!retainedCheckpoint && !deltaOnly,
				);
				if (deltaOnly && !committedDelta) continue;

				const registerInFlight = (initialDone: Promise<InklingKvV3Commit | null>): InFlightV3Anchor | null => {
					if (
						noEviction ||
						!saveMark ||
						blockTokens <= 0 ||
						!this.target.exportStateDelta ||
						!this.target.isPrefixIntact
					) {
						return null;
					}
					const baseBlocks = Math.floor(prefix.length / blockTokens);
					if (baseBlocks < 1) return null;
					const entry: InFlightV3Anchor = {
						mark: saveMark,
						tokens: Uint32Array.from(prefix.slice(0, baseBlocks * blockTokens)),
						blockTokens,
						baseBlocks,
						initialDone,
					};
					this.inFlightAnchors.add(entry);
					return entry;
				};

				if (committedDelta || deferredDelta) {
					const committedAnchor = committedDelta?.anchor ?? null;
					const saving = committedDelta
						? this.store.saveDelta(
								prefix,
								committedDelta.delta,
								committedDelta.reusedBlocks,
								committedDelta.startParentHash,
								isChat,
								noEviction,
							)
						: this.store.saveDeferredDelta(
								prefix,
								deferredDelta!.delta,
								async () => {
									const parentCommit = await deferredDelta!.parent.initialDone;
									return parentCommit ? this.resolveDeltaBase(parentCommit, prefix, deferredDelta!.reusableBlocks) : null;
								},
								isChat,
								noEviction,
							);
					if (retainedCheckpoint) {
						const res = await saving.catch(() => ({ status: "skipped" as const }));
						if (res.status === "saved") {
							this.recordAnchor(saveMark, prefix, res.commit);
						} else if (res.status === "needs_full_export") {
							if (committedAnchor && this.persistedAnchor === committedAnchor) this.persistedAnchor = null;
							if (c.snapshot.valid) {
								const full = await this.target.exportState(c.snapshot, maxStateBytes);
								const commit = await this.store.saveV3(prefix, full, isChat, noEviction).catch(() => null);
								this.recordAnchor(saveMark, prefix, commit);
							}
						}
						finish();
					} else {
						let resolveInitial!: (commit: InklingKvV3Commit | null) => void;
						const initialDone = new Promise<InklingKvV3Commit | null>((resolve) => { resolveInitial = resolve; });
						const inFlightEntry = registerInFlight(initialDone);
						const settled = saving
							.then(async (res) => {
								if (res.status === "saved") {
									this.recordAnchor(saveMark, prefix, res.commit);
									resolveInitial(res.commit);
									if (inFlightEntry) this.inFlightAnchors.delete(inFlightEntry);
								} else {
									resolveInitial(null);
									if (inFlightEntry) this.inFlightAnchors.delete(inFlightEntry);
									if (res.status === "needs_full_export") {
										if (committedAnchor && this.persistedAnchor === committedAnchor) this.persistedAnchor = null;
										if (c.snapshot.valid && !deltaOnly) {
											const exportFull = async () => {
												if (!c.snapshot.valid) return undefined;
												return await this.target.exportState(c.snapshot, maxStateBytes);
											};
											const full = opts?.runFallbackExport
												? await opts.runFallbackExport(exportFull)
												: await exportFull();
											if (full) {
												const commit = await this.store.saveV3(prefix, full, isChat, noEviction).catch(() => null);
												this.recordAnchor(saveMark, prefix, commit);
											}
										}
									}
								}
							})
							.catch(() => {
								resolveInitial(null);
								if (inFlightEntry) this.inFlightAnchors.delete(inFlightEntry);
							})
							.finally(finish);
						turnSaves.push(settled);
						if (c === optionalNearest) await scheduleBaseline(settled, name, pickIdx, name);
					}
					handedOff = true;
				} else {
					const state = await this.target.exportState(c.snapshot, maxStateBytes);
					const saving = this.store.saveV3(prefix, state, isChat, noEviction);
					if (retainedCheckpoint) {
						const commit = await saving.catch(() => null);
						this.recordAnchor(saveMark, prefix, commit);
						finish();
					} else {
						let resolveInitial!: (commit: InklingKvV3Commit | null) => void;
						const initialDone = new Promise<InklingKvV3Commit | null>((resolve) => { resolveInitial = resolve; });
						const inFlightEntry = registerInFlight(initialDone);
						const settled = saving
							.then(
								(commit) => {
									this.recordAnchor(saveMark, prefix, commit);
									resolveInitial(commit);
								},
								() => {
									resolveInitial(null);
								},
							)
							.finally(() => {
								if (inFlightEntry) this.inFlightAnchors.delete(inFlightEntry);
								finish();
							});
						turnSaves.push(settled);
						if (c === optionalNearest) await scheduleBaseline(settled, name, pickIdx, name);
					}
					handedOff = true;
				}
			} catch {
				if (c === optionalNearest) await scheduleBaseline(Promise.resolve(), name, pickIdx, name);
				continue;
			} finally {
				if (!handedOff) finish();
			}
		}
		} finally {
			markTurnSettled();
		}
	}

	private async resolveDeltaBase(
		commit: InklingKvV3Commit,
		prefix: readonly number[],
		reusableBlocks: number,
	): Promise<{ reusedBlocks: readonly BlockRef[]; startParentHash: string } | null> {
		if (commit.blockTokens !== this.store.blockTokens || commit.blocks.length < reusableBlocks || reusableBlocks < 1) {
			return null;
		}
		const basePos = reusableBlocks * this.store.blockTokens;
		const reusedBlocks = commit.blocks.slice(0, reusableBlocks);
		let startParentHash =
			reusableBlocks === commit.blocks.length && HEX64_RE.test(commit.lastBlockChainHash)
				? commit.lastBlockChainHash
				: "";
		if (!startParentHash) {
			const layoutKey =
				commit.child0Layout !== undefined
					? `${commit.layout}\nchild0:${commit.child0Layout}`
					: commit.layout;
			startParentHash = await recomputeChainHash(
				this.store.modelKey,
				layoutKey,
				Uint32Array.from(prefix.slice(0, basePos)),
				this.store.blockTokens,
				reusedBlocks,
			);
		}
		return { reusedBlocks, startParentHash };
	}

	/**
	 * Decide whether the chat has grown enough to save. Check capacity here only if it affects checkpoint selection.
	 * Otherwise check it alongside the exact name before export, when the store may have changed.
	 */
	private async chatSaveMode(
		tokens: readonly number[],
		position: number,
		end: number,
		snapshot: InklingStateSnapshot,
		checkFitEarly: boolean,
	): Promise<"regular" | "early-delta" | null> {
		if (this.savingChat || position - end < CHAT_SAVE_TOKENS) return null;
		const prefix = tokens.slice(0, position);
		const deltaSave = position > this.maxChatTokens || this.deltaSaveTokens < CHAT_SAVE_TOKENS;
		const base = deltaSave ? this.deltaBase(prefix) : 0;
		if (position > this.maxChatTokens && !this.longChatFits(position, base)) return null;
		const saved = await this.store.findLongestPrefix(tokens.slice(0, position + 1));
		const growth = position - (saved?.tokens ?? 0);
		if (growth < (base > 0 ? this.deltaSaveTokens : CHAT_SAVE_TOKENS)) return null;
		if (checkFitEarly && !(await this.canSaveChat(prefix, snapshot))) return null;
		// If a reused block disappears before admission, only regular saves can fall back to a full export.
		return growth < CHAT_SAVE_TOKENS ? "early-delta" : "regular";
	}

	/** Avoid a full readback for a chat the store would refuse. */
	private async canSaveChat(prefix: readonly number[], snapshot: InklingStateSnapshot, unlessStored?: string): Promise<boolean> {
		const position = prefix.length;
		const target = this.target;
		let stateBytes = target.exportBytes ? (n: number) => target.exportBytes!(n) : undefined;
		if (!stateBytes && target.exportSnapshotBytes) {
			// Only the total at `position` is known (the speculative loop). KV grows with position on top of fixed state,
			// so scaling the total linearly overstates the shared blocks' bytes: the estimate can't refuse a chat that fits.
			const total = target.exportSnapshotBytes(snapshot);
			if (total !== undefined) stateBytes = (n) => (n >= position ? total : (total * n) / position);
		}
		if (stateBytes) return this.store.chatFits(prefix, stateBytes, unlessStored);
		return !unlessStored || !(await this.store.hasEntryName(unlessStored));
	}

	/**
	 * Where a delta export of `prefix` can start: the end of the blocks of the last saved or restored entry that
	 * `prefix` begins with, while the KV under them is untouched. 0 when there is none.
	 */
	private deltaBase(prefix: readonly number[]): number {
		const anchor = this.persistedAnchor;
		const blockTokens = this.store.blockTokens;
		if (!anchor || blockTokens <= 0 || anchor.commit.blockTokens !== blockTokens) return 0;
		if (!this.target.exportStateDelta || !this.target.isPrefixIntact) return 0;
		const maxCommon = Math.min(anchor.tokens.length, prefix.length);
		let shared = 0;
		while (shared < maxCommon && anchor.tokens[shared] === prefix[shared]) shared++;
		const basePos = Math.min(anchor.commit.blocks.length, Math.floor(shared / blockTokens)) * blockTokens;
		return basePos > 0 && this.target.isPrefixIntact(anchor.mark, basePos) ? basePos : 0;
	}

	/**
	 * Whether a chat past `maxChatTokens` may be saved as a delta from `basePos`: up to `maxDeltaChatTokens`, adding at
	 * most half of `maxChatTokens`. Up to twice `maxChatTokens`, such a save reads back no more than a full save at
	 * `maxChatTokens` without a drafter, and about as much with the speculative engine's drafter, whose context is read
	 * back whole (~4 KB per token).
	 */
	private longChatFits(position: number, basePos: number): boolean {
		return basePos > 0 && position <= this.maxDeltaChatTokens && position - basePos <= this.maxChatTokens / 2;
	}
}
