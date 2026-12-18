// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Read-only ChunkStorage client for Uncommons preview and WebGPU benchmark runners.
// Talks to the host-intercepted `/__uncommons_checkpoint/v1/` HTTP Range primitive
// so pages on `vm.uncommons-sandbox.dev` (iframes, top-level preview tabs, or Web Workers)
// can read already-cached public Inkling 2 Mini OPFS shards from the compute origin
// without duplicating 9+ GiB downloads.

import {
	canonicalJsonStringify,
	computeCheckpointPackDigest,
	validateCheckpointPackManifestV1,
	type CheckpointPackFileEntry,
	type CheckpointPackManifestV1,
} from "../checkpoint-pack.ts";
import { MAX_MANIFEST_BYTES, sha256Hex, type ChunkBulkReader, type ChunkByteRangeRequest, type ChunkStorage } from "./inkling-opfs-store.ts";

export const DEFAULT_CHECKPOINT_BRIDGE_BASE = "/__uncommons_checkpoint/v1";
export const DEFAULT_CHECKPOINT_MODEL_ID = "inkling-2-mini";
export const DEFAULT_CHECKPOINT_MAX_RANGE_BYTES = 16 * 1024 * 1024;
export const DEFAULT_CHECKPOINT_MAX_CONCURRENCY = 4;
export const DEFAULT_CHECKPOINT_MAX_BATCH_RANGES = 512;
export const DEFAULT_CHECKPOINT_MAX_BATCH_BYTES = DEFAULT_CHECKPOINT_MAX_RANGE_BYTES;
const MAX_PROFILES_SUMMARY_BYTES = 1024 * 1024;

const HEX64 = /^[0-9a-f]{64}$/;
const PACK_ID_RE = /^pack_[0-9a-f]{12}$/;
const LOCAL_ATTACHMENT_ID_RE = /^lca_[0-9a-f]{12,24}$/;
const SAFE_PATH_SEGMENT = /^[A-Za-z0-9._-]+$/;
const ALLOWED_MOUNTED_PACK_KINDS = new Set<CheckpointPackManifestV1["pack_kind"]>(["model_component", "quantized_model"]);

export type HostLocalCheckpointAttachmentFormat =
	| "checkpoint_pack_v1"
	| "pack_manifest_v1"
	| "pinned_object_manifest";

export interface HostLocalCheckpointAttachmentEntry {
	attachmentId: string;
	manifestSha256: string;
	manifestDigestMode?: "raw" | "canonical_json";
	format: HostLocalCheckpointAttachmentFormat;
	objectCount: number;
	totalBytes: number;
	attachedAt: number;
	scopedPort?: number;
}

export interface HostLocalCheckpointAttachmentsSummary {
	version: 1;
	readOnly: true;
	ephemeral: true;
	maxRangeBytes: number;
	maxConcurrency: number;
	batchRanges?: boolean;
	maxBatchRanges?: number;
	maxBatchBytes?: number;
	attachments: HostLocalCheckpointAttachmentEntry[];
}

export interface LocalCheckpointAttachmentDeclaredObject {
	readonly sha256: string;
	readonly bytes: number;
}

export interface LocalCheckpointAttachmentHandle {
	readonly attachmentId: string;
	readonly manifestSha256: string;
	readonly format: HostLocalCheckpointAttachmentFormat;
	readonly bridgeBaseUrl: string;
	readonly manifestBytes: Uint8Array;
	readonly manifest: Record<string, unknown>;
	readonly objects: ReadonlyArray<LocalCheckpointAttachmentDeclaredObject>;
	readonly storage: ChunkStorage;
	getObjectBytes(digest: string): number | undefined;
	/** Read one full declared object by digest (verifies byte length and by default re-verifies SHA-256). */
	readObject(
		digest: string,
		opts?: { signal?: AbortSignal; verifySha256?: boolean },
	): Promise<Uint8Array>;
	/** Read a bounded byte range from a declared object by digest using the same cancellation path. */
	readObjectRange(digest: string, offset: number, length: number, signal?: AbortSignal): Promise<Uint8Array>;
}

export interface HostMountedCheckpointPackEntry {
	packId: string;
	manifestSha256: string;
	packKind: "model_component" | "quantized_model";
	modelId: string;
	profileId: string;
	runtime: string;
	totalFiles: number;
	totalBytes: number;
	mountedAt: number;
}

export interface HostMountedCheckpointPacksSummary {
	version: 1;
	readOnly: true;
	maxRangeBytes: number;
	maxConcurrency: number;
	batchRanges?: boolean;
	maxBatchRanges?: number;
	maxBatchBytes?: number;
	allowedKinds: Array<"model_component" | "quantized_model">;
	packs: HostMountedCheckpointPackEntry[];
}

export interface MountedCheckpointPackHandle {
	packId: string;
	manifestSha256: string;
	manifest: CheckpointPackManifestV1;
	files: ReadonlyArray<CheckpointPackFileEntry>;
	storage: ChunkStorage;
	getFile(filePath: string): CheckpointPackFileEntry | undefined;
	readFileRange(filePath: string, offset: number, length: number, signal?: AbortSignal): Promise<Uint8Array>;
}

export interface HostCheckpointProfileEntry {
	profile: string;
	complete: boolean;
	cachedObjects: number;
	expectedObjects: number;
	cachedBytes: number;
	expectedBytes: number;
	hasManifest: boolean;
}

export interface HostCheckpointProfilesSummary {
	version: 1;
	readOnly: true;
	modelId: string;
	maxRangeBytes: number;
	maxConcurrency: number;
	batchRanges?: boolean;
	maxBatchRanges?: number;
	maxBatchBytes?: number;
	profiles: HostCheckpointProfileEntry[];
}

export interface HostCheckpointBridgeOptions {
	modelId?: string;
	baseUrl?: string;
	fetch?: typeof fetch;
	maxRangeBytes?: number;
	maxConcurrency?: number;
	/** Enable ordered multi-object `POST .../ranges` batch transport (default true; falls back to single-range GET if unsupported). */
	batchTransport?: boolean;
	maxBatchRanges?: number;
	maxBatchBytes?: number;
}

function normalizeBaseUrl(raw?: string): string {
	return (raw || DEFAULT_CHECKPOINT_BRIDGE_BASE).replace(/\/+$/, "");
}

function assertPathSegment(label: string, raw: string): string {
	if (typeof raw !== "string" || !SAFE_PATH_SEGMENT.test(raw) || raw === "." || raw === "..") {
		throw new Error(`Invalid checkpoint ${label}: ${String(raw)}`);
	}
	return raw;
}

function assertDigest(digest: string): string {
	const clean = String(digest || "").trim().toLowerCase();
	if (!HEX64.test(clean)) {
		throw new Error(`Invalid checkpoint object digest: ${digest}`);
	}
	return clean;
}

function parseContentLength(raw: string | null): number | undefined {
	if (raw === null || !/^\d+$/.test(raw)) return undefined;
	const length = Number(raw);
	return Number.isSafeInteger(length) ? length : undefined;
}

function isAbortError(err: unknown): boolean {
	return (
		(err instanceof DOMException && err.name === "AbortError") ||
		(err instanceof Error && err.name === "AbortError")
	);
}

function makeAbortError(message: string): Error {
	if (typeof DOMException === "function") return new DOMException(message, "AbortError");
	const err = new Error(message);
	err.name = "AbortError";
	return err;
}

function cancelBody(res: Response): void {
	void res.body?.cancel().catch(() => {});
}

async function fetchWithSignal(
	fetchFn: typeof fetch,
	url: string,
	init: RequestInit,
	signal?: AbortSignal,
): Promise<Response> {
	try {
		const res = await fetchFn(url, init);
		if (signal?.aborted) {
			cancelBody(res);
			throw signal.reason;
		}
		return res;
	} catch (err) {
		if (signal?.aborted) throw signal.reason;
		throw err;
	}
}

async function consumeBody(
	res: Response,
	signal?: AbortSignal,
	onChunk?: (chunk: Uint8Array, offset: number) => void,
): Promise<number> {
	const reader = res.body?.getReader();
	const cancel = () => {
		void reader?.cancel().catch(() => {});
	};
	let received = 0;
	signal?.addEventListener("abort", cancel, { once: true });
	try {
		signal?.throwIfAborted();
		while (reader) {
			const { done, value } = await reader.read();
			signal?.throwIfAborted();
			if (done) break;
			onChunk?.(value, received);
			received += value.byteLength;
		}
		return received;
	} catch (error) {
		cancel();
		signal?.throwIfAborted();
		throw error;
	} finally {
		signal?.removeEventListener("abort", cancel);
		reader?.releaseLock();
	}
}

function combineSignals(a?: AbortSignal, b?: AbortSignal): AbortSignal | undefined {
	if (!a) return b;
	if (!b) return a;
	return AbortSignal.any([a, b]);
}

function parseContentRange(header: string | null): { start: number; end: number; total: number } | null {
	if (!header) return null;
	const m = /^bytes\s+(\d+)-(\d+)\/(\d+)$/i.exec(header.trim());
	if (!m) return null;
	const start = Number(m[1]);
	const end = Number(m[2]);
	const total = Number(m[3]);
	if (
		!Number.isSafeInteger(start) ||
		!Number.isSafeInteger(end) ||
		!Number.isSafeInteger(total) ||
		start < 0 ||
		end < start ||
		end >= total
	) {
		return null;
	}
	return { start, end, total };
}

function parsePositiveIntOption(name: string, value: number | undefined, fallback: number): number {
	if (value === undefined) return fallback;
	if (typeof value !== "number" || !Number.isFinite(value) || value < 1) {
		throw new RangeError(`Invalid checkpoint ${name}: ${String(value)}`);
	}
	return Math.floor(value);
}

/** Probe whether the Uncommons host checkpoint bridge is reachable from this preview page or worker. */
export async function probeHostCheckpointProfiles(
	opts: { baseUrl?: string; fetch?: typeof fetch; signal?: AbortSignal } = {},
): Promise<HostCheckpointProfilesSummary | null> {
	opts.signal?.throwIfAborted();
	const fetchFn = opts.fetch ?? (typeof fetch === "function" ? fetch : undefined);
	if (!fetchFn) return null;
	const base = normalizeBaseUrl(opts.baseUrl);
	try {
		const res = await fetchWithSignal(
			fetchFn,
			`${base}/profiles`,
			{
				method: "GET",
				cache: "no-store",
				signal: opts.signal,
			},
			opts.signal,
		);
		if (!res.ok) {
			cancelBody(res);
			return null;
		}
		const declaredLen = parseContentLength(res.headers.get("content-length"));
		if (declaredLen !== undefined && declaredLen > MAX_PROFILES_SUMMARY_BYTES) {
			cancelBody(res);
			return null;
		}
		const decoder = new TextDecoder();
		const chunks: string[] = [];
		await consumeBody(res, opts.signal, (chunk, offset) => {
			if (offset + chunk.byteLength > MAX_PROFILES_SUMMARY_BYTES) {
				throw new Error(`Checkpoint profiles summary exceeded ${MAX_PROFILES_SUMMARY_BYTES} bytes`);
			}
			chunks.push(decoder.decode(chunk, { stream: true }));
		});
		chunks.push(decoder.decode());
		const data = JSON.parse(chunks.join("")) as HostCheckpointProfilesSummary | null;
		opts.signal?.throwIfAborted();
		if (
			!data ||
			typeof data !== "object" ||
			data.readOnly !== true ||
			typeof data.modelId !== "string" ||
			!Array.isArray(data.profiles)
		) {
			return null;
		}
		return data;
	} catch (err) {
		if (opts.signal?.aborted) throw opts.signal.reason;
		if (isAbortError(err)) throw err;
		return null;
	}
}

/**
 * Create a read-only `ChunkStorage` backed by the Uncommons host `/__uncommons_checkpoint/v1/` HTTP Range bridge.
 * Automatically chunks reads larger than `maxRangeBytes` (default 16 MiB) under a storage-wide concurrency cap (default 4).
 */
export function createReadOnlyCheckpointBridgeStorage(
	profile: string,
	opts: HostCheckpointBridgeOptions = {},
): ChunkStorage {
	const safeProfile = assertPathSegment("profile", profile);
	const modelId = assertPathSegment(
		"modelId",
		opts.modelId === undefined ? DEFAULT_CHECKPOINT_MODEL_ID : opts.modelId,
	);
	const base = normalizeBaseUrl(opts.baseUrl);
	return createReadOnlyBridgeStorageAtBase(
		`${base}/${modelId}/${safeProfile}`,
		{ modelId, profile: safeProfile },
		opts,
	);
}

/**
 * Create a read-only `ChunkStorage` targeting an explicitly mounted immutable checkpoint pack
 * at `/__uncommons_checkpoint/v1/packs/<packId>/<manifestSha256>/` (#21067).
 */
export function createReadOnlyMountedCheckpointPackStorage(
	packId: string,
	manifestSha256: string,
	opts: Omit<HostCheckpointBridgeOptions, "modelId"> = {},
): ChunkStorage {
	const cleanPackId = String(packId || "").trim();
	if (!PACK_ID_RE.test(cleanPackId)) {
		throw new Error(`Invalid checkpoint pack id: "${packId}"`);
	}
	const cleanManifestSha = assertDigest(manifestSha256);
	const base = normalizeBaseUrl(opts.baseUrl);
	return createReadOnlyBridgeStorageAtBase(
		`${base}/packs/${cleanPackId}/${cleanManifestSha}`,
		{ modelId: cleanPackId, profile: cleanManifestSha },
		opts,
	);
}

function createReadOnlyBridgeStorageAtBase(
	profileBase: string,
	manifestIdentity: { modelId: string; profile: string },
	opts: HostCheckpointBridgeOptions = {},
): ChunkStorage {
	const fetchFn = opts.fetch ?? (typeof fetch === "function" ? fetch : undefined);
	if (!fetchFn) {
		throw new Error("Global fetch() is unavailable for checkpoint bridge storage.");
	}
	const maxRangeBytes = Math.min(
		DEFAULT_CHECKPOINT_MAX_RANGE_BYTES,
		parsePositiveIntOption("maxRangeBytes", opts.maxRangeBytes, DEFAULT_CHECKPOINT_MAX_RANGE_BYTES),
	);
	const maxConcurrency = Math.max(
		1,
		Math.min(
			DEFAULT_CHECKPOINT_MAX_CONCURRENCY,
			parsePositiveIntOption("maxConcurrency", opts.maxConcurrency, DEFAULT_CHECKPOINT_MAX_CONCURRENCY),
		),
	);
	const maxBatchRanges = Math.min(
		DEFAULT_CHECKPOINT_MAX_BATCH_RANGES,
		parsePositiveIntOption("maxBatchRanges", opts.maxBatchRanges, DEFAULT_CHECKPOINT_MAX_BATCH_RANGES),
	);
	const maxBatchBytes = Math.min(
		DEFAULT_CHECKPOINT_MAX_BATCH_BYTES,
		parsePositiveIntOption("maxBatchBytes", opts.maxBatchBytes, DEFAULT_CHECKPOINT_MAX_BATCH_BYTES),
	);
	let batchEndpointUnsupported = opts.batchTransport === false;
	let bulkReaderSeq = 0;
	const sizeCache = new Map<string, number>();

	class BatchEndpointUnsupportedError extends Error {
		constructor() {
			super("Checkpoint bridge batch ranges endpoint is unavailable.");
		}
	}

	// Storage-wide abortable semaphore so concurrent `size()` scans, `readRange()`, and multi-chunk `readRanges()`
	// strictly stay within the host bridge's `maxConcurrency` limit without deadlocking.
	let activeSlots = 0;
	const slotWaiters: Array<() => void> = [];
	const releaseSlot = () => {
		const next = slotWaiters.shift();
		if (next) {
			next();
		} else {
			activeSlots = Math.max(0, activeSlots - 1);
		}
	};
	const acquireSlot = (signal?: AbortSignal): Promise<() => void> => {
		if (signal?.aborted) return Promise.reject(signal.reason);
		if (activeSlots < maxConcurrency) {
			activeSlots++;
			let released = false;
			return Promise.resolve(() => {
				if (released) return;
				released = true;
				releaseSlot();
			});
		}
		return new Promise<() => void>((resolve, reject) => {
			let settled = false;
			const onAbort = () => {
				if (settled) return;
				settled = true;
				const idx = slotWaiters.indexOf(grant);
				if (idx >= 0) slotWaiters.splice(idx, 1);
				reject(signal!.reason);
			};
			const grant = () => {
				if (settled) return;
				settled = true;
				signal?.removeEventListener("abort", onAbort);
				if (signal?.aborted) {
					releaseSlot();
					reject(signal.reason);
					return;
				}
				let released = false;
				resolve(() => {
					if (released) return;
					released = true;
					releaseSlot();
				});
			};
			slotWaiters.push(grant);
			signal?.addEventListener("abort", onAbort, { once: true });
		});
	};
	const withBridgeSlot = async <T>(signal: AbortSignal | undefined, fn: () => Promise<T>): Promise<T> => {
		const release = await acquireSlot(signal);
		try {
			signal?.throwIfAborted();
			return await fn();
		} finally {
			release();
		}
	};

	function validateReadParams(
		digest: string,
		offset: number,
		length: number,
		expectedBytes?: number,
	): string {
		const clean = assertDigest(digest);
		if (
			!Number.isSafeInteger(offset) ||
			offset < 0 ||
			!Number.isSafeInteger(length) ||
			length < 0 ||
			length > Number.MAX_SAFE_INTEGER - offset
		) {
			throw new RangeError(`Invalid checkpoint read range: offset=${offset}, length=${length}`);
		}
		if (expectedBytes !== undefined && (!Number.isSafeInteger(expectedBytes) || expectedBytes < 0 || offset + length > expectedBytes)) {
			throw new RangeError(
				`Requested checkpoint range [${offset}, ${offset + length}) exceeds expectedBytes ${expectedBytes}`,
			);
		}
		return clean;
	}

	// Share a pending HEAD (and any range fallback) only within this storage.
	// Each reader can leave independently. The last one cancels the bridge request.
	type Probe = { controller: AbortController; result: Promise<number | undefined>; readers: number };
	const pendingSizes = new Map<string, Probe>();

	async function statObject(digest: string, signal?: AbortSignal): Promise<number | undefined> {
		const clean = assertDigest(digest);
		signal?.throwIfAborted();
		const cached = sizeCache.get(clean);
		if (cached !== undefined) return cached;
		let probe = pendingSizes.get(clean);
		if (!probe) {
			const controller = new AbortController();
			const result = probeSize(clean, controller.signal).finally(() => {
				if (pendingSizes.get(clean)?.controller === controller) pendingSizes.delete(clean);
			});
			probe = { controller, result, readers: 0 };
			pendingSizes.set(clean, probe);
		}
		probe.readers++;
		if (!signal) return probe.result;
		const shared = probe;
		return new Promise<number | undefined>((resolve, reject) => {
			const onAbort = () => {
				if (--shared.readers === 0 && pendingSizes.get(clean) === shared) {
					pendingSizes.delete(clean);
					shared.controller.abort(signal.reason);
				}
				reject(signal.reason);
			};
			signal.addEventListener("abort", onAbort, { once: true });
			shared.result.then(resolve, reject).finally(() => signal.removeEventListener("abort", onAbort));
		});
	}

	async function probeSize(clean: string, signal: AbortSignal): Promise<number | undefined> {
		return await withBridgeSlot(signal, async () => {
			const res = await fetchWithSignal(
				fetchFn!,
				`${profileBase}/objects/${clean}`,
				{
					method: "HEAD",
					cache: "no-store",
					signal,
				},
				signal,
			);
			if (res.status === 404 || res.status === 403) {
				sizeCache.delete(clean);
				cancelBody(res);
				return undefined;
			}
			if (!res.ok) {
				cancelBody(res);
				throw new Error(`Checkpoint bridge HEAD failed for ${clean.slice(0, 12)}: HTTP ${res.status}`);
			}
			cancelBody(res);
			const total = parseContentLength(res.headers.get("content-length"));
			if (total !== undefined) {
				sizeCache.set(clean, total);
				return total;
			}
			// Some browser proxies/SWs strip `Content-Length` on `HEAD` even though the object exists.
			// Probe the exact total length with a 1-byte Range GET (`Content-Range: bytes 0-0/<total>`).
			const probe = await fetchWithSignal(
				fetchFn!,
				`${profileBase}/objects/${clean}`,
				{
					method: "GET",
					headers: { range: "bytes=0-0" },
					cache: "no-store",
					signal,
				},
				signal,
			);
			if (probe.status === 404 || probe.status === 403) {
				sizeCache.delete(clean);
				cancelBody(probe);
				return undefined;
			}
			if (probe.status === 206 || probe.status === 416) {
				const header = probe.headers.get("content-range");
				const range = parseContentRange(header);
				cancelBody(probe);
				if (probe.status === 206 && range?.start === 0 && range.end === 0) {
					sizeCache.set(clean, range.total);
					return range.total;
				}
				if (probe.status === 416 && /^bytes\s+\*\/0$/i.test(header?.trim() ?? "")) {
					sizeCache.set(clean, 0);
					return 0;
				}
				return undefined;
			}
			if (probe.status === 200) {
				const parsedCl = parseContentLength(probe.headers.get("content-length"));
				if (parsedCl !== undefined) {
					cancelBody(probe);
					sizeCache.set(clean, parsedCl);
					return parsedCl;
				}
				const total = await consumeBody(probe, signal);
				signal?.throwIfAborted();
				sizeCache.set(clean, total);
				return total;
			}
			cancelBody(probe);
			throw new Error(`Checkpoint bridge size probe failed for ${clean.slice(0, 12)}: HTTP ${probe.status}`);
		});
	}

	async function fetchSingleBoundedSlice(
		cleanDigest: string,
		offset: number,
		length: number,
		objectSizes: Map<string, number>,
		signal?: AbortSignal,
	): Promise<Uint8Array> {
		const endInclusive = offset + length - 1;
		return await withBridgeSlot(signal, async () => {
			const res = await fetchWithSignal(
				fetchFn!,
				`${profileBase}/objects/${cleanDigest}`,
				{
					method: "GET",
					headers: { range: `bytes=${offset}-${endInclusive}` },
					cache: "no-store",
					signal,
				},
				signal,
			);
			if (res.status === 404 || res.status === 403) {
				sizeCache.delete(cleanDigest);
				cancelBody(res);
				throw new Error(`Checkpoint bridge range read failed for ${cleanDigest.slice(0, 12)}: HTTP ${res.status}`);
			}
			if (res.status !== 206 && res.status !== 200) {
				cancelBody(res);
				throw new Error(`Checkpoint bridge range read failed for ${cleanDigest.slice(0, 12)}: HTTP ${res.status}`);
			}
			const expectedBytes = objectSizes.get(cleanDigest);
			let totalBytes = length;
			if (res.status === 206) {
				const cr = parseContentRange(res.headers.get("content-range"));
				if (!cr || cr.start !== offset || cr.end !== endInclusive) {
					cancelBody(res);
					throw new Error(
						`Checkpoint bridge Content-Range mismatch for ${cleanDigest.slice(0, 12)}: got ${JSON.stringify(res.headers.get("content-range"))}, expected bytes ${offset}-${endInclusive}/*`,
					);
				}
				if (expectedBytes !== undefined && cr.total !== expectedBytes) {
					sizeCache.delete(cleanDigest);
					cancelBody(res);
					throw new Error(
						`Checkpoint object ${cleanDigest.slice(0, 12)} size mismatch: got ${cr.total}, expected ${expectedBytes}`,
					);
				}
				const rawLen = res.headers.get("content-length");
				if (rawLen !== null && parseContentLength(rawLen) !== length) {
					sizeCache.delete(cleanDigest);
					cancelBody(res);
					throw new Error(
						`Checkpoint bridge HTTP 206 Content-Length mismatch for ${cleanDigest.slice(0, 12)}: got ${rawLen}, expected ${length}`,
					);
				}
				totalBytes = cr.total;
			} else {
				// HTTP 200 is only valid when the full object starting at offset 0 was requested.
				if (offset !== 0 || (expectedBytes !== undefined && length !== expectedBytes)) {
					if (offset === 0) sizeCache.delete(cleanDigest);
					cancelBody(res);
					throw new Error(
						`Checkpoint bridge returned HTTP 200 for partial range [${offset}-${endInclusive}] of ${cleanDigest.slice(0, 12)}`,
					);
				}
				const rawLen = res.headers.get("content-length");
				if (rawLen !== null && parseContentLength(rawLen) !== length) {
					sizeCache.delete(cleanDigest);
					cancelBody(res);
					throw new Error(
						`Checkpoint bridge HTTP 200 Content-Length mismatch for ${cleanDigest.slice(0, 12)}: got ${rawLen}, expected ${length}`,
					);
				}
			}
			// Pin the total across sibling slices before awaiting any response body.
			objectSizes.set(cleanDigest, totalBytes);
			// A valid range header does not guarantee that the body ends at that bound.
			const bytes = new Uint8Array(length);
			const received = await consumeBody(res, signal, (value, offset) => {
				if (value.byteLength > length - offset) {
					sizeCache.delete(cleanDigest);
					throw new Error(
						`Checkpoint bridge oversized read for ${cleanDigest.slice(0, 12)}: expected ${length} bytes`,
					);
				}
				bytes.set(value, offset);
			});
			if (received !== length) {
				sizeCache.delete(cleanDigest);
				throw new Error(
					`Checkpoint bridge short read for ${cleanDigest.slice(0, 12)}: got ${received}, expected ${length}`,
				);
			}
			signal?.throwIfAborted();
			sizeCache.set(cleanDigest, totalBytes);
			return bytes;
		});
	}

	async function runBoundedSliceTasks<T>(
		tasks: readonly T[],
		signal: AbortSignal | undefined,
		runTask: (item: T, runSignal: AbortSignal) => Promise<void>,
	): Promise<void> {
		if (tasks.length === 0) return;
		signal?.throwIfAborted();
		const failAbort = new AbortController();
		const runSignal = signal ? AbortSignal.any([signal, failAbort.signal]) : failAbort.signal;
		const firstError: { has: boolean; error: unknown } = { has: false, error: undefined };
		let cursor = 0;
		const worker = async () => {
			try {
				while (!runSignal.aborted) {
					const idx = cursor++;
					if (idx >= tasks.length) return;
					await runTask(tasks[idx]!, runSignal);
				}
			} catch (err) {
				if (!firstError.has) {
					firstError.has = true;
					firstError.error = signal?.aborted ? signal.reason : err;
				}
				if (!failAbort.signal.aborted) failAbort.abort(firstError.error);
			}
		};
		const workers = Math.min(maxConcurrency, tasks.length);
		await Promise.allSettled(Array.from({ length: workers }, () => worker()));
		if (firstError.has) throw firstError.error;
		signal?.throwIfAborted();
	}

	async function readBoundedRange(
		digest: string,
		offset: number,
		length: number,
		expectedBytes?: number,
		signal?: AbortSignal,
	): Promise<Uint8Array> {
		signal?.throwIfAborted();
		const clean = validateReadParams(digest, offset, length, expectedBytes);
		if (length === 0) return new Uint8Array(0);
		const objectSizes = new Map<string, number>();
		if (expectedBytes !== undefined) objectSizes.set(clean, expectedBytes);
		if (length <= maxRangeBytes) {
			return await fetchSingleBoundedSlice(clean, offset, length, objectSizes, signal);
		}
		const out = new Uint8Array(length);
		const chunks: Array<{ relOffset: number; len: number }> = [];
		for (let pos = 0; pos < length; pos += maxRangeBytes) {
			chunks.push({ relOffset: pos, len: Math.min(maxRangeBytes, length - pos) });
		}
		await runBoundedSliceTasks(chunks, signal, async (item, runSignal) => {
			const part = await fetchSingleBoundedSlice(clean, offset + item.relOffset, item.len, objectSizes, runSignal);
			runSignal.throwIfAborted();
			out.set(part, item.relOffset);
		});
		return out;
	}

	interface RangeSliceTask {
		reqIdx: number;
		clean: string;
		offset: number;
		length: number;
		expectedBytes?: number;
		dstOffset: number;
		direct: boolean;
	}

	interface BatchRangeWave {
		tasks: RangeSliceTask[];
		totalBytes: number;
	}

	async function fetchBatchWave(
		wave: BatchRangeWave,
		sessionId: string | undefined,
		signal?: AbortSignal,
	): Promise<Uint8Array> {
		const payload: Record<string, unknown> = {
			ranges: wave.tasks.map((t) =>
				t.expectedBytes !== undefined
					? { digest: t.clean, offset: t.offset, length: t.length, expectedBytes: t.expectedBytes }
					: { digest: t.clean, offset: t.offset, length: t.length },
			),
		};
		if (sessionId) payload.sessionId = sessionId;
		const bodyJson = JSON.stringify(payload);
		const invalidateWaveDigests = () => {
			for (const t of wave.tasks) sizeCache.delete(t.clean);
		};
		return await withBridgeSlot(signal, async () => {
			const res = await fetchWithSignal(
				fetchFn!,
				`${profileBase}/ranges`,
				{
					method: "POST",
					headers: { "content-type": "application/json" },
					body: bodyJson,
					cache: "no-store",
					signal,
				},
				signal,
			);
			const batchSupportedHeader = res.headers.get("x-uncommons-checkpoint-batch-supported") === "1";
			if (res.status === 405 || res.status === 501 || (res.status === 404 && !batchSupportedHeader)) {
				cancelBody(res);
				batchEndpointUnsupported = true;
				throw new BatchEndpointUnsupportedError();
			}
			if (res.status !== 200) {
				invalidateWaveDigests();
				cancelBody(res);
				throw new Error(`Checkpoint bridge batch range read failed: HTTP ${res.status}`);
			}
			const declaredCount = parseContentLength(res.headers.get("x-uncommons-checkpoint-batch-count"));
			if (declaredCount !== undefined && declaredCount !== wave.tasks.length) {
				invalidateWaveDigests();
				cancelBody(res);
				throw new Error(
					`Checkpoint bridge batch count mismatch: got ${declaredCount}, expected ${wave.tasks.length}`,
				);
			}
			const declaredBytes = parseContentLength(res.headers.get("x-uncommons-checkpoint-batch-bytes"));
			if (declaredBytes !== undefined && declaredBytes !== wave.totalBytes) {
				invalidateWaveDigests();
				cancelBody(res);
				throw new Error(
					`Checkpoint bridge batch byte count mismatch: got ${declaredBytes}, expected ${wave.totalBytes}`,
				);
			}
			const rawLen = res.headers.get("content-length");
			if (rawLen !== null && parseContentLength(rawLen) !== wave.totalBytes) {
				invalidateWaveDigests();
				cancelBody(res);
				throw new Error(
					`Checkpoint bridge batch Content-Length mismatch: got ${rawLen}, expected ${wave.totalBytes}`,
				);
			}
			const packed = new Uint8Array(wave.totalBytes);
			const received = await consumeBody(res, signal, (value, offset) => {
				if (value.byteLength > wave.totalBytes - offset) {
					invalidateWaveDigests();
					throw new Error(
						`Checkpoint bridge batch oversized read: expected ${wave.totalBytes} bytes`,
					);
				}
				packed.set(value, offset);
			});
			if (received !== wave.totalBytes) {
				invalidateWaveDigests();
				throw new Error(
					`Checkpoint bridge batch short read: got ${received}, expected ${wave.totalBytes}`,
				);
			}
			signal?.throwIfAborted();
			return packed;
		});
	}

	async function readRangesInternal(
		requests: readonly ChunkByteRangeRequest[],
		reqOpts?: { signal?: AbortSignal; sessionId?: string; onUsedBatch?: () => void },
	): Promise<Uint8Array[]> {
		const signal = reqOpts?.signal;
		signal?.throwIfAborted();
		if (requests.length === 0) return [];
		// Pre-validate every entry before issuing any HTTP requests.
		const expectedByDigest = new Map<string, number>();
		const validated = new Array<{ clean: string; offset: number; length: number; expectedBytes?: number }>(requests.length);
		for (let i = 0; i < requests.length; i++) {
			const r = requests[i]!;
			const clean = validateReadParams(r.digest, r.offset, r.length, r.expectedBytes);
			if (r.expectedBytes !== undefined) {
				const prev = expectedByDigest.get(clean);
				if (prev !== undefined && prev !== r.expectedBytes) {
					throw new RangeError(`Conflicting expectedBytes for ${clean}: ${prev} vs ${r.expectedBytes}`);
				}
				expectedByDigest.set(clean, r.expectedBytes);
			}
			validated[i] = { clean, offset: r.offset, length: r.length, expectedBytes: r.expectedBytes };
		}
		for (let i = 0; i < validated.length; i++) {
			const v = validated[i]!;
			// A later request can supply the size for an earlier slice of the same object.
			if (v.expectedBytes === undefined) {
				v.expectedBytes = expectedByDigest.get(v.clean);
				validateReadParams(v.clean, v.offset, v.length, v.expectedBytes);
			}
		}

		const buildSliceTasks = (sliceCap: number): { results: Uint8Array[]; tasks: RangeSliceTask[] } => {
			const results = new Array<Uint8Array>(requests.length);
			const tasks: RangeSliceTask[] = [];
			for (let i = 0; i < validated.length; i++) {
				const v = validated[i]!;
				if (v.length === 0) {
					results[i] = new Uint8Array(0);
					continue;
				}
				if (v.length <= sliceCap) {
					tasks.push({
						reqIdx: i,
						clean: v.clean,
						offset: v.offset,
						length: v.length,
						expectedBytes: v.expectedBytes,
						dstOffset: 0,
						direct: true,
					});
				} else {
					results[i] = new Uint8Array(v.length);
					for (let pos = 0; pos < v.length; pos += sliceCap) {
						tasks.push({
							reqIdx: i,
							clean: v.clean,
							offset: v.offset + pos,
							length: Math.min(sliceCap, v.length - pos),
							expectedBytes: v.expectedBytes,
							dstOffset: pos,
							direct: false,
						});
					}
				}
			}
			return { results, tasks };
		};

		if (!batchEndpointUnsupported) {
			const batchSliceCap = Math.min(maxRangeBytes, maxBatchBytes);
			const { results, tasks } = buildSliceTasks(batchSliceCap);
			if (tasks.length === 0) return results;

			const waves: BatchRangeWave[] = [];
			let curTasks: RangeSliceTask[] = [];
			let curBytes = 0;
			for (const task of tasks) {
				if (
					curTasks.length > 0 &&
					(curTasks.length >= maxBatchRanges || curBytes + task.length > maxBatchBytes)
				) {
					waves.push({ tasks: curTasks, totalBytes: curBytes });
					curTasks = [];
					curBytes = 0;
				}
				curTasks.push(task);
				curBytes += task.length;
			}
			if (curTasks.length > 0) {
				waves.push({ tasks: curTasks, totalBytes: curBytes });
			}

			reqOpts?.onUsedBatch?.();
			try {
				await runBoundedSliceTasks(waves, signal, async (wave, runSignal) => {
					const packed = await fetchBatchWave(wave, reqOpts?.sessionId, runSignal);
					runSignal.throwIfAborted();
					let pos = 0;
					for (const task of wave.tasks) {
						const slice = packed.subarray(pos, pos + task.length);
						pos += task.length;
						if (task.direct) {
							results[task.reqIdx] = slice;
						} else {
							results[task.reqIdx]!.set(slice, task.dstOffset);
						}
					}
				});
				return results;
			} catch (err) {
				if (signal?.aborted) throw signal.reason;
				if (!(err instanceof BatchEndpointUnsupportedError)) throw err;
				// Older host bridge without `/ranges`: seamlessly fall back to single-range GET below.
			}
		}

		const { results, tasks } = buildSliceTasks(maxRangeBytes);
		await runBoundedSliceTasks(tasks, signal, async (task, runSignal) => {
			const part = await fetchSingleBoundedSlice(task.clean, task.offset, task.length, expectedByDigest, runSignal);
			runSignal.throwIfAborted();
			if (task.direct) {
				results[task.reqIdx] = part;
			} else {
				results[task.reqIdx]!.set(part, task.dstOffset);
			}
		});
		return results;
	}

	async function readRanges(
		requests: readonly ChunkByteRangeRequest[],
		reqOpts?: { signal?: AbortSignal },
	): Promise<Uint8Array[]> {
		return await readRangesInternal(requests, reqOpts);
	}

	const storage: ChunkStorage = {
		manifestIdentity,
		async size(digest: string, signal?: AbortSignal): Promise<number | undefined> {
			return await statObject(digest, signal);
		},
		async read(digest: string, signal?: AbortSignal): Promise<Uint8Array> {
			const clean = assertDigest(digest);
			const total = await statObject(clean, signal);
			if (total === undefined) {
				throw new Error(`Checkpoint object ${clean.slice(0, 12)} is not cached on host.`);
			}
			return await readBoundedRange(clean, 0, total, total, signal);
		},
		async readRange(
			digest: string,
			expectedBytes: number,
			offset: number,
			length: number,
			reqOpts?: { signal?: AbortSignal },
		): Promise<Uint8Array> {
			return await readBoundedRange(digest, offset, length, expectedBytes, reqOpts?.signal);
		},
		async readSlice(digest: string, offset: number, length: number, signal?: AbortSignal): Promise<Uint8Array> {
			return await readBoundedRange(digest, offset, length, undefined, signal);
		},
		readRanges,
		openBulkReader(): ChunkBulkReader {
			let closed = false;
			let usedBatch = false;
			const sessionId = `br_${++bulkReaderSeq}_${Math.random().toString(36).slice(2, 10)}`;
			const closeAbort = new AbortController();
			const readerClosedError = () => makeAbortError("Checkpoint bridge bulk reader closed");
			const markUsedBatch = () => {
				usedBatch = true;
			};
			return {
				readRange(digest, expectedBytes, offset, length, reqOpts) {
					if (closed) return Promise.reject(readerClosedError());
					const sig = combineSignals(reqOpts?.signal, closeAbort.signal);
					if (!batchEndpointUnsupported && length > 0 && length <= maxBatchBytes) {
						return readRangesInternal(
							[{ digest, expectedBytes, offset, length }],
							{ ...(sig ? { signal: sig } : {}), sessionId, onUsedBatch: markUsedBatch },
						).then((arr) => arr[0]!);
					}
					return readBoundedRange(digest, offset, length, expectedBytes, sig);
				},
				readRanges(reqs, reqOpts) {
					if (closed) return Promise.reject(readerClosedError());
					const sig = combineSignals(reqOpts?.signal, closeAbort.signal);
					return readRangesInternal(reqs, {
						...(sig ? { signal: sig } : {}),
						sessionId,
						onUsedBatch: markUsedBatch,
					});
				},
				close() {
					if (closed) return;
					closed = true;
					if (!closeAbort.signal.aborted) closeAbort.abort(readerClosedError());
					if (usedBatch && !batchEndpointUnsupported) {
						void Promise.resolve()
							.then(() =>
								fetchFn!(`${profileBase}/ranges/release`, {
									method: "POST",
									headers: { "content-type": "application/json" },
									body: JSON.stringify({ sessionId }),
									cache: "no-store",
								}),
							)
							.then((res) => {
								cancelBody(res);
							})
							.catch(() => {
								// Best-effort host handle release; idle reaper guarantees cleanup too.
							});
					}
				},
			};
		},
		async readManifest({ signal, onProgress } = {}): Promise<Uint8Array | undefined> {
			return await withBridgeSlot(signal, async () => {
				const res = await fetchWithSignal(
					fetchFn!,
					`${profileBase}/manifest.json`,
					{
						method: "GET",
						cache: "no-store",
						signal,
					},
					signal,
				);
				if (res.status === 404) {
					cancelBody(res);
					return undefined;
				}
				if (!res.ok) {
					cancelBody(res);
					throw new Error(`Checkpoint bridge manifest fetch failed: HTTP ${res.status}`);
				}
				const declaredLen = parseContentLength(res.headers.get("content-length"));
				if (declaredLen !== undefined && declaredLen > MAX_MANIFEST_BYTES) {
					cancelBody(res);
					throw new Error(`Stored manifest exceeded ${MAX_MANIFEST_BYTES} bytes`);
				}
				let bytes = new Uint8Array(0);
				const size = await consumeBody(res, signal, (chunk, offset) => {
					if (!chunk.byteLength) return;
					const end = offset + chunk.byteLength;
					if (end > MAX_MANIFEST_BYTES) {
						throw new Error(`Stored manifest exceeded ${MAX_MANIFEST_BYTES} bytes`);
					}
					if (end > bytes.length) {
						const grown = new Uint8Array(Math.min(MAX_MANIFEST_BYTES, Math.max(end, bytes.length * 2, 4096)));
						grown.set(bytes);
						bytes = grown;
					}
					bytes.set(chunk, offset);
					onProgress?.();
				});
				return bytes.subarray(0, size);
			});
		},
		async write(): Promise<void> {
			throw new Error("Host checkpoint bridge storage is strictly read-only.");
		},
	};
	return storage;
}

/**
 * Convenience helper: probe the host checkpoint bridge and open a ready-to-use read-only `ChunkStorage`
 * for the requested profile (or null if the bridge is unavailable or the profile has zero cached objects).
 */
export async function openReadOnlyHostCheckpointStorage(
	profile: string,
	opts: HostCheckpointBridgeOptions & { requireComplete?: boolean; signal?: AbortSignal } = {},
): Promise<{
	storage: ChunkStorage;
	profileInfo: HostCheckpointProfileEntry;
	summary: HostCheckpointProfilesSummary;
} | null> {
	opts.signal?.throwIfAborted();
	const safeProfile = assertPathSegment("profile", profile);
	const requestedModelId = opts.modelId !== undefined ? assertPathSegment("modelId", opts.modelId) : undefined;
	const summary = await probeHostCheckpointProfiles({
		baseUrl: opts.baseUrl,
		fetch: opts.fetch,
		signal: opts.signal,
	});
	if (!summary) return null;
	if (requestedModelId !== undefined && summary.modelId !== requestedModelId) return null;
	const profileInfo = summary.profiles.find((p) => p?.profile === safeProfile);
	if (!profileInfo) return null;
	if (opts.requireComplete && profileInfo.complete !== true) return null;
	if (!Number.isSafeInteger(profileInfo.cachedObjects) || profileInfo.cachedObjects < 1) return null;
	const bridgeMaxRange =
		typeof summary.maxRangeBytes === "number" && Number.isFinite(summary.maxRangeBytes) && summary.maxRangeBytes >= 1
			? Math.floor(summary.maxRangeBytes)
			: DEFAULT_CHECKPOINT_MAX_RANGE_BYTES;
	const bridgeMaxConc =
		typeof summary.maxConcurrency === "number" && Number.isFinite(summary.maxConcurrency) && summary.maxConcurrency >= 1
			? Math.floor(summary.maxConcurrency)
			: DEFAULT_CHECKPOINT_MAX_CONCURRENCY;
	const bridgeMaxBatchRanges =
		typeof summary.maxBatchRanges === "number" && Number.isFinite(summary.maxBatchRanges) && summary.maxBatchRanges >= 1
			? Math.floor(summary.maxBatchRanges)
			: DEFAULT_CHECKPOINT_MAX_BATCH_RANGES;
	const bridgeMaxBatchBytes =
		typeof summary.maxBatchBytes === "number" && Number.isFinite(summary.maxBatchBytes) && summary.maxBatchBytes >= 1
			? Math.floor(summary.maxBatchBytes)
			: DEFAULT_CHECKPOINT_MAX_BATCH_BYTES;
	const requestedMaxRange =
		opts.maxRangeBytes !== undefined
			? parsePositiveIntOption("maxRangeBytes", opts.maxRangeBytes, bridgeMaxRange)
			: bridgeMaxRange;
	const requestedMaxConc =
		opts.maxConcurrency !== undefined
			? parsePositiveIntOption("maxConcurrency", opts.maxConcurrency, bridgeMaxConc)
			: bridgeMaxConc;
	const requestedMaxBatchRanges =
		opts.maxBatchRanges !== undefined
			? parsePositiveIntOption("maxBatchRanges", opts.maxBatchRanges, bridgeMaxBatchRanges)
			: bridgeMaxBatchRanges;
	const requestedMaxBatchBytes =
		opts.maxBatchBytes !== undefined
			? parsePositiveIntOption("maxBatchBytes", opts.maxBatchBytes, bridgeMaxBatchBytes)
			: bridgeMaxBatchBytes;
	const batchTransport = opts.batchTransport !== undefined ? opts.batchTransport : summary.batchRanges !== false;
	const storage = createReadOnlyCheckpointBridgeStorage(safeProfile, {
		...opts,
		modelId: summary.modelId,
		maxRangeBytes: Math.min(requestedMaxRange, bridgeMaxRange),
		maxConcurrency: Math.min(requestedMaxConc, bridgeMaxConc),
		batchTransport,
		maxBatchRanges: Math.min(requestedMaxBatchRanges, bridgeMaxBatchRanges),
		maxBatchBytes: Math.min(requestedMaxBatchBytes, bridgeMaxBatchBytes),
	});
	return { storage, profileInfo, summary };
}

/**
 * Probe the host checkpoint bridge for explicitly mounted, verified immutable checkpoint packs
 * (`GET /__uncommons_checkpoint/v1/packs`; #21067). Never lists unmounted packs or unrelated origin files.
 */
export async function probeHostMountedCheckpointPacks(
	opts: Pick<HostCheckpointBridgeOptions, "baseUrl" | "fetch"> & { signal?: AbortSignal } = {},
): Promise<HostMountedCheckpointPacksSummary | null> {
	opts.signal?.throwIfAborted();
	const fetchFn = opts.fetch ?? (typeof fetch === "function" ? fetch : undefined);
	if (!fetchFn) return null;
	const base = normalizeBaseUrl(opts.baseUrl);
	try {
		const res = await fetchWithSignal(
			fetchFn,
			`${base}/packs`,
			{
				method: "GET",
				cache: "no-store",
				signal: opts.signal,
			},
			opts.signal,
		);
		if (!res.ok) {
			cancelBody(res);
			return null;
		}
		const declaredLen = parseContentLength(res.headers.get("content-length"));
		if (declaredLen !== undefined && declaredLen > MAX_PROFILES_SUMMARY_BYTES) {
			cancelBody(res);
			return null;
		}
		const raw = new Uint8Array(await res.arrayBuffer());
		if (raw.byteLength === 0 || raw.byteLength > MAX_PROFILES_SUMMARY_BYTES) return null;
		const parsed = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(raw)) as Partial<HostMountedCheckpointPacksSummary> | null;
		if (!parsed || typeof parsed !== "object" || parsed.version !== 1 || parsed.readOnly !== true || !Array.isArray(parsed.packs)) {
			return null;
		}
		return parsed as HostMountedCheckpointPacksSummary;
	} catch (err) {
		if (opts.signal?.aborted) throw opts.signal.reason;
		if (isAbortError(err)) throw err;
		return null;
	}
}

/**
 * Open an explicitly mounted, locally verified `model_component` or `quantized_model` checkpoint pack
 * by immutable identity (`packId` + `manifestSha256`) over `/__uncommons_checkpoint/v1/packs/` (#21067).
 * Verifies the manifest schema, `pack_kind`, and canonical SHA-256 client-side, then exposes both
 * standard read-only `ChunkStorage` and path-indexed `readFileRange()` spanning authorized shards.
 * Returns `null` if the pack is not mounted (404); throws on manifest integrity/SHA mismatch or non-200 errors.
 */
export async function openReadOnlyMountedCheckpointPack(
	opts: Omit<HostCheckpointBridgeOptions, "modelId"> & {
		packId: string;
		manifestSha256: string;
		signal?: AbortSignal;
	},
): Promise<MountedCheckpointPackHandle | null> {
	opts.signal?.throwIfAborted();
	const cleanPackId = String(opts.packId || "").trim();
	if (!PACK_ID_RE.test(cleanPackId)) {
		throw new Error(`Invalid checkpoint pack id: "${opts.packId}"`);
	}
	const cleanManifestSha = assertDigest(opts.manifestSha256);
	const storage = createReadOnlyMountedCheckpointPackStorage(cleanPackId, cleanManifestSha, {
		baseUrl: opts.baseUrl,
		fetch: opts.fetch,
		maxRangeBytes: opts.maxRangeBytes,
		maxConcurrency: opts.maxConcurrency,
		batchTransport: opts.batchTransport,
		maxBatchRanges: opts.maxBatchRanges,
		maxBatchBytes: opts.maxBatchBytes,
	});
	const rawManifestBytes = await storage.readManifest?.({ signal: opts.signal });
	if (!rawManifestBytes) return null;
	const decoded = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(rawManifestBytes)) as Record<string, unknown>;
	const manifest = validateCheckpointPackManifestV1(decoded);
	if (!ALLOWED_MOUNTED_PACK_KINDS.has(manifest.pack_kind)) {
		throw new Error(`Checkpoint pack ${cleanPackId} kind "${manifest.pack_kind}" is not allowed on preview mounts.`);
	}
	const computedSha = await computeCheckpointPackDigest(manifest);
	if (computedSha !== cleanManifestSha) {
		throw new Error(
			`Mounted checkpoint pack ${cleanPackId} manifest SHA-256 mismatch: got ${computedSha.slice(0, 12)}, expected ${cleanManifestSha.slice(0, 12)}`,
		);
	}
	const filesByPath = new Map<string, CheckpointPackFileEntry>();
	for (const f of manifest.files) {
		filesByPath.set(f.path, f);
	}
	return {
		packId: cleanPackId,
		manifestSha256: cleanManifestSha,
		manifest,
		files: manifest.files,
		storage,
		getFile(filePath: string): CheckpointPackFileEntry | undefined {
			return filesByPath.get(filePath);
		},
		async readFileRange(filePath: string, offset: number, length: number, signal?: AbortSignal): Promise<Uint8Array> {
			const entry = filesByPath.get(filePath);
			if (!entry) {
				throw new Error(`File "${filePath}" is not authorized in checkpoint pack ${cleanPackId}.`);
			}
			if (typeof storage.readRange !== "function") {
				throw new Error("Checkpoint bridge storage does not support readRange().");
			}
			return await storage.readRange(entry.sha256, entry.bytes, offset, length, signal ? { signal } : undefined);
		},
	};
}

function extractLocalAttachmentDeclaredObjects(
	raw: unknown,
): { format: HostLocalCheckpointAttachmentFormat; objects: LocalCheckpointAttachmentDeclaredObject[] } {
	if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
		throw new Error("Local checkpoint manifest must be a JSON object.");
	}
	const m = raw as Record<string, unknown>;
	const byDigest = new Map<string, number>();
	const ordered: LocalCheckpointAttachmentDeclaredObject[] = [];
	const pushObj = (shaRaw: unknown, bytesRaw: unknown, allowZero: boolean, label: string) => {
		const sha = typeof shaRaw === "string" ? shaRaw.trim().toLowerCase() : "";
		if (!HEX64.test(sha)) {
			throw new Error(`Invalid sha256 in local checkpoint manifest (${label}).`);
		}
		if (typeof bytesRaw !== "number" || !Number.isSafeInteger(bytesRaw) || bytesRaw < (allowZero ? 0 : 1)) {
			throw new Error(`Invalid bytes in local checkpoint manifest (${label}).`);
		}
		const prev = byDigest.get(sha);
		if (prev !== undefined) {
			if (prev !== bytesRaw) {
				throw new Error(`Conflicting byte length for ${sha.slice(0, 12)} in local checkpoint manifest.`);
			}
			return;
		}
		byDigest.set(sha, bytesRaw);
		ordered.push({ sha256: sha, bytes: bytesRaw });
	};

	if (m.schema_version === 1 && typeof m.pack_kind === "string" && Array.isArray(m.files)) {
		for (let i = 0; i < m.files.length; i++) {
			const f = m.files[i] as Record<string, unknown>;
			if (!f || typeof f !== "object") throw new Error(`Invalid files[${i}] in local checkpoint manifest.`);
			pushObj(f.sha256, f.bytes, false, `files[${i}]`);
		}
		if (ordered.length === 0) throw new Error("Local checkpoint manifest declared zero files.");
		return { format: "checkpoint_pack_v1", objects: ordered };
	}

	if (
		m.schemaVersion === 1 &&
		m.files &&
		typeof m.files === "object" &&
		!Array.isArray(m.files) &&
		Array.isArray(m.shards)
	) {
		for (const [k, v] of Object.entries(m.files as Record<string, unknown>)) {
			const f = v as Record<string, unknown>;
			if (!f || typeof f !== "object") throw new Error(`Invalid files.${k} in local checkpoint manifest.`);
			pushObj(f.sha256, f.bytes, true, `files.${k}`);
		}
		for (let i = 0; i < m.shards.length; i++) {
			const s = m.shards[i] as Record<string, unknown>;
			if (!s || typeof s !== "object") throw new Error(`Invalid shards[${i}] in local checkpoint manifest.`);
			pushObj(s.sha256, s.bytes, false, `shards[${i}]`);
		}
		if (ordered.length === 0) throw new Error("Local checkpoint manifest declared zero objects.");
		return { format: "pack_manifest_v1", objects: ordered };
	}

	const visit = (node: unknown, label: string, depth: number) => {
		if (!node || typeof node !== "object") return;
		if (Array.isArray(node)) {
			if (depth > 2) return;
			for (let i = 0; i < node.length; i++) visit(node[i], `${label}[${i}]`, depth + 1);
			return;
		}
		const rec = node as Record<string, unknown>;
		if (("sha256" in rec && rec.sha256 !== undefined) || ("bytes" in rec && rec.bytes !== undefined)) {
			pushObj(rec.sha256, rec.bytes, false, label);
			return;
		}
		if (depth >= 2) return;
		for (const [k, v] of Object.entries(rec)) {
			if (v && typeof v === "object") visit(v, label ? `${label}.${k}` : k, depth + 1);
		}
	};
	for (const [k, v] of Object.entries(m)) {
		if (v && typeof v === "object") visit(v, k, 1);
	}
	if (ordered.length === 0) {
		throw new Error("Local checkpoint manifest declared no verifiable { bytes, sha256 } objects.");
	}
	return { format: "pinned_object_manifest", objects: ordered };
}

/**
 * Probe the host checkpoint bridge for active ephemeral local-file attachments visible to this run
 * (`GET /__uncommons_checkpoint/v1/local`; #28188). Returns only opaque attachment metadata (zero paths/filenames).
 */
export async function probeHostLocalCheckpointAttachments(
	opts: Pick<HostCheckpointBridgeOptions, "baseUrl" | "fetch"> & { signal?: AbortSignal } = {},
): Promise<HostLocalCheckpointAttachmentsSummary | null> {
	opts.signal?.throwIfAborted();
	const fetchFn = opts.fetch ?? (typeof fetch === "function" ? fetch : undefined);
	if (!fetchFn) return null;
	const base = normalizeBaseUrl(opts.baseUrl);
	try {
		const res = await fetchWithSignal(
			fetchFn,
			`${base}/local`,
			{
				method: "GET",
				cache: "no-store",
				signal: opts.signal,
			},
			opts.signal,
		);
		if (!res.ok) {
			cancelBody(res);
			return null;
		}
		const declaredLen = parseContentLength(res.headers.get("content-length"));
		if (declaredLen !== undefined && declaredLen > MAX_PROFILES_SUMMARY_BYTES) {
			cancelBody(res);
			return null;
		}
		const raw = new Uint8Array(await res.arrayBuffer());
		if (raw.byteLength === 0 || raw.byteLength > MAX_PROFILES_SUMMARY_BYTES) return null;
		const parsed = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(raw)) as Partial<HostLocalCheckpointAttachmentsSummary> | null;
		if (
			!parsed ||
			typeof parsed !== "object" ||
			parsed.version !== 1 ||
			parsed.readOnly !== true ||
			!Array.isArray(parsed.attachments)
		) {
			return null;
		}
		return parsed as HostLocalCheckpointAttachmentsSummary;
	} catch (err) {
		if (opts.signal?.aborted) throw opts.signal.reason;
		if (isAbortError(err)) throw err;
		return null;
	}
}

/**
 * Create a read-only `ChunkStorage` targeting an active ephemeral local-file attachment at
 * `/__uncommons_checkpoint/v1/local/<attachmentId>/<manifestSha256>/` (#28188).
 */
export function createReadOnlyLocalCheckpointAttachmentStorage(
	attachmentId: string,
	manifestSha256: string,
	opts: Omit<HostCheckpointBridgeOptions, "modelId"> = {},
): ChunkStorage {
	const cleanAttachmentId = String(attachmentId || "").trim();
	if (!LOCAL_ATTACHMENT_ID_RE.test(cleanAttachmentId)) {
		throw new Error(`Invalid local checkpoint attachment id: "${attachmentId}"`);
	}
	const cleanManifestSha = assertDigest(manifestSha256);
	const base = normalizeBaseUrl(opts.baseUrl);
	return createReadOnlyBridgeStorageAtBase(
		`${base}/local/${cleanAttachmentId}/${cleanManifestSha}`,
		{ modelId: `local:${cleanAttachmentId}`, profile: cleanManifestSha },
		opts,
	);
}

/**
 * Open an owner-attached ephemeral local-file checkpoint source for one browser run by pinned
 * `manifestSha256` over `/__uncommons_checkpoint/v1/local/` (#28188).
 *
 * - Re-verifies the pinned manifest SHA-256 client-side before trusting any object declarations.
 * - Exposes ONLY declared objects by digest (read-only `ChunkStorage`, `readObject`, `readObjectRange`),
 *   preserving the exact `AbortSignal` cancellation path with zero paths, directory handles, or uploads.
 * - Returns `null` if no attachment matching `manifestSha256` is currently active for this run.
 */
export async function openReadOnlyLocalCheckpointAttachment(
	opts: Omit<HostCheckpointBridgeOptions, "modelId"> & {
		manifestSha256: string;
		attachmentId?: string;
		signal?: AbortSignal;
	},
): Promise<LocalCheckpointAttachmentHandle | null> {
	opts.signal?.throwIfAborted();
	const cleanManifestSha = assertDigest(opts.manifestSha256);
	const base = normalizeBaseUrl(opts.baseUrl);
	let cleanAttachmentId = typeof opts.attachmentId === "string" ? opts.attachmentId.trim() : "";

	if (cleanAttachmentId) {
		if (!LOCAL_ATTACHMENT_ID_RE.test(cleanAttachmentId)) {
			throw new Error(`Invalid local checkpoint attachment id: "${opts.attachmentId}"`);
		}
	} else {
		const summary = await probeHostLocalCheckpointAttachments({
			baseUrl: opts.baseUrl,
			fetch: opts.fetch,
			signal: opts.signal,
		});
		const match = summary?.attachments.find(
			(a) => a.manifestSha256.toLowerCase() === cleanManifestSha && LOCAL_ATTACHMENT_ID_RE.test(a.attachmentId),
		);
		if (!match) return null;
		cleanAttachmentId = match.attachmentId;
	}

	const storage = createReadOnlyLocalCheckpointAttachmentStorage(cleanAttachmentId, cleanManifestSha, {
		baseUrl: opts.baseUrl,
		fetch: opts.fetch,
		maxRangeBytes: opts.maxRangeBytes,
		maxConcurrency: opts.maxConcurrency,
		batchTransport: opts.batchTransport,
		maxBatchRanges: opts.maxBatchRanges,
		maxBatchBytes: opts.maxBatchBytes,
	});
	const rawManifestBytes = await storage.readManifest?.({ signal: opts.signal });
	if (!rawManifestBytes) return null;
	opts.signal?.throwIfAborted();

	const rawSha = await sha256Hex(rawManifestBytes);
	const parsed = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(rawManifestBytes)) as Record<string, unknown>;
	if (rawSha !== cleanManifestSha) {
		const isPackV1 =
			parsed &&
			typeof parsed === "object" &&
			!Array.isArray(parsed) &&
			parsed.schema_version === 1 &&
			typeof parsed.pack_kind === "string" &&
			Array.isArray(parsed.files);
		let canonicalMatched = false;
		if (isPackV1) {
			const enc = new TextEncoder();
			const compactSha = await sha256Hex(enc.encode(JSON.stringify(parsed)));
			const canonSha = await sha256Hex(enc.encode(canonicalJsonStringify(parsed)));
			canonicalMatched = compactSha === cleanManifestSha || canonSha === cleanManifestSha;
		}
		if (!canonicalMatched) {
			throw new Error(
				`Local checkpoint attachment ${cleanAttachmentId} manifest SHA-256 mismatch: got ${rawSha.slice(0, 12)}, expected ${cleanManifestSha.slice(0, 12)}.`,
			);
		}
	}

	const extracted = extractLocalAttachmentDeclaredObjects(parsed);
	const bytesByDigest = new Map<string, number>();
	for (const obj of extracted.objects) {
		bytesByDigest.set(obj.sha256, obj.bytes);
	}
	const bridgeBaseUrl = `${base}/local/${cleanAttachmentId}/${cleanManifestSha}`;

	return {
		attachmentId: cleanAttachmentId,
		manifestSha256: cleanManifestSha,
		format: extracted.format,
		bridgeBaseUrl,
		manifestBytes: rawManifestBytes.slice(),
		manifest: parsed,
		objects: Object.freeze(extracted.objects.map((o) => Object.freeze({ ...o }))),
		storage,
		getObjectBytes(digest: string): number | undefined {
			const clean = String(digest || "").trim().toLowerCase();
			return HEX64.test(clean) ? bytesByDigest.get(clean) : undefined;
		},
		async readObject(
			digest: string,
			readOpts?: { signal?: AbortSignal; verifySha256?: boolean },
		): Promise<Uint8Array> {
			readOpts?.signal?.throwIfAborted();
			const clean = assertDigest(digest);
			const expectedBytes = bytesByDigest.get(clean);
			if (expectedBytes === undefined) {
				throw new Error(`Object ${clean.slice(0, 12)} is not declared in local checkpoint manifest ${cleanManifestSha.slice(0, 12)}.`);
			}
			if (typeof storage.readRange !== "function") {
				throw new Error("Checkpoint bridge storage does not support readRange().");
			}
			const data = await storage.readRange(
				clean,
				expectedBytes,
				0,
				expectedBytes,
				readOpts?.signal ? { signal: readOpts.signal } : undefined,
			);
			readOpts?.signal?.throwIfAborted();
			if (data.byteLength !== expectedBytes) {
				throw new Error(
					`Local checkpoint object ${clean.slice(0, 12)} length mismatch: got ${data.byteLength}, expected ${expectedBytes}.`,
				);
			}
			if (readOpts?.verifySha256 !== false) {
				const actualSha = await sha256Hex(data);
				readOpts?.signal?.throwIfAborted();
				if (actualSha !== clean) {
					throw new Error(
						`Local checkpoint object ${clean.slice(0, 12)} SHA-256 mismatch: got ${actualSha.slice(0, 12)}.`,
					);
				}
			}
			return data;
		},
		async readObjectRange(
			digest: string,
			offset: number,
			length: number,
			signal?: AbortSignal,
		): Promise<Uint8Array> {
			signal?.throwIfAborted();
			const clean = assertDigest(digest);
			const expectedBytes = bytesByDigest.get(clean);
			if (expectedBytes === undefined) {
				throw new Error(`Object ${clean.slice(0, 12)} is not declared in local checkpoint manifest ${cleanManifestSha.slice(0, 12)}.`);
			}
			if (typeof storage.readRange !== "function") {
				throw new Error("Checkpoint bridge storage does not support readRange().");
			}
			return await storage.readRange(clean, expectedBytes, offset, length, signal ? { signal } : undefined);
		},
	};
}
