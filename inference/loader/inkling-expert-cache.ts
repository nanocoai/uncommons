// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Track B (2b.2) — Hard <= 9.5 GiB Hot/Cold GPU Expert Cache + Dedicated Worker
// FileSystemSyncAccessHandle OPFS Cold-Expert Store & DSpark Lookahead Prefetcher
// ================================================================================
// Purely additive module in `inference/loader/` (zero edits to Track A engines).
//
// Architecture:
//   1. Hard Budget Enforcement (<= 9.5 GiB accounted GPUBuffer ceiling):
//      Pre-allocates fixed-size 256B-aligned GPU expert slabs + a GPU slot-indirection
//      table (`SlotTable[layer * numExperts + expertId] -> slotIdx | 0xffffffff`).
//      Validates `fixedResidentBytes + poolAllocatedBytes <= maxTotalGpuBytes <= 9.5 GiB`
//      fail-closed BEFORE allocating any GPU buffer. Steady-state eviction + reload
//      overwrites evicted slot slices via `device.queue.writeBuffer` with ZERO transient
//      GPUBuffer allocations (`peakAccountedGpuBufferBytes === accountedGpuBufferBytes`).
//   2. Active-Lease Pinning & Configurable Eviction ("hybrid" | "lfu" | "lru"):
//      `acquireExperts(layer, expertIds)` pins every active slot until `lease.release()`
//      (so concurrent prefetches never evict an in-flight GPU step's experts) and returns
//      exact `{ buffer, offset, size }` slab bindings plus GPU slot indices.
//   3. Real Dedicated Worker `FileSystemSyncAccessHandle` OPFS Cold Store & Lookahead:
//      Runs synchronous OPFS reads (`syncHandle.read(buf, { at: offset })`) off the main
//      thread inside an isolated Dedicated Worker, returning zero-copy transferred
//      ArrayBuffers. `prefetchLookahead()` deduplicates against resident and in-flight
//      experts, enforces a strict `maxInFlightPrefetches` bound, and coalesces overlapping
//      `acquireExperts()` calls so cold experts are never double-read from OPFS.

export const INKLING_EXPERT_CACHE_HARD_CEILING_BYTES = Math.floor(9.5 * 1024 * 1024 * 1024); // 10,200,547,328 B (9.5 GiB)

/** Exact Inkling 2 Mini @ fcd43a4 single-expert payload sizes (H=2304, I=1152, E=128, L=24). */
export const INKLING_NVFP4_EXPERT_BYTES = 2304 * 1152 + 2304 * 144 + 2304 * 576 + 2304 * 72; // 4,478,976 B (~4.48 MB)
export const INKLING_MXFP8_EXPERT_BYTES = 2304 * 2304 + 2304 * 72 + 2304 * 1152 + 2304 * 36; // 8,211,456 B (~8.21 MB)
export const INKLING_Q3_EXPERT_BYTES = Math.ceil((2304 * 2304 * 3.25) / 8) + Math.ceil((2304 * 1152 * 3.25) / 8); // 3,234,816 B (~3.23 MB)
export const INKLING_COLD_SLOT_SENTINEL = 0xffffffff;

const ALIGN_256 = 256;
const align256 = (bytes: number): number => Math.max(ALIGN_256, Math.ceil(bytes / ALIGN_256) * ALIGN_256);

export type ExpertEvictionPolicy = "hybrid" | "lfu" | "lru";

export interface Inkling16GbBudgetPlan {
	format: "nvfp4" | "q3";
	ceilingBytes: number;
	fixedResidentBytes: number;
	kv35Bytes32k: number;
	expertSlotStrideBytes: number;
	maxHotExperts: number;
	totalExperts: number;
	hotResidencyFraction: number;
	expertPoolBytes: number;
	accountedTotalBytes: number;
	opfsColdStoreBytes: number;
}

/**
 * Plan uniform expert payload slots under the hard <= 9.5 GiB accounted GPUBuffer ceiling
 * at published geometry (24 x 128 experts). Fixed non-expert residency is a caller estimate.
 * Native MXFP8 layers need larger payloads or a separate pool counted in fixed residency.
 */
export function planInkling16GbExpertBudget(opts: {
	format?: "nvfp4" | "q3";
	ceilingBytes?: number;
	fixedNonExpertBytes?: number;
	kv35Bytes?: number;
	totalExperts?: number;
} = {}): Inkling16GbBudgetPlan {
	const format = opts.format ?? "nvfp4";
	if (format !== "nvfp4" && format !== "q3") {
		throw new RangeError(`Unknown expert budget format "${String(format)}"`);
	}
	const ceilingBytes = opts.ceilingBytes ?? INKLING_EXPERT_CACHE_HARD_CEILING_BYTES;
	if (!Number.isSafeInteger(ceilingBytes) || ceilingBytes < ALIGN_256 || ceilingBytes > INKLING_EXPERT_CACHE_HARD_CEILING_BYTES) {
		throw new RangeError(
			`ceilingBytes (${ceilingBytes}) must be in [${ALIGN_256}, ${INKLING_EXPERT_CACHE_HARD_CEILING_BYTES}]`,
		);
	}
	// Default fixed non-expert residency for published Inkling 2 Mini with Q4 dense + BF16 embed (~1.94 GB)
	// + 3.5-bit Hadamard KV at 32K (8 global + 40 sliding = 271.6 MB) + ~128 MiB scratch/norms.
	const kv35Bytes32k = opts.kv35Bytes ?? (8 * 32768 + 40 * 1024) * 8 * 112; // 271,581,184 B
	const fixedNonExpert = opts.fixedNonExpertBytes ?? 1_940_000_000 + 134_217_728;
	if (!Number.isSafeInteger(kv35Bytes32k) || kv35Bytes32k < 0) {
		throw new RangeError(`Invalid kv35Bytes: ${kv35Bytes32k}`);
	}
	if (!Number.isSafeInteger(fixedNonExpert) || fixedNonExpert < 0) {
		throw new RangeError(`Invalid fixedNonExpertBytes: ${fixedNonExpert}`);
	}
	const fixedResidentBytes = fixedNonExpert + kv35Bytes32k;
	const totalExperts = opts.totalExperts ?? 24 * 128;
	if (!Number.isSafeInteger(totalExperts) || totalExperts < 1) {
		throw new RangeError(`Invalid totalExperts: ${totalExperts}`);
	}
	const rawExpertBytes = format === "q3" ? INKLING_Q3_EXPERT_BYTES : INKLING_NVFP4_EXPERT_BYTES;
	const expertSlotStrideBytes = align256(rawExpertBytes);
	const slotTableBytes = align256(totalExperts * 4);
	if (!Number.isSafeInteger(fixedResidentBytes) || !Number.isSafeInteger(totalExperts * expertSlotStrideBytes)) {
		throw new RangeError("Expert budget sizes exceed safe integer range");
	}
	const availableForSlabs = ceilingBytes - fixedResidentBytes - slotTableBytes;
	if (availableForSlabs < expertSlotStrideBytes) {
		throw new RangeError(`Insufficient budget (${ceilingBytes} B) for fixedResidentBytes (${fixedResidentBytes} B)`);
	}
	const maxHotExperts = Math.min(totalExperts, Math.floor(availableForSlabs / expertSlotStrideBytes));
	const expertPoolBytes = maxHotExperts * expertSlotStrideBytes + slotTableBytes;
	const accountedTotalBytes = fixedResidentBytes + expertPoolBytes;
	return {
		format,
		ceilingBytes,
		fixedResidentBytes,
		kv35Bytes32k,
		expertSlotStrideBytes,
		maxHotExperts,
		totalExperts,
		hotResidencyFraction: maxHotExperts / totalExperts,
		expertPoolBytes,
		accountedTotalBytes,
		opfsColdStoreBytes: totalExperts * expertSlotStrideBytes,
	};
}

// ------------------------------------------------------------------ 1. Cold-Expert Backing Stores (OPFS Sync Worker + Memory)

export interface ExpertReadRequest {
	key: string;
	offset: number;
	byteLength: number;
}

export interface ColdExpertStoreStats {
	kind: "opfs_sync_worker" | "memory";
	readOps: number;
	bytesRead: number;
	workerReadMs: number;
	writeOps: number;
	bytesWritten: number;
}

export interface ColdExpertStore {
	readonly kind: "opfs_sync_worker" | "memory";
	readonly totalBytes: number;
	readonly expertCount: number;
	writeExpert(offset: number, bytes: Uint8Array): Promise<void>;
	readExpert(offset: number, byteLength: number): Promise<Uint8Array>;
	readExpertsBatch(reqs: ReadonlyArray<ExpertReadRequest>): Promise<Map<string, Uint8Array>>;
	flush(): Promise<void>;
	stats(): ColdExpertStoreStats;
	destroy(opts?: { removeFile?: boolean }): Promise<void>;
}

const VALID_OPFS_NAME = /^[a-zA-Z0-9._-]{1,64}$/;

/**
 * Self-contained Dedicated Worker source using synchronous OPFS `FileSystemSyncAccessHandle`.
 * Keeps main-thread frame loop completely non-blocking and transfers read ArrayBuffers zero-copy.
 */
export const OPFS_EXPERT_WORKER_SOURCE = /* js */ `
"use strict";
let syncHandle = null;
let dirHandle = null;
let openedFileName = "";
let openedTotalBytes = 0;

function reply(id, ok, payload, transfers) {
	if (ok) self.postMessage({ id, ok: true, payload }, transfers || []);
	else self.postMessage({ id, ok: false, error: String(payload) });
}

self.onmessage = async (ev) => {
	const msg = ev.data;
	const id = msg && msg.id;
	try {
		if (!msg || typeof msg.cmd !== "string") throw new Error("Invalid worker command");
		if (msg.cmd === "open") {
			if (syncHandle) {
				try { syncHandle.close(); } catch (_) {}
				syncHandle = null;
			}
			const root = await navigator.storage.getDirectory();
			dirHandle = await root.getDirectoryHandle("inkling-expert-cache", { create: true });
			openedFileName = msg.fileName;
			openedTotalBytes = msg.totalBytes;
			const fileHandle = await dirHandle.getFileHandle(openedFileName, { create: true });
			if (typeof fileHandle.createSyncAccessHandle !== "function") {
				throw new Error("FileSystemSyncAccessHandle is unavailable in this Worker");
			}
			const handle = await fileHandle.createSyncAccessHandle();
			try {
				const curSize = handle.getSize();
				if (curSize < openedTotalBytes) {
					handle.truncate(openedTotalBytes);
				}
				const size = handle.getSize();
				syncHandle = handle;
				reply(id, true, { size });
			} catch (openErr) {
				try { handle.close(); } catch (_) {}
				throw openErr;
			}
			return;
		}
		if (msg.cmd === "close") {
			if (syncHandle) {
				try { syncHandle.flush(); } catch (_) {}
				try { syncHandle.close(); } catch (_) {}
				syncHandle = null;
			}
			if (msg.removeFile && dirHandle && openedFileName) {
				try { await dirHandle.removeEntry(openedFileName); } catch (_) {}
			}
			reply(id, true, { closed: true });
			return;
		}
		if (!syncHandle) throw new Error("OPFS sync handle is not open");
		if (msg.cmd === "write") {
			const view = new Uint8Array(msg.buffer, msg.byteOffset || 0, msg.byteLength);
			if (msg.offset < 0 || msg.offset + view.byteLength > openedTotalBytes) {
				throw new RangeError("OPFS write out of bounds");
			}
			let written = 0;
			while (written < view.byteLength) {
				const chunk = written === 0 ? view : view.subarray(written);
				const n = syncHandle.write(chunk, { at: msg.offset + written });
				if (!(n > 0)) {
					throw new Error("Short OPFS write: " + written + " != " + view.byteLength);
				}
				written += n;
			}
			reply(id, true, { written });
			return;
		}
		if (msg.cmd === "flush") {
			syncHandle.flush();
			reply(id, true, { flushed: true });
			return;
		}
		if (msg.cmd === "readBatch") {
			const reqs = msg.reqs;
			const t0 = performance.now();
			const results = [];
			const transfers = [];
			for (let i = 0; i < reqs.length; i++) {
				const r = reqs[i];
				if (r.offset < 0 || r.byteLength < 1 || r.offset + r.byteLength > openedTotalBytes) {
					throw new RangeError("OPFS read out of bounds: " + r.offset + "+" + r.byteLength);
				}
				const ab = new ArrayBuffer(r.byteLength);
				const view = new Uint8Array(ab);
				let read = 0;
				while (read < r.byteLength) {
					const chunk = read === 0 ? view : view.subarray(read);
					const got = syncHandle.read(chunk, { at: r.offset + read });
					if (!(got > 0)) {
						throw new Error("Short OPFS read: " + read + " != " + r.byteLength);
					}
					read += got;
				}
				results.push({ key: r.key, buffer: ab });
				transfers.push(ab);
			}
			const readMs = performance.now() - t0;
			reply(id, true, { results, readMs }, transfers);
			return;
		}
		throw new Error("Unknown worker command: " + msg.cmd);
	} catch (err) {
		reply(id, false, err && err.message ? err.message : String(err));
	}
};
`;

/**
 * Real Dedicated Worker OPFS cold-expert backing store using `FileSystemSyncAccessHandle`.
 */
export async function createOpfsSyncExpertStore(opts: {
	fileName: string;
	totalBytes: number;
	expertCount: number;
	workerUrl?: string;
	openTimeoutMs?: number;
}): Promise<ColdExpertStore> {
	if (!VALID_OPFS_NAME.test(opts.fileName) || opts.fileName === "." || opts.fileName === "..") {
		throw new RangeError(`Invalid OPFS fileName "${opts.fileName}"`);
	}
	if (!Number.isSafeInteger(opts.totalBytes) || opts.totalBytes < ALIGN_256) {
		throw new RangeError(`Invalid totalBytes: ${opts.totalBytes}`);
	}
	if (!Number.isSafeInteger(opts.expertCount) || opts.expertCount < 1) {
		throw new RangeError(`Invalid expertCount: ${opts.expertCount}`);
	}
	const openTimeoutMs = opts.openTimeoutMs ?? 8000;
	if (!Number.isFinite(openTimeoutMs) || openTimeoutMs <= 0) {
		throw new RangeError(`Invalid openTimeoutMs: ${openTimeoutMs}`);
	}
	if (typeof Worker === "undefined") {
		throw new Error("Dedicated Worker API unavailable for OpfsSyncExpertStore");
	}

	let blobUrl: string | null = null;
	let blobRevoked = false;
	const revokeBlob = () => {
		if (blobUrl && !blobRevoked) {
			blobRevoked = true;
			URL.revokeObjectURL(blobUrl);
		}
	};
	let worker: Worker;
	if (opts.workerUrl) {
		worker = new Worker(opts.workerUrl);
	} else {
		if (typeof Blob === "undefined" || typeof URL === "undefined") {
			throw new Error("Blob/URL API unavailable for inline OpfsSyncExpertStore worker");
		}
		const blob = new Blob([OPFS_EXPERT_WORKER_SOURCE], { type: "text/javascript" });
		blobUrl = URL.createObjectURL(blob);
		try {
			worker = new Worker(blobUrl);
		} catch (err) {
			revokeBlob();
			throw err;
		}
	}

	let nextId = 1;
	let destroyed = false;
	let closing = false;
	let terminated = false;
	let closePromise: Promise<void> | undefined;
	let workerFatalError: Error | null = null;
	const pending = new Map<number, { resolve: (v: unknown) => void; reject: (e: Error) => void }>();

	let readOps = 0;
	let bytesRead = 0;
	let workerReadMs = 0;
	let writeOps = 0;
	let bytesWritten = 0;

	const detachWorker = () => {
		worker.onmessage = null;
		worker.onerror = null;
		worker.onmessageerror = null;
	};

	const terminateWorker = () => {
		if (terminated) return;
		terminated = true;
		try {
			worker.terminate();
		} catch {
			// ignore terminate errors on already-dead workers
		}
	};

	const rejectAllPending = (err: Error) => {
		workerFatalError = workerFatalError ?? err;
		for (const p of pending.values()) p.reject(err);
		pending.clear();
	};

	const failWorker = (err: Error) => {
		const fatal = workerFatalError ?? err;
		workerFatalError = fatal;
		detachWorker();
		revokeBlob();
		terminateWorker();
		rejectAllPending(fatal);
	};

	worker.onmessage = (ev: MessageEvent) => {
		const msg = ev.data as { id?: unknown; ok?: unknown; payload?: unknown; error?: unknown } | null;
		if (!msg || typeof msg !== "object" || typeof msg.id !== "number" || typeof msg.ok !== "boolean") {
			failWorker(new Error("OPFS worker sent malformed reply"));
			return;
		}
		const entry = pending.get(msg.id);
		if (!entry) return;
		pending.delete(msg.id);
		if (msg.ok) entry.resolve(msg.payload);
		else entry.reject(new Error(typeof msg.error === "string" && msg.error ? msg.error : "OPFS worker error"));
	};
	worker.onerror = (ev: ErrorEvent) => {
		ev.preventDefault?.();
		failWorker(new Error(`OPFS worker crashed: ${ev.message || "load/runtime error"}`));
	};
	worker.onmessageerror = () => {
		failWorker(new Error("OPFS worker message deserialization error"));
	};

	const rpc = <T>(
		cmd: Record<string, unknown>,
		transfers: Transferable[] = [],
		allowDuringClose = false,
	): Promise<T> => {
		if (destroyed || (!allowDuringClose && (closing || closePromise))) {
			return Promise.reject(new Error("OpfsSyncExpertStore has been destroyed"));
		}
		if (workerFatalError) return Promise.reject(workerFatalError);
		const id = nextId++;
		return new Promise<T>((resolve, reject) => {
			pending.set(id, { resolve: resolve as (v: unknown) => void, reject });
			try {
				worker.postMessage({ id, ...cmd }, transfers);
			} catch (err) {
				pending.delete(id);
				reject(err instanceof Error ? err : new Error(String(err)));
			}
		});
	};

	try {
		let timer: ReturnType<typeof setTimeout> | null = null;
		try {
			await Promise.race([
				rpc({ cmd: "open", fileName: opts.fileName, totalBytes: opts.totalBytes }),
				new Promise<never>((_, reject) => {
					timer = setTimeout(
						() => reject(new Error(`OPFS worker open timed out after ${openTimeoutMs}ms`)),
						Math.min(openTimeoutMs, 0x7fffffff),
					);
				}),
			]);
		} finally {
			if (timer !== null) clearTimeout(timer);
		}
		revokeBlob();
	} catch (err) {
		destroyed = true;
		failWorker(err instanceof Error ? err : new Error(String(err)));
		throw err;
	}

	const readExpertsBatch = async (reqs: ReadonlyArray<ExpertReadRequest>): Promise<Map<string, Uint8Array>> => {
		if (reqs.length === 0) return new Map();
		for (const r of reqs) {
			if (!Number.isSafeInteger(r.offset) || !Number.isSafeInteger(r.byteLength) || r.offset < 0 || r.byteLength < 1 || r.offset + r.byteLength > opts.totalBytes) {
				throw new RangeError(`OPFS readExpertsBatch out of bounds: ${r.offset}+${r.byteLength}`);
			}
		}
		const res = await rpc<{ results?: unknown; readMs?: unknown }>({
			cmd: "readBatch",
			reqs: reqs.map((r) => ({ key: r.key, offset: r.offset, byteLength: r.byteLength })),
		});
		if (!res || typeof res !== "object" || !Array.isArray(res.results) || res.results.length !== reqs.length) {
			throw new Error("OPFS worker returned malformed readBatch response");
		}
		const out = new Map<string, Uint8Array>();
		let batchBytes = 0;
		for (const [index, rawItem] of res.results.entries()) {
			const expected = reqs[index]!;
			const item = rawItem as { key?: unknown; buffer?: unknown } | null;
			if (!item || typeof item !== "object" || typeof item.key !== "string" || !(item.buffer instanceof ArrayBuffer)) {
				throw new Error("OPFS worker returned malformed readBatch item");
			}
			if (item.key !== expected.key || item.buffer.byteLength !== expected.byteLength) {
				throw new Error(
					`OPFS worker readBatch mismatch for key "${item.key}": got ${item.buffer.byteLength} B, expected ${expected.byteLength} B for key "${expected.key}"`,
				);
			}
			const u8 = new Uint8Array(item.buffer);
			out.set(item.key, u8);
			batchBytes += u8.byteLength;
		}
		if (typeof res.readMs !== "number" || !Number.isFinite(res.readMs) || res.readMs < 0) {
			throw new Error("OPFS worker returned invalid readBatch timing");
		}
		readOps += reqs.length;
		bytesRead += batchBytes;
		workerReadMs += res.readMs;
		return out;
	};

	return {
		kind: "opfs_sync_worker",
		totalBytes: opts.totalBytes,
		expertCount: opts.expertCount,
		async writeExpert(offset: number, bytes: Uint8Array): Promise<void> {
			if (!Number.isSafeInteger(offset) || offset < 0 || offset + bytes.byteLength > opts.totalBytes) {
				throw new RangeError(`OPFS writeExpert out of bounds: ${offset}+${bytes.byteLength}`);
			}
			// Copy into a dedicated transferable buffer so caller's slice is never detached unexpectedly
			const copy = new Uint8Array(bytes.byteLength);
			copy.set(bytes);
			await rpc(
				{ cmd: "write", offset, buffer: copy.buffer, byteOffset: 0, byteLength: copy.byteLength },
				[copy.buffer],
			);
			writeOps++;
			bytesWritten += bytes.byteLength;
		},
		async readExpert(offset: number, byteLength: number): Promise<Uint8Array> {
			const map = await readExpertsBatch([{ key: "0", offset, byteLength }]);
			const buf = map.get("0");
			if (!buf) throw new Error("Missing OPFS read result");
			return buf;
		},
		readExpertsBatch,
		async flush(): Promise<void> {
			await rpc({ cmd: "flush" });
		},
		stats(): ColdExpertStoreStats {
			return { kind: "opfs_sync_worker", readOps, bytesRead, workerReadMs, writeOps, bytesWritten };
		},
		destroy(destroyOpts: { removeFile?: boolean } = {}): Promise<void> {
			// The first caller owns close, including whether the file is removed.
			if (!closePromise) {
				closing = true;
				closePromise = (async () => {
					let closeTimer: ReturnType<typeof setTimeout> | undefined;
					try {
						if (!destroyed && !workerFatalError) {
							await Promise.race([
								rpc({ cmd: "close", removeFile: destroyOpts.removeFile !== false }, [], true),
								new Promise<never>((_, reject) => {
									closeTimer = setTimeout(() => reject(new Error("OPFS worker close timed out")), 1000);
								}),
							]);
						}
					} catch {
						// ignore close error on teardown
					} finally {
						clearTimeout(closeTimer);
						destroyed = true;
						detachWorker();
						revokeBlob();
						rejectAllPending(new Error("OpfsSyncExpertStore destroyed"));
						terminateWorker();
					}
				})();
			}
			return closePromise;
		},
	};
}

/** Deterministic in-memory cold-expert store for non-OPFS unit tests or headless fallback. */
export function createMemoryExpertStore(opts: {
	totalBytes: number;
	expertCount: number;
	simulatedReadMsPerCall?: number;
}): ColdExpertStore {
	if (!Number.isSafeInteger(opts.totalBytes) || opts.totalBytes < ALIGN_256) {
		throw new RangeError(`Invalid totalBytes: ${opts.totalBytes}`);
	}
	if (!Number.isSafeInteger(opts.expertCount) || opts.expertCount < 1) {
		throw new RangeError(`Invalid expertCount: ${opts.expertCount}`);
	}
	const backing = new Uint8Array(opts.totalBytes);
	const simMs = opts.simulatedReadMsPerCall ?? 0;
	if (!Number.isFinite(simMs) || simMs < 0) {
		throw new RangeError(`Invalid simulatedReadMsPerCall: ${simMs}`);
	}
	let destroyed = false;
	let readOps = 0;
	let bytesRead = 0;
	let workerReadMs = 0;
	let writeOps = 0;
	let bytesWritten = 0;

	return {
		kind: "memory",
		totalBytes: opts.totalBytes,
		expertCount: opts.expertCount,
		async writeExpert(offset: number, bytes: Uint8Array): Promise<void> {
			if (destroyed) throw new Error("MemoryExpertStore destroyed");
			if (!Number.isSafeInteger(offset) || offset < 0 || offset + bytes.byteLength > backing.byteLength) {
				throw new RangeError("MemoryExpertStore write out of bounds");
			}
			backing.set(bytes, offset);
			writeOps++;
			bytesWritten += bytes.byteLength;
		},
		async readExpert(offset: number, byteLength: number): Promise<Uint8Array> {
			const m = await this.readExpertsBatch([{ key: "0", offset, byteLength }]);
			return m.get("0")!;
		},
		async readExpertsBatch(reqs: ReadonlyArray<ExpertReadRequest>): Promise<Map<string, Uint8Array>> {
			if (destroyed) throw new Error("MemoryExpertStore destroyed");
			for (const r of reqs) {
				if (
					!Number.isSafeInteger(r.offset) ||
					!Number.isSafeInteger(r.byteLength) ||
					r.offset < 0 ||
					r.byteLength < 1 ||
					r.offset + r.byteLength > backing.byteLength
				) {
					throw new RangeError("MemoryExpertStore read out of bounds");
				}
			}
			const t0 = performance.now();
			if (simMs > 0) {
				await new Promise((r) => setTimeout(r, simMs));
				if (destroyed) throw new Error("MemoryExpertStore destroyed");
			}
			const out = new Map<string, Uint8Array>();
			for (const r of reqs) {
				out.set(r.key, backing.slice(r.offset, r.offset + r.byteLength));
				bytesRead += r.byteLength;
			}
			readOps += reqs.length;
			workerReadMs += performance.now() - t0;
			return out;
		},
		async flush(): Promise<void> {
			if (destroyed) throw new Error("MemoryExpertStore destroyed");
		},
		stats(): ColdExpertStoreStats {
			return { kind: "memory", readOps, bytesRead, workerReadMs, writeOps, bytesWritten };
		},
		async destroy(): Promise<void> {
			destroyed = true;
		},
	};
}

// ------------------------------------------------------------------ 2. Hard <= 9.5 GiB Hot/Cold GPU Expert Cache

export interface ExpertCacheOptions {
	numLayers: number;
	numExpertsPerLayer: number;
	expertByteLength: number;
	/** Number of hot expert slots resident in GPU pool slabs. */
	slotCount: number;
	/** Cold-expert backing store (OPFS sync worker or memory). */
	coldStore: ColdExpertStore;
	/** Non-expert GPU buffers already resident (embed, dense attn, KV, scratch), counted toward hard ceiling. */
	fixedResidentBytes?: number;
	/** Total accounted GPU buffer budget ceiling (must be <= INKLING_EXPERT_CACHE_HARD_CEILING_BYTES = 9.5 GiB). */
	maxTotalGpuBytes?: number;
	/** Max size per individual GPU slab buffer (clamped to device.limits.maxBufferSize & maxStorageBufferBindingSize). */
	maxSlabBytes?: number;
	/** Eviction policy: "hybrid" (recency-weighted decayed LFU), "lfu", or "lru". Default "hybrid". */
	policy?: ExpertEvictionPolicy;
	/** Minimum slots that must be available to pin concurrently (default 8 = Inkling topK). */
	minPinCapacity?: number;
	/** Maximum concurrent in-flight lookahead prefetches to bound transient JS RAM (default 8, max 32). */
	maxInFlightPrefetches?: number;
	/** Decayed-LFU aging interval in accesses (default 256). */
	agingInterval?: number;
	/** Hybrid recency half-life in ticks (default 64). */
	recencyHalfLife?: number;
}

export interface ExpertSlotBinding {
	readonly layer: number;
	readonly expertId: number;
	readonly slotIdx: number;
	readonly slabIndex: number;
	readonly buffer: GPUBuffer;
	readonly offset: number;
	readonly size: number;
}

export interface ExpertStepLease {
	readonly layer: number;
	readonly expertIds: readonly number[];
	readonly slotIndices: readonly number[];
	readonly bindings: readonly ExpertSlotBinding[];
	readonly gpuHits: number;
	readonly prefetchHits: number;
	readonly prefetchCoalesced: number;
	readonly coldMisses: number;
	readonly stallMs: number;
	release(): void;
}

export interface ExpertPrefetchPrediction {
	layer: number;
	expertId: number;
	priority?: number;
}

export interface ExpertCacheTelemetry {
	policy: ExpertEvictionPolicy;
	slotCount: number;
	residentSlots: number;
	pinnedSlots: number;
	slabCount: number;
	slotStrideBytes: number;
	fixedResidentBytes: number;
	poolAllocatedBytes: number;
	accountedGpuBufferBytes: number;
	peakAccountedGpuBufferBytes: number;
	maxTotalGpuBytes: number;
	withinHardCeiling: boolean;
	totalRequests: number;
	gpuHits: number;
	prefetchHits: number;
	prefetchCoalesced: number;
	coldMisses: number;
	evictions: number;
	prefetchesScheduled: number;
	prefetchesCompleted: number;
	prefetchesDroppedBusy: number;
	effectiveHitRate: number;
	gpuHotHitRate: number;
	totalStallMs: number;
	coldStoreStats: ColdExpertStoreStats;
}

interface SlotRecord {
	readonly slotIdx: number;
	readonly slabIndex: number;
	readonly slabOffset: number;
	layer: number; // -1 if free
	expertId: number; // -1 if free
	lastTick: number;
	freq: number;
	pinCount: number;
	fromPrefetchUnused: boolean;
}

/**
 * Standalone hot/cold GPU expert cache enforcing a hard <= 9.5 GiB accounted GPUBuffer ceiling
 * with zero steady-state GPUBuffer allocations, active-lease slot pinning, and DSpark-lookahead
 * OPFS cold-expert prefetching.
 */
export class InklingExpertCache {
	readonly numLayers: number;
	readonly numExpertsPerLayer: number;
	readonly expertByteLength: number;
	readonly slotStrideBytes: number;
	readonly slotCount: number;
	readonly policy: ExpertEvictionPolicy;
	readonly fixedResidentBytes: number;
	readonly maxTotalGpuBytes: number;
	readonly poolAllocatedBytes: number;
	readonly slabs: readonly GPUBuffer[];
	readonly slotTableBuffer: GPUBuffer;

	private readonly device: GPUDevice;
	private readonly coldStore: ColdExpertStore;
	private readonly slotsPerSlab: number;
	private readonly maxInFlightPrefetches: number;
	private readonly agingInterval: number;
	private readonly recencyHalfLife: number;

	private readonly slots: SlotRecord[];
	private readonly expertToSlot: Int32Array;
	private readonly slotTableHost: Uint32Array;
	private readonly inFlightLoads = new Map<string, Promise<number | Uint8Array>>();
	private readonly pendingDemandLoads = new Set<string>();
	private acquireTail: Promise<void> = Promise.resolve();

	private tick = 0;
	private totalRequests = 0;
	private gpuHits = 0;
	private prefetchHits = 0;
	private prefetchCoalesced = 0;
	private coldMisses = 0;
	private evictions = 0;
	private prefetchesScheduled = 0;
	private prefetchesCompleted = 0;
	private prefetchesDroppedBusy = 0;
	private totalStallMs = 0;
	private peakAccountedBytes = 0;
	private destroyed = false;

	constructor(device: GPUDevice, opts: ExpertCacheOptions) {
		if (!Number.isInteger(opts.numLayers) || opts.numLayers < 1) throw new RangeError("numLayers must be >= 1");
		if (!Number.isInteger(opts.numExpertsPerLayer) || opts.numExpertsPerLayer < 1) {
			throw new RangeError("numExpertsPerLayer must be >= 1");
		}
		if (!Number.isSafeInteger(opts.expertByteLength) || opts.expertByteLength < 4) {
			throw new RangeError("expertByteLength must be >= 4");
		}
		const minPin = opts.minPinCapacity ?? Math.min(8, opts.numExpertsPerLayer);
		if (!Number.isSafeInteger(minPin) || minPin < 1) {
			throw new RangeError("minPinCapacity must be a positive safe integer");
		}
		if (!Number.isInteger(opts.slotCount) || opts.slotCount < minPin) {
			throw new RangeError(`slotCount (${opts.slotCount}) must be >= minPinCapacity (${minPin})`);
		}
		const policy = opts.policy ?? "hybrid";
		if (policy !== "hybrid" && policy !== "lfu" && policy !== "lru") {
			throw new RangeError(`Unknown eviction policy: ${String(policy)}`);
		}
		const fixedResidentBytes = opts.fixedResidentBytes ?? 0;
		if (!Number.isSafeInteger(fixedResidentBytes) || fixedResidentBytes < 0) {
			throw new RangeError(`Invalid fixedResidentBytes: ${fixedResidentBytes}`);
		}
		const maxTotalGpuBytes = opts.maxTotalGpuBytes ?? INKLING_EXPERT_CACHE_HARD_CEILING_BYTES;
		if (
			!Number.isSafeInteger(maxTotalGpuBytes) ||
			maxTotalGpuBytes < ALIGN_256 ||
			maxTotalGpuBytes > INKLING_EXPERT_CACHE_HARD_CEILING_BYTES
		) {
			throw new RangeError(
				`maxTotalGpuBytes (${maxTotalGpuBytes}) exceeds hard 9.5 GiB ceiling (${INKLING_EXPERT_CACHE_HARD_CEILING_BYTES})`,
			);
		}
		const maxInFlight = opts.maxInFlightPrefetches ?? 8;
		if (!Number.isInteger(maxInFlight) || maxInFlight < 1 || maxInFlight > 32) {
			throw new RangeError("maxInFlightPrefetches must be an integer in 1..32");
		}

		const slotStrideBytes = align256(opts.expertByteLength);
		const totalExperts = opts.numLayers * opts.numExpertsPerLayer;
		const requiredColdBytes = totalExperts * slotStrideBytes;
		if (opts.coldStore.totalBytes < requiredColdBytes) {
			throw new RangeError(
				`coldStore.totalBytes (${opts.coldStore.totalBytes}) < required (${requiredColdBytes})`,
			);
		}

		const deviceLimit = Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize);
		if (opts.maxSlabBytes !== undefined && (!Number.isSafeInteger(opts.maxSlabBytes) || opts.maxSlabBytes < ALIGN_256)) {
			throw new RangeError("maxSlabBytes must be a safe integer of at least 256 bytes");
		}
		const slabCap = Math.min(opts.maxSlabBytes ?? deviceLimit, deviceLimit);
		const slotsPerSlab = Math.floor(slabCap / slotStrideBytes);
		if (slotsPerSlab < 1) {
			throw new RangeError(`Single expert slot (${slotStrideBytes} B) exceeds slab limit (${slabCap} B)`);
		}

		const slabCount = Math.ceil(opts.slotCount / slotsPerSlab);
		const slotTableBytes = align256(totalExperts * 4);
		let plannedPoolBytes = slotTableBytes;
		for (let s = 0; s < slabCount; s++) {
			const countInSlab = Math.min(slotsPerSlab, opts.slotCount - s * slotsPerSlab);
			plannedPoolBytes += countInSlab * slotStrideBytes;
		}
		if (fixedResidentBytes + plannedPoolBytes > maxTotalGpuBytes) {
			throw new RangeError(
				`Accounted GPU bytes (${fixedResidentBytes + plannedPoolBytes} B) exceed budget ceiling (${maxTotalGpuBytes} B)`,
			);
		}

		this.device = device;
		this.numLayers = opts.numLayers;
		this.numExpertsPerLayer = opts.numExpertsPerLayer;
		this.expertByteLength = opts.expertByteLength;
		this.slotStrideBytes = slotStrideBytes;
		this.slotCount = opts.slotCount;
		this.policy = policy;
		this.fixedResidentBytes = fixedResidentBytes;
		this.maxTotalGpuBytes = maxTotalGpuBytes;
		this.poolAllocatedBytes = plannedPoolBytes;
		this.coldStore = opts.coldStore;
		this.slotsPerSlab = slotsPerSlab;
		this.maxInFlightPrefetches = maxInFlight;
		const agingInterval = opts.agingInterval ?? 128;
		if (!Number.isSafeInteger(agingInterval) || agingInterval < 1) {
			throw new RangeError(`agingInterval (${agingInterval}) must be a positive safe integer`);
		}
		const recencyHalfLife = opts.recencyHalfLife ?? Math.max(16, Math.min(64, Math.floor(opts.slotCount / 2)));
		if (!Number.isFinite(recencyHalfLife) || recencyHalfLife <= 0) {
			throw new RangeError(`recencyHalfLife (${recencyHalfLife}) must be a positive finite number`);
		}
		this.agingInterval = agingInterval;
		this.recencyHalfLife = recencyHalfLife;

		this.expertToSlot = new Int32Array(totalExperts).fill(-1);
		this.slotTableHost = new Uint32Array(totalExperts).fill(INKLING_COLD_SLOT_SENTINEL);

		const createdSlabs: GPUBuffer[] = [];
		let slotTableBuffer: GPUBuffer | null = null;
		try {
			for (let s = 0; s < slabCount; s++) {
				const countInSlab = Math.min(slotsPerSlab, opts.slotCount - s * slotsPerSlab);
				const slabBytes = countInSlab * slotStrideBytes;
				createdSlabs.push(
					device.createBuffer({
						label: `expert_cache_slab_${s}`,
						size: slabBytes,
						usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
					}),
				);
			}
			slotTableBuffer = device.createBuffer({
				label: "expert_cache_slot_table",
				size: slotTableBytes,
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
			});
			const initAb = new ArrayBuffer(slotTableBytes);
			new Uint32Array(initAb, 0, totalExperts).set(this.slotTableHost);
			device.queue.writeBuffer(slotTableBuffer, 0, initAb);
		} catch (err) {
			slotTableBuffer?.destroy();
			for (const b of createdSlabs) b.destroy();
			throw err;
		}

		this.slabs = createdSlabs;
		this.slotTableBuffer = slotTableBuffer;
		this.peakAccountedBytes = this.fixedResidentBytes + this.poolAllocatedBytes;

		this.slots = [];
		for (let i = 0; i < opts.slotCount; i++) {
			const slabIndex = Math.floor(i / slotsPerSlab);
			const localIdx = i - slabIndex * slotsPerSlab;
			this.slots.push({
				slotIdx: i,
				slabIndex,
				slabOffset: localIdx * slotStrideBytes,
				layer: -1,
				expertId: -1,
				lastTick: 0,
				freq: 0,
				pinCount: 0,
				fromPrefetchUnused: false,
			});
		}
	}

	/** Byte offset of (layer, expertId) inside the flat ColdExpertStore file. */
	coldOffsetOf(layer: number, expertId: number): number {
		this.validateExpert(layer, expertId);
		return (layer * this.numExpertsPerLayer + expertId) * this.slotStrideBytes;
	}

	/** Current resident slot index, or -1 if cold. */
	slotOf(layer: number, expertId: number): number {
		this.validateExpert(layer, expertId);
		return this.expertToSlot[layer * this.numExpertsPerLayer + expertId]!;
	}

	/** Exact GPU buffer slice binding for a resident slot index. */
	bindingOfSlot(slotIdx: number, layer: number, expertId: number): ExpertSlotBinding {
		this.validateExpert(layer, expertId);
		const rec = Number.isInteger(slotIdx) ? this.slots[slotIdx] : undefined;
		if (!rec) throw new RangeError(`Invalid slotIdx: ${slotIdx}`);
		return {
			layer,
			expertId,
			slotIdx,
			slabIndex: rec.slabIndex,
			buffer: this.slabs[rec.slabIndex]!,
			offset: rec.slabOffset,
			size: this.expertByteLength,
		};
	}

	/** Write an expert payload into the ColdExpertStore at its exact slot offset. */
	async storeColdExpert(layer: number, expertId: number, bytes: Uint8Array): Promise<void> {
		this.assertAlive();
		this.validateExpert(layer, expertId);
		if (bytes.byteLength !== this.expertByteLength) {
			throw new RangeError(`Expected ${this.expertByteLength} B for expert payload, got ${bytes.byteLength} B`);
		}
		await this.coldStore.writeExpert(this.coldOffsetOf(layer, expertId), bytes);
	}

	/**
	 * Fire non-blocking DSpark-lookahead OPFS prefetches for predicted future experts.
	 * Deduplicates against resident and in-flight experts and enforces `maxInFlightPrefetches`.
	 */
	prefetchLookahead(predictions: ReadonlyArray<ExpertPrefetchPrediction>): number {
		if (this.destroyed || predictions.length === 0) return 0;
		const sorted = [...predictions].sort((a, b) => (b.priority ?? 0) - (a.priority ?? 0));
		let scheduled = 0;
		const batchToLoad: Array<{ layer: number; expertId: number; key: string; offset: number }> = [];
		const queued = new Set<string>();

		for (const pred of sorted) {
			this.validateExpert(pred.layer, pred.expertId);
			const flat = this.flatIdx(pred.layer, pred.expertId);
			if (this.expertToSlot[flat]! >= 0) continue; // already hot
			const key = `${pred.layer}:${pred.expertId}`;
			if (this.inFlightLoads.has(key) || this.pendingDemandLoads.has(key) || queued.has(key)) continue;
			if (this.inFlightLoads.size + batchToLoad.length >= this.maxInFlightPrefetches) {
				this.prefetchesDroppedBusy++;
				continue;
			}
			queued.add(key);
			batchToLoad.push({
				layer: pred.layer,
				expertId: pred.expertId,
				key,
				offset: flat * this.slotStrideBytes,
			});
		}

		if (batchToLoad.length === 0) return 0;

		// Dispatch prefetches one expert at a time in priority order so urgent demand misses
		// never suffer head-of-line blocking behind a multi-expert background prefetch batch.
		for (const item of batchToLoad) {
			this.prefetchesScheduled++;
			scheduled++;
			const perExpertPromise = this.coldStore
				.readExpert(item.offset, this.expertByteLength)
				.catch(() => undefined)
				.then((bytes) => {
					if (this.destroyed) throw new Error("InklingExpertCache destroyed during prefetch");
					// A failed optional read can be retried by a demand waiter. Upload failures still propagate.
					if (bytes === undefined) return -1;
					const slotIdx = this.installIntoGpuSlot(item.layer, item.expertId, bytes, true);
					if (slotIdx >= 0) this.prefetchesCompleted++;
					if (slotIdx < 0 && this.pendingDemandLoads.has(item.key)) return bytes;
					return slotIdx;
				})
				.finally(() => {
					const cur = this.inFlightLoads.get(item.key);
					if (cur === perExpertPromise) this.inFlightLoads.delete(item.key);
				});
			// Prevent unhandled rejection when prefetch is fire-and-forget and destroyed mid-flight
			perExpertPromise.catch(() => {});
			this.inFlightLoads.set(item.key, perExpertPromise);
		}
		return scheduled;
	}

	/**
	 * Ensure all unique experts needed for one layer visit are resident in GPU cache slabs and
	 * pinned for execution. Awaits any in-flight lookahead loads (coalescing without double OPFS
	 * reads) and fetches remaining cold misses via the Dedicated Worker OPFS store.
	 */
	acquireExperts(layer: number, expertIds: ReadonlyArray<number>): Promise<ExpertStepLease> {
		// The worker serves reads serially. Keep demand installs serial too, so overlapping
		// acquires see the first request's pinned slots instead of launching duplicate cold reads.
		const ids = [...expertIds];
		const pending = this.acquireTail.then(() => this.acquireExpertsSerial(layer, ids));
		this.acquireTail = pending.then(() => {}, () => {});
		return pending;
	}

	private async acquireExpertsSerial(layer: number, expertIds: ReadonlyArray<number>): Promise<ExpertStepLease> {
		this.assertAlive();
		if (expertIds.length < 1) throw new RangeError("expertIds must be non-empty");
		const uniqueIds: number[] = [];
		const seen = new Set<number>();
		for (const eid of expertIds) {
			this.validateExpert(layer, eid);
			if (!seen.has(eid)) {
				seen.add(eid);
				uniqueIds.push(eid);
			}
		}
		if (uniqueIds.length > this.slotCount) {
			throw new RangeError(`Cannot acquire ${uniqueIds.length} unique experts with slotCount=${this.slotCount}`);
		}

		const t0 = performance.now();
		this.advanceTick();

		let stepGpuHits = 0;
		let stepPrefetchHits = 0;
		let stepCoalesced = 0;
		let stepColdMisses = 0;

		const pinnedHere: number[] = [];
		const inFlightAwaits: Array<{ eid: number; promise: Promise<number | Uint8Array> }> = [];
		const coldFetchList: Array<{ eid: number; key: string; offset: number }> = [];

		const unpinRollback = () => {
			for (const s of pinnedHere) {
				const rec = this.slots[s];
				if (rec && rec.pinCount > 0) rec.pinCount--;
			}
			pinnedHere.length = 0;
		};

		try {
			// Pass 1: Pin already-resident experts IMMEDIATELY so neither in-flight completions
			// nor cold-miss installs for this same step can evict them!
			for (const eid of uniqueIds) {
				this.totalRequests++;
				const flat = this.flatIdx(layer, eid);
				const existingSlot = this.expertToSlot[flat]!;
				if (existingSlot >= 0) {
					const rec = this.slots[existingSlot]!;
					rec.pinCount++;
					rec.lastTick = this.tick;
					rec.freq += 1;
					pinnedHere.push(existingSlot);
					if (rec.fromPrefetchUnused) {
						rec.fromPrefetchUnused = false;
						this.prefetchHits++;
						stepPrefetchHits++;
					} else {
						this.gpuHits++;
						stepGpuHits++;
					}
				} else {
					const key = `${layer}:${eid}`;
					this.pendingDemandLoads.add(key);
					const inflight = this.inFlightLoads.get(key);
					if (inflight) {
						inFlightAwaits.push({ eid, promise: inflight });
					} else {
						this.coldMisses++;
						stepColdMisses++;
						coldFetchList.push({ eid, key, offset: flat * this.slotStrideBytes });
					}
				}
			}

			// Pass 2: Launch batched OPFS read for true cold misses concurrently with in-flight awaits
			const coldBatchPromise =
				coldFetchList.length > 0
					? this.coldStore.readExpertsBatch(
							coldFetchList.map((c) => ({ key: c.key, offset: c.offset, byteLength: this.expertByteLength })),
						)
					: null;
			// A coalesced prefetch may reject before this batch is awaited below.
			coldBatchPromise?.catch(() => {});

			// Await coalesced in-flight loads: pin every landed expert first so fallback installs
			// for failed prefetches cannot evict another expert needed by this same step.
			if (inFlightAwaits.length > 0) {
				const resolvedSlots = await Promise.all(inFlightAwaits.map((x) => x.promise));
				this.assertAlive();
				const fallbacks: Array<{ eid: number; bytes?: Uint8Array }> = [];
				for (let i = 0; i < inFlightAwaits.length; i++) {
					const eid = inFlightAwaits[i]!.eid;
					const result = resolvedSlots[i]!;
					if (typeof result !== "number") {
						fallbacks.push({ eid, bytes: result });
						continue;
					}
					const slotIdx = result;
					const rec = this.slots[slotIdx];
					if (rec?.layer === layer && rec.expertId === eid) {
						this.prefetchCoalesced++;
						stepCoalesced++;
						rec.pinCount++;
						rec.lastTick = this.tick;
						rec.freq += 1;
						rec.fromPrefetchUnused = false;
						pinnedHere.push(slotIdx);
					} else {
						fallbacks.push({ eid });
					}
				}
				for (let i = 0; i < fallbacks.length; i++) {
					const { eid, bytes: prefetched } = fallbacks[i]!;
					this.coldMisses++;
					stepColdMisses++;
					// Preserve the read's opportunity for earlier leases to release unless
					// every remaining fallback can install with the current capacity.
					let slotsNeeded = fallbacks.length - i + coldFetchList.length;
					const canReuse = prefetched !== undefined && this.slots.some(
						(slot) => slot.pinCount === 0 && --slotsNeeded === 0,
					);
					const bytes = canReuse
						? prefetched
						: await this.coldStore.readExpert(this.coldOffsetOf(layer, eid), this.expertByteLength);
					this.assertAlive();
					const freshSlot = this.installIntoGpuSlot(layer, eid, bytes, false, true);
					pinnedHere.push(freshSlot);
				}
			}

			// Install cold misses into GPU cache slabs and pin immediately
			if (coldBatchPromise) {
				const coldMap = await coldBatchPromise;
				this.assertAlive();
				for (const c of coldFetchList) {
					const bytes = coldMap.get(c.key);
					if (!bytes) throw new Error(`Missing cold expert bytes for ${c.key}`);
					const slotIdx = this.installIntoGpuSlot(layer, c.eid, bytes, false, true);
					pinnedHere.push(slotIdx);
				}
			}

			const stallMs = stepCoalesced > 0 || stepColdMisses > 0 ? performance.now() - t0 : 0;
			this.totalStallMs += stallMs;

			// Build caller-ordered slot indices & bindings matching input `expertIds`
			const slotIndices: number[] = [];
			const bindings: ExpertSlotBinding[] = [];
			for (const eid of expertIds) {
				const slotIdx = this.expertToSlot[this.flatIdx(layer, eid)]!;
				if (slotIdx < 0) throw new Error(`Internal cache error: expert ${layer}:${eid} missing after acquire`);
				slotIndices.push(slotIdx);
				bindings.push(this.bindingOfSlot(slotIdx, layer, eid));
			}

			let released = false;
			const leaseSlots = [...pinnedHere];
			return {
				layer,
				expertIds: [...expertIds],
				slotIndices,
				bindings,
				gpuHits: stepGpuHits,
				prefetchHits: stepPrefetchHits,
				prefetchCoalesced: stepCoalesced,
				coldMisses: stepColdMisses,
				stallMs,
				release: () => {
					if (released) return;
					released = true;
					for (const s of leaseSlots) {
						const rec = this.slots[s];
						if (rec && rec.pinCount > 0) rec.pinCount--;
					}
				},
			};
		} catch (err) {
			unpinRollback();
			throw err;
		} finally {
			// Demand acquires run serially; no other demand owns an entry.
			this.pendingDemandLoads.clear();
		}
	}

	/** Wait for all currently scheduled background prefetches to settle. */
	async drainPrefetches(): Promise<void> {
		if (this.inFlightLoads.size === 0) return;
		await Promise.allSettled(this.inFlightLoads.values());
	}

	telemetry(): ExpertCacheTelemetry {
		let residentSlots = 0;
		let pinnedSlots = 0;
		for (const s of this.slots) {
			if (s.layer >= 0) residentSlots++;
			if (s.pinCount > 0) pinnedSlots++;
		}
		const accounted = this.fixedResidentBytes + this.poolAllocatedBytes;
		const effectiveHits = this.gpuHits + this.prefetchHits;
		return {
			policy: this.policy,
			slotCount: this.slotCount,
			residentSlots,
			pinnedSlots,
			slabCount: this.slabs.length,
			slotStrideBytes: this.slotStrideBytes,
			fixedResidentBytes: this.fixedResidentBytes,
			poolAllocatedBytes: this.poolAllocatedBytes,
			accountedGpuBufferBytes: accounted,
			peakAccountedGpuBufferBytes: this.peakAccountedBytes,
			maxTotalGpuBytes: this.maxTotalGpuBytes,
			withinHardCeiling:
				accounted <= this.maxTotalGpuBytes &&
				this.peakAccountedBytes <= INKLING_EXPERT_CACHE_HARD_CEILING_BYTES,
			totalRequests: this.totalRequests,
			gpuHits: this.gpuHits,
			prefetchHits: this.prefetchHits,
			prefetchCoalesced: this.prefetchCoalesced,
			coldMisses: this.coldMisses,
			evictions: this.evictions,
			prefetchesScheduled: this.prefetchesScheduled,
			prefetchesCompleted: this.prefetchesCompleted,
			prefetchesDroppedBusy: this.prefetchesDroppedBusy,
			effectiveHitRate: this.totalRequests > 0 ? effectiveHits / this.totalRequests : 0,
			gpuHotHitRate: this.totalRequests > 0 ? this.gpuHits / this.totalRequests : 0,
			totalStallMs: this.totalStallMs,
			coldStoreStats: this.coldStore.stats(),
		};
	}

	destroy(): void {
		if (this.destroyed) return;
		this.destroyed = true;
		this.inFlightLoads.clear();
		this.slotTableBuffer.destroy();
		for (const slab of this.slabs) slab.destroy();
	}

	private flatIdx(layer: number, expertId: number): number {
		return layer * this.numExpertsPerLayer + expertId;
	}

	private validateExpert(layer: number, expertId: number): void {
		if (!Number.isInteger(layer) || layer < 0 || layer >= this.numLayers) {
			throw new RangeError(`layer (${layer}) out of bounds [0, ${this.numLayers})`);
		}
		if (!Number.isInteger(expertId) || expertId < 0 || expertId >= this.numExpertsPerLayer) {
			throw new RangeError(`expertId (${expertId}) out of bounds [0, ${this.numExpertsPerLayer})`);
		}
	}

	private assertAlive(): void {
		if (this.destroyed) throw new Error("InklingExpertCache has been destroyed");
	}

	private advanceTick(): void {
		this.tick++;
		if (this.tick % this.agingInterval === 0) {
			for (const s of this.slots) {
				if (s.layer >= 0) s.freq *= 0.5;
			}
		}
	}

	private pickVictimSlot(): SlotRecord | null {
		// 1. Prefer any free slot first
		for (const s of this.slots) {
			if (s.layer < 0 && s.pinCount === 0) return s;
		}
		// 2. Choose unpinned victim by configured policy
		let best: SlotRecord | null = null;
		let bestScore = Infinity;
		for (const s of this.slots) {
			if (s.pinCount > 0) continue;
			let score: number;
			if (this.policy === "lru") {
				score = s.lastTick;
			} else if (this.policy === "lfu") {
				score = s.freq * 1e9 + s.lastTick;
			} else {
				// Hybrid exponential-decay LFU (beats pure LRU under Zipf scans and rapidly sheds stale experts on topic shifts)
				const age = Math.max(0, this.tick - s.lastTick);
				const base = s.fromPrefetchUnused ? Math.max(0.5, s.freq) : s.freq + 1;
				score = base * Math.pow(0.5, age / this.recencyHalfLife);
			}
			if (score < bestScore || (score === bestScore && best !== null && s.lastTick < best.lastTick)) {
				best = s;
				bestScore = score;
			}
		}
		return best;
	}

	private writeSlotTableEntry(flat: number, value: number): void {
		const ab = new ArrayBuffer(4);
		new Uint32Array(ab)[0] = value >>> 0;
		this.device.queue.writeBuffer(this.slotTableBuffer, flat * 4, ab);
		this.slotTableHost[flat] = value >>> 0;
	}

	private installIntoGpuSlot(
		layer: number,
		expertId: number,
		bytes: Uint8Array,
		fromPrefetch: boolean,
		pinImmediately = false,
	): number {
		if (bytes.byteLength !== this.expertByteLength) {
			throw new RangeError(`Expected ${this.expertByteLength} B for cold expert payload, got ${bytes.byteLength} B`);
		}
		const flat = this.flatIdx(layer, expertId);
		const already = this.expertToSlot[flat]!;
		if (already >= 0) {
			const rec = this.slots[already]!;
			if (pinImmediately) rec.pinCount++;
			rec.lastTick = this.tick;
			rec.freq += 1;
			if (!fromPrefetch) rec.fromPrefetchUnused = false;
			return already;
		}

		const victim = this.pickVictimSlot();
		if (!victim) {
			// A joined demand can retry once the previous visit releases its lease.
			if (fromPrefetch) return -1;
			throw new Error("All GPU expert cache slots are currently pinned — cannot evict");
		}
		if (victim.layer >= 0) {
			const oldFlat = this.flatIdx(victim.layer, victim.expertId);
			this.writeSlotTableEntry(oldFlat, INKLING_COLD_SLOT_SENTINEL);
			this.expertToSlot[oldFlat] = -1;
			// A later write can throw. The invalidated slot must remain free for the next acquire.
			victim.layer = -1;
			victim.expertId = -1;
			this.evictions++;
		}

		// Upload expert bytes into pre-allocated GPU slab slice (ZERO transient GPUBuffer allocation!)
		const slab = this.slabs[victim.slabIndex]!;
		const copyLen = Math.ceil(bytes.byteLength / 4) * 4;
		if (copyLen === bytes.byteLength && bytes.byteOffset === 0 && bytes.buffer instanceof ArrayBuffer && bytes.buffer.byteLength === bytes.byteLength) {
			this.device.queue.writeBuffer(slab, victim.slabOffset, bytes.buffer, 0, bytes.byteLength);
		} else {
			const ab = new ArrayBuffer(copyLen);
			new Uint8Array(ab).set(bytes);
			this.device.queue.writeBuffer(slab, victim.slabOffset, ab, 0, copyLen);
		}

		this.writeSlotTableEntry(flat, victim.slotIdx);
		victim.layer = layer;
		victim.expertId = expertId;
		victim.lastTick = this.tick;
		victim.freq = fromPrefetch ? 0.5 : 1;
		victim.fromPrefetchUnused = fromPrefetch;
		if (pinImmediately) victim.pinCount++;

		this.expertToSlot[flat] = victim.slotIdx;
		return victim.slotIdx;
	}
}

// ------------------------------------------------------------------ 3. Deterministic Zipf Routing Trace & Lookahead Generator

export interface ZipfRoutingStep {
	tokenIdx: number;
	layer: number;
	experts: number[];
	predictedNext: ExpertPrefetchPrediction[];
}

/**
 * Deterministic Zipf MoE routing trace generator with optional mid-trace topic shift
 * and configurable DSpark lookahead accuracy (for reproducible Chrome 158 cache evaluation).
 */
export function generateZipfRoutingTrace(opts: {
	numTokens: number;
	numLayers: number;
	numExpertsPerLayer: number;
	topK: number;
	zipfAlpha: number;
	lookaheadAccuracy?: number;
	lookaheadLeadLayers?: number;
	topicShiftAtToken?: number;
	seed?: number;
}): ZipfRoutingStep[] {
	const {
		numTokens,
		numLayers,
		numExpertsPerLayer,
		topK,
		zipfAlpha,
		lookaheadAccuracy = 0.85,
		lookaheadLeadLayers = 1,
		topicShiftAtToken = -1,
		seed = 20260501,
	} = opts;
	if (!Number.isInteger(numTokens) || numTokens < 1) throw new RangeError("numTokens must be >= 1");
	if (!Number.isInteger(numLayers) || numLayers < 1) throw new RangeError("numLayers must be >= 1");
	if (!Number.isInteger(topK) || topK < 1) throw new RangeError("topK must be >= 1");
	if (!Number.isInteger(numExpertsPerLayer) || numExpertsPerLayer < topK) {
		throw new RangeError("numExpertsPerLayer must be >= topK");
	}
	if (!Number.isFinite(zipfAlpha) || zipfAlpha < 0) throw new RangeError("zipfAlpha must be finite and >= 0");
	if (!Number.isFinite(lookaheadAccuracy) || lookaheadAccuracy < 0 || lookaheadAccuracy > 1) {
		throw new RangeError(`lookaheadAccuracy (${lookaheadAccuracy}) must be finite in [0, 1]`);
	}
	if (!Number.isInteger(topicShiftAtToken) || topicShiftAtToken < -1) {
		throw new RangeError(`topicShiftAtToken (${topicShiftAtToken}) must be an integer >= -1`);
	}
	if (!Number.isInteger(lookaheadLeadLayers) || lookaheadLeadLayers < 0) {
		throw new RangeError("lookaheadLeadLayers must be a non-negative integer");
	}

	let s = seed >>> 0;
	const rand = () => {
		s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
		return s / 0x100000000;
	};

	// Precompute Zipf CDF
	const cdf = new Float64Array(numExpertsPerLayer);
	let sum = 0;
	for (let r = 0; r < numExpertsPerLayer; r++) {
		sum += 1 / Math.pow(r + 1, zipfAlpha);
		cdf[r] = sum;
	}
	for (let r = 0; r < numExpertsPerLayer; r++) cdf[r] = cdf[r]! / sum;

	const sampleRank = () => {
		const u = rand();
		let lo = 0;
		let hi = numExpertsPerLayer - 1;
		while (lo < hi) {
			const mid = (lo + hi) >>> 1;
			if (u <= cdf[mid]!) hi = mid;
			else lo = mid + 1;
		}
		return lo;
	};

	// Per-layer hot-expert permutation (plus shifted permutation for topic-shift testing)
	const makePerm = () => {
		const p = Array.from({ length: numExpertsPerLayer }, (_, i) => i);
		for (let i = p.length - 1; i > 0; i--) {
			const j = Math.floor(rand() * (i + 1));
			const tmp = p[i]!;
			p[i] = p[j]!;
			p[j] = tmp;
		}
		return p;
	};
	const permA = Array.from({ length: numLayers }, () => makePerm());
	const permB = Array.from({ length: numLayers }, () => makePerm());

	const steps: ZipfRoutingStep[] = [];
	for (let t = 0; t < numTokens; t++) {
		const shifted = topicShiftAtToken >= 0 && t >= topicShiftAtToken;
		const perms = shifted ? permB : permA;
		for (let l = 0; l < numLayers; l++) {
			const chosen = new Set<number>();
			let guard = 0;
			while (chosen.size < topK && guard++ < numExpertsPerLayer * 8) {
				chosen.add(perms[l]![sampleRank()]!);
			}
			for (let e = 0; chosen.size < topK && e < numExpertsPerLayer; e++) chosen.add(e);
			steps.push({ tokenIdx: t, layer: l, experts: Array.from(chosen), predictedNext: [] });
		}
	}

	// Attach DSpark lookahead predictions pointing `lookaheadLeadLayers` steps ahead
	for (let i = 0; i < steps.length; i++) {
		const targetIdx = i + lookaheadLeadLayers;
		if (targetIdx >= steps.length) continue;
		const target = steps[targetIdx]!;
		const preds: ExpertPrefetchPrediction[] = [];
		const used = new Set<number>();
		for (let k = 0; k < target.experts.length; k++) {
			let predEid = target.experts[k]!;
			if (rand() > lookaheadAccuracy) {
				predEid = Math.floor(rand() * numExpertsPerLayer);
			}
			if (!used.has(predEid)) {
				used.add(predEid);
				preds.push({ layer: target.layer, expertId: predEid, priority: target.experts.length - k });
			}
		}
		steps[i]!.predictedNext = preds;
	}
	return steps;
}
