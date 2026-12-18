// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Zero-conversion coalesced HTTP 206 Range -> resumable OPFS cache -> 256-byte-aligned multi-bank
// GPUBuffer streaming loader for published `.safetensors` checkpoints (including thinkingmachines/
// Inkling-2-Mini @ fcd43a4: 822 model.llm.* tensors = 18.889 GB skipping 422 model.visual.* tensors,
// plus 54-tensor 635.80 MB mtp.safetensors).
//
// Builds strictly on landed `inference/loader/safetensors.ts` with bounded chunk-sized byte buffers during
// streaming, atomic per-span OPFS commits, SHA-256 self-healing, clean AbortSignal resume, and
// zero-leak GPUBuffer lifecycle management.

import {
	planSafetensorsGpuBanks,
	type GpuBankPlan,
	type GpuBankSlice,
	type ParsedSafetensorsHeader,
	type SafetensorsDType,
} from "./safetensors.ts";

export const DEFAULT_STREAM_CHUNK_BYTES = 16 * 1024 * 1024; // 16 MiB
export const MAX_STREAM_CHUNK_BYTES = 32 * 1024 * 1024; // 32 MiB
export const INKLING_FCD43A4_REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9";
export const INKLING_LLM_LAYERS = 24;
export const INKLING_GLOBAL_LAYERS = new Set<number>([5, 11, 17, 23]);
export const INKLING_LOOP_START = 6;
export const INKLING_LOOP_END = 17;
export const INKLING_MXFP8_LAYERS = new Set<number>([20, 21, 22, 23]);
export const INKLING_ATTN_RES_3WAY_LAYERS = new Set<number>([4, 10, 16, 22]);

export interface SpanTarget {
	sliceName: string;
	spanOffset: number;
	bankIndex: number;
	bankOffset: number;
	byteLength: number;
}

export interface SafetensorsRangeSpan {
	index: number;
	fileStart: number;
	fileEnd: number;
	byteLength: number;
	targets: SpanTarget[];
}

export interface RangePlanOptions {
	/** Maximum bytes per coalesced HTTP 206 / OPFS chunk (4..32 MiB, default 16 MiB). */
	maxChunkBytes?: number;
	/** Optional gap threshold to coalesce tiny skipped holes (default 0 = never fetch skipped bytes). */
	mergeGapBytes?: number;
}

export interface SafetensorsStreamProgress {
	completedSpans: number;
	totalSpans: number;
	loadedBytes: number;
	totalBytes: number;
	cachedBytes: number;
	downloadedBytes: number;
}

export interface SafetensorsStreamOptions extends RangePlanOptions {
	/** Enable OPFS chunk caching (default true when navigator.storage.getDirectory is available). */
	useOpfs?: boolean;
	/** Custom OPFS root directory handle (defaults to navigator.storage.getDirectory()). */
	directory?: FileSystemDirectoryHandle;
	/** Explicit OPFS cache subdirectory name (defaults to deterministic SHA-256 key). */
	cacheKey?: string;
	/** Verify SHA-256 sidecar digest on every OPFS cache read and self-heal on mismatch (default true). */
	verifySha256?: boolean;
	/** AbortSignal for clean cancellation & partial OPFS resume. */
	signal?: AbortSignal;
	/** Custom fetch implementation (useful for unit tests or auth relays). */
	fetchFn?: typeof fetch;
	/** Progress callback fired after each span is uploaded to GPU. */
	onProgress?: (progress: SafetensorsStreamProgress) => void;
}

export interface SafetensorsStreamStats {
	totalSpans: number;
	spansCached: number;
	spansDownloaded: number;
	spansHealed: number;
	totalBytes: number;
	cachedBytes: number;
	downloadedBytes: number;
	elapsedMs: number;
	cacheKey: string;
}

export interface TensorGpuBinding {
	slice: GpuBankSlice;
	buffer: GPUBuffer;
	offset: number;
	size: number;
}

export interface LoadedSafetensorsBanks {
	plan: GpuBankPlan;
	spans: SafetensorsRangeSpan[];
	buffers: GPUBuffer[];
	stats: SafetensorsStreamStats;
	bindingOf(name: string): TensorGpuBinding;
	destroy(): void;
}

/**
 * Coalesce all `GpuBankSlice`s from `planSafetensorsGpuBanks()` into sequential bounded HTTP 206
 * Range spans (`<= maxChunkBytes`), splitting large tensors cleanly across consecutive spans so
 * each fetched chunk is bounded by `maxChunkBytes` and zero bytes from excluded prefixes are ever requested.
 */
export function planSafetensorsRanges(plan: GpuBankPlan, opts: RangePlanOptions = {}): SafetensorsRangeSpan[] {
	const maxChunkBytes = opts.maxChunkBytes ?? DEFAULT_STREAM_CHUNK_BYTES;
	const mergeGapBytes = opts.mergeGapBytes ?? 0;
	if (!Number.isSafeInteger(maxChunkBytes) || maxChunkBytes < 4 || maxChunkBytes > MAX_STREAM_CHUNK_BYTES || maxChunkBytes % 4 !== 0) {
		throw new RangeError(`maxChunkBytes (${maxChunkBytes}) must be a multiple of 4 between 4 and ${MAX_STREAM_CHUNK_BYTES}`);
	}
	if (!Number.isSafeInteger(mergeGapBytes) || mergeGapBytes < 0) {
		throw new RangeError(`mergeGapBytes (${mergeGapBytes}) must be a non-negative safe integer`);
	}

	const ordered = plan.banks
		.flatMap((bank) => bank.slices)
		.filter((s) => s.byteLength > 0)
		.sort((a, b) => a.fileOffset - b.fileOffset);

	const spans: SafetensorsRangeSpan[] = [];
	let curStart = -1;
	let curEnd = -1; // exclusive
	let curTargets: SpanTarget[] = [];

	const flush = () => {
		if (curTargets.length === 0) return;
		const byteLength = curEnd - curStart;
		spans.push({
			index: spans.length,
			fileStart: curStart,
			fileEnd: curEnd - 1,
			byteLength,
			targets: curTargets,
		});
		curStart = -1;
		curEnd = -1;
		curTargets = [];
	};

	for (const slice of ordered) {
		let rem = slice.byteLength;
		let rel = 0;
		while (rem > 0) {
			const filePos = slice.fileOffset + rel;
			if (curTargets.length > 0) {
				const gap = filePos - curEnd;
				if (gap < 0) {
					throw new Error(`Overlapping safetensors slices at "${slice.name}" (fileOffset ${filePos} < ${curEnd})`);
				}
				const avail = maxChunkBytes - (curEnd - curStart) - gap;
				// If this slice will be split across spans, require >= 4 bytes so rel stays 4-byte aligned for WebGPU writeBuffer.
				if (gap > mergeGapBytes || avail <= 0 || (avail < rem && avail < 4)) {
					flush();
				}
			}

			if (curTargets.length === 0) {
				curStart = filePos;
				curEnd = filePos;
			}
			const spanOffset = filePos - curStart;
			const space = maxChunkBytes - spanOffset;
			const take = rem <= space ? rem : space - (space % 4);
			curTargets.push({
				sliceName: slice.name,
				spanOffset,
				bankIndex: slice.bankIndex,
				bankOffset: slice.bankOffset + rel,
				byteLength: take,
			});
			curEnd = filePos + take;
			rel += take;
			rem -= take;
			if (rem > 0 || curEnd - curStart >= maxChunkBytes) flush();
		}
	}
	flush();
	return spans;
}

async function sha256Hex(data: Uint8Array<ArrayBuffer> | string): Promise<string> {
	const bytes = typeof data === "string" ? new TextEncoder().encode(data) : data;
	const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
	return Array.from(digest, (b) => b.toString(16).padStart(2, "0")).join("");
}

/** Deterministic OPFS cache key scoped to URL, file size, header size, chunk/gap config, and selected tensor layout. */
export async function computeSafetensorsCacheKey(
	url: string,
	header: ParsedSafetensorsHeader,
	plan: GpuBankPlan,
	maxChunkBytes: number,
	mergeGapBytes = 0,
): Promise<string> {
	const sliceSig = plan.banks
		.flatMap((bank) => bank.slices)
		.map((s) => `${s.name}:${s.fileOffset}:${s.byteLength}`)
		.sort()
		.join(",");
	const sig = [
		"st-v2",
		url,
		String(header.totalFileBytes ?? -1),
		String(header.headerByteLength),
		String(maxChunkBytes),
		String(mergeGapBytes),
		String(plan.includedCount),
		String(plan.includedBytes),
		String(plan.banks.length),
		sliceSig,
	].join("|");
	return (await sha256Hex(sig)).slice(0, 32);
}

function spanFileName(span: SafetensorsRangeSpan): string {
	return `span_${String(span.index).padStart(5, "0")}_${span.fileStart}_${span.byteLength}.bin`;
}

function spanHashName(span: SafetensorsRangeSpan): string {
	return `span_${String(span.index).padStart(5, "0")}_${span.fileStart}_${span.byteLength}.sha256`;
}

function abortReason(signal: AbortSignal): unknown {
	return signal.reason !== undefined ? signal.reason : new DOMException("The operation was aborted.", "AbortError");
}

function awaitWithAbort<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
	if (!signal) return promise;
	if (signal.aborted) {
		promise.catch(() => {});
		return Promise.reject(abortReason(signal));
	}
	return new Promise<T>((resolve, reject) => {
		const onAbort = () => {
			promise.catch(() => {});
			reject(abortReason(signal));
		};
		signal.addEventListener("abort", onAbort, { once: true });
		promise.then(
			(value) => {
				signal.removeEventListener("abort", onAbort);
				resolve(value);
			},
			(err) => {
				signal.removeEventListener("abort", onAbort);
				reject(err);
			},
		);
	});
}

function pushDualScopes(device: GPUDevice): void {
	device.pushErrorScope("out-of-memory");
	try {
		device.pushErrorScope("validation");
	} catch (err) {
		try {
			device.popErrorScope().catch(() => {});
		} catch {
			// Best-effort unwind of outer out-of-memory scope.
		}
		throw err;
	}
}

function popDualScopes(
	device: GPUDevice,
	suppressPopThrow: boolean,
): { valP: Promise<GPUError | null>; oomP: Promise<GPUError | null> } {
	let valP: Promise<GPUError | null> | null = null;
	let oomP: Promise<GPUError | null> | null = null;
	let firstErr: unknown;
	let hasErr = false;
	try {
		valP = device.popErrorScope();
		valP.catch(() => {});
	} catch (err) {
		firstErr = err;
		hasErr = true;
	}
	try {
		oomP = device.popErrorScope();
		oomP.catch(() => {});
	} catch (err) {
		if (!hasErr) {
			firstErr = err;
			hasErr = true;
		}
	}
	if (hasErr && !suppressPopThrow) throw firstErr;
	return {
		valP: valP ?? Promise.resolve(null),
		oomP: oomP ?? Promise.resolve(null),
	};
}

function destroyBuffers(buffers: readonly GPUBuffer[]): void {
	for (const b of buffers) {
		try {
			b.destroy();
		} catch {
			// Isolate teardown so one failing destroy() never leaks remaining banks or masks primary errors.
		}
	}
}

async function readOpfsSpan(
	dir: FileSystemDirectoryHandle,
	span: SafetensorsRangeSpan,
	verifySha256: boolean,
): Promise<{ bytes: Uint8Array<ArrayBuffer> | null; corrupted: boolean }> {
	let file: File;
	try {
		file = await (await dir.getFileHandle(spanFileName(span))).getFile();
	} catch (err) {
		if (err instanceof DOMException && err.name === "NotFoundError") return { bytes: null, corrupted: false };
		throw err;
	}
	if (file.size !== span.byteLength) return { bytes: null, corrupted: true };
	const bytes = new Uint8Array(await file.arrayBuffer());
	if (bytes.byteLength !== span.byteLength) return { bytes: null, corrupted: true };
	if (!verifySha256) return { bytes, corrupted: false };

	let expectedDigest: string;
	try {
		const hf = await (await dir.getFileHandle(spanHashName(span))).getFile();
		if (hf.size < 64 || hf.size > 66) return { bytes: null, corrupted: true };
		expectedDigest = (await hf.text()).trim().toLowerCase();
	} catch (err) {
		if (err instanceof DOMException && err.name === "NotFoundError") return { bytes: null, corrupted: true };
		throw err;
	}
	if (!/^[a-f0-9]{64}$/.test(expectedDigest)) return { bytes: null, corrupted: true };
	const actual = await sha256Hex(bytes);
	if (actual !== expectedDigest) return { bytes: null, corrupted: true };
	return { bytes, corrupted: false };
}

async function writeOpfsSpan(
	dir: FileSystemDirectoryHandle,
	span: SafetensorsRangeSpan,
	bytes: Uint8Array<ArrayBuffer>,
	writeHash: boolean,
	signal?: AbortSignal,
): Promise<void> {
	signal?.throwIfAborted();
	const binName = spanFileName(span);
	const hashName = spanHashName(span);
	const cleanupPartial = async () => {
		await dir.removeEntry(hashName).catch(() => {});
		await dir.removeEntry(binName).catch(() => {});
	};
	await awaitWithAbort(dir.removeEntry(hashName).catch(() => {}), signal);
	let activeWriter: FileSystemWritableFileStream | null = null;
	const onAbort = () => {
		const w = activeWriter;
		activeWriter = null;
		if (w) void w.abort().catch(() => {});
	};
	signal?.addEventListener("abort", onAbort, { once: true });
	try {
		const fh = await awaitWithAbort(dir.getFileHandle(binName, { create: true }), signal);
		const writer = await awaitWithAbort(fh.createWritable(), signal);
		activeWriter = writer;
		try {
			await awaitWithAbort(writer.write(bytes), signal);
			await awaitWithAbort(writer.close(), signal);
			activeWriter = null;
		} catch (err) {
			activeWriter = null;
			const abortP = writer.abort().catch(() => {});
			if (!signal?.aborted) await abortP;
			throw err;
		}
		if (writeHash) {
			const digest = await awaitWithAbort(sha256Hex(bytes), signal);
			const hh = await awaitWithAbort(dir.getFileHandle(hashName, { create: true }), signal);
			const hw = await awaitWithAbort(hh.createWritable(), signal);
			activeWriter = hw;
			try {
				await awaitWithAbort(hw.write(digest), signal);
				await awaitWithAbort(hw.close(), signal);
				activeWriter = null;
			} catch (err) {
				activeWriter = null;
				const abortP = hw.abort().catch(() => {});
				if (!signal?.aborted) await abortP;
				throw err;
			}
		}
	} catch (err) {
		const cleanP = cleanupPartial();
		if (!signal?.aborted) await cleanP;
		throw err;
	} finally {
		signal?.removeEventListener("abort", onAbort);
	}
}

async function fetchRangeSpan(
	url: string,
	span: SafetensorsRangeSpan,
	file: { total: number | null },
	fetchFn: typeof fetch,
	signal?: AbortSignal,
): Promise<Uint8Array<ArrayBuffer>> {
	signal?.throwIfAborted();
	let abortedBeforeFetch = false;
	const onFetchAbort = () => {
		abortedBeforeFetch = true;
	};
	signal?.addEventListener("abort", onFetchAbort, { once: true });
	let response: Response;
	try {
		const fetchP = fetchFn(url, {
			headers: { Range: `bytes=${span.fileStart}-${span.fileEnd}` },
			signal,
		});
		fetchP.then(
			(lateRes) => {
				if (abortedBeforeFetch && lateRes?.body && !lateRes.body.locked) {
					void lateRes.body.cancel(signal?.reason).catch(() => {});
				}
			},
			() => {},
		);
		response = await awaitWithAbort(fetchP, signal);
	} finally {
		signal?.removeEventListener("abort", onFetchAbort);
	}
	let bodyHasReader = false;
	try {
		if (response.status !== 206) {
			throw new Error(`Expected HTTP 206 for span ${span.index} (${span.fileStart}-${span.fileEnd}), got ${response.status}`);
		}
		const cr = response.headers.get("Content-Range") ?? "";
		const m = /^bytes (\d+)-(\d+)\/(\d+)$/.exec(cr);
		const first = Number(m?.[1]);
		const last = Number(m?.[2]);
		const total = Number(m?.[3]);
		if (
			!m ||
			![first, last, total].every(Number.isSafeInteger) ||
			first !== span.fileStart ||
			last !== span.fileEnd ||
			total <= span.fileEnd ||
			(file.total !== null && total !== file.total)
		) {
			throw new Error(`Invalid Content-Range "${cr}" for span ${span.index} (${span.fileStart}-${span.fileEnd})`);
		}
		file.total ??= total;
		const cl = response.headers.get("Content-Length");
		if (cl !== null && (!/^\d+$/.test(cl) || Number(cl) !== span.byteLength)) {
			throw new Error(`Content-Length "${cl}" != expected ${span.byteLength} on span ${span.index}`);
		}
		if (!response.body) throw new Error(`Missing response body for span ${span.index}`);
		const out = new Uint8Array(span.byteLength);
		const reader = response.body.getReader();
		bodyHasReader = true;
		let received = 0;
		let complete = false;
		let readerCancelled = false;
		const triggerCancel = () => {
			if (readerCancelled) return;
			readerCancelled = true;
			void reader.cancel(signal?.aborted ? signal.reason : undefined).catch(() => {});
		};
		const onAbort = () => {
			void triggerCancel();
		};
		if (signal) {
			if (signal.aborted) {
				void triggerCancel();
				try {
					reader.releaseLock();
				} catch {
					// Best-effort lock release.
				}
				throw abortReason(signal);
			}
			signal.addEventListener("abort", onAbort, { once: true });
		}
		try {
			while (true) {
				const next = await awaitWithAbort(reader.read(), signal);
				if (next.done) {
					complete = true;
					break;
				}
				const chunk = next.value;
				if (!chunk || chunk.byteLength === 0) continue;
				if (chunk.byteLength > span.byteLength - received) {
					throw new Error(`Span ${span.index} response exceeded ${span.byteLength} bytes`);
				}
				out.set(chunk, received);
				received += chunk.byteLength;
			}
		} finally {
			signal?.removeEventListener("abort", onAbort);
			// Cancellation may stall. Release the reader so the loader can destroy its GPU banks.
			if (!complete) triggerCancel();
			try {
				reader.releaseLock();
			} catch {
				// Best-effort lock release; never mask primary error.
			}
		}
		if (received !== span.byteLength) {
			throw new Error(`Span ${span.index} truncated: got ${received}/${span.byteLength} bytes`);
		}
		return out;
	} catch (err) {
		if (!bodyHasReader && response.body && !response.body.locked) {
			void response.body.cancel(signal?.aborted ? signal.reason : undefined).catch(() => {});
		}
		throw err;
	}
}

/**
 * Scatter one coalesced span buffer into its exact 256-byte-aligned `GPUBuffer` targets.
 * Handles arbitrary `spanOffset` alignment and non-4-byte trailing tails safely without corrupting
 * adjacent slices (each slice in `planSafetensorsGpuBanks` is padded to >= 256 bytes).
 */
function scatterSpanToGpu(
	device: GPUDevice,
	buffers: readonly GPUBuffer[],
	span: SafetensorsRangeSpan,
	bytes: Uint8Array<ArrayBuffer>,
): void {
	for (const t of span.targets) {
		const dst = buffers[t.bankIndex]!;
		const alignedLen = t.byteLength - (t.byteLength % 4);
		if (alignedLen > 0) {
			// WebGPU queue.writeBuffer requires dataOffset to be a multiple of 4 when using a TypedArray view
			// with byteOffset, or slice a clean aligned Uint8Array when spanOffset is not 4-byte aligned.
			if ((bytes.byteOffset + t.spanOffset) % 4 === 0) {
				device.queue.writeBuffer(dst, t.bankOffset, bytes.buffer, bytes.byteOffset + t.spanOffset, alignedLen);
			} else {
				const copy = bytes.slice(t.spanOffset, t.spanOffset + alignedLen);
				device.queue.writeBuffer(dst, t.bankOffset, copy.buffer, 0, alignedLen);
			}
		}
		const tailLen = t.byteLength - alignedLen;
		if (tailLen > 0) {
			// Safe because every bank slice is padded to alignBytes (>= 256) and tail only occurs at slice end.
			const tail = new Uint8Array(4);
			tail.set(bytes.subarray(t.spanOffset + alignedLen, t.spanOffset + t.byteLength));
			device.queue.writeBuffer(dst, t.bankOffset + alignedLen, tail.buffer, 0, 4);
		}
	}
}

function assertSafeCacheKey(cacheKey: string): void {
	if (typeof cacheKey !== "string" || !cacheKey || cacheKey === "." || cacheKey === ".." || /[\/\\]/.test(cacheKey)) {
		throw new Error(`Unsafe OPFS cacheKey: ${String(cacheKey)}`);
	}
}

/** Delete an OPFS safetensors cache directory cleanly. */
export async function clearSafetensorsOpfsCache(
	cacheKey: string,
	directory?: FileSystemDirectoryHandle,
): Promise<boolean> {
	assertSafeCacheKey(cacheKey);
	const root = directory ?? (await navigator.storage.getDirectory());
	let parent: FileSystemDirectoryHandle;
	try {
		parent = await root.getDirectoryHandle("safetensors-cache");
	} catch (err) {
		if (err instanceof DOMException && err.name === "NotFoundError") return false;
		throw err;
	}
	try {
		await parent.removeEntry(cacheKey, { recursive: true });
		return true;
	} catch (err) {
		if (err instanceof DOMException && err.name === "NotFoundError") return false;
		throw err;
	}
}

/**
 * Stream a planned subset of a remote `.safetensors` file via coalesced HTTP 206 Range requests
 * through a resumable OPFS span cache directly into 256-byte-aligned multi-bank `GPUBuffer`s.
 */
export async function streamSafetensorsToGpu(
	device: GPUDevice,
	url: string,
	header: ParsedSafetensorsHeader,
	plan: GpuBankPlan,
	opts: SafetensorsStreamOptions = {},
): Promise<LoadedSafetensorsBanks> {
	const t0 = performance.now();
	const maxChunkBytes = opts.maxChunkBytes ?? DEFAULT_STREAM_CHUNK_BYTES;
	const verifySha256 = opts.verifySha256 ?? true;
	const fetchFn = opts.fetchFn ?? fetch;
	const { signal, onProgress } = opts;

	signal?.throwIfAborted();
	const mergeGapBytes = opts.mergeGapBytes ?? 0;
	const spans = planSafetensorsRanges(plan, { maxChunkBytes, mergeGapBytes });
	const cacheKey =
		opts.cacheKey ?? (await awaitWithAbort(computeSafetensorsCacheKey(url, header, plan, maxChunkBytes, mergeGapBytes), signal));

	const wantOpfs = opts.useOpfs ?? (typeof navigator !== "undefined" && typeof navigator.storage?.getDirectory === "function");
	let cacheDir: FileSystemDirectoryHandle | null = null;
	if (wantOpfs) {
		assertSafeCacheKey(cacheKey);
		const root = opts.directory ?? (await awaitWithAbort(navigator.storage.getDirectory(), signal));
		const parent = await awaitWithAbort(root.getDirectoryHandle("safetensors-cache", { create: true }), signal);
		cacheDir = await awaitWithAbort(parent.getDirectoryHandle(cacheKey, { create: true }), signal);
	}
	signal?.throwIfAborted();

	const buffers: GPUBuffer[] = [];
	const file = { total: header.totalFileBytes };
	try {
		const maxBuf = Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize);
		for (const bank of plan.banks) {
			if (bank.byteLength > maxBuf) {
				throw new RangeError(`Bank ${bank.bankIndex} (${bank.byteLength} B) exceeds device limit (${maxBuf} B)`);
			}
		}
		pushDualScopes(device);
		let allocPrimaryThrown = false;
		let allocScopes!: { valP: Promise<GPUError | null>; oomP: Promise<GPUError | null> };
		try {
			for (const bank of plan.banks) {
				const size = Math.max(4, Math.ceil(bank.byteLength / 4) * 4);
				buffers.push(
					device.createBuffer({
						label: `safetensors_bank_${bank.bankIndex}`,
						size,
						usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
					}),
				);
			}
		} catch (err) {
			allocPrimaryThrown = true;
			throw err;
		} finally {
			allocScopes = popDualScopes(device, allocPrimaryThrown);
		}
		const [allocValErr, allocOomErr] = await awaitWithAbort(Promise.all([allocScopes.valP, allocScopes.oomP]), signal);
		const allocErr = allocOomErr ?? allocValErr;
		if (allocErr) throw new Error(`GPU bank allocation failed: ${allocErr.message}`);
		signal?.throwIfAborted();

		const totalBytes = spans.reduce((s, sp) => s + sp.byteLength, 0);
		let loadedBytes = 0;
		let cachedBytes = 0;
		let downloadedBytes = 0;
		let spansCached = 0;
		let spansDownloaded = 0;
		let spansHealed = 0;

		for (let i = 0; i < spans.length; i++) {
			signal?.throwIfAborted();
			const span = spans[i]!;
			let bytes: Uint8Array<ArrayBuffer> | null = null;
			let wasCorrupted = false;
			if (cacheDir) {
				try {
					const cached = await awaitWithAbort(readOpfsSpan(cacheDir, span, verifySha256), signal);
					wasCorrupted = cached.corrupted;
					bytes = cached.bytes;
				} catch (err) {
					if (signal?.aborted) throw err;
					// Transient OPFS read/lock error: fall back cleanly to HTTP Range.
					bytes = null;
				}
			}
			if (bytes) {
				cachedBytes += span.byteLength;
				spansCached++;
			} else {
				bytes = await fetchRangeSpan(url, span, file, fetchFn, signal);
				signal?.throwIfAborted();
				if (cacheDir) {
					try {
						await writeOpfsSpan(cacheDir, span, bytes, verifySha256, signal);
					} catch (err) {
						if (signal?.aborted) throw err;
						// QuotaExceededError or OPFS lock failure: continue uploading to GPU without failing load.
						cacheDir = null;
					}
				}
				if (wasCorrupted && cacheDir !== null) spansHealed++;
				downloadedBytes += span.byteLength;
				spansDownloaded++;
			}

			// Push and pop GPU error scopes synchronously around scatterSpanToGpu only so network/OPFS/fence awaits
			// never hold scopes open on the shared device stack or let unrelated GPU errors mask client aborts.
			pushDualScopes(device);
			let uploadPrimaryThrown = false;
			let uploadScopes!: { valP: Promise<GPUError | null>; oomP: Promise<GPUError | null> };
			try {
				scatterSpanToGpu(device, buffers, span, bytes);
			} catch (err) {
				uploadPrimaryThrown = true;
				throw err;
			} finally {
				uploadScopes = popDualScopes(device, uploadPrimaryThrown);
			}
			const workDoneP = device.queue.onSubmittedWorkDone();
			workDoneP.catch(() => {});
			const [, uploadValErr, uploadOomErr] = await awaitWithAbort(
				Promise.all([workDoneP, uploadScopes.valP, uploadScopes.oomP]),
				signal,
			);
			const uploadErr = uploadOomErr ?? uploadValErr;
			if (uploadErr) throw new Error(`GPU bank upload failed: ${uploadErr.message}`);
			signal?.throwIfAborted();

			loadedBytes += span.byteLength;
			onProgress?.({
				completedSpans: i + 1,
				totalSpans: spans.length,
				loadedBytes,
				totalBytes,
				cachedBytes,
				downloadedBytes,
			});
		}

		const elapsedMs = performance.now() - t0;
		const stats: SafetensorsStreamStats = {
			totalSpans: spans.length,
			spansCached,
			spansDownloaded,
			spansHealed,
			totalBytes,
			cachedBytes,
			downloadedBytes,
			elapsedMs,
			cacheKey,
		};

		let destroyed = false;
		return {
			plan,
			spans,
			buffers,
			stats,
			bindingOf(name: string): TensorGpuBinding {
				if (destroyed) throw new Error("LoadedSafetensorsBanks has been destroyed");
				const slice = plan.byName.get(name);
				if (!slice) throw new Error(`Tensor "${name}" not found in loaded GPU bank plan`);
				return {
					slice,
					buffer: buffers[slice.bankIndex]!,
					offset: slice.bankOffset,
					size: slice.byteLength,
				};
			},
			destroy() {
				if (destroyed) return;
				destroyed = true;
				destroyBuffers(buffers);
			},
		};
	} catch (err) {
		destroyBuffers(buffers);
		throw err;
	}
}

// ------------------------------------------------------------------ Published Inkling 2 Mini Schema & Binding Map

export interface ExpectedTensorSpec {
	dtype: SafetensorsDType;
	shape: number[];
}

/** Exact expected 822 `model.llm.*` tensor schema of published `thinkingmachines/Inkling-2-Mini @ fcd43a4`. */
export function expectedInklingLlmTensorSpecs(): Map<string, ExpectedTensorSpec> {
	const m = new Map<string, ExpectedTensorSpec>();
	const H = 2304;
	const V = 201024;
	const Q = 3072;
	const KV = 1024;
	const E = 128;

	m.set("model.llm.embed.weight", { dtype: "BF16", shape: [V, H] });
	m.set("model.llm.embed_norm.weight", { dtype: "BF16", shape: [H] });
	m.set("model.llm.norm.weight", { dtype: "BF16", shape: [H] });
	m.set("model.llm.unembed.weight", { dtype: "BF16", shape: [V, H] });
	m.set("model.llm.middle_cycle_cross_pass_queries", { dtype: "F32", shape: [24, H] });
	m.set("model.llm.middle_cycle_cross_pass_kv_queries", { dtype: "F32", shape: [24, H] });
	m.set("model.llm.attn_res.output_query", { dtype: "F32", shape: [H] });

	for (let l = 0; l < INKLING_LLM_LAYERS; l++) {
		if (l < 23) {
			m.set(`model.llm.attn_res.attn_queries.${l}`, {
				dtype: "F32",
				shape: INKLING_ATTN_RES_3WAY_LAYERS.has(l) ? [3, H] : [H],
			});
		}
		m.set(`model.llm.attn_res.mlp_queries.${l}`, { dtype: "F32", shape: [H] });

		const p = `model.llm.layers.${l}`;
		const isGlobal = INKLING_GLOBAL_LAYERS.has(l);
		const isLoop = l >= INKLING_LOOP_START && l <= INKLING_LOOP_END;
		const isMxfp8 = INKLING_MXFP8_LAYERS.has(l);

		if (isGlobal) {
			m.set(`${p}.q_input_norm.weight`, { dtype: "BF16", shape: [H] });
			m.set(`${p}.k_input_norm.weight`, { dtype: "BF16", shape: [H] });
			m.set(`${p}.v_input_norm.weight`, { dtype: "BF16", shape: [H] });
			m.set(`${p}.attn.k_sconv.static_w`, { dtype: "BF16", shape: [4, KV] });
			m.set(`${p}.attn.k_sconv.weight_proj`, { dtype: "BF16", shape: [32, H] });
			m.set(`${p}.attn.v_sconv.static_w`, { dtype: "BF16", shape: [4, KV] });
			m.set(`${p}.attn.v_sconv.weight_proj`, { dtype: "BF16", shape: [32, H] });
		} else {
			m.set(`${p}.attn_norm.weight`, { dtype: "BF16", shape: [H] });
			m.set(`${p}.attn.k_sconv.weight`, { dtype: "BF16", shape: [KV, 1, 4] });
			m.set(`${p}.attn.v_sconv.weight`, { dtype: "BF16", shape: [KV, 1, 4] });
		}

		m.set(`${p}.attn_sconv.weight`, { dtype: "BF16", shape: [H, 1, 4] });
		m.set(`${p}.attn.attn_sink_proj.weight`, { dtype: "BF16", shape: [24, H] });
		m.set(`${p}.attn.gate_attn.weight`, { dtype: "BF16", shape: [Q, H] });
		m.set(`${p}.attn.q_l2_clip.scale`, { dtype: "BF16", shape: [24, 128] });
		m.set(`${p}.attn.rel_l2_clip.scale`, { dtype: "BF16", shape: [24, 16] });
		m.set(`${p}.attn.rel_logits_proj.proj`, { dtype: "BF16", shape: [16, KV] });
		m.set(`${p}.attn.wq_du.weight`, { dtype: "BF16", shape: [Q, H] });
		m.set(`${p}.attn.wk_dv.weight`, { dtype: "BF16", shape: [KV, H] });
		m.set(`${p}.attn.wv_dv.weight`, { dtype: "BF16", shape: [KV, H] });
		m.set(`${p}.attn.wr_du.weight`, { dtype: "BF16", shape: [384, H] });
		m.set(`${p}.attn.wo_ud.weight`, { dtype: "BF16", shape: [H, Q] });
		m.set(`${p}.mlp_norm.weight`, { dtype: "BF16", shape: [H] });
		m.set(`${p}.mlp_sconv.weight`, { dtype: "BF16", shape: [H, 1, 4] });
		m.set(`${p}.mlp.gate.weight`, { dtype: "BF16", shape: [E, H] });
		m.set(`${p}.mlp.gate.bias`, { dtype: "F32", shape: [E] });

		if (isLoop) {
			for (const role of ["attn", "k", "v", "mlp"] as const) {
				m.set(`${p}.controllers.${role}.down_weight`, { dtype: "BF16", shape: [64, 4608] });
				m.set(`${p}.controllers.${role}.forget_weight`, { dtype: "BF16", shape: [H, 64] });
				m.set(`${p}.controllers.${role}.gain_weight`, { dtype: "BF16", shape: [H, 64] });
			}
		}

		if (isMxfp8) {
			m.set(`${p}.mlp.experts.w13_weight`, { dtype: "F8_E4M3", shape: [E, H, 2304] });
			m.set(`${p}.mlp.experts.w13_weight_scale`, { dtype: "U8", shape: [E, H, 72] });
			m.set(`${p}.mlp.experts.w2_weight`, { dtype: "F8_E4M3", shape: [E, H, 1152] });
			m.set(`${p}.mlp.experts.w2_weight_scale`, { dtype: "U8", shape: [E, H, 36] });
		} else {
			m.set(`${p}.mlp.experts.w13_weight`, { dtype: "U8", shape: [E, H, 1152] });
			m.set(`${p}.mlp.experts.w13_weight_scale`, { dtype: "F8_E4M3", shape: [E, H, 144] });
			m.set(`${p}.mlp.experts.w13_weight_amax`, { dtype: "F32", shape: [E] });
			m.set(`${p}.mlp.experts.w13_weight_outer_scale_denominator`, { dtype: "F32", shape: [1] });
			m.set(`${p}.mlp.experts.w2_weight`, { dtype: "U8", shape: [E, H, 576] });
			m.set(`${p}.mlp.experts.w2_weight_scale`, { dtype: "F8_E4M3", shape: [E, H, 72] });
			m.set(`${p}.mlp.experts.w2_weight_amax`, { dtype: "F32", shape: [E] });
			m.set(`${p}.mlp.experts.w2_weight_outer_scale_denominator`, { dtype: "F32", shape: [1] });
		}
	}
	return m;
}

export interface InklingLlmValidation {
	valid: boolean;
	expectedCount: number;
	llmTensorCount: number;
	skippedVisualCount: number;
	llmBytes: number;
	skippedVisualBytes: number;
	missing: string[];
	unexpected: string[];
	mismatches: string[];
	bankPlan2GiB: GpuBankPlan;
	bankPlan4GiB: GpuBankPlan;
	coalescedSpans32MiB: number;
}

/** Validate a full published Inkling 2 Mini `.safetensors` header against all 822 `model.llm.*` specs. */
export function validateInklingLlmHeader(
	header: ParsedSafetensorsHeader,
	quantModes?: Map<number, "nvfp4" | "mxfp8">,
): InklingLlmValidation {
	const expected = expectedInklingLlmTensorSpecs();
	const missing: string[] = [];
	const unexpected: string[] = [];
	const mismatches: string[] = [];

	let llmTensorCount = 0;
	let skippedVisualCount = 0;
	let llmBytes = 0;
	let skippedVisualBytes = 0;

	for (const [name, entry] of header.tensors) {
		if (!name.startsWith("model.llm.")) {
			skippedVisualCount++;
			skippedVisualBytes += entry.byteLength;
			continue;
		}
		llmTensorCount++;
		llmBytes += entry.byteLength;
		if (!expected.has(name)) unexpected.push(name);
	}

	for (const [name, spec] of expected) {
		const entry = header.tensors.get(name);
		if (!entry) {
			missing.push(name);
			continue;
		}
		if (entry.dtype !== spec.dtype) {
			mismatches.push(`${name}: dtype ${entry.dtype} != ${spec.dtype}`);
		} else if (entry.shape.length !== spec.shape.length || entry.shape.some((d, i) => d !== spec.shape[i])) {
			mismatches.push(`${name}: shape [${entry.shape.join(",")}] != [${spec.shape.join(",")}]`);
		}
	}

	if (quantModes) {
		for (let l = 0; l < INKLING_LLM_LAYERS; l++) {
			const want = INKLING_MXFP8_LAYERS.has(l) ? "mxfp8" : "nvfp4";
			const got = quantModes.get(l);
			if (got !== want) mismatches.push(`layer.${l}.precision: ${String(got)} != ${want}`);
		}
	}

	const bankPlan2GiB = planSafetensorsGpuBanks(header, {
		includePrefixes: ["model.llm."],
		maxBufferBytes: 2 * 1024 * 1024 * 1024 - 256,
	});
	const bankPlan4GiB = planSafetensorsGpuBanks(header, {
		includePrefixes: ["model.llm."],
		maxBufferBytes: 4 * 1024 * 1024 * 1024 - 256,
	});
	const coalescedSpans32MiB = planSafetensorsRanges(bankPlan2GiB, { maxChunkBytes: MAX_STREAM_CHUNK_BYTES }).length;

	return {
		valid: missing.length === 0 && unexpected.length === 0 && mismatches.length === 0,
		expectedCount: expected.size,
		llmTensorCount,
		skippedVisualCount,
		llmBytes,
		skippedVisualBytes,
		missing,
		unexpected,
		mismatches,
		bankPlan2GiB,
		bankPlan4GiB,
		coalescedSpans32MiB,
	};
}

export interface InklingLayerBindings {
	layer: number;
	isGlobal: boolean;
	isLoop: boolean;
	precision: "nvfp4" | "mxfp8";
	wq: TensorGpuBinding;
	wk: TensorGpuBinding;
	wv: TensorGpuBinding;
	wr: TensorGpuBinding;
	wo: TensorGpuBinding;
	gateAttn: TensorGpuBinding;
	sinkProj: TensorGpuBinding;
	qClip: TensorGpuBinding;
	relClip: TensorGpuBinding;
	relProj: TensorGpuBinding;
	attnSconv: TensorGpuBinding;
	mlpNorm: TensorGpuBinding;
	mlpSconv: TensorGpuBinding;
	routerWeight: TensorGpuBinding;
	routerBias: TensorGpuBinding;
	w13Weight: TensorGpuBinding;
	w13Scale: TensorGpuBinding;
	w2Weight: TensorGpuBinding;
	w2Scale: TensorGpuBinding;
	w13Amax?: TensorGpuBinding;
	w13OuterDenom?: TensorGpuBinding;
	w2Amax?: TensorGpuBinding;
	w2OuterDenom?: TensorGpuBinding;
}

export interface InklingBindingMap {
	embed: TensorGpuBinding;
	embedNorm: TensorGpuBinding;
	finalNorm: TensorGpuBinding;
	unembed: TensorGpuBinding;
	crossPassQueries: TensorGpuBinding;
	crossPassKvQueries: TensorGpuBinding;
	attnResOutputQuery: TensorGpuBinding;
	layers: InklingLayerBindings[];
}

/** Resolve a loaded Inkling 2 Mini `LoadedSafetensorsBanks` into typed 256B-aligned `TensorGpuBinding`s. */
export function buildInklingBindingMap(loaded: LoadedSafetensorsBanks): InklingBindingMap {
	const b = (name: string) => loaded.bindingOf(name);
	const layers: InklingLayerBindings[] = [];
	for (let l = 0; l < INKLING_LLM_LAYERS; l++) {
		const p = `model.llm.layers.${l}`;
		const isMxfp8 = INKLING_MXFP8_LAYERS.has(l);
		const row: InklingLayerBindings = {
			layer: l,
			isGlobal: INKLING_GLOBAL_LAYERS.has(l),
			isLoop: l >= INKLING_LOOP_START && l <= INKLING_LOOP_END,
			precision: isMxfp8 ? "mxfp8" : "nvfp4",
			wq: b(`${p}.attn.wq_du.weight`),
			wk: b(`${p}.attn.wk_dv.weight`),
			wv: b(`${p}.attn.wv_dv.weight`),
			wr: b(`${p}.attn.wr_du.weight`),
			wo: b(`${p}.attn.wo_ud.weight`),
			gateAttn: b(`${p}.attn.gate_attn.weight`),
			sinkProj: b(`${p}.attn.attn_sink_proj.weight`),
			qClip: b(`${p}.attn.q_l2_clip.scale`),
			relClip: b(`${p}.attn.rel_l2_clip.scale`),
			relProj: b(`${p}.attn.rel_logits_proj.proj`),
			attnSconv: b(`${p}.attn_sconv.weight`),
			mlpNorm: b(`${p}.mlp_norm.weight`),
			mlpSconv: b(`${p}.mlp_sconv.weight`),
			routerWeight: b(`${p}.mlp.gate.weight`),
			routerBias: b(`${p}.mlp.gate.bias`),
			w13Weight: b(`${p}.mlp.experts.w13_weight`),
			w13Scale: b(`${p}.mlp.experts.w13_weight_scale`),
			w2Weight: b(`${p}.mlp.experts.w2_weight`),
			w2Scale: b(`${p}.mlp.experts.w2_weight_scale`),
		};
		if (!isMxfp8) {
			row.w13Amax = b(`${p}.mlp.experts.w13_weight_amax`);
			row.w13OuterDenom = b(`${p}.mlp.experts.w13_weight_outer_scale_denominator`);
			row.w2Amax = b(`${p}.mlp.experts.w2_weight_amax`);
			row.w2OuterDenom = b(`${p}.mlp.experts.w2_weight_outer_scale_denominator`);
		}
		layers.push(row);
	}
	return {
		embed: b("model.llm.embed.weight"),
		embedNorm: b("model.llm.embed_norm.weight"),
		finalNorm: b("model.llm.norm.weight"),
		unembed: b("model.llm.unembed.weight"),
		crossPassQueries: b("model.llm.middle_cycle_cross_pass_queries"),
		crossPassKvQueries: b("model.llm.middle_cycle_cross_pass_kv_queries"),
		attnResOutputQuery: b("model.llm.attn_res.output_query"),
		layers,
	};
}
