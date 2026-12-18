// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/loader/inkling-cpu-embed.ts
//
// Track B (`2b.10`, purely additive in `inference/loader/` — zero edits to
// `inkling-real-engine.ts` or `inkling-spec-engine.ts`):
//
// CPU-indexed `model.llm.embed.weight` lookup (-883.406 MiB GPU VRAM) + reusable GPU
// `queue.writeBuffer` uploader (`<= 4.500 KiB/token` for K=1, `K * 4.500 KiB` for K-step)
// with bit-exact (`0.0e+0`, zero IEEE-754 u32 bit mismatches) parity against landed GPU
// `BF16_EMBED_LOOKUP_WGSL` (`inference/webgpu/bf16-dense.ts`) across full-vocab edge tokens
// `[0..201,023]` and standalone 16 GB profile integration proving 0 OPFS spills at 32K under
// `<= 9.50 GiB`.

import { bf16BitsToFloat, HIDDEN_SIZE } from "../webgpu/bf16-dense.ts";
import { fromF16Bits } from "../webgpu/q4.ts";
import {
	planInkling16GbProfile,
	PUBLISHED_EMBED_BF16_BYTES,
	PUBLISHED_V_PADDED,
	PUBLISHED_V_UNPADDED,
	type Inkling16GbProfileId,
	type Inkling16GbProfilePlan,
} from "./inkling-16gb-profile.ts";
import type { ParsedSafetensorsHeader, SafetensorsTensorEntry } from "./safetensors.ts";

// ------------------------------------------------------------------ 1. Constants & Types

export const INKLING_EMBED_TENSOR_NAME = "model.llm.embed.weight" as const;
export const INKLING_EMBED_VOCAB_PADDED = PUBLISHED_V_PADDED; // 201,024
export const INKLING_EMBED_VOCAB_ACTIVE = PUBLISHED_V_UNPADDED; // 200,058
export const INKLING_EMBED_HIDDEN = HIDDEN_SIZE; // 2,304
export const INKLING_EMBED_BYTES_PER_ELEMENT = 2; // BF16 / FP16
export const INKLING_EMBED_ROW_BYTES = INKLING_EMBED_HIDDEN * INKLING_EMBED_BYTES_PER_ELEMENT; // 4,608 B (4.500 KiB)
export const INKLING_EMBED_GPU_BYTES = PUBLISHED_EMBED_BF16_BYTES; // 926,318,592 B (883.406 MiB)
export const INKLING_EMBED_DEFAULT_MAX_BATCH = 8; // K = 1..8 speculative steps
export const DEFAULT_PAGED_CPU_EMBED_ROWS = 8192; // <= 36.0 MiB lazy data slab + ~0.86 MiB index vs 883.4 MiB full table
export const PAGED_CPU_EMBED_PAGE_ROWS = 1024; // 4.500 MiB per lazy page at H=2304
export const DEFAULT_EMBED_COALESCE_MAX_GAP_BYTES = 32 * 1024;
export const DEFAULT_EMBED_COALESCE_MAX_WINDOW_BYTES = 256 * 1024;
export const DEFAULT_EMBED_UNCACHED_MAX_WINDOW_BYTES = 64 * 1024;
export const DEFAULT_EMBED_CACHED_READ_CONCURRENCY = 8;
export const DEFAULT_EMBED_UNCACHED_READ_CONCURRENCY = 6;
export const DEFAULT_EMBED_BATCH_READ_MIN_RUNS = 24;

export type CpuEmbedDType = "bf16" | "f16";
export type CpuEmbedUploadMode = "raw_u16_decode" | "direct_f32";

export interface CpuEmbedTableSpec {
	readonly vocabSize: number;
	readonly hiddenSize: number;
	readonly dtype: CpuEmbedDType;
	readonly rowBytes: number;
	readonly tableBytes: number;
}

/** Common synchronous lookup contract implemented by eager `CpuIndexedEmbedTable` and paged `PagedCpuEmbedTable`. */
export interface CpuEmbedLookupTable {
	readonly spec: CpuEmbedTableSpec;
	readonly maxBatchTokens: number;
	readonly hostResidentBytes: number;
	gatherRawRows(tokenIds: ArrayLike<number>): { buffer: ArrayBuffer; byteLength: number; view: Uint8Array };
	lookupF32(
		tokenIds: ArrayLike<number>,
		dst?: Float32Array,
	): { buffer: ArrayBuffer; byteLength: number; values: Float32Array };
}

/** Async abort-aware random-access byte-range reader for paged CPU embeddings. */
export type AsyncSignalByteRangeReader = (
	byteOffset: number,
	byteLength: number,
	signal?: AbortSignal,
) => Promise<Uint8Array>;

/** Optional async abort-aware batch scatter-gather byte-range reader (e.g. OpenPack.readTensorSlices). */
export type AsyncSignalByteRangeBatchReader = (
	ranges: readonly { byteOffset: number; byteLength: number }[],
	signal?: AbortSignal,
) => Promise<Uint8Array[]>;

export interface EmbedRowReadRun {
	readonly startToken: number;
	readonly endToken: number;
	readonly byteOffset: number;
	readonly byteLength: number;
	readonly tokenIds: readonly number[];
	readonly cached: boolean;
}

export interface PlanEmbedRowRunsOptions {
	readonly isRowCached?: (tokenId: number) => boolean;
	readonly maxGapBytes?: number;
	readonly maxWindowBytes?: number;
	readonly uncachedMaxGapBytes?: number;
	readonly uncachedMaxWindowBytes?: number;
}

export interface PagedCpuEmbedStats {
	readonly vocabSize: number;
	readonly hiddenSize: number;
	readonly dtype: CpuEmbedDType;
	readonly rowBytes: number;
	readonly capacity: number;
	readonly pageRows: number;
	readonly allocatedPages: number;
	readonly residentRows: number;
	readonly hostResidentBytes: number;
	readonly fullTableBytes: number;
	readonly savedHostBytes: number;
	readonly tokenLookups: number;
	readonly tokenHits: number;
	readonly hitRate: number;
	readonly rowFetches: number;
	readonly coalescedReads: number;
	readonly bytesRead: number;
	readonly evictions: number;
	readonly readMs: number;
}

export interface PagedCpuEmbedTableOptions {
	readonly vocabSize: number;
	readonly hiddenSize?: number;
	readonly dtype?: CpuEmbedDType;
	readonly maxCacheRows?: number;
	readonly pageRows?: number;
	readonly maxBatchTokens?: number;
	readonly isRowCached?: (tokenId: number) => boolean;
	readonly maxGapBytes?: number;
	readonly maxWindowBytes?: number;
	readonly uncachedMaxGapBytes?: number;
	readonly uncachedMaxWindowBytes?: number;
	readonly cachedConcurrency?: number;
	readonly uncachedConcurrency?: number;
	/** Optional batch scatter-gather reader for OPFS-cached missing runs (uses zero gap read amplification). */
	readonly readRanges?: AsyncSignalByteRangeBatchReader;
	/** Minimum cached run count before routing through `readRanges` (default 24; tiny decode misses stay on `readRange`). */
	readonly batchReadMinRuns?: number;
	readonly onForegroundReadStart?: () => void;
	readonly onForegroundReadEnd?: () => void;
	/** Optional cleanup callback invoked once when `destroy()` runs (e.g. to close a session-scoped PackBulkReader). */
	readonly onDestroy?: () => void;
}

export interface CpuEmbedUploadStats {
	readonly mode: CpuEmbedUploadMode;
	readonly numTokens: number;
	readonly uploadedBytes: number;
	readonly bytesPerToken: number;
	readonly gpuDispatches: number;
}

export interface CpuEmbedUploaderMetrics {
	readonly mode: CpuEmbedUploadMode;
	readonly dtype: CpuEmbedDType;
	readonly vocabSize: number;
	readonly hiddenSize: number;
	readonly maxBatchTokens: number;
	readonly rowBytes: number;
	readonly gpuStagingBytes: number;
	readonly fullGpuEmbedBytes: number;
	readonly vramSavedBytes: number;
	readonly vramSavedMiB: number;
	readonly vramReductionRatio: number;
}

export interface Inkling16GbCpuEmbedAdapterPlan {
	readonly profileId: Inkling16GbProfileId;
	readonly contextTokens: number;
	readonly maxBatchTokens: number;
	readonly basePlan: Inkling16GbProfilePlan;
	readonly cpuEmbedStagingBytes: number;
	readonly effectivePeakVramBytes: number;
	readonly effectivePeakVramGiB: number;
	readonly effectiveHeadroomBytes: number;
	readonly effectiveHeadroomMiB: number;
	readonly vramSavedVsGpuEmbedBytes: number;
	readonly vramSavedVsGpuEmbedMiB: number;
	readonly fitsStrictCeiling: boolean;
	readonly all3072ExpertsResident: boolean;
	readonly opfsSpillsAtContext: number;
}

/** Async random-access byte-range reader (OPFS SyncAccessHandle, Blob.slice, HTTP 206 Range, or mock). */
export type AsyncByteRangeReader = (byteOffset: number, byteLength: number) => Promise<Uint8Array>;

function assertPositiveSafeInt(name: string, val: number, max = 0x7fffffff): void {
	if (!Number.isSafeInteger(val) || val < 1 || val > max) {
		throw new RangeError(`${name} (${String(val)}) must be an integer in [1, ${max}]`);
	}
}

function assertValidDType(dtype: string): asserts dtype is CpuEmbedDType {
	if (dtype !== "bf16" && dtype !== "f16") {
		throw new RangeError(`Unsupported embed dtype "${dtype}" (expected "bf16" or "f16")`);
	}
}

function assertValidUploadMode(mode: string): asserts mode is CpuEmbedUploadMode {
	if (mode !== "raw_u16_decode" && mode !== "direct_f32") {
		throw new RangeError(`Unsupported upload mode "${mode}" (expected "raw_u16_decode" or "direct_f32")`);
	}
}

function assertEvenHidden(hiddenSize: number): void {
	assertPositiveSafeInt("hiddenSize", hiddenSize, 1 << 20);
	if ((hiddenSize & 1) !== 0) {
		throw new RangeError(`hiddenSize (${hiddenSize}) must be even for 32-bit packed BF16/FP16 rows`);
	}
}

function validateTokenIds(tokenIds: ArrayLike<number>, vocabSize: number, maxBatchTokens?: number): number {
	const k = tokenIds.length;
	if (!Number.isSafeInteger(k) || k < 1) {
		throw new RangeError(`tokenIds must contain at least 1 token (got length ${String(k)})`);
	}
	if (maxBatchTokens !== undefined && k > maxBatchTokens) {
		throw new RangeError(`tokenIds length (${k}) exceeds maxBatchTokens (${maxBatchTokens})`);
	}
	for (let i = 0; i < k; i++) {
		const id = tokenIds[i]!;
		if (!Number.isSafeInteger(id) || id < 0 || id >= vocabSize) {
			throw new RangeError(`tokenIds[${i}] (${String(id)}) out of range [0, ${vocabSize - 1}]`);
		}
	}
	return k;
}

// ------------------------------------------------------------------ 2. Bit-Exact BF16/FP16 Row Decoders

const scratchF32 = new Float32Array(1);
const scratchU32 = new Uint32Array(scratchF32.buffer);

/**
 * Decode packed little-endian BF16/FP16 row bytes into `dst` (Float32Array).
 * BF16 uses exact IEEE-754 `u32 << 16` (preserving `-0.0`, subnormals, and every bit of `BF16_EMBED_LOOKUP_WGSL`).
 * FP16 uses exact IEEE-754 half-precision conversion matching WGSL `unpack2x16float` (including `-0.0`, subnormals).
 */
export function decodeRawRowToF32(
	rawBytes: Uint8Array,
	rawOffset: number,
	count: number,
	dtype: CpuEmbedDType,
	dst: Float32Array,
	dstOffset = 0,
): void {
	assertValidDType(dtype);
	if (
		!Number.isSafeInteger(rawOffset) ||
		!Number.isSafeInteger(count) ||
		!Number.isSafeInteger(dstOffset) ||
		rawOffset < 0 ||
		count < 0 ||
		dstOffset < 0
	) {
		throw new RangeError(`Invalid decodeRawRowToF32 range (rawOffset=${rawOffset}, count=${count}, dstOffset=${dstOffset})`);
	}
	if (rawOffset + count * 2 > rawBytes.byteLength) {
		throw new RangeError(
			`rawBytes slice [${rawOffset}, ${rawOffset + count * 2}) out of bounds (${rawBytes.byteLength})`,
		);
	}
	if (dstOffset + count > dst.length) {
		throw new RangeError(`dst slice [${dstOffset}, ${dstOffset + count}) out of bounds (${dst.length})`);
	}

	if (dtype === "bf16") {
		const dstU32 = new Uint32Array(dst.buffer, dst.byteOffset + dstOffset * 4, count);
		const absOff = rawBytes.byteOffset + rawOffset;
		if ((absOff & 1) === 0) {
			const srcU16 = new Uint16Array(rawBytes.buffer, absOff, count);
			for (let i = 0; i < count; i++) {
				dstU32[i] = (srcU16[i]! << 16) >>> 0;
			}
		} else {
			for (let i = 0; i < count; i++) {
				const lo = rawBytes[rawOffset + i * 2]!;
				const hi = rawBytes[rawOffset + i * 2 + 1]!;
				dstU32[i] = ((lo | (hi << 8)) << 16) >>> 0;
			}
		}
		return;
	}

	// FP16: exact IEEE-754 binary16 -> binary32 including signed -0.0 and subnormals
	const dstU32 = new Uint32Array(dst.buffer, dst.byteOffset + dstOffset * 4, count);
	const absOff = rawBytes.byteOffset + rawOffset;
	if ((absOff & 1) === 0) {
		const srcU16 = new Uint16Array(rawBytes.buffer, absOff, count);
		for (let i = 0; i < count; i++) {
			const h = srcU16[i]!;
			if ((h & 0x7fff) === 0) {
				dstU32[i] = ((h & 0x8000) << 16) >>> 0; // preserve +0.0 and -0.0 bit-exact
			} else {
				scratchF32[0] = fromF16Bits(h);
				dstU32[i] = scratchU32[0]!;
			}
		}
	} else {
		for (let i = 0; i < count; i++) {
			const h = rawBytes[rawOffset + i * 2]! | (rawBytes[rawOffset + i * 2 + 1]! << 8);
			if ((h & 0x7fff) === 0) {
				dstU32[i] = ((h & 0x8000) << 16) >>> 0;
			} else {
				scratchF32[0] = fromF16Bits(h);
				dstU32[i] = scratchU32[0]!;
			}
		}
	}
}

/** Validate a safetensors header entry for `model.llm.embed.weight` (BF16 or F16, 2D `[V, H]`). */
export function resolveSafetensorsEmbedEntry(
	header: ParsedSafetensorsHeader,
	tensorName = INKLING_EMBED_TENSOR_NAME,
): { entry: SafetensorsTensorEntry; spec: CpuEmbedTableSpec } {
	const entry = header.tensors.get(tensorName);
	if (!entry) {
		throw new RangeError(`Safetensors header missing embedding tensor "${tensorName}"`);
	}
	if (entry.dtype !== "BF16" && entry.dtype !== "F16") {
		throw new RangeError(`Embedding tensor "${tensorName}" has dtype "${entry.dtype}" (expected "BF16" or "F16")`);
	}
	if (entry.shape.length !== 2) {
		throw new RangeError(`Embedding tensor "${tensorName}" shape [${entry.shape.join(",")}] must be 2D [vocab, hidden]`);
	}
	const vocabSize = entry.shape[0]!;
	const hiddenSize = entry.shape[1]!;
	assertPositiveSafeInt("vocabSize", vocabSize, 1 << 24);
	assertEvenHidden(hiddenSize);
	const expectedBytes = vocabSize * hiddenSize * 2;
	if (entry.byteLength !== expectedBytes) {
		throw new RangeError(
			`Embedding tensor "${tensorName}" byteLength (${entry.byteLength}) !== vocab*hidden*2 (${expectedBytes})`,
		);
	}
	return {
		entry,
		spec: {
			vocabSize,
			hiddenSize,
			dtype: entry.dtype === "BF16" ? "bf16" : "f16",
			rowBytes: hiddenSize * 2,
			tableBytes: expectedBytes,
		},
	};
}

// ------------------------------------------------------------------ 3. CPU-Indexed Host Table & Range Fetcher

/**
 * Host-RAM CPU-indexed BF16/FP16 token-ID embedding table (`0 B` GPU VRAM).
 * Reuses internal staging buffers for zero-GC per-token gather (`<= 4.500 KiB/token` raw).
 */
export class CpuIndexedEmbedTable implements CpuEmbedLookupTable {
	readonly spec: CpuEmbedTableSpec;
	private readonly bytes: Uint8Array;
	private readonly scratchRawAb: ArrayBuffer;
	private readonly scratchRawU8: Uint8Array;
	private readonly scratchF32Ab: ArrayBuffer;
	private readonly scratchF32: Float32Array;
	readonly maxBatchTokens: number;

	/** Full retained host embedding table bytes. */
	get hostResidentBytes(): number {
		return this.spec.tableBytes;
	}

	constructor(
		rawBytes: Uint8Array,
		opts: {
			vocabSize: number;
			hiddenSize?: number;
			dtype?: CpuEmbedDType;
			maxBatchTokens?: number;
		},
	) {
		const vocabSize = opts.vocabSize;
		const hiddenSize = opts.hiddenSize ?? INKLING_EMBED_HIDDEN;
		const dtype = opts.dtype ?? "bf16";
		const maxBatchTokens = opts.maxBatchTokens ?? INKLING_EMBED_DEFAULT_MAX_BATCH;

		assertPositiveSafeInt("vocabSize", vocabSize, 1 << 24);
		assertEvenHidden(hiddenSize);
		assertValidDType(dtype);
		assertPositiveSafeInt("maxBatchTokens", maxBatchTokens, 1024);

		const rowBytes = hiddenSize * 2;
		const tableBytes = vocabSize * rowBytes;
		if (rawBytes.byteLength !== tableBytes) {
			throw new RangeError(
				`Embed table byteLength (${rawBytes.byteLength}) !== vocabSize*hiddenSize*2 (${tableBytes})`,
			);
		}

		this.spec = { vocabSize, hiddenSize, dtype, rowBytes, tableBytes };
		this.bytes = rawBytes;
		this.maxBatchTokens = maxBatchTokens;
		this.scratchRawAb = new ArrayBuffer(maxBatchTokens * rowBytes);
		this.scratchRawU8 = new Uint8Array(this.scratchRawAb);
		this.scratchF32Ab = new ArrayBuffer(maxBatchTokens * hiddenSize * 4);
		this.scratchF32 = new Float32Array(this.scratchF32Ab);
	}

	/** Construct from `Uint16Array` or `ArrayBuffer` (zero-copy view). */
	static fromBuffer(
		buf: ArrayBuffer | Uint16Array | Uint8Array,
		opts: { vocabSize: number; hiddenSize?: number; dtype?: CpuEmbedDType; maxBatchTokens?: number },
	): CpuIndexedEmbedTable {
		const u8 =
			buf instanceof Uint8Array
				? buf
				: buf instanceof Uint16Array
					? new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength)
					: new Uint8Array(buf);
		return new CpuIndexedEmbedTable(u8, opts);
	}

	/**
	 * Gather exact raw BF16/FP16 rows for `tokenIds` (`K * rowBytes`, i.e. `K * 4,608 B` for H=2304).
	 * Returns a view into a pre-allocated owned `ArrayBuffer` (valid until next `gatherRawRows` call).
	 */
	gatherRawRows(tokenIds: ArrayLike<number>): { buffer: ArrayBuffer; byteLength: number; view: Uint8Array } {
		const k = validateTokenIds(tokenIds, this.spec.vocabSize, this.maxBatchTokens);
		const rowBytes = this.spec.rowBytes;
		for (let t = 0; t < k; t++) {
			const off = tokenIds[t]! * rowBytes;
			this.scratchRawU8.set(this.bytes.subarray(off, off + rowBytes), t * rowBytes);
		}
		const byteLength = k * rowBytes;
		return {
			buffer: this.scratchRawAb,
			byteLength,
			view: this.scratchRawU8.subarray(0, byteLength),
		};
	}

	/**
	 * Gather & decode exact FP32 rows for `tokenIds` (`K * hiddenSize` floats).
	 * If `dst` is omitted, returns a view into the pre-allocated owned `ArrayBuffer`.
	 */
	lookupF32(
		tokenIds: ArrayLike<number>,
		dst?: Float32Array,
	): { buffer: ArrayBuffer; byteLength: number; values: Float32Array } {
		const k = validateTokenIds(tokenIds, this.spec.vocabSize, dst ? undefined : this.maxBatchTokens);
		const { hiddenSize, rowBytes, dtype } = this.spec;
		const totalFloats = k * hiddenSize;
		const target = dst ?? this.scratchF32;
		if (target.length < totalFloats) {
			throw new RangeError(`dst length (${target.length}) < K*hiddenSize (${totalFloats})`);
		}
		for (let t = 0; t < k; t++) {
			const off = tokenIds[t]! * rowBytes;
			decodeRawRowToF32(this.bytes, off, hiddenSize, dtype, target, t * hiddenSize);
		}
		const view = target.subarray(0, totalFloats);
		const buf = dst ? (target.buffer as ArrayBuffer) : this.scratchF32Ab;
		return { buffer: buf, byteLength: totalFloats * 4, values: view };
	}

	/** Convenience single-element exact scalar lookup (diagnostics / parity checks). */
	getElementF32(tokenId: number, col: number): number {
		validateTokenIds([tokenId], this.spec.vocabSize);
		if (!Number.isSafeInteger(col) || col < 0 || col >= this.spec.hiddenSize) {
			throw new RangeError(`col (${col}) out of range [0, ${this.spec.hiddenSize - 1}]`);
		}
		const off = tokenId * this.spec.rowBytes + col * 2;
		const bits = this.bytes[off]! | (this.bytes[off + 1]! << 8);
		return this.spec.dtype === "bf16" ? bf16BitsToFloat(bits) : fromF16Bits(bits);
	}
}

/**
 * Zero-RAM-resident async byte-range fetcher for `model.llm.embed.weight` (OPFS, Blob, or HTTP 206).
 * Reads ONLY `K * 4,608 B` (`4.500 KiB/token`) per step without holding 883.4 MiB in either GPU VRAM or JS heap.
 */
export class RangeIndexedEmbedFetcher {
	readonly spec: CpuEmbedTableSpec;
	readonly fileOffset: number;
	private readonly readRange: AsyncByteRangeReader;

	constructor(spec: CpuEmbedTableSpec, fileOffset: number, readRange: AsyncByteRangeReader) {
		assertPositiveSafeInt("vocabSize", spec.vocabSize, 1 << 24);
		assertEvenHidden(spec.hiddenSize);
		assertValidDType(spec.dtype);
		if (!Number.isSafeInteger(fileOffset) || fileOffset < 0) {
			throw new RangeError(`fileOffset (${fileOffset}) must be a non-negative safe integer`);
		}
		this.spec = spec;
		this.fileOffset = fileOffset;
		this.readRange = readRange;
	}

	static fromSafetensorsHeader(
		header: ParsedSafetensorsHeader,
		readRange: AsyncByteRangeReader,
		tensorName = INKLING_EMBED_TENSOR_NAME,
	): RangeIndexedEmbedFetcher {
		const { entry, spec } = resolveSafetensorsEmbedEntry(header, tensorName);
		return new RangeIndexedEmbedFetcher(spec, entry.fileOffset, readRange);
	}

	async fetchRawRows(tokenIds: ArrayLike<number>): Promise<Uint8Array> {
		const k = validateTokenIds(tokenIds, this.spec.vocabSize);
		const rowBytes = this.spec.rowBytes;
		const out = new Uint8Array(k * rowBytes);
		const slices = await Promise.all(
			Array.from({ length: k }, (_, t) => this.readRange(this.fileOffset + tokenIds[t]! * rowBytes, rowBytes)),
		);
		for (let t = 0; t < k; t++) {
			const s = slices[t]!;
			if (s.byteLength !== rowBytes) {
				throw new RangeError(`Range read for token ${tokenIds[t]} returned ${s.byteLength} B !== ${rowBytes} B`);
			}
			out.set(s, t * rowBytes);
		}
		return out;
	}

	async fetchF32(tokenIds: ArrayLike<number>): Promise<Float32Array> {
		const { hiddenSize, dtype } = this.spec;
		const count = tokenIds.length * hiddenSize;
		const raw = await this.fetchRawRows(tokenIds);
		const out = new Float32Array(count);
		decodeRawRowToF32(raw, 0, count, dtype, out, 0);
		return out;
	}
}

/**
 * Pure coalesced byte-range planner for missing embedding rows.
 * Deduplicates and sorts `tokenIds` ascending, never mixes OPFS-cached vs uncached rows in the same run,
 * allows small gap coalescing on local OPFS (`maxGapBytes = 32 KiB`, `maxWindowBytes = 256 KiB`), and
 * defaults uncached network runs to `uncachedMaxGapBytes = 0` so zero wasted bytes cross the network.
 */
export function planEmbedRowRuns(
	tokenIds: Iterable<number>,
	rowBytes: number,
	opts: PlanEmbedRowRunsOptions = {},
): EmbedRowReadRun[] {
	assertPositiveSafeInt("rowBytes", rowBytes, 1 << 24);
	const maxGapBytes = opts.maxGapBytes ?? DEFAULT_EMBED_COALESCE_MAX_GAP_BYTES;
	const maxWindowBytes = opts.maxWindowBytes ?? DEFAULT_EMBED_COALESCE_MAX_WINDOW_BYTES;
	const uncachedMaxGapBytes = opts.uncachedMaxGapBytes ?? 0;
	const uncachedMaxWindowBytes = opts.uncachedMaxWindowBytes ?? DEFAULT_EMBED_UNCACHED_MAX_WINDOW_BYTES;
	if (!Number.isSafeInteger(maxGapBytes) || maxGapBytes < 0) throw new RangeError(`Invalid maxGapBytes (${maxGapBytes})`);
	if (!Number.isSafeInteger(uncachedMaxGapBytes) || uncachedMaxGapBytes < 0) {
		throw new RangeError(`Invalid uncachedMaxGapBytes (${uncachedMaxGapBytes})`);
	}
	assertPositiveSafeInt("maxWindowBytes", maxWindowBytes, 1 << 28);
	assertPositiveSafeInt("uncachedMaxWindowBytes", uncachedMaxWindowBytes, 1 << 28);

	const unique = new Set<number>();
	for (const id of tokenIds) {
		if (!Number.isSafeInteger(id) || id < 0) {
			throw new RangeError(`tokenId (${String(id)}) must be a non-negative safe integer`);
		}
		unique.add(id);
	}
	if (unique.size === 0) return [];
	const sorted = [...unique].sort((a, b) => a - b);
	const isCached = opts.isRowCached;
	const runs: EmbedRowReadRun[] = [];

	let i = 0;
	while (i < sorted.length) {
		const startToken = sorted[i]!;
		const cached = isCached ? isCached(startToken) : true;
		const gapCap = cached ? maxGapBytes : uncachedMaxGapBytes;
		const winCap = Math.max(rowBytes, cached ? maxWindowBytes : uncachedMaxWindowBytes);
		const startOff = startToken * rowBytes;
		let endToken = startToken;
		let endOff = startOff + rowBytes;
		const runIds: number[] = [startToken];
		let j = i + 1;
		while (j < sorted.length) {
			const nextToken = sorted[j]!;
			const nextCached = isCached ? isCached(nextToken) : true;
			if (nextCached !== cached) break;
			const nextStart = nextToken * rowBytes;
			const nextEnd = nextStart + rowBytes;
			if (nextStart - endOff > gapCap || nextEnd - startOff > winCap) break;
			endToken = nextToken;
			endOff = nextEnd;
			runIds.push(nextToken);
			j++;
		}
		runs.push({
			startToken,
			endToken,
			byteOffset: startOff,
			byteLength: endOff - startOff,
			tokenIds: runIds,
			cached,
		});
		i = j;
	}
	return runs;
}

/**
 * Lazy-slab OPFS/Range-backed LRU CPU embedding cache (`0 B` GPU VRAM, `<= 36.9 MiB` CPU RAM at 8,192 rows vs
 * `883.4 MiB` full Inkling 2 Mini BF16 table) with 0-ULP bit-exact IEEE-754 parity against `CpuIndexedEmbedTable`.
 *
 * - Data slabs grow lazily in `pageRows` (default 1,024 rows = 4.5 MiB) chunks up to `capacity`.
 * - `ensureRows()` uses two-phase abort-safe coalesced parallel reads and pins all batch hits before eviction so
 *   any batch with `unique(tokenIds) <= capacity` is atomically resident upon resolve.
 * - `gatherRawRows()` / `lookupF32()` run synchronously in O(1) with zero allocations on warm rows and fail closed
 *   if called for an unloaded row.
 */
export class PagedCpuEmbedTable implements CpuEmbedLookupTable {
	readonly spec: CpuEmbedTableSpec;
	readonly capacity: number;
	readonly pageRows: number;
	readonly maxBatchTokens: number;

	private readonly readRange: AsyncSignalByteRangeReader;
	private readonly readRanges?: AsyncSignalByteRangeBatchReader;
	private readonly batchReadMinRuns: number;
	private readonly isRowCached?: (tokenId: number) => boolean;
	private readonly maxGapBytes: number;
	private readonly maxWindowBytes: number;
	private readonly uncachedMaxGapBytes: number;
	private readonly uncachedMaxWindowBytes: number;
	private readonly cachedConcurrency: number;
	private readonly uncachedConcurrency: number;
	private readonly onForegroundReadStart?: () => void;
	private readonly onForegroundReadEnd?: () => void;
	private readonly onDestroy?: () => void;

	private readonly pages: Array<Uint8Array | null>;
	private readonly tokenToSlot: Int32Array;
	private readonly slotToToken: Int32Array;
	private readonly lruPrev: Int32Array;
	private readonly lruNext: Int32Array;
	private readonly indexBytes: number;
	private readonly scratchRawAb: ArrayBuffer;
	private readonly scratchRawU8: Uint8Array;
	private readonly scratchF32Ab: ArrayBuffer;
	private readonly scratchF32: Float32Array;

	private lruHead = -1;
	private lruTail = -1;
	private allocatedSlots = 0;
	private allocatedPages = 0;
	private allocatedDataBytes = 0;
	private residentRows = 0;

	private tokenLookups = 0;
	private tokenHits = 0;
	private rowFetches = 0;
	private coalescedReads = 0;
	private bytesRead = 0;
	private evictions = 0;
	private readMs = 0;

	private loadActive = false;
	private readonly loadWaiters: Array<() => void> = [];
	private readonly stopAbort = new AbortController();
	private destroyed = false;

	constructor(opts: PagedCpuEmbedTableOptions, readRange: AsyncSignalByteRangeReader) {
		const vocabSize = opts.vocabSize;
		const hiddenSize = opts.hiddenSize ?? INKLING_EMBED_HIDDEN;
		const dtype = opts.dtype ?? "bf16";
		const maxBatchTokens = opts.maxBatchTokens ?? INKLING_EMBED_DEFAULT_MAX_BATCH;
		const requestedCapacity = opts.maxCacheRows ?? DEFAULT_PAGED_CPU_EMBED_ROWS;
		const requestedPageRows = opts.pageRows ?? PAGED_CPU_EMBED_PAGE_ROWS;

		assertPositiveSafeInt("vocabSize", vocabSize, 1 << 24);
		assertEvenHidden(hiddenSize);
		assertValidDType(dtype);
		assertPositiveSafeInt("maxBatchTokens", maxBatchTokens, 1024);
		assertPositiveSafeInt("maxCacheRows", requestedCapacity, 1 << 24);
		assertPositiveSafeInt("pageRows", requestedPageRows, 1 << 20);

		const capacity = Math.min(requestedCapacity, vocabSize);
		const pageRows = Math.min(requestedPageRows, capacity);
		const rowBytes = hiddenSize * 2;
		const tableBytes = vocabSize * rowBytes;

		this.spec = { vocabSize, hiddenSize, dtype, rowBytes, tableBytes };
		this.capacity = capacity;
		this.pageRows = pageRows;
		this.maxBatchTokens = maxBatchTokens;
		this.readRange = readRange;
		this.readRanges = opts.readRanges;
		this.batchReadMinRuns = opts.batchReadMinRuns ?? DEFAULT_EMBED_BATCH_READ_MIN_RUNS;
		assertPositiveSafeInt("batchReadMinRuns", this.batchReadMinRuns, 1 << 20);
		this.isRowCached = opts.isRowCached;
		this.maxGapBytes = opts.maxGapBytes ?? DEFAULT_EMBED_COALESCE_MAX_GAP_BYTES;
		this.maxWindowBytes = opts.maxWindowBytes ?? DEFAULT_EMBED_COALESCE_MAX_WINDOW_BYTES;
		this.uncachedMaxGapBytes = opts.uncachedMaxGapBytes ?? 0;
		this.uncachedMaxWindowBytes = opts.uncachedMaxWindowBytes ?? DEFAULT_EMBED_UNCACHED_MAX_WINDOW_BYTES;
		if (!Number.isSafeInteger(this.maxGapBytes) || this.maxGapBytes < 0) {
			throw new RangeError(`Invalid maxGapBytes (${this.maxGapBytes})`);
		}
		if (!Number.isSafeInteger(this.uncachedMaxGapBytes) || this.uncachedMaxGapBytes < 0) {
			throw new RangeError(`Invalid uncachedMaxGapBytes (${this.uncachedMaxGapBytes})`);
		}
		assertPositiveSafeInt("maxWindowBytes", this.maxWindowBytes, 1 << 28);
		assertPositiveSafeInt("uncachedMaxWindowBytes", this.uncachedMaxWindowBytes, 1 << 28);
		this.cachedConcurrency = opts.cachedConcurrency ?? DEFAULT_EMBED_CACHED_READ_CONCURRENCY;
		this.uncachedConcurrency = opts.uncachedConcurrency ?? DEFAULT_EMBED_UNCACHED_READ_CONCURRENCY;
		assertPositiveSafeInt("cachedConcurrency", this.cachedConcurrency, 32);
		assertPositiveSafeInt("uncachedConcurrency", this.uncachedConcurrency, 32);
		this.onForegroundReadStart = opts.onForegroundReadStart;
		this.onForegroundReadEnd = opts.onForegroundReadEnd;
		this.onDestroy = opts.onDestroy;

		const numPages = Math.ceil(capacity / pageRows);
		this.pages = new Array<Uint8Array | null>(numPages).fill(null);
		this.tokenToSlot = new Int32Array(vocabSize).fill(-1);
		this.slotToToken = new Int32Array(capacity).fill(-1);
		this.lruPrev = new Int32Array(capacity).fill(-1);
		this.lruNext = new Int32Array(capacity).fill(-1);
		this.indexBytes =
			this.tokenToSlot.byteLength +
			this.slotToToken.byteLength +
			this.lruPrev.byteLength +
			this.lruNext.byteLength;
		this.scratchRawAb = new ArrayBuffer(maxBatchTokens * rowBytes);
		this.scratchRawU8 = new Uint8Array(this.scratchRawAb);
		this.scratchF32Ab = new ArrayBuffer(maxBatchTokens * hiddenSize * 4);
		this.scratchF32 = new Float32Array(this.scratchF32Ab);
	}

	/** Exact live host RAM bytes retained by allocated data pages plus O(1) index tables (0 after `destroy()`). */
	get hostResidentBytes(): number {
		if (this.destroyed) return 0;
		return this.allocatedDataBytes + this.indexBytes;
	}

	/** O(1) synchronous check whether `tokenId` is currently resident in RAM. */
	hasRow(tokenId: number): boolean {
		if (this.destroyed || !Number.isInteger(tokenId) || tokenId < 0 || tokenId >= this.spec.vocabSize) return false;
		return this.tokenToSlot[tokenId]! >= 0;
	}

	/** Synchronous check whether every token in `tokenIds` is currently resident in RAM. */
	hasAllRows(tokenIds: ArrayLike<number>): boolean {
		if (this.destroyed) return false;
		for (let i = 0; i < tokenIds.length; i++) {
			const id = tokenIds[i]!;
			if (!Number.isInteger(id) || id < 0 || id >= this.spec.vocabSize || this.tokenToSlot[id]! < 0) return false;
		}
		return true;
	}

	/** Returns true iff `tokenIds` contains at most `this.capacity` distinct token IDs (short-circuits cleanly). */
	fitsDistinctInCapacity(tokenIds: ArrayLike<number>): boolean {
		const seen = new Set<number>();
		for (let i = 0; i < tokenIds.length; i++) {
			seen.add(tokenIds[i]!);
			if (seen.size > this.capacity) return false;
		}
		return true;
	}

	private unlink(slot: number): void {
		const prev = this.lruPrev[slot]!;
		const next = this.lruNext[slot]!;
		if (prev >= 0) this.lruNext[prev] = next;
		else this.lruHead = next;
		if (next >= 0) this.lruPrev[next] = prev;
		else this.lruTail = prev;
		this.lruPrev[slot] = -1;
		this.lruNext[slot] = -1;
	}

	private insertAtHead(slot: number): void {
		this.lruPrev[slot] = -1;
		this.lruNext[slot] = this.lruHead;
		if (this.lruHead >= 0) this.lruPrev[this.lruHead] = slot;
		else this.lruTail = slot;
		this.lruHead = slot;
	}

	private moveToHead(slot: number): void {
		if (slot === this.lruHead) return;
		this.unlink(slot);
		this.insertAtHead(slot);
	}

	private allocOrEvictSlot(): number {
		if (this.allocatedSlots < this.capacity) {
			const slot = this.allocatedSlots++;
			const pageIdx = Math.floor(slot / this.pageRows);
			if (!this.pages[pageIdx]) {
				const rowsInPage = Math.min(this.pageRows, this.capacity - pageIdx * this.pageRows);
				const page = new Uint8Array(rowsInPage * this.spec.rowBytes);
				this.pages[pageIdx] = page;
				this.allocatedPages++;
				this.allocatedDataBytes += page.byteLength;
			}
			return slot;
		}
		const victim = this.lruTail;
		this.unlink(victim);
		const evictedToken = this.slotToToken[victim]!;
		if (evictedToken >= 0) this.tokenToSlot[evictedToken] = -1;
		this.slotToToken[victim] = -1;
		this.residentRows--;
		this.evictions++;
		return victim;
	}

	private writeRowToSlot(slot: number, rowData: Uint8Array): void {
		const pageIdx = Math.floor(slot / this.pageRows);
		const rowInPage = slot - pageIdx * this.pageRows;
		this.pages[pageIdx]!.set(rowData, rowInPage * this.spec.rowBytes);
	}

	private acquireLoadSlot(signal?: AbortSignal): Promise<void> | void {
		if (this.destroyed) throw new Error("PagedCpuEmbedTable has been destroyed");
		signal?.throwIfAborted();
		if (!this.loadActive) {
			this.loadActive = true;
			return;
		}
		return new Promise<void>((resolve, reject) => {
			let settled = false;
			const cleanup = () => {
				this.stopAbort.signal.removeEventListener("abort", onDestroy);
				signal?.removeEventListener("abort", onAbort);
			};
			const grant = () => {
				if (settled) return;
				settled = true;
				cleanup();
				resolve();
			};
			const detach = () => {
				const idx = this.loadWaiters.indexOf(grant);
				if (idx >= 0) this.loadWaiters.splice(idx, 1);
			};
			const onDestroy = () => {
				if (settled) return;
				settled = true;
				detach();
				cleanup();
				reject(new Error("PagedCpuEmbedTable has been destroyed"));
			};
			const onAbort = () => {
				if (settled) return;
				settled = true;
				detach();
				cleanup();
				reject(signal!.reason);
			};
			this.loadWaiters.push(grant);
			this.stopAbort.signal.addEventListener("abort", onDestroy, { once: true });
			signal?.addEventListener("abort", onAbort, { once: true });
		});
	}

	private releaseLoadSlot(): void {
		const next = this.loadWaiters.shift();
		if (next) {
			next();
		} else {
			this.loadActive = false;
		}
	}

	private async fetchRunsParallel(
		runs: readonly EmbedRowReadRun[],
		concurrency: number,
		signal: AbortSignal,
		fetchedRows: Map<number, Uint8Array>,
	): Promise<number> {
		if (runs.length === 0) return 0;
		signal.throwIfAborted();
		const rowBytes = this.spec.rowBytes;
		const failAbort = new AbortController();
		const runSignal = AbortSignal.any([signal, failAbort.signal]);
		const firstError: { has: boolean; error: unknown } = { has: false, error: undefined };
		let cursor = 0;
		let totalBytes = 0;
		const worker = async () => {
			try {
				while (!runSignal.aborted) {
					const idx = cursor++;
					if (idx >= runs.length) return;
					const run = runs[idx]!;
					const buf = await this.readRange(run.byteOffset, run.byteLength, runSignal);
					runSignal.throwIfAborted();
					if (buf.byteLength !== run.byteLength) {
						throw new Error(
							`Short paged CPU embed read at offset ${run.byteOffset}: got ${buf.byteLength} B, expected ${run.byteLength} B`,
						);
					}
					totalBytes += buf.byteLength;
					for (const tokId of run.tokenIds) {
						const rel = (tokId - run.startToken) * rowBytes;
						fetchedRows.set(tokId, buf.subarray(rel, rel + rowBytes));
					}
				}
			} catch (err) {
				if (!firstError.has) {
					firstError.has = true;
					firstError.error = err;
				}
				if (!failAbort.signal.aborted) failAbort.abort(firstError.error);
			}
		};
		const workers = Array.from({ length: Math.min(concurrency, runs.length) }, worker);
		await Promise.allSettled(workers);
		if (firstError.has) {
			fetchedRows.clear();
			throw firstError.error;
		}
		if (runSignal.aborted) {
			fetchedRows.clear();
			runSignal.throwIfAborted();
		}
		return totalBytes;
	}

	private async fetchRunsBatch(
		runs: readonly EmbedRowReadRun[],
		signal: AbortSignal,
		fetchedRows: Map<number, Uint8Array>,
	): Promise<number> {
		if (runs.length === 0) return 0;
		const batchReader = this.readRanges;
		if (!batchReader) return 0;
		const rowBytes = this.spec.rowBytes;
		signal.throwIfAborted();
		const bufs = await batchReader(
			runs.map((r) => ({ byteOffset: r.byteOffset, byteLength: r.byteLength })),
			signal,
		);
		signal.throwIfAborted();
		if (bufs.length !== runs.length) {
			throw new Error(`PagedCpuEmbedTable batch read returned ${bufs.length} chunks, expected ${runs.length}`);
		}
		let totalBytes = 0;
		for (let i = 0; i < runs.length; i++) {
			const run = runs[i]!;
			const buf = bufs[i]!;
			if (buf.byteLength !== run.byteLength) {
				throw new Error(
					`Short paged CPU embed batch read at offset ${run.byteOffset}: got ${buf.byteLength} B, expected ${run.byteLength} B`,
				);
			}
			totalBytes += buf.byteLength;
			for (const tokId of run.tokenIds) {
				const rel = (tokId - run.startToken) * rowBytes;
				fetchedRows.set(tokId, buf.subarray(rel, rel + rowBytes));
			}
		}
		return totalBytes;
	}

	/**
	 * Ensure every token in `tokenIds` is loaded and resident in the LRU slab.
	 * Fast-paths synchronously with zero I/O when all rows are already resident; otherwise serializes mutations,
	 * coalesces missing rows into bounded parallel reads, and pins all batch hits before eviction.
	 */
	async ensureRows(tokenIds: ArrayLike<number>, signal?: AbortSignal): Promise<void> {
		if (this.destroyed) throw new Error("PagedCpuEmbedTable has been destroyed");
		signal?.throwIfAborted();
		if (tokenIds.length === 0) return;
		const k = validateTokenIds(tokenIds, this.spec.vocabSize);

		// Fast path: no active or queued loads and every requested row is already resident.
		if (!this.loadActive && this.loadWaiters.length === 0 && this.hasAllRows(tokenIds)) {
			for (let i = 0; i < k; i++) {
				this.moveToHead(this.tokenToSlot[tokenIds[i]!]!);
			}
			this.tokenLookups += k;
			this.tokenHits += k;
			return;
		}

		// Snapshot caller array synchronously so caller mutation cannot race with queued work.
		const reqIds = new Uint32Array(k);
		for (let i = 0; i < k; i++) reqIds[i] = tokenIds[i]!;

		// Let same-turn cancellation take effect before dispatching the first read.
		await this.acquireLoadSlot(signal);
		try {
			if (this.destroyed) throw new Error("PagedCpuEmbedTable has been destroyed");
			signal?.throwIfAborted();

			const seen = new Set<number>();
			const hits: number[] = [];
			const missing: number[] = [];
			let hitOccurrences = 0;
			for (let i = 0; i < reqIds.length; i++) {
				const id = reqIds[i]!;
				const resident = this.tokenToSlot[id]! >= 0;
				if (resident) hitOccurrences++;
				if (seen.has(id)) continue;
				seen.add(id);
				if (resident) hits.push(id);
				else missing.push(id);
			}
			if (seen.size > this.capacity) {
				throw new RangeError(
					`PagedCpuEmbedTable batch requires ${seen.size} distinct tokens, exceeding cache capacity ${this.capacity}`,
				);
			}

			if (missing.length === 0) {
				for (const id of hits) this.moveToHead(this.tokenToSlot[id]!);
				this.tokenLookups += reqIds.length;
				this.tokenHits += hitOccurrences;
				return;
			}

			const cachedMissing: number[] = [];
			const uncachedMissing: number[] = [];
			for (const id of missing) {
				if (!this.isRowCached || this.isRowCached(id)) cachedMissing.push(id);
				else uncachedMissing.push(id);
			}

			let cachedRuns: EmbedRowReadRun[] = [];
			let useBatchCached = false;
			if (cachedMissing.length > 0) {
				if (this.readRanges) {
					// Zero-gap contiguous coalescing avoids gap read amplification on Worker SAH scatter-gather batches.
					const exactRuns = planEmbedRowRuns(cachedMissing, this.spec.rowBytes, {
						maxGapBytes: 0,
						maxWindowBytes: this.maxWindowBytes,
					});
					if (exactRuns.length >= this.batchReadMinRuns) {
						cachedRuns = exactRuns;
						useBatchCached = true;
					} else {
						cachedRuns = planEmbedRowRuns(cachedMissing, this.spec.rowBytes, {
							maxGapBytes: this.maxGapBytes,
							maxWindowBytes: this.maxWindowBytes,
						});
					}
				} else {
					cachedRuns = planEmbedRowRuns(cachedMissing, this.spec.rowBytes, {
						maxGapBytes: this.maxGapBytes,
						maxWindowBytes: this.maxWindowBytes,
					});
				}
			}
			const uncachedRuns =
				uncachedMissing.length > 0
					? planEmbedRowRuns(uncachedMissing, this.spec.rowBytes, {
							isRowCached: () => false,
							uncachedMaxGapBytes: this.uncachedMaxGapBytes,
							uncachedMaxWindowBytes: this.uncachedMaxWindowBytes,
						})
					: [];

			const readStart = performance.now();
			const readSignal = signal ? AbortSignal.any([this.stopAbort.signal, signal]) : this.stopAbort.signal;
			const fetchedRows = new Map<number, Uint8Array>();
			let runBytes = 0;
			this.onForegroundReadStart?.();
			try {
				if (useBatchCached) {
					runBytes += await this.fetchRunsBatch(cachedRuns, readSignal, fetchedRows);
				} else {
					runBytes += await this.fetchRunsParallel(cachedRuns, this.cachedConcurrency, readSignal, fetchedRows);
				}
				if (this.destroyed) throw new Error("PagedCpuEmbedTable has been destroyed");
				readSignal.throwIfAborted();
				runBytes += await this.fetchRunsParallel(uncachedRuns, this.uncachedConcurrency, readSignal, fetchedRows);
			} catch (err) {
				fetchedRows.clear();
				throw err;
			} finally {
				this.onForegroundReadEnd?.();
			}
			if (this.destroyed) throw new Error("PagedCpuEmbedTable has been destroyed");
			signal?.throwIfAborted();

			// Phase 2: Pin all hits at MRU before admitting misses so no needed hit can be evicted.
			for (const id of hits) {
				this.moveToHead(this.tokenToSlot[id]!);
			}
			for (const id of missing) {
				const rowData = fetchedRows.get(id);
				if (!rowData || rowData.byteLength !== this.spec.rowBytes) {
					throw new Error(`PagedCpuEmbedTable missing fetched bytes for token ${id}`);
				}
				const slot = this.allocOrEvictSlot();
				this.writeRowToSlot(slot, rowData);
				this.tokenToSlot[id] = slot;
				this.slotToToken[slot] = id;
				this.insertAtHead(slot);
				this.residentRows++;
				this.rowFetches++;
			}
			this.tokenLookups += reqIds.length;
			this.tokenHits += hitOccurrences;
			this.coalescedReads += cachedRuns.length + uncachedRuns.length;
			this.bytesRead += runBytes;
			this.readMs += performance.now() - readStart;
		} finally {
			this.releaseLoadSlot();
		}
	}

	/** Record synchronous cache hit(s) when caller verified `hasRow`/`hasAllRows` and skipped `ensureRows`. */
	recordSyncHits(count = 1): void {
		if (this.destroyed || !Number.isSafeInteger(count) || count <= 0) return;
		this.tokenLookups += count;
		this.tokenHits += count;
	}

	private resolveResidentSlots(tokenIds: ArrayLike<number>, maxBatch?: number): number[] {
		if (this.destroyed) throw new Error("PagedCpuEmbedTable has been destroyed");
		const k = validateTokenIds(tokenIds, this.spec.vocabSize, maxBatch);
		const slots = new Array<number>(k);
		for (let t = 0; t < k; t++) {
			const id = tokenIds[t]!;
			const slot = this.tokenToSlot[id]!;
			if (slot < 0) {
				throw new Error(`PagedCpuEmbedTable: token ${id} is not loaded in cache; await ensureRows() before lookup`);
			}
			slots[t] = slot;
		}
		return slots;
	}

	gatherRawRows(tokenIds: ArrayLike<number>): { buffer: ArrayBuffer; byteLength: number; view: Uint8Array } {
		const slots = this.resolveResidentSlots(tokenIds, this.maxBatchTokens);
		const rowBytes = this.spec.rowBytes;
		for (let t = 0; t < slots.length; t++) {
			const slot = slots[t]!;
			this.moveToHead(slot);
			const pageIdx = Math.floor(slot / this.pageRows);
			const rowOff = (slot - pageIdx * this.pageRows) * rowBytes;
			const page = this.pages[pageIdx]!;
			this.scratchRawU8.set(page.subarray(rowOff, rowOff + rowBytes), t * rowBytes);
		}
		const byteLength = slots.length * rowBytes;
		return {
			buffer: this.scratchRawAb,
			byteLength,
			view: this.scratchRawU8.subarray(0, byteLength),
		};
	}

	lookupF32(
		tokenIds: ArrayLike<number>,
		dst?: Float32Array,
	): { buffer: ArrayBuffer; byteLength: number; values: Float32Array } {
		const slots = this.resolveResidentSlots(tokenIds, dst ? undefined : this.maxBatchTokens);
		const { hiddenSize, rowBytes, dtype } = this.spec;
		const totalFloats = slots.length * hiddenSize;
		const target = dst ?? this.scratchF32;
		if (target.length < totalFloats) {
			throw new RangeError(`dst length (${target.length}) < K*hiddenSize (${totalFloats})`);
		}
		for (let t = 0; t < slots.length; t++) {
			const slot = slots[t]!;
			this.moveToHead(slot);
			const pageIdx = Math.floor(slot / this.pageRows);
			const rowOff = (slot - pageIdx * this.pageRows) * rowBytes;
			const page = this.pages[pageIdx]!;
			decodeRawRowToF32(page, rowOff, hiddenSize, dtype, target, t * hiddenSize);
		}
		const view = target.subarray(0, totalFloats);
		const buf = dst ? (target.buffer as ArrayBuffer) : this.scratchF32Ab;
		return { buffer: buf, byteLength: totalFloats * 4, values: view };
	}

	getStats(): PagedCpuEmbedStats {
		const hostBytes = this.hostResidentBytes;
		return {
			vocabSize: this.spec.vocabSize,
			hiddenSize: this.spec.hiddenSize,
			dtype: this.spec.dtype,
			rowBytes: this.spec.rowBytes,
			capacity: this.capacity,
			pageRows: this.pageRows,
			allocatedPages: this.allocatedPages,
			residentRows: this.residentRows,
			hostResidentBytes: hostBytes,
			fullTableBytes: this.spec.tableBytes,
			savedHostBytes: Math.max(0, this.spec.tableBytes - hostBytes),
			tokenLookups: this.tokenLookups,
			tokenHits: this.tokenHits,
			hitRate: this.tokenLookups > 0 ? this.tokenHits / this.tokenLookups : 1,
			rowFetches: this.rowFetches,
			coalescedReads: this.coalescedReads,
			bytesRead: this.bytesRead,
			evictions: this.evictions,
			readMs: this.readMs,
		};
	}

	resetStats(): void {
		this.tokenLookups = 0;
		this.tokenHits = 0;
		this.rowFetches = 0;
		this.coalescedReads = 0;
		this.bytesRead = 0;
		this.evictions = 0;
		this.readMs = 0;
	}

	destroy(): void {
		if (this.destroyed) return;
		this.destroyed = true;
		this.stopAbort.abort(new Error("PagedCpuEmbedTable has been destroyed"));
		this.pages.fill(null);
		this.tokenToSlot.fill(-1);
		this.slotToToken.fill(-1);
		this.lruPrev.fill(-1);
		this.lruNext.fill(-1);
		this.lruHead = -1;
		this.lruTail = -1;
		this.allocatedSlots = 0;
		this.allocatedPages = 0;
		this.allocatedDataBytes = 0;
		this.residentRows = 0;
		try {
			this.onDestroy?.();
		} catch {
			// Best-effort cleanup hook.
		}
	}
}

// ------------------------------------------------------------------ 4. Minimal GPU Row Unpack WGSL & Uploader

/** Maximum even `dstOffsetFloats` accepted without u32 byte-offset or vec2-index wrap (`0x3ffffffe * 4 <= 0xfffffff8`). */
export const MAX_DST_OFFSET_FLOATS = 0x3ffffffe;

/** Validate destination float offset (non-negative even u32-safe) and `dstBuf.size` capacity synchronously. */
function validateDstRange(
	dstBuf: GPUBuffer,
	dstOffsetFloats: number,
	numTokens: number,
	hiddenSize: number,
): void {
	if (
		!Number.isSafeInteger(dstOffsetFloats) ||
		dstOffsetFloats < 0 ||
		(dstOffsetFloats & 1) !== 0 ||
		dstOffsetFloats > MAX_DST_OFFSET_FLOATS
	) {
		throw new RangeError(`dstOffsetFloats (${dstOffsetFloats}) must be an even integer in [0, ${MAX_DST_OFFSET_FLOATS}]`);
	}
	const requiredBytes = (dstOffsetFloats + numTokens * hiddenSize) * 4;
	if (typeof dstBuf.size === "number" && requiredBytes > dstBuf.size) {
		throw new RangeError(
			`Destination buffer (${dstBuf.size} B) too small for dstOffsetFloats=${dstOffsetFloats} + ${numTokens}*${hiddenSize} floats (${requiredBytes} B)`,
		);
	}
}

/** Uniform buffer (16 bytes) for `embedRowUnpackWGSL`: numTokens, hiddenSize, dstOffsetVec2, pad. */
export function embedRowUnpackParams(numTokens: number, hiddenSize: number, dstOffsetFloats = 0): ArrayBuffer {
	assertPositiveSafeInt("numTokens", numTokens, 1024);
	assertEvenHidden(hiddenSize);
	if (
		!Number.isSafeInteger(dstOffsetFloats) ||
		dstOffsetFloats < 0 ||
		(dstOffsetFloats & 1) !== 0 ||
		dstOffsetFloats > MAX_DST_OFFSET_FLOATS
	) {
		throw new RangeError(`dstOffsetFloats (${dstOffsetFloats}) must be an even integer in [0, ${MAX_DST_OFFSET_FLOATS}]`);
	}
	const ab = new ArrayBuffer(16);
	new Uint32Array(ab).set([numTokens, hiddenSize, Math.floor(dstOffsetFloats / 2), 0]);
	return ab;
}

/**
 * Tiny 2-storage-buffer GPU row unpacker (`36` WGs for K=1, H=2304):
 * reads ONLY the `K * 4.500 KiB` uploaded raw BF16/FP16 rows and writes exact `vec2<f32>`
 * activations matching landed `BF16_EMBED_LOOKUP_WGSL` (`bitcast<f32>(w << 16u)` / `unpack2x16float(w)`).
 */
export function embedRowUnpackWGSL(dtype: CpuEmbedDType): string {
	assertValidDType(dtype);
	const decodeExpr =
		dtype === "bf16"
			? "vec2<f32>(bitcast<f32>(w << 16u), bitcast<f32>(w & 0xffff0000u))"
			: "unpack2x16float(w)";
	return /* wgsl */ `
struct UnpackParams { numTokens: u32, hiddenSize: u32, dstOffsetVec2: u32, _p0: u32 }
@group(0) @binding(0) var<uniform> p: UnpackParams;
@group(0) @binding(1) var<storage, read> RawRows: array<u32>;
@group(0) @binding(2) var<storage, read_write> Out: array<vec2<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let halfH = p.hiddenSize >> 1u;
	let i = gid.x;
	let t = gid.y;
	if (i >= halfH || t >= p.numTokens) { return; }
	let idx = t * halfH + i;
	let w = RawRows[idx];
	Out[p.dstOffsetVec2 + idx] = ${decodeExpr};
}`;
}

	/**
	 * Drop-in GPU uploader pairing `CpuIndexedEmbedTable` with `device.queue.writeBuffer`.
	 * - `"raw_u16_decode"`: uploads `<= 4.500 KiB/token` (`K * 4,608 B`) + 1 tiny unpack dispatch -> `0.0e+0` bit-exact.
	 *   Supports `maxUploadsPerBatch` dedicated `(rawStagingBuf, paramsBuf)` staging slots, each with its own
	 *   slot-private `WeakMap<GPUBuffer, GPUBindGroup>` cache so multiple distinct uploads inside ONE compute pass
	 *   (via `beginUploadBatch()` / `beginExternalPassBatch()`) never alias or corrupt staging memory.
	 * - `"direct_f32"`: decodes on CPU and uploads `9.000 KiB/token` directly into `dstHiddenF32Buf` (`0` GPU dispatches).
	 *   NOTE on pipelined decode: `queue.writeBuffer` executes before any later-submitted command buffer; callers
	 *   pipelining multiple steps that reuse one destination buffer must either rotate destination buffers or
	 *   use `"raw_u16_decode"` inside the command stream.
	 */
	export interface CpuEmbedUploadBatch {
		/** Remaining upload slots available in this batch before capacity exhaustion. */
		readonly remainingSlots: number;
		/** Number of uploads encoded so far in this batch. */
		readonly usedSlots: number;
		/** True until `submit()`, `releaseAfterSubmit()`, or `cancel()` seals this handle. */
		readonly active: boolean;
		/**
		 * Encode one embedding upload into the batch's compute pass using the next dedicated staging slot.
		 * Validates batch state, capacity, token bounds, and `dstOffsetFloats` synchronously BEFORE any
		 * CPU gather or `queue.writeBuffer` call (zero GPU writes on error).
		 */
		encodeUpload(
			tokenIds: ArrayLike<number>,
			dstHiddenF32Buf: GPUBuffer,
			opts?: { dstOffsetFloats?: number },
		): CpuEmbedUploadStats;
		/**
		 * For self-owned batches (`beginUploadBatch`): ends the compute pass, submits the command buffer
		 * to `device.queue`, seals this batch handle, and immediately releases all slots for reuse
		 * (safe under WebGPU §3.4.1/§19.2 same-queue ordering without awaiting GPU completion).
		 */
		submit(): void;
		/**
		 * For external-pass batches (`beginExternalPassBatch`): call ONLY AFTER the caller has ended its
		 * compute pass and submitted the enclosing command buffer to `device.queue`. Seals this handle and
		 * releases slots for reuse.
		 */
		releaseAfterSubmit(): void;
		/**
		 * Seals this batch handle without submitting (discarding any self-owned encoder) and releases slots.
		 */
		cancel(): void;
	}

	interface UploadStagingSlot {
		rawStagingBuf: GPUBuffer;
		paramsBuf: GPUBuffer;
		bgCache: WeakMap<GPUBuffer, GPUBindGroup>;
	}

	export class CpuEmbedGpuUploader {
		readonly mode: CpuEmbedUploadMode;
		readonly table: CpuEmbedLookupTable;
		readonly maxUploadsPerBatch: number;
		private readonly device: GPUDevice;
		private readonly slots: UploadStagingSlot[];
		private readonly unpackPipe: GPUComputePipeline | null;
		private activeBatch: CpuEmbedUploadBatch | null = null;
		private destroyed = false;

		constructor(
			device: GPUDevice,
			table: CpuEmbedLookupTable,
			opts: { mode?: CpuEmbedUploadMode; maxUploadsPerBatch?: number } = {},
		) {
			const mode = opts.mode ?? "raw_u16_decode";
			const maxUploadsPerBatch = opts.maxUploadsPerBatch ?? 1;
			assertValidUploadMode(mode);
			assertPositiveSafeInt("maxUploadsPerBatch", maxUploadsPerBatch, 64);
			this.device = device;
			this.table = table;
			this.mode = mode;
			this.maxUploadsPerBatch = maxUploadsPerBatch;
			this.slots = [];

			if (mode === "raw_u16_decode") {
				const stagingBytes = Math.max(16, table.maxBatchTokens * table.spec.rowBytes);
				const code = embedRowUnpackWGSL(table.spec.dtype);
				this.unpackPipe = device.createComputePipeline({
					label: `cpu_embed_unpack_${table.spec.dtype}`,
					layout: "auto",
					compute: {
						module: device.createShaderModule({ label: `cpu_embed_unpack_${table.spec.dtype}`, code }),
						entryPoint: "main",
					},
				});
				try {
					for (let s = 0; s < maxUploadsPerBatch; s++) {
						let rawStagingBuf: GPUBuffer | null = null;
						let paramsBuf: GPUBuffer | null = null;
						try {
							rawStagingBuf = device.createBuffer({
								label: `cpu_embed_raw_staging_${table.spec.dtype}_slot${s}`,
								size: stagingBytes,
								usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
							});
							paramsBuf = device.createBuffer({
								label: `cpu_embed_unpack_params_slot${s}`,
								size: 16,
								usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
							});
						} catch (err) {
							rawStagingBuf?.destroy();
							paramsBuf?.destroy();
							throw err;
						}
						this.slots.push({
							rawStagingBuf,
							paramsBuf,
							bgCache: new WeakMap<GPUBuffer, GPUBindGroup>(),
						});
					}
				} catch (err) {
					for (const slot of this.slots) {
						slot.rawStagingBuf.destroy();
						slot.paramsBuf.destroy();
					}
					this.slots.length = 0;
					throw err;
				}
			} else {
				this.unpackPipe = null;
			}
		}

		/** Exact VRAM accounting comparing this uploader against full GPU-resident `embed.weight`. */
		metrics(): CpuEmbedUploaderMetrics {
			const perSlotBytes =
				this.mode === "raw_u16_decode" ? this.table.maxBatchTokens * this.table.spec.rowBytes + 16 : 0;
			const stagingBytes = perSlotBytes * this.maxUploadsPerBatch;
			const fullBytes = this.table.spec.tableBytes;
			const saved = Math.max(0, fullBytes - stagingBytes);
			return {
				mode: this.mode,
				dtype: this.table.spec.dtype,
				vocabSize: this.table.spec.vocabSize,
				hiddenSize: this.table.spec.hiddenSize,
				maxBatchTokens: this.table.maxBatchTokens,
				rowBytes: this.table.spec.rowBytes,
				gpuStagingBytes: stagingBytes,
				fullGpuEmbedBytes: fullBytes,
				vramSavedBytes: saved,
				vramSavedMiB: saved / (1024 * 1024),
				vramReductionRatio: fullBytes > 0 ? saved / fullBytes : 0,
			};
		}

		private encodeIntoSlot(
			slotIdx: number,
			pass: GPUComputePassEncoder,
			tokenIds: ArrayLike<number>,
			dstHiddenF32Buf: GPUBuffer,
			dstOffsetFloats: number,
			prepared?: { paramsAb: ArrayBuffer; buffer: ArrayBuffer; byteLength: number },
		): CpuEmbedUploadStats {
			const paramsAb = prepared?.paramsAb ?? embedRowUnpackParams(tokenIds.length, this.table.spec.hiddenSize, dstOffsetFloats);
			const { buffer, byteLength } = prepared ?? this.table.gatherRawRows(tokenIds);
			const slot = this.slots[slotIdx]!;
			const pipe = this.unpackPipe!;

			this.device.queue.writeBuffer(slot.rawStagingBuf, 0, buffer, 0, byteLength);
			this.device.queue.writeBuffer(slot.paramsBuf, 0, paramsAb);

			let bg = slot.bgCache.get(dstHiddenF32Buf);
			if (!bg) {
				bg = this.device.createBindGroup({
					layout: pipe.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: slot.paramsBuf } },
						{ binding: 1, resource: { buffer: slot.rawStagingBuf } },
						{ binding: 2, resource: { buffer: dstHiddenF32Buf } },
					],
				});
				slot.bgCache.set(dstHiddenF32Buf, bg);
			}

			const wgX = Math.ceil((this.table.spec.hiddenSize >>> 1) / 64);
			pass.setPipeline(pipe);
			pass.setBindGroup(0, bg);
			pass.dispatchWorkgroups(wgX, tokenIds.length);
			return {
				mode: this.mode,
				numTokens: tokenIds.length,
				uploadedBytes: byteLength,
				bytesPerToken: byteLength / tokenIds.length,
				gpuDispatches: 1,
			};
		}

		/**
		 * Option-A bounded multi-upload batch owning its own `GPUCommandEncoder` & single `GPUComputePassEncoder`.
		 * Allows `1..maxUploadsPerBatch` distinct embedding uploads inside ONE compute pass with zero staging aliasing.
		 */
		beginUploadBatch(passDescriptor: GPUComputePassDescriptor = {}): CpuEmbedUploadBatch {
			if (this.destroyed) throw new Error("CpuEmbedGpuUploader has been destroyed");
			if (this.activeBatch !== null) {
				throw new Error("Another upload batch is still open on this uploader; call submit() or cancel() first");
			}
			const encoder = this.mode === "raw_u16_decode" ? this.device.createCommandEncoder({ label: "embed_upload" }) : null;
			const pass = encoder ? encoder.beginComputePass(passDescriptor) : null;
			return this.createBatchHandle(encoder, pass, true);
		}

		/**
		 * Option-A bounded multi-upload batch targeting a caller-owned `GPUComputePassEncoder`.
		 * Locks this uploader until the caller submits its enclosing command buffer and calls `releaseAfterSubmit()`
		 * (or `cancel()`), preventing unsubmitted staging overwrites across encoders or passes.
		 */
		beginExternalPassBatch(pass: GPUComputePassEncoder): CpuEmbedUploadBatch {
			if (this.destroyed) throw new Error("CpuEmbedGpuUploader has been destroyed");
			if (this.activeBatch !== null) {
				throw new Error("Another upload batch is still open on this uploader; call releaseAfterSubmit() or cancel() first");
			}
			if (this.mode !== "raw_u16_decode") {
				throw new Error("beginExternalPassBatch is only supported in raw_u16_decode mode");
			}
			return this.createBatchHandle(null, pass, false);
		}

		private createBatchHandle(
			encoder: GPUCommandEncoder | null,
			pass: GPUComputePassEncoder | null,
			ownsPass: boolean,
		): CpuEmbedUploadBatch {
			let used = 0;
			let isActive = true;
			const pendingDirect: Array<{ buf: ArrayBuffer; byteLength: number; dst: GPUBuffer; dstByteOffset: number }> = [];
			const uploader = this;

			const handle: CpuEmbedUploadBatch = {
				get remainingSlots(): number {
					return isActive ? uploader.maxUploadsPerBatch - used : 0;
				},
				get usedSlots(): number {
					return used;
				},
				get active(): boolean {
					return isActive;
				},
				encodeUpload(
					tokenIds: ArrayLike<number>,
					dstHiddenF32Buf: GPUBuffer,
					opts: { dstOffsetFloats?: number } = {},
				): CpuEmbedUploadStats {
					if (uploader.destroyed) throw new Error("CpuEmbedGpuUploader has been destroyed");
					if (!isActive) throw new Error("CpuEmbedUploadBatch is already sealed (submitted or cancelled)");
					if (used >= uploader.maxUploadsPerBatch) {
						throw new RangeError(
							`CpuEmbedUploadBatch slot capacity exhausted (${used}/${uploader.maxUploadsPerBatch}); submit() before encoding more uploads`,
						);
					}
					const dstOffsetFloats = opts.dstOffsetFloats ?? 0;
					validateTokenIds(tokenIds, uploader.table.spec.vocabSize, uploader.table.maxBatchTokens);
					validateDstRange(dstHiddenF32Buf, dstOffsetFloats, tokenIds.length, uploader.table.spec.hiddenSize);

					if (uploader.mode === "direct_f32") {
						const { buffer, byteLength } = uploader.table.lookupF32(tokenIds);
						const copy = buffer.slice(0, byteLength);
						pendingDirect.push({ buf: copy, byteLength, dst: dstHiddenF32Buf, dstByteOffset: dstOffsetFloats * 4 });
						used++;
						return {
							mode: uploader.mode,
							numTokens: tokenIds.length,
							uploadedBytes: byteLength,
							bytesPerToken: byteLength / tokenIds.length,
							gpuDispatches: 0,
						};
					}

					const stats = uploader.encodeIntoSlot(used, pass!, tokenIds, dstHiddenF32Buf, dstOffsetFloats);
					used++;
					return stats;
				},
				submit(): void {
					if (!ownsPass) {
						throw new Error("External-pass batch cannot submit; submit your command buffer and call releaseAfterSubmit()");
					}
					if (!isActive) throw new Error("CpuEmbedUploadBatch is already sealed (submitted or cancelled)");
					isActive = false;
					if (uploader.activeBatch === handle) uploader.activeBatch = null;
					if (uploader.mode === "direct_f32") {
						for (const item of pendingDirect) {
							uploader.device.queue.writeBuffer(item.dst, item.dstByteOffset, item.buf, 0, item.byteLength);
						}
						pendingDirect.length = 0;
						return;
					}
					pass!.end();
					uploader.device.queue.submit([encoder!.finish()]);
				},
				releaseAfterSubmit(): void {
					if (ownsPass) {
						throw new Error("Self-owned batch must call submit() or cancel(), not releaseAfterSubmit()");
					}
					if (!isActive) throw new Error("CpuEmbedUploadBatch is already sealed (released or cancelled)");
					isActive = false;
					if (uploader.activeBatch === handle) uploader.activeBatch = null;
				},
				cancel(): void {
					if (!isActive) return;
					if (!ownsPass && used > 0) {
						throw new Error(
							"Cannot cancel external-pass batch after encoding uploads because caller owns the command encoder; submit or discard the encoder and call releaseAfterSubmit()",
						);
					}
					isActive = false;
					pendingDirect.length = 0;
					if (uploader.activeBatch === handle) uploader.activeBatch = null;
					if (ownsPass && pass && encoder) {
						pass.end();
						encoder.finish(); // discard without submitting
					}
				},
			};

			this.activeBatch = handle;
			return handle;
		}

		/**
		 * Standalone single-upload convenience helper into `dstHiddenF32Buf` (at `dstOffsetFloats`).
		 * - In `"raw_u16_decode"` mode, submits a standalone single-upload pass immediately (`slot 0`).
		 *   Passing raw `opts.pass` is rejected synchronously BEFORE any gather/write to prevent silent staging
		 *   aliasing across unsubmitted passes — use `beginUploadBatch()` or `beginExternalPassBatch(pass)` instead.
		 * - In `"direct_f32"` mode, writes `K * 9.000 KiB` directly into `dstHiddenF32Buf` (`0` dispatches).
		 */
		uploadAndEncode(
			tokenIds: ArrayLike<number>,
			dstHiddenF32Buf: GPUBuffer,
			opts: {
				pass?: GPUComputePassEncoder;
				dstOffsetFloats?: number;
				/** @deprecated Ignored; bind groups are strictly scoped per uploader slot to prevent cross-uploader aliasing. */
				bindGroupCache?: Map<GPUBuffer, GPUBindGroup>;
			} = {},
		): CpuEmbedUploadStats {
			if (this.destroyed) throw new Error("CpuEmbedGpuUploader has been destroyed");
			if (this.activeBatch !== null) {
				throw new Error("Another upload batch is still open on this uploader; call submit() or cancel() first");
			}
			const dstOffsetFloats = opts.dstOffsetFloats ?? 0;
			validateTokenIds(tokenIds, this.table.spec.vocabSize, this.table.maxBatchTokens);
			validateDstRange(dstHiddenF32Buf, dstOffsetFloats, tokenIds.length, this.table.spec.hiddenSize);

			if (this.mode === "direct_f32") {
				const { buffer, byteLength } = this.table.lookupF32(tokenIds);
				this.device.queue.writeBuffer(dstHiddenF32Buf, dstOffsetFloats * 4, buffer, 0, byteLength);
				return {
					mode: this.mode,
					numTokens: tokenIds.length,
					uploadedBytes: byteLength,
					bytesPerToken: byteLength / tokenIds.length,
					gpuDispatches: 0,
				};
			}

			if (opts.pass) {
				throw new Error(
					"Raw opts.pass is disallowed in uploadAndEncode(raw_u16_decode) to prevent staging-buffer aliasing before queue.submit(); use beginUploadBatch() or beginExternalPassBatch(pass).",
				);
			}

			// Prepare uniform & gather rows BEFORE opening a GPUCommandEncoder/pass so an unloaded paged row throws with zero GPU leaks.
			const paramsAb = embedRowUnpackParams(tokenIds.length, this.table.spec.hiddenSize, dstOffsetFloats);
			const { buffer, byteLength } = this.table.gatherRawRows(tokenIds);
			const enc = this.device.createCommandEncoder({ label: "embed_upload" });
			const pass = enc.beginComputePass();
			let stats: CpuEmbedUploadStats;
			try {
				stats = this.encodeIntoSlot(0, pass, tokenIds, dstHiddenF32Buf, dstOffsetFloats, { paramsAb, buffer, byteLength });
			} catch (err) {
				pass.end();
				enc.finish();
				throw err;
			}
			pass.end();
			this.device.queue.submit([enc.finish()]);
			return stats;
		}

		destroy(): void {
			if (this.destroyed) return;
			if (this.activeBatch) {
				try {
					this.activeBatch.cancel();
				} catch {
					// External-pass batch with encoded uploads: release handle on uploader teardown
					this.activeBatch.releaseAfterSubmit();
				}
			}
			this.destroyed = true;
			for (const slot of this.slots) {
				slot.rawStagingBuf.destroy();
				slot.paramsBuf.destroy();
			}
			this.slots.length = 0;
		}
	}

// ------------------------------------------------------------------ 5. Standalone 16 GB Profile Integration

/**
 * Integrates `CpuEmbedGpuUploader` with landed `planInkling16GbProfile(..., { embedPolicy: "cpu_indexed_zero_vram" })`
 * while explicitly accounting for the uploader's tiny GPU staging + uniform buffers (`<= 36.02 KiB` for K=8).
 */
export function plan16GbWithCpuEmbedAdapter(
	profileId: Inkling16GbProfileId,
	opts: {
		contextTokens?: number;
		maxBatchTokens?: number;
		maxUploadsPerBatch?: number;
		mode?: CpuEmbedUploadMode;
	} = {},
): Inkling16GbCpuEmbedAdapterPlan {
	const contextTokens = opts.contextTokens ?? 32_768;
	const maxBatchTokens = opts.maxBatchTokens ?? INKLING_EMBED_DEFAULT_MAX_BATCH;
	const maxUploadsPerBatch = opts.maxUploadsPerBatch ?? 1;
	const mode = opts.mode ?? "raw_u16_decode";
	assertPositiveSafeInt("maxBatchTokens", maxBatchTokens, 1024);
	assertPositiveSafeInt("maxUploadsPerBatch", maxUploadsPerBatch, 64);
	assertValidUploadMode(mode);

	const basePlan = planInkling16GbProfile(profileId, {
		contextTokens,
		embedPolicy: "cpu_indexed_zero_vram",
	});
	const cpuEmbedStagingBytes =
		mode === "raw_u16_decode" ? (maxBatchTokens * INKLING_EMBED_ROW_BYTES + 16) * maxUploadsPerBatch : 0;
	const effectivePeakVramBytes = basePlan.memory.totalPeakVramBytes + cpuEmbedStagingBytes;
	const effectiveHeadroomBytes = basePlan.memory.gpuCeilingBytes - effectivePeakVramBytes;
	const vramSavedVsGpuEmbedBytes = INKLING_EMBED_GPU_BYTES - cpuEmbedStagingBytes;

	return {
		profileId,
		contextTokens,
		maxBatchTokens,
		basePlan,
		cpuEmbedStagingBytes,
		effectivePeakVramBytes,
		effectivePeakVramGiB: effectivePeakVramBytes / (1024 * 1024 * 1024),
		effectiveHeadroomBytes,
		effectiveHeadroomMiB: effectiveHeadroomBytes / (1024 * 1024),
		vramSavedVsGpuEmbedBytes,
		vramSavedVsGpuEmbedMiB: vramSavedVsGpuEmbedBytes / (1024 * 1024),
		fitsStrictCeiling: effectivePeakVramBytes <= basePlan.memory.gpuCeilingBytes,
		all3072ExpertsResident: basePlan.memory.all3072ExpertsResident,
		opfsSpillsAtContext: basePlan.memory.coldExpertsInOpfs,
	};
}
