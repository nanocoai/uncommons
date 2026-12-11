// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/loader/inkling-pack-loader.ts
//
// Zero-Node-dependency browser/Bun loader bridging Mission 2c.2 (`OpenPack`) and Mission 2c.3
// (`scripts/pack-inkling-r2.ts` schemaVersion 1 pre-quantized shard packs) directly into
// `InklingRealEngine` WebGPU buffers with <= 16 MiB bounded chunk streaming and zero GPU re-quantization.

import {
	validatePackManifest,
	type BackgroundFillHandle,
	type OpenPack,
	type PackManifest,
} from "./inkling-opfs-store.ts";
import {
	createBoundedExpertController,
	planBoundedExpertSlots,
	type BoundedExpertController,
	type BoundedExpertEvictionPolicy,
	type BoundedExpertPlacementPolicy,
	type BoundedExpertSlotPlan,
	type LayerExpertSlotCache,
} from "./inkling-bounded-expert-cache.ts";
import {
	defaultInkling2MiniPrewarmLayerOrder,
	isInkling2MiniPublishedGeometry,
} from "./inkling-expert-prewarm-manifest.ts";
import { PagedCpuEmbedTable } from "./inkling-cpu-embed.ts";
import { buildQ4EmbedTable, type Q4EmbedTable } from "./inkling-gpu-embed-q4.ts";
import type { GpuBankPlan, GpuBankSlice, SafetensorsDType } from "./safetensors.ts";
import { q3DenseBufferSizes } from "../quant/inkling-dense-q3.ts";
import { Q25_WORDS_PER_GROUP, q25ByteLength } from "../quant/inkling-mixed-moe-quant.ts";
import { denseQuantBufferSizes } from "../webgpu/inkling-dense-quant.ts";
import { q3ByteLength } from "../webgpu/inkling-q3-kstep-moe.ts";
import {
	isLoopLayer,
	isSlidingLayer,
	parseInklingRealConfig,
	type InklingHeaderValidation,
	type InklingRealConfig,
} from "../runtime/inkling-real-types.ts";

export const PACK_UPLOAD_CHUNK_BYTES = 16 * 1024 * 1024;
/** Uploads a `PackUploadQueue` runs at once; each holds up to two chunks in memory. */
const PACK_UPLOAD_CONCURRENCY = 4;
const PACK_TENSOR_ALIGN_BYTES = 256;
/** Maximum largest-plane byte span per coalesced foreground cold-expert read run. */
const MAX_COALESCED_EXPERT_READ_BYTES = 8 * 1024 * 1024;
/** Maximum concurrent cold-expert reads across a progressive controller. */
const EXPERT_RUN_CONCURRENCY = 4;
/** Track 6o: bounded row chunk sizes for streaming BF16 `embed.weight` -> GPU Q4 (`18 MiB` local / `9 MiB` remote on H=2304). */
const STREAM_Q4_EMBED_LOCAL_CHUNK_ROWS = 4096;
const STREAM_Q4_EMBED_NETWORK_CHUNK_ROWS = 2048;

/** Consume integrity-hash blocks exactly once across sequential row-sized embedding reads. */
export function createChunkAlignedEmbedRowReader(
	rawRead: (offset: number, length: number, signal?: AbortSignal) => Promise<Uint8Array>,
	embedOffset: number,
	embedBytes: number,
	rowBytes: number,
	hashChunkBytes: number,
	signal: AbortSignal,
): (start: number, count: number) => Promise<Uint8Array> {
	if (!Number.isSafeInteger(embedOffset) || embedOffset < 0) {
		throw new RangeError(`Invalid embedOffset: ${embedOffset}`);
	}
	if (!Number.isSafeInteger(embedBytes) || embedBytes < 0) {
		throw new RangeError(`Invalid embedBytes: ${embedBytes}`);
	}
	if (!Number.isSafeInteger(rowBytes) || rowBytes < 1) {
		throw new RangeError(`Invalid rowBytes: ${rowBytes}`);
	}
	if (!Number.isSafeInteger(hashChunkBytes) || hashChunkBytes < 1) {
		throw new RangeError(`Invalid hashChunkBytes: ${hashChunkBytes}`);
	}
	// Batch complete digests to avoid issuing one storage or range read per small hash.
	const readWindowBytes = Math.max(hashChunkBytes, Math.floor(PACK_UPLOAD_CHUNK_BYTES / hashChunkBytes) * hashChunkBytes);
	let position = 0;
	let blockStart = -1;
	let block: Uint8Array | null = null;
	return async (start, count) => {
		signal.throwIfAborted();
		if (!Number.isSafeInteger(start) || !Number.isSafeInteger(count) || start < 0 || count < 0) {
			throw new RangeError(`Invalid embedding read range: start=${start}, count=${count}`);
		}
		const byteLength = count * rowBytes;
		if (start * rowBytes !== position || position + byteLength > embedBytes) {
			throw new RangeError(`Non-sequential embedding read at row ${start}, expected byte offset ${position}`);
		}
		const out = new Uint8Array(byteLength);
		let cursor = position;
		let written = 0;
		while (written < byteLength) {
			const nextBlockStart = Math.floor(cursor / readWindowBytes) * readWindowBytes;
			if (!block || nextBlockStart !== blockStart) {
				const length = Math.min(readWindowBytes, embedBytes - nextBlockStart);
				const nextBlock = await rawRead(embedOffset + nextBlockStart, length, signal);
				signal.throwIfAborted();
				if (nextBlock.byteLength !== length) {
					throw new RangeError(`Short embedding block read: got ${nextBlock.byteLength}, expected ${length}`);
				}
				blockStart = nextBlockStart;
				block = nextBlock;
			}
			const from = cursor - blockStart;
			const take = Math.min(byteLength - written, block.byteLength - from);
			out.set(block.subarray(from, from + take), written);
			cursor += take;
			written += take;
		}
		position = cursor;
		if (position >= embedBytes) block = null;
		return out;
	};
}

export type PreQuantizedDenseFormat = "q3a" | "q4";
export type PreQuantizedMoeFormat = "q25" | "q3";
export type PreQuantizedKvFormat = "f16" | "q8" | "kv35_hadamard";
export type PreQuantizedEmbedPlacement = "cpu" | "gpu";

export interface PreQuantizedPackRuntimeConfig {
	engine: "real" | "spec";
	denseFormat: PreQuantizedDenseFormat;
	lmHeadFormat: "q4";
	moeFormat: PreQuantizedMoeFormat;
	kvFormat: PreQuantizedKvFormat;
	embedPlacement: PreQuantizedEmbedPlacement;
	drafterFormat: "q4" | null;
	maxGlobalPositionsRecommended?: number;
}

export interface PreQuantizedPackTensor {
	name: string;
	sourceName: string;
	encoding: string;
	shape: number[];
	bytes: number;
	globalOffset: number;
	shardIndex: number;
	shardOffset: number;
	shardSpan: number;
	sha256: string;
	placement: "gpu" | "cpu" | "mtp";
}

export type FusedAttnBlockName = "k" | "v" | "q" | "gate" | "r" | "sink";

export interface FusedAttnLayout {
	alignRows: number;
	fusedRows: number;
	blocks: readonly [FusedAttnBlockName, number][];
	starts: Map<FusedAttnBlockName, number>;
}

export interface PreQuantizedDenseSpec {
	sourceName: string;
	format: PreQuantizedDenseFormat;
	rows: number;
	cols: number;
	/** Plane tensors in InklingRealEngine bind order: Q3A [lo2, hi1, meta], Q4 [lo4, meta]. */
	planes: PreQuantizedPackTensor[];
	/** Exact byte lengths to upload per plane (allows unpaddedVocabSize prefix for unembed.weight). */
	uploadBytes: number[];
}

export interface PreQuantizedExpertMatrixSpec {
	sourceName: string;
	format: PreQuantizedMoeFormat;
	experts: number;
	rowsPerExpert: number;
	cols: number;
	/** Q25: [packed, scales]; Q3: [lo, hi, scales]. */
	planes: PreQuantizedPackTensor[];
}

export interface PreQuantizedLayerExpertsSpec {
	layerIdx: number;
	format: PreQuantizedMoeFormat;
	w13: PreQuantizedExpertMatrixSpec;
	w2: PreQuantizedExpertMatrixSpec;
}

export interface PreQuantizedPackPlan {
	profile: string;
	runtimeConfig: PreQuantizedPackRuntimeConfig;
	resolvedDenseFormat: PreQuantizedDenseFormat;
	resolvedLmHeadFormat: "q4";
	resolvedMoeFormat: PreQuantizedMoeFormat;
	resolvedEmbedPlacement: PreQuantizedEmbedPlacement;
	resolvedKvFormat: PreQuantizedKvFormat;
	streamBytes: number;
	rawGpuTensors: PreQuantizedPackTensor[];
	cpuMetaTensors: PreQuantizedPackTensor[];
	/** Raw `model.llm.embed.weight` tensor metadata (for lazy paged CPU embedding or eager load). */
	embedTensor: PreQuantizedPackTensor;
	/** Individual dense projections keyed by sourceName (e.g. model.llm.layers.0.attn.wo_ud.weight). */
	denseBySourceName: Map<string, PreQuantizedDenseSpec>;
	/** Per-layer 6 attention input projections in block order [k, v, q, gate, r, sink]. */
	attnInputsByLayer: Array<Record<FusedAttnBlockName, PreQuantizedDenseSpec>>;
	unembed: PreQuantizedDenseSpec;
	expertsByLayer: PreQuantizedLayerExpertsSpec[];
	coreUploadBytes: number;
	expertUploadBytes: number;
	totalUploadBytes: number;
	matchedTensorCount: number;
}

export interface ProgressiveExpertCoord {
	layer: number;
	expert: number;
}

export interface ProgressiveExpertProgress {
	expertsResident: number;
	totalExperts: number;
	shardsCached: number;
	totalShards: number;
	coldFetches: number;
	backgroundUploads: number;
	backgroundRunning: boolean;
	backgroundPaused: boolean;
	complete: boolean;
}

export interface ProgressiveExpertController {
	readonly numLayers: number;
	readonly expertsPerLayer: number;
	readonly totalExperts: number;
	/** O(1) check: true if `layerIdx` (or any layer when omitted) still has unuploaded cold experts. */
	hasColdExperts(layerIdx?: number): boolean;
	isResident(layerIdx: number, expertId: number): boolean;
	/** Ensure requested experts are resident. Cancellation detaches this caller; other callers/background owners keep shared uploads alive. */
	ensureExperts(layerIdx: number, expertIds: Iterable<number>, opts?: { signal?: AbortSignal }): Promise<number>;
	/**
	 * Bulk-hydrate all remaining cold shards to OPFS in parallel (default concurrency 6) and stream-upload
	 * newly-cached experts into GPU VRAM as shards commit. Respects `signal` and `stop()` cleanly.
	 */
	hydrateAll(opts?: { concurrency?: number; signal?: AbortSignal }): Promise<number>;
	/** Upload up to `maxExperts` cold experts whose pack shards are already committed in local OPFS storage. */
	pumpCachedExperts(maxExperts?: number): Promise<number>;
	/** Start pausable background OPFS shard fill and automatically upload experts to GPU as shards commit. */
	startBackgroundFill(opts?: { concurrency?: number; onProgress?: (p: ProgressiveExpertProgress) => void }): void;
	/** Ref-counted pause/resume for background OPFS & GPU fill (used during foreground network expert fetches). */
	pauseBackground(): void;
	resumeBackground(): void;
	/** Ref-counted pause/resume for background GPU buffer uploads only (keeps OPFS network shard downloads flowing during decode). */
	pauseGpuUploads?(): void;
	resumeGpuUploads?(): void;
	/** Permanently stop background fill and prevent any further GPU writes (called on engine.destroy()). */
	stop(): void;
	getProgress(): ProgressiveExpertProgress;
}

export interface PreQuantizedLayerExpertBuffers {
	format: PreQuantizedMoeFormat;
	q25W13?: { packed: GPUBuffer; scales: GPUBuffer };
	q25W2?: { packed: GPUBuffer; scales: GPUBuffer };
	q3W13?: { lo: GPUBuffer; hi: GPUBuffer; scales: GPUBuffer };
	q3W2?: { lo: GPUBuffer; hi: GPUBuffer; scales: GPUBuffer };
}

export interface PreQuantizedEngineWeights {
	denseFormat: PreQuantizedDenseFormat;
	lmHeadFormat: "q4";
	moeFormat: PreQuantizedMoeFormat;
	fusedAttnProjections: boolean;
	/** Quantized plane buffers keyed by source tensor name (wo_ud, k/v_sconv.weight_proj, unembed, and attn inputs if unfused). */
	denseByName: Map<string, GPUBuffer[]>;
	/** Per-layer fused attention plane buffers (Q3A: [lo2, hi1, meta], Q4: [lo4, meta]) when fusedAttnProjections is true. */
	fusedAttnByLayer: GPUBuffer[][] | null;
	expertsByLayer: PreQuantizedLayerExpertBuffers[];
	/** All GPU buffers allocated for pre-quantized dense & expert weights (owned by InklingRealEngine). */
	ownedBuffers: GPUBuffer[];
	/** Present when loaded with `progressive: true`; tracks 24x128 expert residency & on-demand Range uploads. */
	progressive?: ProgressiveExpertController | null;
	/** Present when loaded with `maxExpertGpuBytes` or `boundedExpertSlotsByLayer` below full residency. */
	boundedExperts?: BoundedExpertController | null;
	/** Track 6m: Present when `embedPlacement === "cpu"` uses a lazy-slab OPFS-backed LRU row cache. */
	pagedCpuEmbed?: PagedCpuEmbedTable | null;
	/** Track 6o: Present when `embedPlacement === "cpu"` and `gpuQ4Embed === true` streamed directly into GPU Q4. */
	q4EmbedTable?: Q4EmbedTable | null;
}

export interface LoadedPreQuantizedPack {
	config: InklingRealConfig;
	validation: InklingHeaderValidation;
	bankPlan: GpuBankPlan;
	bankBuffers: GPUBuffer[];
	cpuMeta: Map<string, Uint8Array>;
	expertModes: Map<number, "nvfp4" | "mxfp8">;
	preQuantized: PreQuantizedEngineWeights;
	resolvedOpts: {
		denseFormat: PreQuantizedDenseFormat;
		lmHeadFormat: "q4";
		moeFormat: PreQuantizedMoeFormat;
		embedPlacement: PreQuantizedEmbedPlacement;
		kvFormat: PreQuantizedKvFormat;
		fusedAttnProjections: boolean;
	};
	/** True when progressive core shard OPFS hydration hit QuotaExceededError and fell back to Range reads. */
	coreHydrateQuotaExceeded?: boolean;
}

export interface PackLoadOptions {
	denseFormat?: string;
	lmHeadFormat?: string;
	moeFormat?: string;
	embedPlacement?: PreQuantizedEmbedPlacement;
	kvFormat?: PreQuantizedKvFormat;
	fusedAttnProjections?: boolean;
	maxBankBytes?: number;
	/**
	 * When true (Mission 2c.6 progressive boot), upload only non-expert core tensors + already-OPFS-cached
	 * experts + optional `prewarmExperts` upfront, allocate permanent expert GPU buffers, and lazily Range-fetch
	 * cold experts on demand while background OPFS fill streams remaining shards to full residency.
	 */
	progressive?: boolean;
	/** Optional hot-expert coordinates to upload during progressive boot before marking ready. */
	prewarmExperts?: ReadonlyArray<ProgressiveExpertCoord>;
	/** Auto-start background OPFS shard fill + GPU upload pump after progressive engine construction (default true). */
	autoBackgroundFill?: boolean;
	/** Concurrency for background OPFS shard fill (default 2, max 6). */
	backgroundFillConcurrency?: number;
	/**
	 * Track 6a bounded GPU expert cache: cap total GPU expert buffer bytes across all layers
	 * (e.g. `5.5 * 1024**3` or `6.0 * 1024**3` for `16gb-q25-v1`) without repacking weights.
	 * Bounded layers allocate only `C_l < E` GPU slots and stream misses from OPFS/pack on demand.
	 */
	maxExpertGpuBytes?: number;
	/** Optional explicit per-layer GPU expert slot capacities (`topK <= C_l <= E`). */
	boundedExpertSlotsByLayer?: readonly number[];
	/** Slot distribution strategy when `maxExpertGpuBytes` is set without `boundedExpertSlotsByLayer` (default `"loop-resident"`). */
	boundedExpertPolicy?: BoundedExpertPlacementPolicy;
	/** Optional positive finite per-layer demand weights for `"loop-weighted"` / `"weighted"` slot allocation. */
	boundedExpertLayerWeights?: readonly number[];
	/** Minimum slots reserved per bounded layer (default `Math.max(topK, 32)` for `"loop-resident"`, `16` for weighted). */
	boundedExpertMinSlots?: number;
	/** Max newly loaded experts per bounded prefill wave (default 8). */
	boundedPrefillMaxColdExperts?: number;
	/** Eviction policy on bounded GPU expert layers (`"hybrid"` default, or `"lru"` for A/B). */
	boundedEvictionPolicy?: BoundedExpertEvictionPolicy;
	/**
	 * Track 6l: When true (default), bounded loads of published Inkling 2 Mini geometry without explicit
	 * `prewarmExperts` seed bounded layers from the built-in frequency-ranked prewarm prior (sorted ascending
	 * for coalesced OPFS reads, and OPFS-only when `progressive` is true). Set `false` or pass explicit
	 * `prewarmExperts: []` to force legacy sequential `0..capacity-1` seeding.
	 */
	boundedDefaultPrewarm?: boolean;
	/** When true, stream `embed.weight` in bounded chunks directly into a GPU Q4 table (zero 883 MiB host buffer). */
	gpuQ4Embed?: boolean;
	/**
	 * Track 6m: Keep `embedPlacement: "cpu"` rows in a bounded lazy-slab OPFS-backed LRU cache
	 * (default `true` whenever `!progressive` or all `embed.weight` shards are cached in OPFS, and `!gpuQ4Embed`).
	 * Cuts live 16 GB CPU RSS by ~847-870 MiB and eliminates 883.4 MiB of warm-resume I/O with 0-ULP BF16 parity.
	 * Pass `false` to force legacy monolithic CPU RAM loading.
	 */
	pagedCpuEmbed?: boolean;
	/** Max rows held in `PagedCpuEmbedTable` (default `8192` -> <= 36.9 MiB on Inkling 2 Mini). */
	cpuEmbedMaxCacheRows?: number;
	signal?: AbortSignal;
	onProgress?: (p: { phase: string; loadedBytes: number; totalBytes: number; percent: number }) => void;
	onProgressiveProgress?: (p: ProgressiveExpertProgress) => void;
}

const RAW_ENCODING_TO_DTYPE: Record<string, SafetensorsDType> = {
	raw_bf16: "BF16",
	raw_f16: "F16",
	raw_f32: "F32",
	raw_f64: "F64",
	raw_u8: "U8",
	raw_i8: "I8",
	raw_u16: "U16",
	raw_i16: "I16",
	raw_u32: "U32",
	raw_i32: "I32",
	raw_u64: "U64",
	raw_i64: "I64",
	raw_f8_e4m3: "F8_E4M3",
	raw_f8_e5m2: "F8_E5M2",
	raw_bool: "BOOL",
};

function alignUp(n: number, align: number): number {
	return Math.ceil(n / align) * align;
}

function alignUp4(n: number): number {
	return (n + 3) & ~3;
}

function shapeEquals(actual: readonly number[], expected: readonly number[]): boolean {
	if (actual.length !== expected.length) return false;
	for (let i = 0; i < actual.length; i++) {
		if (actual[i] !== expected[i]) return false;
	}
	return true;
}

function parseRuntimeConfig(raw: unknown): PreQuantizedPackRuntimeConfig {
	if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
		throw new Error("Pack manifest is missing runtimeConfig");
	}
	const r = raw as Record<string, unknown>;
	if (r.engine !== "real" && r.engine !== "spec") {
		throw new RangeError(`Unsupported pack runtimeConfig.engine "${String(r.engine)}"`);
	}
	if (r.denseFormat !== "q3a" && r.denseFormat !== "q4") {
		throw new RangeError(`Unsupported pack runtimeConfig.denseFormat "${String(r.denseFormat)}"`);
	}
	if (r.lmHeadFormat !== "q4") {
		throw new RangeError(`Unsupported pack runtimeConfig.lmHeadFormat "${String(r.lmHeadFormat)}"`);
	}
	if (r.moeFormat !== "q25" && r.moeFormat !== "q3") {
		throw new RangeError(`Unsupported pack runtimeConfig.moeFormat "${String(r.moeFormat)}"`);
	}
	if (r.kvFormat !== "kv35_hadamard" && r.kvFormat !== "f16" && r.kvFormat !== "q8") {
		throw new RangeError(`Unsupported pack runtimeConfig.kvFormat "${String(r.kvFormat)}"`);
	}
	if (r.embedPlacement !== "cpu" && r.embedPlacement !== "gpu") {
		throw new RangeError(`Unsupported pack runtimeConfig.embedPlacement "${String(r.embedPlacement)}"`);
	}
	if (r.drafterFormat !== null && r.drafterFormat !== "q4") {
		throw new RangeError(`Unsupported pack runtimeConfig.drafterFormat "${String(r.drafterFormat)}"`);
	}
	return {
		engine: r.engine,
		denseFormat: r.denseFormat,
		lmHeadFormat: r.lmHeadFormat,
		moeFormat: r.moeFormat,
		kvFormat: r.kvFormat,
		embedPlacement: r.embedPlacement,
		drafterFormat: r.drafterFormat,
		maxGlobalPositionsRecommended:
			typeof r.maxGlobalPositionsRecommended === "number" ? r.maxGlobalPositionsRecommended : undefined,
	};
}

function indexPackTensors(manifest: PackManifest, streamBytes: number): Map<string, PreQuantizedPackTensor> {
	if (!Array.isArray(manifest.tensors) || manifest.tensors.length === 0) {
		throw new Error("Pack manifest is missing tensors[]");
	}
	const byName = new Map<string, PreQuantizedPackTensor>();
	for (const raw of manifest.tensors) {
		const t = raw as Partial<PreQuantizedPackTensor> | null;
		if (!t || typeof t.name !== "string" || !t.name || typeof t.encoding !== "string") {
			throw new Error("Invalid tensor entry in pack manifest");
		}
		if (byName.has(t.name)) throw new Error(`Duplicate tensor "${t.name}" in pack manifest`);
		if (!Array.isArray(t.shape) || !t.shape.every((d) => Number.isSafeInteger(d) && d >= 0)) {
			throw new RangeError(`Invalid shape for pack tensor "${t.name}"`);
		}
		if (
			!Number.isSafeInteger(t.bytes) ||
			t.bytes! < 0 ||
			!Number.isSafeInteger(t.globalOffset) ||
			t.globalOffset! < 0 ||
			t.globalOffset! % PACK_TENSOR_ALIGN_BYTES !== 0 ||
			t.globalOffset! + t.bytes! > streamBytes
		) {
			throw new RangeError(`Out-of-bounds or unaligned range for pack tensor "${t.name}"`);
		}
		byName.set(t.name, t as PreQuantizedPackTensor);
	}
	return byName;
}

/** Exact fused attention block layout matching `InklingRealEngine.initDenseProjections`. */
export function computeFusedAttnLayout(
	cfg: InklingRealConfig,
	minStorageBufferOffsetAlignment: number,
): FusedAttnLayout {
	const alignRows = Math.max(16, Math.max(256, minStorageBufferOffsetAlignment) / 4);
	const q = cfg.numAttentionHeads * cfg.headDim;
	const kv = cfg.numKeyValueHeads * cfg.headDim;
	const rel = cfg.numAttentionHeads * cfg.dRel;
	const blocks: [FusedAttnBlockName, number][] = [
		["k", kv],
		["v", kv],
		["q", q],
		["gate", q],
		["r", rel],
		["sink", cfg.numAttentionHeads],
	];
	const starts = new Map<FusedAttnBlockName, number>();
	let fusedRows = 0;
	for (const [name, rows] of blocks) {
		fusedRows = Math.ceil(fusedRows / alignRows) * alignRows;
		starts.set(name, fusedRows);
		fusedRows += rows;
	}
	return { alignRows, fusedRows, blocks, starts };
}

/** Row byte stride per plane in InklingRealEngine bind order: Q3A [lo2, hi1, meta], Q4 [lo4, meta]. */
export function densePlaneRowBytes(format: PreQuantizedDenseFormat, cols: number): number[] {
	if (format === "q3a") {
		const z = q3DenseBufferSizes("q3a", 1, cols);
		return [z.lo2Bytes, z.hi1Bytes, z.metaBytes];
	}
	const z = denseQuantBufferSizes("q4", 1, cols);
	return [z.lo4Bytes, z.metaBytes];
}

/** Validate a schemaVersion 1 pack manifest against `cfg` and plan every raw, dense, and expert tensor upload. */
export function parsePreQuantizedPackPlan(
	manifest: PackManifest,
	cfg: InklingRealConfig,
	opts: PackLoadOptions = {},
): PreQuantizedPackPlan {
	validatePackManifest(manifest);
	const runtimeConfig = parseRuntimeConfig(manifest.runtimeConfig);

	if (opts.denseFormat !== undefined && opts.denseFormat !== runtimeConfig.denseFormat) {
		throw new RangeError(
			`Pack denseFormat "${runtimeConfig.denseFormat}" does not match requested denseFormat "${opts.denseFormat}"`,
		);
	}
	if (opts.lmHeadFormat !== undefined && opts.lmHeadFormat !== runtimeConfig.lmHeadFormat) {
		throw new RangeError(
			`Pack lmHeadFormat "${runtimeConfig.lmHeadFormat}" does not match requested lmHeadFormat "${opts.lmHeadFormat}"`,
		);
	}
	if (opts.moeFormat !== undefined && opts.moeFormat !== runtimeConfig.moeFormat) {
		throw new RangeError(
			`Pack moeFormat "${runtimeConfig.moeFormat}" does not match requested moeFormat "${opts.moeFormat}"`,
		);
	}

	const resolvedDenseFormat = runtimeConfig.denseFormat;
	const resolvedLmHeadFormat = runtimeConfig.lmHeadFormat;
	const resolvedMoeFormat = runtimeConfig.moeFormat;
	const resolvedEmbedPlacement = opts.embedPlacement ?? runtimeConfig.embedPlacement;
	const resolvedKvFormat = opts.kvFormat ?? runtimeConfig.kvFormat;

	const streamBytes =
		(manifest.shards.length - 1) * manifest.shardBytes + manifest.shards[manifest.shards.length - 1]!.bytes;
	const byName = indexPackTensors(manifest, streamBytes);

	const H = cfg.hiddenSize;
	const V = cfg.vocabSize;
	const nQ = cfg.numAttentionHeads * cfg.headDim;
	const nKV = cfg.numKeyValueHeads * cfg.headDim;
	const nR = cfg.numAttentionHeads * cfg.dRel;
	const E = cfg.nRoutedExperts;
	const I = cfg.intermediateSize;
	const K = cfg.sconvKernelSize;
	const numLoop = cfg.loopEnd - cfg.loopStart;
	const R = cfg.gateRank;

	const matched = new Set<string>();
	const requireTensor = (
		name: string,
		expectedEncoding: string,
		expectedShape: readonly number[],
		expectedBytes: number,
	): PreQuantizedPackTensor => {
		const t = byName.get(name);
		if (!t) throw new Error(`Missing required pack tensor "${name}"`);
		if (t.encoding !== expectedEncoding) {
			throw new RangeError(`Pack tensor "${name}" encoding "${t.encoding}" != expected "${expectedEncoding}"`);
		}
		if (!shapeEquals(t.shape, expectedShape)) {
			throw new RangeError(
				`Pack tensor "${name}" shape ${JSON.stringify(t.shape)} != expected ${JSON.stringify(expectedShape)}`,
			);
		}
		if (t.bytes !== expectedBytes) {
			throw new RangeError(`Pack tensor "${name}" bytes ${t.bytes} != expected ${expectedBytes}`);
		}
		matched.add(name);
		return t;
	};

	const rawGpuSet = new Map<string, PreQuantizedPackTensor>();
	const cpuMetaSet = new Map<string, PreQuantizedPackTensor>();
	const requireRaw = (
		name: string,
		encoding: "raw_bf16" | "raw_f32",
		shape: readonly number[],
		dest: "gpu" | "cpu" | "both",
	): PreQuantizedPackTensor => {
		const elemBytes = encoding === "raw_bf16" ? 2 : 4;
		const expectedBytes = shape.reduce((a, b) => a * b, 1) * elemBytes;
		const t = requireTensor(name, encoding, shape, expectedBytes);
		if (dest === "gpu" || dest === "both") rawGpuSet.set(name, t);
		if (dest === "cpu" || dest === "both") cpuMetaSet.set(name, t);
		return t;
	};

	const requireDense = (
		sourceName: string,
		format: PreQuantizedDenseFormat,
		rows: number,
		cols: number,
		uploadRows = rows,
	): PreQuantizedDenseSpec => {
		if (format === "q3a") {
			const sz = q3DenseBufferSizes("q3a", rows, cols);
			const up = q3DenseBufferSizes("q3a", uploadRows, cols);
			const lo2 = requireTensor(`${sourceName}.q3a_lo2`, "q3a_g64_lo2", [rows, cols / 16], sz.lo2Bytes);
			const hi1 = requireTensor(`${sourceName}.q3a_hi1`, "q3a_g64_hi1", [rows, cols / 32], sz.hi1Bytes);
			const meta = requireTensor(`${sourceName}.q3a_meta`, "q3a_g64_meta", [rows, sz.groupsPerRow], sz.metaBytes);
			return {
				sourceName,
				format,
				rows: uploadRows,
				cols,
				planes: [lo2, hi1, meta],
				uploadBytes: [up.lo2Bytes, up.hi1Bytes, up.metaBytes],
			};
		}
		const sz = denseQuantBufferSizes("q4", rows, cols);
		const up = denseQuantBufferSizes("q4", uploadRows, cols);
		const lo4 = requireTensor(`${sourceName}.q4_lo4`, "q4_g64_lo4", [rows, cols / 8], sz.lo4Bytes);
		const meta = requireTensor(`${sourceName}.q4_meta`, "q4_g64_meta", [rows, sz.groupsPerRow], sz.metaBytes);
		return {
			sourceName,
			format,
			rows: uploadRows,
			cols,
			planes: [lo4, meta],
			uploadBytes: [up.lo4Bytes, up.metaBytes],
		};
	};

	const requireExpert = (
		sourceName: string,
		format: PreQuantizedMoeFormat,
		rowsPerExpert: number,
		cols: number,
	): PreQuantizedExpertMatrixSpec => {
		if (format === "q25") {
			const packedWords = (cols / 64) * Q25_WORDS_PER_GROUP;
			const scaleWords = cols / 128;
			const packedBytes = E * rowsPerExpert * packedWords * 4;
			const scalesBytes = E * rowsPerExpert * scaleWords * 4;
			if (packedBytes + scalesBytes !== q25ByteLength(E, rowsPerExpert, cols)) {
				throw new RangeError(`Q25 byte accounting mismatch for "${sourceName}"`);
			}
			const packed = requireTensor(
				`${sourceName}.q25_packed`,
				"q25_g64_packed",
				[E, rowsPerExpert, packedWords],
				packedBytes,
			);
			const scales = requireTensor(
				`${sourceName}.q25_scales`,
				"q25_g64_scales",
				[E, rowsPerExpert, scaleWords],
				scalesBytes,
			);
			return { sourceName, format, experts: E, rowsPerExpert, cols, planes: [packed, scales] };
		}
		const loWords = cols / 16;
		const hiWords = cols / 32;
		const scaleWords = cols / 128;
		const loBytes = E * rowsPerExpert * loWords * 4;
		const hiBytes = E * rowsPerExpert * hiWords * 4;
		const scalesBytes = E * rowsPerExpert * scaleWords * 4;
		if (loBytes + hiBytes + scalesBytes !== q3ByteLength(E, rowsPerExpert, cols)) {
			throw new RangeError(`Q3 byte accounting mismatch for "${sourceName}"`);
		}
		const lo = requireTensor(`${sourceName}.q3_lo`, "q3_g64_lo", [E, rowsPerExpert, loWords], loBytes);
		const hi = requireTensor(`${sourceName}.q3_hi`, "q3_g64_hi", [E, rowsPerExpert, hiWords], hiBytes);
		const scales = requireTensor(
			`${sourceName}.q3_scales`,
			"q3_g64_scales",
			[E, rowsPerExpert, scaleWords],
			scalesBytes,
		);
		return { sourceName, format, experts: E, rowsPerExpert, cols, planes: [lo, hi, scales] };
	};

	// Top-level tensors
	const embedTensor = requireRaw(
		"model.llm.embed.weight",
		"raw_bf16",
		[V, H],
		resolvedEmbedPlacement === "cpu" ? "cpu" : "gpu",
	);
	requireRaw("model.llm.embed_norm.weight", "raw_bf16", [H], "gpu");
	requireRaw("model.llm.norm.weight", "raw_bf16", [H], "cpu");
	requireRaw("model.llm.attn_res.output_query", "raw_f32", [H], "gpu");
	requireRaw("model.llm.middle_cycle_cross_pass_queries", "raw_f32", [2 * numLoop, H], "cpu");
	requireRaw("model.llm.middle_cycle_cross_pass_kv_queries", "raw_f32", [2 * numLoop, H], "cpu");

	// Unembed (accept either full padded vocabSize or exact unpaddedVocabSize, upload unpaddedVocabSize prefix)
	const unembedLo4 = byName.get("model.llm.unembed.weight.q4_lo4");
	const unembedPackedRows =
		unembedLo4 && unembedLo4.shape[0] === cfg.unpaddedVocabSize ? cfg.unpaddedVocabSize : V;
	const unembed = requireDense(
		"model.llm.unembed.weight",
		resolvedLmHeadFormat,
		unembedPackedRows,
		H,
		cfg.unpaddedVocabSize,
	);

	const denseBySourceName = new Map<string, PreQuantizedDenseSpec>();
	denseBySourceName.set(unembed.sourceName, unembed);
	const attnInputsByLayer: Array<Record<FusedAttnBlockName, PreQuantizedDenseSpec>> = [];
	const expertsByLayer: PreQuantizedLayerExpertsSpec[] = [];

	for (let i = 0; i < cfg.numHiddenLayers; i++) {
		const sliding = isSlidingLayer(cfg, i);
		const p = `model.llm.layers.${i}`;

		if (i > 0) {
			requireRaw(`model.llm.attn_res.attn_queries.${i - 1}`, "raw_f32", sliding ? [H] : [3, H], "gpu");
		}
		requireRaw(`model.llm.attn_res.mlp_queries.${i}`, "raw_f32", [H], "gpu");

		const kSpec = requireDense(`${p}.attn.wk_dv.weight`, resolvedDenseFormat, nKV, H);
		const vSpec = requireDense(`${p}.attn.wv_dv.weight`, resolvedDenseFormat, nKV, H);
		const qSpec = requireDense(`${p}.attn.wq_du.weight`, resolvedDenseFormat, nQ, H);
		const gateSpec = requireDense(`${p}.attn.gate_attn.weight`, resolvedDenseFormat, nQ, H);
		const rSpec = requireDense(`${p}.attn.wr_du.weight`, resolvedDenseFormat, nR, H);
		const sinkSpec = requireDense(`${p}.attn.attn_sink_proj.weight`, resolvedDenseFormat, cfg.numAttentionHeads, H);
		const woSpec = requireDense(`${p}.attn.wo_ud.weight`, resolvedDenseFormat, H, nQ);

		for (const d of [kSpec, vSpec, qSpec, gateSpec, rSpec, sinkSpec, woSpec]) {
			denseBySourceName.set(d.sourceName, d);
		}
		attnInputsByLayer.push({ k: kSpec, v: vSpec, q: qSpec, gate: gateSpec, r: rSpec, sink: sinkSpec });

		requireRaw(`${p}.attn.q_l2_clip.scale`, "raw_bf16", [cfg.numAttentionHeads, cfg.headDim], "cpu");
		requireRaw(`${p}.attn.rel_l2_clip.scale`, "raw_bf16", [cfg.numAttentionHeads, cfg.dRel], "cpu");
		requireRaw(
			`${p}.attn.rel_logits_proj.proj`,
			"raw_bf16",
			[cfg.dRel, sliding ? cfg.slidingWindowSize : cfg.relExtent],
			"cpu",
		);
		requireRaw(`${p}.attn_sconv.weight`, "raw_bf16", [H, 1, K], "gpu");
		requireRaw(`${p}.mlp_norm.weight`, "raw_bf16", [H], "cpu");
		requireRaw(`${p}.mlp_sconv.weight`, "raw_bf16", [H, 1, K], "gpu");
		requireRaw(`${p}.mlp.gate.weight`, "raw_bf16", [E, H], "gpu");
		requireRaw(`${p}.mlp.gate.bias`, "raw_f32", [E], "gpu");

		if (sliding) {
			requireRaw(`${p}.attn_norm.weight`, "raw_bf16", [H], "both");
			requireRaw(`${p}.attn.k_sconv.weight`, "raw_bf16", [nKV, 1, K], "gpu");
			requireRaw(`${p}.attn.v_sconv.weight`, "raw_bf16", [nKV, 1, K], "gpu");
		} else {
			requireRaw(`${p}.q_input_norm.weight`, "raw_bf16", [H], "cpu");
			requireRaw(`${p}.k_input_norm.weight`, "raw_bf16", [H], "cpu");
			requireRaw(`${p}.v_input_norm.weight`, "raw_bf16", [H], "cpu");
			requireRaw(`${p}.attn.k_sconv.static_w`, "raw_bf16", [K, nKV], "gpu");
			requireRaw(`${p}.attn.v_sconv.static_w`, "raw_bf16", [K, nKV], "gpu");
			const kDyn = requireDense(`${p}.attn.k_sconv.weight_proj`, resolvedDenseFormat, cfg.numKeyValueHeads * K, H);
			const vDyn = requireDense(`${p}.attn.v_sconv.weight_proj`, resolvedDenseFormat, cfg.numKeyValueHeads * K, H);
			denseBySourceName.set(kDyn.sourceName, kDyn);
			denseBySourceName.set(vDyn.sourceName, vDyn);
		}

		if (isLoopLayer(cfg, i)) {
			for (const role of ["attn", "k", "v", "mlp"] as const) {
				requireRaw(`${p}.controllers.${role}.down_weight`, "raw_bf16", [R, 2 * H], "cpu");
				requireRaw(`${p}.controllers.${role}.forget_weight`, "raw_bf16", [H, R], "cpu");
				requireRaw(`${p}.controllers.${role}.gain_weight`, "raw_bf16", [H, R], "cpu");
			}
		}

		const w13 = requireExpert(`${p}.mlp.experts.w13_weight`, resolvedMoeFormat, 2 * I, H);
		const w2 = requireExpert(`${p}.mlp.experts.w2_weight`, resolvedMoeFormat, H, I);
		expertsByLayer.push({ layerIdx: i, format: resolvedMoeFormat, w13, w2 });
	}

	const rawGpuTensors = [...rawGpuSet.values()].sort((a, b) => a.globalOffset - b.globalOffset);
	const cpuMetaTensors = [...cpuMetaSet.values()].sort((a, b) => a.globalOffset - b.globalOffset);

	let coreUploadBytes = 0;
	for (const t of rawGpuTensors) coreUploadBytes += t.bytes;
	for (const t of cpuMetaTensors) {
		if (!rawGpuSet.has(t.name)) coreUploadBytes += t.bytes;
	}
	for (const d of denseBySourceName.values()) {
		for (const b of d.uploadBytes) coreUploadBytes += b;
	}
	let expertUploadBytes = 0;
	for (const ex of expertsByLayer) {
		for (const p of ex.w13.planes) expertUploadBytes += p.bytes;
		for (const p of ex.w2.planes) expertUploadBytes += p.bytes;
	}
	const totalUploadBytes = coreUploadBytes + expertUploadBytes;

	return {
		profile: manifest.profile,
		runtimeConfig,
		resolvedDenseFormat,
		resolvedLmHeadFormat,
		resolvedMoeFormat,
		resolvedEmbedPlacement,
		resolvedKvFormat,
		streamBytes,
		rawGpuTensors,
		cpuMetaTensors,
		embedTensor,
		denseBySourceName,
		attnInputsByLayer,
		unembed,
		expertsByLayer,
		coreUploadBytes,
		expertUploadBytes,
		totalUploadBytes,
		matchedTensorCount: matched.size,
	};
}

/** Plan 256-byte-aligned WebGPU buffer banks for ONLY the raw (unquantized) GPU tensors in a pack. */
export function planPackRawGpuBanks(
	rawGpuTensors: readonly PreQuantizedPackTensor[],
	maxBufferBytes: number,
	alignBytes: number,
): GpuBankPlan {
	if (!Number.isSafeInteger(alignBytes) || alignBytes < 4 || (BigInt(alignBytes) & (BigInt(alignBytes) - 1n)) !== 0n) {
		throw new RangeError(`alignBytes must be a power of 2 >= 4 (got ${alignBytes})`);
	}
	if (!Number.isSafeInteger(maxBufferBytes) || maxBufferBytes < alignBytes) {
		throw new RangeError(`maxBufferBytes (${maxBufferBytes}) must be >= alignBytes (${alignBytes})`);
	}
	const banks: { bankIndex: number; byteLength: number; slices: GpuBankSlice[] }[] = [];
	const byName = new Map<string, GpuBankSlice>();
	let includedBytes = 0;
	let paddedGpuBytes = 0;
	let curBank: { bankIndex: number; byteLength: number; slices: GpuBankSlice[] } | null = null;

	for (const t of rawGpuTensors) {
		const dtype = RAW_ENCODING_TO_DTYPE[t.encoding];
		if (!dtype) throw new RangeError(`Unsupported raw encoding "${t.encoding}" on "${t.name}"`);
		const alignedLen = Math.max(alignBytes, alignUp(t.bytes, alignBytes));
		if (alignedLen > maxBufferBytes) {
			throw new RangeError(`Pack tensor "${t.name}" (${alignedLen} B) exceeds maxBufferBytes (${maxBufferBytes} B)`);
		}
		if (!curBank || curBank.byteLength + alignedLen > maxBufferBytes) {
			curBank = { bankIndex: banks.length, byteLength: 0, slices: [] };
			banks.push(curBank);
		}
		const slice: GpuBankSlice = {
			name: t.name,
			dtype,
			shape: [...t.shape],
			fileOffset: t.globalOffset,
			byteLength: t.bytes,
			bankIndex: curBank.bankIndex,
			bankOffset: curBank.byteLength,
		};
		curBank.slices.push(slice);
		curBank.byteLength += alignedLen;
		byName.set(t.name, slice);
		includedBytes += t.bytes;
		paddedGpuBytes += alignedLen;
	}

	return {
		maxBufferBytes,
		alignBytes,
		includedCount: rawGpuTensors.length,
		skippedCount: 0,
		includedBytes,
		skippedBytes: 0,
		paddedGpuBytes,
		banks,
		byName,
	};
}

/** Exact byte range of a single expert `expertId` inside a packed row-major `[experts, ...]` plane tensor. */
export function expertPlaneSlice(
	plane: PreQuantizedPackTensor,
	experts: number,
	expertId: number,
): { globalOffset: number; dstOffset: number; bytes: number } {
	if (!Number.isSafeInteger(experts) || experts < 1 || plane.bytes % experts !== 0) {
		throw new RangeError(`Expert plane "${plane.name}" (${plane.bytes} B) is not evenly divisible by ${experts} experts`);
	}
	if (!Number.isSafeInteger(expertId) || expertId < 0 || expertId >= experts) {
		throw new RangeError(`Expert index ${expertId} out of bounds [0, ${experts})`);
	}
	const bytes = plane.bytes / experts;
	const dstOffset = expertId * bytes;
	return { globalOffset: plane.globalOffset + dstOffset, dstOffset, bytes };
}

export interface ContiguousExpertRun {
	start: number;
	count: number;
}

/**
 * Group sorted unique expert IDs into exact contiguous runs (zero skipped experts / zero wasted bytes),
 * splitting across OPFS-cached vs network boundaries and capping the largest plane slice per run at `maxRunBytes`.
 */
export function planContiguousExpertRuns(
	sortedUniqueExpertIds: readonly number[],
	maxPlaneExpertBytes: number,
	isCached?: (expertId: number) => boolean,
	maxRunBytes = MAX_COALESCED_EXPERT_READ_BYTES,
): ContiguousExpertRun[] {
	const runs: ContiguousExpertRun[] = [];
	const perExpert = Math.max(1, maxPlaneExpertBytes);
	const cap = Math.max(1, maxRunBytes);
	let runStart = -1;
	let runCount = 0;
	let runCached = false;
	for (const id of sortedUniqueExpertIds) {
		const cached = isCached ? isCached(id) : false;
		if (
			runCount > 0 &&
			id === runStart + runCount &&
			cached === runCached &&
			(runCount + 1) * perExpert <= cap
		) {
			runCount++;
		} else {
			if (runCount > 0) runs.push({ start: runStart, count: runCount });
			runStart = id;
			runCount = 1;
			runCached = cached;
		}
	}
	if (runCount > 0) runs.push({ start: runStart, count: runCount });
	return runs;
}

/** Merge sorted byte ranges separated by `<= maxGapBytes` into bounded `<= maxWindowBytes` read-ahead windows. */
export function coalesceCoreReadWindows(
	ranges: ReadonlyArray<{ offset: number; length: number }>,
	maxGapBytes = PACK_TENSOR_ALIGN_BYTES,
	maxWindowBytes = 8 * 1024 * 1024,
): Array<{ offset: number; length: number }> {
	const sorted = ranges
		.filter((r) => r.length > 0 && r.length <= maxWindowBytes)
		.slice()
		.sort((a, b) => a.offset - b.offset);
	const out: Array<{ offset: number; length: number }> = [];
	for (const r of sorted) {
		const prev = out.at(-1);
		if (prev) {
			const prevEnd = prev.offset + prev.length;
			const nextEnd = Math.max(prevEnd, r.offset + r.length);
			if (r.offset <= prevEnd + maxGapBytes && nextEnd - prev.offset <= maxWindowBytes) {
				prev.length = nextEnd - prev.offset;
				continue;
			}
		}
		out.push({ offset: r.offset, length: r.length });
	}
	return out;
}

function writeSliceToGpuBuffer(device: GPUDevice, dstBuffer: GPUBuffer, dstOffset: number, chunk: Uint8Array): void {
	const take = chunk.byteLength;
	if (take === 0) return;
	const aligned = alignUp4(take);
	if (aligned === take && chunk.byteOffset % 4 === 0) {
		device.queue.writeBuffer(dstBuffer, dstOffset, chunk.buffer as ArrayBuffer, chunk.byteOffset, take);
	} else {
		const ab = new ArrayBuffer(aligned);
		new Uint8Array(ab).set(chunk);
		device.queue.writeBuffer(dstBuffer, dstOffset, ab);
	}
}

/** Stream `[globalOffset, globalOffset + byteLength)` from `OpenPack` into `dstBuffer` in `<= chunkBytes` chunks. */
export async function streamPackRangeToGpuBuffer(
	device: GPUDevice,
	pack: OpenPack,
	globalOffset: number,
	byteLength: number,
	dstBuffer: GPUBuffer,
	dstOffset: number,
	chunkBytes = PACK_UPLOAD_CHUNK_BYTES,
	onChunk?: (deltaBytes: number) => void,
	reserveUpload?: (alignedBytes: number) => Promise<void>,
	readRange?: (offset: number, length: number) => Promise<Uint8Array>,
	signal?: AbortSignal,
): Promise<void> {
	if (!Number.isSafeInteger(globalOffset) || globalOffset < 0) {
		throw new RangeError(`Invalid globalOffset: ${globalOffset}`);
	}
	if (!Number.isSafeInteger(byteLength) || byteLength < 0) {
		throw new RangeError(`Invalid byteLength: ${byteLength}`);
	}
	if (!Number.isSafeInteger(dstOffset) || dstOffset < 0 || dstOffset % 4 !== 0) {
		throw new RangeError(`Invalid dstOffset (must be non-negative multiple of 4): ${dstOffset}`);
	}
	if (!Number.isFinite(chunkBytes) || chunkBytes <= 0) {
		throw new RangeError(`Invalid chunkBytes: ${chunkBytes}`);
	}
	if (byteLength === 0) return;
	const step = Math.max(256, Math.floor(chunkBytes / 4) * 4);
	const reader = readRange ?? ((o: number, l: number) => pack.readGlobal(o, l));
	let uploaded = 0;
	while (uploaded < byteLength) {
		signal?.throwIfAborted();
		const take = Math.min(step, byteLength - uploaded);
		const aligned = alignUp4(take);
		if (reserveUpload) await reserveUpload(aligned);
		signal?.throwIfAborted();
		const chunk = await reader(globalOffset + uploaded, take);
		signal?.throwIfAborted();
		if (chunk.byteLength !== take) {
			throw new Error(`Short pack read at offset ${globalOffset + uploaded}: got ${chunk.byteLength}, expected ${take}`);
		}
		writeSliceToGpuBuffer(device, dstBuffer, dstOffset + uploaded, chunk);
		uploaded += take;
		onChunk?.(take);
		if (!reserveUpload && uploaded < byteLength) {
			await device.queue.onSubmittedWorkDone();
		}
	}
}

/** Runs a few pack uploads at once, so reading one tensor overlaps uploading another. Halves load time on an M5 Max. */
export class PackUploadQueue {
	private readonly running = new Set<Promise<void>>();
	private failure: { error: unknown } | null = null;

	/** Start `task` once there is room for it. Throws if an earlier task failed. */
	async run(task: () => Promise<void>): Promise<void> {
		while (this.running.size >= PACK_UPLOAD_CONCURRENCY && !this.failure) await Promise.race(this.running);
		if (this.failure) throw this.failure.error;
		const p: Promise<void> = task()
			.catch((error: unknown) => {
				this.failure ??= { error };
			})
			.finally(() => this.running.delete(p));
		this.running.add(p);
	}

	stream(...args: Parameters<typeof streamPackRangeToGpuBuffer>): Promise<void> {
		return this.run(() => streamPackRangeToGpuBuffer(...args));
	}

	/** Wait for running tasks to end, failed or not. Call it before destroying buffers they may still write to. */
	async settle(): Promise<void> {
		await Promise.all(this.running);
	}

	/** Wait for every task, then throw the first failure. */
	async finish(): Promise<void> {
		await this.settle();
		if (this.failure) throw this.failure.error;
	}
}

/**
 * Serialized double-buffered WebGPU upload pacer.
 * Overlaps OPFS/network reads of chunk N+1 with GPU DMA of chunk N while strictly bounding
 * un-completed `device.queue.writeBuffer` bytes to `<= 2 * batchLimit` (32 MiB) and preventing
 * concurrent duplicate `onSubmittedWorkDone()` fence races.
 */
class GpuUploadPacer {
	private chain: Promise<void> = Promise.resolve();
	private batchBytesQueued = 0;
	private prevFence: Promise<void> | null = null;

	constructor(
		private readonly device: GPUDevice,
		private readonly batchLimit = PACK_UPLOAD_CHUNK_BYTES,
	) {}

	private static awaitFence(fence: Promise<void>, signal?: AbortSignal): Promise<void> {
		if (!signal) return fence;
		signal.throwIfAborted();
		return new Promise<void>((resolve, reject) => {
			let settled = false;
			const onAbort = () => {
				if (settled) return;
				settled = true;
				reject(signal.reason);
			};
			if (signal.aborted) {
				onAbort();
				return;
			}
			signal.addEventListener("abort", onAbort, { once: true });
			fence.then(
				() => {
					if (settled) return;
					settled = true;
					signal.removeEventListener("abort", onAbort);
					resolve();
				},
				(err) => {
					if (settled) return;
					settled = true;
					signal.removeEventListener("abort", onAbort);
					reject(err);
				},
			);
		});
	}

	private async flushBatch(signal?: AbortSignal): Promise<void> {
		if (this.batchBytesQueued === 0) return;
		if (this.prevFence) {
			const prev = this.prevFence;
			await GpuUploadPacer.awaitFence(prev, signal);
			if (this.prevFence === prev) this.prevFence = null;
		}
		signal?.throwIfAborted();
		const next = this.device.queue.onSubmittedWorkDone();
		next.catch(() => {});
		this.prevFence = next;
		this.batchBytesQueued = 0;
	}

	/** Serialize one write group (must be <= `batchLimit` aligned bytes) with double-buffered GPU fencing. */
	submit(alignedBytes: number, writeFn: () => void, signal?: AbortSignal): Promise<void> {
		const job = this.chain.then(async () => {
			signal?.throwIfAborted();
			if (this.batchBytesQueued > 0 && this.batchBytesQueued + alignedBytes > this.batchLimit) {
				await this.flushBatch(signal);
				signal?.throwIfAborted();
			} else if (alignedBytes > this.batchLimit && this.prevFence) {
				const prev = this.prevFence;
				await GpuUploadPacer.awaitFence(prev, signal);
				if (this.prevFence === prev) this.prevFence = null;
				signal?.throwIfAborted();
			}
			writeFn();
			this.batchBytesQueued += alignedBytes;
			if (this.batchBytesQueued >= this.batchLimit) {
				await this.flushBatch(signal);
			}
		});
		this.chain = job.catch(() => {});
		return job;
	}

	/** Wait for all queued submissions to settle (safe during abort/error cleanup before destroying buffers). */
	async settle(): Promise<void> {
		await this.chain;
	}

	/** Wait for every queued submission AND GPU completion. */
	async finish(signal?: AbortSignal): Promise<void> {
		await this.chain;
		signal?.throwIfAborted();
		if (this.batchBytesQueued > 0) {
			const next = this.device.queue.onSubmittedWorkDone();
			next.catch(() => {});
			this.prevFence = next;
			this.batchBytesQueued = 0;
			await GpuUploadPacer.awaitFence(next, signal);
			if (this.prevFence === next) this.prevFence = null;
		} else if (this.prevFence) {
			const prev = this.prevFence;
			await GpuUploadPacer.awaitFence(prev, signal);
			if (this.prevFence === prev) this.prevFence = null;
		}
	}
}

/**
 * Load a downloaded (or progressive Range-backed) `OpenPack` (2c.2 + 2c.3 + 2c.6) directly into WebGPU storage buffers
 * for `InklingRealEngine.fromPack`, streaming tensors with bounded <=16 MiB staging and zero GPU re-quantization.
 */
export async function loadPreQuantizedPackToGpu(
	device: GPUDevice,
	pack: OpenPack,
	opts: PackLoadOptions = {},
): Promise<LoadedPreQuantizedPack> {
	opts.signal?.throwIfAborted();
	const configBytes = await pack.readObject("config");
	opts.signal?.throwIfAborted();
	const configJson = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(configBytes));
	const cfg = parseInklingRealConfig(configJson);
	const plan = parsePreQuantizedPackPlan(pack.manifest, cfg, opts);
	const progressive = opts.progressive === true;
	const shardBytes = pack.manifest.shardBytes;

	// Fail-closed bounded expert slot plan BEFORE allocating any GPU buffers.
	let boundedSlotPlan: BoundedExpertSlotPlan | null = null;
	if (opts.maxExpertGpuBytes !== undefined || opts.boundedExpertSlotsByLayer !== undefined) {
		const E = cfg.nRoutedExperts;
		const bytesPerExpertByLayer = plan.expertsByLayer.map((layerSpec) => {
			let sum = 0;
			for (const plane of [...layerSpec.w13.planes, ...layerSpec.w2.planes]) {
				if (plane.bytes % E !== 0) {
					throw new RangeError(
						`Layer ${layerSpec.layerIdx} plane "${plane.name}" (${plane.bytes} B) is not divisible by expertsPerLayer (${E})`,
					);
				}
				const expertBytes = plane.bytes / E;
				if (expertBytes % 4 !== 0) {
					throw new RangeError(
						`Layer ${layerSpec.layerIdx} plane "${plane.name}" per-expert size (${expertBytes} B) must be 4-byte aligned`,
					);
				}
				sum += expertBytes;
			}
			return sum;
		});
		boundedSlotPlan = planBoundedExpertSlots({
			numLayers: cfg.numHiddenLayers,
			expertsPerLayer: E,
			topK: cfg.numExpertsPerTok,
			bytesPerExpertByLayer,
			maxExpertGpuBytes: opts.maxExpertGpuBytes,
			slotsByLayer: opts.boundedExpertSlotsByLayer,
			policy: opts.boundedExpertPolicy,
			layerWeights: opts.boundedExpertLayerWeights,
			loopStart: cfg.loopStart,
			loopEnd: cfg.loopEnd,
			minBoundedSlots: opts.boundedExpertMinSlots,
		});
	}

	const alignBytes = Math.max(PACK_TENSOR_ALIGN_BYTES, device.limits.minStorageBufferOffsetAlignment);
	const maxBufferBytes = Math.min(
		opts.maxBankBytes ?? device.limits.maxBufferSize,
		device.limits.maxBufferSize,
		device.limits.maxStorageBufferBindingSize,
	);
	const bankPlan = planPackRawGpuBanks(plan.rawGpuTensors, maxBufferBytes, alignBytes);

	const fusedLayout = computeFusedAttnLayout(cfg, device.limits.minStorageBufferOffsetAlignment);
	const fuseAttnProjections =
		opts.fusedAttnProjections !== false &&
		Number.isInteger(fusedLayout.alignRows) &&
		fusedLayout.alignRows % 16 === 0;

	const rangeFullyCached = (globalOffset: number, byteLength: number): boolean => {
		if (!pack.isShardCached) return !progressive;
		if (byteLength === 0) return true;
		const first = Math.floor(globalOffset / shardBytes);
		const last = Math.floor((globalOffset + byteLength - 1) / shardBytes);
		for (let s = first; s <= last; s++) {
			if (!pack.isShardCached(s)) return false;
		}
		return true;
	};

	const rawRead = (offset: number, length: number, signal?: AbortSignal): Promise<Uint8Array> =>
		pack.readTensorSlice ? pack.readTensorSlice(offset, length, { signal }) : pack.readGlobal(offset, length);

	// Track 6m/6o: choose between streaming GPU Q4 embed (zero 883 MiB host buffer) and lazy-slab OPFS LRU CPU embed.
	// Validated fail-closed BEFORE allocating any GPU buffers.
	const embedIsLocal = rangeFullyCached(plan.embedTensor.globalOffset, plan.embedTensor.bytes);
	const useStreamedGpuQ4Embed = plan.resolvedEmbedPlacement === "cpu" && opts.gpuQ4Embed === true;
	if (useStreamedGpuQ4Embed) {
		const expectedEmbedBytes = cfg.vocabSize * cfg.hiddenSize * 2;
		if (plan.embedTensor.bytes !== expectedEmbedBytes) {
			throw new RangeError("embed.weight size does not match vocab x hidden BF16");
		}
		const q4Sizes = denseQuantBufferSizes("q4", cfg.vocabSize, cfg.hiddenSize);
		if (q4Sizes.lo4Bytes > maxBufferBytes || q4Sizes.metaBytes > maxBufferBytes) {
			throw new RangeError(
				`GPU Q4 embedding (${Math.max(q4Sizes.lo4Bytes, q4Sizes.metaBytes)} B) exceeds maxBufferBytes (${maxBufferBytes} B)`,
			);
		}
	}
	const usePagedCpuEmbed =
		plan.resolvedEmbedPlacement === "cpu" &&
		!useStreamedGpuQ4Embed &&
		(opts.pagedCpuEmbed === true || (opts.pagedCpuEmbed !== false && (!progressive || embedIsLocal)));
	const effectiveCoreUploadBytes = usePagedCpuEmbed
		? Math.max(0, plan.coreUploadBytes - plan.embedTensor.bytes)
		: plan.coreUploadBytes;

	const loadAbort = new AbortController();
	const loadSignal = opts.signal ? AbortSignal.any([opts.signal, loadAbort.signal]) : loadAbort.signal;

	const bankBuffers: GPUBuffer[] = [];
	const preQuantOwned: GPUBuffer[] = [];
	const cpuMeta = new Map<string, Uint8Array>();
	const bootTotalBytes = progressive
		? effectiveCoreUploadBytes
		: boundedSlotPlan?.isBounded
			? effectiveCoreUploadBytes + boundedSlotPlan.allocatedExpertGpuBytes
			: effectiveCoreUploadBytes + plan.expertUploadBytes;
	let boundedBgFillHandle: BackgroundFillHandle | null = null;
	let boundedBgPausedCount = 0;
	let boundedCtrl: BoundedExpertController | null = null;
	let progressiveCtrl: ProgressiveExpertController | null = null;
	let coreHydrateQuotaExceeded = false;
	const onForegroundReadStart = () => {
		if (boundedSlotPlan?.isBounded) {
			if (boundedBgPausedCount === 0) boundedBgFillHandle?.pause();
			boundedBgPausedCount++;
		} else {
			progressiveCtrl?.pauseBackground();
		}
	};
	const onForegroundReadEnd = () => {
		if (boundedSlotPlan?.isBounded) {
			boundedBgPausedCount = Math.max(0, boundedBgPausedCount - 1);
			if (boundedBgPausedCount === 0) boundedBgFillHandle?.resume();
		} else {
			progressiveCtrl?.resumeBackground();
		}
	};
	let pagedCpuEmbed: PagedCpuEmbedTable | null = null;
	if (usePagedCpuEmbed) {
		const embedOffset = plan.embedTensor.globalOffset;
		const rowBytes = cfg.hiddenSize * 2;
		pagedCpuEmbed = new PagedCpuEmbedTable(
			{
				vocabSize: cfg.vocabSize,
				hiddenSize: cfg.hiddenSize,
				dtype: "bf16",
				maxCacheRows: opts.cpuEmbedMaxCacheRows,
				maxBatchTokens: 32,
				isRowCached: (tokenId) => rangeFullyCached(embedOffset + tokenId * rowBytes, rowBytes),
				onForegroundReadStart,
				onForegroundReadEnd,
			},
			(byteOffset, byteLength, signal) => rawRead(embedOffset + byteOffset, byteLength, signal),
		);
	}
	let loadedBytes = 0;
	let hydratedCoreBytes = 0;
	let uploadedCoreBytes = 0;
	const uploads = new PackUploadQueue();
	const pacer = new GpuUploadPacer(device, PACK_UPLOAD_CHUNK_BYTES);

	const streamRangePaced = async (
		globalOffset: number,
		byteLength: number,
		dstBuffer: GPUBuffer,
		dstOffset: number,
		chunkBytes = PACK_UPLOAD_CHUNK_BYTES,
		onChunk?: (deltaBytes: number) => void,
		signal: AbortSignal = loadSignal,
	): Promise<void> => {
		if (byteLength === 0) return;
		const step = Math.max(256, Math.floor(chunkBytes / 4) * 4);
		let uploaded = 0;
		while (uploaded < byteLength) {
			signal.throwIfAborted();
			const take = Math.min(step, byteLength - uploaded);
			const chunk = await rawRead(globalOffset + uploaded, take, signal);
			signal.throwIfAborted();
			if (chunk.byteLength !== take) {
				throw new Error(`Short pack read at offset ${globalOffset + uploaded}: got ${chunk.byteLength}, expected ${take}`);
			}
			const targetOffset = dstOffset + uploaded;
			await pacer.submit(
				alignUp4(take),
				() => writeSliceToGpuBuffer(device, dstBuffer, targetOffset, chunk),
				signal,
			);
			uploaded += take;
			onChunk?.(take);
		}
	};

	const emitBootProgress = (phase: string) => {
		opts.onProgress?.({
			phase,
			loadedBytes: Math.min(loadedBytes, bootTotalBytes),
			totalBytes: bootTotalBytes,
			percent: bootTotalBytes > 0 ? Math.min(100, (loadedBytes * 100) / bootTotalBytes) : 100,
		});
	};

	const bump = (phase: string, delta: number) => {
		uploadedCoreBytes += delta;
		loadedBytes = Math.max(hydratedCoreBytes, uploadedCoreBytes);
		emitBootProgress(phase);
	};

	const bumpHydratedCore = (phase: string, delta: number) => {
		hydratedCoreBytes += delta;
		loadedBytes = Math.max(hydratedCoreBytes, uploadedCoreBytes);
		emitBootProgress(phase);
	};

	const mkStorage = (byteLength: number): GPUBuffer => {
		const size = Math.max(4, alignUp4(byteLength));
		if (size > maxBufferBytes) {
			throw new RangeError(`Packed GPU tensor (${size} B) exceeds maxBufferBytes (${maxBufferBytes} B)`);
		}
		const buf = device.createBuffer({
			size,
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
		});
		preQuantOwned.push(buf);
		return buf;
	};

	try {
		const cpuMetaNames = new Set(plan.cpuMetaTensors.map((t) => t.name));
		const denseByName = new Map<string, GPUBuffer[]>();
		let fusedAttnByLayer: GPUBuffer[][] | null = null;
		const fusedInputNames = new Set<string>();

		if (progressive) {
			// Hydrate pure-core shards (zero expert bytes) directly into OPFS in parallel BEFORE allocating
			// GPU/CPU core buffers so they are verified once, persisted across reloads, never re-downloaded
			// by startBackgroundFill, and uploaded to GPU/CPU from local OPFS at full disk speed.
			if (pack.hydrateShards && pack.isShardCached) {
				const expertShards = new Set<number>();
				const addRangeShards = (target: Set<number>, offset: number, bytes: number) => {
					if (bytes <= 0) return;
					const first = Math.floor(offset / shardBytes);
					const last = Math.floor((offset + bytes - 1) / shardBytes);
					for (let s = first; s <= last; s++) target.add(s);
				};
				for (const layerSpec of plan.expertsByLayer) {
					for (const plane of layerSpec.w13.planes) addRangeShards(expertShards, plane.globalOffset, plane.bytes);
					for (const plane of layerSpec.w2.planes) addRangeShards(expertShards, plane.globalOffset, plane.bytes);
				}
				const coreShards = new Set<number>();
				for (const t of plan.rawGpuTensors) addRangeShards(coreShards, t.globalOffset, t.bytes);
				for (const t of plan.cpuMetaTensors) {
					if (usePagedCpuEmbed && t.name === "model.llm.embed.weight") continue;
					addRangeShards(coreShards, t.globalOffset, t.bytes);
				}
				for (const spec of plan.denseBySourceName.values()) {
					for (let p = 0; p < spec.planes.length; p++) {
						addRangeShards(coreShards, spec.planes[p]!.globalOffset, spec.uploadBytes[p]!);
					}
				}
				const pureCoreShards = [...coreShards]
					.filter((s) => !expertShards.has(s) && !pack.isShardCached!(s))
					.sort((a, b) => a - b);
				if (pureCoreShards.length > 0) {
					const pureSet = new Set(pureCoreShards);
					try {
						await pack.hydrateShards(pureCoreShards, {
							concurrency: 6,
							signal: loadSignal,
							onShardCached: (shardIdx) => {
								if (!pureSet.has(shardIdx)) return;
								const sh = pack.manifest.shards[shardIdx];
								if (sh) bumpHydratedCore("Downloading core model shards", sh.bytes);
							},
						});
					} catch (error) {
						loadSignal.throwIfAborted();
						// Shard caching is optional for progressive boot. Use Range reads for
						// any shards that could not be cached because OPFS ran out of space.
						if ((error as { name?: unknown } | null)?.name !== "QuotaExceededError") throw error;
						coreHydrateQuotaExceeded = true;
					}
					loadSignal.throwIfAborted();
				}
			}
		}

		// Unified monotonic coalesced core upload for BOTH warm-resume (!progressive / bounded) and
		// progressive boot: allocate core GPU buffers upfront, sort every core tensor copy by globalOffset,
		// coalesce consecutive tasks across <= 256 B alignment gaps without mixing cached & uncached shards
		// (<= 16 MiB for local OPFS windows at 4-way concurrency; <= 8 MiB for network Range windows at
		// 6-way concurrency), and double-buffer GPU writes through `pacer`.
		const CORE_CACHED_WINDOW_MAX_BYTES = PACK_UPLOAD_CHUNK_BYTES;
		const CORE_NETWORK_WINDOW_MAX_BYTES = 8 * 1024 * 1024;
		const CORE_CACHED_CONCURRENCY = PACK_UPLOAD_CONCURRENCY;
		const CORE_NETWORK_CONCURRENCY = 6;
		interface CoreCopyTask {
			offset: number;
			length: number;
			phase: string;
			dstBuf?: GPUBuffer;
			dstOffset?: number;
			cpuName?: string;
		}
		const coreTasks: CoreCopyTask[] = [];
		const coveredCpu = new Set<string>();

		// 1. Raw GPU banks
		for (const bank of bankPlan.banks) {
			loadSignal.throwIfAborted();
			const buf = device.createBuffer({
				size: Math.max(4, bank.byteLength),
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
			});
			bankBuffers.push(buf);
			for (const s of bank.slices) {
				const isCpu = cpuMetaNames.has(s.name);
				if (isCpu) coveredCpu.add(s.name);
				coreTasks.push({
					offset: s.fileOffset,
					length: s.byteLength,
					phase: "Loading base weights",
					dstBuf: buf,
					dstOffset: s.bankOffset,
					...(isCpu ? { cpuName: s.name } : {}),
				});
			}
		}

		// 2. CPU-only metadata & CPU BF16 embedding table (skipped when Track 6m paged or Track 6o streamed Q4 is active)
		for (const t of plan.cpuMetaTensors) {
			if (coveredCpu.has(t.name)) continue;
			if ((usePagedCpuEmbed || useStreamedGpuQ4Embed) && t.name === "model.llm.embed.weight") continue;
			coreTasks.push({
				offset: t.globalOffset,
				length: t.bytes,
				phase: t.bytes > PACK_UPLOAD_CHUNK_BYTES ? "Loading CPU embedding" : "Loading layer metadata",
				cpuName: t.name,
			});
		}

		// 3. Pre-quantized dense projections (fused 6-way attention + wo_ud + dynamic sconv + LM head)
		if (fuseAttnProjections) {
			fusedAttnByLayer = [];
			const fusedPlaneSizes =
				plan.resolvedDenseFormat === "q3a"
					? (() => {
							const z = q3DenseBufferSizes("q3a", fusedLayout.fusedRows, cfg.hiddenSize);
							return [z.lo2Bytes, z.hi1Bytes, z.metaBytes];
						})()
					: (() => {
							const z = denseQuantBufferSizes("q4", fusedLayout.fusedRows, cfg.hiddenSize);
							return [z.lo4Bytes, z.metaBytes];
						})();
			const rowStrides = densePlaneRowBytes(plan.resolvedDenseFormat, cfg.hiddenSize);

			for (let l = 0; l < cfg.numHiddenLayers; l++) {
				loadSignal.throwIfAborted();
				const layerInputs = plan.attnInputsByLayer[l]!;
				const buffers = fusedPlaneSizes.map((bytes) => mkStorage(bytes));
				for (const [blockName] of fusedLayout.blocks) {
					const spec = layerInputs[blockName];
					fusedInputNames.add(spec.sourceName);
					const startRow = fusedLayout.starts.get(blockName)!;
					for (let p = 0; p < spec.planes.length; p++) {
						const plane = spec.planes[p]!;
						coreTasks.push({
							offset: plane.globalOffset,
							length: spec.uploadBytes[p]!,
							phase: "Loading quantized attention",
							dstBuf: buffers[p]!,
							dstOffset: startRow * rowStrides[p]!,
						});
					}
				}
				fusedAttnByLayer.push(buffers);
			}
		}

		for (const spec of plan.denseBySourceName.values()) {
			loadSignal.throwIfAborted();
			if (fusedInputNames.has(spec.sourceName)) continue;
			const buffers: GPUBuffer[] = [];
			for (let p = 0; p < spec.planes.length; p++) {
				const plane = spec.planes[p]!;
				const bytes = spec.uploadBytes[p]!;
				const buf = mkStorage(bytes);
				coreTasks.push({
					offset: plane.globalOffset,
					length: bytes,
					phase: "Loading quantized dense weights",
					dstBuf: buf,
					dstOffset: 0,
				});
				buffers.push(buf);
			}
			denseByName.set(spec.sourceName, buffers);
		}

		coreTasks.sort((a, b) => a.offset - b.offset);

		interface CoreReadWindow {
			start: number;
			end: number;
			apply: (buf: Uint8Array, signal: AbortSignal) => Promise<void>;
		}
		const cachedWindows: CoreReadWindow[] = [];
		const networkWindows: CoreReadWindow[] = [];
		const isRangeLocal = (start: number, length: number): boolean =>
			!progressive || rangeFullyCached(start, length);
		const pushWindow = (win: CoreReadWindow) => {
			if (isRangeLocal(win.start, win.end - win.start)) cachedWindows.push(win);
			else networkWindows.push(win);
		};

		let idx = 0;
		while (idx < coreTasks.length) {
			const first = coreTasks[idx]!;
			if (first.length === 0) {
				if (first.cpuName) cpuMeta.set(first.cpuName, new Uint8Array(0));
				idx++;
				continue;
			}
			const firstLocal = isRangeLocal(first.offset, first.length);
			const winMax = firstLocal ? CORE_CACHED_WINDOW_MAX_BYTES : CORE_NETWORK_WINDOW_MAX_BYTES;
			if (first.length > winMax) {
				if (first.dstBuf && !first.cpuName) {
					for (let off = 0; off < first.length; ) {
						const remaining = first.length - off;
						const stepMax = isRangeLocal(first.offset + off, Math.min(CORE_CACHED_WINDOW_MAX_BYTES, remaining))
							? CORE_CACHED_WINDOW_MAX_BYTES
							: CORE_NETWORK_WINDOW_MAX_BYTES;
						const take = Math.min(stepMax, remaining);
						const dstBuf = first.dstBuf;
						const dstOff = first.dstOffset! + off;
						const phase = first.phase;
						pushWindow({
							start: first.offset + off,
							end: first.offset + off + take,
							apply: async (chunk, sig) => {
								await pacer.submit(
									alignUp4(take),
									() => writeSliceToGpuBuffer(device, dstBuf, dstOff, chunk),
									sig,
								);
								bump(phase, take);
							},
						});
						off += take;
					}
				} else {
					const owned = new Uint8Array(first.length);
					if (first.cpuName) cpuMeta.set(first.cpuName, owned);
					for (let off = 0; off < first.length; ) {
						const remaining = first.length - off;
						const stepMax = isRangeLocal(first.offset + off, Math.min(CORE_CACHED_WINDOW_MAX_BYTES, remaining))
							? CORE_CACHED_WINDOW_MAX_BYTES
							: CORE_NETWORK_WINDOW_MAX_BYTES;
						const take = Math.min(stepMax, remaining);
						const relOff = off;
						const dstBuf = first.dstBuf;
						const dstOff = first.dstBuf ? first.dstOffset! + off : 0;
						const phase = first.phase;
						pushWindow({
							start: first.offset + off,
							end: first.offset + off + take,
							apply: async (chunk, sig) => {
								owned.set(chunk, relOff);
								if (dstBuf) {
									await pacer.submit(
										alignUp4(take),
										() => writeSliceToGpuBuffer(device, dstBuf, dstOff, chunk),
										sig,
									);
								}
								bump(phase, take);
							},
						});
						off += take;
					}
				}
				idx++;
				continue;
			}

			// Coalesce consecutive small core tasks separated by <= 256 B alignment gaps without crossing
			// local-OPFS vs network-Range boundaries.
			const winStart = first.offset;
			let winEnd = winStart + first.length;
			let endIdx = idx + 1;
			while (endIdx < coreTasks.length) {
				const next = coreTasks[endIdx]!;
				if (next.length > winMax) break;
				if (isRangeLocal(next.offset, next.length) !== firstLocal) break;
				const candEnd = Math.max(winEnd, next.offset + next.length);
				if (next.offset > winEnd + PACK_TENSOR_ALIGN_BYTES || candEnd - winStart > winMax) {
					break;
				}
				if (firstLocal && !isRangeLocal(winStart, candEnd - winStart)) break;
				winEnd = candEnd;
				endIdx++;
			}
			const batch = coreTasks.slice(idx, endIdx);
			pushWindow({
				start: winStart,
				end: winEnd,
				apply: async (winData, sig) => {
					const gpuWrites: Array<{ task: CoreCopyTask; slice: Uint8Array; aligned: number }> = [];
					for (const t of batch) {
						sig.throwIfAborted();
						const rel = t.offset - winStart;
						const slice = winData.subarray(rel, rel + t.length);
						if (t.cpuName) cpuMeta.set(t.cpuName, slice.slice());
						if (t.dstBuf) {
							gpuWrites.push({ task: t, slice, aligned: alignUp4(t.length) });
						} else {
							bump(t.phase, t.length);
						}
					}
					let wIdx = 0;
					while (wIdx < gpuWrites.length) {
						let groupBytes = 0;
						const groupStart = wIdx;
						while (wIdx < gpuWrites.length) {
							const item = gpuWrites[wIdx]!;
							if (groupBytes > 0 && groupBytes + item.aligned > PACK_UPLOAD_CHUNK_BYTES) break;
							groupBytes += item.aligned;
							wIdx++;
						}
						const group = gpuWrites.slice(groupStart, wIdx);
						await pacer.submit(
							groupBytes,
							() => {
								for (const item of group) {
									writeSliceToGpuBuffer(device, item.task.dstBuf!, item.task.dstOffset!, item.slice);
								}
							},
							sig,
						);
						for (const item of group) bump(item.task.phase, item.task.length);
					}
				},
			});
			idx = endIdx;
		}

		const runWindowPool = async (windows: CoreReadWindow[], maxConcurrency: number): Promise<void> => {
			if (windows.length === 0) return;
			const failAbort = new AbortController();
			const workerSignal = AbortSignal.any([loadSignal, failAbort.signal]);
			let cursor = 0;
			const worker = async () => {
				while (!workerSignal.aborted) {
					const pos = cursor++;
					if (pos >= windows.length) return;
					const win = windows[pos]!;
					const expected = win.end - win.start;
					const data = await rawRead(win.start, expected, workerSignal);
					workerSignal.throwIfAborted();
					if (data.byteLength !== expected) {
						throw new Error(`Short core pack read at offset ${win.start}: got ${data.byteLength}, expected ${expected}`);
					}
					await win.apply(data, workerSignal);
				}
			};
			const workers = Array.from({ length: Math.min(maxConcurrency, windows.length) }, worker);
			try {
				await Promise.all(workers);
				workerSignal.throwIfAborted();
			} catch (err) {
				failAbort.abort(err);
				await Promise.allSettled(workers);
				throw err;
			}
		};

		// Read local OPFS-cached windows with bounded 4-way concurrency, then any uncached network windows at 6-way.
		await runWindowPool(cachedWindows, CORE_CACHED_CONCURRENCY);
		await runWindowPool(networkWindows, CORE_NETWORK_CONCURRENCY);

		// Track 6o: stream BF16 `embed.weight` directly into GPU Q4 BEFORE allocating expert buffers so the 883 MiB
		// host copy is never allocated and the 18 MiB GPU staging buffer is destroyed before expert VRAM is reserved.
		let q4EmbedTable: Q4EmbedTable | null = null;
		if (useStreamedGpuQ4Embed) {
			loadSignal.throwIfAborted();
			await pacer.finish(loadSignal);
			loadSignal.throwIfAborted();
			const embedOffset = plan.embedTensor.globalOffset;
			const rowBytes = cfg.hiddenSize * 2;
			const embedNowLocal = !progressive || rangeFullyCached(embedOffset, plan.embedTensor.bytes);
			const chunkRows = Math.min(
				cfg.vocabSize,
				embedNowLocal ? STREAM_Q4_EMBED_LOCAL_CHUNK_ROWS : STREAM_Q4_EMBED_NETWORK_CHUNK_ROWS,
			);
			const manifestEmbed = pack.manifest.tensors?.find((t) =>
				(t as { name?: unknown }).name === "model.llm.embed.weight"
			) as { chunkBytes?: unknown } | undefined;
			const manifestChunkBytes = manifestEmbed?.chunkBytes;
			const hashChunkBytes = Number.isSafeInteger(manifestChunkBytes) && (manifestChunkBytes as number) > 0
				? manifestChunkBytes as number
				: PACK_UPLOAD_CHUNK_BYTES;
			const readEmbedRows = embedNowLocal
				? (start: number, count: number) => rawRead(embedOffset + start * rowBytes, count * rowBytes, loadSignal)
				: createChunkAlignedEmbedRowReader(rawRead, embedOffset, plan.embedTensor.bytes, rowBytes, hashChunkBytes, loadSignal);
			q4EmbedTable = await buildQ4EmbedTable(
				device,
				readEmbedRows,
				cfg.vocabSize,
				cfg.hiddenSize,
				{
					chunkRows,
					signal: loadSignal,
					onChunk: (bytes) => bump("Quantizing GPU Q4 embedding", bytes),
				},
			);
			preQuantOwned.push(q4EmbedTable.lo4, q4EmbedTable.meta);
		}

		// 4. Pre-quantized MoE experts (Q25_G64 or Q3_G64)
		const expertsByLayer: PreQuantizedLayerExpertBuffers[] = [];

		if (boundedSlotPlan?.isBounded) {
			// Bounded-VRAM mode (Track 6a): allocate only C_l <= E expert slots per layer inside the
			// exact Q25/Q3 plane buffers (zero shader changes, zero pack repack). Full-capacity layers
			// (C_l === E) keep identity slots and incur zero router readbacks once populated.
			const numLayers = cfg.numHiddenLayers;
			const E = cfg.nRoutedExperts;
			const layerPlanePairs: Array<Array<{ plane: PreQuantizedPackTensor; expertBytes: number; dst: GPUBuffer }>> = [];

			for (const layerSpec of plan.expertsByLayer) {
				const capacity = boundedSlotPlan.slotsByLayer[layerSpec.layerIdx]!;
				const pairs: Array<{ plane: PreQuantizedPackTensor; expertBytes: number; dst: GPUBuffer }> = [];
				const allocBoundedMatrix = (m: PreQuantizedExpertMatrixSpec): GPUBuffer[] =>
					m.planes.map((plane) => {
						const expertBytes = plane.bytes / E;
						const dst = mkStorage(expertBytes * capacity);
						pairs.push({ plane, expertBytes, dst });
						return dst;
					});
				if (layerSpec.format === "q25") {
					const [p13, s13] = allocBoundedMatrix(layerSpec.w13);
					const [p2, s2] = allocBoundedMatrix(layerSpec.w2);
					expertsByLayer.push({
						format: "q25",
						q25W13: { packed: p13!, scales: s13! },
						q25W2: { packed: p2!, scales: s2! },
					});
				} else {
					const [lo13, hi13, s13] = allocBoundedMatrix(layerSpec.w13);
					const [lo2, hi2, s2] = allocBoundedMatrix(layerSpec.w2);
					expertsByLayer.push({
						format: "q3",
						q3W13: { lo: lo13!, hi: hi13!, scales: s13! },
						q3W2: { lo: lo2!, hi: hi2!, scales: s2! },
					});
				}
				layerPlanePairs.push(pairs);
			}

			const expertFullyCachedInOpfs = (l: number, e: number): boolean => {
				for (const { plane } of layerPlanePairs[l]!) {
					const sl = expertPlaneSlice(plane, E, e);
					if (!rangeFullyCached(sl.globalOffset, sl.bytes)) return false;
				}
				return true;
			};

			const hasExplicitPrewarm = opts.prewarmExperts !== undefined;
			const useDefaultPrior =
				!hasExplicitPrewarm && opts.boundedDefaultPrewarm !== false && isInkling2MiniPublishedGeometry(cfg);
			const prewarmByLayer = new Map<number, number[]>();
			if (opts.prewarmExperts && opts.prewarmExperts.length > 0) {
				for (const { layer, expert } of opts.prewarmExperts) {
					if (!Number.isInteger(layer) || layer < 0 || layer >= numLayers) {
						throw new RangeError(`prewarmExperts layer ${layer} out of bounds [0, ${numLayers})`);
					}
					if (!Number.isInteger(expert) || expert < 0 || expert >= E) {
						throw new RangeError(`prewarmExperts expert ${expert} out of bounds [0, ${E})`);
					}
					let list = prewarmByLayer.get(layer);
					if (!list) {
						list = [];
						prewarmByLayer.set(layer, list);
					}
					if (!list.includes(expert)) list.push(expert);
				}
			}

			let layerCachesRef: readonly LayerExpertSlotCache[] = [];
			const maxPlaneBytesByLayer = layerPlanePairs.map((pairs) => {
				let mx = 1;
				for (const { expertBytes } of pairs) {
					if (expertBytes > mx) mx = expertBytes;
				}
				return mx;
			});
			const readBoundedSlices = async (
				layerIdx: number,
				startExpert: number,
				count: number,
				signal?: AbortSignal,
			): Promise<Uint8Array[]> => {
				const pairs = layerPlanePairs[layerIdx]!;
				const slices = pairs.map(({ plane, expertBytes }) => {
					const first = expertPlaneSlice(plane, E, startExpert);
					return {
						globalOffset: first.globalOffset,
						bytes: expertBytes * count,
					};
				});
				const runAbort = new AbortController();
				const readSignal = signal ? AbortSignal.any([signal, runAbort.signal]) : runAbort.signal;
				const reads = slices.map((sl) => rawRead(sl.globalOffset, sl.bytes, readSignal));
				let chunks: Uint8Array[];
				try {
					chunks = await Promise.all(reads);
				} catch (err) {
					runAbort.abort(err);
					await Promise.allSettled(reads);
					throw err;
				}
				for (let i = 0; i < slices.length; i++) {
					if (chunks[i]!.byteLength !== slices[i]!.bytes) {
						throw new Error(
							`Short bounded expert read L${layerIdx} E${startExpert}${count > 1 ? `..${startExpert + count - 1}` : ""}: got ${chunks[i]!.byteLength}, expected ${slices[i]!.bytes}`,
						);
					}
				}
				return chunks;
			};
			boundedCtrl = createBoundedExpertController({
				plan: boundedSlotPlan,
				evictionPolicy: opts.boundedEvictionPolicy,
				maxColdExpertsPerPrefillWave: opts.boundedPrefillMaxColdExperts,
				maxPlaneBytesByLayer,
				isExpertCached: expertFullyCachedInOpfs,
				onForegroundReadStart,
				onForegroundReadEnd,
				readExpertPlanes: (layerIdx, expertId, signal) => readBoundedSlices(layerIdx, expertId, 1, signal),
				readExpertRun: async (layerIdx, startExpert, count, signal) => {
					const planeChunks = await readBoundedSlices(layerIdx, startExpert, count, signal);
					const pairs = layerPlanePairs[layerIdx]!;
					const perExpert: Uint8Array[][] = new Array(count);
					for (let offset = 0; offset < count; offset++) {
						const expChunks: Uint8Array[] = new Array(pairs.length);
						for (let p = 0; p < pairs.length; p++) {
							const eb = pairs[p]!.expertBytes;
							expChunks[p] = planeChunks[p]!.subarray(offset * eb, (offset + 1) * eb);
						}
						perExpert[offset] = expChunks;
					}
					return perExpert;
				},
				writeExpertSlot: (layerIdx, slot, chunks) => {
					const pairs = layerPlanePairs[layerIdx]!;
					for (let i = 0; i < pairs.length; i++) {
						const pair = pairs[i]!;
						writeSliceToGpuBuffer(device, pair.dst, slot * pair.expertBytes, chunks[i]!);
					}
				},
				seedCaches: (caches) => {
					layerCachesRef = caches;
				},
				onStop: () => {
					boundedBgFillHandle?.stop();
					boundedBgFillHandle = null;
				},
			});

			const uploadSeedExpertRun = async (l: number, startExpert: number, startSlot: number, count: number): Promise<void> => {
				loadSignal.throwIfAborted();
				const pairs = layerPlanePairs[l]!;
				const slices = pairs.map((p) => {
					const sl = expertPlaneSlice(p.plane, E, startExpert);
					return {
						dst: p.dst,
						globalOffset: sl.globalOffset,
						bytes: p.expertBytes * count,
						dstOffset: startSlot * p.expertBytes,
					};
				});
				const runAbort = new AbortController();
				const readSignal = AbortSignal.any([loadSignal, runAbort.signal]);
				const reads = slices.map((sl) => rawRead(sl.globalOffset, sl.bytes, readSignal));
				let chunks: Uint8Array[];
				try {
					chunks = await Promise.all(reads);
				} catch (err) {
					runAbort.abort(err);
					await Promise.allSettled(reads);
					throw err;
				}
				loadSignal.throwIfAborted();
				for (let i = 0; i < slices.length; i++) {
					const sl = slices[i]!;
					const chunk = chunks[i]!;
					if (chunk.byteLength !== sl.bytes) {
						throw new Error(
							`Short initial bounded expert read L${l} E${startExpert}${count > 1 ? `..${startExpert + count - 1}` : ""}: got ${chunk.byteLength}, expected ${sl.bytes}`,
						);
					}
					await pacer.submit(
						alignUp4(sl.bytes),
						() => writeSliceToGpuBuffer(device, sl.dst, sl.dstOffset, chunk),
						loadSignal,
					);
					if (!progressive) bump(`Loading layer ${l + 1}/${numLayers} experts`, sl.bytes);
				}
			};

			// Populate initial GPU slots:
			// - Full-capacity layers (`capacity === E`) always take the contiguous pipelined stream when all shards
			//   are local/cached, even if `prewarmExperts` or the default prior is present.
			// - Bounded layers without prewarm/prior take the contiguous `0..capacity-1` stream when cached.
			// - Bounded layers with explicit `prewarmExperts` or the Track 6l default Inkling 2 Mini prior sort their
			//   chosen expert IDs ascending before slot seeding so adjacent experts coalesce into contiguous OPFS runs.
			for (let l = 0; l < numLayers; l++) {
				loadSignal.throwIfAborted();
				const capacity = boundedSlotPlan.slotsByLayer[l]!;
				const cache = layerCachesRef[l]!;
				const pairs = layerPlanePairs[l]!;
				const prewarmIds = prewarmByLayer.get(l) ?? [];
				const prefixFullyCached =
					!progressive ||
					pairs.every(({ plane, expertBytes }) => rangeFullyCached(plane.globalOffset, expertBytes * capacity));
				const useContiguousStream =
					prefixFullyCached && (capacity === E || (!useDefaultPrior && prewarmIds.length === 0));

				if (useContiguousStream) {
					for (const { plane, expertBytes, dst } of pairs) {
						const totalBytes = expertBytes * capacity;
						await uploads.run(() =>
							streamRangePaced(
								plane.globalOffset,
								totalBytes,
								dst,
								0,
								PACK_UPLOAD_CHUNK_BYTES,
								!progressive ? (n) => bump(`Loading layer ${l + 1}/${numLayers} experts`, n) : undefined,
							),
						);
					}
					if (capacity === E) {
						cache.seedIdentityAll();
					} else {
						for (let e = 0; e < capacity; e++) cache.seedSlot(e);
					}
				} else {
					const chosen: number[] = [];
					const chosenSet = new Set<number>();
					for (const e of prewarmIds) {
						if (chosen.length >= capacity) break;
						if (!chosenSet.has(e)) {
							chosenSet.add(e);
							chosen.push(e);
						}
					}
					if (useDefaultPrior && chosen.length < capacity) {
						for (const e of defaultInkling2MiniPrewarmLayerOrder(l, E)) {
							if (chosen.length >= capacity) break;
							if (chosenSet.has(e)) continue;
							if (progressive && !expertFullyCachedInOpfs(l, e)) continue;
							chosenSet.add(e);
							chosen.push(e);
						}
					}
					for (let e = 0; e < E && chosen.length < capacity; e++) {
						if (chosenSet.has(e)) continue;
						if (progressive && !expertFullyCachedInOpfs(l, e)) continue;
						chosenSet.add(e);
						chosen.push(e);
					}
					chosen.sort((a, b) => a - b);
					const seeded: Array<{ e: number; slot: number; cached: boolean }> = [];
					for (const e of chosen) {
						const slot = cache.seedSlot(e);
						if (slot >= 0) seeded.push({ e, slot, cached: expertFullyCachedInOpfs(l, e) });
					}
					const maxPlane = maxPlaneBytesByLayer[l] ?? 1;
					let sIdx = 0;
					while (sIdx < seeded.length) {
						const first = seeded[sIdx]!;
						let count = 1;
						while (sIdx + count < seeded.length) {
							const next = seeded[sIdx + count]!;
							if (
								next.e !== first.e + count ||
								next.slot !== first.slot + count ||
								next.cached !== first.cached ||
								(count + 1) * maxPlane > MAX_COALESCED_EXPERT_READ_BYTES
							) {
								break;
							}
							count++;
						}
						const startE = first.e;
						const startSlot = first.slot;
						const runCount = count;
						await uploads.run(() => uploadSeedExpertRun(l, startE, startSlot, runCount));
						sIdx += count;
					}
				}
			}
		} else if (!progressive) {
			for (const layerSpec of plan.expertsByLayer) {
				loadSignal.throwIfAborted();
				const uploadExpert = async (m: PreQuantizedExpertMatrixSpec): Promise<GPUBuffer[]> => {
					const bufs: GPUBuffer[] = [];
					for (const plane of m.planes) {
						const buf = mkStorage(plane.bytes);
						await uploads.run(() =>
							streamRangePaced(
								plane.globalOffset,
								plane.bytes,
								buf,
								0,
								PACK_UPLOAD_CHUNK_BYTES,
								(n) => bump(`Loading layer ${layerSpec.layerIdx + 1}/${cfg.numHiddenLayers} experts`, n),
							),
						);
						bufs.push(buf);
					}
					return bufs;
				};

				if (layerSpec.format === "q25") {
					const [p13, s13] = await uploadExpert(layerSpec.w13);
					const [p2, s2] = await uploadExpert(layerSpec.w2);
					expertsByLayer.push({
						format: "q25",
						q25W13: { packed: p13!, scales: s13! },
						q25W2: { packed: p2!, scales: s2! },
					});
				} else {
					const [lo13, hi13, s13] = await uploadExpert(layerSpec.w13);
					const [lo2, hi2, s2] = await uploadExpert(layerSpec.w2);
					expertsByLayer.push({
						format: "q3",
						q3W13: { lo: lo13!, hi: hi13!, scales: s13! },
						q3W2: { lo: lo2!, hi: hi2!, scales: s2! },
					});
				}
			}
		} else {
			// Progressive mode: allocate permanent expert GPU buffers upfront (zero reallocation later),
			// upload any experts already 100% cached in OPFS + optional prewarmExperts, and create the
			// 24x128 residency controller for on-demand Range fetches + background OPFS -> GPU fill.
			const numLayers = cfg.numHiddenLayers;
			const E = cfg.nRoutedExperts;
			const totalExperts = numLayers * E;
			const layerPlanePairs: Array<Array<{ plane: PreQuantizedPackTensor; dst: GPUBuffer }>> = [];

			for (const layerSpec of plan.expertsByLayer) {
				const pairs: Array<{ plane: PreQuantizedPackTensor; dst: GPUBuffer }> = [];
				const allocMatrix = (m: PreQuantizedExpertMatrixSpec): GPUBuffer[] =>
					m.planes.map((plane) => {
						const dst = mkStorage(plane.bytes);
						pairs.push({ plane, dst });
						return dst;
					});
				if (layerSpec.format === "q25") {
					const [p13, s13] = allocMatrix(layerSpec.w13);
					const [p2, s2] = allocMatrix(layerSpec.w2);
					expertsByLayer.push({
						format: "q25",
						q25W13: { packed: p13!, scales: s13! },
						q25W2: { packed: p2!, scales: s2! },
					});
				} else {
					const [lo13, hi13, s13] = allocMatrix(layerSpec.w13);
					const [lo2, hi2, s2] = allocMatrix(layerSpec.w2);
					expertsByLayer.push({
						format: "q3",
						q3W13: { lo: lo13!, hi: hi13!, scales: s13! },
						q3W2: { lo: lo2!, hi: hi2!, scales: s2! },
					});
				}
				layerPlanePairs.push(pairs);
			}

			const residency = new Uint8Array(totalExperts);
			const layerResidentCount = new Uint32Array(numLayers);
			let expertsResident = 0;
			let coldFetches = 0;
			let backgroundUploads = 0;
			let stopped = false;
			const stopAbort = new AbortController();
			let gpuPauseCount = 0;
			let netPauseCount = 0;
			let bgFillHandle: BackgroundFillHandle | null = null;
			let startingBgFill = false;
			const bgListeners = new Set<(p: ProgressiveExpertProgress) => void>();
			if (opts.onProgressiveProgress) bgListeners.add(opts.onProgressiveProgress);
			interface ExpertUpload {
				keys: readonly number[];
				promise: Promise<void>;
				abort: AbortController;
				waiters: number;
				background: boolean;
				done: boolean;
				newlyResident: number;
			}
			const inflight = new Map<number, ExpertUpload>();
			let activeExpertRuns = 0;
			const waitingExpertRuns = new Set<() => void>();
			const claimExpertRun = (signal: AbortSignal): Promise<void> | undefined => {
				signal.throwIfAborted();
				if (activeExpertRuns < EXPERT_RUN_CONCURRENCY) {
					activeExpertRuns++;
					return;
				}
				return new Promise<void>((resolve, reject) => {
					const start = () => {
						signal.removeEventListener("abort", cancel);
						resolve();
					};
					const cancel = () => {
						waitingExpertRuns.delete(start);
						reject(signal.reason);
					};
					waitingExpertRuns.add(start);
					signal.addEventListener("abort", cancel, { once: true });
				});
			};
			const releaseExpertRun = () => {
				const next = waitingExpertRuns.values().next().value;
				if (next) {
					waitingExpertRuns.delete(next);
					next();
				} else {
					activeExpertRuns--;
				}
			};
			const bgQueue: number[] = [];
			const bgQueuedSet = new Set<number>();
			let bgPumpPromise: Promise<void> | null = null;
			const resumeWaiters: Array<() => void> = [];
			const layerMaxPlaneExpertBytes = layerPlanePairs.map((pairs) => {
				let mx = 1;
				for (const { plane } of pairs) {
					const per = plane.bytes / E;
					if (per > mx) mx = per;
				}
				return mx;
			});

			// Build reverse shard -> expert keys map so background OPFS shard commits trigger GPU uploads cleanly.
			const shardToExperts = new Map<number, number[]>();
			const expertFullyCachedInOpfs = (l: number, e: number): boolean => {
				for (const { plane } of layerPlanePairs[l]!) {
					const sl = expertPlaneSlice(plane, E, e);
					if (!rangeFullyCached(sl.globalOffset, sl.bytes)) return false;
				}
				return true;
			};
			for (let l = 0; l < numLayers; l++) {
				for (let e = 0; e < E; e++) {
					const key = l * E + e;
					const touched = new Set<number>();
					for (const { plane } of layerPlanePairs[l]!) {
						const sl = expertPlaneSlice(plane, E, e);
						const first = Math.floor(sl.globalOffset / shardBytes);
						const last = Math.floor((sl.globalOffset + sl.bytes - 1) / shardBytes);
						for (let s = first; s <= last; s++) touched.add(s);
					}
					for (const s of touched) {
						let list = shardToExperts.get(s);
						if (!list) {
							list = [];
							shardToExperts.set(s, list);
						}
						list.push(key);
					}
				}
			}

			const getProgress = (): ProgressiveExpertProgress => {
				const cs = pack.getCacheState?.();
				return {
					expertsResident,
					totalExperts,
					shardsCached: cs ? cs.cachedShards : 0,
					totalShards: cs ? cs.totalShards : pack.manifest.shards.length,
					coldFetches,
					backgroundUploads,
					backgroundRunning: (cs?.backgroundRunning ?? false) || bgPumpPromise !== null,
					// Foreground ensureExperts bumps pause counts before a fill handle exists; the store flag covers the filler.
					backgroundPaused: gpuPauseCount > 0 || netPauseCount > 0 || (cs?.backgroundPaused ?? false),
					complete: expertsResident === totalExperts,
				};
			};

			let notifyingProgress = false;
			const emitProgress = () => {
				if (notifyingProgress) return;
				notifyingProgress = true;
				try {
					const snap = getProgress();
					for (const fn of bgListeners) fn(snap);
				} finally {
					notifyingProgress = false;
				}
			};

			const waitForUpload = async (job: ExpertUpload, signal?: AbortSignal): Promise<void> => {
				job.waiters++;
				let onAbort: (() => void) | undefined;
				try {
					if (signal) {
						await new Promise<void>((resolve, reject) => {
							job.promise.then(resolve, reject);
							if (signal.aborted) {
								reject(signal.reason);
								return;
							}
							onAbort = () => reject(signal.reason);
							signal.addEventListener("abort", onAbort, { once: true });
						});
					} else {
						await job.promise;
					}
				} finally {
					if (onAbort) signal!.removeEventListener("abort", onAbort);
					job.waiters--;
					// A cancelled caller must not interrupt another request or a background owner of the same expert run.
					if (job.waiters === 0 && !job.background && !job.done) {
						job.abort.abort();
						for (const k of job.keys) {
							if (inflight.get(k) === job) inflight.delete(k);
						}
						await job.promise.catch(() => {});
					}
				}
			};

			const uploadExpertRun = async (
				l: number,
				startExpert: number,
				count: number,
				source: "foreground" | "background",
				signal?: AbortSignal,
			): Promise<number> => {
				signal?.throwIfAborted();
				if (stopped || count <= 0) return 0;

				const waitJobs = new Set<ExpertUpload>();
				const ownedJobs: ExpertUpload[] = [];
				const unclaimedRuns: ContiguousExpertRun[] = [];
				let subStart = -1;
				let subCount = 0;
				const flushSubRun = () => {
					if (subCount > 0) {
						unclaimedRuns.push({ start: subStart, count: subCount });
						subStart = -1;
						subCount = 0;
					}
				};

				for (let offset = 0; offset < count; offset++) {
					const e = startExpert + offset;
					const key = l * E + e;
					if (residency[key] === 1) {
						flushSubRun();
						continue;
					}
					const existing = inflight.get(key);
					if (existing) {
						flushSubRun();
						if (source === "background") existing.background = true;
						waitJobs.add(existing);
						continue;
					}
					if (subCount === 0) subStart = e;
					subCount++;
				}
				flushSubRun();

				for (const sub of unclaimedRuns) {
					const subKeys = Array.from({ length: sub.count }, (_, idx) => l * E + sub.start + idx);
					const job: ExpertUpload = {
						keys: subKeys,
						promise: Promise.resolve(),
						abort: new AbortController(),
						waiters: 0,
						background: source === "background",
						done: false,
						newlyResident: 0,
					};
					ownedJobs.push(job);
					for (const k of subKeys) inflight.set(k, job);
					const readSignal = opts.signal ? AbortSignal.any([opts.signal, job.abort.signal]) : job.abort.signal;
					job.promise = (async () => {
						let claimed = false;
						try {
							// Hold a slot until all reads settle, even if the last caller cancels.
							// This also covers overlapping callers and runs split around shared jobs.
							const waiting = claimExpertRun(readSignal);
							if (waiting) await waiting;
							claimed = true;
							readSignal.throwIfAborted();
							const pairs = layerPlanePairs[l]!;
							const slices = pairs.map(({ plane, dst }) => {
								const first = expertPlaneSlice(plane, E, sub.start);
								return {
									dst,
									globalOffset: first.globalOffset,
									dstOffset: first.dstOffset,
									bytes: first.bytes * sub.count,
								};
							});
							const reads = slices.map((sl) => rawRead(sl.globalOffset, sl.bytes, readSignal));
							let chunks: Uint8Array[];
							try {
								chunks = await Promise.all(reads);
							} catch (error) {
								job.abort.abort(error);
								await Promise.allSettled(reads);
								throw error;
							}
							readSignal.throwIfAborted();
							if (stopped) return;
							for (let i = 0; i < slices.length; i++) {
								const sl = slices[i]!;
								const chunk = chunks[i]!;
								if (chunk.byteLength !== sl.bytes) {
									throw new Error(
										`Short expert read L${l} E${sub.start}${sub.count > 1 ? `..${sub.start + sub.count - 1}` : ""}: got ${chunk.byteLength}, expected ${sl.bytes}`,
									);
								}
							}
							let sIdx = 0;
							while (sIdx < slices.length) {
								let groupBytes = 0;
								const groupStart = sIdx;
								while (sIdx < slices.length) {
									const aligned = alignUp4(slices[sIdx]!.bytes);
									if (groupBytes > 0 && groupBytes + aligned > PACK_UPLOAD_CHUNK_BYTES) break;
									groupBytes += aligned;
									sIdx++;
								}
								const groupEnd = sIdx;
								await pacer.submit(
									groupBytes,
									() => {
										if (stopped) return;
										for (let i = groupStart; i < groupEnd; i++) {
											writeSliceToGpuBuffer(device, slices[i]!.dst, slices[i]!.dstOffset, chunks[i]!);
										}
									},
									readSignal,
								);
							}
							if (stopped) return;
							let newlyResident = 0;
							for (const key of subKeys) {
								if (residency[key] === 0) {
									residency[key] = 1;
									layerResidentCount[l]!++;
									expertsResident++;
									if (source === "foreground") coldFetches++;
									else backgroundUploads++;
									newlyResident++;
								}
							}
							if (newlyResident > 0) {
								job.newlyResident = newlyResident;
								emitProgress();
							}
						} finally {
							if (claimed) releaseExpertRun();
							job.done = true;
							for (const k of subKeys) {
								if (inflight.get(k) === job) inflight.delete(k);
							}
						}
					})();
					job.promise.catch(() => {});
					waitJobs.add(job);
				}

				if (waitJobs.size === 0) return 0;
				if (waitJobs.size === 1) {
					const only = waitJobs.values().next().value!;
					await waitForUpload(only, signal);
					return ownedJobs.reduce((sum, j) => sum + j.newlyResident, 0);
				}
				const subAbort = new AbortController();
				const combined = signal ? AbortSignal.any([signal, subAbort.signal]) : subAbort.signal;
				const waits = [...waitJobs].map((j) => waitForUpload(j, combined));
				try {
					await Promise.all(waits);
					return ownedJobs.reduce((sum, j) => sum + j.newlyResident, 0);
				} catch (error) {
					subAbort.abort(error);
					await Promise.allSettled(waits);
					throw error;
				}
			};

			const pauseGpuUploads = () => {
				gpuPauseCount++;
			};
			const resumeGpuUploads = () => {
				if (gpuPauseCount === 0) return;
				gpuPauseCount--;
				if (gpuPauseCount === 0) {
					while (resumeWaiters.length > 0) resumeWaiters.shift()!();
				}
			};
			const pauseBackground = () => {
				gpuPauseCount++;
				netPauseCount++;
				bgFillHandle?.pause();
			};
			const resumeBackground = () => {
				if (netPauseCount === 0) return;
				netPauseCount--;
				bgFillHandle?.resume();
				resumeGpuUploads();
			};
			const waitPumpResume = async () => {
				while (gpuPauseCount > 0 && !stopped) {
					await new Promise<void>((r) => resumeWaiters.push(r));
				}
			};

			const drainContiguousQueuedRun = (
				queue: number[],
				set?: Set<number>,
			): { l: number; start: number; count: number } | null => {
				while (queue.length > 0) {
					const first = queue.shift()!;
					set?.delete(first);
					if (residency[first] === 1) continue;
					const l = Math.floor(first / E);
					const start = first - l * E;
					const maxPlane = layerMaxPlaneExpertBytes[l]!;
					let count = 1;
					while (queue.length > 0) {
						const peek = queue[0]!;
						if (residency[peek] === 1) {
							queue.shift();
							set?.delete(peek);
							continue;
						}
						if (
							peek === l * E + start + count &&
							start + count < E &&
							(count + 1) * maxPlane <= MAX_COALESCED_EXPERT_READ_BYTES
						) {
							queue.shift();
							set?.delete(peek);
							count++;
						} else {
							break;
						}
					}
					return { l, start, count };
				}
				return null;
			};

			const kickBgPump = () => {
				if (bgPumpPromise || stopped || bgQueue.length === 0) return;
				bgPumpPromise = (async () => {
					while (bgQueue.length > 0 && !stopped) {
						await waitPumpResume();
						if (stopped) break;
						const run = drainContiguousQueuedRun(bgQueue, bgQueuedSet);
						if (!run) break;
						try {
							await uploadExpertRun(run.l, run.start, run.count, "background");
						} catch {
							// Transient read error during background pump: leave cold experts for foreground/next retry.
						}
					}
				})().finally(() => {
					bgPumpPromise = null;
					// A shard can commit after the pump sees an empty queue but before this cleanup runs.
					kickBgPump();
					emitProgress();
				});
			};

			const pumpCachedExperts = async (maxExperts = totalExperts): Promise<number> => {
				const runs: Array<{ l: number; start: number; count: number }> = [];
				let planned = 0;
				for (let l = 0; l < numLayers && planned < maxExperts && !stopped; l++) {
					if (layerResidentCount[l]! === E) continue;
					const ids: number[] = [];
					for (let e = 0; e < E && planned < maxExperts && !stopped; e++) {
						const key = l * E + e;
						if (residency[key] === 1) continue;
						if (!expertFullyCachedInOpfs(l, e)) continue;
						ids.push(e);
						planned++;
					}
					if (ids.length === 0) continue;
					for (const run of planContiguousExpertRuns(ids, layerMaxPlaneExpertBytes[l]!, () => true)) {
						runs.push({ l, start: run.start, count: run.count });
					}
				}
				if (runs.length === 0) return 0;
				const pumpFail = new AbortController();
				const signal = AbortSignal.any([loadSignal, stopAbort.signal, pumpFail.signal]);
				let cursor = 0;
				let uploaded = 0;
				const workerCount = Math.min(EXPERT_RUN_CONCURRENCY, runs.length);
				const workers = Array.from({ length: workerCount }, async () => {
					while (!stopped && !signal.aborted) {
						const pos = cursor++;
						if (pos >= runs.length) return;
						const run = runs[pos]!;
						let coldBefore = 0;
						for (let o = 0; o < run.count; o++) {
							if (residency[run.l * E + run.start + o] === 0) coldBefore++;
						}
						if (coldBefore === 0) continue;
						const added = await uploadExpertRun(run.l, run.start, run.count, "background", signal);
						uploaded += added;
					}
				});
				try {
					await Promise.all(workers);
					if (!stopped) {
						signal.throwIfAborted();
						await pacer.finish(signal);
					}
					return uploaded;
				} catch (err) {
					pumpFail.abort(err);
					await Promise.allSettled(workers);
					if (stopped && !loadSignal.aborted) return uploaded;
					throw err;
				}
			};

			const ensureExperts = async (layerIdx: number, expertIds: Iterable<number>, ensureOpts: { signal?: AbortSignal } = {}): Promise<number> => {
				ensureOpts.signal?.throwIfAborted();
				if (stopped) throw new Error("ProgressiveExpertController has been stopped");
				if (!Number.isInteger(layerIdx) || layerIdx < 0 || layerIdx >= numLayers) {
					throw new RangeError(`Layer index ${layerIdx} out of bounds [0, ${numLayers})`);
				}
				const missing: number[] = [];
				const seen = new Set<number>();
				for (const id of expertIds) {
					if (!Number.isInteger(id) || id < 0 || id >= E) {
						throw new RangeError(`Expert index ${id} out of bounds [0, ${E})`);
					}
					if (seen.has(id)) continue;
					seen.add(id);
					if (residency[layerIdx * E + id] === 0) missing.push(id);
				}
				if (missing.length === 0) return 0;
				missing.sort((a, b) => a - b);
				const runs = planContiguousExpertRuns(missing, layerMaxPlaneExpertBytes[layerIdx]!, (e) => expertFullyCachedInOpfs(layerIdx, e));
				pauseBackground();
				const abort = new AbortController();
				const signals: AbortSignal[] = [stopAbort.signal, abort.signal];
				if (ensureOpts.signal) signals.push(ensureOpts.signal);
				const signal = AbortSignal.any(signals);
				let nextRunIdx = 0;
				const workerCount = Math.min(EXPERT_RUN_CONCURRENCY, runs.length);
				const workers = Array.from({ length: workerCount }, async () => {
					for (;;) {
						signal.throwIfAborted();
						if (stopped) throw new Error("ProgressiveExpertController has been stopped");
						const idx = nextRunIdx++;
						if (idx >= runs.length) return;
						const run = runs[idx]!;
						await uploadExpertRun(layerIdx, run.start, run.count, "foreground", signal);
					}
				});
				try {
					await Promise.all(workers);
					return missing.length;
				} catch (error) {
					abort.abort(error);
					await Promise.allSettled(workers);
					throw error;
				} finally {
					resumeBackground();
				}
			};

			const enqueueAlreadyCachedExperts = () => {
				let added = false;
				for (let l = 0; l < numLayers; l++) {
					if (layerResidentCount[l]! === E) continue;
					for (let e = 0; e < E; e++) {
						const key = l * E + e;
						if (residency[key] === 1 || bgQueuedSet.has(key)) continue;
						if (expertFullyCachedInOpfs(l, e)) {
							bgQueuedSet.add(key);
							bgQueue.push(key);
							added = true;
						}
					}
				}
				if (added) kickBgPump();
			};

			const startBackgroundFill = (fillOpts?: { concurrency?: number; onProgress?: (p: ProgressiveExpertProgress) => void }) => {
				if (stopped) return;
				if (fillOpts?.onProgress) bgListeners.add(fillOpts.onProgress);
				if (expertsResident === totalExperts && (pack.getCacheState?.().complete ?? true)) {
					emitProgress();
					return;
				}
				if (!bgFillHandle && !startingBgFill && pack.startBackgroundFill) {
					startingBgFill = true;
					let handle: BackgroundFillHandle;
					try {
						handle = pack.startBackgroundFill({
							concurrency: fillOpts?.concurrency ?? opts.backgroundFillConcurrency ?? 2,
							onShardCached: (shardIdx) => {
								if (stopped) return;
								const keys = shardToExperts.get(shardIdx);
								if (keys) {
									for (const key of keys) {
										if (residency[key] === 1 || bgQueuedSet.has(key)) continue;
										const l = Math.floor(key / E);
										const e = key - l * E;
										if (expertFullyCachedInOpfs(l, e)) {
											bgQueuedSet.add(key);
											bgQueue.push(key);
										}
									}
									kickBgPump();
								}
								emitProgress();
							},
							onProgress: () => emitProgress(),
						});
					} finally {
						startingBgFill = false;
					}
					if (stopped) {
						handle.stop();
						return;
					}
					bgFillHandle = handle;
					for (let i = 0; i < netPauseCount; i++) handle.pause();
					const clearHandle = () => {
						if (bgFillHandle === handle) bgFillHandle = null;
					};
					void handle.done.then(clearHandle, clearHandle);
				}
				enqueueAlreadyCachedExperts();
				emitProgress();
			};

			const hydrateAll = async (hydrateOpts: { concurrency?: number; signal?: AbortSignal } = {}): Promise<number> => {
				hydrateOpts.signal?.throwIfAborted();
				opts.signal?.throwIfAborted();
				if (stopped) throw new Error("ProgressiveExpertController has been stopped");
				if (expertsResident === totalExperts) return 0;

				if (!pack.hydrateAll) {
					let uploaded = 0;
					for (let l = 0; l < numLayers; l++) {
						hydrateOpts.signal?.throwIfAborted();
						if (stopped) throw new Error("ProgressiveExpertController has been stopped");
						if (layerResidentCount[l]! === E) continue;
						const coldIds: number[] = [];
						for (let e = 0; e < E; e++) {
							if (residency[l * E + e] === 0) coldIds.push(e);
						}
						if (coldIds.length > 0) {
							uploaded += await ensureExperts(l, coldIds, { signal: hydrateOpts.signal });
						}
					}
					return uploaded;
				}

				pauseBackground();
				const failAbort = new AbortController();
				const signals: AbortSignal[] = [stopAbort.signal, failAbort.signal];
				if (opts.signal) signals.push(opts.signal);
				if (hydrateOpts.signal) signals.push(hydrateOpts.signal);
				const signal = AbortSignal.any(signals);

				const readyKeys: number[] = [];
				const readySet = new Set<number>();
				let downloadDone = false;
				let uploaded = 0;
				const pumpWaiters: Array<() => void> = [];
				const notifyPump = () => {
					while (pumpWaiters.length > 0) pumpWaiters.shift()!();
				};
				const enqueueExpert = (l: number, e: number) => {
					const key = l * E + e;
					if (residency[key] === 0 && !readySet.has(key) && expertFullyCachedInOpfs(l, e)) {
						readySet.add(key);
						readyKeys.push(key);
					}
				};
				const enqueueCachedSweep = () => {
					for (let l = 0; l < numLayers; l++) {
						if (layerResidentCount[l]! === E) continue;
						for (let e = 0; e < E; e++) enqueueExpert(l, e);
					}
				};

				enqueueCachedSweep();
				const onSignalAbort = () => notifyPump();
				signal.addEventListener("abort", onSignalAbort, { once: true });

				const runPumpWorker = async () => {
					while (!signal.aborted && !stopped) {
						const run = drainContiguousQueuedRun(readyKeys, readySet);
						if (!run) {
							if (downloadDone) break;
							await new Promise<void>((r) => {
								pumpWaiters.push(r);
							});
							continue;
						}
						let coldBefore = 0;
						for (let o = 0; o < run.count; o++) {
							if (residency[run.l * E + run.start + o] === 0) coldBefore++;
						}
						if (coldBefore === 0) continue;
						const added = await uploadExpertRun(run.l, run.start, run.count, "foreground", signal);
						uploaded += added;
					}
				};
				const pumpTask = (async () => {
					const pumpWorkers = [runPumpWorker(), runPumpWorker()];
					try {
						await Promise.all(pumpWorkers);
					} catch (err) {
						failAbort.abort(err);
						downloadDone = true;
						notifyPump();
						await Promise.allSettled(pumpWorkers);
						throw err;
					}
					if (stopped) throw new Error("ProgressiveExpertController has been stopped");
					signal.throwIfAborted();
					await pacer.finish(signal);
				})();

				const downloadTask = pack
					.hydrateAll({
						concurrency: hydrateOpts.concurrency ?? 6,
						signal,
						onShardCached: (shardIdx) => {
							if (signal.aborted || stopped) return;
							const keys = shardToExperts.get(shardIdx);
							if (keys) {
								for (const key of keys) {
									const l = Math.floor(key / E);
									const e = key - l * E;
									enqueueExpert(l, e);
								}
								notifyPump();
							}
							emitProgress();
						},
						onProgress: () => emitProgress(),
					})
					.then(() => {
						if (!signal.aborted && !stopped) {
							enqueueCachedSweep();
						}
						downloadDone = true;
						notifyPump();
					});

				try {
					await Promise.all([downloadTask, pumpTask]);
					emitProgress();
					return uploaded;
				} catch (err) {
					failAbort.abort(err);
					downloadDone = true;
					notifyPump();
					await Promise.allSettled([downloadTask, pumpTask]);
					throw err;
				} finally {
					signal.removeEventListener("abort", onSignalAbort);
					resumeBackground();
				}
			};

			const stop = () => {
				stopped = true;
				stopAbort.abort(new Error("ProgressiveExpertController has been stopped"));
				for (const job of inflight.values()) job.abort.abort();
				bgFillHandle?.stop();
				bgFillHandle = null;
				bgQueue.length = 0;
				bgQueuedSet.clear();
				while (resumeWaiters.length > 0) resumeWaiters.shift()!();
			};

			progressiveCtrl = {
				numLayers,
				expertsPerLayer: E,
				totalExperts,
				hasColdExperts: (layerIdx?: number) =>
					layerIdx === undefined ? expertsResident < totalExperts : layerResidentCount[layerIdx]! < E,
				isResident: (layerIdx: number, expertId: number) => residency[layerIdx * E + expertId] === 1,
				ensureExperts,
				hydrateAll,
				pumpCachedExperts,
				startBackgroundFill,
				pauseBackground,
				resumeBackground,
				pauseGpuUploads,
				resumeGpuUploads,
				stop,
				getProgress,
			};

			// Warm reload path: upload all experts already 100% present in OPFS via 4-way pipelined 16 MiB streaming.
			if (pack.isShardCached && layerPlanePairs.every((pairs) => pairs.every(({ plane }) => rangeFullyCached(plane.globalOffset, plane.bytes)))) {
				for (let l = 0; l < numLayers; l++) {
					loadSignal.throwIfAborted();
					let remaining = layerPlanePairs[l]!.length;
					for (const { plane, dst } of layerPlanePairs[l]!) {
						await uploads.run(async () => {
							await streamRangePaced(plane.globalOffset, plane.bytes, dst, 0, PACK_UPLOAD_CHUNK_BYTES);
							if (--remaining === 0) {
								for (let e = 0; e < E; e++) residency[l * E + e] = 1;
								layerResidentCount[l] = E;
								expertsResident += E;
								backgroundUploads += E;
								emitProgress();
							}
						});
					}
				}
				await uploads.finish();
				loadSignal.throwIfAborted();
			} else {
				await pumpCachedExperts(totalExperts);
			}

			// Optional explicit hot-expert pre-warm before marking progressive boot ready.
			if (opts.prewarmExperts && opts.prewarmExperts.length > 0) {
				const byLayer = new Map<number, number[]>();
				for (const { layer, expert } of opts.prewarmExperts) {
					let arr = byLayer.get(layer);
					if (!arr) {
						arr = [];
						byLayer.set(layer, arr);
					}
					arr.push(expert);
				}
				for (const [layer, ids] of byLayer.entries()) {
					await ensureExperts(layer, ids, { signal: loadSignal });
				}
			}
		}

		await uploads.finish();
		loadSignal.throwIfAborted();
		await pacer.finish(loadSignal);
		loadSignal.throwIfAborted();

		// In progressive+bounded mode, start background OPFS shard hydration only AFTER boot core & seed
		// uploads have finished (and only if core hydration did not already exhaust OPFS quota), keeping
		// GPU VRAM strictly capped at `boundedSlotPlan.allocatedExpertGpuBytes`.
		if (
			boundedSlotPlan?.isBounded &&
			progressive &&
			!coreHydrateQuotaExceeded &&
			opts.autoBackgroundFill !== false &&
			pack.startBackgroundFill
		) {
			const rawBgConc = opts.backgroundFillConcurrency;
			const concurrency = Number.isFinite(rawBgConc) ? Math.max(1, Math.min(6, Math.floor(rawBgConc!))) : 2;
			boundedBgFillHandle = pack.startBackgroundFill({ concurrency });
			if (boundedBgPausedCount > 0) boundedBgFillHandle.pause();
		}

		const expertModes = new Map<number, "nvfp4" | "mxfp8">();
		for (let i = 0; i < cfg.numHiddenLayers; i++) expertModes.set(i, "nvfp4");

		const validation: InklingHeaderValidation = {
			ok: true,
			expectedLlmTensors: plan.matchedTensorCount,
			matchedLlmTensors: plan.matchedTensorCount,
			skippedVisionTensors: 0,
			missing: [],
			mismatched: [],
			unexpectedLlm: [],
			totalLlmBytes: plan.totalUploadBytes,
			totalVisionBytes: 0,
		};

		return {
			config: cfg,
			validation,
			bankPlan,
			bankBuffers,
			cpuMeta,
			expertModes,
			preQuantized: {
				denseFormat: plan.resolvedDenseFormat,
				lmHeadFormat: plan.resolvedLmHeadFormat,
				moeFormat: plan.resolvedMoeFormat,
				fusedAttnProjections: fuseAttnProjections,
				denseByName,
				fusedAttnByLayer,
				expertsByLayer,
				ownedBuffers: preQuantOwned,
				progressive: progressiveCtrl,
				boundedExperts: boundedCtrl,
				pagedCpuEmbed,
				q4EmbedTable,
			},
			resolvedOpts: {
				denseFormat: plan.resolvedDenseFormat,
				lmHeadFormat: plan.resolvedLmHeadFormat,
				moeFormat: plan.resolvedMoeFormat,
				embedPlacement: plan.resolvedEmbedPlacement,
				kvFormat: plan.resolvedKvFormat,
				fusedAttnProjections: fuseAttnProjections,
			},
			...(coreHydrateQuotaExceeded ? { coreHydrateQuotaExceeded: true } : {}),
		};
	} catch (err) {
		// Abort any sibling workers immediately and wait for queued uploads & pacer writes to exit before destroying buffers.
		loadAbort.abort(err);
		pagedCpuEmbed?.destroy();
		progressiveCtrl?.stop();
		boundedCtrl?.stop();
		boundedBgFillHandle?.stop();
		boundedBgFillHandle = null;
		await uploads.settle();
		await pacer.settle();
		for (const b of preQuantOwned) b.destroy();
		for (const b of bankBuffers) b.destroy();
		throw err;
	}
}
