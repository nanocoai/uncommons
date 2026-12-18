// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/loader/inkling-pack-loader.ts
//
// Zero-Node-dependency browser/Bun loader bridging Mission 2c.2 (`OpenPack`) and Mission 2c.3
// (`scripts/pack-inkling-r2.ts` schemaVersion 1 pre-quantized shard packs) directly into
// `InklingRealEngine` WebGPU buffers with <= 16 MiB bounded chunk streaming and zero GPU re-quantization.

import {
	verifyFixedExpertSubsetPin,
	type FixedExpertSubsetPinInput,
	type ResolvedFixedExpertSubsetIdentity,
} from "../expert-subset.ts";
import {
	validatePackManifest,
	type BackgroundFillHandle,
	type OpenPack,
	type PackBulkReader,
	type PackManifest,
	type TensorSliceRequest,
} from "./inkling-opfs-store.ts";
import {
	createBoundedExpertController,
	planBoundedExpertSlots,
	resolveBoundedEvictionPolicy,
	type BoundedExpertController,
	type BoundedExpertEvictionPolicy,
	type BoundedExpertPlacementPolicy,
	type BoundedExpertRun,
	type BoundedExpertSlotPlan,
	type LayerExpertSlotCache,
} from "./inkling-bounded-expert-cache.ts";
import { MappedUploads } from "./inkling-mapped-uploads.ts";
import {
	defaultInkling2MiniPrewarmLayerOrder,
	isInkling2MiniPublishedGeometry,
} from "./inkling-expert-prewarm-manifest.ts";
import { PagedCpuEmbedTable } from "./inkling-cpu-embed.ts";
import { buildQ4EmbedTable, type Q4EmbedTable } from "./inkling-gpu-embed-q4.ts";
import type { GpuBankPlan, GpuBankSlice, SafetensorsDType } from "./safetensors.ts";
import { q3DenseBufferSizes } from "../quant/inkling-dense-q3.ts";
import { Q25_WORDS_PER_GROUP, q25ByteLength } from "../quant/inkling-mixed-moe-quant.ts";
import {
	Q25Compact19Repacker,
	Q25_COMPACT19_PACKED_BYTES_PER_GROUP,
	type Q25Compact19RepackTargets,
} from "../quant/inkling-q25-compact19.ts";
import {
	Q25Compact20Repacker,
	Q25_COMPACT20_PALETTE_BYTES_PER_EXPERT,
	Q25_COMPACT20_PALETTE_WORDS_PER_EXPERT,
	assertCompact20ScalePlaneValid,
	q25Compact20ByteLength,
	q25Compact20PackedByteLength,
	q25Compact20PalByteLength,
	type Q25Compact20RepackTargets,
} from "../quant/inkling-q25-compact20.ts";
import {
	CPTC_WEIGHTS_PER_U32,
	cptcByteLength,
	cptcLFromCoeffs,
	cptcPackedByteLength,
	cptcScalesByteLength,
	snapshotCptcCodec,
	type CptcCodecSpec,
} from "../quant/inkling-cptc.ts";
import {
	trellisLayerMetaOffsets,
	TRELLIS_MAX_PAGES_PER_EXPERT,
	TRELLIS_PAGE_BYTES,
	type TrellisCodebookConfig,
} from "../quant/inkling-trellis-vhash.ts";
import {
	InklingTrellisPagedExpertCache,
	planTrellisLayerPages,
	type TrellisLayerIndexInfo,
} from "./inkling-trellis-paged-cache.ts";

type Q25CompactRepacker = Q25Compact19Repacker | Q25Compact20Repacker;
type Q25CompactRepackTargets = Q25Compact19RepackTargets & Q25Compact20RepackTargets;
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
const BOUNDED_BULK_READER_IDLE_MS = 2_000;
const BOUNDED_RUNTIME_BULK_SPARE_BYTES = 32 * 1024 * 1024;
const BOUNDED_BULK_READER_MAX_HANDLES = 24;
const BOUNDED_BULK_READER_MAX_HANDLES_CAP = 64;

/**
 * Size per-worker OPFS SyncAccessHandle LRU capacity to the pack's shard count so bounded/progressive
 * expert paging across all 24 layers (e.g. <= 4.0 GiB 8 GB runs on 149-shard packs) does not evict
 * and reopen SyncAccessHandles on every token step. Adds 50% work-stealing headroom over the sticky
 * per-worker shard share (`ceil(1.5 * shards / maxWorkers)`), clamped to `[24, 64]`.
 */
export function resolveBoundedBulkMaxHandles(shardCount: number, maxWorkers = PACK_UPLOAD_CONCURRENCY): number {
	const safeWorkers = Number.isFinite(maxWorkers) && maxWorkers > 0 ? Math.floor(maxWorkers) : 1;
	if (!Number.isFinite(shardCount) || shardCount <= 0) return BOUNDED_BULK_READER_MAX_HANDLES;
	const clampedShards = Math.min(Math.floor(shardCount), 1_000_000_000);
	const perWorker = Math.ceil((clampedShards * 3) / (safeWorkers * 2));
	return Math.max(BOUNDED_BULK_READER_MAX_HANDLES, Math.min(BOUNDED_BULK_READER_MAX_HANDLES_CAP, perWorker));
}
/** Mapped buffers for missing experts: one fetch batch. With none free, an upload uses queue.writeBuffer. */
const MAPPED_EXPERT_UPLOADS = 8;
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
export type PreQuantizedMoeFormat = "q25" | "q3" | "cptc" | "trellis";

export interface PreQuantizedTrellisConfig extends TrellisCodebookConfig {
	pageBytes: number;
	maxPagesPerExpert: number;
	layerTotalPages: readonly number[];
}
/** Pack-level expert format: one format for every layer, or "mixed" (Q3 on `mixedQ3Layers`, Q25 elsewhere). */
export type PreQuantizedPackMoeFormat = PreQuantizedMoeFormat | "mixed";
export type PreQuantizedKvFormat = "f16" | "q8" | "kv35_hadamard";
export type PreQuantizedEmbedPlacement = "cpu" | "gpu";

export interface PreQuantizedCptcConfig {
	/** Trellis hash multiplier a0 (16-bit odd integer, e.g. 0x77D0 = 30672). */
	a0: number;
	/** Trellis hash multiplier a1 (16-bit odd integer, e.g. 0xC7A0 = 51104). */
	a1: number;
	/** Tail-biting trellis block size for w13 (128 or 256). */
	w13BlockSize: 128 | 256;
	/** FP16 RMS scale group size for w13 (64, 128, or 256). */
	w13ScaleGroupSize: 64 | 128 | 256;
	/** Tail-biting trellis block size for w2 (128 or 256). */
	w2BlockSize: 128 | 256;
	/** FP16 RMS scale group size for w2 (64, 128, or 256). */
	w2ScaleGroupSize: 64 | 128 | 256;
	/** 127-entry signed weight lookup table (E2M5/FP16-exact when L <= 12 pair_lut). */
	lut127: readonly number[];
}

export interface PreQuantizedPackRuntimeConfig {
	engine: "real" | "spec";
	denseFormat: PreQuantizedDenseFormat;
	lmHeadFormat: "q4";
	moeFormat: PreQuantizedPackMoeFormat;
	/** Required iff `moeFormat === "mixed"`: strictly ascending layer indices whose experts are stored as Q3. */
	mixedQ3Layers?: number[];
	/** Required iff `moeFormat === "cptc"`: Balin CPTC K=2 codec parameters and 127-entry signed LUT. */
	cptcConfig?: PreQuantizedCptcConfig;
	/** Required iff `moeFormat === "trellis"`: Majorana-1 VHASH/V1_HASH/NVFP4 codebooks & paging spec. */
	trellisConfig?: PreQuantizedTrellisConfig;
	/** True when Q25 expert layers are pre-packed on disk in `compact20` layout (`q25_c20_g64_packed` + `q25_c20_g64_pal`). */
	q25Compact20?: boolean;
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
	/** Q25: [packed, scales] (or [packed, pal] when `prepackedQ25Compact20`); Q3: [lo, hi, scales]; CPTC: [packed, scales]. */
	planes: PreQuantizedPackTensor[];
}

export interface PreQuantizedLayerExpertsSpec {
	layerIdx: number;
	format: PreQuantizedMoeFormat;
	w13: PreQuantizedExpertMatrixSpec;
	w2: PreQuantizedExpertMatrixSpec;
	trellis?: {
		meta: PreQuantizedPackTensor;
		index: PreQuantizedPackTensor;
		blob: PreQuantizedPackTensor;
	};
}

export interface PreQuantizedPackPlan {
	profile: string;
	runtimeConfig: PreQuantizedPackRuntimeConfig;
	resolvedDenseFormat: PreQuantizedDenseFormat;
	resolvedLmHeadFormat: "q4";
	resolvedMoeFormat: PreQuantizedPackMoeFormat;
	/** Q3 layers when `resolvedMoeFormat === "mixed"`, otherwise null. */
	resolvedMixedQ3Layers: number[] | null;
	/** Resolved CPTC K=2 codec specs for w13 and w2 when `resolvedMoeFormat === "cptc"`, otherwise null. */
	resolvedCptcCodecs: { w13: CptcCodecSpec; w2: CptcCodecSpec } | null;
	/** Resolved Majorana-1 trellis codebook & paging config when `resolvedMoeFormat === "trellis"`, otherwise null. */
	resolvedTrellisConfig?: PreQuantizedTrellisConfig | null;
	/** True when Q25 expert layers are pre-packed on disk in `compact20` layout (no runtime GPU repacker needed). */
	prepackedQ25Compact20: boolean;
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
	cptcW13?: { packed: GPUBuffer; scales: GPUBuffer };
	cptcW2?: { packed: GPUBuffer; scales: GPUBuffer };
	trellis?: { codes: GPUBuffer; pageTable: GPUBuffer; meta: GPUBuffer; hasRareFormats?: boolean; hasRareGu?: boolean; hasRareDn?: boolean; rareGuMask?: Uint32Array; rareDnMask?: Uint32Array };
}

export interface PreQuantizedEngineWeights {
	denseFormat: PreQuantizedDenseFormat;
	lmHeadFormat: "q4";
	moeFormat: PreQuantizedPackMoeFormat;
	/** Resolved CPTC K=2 codec specs when `moeFormat === "cptc"`. */
	cptcCodecs?: { w13: CptcCodecSpec; w2: CptcCodecSpec };
	/** Resolved Majorana-1 trellis config when `moeFormat === "trellis"`. */
	trellisConfig?: PreQuantizedTrellisConfig;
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
	/** True when Q25 expert layers were GPU-repacked into compact 19-bit pair layout (`21 B/group`, half-size `ScHi`). */
	q25Compact19?: boolean;
	/** True when Q25 expert layers use `compact20` layout (pre-packed on disk or GPU-repacked: 20 B/group + 512 B f16 scale palette per expert plane). */
	q25Compact20?: boolean;
	/** Verified fixed expert subset identity when loaded with `opts.expertSubset` (#27947). */
	expertSubsetIdentity?: ResolvedFixedExpertSubsetIdentity | null;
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
		moeFormat: PreQuantizedPackMoeFormat;
		mixedQ3Layers?: number[];
		embedPlacement: PreQuantizedEmbedPlacement;
		kvFormat: PreQuantizedKvFormat;
		fusedAttnProjections: boolean;
		q25Compact19?: boolean;
		q25Compact20?: boolean;
		startupUploadBytesPerSec?: number;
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
	/** Without explicit slots, boundedExpertLayerWeights selects `"loop-weighted"` by default. Otherwise Inkling 2 Mini defaults to `"weighted"` below 60% of full residency, `"sync-aware"` from 60% to under 100%, then `"loop-resident"`. */
	boundedExpertPolicy?: BoundedExpertPlacementPolicy;
	/** Optional positive finite per-layer demand weights for `"loop-weighted"` / `"weighted"` slot allocation. */
	boundedExpertLayerWeights?: readonly number[];
	/** Minimum slots reserved per bounded layer (default `Math.max(topK, 32)` for `"loop-resident"`, `16` for weighted). */
	boundedExpertMinSlots?: number;
	/** Max newly loaded experts per bounded prefill wave (default 8). */
	boundedPrefillMaxColdExperts?: number;
	/** Bounded eviction policy. Choose `"hybrid"` (default), `"lru"` or experimental `"expert-history"` (half-life 64, cap 32). */
	boundedEvictionPolicy?: BoundedExpertEvictionPolicy;
	/** Optional visit half-life for bounded `"hybrid"` eviction decay scoring (default `16`, positive finite number). */
	boundedHybridHalfLife?: number;
	/**
	 * Track 6l: When true (default), bounded loads of published Inkling 2 Mini geometry without explicit
	 * `prewarmExperts` seed bounded layers from the built-in frequency-ranked prewarm prior (sorted ascending
	 * for coalesced OPFS reads, and OPFS-only when `progressive` is true). Set `false` or pass explicit
	 * `prewarmExperts: []` to force legacy sequential `0..capacity-1` seeding.
	 */
	boundedDefaultPrewarm?: boolean;
	/**
	 * Optional digest-pinned per-layer fixed expert subset binding (#27947).
	 * Validated strictly against the pack manifest digest and model MoE geometry (`numLayers`,
	 * `expertsPerLayer`, `topK`); selection, remapping, and masked-routing execution are owned by
	 * OSS inference implementations. Left unset for unchanged full-model runs.
	 */
	expertSubset?: FixedExpertSubsetPinInput | null;
	/**
	 * When true, stream `embed.weight` in bounded chunks directly into a GPU Q4 table (zero 883 MiB host buffer). A capped
	 * engine without `boundedIndirectGate` knows every token on the CPU, so it keeps the rows in `PagedCpuEmbedTable` and
	 * quantizes the ones it uses with the same kernel: same values, 248.5 MiB less on the GPU for Inkling 2 Mini.
	 */
	gpuQ4Embed?: boolean;
	/** The engine's GPU expert gate. It can chain tokens on the GPU, so it needs the whole Q4 table there. */
	boundedIndirectGate?: boolean;
	/**
	 * Track 6m: Keep `embedPlacement: "cpu"` rows in a bounded lazy-slab OPFS-backed LRU cache
	 * (default `true` whenever `!progressive` or all `embed.weight` shards are cached in OPFS, unless `gpuQ4Embed` builds its table).
	 * Cuts live 16 GB CPU RSS by ~847-870 MiB and eliminates 883.4 MiB of warm-resume I/O with 0-ULP BF16 parity.
	 * If the cold CPU table cannot be allocated, default to paging. Pass `false` to require the full table.
	 */
	pagedCpuEmbed?: boolean;
	/** Max rows held in `PagedCpuEmbedTable` (default `8192` -> <= 36.9 MiB on Inkling 2 Mini). */
	cpuEmbedMaxCacheRows?: number;
	/**
	 * Opt-in all-layer 19-bit Q25 pair packing (`2,612,736 B/expert`, −4.55% GPU VRAM inside the same fixed
	 * `maxExpertGpuBytes` cap) with on-GPU repacking from existing unmodified Q25 packs (default `false`).
	 */
	compact19Q25?: boolean;
	/**
	 * Opt-in all-layer `compact20` Q25 (`2,489,344 B/expert`, −9.05% GPU VRAM): 20 B/group plus a per-expert-plane
	 * 256-entry f16 scale palette, GPU-repacked from existing Q25 packs. Fails closed if any expert plane has
	 * > 256 unique scales. Mutually exclusive with `compact19Q25` (default `false`).
	 */
	compact20Q25?: boolean;
	/**
	 * Opt-in per-load startup storage-to-device upload rate cap in bytes/sec (positive finite number, e.g. `48 * 1024 * 1024`).
	 * Applies ONLY during initial load until `loadPreQuantizedPackToGpu` resolves: bounds in-flight read chunk size,
	 * drains each GPU submission before sleeping between reads with abortable cancellation and zero extra staging copy,
	 * and disarms automatically before returning so live expert cache misses run unpaced at full speed (#22621).
	 */
	startupUploadBytesPerSec?: number;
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
	if (r.moeFormat !== "q25" && r.moeFormat !== "q3" && r.moeFormat !== "mixed" && r.moeFormat !== "cptc" && r.moeFormat !== "trellis") {
		throw new RangeError(`Unsupported pack runtimeConfig.moeFormat "${String(r.moeFormat)}"`);
	}
	let mixedQ3Layers: number[] | undefined;
	if (r.moeFormat === "mixed") {
		const raw = r.mixedQ3Layers;
		if (!Array.isArray(raw) || raw.length === 0) {
			throw new RangeError('Pack runtimeConfig.moeFormat "mixed" requires a non-empty mixedQ3Layers array');
		}
		mixedQ3Layers = [];
		for (const l of raw) {
			const prev = mixedQ3Layers.length > 0 ? mixedQ3Layers[mixedQ3Layers.length - 1]! : -1;
			if (typeof l !== "number" || !Number.isSafeInteger(l) || l <= prev) {
				throw new RangeError("Pack runtimeConfig.mixedQ3Layers must be strictly ascending non-negative integers");
			}
			mixedQ3Layers.push(l);
		}
	} else if (r.mixedQ3Layers !== undefined) {
		throw new RangeError(`Pack runtimeConfig.mixedQ3Layers is only valid with moeFormat "mixed" (got "${r.moeFormat}")`);
	}
	let cptcConfig: PreQuantizedCptcConfig | undefined;
	if (r.moeFormat === "cptc") {
		const rawCptc = r.cptcConfig;
		if (!rawCptc || typeof rawCptc !== "object" || Array.isArray(rawCptc)) {
			throw new RangeError('Pack runtimeConfig.moeFormat "cptc" requires a cptcConfig object');
		}
		const cr = rawCptc as Record<string, unknown>;
		if (!Array.isArray(cr.lut127)) {
			throw new RangeError("Pack runtimeConfig.cptcConfig.lut127 must be a 127-element number array");
		}
		const w13Snap = snapshotCptcCodec({
			a0: cr.a0 as number,
			a1: cr.a1 as number,
			blockSize: cr.w13BlockSize as 128 | 256,
			scaleGroupSize: cr.w13ScaleGroupSize as 64 | 128 | 256,
			lut127: cr.lut127 as number[],
		});
		const w2Snap = snapshotCptcCodec({
			a0: cr.a0 as number,
			a1: cr.a1 as number,
			blockSize: cr.w2BlockSize as 128 | 256,
			scaleGroupSize: cr.w2ScaleGroupSize as 64 | 128 | 256,
			lut127: cr.lut127 as number[],
		});
		if (cptcLFromCoeffs(w13Snap.a0, w13Snap.a1) <= 12) {
			for (let i = 0; i < w13Snap.lut127.length; i++) {
				if (!(Math.abs(Math.fround(w13Snap.lut127[i]!)) < 65520)) {
					throw new RangeError(`Pack runtimeConfig.cptcConfig.lut127[${i}] must be finite in f16 for L<=12 pair_lut`);
				}
			}
		}
		cptcConfig = {
			a0: w13Snap.a0,
			a1: w13Snap.a1,
			w13BlockSize: w13Snap.blockSize,
			w13ScaleGroupSize: w13Snap.scaleGroupSize,
			w2BlockSize: w2Snap.blockSize,
			w2ScaleGroupSize: w2Snap.scaleGroupSize,
			lut127: [...w13Snap.lut127],
		};
	} else if (r.cptcConfig !== undefined) {
		throw new RangeError(`Pack runtimeConfig.cptcConfig is only valid with moeFormat "cptc" (got "${r.moeFormat}")`);
	}
	let trellisConfig: PreQuantizedTrellisConfig | undefined;
	if (r.moeFormat === "trellis") {
		const rawT = r.trellisConfig as Record<string, unknown> | undefined;
		if (!rawT || typeof rawT !== "object" || Array.isArray(rawT)) {
			throw new RangeError('Pack runtimeConfig.moeFormat "trellis" requires a trellisConfig object');
		}
		if (!Array.isArray(rawT.v4Lut256) || rawT.v4Lut256.length !== 256 || !rawT.v4Lut256.every((v) => typeof v === "number" && Number.isFinite(v))) {
			throw new RangeError("Pack runtimeConfig.trellisConfig.v4Lut256 must have 256 finite entries");
		}
		for (const k of ["v1LutK1", "v1LutK2", "v1LutK3", "v1LutK4"] as const) {
			const arr = rawT[k];
			if (!Array.isArray(arr) || arr.length !== 127 || !arr.every((v) => typeof v === "number" && Number.isFinite(v))) {
				throw new RangeError(`Pack runtimeConfig.trellisConfig.${k} must have 127 finite entries`);
			}
		}
		const pageBytes = rawT.pageBytes === undefined ? TRELLIS_PAGE_BYTES : rawT.pageBytes;
		if (pageBytes !== TRELLIS_PAGE_BYTES) {
			throw new RangeError(`Unsupported pack runtimeConfig.trellisConfig.pageBytes "${String(pageBytes)}" (expected ${TRELLIS_PAGE_BYTES})`);
		}
		const maxPagesPerExpert = rawT.maxPagesPerExpert === undefined ? TRELLIS_MAX_PAGES_PER_EXPERT : rawT.maxPagesPerExpert;
		if (maxPagesPerExpert !== TRELLIS_MAX_PAGES_PER_EXPERT) {
			throw new RangeError(
				`Unsupported pack runtimeConfig.trellisConfig.maxPagesPerExpert "${String(maxPagesPerExpert)}" (expected ${TRELLIS_MAX_PAGES_PER_EXPERT})`,
			);
		}
		const layerTotalPages = rawT.layerTotalPages === undefined ? [] : rawT.layerTotalPages;
		if (!Array.isArray(layerTotalPages) || !layerTotalPages.every((v) => Number.isSafeInteger(v) && (v as number) > 0)) {
			throw new RangeError("Pack runtimeConfig.trellisConfig.layerTotalPages must be an array of positive integers");
		}
		trellisConfig = {
			v4Lut256: [...(rawT.v4Lut256 as number[])],
			v1LutK1: [...(rawT.v1LutK1 as number[])],
			v1LutK2: [...(rawT.v1LutK2 as number[])],
			v1LutK3: [...(rawT.v1LutK3 as number[])],
			v1LutK4: [...(rawT.v1LutK4 as number[])],
			pageBytes,
			maxPagesPerExpert,
			layerTotalPages: [...(layerTotalPages as number[])],
		};
	} else if (r.trellisConfig !== undefined) {
		throw new RangeError(`Pack runtimeConfig.trellisConfig is only valid with moeFormat "trellis" (got "${r.moeFormat}")`);
	}
	if (r.q25Compact20 !== undefined && typeof r.q25Compact20 !== "boolean") {
		throw new RangeError(`Unsupported pack runtimeConfig.q25Compact20 "${String(r.q25Compact20)}"`);
	}
	if (r.q25Compact20 === true && r.moeFormat !== "q25" && r.moeFormat !== "mixed") {
		throw new RangeError(`Pack runtimeConfig.q25Compact20 is only valid when at least one layer uses Q25 (got moeFormat "${r.moeFormat}")`);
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
		...(mixedQ3Layers ? { mixedQ3Layers } : {}),
		...(cptcConfig ? { cptcConfig } : {}),
		...(trellisConfig ? { trellisConfig } : {}),
		...(r.q25Compact20 === true ? { q25Compact20: true } : {}),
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
	const resolvedMixedQ3Layers = resolvedMoeFormat === "mixed" ? runtimeConfig.mixedQ3Layers! : null;
	if (resolvedMixedQ3Layers && resolvedMixedQ3Layers[resolvedMixedQ3Layers.length - 1]! >= cfg.numHiddenLayers) {
		throw new RangeError(`Pack runtimeConfig.mixedQ3Layers must lie within 0..${cfg.numHiddenLayers - 1}`);
	}
	const resolvedCptcCodecs =
		resolvedMoeFormat === "cptc"
			? {
				w13: snapshotCptcCodec({
					a0: runtimeConfig.cptcConfig!.a0,
					a1: runtimeConfig.cptcConfig!.a1,
					blockSize: runtimeConfig.cptcConfig!.w13BlockSize,
					scaleGroupSize: runtimeConfig.cptcConfig!.w13ScaleGroupSize,
					lut127: runtimeConfig.cptcConfig!.lut127,
				}),
				w2: snapshotCptcCodec({
					a0: runtimeConfig.cptcConfig!.a0,
					a1: runtimeConfig.cptcConfig!.a1,
					blockSize: runtimeConfig.cptcConfig!.w2BlockSize,
					scaleGroupSize: runtimeConfig.cptcConfig!.w2ScaleGroupSize,
					lut127: runtimeConfig.cptcConfig!.lut127,
				}),
			}
			: null;
	const prepackedQ25Compact20 = runtimeConfig.q25Compact20 === true;
	if (prepackedQ25Compact20 && resolvedMixedQ3Layers && resolvedMixedQ3Layers.length >= cfg.numHiddenLayers) {
		throw new RangeError("Pack runtimeConfig.q25Compact20 requires at least one Q25 expert layer");
	}
	if (opts.compact19Q25 === true && opts.compact20Q25 === true) {
		throw new RangeError("compact19Q25 and compact20Q25 are mutually exclusive");
	}
	const resolvedTrellisConfig = resolvedMoeFormat === "trellis" ? runtimeConfig.trellisConfig! : null;
	if (
		resolvedTrellisConfig &&
		resolvedTrellisConfig.layerTotalPages.length > 0 &&
		resolvedTrellisConfig.layerTotalPages.length !== cfg.numHiddenLayers
	) {
		throw new RangeError(
			`Pack runtimeConfig.trellisConfig.layerTotalPages length ${resolvedTrellisConfig.layerTotalPages.length} does not match numHiddenLayers ${cfg.numHiddenLayers}`,
		);
	}
	if ((resolvedMoeFormat === "cptc" || resolvedMoeFormat === "trellis") && (opts.compact19Q25 === true || opts.compact20Q25 === true)) {
		throw new RangeError(`compact19Q25 and compact20Q25 cannot be enabled on a moeFormat "${resolvedMoeFormat}" pack`);
	}
	if (prepackedQ25Compact20 && opts.compact19Q25 === true) {
		throw new RangeError("compact19Q25 cannot be enabled on a pre-packed compact20 pack");
	}
	if (prepackedQ25Compact20 && opts.compact20Q25 === false) {
		throw new RangeError("compact20Q25: false cannot be used on a pre-packed compact20 pack");
	}
	const mixedQ3Set = new Set(resolvedMixedQ3Layers ?? []);
	const layerMoeFormat = (layer: number): PreQuantizedMoeFormat =>
		resolvedMoeFormat !== "mixed" ? resolvedMoeFormat : mixedQ3Set.has(layer) ? "q3" : "q25";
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
		which: "w13" | "w2",
	): PreQuantizedExpertMatrixSpec => {
		if (format === "cptc") {
			const codec = which === "w13" ? resolvedCptcCodecs!.w13 : resolvedCptcCodecs!.w2;
			const packedBytes = cptcPackedByteLength(E, rowsPerExpert, cols, codec.blockSize);
			const scalesBytes = cptcScalesByteLength(E, rowsPerExpert, cols, codec.scaleGroupSize);
			if (packedBytes + scalesBytes !== cptcByteLength(E, rowsPerExpert, cols, codec)) {
				throw new RangeError(`CPTC byte accounting mismatch for "${sourceName}"`);
			}
			const packedWords = cols / CPTC_WEIGHTS_PER_U32;
			const scaleWordsPerExp = (rowsPerExpert * cols) / (2 * codec.scaleGroupSize);
			const packed = requireTensor(
				`${sourceName}.cptc_packed`,
				"cptc_k2_packed",
				[E, rowsPerExpert, packedWords],
				packedBytes,
			);
			const scales = requireTensor(
				`${sourceName}.cptc_scales`,
				"cptc_k2_scales",
				[E, scaleWordsPerExp],
				scalesBytes,
			);
			return { sourceName, format, experts: E, rowsPerExpert, cols, planes: [packed, scales] };
		}
		if (format === "q25") {
			const packedWords = (cols / 64) * Q25_WORDS_PER_GROUP;
			if (prepackedQ25Compact20) {
				const packedBytes = q25Compact20PackedByteLength(E, rowsPerExpert, cols);
				const palBytes = q25Compact20PalByteLength(E);
				if (packedBytes + palBytes !== q25Compact20ByteLength(E, rowsPerExpert, cols)) {
					throw new RangeError(`Q25 compact20 byte accounting mismatch for "${sourceName}"`);
				}
				const packed = requireTensor(
					`${sourceName}.q25_c20_packed`,
					"q25_c20_g64_packed",
					[E, rowsPerExpert, packedWords],
					packedBytes,
				);
				const pal = requireTensor(
					`${sourceName}.q25_c20_pal`,
					"q25_c20_g64_pal",
					[E, Q25_COMPACT20_PALETTE_WORDS_PER_EXPERT],
					palBytes,
				);
				return { sourceName, format, experts: E, rowsPerExpert, cols, planes: [packed, pal] };
			}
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

		const layerFormat = layerMoeFormat(i);
		if (layerFormat === "trellis") {
			const metaOff = trellisLayerMetaOffsets(E);
			const meta = requireTensor(`${p}.mlp.experts.trellis_meta`, "trellis_meta", [metaOff.totalWords], metaOff.totalBytes);
			const index = requireTensor(`${p}.mlp.experts.trellis_index`, "trellis_index", [E, 4], E * 4 * 4);
			const blob = byName.get(`${p}.mlp.experts.trellis_blob`);
			if (!blob || blob.encoding !== "trellis_blob" || blob.bytes <= 0) {
				throw new Error(`Missing or mismatched trellis_blob tensor for layer ${i}`);
			}
			matched.add(blob.name);
			const emptyMat: PreQuantizedExpertMatrixSpec = { sourceName: `${p}.mlp.experts`, format: "trellis", experts: E, rowsPerExpert: 0, cols: 0, planes: [] };
			expertsByLayer.push({ layerIdx: i, format: "trellis", w13: emptyMat, w2: emptyMat, trellis: { meta, index, blob } });
		} else {
			const w13 = requireExpert(`${p}.mlp.experts.w13_weight`, layerFormat, 2 * I, H, "w13");
			const w2 = requireExpert(`${p}.mlp.experts.w2_weight`, layerFormat, H, I, "w2");
			expertsByLayer.push({ layerIdx: i, format: layerFormat, w13, w2 });
		}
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
		if (ex.trellis) {
			expertUploadBytes += ex.trellis.meta.bytes + ex.trellis.blob.bytes;
		} else {
			for (const p of ex.w13.planes) expertUploadBytes += p.bytes;
			for (const p of ex.w2.planes) expertUploadBytes += p.bytes;
		}
	}
	const totalUploadBytes = coreUploadBytes + expertUploadBytes;

	return {
		profile: manifest.profile,
		runtimeConfig,
		resolvedDenseFormat,
		resolvedLmHeadFormat,
		resolvedMoeFormat,
		resolvedMixedQ3Layers,
		resolvedCptcCodecs,
		resolvedTrellisConfig,
		prepackedQ25Compact20,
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
	upload?: ((alignedBytes: number) => Promise<void>) | { submit(alignedBytes: number, write: () => void): Promise<void> },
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
	const reader =
		readRange ??
		((o: number, l: number) =>
			signal && pack.readTensorSlice ? pack.readTensorSlice(o, l, { signal }) : pack.readGlobal(o, l, signal ? { signal } : undefined));
	let uploaded = 0;
	while (uploaded < byteLength) {
		signal?.throwIfAborted();
		const take = Math.min(step, byteLength - uploaded);
		const aligned = alignUp4(take);
		if (typeof upload === "function") await upload(aligned);
		signal?.throwIfAborted();
		const chunk = await reader(globalOffset + uploaded, take);
		signal?.throwIfAborted();
		if (chunk.byteLength !== take) {
			throw new Error(`Short pack read at offset ${globalOffset + uploaded}: got ${chunk.byteLength}, expected ${take}`);
		}
		if (upload && typeof upload !== "function") {
			// Fence actual writes after the asynchronous read, which may finish out of order.
			await upload.submit(aligned, () => writeSliceToGpuBuffer(device, dstBuffer, dstOffset + uploaded, chunk));
		} else {
			writeSliceToGpuBuffer(device, dstBuffer, dstOffset + uploaded, chunk);
		}
		uploaded += take;
		onChunk?.(take);
		if (!upload && uploaded < byteLength) {
			await device.queue.onSubmittedWorkDone();
		}
	}
}

/** Runs a few pack uploads at once, so reading one tensor overlaps uploading another. Halves load time on an M5 Max. */
export class PackUploadQueue {
	private readonly running = new Set<Promise<void>>();
	private failure: { error: unknown } | null = null;

	constructor(
		private readonly onFailure?: (error: unknown) => void,
		private readonly maxInFlight = PACK_UPLOAD_CONCURRENCY,
	) {}

	private recordFailure(error: unknown): void {
		if (this.failure) return;
		this.failure = { error };
		try {
			this.onFailure?.(error);
		} catch {
			// Never let a failure hook break settle() or mask the original upload error.
		}
	}

	/** Start `task` once there is room for it. Throws if an earlier task failed. */
	async run(task: () => Promise<void>): Promise<void> {
		const cap = Math.max(1, this.maxInFlight);
		while (this.running.size >= cap && !this.failure) await Promise.race(this.running);
		if (this.failure) throw this.failure.error;
		let started: Promise<void>;
		try {
			started = task();
		} catch (error: unknown) {
			this.recordFailure(error);
			throw error;
		}
		const p: Promise<void> = started
			.catch((error: unknown) => {
				this.recordFailure(error);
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

const STARTUP_PACED_MAX_CHUNK_BYTES = 4 * 1024 * 1024;
const STARTUP_PACED_MIN_CHUNK_BYTES = 64 * 1024;

/**
 * Compute a bounded, 4-byte-aligned startup read chunk size for a target `startupUploadBytesPerSec` rate.
 * Keeps peak in-flight read + GPU write staging <= 4 MiB (~83 ms/read at 48 MiB/s) so cancellation between reads
 * is immediate and macOS/Chromium unified memory does not spike during multi-GB model startup (#22621).
 */
export function computeStartupUploadChunkBytes(
	bytesPerSec: number,
	maxChunkBytes = PACK_UPLOAD_CHUNK_BYTES,
): number {
	if (!Number.isFinite(bytesPerSec) || bytesPerSec <= 0) {
		throw new RangeError(`startupUploadBytesPerSec (${bytesPerSec}) must be a positive finite number`);
	}
	const ceiling = Math.max(4, Math.min(Math.floor(maxChunkBytes / 4) * 4, STARTUP_PACED_MAX_CHUNK_BYTES));
	const floor = Math.min(ceiling, STARTUP_PACED_MIN_CHUNK_BYTES);
	const quarterSecAligned = Math.floor((bytesPerSec / 4) / 4) * 4;
	return Math.max(floor, Math.min(ceiling, quarterSecAligned));
}

export interface StartupByteRateLimiterOptions {
	bytesPerSec: number;
	now?: () => number;
	sleep?: (ms: number, signal?: AbortSignal) => Promise<void>;
}

export interface StartupByteRateLimiterStats {
	active: boolean;
	bytesPerSec: number;
	totalBytes: number;
	totalWaitMs: number;
	waitCalls: number;
}

function abortableSleepMs(ms: number, signal?: AbortSignal): Promise<void> {
	signal?.throwIfAborted();
	const waitMs = Math.max(0, ms);
	if (waitMs <= 0) return Promise.resolve();
	return new Promise<void>((resolve, reject) => {
		let settled = false;
		const onAbort = () => {
			if (settled) return;
			settled = true;
			globalThis.clearTimeout(timer);
			reject(signal?.reason ?? new DOMException("Aborted", "AbortError"));
		};
		const timer = globalThis.setTimeout(() => {
			if (settled) return;
			settled = true;
			signal?.removeEventListener("abort", onAbort);
			resolve();
		}, waitMs);
		if (signal) {
			if (signal.aborted) {
				onAbort();
				return;
			}
			signal.addEventListener("abort", onAbort, { once: true });
		}
	});
}

/**
 * Per-load startup storage-to-device byte-rate limiter (#22621).
 * Sleeps only BETWEEN reads while armed, preserves instant AbortSignal cancellation, adds zero staging copies,
 * and becomes a zero-overhead no-op once `disarm()` is called as the engine becomes ready.
 */
export class StartupByteRateLimiter {
	readonly bytesPerSec: number;
	private readonly nowFn: () => number;
	private readonly sleepFn: (ms: number, signal?: AbortSignal) => Promise<void>;
	private active = true;
	private startMs: number | null = null;
	private totalBytes = 0;
	private totalWaitMs = 0;
	private waitCalls = 0;

	constructor(opts: StartupByteRateLimiterOptions) {
		if (!Number.isFinite(opts.bytesPerSec) || opts.bytesPerSec <= 0) {
			throw new RangeError(`startupUploadBytesPerSec (${opts.bytesPerSec}) must be a positive finite number`);
		}
		this.bytesPerSec = opts.bytesPerSec;
		this.nowFn = opts.now ?? (() => (typeof performance !== "undefined" ? performance.now() : Date.now()));
		this.sleepFn = opts.sleep ?? abortableSleepMs;
	}

	get isActive(): boolean {
		return this.active;
	}

	async waitBeforeRead(signal?: AbortSignal): Promise<void> {
		signal?.throwIfAborted();
		if (!this.active) return;
		const tNow = this.nowFn();
		if (this.startMs === null) {
			this.startMs = tNow;
			return;
		}
		const targetElapsedMs = (this.totalBytes / this.bytesPerSec) * 1000;
		const elapsedMs = Math.max(0, tNow - this.startMs);
		const delayMs = targetElapsedMs - elapsedMs;
		if (delayMs > 0.5) {
			this.waitCalls++;
			await this.sleepFn(delayMs, signal);
			signal?.throwIfAborted();
			this.totalWaitMs += delayMs;
		}
	}

	recordBytes(bytes: number): void {
		if (!this.active || !Number.isFinite(bytes) || bytes <= 0) return;
		if (this.startMs === null) this.startMs = this.nowFn();
		this.totalBytes += bytes;
	}

	disarm(): void {
		this.active = false;
	}

	getStats(): StartupByteRateLimiterStats {
		return {
			active: this.active,
			bytesPerSec: this.bytesPerSec,
			totalBytes: this.totalBytes,
			totalWaitMs: this.totalWaitMs,
			waitCalls: this.waitCalls,
		};
	}
}

/**
 * Serialized double-buffered WebGPU upload pacer.
 * Overlaps OPFS/network reads of chunk N+1 with GPU DMA of chunk N while strictly bounding
 * un-completed `device.queue.writeBuffer` bytes to `<= 2 * batchLimit` (32 MiB) and preventing
 * concurrent duplicate `onSubmittedWorkDone()` fence races.
 * When `singleBuffered` is enabled during paced startup (#22621), drains each chunk's GPU work
 * immediately before returning so Chromium/Dawn reclaims staging memory before the next read.
 */
class GpuUploadPacer {
	private active = false;
	private readonly waiters: Array<() => void> = [];
	private readonly idleWaiters: Array<() => void> = [];
	private batchBytesQueued = 0;
	private prevFence: Promise<void> | null = null;
	private singleBuffered: boolean;

	constructor(
		private readonly device: GPUDevice,
		private readonly batchLimit = PACK_UPLOAD_CHUNK_BYTES,
		singleBuffered = false,
	) {
		this.singleBuffered = singleBuffered;
	}

	setSingleBuffered(enabled: boolean): void {
		this.singleBuffered = enabled;
	}

	private acquireSlot(signal?: AbortSignal): Promise<void> | void {
		signal?.throwIfAborted();
		if (!this.active) {
			this.active = true;
			return;
		}
		return new Promise<void>((resolve, reject) => {
			let settled = false;
			const cleanup = () => {
				signal?.removeEventListener("abort", onAbort);
			};
			const grant = () => {
				if (settled) return;
				settled = true;
				cleanup();
				resolve();
			};
			const onAbort = () => {
				if (settled) return;
				settled = true;
				const idx = this.waiters.indexOf(grant);
				if (idx >= 0) this.waiters.splice(idx, 1);
				cleanup();
				reject(signal!.reason);
			};
			this.waiters.push(grant);
			signal?.addEventListener("abort", onAbort, { once: true });
		});
	}

	private releaseSlot(): void {
		const next = this.waiters.shift();
		if (next) {
			next();
			return;
		}
		this.active = false;
		while (this.idleWaiters.length > 0) this.idleWaiters.shift()!();
	}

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
	async submit(alignedBytes: number, writeFn: () => void, signal?: AbortSignal): Promise<void> {
		// Always suspend one microtask so same-turn cancellation rejects before running writeFn.
		await this.acquireSlot(signal);
		try {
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
			if (this.singleBuffered) {
				const next = this.device.queue.onSubmittedWorkDone();
				next.catch(() => {});
				this.prevFence = next;
				this.batchBytesQueued = 0;
				await GpuUploadPacer.awaitFence(next, signal);
				if (this.prevFence === next) this.prevFence = null;
			} else if (this.batchBytesQueued >= this.batchLimit) {
				await this.flushBatch(signal);
			}
		} finally {
			this.releaseSlot();
		}
	}

	/** Wait for all active and non-aborted queued submissions to exit before destroying buffers. */
	async settle(): Promise<void> {
		while (this.active) {
			await new Promise<void>((resolve) => {
				this.idleWaiters.push(resolve);
			});
		}
	}

	/** Wait for every queued submission AND GPU completion. */
	async finish(signal?: AbortSignal): Promise<void> {
		await this.acquireSlot(signal);
		try {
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
		} finally {
			this.releaseSlot();
		}
	}
}

/**
 * Run `count` indexed items across up to `concurrency` workers, aborting `failAbort`
 * synchronously on the first error (async rejection or synchronous throw) so sibling
 * workers stop without dispatching extra I/O and all started tasks settle cleanly.
 */
async function runFailFastPool(
	count: number,
	concurrency: number,
	outerSignal: AbortSignal | undefined,
	runItem: (index: number, signal: AbortSignal) => Promise<void>,
): Promise<void> {
	if (count <= 0) return;
	outerSignal?.throwIfAborted();
	const failAbort = new AbortController();
	const signal = outerSignal ? AbortSignal.any([outerSignal, failAbort.signal]) : failAbort.signal;
	const firstError: { has: boolean; error: unknown } = { has: false, error: undefined };
	let cursor = 0;
	const worker = async () => {
		try {
			while (!signal.aborted) {
				const idx = cursor++;
				if (idx >= count) return;
				await runItem(idx, signal);
			}
		} catch (err) {
			if (!firstError.has) {
				firstError.has = true;
				firstError.error = err;
			}
			if (!failAbort.signal.aborted) failAbort.abort(firstError.error);
		}
	};
	const workers = Array.from({ length: Math.min(Math.max(1, concurrency), count) }, worker);
	await Promise.allSettled(workers);
	if (firstError.has) throw firstError.error;
	signal.throwIfAborted();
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
	const eviction = resolveBoundedEvictionPolicy({
		evictionPolicy: opts.boundedEvictionPolicy,
		hybridHalfLife: opts.boundedHybridHalfLife,
	});
	if (
		opts.startupUploadBytesPerSec !== undefined &&
		(!Number.isFinite(opts.startupUploadBytesPerSec) || opts.startupUploadBytesPerSec <= 0)
	) {
		throw new RangeError(
			`startupUploadBytesPerSec (${opts.startupUploadBytesPerSec}) must be a positive finite number`,
		);
	}
	const startupLimiter =
		opts.startupUploadBytesPerSec !== undefined
			? new StartupByteRateLimiter({ bytesPerSec: opts.startupUploadBytesPerSec })
			: null;
	const startupChunkBytes =
		opts.startupUploadBytesPerSec !== undefined
			? computeStartupUploadChunkBytes(opts.startupUploadBytesPerSec, PACK_UPLOAD_CHUNK_BYTES)
			: PACK_UPLOAD_CHUNK_BYTES;
	const configBytes = await pack.readObject("config", { signal: opts.signal });
	opts.signal?.throwIfAborted();
	const configJson = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(configBytes));
	const cfg = parseInklingRealConfig(configJson);
	if (opts.expertSubset !== undefined && opts.expertSubset !== null) {
		const verifiedSubset = await verifyFixedExpertSubsetPin(opts.expertSubset, {
			expectedModelId: pack.manifest.modelId,
			expectedProfileId: pack.manifest.profile,
			expectedBaseManifestSha256: pack.manifestSha256,
			geometry: {
				numLayers: cfg.numHiddenLayers,
				expertsPerLayer: cfg.nRoutedExperts,
				topK: cfg.numExpertsPerTok,
			},
		});
		if (opts.boundedExpertSlotsByLayer !== undefined) {
			const expectedCounts = verifiedSubset.identity.per_layer_counts;
			if (
				opts.boundedExpertSlotsByLayer.length !== expectedCounts.length ||
				opts.boundedExpertSlotsByLayer.some((c, i) => c !== expectedCounts[i])
			) {
				throw new RangeError(
					`boundedExpertSlotsByLayer is incompatible with fixed expert subset per-layer counts (${expectedCounts.join(",")})`,
				);
			}
		}
		throw new Error(
			`Fixed expert subset ${verifiedSubset.identity.run_identity_key} validated (${verifiedSubset.identity.total_experts} experts across ${verifiedSubset.identity.layer_count} layers), ` +
				`but OSS selection/remapping and masked-routing execution are not yet implemented in this InklingRealEngine build; refusing to silently run full-model weights under a subset identity.`,
		);
	}
	const plan = parsePreQuantizedPackPlan(pack.manifest, cfg, opts);
	const progressive = opts.progressive === true;
	const shardBytes = pack.manifest.shardBytes;

	// Fail-closed bounded expert slot plan BEFORE allocating any GPU buffers.
	let boundedSlotPlan: BoundedExpertSlotPlan | null = null;
	if (opts.compact19Q25 === true && opts.compact20Q25 === true) {
		throw new RangeError("compact19Q25 and compact20Q25 are mutually exclusive");
	}
	if (plan.prepackedQ25Compact20 && opts.compact19Q25 === true) {
		throw new RangeError("compact19Q25 cannot be enabled on a pre-packed compact20 pack");
	}
	if (plan.prepackedQ25Compact20 && opts.compact20Q25 === false) {
		throw new RangeError("compact20Q25: false cannot be used on a pre-packed compact20 pack");
	}
	const compactQ25: "c19" | "c20" | null =
		plan.prepackedQ25Compact20 || !plan.expertsByLayer.some((l) => l.format === "q25")
			? null
			: opts.compact20Q25 === true
				? "c20"
				: opts.compact19Q25 === true
					? "c19"
					: null;
	const resolvedQ25Compact20 = plan.prepackedQ25Compact20 || compactQ25 === "c20";
	const useCompactQ25 = compactQ25 !== null;
	// GPU bytes per expert for the scale plane: compact19 keeps a half-size ScHi, compact20 a fixed 512 B palette.
	const compactScaleExpertBytes = (rawScaleExpertBytes: number): number =>
		compactQ25 === "c20" ? Q25_COMPACT20_PALETTE_BYTES_PER_EXPERT : rawScaleExpertBytes / 2;
	let maxCompactW13P = 0;
	let maxCompactW13S = 0;
	let maxCompactW2P = 0;
	let maxCompactW2S = 0;
	let maxCompactRawExpertBytes = 0;
	if (useCompactQ25) {
		const E = cfg.nRoutedExperts;
		for (const layerSpec of plan.expertsByLayer) {
			if (layerSpec.format !== "q25") continue;
			if (layerSpec.w13.planes.length !== 2 || layerSpec.w2.planes.length !== 2) {
				throw new RangeError(`Layer ${layerSpec.layerIdx} Q25 ${compactQ25} requires 2 planes per expert matrix`);
			}
			const checkMat = (label: string, planes: readonly PreQuantizedPackTensor[]): [number, number] => {
				const pBytes = planes[0]!.bytes;
				const sBytes = planes[1]!.bytes;
				if (pBytes % E !== 0 || sBytes % E !== 0) {
					throw new RangeError(`Layer ${layerSpec.layerIdx} ${label} Q25 planes not divisible by expertsPerLayer (${E})`);
				}
				const pe = pBytes / E;
				const se = sBytes / E;
				if (pe % (Q25_COMPACT19_PACKED_BYTES_PER_GROUP * 4) !== 0 || se % 8 !== 0 || se !== (pe / Q25_COMPACT19_PACKED_BYTES_PER_GROUP) * 2) {
					throw new RangeError(
						`Layer ${layerSpec.layerIdx} ${label} Q25 per-expert sizes (${pe} B packed, ${se} B scales) incompatible with ${compactQ25}`,
					);
				}
				return [pe, se];
			};
			const [w13p, w13s] = checkMat("w13", layerSpec.w13.planes);
			const [w2p, w2s] = checkMat("w2", layerSpec.w2.planes);
			if (w13p > maxCompactW13P) maxCompactW13P = w13p;
			if (w13s > maxCompactW13S) maxCompactW13S = w13s;
			if (w2p > maxCompactW2P) maxCompactW2P = w2p;
			if (w2s > maxCompactW2S) maxCompactW2S = w2s;
			const rawSum = w13p + w13s + w2p + w2s;
			if (rawSum > maxCompactRawExpertBytes) maxCompactRawExpertBytes = rawSum;
		}
	}

	const rawBytesPerExpertByLayer = plan.expertsByLayer.map((layerSpec) => {
		const E = cfg.nRoutedExperts;
		let sum = 0;
		for (const plane of [...layerSpec.w13.planes, ...layerSpec.w2.planes]) {
			sum += plane.bytes / E;
		}
		return sum;
	});

	if (plan.resolvedMoeFormat === "trellis") {
		if (opts.boundedExpertSlotsByLayer !== undefined) {
			throw new RangeError('boundedExpertSlotsByLayer is not supported for moeFormat "trellis" (use maxExpertGpuBytes)');
		}
		if (opts.expertSubset !== undefined && opts.expertSubset !== null) {
			throw new RangeError('expertSubset is not supported for moeFormat "trellis"');
		}
		if (opts.maxExpertGpuBytes !== undefined && (Number.isNaN(opts.maxExpertGpuBytes) || opts.maxExpertGpuBytes <= 0)) {
			throw new RangeError(`Expected positive maxExpertGpuBytes, got ${opts.maxExpertGpuBytes}`);
		}
	} else if (opts.maxExpertGpuBytes !== undefined || opts.boundedExpertSlotsByLayer !== undefined) {
		const E = cfg.nRoutedExperts;
		const bytesPerExpertByLayer = plan.expertsByLayer.map((layerSpec) => {
			let sum = 0;
			const isCompact = useCompactQ25 && layerSpec.format === "q25";
			for (const mat of [layerSpec.w13, layerSpec.w2]) {
				for (let pIdx = 0; pIdx < mat.planes.length; pIdx++) {
					const plane = mat.planes[pIdx]!;
					if (plane.bytes % E !== 0) {
						throw new RangeError(
							`Layer ${layerSpec.layerIdx} plane "${plane.name}" (${plane.bytes} B) is not divisible by expertsPerLayer (${E})`,
						);
					}
					const rawExpertBytes = plane.bytes / E;
					const gpuExpertBytes = isCompact && pIdx === 1 ? compactScaleExpertBytes(rawExpertBytes) : rawExpertBytes;
					if (gpuExpertBytes % 4 !== 0) {
						throw new RangeError(
							`Layer ${layerSpec.layerIdx} plane "${plane.name}" per-expert size (${gpuExpertBytes} B) must be 4-byte aligned`,
						);
					}
					sum += gpuExpertBytes;
				}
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
	const checkedStorageSize = (byteLength: number): number => {
		const size = Math.max(4, alignUp4(byteLength));
		if (size > maxBufferBytes) {
			throw new RangeError(`Packed GPU tensor (${size} B) exceeds maxBufferBytes (${maxBufferBytes} B)`);
		}
		return size;
	};
	// Each LM head plane needs one binding. Reject before progressive hydration.
	for (const bytes of plan.unembed.uploadBytes) checkedStorageSize(bytes);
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

	let bulkReader: PackBulkReader | null = null;
	const closeBulkReader = () => {
		if (!bulkReader) return;
		const r = bulkReader;
		bulkReader = null;
		r.close();
	};
	const rawRead = (offset: number, length: number, signal?: AbortSignal): Promise<Uint8Array> =>
		bulkReader
			? bulkReader.readTensorSlice(offset, length, { signal })
			: pack.readTensorSlice
				? pack.readTensorSlice(offset, length, { signal })
				: pack.readGlobal(offset, length, signal ? { signal } : undefined);

	// Track 6m/6o: choose between streaming GPU Q4 embed (zero 883 MiB host buffer) and lazy-slab OPFS LRU CPU embed.
	// Validated fail-closed BEFORE allocating any GPU buffers.
	const embedIsLocal = rangeFullyCached(plan.embedTensor.globalOffset, plan.embedTensor.bytes);
	const useGpuQ4Embed = plan.resolvedEmbedPlacement === "cpu" && opts.gpuQ4Embed === true;
	const isTrellisBoundedHint =
		plan.resolvedMoeFormat === "trellis" &&
		opts.maxExpertGpuBytes !== undefined &&
		Number.isFinite(opts.maxExpertGpuBytes) &&
		opts.maxExpertGpuBytes > 0 &&
		opts.maxExpertGpuBytes < plan.expertUploadBytes;
	// Without a per-shard check, only a complete pack guarantees local row reads during a reply.
	const useQ4RowsOnDemand =
		useGpuQ4Embed &&
		(boundedSlotPlan?.isBounded === true || isTrellisBoundedHint) &&
		opts.boundedIndirectGate !== true &&
		opts.pagedCpuEmbed !== false &&
		embedIsLocal &&
		(!!pack.isShardCached || pack.getCacheState?.().complete === true);
	const useStreamedGpuQ4Embed = useGpuQ4Embed && !useQ4RowsOnDemand;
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
			: isTrellisBoundedHint
				? effectiveCoreUploadBytes + Math.min(plan.expertUploadBytes, opts.maxExpertGpuBytes!)
				: effectiveCoreUploadBytes + plan.expertUploadBytes;
	let boundedBgFillHandle: BackgroundFillHandle | null = null;
	let finishIdentityLayers: (() => Promise<void>) | undefined;
	let boundedBgPausedCount = 0;
	let boundedCtrl: BoundedExpertController | null = null;
	let progressiveCtrl: ProgressiveExpertController | null = null;
	let initCompactRepacker: Q25CompactRepacker | null = null;
	let runtimeCompactRepacker: Q25CompactRepacker | null = null;
	const newCompactRepacker = (maxBatch: number): Q25CompactRepacker =>
		new (compactQ25 === "c20" ? Q25Compact20Repacker : Q25Compact19Repacker)(
			device,
			maxCompactW13P,
			maxCompactW13S,
			maxCompactW2P,
			maxCompactW2S,
			maxBatch,
		);
	const destroyInitCompactRepacker = () => {
		const r = initCompactRepacker;
		initCompactRepacker = null;
		r?.destroy();
	};
	const destroyRuntimeCompactRepacker = () => {
		const r = runtimeCompactRepacker;
		runtimeCompactRepacker = null;
		r?.destroy();
	};
	const getInitCompactRepacker = (): Q25CompactRepacker => {
		if (!initCompactRepacker) {
			// Size startup batches by the raw reads. The repacker needs at least one complete expert.
			const maxBatch = Math.max(1, Math.min(4, Math.floor(startupChunkBytes / Math.max(1, maxCompactRawExpertBytes))));
			initCompactRepacker = newCompactRepacker(maxBatch);
		}
		return initCompactRepacker;
	};
	const getRuntimeCompactRepacker = (): Q25CompactRepacker => {
		runtimeCompactRepacker ??= newCompactRepacker(1);
		return runtimeCompactRepacker;
	};
	let coreHydrateQuotaExceeded = false;
	const onForegroundReadStart = () => {
		if (boundedSlotPlan?.isBounded || boundedCtrl?.plan.isBounded) {
			if (boundedBgPausedCount === 0) boundedBgFillHandle?.pause();
			boundedBgPausedCount++;
		} else {
			progressiveCtrl?.pauseBackground();
		}
	};
	const onForegroundReadEnd = () => {
		if (boundedSlotPlan?.isBounded || boundedCtrl?.plan.isBounded) {
			boundedBgPausedCount = Math.max(0, boundedBgPausedCount - 1);
			if (boundedBgPausedCount === 0) boundedBgFillHandle?.resume();
		} else {
			progressiveCtrl?.resumeBackground();
		}
	};
	const createPagedCpuEmbed = () => {
		const embedOffset = plan.embedTensor.globalOffset;
		const rowBytes = cfg.hiddenSize * 2;
		let embedBulkReader: PackBulkReader | null = null;
		let embedStopped = false;
		const closeEmbedBulkReader = () => {
			embedStopped = true;
			if (!embedBulkReader) return;
			const r = embedBulkReader;
			embedBulkReader = null;
			r.close();
		};
		const getEmbedBulkReader = (): PackBulkReader | null => {
			if (bulkReader) return bulkReader;
			if (embedStopped) return null;
			if (!embedBulkReader && pack.openBulkReader) {
				embedBulkReader = pack.openBulkReader({
					maxWorkers: PACK_UPLOAD_CONCURRENCY,
					maxOpenHandles: BOUNDED_BULK_READER_MAX_HANDLES,
					idleCloseMs: BOUNDED_BULK_READER_IDLE_MS,
				});
			}
			return embedBulkReader;
		};
		const hasEmbedBulkReader = typeof pack.openBulkReader === "function";
		return new PagedCpuEmbedTable(
			{
				vocabSize: cfg.vocabSize,
				hiddenSize: cfg.hiddenSize,
				dtype: "bf16",
				maxCacheRows: opts.cpuEmbedMaxCacheRows,
				maxBatchTokens: 32,
				isRowCached: (tokenId) => rangeFullyCached(embedOffset + tokenId * rowBytes, rowBytes),
				...(hasEmbedBulkReader ? { batchReadMinRuns: 2 } : {}),
				readRanges:
					hasEmbedBulkReader || pack.readTensorSlices
						? (ranges, signal) => {
								signal?.throwIfAborted();
								const slices = ranges.map((r) => ({ globalOffset: embedOffset + r.byteOffset, length: r.byteLength }));
								const anyCached = !pack.isShardCached || slices.some((sl) => rangeFullyCached(sl.globalOffset, sl.length));
								const reader = anyCached ? getEmbedBulkReader() : null;
								if (reader?.readTensorSlices) {
									return reader.readTensorSlices(slices, signal ? { signal } : undefined);
								}
								if (pack.readTensorSlices) {
									return pack.readTensorSlices(slices, signal ? { signal } : undefined);
								}
								const out = new Array<Uint8Array>(slices.length);
								return runFailFastPool(slices.length, slices.length, signal, (idx, sliceSignal) => {
									const sl = slices[idx]!;
									const readP = reader
										? reader.readTensorSlice(sl.globalOffset, sl.length, { signal: sliceSignal })
										: rawRead(sl.globalOffset, sl.length, sliceSignal);
									return readP.then((buf) => {
										sliceSignal.throwIfAborted();
										out[idx] = buf;
									});
								}).then(() => out);
							}
						: undefined,
				onForegroundReadStart,
				onForegroundReadEnd,
				onDestroy: closeEmbedBulkReader,
			},
			(byteOffset, byteLength, signal) => {
				const absOffset = embedOffset + byteOffset;
				if (!pack.isShardCached || rangeFullyCached(absOffset, byteLength)) {
					const reader = getEmbedBulkReader();
					if (reader) return reader.readTensorSlice(absOffset, byteLength, signal ? { signal } : undefined);
				}
				return rawRead(absOffset, byteLength, signal);
			},
		);
	};
	let pagedCpuEmbed = usePagedCpuEmbed ? createPagedCpuEmbed() : null;
	let loadedBytes = 0;
	let hydratedCoreBytes = 0;
	let uploadedCoreBytes = 0;
	const uploads = new PackUploadQueue((error) => loadAbort.abort(error), startupLimiter ? 1 : PACK_UPLOAD_CONCURRENCY);
	const pacer = new GpuUploadPacer(device, startupLimiter ? startupChunkBytes : PACK_UPLOAD_CHUNK_BYTES, Boolean(startupLimiter));

	const streamRangePaced = async (
		globalOffset: number,
		byteLength: number,
		dstBuffer: GPUBuffer,
		dstOffset: number,
		chunkBytes = startupLimiter ? startupChunkBytes : PACK_UPLOAD_CHUNK_BYTES,
		onChunk?: (deltaBytes: number) => void,
		signal: AbortSignal = loadSignal,
	): Promise<void> => {
		if (byteLength === 0) return;
		const effectiveChunk = startupLimiter?.isActive ? Math.min(chunkBytes, startupChunkBytes) : chunkBytes;
		const step = Math.max(256, Math.floor(effectiveChunk / 4) * 4);
		let uploaded = 0;
		while (uploaded < byteLength) {
			signal.throwIfAborted();
			if (startupLimiter?.isActive) await startupLimiter.waitBeforeRead(signal);
			const take = Math.min(step, byteLength - uploaded);
			const chunk = await rawRead(globalOffset + uploaded, take, signal);
			try {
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
			} finally {
				bulkReader?.recycleBatch?.([chunk]);
			}
			startupLimiter?.recordBytes(take);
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
		const buf = device.createBuffer({
			size: checkedStorageSize(byteLength),
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
		});
		preQuantOwned.push(buf);
		return buf;
	};

	try {
		bulkReader =
			pack.openBulkReader?.({
				maxWorkers: startupLimiter ? 1 : PACK_UPLOAD_CONCURRENCY,
				maxOpenHandles: BOUNDED_BULK_READER_MAX_HANDLES,
				maxSpareBytes: 64 * 1024 * 1024,
				maxRecycleBufferBytes: PACK_UPLOAD_CHUNK_BYTES,
			}) ?? null;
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
					if (layerSpec.trellis) {
						addRangeShards(expertShards, layerSpec.trellis.blob.globalOffset, layerSpec.trellis.blob.bytes);
					}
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
							concurrency: 8,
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
		// coalesce contiguous tasks without mixing cached & uncached shards
		// (<= 16 MiB for local OPFS windows at 4-way concurrency; <= 8 MiB for network Range windows at
		// 6-way concurrency), and double-buffer GPU writes through `pacer`.
		const CORE_CACHED_WINDOW_MAX_BYTES = startupLimiter ? startupChunkBytes : PACK_UPLOAD_CHUNK_BYTES;
		const CORE_NETWORK_WINDOW_MAX_BYTES = startupLimiter ? Math.min(startupChunkBytes, 8 * 1024 * 1024) : 8 * 1024 * 1024;
		const CORE_CACHED_CONCURRENCY = startupLimiter ? 1 : PACK_UPLOAD_CONCURRENCY;
		const CORE_NETWORK_CONCURRENCY = startupLimiter ? 1 : 6;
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
					let owned: Uint8Array;
					try {
						owned = new Uint8Array(first.length);
					} catch (error) {
						// The default cold BF16 table needs one contiguous 883 MiB allocation on Inkling 2 Mini.
						if (
							!(error instanceof RangeError) || !progressive || opts.pagedCpuEmbed !== undefined ||
							first.dstBuf || first.cpuName !== "model.llm.embed.weight"
						) throw error;
						pagedCpuEmbed = createPagedCpuEmbed();
						// Keep the original boot progress scale. The table is now served on demand.
						bump("Paging CPU embedding", first.length);
						idx++;
						continue;
					}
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

			// Padding between tensors has no digest. Even a cached read can fall back to a network
			// range if the file disappears, so only join tasks without a gap.
			const winStart = first.offset;
			let winEnd = winStart + first.length;
			let endIdx = idx + 1;
			while (endIdx < coreTasks.length) {
				const next = coreTasks[endIdx]!;
				if (next.length > winMax) break;
				if (isRangeLocal(next.offset, next.length) !== firstLocal) break;
				const candEnd = Math.max(winEnd, next.offset + next.length);
				if (next.offset > winEnd || candEnd - winStart > winMax) {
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

		const runWindowPool = (windows: CoreReadWindow[], maxConcurrency: number): Promise<void> =>
			runFailFastPool(windows.length, maxConcurrency, loadSignal, async (pos, workerSignal) => {
				const win = windows[pos]!;
				const expected = win.end - win.start;
				if (startupLimiter?.isActive) await startupLimiter.waitBeforeRead(workerSignal);
				const data =
					bulkReader?.readTensorSlices && isRangeLocal(win.start, expected)
						? (await bulkReader.readTensorSlices([{ globalOffset: win.start, length: expected }], { signal: workerSignal }))[0]!
						: await rawRead(win.start, expected, workerSignal);
				try {
					workerSignal.throwIfAborted();
					if (data.byteLength !== expected) {
						throw new Error(`Short core pack read at offset ${win.start}: got ${data.byteLength}, expected ${expected}`);
					}
					await win.apply(data, workerSignal);
				} finally {
					bulkReader?.recycleBatch?.([data]);
				}
				startupLimiter?.recordBytes(expected);
			});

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
			const rawEmbedRows = embedNowLocal
				? (start: number, count: number) => rawRead(embedOffset + start * rowBytes, count * rowBytes, loadSignal)
				: createChunkAlignedEmbedRowReader(rawRead, embedOffset, plan.embedTensor.bytes, rowBytes, hashChunkBytes, loadSignal);
			const readEmbedRows = startupLimiter
				? async (start: number, count: number): Promise<Uint8Array> => {
						if (startupLimiter.isActive) await startupLimiter.waitBeforeRead(loadSignal);
						const data = await rawEmbedRows(start, count);
						startupLimiter.recordBytes(count * rowBytes);
						return data;
					}
				: rawEmbedRows;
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
		const compactTargetsByLayer: Array<Q25CompactRepackTargets | null> = new Array(cfg.numHiddenLayers).fill(null);
		const registerCompactTarget = (
			layerIdx: number,
			layerSpec: PreQuantizedLayerExpertsSpec,
			w13Packed: GPUBuffer,
			w13ScHi: GPUBuffer,
			w2Packed: GPUBuffer,
			w2ScHi: GPUBuffer,
		) => {
			const E = cfg.nRoutedExperts;
			// The scale-side buffer is ScHi for compact19 and Pal for compact20; one object serves both repackers.
			compactTargetsByLayer[layerIdx] = {
				w13Packed,
				w13ScHi,
				w13Pal: w13ScHi,
				w2Packed,
				w2ScHi,
				w2Pal: w2ScHi,
				rawExpertBytes: [
					layerSpec.w13.planes[0]!.bytes / E,
					layerSpec.w13.planes[1]!.bytes / E,
					layerSpec.w2.planes[0]!.bytes / E,
					layerSpec.w2.planes[1]!.bytes / E,
				],
			};
		};
		// compact20 runtime misses: the GPU repack clamps palette overflow, so check each expert's scale planes on
		// the CPU before any GPU write (init loads use the GPU overflow counter instead). Each expert passes once.
		const compact20Checked = compactQ25 === "c20" ? new Uint8Array(cfg.numHiddenLayers * cfg.nRoutedExperts) : null;
		const checkCompact20Experts = (layerIdx: number, startExpert: number, count: number, chunks: readonly Uint8Array[]) => {
			const target = compactTargetsByLayer[layerIdx];
			if (!compact20Checked || !target) return;
			const [, w13S, , w2S] = target.rawExpertBytes;
			for (let i = 0; i < count; i++) {
				const key = layerIdx * cfg.nRoutedExperts + startExpert + i;
				if (compact20Checked[key]) continue;
				assertCompact20ScalePlaneValid(chunks[1]!, i * w13S, w13S, `L${layerIdx} E${startExpert + i} w13`);
				assertCompact20ScalePlaneValid(chunks[3]!, i * w2S, w2S, `L${layerIdx} E${startExpert + i} w2`);
				compact20Checked[key] = 1;
			}
		};

		if (plan.resolvedMoeFormat === "trellis") {
			const numLayers = cfg.numHiddenLayers;
			const E = cfg.nRoutedExperts;
			const layerMetaBufs: GPUBuffer[] = [];
			const layerIndexWords: Uint32Array[] = [];
			const layerTotalPages: number[] = [];
			const layerMaxExpertPages: number[] = [];

			const layerHasRareFormats: boolean[] = [];
			const layerHasRareGu: boolean[] = [];
			const layerHasRareDn: boolean[] = [];
			const layerRareGuMask: Uint32Array[] = [];
			const layerRareDnMask: Uint32Array[] = [];
			for (const layerSpec of plan.expertsByLayer) {
				const tr = layerSpec.trellis!;
				const metaBytes = await rawRead(tr.meta.globalOffset, tr.meta.bytes, loadSignal);
				loadSignal.throwIfAborted();
				if (metaBytes.byteLength !== tr.meta.bytes) {
					throw new Error(`Short trellis_meta read L${layerSpec.layerIdx}: got ${metaBytes.byteLength}, expected ${tr.meta.bytes}`);
				}
				// Validate descriptor kinds/bits and detect rare formats (`NVFP4` or `V1 bits != 2,3`) before GPU upload.
				const descView = new DataView(metaBytes.buffer, metaBytes.byteOffset, E * 3 * 32);
				let hasRareGu = false;
				let hasRareDn = false;
				const rareGuMask = new Uint32Array((E + 31) >>> 5);
				const rareDnMask = new Uint32Array((E + 31) >>> 5);
				for (let mi = 0; mi < E * 3; mi++) {
					const kind = descView.getUint32(mi * 32, true);
					const bits = descView.getUint32(mi * 32 + 4, true);
					let isRare = false;
					if (kind === 0) {
						if (bits < 1 || bits > 15) {
							throw new RangeError(`Trellis meta L${layerSpec.layerIdx} m=${mi}: unsupported VHASH bits=${bits}`);
						}
					} else if (kind === 1) {
						if (bits < 1 || bits > 4) {
							throw new RangeError(`Trellis meta L${layerSpec.layerIdx} m=${mi}: unsupported V1_HASH bits=${bits}`);
						}
						if (bits !== 2 && bits !== 3) isRare = true;
					} else if (kind === 2) {
						isRare = true;
					} else {
						throw new RangeError(`Trellis meta L${layerSpec.layerIdx} m=${mi}: unsupported format kind=${kind}`);
					}
					if (isRare) {
						const exIdx = (mi / 3) | 0;
						if (mi % 3 === 2) {
							hasRareDn = true;
							rareDnMask[exIdx >>> 5]! |= 1 << (exIdx & 31);
						} else {
							hasRareGu = true;
							rareGuMask[exIdx >>> 5]! |= 1 << (exIdx & 31);
						}
					}
				}
				const metaBuf = mkStorage(tr.meta.bytes);
				writeSliceToGpuBuffer(device, metaBuf, 0, metaBytes);
				layerMetaBufs.push(metaBuf);
				layerHasRareFormats.push(hasRareGu || hasRareDn);
				layerHasRareGu.push(hasRareGu);
				layerHasRareDn.push(hasRareDn);
				layerRareGuMask.push(rareGuMask);
				layerRareDnMask.push(rareDnMask);
				bump(`Loading layer ${layerSpec.layerIdx + 1}/${numLayers} trellis meta`, tr.meta.bytes);

				const idxRaw = await rawRead(tr.index.globalOffset, tr.index.bytes, loadSignal);
				loadSignal.throwIfAborted();
				if (idxRaw.byteLength !== tr.index.bytes) {
					throw new Error(`Short trellis_index read L${layerSpec.layerIdx}: got ${idxRaw.byteLength}, expected ${tr.index.bytes}`);
				}
				const idxCopy = new Uint8Array(idxRaw.byteLength);
				idxCopy.set(idxRaw);
				const idxU32 = new Uint32Array(idxCopy.buffer);
				layerIndexWords.push(idxU32);
				let totP = 0;
				let maxP = 1;
				for (let e = 0; e < E; e++) {
					const off = idxU32[e * 4 + 0]!;
					const codeBytes = idxU32[e * 4 + 1]!;
					const np = idxU32[e * 4 + 2]!;
					const expectedPages = Math.ceil(codeBytes / TRELLIS_PAGE_BYTES);
					if (codeBytes === 0 || off + codeBytes > tr.blob.bytes) {
						throw new RangeError(
							`Trellis index L${layerSpec.layerIdx} e=${e} range [${off}, ${off + codeBytes}) exceeds blob size ${tr.blob.bytes}`,
						);
					}
					if (np < 1 || np > TRELLIS_MAX_PAGES_PER_EXPERT || np !== expectedPages) {
						throw new RangeError(
							`Trellis index L${layerSpec.layerIdx} e=${e} page count ${np} invalid for ${codeBytes} B (expected ${expectedPages})`,
						);
					}
					totP += np;
					if (np > maxP) maxP = np;
				}
				layerTotalPages.push(totP);
				layerMaxExpertPages.push(maxP);
			}

			const trellisPagePlan = planTrellisLayerPages({
				numLayers,
				expertsPerLayer: E,
				topK: cfg.numExpertsPerTok,
				layerTotalPages,
				layerMaxExpertPages,
				maxExpertGpuBytes: opts.maxExpertGpuBytes ?? Number.POSITIVE_INFINITY,
				maxBufferSize: maxBufferBytes,
				layerWeights: opts.boundedExpertLayerWeights,
			});

			let trellisBulkReader: PackBulkReader | null = null;
			let trellisStopped = false;
			const closeTrellisBulkReader = () => {
				trellisStopped = true;
				if (!trellisBulkReader) return;
				const r = trellisBulkReader;
				trellisBulkReader = null;
				r.close();
			};
			const getTrellisBulkReader = (): PackBulkReader | null => {
				if (bulkReader) return bulkReader;
				if (trellisStopped) return null;
				if (!trellisBulkReader && pack.openBulkReader) {
					trellisBulkReader = pack.openBulkReader({
						maxWorkers: PACK_UPLOAD_CONCURRENCY,
						maxOpenHandles: resolveBoundedBulkMaxHandles(pack.manifest.shards?.length ?? 0, PACK_UPLOAD_CONCURRENCY),
						idleCloseMs: BOUNDED_BULK_READER_IDLE_MS,
						maxSpareBytes: BOUNDED_RUNTIME_BULK_SPARE_BYTES,
						maxRecycleBufferBytes: PACK_UPLOAD_CHUNK_BYTES,
					});
				}
				return trellisBulkReader;
			};

			const layerInfos: TrellisLayerIndexInfo[] = [];
			for (let l = 0; l < numLayers; l++) {
				const tr = plan.expertsByLayer[l]!.trellis!;
				const capPages = trellisPagePlan.capPagesByLayer[l]!;
				const codesBuf = mkStorage(capPages * TRELLIS_PAGE_BYTES);
				const pageTableBuf = mkStorage(E * TRELLIS_MAX_PAGES_PER_EXPERT * 4);
				expertsByLayer.push({
					format: "trellis",
					trellis: {
						codes: codesBuf,
						pageTable: pageTableBuf,
						meta: layerMetaBufs[l]!,
						hasRareFormats: layerHasRareFormats[l]!,
						hasRareGu: layerHasRareGu[l]!,
						hasRareDn: layerHasRareDn[l]!,
						rareGuMask: layerRareGuMask[l]!,
						rareDnMask: layerRareDnMask[l]!,
					},
				});
				const idxU32 = layerIndexWords[l]!;
				const expertBlobOffsets = new Uint32Array(E);
				const expertCodeBytes = new Uint32Array(E);
				const expertNumPages = new Uint32Array(E);
				for (let e = 0; e < E; e++) {
					expertBlobOffsets[e] = idxU32[e * 4 + 0]!;
					expertCodeBytes[e] = idxU32[e * 4 + 1]!;
					expertNumPages[e] = idxU32[e * 4 + 2]!;
				}
				layerInfos.push({
					layerIdx: l,
					blobGlobalOffset: tr.blob.globalOffset,
					expertBlobOffsets,
					expertCodeBytes,
					expertNumPages,
					totalPages: layerTotalPages[l]!,
					codesBuf,
					pageTableBuf,
					capPages,
				});
			}

			const trellisRecyclableOwner = new WeakMap<ArrayBufferLike, PackBulkReader>();
			const trellisCache = new InklingTrellisPagedExpertCache({
				device,
				expertsPerLayer: E,
				topK: cfg.numExpertsPerTok,
				layers: layerInfos,
				readRange: (off, len, sig) => {
					const reader = getTrellisBulkReader();
					return reader ? reader.readTensorSlice(off, len, { signal: sig }) : rawRead(off, len, sig);
				},
				readSlicesBatch: async (slices, sig) => {
					const reader = getTrellisBulkReader();
					if (reader?.readTensorSlices) {
						const out = await reader.readTensorSlices(slices, sig ? { signal: sig } : undefined);
						if (reader.recycleBatch) {
							for (const c of out) trellisRecyclableOwner.set(c.buffer, reader);
						}
						return out;
					}
					return Promise.all(slices.map((sl) => rawRead(sl.globalOffset, sl.length, sig)));
				},
				recycleChunks: (chunks) => {
					const groups = new Map<PackBulkReader, Uint8Array[]>();
					for (const c of chunks) {
						const owner = trellisRecyclableOwner.get(c.buffer);
						if (!owner) continue;
						trellisRecyclableOwner.delete(c.buffer);
						if (owner !== bulkReader && owner !== trellisBulkReader) continue;
						const arr = groups.get(owner) ?? [];
						arr.push(c);
						groups.set(owner, arr);
					}
					for (const [owner, grp] of groups) owner.recycleBatch?.(grp);
				},
				onStop: () => {
					const fill = boundedBgFillHandle;
					boundedBgFillHandle = null;
					try {
						closeTrellisBulkReader();
					} finally {
						fill?.stop();
					}
				},
			});

			try {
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
						list.push(expert);
					}
				}
				const isProgressiveBounded = progressive && trellisPagePlan.boundedLayers > 0;
				for (let l = 0; l < numLayers; l++) {
					loadSignal.throwIfAborted();
					const info = layerInfos[l]!;
					const isFull = info.capPages >= info.totalPages;
					const explicitIds = prewarmByLayer.get(l) ?? [];
					const explicitSet = explicitIds.length > 0 ? new Set(explicitIds) : null;
					let seedOrder: number[];
					if (isFull && !isProgressiveBounded) {
						seedOrder = Array.from({ length: E }, (_, i) => i);
					} else {
						const chosen: number[] = [];
						const picked = new Set<number>();
						let usedP = 0;
						const tryPick = (e: number, requireLocal: boolean) => {
							if (picked.has(e)) return;
							const np = info.expertNumPages[e]!;
							if (usedP + np > info.capPages) return;
							if (requireLocal) {
								const off = info.blobGlobalOffset + info.expertBlobOffsets[e]!;
								if (!rangeFullyCached(off, info.expertCodeBytes[e]!)) return;
							}
							picked.add(e);
							chosen.push(e);
							usedP += np;
						};
						for (const e of explicitIds) tryPick(e, false);
						if (useDefaultPrior) {
							for (const e of defaultInkling2MiniPrewarmLayerOrder(l, E)) tryPick(e, isProgressiveBounded);
						}
						for (let e = 0; e < E; e++) {
							tryPick(e, isProgressiveBounded && !(explicitSet?.has(e) ?? false));
						}
						seedOrder = chosen;
					}
					// Sort by blob byte offset so non-monotonic trellis_index offsets never underflow coalesced runs.
					seedOrder.sort((a, b) => info.expertBlobOffsets[a]! - info.expertBlobOffsets[b]! || a - b);
					const runs: Array<{ experts: number[]; start: number; end: number }> = [];
					for (const e of seedOrder) {
						const off = info.blobGlobalOffset + info.expertBlobOffsets[e]!;
						const len = info.expertCodeBytes[e]!;
						const last = runs[runs.length - 1];
						if (last && off >= last.end && off - last.end <= 131072 && off + len - last.start <= 16 * 1024 * 1024) {
							last.experts.push(e);
							last.end = Math.max(last.end, off + len);
						} else {
							runs.push({ experts: [e], start: off, end: off + len });
						}
					}
					for (const run of runs) {
						loadSignal.throwIfAborted();
						const expectedRunBytes = run.end - run.start;
						const buf = await rawRead(run.start, expectedRunBytes, loadSignal);
						if (buf.byteLength < expectedRunBytes) {
							throw new Error(`Short trellis seed read L${l}: got ${buf.byteLength}, expected ${expectedRunBytes}`);
						}
						for (const e of run.experts) {
							const rel = info.blobGlobalOffset + info.expertBlobOffsets[e]! - run.start;
							const len = info.expertCodeBytes[e]!;
							trellisCache.seedExpert(l, e, buf.subarray(rel, rel + len));
						}
						bump(`Seeding layer ${l + 1}/${numLayers} trellis experts`, expectedRunBytes);
					}
				}
			} catch (err) {
				trellisCache.stop();
				throw err;
			}
			if (trellisPagePlan.boundedLayers > 0) {
				// Share the foreground hold with paged embedding reads and engine runs.
				boundedCtrl = Object.assign(trellisCache, {
					backgroundUploads: { pause: onForegroundReadStart, resume: onForegroundReadEnd },
				});
			} else {
				trellisCache.stop();
			}
		} else if (boundedSlotPlan?.isBounded) {
			// Bounded-VRAM mode (Track 6a): allocate only C_l <= E expert slots per layer inside the
			// exact Q25/Q3 plane buffers (or the compact19 ScHi / compact20 Pal scale plane when opt-in).
			// Full-capacity layers (C_l === E) keep identity slots and incur zero router readbacks once populated.
			const numLayers = cfg.numHiddenLayers;
			const E = cfg.nRoutedExperts;
			const layerPlanePairs: Array<Array<{ plane: PreQuantizedPackTensor; expertBytes: number; dst: GPUBuffer }>> = [];

			for (const layerSpec of plan.expertsByLayer) {
				const capacity = boundedSlotPlan.slotsByLayer[layerSpec.layerIdx]!;
				const pairs: Array<{ plane: PreQuantizedPackTensor; expertBytes: number; dst: GPUBuffer }> = [];
				const isCompact = useCompactQ25 && layerSpec.format === "q25";
				const allocBoundedMatrix = (m: PreQuantizedExpertMatrixSpec): GPUBuffer[] =>
					m.planes.map((plane, pIdx) => {
						const expertBytes = plane.bytes / E;
						const dstExpertBytes = isCompact && pIdx === 1 ? compactScaleExpertBytes(expertBytes) : expertBytes;
						const dst = mkStorage(dstExpertBytes * capacity);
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
					if (isCompact) registerCompactTarget(layerSpec.layerIdx, layerSpec, p13!, s13!, p2!, s2!);
				} else if (layerSpec.format === "cptc") {
					const [p13, s13] = allocBoundedMatrix(layerSpec.w13);
					const [p2, s2] = allocBoundedMatrix(layerSpec.w2);
					expertsByLayer.push({
						format: "cptc",
						cptcW13: { packed: p13!, scales: s13! },
						cptcW2: { packed: p2!, scales: s2! },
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
			let boundedBulkReader: PackBulkReader | null = null;
			let boundedStopped = false;
			let mappedUploads: MappedUploads | null = null;
			const closeBoundedBulkReader = () => {
				boundedStopped = true;
				if (!boundedBulkReader) return;
				const r = boundedBulkReader;
				boundedBulkReader = null;
				r.close();
			};
			const getBoundedBulkReader = (): PackBulkReader | null => {
				if (bulkReader) return bulkReader;
				if (boundedStopped) return null;
				if (!boundedBulkReader && pack.openBulkReader) {
					boundedBulkReader = pack.openBulkReader({
						maxWorkers: PACK_UPLOAD_CONCURRENCY,
						maxOpenHandles: resolveBoundedBulkMaxHandles(pack.manifest.shards?.length ?? 0, PACK_UPLOAD_CONCURRENCY),
						idleCloseMs: BOUNDED_BULK_READER_IDLE_MS,
						maxSpareBytes: BOUNDED_RUNTIME_BULK_SPARE_BYTES,
						maxRecycleBufferBytes: PACK_UPLOAD_CHUNK_BYTES,
					});
				}
				return boundedBulkReader;
			};
			const recyclableOwnerByBuffer = new WeakMap<ArrayBufferLike, PackBulkReader>();
			const trackRecyclableChunks = (reader: PackBulkReader, chunks: readonly Uint8Array[]) => {
				if (!reader.recycleBatch) return;
				for (const chunk of chunks) {
					recyclableOwnerByBuffer.set(chunk.buffer, reader);
				}
			};
			const recycleBoundedChunks = (chunks: readonly Uint8Array[]) => {
				if (chunks.length === 0) return;
				const groups = new Map<PackBulkReader, Uint8Array[]>();
				for (const chunk of chunks) {
					const owner = recyclableOwnerByBuffer.get(chunk.buffer);
					if (!owner) continue;
					recyclableOwnerByBuffer.delete(chunk.buffer);
					if (owner !== bulkReader && owner !== boundedBulkReader) continue;
					let group = groups.get(owner);
					if (!group) {
						group = [];
						groups.set(owner, group);
					}
					group.push(chunk);
				}
				for (const [owner, group] of groups) {
					owner.recycleBatch?.(group);
				}
			};
			const readBatchedSlices = async (
				slices: readonly TensorSliceRequest[],
				signal?: AbortSignal,
				cachedOnly = false,
			): Promise<Uint8Array[]> => {
				signal?.throwIfAborted();
				if (slices.length === 0) return [];
				const anyCached = !pack.isShardCached || slices.some((sl) => rangeFullyCached(sl.globalOffset, sl.length));
				const reader = anyCached ? getBoundedBulkReader() : null;
				if (reader?.readTensorSlices) {
					const out = await reader.readTensorSlices(slices, cachedOnly ? { signal, cachedOnly } : signal ? { signal } : undefined);
					trackRecyclableChunks(reader, out);
					return out;
				}
				if (cachedOnly) throw new Error("Cached batch reader unavailable");
				const out = new Array<Uint8Array>(slices.length);
				await runFailFastPool(slices.length, EXPERT_RUN_CONCURRENCY, signal, (pos, readSignal) => {
					const sl = slices[pos]!;
					const readP = reader
						? reader.readTensorSlice(sl.globalOffset, sl.length, { signal: readSignal })
						: rawRead(sl.globalOffset, sl.length, readSignal);
					return readP.then((data) => {
						readSignal.throwIfAborted();
						if (reader?.recycleBatch) recyclableOwnerByBuffer.set(data.buffer, reader);
						out[pos] = data;
					});
				});
				return out;
			};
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
				cachedOnly = false,
			): Promise<Uint8Array[]> => {
				const pairs = layerPlanePairs[layerIdx]!;
				const slices: TensorSliceRequest[] = pairs.map(({ plane, expertBytes }) => {
					const first = expertPlaneSlice(plane, E, startExpert);
					return {
						globalOffset: first.globalOffset,
						length: expertBytes * count,
					};
				});
				const chunks = await readBatchedSlices(slices, signal, cachedOnly);
				try {
					if (chunks.length !== slices.length) {
						throw new Error(
							`Bounded expert read L${layerIdx} E${startExpert}${count > 1 ? `..${startExpert + count - 1}` : ""} returned ${chunks.length} planes, expected ${slices.length}`,
						);
					}
					for (let i = 0; i < slices.length; i++) {
						if (chunks[i]!.byteLength !== slices[i]!.length) {
							throw new Error(
								`Short bounded expert read L${layerIdx} E${startExpert}${count > 1 ? `..${startExpert + count - 1}` : ""}: got ${chunks[i]!.byteLength}, expected ${slices[i]!.length}`,
							);
						}
					}
				} catch (err) {
					recycleBoundedChunks(chunks);
					throw err;
				}
				return chunks;
			};
			const readBoundedRuns = async (
				layerIdx: number,
				runs: readonly BoundedExpertRun[],
				signal?: AbortSignal,
			): Promise<Uint8Array[][][]> => {
				if (runs.length === 0) return [];
				const pairs = layerPlanePairs[layerIdx]!;
				const slices: TensorSliceRequest[] = [];
				for (const run of runs) {
					for (const { plane, expertBytes } of pairs) {
						const first = expertPlaneSlice(plane, E, run.start);
						slices.push({
							globalOffset: first.globalOffset,
							length: expertBytes * run.count,
						});
					}
				}
				const chunks = await readBatchedSlices(slices, signal);
				try {
					if (chunks.length !== slices.length) {
						throw new Error(`Bounded expert batch L${layerIdx} returned ${chunks.length} slices, expected ${slices.length}`);
					}
					const outRuns: Uint8Array[][][] = new Array(runs.length);
					let cursor = 0;
					for (let r = 0; r < runs.length; r++) {
						const run = runs[r]!;
						const planeChunks: Uint8Array[] = new Array(pairs.length);
						for (let p = 0; p < pairs.length; p++) {
							const sl = slices[cursor]!;
							const chunk = chunks[cursor]!;
							cursor++;
							if (chunk.byteLength !== sl.length) {
								throw new Error(
									`Short bounded expert read L${layerIdx} E${run.start}${run.count > 1 ? `..${run.start + run.count - 1}` : ""}: got ${chunk.byteLength}, expected ${sl.length}`,
								);
							}
							planeChunks[p] = chunk;
						}
						checkCompact20Experts(layerIdx, run.start, run.count, planeChunks);
						const perExpert: Uint8Array[][] = new Array(run.count);
						for (let offset = 0; offset < run.count; offset++) {
							const expChunks: Uint8Array[] = new Array(pairs.length);
							for (let p = 0; p < pairs.length; p++) {
								const eb = pairs[p]!.expertBytes;
								expChunks[p] = planeChunks[p]!.subarray(offset * eb, (offset + 1) * eb);
							}
							perExpert[offset] = expChunks;
						}
						outRuns[r] = perExpert;
					}
					return outRuns;
				} catch (err) {
					recycleBoundedChunks(chunks);
					throw err;
				}
			};

			// Even one cold expert forces a CPU readback on every direct visit to its layer.
			// After download, use idle time to fill only the holes in full-capacity layers.
			let holds = 0;
			let wake: (() => void) | undefined;
			const idleAbort = progressive && opts.autoBackgroundFill !== false && !coreHydrateQuotaExceeded &&
				pack.openBulkReader && pack.startBackgroundFill && boundedSlotPlan.slotsByLayer.includes(E)
				? new AbortController() : undefined;
			const backgroundUploads = idleAbort
				? {
					pause() { holds++; },
					resume() {
						if (holds > 0 && --holds === 0) wake?.();
					},
				}
				: undefined;
			if (idleAbort) {
				const signal = AbortSignal.any([loadSignal, idleAbort.signal]);
				signal.addEventListener("abort", () => wake?.(), { once: true });
				finishIdentityLayers = async () => {
					for (const cache of layerCachesRef) {
						if (cache.isBounded || !cache.needsResolution) continue;
						const l = cache.layerIdx;
						const pairs = layerPlanePairs[l]!;
						// One contiguous group in flight. Do not retain a second copy of the weights.
						const limit = Math.floor(MAX_COALESCED_EXPERT_READ_BYTES / rawBytesPerExpertByLayer[l]!);
						if (!limit) continue;
						for (let e = 0; e < E;) {
							while (holds && !signal.aborted) {
								await new Promise<void>((resolve) => { wake = resolve; });
							}
							wake = undefined;
							if (signal.aborted) return;
							if (cache.isResident(e)) { e++; continue; }
							let count = 1;
							while (count < limit && e + count < E && !cache.isResident(e + count)) count++;
							const version = cache.tableVersion;
							const chunks = await readBoundedSlices(l, e, count, signal, true);
							let uploaded = false;
							try {
								if (signal.aborted) return;
								// A foreground load may have won the race. Re-plan instead of overwriting its slots.
								if (holds || cache.tableVersion !== version) continue;
								const compactTarget = compactTargetsByLayer[l];
								if (compactTarget) {
									checkCompact20Experts(l, e, count, chunks);
									getRuntimeCompactRepacker().uploadAndRepackExperts(compactTarget, e, count, chunks);
								} else {
									for (const [i, pair] of pairs.entries()) {
										writeSliceToGpuBuffer(device, pair.dst, e * pair.expertBytes, chunks[i]!);
									}
								}
								for (let i = 0; i < count; i++) cache.seedSlot(e + i);
								e += count;
								uploaded = true;
							} finally {
								recycleBoundedChunks(chunks);
							}
							if (uploaded) await device.queue.onSubmittedWorkDone();
						}
					}
				};
			}
			boundedCtrl = createBoundedExpertController({
				plan: boundedSlotPlan,
				backgroundUploads,
				...eviction,
				maxColdExpertsPerPrefillWave: opts.boundedPrefillMaxColdExperts,
				maxPlaneBytesByLayer,
				isExpertCached: expertFullyCachedInOpfs,
				onForegroundReadStart,
				onForegroundReadEnd,
				readExpertPlanes: async (layerIdx, expertId, signal) => {
					const chunks = await readBoundedSlices(layerIdx, expertId, 1, signal);
					try {
						checkCompact20Experts(layerIdx, expertId, 1, chunks);
					} catch (err) {
						recycleBoundedChunks(chunks);
						throw err;
					}
					return chunks;
				},
				readExpertRun: async (layerIdx, startExpert, count, signal) => {
					const planeChunks = await readBoundedSlices(layerIdx, startExpert, count, signal);
					try {
						checkCompact20Experts(layerIdx, startExpert, count, planeChunks);
					} catch (err) {
						recycleBoundedChunks(planeChunks);
						throw err;
					}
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
				readExpertRuns: readBoundedRuns,
				recycleDecodeBatch: recycleBoundedChunks,
				// The load reader closes before the first decode reader opens. Keep only the store counter across resets.
				fileFallbackReadCount: bulkReader?.fallbackRangeCount,
				writeExpertSlot: (layerIdx, slot, chunks) => {
					const pairs = layerPlanePairs[layerIdx]!;
					mappedUploads ??= new MappedUploads(device, Math.max(...rawBytesPerExpertByLayer), MAPPED_EXPERT_UPLOADS);
					const compactTarget = compactTargetsByLayer[layerIdx];
					if (compactTarget) {
						const repacker = getRuntimeCompactRepacker();
						if (
							mappedUploads.upload(
								[
									{ data: chunks[0]!, dst: repacker.stageW13Packed, dstOffset: 0 },
									{ data: chunks[1]!, dst: repacker.stageW13Scales, dstOffset: 0 },
									{ data: chunks[2]!, dst: repacker.stageW2Packed, dstOffset: 0 },
									{ data: chunks[3]!, dst: repacker.stageW2Scales, dstOffset: 0 },
								],
								(enc) => repacker.encodeStagedRepack(enc, compactTarget, slot, 1),
							)
						) {
							return;
						}
						repacker.uploadAndRepackExperts(compactTarget, slot, 1, chunks);
						return;
					}
					if (mappedUploads.upload(pairs.map((pair, i) => ({ data: chunks[i]!, dst: pair.dst, dstOffset: slot * pair.expertBytes })))) return;
					for (let i = 0; i < pairs.length; i++) {
						const pair = pairs[i]!;
						writeSliceToGpuBuffer(device, pair.dst, slot * pair.expertBytes, chunks[i]!);
					}
				},
				seedCaches: (caches) => {
					layerCachesRef = caches;
				},
				onStop: () => {
					idleAbort?.abort();
					closeBoundedBulkReader();
					mappedUploads?.close();
					destroyRuntimeCompactRepacker();
					boundedBgFillHandle?.stop();
					boundedBgFillHandle = null;
				},
			});

			interface SeedSliceTask {
				dst: GPUBuffer;
				globalOffset: number;
				dstOffset: number;
				bytes: number;
				cached: boolean;
			}
			interface SeedSliceBatch {
				slices: SeedSliceTask[];
				totalBytes: number;
				alignedBytes: number;
			}
			const uploadSeedSliceBatch = async (l: number, batch: SeedSliceBatch): Promise<void> => {
				loadSignal.throwIfAborted();
				if (startupLimiter?.isActive) await startupLimiter.waitBeforeRead(loadSignal);
				const slices = batch.slices;
				const chunks = await readBatchedSlices(
					slices.map((sl) => ({ globalOffset: sl.globalOffset, length: sl.bytes })),
					loadSignal,
				);
				try {
					loadSignal.throwIfAborted();
					if (chunks.length !== slices.length) {
						throw new Error(`Initial bounded expert batch L${l} returned ${chunks.length} slices, expected ${slices.length}`);
					}
					for (let i = 0; i < slices.length; i++) {
						const sl = slices[i]!;
						const chunk = chunks[i]!;
						if (chunk.byteLength !== sl.bytes) {
							throw new Error(`Short initial bounded expert read L${l}: got ${chunk.byteLength}, expected ${sl.bytes}`);
						}
					}
					await pacer.submit(
						batch.alignedBytes,
						() => {
							for (let i = 0; i < slices.length; i++) {
								const sl = slices[i]!;
								writeSliceToGpuBuffer(device, sl.dst, sl.dstOffset, chunks[i]!);
							}
						},
						loadSignal,
					);
				} finally {
					bulkReader?.recycleBatch?.(chunks);
				}
				startupLimiter?.recordBytes(batch.totalBytes);
				if (!progressive) bump(`Loading layer ${l + 1}/${numLayers} experts`, batch.totalBytes);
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

				const compactTarget = compactTargetsByLayer[l];
				if (useContiguousStream) {
					if (compactTarget) {
						const repacker = getInitCompactRepacker();
						const step = repacker.maxBatchExperts;
						const gpuBytesPerExpert = boundedSlotPlan.bytesPerExpertByLayer[l]!;
						for (let e = 0; e < capacity; e += step) {
							const take = Math.min(step, capacity - e);
							const rawBytes = rawBytesPerExpertByLayer[l]! * take;
							await uploads.run(async () => {
								if (startupLimiter?.isActive) await startupLimiter.waitBeforeRead(loadSignal);
								const chunks = await readBoundedSlices(l, e, take, loadSignal);
								try {
									loadSignal.throwIfAborted();
									await pacer.submit(
										alignUp4(rawBytes),
										() => repacker.uploadAndRepackExperts(compactTarget, e, take, chunks),
										loadSignal,
									);
								} finally {
									bulkReader?.recycleBatch?.(chunks);
								}
								startupLimiter?.recordBytes(rawBytes);
								if (!progressive) bump(`Loading layer ${l + 1}/${numLayers} experts`, gpuBytesPerExpert * take);
							});
						}
					} else {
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
					if (compactTarget) {
						const repacker = getInitCompactRepacker();
						const step = repacker.maxBatchExperts;
						const gpuBytesPerExpert = boundedSlotPlan.bytesPerExpertByLayer[l]!;
						let sIdx = 0;
						while (sIdx < seeded.length) {
							const first = seeded[sIdx]!;
							let count = 1;
							while (sIdx + count < seeded.length) {
								const next = seeded[sIdx + count]!;
								if (next.e !== first.e + count || next.slot !== first.slot + count || next.cached !== first.cached) {
									break;
								}
								count++;
							}
							for (let off = 0; off < count; off += step) {
								const take = Math.min(step, count - off);
								const rawBytes = rawBytesPerExpertByLayer[l]! * take;
								const eStart = first.e + off;
								const slotStart = first.slot + off;
								await uploads.run(async () => {
									if (startupLimiter?.isActive) await startupLimiter.waitBeforeRead(loadSignal);
									const chunks = await readBoundedSlices(l, eStart, take, loadSignal);
									try {
										loadSignal.throwIfAborted();
										await pacer.submit(
											alignUp4(rawBytes),
											() => repacker.uploadAndRepackExperts(compactTarget, slotStart, take, chunks),
											loadSignal,
										);
									} finally {
										bulkReader?.recycleBatch?.(chunks);
									}
									startupLimiter?.recordBytes(rawBytes);
									if (!progressive) bump(`Loading layer ${l + 1}/${numLayers} experts`, gpuBytesPerExpert * take);
								});
							}
							sIdx += count;
						}
					} else {
						// Coalesce contiguous (expert, slot, cached) runs, expand per plane into <=winMax
						// 4-byte-aligned slices, sort by monotonic globalOffset, and pack same-cachedness
						// slices into <=16 MiB (cached OPFS) or <=8 MiB (network) batches so each batch
						// issues one readBatchedSlices + one pacer.submit.
						const seedSlices: SeedSliceTask[] = [];
						let sIdx = 0;
						while (sIdx < seeded.length) {
							const first = seeded[sIdx]!;
							let count = 1;
							while (sIdx + count < seeded.length) {
								const next = seeded[sIdx + count]!;
								if (next.e !== first.e + count || next.slot !== first.slot + count || next.cached !== first.cached) {
									break;
								}
								count++;
							}
							const winMax = startupLimiter
								? startupChunkBytes
								: first.cached
									? PACK_UPLOAD_CHUNK_BYTES
									: MAX_COALESCED_EXPERT_READ_BYTES;
							const maxStep = Math.max(256, Math.floor(winMax / 4) * 4);
							for (const { plane, expertBytes, dst } of pairs) {
								const sl = expertPlaneSlice(plane, E, first.e);
								const runBytes = expertBytes * count;
								const baseDst = first.slot * expertBytes;
								for (let off = 0; off < runBytes; ) {
									const take = Math.min(maxStep, runBytes - off);
									const absOff = sl.globalOffset + off;
									const sliceCached = first.cached || rangeFullyCached(absOff, take);
									seedSlices.push({
										dst,
										globalOffset: absOff,
										dstOffset: baseDst + off,
										bytes: take,
										cached: sliceCached,
									});
									off += take;
								}
							}
							sIdx += count;
						}
						seedSlices.sort((a, b) => a.globalOffset - b.globalOffset);
						let batch: SeedSliceBatch | null = null;
						let batchCached = false;
						let batchLimit = PACK_UPLOAD_CHUNK_BYTES;
						const flushSeedBatch = async () => {
							if (!batch) return;
							const ready = batch;
							batch = null;
							await uploads.run(() => uploadSeedSliceBatch(l, ready));
						};
						for (const sl of seedSlices) {
							const aligned = alignUp4(sl.bytes);
							const limit = startupLimiter
								? startupChunkBytes
								: sl.cached
									? PACK_UPLOAD_CHUNK_BYTES
									: MAX_COALESCED_EXPERT_READ_BYTES;
							if (batch && (sl.cached !== batchCached || batch.alignedBytes + aligned > batchLimit)) {
								await flushSeedBatch();
							}
							if (!batch) {
								batch = { slices: [], totalBytes: 0, alignedBytes: 0 };
								batchCached = sl.cached;
								batchLimit = limit;
							}
							batch.slices.push(sl);
							batch.totalBytes += sl.bytes;
							batch.alignedBytes += aligned;
						}
						await flushSeedBatch();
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
					if (useCompactQ25) {
						const E = cfg.nRoutedExperts;
						const p13 = mkStorage(layerSpec.w13.planes[0]!.bytes);
						const s13 = mkStorage(E * compactScaleExpertBytes(layerSpec.w13.planes[1]!.bytes / E));
						const p2 = mkStorage(layerSpec.w2.planes[0]!.bytes);
						const s2 = mkStorage(E * compactScaleExpertBytes(layerSpec.w2.planes[1]!.bytes / E));
						expertsByLayer.push({
							format: "q25",
							q25W13: { packed: p13, scales: s13 },
							q25W2: { packed: p2, scales: s2 },
						});
						registerCompactTarget(layerSpec.layerIdx, layerSpec, p13, s13, p2, s2);
						const target = compactTargetsByLayer[layerSpec.layerIdx]!;
						const repacker = getInitCompactRepacker();
						const step = repacker.maxBatchExperts;
						const rawPlanes = [...layerSpec.w13.planes, ...layerSpec.w2.planes];
						const rawBytesPerExp = rawBytesPerExpertByLayer[layerSpec.layerIdx]!;
						for (let e = 0; e < E; e += step) {
							const take = Math.min(step, E - e);
							await uploads.run(async () => {
								if (startupLimiter?.isActive) await startupLimiter.waitBeforeRead(loadSignal);
								const slices = rawPlanes.map((plane) => {
									const first = expertPlaneSlice(plane, E, e);
									return { globalOffset: first.globalOffset, length: first.bytes * take };
								});
								const chunks = bulkReader?.readTensorSlices
									? await bulkReader.readTensorSlices(slices, { signal: loadSignal })
									: await Promise.all(slices.map((sl) => rawRead(sl.globalOffset, sl.length, loadSignal)));
								try {
									loadSignal.throwIfAborted();
									for (let i = 0; i < slices.length; i++) {
										if (chunks[i]!.byteLength !== slices[i]!.length) {
											throw new Error(`Short Q25 ${compactQ25} read L${layerSpec.layerIdx} E${e}: got ${chunks[i]!.byteLength}, expected ${slices[i]!.length}`);
										}
									}
									await pacer.submit(
										alignUp4(rawBytesPerExp * take),
										() => repacker.uploadAndRepackExperts(target, e, take, chunks),
										loadSignal,
									);
								} finally {
									bulkReader?.recycleBatch?.(chunks);
								}
								startupLimiter?.recordBytes(rawBytesPerExp * take);
								bump(`Loading layer ${layerSpec.layerIdx + 1}/${cfg.numHiddenLayers} experts`, rawBytesPerExp * take);
							});
						}
					} else {
						const [p13, s13] = await uploadExpert(layerSpec.w13);
						const [p2, s2] = await uploadExpert(layerSpec.w2);
						expertsByLayer.push({
							format: "q25",
							q25W13: { packed: p13!, scales: s13! },
							q25W2: { packed: p2!, scales: s2! },
						});
					}
				} else if (layerSpec.format === "cptc") {
					const [p13, s13] = await uploadExpert(layerSpec.w13);
					const [p2, s2] = await uploadExpert(layerSpec.w2);
					expertsByLayer.push({
						format: "cptc",
						cptcW13: { packed: p13!, scales: s13! },
						cptcW2: { packed: p2!, scales: s2! },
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
				const isCompact = useCompactQ25 && layerSpec.format === "q25";
				const allocMatrix = (m: PreQuantizedExpertMatrixSpec): GPUBuffer[] =>
					m.planes.map((plane, pIdx) => {
						const dst = mkStorage(isCompact && pIdx === 1 ? E * compactScaleExpertBytes(plane.bytes / E) : plane.bytes);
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
					if (isCompact) registerCompactTarget(layerSpec.layerIdx, layerSpec, p13!, s13!, p2!, s2!);
				} else if (layerSpec.format === "cptc") {
					const [p13, s13] = allocMatrix(layerSpec.w13);
					const [p2, s2] = allocMatrix(layerSpec.w2);
					expertsByLayer.push({
						format: "cptc",
						cptcW13: { packed: p13!, scales: s13! },
						cptcW2: { packed: p2!, scales: s2! },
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
			let progressiveBulkReader: PackBulkReader | null = null;
			const closeProgressiveBulkReader = () => {
				if (!progressiveBulkReader) return;
				const r = progressiveBulkReader;
				progressiveBulkReader = null;
				r.close();
			};
			const getProgressiveBulkReader = (): PackBulkReader | null => {
				if (bulkReader) return bulkReader;
				if (stopped) return null;
				if (!progressiveBulkReader && pack.openBulkReader) {
					progressiveBulkReader = pack.openBulkReader({
						maxWorkers: PACK_UPLOAD_CONCURRENCY,
						maxOpenHandles: resolveBoundedBulkMaxHandles(pack.manifest.shards?.length ?? 0, PACK_UPLOAD_CONCURRENCY),
						idleCloseMs: BOUNDED_BULK_READER_IDLE_MS,
					});
				}
				return progressiveBulkReader;
			};
			const readProgressiveSlices = async (
				slices: readonly { globalOffset: number; bytes: number }[],
				signal: AbortSignal,
			): Promise<Uint8Array[]> => {
				signal.throwIfAborted();
				if (slices.length === 0) return [];
				const anyCached = !pack.isShardCached || slices.some((sl) => rangeFullyCached(sl.globalOffset, sl.bytes));
				const reader = anyCached ? getProgressiveBulkReader() : null;
				if (reader?.readTensorSlices) {
					return await reader.readTensorSlices(
						slices.map((sl) => ({ globalOffset: sl.globalOffset, length: sl.bytes })),
						{ signal },
					);
				}
				const out = new Array<Uint8Array>(slices.length);
				await runFailFastPool(slices.length, slices.length, signal, (pos, sliceSignal) => {
					const sl = slices[pos]!;
					const readP = reader
						? reader.readTensorSlice(sl.globalOffset, sl.bytes, { signal: sliceSignal })
						: rawRead(sl.globalOffset, sl.bytes, sliceSignal);
					return readP.then((data) => {
						sliceSignal.throwIfAborted();
						out[pos] = data;
					});
				});
				return out;
			};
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
							if (startupLimiter?.isActive) await startupLimiter.waitBeforeRead(readSignal);
							let chunks: Uint8Array[];
							try {
								chunks = await readProgressiveSlices(slices, readSignal);
							} catch (error) {
								job.abort.abort(error);
								throw error;
							}
							readSignal.throwIfAborted();
							if (stopped) return;
							if (chunks.length !== slices.length) {
								throw new Error(
									`Expert read L${l} E${sub.start}${sub.count > 1 ? `..${sub.start + sub.count - 1}` : ""} returned ${chunks.length} planes, expected ${slices.length}`,
								);
							}
							for (let i = 0; i < slices.length; i++) {
								const sl = slices[i]!;
								const chunk = chunks[i]!;
								if (chunk.byteLength !== sl.bytes) {
									throw new Error(
										`Short expert read L${l} E${sub.start}${sub.count > 1 ? `..${sub.start + sub.count - 1}` : ""}: got ${chunk.byteLength}, expected ${sl.bytes}`,
									);
								}
							}
							const compactTarget = compactTargetsByLayer[l];
							if (compactTarget) {
								checkCompact20Experts(l, sub.start, sub.count, chunks);
								const totalBytes = alignUp4(rawBytesPerExpertByLayer[l]! * sub.count);
								await pacer.submit(
									totalBytes,
									() => {
										if (stopped) return;
										getRuntimeCompactRepacker().uploadAndRepackExperts(compactTarget, sub.start, sub.count, chunks);
									},
									readSignal,
								);
							} else {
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
							}
							if (startupLimiter?.isActive) {
								startupLimiter.recordBytes(rawBytesPerExpertByLayer[l]! * sub.count);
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
							if (expertsResident === totalExperts && inflight.size === 0) {
								closeProgressiveBulkReader();
							}
						}
					})();
					job.promise.catch(() => {});
					waitJobs.add(job);
				}

				try {
					if (waitJobs.size === 0) return 0;
					if (waitJobs.size === 1) {
						const only = waitJobs.values().next().value!;
						await waitForUpload(only, signal);
					} else {
						const jobList = [...waitJobs];
						await runFailFastPool(jobList.length, jobList.length, signal, (idx, combined) =>
							waitForUpload(jobList[idx]!, combined),
						);
					}
					return ownedJobs.reduce((sum, j) => sum + j.newlyResident, 0);
				} catch (error) {
					// The pool drops our waiter without stopping a background read. Cancel only jobs
					// this call created that nobody else is waiting on, then drain them before rejecting.
					const draining: Promise<unknown>[] = [];
					for (const job of ownedJobs) {
						if (job.done || job.waiters !== 0) continue;
						if (!job.abort.signal.aborted) job.abort.abort(error);
						for (const k of job.keys) {
							if (inflight.get(k) === job) inflight.delete(k);
						}
						draining.push(job.promise);
					}
					await Promise.allSettled(draining);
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
				const pumpSignal = AbortSignal.any([loadSignal, stopAbort.signal]);
				let uploaded = 0;
				try {
					await runFailFastPool(runs.length, EXPERT_RUN_CONCURRENCY, pumpSignal, async (pos, signal) => {
						if (stopped) return;
						const run = runs[pos]!;
						let coldBefore = 0;
						for (let o = 0; o < run.count; o++) {
							if (residency[run.l * E + run.start + o] === 0) coldBefore++;
						}
						if (coldBefore === 0) return;
						const added = await uploadExpertRun(run.l, run.start, run.count, "background", signal);
						uploaded += added;
					});
					if (!stopped) {
						pumpSignal.throwIfAborted();
						await pacer.finish(pumpSignal);
					}
					return uploaded;
				} catch (err) {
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
				const ensureSignal = ensureOpts.signal ? AbortSignal.any([stopAbort.signal, ensureOpts.signal]) : stopAbort.signal;
				try {
					await runFailFastPool(runs.length, EXPERT_RUN_CONCURRENCY, ensureSignal, async (idx, signal) => {
						signal.throwIfAborted();
						if (stopped) throw new Error("ProgressiveExpertController has been stopped");
						const run = runs[idx]!;
						await uploadExpertRun(layerIdx, run.start, run.count, "foreground", signal);
					});
					return missing.length;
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
							concurrency: fillOpts?.concurrency ?? opts.backgroundFillConcurrency ?? 4,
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

				const firstError: { has: boolean; error: unknown } = { has: false, error: undefined };
				const recordFail = (err: unknown) => {
					if (!firstError.has) {
						firstError.has = true;
						firstError.error = err;
					}
					downloadDone = true;
					if (!failAbort.signal.aborted) failAbort.abort(firstError.error);
					notifyPump();
				};

				const runPumpWorker = async () => {
					try {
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
					} catch (err) {
						recordFail(err);
					}
				};
				const pumpTask = (async () => {
					const pumpWorkers = [runPumpWorker(), runPumpWorker()];
					await Promise.allSettled(pumpWorkers);
					if (firstError.has) return;
					if (stopped) {
						recordFail(new Error("ProgressiveExpertController has been stopped"));
						return;
					}
					try {
						signal.throwIfAborted();
						await pacer.finish(signal);
					} catch (err) {
						recordFail(err);
					}
				})();

				const downloadTask = (async () => {
					try {
						await pack.hydrateAll!({
							concurrency: hydrateOpts.concurrency ?? 8,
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
						});
						if (!signal.aborted && !stopped) {
							enqueueCachedSweep();
						}
						downloadDone = true;
						notifyPump();
					} catch (err) {
						recordFail(err);
					}
				})();

				try {
					await Promise.allSettled([downloadTask, pumpTask]);
					if (firstError.has) throw firstError.error;
					if (stopped) throw new Error("ProgressiveExpertController has been stopped");
					signal.throwIfAborted();
					emitProgress();
					return uploaded;
				} finally {
					signal.removeEventListener("abort", onSignalAbort);
					resumeBackground();
				}
			};

			const stop = () => {
				stopped = true;
				stopAbort.abort(new Error("ProgressiveExpertController has been stopped"));
				for (const job of inflight.values()) job.abort.abort();
				closeProgressiveBulkReader();
				destroyRuntimeCompactRepacker();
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
					const compactTarget = compactTargetsByLayer[l];
					if (compactTarget) {
						const repacker = getInitCompactRepacker();
						const step = repacker.maxBatchExperts;
						const pairs = layerPlanePairs[l]!;
						const rawBytesPerExp = rawBytesPerExpertByLayer[l]!;
						let remainingChunks = Math.ceil(E / step);
						for (let e = 0; e < E; e += step) {
							const take = Math.min(step, E - e);
							await uploads.run(async () => {
								if (startupLimiter?.isActive) await startupLimiter.waitBeforeRead(loadSignal);
								const slices = pairs.map(({ plane }) => {
									const first = expertPlaneSlice(plane, E, e);
									return { globalOffset: first.globalOffset, bytes: first.bytes * take };
								});
								const chunks = await readProgressiveSlices(slices, loadSignal);
								try {
									loadSignal.throwIfAborted();
									for (let i = 0; i < slices.length; i++) {
										if (chunks[i]!.byteLength !== slices[i]!.bytes) {
											throw new Error(
												`Short Q25 ${compactQ25} read L${l} E${e}: got ${chunks[i]!.byteLength}, expected ${slices[i]!.bytes}`,
											);
										}
									}
									await pacer.submit(
										alignUp4(rawBytesPerExp * take),
										() => repacker.uploadAndRepackExperts(compactTarget, e, take, chunks),
										loadSignal,
									);
								} finally {
									bulkReader?.recycleBatch?.(chunks);
								}
								startupLimiter?.recordBytes(rawBytesPerExp * take);
								if (--remainingChunks === 0) {
									for (let id = 0; id < E; id++) residency[l * E + id] = 1;
									layerResidentCount[l] = E;
									expertsResident += E;
									backgroundUploads += E;
									emitProgress();
								}
							});
						}
					} else {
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
		// Disarm startup byte-rate pacing and restore double-buffered pacer BEFORE returning ready so
		// live expert misses never incur startup pacing (#22621).
		startupLimiter?.disarm();
		pacer.setSingleBuffered(false);
		// compact20 fails closed if any init-loaded expert plane had > 256 unique scales (sticky GPU counter).
		// (Cast: TS narrows this closure-assigned `let` to null here.)
		const initRepacker = initCompactRepacker as Q25CompactRepacker | null;
		if (initRepacker instanceof Q25Compact20Repacker) await initRepacker.assertNoOverflow();
		destroyInitCompactRepacker();
		closeBulkReader();

		// In progressive+bounded mode, start background OPFS shard hydration only AFTER boot core & seed
		// uploads have finished (and only if core hydration did not already exhaust OPFS quota), keeping
		// GPU VRAM strictly capped at `boundedSlotPlan.allocatedExpertGpuBytes`.
		if (
			(boundedSlotPlan?.isBounded || boundedCtrl?.plan.isBounded) &&
			progressive &&
			!coreHydrateQuotaExceeded &&
			opts.autoBackgroundFill !== false &&
			pack.startBackgroundFill
		) {
			const rawBgConc = opts.backgroundFillConcurrency;
			const concurrency = Number.isFinite(rawBgConc) ? Math.max(1, Math.min(6, Math.floor(rawBgConc!))) : 2;
			boundedBgFillHandle = pack.startBackgroundFill({ concurrency });
			if (boundedBgPausedCount > 0) boundedBgFillHandle.pause();
			void boundedBgFillHandle.done.then((state) => {
				if (state.complete && !loadSignal.aborted) return finishIdentityLayers?.();
			}).catch(() => {
				// Missing slots still load on demand after a background failure.
			});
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
				...(plan.resolvedCptcCodecs ? { cptcCodecs: plan.resolvedCptcCodecs } : {}),
				...(plan.resolvedTrellisConfig ? { trellisConfig: plan.resolvedTrellisConfig } : {}),
				fusedAttnProjections: fuseAttnProjections,
				denseByName,
				fusedAttnByLayer,
				expertsByLayer,
				ownedBuffers: preQuantOwned,
				progressive: progressiveCtrl,
				boundedExperts: boundedCtrl,
				pagedCpuEmbed,
				q4EmbedTable,
				...(compactQ25 === "c19" ? { q25Compact19: true } : {}),
				...(resolvedQ25Compact20 ? { q25Compact20: true } : {}),
			},
			resolvedOpts: {
				denseFormat: plan.resolvedDenseFormat,
				lmHeadFormat: plan.resolvedLmHeadFormat,
				moeFormat: plan.resolvedMoeFormat,
				...(plan.resolvedMixedQ3Layers ? { mixedQ3Layers: [...plan.resolvedMixedQ3Layers] } : {}),
				embedPlacement: plan.resolvedEmbedPlacement,
				kvFormat: plan.resolvedKvFormat,
				fusedAttnProjections: fuseAttnProjections,
				...(compactQ25 === "c19" ? { q25Compact19: true } : {}),
				...(resolvedQ25Compact20 ? { q25Compact20: true } : {}),
				...(opts.startupUploadBytesPerSec !== undefined
					? { startupUploadBytesPerSec: opts.startupUploadBytesPerSec }
					: {}),
			},
			...(coreHydrateQuotaExceeded ? { coreHydrateQuotaExceeded: true } : {}),
		};
	} catch (err) {
		// Abort any sibling workers immediately and wait for queued uploads & pacer writes to exit before destroying buffers.
		startupLimiter?.disarm();
		loadAbort.abort(err);
		// A secondary cleanup failure must not mask the load error or skip later releases.
		const cleanup = (release: () => void) => {
			try {
				release();
			} catch {
				// Continue releasing the remaining resources.
			}
		};
		cleanup(() => pagedCpuEmbed?.destroy());
		cleanup(() => progressiveCtrl?.stop());
		cleanup(() => boundedCtrl?.stop());
		cleanup(() => boundedBgFillHandle?.stop());
		boundedBgFillHandle = null;
		await uploads.settle();
		await pacer.settle();
		cleanup(destroyInitCompactRepacker);
		cleanup(destroyRuntimeCompactRepacker);
		cleanup(closeBulkReader);
		for (const b of preQuantOwned) cleanup(() => b.destroy());
		for (const b of bankBuffers) cleanup(() => b.destroy());
		throw err;
	}
}
