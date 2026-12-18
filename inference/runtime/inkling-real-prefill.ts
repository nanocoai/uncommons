// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/runtime/inkling-real-prefill.ts
//
// Mission #2c.15b — Batched T=16..32 Prompt Prefill for InklingRealEngine (`16gb-q25-v1` & `balanced-9.3gib`).
//
// Accelerates multi-token prompt prefill on the real 16 GB production weight layout with ZERO repacking and
// ZERO persistent decode VRAM overhead:
//   - Dense projections: Q3A_G64 batched GEMM + 6-way fused attention GEMM (`inkling-dense-q3-prefill.ts`)
//   - Attention: KV35 Hadamard multi-token prep (`inkling-kv35-multi.ts`) + BQ=32 FlashAttention-2
//     (`inkling-kv35-prefill-fa2.ts`) on ALL 48 visits (global direct + linearized sliding ring copy-in/out)
//   - Experts: Q2.5_G64 / Q3_G64 K-step TILE_M=8 batched MoE (`inkling-mixed-moe-quant.ts` / `inkling-q3-kstep-moe.ts`)
//   - Short convolutions, Depth AttnRes, Cross-Pass AttnRes, MessageGate, and BF16 Sigmoid+Bias Router:
//     portable WebGPU 1.0 (zero required subgroups, <= 8 storage buffers) T-wide kernels
//   - Transient per-prefill scratch arena (~34 MiB at T=32 on full Inkling 2 Mini) is allocated on demand
//     and destroyed in `finally` right after `queue.onSubmittedWorkDone()`, keeping resident decode VRAM
//     bit-identical (0 extra decode bytes).

import {
	createInklingKv35PrefillFa2Pipelines,
	type InklingKv35PrefillFa2Pipelines,
} from "../kv/inkling-kv35-prefill-fa2.ts";
import {
	createInklingKv35MultiPipelines,
	KV35_MULTI_MAX_TOKENS,
	kv35MultiAttnParams,
	kv35MultiPrepParams,
	kv35MultiScratchSizes,
	kv35SharedChunk,
	type InklingKv35MultiPipelines,
} from "../kv/inkling-kv35-multi.ts";
import {
	DFLASH_TREE_ACCEPT_STATE_U32S,
	DFLASH_TREE_MAX_WIDTH,
	createDFlashTreePipelines,
	dflashTreeKv35CommitParams,
	dflashTreeSconvCommitParams,
	dflashTreeSconvCommitQuadParams,
	dflashTreeSconvParams,
	dflashTreeStaticKvPairSconvParams,
	type DFlashTreePipelines,
} from "../webgpu/inkling-dflash-tree.ts";
import {
	createInklingKv35TreePipelines,
	kv35TreeAttnParams,
	kv35TreeAttnSpan,
	kv35TreePrepSplitParams,
	kv35TreeSharedChunk,
	type InklingKv35TreePipelines,
} from "../kv/inkling-kv35-tree-attention.ts";
import { kvCombinedMetaWordsKv35, kvCombinedWordsKv35 } from "../kv/inkling-hadamard-kv35.ts";
import type { CpuEmbedGpuUploader, PagedCpuEmbedTable } from "../loader/inkling-cpu-embed.ts";
import {
	q4EmbedGatherParams,
	q4EmbedGatherWorkgroups,
	type Q4EmbedRowUploader,
	type Q4EmbedTable,
} from "../loader/inkling-gpu-embed-q4.ts";
import {
	createQ3APrefillGemmPipelines,
	Q3A_PREFILL_BN,
	q3aPrefillFusedAttnDispatch,
	q3aPrefillGemmDispatch,
	q3aPrefillSmallTF16ShXFusedAttnDispatch,
	q3aPrefillSmallTF16ShXGemmDispatch,
	q3aPrefillSmallTFusedAttnDispatch,
	q3aPrefillSmallTGemmDispatch,
	type Q3APrefillGemmPipelines,
} from "../quant/inkling-dense-q3-prefill.ts";
import {
	Q25_BUILD_TILES_FAST_M8_WGSL,
	Q25_BUILD_TILES_FAST_SMEM_BYTES,
	Q25_BUILD_TILES_M16_WGSL,
	Q25_PREFILL_M16_SMEM_BYTES,
	Q25_PREFILL_M16_TILE_BYTES,
	Q25_PREFILL_M8_SMEM_BYTES,
	createQ25KStepPipelines,
	createQ25PrefillF16Pipelines,
	maxQ25M2Tiles,
	maxQ25M3Tiles,
	maxQ25PrefillTilesM16,
	q25KStepDims,
	q25KStepDirectDownWorkgroupsX,
	q25KStepDirectGateUpWorkgroupsX,
	q25M2DownWorkgroupsX,
	q25M2GateUpWorkgroupsX,
	q25SeqHDownWorkgroupsX,
	q25SeqHGateUpWorkgroupsX,
	q25PrefillDownWorkgroupsX,
	q25PrefillGateUpWorkgroupsX,
	type Q25KStepPipelines,
	type Q25PrefillF16Pipelines,
} from "../quant/inkling-mixed-moe-quant.ts";
import {
	cptcCodecsShareTable,
	cptcCodecSupportsLut4096,
	cptcSeqHM3DownWorkgroupsX,
	cptcSeqHM3GateUpWorkgroupsX,
	cptcSeqHM4DownWorkgroupsX,
	cptcSeqHM4GateUpWorkgroupsX,
	createCptcKStepPipelines,
	createCptcLut4096Buffer,
	createCptcPairLutBuffer,
	createCptcPrefillF16Pipelines,
	snapshotCptcCodec,
	type CptcCodecSpec,
	type CptcKStepPipelines,
	type CptcPrefillF16Pipelines,
} from "../quant/inkling-cptc.ts";
import {
	createTrellisCodebookBuffer,
	createTrellisKStepPipelines,
	trellisDownWorkgroupsX,
	trellisGateUpWorkgroupsX,
	trellisLayerMetaOffsets,
	type TrellisCodebookConfig,
	type TrellisKStepPipelines,
} from "../quant/inkling-trellis-vhash.ts";
import {
	createQ4PrefillGemmPipelines,
	INKLING_PREFILL_DYNAMIC_SCONV_WGSL,
	INKLING_PREFILL_STATIC_SCONV_WGSL,
	prefillAttentionFa2Dispatch,
	prefillSconvParams,
	q4PrefillSmallTShXFusedAttnDispatch,
	q4PrefillSmallTShXGemmDispatch,
	SCONV_TILE_T,
	type Q4PrefillGemmDispatch,
	type Q4PrefillGemmPipelines,
} from "../webgpu/inkling-prefill.ts";
import { q3aKRowParams, q3aKRowWorkgroups } from "../quant/inkling-dense-q3.ts";
import { createSpeechPrefillPipelines } from "../webgpu/inkling-speech-prefill.ts";
import {
	Q3_BUILD_TILES_M16_WGSL,
	Q3_PREFILL_F32X_M16_SMEM_BYTES,
	Q3_PREFILL_M16_SMEM_BYTES,
	Q3_PREFILL_M16_TILE_BYTES,
	createQ3KStepPipelines,
	createQ3PrefillRows4PipelinesSync,
	maxQ3M2Tiles,
	maxQ3PrefillTilesM16,
	q3KStepDims,
	q3M2DownWorkgroupsX,
	q3M2GateUpWorkgroupsX,
	q3PrefillDownF16WGSL,
	q3PrefillDownF32XWGSL,
	q3PrefillDownWorkgroupsX,
	q3PrefillGateUpF16WGSL,
	q3PrefillGateUpF32XWGSL,
	q3PrefillGateUpWorkgroupsX,
	q3Rows4DownWorkgroupsX,
	q3Rows4GateUpWorkgroupsX,
	type Q3KStepPipelines,
	type Q3PrefillRows4Pipelines,
} from "../webgpu/inkling-q3-kstep-moe.ts";
import { reduceTokensUniform } from "../webgpu/nvfp4-grouped-moe.ts";
import {
	KSTEP_EXPERT_TILE_BYTES,
	KSTEP_PLANNER_MAX_EXPERTS,
	kstepDownWorkgroupsX,
	kstepGateUpWorkgroupsX,
	kstepPlanUniform,
	maxKStepTiles,
} from "../webgpu/nvfp4-kstep-moe.ts";
import {
	BOUNDED_PREFILL_SKIP_SENTINEL,
	type BoundedExpertController,
	type PrefetchedBoundedWave,
} from "../loader/inkling-bounded-expert-cache.ts";
import type { ProgressiveExpertController } from "../loader/inkling-pack-loader.ts";
import type { InklingRealConfig, VisitStepSpec } from "./inkling-real-types.ts";

// ---------------------------------------------------------------------------
// Host Contract (satisfied cleanly by InklingRealEngine without circular deps)
// ---------------------------------------------------------------------------

export interface PrefillSliceBinding {
	buffer: GPUBuffer;
	offset: number;
	size: number;
}

/**
 * Opt-in output for multi-token verify: after the last visit, add the residual the prompt path skips, then run the
 * final AttnRes + final RMSNorm over every chunk row into `out` as [T, H] f32 (the input of the decode head).
 */
export interface PrefillFinalHidden {
	outputQuery: GPUBuffer | PrefillSliceBinding;
	finalNormF32: GPUBuffer;
	out: GPUBuffer;
}

export interface PrefillTreeStageLayout {
	readonly numVisits: number;
	readonly maxWidth: number;
	readonly alignBytes: number;
	readonly kvStageSliceBytes: number;
	readonly kvVOffF32: number;
	readonly kvVOffBytes: number;
	readonly kvPairStrideBytes: number;
	readonly kvStageBytes: number;
	readonly hStageSliceBytes: number;
	readonly hStageStrideBytes: number;
	readonly attnStageBytes: number;
	readonly mlpStageBytes: number;
	readonly kv35DataSliceBytes: number;
	readonly kv35DataStrideBytes: number;
	readonly kv35StagedDataBytes: number;
	readonly kv35MetaSliceBytes: number;
	readonly kv35MetaStrideBytes: number;
	readonly kv35StagedMetaBytes: number;
	readonly pmBytes: number;
	readonly plBytes: number;
	readonly poBytes: number;
	readonly prepUniformBytes: number;
	readonly attnUniformBytes: number;
	readonly kvCommitUniformBytes: number;
	readonly metaUniformBytes: number;
	readonly totalStageBytes: number;
}

/**
 * Compute exact storage-buffer-offset-aligned byte sizes and per-visit strides for
 * `PrefillTreeVerifyContext` stage, KV35 partial-scratch, and persistent uniform buffers.
 */
export function prefillTreeStageLayout(
	cfg: InklingRealConfig,
	numVisits: number,
	maxChunks: number,
	minStorageBufferOffsetAlignment = 256,
): PrefillTreeStageLayout {
	if (!Number.isSafeInteger(numVisits) || numVisits < 1) {
		throw new RangeError(`numVisits (${numVisits}) must be a positive safe integer`);
	}
	if (!Number.isSafeInteger(maxChunks) || maxChunks < 1 || maxChunks > 65535) {
		throw new RangeError(`maxChunks (${maxChunks}) must be an integer in [1, 65535]`);
	}
	if (
		!Number.isSafeInteger(minStorageBufferOffsetAlignment) ||
		minStorageBufferOffsetAlignment < 4 ||
		(minStorageBufferOffsetAlignment & (minStorageBufferOffsetAlignment - 1)) !== 0
	) {
		throw new RangeError(
			`minStorageBufferOffsetAlignment (${minStorageBufferOffsetAlignment}) must be a power of two >= 4`,
		);
	}
	const maxWidth = DFLASH_TREE_MAX_WIDTH;
	if (cfg.headDim !== 128) {
		throw new RangeError(`KV35 tree attention requires headDim=128, got ${cfg.headDim}`);
	}
	const alignBytes = minStorageBufferOffsetAlignment;
	const alignF32 = alignBytes / 4;
	const H = cfg.hiddenSize;
	const kvHeads = cfg.numKeyValueHeads;
	const numHeads = cfg.numAttentionHeads;
	const nKV = kvHeads * cfg.headDim;

	const kvSingleF32 = maxWidth * nKV;
	const kvVOffF32 = alignUp(kvSingleF32, alignF32);
	const kvVOffBytes = kvVOffF32 * 4;
	const kvStageSliceBytes = kvSingleF32 * 4;
	const kvPairStrideBytes = alignUp(kvVOffF32 + kvSingleF32, alignF32) * 4;
	const kvStageBytes = numVisits * kvPairStrideBytes;

	const hStageSliceBytes = maxWidth * H * 4;
	const hStageStrideBytes = alignUp(hStageSliceBytes, alignBytes);
	const attnStageBytes = numVisits * hStageStrideBytes;
	const mlpStageBytes = numVisits * hStageStrideBytes;

	const kv35DataSliceBytes = maxWidth * kvHeads * 24 * 4;
	const kv35DataStrideBytes = alignUp(kv35DataSliceBytes, alignBytes);
	const kv35StagedDataBytes = numVisits * kv35DataStrideBytes;

	const kv35MetaSliceBytes = maxWidth * kvHeads * 4 * 4;
	const kv35MetaStrideBytes = alignUp(kv35MetaSliceBytes, alignBytes);
	const kv35StagedMetaBytes = numVisits * kv35MetaStrideBytes;

	const pmBytes = maxChunks * maxWidth * numHeads * 4;
	const plBytes = pmBytes;
	const poBytes = maxChunks * maxWidth * numHeads * cfg.headDim * 4;

	const prepUniformBytes = 64;
	const attnUniformBytes = 48;
	const kvCommitUniformBytes = 32;
	const metaUniformBytes = 48;
	const totalStageBytes =
		kvStageBytes +
		attnStageBytes +
		mlpStageBytes +
		kv35StagedDataBytes +
		kv35StagedMetaBytes +
		pmBytes +
		plBytes +
		poBytes;

	return {
		numVisits,
		maxWidth,
		alignBytes,
		kvStageSliceBytes,
		kvVOffF32,
		kvVOffBytes,
		kvPairStrideBytes,
		kvStageBytes,
		hStageSliceBytes,
		hStageStrideBytes,
		attnStageBytes,
		mlpStageBytes,
		kv35DataSliceBytes,
		kv35DataStrideBytes,
		kv35StagedDataBytes,
		kv35MetaSliceBytes,
		kv35MetaStrideBytes,
		kv35StagedMetaBytes,
		pmBytes,
		plBytes,
		poBytes,
		prepUniformBytes,
		attnUniformBytes,
		kvCommitUniformBytes,
		metaUniformBytes,
		totalStageBytes,
	};
}

/**
 * Opt-in caller-owned staging, scratch, and persistent uniform buffers for non-destructive
 * DFlash tree verification (`W <= 8`) across all schedule visits. Use `prefillTreeStageLayout()`
 * to allocate properly sized and aligned buffers; `metaBuf` must support both `STORAGE` and `UNIFORM`.
 */
export interface PrefillTreeVerifyContext {
	metaBuf: GPUBuffer;
	kvStage: GPUBuffer;
	attnStage: GPUBuffer;
	mlpStage: GPUBuffer;
	kv35StagedData: GPUBuffer;
	kv35StagedMeta: GPUBuffer;
	pm: GPUBuffer;
	pl: GPUBuffer;
	po: GPUBuffer;
	maxChunks: number;
	prepSlideU: GPUBuffer;
	prepGlobU: GPUBuffer;
	attnSlideU: GPUBuffer;
	attnGlobU: GPUBuffer;
	kvCommitSlideU: GPUBuffer;
	kvCommitGlobU: GPUBuffer;
}

export interface PrefillFusedAttnStarts {
	k: number;
	v: number;
	q: number;
	gate: number;
	r: number;
	sink: number;
	/** Optional 8-way fused dynamic sconv weight row starts on global (`!isSliding`) layers. */
	kDyn?: number;
	vDyn?: number;
}

function hasValidFusedDynStarts(st: PrefillFusedAttnStarts, cfg: InklingRealConfig): boolean {
	const dynRows = cfg.numKeyValueHeads * 4;
	if (
		dynRows <= 0 ||
		st.kDyn === undefined ||
		st.vDyn === undefined ||
		!Number.isSafeInteger(st.kDyn) ||
		!Number.isSafeInteger(st.vDyn) ||
		st.kDyn < 0 ||
		st.vDyn < 0 ||
		st.kDyn + dynRows > 0xffffff ||
		st.vDyn + dynRows > 0xffffff
	) {
		return false;
	}
	if (st.kDyn < st.vDyn + dynRows && st.vDyn < st.kDyn + dynRows) return false;
	const nQ = cfg.numAttentionHeads * cfg.headDim;
	const nKV = cfg.numKeyValueHeads * cfg.headDim;
	const nR = cfg.numAttentionHeads * cfg.dRel;
	const baseRanges: readonly (readonly [number, number])[] = [
		[st.k, nKV],
		[st.v, nKV],
		[st.q, nQ],
		[st.gate, nQ],
		[st.r, nR],
		[st.sink, cfg.numAttentionHeads],
	];
	for (const [bStart, bRows] of baseRanges) {
		if (!Number.isSafeInteger(bStart) || bStart < 0 || bRows < 0) return false;
		const bEnd = bStart + bRows;
		if (st.kDyn < bEnd && bStart < st.kDyn + dynRows) return false;
		if (st.vDyn < bEnd && bStart < st.vDyn + dynRows) return false;
	}
	return true;
}

export interface PrefillLayerView {
	isSliding: boolean;
	attnQuery: PrefillSliceBinding | null;
	mlpQuery: PrefillSliceBinding;
	wo: PrefillSliceBinding;
	attnSconv: PrefillSliceBinding;
	mlpSconv: PrefillSliceBinding;
	prepScalesBuf: GPUBuffer;
	relTableBuf: GPUBuffer;
	attnNormF32Buf: GPUBuffer;
	mlpNormF32Buf: GPUBuffer;
	attnNormBf16?: PrefillSliceBinding;
	kSconvStatic?: PrefillSliceBinding;
	vSconvStatic?: PrefillSliceBinding;
	kDynStaticW?: PrefillSliceBinding;
	kDynProj?: PrefillSliceBinding;
	vDynStaticW?: PrefillSliceBinding;
	vDynProj?: PrefillSliceBinding;
	ctrl3DownBuf?: GPUBuffer;
	ctrl3FgBuf?: GPUBuffer;
	ctrl3NormBf16Buf?: GPUBuffer;
	ctrlMlpDownBuf?: GPUBuffer;
	ctrlMlpFgBuf?: GPUBuffer;
	ctrlMlpNormBf16Buf?: GPUBuffer;
	gateWeight: PrefillSliceBinding;
	gateBias: PrefillSliceBinding;
	q25W13?: { packed: GPUBuffer; scales: GPUBuffer };
	q25W2?: { packed: GPUBuffer; scales: GPUBuffer };
	q3W13?: { lo: GPUBuffer; hi: GPUBuffer; scales: GPUBuffer };
	q3W2?: { lo: GPUBuffer; hi: GPUBuffer; scales: GPUBuffer };
	cptcW13?: { packed: GPUBuffer; scales: GPUBuffer };
	cptcW2?: { packed: GPUBuffer; scales: GPUBuffer };
	trellis?: { codes: GPUBuffer; pageTable: GPUBuffer; meta: GPUBuffer; hasRareFormats?: boolean; hasRareGu?: boolean; hasRareDn?: boolean; rareGuMask?: Uint32Array; rareDnMask?: Uint32Array };
}

export interface PrefillVisitCacheView {
	slotA: GPUBuffer;
	slotB: GPUBuffer;
	kConvState: GPUBuffer;
	vConvState: GPUBuffer;
	attnConvState: GPUBuffer;
	mlpConvState: GPUBuffer;
	packDispatches: number;
	sdpaDispatches: number;
}

export interface InklingRealPrefillHost {
	readonly device: GPUDevice;
	readonly denseFormat: "q3a" | "q4";
	readonly config: InklingRealConfig;
	readonly schedule: readonly VisitStepSpec[];
	readonly layers: readonly PrefillLayerView[];
	readonly visitCaches: readonly PrefillVisitCacheView[];
	readonly fusedAttnStarts: PrefillFusedAttnStarts;
	fusedAttnWeightsOf(layer: PrefillLayerView): GPUBuffer[] | undefined;
	quantizedWeightsOf(source: PrefillSliceBinding): GPUBuffer[] | undefined;
	readonly embedNormBf16: PrefillSliceBinding;
	readonly embedWeight: PrefillSliceBinding | null;
	readonly q4Embed: { pipe: GPUComputePipeline; table: Q4EmbedTable } | null;
	readonly cpuEmbedUploader: CpuEmbedGpuUploader | Q4EmbedRowUploader | null;
	/** Optional Track 6m paged OPFS-backed LRU CPU embedding table (null/undefined on eager/GPU embed). */
	readonly pagedCpuEmbed?: PagedCpuEmbedTable | null;
	readonly messageQueriesBuf: GPUBuffer;
	readonly bf16RoundMsgGate: boolean;
	readonly useSubgroups: boolean;
	readonly kv35UseSubgroups: boolean;
	readonly maxBlocks: number;
	/** Optional Track 6a bounded GPU expert cache controller (null/undefined on full-resident runs). */
	readonly boundedExperts?: BoundedExpertController | null;
	/** Optional Mission 2c.6 progressive cold-expert controller (null/undefined on non-progressive or bounded runs). */
	readonly progressiveExperts?: ProgressiveExpertController | null;
	/** Opt-in compact 19-bit Q25 pair packing (`21 B/group`, half-size `ScHi`). */
	readonly q25Compact19?: boolean;
	/** Opt-in compact 20-byte Q25 per-expert palette packing (`20 B/group`, `512 B/expert` palette). Mutually exclusive with `q25Compact19`. */
	readonly q25Compact20?: boolean;
	/** Balin CPTC K=2 codec specs when any layer uses CPTC experts (`cptcW13`/`cptcW2`). */
	readonly cptcCodecs?: { w13: CptcCodecSpec; w2: CptcCodecSpec } | null;
	/** Optional host-owned 64 KiB static CPTC L<=12 pair LUT buffer (shared with K=1 engine; created transiently in arena if omitted). */
	readonly cptcPairLutBuf?: GPUBuffer | null;
	/** Optional host-owned 8 KiB static CPTC L<=12 state LUT buffer (shared with K=1 engine; created transiently in arena if omitted). */
	readonly cptcLut4096Buf?: GPUBuffer | null;
	/** Majorana-1 trellis codebook config when any layer uses trellis experts (`lw.trellis`). */
	readonly trellisConfig?: TrellisCodebookConfig | null;
	/** Optional host-owned 1.5 KiB trellis codebook GPU buffer. */
	readonly trellisCodebookBuf?: GPUBuffer | null;
	/** On small-T (T <= 16) bounded Q25/Q3 visits, overlap resident expert MoE on GPU while the CPU reads router picks and fetches cold misses (0-ULP bit-exact). Default true. */
	readonly earlyBoundedPrefill?: boolean;
	/** Opt-in low-register R=1 sequential-row TILE_M=3 Q25 MoE kernel for small T < 64 (default false). */
	readonly q25SmallTSeqH?: boolean;
	/** Opt-in small-T (T <= 8) non-MoE fast path: small-T Q3A dense/fused-attn, KV35 Multi attention, and parallel-H MsgUp (default false). */
	readonly smallTFastPath?: boolean;
	/** Opt-in upgrade for `smallTFastPath` Q3A dense & fused-attention to shared-X FP16-ALU kernels when supported (default false). */
	readonly smallTQ3AF16ShX?: boolean;
	/** Opt-in shared-X FP16-ALU TILE_M=2 Q25 seqH MoE kernel for small/medium T (< 96 when `useF16PrefillMoe` is enabled, else < 64) when supported (default false). */
	readonly q25SeqHM2F16ShX?: boolean;
	/** Opt-in shared-X FP16-ALU TILE_M=4 Q25 seqH MoE kernel for small T < 64 when supported (default false). */
	readonly q25SeqHF16ShX?: boolean;
}

// ---------------------------------------------------------------------------
// Chunk Selection Constants
// ---------------------------------------------------------------------------

/** Minimum tokens to enter batched prefill (below this, serial runToken is comparable). */
export const REAL_PREFILL_MIN_CHUNK = 16;
/** Maximum chunk size; dynamically clamped by `InklingRealBatchedPrefill.chooseCapT` to adapter storage limits. */
export const REAL_PREFILL_MAX_CHUNK = Q3A_PREFILL_BN * 8; // 256
/** Minimum chunk size that switches routed-expert MoE from TILE_M=2 to TILE_M=8 direct grid-stride. */
const REAL_PREFILL_TILE8_MIN_CHUNK = 64;
/** Minimum chunk size that uses 2D shared-memory `vec4<f16>` `BK=64` Q2.5/Q3 prefill MoE when `shader-f16` is available. */
export const REAL_PREFILL_F16_MOE_MIN_CHUNK = 64;
/** Maximum chunk size (exclusive) where opt-in `q25SeqHM2F16ShX` is preferred over 2D `f16m8` Q2.5 prefill MoE. */
const REAL_PREFILL_Q25_SEQH_M2_MAX_CHUNK = 96;
/** Minimum chunk size that upgrades 2D Q2.5 prefill MoE from `TILE_M=8` to 0-ULP bit-exact `TILE_M=16`. */
export const REAL_PREFILL_Q25_M16_MIN_CHUNK = 128;
/** Default maximum tokens grouped into one phase-grouped layer-major bounded prefill super-batch. */
export const BOUNDED_PREFILL_DEFAULT_SUPER_BATCH_TOKENS = 2048;
/** Maximum transient GPU memory budget for phase-grouped layer-major bounded prefill state (0 B decode VRAM). */
export const BOUNDED_PREFILL_MAX_SUPER_BATCH_BYTES = 256 * 1024 * 1024;
/** Default number of FIFO `queue.submit()` pieces per full-schedule batched prefill chunk (matches M5 `wideSubmitChunks = 8`). */
export const REAL_PREFILL_DEFAULT_SUBMIT_CHUNKS = 8;
/** Default token ceiling per FIFO `queue.submit()` inside layer-major bounded super-batch loops when `prefillSubmitChunks > 1`. */
export const REAL_PREFILL_DEFAULT_LAYER_SUBMIT_TOKENS = 512;
/** Small-T chunk threshold (`T <= 16`, e.g. speculative verify / tree verify) for early bounded MoE overlap and 16-way pipelined submits. */
const REAL_PREFILL_EARLY_BOUNDED_MAX_T = 16;

/**
 * Portable 1D GPU slot mapper for early bounded prefill/verify (`T <= 16`):
 * replaces each logical expert ID in `picks[0 .. totalPicks - 1]` with its resident physical slot from
 * `slotOf[0 .. numExperts - 1]`, or `skipSentinel` (`BOUNDED_PREFILL_SKIP_SENTINEL = 255`) if not resident
 * (skipped by `buildTiles`, so resident `(token, topK)` entries execute in parallel with router readback &
 * OPFS loads and only misses run later).
 */
const MAP_BOUNDED_PICKS_WGSL = /* wgsl */ `
struct MapBoundedPicksParams {
	totalPicks: u32,
	numExperts: u32,
	skipSentinel: u32,
	_p0: u32,
}
@group(0) @binding(0) var<uniform> p: MapBoundedPicksParams;
@group(0) @binding(1) var<storage, read> slotOf: array<u32>;
@group(0) @binding(2) var<storage, read_write> picks: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let i = gid.x;
	if (i >= p.totalPicks) { return; }
	let e = picks[i];
	if (e < p.numExperts) {
		picks[i] = slotOf[e];
	} else {
		picks[i] = p.skipSentinel;
	}
}
`;

interface EarlyBoundedArenaState {
	controller: BoundedExpertController;
	readonly numLayers: number;
	readonly expertsPerLayer: number;
	readonly tableBuf: GPUBuffer;
	readonly rowBytes: number;
	readonly sent: Uint32Array<ArrayBuffer>[];
	readonly sentVersion: Int32Array;
}

export interface BoundedPrefillPhase {
	readonly kind: "layer-major" | "chunk-major";
	readonly vStart: number;
	readonly vEnd: number;
	readonly entryBlocks: number;
	readonly exitBlocks: number;
	/** True when this phase runs one pass of the looped middle block in layer-major order (Track 6h). */
	readonly isLoopPass?: boolean;
	/** Loop pass index (`0..numPasses-1`) when `isLoopPass` is true. */
	readonly passIdx?: number;
	/** True on Pass 0 of a multi-pass layer-major loop: snapshot `sb.xCur` into `sb.preX` (or aliased `sb.blocks[preXBlockSlot]`) before running `vStart`. */
	readonly savesPreLoop?: boolean;
	/** True on Pass `p >= 1` of a layer-major loop: generate 4-query cross-pass messages from `sb.prevPass*`. */
	readonly usesPrevPass?: boolean;
	/** Number of cached boundary blocks stored in `sb.prevPassBlocks` for this pass (when `usesPrevPass` is true). */
	readonly prevPassCachedBlocks?: number;
	/** True on Pass `p < numPasses - 1`: snapshot Pass `p` final state + blocks into `sb.prevPass*` and reset `sb.xCur` from `sb.preX` (or aliased `sb.blocks[preXBlockSlot]`). */
	readonly snapshotsPrevPass?: boolean;
	/** First `sb.blocks` slot snapshotted into `sb.prevPassBlocks[0]` when `snapshotsPrevPass` is true. */
	readonly snapshotStartBlock?: number;
	/** Number of `sb.blocks` slots snapshotted into `sb.prevPassBlocks` when `snapshotsPrevPass` is true. */
	readonly snapshotCachedBlocks?: number;
}

export interface BoundedPrefillPhasePlan {
	readonly phases: readonly BoundedPrefillPhase[];
	readonly visitEntryBlocks: readonly number[];
	readonly maxSuperBlocks: number;
	readonly hasLayerMajor: boolean;
	/** True when at least one looped layer is bounded across a multi-pass loop (needs `sb.prevPass*`/`sb.layerMessages`). */
	readonly hasLoopLayerMajor: boolean;
	/** Maximum cached boundary blocks snapshotted across loop passes (`0` when `!hasLoopLayerMajor`). */
	readonly maxPrevPassBlocks: number;
	/** `sb.blocks` slot that naturally holds `preX` across loop passes (`>= 0` eliminates dedicated `sb.preX`; `-1` allocates `sb.preX`). */
	readonly preXBlockSlot: number;
	/** Dead post-loop `sb.blocks` slot available to alias `sb.prevPassFinalX` during loop passes (`>= 0` saves 1 block; `-1` allocates dedicated buffer). */
	readonly prevPassFinalXBlockSlot: number;
}

export interface BoundedSuperBatchChunk {
	readonly tokens: readonly number[];
	readonly basePos: number;
}

function destroyBufferSafely(buffer: GPUBuffer | null | undefined): void {
	if (!buffer) return;
	try {
		buffer.destroy();
	} catch {
		// Best-effort GPU buffer teardown; never skip remaining buffers or mask primary errors.
	}
}

function destroyBuffersSafely(buffers: GPUBuffer[]): void {
	const snapshot = buffers.splice(0, buffers.length);
	for (const buffer of snapshot) destroyBufferSafely(buffer);
}

function unmapBufferSafely(buffer: GPUBuffer | null | undefined): void {
	if (!buffer) return;
	try {
		buffer.unmap();
	} catch {
		// Best-effort GPU buffer unmap; never mask primary readback or abort errors.
	}
}

function endPassSafely(pass: GPUComputePassEncoder | null | undefined): void {
	if (!pass) return;
	try {
		pass.end();
	} catch {
		// Ignore encoder close errors during unwind.
	}
}

function withComputePass(enc: GPUCommandEncoder, fn: (pass: GPUComputePassEncoder) => void): void {
	const pass = enc.beginComputePass();
	let fnSucceeded = false;
	try {
		fn(pass);
		fnSucceeded = true;
	} finally {
		if (fnSucceeded) pass.end();
		else endPassSafely(pass);
	}
}

function releasePrefetchSafely(handle: PrefetchedBoundedWave | null | undefined): void {
	if (!handle) return;
	try {
		handle.release?.();
	} catch {
		// Best-effort prefetch buffer release; never mask primary errors or leak unhandled rejections.
	}
}

function awaitWithAbort<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
	if (!signal) return promise;
	if (signal.aborted) {
		promise.catch(() => {});
		return Promise.reject(signal.reason);
	}
	return new Promise<T>((resolve, reject) => {
		let settled = false;
		const onAbort = () => {
			if (settled) return;
			settled = true;
			promise.catch(() => {});
			reject(signal.reason);
		};
		signal.addEventListener("abort", onAbort, { once: true });
		promise.then(
			(value) => {
				if (settled) return;
				settled = true;
				signal.removeEventListener("abort", onAbort);
				resolve(value);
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

async function waitQueueWorkDone(device: GPUDevice, signal?: AbortSignal): Promise<void> {
	signal?.throwIfAborted();
	await awaitWithAbort(device.queue.onSubmittedWorkDone(), signal);
	signal?.throwIfAborted();
}

async function drainQueueOnError(device: GPUDevice, signal?: AbortSignal): Promise<void> {
	if (signal?.aborted) return;
	try {
		await awaitWithAbort(device.queue.onSubmittedWorkDone(), signal);
	} catch {
		// Best-effort GPU fence drain on unwind; never mask primary error or hang on abort.
	}
}

async function readMappedRouterIds(
	buffer: GPUBuffer,
	count: number,
	signal?: AbortSignal,
): Promise<Uint32Array> {
	signal?.throwIfAborted();
	const mapP = buffer.mapAsync(GPUMapMode.READ);
	let mapped = false;
	try {
		await awaitWithAbort(mapP, signal);
		mapped = true;
		signal?.throwIfAborted();
		return new Uint32Array(buffer.getMappedRange()).slice(0, count);
	} catch (err) {
		if (!mapped) {
			void mapP.then(
				() => {
					unmapBufferSafely(buffer);
				},
				() => {},
			);
		}
		throw err;
	} finally {
		if (mapped) unmapBufferSafely(buffer);
	}
}

/**
 * Track 6i: Overlap Wave `w + 1`'s read-only OPFS/Range fetch with Wave `w`'s GPU execution.
 * `writeExpertSlot` and `commitResolve` still strictly wait for `queue.onSubmittedWorkDone()`,
 * and `cancel()` aborts + drains any in-flight prefetch on error/abort so no foreground read
 * lock or unhandled rejection can leak.
 */
export function createBoundedWavePrefetcher(
	bounded: BoundedExpertController,
	layerIdx: number,
	waves: readonly (readonly number[])[],
	signal?: AbortSignal,
) {
	let pending: Promise<PrefetchedBoundedWave> | null = null;
	let abortCtrl: AbortController | null = null;
	return {
		start(nextWaveIdx: number): void {
			if (!bounded.prefetchPrefillWave || nextWaveIdx >= waves.length || signal?.aborted) return;
			if (abortCtrl) {
				const prevCtrl = abortCtrl;
				abortCtrl = null;
				prevCtrl.abort(new Error("Superseded bounded prefill wave prefetch"));
			}
			if (pending) {
				const prev = pending;
				pending = null;
				void prev.then(
					(handle) => {
						releasePrefetchSafely(handle);
					},
					() => {},
				);
			}
			const ctrl = new AbortController();
			const sig = signal ? AbortSignal.any([signal, ctrl.signal]) : ctrl.signal;
			const p = bounded.prefetchPrefillWave(layerIdx, waves[nextWaveIdx]!, { signal: sig });
			// Suppress unhandled rejection if GPU fence rejects before `take()` awaits `p`.
			p.catch(() => {});
			abortCtrl = ctrl;
			pending = p;
		},
		async take(): Promise<PrefetchedBoundedWave | undefined> {
			if (!pending) return undefined;
			const p = pending;
			const ctrl = abortCtrl;
			pending = null;
			abortCtrl = null;
			if (signal?.aborted) {
				ctrl?.abort(signal.reason);
				void p.then(
					(handle) => {
						releasePrefetchSafely(handle);
					},
					() => {},
				);
				signal.throwIfAborted();
			}
			let handle: PrefetchedBoundedWave;
			try {
				handle = await awaitWithAbort(p, signal);
			} catch (err) {
				if (signal?.aborted) {
					ctrl?.abort(signal.reason);
					void p.then(
						(late) => {
							releasePrefetchSafely(late);
						},
						() => {},
					);
				}
				throw err;
			}
			if (signal?.aborted) {
				releasePrefetchSafely(handle);
				signal.throwIfAborted();
			}
			return handle;
		},
		async cancel(): Promise<void> {
			const ctrl = abortCtrl;
			abortCtrl = null;
			const p = pending;
			pending = null;
			if (ctrl) {
				ctrl.abort(signal?.aborted ? signal.reason : new Error("Bounded prefill wave prefetch cancelled"));
			}
			if (!p) return;
			const releaseWhenSettled = p.then(
				(handle) => {
					releasePrefetchSafely(handle);
				},
				() => {},
			);
			if (signal?.aborted) return;
			try {
				await awaitWithAbort(releaseWhenSettled, signal);
			} catch {
				// Signal aborted while waiting for cancel; releaseWhenSettled stays attached.
			}
		},
	};
}

// ---------------------------------------------------------------------------
// Portable WebGPU 1.0 T-Wide Helper Shaders (zero required subgroups, <= 7 storage buffers)
// ---------------------------------------------------------------------------

const BF16_HELPERS_WGSL = /* wgsl */ `
fn unpack_bf16_lo(w: u32) -> f32 { return bitcast<f32>(w << 16u); }
fn unpack_bf16_hi(w: u32) -> f32 { return bitcast<f32>(w & 0xffff0000u); }
fn round_bf16_f32(x: f32) -> f32 {
	let u = bitcast<u32>(x);
	if ((u & 0x7f800000u) == 0x7f800000u) { return x; }
	let lsb = (u >> 16u) & 1u;
	return bitcast<f32>((u + 0x7fffu + lsb) & 0xffff0000u);
}
fn safe_tanh(x: f32) -> f32 { return tanh(clamp(x, -20.0, 20.0)); }
`;

const REAL_PREFILL_BF16_EMBED_WGSL = /* wgsl */ `
struct EmbedParams { numTokens: u32, hidden: u32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<uniform> p: EmbedParams;
@group(0) @binding(1) var<storage, read> TokenIds: array<u32>;
@group(0) @binding(2) var<storage, read> EmbedBf16: array<u32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;
${BF16_HELPERS_WGSL}
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let pi = gid.x;
	let t = gid.y;
	let pairs = p.hidden >> 1u;
	if (pi >= pairs || t >= p.numTokens) { return; }
	let tok = TokenIds[t];
	let w = EmbedBf16[tok * pairs + pi];
	let base = t * p.hidden + (pi << 1u);
	Out[base] = unpack_bf16_lo(w);
	Out[base + 1u] = unpack_bf16_hi(w);
}`;

const REAL_PREFILL_RMSNORM_BF16_WGSL = /* wgsl */ `
struct RmsParams { numTokens: u32, hidden: u32, eps: f32, _p0: u32 }
@group(0) @binding(0) var<uniform> p: RmsParams;
@group(0) @binding(1) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> WBf16: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> Out: array<vec4<f32>>;
${BF16_HELPERS_WGSL}
var<workgroup> shRed: array<f32, 128>;
@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let t = wg.x;
	if (t >= p.numTokens) { return; }
	let tid = lid.x;
	let vecH = p.hidden >> 2u;
	let base = t * vecH;
	var ss = 0.0;
	for (var i = tid; i < vecH; i += 128u) {
		let v = X[base + i];
		ss += dot(v, v);
	}
	shRed[tid] = ss;
	workgroupBarrier();
	for (var s = 64u; s > 0u; s >>= 1u) {
		if (tid < s) { shRed[tid] += shRed[tid + s]; }
		workgroupBarrier();
	}
	let invRms = inverseSqrt(shRed[0] / f32(p.hidden) + p.eps);
	for (var i = tid; i < vecH; i += 128u) {
		let wp = WBf16[i];
		let wv = vec4<f32>(unpack_bf16_lo(wp.x), unpack_bf16_hi(wp.x), unpack_bf16_lo(wp.y), unpack_bf16_hi(wp.y));
		Out[base + i] = X[base + i] * invRms * wv;
	}
}`;

/**
 * Batched T-wide Depth AttnRes (+ optional F32 RMSNorm):
 *   - States 0..numStates-2 come from Blocks[s * T + t], state numStates-1 comes directly from CurX[t].
 *   - Output layout: Out[(q * T + t) * vecH + i] ([Q, T, H]).
 *   - Dispatch (numQueries, T, 1). Storage buffers: 5.
 */
const REAL_PREFILL_ATTN_RES_WGSL = /* wgsl */ `
struct AttnResParams {
	numTokens: u32,
	numStates: u32,
	numQueries: u32,
	hidden: u32,
	applyNorm: u32,
	eps: f32,
	_p0: u32,
	_p1: u32,
}
@group(0) @binding(0) var<uniform> p: AttnResParams;
@group(0) @binding(1) var<storage, read> Blocks: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> CurX: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> Query: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> NormW: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> Out: array<vec4<f32>>;

var<workgroup> shA: array<f32, 128>;
var<workgroup> shB: array<f32, 128>;
var<workgroup> stInvRms: array<f32, 16>;
var<workgroup> stWts: array<f32, 16>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let q = wg.x;
	let t = wg.y;
	if (q >= p.numQueries || t >= p.numTokens) { return; }
	let tid = lid.x;
	let vecH = p.hidden >> 2u;
	let qBase = q * vecH;
	let lastS = p.numStates - 1u;
	let scale = inverseSqrt(f32(p.hidden));

	for (var s = 0u; s < p.numStates; s++) {
		let isCur = s == lastS;
		let sBase = select((s * p.numTokens + t) * vecH, t * vecH, isCur);
		var ss = 0.0;
		var qd = 0.0;
		for (var i = tid; i < vecH; i += 128u) {
			var v: vec4<f32>;
			if (isCur) { v = CurX[sBase + i]; } else { v = Blocks[sBase + i]; }
			ss += dot(v, v);
			qd += dot(v, Query[qBase + i]);
		}
		shA[tid] = ss;
		shB[tid] = qd;
		workgroupBarrier();
		for (var stride = 64u; stride > 0u; stride >>= 1u) {
			if (tid < stride) {
				shA[tid] += shA[tid + stride];
				shB[tid] += shB[tid + stride];
			}
			workgroupBarrier();
		}
		if (tid == 0u) {
			let invR = inverseSqrt(shA[0] / f32(p.hidden) + p.eps);
			stInvRms[s] = invR;
			stWts[s] = (shB[0] * invR) * scale;
		}
		workgroupBarrier();
	}

	if (tid == 0u) {
		var mx = stWts[0];
		for (var s = 1u; s < p.numStates; s++) { mx = max(mx, stWts[s]); }
		var denom = 0.0;
		for (var s = 0u; s < p.numStates; s++) {
			let e = exp(stWts[s] - mx);
			stWts[s] = e;
			denom += e;
		}
		let invD = 1.0 / denom;
		for (var s = 0u; s < p.numStates; s++) {
			stWts[s] = stWts[s] * invD * stInvRms[s];
		}
	}
	workgroupBarrier();

	let outBase = (q * p.numTokens + t) * vecH;
	if (p.applyNorm == 0u) {
		for (var i = tid; i < vecH; i += 128u) {
			var acc = stWts[lastS] * CurX[t * vecH + i];
			for (var s = 0u; s < lastS; s++) {
				acc += stWts[s] * Blocks[(s * p.numTokens + t) * vecH + i];
			}
			Out[outBase + i] = acc;
		}
		return;
	}

	var outSS = 0.0;
	for (var i = tid; i < vecH; i += 128u) {
		var acc = stWts[lastS] * CurX[t * vecH + i];
		for (var s = 0u; s < lastS; s++) {
			acc += stWts[s] * Blocks[(s * p.numTokens + t) * vecH + i];
		}
		Out[outBase + i] = acc;
		outSS += dot(acc, acc);
	}
	shA[tid] = outSS;
	workgroupBarrier();
	for (var stride = 64u; stride > 0u; stride >>= 1u) {
		if (tid < stride) { shA[tid] += shA[tid + stride]; }
		workgroupBarrier();
	}
	let invOut = inverseSqrt(shA[0] / f32(p.hidden) + p.eps);
	for (var i = tid; i < vecH; i += 128u) {
		Out[outBase + i] = Out[outBase + i] * invOut * NormW[qBase + i];
	}
}`;

/**
 * Batched T-wide Cross-Pass AttnRes:
 *   - States 0..cachedBlocks-1 come from Blocks[(startBlock + s) * T + t], final state comes from FinalX[t].
 *   - Writes MessagesOut[(q * T + t) * vecH + i] ([numQueries, T, H]).
 *   - Dispatch (numQueries, T, 1). Storage buffers: 4.
 */
const REAL_PREFILL_CROSS_PASS_WGSL = /* wgsl */ `
struct CrossPassParams {
	numTokens: u32,
	startBlock: u32,
	cachedBlocks: u32,
	numQueries: u32,
	hidden: u32,
	eps: f32,
	queryOffset: u32,
	packedSrcLayout: u32,
}
@group(0) @binding(0) var<uniform> p: CrossPassParams;
@group(0) @binding(1) var<storage, read> Blocks: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> FinalX: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> Queries: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> MessagesOut: array<vec4<f32>>;

var<workgroup> shA: array<f32, 128>;
var<workgroup> shB: array<f32, 128>;
var<workgroup> stInvRms: array<f32, 16>;
var<workgroup> stWts: array<f32, 16>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let q = wg.x;
	let t = wg.y;
	if (q >= p.numQueries || t >= p.numTokens) { return; }
	let tid = lid.x;
	let vecH = p.hidden >> 2u;
	let qBase = (p.queryOffset + q) * vecH;
	let srcStrideRaw = p.packedSrcLayout & 0xffffu;
	let blockStride = select(srcStrideRaw, p.numTokens, srcStrideRaw == 0u);
	let srcT = (p.packedSrcLayout >> 16u) + t;
	let totalS = p.cachedBlocks + 1u;
	let scale = inverseSqrt(f32(p.hidden));

	for (var s = 0u; s < totalS; s++) {
		let isFinal = s == p.cachedBlocks;
		let sBase = select(((p.startBlock + s) * blockStride + srcT) * vecH, srcT * vecH, isFinal);
		var ss = 0.0;
		var qd = 0.0;
		for (var i = tid; i < vecH; i += 128u) {
			var v: vec4<f32>;
			if (isFinal) { v = FinalX[sBase + i]; } else { v = Blocks[sBase + i]; }
			ss += dot(v, v);
			qd += dot(v, Queries[qBase + i]);
		}
		shA[tid] = ss;
		shB[tid] = qd;
		workgroupBarrier();
		for (var stride = 64u; stride > 0u; stride >>= 1u) {
			if (tid < stride) {
				shA[tid] += shA[tid + stride];
				shB[tid] += shB[tid + stride];
			}
			workgroupBarrier();
		}
		if (tid == 0u) {
			let invR = inverseSqrt(shA[0] / f32(p.hidden) + p.eps);
			stInvRms[s] = invR;
			stWts[s] = (shB[0] * invR) * scale;
		}
		workgroupBarrier();
	}

	if (tid == 0u) {
		var mx = stWts[0];
		for (var s = 1u; s < totalS; s++) { mx = max(mx, stWts[s]); }
		var denom = 0.0;
		for (var s = 0u; s < totalS; s++) {
			let e = exp(stWts[s] - mx);
			stWts[s] = e;
			denom += e;
		}
		let invD = 1.0 / denom;
		for (var s = 0u; s < totalS; s++) {
			stWts[s] = stWts[s] * invD * stInvRms[s];
		}
	}
	workgroupBarrier();

	let outBase = (q * p.numTokens + t) * vecH;
	for (var i = tid; i < vecH; i += 128u) {
		var acc = stWts[p.cachedBlocks] * FinalX[srcT * vecH + i];
		for (var s = 0u; s < p.cachedBlocks; s++) {
			acc += stWts[s] * Blocks[((p.startBlock + s) * blockStride + srcT) * vecH + i];
		}
		MessagesOut[outBase + i] = acc;
	}
}`;

/**
 * T-wide MessageGate Prep: builds RMS-normalized [norm(H), norm(M)] -> Hm[(g * T + t) * 2H].
 * Dispatch (numGates * 2, T, 1) (wg.x = 2*g + 0 for H, 2*g + 1 for M). Storage buffers: 3.
 */
const REAL_PREFILL_MSG_PREP_WGSL = /* wgsl */ `
struct MsgPrepParams {
	numTokens: u32,
	numGates: u32,
	hidden: u32,
	sharedH: u32,
	mGateOffset: u32,
	bf16Round: u32,
	eps: f32,
	_p0: u32,
}
@group(0) @binding(0) var<uniform> p: MsgPrepParams;
@group(0) @binding(1) var<storage, read> HIn: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> MIn: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> HmOut: array<vec4<f32>>;
${BF16_HELPERS_WGSL}
var<workgroup> shRed: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let g = wg.x >> 1u;
	let isM = (wg.x & 1u) != 0u;
	let t = wg.y;
	if (g >= p.numGates || t >= p.numTokens) { return; }
	let tid = lid.x;
	let vecH = p.hidden >> 2u;
	let hSlot = select(g, 0u, p.sharedH != 0u);
	let srcBase = select((hSlot * p.numTokens + t) * vecH, ((p.mGateOffset + g) * p.numTokens + t) * vecH, isM);
	let dstBase = ((g * p.numTokens + t) * 2u + select(0u, 1u, isM)) * vecH;

	var ss = 0.0;
	for (var i = tid; i < vecH; i += 128u) {
		let v = select(HIn[srcBase + i], MIn[srcBase + i], isM);
		ss += dot(v, v);
	}
	shRed[tid] = ss;
	workgroupBarrier();
	for (var s = 64u; s > 0u; s >>= 1u) {
		if (tid < s) { shRed[tid] += shRed[tid + s]; }
		workgroupBarrier();
	}
	let invR = inverseSqrt(shRed[0] / f32(p.hidden) + p.eps);
	let doRound = p.bf16Round != 0u;
	for (var i = tid; i < vecH; i += 128u) {
		var v = select(HIn[srcBase + i], MIn[srcBase + i], isM) * invR;
		if (doRound) {
			v = vec4<f32>(round_bf16_f32(v.x), round_bf16_f32(v.y), round_bf16_f32(v.z), round_bf16_f32(v.w));
		}
		HmOut[dstBase + i] = v;
	}
}`;

/**
 * T-wide MessageGate Down projection (8-token tiled weight reuse):
 *   Reads DownBf16 [G, R, 2H] once per 8 tokens, multiplies by Hm [G, T, 2H] -> Z [G, T, R].
 *   Dispatch (ceil(R / 4), G, ceil(T / 8)) with @workgroup_size(128, 1, 1) (4 rank rows x 32 lanes).
 *   Storage buffers: 3.
 */
const REAL_PREFILL_MSG_DOWN_WGSL = /* wgsl */ `
struct MsgDownParams {
	numTokens: u32,
	numGates: u32,
	gateRank: u32,
	inDim: u32, // 2 * H
	bf16Round: u32,
	_p0: u32,
	_p1: u32,
	_p2: u32,
}
@group(0) @binding(0) var<uniform> p: MsgDownParams;
@group(0) @binding(1) var<storage, read> Hm: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> DownBf16: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> ZOut: array<f32>;
${BF16_HELPERS_WGSL}
var<workgroup> shRed: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let sub = lid.x >> 5u;
	let lane = lid.x & 31u;
	let r = wg.x * 4u + sub;
	let g = wg.y;
	let t0 = wg.z * 8u;
	if (g >= p.numGates || t0 >= p.numTokens) { return; }
	let vecIn = p.inDim >> 2u;
	let tCount = min(8u, p.numTokens - t0);

	var acc: array<f32, 8>;
	for (var k = 0u; k < 8u; k++) { acc[k] = 0.0; }
	if (r < p.gateRank) {
		let wBase = (g * p.gateRank + r) * vecIn;
		let hmGateBase = g * p.numTokens * vecIn;
		for (var i = lane; i < vecIn; i += 32u) {
			let wp = DownBf16[wBase + i];
			let wv = vec4<f32>(unpack_bf16_lo(wp.x), unpack_bf16_hi(wp.x), unpack_bf16_lo(wp.y), unpack_bf16_hi(wp.y));
			for (var k = 0u; k < tCount; k++) {
				acc[k] += dot(wv, Hm[hmGateBase + (t0 + k) * vecIn + i]);
			}
		}
	}
	for (var k = 0u; k < tCount; k++) {
		shRed[lid.x] = acc[k];
		workgroupBarrier();
		for (var s = 16u; s > 0u; s >>= 1u) {
			if (lane < s) { shRed[lid.x] += shRed[lid.x + s]; }
			workgroupBarrier();
		}
		if (lane == 0u && r < p.gateRank) {
			let v = shRed[lid.x];
			ZOut[(g * p.numTokens + t0 + k) * p.gateRank + r] = select(v, round_bf16_f32(v), p.bf16Round != 0u);
		}
		workgroupBarrier();
	}
}`;

/**
 * Fused T-wide MessageGate Up + Mix + Post-RMSNorm (zero partials buffer, 1 dispatch):
 *   - Reads Z [G, T, R], HIn, MIn, FgBf16 (forget | gain), NormBf16 -> writes MsgMixed + NormedOut [G, T, H].
 *   - Both fused kernels need a storage barrier because the paired normalization reads change lanes in MixedTmp.
 *   - Dispatch (G, T, 1) with @workgroup_size(128, 1, 1). Requires R <= 64 and R % 2 == 0.
 *   - Storage buffers: 7.
 */
const REAL_PREFILL_MSG_UP_POSTNORM_WGSL = /* wgsl */ `
struct MsgUpPostParams {
	numTokens: u32,
	numGates: u32,
	hidden: u32,
	gateRank: u32,
	sharedH: u32,
	sharedNorm: u32,
	mGateOffset: u32,
	gainU32Offset: u32,
	eps: f32,
	_p0: u32,
	_p1: u32,
	_p2: u32,
}
@group(0) @binding(0) var<uniform> p: MsgUpPostParams;
@group(0) @binding(1) var<storage, read> ZIn: array<f32>;
@group(0) @binding(2) var<storage, read> HIn: array<f32>;
@group(0) @binding(3) var<storage, read> MIn: array<f32>;
@group(0) @binding(4) var<storage, read> FgBf16: array<u32>;
@group(0) @binding(5) var<storage, read> NormBf16: array<u32>;
@group(0) @binding(6) var<storage, read_write> MixedTmp: array<f32>;
@group(0) @binding(7) var<storage, read_write> NormedOut: array<f32>;
${BF16_HELPERS_WGSL}
var<workgroup> shZ: array<f32, 64>;
var<workgroup> shRed: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let g = wg.x;
	let t = wg.y;
	if (g >= p.numGates || t >= p.numTokens) { return; }
	let tid = lid.x;
	let R = p.gateRank;
	let H = p.hidden;
	if (tid < R) {
		shZ[tid] = ZIn[(g * p.numTokens + t) * R + tid];
	}
	workgroupBarrier();

	let pairs = R >> 1u;
	let hSlot = select(g, 0u, p.sharedH != 0u);
	let hBase = (hSlot * p.numTokens + t) * H;
	let mBase = ((p.mGateOffset + g) * p.numTokens + t) * H;
	let outBase = (g * p.numTokens + t) * H;

	var ss = 0.0;
	for (var j = tid; j < H; j += 128u) {
		let fBase = (g * H + j) * pairs;
		let gBase = p.gainU32Offset + fBase;
		var fAcc = 0.0;
		var gAcc = 0.0;
		for (var pi = 0u; pi < pairs; pi++) {
			let r0 = pi << 1u;
			let z0 = shZ[r0];
			let z1 = shZ[r0 + 1u];
			let fp = FgBf16[fBase + pi];
			let gp = FgBf16[gBase + pi];
			fAcc += unpack_bf16_lo(fp) * z0 + unpack_bf16_hi(fp) * z1;
			gAcc += unpack_bf16_lo(gp) * z0 + unpack_bf16_hi(gp) * z1;
		}
		let f = safe_tanh(fAcc);
		let ga = safe_tanh(gAcc);
		let mv = (1.0 - f) * HIn[hBase + j] + ga * MIn[mBase + j];
		MixedTmp[outBase + j] = mv;
		ss += mv * mv;
	}
	shRed[tid] = ss;
	storageBarrier();
	workgroupBarrier();
	for (var s = 64u; s > 0u; s >>= 1u) {
		if (tid < s) { shRed[tid] += shRed[tid + s]; }
		workgroupBarrier();
	}
	let invR = inverseSqrt(shRed[0] / f32(H) + p.eps);
	let nBase = select(g * (H >> 1u), 0u, p.sharedNorm != 0u);
	let hPairs = H >> 1u;
	for (var pi = tid; pi < hPairs; pi += 128u) {
		let np = NormBf16[nBase + pi];
		let j0 = pi << 1u;
		NormedOut[outBase + j0] = MixedTmp[outBase + j0] * invR * unpack_bf16_lo(np);
		NormedOut[outBase + j0 + 1u] = MixedTmp[outBase + j0 + 1u] * invR * unpack_bf16_hi(np);
	}
}`;

/**
 * T-wide BF16 Router Logits (8-token tiled weight reuse):
 *   Reads GateWeight [E, H] BF16 once per 8 tokens -> LogitsOut [T, E] F32.
 *   Dispatch (ceil(E / 4), ceil(T / 8), 1) with @workgroup_size(128, 1, 1). Storage buffers: 3.
 */
const REAL_PREFILL_ROUTER_LOGITS_WGSL = /* wgsl */ `
struct RouterLogitsParams { numTokens: u32, numExperts: u32, hidden: u32, _p0: u32 }
@group(0) @binding(0) var<uniform> p: RouterLogitsParams;
@group(0) @binding(1) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> WBf16: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> LogitsOut: array<f32>;
${BF16_HELPERS_WGSL}
var<workgroup> shRed: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let sub = lid.x >> 5u;
	let lane = lid.x & 31u;
	let e = wg.x * 4u + sub;
	let t0 = wg.y * 8u;
	if (t0 >= p.numTokens) { return; }
	let vecH = p.hidden >> 2u;
	let tCount = min(8u, p.numTokens - t0);

	var acc: array<f32, 8>;
	for (var k = 0u; k < 8u; k++) { acc[k] = 0.0; }
	if (e < p.numExperts) {
		let wBase = e * vecH;
		for (var i = lane; i < vecH; i += 32u) {
			let wp = WBf16[wBase + i];
			let wv = vec4<f32>(unpack_bf16_lo(wp.x), unpack_bf16_hi(wp.x), unpack_bf16_lo(wp.y), unpack_bf16_hi(wp.y));
			for (var k = 0u; k < tCount; k++) {
				acc[k] += dot(wv, X[(t0 + k) * vecH + i]);
			}
		}
	}
	for (var k = 0u; k < tCount; k++) {
		shRed[lid.x] = acc[k];
		workgroupBarrier();
		for (var s = 16u; s > 0u; s >>= 1u) {
			if (lane < s) { shRed[lid.x] += shRed[lid.x + s]; }
			workgroupBarrier();
		}
		if (lane == 0u && e < p.numExperts) {
			LogitsOut[(t0 + k) * p.numExperts + e] = shRed[lid.x];
		}
		workgroupBarrier();
	}
}`;

/**
 * T-wide Sigmoid + Bias TopK Router (matches `routerSigmoidBiasTopK` exact tie-breaking):
 *   Dispatch (T, 1, 1) with @workgroup_size(128, 1, 1). Requires E <= 128 and topK <= 32.
 *   Storage buffers: 4.
 */
const REAL_PREFILL_ROUTER_TOPK_WGSL = /* wgsl */ `
struct RouterTopKParams { numTokens: u32, numExperts: u32, topK: u32, routeScale: f32 }
@group(0) @binding(0) var<uniform> p: RouterTopKParams;
@group(0) @binding(1) var<storage, read> Logits: array<f32>;
@group(0) @binding(2) var<storage, read> Bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> IdsOut: array<u32>;
@group(0) @binding(4) var<storage, read_write> WtsOut: array<f32>;

var<workgroup> shVal: array<f32, 128>;
var<workgroup> shIdx: array<u32, 128>;
var<workgroup> shSelIdx: array<u32, 32>;
var<workgroup> shSelScore: array<f32, 32>;
var<workgroup> shBest: u32;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let t = wg.x;
	if (t >= p.numTokens) { return; }
	let e = lid.x;
	var score = 0.0;
	var key = -3.4028234e38;
	var alive = e < p.numExperts;
	if (alive) {
		let l = Logits[t * p.numExperts + e];
		score = 1.0 / (1.0 + exp(-l));
		key = score + Bias[e];
	}
	for (var k = 0u; k < p.topK; k++) {
		shVal[e] = select(-3.4028234e38, key, alive);
		shIdx[e] = e;
		workgroupBarrier();
		for (var s = 64u; s > 0u; s >>= 1u) {
			if (e < s) {
				let va = shVal[e];
				let vb = shVal[e + s];
				let ia = shIdx[e];
				let ib = shIdx[e + s];
				if (vb > va || (vb == va && ib < ia)) {
					shVal[e] = vb;
					shIdx[e] = ib;
				}
			}
			workgroupBarrier();
		}
		if (e == 0u) { shBest = shIdx[0]; }
		workgroupBarrier();
		let bi = shBest;
		if (e == bi) {
			alive = false;
			shSelIdx[k] = bi;
			shSelScore[k] = score;
		}
		workgroupBarrier();
	}
	if (e < p.topK) {
		var tot = 0.0;
		for (var k = 0u; k < p.topK; k++) { tot += shSelScore[k]; }
		let outIdx = t * p.topK + e;
		IdsOut[outIdx] = shSelIdx[e];
		WtsOut[outIdx] = (shSelScore[e] / (tot + 1e-20)) * p.routeScale;
	}
}`;

/** Pack [Q, K, V, R] into interleaved [T, nQ + 2*nKV + nR] for `kv35Multi.prep` (vec4 2D, 0-ULP). Storage buffers: 5. */
const REAL_PREFILL_PACK_KV35_PREP_WGSL = /* wgsl */ `
struct PackParams { tokens: u32, nQ: u32, nKV: u32, nR: u32 }
@group(0) @binding(0) var<uniform> p: PackParams;
@group(0) @binding(1) var<storage, read> Q: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> K: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> V: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> R: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> Out: array<vec4<u32>>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let t = gid.y;
	if (t >= p.tokens) { return; }
	let q4 = p.nQ >> 2u;
	let kv4 = p.nKV >> 2u;
	let r4 = p.nR >> 2u;
	let stride4 = q4 + 2u * kv4 + r4;
	let j = gid.x;
	if (j >= stride4) { return; }
	let outIdx = t * stride4 + j;
	if (j < q4) {
		Out[outIdx] = Q[t * q4 + j];
	} else if (j < q4 + kv4) {
		Out[outIdx] = K[t * kv4 + (j - q4)];
	} else if (j < q4 + 2u * kv4) {
		Out[outIdx] = V[t * kv4 + (j - q4 - kv4)];
	} else {
		Out[outIdx] = R[t * r4 + (j - q4 - 2u * kv4)];
	}
}`;

/** Copy `count` consecutive PosBlock8 KV35 slots across ring/linear buffers in 1 dispatch. Storage buffers: 4. */
export const REAL_PREFILL_COPY_KV35_SLOTS_WGSL = /* wgsl */ `
struct CopyKv35Params { count: u32, kvHeads: u32, srcStart: u32, srcRing: u32, dstStart: u32, dstRing: u32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<uniform> p: CopyKv35Params;
@group(0) @binding(1) var<storage, read> srcData: array<u32>;
@group(0) @binding(2) var<storage, read> srcMeta: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> dstData: array<u32>;
@group(0) @binding(4) var<storage, read_write> dstMeta: array<vec4<u32>>;

@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let i = wg.x;
	let h = wg.y;
	let lane = lid.x;
	let sp = select(p.srcStart + i, (p.srcStart + i) % p.srcRing, p.srcRing > 0u);
	let dp = select(p.dstStart + i, (p.dstStart + i) % p.dstRing, p.dstRing > 0u);
	let sHs = ((sp >> 3u) * p.kvHeads + h) * 8u + (sp & 7u);
	let dHs = ((dp >> 3u) * p.kvHeads + h) * 8u + (dp & 7u);
	if (lane < 24u) {
		dstData[dHs * 24u + lane] = srcData[sHs * 24u + lane];
	}
	if (lane == 0u) {
		dstMeta[dHs] = srcMeta[sHs];
	}
}`;

const REAL_PREFILL_ADD_INPLACE_WGSL = /* wgsl */ `
struct AddInplaceParams { countVec4: u32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> p: AddInplaceParams;
@group(0) @binding(1) var<storage, read_write> X: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> B: array<vec4<f32>>;
@compute @workgroup_size(128, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let i = gid.x;
	if (i >= p.countVec4) { return; }
	X[i] += B[i];
}`;

// ---------------------------------------------------------------------------
// Subgroup-32 Accelerated T-Wide Helper Shaders (strictly gated on subgroupSize == 32)
// ---------------------------------------------------------------------------

const SG32_HEADER_WGSL = `enable subgroups;
requires subgroup_id;
diagnostic(off, subgroup_uniformity);`;

/** Subgroup-32 Depth AttnRes: 256-thread 8x32 fast path (register-cached Query/CurX, subgroup-0 softmax, single-loop Pass 2 for vecH<=768) + portable WGSL §15.5 / vecH>768 fallback. */
export const REAL_PREFILL_ATTN_RES_SG32_WGSL = /* wgsl */ `${SG32_HEADER_WGSL}
struct AttnResParams {
	numTokens: u32,
	numStates: u32,
	numQueries: u32,
	hidden: u32,
	applyNorm: u32,
	eps: f32,
	_p0: u32,
	_p1: u32,
}
@group(0) @binding(0) var<uniform> p: AttnResParams;
@group(0) @binding(1) var<storage, read> Blocks: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> CurX: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> Query: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> NormW: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> Out: array<vec4<f32>>;

var<workgroup> shA: array<f32, 256>;
var<workgroup> shB: array<f32, 256>;
var<workgroup> stSS: array<f32, 16>;
var<workgroup> stQD: array<f32, 16>;
var<workgroup> stWts: array<f32, 16>;

@compute @workgroup_size(256, 1, 1)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_id) sgId: u32,
	@builtin(subgroup_invocation_id) sgLane: u32,
	@builtin(num_subgroups) sgCount: u32,
	@builtin(subgroup_size) sgSize: u32,
) {
	let q = wg.x;
	let t = wg.y;
	let vecH = p.hidden >> 2u;
	if (q >= p.numQueries || t >= p.numTokens || p.numStates == 0u || p.numStates > 16u || vecH == 0u) { return; }
	let tid = lid.x;
	let qBase = q * vecH;
	let lastS = p.numStates - 1u;
	let scale = inverseSqrt(f32(p.hidden));
	let nSg = min(sgCount, 256u);
	let fixedSg32 = sgCount == 8u && sgSize == 32u;

	if (fixedSg32 && vecH <= 768u) {
		let laneTid = sgId * 32u + sgLane;
		let curBase = t * vecH;
		let i0 = laneTid;
		let i1 = laneTid + 256u;
		let i2 = laneTid + 512u;
		let ok0 = i0 < vecH;
		let ok1 = i1 < vecH;
		let ok2 = i2 < vecH;
		var qv0 = vec4<f32>(0.0);
		var qv1 = vec4<f32>(0.0);
		var qv2 = vec4<f32>(0.0);
		var cv0 = vec4<f32>(0.0);
		var cv1 = vec4<f32>(0.0);
		var cv2 = vec4<f32>(0.0);
		if (ok0) { qv0 = Query[qBase + i0]; cv0 = CurX[curBase + i0]; }
		if (ok1) { qv1 = Query[qBase + i1]; cv1 = CurX[curBase + i1]; }
		if (ok2) { qv2 = Query[qBase + i2]; cv2 = CurX[curBase + i2]; }

		for (var s = 0u; s < lastS; s++) {
			let sBase = (s * p.numTokens + t) * vecH;
			var ss = 0.0;
			var qd = 0.0;
			if (ok0) { let v = Blocks[sBase + i0]; ss += dot(v, v); qd += dot(v, qv0); }
			if (ok1) { let v = Blocks[sBase + i1]; ss += dot(v, v); qd += dot(v, qv1); }
			if (ok2) { let v = Blocks[sBase + i2]; ss += dot(v, v); qd += dot(v, qv2); }
			let sSum = subgroupAdd(ss);
			let qSum = subgroupAdd(qd);
			if (sgLane == 0u) {
				shA[s * 8u + sgId] = sSum;
				shB[s * 8u + sgId] = qSum;
			}
		}
		{
			var ss = 0.0;
			var qd = 0.0;
			if (ok0) { ss += dot(cv0, cv0); qd += dot(cv0, qv0); }
			if (ok1) { ss += dot(cv1, cv1); qd += dot(cv1, qv1); }
			if (ok2) { ss += dot(cv2, cv2); qd += dot(cv2, qv2); }
			let sSum = subgroupAdd(ss);
			let qSum = subgroupAdd(qd);
			if (sgLane == 0u) {
				shA[lastS * 8u + sgId] = sSum;
				shB[lastS * 8u + sgId] = qSum;
			}
		}
		workgroupBarrier();

		if (sgId == 0u) {
			let live = sgLane < p.numStates;
			var invR = 0.0;
			var w = -3.4028234e+38;
			if (live) {
				let b = sgLane * 8u;
				let totSS = (shA[b + 0u] + shA[b + 1u] + shA[b + 2u] + shA[b + 3u])
					+ (shA[b + 4u] + shA[b + 5u] + shA[b + 6u] + shA[b + 7u]);
				let totQD = (shB[b + 0u] + shB[b + 1u] + shB[b + 2u] + shB[b + 3u])
					+ (shB[b + 4u] + shB[b + 5u] + shB[b + 6u] + shB[b + 7u]);
				invR = inverseSqrt(totSS / f32(p.hidden) + p.eps);
				w = (totQD * invR) * scale;
			}
			let mx = subgroupMax(w);
			let e = select(0.0, exp(w - mx), live);
			let denom = subgroupAdd(e);
			let invD = 1.0 / denom;
			if (live) { stWts[sgLane] = e * invD * invR; }
		}
		workgroupBarrier();

		let wLast = stWts[lastS];
		var r0 = wLast * cv0;
		var r1 = wLast * cv1;
		var r2 = wLast * cv2;
		for (var s = 0u; s < lastS; s++) {
			let w = stWts[s];
			let sBase = (s * p.numTokens + t) * vecH;
			if (ok0) { r0 += w * Blocks[sBase + i0]; }
			if (ok1) { r1 += w * Blocks[sBase + i1]; }
			if (ok2) { r2 += w * Blocks[sBase + i2]; }
		}
		let outBase = (q * p.numTokens + t) * vecH;
		if (p.applyNorm == 0u) {
			if (ok0) { Out[outBase + i0] = r0; }
			if (ok1) { Out[outBase + i1] = r1; }
			if (ok2) { Out[outBase + i2] = r2; }
			return;
		}
		var outSS = 0.0;
		if (ok0) { outSS += dot(r0, r0); }
		if (ok1) { outSS += dot(r1, r1); }
		if (ok2) { outSS += dot(r2, r2); }
		let oSum = subgroupAdd(outSS);
		if (sgLane == 0u) { shA[sgId] = oSum; }
		workgroupBarrier();
		let totOut = (shA[0u] + shA[1u] + shA[2u] + shA[3u])
			+ (shA[4u] + shA[5u] + shA[6u] + shA[7u]);
		let invOut = inverseSqrt(totOut / f32(p.hidden) + p.eps);
		if (ok0) { Out[outBase + i0] = r0 * invOut * NormW[qBase + i0]; }
		if (ok1) { Out[outBase + i1] = r1 * invOut * NormW[qBase + i1]; }
		if (ok2) { Out[outBase + i2] = r2 * invOut * NormW[qBase + i2]; }
		return;
	}

	if (sgCount <= 8u) {
		if (sgCount < 8u) {
			if (tid < 128u) { shA[tid] = 0.0; shB[tid] = 0.0; }
			workgroupBarrier();
		}
		for (var s = 0u; s < p.numStates; s++) {
			let isCur = s == lastS;
			let sBase = select((s * p.numTokens + t) * vecH, t * vecH, isCur);
			var ss = 0.0;
			var qd = 0.0;
			for (var i = tid; i < vecH; i += 256u) {
				var v: vec4<f32>;
				if (isCur) { v = CurX[sBase + i]; } else { v = Blocks[sBase + i]; }
				ss += dot(v, v);
				qd += dot(v, Query[qBase + i]);
			}
			let sSum = subgroupAdd(ss);
			let qSum = subgroupAdd(qd);
			if (subgroupElect() && sgId < 8u) {
				shA[s * 8u + sgId] = sSum;
				shB[s * 8u + sgId] = qSum;
			}
		}
		workgroupBarrier();
	} else {
		for (var s = 0u; s < p.numStates; s++) {
			let isCur = s == lastS;
			let sBase = select((s * p.numTokens + t) * vecH, t * vecH, isCur);
			var ss = 0.0;
			var qd = 0.0;
			for (var i = tid; i < vecH; i += 256u) {
				var v: vec4<f32>;
				if (isCur) { v = CurX[sBase + i]; } else { v = Blocks[sBase + i]; }
				ss += dot(v, v);
				qd += dot(v, Query[qBase + i]);
			}
			let sSum = subgroupAdd(ss);
			let qSum = subgroupAdd(qd);
			shA[tid] = 0.0;
			shB[tid] = 0.0;
			workgroupBarrier();
			if (subgroupElect() && sgId < 256u) {
				shA[sgId] = sSum;
				shB[sgId] = qSum;
			}
			workgroupBarrier();
			if (tid == 0u) {
				var ts = 0.0;
				var tq = 0.0;
				for (var k = 0u; k < nSg; k++) {
					ts += shA[k];
					tq += shB[k];
				}
				stSS[s] = ts;
				stQD[s] = tq;
			}
			workgroupBarrier();
		}
	}

	if (tid == 0u) {
		var invRms: array<f32, 16>;
		var mx = 0.0;
		for (var s = 0u; s < p.numStates; s++) {
			var totSS = 0.0;
			var totQD = 0.0;
			if (sgCount <= 8u) {
				let b = s * 8u;
				for (var k = 0u; k < sgCount; k++) {
					totSS += shA[b + k];
					totQD += shB[b + k];
				}
			} else {
				totSS = stSS[s];
				totQD = stQD[s];
			}
			let invR = inverseSqrt(totSS / f32(p.hidden) + p.eps);
			invRms[s] = invR;
			let w = (totQD * invR) * scale;
			stWts[s] = w;
			if (s == 0u) { mx = w; } else { mx = max(mx, w); }
		}
		var denom = 0.0;
		for (var s = 0u; s < p.numStates; s++) {
			let e = exp(stWts[s] - mx);
			stWts[s] = e;
			denom += e;
		}
		let invD = 1.0 / denom;
		for (var s = 0u; s < p.numStates; s++) {
			stWts[s] = stWts[s] * invD * invRms[s];
		}
	}
	workgroupBarrier();

	let outBase = (q * p.numTokens + t) * vecH;
	if (p.applyNorm == 0u) {
		for (var i = tid; i < vecH; i += 256u) {
			var acc = stWts[lastS] * CurX[t * vecH + i];
			for (var s = 0u; s < lastS; s++) {
				acc += stWts[s] * Blocks[(s * p.numTokens + t) * vecH + i];
			}
			Out[outBase + i] = acc;
		}
		return;
	}

	var outSS = 0.0;
	for (var i = tid; i < vecH; i += 256u) {
		var acc = stWts[lastS] * CurX[t * vecH + i];
		for (var s = 0u; s < lastS; s++) {
			acc += stWts[s] * Blocks[(s * p.numTokens + t) * vecH + i];
		}
		Out[outBase + i] = acc;
		outSS += dot(acc, acc);
	}
	let sSum = subgroupAdd(outSS);
	if (sgCount != 8u) {
		shA[tid] = 0.0;
		workgroupBarrier();
	}
	if (subgroupElect() && sgId < 256u) { shA[sgId] = sSum; }
	workgroupBarrier();
	var totOut = 0.0;
	for (var k = 0u; k < nSg; k++) { totOut += shA[k]; }
	let invOut = inverseSqrt(totOut / f32(p.hidden) + p.eps);
	for (var i = tid; i < vecH; i += 256u) {
		Out[outBase + i] = Out[outBase + i] * invOut * NormW[qBase + i];
	}
}`;

/** Subgroup-32 Cross-Pass AttnRes: zero barriers inside state loop on 4x32 + safe fallback for any WGSL §15.5 layout. */
export const REAL_PREFILL_CROSS_PASS_SG32_WGSL = /* wgsl */ `${SG32_HEADER_WGSL}
struct CrossPassParams {
	numTokens: u32,
	startBlock: u32,
	cachedBlocks: u32,
	numQueries: u32,
	hidden: u32,
	eps: f32,
	queryOffset: u32,
	packedSrcLayout: u32,
}
@group(0) @binding(0) var<uniform> p: CrossPassParams;
@group(0) @binding(1) var<storage, read> Blocks: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> FinalX: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> Queries: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> MessagesOut: array<vec4<f32>>;

var<workgroup> shA: array<f32, 128>;
var<workgroup> shB: array<f32, 128>;
var<workgroup> stSS: array<f32, 16>;
var<workgroup> stQD: array<f32, 16>;
var<workgroup> stWts: array<f32, 16>;

@compute @workgroup_size(128, 1, 1)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_id) sgId: u32,
	@builtin(num_subgroups) sgCount: u32,
) {
	let q = wg.x;
	let t = wg.y;
	if (q >= p.numQueries || t >= p.numTokens) { return; }
	let tid = lid.x;
	let vecH = p.hidden >> 2u;
	let qBase = (p.queryOffset + q) * vecH;
	let srcStrideRaw = p.packedSrcLayout & 0xffffu;
	let blockStride = select(srcStrideRaw, p.numTokens, srcStrideRaw == 0u);
	let srcT = (p.packedSrcLayout >> 16u) + t;
	let totalS = p.cachedBlocks + 1u;
	let scale = inverseSqrt(f32(p.hidden));
	let nSg = min(sgCount, 128u);

	if (sgCount <= 4u) {
		if (sgCount < 4u) {
			if (tid < 64u) { shA[tid] = 0.0; shB[tid] = 0.0; }
			workgroupBarrier();
		}
		for (var s = 0u; s < totalS; s++) {
			let isFinal = s == p.cachedBlocks;
			let sBase = select(((p.startBlock + s) * blockStride + srcT) * vecH, srcT * vecH, isFinal);
			var ss = 0.0;
			var qd = 0.0;
			for (var i = tid; i < vecH; i += 128u) {
				var v: vec4<f32>;
				if (isFinal) { v = FinalX[sBase + i]; } else { v = Blocks[sBase + i]; }
				ss += dot(v, v);
				qd += dot(v, Queries[qBase + i]);
			}
			let sSum = subgroupAdd(ss);
			let qSum = subgroupAdd(qd);
			if (subgroupElect() && sgId < 4u) {
				shA[s * 4u + sgId] = sSum;
				shB[s * 4u + sgId] = qSum;
			}
		}
		workgroupBarrier();
	} else {
		for (var s = 0u; s < totalS; s++) {
			let isFinal = s == p.cachedBlocks;
			let sBase = select(((p.startBlock + s) * blockStride + srcT) * vecH, srcT * vecH, isFinal);
			var ss = 0.0;
			var qd = 0.0;
			for (var i = tid; i < vecH; i += 128u) {
				var v: vec4<f32>;
				if (isFinal) { v = FinalX[sBase + i]; } else { v = Blocks[sBase + i]; }
				ss += dot(v, v);
				qd += dot(v, Queries[qBase + i]);
			}
			let sSum = subgroupAdd(ss);
			let qSum = subgroupAdd(qd);
			shA[tid] = 0.0;
			shB[tid] = 0.0;
			workgroupBarrier();
			if (subgroupElect() && sgId < 128u) {
				shA[sgId] = sSum;
				shB[sgId] = qSum;
			}
			workgroupBarrier();
			if (tid == 0u) {
				var ts = 0.0;
				var tq = 0.0;
				for (var k = 0u; k < nSg; k++) {
					ts += shA[k];
					tq += shB[k];
				}
				stSS[s] = ts;
				stQD[s] = tq;
			}
			workgroupBarrier();
		}
	}

	if (tid == 0u) {
		var invRms: array<f32, 16>;
		var mx = 0.0;
		for (var s = 0u; s < totalS; s++) {
			var totSS = 0.0;
			var totQD = 0.0;
			if (sgCount == 4u) {
				let b = s * 4u;
				totSS = shA[b] + shA[b + 1u] + shA[b + 2u] + shA[b + 3u];
				totQD = shB[b] + shB[b + 1u] + shB[b + 2u] + shB[b + 3u];
			} else if (sgCount < 4u) {
				let b = s * 4u;
				for (var k = 0u; k < sgCount; k++) {
					totSS += shA[b + k];
					totQD += shB[b + k];
				}
			} else {
				totSS = stSS[s];
				totQD = stQD[s];
			}
			let invR = inverseSqrt(totSS / f32(p.hidden) + p.eps);
			invRms[s] = invR;
			let w = (totQD * invR) * scale;
			stWts[s] = w;
			if (s == 0u) { mx = w; } else { mx = max(mx, w); }
		}
		var denom = 0.0;
		for (var s = 0u; s < totalS; s++) {
			let e = exp(stWts[s] - mx);
			stWts[s] = e;
			denom += e;
		}
		let invD = 1.0 / denom;
		for (var s = 0u; s < totalS; s++) {
			stWts[s] = stWts[s] * invD * invRms[s];
		}
	}
	workgroupBarrier();

	let outBase = (q * p.numTokens + t) * vecH;
	for (var i = tid; i < vecH; i += 128u) {
		var acc = stWts[p.cachedBlocks] * FinalX[srcT * vecH + i];
		for (var s = 0u; s < p.cachedBlocks; s++) {
			acc += stWts[s] * Blocks[((p.startBlock + s) * blockStride + srcT) * vecH + i];
		}
		MessagesOut[outBase + i] = acc;
	}
}`;

/** Subgroup-32 MessageGate Prep: 1 barrier on 4x32 + safe num_subgroups reduction for any WGSL §15.5 layout. */
export const REAL_PREFILL_MSG_PREP_SG32_WGSL = /* wgsl */ `${SG32_HEADER_WGSL}
struct MsgPrepParams {
	numTokens: u32,
	numGates: u32,
	hidden: u32,
	sharedH: u32,
	mGateOffset: u32,
	bf16Round: u32,
	eps: f32,
	_p0: u32,
}
@group(0) @binding(0) var<uniform> p: MsgPrepParams;
@group(0) @binding(1) var<storage, read> HIn: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> MIn: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> HmOut: array<vec4<f32>>;
${BF16_HELPERS_WGSL}
var<workgroup> shRed: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_id) sgId: u32,
	@builtin(num_subgroups) sgCount: u32,
) {
	let g = wg.x >> 1u;
	let isM = (wg.x & 1u) != 0u;
	let t = wg.y;
	if (g >= p.numGates || t >= p.numTokens) { return; }
	let tid = lid.x;
	let vecH = p.hidden >> 2u;
	let hSlot = select(g, 0u, p.sharedH != 0u);
	let srcBase = select((hSlot * p.numTokens + t) * vecH, ((p.mGateOffset + g) * p.numTokens + t) * vecH, isM);
	let dstBase = ((g * p.numTokens + t) * 2u + select(0u, 1u, isM)) * vecH;
	let doRound = p.bf16Round != 0u;
	let nSg = min(sgCount, 128u);

	if (vecH <= 640u) {
		var r0 = vec4<f32>(0.0);
		var r1 = vec4<f32>(0.0);
		var r2 = vec4<f32>(0.0);
		var r3 = vec4<f32>(0.0);
		var r4 = vec4<f32>(0.0);
		var ss = 0.0;
		if (isM) {
			if (tid < vecH) { r0 = MIn[srcBase + tid]; ss += dot(r0, r0); }
			if (tid + 128u < vecH) { r1 = MIn[srcBase + tid + 128u]; ss += dot(r1, r1); }
			if (tid + 256u < vecH) { r2 = MIn[srcBase + tid + 256u]; ss += dot(r2, r2); }
			if (tid + 384u < vecH) { r3 = MIn[srcBase + tid + 384u]; ss += dot(r3, r3); }
			if (tid + 512u < vecH) { r4 = MIn[srcBase + tid + 512u]; ss += dot(r4, r4); }
		} else {
			if (tid < vecH) { r0 = HIn[srcBase + tid]; ss += dot(r0, r0); }
			if (tid + 128u < vecH) { r1 = HIn[srcBase + tid + 128u]; ss += dot(r1, r1); }
			if (tid + 256u < vecH) { r2 = HIn[srcBase + tid + 256u]; ss += dot(r2, r2); }
			if (tid + 384u < vecH) { r3 = HIn[srcBase + tid + 384u]; ss += dot(r3, r3); }
			if (tid + 512u < vecH) { r4 = HIn[srcBase + tid + 512u]; ss += dot(r4, r4); }
		}
		let sSum = subgroupAdd(ss);
		if (sgCount != 4u) {
			shRed[tid] = 0.0;
			workgroupBarrier();
		}
		if (subgroupElect() && sgId < 128u) { shRed[sgId] = sSum; }
		workgroupBarrier();
		var totSS = 0.0;
		if (sgCount == 4u) {
			totSS = shRed[0] + shRed[1] + shRed[2] + shRed[3];
		} else {
			for (var k = 0u; k < nSg; k++) { totSS += shRed[k]; }
		}
		let invR = inverseSqrt(totSS / f32(p.hidden) + p.eps);
		if (tid < vecH) {
			var v = r0 * invR;
			if (doRound) { v = vec4<f32>(round_bf16_f32(v.x), round_bf16_f32(v.y), round_bf16_f32(v.z), round_bf16_f32(v.w)); }
			HmOut[dstBase + tid] = v;
		}
		if (tid + 128u < vecH) {
			var v = r1 * invR;
			if (doRound) { v = vec4<f32>(round_bf16_f32(v.x), round_bf16_f32(v.y), round_bf16_f32(v.z), round_bf16_f32(v.w)); }
			HmOut[dstBase + tid + 128u] = v;
		}
		if (tid + 256u < vecH) {
			var v = r2 * invR;
			if (doRound) { v = vec4<f32>(round_bf16_f32(v.x), round_bf16_f32(v.y), round_bf16_f32(v.z), round_bf16_f32(v.w)); }
			HmOut[dstBase + tid + 256u] = v;
		}
		if (tid + 384u < vecH) {
			var v = r3 * invR;
			if (doRound) { v = vec4<f32>(round_bf16_f32(v.x), round_bf16_f32(v.y), round_bf16_f32(v.z), round_bf16_f32(v.w)); }
			HmOut[dstBase + tid + 384u] = v;
		}
		if (tid + 512u < vecH) {
			var v = r4 * invR;
			if (doRound) { v = vec4<f32>(round_bf16_f32(v.x), round_bf16_f32(v.y), round_bf16_f32(v.z), round_bf16_f32(v.w)); }
			HmOut[dstBase + tid + 512u] = v;
		}
		return;
	}

	var ss = 0.0;
	for (var i = tid; i < vecH; i += 128u) {
		var v: vec4<f32>;
		if (isM) { v = MIn[srcBase + i]; } else { v = HIn[srcBase + i]; }
		ss += dot(v, v);
	}
	let sSum = subgroupAdd(ss);
	if (sgCount != 4u) {
		shRed[tid] = 0.0;
		workgroupBarrier();
	}
	if (subgroupElect() && sgId < 128u) { shRed[sgId] = sSum; }
	workgroupBarrier();
	var totSS = 0.0;
	if (sgCount == 4u) {
		totSS = shRed[0] + shRed[1] + shRed[2] + shRed[3];
	} else {
		for (var k = 0u; k < nSg; k++) { totSS += shRed[k]; }
	}
	let invR = inverseSqrt(totSS / f32(p.hidden) + p.eps);
	for (var i = tid; i < vecH; i += 128u) {
		var v: vec4<f32>;
		if (isM) { v = MIn[srcBase + i] * invR; } else { v = HIn[srcBase + i] * invR; }
		if (doRound) {
			v = vec4<f32>(round_bf16_f32(v.x), round_bf16_f32(v.y), round_bf16_f32(v.z), round_bf16_f32(v.w));
		}
		HmOut[dstBase + i] = v;
	}
}`;

function emitSg32UnbranchedBf16DotLoops(
	weightBuf: string,
	inBuf: string,
	baseVar: string,
	idxVar: string,
	strideVar: string,
): string {
	const cases: string[] = [];
	for (let t = 8; t >= 1; t--) {
		const hdr = t === 8 ? "\t\t\tif (tCount == 8u) {" : t > 1 ? `\t\t\t} else if (tCount == ${t}u) {` : "\t\t\t} else {";
		const dots: string[] = [];
		for (let k = 0; k < t; k++) {
			const off = k === 0 ? idxVar : k === 1 ? `${idxVar} + ${strideVar}` : `${idxVar} + ${k}u * ${strideVar}`;
			dots.push(`\t\t\t\t\ta${k} += dot(wv, ${inBuf}[${off}]);`);
		}
		cases.push(
			`${hdr}\n` +
			`\t\t\t\tfor (var i = lane; i < ${strideVar}; i += 32u) {\n` +
			`\t\t\t\t\tlet wp = ${weightBuf}[wBase + i];\n` +
			`\t\t\t\t\tlet wv = vec4<f32>(unpack_bf16_lo(wp.x), unpack_bf16_hi(wp.x), unpack_bf16_lo(wp.y), unpack_bf16_hi(wp.y));\n` +
			`\t\t\t\t\tlet ${idxVar} = ${baseVar} + i;\n` +
			dots.join("\n") + "\n" +
			`\t\t\t\t}`,
		);
	}
	return cases.join("\n") + "\n\t\t\t}";
}

/** Subgroup-32 MessageGate Down projection: 0 barriers on full 4x32 + uniform workgroup fallback for partial subgroups. */
export const REAL_PREFILL_MSG_DOWN_SG32_WGSL = /* wgsl */ `${SG32_HEADER_WGSL}
struct MsgDownParams {
	numTokens: u32,
	numGates: u32,
	gateRank: u32,
	inDim: u32,
	bf16Round: u32,
	_p0: u32,
	_p1: u32,
	_p2: u32,
}
@group(0) @binding(0) var<uniform> p: MsgDownParams;
@group(0) @binding(1) var<storage, read> Hm: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> DownBf16: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> ZOut: array<f32>;
${BF16_HELPERS_WGSL}
var<workgroup> shDot: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_invocation_id) lane: u32,
	@builtin(subgroup_id) sub: u32,
	@builtin(subgroup_size) sgSize: u32,
	@builtin(num_subgroups) sgCount: u32,
) {
	let g = wg.y;
	let t0 = wg.z * 8u;
	if (g >= p.numGates || t0 >= p.numTokens) { return; }
	let vecIn = p.inDim >> 2u;
	let tCount = min(8u, p.numTokens - t0);
	let doR = p.bf16Round != 0u;

	if (sgSize == 32u && sgCount == 4u) {
		let r = wg.x * 4u + sub;
		if (r < p.gateRank) {
			let wBase = (g * p.gateRank + r) * vecIn;
			let hmBase = (g * p.numTokens + t0) * vecIn;
			var a0 = 0.0; var a1 = 0.0; var a2 = 0.0; var a3 = 0.0;
			var a4 = 0.0; var a5 = 0.0; var a6 = 0.0; var a7 = 0.0;
${emitSg32UnbranchedBf16DotLoops("DownBf16", "Hm", "hmBase", "hb", "vecIn")}
			let s0 = subgroupAdd(a0); let s1 = subgroupAdd(a1); let s2 = subgroupAdd(a2); let s3 = subgroupAdd(a3);
			let s4 = subgroupAdd(a4); let s5 = subgroupAdd(a5); let s6 = subgroupAdd(a6); let s7 = subgroupAdd(a7);
			if (subgroupElect()) {
				let zb = (g * p.numTokens + t0) * p.gateRank + r;
				ZOut[zb] = select(s0, round_bf16_f32(s0), doR);
				if (tCount > 1u) { ZOut[zb + p.gateRank] = select(s1, round_bf16_f32(s1), doR); }
				if (tCount > 2u) { ZOut[zb + 2u * p.gateRank] = select(s2, round_bf16_f32(s2), doR); }
				if (tCount > 3u) { ZOut[zb + 3u * p.gateRank] = select(s3, round_bf16_f32(s3), doR); }
				if (tCount > 4u) { ZOut[zb + 4u * p.gateRank] = select(s4, round_bf16_f32(s4), doR); }
				if (tCount > 5u) { ZOut[zb + 5u * p.gateRank] = select(s5, round_bf16_f32(s5), doR); }
				if (tCount > 6u) { ZOut[zb + 6u * p.gateRank] = select(s6, round_bf16_f32(s6), doR); }
				if (tCount > 7u) { ZOut[zb + 7u * p.gateRank] = select(s7, round_bf16_f32(s7), doR); }
			}
		}
	} else {
		let rowLoc = lid.x >> 5u;
		let l = lid.x & 31u;
		let r = wg.x * 4u + rowLoc;
		let inRow = r < p.gateRank;
		var acc: array<f32, 8>;
		for (var k = 0u; k < 8u; k++) { acc[k] = 0.0; }
		if (inRow) {
			let wBase = (g * p.gateRank + r) * vecIn;
			let hmBase = (g * p.numTokens + t0) * vecIn;
			for (var i = l; i < vecIn; i += 32u) {
				let wp = DownBf16[wBase + i];
				let wv = vec4<f32>(unpack_bf16_lo(wp.x), unpack_bf16_hi(wp.x), unpack_bf16_lo(wp.y), unpack_bf16_hi(wp.y));
				let hb = hmBase + i;
				for (var k = 0u; k < tCount; k++) {
					acc[k] += dot(wv, Hm[hb + k * vecIn]);
				}
			}
		}
		for (var k = 0u; k < tCount; k++) {
			shDot[lid.x] = acc[k];
			workgroupBarrier();
			for (var s = 16u; s > 0u; s >>= 1u) {
				if (l < s) { shDot[lid.x] += shDot[lid.x + s]; }
				workgroupBarrier();
			}
			if (l == 0u && inRow) {
				let v = shDot[lid.x];
				ZOut[(g * p.numTokens + t0 + k) * p.gateRank + r] = select(v, round_bf16_f32(v), doR);
			}
			workgroupBarrier();
		}
	}
}`;

/** Occupancy-aware tileT (1, 2, or 4) subgroup-32 MessageGate Up + Mix + Post-RMSNorm (safe on any WGSL §15.5 layout). */
export function realPrefillMsgUpPostNormSg32WGSL(tileT: 1 | 2 | 4): string {
	const ks = Array.from({ length: tileT }, (_, i) => i);
	const fullLoop = `for (var pi = 0u; pi < pairs; pi++) {
			let fp = FgBf16[fBase + pi];
			let gp = FgBf16[gBase + pi];
			let f0 = unpack_bf16_lo(fp); let f1 = unpack_bf16_hi(fp);
			let g0 = unpack_bf16_lo(gp); let g1 = unpack_bf16_hi(gp);
			let r0 = pi << 1u;
			${ks.map((k) => `{ let z0 = shZ[${k * 64}u + r0]; let z1 = shZ[${k * 64}u + r0 + 1u]; fA_${k} += f0 * z0 + f1 * z1; gA_${k} += g0 * z0 + g1 * z1; }`).join("\n\t\t\t")}
		}
		${ks.map((k) => `{
			let f = safe_tanh(fA_${k}); let ga = safe_tanh(gA_${k});
			let mv = (1.0 - f) * HIn[hGateBase + (t0 + ${k}u) * H + j] + ga * MIn[mGateBase + (t0 + ${k}u) * H + j];
			MixedTmp[oGateBase + (t0 + ${k}u) * H + j] = mv;
			ss_${k} += mv * mv;
		}`).join("\n\t\t")}`;
	const tailLoop = tileT === 1 ? fullLoop : `if (tCount == ${tileT}u) {
			${fullLoop}
		} else {
			for (var pi = 0u; pi < pairs; pi++) {
				let fp = FgBf16[fBase + pi];
				let gp = FgBf16[gBase + pi];
				let f0 = unpack_bf16_lo(fp); let f1 = unpack_bf16_hi(fp);
				let g0 = unpack_bf16_lo(gp); let g1 = unpack_bf16_hi(gp);
				let r0 = pi << 1u;
				${ks.map((k) => `if (${k}u < tCount) { let z0 = shZ[${k * 64}u + r0]; let z1 = shZ[${k * 64}u + r0 + 1u]; fA_${k} += f0 * z0 + f1 * z1; gA_${k} += g0 * z0 + g1 * z1; }`).join("\n\t\t\t\t")}
			}
			${ks.map((k) => `if (${k}u < tCount) {
				let f = safe_tanh(fA_${k}); let ga = safe_tanh(gA_${k});
				let mv = (1.0 - f) * HIn[hGateBase + (t0 + ${k}u) * H + j] + ga * MIn[mGateBase + (t0 + ${k}u) * H + j];
				MixedTmp[oGateBase + (t0 + ${k}u) * H + j] = mv;
				ss_${k} += mv * mv;
			}`).join("\n\t\t\t")}
		}`;
	return `${SG32_HEADER_WGSL}
struct MsgUpPostParams {
	numTokens: u32,
	numGates: u32,
	hidden: u32,
	gateRank: u32,
	sharedH: u32,
	sharedNorm: u32,
	mGateOffset: u32,
	gainU32Offset: u32,
	eps: f32,
	_p0: u32,
	_p1: u32,
	_p2: u32,
}
@group(0) @binding(0) var<uniform> p: MsgUpPostParams;
@group(0) @binding(1) var<storage, read> ZIn: array<f32>;
@group(0) @binding(2) var<storage, read> HIn: array<f32>;
@group(0) @binding(3) var<storage, read> MIn: array<f32>;
@group(0) @binding(4) var<storage, read> FgBf16: array<u32>;
@group(0) @binding(5) var<storage, read> NormBf16: array<u32>;
@group(0) @binding(6) var<storage, read_write> MixedTmp: array<f32>;
@group(0) @binding(7) var<storage, read_write> NormedOut: array<f32>;
${BF16_HELPERS_WGSL}
var<workgroup> shZ: array<f32, ${tileT * 64}>;
var<workgroup> shRed: array<f32, ${tileT * 128}>;

@compute @workgroup_size(128, 1, 1)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_id) sgId: u32,
	@builtin(num_subgroups) sgCount: u32,
) {
	let g = wg.x;
	let t0 = wg.y * ${tileT}u;
	if (g >= p.numGates || t0 >= p.numTokens) { return; }
	let tid = lid.x;
	let R = p.gateRank;
	let H = p.hidden;
	let tCount = min(${tileT}u, p.numTokens - t0);
	for (var idx = tid; idx < tCount * R; idx += 128u) {
		let tk = idx / R;
		let rk = idx - tk * R;
		shZ[tk * 64u + rk] = ZIn[(g * p.numTokens + t0 + tk) * R + rk];
	}
	if (sgCount != 4u) {
		${ks.map((k) => `shRed[${k * 128}u + tid] = 0.0;`).join(" ")}
	}
	workgroupBarrier();

	let pairs = R >> 1u;
	let hSlot = select(g, 0u, p.sharedH != 0u);
	let hGateBase = hSlot * p.numTokens * H;
	let mGateBase = (p.mGateOffset + g) * p.numTokens * H;
	let oGateBase = g * p.numTokens * H;
	${ks.map((k) => `var ss_${k} = 0.0;`).join(" ")}
	for (var j = tid; j < H; j += 128u) {
		let fBase = (g * H + j) * pairs;
		let gBase = p.gainU32Offset + fBase;
		${ks.map((k) => `var fA_${k} = 0.0; var gA_${k} = 0.0;`).join(" ")}
		${tailLoop}
	}
	${ks.map((k) => `{ let s = subgroupAdd(ss_${k}); if (subgroupElect() && sgId < 128u) { shRed[${k * 128}u + sgId] = s; } }`).join("\n\t")}
	storageBarrier();
	workgroupBarrier();

	let nBase = select(g * (H >> 1u), 0u, p.sharedNorm != 0u);
	let hPairs = H >> 1u;
	let nSg = min(sgCount, 128u);
	${ks.map((k) => `var tot_${k} = 0.0;
	if (sgCount == 4u) {
		tot_${k} = shRed[${k * 128}u] + shRed[${k * 128 + 1}u] + shRed[${k * 128 + 2}u] + shRed[${k * 128 + 3}u];
	} else {
		for (var si = 0u; si < nSg; si++) { tot_${k} += shRed[${k * 128}u + si]; }
	}
	let invR_${k} = inverseSqrt(tot_${k} / f32(H) + p.eps);`).join("\n\t")}
	for (var pi = tid; pi < hPairs; pi += 128u) {
		let np = NormBf16[nBase + pi];
		let n0 = unpack_bf16_lo(np);
		let n1 = unpack_bf16_hi(np);
		let j0 = pi << 1u;
		${ks.map((k) => `${tileT === 1 ? "" : `if (${k}u < tCount) `}{
			let ob = oGateBase + (t0 + ${k}u) * H + j0;
			NormedOut[ob] = MixedTmp[ob] * invR_${k} * n0;
			NormedOut[ob + 1u] = MixedTmp[ob + 1u] * invR_${k} * n1;
		}`).join("\n\t\t")}
	}
}`;
}

/** Pick occupancy-optimal MessageGate Up-Mix token tile size (prevents GPU under-occupancy at small G*T). */

/**
 * Opt-in small-T (T <= 8) parallel-H MessageGate Up + Mix for `R == 64` (SG32 coalesced `vec4<u32>`, 8 lanes/row,
 * 32 rows/WG = 2x16, 3-shuffle `xor8` reduction + parallel 8-lane `safe_tanh` writers).
 * Includes a WGSL §15.5 runtime `fullSg` guard with a bit-exact `shRed[128]` workgroup fallback when `!fullSg`.
 * Dispatch: `(ceil(H / 32), numGates, ceil(T / 8))`, `@workgroup_size(8, 16, 1)`. Storage buffers: 5.
 */
export const REAL_PREFILL_MSG_UP_PARH_R64_SG32_WGSL = /* wgsl */ `${SG32_HEADER_WGSL}
struct MsgUpParHParams {
	numTokens: u32,
	numGates: u32,
	hidden: u32,
	gateRank: u32,
	sharedH: u32,
	mGateOffset: u32,
	gainU32Offset: u32,
	_p0: u32,
}
@group(0) @binding(0) var<uniform> p: MsgUpParHParams;
@group(0) @binding(1) var<storage, read> ZIn: array<f32>;
@group(0) @binding(2) var<storage, read> HIn: array<f32>;
@group(0) @binding(3) var<storage, read> MIn: array<f32>;
@group(0) @binding(4) var<storage, read> FgBf16: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> MixedTmp: array<f32>;
${BF16_HELPERS_WGSL}
var<workgroup> shZ: array<vec4<f32>, 128>;
var<workgroup> shRed: array<f32, 128>;

fn xor8(v: f32) -> f32 {
	var s = v + subgroupShuffleXor(v, 4u);
	s += subgroupShuffleXor(s, 2u);
	return s + subgroupShuffleXor(s, 1u);
}

fn wgRed8(tid: u32, v: f32) -> f32 {
	shRed[tid] = v;
	workgroupBarrier();
	let v4 = shRed[tid] + shRed[tid ^ 4u];
	workgroupBarrier();
	shRed[tid] = v4;
	workgroupBarrier();
	let v2 = shRed[tid] + shRed[tid ^ 2u];
	workgroupBarrier();
	shRed[tid] = v2;
	workgroupBarrier();
	let v1 = shRed[tid] + shRed[tid ^ 1u];
	workgroupBarrier();
	return v1;
}

@compute @workgroup_size(8, 16, 1)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_invocation_id) sgLane: u32,
	@builtin(subgroup_id) sub: u32,
	@builtin(subgroup_size) sgSize: u32,
	@builtin(num_subgroups) sgCount: u32,
) {
	let g = wg.y;
	let t0 = wg.z * 8u;
	if (p.gateRank != 64u || (p.gainU32Offset & 3u) != 0u || p.numTokens == 0u || p.hidden == 0u || g >= p.numGates || t0 >= p.numTokens) { return; }
	let H = p.hidden;
	let tCount = min(8u, p.numTokens - t0);
	let fullSg = sgSize >= 8u && (sgSize & (sgSize - 1u)) == 0u && sgSize * sgCount == 128u;
	let tid = select(lid.y * 8u + lid.x, sub * sgSize + sgLane, fullSg);

	if (tid < tCount * 16u) {
		let tk = tid >> 4u;
		let v = tid & 15u;
		let zb = (g * p.numTokens + t0 + tk) * 64u + v * 4u;
		shZ[tk * 16u + v] = vec4<f32>(ZIn[zb], ZIn[zb + 1u], ZIn[zb + 2u], ZIn[zb + 3u]);
	} else {
		shZ[tid] = vec4<f32>(0.0);
	}
	workgroupBarrier();

	let lane = tid & 7u;
	let rowLoc = tid >> 3u;
	let v0 = lane * 2u;
	let z0a = shZ[v0]; let z0b = shZ[v0 + 1u];
	let z1a = shZ[16u + v0]; let z1b = shZ[16u + v0 + 1u];
	let z2a = shZ[32u + v0]; let z2b = shZ[32u + v0 + 1u];
	let z3a = shZ[48u + v0]; let z3b = shZ[48u + v0 + 1u];
	let z4a = shZ[64u + v0]; let z4b = shZ[64u + v0 + 1u];
	let z5a = shZ[80u + v0]; let z5b = shZ[80u + v0 + 1u];
	let z6a = shZ[96u + v0]; let z6b = shZ[96u + v0 + 1u];
	let z7a = shZ[112u + v0]; let z7b = shZ[112u + v0 + 1u];

	let hSlot = select(g, 0u, p.sharedH != 0u);
	let hGateBase = hSlot * p.numTokens * H;
	let mGateBase = (p.mGateOffset + g) * p.numTokens * H;
	let oGateBase = g * p.numTokens * H;
	let gOffV4 = p.gainU32Offset >> 2u;
	let j0 = wg.x * 32u + rowLoc;

	for (var rep = 0u; rep < 2u; rep++) {
		let j = j0 + rep * 16u;
		let jValid = j < H;
		let jc = min(j, H - 1u);
		let fb = (g * H + jc) * 8u + lane;
		let fp = FgBf16[fb];
		let gp = FgBf16[gOffV4 + fb];
		let fa = vec4<f32>(unpack_bf16_lo(fp.x), unpack_bf16_hi(fp.x), unpack_bf16_lo(fp.y), unpack_bf16_hi(fp.y));
		let fb2 = vec4<f32>(unpack_bf16_lo(fp.z), unpack_bf16_hi(fp.z), unpack_bf16_lo(fp.w), unpack_bf16_hi(fp.w));
		let ga = vec4<f32>(unpack_bf16_lo(gp.x), unpack_bf16_hi(gp.x), unpack_bf16_lo(gp.y), unpack_bf16_hi(gp.y));
		let gb = vec4<f32>(unpack_bf16_lo(gp.z), unpack_bf16_hi(gp.z), unpack_bf16_lo(gp.w), unpack_bf16_hi(gp.w));

		var sf0 = 0.0; var sg0 = 0.0; var sf1 = 0.0; var sg1 = 0.0;
		var sf2 = 0.0; var sg2 = 0.0; var sf3 = 0.0; var sg3 = 0.0;
		var sf4 = 0.0; var sg4 = 0.0; var sf5 = 0.0; var sg5 = 0.0;
		var sf6 = 0.0; var sg6 = 0.0; var sf7 = 0.0; var sg7 = 0.0;
		if (fullSg) {
			sf0 = xor8(dot(fa, z0a) + dot(fb2, z0b)); sg0 = xor8(dot(ga, z0a) + dot(gb, z0b));
			if (tCount > 1u) { sf1 = xor8(dot(fa, z1a) + dot(fb2, z1b)); sg1 = xor8(dot(ga, z1a) + dot(gb, z1b)); }
			if (tCount > 2u) { sf2 = xor8(dot(fa, z2a) + dot(fb2, z2b)); sg2 = xor8(dot(ga, z2a) + dot(gb, z2b)); }
			if (tCount > 3u) { sf3 = xor8(dot(fa, z3a) + dot(fb2, z3b)); sg3 = xor8(dot(ga, z3a) + dot(gb, z3b)); }
			if (tCount > 4u) { sf4 = xor8(dot(fa, z4a) + dot(fb2, z4b)); sg4 = xor8(dot(ga, z4a) + dot(gb, z4b)); }
			if (tCount > 5u) { sf5 = xor8(dot(fa, z5a) + dot(fb2, z5b)); sg5 = xor8(dot(ga, z5a) + dot(gb, z5b)); }
			if (tCount > 6u) { sf6 = xor8(dot(fa, z6a) + dot(fb2, z6b)); sg6 = xor8(dot(ga, z6a) + dot(gb, z6b)); }
			if (tCount > 7u) { sf7 = xor8(dot(fa, z7a) + dot(fb2, z7b)); sg7 = xor8(dot(ga, z7a) + dot(gb, z7b)); }
		} else {
			sf0 = wgRed8(tid, dot(fa, z0a) + dot(fb2, z0b)); sg0 = wgRed8(tid, dot(ga, z0a) + dot(gb, z0b));
			if (tCount > 1u) { sf1 = wgRed8(tid, dot(fa, z1a) + dot(fb2, z1b)); sg1 = wgRed8(tid, dot(ga, z1a) + dot(gb, z1b)); }
			if (tCount > 2u) { sf2 = wgRed8(tid, dot(fa, z2a) + dot(fb2, z2b)); sg2 = wgRed8(tid, dot(ga, z2a) + dot(gb, z2b)); }
			if (tCount > 3u) { sf3 = wgRed8(tid, dot(fa, z3a) + dot(fb2, z3b)); sg3 = wgRed8(tid, dot(ga, z3a) + dot(gb, z3b)); }
			if (tCount > 4u) { sf4 = wgRed8(tid, dot(fa, z4a) + dot(fb2, z4b)); sg4 = wgRed8(tid, dot(ga, z4a) + dot(gb, z4b)); }
			if (tCount > 5u) { sf5 = wgRed8(tid, dot(fa, z5a) + dot(fb2, z5b)); sg5 = wgRed8(tid, dot(ga, z5a) + dot(gb, z5b)); }
			if (tCount > 6u) { sf6 = wgRed8(tid, dot(fa, z6a) + dot(fb2, z6b)); sg6 = wgRed8(tid, dot(ga, z6a) + dot(gb, z6b)); }
			if (tCount > 7u) { sf7 = wgRed8(tid, dot(fa, z7a) + dot(fb2, z7b)); sg7 = wgRed8(tid, dot(ga, z7a) + dot(gb, z7b)); }
		}
		if (jValid && lane < tCount) {
			let sfLo = select(select(sf0, sf1, lane == 1u), select(sf2, sf3, lane == 3u), lane >= 2u);
			let sfHi = select(select(sf4, sf5, lane == 5u), select(sf6, sf7, lane == 7u), lane >= 6u);
			let sgLo = select(select(sg0, sg1, lane == 1u), select(sg2, sg3, lane == 3u), lane >= 2u);
			let sgHi = select(select(sg4, sg5, lane == 5u), select(sg6, sg7, lane == 7u), lane >= 6u);
			let sf = select(sfLo, sfHi, lane >= 4u);
			let sg = select(sgLo, sgHi, lane >= 4u);
			let tt = (t0 + lane) * H + j;
			MixedTmp[oGateBase + tt] = (1.0 - safe_tanh(sf)) * HIn[hGateBase + tt] + safe_tanh(sg) * MIn[mGateBase + tt];
		}
	}
}
`;

/**
 * Portable WebGPU 1.0 parallel-H MessageGate Up + Mix for any even `gateRank in [2, 64]` and `T <= 8` tiles.
 * Matches `REAL_PREFILL_MSG_UP_POSTNORM_WGSL` accumulation order 0-ULP bit-for-bit.
 * Dispatch: `(ceil(H / 64), numGates, ceil(T / 8))`, `@workgroup_size(64, 1, 1)`. Storage buffers: 5.
 */
export const REAL_PREFILL_MSG_UP_PARH_WG_WGSL = /* wgsl */ `
struct MsgUpParHParams {
	numTokens: u32,
	numGates: u32,
	hidden: u32,
	gateRank: u32,
	sharedH: u32,
	mGateOffset: u32,
	gainU32Offset: u32,
	_p0: u32,
}
@group(0) @binding(0) var<uniform> p: MsgUpParHParams;
@group(0) @binding(1) var<storage, read> ZIn: array<f32>;
@group(0) @binding(2) var<storage, read> HIn: array<f32>;
@group(0) @binding(3) var<storage, read> MIn: array<f32>;
@group(0) @binding(4) var<storage, read> FgBf16: array<u32>;
@group(0) @binding(5) var<storage, read_write> MixedTmp: array<f32>;
${BF16_HELPERS_WGSL}
var<workgroup> shZ: array<f32, 512>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let g = wg.y;
	let t0 = wg.z * 8u;
	let R = p.gateRank;
	if (R < 2u || R > 64u || (R & 1u) != 0u || p.numTokens == 0u || p.hidden == 0u || g >= p.numGates || t0 >= p.numTokens) { return; }
	let H = p.hidden;
	let tCount = min(8u, p.numTokens - t0);
	let totalZ = tCount * R;
	for (var i = lid.x; i < totalZ; i += 64u) {
		let tk = i / R;
		let r = i - tk * R;
		shZ[tk * 64u + r] = ZIn[(g * p.numTokens + t0 + tk) * R + r];
	}
	workgroupBarrier();

	let j = wg.x * 64u + lid.x;
	if (j >= H) { return; }
	let pairs = R >> 1u;
	let fBase = (g * H + j) * pairs;
	let gBase = p.gainU32Offset + fBase;
	let hSlot = select(g, 0u, p.sharedH != 0u);
	let hGateBase = hSlot * p.numTokens * H;
	let mGateBase = (p.mGateOffset + g) * p.numTokens * H;
	let oGateBase = g * p.numTokens * H;

	var fAcc: array<f32, 8>;
	var gAcc: array<f32, 8>;
	for (var tk = 0u; tk < 8u; tk++) { fAcc[tk] = 0.0; gAcc[tk] = 0.0; }
	for (var pi = 0u; pi < pairs; pi++) {
		let r0 = pi << 1u;
		let fp = FgBf16[fBase + pi];
		let gp = FgBf16[gBase + pi];
		let f0 = unpack_bf16_lo(fp); let f1 = unpack_bf16_hi(fp);
		let g0 = unpack_bf16_lo(gp); let g1 = unpack_bf16_hi(gp);
		for (var tk = 0u; tk < tCount; tk++) {
			let zb = tk * 64u + r0;
			let z0 = shZ[zb];
			let z1 = shZ[zb + 1u];
			fAcc[tk] += f0 * z0 + f1 * z1;
			gAcc[tk] += g0 * z0 + g1 * z1;
		}
	}
	for (var tk = 0u; tk < tCount; tk++) {
		let tt = (t0 + tk) * H + j;
		MixedTmp[oGateBase + tt] = (1.0 - safe_tanh(fAcc[tk])) * HIn[hGateBase + tt] + safe_tanh(gAcc[tk]) * MIn[mGateBase + tt];
	}
}
`;

/**
 * Post-RMSNorm companion to `REAL_PREFILL_MSG_UP_PARH_*`: normalizes `MixedTmp[G, T, H]` -> `NormedOut[G, T, H]`
 * with `NormBf16`. Dispatch: `(numGates, numTokens, 1)`, `@workgroup_size(128, 1, 1)`. Storage buffers: 3.
 */
export function realPrefillMsgPostNormWGSL(useSg32: boolean): string {
	return /* wgsl */ `${useSg32 ? SG32_HEADER_WGSL : ""}
struct MsgPostNormParams {
	numTokens: u32,
	numGates: u32,
	hidden: u32,
	sharedNorm: u32,
	eps: f32,
	_p0: u32,
	_p1: u32,
	_p2: u32,
}
@group(0) @binding(0) var<uniform> p: MsgPostNormParams;
@group(0) @binding(1) var<storage, read> MixedTmp: array<f32>;
@group(0) @binding(2) var<storage, read> NormBf16: array<u32>;
@group(0) @binding(3) var<storage, read_write> NormedOut: array<f32>;
${BF16_HELPERS_WGSL}
var<workgroup> shRed: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,${useSg32 ? `
	@builtin(subgroup_id) sgId: u32,
	@builtin(num_subgroups) sgCount: u32,` : ""}
) {
	let g = wg.x;
	let t = wg.y;
	if (g >= p.numGates || t >= p.numTokens || p.hidden == 0u) { return; }
	let tid = lid.x;
	let H = p.hidden;
	let outBase = (g * p.numTokens + t) * H;
	var ss = 0.0;
	for (var j = tid; j < H; j += 128u) {
		let mv = MixedTmp[outBase + j];
		ss += mv * mv;
	}
${useSg32 ? `	let sgSum = subgroupAdd(ss);
	let nSg = min(sgCount, 128u);
	if (sgCount <= 4u) {
		if (sgCount < 4u) {
			if (tid < 4u) { shRed[tid] = 0.0; }
			workgroupBarrier();
		}
		if (subgroupElect() && sgId < 4u) { shRed[sgId] = sgSum; }
		workgroupBarrier();
	} else {
		shRed[tid] = 0.0;
		workgroupBarrier();
		if (subgroupElect() && sgId < 128u) { shRed[sgId] = sgSum; }
		workgroupBarrier();
	}
	var totalSS = 0.0;
	if (sgCount == 4u) {
		totalSS = shRed[0] + shRed[1] + shRed[2] + shRed[3];
	} else {
		for (var k = 0u; k < nSg; k++) { totalSS += shRed[k]; }
	}` : `	shRed[tid] = ss;
	workgroupBarrier();
	for (var s = 64u; s > 0u; s >>= 1u) {
		if (tid < s) { shRed[tid] += shRed[tid + s]; }
		workgroupBarrier();
	}
	let totalSS = shRed[0];`}
	let invR = inverseSqrt(totalSS / f32(H) + p.eps);
	let nBase = select(g * (H >> 1u), 0u, p.sharedNorm != 0u);
	let hPairs = H >> 1u;
	for (var pi = tid; pi < hPairs; pi += 128u) {
		let np = NormBf16[nBase + pi];
		let j0 = pi << 1u;
		NormedOut[outBase + j0] = MixedTmp[outBase + j0] * invR * unpack_bf16_lo(np);
		NormedOut[outBase + j0 + 1u] = MixedTmp[outBase + j0 + 1u] * invR * unpack_bf16_hi(np);
	}
}
`;
}

function selectMsgUpTileT(numGates: number, numTokens: number): 1 | 2 | 4 {
	if (numGates * Math.ceil(numTokens / 4) >= 96) return 4;
	if (numGates * Math.ceil(numTokens / 2) >= 48) return 2;
	return 1;
}

/** Subgroup-32 BF16 Router Logits: 0 barriers on full 4x32 + uniform workgroup fallback for partial subgroups. */
export const REAL_PREFILL_ROUTER_LOGITS_SG32_WGSL = /* wgsl */ `${SG32_HEADER_WGSL}
struct RouterLogitsParams { numTokens: u32, numExperts: u32, hidden: u32, _p0: u32 }
@group(0) @binding(0) var<uniform> p: RouterLogitsParams;
@group(0) @binding(1) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> WBf16: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> LogitsOut: array<f32>;
${BF16_HELPERS_WGSL}
var<workgroup> shDot: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_invocation_id) lane: u32,
	@builtin(subgroup_id) sub: u32,
	@builtin(subgroup_size) sgSize: u32,
	@builtin(num_subgroups) sgCount: u32,
) {
	let t0 = wg.y * 8u;
	if (t0 >= p.numTokens) { return; }
	let vecH = p.hidden >> 2u;
	let tCount = min(8u, p.numTokens - t0);

	if (sgSize == 32u && sgCount == 4u) {
		let e = wg.x * 4u + sub;
		if (e < p.numExperts) {
			let wBase = e * vecH;
			let xBase = t0 * vecH;
			var a0 = 0.0; var a1 = 0.0; var a2 = 0.0; var a3 = 0.0;
			var a4 = 0.0; var a5 = 0.0; var a6 = 0.0; var a7 = 0.0;
${emitSg32UnbranchedBf16DotLoops("WBf16", "X", "xBase", "xb", "vecH")}
			let s0 = subgroupAdd(a0); let s1 = subgroupAdd(a1); let s2 = subgroupAdd(a2); let s3 = subgroupAdd(a3);
			let s4 = subgroupAdd(a4); let s5 = subgroupAdd(a5); let s6 = subgroupAdd(a6); let s7 = subgroupAdd(a7);
			if (subgroupElect()) {
				let lb = t0 * p.numExperts + e;
				LogitsOut[lb] = s0;
				if (tCount > 1u) { LogitsOut[lb + p.numExperts] = s1; }
				if (tCount > 2u) { LogitsOut[lb + 2u * p.numExperts] = s2; }
				if (tCount > 3u) { LogitsOut[lb + 3u * p.numExperts] = s3; }
				if (tCount > 4u) { LogitsOut[lb + 4u * p.numExperts] = s4; }
				if (tCount > 5u) { LogitsOut[lb + 5u * p.numExperts] = s5; }
				if (tCount > 6u) { LogitsOut[lb + 6u * p.numExperts] = s6; }
				if (tCount > 7u) { LogitsOut[lb + 7u * p.numExperts] = s7; }
			}
		}
	} else {
		let rowLoc = lid.x >> 5u;
		let l = lid.x & 31u;
		let e = wg.x * 4u + rowLoc;
		let inRow = e < p.numExperts;
		var acc: array<f32, 8>;
		for (var k = 0u; k < 8u; k++) { acc[k] = 0.0; }
		if (inRow) {
			let wBase = e * vecH;
			let xBase = t0 * vecH;
			for (var i = l; i < vecH; i += 32u) {
				let wp = WBf16[wBase + i];
				let wv = vec4<f32>(unpack_bf16_lo(wp.x), unpack_bf16_hi(wp.x), unpack_bf16_lo(wp.y), unpack_bf16_hi(wp.y));
				let xb = xBase + i;
				for (var k = 0u; k < tCount; k++) {
					acc[k] += dot(wv, X[xb + k * vecH]);
				}
			}
		}
		for (var k = 0u; k < tCount; k++) {
			shDot[lid.x] = acc[k];
			workgroupBarrier();
			for (var s = 16u; s > 0u; s >>= 1u) {
				if (l < s) { shDot[lid.x] += shDot[lid.x + s]; }
				workgroupBarrier();
			}
			if (l == 0u && inRow) {
				LogitsOut[(t0 + k) * p.numExperts + e] = shDot[lid.x];
			}
			workgroupBarrier();
		}
	}
}`;

/** Subgroup-32 Sigmoid + Bias TopK Router (double-buffered 9 barriers on 4x32 + safe num_subgroups merge for any layout). */
export const REAL_PREFILL_ROUTER_TOPK_SG32_WGSL = /* wgsl */ `${SG32_HEADER_WGSL}
struct RouterTopKParams { numTokens: u32, numExperts: u32, topK: u32, routeScale: f32 }
@group(0) @binding(0) var<uniform> p: RouterTopKParams;
@group(0) @binding(1) var<storage, read> Logits: array<f32>;
@group(0) @binding(2) var<storage, read> Bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> IdsOut: array<u32>;
@group(0) @binding(4) var<storage, read_write> WtsOut: array<f32>;

var<workgroup> shVal: array<f32, 256>;
var<workgroup> shIdx: array<u32, 256>;
var<workgroup> shSelIdx: array<u32, 32>;
var<workgroup> shSelScore: array<f32, 32>;

@compute @workgroup_size(128, 1, 1)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_id) sgId: u32,
	@builtin(num_subgroups) sgCount: u32,
) {
	let t = wg.x;
	if (t >= p.numTokens) { return; }
	let e = lid.x;
	var score = 0.0;
	var key = -3.4028234e38;
	var alive = e < p.numExperts;
	if (alive) {
		let l = Logits[t * p.numExperts + e];
		score = 1.0 / (1.0 + exp(-l));
		key = score + Bias[e];
	}
	let nSg = min(sgCount, 128u);
	if (sgCount != 4u) {
		shVal[e] = -3.4028234e38;
		shIdx[e] = 0xffffffffu;
		shVal[128u + e] = -3.4028234e38;
		shIdx[128u + e] = 0xffffffffu;
		workgroupBarrier();
	}
	for (var k = 0u; k < p.topK; k++) {
		let myV = select(-3.4028234e38, key, alive && (key == key));
		let sgMax = subgroupMax(myV);
		let sgIdx = subgroupMin(select(0xffffffffu, e, myV == sgMax));
		let slot = (k & 1u) * 128u;
		if (subgroupElect() && sgId < 128u) {
			shVal[slot + sgId] = sgMax;
			shIdx[slot + sgId] = sgIdx;
		}
		workgroupBarrier();
		var bV = shVal[slot];
		var bI = shIdx[slot];
		if (sgCount == 4u) {
			let v1 = shVal[slot + 1u]; let i1 = shIdx[slot + 1u];
			if (v1 > bV || (v1 == bV && i1 < bI)) { bV = v1; bI = i1; }
			let v2 = shVal[slot + 2u]; let i2 = shIdx[slot + 2u];
			if (v2 > bV || (v2 == bV && i2 < bI)) { bV = v2; bI = i2; }
			let v3 = shVal[slot + 3u]; let i3 = shIdx[slot + 3u];
			if (v3 > bV || (v3 == bV && i3 < bI)) { bV = v3; bI = i3; }
		} else {
			for (var si = 1u; si < nSg; si++) {
				let vi = shVal[slot + si];
				let ii = shIdx[slot + si];
				if (vi > bV || (vi == bV && ii < bI)) { bV = vi; bI = ii; }
			}
		}
		if (e == bI) {
			alive = false;
			shSelIdx[k] = bI;
			shSelScore[k] = score;
		}
	}
	workgroupBarrier();
	if (e < p.topK) {
		var tot = 0.0;
		for (var k = 0u; k < p.topK; k++) { tot += shSelScore[k]; }
		let outIdx = t * p.topK + e;
		IdsOut[outIdx] = shSelIdx[e];
		WtsOut[outIdx] = (shSelScore[e] / (tot + 1e-20)) * p.routeScale;
	}
}`;

/**
 * Pick the shared-KV35 partial workgroup width (`perGroup` queries/WG) and grid `z` for small-`T` batched prefill.
 * For `T <= 5` this keeps a single workgroup (`perGroup = max(2, T)`, preserving `perGroup = 2` at `T = 1` so we stay
 * on `sharedForm` and avoid the `#22707` `registerForm` FMA split). For `T >= 6`, splitting into `z = 2` balanced
 * workgroups (`perGroup = min(4, ceil(T / 2))`, i.e. `3x2` at `T = 6` and `4x2` at `T = 7, 8`) avoids the
 * 192/256-thread occupancy cliff and the `7` vs `8`-row cooperative-load stall while keeping every query bit-exact
 * (`0-ULP`).
 */
export function kv35PrefillSharedGroup(tokens: number, maxSharedQueries: number): { perGroup: number; z: number } {
	if (!Number.isInteger(tokens) || tokens < 1) throw new RangeError("tokens must be a positive integer");
	if (!Number.isInteger(maxSharedQueries) || maxSharedQueries < 1) {
		throw new RangeError("maxSharedQueries must be a positive integer");
	}
	const desired = tokens <= 5 ? Math.max(2, tokens) : Math.min(4, Math.ceil(tokens / 2));
	const perGroup = Math.min(maxSharedQueries, desired);
	return { perGroup, z: Math.ceil(tokens / perGroup) };
}

/** True when `device` supports the SG32 batched-prefill helper pipelines (`subgroups` + `subgroup_id` + fixed 32-lane width). */
export function realPrefillSg32SubgroupsSupported(
	device: GPUDevice,
	useSubgroups = true,
	wgslLanguageFeatures: ReadonlySet<string> | undefined = globalThis.navigator?.gpu?.wgslLanguageFeatures,
): boolean {
	if (!useSubgroups) return false;
	if (!device.features.has("subgroups")) return false;
	if (!wgslLanguageFeatures?.has("subgroup_id")) return false;
	const adapterInfo = (
		device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }
	).adapterInfo;
	return adapterInfo?.subgroupMinSize === 32 && adapterInfo?.subgroupMaxSize === 32;
}

const REAL_PREFILL_COPY_SLICE_WGSL = /* wgsl */ `
struct CopySliceParams { count: u32, srcOff: u32, dstOff: u32, _p0: u32 }
@group(0) @binding(0) var<uniform> p: CopySliceParams;
@group(0) @binding(1) var<storage, read> Src: array<u32>;
@group(0) @binding(2) var<storage, read_write> Dst: array<u32>;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let i = gid.x;
	if (i >= p.count) { return; }
	Dst[p.dstOff + i] = Src[p.srcOff + i];
}`;

const REAL_PREFILL_COPY_SLICE_VEC4_WGSL = /* wgsl */ `
struct CopySliceParams { count: u32, srcOff: u32, dstOff: u32, _p0: u32 }
@group(0) @binding(0) var<uniform> p: CopySliceParams;
@group(0) @binding(1) var<storage, read> Src: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> Dst: array<vec4<u32>>;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let i = gid.x;
	if (i >= p.count) { return; }
	Dst[p.dstOff + i] = Src[p.srcOff + i];
}`;

function canVec4CopySlice(
	src: GPUBuffer | PrefillSliceBinding,
	srcOff: number,
	dst: GPUBuffer | PrefillSliceBinding,
	dstOff: number,
	count: number,
): boolean {
	if (
		!Number.isInteger(count) ||
		!Number.isInteger(srcOff) ||
		!Number.isInteger(dstOff) ||
		count <= 0 ||
		srcOff < 0 ||
		dstOff < 0 ||
		(count & 3) !== 0 ||
		(srcOff & 3) !== 0 ||
		(dstOff & 3) !== 0 ||
		count > 0xffffffff ||
		srcOff + count > 0xffffffff ||
		dstOff + count > 0xffffffff
	) {
		return false;
	}
	const srcByteOff = "buffer" in src ? src.offset : 0;
	const dstByteOff = "buffer" in dst ? dst.offset : 0;
	if ((srcByteOff & 15) !== 0 || (dstByteOff & 15) !== 0) return false;
	if ((src.size & 15) !== 0 || (dst.size & 15) !== 0) return false;
	return src.size >= (srcOff + count) * 4 && dst.size >= (dstOff + count) * 4;
}

// ---------------------------------------------------------------------------
// Transient Scratch Arena (allocated per runPrefill(), destroyed in finally)
// ---------------------------------------------------------------------------

interface LayerMajorMsgPassOpts {
	readonly prevPassBlocks: GPUBuffer | PrefillSliceBinding;
	readonly prevPassFinalX: PrefillSliceBinding;
	readonly prevPassCachedBlocks: number;
	readonly srcBlockStride: number;
	readonly srcTokenOffset: number;
	readonly layerMessages: PrefillSliceBinding;
}

interface ScheduleBlockStats {
	readonly maxBlocks: number;
	readonly maxLoopBlocks: number;
	readonly maxPrevPassBlocks: number;
	readonly hasMultiPassLoop: boolean;
	readonly hasMsgPass: boolean;
}

/** Exact schedule block usage for sizing transient chunk-major blocks and per-layer cross-pass snapshots. */
function analyzeScheduleBlocks(cfg: InklingRealConfig, schedule: readonly VisitStepSpec[]): ScheduleBlockStats {
	let numBlocks = 0;
	let numPreBlocks = 0;
	let prevPassIdx = 0;
	let maxBlocks = 0;
	let maxLoopBlocks = 0;
	let maxPrevPassBlocks = 0;
	let hasMultiPassLoop = false;
	let hasMsgPass = false;
	for (let v = 0; v < schedule.length; v++) {
		const step = schedule[v]!;
		if (step.visit === cfg.loopStart) numPreBlocks = numBlocks;
		if (step.passIdx > prevPassIdx) {
			hasMultiPassLoop = true;
			const cached = Math.max(0, numBlocks - (numPreBlocks + 1));
			if (cached > maxPrevPassBlocks) maxPrevPassBlocks = cached;
			numBlocks = numPreBlocks;
			prevPassIdx = step.passIdx;
		}
		const inLoop =
			step.visit === cfg.loopStart ||
			step.passIdx > 0 ||
			step.loopOffset >= 0 ||
			(step.layerIdx >= cfg.loopStart && step.layerIdx < cfg.loopEnd);
		if (step.loopOffset >= 0) hasMsgPass = true;
		if (step.isBoundary) numBlocks++;
		if (numBlocks > maxBlocks) maxBlocks = numBlocks;
		if (inLoop && numBlocks > maxLoopBlocks) maxLoopBlocks = numBlocks;
	}
	return { maxBlocks, maxLoopBlocks, maxPrevPassBlocks, hasMultiPassLoop, hasMsgPass };
}

interface SuperBatchArena {
	readonly capSuperT: number;
	readonly maxSuperBlocks: number;
	readonly maxPrevPassBlocks: number;
	readonly preXBlockSlot: number;
	readonly xCur: GPUBuffer;
	readonly blocks: GPUBuffer;
	readonly preX: GPUBuffer | null;
	readonly prevPassFinalX: PrefillSliceBinding | null;
	readonly prevPassBlocks: GPUBuffer | null;
	readonly layerMessages: PrefillSliceBinding | null;
	readonly sharedBuf: GPUBuffer;
	readonly mlpInByteOffset: number;
	readonly moeOutByteOffset: number;
	readonly routerWts: GPUBuffer;
	readonly routerIdsRead: GPUBuffer;
	readonly routerIdsMapped: GPUBuffer;
}

interface TransientPrefillArena {
	readonly capT: number;
	readonly buffers: GPUBuffer[];
	readonly ephemeralUniforms: GPUBuffer[];
	readonly uniforms: Map<string, GPUBuffer>;
	readonly bindGroups: Map<string, GPUBindGroup>;
	bindGroupHost: InklingRealPrefillHost;
	readonly embedIds: GPUBuffer | null;
	readonly xCur: GPUBuffer;
	readonly xTmp: GPUBuffer;
	readonly preX: GPUBuffer | null;
	readonly blocks: GPUBuffer;
	readonly prevPassBlocks: PrefillSliceBinding | null;
	readonly prevPassFinalX: PrefillSliceBinding | null;
	readonly layerMessages: PrefillSliceBinding | null;
	readonly superBatch: SuperBatchArena | null;
	readonly qkvMixed: GPUBuffer;
	readonly qkvNormed: GPUBuffer;
	readonly msgHm: GPUBuffer | null;
	readonly msgZ: GPUBuffer | null;
	readonly msgMixed: GPUBuffer | null;
	readonly kvStage: GPUBuffer;
	readonly kStageOffF32: number;
	readonly vStageOffF32: number;
	readonly kStageSlice: PrefillSliceBinding;
	readonly vStageSlice: PrefillSliceBinding;
	readonly qgrs: GPUBuffer;
	readonly qgrsOffF32: readonly [number, number, number, number, number, number]; // [q, gate, r, sink, kDyn, vDyn]
	readonly qProjSlice: PrefillSliceBinding;
	readonly gateProjSlice: PrefillSliceBinding;
	readonly rProjSlice: PrefillSliceBinding;
	readonly sinkProjSlice: PrefillSliceBinding;
	readonly kDynFusedSlice: PrefillSliceBinding | null;
	readonly vDynFusedSlice: PrefillSliceBinding | null;
	readonly kDynBuf: GPUBuffer;
	readonly vDynBuf: GPUBuffer;
	readonly kConvOut: GPUBuffer;
	readonly vConvOut: GPUBuffer;
	readonly stateTmpKV: GPUBuffer;
	readonly stateTmpH: GPUBuffer;
	readonly prepIn: GPUBuffer;
	readonly qPrepped: GPUBuffer;
	readonly rPrepped: GPUBuffer;
	readonly attnOut: GPUBuffer;
	readonly oProj: GPUBuffer;
	readonly convOutH: GPUBuffer;
	readonly mlpMixed: GPUBuffer;
	readonly mlpIn: GPUBuffer;
	readonly routerLogits: GPUBuffer;
	readonly routerIds: GPUBuffer;
	readonly routerIdsRead: GPUBuffer | null;
	readonly routerWts: GPUBuffer;
	readonly moeMid: GPUBuffer;
	readonly moePair: GPUBuffer;
	readonly moeOut: GPUBuffer;
	readonly moeTiles: GPUBuffer;
	readonly indGateUp: GPUBuffer;
	readonly indDown: GPUBuffer;
	readonly maxMoeTiles: number;
	readonly slideKv35Data: GPUBuffer | null;
	readonly slideKv35Meta: GPUBuffer | null;
	readonly dummyNormF32: GPUBuffer;
	cptcPairLut?: GPUBuffer | null;
	cptcLut4096?: GPUBuffer | null;
	trellisCodebook?: GPUBuffer | null;
	readonly trellisXRotGu?: GPUBuffer | null;
	readonly trellisZGu?: GPUBuffer | null;
	readonly trellisXRotDn?: GPUBuffer | null;
	readonly trellisZDn?: GPUBuffer | null;
	kv35MultiScratch?: { maxChunks: number; tokens: number; pm: GPUBuffer; pl: GPUBuffer; po: GPUBuffer } | null;
	earlyBounded?: EarlyBoundedArenaState | null;
}

function snapshotFinalHidden(fh?: PrefillFinalHidden): PrefillFinalHidden | undefined {
	if (!fh) return undefined;
	const oq = fh.outputQuery;
	const outputQuery: GPUBuffer | PrefillSliceBinding =
		"buffer" in oq ? { buffer: oq.buffer, offset: oq.offset, size: oq.size } : oq;
	return {
		outputQuery,
		finalNormF32: fh.finalNormF32,
		out: fh.out,
	};
}

function snapshotTreeVerifyContext(ctx?: PrefillTreeVerifyContext): PrefillTreeVerifyContext | undefined {
	if (!ctx) return undefined;
	if (!Number.isSafeInteger(ctx.maxChunks) || ctx.maxChunks < 1 || ctx.maxChunks > 65535) {
		throw new RangeError(`treeCtx.maxChunks (${ctx.maxChunks}) must be an integer in [1, 65535]`);
	}
	return {
		metaBuf: ctx.metaBuf,
		kvStage: ctx.kvStage,
		attnStage: ctx.attnStage,
		mlpStage: ctx.mlpStage,
		kv35StagedData: ctx.kv35StagedData,
		kv35StagedMeta: ctx.kv35StagedMeta,
		pm: ctx.pm,
		pl: ctx.pl,
		po: ctx.po,
		maxChunks: ctx.maxChunks,
		prepSlideU: ctx.prepSlideU,
		prepGlobU: ctx.prepGlobU,
		attnSlideU: ctx.attnSlideU,
		attnGlobU: ctx.attnGlobU,
		kvCommitSlideU: ctx.kvCommitSlideU,
		kvCommitGlobU: ctx.kvCommitGlobU,
	};
}

function assertTreeBuf(name: string, buf: GPUBuffer | undefined, minBytes: number, requiredUsage = 0): void {
	if (!buf || typeof buf.size !== "number") {
		throw new TypeError(`treeCtx.${name} must be a GPUBuffer`);
	}
	if (buf.size < minBytes) {
		throw new RangeError(`treeCtx.${name} size (${buf.size} B) is smaller than required ${minBytes} B`);
	}
	if (requiredUsage !== 0 && typeof buf.usage === "number" && (buf.usage & requiredUsage) !== requiredUsage) {
		throw new RangeError(`treeCtx.${name} missing required GPUBufferUsage bits (0x${requiredUsage.toString(16)})`);
	}
}

function validateTreeVerifyBuffers(
	ctx: PrefillTreeVerifyContext,
	layout: PrefillTreeStageLayout,
	host: InklingRealPrefillHost,
	arena: TransientPrefillArena,
	finalHidden?: PrefillFinalHidden,
	tapOutputs?: ReadonlyMap<number, GPUBuffer>,
): void {
	const S = typeof GPUBufferUsage !== "undefined" ? GPUBufferUsage.STORAGE : 0;
	const U = typeof GPUBufferUsage !== "undefined" ? GPUBufferUsage.UNIFORM : 0;
	const D = typeof GPUBufferUsage !== "undefined" ? GPUBufferUsage.COPY_DST : 0;
	assertTreeBuf("metaBuf", ctx.metaBuf, layout.metaUniformBytes, S | U);
	assertTreeBuf("kvStage", ctx.kvStage, layout.kvStageBytes, S);
	assertTreeBuf("attnStage", ctx.attnStage, layout.attnStageBytes, S);
	assertTreeBuf("mlpStage", ctx.mlpStage, layout.mlpStageBytes, S);
	assertTreeBuf("kv35StagedData", ctx.kv35StagedData, layout.kv35StagedDataBytes, S);
	assertTreeBuf("kv35StagedMeta", ctx.kv35StagedMeta, layout.kv35StagedMetaBytes, S);
	assertTreeBuf("pm", ctx.pm, layout.pmBytes, S);
	assertTreeBuf("pl", ctx.pl, layout.plBytes, S);
	assertTreeBuf("po", ctx.po, layout.poBytes, S);
	assertTreeBuf("prepSlideU", ctx.prepSlideU, layout.prepUniformBytes, U | D);
	assertTreeBuf("prepGlobU", ctx.prepGlobU, layout.prepUniformBytes, U | D);
	assertTreeBuf("attnSlideU", ctx.attnSlideU, layout.attnUniformBytes, U | D);
	assertTreeBuf("attnGlobU", ctx.attnGlobU, layout.attnUniformBytes, U | D);
	assertTreeBuf("kvCommitSlideU", ctx.kvCommitSlideU, layout.kvCommitUniformBytes, U | D);
	assertTreeBuf("kvCommitGlobU", ctx.kvCommitGlobU, layout.kvCommitUniformBytes, U | D);

	const distinct = new Set<GPUBuffer>();
	const requireDistinct = (label: string, b: GPUBuffer) => {
		if (distinct.has(b)) {
			throw new RangeError(`treeCtx.${label} aliases another active buffer`);
		}
		distinct.add(b);
	};
	requireDistinct("metaBuf", ctx.metaBuf);
	requireDistinct("kvStage", ctx.kvStage);
	requireDistinct("attnStage", ctx.attnStage);
	requireDistinct("mlpStage", ctx.mlpStage);
	requireDistinct("kv35StagedData", ctx.kv35StagedData);
	requireDistinct("kv35StagedMeta", ctx.kv35StagedMeta);
	requireDistinct("pm", ctx.pm);
	requireDistinct("pl", ctx.pl);
	requireDistinct("po", ctx.po);
	requireDistinct("prepSlideU", ctx.prepSlideU);
	requireDistinct("prepGlobU", ctx.prepGlobU);
	requireDistinct("attnSlideU", ctx.attnSlideU);
	requireDistinct("attnGlobU", ctx.attnGlobU);
	requireDistinct("kvCommitSlideU", ctx.kvCommitSlideU);
	requireDistinct("kvCommitGlobU", ctx.kvCommitGlobU);

	// Tree scratch is written before the cross-pass and final hidden reads.
	const forbidden = collectForbiddenTapBuffers(host, arena, undefined, finalHidden);
	forbidden.add(host.messageQueriesBuf);
	for (const buffer of distinct) {
		if (forbidden.has(buffer)) {
			throw new RangeError("treeCtx buffers must not alias arena, visit cache or model input buffers");
		}
	}
	if (finalHidden && distinct.has(finalHidden.out)) {
		throw new RangeError("treeCtx buffers must not alias finalHidden.out");
	}
	if (tapOutputs) {
		for (const tb of tapOutputs.values()) {
			if (distinct.has(tb)) {
				throw new RangeError("treeCtx buffers must not alias tapOutputs");
			}
		}
	}
}

function collectForbiddenTapBuffers(
	host: InklingRealPrefillHost,
	arena: TransientPrefillArena,
	convHistory?: GPUBuffer,
	finalHidden?: PrefillFinalHidden,
): Set<GPUBuffer> {
	const forbidden = new Set<GPUBuffer>();
	const add = (buf: GPUBuffer | PrefillSliceBinding | null | undefined) => {
		if (!buf) return;
		forbidden.add("buffer" in buf ? buf.buffer : buf);
	};
	if (Array.isArray(arena.buffers)) {
		for (const b of arena.buffers) forbidden.add(b);
	}
	if (arena.uniforms) {
		for (const b of arena.uniforms.values()) forbidden.add(b);
	}
	add(arena.embedIds);
	add(arena.xCur);
	add(arena.xTmp);
	add(arena.preX);
	add(arena.blocks);
	add(arena.prevPassBlocks);
	add(arena.prevPassFinalX);
	add(arena.layerMessages);
	add(arena.qkvMixed);
	add(arena.qkvNormed);
	add(arena.msgHm);
	add(arena.msgZ);
	add(arena.msgMixed);
	add(arena.kvStage);
	add(arena.qgrs);
	add(arena.kDynBuf);
	add(arena.vDynBuf);
	add(arena.kConvOut);
	add(arena.vConvOut);
	add(arena.stateTmpKV);
	add(arena.stateTmpH);
	add(arena.prepIn);
	add(arena.qPrepped);
	add(arena.rPrepped);
	add(arena.attnOut);
	add(arena.oProj);
	add(arena.convOutH);
	add(arena.mlpMixed);
	add(arena.mlpIn);
	add(arena.routerLogits);
	add(arena.routerIds);
	add(arena.routerIdsRead);
	add(arena.routerWts);
	add(arena.moeMid);
	add(arena.moePair);
	add(arena.moeOut);
	add(arena.moeTiles);
	add(arena.indGateUp);
	add(arena.indDown);
	add(arena.slideKv35Data);
	add(arena.slideKv35Meta);
	add(arena.dummyNormF32);
	add(arena.cptcPairLut);
	add(host.cptcPairLutBuf);
	add(arena.cptcLut4096);
	add(host.cptcLut4096Buf);
	add(arena.trellisCodebook);
	add(host.trellisCodebookBuf);
	add(arena.trellisXRotGu);
	add(arena.trellisZGu);
	add(arena.trellisXRotDn);
	add(arena.trellisZDn);
	for (const lw of host.layers) {
		if (lw.trellis) {
			add(lw.trellis.codes);
			add(lw.trellis.pageTable);
			add(lw.trellis.meta);
		}
	}
	if (arena.kv35MultiScratch) {
		add(arena.kv35MultiScratch.pm);
		add(arena.kv35MultiScratch.pl);
		add(arena.kv35MultiScratch.po);
	}
	add(convHistory);
	if (finalHidden) {
		add(finalHidden.outputQuery);
		add(finalHidden.finalNormF32);
	}
	add(host.embedNormBf16);
	add(host.embedWeight);
	if (Array.isArray(host.visitCaches)) {
		for (const vc of host.visitCaches) {
			add(vc.slotA);
			add(vc.slotB);
			add(vc.kConvState);
			add(vc.vConvState);
			add(vc.attnConvState);
			add(vc.mlpConvState);
		}
	}
	return forbidden;
}

function alignUp(n: number, step: number): number {
	return Math.ceil(n / step) * step;
}

function u32Ab(vals: readonly number[]): ArrayBuffer {
	const ab = new ArrayBuffer(Math.max(16, vals.length * 4));
	new Uint32Array(ab, 0, vals.length).set(vals);
	return ab;
}

// ---------------------------------------------------------------------------
// Batched Prefill Pipeline Owner (0 persistent GPUBuffer bytes!)
// ---------------------------------------------------------------------------

interface Q3PrefillTiledM16Pipelines {
	readonly buildTilesM16: GPUComputePipeline;
	readonly gateUpM8: GPUComputePipeline;
	readonly downM8: GPUComputePipeline;
	readonly gateUpM16: GPUComputePipeline;
	readonly downM16: GPUComputePipeline;
}

function assertValidQ25CompactHostOptions(host: InklingRealPrefillHost): {
	q25Compact19: boolean;
	q25Compact20: boolean;
} {
	if (host.q25Compact19 !== undefined && typeof host.q25Compact19 !== "boolean") {
		throw new RangeError(`Invalid q25Compact19 option: ${String(host.q25Compact19)} (expected boolean)`);
	}
	if (host.q25Compact20 !== undefined && typeof host.q25Compact20 !== "boolean") {
		throw new RangeError(`Invalid q25Compact20 option: ${String(host.q25Compact20)} (expected boolean)`);
	}
	if (host.q25Compact19 === true && host.q25Compact20 === true) {
		throw new RangeError("Q25 compact19 and compact20 options are mutually exclusive");
	}
	return {
		q25Compact19: host.q25Compact19 === true,
		q25Compact20: host.q25Compact20 === true,
	};
}

export class InklingRealBatchedPrefill {
	private readonly device: GPUDevice;
	private readonly denseFormat: "q3a" | "q4";
	private readonly q25Compact19: boolean;
	private readonly q25Compact20: boolean;
	private readonly q3a: Q3APrefillGemmPipelines | null;
	private readonly q4: Q4PrefillGemmPipelines | null;
	private readonly kv35Multi: InklingKv35MultiPipelines;
	private readonly kv35Group: number;
	private readonly kv35UseSubgroups: boolean;
	private kv35MultiShared: InklingKv35MultiPipelines | null | undefined = undefined;
	private treePipes: DFlashTreePipelines | null = null;
	private readonly kv35TreePipesByGroup = new Map<number, InklingKv35TreePipelines>();
	private readonly gpuObjIds = new WeakMap<object, number>();
	private nextGpuObjId = 1;
	private readonly treeBgCache = new WeakMap<
		TransientPrefillArena,
		WeakMap<GPUBuffer, { sig: string; map: Map<string, GPUBindGroup> }>
	>();
	private readonly treeCommitBgCache = new WeakMap<
		TransientPrefillArena,
		WeakMap<GPUBuffer, { sig: string; map: Map<string, GPUBindGroup> }>
	>();
	private readonly kv35Fa2: InklingKv35PrefillFa2Pipelines;
	private readonly q25KStep: Q25KStepPipelines | null;
	private readonly q25TileFill = new Uint8Array(KSTEP_PLANNER_MAX_EXPERTS);
	private readonly q3KStep: Q3KStepPipelines | null;
	private readonly q25PrefillF16: Q25PrefillF16Pipelines | null;
	private readonly cptcKStep: CptcKStepPipelines | null;
	private readonly cptcPrefillF16: CptcPrefillF16Pipelines | null;
	private readonly cptcBuildTilesFastM8: GPUComputePipeline | null;
	private readonly cptcBuildTilesM16: GPUComputePipeline | null;
	private readonly cptcW13Codec: CptcCodecSpec | null;
	private readonly trellisKStep: TrellisKStepPipelines | null;
	private readonly trellisConfig: TrellisCodebookConfig | null;
	private readonly q3PrefillRows4: Q3PrefillRows4Pipelines | null;
	private q3PrefillF16: Q3PrefillTiledM16Pipelines | null = null;
	private q3PrefillF32X: Q3PrefillTiledM16Pipelines | null = null;
	private readonly hasQ3: boolean;
	private readonly hasF16: boolean;
	private readonly maxSmem: number;
	private readonly q3PrefillOpts: { gateCap: number; upCap: number };
	/** Toggle 2D shared-memory `vec4<f16>` `BK=64` Q2.5/Q3 prefill MoE (default true when supported) for single-device A/B checks. */
	useF16PrefillMoe = true;
	/** Toggle 0-ULP `TILE_M=16` Q2.5 prefill MoE & fast atomic tile planners (default true when supported) for A/B checks. */
	useQ25M16Prefill = true;
	/** Toggle 0-ULP bit-exact 4-row Q3 prefill MoE (`T >= 64`, default true when SG32 subgroups supported) for A/B checks. */
	useQ3Rows4Prefill = true;
	/** Toggle portable WebGPU 1.0 O(N/128) atomic-histogram Q3 `TILE_M=8` planner (default true) for A/B checks. */
	useQ3FastTilePlanner = true;
	/** Toggle 0-ULP `TILE_M=3, WG_SIZE=256` CPTC verify MoE kernel (default true when supported) for A/B checks. */
	useCptcSeqHM3 = true;
	/** Toggle 0-ULP `TILE_M=4, WG_SIZE=256` CPTC verify MoE kernel for `T >= 4` (default true when supported) for A/B checks. */
	useCptcSeqHM4 = true;
	/** Opt-in 2D `BK=64` Q3 prefill MoE with lossless `vec4<f32>` activations (`13,248 B` smem on `TILE_M=16`, ~6e-7 vs `q3KStep`). */
	useQ3F32XPrefillMoe = false;
	/** Q3 f16 prefill MoE is opt-in: it changed graded answers (#9422/#9453). Q2.5 stays on via `useF16PrefillMoe`. */
	useQ3F16PrefillMoe = false;
	/**
	 * Submit each batched prefill chunk across up to this many FIFO `queue.submit()` calls instead of one,
	 * splitting between layer visits (same commands in the same order -> bit-identical outputs, 0 extra VRAM,
	 * 0 extra CPU-GPU waits). Protects 8-10-core 16 GB Macs (especially on battery or long context) from macOS
	 * Metal `kIOGPUCommandBufferCallbackErrorTimeout`. Integer in `1..16`; default `8` (`1` = single unsplit submit).
	 */
	private _prefillSubmitChunks = REAL_PREFILL_DEFAULT_SUBMIT_CHUNKS;
	private _prefillSubmitChunksCustomized = false;
	get prefillSubmitChunks(): number {
		return this._prefillSubmitChunks;
	}
	set prefillSubmitChunks(value: number) {
		this._prefillSubmitChunks = value;
		this._prefillSubmitChunksCustomized = true;
	}
	private earlyBoundedMapPipe: GPUComputePipeline | null = null;

	private ensureEarlyBoundedMapPipe(): GPUComputePipeline {
		if (!this.earlyBoundedMapPipe) {
			const label = "real_prefill_map_bounded_picks";
			this.earlyBoundedMapPipe = this.device.createComputePipeline({
				label,
				layout: "auto",
				compute: {
					module: this.device.createShaderModule({ label, code: MAP_BOUNDED_PICKS_WGSL }),
					entryPoint: "main",
				},
			});
		}
		return this.earlyBoundedMapPipe;
	}

	private ensureEarlyBoundedState(
		arena: TransientPrefillArena,
		bounded: BoundedExpertController,
		expertsPerLayer: number,
	): EarlyBoundedArenaState | null {
		const numLayers = bounded.numLayers;
		if (numLayers < 1 || expertsPerLayer < 1) return null;
		const storageAlign = Math.max(256, this.device.limits.minStorageBufferOffsetAlignment);
		const rowBytes = Math.ceil((expertsPerLayer * 4) / storageAlign) * storageAlign;
		const tableBytes = Math.max(256, numLayers * rowBytes);
		if (
			expertsPerLayer * 4 > this.device.limits.maxStorageBufferBindingSize ||
			tableBytes > this.device.limits.maxBufferSize
		) {
			return null;
		}
		const prev = arena.earlyBounded;
		if (prev && prev.numLayers === numLayers && prev.expertsPerLayer === expertsPerLayer) {
			if (prev.controller !== bounded) {
				prev.controller = bounded;
				prev.sentVersion.fill(-1);
			}
			return prev;
		}
		if (prev) {
			const idx = arena.buffers.indexOf(prev.tableBuf);
			if (idx >= 0) arena.buffers.splice(idx, 1);
			destroyBufferSafely(prev.tableBuf);
			arena.earlyBounded = null;
			arena.bindGroups.clear();
		}
		const tableBuf = this.device.createBuffer({
			label: "real_prefill_early_slot_table",
			size: tableBytes,
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
		});
		arena.buffers.push(tableBuf);
		const sent = Array.from({ length: numLayers }, () => new Uint32Array(expertsPerLayer));
		const sentVersion = new Int32Array(numLayers).fill(-1);
		const state: EarlyBoundedArenaState = {
			controller: bounded,
			numLayers,
			expertsPerLayer,
			tableBuf,
			rowBytes,
			sent,
			sentVersion,
		};
		arena.earlyBounded = state;
		return state;
	}
	/**
	 * Token ceiling per FIFO `queue.submit()` inside layer-major bounded super-batch loops (`preEnc`, `waveEnc`,
	 * and resident-layer passes) when `prefillSubmitChunks > 1`. Default `512` (e.g., 4 FIFO submits per 2048-token
	 * layer/wave with 0 extra CPU-GPU waits). Ignored when `prefillSubmitChunks === 1`.
	 */
	superBatchSubmitTokens = REAL_PREFILL_DEFAULT_LAYER_SUBMIT_TOKENS;
	private readonly staticSconv: GPUComputePipeline;
	private readonly dynamicSconv: GPUComputePipeline;
	private speechPipelines?: ReturnType<typeof createSpeechPrefillPipelines>;
	private readonly bf16Embed: GPUComputePipeline | null;
	private readonly rmsNormBf16: GPUComputePipeline;
	private readonly useSg32Aux: boolean;
	private readonly attnRes: GPUComputePipeline;
	private readonly crossPass: GPUComputePipeline;
	private readonly msgPrep: GPUComputePipeline;
	private readonly msgDown: GPUComputePipeline;
	private readonly msgUpPostNorm: GPUComputePipeline;
	private readonly msgUpPostNorm2: GPUComputePipeline | null;
	private readonly msgUpPostNorm4: GPUComputePipeline | null;
	private msgUpParHR64Sg32: GPUComputePipeline | null = null;
	private msgUpParHWg: GPUComputePipeline | null = null;
	private msgPostNormPipe: GPUComputePipeline | null = null;
	private readonly routerLogits: GPUComputePipeline;
	private readonly routerTopK: GPUComputePipeline;
	private readonly packKv35Prep: GPUComputePipeline;
	private readonly copyKv35Slots: GPUComputePipeline;
	private readonly addInplace: GPUComputePipeline;
	private readonly copySlice: GPUComputePipeline;
	private readonly copySliceVec4: GPUComputePipeline;

	constructor(host: InklingRealPrefillHost) {
		const { q25Compact19, q25Compact20 } = assertValidQ25CompactHostOptions(host);
		this.q25Compact19 = q25Compact19;
		this.q25Compact20 = q25Compact20;
		this.device = host.device;
		this.denseFormat = host.denseFormat;
		const cfg = host.config;
		const mk = (label: string, code: string) =>
			host.device.createComputePipeline({
				label,
				layout: "auto",
				compute: { module: host.device.createShaderModule({ label, code }), entryPoint: "main" },
			});

		this.q3a = host.denseFormat === "q3a" ? createQ3APrefillGemmPipelines(host.device) : null;
		this.q4 = host.denseFormat === "q4"
			? createQ4PrefillGemmPipelines(host.device, { forceWorkgroupFallback: !host.useSubgroups })
			: null;
		const group = cfg.numAttentionHeads / cfg.numKeyValueHeads;
		this.kv35Group = group;
		this.kv35UseSubgroups = host.kv35UseSubgroups;
		this.kv35Multi = createInklingKv35MultiPipelines(host.device, group, undefined, host.kv35UseSubgroups, false, true);
		this.kv35Fa2 = createInklingKv35PrefillFa2Pipelines(
			host.device,
			host.kv35UseSubgroups ? undefined : { useSubgroups: false },
		);

		const hasQ25 = host.layers.some((l) => l.q25W13 !== undefined && l.q25W2 !== undefined);
		const hasQ3 = host.layers.some((l) => l.q3W13 !== undefined && l.q3W2 !== undefined);
		const hasCptc = host.layers.some((l) => l.cptcW13 !== undefined && l.cptcW2 !== undefined);
		const hasTrellis = host.layers.some((l) => l.trellis !== undefined);
		this.q25KStep = hasQ25 || hasCptc || hasTrellis
			? createQ25KStepPipelines(host.device, {
				gateCap: cfg.mlpGateSoftcap,
				upCap: cfg.mlpUpSoftcap,
				forceWorkgroupFallback: !host.useSubgroups,
				lazy: true,
				compact19: q25Compact19,
				compact20: q25Compact20,
			})
			: null;
		this.q3KStep = hasQ3
			? createQ3KStepPipelines(host.device, {
				gateCap: cfg.mlpGateSoftcap,
				upCap: cfg.mlpUpSoftcap,
				forceWorkgroupFallback: !host.useSubgroups,
			})
			: null;
		const hasF16 = host.device.features.has("shader-f16");
		const maxSmem = host.device.limits.maxComputeWorkgroupStorageSize;
		this.hasQ3 = hasQ3;
		this.hasF16 = hasF16;
		this.maxSmem = maxSmem;
		this.q3PrefillOpts = { gateCap: cfg.mlpGateSoftcap, upCap: cfg.mlpUpSoftcap };
		this.q25PrefillF16 =
			hasQ25 && hasF16 && maxSmem >= Q25_PREFILL_M8_SMEM_BYTES
				? createQ25PrefillF16Pipelines(host.device, {
					gateCap: cfg.mlpGateSoftcap,
					upCap: cfg.mlpUpSoftcap,
					compact19: q25Compact19,
					compact20: q25Compact20,
				})
				: null;
		if (hasCptc) {
			if (!host.cptcCodecs) {
				throw new RangeError("InklingRealBatchedPrefill requires host.cptcCodecs when layers contain CPTC experts");
			}
			const w13Codec = snapshotCptcCodec(host.cptcCodecs.w13);
			const w2Codec = snapshotCptcCodec(host.cptcCodecs.w2);
			this.cptcW13Codec = w13Codec;
			const sameCptcTable = cptcCodecsShareTable(w13Codec, w2Codec);
			const canSharedLut4096 = sameCptcTable && cptcCodecSupportsLut4096(w13Codec) && cptcCodecSupportsLut4096(w2Codec);
			const cptcK = createCptcKStepPipelines(host.device, {
				w13Codec,
				w2Codec,
				...(canSharedLut4096 ? { decodeMode: "sh_lut4096_buf" as const } : {}),
				gateCap: cfg.mlpGateSoftcap,
				upCap: cfg.mlpUpSoftcap,
				forceWorkgroupFallback: !host.useSubgroups,
				evenGroupsPerRowW13: cfg.hiddenSize % 128 === 0,
				evenGroupsPerRowW2: cfg.intermediateSize % 128 === 0,
			});
			if (cptcK.usesPairLutW13 || cptcK.usesPairLutW2 || cptcK.usesLut4096W13 || cptcK.usesLut4096W2) {
				if (!sameCptcTable) {
					throw new RangeError("CPTC w13 and w2 codecs must share identical (a0, a1, lut127) for shared LUT buffer");
				}
			}
			this.cptcKStep = cptcK;
			const cptcM16Smem = cptcK.usesPairLutW13 && cptcK.usesPairLutW2 ? Q25_PREFILL_M16_SMEM_BYTES : Q25_PREFILL_M16_SMEM_BYTES + 512;
			const cptcLutFitsF16 =
				w13Codec.lut127.every((v) => Math.abs(Math.fround(v)) < 65520) &&
				w2Codec.lut127.every((v) => Math.abs(Math.fround(v)) < 65520);
			this.cptcPrefillF16 =
				hasF16 && maxSmem >= cptcM16Smem && cptcLutFitsF16
					? createCptcPrefillF16Pipelines(host.device, {
						w13Codec,
						w2Codec,
						gateCap: cfg.mlpGateSoftcap,
						upCap: cfg.mlpUpSoftcap,
					})
					: null;
			this.cptcBuildTilesFastM8 =
				this.q25PrefillF16?.buildTilesFastM8 ??
				(this.cptcPrefillF16 && maxSmem >= Q25_BUILD_TILES_FAST_SMEM_BYTES
					? mk("cptc_prefill_build_tiles_fast_m8", Q25_BUILD_TILES_FAST_M8_WGSL)
					: null);
			this.cptcBuildTilesM16 =
				this.q25PrefillF16?.buildTilesM16 ??
				(this.cptcPrefillF16 && maxSmem >= Q25_PREFILL_M16_SMEM_BYTES
					? mk("cptc_prefill_build_tiles_m16", Q25_BUILD_TILES_M16_WGSL)
					: null);
		} else {
			this.cptcKStep = null;
			this.cptcPrefillF16 = null;
			this.cptcBuildTilesFastM8 = null;
			this.cptcBuildTilesM16 = null;
			this.cptcW13Codec = null;
		}
		if (hasTrellis) {
			if (!host.trellisConfig) {
				throw new RangeError("InklingRealBatchedPrefill requires host.trellisConfig when layers contain trellis experts");
			}
			if (cfg.hiddenSize % 768 !== 0 || cfg.intermediateSize % 384 !== 0) {
				throw new RangeError(
					`Trellis MoE requires hiddenSize (${cfg.hiddenSize}) divisible by 768 and intermediateSize (${cfg.intermediateSize}) divisible by 384`,
				);
			}
			const useTrellisSg32 = realPrefillSg32SubgroupsSupported(host.device, host.useSubgroups);
			this.trellisConfig = host.trellisConfig;
			this.trellisKStep = createTrellisKStepPipelines(host.device, {
				useF16: hasF16,
				useSubgroups: useTrellisSg32,
				fixedSubgroups32: useTrellisSg32,
				gateCap: cfg.mlpGateSoftcap,
				upCap: cfg.mlpUpSoftcap,
				rs: 4,
				blkStep: cfg.hiddenSize % 384 === 0 && cfg.intermediateSize % 384 === 0 ? 24 : cfg.hiddenSize % 192 === 0 && cfg.intermediateSize % 192 === 0 ? 12 : 8,
			});
		} else {
			this.trellisConfig = null;
			this.trellisKStep = null;
		}

		// Eagerly warm only the active lazy prefill pipelines so timed prefill compiles zero shaders
		// while unused K-step/M2/requant/KV35-attention variants stay uncompiled.
		void this.kv35Multi.prep;
		if (this.q25KStep) {
			void this.q25KStep.reduceTokens;
			if (hasQ25 && !this.q25PrefillF16) {
				void this.q25KStep.buildTiles;
				void this.q25KStep.gateUpDirect;
				void this.q25KStep.downDirect;
			}
			if (hasCptc) {
				if (this.cptcKStep?.supportsSeqHM3) {
					void this.q25KStep.buildTilesM3;
					if (this.cptcKStep.supportsF16) {
						void this.cptcKStep.gateUpSeqHM3F16ShX;
						void this.cptcKStep.downSeqHM3F16ShX;
					} else {
						void this.cptcKStep.gateUpSeqHM3F32ShX;
						void this.cptcKStep.downSeqHM3F32ShX;
					}
				}
				if (this.cptcKStep?.supportsSeqHM4) {
					void this.q25KStep.buildTilesM4;
					if (this.cptcKStep.supportsF16) {
						void this.cptcKStep.gateUpSeqHM4F16ShX;
						void this.cptcKStep.downSeqHM4F16ShX;
					} else {
						void this.cptcKStep.gateUpSeqHM4F32ShX;
						void this.cptcKStep.downSeqHM4F32ShX;
					}
				}
				if (!this.cptcKStep?.supportsSeqHM3 && !this.cptcKStep?.supportsSeqHM4) {
					void this.q25KStep.buildTilesM2;
					if (this.cptcKStep?.supportsF16) {
						void this.cptcKStep.gateUpSeqHM2F16ShX;
						void this.cptcKStep.downSeqHM2F16ShX;
					} else if (this.cptcKStep) {
						void this.cptcKStep.gateUpSeqHM2F32ShX;
						void this.cptcKStep.downSeqHM2F32ShX;
					}
				}
				if (this.cptcPrefillF16 && !this.cptcBuildTilesFastM8) {
					void this.q25KStep.buildTiles;
				}
			}
		}

		const useSg32 = realPrefillSg32SubgroupsSupported(host.device, host.useSubgroups);
		this.useSg32Aux = useSg32;
		this.q3PrefillRows4 =
			hasQ3 && this.q3KStep?.usesSubgroups && useSg32
				? createQ3PrefillRows4PipelinesSync(host.device, this.q3PrefillOpts)
				: null;

		this.staticSconv = mk("real_prefill_static_sconv", INKLING_PREFILL_STATIC_SCONV_WGSL);
		this.dynamicSconv = mk("real_prefill_dynamic_sconv", INKLING_PREFILL_DYNAMIC_SCONV_WGSL);
		this.bf16Embed = host.embedWeight ? mk("real_prefill_bf16_embed", REAL_PREFILL_BF16_EMBED_WGSL) : null;
		this.rmsNormBf16 = mk("real_prefill_rmsnorm_bf16", REAL_PREFILL_RMSNORM_BF16_WGSL);
		this.attnRes = mk(
			useSg32 ? "real_prefill_attn_res_sg32" : "real_prefill_attn_res",
			useSg32 ? REAL_PREFILL_ATTN_RES_SG32_WGSL : REAL_PREFILL_ATTN_RES_WGSL,
		);
		this.crossPass = mk(
			useSg32 ? "real_prefill_cross_pass_sg32" : "real_prefill_cross_pass",
			useSg32 ? REAL_PREFILL_CROSS_PASS_SG32_WGSL : REAL_PREFILL_CROSS_PASS_WGSL,
		);
		this.msgPrep = mk(
			useSg32 ? "real_prefill_msg_prep_sg32" : "real_prefill_msg_prep",
			useSg32 ? REAL_PREFILL_MSG_PREP_SG32_WGSL : REAL_PREFILL_MSG_PREP_WGSL,
		);
		this.msgDown = mk(
			useSg32 ? "real_prefill_msg_down_sg32" : "real_prefill_msg_down",
			useSg32 ? REAL_PREFILL_MSG_DOWN_SG32_WGSL : REAL_PREFILL_MSG_DOWN_WGSL,
		);
		this.msgUpPostNorm = mk(
			useSg32 ? "real_prefill_msg_up_postnorm_sg32_t1" : "real_prefill_msg_up_postnorm",
			useSg32 ? realPrefillMsgUpPostNormSg32WGSL(1) : REAL_PREFILL_MSG_UP_POSTNORM_WGSL,
		);
		this.msgUpPostNorm2 = useSg32
			? mk("real_prefill_msg_up_postnorm_sg32_t2", realPrefillMsgUpPostNormSg32WGSL(2))
			: null;
		this.msgUpPostNorm4 = useSg32
			? mk("real_prefill_msg_up_postnorm_sg32_t4", realPrefillMsgUpPostNormSg32WGSL(4))
			: null;
		this.routerLogits = mk(
			useSg32 ? "real_prefill_router_logits_sg32" : "real_prefill_router_logits",
			useSg32 ? REAL_PREFILL_ROUTER_LOGITS_SG32_WGSL : REAL_PREFILL_ROUTER_LOGITS_WGSL,
		);
		this.routerTopK = mk(
			useSg32 ? "real_prefill_router_topk_sg32" : "real_prefill_router_topk",
			useSg32 ? REAL_PREFILL_ROUTER_TOPK_SG32_WGSL : REAL_PREFILL_ROUTER_TOPK_WGSL,
		);
		this.packKv35Prep = mk("real_prefill_pack_kv35_prep", REAL_PREFILL_PACK_KV35_PREP_WGSL);
		this.copyKv35Slots = mk("real_prefill_copy_kv35_slots", REAL_PREFILL_COPY_KV35_SLOTS_WGSL);
		this.addInplace = mk("real_prefill_add_inplace", REAL_PREFILL_ADD_INPLACE_WGSL);
		this.copySlice = mk("real_prefill_copy_slice", REAL_PREFILL_COPY_SLICE_WGSL);
		this.copySliceVec4 = mk("real_prefill_copy_slice_vec4", REAL_PREFILL_COPY_SLICE_VEC4_WGSL);
	}


	private ensureKv35MultiShared(): InklingKv35MultiPipelines {
		if (this.kv35MultiShared === undefined) {
			this.kv35MultiShared = this.kv35UseSubgroups
				? createInklingKv35MultiPipelines(this.device, this.kv35Group, undefined, true, true, true)
				: null;
		}
		return this.kv35MultiShared ?? this.kv35Multi;
	}

	private ensureMsgUpParH(useR64Sg32: boolean): { up: GPUComputePipeline; postNorm: GPUComputePipeline } {
		const mk = (label: string, code: string) =>
			this.device.createComputePipeline({
				label,
				layout: "auto",
				compute: { module: this.device.createShaderModule({ label, code }), entryPoint: "main" },
			});
		if (!this.msgPostNormPipe) {
			this.msgPostNormPipe = mk(
				this.useSg32Aux ? "real_prefill_msg_post_norm_sg32" : "real_prefill_msg_post_norm_wg",
				realPrefillMsgPostNormWGSL(this.useSg32Aux),
			);
		}
		if (useR64Sg32) {
			this.msgUpParHR64Sg32 ??= mk("real_prefill_msg_up_parh_r64_sg32", REAL_PREFILL_MSG_UP_PARH_R64_SG32_WGSL);
			return { up: this.msgUpParHR64Sg32, postNorm: this.msgPostNormPipe };
		}
		this.msgUpParHWg ??= mk("real_prefill_msg_up_parh_wg", REAL_PREFILL_MSG_UP_PARH_WG_WGSL);
		return { up: this.msgUpParHWg, postNorm: this.msgPostNormPipe };
	}

	private createQ3PrefillTiledM16(keepXF32: boolean): Q3PrefillTiledM16Pipelines {
		const mk = (label: string, code: string) =>
			this.device.createComputePipeline({
				label,
				layout: "auto",
				compute: { module: this.device.createShaderModule({ label, code }), entryPoint: "main" },
			});
		const tag = keepXF32 ? "f32x" : "f16";
		return {
			buildTilesM16: mk("q3_prefill_build_tiles_m16", Q3_BUILD_TILES_M16_WGSL),
			gateUpM8: mk(
				`q3_prefill_${tag}_bk64_gate_up_m8`,
				keepXF32 ? q3PrefillGateUpF32XWGSL(8, this.q3PrefillOpts) : q3PrefillGateUpF16WGSL(8, this.q3PrefillOpts),
			),
			downM8: mk(
				`q3_prefill_${tag}_bk64_down_m8`,
				keepXF32 ? q3PrefillDownF32XWGSL(8) : q3PrefillDownF16WGSL(8),
			),
			gateUpM16: mk(
				`q3_prefill_${tag}_bk64_gate_up_m16`,
				keepXF32 ? q3PrefillGateUpF32XWGSL(16, this.q3PrefillOpts) : q3PrefillGateUpF16WGSL(16, this.q3PrefillOpts),
			),
			downM16: mk(
				`q3_prefill_${tag}_bk64_down_m16`,
				keepXF32 ? q3PrefillDownF32XWGSL(16) : q3PrefillDownF16WGSL(16),
			),
		};
	}

	private ensureQ3PrefillF16(): Q3PrefillTiledM16Pipelines | null {
		if (this.q3PrefillF16) return this.q3PrefillF16;
		if (!this.hasQ3 || !this.hasF16 || this.maxSmem < Q3_PREFILL_M16_SMEM_BYTES) return null;
		this.q3PrefillF16 = this.createQ3PrefillTiledM16(false);
		return this.q3PrefillF16;
	}

	private ensureQ3PrefillF32X(): Q3PrefillTiledM16Pipelines | null {
		if (this.q3PrefillF32X) return this.q3PrefillF32X;
		if (!this.hasQ3 || !this.hasF16 || this.maxSmem < Q3_PREFILL_F32X_M16_SMEM_BYTES) return null;
		this.q3PrefillF32X = this.createQ3PrefillTiledM16(true);
		return this.q3PrefillF32X;
	}

	/** Check whether the host engine configuration is supported by batched Q3A + Q2.5/Q3 + KV35 prefill. */
	static isEligible(host: InklingRealPrefillHost): boolean {
		const cfg = host.config;
		const H = cfg.hiddenSize;
		const I = cfg.intermediateSize;
		const numLoop = cfg.loopEnd - cfg.loopStart;
		if (cfg.headDim !== 128 || cfg.dRel !== 16) return false;
		if (H % 64 !== 0 || I % 64 !== 0) return false;
		if (cfg.nRoutedExperts < 1 || cfg.nRoutedExperts > KSTEP_PLANNER_MAX_EXPERTS) return false;
		if (cfg.numExpertsPerTok < 1 || cfg.numExpertsPerTok > 32) return false;
		if (host.maxBlocks > 15) return false;
		if (numLoop > 0 && (cfg.gateRank < 2 || cfg.gateRank > 64 || cfg.gateRank % 2 !== 0)) return false;
		if (host.embedWeight === null && host.q4Embed === null && host.cpuEmbedUploader === null) return false;
		const expectedDenseBufs = host.denseFormat === "q3a" ? 3 : 2;
		for (const lw of host.layers) {
			const fusedW = host.fusedAttnWeightsOf(lw);
			if (!fusedW || fusedW.length !== expectedDenseBufs) return false;
			const woW = host.quantizedWeightsOf(lw.wo);
			if (!woW || woW.length !== expectedDenseBufs) return false;
			if (!lw.isSliding) {
				if (!lw.kDynProj || !lw.vDynProj) return false;
				const kd = host.quantizedWeightsOf(lw.kDynProj);
				const vd = host.quantizedWeightsOf(lw.vDynProj);
				if (!kd || kd.length !== expectedDenseBufs || !vd || vd.length !== expectedDenseBufs) return false;
			}
			const hasQ25 = lw.q25W13 !== undefined && lw.q25W2 !== undefined;
			const hasQ3 = lw.q3W13 !== undefined && lw.q3W2 !== undefined;
			const hasCptc = lw.cptcW13 !== undefined && lw.cptcW2 !== undefined;
			const hasTrellis = lw.trellis !== undefined;
			if (!hasQ25 && !hasQ3 && !hasCptc && !hasTrellis) return false;
			if (hasCptc && !host.cptcCodecs) return false;
			if (hasTrellis && (!host.trellisConfig || H % 768 !== 0 || I % 384 !== 0)) return false;
			if ((hasQ25 || hasCptc || hasTrellis) && (H % 128 !== 0 || I % 128 !== 0)) return false;
		}
		return true;
	}

	/**
	 * Choose the largest safe transient arena `capT` (up to `maxTokens`, default `REAL_PREFILL_MAX_CHUNK = 256`)
	 * whose single-buffer allocations stay within the device's `maxStorageBufferBindingSize` and `maxBufferSize`
	 * limits and satisfy `kv35MultiPrep` slice offset alignment when `capT > KV35_MULTI_MAX_TOKENS`.
	 * Returns 0 when no eligible batched chunk fits.
	 */
	static chooseCapT(host: InklingRealPrefillHost, maxTokens = REAL_PREFILL_MAX_CHUNK): number {
		const target = Math.max(REAL_PREFILL_MIN_CHUNK, Math.min(REAL_PREFILL_MAX_CHUNK, Math.floor(maxTokens)));
		const cfg = host.config;
		const H = cfg.hiddenSize;
		const nQ = cfg.numAttentionHeads * cfg.headDim;
		const nKV = cfg.numKeyValueHeads * cfg.headDim;
		const nR = cfg.numAttentionHeads * cfg.dRel;
		const I = cfg.intermediateSize;
		const topK = cfg.numExpertsPerTok;
		const numLoop = cfg.loopEnd - cfg.loopStart;
		const schedBlocks = analyzeScheduleBlocks(cfg, host.schedule);
		const blockSlots = Math.max(1, schedBlocks.maxBlocks);
		const needsCrossPass = numLoop > 0 && (schedBlocks.hasMultiPassLoop || schedBlocks.hasMsgPass);
		const inStride = nQ + 2 * nKV + nR;
		const hasSliding = host.schedule.some(step => step.isSliding);
		const lim = host.device.limits;
		const maxBinding = Math.min(lim.maxStorageBufferBindingSize, lim.maxBufferSize);
		const offsetAlign = Math.max(256, lim.minStorageBufferOffsetAlignment);
		const canSliceKv35 =
			(KV35_MULTI_MAX_TOKENS * inStride * 4) % offsetAlign === 0 &&
			(KV35_MULTI_MAX_TOKENS * nQ * 4) % offsetAlign === 0 &&
			(KV35_MULTI_MAX_TOKENS * nR * 4) % offsetAlign === 0;
		const upper = canSliceKv35 ? target : Math.min(target, KV35_MULTI_MAX_TOKENS);
		const maxSingleBufferBytes = (capT: number): number => {
			const alignF32 = Math.max(64, offsetAlign / 4);
			const dynRows = cfg.numKeyValueHeads * 4;
			const hasFusedDyn = hasValidFusedDynStarts(host.fusedAttnStarts, cfg);
			const sinkEndF32 =
				alignUp(alignUp(alignUp(capT * nQ, alignF32) + capT * nQ, alignF32) + capT * nR, alignF32) +
				capT * cfg.numAttentionHeads;
			const qgrsBytes =
				(hasFusedDyn
					? alignUp(alignUp(sinkEndF32, alignF32) + capT * dynRows, alignF32) + capT * dynRows
					: sinkEndF32) * 4;
			const kvStageBytes = (alignUp(capT * nKV, alignF32) + capT * nKV) * 4;
			const slideSlots = hasSliding ? alignUp(cfg.slidingWindowSize + capT, 8) : 0;
			const slideDataBytes = hasSliding ? kvCombinedWordsKv35(slideSlots, cfg.numKeyValueHeads) * 4 : 0;
			const slideMetaBytes = hasSliding ? kvCombinedMetaWordsKv35(slideSlots, cfg.numKeyValueHeads) * 4 : 0;
			return Math.max(
				blockSlots * capT * H * 4,
				needsCrossPass ? 4 * capT * H * 4 : 0,
				needsCrossPass && schedBlocks.maxPrevPassBlocks > 0 ? schedBlocks.maxPrevPassBlocks * capT * H * 4 : 0,
				Math.max(numLoop > 0 ? 3 * capT * 2 * H * 4 : 0, capT * topK * H * 4),
				Math.max(3 * capT * H * 4, qgrsBytes, capT * topK * I * 4),
				Math.max(numLoop > 0 ? 3 * capT * H * 4 : 0, capT * inStride * 4),
				kvStageBytes,
				slideDataBytes,
				slideMetaBytes,
			);
		};
		for (const candidate of [upper, 128, 64, 32, REAL_PREFILL_MIN_CHUNK]) {
			const c = Math.min(upper, candidate);
			if (c >= REAL_PREFILL_MIN_CHUNK && maxSingleBufferBytes(c) <= maxBinding) return c;
		}
		return 0;
	}

	/**
	 * Partition the visit schedule into layer-major phases (pre-loop, post-loop, and — when any
	 * looped layer is bounded — pass-by-pass looped phases for Pass 0..numPasses-1) and chunk-major
	 * phases (fully resident regions such as resident looped blocks, which need 0 readbacks and 0
	 * extra super-batch loop state).
	 */
	static planBoundedPhases(host: InklingRealPrefillHost): BoundedPrefillPhasePlan {
		const bounded = host.boundedExperts;
		const sched = host.schedule;
		if (!bounded?.plan.isBounded || sched.length === 0) {
			return {
				phases: [],
				visitEntryBlocks: [],
				maxSuperBlocks: 0,
				hasLayerMajor: false,
				hasLoopLayerMajor: false,
				maxPrevPassBlocks: 0,
				preXBlockSlot: -1,
				prevPassFinalXBlockSlot: -1,
			};
		}
		const cfg = host.config;
		const visitEntryBlocks = new Array<number>(sched.length);
		const visitExitBlocks = new Array<number>(sched.length);
		let numBlocks = 0;
		let numPreBlocks = 0;
		let prevPassIdx = 0;
		for (let v = 0; v < sched.length; v++) {
			const step = sched[v]!;
			if (step.visit === cfg.loopStart) numPreBlocks = numBlocks;
			if (step.passIdx > prevPassIdx) {
				numBlocks = numPreBlocks;
				prevPassIdx = step.passIdx;
			}
			visitEntryBlocks[v] = numBlocks;
			if (step.isBoundary) numBlocks++;
			visitExitBlocks[v] = numBlocks;
		}

		const hasLoop = cfg.loopEnd > cfg.loopStart && cfg.numPasses > 0;
		let loopFirst = -1;
		let loopLast = -1;
		if (hasLoop) {
			for (let v = 0; v < sched.length; v++) {
				const step = sched[v]!;
				const inLoop =
					step.visit === cfg.loopStart ||
					step.passIdx > 0 ||
					step.loopOffset >= 0 ||
					(step.layerIdx >= cfg.loopStart && step.layerIdx < cfg.loopEnd);
				if (inLoop) {
					if (loopFirst < 0) loopFirst = v;
					loopLast = v;
				}
			}
		}

		const phases: BoundedPrefillPhase[] = [];
		let hasLayerMajor = false;
		let hasLoopLayerMajor = false;
		let maxSuperBlocks = 0;
		let maxPrevPassBlocks = 0;
		let preXBlockSlot = -1;
		let maxLoopExitBlocks = 0;

		const pushNonLoopRange = (vStart: number, vEnd: number) => {
			if (vEnd <= vStart) return;
			let anyBounded = false;
			for (let v = vStart; v < vEnd; v++) {
				if (bounded.needsResolution(sched[v]!.layerIdx)) {
					anyBounded = true;
					break;
				}
			}
			const kind: "layer-major" | "chunk-major" = anyBounded ? "layer-major" : "chunk-major";
			if (kind === "layer-major") hasLayerMajor = true;
			const entryBlocks = visitEntryBlocks[vStart]!;
			const exitBlocks = visitExitBlocks[vEnd - 1]!;
			const prev = phases[phases.length - 1];
			if (prev && prev.kind === "chunk-major" && kind === "chunk-major") {
				phases[phases.length - 1] = {
					kind: "chunk-major",
					vStart: prev.vStart,
					vEnd,
					entryBlocks: prev.entryBlocks,
					exitBlocks,
				};
			} else {
				phases.push({ kind, vStart, vEnd, entryBlocks, exitBlocks });
			}
			if (entryBlocks > maxSuperBlocks) maxSuperBlocks = entryBlocks;
			if (exitBlocks > maxSuperBlocks) maxSuperBlocks = exitBlocks;
		};

		if (loopFirst < 0) {
			pushNonLoopRange(0, sched.length);
		} else {
			pushNonLoopRange(0, loopFirst);

			// Partition [loopFirst, loopLast + 1) by contiguous passIdx (Pass 0, Pass 1, Pass 2, ...).
			const loopPassRanges: Array<{ passIdx: number; vStart: number; vEnd: number }> = [];
			let anyLoopBounded = false;
			for (let v = loopFirst; v <= loopLast; v++) {
				const step = sched[v]!;
				if (bounded.needsResolution(step.layerIdx)) anyLoopBounded = true;
				const last = loopPassRanges[loopPassRanges.length - 1];
				if (last && last.passIdx === step.passIdx) {
					last.vEnd = v + 1;
				} else {
					loopPassRanges.push({ passIdx: step.passIdx, vStart: v, vEnd: v + 1 });
				}
			}

			// Verify every pass transition has a valid non-negative cachedBlocks slice & message offsets.
			let canLoopLayerMajor = anyLoopBounded && loopPassRanges.length > 0;
			if (canLoopLayerMajor && loopPassRanges.length > 1) {
				if (sched[loopFirst]!.visit !== cfg.loopStart) canLoopLayerMajor = false;
				for (let p = 0; p < loopPassRanges.length && canLoopLayerMajor; p++) {
					const pr = loopPassRanges[p]!;
					if (p > 0) {
						for (let v = pr.vStart; v < pr.vEnd; v++) {
							if (sched[v]!.loopOffset < 0) {
								canLoopLayerMajor = false;
								break;
							}
						}
					}
					if (p + 1 < loopPassRanges.length) {
						const exitB = visitExitBlocks[pr.vEnd - 1]!;
						if (exitB < numPreBlocks + 1) canLoopLayerMajor = false;
					}
				}
			}

			if (canLoopLayerMajor) {
				hasLayerMajor = true;
				const multiPass = loopPassRanges.length > 1;
				if (multiPass) {
					hasLoopLayerMajor = true;
					// When each loop pass starts with a boundary write at `numPreBlocks`, `sb.blocks[numPreBlocks]`
					// naturally preserves `preX` bit-for-bit across all passes (0 extra `sb.preX` bytes!).
					let preXInBlocksSafe = sched[loopFirst]!.isBoundary;
					for (let p = 0; p < loopPassRanges.length && preXInBlocksSafe; p++) {
						const pr = loopPassRanges[p]!;
						if (!sched[pr.vStart]!.isBoundary || visitEntryBlocks[pr.vStart]! !== numPreBlocks) {
							preXInBlocksSafe = false;
							break;
						}
						for (let v = pr.vStart + 1; v < pr.vEnd; v++) {
							if (sched[v]!.isBoundary && visitEntryBlocks[v]! === numPreBlocks) {
								preXInBlocksSafe = false;
								break;
							}
						}
					}
					if (preXInBlocksSafe) preXBlockSlot = numPreBlocks;
				}
				let prevSnapCached = 0;
				for (let p = 0; p < loopPassRanges.length; p++) {
					const pr = loopPassRanges[p]!;
					const entryBlocks = visitEntryBlocks[pr.vStart]!;
					const exitBlocks = visitExitBlocks[pr.vEnd - 1]!;
					if (exitBlocks > maxLoopExitBlocks) maxLoopExitBlocks = exitBlocks;
					const snapshotsPrevPass = multiPass && p + 1 < loopPassRanges.length;
					const snapshotStartBlock = snapshotsPrevPass ? numPreBlocks + 1 : 0;
					const snapshotCachedBlocks = snapshotsPrevPass ? exitBlocks - snapshotStartBlock : 0;
					if (snapshotCachedBlocks > maxPrevPassBlocks) maxPrevPassBlocks = snapshotCachedBlocks;
					phases.push({
						kind: "layer-major",
						vStart: pr.vStart,
						vEnd: pr.vEnd,
						entryBlocks,
						exitBlocks,
						isLoopPass: true,
						passIdx: pr.passIdx,
						savesPreLoop: multiPass && p === 0,
						usesPrevPass: multiPass && p > 0,
						prevPassCachedBlocks: multiPass && p > 0 ? prevSnapCached : 0,
						snapshotsPrevPass,
						snapshotStartBlock,
						snapshotCachedBlocks,
					});
					prevSnapCached = snapshotCachedBlocks;
					if (entryBlocks > maxSuperBlocks) maxSuperBlocks = entryBlocks;
					if (exitBlocks > maxSuperBlocks) maxSuperBlocks = exitBlocks;
				}
			} else {
				const entryBlocks = visitEntryBlocks[loopFirst]!;
				const exitBlocks = visitExitBlocks[loopLast]!;
				const prev = phases[phases.length - 1];
				if (prev && prev.kind === "chunk-major") {
					phases[phases.length - 1] = {
						kind: "chunk-major",
						vStart: prev.vStart,
						vEnd: loopLast + 1,
						entryBlocks: prev.entryBlocks,
						exitBlocks,
					};
				} else {
					phases.push({ kind: "chunk-major", vStart: loopFirst, vEnd: loopLast + 1, entryBlocks, exitBlocks });
				}
				if (entryBlocks > maxSuperBlocks) maxSuperBlocks = entryBlocks;
				if (exitBlocks > maxSuperBlocks) maxSuperBlocks = exitBlocks;
			}

			pushNonLoopRange(loopLast + 1, sched.length);
		}
		// Any post-loop `sb.blocks` slot (`>= maxLoopExitBlocks`) is dead throughout the loop passes and
		// cleanly aliases `sb.prevPassFinalX` (saving a full `capSuperT * H * 4` buffer inside 256 MiB!).
		const prevPassFinalXBlockSlot =
			hasLoopLayerMajor && maxSuperBlocks > maxLoopExitBlocks ? maxLoopExitBlocks : -1;
		return {
			phases,
			visitEntryBlocks,
			maxSuperBlocks,
			hasLayerMajor,
			hasLoopLayerMajor,
			maxPrevPassBlocks,
			preXBlockSlot,
			prevPassFinalXBlockSlot,
		};
	}

	/**
	 * Choose the largest safe super-batch token capacity `superT` (> `capT`) for phase-grouped
	 * layer-major bounded prefill within `maxSuperBytes` and `device.limits.maxBufferSize`.
	 * Returns 0 when layer-major super-batching is disabled, unnecessary (`prefixCount <= capT`),
	 * or infeasible on the current adapter limits.
	 */
	static chooseBoundedSuperBatchT(
		host: InklingRealPrefillHost,
		capT: number,
		prefixCount: number,
		requestedMaxTokens = BOUNDED_PREFILL_DEFAULT_SUPER_BATCH_TOKENS,
		maxSuperBytes = BOUNDED_PREFILL_MAX_SUPER_BATCH_BYTES,
	): number {
		if (!host.boundedExperts?.plan.isBounded) return 0;
		if (capT < REAL_PREFILL_MIN_CHUNK || prefixCount < capT + REAL_PREFILL_MIN_CHUNK) return 0;
		if (!Number.isFinite(requestedMaxTokens) || requestedMaxTokens < capT + REAL_PREFILL_MIN_CHUNK) return 0;
		const plan = InklingRealBatchedPrefill.planBoundedPhases(host);
		if (!plan.hasLayerMajor) return 0;

		const cfg = host.config;
		const H = cfg.hiddenSize;
		const topK = cfg.numExpertsPerTok;
		const numLoop = cfg.loopEnd - cfg.loopStart;
		const maxBuf = host.device.limits.maxBufferSize;
		const maxBind = host.device.limits.maxStorageBufferBindingSize;
		const storageAlign = Math.max(256, host.device.limits.minStorageBufferOffsetAlignment ?? 256);
		const schedBlocks = analyzeScheduleBlocks(cfg, host.schedule);
		const needsCrossPass = numLoop > 0 && (schedBlocks.hasMultiPassLoop || schedBlocks.hasMsgPass);
		const layerMessagesBytes = needsCrossPass ? 4 * capT * H * 4 : 0;
		const canAliasFinalX =
			plan.hasLoopLayerMajor &&
			plan.prevPassFinalXBlockSlot >= 0 &&
			plan.prevPassFinalXBlockSlot < plan.maxSuperBlocks &&
			(H * 4) % storageAlign === 0;
		const needsSeparatePreX = plan.hasLoopLayerMajor && plan.preXBlockSlot < 0;

		const fits = (s: number): boolean => {
			if (plan.hasLoopLayerMajor && s > 0xffff) return false;
			const xCurBytes = s * H * 4;
			const blocksBytes = Math.max(1, plan.maxSuperBlocks) * s * H * 4;
			const mlpInBytes = s * H * 4;
			const moeOutOff = alignUp(mlpInBytes, storageAlign);
			const moeOutBytes = s * H * 4;
			const moeAndMsgBytes = Math.max(moeOutBytes, layerMessagesBytes);
			const sharedBytes = moeOutOff + moeAndMsgBytes;
			const routerBytes = s * topK * 4;
			const prevPassBlocksBytes =
				plan.hasLoopLayerMajor && plan.maxPrevPassBlocks > 0 ? plan.maxPrevPassBlocks * s * H * 4 : 0;
			const loopExtraBytes = plan.hasLoopLayerMajor
				? (needsSeparatePreX ? xCurBytes : 0) + (canAliasFinalX ? 0 : xCurBytes) + prevPassBlocksBytes
				: 0;
			const largestBuf = Math.max(xCurBytes, blocksBytes, sharedBytes, routerBytes, prevPassBlocksBytes);
			if (largestBuf > maxBuf) return false;
			if (layerMessagesBytes > maxBind) return false;
			if (plan.hasLoopLayerMajor) {
				if (xCurBytes > maxBind || prevPassBlocksBytes > maxBind) return false;
			}
			const superStateBytes =
				xCurBytes + blocksBytes + sharedBytes + 3 * routerBytes + loopExtraBytes;
			return superStateBytes <= maxSuperBytes;
		};

		const target = Math.min(Math.floor(requestedMaxTokens), prefixCount);
		if (fits(target)) return target;
		// Binary search largest feasible token count >= capT + REAL_PREFILL_MIN_CHUNK
		let lo = capT + REAL_PREFILL_MIN_CHUNK;
		let hi = target;
		if (!fits(lo)) return 0;
		while (lo < hi) {
			const mid = Math.ceil((lo + hi) / 2);
			if (fits(mid)) lo = mid;
			else hi = mid - 1;
		}
		return lo;
	}

	/** Allocate transient scratch buffers for one `runPrefill()` session. Caller MUST call `destroyArena()` in `finally`. */
	allocateArena(
		host: InklingRealPrefillHost,
		capT = REAL_PREFILL_MAX_CHUNK,
		superBatchOpts?: {
			capSuperT: number;
			maxSuperBlocks: number;
			hasLoopLayerMajor?: boolean;
			maxPrevPassBlocks?: number;
			preXBlockSlot?: number;
			prevPassFinalXBlockSlot?: number;
		},
	): TransientPrefillArena {
		const cfg = host.config;
		const H = cfg.hiddenSize;
		const nQ = cfg.numAttentionHeads * cfg.headDim;
		const nKV = cfg.numKeyValueHeads * cfg.headDim;
		const nR = cfg.numAttentionHeads * cfg.dRel;
		const E = cfg.nRoutedExperts;
		const I = cfg.intermediateSize;
		const topK = cfg.numExpertsPerTok;
		const numLoop = cfg.loopEnd - cfg.loopStart;
		const R = cfg.gateRank;
		const hasSliding = host.schedule.some((s) => s.isSliding);
		const storageAlign = Math.max(256, this.device.limits.minStorageBufferOffsetAlignment);
		const alignF32 = Math.max(64, storageAlign / 4);

		const buffers: GPUBuffer[] = [];
		const mkStorage = (bytes: number, extraUsage = 0): GPUBuffer => {
			const b = this.device.createBuffer({
				size: Math.max(16, Math.ceil(bytes / 4) * 4),
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC | extraUsage,
			});
			buffers.push(b);
			return b;
		};

		const mkCopyBuf = (bytes: number): GPUBuffer => {
			const b = this.device.createBuffer({
				size: Math.max(16, Math.ceil(bytes / 4) * 4),
				usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
			});
			buffers.push(b);
			return b;
		};

		try {
			const schedBlocks = analyzeScheduleBlocks(cfg, host.schedule);
			const needsCrossPass = numLoop > 0 && (schedBlocks.hasMultiPassLoop || schedBlocks.hasMsgPass);
			const layerMessagesBytes = needsCrossPass ? 4 * capT * H * 4 : 0;
			const hasSuperBatch = Boolean(superBatchOpts && superBatchOpts.capSuperT > capT);
			const chunkBlockSlots = Math.max(
				1,
				schedBlocks.maxBlocks,
				hasSuperBatch ? superBatchOpts!.maxSuperBlocks : 0,
			);
			const chunkBlocksBuf = mkStorage(chunkBlockSlots * capT * H * 4);
			let layerMessagesBinding: PrefillSliceBinding | null = null;
			let chunkPrevPassBlocks: PrefillSliceBinding | null = null;
			let chunkPrevPassFinalX: PrefillSliceBinding | null = null;
			let superBatch: SuperBatchArena | null = null;
			if (hasSuperBatch) {
				const capSuperT = superBatchOpts!.capSuperT;
				const maxSuperBlocks = superBatchOpts!.maxSuperBlocks;
				const inferredPlan =
					superBatchOpts!.hasLoopLayerMajor === undefined ||
					superBatchOpts!.maxPrevPassBlocks === undefined ||
					superBatchOpts!.preXBlockSlot === undefined ||
					superBatchOpts!.prevPassFinalXBlockSlot === undefined
						? InklingRealBatchedPrefill.planBoundedPhases(host)
						: null;
				const hasLoopLayerMajor = superBatchOpts!.hasLoopLayerMajor ?? inferredPlan?.hasLoopLayerMajor ?? false;
				const maxPrevPassBlocks = superBatchOpts!.maxPrevPassBlocks ?? inferredPlan?.maxPrevPassBlocks ?? 0;
				const preXBlockSlot = hasLoopLayerMajor ? (superBatchOpts!.preXBlockSlot ?? inferredPlan?.preXBlockSlot ?? -1) : -1;
				const finalXSlot = hasLoopLayerMajor
					? (superBatchOpts!.prevPassFinalXBlockSlot ?? inferredPlan?.prevPassFinalXBlockSlot ?? -1)
					: -1;
				const canAliasFinalX =
					hasLoopLayerMajor &&
					finalXSlot >= 0 &&
					finalXSlot < maxSuperBlocks &&
					(H * 4) % storageAlign === 0;
				const mlpInBytes = capSuperT * H * 4;
				const moeOutByteOffset = alignUp(mlpInBytes, storageAlign);
				const moeOutBytes = capSuperT * H * 4;
				const sharedBytes = moeOutByteOffset + Math.max(moeOutBytes, layerMessagesBytes);
				const sharedBuf = layerMessagesBytes > 0 ? mkStorage(sharedBytes) : mkCopyBuf(sharedBytes);
				const layerMessages: PrefillSliceBinding | null =
					layerMessagesBytes > 0
						? { buffer: sharedBuf, offset: moeOutByteOffset, size: layerMessagesBytes }
						: null;
				layerMessagesBinding = layerMessages;
				const blocksBufSize = Math.max(1, maxSuperBlocks) * capSuperT * H * 4;
				const blocksBuf = canAliasFinalX ? mkStorage(blocksBufSize) : mkCopyBuf(blocksBufSize);
				const prevPassFinalX: PrefillSliceBinding | null = !hasLoopLayerMajor
					? null
					: canAliasFinalX
						? { buffer: blocksBuf, offset: finalXSlot * capSuperT * H * 4, size: capSuperT * H * 4 }
						: { buffer: mkStorage(capSuperT * H * 4), offset: 0, size: capSuperT * H * 4 };
				const sbPrevPassBlocks = hasLoopLayerMajor
					? mkStorage(maxPrevPassBlocks > 0 ? maxPrevPassBlocks * capSuperT * H * 4 : 16)
					: null;
				const routerIdsRead = this.device.createBuffer({
					size: Math.max(16, Math.ceil((capSuperT * topK * 4) / 4) * 4),
					usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
				});
				buffers.push(routerIdsRead);
				superBatch = {
					capSuperT,
					maxSuperBlocks,
					maxPrevPassBlocks,
					preXBlockSlot,
					xCur: mkCopyBuf(capSuperT * H * 4),
					blocks: blocksBuf,
					preX: hasLoopLayerMajor && preXBlockSlot < 0 ? mkCopyBuf(capSuperT * H * 4) : null,
					prevPassFinalX,
					prevPassBlocks: sbPrevPassBlocks,
					layerMessages,
					sharedBuf,
					mlpInByteOffset: 0,
					moeOutByteOffset,
					routerWts: mkCopyBuf(capSuperT * topK * 4),
					routerIdsRead,
					routerIdsMapped: mkCopyBuf(capSuperT * topK * 4),
				};
				if (needsCrossPass && sbPrevPassBlocks && prevPassFinalX) {
					const chunkPbBytes = schedBlocks.maxPrevPassBlocks > 0 ? schedBlocks.maxPrevPassBlocks * capT * H * 4 : 16;
					if (chunkPbBytes <= sbPrevPassBlocks.size && capT * H * 4 <= prevPassFinalX.size) {
						chunkPrevPassBlocks = { buffer: sbPrevPassBlocks, offset: 0, size: chunkPbBytes };
						chunkPrevPassFinalX = { buffer: prevPassFinalX.buffer, offset: prevPassFinalX.offset, size: capT * H * 4 };
					}
				}
			}
			if (needsCrossPass) {
				if (!layerMessagesBinding) {
					layerMessagesBinding = { buffer: mkStorage(layerMessagesBytes), offset: 0, size: layerMessagesBytes };
				}
				if (!chunkPrevPassBlocks) {
					const chunkPbBytes = schedBlocks.maxPrevPassBlocks > 0 ? schedBlocks.maxPrevPassBlocks * capT * H * 4 : 16;
					chunkPrevPassBlocks = { buffer: mkStorage(chunkPbBytes), offset: 0, size: chunkPbBytes };
				}
				if (!chunkPrevPassFinalX) {
					const canAliasChunkFinalX =
						schedBlocks.hasMultiPassLoop &&
						schedBlocks.maxLoopBlocks < chunkBlockSlots &&
						(schedBlocks.maxLoopBlocks * capT * H * 4) % storageAlign === 0;
					chunkPrevPassFinalX = canAliasChunkFinalX
						? {
								buffer: chunkBlocksBuf,
								offset: schedBlocks.maxLoopBlocks * capT * H * 4,
								size: capT * H * 4,
							}
						: { buffer: mkStorage(capT * H * 4), offset: 0, size: capT * H * 4 };
				}
			}

			const kStageOffF32 = 0;
			const vStageOffF32 = alignUp(capT * nKV, alignF32);
			const kvStageBytes = (vStageOffF32 + capT * nKV) * 4;

			const dynRows = cfg.numKeyValueHeads * 4;
			const hasFusedDyn = hasValidFusedDynStarts(host.fusedAttnStarts, cfg);
			const qOff = 0;
			const gateOff = alignUp(qOff + capT * nQ, alignF32);
			const rOff = alignUp(gateOff + capT * nQ, alignF32);
			const sinkOff = alignUp(rOff + capT * nR, alignF32);
			const kDynOff = hasFusedDyn ? alignUp(sinkOff + capT * cfg.numAttentionHeads, alignF32) : 0;
			const vDynOff = hasFusedDyn ? alignUp(kDynOff + capT * dynRows, alignF32) : 0;
			const qgrsBytes = (hasFusedDyn ? vDynOff + capT * dynRows : sinkOff + capT * cfg.numAttentionHeads) * 4;

			const m2Bound = Math.min(capT, REAL_PREFILL_TILE8_MIN_CHUNK - 1);
			const q25M2Bound = Math.min(capT, REAL_PREFILL_Q25_SEQH_M2_MAX_CHUNK - 1);
			const maxMoeTiles = Math.max(
				maxKStepTiles(capT, topK, E),
				maxQ25M2Tiles(q25M2Bound, topK, E),
				maxQ3M2Tiles(m2Bound, topK, E),
				this.cptcKStep || this.trellisKStep ? maxQ25M2Tiles(capT, topK, E) : 0,
			);
			const moeTileBytes = Math.max(
				maxMoeTiles * KSTEP_EXPERT_TILE_BYTES,
				this.q25PrefillF16?.gateUpM16 || this.cptcPrefillF16?.gateUpM16
					? maxQ25PrefillTilesM16(capT, topK, E) * Q25_PREFILL_M16_TILE_BYTES
					: 0,
				this.hasQ3 && E <= KSTEP_PLANNER_MAX_EXPERTS
					? maxQ3PrefillTilesM16(capT, topK, E) * Q3_PREFILL_M16_TILE_BYTES
					: 0,
			);
			const slideSlots = hasSliding ? alignUp(cfg.slidingWindowSize + capT, 8) : 0;

			// Phase-aliased scratch buffers (provably disjoint across AttnInput -> Attn -> MlpInput -> MoE -> PostSConv).
			// Keeps full published Inkling 2 Mini T=32 transient arena <= 23.4 MiB (under the 25 MiB target).
			const workPairHm = mkStorage(Math.max(numLoop > 0 ? 3 * capT * 2 * H * 4 : 0, capT * topK * H * 4));
			const workMidQgrsMixed = mkStorage(Math.max(3 * capT * H * 4, qgrsBytes, capT * topK * I * 4));
			const workPrepMsgMixed = mkStorage(Math.max(numLoop > 0 ? 3 * capT * H * 4 : 0, capT * (nQ + 2 * nKV + nR) * 4));
			const workQkvNormedQPrep = mkStorage(Math.max(3 * capT * H * 4, capT * nQ * 4));
			const workOProjMlpMixedMoeOut = mkStorage(capT * H * 4);
			const workKvStageMlpIn = mkStorage(Math.max(kvStageBytes, capT * H * 4));
			const workConvOutHKConv = mkStorage(Math.max(capT * H * 4, capT * nKV * 4));
			const workXTmpVConv = mkStorage(Math.max(capT * H * 4, capT * nKV * 4));

			const arena: TransientPrefillArena = {
				capT,
				buffers,
				ephemeralUniforms: [],
				uniforms: new Map(),
				bindGroups: new Map(),
				bindGroupHost: host,
				embedIds: host.embedWeight || host.q4Embed ? mkStorage(capT * 4) : null,
				xCur: mkStorage(capT * H * 4),
				xTmp: workXTmpVConv,
				preX: needsCrossPass ? mkStorage(capT * H * 4) : null,
				blocks: chunkBlocksBuf,
				prevPassBlocks: chunkPrevPassBlocks,
				prevPassFinalX: chunkPrevPassFinalX,
				layerMessages: layerMessagesBinding,
				superBatch,
				qkvMixed: workMidQgrsMixed,
				qkvNormed: workQkvNormedQPrep,
				msgHm: numLoop > 0 ? workPairHm : null,
				msgZ: numLoop > 0 ? mkStorage(3 * capT * R * 4) : null,
				msgMixed: numLoop > 0 ? workPrepMsgMixed : null,
				kvStage: workKvStageMlpIn,
				kStageOffF32,
				vStageOffF32,
				kStageSlice: { buffer: workKvStageMlpIn, offset: kStageOffF32 * 4, size: capT * nKV * 4 },
				vStageSlice: { buffer: workKvStageMlpIn, offset: vStageOffF32 * 4, size: capT * nKV * 4 },
				qgrs: workMidQgrsMixed,
				qgrsOffF32: [qOff, gateOff, rOff, sinkOff, kDynOff, vDynOff],
				qProjSlice: { buffer: workMidQgrsMixed, offset: qOff * 4, size: capT * nQ * 4 },
				gateProjSlice: { buffer: workMidQgrsMixed, offset: gateOff * 4, size: capT * nQ * 4 },
				rProjSlice: { buffer: workMidQgrsMixed, offset: rOff * 4, size: capT * nR * 4 },
				sinkProjSlice: { buffer: workMidQgrsMixed, offset: sinkOff * 4, size: capT * cfg.numAttentionHeads * 4 },
				kDynFusedSlice: hasFusedDyn ? { buffer: workMidQgrsMixed, offset: kDynOff * 4, size: capT * dynRows * 4 } : null,
				vDynFusedSlice: hasFusedDyn ? { buffer: workMidQgrsMixed, offset: vDynOff * 4, size: capT * dynRows * 4 } : null,
				kDynBuf: mkStorage(capT * dynRows * 4),
				vDynBuf: mkStorage(capT * dynRows * 4),
				kConvOut: workConvOutHKConv,
				vConvOut: workXTmpVConv,
				stateTmpKV: mkStorage(3 * nKV * 4),
				stateTmpH: mkStorage(3 * H * 4),
				prepIn: workPrepMsgMixed,
				qPrepped: workQkvNormedQPrep,
				rPrepped: mkStorage(capT * nR * 4),
				attnOut: mkStorage(capT * nQ * 4),
				oProj: workOProjMlpMixedMoeOut,
				convOutH: workConvOutHKConv,
				mlpMixed: workOProjMlpMixedMoeOut,
				mlpIn: workKvStageMlpIn,
				routerLogits: mkStorage(capT * E * 4),
				routerIds: mkStorage(capT * topK * 4),
				routerIdsRead:
					host.boundedExperts?.plan.isBounded || host.progressiveExperts?.hasColdExperts()
						? (() => {
								const b = this.device.createBuffer({
									size: Math.max(16, Math.ceil((capT * topK * 4) / 4) * 4),
									usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
								});
								buffers.push(b);
								return b;
							})()
						: null,
				routerWts: mkStorage(capT * topK * 4),
				moeMid: workMidQgrsMixed,
				moePair: workPairHm,
				moeOut: workOProjMlpMixedMoeOut,
				moeTiles: mkStorage(moeTileBytes),
				indGateUp: mkStorage(16, GPUBufferUsage.INDIRECT),
				indDown: mkStorage(16, GPUBufferUsage.INDIRECT),
				maxMoeTiles,
				slideKv35Data: hasSliding ? mkStorage(kvCombinedWordsKv35(slideSlots, cfg.numKeyValueHeads) * 4) : null,
				slideKv35Meta: hasSliding ? mkStorage(kvCombinedMetaWordsKv35(slideSlots, cfg.numKeyValueHeads) * 4) : null,
				dummyNormF32: mkStorage(H * 4),
				trellisXRotGu: this.trellisKStep ? mkStorage(2 * capT * topK * H * (this.trellisKStep.usesF16 ? 2 : 4)) : null,
				trellisZGu: this.trellisKStep ? mkStorage(2 * capT * topK * I * 4) : null,
				trellisXRotDn: this.trellisKStep ? mkStorage(capT * topK * I * (this.trellisKStep.usesF16 ? 2 : 4)) : null,
				trellisZDn: this.trellisKStep ? mkStorage(capT * topK * H * 4) : null,
			};
			return arena;
		} catch (error) {
			destroyBuffersSafely(buffers);
			throw error;
		}
	}

	destroyEphemeral(arena: TransientPrefillArena): void {
		destroyBuffersSafely(arena.ephemeralUniforms);
	}

	destroyArena(arena: TransientPrefillArena): void {
		this.destroyEphemeral(arena);
		destroyBuffersSafely(arena.buffers);
		arena.kv35MultiScratch = null;
		arena.earlyBounded = null;
		arena.uniforms.clear();
		arena.bindGroups.clear();
	}

	private getUniform(arena: TransientPrefillArena, key: string, make: () => ArrayBuffer): GPUBuffer {
		let b = arena.uniforms.get(key);
		if (!b) {
			const ab = make();
			b = this.device.createBuffer({
				size: Math.max(16, Math.ceil(ab.byteLength / 16) * 16),
				usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
			});
			arena.buffers.push(b);
			this.device.queue.writeBuffer(b, 0, ab);
			arena.uniforms.set(key, b);
		}
		return b;
	}

	private makeEphemeralUniform(arena: TransientPrefillArena, ab: ArrayBuffer): GPUBuffer {
		const b = this.device.createBuffer({
			size: Math.max(16, Math.ceil(ab.byteLength / 16) * 16),
			usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
		});
		arena.ephemeralUniforms.push(b);
		this.device.queue.writeBuffer(b, 0, ab);
		return b;
	}

	private bg(
		pipe: GPUComputePipeline,
		entries: readonly (readonly [number, GPUBuffer | PrefillSliceBinding])[],
	): GPUBindGroup {
		return this.device.createBindGroup({
			layout: pipe.getBindGroupLayout(0),
			entries: entries.map(([binding, resource]) => ({
				binding,
				resource:
					"buffer" in resource
						? { buffer: resource.buffer, offset: resource.offset, size: resource.size }
						: { buffer: resource },
			})),
		});
	}

	private bgCached(
		arena: TransientPrefillArena,
		host: InklingRealPrefillHost,
		key: string,
		pipe: GPUComputePipeline,
		entries: readonly (readonly [number, GPUBuffer | PrefillSliceBinding])[],
	): GPUBindGroup {
		if (arena.bindGroupHost !== host) {
			arena.bindGroups.clear();
			arena.bindGroupHost = host;
		}
		let g = arena.bindGroups.get(key);
		if (!g) {
			g = this.bg(pipe, entries);
			arena.bindGroups.set(key, g);
		}
		return g;
	}

	private gpuObjId(obj: object): number {
		let id = this.gpuObjIds.get(obj);
		if (id === undefined) {
			id = this.nextGpuObjId++;
			this.gpuObjIds.set(obj, id);
		}
		return id;
	}

	private treeCtxSig(host: InklingRealPrefillHost, ctx: PrefillTreeVerifyContext): string {
		return [
			this.gpuObjId(host),
			this.gpuObjId(ctx.kvStage),
			this.gpuObjId(ctx.attnStage),
			this.gpuObjId(ctx.mlpStage),
			this.gpuObjId(ctx.kv35StagedData),
			this.gpuObjId(ctx.kv35StagedMeta),
			this.gpuObjId(ctx.pm),
			this.gpuObjId(ctx.pl),
			this.gpuObjId(ctx.po),
			this.gpuObjId(ctx.prepSlideU),
			this.gpuObjId(ctx.prepGlobU),
			this.gpuObjId(ctx.attnSlideU),
			this.gpuObjId(ctx.attnGlobU),
			this.gpuObjId(ctx.kvCommitSlideU),
			this.gpuObjId(ctx.kvCommitGlobU),
		].join(":");
	}

	private getTreeBgMap(
		cache: WeakMap<TransientPrefillArena, WeakMap<GPUBuffer, { sig: string; map: Map<string, GPUBindGroup> }>>,
		arena: TransientPrefillArena,
		primaryBuf: GPUBuffer,
		sig: string,
	): Map<string, GPUBindGroup> {
		let byBuf = cache.get(arena);
		if (!byBuf) {
			byBuf = new WeakMap();
			cache.set(arena, byBuf);
		}
		let entry = byBuf.get(primaryBuf);
		if (!entry || entry.sig !== sig) {
			entry = { sig, map: new Map() };
			byBuf.set(primaryBuf, entry);
		}
		return entry.map;
	}

	private bgTreeCached(
		map: Map<string, GPUBindGroup>,
		key: string,
		pipe: GPUComputePipeline,
		entries: readonly (readonly [number, GPUBuffer | PrefillSliceBinding])[],
	): GPUBindGroup {
		let g = map.get(key);
		if (!g) {
			g = this.bg(pipe, entries);
			map.set(key, g);
		}
		return g;
	}

	/** Lazily compile and cache DFlash tree & KV35 tree-attention pipelines (0 compile cost on non-tree callers). */
	ensureTreePipelines(host: InklingRealPrefillHost): {
		treePipes: DFlashTreePipelines;
		kv35TreePipes: InklingKv35TreePipelines;
	} {
		const group = host.config.numAttentionHeads / host.config.numKeyValueHeads;
		if (!Number.isInteger(group) || group < 1 || group > 8) {
			throw new RangeError(
				`KV35 tree attention requires integer head group in [1, 8], got ${host.config.numAttentionHeads}/${host.config.numKeyValueHeads}`,
			);
		}
		if (!this.treePipes) {
			this.treePipes = createDFlashTreePipelines(this.device);
		}
		let kv35TreePipes = this.kv35TreePipesByGroup.get(group);
		if (!kv35TreePipes) {
			kv35TreePipes = createInklingKv35TreePipelines(this.device, group, {
				shared: true,
				useSubgroups: this.kv35UseSubgroups,
			});
			this.kv35TreePipesByGroup.set(group, kv35TreePipes);
		}
		return { treePipes: this.treePipes, kv35TreePipes };
	}

	/**
	 * Encode GPU-only winning-branch commit of all 4 short-conv states (K/V/Attn/MLP) and
	 * KV35 PosBlock8 cache slots across `host.schedule` from `treeCtx` using `acceptStateBuf`.
	 * Updates `treeCtx.kvCommitSlideU` / `kvCommitGlobU` via `queue.writeBuffer` before encoding.
	 */
	encodeTreeCommit(
		pass: GPUComputePassEncoder,
		host: InklingRealPrefillHost,
		arena: TransientPrefillArena,
		treeCtx: PrefillTreeVerifyContext,
		acceptStateBuf: GPUBuffer,
		width: number,
		basePos: number,
		globalVisitSlots: number,
	): void {
		const ctx = snapshotTreeVerifyContext(treeCtx)!;
		if (host.schedule.length === 0) {
			throw new RangeError("encodeTreeCommit requires at least one schedule visit");
		}
		if (!Number.isInteger(width) || width < 1 || width > DFLASH_TREE_MAX_WIDTH) {
			throw new RangeError(`width (${width}) must be an integer in [1, ${DFLASH_TREE_MAX_WIDTH}]`);
		}
		if (!Number.isSafeInteger(basePos) || basePos < 0 || basePos > 0xffffffff - DFLASH_TREE_MAX_WIDTH) {
			throw new RangeError(`basePos (${basePos}) out of valid range`);
		}
		const alignBytes = this.device.limits.minStorageBufferOffsetAlignment ?? 256;
		const layout = prefillTreeStageLayout(host.config, host.schedule.length, ctx.maxChunks, alignBytes);
		validateTreeVerifyBuffers(ctx, layout, host, arena);
		const S = typeof GPUBufferUsage !== "undefined" ? GPUBufferUsage.STORAGE : 0;
		assertTreeBuf("acceptStateBuf", acceptStateBuf, DFLASH_TREE_ACCEPT_STATE_U32S * 4, S);
		if (
			acceptStateBuf === ctx.metaBuf ||
			acceptStateBuf === ctx.kvStage ||
			acceptStateBuf === ctx.attnStage ||
			acceptStateBuf === ctx.mlpStage ||
			acceptStateBuf === ctx.kv35StagedData ||
			acceptStateBuf === ctx.kv35StagedMeta ||
			acceptStateBuf === ctx.pm ||
			acceptStateBuf === ctx.pl ||
			acceptStateBuf === ctx.po ||
			acceptStateBuf === ctx.prepSlideU ||
			acceptStateBuf === ctx.prepGlobU ||
			acceptStateBuf === ctx.attnSlideU ||
			acceptStateBuf === ctx.attnGlobU ||
			acceptStateBuf === ctx.kvCommitSlideU ||
			acceptStateBuf === ctx.kvCommitGlobU
		) {
			throw new RangeError("acceptStateBuf must not alias treeCtx buffers");
		}
		if (arena?.buffers) {
			for (const ab of arena.buffers) {
				if (acceptStateBuf === ab) {
					throw new RangeError("acceptStateBuf must not alias TransientPrefillArena buffers");
				}
			}
		}
		if (arena?.uniforms) {
			for (const ub of arena.uniforms.values()) {
				if (acceptStateBuf === ub) {
					throw new RangeError("acceptStateBuf must not alias TransientPrefillArena uniform buffers");
				}
			}
		}

		const cfg = host.config;
		const H = cfg.hiddenSize;
		const kvHeads = cfg.numKeyValueHeads;
		const nKV = kvHeads * cfg.headDim;
		const W = cfg.slidingWindowSize;
		let hasSliding = false;
		let hasGlobal = false;
		const seenConvStates = new Set<GPUBuffer>();
		let allConvStatesDistinct = true;
		for (let v = 0; v < host.schedule.length; v++) {
			const step = host.schedule[v]!;
			const lw = host.layers[step.layerIdx]!;
			const vc = host.visitCaches[step.cacheIdx]!;
			if (lw.isSliding) hasSliding = true;
			else hasGlobal = true;
			if (
				acceptStateBuf === vc.kConvState ||
				acceptStateBuf === vc.vConvState ||
				acceptStateBuf === vc.attnConvState ||
				acceptStateBuf === vc.mlpConvState ||
				acceptStateBuf === vc.slotA ||
				acceptStateBuf === vc.slotB
			) {
				throw new RangeError("acceptStateBuf must not alias visit cache buffers");
			}
			if (allConvStatesDistinct) {
				const prev = seenConvStates.size;
				seenConvStates.add(vc.kConvState);
				seenConvStates.add(vc.vConvState);
				seenConvStates.add(vc.attnConvState);
				seenConvStates.add(vc.mlpConvState);
				if (seenConvStates.size !== prev + 4) allConvStatesDistinct = false;
			}
		}

		const scKv = dflashTreeSconvCommitParams(width, nKV, 1, DFLASH_TREE_MAX_WIDTH);
		const scH = dflashTreeSconvCommitParams(width, H, 1, DFLASH_TREE_MAX_WIDTH);
		const kvSlide = hasSliding
			? dflashTreeKv35CommitParams(width, kvHeads, basePos, W, 1, W, DFLASH_TREE_MAX_WIDTH)
			: null;
		const kvGlob = hasGlobal
			? dflashTreeKv35CommitParams(width, kvHeads, basePos, 0, 1, globalVisitSlots, DFLASH_TREE_MAX_WIDTH)
			: null;
		if (!hasGlobal && (!Number.isSafeInteger(globalVisitSlots) || globalVisitSlots < 0)) {
			throw new RangeError(`globalVisitSlots (${globalVisitSlots}) must be a non-negative safe integer`);
		}

		const { treePipes } = this.ensureTreePipelines(host);
		let scKvU: GPUBuffer | null = null;
		let scHU: GPUBuffer | null = null;
		const getScKvU = () => (scKvU ??= this.getUniform(arena, `tcmScKv:${width}`, () => scKv.uniform));
		const getScHU = () => (scHU ??= this.getUniform(arena, `tcmScH:${width}`, () => scH.uniform));
		if (kvSlide) this.device.queue.writeBuffer(ctx.kvCommitSlideU, 0, kvSlide.uniform);
		if (kvGlob) this.device.queue.writeBuffer(ctx.kvCommitGlobU, 0, kvGlob.uniform);

		const commitSig = `${this.gpuObjId(ctx.metaBuf)}:${this.treeCtxSig(host, ctx)}`;
		const bgMap = this.getTreeBgMap(this.treeCommitBgCache, arena, acceptStateBuf, commitSig);

		const numVisits = host.schedule.length;
		const maxBind = this.device.limits.maxStorageBufferBindingSize ?? 128 * 1024 * 1024;
		const kvPairF32 = layout.kvPairStrideBytes / 4;
		const kvVF32 = layout.kvVOffBytes / 4;
		const hStrideF32 = layout.hStageStrideBytes / 4;
		const canQuadKv =
			allConvStatesDistinct &&
			numVisits >= 2 &&
			layout.kvStageBytes <= maxBind &&
			(layout.kvPairStrideBytes & 3) === 0 &&
			(layout.kvVOffBytes & 3) === 0 &&
			(numVisits - 1) * kvPairF32 + kvVF32 + DFLASH_TREE_MAX_WIDTH * nKV <= 0xffffffff;
		const canQuadAttn =
			allConvStatesDistinct &&
			numVisits >= 4 &&
			layout.attnStageBytes <= maxBind &&
			(layout.hStageStrideBytes & 3) === 0 &&
			(numVisits - 1) * hStrideF32 + DFLASH_TREE_MAX_WIDTH * H <= 0xffffffff;
		const canQuadMlp =
			allConvStatesDistinct &&
			numVisits >= 4 &&
			layout.mlpStageBytes <= maxBind &&
			(layout.hStageStrideBytes & 3) === 0 &&
			(numVisits - 1) * hStrideF32 + DFLASH_TREE_MAX_WIDTH * H <= 0xffffffff;

		const encodeSingleKv = (v: number) => {
			const vc = host.visitCaches[host.schedule[v]!.cacheIdx]!;
			const kvBase = v * layout.kvPairStrideBytes;
			pass.setBindGroup(
				0,
				this.bgTreeCached(bgMap, `tcmK:${v}:${width}`, treePipes.sconvCommit, [
					[0, getScKvU()],
					[1, acceptStateBuf],
					[2, ctx.metaBuf],
					[3, { buffer: ctx.kvStage, offset: kvBase, size: layout.kvStageSliceBytes }],
					[4, vc.kConvState],
				]),
			);
			pass.dispatchWorkgroups(scKv.wgX, 1);
			pass.setBindGroup(
				0,
				this.bgTreeCached(bgMap, `tcmV:${v}:${width}`, treePipes.sconvCommit, [
					[0, getScKvU()],
					[1, acceptStateBuf],
					[2, ctx.metaBuf],
					[3, { buffer: ctx.kvStage, offset: kvBase + layout.kvVOffBytes, size: layout.kvStageSliceBytes }],
					[4, vc.vConvState],
				]),
			);
			pass.dispatchWorkgroups(scKv.wgX, 1);
		};
		const encodeSingleH = (v: number, isMlp: boolean) => {
			const vc = host.visitCaches[host.schedule[v]!.cacheIdx]!;
			const hBase = v * layout.hStageStrideBytes;
			pass.setBindGroup(
				0,
				this.bgTreeCached(bgMap, `${isMlp ? "tcmM" : "tcmA"}:${v}:${width}`, treePipes.sconvCommit, [
					[0, getScHU()],
					[1, acceptStateBuf],
					[2, ctx.metaBuf],
					[3, { buffer: isMlp ? ctx.mlpStage : ctx.attnStage, offset: hBase, size: layout.hStageSliceBytes }],
					[4, isMlp ? vc.mlpConvState : vc.attnConvState],
				]),
			);
			pass.dispatchWorkgroups(scH.wgX, 1);
		};

		if (canQuadKv || canQuadAttn || canQuadMlp) {
			let activePipe: GPUComputePipeline | null = null;
			const usePipe = (pipe: GPUComputePipeline) => {
				if (activePipe !== pipe) {
					pass.setPipeline(pipe);
					activePipe = pipe;
				}
			};
			const kvFullSlice: PrefillSliceBinding = { buffer: ctx.kvStage, offset: 0, size: layout.kvStageBytes };
			const attnFullSlice: PrefillSliceBinding = { buffer: ctx.attnStage, offset: 0, size: layout.attnStageBytes };
			const mlpFullSlice: PrefillSliceBinding = { buffer: ctx.mlpStage, offset: 0, size: layout.mlpStageBytes };
			const encodeQuadH = (isMlp: boolean): number => {
				const stageSlice = isMlp ? mlpFullSlice : attnFullSlice;
				const tag = isMlp ? "tcmQM" : "tcmQA";
				usePipe(treePipes.sconvCommitQuad);
				let v = 0;
				for (; v + 3 < numVisits; v += 4) {
					const vc0 = host.visitCaches[host.schedule[v]!.cacheIdx]!;
					const vc1 = host.visitCaches[host.schedule[v + 1]!.cacheIdx]!;
					const vc2 = host.visitCaches[host.schedule[v + 2]!.cacheIdx]!;
					const vc3 = host.visitCaches[host.schedule[v + 3]!.cacheIdx]!;
					const qHU = this.getUniform(
						arena,
						`tcmQH:${v}:${width}:${hStrideF32}`,
						() =>
							dflashTreeSconvCommitQuadParams(
								width,
								H,
								[v * hStrideF32, (v + 1) * hStrideF32, (v + 2) * hStrideF32, (v + 3) * hStrideF32],
								4,
								DFLASH_TREE_MAX_WIDTH,
							).uniform,
					);
					pass.setBindGroup(
						0,
						this.bgTreeCached(bgMap, `${tag}:${v}:${width}`, treePipes.sconvCommitQuad, [
							[0, qHU],
							[1, acceptStateBuf],
							[2, ctx.metaBuf],
							[3, stageSlice],
							[4, isMlp ? vc0.mlpConvState : vc0.attnConvState],
							[5, isMlp ? vc1.mlpConvState : vc1.attnConvState],
							[6, isMlp ? vc2.mlpConvState : vc2.attnConvState],
							[7, isMlp ? vc3.mlpConvState : vc3.attnConvState],
						]),
					);
					pass.dispatchWorkgroups(scH.wgX, 4);
				}
				return v;
			};

			let vKv = 0;
			if (canQuadKv) {
				usePipe(treePipes.sconvCommitQuad);
				for (; vKv + 1 < numVisits; vKv += 2) {
					const vc0 = host.visitCaches[host.schedule[vKv]!.cacheIdx]!;
					const vc1 = host.visitCaches[host.schedule[vKv + 1]!.cacheIdx]!;
					const b0 = vKv * kvPairF32;
					const b2 = (vKv + 1) * kvPairF32;
					const qKvU = this.getUniform(
						arena,
						`tcmQKv:${vKv}:${width}:${kvPairF32}:${kvVF32}`,
						() =>
							dflashTreeSconvCommitQuadParams(width, nKV, [b0, b0 + kvVF32, b2, b2 + kvVF32], 4, DFLASH_TREE_MAX_WIDTH)
								.uniform,
					);
					pass.setBindGroup(
						0,
						this.bgTreeCached(bgMap, `tcmQK:${vKv}:${width}`, treePipes.sconvCommitQuad, [
							[0, qKvU],
							[1, acceptStateBuf],
							[2, ctx.metaBuf],
							[3, kvFullSlice],
							[4, vc0.kConvState],
							[5, vc0.vConvState],
							[6, vc1.kConvState],
							[7, vc1.vConvState],
						]),
					);
					pass.dispatchWorkgroups(scKv.wgX, 4);
				}
			}

			const vAttn = canQuadAttn ? encodeQuadH(false) : 0;
			const vMlp = canQuadMlp ? encodeQuadH(true) : 0;

			if (vKv < numVisits || vAttn < numVisits || vMlp < numVisits) {
				usePipe(treePipes.sconvCommit);
				for (let v = vKv; v < numVisits; v++) encodeSingleKv(v);
				for (let v = vAttn; v < numVisits; v++) encodeSingleH(v, false);
				for (let v = vMlp; v < numVisits; v++) encodeSingleH(v, true);
			}
		} else {
			pass.setPipeline(treePipes.sconvCommit);
			for (let v = 0; v < numVisits; v++) {
				encodeSingleKv(v);
				encodeSingleH(v, false);
				encodeSingleH(v, true);
			}
		}

		pass.setPipeline(treePipes.kv35Commit);
		for (let v = 0; v < host.schedule.length; v++) {
			const step = host.schedule[v]!;
			const lw = host.layers[step.layerIdx]!;
			const vc = host.visitCaches[step.cacheIdx]!;
			const u = lw.isSliding ? ctx.kvCommitSlideU : ctx.kvCommitGlobU;
			const spec = lw.isSliding ? kvSlide! : kvGlob!;
			pass.setBindGroup(
				0,
				this.bgTreeCached(bgMap, `tcmKv:${v}:${lw.isSliding ? 1 : 0}`, treePipes.kv35Commit, [
					[0, u],
					[1, acceptStateBuf],
					[2, ctx.metaBuf],
					[3, { buffer: ctx.kv35StagedData, offset: v * layout.kv35DataStrideBytes, size: layout.kv35DataSliceBytes }],
					[4, { buffer: ctx.kv35StagedMeta, offset: v * layout.kv35MetaStrideBytes, size: layout.kv35MetaSliceBytes }],
					[5, vc.slotA],
					[6, vc.slotB],
				]),
			);
			pass.dispatchWorkgroups(spec.wgX, spec.wgY, 1);
		}
	}

	private resolveSubmitSplit(scheduleLen: number): {
		submitChunks: number;
		visitsPerSubmit: number;
		layerSubmitTokens: number;
	} {
		const submitChunks = this.prefillSubmitChunks;
		if (!Number.isInteger(submitChunks) || submitChunks < 1 || submitChunks > 16) {
			throw new RangeError(`prefillSubmitChunks (${submitChunks}) must be an integer in [1, 16]`);
		}
		const layerSubmitTokens = this.superBatchSubmitTokens;
		if (!Number.isInteger(layerSubmitTokens) || layerSubmitTokens < 1) {
			throw new RangeError(`superBatchSubmitTokens (${layerSubmitTokens}) must be a positive integer`);
		}
		const visitsPerSubmit =
			submitChunks <= 1 || scheduleLen <= 0 ? Math.max(1, scheduleLen) : Math.ceil(scheduleLen / submitChunks);
		return { submitChunks, visitsPerSubmit, layerSubmitTokens };
	}

	private encodeResidentSchedule(
		host: InklingRealPrefillHost,
		cx: ReturnType<InklingRealBatchedPrefill["createChunkEncoder"]>,
		visitsPerSubmit: number,
		finalHidden?: PrefillFinalHidden,
	): void {
		const totalVisits = host.schedule.length;
		let enc = this.device.createCommandEncoder({ label: "real_prefill" });
		let pass: GPUComputePassEncoder | null = enc.beginComputePass();
		try {
			cx.encodeEmbed(pass);
			if (totalVisits === 0) {
				if (finalHidden) throw new Error("finalHidden needs at least one layer visit");
				pass.end();
				pass = null;
				this.device.queue.submit([enc.finish()]);
				return;
			}
			let visitsInEnc = 0;
			for (let v = 0; v < totalVisits; v++) {
				const layerIdx = host.schedule[v]!.layerIdx;
				cx.encodeVisitPreMoe(pass, v);
				cx.encodeVisitMoe(pass, layerIdx, host.layers[layerIdx]!, true, undefined, 0, v);
				cx.encodeVisitPostMoe(pass, v);
				visitsInEnc++;
				if (visitsInEnc >= visitsPerSubmit && v + 1 < totalVisits) {
					pass.end();
					pass = null;
					this.device.queue.submit([enc.finish()]);
					enc = this.device.createCommandEncoder({ label: "real_prefill" });
					pass = enc.beginComputePass();
					visitsInEnc = 0;
				}
			}
			if (finalHidden) cx.encodeFinalHidden(pass, finalHidden);
			pass.end();
			pass = null;
			this.device.queue.submit([enc.finish()]);
		} catch (err) {
			if (pass) {
				try {
					pass.end();
				} catch {
					// Ignore encoder close errors during unwind.
				}
			}
			throw err;
		}
	}

	/**
	 * Encode and submit one batched prompt chunk `[basePos .. basePos + T - 1]` (1 <= T <= capT),
	 * updating all 48 visit KV35 caches and 192 short-conv states across `prefillSubmitChunks` FIFO submissions.
	 * Synchronous hot path for full-resident engines; bounded or cold progressive engines must call `encodeAndSubmitChunkDemand`.
	 */
	encodeAndSubmitChunk(
		host: InklingRealPrefillHost,
		arena: TransientPrefillArena,
		chunkTokens: readonly number[],
		basePos: number,
		finalHidden?: PrefillFinalHidden,
		convHistory?: GPUBuffer,
		tapOutputs?: ReadonlyMap<number, GPUBuffer>,
		treeCtx?: PrefillTreeVerifyContext,
	): void {
		const { visitsPerSubmit } = this.resolveSubmitSplit(host.schedule.length);
		if (host.boundedExperts?.plan.isBounded) {
			throw new Error("Bounded expert cache requires encodeAndSubmitChunkDemand()");
		}
		if (host.progressiveExperts?.hasColdExperts()) {
			throw new Error("Cold progressive experts require encodeAndSubmitChunkDemand()");
		}
		const fhSnap = snapshotFinalHidden(finalHidden);
		const treeSnap = snapshotTreeVerifyContext(treeCtx);
		if (tapOutputs?.has(host.schedule.length) && !fhSnap) {
			throw new RangeError(`tapOutputs[${host.schedule.length}] requires finalHidden`);
		}
		const cx = this.createChunkEncoder(host, arena, chunkTokens, basePos, convHistory, tapOutputs, fhSnap, treeSnap);
		cx.prepareEmbed();
		this.encodeResidentSchedule(host, cx, visitsPerSubmit, fhSnap);
	}

	/**
	 * Async demand-capable variant of `encodeAndSubmitChunk` supporting both:
	 *  - Track 6a bounded GPU expert caches (multi-wave slot loading with skip sentinel `255` + single `reduceTokens`), and
	 *  - Mission 2c.6 progressive boot (single-wave identity-slot on-demand cold expert loading via `ensureExperts`).
	 * Fully resident layers stay inside the open compute pass with zero readbacks for bit-exact parity,
	 * flushing between layer visits every `ceil(schedule.length / prefillSubmitChunks)` visits to stay below macOS GPU timeouts.
	 */
	async encodeAndSubmitChunkDemand(
		host: InklingRealPrefillHost,
		arena: TransientPrefillArena,
		chunkTokens: readonly number[] | Float32Array<ArrayBuffer>,
		basePos: number,
		opts: {
			signal?: AbortSignal;
			finalHidden?: PrefillFinalHidden;
			convHistory?: GPUBuffer;
			tapOutputs?: ReadonlyMap<number, GPUBuffer>;
			treeCtx?: PrefillTreeVerifyContext;
			shortSpeechSuffix?: boolean;
			/** Override host.earlyBoundedPrefill for this chunk (0-ULP GPU-overlapped resident MoE on T <= 16 bounded layers). */
			earlyBoundedPrefill?: boolean;
			/** Override prefillSubmitChunks for this call (integer in [1, 16]). */
			submitChunksOverride?: number;
		} = {},
	): Promise<void> {
		opts.signal?.throwIfAborted();
		if (opts.earlyBoundedPrefill !== undefined && typeof opts.earlyBoundedPrefill !== "boolean") {
			throw new RangeError(`Invalid earlyBoundedPrefill option: ${String(opts.earlyBoundedPrefill)} (expected boolean)`);
		}
		if (host.earlyBoundedPrefill !== undefined && typeof host.earlyBoundedPrefill !== "boolean") {
			throw new RangeError(`Invalid host.earlyBoundedPrefill option: ${String(host.earlyBoundedPrefill)} (expected boolean)`);
		}
		if (
			opts.submitChunksOverride !== undefined &&
			(!Number.isInteger(opts.submitChunksOverride) || opts.submitChunksOverride < 1 || opts.submitChunksOverride > 16)
		) {
			throw new RangeError(`submitChunksOverride (${opts.submitChunksOverride}) must be an integer in [1, 16]`);
		}
		const finalHidden = snapshotFinalHidden(opts.finalHidden);
		const convHistory = opts.convHistory;
		const tapOutputs = opts.tapOutputs;
		const treeSnap = snapshotTreeVerifyContext(opts.treeCtx);
		if (tapOutputs?.has(host.schedule.length) && !finalHidden) {
			throw new RangeError(`tapOutputs[${host.schedule.length}] requires finalHidden`);
		}
		const baseSplit = this.resolveSubmitSplit(host.schedule.length);
		const speech = chunkTokens instanceof Float32Array;
		const T = speech ? chunkTokens.length / host.config.hiddenSize : chunkTokens.length;
		const submitChunks =
			opts.submitChunksOverride !== undefined
				? opts.submitChunksOverride
				: !this._prefillSubmitChunksCustomized && T >= 1 && T <= REAL_PREFILL_EARLY_BOUNDED_MAX_T && host.schedule.length >= 16
					? Math.max(baseSplit.submitChunks, 16)
					: baseSplit.submitChunks;
		const visitsPerSubmit =
			submitChunks <= 1 || host.schedule.length <= 0
				? Math.max(1, host.schedule.length)
				: Math.ceil(host.schedule.length / submitChunks);
		const bounded = host.boundedExperts;
		const progressive = host.progressiveExperts;
		const hasBounded = bounded?.plan.isBounded ?? false;
		const hasColdProgressive = !hasBounded && (progressive?.hasColdExperts() ?? false);
		if (speech) {
			const cfg = host.config;
			const short = T < 8 && opts.shortSpeechSuffix === true && !!opts.finalHidden;
			const codecs = host.cptcCodecs;
			const paired = codecs
				? short && this.cptcKStep && host.cptcLut4096Buf && cptcCodecsShareTable(codecs.w13, codecs.w2) &&
					cptcCodecSupportsLut4096(codecs.w13) && cptcCodecSupportsLut4096(codecs.w2) &&
					host.layers.every(lw => lw.cptcW13 && lw.cptcW2 && !lw.q25W13 && !lw.q25W2)
				: host.layers.every(lw => lw.q25W13 && lw.q25W2);
			if (
				!Number.isInteger(T) || T < (short ? 4 : 8) || T > 16 || treeSnap || tapOutputs || convHistory || !hasBounded ||
				!this.useSg32Aux || !this.hasF16 || !host.bf16RoundMsgGate || host.denseFormat !== "q3a" ||
				this.q25Compact19 || this.q25Compact20 || !this.q25KStep || !paired ||
				cfg.hiddenSize !== 2304 || cfg.gateRank !== 64 || cfg.intermediateSize !== 1152 ||
				cfg.numExpertsPerTok !== 8 || cfg.nRoutedExperts !== 128 || cfg.numAttentionHeads !== 24 ||
				cfg.numKeyValueHeads !== 8 || cfg.headDim !== 128 || cfg.dRel !== 16 || host.maxBlocks > 15
			) {
				throw new RangeError("Speech batches require 8–16 bounded Q25 rows or an opt-in 4–7 row Q25 or shared-table CPTC suffix, Q3A, BF16 gates and 32-lane subgroups");
			}
		}
		if (!speech && !hasBounded && !hasColdProgressive) {
			const paged = host.pagedCpuEmbed;
			if (!paged || paged.hasAllRows(chunkTokens)) {
				if (submitChunks === baseSplit.submitChunks) {
					this.encodeAndSubmitChunk(host, arena, chunkTokens, basePos, finalHidden, convHistory, tapOutputs, treeSnap);
					return;
				}
				const cx = this.createChunkEncoder(host, arena, chunkTokens, basePos, convHistory, tapOutputs, finalHidden, treeSnap);
				cx.prepareEmbed();
				this.encodeResidentSchedule(host, cx, visitsPerSubmit, finalHidden);
				return;
			}
			const cx = this.createChunkEncoder(host, arena, chunkTokens, basePos, convHistory, tapOutputs, finalHidden, treeSnap);
			await cx.prepareEmbedAsync(opts.signal);
			opts.signal?.throwIfAborted();
			this.encodeResidentSchedule(host, cx, visitsPerSubmit, finalHidden);
			return;
		}
		if (!arena.routerIdsRead) {
			throw new Error("TransientPrefillArena missing routerIdsRead buffer for demand prefill");
		}
		const topK = host.config.numExpertsPerTok;
		const E = host.config.nRoutedExperts;
		const earlyBoundedEnabled =
			!speech &&
			(opts.earlyBoundedPrefill ?? host.earlyBoundedPrefill ?? true) &&
			T >= 1 &&
			T <= REAL_PREFILL_EARLY_BOUNDED_MAX_T &&
			E < BOUNDED_PREFILL_SKIP_SENTINEL &&
			bounded != null &&
			typeof bounded.layerTableVersion === "function" &&
			typeof bounded.copyLayerSlotTable === "function" &&
			bounded.expertsPerLayer === E;
		const routeBytes = T * topK * 4;
		const cx = this.createChunkEncoder(host, arena, chunkTokens, basePos, convHistory, tapOutputs, finalHidden, treeSnap);
		await cx.prepareEmbedAsync(opts.signal);
		opts.signal?.throwIfAborted();

		let enc: GPUCommandEncoder | null = null;
		let pass: GPUComputePassEncoder | null = null;
		let submitted = false;
		let visitsInEnc = 0;
		const ensureOpen = (): GPUComputePassEncoder => {
			if (!enc) enc = this.device.createCommandEncoder({ label: "real_prefill_demand" });
			if (!pass) pass = enc.beginComputePass();
			return pass;
		};
		const endPass = () => {
			if (pass) {
				pass.end();
				pass = null;
			}
		};
		const flushEnc = () => {
			endPass();
			if (enc) {
				this.device.queue.submit([enc.finish()]);
				submitted = true;
				enc = null;
				visitsInEnc = 0;
			}
		};

		try {
			cx.encodeEmbed(ensureOpen());
			for (let v = 0; v < host.schedule.length; v++) {
				opts.signal?.throwIfAborted();
				const step = host.schedule[v]!;
				const lw = host.layers[step.layerIdx]!;
				cx.encodeVisitPreMoe(ensureOpen(), v);

				// Raw rows need the compact (route, slot) list even for a fully resident layer.
				const useBounded = speech || (bounded?.needsResolution(step.layerIdx) ?? false);
				const useProgressive = !hasBounded && !useBounded && (progressive?.hasColdExperts(step.layerIdx) ?? false);
				const early =
					useBounded &&
					earlyBoundedEnabled &&
					step.layerIdx < bounded!.numLayers &&
					((lw.q25W13 && lw.q25W2 && this.q25KStep) ||
						(lw.q3W13 && lw.q3W2 && this.q3KStep) ||
						(lw.cptcW13 && lw.cptcW2 && this.cptcKStep) ||
						(lw.trellis && this.trellisKStep && this.q25KStep))
						? this.ensureEarlyBoundedState(arena, bounded!, E)
						: null;
				if (!useBounded && !useProgressive) {
					cx.encodeVisitMoe(ensureOpen(), step.layerIdx, lw, true, undefined, 0, v);
				} else if (early) {
					const totalPicks = T * topK;
					const ver = bounded!.layerTableVersion(step.layerIdx);
					if (early.sentVersion[step.layerIdx] !== ver) {
						bounded!.copyLayerSlotTable(step.layerIdx, early.sent[step.layerIdx]!, BOUNDED_PREFILL_SKIP_SENTINEL);
						this.device.queue.writeBuffer(early.tableBuf, step.layerIdx * early.rowBytes, early.sent[step.layerIdx]!);
						early.sentVersion[step.layerIdx] = ver;
					}
					const gpuRow = early.sent[step.layerIdx]!.slice();
					endPass();
					const activeEnc = enc!;
					activeEnc.copyBufferToBuffer(arena.routerIds, 0, arena.routerIdsRead, 0, routeBytes);

					// Pre-encode Submit 2 (GPU slot map + resident-only MoE) before Submit 1 so encoding errors
					// never leave a dangling routerIdsRead mapAsync and Submit 2 queues with zero CPU gap.
					let earlyPass: GPUComputePassEncoder | null = null;
					let earlyCmd: GPUCommandBuffer;
					try {
						const earlyEnc = this.device.createCommandEncoder({ label: "real_prefill_early_moe" });
						earlyPass = earlyEnc.beginComputePass();
						const mapPipe = this.ensureEarlyBoundedMapPipe();
						const mapU = this.getUniform(arena, `earlyMap:${totalPicks}:${E}`, () =>
							u32Ab([totalPicks, E, BOUNDED_PREFILL_SKIP_SENTINEL, 0]),
						);
						const mapBg = this.bgCached(arena, host, `earlyMapBg:${step.layerIdx}:${totalPicks}:${E}`, mapPipe, [
							[0, mapU],
							[1, { buffer: early.tableBuf, offset: step.layerIdx * early.rowBytes, size: E * 4 }],
							[2, arena.routerIds],
						]);
						earlyPass.setPipeline(mapPipe);
						earlyPass.setBindGroup(0, mapBg);
						earlyPass.dispatchWorkgroups(Math.ceil(totalPicks / 64));
						cx.encodeVisitMoe(earlyPass, step.layerIdx, lw, false, undefined, 0, v);
						earlyPass.end();
						earlyPass = null;
						earlyCmd = earlyEnc.finish();
					} catch (err) {
						endPassSafely(earlyPass);
						throw err;
					}

					const rbStart = performance.now();
					const activeCmd = activeEnc.finish();
					this.device.queue.submit([activeCmd]);
					submitted = true;
					enc = null;
					visitsInEnc = 0;

					const readP = readMappedRouterIds(arena.routerIdsRead, totalPicks, opts.signal);
					try {
						this.device.queue.submit([earlyCmd]);
					} catch (err) {
						await readP.catch(() => {});
						throw err;
					}

					const rawIds = await readP;
					bounded!.recordReadback(performance.now() - rbStart, "prefill");
					const tableStable = bounded!.layerTableVersion(step.layerIdx) === ver;
					let coldCount = 0;
					for (let i = 0; i < totalPicks; i++) {
						const e = rawIds[i]!;
						if (e >= E || gpuRow[e] === BOUNDED_PREFILL_SKIP_SENTINEL) coldCount++;
					}
					const waves = bounded!.planPrefillWaves(step.layerIdx, rawIds);
					if (tableStable && coldCount === 0 && waves.length === 1) {
						opts.signal?.throwIfAborted();
						await awaitWithAbort(
							bounded!.ensureWaveAndMap(step.layerIdx, waves[0]!, rawIds, { signal: opts.signal }),
							opts.signal,
						);
						opts.signal?.throwIfAborted();
						cx.encodeVisitReduce(ensureOpen(), lw, false, v);
					} else if (waves.length === 0) {
						cx.encodeVisitReduce(ensureOpen(), lw, false, v);
					} else {
						const prefetcher = createBoundedWavePrefetcher(bounded!, step.layerIdx, waves, opts.signal);
						try {
							for (let w = 0; w < waves.length; w++) {
								opts.signal?.throwIfAborted();
								const prefetched = await prefetcher.take();
								let mappedIds: Uint32Array;
								try {
									opts.signal?.throwIfAborted();
									mappedIds = await awaitWithAbort(
										bounded!.ensureWaveAndMap(step.layerIdx, waves[w]!, rawIds, {
											signal: opts.signal,
											...(prefetched ? { prefetched } : {}),
										}),
										opts.signal,
									);
									opts.signal?.throwIfAborted();
								} catch (err) {
									releasePrefetchSafely(prefetched);
									throw err;
								}
								const redoIds = new Uint32Array(totalPicks);
								let redoActive = 0;
								for (let i = 0; i < totalPicks; i++) {
									const e = rawIds[i]!;
									if (tableStable && e < E && gpuRow[e] !== BOUNDED_PREFILL_SKIP_SENTINEL) {
										redoIds[i] = BOUNDED_PREFILL_SKIP_SENTINEL;
									} else {
										const slot = mappedIds[i]!;
										redoIds[i] = slot;
										if (slot !== BOUNDED_PREFILL_SKIP_SENTINEL) redoActive++;
									}
								}
								const isLast = w === waves.length - 1;
								if (redoActive > 0) {
									this.device.queue.writeBuffer(arena.routerIds, 0, redoIds);
									cx.encodeVisitMoe(ensureOpen(), step.layerIdx, lw, isLast, redoIds, 0, v);
								} else if (isLast) {
									cx.encodeVisitReduce(ensureOpen(), lw, false, v);
								}
								if (!isLast) {
									flushEnc();
									prefetcher.start(w + 1);
									await waitQueueWorkDone(this.device, opts.signal);
								}
							}
						} finally {
							await prefetcher.cancel();
						}
					}
				} else {
					endPass();
					const activeEnc = enc!;
					const rbStart = useBounded ? performance.now() : 0;
					activeEnc.copyBufferToBuffer(arena.routerIds, 0, arena.routerIdsRead, 0, routeBytes);
					this.device.queue.submit([activeEnc.finish()]);
					submitted = true;
					enc = null;
					visitsInEnc = 0;

					const rawIds = await readMappedRouterIds(arena.routerIdsRead, T * topK, opts.signal);

					if (useBounded) {
						bounded!.recordReadback(performance.now() - rbStart, "prefill");
						const waves = bounded!.planPrefillWaves(step.layerIdx, rawIds);
						const prefetcher = createBoundedWavePrefetcher(bounded!, step.layerIdx, waves, opts.signal);
						try {
							for (let w = 0; w < waves.length; w++) {
								opts.signal?.throwIfAborted();
								const prefetched = await prefetcher.take();
								let mappedIds: Uint32Array;
								try {
									opts.signal?.throwIfAborted();
									mappedIds = await awaitWithAbort(
										bounded!.ensureWaveAndMap(step.layerIdx, waves[w]!, rawIds, {
											signal: opts.signal,
											...(prefetched ? { prefetched } : {}),
										}),
										opts.signal,
									);
									opts.signal?.throwIfAborted();
								} catch (err) {
									releasePrefetchSafely(prefetched);
									throw err;
								}
								if (!speech) this.device.queue.writeBuffer(arena.routerIds, 0, mappedIds as Uint32Array<ArrayBuffer>);
								const isLast = w === waves.length - 1;
								cx.encodeVisitMoe(ensureOpen(), step.layerIdx, lw, isLast, mappedIds, 0, v);
								if (!isLast) {
									flushEnc();
									prefetcher.start(w + 1);
									await waitQueueWorkDone(this.device, opts.signal);
								}
							}
						} finally {
							await prefetcher.cancel();
						}
					} else {
						// Progressive mode: identity expert slots (single wave, zero eviction).
						// Only fetch routed experts still cold in VRAM; skip ensureExperts when all are already resident.
						let coldIds: number[] | null = null;
						for (let idx = 0; idx < rawIds.length; idx++) {
							const id = rawIds[idx]!;
							if (!progressive!.isResident(step.layerIdx, id)) {
								(coldIds ??= []).push(id);
							}
						}
						if (coldIds !== null) {
							await awaitWithAbort(
								progressive!.ensureExperts(step.layerIdx, coldIds, { signal: opts.signal }),
								opts.signal,
							);
						}
						opts.signal?.throwIfAborted();
						cx.encodeVisitMoe(ensureOpen(), step.layerIdx, lw, true, undefined, 0, v);
					}
				}

				cx.encodeVisitPostMoe(ensureOpen(), v);
				visitsInEnc++;
				if (submitChunks > 1 && visitsInEnc >= visitsPerSubmit && v + 1 < host.schedule.length) {
					flushEnc();
				}
			}
			if (finalHidden) cx.encodeFinalHidden(ensureOpen(), finalHidden);
			flushEnc();
		} catch (err) {
			endPassSafely(pass);
			pass = null;
			enc = null;
			if (submitted) {
				await drainQueueOnError(this.device, opts.signal);
			}
			throw err;
		}
	}

	/**
	 * Track 6c/6h/6u: Phase-grouped layer-major bounded prefill across `chunks` (total `S <= arena.superBatch.capSuperT`).
	 * - Bounded layers run layer-major: every cold expert in a bounded layer is loaded at most once across all
	 *   `M` chunks in the super-batch, eliminating 6x-20x OPFS re-reads while preserving exact per-chunk `T_m`,
	 *   KV35/FA2 tile alignment, and sconv order. Single-wave layers keep 0-ULP `Object.is` parity; multi-wave
	 *   layers accumulate `[T_m, H]` wave outputs via `reduceTokens(addResidual)` into `[capSuperT, H]` `sb.moeOut`
	 *   (8x smaller VRAM & wave-copy traffic vs `[capSuperT, topK, H]`, <= ~1e-6 Float32 wave-reassociation).
	 * - Multi-pass looped layers run pass-by-pass layer-major when any loop layer is bounded (Track 6h), or
	 *   chunk-major when all loop layers are resident.
	 */
	async encodeAndSubmitSuperBatchBounded(
		host: InklingRealPrefillHost,
		arena: TransientPrefillArena,
		chunks: readonly BoundedSuperBatchChunk[],
		opts: {
			signal?: AbortSignal;
			prefillGapMs?: number;
			sleep?: (ms: number, signal?: AbortSignal) => Promise<void>;
		} = {},
	): Promise<void> {
		opts.signal?.throwIfAborted();
		const { submitChunks, visitsPerSubmit, layerSubmitTokens } = this.resolveSubmitSplit(host.schedule.length);
		if (chunks.length === 0) return;
		const runFallbackChunks = async () => {
			for (const chunk of chunks) {
				opts.signal?.throwIfAborted();
				let chunkSubmitted = false;
				try {
					await this.encodeAndSubmitChunkBounded(host, arena, chunk.tokens, chunk.basePos, { signal: opts.signal });
					chunkSubmitted = true;
					await waitQueueWorkDone(this.device, opts.signal);
				} catch (err) {
					if (chunkSubmitted) {
						await drainQueueOnError(this.device, opts.signal);
					}
					throw err;
				} finally {
					this.destroyEphemeral(arena);
				}
			}
		};
		if (chunks.length === 1) {
			await runFallbackChunks();
			return;
		}
		const bounded = host.boundedExperts;
		const sb = arena.superBatch;
		if (!bounded?.plan.isBounded || !sb) {
			await runFallbackChunks();
			return;
		}

		const phasePlan = InklingRealBatchedPrefill.planBoundedPhases(host);
		if (!phasePlan.hasLayerMajor) {
			await runFallbackChunks();
			return;
		}
		if (
			phasePlan.hasLoopLayerMajor &&
			((!sb.preX && sb.preXBlockSlot < 0) || !sb.prevPassFinalX || !sb.prevPassBlocks || !sb.layerMessages)
		) {
			throw new Error("SuperBatchArena missing Track 6h loop state buffers for pass-by-pass layer-major prefill");
		}

		const cfg = host.config;
		const H = cfg.hiddenSize;
		const topK = cfg.numExpertsPerTok;
		const gapMs = opts.prefillGapMs && opts.prefillGapMs > 0 ? opts.prefillGapMs : 0;
		const sleepFn = opts.sleep;
		const M = chunks.length;
		const chunkTokenOffs = new Array<number>(M);
		let totalTokens = 0;
		for (let m = 0; m < M; m++) {
			chunkTokenOffs[m] = totalTokens;
			totalTokens += chunks[m]!.tokens.length;
		}
		if (totalTokens > sb.capSuperT) {
			throw new RangeError(`Super-batch token count ${totalTokens} exceeds capSuperT ${sb.capSuperT}`);
		}

		let submitted = false;
		const submitEnc = (enc: GPUCommandEncoder) => {
			this.device.queue.submit([enc.finish()]);
			submitted = true;
		};

		try {
			const encoders = chunks.map((c) => this.createChunkEncoder(host, arena, c.tokens, c.basePos));
			// Step 0: Embed gather + embed_norm for each chunk into `sb.xCur` (FIFO queue order, 0 CPU waits on warm rows).
			const paged = host.pagedCpuEmbed;
			if (paged) {
				const allSuperTokens = new Uint32Array(totalTokens);
				for (let m = 0; m < M; m++) allSuperTokens.set(chunks[m]!.tokens, chunkTokenOffs[m]!);
				if (!paged.hasAllRows(allSuperTokens) && paged.fitsDistinctInCapacity(allSuperTokens)) {
					await awaitWithAbort(paged.ensureRows(allSuperTokens, opts.signal), opts.signal);
					opts.signal?.throwIfAborted();
				}
			}
			for (let m = 0; m < M; m++) {
				opts.signal?.throwIfAborted();
				const T = chunks[m]!.tokens.length;
				const off = chunkTokenOffs[m]!;
				await encoders[m]!.prepareEmbedAsync(opts.signal);
				opts.signal?.throwIfAborted();
				const enc = this.device.createCommandEncoder({ label: "real_prefill_embed" });
				withComputePass(enc, (pass) => {
					encoders[m]!.encodeEmbed(pass);
				});
				enc.copyBufferToBuffer(arena.xCur, 0, sb.xCur, off * H * 4, T * H * 4);
				submitEnc(enc);
			}

			const hasAnyActiveRoute = (mapped: Uint32Array): boolean => {
				for (let i = 0; i < mapped.length; i++) {
					if (mapped[i] !== BOUNDED_PREFILL_SKIP_SENTINEL) return true;
				}
				return false;
			};

			// Step 1..P: Execute each phase (layer-major for bounded pre/post-loop, chunk-major for loop).
			for (const phase of phasePlan.phases) {
				opts.signal?.throwIfAborted();
				if (phase.kind === "chunk-major") {
					for (let m = 0; m < M; m++) {
						opts.signal?.throwIfAborted();
						const T = chunks[m]!.tokens.length;
						const off = chunkTokenOffs[m]!;
						const cx = encoders[m]!;
						const routeBytes = T * topK * 4;
						let enc: GPUCommandEncoder | null = this.device.createCommandEncoder({ label: "real_prefill_capped" });
						let pass: GPUComputePassEncoder | null = null;
						let visitsInEnc = 0;
						const ensureOpen = (): GPUComputePassEncoder => {
							if (!enc) enc = this.device.createCommandEncoder({ label: "real_prefill_capped" });
							if (!pass) pass = enc.beginComputePass();
							return pass;
						};
						const endPass = () => {
							if (pass) {
								pass.end();
								pass = null;
							}
						};
						const flushEnc = () => {
							endPass();
							if (enc) {
								submitEnc(enc);
								enc = null;
								visitsInEnc = 0;
							}
						};

						enc.copyBufferToBuffer(sb.xCur, off * H * 4, arena.xCur, 0, T * H * 4);
						for (let b = 0; b < phase.entryBlocks; b++) {
							enc.copyBufferToBuffer(sb.blocks, (b * sb.capSuperT + off) * H * 4, arena.blocks, b * T * H * 4, T * H * 4);
						}

						try {
							for (let v = phase.vStart; v < phase.vEnd; v++) {
								opts.signal?.throwIfAborted();
								const step = host.schedule[v]!;
								const lw = host.layers[step.layerIdx]!;
								cx.encodeVisitPreMoe(ensureOpen(), v);

								if (!bounded.needsResolution(step.layerIdx)) {
									cx.encodeVisitMoe(ensureOpen(), step.layerIdx, lw, true, undefined, 0, v);
								} else {
									if (!arena.routerIdsRead) {
										throw new Error("TransientPrefillArena missing routerIdsRead buffer for bounded prefill");
									}
									endPass();
									const activeEnc = enc!;
									const rbStart = performance.now();
									activeEnc.copyBufferToBuffer(arena.routerIds, 0, arena.routerIdsRead, 0, routeBytes);
									submitEnc(activeEnc);
									enc = null;
									visitsInEnc = 0;

									const rawIds = await readMappedRouterIds(arena.routerIdsRead, T * topK, opts.signal);
									bounded.recordReadback(performance.now() - rbStart, "prefill");

									const waves = bounded.planPrefillWaves(step.layerIdx, rawIds);
									const prefetcher = createBoundedWavePrefetcher(bounded, step.layerIdx, waves, opts.signal);
									try {
										for (let w = 0; w < waves.length; w++) {
											opts.signal?.throwIfAborted();
											const prefetched = await prefetcher.take();
											let mappedIds: Uint32Array;
											try {
												opts.signal?.throwIfAborted();
												mappedIds = await awaitWithAbort(
													bounded.ensureWaveAndMap(step.layerIdx, waves[w]!, rawIds, {
														signal: opts.signal,
														...(prefetched ? { prefetched } : {}),
													}),
													opts.signal,
												);
												opts.signal?.throwIfAborted();
											} catch (err) {
												releasePrefetchSafely(prefetched);
												throw err;
											}
											this.device.queue.writeBuffer(arena.routerIds, 0, mappedIds as Uint32Array<ArrayBuffer>);
											const isLast = w === waves.length - 1;
											cx.encodeVisitMoe(ensureOpen(), step.layerIdx, lw, isLast, mappedIds);
											if (!isLast) {
												flushEnc();
												prefetcher.start(w + 1);
												await waitQueueWorkDone(this.device, opts.signal);
											}
										}
									} finally {
										await prefetcher.cancel();
									}
								}
								cx.encodeVisitPostMoe(ensureOpen(), v);
								visitsInEnc++;
								if (submitChunks > 1 && visitsInEnc >= visitsPerSubmit && v + 1 < phase.vEnd) {
									flushEnc();
								}
							}

							endPass();
							if (phase.vEnd < host.schedule.length) {
								if (!enc) enc = this.device.createCommandEncoder({ label: "real_prefill_capped" });
								enc.copyBufferToBuffer(arena.xCur, 0, sb.xCur, off * H * 4, T * H * 4);
								for (let b = phase.entryBlocks; b < phase.exitBlocks; b++) {
									enc.copyBufferToBuffer(arena.blocks, b * T * H * 4, sb.blocks, (b * sb.capSuperT + off) * H * 4, T * H * 4);
								}
							}
							flushEnc();
						} catch (err) {
							try {
								endPass();
							} catch {
								// Ignore encoder close errors during abort unwind.
							}
							throw err;
						}

						if (gapMs > 0 && sleepFn && m + 1 < M) {
							await waitQueueWorkDone(this.device, opts.signal);
							await awaitWithAbort(sleepFn(gapMs, opts.signal), opts.signal);
							opts.signal?.throwIfAborted();
						}
					}
					continue;
				}

				// Layer-major bounded phase: advance all `M` chunks through visit `v` before moving to `v + 1`.
				// Track 6h: for multi-pass looped layers, snapshot `sb.xCur -> sb.preX` once on Pass 0 entry,
				// compute 4-query cross-pass messages on-the-fly during Pass p >= 1 from `sb.prevPass*` into
				// `sb.layerMessages` (aliased with dead `moePair`), and snapshot Pass p -> Pass p+1 at pass exit.
				if (phase.savesPreLoop && sb.preX) {
					const preLoopEnc = this.device.createCommandEncoder({ label: "real_prefill_loop_copy" });
					preLoopEnc.copyBufferToBuffer(sb.xCur, 0, sb.preX, 0, totalTokens * H * 4);
					submitEnc(preLoopEnc);
				}

				const skipLocalLoopPrep = phase.isLoopPass === true;
				for (let v = phase.vStart; v < phase.vEnd; v++) {
					opts.signal?.throwIfAborted();
					const step = host.schedule[v]!;
					const lw = host.layers[step.layerIdx]!;
					const curBlocks = phasePlan.visitEntryBlocks[v]!;
					const keepXCur = v + 1 < host.schedule.length || phase.snapshotsPrevPass === true;

					if (!bounded.needsResolution(step.layerIdx)) {
						let enc = this.device.createCommandEncoder({ label: "real_prefill_capped" });
						let tokensInEnc = 0;
						for (let m = 0; m < M; m++) {
							const T = chunks[m]!.tokens.length;
							if (submitChunks > 1 && tokensInEnc > 0 && tokensInEnc + T > layerSubmitTokens) {
								submitEnc(enc);
								enc = this.device.createCommandEncoder({ label: "real_prefill_capped" });
								tokensInEnc = 0;
							}
							const off = chunkTokenOffs[m]!;
							const cx = encoders[m]!;
							const layerMsgOpts: LayerMajorMsgPassOpts | undefined = phase.usesPrevPass
								? {
										prevPassBlocks: sb.prevPassBlocks!,
										prevPassFinalX: sb.prevPassFinalX!,
										prevPassCachedBlocks: phase.prevPassCachedBlocks ?? 0,
										srcBlockStride: sb.capSuperT,
										srcTokenOffset: off,
										layerMessages: sb.layerMessages!,
									}
								: undefined;
							enc.copyBufferToBuffer(sb.xCur, off * H * 4, arena.xCur, 0, T * H * 4);
							for (let b = 0; b < curBlocks; b++) {
								enc.copyBufferToBuffer(sb.blocks, (b * sb.capSuperT + off) * H * 4, arena.blocks, b * T * H * 4, T * H * 4);
							}
							withComputePass(enc, (pass) => {
								cx.encodeVisitPreMoe(pass, v, layerMsgOpts, skipLocalLoopPrep);
								cx.encodeVisitMoe(pass, step.layerIdx, lw, true);
								cx.encodeVisitPostMoe(pass, v);
							});
							if (step.isBoundary) {
								enc.copyBufferToBuffer(arena.blocks, curBlocks * T * H * 4, sb.blocks, (curBlocks * sb.capSuperT + off) * H * 4, T * H * 4);
							}
							if (keepXCur) {
								enc.copyBufferToBuffer(arena.xCur, 0, sb.xCur, off * H * 4, T * H * 4);
							}
							tokensInEnc += T;
						}
						submitEnc(enc);
						continue;
					}

					// Step A: Run Pre-MoE for all `M` chunks in chronological order (exact KV35 + sconv order)
					// and gather all `totalTokens * topK` router IDs in ONE GPU->CPU readback.
					// Split across FIFO submissions every `layerSubmitTokens` when `prefillSubmitChunks > 1`.
					let preEnc = this.device.createCommandEncoder({ label: "real_prefill_capped_route" });
					let preTokensInEnc = 0;
					let rbStart = 0;
					for (let m = 0; m < M; m++) {
						const T = chunks[m]!.tokens.length;
						if (submitChunks > 1 && preTokensInEnc > 0 && preTokensInEnc + T > layerSubmitTokens) {
							if (rbStart === 0) rbStart = performance.now();
							submitEnc(preEnc);
							preEnc = this.device.createCommandEncoder({ label: "real_prefill_capped_route" });
							preTokensInEnc = 0;
						}
						const off = chunkTokenOffs[m]!;
						const cx = encoders[m]!;
						const layerMsgOpts: LayerMajorMsgPassOpts | undefined = phase.usesPrevPass
							? {
									prevPassBlocks: sb.prevPassBlocks!,
									prevPassFinalX: sb.prevPassFinalX!,
									prevPassCachedBlocks: phase.prevPassCachedBlocks ?? 0,
									srcBlockStride: sb.capSuperT,
									srcTokenOffset: off,
									layerMessages: sb.layerMessages!,
								}
							: undefined;
						preEnc.copyBufferToBuffer(sb.xCur, off * H * 4, arena.xCur, 0, T * H * 4);
						for (let b = 0; b < curBlocks; b++) {
							preEnc.copyBufferToBuffer(sb.blocks, (b * sb.capSuperT + off) * H * 4, arena.blocks, b * T * H * 4, T * H * 4);
						}
						withComputePass(preEnc, (pass) => {
							cx.encodeVisitPreMoe(pass, v, layerMsgOpts, skipLocalLoopPrep);
						});
						if (step.isBoundary) {
							preEnc.copyBufferToBuffer(arena.blocks, curBlocks * T * H * 4, sb.blocks, (curBlocks * sb.capSuperT + off) * H * 4, T * H * 4);
						}
						if (keepXCur) {
							preEnc.copyBufferToBuffer(arena.xCur, 0, sb.xCur, off * H * 4, T * H * 4);
						}
						preEnc.copyBufferToBuffer(arena.mlpIn, 0, sb.sharedBuf, sb.mlpInByteOffset + off * H * 4, T * H * 4);
						preEnc.copyBufferToBuffer(arena.routerWts, 0, sb.routerWts, off * topK * 4, T * topK * 4);
						preEnc.copyBufferToBuffer(arena.routerIds, 0, sb.routerIdsRead, off * topK * 4, T * topK * 4);
						preTokensInEnc += T;
					}
					if (rbStart === 0) rbStart = performance.now();
					submitEnc(preEnc);

					const rawIdsAll = await readMappedRouterIds(sb.routerIdsRead, totalTokens * topK, opts.signal);
					bounded.recordReadback(performance.now() - rbStart, "prefill");

					// Step B: Single global wave loop across all `M` chunks -> each cold expert loaded at most ONCE,
					// uploaded in ONE `writeBuffer` and encoded into ONE `GPUCommandEncoder` per wave (M× fewer submits),
					// with Track 6i overlapped read-only OPFS prefetch of Wave w+1 while Wave w runs on the GPU.
					// Track 6u: multi-wave layers reduce each wave into `[T, H]` `arena.moeOut` (`addResidual` on waves > 0)
					// and carry `[capSuperT, H]` `sb.moeOut` across waves (8× smaller VRAM & copy traffic vs `[capSuperT, topK, H]`);
					// single-wave layers keep the zero-clear, zero-copy 0-ULP path unchanged.
					const waves = bounded.planPrefillWaves(step.layerIdx, rawIdsAll);
					const outWritten = new Uint8Array(M);
					const prefetcher = createBoundedWavePrefetcher(bounded, step.layerIdx, waves, opts.signal);
					try {
						for (let w = 0; w < waves.length; w++) {
							opts.signal?.throwIfAborted();
							const prefetched = await prefetcher.take();
							let mappedAll: Uint32Array;
							try {
								opts.signal?.throwIfAborted();
								mappedAll = await awaitWithAbort(
									bounded.ensureWaveAndMap(step.layerIdx, waves[w]!, rawIdsAll, {
										signal: opts.signal,
										...(prefetched ? { prefetched } : {}),
									}),
									opts.signal,
								);
								opts.signal?.throwIfAborted();
							} catch (err) {
								releasePrefetchSafely(prefetched);
								throw err;
							}
							const isLast = w === waves.length - 1;
							const singleWave = waves.length === 1;

							let anyActive = false;
							const chunkActive = new Uint8Array(M);
							for (let m = 0; m < M; m++) {
								const T = chunks[m]!.tokens.length;
								const off = chunkTokenOffs[m]!;
								const active = hasAnyActiveRoute(mappedAll.subarray(off * topK, (off + T) * topK));
								chunkActive[m] = active ? 1 : 0;
								if (active) anyActive = true;
							}
							if (!isLast && !anyActive) continue;

							if (anyActive) {
								this.device.queue.writeBuffer(
									sb.routerIdsMapped,
									0,
									mappedAll.buffer as ArrayBuffer,
									mappedAll.byteOffset,
									mappedAll.byteLength,
								);
							}

							let waveEnc: GPUCommandEncoder | null = null;
							let waveTokensInEnc = 0;
							for (let m = 0; m < M; m++) {
								const T = chunks[m]!.tokens.length;
								const off = chunkTokenOffs[m]!;
								const cx = encoders[m]!;
								const active = chunkActive[m] === 1;

								if (!isLast && !active) continue;
								if (submitChunks > 1 && waveEnc && waveTokensInEnc > 0 && waveTokensInEnc + T > layerSubmitTokens) {
									submitEnc(waveEnc);
									waveEnc = null;
									waveTokensInEnc = 0;
								}
								if (!waveEnc) waveEnc = this.device.createCommandEncoder({ label: "real_prefill_capped_experts" });

								if (!isLast) {
									waveEnc.clearBuffer(arena.moePair, 0, T * topK * H * 4);
									waveEnc.copyBufferToBuffer(sb.routerIdsMapped, off * topK * 4, arena.routerIds, 0, T * topK * 4);
									if (outWritten[m]) {
										waveEnc.copyBufferToBuffer(
											sb.sharedBuf,
											sb.moeOutByteOffset + off * H * 4,
											arena.moeOut,
											0,
											T * H * 4,
										);
									}
									waveEnc.copyBufferToBuffer(sb.sharedBuf, sb.mlpInByteOffset + off * H * 4, arena.mlpIn, 0, T * H * 4);
									waveEnc.copyBufferToBuffer(sb.routerWts, off * topK * 4, arena.routerWts, 0, T * topK * 4);
									withComputePass(waveEnc, (pass) => {
										cx.encodeVisitMoe(pass, step.layerIdx, lw, false, mappedAll, off * topK);
										cx.encodeVisitReduce(pass, lw, outWritten[m] === 1);
									});
									waveEnc.copyBufferToBuffer(
										arena.moeOut,
										0,
										sb.sharedBuf,
										sb.moeOutByteOffset + off * H * 4,
										T * H * 4,
									);
									outWritten[m] = 1;
								} else if (singleWave) {
									if (active) {
										waveEnc.copyBufferToBuffer(sb.routerIdsMapped, off * topK * 4, arena.routerIds, 0, T * topK * 4);
										waveEnc.copyBufferToBuffer(sb.sharedBuf, sb.mlpInByteOffset + off * H * 4, arena.mlpIn, 0, T * H * 4);
										waveEnc.copyBufferToBuffer(sb.routerWts, off * topK * 4, arena.routerWts, 0, T * topK * 4);
									} else {
										waveEnc.clearBuffer(arena.moeOut, 0, T * H * 4);
									}
									if (keepXCur) {
										waveEnc.copyBufferToBuffer(sb.xCur, off * H * 4, arena.xCur, 0, T * H * 4);
									}
									withComputePass(waveEnc, (pass) => {
										if (active) {
											cx.encodeVisitMoe(pass, step.layerIdx, lw, true, mappedAll, off * topK);
										}
										cx.encodeVisitPostMoe(pass, v);
									});
									if (keepXCur) {
										waveEnc.copyBufferToBuffer(arena.xCur, 0, sb.xCur, off * H * 4, T * H * 4);
									}
								} else {
									if (active) {
										waveEnc.clearBuffer(arena.moePair, 0, T * topK * H * 4);
										waveEnc.copyBufferToBuffer(sb.routerIdsMapped, off * topK * 4, arena.routerIds, 0, T * topK * 4);
										waveEnc.copyBufferToBuffer(sb.sharedBuf, sb.mlpInByteOffset + off * H * 4, arena.mlpIn, 0, T * H * 4);
										waveEnc.copyBufferToBuffer(sb.routerWts, off * topK * 4, arena.routerWts, 0, T * topK * 4);
									}
									if (outWritten[m]) {
										waveEnc.copyBufferToBuffer(
											sb.sharedBuf,
											sb.moeOutByteOffset + off * H * 4,
											arena.moeOut,
											0,
											T * H * 4,
										);
									} else if (!active) {
										waveEnc.clearBuffer(arena.moeOut, 0, T * H * 4);
									}
									if (keepXCur) {
										waveEnc.copyBufferToBuffer(sb.xCur, off * H * 4, arena.xCur, 0, T * H * 4);
									}
									withComputePass(waveEnc, (pass) => {
										if (active) {
											cx.encodeVisitMoe(pass, step.layerIdx, lw, false, mappedAll, off * topK);
											cx.encodeVisitReduce(pass, lw, outWritten[m] === 1);
										}
										cx.encodeVisitPostMoe(pass, v);
									});
									if (keepXCur) {
										waveEnc.copyBufferToBuffer(arena.xCur, 0, sb.xCur, off * H * 4, T * H * 4);
									}
								}
								waveTokensInEnc += T;
							}
							if (waveEnc) submitEnc(waveEnc);

							if (!isLast) {
								prefetcher.start(w + 1);
								await waitQueueWorkDone(this.device, opts.signal);
							}
						}
					} finally {
						await prefetcher.cancel();
					}

					if (gapMs > 0 && sleepFn && v + 1 < phase.vEnd) {
						await waitQueueWorkDone(this.device, opts.signal);
						await awaitWithAbort(sleepFn(gapMs, opts.signal), opts.signal);
						opts.signal?.throwIfAborted();
					}
				}

				if (phase.snapshotsPrevPass) {
					const snapEnc = this.device.createCommandEncoder({ label: "real_prefill_loop_copy" });
					snapEnc.copyBufferToBuffer(
						sb.xCur,
						0,
						sb.prevPassFinalX!.buffer,
						sb.prevPassFinalX!.offset,
						totalTokens * H * 4,
					);
					const snapStart = phase.snapshotStartBlock ?? 0;
					const snapCount = phase.snapshotCachedBlocks ?? 0;
					for (let s = 0; s < snapCount; s++) {
						snapEnc.copyBufferToBuffer(
							sb.blocks,
							(snapStart + s) * sb.capSuperT * H * 4,
							sb.prevPassBlocks!,
							s * sb.capSuperT * H * 4,
							totalTokens * H * 4,
						);
					}
					const preXSrcBuf = sb.preX ?? sb.blocks;
					const preXSrcOff = sb.preX ? 0 : sb.preXBlockSlot * sb.capSuperT * H * 4;
					snapEnc.copyBufferToBuffer(preXSrcBuf, preXSrcOff, sb.xCur, 0, totalTokens * H * 4);
					submitEnc(snapEnc);
				}
			}

			if (submitted) {
				await waitQueueWorkDone(this.device, opts.signal);
			}
			this.destroyEphemeral(arena);
		} catch (err) {
			if (submitted) {
				await drainQueueOnError(this.device, opts.signal);
			}
			this.destroyEphemeral(arena);
			throw err;
		}
	}

	/** Backward-compatible alias for `encodeAndSubmitChunkDemand`. */
	encodeAndSubmitChunkBounded(
		host: InklingRealPrefillHost,
		arena: TransientPrefillArena,
		chunkTokens: readonly number[],
		basePos: number,
		opts: { signal?: AbortSignal; finalHidden?: PrefillFinalHidden; convHistory?: GPUBuffer; tapOutputs?: ReadonlyMap<number, GPUBuffer> } = {},
	): Promise<void> {
		return this.encodeAndSubmitChunkDemand(host, arena, chunkTokens, basePos, opts);
	}

	// The direct kernels stride by grid height. Below the cap, each live row still
	// processes exactly one tile. Above it, preserve the original grid and stride.
	private q25WaveRows(mapped: Uint32Array, offset: number, pairs: number, tileM: 2 | 3 | 8, cap: number): number {
		const fill = this.q25TileFill;
		fill.fill(0);
		let rows = 0;
		for (let i = offset; i < offset + pairs; i++) {
			const slot = mapped[i]!;
			if (slot === BOUNDED_PREFILL_SKIP_SENTINEL) continue;
			const used = fill[slot]!;
			if (used === 0 && ++rows === cap) return cap;
			fill[slot] = (used + 1) % tileM;
		}
		return Math.max(1, rows);
	}

	private createChunkEncoder(
		host: InklingRealPrefillHost,
		arena: TransientPrefillArena,
		chunkTokens: readonly number[] | Float32Array<ArrayBuffer>,
		basePos: number,
		convHistory?: GPUBuffer,
		tapOutputs?: ReadonlyMap<number, GPUBuffer>,
		finalHidden?: PrefillFinalHidden,
		treeCtx?: PrefillTreeVerifyContext,
	) {
		const { q25Compact19, q25Compact20 } = assertValidQ25CompactHostOptions(host);
		if (q25Compact19 !== this.q25Compact19 || q25Compact20 !== this.q25Compact20) {
			throw new RangeError("InklingRealPrefillHost Q25 compact mode does not match compiled prefill pipelines");
		}
		const speech = chunkTokens instanceof Float32Array;
		const T = speech ? chunkTokens.length / host.config.hiddenSize : chunkTokens.length;
		if (T < 1 || T > arena.capT) {
			throw new RangeError(`Batched prefill chunk length ${T} must be in 1..${arena.capT}`);
		}
		const cfg = host.config;
		const H = cfg.hiddenSize;
		const nQ = cfg.numAttentionHeads * cfg.headDim;
		const nKV = cfg.numKeyValueHeads * cfg.headDim;
		const nR = cfg.numAttentionHeads * cfg.dRel;
		const E = cfg.nRoutedExperts;
		const I = cfg.intermediateSize;
		const topK = cfg.numExpertsPerTok;
		const numLoop = cfg.loopEnd - cfg.loopStart;
		const R = cfg.gateRank;
		const W = cfg.slidingWindowSize;
		const eps = cfg.rmsNormEps;
		const convHistVisitFloats = T * (2 * nKV + 2 * H);
		const convHistBytes = host.schedule.length * convHistVisitFloats * 4;
		if (convHistory !== undefined) {
			if (convHistory.size < convHistBytes) {
				throw new RangeError(`convHistory buffer (${convHistory.size} B) smaller than required ${convHistBytes} B`);
			}
			if (typeof convHistory.usage === "number" && (convHistory.usage & GPUBufferUsage.STORAGE) === 0) {
				throw new RangeError("convHistory buffer requires GPUBufferUsage.STORAGE");
			}
			const maxBind = this.device.limits?.maxStorageBufferBindingSize;
			if (typeof maxBind === "number" && convHistBytes > maxBind) {
				throw new RangeError(`convHistory required size (${convHistBytes} B) exceeds maxStorageBufferBindingSize (${maxBind} B)`);
			}
		}
		const tapBytes = T * H * 4;
		let capturedTaps: Map<number, GPUBuffer> | null = null;
		if (tapOutputs !== undefined && tapOutputs.size > 0) {
			const maxBind = this.device.limits?.maxStorageBufferBindingSize;
			const totalVisits = host.schedule.length;
			const forbidden = collectForbiddenTapBuffers(host, arena, convHistory, finalHidden);
			const fhOutBuf = finalHidden?.out;
			const seenTapBufs = new Set<GPUBuffer>();
			capturedTaps = new Map<number, GPUBuffer>();
			for (const [visitId, buf] of tapOutputs) {
				if (!Number.isInteger(visitId) || visitId < 0 || visitId > totalVisits) {
					throw new RangeError(`tapOutputs visit id (${visitId}) must be an integer in 0..${totalVisits}`);
				}
				if (visitId === totalVisits && !finalHidden) {
					throw new RangeError(`tapOutputs[${totalVisits}] requires finalHidden`);
				}
				if (seenTapBufs.has(buf)) {
					throw new RangeError(`tapOutputs[${visitId}] buffer duplicates another tapOutputs destination`);
				}
				if (forbidden.has(buf)) {
					throw new RangeError(`tapOutputs[${visitId}] buffer must not alias arena, host state, convHistory, or finalHidden input buffers`);
				}
				if (fhOutBuf !== undefined && buf === fhOutBuf && visitId !== totalVisits) {
					throw new RangeError(`tapOutputs[${visitId}] buffer must not alias finalHidden.out before final visit ${totalVisits}`);
				}
				if (buf.size < tapBytes) {
					throw new RangeError(`tapOutputs[${visitId}] buffer (${buf.size} B) smaller than required ${tapBytes} B`);
				}
				if (typeof buf.usage === "number" && (buf.usage & GPUBufferUsage.STORAGE) === 0) {
					throw new RangeError(`tapOutputs[${visitId}] buffer requires GPUBufferUsage.STORAGE`);
				}
				if (typeof maxBind === "number" && tapBytes > maxBind) {
					throw new RangeError(`tapOutputs required size (${tapBytes} B) exceeds maxStorageBufferBindingSize (${maxBind} B)`);
				}
				seenTapBufs.add(buf);
				capturedTaps.set(visitId, buf);
			}
		}
		const rowOrder = speech ? this.speechPipelines ??= createSpeechPrefillPipelines(this.device, cfg, host.cptcCodecs ?? undefined) : null;
		const rowPrefix = rowOrder ? "speech:" : "";
		const norm = rowOrder?.rms ?? this.rmsNormBf16;
		const mix = rowOrder?.attention ?? this.attnRes;
		const cross = rowOrder?.cross ?? this.crossPass;
		const routePipe = rowOrder?.router ?? this.routerLogits;
		const pairGateU = rowOrder ? this.getUniform(arena, "pairGate", () => rowOrder.gateDispatch.uniform) : null;
		const pairDownU = rowOrder ? this.getUniform(arena, "pairDown", () => rowOrder.downDispatch.uniform) : null;
		const epsU32 = new Uint32Array(new Float32Array([eps]).buffer)[0]!;
		const routeScaleU32 = new Uint32Array(new Float32Array([cfg.routeScale]).buffer)[0]!;

		// Step 0: Embed gather into arena.xTmp [T, H] (called right before encodeEmbed to stay FIFO hazard-free across chunks)
		const prepareEmbed = () => {
			if (speech) {
				this.device.queue.writeBuffer(arena.xTmp, 0, chunkTokens);
			} else if (host.cpuEmbedUploader) {
				const step = Math.max(1, host.cpuEmbedUploader.table.maxBatchTokens);
				for (let off = 0; off < T; off += step) {
					const slice = chunkTokens.slice(off, Math.min(T, off + step));
					host.cpuEmbedUploader.uploadAndEncode(slice, arena.xTmp, { dstOffsetFloats: off * H });
				}
			} else if (arena.embedIds) {
				this.device.queue.writeBuffer(arena.embedIds, 0, new Uint32Array(chunkTokens));
			}
		};
		const prepareEmbedAsync = async (signal?: AbortSignal): Promise<void> => {
			signal?.throwIfAborted();
			const paged = host.pagedCpuEmbed;
			if (speech || !paged || !host.cpuEmbedUploader || paged.hasAllRows(chunkTokens)) {
				prepareEmbed();
				return;
			}
			if (paged.fitsDistinctInCapacity(chunkTokens)) {
				await awaitWithAbort(paged.ensureRows(chunkTokens, signal), signal);
				signal?.throwIfAborted();
				prepareEmbed();
				return;
			}
			const step = Math.max(1, Math.min(host.cpuEmbedUploader.table.maxBatchTokens, paged.capacity));
			for (let off = 0; off < T; off += step) {
				signal?.throwIfAborted();
				const slice = chunkTokens.slice(off, Math.min(T, off + step));
				await awaitWithAbort(paged.ensureRows(slice, signal), signal);
				signal?.throwIfAborted();
				host.cpuEmbedUploader.uploadAndEncode(slice, arena.xTmp, { dstOffsetFloats: off * H });
			}
		};

		// Pre-cached per-T uniforms (constant across all 48 visits in this chunk)
		const rmsU = this.getUniform(arena, `rms:${T}`, () => u32Ab([T, H, epsU32, 0]));
		const sconvHU = this.getUniform(arena, `scH:${T}`, () => prefillSconvParams(T, H, cfg.numKeyValueHeads, cfg.headDim));
		const sconvKVU = this.getUniform(arena, `scKV:${T}`, () => prefillSconvParams(T, nKV, cfg.numKeyValueHeads, cfg.headDim));
		const treeRun = treeCtx
			? (() => {
					if (convHistory) {
						throw new RangeError("convHistory cannot be combined with treeCtx");
					}
					if (host.schedule.length === 0) {
						throw new RangeError("treeCtx requires at least one schedule visit");
					}
					if (T > DFLASH_TREE_MAX_WIDTH) {
						throw new RangeError(`Tree verify width ${T} exceeds ${DFLASH_TREE_MAX_WIDTH}`);
					}
					if (!Number.isSafeInteger(basePos) || basePos < 0 || basePos > 0xffffffff - DFLASH_TREE_MAX_WIDTH) {
						throw new RangeError(`Tree verify basePos (${basePos}) out of valid range`);
					}
					const alignBytes = this.device.limits.minStorageBufferOffsetAlignment ?? 256;
					const alignF32 = alignBytes / 4;
					const layout = prefillTreeStageLayout(cfg, host.schedule.length, treeCtx.maxChunks, alignBytes);
					validateTreeVerifyBuffers(treeCtx, layout, host, arena, finalHidden, capturedTaps ?? undefined);

					const { treePipes, kv35TreePipes } = this.ensureTreePipelines(host);
					const useShared =
						kv35TreePipes.sharedCommittedPartials !== null && kv35TreePipes.parallelCombine !== null;
					const kvHeads = cfg.numKeyValueHeads;
					const numHeads = cfg.numAttentionHeads;
					let hasSliding = false;
					let hasGlobal = false;
					for (let v = 0; v < host.schedule.length; v++) {
						if (host.layers[host.schedule[v]!.layerIdx]!.isSliding) hasSliding = true;
						else hasGlobal = true;
					}
					const CHUNK = 128;
					const slideCommitLen =
						basePos > 0 ? basePos - (W > 0 && basePos + 1 > W ? basePos + 1 - W : 0) : 0;
					const slideChunkSize = useShared && slideCommitLen > 0 ? kv35TreeSharedChunk(slideCommitLen) : CHUNK;
					const globalChunkSize = useShared && basePos > 0 ? kv35TreeSharedChunk(basePos) : CHUNK;
					const slideSpan = hasSliding ? kv35TreeAttnSpan(basePos, T, W, slideChunkSize) : null;
					const globalSpan = hasGlobal ? kv35TreeAttnSpan(basePos, T, 0, globalChunkSize) : null;
					const reqChunks = Math.max(slideSpan?.totalChunks ?? 0, globalSpan?.totalChunks ?? 0);
					if (reqChunks > treeCtx.maxChunks) {
						throw new RangeError(`treeCtx.maxChunks (${treeCtx.maxChunks}) smaller than required ${reqChunks}`);
					}

					const kvConvVOffF32 = alignUp(T * nKV, alignF32);
					const kvConvSliceBytes = T * nKV * 4;
					const kvConvVOffBytes = kvConvVOffF32 * 4;
					if (arena.prepIn.size < kvConvVOffBytes + kvConvSliceBytes) {
						throw new RangeError(
							`arena.prepIn (${arena.prepIn.size} B) too small for split KV conv (${kvConvVOffBytes + kvConvSliceBytes} B)`,
						);
					}
					const rInOffF32 = arena.qgrsOffF32[2];
					const attnScale = 1 / Math.sqrt(cfg.headDim);
					const prepSlideBytes = hasSliding
						? kv35TreePrepSplitParams({
								numTokens: T,
								numHeads,
								kvHeads,
								basePos,
								logScaling: false,
								rInOffF32,
								vInOffF32: kvConvVOffF32,
								qkClip: cfg.qkL2ClipThreshold,
								relClip: cfg.relL2ClipThreshold,
								rmsEps: eps,
								logAlpha: cfg.logScalingAlpha,
								logNFloor: cfg.logScalingNFloor,
							})
						: null;
					const prepGlobBytes = hasGlobal
						? kv35TreePrepSplitParams({
								numTokens: T,
								numHeads,
								kvHeads,
								basePos,
								logScaling: true,
								rInOffF32,
								vInOffF32: kvConvVOffF32,
								qkClip: cfg.qkL2ClipThreshold,
								relClip: cfg.relL2ClipThreshold,
								rmsEps: eps,
								logAlpha: cfg.logScalingAlpha,
								logNFloor: cfg.logScalingNFloor,
							})
						: null;
					const attnSlideBytes = slideSpan
						? kv35TreeAttnParams({
								basePos,
								numQueries: T,
								window: W,
								ring: W,
								commitChunks: slideSpan.commitChunks,
								chunkSize: slideSpan.chunkSize,
								kvHeads,
								relExtent: W,
								scale: attnScale,
								useSink: true,
								useGate: true,
							})
						: null;
					const attnGlobBytes = globalSpan
						? kv35TreeAttnParams({
								basePos,
								numQueries: T,
								window: 0,
								ring: 0,
								commitChunks: globalSpan.commitChunks,
								chunkSize: globalSpan.chunkSize,
								kvHeads,
								relExtent: cfg.relExtent,
								scale: attnScale,
								useSink: true,
								useGate: true,
							})
						: null;

					const treeSconvKvU = this.getUniform(arena, `tScKV:${T}`, () =>
						dflashTreeSconvParams(T, nKV, kvHeads, cfg.headDim),
					);
					const treeSconvHU = this.getUniform(arena, `tScH:${T}`, () =>
						dflashTreeSconvParams(T, H, kvHeads, cfg.headDim),
					);
					const directKvStage = arena.kStageOffF32 === 0 && arena.vStageOffF32 === layout.kvVOffF32;
					const canPairKvSconv = directKvStage || arena.kStageOffF32 === 0;
					const kvPairInVOffF32 = directKvStage ? layout.kvVOffF32 : arena.vStageOffF32;
					const treeSconvKvPairU = canPairKvSconv
						? this.getUniform(arena, `tScKVP:${T}:${kvPairInVOffF32}:${kvConvVOffF32}`, () =>
								dflashTreeStaticKvPairSconvParams(T, nKV, kvPairInVOffF32, kvConvVOffF32).uniform,
							)
						: null;
					const kvArenaPairSlice: PrefillSliceBinding | null =
						!directKvStage && arena.kStageOffF32 === 0
							? { buffer: arena.kStageSlice.buffer, offset: 0, size: (arena.vStageOffF32 + T * nKV) * 4 }
							: null;
					const bgMap = this.getTreeBgMap(
						this.treeBgCache,
						arena,
						treeCtx.metaBuf,
						this.treeCtxSig(host, treeCtx),
					);
					const uploadUniforms = () => {
						if (prepSlideBytes) this.device.queue.writeBuffer(treeCtx.prepSlideU, 0, prepSlideBytes);
						if (prepGlobBytes) this.device.queue.writeBuffer(treeCtx.prepGlobU, 0, prepGlobBytes);
						if (attnSlideBytes) this.device.queue.writeBuffer(treeCtx.attnSlideU, 0, attnSlideBytes);
						if (attnGlobBytes) this.device.queue.writeBuffer(treeCtx.attnGlobU, 0, attnGlobBytes);
					};

					return {
						treeCtx,
						layout,
						treePipes,
						kv35TreePipes,
						useShared,
						bgMap,
						slideSpan,
						globalSpan,
						treeSconvKvU,
						treeSconvKvPairU,
						treeSconvHU,
						directKvStage,
						kvArenaPairSlice,
						kvConvKSlice: { buffer: arena.prepIn, offset: 0, size: kvConvSliceBytes } as PrefillSliceBinding,
						kvConvVSlice: {
							buffer: arena.prepIn,
							offset: kvConvVOffBytes,
							size: kvConvSliceBytes,
						} as PrefillSliceBinding,
						kvConvTotalSlice: {
							buffer: arena.prepIn,
							offset: 0,
							size: kvConvVOffBytes + kvConvSliceBytes,
						} as PrefillSliceBinding,
						uploadUniforms,
					};
				})()
			: null;
		const packKv35U = this.getUniform(arena, `packKv35:${T}`, () => u32Ab([T, nQ, nKV, nR]));
		const addHVec4U = this.getUniform(arena, `addH4:${T}`, () => u32Ab([(T * H) >> 2, 0, 0, 0]));
		const convWgY = Math.ceil(T / SCONV_TILE_T);
		const routerLogitsU = this.getUniform(arena, `${rowPrefix}rLog:${T}`, () =>
			u32Ab(speech ? [E, H, 0, T] : [T, E, H, 0]));
		const routerTopKU = this.getUniform(arena, `rTopK:${T}`, () => u32Ab([T, E, topK, routeScaleU32]));

		const useSmallTFast = !speech && host.smallTFastPath === true;
		const useSmallTQ3A = useSmallTFast && this.denseFormat === "q3a" && T <= 8;
		const useSmallTQ4 = useSmallTFast && this.denseFormat === "q4" && T <= 8 && this.q4 !== null;
		const smallTQ3ATile: 4 | 5 | 8 = T <= 4 ? 4 : T === 5 ? 5 : 8;
		const smallTQ3AF16Tile: 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 =
			T <= 1 ? 1 : T === 2 ? 2 : T === 3 ? 3 : T === 4 ? 4 : T === 5 ? 5 : T === 6 ? 6 : T === 7 ? 7 : 8;
		const q3SmallTF16GemmPipe =
			useSmallTQ3A && host.smallTQ3AF16ShX === true
				? smallTQ3AF16Tile === 1
					? this.q3a!.smallTGemmF16ShX1
					: smallTQ3AF16Tile === 2
						? this.q3a!.smallTGemmF16ShX2
						: smallTQ3AF16Tile === 3
							? this.q3a!.smallTGemmF16ShX3
							: smallTQ3AF16Tile === 4
								? this.q3a!.smallTGemmF16ShX4
								: smallTQ3AF16Tile === 5
									? this.q3a!.smallTGemmF16ShX5
									: smallTQ3AF16Tile === 6
										? this.q3a!.smallTGemmF16ShX6
										: smallTQ3AF16Tile === 7
											? this.q3a!.smallTGemmF16ShX7
											: this.q3a!.smallTGemmF16ShX8
				: null;
		const q3SmallTF16FusedPipe =
			useSmallTQ3A && host.smallTQ3AF16ShX === true
				? smallTQ3AF16Tile === 1
					? this.q3a!.smallTFusedAttnF16ShX1
					: smallTQ3AF16Tile === 2
						? this.q3a!.smallTFusedAttnF16ShX2
						: smallTQ3AF16Tile === 3
							? this.q3a!.smallTFusedAttnF16ShX3
							: smallTQ3AF16Tile === 4
								? this.q3a!.smallTFusedAttnF16ShX4
								: smallTQ3AF16Tile === 5
									? this.q3a!.smallTFusedAttnF16ShX5
									: smallTQ3AF16Tile === 6
										? this.q3a!.smallTFusedAttnF16ShX6
										: smallTQ3AF16Tile === 7
											? this.q3a!.smallTFusedAttnF16ShX7
											: this.q3a!.smallTFusedAttnF16ShX8
				: null;
		const q4SmallTGemmPipe = useSmallTQ4
			? smallTQ3AF16Tile === 1
				? this.q4!.smallTGemmShX1
				: smallTQ3AF16Tile === 2
					? this.q4!.smallTGemmShX2
					: smallTQ3AF16Tile === 3
						? this.q4!.smallTGemmShX3
						: smallTQ3AF16Tile === 4
							? this.q4!.smallTGemmShX4
							: smallTQ3AF16Tile === 5
								? this.q4!.smallTGemmShX5
								: smallTQ3AF16Tile === 6
									? this.q4!.smallTGemmShX6
									: smallTQ3AF16Tile === 7
										? this.q4!.smallTGemmShX7
										: this.q4!.smallTGemmShX8
			: null;
		const q4SmallTFusedPipe = useSmallTQ4
			? smallTQ3AF16Tile === 1
				? this.q4!.smallTFusedAttnShX1
				: smallTQ3AF16Tile === 2
					? this.q4!.smallTFusedAttnShX2
					: smallTQ3AF16Tile === 3
						? this.q4!.smallTFusedAttnShX3
						: smallTQ3AF16Tile === 4
							? this.q4!.smallTFusedAttnShX4
							: smallTQ3AF16Tile === 5
								? this.q4!.smallTFusedAttnShX5
								: smallTQ3AF16Tile === 6
									? this.q4!.smallTFusedAttnShX6
									: smallTQ3AF16Tile === 7
										? this.q4!.smallTFusedAttnShX7
										: this.q4!.smallTFusedAttnShX8
			: null;
		const useSmallTF16ShX = q3SmallTF16GemmPipe !== null && q3SmallTF16FusedPipe !== null;
		const smallTQ3ATag = useSmallTQ4
			? `q4shx${smallTQ3AF16Tile}`
			: useSmallTF16ShX
				? `shx${smallTQ3AF16Tile}`
				: useSmallTQ3A
					? `s${smallTQ3ATile}`
					: "";

		const woDisp = useSmallTQ4
			? q4PrefillSmallTShXGemmDispatch(H, nQ, T, smallTQ3AF16Tile)
			: useSmallTF16ShX
				? q3aPrefillSmallTF16ShXGemmDispatch(H, nQ, T, smallTQ3AF16Tile)
				: useSmallTQ3A
					? q3aPrefillSmallTGemmDispatch(H, nQ, T, smallTQ3ATile)
					: q3aPrefillGemmDispatch(H, nQ, T);
		const woU = this.getUniform(arena, `q3Wo${smallTQ3ATag}:${T}`, () => woDisp.uniform);
		const dynRows = cfg.numKeyValueHeads * 4;
		const dynDisp = useSmallTQ4
			? q4PrefillSmallTShXGemmDispatch(dynRows, H, T, smallTQ3AF16Tile)
			: useSmallTF16ShX
				? q3aPrefillSmallTF16ShXGemmDispatch(dynRows, H, T, smallTQ3AF16Tile)
				: useSmallTQ3A
					? q3aPrefillSmallTGemmDispatch(dynRows, H, T, smallTQ3ATile)
					: q3aPrefillGemmDispatch(dynRows, H, T);
		const dynU = this.getUniform(arena, `q3Dyn${smallTQ3ATag}:${T}`, () => dynDisp.uniform);

		const st = host.fusedAttnStarts;
		const fusedLayout = {
			starts: [st.k, st.v, st.q, st.gate, st.r, st.sink, 0, 0] as const,
			rows: [nKV, nKV, nQ, nQ, nR, cfg.numAttentionHeads, 0, 0] as const,
			totalRows: st.sink + cfg.numAttentionHeads,
		};
		const fusedOutOffs = [
			arena.kStageOffF32,
			arena.vStageOffF32,
			arena.qgrsOffF32[0],
			arena.qgrsOffF32[1],
			arena.qgrsOffF32[2],
			arena.qgrsOffF32[3],
			0,
			0,
		] as const;
		const fusedSepCfg = {
			cols: H,
			numTokens: T,
			xSlot1OffVec4: (T * H) >> 2,
			xSlot2OffVec4: (2 * T * H) >> 2,
			layout: fusedLayout,
			outOffsetsF32: fusedOutOffs,
		};
		const fusedSharedCfg = {
			cols: H,
			numTokens: T,
			xSlot1OffVec4: 0,
			xSlot2OffVec4: 0,
			layout: fusedLayout,
			outOffsetsF32: fusedOutOffs,
		};
		const fusedSepDisp = useSmallTQ4
			? q4PrefillSmallTShXFusedAttnDispatch(fusedSepCfg, smallTQ3AF16Tile)
			: useSmallTF16ShX
				? q3aPrefillSmallTF16ShXFusedAttnDispatch(fusedSepCfg, smallTQ3AF16Tile)
				: useSmallTQ3A
					? q3aPrefillSmallTFusedAttnDispatch(fusedSepCfg, smallTQ3ATile)
					: q3aPrefillFusedAttnDispatch(fusedSepCfg);
		const fusedSharedDisp = useSmallTQ4
			? q4PrefillSmallTShXFusedAttnDispatch(fusedSharedCfg, smallTQ3AF16Tile)
			: useSmallTF16ShX
				? q3aPrefillSmallTF16ShXFusedAttnDispatch(fusedSharedCfg, smallTQ3AF16Tile)
				: useSmallTQ3A
					? q3aPrefillSmallTFusedAttnDispatch(fusedSharedCfg, smallTQ3ATile)
					: q3aPrefillFusedAttnDispatch(fusedSharedCfg);
		const fusedSepU = this.getUniform(arena, `q3FusedSep${smallTQ3ATag}:${T}`, () => fusedSepDisp.uniform);
		const fusedSharedU = this.getUniform(arena, `q3FusedSh${smallTQ3ATag}:${T}`, () => fusedSharedDisp.uniform);

		const fusedDynStartsValid =
			hasValidFusedDynStarts(st, cfg) &&
			arena.kDynFusedSlice !== null &&
			arena.vDynFusedSlice !== null;
		const minFusedDynRows = fusedDynStartsValid ? Math.max(st.kDyn! + dynRows, st.vDyn! + dynRows) : 0;
		const minFusedDynPlaneBytes = fusedDynStartsValid
			? this.denseFormat === "q3a"
				? ([(minFusedDynRows * H) / 4, (minFusedDynRows * H) / 8, minFusedDynRows * (H / 64) * 4] as const)
				: ([(minFusedDynRows * H) / 2, minFusedDynRows * (H / 64) * 4] as const)
			: null;
		const fusedDynSepDisp = fusedDynStartsValid
			? (() => {
					const fusedDynCfg = {
						cols: H,
						numTokens: T,
						xSlot1OffVec4: (T * H) >> 2,
						xSlot2OffVec4: (2 * T * H) >> 2,
						layout: {
							starts: [st.k, st.v, st.q, st.gate, st.r, st.sink, st.kDyn!, st.vDyn!] as const,
							rows: [nKV, nKV, nQ, nQ, nR, cfg.numAttentionHeads, dynRows, dynRows] as const,
							totalRows: Math.max(st.sink + cfg.numAttentionHeads, st.kDyn! + dynRows, st.vDyn! + dynRows),
						},
						outOffsetsF32: [
							arena.kStageOffF32,
							arena.vStageOffF32,
							arena.qgrsOffF32[0],
							arena.qgrsOffF32[1],
							arena.qgrsOffF32[2],
							arena.qgrsOffF32[3],
							arena.qgrsOffF32[4],
							arena.qgrsOffF32[5],
						] as const,
					};
					return useSmallTQ4
						? q4PrefillSmallTShXFusedAttnDispatch(fusedDynCfg, smallTQ3AF16Tile)
						: useSmallTF16ShX
							? q3aPrefillSmallTF16ShXFusedAttnDispatch(fusedDynCfg, smallTQ3AF16Tile)
							: useSmallTQ3A
								? q3aPrefillSmallTFusedAttnDispatch(fusedDynCfg, smallTQ3ATile)
								: q3aPrefillFusedAttnDispatch(fusedDynCfg);
				})()
			: null;
		const fusedDynSepU = fusedDynSepDisp
			? this.getUniform(arena, `q3FusedDynSep${smallTQ3ATag}:${T}`, () => fusedDynSepDisp.uniform)
			: null;

		const useTile8 = T >= REAL_PREFILL_TILE8_MIN_CHUNK;
		const allowQ25SeqHM2F16 =
			host.q25SeqHM2F16ShX === true &&
			this.q25KStep !== null &&
			(!useTile8 || (this.useF16PrefillMoe && T < REAL_PREFILL_Q25_SEQH_M2_MAX_CHUNK));
		const q25SeqHM2F16Gu = allowQ25SeqHM2F16 ? this.q25KStep!.gateUpSeqHM2F16ShX : null;
		const q25SeqHM2F16Dn = allowQ25SeqHM2F16 ? this.q25KStep!.downSeqHM2F16ShX : null;
		const useQ25SeqHM2F16 = q25SeqHM2F16Gu !== null && q25SeqHM2F16Dn !== null;
		const useQ25F16 =
			this.useF16PrefillMoe &&
			!useQ25SeqHM2F16 &&
			T >= REAL_PREFILL_F16_MOE_MIN_CHUNK &&
			this.q25PrefillF16 !== null;
		const useQ25F16M16 =
			useQ25F16 &&
			this.useQ25M16Prefill &&
			T >= REAL_PREFILL_Q25_M16_MIN_CHUNK &&
			this.q25PrefillF16?.buildTilesM16 != null &&
			this.q25PrefillF16?.gateUpM16 != null &&
			this.q25PrefillF16?.downM16 != null &&
			E <= KSTEP_PLANNER_MAX_EXPERTS;
		const q3F32XPipes =
			this.useQ3F32XPrefillMoe && T >= (this.useF16PrefillMoe ? REAL_PREFILL_F16_MOE_MIN_CHUNK : 96)
				? this.ensureQ3PrefillF32X()
				: null;
		const q3F16Pipes =
			!q3F32XPipes && this.useF16PrefillMoe && this.useQ3F16PrefillMoe && T >= REAL_PREFILL_F16_MOE_MIN_CHUNK
				? this.ensureQ3PrefillF16()
				: null;
		const q3TiledPipes = q3F32XPipes ?? q3F16Pipes;
		const useQ3TiledM16 = q3TiledPipes !== null && T >= 64 && E <= KSTEP_PLANNER_MAX_EXPERTS;
		const useQ3Rows4 =
			q3TiledPipes === null &&
			this.useQ3Rows4Prefill &&
			this.q3PrefillRows4 !== null &&
			T >= 64 &&
			E <= KSTEP_PLANNER_MAX_EXPERTS;
		const q3BuildM8Pipe = this.q3KStep
			? this.useQ3FastTilePlanner
				? this.q3KStep.buildTilesFastM8
				: this.q3KStep.buildTiles
			: null;
		const q3ModeTag = q3F32XPipes
			? useQ3TiledM16
				? "f32xm16"
				: "f32xm8"
			: q3F16Pipes
				? useQ3TiledM16
					? "f16m16"
					: "f16m8"
				: useQ3Rows4
					? "rows4"
					: useTile8
						? "m8"
						: "m2";
		const q25SeqHF16Gu =
			!useQ25SeqHM2F16 && host.q25SeqHF16ShX === true && !useQ25F16 && !useTile8 && this.q25KStep
				? this.q25KStep.gateUpSeqHF16ShX
				: null;
		const q25SeqHF16Dn =
			!useQ25SeqHM2F16 && host.q25SeqHF16ShX === true && !useQ25F16 && !useTile8 && this.q25KStep
				? this.q25KStep.downSeqHF16ShX
				: null;
		const useQ25SeqHF16 = q25SeqHF16Gu !== null && q25SeqHF16Dn !== null;
		const useQ25SeqH = !useQ25SeqHM2F16 && !useQ25SeqHF16 && host.q25SmallTSeqH === true && !useQ25F16 && !useTile8;
		const q25PlanTag = useQ25F16M16
			? "f16m16"
			: useQ25F16
				? "f16m8"
				: useQ25SeqHM2F16
					? "seqhm2f16"
					: useTile8
						? "m8"
						: useQ25SeqHF16
							? "seqhm4f16"
							: useQ25SeqH
								? "seqhm3"
								: "m2";
		const q25PlanU = this.q25KStep
			? this.getUniform(arena, `q25Plan:${q25PlanTag}:${T}`, () =>
				kstepPlanUniform(
					T,
					topK,
					E,
					useQ25F16
						? q25PrefillGateUpWorkgroupsX(I)
						: useQ25SeqHM2F16 || useQ25SeqHF16 || useQ25SeqH
							? q25SeqHGateUpWorkgroupsX(I)
							: useTile8
								? q25KStepDirectGateUpWorkgroupsX(I)
								: q25M2GateUpWorkgroupsX(I),
					useQ25F16
						? q25PrefillDownWorkgroupsX(H)
						: useQ25SeqHM2F16 || useQ25SeqHF16 || useQ25SeqH
							? q25SeqHDownWorkgroupsX(H)
							: useTile8
								? q25KStepDirectDownWorkgroupsX(H)
								: q25M2DownWorkgroupsX(H),
				),
			)
			: null;
		const q3PlanU = this.q3KStep
			? this.getUniform(arena, `q3Plan:${q3ModeTag}:${T}`, () =>
				kstepPlanUniform(
					T,
					topK,
					E,
					q3TiledPipes
						? q3PrefillGateUpWorkgroupsX(I)
						: useQ3Rows4
							? q3Rows4GateUpWorkgroupsX(I)
							: useTile8
								? kstepGateUpWorkgroupsX(I)
								: q3M2GateUpWorkgroupsX(I),
					q3TiledPipes
						? q3PrefillDownWorkgroupsX(H)
						: useQ3Rows4
							? q3Rows4DownWorkgroupsX(H)
							: useTile8
								? kstepDownWorkgroupsX(H)
								: q3M2DownWorkgroupsX(H),
				),
			)
			: null;
		const q25DirectWgY = Math.min(32, Math.max(1, useTile8 ? maxKStepTiles(T, topK, E) : useQ25SeqH ? maxQ25M3Tiles(T, topK, E) : maxQ25M2Tiles(T, topK, E)));
		const q3DirectWgY = Math.min(32, Math.max(1, maxKStepTiles(T, topK, E)));
		const q25MaxTiles = useQ25F16M16 ? maxQ25PrefillTilesM16(T, topK, E) : arena.maxMoeTiles;
		const q3MaxTiles = useQ3TiledM16 ? maxQ3PrefillTilesM16(T, topK, E) : arena.maxMoeTiles;
		const q25GuU = this.q25KStep
			? this.getUniform(arena, `q25Gu:${useQ25F16M16 ? "m16" : "std"}:${T}`, () => q25KStepDims(I, H, topK, q25MaxTiles))
			: null;
		const q25DownU = this.q25KStep
			? this.getUniform(arena, `q25Dn:${useQ25F16M16 ? "m16" : "std"}:${T}`, () => q25KStepDims(H, I, topK, q25MaxTiles))
			: null;
		const q3GuU = this.q3KStep
			? this.getUniform(arena, `q3Gu:${useQ3TiledM16 ? "m16" : "std"}:${T}`, () => q3KStepDims(I, H, topK, q3MaxTiles))
			: null;
		const q3DownU = this.q3KStep
			? this.getUniform(arena, `q3Dn:${useQ3TiledM16 ? "m16" : "std"}:${T}`, () => q3KStepDims(H, I, topK, q3MaxTiles))
			: null;
		const useCptcF16 =
			this.useF16PrefillMoe &&
			T >= REAL_PREFILL_F16_MOE_MIN_CHUNK &&
			this.cptcPrefillF16 !== null;
		const useCptcF16M16 =
			useCptcF16 &&
			this.useQ25M16Prefill &&
			T >= REAL_PREFILL_Q25_M16_MIN_CHUNK &&
			this.cptcBuildTilesM16 !== null &&
			E <= KSTEP_PLANNER_MAX_EXPERTS;
		const useCptcSeqHM4 = !useCptcF16 && this.useCptcSeqHM4 && T >= 4 && this.cptcKStep?.supportsSeqHM4 === true;
		const useCptcSeqHM3 = !useCptcF16 && !useCptcSeqHM4 && this.useCptcSeqHM3 && this.cptcKStep?.supportsSeqHM3 === true;
		const useCptcSeqHF16 =
			!useCptcF16 &&
			this.useF16PrefillMoe &&
			this.cptcKStep?.supportsF16 === true &&
			(useCptcSeqHM4
				? this.cptcKStep.gateUpSeqHM4F16ShX != null && this.cptcKStep.downSeqHM4F16ShX != null
				: useCptcSeqHM3
					? this.cptcKStep.gateUpSeqHM3F16ShX != null && this.cptcKStep.downSeqHM3F16ShX != null
					: this.cptcKStep.gateUpSeqHM2F16ShX != null && this.cptcKStep.downSeqHM2F16ShX != null);
		const cptcPlanTag = useCptcF16M16
			? "f16m16"
			: useCptcF16
				? "f16m8"
				: useCptcSeqHM4
					? useCptcSeqHF16
						? "seqhm4f16"
						: "seqhm4f32"
					: useCptcSeqHM3
						? useCptcSeqHF16
							? "seqhm3f16"
							: "seqhm3f32"
						: useCptcSeqHF16
							? "seqhm2f16"
							: "seqhm2f32";
		const cptcPlanU = this.cptcKStep
			? this.getUniform(arena, `cptcPlan:${cptcPlanTag}:${T}`, () =>
				kstepPlanUniform(
					T,
					topK,
					E,
					useCptcF16
						? q25PrefillGateUpWorkgroupsX(I)
						: useCptcSeqHM4
							? cptcSeqHM4GateUpWorkgroupsX(I)
							: useCptcSeqHM3
								? cptcSeqHM3GateUpWorkgroupsX(I)
								: q25SeqHGateUpWorkgroupsX(I),
					useCptcF16
						? q25PrefillDownWorkgroupsX(H)
						: useCptcSeqHM4
							? cptcSeqHM4DownWorkgroupsX(H)
							: useCptcSeqHM3
								? cptcSeqHM3DownWorkgroupsX(H)
								: q25SeqHDownWorkgroupsX(H),
				),
			)
			: null;
		const cptcMaxTiles = useCptcF16M16 ? maxQ25PrefillTilesM16(T, topK, E) : arena.maxMoeTiles;
		const cptcGuU = this.cptcKStep
			? this.getUniform(arena, `cptcGu:${useCptcF16M16 ? "m16" : "std"}:${T}`, () => q25KStepDims(I, H, topK, cptcMaxTiles))
			: null;
		const cptcDownU = this.cptcKStep
			? this.getUniform(arena, `cptcDn:${useCptcF16M16 ? "m16" : "std"}:${T}`, () => q25KStepDims(H, I, topK, cptcMaxTiles))
			: null;
		const getCptcPairLut = (): GPUBuffer => {
			if (host.cptcPairLutBuf) return host.cptcPairLutBuf;
			if (!arena.cptcPairLut) {
				if (!this.cptcW13Codec) throw new Error("Missing CPTC codec for pair LUT allocation");
				arena.cptcPairLut = createCptcPairLutBuffer(this.device, this.cptcW13Codec);
				arena.buffers.push(arena.cptcPairLut);
			}
			return arena.cptcPairLut;
		};
		const getCptcLut4096 = (): GPUBuffer => {
			if (host.cptcLut4096Buf) return host.cptcLut4096Buf;
			if (!arena.cptcLut4096) {
				if (!this.cptcW13Codec) throw new Error("Missing CPTC codec for LUT4096 allocation");
				arena.cptcLut4096 = createCptcLut4096Buffer(this.device, this.cptcW13Codec);
				arena.buffers.push(arena.cptcLut4096);
			}
			return arena.cptcLut4096;
		};
		const getTrellisCodebook = (): GPUBuffer => {
			if (host.trellisCodebookBuf) return host.trellisCodebookBuf;
			if (!arena.trellisCodebook) {
				if (!this.trellisConfig) throw new Error("Missing trellisConfig for codebook allocation");
				arena.trellisCodebook = createTrellisCodebookBuffer(this.device, this.trellisConfig);
				arena.buffers.push(arena.trellisCodebook);
			}
			return arena.trellisCodebook;
		};
		const trellisMetaOff = trellisLayerMetaOffsets(E);
		const trellisUseM2 = T <= 2;
		const trellisPlanU = this.trellisKStep
			? this.getUniform(arena, `trPlan:${trellisUseM2 ? "m2" : "m4"}:${T}`, () =>
				kstepPlanUniform(
					T,
					topK,
					E,
					trellisGateUpWorkgroupsX(I, this.trellisKStep!.rs),
					trellisDownWorkgroupsX(H, this.trellisKStep!.rs),
				),
			)
			: null;
		const trellisRotInU = this.trellisKStep
			? this.getUniform(arena, `trRotIn:${T}`, () => u32Ab([T * topK, topK, H, E, trellisMetaOff.signWordOff, H / 4, 0, 0]))
			: null;
		const trellisGuU = this.trellisKStep
			? this.getUniform(arena, `trGu:${T}`, () => u32Ab([I, H, topK, H / 4, T * topK, arena.maxMoeTiles, 0, trellisMetaOff.gammaWordOff]))
			: null;
		const trellisSwiU = this.trellisKStep
			? this.getUniform(arena, `trSwi:${T}`, () => u32Ab([T * topK, I, E, trellisMetaOff.signWordOff, I / 4, 0, 0, 0]))
			: null;
		const trellisDnU = this.trellisKStep
			? this.getUniform(arena, `trDn:${T}`, () => u32Ab([H, I, topK, I / 4, T * topK, arena.maxMoeTiles, 2, trellisMetaOff.gammaWordOff]))
			: null;
		const trellisRotOutU = this.trellisKStep
			? this.getUniform(arena, `trRotOut:${T}`, () => u32Ab([T * topK, H, E, trellisMetaOff.signWordOff]))
			: null;
		const moeReduceU = this.getUniform(arena, `moeRed:${T}`, () => {
			const u = reduceTokensUniform(T, H, topK, false);
			return u.slice().buffer;
		});

		// Per-chunk KV35 prep (sliced in <= KV35_MULTI_MAX_TOKENS=64 sub-batches) + FA2 uniforms
		const inStride = nQ + 2 * nKV + nR;
		const histLen = Math.min(basePos, W - 1);
		const pStart = basePos - histLen;
		const keepCount = Math.min(T, W);
		const prepSlices: Array<{
			subT: number;
			prepIn: PrefillSliceBinding;
			qPrepped: PrefillSliceBinding;
			rPrepped: PrefillSliceBinding;
			globalU: GPUBuffer;
			slideU: GPUBuffer | null;
		}> = [];
		for (let tOff = 0; tOff < T; tOff += KV35_MULTI_MAX_TOKENS) {
			const subT = Math.min(KV35_MULTI_MAX_TOKENS, T - tOff);
			const globalU = this.makeEphemeralUniform(
				arena,
				kv35MultiPrepParams(
					Array.from({ length: subT }, (_, t) => ({
						numHeads: cfg.numAttentionHeads,
						kvHeads: cfg.numKeyValueHeads,
						position: basePos + tOff + t,
						ring: 0,
						logScaling: true,
						qkClip: cfg.qkL2ClipThreshold,
						relClip: cfg.relL2ClipThreshold,
						rmsEps: eps,
						logAlpha: cfg.logScalingAlpha,
						logNFloor: cfg.logScalingNFloor,
					})),
					{ inStride, qStride: nQ, rStride: nR },
				),
			);
			const slideU = arena.slideKv35Data
				? this.makeEphemeralUniform(
					arena,
					kv35MultiPrepParams(
						Array.from({ length: subT }, (_, t) => ({
							numHeads: cfg.numAttentionHeads,
							kvHeads: cfg.numKeyValueHeads,
							position: histLen + tOff + t,
							ring: 0,
							logScaling: false,
							qkClip: cfg.qkL2ClipThreshold,
							relClip: cfg.relL2ClipThreshold,
							rmsEps: eps,
							logAlpha: cfg.logScalingAlpha,
							logNFloor: cfg.logScalingNFloor,
						})),
						{ inStride, qStride: nQ, rStride: nR },
					),
				)
				: null;
			prepSlices.push({
				subT,
				prepIn: { buffer: arena.prepIn, offset: tOff * inStride * 4, size: subT * inStride * 4 },
				qPrepped: { buffer: arena.qPrepped, offset: tOff * nQ * 4, size: subT * nQ * 4 },
				rPrepped: { buffer: arena.rPrepped, offset: tOff * nR * 4, size: subT * nR * 4 },
				globalU,
				slideU,
			});
		}
		const globalFa2Disp = prefillAttentionFa2Dispatch({
			qLen: T,
			offset: basePos,
			numHeads: cfg.numAttentionHeads,
			kvHeads: cfg.numKeyValueHeads,
			window: 0,
			ring: 0,
			relExtent: cfg.relExtent,
			useSink: true,
			useGate: true,
		});
		const globalFa2U = this.makeEphemeralUniform(arena, globalFa2Disp.uniform);
		const slideFa2Disp = arena.slideKv35Data
			? prefillAttentionFa2Dispatch({
				qLen: T,
				offset: histLen,
				numHeads: cfg.numAttentionHeads,
				kvHeads: cfg.numKeyValueHeads,
				window: W,
				ring: 0,
				relExtent: W,
				useSink: true,
				useGate: true,
			})
			: null;
		const slideFa2U = slideFa2Disp ? this.makeEphemeralUniform(arena, slideFa2Disp.uniform) : null;
		// When the chunk fits strictly inside [0, W) without ring wrap, write and attend directly in vc.slotA/slotB
		// (0-ULP identical to staging into arena.slideKv35Data/Meta, skipping both copyKv35Slots dispatches per visit).
		const slideDirect =
			arena.slideKv35Data !== null && arena.slideKv35Meta !== null && Number.isInteger(basePos) && basePos >= 0 && basePos + T <= W;
		const slideCopyInU =
			!slideDirect && arena.slideKv35Data && histLen > 0
				? this.makeEphemeralUniform(arena, u32Ab([histLen, cfg.numKeyValueHeads, pStart, W, 0, 0, 0, 0]))
				: null;
		const slideCopyOutU =
			!slideDirect && arena.slideKv35Data
				? this.makeEphemeralUniform(
					arena,
					u32Ab([keepCount, cfg.numKeyValueHeads, histLen + T - keepCount, 0, basePos + T - keepCount, W, 0, 0]),
				)
				: null;

		// KV35 Multi handles up to eight text queries or a full speech group.
		const useSmallTKv35 = speech || (useSmallTFast && T <= 8);
		const kv35M = useSmallTKv35 ? this.ensureKv35MultiShared() : null;
		const ensureKv35MultiScratch = (needTokens: number, needChunks: number) => {
			const cur = arena.kv35MultiScratch;
			if (cur && cur.tokens >= needTokens && cur.maxChunks >= needChunks) return cur;
			// Grow geometrically and retain prior buffers in arena.buffers until destroyArena() so in-flight submits stay valid.
			// Four chunks per speech row keep the original short-call budget of 8 × 8.
			const allocChunks = Math.min(256, Math.max(speech ? 4 : 8, 1 << Math.ceil(Math.log2(Math.max(1, needChunks)))));
			const sz = kv35MultiScratchSizes(needTokens, cfg.numAttentionHeads, allocChunks);
			const mkS = (bytes: number) => {
				const b = this.device.createBuffer({
					size: Math.max(16, Math.ceil(bytes / 4) * 4),
					usage: GPUBufferUsage.STORAGE,
				});
				arena.buffers.push(b);
				return b;
			};
			const next = { maxChunks: allocChunks, tokens: needTokens, pm: mkS(sz.pmBytes), pl: mkS(sz.pmBytes), po: mkS(sz.poBytes) };
			arena.kv35MultiScratch = next;
			return next;
		};
		const specKv35Multi = (isSlide: boolean) => {
			if (!kv35M) return null;
			const steps = Array.from({ length: T }, (_, t) => ({
				seqLen: (isSlide ? histLen : basePos) + t + 1,
				window: isSlide ? W : 0,
				ring: 0,
				relExtent: isSlide ? W : cfg.relExtent,
				useSink: true,
				useGate: true,
			}));
			// Keep the same reduction order as single-row speech, including for exactly eight rows.
			const useShared = !speech && kv35M.sharedPartials !== null && T <= kv35M.sharedPartials.length;
			const p = kv35MultiAttnParams(steps, {
				kvHeads: cfg.numKeyValueHeads,
				numHeads: cfg.numAttentionHeads,
				qStride: nQ,
				rStride: nR,
				outStride: nQ,
				gateStride: nQ,
				sinkStride: cfg.numAttentionHeads,
				...(useShared ? { chunkFor: kv35SharedChunk } : {}),
			});
			if (p.maxChunks > 256) return null;
			return { params: p.params, maxChunks: p.maxChunks, useShared };
		};
		const slideKvSpec = useSmallTKv35 && arena.slideKv35Data ? specKv35Multi(true) : null;
		const globalKvSpec = useSmallTKv35 ? specKv35Multi(false) : null;
		const kv35Scratch =
			slideKvSpec || globalKvSpec
				? ensureKv35MultiScratch(
					speech ? T : Math.min(arena.capT, 8),
					Math.max(slideKvSpec?.maxChunks ?? 1, globalKvSpec?.maxChunks ?? 1),
				)
				: null;
		const finishKv35MultiPlan = (sp: NonNullable<ReturnType<typeof specKv35Multi>>) => {
			const u = this.makeEphemeralUniform(arena, sp.params);
			const sharedDispatch = sp.useShared ? kv35PrefillSharedGroup(T, kv35M!.sharedPartials!.length) : null;
			const partPipe = sharedDispatch ? kv35M!.sharedPartials![sharedDispatch.perGroup - 1]! : kv35M!.partial;
			const partZ = sharedDispatch ? sharedDispatch.z : T;
			const combPipe = kv35M!.combine;
			return { u, maxChunks: sp.maxChunks, useShared: sp.useShared, partPipe, partZ, combPipe, scratch: kv35Scratch! };
		};
		const slideKvMulti = slideKvSpec ? finishKv35MultiPlan(slideKvSpec) : null;
		const globalKvMulti = globalKvSpec ? finishKv35MultiPlan(globalKvSpec) : null;

		let pass!: GPUComputePassEncoder;

		const copyFloats = (
			src: GPUBuffer | PrefillSliceBinding,
			srcOff: number,
			dst: GPUBuffer | PrefillSliceBinding,
			dstOff: number,
			count: number,
			key: string,
			bgKey: string,
		) => {
			if (canVec4CopySlice(src, srcOff, dst, dstOff, count)) {
				const count4 = count / 4;
				const u = this.getUniform(arena, `v4:${key}`, () => u32Ab([count4, srcOff / 4, dstOff / 4, 0]));
				pass.setPipeline(this.copySliceVec4);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, `v4:${bgKey}`, this.copySliceVec4, [[0, u], [1, src], [2, dst]]),
				);
				pass.dispatchWorkgroups(Math.ceil(count4 / 64));
				return;
			}
			const u = this.getUniform(arena, key, () => u32Ab([count, srcOff, dstOff, 0]));
			pass.setPipeline(this.copySlice);
			pass.setBindGroup(0, this.bgCached(arena, host, bgKey, this.copySlice, [[0, u], [1, src], [2, dst]]));
			pass.dispatchWorkgroups(Math.ceil(count / 64));
		};

		const copyFloatsToTree = (
			bgMap: Map<string, GPUBindGroup>,
			src: GPUBuffer | PrefillSliceBinding,
			dst: GPUBuffer | PrefillSliceBinding,
			count: number,
			key: string,
			bgKey: string,
		) => {
			if (canVec4CopySlice(src, 0, dst, 0, count)) {
				const count4 = count / 4;
				const u = this.getUniform(arena, `v4:${key}`, () => u32Ab([count4, 0, 0, 0]));
				pass.setPipeline(this.copySliceVec4);
				pass.setBindGroup(0, this.bgTreeCached(bgMap, `v4:${bgKey}`, this.copySliceVec4, [[0, u], [1, src], [2, dst]]));
				pass.dispatchWorkgroups(Math.ceil(count4 / 64));
				return;
			}
			const u = this.getUniform(arena, key, () => u32Ab([count, 0, 0, 0]));
			pass.setPipeline(this.copySlice);
			pass.setBindGroup(0, this.bgTreeCached(bgMap, bgKey, this.copySlice, [[0, u], [1, src], [2, dst]]));
			pass.dispatchWorkgroups(Math.ceil(count / 64));
		};

		const copyFloatsToCaller = (
			src: GPUBuffer | PrefillSliceBinding,
			dst: GPUBuffer,
			dstOff: number,
			count: number,
			key: string,
		) => {
			const dstSlice: PrefillSliceBinding = { buffer: dst, offset: 0, size: convHistBytes };
			if (canVec4CopySlice(src, 0, dstSlice, dstOff, count)) {
				const count4 = count / 4;
				const u = this.getUniform(arena, `v4:${key}`, () => u32Ab([count4, 0, dstOff / 4, 0]));
				pass.setPipeline(this.copySliceVec4);
				pass.setBindGroup(0, this.bg(this.copySliceVec4, [[0, u], [1, src], [2, dstSlice]]));
				pass.dispatchWorkgroups(Math.ceil(count4 / 64));
				return;
			}
			const u = this.getUniform(arena, key, () => u32Ab([count, 0, dstOff, 0]));
			pass.setPipeline(this.copySlice);
			pass.setBindGroup(0, this.bg(this.copySlice, [[0, u], [1, src], [2, dstSlice]]));
			pass.dispatchWorkgroups(Math.ceil(count / 64));
		};

		const copyTapToCaller = (src: GPUBuffer, dst: GPUBuffer) => {
			const srcSlice: PrefillSliceBinding = { buffer: src, offset: 0, size: tapBytes };
			const dstSlice: PrefillSliceBinding = { buffer: dst, offset: 0, size: tapBytes };
			const count = T * H;
			if (canVec4CopySlice(srcSlice, 0, dstSlice, 0, count)) {
				const count4 = count / 4;
				const u = this.getUniform(arena, `v4:cpX:${T}`, () => u32Ab([count4, 0, 0, 0]));
				pass.setPipeline(this.copySliceVec4);
				pass.setBindGroup(0, this.bg(this.copySliceVec4, [[0, u], [1, srcSlice], [2, dstSlice]]));
				pass.dispatchWorkgroups(Math.ceil(count4 / 64));
				return;
			}
			const u = this.getUniform(arena, `cpX:${T}`, () => u32Ab([count, 0, 0, 0]));
			pass.setPipeline(this.copySlice);
			pass.setBindGroup(0, this.bg(this.copySlice, [[0, u], [1, srcSlice], [2, dstSlice]]));
			pass.dispatchWorkgroups(Math.ceil(count / 64));
		};

		const encodeMsgGate = (
			tag: string,
			layerIdx: number,
			numGates: number,
			sharedH: boolean,
			sharedNorm: boolean,
			mGateOffset: number,
			gainU32Offset: number,
			hIn: GPUBuffer,
			downBuf: GPUBuffer,
			fgBuf: GPUBuffer,
			normBf16Buf: GPUBuffer,
			normedOut: GPUBuffer,
			msgBuf: PrefillSliceBinding = arena.layerMessages!,
			msgTag = "cm",
		) => {
			const bf16R = host.bf16RoundMsgGate ? 1 : 0;
			if (rowOrder) {
				// Use decode reductions. Only the activation addresses advance with the row.
				const { down, mix, norm } = rowOrder;
				const parts = Math.ceil(H / 128);
				const key = `row:${tag}:${layerIdx}:${msgTag}`;
				const sh = sharedH ? 1 : 0;
				const sn = sharedNorm ? 1 : 0;
				const ud = this.getUniform(arena, `rd:${tag}:${sh}`, () =>
					u32Ab([numGates, H, R, sh, bf16R, mGateOffset * H, 0, epsU32]));
				const um = this.getUniform(arena, `ru:${tag}:${sh}`, () =>
					u32Ab([numGates, H, R, sh, mGateOffset * H, 0, gainU32Offset, parts]));
				const un = this.getUniform(arena, `rn:${tag}:${sn}`, () =>
					u32Ab([numGates, H, sn, parts, epsU32, 0, 0, 0]));
				pass.setPipeline(down);
				pass.setBindGroup(0, this.bgCached(arena, host, key + ":d", down, [
					[0, ud], [1, hIn], [2, msgBuf], [3, downBuf], [4, arena.msgZ!],
				]));
				pass.dispatchWorkgroups(Math.ceil(R / 4), numGates, T);
				// The row-wise down pass needs no pre-normalized vectors. Reuse that space for partial sums.
				pass.setPipeline(mix);
				pass.setBindGroup(0, this.bgCached(arena, host, key + ":u", mix, [
					[0, um], [1, arena.msgZ!], [2, hIn], [3, msgBuf], [4, fgBuf], [5, arena.msgMixed!], [6, arena.msgHm!],
				]));
				pass.dispatchWorkgroups(parts, numGates, T);
				pass.setPipeline(norm);
				pass.setBindGroup(0, this.bgCached(arena, host, key + ":n", norm, [
					[0, un], [1, arena.msgMixed!], [2, arena.msgHm!], [3, normBf16Buf], [4, normedOut],
				]));
				pass.dispatchWorkgroups(Math.ceil(H / 256), numGates, T);
				return;
			}
			const prepKey = `mp:${T}:${numGates}:${sharedH ? 1 : 0}:${mGateOffset}:${bf16R}`;
			const prepU = this.getUniform(arena, prepKey, () =>
				u32Ab([T, numGates, H, sharedH ? 1 : 0, mGateOffset, bf16R, epsU32, 0]),
			);
			const downKey = `md:${T}:${numGates}:${bf16R}`;
			const downU = this.getUniform(arena, downKey, () =>
				u32Ab([T, numGates, R, 2 * H, bf16R, 0, 0, 0]),
			);
			const upKey = `mup:${T}:${numGates}:${sharedH ? 1 : 0}:${sharedNorm ? 1 : 0}:${mGateOffset}:${gainU32Offset}`;
			const upU = this.getUniform(
				arena,
				upKey,
				() => u32Ab([T, numGates, H, R, sharedH ? 1 : 0, sharedNorm ? 1 : 0, mGateOffset, gainU32Offset, epsU32, 0, 0, 0]),
			);
			pass.setPipeline(this.msgPrep);
			pass.setBindGroup(
				0,
				this.bgCached(arena, host, `msgP:${msgTag}:${tag}:${prepKey}`, this.msgPrep, [
					[0, prepU],
					[1, hIn],
					[2, msgBuf],
					[3, arena.msgHm!],
				]),
			);
			pass.dispatchWorkgroups(numGates * 2, T);

			pass.setPipeline(this.msgDown);
			pass.setBindGroup(
				0,
				this.bgCached(arena, host, `msgD:${tag}:${layerIdx}:${downKey}`, this.msgDown, [
					[0, downU],
					[1, arena.msgHm!],
					[2, downBuf],
					[3, arena.msgZ!],
				]),
			);
			pass.dispatchWorkgroups(Math.ceil(R / 4), numGates, Math.ceil(T / 8));

			if (useSmallTFast && T <= 8 && R >= 2 && R <= 64 && (R & 1) === 0) {
				const useR64Sg32 = this.useSg32Aux && R === 64 && (gainU32Offset & 3) === 0;
				const { up: parPipe, postNorm: pnPipe } = this.ensureMsgUpParH(useR64Sg32);
				const parKey = `mupH:${T}:${numGates}:${sharedH ? 1 : 0}:${mGateOffset}:${gainU32Offset}`;
				const parU = this.getUniform(arena, parKey, () =>
					u32Ab([T, numGates, H, R, sharedH ? 1 : 0, mGateOffset, gainU32Offset, 0]),
				);
				const pnKey = `mpn:${T}:${numGates}:${sharedNorm ? 1 : 0}`;
				const pnU = this.getUniform(arena, pnKey, () => u32Ab([T, numGates, H, sharedNorm ? 1 : 0, epsU32, 0, 0, 0]));
				pass.setPipeline(parPipe);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, `msgUH:${useR64Sg32 ? "sg64" : "wg"}:${msgTag}:${tag}:${layerIdx}:${parKey}`, parPipe, [
						[0, parU],
						[1, arena.msgZ!],
						[2, hIn],
						[3, msgBuf],
						[4, fgBuf],
						[5, arena.msgMixed!],
					]),
				);
				pass.dispatchWorkgroups(Math.ceil(H / (useR64Sg32 ? 32 : 64)), numGates, Math.ceil(T / 8));

				pass.setPipeline(pnPipe);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, `msgPN:${msgTag}:${tag}:${layerIdx}:${pnKey}`, pnPipe, [
						[0, pnU],
						[1, arena.msgMixed!],
						[2, normBf16Buf],
						[3, normedOut],
					]),
				);
				pass.dispatchWorkgroups(numGates, T);
			} else {
				const upTileT = this.useSg32Aux ? selectMsgUpTileT(numGates, T) : 1;
				const upPipe =
					upTileT === 4 && this.msgUpPostNorm4
						? this.msgUpPostNorm4
						: upTileT === 2 && this.msgUpPostNorm2
							? this.msgUpPostNorm2
							: this.msgUpPostNorm;
				pass.setPipeline(upPipe);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, `msgU:${msgTag}:${tag}:${layerIdx}:${upKey}:${upTileT}`, upPipe, [
						[0, upU],
						[1, arena.msgZ!],
						[2, hIn],
						[3, msgBuf],
						[4, fgBuf],
						[5, normBf16Buf],
						[6, arena.msgMixed!],
						[7, normedOut],
					]),
				);
				pass.dispatchWorkgroups(numGates, Math.ceil(T / upTileT));
			}
		};

		const applyRowQ3 = (
			bgKey: string,
			weights: readonly GPUBuffer[],
			rows: number,
			cols: number,
			rowOffset: number,
			input: GPUBuffer | PrefillSliceBinding,
			output: GPUBuffer | PrefillSliceBinding,
		) => {
			const pipe = rowOrder!.q3;
			const tokenShape = `row_q3:${T}:${rows}:${cols}:${rowOffset}`;
			const u = this.getUniform(arena, tokenShape, () => q3aKRowParams(rows, cols, T, {
				xTokenStride: cols, yTokenStride: rows, rowOffset,
			}));
			pass.setPipeline(pipe);
			pass.setBindGroup(0, this.bgCached(arena, host, `${tokenShape}:${bgKey}`, pipe, [
				[0, u], [1, weights[0]!], [2, weights[1]!], [3, weights[2]!],
				[4, input], [5, output],
			]));
			pass.dispatchWorkgroups(...q3aKRowWorkgroups(rows, T, 4));
		};

		const encodeDenseGemm = (
			bgKey: string,
			uniform: GPUBuffer,
			weights: readonly GPUBuffer[],
			input: GPUBuffer | PrefillSliceBinding,
			output: GPUBuffer | PrefillSliceBinding,
			disp: Q4PrefillGemmDispatch,
			treeBgMap?: Map<string, GPUBindGroup>,
		) => {
			if (this.denseFormat === "q3a") {
				if (rowOrder) {
					const isWo = uniform === woU;
					if (!isWo && uniform !== dynU) throw new Error("unrecognized dense parameters");
					return applyRowQ3(bgKey, weights, isWo ? H : cfg.numKeyValueHeads * 4, isWo ? nQ : H, 0, input, output);
				}
				const q3aPipe = useSmallTF16ShX
					? q3SmallTF16GemmPipe!
					: useSmallTQ3A
						? smallTQ3ATile === 4
							? this.q3a!.smallTGemm4
							: smallTQ3ATile === 5
								? this.q3a!.smallTGemm5
								: this.q3a!.smallTGemm8
						: this.q3a!.gemm;
				pass.setPipeline(q3aPipe);
				const fullKey = useSmallTQ3A ? `${bgKey}:${smallTQ3ATag}` : bgKey;
				const entries: readonly (readonly [number, GPUBuffer | PrefillSliceBinding])[] = [
					[0, uniform],
					[1, weights[0]!],
					[2, weights[1]!],
					[3, weights[2]!],
					[4, input],
					[5, output],
				];
				pass.setBindGroup(
					0,
					treeBgMap ? this.bgTreeCached(treeBgMap, fullKey, q3aPipe, entries) : this.bgCached(arena, host, fullKey, q3aPipe, entries),
				);
			} else {
				const q4Pipe = useSmallTQ4 ? q4SmallTGemmPipe! : this.q4!.gemm;
				pass.setPipeline(q4Pipe);
				const fullKey = useSmallTQ4 ? `${bgKey}:${smallTQ3ATag}` : bgKey;
				const entries: readonly (readonly [number, GPUBuffer | PrefillSliceBinding])[] = [
					[0, uniform],
					[1, weights[0]!],
					[2, weights[1]!],
					[3, input],
					[4, output],
				];
				pass.setBindGroup(
					0,
					treeBgMap ? this.bgTreeCached(treeBgMap, fullKey, q4Pipe, entries) : this.bgCached(arena, host, fullKey, q4Pipe, entries),
				);
			}
			pass.dispatchWorkgroups(disp.wgX, disp.wgY);
		};

		const encodeFusedAttnGemm = (
			bgKey: string,
			uniform: GPUBuffer,
			weights: readonly GPUBuffer[],
			disp: Q4PrefillGemmDispatch,
			kvOut: GPUBuffer | PrefillSliceBinding = arena.kvStage,
			treeBgMap?: Map<string, GPUBindGroup>,
		) => {
			if (this.denseFormat === "q3a") {
				if (rowOrder) {
					const separate = uniform === fusedSepU;
					if (!separate && uniform !== fusedSharedU) throw new Error("unrecognized attention parameters");
					for (let i = 0; i < 6; i++) {
						const slot = separate && i < 2 ? i + 1 : 0;
						const rows = fusedLayout.rows[i]!;
						const src = { buffer: arena.qkvNormed, offset: T * H * slot * 4, size: T * H * 4 };
						const dest = { buffer: i < 2 ? arena.kvStage : arena.qgrs, offset: fusedOutOffs[i]! * 4, size: T * rows * 4 };
						applyRowQ3(`${bgKey}:${i}`, weights, rows, H, fusedLayout.starts[i]!, src, dest);
					}
					return;
				}
				const q3aFusedPipe = useSmallTF16ShX
					? q3SmallTF16FusedPipe!
					: useSmallTQ3A
						? smallTQ3ATile === 4
							? this.q3a!.smallTFusedAttn4
							: smallTQ3ATile === 5
								? this.q3a!.smallTFusedAttn5
								: this.q3a!.smallTFusedAttn8
						: this.q3a!.fusedAttnGemm;
				pass.setPipeline(q3aFusedPipe);
				const fullKey = useSmallTQ3A ? `${bgKey}:${smallTQ3ATag}` : bgKey;
				const entries: readonly (readonly [number, GPUBuffer | PrefillSliceBinding])[] = [
					[0, uniform],
					[1, weights[0]!],
					[2, weights[1]!],
					[3, weights[2]!],
					[4, arena.qkvNormed],
					[5, kvOut],
					[6, arena.qgrs],
				];
				pass.setBindGroup(
					0,
					treeBgMap ? this.bgTreeCached(treeBgMap, fullKey, q3aFusedPipe, entries) : this.bgCached(arena, host, fullKey, q3aFusedPipe, entries),
				);
			} else {
				const q4FusedPipe = useSmallTQ4 ? q4SmallTFusedPipe! : this.q4!.fusedAttnGemm;
				pass.setPipeline(q4FusedPipe);
				const fullKey = useSmallTQ4 ? `${bgKey}:${smallTQ3ATag}` : bgKey;
				const entries: readonly (readonly [number, GPUBuffer | PrefillSliceBinding])[] = [
					[0, uniform],
					[1, weights[0]!],
					[2, weights[1]!],
					[3, arena.qkvNormed],
					[4, kvOut],
					[5, arena.qgrs],
				];
				pass.setBindGroup(
					0,
					treeBgMap
						? this.bgTreeCached(treeBgMap, fullKey, q4FusedPipe, entries)
						: this.bgCached(arena, host, fullKey, q4FusedPipe, entries),
				);
			}
			pass.dispatchWorkgroups(disp.wgX, disp.wgY);
		};

		let numBlocks = 0;
		let numPreBlocks = 0;
		let prevPassIdx = 0;
		let localPrevPassCachedBlocks = 0;

		const encodeEmbed = (activePass: GPUComputePassEncoder) => {
			pass = activePass;
			if (treeRun) treeRun.uploadUniforms();
			// Finish GPU embed gather if Q4 or BF16 GPU embed is active, then embed_norm -> arena.xCur
			if (!speech && host.q4Embed && arena.embedIds) {
				const q4e = host.q4Embed;
				const q4eU = this.getUniform(arena, `q4e:${T}`, () => q4EmbedGatherParams(q4e.table, T));
				pass.setPipeline(q4e.pipe);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, `q4e:${T}`, q4e.pipe, [
						[0, q4eU],
						[1, arena.embedIds],
						[2, q4e.table.lo4],
						[3, q4e.table.meta],
						[4, arena.xTmp],
					]),
				);
				pass.dispatchWorkgroups(...q4EmbedGatherWorkgroups(H, T));
			} else if (!speech && host.embedWeight && this.bf16Embed && arena.embedIds) {
				const bf16U = this.getUniform(arena, `bf16e:${T}`, () => u32Ab([T, H, 0, 0]));
				pass.setPipeline(this.bf16Embed);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, `bf16e:${T}`, this.bf16Embed, [
						[0, bf16U],
						[1, arena.embedIds],
						[2, host.embedWeight],
						[3, arena.xTmp],
					]),
				);
				pass.dispatchWorkgroups(Math.ceil((H >> 1) / 64), T);
			}
			pass.setPipeline(norm);
			pass.setBindGroup(
				0,
				this.bgCached(arena, host, `${rowPrefix}embRms:${T}`, norm, [
					[0, rmsU],
					[1, arena.xTmp],
					[2, host.embedNormBf16],
					[3, arena.xCur],
				]),
			);
			pass.dispatchWorkgroups(T);
		};

		const encodeVisitPreMoe = (
			activePass: GPUComputePassEncoder,
			v: number,
			layerMsgOpts?: LayerMajorMsgPassOpts,
			skipLocalLoopPrep = false,
		) => {
			pass = activePass;
			const step = host.schedule[v]!;
			if (step.visit === cfg.loopStart) {
				if (!skipLocalLoopPrep && arena.preX) {
					copyFloats(arena.xCur, 0, arena.preX, 0, T * H, `cpX:${T}`, `cp:x2pre:${T}`);
				}
				numPreBlocks = numBlocks;
			}

			if (step.passIdx > prevPassIdx) {
				if (!layerMsgOpts) {
					const startBlock = numPreBlocks + 1;
					const cachedBlocks = Math.max(0, numBlocks - startBlock);
					localPrevPassCachedBlocks = cachedBlocks;
					for (let s = 0; s < cachedBlocks; s++) {
						copyFloats(
							arena.blocks,
							(startBlock + s) * T * H,
							arena.prevPassBlocks!,
							s * T * H,
							T * H,
							`cpPB:${T}:${startBlock + s}:${s}`,
							`cp:blk2pb:${T}:${startBlock + s}:${s}`,
						);
					}
					copyFloats(arena.xCur, 0, arena.prevPassFinalX!, 0, T * H, `cpX:${T}`, `cp:x2pfx:${T}`);
					copyFloats(arena.preX!, 0, arena.xCur, 0, T * H, `cpX:${T}`, `cp:pre2x:${T}`);
				}
				numBlocks = numPreBlocks;
				prevPassIdx = step.passIdx;
			}

			const tapOut = capturedTaps?.get(step.visit);
			if (tapOut) {
				copyTapToCaller(arena.xCur, tapOut);
			}

			const lw = host.layers[step.layerIdx]!;
			const vc = host.visitCaches[step.cacheIdx]!;
			const isMsgPass = step.loopOffset >= 0;

			const effectiveMsgOpts: LayerMajorMsgPassOpts | undefined =
				layerMsgOpts ??
				(isMsgPass
					? {
							prevPassBlocks: arena.prevPassBlocks!,
							prevPassFinalX: arena.prevPassFinalX!,
							prevPassCachedBlocks: localPrevPassCachedBlocks,
							srcBlockStride: 0,
							srcTokenOffset: 0,
							layerMessages: arena.layerMessages!,
						}
					: undefined);

			if (isMsgPass && effectiveMsgOpts) {
				const qOff = step.loopOffset * 4;
				const packedSrcLayout =
					((effectiveMsgOpts.srcTokenOffset << 16) | (effectiveMsgOpts.srcBlockStride & 0xffff)) >>> 0;
				const cpTag = layerMsgOpts ? "cpL" : "cpC";
				const cpKey = `${rowPrefix}${cpTag}:${T}:${effectiveMsgOpts.prevPassCachedBlocks}:${qOff}:${packedSrcLayout}`;
				const cpU = this.getUniform(arena, cpKey, () =>
					u32Ab([T, 0, effectiveMsgOpts.prevPassCachedBlocks, 4, H, epsU32, qOff, packedSrcLayout]),
				);
				pass.setPipeline(cross);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, cpKey, cross, [
						[0, cpU],
						[1, effectiveMsgOpts.prevPassBlocks],
						[2, effectiveMsgOpts.prevPassFinalX],
						[3, host.messageQueriesBuf],
						[4, effectiveMsgOpts.layerMessages],
					]),
				);
				pass.dispatchWorkgroups(4, T);
			}

			const msgBuf = effectiveMsgOpts?.layerMessages ?? arena.layerMessages!;
			const msgTag = layerMsgOpts ? "lm" : "cm";
			const attnMsgOffset = 0;
			const mlpMsgOffset = 3;

			// 1. Attention input (AttnRes + optional MessageGate + RMSNorm) -> arena.qkvNormed
			if (lw.attnQuery === null) {
				pass.setPipeline(norm);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, `${rowPrefix}vRms:${step.layerIdx}:${T}`, norm, [
						[0, rmsU],
						[1, arena.xCur],
						[2, lw.attnNormBf16!],
						[3, arena.qkvNormed],
					]),
				);
				pass.dispatchWorkgroups(T);
			} else {
				const S = numBlocks + 1;
				const Q = lw.isSliding ? 1 : 3;
				const applyNorm = !isMsgPass ? 1 : 0;
				const arKey = `ar:${T}:${S}:${Q}:${applyNorm}`;
				const arU = this.getUniform(arena, arKey, () =>
					u32Ab([T, S, Q, H, applyNorm, epsU32, 0, 0]),
				);
				pass.setPipeline(mix);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, `${rowPrefix}arA:${step.layerIdx}:${arKey}`, mix, [
						[0, arU],
						[1, arena.blocks],
						[2, arena.xCur],
						[3, lw.attnQuery],
						[4, applyNorm ? lw.attnNormF32Buf : arena.dummyNormF32],
						[5, applyNorm ? arena.qkvNormed : arena.qkvMixed],
					]),
				);
				pass.dispatchWorkgroups(speech ? 1 : Q, T);

				if (isMsgPass) {
					encodeMsgGate(
						"a",
						step.layerIdx,
						3,
						lw.isSliding,
						lw.isSliding,
						attnMsgOffset,
						(3 * H * R) >> 1,
						arena.qkvMixed,
						lw.ctrl3DownBuf!,
						lw.ctrl3FgBuf!,
						lw.ctrl3NormBf16Buf!,
						arena.qkvNormed,
						msgBuf,
						msgTag,
					);
				}
			}

			// 2. Q3A/Q4 6-way (sliding) or 8-way (global with kDyn/vDyn) Fused Attention GEMM -> kvStage [k, v] + qgrs [q, gate, r, sink (, kDyn, vDyn)]
			const separateQkv = !lw.isSliding || isMsgPass;
			const fusedW = host.fusedAttnWeightsOf(lw)!;
			const useFusedDyn =
				!speech &&
				!lw.isSliding &&
				fusedDynSepDisp !== null &&
				fusedDynSepU !== null &&
				minFusedDynPlaneBytes !== null &&
				minFusedDynPlaneBytes.every((minBytes, i) => (fusedW[i]?.size ?? 0) >= minBytes);
			const treeKvPairSlice: PrefillSliceBinding | undefined =
				treeRun && treeRun.directKvStage
					? {
							buffer: treeRun.treeCtx.kvStage,
							offset: v * treeRun.layout.kvPairStrideBytes,
							size: treeRun.layout.kvPairStrideBytes,
						}
					: undefined;
			encodeFusedAttnGemm(
				treeKvPairSlice
					? `fused:t:${v}:${step.layerIdx}:${T}:${separateQkv ? 1 : 0}:${useFusedDyn ? 1 : 0}`
					: `fused:${step.layerIdx}:${T}:${separateQkv ? 1 : 0}:${useFusedDyn ? 1 : 0}`,
				useFusedDyn ? fusedDynSepU! : separateQkv ? fusedSepU : fusedSharedU,
				fusedW,
				useFusedDyn ? fusedDynSepDisp! : separateQkv ? fusedSepDisp : fusedSharedDisp,
				treeKvPairSlice ?? arena.kvStage,
				treeKvPairSlice ? treeRun!.bgMap : undefined,
			);

			// 3. K & V short convolutions (static for sliding, dynamic for global) -> kConvOut, vConvOut + update vc.k/vConvState
			const kvConvWgX = Math.ceil(nKV / 64);
			if (treeRun) {
				const tr = treeRun;
				const kvBase = v * tr.layout.kvPairStrideBytes;
				const kDst: PrefillSliceBinding = {
					buffer: tr.treeCtx.kvStage,
					offset: kvBase,
					size: tr.layout.kvStageSliceBytes,
				};
				const vDst: PrefillSliceBinding = {
					buffer: tr.treeCtx.kvStage,
					offset: kvBase + tr.layout.kvVOffBytes,
					size: tr.layout.kvStageSliceBytes,
				};
				const kIn = tr.directKvStage ? kDst : arena.kStageSlice;
				const vIn = tr.directKvStage ? vDst : arena.vStageSlice;
				if (lw.isSliding) {
					if (tr.treeSconvKvPairU) {
						const kvInPair: PrefillSliceBinding = tr.directKvStage
							? {
									buffer: tr.treeCtx.kvStage,
									offset: kvBase,
									size: tr.layout.kvVOffBytes + tr.layout.kvStageSliceBytes,
								}
							: tr.kvArenaPairSlice!;
						pass.setPipeline(tr.treePipes.sconvStaticKvPairFwd);
						pass.setBindGroup(
							0,
							this.bgTreeCached(
								tr.bgMap,
								`tScKVP:${v}:${T}:${tr.directKvStage ? 1 : 0}`,
								tr.treePipes.sconvStaticKvPairFwd,
								[
									[0, tr.treeSconvKvPairU],
									[1, kvInPair],
									[2, lw.kSconvStatic!],
									[3, vc.kConvState],
									[4, lw.vSconvStatic!],
									[5, vc.vConvState],
									[6, tr.treeCtx.metaBuf],
									[7, tr.kvConvTotalSlice],
								],
							),
						);
						pass.dispatchWorkgroups(kvConvWgX, T, 2);
					} else {
						pass.setPipeline(tr.treePipes.sconvStaticFwd);
						pass.setBindGroup(
							0,
							this.bgTreeCached(tr.bgMap, `tScK:${v}:${T}:${tr.directKvStage ? 1 : 0}`, tr.treePipes.sconvStaticFwd, [
								[0, tr.treeSconvKvU],
								[1, kIn],
								[2, lw.kSconvStatic!],
								[3, vc.kConvState],
								[4, tr.treeCtx.metaBuf],
								[5, tr.kvConvKSlice],
							]),
						);
						pass.dispatchWorkgroups(kvConvWgX, T);
						pass.setBindGroup(
							0,
							this.bgTreeCached(tr.bgMap, `tScV:${v}:${T}:${tr.directKvStage ? 1 : 0}`, tr.treePipes.sconvStaticFwd, [
								[0, tr.treeSconvKvU],
								[1, vIn],
								[2, lw.vSconvStatic!],
								[3, vc.vConvState],
								[4, tr.treeCtx.metaBuf],
								[5, tr.kvConvVSlice],
							]),
						);
						pass.dispatchWorkgroups(kvConvWgX, T);
					}
				} else {
					const kDynSrc: GPUBuffer | PrefillSliceBinding = useFusedDyn ? arena.kDynFusedSlice! : arena.kDynBuf;
					const vDynSrc: GPUBuffer | PrefillSliceBinding = useFusedDyn ? arena.vDynFusedSlice! : arena.vDynBuf;
					if (!useFusedDyn) {
						const kInSlice: PrefillSliceBinding = { buffer: arena.qkvNormed, offset: T * H * 4, size: arena.capT * H * 4 };
						const vInSlice: PrefillSliceBinding = { buffer: arena.qkvNormed, offset: 2 * T * H * 4, size: arena.capT * H * 4 };
						encodeDenseGemm(`kDyn:${step.layerIdx}:${T}`, dynU, host.quantizedWeightsOf(lw.kDynProj!)!, kInSlice, arena.kDynBuf, dynDisp);
						encodeDenseGemm(`vDyn:${step.layerIdx}:${T}`, dynU, host.quantizedWeightsOf(lw.vDynProj!)!, vInSlice, arena.vDynBuf, dynDisp);
					}
					pass.setPipeline(tr.treePipes.sconvDynamicFwd);
					pass.setBindGroup(
						0,
						this.bgTreeCached(tr.bgMap, `tDscK:${v}:${T}:${tr.directKvStage ? 1 : 0}:${useFusedDyn ? 1 : 0}`, tr.treePipes.sconvDynamicFwd, [
							[0, tr.treeSconvKvU],
							[1, kIn],
							[2, lw.kDynStaticW!],
							[3, kDynSrc],
							[4, vc.kConvState],
							[5, tr.treeCtx.metaBuf],
							[6, tr.kvConvKSlice],
						]),
					);
					pass.dispatchWorkgroups(kvConvWgX, T);
					pass.setBindGroup(
						0,
						this.bgTreeCached(tr.bgMap, `tDscV:${v}:${T}:${tr.directKvStage ? 1 : 0}:${useFusedDyn ? 1 : 0}`, tr.treePipes.sconvDynamicFwd, [
							[0, tr.treeSconvKvU],
							[1, vIn],
							[2, lw.vDynStaticW!],
							[3, vDynSrc],
							[4, vc.vConvState],
							[5, tr.treeCtx.metaBuf],
							[6, tr.kvConvVSlice],
						]),
					);
					pass.dispatchWorkgroups(kvConvWgX, T);
				}
				if (!tr.directKvStage) {
					copyFloatsToTree(tr.bgMap, arena.kStageSlice, kDst, T * nKV, `cpTSk:${T}`, `tCpK:${v}:${T}`);
					copyFloatsToTree(tr.bgMap, arena.vStageSlice, vDst, T * nKV, `cpTSk:${T}`, `tCpV:${v}:${T}`);
				}
			} else if (lw.isSliding) {
				pass.setPipeline(this.staticSconv);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, `scK:${step.layerIdx}:${step.cacheIdx}:${T}`, this.staticSconv, [
						[0, sconvKVU],
						[1, arena.kStageSlice],
						[2, lw.kSconvStatic!],
						[3, vc.kConvState],
						[4, arena.stateTmpKV],
						[5, arena.kConvOut],
					]),
				);
				pass.dispatchWorkgroups(kvConvWgX, convWgY);
				copyFloats(arena.stateTmpKV, 0, vc.kConvState, 0, 3 * nKV, "cpStKV", `cpStK:${step.cacheIdx}`);
				if (convHistory) {
					copyFloatsToCaller(arena.kStageSlice, convHistory, v * convHistVisitFloats, T * nKV, `cpCH:${v}:k:${T}`);
				}

				pass.setPipeline(this.staticSconv);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, `scV:${step.layerIdx}:${step.cacheIdx}:${T}`, this.staticSconv, [
						[0, sconvKVU],
						[1, arena.vStageSlice],
						[2, lw.vSconvStatic!],
						[3, vc.vConvState],
						[4, arena.stateTmpKV],
						[5, arena.vConvOut],
					]),
				);
				pass.dispatchWorkgroups(kvConvWgX, convWgY);
				copyFloats(arena.stateTmpKV, 0, vc.vConvState, 0, 3 * nKV, "cpStKV", `cpStV:${step.cacheIdx}`);
				if (convHistory) {
					copyFloatsToCaller(arena.vStageSlice, convHistory, v * convHistVisitFloats + T * nKV, T * nKV, `cpCH:${v}:v:${T}`);
				}
			} else {
				const kDynSrc: GPUBuffer | PrefillSliceBinding = useFusedDyn ? arena.kDynFusedSlice! : arena.kDynBuf;
				const vDynSrc: GPUBuffer | PrefillSliceBinding = useFusedDyn ? arena.vDynFusedSlice! : arena.vDynBuf;
				if (!useFusedDyn) {
					const kInSlice: PrefillSliceBinding = { buffer: arena.qkvNormed, offset: T * H * 4, size: arena.capT * H * 4 };
					const vInSlice: PrefillSliceBinding = { buffer: arena.qkvNormed, offset: 2 * T * H * 4, size: arena.capT * H * 4 };
					const kDynW = host.quantizedWeightsOf(lw.kDynProj!)!;
					const vDynW = host.quantizedWeightsOf(lw.vDynProj!)!;

					encodeDenseGemm(`kDyn:${step.layerIdx}:${T}`, dynU, kDynW, kInSlice, arena.kDynBuf, dynDisp);
					encodeDenseGemm(`vDyn:${step.layerIdx}:${T}`, dynU, vDynW, vInSlice, arena.vDynBuf, dynDisp);
				}

				const dynPipe = rowOrder?.dynamic ?? this.dynamicSconv;
				pass.setPipeline(dynPipe);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, `${rowPrefix}dscK:${step.layerIdx}:${step.cacheIdx}:${T}:${useFusedDyn ? 1 : 0}`, dynPipe, [
						[0, sconvKVU],
						[1, arena.kStageSlice],
						[2, lw.kDynStaticW!],
						[3, kDynSrc],
						[4, vc.kConvState],
						[5, arena.stateTmpKV],
						[6, arena.kConvOut],
					]),
				);
				pass.dispatchWorkgroups(kvConvWgX, rowOrder ? T : convWgY);
				copyFloats(arena.stateTmpKV, 0, vc.kConvState, 0, 3 * nKV, "cpStKV", `cpStK:${step.cacheIdx}`);
				if (convHistory) {
					copyFloatsToCaller(arena.kStageSlice, convHistory, v * convHistVisitFloats, T * nKV, `cpCH:${v}:k:${T}`);
				}

				pass.setPipeline(dynPipe);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, `${rowPrefix}dscV:${step.layerIdx}:${step.cacheIdx}:${T}:${useFusedDyn ? 1 : 0}`, dynPipe, [
						[0, sconvKVU],
						[1, arena.vStageSlice],
						[2, lw.vDynStaticW!],
						[3, vDynSrc],
						[4, vc.vConvState],
						[5, arena.stateTmpKV],
						[6, arena.vConvOut],
					]),
				);
				pass.dispatchWorkgroups(kvConvWgX, rowOrder ? T : convWgY);
				copyFloats(arena.stateTmpKV, 0, vc.vConvState, 0, 3 * nKV, "cpStKV", `cpStV:${step.cacheIdx}`);
				if (convHistory) {
					copyFloatsToCaller(arena.vStageSlice, convHistory, v * convHistVisitFloats + T * nKV, T * nKV, `cpCH:${v}:v:${T}`);
				}
			}

			// 4. Pack [Q, K, V, R] -> KV35 Hadamard Prep + BQ=32 FlashAttention-2 (all 48 visits!)
			if (!treeRun) {
				pass.setPipeline(this.packKv35Prep);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, `packKv:${T}`, this.packKv35Prep, [
						[0, packKv35U],
						[1, arena.qProjSlice],
						[2, arena.kConvOut],
						[3, arena.vConvOut],
						[4, arena.rProjSlice],
						[5, arena.prepIn],
					]),
				);
				pass.dispatchWorkgroups(Math.ceil((inStride >> 2) / 128), T);
			}

			const prepRows = 2 * cfg.numAttentionHeads + cfg.numKeyValueHeads;
			if (treeRun) {
				const tr = treeRun;
				const pipes = tr.kv35TreePipes;
				const prepU = lw.isSliding ? tr.treeCtx.prepSlideU : tr.treeCtx.prepGlobU;
				const attnU = lw.isSliding ? tr.treeCtx.attnSlideU : tr.treeCtx.attnGlobU;
				const span = lw.isSliding ? tr.slideSpan! : tr.globalSpan!;
				const stData: PrefillSliceBinding = {
					buffer: tr.treeCtx.kv35StagedData,
					offset: v * tr.layout.kv35DataStrideBytes,
					size: tr.layout.kv35DataSliceBytes,
				};
				const stMeta: PrefillSliceBinding = {
					buffer: tr.treeCtx.kv35StagedMeta,
					offset: v * tr.layout.kv35MetaStrideBytes,
					size: tr.layout.kv35MetaSliceBytes,
				};

				pass.setPipeline(pipes.prepSplit);
				pass.setBindGroup(
					0,
					this.bgTreeCached(tr.bgMap, `tKvPS:${v}:${T}`, pipes.prepSplit, [
						[0, prepU],
						[1, arena.qgrs],
						[2, tr.kvConvTotalSlice],
						[3, lw.prepScalesBuf],
						[4, arena.qPrepped],
						[5, arena.rPrepped],
						[6, stData],
						[7, stMeta],
						[8, tr.treeCtx.metaBuf],
					]),
				);
				pass.dispatchWorkgroups(prepRows, T);
				vc.packDispatches++;

				if (span.commitChunks > 0) {
					const partZ = tr.useShared && T >= 6 ? 2 : 1;
					const perGroup = tr.useShared ? Math.ceil(T / partZ) : T;
					const cPipe = tr.useShared ? pipes.sharedCommittedPartials![perGroup - 1]! : pipes.committedPartial;
					pass.setPipeline(cPipe);
					pass.setBindGroup(
						0,
						this.bgTreeCached(tr.bgMap, `tKvC:${v}:${tr.useShared ? perGroup : 0}`, cPipe, [
							[0, attnU],
							[1, arena.qPrepped],
							[2, vc.slotA],
							[3, vc.slotB],
							[4, tr.treeCtx.pm],
							[5, tr.treeCtx.pl],
							[6, tr.treeCtx.po],
							[7, arena.rPrepped],
							[8, lw.relTableBuf],
							[9, tr.treeCtx.metaBuf],
						]),
					);
					pass.dispatchWorkgroups(cfg.numKeyValueHeads, span.commitChunks, tr.useShared ? partZ : T);
				}

				pass.setPipeline(pipes.stagedPartial);
				pass.setBindGroup(
					0,
					this.bgTreeCached(tr.bgMap, `tKvS:${v}`, pipes.stagedPartial, [
						[0, attnU],
						[1, arena.qPrepped],
						[2, stData],
						[3, stMeta],
						[4, tr.treeCtx.pm],
						[5, tr.treeCtx.pl],
						[6, tr.treeCtx.po],
						[7, arena.rPrepped],
						[8, lw.relTableBuf],
						[9, tr.treeCtx.metaBuf],
					]),
				);
				pass.dispatchWorkgroups(cfg.numAttentionHeads, T);

				const combPipe = tr.useShared ? pipes.parallelCombine! : pipes.combine;
				pass.setPipeline(combPipe);
				pass.setBindGroup(
					0,
					this.bgTreeCached(tr.bgMap, `tKvComb:${lw.isSliding ? 1 : 0}`, combPipe, [
						[0, attnU],
						[1, tr.treeCtx.pm],
						[2, tr.treeCtx.pl],
						[3, tr.treeCtx.po],
						[4, arena.attnOut],
						[5, arena.sinkProjSlice],
						[6, arena.gateProjSlice],
						[7, tr.treeCtx.metaBuf],
					]),
				);
				pass.dispatchWorkgroups(cfg.numAttentionHeads, T);
				vc.sdpaDispatches++;
			} else if (lw.isSliding) {
				const slideKvData = slideDirect ? vc.slotA : arena.slideKv35Data!;
				const slideKvMeta = slideDirect ? vc.slotB : arena.slideKv35Meta!;
				if (slideCopyInU) {
					pass.setPipeline(this.copyKv35Slots);
					pass.setBindGroup(
						0,
						this.bg(this.copyKv35Slots, [
							[0, slideCopyInU],
							[1, vc.slotA],
							[2, vc.slotB],
							[3, arena.slideKv35Data!],
							[4, arena.slideKv35Meta!],
						]),
					);
					pass.dispatchWorkgroups(histLen, cfg.numKeyValueHeads);
				}

				for (const ps of prepSlices) {
					pass.setPipeline(this.kv35Multi.prep);
					pass.setBindGroup(
						0,
						this.bg(this.kv35Multi.prep, [
							[0, ps.slideU!],
							[1, ps.prepIn],
							[2, lw.prepScalesBuf],
							[3, ps.qPrepped],
							[4, ps.rPrepped],
							[5, slideKvData],
							[6, slideKvMeta],
						]),
					);
					pass.dispatchWorkgroups(prepRows, ps.subT);
					vc.packDispatches++;
				}

				if (slideKvMulti) {
					pass.setPipeline(slideKvMulti.partPipe);
					pass.setBindGroup(
						0,
						this.bg(slideKvMulti.partPipe, [
							[0, slideKvMulti.u],
							[1, arena.qPrepped],
							[2, slideKvData],
							[3, slideKvMeta],
							[4, slideKvMulti.scratch.pm],
							[5, slideKvMulti.scratch.pl],
							[6, slideKvMulti.scratch.po],
							[7, arena.rPrepped],
							[8, lw.relTableBuf],
						]),
					);
					pass.dispatchWorkgroups(cfg.numKeyValueHeads, slideKvMulti.maxChunks, slideKvMulti.partZ);
					pass.setPipeline(slideKvMulti.combPipe);
					pass.setBindGroup(
						0,
						this.bg(slideKvMulti.combPipe, [
							[0, slideKvMulti.u],
							[4, slideKvMulti.scratch.pm],
							[5, slideKvMulti.scratch.pl],
							[6, slideKvMulti.scratch.po],
							[7, arena.attnOut],
							[8, arena.sinkProjSlice],
							[9, arena.gateProjSlice],
						]),
					);
					pass.dispatchWorkgroups(cfg.numAttentionHeads, T, 1);
				} else {
					pass.setPipeline(this.kv35Fa2.attention);
					pass.setBindGroup(
						0,
						this.bg(this.kv35Fa2.attention, [
							[0, slideFa2U!],
							[1, arena.qPrepped],
							[2, slideKvData],
							[3, slideKvMeta],
							[4, arena.rPrepped],
							[5, lw.relTableBuf],
							[6, arena.sinkProjSlice],
							[7, arena.gateProjSlice],
							[8, arena.attnOut],
						]),
					);
					pass.dispatchWorkgroups(slideFa2Disp!.wgX, slideFa2Disp!.wgY);
				}
				vc.sdpaDispatches++;

				if (slideCopyOutU) {
					pass.setPipeline(this.copyKv35Slots);
					pass.setBindGroup(
						0,
						this.bg(this.copyKv35Slots, [
							[0, slideCopyOutU],
							[1, arena.slideKv35Data!],
							[2, arena.slideKv35Meta!],
							[3, vc.slotA],
							[4, vc.slotB],
						]),
					);
					pass.dispatchWorkgroups(keepCount, cfg.numKeyValueHeads);
				}
			} else {
				for (const ps of prepSlices) {
					pass.setPipeline(this.kv35Multi.prep);
					pass.setBindGroup(
						0,
						this.bg(this.kv35Multi.prep, [
							[0, ps.globalU],
							[1, ps.prepIn],
							[2, lw.prepScalesBuf],
							[3, ps.qPrepped],
							[4, ps.rPrepped],
							[5, vc.slotA],
							[6, vc.slotB],
						]),
					);
					pass.dispatchWorkgroups(prepRows, ps.subT);
					vc.packDispatches++;
				}

				if (globalKvMulti) {
					pass.setPipeline(globalKvMulti.partPipe);
					pass.setBindGroup(
						0,
						this.bg(globalKvMulti.partPipe, [
							[0, globalKvMulti.u],
							[1, arena.qPrepped],
							[2, vc.slotA],
							[3, vc.slotB],
							[4, globalKvMulti.scratch.pm],
							[5, globalKvMulti.scratch.pl],
							[6, globalKvMulti.scratch.po],
							[7, arena.rPrepped],
							[8, lw.relTableBuf],
						]),
					);
					pass.dispatchWorkgroups(cfg.numKeyValueHeads, globalKvMulti.maxChunks, globalKvMulti.partZ);
					pass.setPipeline(globalKvMulti.combPipe);
					pass.setBindGroup(
						0,
						this.bg(globalKvMulti.combPipe, [
							[0, globalKvMulti.u],
							[4, globalKvMulti.scratch.pm],
							[5, globalKvMulti.scratch.pl],
							[6, globalKvMulti.scratch.po],
							[7, arena.attnOut],
							[8, arena.sinkProjSlice],
							[9, arena.gateProjSlice],
						]),
					);
					pass.dispatchWorkgroups(cfg.numAttentionHeads, T, 1);
				} else {
					pass.setPipeline(this.kv35Fa2.attention);
					pass.setBindGroup(
						0,
						this.bg(this.kv35Fa2.attention, [
							[0, globalFa2U],
							[1, arena.qPrepped],
							[2, vc.slotA],
							[3, vc.slotB],
							[4, arena.rPrepped],
							[5, lw.relTableBuf],
							[6, arena.sinkProjSlice],
							[7, arena.gateProjSlice],
							[8, arena.attnOut],
						]),
					);
					pass.dispatchWorkgroups(globalFa2Disp.wgX, globalFa2Disp.wgY);
				}
				vc.sdpaDispatches++;
			}

			// 5. Q3A/Q4 Wo projection + post-attention static short-conv + residual/boundary update
			const woW = host.quantizedWeightsOf(lw.wo)!;
			if (treeRun) {
				const tr = treeRun;
				const aDst: PrefillSliceBinding = {
					buffer: tr.treeCtx.attnStage,
					offset: v * tr.layout.hStageStrideBytes,
					size: tr.layout.hStageSliceBytes,
				};
				encodeDenseGemm(`wo:t:${v}:${step.layerIdx}:${T}`, woU, woW, arena.attnOut, aDst, woDisp, tr.bgMap);
				if (step.isBoundary) {
					copyFloats(arena.xCur, 0, arena.blocks, numBlocks * T * H, T * H, `cpBlk:${T}:${numBlocks}`, `cp:x2blk:${T}:${numBlocks}`);
					numBlocks++;
					pass.setPipeline(tr.treePipes.sconvStaticFwd);
					pass.setBindGroup(
						0,
						this.bgTreeCached(tr.bgMap, `tScAB:${v}:${T}`, tr.treePipes.sconvStaticFwd, [
							[0, tr.treeSconvHU],
							[1, aDst],
							[2, lw.attnSconv],
							[3, vc.attnConvState],
							[4, tr.treeCtx.metaBuf],
							[5, arena.xTmp],
						]),
					);
					pass.dispatchWorkgroups(Math.ceil(H / 64), T);
				} else {
					pass.setPipeline(tr.treePipes.sconvStaticFwdAdd);
					pass.setBindGroup(
						0,
						this.bgTreeCached(tr.bgMap, `tScAA:${v}:${T}`, tr.treePipes.sconvStaticFwdAdd, [
							[0, tr.treeSconvHU],
							[1, aDst],
							[2, lw.attnSconv],
							[3, vc.attnConvState],
							[4, arena.xCur],
							[5, tr.treeCtx.metaBuf],
							[6, arena.xTmp],
						]),
					);
					pass.dispatchWorkgroups(Math.ceil(H / 64), T);
				}
			} else {
				encodeDenseGemm(`wo:${step.layerIdx}:${T}`, woU, woW, arena.attnOut, arena.oProj, woDisp);
				pass.setPipeline(this.staticSconv);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, `scA:${step.layerIdx}:${step.cacheIdx}:${T}`, this.staticSconv, [
						[0, sconvHU],
						[1, arena.oProj],
						[2, lw.attnSconv],
						[3, vc.attnConvState],
						[4, arena.stateTmpH],
						[5, arena.convOutH],
					]),
				);
				pass.dispatchWorkgroups(Math.ceil(H / 64), convWgY);
				copyFloats(arena.stateTmpH, 0, vc.attnConvState, 0, 3 * H, "cpStH", `cpStA:${step.cacheIdx}`);
				if (convHistory) {
					copyFloatsToCaller(arena.oProj, convHistory, v * convHistVisitFloats + 2 * T * nKV, T * H, `cpCH:${v}:a:${T}`);
				}

				if (step.isBoundary) {
					if (rowOrder) {
						pass.setPipeline(rowOrder.boundary);
						pass.setBindGroup(0, this.bgCached(arena, host, `nb:${T}:${numBlocks}`, rowOrder.boundary, [
							[0, rmsU], [1, arena.xCur], [2, { buffer: arena.blocks, offset: numBlocks * T * H * 4, size: T * H * 4 }],
						]));
						pass.dispatchWorkgroups(T);
					} else {
						copyFloats(arena.xCur, 0, arena.blocks, numBlocks * T * H, T * H, `cpBlk:${T}:${numBlocks}`, `cp:x2blk:${T}:${numBlocks}`);
					}
					numBlocks++;
					copyFloats(arena.convOutH, 0, arena.xCur, 0, T * H, `cpX:${T}`, `cp:conv2x:${T}`);
				} else {
					pass.setPipeline(this.addInplace);
					pass.setBindGroup(
						0,
						this.bgCached(arena, host, `addH:${T}`, this.addInplace, [
							[0, addHVec4U],
							[1, arena.xCur],
							[2, arena.convOutH],
						]),
					);
					pass.dispatchWorkgroups(Math.ceil(((T * H) >> 2) / 128));
				}
			}

			// 6. MLP input (AttnRes + optional MessageGate + RMSNorm) -> arena.mlpIn
			const mlpS = numBlocks + 1;
			const mlpApplyNorm = !isMsgPass ? 1 : 0;
			const mlpArKey = `ar:${T}:${mlpS}:1:${mlpApplyNorm}`;
			const mlpArU = this.getUniform(arena, mlpArKey, () =>
				u32Ab([T, mlpS, 1, H, mlpApplyNorm, epsU32, 0, 0]),
			);
			pass.setPipeline(mix);
			pass.setBindGroup(
				0,
				this.bgCached(arena, host, `${rowPrefix}arM:${step.layerIdx}:${mlpArKey}${treeRun ? ":t" : ""}`, mix, [
					[0, mlpArU],
					[1, arena.blocks],
					[2, treeRun ? arena.xTmp : arena.xCur],
					[3, lw.mlpQuery],
					[4, mlpApplyNorm ? lw.mlpNormF32Buf : arena.dummyNormF32],
					[5, mlpApplyNorm ? arena.mlpIn : arena.mlpMixed],
				]),
			);
			pass.dispatchWorkgroups(1, T);

			if (isMsgPass) {
				encodeMsgGate(
					"m",
					step.layerIdx,
					1,
					true,
					true,
					mlpMsgOffset,
					(H * R) >> 1,
					arena.mlpMixed,
					lw.ctrlMlpDownBuf!,
					lw.ctrlMlpFgBuf!,
					lw.ctrlMlpNormBf16Buf!,
					arena.mlpIn,
					msgBuf,
					msgTag,
				);
			}

			// 7. BF16 Router Logits + Sigmoid+Bias TopK
			pass.setPipeline(routePipe);
			pass.setBindGroup(
				0,
				this.bgCached(arena, host, `${rowPrefix}rLog:${step.layerIdx}:${T}`, routePipe, [
					[0, routerLogitsU],
					[1, arena.mlpIn],
					[2, lw.gateWeight],
					[3, arena.routerLogits],
				]),
			);
			pass.dispatchWorkgroups(Math.ceil(E / 4), speech ? T : Math.ceil(T / 8));

			pass.setPipeline(this.routerTopK);
			pass.setBindGroup(
				0,
				this.bgCached(arena, host, `rTopK:${step.layerIdx}:${T}`, this.routerTopK, [
					[0, routerTopKU],
					[1, arena.routerLogits],
					[2, lw.gateBias],
					[3, arena.routerIds],
					[4, arena.routerWts],
				]),
			);
			pass.dispatchWorkgroups(T);
		};

		const encodeVisitReduce = (
			activePass: GPUComputePassEncoder,
			lw: PrefillLayerView,
			addResidual = false,
			visitIdx?: number,
		) => {
			pass = activePass;
			const reduceU = addResidual
				? this.getUniform(arena, `moeRedAdd:${T}`, () => {
						const u = reduceTokensUniform(T, H, topK, true);
						return u.slice().buffer;
					})
				: moeReduceU;
			const reduceKey = addResidual ? "moeRedAdd" : "moeRed";
			const useTreeOut = treeRun !== null && visitIdx !== undefined;
			const outDst: GPUBuffer | PrefillSliceBinding = useTreeOut
				? {
						buffer: treeRun.treeCtx.mlpStage,
						offset: visitIdx * treeRun.layout.hStageStrideBytes,
						size: treeRun.layout.hStageSliceBytes,
					}
				: arena.moeOut;
			if (((lw.q25W13 && lw.q25W2) || (lw.cptcW13 && lw.cptcW2) || lw.trellis) && this.q25KStep) {
				pass.setPipeline(this.q25KStep.reduceTokens);
				const entries: readonly (readonly [number, GPUBuffer | PrefillSliceBinding])[] = [
					[0, reduceU],
					[1, arena.moePair],
					[2, outDst],
				];
				pass.setBindGroup(
					0,
					useTreeOut
						? this.bgTreeCached(treeRun.bgMap, `${reduceKey}:q25:${T}:${visitIdx}`, this.q25KStep.reduceTokens, entries)
						: this.bgCached(arena, host, `${reduceKey}:q25:${T}`, this.q25KStep.reduceTokens, entries),
				);
				pass.dispatchWorkgroups(Math.ceil(H / 64), T);
			} else if (lw.q3W13 && lw.q3W2 && this.q3KStep) {
				pass.setPipeline(this.q3KStep.reduceTokens);
				const entries: readonly (readonly [number, GPUBuffer | PrefillSliceBinding])[] = [
					[0, reduceU],
					[1, arena.moePair],
					[2, outDst],
				];
				pass.setBindGroup(
					0,
					useTreeOut
						? this.bgTreeCached(treeRun.bgMap, `${reduceKey}:q3:${T}:${visitIdx}`, this.q3KStep.reduceTokens, entries)
						: this.bgCached(arena, host, `${reduceKey}:q3:${T}`, this.q3KStep.reduceTokens, entries),
				);
				pass.dispatchWorkgroups(Math.ceil(H / 64), T);
			} else {
				throw new Error("Batched prefill requires Q2.5_G64, Q3_G64, or CPTC expert weights on every layer");
			}
		};

		const encodeVisitMoe = (
			activePass: GPUComputePassEncoder,
			layerIdx: number,
			lw: PrefillLayerView,
			runReduce: boolean,
			mapped?: Uint32Array,
			offset = 0,
			visitIdx?: number,
		) => {
			pass = activePass;
			if (rowOrder) {
				const { gateDispatch, downDispatch, pairGate, pairDown } = rowOrder;
				const w13 = rowOrder.cptc ? lw.cptcW13 : lw.q25W13;
				const w2 = rowOrder.cptc ? lw.cptcW2 : lw.q25W2;
				const lut = rowOrder.cptc && host.cptcLut4096Buf;
				if (!mapped || offset || !pairGateU || !pairDownU || !w13 || !w2 || (rowOrder.cptc && !lut) || mapped.length !== T * topK) {
					throw new Error("Missing speech prefill route mapping");
				}
				// Match the exact order of the per-token slots, allowing holes for other cache waves.
				const list = new Uint32Array(T * topK);
				let pairs = 0;
				for (let j = 0; j < T * topK; j++) {
					const slot = mapped[j]!;
					if (slot === BOUNDED_PREFILL_SKIP_SENTINEL) continue;
					if (slot >= E) throw new RangeError("Invalid speech expert slot");
					list[pairs++] = (j << 8) | slot;
				}
				if (!pairs) throw new Error("Empty speech expert wave");
				this.device.queue.writeBuffer(arena.routerIds, 0, list, 0, pairs);
				pass.setPipeline(pairGate);
				pass.setBindGroup(0, this.bgCached(arena, host, `pairGu:${layerIdx}:${T}`, pairGate, [
					[0, w13.packed], [1, w13.scales], [2, arena.mlpIn], [3, arena.moeMid],
					[4, pairGateU], [5, arena.routerIds], ...(lut ? [[6, lut] as const] : []),
				]));
				pass.dispatchWorkgroups(gateDispatch.wgX, pairs);
				pass.setPipeline(pairDown);
				pass.setBindGroup(0, this.bgCached(arena, host, `pairDn:${layerIdx}:${T}`, pairDown, [
					[0, w2.packed], [1, w2.scales], [2, arena.moeMid], [3, arena.moePair],
					[4, pairDownU], [5, arena.routerIds], [6, arena.routerWts], ...(lut ? [[7, lut] as const] : []),
				]));
				pass.dispatchWorkgroups(downDispatch.wgX, pairs);
				if (runReduce) encodeVisitReduce(pass, lw);
				return;
			}
			// 8. Batched K-Step MoE: 0-ULP 2D f16 BK=64 TILE_M=16 for Q2.5 T >= 128, TILE_M=8 for T >= 64
			//    (or opt-in seqhm2f16 for T < 96 when enabled), TILE_M=8 direct fallback when f16 disabled, TILE_M=2 for T < 64.
			if (lw.q25W13 && lw.q25W2 && this.q25KStep) {
				if (useQ25F16 && this.q25PrefillF16) {
					const q25Build = useQ25F16M16
						? this.q25PrefillF16.buildTilesM16!
						: (this.useQ25M16Prefill ? this.q25PrefillF16.buildTilesFastM8 : null) ?? this.q25KStep.buildTiles;
					const q25GuPipe = useQ25F16M16 ? this.q25PrefillF16.gateUpM16! : this.q25PrefillF16.gateUpM8;
					const q25DnPipe = useQ25F16M16 ? this.q25PrefillF16.downM16! : this.q25PrefillF16.downM8;
					const q25Tag = useQ25F16M16 ? "f16m16" : this.useQ25M16Prefill && this.q25PrefillF16.buildTilesFastM8 ? "f16m8f" : "f16m8";

					pass.setPipeline(q25Build);
					pass.setBindGroup(
						0,
						this.bgCached(arena, host, `q25Bld:${q25Tag}:${T}`, q25Build, [
							[0, q25PlanU!],
							[1, arena.routerIds],
							[2, arena.moeTiles],
							[3, arena.indGateUp],
							[4, arena.indDown],
						]),
					);
					pass.dispatchWorkgroups(1);

					pass.setPipeline(q25GuPipe);
					pass.setBindGroup(
						0,
						this.bgCached(arena, host, `q25Gu:${q25Tag}:${layerIdx}:${T}`, q25GuPipe, [
							[0, lw.q25W13.packed],
							[1, lw.q25W13.scales],
							[2, arena.mlpIn],
							[3, arena.moeMid],
							[4, q25GuU!],
							[5, arena.moeTiles],
						]),
					);
					pass.dispatchWorkgroupsIndirect(arena.indGateUp, 0);

					pass.setPipeline(q25DnPipe);
					pass.setBindGroup(
						0,
						this.bgCached(arena, host, `q25Dn:${q25Tag}:${layerIdx}:${T}`, q25DnPipe, [
							[0, lw.q25W2.packed],
							[1, lw.q25W2.scales],
							[2, arena.moeMid],
							[3, arena.moePair],
							[4, q25DownU!],
							[5, arena.moeTiles],
							[6, arena.routerWts],
						]),
					);
					pass.dispatchWorkgroupsIndirect(arena.indDown, 0);
				} else if (useQ25SeqHM2F16 || useQ25SeqHF16) {
					const q25Build = useQ25SeqHM2F16 ? this.q25KStep.buildTilesM2 : this.q25KStep.buildTilesM4;
					const q25GuPipe = useQ25SeqHM2F16 ? q25SeqHM2F16Gu! : q25SeqHF16Gu!;
					const q25DnPipe = useQ25SeqHM2F16 ? q25SeqHM2F16Dn! : q25SeqHF16Dn!;
					const q25Tag = useQ25SeqHM2F16 ? "seqhm2f16" : "seqhm4f16";

					pass.setPipeline(q25Build);
					pass.setBindGroup(
						0,
						this.bgCached(arena, host, `q25Bld:${q25Tag}:${T}`, q25Build, [
							[0, q25PlanU!],
							[1, arena.routerIds],
							[2, arena.moeTiles],
							[3, arena.indGateUp],
							[4, arena.indDown],
						]),
					);
					pass.dispatchWorkgroups(1);

					pass.setPipeline(q25GuPipe);
					pass.setBindGroup(
						0,
						this.bgCached(arena, host, `q25Gu:${q25Tag}:${layerIdx}:${T}`, q25GuPipe, [
							[0, lw.q25W13.packed],
							[1, lw.q25W13.scales],
							[2, arena.mlpIn],
							[3, arena.moeMid],
							[4, q25GuU!],
							[5, arena.moeTiles],
						]),
					);
					pass.dispatchWorkgroupsIndirect(arena.indGateUp, 0);

					pass.setPipeline(q25DnPipe);
					pass.setBindGroup(
						0,
						this.bgCached(arena, host, `q25Dn:${q25Tag}:${layerIdx}:${T}`, q25DnPipe, [
							[0, lw.q25W2.packed],
							[1, lw.q25W2.scales],
							[2, arena.moeMid],
							[3, arena.moePair],
							[4, q25DownU!],
							[5, arena.moeTiles],
							[6, arena.routerWts],
						]),
					);
					pass.dispatchWorkgroupsIndirect(arena.indDown, 0);
				} else {
					const q25Build = useTile8
						? (this.useQ25M16Prefill ? this.q25PrefillF16?.buildTilesFastM8 : null) ?? this.q25KStep.buildTiles
						: useQ25SeqH
							? this.q25KStep.buildTilesM3
							: this.q25KStep.buildTilesM2;
					const waveY = mapped
						? this.q25WaveRows(mapped, offset, T * topK, useTile8 ? 8 : useQ25SeqH ? 3 : 2, q25DirectWgY)
						: q25DirectWgY;
					const q25Gu = useTile8 ? this.q25KStep.gateUpDirect : useQ25SeqH ? this.q25KStep.gateUpSeqHDirect : this.q25KStep.gateUpM2Direct;
					const q25Dn = useTile8 ? this.q25KStep.downDirect : useQ25SeqH ? this.q25KStep.downSeqHDirect : this.q25KStep.downM2Direct;
					const q25GuWgX = useTile8 ? q25KStepDirectGateUpWorkgroupsX(I) : useQ25SeqH ? q25SeqHGateUpWorkgroupsX(I) : q25M2GateUpWorkgroupsX(I);
					const q25DnWgX = useTile8 ? q25KStepDirectDownWorkgroupsX(H) : useQ25SeqH ? q25SeqHDownWorkgroupsX(H) : q25M2DownWorkgroupsX(H);
					const q25Tag = useTile8
						? this.useQ25M16Prefill && this.q25PrefillF16?.buildTilesFastM8
							? "m8df"
							: "m8d"
						: useQ25SeqH
							? "seqhm3"
							: "m2d";

					pass.setPipeline(q25Build);
					pass.setBindGroup(
						0,
						this.bgCached(arena, host, `q25Bld:${q25Tag}:${T}`, q25Build, [
							[0, q25PlanU!],
							[1, arena.routerIds],
							[2, arena.moeTiles],
							[3, arena.indGateUp],
							[4, arena.indDown],
						]),
					);
					pass.dispatchWorkgroups(1);

					pass.setPipeline(q25Gu);
					pass.setBindGroup(
						0,
						this.bgCached(arena, host, `q25Gu:${q25Tag}:${layerIdx}:${T}`, q25Gu, [
							[0, lw.q25W13.packed],
							[1, lw.q25W13.scales],
							[2, arena.mlpIn],
							[3, arena.moeMid],
							[4, q25GuU!],
							[5, arena.moeTiles],
							[6, arena.indGateUp],
						]),
					);
					pass.dispatchWorkgroups(q25GuWgX, waveY);

					pass.setPipeline(q25Dn);
					pass.setBindGroup(
						0,
						this.bgCached(arena, host, `q25Dn:${q25Tag}:${layerIdx}:${T}`, q25Dn, [
							[0, lw.q25W2.packed],
							[1, lw.q25W2.scales],
							[2, arena.moeMid],
							[3, arena.moePair],
							[4, q25DownU!],
							[5, arena.moeTiles],
							[6, arena.routerWts],
							[7, arena.indDown],
						]),
					);
					pass.dispatchWorkgroups(q25DnWgX, waveY);
				}

				if (runReduce) encodeVisitReduce(pass, lw, false, visitIdx);
			} else if (lw.cptcW13 && lw.cptcW2 && this.cptcKStep && this.q25KStep) {
				let cptcBuild: GPUComputePipeline;
				let cptcGuPipe: GPUComputePipeline;
				let cptcDnPipe: GPUComputePipeline;
				let guLutBuf: GPUBuffer | null;
				let dnLutBuf: GPUBuffer | null;
				let cptcTag: string;
				if (useCptcF16 && this.cptcPrefillF16) {
					cptcBuild = useCptcF16M16
						? this.cptcBuildTilesM16!
						: (this.useQ25M16Prefill ? this.cptcBuildTilesFastM8 : null) ?? this.q25KStep.buildTiles;
					cptcGuPipe = useCptcF16M16 ? this.cptcPrefillF16.gateUpM16 : this.cptcPrefillF16.gateUpM8;
					cptcDnPipe = useCptcF16M16 ? this.cptcPrefillF16.downM16 : this.cptcPrefillF16.downM8;
					guLutBuf = this.cptcPrefillF16.usesPairLutW13
						? getCptcPairLut()
						: this.cptcPrefillF16.usesLut4096W13
							? getCptcLut4096()
							: null;
					dnLutBuf = this.cptcPrefillF16.usesPairLutW2
						? getCptcPairLut()
						: this.cptcPrefillF16.usesLut4096W2
							? getCptcLut4096()
							: null;
					cptcTag = useCptcF16M16
						? "f16m16"
						: this.useQ25M16Prefill && this.cptcBuildTilesFastM8
							? "f16m8f"
							: "f16m8";
				} else if (useCptcSeqHM4) {
					cptcBuild = this.q25KStep.buildTilesM4;
					cptcGuPipe = useCptcSeqHF16 ? this.cptcKStep.gateUpSeqHM4F16ShX! : this.cptcKStep.gateUpSeqHM4F32ShX!;
					cptcDnPipe = useCptcSeqHF16 ? this.cptcKStep.downSeqHM4F16ShX! : this.cptcKStep.downSeqHM4F32ShX!;
					guLutBuf = this.cptcKStep.usesPairLutW13
						? getCptcPairLut()
						: this.cptcKStep.usesLut4096W13
							? getCptcLut4096()
							: null;
					dnLutBuf = this.cptcKStep.usesPairLutW2
						? getCptcPairLut()
						: this.cptcKStep.usesLut4096W2
							? getCptcLut4096()
							: null;
					cptcTag = useCptcSeqHF16 ? "seqhm4f16" : "seqhm4f32";
				} else if (useCptcSeqHM3) {
					cptcBuild = this.q25KStep.buildTilesM3;
					cptcGuPipe = useCptcSeqHF16 ? this.cptcKStep.gateUpSeqHM3F16ShX! : this.cptcKStep.gateUpSeqHM3F32ShX!;
					cptcDnPipe = useCptcSeqHF16 ? this.cptcKStep.downSeqHM3F16ShX! : this.cptcKStep.downSeqHM3F32ShX!;
					guLutBuf = this.cptcKStep.usesPairLutW13
						? getCptcPairLut()
						: this.cptcKStep.usesLut4096W13
							? getCptcLut4096()
							: null;
					dnLutBuf = this.cptcKStep.usesPairLutW2
						? getCptcPairLut()
						: this.cptcKStep.usesLut4096W2
							? getCptcLut4096()
							: null;
					cptcTag = useCptcSeqHF16 ? "seqhm3f16" : "seqhm3f32";
				} else {
					cptcBuild = this.q25KStep.buildTilesM2;
					cptcGuPipe = useCptcSeqHF16 ? this.cptcKStep.gateUpSeqHM2F16ShX! : this.cptcKStep.gateUpSeqHM2F32ShX;
					cptcDnPipe = useCptcSeqHF16 ? this.cptcKStep.downSeqHM2F16ShX! : this.cptcKStep.downSeqHM2F32ShX;
					guLutBuf = this.cptcKStep.usesPairLutW13
						? getCptcPairLut()
						: this.cptcKStep.usesLut4096W13
							? getCptcLut4096()
							: null;
					dnLutBuf = this.cptcKStep.usesPairLutW2
						? getCptcPairLut()
						: this.cptcKStep.usesLut4096W2
							? getCptcLut4096()
							: null;
					cptcTag = useCptcSeqHF16 ? "seqhm2f16" : "seqhm2f32";
				}

				pass.setPipeline(cptcBuild);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, `cptcBld:${cptcTag}:${T}`, cptcBuild, [
						[0, cptcPlanU!],
						[1, arena.routerIds],
						[2, arena.moeTiles],
						[3, arena.indGateUp],
						[4, arena.indDown],
					]),
				);
				pass.dispatchWorkgroups(1);

				const guEntries: Array<readonly [number, GPUBuffer | PrefillSliceBinding]> = [
					[0, lw.cptcW13.packed],
					[1, lw.cptcW13.scales],
					[2, arena.mlpIn],
					[3, arena.moeMid],
					[4, cptcGuU!],
					[5, arena.moeTiles],
				];
				if (guLutBuf) guEntries.push([6, guLutBuf]);
				pass.setPipeline(cptcGuPipe);
				pass.setBindGroup(0, this.bgCached(arena, host, `cptcGu:${cptcTag}:${layerIdx}:${T}`, cptcGuPipe, guEntries));
				pass.dispatchWorkgroupsIndirect(arena.indGateUp, 0);

				const dnEntries: Array<readonly [number, GPUBuffer | PrefillSliceBinding]> = [
					[0, lw.cptcW2.packed],
					[1, lw.cptcW2.scales],
					[2, arena.moeMid],
					[3, arena.moePair],
					[4, cptcDownU!],
					[5, arena.moeTiles],
					[6, arena.routerWts],
				];
				if (dnLutBuf) dnEntries.push([7, dnLutBuf]);
				pass.setPipeline(cptcDnPipe);
				pass.setBindGroup(0, this.bgCached(arena, host, `cptcDn:${cptcTag}:${layerIdx}:${T}`, cptcDnPipe, dnEntries));
				pass.dispatchWorkgroupsIndirect(arena.indDown, 0);

				if (runReduce) encodeVisitReduce(pass, lw, false, visitIdx);
			} else if (lw.trellis && this.trellisKStep && this.q25KStep) {
				const tr = lw.trellis;
				const trPipes = this.trellisKStep;
				const trBuild = trellisUseM2 ? this.q25KStep.buildTilesM2 : this.q25KStep.buildTilesM4;
				const trFast = trellisUseM2 ? trPipes.matvecFastM2 : trPipes.matvecFastM4;
				const trRare = trellisUseM2 ? trPipes.matvecRareM2 : trPipes.matvecRareM4;
				const trTag = trellisUseM2 ? "m2" : "m4";
				const cbBuf = getTrellisCodebook();
				const numPairs = T * topK;

				pass.setPipeline(trBuild);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, `trBld:${trTag}:${T}`, trBuild, [
						[0, trellisPlanU!],
						[1, arena.routerIds],
						[2, arena.moeTiles],
						[3, arena.indGateUp],
						[4, arena.indDown],
					]),
				);
				pass.dispatchWorkgroups(1);

				pass.setPipeline(trPipes.rotInGu);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, `trRotIn:${layerIdx}:${T}`, trPipes.rotInGu, [
						[0, trellisRotInU!],
						[1, arena.mlpIn],
						[2, arena.routerIds],
						[3, tr.meta],
						[4, arena.trellisXRotGu!],
					]),
				);
				pass.dispatchWorkgroups(H / 768, numPairs, 2);

				const guEntries: readonly [number, GPUBuffer][] = [
					[0, tr.codes],
					[1, tr.pageTable],
					[2, tr.meta],
					[3, cbBuf],
					[4, arena.trellisXRotGu!],
					[5, arena.trellisZGu!],
					[6, trellisGuU!],
					[7, arena.moeTiles],
				];
				pass.setPipeline(trFast);
				pass.setBindGroup(0, this.bgCached(arena, host, `trGuF:${trTag}:${layerIdx}:${T}`, trFast, guEntries));
				pass.dispatchWorkgroupsIndirect(arena.indGateUp, 0);
				let runRareGu = tr.hasRareGu ?? tr.hasRareFormats !== false;
				if (
					runRareGu &&
					mapped &&
					tr.rareGuMask &&
					offset >= 0 &&
					offset + numPairs <= mapped.length &&
					tr.rareGuMask.length >= ((E + 31) >>> 5)
				) {
					runRareGu = false;
					const end = offset + numPairs;
					for (let i = offset; i < end; i++) {
						const e = mapped[i]!;
						if (e < E && (tr.rareGuMask[e >>> 5]! & (1 << (e & 31))) !== 0) { runRareGu = true; break; }
					}
				}
				if (runRareGu) {
					pass.setPipeline(trRare);
					pass.setBindGroup(0, this.bgCached(arena, host, `trGuR:${trTag}:${layerIdx}:${T}`, trRare, guEntries));
					pass.dispatchWorkgroupsIndirect(arena.indGateUp, 0);
				}

				pass.setPipeline(trPipes.swigluRotDn);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, `trSwi:${layerIdx}:${T}`, trPipes.swigluRotDn, [
						[0, trellisSwiU!],
						[1, arena.trellisZGu!],
						[2, arena.routerIds],
						[3, tr.meta],
						[4, arena.trellisXRotDn!],
					]),
				);
				pass.dispatchWorkgroups(I / 384, numPairs);

				const dnEntries: readonly [number, GPUBuffer][] = [
					[0, tr.codes],
					[1, tr.pageTable],
					[2, tr.meta],
					[3, cbBuf],
					[4, arena.trellisXRotDn!],
					[5, arena.trellisZDn!],
					[6, trellisDnU!],
					[7, arena.moeTiles],
				];
				pass.setPipeline(trFast);
				pass.setBindGroup(0, this.bgCached(arena, host, `trDnF:${trTag}:${layerIdx}:${T}`, trFast, dnEntries));
				pass.dispatchWorkgroupsIndirect(arena.indDown, 0);
				let runRareDn = tr.hasRareDn ?? tr.hasRareFormats !== false;
				if (
					runRareDn &&
					mapped &&
					tr.rareDnMask &&
					offset >= 0 &&
					offset + numPairs <= mapped.length &&
					tr.rareDnMask.length >= ((E + 31) >>> 5)
				) {
					runRareDn = false;
					const end = offset + numPairs;
					for (let i = offset; i < end; i++) {
						const e = mapped[i]!;
						if (e < E && (tr.rareDnMask[e >>> 5]! & (1 << (e & 31))) !== 0) { runRareDn = true; break; }
					}
				}
				if (runRareDn) {
					pass.setPipeline(trRare);
					pass.setBindGroup(0, this.bgCached(arena, host, `trDnR:${trTag}:${layerIdx}:${T}`, trRare, dnEntries));
					pass.dispatchWorkgroupsIndirect(arena.indDown, 0);
				}

				pass.setPipeline(trPipes.rotOutDn);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, `trRotOut:${layerIdx}:${T}`, trPipes.rotOutDn, [
						[0, trellisRotOutU!],
						[1, arena.trellisZDn!],
						[2, arena.routerIds],
						[3, arena.routerWts],
						[4, tr.meta],
						[5, arena.moePair],
					]),
				);
				pass.dispatchWorkgroups(H / 768, numPairs);

				if (runReduce) encodeVisitReduce(pass, lw, false, visitIdx);
			} else if (lw.q3W13 && lw.q3W2 && this.q3KStep) {
				const fastTag = this.useQ3FastTilePlanner ? "f" : "s";
				if (q3TiledPipes) {
					const q3Build = useQ3TiledM16 ? q3TiledPipes.buildTilesM16 : q3BuildM8Pipe!;
					const q3GuPipe = useQ3TiledM16 ? q3TiledPipes.gateUpM16 : q3TiledPipes.gateUpM8;
					const q3DnPipe = useQ3TiledM16 ? q3TiledPipes.downM16 : q3TiledPipes.downM8;
					const q3BldTag = useQ3TiledM16 ? q3ModeTag : `${q3ModeTag}:${fastTag}`;
					pass.setPipeline(q3Build);
					pass.setBindGroup(
						0,
						this.bgCached(arena, host, `q3Bld:${q3BldTag}:${T}`, q3Build, [
							[0, q3PlanU!],
							[1, arena.routerIds],
							[2, arena.moeTiles],
							[3, arena.indGateUp],
							[4, arena.indDown],
						]),
					);
					pass.dispatchWorkgroups(1);

					pass.setPipeline(q3GuPipe);
					pass.setBindGroup(
						0,
						this.bgCached(arena, host, `q3Gu:${q3ModeTag}:${layerIdx}:${T}`, q3GuPipe, [
							[0, lw.q3W13.lo],
							[1, lw.q3W13.hi],
							[2, lw.q3W13.scales],
							[3, arena.mlpIn],
							[4, arena.moeMid],
							[5, q3GuU!],
							[6, arena.moeTiles],
						]),
					);
					pass.dispatchWorkgroupsIndirect(arena.indGateUp, 0);

					pass.setPipeline(q3DnPipe);
					pass.setBindGroup(
						0,
						this.bgCached(arena, host, `q3Dn:${q3ModeTag}:${layerIdx}:${T}`, q3DnPipe, [
							[0, lw.q3W2.lo],
							[1, lw.q3W2.hi],
							[2, lw.q3W2.scales],
							[3, arena.moeMid],
							[4, arena.moePair],
							[5, q3DownU!],
							[6, arena.moeTiles],
							[7, arena.routerWts],
						]),
					);
					pass.dispatchWorkgroupsIndirect(arena.indDown, 0);
				} else if (useQ3Rows4 && this.q3PrefillRows4) {
					pass.setPipeline(q3BuildM8Pipe!);
					pass.setBindGroup(
						0,
						this.bgCached(arena, host, `q3Bld:rows4:${fastTag}:${T}`, q3BuildM8Pipe!, [
							[0, q3PlanU!],
							[1, arena.routerIds],
							[2, arena.moeTiles],
							[3, arena.indGateUp],
							[4, arena.indDown],
						]),
					);
					pass.dispatchWorkgroups(1);

					pass.setPipeline(this.q3PrefillRows4.gateUp);
					pass.setBindGroup(
						0,
						this.bgCached(arena, host, `q3Gu:rows4:${layerIdx}:${T}`, this.q3PrefillRows4.gateUp, [
							[0, lw.q3W13.lo],
							[1, lw.q3W13.hi],
							[2, lw.q3W13.scales],
							[3, arena.mlpIn],
							[4, arena.moeMid],
							[5, q3GuU!],
							[6, arena.moeTiles],
						]),
					);
					pass.dispatchWorkgroupsIndirect(arena.indGateUp, 0);

					pass.setPipeline(this.q3PrefillRows4.down);
					pass.setBindGroup(
						0,
						this.bgCached(arena, host, `q3Dn:rows4:${layerIdx}:${T}`, this.q3PrefillRows4.down, [
							[0, lw.q3W2.lo],
							[1, lw.q3W2.hi],
							[2, lw.q3W2.scales],
							[3, arena.moeMid],
							[4, arena.moePair],
							[5, q3DownU!],
							[6, arena.moeTiles],
							[7, arena.routerWts],
						]),
					);
					pass.dispatchWorkgroupsIndirect(arena.indDown, 0);
				} else if (useTile8) {
					pass.setPipeline(q3BuildM8Pipe!);
					pass.setBindGroup(
						0,
						this.bgCached(arena, host, `q3Bld:m8d:${fastTag}:${T}`, q3BuildM8Pipe!, [
							[0, q3PlanU!],
							[1, arena.routerIds],
							[2, arena.moeTiles],
							[3, arena.indGateUp],
							[4, arena.indDown],
						]),
					);
					pass.dispatchWorkgroups(1);

					pass.setPipeline(this.q3KStep.gateUpDirect);
					pass.setBindGroup(
						0,
						this.bgCached(arena, host, `q3Gu:m8d:${layerIdx}:${T}`, this.q3KStep.gateUpDirect, [
							[0, lw.q3W13.lo],
							[1, lw.q3W13.hi],
							[2, lw.q3W13.scales],
							[3, arena.mlpIn],
							[4, arena.moeMid],
							[5, q3GuU!],
							[6, arena.moeTiles],
							[7, arena.indGateUp],
						]),
					);
					pass.dispatchWorkgroups(kstepGateUpWorkgroupsX(I), q3DirectWgY);

					pass.setPipeline(this.q3KStep.downDirect);
					pass.setBindGroup(
						0,
						this.bgCached(arena, host, `q3Dn:m8d:${layerIdx}:${T}`, this.q3KStep.downDirect, [
							[0, lw.q3W2.lo],
							[1, lw.q3W2.hi],
							[2, lw.q3W2.scales],
							[3, arena.moeMid],
							[4, arena.moePair],
							[5, q3DownU!],
							[6, arena.moeTiles],
							[7, arena.routerWts],
							[8, arena.indDown],
						]),
					);
					pass.dispatchWorkgroups(kstepDownWorkgroupsX(H), q3DirectWgY);
				} else {
					pass.setPipeline(this.q3KStep.buildTilesM2);
					pass.setBindGroup(
						0,
						this.bgCached(arena, host, `q3Bld:m2:${T}`, this.q3KStep.buildTilesM2, [
							[0, q3PlanU!],
							[1, arena.routerIds],
							[2, arena.moeTiles],
							[3, arena.indGateUp],
							[4, arena.indDown],
						]),
					);
					pass.dispatchWorkgroups(1);

					pass.setPipeline(this.q3KStep.gateUpM2);
					pass.setBindGroup(
						0,
						this.bgCached(arena, host, `q3Gu:m2:${layerIdx}:${T}`, this.q3KStep.gateUpM2, [
							[0, lw.q3W13.lo],
							[1, lw.q3W13.hi],
							[2, lw.q3W13.scales],
							[3, arena.mlpIn],
							[4, arena.moeMid],
							[5, q3GuU!],
							[6, arena.moeTiles],
						]),
					);
					pass.dispatchWorkgroupsIndirect(arena.indGateUp, 0);

					pass.setPipeline(this.q3KStep.downM2);
					pass.setBindGroup(
						0,
						this.bgCached(arena, host, `q3Dn:m2:${layerIdx}:${T}`, this.q3KStep.downM2, [
							[0, lw.q3W2.lo],
							[1, lw.q3W2.hi],
							[2, lw.q3W2.scales],
							[3, arena.moeMid],
							[4, arena.moePair],
							[5, q3DownU!],
							[6, arena.moeTiles],
							[7, arena.routerWts],
						]),
					);
					pass.dispatchWorkgroupsIndirect(arena.indDown, 0);
				}

				if (runReduce) encodeVisitReduce(pass, lw, false, visitIdx);
			} else {
				throw new Error("Batched prefill requires Q2.5_G64 or Q3_G64 expert weights on every layer");
			}
		};

		const encodeVisitPostMoe = (activePass: GPUComputePassEncoder, v: number) => {
			pass = activePass;
			const step = host.schedule[v]!;
			const lw = host.layers[step.layerIdx]!;
			const vc = host.visitCaches[step.cacheIdx]!;
			// 9. Post-MLP static short-conv + residual add -> arena.xCur
			if (treeRun) {
				const tr = treeRun;
				const mDst: PrefillSliceBinding = {
					buffer: tr.treeCtx.mlpStage,
					offset: v * tr.layout.hStageStrideBytes,
					size: tr.layout.hStageSliceBytes,
				};
				pass.setPipeline(tr.treePipes.sconvStaticFwdAdd);
				pass.setBindGroup(
					0,
					this.bgTreeCached(tr.bgMap, `tScMA:${v}:${T}`, tr.treePipes.sconvStaticFwdAdd, [
						[0, tr.treeSconvHU],
						[1, mDst],
						[2, lw.mlpSconv],
						[3, vc.mlpConvState],
						[4, arena.xTmp],
						[5, tr.treeCtx.metaBuf],
						[6, arena.xCur],
					]),
				);
				pass.dispatchWorkgroups(Math.ceil(H / 64), T);
			} else {
				pass.setPipeline(this.staticSconv);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, `scM:${step.layerIdx}:${step.cacheIdx}:${T}`, this.staticSconv, [
						[0, sconvHU],
						[1, arena.moeOut],
						[2, lw.mlpSconv],
						[3, vc.mlpConvState],
						[4, arena.stateTmpH],
						[5, arena.convOutH],
					]),
				);
				pass.dispatchWorkgroups(Math.ceil(H / 64), convWgY);
				copyFloats(arena.stateTmpH, 0, vc.mlpConvState, 0, 3 * H, "cpStH", `cpStM:${step.cacheIdx}`);
				if (convHistory) {
					copyFloatsToCaller(arena.moeOut, convHistory, v * convHistVisitFloats + 2 * T * nKV + T * H, T * H, `cpCH:${v}:m:${T}`);
				}

				if (v + 1 < host.schedule.length) {
					pass.setPipeline(this.addInplace);
					pass.setBindGroup(
						0,
						this.bgCached(arena, host, `addH:${T}`, this.addInplace, [
							[0, addHVec4U],
							[1, arena.xCur],
							[2, arena.convOutH],
						]),
					);
					pass.dispatchWorkgroups(Math.ceil(((T * H) >> 2) / 128));
				}
			}
		};

		// Call once, after the last encodeVisitPostMoe: it adds the last visit's residual into arena.xCur.
		const encodeFinalHidden = (activePass: GPUComputePassEncoder, fh: PrefillFinalHidden) => {
			pass = activePass;
			if (!treeRun) {
				pass.setPipeline(this.addInplace);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, `addH:${T}`, this.addInplace, [
						[0, addHVec4U],
						[1, arena.xCur],
						[2, arena.convOutH],
					]),
				);
				pass.dispatchWorkgroups(Math.ceil(((T * H) >> 2) / 128));
			}
			const S = numBlocks + 1;
			const arKey = `ar:${T}:${S}:1:1`;
			const arU = this.getUniform(arena, arKey, () => u32Ab([T, S, 1, H, 1, epsU32, 0, 0]));
			pass.setPipeline(mix);
			pass.setBindGroup(
				0,
				// Uncached: `fh.out` is caller-owned and may change between calls on one arena.
				this.bg(mix, [
					[0, arU],
					[1, arena.blocks],
					[2, arena.xCur],
					[3, fh.outputQuery],
					[4, fh.finalNormF32],
					[5, { buffer: fh.out, offset: 0, size: tapBytes }],
				]),
			);
			pass.dispatchWorkgroups(1, T);
			const finalTap = capturedTaps?.get(host.schedule.length);
			if (finalTap && finalTap !== fh.out) {
				copyTapToCaller(fh.out, finalTap);
			}
		};

		return {
			prepareEmbed,
			prepareEmbedAsync,
			encodeEmbed,
			encodeVisitPreMoe,
			encodeVisitMoe,
			encodeVisitReduce,
			encodeVisitPostMoe,
			encodeFinalHidden,
		};
	}
}
