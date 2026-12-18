// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// End-to-End 48-Visit Batched K = 1..8 Speculative Target-Verify + DSpark Draft-Verify-Commit-Rollback
// WebGPU Runtime for Published `thinkingmachines/Inkling-2-Mini @ fcd43a4`.
//
// Composes landed Mission #2 subsystems with zero weight repacking:
//   - OPFS-backed coalesced HTTP 206 -> multi-bank GPU loader (`safetensors-stream.ts`)
//   - Hoisted vec2 R=2/R=4 grouped NVFP4 & MXFP8 MoE (`nvfp4-grouped-moe.ts`)
//   - Multi-token causal biased + sink + gated Flash-Decoding (`dspark-verify.ts`, f16 & Q8 KV; KV35 multi kernels)
//   - Zero-logit-readback GPU argmax/accept + 192-SConv commit (`inkling-spec-verify.ts`)
//   - Zero-copy ring-safe KV rollback via `ring = slidingWindowSize + MAX_VERIFY_TOKENS` (1032 / 12),
//     guaranteeing speculative candidate writes never overwrite any live sliding-window KV token.
//   - Drafter hook: `generateSpeculative` takes a caller-supplied `InklingDrafterFn`. The 3-layer DFlare
//     drafter (`inkling-dspark-drafter.ts`) is not wired in yet, and capture taps are not exposed to the hook.
//
// Every WGSL shader stays within WebGPU's default `maxStorageBuffersPerShaderStage = 8`.

import type { InklingDFlareDrafter, InklingDrafterQ4Binding } from "./inkling-dspark-drafter-runtime.ts";
import type { InklingDFlash2Drafter } from "./inkling-dflash2-drafter.ts";
import {
	InklingStateSnapshots,
	kvPrefixBytes,
	type InklingDeltaExportedState,
	type InklingExportedState,
	type InklingStateImportHeader,
	type InklingStatePrefixMark,
	type InklingStateSnapshot,
	type InklingStateStreamWriter,
} from "./inkling-kv-checkpoints.ts";
import type { OpenPack } from "../loader/inkling-opfs-store.ts";
import {
	PACK_UPLOAD_CHUNK_BYTES,
	PackUploadQueue,
	densePlaneRowBytes,
	parsePreQuantizedPackPlan,
	planPackRawGpuBanks,
} from "../loader/inkling-pack-loader.ts";
import {
	decodeBf16ToF32,
	encodeF32ToBf16,
	extractInklingMessageQueries,
	fetchExactRange,
	fetchSafetensorsHeader,
	parseInklingQuantConfig,
	parseSafetensorsBuffer,
	planSafetensorsGpuBanks,
	type GpuBankPlan,
	type GpuBankSlice,
	type ParsedSafetensorsHeader,
} from "../loader/safetensors.ts";
import {
	streamSafetensorsToGpu,
	type LoadedSafetensorsBanks,
	type SafetensorsStreamProgress,
	type SafetensorsStreamStats,
} from "../loader/safetensors-stream.ts";
import {
	CHUNK,
	D_REL,
	HEAD_DIM,
	MAX_VERIFY_TOKENS,
	dsparkVerifyPartialWGSL,
	kvCombinedMetaWordsQ8,
	kvCombinedWordsQ8,
	kvSlotWordsF16,
	transposeRelProj,
	verifyAttentionParams,
	verifyAttentionSpan,
	type KvFormat,
} from "../webgpu/dspark-verify.ts";
import { packPrepScales } from "../webgpu/inkling-attention.ts";
import {
	kvCombinedMetaWordsKv35,
	kvCombinedWordsKv35,
	kvPaddedPositionsKv35,
} from "../kv/inkling-hadamard-kv35.ts";
import {
	KV35_MULTI_MAX_TOKENS,
	createInklingKv35MultiPipelines,
	kv35MultiAttnParams,
	kv35MultiPrepParams,
	kv35SharedChunk,
	kv35SharedMaxChunks,
	kv35SharedPartialDispatch,
	type InklingKv35MultiPipelines,
} from "../kv/inkling-kv35-multi.ts";
import {
	createInklingKv35PrefillFa2Pipelines,
	type InklingKv35PrefillFa2Pipelines,
} from "../kv/inkling-kv35-prefill-fa2.ts";
import { NVFP4_OUTER_DENOM, quantizeMXFP8, quantizeNVFP4 } from "../webgpu/fp-formats.ts";
import {
	EXPERT_TILE_BYTES,
	createGroupedMoePipelines,
	groupedDownWorkgroupsX,
	groupedGateUpWorkgroupsX,
	groupedMoeDims,
	groupedPlanUniform,
	maxGroupedTiles,
	reduceTokensUniform,
	type GroupedMoePipelines,
} from "../webgpu/nvfp4-grouped-moe.ts";
import {
	KSTEP_EXPERT_TILE_BYTES,
	createKStepMoePipelines,
	kstepDownWorkgroupsX,
	kstepGateUpWorkgroupsX,
	kstepMoeDims,
	kstepPlanUniform,
	maxKStepTiles,
	type KStepMoePipelines,
} from "../webgpu/nvfp4-kstep-moe.ts";
import {
	Q3_PREFILL_F32X_M32_SMEM_BYTES,
	Q3_PREFILL_M32_SMEM_BYTES,
	Q3_PREFILL_M32_TILE_BYTES,
	createQ3KStepPipelines,
	createQ3PrefillF16Pipelines,
	createQ3PrefillF32XPipelines,
	createQ3PrefillRows4Pipelines,
	maxQ3M2Tiles,
	maxQ3PrefillTilesM32,
	q3G16DownWorkgroupsX,
	q3G16GateUpWorkgroupsX,
	q3KStepDims,
	q3M2DownWorkgroupsX,
	q3M2ExactDownWorkgroupsX,
	q3M2ExactGateUpWorkgroupsX,
	q3M2GateUpWorkgroupsX,
	q3PrefillDownWorkgroupsX,
	q3PrefillGateUpWorkgroupsX,
	q3RequantDispatch,
	q3Rows4DownWorkgroupsX,
	q3Rows4GateUpWorkgroupsX,
	type Q3KStepPipelines,
	type Q3PrefillF16Pipelines,
	type Q3PrefillRows4Pipelines,
} from "../webgpu/inkling-q3-kstep-moe.ts";
import {
	createQ25KStepPipelines,
	maxQ25M2Tiles,
	q25KStepDims,
	q25M2DownWorkgroupsX,
	q25M2GateUpWorkgroupsX,
	q25RequantDispatch,
	type Q25KStepPipelines,
} from "../quant/inkling-mixed-moe-quant.ts";
import {
	SPEC_ACCEPT_STATE_U32S,
	SPEC_ARGMAX_CHUNKS,
	createSpecSampledArgmaxPass1,
	createSpecVerifyPipelines,
	specAcceptParams,
	specArgmaxParams,
	specSconvCommitParams,
	specSconvParams,
	type SpecVerifyPipelines,
} from "../webgpu/inkling-spec-verify.ts";
import { SAMPLE_PARAMS_BYTES, sampleParams, snapshotSampling, type InklingSampling } from "../webgpu/inkling-sampling.ts";
import {
	DFLASH_TREE_ACCEPT_STATE_U32S,
	DFLASH_TREE_MAX_WIDTH,
	DFLASH_TREE_META_U32S,
	DFLASH_TREE_ROOT_PARENT,
	createDFlashTreePipelines,
	dflashTreeChooseParams,
	dflashTreeKv35CommitParams,
	dflashTreeSconvCommitParams,
	dflashTreeSconvParams,
	dflashTreeStaticKvSconvParams,
	packDFlashTreeMetaCpu,
	type DFlashTreePipelines,
} from "../webgpu/inkling-dflash-tree.ts";
import {
	TREE_META_UNIFORM_BYTES,
	createDFlashTreeAttentionPipelines,
	packTreeMetaUniform,
	treePrepKvStagedParams,
	treePrepQrParams,
	treeVerifyAttnParams,
	treeVerifyAttnSpan,
	treeVerifySharedChunk,
	type DFlashTreeAttentionPipelines,
} from "../webgpu/inkling-dflash-tree-attention.ts";
import {
	createInklingKv35TreePipelines,
	kv35TreeAttnParams,
	kv35TreeAttnSpan,
	kv35TreePrepSplitParams,
	kv35TreeSharedChunk,
	type InklingKv35TreePipelines,
} from "../kv/inkling-kv35-tree-attention.ts";
import {
	GEMM_BM,
	GEMM_BN,
	bf16GemmParams,
	bf16GemmWGSL,
	createInklingPrefillFa2Pipelines,
	createQ4PrefillGemmPipelines,
	PREFILL_MOE_SCONV_RES_STRIP_WGSL,
	PREFILL_SCONV_RES_STRIP_WGSL,
	prefillAttentionFa2Dispatch,
	prefillMoeSconvStripDispatch,
	prefillSconvParams,
	prefillSconvStripDispatch,
	q4PrefillFusedAttnDispatch,
	q4PrefillGemmDispatch,
	type InklingPrefillFa2Pipelines,
	type Q4PrefillGemmPipelines,
} from "../webgpu/inkling-prefill.ts";
import {
	createInklingDenseQuantPipelines,
	denseQuantBufferSizes,
	denseQuantizeDispatch,
	denseQuantizeParams,
} from "../webgpu/inkling-dense-quant.ts";
import {
	INKLING_2_MINI_PUBLISHED_CONFIG,
	buildVisitSchedule,
	isLoopLayer,
	isSlidingLayer,
	logicalVisits,
	parseInklingRealConfig,
	validateInklingSafetensorsHeader,
	type InklingRealConfig,
	type VisitStepSpec,
} from "./inkling-real-types.ts";

export type InklingSpecDenseFormat = "bf16" | "q8" | "q6" | "q4";
export type InklingSpecKvFormat = KvFormat | "kv35_hadamard";
export type InklingSpecMoeKernel = "kstep" | "grouped";
export type InklingSpecMoeFormat = "native" | "q3" | "q25";

export interface InklingDrafterWeightSlice {
	buffer: GPUBuffer;
	offset: number;
	size: number;
}

export interface InklingDrafterWeightBindings {
	/** Target-owned BF16 `model.llm.embed.weight` GPU slice (always retained while target is alive). */
	embed: InklingDrafterWeightSlice;
	/** Target-owned BF16 `model.llm.unembed.weight` GPU slice; omitted when its BF16 bank was released or loaded from a pre-quantized pack. */
	unembed?: InklingDrafterWeightSlice;
	/** Target-owned Q4_G64 `model.llm.unembed.weight` binding when `denseFormat === "q4"` (zero-copy sharing with Q4 drafter). */
	unembedQ4?: InklingDrafterQ4Binding;
}

export interface InklingSpecPackOptions extends Omit<InklingSpecEngineOptions, "onProgress"> {
	signal?: AbortSignal;
	onProgress?: (info: { phase: string; loadedBytes: number; totalBytes: number; percent: number }) => void;
}

export interface InklingSpecEngineOptions {
	kvFormat?: InklingSpecKvFormat;
	/** Dense projection & unembed precision (`"q8"`, `"q6"`, `"q4"` re-quantize on GPU at load). Default `"bf16"`. */
	denseFormat?: InklingSpecDenseFormat;
	/**
	 * MoE expert kernel selector (kept consistent across all K = 1..8 for lossless K=1 <-> K=8 parity):
	 *  - `"kstep"` (default): zero-barrier 8-lane `TILE_M=8` (`nvfp4-kstep-moe.ts`, `1.22x-1.26x` faster at K=4..8).
	 *  - `"grouped"`: 32-lane `TILE_M=4` (`nvfp4-grouped-moe.ts`, baseline for A/B checks).
	 */
	moeKernel?: InklingSpecMoeKernel;
	/**
	 * MoE expert weight precision:
	 *  - `"native"` (default): published NVFP4 (layers 0..19) + MXFP8 (layers 20..23).
	 *  - `"q3"`: sym-MSE `Q3_G64` (`3.25 bpw`, `inkling-q3-kstep-moe.ts`), re-quantized on GPU at load.
	 *    In `fromUrl`, raw expert tensors are excluded from the main bank plan and streamed one tensor at a time
	 *    through reusable staging buffers (~701 MB peak staging on published Inkling 2 Mini) -> GPU requant ->
	 *    persistent Q3 buffers (~9.94 GB). Projected accounted buffer peak/resident: ~12.6/~11.9 GB with Q4 dense;
	 *    these are not measured peak VRAM or a full-checkpoint capacity guarantee.
	 *    Requires `moeKernel === "kstep"` and `hiddenSize`/`intermediateSize` divisible by 128.
	 *  - `"q25"`: opt-in 5-level symmetric Lloyd-Max `Q25_G64` (`2.75 bpw`, `inkling-mixed-moe-quant.ts`), cutting
	 *    verify MoE weight traffic by `-15.4%` vs `"q3"` (`~8.41 GB` persistent experts). Uses the fast 64-thread
	 *    `TILE_M=2` workgroup-SRAM LUT kernels (`useQ25FastTileM2`, default `true`) and supports `fromUrl`,
	 *    `fromPack`, `fromSafetensorsBuffer`, and `createFullDimTimingRig`.
	 *    Requires `moeKernel === "kstep"` and `hiddenSize`/`intermediateSize` divisible by 128.
	 */
	moeFormat?: InklingSpecMoeFormat;
	/** Force portable workgroup reductions instead of subgroup shuffles in KV35 and Q3/K-step MoE kernels (testing/A-B). */
	forceWorkgroupFallback?: boolean;
	/**
	 * KV35 global-visit verify attention loads and dequantizes each K/V row once for all verified tokens, reduces each
	 * block's dot products with one reduce-scatter and merges chunks with a parallel combine (default `true`; needs
	 * subgroups of exactly 32 lanes and at most 4 query heads per KV head, otherwise the multi kernels run). Same
	 * tokens for fixed K=1, K=4 and dynamic K; `false` keeps the multi partial and combine on global visits (A/B).
	 */
	kv35SharedAttention?: boolean;
	/**
	 * With `denseFormat` `"q8" | "q6" | "q4"` loaded via `fromUrl`, plan BF16 dense projections and unembed into
	 * dedicated banks and destroy them after GPU re-quantization (~2.22 GB freed on published Inkling 2 Mini).
	 * Default `true`; set `false` to retain BF16 unembed for drafter weight sharing.
	 */
	releaseQuantizedSources?: boolean;
	/**
	 * Fuse all 6 (sliding) or 8 (global) quantized attention projections (`k, v, q, gate, r, sink[, kDyn, vDyn]`)
	 * per visit into one single-dispatch zero-copy GEMM (`304 -> 48` attention projection dispatches/step across
	 * 40 sliding + 8 global visits, `0.00e+0` bit-exact vs unfused). Applies when `denseFormat !== "bf16"` and
	 * `hiddenSize % 64 === 0`. Default `true`; set `false` for A/B benchmarks.
	 */
	fuseAttnProjections?: boolean;
	/**
	 * Keep all 48 visits inside one main compute pass (`49 -> 1` main verify pass / `50 -> 2` whole non-profiled
	 * call with the SConv commit/timestamp pass retained) when `!profileStages`. Default `true`; set `false` for A/B.
	 */
	singlePass?: boolean;
	/**
	 * Consolidate dynamic per-visit/accept uniforms into one 7-slice shared buffer (`~650 -> 2` `writeBuffer`
	 * IPCs/step), pre-bake per-`K` bind-group dispatch plans (`0` per-step `bg()` lookups on replay), and overlap
	 * `mapAsync` readbacks via `Promise.all`. Default `true`; set `false` for A/B benchmarks.
	 */
	useBakedPlan?: boolean;
	/**
	 * Fuse parallel subgroup router top-K selection with K-step expert tile planning into one 128-thread
	 * dispatch per visit (`-48` dispatches/step, eliminates serial thread-0 `topK*E` loops and 14-barrier
	 * Hillis-Steele prefix sums; 0.0e+0 bit-exact). Default `true`; set `false` for A/B benchmarks.
	 */
	useFusedRouterTiles?: boolean;
	/**
	 * On exact 32-lane subgroup adapters (`sgMin === 32 && sgMax === 32`), run one 32-lane subgroup per
	 * token in parallel (`@workgroup_size(32 * K)` via `@builtin(subgroup_invocation_id)`/`subgroup_id`):
	 * zero barriers during top-K, 1 barrier total for K>1 (0 for K=1), bit-exact `firstPair` tile padding.
	 * Default `true`; set `false` for A/B benchmarks.
	 */
	useParSg32Router?: boolean;
	/**
	 * On exact 32-lane subgroup adapters (`sgMin === 32 && sgMax === 32`), batch all K tokens through
	 * MessageGate Down in a single dispatch, reading `DownW` once instead of K times (`0 < gateRank <= 64`,
	 * 0.0e+0 bit-exact vs unbatched `SPEC_MSG_DOWN_WGSL`). Default `true`; set `false` for A/B benchmarks.
	 */
	useKBatchedMsgDown?: boolean;
	/**
	 * With Q3_G64 experts, launch the gate-up/down expert matmuls as direct grid-stride dispatches
	 * (`gateUpDirect`/`downDirect`, fixed `min(maxTiles, 24)` tile rows; each workgroup loops over
	 * `TileArgs[1]` tiles) instead of `dispatchWorkgroupsIndirect`. Same per-tile arithmetic, so outputs are
	 * bit-identical; it skips Chrome's per-call indirect validation (~13 µs each, 96 calls per verify).
	 * Default `true`; set `false` for A/B benchmarks.
	 */
	useDirectQ3Moe?: boolean;
	/**
	 * Submit the baked `forwardVerifyBatch` / `forwardVerifyTree` plan in this many `queue.submit()` calls instead of one (same commands,
	 * same order, so outputs are bit-identical). The GPU starts on the first piece while the browser is still
	 * translating the rest. Integer in 1..16; default `1` (single submit). With more than one piece `gpuMs` runs
	 * from the start of the first piece to the end of the last (each piece carries its own timestamp pair), and an
	 * encoding error after the first piece leaves earlier pieces (and `preCommandBuffers`) submitted.
	 */
	verifySubmitChunks?: number;
	/**
	 * Submit each `prefillWide` chunk in this many `queue.submit()` calls instead of one, split between layer visits
	 * (same commands, same order, so outputs are bit-identical). macOS ends a command buffer that runs too long
	 * (`kIOGPUCommandBufferCallbackErrorTimeout`), and a 512-token chunk takes 0.7-1 s on an M5 Max, so several times
	 * that on a 10-core GPU or deep into a long context. Integer in 1..16; default `8`. `gpuMs` then runs from the
	 * start of the first piece to the end of the last, gaps included.
	 */
	wideSubmitChunks?: number;
	/**
	 * With Q3_G64 experts, use the coalesced 16-weight-per-lane hybrid TILE_M=8 kernels (`gateUpG16` L=32
	 * 128B full-cacheline Lo + `downG16` L=16 avoiding L=32 tail on I=1152; unmodified Lo/Hi/Sc buffers,
	 * 0-ULP batch-invariant across cnt=1..8, strict WGSL §15.5 fallback). Ignored when `useQ3FastTileM2` is true.
	 * Explicit opt-in: full-checkpoint fixed-K4 runs regressed with the new reduction/dispatch geometry.
	 * Defaults to `false`; mutable for 1-engine ABBA while end-to-end tuning continues.
	 */
	useQ3CoalescedG16?: boolean;
	/**
	 * With Q3_G64 experts, use the fast 64-thread `TILE_M=2` decode-once factored kernels (`gateUpM2`/`downM2`:
	 * 8-lane gateUp wgX=144, exact-divisor 4-lane down wgX=72, max 2 tokens/tile eliminating cnt=3..4 stragglers
	 * and register pressure; includes a WGSL §15.5 fallback).
	 * Experimental: factored arithmetic can change greedy output relative to the legacy kernel.
	 * Default `false`; opt in for parity checks and 1-loop ABBA comparisons.
	 */
	useQ3FastTileM2?: boolean;
	/**
	 * With Q3_G64 experts, use the 0-ULP bit-exact 32-thread 8-lane `TILE_M=2` kernels
	 * (`gateUpM2ExactDirect`/`downM2ExactDirect` or indirect `gateUpM2Exact`/`downM2Exact`,
	 * `@workgroup_size(8, 4, 1)` `wgX = 288` with `gridY = 32` (clamped by maxTiles) and WGSL §15.5 fallback). Eliminates
	 * `cnt = 3..8` register pressure and straggler tails while preserving bit-identical outputs.
	 * Ignored when `useQ3FastTileM2` or `useQ3CoalescedG16` is true. Default `true`; set `false` for ABBA.
	 */
	useQ3ExactTileM2?: boolean;
	/**
	 * When `useKBatchedMsgDown` is active on 32-wide subgroups, split each MessageGate down-projection row across
	 * 8 subgroups (`@workgroup_size(256)`, 1 WG per `(r, g)` -> `64` WGs on MLP / `192` WGs on Attn vs `16`/`48`,
	 * with WGSL §15.5 fallback). Preserves 0-ULP K=1 vs K=4 batch invariance; default `false` (opt-in until
	 * `SPEC_MSG_DOWN_WIDE_SG_WGSL` and published KV seeds adopt the same reduction order so `prefillWide` vs
	 * verify stays 0-ULP bit-identical); mutable for 1-engine ABBA.
	 */
	useSplitMsgDown?: boolean;
	/**
	 * When `useFusedVerifyOps` is active on 32-wide subgroups, split each small-row BF16 GEMM row (`rows <= 256`,
	 * e.g. 48 router GEMMs) across 4 subgroups (`@workgroup_size(128)`, 128 WGs x 4 sg vs 1 sg, with WGSL §15.5 fallback).
	 * Preserves 0-ULP K=1 vs K=4 batch invariance; default `false` (opt-in until `SPEC_ROUTER_SG_T8_WGSL` and
	 * published KV seeds adopt the same reduction order so `prefillWide` vs verify stays 0-ULP bit-identical);
	 * mutable for 1-engine ABBA.
	 */
	useSplitSmallRowGemm?: boolean;
	/**
	 * Enable 0-ULP K=1..8 verify dispatch fusion (-192 dispatches/step):
	 *   1. CurState-fused 1-barrier register-resident AttnRes (`SPEC_ATTN_RES_CUR_WGSL`), eliminating 96 `copyKH` dispatches.
	 *   2. Fused static SConv + residual add (`sconvStaticFwdAdd`) and direct boundary write to `residualBuf`, eliminating 88 `spec_add` + 8 boundary `copyKH` dispatches.
	 *   3. 128-WG `@workgroup_size(32, 1, 1)` R=1 BF16 GEMM (`specBf16SmallRowGemmWGSL`) for small-row GEMMs (`rows <= 256`, e.g. 48 router GEMMs).
	 *   4. 64-thread `@workgroup_size(32, 2, 1)` Q4_G64 dense & fused-attention GEMMs (`wgSubgroups = 2`, `rowsPerWg = 4`, with `rows > 262140` fallback to `wgSubgroups = 4`).
	 * Default `true`; set `false` for 1-engine ABBA vs legacy unfused verify dispatches.
	 */
	useFusedVerifyOps?: boolean;
	/** Opt in to the experimental wide-prefill auxiliary kernels. Defaults off. */
	useWideFastAux?: boolean;
	/**
	 * Fold MessageGate's input RMSNorm into AttnRes (h half) and a once-per-loop-pass dispatch (message half): 48 fewer
	 * dispatches and 2 added per step on the published model. Not bit-exact on all inputs; keep disabled pending isolation.
	 * Needs `useFusedVerifyOps` and the K-batched MessageGate Down. Default false.
	 */
	useFusedMsgPrep?: boolean;
	/** Fuse each sliding visit’s key and value short convolutions. Default false. */
	useFusedStaticKvSconv?: boolean;
	/**
	 * Accelerate KV35 `attnCore` verify path:
	 *   1. Uses 7-storage-buffer `kv35Pipes.prepSplit` reading Q/R directly from `fusedQgrsOutBuf` and K/V directly from
	 *      unified `kvConvOutBuf`, eliminating all 48 `spec_pack_kv35_prep` dispatches/step (0-ULP bit-exact).
	 *   2. Enables `kv35SharedPartial` (chunk = 32) + `parallelCombine` on all 40 sliding visits at every K: the legacy
	 *      partial rounds differently, so using it at K = 1 only would break K = 1 vs speculative parity.
	 * Default `true`; set `false` for 1-engine ABBA vs packed-prep + legacy sliding KV35.
	 */
	useKv35FastAttnCore?: boolean;
	/**
	 * With opt-in `moeFormat === "q25"`, use the fast 64-thread `TILE_M=2` workgroup-SRAM LUT kernels
	 * (`gateUpM2Direct`/`downM2Direct` or indirect `gateUpM2`/`downM2`: 8-lane gateUp wgX=144, 4-lane down wgX=72,
	 * WGSL §15.5 subgroup guard). Default `true`; set `false` for 1-engine ABBA vs legacy `TILE_M=8` Q25.
	 */
	useQ25FastTileM2?: boolean;
	/**
	 * Accelerate `prefillWide` (`T = 16..512`, `kvFormat === "f16" | "kv35_hadamard"`, `denseFormat === "q4"`,
	 * `fuseAttnProjections`) with zero-transpose vectorized Q4_G64 prefill dense GEMMs, tiled BF16 router GEMM,
	 * T-wide MessageGate/AttnRes and SConv/reduce/add dispatches, paired with zero-subgroup 2D FlashAttention-2
	 * (`BQ=32`) on `f16` KV, or tiled `BQ=32` KV35 FlashAttention-2 on both global and linearized sliding visits for `kv35_hadamard` KV while preserving
	 * the `W + 8` sliding KV ring. Default `true`; set `false` for 1-engine ABBA vs Step 1 per-lane K=8 prefill.
	 */
	useFastWidePrefill?: boolean;
	/**
	 * When `useFastWidePrefill` is active and `shader-f16` is available, stage Q4_G64 prefill GEMM tiles in f16
	 * (`BK=32`, ~2e-4–3e-4 per projection) instead of pure f32 (`BK=16`, ~1e-7–1e-6 parity). Default `false` for
	 * maximum greedy parity; set `true` for opt-in ABBA comparison.
	 */
	useQ4PrefillF16?: boolean;
	/**
	 * When `shader-f16` is available and `T >= 128` in `prefillWide`, use 2D shared-memory `vec4<f16>` `BK=64`
	 * Q3_G64 prefill MoE GEMMs (`TILE_M=8` for `T=128..248`, `TILE_M=32` for `T>=256`, per-group f32 flush,
	 * ~6e-4 parity vs `q3_kstep`). Default `false` (it changed graded answers, #9422/#9453); set `true` to opt in. Mutable for 1-engine ABBA.
	 */
	useQ3PrefillF16?: boolean;
	/**
	 * When `shader-f16` and >= 17,792 B workgroup storage are available and `T >= 128` in `prefillWide`, use 2D
	 * `BK=64` Q3_G64 prefill MoE GEMMs with lossless `vec4<f32>` activation staging (`smX`) and exact `vec4<f16>` Q3
	 * unit weights (`TILE_M=8` for `T=128..248`, `TILE_M=32` for `T>=256`, ~5e-6 parity vs `q3_kstep`, ~500x tighter
	 * than `useQ3PrefillF16`). Default `false` (opt-in pending full-checkpoint graded check); mutable for 1-engine ABBA.
	 */
	useQ3PrefillF32X?: boolean;
	/**
	 * In `prefillWide` with `T >= 64` on 32-wide subgroups, run the Q3 experts four rows per thread. Output is
	 * bit-identical to the stock kernels. Default `true`; mutable for A/B.
	 */
	useQ3PrefillRows4?: boolean;
	/**
	 * When `useFastWidePrefill` is active in `prefillWide`, collapse the 4-dispatch post-MoE epilogue
	 * (`reduceTokens` -> `sconvStaticFwd` -> 3-row conv-state copy -> `add`) into a single race-free
	 * 16-row strip kernel (`PREFILL_MOE_SCONV_RES_STRIP_WGSL`, 0-ULP parity). Default `true`; mutable for 1-engine ABBA.
	 */
	usePrefillMoeStripFusion?: boolean;
	/**
	 * When `useFastWidePrefill` is active in `prefillWide`, collapse the 3-dispatch post-attention epilogue
	 * (`sconvStaticFwd` -> 3-row conv-state copy -> boundary copy or residual `add`) into a single race-free
	 * 16-row strip kernel (`PREFILL_SCONV_RES_STRIP_WGSL`, 0-ULP parity). Default `true`; mutable for 1-engine ABBA.
	 */
	usePrefillAttnStripFusion?: boolean;
	/** Hard limit on cached positions. Existing eager-allocation behavior is unchanged by default. */
	maxGlobalPositions?: number;
	/** Allocate global KV and attention scratch for this many positions initially, doubling on demand up to the hard limit. */
	initialGlobalPositions?: number;
	maxBankBytes?: number;
	messageGateDownPolicy?: "stored_bf16" | "float32";
	useOpfsCache?: boolean;
	cacheKey?: string;
	onProgress?: (p: SafetensorsStreamProgress) => void;
}

export type InklingSpecStage =
	| "embed"
	| "crossPass"
	| "attnIn"
	| "attnDense"
	| "attnCore"
	| "mlpIn"
	| "moe"
	| "unembed"
	| "drafterCommitCompute";

type GpuTapCommit = Pick<InklingDFlareDrafter, "device" | "encodeCommitFromGpu" | "advanceContext">;
export type GpuTreeTapCommit = Pick<InklingDFlash2Drafter, "device" | "encodeCommitTreeFromGpu" | "advanceContext" | "reset">;

export interface InklingVerifyTreeGpuInput {
	width: number;
	tokens: GPUBuffer;
	parents: GPUBuffer;
	meta: GPUBuffer;
}

export interface InklingVerifyTreeCpuInput {
	tokenIds: readonly number[];
	parents: readonly number[];
}

export type InklingVerifyTreeInput = InklingVerifyTreeGpuInput | InklingVerifyTreeCpuInput;

export interface InklingVerifyTreeOptions {
	/** Cancel before encoding, including while growing the cache. Submitted trees still finish. */
	signal?: Pick<AbortSignal, "throwIfAborted">;
	readLogits?: boolean;
	readTaps?: boolean;
	/** Commit winning tree branch taps on GPU via `InklingDFlash2Drafter.encodeCommitTreeFromGpu`. */
	gpuTreeTapCommit?: GpuTreeTapCommit;
	/**
	 * Optional pre-encoded command buffers (e.g. from `InklingDFlash2Drafter.encodeDraftTree`) to submit
	 * strictly before verification in the same atomic `device.queue.submit()` call. Never submitted if
	 * validation or encoding throws prior to submission.
	 */
	preCommandBuffers?: readonly GPUCommandBuffer[];
	readGpuMs?: boolean;
}

export interface InklingVerifyTreeResult {
	/** False if a GPU-resident tree descriptor failed on-GPU validation (all KV/SConv commits were zero-write no-ops). */
	completed: boolean;
	basePos: number;
	width: number;
	winnerRow: number;
	winnerMask: number;
	accepted: number;
	committed: number;
	nextAnchor: number;
	newPosition: number;
	emittedTokens: number[];
	gpuMs: number | null;
	wallMs: number;
	logits?: Float32Array;
	taps?: Map<number, Float32Array>;
}

function destroyResourceSafely(resource: { destroy(): void } | null | undefined): void {
	try {
		resource?.destroy();
	} catch {
		// Isolate GPU resource teardown so one failing handle cannot leak remaining VRAM or mask primary errors.
	}
}

class GlobalKvGrewDuringExport extends Error {
	constructor() {
		super("InklingSpecEngine: global KV grew during export");
	}
}

function unmapBufferSafely(buf: GPUBuffer | null | undefined): void {
	try {
		if (buf && buf.mapState !== "unmapped") buf.unmap();
	} catch {
		// Isolate unmap cleanup so subsequent buffers still unmap/destroy cleanly and primary errors are preserved.
	}
}

function startMapRead(buf: GPUBuffer): Promise<void> {
	const p = Promise.resolve(buf.mapAsync(GPUMapMode.READ));
	p.catch(() => {});
	return p;
}

function abortReason(signal?: AbortSignal): unknown {
	return signal?.reason !== undefined ? signal.reason : new DOMException("The operation was aborted.", "AbortError");
}

function cancelResponseBodySafely(response: Response | null | undefined, signal?: AbortSignal): void {
	try {
		const body = response?.body;
		if (body && !body.locked) void body.cancel(signal?.aborted ? abortReason(signal) : undefined).catch(() => {});
	} catch {
		// Best-effort response body cleanup; never mask primary error.
	}
}

function raceAbort<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
	if (!signal) return promise;
	if (signal.aborted) {
		promise.catch(() => {});
		return Promise.reject(abortReason(signal));
	}
	return new Promise<T>((resolve, reject) => {
		let settled = false;
		const onAbort = () => {
			if (settled) return;
			settled = true;
			promise.catch(() => {});
			reject(abortReason(signal));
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
				reject(signal.aborted ? abortReason(signal) : err);
			},
		);
	});
}

async function fetchWithAbort(
	input: RequestInfo | URL,
	init: RequestInit | undefined,
	signal?: AbortSignal,
): Promise<Response> {
	if (signal?.aborted) throw abortReason(signal);
	let settled = false;
	const reqInit: RequestInit | undefined = signal ? { ...init, signal } : init;
	const fetchP = new Promise<Response>((resolve, reject) => {
		try {
			Promise.resolve(fetch(input, reqInit)).then(resolve, reject);
		} catch (err) {
			reject(err);
		}
	});
	fetchP.then(
		(lateRes) => {
			if (!settled && signal?.aborted) cancelResponseBodySafely(lateRes, signal);
		},
		() => {},
	);
	const response = await raceAbort(fetchP, signal);
	settled = true;
	if (signal?.aborted) {
		cancelResponseBodySafely(response, signal);
		throw abortReason(signal);
	}
	return response;
}

async function readBodyWithAbort(
	body: ReadableStream<Uint8Array>,
	signal: AbortSignal | undefined,
	onChunk: (chunk: Uint8Array) => void,
): Promise<void> {
	const reader = body.getReader();
	let complete = false;
	let cancelled = false;
	const cancelOnce = () => {
		if (cancelled) return;
		cancelled = true;
		try {
			void reader.cancel(signal?.aborted ? abortReason(signal) : undefined).catch(() => {});
		} catch {
			// Best-effort reader cancellation.
		}
	};
	const onAbort = () => cancelOnce();
	if (signal) {
		if (signal.aborted) {
			cancelOnce();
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
			const next = await raceAbort(reader.read(), signal);
			if (signal?.aborted) throw abortReason(signal);
			if (next.done) {
				complete = true;
				break;
			}
			if (next.value && next.value.byteLength > 0) onChunk(next.value);
		}
	} finally {
		signal?.removeEventListener("abort", onAbort);
		// A stalled cancellation must not delay releasing GPU buffers or aborting startup.
		if (!complete) cancelOnce();
		try {
			reader.releaseLock();
		} catch {
			// Best-effort lock release; never mask primary error.
		}
	}
}

async function readResponseTextWithAbort(response: Response, signal?: AbortSignal): Promise<string> {
	if (signal?.aborted) {
		cancelResponseBodySafely(response, signal);
		throw abortReason(signal);
	}
	if (!response.body) {
		const text = await raceAbort(response.text(), signal);
		if (signal?.aborted) throw abortReason(signal);
		return text;
	}
	const decoder = new TextDecoder();
	let text = "";
	await readBodyWithAbort(response.body, signal, (chunk) => {
		text += decoder.decode(chunk, { stream: true });
	});
	return text + decoder.decode();
}

function waitQueueWorkDone(device: GPUDevice, signal?: AbortSignal): Promise<void> {
	signal?.throwIfAborted();
	const done = Promise.resolve(device.queue.onSubmittedWorkDone());
	return raceAbort(done, signal);
}

interface TreeVerifyResources {
	treePipes: DFlashTreePipelines;
	kv35TreePipes: InklingKv35TreePipelines | null;
	f16Q8TreePipes: DFlashTreeAttentionPipelines | null;
	packedKvCommitPipe: GPUComputePipeline | null;
	parentsBuf: GPUBuffer;
	metaBuf: GPUBuffer;
	acceptStateBuf: GPUBuffer;
	acceptReadBuf: GPUBuffer;
	kvStageA: GPUBuffer;
	kvStageB: GPUBuffer;
	stageStrideA: number;
	stageStrideB: number;
	stageSliceSizeA: number;
	stageSliceSizeB: number;
	extraScratch: { chunks: number; pm: GPUBuffer; pl: GPUBuffer; po: GPUBuffer } | null;
}

export interface InklingVerifyBatchResult {
	basePos: number;
	numTokens: number;
	accepted: number;
	committed: number;
	nextAnchor: number;
	newPosition: number;
	targetTokens: number[];
	emittedTokens: number[];
	gpuMs: number | null;
	stageGpuMs?: Partial<Record<InklingSpecStage, number>>;
	wallMs: number;
	logits?: Float32Array;
	taps?: Map<number, Float32Array>;
}

export interface InklingDrafterFn {
	(ctx: {
		anchorToken: number;
		position: number;
		maxDraft: number;
		stepIndex: number;
		engine: InklingSpecEngine;
	}): Promise<number[]> | number[];
}

export interface InklingSpecGenerateResult {
	promptTokens: number[];
	generatedTokens: number[];
	steps: number;
	totalDrafted: number;
	totalAccepted: number;
	meanCommittedPerStep: number;
	acceptanceRate: number;
	prefillMs: number;
	decodeWallMs: number;
	decodeGpuMs: number | null;
	decodeTokPerSec: number;
}

interface BufferSlice {
	buffer: GPUBuffer;
	offset: number;
	size: number;
}

interface Q3ExpertBuffers {
	lo: GPUBuffer;
	hi: GPUBuffer;
	scales: GPUBuffer;
}

interface Q25ExpertBuffers {
	packed: GPUBuffer;
	scales: GPUBuffer;
}

interface SpecLayerWeights {
	isSliding: boolean;
	mode: "nvfp4" | "mxfp8";
	relExtent: number;
	attnQuery: BufferSlice | null;
	mlpQuery: BufferSlice;
	attnNormBf16: BufferSlice | null;
	attnNormF32Buf: GPUBuffer; // [Q * H] f32
	mlpNormF32Buf: GPUBuffer; // [H] f32
	qkvNormBf16Buf: GPUBuffer | null; // [H] (sliding) or [3*H] (global) packed bf16
	mlpNormBf16: BufferSlice;
	wq: BufferSlice;
	wGate: BufferSlice;
	wr: BufferSlice;
	wSink: BufferSlice;
	wk: BufferSlice;
	wv: BufferSlice;
	wo: BufferSlice;
	qScaleF32Buf: GPUBuffer;
	relScaleF32Buf: GPUBuffer;
	prepScalesF32Buf: GPUBuffer | null;
	relTableF32Buf: GPUBuffer;
	attnSconvW: BufferSlice;
	mlpSconvW: BufferSlice;
	kSconvStaticW: BufferSlice | null;
	vSconvStaticW: BufferSlice | null;
	kDynStaticW: BufferSlice | null;
	kDynProj: BufferSlice | null;
	vDynStaticW: BufferSlice | null;
	vDynProj: BufferSlice | null;
	ctrl3DownBuf: GPUBuffer | null;
	ctrl3ForgetBuf: GPUBuffer | null;
	ctrl3GainBuf: GPUBuffer | null;
	ctrlMlpDownBuf: GPUBuffer | null;
	ctrlMlpForgetBuf: GPUBuffer | null;
	ctrlMlpGainBuf: GPUBuffer | null;
	routerWeight: BufferSlice;
	routerBias: BufferSlice;
	w13Weight?: BufferSlice;
	w13Scales?: BufferSlice;
	w13ExpertScalesBuf: GPUBuffer | null;
	w13ExpertScalesKey: string;
	w2Weight?: BufferSlice;
	w2Scales?: BufferSlice;
	w2ExpertScalesBuf: GPUBuffer | null;
	w2ExpertScalesKey: string;
	q3W13?: Q3ExpertBuffers;
	q3W2?: Q3ExpertBuffers;
	q25W13?: Q25ExpertBuffers;
	q25W2?: Q25ExpertBuffers;
}

interface SpecVisitCache {
	isSliding: boolean;
	ring: number;
	slots: number;
	slotA: GPUBuffer; // f16 K or quantized KVData
	slotB: GPUBuffer; // f16 V or quantized KVMeta
	prepQrParamsBuf: GPUBuffer;
	prepKvParamsBuf: GPUBuffer;
	attnParamsBuf: GPUBuffer;
	moePlanParamsBuf: GPUBuffer;
}

type BakedDispatchOp =
	| {
			kind: "direct";
			pipe: GPUComputePipeline;
			bg: GPUBindGroup;
			x: number;
			y: number;
			z: number;
			dynY?: "sliding" | "global";
	  }
	| {
			kind: "indirect";
			pipe: GPUComputePipeline;
			bg: GPUBindGroup;
			indirectBuf: GPUBuffer;
			indirectOffset: number;
	  };

interface SpecBakedPlan {
	mainOps: BakedDispatchOp[];
	commitOps: BakedDispatchOp[];
	attnGemmDispatches: number;
	totalGemmDispatches: number;
}

const alignUp4 = (n: number) => Math.ceil(n / 4) * 4;

function toOwnedArrayBuffer(view: ArrayBufferView): ArrayBuffer {
	const ab = new ArrayBuffer(alignUp4(view.byteLength));
	new Uint8Array(ab).set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
	return ab;
}

function f32BytesToF32(raw: Uint8Array): Float32Array {
	const ab = new ArrayBuffer(raw.byteLength);
	new Uint8Array(ab).set(raw);
	return new Float32Array(ab);
}

// ---------------------------------------------------------------------------
// Batched K = 1..8 WGSL Shaders (All <= 7 Storage Buffers/Stage)
// ---------------------------------------------------------------------------

// One logical row is 32 consecutive local invocations, even if a physical subgroup is smaller or larger.
// Used only by uniform scalar sums in 32x(1,2,4) and 128x1 workgroups. The final barrier protects
// the result from a following sum reusing the same scratch, including paired rows of a GEMM.
const SPEC_ROW_SUM_WGSL = /* wgsl */ `
var<workgroup> specRow: array<f32, 128>;
fn specRowSum(lid: vec3<u32>, x: f32) -> f32 {
	let i = lid.x + 32u * lid.y;
	let lane = i & 31u;
	specRow[i] = x;
	workgroupBarrier();
	for (var stride = 16u; stride > 0u; stride >>= 1u) {
		if (lane < stride) { specRow[i] += specRow[i + stride]; }
		workgroupBarrier();
	}
	let result = specRow[i - lane];
	workgroupBarrier();
	return result;
}
`;

const BF16_HELPERS_WGSL = /* wgsl */ `
fn unpack_bf16_lo(w: u32) -> f32 { return bitcast<f32>(w << 16u); }
fn unpack_bf16_hi(w: u32) -> f32 { return bitcast<f32>(w & 0xffff0000u); }
fn round_bf16_f32(x: f32) -> f32 {
	let u = bitcast<u32>(x);
	let lsb = (u >> 16u) & 1u;
	let r = u + 0x7fffu + lsb;
	return bitcast<f32>(r & 0xffff0000u);
}
`;

/** 1. Batched K=1..8 BF16 Embed Gather + RMSNorm -> Out[K, H]. Storage: 4. */
const SPEC_EMBED_NORM_WGSL = /* wgsl */ `enable subgroups;
struct EmbedParams { numTokens: u32, hidden: u32, vocab: u32, eps: f32 }
@group(0) @binding(0) var<uniform> p: EmbedParams;
@group(0) @binding(1) var<storage, read> Tokens: array<u32>;
@group(0) @binding(2) var<storage, read> EmbedW: array<u32>;
@group(0) @binding(3) var<storage, read> NormW: array<u32>;
@group(0) @binding(4) var<storage, read_write> Out: array<f32>;
${BF16_HELPERS_WGSL}
var<workgroup> shSs: array<f32, 4>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let k = wg.x;
	if (k >= p.numTokens) { return; }
	let tid = lid.x;
	let H = p.hidden;
	let pairs = H >> 1u;
	let raw = Tokens[k];
	let tok = select(0u, raw, raw < p.vocab);
	let eBase = tok * pairs;

	var ss = 0.0;
	for (var i = tid; i < pairs; i += 128u) {
		let w = EmbedW[eBase + i];
		let a = unpack_bf16_lo(w);
		let b = unpack_bf16_hi(w);
		ss += a * a + b * b;
	}
	let sgSum = subgroupAdd(ss);
	if ((tid & 31u) == 0u) { shSs[tid >> 5u] = sgSum; }
	workgroupBarrier();
	let tot = shSs[0] + shSs[1] + shSs[2] + shSs[3];
	let inv = inverseSqrt(tot / f32(H) + p.eps);

	let outBase = k * H;
	for (var i = tid; i < pairs; i += 128u) {
		let w = EmbedW[eBase + i];
		let nw = NormW[i];
		Out[outBase + i * 2u] = unpack_bf16_lo(w) * inv * unpack_bf16_lo(nw);
		Out[outBase + i * 2u + 1u] = unpack_bf16_hi(w) * inv * unpack_bf16_hi(nw);
	}
}`;

/** 2. Batched K=1..8 Weighted BF16 RMSNorm -> Out[K, H]. Storage: 3. */
const SPEC_RMSNORM_BF16_WGSL = /* wgsl */ `enable subgroups;
struct RmsParams { numTokens: u32, hidden: u32, _p0: u32, eps: f32 }
@group(0) @binding(0) var<uniform> p: RmsParams;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> NormW: array<u32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;
${BF16_HELPERS_WGSL}
var<workgroup> shSs: array<f32, 4>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let k = wg.x;
	if (k >= p.numTokens) { return; }
	let tid = lid.x;
	let H = p.hidden;
	let base = k * H;
	var ss = 0.0;
	for (var i = tid; i < H; i += 128u) {
		let v = X[base + i];
		ss += v * v;
	}
	let sgSum = subgroupAdd(ss);
	if ((tid & 31u) == 0u) { shSs[tid >> 5u] = sgSum; }
	workgroupBarrier();
	let inv = inverseSqrt((shSs[0] + shSs[1] + shSs[2] + shSs[3]) / f32(H) + p.eps);

	let pairs = H >> 1u;
	for (var i = tid; i < pairs; i += 128u) {
		let nw = NormW[i];
		Out[base + i * 2u] = X[base + i * 2u] * inv * unpack_bf16_lo(nw);
		Out[base + i * 2u + 1u] = X[base + i * 2u + 1u] * inv * unpack_bf16_hi(nw);
	}
}`;

/**
 * 3. Vectorized vec4 Batched K=1..8 AttnRes (barriers before reduction reads and storage reuse).
 *    Reads Blocks[s * maxK * H + k * H + i] for s in 0..S-1, Queries[q * H + i], NormW[q * H + i].
 *    Dispatched (Q, K, 1), @workgroup_size(128). Storage: 4.
 */
export const SPEC_ATTN_RES_WGSL = /* wgsl */ `enable subgroups;
struct AttnResParams { numTokens: u32, maxK: u32, numStates: u32, numQueries: u32, hidden: u32, hasNorm: u32, _p0: u32, eps: f32 }
@group(0) @binding(0) var<uniform> p: AttnResParams;
@group(0) @binding(1) var<storage, read> Blocks: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> Queries: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> NormW: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Out: array<vec4<f32>>;

var<workgroup> shRedSs: array<f32, 4>;
var<workgroup> shRedDot: array<f32, 4>;
var<workgroup> shInv: array<f32, 16>;
var<workgroup> shWt: array<f32, 16>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let q = wg.x;
	let k = wg.y;
	if (q >= p.numQueries || k >= p.numTokens) { return; }
	let tid = lid.x;
	let H = p.hidden;
	let H4 = H >> 2u;
	let S = p.numStates;
	let blockStride4 = p.maxK * H4;
	let qOff4 = q * H4;
	let scale = inverseSqrt(f32(H));

	var maxSc = -3.4028234e38;
	for (var s = 0u; s < S; s++) {
		let sBase4 = s * blockStride4 + k * H4;
		var ss = 0.0;
		var dotv = 0.0;
		for (var i = tid; i < H4; i += 128u) {
			let v = Blocks[sBase4 + i];
			ss += dot(v, v);
			dotv += dot(v, Queries[qOff4 + i]);
		}
		let sgSs = subgroupAdd(ss);
		let sgDot = subgroupAdd(dotv);
		if ((tid & 31u) == 0u) {
			shRedSs[tid >> 5u] = sgSs;
			shRedDot[tid >> 5u] = sgDot;
		}
		workgroupBarrier();
		let inv = inverseSqrt((shRedSs[0] + shRedSs[1] + shRedSs[2] + shRedSs[3]) / f32(H) + p.eps);
		let sc = (shRedDot[0] + shRedDot[1] + shRedDot[2] + shRedDot[3]) * inv * scale;
		if (tid == 0u) {
			shInv[s] = inv;
			shWt[s] = sc;
		}
		maxSc = max(maxSc, sc);
		// All subgroups must finish reading before the next state overwrites the reduction.
		workgroupBarrier();
	}
	workgroupBarrier();

	if (tid == 0u) {
		var wSum = 0.0;
		for (var s = 0u; s < S; s++) {
			let e = exp(shWt[s] - maxSc);
			shWt[s] = e;
			wSum += e;
		}
		let invSum = 1.0 / wSum;
		for (var s = 0u; s < S; s++) {
			shWt[s] = shWt[s] * invSum * shInv[s];
		}
	}
	workgroupBarrier();

	let outBase4 = q * blockStride4 + k * H4;
	if (p.hasNorm == 0u) {
		for (var i = tid; i < H4; i += 128u) {
			var acc = vec4<f32>(0.0);
			for (var s = 0u; s < S; s++) {
				acc += shWt[s] * Blocks[s * blockStride4 + k * H4 + i];
			}
			Out[outBase4 + i] = acc;
		}
	} else {
		var ssOut = 0.0;
		for (var i = tid; i < H4; i += 128u) {
			var acc = vec4<f32>(0.0);
			for (var s = 0u; s < S; s++) {
				acc += shWt[s] * Blocks[s * blockStride4 + k * H4 + i];
			}
			Out[outBase4 + i] = acc;
			ssOut += dot(acc, acc);
		}
		let sgSs = subgroupAdd(ssOut);
		if ((tid & 31u) == 0u) { shRedSs[tid >> 5u] = sgSs; }
		workgroupBarrier();
		let invOut = inverseSqrt((shRedSs[0] + shRedSs[1] + shRedSs[2] + shRedSs[3]) / f32(H) + p.eps);
		for (var i = tid; i < H4; i += 128u) {
			Out[outBase4 + i] = Out[outBase4 + i] * invOut * NormW[qOff4 + i];
		}
	}
}`;

/**
 * 3b. CurState-fused 1-barrier register-resident Batched K=1..8 Block AttnRes + optional RMSNorm.
 *     Reads historical states `0..S-2` from `Blocks` (stride `maxK * H4`) and state `S-1` directly from
 *     `CurState` (stride `H4`), eliminating 96 `copyKH` dispatches/step while preserving bit-exact output
 *     (identical left-to-right subgroup reduction order and query-major `maxK`-strided `Out`).
 *     Fast register-resident path for `H4 <= 640` (`H <= 2560`) with general fallback for `H4 > 640`.
 *     Dispatched (Q, K, 1), @workgroup_size(128). Storage: 5.
 */
/** `emitHNorm` (no NormW, H <= 2560 only) also writes MessageGate's normalized h half to HNorm[k, q, H]. */
function specAttnResCurWGSL(emitHNorm = false): string {
	return /* wgsl */ `enable subgroups;
struct AttnResParams { numTokens: u32, maxK: u32, numStates: u32, numQueries: u32, hidden: u32, hasNorm: u32, bf16Down: u32, eps: f32 }
@group(0) @binding(0) var<uniform> p: AttnResParams;
@group(0) @binding(1) var<storage, read> Blocks: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> CurState: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> Queries: array<vec4<f32>>;
${emitHNorm ? `@group(0) @binding(4) var<storage, read_write> HNorm: array<f32>;
${BF16_HELPERS_WGSL}
var<workgroup> shV: array<vec4<f32>, 640>;` : `@group(0) @binding(4) var<storage, read> NormW: array<vec4<f32>>;`}
@group(0) @binding(5) var<storage, read_write> Out: array<vec4<f32>>;

var<workgroup> shRedSs: array<f32, 64>;
var<workgroup> shRedDot: array<f32, 64>;
var<workgroup> shInv: array<f32, 16>;
var<workgroup> shWt: array<f32, 16>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let q = wg.x;
	let k = wg.y;
	if (q >= p.numQueries || k >= p.numTokens) { return; }
	let tid = lid.x;
	let H = p.hidden;
	let H4 = H >> 2u;
	let S = p.numStates;
	let lastS = S - 1u;
	let blockStride4 = p.maxK * H4;
	let kOff4 = k * H4;
	let qOff4 = q * H4;
	let outBase4 = q * blockStride4 + kOff4;
	let scale = inverseSqrt(f32(H));

	if (H4 <= 640u) {
		let i0 = tid;
		let i1 = tid + 128u;
		let i2 = tid + 256u;
		let i3 = tid + 384u;
		let i4 = tid + 512u;
		let v0 = i0 < H4;
		let v1 = i1 < H4;
		let v2 = i2 < H4;
		let v3 = i3 < H4;
		let v4 = i4 < H4;
		var q0 = vec4<f32>(0.0);
		var q1 = vec4<f32>(0.0);
		var q2 = vec4<f32>(0.0);
		var q3 = vec4<f32>(0.0);
		var q4 = vec4<f32>(0.0);
		if (v0) { q0 = Queries[qOff4 + i0]; }
		if (v1) { q1 = Queries[qOff4 + i1]; }
		if (v2) { q2 = Queries[qOff4 + i2]; }
		if (v3) { q3 = Queries[qOff4 + i3]; }
		if (v4) { q4 = Queries[qOff4 + i4]; }

		for (var s = 0u; s < S; s++) {
			var ss = 0.0;
			var dotv = 0.0;
			if (s < lastS) {
				let sBase4 = s * blockStride4 + kOff4;
				if (v0) { let v = Blocks[sBase4 + i0]; ss += dot(v, v); dotv += dot(v, q0); }
				if (v1) { let v = Blocks[sBase4 + i1]; ss += dot(v, v); dotv += dot(v, q1); }
				if (v2) { let v = Blocks[sBase4 + i2]; ss += dot(v, v); dotv += dot(v, q2); }
				if (v3) { let v = Blocks[sBase4 + i3]; ss += dot(v, v); dotv += dot(v, q3); }
				if (v4) { let v = Blocks[sBase4 + i4]; ss += dot(v, v); dotv += dot(v, q4); }
			} else {
				if (v0) { let v = CurState[kOff4 + i0]; ss += dot(v, v); dotv += dot(v, q0); }
				if (v1) { let v = CurState[kOff4 + i1]; ss += dot(v, v); dotv += dot(v, q1); }
				if (v2) { let v = CurState[kOff4 + i2]; ss += dot(v, v); dotv += dot(v, q2); }
				if (v3) { let v = CurState[kOff4 + i3]; ss += dot(v, v); dotv += dot(v, q3); }
				if (v4) { let v = CurState[kOff4 + i4]; ss += dot(v, v); dotv += dot(v, q4); }
			}
			let sgSs = subgroupAdd(ss);
			let sgDot = subgroupAdd(dotv);
			if ((tid & 31u) == 0u) {
				let rIdx = s * 4u + (tid >> 5u);
				shRedSs[rIdx] = sgSs;
				shRedDot[rIdx] = sgDot;
			}
		}
		workgroupBarrier();

		if (tid == 0u) {
			var maxSc = -3.4028234e38;
			for (var s = 0u; s < S; s++) {
				let b = s * 4u;
				let inv = inverseSqrt((shRedSs[b] + shRedSs[b + 1u] + shRedSs[b + 2u] + shRedSs[b + 3u]) / f32(H) + p.eps);
				let sc = (shRedDot[b] + shRedDot[b + 1u] + shRedDot[b + 2u] + shRedDot[b + 3u]) * inv * scale;
				shInv[s] = inv;
				shWt[s] = sc;
				maxSc = max(maxSc, sc);
			}
			var wSum = 0.0;
			for (var s = 0u; s < S; s++) {
				let e = exp(shWt[s] - maxSc);
				shWt[s] = e;
				wSum += e;
			}
			let invSum = 1.0 / wSum;
			for (var s = 0u; s < S; s++) {
				shWt[s] = shWt[s] * invSum * shInv[s];
			}
		}
		workgroupBarrier();

		var a0 = vec4<f32>(0.0);
		var a1 = vec4<f32>(0.0);
		var a2 = vec4<f32>(0.0);
		var a3 = vec4<f32>(0.0);
		var a4 = vec4<f32>(0.0);
		for (var s = 0u; s < lastS; s++) {
			let w = shWt[s];
			let sBase4 = s * blockStride4 + kOff4;
			if (v0) { a0 += w * Blocks[sBase4 + i0]; }
			if (v1) { a1 += w * Blocks[sBase4 + i1]; }
			if (v2) { a2 += w * Blocks[sBase4 + i2]; }
			if (v3) { a3 += w * Blocks[sBase4 + i3]; }
			if (v4) { a4 += w * Blocks[sBase4 + i4]; }
		}
		{
			let w = shWt[lastS];
			if (v0) { a0 += w * CurState[kOff4 + i0]; }
			if (v1) { a1 += w * CurState[kOff4 + i1]; }
			if (v2) { a2 += w * CurState[kOff4 + i2]; }
			if (v3) { a3 += w * CurState[kOff4 + i3]; }
			if (v4) { a4 += w * CurState[kOff4 + i4]; }
		}

${emitHNorm ? /* wgsl */ `		// Same per-lane element order as SPEC_MSG_PREP_WGSL, so the norm is bit-identical.
		if (v0) { Out[outBase4 + i0] = a0; shV[i0] = a0; }
		if (v1) { Out[outBase4 + i1] = a1; shV[i1] = a1; }
		if (v2) { Out[outBase4 + i2] = a2; shV[i2] = a2; }
		if (v3) { Out[outBase4 + i3] = a3; shV[i3] = a3; }
		if (v4) { Out[outBase4 + i4] = a4; shV[i4] = a4; }
		workgroupBarrier();
		var ssH = 0.0;
		for (var i = tid; i < H; i += 128u) { let v = shV[i >> 2u][i & 3u]; ssH += v * v; }
		let sgH = subgroupAdd(ssH);
		if ((tid & 31u) == 0u) { shRedSs[tid >> 5u] = sgH; }
		workgroupBarrier();
		let invH = inverseSqrt((shRedSs[0] + shRedSs[1] + shRedSs[2] + shRedSs[3]) / f32(H) + p.eps);
		let hBase = (k * p.numQueries + q) * H;
		for (var i = tid; i < H; i += 128u) {
			let v = shV[i >> 2u][i & 3u] * invH;
			HNorm[hBase + i] = select(v, round_bf16_f32(v), p.bf16Down != 0u);
		}
` : /* wgsl */ `		if (p.hasNorm == 0u) {
			if (v0) { Out[outBase4 + i0] = a0; }
			if (v1) { Out[outBase4 + i1] = a1; }
			if (v2) { Out[outBase4 + i2] = a2; }
			if (v3) { Out[outBase4 + i3] = a3; }
			if (v4) { Out[outBase4 + i4] = a4; }
		} else {
			var ssOut = 0.0;
			if (v0) { ssOut += dot(a0, a0); }
			if (v1) { ssOut += dot(a1, a1); }
			if (v2) { ssOut += dot(a2, a2); }
			if (v3) { ssOut += dot(a3, a3); }
			if (v4) { ssOut += dot(a4, a4); }
			let sgSs = subgroupAdd(ssOut);
			if ((tid & 31u) == 0u) { shRedSs[tid >> 5u] = sgSs; }
			workgroupBarrier();
			let invOut = inverseSqrt((shRedSs[0] + shRedSs[1] + shRedSs[2] + shRedSs[3]) / f32(H) + p.eps);
			if (v0) { Out[outBase4 + i0] = a0 * invOut * NormW[qOff4 + i0]; }
			if (v1) { Out[outBase4 + i1] = a1 * invOut * NormW[qOff4 + i1]; }
			if (v2) { Out[outBase4 + i2] = a2 * invOut * NormW[qOff4 + i2]; }
			if (v3) { Out[outBase4 + i3] = a3 * invOut * NormW[qOff4 + i3]; }
			if (v4) { Out[outBase4 + i4] = a4 * invOut * NormW[qOff4 + i4]; }
		}
`}		return;
	}

	// General fallback for H4 > 640 (H > 2560)
	for (var s = 0u; s < S; s++) {
		var ss = 0.0;
		var dotv = 0.0;
		if (s < lastS) {
			let sBase4 = s * blockStride4 + kOff4;
			for (var i = tid; i < H4; i += 128u) {
				let v = Blocks[sBase4 + i];
				ss += dot(v, v);
				dotv += dot(v, Queries[qOff4 + i]);
			}
		} else {
			for (var i = tid; i < H4; i += 128u) {
				let v = CurState[kOff4 + i];
				ss += dot(v, v);
				dotv += dot(v, Queries[qOff4 + i]);
			}
		}
		let sgSs = subgroupAdd(ss);
		let sgDot = subgroupAdd(dotv);
		if ((tid & 31u) == 0u) {
			let rIdx = s * 4u + (tid >> 5u);
			shRedSs[rIdx] = sgSs;
			shRedDot[rIdx] = sgDot;
		}
	}
	workgroupBarrier();

	if (tid == 0u) {
		var maxSc = -3.4028234e38;
		for (var s = 0u; s < S; s++) {
			let b = s * 4u;
			let inv = inverseSqrt((shRedSs[b] + shRedSs[b + 1u] + shRedSs[b + 2u] + shRedSs[b + 3u]) / f32(H) + p.eps);
			let sc = (shRedDot[b] + shRedDot[b + 1u] + shRedDot[b + 2u] + shRedDot[b + 3u]) * inv * scale;
			shInv[s] = inv;
			shWt[s] = sc;
			maxSc = max(maxSc, sc);
		}
		var wSum = 0.0;
		for (var s = 0u; s < S; s++) {
			let e = exp(shWt[s] - maxSc);
			shWt[s] = e;
			wSum += e;
		}
		let invSum = 1.0 / wSum;
		for (var s = 0u; s < S; s++) {
			shWt[s] = shWt[s] * invSum * shInv[s];
		}
	}
	workgroupBarrier();

${emitHNorm ? `` : /* wgsl */ `	if (p.hasNorm == 0u) {
		for (var i = tid; i < H4; i += 128u) {
			var acc = vec4<f32>(0.0);
			for (var s = 0u; s < lastS; s++) {
				acc += shWt[s] * Blocks[s * blockStride4 + kOff4 + i];
			}
			acc += shWt[lastS] * CurState[kOff4 + i];
			Out[outBase4 + i] = acc;
		}
	} else {
		var ssOut = 0.0;
		for (var i = tid; i < H4; i += 128u) {
			var acc = vec4<f32>(0.0);
			for (var s = 0u; s < lastS; s++) {
				acc += shWt[s] * Blocks[s * blockStride4 + kOff4 + i];
			}
			acc += shWt[lastS] * CurState[kOff4 + i];
			Out[outBase4 + i] = acc;
			ssOut += dot(acc, acc);
		}
		let sgSs = subgroupAdd(ssOut);
		if ((tid & 31u) == 0u) { shRedSs[tid >> 5u] = sgSs; }
		workgroupBarrier();
		let invOut = inverseSqrt((shRedSs[0] + shRedSs[1] + shRedSs[2] + shRedSs[3]) / f32(H) + p.eps);
		for (var i = tid; i < H4; i += 128u) {
			Out[outBase4 + i] = Out[outBase4 + i] * invOut * NormW[qOff4 + i];
		}
	}
`}}`;
}
export const SPEC_ATTN_RES_CUR_WGSL = specAttnResCurWGSL();

/**
 * 3b-fast. 1-pass register-cached WG=256 subgroup-softmax AttnRes + CurState (+ optional HNorm).
 *    Caches up to 10 states in thread registers (`H <= 3072`, `S <= 10`, exact sg32) so `Blocks`
 *    and `CurState` are read once instead of twice, and computes softmax in parallel across subgroup 0.
 *    Falls back to a portable 2-pass workgroup reduction if `sgSize != 32`, `sgCount != 8`, `H4 > 768`,
 *    or `S > 10`. Same bindings & `(Q, K, 1)` dispatch as `SPEC_ATTN_RES_CUR_WGSL`.
 */
export function specAttnResCurFastWGSL(emitHNorm = false): string {
	return /* wgsl */ `enable subgroups;
requires subgroup_id;
struct AttnResParams { numTokens: u32, maxK: u32, numStates: u32, numQueries: u32, hidden: u32, hasNorm: u32, bf16Down: u32, eps: f32 }
@group(0) @binding(0) var<uniform> p: AttnResParams;
@group(0) @binding(1) var<storage, read> Blocks: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> CurState: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> Queries: array<vec4<f32>>;
${emitHNorm ? `@group(0) @binding(4) var<storage, read_write> HNorm: array<vec4<f32>>;
${BF16_HELPERS_WGSL}
fn round_bf16_vec4(v: vec4<f32>) -> vec4<f32> {
	return vec4<f32>(round_bf16_f32(v.x), round_bf16_f32(v.y), round_bf16_f32(v.z), round_bf16_f32(v.w));
}` : `@group(0) @binding(4) var<storage, read> NormW: array<vec4<f32>>;`}
@group(0) @binding(5) var<storage, read_write> Out: array<vec4<f32>>;

var<workgroup> shRedSs: array<f32, 128>;
var<workgroup> shRedDot: array<f32, 128>;
var<workgroup> shWg: array<f32, 256>;
var<workgroup> shInv: array<f32, 16>;
var<workgroup> shWt: array<f32, 16>;

fn wgSum256(tid: u32, val: f32) -> f32 {
	shWg[tid] = val;
	workgroupBarrier();
	if (tid < 128u) { shWg[tid] += shWg[tid + 128u]; }
	workgroupBarrier();
	if (tid < 64u) { shWg[tid] += shWg[tid + 64u]; }
	workgroupBarrier();
	if (tid < 32u) { shWg[tid] += shWg[tid + 32u]; }
	workgroupBarrier();
	if (tid < 16u) { shWg[tid] += shWg[tid + 16u]; }
	workgroupBarrier();
	if (tid < 8u) { shWg[tid] += shWg[tid + 8u]; }
	workgroupBarrier();
	if (tid < 4u) { shWg[tid] += shWg[tid + 4u]; }
	workgroupBarrier();
	if (tid < 2u) { shWg[tid] += shWg[tid + 2u]; }
	workgroupBarrier();
	let tot = shWg[0] + shWg[1];
	workgroupBarrier();
	return tot;
}

@compute @workgroup_size(256)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_invocation_id) sgLane: u32,
	@builtin(subgroup_id) sgId: u32,
	@builtin(subgroup_size) sgSize: u32,
	@builtin(num_subgroups) sgCount: u32,
) {
	let q = wg.x;
	let k = wg.y;
	let S = p.numStates;
	if (q >= p.numQueries || k >= p.numTokens || S == 0u || S > 16u) { return; }
	let tid = lid.x;
	let H = p.hidden;
	let H4 = H >> 2u;
	let lastS = S - 1u;
	let blockStride4 = p.maxK * H4;
	let kOff4 = k * H4;
	let qOff4 = q * H4;
	let outBase4 = q * blockStride4 + kOff4;
	let scale = inverseSqrt(f32(H));
	let fullSubgroups = sgSize == 32u && sgCount == 8u;

	if (fullSubgroups && H4 <= 768u && S <= 10u) {
		let i0 = tid;
		let i1 = tid + 256u;
		let i2 = tid + 512u;
		let v0 = i0 < H4;
		let v1 = i1 < H4;
		let v2 = i2 < H4;
		var q0 = vec4<f32>(0.0);
		var q1 = vec4<f32>(0.0);
		var q2 = vec4<f32>(0.0);
		if (v0) { q0 = Queries[qOff4 + i0]; }
		if (v1) { q1 = Queries[qOff4 + i1]; }
		if (v2) { q2 = Queries[qOff4 + i2]; }

		var c0: array<vec4<f32>, 10>;
		var c1: array<vec4<f32>, 10>;
		var c2: array<vec4<f32>, 10>;
		for (var s = 0u; s < S; s++) {
			var x0 = vec4<f32>(0.0);
			var x1 = vec4<f32>(0.0);
			var x2 = vec4<f32>(0.0);
			if (s < lastS) {
				let sBase4 = s * blockStride4 + kOff4;
				if (v0) { x0 = Blocks[sBase4 + i0]; }
				if (v1) { x1 = Blocks[sBase4 + i1]; }
				if (v2) { x2 = Blocks[sBase4 + i2]; }
			} else {
				if (v0) { x0 = CurState[kOff4 + i0]; }
				if (v1) { x1 = CurState[kOff4 + i1]; }
				if (v2) { x2 = CurState[kOff4 + i2]; }
			}
			c0[s] = x0;
			c1[s] = x1;
			c2[s] = x2;
			let sgSs = subgroupAdd(dot(x0, x0) + dot(x1, x1) + dot(x2, x2));
			let sgDot = subgroupAdd(dot(x0, q0) + dot(x1, q1) + dot(x2, q2));
			if (sgLane == 0u) {
				let rIdx = s * 8u + sgId;
				shRedSs[rIdx] = sgSs;
				shRedDot[rIdx] = sgDot;
			}
		}
		workgroupBarrier();

		if (sgId == 0u) {
			var inv = 0.0;
			var sc = -3.4028234e38;
			if (sgLane < S) {
				let b = sgLane * 8u;
				let ssT = (shRedSs[b] + shRedSs[b + 1u]) + (shRedSs[b + 2u] + shRedSs[b + 3u])
					+ (shRedSs[b + 4u] + shRedSs[b + 5u]) + (shRedSs[b + 6u] + shRedSs[b + 7u]);
				let dtT = (shRedDot[b] + shRedDot[b + 1u]) + (shRedDot[b + 2u] + shRedDot[b + 3u])
					+ (shRedDot[b + 4u] + shRedDot[b + 5u]) + (shRedDot[b + 6u] + shRedDot[b + 7u]);
				inv = inverseSqrt(ssT / f32(H) + p.eps);
				sc = dtT * inv * scale;
			}
			let maxSc = subgroupMax(sc);
			let e = select(0.0, exp(sc - maxSc), sgLane < S);
			let wSum = subgroupAdd(e);
			if (sgLane < S) { shWt[sgLane] = (e / wSum) * inv; }
		}
		workgroupBarrier();

		var a0 = vec4<f32>(0.0);
		var a1 = vec4<f32>(0.0);
		var a2 = vec4<f32>(0.0);
		for (var s = 0u; s < S; s++) {
			let w = shWt[s];
			a0 += w * c0[s];
			a1 += w * c1[s];
			a2 += w * c2[s];
		}

${emitHNorm ? /* wgsl */ `		if (v0) { Out[outBase4 + i0] = a0; }
		if (v1) { Out[outBase4 + i1] = a1; }
		if (v2) { Out[outBase4 + i2] = a2; }
		let sgH = subgroupAdd(dot(a0, a0) + dot(a1, a1) + dot(a2, a2));
		if (sgLane == 0u) { shRedSs[sgId] = sgH; }
		workgroupBarrier();
		let ssHT = ((shRedSs[0] + shRedSs[1]) + (shRedSs[2] + shRedSs[3]))
			+ ((shRedSs[4] + shRedSs[5]) + (shRedSs[6] + shRedSs[7]));
		let invH = inverseSqrt(ssHT / f32(H) + p.eps);
		let hBase4 = (k * p.numQueries + q) * H4;
		let bf = p.bf16Down != 0u;
		if (v0) { let o = a0 * invH; HNorm[hBase4 + i0] = select(o, round_bf16_vec4(o), bf); }
		if (v1) { let o = a1 * invH; HNorm[hBase4 + i1] = select(o, round_bf16_vec4(o), bf); }
		if (v2) { let o = a2 * invH; HNorm[hBase4 + i2] = select(o, round_bf16_vec4(o), bf); }
` : /* wgsl */ `		if (p.hasNorm == 0u) {
			if (v0) { Out[outBase4 + i0] = a0; }
			if (v1) { Out[outBase4 + i1] = a1; }
			if (v2) { Out[outBase4 + i2] = a2; }
		} else {
			let sgSs = subgroupAdd(dot(a0, a0) + dot(a1, a1) + dot(a2, a2));
			if (sgLane == 0u) { shRedSs[sgId] = sgSs; }
			workgroupBarrier();
			let ssT = (shRedSs[0] + shRedSs[1]) + (shRedSs[2] + shRedSs[3])
				+ (shRedSs[4] + shRedSs[5]) + (shRedSs[6] + shRedSs[7]);
			let invOut = inverseSqrt(ssT / f32(H) + p.eps);
			if (v0) { Out[outBase4 + i0] = a0 * invOut * NormW[qOff4 + i0]; }
			if (v1) { Out[outBase4 + i1] = a1 * invOut * NormW[qOff4 + i1]; }
			if (v2) { Out[outBase4 + i2] = a2 * invOut * NormW[qOff4 + i2]; }
		}
`}		return;
	}

	// Portable 2-pass fallback (S = 11..16, H4 > 768, or non-32-lane subgroups).
	for (var s = 0u; s < S; s++) {
		var ss = 0.0;
		var dotv = 0.0;
		if (s < lastS) {
			let sBase4 = s * blockStride4 + kOff4;
			for (var i = tid; i < H4; i += 256u) {
				let v = Blocks[sBase4 + i];
				ss += dot(v, v);
				dotv += dot(v, Queries[qOff4 + i]);
			}
		} else {
			for (var i = tid; i < H4; i += 256u) {
				let v = CurState[kOff4 + i];
				ss += dot(v, v);
				dotv += dot(v, Queries[qOff4 + i]);
			}
		}
		let totSs = wgSum256(tid, ss);
		let totDot = wgSum256(tid, dotv);
		if (tid == 0u) {
			let inv = inverseSqrt(totSs / f32(H) + p.eps);
			shInv[s] = inv;
			shWt[s] = totDot * inv * scale;
		}
	}
	workgroupBarrier();

	if (tid == 0u) {
		var maxSc = -3.4028234e38;
		for (var s = 0u; s < S; s++) { maxSc = max(maxSc, shWt[s]); }
		var wSum = 0.0;
		for (var s = 0u; s < S; s++) {
			let e = exp(shWt[s] - maxSc);
			shWt[s] = e;
			wSum += e;
		}
		let invSum = 1.0 / wSum;
		for (var s = 0u; s < S; s++) { shWt[s] = shWt[s] * invSum * shInv[s]; }
	}
	workgroupBarrier();

${emitHNorm ? /* wgsl */ `	var ssH = 0.0;
	for (var i = tid; i < H4; i += 256u) {
		var acc = vec4<f32>(0.0);
		for (var s = 0u; s < lastS; s++) { acc += shWt[s] * Blocks[s * blockStride4 + kOff4 + i]; }
		acc += shWt[lastS] * CurState[kOff4 + i];
		Out[outBase4 + i] = acc;
		ssH += dot(acc, acc);
	}
	let invH = inverseSqrt(wgSum256(tid, ssH) / f32(H) + p.eps);
	let hBase4 = (k * p.numQueries + q) * H4;
	let bf = p.bf16Down != 0u;
	for (var i = tid; i < H4; i += 256u) {
		let o = Out[outBase4 + i] * invH;
		HNorm[hBase4 + i] = select(o, round_bf16_vec4(o), bf);
	}
` : /* wgsl */ `	if (p.hasNorm == 0u) {
		for (var i = tid; i < H4; i += 256u) {
			var acc = vec4<f32>(0.0);
			for (var s = 0u; s < lastS; s++) { acc += shWt[s] * Blocks[s * blockStride4 + kOff4 + i]; }
			acc += shWt[lastS] * CurState[kOff4 + i];
			Out[outBase4 + i] = acc;
		}
	} else {
		var ssOut = 0.0;
		for (var i = tid; i < H4; i += 256u) {
			var acc = vec4<f32>(0.0);
			for (var s = 0u; s < lastS; s++) { acc += shWt[s] * Blocks[s * blockStride4 + kOff4 + i]; }
			acc += shWt[lastS] * CurState[kOff4 + i];
			Out[outBase4 + i] = acc;
			ssOut += dot(acc, acc);
		}
		let invOut = inverseSqrt(wgSum256(tid, ssOut) / f32(H) + p.eps);
		for (var i = tid; i < H4; i += 256u) {
			Out[outBase4 + i] = Out[outBase4 + i] * invOut * NormW[qOff4 + i];
		}
	}
`}}`;
}

/**
 * 4. Batched K=1..8 Cross-Pass Messages AttnRes -> AllMessages[k * Q * H + q * H + i].
 *    Dispatched (Q, K, 1), @workgroup_size(128). Storage: 3.
 */
const SPEC_CROSS_PASS_WGSL = /* wgsl */ `enable subgroups;
struct CrossPassParams { numTokens: u32, maxK: u32, numStates: u32, numQueries: u32, hidden: u32, _p0: u32, _p1: u32, eps: f32 }
@group(0) @binding(0) var<uniform> p: CrossPassParams;
@group(0) @binding(1) var<storage, read> PrevStates: array<f32>;
@group(0) @binding(2) var<storage, read> Queries: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

var<workgroup> shRed: array<f32, 4>;
var<workgroup> shInv: array<f32, 16>;
var<workgroup> shWt: array<f32, 16>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let q = wg.x;
	let k = wg.y;
	if (q >= p.numQueries || k >= p.numTokens) { return; }
	let tid = lid.x;
	let H = p.hidden;
	let S = p.numStates;
	let stateStride = p.maxK * H;
	let qOff = q * H;
	let scale = inverseSqrt(f32(H));

	var maxSc = -3.4028234e38;
	for (var s = 0u; s < S; s++) {
		let sBase = s * stateStride + k * H;
		var ss = 0.0;
		var dotv = 0.0;
		for (var i = tid; i < H; i += 128u) {
			let v = PrevStates[sBase + i];
			ss += v * v;
			dotv += v * Queries[qOff + i];
		}
		let sgSs = subgroupAdd(ss);
		if ((tid & 31u) == 0u) { shRed[tid >> 5u] = sgSs; }
		workgroupBarrier();
		let inv = inverseSqrt((shRed[0] + shRed[1] + shRed[2] + shRed[3]) / f32(H) + p.eps);
		if (tid == 0u) { shInv[s] = inv; }
		workgroupBarrier();

		let sgDot = subgroupAdd(dotv);
		if ((tid & 31u) == 0u) { shRed[tid >> 5u] = sgDot; }
		workgroupBarrier();
		let sc = (shRed[0] + shRed[1] + shRed[2] + shRed[3]) * inv * scale;
		if (tid == 0u) { shWt[s] = sc; }
		maxSc = max(maxSc, sc);
		workgroupBarrier();
	}

	if (tid == 0u) {
		var wSum = 0.0;
		for (var s = 0u; s < S; s++) {
			let e = exp(shWt[s] - maxSc);
			shWt[s] = e;
			wSum += e;
		}
		let invSum = 1.0 / wSum;
		for (var s = 0u; s < S; s++) {
			shWt[s] = shWt[s] * invSum * shInv[s];
		}
	}
	workgroupBarrier();

	let outBase = (k * p.numQueries + q) * H;
	for (var i = tid; i < H; i += 128u) {
		var acc = 0.0;
		for (var s = 0u; s < S; s++) {
			acc += shWt[s] * PrevStates[s * stateStride + k * H + i];
		}
		Out[outBase + i] = acc;
	}
}`;

/**
 * 4-fast. 1-pass register-cached WG=256 vec4 subgroup-softmax Cross-Pass Messages AttnRes.
 *    Same bindings & `(Q, K, 1)` dispatch as `SPEC_CROSS_PASS_WGSL`; requires `H % 4 == 0`.
 *    Caches up to 10 states in registers (`H <= 3072`, `S <= 10`, exact sg32) with 2 barriers total
 *    (vs `3*S+1` barriers and scalar loads in `SPEC_CROSS_PASS_WGSL`), with a portable 2-pass fallback.
 */
export const SPEC_CROSS_PASS_FAST_WGSL = /* wgsl */ `enable subgroups;
requires subgroup_id;
struct CrossPassParams { numTokens: u32, maxK: u32, numStates: u32, numQueries: u32, hidden: u32, _p0: u32, _p1: u32, eps: f32 }
@group(0) @binding(0) var<uniform> p: CrossPassParams;
@group(0) @binding(1) var<storage, read> PrevStates: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> Queries: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Out: array<vec4<f32>>;

var<workgroup> shRedSs: array<f32, 128>;
var<workgroup> shRedDot: array<f32, 128>;
var<workgroup> shWg: array<f32, 256>;
var<workgroup> shInv: array<f32, 16>;
var<workgroup> shWt: array<f32, 16>;

fn wgSum256(tid: u32, val: f32) -> f32 {
	shWg[tid] = val;
	workgroupBarrier();
	if (tid < 128u) { shWg[tid] += shWg[tid + 128u]; }
	workgroupBarrier();
	if (tid < 64u) { shWg[tid] += shWg[tid + 64u]; }
	workgroupBarrier();
	if (tid < 32u) { shWg[tid] += shWg[tid + 32u]; }
	workgroupBarrier();
	if (tid < 16u) { shWg[tid] += shWg[tid + 16u]; }
	workgroupBarrier();
	if (tid < 8u) { shWg[tid] += shWg[tid + 8u]; }
	workgroupBarrier();
	if (tid < 4u) { shWg[tid] += shWg[tid + 4u]; }
	workgroupBarrier();
	if (tid < 2u) { shWg[tid] += shWg[tid + 2u]; }
	workgroupBarrier();
	let tot = shWg[0] + shWg[1];
	workgroupBarrier();
	return tot;
}

@compute @workgroup_size(256)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_invocation_id) sgLane: u32,
	@builtin(subgroup_id) sgId: u32,
	@builtin(subgroup_size) sgSize: u32,
	@builtin(num_subgroups) sgCount: u32,
) {
	let q = wg.x;
	let k = wg.y;
	let S = p.numStates;
	if (q >= p.numQueries || k >= p.numTokens || S == 0u || S > 16u) { return; }
	let tid = lid.x;
	let H = p.hidden;
	let H4 = H >> 2u;
	let stateStride4 = p.maxK * H4;
	let kOff4 = k * H4;
	let qOff4 = q * H4;
	let outBase4 = (k * p.numQueries + q) * H4;
	let scale = inverseSqrt(f32(H));
	let fullSubgroups = sgSize == 32u && sgCount == 8u;

	if (fullSubgroups && H4 <= 768u && S <= 10u) {
		let i0 = tid;
		let i1 = tid + 256u;
		let i2 = tid + 512u;
		let v0 = i0 < H4;
		let v1 = i1 < H4;
		let v2 = i2 < H4;
		var q0 = vec4<f32>(0.0);
		var q1 = vec4<f32>(0.0);
		var q2 = vec4<f32>(0.0);
		if (v0) { q0 = Queries[qOff4 + i0]; }
		if (v1) { q1 = Queries[qOff4 + i1]; }
		if (v2) { q2 = Queries[qOff4 + i2]; }

		var c0: array<vec4<f32>, 10>;
		var c1: array<vec4<f32>, 10>;
		var c2: array<vec4<f32>, 10>;
		for (var s = 0u; s < S; s++) {
			let sBase4 = s * stateStride4 + kOff4;
			var x0 = vec4<f32>(0.0);
			var x1 = vec4<f32>(0.0);
			var x2 = vec4<f32>(0.0);
			if (v0) { x0 = PrevStates[sBase4 + i0]; }
			if (v1) { x1 = PrevStates[sBase4 + i1]; }
			if (v2) { x2 = PrevStates[sBase4 + i2]; }
			c0[s] = x0;
			c1[s] = x1;
			c2[s] = x2;
			let sgSs = subgroupAdd(dot(x0, x0) + dot(x1, x1) + dot(x2, x2));
			let sgDot = subgroupAdd(dot(x0, q0) + dot(x1, q1) + dot(x2, q2));
			if (sgLane == 0u) {
				let rIdx = s * 8u + sgId;
				shRedSs[rIdx] = sgSs;
				shRedDot[rIdx] = sgDot;
			}
		}
		workgroupBarrier();

		if (sgId == 0u) {
			var inv = 0.0;
			var sc = -3.4028234e38;
			if (sgLane < S) {
				let b = sgLane * 8u;
				let ssT = (shRedSs[b] + shRedSs[b + 1u]) + (shRedSs[b + 2u] + shRedSs[b + 3u])
					+ (shRedSs[b + 4u] + shRedSs[b + 5u]) + (shRedSs[b + 6u] + shRedSs[b + 7u]);
				let dtT = (shRedDot[b] + shRedDot[b + 1u]) + (shRedDot[b + 2u] + shRedDot[b + 3u])
					+ (shRedDot[b + 4u] + shRedDot[b + 5u]) + (shRedDot[b + 6u] + shRedDot[b + 7u]);
				inv = inverseSqrt(ssT / f32(H) + p.eps);
				sc = dtT * inv * scale;
			}
			let maxSc = subgroupMax(sc);
			let e = select(0.0, exp(sc - maxSc), sgLane < S);
			let wSum = subgroupAdd(e);
			if (sgLane < S) { shWt[sgLane] = (e / wSum) * inv; }
		}
		workgroupBarrier();

		var a0 = vec4<f32>(0.0);
		var a1 = vec4<f32>(0.0);
		var a2 = vec4<f32>(0.0);
		for (var s = 0u; s < S; s++) {
			let w = shWt[s];
			a0 += w * c0[s];
			a1 += w * c1[s];
			a2 += w * c2[s];
		}
		if (v0) { Out[outBase4 + i0] = a0; }
		if (v1) { Out[outBase4 + i1] = a1; }
		if (v2) { Out[outBase4 + i2] = a2; }
		return;
	}

	// Portable 2-pass fallback (S = 11..16, H4 > 768, or non-32-lane subgroups).
	for (var s = 0u; s < S; s++) {
		let sBase4 = s * stateStride4 + kOff4;
		var ss = 0.0;
		var dotv = 0.0;
		for (var i = tid; i < H4; i += 256u) {
			let v = PrevStates[sBase4 + i];
			ss += dot(v, v);
			dotv += dot(v, Queries[qOff4 + i]);
		}
		let totSs = wgSum256(tid, ss);
		let totDot = wgSum256(tid, dotv);
		if (tid == 0u) {
			let inv = inverseSqrt(totSs / f32(H) + p.eps);
			shInv[s] = inv;
			shWt[s] = totDot * inv * scale;
		}
	}
	workgroupBarrier();

	if (tid == 0u) {
		var maxSc = -3.4028234e38;
		for (var s = 0u; s < S; s++) { maxSc = max(maxSc, shWt[s]); }
		var wSum = 0.0;
		for (var s = 0u; s < S; s++) {
			let e = exp(shWt[s] - maxSc);
			shWt[s] = e;
			wSum += e;
		}
		let invSum = 1.0 / wSum;
		for (var s = 0u; s < S; s++) { shWt[s] = shWt[s] * invSum * shInv[s]; }
	}
	workgroupBarrier();

	for (var i = tid; i < H4; i += 256u) {
		var acc = vec4<f32>(0.0);
		for (var s = 0u; s < S; s++) { acc += shWt[s] * PrevStates[s * stateStride4 + kOff4 + i]; }
		Out[outBase4 + i] = acc;
	}
}`;

/**
 * 5. High-Occupancy Split Batched K=1..8 MessageGate + Post-Gate RMSNorm (18x more workgroups than monolithic).
 *    All 4 shaders stay in the active compute pass and use <= 7 storage buffers per stage.
 */
const MSG_GATE_PARAMS_WGSL = /* wgsl */ `
struct MsgGateParams {
	numTokens: u32,
	maxK: u32,
	numGates: u32,
	hidden: u32,
	gateRank: u32,
	mOffset: u32,
	totalMsgH: u32,
	flags: u32, // bit0=sharedH, bit1=sharedNorm, bit2=bf16Down
	eps: f32,
	_p0: u32,
	_p1: u32,
	_p2: u32,
}`;

/** 5a. RMSNorm HIn & AllMsg into MsgHm[K, G, 2*H]. Dispatched (G * 2, K, 1), @workgroup_size(128). Storage: 3. */
const SPEC_MSG_PREP_WGSL = /* wgsl */ `enable subgroups;
${MSG_GATE_PARAMS_WGSL}
@group(0) @binding(0) var<uniform> p: MsgGateParams;
@group(0) @binding(1) var<storage, read> HIn: array<f32>;
@group(0) @binding(2) var<storage, read> AllMsg: array<f32>;
@group(0) @binding(3) var<storage, read_write> MsgHm: array<f32>;
${BF16_HELPERS_WGSL}
var<workgroup> shRed: array<f32, 4>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let g = wg.x >> 1u;
	let isMsg = (wg.x & 1u) != 0u;
	let k = wg.y;
	if (g >= p.numGates || k >= p.numTokens) { return; }
	let tid = lid.x;
	let H = p.hidden;
	let sharedH = (p.flags & 1u) != 0u;
	let bf16Down = (p.flags & 4u) != 0u;
	let srcBase = select(
		select(g * p.maxK * H, 0u, sharedH) + k * H,
		k * p.totalMsgH + p.mOffset + g * H,
		isMsg,
	);
	var ss = 0.0;
	for (var i = tid; i < H; i += 128u) {
		var v = 0.0;
		if (isMsg) { v = AllMsg[srcBase + i]; } else { v = HIn[srcBase + i]; }
		ss += v * v;
	}
	let sg = subgroupAdd(ss);
	if ((tid & 31u) == 0u) { shRed[tid >> 5u] = sg; }
	workgroupBarrier();
	let inv = inverseSqrt((shRed[0] + shRed[1] + shRed[2] + shRed[3]) / f32(H) + p.eps);
	let dstBase = (k * p.numGates + g) * (2u * H) + select(0u, H, isMsg);
	for (var i = tid; i < H; i += 128u) {
		var v = 0.0;
		if (isMsg) { v = AllMsg[srcBase + i]; } else { v = HIn[srcBase + i]; }
		v *= inv;
		if (bf16Down) { v = round_bf16_f32(v); }
		MsgHm[dstBase + i] = v;
	}
}`;

/**
 * 5a-fast. 1-pass WG=256 vec4<f32> MessageGate Prep (decode & wide prefill).
 *   Fast path (`sgSize == 32u && H4 <= 768u`, i.e. `H <= 3072`): reads HIn/AllMsg ONCE into 3 vec4
 *   registers/thread, reduces 8 subgroups with 1 barrier, and writes MsgHm in vec4 with optional
 *   vectorized BF16 rounding. Portable 2-pass vec4 fallback for `H4 > 768u` or non-32-lane subgroups.
 *   Dispatched (G * 2, K, 1), @workgroup_size(256). Storage: 3. Zero extra WebGPU limits.
 */
export function specMsgPrepFastWGSL(wide = false): string {
	const dstExpr = wide ? "(g * p.maxK + k)" : "(k * p.numGates + g)";
	return /* wgsl */ `enable subgroups;
requires subgroup_id;
${MSG_GATE_PARAMS_WGSL}
@group(0) @binding(0) var<uniform> p: MsgGateParams;
@group(0) @binding(1) var<storage, read> HIn: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> AllMsg: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> MsgHm: array<vec4<f32>>;
fn round_bf16_vec4(v: vec4<f32>) -> vec4<f32> {
	let u = bitcast<vec4<u32>>(v);
	let lsb = (u >> vec4<u32>(16u)) & vec4<u32>(1u);
	let r = u + vec4<u32>(0x7fffu) + lsb;
	return bitcast<vec4<f32>>(r & vec4<u32>(0xffff0000u));
}

var<workgroup> shRed: array<f32, 8>;
var<workgroup> shWork: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_invocation_id) lane: u32,
	@builtin(subgroup_id) sgId: u32,
	@builtin(subgroup_size) sgSize: u32,
) {
	let g = wg.x >> 1u;
	let isMsg = (wg.x & 1u) != 0u;
	let k = wg.y;
	if (g >= p.numGates || k >= p.numTokens) { return; }
	let tid = lid.x;
	let H = p.hidden;
	let H4 = H >> 2u;
	let sharedH = (p.flags & 1u) != 0u;
	let bf16Down = (p.flags & 4u) != 0u;
	let srcBase4 = select(
		select(g * p.maxK * H4, 0u, sharedH) + k * H4,
		k * (p.totalMsgH >> 2u) + (p.mOffset >> 2u) + g * H4,
		isMsg,
	);
	let dstBase4 = ${dstExpr} * (2u * H4) + select(0u, H4, isMsg);

	if (sgSize == 32u && H4 <= 768u) {
		let i0 = tid;
		let i1 = tid + 256u;
		let i2 = tid + 512u;
		var v0 = vec4<f32>(0.0);
		var v1 = vec4<f32>(0.0);
		var v2 = vec4<f32>(0.0);
		if (isMsg) {
			if (i0 < H4) { v0 = AllMsg[srcBase4 + i0]; }
			if (i1 < H4) { v1 = AllMsg[srcBase4 + i1]; }
			if (i2 < H4) { v2 = AllMsg[srcBase4 + i2]; }
		} else {
			if (i0 < H4) { v0 = HIn[srcBase4 + i0]; }
			if (i1 < H4) { v1 = HIn[srcBase4 + i1]; }
			if (i2 < H4) { v2 = HIn[srcBase4 + i2]; }
		}
		let sg = subgroupAdd(dot(v0, v0) + dot(v1, v1) + dot(v2, v2));
		if (lane == 0u) { shRed[sgId] = sg; }
		workgroupBarrier();
		let tot = ((shRed[0] + shRed[1]) + (shRed[2] + shRed[3]))
		        + ((shRed[4] + shRed[5]) + (shRed[6] + shRed[7]));
		let inv = inverseSqrt(tot / f32(H) + p.eps);
		var o0 = v0 * inv;
		var o1 = v1 * inv;
		var o2 = v2 * inv;
		if (bf16Down) {
			o0 = round_bf16_vec4(o0);
			o1 = round_bf16_vec4(o1);
			o2 = round_bf16_vec4(o2);
		}
		if (i0 < H4) { MsgHm[dstBase4 + i0] = o0; }
		if (i1 < H4) { MsgHm[dstBase4 + i1] = o1; }
		if (i2 < H4) { MsgHm[dstBase4 + i2] = o2; }
		return;
	}

	var ss = 0.0;
	for (var i = tid; i < H4; i += 256u) {
		var v = vec4<f32>(0.0);
		if (isMsg) { v = AllMsg[srcBase4 + i]; } else { v = HIn[srcBase4 + i]; }
		ss += dot(v, v);
	}
	shWork[tid] = ss;
	workgroupBarrier();
	for (var off = 128u; off > 0u; off >>= 1u) {
		if (tid < off) { shWork[tid] += shWork[tid + off]; }
		workgroupBarrier();
	}
	let inv = inverseSqrt(shWork[0] / f32(H) + p.eps);
	for (var i = tid; i < H4; i += 256u) {
		var v = vec4<f32>(0.0);
		if (isMsg) { v = AllMsg[srcBase4 + i]; } else { v = HIn[srcBase4 + i]; }
		v *= inv;
		if (bf16Down) { v = round_bf16_vec4(v); }
		MsgHm[dstBase4 + i] = v;
	}
}`;
}

const SPEC_STATIC_KV_SCONV_WGSL = /* wgsl */ `
const INV_SCALE: f32 = 0.4472135954999579; // 1 / sqrt(5)
struct SconvParams { numTokens: u32, channels: u32, outStride: u32, reserved: u32 }
@group(0) @binding(0) var<uniform> p: SconvParams;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> State: array<f32>;
@group(0) @binding(4) var<storage, read_write> Out: array<f32>;
@group(0) @binding(5) var<storage, read> VW: array<vec2<u32>>;

fn readStream(idx: u32, c: u32, C: u32, side: u32) -> f32 {
	if (idx < 3u) { return State[(side * 3u + idx) * C + c]; }
	return X[(side * p.numTokens + idx - 3u) * C + c];
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let c = gid.x;
	let k = gid.y;
	let side = gid.z;
	if (c >= p.channels || k >= p.numTokens) { return; }
	let C = p.channels;
	let s0 = readStream(k, c, C, side);
	let s1 = readStream(k + 1u, c, C, side);
	let s2 = readStream(k + 2u, c, C, side);
	let x  = X[(side * p.numTokens + k) * C + c];
	let wp = select(W[c], VW[c], side == 1u);
	let w0 = bitcast<f32>(wp.x << 16u);
	let w1 = bitcast<f32>(wp.x & 0xffff0000u);
	let w2 = bitcast<f32>(wp.y << 16u);
	let w3 = bitcast<f32>(wp.y & 0xffff0000u);
	let conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
	Out[side * p.outStride + k * C + c] = (conv + x) * INV_SCALE;
}`;

/** 5a-fused. Message half of 5a for all loop queries at once -> MsgNorm[k, q, H]. Dispatched (numLoop * 4, K). Storage: 2. */
const SPEC_MSG_NORM_WGSL = /* wgsl */ `enable subgroups;
${MSG_GATE_PARAMS_WGSL}
@group(0) @binding(0) var<uniform> p: MsgGateParams;
@group(0) @binding(1) var<storage, read> AllMsg: array<f32>;
@group(0) @binding(2) var<storage, read_write> MsgNorm: array<f32>;
${BF16_HELPERS_WGSL}
var<workgroup> shRed: array<f32, 4>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let tid = lid.x;
	let H = p.hidden;
	let base = wg.y * p.totalMsgH + wg.x * H;
	var ss = 0.0;
	for (var i = tid; i < H; i += 128u) { let v = AllMsg[base + i]; ss += v * v; }
	let sg = subgroupAdd(ss);
	if ((tid & 31u) == 0u) { shRed[tid >> 5u] = sg; }
	workgroupBarrier();
	let inv = inverseSqrt((shRed[0] + shRed[1] + shRed[2] + shRed[3]) / f32(H) + p.eps);
	for (var i = tid; i < H; i += 128u) {
		let v = AllMsg[base + i] * inv;
		MsgNorm[base + i] = select(v, round_bf16_f32(v), (p.flags & 4u) != 0u);
	}
}`;

/**
 * 5a-fused-fast. 1-pass WG=256 vec4<f32> MessageNorm -> MsgNorm[k, q, H].
 *   Uses the exact same 256-thread / 8-subgroup balanced reduction tree as `specMsgPrepFastWGSL`
 *   (`sgSize == 32u && H4 <= 768u`, i.e. `H <= 3072`, with 256-thread portable fallback) to avoid
 *   WG=128 vs WG=256 reduction-order drift at H=2304. Dispatched (numLoop * 4, K), @workgroup_size(256). Storage: 2.
 */
export const SPEC_MSG_NORM_FAST_WGSL = /* wgsl */ `enable subgroups;
requires subgroup_id;
${MSG_GATE_PARAMS_WGSL}
@group(0) @binding(0) var<uniform> p: MsgGateParams;
@group(0) @binding(1) var<storage, read> AllMsg: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> MsgNorm: array<vec4<f32>>;
fn round_bf16_vec4(v: vec4<f32>) -> vec4<f32> {
	let u = bitcast<vec4<u32>>(v);
	let lsb = (u >> vec4<u32>(16u)) & vec4<u32>(1u);
	let r = u + vec4<u32>(0x7fffu) + lsb;
	return bitcast<vec4<f32>>(r & vec4<u32>(0xffff0000u));
}

var<workgroup> shRed: array<f32, 8>;
var<workgroup> shWork: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_invocation_id) lane: u32,
	@builtin(subgroup_id) sgId: u32,
	@builtin(subgroup_size) sgSize: u32,
) {
	let tid = lid.x;
	let H = p.hidden;
	let H4 = H >> 2u;
	let bf16Down = (p.flags & 4u) != 0u;
	let base4 = wg.y * (p.totalMsgH >> 2u) + wg.x * H4;

	if (sgSize == 32u && H4 <= 768u) {
		let i0 = tid;
		let i1 = tid + 256u;
		let i2 = tid + 512u;
		var v0 = vec4<f32>(0.0);
		var v1 = vec4<f32>(0.0);
		var v2 = vec4<f32>(0.0);
		if (i0 < H4) { v0 = AllMsg[base4 + i0]; }
		if (i1 < H4) { v1 = AllMsg[base4 + i1]; }
		if (i2 < H4) { v2 = AllMsg[base4 + i2]; }
		let sg = subgroupAdd(dot(v0, v0) + dot(v1, v1) + dot(v2, v2));
		if (lane == 0u) { shRed[sgId] = sg; }
		workgroupBarrier();
		let tot = ((shRed[0] + shRed[1]) + (shRed[2] + shRed[3]))
		        + ((shRed[4] + shRed[5]) + (shRed[6] + shRed[7]));
		let inv = inverseSqrt(tot / f32(H) + p.eps);
		var o0 = v0 * inv;
		var o1 = v1 * inv;
		var o2 = v2 * inv;
		if (bf16Down) {
			o0 = round_bf16_vec4(o0);
			o1 = round_bf16_vec4(o1);
			o2 = round_bf16_vec4(o2);
		}
		if (i0 < H4) { MsgNorm[base4 + i0] = o0; }
		if (i1 < H4) { MsgNorm[base4 + i1] = o1; }
		if (i2 < H4) { MsgNorm[base4 + i2] = o2; }
		return;
	}

	var ss = 0.0;
	for (var i = tid; i < H4; i += 256u) {
		let v = AllMsg[base4 + i];
		ss += dot(v, v);
	}
	shWork[tid] = ss;
	workgroupBarrier();
	for (var off = 128u; off > 0u; off >>= 1u) {
		if (tid < off) { shWork[tid] += shWork[tid + off]; }
		workgroupBarrier();
	}
	let inv = inverseSqrt(shWork[0] / f32(H) + p.eps);
	for (var i = tid; i < H4; i += 256u) {
		var v = AllMsg[base4 + i] * inv;
		if (bf16Down) { v = round_bf16_vec4(v); }
		MsgNorm[base4 + i] = v;
	}
}`;

/** 5b. High-occupancy vec2 Down projection Z[K, G, R] = DownW[G, R, 2H] @ MsgHm[K, G, 2H]. Dispatched (ceil(R/4), G, K). Storage: 3. */
const SPEC_MSG_DOWN_WGSL = /* wgsl */ `enable subgroups;
${MSG_GATE_PARAMS_WGSL}
@group(0) @binding(0) var<uniform> p: MsgGateParams;
@group(0) @binding(1) var<storage, read> MsgHm: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> DownW: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> MsgZ: array<f32>;
${BF16_HELPERS_WGSL}
fn unpack4_bf16(w: vec2<u32>) -> vec4<f32> {
	return vec4<f32>(
		bitcast<f32>(w.x << 16u), bitcast<f32>(w.x & 0xffff0000u),
		bitcast<f32>(w.y << 16u), bitcast<f32>(w.y & 0xffff0000u),
	);
}

@compute @workgroup_size(32, 4, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lane = lid.x;
	let sg = lid.y;
	let r = wg.x * 4u + sg;
	let g = wg.y;
	let k = wg.z;
	if (g >= p.numGates || k >= p.numTokens) { return; }
	let R = p.gateRank;
	let valid = r < R;
	let rc = min(r, R - 1u);
	let cols4 = p.hidden >> 1u; // (2 * H) / 4
	let hmBase = (k * p.numGates + g) * cols4;
	let wBase = (g * R + rc) * cols4;
	var acc = 0.0;
	for (var c = lane; c < cols4; c += 32u) {
		acc += dot(unpack4_bf16(DownW[wBase + c]), MsgHm[hmBase + c]);
	}
	let sum = subgroupAdd(acc);
	if (lane == 0u && valid) {
		let bf16Down = (p.flags & 4u) != 0u;
		MsgZ[(k * p.numGates + g) * R + r] = select(sum, round_bf16_f32(sum), bf16Down);
	}
}`;

/** 5c. High-occupancy Up+Mix+ChunkSS. Dispatched (ceil(H/128), G, K), @workgroup_size(128). Storage: 7. */
const SPEC_MSG_UP_MIX_WGSL = /* wgsl */ `enable subgroups;
${MSG_GATE_PARAMS_WGSL}
@group(0) @binding(0) var<uniform> p: MsgGateParams;
@group(0) @binding(1) var<storage, read> MsgZ: array<f32>;
@group(0) @binding(2) var<storage, read> HIn: array<f32>;
@group(0) @binding(3) var<storage, read> AllMsg: array<f32>;
@group(0) @binding(4) var<storage, read> ForgetW: array<u32>;
@group(0) @binding(5) var<storage, read> GainW: array<u32>;
@group(0) @binding(6) var<storage, read_write> Out: array<f32>;
@group(0) @binding(7) var<storage, read_write> Partials: array<f32>;
${BF16_HELPERS_WGSL}
var<workgroup> shZ: array<f32, 64>;
var<workgroup> shRed: array<f32, 4>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let chunk = wg.x;
	let g = wg.y;
	let k = wg.z;
	if (g >= p.numGates || k >= p.numTokens) { return; }
	let tid = lid.x;
	let H = p.hidden;
	let R = p.gateRank;
	let zBase = (k * p.numGates + g) * R;
	if (tid < R) { shZ[tid] = MsgZ[zBase + tid]; }
	workgroupBarrier();

	let j = chunk * 128u + tid;
	var sq = 0.0;
	if (j < H) {
		let sharedH = (p.flags & 1u) != 0u;
		let hBase = select(g * p.maxK * H, 0u, sharedH) + k * H;
		let mBase = k * p.totalMsgH + p.mOffset + g * H;
		let pairsR = R >> 1u;
		let fgRow = (g * H + j) * pairsR;
		var fAcc = 0.0;
		var gAcc = 0.0;
		for (var pr = 0u; pr < pairsR; pr++) {
			let fw = ForgetW[fgRow + pr];
			let gw = GainW[fgRow + pr];
			let z0 = shZ[pr * 2u];
			let z1 = shZ[pr * 2u + 1u];
			fAcc += unpack_bf16_lo(fw) * z0 + unpack_bf16_hi(fw) * z1;
			gAcc += unpack_bf16_lo(gw) * z0 + unpack_bf16_hi(gw) * z1;
		}
		let f = tanh(clamp(fAcc, -20.0, 20.0));
		let ga = tanh(clamp(gAcc, -20.0, 20.0));
		let mv = (1.0 - f) * HIn[hBase + j] + ga * AllMsg[mBase + j];
		Out[g * p.maxK * H + k * H + j] = mv;
		sq = mv * mv;
	}
	let sg = subgroupAdd(sq);
	if ((tid & 31u) == 0u) { shRed[tid >> 5u] = sg; }
	workgroupBarrier();
	if (tid == 0u) {
		let numChunks = (H + 127u) >> 7u;
		Partials[(k * p.numGates + g) * numChunks + chunk] = shRed[0] + shRed[1] + shRed[2] + shRed[3];
	}
}`;

/** 5b-fast. Batched K=1..8 Down projection Z[K, G, R] = DownW[G, R, 2H] @ MsgHm[K, G, 2H] (reads DownW ONCE; exact sg32 + WGSL §15.5 partial-subgroup fallback). */
export function specMsgDownWGSL(K: number, splitHm = false, splitSubgroups: 1 | 8 = 1): string {
	if (!Number.isInteger(K) || K < 1 || K > MAX_VERIFY_TOKENS) {
		throw new RangeError(`specMsgDownWGSL: K (${K}) must be an integer in 1..${MAX_VERIFY_TOKENS}`);
	}
	const ks = Array.from({ length: K }, (_, i) => i);
	if (splitSubgroups === 8) {
		const decls = ks.map((k) => `\tvar acc_${k} = 0.0;`).join("\n");
		const dots = ks
			.map((k) => `\t\tacc_${k} += dot(wv, ${splitHm ? `hm(${k}u, g, c)` : `MsgHm[(${k}u * p.numGates + g) * cols4 + c]`});`)
			.join("\n");
		const reds = ks
			.map(
				(k) => `\tif (fullSubgroups) {
		let s = subgroupAdd(acc_${k});
		if (lane == 0u) { shRed[${k}u * 8u + sg] = s; }
	} else {
		shFallback[tid] = acc_${k};
		workgroupBarrier();
		if (tid < 128u) { shFallback[tid] += shFallback[tid + 128u]; }
		workgroupBarrier();
		if (tid < 64u) { shFallback[tid] += shFallback[tid + 64u]; }
		workgroupBarrier();
		if (tid < 32u) { shFallback[tid] += shFallback[tid + 32u]; }
		workgroupBarrier();
		if (tid < 16u) { shFallback[tid] += shFallback[tid + 16u]; }
		workgroupBarrier();
		if (tid < 8u) { shFallback[tid] += shFallback[tid + 8u]; }
		workgroupBarrier();
		if (tid < 8u) { shRed[${k}u * 8u + tid] = shFallback[tid]; }
		workgroupBarrier();
	}`,
			)
			.join("\n");
		const writes = ks
			.map(
				(k) => `\t\t{
			let b = ${k}u * 8u;
			let sum = ((shRed[b] + shRed[b + 1u]) + (shRed[b + 2u] + shRed[b + 3u])) + ((shRed[b + 4u] + shRed[b + 5u]) + (shRed[b + 6u] + shRed[b + 7u]));
			MsgZ[(${k}u * p.numGates + g) * R + r] = select(sum, round_bf16_f32(sum), bf16Down);
		}`,
			)
			.join("\n");
		return /* wgsl */ `enable subgroups;
requires subgroup_id;
${MSG_GATE_PARAMS_WGSL}
@group(0) @binding(0) var<uniform> p: MsgGateParams;
@group(0) @binding(1) var<storage, read> MsgHm: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> DownW: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> MsgZ: array<f32>;
${splitHm ? /* wgsl */ `@group(0) @binding(4) var<storage, read> MsgNorm: array<vec4<f32>>;
fn hm(k: u32, g: u32, c: u32) -> vec4<f32> {
	let h4 = p.hidden >> 2u;
	let shared_h = (p.flags & 1u) != 0u;
	if (c < h4) { return MsgHm[(k * select(p.numGates, 1u, shared_h) + select(g, 0u, shared_h)) * h4 + c]; }
	return MsgNorm[((k * p.totalMsgH + p.mOffset) >> 2u) + g * h4 + c - h4];
}
` : ``}${BF16_HELPERS_WGSL}
fn unpack4_bf16(w: vec2<u32>) -> vec4<f32> {
	return vec4<f32>(
		bitcast<f32>(w.x << 16u), bitcast<f32>(w.x & 0xffff0000u),
		bitcast<f32>(w.y << 16u), bitcast<f32>(w.y & 0xffff0000u),
	);
}
var<workgroup> shRed: array<f32, ${K * 8}>;
var<workgroup> shFallback: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_invocation_id) sgLane: u32,
	@builtin(subgroup_id) sgId: u32,
	@builtin(subgroup_size) sgSize: u32,
	@builtin(num_subgroups) sgCount: u32,
) {
	let r = wg.x;
	let g = wg.y;
	let R = p.gateRank;
	if (r >= R || g >= p.numGates) { return; }
	let fullSubgroups = sgSize == 32u && sgCount == 8u;
	let tid = lid.x;
	let lane = select(tid & 31u, sgLane, fullSubgroups);
	let sg = select(tid >> 5u, sgId, fullSubgroups);
	let cols4 = p.hidden >> 1u;
	let wBase = (g * R + r) * cols4;
${decls}
	for (var c = tid; c < cols4; c += 256u) {
		let wv = unpack4_bf16(DownW[wBase + c]);
${dots}
	}
${reds}
	workgroupBarrier();
	if (tid == 0u) {
		let bf16Down = (p.flags & 4u) != 0u;
${writes}
	}
}`;
	}
	const decls = ks.map((k) => `\tvar acc_${k} = 0.0;`).join("\n");
	const dots = ks
		.map((k) => `\t\tacc_${k} += dot(wv, ${splitHm ? `hm(${k}u, g, c)` : `MsgHm[(${k}u * p.numGates + g) * cols4 + c]`});`)
		.join("\n");
	const stores = ks
		.map(
			(k) => `\t{
		var sum = 0.0;
		if (fullSubgroups) {
			sum = subgroupAdd(acc_${k});
		} else {
			let base = sg * 32u;
			shRed[base + lane] = acc_${k};
			workgroupBarrier();
			if (lane < 16u) { shRed[base + lane] += shRed[base + lane + 16u]; }
			workgroupBarrier();
			if (lane < 8u) { shRed[base + lane] += shRed[base + lane + 8u]; }
			workgroupBarrier();
			if (lane < 4u) { shRed[base + lane] += shRed[base + lane + 4u]; }
			workgroupBarrier();
			if (lane < 2u) { shRed[base + lane] += shRed[base + lane + 2u]; }
			workgroupBarrier();
			if (lane == 0u) { sum = shRed[base] + shRed[base + 1u]; }
			workgroupBarrier();
		}
		if (lane == 0u && valid) {
			MsgZ[(${k}u * p.numGates + g) * R + r] = select(sum, round_bf16_f32(sum), bf16Down);
		}
	}`,
		)
		.join("\n");
	return /* wgsl */ `enable subgroups;
requires subgroup_id;
${MSG_GATE_PARAMS_WGSL}
@group(0) @binding(0) var<uniform> p: MsgGateParams;
@group(0) @binding(1) var<storage, read> MsgHm: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> DownW: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> MsgZ: array<f32>;
${splitHm ? /* wgsl */ `@group(0) @binding(4) var<storage, read> MsgNorm: array<vec4<f32>>;
fn hm(k: u32, g: u32, c: u32) -> vec4<f32> {
	let h4 = p.hidden >> 2u;
	let shared_h = (p.flags & 1u) != 0u;
	if (c < h4) { return MsgHm[(k * select(p.numGates, 1u, shared_h) + select(g, 0u, shared_h)) * h4 + c]; }
	return MsgNorm[((k * p.totalMsgH + p.mOffset) >> 2u) + g * h4 + c - h4];
}
` : ``}${BF16_HELPERS_WGSL}
fn unpack4_bf16(w: vec2<u32>) -> vec4<f32> {
	return vec4<f32>(
		bitcast<f32>(w.x << 16u), bitcast<f32>(w.x & 0xffff0000u),
		bitcast<f32>(w.y << 16u), bitcast<f32>(w.y & 0xffff0000u),
	);
}
var<workgroup> shRed: array<f32, 128>;

@compute @workgroup_size(128)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_invocation_id) sgLane: u32,
	@builtin(subgroup_id) sgId: u32,
	@builtin(subgroup_size) sgSize: u32,
	@builtin(num_subgroups) sgCount: u32,
) {
	let fullSubgroups = sgSize == 32u && sgCount == 4u;
	let lane = select(lid.x & 31u, sgLane, fullSubgroups);
	let sg = select(lid.x >> 5u, sgId, fullSubgroups);
	let r = wg.x * 4u + sg;
	let g = wg.y;
	if (g >= p.numGates) { return; }
	let R = p.gateRank;
	let valid = r < R;
	let rc = min(r, R - 1u);
	let cols4 = p.hidden >> 1u;
	let wBase = (g * R + rc) * cols4;
${decls}
	for (var c = lane; c < cols4; c += 32u) {
		let wv = unpack4_bf16(DownW[wBase + c]);
${dots}
	}
	let bf16Down = (p.flags & 4u) != 0u;
${stores}
}`;
}

/**
 * 5c-fast. Batched K=1..8 MessageGate Up+Mix+ChunkSS (reads ForgetW & GainW ONCE across all K tokens via
 * 128-bit `vec4<u32>` loads; requires `0 < gateRank <= 64` and `gateRank % 8 == 0`, exact sg32 + fallback).
 */
export function specMsgUpMixWGSL(K: number, fuseMix = false): string {
	if (!Number.isInteger(K) || K < 1 || K > MAX_VERIFY_TOKENS) {
		throw new RangeError(`specMsgUpMixWGSL: K (${K}) must be an integer in 1..${MAX_VERIFY_TOKENS}`);
	}
	const ks = Array.from({ length: K }, (_, i) => i);
	const sqDecls = ks.map((k) => `\tvar sq_${k} = 0.0;`).join("\n");
	const accDecls = ks.map((k) => `\t\tvar fAcc_${k} = 0.0; var gAcc_${k} = 0.0;`).join("\n");
	const accUpdates = ks
		.map(
			(k) => `\t\t\t{
				let za = shZ[${k}u * 16u + q * 2u];
				let zb = shZ[${k}u * 16u + q * 2u + 1u];
				fAcc_${k} += dot(fa, za) + dot(fb, zb);
				gAcc_${k} += dot(ga, za) + dot(gb, zb);
			}`,
		)
		.join("\n");
	const mixStores = ks
		.map(
			(k) => `\t\t{
			let hBase = select(g * p.maxK * H, 0u, sharedH) + ${k}u * H;
			let mBase = ${k}u * p.totalMsgH + p.mOffset + g * H;
			let f = tanh(clamp(fAcc_${k}, -20.0, 20.0));
			let ga = tanh(clamp(gAcc_${k}, -20.0, 20.0));
			let mv = ${fuseMix ? "fma(1.0 - f, HIn[hBase + j], ga * AllMsg[mBase + j])" : "(1.0 - f) * HIn[hBase + j] + ga * AllMsg[mBase + j]"};
			Out[g * p.maxK * H + ${k}u * H + j] = mv;
			sq_${k} = mv * mv;
		}`,
		)
		.join("\n");
	const reds = ks
		.map(
			(k) => `\tif (fullSubgroups) {
		let sg = subgroupAdd(sq_${k});
		if (sgLane == 0u) { shRed[${k}u * 4u + sgId] = sg; }
	} else {
		shFallback[tid] = sq_${k};
		workgroupBarrier();
		if (tid < 64u) { shFallback[tid] += shFallback[tid + 64u]; }
		workgroupBarrier();
		if (tid < 32u) { shFallback[tid] += shFallback[tid + 32u]; }
		workgroupBarrier();
		if (tid < 16u) { shFallback[tid] += shFallback[tid + 16u]; }
		workgroupBarrier();
		if (tid < 8u) { shFallback[tid] += shFallback[tid + 8u]; }
		workgroupBarrier();
		if (tid < 4u) { shFallback[tid] += shFallback[tid + 4u]; }
		workgroupBarrier();
		if (tid == 0u) {
			shRed[${k}u * 4u] = shFallback[0] + shFallback[1] + shFallback[2] + shFallback[3];
			shRed[${k}u * 4u + 1u] = 0.0;
			shRed[${k}u * 4u + 2u] = 0.0;
			shRed[${k}u * 4u + 3u] = 0.0;
		}
		workgroupBarrier();
	}`,
		)
		.join("\n");
	const writePartials = ks
		.map(
			(k) =>
				`\t\tPartials[(${k}u * p.numGates + g) * numChunks + chunk] = shRed[${k}u * 4u] + shRed[${k}u * 4u + 1u] + shRed[${k}u * 4u + 2u] + shRed[${k}u * 4u + 3u];`,
		)
		.join("\n");
	return /* wgsl */ `enable subgroups;
requires subgroup_id;
${MSG_GATE_PARAMS_WGSL}
@group(0) @binding(0) var<uniform> p: MsgGateParams;
@group(0) @binding(1) var<storage, read> MsgZ: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> HIn: array<f32>;
@group(0) @binding(3) var<storage, read> AllMsg: array<f32>;
@group(0) @binding(4) var<storage, read> ForgetW: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> GainW: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read_write> Out: array<f32>;
@group(0) @binding(7) var<storage, read_write> Partials: array<f32>;
${BF16_HELPERS_WGSL}
fn unpack4_bf16(w: vec2<u32>) -> vec4<f32> {
	return vec4<f32>(
		bitcast<f32>(w.x << 16u), bitcast<f32>(w.x & 0xffff0000u),
		bitcast<f32>(w.y << 16u), bitcast<f32>(w.y & 0xffff0000u),
	);
}
var<workgroup> shZ: array<vec4<f32>, ${K * 16}>;
var<workgroup> shRed: array<f32, ${K * 4}>;
var<workgroup> shFallback: array<f32, 128>;

@compute @workgroup_size(128)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_invocation_id) sgLane: u32,
	@builtin(subgroup_id) sgId: u32,
	@builtin(subgroup_size) sgSize: u32,
	@builtin(num_subgroups) sgCount: u32,
) {
	let chunk = wg.x;
	let g = wg.y;
	if (g >= p.numGates || p.gateRank == 0u || p.gateRank > 64u || (p.gateRank & 7u) != 0u) { return; }
	let fullSubgroups = sgSize == 32u && sgCount == 4u;
	let tid = lid.x;
	let H = p.hidden;
	let R4 = p.gateRank >> 2u;
	let totalZ4 = ${K}u * R4;
	for (var idx = tid; idx < totalZ4; idx += 128u) {
		let k = idx / R4;
		let r4 = idx - k * R4;
		shZ[k * 16u + r4] = MsgZ[(k * p.numGates + g) * R4 + r4];
	}
	workgroupBarrier();

	let j = chunk * 128u + tid;
${sqDecls}
	if (j < H) {
		let sharedH = (p.flags & 1u) != 0u;
		let octR = p.gateRank >> 3u;
		let fgRow = (g * H + j) * octR;
${accDecls}
		for (var q = 0u; q < octR; q++) {
			let fw = ForgetW[fgRow + q];
			let gw = GainW[fgRow + q];
			let fa = unpack4_bf16(fw.xy);
			let fb = unpack4_bf16(fw.zw);
			let ga = unpack4_bf16(gw.xy);
			let gb = unpack4_bf16(gw.zw);
${accUpdates}
		}
${mixStores}
	}
${reds}
	workgroupBarrier();
	if (tid == 0u) {
		let numChunks = (H + 127u) >> 7u;
${writePartials}
	}
}`;
}

/** 5d. High-occupancy Post-Gate RMSNorm. Dispatched (ceil(H/128), G, K), @workgroup_size(128). Storage: 3. */
const SPEC_MSG_POST_NORM_WGSL = /* wgsl */ `
${MSG_GATE_PARAMS_WGSL}
@group(0) @binding(0) var<uniform> p: MsgGateParams;
@group(0) @binding(1) var<storage, read> Partials: array<f32>;
@group(0) @binding(2) var<storage, read> NormW: array<u32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;
${BF16_HELPERS_WGSL}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let chunk = wg.x;
	let g = wg.y;
	let k = wg.z;
	let H = p.hidden;
	let j = chunk * 128u + lid.x;
	if (g >= p.numGates || k >= p.numTokens || j >= H) { return; }
	let numChunks = (H + 127u) >> 7u;
	let pBase = (k * p.numGates + g) * numChunks;
	var tot = 0.0;
	for (var c = 0u; c < numChunks; c++) { tot += Partials[pBase + c]; }
	let invOut = inverseSqrt(tot / f32(H) + p.eps);
	let sharedNorm = (p.flags & 2u) != 0u;
	let nPairsBase = select(g * (H >> 1u), 0u, sharedNorm);
	let nw = NormW[nPairsBase + (j >> 1u)];
	let w = select(unpack_bf16_lo(nw), unpack_bf16_hi(nw), (j & 1u) != 0u);
	let idx = g * p.maxK * H + k * H + j;
	Out[idx] = Out[idx] * invOut * w;
}`;

/** 5a-wide. Gate-major T-wide MessageGate Prep -> MsgHmWide[G, capT, 2*H]. Dispatched (G * 2, T, 1). Storage: 3. */
const SPEC_MSG_PREP_WIDE_WGSL = /* wgsl */ `enable subgroups;
${MSG_GATE_PARAMS_WGSL}
@group(0) @binding(0) var<uniform> p: MsgGateParams;
@group(0) @binding(1) var<storage, read> HIn: array<f32>;
@group(0) @binding(2) var<storage, read> AllMsg: array<f32>;
@group(0) @binding(3) var<storage, read_write> MsgHm: array<f32>;
${BF16_HELPERS_WGSL}
var<workgroup> shRed: array<f32, 4>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let g = wg.x >> 1u;
	let isMsg = (wg.x & 1u) != 0u;
	let k = wg.y;
	if (g >= p.numGates || k >= p.numTokens) { return; }
	let tid = lid.x;
	let H = p.hidden;
	let sharedH = (p.flags & 1u) != 0u;
	let bf16Down = (p.flags & 4u) != 0u;
	let srcBase = select(
		select(g * p.maxK * H, 0u, sharedH) + k * H,
		k * p.totalMsgH + p.mOffset + g * H,
		isMsg,
	);
	var ss = 0.0;
	for (var i = tid; i < H; i += 128u) {
		var v = 0.0;
		if (isMsg) { v = AllMsg[srcBase + i]; } else { v = HIn[srcBase + i]; }
		ss += v * v;
	}
	let sg = subgroupAdd(ss);
	if ((tid & 31u) == 0u) { shRed[tid >> 5u] = sg; }
	workgroupBarrier();
	let inv = inverseSqrt((shRed[0] + shRed[1] + shRed[2] + shRed[3]) / f32(H) + p.eps);
	let dstBase = (g * p.maxK + k) * (2u * H) + select(0u, H, isMsg);
	for (var i = tid; i < H; i += 128u) {
		var v = 0.0;
		if (isMsg) { v = AllMsg[srcBase + i]; } else { v = HIn[srcBase + i]; }
		v *= inv;
		if (bf16Down) { v = round_bf16_f32(v); }
		MsgHm[dstBase + i] = v;
	}
}`;

/**
 * 5b-wide. 2D register-tiled T-wide MessageGate Down:
 *   MsgZWide[g, t, r] = dot(DownW[g, r, :], MsgHmWide[g, t, :])
 *   Tile BM=16 (r), BN=16 (t), BK=32 (2H), @workgroup_size(8, 8, 1) -> 2x2 micro-tile/thread (4 accumulators).
 *   Dispatched (ceil(R/16), ceil(T/16), G). Storage: 3. Zero subgroup-size assumptions.
 */
const SPEC_MSG_DOWN_WIDE_WGSL = /* wgsl */ `
${MSG_GATE_PARAMS_WGSL}
@group(0) @binding(0) var<uniform> p: MsgGateParams;
@group(0) @binding(1) var<storage, read> MsgHm: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> DownW: array<u32>;
@group(0) @binding(3) var<storage, read_write> MsgZ: array<f32>;
${BF16_HELPERS_WGSL}

var<workgroup> smW: array<f32, 640>; // 32 * 20
var<workgroup> smX: array<f32, 640>; // 32 * 20

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let g = wg.z;
	if (g >= p.numGates) { return; }
	let tx = lid.x;
	let ty = lid.y;
	let tid = ty * 8u + tx;
	let mBase = wg.x * 16u;
	let nBase = wg.y * 16u;
	let H = p.hidden;
	let twoH = H << 1u;
	let cols4 = H >> 1u;
	let R = p.gateRank;
	let T = p.numTokens;
	let maxK = p.maxK;

	var a00 = 0.0;
	var a10 = 0.0;
	var a01 = 0.0;
	var a11 = 0.0;

	for (var k0 = 0u; k0 < twoH; k0 += 32u) {
		for (var s = 0u; s < 4u; s++) {
			let idx = tid + s * 64u;
			let lr = idx >> 4u;
			let pc = idx & 15u;
			let gr = mBase + lr;
			let gc = k0 + pc * 2u;
			var v0 = 0.0;
			var v1 = 0.0;
			if (gr < R && gc < twoH) {
				let w = DownW[(g * R + gr) * H + (gc >> 1u)];
				v0 = unpack_bf16_lo(w);
				v1 = select(0.0, unpack_bf16_hi(w), gc + 1u < twoH);
			}
			smW[(pc * 2u) * 20u + lr] = v0;
			smW[(pc * 2u + 1u) * 20u + lr] = v1;
		}
		for (var s = 0u; s < 2u; s++) {
			let idx = tid + s * 64u;
			let lt = idx >> 3u;
			let qc = idx & 7u;
			let gt = nBase + lt;
			let gc4 = (k0 >> 2u) + qc;
			var xv = vec4<f32>(0.0);
			if (gt < T && gc4 < cols4) {
				xv = MsgHm[(g * maxK + gt) * cols4 + gc4];
			}
			let kb = (qc * 4u) * 20u + lt;
			smX[kb] = xv.x;
			smX[kb + 20u] = xv.y;
			smX[kb + 40u] = xv.z;
			smX[kb + 60u] = xv.w;
		}
		workgroupBarrier();

		let wOff = tx * 2u;
		let xOff = ty * 2u;
		for (var kk = 0u; kk < 32u; kk++) {
			let kb = kk * 20u;
			let w0 = smW[kb + wOff];
			let w1 = smW[kb + wOff + 1u];
			let x0 = smX[kb + xOff];
			let x1 = smX[kb + xOff + 1u];
			a00 = fma(w0, x0, a00);
			a10 = fma(w1, x0, a10);
			a01 = fma(w0, x1, a01);
			a11 = fma(w1, x1, a11);
		}
		workgroupBarrier();
	}

	let bf16Down = (p.flags & 4u) != 0u;
	let gr0 = mBase + tx * 2u;
	let gr1 = gr0 + 1u;
	let gt0 = nBase + ty * 2u;
	let gt1 = gt0 + 1u;
	if (gt0 < T) {
		let base = (g * maxK + gt0) * R;
		if (gr0 < R) { MsgZ[base + gr0] = select(a00, round_bf16_f32(a00), bf16Down); }
		if (gr1 < R) { MsgZ[base + gr1] = select(a10, round_bf16_f32(a10), bf16Down); }
	}
	if (gt1 < T) {
		let base = (g * maxK + gt1) * R;
		if (gr0 < R) { MsgZ[base + gr0] = select(a01, round_bf16_f32(a01), bf16Down); }
		if (gr1 < R) { MsgZ[base + gr1] = select(a11, round_bf16_f32(a11), bf16Down); }
	}
}`;

/**
 * 5c-wide. Coalesced token-tiled (BT=16) MessageGate Up+Mix+ChunkSS.
 *   Stages ForgetW & GainW coalesced across 32-channel sub-blocks (16x token reuse + 32x coalescing vs per-token),
 *   writes Out[G, capT, H] and Gate-major Partials[G, capT, numChunks].
 *   Dispatched (ceil(H/128), G, ceil(T/16)), @workgroup_size(128). Storage: 7. Zero subgroup assumptions.
 */
const SPEC_MSG_UP_MIX_WIDE_WGSL = /* wgsl */ `
${MSG_GATE_PARAMS_WGSL}
@group(0) @binding(0) var<uniform> p: MsgGateParams;
@group(0) @binding(1) var<storage, read> MsgZ: array<f32>;
@group(0) @binding(2) var<storage, read> HIn: array<f32>;
@group(0) @binding(3) var<storage, read> AllMsg: array<f32>;
@group(0) @binding(4) var<storage, read> ForgetW: array<u32>;
@group(0) @binding(5) var<storage, read> GainW: array<u32>;
@group(0) @binding(6) var<storage, read_write> Out: array<f32>;
@group(0) @binding(7) var<storage, read_write> Partials: array<f32>;
${BF16_HELPERS_WGSL}

var<workgroup> shZ: array<f32, 1024>;      // 16 * 64
var<workgroup> shF: array<u32, 1056>;      // 32 * 33 (bank-conflict-free)
var<workgroup> shG: array<u32, 1056>;      // 32 * 33
var<workgroup> shRed: array<f32, 128>;     // 4 * 32
var<workgroup> shChunkSq: array<f32, 16>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let chunk = wg.x;
	let g = wg.y;
	let tBase = wg.z * 16u;
	if (g >= p.numGates || tBase >= p.numTokens) { return; }
	let tid = lid.x;
	let H = p.hidden;
	let R = p.gateRank;
	let pairsR = R >> 1u;
	let maxK = p.maxK;
	let tokCount = min(16u, p.numTokens - tBase);
	let sharedH = (p.flags & 1u) != 0u;

	if (tid < 16u) { shChunkSq[tid] = 0.0; }
	let zTotal = tokCount * R;
	for (var idx = tid; idx < zTotal; idx += 128u) {
		let dt = idx / R;
		let r = idx - dt * R;
		shZ[dt * 64u + r] = MsgZ[(g * maxK + tBase + dt) * R + r];
	}
	workgroupBarrier();

	let tx = tid & 31u;
	let ty = tid >> 5u;
	let rBase = ty * 32u;
	let dt0 = ty * 4u;
	let dt1 = dt0 + 1u;
	let dt2 = dt0 + 2u;
	let dt3 = dt0 + 3u;
	let zOff0 = min(dt0, tokCount - 1u) * 64u;
	let zOff1 = min(dt1, tokCount - 1u) * 64u;
	let zOff2 = min(dt2, tokCount - 1u) * 64u;
	let zOff3 = min(dt3, tokCount - 1u) * 64u;
	let wRow = tx * 33u;
	let subTotal = 32u * pairsR;

	for (var sub = 0u; sub < 4u; sub++) {
		let jBase = chunk * 128u + sub * 32u;
		for (var idx = tid; idx < subTotal; idx += 128u) {
			let lj = idx / pairsR;
			let pr = idx - lj * pairsR;
			let gj = jBase + lj;
			var fw = 0u;
			var gw = 0u;
			if (gj < H) {
				let fgRow = (g * H + gj) * pairsR;
				fw = ForgetW[fgRow + pr];
				gw = GainW[fgRow + pr];
			}
			shF[lj * 33u + pr] = fw;
			shG[lj * 33u + pr] = gw;
		}
		workgroupBarrier();

		let gj = jBase + tx;
		let validJ = gj < H;
		var f0 = 0.0; var g0 = 0.0;
		var f1 = 0.0; var g1 = 0.0;
		var f2 = 0.0; var g2 = 0.0;
		var f3 = 0.0; var g3 = 0.0;
		for (var pr = 0u; pr < pairsR; pr++) {
			let fw = shF[wRow + pr];
			let gw = shG[wRow + pr];
			let fl = unpack_bf16_lo(fw);
			let fh = unpack_bf16_hi(fw);
			let gl = unpack_bf16_lo(gw);
			let gh = unpack_bf16_hi(gw);
			let r0 = pr * 2u;
			let r1 = r0 + 1u;
			{ let z0 = shZ[zOff0 + r0]; let z1 = shZ[zOff0 + r1]; f0 = fma(fl, z0, fma(fh, z1, f0)); g0 = fma(gl, z0, fma(gh, z1, g0)); }
			{ let z0 = shZ[zOff1 + r0]; let z1 = shZ[zOff1 + r1]; f1 = fma(fl, z0, fma(fh, z1, f1)); g1 = fma(gl, z0, fma(gh, z1, g1)); }
			{ let z0 = shZ[zOff2 + r0]; let z1 = shZ[zOff2 + r1]; f2 = fma(fl, z0, fma(fh, z1, f2)); g2 = fma(gl, z0, fma(gh, z1, g2)); }
			{ let z0 = shZ[zOff3 + r0]; let z1 = shZ[zOff3 + r1]; f3 = fma(fl, z0, fma(fh, z1, f3)); g3 = fma(gl, z0, fma(gh, z1, g3)); }
		}

		${[0, 1, 2, 3]
			.map(
				(i) => `{
			var sq = 0.0;
			if (validJ && dt${i} < tokCount) {
				let t = tBase + dt${i};
				let hBase = select(g * maxK * H, 0u, sharedH) + t * H;
				let mBase = t * p.totalMsgH + p.mOffset + g * H;
				let f = tanh(clamp(f${i}, -20.0, 20.0));
				let ga = tanh(clamp(g${i}, -20.0, 20.0));
				let mv = (1.0 - f) * HIn[hBase + gj] + ga * AllMsg[mBase + gj];
				Out[(g * maxK + t) * H + gj] = mv;
				sq = mv * mv;
			}
			shRed[rBase + tx] = sq;
			workgroupBarrier();
			if (tx < 16u) { shRed[rBase + tx] += shRed[rBase + tx + 16u]; }
			workgroupBarrier();
			if (tx < 8u) { shRed[rBase + tx] += shRed[rBase + tx + 8u]; }
			workgroupBarrier();
			if (tx < 4u) { shRed[rBase + tx] += shRed[rBase + tx + 4u]; }
			workgroupBarrier();
			if (tx < 2u) { shRed[rBase + tx] += shRed[rBase + tx + 2u]; }
			workgroupBarrier();
			if (tx == 0u && dt${i} < tokCount) { shChunkSq[dt${i}] += shRed[rBase] + shRed[rBase + 1u]; }
			workgroupBarrier();
		}`,
			)
			.join("\n\t\t")}
	}

	if (tid < tokCount) {
		let numChunks = (H + 127u) >> 7u;
		Partials[(g * maxK + tBase + tid) * numChunks + chunk] = shChunkSq[tid];
	}
}`;

/** 5d-wide. Gate-major Post-Gate RMSNorm for T-wide MessageGate. Dispatched (ceil(H/128), G, T). Storage: 3. */
const SPEC_MSG_POST_NORM_WIDE_WGSL = /* wgsl */ `
${MSG_GATE_PARAMS_WGSL}
@group(0) @binding(0) var<uniform> p: MsgGateParams;
@group(0) @binding(1) var<storage, read> Partials: array<f32>;
@group(0) @binding(2) var<storage, read> NormW: array<u32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;
${BF16_HELPERS_WGSL}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let chunk = wg.x;
	let g = wg.y;
	let k = wg.z;
	let H = p.hidden;
	let j = chunk * 128u + lid.x;
	if (g >= p.numGates || k >= p.numTokens || j >= H) { return; }
	let numChunks = (H + 127u) >> 7u;
	let pBase = (g * p.maxK + k) * numChunks;
	var tot = 0.0;
	for (var c = 0u; c < numChunks; c++) { tot += Partials[pBase + c]; }
	let invOut = inverseSqrt(tot / f32(H) + p.eps);
	let sharedNorm = (p.flags & 2u) != 0u;
	let nPairsBase = select(g * (H >> 1u), 0u, sharedNorm);
	let nw = NormW[nPairsBase + (j >> 1u)];
	let w = select(unpack_bf16_lo(nw), unpack_bf16_hi(nw), (j & 1u) != 0u);
	let idx = (g * p.maxK + k) * H + j;
	Out[idx] = Out[idx] * invOut * w;
}`;

/** 5d-wide. Gate-major 4-token-tiled Post-Gate RMSNorm for T-wide MessageGate. Dispatched (ceil(H/128), G, ceil(T/4)). Storage: 3. */
const SPEC_MSG_POST_NORM_WIDE_TILED_WGSL = /* wgsl */ `
${MSG_GATE_PARAMS_WGSL}
@group(0) @binding(0) var<uniform> p: MsgGateParams;
@group(0) @binding(1) var<storage, read> Partials: array<f32>;
@group(0) @binding(2) var<storage, read> NormW: array<u32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;
${BF16_HELPERS_WGSL}
var<workgroup> shInv: array<f32, 4>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let chunk = wg.x;
	let g = wg.y;
	let k0 = wg.z * 4u;
	let H = p.hidden;
	if (g >= p.numGates) { return; }
	let numChunks = (H + 127u) >> 7u;
	if (lid.x < 4u) {
		let k = k0 + lid.x;
		if (k < p.numTokens) {
			let pBase = (g * p.maxK + k) * numChunks;
			var tot = 0.0;
			for (var c = 0u; c < numChunks; c++) { tot += Partials[pBase + c]; }
			shInv[lid.x] = inverseSqrt(tot / f32(H) + p.eps);
		}
	}
	workgroupBarrier();
	let j = chunk * 128u + lid.x;
	if (j >= H) { return; }
	let sharedNorm = (p.flags & 2u) != 0u;
	let nPairsBase = select(g * (H >> 1u), 0u, sharedNorm);
	let nw = NormW[nPairsBase + (j >> 1u)];
	let w = select(unpack_bf16_lo(nw), unpack_bf16_hi(nw), (j & 1u) != 0u);
	let gBase = g * p.maxK;
	for (var dt = 0u; dt < 4u; dt++) {
		let k = k0 + dt;
		if (k < p.numTokens) {
			let idx = (gBase + k) * H + j;
			Out[idx] = Out[idx] * shInv[dt] * w;
		}
	}
}`;

/**
 * 5e-wide. Zero-barrier subgroup T-wide MessageGate Down (exact sg32, BT=4 tokens/WG, 4 rank rows/WG):
 *   Dispatched (ceil(R/4), ceil(T/4), G), @workgroup_size(32, 4, 1). Storage: 3.
 *   100% uniform control flow before subgroupAdd; 14.7x faster than tiled SPEC_MSG_DOWN_WIDE_WGSL on M5 Max.
 */
const SPEC_MSG_DOWN_WIDE_SG_WGSL = /* wgsl */ `enable subgroups;
requires subgroup_id;
${MSG_GATE_PARAMS_WGSL}
@group(0) @binding(0) var<uniform> p: MsgGateParams;
@group(0) @binding(1) var<storage, read> MsgHm: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> DownW: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> MsgZ: array<f32>;
${BF16_HELPERS_WGSL}

@compute @workgroup_size(32, 4, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(subgroup_invocation_id) lane: u32, @builtin(subgroup_id) sg: u32) {
	let r = wg.x * 4u + sg;
	let tBase = wg.y * 4u;
	let g = wg.z;
	let R = p.gateRank;
	let T = p.numTokens;
	let valid = g < p.numGates && r < R && tBase < T;
	let gClamped = min(g, p.numGates - 1u);
	let rClamped = min(r, R - 1u);
	let cols4 = p.hidden >> 1u;
	let wBase = (gClamped * R + rClamped) * cols4;
	let xb0 = (gClamped * p.maxK + min(tBase + 0u, T - 1u)) * cols4;
	let xb1 = (gClamped * p.maxK + min(tBase + 1u, T - 1u)) * cols4;
	let xb2 = (gClamped * p.maxK + min(tBase + 2u, T - 1u)) * cols4;
	let xb3 = (gClamped * p.maxK + min(tBase + 3u, T - 1u)) * cols4;
	var a0 = 0.0; var a1 = 0.0; var a2 = 0.0; var a3 = 0.0;
	for (var i = lane; i < cols4; i += 32u) {
		let wp = DownW[wBase + i];
		let wv = vec4<f32>(unpack_bf16_lo(wp.x), unpack_bf16_hi(wp.x), unpack_bf16_lo(wp.y), unpack_bf16_hi(wp.y));
		a0 += dot(wv, MsgHm[xb0 + i]);
		a1 += dot(wv, MsgHm[xb1 + i]);
		a2 += dot(wv, MsgHm[xb2 + i]);
		a3 += dot(wv, MsgHm[xb3 + i]);
	}
	a0 = subgroupAdd(a0);
	a1 = subgroupAdd(a1);
	a2 = subgroupAdd(a2);
	a3 = subgroupAdd(a3);
	if (lane == 0u && valid) {
		let bf16Down = (p.flags & 4u) != 0u;
		if (tBase + 0u < T) { MsgZ[(g * p.maxK + tBase + 0u) * R + r] = select(a0, round_bf16_f32(a0), bf16Down); }
		if (tBase + 1u < T) { MsgZ[(g * p.maxK + tBase + 1u) * R + r] = select(a1, round_bf16_f32(a1), bf16Down); }
		if (tBase + 2u < T) { MsgZ[(g * p.maxK + tBase + 2u) * R + r] = select(a2, round_bf16_f32(a2), bf16Down); }
		if (tBase + 3u < T) { MsgZ[(g * p.maxK + tBase + 3u) * R + r] = select(a3, round_bf16_f32(a3), bf16Down); }
	}
}`;

/**
 * 5f-wide. 2-barrier subgroup T-wide MessageGate Up+Mix+ChunkSS (exact sg32, 128 channels x 16 tokens/WG):
 *   Replaces 101 shared-memory reduction barriers with subgroupAdd; register-caches ForgetW/GainW for R=16.
 *   Dispatched (ceil(H/128), G, ceil(T/16)), @workgroup_size(128, 1, 1). Storage: 7.
 */
const SPEC_MSG_UP_MIX_WIDE_SG_WGSL = /* wgsl */ `enable subgroups;
requires subgroup_id;
${MSG_GATE_PARAMS_WGSL}
@group(0) @binding(0) var<uniform> p: MsgGateParams;
@group(0) @binding(1) var<storage, read> MsgZ: array<f32>;
@group(0) @binding(2) var<storage, read> HIn: array<f32>;
@group(0) @binding(3) var<storage, read> AllMsg: array<f32>;
@group(0) @binding(4) var<storage, read> ForgetW: array<u32>;
@group(0) @binding(5) var<storage, read> GainW: array<u32>;
@group(0) @binding(6) var<storage, read_write> Out: array<f32>;
@group(0) @binding(7) var<storage, read_write> Partials: array<f32>;
${BF16_HELPERS_WGSL}

var<workgroup> shZ: array<f32, 1024>;   // 16 * 64
var<workgroup> shSubSq: array<f32, 64>; // 4 subgroups * 16 tokens

@compute @workgroup_size(128, 1, 1)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_invocation_id) sgLane: u32,
	@builtin(subgroup_id) sgId: u32,
) {
	let chunk = wg.x;
	let g = wg.y;
	let tBase = wg.z * 16u;
	if (g >= p.numGates || tBase >= p.numTokens) { return; }
	let tid = lid.x;
	let H = p.hidden;
	let R = p.gateRank;
	let pairsR = R >> 1u;
	let maxK = p.maxK;
	let tokCount = min(16u, p.numTokens - tBase);
	let sharedH = (p.flags & 1u) != 0u;

	let zTotal = tokCount * R;
	for (var idx = tid; idx < zTotal; idx += 128u) {
		let dt = idx / R;
		let r = idx - dt * R;
		shZ[dt * 64u + r] = MsgZ[(g * maxK + tBase + dt) * R + r];
	}
	workgroupBarrier();

	let gj = chunk * 128u + tid;
	let validJ = gj < H;
	let fgRow = (g * H + min(gj, H - 1u)) * pairsR;
	var fW0 = 0u; var fW1 = 0u; var fW2 = 0u; var fW3 = 0u; var fW4 = 0u; var fW5 = 0u; var fW6 = 0u; var fW7 = 0u;
	var gW0 = 0u; var gW1 = 0u; var gW2 = 0u; var gW3 = 0u; var gW4 = 0u; var gW5 = 0u; var gW6 = 0u; var gW7 = 0u;
	if (validJ && pairsR == 8u) {
		fW0 = ForgetW[fgRow + 0u]; fW1 = ForgetW[fgRow + 1u]; fW2 = ForgetW[fgRow + 2u]; fW3 = ForgetW[fgRow + 3u];
		fW4 = ForgetW[fgRow + 4u]; fW5 = ForgetW[fgRow + 5u]; fW6 = ForgetW[fgRow + 6u]; fW7 = ForgetW[fgRow + 7u];
		gW0 = GainW[fgRow + 0u]; gW1 = GainW[fgRow + 1u]; gW2 = GainW[fgRow + 2u]; gW3 = GainW[fgRow + 3u];
		gW4 = GainW[fgRow + 4u]; gW5 = GainW[fgRow + 5u]; gW6 = GainW[fgRow + 6u]; gW7 = GainW[fgRow + 7u];
	}

	for (var dt = 0u; dt < tokCount; dt++) {
		let zb = dt * 64u;
		var fv = 0.0;
		var gv = 0.0;
		if (validJ) {
			if (pairsR == 8u) {
				fv = fma(unpack_bf16_lo(fW0), shZ[zb + 0u], fma(unpack_bf16_hi(fW0), shZ[zb + 1u], fv));
				fv = fma(unpack_bf16_lo(fW1), shZ[zb + 2u], fma(unpack_bf16_hi(fW1), shZ[zb + 3u], fv));
				fv = fma(unpack_bf16_lo(fW2), shZ[zb + 4u], fma(unpack_bf16_hi(fW2), shZ[zb + 5u], fv));
				fv = fma(unpack_bf16_lo(fW3), shZ[zb + 6u], fma(unpack_bf16_hi(fW3), shZ[zb + 7u], fv));
				fv = fma(unpack_bf16_lo(fW4), shZ[zb + 8u], fma(unpack_bf16_hi(fW4), shZ[zb + 9u], fv));
				fv = fma(unpack_bf16_lo(fW5), shZ[zb + 10u], fma(unpack_bf16_hi(fW5), shZ[zb + 11u], fv));
				fv = fma(unpack_bf16_lo(fW6), shZ[zb + 12u], fma(unpack_bf16_hi(fW6), shZ[zb + 13u], fv));
				fv = fma(unpack_bf16_lo(fW7), shZ[zb + 14u], fma(unpack_bf16_hi(fW7), shZ[zb + 15u], fv));
				gv = fma(unpack_bf16_lo(gW0), shZ[zb + 0u], fma(unpack_bf16_hi(gW0), shZ[zb + 1u], gv));
				gv = fma(unpack_bf16_lo(gW1), shZ[zb + 2u], fma(unpack_bf16_hi(gW1), shZ[zb + 3u], gv));
				gv = fma(unpack_bf16_lo(gW2), shZ[zb + 4u], fma(unpack_bf16_hi(gW2), shZ[zb + 5u], gv));
				gv = fma(unpack_bf16_lo(gW3), shZ[zb + 6u], fma(unpack_bf16_hi(gW3), shZ[zb + 7u], gv));
				gv = fma(unpack_bf16_lo(gW4), shZ[zb + 8u], fma(unpack_bf16_hi(gW4), shZ[zb + 9u], gv));
				gv = fma(unpack_bf16_lo(gW5), shZ[zb + 10u], fma(unpack_bf16_hi(gW5), shZ[zb + 11u], gv));
				gv = fma(unpack_bf16_lo(gW6), shZ[zb + 12u], fma(unpack_bf16_hi(gW6), shZ[zb + 13u], gv));
				gv = fma(unpack_bf16_lo(gW7), shZ[zb + 14u], fma(unpack_bf16_hi(gW7), shZ[zb + 15u], gv));
			} else {
				for (var pr = 0u; pr < pairsR; pr++) {
					let fw = ForgetW[fgRow + pr];
					let gw = GainW[fgRow + pr];
					let z0 = shZ[zb + pr * 2u];
					let z1 = shZ[zb + pr * 2u + 1u];
					fv = fma(unpack_bf16_lo(fw), z0, fma(unpack_bf16_hi(fw), z1, fv));
					gv = fma(unpack_bf16_lo(gw), z0, fma(unpack_bf16_hi(gw), z1, gv));
				}
			}
		}
		var sq = 0.0;
		if (validJ) {
			let t = tBase + dt;
			let hBase = select(g * maxK * H, 0u, sharedH) + t * H;
			let mBase = t * p.totalMsgH + p.mOffset + g * H;
			let f = tanh(clamp(fv, -20.0, 20.0));
			let ga = tanh(clamp(gv, -20.0, 20.0));
			let mv = (1.0 - f) * HIn[hBase + gj] + ga * AllMsg[mBase + gj];
			Out[(g * maxK + t) * H + gj] = mv;
			sq = mv * mv;
		}
		let sgSum = subgroupAdd(sq);
		if (sgLane == 0u) { shSubSq[sgId * 16u + dt] = sgSum; }
	}
	workgroupBarrier();
	if (tid < tokCount) {
		let numChunks = (H + 127u) >> 7u;
		Partials[(g * maxK + tBase + tid) * numChunks + chunk] =
			shSubSq[tid] + shSubSq[16u + tid] + shSubSq[32u + tid] + shSubSq[48u + tid];
	}
}`;

/**
 * 5g-wide. High-occupancy zero-barrier subgroup BF16 Router GEMM (exact sg32, 4 rows x 8 tokens/WG):
 *   Dispatched (ceil(M/4), ceil(N/8), 1), @workgroup_size(32, 4, 1). Storage: 3.
 *   Reuses exact bf16GemmParams uniform; 9.4x faster than 2x2-WG bf16GemmWGSL for E=128, T=128.
 */
const SPEC_ROUTER_SG_T8_WGSL = /* wgsl */ `enable subgroups;
requires subgroup_id;
struct GemmParams { M: u32, N: u32, K: u32, _pad: u32 }
@group(0) @binding(0) var<uniform> p: GemmParams;
@group(0) @binding(1) var<storage, read> W: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;

@compute @workgroup_size(32, 4, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(subgroup_invocation_id) lane: u32, @builtin(subgroup_id) sg: u32) {
	let row = wg.x * 4u + sg;
	let tBase = wg.y * 8u;
	let validRow = row < p.M;
	let rowClamped = min(row, p.M - 1u);
	let K4 = p.K >> 2u;
	let wBase = rowClamped * K4;
	let t0 = min(tBase + 0u, p.N - 1u) * K4;
	let t1 = min(tBase + 1u, p.N - 1u) * K4;
	let t2 = min(tBase + 2u, p.N - 1u) * K4;
	let t3 = min(tBase + 3u, p.N - 1u) * K4;
	let t4 = min(tBase + 4u, p.N - 1u) * K4;
	let t5 = min(tBase + 5u, p.N - 1u) * K4;
	let t6 = min(tBase + 6u, p.N - 1u) * K4;
	let t7 = min(tBase + 7u, p.N - 1u) * K4;
	var a0 = 0.0; var a1 = 0.0; var a2 = 0.0; var a3 = 0.0;
	var a4 = 0.0; var a5 = 0.0; var a6 = 0.0; var a7 = 0.0;
	for (var i = lane; i < K4; i += 32u) {
		let wp = W[wBase + i];
		let wv = vec4<f32>(
			bitcast<f32>(wp.x << 16u),
			bitcast<f32>(wp.x & 0xffff0000u),
			bitcast<f32>(wp.y << 16u),
			bitcast<f32>(wp.y & 0xffff0000u),
		);
		a0 += dot(wv, X[t0 + i]); a1 += dot(wv, X[t1 + i]); a2 += dot(wv, X[t2 + i]); a3 += dot(wv, X[t3 + i]);
		a4 += dot(wv, X[t4 + i]); a5 += dot(wv, X[t5 + i]); a6 += dot(wv, X[t6 + i]); a7 += dot(wv, X[t7 + i]);
	}
	a0 = subgroupAdd(a0); a1 = subgroupAdd(a1); a2 = subgroupAdd(a2); a3 = subgroupAdd(a3);
	a4 = subgroupAdd(a4); a5 = subgroupAdd(a5); a6 = subgroupAdd(a6); a7 = subgroupAdd(a7);
	if (lane == 0u && validRow) {
		if (tBase + 0u < p.N) { Y[(tBase + 0u) * p.M + row] = a0; }
		if (tBase + 1u < p.N) { Y[(tBase + 1u) * p.M + row] = a1; }
		if (tBase + 2u < p.N) { Y[(tBase + 2u) * p.M + row] = a2; }
		if (tBase + 3u < p.N) { Y[(tBase + 3u) * p.M + row] = a3; }
		if (tBase + 4u < p.N) { Y[(tBase + 4u) * p.M + row] = a4; }
		if (tBase + 5u < p.N) { Y[(tBase + 5u) * p.M + row] = a5; }
		if (tBase + 6u < p.N) { Y[(tBase + 6u) * p.M + row] = a6; }
		if (tBase + 7u < p.N) { Y[(tBase + 7u) * p.M + row] = a7; }
	}
}`;

/**
 * 5h-wide. Parallel subgroup Router Top-K (exact sg32, E <= 128, topK <= 16):
 *   Bit-identical lowest-index tie-breaking to SPEC_ROUTER_TOPK_WGSL; 18.5x faster across 48 visits.
 *   Dispatched (T, 1, 1), @workgroup_size(128, 1, 1). Storage: 4.
 */
const SPEC_ROUTER_TOPK_PAR_WGSL = /* wgsl */ `enable subgroups;
requires subgroup_id;
struct RouterParams { numTokens: u32, numExperts: u32, topK: u32, routeScale: f32 }
@group(0) @binding(0) var<uniform> p: RouterParams;
@group(0) @binding(1) var<storage, read> Logits: array<f32>;
@group(0) @binding(2) var<storage, read> Bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> RouteIds: array<u32>;
@group(0) @binding(4) var<storage, read_write> RouteWeights: array<f32>;

var<workgroup> shMax: array<f32, 4>;
var<workgroup> shIdx: array<u32, 4>;
var<workgroup> shSelIdx: array<u32, 16>;
var<workgroup> shSelSig: array<f32, 16>;

fn sigmoid_safe(x: f32) -> f32 {
	let s = 1.0 / (1.0 + exp(-abs(x)));
	return select(1.0 - s, s, x >= 0.0);
}

@compute @workgroup_size(128, 1, 1)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_invocation_id) sgLane: u32,
	@builtin(subgroup_id) sgId: u32,
) {
	let k = wg.x;
	if (k >= p.numTokens) { return; }
	let e = lid.x;
	let valid = e < p.numExperts;
	let eClamped = min(e, p.numExperts - 1u);
	let mySig = select(0.0, sigmoid_safe(Logits[k * p.numExperts + eClamped]), valid);
	var myScore = select(-3.4028234e38, mySig + Bias[eClamped], valid);
	var taken = !valid;
	for (var j = 0u; j < p.topK; j++) {
		let curScore = select(myScore, -3.4028234e38, taken);
		let sgM = subgroupMax(curScore);
		if (sgLane == 0u) { shMax[sgId] = sgM; }
		workgroupBarrier();
		let gMax = max(max(shMax[0], shMax[1]), max(shMax[2], shMax[3]));
		let cand = select(128u, e, !taken && curScore == gMax);
		let sgI = subgroupMin(cand);
		if (sgLane == 0u) { shIdx[sgId] = sgI; }
		workgroupBarrier();
		let bestIdx = min(min(shIdx[0], shIdx[1]), min(shIdx[2], shIdx[3]));
		if (e == bestIdx) {
			taken = true;
			shSelIdx[j] = bestIdx;
			shSelSig[j] = mySig;
		}
	}
	workgroupBarrier();
	if (e == 0u) {
		let base = k * p.topK;
		var wSum = 0.0;
		for (var j = 0u; j < p.topK; j++) { wSum += shSelSig[j]; }
		let norm = select(0.0, p.routeScale / wSum, wSum > 0.0);
		for (var j = 0u; j < p.topK; j++) {
			RouteIds[base + j] = shSelIdx[j];
			RouteWeights[base + j] = shSelSig[j] * norm;
		}
	}
}`;

/**
 * 5i-wide. Parallel atomic-histogram + subgroupExclusiveAdd K-step tile planner (exact sg32, E <= 128, pairs <= 4096,
 * T <= 4096, topK <= 16). Packs 2x u16 `(tok << 4) | slot` per atomic u32 in 8 KiB smem (< 10.5 KiB total) so T=256/512
 * prefill avoids the slow serial tile builder for both TILE_M=8 (0-ULP bit-identical outputs) and TILE_M=32.
 * Dispatched (1, 1, 1), @workgroup_size(128, 1, 1). Storage: 4.
 */
function specBuildTilesFastWGSL(tileM: 8 | 32): string {
	const tileShift = tileM === 8 ? 3 : 5;
	const tileMask = tileM - 1;
	const tileStruct =
		tileM === 8
			? `struct ExpertTileOut { expert: u32, count: u32, _pad0: u32, _pad1: u32, p0: vec4<u32>, p1: vec4<u32>, }`
			: `struct ExpertTileOut { expert: u32, count: u32, _pad0: u32, _pad1: u32, p: array<vec4<u32>, 8>, }`;
	const emitTileWrite =
		tileM === 8
			? `	var ti = 0u;
	for (var off = 0u; off < cnt; off += 8u) {
		let take = min(8u, cnt - off);
		var buf: array<u32, 8>;
		for (var m = 0u; m < 8u; m++) {
			let gi = pairBase + off + select(0u, m, m < take);
			let w = atomicLoad(&shPairs[gi >> 1u]);
			let p16 = (w >> ((gi & 1u) << 4u)) & 0xffffu;
			buf[m] = ((p16 >> 4u) << 8u) | (p16 & 0xfu);
		}
		Tiles[tileBase + ti] = ExpertTileOut(
			e, take, 0u, 0u,
			vec4<u32>(buf[0], buf[1], buf[2], buf[3]),
			vec4<u32>(buf[4], buf[5], buf[6], buf[7]),
		);
		ti += 1u;
	}`
			: `	var ti = 0u;
	for (var off = 0u; off < cnt; off += 32u) {
		let take = min(32u, cnt - off);
		var pArr: array<vec4<u32>, 8>;
		for (var v = 0u; v < 8u; v++) {
			var q = vec4<u32>(0u);
			for (var lane = 0u; lane < 4u; lane++) {
				let m = v * 4u + lane;
				let gi = pairBase + off + select(0u, m, m < take);
				let w = atomicLoad(&shPairs[gi >> 1u]);
				let p16 = (w >> ((gi & 1u) << 4u)) & 0xffffu;
				let val = ((p16 >> 4u) << 8u) | (p16 & 0xfu);
				if (lane == 0u) { q.x = val; }
				else if (lane == 1u) { q.y = val; }
				else if (lane == 2u) { q.z = val; }
				else { q.w = val; }
			}
			pArr[v] = q;
		}
		Tiles[tileBase + ti] = ExpertTileOut(e, take, 0u, 0u, pArr);
		ti += 1u;
	}`;
	return /* wgsl */ `enable subgroups;
requires subgroup_id;
struct PlanUniform {
	numTokens: u32, topK: u32, numExperts: u32, gateUpWgX: u32,
	downWgX: u32, _p0: u32, _p1: u32, _p2: u32,
}
${tileStruct}
@group(0) @binding(0) var<uniform> d: PlanUniform;
@group(0) @binding(1) var<storage, read> RouteIds: array<u32>;
@group(0) @binding(2) var<storage, read_write> Tiles: array<ExpertTileOut>;
@group(0) @binding(3) var<storage, read_write> IndirectGateUp: array<u32>;
@group(0) @binding(4) var<storage, read_write> IndirectDown: array<u32>;

var<workgroup> shCnt: array<atomic<u32>, 128>;
var<workgroup> shCur: array<atomic<u32>, 128>;
var<workgroup> shPairBase: array<u32, 128>;
var<workgroup> shTileBase: array<u32, 128>;
var<workgroup> shSgPairSum: array<u32, 4>;
var<workgroup> shSgTileSum: array<u32, 4>;
// Packed 2x u16 (tok << 4) | slot per atomic u32: covers 4096 pairs (T=512 x topK=8) in 8,192 B (< 10.5 KiB total).
// Pair order within an expert is permutation-invariant for MoE gate_up/down (each pair writes a disjoint row -> 0-ULP identical).
var<workgroup> shPairs: array<atomic<u32>, 2048>;

@compute @workgroup_size(128, 1, 1)
fn main(
	@builtin(subgroup_invocation_id) sgLane: u32,
	@builtin(subgroup_id) sgId: u32,
) {
	let e = sgId * 32u + sgLane;
	let totalPairs = d.numTokens * d.topK;
	atomicStore(&shCnt[e], 0u);
	atomicStore(&shCur[e], 0u);
	let clearWords = (totalPairs + 1u) >> 1u;
	for (var w = e; w < clearWords; w += 128u) {
		atomicStore(&shPairs[w], 0u);
	}
	workgroupBarrier();

	for (var i = e; i < totalPairs; i += 128u) {
		let rid = RouteIds[i];
		if (rid < d.numExperts) { atomicAdd(&shCnt[rid], 1u); }
	}
	workgroupBarrier();

	let cnt = select(0u, atomicLoad(&shCnt[e]), e < d.numExperts);
	let nTiles = (cnt + ${tileMask}u) >> ${tileShift}u;
	let exP = subgroupExclusiveAdd(cnt);
	let exT = subgroupExclusiveAdd(nTiles);
	if (sgLane == 31u) {
		shSgPairSum[sgId] = exP + cnt;
		shSgTileSum[sgId] = exT + nTiles;
	}
	workgroupBarrier();
	var pOff = 0u;
	var tOff = 0u;
	for (var s = 0u; s < sgId; s++) {
		pOff += shSgPairSum[s];
		tOff += shSgTileSum[s];
	}
	let pairBase = pOff + exP;
	let tileBase = tOff + exT;
	shPairBase[e] = pairBase;
	shTileBase[e] = tileBase;
	if (e == 127u) {
		let totalTiles = tileBase + nTiles;
		IndirectGateUp[0] = d.gateUpWgX; IndirectGateUp[1] = totalTiles; IndirectGateUp[2] = 1u;
		IndirectDown[0] = d.downWgX; IndirectDown[1] = totalTiles; IndirectDown[2] = 1u;
	}
	workgroupBarrier();

	for (var i = e; i < totalPairs; i += 128u) {
		let rid = RouteIds[i];
		if (rid < d.numExperts) {
			let pos = atomicAdd(&shCur[rid], 1u);
			let idx = shPairBase[rid] + pos;
			let tok = i / d.topK;
			let slot = i - tok * d.topK;
			let p16 = ((tok << 4u) | (slot & 0xfu)) & 0xffffu;
			atomicOr(&shPairs[idx >> 1u], p16 << ((idx & 1u) << 4u));
		}
	}
	workgroupBarrier();

	if (cnt == 0u || e >= d.numExperts) { return; }
${emitTileWrite}
}`;
}
const SPEC_BUILD_TILES_FAST_WGSL = specBuildTilesFastWGSL(8);
const SPEC_BUILD_TILES_FAST_M32_WGSL = specBuildTilesFastWGSL(32);

/**
 * 6. Fast Register-Resident Specialized Batched K=1..8 BF16 GEMM (4 subgroups x 32 lanes, R=2 rows/subgroup).
 *    Each K gets its own tiny shader (2*K scalar accumulators -> zero Metal register spill / compile stall).
 *    Dispatched (ceil(rows / 8), 1, 1), @workgroup_size(32, 4, 1). Storage: 3.
 */
export function specBf16GemmWGSL(K: number): string {
	const ks = Array.from({ length: K }, (_, i) => i);
	const decls = ks.map((k) => `\tvar a0_${k} = 0.0; var a1_${k} = 0.0;`).join("\n");
	const body = ks
		.map((k) => `\t\t{ let xv = X[${k}u * cols4 + c]; a0_${k} += dot(w0, xv); a1_${k} += dot(w1, xv); }`)
		.join("\n");
	const stores = ks
		.map(
			(k) => `\t{
		var s0 = subgroupAdd(a0_${k});
		var s1 = subgroupAdd(a1_${k});
		if (hasCap) {
			s0 = p.softcap * tanh(clamp(s0 / p.softcap, -20.0, 20.0));
			s1 = p.softcap * tanh(clamp(s1 / p.softcap, -20.0, 20.0));
		}
		if (lane == 0u) {
			if (v0) { Y[${k}u * p.rows + r0] = s0; }
			if (v1) { Y[${k}u * p.rows + r1] = s1; }
		}
	}`,
		)
		.join("\n");

	return /* wgsl */ `enable subgroups;
struct GemmParams { rows: u32, cols: u32, numTokens: u32, softcap: f32 }
@group(0) @binding(0) var<uniform> p: GemmParams;
@group(0) @binding(1) var<storage, read> W: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;

fn unpack4_bf16(w: vec2<u32>) -> vec4<f32> {
	return vec4<f32>(
		bitcast<f32>(w.x << 16u),
		bitcast<f32>(w.x & 0xffff0000u),
		bitcast<f32>(w.y << 16u),
		bitcast<f32>(w.y & 0xffff0000u),
	);
}

@compute @workgroup_size(32, 4, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lane = lid.x;
	let sg = lid.y;
	let r0 = wg.x * 8u + sg * 2u;
	let r1 = r0 + 1u;
	let v0 = r0 < p.rows;
	let v1 = r1 < p.rows;
	let rc0 = min(r0, p.rows - 1u);
	let rc1 = min(r1, p.rows - 1u);
	let cols4 = p.cols >> 2u;
	let wBase0 = rc0 * cols4;
	let wBase1 = rc1 * cols4;
	let hasCap = p.softcap > 0.0;
${decls}
	for (var c = lane; c < cols4; c += 32u) {
		let w0 = unpack4_bf16(W[wBase0 + c]);
		let w1 = unpack4_bf16(W[wBase1 + c]);
${body}
	}
${stores}
}`;
}

/**
 * 6a-small. Single-Row 1-Subgroup Batched K=1..8 BF16 GEMM (1 subgroup x 32 lanes, R=1 row/WG).
 *           Gives 128 workgroups (vs 16) for small-row BF16 GEMMs like the 128-expert router while
 *           keeping identical 32-lane left-to-right accumulation and `subgroupAdd` order (0-ULP bit-exact).
 *           Dispatched (rows, 1, 1), @workgroup_size(32, 1, 1). Storage: 3.
 */
export function specBf16SmallRowGemmWGSL(K: number, splitSubgroups: 1 | 4 = 1): string {
	const ks = Array.from({ length: K }, (_, i) => i);
	if (splitSubgroups === 4) {
		const decls = ks.map((k) => `\tvar a0_${k} = 0.0;`).join("\n");
		const body = ks
			.map((k) => `\t\t{ let xv = X[${k}u * cols4 + c]; a0_${k} += dot(w0, xv); }`)
			.join("\n");
		const reds = ks
			.map(
				(k) => `\tif (fullSubgroups) {
		let s = subgroupAdd(a0_${k});
		if (lane == 0u) { shRed[${k}u * 4u + sg] = s; }
	} else {
		shFallback[tid] = a0_${k};
		workgroupBarrier();
		if (tid < 64u) { shFallback[tid] += shFallback[tid + 64u]; }
		workgroupBarrier();
		if (tid < 32u) { shFallback[tid] += shFallback[tid + 32u]; }
		workgroupBarrier();
		if (tid < 16u) { shFallback[tid] += shFallback[tid + 16u]; }
		workgroupBarrier();
		if (tid < 8u) { shFallback[tid] += shFallback[tid + 8u]; }
		workgroupBarrier();
		if (tid < 4u) { shFallback[tid] += shFallback[tid + 4u]; }
		workgroupBarrier();
		if (tid < 4u) { shRed[${k}u * 4u + tid] = shFallback[tid]; }
		workgroupBarrier();
	}`,
			)
			.join("\n");
		const stores = ks
			.map(
				(k) => `\t\t{
			let b = ${k}u * 4u;
			var s0 = (shRed[b] + shRed[b + 1u]) + (shRed[b + 2u] + shRed[b + 3u]);
			if (hasCap) {
				s0 = p.softcap * tanh(clamp(s0 / p.softcap, -20.0, 20.0));
			}
			Y[${k}u * p.rows + r0] = s0;
		}`,
			)
			.join("\n");
		return /* wgsl */ `enable subgroups;
requires subgroup_id;
struct GemmParams { rows: u32, cols: u32, numTokens: u32, softcap: f32 }
@group(0) @binding(0) var<uniform> p: GemmParams;
@group(0) @binding(1) var<storage, read> W: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;

fn unpack4_bf16(w: vec2<u32>) -> vec4<f32> {
	return vec4<f32>(
		bitcast<f32>(w.x << 16u),
		bitcast<f32>(w.x & 0xffff0000u),
		bitcast<f32>(w.y << 16u),
		bitcast<f32>(w.y & 0xffff0000u),
	);
}
var<workgroup> shRed: array<f32, ${K * 4}>;
var<workgroup> shFallback: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_invocation_id) sgLane: u32,
	@builtin(subgroup_id) sgId: u32,
	@builtin(subgroup_size) sgSize: u32,
	@builtin(num_subgroups) sgCount: u32,
) {
	let r0 = wg.x;
	if (r0 >= p.rows) { return; }
	let fullSubgroups = sgSize == 32u && sgCount == 4u;
	let tid = lid.x;
	let lane = select(tid & 31u, sgLane, fullSubgroups);
	let sg = select(tid >> 5u, sgId, fullSubgroups);
	let cols4 = p.cols >> 2u;
	let wBase0 = r0 * cols4;
${decls}
	for (var c = tid; c < cols4; c += 128u) {
		let w0 = unpack4_bf16(W[wBase0 + c]);
${body}
	}
${reds}
	workgroupBarrier();
	if (tid == 0u) {
		let hasCap = p.softcap > 0.0;
${stores}
	}
}`;
	}
	const decls = ks.map((k) => `\tvar a0_${k} = 0.0;`).join("\n");
	const body = ks
		.map((k) => `\t\t{ let xv = X[${k}u * cols4 + c]; a0_${k} += dot(w0, xv); }`)
		.join("\n");
	const stores = ks
		.map(
			(k) => `\t{
		var s0 = subgroupAdd(a0_${k});
		if (hasCap) {
			s0 = p.softcap * tanh(clamp(s0 / p.softcap, -20.0, 20.0));
		}
		if (lane == 0u) {
			if (v0) { Y[${k}u * p.rows + r0] = s0; }
		}
	}`,
		)
		.join("\n");

	return /* wgsl */ `enable subgroups;
struct GemmParams { rows: u32, cols: u32, numTokens: u32, softcap: f32 }
@group(0) @binding(0) var<uniform> p: GemmParams;
@group(0) @binding(1) var<storage, read> W: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;

fn unpack4_bf16(w: vec2<u32>) -> vec4<f32> {
	return vec4<f32>(
		bitcast<f32>(w.x << 16u),
		bitcast<f32>(w.x & 0xffff0000u),
		bitcast<f32>(w.y << 16u),
		bitcast<f32>(w.y & 0xffff0000u),
	);
}

@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lane = lid.x;
	let r0 = wg.x;
	let v0 = r0 < p.rows;
	let rc0 = min(r0, p.rows - 1u);
	let cols4 = p.cols >> 2u;
	let wBase0 = rc0 * cols4;
	let hasCap = p.softcap > 0.0;
${decls}
	for (var c = lane; c < cols4; c += 32u) {
		let w0 = unpack4_bf16(W[wBase0 + c]);
${body}
	}
${stores}
}`;
}

/**
 * 6b. Single-Read Zero-Barrier Batched K=1..8 Q8_G64 Dense GEMM (4 subgroups x 32 lanes, R=2 rows/subgroup).
 *     Streams Q8Data (vec2<u32> 8-byte coalesced loads) + Q8Meta ONCE for ALL K=1..8 tokens with split
 *     pk.x / pk.y weight unpack to halve peak live weight registers while reusing X across 2 rows.
 *     Consumes `inkling-dense-quant.ts` (`QUANTIZE_BF16_TO_Q8_G64_WGSL`) buffers directly.
 *     Dispatched (ceil(rows / 8), 1, 1), @workgroup_size(32, 4, 1). Storage: 4.
 */
export function specQ8GemmWGSL(K: number): string {
	const ks = Array.from({ length: K }, (_, i) => i);
	const decls = ks.map((k) => `\tvar a0_${k} = 0.0; var a1_${k} = 0.0;`).join("\n");
	const dotsA = ks
		.map((k) => `\t\t\t{ let xv = X[${k}u * cols4 + c4]; a0_${k} += dot(w0, xv); a1_${k} += dot(w1, xv); }`)
		.join("\n");
	const dotsB = ks
		.map((k) => `\t\t\t{ let xv = X[${k}u * cols4 + c4 + 1u]; a0_${k} += dot(w0, xv); a1_${k} += dot(w1, xv); }`)
		.join("\n");
	const stores = ks
		.map(
			(k) => `\t{
		var s0 = subgroupAdd(a0_${k});
		var s1 = subgroupAdd(a1_${k});
		if (hasCap) {
			s0 = p.softcap * tanh(clamp(s0 / p.softcap, -20.0, 20.0));
			s1 = p.softcap * tanh(clamp(s1 / p.softcap, -20.0, 20.0));
		}
		if (lane == 0u) {
			if (v0) { Y[${k}u * p.rows + r0] = s0; }
			if (v1) { Y[${k}u * p.rows + r1] = s1; }
		}
	}`,
		)
		.join("\n");

	return /* wgsl */ `enable subgroups;
struct GemmParams { rows: u32, cols: u32, numTokens: u32, softcap: f32 }
@group(0) @binding(0) var<uniform> p: GemmParams;
@group(0) @binding(1) var<storage, read> Q8Data: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> Q8Meta: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;

@compute @workgroup_size(32, 4, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lane = lid.x;
	let sg = lid.y;
	let r0 = wg.x * 8u + sg * 2u;
	let r1 = r0 + 1u;
	let v0 = r0 < p.rows;
	let v1 = r1 < p.rows;
	let rc0 = min(r0, p.rows - 1u);
	let rc1 = min(r1, p.rows - 1u);
	let groupsPerRow = p.cols >> 6u; // cols / 64
	let cols4 = p.cols >> 2u;
	let mBase0 = rc0 * groupsPerRow;
	let mBase1 = rc1 * groupsPerRow;
	let grpInTile = lane >> 3u; // 0..3 (4 groups = 256 cols per iter)
	let posInGrp = lane & 7u;   // 0..7 (8 elements = 2 vec4 per lane)
	let hasCap = p.softcap > 0.0;
${decls}
	for (var g = grpInTile; g < groupsPerRow; g += 4u) {
		let c4 = g * 16u + posInGrp * 2u;
		let sb0 = unpack2x16float(Q8Meta[mBase0 + g]);
		let sb1 = unpack2x16float(Q8Meta[mBase1 + g]);
		let pk0 = Q8Data[(mBase0 + g) * 8u + posInGrp];
		let pk1 = Q8Data[(mBase1 + g) * 8u + posInGrp];
		{
			let w0 = unpack4x8unorm(pk0.x) * sb0.x + vec4<f32>(sb0.y);
			let w1 = unpack4x8unorm(pk1.x) * sb1.x + vec4<f32>(sb1.y);
${dotsA}
		}
		{
			let w0 = unpack4x8unorm(pk0.y) * sb0.x + vec4<f32>(sb0.y);
			let w1 = unpack4x8unorm(pk1.y) * sb1.x + vec4<f32>(sb1.y);
${dotsB}
		}
	}
${stores}
}`;
}

/**
 * 6c. Batched K=1..8 Single-Read R=2 Q6_G64 Dense & LM-Head GEMM (0 barriers, 0 B shared mem).
 *     Consumes `inkling-dense-quant.ts` (`QUANTIZE_BF16_TO_Q6_G64_WGSL`) buffers directly.
 *     Dispatched (ceil(rows / 8), 1, 1), @workgroup_size(32, 4, 1). Storage: 5.
 */
export function specQ6GemmWGSL(K: number): string {
	const ks = Array.from({ length: K }, (_, i) => i);
	const decls = ks.map((k) => `\tvar a0_${k} = 0.0; var a1_${k} = 0.0;`).join("\n");
	const dotsA = ks
		.map((k) => `\t\t\t{ let xv = X[${k}u * cols4 + c4]; a0_${k} += dot(w0, xv); a1_${k} += dot(w1, xv); }`)
		.join("\n");
	const dotsB = ks
		.map((k) => `\t\t\t{ let xv = X[${k}u * cols4 + c4 + 1u]; a0_${k} += dot(w0, xv); a1_${k} += dot(w1, xv); }`)
		.join("\n");
	const stores = ks
		.map(
			(k) => `\t{
		var s0 = subgroupAdd(a0_${k});
		var s1 = subgroupAdd(a1_${k});
		if (hasCap) {
			s0 = p.softcap * tanh(clamp(s0 / p.softcap, -20.0, 20.0));
			s1 = p.softcap * tanh(clamp(s1 / p.softcap, -20.0, 20.0));
		}
		if (lane == 0u) {
			if (v0) { Y[${k}u * p.rows + r0] = s0; }
			if (v1) { Y[${k}u * p.rows + r1] = s1; }
		}
	}`,
		)
		.join("\n");

	return /* wgsl */ `enable subgroups;
const SCALE63: f32 = 4.0476190476190474; // 255.0 / 63.0
struct GemmParams { rows: u32, cols: u32, numTokens: u32, softcap: f32 }
@group(0) @binding(0) var<uniform> p: GemmParams;
@group(0) @binding(1) var<storage, read> Q6Lo4: array<u32>;
@group(0) @binding(2) var<storage, read> Q6Hi2: array<u32>;
@group(0) @binding(3) var<storage, read> Q6Meta: array<u32>;
@group(0) @binding(4) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> Y: array<f32>;

@compute @workgroup_size(32, 4, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lane = lid.x;
	let sg = lid.y;
	let r0 = wg.x * 8u + sg * 2u;
	let r1 = r0 + 1u;
	let v0 = r0 < p.rows;
	let v1 = r1 < p.rows;
	let rc0 = min(r0, p.rows - 1u);
	let rc1 = min(r1, p.rows - 1u);
	let groupsPerRow = p.cols >> 6u;
	let cols4 = p.cols >> 2u;
	let mBase0 = rc0 * groupsPerRow;
	let mBase1 = rc1 * groupsPerRow;
	let grpInTile = lane >> 3u;
	let posInGrp = lane & 7u;
	let hiSub = posInGrp >> 1u;
	let isOdd = (posInGrp & 1u) != 0u;
	let hasCap = p.softcap > 0.0;
${decls}
	for (var g = grpInTile; g < groupsPerRow; g += 4u) {
		let c4 = g * 16u + posInGrp * 2u;
		let g0 = mBase0 + g;
		let g1 = mBase1 + g;
		let sb0 = unpack2x16float(Q6Meta[g0]);
		let sb1 = unpack2x16float(Q6Meta[g1]);
		let sc0 = sb0.x * SCALE63;
		let sc1 = sb1.x * SCALE63;
		let lo0 = Q6Lo4[g0 * 8u + posInGrp];
		let lo1 = Q6Lo4[g1 * 8u + posInGrp];
		let hi0 = Q6Hi2[g0 * 4u + hiSub];
		let hi1 = Q6Hi2[g1 * 4u + hiSub];
		{
			let q0 = (lo0 & 0x0f0f0f0fu) | (select(hi0, hi0 << 4u, isOdd) & 0x30303030u);
			let q1 = (lo1 & 0x0f0f0f0fu) | (select(hi1, hi1 << 4u, isOdd) & 0x30303030u);
			let w0 = unpack4x8unorm(q0) * sc0 + vec4<f32>(sb0.y);
			let w1 = unpack4x8unorm(q1) * sc1 + vec4<f32>(sb1.y);
${dotsA}
		}
		{
			let q0 = ((lo0 >> 4u) & 0x0f0f0f0fu) | (select(hi0 >> 2u, hi0 << 2u, isOdd) & 0x30303030u);
			let q1 = ((lo1 >> 4u) & 0x0f0f0f0fu) | (select(hi1 >> 2u, hi1 << 2u, isOdd) & 0x30303030u);
			let w0 = unpack4x8unorm(q0) * sc0 + vec4<f32>(sb0.y);
			let w1 = unpack4x8unorm(q1) * sc1 + vec4<f32>(sb1.y);
${dotsB}
		}
	}
${stores}
}`;
}

/**
 * 6d. Batched K=1..8 Single-Read R=2 Q4_G64 Dense & LM-Head GEMM (0 barriers, 0 B shared mem).
 *     Consumes `inkling-dense-quant.ts` (`QUANTIZE_BF16_TO_Q4_G64_WGSL`) buffers directly.
 *     Dispatched (ceil(rows / 8), 1, 1), @workgroup_size(32, 4, 1). Storage: 4.
 */
export function specQ4GemmWGSL(K: number, wgSubgroups: 2 | 4 = 4): string {
	const rowsPerWg = wgSubgroups * 2;
	const ks = Array.from({ length: K }, (_, i) => i);
	const decls = ks.map((k) => `\tvar a0_${k} = 0.0; var a1_${k} = 0.0;`).join("\n");
	const dotsA = ks
		.map((k) => `\t\t\t{ let xv = X[${k}u * cols4 + c4]; a0_${k} += dot(w0, xv); a1_${k} += dot(w1, xv); }`)
		.join("\n");
	const dotsB = ks
		.map((k) => `\t\t\t{ let xv = X[${k}u * cols4 + c4 + 1u]; a0_${k} += dot(w0, xv); a1_${k} += dot(w1, xv); }`)
		.join("\n");
	const stores = ks
		.map(
			(k) => `\t{
		var s0 = subgroupAdd(a0_${k});
		var s1 = subgroupAdd(a1_${k});
		if (hasCap) {
			s0 = p.softcap * tanh(clamp(s0 / p.softcap, -20.0, 20.0));
			s1 = p.softcap * tanh(clamp(s1 / p.softcap, -20.0, 20.0));
		}
		if (lane == 0u) {
			if (v0) { Y[${k}u * p.rows + r0] = s0; }
			if (v1) { Y[${k}u * p.rows + r1] = s1; }
		}
	}`,
		)
		.join("\n");

	return /* wgsl */ `enable subgroups;
const SCALE15: f32 = 17.0; // 255.0 / 15.0
struct GemmParams { rows: u32, cols: u32, numTokens: u32, softcap: f32 }
@group(0) @binding(0) var<uniform> p: GemmParams;
@group(0) @binding(1) var<storage, read> Q4Lo4: array<u32>;
@group(0) @binding(2) var<storage, read> Q4Meta: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;

@compute @workgroup_size(32, ${wgSubgroups}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lane = lid.x;
	let sg = lid.y;
	let r0 = wg.x * ${rowsPerWg}u + sg * 2u;
	let r1 = r0 + 1u;
	let v0 = r0 < p.rows;
	let v1 = r1 < p.rows;
	let rc0 = min(r0, p.rows - 1u);
	let rc1 = min(r1, p.rows - 1u);
	let groupsPerRow = p.cols >> 6u;
	let cols4 = p.cols >> 2u;
	let mBase0 = rc0 * groupsPerRow;
	let mBase1 = rc1 * groupsPerRow;
	let grpInTile = lane >> 3u;
	let posInGrp = lane & 7u;
	let hasCap = p.softcap > 0.0;
${decls}
	for (var g = grpInTile; g < groupsPerRow; g += 4u) {
		let c4 = g * 16u + posInGrp * 2u;
		let g0 = mBase0 + g;
		let g1 = mBase1 + g;
		let sb0 = unpack2x16float(Q4Meta[g0]);
		let sb1 = unpack2x16float(Q4Meta[g1]);
		let sc0 = sb0.x * SCALE15;
		let sc1 = sb1.x * SCALE15;
		let lo0 = Q4Lo4[g0 * 8u + posInGrp];
		let lo1 = Q4Lo4[g1 * 8u + posInGrp];
		{
			let w0 = unpack4x8unorm(lo0 & 0x0f0f0f0fu) * sc0 + vec4<f32>(sb0.y);
			let w1 = unpack4x8unorm(lo1 & 0x0f0f0f0fu) * sc1 + vec4<f32>(sb1.y);
${dotsA}
		}
		{
			let w0 = unpack4x8unorm((lo0 >> 4u) & 0x0f0f0f0fu) * sc0 + vec4<f32>(sb0.y);
			let w1 = unpack4x8unorm((lo1 >> 4u) & 0x0f0f0f0fu) * sc1 + vec4<f32>(sb1.y);
${dotsB}
		}
	}
${stores}
}`;
}

/** Packed 6-way (sliding) or 8-way (global) row layout for zero-copy fused attention projections. */
export interface FusedSpecAttnLayout {
	isSliding: boolean;
	/** 8-row-aligned starting row per block: [k, v, q, gate, r, sink, kDyn, vDyn]. */
	starts: readonly [number, number, number, number, number, number, number, number];
	/** Unpadded logical row count per block (`kDyn = vDyn = 0` on sliding layers). */
	rows: readonly [number, number, number, number, number, number, number, number];
	totalRows: number;
	paddingRows: number;
	activeBlocks: 6 | 8;
}

/**
 * Compute the 8-row-aligned packed weight layout for fused attention projections (`[k|v|q|gate|r|sink(|kDyn|vDyn)]`).
 * On published Inkling 2 Mini (`1024, 1024, 3072, 3072, 384, 24, 32, 32`), every block is a multiple of 8 rows
 * so `paddingRows === 0` (`totalRows = 8600` sliding, `8664` global).
 */
export function computeFusedSpecAttnLayout(cfg: InklingRealConfig, isSliding: boolean): FusedSpecAttnLayout {
	const alignUp8 = (r: number) => (r + 7) & ~7;
	const nKV = cfg.numKeyValueHeads * cfg.headDim;
	const nQ = cfg.numAttentionHeads * cfg.headDim;
	const nR = cfg.numAttentionHeads * cfg.dRel;
	const nSink = cfg.numAttentionHeads;
	const nDyn = isSliding ? 0 : cfg.numKeyValueHeads * cfg.sconvKernelSize;
	const rows: [number, number, number, number, number, number, number, number] = [
		nKV,
		nKV,
		nQ,
		nQ,
		nR,
		nSink,
		nDyn,
		nDyn,
	];
	const starts: [number, number, number, number, number, number, number, number] = [0, 0, 0, 0, 0, 0, 0, 0];
	let cursor = 0;
	let logicalRows = 0;
	for (let b = 0; b < 8; b++) {
		starts[b] = cursor;
		const r = rows[b]!;
		if (r > 0) {
			logicalRows += r;
			cursor += alignUp8(r);
		}
	}
	return {
		isSliding,
		starts,
		rows,
		totalRows: cursor,
		paddingRows: cursor - logicalRows,
		activeBlocks: isSliding ? 6 : 8,
	};
}

/**
 * 6e. Zero-Copy 6/8-Way Fused Quantized Attention Projection GEMM (K=1..8, Q4/Q6/Q8, 0 barriers, 0 B shared mem).
 *     Fuses `[k, v, q, gate, r, sink (, kDyn, vDyn)]` into ONE dispatch per visit (`304 -> 48` dispatches/step):
 *     - Reads `qIn/kIn/vIn` directly from `qkvNormedBuf` (slot offsets `0`, `xSlot1Off`, `xSlot2Off`).
 *     - Writes `k, v` directly into `kvConvStageBuf` and `q, gate, r, sink, kDyn, vDyn` directly into `fusedQgrsOutBuf`.
 *     - Every block starts on a multiple of 8 rows (`rowsPerWg = 8`), so block lookup is uniform per workgroup and
 *       the inner dot loop is bit-for-bit identical to `specQ{4,6,8}GemmWGSL`.
 *     Dispatched (totalRows / 8, 1, 1), @workgroup_size(32, 4, 1). Storage: 5 (Q4/Q8) or 6 (Q6).
 */
export function specFusedAttnGemmWGSL(format: "q4" | "q6" | "q8", K: number, wgSubgroups: 2 | 4 = 4): string {
	const rowsPerWg = wgSubgroups * 2;
	const ks = Array.from({ length: K }, (_, i) => i);
	const decls = ks.map((k) => `\tvar a0_${k} = 0.0; var a1_${k} = 0.0;`).join("\n");
	const dotsA = ks
		.map((k) => `\t\t\t{ let xv = X[xBase + ${k}u * cols4 + c4]; a0_${k} += dot(w0, xv); a1_${k} += dot(w1, xv); }`)
		.join("\n");
	const dotsB = ks
		.map((k) => `\t\t\t{ let xv = X[xBase + ${k}u * cols4 + c4 + 1u]; a0_${k} += dot(w0, xv); a1_${k} += dot(w1, xv); }`)
		.join("\n");
	const stores = ks
		.map(
			(k) => `\t{
		let s0 = subgroupAdd(a0_${k});
		let s1 = subgroupAdd(a1_${k});
		if (lane == 0u) {
			let yBase = outOff + ${k}u * bRows;
			if (isKv) {
				if (v0) { KvStageOut[yBase + rLocal0] = s0; }
				if (v1) { KvStageOut[yBase + rLocal1] = s1; }
			} else {
				if (v0) { QgrsOut[yBase + rLocal0] = s0; }
				if (v1) { QgrsOut[yBase + rLocal1] = s1; }
			}
		}
	}`,
		)
		.join("\n");

	const headerCommon = `struct FusedAttnGemmParams {
	dims: vec4<u32>, // (totalRows, cols, xSlot1Off, xSlot2Off)
	s03: vec4<u32>,  // starts [k, v, q, gate]
	s47: vec4<u32>,  // starts [r, sink, kDyn, vDyn]
	n03: vec4<u32>,  // rows   [k, v, q, gate]
	n47: vec4<u32>,  // rows   [r, sink, kDyn, vDyn]
	o03: vec4<u32>,  // outOff [k, v, q, gate]
	o47: vec4<u32>,  // outOff [r, sink, kDyn, vDyn]
}
@group(0) @binding(0) var<uniform> p: FusedAttnGemmParams;`;

	const bindings =
		format === "q6"
			? `@group(0) @binding(1) var<storage, read> Q6Lo4: array<u32>;
@group(0) @binding(2) var<storage, read> Q6Hi2: array<u32>;
@group(0) @binding(3) var<storage, read> Q6Meta: array<u32>;
@group(0) @binding(4) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> KvStageOut: array<f32>;
@group(0) @binding(6) var<storage, read_write> QgrsOut: array<f32>;`
			: format === "q8"
				? `@group(0) @binding(1) var<storage, read> Q8Data: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> Q8Meta: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> KvStageOut: array<f32>;
@group(0) @binding(5) var<storage, read_write> QgrsOut: array<f32>;`
				: `@group(0) @binding(1) var<storage, read> Q4Lo4: array<u32>;
@group(0) @binding(2) var<storage, read> Q4Meta: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> KvStageOut: array<f32>;
@group(0) @binding(5) var<storage, read_write> QgrsOut: array<f32>;`;

	const scaleConst =
		format === "q6"
			? "const SCALE63: f32 = 4.0476190476190474; // 255.0 / 63.0\n"
			: format === "q4"
				? "const SCALE15: f32 = 17.0; // 255.0 / 15.0\n"
				: "";

	const extraVars =
		format === "q6"
			? "\tlet hiSub = posInGrp >> 1u;\n\tlet isOdd = (posInGrp & 1u) != 0u;\n"
			: "";

	const loopBody =
		format === "q8"
			? `\tfor (var g = grpInTile; g < groupsPerRow; g += 4u) {
		let c4 = g * 16u + posInGrp * 2u;
		let sb0 = unpack2x16float(Q8Meta[mBase0 + g]);
		let sb1 = unpack2x16float(Q8Meta[mBase1 + g]);
		let pk0 = Q8Data[(mBase0 + g) * 8u + posInGrp];
		let pk1 = Q8Data[(mBase1 + g) * 8u + posInGrp];
		{
			let w0 = unpack4x8unorm(pk0.x) * sb0.x + vec4<f32>(sb0.y);
			let w1 = unpack4x8unorm(pk1.x) * sb1.x + vec4<f32>(sb1.y);
${dotsA}
		}
		{
			let w0 = unpack4x8unorm(pk0.y) * sb0.x + vec4<f32>(sb0.y);
			let w1 = unpack4x8unorm(pk1.y) * sb1.x + vec4<f32>(sb1.y);
${dotsB}
		}
	}`
			: format === "q6"
				? `\tfor (var g = grpInTile; g < groupsPerRow; g += 4u) {
		let c4 = g * 16u + posInGrp * 2u;
		let g0 = mBase0 + g;
		let g1 = mBase1 + g;
		let sb0 = unpack2x16float(Q6Meta[g0]);
		let sb1 = unpack2x16float(Q6Meta[g1]);
		let sc0 = sb0.x * SCALE63;
		let sc1 = sb1.x * SCALE63;
		let lo0 = Q6Lo4[g0 * 8u + posInGrp];
		let lo1 = Q6Lo4[g1 * 8u + posInGrp];
		let hi0 = Q6Hi2[g0 * 4u + hiSub];
		let hi1 = Q6Hi2[g1 * 4u + hiSub];
		{
			let q0 = (lo0 & 0x0f0f0f0fu) | (select(hi0, hi0 << 4u, isOdd) & 0x30303030u);
			let q1 = (lo1 & 0x0f0f0f0fu) | (select(hi1, hi1 << 4u, isOdd) & 0x30303030u);
			let w0 = unpack4x8unorm(q0) * sc0 + vec4<f32>(sb0.y);
			let w1 = unpack4x8unorm(q1) * sc1 + vec4<f32>(sb1.y);
${dotsA}
		}
		{
			let q0 = ((lo0 >> 4u) & 0x0f0f0f0fu) | (select(hi0 >> 2u, hi0 << 2u, isOdd) & 0x30303030u);
			let q1 = ((lo1 >> 4u) & 0x0f0f0f0fu) | (select(hi1 >> 2u, hi1 << 2u, isOdd) & 0x30303030u);
			let w0 = unpack4x8unorm(q0) * sc0 + vec4<f32>(sb0.y);
			let w1 = unpack4x8unorm(q1) * sc1 + vec4<f32>(sb1.y);
${dotsB}
		}
	}`
				: `\tfor (var g = grpInTile; g < groupsPerRow; g += 4u) {
		let c4 = g * 16u + posInGrp * 2u;
		let g0 = mBase0 + g;
		let g1 = mBase1 + g;
		let sb0 = unpack2x16float(Q4Meta[g0]);
		let sb1 = unpack2x16float(Q4Meta[g1]);
		let sc0 = sb0.x * SCALE15;
		let sc1 = sb1.x * SCALE15;
		let lo0 = Q4Lo4[g0 * 8u + posInGrp];
		let lo1 = Q4Lo4[g1 * 8u + posInGrp];
		{
			let w0 = unpack4x8unorm(lo0 & 0x0f0f0f0fu) * sc0 + vec4<f32>(sb0.y);
			let w1 = unpack4x8unorm(lo1 & 0x0f0f0f0fu) * sc1 + vec4<f32>(sb1.y);
${dotsA}
		}
		{
			let w0 = unpack4x8unorm((lo0 >> 4u) & 0x0f0f0f0fu) * sc0 + vec4<f32>(sb0.y);
			let w1 = unpack4x8unorm((lo1 >> 4u) & 0x0f0f0f0fu) * sc1 + vec4<f32>(sb1.y);
${dotsB}
		}
	}`;

	return /* wgsl */ `enable subgroups;
${scaleConst}${headerCommon}
${bindings}

@compute @workgroup_size(32, ${wgSubgroups}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lane = lid.x;
	let sg = lid.y;
	let wgRow = wg.x * ${rowsPerWg}u;
	if (wgRow >= p.dims.x) { return; }

	var blk = 0u;
	var bStart = p.s03.x;
	var bRows = p.n03.x;
	var outOff = p.o03.x;
	var xBase = p.dims.z;
	if (wgRow >= p.s03.y) { blk = 1u; bStart = p.s03.y; bRows = p.n03.y; outOff = p.o03.y; xBase = p.dims.w; }
	if (wgRow >= p.s03.z) { blk = 2u; bStart = p.s03.z; bRows = p.n03.z; outOff = p.o03.z; xBase = 0u; }
	if (wgRow >= p.s03.w) { blk = 3u; bStart = p.s03.w; bRows = p.n03.w; outOff = p.o03.w; xBase = 0u; }
	if (wgRow >= p.s47.x) { blk = 4u; bStart = p.s47.x; bRows = p.n47.x; outOff = p.o47.x; xBase = 0u; }
	if (wgRow >= p.s47.y) { blk = 5u; bStart = p.s47.y; bRows = p.n47.y; outOff = p.o47.y; xBase = 0u; }
	if (p.n47.z > 0u && wgRow >= p.s47.z) { blk = 6u; bStart = p.s47.z; bRows = p.n47.z; outOff = p.o47.z; xBase = p.dims.z; }
	if (p.n47.w > 0u && wgRow >= p.s47.w) { blk = 7u; bStart = p.s47.w; bRows = p.n47.w; outOff = p.o47.w; xBase = p.dims.w; }

	let isKv = blk < 2u;
	let rLocal0 = (wgRow - bStart) + sg * 2u;
	let rLocal1 = rLocal0 + 1u;
	let v0 = rLocal0 < bRows;
	let v1 = rLocal1 < bRows;
	let maxLocal = select(0u, bRows - 1u, bRows > 0u);
	let rc0 = bStart + min(rLocal0, maxLocal);
	let rc1 = bStart + min(rLocal1, maxLocal);
	let groupsPerRow = p.dims.y >> 6u;
	let cols4 = p.dims.y >> 2u;
	let mBase0 = rc0 * groupsPerRow;
	let mBase1 = rc1 * groupsPerRow;
	let grpInTile = lane >> 3u;
	let posInGrp = lane & 7u;
${extraVars}${decls}
${loopBody}
${stores}
}`;
}

/** 7a. Batched K=1..8 Q & R L2-clip + scale + per-token global log scaling. Dispatched (numHeads, K, 1). Storage: 6. */
const SPEC_PREP_QR_WGSL = /* wgsl */ `enable subgroups;
struct PrepQrParams {
	numTokens: u32,
	numHeads: u32,
	basePos: u32,
	logScaling: u32,
	qkClip: f32,
	relClip: f32,
	logAlpha: f32,
	logNFloor: f32,
}
@group(0) @binding(0) var<uniform> p: PrepQrParams;
@group(0) @binding(1) var<storage, read> QIn: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> RIn: array<f32>;
@group(0) @binding(3) var<storage, read> QScale: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> RelScale: array<f32>;
@group(0) @binding(5) var<storage, read_write> QOut: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> ROut: array<f32>;

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let h = wg.x;
	let k = wg.y;
	if (h >= p.numHeads || k >= p.numTokens) { return; }
	let lane = lid.x;
	let pos = p.basePos + k;
	var tau = 1.0;
	if (p.logScaling != 0u) {
		let ratio = max(f32(pos + 1u) / p.logNFloor, 1.0);
		tau = 1.0 + p.logAlpha * log(ratio);
	}

	let qRow = k * p.numHeads + h;
	let qv = QIn[qRow * 32u + lane] * QScale[h * 32u + lane];
	let qSs = subgroupAdd(dot(qv, qv));
	let qF = min(p.qkClip / (sqrt(qSs) + 1e-6), 1.0);
	QOut[qRow * 32u + lane] = qv * (qF * tau);

	let rVal = select(0.0, RIn[qRow * 16u + lane] * RelScale[h * 16u + lane], lane < 16u);
	let rSs = subgroupAdd(rVal * rVal);
	let rF = min(p.relClip / (sqrt(rSs) + 1e-6), 1.0);
	if (lane < 16u) {
		ROut[qRow * 16u + lane] = rVal * (rF * tau);
	}
}`;

/** 7b. Batched K=1..8 K clip + V RMSNorm + zero-copy ring-safe KV write (f16 or Q8). Storage: 4. */
function specPrepKvWGSL(kvFormat: KvFormat): string {
	if (kvFormat === "f16") {
		return /* wgsl */ `enable subgroups;
struct PrepKvParams { numTokens: u32, kvHeads: u32, basePos: u32, ring: u32, qkClip: f32, rmsEps: f32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<uniform> p: PrepKvParams;
@group(0) @binding(1) var<storage, read> KIn: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> VIn: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> KCache: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> VCache: array<vec2<u32>>;

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let h = wg.x;
	let k = wg.y;
	if (h >= p.kvHeads || k >= p.numTokens) { return; }
	let lane = lid.x;
	let row = k * p.kvHeads + h;
	let kv = KIn[row * 32u + lane];
	let vv = VIn[row * 32u + lane];
	let kSs = subgroupAdd(dot(kv, kv));
	let vSs = subgroupAdd(dot(vv, vv));
	let kF = min(p.qkClip / (sqrt(kSs) + 1e-6), 1.0);
	let vInv = inverseSqrt(vSs / 128.0 + p.rmsEps);
	let ko = kv * kF;
	let vo = vv * vInv;
	let pos = p.basePos + k;
	let slotPos = select(pos, pos % p.ring, p.ring > 0u);
	let at = (slotPos * p.kvHeads + h) * 32u + lane;
	KCache[at] = vec2<u32>(pack2x16float(ko.xy), pack2x16float(ko.zw));
	VCache[at] = vec2<u32>(pack2x16float(vo.xy), pack2x16float(vo.zw));
}`;
	}
	return /* wgsl */ `enable subgroups;
struct PrepKvParams { numTokens: u32, kvHeads: u32, basePos: u32, ring: u32, qkClip: f32, rmsEps: f32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<uniform> p: PrepKvParams;
@group(0) @binding(1) var<storage, read> KIn: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> VIn: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> KVData: array<u32>;
@group(0) @binding(4) var<storage, read_write> KVMeta: array<vec4<u32>>;

var<workgroup> shKMin: array<f32, 32>;
var<workgroup> shKMax: array<f32, 32>;
var<workgroup> shVMin: array<f32, 32>;
var<workgroup> shVMax: array<f32, 32>;
var<workgroup> shMeta: array<u32, 4>;

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let h = wg.x;
	let k = wg.y;
	if (h >= p.kvHeads || k >= p.numTokens) { return; }
	let lane = lid.x;
	let row = k * p.kvHeads + h;
	let kv = KIn[row * 32u + lane];
	let vv = VIn[row * 32u + lane];
	let kSs = subgroupAdd(dot(kv, kv));
	let vSs = subgroupAdd(dot(vv, vv));
	let ko = kv * min(p.qkClip / (sqrt(kSs) + 1e-6), 1.0);
	let vo = vv * inverseSqrt(vSs / 128.0 + p.rmsEps);

	shKMin[lane] = min(min(ko.x, ko.y), min(ko.z, ko.w));
	shKMax[lane] = max(max(ko.x, ko.y), max(ko.z, ko.w));
	shVMin[lane] = min(min(vo.x, vo.y), min(vo.z, vo.w));
	shVMax[lane] = max(max(vo.x, vo.y), max(vo.z, vo.w));
	workgroupBarrier();

	if (lane < 4u) {
		let isV = lane >= 2u;
		let grp = lane & 1u;
		let lo0 = grp * 16u;
		var lo = 3.4028234e38;
		var hi = -3.4028234e38;
		for (var i = 0u; i < 16u; i++) {
			if (isV) {
				lo = min(lo, shVMin[lo0 + i]);
				hi = max(hi, shVMax[lo0 + i]);
			} else {
				lo = min(lo, shKMin[lo0 + i]);
				hi = max(hi, shKMax[lo0 + i]);
			}
		}
		shMeta[lane] = pack2x16float(vec2<f32>(hi - lo, lo));
	}
	workgroupBarrier();

	let grp = lane >> 4u;
	let kMeta = unpack2x16float(shMeta[grp]);
	let vMeta = unpack2x16float(shMeta[2u + grp]);
	let kInv = select(0.0, 1.0 / kMeta.x, kMeta.x > 0.0);
	let vInv = select(0.0, 1.0 / vMeta.x, vMeta.x > 0.0);
	let kPack = pack4x8unorm(clamp((ko - vec4<f32>(kMeta.y)) * kInv, vec4<f32>(0.0), vec4<f32>(1.0)));
	let vPack = pack4x8unorm(clamp((vo - vec4<f32>(vMeta.y)) * vInv, vec4<f32>(0.0), vec4<f32>(1.0)));

	let pos = p.basePos + k;
	let slotPos = select(pos, pos % p.ring, p.ring > 0u);
	let headSlot = slotPos * p.kvHeads + h;
	KVData[headSlot * 64u + lane] = kPack;
	KVData[headSlot * 64u + 32u + lane] = vPack;
	if (lane == 0u) {
		KVMeta[headSlot] = vec4<u32>(shMeta[0], shMeta[1], shMeta[2], shMeta[3]);
	}
}`;
}

/** 8. Parameterized group-aware Verify Attention Combine (matches dspark-verify.ts for ANY group=2,3,...). Storage: 6. */
function specVerifyCombineWGSL(group: number): string {
	return /* wgsl */ `
const LOG2E: f32 = 1.4426950408889634;
struct VerifyParams {
	seqLen: u32, basePos: u32, numQueries: u32, start: u32,
	window: u32, ring: u32, chunks: u32, kvHeads: u32,
	chunkSize: u32, relExtent: u32, flags: u32, scale: f32,
}
@group(0) @binding(0) var<uniform> p: VerifyParams;
@group(0) @binding(1) var<storage, read> Pm: array<f32>;
@group(0) @binding(2) var<storage, read> Pl: array<f32>;
@group(0) @binding(3) var<storage, read> Po: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Out: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> Sinks: array<f32>;
@group(0) @binding(6) var<storage, read> Gate: array<vec4<f32>>;

fn sigmoid4(x: vec4<f32>) -> vec4<f32> {
	let c = clamp(x, vec4<f32>(-40.0), vec4<f32>(40.0));
	return vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-c));
}

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lane = lid.x;
	let head = wg.x;
	let qi = wg.y;
	let numH = p.kvHeads * ${group}u;
	if (head >= numH || qi >= p.numQueries) { return; }
	let qRow = qi * numH + head;
	let base = qRow * p.chunks;
	let useSink = (p.flags & 1u) != 0u;
	let useGate = (p.flags & 2u) != 0u;
	let sink2 = Sinks[qRow] * LOG2E;

	var M = select(-1e30, sink2, useSink);
	for (var c = 0u; c < p.chunks; c++) { M = max(M, Pm[base + c]); }
	var L = select(0.0, exp2(sink2 - M), useSink);
	var O = vec4<f32>(0.0);
	for (var c = 0u; c < p.chunks; c++) {
		let w = exp2(Pm[base + c] - M);
		L += w * Pl[base + c];
		O += w * Po[(base + c) * 32u + lane];
	}
	var res = O / L;
	if (useGate) { res = res * sigmoid4(Gate[qRow * 32u + lane]); }
	Out[qRow * 32u + lane] = res;
}`;
}

/** 9. Batched K=1..8 Exact Inkling Sigmoid + e_score_correction_bias Router Top-K (<= 128 experts). Storage: 4. */
const SPEC_ROUTER_TOPK_WGSL = /* wgsl */ `
struct RouterParams { numTokens: u32, numExperts: u32, topK: u32, routeScale: f32 }
@group(0) @binding(0) var<uniform> p: RouterParams;
@group(0) @binding(1) var<storage, read> Logits: array<f32>;
@group(0) @binding(2) var<storage, read> Bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> RouteIds: array<u32>;
@group(0) @binding(4) var<storage, read_write> RouteWeights: array<f32>;

var<workgroup> shSig: array<f32, 128>;
var<workgroup> shScore: array<f32, 128>;

fn sigmoid_safe(x: f32) -> f32 {
	let s = 1.0 / (1.0 + exp(-abs(x)));
	return select(1.0 - s, s, x >= 0.0);
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let k = wg.x;
	if (k >= p.numTokens) { return; }
	let e = lid.x;
	if (e < p.numExperts) {
		let sig = sigmoid_safe(Logits[k * p.numExperts + e]);
		shSig[e] = sig;
		shScore[e] = sig + Bias[e];
	}
	workgroupBarrier();

	if (e == 0u) {
		let base = k * p.topK;
		var wSum = 0.0;
		for (var j = 0u; j < p.topK; j++) {
			var bestVal = -3.4028234e38;
			var bestIdx = 0u;
			for (var i = 0u; i < p.numExperts; i++) {
				let sc = shScore[i];
				if (sc > bestVal) {
					bestVal = sc;
					bestIdx = i;
				}
			}
			shScore[bestIdx] = -3.4028234e38;
			RouteIds[base + j] = bestIdx;
			let w = shSig[bestIdx];
			RouteWeights[base + j] = w;
			wSum += w;
		}
		let norm = select(0.0, p.routeScale / wSum, wSum > 0.0);
		for (var j = 0u; j < p.topK; j++) {
			RouteWeights[base + j] = RouteWeights[base + j] * norm;
		}
	}
}`;

/**
 * 9b. Fused Parallel Subgroup Router Top-K + K-Step Expert Tile Planner (E <= 128, topK <= 16, K = 1..8).
 *     Replaces both `SPEC_ROUTER_TOPK_WGSL` (serial thread-0 `topK * E` loop) and `BUILD_KSTEP_TILES_WGSL`
 *     (14-barrier Hillis-Steele scan + dual `totalPairs` scans) with one 128-thread workgroup per visit.
 *     Produces bit-identical `RouteWeights`, `Tiles`, `IndirectGateUp`, and `IndirectDown` across subgroup
 *     widths 8..64. Storage: 6.
 */
function specRouterTopKAndBuildTilesWGSL(K: number, maxTilePairs: 2 | 8 = 8): string {
	const ks = Array.from({ length: K }, (_, i) => i);
	const stride = K * 16;
	const initDecls = ks
		.map(
			(k) => `\tvar sig_${k} = 0.0;
\tvar sc_${k} = -3.4028234e38;
\tvar alive_${k} = inRange;
\tvar slot_${k} = 0xffffffffu;
\tif (inRange) {
\t\tsig_${k} = sigmoid_safe(Logits[${k}u * p.numExperts + e]);
\t\tsc_${k} = sig_${k} + bias;
\t}`,
		)
		.join("\n");

	const sgReduce = ks
		.map(
			(k) => `\t\t{
\t\t\tlet cand = select(-3.4028234e38, sc_${k}, alive_${k});
\t\t\tlet sgMax = subgroupMax(cand);
\t\t\tlet matchLane = alive_${k} && (cand == sgMax);
\t\t\tlet sgWin = subgroupMin(select(0xffffffffu, e, matchLane));
\t\t\tlet shPos = bufOff + ${k * 16}u + sgIdx;
\t\t\tif (e == sgWin) {
\t\t\t\tshMax[shPos] = sgMax;
\t\t\t\tshWin[shPos] = e;
\t\t\t\tshSig[shPos] = sig_${k};
\t\t\t} else if (sgWin == 0xffffffffu && sgLane == 0u) {
\t\t\t\tshMax[shPos] = -3.4028234e38;
\t\t\t\tshWin[shPos] = 0xffffffffu;
\t\t\t\tshSig[shPos] = 0.0;
\t\t\t}
\t\t}`,
		)
		.join("\n");

	const wgPick = ks
		.map(
			(k) => `\t\t{
\t\t\tvar bestVal = -3.4028234e38;
\t\t\tvar bestIdx = 0xffffffffu;
\t\t\tvar bestSig = 0.0;
\t\t\tlet baseS = bufOff + ${k * 16}u;
\t\t\tfor (var s = 0u; s < numSg; s++) {
\t\t\t\tlet mv = shMax[baseS + s];
\t\t\t\tlet mi = shWin[baseS + s];
\t\t\t\tif (mi != 0xffffffffu && (bestIdx == 0xffffffffu || mv > bestVal || (mv == bestVal && mi < bestIdx))) {
\t\t\t\t\tbestVal = mv;
\t\t\t\t\tbestIdx = mi;
\t\t\t\t\tbestSig = shSig[baseS + s];
\t\t\t\t}
\t\t\t}
\t\t\tif (e == bestIdx) {
\t\t\t\talive_${k} = false;
\t\t\t\tslot_${k} = j;
\t\t\t}
\t\t\tif (e == ${k}u) {
\t\t\t\tshTokW[${k * 16}u + j] = bestSig;
\t\t\t\ttokSum += bestSig;
\t\t\t}
\t\t}`,
		)
		.join("\n");

	const packPairs = ks
		.map(
			(k) => `\tif (slot_${k} != 0xffffffffu) {
\t\tlet pair = (${k}u << 8u) | slot_${k};
\t\tif (myCnt == 0u) { p0.x = pair; }
\t\telse if (myCnt == 1u) { p0.y = pair; }
\t\telse if (myCnt == 2u) { p0.z = pair; }
\t\telse if (myCnt == 3u) { p0.w = pair; }
\t\telse if (myCnt == 4u) { p1.x = pair; }
\t\telse if (myCnt == 5u) { p1.y = pair; }
\t\telse if (myCnt == 6u) { p1.z = pair; }
\t\telse { p1.w = pair; }
\t\tmyCnt += 1u;
\t}`,
		)
		.join("\n");

	return /* wgsl */ `enable subgroups;
struct FusedRouterTileParams {
	numTokens: u32,
	numExperts: u32,
	topK: u32,
	routeScale: f32,
	gateUpWgX: u32,
	downWgX: u32,
	_p0: u32,
	_p1: u32,
}
struct KStepExpertTile {
	expert: u32,
	count: u32,
	_pad0: u32,
	_pad1: u32,
	p0: vec4<u32>,
	p1: vec4<u32>,
}
@group(0) @binding(0) var<uniform> p: FusedRouterTileParams;
@group(0) @binding(1) var<storage, read> Logits: array<f32>;
@group(0) @binding(2) var<storage, read> Bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> RouteWeights: array<f32>;
@group(0) @binding(4) var<storage, read_write> Tiles: array<KStepExpertTile>;
@group(0) @binding(5) var<storage, read_write> IndirectGateUp: array<u32>;
@group(0) @binding(6) var<storage, read_write> IndirectDown: array<u32>;

var<workgroup> shMax: array<f32, ${2 * stride}>;
var<workgroup> shWin: array<u32, ${2 * stride}>;
var<workgroup> shSig: array<f32, ${2 * stride}>;
var<workgroup> shTokW: array<f32, ${stride}>;
var<workgroup> shSgTot: array<u32, 16>;

fn sigmoid_safe(x: f32) -> f32 {
	let s = 1.0 / (1.0 + exp(-abs(x)));
	return select(1.0 - s, s, x >= 0.0);
}

@compute @workgroup_size(128)
fn main(
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_invocation_id) sgLane: u32,
	@builtin(subgroup_size) sgSize: u32,
) {
	let e = lid.x;
	let inRange = e < p.numExperts;
	let sgIdx = e / sgSize;
	let numSg = (128u + sgSize - 1u) / sgSize;
	let bias = select(0.0, Bias[e], inRange);
	var tokSum = 0.0;
${initDecls}

	for (var j = 0u; j < p.topK; j++) {
		let bufOff = (j & 1u) * ${stride}u;
${sgReduce}
		workgroupBarrier();
${wgPick}
	}

	if (e < ${K}u) {
		let norm = select(0.0, p.routeScale / tokSum, tokSum > 0.0);
		let base = e * p.topK;
		let wOff = e * 16u;
		for (var j = 0u; j < p.topK; j++) {
			RouteWeights[base + j] = shTokW[wOff + j] * norm;
		}
	}

	var myCnt = 0u;
	var p0 = vec4<u32>(0u);
	var p1 = vec4<u32>(0u);
${packPairs}

	let hasTile = ${maxTilePairs === 2 ? "select(0u, (myCnt + 1u) >> 1u, myCnt > 0u)" : "select(0u, 1u, myCnt > 0u)"};
	let sgOff = subgroupExclusiveAdd(hasTile);
	let sgTot = subgroupAdd(hasTile);
	if (sgLane == 0u) { shSgTot[sgIdx] = sgTot; }
	workgroupBarrier();

	var tileBase = sgOff;
	for (var s = 0u; s < sgIdx; s++) { tileBase += shSgTot[s]; }
	if (e == 0u) {
		var totalTiles = 0u;
		for (var s = 0u; s < numSg; s++) { totalTiles += shSgTot[s]; }
		IndirectGateUp[0] = p.gateUpWgX;
		IndirectGateUp[1] = totalTiles;
		IndirectGateUp[2] = 1u;
		IndirectDown[0] = p.downWgX;
		IndirectDown[1] = totalTiles;
		IndirectDown[2] = 1u;
	}
${
	maxTilePairs === 2
		? `	if (myCnt > 0u) {
		let c0 = min(myCnt, 2u);
		let b0 = p0.x;
		Tiles[tileBase] = KStepExpertTile(e, c0, 0u, 0u, vec4<u32>(b0, select(b0, p0.y, c0 > 1u), b0, b0), vec4<u32>(b0));
		tileBase += 1u;
	}
	if (myCnt > 2u) {
		let c1 = min(myCnt - 2u, 2u);
		let b1 = p0.z;
		Tiles[tileBase] = KStepExpertTile(e, c1, 0u, 0u, vec4<u32>(b1, select(b1, p0.w, c1 > 1u), b1, b1), vec4<u32>(b1));
		tileBase += 1u;
	}
	if (myCnt > 4u) {
		let c2 = min(myCnt - 4u, 2u);
		let b2 = p1.x;
		Tiles[tileBase] = KStepExpertTile(e, c2, 0u, 0u, vec4<u32>(b2, select(b2, p1.y, c2 > 1u), b2, b2), vec4<u32>(b2));
		tileBase += 1u;
	}
	if (myCnt > 6u) {
		let c3 = min(myCnt - 6u, 2u);
		let b3 = p1.z;
		Tiles[tileBase] = KStepExpertTile(e, c3, 0u, 0u, vec4<u32>(b3, select(b3, p1.w, c3 > 1u), b3, b3), vec4<u32>(b3));
	}`
		: `	if (myCnt > 0u) {
		// Preserve BUILD_KSTEP_TILES_WGSL's padding: unused pairs repeat the first valid pair.
		p0.y = select(p0.x, p0.y, myCnt > 1u);
		p0.z = select(p0.x, p0.z, myCnt > 2u);
		p0.w = select(p0.x, p0.w, myCnt > 3u);
		p1.x = select(p0.x, p1.x, myCnt > 4u);
		p1.y = select(p0.x, p1.y, myCnt > 5u);
		p1.z = select(p0.x, p1.z, myCnt > 6u);
		p1.w = select(p0.x, p1.w, myCnt > 7u);
		Tiles[tileBase] = KStepExpertTile(e, myCnt, 0u, 0u, p0, p1);
	}`
}
}`;
}

/**
 * 9c. K-parallel exact-sg32 Fused Router Top-K + K-Step Tile Planner (@workgroup_size(32 * K)).
 *     Uses explicit `@builtin(subgroup_invocation_id)` & `@builtin(subgroup_id)` (WGSL §15.7.1).
 *     Every token k runs its topK loop on its own 32-lane subgroup simultaneously (ZERO barriers during topK,
 *     1 workgroupBarrier total for K>1 and 0 barriers for K=1). Preserves BUILD_KSTEP_TILES firstPair padding
 *     on all 12 u32 tile words (0.0e+0 bit-exact). Requires sgMin === 32 && sgMax === 32. Storage: 6.
 */
export function specRouterTopKAndBuildTilesParSg32WGSL(K: number, maxTilePairs: 2 | 8 = 8): string {
	if (!Number.isInteger(K) || K < 1 || K > MAX_VERIFY_TOKENS) {
		throw new RangeError(`specRouterTopKAndBuildTilesParSg32WGSL: K (${K}) must be an integer in 1..${MAX_VERIFY_TOKENS}`);
	}
	const ks = Array.from({ length: K }, (_, i) => i);
	const ms = [0, 1, 2, 3];
	const emitPackReads = (eVar: string, cntVar: string, p0Var: string, p1Var: string, indent: string) =>
		K === 1
			? `${indent}if (slot_${eVar.slice(1)} != 0xffffffffu) { let pair = slot_${eVar.slice(1)}; ${p0Var} = vec4<u32>(pair); ${p1Var} = vec4<u32>(pair); ${cntVar} = 1u; }`
			: ks
					.map(
						(k) => `${indent}{
${indent}\tlet sl = shSlot[${eVar} * ${K}u + ${k}u];
${indent}\tif (sl != 0xffffffffu) {
${indent}\t\tlet pair = (${k}u << 8u) | sl;
${indent}\t\tif (${cntVar} == 0u) { ${p0Var} = vec4<u32>(pair); ${p1Var} = vec4<u32>(pair); }
${indent}\t\telse if (${cntVar} == 1u) { ${p0Var}.y = pair; }${
							K > 2
								? `
${indent}\t\telse if (${cntVar} == 2u) { ${p0Var}.z = pair; }`
								: ""
						}${
							K > 3
								? `
${indent}\t\telse if (${cntVar} == 3u) { ${p0Var}.w = pair; }`
								: ""
						}${
							K > 4
								? `
${indent}\t\telse if (${cntVar} == 4u) { ${p1Var}.x = pair; }`
								: ""
						}${
							K > 5
								? `
${indent}\t\telse if (${cntVar} == 5u) { ${p1Var}.y = pair; }`
								: ""
						}${
							K > 6
								? `
${indent}\t\telse if (${cntVar} == 6u) { ${p1Var}.z = pair; }`
								: ""
						}${
							K > 7
								? `
${indent}\t\telse { ${p1Var}.w = pair; }`
								: ""
						}
${indent}\t\t${cntVar} += 1u;
${indent}\t}
${indent}}`,
					)
					.join("\n");

	const emitTileStores = (eVar: string, cntVar: string, p0Var: string, p1Var: string, baseVar: string, indent: string) => {
		if (maxTilePairs === 8) {
			return `${indent}if (${cntVar} > 0u) { Tiles[${baseVar}] = KStepExpertTile(${eVar}, ${cntVar}, 0u, 0u, ${p0Var}, ${p1Var}); ${baseVar} += 1u; }`;
		}
		const lines = [
			`${indent}if (${cntVar} > 0u) { let c = min(${cntVar}, 2u); let b = ${p0Var}.x; Tiles[${baseVar}] = KStepExpertTile(${eVar}, c, 0u, 0u, vec4<u32>(b, select(b, ${p0Var}.y, c > 1u), b, b), vec4<u32>(b)); ${baseVar} += 1u; }`,
		];
		if (K > 2) {
			lines.push(
				`${indent}if (${cntVar} > 2u) { let c = min(${cntVar} - 2u, 2u); let b = ${p0Var}.z; Tiles[${baseVar}] = KStepExpertTile(${eVar}, c, 0u, 0u, vec4<u32>(b, select(b, ${p0Var}.w, c > 1u), b, b), vec4<u32>(b)); ${baseVar} += 1u; }`,
			);
		}
		if (K > 4) {
			lines.push(
				`${indent}if (${cntVar} > 4u) { let c = min(${cntVar} - 4u, 2u); let b = ${p1Var}.x; Tiles[${baseVar}] = KStepExpertTile(${eVar}, c, 0u, 0u, vec4<u32>(b, select(b, ${p1Var}.y, c > 1u), b, b), vec4<u32>(b)); ${baseVar} += 1u; }`,
			);
		}
		if (K > 6) {
			lines.push(
				`${indent}if (${cntVar} > 6u) { let c = min(${cntVar} - 6u, 2u); let b = ${p1Var}.z; Tiles[${baseVar}] = KStepExpertTile(${eVar}, c, 0u, 0u, vec4<u32>(b, select(b, ${p1Var}.w, c > 1u), b, b), vec4<u32>(b)); ${baseVar} += 1u; }`,
			);
		}
		return lines.join("\n");
	};

	const packSerialOne = (m: number) =>
		`\t\tvar myCnt_${m} = 0u; var p0_${m} = vec4<u32>(0u); var p1_${m} = vec4<u32>(0u);\n\t\tif (k == 0u) {\n${emitPackReads(`e${m}`, `myCnt_${m}`, `p0_${m}`, `p1_${m}`, "\t\t\t")}\n\t\t}`;

	const serialPackBody = `${ms.map(packSerialOne).join("\n")}
		let cntTiles = ${
			maxTilePairs === 2
				? "((myCnt_0 + 1u) >> 1u) + ((myCnt_1 + 1u) >> 1u) + ((myCnt_2 + 1u) >> 1u) + ((myCnt_3 + 1u) >> 1u)"
				: "select(0u, 1u, myCnt_0 > 0u) + select(0u, 1u, myCnt_1 > 0u) + select(0u, 1u, myCnt_2 > 0u) + select(0u, 1u, myCnt_3 > 0u)"
		};
		var tileBase = 0u;
		var totalTiles = 0u;
		if (fullSubgroups) {
			tileBase = subgroupExclusiveAdd(cntTiles);
			totalTiles = subgroupAdd(cntTiles);
		} else {
			if (k == 0u) { shId[lane] = cntTiles; }
			workgroupBarrier();
			for (var off = 1u; off < 32u; off <<= 1u) {
				var addV = 0u;
				if (k == 0u && lane >= off) { addV = shId[lane - off]; }
				workgroupBarrier();
				if (k == 0u) { shId[lane] += addV; }
				workgroupBarrier();
			}
			if (k == 0u) {
				totalTiles = shId[31u];
				tileBase = shId[lane] - cntTiles;
			}
		}
		if (k == 0u) {
			if (lane == 0u) {
				IndirectGateUp[0] = p.gateUpWgX; IndirectGateUp[1] = totalTiles; IndirectGateUp[2] = 1u;
				IndirectDown[0] = p.downWgX; IndirectDown[1] = totalTiles; IndirectDown[2] = 1u;
			}
${ms.map((m) => emitTileStores(`e${m}`, `myCnt_${m}`, `p0_${m}`, `p1_${m}`, "tileBase", "\t\t\t")).join("\n")}
		}`;

	const packSection =
		K >= 4
			? `\tif (fullSubgroups) {
		// Parallel 4-subgroup packing: subgroups 0..3 each own 32 experts (1 expert/lane, transposed bank-conflict-free reads).
		let myE = k * 32u + lane;
		var myCnt = 0u; var p0 = vec4<u32>(0u); var p1 = vec4<u32>(0u);
		if (k < 4u && myE < p.numExperts) {
${emitPackReads("myE", "myCnt", "p0", "p1", "\t\t\t")}
		}
		let cntTiles = ${maxTilePairs === 2 ? "(myCnt + 1u) >> 1u" : "select(0u, 1u, myCnt > 0u)"};
		let sgExcl = subgroupExclusiveAdd(cntTiles);
		let sgTot = subgroupAdd(cntTiles);
		if (k < 4u && lane == 0u) { shSgTot[k] = sgTot; }
		workgroupBarrier();
		if (k < 4u) {
			var sgOff = 0u;
			if (k > 0u) { sgOff += shSgTot[0]; }
			if (k > 1u) { sgOff += shSgTot[1]; }
			if (k > 2u) { sgOff += shSgTot[2]; }
			let totalTiles = shSgTot[0] + shSgTot[1] + shSgTot[2] + shSgTot[3];
			var tileBase = sgOff + sgExcl;
			if (k == 0u && lane == 0u) {
				IndirectGateUp[0] = p.gateUpWgX; IndirectGateUp[1] = totalTiles; IndirectGateUp[2] = 1u;
				IndirectDown[0] = p.downWgX; IndirectDown[1] = totalTiles; IndirectDown[2] = 1u;
			}
${emitTileStores("myE", "myCnt", "p0", "p1", "tileBase", "\t\t\t")}
		}
	} else {
${serialPackBody}
	}`
			: `\t{\n${serialPackBody}\n\t}`;

	return /* wgsl */ `enable subgroups;
requires subgroup_id;
struct FusedRouterTileParams {
	numTokens: u32,
	numExperts: u32,
	topK: u32,
	routeScale: f32,
	gateUpWgX: u32,
	downWgX: u32,
	_p0: u32,
	_p1: u32,
}
struct KStepExpertTile {
	expert: u32,
	count: u32,
	_pad0: u32,
	_pad1: u32,
	p0: vec4<u32>,
	p1: vec4<u32>,
}
@group(0) @binding(0) var<uniform> p: FusedRouterTileParams;
@group(0) @binding(1) var<storage, read> Logits: array<f32>;
@group(0) @binding(2) var<storage, read> Bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> RouteWeights: array<f32>;
@group(0) @binding(4) var<storage, read_write> Tiles: array<KStepExpertTile>;
@group(0) @binding(5) var<storage, read_write> IndirectGateUp: array<u32>;
@group(0) @binding(6) var<storage, read_write> IndirectDown: array<u32>;
${K > 1 ? `var<workgroup> shSlot: array<u32, ${K * 128}>;` : ""}
${K >= 4 ? `var<workgroup> shSgTot: array<u32, 4>;` : ""}
var<workgroup> shSc: array<f32, ${K * 32}>;
var<workgroup> shId: array<u32, ${K * 32}>;
var<workgroup> shSg: array<f32, ${K * 32}>;

fn sigmoid_safe(x: f32) -> f32 {
	let s = 1.0 / (1.0 + exp(-abs(x)));
	return select(1.0 - s, s, x >= 0.0);
}

@compute @workgroup_size(${32 * K})
fn main(
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_invocation_id) sgLane: u32,
	@builtin(subgroup_id) sgId: u32,
	@builtin(subgroup_size) sgSize: u32,
	@builtin(num_subgroups) sgCount: u32,
) {
	let fullSubgroups = sgSize == 32u && sgCount == ${K}u;
	let lane = select(lid.x & 31u, sgLane, fullSubgroups);
	let k = select(lid.x >> 5u, sgId, fullSubgroups);
	let e0 = lane * 4u;
	let e1 = e0 + 1u;
	let e2 = e0 + 2u;
	let e3 = e0 + 3u;
	let in0 = e0 < p.numExperts; let in1 = e1 < p.numExperts;
	let in2 = e2 < p.numExperts; let in3 = e3 < p.numExperts;
	let rowBase = k * p.numExperts;
	let s0 = select(0.0, sigmoid_safe(Logits[rowBase + e0]), in0);
	let s1 = select(0.0, sigmoid_safe(Logits[rowBase + e1]), in1);
	let s2 = select(0.0, sigmoid_safe(Logits[rowBase + e2]), in2);
	let s3 = select(0.0, sigmoid_safe(Logits[rowBase + e3]), in3);
	var sc0 = select(-3.4028234e38, s0 + Bias[e0], in0);
	var sc1 = select(-3.4028234e38, s1 + Bias[e1], in1);
	var sc2 = select(-3.4028234e38, s2 + Bias[e2], in2);
	var sc3 = select(-3.4028234e38, s3 + Bias[e3], in3);
	var slot_0 = 0xffffffffu; var slot_1 = 0xffffffffu; var slot_2 = 0xffffffffu; var slot_3 = 0xffffffffu;
	var tokSum = 0.0;
	var myW = 0.0;

	var bSc = sc0; var bE = e0; var bSg = s0;
	if (sc1 > bSc) { bSc = sc1; bE = e1; bSg = s1; }
	if (sc2 > bSc) { bSc = sc2; bE = e2; bSg = s2; }
	if (sc3 > bSc) { bSc = sc3; bE = e3; bSg = s3; }

	for (var j = 0u; j < p.topK; j++) {
		var winE = 0xffffffffu;
		var gSig = 0.0;
		if (fullSubgroups) {
			let gMax = subgroupMax(bSc);
			let candE = select(0xffffffffu, bE, bSc == gMax);
			winE = subgroupMin(candE);
			gSig = subgroupShuffle(bSg, winE >> 2u);
		} else {
			let sBase = k * 32u;
			shSc[sBase + lane] = bSc;
			shId[sBase + lane] = bE;
			shSg[sBase + lane] = bSg;
			workgroupBarrier();
			for (var stride = 16u; stride > 0u; stride >>= 1u) {
				if (lane < stride) {
					let oSc = shSc[sBase + lane + stride];
					let oId = shId[sBase + lane + stride];
					let mSc = shSc[sBase + lane];
					let mId = shId[sBase + lane];
					if (oSc > mSc || (oSc == mSc && oId < mId)) {
						shSc[sBase + lane] = oSc;
						shId[sBase + lane] = oId;
						shSg[sBase + lane] = shSg[sBase + lane + stride];
					}
				}
				workgroupBarrier();
			}
			winE = shId[sBase];
			gSig = shSg[sBase];
			workgroupBarrier();
		}
		if (lane == j) { myW = gSig; }
		tokSum += gSig;
		if (bE == winE) {
			if (e0 == winE) { sc0 = -3.4028234e38; slot_0 = j; }
			else if (e1 == winE) { sc1 = -3.4028234e38; slot_1 = j; }
			else if (e2 == winE) { sc2 = -3.4028234e38; slot_2 = j; }
			else { sc3 = -3.4028234e38; slot_3 = j; }
			bSc = sc0; bE = e0; bSg = s0;
			if (sc1 > bSc) { bSc = sc1; bE = e1; bSg = s1; }
			if (sc2 > bSc) { bSc = sc2; bE = e2; bSg = s2; }
			if (sc3 > bSc) { bSc = sc3; bE = e3; bSg = s3; }
		}
	}

	if (lane < p.topK) {
		let norm = select(0.0, p.routeScale / tokSum, tokSum > 0.0);
		RouteWeights[k * p.topK + lane] = myW * norm;
	}
${
	K > 1
		? `\tshSlot[e0 * ${K}u + k] = slot_0; shSlot[e1 * ${K}u + k] = slot_1;
	shSlot[e2 * ${K}u + k] = slot_2; shSlot[e3 * ${K}u + k] = slot_3;
	workgroupBarrier();`
		: ""
}
${packSection}
}`;
}

/** Pack token-major [Q | K | V | R] for the landed KV35 multi-prep kernel without changing float bits. */
const SPEC_PACK_KV35_PREP_WGSL = /* wgsl */ `
struct PackParams { tokens: u32, nQ: u32, nKV: u32, nR: u32 }
@group(0) @binding(0) var<uniform> p: PackParams;
@group(0) @binding(1) var<storage, read> Q: array<u32>;
@group(0) @binding(2) var<storage, read> K: array<u32>;
@group(0) @binding(3) var<storage, read> V: array<u32>;
@group(0) @binding(4) var<storage, read> R: array<u32>;
@group(0) @binding(5) var<storage, read_write> Out: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let stride = p.nQ + 2u * p.nKV + p.nR;
	let i = gid.x;
	if (i >= p.tokens * stride) { return; }
	let t = i / stride;
	let j = i % stride;
	if (j < p.nQ) {
		Out[i] = Q[t * p.nQ + j];
	} else if (j < p.nQ + p.nKV) {
		Out[i] = K[t * p.nKV + j - p.nQ];
	} else if (j < p.nQ + 2u * p.nKV) {
		Out[i] = V[t * p.nKV + j - p.nQ - p.nKV];
	} else {
		Out[i] = R[t * p.nR + j - p.nQ - 2u * p.nKV];
	}
}`;

/** Copy `count` consecutive PosBlock8 KV35 slots across ring/linear buffers in one dispatch. Storage: 4. */
const SPEC_COPY_KV35_SLOTS_WGSL = /* wgsl */ `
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

/**
 * Packed-slot f16 KV tree commit: copies pre-clipped, f16-packed staged rows (`specTreePrepKvStagedWGSL("f16")`)
 * along the winning tree branch into the resident f16 KV cache without re-quantizing. Strict zero-write on reject.
 * Storage buffers: 6. Dispatch: (kvHeads, width, 1), @workgroup_size(64).
 */
export const SPEC_TREE_KV_COMMIT_PACKED_F16_WGSL = /* wgsl */ `
struct TreeKvPackedCommitParams {
	width: u32,
	kvHeads: u32,
	prevSeqPos: u32,
	ring: u32,
	visitSlots: u32,
	_p0: u32,
	_p1: u32,
	_p2: u32,
}
@group(0) @binding(0) var<uniform> p: TreeKvPackedCommitParams;
@group(0) @binding(1) var<storage, read> AcceptState: array<u32, 16>;
@group(0) @binding(2) var<storage, read> Meta: array<u32, 9>;
@group(0) @binding(3) var<storage, read> KStage: array<u32>;
@group(0) @binding(4) var<storage, read> VStage: array<u32>;
@group(0) @binding(5) var<storage, read_write> KCache: array<u32>;
@group(0) @binding(6) var<storage, read_write> VCache: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let h = wg.x;
	let row = wg.y;
	let i = lid.x;
	if (p.width == 0u || p.width > 8u || p.kvHeads == 0u || p.visitSlots == 0u) { return; }
	if (h >= p.kvHeads || row >= p.width) { return; }
	if (AcceptState[0] != p.width || Meta[8] != p.width) { return; }
	let winner = AcceptState[1];
	if (winner >= p.width || (p.ring > 0u && (p.ring < p.width || p.ring > p.visitSlots))) { return; }
	let cacheHeadSlots = min(arrayLength(&KCache) / 64u, arrayLength(&VCache) / 64u);
	let stageHeadSlots = min(arrayLength(&KStage) / 64u, arrayLength(&VStage) / 64u);
	if (p.visitSlots > cacheHeadSlots / p.kvHeads || p.width > stageHeadSlots / p.kvHeads) { return; }
	let mask = (Meta[winner] >> 12u) & 255u;
	if ((mask & (1u << row)) == 0u) { return; }
	let depth = (Meta[row] >> 20u) & 7u;
	if (p.ring == 0u && (p.prevSeqPos >= p.visitSlots || depth >= p.visitSlots - p.prevSeqPos)) { return; }
	let slot = select(p.prevSeqPos + depth, ((p.prevSeqPos % p.ring) + depth) % p.ring, p.ring > 0u);
	if (slot >= p.visitSlots) { return; }
	let srcBase = (row * p.kvHeads + h) * 64u + i;
	let dstBase = (slot * p.kvHeads + h) * 64u + i;
	KCache[dstBase] = KStage[srcBase];
	VCache[dstBase] = VStage[srcBase];
}`;

/**
 * Packed-slot Q8 KV tree commit: copies pre-quantized Q8 staged rows (`specTreePrepKvStagedWGSL("q8")`)
 * along the winning tree branch into the resident Q8 KV cache without re-quantizing. Strict zero-write on reject.
 * Storage buffers: 6. Dispatch: (kvHeads, width, 1), @workgroup_size(64).
 */
export const SPEC_TREE_KV_COMMIT_PACKED_Q8_WGSL = /* wgsl */ `
struct TreeKvPackedCommitParams {
	width: u32,
	kvHeads: u32,
	prevSeqPos: u32,
	ring: u32,
	visitSlots: u32,
	_p0: u32,
	_p1: u32,
	_p2: u32,
}
@group(0) @binding(0) var<uniform> p: TreeKvPackedCommitParams;
@group(0) @binding(1) var<storage, read> AcceptState: array<u32, 16>;
@group(0) @binding(2) var<storage, read> Meta: array<u32, 9>;
@group(0) @binding(3) var<storage, read> KvStageData: array<u32>;
@group(0) @binding(4) var<storage, read> KvStageMeta: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> KVData: array<u32>;
@group(0) @binding(6) var<storage, read_write> KVMeta: array<vec4<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let h = wg.x;
	let row = wg.y;
	let i = lid.x;
	if (p.width == 0u || p.width > 8u || p.kvHeads == 0u || p.visitSlots == 0u) { return; }
	if (h >= p.kvHeads || row >= p.width) { return; }
	if (AcceptState[0] != p.width || Meta[8] != p.width) { return; }
	let winner = AcceptState[1];
	if (winner >= p.width || (p.ring > 0u && (p.ring < p.width || p.ring > p.visitSlots))) { return; }
	let cacheHeadSlots = min(arrayLength(&KVData) / 64u, arrayLength(&KVMeta));
	let stageHeadSlots = min(arrayLength(&KvStageData) / 64u, arrayLength(&KvStageMeta));
	if (p.visitSlots > cacheHeadSlots / p.kvHeads || p.width > stageHeadSlots / p.kvHeads) { return; }
	let mask = (Meta[winner] >> 12u) & 255u;
	if ((mask & (1u << row)) == 0u) { return; }
	let depth = (Meta[row] >> 20u) & 7u;
	if (p.ring == 0u && (p.prevSeqPos >= p.visitSlots || depth >= p.visitSlots - p.prevSeqPos)) { return; }
	let slot = select(p.prevSeqPos + depth, ((p.prevSeqPos % p.ring) + depth) % p.ring, p.ring > 0u);
	if (slot >= p.visitSlots) { return; }
	let srcSlot = row * p.kvHeads + h;
	let dstSlot = slot * p.kvHeads + h;
	KVData[dstSlot * 64u + i] = KvStageData[srcSlot * 64u + i];
	if (i == 0u) {
		KVMeta[dstSlot] = KvStageMeta[srcSlot];
	}
}`;

export function treeKvCommitPackedParams(
	width: number,
	kvHeads: number,
	prevSeqPos: number,
	ring: number,
	visitSlots: number,
): ArrayBuffer {
	if (!Number.isInteger(width) || width < 1 || width > DFLASH_TREE_MAX_WIDTH) {
		throw new RangeError(`width (${width}) must be an integer in [1, ${DFLASH_TREE_MAX_WIDTH}]`);
	}
	if (!Number.isInteger(kvHeads) || kvHeads < 1 || kvHeads > 65535) {
		throw new RangeError(`kvHeads (${kvHeads}) must be an integer in [1, 65535]`);
	}
	if (!Number.isInteger(prevSeqPos) || prevSeqPos < 0 || prevSeqPos > 0xffffffff) {
		throw new RangeError(`prevSeqPos (${prevSeqPos}) must be a u32 integer`);
	}
	if (!Number.isInteger(visitSlots) || visitSlots < 1 || visitSlots > 0xffffffff) {
		throw new RangeError(`visitSlots (${visitSlots}) must be a positive u32 integer`);
	}
	if (!Number.isInteger(ring) || ring < 0 || ring > 0xffffffff) {
		throw new RangeError(`ring (${ring}) must be a u32 integer`);
	}
	if (ring > 0 && (ring < width || ring > visitSlots)) {
		throw new RangeError(`ring (${ring}) must be 0 or in [${width}, ${visitSlots}]`);
	}
	if (ring === 0 && prevSeqPos + width > visitSlots) {
		throw new RangeError(`prevSeqPos + width (${prevSeqPos + width}) exceeds visitSlots (${visitSlots})`);
	}
	const ab = new ArrayBuffer(32);
	new Uint32Array(ab).set([width, kvHeads, prevSeqPos, ring, visitSlots, 0, 0, 0]);
	return ab;
}

export function validateVerifyTreeInput(
	tree: InklingVerifyTreeInput,
	vocabSize: number,
):
	| { mode: "cpu"; width: number; tokenIds: Uint32Array; parents: Uint32Array; metaUniform: ArrayBuffer }
	| { mode: "gpu"; width: number; tokens: GPUBuffer; parents: GPUBuffer; meta: GPUBuffer } {
	if (!Number.isInteger(vocabSize) || vocabSize < 1 || vocabSize > 0xffffffff) {
		throw new RangeError(`vocabSize (${vocabSize}) must be a positive u32 integer`);
	}
	if ("tokenIds" in tree) {
		const width = tree.tokenIds.length;
		if (!Number.isInteger(width) || width < 1 || width > DFLASH_TREE_MAX_WIDTH) {
			throw new RangeError(`Tree width (${width}) must be in 1..${DFLASH_TREE_MAX_WIDTH}`);
		}
		if (tree.parents.length !== width) {
			throw new RangeError(`parents.length (${tree.parents.length}) must equal tokenIds.length (${width})`);
		}
		const meta = packDFlashTreeMetaCpu(tree.parents, width);
		if (meta[DFLASH_TREE_META_U32S - 1] !== width) {
			throw new RangeError("Invalid tree parents (require parents[0] = -1/0xffffffff and 0 <= parents[i] < i)");
		}
		const tokenIds = new Uint32Array(DFLASH_TREE_MAX_WIDTH);
		const parents = new Uint32Array(DFLASH_TREE_MAX_WIDTH);
		for (let i = 0; i < width; i++) {
			const tok = tree.tokenIds[i]!;
			if (!Number.isInteger(tok) || tok < 0 || tok >= vocabSize) {
				throw new RangeError(`tokenIds[${i}] (${tok}) out of bounds [0, ${vocabSize})`);
			}
			tokenIds[i] = tok;
			const par = tree.parents[i]!;
			parents[i] = i === 0 ? DFLASH_TREE_ROOT_PARENT : par;
			if (i > 0) {
				for (let earlier = 1; earlier < i; earlier++) {
					if (parents[earlier] === parents[i] && tokenIds[earlier] === tokenIds[i]) {
						throw new RangeError(`Duplicate sibling token ${tok} under parent ${par} at rows ${earlier} and ${i}`);
					}
				}
			}
		}
		return { mode: "cpu", width, tokenIds, parents, metaUniform: packTreeMetaUniform(meta) };
	}
	const width = tree.width;
	if (!Number.isInteger(width) || width < 1 || width > DFLASH_TREE_MAX_WIDTH) {
		throw new RangeError(`Tree width (${width}) must be in 1..${DFLASH_TREE_MAX_WIDTH}`);
	}
	if (tree.tokens.size < width * 4) {
		throw new RangeError(`tree.tokens (${tree.tokens.size} B) smaller than ${width * 4} B`);
	}
	if (typeof tree.tokens.usage === "number" && (tree.tokens.usage & GPUBufferUsage.COPY_SRC) === 0) {
		throw new RangeError("tree.tokens buffer requires COPY_SRC usage");
	}
	if (tree.parents.size < DFLASH_TREE_MAX_WIDTH * 4) {
		throw new RangeError(`tree.parents (${tree.parents.size} B) smaller than ${DFLASH_TREE_MAX_WIDTH * 4} B`);
	}
	if (typeof tree.parents.usage === "number" && (tree.parents.usage & GPUBufferUsage.STORAGE) === 0) {
		throw new RangeError("tree.parents buffer requires STORAGE usage");
	}
	if (tree.meta.size < TREE_META_UNIFORM_BYTES) {
		throw new RangeError(`tree.meta (${tree.meta.size} B) smaller than ${TREE_META_UNIFORM_BYTES} B`);
	}
	if (
		typeof tree.meta.usage === "number" &&
		((tree.meta.usage & GPUBufferUsage.STORAGE) === 0 || (tree.meta.usage & GPUBufferUsage.UNIFORM) === 0)
	) {
		throw new RangeError("tree.meta buffer requires both STORAGE and UNIFORM usage");
	}
	return { mode: "gpu", width, tokens: tree.tokens, parents: tree.parents, meta: tree.meta };
}

/** 10. Batched K=1..8 Elementwise Residual Add: Out = A + B. Storage: 3. */
const SPEC_ADD_WGSL = /* wgsl */ `
struct AddParams { count: u32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> p: AddParams;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let i = gid.x;
	if (i >= p.count) { return; }
	Out[i] = A[i] + B[i];
}`;

/** 10b. Vectorized vec4<f32> Residual Add (count in vec4s, 0-ULP vs SPEC_ADD_WGSL). Storage: 3. */
const SPEC_ADD_VEC4_WGSL = /* wgsl */ `
struct AddParams { count: u32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> p: AddParams;
@group(0) @binding(1) var<storage, read> A: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> B: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Out: array<vec4<f32>>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let i = gid.x;
	if (i >= p.count) { return; }
	Out[i] = A[i] + B[i];
}`;

/** 11. Bit-preserving in-pass 32-bit buffer copy (array<u32> avoids Metal FTZ on subnormals/u32 IDs). Storage: 2. */
const SPEC_COPY_WGSL = /* wgsl */ `
struct CopyParams { count: u32, srcOff: u32, dstOff: u32, _p0: u32 }
@group(0) @binding(0) var<uniform> p: CopyParams;
@group(0) @binding(1) var<storage, read> Src: array<u32>;
@group(0) @binding(2) var<storage, read_write> Dst: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let i = gid.x;
	if (i >= p.count) { return; }
	Dst[p.dstOff + i] = Src[p.srcOff + i];
}`;

/** 11b. Bit-preserving in-pass 128-bit buffer copy (count/srcOff/dstOff in vec4<u32> units). Storage: 2. */
const SPEC_COPY_VEC4_WGSL = /* wgsl */ `
struct CopyParams { count: u32, srcOff: u32, dstOff: u32, _p0: u32 }
@group(0) @binding(0) var<uniform> p: CopyParams;
@group(0) @binding(1) var<storage, read> Src: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> Dst: array<vec4<u32>>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let i = gid.x;
	if (i >= p.count) { return; }
	Dst[p.dstOff + i] = Src[p.srcOff + i];
}`;

// ---------------------------------------------------------------------------
// InklingSpecEngine Class
// ---------------------------------------------------------------------------

/** BF16 tensors re-quantized by Q8/Q6/Q4 dense paths: attention projections, dynamic-conv projections, and unembed. */
const SPEC_QUANTIZED_SOURCE_RE =
	/^model\.llm\.(?:layers\.\d+\.attn\.(?:wq_du|gate_attn|wr_du|attn_sink_proj|wk_dv|wv_dv|wo_ud)\.weight|layers\.\d+\.attn\.[kv]_sconv\.weight_proj|unembed\.weight)$/;
function isSpecQuantizedSource(name: string): boolean {
	return SPEC_QUANTIZED_SOURCE_RE.test(name);
}

function validateSpecKvFormat(fmt: InklingSpecKvFormat | undefined, headDim = HEAD_DIM): InklingSpecKvFormat {
	const resolved = fmt ?? "f16";
	if (resolved !== "f16" && resolved !== "q8" && resolved !== "kv35_hadamard") {
		throw new RangeError(`Unknown kvFormat "${String(resolved)}"`);
	}
	if (resolved === "kv35_hadamard" && headDim !== 128) {
		throw new RangeError(`kvFormat "kv35_hadamard" requires headDim === 128 (got ${headDim})`);
	}
	return resolved;
}

function validateDenseFormat(fmt: InklingSpecDenseFormat | undefined): InklingSpecDenseFormat {
	const resolved = fmt ?? "bf16";
	if (resolved !== "bf16" && resolved !== "q8" && resolved !== "q6" && resolved !== "q4") {
		throw new RangeError(`Unknown dense format: ${String(resolved)}`);
	}
	return resolved;
}

function validateMoeKernel(kernel: InklingSpecMoeKernel | undefined): InklingSpecMoeKernel {
	const resolved = kernel ?? "kstep";
	if (resolved !== "kstep" && resolved !== "grouped") {
		throw new RangeError(`Unknown MoE kernel: ${String(resolved)}`);
	}
	return resolved;
}

function validateMoeFormat(fmt: InklingSpecMoeFormat | undefined): InklingSpecMoeFormat {
	const resolved = fmt ?? "native";
	if (resolved !== "native" && resolved !== "q3" && resolved !== "q25") {
		throw new RangeError(`Unknown MoE format: ${String(resolved)}`);
	}
	return resolved;
}

function assertMoeConfigCompatible(
	moeFormat: InklingSpecMoeFormat,
	moeKernel: InklingSpecMoeKernel,
	cfg: InklingRealConfig,
): void {
	if (moeFormat !== "q3" && moeFormat !== "q25") return;
	if (moeKernel !== "kstep") {
		throw new RangeError(`moeFormat "${moeFormat}" requires moeKernel "kstep" (received "${moeKernel}")`);
	}
	if (cfg.hiddenSize % 128 !== 0 || cfg.intermediateSize % 128 !== 0) {
		throw new RangeError(
			`moeFormat "${moeFormat}" requires hiddenSize (${cfg.hiddenSize}) and intermediateSize (${cfg.intermediateSize}) divisible by 128`,
		);
	}
}

const Q3_STREAM_CHUNK_BYTES = 16 * 1024 * 1024;
/** Fixed grid rows for direct grid-stride Q3_G64 expert dispatches (talon's 2.4r sweep picked 24 over 16/32). */
const Q3_DIRECT_TILE_ROWS = 24;

/** Stream one safetensors byte range in <=16 MiB strict HTTP 206 chunks directly into a reusable GPU staging buffer. */
async function streamRangeToGpuBuffer(
	device: GPUDevice,
	url: string,
	fileOffset: number,
	byteLength: number,
	totalFileBytes: number | null,
	dstBuf: GPUBuffer,
	label: string,
	signal?: AbortSignal,
): Promise<void> {
	const alignedLen = alignUp4(byteLength);
	if (dstBuf.size < alignedLen) {
		throw new RangeError(`Staging buffer (${dstBuf.size} B) too small for ${label} (${alignedLen} B)`);
	}
	const bytes = new Uint8Array(Math.min(Q3_STREAM_CHUNK_BYTES, alignedLen));
	let observedTotal = totalFileBytes;
	let written = 0;
	while (written < byteLength) {
		const chunkLen = Math.min(Q3_STREAM_CHUNK_BYTES, byteLength - written);
		const start = fileOffset + written;
		const end = start + chunkLen - 1;
		if (signal?.aborted) throw abortReason(signal);
		const res = await fetchWithAbort(url, { headers: { Range: `bytes=${start}-${end}` } }, signal);
		if (res.status !== 206) {
			cancelResponseBodySafely(res, signal);
			throw new Error(`Expected HTTP 206 for ${label} (${start}-${end}), got HTTP ${res.status}`);
		}
		const cr = res.headers.get("content-range") ?? "";
		const m = /^bytes (\d+)-(\d+)\/(\d+)$/i.exec(cr);
		const first = Number(m?.[1]);
		const last = Number(m?.[2]);
		const total = Number(m?.[3]);
		if (
			!m ||
			![first, last, total].every(Number.isSafeInteger) ||
			first !== start ||
			last !== end ||
			total <= end ||
			(observedTotal !== null && total !== observedTotal)
		) {
			cancelResponseBodySafely(res, signal);
			throw new Error(`Invalid Content-Range "${cr}" for ${label} (${start}-${end})`);
		}
		observedTotal ??= total;
		const length = res.headers.get("content-length");
		if (length !== null && (!/^\d+$/.test(length) || Number(length) !== chunkLen)) {
			cancelResponseBodySafely(res, signal);
			throw new Error(`Invalid Content-Length for ${label}: expected ${chunkLen} B`);
		}
		if (!res.body) throw new Error(`Missing HTTP 206 body for ${label}`);
		let offset = 0;
		await readBodyWithAbort(res.body, signal, (chunk) => {
			if (chunk.byteLength > chunkLen - offset) throw new Error(`HTTP 206 body exceeds requested bytes for ${label}`);
			bytes.set(chunk, offset);
			offset += chunk.byteLength;
		});
		if (offset !== chunkLen) throw new Error(`Short HTTP 206 read for ${label}: got ${offset} B, expected ${chunkLen} B`);
		if (signal?.aborted) throw abortReason(signal);
		const alignedChunk = alignUp4(chunkLen);
		bytes.fill(0, chunkLen, alignedChunk);
		device.queue.writeBuffer(dstBuf, written, bytes.buffer, 0, alignedChunk);
		written += chunkLen;
	}
}

interface QuantizedSpecWeight {
	data: GPUBuffer;
	hi2?: GPUBuffer;
	meta: GPUBuffer;
}

interface FusedSpecAttnWeight {
	data: GPUBuffer;
	hi2?: GPUBuffer;
	meta: GPUBuffer;
	layout: FusedSpecAttnLayout;
}

interface PreQuantizedSpecWeights {
	fusedAttnByLayer: FusedSpecAttnWeight[] | null;
	denseByName: Map<string, QuantizedSpecWeight>;
	q3ExpertsByLayer?: Array<{ w13: Q3ExpertBuffers; w2: Q3ExpertBuffers }>;
	q25ExpertsByLayer?: Array<{ w13: Q25ExpertBuffers; w2: Q25ExpertBuffers }>;
	ownedBuffers: GPUBuffer[];
}

export class InklingSpecEngine {
	static readonly MAX_VERIFY_SUBMIT_CHUNKS = 16;
	readonly device: GPUDevice;
	readonly config: InklingRealConfig;
	readonly kvFormat: InklingSpecKvFormat;
	readonly denseFormat: InklingSpecDenseFormat;
	readonly fuseAttnProjections: boolean;
	/** Runtime toggle: keep all 48 visits inside 1 main compute pass (`49 -> 1` main / `50 -> 2` total non-profiled). */
	singlePass: boolean;
	/** Runtime toggle: consolidated 2-writeBuffer dynamic uniforms, pre-baked per-K dispatch plan, concurrent mapAsync. */
	useBakedPlan: boolean;
	/** Runtime toggle: fused parallel subgroup router top-K + K-step tile planner (`-48` dispatches/step). */
	useFusedRouterTiles: boolean;
	/** Runtime toggle: K-parallel exact-sg32 fused router (@workgroup_size(32 * K), 1 barrier for K>1). */
	useParSg32Router: boolean;
	/** Runtime toggle: K-batched MessageGate Down reading DownW once across K tokens (0.0e+0 bit-exact). */
	useKBatchedMsgDown: boolean;
	/** Runtime toggle: 8-subgroup-per-row split-K MessageGate down projection (1 WG per (r,g), @workgroup_size(256), default false). */
	useSplitMsgDown: boolean;
	/** Runtime toggle: 4-subgroup-per-row split-K small-row BF16 GEMM (128 WGs x 4 sg for router, default false). */
	useSplitSmallRowGemm: boolean;
	/** Runtime toggle: direct grid-stride Q3_G64 expert dispatches instead of indirect ones (bit-identical). */
	useDirectQ3Moe: boolean;
	/** Runtime toggle: number of `queue.submit()` calls the baked verify plan is split into (1..16, bit-identical). */
	verifySubmitChunks: number;
	/** Runtime toggle: number of `queue.submit()` calls each `prefillWide` chunk is split into (1..16, bit-identical). */
	wideSubmitChunks: number;
	/** Runtime toggle: coalesced 16w/lane hybrid Q3_G64 TILE_M=8 kernels (GU L=32 + DN L=16; ignored if useQ3FastTileM2). */
	useQ3CoalescedG16: boolean;
	/** Runtime toggle: experimental TILE_M=2 Q3_G64 kernels (default false; false = legacy TILE_M=8). */
	useQ3FastTileM2: boolean;
	/** Runtime toggle: 0-ULP bit-exact 32-thread TILE_M=2 Q3_G64 kernels (default true; false = legacy TILE_M=8). */
	useQ3ExactTileM2: boolean;
	useFusedVerifyOps: boolean;
	useWideFastAux: boolean;
	/** Has no effect unless the engine was created with `useFusedMsgPrep: true`. */
	useFusedMsgPrep: boolean;
	useFusedStaticKvSconv: boolean;
	useKv35FastAttnCore: boolean;
	/** Runtime toggle: fast 64-thread TILE_M=2 Q25_G64 LUT kernels (default true; false = legacy TILE_M=8). */
	useQ25FastTileM2: boolean;
	/** Runtime toggle: fast T-wide FlashAttention-2 + vectorized Q4_G64 prefill GEMMs in `prefillWide` (default true). */
	useFastWidePrefill: boolean;
	/** Runtime toggle: opt-in f16 BK=32 Q4_G64 prefill GEMMs (default false = f32 BK=16 ~2e-7 parity). */
	useQ4PrefillF16: boolean;
	/** Runtime toggle: 2D shared-memory vec4<f16> BK=64 Q3_G64 prefill MoE GEMMs in `prefillWide` (default false). */
	useQ3PrefillF16: boolean;
	/** Runtime toggle: 2D BK=64 Q3_G64 prefill MoE GEMMs with lossless vec4<f32> activations (`smX`, default false). */
	useQ3PrefillF32X: boolean;
	/** Runtime toggle: four-row Q3 expert kernels in `prefillWide` (default true, identical output). */
	useQ3PrefillRows4: boolean;
	/** Runtime toggle: 16-row STRIP fused reduceTokens + mlp_sconv + state + residual in `prefillWide` (default true). */
	usePrefillMoeStripFusion: boolean;
	/** Runtime toggle: 16-row STRIP fused attn_sconv + state + residual in `prefillWide` (default true). */
	usePrefillAttnStripFusion: boolean;
	/** Grid rows for direct Q3_G64 expert dispatches, capped at the worst-case tile count (A/B and test knob). */
	q3DirectTileRows = Q3_DIRECT_TILE_ROWS;
	readonly moeKernel: InklingSpecMoeKernel;
	readonly moeFormat: InklingSpecMoeFormat;
	readonly maxGlobalPositions: number;
	private allocatedGlobalPositions: number;
	private globalGrowth: Promise<void> | null = null;
	private globalGrowthEpoch = 0;
	readonly messageGateDownPolicy: "stored_bf16" | "float32";
	readonly schedule: VisitStepSpec[];
	readonly streamStats: SafetensorsStreamStats | null;
	/** Bytes of BF16 source banks freed after GPU re-quantization (0 unless released in `fromUrl`). */
	releasedSourceBytes = 0;
	/** Wall-clock milliseconds spent in GPU Q3_G64/Q25_G64 expert re-quantization (0 when `moeFormat === "native"`). */
	expertRequantMs = 0;
	/** Dense GEMM dispatches emitted in the last `forwardVerifyBatch` call (attention projections only / all dense GEMMs). */
	lastVerifyAttnGemmDispatches = 0;
	lastVerifyGemmDispatches = 0;
	/** Compute passes emitted in the last `forwardVerifyBatch` call (main verify body / whole call including sconvCommit). */
	lastVerifyMainComputePasses = 0;
	lastVerifyComputePasses = 0;
	/** Host-side IPC/allocation telemetry from the last `forwardVerifyBatch` call. */
	lastVerifyWriteBuffers = 0;
	lastVerifyBgLookups = 0;
	lastVerifyPlanHit = false;
	private _peakGpuBufferBytes = 0;
	private readonly group: number;
	private readonly hasTimestampQuery: boolean;
	private readonly bankPlan: GpuBankPlan | null;
	private readonly isPreQuantized: boolean;
	private readonly releasedBankBuffers = new Set<GPUBuffer>();
	private destroyed = false;
	private position = 0;
	private readonly stateSnapshots: InklingStateSnapshots;

	// Weight banks & derived CPU->GPU buffers
	private readonly bankBuffers: GPUBuffer[];
	private readonly ownedBuffers: GPUBuffer[] = [];
	private readonly embedWeight: BufferSlice;
	private readonly embedNormBf16: BufferSlice;
	private readonly finalNormF32Buf: GPUBuffer;
	private readonly outputQuery: BufferSlice;
	private readonly unembedWeight: BufferSlice;
	private readonly messageQueriesBuf: GPUBuffer;
	private readonly layers: SpecLayerWeights[];

	// Pipelines
	private readonly embedNormPipe: GPUComputePipeline;
	private readonly rmsNormBf16Pipe: GPUComputePipeline;
	private readonly attnResPipe: GPUComputePipeline;
	private readonly attnResCurPipe: GPUComputePipeline;
	private readonly crossPassPipe: GPUComputePipeline;
	private readonly msgPrepPipe: GPUComputePipeline;
	private readonly msgDownPipe: GPUComputePipeline;
	private readonly msgUpMixPipe: GPUComputePipeline;
	private readonly msgPostNormPipe: GPUComputePipeline;
	private readonly msgDownKPipes = new Map<number, GPUComputePipeline>();
	private readonly msgDownSplitPipes = new Map<number, GPUComputePipeline>();
	private readonly msgDownK8Pipes = new Map<number, GPUComputePipeline>();
	private readonly msgDownSplit8Pipes = new Map<number, GPUComputePipeline>();
	private readonly msgUpMixKPipes = new Map<number, GPUComputePipeline>();
	private readonly attnResHNormPipe: GPUComputePipeline | null;
	private readonly msgNormPipe: GPUComputePipeline | null;
	private readonly msgNormBuf: GPUBuffer | null;
	private readonly bf16GemmPipes = new Map<number, GPUComputePipeline>();
	private readonly bf16SmallRowGemmPipes = new Map<number, GPUComputePipeline>();
	private readonly bf16SmallRowSplitGemmPipes = new Map<number, GPUComputePipeline>();
	private readonly quantGemmPipes = new Map<string, GPUComputePipeline>();
	private readonly fusedAttnGemmPipes = new Map<string, GPUComputePipeline>();
	private readonly quantWeights = new Map<BufferSlice, QuantizedSpecWeight>();
	private readonly fusedAttnWeights = new Map<SpecLayerWeights, FusedSpecAttnWeight>();
	private readonly replacedQuantSources = new Set<BufferSlice>();
	private readonly prepQrPipe: GPUComputePipeline;
	private readonly prepKvPipe: GPUComputePipeline | null;
	private readonly verifyPartialPipe: GPUComputePipeline | null;
	private readonly verifyCombinePipe: GPUComputePipeline | null;
	private readonly kv35PackPrepPipe: GPUComputePipeline | null;
	private readonly kv35Pipes: InklingKv35MultiPipelines | null;
	readonly kv35SubgroupsActive: boolean;
	/** Global KV35 visits verify with the shared-decode partial + parallel combine (see `kv35SharedAttention`). */
	readonly kv35SharedGlobal: boolean;
	private readonly routerTopKPipe: GPUComputePipeline;
	private readonly fusedRouterTilePipes = new Map<string, GPUComputePipeline>();
	private readonly parSg32RouterPipes = new Map<string, GPUComputePipeline>();
	private readonly nativeRowSums: boolean;
	private readonly canMinSg8: boolean;
	private readonly canExactSg32: boolean;
	private readonly addPipe: GPUComputePipeline;
	private readonly addVec4Pipe: GPUComputePipeline;
	private readonly copyPipe: GPUComputePipeline;
	private readonly copyVec4Pipe: GPUComputePipeline;
	private readonly moePipes: GroupedMoePipelines | null;
	private readonly kstepMoePipes: KStepMoePipelines | null;
	private readonly q3MoePipes: Q3KStepPipelines | null;
	private readonly q25MoePipes: Q25KStepPipelines | null;
	private readonly specPipes: SpecVerifyPipelines;
	private readonly staticKvSconvPipe: GPUComputePipeline | null;
	private treeVerifyRes: TreeVerifyResources | null = null;
	private fa2PrefillPipes: InklingPrefillFa2Pipelines | null = null;
	private kv35Fa2PrefillPipes: InklingKv35PrefillFa2Pipelines | null = null;
	private kv35CopySlotsPipe: GPUComputePipeline | null = null;
	private q4PrefillF32Pipes: Q4PrefillGemmPipelines | null = null;
	private q4PrefillF16Pipes: Q4PrefillGemmPipelines | null = null;
	private q3PrefillF16Pipes: Q3PrefillF16Pipelines | null = null;
	private q3PrefillF32XPipes: Q3PrefillF16Pipelines | null = null;
	private q3PrefillRows4Pipes: Q3PrefillRows4Pipelines | null = null;
	private bf16PrefillGemmPipe: GPUComputePipeline | null = null;
	private prefillMoeStripPipe: GPUComputePipeline | null = null;
	private prefillAttnStripPipe: GPUComputePipeline | null = null;
	private routerWideSgPipe: GPUComputePipeline | null = null;
	private routerTopKParPipe: GPUComputePipeline | null = null;
	private buildTilesFastPipe: GPUComputePipeline | null = null;
	private buildTilesFastM32Pipe: GPUComputePipeline | null = null;
	private msgWidePipes: {
		prep: GPUComputePipeline;
		down: GPUComputePipeline;
		upMix: GPUComputePipeline;
		postNorm: GPUComputePipeline;
		postNormTiled: GPUComputePipeline;
		usesSg32: boolean;
	} | null = null;

	// Persistent state: 48 KV caches + 192 SConv states (96 KV + 96 H)
	private readonly visitCaches: SpecVisitCache[];
	private readonly kvConvStateBuf: GPUBuffer; // [96, 3, nKV]
	private readonly kvConvStageBuf: GPUBuffer; // [96, MAX_K, nKV]
	private readonly hConvStateBuf: GPUBuffer; // [96, 3, H]
	private readonly hConvStageBuf: GPUBuffer; // [96, MAX_K, H]

	// Scratch activation buffers (all sized for MAX_VERIFY_TOKENS = 8)
	private readonly maxBlocks = 12;
	private readonly tokensBuf: GPUBuffer;
	private readonly xCurBuf: GPUBuffer;
	private readonly xTmpBuf: GPUBuffer;
	private readonly residualBuf: GPUBuffer;
	private readonly preXBuf: GPUBuffer;
	private readonly blocksPoolBuf: GPUBuffer;
	private readonly prevStatesBuf: GPUBuffer;
	private readonly allMessagesBuf: GPUBuffer;
	private readonly msgHmBuf: GPUBuffer;
	private readonly msgZBuf: GPUBuffer;
	private readonly msgPartialsBuf: GPUBuffer;
	private readonly qkvMixedBuf: GPUBuffer;
	private readonly qkvNormedBuf: GPUBuffer;
	private readonly mlpInBuf: GPUBuffer;
	private readonly finalHiddenBuf: GPUBuffer;
	private readonly dummyNormBuf: GPUBuffer;
	private readonly fusedQgrsOutBuf: GPUBuffer;
	private readonly qgrsOutOffsetsF32: readonly [number, number, number, number, number, number];
	private readonly qProjSlice: BufferSlice;
	private readonly qPrepBuf: GPUBuffer;
	private readonly kv35PrepInBuf: GPUBuffer | null;
	private readonly gateProjSlice: BufferSlice;
	private readonly rProjSlice: BufferSlice;
	private readonly rPrepBuf: GPUBuffer;
	private readonly sinkProjSlice: BufferSlice;
	private readonly kvConvOutBuf: GPUBuffer;
	private readonly vConvOutOffsetF32: number;
	private readonly kConvOutBuf: BufferSlice;
	private readonly vConvOutBuf: BufferSlice;
	private readonly kDynWSlice: BufferSlice;
	private readonly vDynWSlice: BufferSlice;
	private pmBuf: GPUBuffer;
	private plBuf: GPUBuffer;
	private poBuf: GPUBuffer;
	private readonly attnOutBuf: GPUBuffer;
	private readonly routerLogitsBuf: GPUBuffer;
	private readonly routeIdsBuf: GPUBuffer;
	private readonly routeWeightsBuf: GPUBuffer;
	private readonly tilesBuf: GPUBuffer;
	private readonly indGateUpBuf: GPUBuffer;
	private readonly indDownBuf: GPUBuffer;
	private readonly moeMidBuf: GPUBuffer;
	private readonly moePairBuf: GPUBuffer;
	private readonly logitsBuf: GPUBuffer;
	private readonly argmaxChunkValBuf: GPUBuffer;
	private readonly argmaxChunkIdxBuf: GPUBuffer;
	private readonly acceptStateBuf: GPUBuffer;
	private readonly acceptReadBuf: GPUBuffer;
	/** Second readback slot: verifies alternate slots, so a K=1 verify can be submitted before the previous one is read. */
	private readonly acceptReadBufAlt: GPUBuffer;
	private verifyReadSlot = 0;
	/** Linear speculative verifies accept no draft after this token (0 = none), so the caches never run past a turn's end. */
	turnEndToken = 0;
	/** See `setSampling`. */
	private sampling: InklingSampling | null = null;
	private samplingSeq = 0;
	/** Sampled argmax pass 1 and its per-call params, built on the first sampled turn. */
	private sampledPass1: { pipe: GPUComputePipeline; params: GPUBuffer } | null = null;
	/** Position whose next token the last speculative verify left in `acceptStateBuf` (u32 index 2), or -1. */
	private gpuAnchorPos = -1;
	private readonly prefillForceBuf: GPUBuffer;
	private readonly dynParamsStride: number;
	private readonly dynParamsBuf: GPUBuffer;
	private readonly dynParamsStage: Uint8Array<ArrayBuffer>;
	private readonly dynParamsU32: Uint32Array;
	private readonly dynParamsF32: Float32Array;
	private readonly tokStage: Uint32Array<ArrayBuffer>;
	private readonly dynQrSlide: BufferSlice;
	private readonly dynQrGlob: BufferSlice;
	private readonly dynKvSlide: BufferSlice;
	private readonly dynKvGlob: BufferSlice;
	private readonly dynAttnSlide: BufferSlice;
	private readonly dynAttnGlob: BufferSlice;
	private readonly dynAccept: BufferSlice;
	private readonly kv35DynParamsStage: Uint8Array<ArrayBuffer> | null;
	private readonly dynKv35PrepSlide: BufferSlice | null;
	private readonly dynKv35PrepGlob: BufferSlice | null;
	private readonly dynKv35AttnSlide: BufferSlice | null;
	private readonly dynKv35AttnGlob: BufferSlice | null;
	private readonly bakedPlans = new Map<string, SpecBakedPlan>();
	// One plan per width for CPU metadata and two rotating GPU metadata slots.
	private static readonly MAX_TREE_BAKED_PLANS = 3 * DFLASH_TREE_MAX_WIDTH;
	private readonly treeBakedPlans = new Map<string, { mainOps: BakedDispatchOp[]; commitOps: BakedDispatchOp[] }>();
	private curVerifyWriteBuffers = 0;
	private curVerifyBgLookups = 0;
	private readonly tsQuerySet: GPUQuerySet | null;
	private readonly tsResolveBuf: GPUBuffer | null;
	private readonly tsReadBuf: GPUBuffer | null;
	private readonly tsReadBufAlt: GPUBuffer | null;
	private readonly tapBufs: Map<number, GPUBuffer>;
	private readonly uniformCache = new Map<string, GPUBuffer>();
	private readonly bgCache = new Map<string, GPUBindGroup>();
	private readonly bufIds = new WeakMap<GPUBuffer, number>();
	private readonly pipeIds = new WeakMap<GPUComputePipeline, number>();
	private nextResId = 1;

	// Specialize at pipeline creation. All logical row kernels call subgroupAdd in main with local id lid.
	private rowModule(code: string): GPUShaderModule {
		if (!this.nativeRowSums && code.includes("subgroupAdd(")) {
			code = code.replaceAll("subgroupAdd(", "specRowSum(lid, ") + SPEC_ROW_SUM_WGSL;
		}
		return this.device.createShaderModule({ code });
	}

	private constructor(
		device: GPUDevice,
		cfg: InklingRealConfig,
		bankBuffers: GPUBuffer[],
		resolveSlice: (name: string) => BufferSlice,
		readMetaBytes: (name: string) => Uint8Array,
		modes: Map<number, "nvfp4" | "mxfp8">,
		opts: InklingSpecEngineOptions,
		streamStats: SafetensorsStreamStats | null,
		bankPlan: GpuBankPlan | null = null,
		deferQ3Experts = false,
		preQuantized: PreQuantizedSpecWeights | null = null,
		onOwned?: (engine: InklingSpecEngine) => void,
	) {
		if (!device.features.has("subgroups")) {
			throw new Error("InklingSpecEngine requires WebGPU subgroups feature");
		}
		this.device = device;
		this.config = cfg;
		this.isPreQuantized = preQuantized !== null;
		if (preQuantized) this.ownedBuffers.push(...preQuantized.ownedBuffers);
		this.kvFormat = validateSpecKvFormat(opts.kvFormat, cfg.headDim);
		this.denseFormat = validateDenseFormat(opts.denseFormat);
		this.fuseAttnProjections =
			opts.fuseAttnProjections !== false && this.denseFormat !== "bf16" && cfg.hiddenSize % 64 === 0;
		this.singlePass = opts.singlePass !== false;
		this.useBakedPlan = opts.useBakedPlan !== false;
		this.useFusedRouterTiles = opts.useFusedRouterTiles !== false;
		this.useParSg32Router = opts.useParSg32Router !== false;
		this.useKBatchedMsgDown = opts.useKBatchedMsgDown !== false;
		this.useSplitMsgDown = opts.useSplitMsgDown === true;
		this.useSplitSmallRowGemm = opts.useSplitSmallRowGemm === true;
		this.useDirectQ3Moe = opts.useDirectQ3Moe !== false;
		this.verifySubmitChunks = opts.verifySubmitChunks ?? 1;
		this.wideSubmitChunks = opts.wideSubmitChunks ?? 8;
		this.useQ3FastTileM2 = opts.useQ3FastTileM2 === true;
		this.useQ3ExactTileM2 = opts.useQ3ExactTileM2 !== false;
		this.useFusedVerifyOps = opts.useFusedVerifyOps !== false;
		this.useWideFastAux = opts.useWideFastAux === true;
		this.useFusedMsgPrep = opts.useFusedMsgPrep === true;
		this.useFusedStaticKvSconv = opts.useFusedStaticKvSconv === true;
		this.useKv35FastAttnCore = opts.useKv35FastAttnCore !== false;
		this.useQ25FastTileM2 = opts.useQ25FastTileM2 !== false;
		this.useFastWidePrefill = opts.useFastWidePrefill !== false;
		this.useQ4PrefillF16 = opts.useQ4PrefillF16 === true;
		this.useQ3PrefillF16 = opts.useQ3PrefillF16 === true;
		this.useQ3PrefillF32X = opts.useQ3PrefillF32X === true;
		this.useQ3PrefillRows4 = opts.useQ3PrefillRows4 !== false;
		this.usePrefillMoeStripFusion = opts.usePrefillMoeStripFusion !== false;
		this.usePrefillAttnStripFusion = opts.usePrefillAttnStripFusion !== false;
		const aiSg = (device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }).adapterInfo;
		const sgMinSize = aiSg?.subgroupMinSize ?? 8;
		const sgMaxSize = aiSg?.subgroupMaxSize ?? 64;
		const hasSubgroupId =
			typeof navigator !== "undefined" &&
			Boolean((navigator as Navigator & { gpu?: { wgslLanguageFeatures?: ReadonlySet<string> } }).gpu?.wgslLanguageFeatures?.has("subgroup_id"));
		this.canMinSg8 = sgMinSize >= 8;
		this.nativeRowSums = sgMinSize === 32 && sgMaxSize === 32;
		this.canExactSg32 = hasSubgroupId && this.nativeRowSums;
		this.moeKernel = validateMoeKernel(opts.moeKernel);
		this.moeFormat = validateMoeFormat(opts.moeFormat);
		assertMoeConfigCompatible(this.moeFormat, this.moeKernel, cfg);
		this.bankPlan = bankPlan;
		this.maxGlobalPositions = opts.maxGlobalPositions ?? 256;
		if (!Number.isSafeInteger(this.maxGlobalPositions) || this.maxGlobalPositions < 1) {
			throw new RangeError("maxGlobalPositions must be a positive safe integer");
		}
		this.allocatedGlobalPositions = opts.initialGlobalPositions ?? this.maxGlobalPositions;
		if (!Number.isSafeInteger(this.allocatedGlobalPositions) || this.allocatedGlobalPositions < 1 ||
			this.allocatedGlobalPositions > this.maxGlobalPositions) {
			throw new RangeError("initialGlobalPositions must be a positive safe integer no greater than maxGlobalPositions");
		}
		this.messageGateDownPolicy = opts.messageGateDownPolicy ?? "stored_bf16";
		this.group = cfg.numAttentionHeads / cfg.numKeyValueHeads;
		this.hasTimestampQuery = device.features.has("timestamp-query");
		this.schedule = buildVisitSchedule(cfg);
		this.bankBuffers = bankBuffers;
		this.streamStats = streamStats;
		// Retain the partial owner in its factory before later allocations can throw.
		onOwned?.(this);

		const H = cfg.hiddenSize;
		const nQ = cfg.numAttentionHeads * cfg.headDim;
		const nKV = cfg.numKeyValueHeads * cfg.headDim;
		const nR = cfg.numAttentionHeads * cfg.dRel;
		const E = cfg.nRoutedExperts;
		const I = cfg.intermediateSize;
		const topK = cfg.numExpertsPerTok;
		const numLoop = cfg.loopEnd - cfg.loopStart;
		const maxK = MAX_VERIFY_TOKENS;

		const mkBuf = (size: number, usage: GPUBufferUsageFlags): GPUBuffer => {
			const b = device.createBuffer({ size: Math.max(4, alignUp4(size)), usage });
			this.ownedBuffers.push(b);
			return b;
		};
		const upBuf = (data: ArrayBufferView, usage: GPUBufferUsageFlags): GPUBuffer => {
			const ab = toOwnedArrayBuffer(data);
			const b = mkBuf(ab.byteLength, usage | GPUBufferUsage.COPY_DST);
			device.queue.writeBuffer(b, 0, ab);
			return b;
		};

		// Top-level weights
		const placeholderBuf = preQuantized ? mkBuf(4, GPUBufferUsage.STORAGE) : null;
		const resolveDenseSlice = (name: string): BufferSlice =>
			placeholderBuf ? { buffer: placeholderBuf, offset: 0, size: 4 } : resolveSlice(name);
		this.embedWeight = resolveSlice("model.llm.embed.weight");
		this.embedNormBf16 = resolveSlice("model.llm.embed_norm.weight");
		this.finalNormF32Buf = upBuf(decodeBf16ToF32(readMetaBytes("model.llm.norm.weight")), GPUBufferUsage.STORAGE);
		this.outputQuery = resolveSlice("model.llm.attn_res.output_query");
		this.unembedWeight = resolveDenseSlice("model.llm.unembed.weight");
		this.messageQueriesBuf = upBuf(
			extractInklingMessageQueries(
				f32BytesToF32(readMetaBytes("model.llm.middle_cycle_cross_pass_queries")),
				f32BytesToF32(readMetaBytes("model.llm.middle_cycle_cross_pass_kv_queries")),
				numLoop,
				H,
			),
			GPUBufferUsage.STORAGE,
		);

		const concatBytes = (arrs: Uint8Array[]): Uint8Array => {
			const tot = arrs.reduce((a, b) => a + b.byteLength, 0);
			const out = new Uint8Array(tot);
			let off = 0;
			for (const x of arrs) {
				out.set(x, off);
				off += x.byteLength;
			}
			return out;
		};

		// Per-layer weights
		this.layers = [];
		for (let i = 0; i < cfg.numHiddenLayers; i++) {
			const sliding = isSlidingLayer(cfg, i);
			const mode = modes.get(i)!;
			const p = `model.llm.layers.${i}`;
			const relExt = sliding ? cfg.slidingWindowSize : cfg.relExtent;

			let attnNormF32Buf: GPUBuffer;
			let qkvNormBf16Buf: GPUBuffer | null = null;
			if (sliding) {
				const raw = readMetaBytes(`${p}.attn_norm.weight`);
				attnNormF32Buf = upBuf(decodeBf16ToF32(raw), GPUBufferUsage.STORAGE);
				qkvNormBf16Buf = upBuf(raw, GPUBufferUsage.STORAGE);
			} else {
				const stacked = concatBytes([
					readMetaBytes(`${p}.q_input_norm.weight`),
					readMetaBytes(`${p}.k_input_norm.weight`),
					readMetaBytes(`${p}.v_input_norm.weight`),
				]);
				attnNormF32Buf = upBuf(decodeBf16ToF32(stacked), GPUBufferUsage.STORAGE);
				qkvNormBf16Buf = upBuf(stacked, GPUBufferUsage.STORAGE);
			}

			let ctrl3DownBuf: GPUBuffer | null = null;
			let ctrl3ForgetBuf: GPUBuffer | null = null;
			let ctrl3GainBuf: GPUBuffer | null = null;
			let ctrlMlpDownBuf: GPUBuffer | null = null;
			let ctrlMlpForgetBuf: GPUBuffer | null = null;
			let ctrlMlpGainBuf: GPUBuffer | null = null;
			if (isLoopLayer(cfg, i)) {
				ctrl3DownBuf = upBuf(
					concatBytes([
						readMetaBytes(`${p}.controllers.attn.down_weight`),
						readMetaBytes(`${p}.controllers.k.down_weight`),
						readMetaBytes(`${p}.controllers.v.down_weight`),
					]),
					GPUBufferUsage.STORAGE,
				);
				ctrl3ForgetBuf = upBuf(
					concatBytes([
						readMetaBytes(`${p}.controllers.attn.forget_weight`),
						readMetaBytes(`${p}.controllers.k.forget_weight`),
						readMetaBytes(`${p}.controllers.v.forget_weight`),
					]),
					GPUBufferUsage.STORAGE,
				);
				ctrl3GainBuf = upBuf(
					concatBytes([
						readMetaBytes(`${p}.controllers.attn.gain_weight`),
						readMetaBytes(`${p}.controllers.k.gain_weight`),
						readMetaBytes(`${p}.controllers.v.gain_weight`),
					]),
					GPUBufferUsage.STORAGE,
				);
				ctrlMlpDownBuf = upBuf(readMetaBytes(`${p}.controllers.mlp.down_weight`), GPUBufferUsage.STORAGE);
				ctrlMlpForgetBuf = upBuf(readMetaBytes(`${p}.controllers.mlp.forget_weight`), GPUBufferUsage.STORAGE);
				ctrlMlpGainBuf = upBuf(readMetaBytes(`${p}.controllers.mlp.gain_weight`), GPUBufferUsage.STORAGE);
			}

			let w13ExpertScalesBuf: GPUBuffer | null = null;
			let w2ExpertScalesBuf: GPUBuffer | null = null;
			let w13ExpertScalesKey = "";
			let w2ExpertScalesKey = "";
			if (!preQuantized && mode === "nvfp4") {
				const amax13 = f32BytesToF32(readMetaBytes(`${p}.mlp.experts.w13_weight_amax`));
				const den13 = f32BytesToF32(readMetaBytes(`${p}.mlp.experts.w13_weight_outer_scale_denominator`))[0]!;
				const amax2 = f32BytesToF32(readMetaBytes(`${p}.mlp.experts.w2_weight_amax`));
				const den2 = f32BytesToF32(readMetaBytes(`${p}.mlp.experts.w2_weight_outer_scale_denominator`))[0]!;
				const sc13 = Float32Array.from(amax13, (v) => v / den13);
				const sc2 = Float32Array.from(amax2, (v) => v / den2);
				w13ExpertScalesBuf = upBuf(sc13, GPUBufferUsage.STORAGE);
				w2ExpertScalesBuf = upBuf(sc2, GPUBufferUsage.STORAGE);
				w13ExpertScalesKey = Array.from(new Uint32Array(sc13.buffer, sc13.byteOffset, sc13.length), (u) => u.toString(16)).join(",");
				w2ExpertScalesKey = Array.from(new Uint32Array(sc2.buffer, sc2.byteOffset, sc2.length), (u) => u.toString(16)).join(",");
			}

			const relProj = decodeBf16ToF32(readMetaBytes(`${p}.attn.rel_logits_proj.proj`));
			const qScale = decodeBf16ToF32(readMetaBytes(`${p}.attn.q_l2_clip.scale`));
			const relScale = decodeBf16ToF32(readMetaBytes(`${p}.attn.rel_l2_clip.scale`));
			this.layers.push({
				isSliding: sliding,
				mode,
				relExtent: relExt,
				attnQuery: i > 0 ? resolveSlice(`model.llm.attn_res.attn_queries.${i - 1}`) : null,
				mlpQuery: resolveSlice(`model.llm.attn_res.mlp_queries.${i}`),
				attnNormBf16: sliding ? resolveSlice(`${p}.attn_norm.weight`) : null,
				attnNormF32Buf,
				mlpNormF32Buf: upBuf(decodeBf16ToF32(readMetaBytes(`${p}.mlp_norm.weight`)), GPUBufferUsage.STORAGE),
				qkvNormBf16Buf,
				mlpNormBf16: resolveSlice(`${p}.mlp_norm.weight`),
				wq: resolveDenseSlice(`${p}.attn.wq_du.weight`),
				wGate: resolveDenseSlice(`${p}.attn.gate_attn.weight`),
				wr: resolveDenseSlice(`${p}.attn.wr_du.weight`),
				wSink: resolveDenseSlice(`${p}.attn.attn_sink_proj.weight`),
				wk: resolveDenseSlice(`${p}.attn.wk_dv.weight`),
				wv: resolveDenseSlice(`${p}.attn.wv_dv.weight`),
				wo: resolveDenseSlice(`${p}.attn.wo_ud.weight`),
				qScaleF32Buf: upBuf(qScale, GPUBufferUsage.STORAGE),
				relScaleF32Buf: upBuf(relScale, GPUBufferUsage.STORAGE),
				prepScalesF32Buf:
					this.kvFormat === "kv35_hadamard" ? upBuf(packPrepScales(qScale, relScale), GPUBufferUsage.STORAGE) : null,
				relTableF32Buf: upBuf(transposeRelProj(relProj, cfg.dRel, relExt), GPUBufferUsage.STORAGE),
				attnSconvW: resolveSlice(`${p}.attn_sconv.weight`),
				mlpSconvW: resolveSlice(`${p}.mlp_sconv.weight`),
				kSconvStaticW: sliding ? resolveSlice(`${p}.attn.k_sconv.weight`) : null,
				vSconvStaticW: sliding ? resolveSlice(`${p}.attn.v_sconv.weight`) : null,
				kDynStaticW: sliding ? null : resolveSlice(`${p}.attn.k_sconv.static_w`),
				kDynProj: sliding ? null : resolveDenseSlice(`${p}.attn.k_sconv.weight_proj`),
				vDynStaticW: sliding ? null : resolveSlice(`${p}.attn.v_sconv.static_w`),
				vDynProj: sliding ? null : resolveDenseSlice(`${p}.attn.v_sconv.weight_proj`),
				ctrl3DownBuf,
				ctrl3ForgetBuf,
				ctrl3GainBuf,
				ctrlMlpDownBuf,
				ctrlMlpForgetBuf,
				ctrlMlpGainBuf,
				routerWeight: resolveSlice(`${p}.mlp.gate.weight`),
				routerBias: resolveSlice(`${p}.mlp.gate.bias`),
				...(deferQ3Experts || preQuantized !== null
					? {}
					: {
							w13Weight: resolveSlice(`${p}.mlp.experts.w13_weight`),
							w13Scales: resolveSlice(`${p}.mlp.experts.w13_weight_scale`),
							w2Weight: resolveSlice(`${p}.mlp.experts.w2_weight`),
							w2Scales: resolveSlice(`${p}.mlp.experts.w2_weight_scale`),
						}),
				w13ExpertScalesBuf,
				w13ExpertScalesKey,
				w2ExpertScalesBuf,
				w2ExpertScalesKey,
			});
		}

		// Pipelines
		const mkPipe = (label: string, code: string) =>
			device.createComputePipeline({
				label,
				layout: "auto",
				compute: { module: this.rowModule(code), entryPoint: "main" },
			});

		this.embedNormPipe = mkPipe("spec_embed_norm", SPEC_EMBED_NORM_WGSL);
		this.rmsNormBf16Pipe = mkPipe("spec_rmsnorm_bf16", SPEC_RMSNORM_BF16_WGSL);
		this.attnResPipe = mkPipe("spec_attn_res", SPEC_ATTN_RES_WGSL);
		const useFastAttnRes = this.canExactSg32 && H % 4 === 0;
		this.attnResCurPipe = mkPipe(
			"spec_attn_res_cur",
			useFastAttnRes ? specAttnResCurFastWGSL(false) : SPEC_ATTN_RES_CUR_WGSL,
		);
		const fuseMsgPrep = this.useFusedMsgPrep && cfg.gateRank > 0 && numLoop > 0 && H <= 2560 && H % 4 === 0;
		this.attnResHNormPipe = fuseMsgPrep
			? mkPipe("spec_attn_res_hnorm", useFastAttnRes ? specAttnResCurFastWGSL(true) : specAttnResCurWGSL(true))
			: null;
		this.msgNormPipe = fuseMsgPrep
			? mkPipe("spec_msg_norm", useFastAttnRes ? SPEC_MSG_NORM_FAST_WGSL : SPEC_MSG_NORM_WGSL)
			: null;
		this.crossPassPipe = mkPipe(
			"spec_cross_pass",
			useFastAttnRes ? SPEC_CROSS_PASS_FAST_WGSL : SPEC_CROSS_PASS_WGSL,
		);
		this.msgPrepPipe = mkPipe(
			"spec_msg_prep",
			useFastAttnRes ? specMsgPrepFastWGSL(false) : SPEC_MSG_PREP_WGSL,
		);
		this.msgDownPipe = mkPipe("spec_msg_down", SPEC_MSG_DOWN_WGSL);
		this.msgUpMixPipe = mkPipe("spec_msg_up_mix", SPEC_MSG_UP_MIX_WGSL);
		this.msgPostNormPipe = mkPipe("spec_msg_post_norm", SPEC_MSG_POST_NORM_WGSL);
		this.prepQrPipe = mkPipe("spec_prep_qr", SPEC_PREP_QR_WGSL);
		if (this.kvFormat === "kv35_hadamard") {
			const adapterInfo = (
				device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }
			).adapterInfo;
			this.kv35SubgroupsActive =
				opts.forceWorkgroupFallback !== true &&
				adapterInfo?.subgroupMinSize === 32 &&
				adapterInfo?.subgroupMaxSize === 32;
			this.kv35PackPrepPipe = mkPipe("spec_pack_kv35_prep", SPEC_PACK_KV35_PREP_WGSL);
			this.kv35Pipes = createInklingKv35MultiPipelines(
				device,
				this.group,
				undefined,
				this.kv35SubgroupsActive,
				opts.kv35SharedAttention !== false,
			);
			this.kv35SharedGlobal = this.kv35Pipes.sharedPartials !== null && this.kv35Pipes.parallelCombine !== null;
			this.prepKvPipe = null;
			this.verifyPartialPipe = null;
			this.verifyCombinePipe = null;
		} else {
			this.kv35SubgroupsActive = false;
			this.kv35SharedGlobal = false;
			this.kv35PackPrepPipe = null;
			this.kv35Pipes = null;
			this.prepKvPipe = mkPipe(`spec_prep_kv_${this.kvFormat}`, specPrepKvWGSL(this.kvFormat));
			this.verifyPartialPipe = mkPipe(
				`spec_verify_partial_g${this.group}_${this.kvFormat}`,
				dsparkVerifyPartialWGSL(this.group, this.kvFormat, 2, this.canExactSg32 && device.features.has("subgroups")),
			);
			this.verifyCombinePipe = mkPipe(`spec_verify_combine_g${this.group}`, specVerifyCombineWGSL(this.group));
		}
		this.routerTopKPipe = mkPipe("spec_router_topk", SPEC_ROUTER_TOPK_WGSL);
		this.addPipe = mkPipe("spec_add", SPEC_ADD_WGSL);
		this.addVec4Pipe = mkPipe("spec_add_vec4", SPEC_ADD_VEC4_WGSL);
		this.copyPipe = mkPipe("spec_copy", SPEC_COPY_WGSL);
		this.copyVec4Pipe = mkPipe("spec_copy_vec4", SPEC_COPY_VEC4_WGSL);
		this.moePipes =
			this.moeFormat === "native" && this.moeKernel === "grouped"
				? createGroupedMoePipelines(device, {
						gateCap: cfg.mlpGateSoftcap,
						upCap: cfg.mlpUpSoftcap,
					})
				: null;
		this.kstepMoePipes =
			this.moeFormat === "native" && this.moeKernel === "kstep"
				? createKStepMoePipelines(device, {
						gateCap: cfg.mlpGateSoftcap,
						upCap: cfg.mlpUpSoftcap,
						forceWorkgroupFallback: opts.forceWorkgroupFallback,
					})
				: null;
		this.q3MoePipes =
			this.moeFormat === "q3"
				? createQ3KStepPipelines(device, {
						gateCap: cfg.mlpGateSoftcap,
						upCap: cfg.mlpUpSoftcap,
						forceWorkgroupFallback: opts.forceWorkgroupFallback,
					})
				: null;
		if (this.useQ3PrefillRows4 && this.q3MoePipes?.usesSubgroups && this.canExactSg32) {
			// Compiles while the weights load; prefillWide keeps the stock kernels until it is ready (or if it fails).
			createQ3PrefillRows4Pipelines(device, { gateCap: cfg.mlpGateSoftcap, upCap: cfg.mlpUpSoftcap }).then(
				(pipes) => {
					if (!this.destroyed) this.q3PrefillRows4Pipes = pipes;
				},
				() => {},
			);
		}
		this.useQ3CoalescedG16 = opts.useQ3CoalescedG16 === true;
		this.q25MoePipes =
			this.moeFormat === "q25"
				? createQ25KStepPipelines(device, {
						gateCap: cfg.mlpGateSoftcap,
						upCap: cfg.mlpUpSoftcap,
						forceWorkgroupFallback: opts.forceWorkgroupFallback,
					})
				: null;
		this.specPipes = createSpecVerifyPipelines(device);
		this.staticKvSconvPipe = this.useFusedStaticKvSconv ? mkPipe("spec_sconv_static_kv", SPEC_STATIC_KV_SCONV_WGSL) : null;
		this.stateSnapshots = new InklingStateSnapshots(device, "InklingSpecEngine");

		// 48 Visit KV caches with zero-copy ring-safe capacity (window + MAX_K). Decode state (KV + conv states) is also
		// copied by captureState/restoreState, hence COPY_SRC.
		const stateUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
		const totalVisits = this.schedule.length;
		this.visitCaches = new Array<SpecVisitCache>(totalVisits);
		for (const step of this.schedule) {
			const ring = step.isSliding ? cfg.slidingWindowSize + maxK : 0;
			const slots = step.isSliding ? ring : this.allocatedGlobalPositions;
			const [slotA, slotB] = this.makeKvBuffers(slots);
			this.ownedBuffers.push(slotA, slotB);
			this.visitCaches[step.cacheIdx] = {
				isSliding: step.isSliding,
				ring,
				slots,
				slotA,
				slotB,
				prepQrParamsBuf: mkBuf(
					this.kvFormat === "kv35_hadamard" ? 48 + 16 * KV35_MULTI_MAX_TOKENS : 32,
					GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
				),
				prepKvParamsBuf: mkBuf(32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST),
				attnParamsBuf: mkBuf(
					this.kvFormat === "kv35_hadamard" ? 64 + 16 * KV35_MULTI_MAX_TOKENS : 48,
					GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
				),
				moePlanParamsBuf: mkBuf(32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST),
			};
		}

		// 192 SConv states (96 KV convs + 96 H convs) + non-destructive K-step staging
		const numKvConvs = totalVisits * 2;
		const numHConvs = totalVisits * 2;
		this.kvConvStateBuf = mkBuf(numKvConvs * 3 * nKV * 4, stateUsage);
		this.kvConvStageBuf = mkBuf(numKvConvs * maxK * nKV * 4, GPUBufferUsage.STORAGE);
		this.hConvStateBuf = mkBuf(numHConvs * 3 * H * 4, stateUsage);
		this.hConvStageBuf = mkBuf(numHConvs * maxK * H * 4, GPUBufferUsage.STORAGE);

		// Activation scratch buffers
		const maxChunks = this.attentionScratchChunks(this.allocatedGlobalPositions);
		const maxTilesBytes = Math.max(
			maxGroupedTiles(maxK, topK, E) * EXPERT_TILE_BYTES,
			maxKStepTiles(maxK, topK, E) * KSTEP_EXPERT_TILE_BYTES,
			maxQ3M2Tiles(maxK, topK, E) * KSTEP_EXPERT_TILE_BYTES,
		);

		this.tokensBuf = mkBuf(maxK * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
		this.xCurBuf = mkBuf(maxK * H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
		this.xTmpBuf = mkBuf(maxK * H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
		this.residualBuf = mkBuf(maxK * H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
		this.preXBuf = mkBuf(maxK * H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
		this.blocksPoolBuf = mkBuf(this.maxBlocks * maxK * H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
		this.prevStatesBuf = mkBuf(this.maxBlocks * maxK * H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
		this.allMessagesBuf = mkBuf(maxK * numLoop * 4 * H * 4, GPUBufferUsage.STORAGE);
		this.msgNormBuf = fuseMsgPrep ? mkBuf(maxK * numLoop * 4 * H * 4, GPUBufferUsage.STORAGE) : null;
		this.msgHmBuf = mkBuf(maxK * 3 * 2 * H * 4, GPUBufferUsage.STORAGE);
		this.msgZBuf = mkBuf(maxK * 3 * cfg.gateRank * 4, GPUBufferUsage.STORAGE);
		this.msgPartialsBuf = mkBuf(maxK * 3 * Math.ceil(H / 128) * 4, GPUBufferUsage.STORAGE);
		this.qkvMixedBuf = mkBuf(3 * maxK * H * 4, GPUBufferUsage.STORAGE);
		this.qkvNormedBuf = mkBuf(3 * maxK * H * 4, GPUBufferUsage.STORAGE);
		this.mlpInBuf = mkBuf(maxK * H * 4, GPUBufferUsage.STORAGE);
		this.finalHiddenBuf = mkBuf(maxK * H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
		this.dummyNormBuf = mkBuf(3 * H * 4, GPUBufferUsage.STORAGE);
		const nDyn = cfg.numKeyValueHeads * cfg.sconvKernelSize;
		const alignF32 = Math.max(256, device.limits.minStorageBufferOffsetAlignment) >> 2;
		const alignUpF32 = (n: number) => Math.ceil(n / alignF32) * alignF32;
		const qOffF32 = 0;
		const gateOffF32 = alignUpF32(qOffF32 + maxK * nQ);
		const rOffF32 = alignUpF32(gateOffF32 + maxK * nQ);
		const sinkOffF32 = alignUpF32(rOffF32 + maxK * nR);
		const kDynOffF32 = alignUpF32(sinkOffF32 + maxK * cfg.numAttentionHeads);
		const vDynOffF32 = alignUpF32(kDynOffF32 + maxK * nDyn);
		this.qgrsOutOffsetsF32 = [qOffF32, gateOffF32, rOffF32, sinkOffF32, kDynOffF32, vDynOffF32];
		this.fusedQgrsOutBuf = mkBuf((vDynOffF32 + maxK * nDyn) * 4, GPUBufferUsage.STORAGE);
		this.qProjSlice = { buffer: this.fusedQgrsOutBuf, offset: qOffF32 * 4, size: alignUp4(maxK * nQ * 4) };
		this.qPrepBuf = mkBuf(maxK * nQ * 4, GPUBufferUsage.STORAGE);
		this.kv35PrepInBuf =
			this.kvFormat === "kv35_hadamard" ? mkBuf(maxK * (nQ + 2 * nKV + nR) * 4, GPUBufferUsage.STORAGE) : null;
		this.gateProjSlice = { buffer: this.fusedQgrsOutBuf, offset: gateOffF32 * 4, size: alignUp4(maxK * nQ * 4) };
		this.rProjSlice = { buffer: this.fusedQgrsOutBuf, offset: rOffF32 * 4, size: alignUp4(maxK * nR * 4) };
		this.rPrepBuf = mkBuf(maxK * nR * 4, GPUBufferUsage.STORAGE);
		this.sinkProjSlice = {
			buffer: this.fusedQgrsOutBuf,
			offset: sinkOffF32 * 4,
			size: alignUp4(maxK * cfg.numAttentionHeads * 4),
		};
		this.vConvOutOffsetF32 = alignUpF32(maxK * nKV);
		this.kvConvOutBuf = mkBuf((this.vConvOutOffsetF32 + maxK * nKV) * 4, GPUBufferUsage.STORAGE);
		this.kConvOutBuf = { buffer: this.kvConvOutBuf, offset: 0, size: alignUp4(maxK * nKV * 4) };
		this.vConvOutBuf = { buffer: this.kvConvOutBuf, offset: this.vConvOutOffsetF32 * 4, size: alignUp4(maxK * nKV * 4) };
		this.kDynWSlice = { buffer: this.fusedQgrsOutBuf, offset: kDynOffF32 * 4, size: alignUp4(maxK * nDyn * 4) };
		this.vDynWSlice = { buffer: this.fusedQgrsOutBuf, offset: vDynOffF32 * 4, size: alignUp4(maxK * nDyn * 4) };
		const [pmBuf, plBuf, poBuf] = this.makeAttentionScratch(maxChunks);
		this.pmBuf = pmBuf;
		this.plBuf = plBuf;
		this.poBuf = poBuf;
		this.ownedBuffers.push(pmBuf, plBuf, poBuf);
		this.attnOutBuf = mkBuf(maxK * nQ * 4, GPUBufferUsage.STORAGE);
		this.routerLogitsBuf = mkBuf(maxK * E * 4, GPUBufferUsage.STORAGE);
		this.routeIdsBuf = mkBuf(maxK * topK * 4, GPUBufferUsage.STORAGE);
		this.routeWeightsBuf = mkBuf(maxK * topK * 4, GPUBufferUsage.STORAGE);
		this.tilesBuf = mkBuf(maxTilesBytes, GPUBufferUsage.STORAGE);
		this.indGateUpBuf = mkBuf(12, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT);
		this.indDownBuf = mkBuf(12, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT);
		this.moeMidBuf = mkBuf(maxK * topK * I * 4, GPUBufferUsage.STORAGE);
		this.moePairBuf = mkBuf(maxK * topK * H * 4, GPUBufferUsage.STORAGE);
		this.logitsBuf = mkBuf(maxK * cfg.unpaddedVocabSize * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
		this.argmaxChunkValBuf = mkBuf(maxK * SPEC_ARGMAX_CHUNKS * 4, GPUBufferUsage.STORAGE);
		this.argmaxChunkIdxBuf = mkBuf(maxK * SPEC_ARGMAX_CHUNKS * 4, GPUBufferUsage.STORAGE);
		this.acceptStateBuf = mkBuf(
			SPEC_ACCEPT_STATE_U32S * 4,
			GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
		);
		this.acceptReadBuf = mkBuf(SPEC_ACCEPT_STATE_U32S * 4, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
		this.acceptReadBufAlt = mkBuf(SPEC_ACCEPT_STATE_U32S * 4, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
		const prefillForceTable = new Uint32Array(maxK * 2);
		for (let k = 1; k <= maxK; k++) {
			prefillForceTable[(k - 1) * 2] = k - 1;
			prefillForceTable[(k - 1) * 2 + 1] = k;
		}
		this.prefillForceBuf = upBuf(prefillForceTable, GPUBufferUsage.COPY_SRC);
		this.dynParamsStride = Math.max(256, device.limits.minUniformBufferOffsetAlignment ?? 256);
		this.dynParamsBuf = mkBuf(7 * this.dynParamsStride, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
		const dynAb = new ArrayBuffer(7 * this.dynParamsStride);
		this.dynParamsStage = new Uint8Array(dynAb);
		this.dynParamsU32 = new Uint32Array(dynAb);
		this.dynParamsF32 = new Float32Array(dynAb);
		this.tokStage = new Uint32Array(new ArrayBuffer(maxK * 4));
		this.dynQrSlide = { buffer: this.dynParamsBuf, offset: 0 * this.dynParamsStride, size: 32 };
		this.dynQrGlob = { buffer: this.dynParamsBuf, offset: 1 * this.dynParamsStride, size: 32 };
		this.dynKvSlide = { buffer: this.dynParamsBuf, offset: 2 * this.dynParamsStride, size: 32 };
		this.dynKvGlob = { buffer: this.dynParamsBuf, offset: 3 * this.dynParamsStride, size: 32 };
		this.dynAttnSlide = { buffer: this.dynParamsBuf, offset: 4 * this.dynParamsStride, size: 48 };
		this.dynAttnGlob = { buffer: this.dynParamsBuf, offset: 5 * this.dynParamsStride, size: 48 };
		this.dynAccept = { buffer: this.dynParamsBuf, offset: 6 * this.dynParamsStride, size: 16 };
		if (this.kvFormat === "kv35_hadamard") {
			const alignment = Math.max(256, device.limits.minUniformBufferOffsetAlignment ?? 256);
			const stride = Math.ceil((64 + 16 * KV35_MULTI_MAX_TOKENS) / alignment) * alignment;
			const buffer = mkBuf(4 * stride, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
			this.kv35DynParamsStage = new Uint8Array(new ArrayBuffer(4 * stride));
			this.dynKv35PrepSlide = { buffer, offset: 0 * stride, size: 48 + 16 * KV35_MULTI_MAX_TOKENS };
			this.dynKv35PrepGlob = { buffer, offset: 1 * stride, size: 48 + 16 * KV35_MULTI_MAX_TOKENS };
			this.dynKv35AttnSlide = { buffer, offset: 2 * stride, size: 64 + 16 * KV35_MULTI_MAX_TOKENS };
			this.dynKv35AttnGlob = { buffer, offset: 3 * stride, size: 64 + 16 * KV35_MULTI_MAX_TOKENS };
		} else {
			this.kv35DynParamsStage = null;
			this.dynKv35PrepSlide = null;
			this.dynKv35PrepGlob = null;
			this.dynKv35AttnSlide = null;
			this.dynKv35AttnGlob = null;
		}
		if (this.hasTimestampQuery) {
			// One begin/end pair per submitted piece of a verify step (verifySubmitChunks is at most 16).
			this.tsQuerySet = device.createQuerySet({ type: "timestamp", count: 32 });
			this.tsResolveBuf = mkBuf(256, GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC);
			this.tsReadBuf = mkBuf(256, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
			this.tsReadBufAlt = mkBuf(256, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
		} else {
			this.tsQuerySet = null;
			this.tsResolveBuf = null;
			this.tsReadBuf = null;
			this.tsReadBufAlt = null;
		}

		this.tapBufs = new Map();
		for (const v of cfg.targetLayerIds) {
			this.tapBufs.set(v, mkBuf(maxK * H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC));
		}
		if (preQuantized) {
			try {
				const requireDense = (name: string): QuantizedSpecWeight => {
					const q = preQuantized.denseByName.get(name);
					if (!q) throw new RangeError(`Pre-quantized spec pack missing dense tensor ${name}`);
					return q;
				};
				this.quantWeights.set(this.unembedWeight, requireDense("model.llm.unembed.weight"));
				for (let i = 0; i < this.layers.length; i++) {
					const ly = this.layers[i]!;
					const p = `model.llm.layers.${i}`;
					if (this.fuseAttnProjections && preQuantized.fusedAttnByLayer) {
						this.fusedAttnWeights.set(ly, preQuantized.fusedAttnByLayer[i]!);
					} else {
						this.quantWeights.set(ly.wq, requireDense(`${p}.attn.wq_du.weight`));
						this.quantWeights.set(ly.wGate, requireDense(`${p}.attn.gate_attn.weight`));
						this.quantWeights.set(ly.wr, requireDense(`${p}.attn.wr_du.weight`));
						this.quantWeights.set(ly.wSink, requireDense(`${p}.attn.attn_sink_proj.weight`));
						this.quantWeights.set(ly.wk, requireDense(`${p}.attn.wk_dv.weight`));
						this.quantWeights.set(ly.wv, requireDense(`${p}.attn.wv_dv.weight`));
						if (ly.kDynProj) this.quantWeights.set(ly.kDynProj, requireDense(`${p}.attn.k_sconv.weight_proj`));
						if (ly.vDynProj) this.quantWeights.set(ly.vDynProj, requireDense(`${p}.attn.v_sconv.weight_proj`));
					}
					this.quantWeights.set(ly.wo, requireDense(`${p}.attn.wo_ud.weight`));
					if (this.moeFormat === "q25") {
						const ex = preQuantized.q25ExpertsByLayer?.[i];
						if (!ex) throw new RangeError(`Pre-quantized spec pack missing Q25 experts for layer ${i}`);
						ly.q25W13 = ex.w13;
						ly.q25W2 = ex.w2;
					} else {
						const ex = preQuantized.q3ExpertsByLayer?.[i];
						if (!ex) throw new RangeError(`Pre-quantized spec pack missing Q3 experts for layer ${i}`);
						ly.q3W13 = ex.w13;
						ly.q3W2 = ex.w2;
					}
				}
			} catch (err) {
				destroyResourceSafely(this);
				throw err;
			}
		} else if (
			this.denseFormat !== "bf16" ||
			((this.moeFormat === "q3" || this.moeFormat === "q25") && !deferQ3Experts)
		) {
			try {
				if (this.denseFormat !== "bf16") {
					this.initDenseQuantProjections(this.denseFormat);
				}
				if (this.moeFormat === "q3" && !deferQ3Experts) {
					this.initQ3ExpertsInMemory();
				} else if (this.moeFormat === "q25" && !deferQ3Experts) {
					this.initQ25ExpertsInMemory();
				}
			} catch (err) {
				destroyResourceSafely(this);
				throw err;
			}
		}
		this.recordPeak();
	}

	private recordPeak(extraBytes = 0): void {
		let live = extraBytes;
		for (const b of this.ownedBuffers) live += b.size;
		for (const b of this.bankBuffers) {
			if (!this.releasedBankBuffers.has(b)) live += b.size;
		}
		if (live > this._peakGpuBufferBytes) this._peakGpuBufferBytes = live;
	}

	/** GPU re-quantize all in-memory NVFP4/MXFP8 experts to Q3_G64 (deduplicating shared rig slices). */
	private initQ3ExpertsInMemory(): void {
		const pipes = this.q3MoePipes;
		if (!pipes) return;
		const t0 = performance.now();
		const cfg = this.config;
		const E = cfg.nRoutedExperts;
		const I = cfg.intermediateSize;
		const H = cfg.hiddenSize;
		const enc = this.device.createCommandEncoder({ label: "spec_load_experts" });
		const pass = enc.beginComputePass();
		const dedup = new Map<string, Q3ExpertBuffers>();
		const requant = (
			mode: "nvfp4" | "mxfp8",
			wSlice: BufferSlice,
			sSlice: BufferSlice,
			expertScalesBuf: GPUBuffer | null,
			expertScalesKey: string,
			rowsPerExpert: number,
			cols: number,
		): Q3ExpertBuffers => {
			const key = `${mode}:${this.resId(wSlice.buffer)}:${wSlice.offset}:${this.resId(sSlice.buffer)}:${sSlice.offset}:${expertScalesKey}:${rowsPerExpert}:${cols}`;
			const existing = dedup.get(key);
			if (existing) return existing;
			const req = q3RequantDispatch(mode, E, rowsPerExpert, cols);
			const lo = this.device.createBuffer({ size: Math.max(4, alignUp4(req.loBytes)), usage: GPUBufferUsage.STORAGE });
			this.ownedBuffers.push(lo);
			const hi = this.device.createBuffer({ size: Math.max(4, alignUp4(req.hiBytes)), usage: GPUBufferUsage.STORAGE });
			this.ownedBuffers.push(hi);
			const scales = this.device.createBuffer({ size: Math.max(4, alignUp4(req.scalesBytes)), usage: GPUBufferUsage.STORAGE });
			this.ownedBuffers.push(scales);
			const uBuf = this.getUniform(`q3_req_${mode}_${rowsPerExpert}_${cols}`, req.uniform);
			const pipe = mode === "nvfp4" ? pipes.nvfp4ToQ3 : pipes.mxfp8ToQ3;
			const entries: [number, GPUBuffer | BufferSlice][] =
				mode === "nvfp4"
					? [[0, wSlice], [1, sSlice], [2, expertScalesBuf!], [3, lo], [4, hi], [5, scales], [6, uBuf]]
					: [[0, wSlice], [1, sSlice], [2, lo], [3, hi], [4, scales], [5, uBuf]];
			pass.setPipeline(pipe);
			pass.setBindGroup(0, this.bg(pipe, entries));
			pass.dispatchWorkgroups(req.wgX, req.wgY);
			const out: Q3ExpertBuffers = { lo, hi, scales };
			dedup.set(key, out);
			return out;
		};
		for (const ly of this.layers) {
			if (!ly.w13Weight || !ly.w13Scales || !ly.w2Weight || !ly.w2Scales) {
				throw new Error("Missing raw expert weight slices for in-memory Q3 re-quantization");
			}
			ly.q3W13 = requant(ly.mode, ly.w13Weight, ly.w13Scales, ly.w13ExpertScalesBuf, ly.w13ExpertScalesKey, 2 * I, H);
			ly.q3W2 = requant(ly.mode, ly.w2Weight, ly.w2Scales, ly.w2ExpertScalesBuf, ly.w2ExpertScalesKey, H, I);
		}
		pass.end();
		this.device.queue.submit([enc.finish()]);
		this.expertRequantMs = performance.now() - t0;
		this.recordPeak();
	}

	/** GPU re-quantize all in-memory NVFP4/MXFP8 experts to Q25_G64 (deduplicating shared rig slices). */
	private initQ25ExpertsInMemory(): void {
		const pipes = this.q25MoePipes;
		if (!pipes) return;
		const t0 = performance.now();
		const cfg = this.config;
		const E = cfg.nRoutedExperts;
		const I = cfg.intermediateSize;
		const H = cfg.hiddenSize;
		const enc = this.device.createCommandEncoder({ label: "spec_load_experts" });
		const pass = enc.beginComputePass();
		const dedup = new Map<string, Q25ExpertBuffers>();
		const requant = (
			mode: "nvfp4" | "mxfp8",
			wSlice: BufferSlice,
			sSlice: BufferSlice,
			expertScalesBuf: GPUBuffer | null,
			expertScalesKey: string,
			rowsPerExpert: number,
			cols: number,
		): Q25ExpertBuffers => {
			const key = `${mode}:${this.resId(wSlice.buffer)}:${wSlice.offset}:${this.resId(sSlice.buffer)}:${sSlice.offset}:${expertScalesKey}:${rowsPerExpert}:${cols}`;
			const existing = dedup.get(key);
			if (existing) return existing;
			const req = q25RequantDispatch(mode, E, rowsPerExpert, cols);
			const packed = this.device.createBuffer({ size: Math.max(4, alignUp4(req.packedBytes)), usage: GPUBufferUsage.STORAGE });
			this.ownedBuffers.push(packed);
			const scales = this.device.createBuffer({ size: Math.max(4, alignUp4(req.scalesBytes)), usage: GPUBufferUsage.STORAGE });
			this.ownedBuffers.push(scales);
			const uBuf = this.getUniform(`q25_req_${mode}_${rowsPerExpert}_${cols}`, req.uniform);
			const pipe = mode === "nvfp4" ? pipes.nvfp4ToQ25 : pipes.mxfp8ToQ25;
			const entries: [number, GPUBuffer | BufferSlice][] =
				mode === "nvfp4"
					? [[0, wSlice], [1, sSlice], [2, expertScalesBuf!], [3, packed], [4, scales], [5, uBuf]]
					: [[0, wSlice], [1, sSlice], [2, packed], [3, scales], [4, uBuf]];
			pass.setPipeline(pipe);
			pass.setBindGroup(0, this.bg(pipe, entries));
			pass.dispatchWorkgroups(req.wgX, req.wgY);
			const out: Q25ExpertBuffers = { packed, scales };
			dedup.set(key, out);
			return out;
		};
		for (const ly of this.layers) {
			if (!ly.w13Weight || !ly.w13Scales || !ly.w2Weight || !ly.w2Scales) {
				throw new Error("Missing raw expert weight slices for in-memory Q25 re-quantization");
			}
			ly.q25W13 = requant(ly.mode, ly.w13Weight, ly.w13Scales, ly.w13ExpertScalesBuf, ly.w13ExpertScalesKey, 2 * I, H);
			ly.q25W2 = requant(ly.mode, ly.w2Weight, ly.w2Scales, ly.w2ExpertScalesBuf, ly.w2ExpertScalesKey, H, I);
		}
		pass.end();
		this.device.queue.submit([enc.finish()]);
		this.expertRequantMs = performance.now() - t0;
		this.recordPeak();
	}

	/**
	 * Stream raw NVFP4/MXFP8 expert weights one tensor at a time over strict HTTP 206 into two reusable
	 * staging GPU buffers, GPU-requantize directly into persistent Q3_G64 buffers, wait for completion,
	 * and destroy the staging buffers. The two staging buffers bound tracked initialization storage,
	 * independently of driver memory and actual peak VRAM.
	 */
	private async streamQ3ExpertsFromUrl(
		safetensorsUrl: string,
		header: ParsedSafetensorsHeader,
		maxBufferBytes: number,
		signal?: AbortSignal,
	): Promise<void> {
		const pipes = this.q3MoePipes;
		if (!pipes) return;
		if (signal?.aborted) throw abortReason(signal);
		const cfg = this.config;
		const E = cfg.nRoutedExperts;
		const I = cfg.intermediateSize;
		const H = cfg.hiddenSize;

		let maxWBytes = 0;
		let maxSBytes = 0;
		for (let i = 0; i < cfg.numHiddenLayers; i++) {
			const p = `model.llm.layers.${i}.mlp.experts`;
			for (const wn of [`${p}.w13_weight`, `${p}.w2_weight`]) {
				const e = header.tensors.get(wn);
				if (!e) throw new RangeError(`Missing expert tensor ${wn}`);
				maxWBytes = Math.max(maxWBytes, alignUp4(e.byteLength));
			}
			for (const sn of [`${p}.w13_weight_scale`, `${p}.w2_weight_scale`]) {
				const e = header.tensors.get(sn);
				if (!e) throw new RangeError(`Missing expert scale tensor ${sn}`);
				maxSBytes = Math.max(maxSBytes, alignUp4(e.byteLength));
			}
		}
		if (maxWBytes > maxBufferBytes || maxSBytes > maxBufferBytes) {
			throw new RangeError(
				`Expert staging tensor (${Math.max(maxWBytes, maxSBytes)} B) exceeds maxBufferBytes (${maxBufferBytes} B)`,
			);
		}

		const staging: GPUBuffer[] = [];
		try {
			const stageW = this.device.createBuffer({
				size: Math.max(4, maxWBytes),
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
			});
			staging.push(stageW);
			const stageS = this.device.createBuffer({
				size: Math.max(4, maxSBytes),
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
			});
			staging.push(stageS);
			const stagingBytes = stageW.size + stageS.size;
			let requantMs = 0;

			this.recordPeak(stagingBytes);
			const streamAndRequant = async (
				mode: "nvfp4" | "mxfp8",
				wName: string,
				sName: string,
				rowsPerExpert: number,
				cols: number,
				expertScalesBuf: GPUBuffer | null,
			): Promise<Q3ExpertBuffers> => {
				const wEntry = header.tensors.get(wName)!;
				const sEntry = header.tensors.get(sName)!;
				await streamRangeToGpuBuffer(
					this.device,
					safetensorsUrl,
					wEntry.fileOffset,
					wEntry.byteLength,
					header.totalFileBytes,
					stageW,
					wName,
					signal,
				);
				await streamRangeToGpuBuffer(
					this.device,
					safetensorsUrl,
					sEntry.fileOffset,
					sEntry.byteLength,
					header.totalFileBytes,
					stageS,
					sName,
					signal,
				);

				const req = q3RequantDispatch(mode, E, rowsPerExpert, cols);
				const lo = this.device.createBuffer({ size: Math.max(4, alignUp4(req.loBytes)), usage: GPUBufferUsage.STORAGE });
				this.ownedBuffers.push(lo);
				const hi = this.device.createBuffer({ size: Math.max(4, alignUp4(req.hiBytes)), usage: GPUBufferUsage.STORAGE });
				this.ownedBuffers.push(hi);
				const scales = this.device.createBuffer({ size: Math.max(4, alignUp4(req.scalesBytes)), usage: GPUBufferUsage.STORAGE });
				this.ownedBuffers.push(scales);
				this.recordPeak(stagingBytes);

				const uBuf = this.device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
				try {
					this.recordPeak(stagingBytes + uBuf.size);
					this.device.queue.writeBuffer(uBuf, 0, req.uniform);
					const pipe = mode === "nvfp4" ? pipes.nvfp4ToQ3 : pipes.mxfp8ToQ3;
					const wSize = alignUp4(wEntry.byteLength);
					const sSize = alignUp4(sEntry.byteLength);
					const entries: GPUBindGroupEntry[] =
						mode === "nvfp4"
							? [
									{ binding: 0, resource: { buffer: stageW, offset: 0, size: wSize } },
									{ binding: 1, resource: { buffer: stageS, offset: 0, size: sSize } },
									{ binding: 2, resource: { buffer: expertScalesBuf! } },
									{ binding: 3, resource: { buffer: lo } },
									{ binding: 4, resource: { buffer: hi } },
									{ binding: 5, resource: { buffer: scales } },
									{ binding: 6, resource: { buffer: uBuf } },
								]
							: [
									{ binding: 0, resource: { buffer: stageW, offset: 0, size: wSize } },
									{ binding: 1, resource: { buffer: stageS, offset: 0, size: sSize } },
									{ binding: 2, resource: { buffer: lo } },
									{ binding: 3, resource: { buffer: hi } },
									{ binding: 4, resource: { buffer: scales } },
									{ binding: 5, resource: { buffer: uBuf } },
								];
					const bg = this.device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries });
					const t0 = performance.now();
					const enc = this.device.createCommandEncoder({ label: "spec_load_experts" });
					const pass = enc.beginComputePass();
					pass.setPipeline(pipe);
					pass.setBindGroup(0, bg);
					pass.dispatchWorkgroups(req.wgX, req.wgY);
					pass.end();
					this.device.queue.submit([enc.finish()]);
					await waitQueueWorkDone(this.device, signal);
					requantMs += performance.now() - t0;
				} finally {
					destroyResourceSafely(uBuf);
				}
				return { lo, hi, scales };
			};

			for (let i = 0; i < cfg.numHiddenLayers; i++) {
				const ly = this.layers[i]!;
				const p = `model.llm.layers.${i}.mlp.experts`;
				ly.q3W13 = await streamAndRequant(ly.mode, `${p}.w13_weight`, `${p}.w13_weight_scale`, 2 * I, H, ly.w13ExpertScalesBuf);
				ly.q3W2 = await streamAndRequant(ly.mode, `${p}.w2_weight`, `${p}.w2_weight_scale`, H, I, ly.w2ExpertScalesBuf);
			}
			this.expertRequantMs = requantMs;
		} finally {
			for (const buf of staging) destroyResourceSafely(buf);
		}
	}

	/**
	 * Stream raw NVFP4/MXFP8 expert weights one tensor at a time over strict HTTP 206 into two reusable
	 * staging GPU buffers, GPU-requantize directly into persistent Q25_G64 buffers (`2.75 bpw`), wait for
	 * completion, and destroy the staging buffers.
	 */
	private async streamQ25ExpertsFromUrl(
		safetensorsUrl: string,
		header: ParsedSafetensorsHeader,
		maxBufferBytes: number,
		signal?: AbortSignal,
	): Promise<void> {
		const pipes = this.q25MoePipes;
		if (!pipes) return;
		if (signal?.aborted) throw abortReason(signal);
		const cfg = this.config;
		const E = cfg.nRoutedExperts;
		const I = cfg.intermediateSize;
		const H = cfg.hiddenSize;

		let maxWBytes = 0;
		let maxSBytes = 0;
		for (let i = 0; i < cfg.numHiddenLayers; i++) {
			const p = `model.llm.layers.${i}.mlp.experts`;
			for (const wn of [`${p}.w13_weight`, `${p}.w2_weight`]) {
				const e = header.tensors.get(wn);
				if (!e) throw new RangeError(`Missing expert tensor ${wn}`);
				maxWBytes = Math.max(maxWBytes, alignUp4(e.byteLength));
			}
			for (const sn of [`${p}.w13_weight_scale`, `${p}.w2_weight_scale`]) {
				const e = header.tensors.get(sn);
				if (!e) throw new RangeError(`Missing expert scale tensor ${sn}`);
				maxSBytes = Math.max(maxSBytes, alignUp4(e.byteLength));
			}
		}
		if (maxWBytes > maxBufferBytes || maxSBytes > maxBufferBytes) {
			throw new RangeError(
				`Expert staging tensor (${Math.max(maxWBytes, maxSBytes)} B) exceeds maxBufferBytes (${maxBufferBytes} B)`,
			);
		}

		const staging: GPUBuffer[] = [];
		try {
			const stageW = this.device.createBuffer({
				size: Math.max(4, maxWBytes),
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
			});
			staging.push(stageW);
			const stageS = this.device.createBuffer({
				size: Math.max(4, maxSBytes),
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
			});
			staging.push(stageS);
			const stagingBytes = stageW.size + stageS.size;
			let requantMs = 0;

			this.recordPeak(stagingBytes);
			const streamAndRequant = async (
				mode: "nvfp4" | "mxfp8",
				wName: string,
				sName: string,
				rowsPerExpert: number,
				cols: number,
				expertScalesBuf: GPUBuffer | null,
			): Promise<Q25ExpertBuffers> => {
				const wEntry = header.tensors.get(wName)!;
				const sEntry = header.tensors.get(sName)!;
				await streamRangeToGpuBuffer(
					this.device,
					safetensorsUrl,
					wEntry.fileOffset,
					wEntry.byteLength,
					header.totalFileBytes,
					stageW,
					wName,
					signal,
				);
				await streamRangeToGpuBuffer(
					this.device,
					safetensorsUrl,
					sEntry.fileOffset,
					sEntry.byteLength,
					header.totalFileBytes,
					stageS,
					sName,
					signal,
				);

				const req = q25RequantDispatch(mode, E, rowsPerExpert, cols);
				const packed = this.device.createBuffer({ size: Math.max(4, alignUp4(req.packedBytes)), usage: GPUBufferUsage.STORAGE });
				this.ownedBuffers.push(packed);
				const scales = this.device.createBuffer({ size: Math.max(4, alignUp4(req.scalesBytes)), usage: GPUBufferUsage.STORAGE });
				this.ownedBuffers.push(scales);
				this.recordPeak(stagingBytes);

				const uBuf = this.device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
				try {
					this.recordPeak(stagingBytes + uBuf.size);
					this.device.queue.writeBuffer(uBuf, 0, req.uniform);
					const pipe = mode === "nvfp4" ? pipes.nvfp4ToQ25 : pipes.mxfp8ToQ25;
					const wSize = alignUp4(wEntry.byteLength);
					const sSize = alignUp4(sEntry.byteLength);
					const entries: GPUBindGroupEntry[] =
						mode === "nvfp4"
							? [
									{ binding: 0, resource: { buffer: stageW, offset: 0, size: wSize } },
									{ binding: 1, resource: { buffer: stageS, offset: 0, size: sSize } },
									{ binding: 2, resource: { buffer: expertScalesBuf! } },
									{ binding: 3, resource: { buffer: packed } },
									{ binding: 4, resource: { buffer: scales } },
									{ binding: 5, resource: { buffer: uBuf } },
								]
							: [
									{ binding: 0, resource: { buffer: stageW, offset: 0, size: wSize } },
									{ binding: 1, resource: { buffer: stageS, offset: 0, size: sSize } },
									{ binding: 2, resource: { buffer: packed } },
									{ binding: 3, resource: { buffer: scales } },
									{ binding: 4, resource: { buffer: uBuf } },
								];
					const bg = this.device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries });
					const t0 = performance.now();
					const enc = this.device.createCommandEncoder({ label: "spec_load_experts" });
					const pass = enc.beginComputePass();
					pass.setPipeline(pipe);
					pass.setBindGroup(0, bg);
					pass.dispatchWorkgroups(req.wgX, req.wgY);
					pass.end();
					this.device.queue.submit([enc.finish()]);
					await waitQueueWorkDone(this.device, signal);
					requantMs += performance.now() - t0;
				} finally {
					destroyResourceSafely(uBuf);
				}
				return { packed, scales };
			};

			for (let i = 0; i < cfg.numHiddenLayers; i++) {
				const ly = this.layers[i]!;
				const p = `model.llm.layers.${i}.mlp.experts`;
				ly.q25W13 = await streamAndRequant(ly.mode, `${p}.w13_weight`, `${p}.w13_weight_scale`, 2 * I, H, ly.w13ExpertScalesBuf);
				ly.q25W2 = await streamAndRequant(ly.mode, `${p}.w2_weight`, `${p}.w2_weight_scale`, H, I, ly.w2ExpertScalesBuf);
			}
			this.expertRequantMs = requantMs;
		} finally {
			for (const buf of staging) destroyResourceSafely(buf);
		}
	}

	private initDenseQuantProjections(format: "q8" | "q6" | "q4"): void {
		const cfg = this.config;
		const H = cfg.hiddenSize;
		const nQ = cfg.numAttentionHeads * cfg.headDim;
		const nKV = cfg.numKeyValueHeads * cfg.headDim;
		const nR = cfg.numAttentionHeads * cfg.dRel;
		const nDyn = cfg.numKeyValueHeads * cfg.sconvKernelSize;
		const dqPipes = createInklingDenseQuantPipelines(this.device);
		const quantPipe = format === "q8" ? dqPipes.quantizeQ8 : format === "q6" ? dqPipes.quantizeQ6 : dqPipes.quantizeQ4;
		const enc = this.device.createCommandEncoder({ label: "spec_load_dense" });
		const pass = enc.beginComputePass();
		const dedup = new Map<string, QuantizedSpecWeight>();
		const fusedDedup = new Map<string, FusedSpecAttnWeight>();
		const allocatePlane = (bytes: number): GPUBuffer => {
			const buffer = this.device.createBuffer({ size: Math.max(4, alignUp4(bytes)), usage: GPUBufferUsage.STORAGE });
			this.ownedBuffers.push(buffer);
			return buffer;
		};
		const quantizeInto = (
			source: BufferSlice,
			rows: number,
			cols: number,
			dstRowOffset: number,
			data: GPUBuffer,
			hi2: GPUBuffer | undefined,
			meta: GPUBuffer,
		) => {
			const qU = this.getUniform(
				`dq_${rows}_${cols}_${dstRowOffset}`,
				denseQuantizeParams(rows, cols, 0, dstRowOffset),
			);
			pass.setPipeline(quantPipe);
			const entries: [number, GPUBuffer | BufferSlice][] =
				format === "q6"
					? [[0, qU], [1, source], [2, data], [3, hi2!], [4, meta]]
					: [[0, qU], [1, source], [2, data], [3, meta]];
			pass.setBindGroup(0, this.bg(quantPipe, entries));
			pass.dispatchWorkgroups(...denseQuantizeDispatch(rows, cols));
		};
		const quantize = (source: BufferSlice, rows: number, cols: number) => {
			if (cols % 64 !== 0) return;
			const key = `${this.resId(source.buffer)}:${source.offset}:${rows}:${cols}`;
			const existing = dedup.get(key);
			if (existing) {
				this.quantWeights.set(source, existing);
				this.replacedQuantSources.add(source);
				return;
			}
			const sizes = denseQuantBufferSizes(format, rows, cols);
			const dataBytes = format === "q8" ? sizes.dataBytes : sizes.lo4Bytes;
			const data = allocatePlane(dataBytes);
			const hi2 = format === "q6" ? allocatePlane(sizes.hi2Bytes) : undefined;
			const meta = allocatePlane(sizes.metaBytes);
			quantizeInto(source, rows, cols, 0, data, hi2, meta);
			const entry: QuantizedSpecWeight = hi2 ? { data, hi2, meta } : { data, meta };
			dedup.set(key, entry);
			this.quantWeights.set(source, entry);
			this.replacedQuantSources.add(source);
		};
		const quantizeFusedAttn = (ly: SpecLayerWeights) => {
			const layout = computeFusedSpecAttnLayout(cfg, ly.isSliding);
			const sources: BufferSlice[] = ly.isSliding
				? [ly.wk, ly.wv, ly.wq, ly.wGate, ly.wr, ly.wSink]
				: [ly.wk, ly.wv, ly.wq, ly.wGate, ly.wr, ly.wSink, ly.kDynProj!, ly.vDynProj!];
			const key = `${ly.isSliding ? "s" : "g"}|${sources.map((s) => `${this.resId(s.buffer)}:${s.offset}`).join("|")}`;
			const existing = fusedDedup.get(key);
			if (existing) {
				this.fusedAttnWeights.set(ly, existing);
				for (const s of sources) this.replacedQuantSources.add(s);
				return;
			}
			const sizes = denseQuantBufferSizes(format, layout.totalRows, H);
			const dataBytes = format === "q8" ? sizes.dataBytes : sizes.lo4Bytes;
			const data = allocatePlane(dataBytes);
			const hi2 = format === "q6" ? allocatePlane(sizes.hi2Bytes) : undefined;
			const meta = allocatePlane(sizes.metaBytes);
			for (let b = 0; b < sources.length; b++) {
				quantizeInto(sources[b]!, layout.rows[b]!, H, layout.starts[b]!, data, hi2, meta);
				this.replacedQuantSources.add(sources[b]!);
			}
			const entry: FusedSpecAttnWeight = hi2 ? { data, hi2, meta, layout } : { data, meta, layout };
			fusedDedup.set(key, entry);
			this.fusedAttnWeights.set(ly, entry);
		};
		for (const ly of this.layers) {
			if (this.fuseAttnProjections) {
				quantizeFusedAttn(ly);
			} else {
				quantize(ly.wq, nQ, H);
				quantize(ly.wGate, nQ, H);
				quantize(ly.wr, nR, H);
				quantize(ly.wSink, cfg.numAttentionHeads, H);
				quantize(ly.wk, nKV, H);
				quantize(ly.wv, nKV, H);
				if (ly.kDynProj) quantize(ly.kDynProj, nDyn, H);
				if (ly.vDynProj) quantize(ly.vDynProj, nDyn, H);
			}
			quantize(ly.wo, H, nQ);
		}
		quantize(this.unembedWeight, cfg.unpaddedVocabSize, H);
		pass.end();
		this.device.queue.submit([enc.finish()]);
	}

	/**
	 * Destroy BF16 source-only banks whose tensors were all re-quantized on the GPU.
	 * Verifies every slice in each released bank has a quantized replacement and never touches `embed.weight`.
	 */
	private releaseSourceBanks(isSource: (name: string) => boolean): void {
		if (!this.bankPlan) return;
		for (const bank of this.bankPlan.banks) {
			if (bank.slices.length === 0 || !bank.slices.every((s) => isSource(s.name))) continue;
			const buf = this.bankBuffers[bank.bankIndex];
			if (!buf || this.releasedBankBuffers.has(buf)) continue;
			if (buf === this.embedWeight.buffer) {
				throw new Error("Refusing to release bank containing embed.weight");
			}
			for (const s of bank.slices) {
				let replaced = false;
				for (const source of this.replacedQuantSources) {
					if (source.buffer === buf && source.offset === s.bankOffset) {
						replaced = true;
						break;
					}
				}
				if (!replaced) throw new Error(`Cannot release ${s.name}: no quantized replacement`);
			}
			this.releasedBankBuffers.add(buf);
			this.releasedSourceBytes += buf.size;
			buf.destroy();
		}
	}

	/** Total GPU bytes currently owned by the live engine (excluding destroyed BF16 source banks and freed staging buffers). */
	get residentGpuBufferBytes(): number {
		if (this.destroyed) throw new Error("InklingSpecEngine has been destroyed");
		let total = 0;
		for (const b of this.ownedBuffers) total += b.size;
		for (const b of this.bankBuffers) {
			if (!this.releasedBankBuffers.has(b)) total += b.size;
		}
		return total;
	}

	/** Peak tracked GPU buffer bytes during initialization/streaming, excluding driver memory and peak VRAM. */
	get peakGpuBufferBytes(): number {
		if (this.destroyed) throw new Error("InklingSpecEngine has been destroyed");
		return Math.max(this._peakGpuBufferBytes, this.residentGpuBufferBytes);
	}

	/**
	 * Borrow target-owned BF16 `embed` (always retained) and optional `unembed` (present only when its
	 * BF16 bank was NOT released after re-quantization) for zero-copy drafter weight sharing.
	 * Target retains buffer ownership; callers must never destroy borrowed buffers.
	 */
	getDrafterWeightBindings(): InklingDrafterWeightBindings {
		if (this.destroyed) throw new Error("InklingSpecEngine has been destroyed");
		const embed: InklingDrafterWeightSlice = {
			buffer: this.embedWeight.buffer,
			offset: this.embedWeight.offset,
			size: this.embedWeight.size,
		};
		const out: InklingDrafterWeightBindings = { embed };
		if (!this.isPreQuantized && !this.releasedBankBuffers.has(this.unembedWeight.buffer)) {
			out.unembed = {
				buffer: this.unembedWeight.buffer,
				offset: this.unembedWeight.offset,
				size: this.unembedWeight.size,
			};
		}
		if (this.denseFormat === "q4") {
			const q = this.quantWeights.get(this.unembedWeight);
			if (q) {
				const sizes = denseQuantBufferSizes("q4", this.config.unpaddedVocabSize, this.config.hiddenSize);
				out.unembedQ4 = {
					format: "q4_g64",
					lo4: { buffer: q.data, offset: 0, size: sizes.lo4Bytes },
					meta: { buffer: q.meta, offset: 0, size: sizes.metaBytes },
				};
			}
		}
		return out;
	}

	/** Load directly from an in-memory published-format `.safetensors` buffer (parity fixtures or local files). */
	static fromSafetensorsBuffer(
		device: GPUDevice,
		safetensorsBytes: Uint8Array,
		cfg: InklingRealConfig,
		hfQuantConfigJson: unknown,
		opts: InklingSpecEngineOptions = {},
	): InklingSpecEngine {
		validateSpecKvFormat(opts.kvFormat);
		validateDenseFormat(opts.denseFormat);
		const moeKernel = validateMoeKernel(opts.moeKernel);
		const moeFormat = validateMoeFormat(opts.moeFormat);
		assertMoeConfigCompatible(moeFormat, moeKernel, cfg);
		const header = parseSafetensorsBuffer(safetensorsBytes);
		const modes = parseInklingQuantConfig(hfQuantConfigJson);
		const validation = validateInklingSafetensorsHeader(header, cfg, modes);
		if (!validation.ok) {
			throw new Error(
				`Safetensors schema mismatch: missing=${validation.missing.length}, mismatched=${validation.mismatched.length}`,
			);
		}
		const maxBufferBytes = Math.min(
			opts.maxBankBytes ?? device.limits.maxBufferSize,
			device.limits.maxBufferSize,
			device.limits.maxStorageBufferBindingSize,
		);
		const plan: GpuBankPlan = planSafetensorsGpuBanks(header, {
			includePrefixes: ["model.llm."],
			maxBufferBytes,
			alignBytes: Math.max(256, device.limits.minStorageBufferOffsetAlignment),
		});
		const bankBuffers: GPUBuffer[] = [];
		let engine: InklingSpecEngine | undefined;
		try {
			for (const bank of plan.banks) {
				const buf = device.createBuffer({
					size: Math.max(4, alignUp4(bank.byteLength)),
					usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
				});
				bankBuffers.push(buf);
				for (const s of bank.slices) {
					const raw = safetensorsBytes.subarray(s.fileOffset, s.fileOffset + s.byteLength);
					device.queue.writeBuffer(buf, s.bankOffset, toOwnedArrayBuffer(raw));
				}
			}
			const resolveSlice = (name: string): BufferSlice => {
				const loc: GpuBankSlice | undefined = plan.byName.get(name);
				if (!loc) throw new RangeError(`Missing GPU tensor ${name}`);
				return { buffer: bankBuffers[loc.bankIndex]!, offset: loc.bankOffset, size: alignUp4(loc.byteLength) };
			};
			const readMeta = (name: string): Uint8Array => {
				const e = header.tensors.get(name);
				if (!e) throw new RangeError(`Missing metadata tensor ${name}`);
				return safetensorsBytes.subarray(e.fileOffset, e.fileOffset + e.byteLength);
			};
			engine = new InklingSpecEngine(
				device, cfg, bankBuffers, resolveSlice, readMeta, modes, opts, null, null, false, null,
				(owned) => {
					engine = owned;
				},
			);
			return engine;
		} catch (err) {
			if (engine) destroyResourceSafely(engine);
			else for (const b of bankBuffers) destroyResourceSafely(b);
			throw err;
		}
	}

	/**
	 * Stream the published 19.53 GB `thinkingmachines/Inkling-2-Mini @ fcd43a4` checkpoint directly
	 * via OPFS-backed coalesced HTTP 206 (`safetensors-stream.ts`), skipping all 422 vision tensors.
	 */
	static async fromUrl(
		device: GPUDevice,
		urls: { safetensorsUrl: string; configUrl: string; quantConfigUrl: string },
		opts: InklingSpecEngineOptions & { signal?: AbortSignal } = {},
	): Promise<InklingSpecEngine> {
		const { signal } = opts;
		signal?.throwIfAborted();
		validateSpecKvFormat(opts.kvFormat);
		const denseFormat = validateDenseFormat(opts.denseFormat);
		const moeKernel = validateMoeKernel(opts.moeKernel);
		const moeFormat = validateMoeFormat(opts.moeFormat);
		if ((moeFormat === "q3" || moeFormat === "q25") && moeKernel !== "kstep") {
			throw new RangeError(`moeFormat "${moeFormat}" requires moeKernel "kstep" (received "${moeKernel}")`);
		}
		const metadata = new AbortController();
		const metadataSignal = signal ? AbortSignal.any([signal, metadata.signal]) : metadata.signal;
		const readMetadata = async (url: string, name: string): Promise<unknown> => {
			const response = await fetchWithAbort(url, undefined, metadataSignal);
			if (metadataSignal.aborted || !response.ok) {
				cancelResponseBodySafely(response, metadataSignal);
				if (metadataSignal.aborted) throw abortReason(metadataSignal);
				throw new Error(`Failed to fetch ${name}: HTTP ${response.status}`);
			}
			const text = await readResponseTextWithAbort(response, metadataSignal);
			if (metadataSignal.aborted) throw abortReason(metadataSignal);
			return JSON.parse(text);
		};
		const [cfg, modes] = await Promise.all([
			readMetadata(urls.configUrl, "config.json").then((raw) => {
				const config = parseInklingRealConfig(raw);
				assertMoeConfigCompatible(moeFormat, moeKernel, config);
				return config;
			}),
			readMetadata(urls.quantConfigUrl, "hf_quant_config.json").then(parseInklingQuantConfig),
		]).catch((error) => {
			metadata.abort(error);
			if (signal?.aborted) throw abortReason(signal);
			throw error;
		});

		const retainNames = new Set<string>([
			"model.llm.norm.weight",
			"model.llm.middle_cycle_cross_pass_queries",
			"model.llm.middle_cycle_cross_pass_kv_queries",
		]);
		for (let i = 0; i < cfg.numHiddenLayers; i++) {
			const p = `model.llm.layers.${i}`;
			retainNames.add(`${p}.attn.q_l2_clip.scale`);
			retainNames.add(`${p}.attn.rel_l2_clip.scale`);
			retainNames.add(`${p}.attn.rel_logits_proj.proj`);
			retainNames.add(`${p}.mlp_norm.weight`);
			if (isSlidingLayer(cfg, i)) {
				retainNames.add(`${p}.attn_norm.weight`);
			} else {
				retainNames.add(`${p}.q_input_norm.weight`);
				retainNames.add(`${p}.k_input_norm.weight`);
				retainNames.add(`${p}.v_input_norm.weight`);
			}
			if (isLoopLayer(cfg, i)) {
				for (const role of ["attn", "k", "v", "mlp"] as const) {
					retainNames.add(`${p}.controllers.${role}.down_weight`);
					retainNames.add(`${p}.controllers.${role}.forget_weight`);
					retainNames.add(`${p}.controllers.${role}.gain_weight`);
				}
			}
			if (modes.get(i) === "nvfp4") {
				retainNames.add(`${p}.mlp.experts.w13_weight_amax`);
				retainNames.add(`${p}.mlp.experts.w13_weight_outer_scale_denominator`);
				retainNames.add(`${p}.mlp.experts.w2_weight_amax`);
				retainNames.add(`${p}.mlp.experts.w2_weight_outer_scale_denominator`);
			}
		}

		const header = await fetchSafetensorsHeader(urls.safetensorsUrl, { signal });
		const validation = validateInklingSafetensorsHeader(header, cfg, modes);
		if (!validation.ok) {
			throw new Error(
				`Remote safetensors schema mismatch: missing=${validation.missing.length}, mismatched=${validation.mismatched.length}`,
			);
		}
		const maxBufferBytes = Math.min(
			opts.maxBankBytes ?? device.limits.maxBufferSize,
			device.limits.maxBufferSize,
			device.limits.maxStorageBufferBindingSize,
		);
		const nQ = cfg.numAttentionHeads * cfg.headDim;
		const releaseSources =
			denseFormat !== "bf16" &&
			opts.releaseQuantizedSources !== false &&
			cfg.hiddenSize % 64 === 0 &&
			nQ % 64 === 0;
		const streamQuantExperts = moeFormat === "q3" || moeFormat === "q25";
		const expertPrefixes = streamQuantExperts
			? Array.from({ length: cfg.numHiddenLayers }, (_, i) => `model.llm.layers.${i}.mlp.experts.`)
			: undefined;
		const plan = planSafetensorsGpuBanks(header, {
			includePrefixes: ["model.llm."],
			...(expertPrefixes ? { excludePrefixes: expertPrefixes } : {}),
			maxBufferBytes,
			alignBytes: Math.max(256, device.limits.minStorageBufferOffsetAlignment),
			...(releaseSources ? { placeLast: isSpecQuantizedSource } : {}),
		});

		const loaded: LoadedSafetensorsBanks = await streamSafetensorsToGpu(device, urls.safetensorsUrl, header, plan, {
			useOpfs: opts.useOpfsCache ?? true,
			cacheKey: opts.cacheKey,
			onProgress: opts.onProgress,
			signal,
		});

		// Coalesce tiny CPU-derived metadata tensors over HTTP 206 (< 0.5 MB parity, ~18 MB full model)
		const cpuMeta = new Map<string, Uint8Array>();
		let engine: InklingSpecEngine | undefined;
		try {
			signal?.throwIfAborted();
			const sorted = Array.from(retainNames)
				.map((name) => {
					const e = header.tensors.get(name);
					if (!e) throw new RangeError(`Missing header tensor ${name}`);
					return { name, fileOffset: e.fileOffset, byteLength: e.byteLength };
				})
				.sort((a, b) => a.fileOffset - b.fileOffset);
			let i = 0;
			while (i < sorted.length) {
				const start = sorted[i]!.fileOffset;
				let end = start + sorted[i]!.byteLength;
				let j = i + 1;
				while (j < sorted.length && sorted[j]!.fileOffset - end <= 64 * 1024 && sorted[j]!.fileOffset + sorted[j]!.byteLength - start <= 4 * 1024 * 1024) {
					end = sorted[j]!.fileOffset + sorted[j]!.byteLength;
					j++;
				}
				const { bytes: buf } = await fetchExactRange(urls.safetensorsUrl, start, end - 1, fetch, header.totalFileBytes, signal);
				for (let k = i; k < j; k++) {
					const item = sorted[k]!;
					const rel = item.fileOffset - start;
					cpuMeta.set(item.name, buf.subarray(rel, rel + item.byteLength).slice());
				}
				i = j;
			}

			const resolveSlice = (name: string): BufferSlice => {
				const b = loaded.bindingOf(name);
				return { buffer: b.buffer, offset: b.offset, size: alignUp4(b.size) };
			};
			const readMeta = (name: string): Uint8Array => {
				const raw = cpuMeta.get(name);
				if (!raw) throw new RangeError(`Missing retained CPU metadata tensor ${name}`);
				return raw;
			};

			engine = new InklingSpecEngine(
				device,
				cfg,
				loaded.buffers,
				resolveSlice,
				readMeta,
				modes,
				opts,
				loaded.stats,
				plan,
				streamQuantExperts,
				null,
				(owned) => {
					engine = owned;
				},
			);
			if (releaseSources) {
				// Wait for constructor quantizer dispatches to finish reading BF16 source banks before freeing them.
				await waitQueueWorkDone(device, signal);
				engine.releaseSourceBanks(isSpecQuantizedSource);
			}
			if (moeFormat === "q3") {
				// Stream raw experts one tensor at a time into reusable staging buffers AFTER freeing BF16 dense sources.
				await engine.streamQ3ExpertsFromUrl(urls.safetensorsUrl, header, maxBufferBytes, signal);
			} else if (moeFormat === "q25") {
				await engine.streamQ25ExpertsFromUrl(urls.safetensorsUrl, header, maxBufferBytes, signal);
			}
			signal?.throwIfAborted();
			return engine;
		} catch (err) {
			if (engine) destroyResourceSafely(engine);
			else destroyResourceSafely(loaded);
			throw err;
		}
	}

	/**
	 * Load directly from a pre-quantized R2/OPFS `m5-spec-v1` `OpenPack` (Q3_G64 experts + Q4_G64 dense/LM head
	 * + GPU BF16 embed) with zero GPU re-quantization and bounded <= 16 MiB staging.
	 */
	static async fromPack(
		device: GPUDevice,
		pack: OpenPack,
		opts: InklingSpecPackOptions = {},
	): Promise<InklingSpecEngine> {
		opts.signal?.throwIfAborted();
		const configBytes = await raceAbort(pack.readObject("config", { signal: opts.signal }), opts.signal);
		opts.signal?.throwIfAborted();
		const cfg = parseInklingRealConfig(JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(configBytes)));
		const modes = new Map<number, "nvfp4" | "mxfp8">();
		if (pack.manifest.files.hf_quant_config) {
			const hfQuantBytes = await raceAbort(pack.readObject("hf_quant_config", { signal: opts.signal }), opts.signal);
			opts.signal?.throwIfAborted();
			const parsed = parseInklingQuantConfig(JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(hfQuantBytes)));
			for (const [k, v] of parsed) modes.set(k, v);
		} else {
			for (let i = 0; i < cfg.numHiddenLayers; i++) modes.set(i, "mxfp8");
		}

		const denseFormat = validateDenseFormat(opts.denseFormat ?? "q4");
		const moeKernel = validateMoeKernel(opts.moeKernel ?? "kstep");
		const packMoeRaw = (pack.manifest.runtimeConfig as { moeFormat?: string } | undefined)?.moeFormat;
		const moeFormat = validateMoeFormat(opts.moeFormat ?? (packMoeRaw === "q25" ? "q25" : "q3"));
		if (denseFormat !== "q4") {
			throw new RangeError(`InklingSpecEngine.fromPack requires denseFormat "q4" (received "${denseFormat}")`);
		}
		if ((moeFormat !== "q3" && moeFormat !== "q25") || moeKernel !== "kstep") {
			throw new RangeError(
				`InklingSpecEngine.fromPack requires moeFormat "q3" or "q25" and moeKernel "kstep" (received "${moeFormat}", "${moeKernel}")`,
			);
		}
		const kvRaw = opts.kvFormat ?? (pack.manifest.runtimeConfig?.kvFormat as string | undefined) ?? "f16";
		if (kvRaw !== "f16" && kvRaw !== "q8" && kvRaw !== "kv35_hadamard") {
			throw new RangeError(`Unknown kvFormat "${kvRaw}"`);
		}
		const kvFormat = validateSpecKvFormat(kvRaw, cfg.headDim);
		assertMoeConfigCompatible(moeFormat, moeKernel, cfg);

		const plan = parsePreQuantizedPackPlan(pack.manifest, cfg, {
			denseFormat: "q4",
			lmHeadFormat: "q4",
			moeFormat,
			embedPlacement: "gpu",
			kvFormat,
		});
		if (plan.resolvedDenseFormat !== "q4" || plan.resolvedMoeFormat !== moeFormat || plan.resolvedEmbedPlacement !== "gpu") {
			throw new RangeError(
				`Pack "${pack.manifest.profile}" is incompatible with InklingSpecEngine.fromPack (dense=${plan.resolvedDenseFormat}, moe=${plan.resolvedMoeFormat}, embed=${plan.resolvedEmbedPlacement}; requires q4/${moeFormat}/gpu)`,
			);
		}

		const retainNames = new Set<string>([
			"model.llm.norm.weight",
			"model.llm.middle_cycle_cross_pass_queries",
			"model.llm.middle_cycle_cross_pass_kv_queries",
		]);
		for (let i = 0; i < cfg.numHiddenLayers; i++) {
			const p = `model.llm.layers.${i}`;
			retainNames.add(`${p}.attn.q_l2_clip.scale`);
			retainNames.add(`${p}.attn.rel_l2_clip.scale`);
			retainNames.add(`${p}.attn.rel_logits_proj.proj`);
			retainNames.add(`${p}.mlp_norm.weight`);
			if (isSlidingLayer(cfg, i)) {
				retainNames.add(`${p}.attn_norm.weight`);
			} else {
				retainNames.add(`${p}.q_input_norm.weight`);
				retainNames.add(`${p}.k_input_norm.weight`);
				retainNames.add(`${p}.v_input_norm.weight`);
			}
			if (isLoopLayer(cfg, i)) {
				for (const role of ["attn", "k", "v", "mlp"] as const) {
					retainNames.add(`${p}.controllers.${role}.down_weight`);
					retainNames.add(`${p}.controllers.${role}.forget_weight`);
					retainNames.add(`${p}.controllers.${role}.gain_weight`);
				}
			}
		}

		const alignBytes = Math.max(256, device.limits.minStorageBufferOffsetAlignment);
		const maxBufferBytes = Math.min(
			opts.maxBankBytes ?? device.limits.maxBufferSize,
			device.limits.maxBufferSize,
			device.limits.maxStorageBufferBindingSize,
		);
		// InklingSpecEngine binds raw BF16 norm/controller/clip weights directly on GPU as well as reading them on CPU;
		// include plan.cpuMetaTensors (~<4 MiB total) in the raw GPU bank plan so resolveSlice() finds every tensor.
		const rawBankByName = new Map(plan.rawGpuTensors.map((t) => [t.name, t]));
		for (const t of plan.cpuMetaTensors) {
			if (!rawBankByName.has(t.name)) rawBankByName.set(t.name, t);
		}
		const bankPlan = planPackRawGpuBanks([...rawBankByName.values()], maxBufferBytes, alignBytes);
		const fuseAttnProjections = opts.fuseAttnProjections !== false && cfg.hiddenSize % 64 === 0;

		const bankBuffers: GPUBuffer[] = [];
		let engine: InklingSpecEngine | undefined;
		const preQuantOwned: GPUBuffer[] = [];
		const cpuMeta = new Map<string, Uint8Array>();
		let loadedBytes = 0;
		const totalBytes = plan.totalUploadBytes;
		let queuedUploadBytes = 0;
		const loadAbort = new AbortController();
		const loadSignal = opts.signal ? AbortSignal.any([opts.signal, loadAbort.signal]) : loadAbort.signal;
		const uploads = new PackUploadQueue((error) => loadAbort.abort(error));

		// Fence each ~16 MiB batch but wait only for the batch before it, so the GPU copies one batch while the next is
		// read. Draining the whole queue here made reads and copies take turns (~0.4 s of each M5 load).
		let uploadFence: Promise<void> | null = null;
		const reserveUpload = async (alignedBytes: number) => {
			loadSignal.throwIfAborted();
			if (queuedUploadBytes + alignedBytes > PACK_UPLOAD_CHUNK_BYTES) {
				const prev = uploadFence;
				uploadFence = Promise.resolve(device.queue.onSubmittedWorkDone());
				uploadFence.catch(() => {});
				queuedUploadBytes = 0;
				if (prev) await raceAbort(prev, loadSignal);
			}
			queuedUploadBytes += alignedBytes;
		};
		const bump = (phase: string, delta: number) => {
			loadedBytes += delta;
			opts.onProgress?.({
				phase,
				loadedBytes: Math.min(loadedBytes, totalBytes),
				totalBytes,
				percent: totalBytes > 0 ? Math.min(100, (loadedBytes * 100) / totalBytes) : 100,
			});
		};
		const mkStorage = (byteLength: number): GPUBuffer => {
			const size = Math.max(4, alignUp4(byteLength));
			if (size > maxBufferBytes) {
				throw new RangeError(`Packed spec GPU tensor (${size} B) exceeds maxBufferBytes (${maxBufferBytes} B)`);
			}
			const buf = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			preQuantOwned.push(buf);
			return buf;
		};
		const readSlice = (offset: number, length: number): Promise<Uint8Array> => {
			loadSignal.throwIfAborted();
			const read = pack.readTensorSlice
				? pack.readTensorSlice(offset, length, { signal: loadSignal })
				: pack.readGlobal(offset, length, { signal: loadSignal });
			return raceAbort(read, loadSignal);
		};

		try {
			// 1. Raw GPU banks (embed, norms, sconv, routers, queries) + capture retained CPU metadata slices
			for (const bank of bankPlan.banks) {
				loadSignal.throwIfAborted();
				const buf = device.createBuffer({
					size: Math.max(4, bank.byteLength),
					usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
				});
				bankBuffers.push(buf);
				for (const s of bank.slices) {
					loadSignal.throwIfAborted();
					if (retainNames.has(s.name)) {
						await uploads.run(async () => {
							const raw = await readSlice(s.fileOffset, s.byteLength);
							cpuMeta.set(s.name, raw.slice());
							await reserveUpload(alignUp4(s.byteLength));
							loadSignal.throwIfAborted();
							const ab = new ArrayBuffer(alignUp4(s.byteLength));
							new Uint8Array(ab).set(raw);
							device.queue.writeBuffer(buf, s.bankOffset, ab);
							bump("Loading base weights", s.byteLength);
						});
					} else {
						await uploads.stream(
							device,
							pack,
							s.fileOffset,
							s.byteLength,
							buf,
							s.bankOffset,
							PACK_UPLOAD_CHUNK_BYTES,
							(n) => bump("Loading base weights", n),
							reserveUpload,
							readSlice,
							loadSignal,
						);
					}
				}
			}

			await uploads.finish();

			// 2. Any CPU-only retained metadata tensors not already in raw GPU banks
			for (const t of plan.cpuMetaTensors) {
				loadSignal.throwIfAborted();
				if (!retainNames.has(t.name) || cpuMeta.has(t.name)) continue;
				const raw = await readSlice(t.globalOffset, t.bytes);
				cpuMeta.set(t.name, raw.slice());
				bump("Loading layer metadata", t.bytes);
			}

			// 3. Pre-quantized Q4_G64 dense projections (fused 6/8-way SpecAttn + wo_ud + unembed)
			const denseByName = new Map<string, QuantizedSpecWeight>();
			const fusedSourceNames = new Set<string>();
			let fusedAttnByLayer: FusedSpecAttnWeight[] | null = null;

			if (fuseAttnProjections) {
				fusedAttnByLayer = [];
				const rowStrides = densePlaneRowBytes("q4", cfg.hiddenSize);
				for (let l = 0; l < cfg.numHiddenLayers; l++) {
					loadSignal.throwIfAborted();
					const sliding = isSlidingLayer(cfg, l);
					const layout = computeFusedSpecAttnLayout(cfg, sliding);
					const sizes = denseQuantBufferSizes("q4", layout.totalRows, cfg.hiddenSize);
					const data = mkStorage(sizes.lo4Bytes);
					const meta = mkStorage(sizes.metaBytes);
					const p = `model.llm.layers.${l}`;
					const blockSourceNames = sliding
						? [
								`${p}.attn.wk_dv.weight`,
								`${p}.attn.wv_dv.weight`,
								`${p}.attn.wq_du.weight`,
								`${p}.attn.gate_attn.weight`,
								`${p}.attn.wr_du.weight`,
								`${p}.attn.attn_sink_proj.weight`,
							]
						: [
								`${p}.attn.wk_dv.weight`,
								`${p}.attn.wv_dv.weight`,
								`${p}.attn.wq_du.weight`,
								`${p}.attn.gate_attn.weight`,
								`${p}.attn.wr_du.weight`,
								`${p}.attn.attn_sink_proj.weight`,
								`${p}.attn.k_sconv.weight_proj`,
								`${p}.attn.v_sconv.weight_proj`,
							];
					const bufs = [data, meta] as const;
					for (let b = 0; b < blockSourceNames.length; b++) {
						const srcName = blockSourceNames[b]!;
						const spec = plan.denseBySourceName.get(srcName);
						if (!spec) throw new RangeError(`Pack missing Q4 attention projection ${srcName}`);
						fusedSourceNames.add(srcName);
						const startRow = layout.starts[b]!;
						for (let pi = 0; pi < 2; pi++) {
							const plane = spec.planes[pi]!;
							await uploads.stream(
								device,
								pack,
								plane.globalOffset,
								spec.uploadBytes[pi]!,
								bufs[pi]!,
								startRow * rowStrides[pi]!,
								PACK_UPLOAD_CHUNK_BYTES,
								(n) => bump("Loading quantized attention", n),
								reserveUpload,
								readSlice,
								loadSignal,
							);
						}
					}
					fusedAttnByLayer.push({ data, meta, layout });
				}
			}

			for (const spec of plan.denseBySourceName.values()) {
				loadSignal.throwIfAborted();
				if (fusedSourceNames.has(spec.sourceName)) continue;
				const data = mkStorage(spec.uploadBytes[0]!);
				const meta = mkStorage(spec.uploadBytes[1]!);
				await uploads.stream(
					device,
					pack,
					spec.planes[0]!.globalOffset,
					spec.uploadBytes[0]!,
					data,
					0,
					PACK_UPLOAD_CHUNK_BYTES,
					(n) => bump("Loading quantized dense weights", n),
					reserveUpload,
					readSlice,
					loadSignal,
				);
				await uploads.stream(
					device,
					pack,
					spec.planes[1]!.globalOffset,
					spec.uploadBytes[1]!,
					meta,
					0,
					PACK_UPLOAD_CHUNK_BYTES,
					(n) => bump("Loading quantized dense weights", n),
					reserveUpload,
					readSlice,
					loadSignal,
				);
				denseByName.set(spec.sourceName, { data, meta });
			}

			// 4. Pre-quantized Q3_G64 or Q25_G64 MoE experts (zero GPU re-quantization)
			let q3ExpertsByLayer: Array<{ w13: Q3ExpertBuffers; w2: Q3ExpertBuffers }> | undefined;
			let q25ExpertsByLayer: Array<{ w13: Q25ExpertBuffers; w2: Q25ExpertBuffers }> | undefined;
			if (moeFormat === "q25") {
				q25ExpertsByLayer = [];
				for (const layerSpec of plan.expertsByLayer) {
					loadSignal.throwIfAborted();
					if (layerSpec.format !== "q25") {
						throw new RangeError(`Layer ${layerSpec.layerIdx} expert format "${layerSpec.format}" is not "q25"`);
					}
					const uploadQ25 = async (
						planes: ReadonlyArray<{ globalOffset: number; bytes: number }>,
					): Promise<Q25ExpertBuffers> => {
						const packed = mkStorage(planes[0]!.bytes);
						const scales = mkStorage(planes[1]!.bytes);
						for (const [plane, dst] of [
							[planes[0]!, packed],
							[planes[1]!, scales],
						] as const) {
							await uploads.stream(
								device,
								pack,
								plane.globalOffset,
								plane.bytes,
								dst,
								0,
								PACK_UPLOAD_CHUNK_BYTES,
								(n) => bump(`Loading layer ${layerSpec.layerIdx + 1}/${cfg.numHiddenLayers} Q25 experts`, n),
								reserveUpload,
								readSlice,
								loadSignal,
							);
						}
						return { packed, scales };
					};
					q25ExpertsByLayer.push({
						w13: await uploadQ25(layerSpec.w13.planes),
						w2: await uploadQ25(layerSpec.w2.planes),
					});
				}
			} else {
				q3ExpertsByLayer = [];
				for (const layerSpec of plan.expertsByLayer) {
					loadSignal.throwIfAborted();
					if (layerSpec.format !== "q3") {
						throw new RangeError(`Layer ${layerSpec.layerIdx} expert format "${layerSpec.format}" is not "q3"`);
					}
					const uploadQ3 = async (planes: ReadonlyArray<{ globalOffset: number; bytes: number }>): Promise<Q3ExpertBuffers> => {
						const lo = mkStorage(planes[0]!.bytes);
						const hi = mkStorage(planes[1]!.bytes);
						const scales = mkStorage(planes[2]!.bytes);
						for (const [plane, dst] of [
							[planes[0]!, lo],
							[planes[1]!, hi],
							[planes[2]!, scales],
						] as const) {
							await uploads.stream(
								device,
								pack,
								plane.globalOffset,
								plane.bytes,
								dst,
								0,
								PACK_UPLOAD_CHUNK_BYTES,
								(n) => bump(`Loading layer ${layerSpec.layerIdx + 1}/${cfg.numHiddenLayers} Q3 experts`, n),
								reserveUpload,
								readSlice,
								loadSignal,
							);
						}
						return { lo, hi, scales };
					};
					q3ExpertsByLayer.push({
						w13: await uploadQ3(layerSpec.w13.planes),
						w2: await uploadQ3(layerSpec.w2.planes),
					});
				}
			}

			await uploads.finish();
			await waitQueueWorkDone(device, loadSignal);
			loadSignal.throwIfAborted();

			const resolveSlice = (name: string): BufferSlice => {
				const loc = bankPlan.byName.get(name);
				if (!loc) throw new RangeError(`Pack missing raw GPU tensor ${name}`);
				return { buffer: bankBuffers[loc.bankIndex]!, offset: loc.bankOffset, size: alignUp4(loc.byteLength) };
			};
			const readMeta = (name: string): Uint8Array => {
				const raw = cpuMeta.get(name);
				if (!raw) throw new RangeError(`Pack missing retained CPU metadata tensor ${name}`);
				return raw;
			};

			const mergedOpts: InklingSpecEngineOptions = {
				...opts,
				onProgress: undefined,
				denseFormat: "q4",
				moeFormat,
				moeKernel: "kstep",
				kvFormat,
				fuseAttnProjections,
				releaseQuantizedSources: false,
			};
			engine = new InklingSpecEngine(
				device,
				cfg,
				bankBuffers,
				resolveSlice,
				readMeta,
				modes,
				mergedOpts,
				null,
				bankPlan,
				true,
				{
					fusedAttnByLayer,
					denseByName,
					q3ExpertsByLayer,
					q25ExpertsByLayer,
					ownedBuffers: preQuantOwned,
				},
				(owned) => {
					engine = owned;
				},
			);
			return engine;
		} catch (err) {
			loadAbort.abort(err);
			await uploads.settle();
			if (engine) destroyResourceSafely(engine);
			else {
				for (const b of preQuantOwned) destroyResourceSafely(b);
				for (const b of bankBuffers) destroyResourceSafely(b);
			}
			throw err;
		}
	}

	/**
	 * Build a real-dimension (`H=2304, I=1152, E=128, topK=8, V=201024, 48 visits`) synthetic timing rig
	 * sharing bounded real-shape weight banks (~3.2 GB of weights) to time the 48-visit K=1..8 speculative
	 * pipeline in Chrome without downloading 19.53 GB. All 24 layers share ONE copy of the dense weights (~54 MB),
	 * and each expert bank is one quantized expert tiled 128x, so the distinct working set is far smaller than the
	 * real 18.9 GB and cache reuse is higher: treat timings as optimistic. Outputs are not checked.
	 */
	static createFullDimTimingRig(
		device: GPUDevice,
		opts: InklingSpecEngineOptions = {},
	): InklingSpecEngine {
		const cfg = INKLING_2_MINI_PUBLISHED_CONFIG;
		validateSpecKvFormat(opts.kvFormat);
		validateDenseFormat(opts.denseFormat);
		const moeKernel = validateMoeKernel(opts.moeKernel);
		const moeFormat = validateMoeFormat(opts.moeFormat);
		assertMoeConfigCompatible(moeFormat, moeKernel, cfg);
		const H = cfg.hiddenSize;
		const I = cfg.intermediateSize;
		const E = cfg.nRoutedExperts;
		const V = cfg.vocabSize;
		const nQ = cfg.numAttentionHeads * cfg.headDim;
		const nKV = cfg.numKeyValueHeads * cfg.headDim;
		const nR = cfg.numAttentionHeads * cfg.dRel;
		const numLoop = cfg.loopEnd - cfg.loopStart;
		const R = cfg.gateRank;
		const K = cfg.sconvKernelSize;

		const modes = new Map<number, "nvfp4" | "mxfp8">();
		for (let i = 0; i < cfg.numHiddenLayers; i++) modes.set(i, i >= 20 ? "mxfp8" : "nvfp4");

		let s = 20260420;
		const rand = () => {
			s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
			return (s / 0xffffffff) * 2 - 1;
		};
		const mkF32 = (n: number, scale: number, bias = 0) => {
			const a = new Float32Array(n);
			for (let i = 0; i < n; i++) a[i] = rand() * scale + bias;
			return a;
		};
		const f32Raw = (a: Float32Array) => new Uint8Array(a.buffer, a.byteOffset, a.byteLength).slice();

		const bankBuffers: GPUBuffer[] = [];
		let engine: InklingSpecEngine | undefined;
		const allocBuf = (size: number): GPUBuffer => {
			const b = device.createBuffer({ size: Math.max(4, alignUp4(size)), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			bankBuffers.push(b);
			return b;
		};
		const uploadBuf = (data: ArrayBufferView): BufferSlice => {
			const ab = toOwnedArrayBuffer(data);
			const b = allocBuf(ab.byteLength);
			device.queue.writeBuffer(b, 0, ab);
			return { buffer: b, offset: 0, size: ab.byteLength };
		};
		const tileBuf = (src: Uint8Array, repeats: number): BufferSlice => {
			const sAb = toOwnedArrayBuffer(src);
			const srcBuf = device.createBuffer({ size: sAb.byteLength, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
			try {
				device.queue.writeBuffer(srcBuf, 0, sAb);
				const total = src.byteLength * repeats;
				const dst = allocBuf(total);
				const enc = device.createCommandEncoder({ label: "spec_timing_rig" });
				for (let r = 0; r < repeats; r++) enc.copyBufferToBuffer(srcBuf, 0, dst, r * src.byteLength, src.byteLength);
				device.queue.submit([enc.finish()]);
				return { buffer: dst, offset: 0, size: alignUp4(total) };
			} finally {
				destroyResourceSafely(srcBuf);
			}
		};

		try {
			// Shared real-shape BF16 weights (exact Inkling dimensions; embed & unembed share one 926 MB bank)
			const vocabBank = tileBuf(encodeF32ToBf16(mkF32(1024 * H, 0.02)), Math.ceil(V / 1024));
			const embedSlice = vocabBank;
			const unembedSlice = vocabBank;
			const normBf16 = encodeF32ToBf16(mkF32(H, 0.05, 1.0));
			const normSlice = uploadBuf(normBf16);
			const q1Slice = uploadBuf(mkF32(H, 0.2));
			const q3Slice = uploadBuf(mkF32(3 * H, 0.2));
			const wqSlice = uploadBuf(encodeF32ToBf16(mkF32(nQ * H, 0.02)));
			const wGateSlice = uploadBuf(encodeF32ToBf16(mkF32(nQ * H, 0.02)));
			const wrSlice = uploadBuf(encodeF32ToBf16(mkF32(nR * H, 0.02)));
			const wSinkSlice = uploadBuf(encodeF32ToBf16(mkF32(cfg.numAttentionHeads * H, 0.02)));
			const wkSlice = uploadBuf(encodeF32ToBf16(mkF32(nKV * H, 0.02)));
			const wvSlice = uploadBuf(encodeF32ToBf16(mkF32(nKV * H, 0.02)));
			const woSlice = uploadBuf(encodeF32ToBf16(mkF32(H * nQ, 0.02)));
			const hSconvSlice = uploadBuf(encodeF32ToBf16(mkF32(H * K, 0.1)));
			const kvSconvSlice = uploadBuf(encodeF32ToBf16(mkF32(nKV * K, 0.1)));
			const kvDynStaticSlice = uploadBuf(encodeF32ToBf16(mkF32(K * nKV, 0.1)));
			const kvDynProjSlice = uploadBuf(encodeF32ToBf16(mkF32(cfg.numKeyValueHeads * K * H, 0.02)));
			const routerWSlice = uploadBuf(encodeF32ToBf16(mkF32(E * H, 0.03)));
			const routerBiasSlice = uploadBuf(mkF32(E, 0.2));

			// 2 real-shape NVFP4 banks + 1 real-shape MXFP8 bank (~2.20 GB total, matching nvfp4-grouped-moe-bench.ts)
			const qN13 = quantizeNVFP4(mkF32(2 * I * H, 0.05), 1, 2 * I, H);
			const qN2 = quantizeNVFP4(mkF32(H * I, 0.05), 1, H, I);
			const qM13 = quantizeMXFP8(mkF32(2 * I * H, 0.05), 1, 2 * I, H);
			const qM2 = quantizeMXFP8(mkF32(H * I, 0.05), 1, H, I);
			const nvBanks = [0, 1].map(() => ({
				w13: tileBuf(qN13.weight, E),
				s13: tileBuf(qN13.scales, E),
				w2: tileBuf(qN2.weight, E),
				s2: tileBuf(qN2.scales, E),
			}));
			const mxBank = {
				w13: tileBuf(qM13.weight, E),
				s13: tileBuf(qM13.scales, E),
				w2: tileBuf(qM2.weight, E),
				s2: tileBuf(qM2.scales, E),
			};

			// Metadata blobs
			const cpQRaw = f32Raw(mkF32(2 * numLoop * H, 0.2));
			const qScaleRaw = encodeF32ToBf16(mkF32(nQ, 0.05, 1.0));
			const relScaleRaw = encodeF32ToBf16(mkF32(nR, 0.05, 1.0));
			const relProjRaw = encodeF32ToBf16(mkF32(cfg.dRel * cfg.relExtent, 0.1));
			const ctrlDownRaw = encodeF32ToBf16(mkF32(R * 2 * H, 0.02));
			const ctrlFgRaw = encodeF32ToBf16(mkF32(H * R, 0.02));
			const amax13Raw = f32Raw(new Float32Array(E).fill(qN13.expertScales[0]! * NVFP4_OUTER_DENOM));
			const amax2Raw = f32Raw(new Float32Array(E).fill(qN2.expertScales[0]! * NVFP4_OUTER_DENOM));
			const denomRaw = f32Raw(new Float32Array([NVFP4_OUTER_DENOM]));

			const resolveSlice = (name: string): BufferSlice => {
				if (name === "model.llm.embed.weight") return { buffer: embedSlice.buffer, offset: 0, size: V * H * 2 };
				if (name === "model.llm.unembed.weight") return { buffer: unembedSlice.buffer, offset: 0, size: V * H * 2 };
				if (name === "model.llm.embed_norm.weight") return normSlice;
				if (name === "model.llm.attn_res.output_query") return q1Slice;
				if (name.startsWith("model.llm.attn_res.attn_queries.")) {
					const idx = Number(name.split(".").pop()) + 1;
					return isSlidingLayer(cfg, idx) ? q1Slice : q3Slice;
				}
				if (name.startsWith("model.llm.attn_res.mlp_queries.")) return q1Slice;
				const m = name.match(/^model\.llm\.layers\.(\d+)\.(.+)$/);
				if (!m) throw new RangeError(`Unhandled timing rig tensor ${name}`);
				const li = Number(m[1]);
				const tail = m[2]!;
				const isMx = modes.get(li) === "mxfp8";
				const nb = nvBanks[li & 1]!;
				if (tail === "attn_norm.weight" || tail === "mlp_norm.weight") return normSlice;
				if (tail === "attn.wq_du.weight") return wqSlice;
				if (tail === "attn.gate_attn.weight") return wGateSlice;
				if (tail === "attn.wr_du.weight") return wrSlice;
				if (tail === "attn.attn_sink_proj.weight") return wSinkSlice;
				if (tail === "attn.wk_dv.weight") return wkSlice;
				if (tail === "attn.wv_dv.weight") return wvSlice;
				if (tail === "attn.wo_ud.weight") return woSlice;
				if (tail === "attn_sconv.weight" || tail === "mlp_sconv.weight") return hSconvSlice;
				if (tail === "attn.k_sconv.weight" || tail === "attn.v_sconv.weight") return kvSconvSlice;
				if (tail === "attn.k_sconv.static_w" || tail === "attn.v_sconv.static_w") return kvDynStaticSlice;
				if (tail === "attn.k_sconv.weight_proj" || tail === "attn.v_sconv.weight_proj") return kvDynProjSlice;
				if (tail === "mlp.gate.weight") return routerWSlice;
				if (tail === "mlp.gate.bias") return routerBiasSlice;
				if (tail === "mlp.experts.w13_weight") return isMx ? mxBank.w13 : nb.w13;
				if (tail === "mlp.experts.w13_weight_scale") return isMx ? mxBank.s13 : nb.s13;
				if (tail === "mlp.experts.w2_weight") return isMx ? mxBank.w2 : nb.w2;
				if (tail === "mlp.experts.w2_weight_scale") return isMx ? mxBank.s2 : nb.s2;
				throw new RangeError(`Unhandled timing rig tensor ${name}`);
			};

			const readMeta = (name: string): Uint8Array => {
				if (name === "model.llm.norm.weight") return normBf16;
				if (name === "model.llm.middle_cycle_cross_pass_queries" || name === "model.llm.middle_cycle_cross_pass_kv_queries") return cpQRaw;
				if (name.endsWith("norm.weight")) return normBf16;
				if (name.endsWith("q_l2_clip.scale")) return qScaleRaw;
				if (name.endsWith("rel_l2_clip.scale")) return relScaleRaw;
				if (name.endsWith("rel_logits_proj.proj")) return relProjRaw;
				if (name.endsWith("down_weight")) return ctrlDownRaw;
				if (name.endsWith("forget_weight") || name.endsWith("gain_weight")) return ctrlFgRaw;
				if (name.endsWith("w13_weight_amax")) return amax13Raw;
				if (name.endsWith("w2_weight_amax")) return amax2Raw;
				if (name.endsWith("outer_scale_denominator")) return denomRaw;
				throw new RangeError(`Unhandled timing rig metadata ${name}`);
			};

			engine = new InklingSpecEngine(
				device, cfg, bankBuffers, resolveSlice, readMeta, modes, opts, null, null, false, null,
				(owned) => {
					engine = owned;
				},
			);
			return engine;
		} catch (err) {
			if (engine) destroyResourceSafely(engine);
			else for (const b of bankBuffers) destroyResourceSafely(b);
			throw err;
		}
	}

	get currentPosition(): number {
		return this.position;
	}

	/** Positions currently allocated in each global KV visit; grows on demand up to maxGlobalPositions. */
	get globalPositionCapacity(): number {
		this.assertAlive();
		return this.allocatedGlobalPositions;
	}

	private assertAlive(): void {
		if (this.destroyed) throw new Error("InklingSpecEngine has been destroyed");
	}

	private getUniform(key: string, data: ArrayBufferView | ArrayBuffer, forceWrite = false): GPUBuffer {
		let b = this.uniformCache.get(key);
		let created = false;
		if (!b) {
			const bytes = data instanceof ArrayBuffer ? data.byteLength : data.byteLength;
			b = this.device.createBuffer({
				size: Math.max(16, alignUp4(bytes)),
				usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
			});
			this.ownedBuffers.push(b);
			this.uniformCache.set(key, b);
			created = true;
		}
		if (created || forceWrite || !this.useBakedPlan) {
			if (data instanceof ArrayBuffer) {
				this.device.queue.writeBuffer(b, 0, data);
			} else {
				this.device.queue.writeBuffer(b, 0, toOwnedArrayBuffer(data));
			}
			this.curVerifyWriteBuffers++;
		}
		return b;
	}

	private resId(obj: GPUBuffer | GPUComputePipeline): number {
		if ("getBindGroupLayout" in obj) {
			let id = this.pipeIds.get(obj);
			if (!id) {
				id = this.nextResId++;
				this.pipeIds.set(obj, id);
			}
			return id;
		}
		let id = this.bufIds.get(obj);
		if (!id) {
			id = this.nextResId++;
			this.bufIds.set(obj, id);
		}
		return id;
	}

	private bg(pipe: GPUComputePipeline, entries: [number, GPUBuffer | BufferSlice][]): GPUBindGroup {
		this.curVerifyBgLookups++;
		let key = String(this.resId(pipe));
		for (let i = 0; i < entries.length; i++) {
			const [binding, res] = entries[i]!;
			if ("buffer" in res) {
				key += `|${binding}:${this.resId(res.buffer)}:${res.offset}:${res.size}`;
			} else {
				key += `|${binding}:${this.resId(res)}`;
			}
		}
		let cached = this.bgCache.get(key);
		if (!cached) {
			cached = this.device.createBindGroup({
				layout: pipe.getBindGroupLayout(0),
				entries: entries.map(([binding, res]) => {
					if ("buffer" in res) {
						return { binding, resource: { buffer: res.buffer, offset: res.offset, size: res.size } };
					}
					return { binding, resource: { buffer: res } };
				}),
			});
			this.bgCache.set(key, cached);
		}
		return cached;
	}

	/** Reset KV caches, all 192 SConv states, and token position to 0. */
	reset(): void {
		this.assertAlive();
		this.position = 0;
		this.gpuAnchorPos = -1;
		this.stateSnapshots.invalidateAll();
		const enc = this.device.createCommandEncoder({ label: "spec_reset" });
		for (const vc of this.visitCaches) {
			enc.clearBuffer(vc.slotA);
			enc.clearBuffer(vc.slotB);
		}
		enc.clearBuffer(this.kvConvStateBuf);
		enc.clearBuffer(this.hConvStateBuf);
		this.device.queue.submit([enc.finish()]);
	}

	/**
	 * Copy the decode state at the current position (sliding-window KV rings and all short-conv states) to a new GPU
	 * buffer. Global KV is position-indexed and preserved across growth, so the snapshot stays restorable until reset()
	 * or a restore to an earlier position. Await `snapshot.ready` before restoring; call `destroy()` to free it.
	 */
	captureState(): InklingStateSnapshot {
		this.assertAlive();
		return this.stateSnapshots.capture(this.position, this.stateSources());
	}

	/** Resume at a snapshot taken by `captureState`; later snapshots become invalid. */
	restoreState(snapshot: InklingStateSnapshot): void {
		this.assertAlive();
		this.position = this.stateSnapshots.restore(snapshot);
		this.gpuAnchorPos = -1;
	}

	/** Monotonic prefix-intactness cursor for fail-closed incremental KV delta export. */
	getPrefixMark(): InklingStatePrefixMark {
		return this.stateSnapshots.getPrefixMark();
	}

	/** True iff no reset, import, or rewind below `position` has occurred since `mark`. */
	isPrefixIntact(mark: InklingStatePrefixMark, position: number): boolean {
		return this.stateSnapshots.isPrefixIntact(mark, position);
	}

	private async withStableGlobalKv<T>(
		snapshot: InklingStateSnapshot,
		run: (checkEpoch: () => void) => Promise<T>,
	): Promise<T> {
		for (let attempt = 0; ; attempt++) {
			while (this.globalGrowth) await this.globalGrowth.catch(() => {});
			this.assertAlive();
			const epoch = this.globalGrowthEpoch;
			try {
				const result = await run(() => {
					if (this.globalGrowthEpoch !== epoch) throw new GlobalKvGrewDuringExport();
				});
				this.assertAlive();
				return result;
			} catch (err) {
				// Retry if a concurrent KV growth bumped globalGrowthEpoch and retired old KV buffers mid-export
				// (which can surface either via checkEpoch() or as a WebGPU validation error on an in-flight batch).
				const grewDuringExport =
					!this.destroyed &&
					snapshot.valid &&
					(err instanceof GlobalKvGrewDuringExport || this.globalGrowthEpoch !== epoch);
				if (grewDuringExport && attempt < 4) continue;
				throw err;
			}
		}
	}

	/**
	 * Copy a valid snapshot's decode state to the CPU for persistence: the global-KV prefix for positions below it
	 * (read from the live caches, unchanged while the snapshot is valid) plus its sliding rings and conv states.
	 */
	async exportState(snapshot: InklingStateSnapshot, maxStateBytes = Number.POSITIVE_INFINITY): Promise<InklingExportedState> {
		if (typeof maxStateBytes !== "number" || Number.isNaN(maxStateBytes) || maxStateBytes < 0) {
			throw new RangeError(`InklingSpecEngine: invalid maxStateBytes ${maxStateBytes}`);
		}
		return this.withStableGlobalKv(snapshot, (checkEpoch) => {
			const globals = this.exportGlobals(snapshot.position);
			if (snapshot.bytes + globals.reduce((sum, range) => sum + range.bytes, 0) > maxStateBytes) {
				throw new RangeError("InklingSpecEngine: checkpoint exceeds the export byte budget");
			}
			return this.stateSnapshots.exportSnapshot(snapshot, this.stateLayout(), globals, checkEpoch);
		});
	}

	/**
	 * Copy only newly grown global-KV ranges `[startPosition .. snapshot.position)` plus sliding rings & conv states
	 * to the CPU for incremental v3 persistence.
	 */
	async exportStateDelta(
		snapshot: InklingStateSnapshot,
		startPosition: number,
		maxStateBytes = Number.POSITIVE_INFINITY,
	): Promise<InklingDeltaExportedState> {
		if (typeof maxStateBytes !== "number" || Number.isNaN(maxStateBytes) || maxStateBytes < 0) {
			throw new RangeError(`InklingSpecEngine: invalid maxStateBytes ${maxStateBytes}`);
		}
		return this.withStableGlobalKv(snapshot, (checkEpoch) => {
			if (!Number.isSafeInteger(startPosition) || startPosition < 0 || startPosition > snapshot.position || startPosition % 8 !== 0) {
				throw new RangeError(`InklingSpecEngine: invalid delta startPosition ${startPosition}`);
			}
			const meta = this.exportGlobals(snapshot.position);
			if (snapshot.bytes + meta.reduce((sum, range) => sum + range.bytes, 0) > maxStateBytes) {
				throw new RangeError("InklingSpecEngine: checkpoint exceeds the export byte budget");
			}
			const globals = meta.map((g) => {
				if (!g.strideBytes) throw new RangeError("InklingSpecEngine: global KV buffer stride is not aligned");
				const offset = startPosition * g.strideBytes;
				return {
					buffer: g.buffer,
					offset,
					bytes: g.bytes - offset,
					fullBytes: g.bytes,
					strideBytes: g.strideBytes,
					blockHeads: g.blockHeads,
				};
			});
			return this.stateSnapshots.exportSnapshotRange(snapshot, this.stateLayout(), globals, startPosition, checkEpoch);
		});
	}

	/** Bytes `exportState` returns for a snapshot (or the current position), without reading GPU buffers. */
	exportBytes(snapshot?: InklingStateSnapshot): number {
		this.assertAlive();
		const position = snapshot?.position ?? this.position;
		if (!Number.isSafeInteger(position) || position < 0 || position > this.maxGlobalPositions) {
			throw new RangeError(`InklingSpecEngine: position ${position} exceeds maxGlobalPositions ${this.maxGlobalPositions}`);
		}
		const bytes = snapshot ? snapshot.bytes : this.stateSources().reduce((sum, buffer) => sum + buffer.size, 0);
		if (!Number.isSafeInteger(bytes) || bytes < 0) {
			throw new RangeError(`InklingSpecEngine: invalid snapshot bytes ${bytes}`);
		}
		const blocked = this.kvFormat === "kv35_hadamard";
		const targetSlots =
			position <= this.allocatedGlobalPositions
				? this.allocatedGlobalPositions
				: this.nextAllocatedGlobalPositions(position);
		const exportSlots = blocked
			? Math.ceil(position / 8) * 8
			: Math.min(targetSlots, Math.ceil(position / 8) * 8);
		const slotDivisor = blocked
			? kvPaddedPositionsKv35(this.allocatedGlobalPositions)
			: this.allocatedGlobalPositions;
		let total = bytes;
		for (const buffer of this.globalKvBuffers()) {
			if (slotDivisor <= 0 || buffer.size % slotDivisor !== 0) {
				throw new RangeError(`InklingSpecEngine: KV buffer size is not divisible by ${slotDivisor} slots`);
			}
			total += exportSlots * (buffer.size / slotDivisor);
		}
		return total;
	}

	private exportGlobals(position: number) {
		const blockedBy8 = this.kvFormat === "kv35_hadamard";
		const slotDivisor = blockedBy8
			? kvPaddedPositionsKv35(this.allocatedGlobalPositions)
			: this.allocatedGlobalPositions;
		return this.globalKvBuffers().map((buffer) => ({
			buffer,
			bytes: kvPrefixBytes(
				buffer,
				this.allocatedGlobalPositions,
				position,
				blockedBy8,
			),
			...(slotDivisor > 0 && buffer.size % slotDivisor === 0 ? { strideBytes: buffer.size / slotDivisor } : {}),
			blockHeads: blockedBy8 ? this.config.numKeyValueHeads : 1,
		}));
	}

	/** Validate engine/layout/part lengths before growing lazy global KV buffers on GPU. */
	private validateImportPreflight(header: InklingStateImportHeader): void {
		if (!Number.isSafeInteger(header.position) || header.position < 0 || header.position > this.maxGlobalPositions) {
			throw new RangeError(`InklingSpecEngine: exported position ${header.position} exceeds maxGlobalPositions`);
		}
		if (header.engine !== "InklingSpecEngine" || header.layout !== this.stateLayout()) {
			throw new Error("InklingSpecEngine: exported state is for a different engine or layout");
		}
		const globals = this.globalKvBuffers();
		const sources = this.stateSources();
		if (!Array.isArray(header.partLengths) || header.partLengths.length !== globals.length + 1) {
			throw new Error(
				`InklingSpecEngine: exported state has ${Array.isArray(header.partLengths) ? header.partLengths.length : "invalid"} parts`,
			);
		}
		let expectedSnap = 0;
		for (const b of sources) {
			if (!Number.isSafeInteger(b.size) || b.size < 0 || b.size % 4 !== 0) {
				throw new RangeError(`InklingSpecEngine: state buffer size ${b.size} is not a multiple of 4`);
			}
			expectedSnap += b.size;
		}
		if (header.partLengths[globals.length] !== expectedSnap) {
			throw new Error("InklingSpecEngine: exported state bytes do not match the engine");
		}
		const blocked = this.kvFormat === "kv35_hadamard";
		const slotDivisor = blocked
			? kvPaddedPositionsKv35(this.allocatedGlobalPositions)
			: this.allocatedGlobalPositions;
		const roundedSlots = Math.ceil(header.position / 8) * 8;
		for (let i = 0; i < globals.length; i++) {
			const buffer = globals[i]!;
			const partLen = header.partLengths[i]!;
			if (slotDivisor <= 0 || buffer.size % slotDivisor !== 0) {
				throw new RangeError(`KV buffer of ${buffer.size} bytes is not ${slotDivisor} equal slots`);
			}
			const slotBytes = buffer.size / slotDivisor;
			const maximum = roundedSlots * slotBytes;
			const minimum = blocked ? maximum : header.position * slotBytes;
			if (
				!Number.isSafeInteger(partLen) ||
				partLen % 4 !== 0 ||
				partLen < minimum ||
				partLen > maximum ||
				(!blocked && partLen % slotBytes !== 0)
			) {
				throw new Error("InklingSpecEngine: exported KV prefix length does not match the saved position");
			}
		}
	}

	/** Load a state from `exportState` (same layout, enough positions); snapshots above `preserveSnapshotsThrough` become invalid. */
	async importState(
		state: InklingExportedState,
		_prefixTokens?: readonly number[],
		preserveSnapshotsThrough?: number,
	): Promise<void> {
		this.assertAlive();
		if (!Array.isArray(state.parts)) {
			throw new Error("InklingSpecEngine: exported state parts must be an array");
		}
		this.validateImportPreflight({
			engine: state.engine,
			layout: state.layout,
			position: state.position,
			partLengths: state.parts.map((p) => p.byteLength),
		});
		if (state.position > this.allocatedGlobalPositions) await this.ensureGlobalPositions(state.position);
		// A smaller import still needs to wait for queued copies into the replacement cache.
		while (this.globalGrowth) await this.globalGrowth.catch(() => {});
		this.assertAlive();
		if (state.position > this.allocatedGlobalPositions) await this.ensureGlobalPositions(state.position);
		await this.stateSnapshots.importStateChecked(state, this.stateLayout(), this.globalKvBuffers(), this.stateSources(), {
			slots: this.allocatedGlobalPositions,
			blockedBy8: this.kvFormat === "kv35_hadamard",
		}, () => this.reset(), (position) => {
			this.position = position;
			this.gpuAnchorPos = -1;
		}, preserveSnapshotsThrough);
	}

	/** Stream a verified v3 state directly into GPU buffers in bounded batches without buffering the whole state in JS RAM. */
	async importStateStream(
		header: InklingStateImportHeader,
		stream: (writer: InklingStateStreamWriter) => Promise<void>,
		_prefixTokens?: readonly number[],
		preserveSnapshotsThrough?: number,
	): Promise<void> {
		this.assertAlive();
		this.validateImportPreflight(header);
		if (header.position > this.allocatedGlobalPositions) await this.ensureGlobalPositions(header.position);
		while (this.globalGrowth) await this.globalGrowth.catch(() => {});
		this.assertAlive();
		if (header.position > this.allocatedGlobalPositions) await this.ensureGlobalPositions(header.position);
		await this.stateSnapshots.importStateStream(
			header,
			this.stateLayout(),
			this.globalKvBuffers(),
			this.stateSources(),
			{
				slots: this.allocatedGlobalPositions,
				blockedBy8: this.kvFormat === "kv35_hadamard",
			},
			stream,
			() => this.reset(),
			(position) => {
				this.position = position;
				this.gpuAnchorPos = -1;
			},
			preserveSnapshotsThrough,
		);
	}

	/** Buffers `captureState` copies: sliding-window KV rings and all short-conv states. */
	private stateSources(): GPUBuffer[] {
		const sources: GPUBuffer[] = [];
		for (const vc of this.visitCaches) if (vc.isSliding) sources.push(vc.slotA, vc.slotB);
		sources.push(this.kvConvStateBuf, this.hConvStateBuf);
		return sources;
	}

	private globalKvBuffers(): GPUBuffer[] {
		const out: GPUBuffer[] = [];
		for (const vc of this.visitCaches) if (!vc.isSliding) out.push(vc.slotA, vc.slotB);
		return out;
	}

	/** Exported states import only into an engine with the same KV format and per-visit cache geometry. */
	private stateLayout(): string {
		const visits = this.visitCaches.map((vc) => {
			if (vc.isSliding) return `s${vc.slotA.size}/${vc.slotB.size}`;
			const slots = this.kvFormat === "kv35_hadamard" ? kvPaddedPositionsKv35(vc.slots) : vc.slots;
			return `g${vc.slotA.size / slots}/${vc.slotB.size / slots}`;
		});
		return `spec:${this.kvFormat}:${visits.join(",")}:conv${this.kvConvStateBuf.size}/${this.hConvStateBuf.size}`;
	}

	private makeBufferSet(sizes: readonly number[], usage: GPUBufferUsageFlags): GPUBuffer[] {
		const buffers: GPUBuffer[] = [];
		try {
			for (const size of sizes) {
				if (size > this.device.limits.maxBufferSize || size > this.device.limits.maxStorageBufferBindingSize) {
					throw new RangeError(`KV cache buffer of ${size} bytes exceeds this device's storage-buffer limit`);
				}
				buffers.push(this.device.createBuffer({ size: alignUp4(size), usage }));
			}
			return buffers;
		} catch (error) {
			for (const buffer of buffers) destroyResourceSafely(buffer);
			throw error;
		}
	}

	private makeKvBuffers(maxSlots: number): [GPUBuffer, GPUBuffer] {
		const kvHeads = this.config.numKeyValueHeads;
		const sizes =
			this.kvFormat === "f16"
				? [kvSlotWordsF16(maxSlots, kvHeads) * 4, kvSlotWordsF16(maxSlots, kvHeads) * 4]
				: this.kvFormat === "kv35_hadamard"
					? [kvCombinedWordsKv35(maxSlots, kvHeads) * 4, kvCombinedMetaWordsKv35(maxSlots, kvHeads) * 4]
					: [kvCombinedWordsQ8(maxSlots, kvHeads) * 4, kvCombinedMetaWordsQ8(maxSlots, kvHeads) * 4];
		return this.makeBufferSet(sizes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST) as [GPUBuffer, GPUBuffer];
	}

	/**
	 * Chunks per (token, head) the attention partial scratch holds with `positions` global positions allocated: the
	 * 128-position split of the sliding window and of global visits, and the shared-decode global split when active.
	 */
	private attentionScratchChunks(positions: number): number {
		const legacy = Math.max(1, Math.ceil(Math.max(this.config.slidingWindowSize + MAX_VERIFY_TOKENS, positions) / CHUNK));
		const slideShared = Math.ceil((this.config.slidingWindowSize + MAX_VERIFY_TOKENS) / 32);
		return this.kv35SharedGlobal ? Math.max(legacy, kv35SharedMaxChunks(positions), slideShared) : legacy;
	}

	private makeAttentionScratch(maxChunks: number): [GPUBuffer, GPUBuffer, GPUBuffer] {
		const heads = this.config.numAttentionHeads;
		return this.makeBufferSet(
			[
				MAX_VERIFY_TOKENS * heads * maxChunks * 4,
				MAX_VERIFY_TOKENS * heads * maxChunks * 4,
				MAX_VERIFY_TOKENS * heads * maxChunks * HEAD_DIM * 4,
			],
			GPUBufferUsage.STORAGE,
		) as [GPUBuffer, GPUBuffer, GPUBuffer];
	}

	private nextAllocatedGlobalPositions(required: number): number {
		if (!Number.isSafeInteger(required) || required < 0 || required > this.maxGlobalPositions) {
			throw new RangeError(`seqLen (${required}) exceeds maxGlobalPositions (${this.maxGlobalPositions})`);
		}
		let next = this.allocatedGlobalPositions;
		if (!Number.isSafeInteger(next) || next < 1) {
			throw new RangeError(`allocatedGlobalPositions (${next}) must be a positive safe integer`);
		}
		while (next < required) {
			const step = Math.min(next, this.maxGlobalPositions - next);
			if (step <= 0) break;
			next += step;
		}
		return next;
	}

	async ensureGlobalPositions(required: number): Promise<void> {
		this.assertAlive();
		if (!Number.isSafeInteger(required) || required < 0 || required > this.maxGlobalPositions) {
			throw new RangeError(`seqLen (${required}) exceeds maxGlobalPositions (${this.maxGlobalPositions})`);
		}
		if (required <= this.allocatedGlobalPositions) return;
		while (required > this.allocatedGlobalPositions) {
			this.assertAlive();
			if (!this.globalGrowth) this.globalGrowth = this.growGlobalPositions(required);
			const growth = this.globalGrowth;
			try {
				await growth;
			} finally {
				if (this.globalGrowth === growth) this.globalGrowth = null;
			}
		}
		this.assertAlive();
	}

	private async growGlobalPositions(required: number): Promise<void> {
		const next = this.nextAllocatedGlobalPositions(required);
		const maxChunks = this.attentionScratchChunks(next);
		let scratch: [GPUBuffer, GPUBuffer, GPUBuffer] | undefined;
		const fresh: GPUBuffer[] = [];
		const replacements: { vc: SpecVisitCache; slotA: GPUBuffer; slotB: GPUBuffer; oldA: GPUBuffer; oldB: GPUBuffer }[] = [];
		let scopesOpen = 0;
		const popErrorScope = () => {
			scopesOpen--;
			return this.device.popErrorScope();
		};
		try {
			this.device.pushErrorScope("validation");
			scopesOpen++;
			this.device.pushErrorScope("out-of-memory");
			scopesOpen++;
			scratch = this.makeAttentionScratch(maxChunks);
			fresh.push(...scratch);
			for (const vc of this.visitCaches) {
				if (vc.isSliding) continue;
				const [slotA, slotB] = this.makeKvBuffers(next);
				fresh.push(slotA, slotB);
				replacements.push({ vc, slotA, slotB, oldA: vc.slotA, oldB: vc.slotB });
			}
			const enc = this.device.createCommandEncoder({ label: "spec_kv_grow" });
			for (const r of replacements) {
				enc.copyBufferToBuffer(r.oldA, 0, r.slotA, 0, r.oldA.size);
				enc.copyBufferToBuffer(r.oldB, 0, r.slotB, 0, r.oldB.size);
			}
			this.device.queue.submit([enc.finish()]);
			const outOfMemoryScope = popErrorScope();
			const validationScope = popErrorScope();
			const [outOfMemoryError, validationError] = await Promise.all([
				outOfMemoryScope,
				validationScope,
				this.device.queue.onSubmittedWorkDone(),
			]);
			if (outOfMemoryError) throw outOfMemoryError;
			if (validationError) throw validationError;
			this.assertAlive();
		} catch (error) {
			while (scopesOpen > 0) {
				try {
					await popErrorScope().catch(() => null);
				} catch {
					// Ignore secondary popErrorScope failures during rollback.
				}
			}
			for (const buffer of fresh) destroyResourceSafely(buffer);
			throw error;
		}

		const retired = new Set<GPUBuffer>();
		for (const r of replacements) {
			r.vc.slotA = r.slotA;
			r.vc.slotB = r.slotB;
			r.vc.slots = next;
			retired.add(r.oldA).add(r.oldB);
		}
		retired.add(this.pmBuf).add(this.plBuf).add(this.poBuf);
		// Once the larger base scratch covers these chunks, tree verification cannot reuse this extra allocation.
		const tree = this.treeVerifyRes;
		if (tree?.extraScratch && tree.extraScratch.chunks <= maxChunks) {
			const { pm, pl, po } = tree.extraScratch;
			retired.add(pm).add(pl).add(po);
			tree.extraScratch = null;
		}
		[this.pmBuf, this.plBuf, this.poBuf] = scratch!;
		this.allocatedGlobalPositions = next;
		this.globalGrowthEpoch++;
		this.ownedBuffers.push(...fresh);
		this.recordPeak();
		for (let i = this.ownedBuffers.length - 1; i >= 0; i--) {
			if (retired.has(this.ownedBuffers[i]!)) this.ownedBuffers.splice(i, 1);
		}
		this.bakedPlans.clear();
		this.treeBakedPlans.clear();
		this.bgCache.clear();
		for (const buffer of retired) destroyResourceSafely(buffer);
	}

	/** GPU bytes held by live state snapshots. */
	get stateSnapshotBytes(): number {
		return this.stateSnapshots.bytes;
	}

	/**
	 * Sample each picked token (chain verify, prefill and wide prefill) instead of taking the argmax, until reset to
	 * `null`. The noise depends only on (seed, predicted position, token), so verify width, rollback and pipelining do
	 * not change the tokens. `null` runs exactly the greedy kernels and writes nothing extra. Tree verify refuses it.
	 * The first sampled call compiles the sampled kernel and rejects if it fails, leaving the engine greedy.
	 */
	async setSampling(s: InklingSampling | null): Promise<void> {
		this.assertAlive();
		const next = snapshotSampling(s);
		const seq = ++this.samplingSeq;
		this.sampling = null;
		if (next && !this.sampledPass1) {
			const pipe = await createSpecSampledArgmaxPass1(this.device);
			this.assertAlive();
			if (!this.sampledPass1) {
				const params = this.device.createBuffer({ size: SAMPLE_PARAMS_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
				this.ownedBuffers.push(params);
				this.sampledPass1 = { pipe, params };
			}
		}
		if (seq === this.samplingSeq) {
			this.assertAlive();
			this.sampling = next;
		}
	}

	/** Argmax pass 1 for this call: the sampled kernel while sampling (params written for `row0Pos` first), else greedy. */
	private argmaxPass1For(row0Pos: number): { pipe: GPUComputePipeline; params: [number, GPUBuffer][] } {
		const s = this.sampling;
		if (!s) return { pipe: this.specPipes.argmaxPass1, params: [] };
		const sp = this.sampledPass1!;
		this.device.queue.writeBuffer(sp.params, 0, sampleParams(s, row0Pos));
		return { pipe: sp.pipe, params: [[4, sp.params]] };
	}

	/**
	 * Execute ONE complete 48-visit batched K = 1..8 speculative target-verify step in a SINGLE GPU
	 * submission: runs all K tokens through all 48 visits, computes zero-logit-readback GPU argmax +
	 * speculative acceptance, commits all 192 SConv states to `committed = accepted + 1` in VRAM,
	 * and advances `position` (zero-copy ring-safe KV rollback).
	 *
	 * - `mode: "prefill"`: commits ALL K tokens unconditionally (used for prompt prefill or pure batch parity).
	 * - `mode: "speculative"` (default): compares target argmax `tok[k]` against `tokenIds[k + 1]` for `k = 0..K-2`,
	 *   committing `committed = accepted + 1` tokens and returning `nextAnchor = tok[accepted]`.
	 */
	async forwardVerifyBatch(
		tokenIds: number[],
		opts: {
			mode?: "speculative" | "prefill";
			/** Cancel before encoding, including while growing the cache. Submitted batches still finish. */
			signal?: Pick<AbortSignal, "throwIfAborted">;
			readLogits?: boolean;
			readTaps?: boolean;
			/** Commit taps on the GPU instead of mapping them to the host. Prefill forces all K rows before the commit. */
			gpuTapCommit?: GpuTapCommit;
			profileStages?: boolean;
			readGpuMs?: boolean;
			/**
			 * Take `tokenIds[1..K-1]` from this u32 GPU buffer instead of the CPU array (`tokenIds[0]`, the anchor, still
			 * comes from the CPU). The copy runs inside this call's command buffer, so anything submitted earlier on the
			 * same queue (for example a `gpuOnly` draft) has finished writing it. Emitted tokens are rebuilt from the
			 * target's own argmax, which equals the accepted drafts under greedy acceptance.
			 */
			tokenIdsSource?: { buffer: GPUBuffer; offset: number; size: number };
			/**
			 * Take the anchor (`tokenIds[0]`, which is then ignored) from the GPU: the next token of the previous
			 * speculative verify at the current position, copied inside this call's command buffer. That verify may
			 * still be running. A speculative K=1 verify advances the position when it is submitted (it always commits
			 * exactly its anchor), so a caller can submit the next K=1 verify with this flag before awaiting the
			 * previous one: the GPU feeds each step's argmax to the next with no CPU round trip in between. At most two
			 * verifies may be in flight.
			 */
			anchorFromPrevious?: boolean;
			/**
			 * Optional pre-encoded command buffers (e.g. from `InklingDFlash2Drafter.encodeDraftBlock`) to submit
			 * strictly before verification. By default they share its first `device.queue.submit()` call and are not
			 * submitted if validation or encoding throws earlier; `submitPreCommandsEarly` overrides this.
			 */
			preCommandBuffers?: readonly GPUCommandBuffer[];
			/**
			 * Submit `preCommandBuffers` after initial validation, before verify preparation. Queue order is unchanged,
			 * but a later encoding error can leave the draft submitted, so the caller must reset both engines. Default false.
			 */
			submitPreCommandsEarly?: boolean;
			/** Include the tap commit in the verify submission when the encoded draft supports it. */
			combineGpuTapCommit?: boolean;
		} = {},
	): Promise<InklingVerifyBatchResult> {
		this.assertAlive();
		opts.signal?.throwIfAborted();
		const preCommands = opts.preCommandBuffers ? [...opts.preCommandBuffers] : [];
		const K = tokenIds.length;
		if (K < 1 || K > MAX_VERIFY_TOKENS) {
			throw new RangeError(`Batch size K (${K}) must be in 1..${MAX_VERIFY_TOKENS}`);
		}
		const gpuTapCommit = opts.gpuTapCommit;
		if (gpuTapCommit && (gpuTapCommit.device !== this.device || opts.readTaps)) {
			throw new Error("GPU tap commit requires the same device without host tap readback");
		}
		const idSrc = opts.tokenIdsSource;
		if (idSrc && K > 1 && (!Number.isSafeInteger(idSrc.offset) || idSrc.offset < 0 || idSrc.size < (K - 1) * 4 || idSrc.offset % 4 !== 0 || idSrc.offset + (K - 1) * 4 > idSrc.buffer.size)) {
			throw new RangeError(`tokenIdsSource must hold ${K - 1} u32 ids at a 4-byte-aligned offset`);
		}
		const cfg = this.config;
		for (let k = 0; k < K; k++) {
			const t = tokenIds[k]!;
			if (!Number.isInteger(t) || t < 0 || t >= cfg.vocabSize) {
				throw new RangeError(`tokenIds[${k}]=${t} out of bounds [0, ${cfg.vocabSize})`);
			}
		}
		if (this.position + K > this.allocatedGlobalPositions) {
			await this.ensureGlobalPositions(this.position + K);
			opts.signal?.throwIfAborted();
		}
		this.assertAlive();
		const basePos = this.position;
		const seqLen = basePos + K;
		if (seqLen > this.maxGlobalPositions) {
			throw new RangeError(`seqLen (${seqLen}) exceeds maxGlobalPositions (${this.maxGlobalPositions})`);
		}
		if (opts.anchorFromPrevious && (opts.mode === "prefill" || this.gpuAnchorPos !== basePos)) {
			throw new Error("anchorFromPrevious needs a speculative verify whose previous speculative verify ended at the current position");
		}
		// A speculative K=1 verify always commits exactly its anchor, so it can advance the position at submit.
		const advanceAtSubmit = K === 1 && (opts.mode ?? "speculative") === "speculative";
		const slotAlt = this.verifyReadSlot === 1;
		const acceptReadBuf = slotAlt ? this.acceptReadBufAlt : this.acceptReadBuf;
		if (acceptReadBuf.mapState !== "unmapped") throw new Error("At most two verifies may be in flight");
		this.verifyReadSlot = slotAlt ? 0 : 1;
		if (opts.submitPreCommandsEarly && preCommands.length > 0) {
			this.device.queue.submit(preCommands.splice(0));
		}

		const mode = opts.mode ?? "speculative";
		const wallStart = performance.now();
		this.curVerifyWriteBuffers = 0;
		this.curVerifyBgLookups = 0;
		const H = cfg.hiddenSize;
		const nQ = cfg.numAttentionHeads * cfg.headDim;
		const nKV = cfg.numKeyValueHeads * cfg.headDim;
		const nR = cfg.numAttentionHeads * cfg.dRel;
		const E = cfg.nRoutedExperts;
		const I = cfg.intermediateSize;
		const topK = cfg.numExpertsPerTok;
		const numLoop = cfg.loopEnd - cfg.loopStart;
		const maxK = MAX_VERIFY_TOKENS;
		const totalVisits = this.schedule.length;
		const useBaked = this.useBakedPlan;
		const profileStages = opts.profileStages === true && this.hasTimestampQuery;
		// A timestamp pair that begins in one submit and ends in a later one loses the Metal device
		// ("Insufficient Memory" command-buffer failure), so each piece of a split verify gets its own pair.
		const wantTs = (profileStages || opts.readGpuMs !== false) && this.hasTimestampQuery;
		let tsPairs = 1;

		// 1. Upload candidate token IDs (1 writeBuffer)
		this.tokStage.fill(0);
		for (let k = 0; k < K; k++) this.tokStage[k] = tokenIds[k]!;
		this.device.queue.writeBuffer(this.tokensBuf, 0, this.tokStage);
		this.curVerifyWriteBuffers++;
		// Row k predicts position basePos + k + 1. Baked plans bind the same params buffer, so it is written every call.
		const argmaxPass1 = this.argmaxPass1For(basePos + 1);
		const sampled = argmaxPass1.params.length > 0;
		if (sampled) this.curVerifyWriteBuffers++;

		const slidingRing = cfg.slidingWindowSize + maxK;
		const slidingSpan = verifyAttentionSpan(
			{
				seqLen,
				numQueries: K,
				window: cfg.slidingWindowSize,
				ring: slidingRing,
				relExtent: cfg.slidingWindowSize,
			},
			CHUNK,
		);
		const globalSpan = verifyAttentionSpan(
			{
				seqLen,
				numQueries: K,
				window: 0,
				ring: 0,
				relExtent: cfg.relExtent,
			},
			CHUNK,
		);
		const kv35Uniforms = this.kv35Pipes
			? (() => {
					const useSharedSlide = this.useKv35FastAttnCore && this.kv35SharedGlobal;
					const prep = (sliding: boolean) =>
						kv35MultiPrepParams(
							Array.from({ length: K }, (_, t) => ({
								numHeads: cfg.numAttentionHeads,
								kvHeads: cfg.numKeyValueHeads,
								position: basePos + t,
								ring: sliding ? slidingRing : 0,
								logScaling: !sliding,
								qkClip: cfg.qkL2ClipThreshold,
								relClip: cfg.relL2ClipThreshold,
								rmsEps: cfg.rmsNormEps,
								logAlpha: cfg.logScalingAlpha,
								logNFloor: cfg.logScalingNFloor,
							})),
							{
								inStride: nQ + 2 * nKV + nR,
								qStride: nQ,
								rStride: nR,
								rInOff: this.qgrsOutOffsetsF32[2]!,
								vInOff: this.vConvOutOffsetF32,
							},
						);
					const attn = (sliding: boolean) =>
						kv35MultiAttnParams(
							Array.from({ length: K }, (_, t) => ({
								seqLen: basePos + t + 1,
								window: sliding ? cfg.slidingWindowSize : 0,
								ring: sliding ? slidingRing : 0,
								relExtent: sliding ? cfg.slidingWindowSize : cfg.relExtent,
								useSink: true,
								useGate: true,
							})),
							{
								kvHeads: cfg.numKeyValueHeads,
								numHeads: cfg.numAttentionHeads,
								qStride: nQ,
								rStride: nR,
								outStride: nQ,
								gateStride: nQ,
								sinkStride: cfg.numAttentionHeads,
								chunk: CHUNK,
								chunkFor: sliding
									? useSharedSlide
										? () => 32
										: undefined
									: this.kv35SharedGlobal
										? kv35SharedChunk
										: undefined,
							},
						);
					const slide = attn(true);
					const glob = attn(false);
					return {
						prepSlide: prep(true),
						prepGlob: prep(false),
						attnSlide: slide.params,
						attnGlob: glob.params,
						slideChunks: slide.maxChunks,
						globChunks: glob.maxChunks,
					};
				})()
			: null;
		// Grid y of sliding & global partials: shared-decode split when active, else 128-position split.
		const useKv35Fast = this.useKv35FastAttnCore;
		const useSharedSlide = useKv35Fast && this.kv35SharedGlobal;
		const slideChunks = kv35Uniforms && useSharedSlide ? kv35Uniforms.slideChunks : slidingSpan.chunks;
		const globalChunks = kv35Uniforms && this.kv35SharedGlobal ? kv35Uniforms.globChunks : globalSpan.chunks;

		// Consolidated 7-slice dynamic uniform upload (1 writeBuffer total across all 48 visits + greedyAccept!)
		if (useBaked) {
			const stU32 = this.dynParamsStride >> 2;
			const u32 = this.dynParamsU32;
			const f32 = this.dynParamsF32;
			// Slice 0: prepQr sliding
			u32[0] = K; u32[1] = cfg.numAttentionHeads; u32[2] = basePos; u32[3] = 0;
			f32[4] = cfg.qkL2ClipThreshold; f32[5] = cfg.relL2ClipThreshold; f32[6] = cfg.logScalingAlpha; f32[7] = cfg.logScalingNFloor;
			// Slice 1: prepQr global
			const s1 = stU32;
			u32[s1] = K; u32[s1 + 1] = cfg.numAttentionHeads; u32[s1 + 2] = basePos; u32[s1 + 3] = 1;
			f32[s1 + 4] = cfg.qkL2ClipThreshold; f32[s1 + 5] = cfg.relL2ClipThreshold; f32[s1 + 6] = cfg.logScalingAlpha; f32[s1 + 7] = cfg.logScalingNFloor;
			// Slice 2: prepKv sliding
			const s2 = 2 * stU32;
			u32[s2] = K; u32[s2 + 1] = cfg.numKeyValueHeads; u32[s2 + 2] = basePos; u32[s2 + 3] = slidingRing;
			f32[s2 + 4] = cfg.qkL2ClipThreshold; f32[s2 + 5] = cfg.rmsNormEps; f32[s2 + 6] = 0; f32[s2 + 7] = 0;
			// Slice 3: prepKv global
			const s3 = 3 * stU32;
			u32[s3] = K; u32[s3 + 1] = cfg.numKeyValueHeads; u32[s3 + 2] = basePos; u32[s3 + 3] = 0;
			f32[s3 + 4] = cfg.qkL2ClipThreshold; f32[s3 + 5] = cfg.rmsNormEps; f32[s3 + 6] = 0; f32[s3 + 7] = 0;
			// Slice 4: attnParams sliding
			this.dynParamsStage.set(
				new Uint8Array(
					verifyAttentionParams(
						{
							seqLen,
							numQueries: K,
							window: cfg.slidingWindowSize,
							ring: slidingRing,
							relExtent: cfg.slidingWindowSize,
							useSink: true,
							useGate: true,
						},
						cfg.numKeyValueHeads,
						CHUNK,
					),
				),
				4 * this.dynParamsStride,
			);
			// Slice 5: attnParams global
			this.dynParamsStage.set(
				new Uint8Array(
					verifyAttentionParams(
						{
							seqLen,
							numQueries: K,
							window: 0,
							ring: 0,
							relExtent: cfg.relExtent,
							useSink: true,
							useGate: true,
						},
						cfg.numKeyValueHeads,
						CHUNK,
					),
				),
				5 * this.dynParamsStride,
			);
			// Slice 6: acceptParams
			const s6 = 6 * stU32;
			u32[s6] = K; u32[s6 + 1] = basePos; u32[s6 + 2] = SPEC_ARGMAX_CHUNKS; u32[s6 + 3] = this.turnEndToken;
			this.device.queue.writeBuffer(this.dynParamsBuf, 0, this.dynParamsStage);
			this.curVerifyWriteBuffers++;
			if (kv35Uniforms) {
				const stage = this.kv35DynParamsStage!;
				const stride = stage.byteLength / 4;
				stage.set(new Uint8Array(kv35Uniforms.prepSlide), 0 * stride);
				stage.set(new Uint8Array(kv35Uniforms.prepGlob), 1 * stride);
				stage.set(new Uint8Array(kv35Uniforms.attnSlide), 2 * stride);
				stage.set(new Uint8Array(kv35Uniforms.attnGlob), 3 * stride);
				this.device.queue.writeBuffer(this.dynKv35PrepSlide!.buffer, 0, stage);
				this.curVerifyWriteBuffers++;
			}
		}

		let enc = this.device.createCommandEncoder({ label: "spec_verify" });
		// Queue order: the previous verify has written its next token (acceptStateBuf u32 2) before this copy runs.
		if (opts.anchorFromPrevious) enc.copyBufferToBuffer(this.acceptStateBuf, 8, this.tokensBuf, 0, 4);
		if (opts.tokenIdsSource && K > 1) {
			enc.copyBufferToBuffer(opts.tokenIdsSource.buffer, opts.tokenIdsSource.offset, this.tokensBuf, 4, (K - 1) * 4);
		}
		const stageOrder: InklingSpecStage[] = [];
		const maxStageQueries = profileStages ? 2 * (this.schedule.length * 10 + 4 + Number(Boolean(gpuTapCommit))) : 2;
		let tsQuerySet = wantTs ? (profileStages ? null : this.tsQuerySet) : null;
		let tsResolveBuf = wantTs ? (profileStages ? null : this.tsResolveBuf) : null;
		let tsReadBuf = wantTs ? (profileStages ? null : slotAlt ? this.tsReadBufAlt : this.tsReadBuf) : null;
		let logitsReadBuf: GPUBuffer | null = null;
		const tapReadBufs = new Map<number, GPUBuffer>();
		try {
			const useQ3Moe0 = this.moeFormat === "q3";
			const useQ25Moe0 = this.moeFormat === "q25";
			const useQuantMoe0 = useQ3Moe0 || useQ25Moe0;
			const useKStepMoe0 = useQuantMoe0 || this.moeKernel === "kstep";
			const useFusedRouter =
				this.useFusedRouterTiles &&
				this.canMinSg8 &&
				useKStepMoe0 &&
				cfg.nRoutedExperts <= 128 &&
				cfg.numExpertsPerTok <= 16;
			const useParRouter = useFusedRouter && this.useParSg32Router && this.canExactSg32;
			const useKMsgDown = this.useKBatchedMsgDown && this.canExactSg32 && cfg.gateRank > 0;
			const useSplitMsgDown = useKMsgDown && this.useSplitMsgDown;
			const useSplitSmallRow = this.useFusedVerifyOps && this.useSplitSmallRowGemm && this.canExactSg32;
			const useKMsgUpMix = useKMsgDown && cfg.gateRank <= 64 && cfg.gateRank % 8 === 0;
			const useQ3M2 = useQ3Moe0 && this.useQ3FastTileM2;
			const useQ3G16 = useQ3Moe0 && !useQ3M2 && this.useQ3CoalescedG16;
			const useQ3ExactM2 = useQ3Moe0 && !useQ3M2 && !useQ3G16 && this.useQ3ExactTileM2;
			const useQ25M2 = useQ25Moe0 && this.useQ25FastTileM2;
			const useTileM2 = useQ3M2 || useQ3ExactM2 || useQ25M2;
			const useDirectQ3 = (useQ3Moe0 || useQ25M2) && this.useDirectQ3Moe;
			if (useDirectQ3 && (!Number.isSafeInteger(this.q3DirectTileRows) || this.q3DirectTileRows < 1 || this.q3DirectTileRows > 65535)) {
				throw new RangeError(`q3DirectTileRows (${this.q3DirectTileRows}) must be an integer in [1, 65535]`);
			}
			const q3DirectRows = useQ3ExactM2 && this.q3DirectTileRows === Q3_DIRECT_TILE_ROWS ? 32 : useTileM2 && this.q3DirectTileRows === Q3_DIRECT_TILE_ROWS ? 28 : this.q3DirectTileRows;
			const useFusedVerify = this.useFusedVerifyOps;
			const msgPrepFused = this.useFusedMsgPrep && this.msgNormBuf !== null && useFusedVerify && useKMsgDown;
			const staticKvSconv = this.useFusedStaticKvSconv && this.staticKvSconvPipe !== null
				&& (2 * K * nKV * 4) % this.device.limits.minStorageBufferOffsetAlignment === 0
				&& (2 * 3 * nKV * 4) % this.device.limits.minStorageBufferOffsetAlignment === 0;
			// Use the same explicit FMA for multi-token prefill and speculative verification.
			const fuseMsgMix = K > 1;
			const planKey = `${K}_${fuseMsgMix ? 1 : 0}_${useFusedRouter ? 1 : 0}_${useParRouter ? 1 : 0}_${useKMsgDown ? 1 : 0}_${useSplitMsgDown ? 1 : 0}_${useSplitSmallRow ? 1 : 0}_${useKMsgUpMix ? 1 : 0}_${useTileM2 ? 1 : 0}_${useQ3ExactM2 ? 1 : 0}_${useQ3G16 ? 1 : 0}_${useDirectQ3 ? q3DirectRows : 0}_${useFusedVerify ? 1 : 0}_${msgPrepFused ? 1 : 0}_${useKv35Fast ? 1 : 0}_${staticKvSconv ? 1 : 0}${sampled ? "_s" : ""}`;
			const cachedPlan = useBaked && this.singlePass && !profileStages ? this.bakedPlans.get(planKey) : undefined;
			if (cachedPlan) {
				// Fast zero-alloc replay of pre-baked per-K single-pass verify + sconvCommit plan!
				const p1Desc: GPUComputePassDescriptor = {};
				const submitChunks = this.verifySubmitChunks;
				if (!Number.isInteger(submitChunks) || submitChunks < 1 || submitChunks > InklingSpecEngine.MAX_VERIFY_SUBMIT_CHUNKS) {
					throw new RangeError(`verifySubmitChunks (${submitChunks}) must be an integer in [1, ${InklingSpecEngine.MAX_VERIFY_SUBMIT_CHUNKS}]`);
				}
				const opsPerChunk = Math.ceil(cachedPlan.mainOps.length / submitChunks);
				// Every piece but the last closes its own pair; the last piece is closed by the commit pass in the same submit.
				if (tsQuerySet) p1Desc.timestampWrites = { querySet: tsQuerySet, beginningOfPassWriteIndex: 0, ...(opsPerChunk < cachedPlan.mainOps.length ? { endOfPassWriteIndex: 1 } : {}) };
				let p1 = enc.beginComputePass(p1Desc);
				let lastPipe: GPUComputePipeline | null = null;
				let mainPasses = 1;
				for (let i = 0; i < cachedPlan.mainOps.length; i++) {
					const op = cachedPlan.mainOps[i]!;
					if (i > 0 && i % opsPerChunk === 0) {
						// Hand the GPU what is encoded so far; the draft commands, if any, go with the first piece.
						p1.end();
						this.device.queue.submit([...preCommands.splice(0), enc.finish()]);
						enc = this.device.createCommandEncoder({ label: "spec_verify" });
						p1 = enc.beginComputePass(
							tsQuerySet
								? { timestampWrites: { querySet: tsQuerySet, beginningOfPassWriteIndex: 2 * mainPasses, ...(i + opsPerChunk < cachedPlan.mainOps.length ? { endOfPassWriteIndex: 2 * mainPasses + 1 } : {}) } }
								: undefined,
						);
						mainPasses++;
						lastPipe = null;
					}
					if (op.pipe !== lastPipe) {
						p1.setPipeline(op.pipe);
						lastPipe = op.pipe;
					}
					p1.setBindGroup(0, op.bg);
					if (op.kind === "direct") {
						const y = op.dynY === "sliding" ? slideChunks : op.dynY === "global" ? globalChunks : op.y;
						p1.dispatchWorkgroups(op.x, y, op.z);
					} else {
						p1.dispatchWorkgroupsIndirect(op.indirectBuf, op.indirectOffset);
					}
				}
				p1.end();

				if (mode === "prefill") {
					enc.copyBufferToBuffer(this.prefillForceBuf, (K - 1) * 8, this.acceptStateBuf, 0, 8);
				}

				const p2Desc: GPUComputePassDescriptor = {};
				tsPairs = mainPasses;
				if (tsQuerySet) p2Desc.timestampWrites = { querySet: tsQuerySet, endOfPassWriteIndex: 2 * mainPasses - 1 };
				const p2 = enc.beginComputePass(p2Desc);
				let lastCommitPipe: GPUComputePipeline | null = null;
				for (let i = 0; i < cachedPlan.commitOps.length; i++) {
					const op = cachedPlan.commitOps[i]!;
					if (op.pipe !== lastCommitPipe) {
						p2.setPipeline(op.pipe);
						lastCommitPipe = op.pipe;
					}
					p2.setBindGroup(0, op.bg);
					if (op.kind === "direct") {
						p2.dispatchWorkgroups(op.x, op.y, op.z);
					} else {
						p2.dispatchWorkgroupsIndirect(op.indirectBuf, op.indirectOffset);
					}
				}
				p2.end();

				this.lastVerifyMainComputePasses = mainPasses;
				this.lastVerifyComputePasses = mainPasses + 1;
				this.lastVerifyAttnGemmDispatches = cachedPlan.attnGemmDispatches;
				this.lastVerifyGemmDispatches = cachedPlan.totalGemmDispatches;
				this.lastVerifyWriteBuffers = this.curVerifyWriteBuffers;
				this.lastVerifyBgLookups = this.curVerifyBgLookups;
				this.lastVerifyPlanHit = true;
			} else {
				const useQ3Moe = this.moeFormat === "q3";
				const useQ25Moe = this.moeFormat === "q25";
				const useQuantMoe = useQ3Moe || useQ25Moe;
				const useKStepMoe = useQuantMoe || this.moeKernel === "kstep";
				const buildTilesPipe = useQ3M2 || useQ3ExactM2
					? this.q3MoePipes!.buildTilesM2
					: useQ3Moe
						? this.q3MoePipes!.buildTiles
						: useQ25M2
							? this.q25MoePipes!.buildTilesM2
							: useQ25Moe
								? this.q25MoePipes!.buildTiles
								: useKStepMoe
									? this.kstepMoePipes!.buildTiles
									: this.moePipes!.buildTiles;
				const reduceTokensPipe = useQ3Moe
					? this.q3MoePipes!.reduceTokens
					: useQ25Moe
						? this.q25MoePipes!.reduceTokens
						: useKStepMoe
							? this.kstepMoePipes!.reduceTokens
							: this.moePipes!.reduceTokens;
				const activeNativeMoe = useQuantMoe ? null : useKStepMoe ? this.kstepMoePipes! : this.moePipes!;
				const guWgX = useQ3M2
					? q3M2GateUpWorkgroupsX(I)
					: useQ3ExactM2
						? q3M2ExactGateUpWorkgroupsX(I)
						: useQ3G16
							? q3G16GateUpWorkgroupsX(I)
							: useQ25M2
								? q25M2GateUpWorkgroupsX(I)
								: useKStepMoe
									? kstepGateUpWorkgroupsX(I)
									: groupedGateUpWorkgroupsX(I);
				const dnWgX = useQ3M2
					? q3M2DownWorkgroupsX(H)
					: useQ3ExactM2
						? q3M2ExactDownWorkgroupsX(H)
						: useQ3G16
							? q3G16DownWorkgroupsX(H)
							: useQ25M2
								? q25M2DownWorkgroupsX(H)
								: useKStepMoe
									? kstepDownWorkgroupsX(H)
									: groupedDownWorkgroupsX(H);
				const maxT = useQ3M2 || useQ3ExactM2
					? maxQ3M2Tiles(K, topK, E)
					: useQ25M2
						? maxQ25M2Tiles(K, topK, E)
						: useKStepMoe
							? maxKStepTiles(K, topK, E)
							: maxGroupedTiles(K, topK, E);
				const moeTag = useQ3M2
					? "q3m2"
					: useQ3ExactM2
						? "q3m2ex"
						: useQ3G16
							? "q3g16"
						: useQ3Moe
							? "q3"
							: useQ25M2
								? "q25m2"
								: useQ25Moe
									? "q25"
									: useKStepMoe
										? "kstep"
										: "grouped";

				const embedU = this.getUniform(`embed_${K}`, (() => {
					const ab = new ArrayBuffer(16);
					new Uint32Array(ab, 0, 3).set([K, H, cfg.vocabSize]);
					new Float32Array(ab, 12, 1)[0] = cfg.rmsNormEps;
					return ab;
				})());
				const rmsU = this.getUniform(`rms_${K}`, (() => {
					const ab = new ArrayBuffer(16);
					new Uint32Array(ab, 0, 3).set([K, H, 0]);
					new Float32Array(ab, 12, 1)[0] = cfg.rmsNormEps;
					return ab;
				})());
				const addHU = this.getUniform(`add_${K * H}`, new Uint32Array([K * H, 0, 0, 0]));
				const kvSconvU = this.getUniform(`sconv_kv_${K}`, specSconvParams(K, nKV, cfg.numKeyValueHeads, cfg.headDim));
				const hSconvU = this.getUniform(`sconv_h_${K}`, specSconvParams(K, H, cfg.numKeyValueHeads, cfg.headDim));
				const routerU = this.getUniform(`router_${K}`, (() => {
					const ab = new ArrayBuffer(16);
					new Uint32Array(ab, 0, 3).set([K, E, topK]);
					new Float32Array(ab, 12, 1)[0] = cfg.routeScale;
					return ab;
				})());
				const moePlanU = useBaked
					? this.getUniform(
							`moe_plan_${moeTag}_${K}`,
							useKStepMoe
								? kstepPlanUniform(K, topK, E, guWgX, dnWgX)
								: toOwnedArrayBuffer(groupedPlanUniform(K, topK, E, guWgX, dnWgX)),
						)
					: null;
				const fusedRouterTileU = useFusedRouter
					? this.getUniform(`fused_rt_${K}_${E}_${topK}_${guWgX}_${dnWgX}`, (() => {
							const ab = new ArrayBuffer(32);
							new Uint32Array(ab, 0, 8).set([K, E, topK, 0, guWgX, dnWgX, 0, 0]);
							new Float32Array(ab, 12, 1)[0] = cfg.routeScale;
							return ab;
						})())
					: null;
				const routerTileM: 2 | 8 = useTileM2 ? 2 : 8;
				const routerKey = `${K}_${routerTileM}`;
				const fusedRouterTilePipe = useFusedRouter
					? useParRouter
						? (() => {
								let fp = this.parSg32RouterPipes.get(routerKey);
								if (!fp) {
									fp = this.device.createComputePipeline({
										label: `spec_fused_router_par_sg32_k${K}_m${routerTileM}`,
										layout: "auto",
										compute: {
											module: this.device.createShaderModule({ code: specRouterTopKAndBuildTilesParSg32WGSL(K, routerTileM) }),
											entryPoint: "main",
										},
									});
									this.parSg32RouterPipes.set(routerKey, fp);
								}
								return fp;
							})()
						: (() => {
								let fp = this.fusedRouterTilePipes.get(routerKey);
								if (!fp) {
									fp = this.device.createComputePipeline({
										label: `spec_fused_router_tiles_k${K}_m${routerTileM}`,
										layout: "auto",
										compute: {
											module: this.device.createShaderModule({ code: specRouterTopKAndBuildTilesWGSL(K, routerTileM) }),
											entryPoint: "main",
										},
									});
									this.fusedRouterTilePipes.set(routerKey, fp);
								}
								return fp;
							})()
					: null;
				const msgDownActivePipe = useKMsgDown
					? (() => {
							const pipes = useSplitMsgDown
								? (msgPrepFused ? this.msgDownSplit8Pipes : this.msgDownK8Pipes)
								: (msgPrepFused ? this.msgDownSplitPipes : this.msgDownKPipes);
							let mp = pipes.get(K);
							if (!mp) {
								mp = this.device.createComputePipeline({
									label: `spec_msg_down${useSplitMsgDown ? "_s8" : ""}_k${K}`,
									layout: "auto",
									compute: { module: this.device.createShaderModule({ code: specMsgDownWGSL(K, msgPrepFused, useSplitMsgDown ? 8 : 1) }), entryPoint: "main" },
								});
								pipes.set(K, mp);
							}
							return mp;
						})()
					: this.msgDownPipe;
				const msgUpMixActivePipe = useKMsgUpMix
					? (() => {
							let mp = this.msgUpMixKPipes.get(fuseMsgMix ? -K : K);
							if (!mp) {
								mp = this.device.createComputePipeline({
									label: `spec_msg_up_mix_k${K}`,
									layout: "auto",
									compute: { module: this.device.createShaderModule({ code: specMsgUpMixWGSL(K, fuseMsgMix) }), entryPoint: "main" },
								});
								this.msgUpMixKPipes.set(fuseMsgMix ? -K : K, mp);
							}
							return mp;
						})()
					: this.msgUpMixPipe;
				const q3GuU = useQ3Moe ? this.getUniform(`q3_gu_${moeTag}_${K}`, q3KStepDims(I, H, topK, maxT)) : null;
				const q3DnU = useQ3Moe ? this.getUniform(`q3_dn_${moeTag}_${K}`, q3KStepDims(H, I, topK, maxT)) : null;
				const q25GuU = useQ25Moe ? this.getUniform(`q25_gu_${moeTag}_${K}`, q25KStepDims(I, H, topK, maxT)) : null;
				const q25DnU = useQ25Moe ? this.getUniform(`q25_dn_${moeTag}_${K}`, q25KStepDims(H, I, topK, maxT)) : null;
				const nvGuU = useQuantMoe
					? null
					: this.getUniform(
							`${moeTag}_nv_gu_${K}`,
							useKStepMoe ? kstepMoeDims("nvfp4", I, H, topK, maxT) : groupedMoeDims("nvfp4", I, H, topK, maxT),
						);
				const nvDnU = useQuantMoe
					? null
					: this.getUniform(
							`${moeTag}_nv_dn_${K}`,
							useKStepMoe ? kstepMoeDims("nvfp4", H, I, topK, maxT) : groupedMoeDims("nvfp4", H, I, topK, maxT),
						);
				const mxGuU = useQuantMoe
					? null
					: this.getUniform(
							`${moeTag}_mx_gu_${K}`,
							useKStepMoe ? kstepMoeDims("mxfp8", I, H, topK, maxT) : groupedMoeDims("mxfp8", I, H, topK, maxT),
						);
				const mxDnU = useQuantMoe
					? null
					: this.getUniform(
							`${moeTag}_mx_dn_${K}`,
							useKStepMoe ? kstepMoeDims("mxfp8", H, I, topK, maxT) : groupedMoeDims("mxfp8", H, I, topK, maxT),
						);
				const moeRedU = this.getUniform(`moe_red_${K}`, reduceTokensUniform(K, H, topK, false));
				const gemmU = (rows: number, cols: number, softcap = 0) =>
					this.getUniform(`gemm_${rows}_${cols}_${K}_${softcap}`, (() => {
						const ab = new ArrayBuffer(16);
						new Uint32Array(ab, 0, 3).set([rows, cols, K]);
						new Float32Array(ab, 12, 1)[0] = softcap;
						return ab;
					})());

				if (!useBaked) {
					for (let v = 0; v < totalVisits; v++) {
						const step = this.schedule[v]!;
						const vc = this.visitCaches[step.cacheIdx]!;
						if (kv35Uniforms) {
							this.device.queue.writeBuffer(
								vc.prepQrParamsBuf,
								0,
								step.isSliding ? kv35Uniforms.prepSlide : kv35Uniforms.prepGlob,
							);
							this.device.queue.writeBuffer(
								vc.attnParamsBuf,
								0,
								step.isSliding ? kv35Uniforms.attnSlide : kv35Uniforms.attnGlob,
							);
						} else {
							const qrAb = new ArrayBuffer(32);
						new Uint32Array(qrAb, 0, 4).set([K, cfg.numAttentionHeads, basePos, step.isSliding ? 0 : 1]);
						new Float32Array(qrAb, 16, 4).set([
							cfg.qkL2ClipThreshold,
							cfg.relL2ClipThreshold,
							cfg.logScalingAlpha,
							cfg.logScalingNFloor,
						]);
						this.device.queue.writeBuffer(vc.prepQrParamsBuf, 0, qrAb);

						const kvAb = new ArrayBuffer(32);
						new Uint32Array(kvAb, 0, 4).set([K, cfg.numKeyValueHeads, basePos, vc.ring]);
						new Float32Array(kvAb, 16, 4).set([cfg.qkL2ClipThreshold, cfg.rmsNormEps, 0, 0]);
						this.device.queue.writeBuffer(vc.prepKvParamsBuf, 0, kvAb);

						this.device.queue.writeBuffer(
							vc.attnParamsBuf,
							0,
							verifyAttentionParams(
								{
									seqLen,
									numQueries: K,
									window: step.isSliding ? cfg.slidingWindowSize : 0,
									ring: vc.ring,
									relExtent: step.isSliding ? cfg.slidingWindowSize : cfg.relExtent,
									useSink: true,
									useGate: true,
								},
								cfg.numKeyValueHeads,
								CHUNK,
							),
						);
						}
						this.device.queue.writeBuffer(
							vc.moePlanParamsBuf,
							0,
							useKStepMoe
								? kstepPlanUniform(K, topK, E, guWgX, dnWgX)
								: toOwnedArrayBuffer(groupedPlanUniform(K, topK, E, guWgX, dnWgX)),
						);
						this.curVerifyWriteBuffers += kv35Uniforms ? 3 : 4;
					}
				}

				const recordPlan = useBaked && this.singlePass && !profileStages;
				const recMainOps: BakedDispatchOp[] = [];
				const recCommitOps: BakedDispatchOp[] = [];
				let pendingDynY: "sliding" | "global" | undefined;
				const wrapPassForRecording = (
					real: GPUComputePassEncoder,
					ops: BakedDispatchOp[],
				): GPUComputePassEncoder => {
					let curPipe: GPUComputePipeline | null = null;
					let curBg: GPUBindGroup | null = null;
					return {
						setPipeline(pipe: GPUComputePipeline) {
							curPipe = pipe;
							real.setPipeline(pipe);
						},
						setBindGroup(index: GPUIndex32, bg: GPUBindGroup | null) {
							if (index === 0 && bg) curBg = bg;
							real.setBindGroup(index, bg);
						},
						dispatchWorkgroups(x: GPUSize32, y = 1, z = 1) {
							ops.push({ kind: "direct", pipe: curPipe!, bg: curBg!, x, y, z, dynY: pendingDynY });
							pendingDynY = undefined;
							real.dispatchWorkgroups(x, y, z);
						},
						dispatchWorkgroupsIndirect(indirectBuf: GPUBuffer, indirectOffset: GPUSize64) {
							ops.push({ kind: "indirect", pipe: curPipe!, bg: curBg!, indirectBuf, indirectOffset });
							real.dispatchWorkgroupsIndirect(indirectBuf, indirectOffset);
						},
						end() {
							real.end();
						},
					} as unknown as GPUComputePassEncoder;
				};

				if (profileStages) {
					tsQuerySet = this.device.createQuerySet({ type: "timestamp", count: maxStageQueries });
					tsResolveBuf = this.device.createBuffer({ size: maxStageQueries * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
					tsReadBuf = this.device.createBuffer({ size: maxStageQueries * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
				}

				let activePass: GPUComputePassEncoder | null = null;
				let curStage: InklingSpecStage = "embed";
				let computePasses = 0;
				const ensurePass = (tsStart = false): GPUComputePassEncoder => {
					if (!activePass) {
						const desc: GPUComputePassDescriptor = {};
						if (profileStages && tsQuerySet) {
							const idx = stageOrder.length * 2;
							stageOrder.push(curStage);
							desc.timestampWrites = { querySet: tsQuerySet, beginningOfPassWriteIndex: idx, endOfPassWriteIndex: idx + 1 };
						} else if (tsQuerySet && tsStart) {
							desc.timestampWrites = { querySet: tsQuerySet, beginningOfPassWriteIndex: 0 };
						}
						computePasses++;
						const raw = enc.beginComputePass(desc);
						activePass = recordPlan ? wrapPassForRecording(raw, recMainOps) : raw;
					}
					return activePass;
				};
				const endPass = () => {
					if (activePass) {
						activePass.end();
						activePass = null;
					}
				};
				const setStage = (s: InklingSpecStage) => {
					if (profileStages && s !== curStage) {
						endPass();
						curStage = s;
					} else {
						curStage = s;
					}
				};
				const dispatchPass = (fn: (pass: GPUComputePassEncoder) => void, tsStart = false, tsEnd = false) => {
					if (tsEnd && !profileStages) {
						endPass();
						const desc: GPUComputePassDescriptor = {};
						if (tsQuerySet) desc.timestampWrites = { querySet: tsQuerySet, endOfPassWriteIndex: 1 };
						computePasses++;
						const raw = enc.beginComputePass(desc);
						const p = recordPlan ? wrapPassForRecording(raw, recCommitOps) : raw;
						fn(p);
						p.end();
						return;
					}
					fn(ensurePass(tsStart));
				};
			const copyF32 = (src: GPUBuffer, srcF32Off: number, dst: GPUBuffer, dstF32Off: number, count: number) => {
				const pass = ensurePass();
				const cu = this.getUniform(`cp_${count}_${srcF32Off}_${dstF32Off}`, new Uint32Array([count, srcF32Off, dstF32Off, 0]));
				pass.setPipeline(this.copyPipe);
				pass.setBindGroup(0, this.bg(this.copyPipe, [[0, cu], [1, src], [2, dst]]));
				pass.dispatchWorkgroups(Math.ceil(count / 64));
			};

			const gemmPipe = (() => {
				let gp = this.bf16GemmPipes.get(K);
				if (!gp) {
					gp = this.device.createComputePipeline({
						label: `spec_bf16_gemm_k${K}`,
						layout: "auto",
						compute: { module: this.rowModule(specBf16GemmWGSL(K)), entryPoint: "main" },
					});
					this.bf16GemmPipes.set(K, gp);
				}
				return gp;
			})();

			const smallBf16GemmPipe = useFusedVerify
				? (() => {
						const pipes = useSplitSmallRow ? this.bf16SmallRowSplitGemmPipes : this.bf16SmallRowGemmPipes;
						let gp = pipes.get(K);
						if (!gp) {
							gp = this.device.createComputePipeline({
								label: `spec_bf16_smallrow${useSplitSmallRow ? "_s4" : ""}_gemm_k${K}`,
								layout: "auto",
								compute: { module: this.rowModule(specBf16SmallRowGemmWGSL(K, useSplitSmallRow ? 4 : 1)), entryPoint: "main" },
							});
							pipes.set(K, gp);
						}
						return gp;
					})()
				: null;

			const quantPipe =
				this.denseFormat !== "bf16"
					? (() => {
							const pk = `${this.denseFormat}_${K}`;
							let qp = this.quantGemmPipes.get(pk);
							if (!qp) {
								const code =
									this.denseFormat === "q8"
										? specQ8GemmWGSL(K)
										: this.denseFormat === "q6"
											? specQ6GemmWGSL(K)
											: specQ4GemmWGSL(K);
								qp = this.device.createComputePipeline({
									label: `spec_${this.denseFormat}_gemm_k${K}`,
									layout: "auto",
									compute: { module: this.rowModule(code), entryPoint: "main" },
								});
								this.quantGemmPipes.set(pk, qp);
							}
							return qp;
						})()
					: null;

			const useQ4Sg2 = useFusedVerify && this.denseFormat === "q4";
			const quantPipeQ4Sg2 = useQ4Sg2
				? (() => {
						const pk = `q4_sg2_${K}`;
						let qp = this.quantGemmPipes.get(pk);
						if (!qp) {
							qp = this.device.createComputePipeline({
								label: `spec_q4_sg2_gemm_k${K}`,
								layout: "auto",
								compute: { module: this.rowModule(specQ4GemmWGSL(K, 2)), entryPoint: "main" },
							});
							this.quantGemmPipes.set(pk, qp);
						}
						return qp;
					})()
				: null;

			const useFusedAttnQ4Sg2 = useQ4Sg2 && this.fuseAttnProjections && computeFusedSpecAttnLayout(cfg, false).totalRows / 4 <= this.device.limits.maxComputeWorkgroupsPerDimension;
			const fusedAttnPipe =
				this.fuseAttnProjections && this.denseFormat !== "bf16"
					? (() => {
							const wgSg: 2 | 4 = useFusedAttnQ4Sg2 ? 2 : 4;
							const pk = wgSg === 2 ? `${this.denseFormat}_sg2_${K}` : `${this.denseFormat}_${K}`;
							let fp = this.fusedAttnGemmPipes.get(pk);
							if (!fp) {
								fp = this.device.createComputePipeline({
									label: `spec_${this.denseFormat}_fused_attn_gemm_sg${wgSg}_k${K}`,
									layout: "auto",
									compute: {
										module: this.rowModule(specFusedAttnGemmWGSL(this.denseFormat, K, wgSg)),
										entryPoint: "main",
									},
								});
								this.fusedAttnGemmPipes.set(pk, fp);
							}
							return fp;
						})()
					: null;

			let attnGemmDispatches = 0;
			let totalGemmDispatches = 0;

			const runGemm = (
				pass: GPUComputePassEncoder,
				w: BufferSlice,
				x: GPUBuffer | BufferSlice,
				y: GPUBuffer | BufferSlice,
				rows: number,
				cols: number,
				softcap = 0,
			) => {
				totalGemmDispatches++;
				if (quantPipe) {
					const qw = this.quantWeights.get(w);
					if (qw) {
						const sg2Wgs = Math.ceil(rows / 4);
						if (quantPipeQ4Sg2 && sg2Wgs <= 65535) {
							pass.setPipeline(quantPipeQ4Sg2);
							pass.setBindGroup(0, this.bg(quantPipeQ4Sg2, [[0, gemmU(rows, cols, softcap)], [1, qw.data], [2, qw.meta], [3, x], [4, y]]));
							pass.dispatchWorkgroups(sg2Wgs);
							return;
						}
						pass.setPipeline(quantPipe);
						const entries: [number, GPUBuffer | BufferSlice][] =
							this.denseFormat === "q6"
								? [[0, gemmU(rows, cols, softcap)], [1, qw.data], [2, qw.hi2!], [3, qw.meta], [4, x], [5, y]]
								: [[0, gemmU(rows, cols, softcap)], [1, qw.data], [2, qw.meta], [3, x], [4, y]];
						pass.setBindGroup(0, this.bg(quantPipe, entries));
						pass.dispatchWorkgroups(Math.ceil(rows / 8));
						return;
					}
				}
				if (smallBf16GemmPipe && rows <= 256) {
					pass.setPipeline(smallBf16GemmPipe);
					pass.setBindGroup(0, this.bg(smallBf16GemmPipe, [[0, gemmU(rows, cols, softcap)], [1, w], [2, x], [3, y]]));
					pass.dispatchWorkgroups(rows);
					return;
				}
				pass.setPipeline(gemmPipe);
				pass.setBindGroup(0, this.bg(gemmPipe, [[0, gemmU(rows, cols, softcap)], [1, w], [2, x], [3, y]]));
				pass.dispatchWorkgroups(Math.ceil(rows / 8));
			};

			// Step 0: Batched Embed Gather + embed_norm -> xCurBuf[K, H]
			dispatchPass((pass) => {
				pass.setPipeline(this.embedNormPipe);
				pass.setBindGroup(
					0,
					this.bg(this.embedNormPipe, [
						[0, embedU],
						[1, this.tokensBuf],
						[2, this.embedWeight],
						[3, this.embedNormBf16],
						[4, this.xCurBuf],
					]),
				);
				pass.dispatchWorkgroups(K);
			}, true, false);

			const copyKH = (src: GPUBuffer, srcByteOff: number, dst: GPUBuffer, dstByteOff: number) => {
				copyF32(src, srcByteOff >> 2, dst, dstByteOff >> 2, K * H);
			};
			const blockBytes = maxK * H * 4;
			const bf16Down = this.messageGateDownPolicy === "stored_bf16" ? 1 : 0;

			let numBlocks = 0;
			let numPreBlocks = 0;
			let prevPassIdx = 0;

			for (const step of this.schedule) {
				if (step.visit === cfg.loopStart) {
					copyKH(this.xCurBuf, 0, this.preXBuf, 0);
					numPreBlocks = numBlocks;
				}
				if (step.passIdx > prevPassIdx) {
					setStage("crossPass");
					const prevBlockCount = numBlocks - (numPreBlocks + 1);
					if (prevBlockCount > 0) {
						copyF32(
							this.blocksPoolBuf,
							((numPreBlocks + 1) * blockBytes) >> 2,
							this.prevStatesBuf,
							0,
							(prevBlockCount * blockBytes) >> 2,
						);
					}
					copyKH(this.xCurBuf, 0, this.prevStatesBuf, prevBlockCount * blockBytes);
					const prevS = prevBlockCount + 1;
					const cpU = this.getUniform(`cp_${K}_${prevS}`, (() => {
						const ab = new ArrayBuffer(32);
						new Uint32Array(ab, 0, 7).set([K, maxK, prevS, numLoop * 4, H, 0, 0]);
						new Float32Array(ab, 28, 1)[0] = cfg.rmsNormEps;
						return ab;
					})());
					dispatchPass((pass) => {
						pass.setPipeline(this.crossPassPipe);
						pass.setBindGroup(
							0,
							this.bg(this.crossPassPipe, [
								[0, cpU],
								[1, this.prevStatesBuf],
								[2, this.messageQueriesBuf],
								[3, this.allMessagesBuf],
							]),
						);
						pass.dispatchWorkgroups(numLoop * 4, K);
						if (msgPrepFused) {
							const mnU = this.getUniform(`mn_${K}_${bf16Down}`, (() => {
								const ab = new ArrayBuffer(48);
								new Uint32Array(ab, 0, 8).set([K, maxK, numLoop * 4, H, cfg.gateRank, 0, numLoop * 4 * H, bf16Down * 4]);
								new Float32Array(ab, 32, 1)[0] = cfg.rmsNormEps;
								return ab;
							})());
							pass.setPipeline(this.msgNormPipe!);
							pass.setBindGroup(0, this.bg(this.msgNormPipe!, [[0, mnU], [1, this.allMessagesBuf], [2, this.msgNormBuf!]]));
							pass.dispatchWorkgroups(numLoop * 4, K);
						}
					});
					copyKH(this.preXBuf, 0, this.xCurBuf, 0);
					numBlocks = numPreBlocks;
					prevPassIdx = step.passIdx;
				}

				if (this.tapBufs.has(step.visit)) {
					copyKH(this.xCurBuf, 0, this.tapBufs.get(step.visit)!, 0);
				}

				const lw = this.layers[step.layerIdx]!;
				const vc = this.visitCaches[step.cacheIdx]!;
				const isMsgPass = step.loopOffset >= 0;

				// 1. Attention Input (AttnRes + optional MessageGate + RMSNorm) -> qkvNormedBuf[0..2]
				setStage("attnIn");
				if (lw.attnQuery === null) {
					dispatchPass((pass) => {
						pass.setPipeline(this.rmsNormBf16Pipe);
						pass.setBindGroup(
							0,
							this.bg(this.rmsNormBf16Pipe, [
								[0, rmsU],
								[1, this.xCurBuf],
								[2, lw.attnNormBf16!],
								[3, this.qkvNormedBuf],
							]),
						);
						pass.dispatchWorkgroups(K);
					});
				} else {
					if (!useFusedVerify) {
						copyKH(this.xCurBuf, 0, this.blocksPoolBuf, numBlocks * blockBytes);
					}
					const S = numBlocks + 1;
					const Q = lw.isSliding ? 1 : 3;
					const arU = this.getUniform(`ar_${K}_${S}_${Q}_${isMsgPass ? 0 : 1}_${bf16Down}`, (() => {
						const ab = new ArrayBuffer(32);
						new Uint32Array(ab, 0, 7).set([K, maxK, S, Q, H, isMsgPass ? 0 : 1, bf16Down]);
						new Float32Array(ab, 28, 1)[0] = cfg.rmsNormEps;
						return ab;
					})());
					dispatchPass((pass) => {
						if (useFusedVerify) {
							const arPipe = isMsgPass && msgPrepFused ? this.attnResHNormPipe! : this.attnResCurPipe;
							pass.setPipeline(arPipe);
							pass.setBindGroup(
								0,
								this.bg(arPipe, [
									[0, arU],
									[1, this.blocksPoolBuf],
									[2, this.xCurBuf],
									[3, lw.attnQuery!],
									[4, isMsgPass ? (msgPrepFused ? this.msgHmBuf : this.dummyNormBuf) : lw.attnNormF32Buf],
									[5, isMsgPass ? this.qkvMixedBuf : this.qkvNormedBuf],
								]),
							);
						} else {
							pass.setPipeline(this.attnResPipe);
							pass.setBindGroup(
								0,
								this.bg(this.attnResPipe, [
									[0, arU],
									[1, this.blocksPoolBuf],
									[2, lw.attnQuery!],
									[3, isMsgPass ? this.dummyNormBuf : lw.attnNormF32Buf],
									[4, isMsgPass ? this.qkvMixedBuf : this.qkvNormedBuf],
								]),
							);
						}
						pass.dispatchWorkgroups(Q, K);

						if (isMsgPass) {
							const flags =
								(lw.isSliding ? 1 : 0) |
								(lw.isSliding ? 2 : 0) |
								(this.messageGateDownPolicy === "stored_bf16" ? 4 : 0);
							const mgU = this.getUniform(`mg3_${K}_${step.loopOffset}_${flags}`, (() => {
								const ab = new ArrayBuffer(48);
								new Uint32Array(ab, 0, 8).set([K, maxK, 3, H, cfg.gateRank, step.loopOffset * 4 * H, numLoop * 4 * H, flags]);
								new Float32Array(ab, 32, 1)[0] = cfg.rmsNormEps;
								return ab;
							})());
							const hChunks = Math.ceil(H / 128);
							const rGroups = Math.ceil(cfg.gateRank / 4);
							if (!msgPrepFused) {
								pass.setPipeline(this.msgPrepPipe);
								pass.setBindGroup(0, this.bg(this.msgPrepPipe, [[0, mgU], [1, this.qkvMixedBuf], [2, this.allMessagesBuf], [3, this.msgHmBuf]]));
								pass.dispatchWorkgroups(6, K);
							}
							pass.setPipeline(msgDownActivePipe);
							pass.setBindGroup(0, this.bg(msgDownActivePipe, [[0, mgU], [1, this.msgHmBuf], [2, lw.ctrl3DownBuf!], [3, this.msgZBuf], ...(msgPrepFused ? [[4, this.msgNormBuf!] as [number, GPUBuffer]] : [])]));
							pass.dispatchWorkgroups(useSplitMsgDown ? cfg.gateRank : rGroups, 3, useKMsgDown ? 1 : K);
							pass.setPipeline(msgUpMixActivePipe);
							pass.setBindGroup(0, this.bg(msgUpMixActivePipe, [[0, mgU], [1, this.msgZBuf], [2, this.qkvMixedBuf], [3, this.allMessagesBuf], [4, lw.ctrl3ForgetBuf!], [5, lw.ctrl3GainBuf!], [6, this.qkvNormedBuf], [7, this.msgPartialsBuf]]));
							pass.dispatchWorkgroups(hChunks, 3, useKMsgUpMix ? 1 : K);
							pass.setPipeline(this.msgPostNormPipe);
							pass.setBindGroup(0, this.bg(this.msgPostNormPipe, [[0, mgU], [1, this.msgPartialsBuf], [2, lw.qkvNormBf16Buf!], [3, this.qkvNormedBuf]]));
							pass.dispatchWorkgroups(hChunks, 3, K);
						}
					});
				}

				// 2. Attention Projections + Non-Destructive KV Short-Conv + AttnPrep + KV Write + Flash-Decoding + wo_ud + attn_sconv
				setStage("attnDense");
				const use3In = !lw.isSliding || isMsgPass;
				const qInSlice: BufferSlice = { buffer: this.qkvNormedBuf, offset: 0, size: K * H * 4 };
				const kInSlice: BufferSlice = { buffer: this.qkvNormedBuf, offset: use3In ? blockBytes : 0, size: K * H * 4 };
				const vInSlice: BufferSlice = { buffer: this.qkvNormedBuf, offset: use3In ? 2 * blockBytes : 0, size: K * H * 4 };

				const kConvIdx = step.cacheIdx * 2;
				const vConvIdx = kConvIdx + 1;
				const kvStageBytes = K * nKV * 4;
				const kvStateBytes = 3 * nKV * 4;
				const kStageSlice: BufferSlice = { buffer: this.kvConvStageBuf, offset: kConvIdx * kvStageBytes, size: kvStageBytes };
				const vStageSlice: BufferSlice = { buffer: this.kvConvStageBuf, offset: vConvIdx * kvStageBytes, size: kvStageBytes };
				const kStateSlice: BufferSlice = { buffer: this.kvConvStateBuf, offset: kConvIdx * kvStateBytes, size: kvStateBytes };
				const vStateSlice: BufferSlice = { buffer: this.kvConvStateBuf, offset: vConvIdx * kvStateBytes, size: kvStateBytes };

				const aConvIdx = step.cacheIdx * 2;
				const mConvIdx = aConvIdx + 1;
				const hStageBytes = K * H * 4;
				const hStateBytes = 3 * H * 4;
				const aStageSlice: BufferSlice = { buffer: this.hConvStageBuf, offset: aConvIdx * hStageBytes, size: hStageBytes };
				const mStageSlice: BufferSlice = { buffer: this.hConvStageBuf, offset: mConvIdx * hStageBytes, size: hStageBytes };
				const aStateSlice: BufferSlice = { buffer: this.hConvStateBuf, offset: aConvIdx * hStateBytes, size: hStateBytes };
				const mStateSlice: BufferSlice = { buffer: this.hConvStateBuf, offset: mConvIdx * hStateBytes, size: hStateBytes };

				const span = verifyAttentionSpan(
					{
						seqLen,
						numQueries: K,
						window: step.isSliding ? cfg.slidingWindowSize : 0,
						ring: vc.ring,
						relExtent: lw.relExtent,
					},
					CHUNK,
				);

				dispatchPass((pass) => {
					const fusedAttn = fusedAttnPipe ? this.fusedAttnWeights.get(lw) : undefined;
					if (fusedAttn && fusedAttnPipe) {
						const ly = fusedAttn.layout;
						const cols4 = H >> 2;
						const xSlot1Off = use3In ? maxK * cols4 : 0;
						const xSlot2Off = use3In ? 2 * maxK * cols4 : 0;
						const kStageOffF32 = kConvIdx * K * nKV;
						const vStageOffF32 = vConvIdx * K * nKV;
						const [qOff, gateOff, rOff, sinkOff, kDynOff, vDynOff] = this.qgrsOutOffsetsF32;
						const faU = this.getUniform(
							`fa_${K}_${step.cacheIdx}_${lw.isSliding ? 1 : 0}_${use3In ? 1 : 0}`,
							new Uint32Array([
								ly.totalRows,
								H,
								xSlot1Off,
								xSlot2Off,
								ly.starts[0],
								ly.starts[1],
								ly.starts[2],
								ly.starts[3],
								ly.starts[4],
								ly.starts[5],
								ly.starts[6],
								ly.starts[7],
								ly.rows[0],
								ly.rows[1],
								ly.rows[2],
								ly.rows[3],
								ly.rows[4],
								ly.rows[5],
								ly.rows[6],
								ly.rows[7],
								kStageOffF32,
								vStageOffF32,
								qOff,
								gateOff,
								rOff,
								sinkOff,
								kDynOff,
								vDynOff,
							]),
						);
						pass.setPipeline(fusedAttnPipe);
						const entries: [number, GPUBuffer | BufferSlice][] =
							this.denseFormat === "q6"
								? [
										[0, faU],
										[1, fusedAttn.data],
										[2, fusedAttn.hi2!],
										[3, fusedAttn.meta],
										[4, this.qkvNormedBuf],
										[5, this.kvConvStageBuf],
										[6, this.fusedQgrsOutBuf],
									]
								: [
										[0, faU],
										[1, fusedAttn.data],
										[2, fusedAttn.meta],
										[3, this.qkvNormedBuf],
										[4, this.kvConvStageBuf],
										[5, this.fusedQgrsOutBuf],
									];
						pass.setBindGroup(0, this.bg(fusedAttnPipe, entries));
						pass.dispatchWorkgroups(useFusedAttnQ4Sg2 ? (ly.totalRows >> 2) : (ly.totalRows >> 3));
						attnGemmDispatches++;
						totalGemmDispatches++;
					} else {
						runGemm(pass, lw.wq, qInSlice, this.qProjSlice, nQ, H);
						runGemm(pass, lw.wGate, qInSlice, this.gateProjSlice, nQ, H);
						runGemm(pass, lw.wr, qInSlice, this.rProjSlice, nR, H);
						runGemm(pass, lw.wSink, qInSlice, this.sinkProjSlice, cfg.numAttentionHeads, H);
						runGemm(pass, lw.wk, kInSlice, kStageSlice, nKV, H);
						runGemm(pass, lw.wv, vInSlice, vStageSlice, nKV, H);
						attnGemmDispatches += 6;
					}

					if (lw.isSliding && staticKvSconv) {
						const pipe = this.staticKvSconvPipe!;
						const uniform = this.getUniform(`sconv_static_kv_${K}`, specSconvParams(K, nKV, this.vConvOutOffsetF32, 0));
						pass.setPipeline(pipe);
						pass.setBindGroup(0, this.bg(pipe, [
							[0, uniform],
							[1, { ...kStageSlice, size: 2 * kvStageBytes }],
							[2, lw.kSconvStaticW!],
							[3, { ...kStateSlice, size: 2 * kvStateBytes }],
							[4, this.kvConvOutBuf],
							[5, lw.vSconvStaticW!],
						]));
						pass.dispatchWorkgroups(Math.ceil(nKV / 64), K, 2);
					} else if (lw.isSliding) {
						pass.setPipeline(this.specPipes.sconvStaticFwd);
						pass.setBindGroup(
							0,
							this.bg(this.specPipes.sconvStaticFwd, [
								[0, kvSconvU],
								[1, kStageSlice],
								[2, lw.kSconvStaticW!],
								[3, kStateSlice],
								[4, this.kConvOutBuf],
							]),
						);
						pass.dispatchWorkgroups(Math.ceil(nKV / 64), K);
						pass.setBindGroup(
							0,
							this.bg(this.specPipes.sconvStaticFwd, [
								[0, kvSconvU],
								[1, vStageSlice],
								[2, lw.vSconvStaticW!],
								[3, vStateSlice],
								[4, this.vConvOutBuf],
							]),
						);
						pass.dispatchWorkgroups(Math.ceil(nKV / 64), K);
					} else {
						if (!fusedAttn) {
							runGemm(pass, lw.kDynProj!, kInSlice, this.kDynWSlice, cfg.numKeyValueHeads * cfg.sconvKernelSize, H);
							runGemm(pass, lw.vDynProj!, vInSlice, this.vDynWSlice, cfg.numKeyValueHeads * cfg.sconvKernelSize, H);
							attnGemmDispatches += 2;
						}
						pass.setPipeline(this.specPipes.sconvDynamicFwd);
						pass.setBindGroup(
							0,
							this.bg(this.specPipes.sconvDynamicFwd, [
								[0, kvSconvU],
								[1, kStageSlice],
								[2, lw.kDynStaticW!],
								[3, this.kDynWSlice],
								[4, kStateSlice],
								[5, this.kConvOutBuf],
							]),
						);
						pass.dispatchWorkgroups(Math.ceil(nKV / 64), K);
						pass.setBindGroup(
							0,
							this.bg(this.specPipes.sconvDynamicFwd, [
								[0, kvSconvU],
								[1, vStageSlice],
								[2, lw.vDynStaticW!],
								[3, this.vDynWSlice],
								[4, vStateSlice],
								[5, this.vConvOutBuf],
							]),
						);
						pass.dispatchWorkgroups(Math.ceil(nKV / 64), K);
					}

				});
				setStage("attnCore");
				dispatchPass((pass) => {
					if (this.kv35Pipes) {
						const pipes = this.kv35Pipes;
						const prepRes = useBaked
							? (step.isSliding ? this.dynKv35PrepSlide! : this.dynKv35PrepGlob!)
							: vc.prepQrParamsBuf;
						const attnRes = useBaked
							? (step.isSliding ? this.dynKv35AttnSlide! : this.dynKv35AttnGlob!)
							: vc.attnParamsBuf;
						if (useKv35Fast) {
							pass.setPipeline(pipes.prepSplit);
							pass.setBindGroup(
								0,
								this.bg(pipes.prepSplit, [
									[0, prepRes],
									[1, this.fusedQgrsOutBuf],
									[2, this.kvConvOutBuf],
									[3, lw.prepScalesF32Buf!],
									[4, this.qPrepBuf],
									[5, this.rPrepBuf],
									[6, vc.slotA],
									[7, vc.slotB],
								]),
							);
							pass.dispatchWorkgroups(2 * cfg.numAttentionHeads + cfg.numKeyValueHeads, K);
						} else {
							const packU = this.getUniform(
								`kv35_pack_${K}_${nQ}_${nKV}_${nR}`,
								new Uint32Array([K, nQ, nKV, nR]),
							);
							pass.setPipeline(this.kv35PackPrepPipe!);
							pass.setBindGroup(
								0,
								this.bg(this.kv35PackPrepPipe!, [
									[0, packU],
									[1, this.qProjSlice],
									[2, this.kConvOutBuf],
									[3, this.vConvOutBuf],
									[4, this.rProjSlice],
									[5, this.kv35PrepInBuf!],
								]),
							);
							pass.dispatchWorkgroups(Math.ceil((K * (nQ + 2 * nKV + nR)) / 64));

							pass.setPipeline(pipes.prep);
							pass.setBindGroup(
								0,
								this.bg(pipes.prep, [
									[0, prepRes],
									[1, this.kv35PrepInBuf!],
									[2, lw.prepScalesF32Buf!],
									[3, this.qPrepBuf],
									[4, this.rPrepBuf],
									[5, vc.slotA],
									[6, vc.slotB],
								]),
							);
							pass.dispatchWorkgroups(2 * cfg.numAttentionHeads + cfg.numKeyValueHeads, K);
						}

						// Global visits (and sliding visits with useKv35FastAttnCore): shared-decode partial + parallel combine.
						const shared = (!step.isSliding && this.kv35SharedGlobal) || (step.isSliding && useSharedSlide);
						const partial = shared ? kv35SharedPartialDispatch(pipes, K) : { pipeline: pipes.partial, z: K };
						const combinePipe = shared ? pipes.parallelCombine! : pipes.combine;
						pass.setPipeline(partial.pipeline);
						pass.setBindGroup(
							0,
							this.bg(partial.pipeline, [
								[0, attnRes],
								[1, this.qPrepBuf],
								[2, vc.slotA],
								[3, vc.slotB],
								[4, this.pmBuf],
								[5, this.plBuf],
								[6, this.poBuf],
								[7, this.rPrepBuf],
								[8, lw.relTableF32Buf],
							]),
						);
						pendingDynY = step.isSliding ? "sliding" : "global";
						pass.dispatchWorkgroups(cfg.numKeyValueHeads, step.isSliding ? slideChunks : globalChunks, partial.z);

						pass.setPipeline(combinePipe);
						pass.setBindGroup(
							0,
							this.bg(combinePipe, [
								[0, attnRes],
								[4, this.pmBuf],
								[5, this.plBuf],
								[6, this.poBuf],
								[7, this.attnOutBuf],
								[8, this.sinkProjSlice],
								[9, this.gateProjSlice],
							]),
						);
						pass.dispatchWorkgroups(cfg.numAttentionHeads, K);
					} else {
					const qrRes = useBaked ? (step.isSliding ? this.dynQrSlide : this.dynQrGlob) : vc.prepQrParamsBuf;
					const kvRes = useBaked ? (step.isSliding ? this.dynKvSlide : this.dynKvGlob) : vc.prepKvParamsBuf;
					const attnRes = useBaked ? (step.isSliding ? this.dynAttnSlide : this.dynAttnGlob) : vc.attnParamsBuf;
					// Prep Q/R + Prep & Write K/V into zero-copy ring-safe KV cache
					pass.setPipeline(this.prepQrPipe);
					pass.setBindGroup(
						0,
						this.bg(this.prepQrPipe, [
							[0, qrRes],
							[1, this.qProjSlice],
							[2, this.rProjSlice],
							[3, lw.qScaleF32Buf],
							[4, lw.relScaleF32Buf],
							[5, this.qPrepBuf],
							[6, this.rPrepBuf],
						]),
					);
					pass.dispatchWorkgroups(cfg.numAttentionHeads, K);

					pass.setPipeline(this.prepKvPipe!);
					pass.setBindGroup(
						0,
						this.bg(this.prepKvPipe!, [
							[0, kvRes],
							[1, this.kConvOutBuf],
							[2, this.vConvOutBuf],
							[3, vc.slotA],
							[4, vc.slotB],
						]),
					);
					pass.dispatchWorkgroups(cfg.numKeyValueHeads, K);

					// Batched K=1..8 causal biased + sink + gated Flash-Decoding
					pass.setPipeline(this.verifyPartialPipe!);
					pass.setBindGroup(
						0,
						this.bg(this.verifyPartialPipe!, [
							[0, attnRes],
							[1, this.qPrepBuf],
							[2, vc.slotA],
							[3, vc.slotB],
							[4, this.pmBuf],
							[5, this.plBuf],
							[6, this.poBuf],
							[7, this.rPrepBuf],
							[8, lw.relTableF32Buf],
						]),
					);
					pendingDynY = step.isSliding ? "sliding" : "global";
					pass.dispatchWorkgroups(cfg.numKeyValueHeads, span.chunks, Math.ceil(K / 2));

					pass.setPipeline(this.verifyCombinePipe!);
					pass.setBindGroup(
						0,
						this.bg(this.verifyCombinePipe!, [
							[0, attnRes],
							[1, this.pmBuf],
							[2, this.plBuf],
							[3, this.poBuf],
							[4, this.attnOutBuf],
							[5, this.sinkProjSlice],
							[6, this.gateProjSlice],
						]),
					);
					pass.dispatchWorkgroups(cfg.numAttentionHeads, K);
					}

					// wo_ud -> attn_sconv (+ fused residual add on non-boundary, or direct write to residualBuf on boundary)
					runGemm(pass, lw.wo, this.attnOutBuf, aStageSlice, H, nQ);
					if (useFusedVerify && !step.isBoundary) {
						pass.setPipeline(this.specPipes.sconvStaticFwdAdd);
						pass.setBindGroup(
							0,
							this.bg(this.specPipes.sconvStaticFwdAdd, [
								[0, hSconvU],
								[1, aStageSlice],
								[2, lw.attnSconvW],
								[3, aStateSlice],
								[4, this.xCurBuf],
								[5, this.residualBuf],
							]),
						);
						pass.dispatchWorkgroups(Math.ceil(H / 64), K);
					} else {
						pass.setPipeline(this.specPipes.sconvStaticFwd);
						pass.setBindGroup(
							0,
							this.bg(this.specPipes.sconvStaticFwd, [
								[0, hSconvU],
								[1, aStageSlice],
								[2, lw.attnSconvW],
								[3, aStateSlice],
								[4, useFusedVerify ? this.residualBuf : this.xTmpBuf],
							]),
						);
						pass.dispatchWorkgroups(Math.ceil(H / 64), K);
					}
				});

				// Block boundary push or residual add -> residualBuf[K, H]
				if (step.isBoundary) {
					copyKH(this.xCurBuf, 0, this.blocksPoolBuf, numBlocks * blockBytes);
					numBlocks++;
					if (!useFusedVerify) {
						copyKH(this.xTmpBuf, 0, this.residualBuf, 0);
					}
				} else if (!useFusedVerify) {
					dispatchPass((pass) => {
						pass.setPipeline(this.addPipe);
						pass.setBindGroup(0, this.bg(this.addPipe, [[0, addHU], [1, this.xTmpBuf], [2, this.xCurBuf], [3, this.residualBuf]]));
						pass.dispatchWorkgroups(Math.ceil((K * H) / 64));
					});
				}

				// 3. MLP Input (AttnRes + optional MessageGate + RMSNorm) + Router + Tile Planner
				setStage("mlpIn");
				if (!useFusedVerify) {
					copyKH(this.residualBuf, 0, this.blocksPoolBuf, numBlocks * blockBytes);
				}
				const S2 = numBlocks + 1;
				const arMlpU = this.getUniform(`ar_${K}_${S2}_1_${isMsgPass ? 0 : 1}_${bf16Down}`, (() => {
					const ab = new ArrayBuffer(32);
					new Uint32Array(ab, 0, 7).set([K, maxK, S2, 1, H, isMsgPass ? 0 : 1, bf16Down]);
					new Float32Array(ab, 28, 1)[0] = cfg.rmsNormEps;
					return ab;
				})());

				dispatchPass((pass) => {
					if (useFusedVerify) {
						const arPipe = isMsgPass && msgPrepFused ? this.attnResHNormPipe! : this.attnResCurPipe;
						pass.setPipeline(arPipe);
						pass.setBindGroup(
							0,
							this.bg(arPipe, [
								[0, arMlpU],
								[1, this.blocksPoolBuf],
								[2, this.residualBuf],
								[3, lw.mlpQuery],
								[4, isMsgPass ? (msgPrepFused ? this.msgHmBuf : this.dummyNormBuf) : lw.mlpNormF32Buf],
								[5, isMsgPass ? this.qkvMixedBuf : this.mlpInBuf],
							]),
						);
					} else {
						pass.setPipeline(this.attnResPipe);
						pass.setBindGroup(
							0,
							this.bg(this.attnResPipe, [
								[0, arMlpU],
								[1, this.blocksPoolBuf],
								[2, lw.mlpQuery],
								[3, isMsgPass ? this.dummyNormBuf : lw.mlpNormF32Buf],
								[4, isMsgPass ? this.qkvMixedBuf : this.mlpInBuf],
							]),
						);
					}
					pass.dispatchWorkgroups(1, K);

					if (isMsgPass) {
						const flags = 1 | 2 | (this.messageGateDownPolicy === "stored_bf16" ? 4 : 0);
						const mgMlpU = this.getUniform(`mg1_${K}_${step.loopOffset}_${flags}`, (() => {
							const ab = new ArrayBuffer(48);
							new Uint32Array(ab, 0, 8).set([
								K,
								maxK,
								1,
								H,
								cfg.gateRank,
								(step.loopOffset * 4 + 3) * H,
								numLoop * 4 * H,
								flags,
							]);
							new Float32Array(ab, 32, 1)[0] = cfg.rmsNormEps;
							return ab;
						})());
						const hChunks = Math.ceil(H / 128);
						const rGroups = Math.ceil(cfg.gateRank / 4);
						if (!msgPrepFused) {
							pass.setPipeline(this.msgPrepPipe);
							pass.setBindGroup(0, this.bg(this.msgPrepPipe, [[0, mgMlpU], [1, this.qkvMixedBuf], [2, this.allMessagesBuf], [3, this.msgHmBuf]]));
							pass.dispatchWorkgroups(2, K);
						}
						pass.setPipeline(msgDownActivePipe);
						pass.setBindGroup(0, this.bg(msgDownActivePipe, [[0, mgMlpU], [1, this.msgHmBuf], [2, lw.ctrlMlpDownBuf!], [3, this.msgZBuf], ...(msgPrepFused ? [[4, this.msgNormBuf!] as [number, GPUBuffer]] : [])]));
						pass.dispatchWorkgroups(useSplitMsgDown ? cfg.gateRank : rGroups, 1, useKMsgDown ? 1 : K);
						pass.setPipeline(msgUpMixActivePipe);
						pass.setBindGroup(0, this.bg(msgUpMixActivePipe, [[0, mgMlpU], [1, this.msgZBuf], [2, this.qkvMixedBuf], [3, this.allMessagesBuf], [4, lw.ctrlMlpForgetBuf!], [5, lw.ctrlMlpGainBuf!], [6, this.mlpInBuf], [7, this.msgPartialsBuf]]));
						pass.dispatchWorkgroups(hChunks, 1, useKMsgUpMix ? 1 : K);
						pass.setPipeline(this.msgPostNormPipe);
						pass.setBindGroup(0, this.bg(this.msgPostNormPipe, [[0, mgMlpU], [1, this.msgPartialsBuf], [2, lw.mlpNormBf16], [3, this.mlpInBuf]]));
						pass.dispatchWorkgroups(hChunks, 1, K);
					}

					runGemm(pass, lw.routerWeight, this.mlpInBuf, this.routerLogitsBuf, E, H);
					if (fusedRouterTilePipe) {
						pass.setPipeline(fusedRouterTilePipe);
						pass.setBindGroup(
							0,
							this.bg(fusedRouterTilePipe, [
								[0, fusedRouterTileU!],
								[1, this.routerLogitsBuf],
								[2, lw.routerBias],
								[3, this.routeWeightsBuf],
								[4, this.tilesBuf],
								[5, this.indGateUpBuf],
								[6, this.indDownBuf],
							]),
						);
						pass.dispatchWorkgroups(1);
					} else {
						pass.setPipeline(this.routerTopKPipe);
						pass.setBindGroup(
							0,
							this.bg(this.routerTopKPipe, [
								[0, routerU],
								[1, this.routerLogitsBuf],
								[2, lw.routerBias],
								[3, this.routeIdsBuf],
								[4, this.routeWeightsBuf],
							]),
						);
						pass.dispatchWorkgroups(K);

						// Build the expert tiles and indirect arguments. WebGPU scopes resource usage per dispatch,
						// so the MoE dispatches can consume these arguments in the same compute pass.
						pass.setPipeline(buildTilesPipe);
						pass.setBindGroup(
							0,
							this.bg(buildTilesPipe, [
								[0, useBaked ? moePlanU! : vc.moePlanParamsBuf],
								[1, this.routeIdsBuf],
								[2, this.tilesBuf],
								[3, this.indGateUpBuf],
								[4, this.indDownBuf],
							]),
						);
						pass.dispatchWorkgroups(1);
					}
				});
				if (!this.singlePass) {
					endPass();
				}

				// 4. Grouped / 8-Lane TILE_M=8 NVFP4/MXFP8 or Q3_G64 MoE + mlp_sconv + Residual -> xCurBuf[K, H]
				setStage("moe");
				dispatchPass((pass) => {
					if (this.q3MoePipes) {
						if (!lw.q3W13 || !lw.q3W2) {
							throw new Error(`Missing Q3_G64 expert weights on layer ${step.layerIdx}`);
						}
						// Direct grid-stride path: a fixed grid of tile rows, each workgroup looping over
						// TileArgs[1] (= totalTiles from the router/tile planner) instead of an indirect launch.
						const q3Gu = useQ3M2
							? useDirectQ3
								? this.q3MoePipes.gateUpM2Direct
								: this.q3MoePipes.gateUpM2
							: useQ3ExactM2
								? useDirectQ3
									? this.q3MoePipes.gateUpM2ExactDirect
									: this.q3MoePipes.gateUpM2Exact
								: useQ3G16
									? useDirectQ3
										? this.q3MoePipes.gateUpG16Direct
										: this.q3MoePipes.gateUpG16
									: useDirectQ3
										? this.q3MoePipes.gateUpDirect
										: this.q3MoePipes.gateUp;
						const q3Dn = useQ3M2
							? useDirectQ3
								? this.q3MoePipes.downM2Direct
								: this.q3MoePipes.downM2
							: useQ3ExactM2
								? useDirectQ3
									? this.q3MoePipes.downM2ExactDirect
									: this.q3MoePipes.downM2Exact
								: useQ3G16
									? useDirectQ3
										? this.q3MoePipes.downG16Direct
										: this.q3MoePipes.downG16
									: useDirectQ3
										? this.q3MoePipes.downDirect
										: this.q3MoePipes.down;
						const q3TileRows = Math.min(maxT, q3DirectRows);
						const guEntries: [number, GPUBuffer][] = [
							[0, lw.q3W13.lo],
							[1, lw.q3W13.hi],
							[2, lw.q3W13.scales],
							[3, this.mlpInBuf],
							[4, this.moeMidBuf],
							[5, q3GuU!],
							[6, this.tilesBuf],
						];
						if (useDirectQ3) guEntries.push([7, this.indGateUpBuf]);
						pass.setPipeline(q3Gu);
						pass.setBindGroup(0, this.bg(q3Gu, guEntries));
						if (useDirectQ3) pass.dispatchWorkgroups(guWgX, q3TileRows, 1);
						else pass.dispatchWorkgroupsIndirect(this.indGateUpBuf, 0);

						const dnEntries: [number, GPUBuffer][] = [
							[0, lw.q3W2.lo],
							[1, lw.q3W2.hi],
							[2, lw.q3W2.scales],
							[3, this.moeMidBuf],
							[4, this.moePairBuf],
							[5, q3DnU!],
							[6, this.tilesBuf],
							[7, this.routeWeightsBuf],
						];
						if (useDirectQ3) dnEntries.push([8, this.indDownBuf]);
						pass.setPipeline(q3Dn);
						pass.setBindGroup(0, this.bg(q3Dn, dnEntries));
						if (useDirectQ3) pass.dispatchWorkgroups(dnWgX, q3TileRows, 1);
						else pass.dispatchWorkgroupsIndirect(this.indDownBuf, 0);
					} else if (this.q25MoePipes) {
						if (!lw.q25W13 || !lw.q25W2) {
							throw new Error(`Missing Q25_G64 expert weights on layer ${step.layerIdx}`);
						}
						const q25Gu = useQ25M2
							? useDirectQ3
								? this.q25MoePipes.gateUpM2Direct
								: this.q25MoePipes.gateUpM2
							: this.q25MoePipes.gateUp;
						const q25Dn = useQ25M2
							? useDirectQ3
								? this.q25MoePipes.downM2Direct
								: this.q25MoePipes.downM2
							: this.q25MoePipes.down;
						const q25TileRows = Math.min(maxT, q3DirectRows);
						const guEntries: [number, GPUBuffer][] = [
							[0, lw.q25W13.packed],
							[1, lw.q25W13.scales],
							[2, this.mlpInBuf],
							[3, this.moeMidBuf],
							[4, q25GuU!],
							[5, this.tilesBuf],
						];
						if (useDirectQ3) guEntries.push([6, this.indGateUpBuf]);
						pass.setPipeline(q25Gu);
						pass.setBindGroup(0, this.bg(q25Gu, guEntries));
						if (useDirectQ3) pass.dispatchWorkgroups(guWgX, q25TileRows, 1);
						else pass.dispatchWorkgroupsIndirect(this.indGateUpBuf, 0);

						const dnEntries: [number, GPUBuffer][] = [
							[0, lw.q25W2.packed],
							[1, lw.q25W2.scales],
							[2, this.moeMidBuf],
							[3, this.moePairBuf],
							[4, q25DnU!],
							[5, this.tilesBuf],
							[6, this.routeWeightsBuf],
						];
						if (useDirectQ3) dnEntries.push([7, this.indDownBuf]);
						pass.setPipeline(q25Dn);
						pass.setBindGroup(0, this.bg(q25Dn, dnEntries));
						if (useDirectQ3) pass.dispatchWorkgroups(dnWgX, q25TileRows, 1);
						else pass.dispatchWorkgroupsIndirect(this.indDownBuf, 0);
					} else if (lw.mode === "nvfp4") {
						pass.setPipeline(activeNativeMoe!.nvfp4GateUp);
						pass.setBindGroup(
							0,
							this.bg(activeNativeMoe!.nvfp4GateUp, [
								[0, lw.w13Weight!],
								[1, lw.w13Scales!],
								[2, this.mlpInBuf],
								[3, this.moeMidBuf],
								[4, nvGuU!],
								[5, this.tilesBuf],
								[6, lw.w13ExpertScalesBuf!],
							]),
						);
						pass.dispatchWorkgroupsIndirect(this.indGateUpBuf, 0);

						pass.setPipeline(activeNativeMoe!.nvfp4Down);
						pass.setBindGroup(
							0,
							this.bg(activeNativeMoe!.nvfp4Down, [
								[0, lw.w2Weight!],
								[1, lw.w2Scales!],
								[2, this.moeMidBuf],
								[3, this.moePairBuf],
								[4, nvDnU!],
								[5, this.tilesBuf],
								[6, this.routeWeightsBuf],
								[7, lw.w2ExpertScalesBuf!],
							]),
						);
						pass.dispatchWorkgroupsIndirect(this.indDownBuf, 0);
					} else {
						pass.setPipeline(activeNativeMoe!.mxfp8GateUp);
						pass.setBindGroup(
							0,
							this.bg(activeNativeMoe!.mxfp8GateUp, [
								[0, lw.w13Weight!],
								[1, lw.w13Scales!],
								[2, this.mlpInBuf],
								[3, this.moeMidBuf],
								[4, mxGuU!],
								[5, this.tilesBuf],
							]),
						);
						pass.dispatchWorkgroupsIndirect(this.indGateUpBuf, 0);

						pass.setPipeline(activeNativeMoe!.mxfp8Down);
						pass.setBindGroup(
							0,
							this.bg(activeNativeMoe!.mxfp8Down, [
								[0, lw.w2Weight!],
								[1, lw.w2Scales!],
								[2, this.moeMidBuf],
								[3, this.moePairBuf],
								[4, mxDnU!],
								[5, this.tilesBuf],
								[6, this.routeWeightsBuf],
							]),
						);
						pass.dispatchWorkgroupsIndirect(this.indDownBuf, 0);
					}

					pass.setPipeline(reduceTokensPipe);
					pass.setBindGroup(
						0,
						this.bg(reduceTokensPipe, [
							[0, moeRedU],
							[1, this.moePairBuf],
							[2, mStageSlice],
						]),
					);
					pass.dispatchWorkgroups(Math.ceil(H / 64), K);

					if (useFusedVerify) {
						pass.setPipeline(this.specPipes.sconvStaticFwdAdd);
						pass.setBindGroup(
							0,
							this.bg(this.specPipes.sconvStaticFwdAdd, [
								[0, hSconvU],
								[1, mStageSlice],
								[2, lw.mlpSconvW],
								[3, mStateSlice],
								[4, this.residualBuf],
								[5, this.xCurBuf],
							]),
						);
						pass.dispatchWorkgroups(Math.ceil(H / 64), K);
					} else {
						pass.setPipeline(this.specPipes.sconvStaticFwd);
						pass.setBindGroup(
							0,
							this.bg(this.specPipes.sconvStaticFwd, [
								[0, hSconvU],
								[1, mStageSlice],
								[2, lw.mlpSconvW],
								[3, mStateSlice],
								[4, this.xTmpBuf],
							]),
						);
						pass.dispatchWorkgroups(Math.ceil(H / 64), K);

						pass.setPipeline(this.addPipe);
						pass.setBindGroup(0, this.bg(this.addPipe, [[0, addHU], [1, this.xTmpBuf], [2, this.residualBuf], [3, this.xCurBuf]]));
						pass.dispatchWorkgroups(Math.ceil((K * H) / 64));
					}
				});
			}

			// Step 5: Final Block AttnRes + Final RMSNorm + Tap 48 + Unembed (softcap 30.0) + GPU Accept + 192-SConv Commit!
			setStage("unembed");
			if (!useFusedVerify) {
				copyKH(this.xCurBuf, 0, this.blocksPoolBuf, numBlocks * blockBytes);
			}
			const SFin = numBlocks + 1;
			const arFinU = this.getUniform(`ar_${K}_${SFin}_1_1`, (() => {
				const ab = new ArrayBuffer(32);
				new Uint32Array(ab, 0, 7).set([K, maxK, SFin, 1, H, 1, 0]);
				new Float32Array(ab, 28, 1)[0] = cfg.rmsNormEps;
				return ab;
			})());
			const argmaxU = this.getUniform(`argmax_${K}`, specArgmaxParams(K, cfg.unpaddedVocabSize, cfg.unpaddedVocabSize));
			const acceptRes: GPUBuffer | BufferSlice = useBaked
				? this.dynAccept
				: this.getUniform(`accept_${K}`, specAcceptParams(K, basePos, this.turnEndToken), true);
			const commitKvU = this.getUniform(`commit_kv_${K}`, specSconvCommitParams(K, nKV, totalVisits * 2));
			const commitHU = this.getUniform(`commit_h_${K}`, specSconvCommitParams(K, H, totalVisits * 2));

			dispatchPass((pass) => {
				if (useFusedVerify) {
					pass.setPipeline(this.attnResCurPipe);
					pass.setBindGroup(
						0,
						this.bg(this.attnResCurPipe, [
							[0, arFinU],
							[1, this.blocksPoolBuf],
							[2, this.xCurBuf],
							[3, this.outputQuery],
							[4, this.finalNormF32Buf],
							[5, this.finalHiddenBuf],
						]),
					);
				} else {
					pass.setPipeline(this.attnResPipe);
					pass.setBindGroup(
						0,
						this.bg(this.attnResPipe, [
							[0, arFinU],
							[1, this.blocksPoolBuf],
							[2, this.outputQuery],
							[3, this.finalNormF32Buf],
							[4, this.finalHiddenBuf],
						]),
					);
				}
				pass.dispatchWorkgroups(1, K);

				runGemm(pass, this.unembedWeight, this.finalHiddenBuf, this.logitsBuf, cfg.unpaddedVocabSize, H, cfg.finalLogitSoftcapping);

				// Zero-logit-readback GPU argmax + speculative acceptance -> 48-byte AcceptState
				pass.setPipeline(argmaxPass1.pipe);
				pass.setBindGroup(
					0,
					this.bg(argmaxPass1.pipe, [
						[0, argmaxU],
						[1, this.logitsBuf],
						[2, this.argmaxChunkValBuf],
						[3, this.argmaxChunkIdxBuf],
						...argmaxPass1.params,
					]),
				);
				pass.dispatchWorkgroups(SPEC_ARGMAX_CHUNKS, K);

				pass.setPipeline(this.specPipes.greedyAccept);
				pass.setBindGroup(
					0,
					this.bg(this.specPipes.greedyAccept, [
						[0, acceptRes],
						[1, this.argmaxChunkValBuf],
						[2, this.argmaxChunkIdxBuf],
						[3, this.tokensBuf],
						[4, this.acceptStateBuf],
					]),
				);
				pass.dispatchWorkgroups(1);
			});

			// Save final capture tap (visit 48) inside active pass before ending pass
			const totalV = logicalVisits(cfg);
			if (this.tapBufs.has(totalV)) {
				copyKH(this.finalHiddenBuf, 0, this.tapBufs.get(totalV)!, 0);
			}
			endPass();
			this.lastVerifyMainComputePasses = computePasses;
			this.lastVerifyAttnGemmDispatches = attnGemmDispatches;
			this.lastVerifyGemmDispatches = totalGemmDispatches;
			if (mode === "prefill") {
				if (useBaked) {
					enc.copyBufferToBuffer(this.prefillForceBuf, (K - 1) * 8, this.acceptStateBuf, 0, 8);
				} else {
					this.device.queue.writeBuffer(this.prefillForceBuf, (K - 1) * 8, toOwnedArrayBuffer(new Uint32Array([K - 1, K])));
					this.curVerifyWriteBuffers++;
					enc.copyBufferToBuffer(this.prefillForceBuf, (K - 1) * 8, this.acceptStateBuf, 0, 8);
				}
				// Commit all 192 SConv states to K
				dispatchPass((pass) => {
					pass.setPipeline(this.specPipes.sconvCommit);
					pass.setBindGroup(
						0,
						this.bg(this.specPipes.sconvCommit, [
							[0, commitKvU],
							[1, this.acceptStateBuf],
							[2, this.kvConvStageBuf],
							[3, this.kvConvStateBuf],
						]),
					);
					pass.dispatchWorkgroups(Math.ceil(nKV / 64), totalVisits * 2);

					pass.setBindGroup(
						0,
						this.bg(this.specPipes.sconvCommit, [
							[0, commitHU],
							[1, this.acceptStateBuf],
							[2, this.hConvStageBuf],
							[3, this.hConvStateBuf],
						]),
					);
					pass.dispatchWorkgroups(Math.ceil(H / 64), totalVisits * 2);
				}, false, true);
			} else {
				// Speculative mode: GPU commits all 192 SConv states strictly to AcceptState[1] = accepted + 1!
				dispatchPass((pass) => {
					pass.setPipeline(this.specPipes.sconvCommit);
					pass.setBindGroup(
						0,
						this.bg(this.specPipes.sconvCommit, [
							[0, commitKvU],
							[1, this.acceptStateBuf],
							[2, this.kvConvStageBuf],
							[3, this.kvConvStateBuf],
						]),
					);
					pass.dispatchWorkgroups(Math.ceil(nKV / 64), totalVisits * 2);

					pass.setBindGroup(
						0,
						this.bg(this.specPipes.sconvCommit, [
							[0, commitHU],
							[1, this.acceptStateBuf],
							[2, this.hConvStageBuf],
							[3, this.hConvStateBuf],
						]),
					);
					pass.dispatchWorkgroups(Math.ceil(H / 64), totalVisits * 2);
				}, false, true);
			}

			// Read back ONLY 48 bytes (AcceptState) unless logits/taps are explicitly requested
			if (profileStages) endPass();
			this.lastVerifyComputePasses = computePasses;
			this.lastVerifyWriteBuffers = this.curVerifyWriteBuffers;
			this.lastVerifyBgLookups = this.curVerifyBgLookups;
			this.lastVerifyPlanHit = false;
			if (recordPlan) {
				this.bakedPlans.set(planKey, {
					mainOps: recMainOps,
					commitOps: recCommitOps,
					attnGemmDispatches,
					totalGemmDispatches,
				});
			}
			} // end cachedPlan else
			const verifierStageCount = stageOrder.length;
			let commitTimestampWrites: GPUComputePassTimestampWrites | undefined;
			if (gpuTapCommit && profileStages && tsQuerySet) {
				const idx = verifierStageCount * 2;
				stageOrder.push("drafterCommitCompute");
				commitTimestampWrites = {
					querySet: tsQuerySet, beginningOfPassWriteIndex: idx, endOfPassWriteIndex: idx + 1,
				};
			}
			// Stage profiling resolves the commit timestamp with the verifier queries.
			// Otherwise preserve readback overlap unless the caller requests a combined submission.
			const commitEncoder = gpuTapCommit && !profileStages && !opts.combineGpuTapCommit
				? this.device.createCommandEncoder({ label: "spec_verify_drafter_commit" })
				: null;
			gpuTapCommit?.encodeCommitFromGpu(commitEncoder ?? enc, {
				tapBufs: this.tapBufs,
				tapIds: cfg.targetLayerIds,
				numRows: K,
				committed: { buffer: this.acceptStateBuf, offset: 4 },
				timestampWrites: commitTimestampWrites,
			});
			enc.copyBufferToBuffer(this.acceptStateBuf, 0, acceptReadBuf, 0, SPEC_ACCEPT_STATE_U32S * 4);


			if (opts.readLogits) {
				const nBytes = K * cfg.unpaddedVocabSize * 4;
				logitsReadBuf = this.device.createBuffer({ size: nBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
				enc.copyBufferToBuffer(this.logitsBuf, 0, logitsReadBuf, 0, nBytes);
			}

			if (opts.readTaps) {
				const nBytes = K * H * 4;
				for (const [v, tb] of this.tapBufs.entries()) {
					const rb = this.device.createBuffer({ size: nBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
					tapReadBufs.set(v, rb);
					enc.copyBufferToBuffer(tb, 0, rb, 0, nBytes);
				}
			}

			if (tsQuerySet && tsResolveBuf && tsReadBuf) {
				const qCnt = profileStages ? stageOrder.length * 2 : 2 * tsPairs;
				enc.resolveQuerySet(tsQuerySet, 0, qCnt, tsResolveBuf, 0);
				enc.copyBufferToBuffer(tsResolveBuf, 0, tsReadBuf, 0, qCnt * 8);
			}

			// Both encoders are open here, so each carries its own label.
			this.device.queue.submit([...preCommands, enc.finish({ label: enc.label })]);

			const hasTs = Boolean(tsReadBuf && tsResolveBuf && tsQuerySet);
			const mapOps: Promise<void>[] = [startMapRead(acceptReadBuf)];
			if (useBaked) {
				if (tsReadBuf && tsResolveBuf && tsQuerySet) mapOps.push(startMapRead(tsReadBuf));
				if (logitsReadBuf) mapOps.push(startMapRead(logitsReadBuf));
				for (const rb of tapReadBufs.values()) mapOps.push(startMapRead(rb));
			}
			if (commitEncoder) this.device.queue.submit([commitEncoder.finish({ label: commitEncoder.label })]);
			if (advanceAtSubmit) {
				gpuTapCommit?.advanceContext(1);
				this.position = basePos + 1;
				this.gpuAnchorPos = basePos + 1;
			} else {
				// Until this verify is read back, the accept state does not describe the current position.
				this.gpuAnchorPos = -1;
			}
			const maps = await Promise.allSettled(mapOps);
			this.assertAlive();
			const acceptMap = maps[0]!;
			if (acceptMap.status === "rejected") {
				if (advanceAtSubmit) this.gpuAnchorPos = -1;
				throw acceptMap.reason;
			}
			const st = new Uint32Array(acceptReadBuf.getMappedRange()).slice();
			acceptReadBuf.unmap();

			const targetTokens = Array.from({ length: K }, (_, k) => st[4 + k]!);
			const accepted = mode === "prefill" ? K - 1 : st[0]!;
			const committed = mode === "prefill" ? K : st[1]!;
			const nextAnchor = mode === "prefill" ? targetTokens[K - 1]! : st[2]!;
			const newPosition = basePos + committed;
			if (advanceAtSubmit) {
				if (committed !== 1) {
					this.gpuAnchorPos = -1;
					throw new Error(`K=1 speculative verify committed ${committed} tokens`);
				}
			} else {
				gpuTapCommit?.advanceContext(committed);
				this.position = newPosition;
				if (mode === "speculative") this.gpuAnchorPos = newPosition;
			}
			for (const map of maps.slice(1)) {
				if (map.status === "rejected") throw map.reason;
			}

			const emittedTokens: number[] = [];
			// Accepted drafts equal the target's argmax at the previous position, so GPU-sourced drafts need no CPU ids.
			for (let k = 1; k < committed; k++) emittedTokens.push(opts.tokenIdsSource ? targetTokens[k - 1]! : tokenIds[k]!);
			emittedTokens.push(nextAnchor);

			let gpuMs: number | null = null;
			let stageGpuMs: Partial<Record<InklingSpecStage, number>> | undefined;
			if (hasTs) {
				if (!useBaked) {
					await tsReadBuf!.mapAsync(GPUMapMode.READ);
					this.assertAlive();
				}
				const ns = new BigUint64Array(tsReadBuf!.getMappedRange());
				if (profileStages) {
					stageGpuMs = {};
					const startNs = ns[0]!;
					const endNs = ns[verifierStageCount * 2 - 1]!;
					gpuMs = endNs >= startNs ? Number(endNs - startNs) / 1e6 : null;
					for (let i = 0; i < stageOrder.length; i++) {
						const stName = stageOrder[i]!;
						const t0 = ns[i * 2]!;
						const t1 = ns[i * 2 + 1]!;
						const dt = t1 >= t0 ? Number(t1 - t0) / 1e6 : 0;
						stageGpuMs[stName] = (stageGpuMs[stName] ?? 0) + dt;
					}
				} else {
					// Split step: first piece start to last piece end, idle gaps between pieces included.
					const startNs = ns[0]!;
					const endNs = ns[2 * tsPairs - 1]!;
					gpuMs = endNs >= startNs ? Number(endNs - startNs) / 1e6 : null;
				}
				tsReadBuf!.unmap();
			}

			let logits: Float32Array | undefined;
			if (logitsReadBuf) {
				if (!useBaked) {
					await logitsReadBuf.mapAsync(GPUMapMode.READ);
					this.assertAlive();
				}
				logits = new Float32Array(logitsReadBuf.getMappedRange()).slice();
				logitsReadBuf.unmap();
			}

			let taps: Map<number, Float32Array> | undefined;
			if (opts.readTaps) {
				taps = new Map();
				for (const [v, rb] of tapReadBufs.entries()) {
					if (!useBaked) {
						await rb.mapAsync(GPUMapMode.READ);
						this.assertAlive();
					}
					taps.set(v, new Float32Array(rb.getMappedRange()).slice());
					rb.unmap();
				}
			}

			return {
				basePos,
				numTokens: K,
				accepted,
				committed,
				nextAnchor,
				newPosition,
				targetTokens,
				emittedTokens,
				gpuMs,
				...(stageGpuMs ? { stageGpuMs } : {}),
				wallMs: performance.now() - wallStart,
				logits,
				taps,
			};
		} finally {
			unmapBufferSafely(acceptReadBuf);
			if (!profileStages) unmapBufferSafely(tsReadBuf);
			destroyResourceSafely(logitsReadBuf);
			for (const rb of tapReadBufs.values()) destroyResourceSafely(rb);
			if (profileStages) {
				destroyResourceSafely(tsReadBuf);
				destroyResourceSafely(tsResolveBuf);
				destroyResourceSafely(tsQuerySet);
			}
		}
	}

	private ensureTreeVerifyResources(): TreeVerifyResources {
		if (this.treeVerifyRes) return this.treeVerifyRes;
		const created: GPUBuffer[] = [];
		const mk = (size: number, usage: GPUBufferUsageFlags) => {
			const b = this.device.createBuffer({ size, usage });
			created.push(b);
			return b;
		};
		try {
			const cfg = this.config;
			const kvHeads = cfg.numKeyValueHeads;
			const totalVisits = this.schedule.length;
			const align = Math.max(4, this.device.limits.minStorageBufferOffsetAlignment ?? 256);
			const alignStride = (n: number) => Math.ceil(n / align) * align;

			const treePipes = createDFlashTreePipelines(this.device);
			const kv35TreePipes = this.kv35Pipes
				? createInklingKv35TreePipelines(this.device, this.group, {
						useSubgroups: this.kv35SubgroupsActive,
						shared: this.kv35SharedGlobal,
					})
				: null;
			const f16Q8TreePipes = this.kv35Pipes
				? null
				: createDFlashTreeAttentionPipelines(this.device, this.group, this.kvFormat as KvFormat, 2, true, { shared: true });
			const packedKvCommitPipe = this.kv35Pipes
				? null
				: this.device.createComputePipeline({
						label: `spec_tree_kv_commit_packed_${this.kvFormat}`,
						layout: "auto",
						compute: {
							module: this.device.createShaderModule({
								label: `spec_tree_kv_commit_packed_${this.kvFormat}`,
								code: this.kvFormat === "f16" ? SPEC_TREE_KV_COMMIT_PACKED_F16_WGSL : SPEC_TREE_KV_COMMIT_PACKED_Q8_WGSL,
							}),
							entryPoint: "main",
						},
					});

			const stageSliceSizeA =
				this.kvFormat === "kv35_hadamard"
					? MAX_VERIFY_TOKENS * kvHeads * 24 * 4
					: this.kvFormat === "f16"
						? kvSlotWordsF16(MAX_VERIFY_TOKENS, kvHeads) * 4
						: kvCombinedWordsQ8(MAX_VERIFY_TOKENS, kvHeads) * 4;
			const stageSliceSizeB =
				this.kvFormat === "kv35_hadamard"
					? MAX_VERIFY_TOKENS * kvHeads * 4 * 4
					: this.kvFormat === "f16"
						? kvSlotWordsF16(MAX_VERIFY_TOKENS, kvHeads) * 4
						: kvCombinedMetaWordsQ8(MAX_VERIFY_TOKENS, kvHeads) * 4;
			const stageStrideA = alignStride(stageSliceSizeA);
			const stageStrideB = alignStride(stageSliceSizeB);

			const parentsBuf = mk(DFLASH_TREE_MAX_WIDTH * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
			const metaBuf = mk(
				TREE_META_UNIFORM_BYTES,
				GPUBufferUsage.STORAGE | GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
			);
			const acceptStateBuf = mk(
				DFLASH_TREE_ACCEPT_STATE_U32S * 4,
				GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
			);
			const acceptReadBuf = mk(
				DFLASH_TREE_ACCEPT_STATE_U32S * 4,
				GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
			);
			const kvStageA = mk(totalVisits * stageStrideA, GPUBufferUsage.STORAGE);
			const kvStageB = mk(totalVisits * stageStrideB, GPUBufferUsage.STORAGE);

			this.ownedBuffers.push(...created);
			this.recordPeak();
			this.treeVerifyRes = {
				treePipes,
				kv35TreePipes,
				f16Q8TreePipes,
				packedKvCommitPipe,
				parentsBuf,
				metaBuf,
				acceptStateBuf,
				acceptReadBuf,
				kvStageA,
				kvStageB,
				stageStrideA,
				stageStrideB,
				stageSliceSizeA,
				stageSliceSizeB,
				extraScratch: null,
			};
			return this.treeVerifyRes;
		} catch (error) {
			for (const b of created) destroyResourceSafely(b);
			throw error;
		}
	}

	private getTreeAttentionScratch(
		tr: TreeVerifyResources,
		needChunks: number,
	): [GPUBuffer, GPUBuffer, GPUBuffer] {
		if (needChunks <= this.attentionScratchChunks(this.allocatedGlobalPositions)) {
			return [this.pmBuf, this.plBuf, this.poBuf];
		}
		if (tr.extraScratch && tr.extraScratch.chunks >= needChunks) {
			return [tr.extraScratch.pm, tr.extraScratch.pl, tr.extraScratch.po];
		}
		const bytesPerChunk = MAX_VERIFY_TOKENS * this.config.numAttentionHeads * HEAD_DIM * 4;
		const maxChunksByDevice = Math.floor(
			Math.min(this.device.limits.maxBufferSize, this.device.limits.maxStorageBufferBindingSize) / bytesPerChunk,
		);
		const geometricChunks = tr.extraScratch ? tr.extraScratch.chunks * 2 : needChunks;
		const allocChunks = Math.max(needChunks, Math.min(geometricChunks, maxChunksByDevice));
		const [pm, pl, po] = this.makeAttentionScratch(allocChunks);
		const prev = tr.extraScratch;
		this.ownedBuffers.push(pm, pl, po);
		this.recordPeak();
		tr.extraScratch = { chunks: allocChunks, pm, pl, po };
		if (prev) {
			const retired = new Set([prev.pm, prev.pl, prev.po]);
			for (let i = this.ownedBuffers.length - 1; i >= 0; i--) {
				if (retired.has(this.ownedBuffers[i]!)) this.ownedBuffers.splice(i, 1);
			}
			this.treeBakedPlans.clear();
			this.bgCache.clear();
			destroyResourceSafely(prev.pm);
			destroyResourceSafely(prev.pl);
			destroyResourceSafely(prev.po);
		}
		return [pm, pl, po];
	}

	/**
	 * Opt-in W <= 8 DFlash2 Ancestor-Masked Tree Verification + GPU-Resident Winning-Branch Commit.
	 *
	 * Accepts either CPU `{ tokenIds, parents }` or zero-readback GPU `{ width, tokens, parents, meta }`
	 * (directly from `InklingDFlash2Drafter.draftTree(..., { gpuOnly: true })`). Reuses all existing
	 * dense GEMM, MoE, AttnRes, MessageGate, and unembed/argmax-pass1 pipelines unchanged, substituting
	 * ancestor-masked tree short-convs, ring-safe staged tree attention (`kv35_hadamard`, `f16`, or `q8`),
	 * GPU winning-branch selection, and zero-write-on-reject SConv + KV + optional drafter tap commits.
	 * Zero overhead when unused; leaves linear `forwardVerifyBatch` completely untouched.
	 */
	async forwardVerifyTree(
		tree: InklingVerifyTreeInput,
		opts: InklingVerifyTreeOptions = {},
	): Promise<InklingVerifyTreeResult> {
		this.assertAlive();
		opts.signal?.throwIfAborted();
		// Its rows predict positions that depend on tree depth, which the sampled pass 1 does not read yet.
		if (this.sampling) throw new Error("Tree verify does not support sampling; use linear speculative decoding");
		const cfg = this.config;
		const parsed = validateVerifyTreeInput(tree, cfg.unpaddedVocabSize);
		const W = parsed.width;
		const gpuTreeTapCommit = opts.gpuTreeTapCommit;
		if (gpuTreeTapCommit && (gpuTreeTapCommit.device !== this.device || opts.readTaps)) {
			throw new Error("GPU tree tap commit requires a same-device verify without host tap readback");
		}
		if (this.treeVerifyRes && this.treeVerifyRes.acceptReadBuf.mapState !== "unmapped") {
			throw new Error("A previous forwardVerifyTree readback is still in flight");
		}
		if (this.position + W > this.maxGlobalPositions) {
			throw new RangeError(`seqLen (${this.position + W}) exceeds maxGlobalPositions (${this.maxGlobalPositions})`);
		}

		// Validate KV35 / f16 / q8 tree uniform contracts BEFORE allocating or growing state.
		const basePosCheck = this.position;
		const slidingRing = cfg.slidingWindowSize + MAX_VERIFY_TOKENS;
		const attnScale = 1 / Math.sqrt(HEAD_DIM);
		const isKv35 = this.kv35Pipes !== null;
		const slideSpanInit = isKv35
			? kv35TreeAttnSpan(basePosCheck, W, cfg.slidingWindowSize, CHUNK)
			: treeVerifyAttnSpan(basePosCheck, W, cfg.slidingWindowSize, CHUNK);
		const globalSpanInit = isKv35
			? kv35TreeAttnSpan(basePosCheck, W, 0, CHUNK)
			: treeVerifyAttnSpan(basePosCheck, W, 0, CHUNK);

		if (this.position + W > this.allocatedGlobalPositions) {
			await this.ensureGlobalPositions(this.position + W);
			opts.signal?.throwIfAborted();
		}
		this.assertAlive();
		const basePos = this.position;
		if (basePos !== basePosCheck) {
			throw new Error("Concurrent position mutation during forwardVerifyTree");
		}

		const tr = this.ensureTreeVerifyResources();
		if (tr.acceptReadBuf.mapState !== "unmapped") {
			throw new Error("A previous forwardVerifyTree readback is still in flight");
		}
		const useSharedKv35Tree =
			isKv35 &&
			this.useKv35FastAttnCore &&
			tr.kv35TreePipes!.sharedCommittedPartials !== null &&
			tr.kv35TreePipes!.parallelCombine !== null;
		const useSharedF16Q8Tree =
			!isKv35 &&
			this.useKv35FastAttnCore &&
			tr.f16Q8TreePipes!.sharedCommittedPartials !== null &&
			tr.f16Q8TreePipes!.parallelCombine !== null;
		const slideCommitLen =
			basePos > 0
				? basePos - (cfg.slidingWindowSize > 0 && basePos + 1 > cfg.slidingWindowSize ? basePos + 1 - cfg.slidingWindowSize : 0)
				: 0;
		const slideSpan = useSharedKv35Tree
			? kv35TreeAttnSpan(
					basePos,
					W,
					cfg.slidingWindowSize,
					slideCommitLen > 0 ? kv35TreeSharedChunk(slideCommitLen) : CHUNK,
				)
			: useSharedF16Q8Tree
				? treeVerifyAttnSpan(
						basePos,
						W,
						cfg.slidingWindowSize,
						slideCommitLen > 0 ? treeVerifySharedChunk(slideCommitLen) : CHUNK,
					)
				: slideSpanInit;
		const globalSpan = useSharedKv35Tree
			? kv35TreeAttnSpan(basePos, W, 0, basePos > 0 ? kv35TreeSharedChunk(basePos) : CHUNK)
			: useSharedF16Q8Tree
				? treeVerifyAttnSpan(basePos, W, 0, basePos > 0 ? treeVerifySharedChunk(basePos) : CHUNK)
				: globalSpanInit;
		const wallStart = performance.now();
		this.curVerifyBgLookups = 0;
		const H = cfg.hiddenSize;
		const nQ = cfg.numAttentionHeads * cfg.headDim;
		const nKV = cfg.numKeyValueHeads * cfg.headDim;
		const nR = cfg.numAttentionHeads * cfg.dRel;
		const E = cfg.nRoutedExperts;
		const I = cfg.intermediateSize;
		const topK = cfg.numExpertsPerTok;
		const numLoop = cfg.loopEnd - cfg.loopStart;
		const maxK = MAX_VERIFY_TOKENS;
		const totalVisits = this.schedule.length;
		const needChunks = Math.max(slideSpan.totalChunks, globalSpan.totalChunks);
		const [pmBuf, plBuf, poBuf] = this.getTreeAttentionScratch(tr, needChunks);

		const preCommands = opts.preCommandBuffers ? [...opts.preCommandBuffers] : [];
		// Build all per-step tree uniforms up front (throws cleanly before any GPU write on contract violation).
		const chooseAb = dflashTreeChooseParams(W, basePos, cfg.unpaddedVocabSize, SPEC_ARGMAX_CHUNKS);
		const chooseU = this.getUniform("tree_choose", chooseAb, true);

		let kv35PrepSlideU: GPUBuffer | null = null;
		let kv35PrepGlobU: GPUBuffer | null = null;
		let kv35AttnSlideU: GPUBuffer | null = null;
		let kv35AttnGlobU: GPUBuffer | null = null;
		let kv35CommitSlideU: GPUBuffer | null = null;
		let kv35CommitGlobU: GPUBuffer | null = null;
		let kv35CommitWgX = 0;

		let f16QrSlideU: GPUBuffer | null = null;
		let f16QrGlobU: GPUBuffer | null = null;
		let f16KvPrepU: GPUBuffer | null = null;
		let f16AttnSlideU: GPUBuffer | null = null;
		let f16AttnGlobU: GPUBuffer | null = null;
		let f16CommitSlideU: GPUBuffer | null = null;
		let f16CommitGlobU: GPUBuffer | null = null;

		if (isKv35) {
			const kv35PrepSlideAb = kv35TreePrepSplitParams({
				numTokens: W,
				numHeads: cfg.numAttentionHeads,
				kvHeads: cfg.numKeyValueHeads,
				basePos,
				rInOffF32: this.rProjSlice.offset / 4,
				vInOffF32: this.vConvOutOffsetF32,
				logScaling: false,
				qkClip: cfg.qkL2ClipThreshold,
				relClip: cfg.relL2ClipThreshold,
				rmsEps: cfg.rmsNormEps,
				logAlpha: cfg.logScalingAlpha,
				logNFloor: cfg.logScalingNFloor,
			});
			const kv35PrepGlobAb = kv35TreePrepSplitParams({
				numTokens: W,
				numHeads: cfg.numAttentionHeads,
				kvHeads: cfg.numKeyValueHeads,
				basePos,
				rInOffF32: this.rProjSlice.offset / 4,
				vInOffF32: this.vConvOutOffsetF32,
				logScaling: true,
				qkClip: cfg.qkL2ClipThreshold,
				relClip: cfg.relL2ClipThreshold,
				rmsEps: cfg.rmsNormEps,
				logAlpha: cfg.logScalingAlpha,
				logNFloor: cfg.logScalingNFloor,
			});
			const kv35AttnSlideAb = kv35TreeAttnParams({
				basePos,
				numQueries: W,
				window: cfg.slidingWindowSize,
				ring: slidingRing,
				commitChunks: slideSpan.commitChunks,
				chunkSize: slideSpan.chunkSize,
				kvHeads: cfg.numKeyValueHeads,
				relExtent: cfg.slidingWindowSize,
				scale: attnScale,
				useSink: true,
				useGate: true,
			});
			const kv35AttnGlobAb = kv35TreeAttnParams({
				basePos,
				numQueries: W,
				window: 0,
				ring: 0,
				commitChunks: globalSpan.commitChunks,
				chunkSize: globalSpan.chunkSize,
				kvHeads: cfg.numKeyValueHeads,
				relExtent: cfg.relExtent,
				scale: attnScale,
				useSink: true,
				useGate: true,
			});
			const slideCommit = dflashTreeKv35CommitParams(
				W,
				cfg.numKeyValueHeads,
				basePos,
				slidingRing,
				1,
				kvPaddedPositionsKv35(slidingRing),
				W,
			);
			const globCommit = dflashTreeKv35CommitParams(
				W,
				cfg.numKeyValueHeads,
				basePos,
				0,
				1,
				kvPaddedPositionsKv35(this.allocatedGlobalPositions),
				W,
			);
			kv35CommitWgX = slideCommit.wgX;
			kv35PrepSlideU = this.getUniform("tree_kv35_prep_slide", kv35PrepSlideAb, true);
			kv35PrepGlobU = this.getUniform("tree_kv35_prep_glob", kv35PrepGlobAb, true);
			kv35AttnSlideU = this.getUniform("tree_kv35_attn_slide", kv35AttnSlideAb, true);
			kv35AttnGlobU = this.getUniform("tree_kv35_attn_glob", kv35AttnGlobAb, true);
			kv35CommitSlideU = this.getUniform("tree_kv35_commit_slide", slideCommit.uniform, true);
			kv35CommitGlobU = this.getUniform("tree_kv35_commit_glob", globCommit.uniform, true);
		} else {
			const qrSlideAb = treePrepQrParams({
				numTokens: W,
				numHeads: cfg.numAttentionHeads,
				basePos,
				logScaling: false,
				qkClip: cfg.qkL2ClipThreshold,
				relClip: cfg.relL2ClipThreshold,
				logAlpha: cfg.logScalingAlpha,
				logNFloor: cfg.logScalingNFloor,
			});
			const qrGlobAb = treePrepQrParams({
				numTokens: W,
				numHeads: cfg.numAttentionHeads,
				basePos,
				logScaling: true,
				qkClip: cfg.qkL2ClipThreshold,
				relClip: cfg.relL2ClipThreshold,
				logAlpha: cfg.logScalingAlpha,
				logNFloor: cfg.logScalingNFloor,
			});
			const attnSlideAb = treeVerifyAttnParams({
				basePos,
				numQueries: W,
				window: cfg.slidingWindowSize,
				ring: slidingRing,
				commitChunks: slideSpan.commitChunks,
				chunkSize: slideSpan.chunkSize,
				kvHeads: cfg.numKeyValueHeads,
				relExtent: cfg.slidingWindowSize,
				scale: attnScale,
				useSink: true,
				useGate: true,
			});
			const attnGlobAb = treeVerifyAttnParams({
				basePos,
				numQueries: W,
				window: 0,
				ring: 0,
				commitChunks: globalSpan.commitChunks,
				chunkSize: globalSpan.chunkSize,
				kvHeads: cfg.numKeyValueHeads,
				relExtent: cfg.relExtent,
				scale: attnScale,
				useSink: true,
				useGate: true,
			});
			const commitSlideAb = treeKvCommitPackedParams(W, cfg.numKeyValueHeads, basePos, slidingRing, slidingRing);
			const commitGlobAb = treeKvCommitPackedParams(
				W,
				cfg.numKeyValueHeads,
				basePos,
				0,
				this.allocatedGlobalPositions,
			);
			f16QrSlideU = this.getUniform("tree_qr_slide", qrSlideAb, true);
			f16QrGlobU = this.getUniform("tree_qr_glob", qrGlobAb, true);
			f16AttnSlideU = this.getUniform("tree_attn_slide", attnSlideAb, true);
			f16AttnGlobU = this.getUniform("tree_attn_glob", attnGlobAb, true);
			f16CommitSlideU = this.getUniform("tree_kv_commit_slide", commitSlideAb, true);
			f16CommitGlobU = this.getUniform("tree_kv_commit_glob", commitGlobAb, true);
		}

		let parentsBuf: GPUBuffer;
		let metaBuf: GPUBuffer;
		if (parsed.mode === "cpu") {
			this.tokStage.fill(0);
			this.tokStage.set(parsed.tokenIds);
			this.device.queue.writeBuffer(this.tokensBuf, 0, this.tokStage);
			this.device.queue.writeBuffer(tr.parentsBuf, 0, parsed.parents as Uint32Array<ArrayBuffer>);
			this.device.queue.writeBuffer(tr.metaBuf, 0, parsed.metaUniform);
			parentsBuf = tr.parentsBuf;
			metaBuf = tr.metaBuf;
		} else {
			parentsBuf = parsed.parents;
			metaBuf = parsed.meta;
		}

		// Each piece of a split step carries its own timestamp pair (see forwardVerifyBatch).
		let tsPairs = 1;
		const wantTs =
			opts.readGpuMs !== false &&
			this.hasTimestampQuery &&
			this.tsQuerySet !== null &&
			this.tsResolveBuf !== null &&
			this.tsReadBuf !== null &&
			this.tsReadBuf.mapState === "unmapped";
		const tsQuerySet = wantTs ? this.tsQuerySet : null;
		const tsResolveBuf = wantTs ? this.tsResolveBuf : null;
		const tsReadBuf = wantTs ? this.tsReadBuf : null;

		let enc = this.device.createCommandEncoder({ label: "spec_verify_tree" });
		if (parsed.mode === "gpu") {
			enc.copyBufferToBuffer(parsed.tokens, 0, this.tokensBuf, 0, W * 4);
		}

		let logitsReadBuf: GPUBuffer | null = null;
		const tapReadBufs = new Map<number, GPUBuffer>();
		let drafterCommitted = false;

		try {
			const useQ3Moe = this.moeFormat === "q3";
			const useQ25Moe = this.moeFormat === "q25";
			const useQuantMoe = useQ3Moe || useQ25Moe;
			const useKStepMoe = useQuantMoe || this.moeKernel === "kstep";
			const useFusedRouter =
				this.useFusedRouterTiles &&
				this.canMinSg8 &&
				useKStepMoe &&
				cfg.nRoutedExperts <= 128 &&
				cfg.numExpertsPerTok <= 16;
			const useParRouter = useFusedRouter && this.useParSg32Router && this.canExactSg32;
			const useKMsgDown = this.useKBatchedMsgDown && this.canExactSg32 && cfg.gateRank > 0;
			const useSplitMsgDown = useKMsgDown && this.useSplitMsgDown;
			const useSplitSmallRow = this.useFusedVerifyOps && this.useSplitSmallRowGemm && this.canExactSg32;
			const useKMsgUpMix = useKMsgDown && cfg.gateRank <= 64 && cfg.gateRank % 8 === 0;
			const useQ3M2 = useQ3Moe && this.useQ3FastTileM2;
			const useQ3G16 = useQ3Moe && !useQ3M2 && this.useQ3CoalescedG16;
			const useQ3ExactM2 = useQ3Moe && !useQ3M2 && !useQ3G16 && this.useQ3ExactTileM2;
			const useQ25M2 = useQ25Moe && this.useQ25FastTileM2;
			const useTileM2 = useQ3M2 || useQ3ExactM2 || useQ25M2;
			const useDirectQ3 = (useQ3Moe || useQ25M2) && this.useDirectQ3Moe;
			if (
				useDirectQ3 &&
				(!Number.isSafeInteger(this.q3DirectTileRows) || this.q3DirectTileRows < 1 || this.q3DirectTileRows > 65535)
			) {
				throw new RangeError(`q3DirectTileRows (${this.q3DirectTileRows}) must be an integer in [1, 65535]`);
			}
			const q3DirectRows =
				useQ3ExactM2 && this.q3DirectTileRows === Q3_DIRECT_TILE_ROWS
					? 32
					: useTileM2 && this.q3DirectTileRows === Q3_DIRECT_TILE_ROWS
						? 28
						: this.q3DirectTileRows;
			const useFusedVerify = this.useFusedVerifyOps;
			const msgPrepFused = this.useFusedMsgPrep && this.msgNormBuf !== null && useFusedVerify && useKMsgDown;
			const staticKvTreeSconv =
				this.useFusedStaticKvSconv &&
				(2 * W * nKV * 4) % this.device.limits.minStorageBufferOffsetAlignment === 0 &&
				(2 * 3 * nKV * 4) % this.device.limits.minStorageBufferOffsetAlignment === 0;
			const treePlanKey = `${W}_${this.resId(metaBuf)}_${this.resId(parentsBuf)}_${this.resId(pmBuf)}_${useFusedRouter ? 1 : 0}_${useParRouter ? 1 : 0}_${useKMsgDown ? 1 : 0}_${useSplitMsgDown ? 1 : 0}_${useSplitSmallRow ? 1 : 0}_${useKMsgUpMix ? 1 : 0}_${useTileM2 ? 1 : 0}_${useQ3ExactM2 ? 1 : 0}_${useQ3G16 ? 1 : 0}_${useDirectQ3 ? q3DirectRows : 0}_${useFusedVerify ? 1 : 0}_${msgPrepFused ? 1 : 0}_${staticKvTreeSconv ? 1 : 0}_${useSharedKv35Tree || useSharedF16Q8Tree ? 1 : 0}_${this.tapBufs.size}`;
			const cachedTreePlan = this.useBakedPlan && this.singlePass ? this.treeBakedPlans.get(treePlanKey) : undefined;

			if (cachedTreePlan) {
				this.treeBakedPlans.delete(treePlanKey);
				this.treeBakedPlans.set(treePlanKey, cachedTreePlan);
				const p1Desc: GPUComputePassDescriptor = {};
				const submitChunks = this.verifySubmitChunks;
				if (!Number.isInteger(submitChunks) || submitChunks < 1 || submitChunks > InklingSpecEngine.MAX_VERIFY_SUBMIT_CHUNKS) {
					throw new RangeError(`verifySubmitChunks (${submitChunks}) must be an integer in [1, ${InklingSpecEngine.MAX_VERIFY_SUBMIT_CHUNKS}]`);
				}
				const opsPerChunk = Math.ceil(cachedTreePlan.mainOps.length / submitChunks);
				if (tsQuerySet) p1Desc.timestampWrites = { querySet: tsQuerySet, beginningOfPassWriteIndex: 0, ...(opsPerChunk < cachedTreePlan.mainOps.length ? { endOfPassWriteIndex: 1 } : {}) };
				let p1 = enc.beginComputePass(p1Desc);
				let lastPipe: GPUComputePipeline | null = null;
				for (let i = 0; i < cachedTreePlan.mainOps.length; i++) {
					const op = cachedTreePlan.mainOps[i]!;
					if (i > 0 && i % opsPerChunk === 0) {
						// Same as forwardVerifyBatch: hand over what is encoded so far; draft commands go with the first piece.
						p1.end();
						this.device.queue.submit([...preCommands.splice(0), enc.finish()]);
						enc = this.device.createCommandEncoder({ label: "spec_verify_tree" });
						p1 = enc.beginComputePass(
							tsQuerySet
								? { timestampWrites: { querySet: tsQuerySet, beginningOfPassWriteIndex: 2 * tsPairs, ...(i + opsPerChunk < cachedTreePlan.mainOps.length ? { endOfPassWriteIndex: 2 * tsPairs + 1 } : {}) } }
								: undefined,
						);
						tsPairs++;
						lastPipe = null;
					}
					const y =
						op.kind === "direct"
							? op.dynY === "sliding"
								? slideSpan.commitChunks
								: op.dynY === "global"
									? globalSpan.commitChunks
									: op.y
							: 1;
					if (op.kind === "direct" && y === 0) continue;
					if (op.pipe !== lastPipe) {
						p1.setPipeline(op.pipe);
						lastPipe = op.pipe;
					}
					p1.setBindGroup(0, op.bg);
					if (op.kind === "direct") {
						p1.dispatchWorkgroups(op.x, y, op.z);
					} else {
						p1.dispatchWorkgroupsIndirect(op.indirectBuf, op.indirectOffset);
					}
				}
				p1.end();

				const p2Desc: GPUComputePassDescriptor = {};
				if (tsQuerySet) p2Desc.timestampWrites = { querySet: tsQuerySet, endOfPassWriteIndex: 2 * tsPairs - 1 };
				const p2 = enc.beginComputePass(p2Desc);
				lastPipe = null;
				for (let i = 0; i < cachedTreePlan.commitOps.length; i++) {
					const op = cachedTreePlan.commitOps[i]!;
					if (op.pipe !== lastPipe) {
						p2.setPipeline(op.pipe);
						lastPipe = op.pipe;
					}
					p2.setBindGroup(0, op.bg);
					if (op.kind === "direct") {
						p2.dispatchWorkgroups(op.x, op.y, op.z);
					} else {
						p2.dispatchWorkgroupsIndirect(op.indirectBuf, op.indirectOffset);
					}
				}
				p2.end();
				this.lastVerifyBgLookups = this.curVerifyBgLookups;
				this.lastVerifyPlanHit = true;
			} else {

			const buildTilesPipe =
				useQ3M2 || useQ3ExactM2
					? this.q3MoePipes!.buildTilesM2
					: useQ3Moe
						? this.q3MoePipes!.buildTiles
						: useQ25M2
							? this.q25MoePipes!.buildTilesM2
							: useQ25Moe
								? this.q25MoePipes!.buildTiles
								: useKStepMoe
									? this.kstepMoePipes!.buildTiles
									: this.moePipes!.buildTiles;
			const reduceTokensPipe = useQ3Moe
				? this.q3MoePipes!.reduceTokens
				: useQ25Moe
					? this.q25MoePipes!.reduceTokens
					: useKStepMoe
						? this.kstepMoePipes!.reduceTokens
						: this.moePipes!.reduceTokens;
			const activeNativeMoe = useQuantMoe ? null : useKStepMoe ? this.kstepMoePipes! : this.moePipes!;
			const guWgX = useQ3M2
				? q3M2GateUpWorkgroupsX(I)
				: useQ3ExactM2
					? q3M2ExactGateUpWorkgroupsX(I)
					: useQ3G16
						? q3G16GateUpWorkgroupsX(I)
						: useQ25M2
							? q25M2GateUpWorkgroupsX(I)
							: useKStepMoe
								? kstepGateUpWorkgroupsX(I)
								: groupedGateUpWorkgroupsX(I);
			const dnWgX = useQ3M2
				? q3M2DownWorkgroupsX(H)
				: useQ3ExactM2
					? q3M2ExactDownWorkgroupsX(H)
					: useQ3G16
						? q3G16DownWorkgroupsX(H)
						: useQ25M2
							? q25M2DownWorkgroupsX(H)
							: useKStepMoe
								? kstepDownWorkgroupsX(H)
								: groupedDownWorkgroupsX(H);
			const maxT =
				useQ3M2 || useQ3ExactM2
					? maxQ3M2Tiles(W, topK, E)
					: useQ25M2
						? maxQ25M2Tiles(W, topK, E)
						: useKStepMoe
							? maxKStepTiles(W, topK, E)
							: maxGroupedTiles(W, topK, E);
			const moeTag = useQ3M2
				? "q3m2"
				: useQ3ExactM2
					? "q3m2ex"
					: useQ3G16
						? "q3g16"
						: useQ3Moe
							? "q3"
							: useQ25M2
								? "q25m2"
								: useQ25Moe
									? "q25"
									: useKStepMoe
										? "kstep"
										: "grouped";

			const embedU = this.getUniform(`embed_${W}`, (() => {
				const ab = new ArrayBuffer(16);
				new Uint32Array(ab, 0, 3).set([W, H, cfg.vocabSize]);
				new Float32Array(ab, 12, 1)[0] = cfg.rmsNormEps;
				return ab;
			})());
			const rmsU = this.getUniform(`rms_${W}`, (() => {
				const ab = new ArrayBuffer(16);
				new Uint32Array(ab, 0, 3).set([W, H, 0]);
				new Float32Array(ab, 12, 1)[0] = cfg.rmsNormEps;
				return ab;
			})());
			const addHU = this.getUniform(`add_${W * H}`, new Uint32Array([W * H, 0, 0, 0]));
			const kvSconvU = this.getUniform(
				`tree_sconv_kv_${W}`,
				dflashTreeSconvParams(W, nKV, cfg.numKeyValueHeads, cfg.headDim),
			);
			const kvStaticTreeSpec = staticKvTreeSconv ? dflashTreeStaticKvSconvParams(W, nKV, this.vConvOutOffsetF32) : null;
			const kvStaticTreeU = kvStaticTreeSpec
				? this.getUniform(`tree_sconv_static_kv_${W}`, kvStaticTreeSpec.uniform)
				: null;
			const hSconvU = this.getUniform(
				`tree_sconv_h_${W}`,
				dflashTreeSconvParams(W, H, cfg.numKeyValueHeads, cfg.headDim),
			);
			if (!isKv35) {
				f16KvPrepU = this.getUniform(
					`tree_kv_prep_${W}`,
					treePrepKvStagedParams({
						numTokens: W,
						kvHeads: cfg.numKeyValueHeads,
						qkClip: cfg.qkL2ClipThreshold,
						rmsEps: cfg.rmsNormEps,
					}),
				);
			}
			const routerU = this.getUniform(`router_${W}`, (() => {
				const ab = new ArrayBuffer(16);
				new Uint32Array(ab, 0, 3).set([W, E, topK]);
				new Float32Array(ab, 12, 1)[0] = cfg.routeScale;
				return ab;
			})());
			const moePlanU = this.getUniform(
				`moe_plan_${moeTag}_${W}`,
				useKStepMoe
					? kstepPlanUniform(W, topK, E, guWgX, dnWgX)
					: toOwnedArrayBuffer(groupedPlanUniform(W, topK, E, guWgX, dnWgX)),
			);
			const fusedRouterTileU = useFusedRouter
				? this.getUniform(`fused_rt_${W}_${E}_${topK}_${guWgX}_${dnWgX}`, (() => {
						const ab = new ArrayBuffer(32);
						new Uint32Array(ab, 0, 8).set([W, E, topK, 0, guWgX, dnWgX, 0, 0]);
						new Float32Array(ab, 12, 1)[0] = cfg.routeScale;
						return ab;
					})())
				: null;
			const routerTileM: 2 | 8 = useTileM2 ? 2 : 8;
			const routerKey = `${W}_${routerTileM}`;
			const fusedRouterTilePipe = useFusedRouter
				? useParRouter
					? (() => {
							let fp = this.parSg32RouterPipes.get(routerKey);
							if (!fp) {
								fp = this.device.createComputePipeline({
									label: `spec_fused_router_par_sg32_k${W}_m${routerTileM}`,
									layout: "auto",
									compute: {
										module: this.device.createShaderModule({ code: specRouterTopKAndBuildTilesParSg32WGSL(W, routerTileM) }),
										entryPoint: "main",
									},
								});
								this.parSg32RouterPipes.set(routerKey, fp);
							}
							return fp;
						})()
					: (() => {
							let fp = this.fusedRouterTilePipes.get(routerKey);
							if (!fp) {
								fp = this.device.createComputePipeline({
									label: `spec_fused_router_tiles_k${W}_m${routerTileM}`,
									layout: "auto",
									compute: {
										module: this.device.createShaderModule({ code: specRouterTopKAndBuildTilesWGSL(W, routerTileM) }),
										entryPoint: "main",
									},
								});
								this.fusedRouterTilePipes.set(routerKey, fp);
							}
							return fp;
						})()
				: null;
			const msgDownActivePipe = useKMsgDown
				? (() => {
						const pipes = useSplitMsgDown
							? (msgPrepFused ? this.msgDownSplit8Pipes : this.msgDownK8Pipes)
							: (msgPrepFused ? this.msgDownSplitPipes : this.msgDownKPipes);
						let mp = pipes.get(W);
						if (!mp) {
							mp = this.device.createComputePipeline({
								label: `spec_msg_down${useSplitMsgDown ? "_s8" : ""}_k${W}`,
								layout: "auto",
								compute: { module: this.device.createShaderModule({ code: specMsgDownWGSL(W, msgPrepFused, useSplitMsgDown ? 8 : 1) }), entryPoint: "main" },
							});
							pipes.set(W, mp);
						}
						return mp;
					})()
				: this.msgDownPipe;
			const msgUpMixActivePipe = useKMsgUpMix
				? (() => {
						let mp = this.msgUpMixKPipes.get(W > 1 ? -W : W);
						if (!mp) {
							mp = this.device.createComputePipeline({
								label: `spec_msg_up_mix_k${W}`,
								layout: "auto",
								compute: { module: this.device.createShaderModule({ code: specMsgUpMixWGSL(W, W > 1) }), entryPoint: "main" },
							});
							this.msgUpMixKPipes.set(W > 1 ? -W : W, mp);
						}
						return mp;
					})()
				: this.msgUpMixPipe;
			const q3GuU = useQ3Moe ? this.getUniform(`q3_gu_${moeTag}_${W}`, q3KStepDims(I, H, topK, maxT)) : null;
			const q3DnU = useQ3Moe ? this.getUniform(`q3_dn_${moeTag}_${W}`, q3KStepDims(H, I, topK, maxT)) : null;
			const q25GuU = useQ25Moe ? this.getUniform(`q25_gu_${moeTag}_${W}`, q25KStepDims(I, H, topK, maxT)) : null;
			const q25DnU = useQ25Moe ? this.getUniform(`q25_dn_${moeTag}_${W}`, q25KStepDims(H, I, topK, maxT)) : null;
			const nvGuU = useQuantMoe
				? null
				: this.getUniform(
						`${moeTag}_nv_gu_${W}`,
						useKStepMoe ? kstepMoeDims("nvfp4", I, H, topK, maxT) : groupedMoeDims("nvfp4", I, H, topK, maxT),
					);
			const nvDnU = useQuantMoe
				? null
				: this.getUniform(
						`${moeTag}_nv_dn_${W}`,
						useKStepMoe ? kstepMoeDims("nvfp4", H, I, topK, maxT) : groupedMoeDims("nvfp4", H, I, topK, maxT),
					);
			const mxGuU = useQuantMoe
				? null
				: this.getUniform(
						`${moeTag}_mx_gu_${W}`,
						useKStepMoe ? kstepMoeDims("mxfp8", I, H, topK, maxT) : groupedMoeDims("mxfp8", I, H, topK, maxT),
					);
			const mxDnU = useQuantMoe
				? null
				: this.getUniform(
						`${moeTag}_mx_dn_${W}`,
						useKStepMoe ? kstepMoeDims("mxfp8", H, I, topK, maxT) : groupedMoeDims("mxfp8", H, I, topK, maxT),
					);
			const moeRedU = this.getUniform(`moe_red_${W}`, reduceTokensUniform(W, H, topK, false));
			const gemmU = (rows: number, cols: number, softcap = 0) =>
				this.getUniform(`gemm_${rows}_${cols}_${W}_${softcap}`, (() => {
					const ab = new ArrayBuffer(16);
					new Uint32Array(ab, 0, 3).set([rows, cols, W]);
					new Float32Array(ab, 12, 1)[0] = softcap;
					return ab;
				})());

			const gemmPipe = (() => {
				let gp = this.bf16GemmPipes.get(W);
				if (!gp) {
					gp = this.device.createComputePipeline({
						label: `spec_bf16_gemm_k${W}`,
						layout: "auto",
						compute: { module: this.rowModule(specBf16GemmWGSL(W)), entryPoint: "main" },
					});
					this.bf16GemmPipes.set(W, gp);
				}
				return gp;
			})();
			const smallBf16GemmPipe = useFusedVerify
				? (() => {
						const pipes = useSplitSmallRow ? this.bf16SmallRowSplitGemmPipes : this.bf16SmallRowGemmPipes;
						let gp = pipes.get(W);
						if (!gp) {
							gp = this.device.createComputePipeline({
								label: `spec_bf16_smallrow${useSplitSmallRow ? "_s4" : ""}_gemm_k${W}`,
								layout: "auto",
								compute: { module: this.rowModule(specBf16SmallRowGemmWGSL(W, useSplitSmallRow ? 4 : 1)), entryPoint: "main" },
							});
							pipes.set(W, gp);
						}
						return gp;
					})()
				: null;
			const quantPipe =
				this.denseFormat !== "bf16"
					? (() => {
							const pk = `${this.denseFormat}_${W}`;
							let qp = this.quantGemmPipes.get(pk);
							if (!qp) {
								const code =
									this.denseFormat === "q8"
										? specQ8GemmWGSL(W)
										: this.denseFormat === "q6"
											? specQ6GemmWGSL(W)
											: specQ4GemmWGSL(W);
								qp = this.device.createComputePipeline({
									label: `spec_${this.denseFormat}_gemm_k${W}`,
									layout: "auto",
									compute: { module: this.rowModule(code), entryPoint: "main" },
								});
								this.quantGemmPipes.set(pk, qp);
							}
							return qp;
						})()
					: null;
			const useQ4Sg2 = useFusedVerify && this.denseFormat === "q4";
			const quantPipeQ4Sg2 = useQ4Sg2
				? (() => {
						const pk = `q4_sg2_${W}`;
						let qp = this.quantGemmPipes.get(pk);
						if (!qp) {
							qp = this.device.createComputePipeline({
								label: `spec_q4_sg2_gemm_k${W}`,
								layout: "auto",
								compute: { module: this.rowModule(specQ4GemmWGSL(W, 2)), entryPoint: "main" },
							});
							this.quantGemmPipes.set(pk, qp);
						}
						return qp;
					})()
				: null;
			const useFusedAttnQ4Sg2 =
				useQ4Sg2 &&
				this.fuseAttnProjections &&
				computeFusedSpecAttnLayout(cfg, false).totalRows / 4 <= this.device.limits.maxComputeWorkgroupsPerDimension;
			const fusedAttnPipe =
				this.fuseAttnProjections && this.denseFormat !== "bf16"
					? (() => {
							const wgSg: 2 | 4 = useFusedAttnQ4Sg2 ? 2 : 4;
							const pk = wgSg === 2 ? `${this.denseFormat}_sg2_${W}` : `${this.denseFormat}_${W}`;
							let fp = this.fusedAttnGemmPipes.get(pk);
							if (!fp) {
								fp = this.device.createComputePipeline({
									label: `spec_${this.denseFormat}_fused_attn_gemm_sg${wgSg}_k${W}`,
									layout: "auto",
									compute: {
										module: this.rowModule(specFusedAttnGemmWGSL(this.denseFormat, W, wgSg)),
										entryPoint: "main",
									},
								});
								this.fusedAttnGemmPipes.set(pk, fp);
							}
							return fp;
						})()
					: null;

			const recordTreePlan =
				this.useBakedPlan && this.singlePass && slideSpan.commitChunks > 0 && globalSpan.commitChunks > 0;
			const recMainOps: BakedDispatchOp[] = [];
			const recCommitOps: BakedDispatchOp[] = [];
			let pendingDynY: "sliding" | "global" | undefined;
			const wrapTreePass = (real: GPUComputePassEncoder, ops: BakedDispatchOp[]): GPUComputePassEncoder => {
				let curPipe: GPUComputePipeline | null = null;
				let curBg: GPUBindGroup | null = null;
				return {
					setPipeline(pipe: GPUComputePipeline) {
						curPipe = pipe;
						real.setPipeline(pipe);
					},
					setBindGroup(index: GPUIndex32, bg: GPUBindGroup | null) {
						if (index === 0 && bg) curBg = bg;
						real.setBindGroup(index, bg);
					},
					dispatchWorkgroups(x: GPUSize32, y = 1, z = 1) {
						ops.push({ kind: "direct", pipe: curPipe!, bg: curBg!, x, y, z, dynY: pendingDynY });
						pendingDynY = undefined;
						real.dispatchWorkgroups(x, y, z);
					},
					dispatchWorkgroupsIndirect(indirectBuf: GPUBuffer, indirectOffset: GPUSize64) {
						ops.push({ kind: "indirect", pipe: curPipe!, bg: curBg!, indirectBuf, indirectOffset });
						real.dispatchWorkgroupsIndirect(indirectBuf, indirectOffset);
					},
					end() {
						real.end();
					},
				} as unknown as GPUComputePassEncoder;
			};

			let activePass: GPUComputePassEncoder | null = null;
			const ensurePass = (tsStart = false): GPUComputePassEncoder => {
				if (!activePass) {
					const desc: GPUComputePassDescriptor = {};
					if (tsQuerySet && tsStart) {
						desc.timestampWrites = { querySet: tsQuerySet, beginningOfPassWriteIndex: 0 };
					}
					const raw = enc.beginComputePass(desc);
					activePass = recordTreePlan ? wrapTreePass(raw, recMainOps) : raw;
				}
				return activePass;
			};
			const endPass = () => {
				if (activePass) {
					activePass.end();
					activePass = null;
				}
			};
			const copyF32 = (src: GPUBuffer, srcF32Off: number, dst: GPUBuffer, dstF32Off: number, count: number) => {
				const pass = ensurePass();
				const cu = this.getUniform(`cp_${count}_${srcF32Off}_${dstF32Off}`, new Uint32Array([count, srcF32Off, dstF32Off, 0]));
				pass.setPipeline(this.copyPipe);
				pass.setBindGroup(0, this.bg(this.copyPipe, [[0, cu], [1, src], [2, dst]]));
				pass.dispatchWorkgroups(Math.ceil(count / 64));
			};
			const copyWH = (src: GPUBuffer, srcByteOff: number, dst: GPUBuffer, dstByteOff: number) => {
				copyF32(src, srcByteOff >> 2, dst, dstByteOff >> 2, W * H);
			};
			const runGemm = (
				pass: GPUComputePassEncoder,
				w: BufferSlice,
				x: GPUBuffer | BufferSlice,
				y: GPUBuffer | BufferSlice,
				rows: number,
				cols: number,
				softcap = 0,
			) => {
				if (quantPipe) {
					const qw = this.quantWeights.get(w);
					if (qw) {
						const sg2Wgs = Math.ceil(rows / 4);
						if (quantPipeQ4Sg2 && sg2Wgs <= 65535) {
							pass.setPipeline(quantPipeQ4Sg2);
							pass.setBindGroup(0, this.bg(quantPipeQ4Sg2, [[0, gemmU(rows, cols, softcap)], [1, qw.data], [2, qw.meta], [3, x], [4, y]]));
							pass.dispatchWorkgroups(sg2Wgs);
							return;
						}
						pass.setPipeline(quantPipe);
						const entries: [number, GPUBuffer | BufferSlice][] =
							this.denseFormat === "q6"
								? [[0, gemmU(rows, cols, softcap)], [1, qw.data], [2, qw.hi2!], [3, qw.meta], [4, x], [5, y]]
								: [[0, gemmU(rows, cols, softcap)], [1, qw.data], [2, qw.meta], [3, x], [4, y]];
						pass.setBindGroup(0, this.bg(quantPipe, entries));
						pass.dispatchWorkgroups(Math.ceil(rows / 8));
						return;
					}
				}
				if (smallBf16GemmPipe && rows <= 256) {
					pass.setPipeline(smallBf16GemmPipe);
					pass.setBindGroup(0, this.bg(smallBf16GemmPipe, [[0, gemmU(rows, cols, softcap)], [1, w], [2, x], [3, y]]));
					pass.dispatchWorkgroups(rows);
					return;
				}
				pass.setPipeline(gemmPipe);
				pass.setBindGroup(0, this.bg(gemmPipe, [[0, gemmU(rows, cols, softcap)], [1, w], [2, x], [3, y]]));
				pass.dispatchWorkgroups(Math.ceil(rows / 8));
			};

			// Step 0: Batched Embed Gather + embed_norm -> xCurBuf[W, H]
			{
				const pass = ensurePass(true);
				pass.setPipeline(this.embedNormPipe);
				pass.setBindGroup(
					0,
					this.bg(this.embedNormPipe, [
						[0, embedU],
						[1, this.tokensBuf],
						[2, this.embedWeight],
						[3, this.embedNormBf16],
						[4, this.xCurBuf],
					]),
				);
				pass.dispatchWorkgroups(W);
			}

			const blockBytes = maxK * H * 4;
			const bf16Down = this.messageGateDownPolicy === "stored_bf16" ? 1 : 0;
			let numBlocks = 0;
			let numPreBlocks = 0;
			let prevPassIdx = 0;

			for (const step of this.schedule) {
				if (step.visit === cfg.loopStart) {
					copyWH(this.xCurBuf, 0, this.preXBuf, 0);
					numPreBlocks = numBlocks;
				}
				if (step.passIdx > prevPassIdx) {
					const prevBlockCount = numBlocks - (numPreBlocks + 1);
					if (prevBlockCount > 0) {
						copyF32(
							this.blocksPoolBuf,
							((numPreBlocks + 1) * blockBytes) >> 2,
							this.prevStatesBuf,
							0,
							(prevBlockCount * blockBytes) >> 2,
						);
					}
					copyWH(this.xCurBuf, 0, this.prevStatesBuf, prevBlockCount * blockBytes);
					const prevS = prevBlockCount + 1;
					const cpU = this.getUniform(`cp_${W}_${prevS}`, (() => {
						const ab = new ArrayBuffer(32);
						new Uint32Array(ab, 0, 7).set([W, maxK, prevS, numLoop * 4, H, 0, 0]);
						new Float32Array(ab, 28, 1)[0] = cfg.rmsNormEps;
						return ab;
					})());
					const pass = ensurePass();
					pass.setPipeline(this.crossPassPipe);
					pass.setBindGroup(
						0,
						this.bg(this.crossPassPipe, [
							[0, cpU],
							[1, this.prevStatesBuf],
							[2, this.messageQueriesBuf],
							[3, this.allMessagesBuf],
						]),
					);
					pass.dispatchWorkgroups(numLoop * 4, W);
					if (msgPrepFused) {
						const mnU = this.getUniform(`mn_${W}_${bf16Down}`, (() => {
							const ab = new ArrayBuffer(48);
							new Uint32Array(ab, 0, 8).set([W, maxK, numLoop * 4, H, cfg.gateRank, 0, numLoop * 4 * H, bf16Down * 4]);
							new Float32Array(ab, 32, 1)[0] = cfg.rmsNormEps;
							return ab;
						})());
						pass.setPipeline(this.msgNormPipe!);
						pass.setBindGroup(0, this.bg(this.msgNormPipe!, [[0, mnU], [1, this.allMessagesBuf], [2, this.msgNormBuf!]]));
						pass.dispatchWorkgroups(numLoop * 4, W);
					}
					copyWH(this.preXBuf, 0, this.xCurBuf, 0);
					numBlocks = numPreBlocks;
					prevPassIdx = step.passIdx;
				}

				if (this.tapBufs.has(step.visit)) {
					copyWH(this.xCurBuf, 0, this.tapBufs.get(step.visit)!, 0);
				}

				const lw = this.layers[step.layerIdx]!;
				const vc = this.visitCaches[step.cacheIdx]!;
				const isMsgPass = step.loopOffset >= 0;

				// 1. Attention Input (AttnRes + optional MessageGate + RMSNorm)
				if (lw.attnQuery === null) {
					const pass = ensurePass();
					pass.setPipeline(this.rmsNormBf16Pipe);
					pass.setBindGroup(
						0,
						this.bg(this.rmsNormBf16Pipe, [
							[0, rmsU],
							[1, this.xCurBuf],
							[2, lw.attnNormBf16!],
							[3, this.qkvNormedBuf],
						]),
					);
					pass.dispatchWorkgroups(W);
				} else {
					if (!useFusedVerify) copyWH(this.xCurBuf, 0, this.blocksPoolBuf, numBlocks * blockBytes);
					const S = numBlocks + 1;
					const Q = lw.isSliding ? 1 : 3;
					const arU = this.getUniform(`ar_${W}_${S}_${Q}_${isMsgPass ? 0 : 1}_${bf16Down}`, (() => {
						const ab = new ArrayBuffer(32);
						new Uint32Array(ab, 0, 7).set([W, maxK, S, Q, H, isMsgPass ? 0 : 1, bf16Down]);
						new Float32Array(ab, 28, 1)[0] = cfg.rmsNormEps;
						return ab;
					})());
					const pass = ensurePass();
					if (useFusedVerify) {
						const arPipe = isMsgPass && msgPrepFused ? this.attnResHNormPipe! : this.attnResCurPipe;
						pass.setPipeline(arPipe);
						pass.setBindGroup(
							0,
							this.bg(arPipe, [
								[0, arU],
								[1, this.blocksPoolBuf],
								[2, this.xCurBuf],
								[3, lw.attnQuery!],
								[4, isMsgPass ? (msgPrepFused ? this.msgHmBuf : this.dummyNormBuf) : lw.attnNormF32Buf],
								[5, isMsgPass ? this.qkvMixedBuf : this.qkvNormedBuf],
							]),
						);
					} else {
						pass.setPipeline(this.attnResPipe);
						pass.setBindGroup(
							0,
							this.bg(this.attnResPipe, [
								[0, arU],
								[1, this.blocksPoolBuf],
								[2, lw.attnQuery!],
								[3, isMsgPass ? this.dummyNormBuf : lw.attnNormF32Buf],
								[4, isMsgPass ? this.qkvMixedBuf : this.qkvNormedBuf],
							]),
						);
					}
					pass.dispatchWorkgroups(Q, W);

					if (isMsgPass) {
						const flags =
							(lw.isSliding ? 1 : 0) |
							(lw.isSliding ? 2 : 0) |
							(this.messageGateDownPolicy === "stored_bf16" ? 4 : 0);
						const mgU = this.getUniform(`mg3_${W}_${step.loopOffset}_${flags}`, (() => {
							const ab = new ArrayBuffer(48);
							new Uint32Array(ab, 0, 8).set([W, maxK, 3, H, cfg.gateRank, step.loopOffset * 4 * H, numLoop * 4 * H, flags]);
							new Float32Array(ab, 32, 1)[0] = cfg.rmsNormEps;
							return ab;
						})());
						const hChunks = Math.ceil(H / 128);
						const rGroups = Math.ceil(cfg.gateRank / 4);
						if (!msgPrepFused) {
							pass.setPipeline(this.msgPrepPipe);
							pass.setBindGroup(0, this.bg(this.msgPrepPipe, [[0, mgU], [1, this.qkvMixedBuf], [2, this.allMessagesBuf], [3, this.msgHmBuf]]));
							pass.dispatchWorkgroups(6, W);
						}
						pass.setPipeline(msgDownActivePipe);
						pass.setBindGroup(
							0,
							this.bg(msgDownActivePipe, [
								[0, mgU],
								[1, this.msgHmBuf],
								[2, lw.ctrl3DownBuf!],
								[3, this.msgZBuf],
								...(msgPrepFused ? [[4, this.msgNormBuf!] as [number, GPUBuffer]] : []),
							]),
						);
						pass.dispatchWorkgroups(useSplitMsgDown ? cfg.gateRank : rGroups, 3, useKMsgDown ? 1 : W);
						pass.setPipeline(msgUpMixActivePipe);
						pass.setBindGroup(
							0,
							this.bg(msgUpMixActivePipe, [
								[0, mgU],
								[1, this.msgZBuf],
								[2, this.qkvMixedBuf],
								[3, this.allMessagesBuf],
								[4, lw.ctrl3ForgetBuf!],
								[5, lw.ctrl3GainBuf!],
								[6, this.qkvNormedBuf],
								[7, this.msgPartialsBuf],
							]),
						);
						pass.dispatchWorkgroups(hChunks, 3, useKMsgUpMix ? 1 : W);
						pass.setPipeline(this.msgPostNormPipe);
						pass.setBindGroup(0, this.bg(this.msgPostNormPipe, [[0, mgU], [1, this.msgPartialsBuf], [2, lw.qkvNormBf16Buf!], [3, this.qkvNormedBuf]]));
						pass.dispatchWorkgroups(hChunks, 3, W);
					}
				}

				// 2. Attention Projections + Tree KV Short-Conv + Ring-Safe Staged Tree Attention + wo_ud + Tree Attn SConv
				const use3In = !lw.isSliding || isMsgPass;
				const qInSlice: BufferSlice = { buffer: this.qkvNormedBuf, offset: 0, size: W * H * 4 };
				const kInSlice: BufferSlice = { buffer: this.qkvNormedBuf, offset: use3In ? blockBytes : 0, size: W * H * 4 };
				const vInSlice: BufferSlice = { buffer: this.qkvNormedBuf, offset: use3In ? 2 * blockBytes : 0, size: W * H * 4 };

				const kConvIdx = step.cacheIdx * 2;
				const vConvIdx = kConvIdx + 1;
				const kvStageBytes = W * nKV * 4;
				const kvStateBytes = 3 * nKV * 4;
				const kStageSlice: BufferSlice = { buffer: this.kvConvStageBuf, offset: kConvIdx * kvStageBytes, size: kvStageBytes };
				const vStageSlice: BufferSlice = { buffer: this.kvConvStageBuf, offset: vConvIdx * kvStageBytes, size: kvStageBytes };
				const kStateSlice: BufferSlice = { buffer: this.kvConvStateBuf, offset: kConvIdx * kvStateBytes, size: kvStateBytes };
				const vStateSlice: BufferSlice = { buffer: this.kvConvStateBuf, offset: vConvIdx * kvStateBytes, size: kvStateBytes };

				const aConvIdx = step.cacheIdx * 2;
				const mConvIdx = aConvIdx + 1;
				const hStageBytes = W * H * 4;
				const hStateBytes = 3 * H * 4;
				const aStageSlice: BufferSlice = { buffer: this.hConvStageBuf, offset: aConvIdx * hStageBytes, size: hStageBytes };
				const mStageSlice: BufferSlice = { buffer: this.hConvStageBuf, offset: mConvIdx * hStageBytes, size: hStageBytes };
				const aStateSlice: BufferSlice = { buffer: this.hConvStateBuf, offset: aConvIdx * hStateBytes, size: hStateBytes };
				const mStateSlice: BufferSlice = { buffer: this.hConvStateBuf, offset: mConvIdx * hStateBytes, size: hStateBytes };

				const stagedASlice: BufferSlice = {
					buffer: tr.kvStageA,
					offset: step.cacheIdx * tr.stageStrideA,
					size: tr.stageSliceSizeA,
				};
				const stagedBSlice: BufferSlice = {
					buffer: tr.kvStageB,
					offset: step.cacheIdx * tr.stageStrideB,
					size: tr.stageSliceSizeB,
				};
				const visitSpan = step.isSliding ? slideSpan : globalSpan;

				{
					const pass = ensurePass();
					const fusedAttn = fusedAttnPipe ? this.fusedAttnWeights.get(lw) : undefined;
					if (fusedAttn && fusedAttnPipe) {
						const ly = fusedAttn.layout;
						const cols4 = H >> 2;
						const xSlot1Off = use3In ? maxK * cols4 : 0;
						const xSlot2Off = use3In ? 2 * maxK * cols4 : 0;
						const kStageOffF32 = kConvIdx * W * nKV;
						const vStageOffF32 = vConvIdx * W * nKV;
						const [qOff, gateOff, rOff, sinkOff, kDynOff, vDynOff] = this.qgrsOutOffsetsF32;
						const faU = this.getUniform(
							`fa_${W}_${step.cacheIdx}_${lw.isSliding ? 1 : 0}_${use3In ? 1 : 0}`,
							new Uint32Array([
								ly.totalRows, H, xSlot1Off, xSlot2Off,
								ly.starts[0], ly.starts[1], ly.starts[2], ly.starts[3],
								ly.starts[4], ly.starts[5], ly.starts[6], ly.starts[7],
								ly.rows[0], ly.rows[1], ly.rows[2], ly.rows[3],
								ly.rows[4], ly.rows[5], ly.rows[6], ly.rows[7],
								kStageOffF32, vStageOffF32, qOff, gateOff, rOff, sinkOff, kDynOff, vDynOff,
							]),
						);
						pass.setPipeline(fusedAttnPipe);
						const entries: [number, GPUBuffer | BufferSlice][] =
							this.denseFormat === "q6"
								? [[0, faU], [1, fusedAttn.data], [2, fusedAttn.hi2!], [3, fusedAttn.meta], [4, this.qkvNormedBuf], [5, this.kvConvStageBuf], [6, this.fusedQgrsOutBuf]]
								: [[0, faU], [1, fusedAttn.data], [2, fusedAttn.meta], [3, this.qkvNormedBuf], [4, this.kvConvStageBuf], [5, this.fusedQgrsOutBuf]];
						pass.setBindGroup(0, this.bg(fusedAttnPipe, entries));
						pass.dispatchWorkgroups(useFusedAttnQ4Sg2 ? (ly.totalRows >> 2) : (ly.totalRows >> 3));
					} else {
						runGemm(pass, lw.wq, qInSlice, this.qProjSlice, nQ, H);
						runGemm(pass, lw.wGate, qInSlice, this.gateProjSlice, nQ, H);
						runGemm(pass, lw.wr, qInSlice, this.rProjSlice, nR, H);
						runGemm(pass, lw.wSink, qInSlice, this.sinkProjSlice, cfg.numAttentionHeads, H);
						runGemm(pass, lw.wk, kInSlice, kStageSlice, nKV, H);
						runGemm(pass, lw.wv, vInSlice, vStageSlice, nKV, H);
					}

					// Tree KV short-conv using packed Meta[9] ancestor taps
					if (lw.isSliding && staticKvTreeSconv) {
						pass.setPipeline(tr.treePipes.sconvStaticKvFwd);
						pass.setBindGroup(
							0,
							this.bg(tr.treePipes.sconvStaticKvFwd, [
								[0, kvStaticTreeU!],
								[1, { ...kStageSlice, size: 2 * kvStageBytes }],
								[2, lw.kSconvStaticW!],
								[3, { ...kStateSlice, size: 2 * kvStateBytes }],
								[4, metaBuf],
								[5, this.kvConvOutBuf],
								[6, lw.vSconvStaticW!],
							]),
						);
						pass.dispatchWorkgroups(kvStaticTreeSpec!.wgX, kvStaticTreeSpec!.wgY, kvStaticTreeSpec!.wgZ);
					} else if (lw.isSliding) {
						pass.setPipeline(tr.treePipes.sconvStaticFwd);
						pass.setBindGroup(0, this.bg(tr.treePipes.sconvStaticFwd, [[0, kvSconvU], [1, kStageSlice], [2, lw.kSconvStaticW!], [3, kStateSlice], [4, metaBuf], [5, this.kConvOutBuf]]));
						pass.dispatchWorkgroups(Math.ceil(nKV / 64), W);
						pass.setBindGroup(0, this.bg(tr.treePipes.sconvStaticFwd, [[0, kvSconvU], [1, vStageSlice], [2, lw.vSconvStaticW!], [3, vStateSlice], [4, metaBuf], [5, this.vConvOutBuf]]));
						pass.dispatchWorkgroups(Math.ceil(nKV / 64), W);
					} else {
						if (!fusedAttn) {
							runGemm(pass, lw.kDynProj!, kInSlice, this.kDynWSlice, cfg.numKeyValueHeads * cfg.sconvKernelSize, H);
							runGemm(pass, lw.vDynProj!, vInSlice, this.vDynWSlice, cfg.numKeyValueHeads * cfg.sconvKernelSize, H);
						}
						pass.setPipeline(tr.treePipes.sconvDynamicFwd);
						pass.setBindGroup(0, this.bg(tr.treePipes.sconvDynamicFwd, [[0, kvSconvU], [1, kStageSlice], [2, lw.kDynStaticW!], [3, this.kDynWSlice], [4, kStateSlice], [5, metaBuf], [6, this.kConvOutBuf]]));
						pass.dispatchWorkgroups(Math.ceil(nKV / 64), W);
						pass.setBindGroup(0, this.bg(tr.treePipes.sconvDynamicFwd, [[0, kvSconvU], [1, vStageSlice], [2, lw.vDynStaticW!], [3, this.vDynWSlice], [4, vStateSlice], [5, metaBuf], [6, this.vConvOutBuf]]));
						pass.dispatchWorkgroups(Math.ceil(nKV / 64), W);
					}

					// Tree Attention Core (staged K/V + committed history + ancestor-masked staged partial + combine)
					if (isKv35) {
						const pipes = tr.kv35TreePipes!;
						const prepU = step.isSliding ? kv35PrepSlideU! : kv35PrepGlobU!;
						const attnU = step.isSliding ? kv35AttnSlideU! : kv35AttnGlobU!;

						pass.setPipeline(pipes.prepSplit);
						pass.setBindGroup(
							0,
							this.bg(pipes.prepSplit, [
								[0, prepU],
								[1, this.fusedQgrsOutBuf],
								[2, this.kvConvOutBuf],
								[3, lw.prepScalesF32Buf!],
								[4, this.qPrepBuf],
								[5, this.rPrepBuf],
								[6, stagedASlice],
								[7, stagedBSlice],
								[8, metaBuf],
							]),
						);
						pass.dispatchWorkgroups(2 * cfg.numAttentionHeads + cfg.numKeyValueHeads, W);

						if (visitSpan.commitChunks > 0) {
							const committedPipe = useSharedKv35Tree
								? pipes.sharedCommittedPartials![W - 1]!
								: pipes.committedPartial;
							pass.setPipeline(committedPipe);
							pass.setBindGroup(
								0,
								this.bg(committedPipe, [
									[0, attnU],
									[1, this.qPrepBuf],
									[2, vc.slotA],
									[3, vc.slotB],
									[4, pmBuf],
									[5, plBuf],
									[6, poBuf],
									[7, this.rPrepBuf],
									[8, lw.relTableF32Buf],
									[9, metaBuf],
								]),
							);
							pendingDynY = step.isSliding ? "sliding" : "global";
							pass.dispatchWorkgroups(cfg.numKeyValueHeads, visitSpan.commitChunks, useSharedKv35Tree ? 1 : W);
						}

						pass.setPipeline(pipes.stagedPartial);
						pass.setBindGroup(
							0,
							this.bg(pipes.stagedPartial, [
								[0, attnU],
								[1, this.qPrepBuf],
								[2, stagedASlice],
								[3, stagedBSlice],
								[4, pmBuf],
								[5, plBuf],
								[6, poBuf],
								[7, this.rPrepBuf],
								[8, lw.relTableF32Buf],
								[9, metaBuf],
							]),
						);
						pass.dispatchWorkgroups(cfg.numAttentionHeads, W);

						const combinePipe = useSharedKv35Tree ? pipes.parallelCombine! : pipes.combine;
						pass.setPipeline(combinePipe);
						pass.setBindGroup(
							0,
							this.bg(combinePipe, [
								[0, attnU],
								[1, pmBuf],
								[2, plBuf],
								[3, poBuf],
								[4, this.attnOutBuf],
								[5, this.sinkProjSlice],
								[6, this.gateProjSlice],
								[7, metaBuf],
							]),
						);
						pass.dispatchWorkgroups(cfg.numAttentionHeads, W);
					} else {
						const pipes = tr.f16Q8TreePipes!;
						const qrU = step.isSliding ? f16QrSlideU! : f16QrGlobU!;
						const attnU = step.isSliding ? f16AttnSlideU! : f16AttnGlobU!;

						pass.setPipeline(pipes.prepQr);
						pass.setBindGroup(
							0,
							this.bg(pipes.prepQr, [
								[0, qrU],
								[1, this.qProjSlice],
								[2, this.rProjSlice],
								[3, lw.qScaleF32Buf],
								[4, lw.relScaleF32Buf],
								[5, this.qPrepBuf],
								[6, this.rPrepBuf],
								[7, metaBuf],
							]),
						);
						pass.dispatchWorkgroups(cfg.numAttentionHeads, W);

						pass.setPipeline(pipes.prepKvStaged);
						pass.setBindGroup(
							0,
							this.bg(pipes.prepKvStaged, [
								[0, f16KvPrepU!],
								[1, this.kConvOutBuf],
								[2, this.vConvOutBuf],
								[3, stagedASlice],
								[4, stagedBSlice],
								[5, metaBuf],
							]),
						);
						pass.dispatchWorkgroups(cfg.numKeyValueHeads, W);

						if (visitSpan.commitChunks > 0) {
							const committedPipe = useSharedF16Q8Tree
								? pipes.sharedCommittedPartials![W - 1]!
								: pipes.committedPartial;
							pass.setPipeline(committedPipe);
							pass.setBindGroup(
								0,
								this.bg(committedPipe, [
									[0, attnU],
									[1, this.qPrepBuf],
									[2, vc.slotA],
									[3, vc.slotB],
									[4, pmBuf],
									[5, plBuf],
									[6, poBuf],
									[7, this.rPrepBuf],
									[8, lw.relTableF32Buf],
									[9, metaBuf],
								]),
							);
							pendingDynY = step.isSliding ? "sliding" : "global";
							pass.dispatchWorkgroups(
								cfg.numKeyValueHeads,
								visitSpan.commitChunks,
								useSharedF16Q8Tree ? 1 : Math.ceil(W / 2),
							);
						}

						pass.setPipeline(pipes.stagedPartial);
						pass.setBindGroup(
							0,
							this.bg(pipes.stagedPartial, [
								[0, attnU],
								[1, this.qPrepBuf],
								[2, stagedASlice],
								[3, stagedBSlice],
								[4, pmBuf],
								[5, plBuf],
								[6, poBuf],
								[7, this.rPrepBuf],
								[8, lw.relTableF32Buf],
								[9, metaBuf],
							]),
						);
						pass.dispatchWorkgroups(cfg.numAttentionHeads, W);

						const combinePipe = useSharedF16Q8Tree ? pipes.parallelCombine! : this.verifyCombinePipe!;
						pass.setPipeline(combinePipe);
						pass.setBindGroup(
							0,
							this.bg(combinePipe, [
								[0, attnU],
								[1, pmBuf],
								[2, plBuf],
								[3, poBuf],
								[4, this.attnOutBuf],
								[5, this.sinkProjSlice],
								[6, this.gateProjSlice],
							]),
						);
						pass.dispatchWorkgroups(cfg.numAttentionHeads, W);
					}

					// wo_ud -> Tree attn_sconv
					runGemm(pass, lw.wo, this.attnOutBuf, aStageSlice, H, nQ);
					if (useFusedVerify && !step.isBoundary) {
						pass.setPipeline(tr.treePipes.sconvStaticFwdAdd);
						pass.setBindGroup(
							0,
							this.bg(tr.treePipes.sconvStaticFwdAdd, [
								[0, hSconvU],
								[1, aStageSlice],
								[2, lw.attnSconvW],
								[3, aStateSlice],
								[4, this.xCurBuf],
								[5, metaBuf],
								[6, this.residualBuf],
							]),
						);
						pass.dispatchWorkgroups(Math.ceil(H / 64), W);
					} else {
						pass.setPipeline(tr.treePipes.sconvStaticFwd);
						pass.setBindGroup(
							0,
							this.bg(tr.treePipes.sconvStaticFwd, [
								[0, hSconvU],
								[1, aStageSlice],
								[2, lw.attnSconvW],
								[3, aStateSlice],
								[4, metaBuf],
								[5, useFusedVerify ? this.residualBuf : this.xTmpBuf],
							]),
						);
						pass.dispatchWorkgroups(Math.ceil(H / 64), W);
					}
				}

				if (step.isBoundary) {
					copyWH(this.xCurBuf, 0, this.blocksPoolBuf, numBlocks * blockBytes);
					numBlocks++;
					if (!useFusedVerify) copyWH(this.xTmpBuf, 0, this.residualBuf, 0);
				} else if (!useFusedVerify) {
					const pass = ensurePass();
					pass.setPipeline(this.addPipe);
					pass.setBindGroup(0, this.bg(this.addPipe, [[0, addHU], [1, this.xTmpBuf], [2, this.xCurBuf], [3, this.residualBuf]]));
					pass.dispatchWorkgroups(Math.ceil((W * H) / 64));
				}

				// 3. MLP Input + Router + Tile Planner
				if (!useFusedVerify) copyWH(this.residualBuf, 0, this.blocksPoolBuf, numBlocks * blockBytes);
				const S2 = numBlocks + 1;
				const arMlpU = this.getUniform(`ar_${W}_${S2}_1_${isMsgPass ? 0 : 1}_${bf16Down}`, (() => {
					const ab = new ArrayBuffer(32);
					new Uint32Array(ab, 0, 7).set([W, maxK, S2, 1, H, isMsgPass ? 0 : 1, bf16Down]);
					new Float32Array(ab, 28, 1)[0] = cfg.rmsNormEps;
					return ab;
				})());
				{
					const pass = ensurePass();
					if (useFusedVerify) {
						const arPipe = isMsgPass && msgPrepFused ? this.attnResHNormPipe! : this.attnResCurPipe;
						pass.setPipeline(arPipe);
						pass.setBindGroup(
							0,
							this.bg(arPipe, [
								[0, arMlpU],
								[1, this.blocksPoolBuf],
								[2, this.residualBuf],
								[3, lw.mlpQuery],
								[4, isMsgPass ? (msgPrepFused ? this.msgHmBuf : this.dummyNormBuf) : lw.mlpNormF32Buf],
								[5, isMsgPass ? this.qkvMixedBuf : this.mlpInBuf],
							]),
						);
					} else {
						pass.setPipeline(this.attnResPipe);
						pass.setBindGroup(
							0,
							this.bg(this.attnResPipe, [
								[0, arMlpU],
								[1, this.blocksPoolBuf],
								[2, lw.mlpQuery],
								[3, isMsgPass ? this.dummyNormBuf : lw.mlpNormF32Buf],
								[4, isMsgPass ? this.qkvMixedBuf : this.mlpInBuf],
							]),
						);
					}
					pass.dispatchWorkgroups(1, W);

					if (isMsgPass) {
						const flags = 1 | 2 | (this.messageGateDownPolicy === "stored_bf16" ? 4 : 0);
						const mgMlpU = this.getUniform(`mg1_${W}_${step.loopOffset}_${flags}`, (() => {
							const ab = new ArrayBuffer(48);
							new Uint32Array(ab, 0, 8).set([W, maxK, 1, H, cfg.gateRank, (step.loopOffset * 4 + 3) * H, numLoop * 4 * H, flags]);
							new Float32Array(ab, 32, 1)[0] = cfg.rmsNormEps;
							return ab;
						})());
						const hChunks = Math.ceil(H / 128);
						const rGroups = Math.ceil(cfg.gateRank / 4);
						if (!msgPrepFused) {
							pass.setPipeline(this.msgPrepPipe);
							pass.setBindGroup(0, this.bg(this.msgPrepPipe, [[0, mgMlpU], [1, this.qkvMixedBuf], [2, this.allMessagesBuf], [3, this.msgHmBuf]]));
							pass.dispatchWorkgroups(2, W);
						}
						pass.setPipeline(msgDownActivePipe);
						pass.setBindGroup(
							0,
							this.bg(msgDownActivePipe, [
								[0, mgMlpU],
								[1, this.msgHmBuf],
								[2, lw.ctrlMlpDownBuf!],
								[3, this.msgZBuf],
								...(msgPrepFused ? [[4, this.msgNormBuf!] as [number, GPUBuffer]] : []),
							]),
						);
						pass.dispatchWorkgroups(useSplitMsgDown ? cfg.gateRank : rGroups, 1, useKMsgDown ? 1 : W);
						pass.setPipeline(msgUpMixActivePipe);
						pass.setBindGroup(
							0,
							this.bg(msgUpMixActivePipe, [
								[0, mgMlpU],
								[1, this.msgZBuf],
								[2, this.qkvMixedBuf],
								[3, this.allMessagesBuf],
								[4, lw.ctrlMlpForgetBuf!],
								[5, lw.ctrlMlpGainBuf!],
								[6, this.mlpInBuf],
								[7, this.msgPartialsBuf],
							]),
						);
						pass.dispatchWorkgroups(hChunks, 1, useKMsgUpMix ? 1 : W);
						pass.setPipeline(this.msgPostNormPipe);
						pass.setBindGroup(0, this.bg(this.msgPostNormPipe, [[0, mgMlpU], [1, this.msgPartialsBuf], [2, lw.mlpNormBf16], [3, this.mlpInBuf]]));
						pass.dispatchWorkgroups(hChunks, 1, W);
					}

					runGemm(pass, lw.routerWeight, this.mlpInBuf, this.routerLogitsBuf, E, H);
					if (fusedRouterTilePipe) {
						pass.setPipeline(fusedRouterTilePipe);
						pass.setBindGroup(
							0,
							this.bg(fusedRouterTilePipe, [
								[0, fusedRouterTileU!],
								[1, this.routerLogitsBuf],
								[2, lw.routerBias],
								[3, this.routeWeightsBuf],
								[4, this.tilesBuf],
								[5, this.indGateUpBuf],
								[6, this.indDownBuf],
							]),
						);
						pass.dispatchWorkgroups(1);
					} else {
						pass.setPipeline(this.routerTopKPipe);
						pass.setBindGroup(
							0,
							this.bg(this.routerTopKPipe, [
								[0, routerU],
								[1, this.routerLogitsBuf],
								[2, lw.routerBias],
								[3, this.routeIdsBuf],
								[4, this.routeWeightsBuf],
							]),
						);
						pass.dispatchWorkgroups(W);

						pass.setPipeline(buildTilesPipe);
						pass.setBindGroup(
							0,
							this.bg(buildTilesPipe, [
								[0, moePlanU],
								[1, this.routeIdsBuf],
								[2, this.tilesBuf],
								[3, this.indGateUpBuf],
								[4, this.indDownBuf],
							]),
						);
						pass.dispatchWorkgroups(1);
					}
				}
				if (!this.singlePass) endPass();

				// 4. MoE + Tree MLP SConv + Residual -> xCurBuf[W, H]
				{
					const pass = ensurePass();
					if (this.q3MoePipes) {
						if (!lw.q3W13 || !lw.q3W2) throw new Error(`Missing Q3_G64 expert weights on layer ${step.layerIdx}`);
						const q3Gu = useQ3M2
							? (useDirectQ3 ? this.q3MoePipes.gateUpM2Direct : this.q3MoePipes.gateUpM2)
							: useQ3ExactM2
								? (useDirectQ3 ? this.q3MoePipes.gateUpM2ExactDirect : this.q3MoePipes.gateUpM2Exact)
								: useQ3G16
									? (useDirectQ3 ? this.q3MoePipes.gateUpG16Direct : this.q3MoePipes.gateUpG16)
									: (useDirectQ3 ? this.q3MoePipes.gateUpDirect : this.q3MoePipes.gateUp);
						const q3Dn = useQ3M2
							? (useDirectQ3 ? this.q3MoePipes.downM2Direct : this.q3MoePipes.downM2)
							: useQ3ExactM2
								? (useDirectQ3 ? this.q3MoePipes.downM2ExactDirect : this.q3MoePipes.downM2Exact)
								: useQ3G16
									? (useDirectQ3 ? this.q3MoePipes.downG16Direct : this.q3MoePipes.downG16)
									: (useDirectQ3 ? this.q3MoePipes.downDirect : this.q3MoePipes.down);
						const q3TileRows = Math.min(maxT, q3DirectRows);
						const guEntries: [number, GPUBuffer][] = [
							[0, lw.q3W13.lo], [1, lw.q3W13.hi], [2, lw.q3W13.scales],
							[3, this.mlpInBuf], [4, this.moeMidBuf], [5, q3GuU!], [6, this.tilesBuf],
						];
						if (useDirectQ3) guEntries.push([7, this.indGateUpBuf]);
						pass.setPipeline(q3Gu);
						pass.setBindGroup(0, this.bg(q3Gu, guEntries));
						if (useDirectQ3) pass.dispatchWorkgroups(guWgX, q3TileRows, 1);
						else pass.dispatchWorkgroupsIndirect(this.indGateUpBuf, 0);

						const dnEntries: [number, GPUBuffer][] = [
							[0, lw.q3W2.lo], [1, lw.q3W2.hi], [2, lw.q3W2.scales],
							[3, this.moeMidBuf], [4, this.moePairBuf], [5, q3DnU!], [6, this.tilesBuf], [7, this.routeWeightsBuf],
						];
						if (useDirectQ3) dnEntries.push([8, this.indDownBuf]);
						pass.setPipeline(q3Dn);
						pass.setBindGroup(0, this.bg(q3Dn, dnEntries));
						if (useDirectQ3) pass.dispatchWorkgroups(dnWgX, q3TileRows, 1);
						else pass.dispatchWorkgroupsIndirect(this.indDownBuf, 0);
					} else if (this.q25MoePipes) {
						if (!lw.q25W13 || !lw.q25W2) throw new Error(`Missing Q25_G64 expert weights on layer ${step.layerIdx}`);
						const q25Gu = useQ25M2 ? (useDirectQ3 ? this.q25MoePipes.gateUpM2Direct : this.q25MoePipes.gateUpM2) : this.q25MoePipes.gateUp;
						const q25Dn = useQ25M2 ? (useDirectQ3 ? this.q25MoePipes.downM2Direct : this.q25MoePipes.downM2) : this.q25MoePipes.down;
						const q25TileRows = Math.min(maxT, q3DirectRows);
						const guEntries: [number, GPUBuffer][] = [
							[0, lw.q25W13.packed], [1, lw.q25W13.scales], [2, this.mlpInBuf], [3, this.moeMidBuf], [4, q25GuU!], [5, this.tilesBuf],
						];
						if (useDirectQ3) guEntries.push([6, this.indGateUpBuf]);
						pass.setPipeline(q25Gu);
						pass.setBindGroup(0, this.bg(q25Gu, guEntries));
						if (useDirectQ3) pass.dispatchWorkgroups(guWgX, q25TileRows, 1);
						else pass.dispatchWorkgroupsIndirect(this.indGateUpBuf, 0);

						const dnEntries: [number, GPUBuffer][] = [
							[0, lw.q25W2.packed], [1, lw.q25W2.scales], [2, this.moeMidBuf], [3, this.moePairBuf], [4, q25DnU!], [5, this.tilesBuf], [6, this.routeWeightsBuf],
						];
						if (useDirectQ3) dnEntries.push([7, this.indDownBuf]);
						pass.setPipeline(q25Dn);
						pass.setBindGroup(0, this.bg(q25Dn, dnEntries));
						if (useDirectQ3) pass.dispatchWorkgroups(dnWgX, q25TileRows, 1);
						else pass.dispatchWorkgroupsIndirect(this.indDownBuf, 0);
					} else if (lw.mode === "nvfp4") {
						pass.setPipeline(activeNativeMoe!.nvfp4GateUp);
						pass.setBindGroup(0, this.bg(activeNativeMoe!.nvfp4GateUp, [[0, lw.w13Weight!], [1, lw.w13Scales!], [2, this.mlpInBuf], [3, this.moeMidBuf], [4, nvGuU!], [5, this.tilesBuf], [6, lw.w13ExpertScalesBuf!]]));
						pass.dispatchWorkgroupsIndirect(this.indGateUpBuf, 0);
						pass.setPipeline(activeNativeMoe!.nvfp4Down);
						pass.setBindGroup(0, this.bg(activeNativeMoe!.nvfp4Down, [[0, lw.w2Weight!], [1, lw.w2Scales!], [2, this.moeMidBuf], [3, this.moePairBuf], [4, nvDnU!], [5, this.tilesBuf], [6, this.routeWeightsBuf], [7, lw.w2ExpertScalesBuf!]]));
						pass.dispatchWorkgroupsIndirect(this.indDownBuf, 0);
					} else {
						pass.setPipeline(activeNativeMoe!.mxfp8GateUp);
						pass.setBindGroup(0, this.bg(activeNativeMoe!.mxfp8GateUp, [[0, lw.w13Weight!], [1, lw.w13Scales!], [2, this.mlpInBuf], [3, this.moeMidBuf], [4, mxGuU!], [5, this.tilesBuf]]));
						pass.dispatchWorkgroupsIndirect(this.indGateUpBuf, 0);
						pass.setPipeline(activeNativeMoe!.mxfp8Down);
						pass.setBindGroup(0, this.bg(activeNativeMoe!.mxfp8Down, [[0, lw.w2Weight!], [1, lw.w2Scales!], [2, this.moeMidBuf], [3, this.moePairBuf], [4, mxDnU!], [5, this.tilesBuf], [6, this.routeWeightsBuf]]));
						pass.dispatchWorkgroupsIndirect(this.indDownBuf, 0);
					}

					pass.setPipeline(reduceTokensPipe);
					pass.setBindGroup(0, this.bg(reduceTokensPipe, [[0, moeRedU], [1, this.moePairBuf], [2, mStageSlice]]));
					pass.dispatchWorkgroups(Math.ceil(H / 64), W);

					if (useFusedVerify) {
						pass.setPipeline(tr.treePipes.sconvStaticFwdAdd);
						pass.setBindGroup(
							0,
							this.bg(tr.treePipes.sconvStaticFwdAdd, [
								[0, hSconvU],
								[1, mStageSlice],
								[2, lw.mlpSconvW],
								[3, mStateSlice],
								[4, this.residualBuf],
								[5, metaBuf],
								[6, this.xCurBuf],
							]),
						);
						pass.dispatchWorkgroups(Math.ceil(H / 64), W);
					} else {
						pass.setPipeline(tr.treePipes.sconvStaticFwd);
						pass.setBindGroup(
							0,
							this.bg(tr.treePipes.sconvStaticFwd, [
								[0, hSconvU],
								[1, mStageSlice],
								[2, lw.mlpSconvW],
								[3, mStateSlice],
								[4, metaBuf],
								[5, this.xTmpBuf],
							]),
						);
						pass.dispatchWorkgroups(Math.ceil(H / 64), W);
						pass.setPipeline(this.addPipe);
						pass.setBindGroup(0, this.bg(this.addPipe, [[0, addHU], [1, this.xTmpBuf], [2, this.residualBuf], [3, this.xCurBuf]]));
						pass.dispatchWorkgroups(Math.ceil((W * H) / 64));
					}
				}
			}

			// Step 5: Final Block AttnRes + Final RMSNorm + Tap 48 + Unembed + Argmax Pass 1 + Tree Branch Selector
			if (!useFusedVerify) copyWH(this.xCurBuf, 0, this.blocksPoolBuf, numBlocks * blockBytes);
			const SFin = numBlocks + 1;
			const arFinU = this.getUniform(`ar_${W}_${SFin}_1_1`, (() => {
				const ab = new ArrayBuffer(32);
				new Uint32Array(ab, 0, 7).set([W, maxK, SFin, 1, H, 1, 0]);
				new Float32Array(ab, 28, 1)[0] = cfg.rmsNormEps;
				return ab;
			})());
			const argmaxU = this.getUniform(`argmax_${W}`, specArgmaxParams(W, cfg.unpaddedVocabSize, cfg.unpaddedVocabSize));
			const commitSconvKvU = this.getUniform(
				`tree_commit_sconv_kv_${W}`,
				dflashTreeSconvCommitParams(W, nKV, totalVisits * 2, W).uniform,
			);
			const commitSconvHU = this.getUniform(
				`tree_commit_sconv_h_${W}`,
				dflashTreeSconvCommitParams(W, H, totalVisits * 2, W).uniform,
			);

			{
				const pass = ensurePass();
				if (useFusedVerify) {
					pass.setPipeline(this.attnResCurPipe);
					pass.setBindGroup(
						0,
						this.bg(this.attnResCurPipe, [
							[0, arFinU],
							[1, this.blocksPoolBuf],
							[2, this.xCurBuf],
							[3, this.outputQuery],
							[4, this.finalNormF32Buf],
							[5, this.finalHiddenBuf],
						]),
					);
				} else {
					pass.setPipeline(this.attnResPipe);
					pass.setBindGroup(
						0,
						this.bg(this.attnResPipe, [
							[0, arFinU],
							[1, this.blocksPoolBuf],
							[2, this.outputQuery],
							[3, this.finalNormF32Buf],
							[4, this.finalHiddenBuf],
						]),
					);
				}
				pass.dispatchWorkgroups(1, W);

				runGemm(pass, this.unembedWeight, this.finalHiddenBuf, this.logitsBuf, cfg.unpaddedVocabSize, H, cfg.finalLogitSoftcapping);

				pass.setPipeline(this.specPipes.argmaxPass1);
				pass.setBindGroup(
					0,
					this.bg(this.specPipes.argmaxPass1, [
						[0, argmaxU],
						[1, this.logitsBuf],
						[2, this.argmaxChunkValBuf],
						[3, this.argmaxChunkIdxBuf],
					]),
				);
				pass.dispatchWorkgroups(SPEC_ARGMAX_CHUNKS, W);

				pass.setPipeline(tr.treePipes.argmaxChooseBranch);
				pass.setBindGroup(
					0,
					this.bg(tr.treePipes.argmaxChooseBranch, [
						[0, chooseU],
						[1, this.argmaxChunkValBuf],
						[2, this.argmaxChunkIdxBuf],
						[3, parentsBuf],
						[4, this.tokensBuf],
						[5, metaBuf],
						[6, tr.acceptStateBuf],
					]),
				);
				pass.dispatchWorkgroups(1);
			}

			const totalV = logicalVisits(cfg);
			if (this.tapBufs.has(totalV)) {
				copyWH(this.finalHiddenBuf, 0, this.tapBufs.get(totalV)!, 0);
			}
			endPass();

			// Step 6: GPU-Resident Winning-Branch Commit (192 SConvs + 48 KV Caches — strict zero-write on reject)
			{
				const desc: GPUComputePassDescriptor = {};
				if (tsQuerySet) desc.timestampWrites = { querySet: tsQuerySet, endOfPassWriteIndex: 1 };
				const p2Raw = enc.beginComputePass(desc);
				const p2 = recordTreePlan ? wrapTreePass(p2Raw, recCommitOps) : p2Raw;

				p2.setPipeline(tr.treePipes.sconvCommit);
				p2.setBindGroup(
					0,
					this.bg(tr.treePipes.sconvCommit, [
						[0, commitSconvKvU],
						[1, tr.acceptStateBuf],
						[2, metaBuf],
						[3, this.kvConvStageBuf],
						[4, this.kvConvStateBuf],
					]),
				);
				p2.dispatchWorkgroups(Math.ceil(nKV / 64), totalVisits * 2);

				p2.setBindGroup(
					0,
					this.bg(tr.treePipes.sconvCommit, [
						[0, commitSconvHU],
						[1, tr.acceptStateBuf],
						[2, metaBuf],
						[3, this.hConvStageBuf],
						[4, this.hConvStateBuf],
					]),
				);
				p2.dispatchWorkgroups(Math.ceil(H / 64), totalVisits * 2);

				if (isKv35) {
					p2.setPipeline(tr.treePipes.kv35Commit);
					for (let v = 0; v < totalVisits; v++) {
						const vc = this.visitCaches[v]!;
						const u = vc.isSliding ? kv35CommitSlideU! : kv35CommitGlobU!;
						const stA: BufferSlice = { buffer: tr.kvStageA, offset: v * tr.stageStrideA, size: tr.stageSliceSizeA };
						const stB: BufferSlice = { buffer: tr.kvStageB, offset: v * tr.stageStrideB, size: tr.stageSliceSizeB };
						p2.setBindGroup(
							0,
							this.bg(tr.treePipes.kv35Commit, [
								[0, u],
								[1, tr.acceptStateBuf],
								[2, metaBuf],
								[3, stA],
								[4, stB],
								[5, vc.slotA],
								[6, vc.slotB],
							]),
						);
						p2.dispatchWorkgroups(kv35CommitWgX, W, 1);
					}
				} else {
					const commitPipe = tr.packedKvCommitPipe!;
					p2.setPipeline(commitPipe);
					for (let v = 0; v < totalVisits; v++) {
						const vc = this.visitCaches[v]!;
						const u = vc.isSliding ? f16CommitSlideU! : f16CommitGlobU!;
						const stA: BufferSlice = { buffer: tr.kvStageA, offset: v * tr.stageStrideA, size: tr.stageSliceSizeA };
						const stB: BufferSlice = { buffer: tr.kvStageB, offset: v * tr.stageStrideB, size: tr.stageSliceSizeB };
						p2.setBindGroup(
							0,
							this.bg(commitPipe, [
								[0, u],
								[1, tr.acceptStateBuf],
								[2, metaBuf],
								[3, stA],
								[4, stB],
								[5, vc.slotA],
								[6, vc.slotB],
							]),
						);
						p2.dispatchWorkgroups(cfg.numKeyValueHeads, W, 1);
					}
				}
				p2.end();
			}
			this.lastVerifyBgLookups = this.curVerifyBgLookups;
			this.lastVerifyPlanHit = false;
			if (recordTreePlan) {
				if (this.treeBakedPlans.size >= InklingSpecEngine.MAX_TREE_BAKED_PLANS) {
					const oldest = this.treeBakedPlans.keys().next();
					if (!oldest.done) this.treeBakedPlans.delete(oldest.value);
				}
				this.treeBakedPlans.set(treePlanKey, { mainOps: recMainOps, commitOps: recCommitOps });
			}
			}

			enc.copyBufferToBuffer(tr.acceptStateBuf, 0, tr.acceptReadBuf, 0, DFLASH_TREE_ACCEPT_STATE_U32S * 4);

			if (opts.readLogits) {
				const nBytes = W * cfg.unpaddedVocabSize * 4;
				logitsReadBuf = this.device.createBuffer({ size: nBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
				enc.copyBufferToBuffer(this.logitsBuf, 0, logitsReadBuf, 0, nBytes);
			}
			if (opts.readTaps) {
				const nBytes = W * H * 4;
				for (const [v, tb] of this.tapBufs.entries()) {
					const rb = this.device.createBuffer({ size: nBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
					tapReadBufs.set(v, rb);
					enc.copyBufferToBuffer(tb, 0, rb, 0, nBytes);
				}
			}
			if (tsQuerySet && tsResolveBuf && tsReadBuf) {
				enc.resolveQuerySet(tsQuerySet, 0, 2 * tsPairs, tsResolveBuf, 0);
				enc.copyBufferToBuffer(tsResolveBuf, 0, tsReadBuf, 0, 16 * tsPairs);
			}

			const resetTreeState = () => {
				if (drafterCommitted) {
					try {
						gpuTreeTapCommit!.reset();
					} catch {
						// Isolate drafter reset errors so target reset still runs and primary GPU errors are preserved.
					}
				}
				try {
					this.reset();
				} catch {
					// Preserve primary failure if GPU encoder/reset fails on a lost or destroyed device.
					this.position = 0;
					this.gpuAnchorPos = -1;
				}
			};
			const commands = [...preCommands, enc.finish()];
			if (gpuTreeTapCommit) {
				const commitEncoder = this.device.createCommandEncoder({ label: "spec_verify_tree_drafter_commit" });
				gpuTreeTapCommit.encodeCommitTreeFromGpu(commitEncoder, {
					tapBufs: this.tapBufs,
					tapIds: cfg.targetLayerIds,
					width: W,
					acceptState: tr.acceptStateBuf,
					meta: metaBuf,
				});
				drafterCommitted = true;
				try {
					commands.push(commitEncoder.finish());
				} catch (error) {
					// The commit has not been submitted. With verifySubmitChunks > 1 earlier verify pieces already have
					// been; the next verify recomputes them. Release only the pending drafter commit.
					try {
						gpuTreeTapCommit.advanceContext(0);
					} catch {
						resetTreeState();
					}
					throw error;
				}
			}
			try {
				this.device.queue.submit(commands);
			} catch (error) {
				resetTreeState();
				throw error;
			}
			const mapOps: Promise<void>[] = [startMapRead(tr.acceptReadBuf)];
			if (tsReadBuf) mapOps.push(startMapRead(tsReadBuf));
			if (logitsReadBuf) mapOps.push(startMapRead(logitsReadBuf));
			for (const rb of tapReadBufs.values()) mapOps.push(startMapRead(rb));

			this.gpuAnchorPos = -1;
			const maps = await Promise.allSettled(mapOps);
			this.assertAlive();
			let st: Uint32Array;
			let completed: boolean;
			let committed: number;
			try {
				const acceptanceMap = maps[0]!;
				if (acceptanceMap.status === "rejected") throw acceptanceMap.reason;
				st = new Uint32Array(tr.acceptReadBuf.getMappedRange()).slice();
				completed = st[0] === W;
				committed = completed ? st[2]! : 0;
				if (completed && (committed < 1 || committed > W)) {
					throw new Error(`Tree verify returned invalid committed count ${committed} for width ${W}`);
				}
			} catch (error) {
				// The submitted commit may have changed both caches without a readable row count.
				resetTreeState();
				throw error;
			} finally {
				unmapBufferSafely(tr.acceptReadBuf);
			}
			const newPosition = basePos + committed;
			// GPU commits have already been submitted. Settle both cursors before optional diagnostics can fail.
			if (drafterCommitted) gpuTreeTapCommit!.advanceContext(committed);
			this.position = newPosition;
			for (const map of maps.slice(1)) {
				if (map.status === "rejected") throw map.reason;
			}

			let gpuMs: number | null = null;
			if (tsReadBuf) {
				const ns = new BigUint64Array(tsReadBuf.getMappedRange());
				const endNs = ns[2 * tsPairs - 1]!;
				gpuMs = endNs >= ns[0]! ? Number(endNs - ns[0]!) / 1e6 : null;
				tsReadBuf.unmap();
			}
			let logits: Float32Array | undefined;
			if (logitsReadBuf) {
				logits = new Float32Array(logitsReadBuf.getMappedRange()).slice();
				logitsReadBuf.unmap();
			}
			let taps: Map<number, Float32Array> | undefined;
			if (opts.readTaps) {
				taps = new Map();
				for (const [v, rb] of tapReadBufs.entries()) {
					taps.set(v, new Float32Array(rb.getMappedRange()).slice());
					rb.unmap();
				}
			}

			return {
				completed,
				basePos,
				width: W,
				winnerRow: completed ? st[1]! : 0,
				winnerMask: completed ? st[14]! : 0,
				accepted: completed ? st[5]! : 0,
				committed,
				nextAnchor: completed ? st[3]! : 0,
				newPosition,
				emittedTokens: Array.from({ length: committed }, (_, idx) => st[6 + idx]!),
				gpuMs,
				wallMs: performance.now() - wallStart,
				logits,
				taps,
			};
		} finally {
			unmapBufferSafely(tr.acceptReadBuf);
			unmapBufferSafely(tsReadBuf);
			destroyResourceSafely(logitsReadBuf);
			for (const rb of tapReadBufs.values()) destroyResourceSafely(rb);
		}
	}

	/** Verify `[anchorToken, ...draftTokens]` in one GPU pass and commit accepted prefix + bonus token. */
	async speculativeStep(
		anchorToken: number,
		draftTokens: number[],
		opts: { readLogits?: boolean; readTaps?: boolean } = {},
	): Promise<InklingVerifyBatchResult> {
		return this.forwardVerifyBatch([anchorToken, ...draftTokens], { mode: "speculative", ...opts });
	}

	/**
	 * Complete speculative generation loop: prefills `promptTokens` in chunks of `<= K`,
	 * then iteratively drafts up to `verifyK - 1` tokens and verifies them in parallel until `maxNewTokens`.
	 */
	async generateSpeculative(
		promptTokens: number[],
		maxNewTokens: number,
		drafter: InklingDrafterFn,
		opts: { verifyK?: number; stopOnEos?: boolean } = {},
	): Promise<InklingSpecGenerateResult> {
		if (promptTokens.length === 0) throw new RangeError("promptTokens must be non-empty");
		const verifyK = opts.verifyK ?? 8;
		if (verifyK < 2 || verifyK > MAX_VERIFY_TOKENS) {
			throw new RangeError(`verifyK (${verifyK}) must be in 2..${MAX_VERIFY_TOKENS}`);
		}
		const stopOnEos = opts.stopOnEos ?? false;

		this.reset();
		const prefillStart = performance.now();
		let anchor = 0;
		for (let i = 0; i < promptTokens.length; i += verifyK) {
			const chunk = promptTokens.slice(i, i + verifyK);
			const res = await this.forwardVerifyBatch(chunk, { mode: "prefill" });
			anchor = res.nextAnchor;
		}
		const prefillMs = performance.now() - prefillStart;

		const generated: number[] = [anchor];
		if (stopOnEos && anchor === this.config.eosTokenId) {
			return {
				promptTokens,
				generatedTokens: generated,
				steps: 0,
				totalDrafted: 0,
				totalAccepted: 0,
				meanCommittedPerStep: 0,
				acceptanceRate: 0,
				prefillMs,
				decodeWallMs: 0,
				decodeGpuMs: 0,
				decodeTokPerSec: 0,
			};
		}

		let steps = 0;
		let totalDrafted = 0;
		let totalAccepted = 0;
		let decodeGpuSum = 0;
		let hasGpuTiming = true;
		const decodeStart = performance.now();

		while (generated.length < maxNewTokens) {
			const remaining = maxNewTokens - generated.length;
			const maxDraft = Math.min(verifyK - 1, remaining - 1);
			if (maxDraft <= 0) {
				// Final single token verification
				const res = await this.forwardVerifyBatch([anchor], { mode: "speculative" });
				steps++;
				if (res.gpuMs !== null) decodeGpuSum += res.gpuMs;
				else hasGpuTiming = false;
				generated.push(res.nextAnchor);
				anchor = res.nextAnchor;
				break;
			}
			const drafted = (
				await drafter({
					anchorToken: anchor,
					position: this.position,
					maxDraft,
					stepIndex: steps,
					engine: this,
				})
			).slice(0, maxDraft);

			const res = await this.speculativeStep(anchor, drafted);
			steps++;
			totalDrafted += drafted.length;
			totalAccepted += res.accepted;
			if (res.gpuMs !== null) decodeGpuSum += res.gpuMs;
			else hasGpuTiming = false;

			for (const tok of res.emittedTokens) {
				if (generated.length < maxNewTokens) generated.push(tok);
				if (stopOnEos && tok === this.config.eosTokenId) {
					const decodeWallMs = performance.now() - decodeStart;
					return {
						promptTokens,
						generatedTokens: generated,
						steps,
						totalDrafted,
						totalAccepted,
						meanCommittedPerStep: steps > 0 ? (generated.length - 1) / steps : 0,
						acceptanceRate: totalDrafted > 0 ? totalAccepted / totalDrafted : 0,
						prefillMs,
						decodeWallMs,
						decodeGpuMs: hasGpuTiming ? decodeGpuSum : null,
						decodeTokPerSec: decodeWallMs > 0 ? ((generated.length - 1) * 1000) / decodeWallMs : 0,
					};
				}
			}
			anchor = res.nextAnchor;
		}

		const decodeWallMs = performance.now() - decodeStart;
		const newDecodeTokens = Math.max(0, generated.length - 1);
		return {
			promptTokens,
			generatedTokens: generated,
			steps,
			totalDrafted,
			totalAccepted,
			meanCommittedPerStep: steps > 0 ? newDecodeTokens / steps : 0,
			acceptanceRate: totalDrafted > 0 ? totalAccepted / totalDrafted : 0,
			prefillMs,
			decodeWallMs,
			decodeGpuMs: hasGpuTiming ? decodeGpuSum : null,
			decodeTokPerSec: decodeWallMs > 0 ? (newDecodeTokens * 1000) / decodeWallMs : 0,
		};
	}

	/** Destroy all owned GPU buffers and weight banks. */
	/** Lazily allocated lane buffers for `prefillWide` (2c.11), sized for `lanes` 8-token lanes. */
	private wideArena: {
		lanes: number;
		tokens: GPUBuffer;
		xCur: GPUBuffer;
		residual: GPUBuffer;
		preX: GPUBuffer;
		blocksPool: GPUBuffer;
		prevStates: GPUBuffer;
		allMessages: GPUBuffer;
		mlpIn: GPUBuffer;
		routerLogits: GPUBuffer;
		routeIds: GPUBuffer;
		routeWeights: GPUBuffer;
		tiles: GPUBuffer;
		indGateUp: GPUBuffer;
		indDown: GPUBuffer;
		moeMid: GPUBuffer;
		moePair: GPUBuffer;
		taps: Map<number, GPUBuffer>;
		commitAll: GPUBuffer;
		fast: ReturnType<InklingSpecEngine["allocateWideFastScratch"]> | null;
		buffers: GPUBuffer[];
	} | null = null;

	/**
	 * Largest prompt chunk `prefillWide` accepts (tokens; a multiple of 8). Chunks above 128 tokens use the generic
	 * single-workgroup tile planner (more than 1,024 routed pairs) and give bit-identical output; a 512-token chunk
	 * reads an 8K prompt ~7% faster than 128 on real weights (routed-expert tiles fill 69% -> 91%), for ~0.4 GiB more
	 * wide-prefill scratch.
	 */
	static readonly MAX_WIDE_PREFILL_TOKENS = 512;

	/** True when this engine's expert format has a wide-prefill path (`prefillWide`): Q3 routed experts. */
	get supportsWidePrefill(): boolean {
		return this.moeFormat === "q3" && this.q3MoePipes !== null;
	}

	private allocateWideFastScratch(capT: number, buffers: GPUBuffer[]) {
		const cfg = this.config;
		const H = cfg.hiddenSize;
		const nQ = cfg.numAttentionHeads * cfg.headDim;
		const nKV = cfg.numKeyValueHeads * cfg.headDim;
		const nR = cfg.numAttentionHeads * cfg.dRel;
		const nDyn = cfg.numKeyValueHeads * cfg.sconvKernelSize;
		const mk = (size: number, usage: GPUBufferUsageFlags) => {
			const b = this.device.createBuffer({ size: Math.max(16, alignUp4(size)), usage });
			buffers.push(b);
			return b;
		};
		const S = GPUBufferUsage.STORAGE;
		const alignF32 = Math.max(256, this.device.limits.minStorageBufferOffsetAlignment) >> 2;
		const alignUpF32 = (n: number) => Math.ceil(n / alignF32) * alignF32;
		const vStageOffF32 = alignUpF32(capT * nKV);
		const kvStageWide = mk((vStageOffF32 + capT * nKV) * 4, S);
		const kvConvOutWide = mk((vStageOffF32 + capT * nKV) * 4, S);
		const qOffF32 = 0;
		const gateOffF32 = alignUpF32(qOffF32 + capT * nQ);
		const rOffF32 = alignUpF32(gateOffF32 + capT * nQ);
		const sinkOffF32 = alignUpF32(rOffF32 + capT * nR);
		const kDynOffF32 = alignUpF32(sinkOffF32 + capT * cfg.numAttentionHeads);
		const vDynOffF32 = alignUpF32(kDynOffF32 + capT * nDyn);
		const qgrsWide = mk((vDynOffF32 + capT * nDyn) * 4, S);
		const needsF16AttnScratch = this.kvFormat === "f16";
		const needsKv35Fa2Scratch = this.kvFormat === "kv35_hadamard";
		const slideSlots = Math.max(1, cfg.slidingWindowSize + capT);
		const slideBytes = needsF16AttnScratch ? kvSlotWordsF16(slideSlots, cfg.numKeyValueHeads) * 4 : 0;
		const slideKv35DataBytes = needsKv35Fa2Scratch ? kvCombinedWordsKv35(slideSlots, cfg.numKeyValueHeads) * 4 : 0;
		const slideKv35MetaBytes = needsKv35Fa2Scratch ? kvCombinedMetaWordsKv35(slideSlots, cfg.numKeyValueHeads) * 4 : 0;
		return {
			tokensWide: mk(capT * 4, S | GPUBufferUsage.COPY_DST),
			qkvMixedWide: mk(3 * capT * H * 4, S),
			msgHmWide: mk(3 * capT * 2 * H * 4, S),
			msgZWide: mk(3 * capT * Math.max(1, cfg.gateRank) * 4, S),
			msgPartialsWide: mk(3 * capT * Math.ceil(H / 128) * 4, S),
			qkvNormedWide: mk(3 * capT * H * 4, S),
			kvStageWide,
			vStageOffF32,
			kStageSlice: { buffer: kvStageWide, offset: 0, size: alignUp4(capT * nKV * 4) },
			vStageSlice: { buffer: kvStageWide, offset: vStageOffF32 * 4, size: alignUp4(capT * nKV * 4) },
			qgrsWide,
			qgrsOutOffsetsF32: [qOffF32, gateOffF32, rOffF32, sinkOffF32, kDynOffF32, vDynOffF32] as const,
			qProjSlice: { buffer: qgrsWide, offset: qOffF32 * 4, size: alignUp4(capT * nQ * 4) },
			gateProjSlice: { buffer: qgrsWide, offset: gateOffF32 * 4, size: alignUp4(capT * nQ * 4) },
			rProjSlice: { buffer: qgrsWide, offset: rOffF32 * 4, size: alignUp4(capT * nR * 4) },
			sinkProjSlice: { buffer: qgrsWide, offset: sinkOffF32 * 4, size: alignUp4(capT * cfg.numAttentionHeads * 4) },
			kDynWSlice: { buffer: qgrsWide, offset: kDynOffF32 * 4, size: alignUp4(capT * nDyn * 4) },
			vDynWSlice: { buffer: qgrsWide, offset: vDynOffF32 * 4, size: alignUp4(capT * nDyn * 4) },
			qPrepWide: needsF16AttnScratch || needsKv35Fa2Scratch ? mk(capT * nQ * 4, S) : null,
			rPrepWide: needsF16AttnScratch || needsKv35Fa2Scratch ? mk(capT * nR * 4, S) : null,
			kv35PrepInWide: needsKv35Fa2Scratch ? mk(Math.min(capT, KV35_MULTI_MAX_TOKENS) * (nQ + 2 * nKV + nR) * 4, S) : null,
			kvConvOutWide,
			vConvOutOffF32: vStageOffF32,
			kConvOutWide: { buffer: kvConvOutWide, offset: 0, size: alignUp4(capT * nKV * 4) },
			vConvOutWide: { buffer: kvConvOutWide, offset: vStageOffF32 * 4, size: alignUp4(capT * nKV * 4) },
			slideK: needsF16AttnScratch ? mk(slideBytes, S) : null,
			slideV: needsF16AttnScratch ? mk(slideBytes, S) : null,
			slideKv35Data: needsKv35Fa2Scratch ? mk(slideKv35DataBytes, S) : null,
			slideKv35Meta: needsKv35Fa2Scratch ? mk(slideKv35MetaBytes, S) : null,
			attnOutWide: mk(capT * nQ * 4, S),
			hConvStageWide: mk(capT * H * 4, S),
			hConvOutWide: mk(capT * H * 4, S),
		};
	}

	private ensureWideArena(lanes: number, needFast = false) {
		if (this.wideArena && this.wideArena.lanes >= lanes) {
			if (needFast && !this.wideArena.fast) {
				const buffers: GPUBuffer[] = [];
				try {
					this.wideArena.fast = this.allocateWideFastScratch(this.wideArena.lanes * MAX_VERIFY_TOKENS, buffers);
				} catch (error) {
					for (const buffer of buffers) destroyResourceSafely(buffer);
					throw error;
				}
				this.wideArena.buffers.push(...buffers);
				this.ownedBuffers.push(...buffers);
				this.recordPeak();
			}
			return this.wideArena;
		}
		if (this.wideArena) {
			const oldBuffers = this.wideArena.buffers;
			this.wideArena = null;
			const retired = new Set(oldBuffers);
			for (let i = this.ownedBuffers.length - 1; i >= 0; i--) {
				if (retired.has(this.ownedBuffers[i]!)) this.ownedBuffers.splice(i, 1);
			}
			this.bgCache.clear();
			for (const b of oldBuffers) destroyResourceSafely(b);
		}
		const cfg = this.config;
		const H = cfg.hiddenSize;
		const K8 = MAX_VERIFY_TOKENS;
		const T = lanes * K8;
		const topK = cfg.numExpertsPerTok;
		const numLoop = cfg.loopEnd - cfg.loopStart;
		const buffers: GPUBuffer[] = [];
		const mk = (size: number, usage: GPUBufferUsageFlags) => {
			const b = this.device.createBuffer({ size: Math.max(16, alignUp4(size)), usage });
			buffers.push(b);
			return b;
		};
		const S = GPUBufferUsage.STORAGE;
		const SC = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
		const laneKH = K8 * H * 4;
		try {
			const taps = new Map<number, GPUBuffer>();
			for (const v of cfg.targetLayerIds) taps.set(v, mk(T * H * 4, SC));
			const commitAll = mk(16, S | GPUBufferUsage.COPY_DST);
			this.device.queue.writeBuffer(commitAll, 0, new Uint32Array([K8 - 1, K8, 0, 0]));
			const fast = needFast ? this.allocateWideFastScratch(T, buffers) : null;
			this.wideArena = {
				lanes,
				tokens: mk(lanes * 256, S | GPUBufferUsage.COPY_DST),
				xCur: mk(lanes * laneKH, SC),
				residual: mk(lanes * laneKH, SC),
				preX: mk(lanes * laneKH, SC),
				blocksPool: mk(lanes * this.maxBlocks * laneKH, SC),
				prevStates: mk(lanes * this.maxBlocks * laneKH, SC),
				allMessages: mk(lanes * K8 * numLoop * 4 * H * 4, S),
				mlpIn: mk(lanes * laneKH, S),
				routerLogits: mk(T * cfg.nRoutedExperts * 4, S),
				routeIds: mk(T * topK * 4, S),
				routeWeights: mk(T * topK * 4, S),
				tiles: mk(
					Math.max(
						maxKStepTiles(T, topK, cfg.nRoutedExperts) * KSTEP_EXPERT_TILE_BYTES,
						maxQ3PrefillTilesM32(T, topK, cfg.nRoutedExperts) * Q3_PREFILL_M32_TILE_BYTES,
					),
					S,
				),
				indGateUp: mk(16, S | GPUBufferUsage.INDIRECT),
				indDown: mk(16, S | GPUBufferUsage.INDIRECT),
				moeMid: mk(T * topK * cfg.intermediateSize * 4, S),
				moePair: mk(T * topK * H * 4, S),
				taps,
				commitAll,
				fast,
				buffers,
			};
		} catch (error) {
			for (const buffer of buffers) destroyResourceSafely(buffer);
			throw error;
		}
		this.ownedBuffers.push(...buffers);
		this.recordPeak();
		return this.wideArena;
	}

	/**
	 * Wide prompt prefill (Mission 2c.11): reads `tokenIds` (8..128 tokens, a multiple of 8) as `T/8` lanes of 8 tokens
	 * that advance through the 48 visits together. When `useFastWidePrefill` is enabled on Q4/f16/Q3 engines (`T >= 16`),
	 * dense attention projections (`q4PrefillFusedAttnGemm`), output projections (`q4PrefillGemm`), attention
	 * (`inklingPrefillAttentionFa2` with sliding ring linearization that keeps `vc.ring = W + 8` intact), router GEMM
	 * (`bf16Gemm`), short-convs, token reduction, residual adds, and routed Q3 experts all execute T-wide in ONE pass
	 * per visit. Pass `opts.skipLogits: true` on intermediate prompt chunks to skip the final unembed/argmax readback
	 * while still populating all capture taps when `opts.readTaps` is true. `opts.onTapsSubmitted` captures the taps
	 * without reading them back: it runs once, synchronously, right after the chunk is submitted, with the GPU tap
	 * buffers (visit id -> f32 rows, row r at byte `r * hiddenSize * 4`, `numTokens` rows valid). They are scratch that
	 * the next call overwrites, so copy what you need in commands submitted from inside the callback.
	 */
	async prefillWide(
		tokenIds: number[],
		opts: {
			/** Cancel before encoding, including while growing the cache. Submitted batches still finish. */
			signal?: AbortSignal;
			readTaps?: boolean;
			skipLogits?: boolean;
			onTapsSubmitted?: (taps: ReadonlyMap<number, GPUBuffer>, numTokens: number) => void;
		} = {},
	): Promise<{ basePos: number; numTokens: number; nextAnchor: number; newPosition: number; gpuMs: number | null; wallMs: number; taps?: Map<number, Float32Array> }> {
		this.assertAlive();
		opts.signal?.throwIfAborted();
		if (!this.supportsWidePrefill) throw new Error("prefillWide requires Q3 routed experts");
		const cfg = this.config;
		const K8 = MAX_VERIFY_TOKENS;
		const T = tokenIds.length;
		if (T < K8 || T % K8 !== 0 || T > InklingSpecEngine.MAX_WIDE_PREFILL_TOKENS) {
			throw new RangeError(`prefillWide needs a multiple of ${K8} tokens in ${K8}..${InklingSpecEngine.MAX_WIDE_PREFILL_TOKENS} (got ${T})`);
		}
		for (let k = 0; k < T; k++) {
			const t = tokenIds[k]!;
			if (!Number.isInteger(t) || t < 0 || t >= cfg.vocabSize) throw new RangeError(`tokenIds[${k}]=${t} out of bounds [0, ${cfg.vocabSize})`);
		}
		if (this.position + T > this.allocatedGlobalPositions) {
			await this.ensureGlobalPositions(this.position + T);
			opts.signal?.throwIfAborted();
		}
		this.assertAlive();
		const basePos = this.position;
		if (basePos + T > this.maxGlobalPositions) {
			throw new RangeError(`seqLen (${basePos + T}) exceeds maxGlobalPositions (${this.maxGlobalPositions})`);
		}
		// This pass rewrites acceptStateBuf, so no later verify may take its anchor from there.
		this.gpuAnchorPos = -1;
		const wallStart = performance.now();
		const lanes = T / K8;
		const H = cfg.hiddenSize;
		const nQ = cfg.numAttentionHeads * cfg.headDim;
		const nKV = cfg.numKeyValueHeads * cfg.headDim;
		const nR = cfg.numAttentionHeads * cfg.dRel;
		const E = cfg.nRoutedExperts;
		const I = cfg.intermediateSize;
		const topK = cfg.numExpertsPerTok;
		const numLoop = cfg.loopEnd - cfg.loopStart;
		const maxK = K8;
		const K = K8;
		const skipLogits = opts.skipLogits === true;
		const captureTaps = opts.readTaps === true || opts.onTapsSubmitted !== undefined;
		const storageAlignBytes = Math.max(256, this.device.limits.minStorageBufferOffsetAlignment);
		const kv35ChunkAligned =
			T <= KV35_MULTI_MAX_TOKENS ||
			((KV35_MULTI_MAX_TOKENS * nQ * 4) % storageAlignBytes === 0 &&
				(KV35_MULTI_MAX_TOKENS * nKV * 4) % storageAlignBytes === 0 &&
				(KV35_MULTI_MAX_TOKENS * nR * 4) % storageAlignBytes === 0);
		const kv35SlideSupported = !this.schedule.some((s) => s.isSliding) || cfg.slidingWindowSize > 0;
		const canFastWide =
			this.useFastWidePrefill &&
			(this.kvFormat === "f16" ||
				(this.kvFormat === "kv35_hadamard" && this.kv35Pipes !== null && kv35ChunkAligned && kv35SlideSupported)) &&
			this.denseFormat === "q4" &&
			this.fuseAttnProjections &&
			T >= 16 &&
			cfg.headDim === HEAD_DIM &&
			cfg.dRel === D_REL &&
			H % 64 === 0 &&
			nQ % 64 === 0 &&
			(this.schedule.every((s) => s.loopOffset < 0) || (cfg.gateRank > 0 && cfg.gateRank <= 64 && cfg.gateRank % 2 === 0)) &&
			this.layers.every((lw) => this.fusedAttnWeights.has(lw) && this.quantWeights.has(lw.wo));
		const A = this.ensureWideArena(lanes, canFastWide);
		const F = canFastWide ? A.fast! : null;
		const capT = A.lanes * K8;
		const laneKH = K8 * H * 4;
		const blockBytes = maxK * H * 4;
		const poolBytes = this.maxBlocks * laneKH;
		const msgBytes = K8 * numLoop * 4 * H * 4;
		const lane = (buf: GPUBuffer, j: number, bytes: number): BufferSlice => ({ buffer: buf, offset: j * bytes, size: bytes });

		// Tokens: one 256-byte row per lane keeps every lane binding offset-aligned; fast wide also writes packed T tokens.
		const tokAb = new Uint32Array(lanes * 64);
		for (let j = 0; j < lanes; j++) for (let k = 0; k < K8; k++) tokAb[j * 64 + k] = tokenIds[j * K8 + k]!;
		this.device.queue.writeBuffer(A.tokens, 0, tokAb);
		if (F) {
			this.device.queue.writeBuffer(F.tokensWide, 0, Uint32Array.from(tokenIds));
		}

		const moePipes = this.q3MoePipes!;
		const canQ3PrefillF32X =
			this.useQ3PrefillF32X &&
			T >= 128 &&
			E <= 128 &&
			this.device.features.has("shader-f16") &&
			this.device.limits.maxComputeWorkgroupStorageSize >= Q3_PREFILL_F32X_M32_SMEM_BYTES;
		const canQ3PrefillF16 =
			!canQ3PrefillF32X &&
			this.useQ3PrefillF16 &&
			T >= 128 &&
			E <= 128 &&
			this.device.features.has("shader-f16") &&
			this.device.limits.maxComputeWorkgroupStorageSize >= Q3_PREFILL_M32_SMEM_BYTES;
		const useQ3PrefillM32 = (canQ3PrefillF32X || canQ3PrefillF16) && T >= 256;
		const q3PrefillPipes = canQ3PrefillF32X
			? (this.q3PrefillF32XPipes ??
				(this.q3PrefillF32XPipes = createQ3PrefillF32XPipelines(this.device, {
					gateCap: cfg.mlpGateSoftcap,
					upCap: cfg.mlpUpSoftcap,
				})))
			: canQ3PrefillF16
				? (this.q3PrefillF16Pipes ??
					(this.q3PrefillF16Pipes = createQ3PrefillF16Pipelines(this.device, {
						gateCap: cfg.mlpGateSoftcap,
						upCap: cfg.mlpUpSoftcap,
					})))
				: null;
		const rows4Pipes = !q3PrefillPipes && T >= 64 && this.useQ3PrefillRows4 ? this.q3PrefillRows4Pipes : null;
		const guWgX = q3PrefillPipes ? q3PrefillGateUpWorkgroupsX(I) : rows4Pipes ? q3Rows4GateUpWorkgroupsX(I) : kstepGateUpWorkgroupsX(I);
		const dnWgX = q3PrefillPipes ? q3PrefillDownWorkgroupsX(H) : rows4Pipes ? q3Rows4DownWorkgroupsX(H) : kstepDownWorkgroupsX(H);
		const maxTilesWide = useQ3PrefillM32 ? maxQ3PrefillTilesM32(T, topK, E) : maxKStepTiles(T, topK, E);
		const moeTag = canQ3PrefillF32X
			? useQ3PrefillM32
				? "q3f32xm32"
				: "q3f32xm8"
			: q3PrefillPipes
				? useQ3PrefillM32
					? "q3f16m32"
					: "q3f16m8"
				: rows4Pipes
					? "q3rows4"
					: "q3m8";
		const planU = this.getUniform(`w_plan_${moeTag}_${T}`, kstepPlanUniform(T, topK, E, guWgX, dnWgX));
		const guU = this.getUniform(`w_${moeTag}_gu_${T}`, q3KStepDims(I, H, topK, maxTilesWide));
		const dnU = this.getUniform(`w_${moeTag}_dn_${T}`, q3KStepDims(H, I, topK, maxTilesWide));
		const routerWideU = this.getUniform(`w_router_${T}`, (() => {
			const ab = new ArrayBuffer(16);
			new Uint32Array(ab, 0, 3).set([T, E, topK]);
			new Float32Array(ab, 12, 1)[0] = cfg.routeScale;
			return ab;
		})());
		const embedU = this.getUniform(`w_embed_${K}`, (() => {
			const ab = new ArrayBuffer(16);
			new Uint32Array(ab, 0, 3).set([K, H, cfg.vocabSize]);
			new Float32Array(ab, 12, 1)[0] = cfg.rmsNormEps;
			return ab;
		})());
		const rmsU = this.getUniform(`w_rms_${K}`, (() => {
			const ab = new ArrayBuffer(16);
			new Uint32Array(ab, 0, 3).set([K, H, 0]);
			new Float32Array(ab, 12, 1)[0] = cfg.rmsNormEps;
			return ab;
		})());
		const addHU = this.getUniform(`w_add_${K * H}`, new Uint32Array([K * H, 0, 0, 0]));
		const kvSconvU = this.getUniform(`w_sconv_kv_${K}`, specSconvParams(K, nKV, cfg.numKeyValueHeads, cfg.headDim));
		const hSconvU = this.getUniform(`w_sconv_h_${K}`, specSconvParams(K, H, cfg.numKeyValueHeads, cfg.headDim));
		const moeRedU = this.getUniform(`w_moe_red_${K}`, reduceTokensUniform(K, H, topK, false));
		const commitKvU = this.getUniform(`w_commit_kv2_${K}`, specSconvCommitParams(K, nKV, 2));
		const commitHU = this.getUniform(`w_commit_h1_${K}`, specSconvCommitParams(K, H, 1));
		const argmaxU = skipLogits ? null : this.getUniform(`w_argmax_${K}`, specArgmaxParams(K, cfg.unpaddedVocabSize, cfg.unpaddedVocabSize));
		const acceptU = skipLogits ? null : this.getUniform("w_accept", specAcceptParams(K, basePos + T - K), true);
		// The head rows are the last K tokens: row k predicts position basePos + T - K + k + 1.
		const argmaxPass1 = skipLogits ? null : this.argmaxPass1For(basePos + T - K + 1);
		const gemmU = (rows: number, cols: number, softcap = 0) =>
			this.getUniform(`w_gemm_${rows}_${cols}_${K}_${softcap}`, (() => {
				const ab = new ArrayBuffer(16);
				new Uint32Array(ab, 0, 3).set([rows, cols, K]);
				new Float32Array(ab, 12, 1)[0] = softcap;
				return ab;
			})());

		// Lazy Step 2b/3/4 pipelines & reusable T-wide uniforms (zero uniformCache growth across chunks)
		const useFastSg32 = this.canExactSg32 && this.device.features.has("subgroups");
		let fa2Pipes: InklingPrefillFa2Pipelines | null = null;
		let kv35Fa2Pipes: InklingKv35PrefillFa2Pipelines | null = null;
		let q4Pipes: Q4PrefillGemmPipelines | null = null;
		let bf16WidePipe: GPUComputePipeline | null = null;
		let routerSgPipe: GPUComputePipeline | null = null;
		let routerTopKActivePipe: GPUComputePipeline = this.routerTopKPipe;
		let buildTilesActivePipe: GPUComputePipeline = useQ3PrefillM32 ? q3PrefillPipes!.buildTilesM32 : moePipes.buildTiles;
		let msgWide: { prep: GPUComputePipeline; down: GPUComputePipeline; upMix: GPUComputePipeline; postNorm: GPUComputePipeline; postNormTiled: GPUComputePipeline; usesSg32: boolean } | null = null;
		let embedWideU: GPUBuffer | null = null;
		let rmsWideU: GPUBuffer | null = null;
		let kvSconvWideU: GPUBuffer | null = null;
		let hSconvWideU: GPUBuffer | null = null;
		let moeRedWideU: GPUBuffer | null = null;
		let moeStripPipe: GPUComputePipeline | null = null;
		let moeStripU: GPUBuffer | null = null;
		let moeStripWgX = 0;
		let moeStripWgY = 0;
		let attnStripPipe: GPUComputePipeline | null = null;
		let attnStripAddU: GPUBuffer | null = null;
		let attnStripNoAddU: GPUBuffer | null = null;
		let attnStripWgX = 0;
		let attnStripWgY = 0;
		let addWideHU: GPUBuffer | null = null;
		let woWideU: GPUBuffer | null = null;
		let woWideWgX = 0;
		let woWideWgY = 0;
		let routerWideGemmU: GPUBuffer | null = null;
		let qrSlideU: GPUBuffer | null = null;
		let qrGlobU: GPUBuffer | null = null;
		let kvSlideU: GPUBuffer | null = null;
		let kvGlobU: GPUBuffer | null = null;
		let fa2SlideU: GPUBuffer | null = null;
		let fa2SlideWgX = 0;
		let fa2SlideWgY = 0;
		let fa2GlobU: GPUBuffer | null = null;
		let fa2GlobWgX = 0;
		let fa2GlobWgY = 0;
		let slIn1U: GPUBuffer | null = null;
		let slIn1Cnt = 0;
		let slIn2U: GPUBuffer | null = null;
		let slIn2Cnt = 0;
		let slOut1U: GPUBuffer | null = null;
		let slOut1Cnt = 0;
		let slOut2U: GPUBuffer | null = null;
		let slOut2Cnt = 0;
		type Kv35PrepChunk = { prepU: GPUBuffer; packU: GPUBuffer; packWg: number; tOff: number; nTok: number };
		let kv35CopyPipe: GPUComputePipeline | null = null;
		let kv35SlideInU: GPUBuffer | null = null;
		let kv35SlideInCnt = 0;
		let kv35SlideOutU: GPUBuffer | null = null;
		let kv35SlideOutCnt = 0;
		let kv35SlidePreps: Kv35PrepChunk[] | null = null;
		let kv35GlobPreps: Kv35PrepChunk[] | null = null;
		if (canFastWide) {
			if (this.kvFormat === "f16") {
				fa2Pipes = this.fa2PrefillPipes ?? (this.fa2PrefillPipes = createInklingPrefillFa2Pipelines(this.device));
			} else if (this.kvFormat === "kv35_hadamard") {
				kv35Fa2Pipes =
					this.kv35Fa2PrefillPipes ??
					(this.kv35Fa2PrefillPipes = createInklingKv35PrefillFa2Pipelines(this.device, {
						useSubgroups: this.kv35SubgroupsActive,
					}));
				kv35CopyPipe =
					this.kv35CopySlotsPipe ??
					(this.kv35CopySlotsPipe = this.device.createComputePipeline({
						label: "spec_copy_kv35_slots",
						layout: "auto",
						compute: { module: this.device.createShaderModule({ code: SPEC_COPY_KV35_SLOTS_WGSL }), entryPoint: "main" },
					}));
			}
			if (this.useQ4PrefillF16 && this.device.features.has("shader-f16")) {
				q4Pipes =
					this.q4PrefillF16Pipes ??
					(this.q4PrefillF16Pipes = createQ4PrefillGemmPipelines(this.device, { variant: "f16_bk64" }));
			} else {
				q4Pipes =
					this.q4PrefillF32Pipes ??
					(this.q4PrefillF32Pipes = createQ4PrefillGemmPipelines(this.device, { variant: "f32_bk16" }));
			}
			bf16WidePipe =
				this.bf16PrefillGemmPipe ??
				(this.bf16PrefillGemmPipe = this.device.createComputePipeline({
					label: "spec_prefill_bf16_gemm",
					layout: "auto",
					compute: { module: this.device.createShaderModule({ code: bf16GemmWGSL(false) }), entryPoint: "main" },
				}));
			if (useFastSg32 && H % 4 === 0) {
				routerSgPipe =
					this.routerWideSgPipe ??
					(this.routerWideSgPipe = this.device.createComputePipeline({
						label: "spec_router_wide_sg_t8",
						layout: "auto",
						compute: { module: this.device.createShaderModule({ code: SPEC_ROUTER_SG_T8_WGSL }), entryPoint: "main" },
					}));
			}
			if (useFastSg32 && E <= 128 && topK <= 16) {
				routerTopKActivePipe =
					this.routerTopKParPipe ??
					(this.routerTopKParPipe = this.device.createComputePipeline({
						label: "spec_router_topk_par_sg32",
						layout: "auto",
						compute: { module: this.device.createShaderModule({ code: SPEC_ROUTER_TOPK_PAR_WGSL }), entryPoint: "main" },
					}));
			}
			if (useFastSg32 && E <= 128 && T <= 4096 && topK <= 16 && T * topK <= 4096) {
				if (useQ3PrefillM32) {
					buildTilesActivePipe =
						this.buildTilesFastM32Pipe ??
						(this.buildTilesFastM32Pipe = this.device.createComputePipeline({
							label: "spec_build_tiles_fast_m32_sg32",
							layout: "auto",
							compute: { module: this.device.createShaderModule({ code: SPEC_BUILD_TILES_FAST_M32_WGSL }), entryPoint: "main" },
						}));
				} else {
					buildTilesActivePipe =
						this.buildTilesFastPipe ??
						(this.buildTilesFastPipe = this.device.createComputePipeline({
							label: "spec_build_tiles_fast_sg32",
							layout: "auto",
							compute: { module: this.device.createShaderModule({ code: SPEC_BUILD_TILES_FAST_WGSL }), entryPoint: "main" },
						}));
				}
			}
			const useFastMsgSg32 = useFastSg32 && H % 2 === 0 && cfg.gateRank <= 64 && cfg.gateRank % 2 === 0;
			const useFastMsgPrepWide = useFastSg32 && H % 4 === 0;
			msgWide =
				this.msgWidePipes ??
				(this.msgWidePipes = {
					prep: this.device.createComputePipeline({
						label: useFastMsgPrepWide ? "spec_msg_prep_wide_sg32" : "spec_msg_prep_wide",
						layout: "auto",
						compute: {
							module: this.rowModule(useFastMsgPrepWide ? specMsgPrepFastWGSL(true) : SPEC_MSG_PREP_WIDE_WGSL),
							entryPoint: "main",
						},
					}),
					down: this.device.createComputePipeline({
						label: useFastMsgSg32 ? "spec_msg_down_wide_sg32" : "spec_msg_down_wide",
						layout: "auto",
						compute: {
							module: this.device.createShaderModule({
								code: useFastMsgSg32 ? SPEC_MSG_DOWN_WIDE_SG_WGSL : SPEC_MSG_DOWN_WIDE_WGSL,
							}),
							entryPoint: "main",
						},
					}),
					upMix: this.device.createComputePipeline({
						label: useFastMsgSg32 ? "spec_msg_up_mix_wide_sg32" : "spec_msg_up_mix_wide",
						layout: "auto",
						compute: {
							module: this.device.createShaderModule({
								code: useFastMsgSg32 ? SPEC_MSG_UP_MIX_WIDE_SG_WGSL : SPEC_MSG_UP_MIX_WIDE_WGSL,
							}),
							entryPoint: "main",
						},
					}),
					postNorm: this.device.createComputePipeline({
						label: "spec_msg_post_norm_wide",
						layout: "auto",
						compute: { module: this.device.createShaderModule({ code: SPEC_MSG_POST_NORM_WIDE_WGSL }), entryPoint: "main" },
					}),
					postNormTiled: this.device.createComputePipeline({
						label: "spec_msg_post_norm_wide_tiled",
						layout: "auto",
						compute: { module: this.device.createShaderModule({ code: SPEC_MSG_POST_NORM_WIDE_TILED_WGSL }), entryPoint: "main" },
					}),
					usesSg32: useFastMsgSg32,
				});
			embedWideU = this.getUniform(`w_embed_${T}`, (() => {
				const ab = new ArrayBuffer(16);
				new Uint32Array(ab, 0, 3).set([T, H, cfg.vocabSize]);
				new Float32Array(ab, 12, 1)[0] = cfg.rmsNormEps;
				return ab;
			})());
			rmsWideU = this.getUniform(`w_rms_${T}`, (() => {
				const ab = new ArrayBuffer(16);
				new Uint32Array(ab, 0, 3).set([T, H, 0]);
				new Float32Array(ab, 12, 1)[0] = cfg.rmsNormEps;
				return ab;
			})());
			kvSconvWideU = this.getUniform(`w_sconv_kv_${T}`, prefillSconvParams(T, nKV, cfg.numKeyValueHeads, cfg.headDim));
			hSconvWideU = this.getUniform(`w_sconv_h_${T}`, prefillSconvParams(T, H, cfg.numKeyValueHeads, cfg.headDim));
			moeRedWideU = this.getUniform(`w_moe_red_${T}`, reduceTokensUniform(T, H, topK, false));
			if (this.usePrefillMoeStripFusion) {
				const moeStripDisp = prefillMoeSconvStripDispatch(T, H, topK);
				moeStripPipe =
					this.prefillMoeStripPipe ??
					(this.prefillMoeStripPipe = this.device.createComputePipeline({
						label: "spec_prefill_moe_sconv_strip",
						layout: "auto",
						compute: { module: this.device.createShaderModule({ code: PREFILL_MOE_SCONV_RES_STRIP_WGSL }), entryPoint: "main" },
					}));
				moeStripU = this.getUniform(`w_moe_strip_${T}_${H}_${topK}`, moeStripDisp.uniform);
				moeStripWgX = moeStripDisp.wgX;
				moeStripWgY = moeStripDisp.wgY;
			}
			if (this.usePrefillAttnStripFusion) {
				const addDisp = prefillSconvStripDispatch(T, H, true);
				const noAddDisp = prefillSconvStripDispatch(T, H, false);
				attnStripPipe =
					this.prefillAttnStripPipe ??
					(this.prefillAttnStripPipe = this.device.createComputePipeline({
						label: "spec_prefill_attn_sconv_strip",
						layout: "auto",
						compute: { module: this.device.createShaderModule({ code: PREFILL_SCONV_RES_STRIP_WGSL }), entryPoint: "main" },
					}));
				attnStripAddU = this.getUniform(`w_attn_strip_${T}_${H}_1`, addDisp.uniform);
				attnStripNoAddU = this.getUniform(`w_attn_strip_${T}_${H}_0`, noAddDisp.uniform);
				attnStripWgX = addDisp.wgX;
				attnStripWgY = addDisp.wgY;
			}
			const useWideFastAux = this.useFusedVerifyOps && this.useWideFastAux;
			addWideHU = useWideFastAux
				? this.getUniform(`w_add4_${(T * H) >> 2}`, new Uint32Array([(T * H) >> 2, 0, 0, 0]))
				: this.getUniform(`w_add_${T * H}`, new Uint32Array([T * H, 0, 0, 0]));
			const woDisp = q4PrefillGemmDispatch(H, nQ, T);
			woWideU = this.getUniform(`w_q4_wo_${H}_${nQ}_${T}`, woDisp.uniform);
			woWideWgX = woDisp.wgX;
			woWideWgY = woDisp.wgY;
			routerWideGemmU = this.getUniform(`w_bf16_rtr_${E}_${T}_${H}`, bf16GemmParams(E, T, H));

			if (this.kv35Pipes) {
				// Both global and sliding visits run tiled BQ=32 KV35 FA2 fed by <=64-token kv35MultiPrep chunks.
				// Sliding visits linearize the ring [W+8] into F.slideKv35Data/Meta (~0.55 MiB) via 1-dispatch slot copy.
				const hasSliding = this.schedule.some((s) => s.isSliding);
				const hasGlobal = this.schedule.some((s) => !s.isSliding);
				const mkKv35PrepChunks = (startPos: number, logScaling: boolean, keyPrefix: string): Kv35PrepChunk[] => {
					const out: Kv35PrepChunk[] = [];
					for (let tOff = 0; tOff < T; tOff += KV35_MULTI_MAX_TOKENS) {
						const nTok = Math.min(KV35_MULTI_MAX_TOKENS, T - tOff);
						const splitOffsets = useWideFastAux
							? {
									rInOff: ((F!.rProjSlice.offset - F!.qProjSlice.offset) >> 2) + tOff * nR - tOff * nQ,
									vInOff: F!.vConvOutOffF32,
								}
							: {};
						const prep = kv35MultiPrepParams(
							Array.from({ length: nTok }, (_, t) => ({
								numHeads: cfg.numAttentionHeads,
								kvHeads: cfg.numKeyValueHeads,
								position: startPos + tOff + t,
								ring: 0,
								logScaling,
								qkClip: cfg.qkL2ClipThreshold,
								relClip: cfg.relL2ClipThreshold,
								rmsEps: cfg.rmsNormEps,
								logAlpha: cfg.logScalingAlpha,
								logNFloor: cfg.logScalingNFloor,
							})),
							{ inStride: nQ + 2 * nKV + nR, qStride: nQ, rStride: nR, ...splitOffsets },
						);
						out.push({
							prepU: this.getUniform(`${keyPrefix}_${useWideFastAux ? "sp_" : ""}${tOff}_${nTok}`, prep, true),
							packU: this.getUniform(`kv35_pack_${nTok}_${nQ}_${nKV}_${nR}`, new Uint32Array([nTok, nQ, nKV, nR])),
							packWg: Math.ceil((nTok * (nQ + 2 * nKV + nR)) / 64),
							tOff,
							nTok,
						});
					}
					return out;
				};
				if (hasSliding) {
					const W = cfg.slidingWindowSize;
					const slideRing = W + maxK;
					const winStart = Math.max(0, basePos + 1 - W);
					const winLen = basePos - winStart;
					if (winLen > 0) {
						kv35SlideInCnt = winLen;
						kv35SlideInU = this.getUniform(
							"w_kv35_sl_in",
							new Uint32Array([winLen, cfg.numKeyValueHeads, winStart % slideRing, slideRing, 0, 0, 0, 0]),
							true,
						);
					}
					const commitN = Math.min(T, slideRing);
					const tailOff = T - commitN;
					const tailPos = basePos + tailOff;
					if (commitN > 0) {
						kv35SlideOutCnt = commitN;
						kv35SlideOutU = this.getUniform(
							"w_kv35_sl_out",
							new Uint32Array([commitN, cfg.numKeyValueHeads, winLen + tailOff, 0, tailPos % slideRing, slideRing, 0, 0]),
							true,
						);
					}
					kv35SlidePreps = mkKv35PrepChunks(winLen, false, "w_kv35_sprep");
					const fa2SlideDisp = prefillAttentionFa2Dispatch({
						qLen: T,
						offset: winLen,
						numHeads: cfg.numAttentionHeads,
						kvHeads: cfg.numKeyValueHeads,
						window: W,
						ring: 0,
						relExtent: W,
						useSink: true,
						useGate: true,
					});
					fa2SlideU = this.getUniform("w_fa2_wide_s", fa2SlideDisp.uniform, true);
					fa2SlideWgX = fa2SlideDisp.wgX;
					fa2SlideWgY = fa2SlideDisp.wgY;
				}
				if (hasGlobal) {
					kv35GlobPreps = mkKv35PrepChunks(basePos, true, "w_kv35_gprep");
					const fa2GlobDisp = prefillAttentionFa2Dispatch({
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
					fa2GlobU = this.getUniform("w_fa2_wide_g", fa2GlobDisp.uniform, true);
					fa2GlobWgX = fa2GlobDisp.wgX;
					fa2GlobWgY = fa2GlobDisp.wgY;
				}
			} else {
				const mkQrWide = (logScaling: number) => {
					const ab = new ArrayBuffer(32);
					new Uint32Array(ab, 0, 4).set([T, cfg.numAttentionHeads, basePos, logScaling]);
					new Float32Array(ab, 16, 4).set([cfg.qkL2ClipThreshold, cfg.relL2ClipThreshold, cfg.logScalingAlpha, cfg.logScalingNFloor]);
					return ab;
				};
				const mkKvWide = (pos: number) => {
					const ab = new ArrayBuffer(32);
					new Uint32Array(ab, 0, 4).set([T, cfg.numKeyValueHeads, pos, 0]);
					new Float32Array(ab, 16, 4).set([cfg.qkL2ClipThreshold, cfg.rmsNormEps, 0, 0]);
					return ab;
				};
				qrSlideU = this.getUniform("w_qr_wide_s", mkQrWide(0), true);
				qrGlobU = this.getUniform("w_qr_wide_g", mkQrWide(1), true);
				kvGlobU = this.getUniform("w_kv_wide_g", mkKvWide(basePos), true);
				const fa2GlobDisp = prefillAttentionFa2Dispatch({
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
				fa2GlobU = this.getUniform("w_fa2_wide_g", fa2GlobDisp.uniform, true);
				fa2GlobWgX = fa2GlobDisp.wgX;
				fa2GlobWgY = fa2GlobDisp.wgY;

				const W = cfg.slidingWindowSize;
				if (W > 0) {
					const slideRing = W + maxK;
					const kvRowU32 = kvSlotWordsF16(1, cfg.numKeyValueHeads);
					const winStart = Math.max(0, basePos + 1 - W);
					const winLen = basePos - winStart;
					if (winLen > 0) {
						const inStart = winStart % slideRing;
						const in1 = Math.min(winLen, slideRing - inStart);
						const in2 = winLen - in1;
						slIn1Cnt = in1 * kvRowU32;
						slIn1U = this.getUniform("w_sl_in1", new Uint32Array([slIn1Cnt, inStart * kvRowU32, 0, 0]), true);
						if (in2 > 0) {
							slIn2Cnt = in2 * kvRowU32;
							slIn2U = this.getUniform("w_sl_in2", new Uint32Array([slIn2Cnt, 0, in1 * kvRowU32, 0]), true);
						}
					}
					const commitN = Math.min(T, slideRing);
					const tailOff = T - commitN;
					const tailPos = basePos + tailOff;
					const outSrc = winLen + tailOff;
					const outDst = tailPos % slideRing;
					const out1 = Math.min(commitN, slideRing - outDst);
					const out2 = commitN - out1;
					slOut1Cnt = out1 * kvRowU32;
					slOut1U = this.getUniform("w_sl_out1", new Uint32Array([slOut1Cnt, outSrc * kvRowU32, outDst * kvRowU32, 0]), true);
					if (out2 > 0) {
						slOut2Cnt = out2 * kvRowU32;
						slOut2U = this.getUniform("w_sl_out2", new Uint32Array([slOut2Cnt, (outSrc + out1) * kvRowU32, 0, 0]), true);
					}
					kvSlideU = this.getUniform("w_kv_wide_s", mkKvWide(winLen), true);
					const fa2SlideDisp = prefillAttentionFa2Dispatch({
						qLen: T,
						offset: winLen,
						numHeads: cfg.numAttentionHeads,
						kvHeads: cfg.numKeyValueHeads,
						window: W,
						ring: 0,
						relExtent: W,
						useSink: true,
						useGate: true,
					});
					fa2SlideU = this.getUniform("w_fa2_wide_s", fa2SlideDisp.uniform, true);
					fa2SlideWgX = fa2SlideDisp.wgX;
					fa2SlideWgY = fa2SlideDisp.wgY;
				}
			}
		}

		const useKMsgDown = this.useKBatchedMsgDown && this.canExactSg32 && cfg.gateRank > 0;
		const useSplitMsgDown = useKMsgDown && this.useSplitMsgDown;
		const msgDownActivePipe = useKMsgDown
			? (() => {
					const pipes = useSplitMsgDown ? this.msgDownK8Pipes : this.msgDownKPipes;
					let mp = pipes.get(K);
					if (!mp) {
						mp = this.device.createComputePipeline({
							label: `spec_msg_down${useSplitMsgDown ? "_s8" : ""}_k${K}`,
							layout: "auto",
							compute: { module: this.device.createShaderModule({ code: specMsgDownWGSL(K, false, useSplitMsgDown ? 8 : 1) }), entryPoint: "main" },
						});
						pipes.set(K, mp);
					}
					return mp;
				})()
			: this.msgDownPipe;
		const gemmPipe = (() => {
			let gp = this.bf16GemmPipes.get(K);
			if (!gp) {
				gp = this.device.createComputePipeline({
					label: `spec_bf16_gemm_k${K}`,
					layout: "auto",
					compute: { module: this.rowModule(specBf16GemmWGSL(K)), entryPoint: "main" },
				});
				this.bf16GemmPipes.set(K, gp);
			}
			return gp;
		})();
		const quantPipe =
			this.denseFormat !== "bf16"
				? (() => {
						const pk = `${this.denseFormat}_${K}`;
						let qp = this.quantGemmPipes.get(pk);
						if (!qp) {
							const code =
								this.denseFormat === "q8" ? specQ8GemmWGSL(K) : this.denseFormat === "q6" ? specQ6GemmWGSL(K) : specQ4GemmWGSL(K);
							qp = this.device.createComputePipeline({
								label: `spec_${this.denseFormat}_gemm_k${K}`,
								layout: "auto",
								compute: { module: this.rowModule(code), entryPoint: "main" },
							});
							this.quantGemmPipes.set(pk, qp);
						}
						return qp;
					})()
				: null;
		const fusedAttnPipe =
			this.fuseAttnProjections && this.denseFormat !== "bf16"
				? (() => {
						const pk = `${this.denseFormat}_${K}`;
						let fp = this.fusedAttnGemmPipes.get(pk);
						if (!fp) {
							fp = this.device.createComputePipeline({
								label: `spec_${this.denseFormat}_fused_attn_gemm_k${K}`,
								layout: "auto",
								compute: { module: this.rowModule(specFusedAttnGemmWGSL(this.denseFormat, K)), entryPoint: "main" },
							});
							this.fusedAttnGemmPipes.set(pk, fp);
						}
						return fp;
					})()
				: null;

		const submitChunks = this.wideSubmitChunks;
		if (!Number.isInteger(submitChunks) || submitChunks < 1 || submitChunks > 16) {
			throw new RangeError(`wideSubmitChunks (${submitChunks}) must be an integer in [1, 16]`);
		}
		const stepsPerPiece = Math.ceil(this.schedule.length / submitChunks);
		let enc = this.device.createCommandEncoder({ label: "spec_prefill" });
		const wantTs = this.hasTimestampQuery && this.tsQuerySet !== null && this.tsResolveBuf !== null && this.tsReadBuf !== null;
		// Split: the first pass writes the start time and the last pass the end time.
		const split = stepsPerPiece < this.schedule.length;
		let pass = enc.beginComputePass(
			wantTs ? { timestampWrites: { querySet: this.tsQuerySet!, beginningOfPassWriteIndex: 0, ...(split ? {} : { endOfPassWriteIndex: 1 }) } } : {},
		);
		const useWideFastAux = canFastWide && this.useFusedVerifyOps && this.useWideFastAux;
		// Copies bind 256-aligned lane slices, so offsets (and the cached copy uniforms) are lane-relative.
		const copyF32 = (src: GPUBuffer | BufferSlice, srcF32Off: number, dst: GPUBuffer | BufferSlice, dstF32Off: number, count: number) => {
			if (useWideFastAux && ((count | srcF32Off | dstF32Off) & 3) === 0) {
				const c4 = count >> 2;
				const cu = this.getUniform(`cp4_${c4}_${srcF32Off >> 2}_${dstF32Off >> 2}`, new Uint32Array([c4, srcF32Off >> 2, dstF32Off >> 2, 0]));
				pass.setPipeline(this.copyVec4Pipe);
				pass.setBindGroup(0, this.bg(this.copyVec4Pipe, [[0, cu], [1, src], [2, dst]]));
				pass.dispatchWorkgroups(Math.ceil(c4 / 128));
				return;
			}
			const cu = this.getUniform(`cp_${count}_${srcF32Off}_${dstF32Off}`, new Uint32Array([count, srcF32Off, dstF32Off, 0]));
			pass.setPipeline(this.copyPipe);
			pass.setBindGroup(0, this.bg(this.copyPipe, [[0, cu], [1, src], [2, dst]]));
			pass.dispatchWorkgroups(Math.ceil(count / 64));
		};
		const copyWithU = (cu: GPUBuffer, count: number, src: GPUBuffer | BufferSlice, dst: GPUBuffer | BufferSlice) => {
			pass.setPipeline(this.copyPipe);
			pass.setBindGroup(0, this.bg(this.copyPipe, [[0, cu], [1, src], [2, dst]]));
			pass.dispatchWorkgroups(Math.ceil(count / 64));
		};
		const copyKH = (src: GPUBuffer | BufferSlice, srcByteOff: number, dst: GPUBuffer | BufferSlice, dstByteOff: number) => {
			copyF32(src, srcByteOff >> 2, dst, dstByteOff >> 2, K * H);
		};
		const runGemm = (w: BufferSlice, x: GPUBuffer | BufferSlice, y: GPUBuffer | BufferSlice, rows: number, cols: number, softcap = 0) => {
			if (quantPipe) {
				const qw = this.quantWeights.get(w);
				if (qw) {
					pass.setPipeline(quantPipe);
					const entries: [number, GPUBuffer | BufferSlice][] =
						this.denseFormat === "q6"
							? [[0, gemmU(rows, cols, softcap)], [1, qw.data], [2, qw.hi2!], [3, qw.meta], [4, x], [5, y]]
							: [[0, gemmU(rows, cols, softcap)], [1, qw.data], [2, qw.meta], [3, x], [4, y]];
					pass.setBindGroup(0, this.bg(quantPipe, entries));
					pass.dispatchWorkgroups(Math.ceil(rows / 8));
					return;
				}
			}
			pass.setPipeline(gemmPipe);
			pass.setBindGroup(0, this.bg(gemmPipe, [[0, gemmU(rows, cols, softcap)], [1, w], [2, x], [3, y]]));
			pass.dispatchWorkgroups(Math.ceil(rows / 8));
		};

		// Step 0: embed gather + embed_norm -> A.xCur[0..T-1]
		if (canFastWide && F) {
			pass.setPipeline(this.embedNormPipe);
			pass.setBindGroup(0, this.bg(this.embedNormPipe, [
				[0, embedWideU!],
				[1, F.tokensWide],
				[2, this.embedWeight],
				[3, this.embedNormBf16],
				[4, A.xCur],
			]));
			pass.dispatchWorkgroups(T);
		} else {
			for (let j = 0; j < lanes; j++) {
				pass.setPipeline(this.embedNormPipe);
				pass.setBindGroup(0, this.bg(this.embedNormPipe, [
					[0, embedU],
					[1, lane(A.tokens, j, 256)],
					[2, this.embedWeight],
					[3, this.embedNormBf16],
					[4, lane(A.xCur, j, laneKH)],
				]));
				pass.dispatchWorkgroups(K);
			}
		}

		let numBlocks = 0;
		let numPreBlocks = 0;
		let prevPassIdx = 0;
		let stepIdx = 0;
		for (const step of this.schedule) {
			const si = stepIdx++;
			if (si > 0 && si % stepsPerPiece === 0) {
				// Hand the GPU what is encoded so far, so no single command buffer runs long enough for the macOS watchdog.
				// A failure after this point leaves earlier visits applied; the handler resets the KV on errors.
				pass.end();
				this.device.queue.submit([enc.finish()]);
				enc = this.device.createCommandEncoder({ label: "spec_prefill" });
				const lastPiece = si + stepsPerPiece >= this.schedule.length;
				pass = enc.beginComputePass(
					wantTs && lastPiece ? { timestampWrites: { querySet: this.tsQuerySet!, endOfPassWriteIndex: 1 } } : {},
				);
			}
			const lw = this.layers[step.layerIdx]!;
			const vc = this.visitCaches[step.cacheIdx]!;
			const isMsgPass = step.loopOffset >= 0;
			const atLoopStart = step.visit === cfg.loopStart;
			if (atLoopStart) numPreBlocks = numBlocks;
			const newPass = step.passIdx > prevPassIdx;
			const prevBlockCount = numBlocks - (numPreBlocks + 1);
			if (newPass) {
				numBlocks = numPreBlocks;
				prevPassIdx = step.passIdx;
			}
			const nbAttn = numBlocks;
			const nbMlp = numBlocks + (step.isBoundary ? 1 : 0);
			const use3In = !lw.isSliding || isMsgPass;
			const kConvIdx = step.cacheIdx * 2;
			const vConvIdx = kConvIdx + 1;
			const kvStageBytes = K * nKV * 4;
			const kvStateBytes = 3 * nKV * 4;
			const kStageSlice: BufferSlice = { buffer: this.kvConvStageBuf, offset: kConvIdx * kvStageBytes, size: kvStageBytes };
			const vStageSlice: BufferSlice = { buffer: this.kvConvStageBuf, offset: vConvIdx * kvStageBytes, size: kvStageBytes };
			const kStateSlice: BufferSlice = { buffer: this.kvConvStateBuf, offset: kConvIdx * kvStateBytes, size: kvStateBytes };
			const vStateSlice: BufferSlice = { buffer: this.kvConvStateBuf, offset: vConvIdx * kvStateBytes, size: kvStateBytes };
			const kvStagePair: BufferSlice = { buffer: this.kvConvStageBuf, offset: kConvIdx * kvStageBytes, size: 2 * kvStageBytes };
			const kvStatePair: BufferSlice = { buffer: this.kvConvStateBuf, offset: kConvIdx * kvStateBytes, size: 2 * kvStateBytes };
			const aConvIdx = step.cacheIdx * 2;
			const mConvIdx = aConvIdx + 1;
			const hStageBytes = K * H * 4;
			const hStateBytes = 3 * H * 4;
			const aStageSlice: BufferSlice = { buffer: this.hConvStageBuf, offset: aConvIdx * hStageBytes, size: hStageBytes };
			const mStageSlice: BufferSlice = { buffer: this.hConvStageBuf, offset: mConvIdx * hStageBytes, size: hStageBytes };
			const aStateSlice: BufferSlice = { buffer: this.hConvStateBuf, offset: aConvIdx * hStateBytes, size: hStateBytes };
			const mStateSlice: BufferSlice = { buffer: this.hConvStateBuf, offset: mConvIdx * hStateBytes, size: hStateBytes };
			const qInSlice: BufferSlice = { buffer: this.qkvNormedBuf, offset: 0, size: K * H * 4 };
			const kInSlice: BufferSlice = { buffer: this.qkvNormedBuf, offset: use3In ? blockBytes : 0, size: K * H * 4 };
			const vInSlice: BufferSlice = { buffer: this.qkvNormedBuf, offset: use3In ? 2 * blockBytes : 0, size: K * H * 4 };
			const fusedAttn = fusedAttnPipe ? this.fusedAttnWeights.get(lw) : undefined;
			const cpU = newPass
				? this.getUniform(`cp_${K}_${prevBlockCount + 1}`, (() => {
						const ab = new ArrayBuffer(32);
						new Uint32Array(ab, 0, 7).set([K, maxK, prevBlockCount + 1, numLoop * 4, H, 0, 0]);
						new Float32Array(ab, 28, 1)[0] = cfg.rmsNormEps;
						return ab;
					})())
				: null;
			const Q = lw.isSliding ? 1 : 3;
			const arU = lw.attnQuery === null
				? null
				: this.getUniform(`ar_${K}_${nbAttn + 1}_${Q}_${isMsgPass ? 0 : 1}`, (() => {
						const ab = new ArrayBuffer(32);
						new Uint32Array(ab, 0, 7).set([K, maxK, nbAttn + 1, Q, H, isMsgPass ? 0 : 1, 0]);
						new Float32Array(ab, 28, 1)[0] = cfg.rmsNormEps;
						return ab;
					})());
			const flags3 = (lw.isSliding ? 1 : 0) | (lw.isSliding ? 2 : 0) | (this.messageGateDownPolicy === "stored_bf16" ? 4 : 0);
			const mgU = isMsgPass
				? this.getUniform(`mg3_${K}_${step.loopOffset}_${flags3}`, (() => {
						const ab = new ArrayBuffer(48);
						new Uint32Array(ab, 0, 8).set([K, maxK, 3, H, cfg.gateRank, step.loopOffset * 4 * H, numLoop * 4 * H, flags3]);
						new Float32Array(ab, 32, 1)[0] = cfg.rmsNormEps;
						return ab;
					})())
				: null;
			const arMlpU = this.getUniform(`ar_${K}_${nbMlp + 1}_1_${isMsgPass ? 0 : 1}`, (() => {
				const ab = new ArrayBuffer(32);
				new Uint32Array(ab, 0, 7).set([K, maxK, nbMlp + 1, 1, H, isMsgPass ? 0 : 1, 0]);
				new Float32Array(ab, 28, 1)[0] = cfg.rmsNormEps;
				return ab;
			})());
			const flags1 = 1 | 2 | (this.messageGateDownPolicy === "stored_bf16" ? 4 : 0);
			const mgMlpU = isMsgPass
				? this.getUniform(`mg1_${K}_${step.loopOffset}_${flags1}`, (() => {
						const ab = new ArrayBuffer(48);
						new Uint32Array(ab, 0, 8).set([K, maxK, 1, H, cfg.gateRank, (step.loopOffset * 4 + 3) * H, numLoop * 4 * H, flags1]);
						new Float32Array(ab, 32, 1)[0] = cfg.rmsNormEps;
						return ab;
					})())
				: null;
			const hChunks = Math.ceil(H / 128);
			const rGroups = Math.ceil(cfg.gateRank / 4);

			if (canFastWide && F && (fa2Pipes || this.kv35Pipes) && q4Pipes && bf16WidePipe && msgWide) {
				// 1. T-wide cross-pass, tap capture, AttnRes + optional MessageGate directly into F.qkvNormedWide [3, capT, H]
				//    Uses A.blocksPool / A.prevStates in block-major [maxBlocks, capT, H] layout (zero extra VRAM, zero per-lane loops).
				const blockStrideF32 = capT * H;
				const rTiles16 = Math.ceil(cfg.gateRank / 16);
				const tTiles16 = Math.ceil(T / 16);
				if (atLoopStart) copyF32(A.xCur, 0, A.preX, 0, T * H);
				if (newPass) {
					if (prevBlockCount > 0) {
						copyF32(A.blocksPool, (numPreBlocks + 1) * blockStrideF32, A.prevStates, 0, prevBlockCount * blockStrideF32);
					}
					copyF32(A.xCur, 0, A.prevStates, prevBlockCount * blockStrideF32, T * H);
					const cpWideU = this.getUniform(`w_cp_${T}_${capT}_${prevBlockCount + 1}`, (() => {
						const ab = new ArrayBuffer(32);
						new Uint32Array(ab, 0, 7).set([T, capT, prevBlockCount + 1, numLoop * 4, H, 0, 0]);
						new Float32Array(ab, 28, 1)[0] = cfg.rmsNormEps;
						return ab;
					})());
					pass.setPipeline(this.crossPassPipe);
					pass.setBindGroup(0, this.bg(this.crossPassPipe, [[0, cpWideU], [1, A.prevStates], [2, this.messageQueriesBuf], [3, A.allMessages]]));
					pass.dispatchWorkgroups(numLoop * 4, T);
					copyF32(A.preX, 0, A.xCur, 0, T * H);
				}
				const tapBuf = captureTaps ? A.taps.get(step.visit) : undefined;
				if (tapBuf) copyF32(A.xCur, 0, tapBuf, 0, T * H);

				if (lw.attnQuery === null) {
					pass.setPipeline(this.rmsNormBf16Pipe);
					pass.setBindGroup(0, this.bg(this.rmsNormBf16Pipe, [[0, rmsWideU!], [1, A.xCur], [2, lw.attnNormBf16!], [3, F.qkvNormedWide]]));
					pass.dispatchWorkgroups(T);
				} else {
					const arWideU = this.getUniform(`w_ar_${T}_${capT}_${nbAttn + 1}_${Q}_${isMsgPass ? 0 : 1}`, (() => {
						const ab = new ArrayBuffer(32);
						new Uint32Array(ab, 0, 7).set([T, capT, nbAttn + 1, Q, H, isMsgPass ? 0 : 1, 0]);
						new Float32Array(ab, 28, 1)[0] = cfg.rmsNormEps;
						return ab;
					})());
					if (useWideFastAux) {
						pass.setPipeline(this.attnResCurPipe);
						pass.setBindGroup(0, this.bg(this.attnResCurPipe, [
							[0, arWideU],
							[1, A.blocksPool],
							[2, A.xCur],
							[3, lw.attnQuery!],
							[4, isMsgPass ? this.dummyNormBuf : lw.attnNormF32Buf],
							[5, isMsgPass ? F.qkvMixedWide : F.qkvNormedWide],
						]));
					} else {
						copyF32(A.xCur, 0, A.blocksPool, nbAttn * blockStrideF32, T * H);
						pass.setPipeline(this.attnResPipe);
						pass.setBindGroup(0, this.bg(this.attnResPipe, [
							[0, arWideU],
							[1, A.blocksPool],
							[2, lw.attnQuery!],
							[3, isMsgPass ? this.dummyNormBuf : lw.attnNormF32Buf],
							[4, isMsgPass ? F.qkvMixedWide : F.qkvNormedWide],
						]));
					}
					pass.dispatchWorkgroups(Q, T);
					if (isMsgPass) {
						const mgWideU = this.getUniform(`w_mg3_${T}_${capT}_${step.loopOffset}_${flags3}`, (() => {
							const ab = new ArrayBuffer(48);
							new Uint32Array(ab, 0, 8).set([T, capT, 3, H, cfg.gateRank, step.loopOffset * 4 * H, numLoop * 4 * H, flags3]);
							new Float32Array(ab, 32, 1)[0] = cfg.rmsNormEps;
							return ab;
						})());
						pass.setPipeline(msgWide.prep);
						pass.setBindGroup(0, this.bg(msgWide.prep, [[0, mgWideU], [1, F.qkvMixedWide], [2, A.allMessages], [3, F.msgHmWide]]));
						pass.dispatchWorkgroups(6, T);
						pass.setPipeline(msgWide.down);
						pass.setBindGroup(0, this.bg(msgWide.down, [[0, mgWideU], [1, F.msgHmWide], [2, lw.ctrl3DownBuf!], [3, F.msgZWide]]));
						if (msgWide.usesSg32) pass.dispatchWorkgroups(Math.ceil(cfg.gateRank / 4), Math.ceil(T / 4), 3);
						else pass.dispatchWorkgroups(rTiles16, tTiles16, 3);
						pass.setPipeline(msgWide.upMix);
						pass.setBindGroup(0, this.bg(msgWide.upMix, [[0, mgWideU], [1, F.msgZWide], [2, F.qkvMixedWide], [3, A.allMessages], [4, lw.ctrl3ForgetBuf!], [5, lw.ctrl3GainBuf!], [6, F.qkvNormedWide], [7, F.msgPartialsWide]]));
						pass.dispatchWorkgroups(hChunks, 3, tTiles16);
						const postNorm = useWideFastAux ? msgWide.postNormTiled : msgWide.postNorm;
						pass.setPipeline(postNorm);
						pass.setBindGroup(0, this.bg(postNorm, [[0, mgWideU], [1, F.msgPartialsWide], [2, lw.qkvNormBf16Buf!], [3, F.qkvNormedWide]]));
						pass.dispatchWorkgroups(hChunks, 3, useWideFastAux ? Math.ceil(T / 4) : T);
					}
				}

				// 2. T-wide fused Q4 attention projections + T-wide KV short-conv + exact last-3-row conv commit
				const faW = this.fusedAttnWeights.get(lw)!;
				const faDisp = q4PrefillFusedAttnDispatch({
					layout: faW.layout,
					cols: H,
					numTokens: T,
					xSlot1OffVec4: use3In ? capT * (H >> 2) : 0,
					xSlot2OffVec4: use3In ? 2 * capT * (H >> 2) : 0,
					outOffsetsF32: [0, F.vStageOffF32, ...F.qgrsOutOffsetsF32],
				});
				const faWideU = this.getUniform(`w_fa4_${T}_${capT}_${lw.isSliding ? 1 : 0}_${use3In ? 1 : 0}`, faDisp.uniform);
				pass.setPipeline(q4Pipes.fusedAttnGemm);
				pass.setBindGroup(0, this.bg(q4Pipes.fusedAttnGemm, [[0, faWideU], [1, faW.data], [2, faW.meta], [3, F.qkvNormedWide], [4, F.kvStageWide], [5, F.qgrsWide]]));
				pass.dispatchWorkgroups(faDisp.wgX, faDisp.wgY);

				if (lw.isSliding) {
					pass.setPipeline(this.specPipes.sconvStaticFwd);
					pass.setBindGroup(0, this.bg(this.specPipes.sconvStaticFwd, [[0, kvSconvWideU!], [1, F.kStageSlice], [2, lw.kSconvStaticW!], [3, kStateSlice], [4, F.kConvOutWide]]));
					pass.dispatchWorkgroups(Math.ceil(nKV / 64), T);
					pass.setBindGroup(0, this.bg(this.specPipes.sconvStaticFwd, [[0, kvSconvWideU!], [1, F.vStageSlice], [2, lw.vSconvStaticW!], [3, vStateSlice], [4, F.vConvOutWide]]));
					pass.dispatchWorkgroups(Math.ceil(nKV / 64), T);
				} else {
					pass.setPipeline(this.specPipes.sconvDynamicFwd);
					pass.setBindGroup(0, this.bg(this.specPipes.sconvDynamicFwd, [[0, kvSconvWideU!], [1, F.kStageSlice], [2, lw.kDynStaticW!], [3, F.kDynWSlice], [4, kStateSlice], [5, F.kConvOutWide]]));
					pass.dispatchWorkgroups(Math.ceil(nKV / 64), T);
					pass.setBindGroup(0, this.bg(this.specPipes.sconvDynamicFwd, [[0, kvSconvWideU!], [1, F.vStageSlice], [2, lw.vDynStaticW!], [3, F.vDynWSlice], [4, vStateSlice], [5, F.vConvOutWide]]));
					pass.dispatchWorkgroups(Math.ceil(nKV / 64), T);
				}
				copyF32(F.kStageSlice, (T - 3) * nKV, kStateSlice, 0, 3 * nKV);
				copyF32(F.vStageSlice, (T - 3) * nKV, vStateSlice, 0, 3 * nKV);

				// 3. Attention core: tiled BQ=32 KV35 FA2 for both global & linearized sliding visits (kv35_hadamard) or f16 FA2 -> wo -> attn_sconv -> residual
				if (this.kv35Pipes && kv35Fa2Pipes && F.qPrepWide && F.rPrepWide && F.kv35PrepInWide) {
					const pipes = this.kv35Pipes;
					const prepList = step.isSliding ? kv35SlidePreps! : kv35GlobPreps!;
					const kvDataDst = step.isSliding ? F.slideKv35Data! : vc.slotA;
					const kvMetaDst = step.isSliding ? F.slideKv35Meta! : vc.slotB;
					if (step.isSliding && kv35SlideInU && kv35SlideInCnt > 0) {
						pass.setPipeline(kv35CopyPipe!);
						pass.setBindGroup(0, this.bg(kv35CopyPipe!, [
							[0, kv35SlideInU], [1, vc.slotA], [2, vc.slotB], [3, F.slideKv35Data!], [4, F.slideKv35Meta!],
						]));
						pass.dispatchWorkgroups(kv35SlideInCnt, cfg.numKeyValueHeads);
					}
					for (const gp of prepList) {
						const qOffBytes = gp.tOff * nQ * 4;
						const kvOffBytes = gp.tOff * nKV * 4;
						const rOffBytes = gp.tOff * nR * 4;
						const qChunkBytes = gp.nTok * nQ * 4;
						const kvChunkBytes = gp.nTok * nKV * 4;
						const rChunkBytes = gp.nTok * nR * 4;
						const qOutChunk: BufferSlice = { buffer: F.qPrepWide, offset: qOffBytes, size: qChunkBytes };
						const rOutChunk: BufferSlice = { buffer: F.rPrepWide, offset: rOffBytes, size: rChunkBytes };
						if (useWideFastAux) {
							const qrStart = F.qProjSlice.offset + qOffBytes;
							const qrInChunk: BufferSlice = { buffer: F.qgrsWide, offset: qrStart, size: F.qgrsWide.size - qrStart };
							const kvInChunk: BufferSlice = { buffer: F.kvConvOutWide, offset: kvOffBytes, size: F.kvConvOutWide.size - kvOffBytes };
							pass.setPipeline(pipes.prepSplit);
							pass.setBindGroup(0, this.bg(pipes.prepSplit, [
								[0, gp.prepU], [1, qrInChunk], [2, kvInChunk], [3, lw.prepScalesF32Buf!], [4, qOutChunk], [5, rOutChunk], [6, kvDataDst], [7, kvMetaDst],
							]));
							pass.dispatchWorkgroups(2 * cfg.numAttentionHeads + cfg.numKeyValueHeads, gp.nTok);
						} else {
							const qInChunk: BufferSlice = { buffer: F.qProjSlice.buffer, offset: F.qProjSlice.offset + qOffBytes, size: qChunkBytes };
							const kInChunk: BufferSlice = { buffer: F.kConvOutWide.buffer, offset: F.kConvOutWide.offset + kvOffBytes, size: kvChunkBytes };
							const vInChunk: BufferSlice = { buffer: F.vConvOutWide.buffer, offset: F.vConvOutWide.offset + kvOffBytes, size: kvChunkBytes };
							const rInChunk: BufferSlice = { buffer: F.rProjSlice.buffer, offset: F.rProjSlice.offset + rOffBytes, size: rChunkBytes };
							pass.setPipeline(this.kv35PackPrepPipe!);
							pass.setBindGroup(0, this.bg(this.kv35PackPrepPipe!, [
								[0, gp.packU], [1, qInChunk], [2, kInChunk], [3, vInChunk], [4, rInChunk], [5, F.kv35PrepInWide],
							]));
							pass.dispatchWorkgroups(gp.packWg);
							pass.setPipeline(pipes.prep);
							pass.setBindGroup(0, this.bg(pipes.prep, [
								[0, gp.prepU], [1, F.kv35PrepInWide], [2, lw.prepScalesF32Buf!], [3, qOutChunk], [4, rOutChunk], [5, kvDataDst], [6, kvMetaDst],
							]));
							pass.dispatchWorkgroups(2 * cfg.numAttentionHeads + cfg.numKeyValueHeads, gp.nTok);
						}
					}
					pass.setPipeline(kv35Fa2Pipes.attention);
					pass.setBindGroup(0, this.bg(kv35Fa2Pipes.attention, [
						[0, step.isSliding ? fa2SlideU! : fa2GlobU!],
						[1, F.qPrepWide],
						[2, kvDataDst],
						[3, kvMetaDst],
						[4, F.rPrepWide],
						[5, lw.relTableF32Buf],
						[6, F.sinkProjSlice],
						[7, F.gateProjSlice],
						[8, F.attnOutWide],
					]));
					pass.dispatchWorkgroups(step.isSliding ? fa2SlideWgX : fa2GlobWgX, step.isSliding ? fa2SlideWgY : fa2GlobWgY);
					if (step.isSliding && kv35SlideOutU && kv35SlideOutCnt > 0) {
						pass.setPipeline(kv35CopyPipe!);
						pass.setBindGroup(0, this.bg(kv35CopyPipe!, [
							[0, kv35SlideOutU], [1, F.slideKv35Data!], [2, F.slideKv35Meta!], [3, vc.slotA], [4, vc.slotB],
						]));
						pass.dispatchWorkgroups(kv35SlideOutCnt, cfg.numKeyValueHeads);
					}
				} else {
					const fa2 = fa2Pipes!;
					pass.setPipeline(this.prepQrPipe);
					pass.setBindGroup(0, this.bg(this.prepQrPipe, [[0, step.isSliding ? qrSlideU! : qrGlobU!], [1, F.qProjSlice], [2, F.rProjSlice], [3, lw.qScaleF32Buf], [4, lw.relScaleF32Buf], [5, F.qPrepWide!], [6, F.rPrepWide!]]));
					pass.dispatchWorkgroups(cfg.numAttentionHeads, T);
					if (step.isSliding) {
						if (slIn1U) {
							copyWithU(slIn1U, slIn1Cnt, vc.slotA, F.slideK!);
							copyWithU(slIn1U, slIn1Cnt, vc.slotB, F.slideV!);
						}
						if (slIn2U) {
							copyWithU(slIn2U, slIn2Cnt, vc.slotA, F.slideK!);
							copyWithU(slIn2U, slIn2Cnt, vc.slotB, F.slideV!);
						}
						pass.setPipeline(this.prepKvPipe!);
						pass.setBindGroup(0, this.bg(this.prepKvPipe!, [[0, kvSlideU!], [1, F.kConvOutWide], [2, F.vConvOutWide], [3, F.slideK!], [4, F.slideV!]]));
						pass.dispatchWorkgroups(cfg.numKeyValueHeads, T);
						pass.setPipeline(fa2.attention);
						pass.setBindGroup(0, this.bg(fa2.attention, [[0, fa2SlideU!], [1, F.qPrepWide!], [2, F.slideK!], [3, F.slideV!], [4, F.rPrepWide!], [5, lw.relTableF32Buf], [6, F.sinkProjSlice], [7, F.gateProjSlice], [8, F.attnOutWide]]));
						pass.dispatchWorkgroups(fa2SlideWgX, fa2SlideWgY);
						if (slOut1U) {
							copyWithU(slOut1U, slOut1Cnt, F.slideK!, vc.slotA);
							copyWithU(slOut1U, slOut1Cnt, F.slideV!, vc.slotB);
						}
						if (slOut2U) {
							copyWithU(slOut2U, slOut2Cnt, F.slideK!, vc.slotA);
							copyWithU(slOut2U, slOut2Cnt, F.slideV!, vc.slotB);
						}
					} else {
						pass.setPipeline(this.prepKvPipe!);
						pass.setBindGroup(0, this.bg(this.prepKvPipe!, [[0, kvGlobU!], [1, F.kConvOutWide], [2, F.vConvOutWide], [3, vc.slotA], [4, vc.slotB]]));
						pass.dispatchWorkgroups(cfg.numKeyValueHeads, T);
						pass.setPipeline(fa2.attention);
						pass.setBindGroup(0, this.bg(fa2.attention, [[0, fa2GlobU!], [1, F.qPrepWide!], [2, vc.slotA], [3, vc.slotB], [4, F.rPrepWide!], [5, lw.relTableF32Buf], [6, F.sinkProjSlice], [7, F.gateProjSlice], [8, F.attnOutWide]]));
						pass.dispatchWorkgroups(fa2GlobWgX, fa2GlobWgY);
					}
				}

				const woQ4 = this.quantWeights.get(lw.wo)!;
				pass.setPipeline(q4Pipes.gemm);
				pass.setBindGroup(0, this.bg(q4Pipes.gemm, [[0, woWideU!], [1, woQ4.data], [2, woQ4.meta], [3, F.attnOutWide], [4, F.hConvStageWide]]));
				pass.dispatchWorkgroups(woWideWgX, woWideWgY);
				if (attnStripPipe && attnStripAddU && attnStripNoAddU) {
					if (step.isBoundary) {
						copyF32(A.xCur, 0, A.blocksPool, nbAttn * blockStrideF32, T * H);
					}
					pass.setPipeline(attnStripPipe);
					pass.setBindGroup(0, this.bg(attnStripPipe, [
						[0, step.isBoundary ? attnStripNoAddU : attnStripAddU],
						[1, F.hConvStageWide],
						[2, lw.attnSconvW],
						[3, A.xCur],
						[4, aStateSlice],
						[5, A.residual],
					]));
					pass.dispatchWorkgroups(attnStripWgX, attnStripWgY);
				} else {
					pass.setPipeline(this.specPipes.sconvStaticFwd);
					pass.setBindGroup(0, this.bg(this.specPipes.sconvStaticFwd, [[0, hSconvWideU!], [1, F.hConvStageWide], [2, lw.attnSconvW], [3, aStateSlice], [4, F.hConvOutWide]]));
					pass.dispatchWorkgroups(Math.ceil(H / 64), T);
					copyF32(F.hConvStageWide, (T - 3) * H, aStateSlice, 0, 3 * H);

					if (step.isBoundary) {
						copyF32(A.xCur, 0, A.blocksPool, nbAttn * blockStrideF32, T * H);
						copyF32(F.hConvOutWide, 0, A.residual, 0, T * H);
					} else if (useWideFastAux) {
						pass.setPipeline(this.addVec4Pipe);
						pass.setBindGroup(0, this.bg(this.addVec4Pipe, [[0, addWideHU!], [1, F.hConvOutWide], [2, A.xCur], [3, A.residual]]));
						pass.dispatchWorkgroups(Math.ceil(((T * H) >> 2) / 128));
					} else {
						pass.setPipeline(this.addPipe);
						pass.setBindGroup(0, this.bg(this.addPipe, [[0, addWideHU!], [1, F.hConvOutWide], [2, A.xCur], [3, A.residual]]));
						pass.dispatchWorkgroups(Math.ceil((T * H) / 64));
					}
				}

				// 4. T-wide MLP input (AttnRes + optional MessageGate) -> T-wide tiled BF16 router GEMM
				const arMlpWideU = this.getUniform(`w_ar_${T}_${capT}_${nbMlp + 1}_1_${isMsgPass ? 0 : 1}`, (() => {
					const ab = new ArrayBuffer(32);
					new Uint32Array(ab, 0, 7).set([T, capT, nbMlp + 1, 1, H, isMsgPass ? 0 : 1, 0]);
					new Float32Array(ab, 28, 1)[0] = cfg.rmsNormEps;
					return ab;
				})());
				if (useWideFastAux) {
					pass.setPipeline(this.attnResCurPipe);
					pass.setBindGroup(0, this.bg(this.attnResCurPipe, [
						[0, arMlpWideU],
						[1, A.blocksPool],
						[2, A.residual],
						[3, lw.mlpQuery],
						[4, isMsgPass ? this.dummyNormBuf : lw.mlpNormF32Buf],
						[5, isMsgPass ? F.qkvMixedWide : A.mlpIn],
					]));
				} else {
					copyF32(A.residual, 0, A.blocksPool, nbMlp * blockStrideF32, T * H);
					pass.setPipeline(this.attnResPipe);
					pass.setBindGroup(0, this.bg(this.attnResPipe, [
						[0, arMlpWideU],
						[1, A.blocksPool],
						[2, lw.mlpQuery],
						[3, isMsgPass ? this.dummyNormBuf : lw.mlpNormF32Buf],
						[4, isMsgPass ? F.qkvMixedWide : A.mlpIn],
					]));
				}
				pass.dispatchWorkgroups(1, T);
				if (isMsgPass) {
					const mgMlpWideU = this.getUniform(`w_mg1_${T}_${capT}_${step.loopOffset}_${flags1}`, (() => {
						const ab = new ArrayBuffer(48);
						new Uint32Array(ab, 0, 8).set([T, capT, 1, H, cfg.gateRank, (step.loopOffset * 4 + 3) * H, numLoop * 4 * H, flags1]);
						new Float32Array(ab, 32, 1)[0] = cfg.rmsNormEps;
						return ab;
					})());
					pass.setPipeline(msgWide.prep);
					pass.setBindGroup(0, this.bg(msgWide.prep, [[0, mgMlpWideU], [1, F.qkvMixedWide], [2, A.allMessages], [3, F.msgHmWide]]));
					pass.dispatchWorkgroups(2, T);
					pass.setPipeline(msgWide.down);
					pass.setBindGroup(0, this.bg(msgWide.down, [[0, mgMlpWideU], [1, F.msgHmWide], [2, lw.ctrlMlpDownBuf!], [3, F.msgZWide]]));
					if (msgWide.usesSg32) pass.dispatchWorkgroups(Math.ceil(cfg.gateRank / 4), Math.ceil(T / 4), 1);
					else pass.dispatchWorkgroups(rTiles16, tTiles16, 1);
					pass.setPipeline(msgWide.upMix);
					pass.setBindGroup(0, this.bg(msgWide.upMix, [[0, mgMlpWideU], [1, F.msgZWide], [2, F.qkvMixedWide], [3, A.allMessages], [4, lw.ctrlMlpForgetBuf!], [5, lw.ctrlMlpGainBuf!], [6, A.mlpIn], [7, F.msgPartialsWide]]));
					pass.dispatchWorkgroups(hChunks, 1, tTiles16);
					const postNorm = useWideFastAux ? msgWide.postNormTiled : msgWide.postNorm;
					pass.setPipeline(postNorm);
					pass.setBindGroup(0, this.bg(postNorm, [[0, mgMlpWideU], [1, F.msgPartialsWide], [2, lw.mlpNormBf16], [3, A.mlpIn]]));
					pass.dispatchWorkgroups(hChunks, 1, useWideFastAux ? Math.ceil(T / 4) : T);
				}
				if (routerSgPipe) {
					pass.setPipeline(routerSgPipe);
					pass.setBindGroup(0, this.bg(routerSgPipe, [[0, routerWideGemmU!], [1, lw.routerWeight], [2, A.mlpIn], [3, A.routerLogits]]));
					pass.dispatchWorkgroups(Math.ceil(E / 4), Math.ceil(T / 8));
				} else {
					pass.setPipeline(bf16WidePipe);
					pass.setBindGroup(0, this.bg(bf16WidePipe, [[0, routerWideGemmU!], [1, lw.routerWeight], [2, A.mlpIn], [3, A.routerLogits]]));
					pass.dispatchWorkgroups(Math.ceil(E / GEMM_BM), Math.ceil(T / GEMM_BN));
				}
			} else {
				for (let j = 0; j < lanes; j++) {
					const xCur = lane(A.xCur, j, laneKH);
					const pool = lane(A.blocksPool, j, poolBytes);
					const prevSt = lane(A.prevStates, j, poolBytes);
					const msgs = lane(A.allMessages, j, msgBytes);
					const mlpIn = lane(A.mlpIn, j, laneKH);
					const preX = lane(A.preX, j, laneKH);
					const residual = lane(A.residual, j, laneKH);
					if (atLoopStart) copyKH(xCur, 0, preX, 0);
					if (newPass) {
						if (prevBlockCount > 0) {
							copyF32(pool, ((numPreBlocks + 1) * blockBytes) >> 2, prevSt, 0, (prevBlockCount * blockBytes) >> 2);
						}
						copyKH(xCur, 0, prevSt, prevBlockCount * blockBytes);
						pass.setPipeline(this.crossPassPipe);
						pass.setBindGroup(0, this.bg(this.crossPassPipe, [[0, cpU!], [1, prevSt], [2, this.messageQueriesBuf], [3, msgs]]));
						pass.dispatchWorkgroups(numLoop * 4, K);
						copyKH(preX, 0, xCur, 0);
					}
					if (captureTaps) {
						const tapBuf = A.taps.get(step.visit);
						if (tapBuf) copyKH(xCur, 0, lane(tapBuf, j, laneKH), 0);
					}

					// 1. Attention input (AttnRes + optional MessageGate + RMSNorm) -> qkvNormedBuf
					if (lw.attnQuery === null) {
						pass.setPipeline(this.rmsNormBf16Pipe);
						pass.setBindGroup(0, this.bg(this.rmsNormBf16Pipe, [[0, rmsU], [1, xCur], [2, lw.attnNormBf16!], [3, this.qkvNormedBuf]]));
						pass.dispatchWorkgroups(K);
					} else {
						copyKH(xCur, 0, pool, nbAttn * blockBytes);
						pass.setPipeline(this.attnResPipe);
						pass.setBindGroup(0, this.bg(this.attnResPipe, [
							[0, arU!],
							[1, pool],
							[2, lw.attnQuery!],
							[3, isMsgPass ? this.dummyNormBuf : lw.attnNormF32Buf],
							[4, isMsgPass ? this.qkvMixedBuf : this.qkvNormedBuf],
						]));
						pass.dispatchWorkgroups(Q, K);
						if (isMsgPass) {
							pass.setPipeline(this.msgPrepPipe);
							pass.setBindGroup(0, this.bg(this.msgPrepPipe, [[0, mgU!], [1, this.qkvMixedBuf], [2, msgs], [3, this.msgHmBuf]]));
							pass.dispatchWorkgroups(6, K);
							pass.setPipeline(msgDownActivePipe);
							pass.setBindGroup(0, this.bg(msgDownActivePipe, [[0, mgU!], [1, this.msgHmBuf], [2, lw.ctrl3DownBuf!], [3, this.msgZBuf]]));
							pass.dispatchWorkgroups(useSplitMsgDown ? cfg.gateRank : rGroups, 3, useKMsgDown ? 1 : K);
							pass.setPipeline(this.msgUpMixPipe);
							pass.setBindGroup(0, this.bg(this.msgUpMixPipe, [[0, mgU!], [1, this.msgZBuf], [2, this.qkvMixedBuf], [3, msgs], [4, lw.ctrl3ForgetBuf!], [5, lw.ctrl3GainBuf!], [6, this.qkvNormedBuf], [7, this.msgPartialsBuf]]));
							pass.dispatchWorkgroups(hChunks, 3, K);
							pass.setPipeline(this.msgPostNormPipe);
							pass.setBindGroup(0, this.bg(this.msgPostNormPipe, [[0, mgU!], [1, this.msgPartialsBuf], [2, lw.qkvNormBf16Buf!], [3, this.qkvNormedBuf]]));
							pass.dispatchWorkgroups(hChunks, 3, K);
						}
					}

					// 2. Attention projections + KV short-conv (committed per lane so the next lane sees this lane's inputs)
					if (fusedAttn && fusedAttnPipe) {
						const ly = fusedAttn.layout;
						const cols4 = H >> 2;
						const [qOff, gateOff, rOff, sinkOff, kDynOff, vDynOff] = this.qgrsOutOffsetsF32;
						const faU = this.getUniform(
							`fa_${K}_${step.cacheIdx}_${lw.isSliding ? 1 : 0}_${use3In ? 1 : 0}`,
							new Uint32Array([
								ly.totalRows, H, use3In ? maxK * cols4 : 0, use3In ? 2 * maxK * cols4 : 0,
								ly.starts[0], ly.starts[1], ly.starts[2], ly.starts[3], ly.starts[4], ly.starts[5], ly.starts[6], ly.starts[7],
								ly.rows[0], ly.rows[1], ly.rows[2], ly.rows[3], ly.rows[4], ly.rows[5], ly.rows[6], ly.rows[7],
								kConvIdx * K * nKV, vConvIdx * K * nKV, qOff, gateOff, rOff, sinkOff, kDynOff, vDynOff,
							]),
						);
						pass.setPipeline(fusedAttnPipe);
						const entries: [number, GPUBuffer | BufferSlice][] =
							this.denseFormat === "q6"
								? [[0, faU], [1, fusedAttn.data], [2, fusedAttn.hi2!], [3, fusedAttn.meta], [4, this.qkvNormedBuf], [5, this.kvConvStageBuf], [6, this.fusedQgrsOutBuf]]
								: [[0, faU], [1, fusedAttn.data], [2, fusedAttn.meta], [3, this.qkvNormedBuf], [4, this.kvConvStageBuf], [5, this.fusedQgrsOutBuf]];
						pass.setBindGroup(0, this.bg(fusedAttnPipe, entries));
						pass.dispatchWorkgroups(ly.totalRows >> 3);
					} else {
						runGemm(lw.wq, qInSlice, this.qProjSlice, nQ, H);
						runGemm(lw.wGate, qInSlice, this.gateProjSlice, nQ, H);
						runGemm(lw.wr, qInSlice, this.rProjSlice, nR, H);
						runGemm(lw.wSink, qInSlice, this.sinkProjSlice, cfg.numAttentionHeads, H);
						runGemm(lw.wk, kInSlice, kStageSlice, nKV, H);
						runGemm(lw.wv, vInSlice, vStageSlice, nKV, H);
					}
					if (lw.isSliding) {
						pass.setPipeline(this.specPipes.sconvStaticFwd);
						pass.setBindGroup(0, this.bg(this.specPipes.sconvStaticFwd, [[0, kvSconvU], [1, kStageSlice], [2, lw.kSconvStaticW!], [3, kStateSlice], [4, this.kConvOutBuf]]));
						pass.dispatchWorkgroups(Math.ceil(nKV / 64), K);
						pass.setBindGroup(0, this.bg(this.specPipes.sconvStaticFwd, [[0, kvSconvU], [1, vStageSlice], [2, lw.vSconvStaticW!], [3, vStateSlice], [4, this.vConvOutBuf]]));
						pass.dispatchWorkgroups(Math.ceil(nKV / 64), K);
					} else {
						if (!fusedAttn) {
							runGemm(lw.kDynProj!, kInSlice, this.kDynWSlice, cfg.numKeyValueHeads * cfg.sconvKernelSize, H);
							runGemm(lw.vDynProj!, vInSlice, this.vDynWSlice, cfg.numKeyValueHeads * cfg.sconvKernelSize, H);
						}
						pass.setPipeline(this.specPipes.sconvDynamicFwd);
						pass.setBindGroup(0, this.bg(this.specPipes.sconvDynamicFwd, [[0, kvSconvU], [1, kStageSlice], [2, lw.kDynStaticW!], [3, this.kDynWSlice], [4, kStateSlice], [5, this.kConvOutBuf]]));
						pass.dispatchWorkgroups(Math.ceil(nKV / 64), K);
						pass.setBindGroup(0, this.bg(this.specPipes.sconvDynamicFwd, [[0, kvSconvU], [1, vStageSlice], [2, lw.vDynStaticW!], [3, this.vDynWSlice], [4, vStateSlice], [5, this.vConvOutBuf]]));
						pass.dispatchWorkgroups(Math.ceil(nKV / 64), K);
					}
					pass.setPipeline(this.specPipes.sconvCommit);
					pass.setBindGroup(0, this.bg(this.specPipes.sconvCommit, [[0, commitKvU], [1, A.commitAll], [2, kvStagePair], [3, kvStatePair]]));
					pass.dispatchWorkgroups(Math.ceil(nKV / 64), 2);

					// 3. Attention core for this lane's 8 positions: prep Q/R, write K/V, causal flash attention, wo -> attn_sconv
					const lanePos = basePos + j * K;
					const seqLen = lanePos + K;
					const window = step.isSliding ? cfg.slidingWindowSize : 0;
					const relExtent = step.isSliding ? cfg.slidingWindowSize : cfg.relExtent;
					const span = verifyAttentionSpan({ seqLen, numQueries: K, window, ring: vc.ring, relExtent: lw.relExtent }, CHUNK);
					const qrAb = new ArrayBuffer(32);
					new Uint32Array(qrAb, 0, 4).set([K, cfg.numAttentionHeads, lanePos, step.isSliding ? 0 : 1]);
					new Float32Array(qrAb, 16, 4).set([cfg.qkL2ClipThreshold, cfg.relL2ClipThreshold, cfg.logScalingAlpha, cfg.logScalingNFloor]);
					const qrU = this.getUniform(`w_qr_${j}_${step.isSliding ? 1 : 0}`, qrAb, true);
					const kvAb = new ArrayBuffer(32);
					new Uint32Array(kvAb, 0, 4).set([K, cfg.numKeyValueHeads, lanePos, vc.ring]);
					new Float32Array(kvAb, 16, 4).set([cfg.qkL2ClipThreshold, cfg.rmsNormEps, 0, 0]);
					const kvU = this.getUniform(`w_kv_${j}_${vc.ring}`, kvAb, true);
					const atU = this.getUniform(
						`w_at_${j}_${step.isSliding ? 1 : 0}_${vc.ring}`,
						verifyAttentionParams({ seqLen, numQueries: K, window, ring: vc.ring, relExtent, useSink: true, useGate: true }, cfg.numKeyValueHeads, CHUNK),
						true,
					);
					if (this.kv35Pipes) {
						const pipes = this.kv35Pipes;
						const prepU = this.getUniform(
							`w_kv35_prep_${j}_${step.isSliding ? 1 : 0}`,
							kv35MultiPrepParams(
								Array.from({ length: K }, (_, t) => ({
									numHeads: cfg.numAttentionHeads,
									kvHeads: cfg.numKeyValueHeads,
									position: lanePos + t,
									ring: vc.ring,
									logScaling: !step.isSliding,
									qkClip: cfg.qkL2ClipThreshold,
									relClip: cfg.relL2ClipThreshold,
									rmsEps: cfg.rmsNormEps,
									logAlpha: cfg.logScalingAlpha,
									logNFloor: cfg.logScalingNFloor,
								})),
								{ inStride: nQ + 2 * nKV + nR, qStride: nQ, rStride: nR },
							),
							true,
						);
						const attnU = this.getUniform(
							`w_kv35_at_${j}_${step.isSliding ? 1 : 0}_${vc.ring}`,
							kv35MultiAttnParams(
								Array.from({ length: K }, (_, t) => ({
									seqLen: lanePos + t + 1,
									window,
									ring: vc.ring,
									relExtent,
									useSink: true,
									useGate: true,
								})),
								{
									kvHeads: cfg.numKeyValueHeads,
									numHeads: cfg.numAttentionHeads,
									qStride: nQ,
									rStride: nR,
									outStride: nQ,
									gateStride: nQ,
									sinkStride: cfg.numAttentionHeads,
									chunk: CHUNK,
								},
							).params,
							true,
						);
						const packU = this.getUniform(`kv35_pack_${K}_${nQ}_${nKV}_${nR}`, new Uint32Array([K, nQ, nKV, nR]));
						pass.setPipeline(this.kv35PackPrepPipe!);
						pass.setBindGroup(0, this.bg(this.kv35PackPrepPipe!, [
							[0, packU], [1, this.qProjSlice], [2, this.kConvOutBuf], [3, this.vConvOutBuf], [4, this.rProjSlice], [5, this.kv35PrepInBuf!],
						]));
						pass.dispatchWorkgroups(Math.ceil((K * (nQ + 2 * nKV + nR)) / 64));
						pass.setPipeline(pipes.prep);
						pass.setBindGroup(0, this.bg(pipes.prep, [
							[0, prepU], [1, this.kv35PrepInBuf!], [2, lw.prepScalesF32Buf!], [3, this.qPrepBuf], [4, this.rPrepBuf], [5, vc.slotA], [6, vc.slotB],
						]));
						pass.dispatchWorkgroups(2 * cfg.numAttentionHeads + cfg.numKeyValueHeads, K);
						pass.setPipeline(pipes.partial);
						pass.setBindGroup(0, this.bg(pipes.partial, [
							[0, attnU], [1, this.qPrepBuf], [2, vc.slotA], [3, vc.slotB], [4, this.pmBuf], [5, this.plBuf], [6, this.poBuf], [7, this.rPrepBuf], [8, lw.relTableF32Buf],
						]));
						pass.dispatchWorkgroups(cfg.numKeyValueHeads, span.chunks, K);
						pass.setPipeline(pipes.combine);
						pass.setBindGroup(0, this.bg(pipes.combine, [
							[0, attnU], [4, this.pmBuf], [5, this.plBuf], [6, this.poBuf], [7, this.attnOutBuf], [8, this.sinkProjSlice], [9, this.gateProjSlice],
						]));
						pass.dispatchWorkgroups(cfg.numAttentionHeads, K);
					} else {
					pass.setPipeline(this.prepQrPipe);
					pass.setBindGroup(0, this.bg(this.prepQrPipe, [[0, qrU], [1, this.qProjSlice], [2, this.rProjSlice], [3, lw.qScaleF32Buf], [4, lw.relScaleF32Buf], [5, this.qPrepBuf], [6, this.rPrepBuf]]));
					pass.dispatchWorkgroups(cfg.numAttentionHeads, K);
					pass.setPipeline(this.prepKvPipe!);
					pass.setBindGroup(0, this.bg(this.prepKvPipe!, [[0, kvU], [1, this.kConvOutBuf], [2, this.vConvOutBuf], [3, vc.slotA], [4, vc.slotB]]));
					pass.dispatchWorkgroups(cfg.numKeyValueHeads, K);
					pass.setPipeline(this.verifyPartialPipe!);
					pass.setBindGroup(0, this.bg(this.verifyPartialPipe!, [[0, atU], [1, this.qPrepBuf], [2, vc.slotA], [3, vc.slotB], [4, this.pmBuf], [5, this.plBuf], [6, this.poBuf], [7, this.rPrepBuf], [8, lw.relTableF32Buf]]));
					pass.dispatchWorkgroups(cfg.numKeyValueHeads, span.chunks, Math.ceil(K / 2));
					pass.setPipeline(this.verifyCombinePipe!);
					pass.setBindGroup(0, this.bg(this.verifyCombinePipe!, [[0, atU], [1, this.pmBuf], [2, this.plBuf], [3, this.poBuf], [4, this.attnOutBuf], [5, this.sinkProjSlice], [6, this.gateProjSlice]]));
					pass.dispatchWorkgroups(cfg.numAttentionHeads, K);
					}
					runGemm(lw.wo, this.attnOutBuf, aStageSlice, H, nQ);
					pass.setPipeline(this.specPipes.sconvStaticFwd);
					pass.setBindGroup(0, this.bg(this.specPipes.sconvStaticFwd, [[0, hSconvU], [1, aStageSlice], [2, lw.attnSconvW], [3, aStateSlice], [4, this.xTmpBuf]]));
					pass.dispatchWorkgroups(Math.ceil(H / 64), K);
					pass.setPipeline(this.specPipes.sconvCommit);
					pass.setBindGroup(0, this.bg(this.specPipes.sconvCommit, [[0, commitHU], [1, A.commitAll], [2, aStageSlice], [3, aStateSlice]]));
					pass.dispatchWorkgroups(Math.ceil(H / 64), 1);

					// Block boundary push or residual add -> residual[lane]
					if (step.isBoundary) {
						copyKH(xCur, 0, pool, nbAttn * blockBytes);
						copyKH(this.xTmpBuf, 0, residual, 0);
					} else {
						pass.setPipeline(this.addPipe);
						pass.setBindGroup(0, this.bg(this.addPipe, [[0, addHU], [1, this.xTmpBuf], [2, xCur], [3, residual]]));
						pass.dispatchWorkgroups(Math.ceil((K * H) / 64));
					}

					// 4. MLP input (AttnRes + optional MessageGate + RMSNorm) -> mlpIn[lane]; router logits -> routerLogits[lane]
					copyKH(residual, 0, pool, nbMlp * blockBytes);
					pass.setPipeline(this.attnResPipe);
					pass.setBindGroup(0, this.bg(this.attnResPipe, [
						[0, arMlpU],
						[1, pool],
						[2, lw.mlpQuery],
						[3, isMsgPass ? this.dummyNormBuf : lw.mlpNormF32Buf],
						[4, isMsgPass ? this.qkvMixedBuf : mlpIn],
					]));
					pass.dispatchWorkgroups(1, K);
					if (isMsgPass) {
						pass.setPipeline(this.msgPrepPipe);
						pass.setBindGroup(0, this.bg(this.msgPrepPipe, [[0, mgMlpU!], [1, this.qkvMixedBuf], [2, msgs], [3, this.msgHmBuf]]));
						pass.dispatchWorkgroups(2, K);
						pass.setPipeline(msgDownActivePipe);
						pass.setBindGroup(0, this.bg(msgDownActivePipe, [[0, mgMlpU!], [1, this.msgHmBuf], [2, lw.ctrlMlpDownBuf!], [3, this.msgZBuf]]));
						pass.dispatchWorkgroups(useSplitMsgDown ? cfg.gateRank : rGroups, 1, useKMsgDown ? 1 : K);
						pass.setPipeline(this.msgUpMixPipe);
						pass.setBindGroup(0, this.bg(this.msgUpMixPipe, [[0, mgMlpU!], [1, this.msgZBuf], [2, this.qkvMixedBuf], [3, msgs], [4, lw.ctrlMlpForgetBuf!], [5, lw.ctrlMlpGainBuf!], [6, mlpIn], [7, this.msgPartialsBuf]]));
						pass.dispatchWorkgroups(hChunks, 1, K);
						pass.setPipeline(this.msgPostNormPipe);
						pass.setBindGroup(0, this.bg(this.msgPostNormPipe, [[0, mgMlpU!], [1, this.msgPartialsBuf], [2, lw.mlpNormBf16], [3, mlpIn]]));
						pass.dispatchWorkgroups(hChunks, 1, K);
					}
					runGemm(lw.routerWeight, mlpIn, lane(A.routerLogits, j, K * E * 4), E, H);
				}
			}

			// 5. Routed experts for all T tokens at once: top-K, one tile plan, one gate_up + down pass.
			pass.setPipeline(routerTopKActivePipe);
			pass.setBindGroup(0, this.bg(routerTopKActivePipe, [[0, routerWideU], [1, A.routerLogits], [2, lw.routerBias], [3, A.routeIds], [4, A.routeWeights]]));
			pass.dispatchWorkgroups(T);
			pass.setPipeline(buildTilesActivePipe);
			pass.setBindGroup(0, this.bg(buildTilesActivePipe, [[0, planU], [1, A.routeIds], [2, A.tiles], [3, A.indGateUp], [4, A.indDown]]));
			pass.dispatchWorkgroups(1);
			// Q3 routed experts: default TILE_M=8 q3_kstep, or opt-in 2D shared-memory vec4<f16> BK=64 (TILE_M=8/32).
			if (!lw.q3W13 || !lw.q3W2) throw new Error(`Missing Q3_G64 expert weights on layer ${step.layerIdx}`);
			const q3GuPipe = q3PrefillPipes ? (useQ3PrefillM32 ? q3PrefillPipes.gateUpM32 : q3PrefillPipes.gateUpM8) : (rows4Pipes ?? moePipes).gateUp;
			const q3DnPipe = q3PrefillPipes ? (useQ3PrefillM32 ? q3PrefillPipes.downM32 : q3PrefillPipes.downM8) : (rows4Pipes ?? moePipes).down;
			pass.setPipeline(q3GuPipe);
			pass.setBindGroup(0, this.bg(q3GuPipe, [[0, lw.q3W13.lo], [1, lw.q3W13.hi], [2, lw.q3W13.scales], [3, A.mlpIn], [4, A.moeMid], [5, guU], [6, A.tiles]]));
			pass.dispatchWorkgroupsIndirect(A.indGateUp, 0);
			pass.setPipeline(q3DnPipe);
			pass.setBindGroup(0, this.bg(q3DnPipe, [[0, lw.q3W2.lo], [1, lw.q3W2.hi], [2, lw.q3W2.scales], [3, A.moeMid], [4, A.moePair], [5, dnU], [6, A.tiles], [7, A.routeWeights]]));
			pass.dispatchWorkgroupsIndirect(A.indDown, 0);

			// 6. Reduce top-K expert rows -> mlp_sconv (committed) -> residual add -> xCur
			if (canFastWide && F) {
				if (moeStripPipe && moeStripU) {
					pass.setPipeline(moeStripPipe);
					pass.setBindGroup(0, this.bg(moeStripPipe, [
						[0, moeStripU],
						[1, A.moePair],
						[2, lw.mlpSconvW],
						[3, A.residual],
						[4, mStateSlice],
						[5, A.xCur],
					]));
					pass.dispatchWorkgroups(moeStripWgX, moeStripWgY);
				} else {
					pass.setPipeline(moePipes.reduceTokens);
					pass.setBindGroup(0, this.bg(moePipes.reduceTokens, [[0, moeRedWideU!], [1, A.moePair], [2, F.hConvStageWide]]));
					pass.dispatchWorkgroups(Math.ceil(H / 64), T);
					pass.setPipeline(this.specPipes.sconvStaticFwd);
					pass.setBindGroup(0, this.bg(this.specPipes.sconvStaticFwd, [[0, hSconvWideU!], [1, F.hConvStageWide], [2, lw.mlpSconvW], [3, mStateSlice], [4, F.hConvOutWide]]));
					pass.dispatchWorkgroups(Math.ceil(H / 64), T);
					copyF32(F.hConvStageWide, (T - 3) * H, mStateSlice, 0, 3 * H);
					if (useWideFastAux) {
						pass.setPipeline(this.addVec4Pipe);
						pass.setBindGroup(0, this.bg(this.addVec4Pipe, [[0, addWideHU!], [1, F.hConvOutWide], [2, A.residual], [3, A.xCur]]));
						pass.dispatchWorkgroups(Math.ceil(((T * H) >> 2) / 128));
					} else {
						pass.setPipeline(this.addPipe);
						pass.setBindGroup(0, this.bg(this.addPipe, [[0, addWideHU!], [1, F.hConvOutWide], [2, A.residual], [3, A.xCur]]));
						pass.dispatchWorkgroups(Math.ceil((T * H) / 64));
					}
				}
			} else {
				const pairLaneBytes = K * topK * H * 4;
				for (let j = 0; j < lanes; j++) {
					pass.setPipeline(moePipes.reduceTokens);
					pass.setBindGroup(0, this.bg(moePipes.reduceTokens, [[0, moeRedU], [1, lane(A.moePair, j, pairLaneBytes)], [2, mStageSlice]]));
					pass.dispatchWorkgroups(Math.ceil(H / 64), K);
					pass.setPipeline(this.specPipes.sconvStaticFwd);
					pass.setBindGroup(0, this.bg(this.specPipes.sconvStaticFwd, [[0, hSconvU], [1, mStageSlice], [2, lw.mlpSconvW], [3, mStateSlice], [4, this.xTmpBuf]]));
					pass.dispatchWorkgroups(Math.ceil(H / 64), K);
					pass.setPipeline(this.specPipes.sconvCommit);
					pass.setBindGroup(0, this.bg(this.specPipes.sconvCommit, [[0, commitHU], [1, A.commitAll], [2, mStageSlice], [3, mStateSlice]]));
					pass.dispatchWorkgroups(Math.ceil(H / 64), 1);
					pass.setPipeline(this.addPipe);
					pass.setBindGroup(0, this.bg(this.addPipe, [[0, addHU], [1, this.xTmpBuf], [2, lane(A.residual, j, laneKH)], [3, lane(A.xCur, j, laneKH)]]));
					pass.dispatchWorkgroups(Math.ceil((K * H) / 64));
				}
			}
			numBlocks = nbMlp;
		}

		// Final block AttnRes + final RMSNorm (tap 48); unembed + argmax only when `!skipLogits`.
		const totalV = logicalVisits(cfg);
		const finTap = captureTaps ? A.taps.get(totalV) : undefined;
		if (finTap || !skipLogits) {
			if (canFastWide && F) {
				const arFinWideU = this.getUniform(`w_ar_${T}_${capT}_${numBlocks + 1}_1_1`, (() => {
					const ab = new ArrayBuffer(32);
					new Uint32Array(ab, 0, 7).set([T, capT, numBlocks + 1, 1, H, 1, 0]);
					new Float32Array(ab, 28, 1)[0] = cfg.rmsNormEps;
					return ab;
				})());
				const finDst = finTap ?? F.hConvOutWide;
				if (useWideFastAux) {
					pass.setPipeline(this.attnResCurPipe);
					pass.setBindGroup(0, this.bg(this.attnResCurPipe, [[0, arFinWideU], [1, A.blocksPool], [2, A.xCur], [3, this.outputQuery], [4, this.finalNormF32Buf], [5, finDst]]));
				} else {
					copyF32(A.xCur, 0, A.blocksPool, numBlocks * capT * H, T * H);
					pass.setPipeline(this.attnResPipe);
					pass.setBindGroup(0, this.bg(this.attnResPipe, [[0, arFinWideU], [1, A.blocksPool], [2, this.outputQuery], [3, this.finalNormF32Buf], [4, finDst]]));
				}
				pass.dispatchWorkgroups(1, T);
				if (!skipLogits) {
					copyF32(finDst, (T - K) * H, this.finalHiddenBuf, 0, K * H);
				}
			} else {
				const arFinU = this.getUniform(`ar_${K}_${numBlocks + 1}_1_1`, (() => {
					const ab = new ArrayBuffer(32);
					new Uint32Array(ab, 0, 7).set([K, maxK, numBlocks + 1, 1, H, 1, 0]);
					new Float32Array(ab, 28, 1)[0] = cfg.rmsNormEps;
					return ab;
				})());
				const jStart = finTap ? 0 : lanes - 1;
				for (let j = jStart; j < lanes; j++) {
					const pool = lane(A.blocksPool, j, poolBytes);
					copyKH(lane(A.xCur, j, laneKH), 0, pool, numBlocks * blockBytes);
					pass.setPipeline(this.attnResPipe);
					pass.setBindGroup(0, this.bg(this.attnResPipe, [[0, arFinU], [1, pool], [2, this.outputQuery], [3, this.finalNormF32Buf], [4, this.finalHiddenBuf]]));
					pass.dispatchWorkgroups(1, K);
					if (finTap) copyKH(this.finalHiddenBuf, 0, lane(finTap, j, laneKH), 0);
				}
			}
		}
		if (!skipLogits) {
			runGemm(this.unembedWeight, this.finalHiddenBuf, this.logitsBuf, cfg.unpaddedVocabSize, H, cfg.finalLogitSoftcapping);
			pass.setPipeline(argmaxPass1!.pipe);
			pass.setBindGroup(0, this.bg(argmaxPass1!.pipe, [[0, argmaxU!], [1, this.logitsBuf], [2, this.argmaxChunkValBuf], [3, this.argmaxChunkIdxBuf], ...argmaxPass1!.params]));
			pass.dispatchWorkgroups(SPEC_ARGMAX_CHUNKS, K);
			pass.setPipeline(this.specPipes.greedyAccept);
			pass.setBindGroup(0, this.bg(this.specPipes.greedyAccept, [[0, acceptU!], [1, this.argmaxChunkValBuf], [2, this.argmaxChunkIdxBuf], [3, lane(A.tokens, lanes - 1, 256)], [4, this.acceptStateBuf]]));
			pass.dispatchWorkgroups(1);
		}
		pass.end();

		if (!skipLogits) {
			enc.copyBufferToBuffer(this.acceptStateBuf, 0, this.acceptReadBuf, 0, SPEC_ACCEPT_STATE_U32S * 4);
		}
		const tapReadBufs = new Map<number, GPUBuffer>();
		try {
			if (opts.readTaps) {
				for (const [v, tb] of A.taps) {
					const rb = this.device.createBuffer({ size: T * H * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
					tapReadBufs.set(v, rb);
					enc.copyBufferToBuffer(tb, 0, rb, 0, T * H * 4);
				}
			}
			if (wantTs) {
				enc.resolveQuerySet(this.tsQuerySet!, 0, 2, this.tsResolveBuf!, 0);
				enc.copyBufferToBuffer(this.tsResolveBuf!, 0, this.tsReadBuf!, 0, 16);
			}
			this.device.queue.submit([enc.finish()]);
			opts.onTapsSubmitted?.(A.taps, T);
			const maps: Promise<void>[] = [];
			if (!skipLogits) maps.push(startMapRead(this.acceptReadBuf));
			if (wantTs) maps.push(startMapRead(this.tsReadBuf!));
			for (const rb of tapReadBufs.values()) maps.push(startMapRead(rb));
			let mapResults: PromiseSettledResult<void>[] = [];
			if (maps.length > 0) {
				mapResults = await Promise.allSettled(maps);
			} else {
				await this.device.queue.onSubmittedWorkDone();
			}
			this.assertAlive();
			let nextAnchor = -1;
			let diagStart = 0;
			if (!skipLogits) {
				const acceptMap = mapResults[0]!;
				if (acceptMap.status === "rejected") throw acceptMap.reason;
				const st = new Uint32Array(this.acceptReadBuf.getMappedRange()).slice();
				this.acceptReadBuf.unmap();
				nextAnchor = st[4 + K - 1]!;
				diagStart = 1;
			}
			if (maps.length === 0 || !skipLogits || mapResults.some((m) => m.status === "fulfilled")) {
				this.position = basePos + T;
				this.gpuAnchorPos = -1;
			}
			for (let i = diagStart; i < mapResults.length; i++) {
				const m = mapResults[i]!;
				if (m.status === "rejected") throw m.reason;
			}
			let gpuMs: number | null = null;
			if (wantTs) {
				const ns = new BigUint64Array(this.tsReadBuf!.getMappedRange());
				gpuMs = ns[1]! >= ns[0]! ? Number(ns[1]! - ns[0]!) / 1e6 : null;
				this.tsReadBuf!.unmap();
			}
			let taps: Map<number, Float32Array> | undefined;
			if (opts.readTaps) {
				taps = new Map();
				for (const [v, rb] of tapReadBufs) {
					taps.set(v, new Float32Array(rb.getMappedRange()).slice());
					rb.unmap();
				}
			}
			return { basePos, numTokens: T, nextAnchor, newPosition: this.position, gpuMs, wallMs: performance.now() - wallStart, taps };
		} finally {
			if (!skipLogits) unmapBufferSafely(this.acceptReadBuf);
			if (wantTs) unmapBufferSafely(this.tsReadBuf);
			for (const rb of tapReadBufs.values()) destroyResourceSafely(rb);
		}
	}

	destroy(): void {
		if (this.destroyed) return;
		this.destroyed = true;
		this.bakedPlans.clear();
		this.treeBakedPlans.clear();
		this.bgCache.clear();
		try {
			this.stateSnapshots?.destroyAll();
		} catch {
			// Isolate snapshot teardown so remaining engine VRAM is still released.
		}
		destroyResourceSafely(this.tsQuerySet);
		for (const b of this.ownedBuffers) destroyResourceSafely(b);
		for (const b of this.bankBuffers) {
			if (!this.releasedBankBuffers.has(b)) destroyResourceSafely(b);
		}
	}
}
