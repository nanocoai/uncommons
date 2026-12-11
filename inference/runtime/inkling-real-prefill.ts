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
	kv35MultiPrepParams,
	type InklingKv35MultiPipelines,
} from "../kv/inkling-kv35-multi.ts";
import { kvCombinedMetaWordsKv35, kvCombinedWordsKv35 } from "../kv/inkling-hadamard-kv35.ts";
import type { CpuEmbedGpuUploader, PagedCpuEmbedTable } from "../loader/inkling-cpu-embed.ts";
import { q4EmbedGatherParams, q4EmbedGatherWorkgroups, type Q4EmbedTable } from "../loader/inkling-gpu-embed-q4.ts";
import {
	createQ3APrefillGemmPipelines,
	Q3A_PREFILL_BN,
	q3aPrefillFusedAttnDispatch,
	q3aPrefillGemmDispatch,
	type Q3APrefillGemmPipelines,
} from "../quant/inkling-dense-q3-prefill.ts";
import {
	Q25_PREFILL_M16_TILE_BYTES,
	Q25_PREFILL_M8_SMEM_BYTES,
	createQ25KStepPipelines,
	createQ25PrefillF16Pipelines,
	maxQ25M2Tiles,
	maxQ25PrefillTilesM16,
	q25KStepDims,
	q25KStepDirectDownWorkgroupsX,
	q25KStepDirectGateUpWorkgroupsX,
	q25M2DownWorkgroupsX,
	q25M2GateUpWorkgroupsX,
	q25PrefillDownWorkgroupsX,
	q25PrefillGateUpWorkgroupsX,
	type Q25KStepPipelines,
	type Q25PrefillF16Pipelines,
} from "../quant/inkling-mixed-moe-quant.ts";
import {
	createQ4PrefillGemmPipelines,
	INKLING_PREFILL_DYNAMIC_SCONV_WGSL,
	INKLING_PREFILL_STATIC_SCONV_WGSL,
	prefillAttentionFa2Dispatch,
	prefillSconvParams,
	SCONV_TILE_T,
	type Q4PrefillGemmDispatch,
	type Q4PrefillGemmPipelines,
} from "../webgpu/inkling-prefill.ts";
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

export interface PrefillFusedAttnStarts {
	k: number;
	v: number;
	q: number;
	gate: number;
	r: number;
	sink: number;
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
	readonly cpuEmbedUploader: CpuEmbedGpuUploader | null;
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
export const REAL_PREFILL_F16_MOE_MIN_CHUNK = 96;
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
			if (!bounded.prefetchPrefillWave || nextWaveIdx >= waves.length) return;
			if (abortCtrl) abortCtrl.abort(new Error("Superseded bounded prefill wave prefetch"));
			if (pending) {
				const prev = pending;
				pending = null;
				void prev.then((handle) => handle.release?.(), () => {});
			}
			const ctrl = new AbortController();
			abortCtrl = ctrl;
			const sig = signal ? AbortSignal.any([signal, ctrl.signal]) : ctrl.signal;
			const p = bounded.prefetchPrefillWave(layerIdx, waves[nextWaveIdx]!, { signal: sig });
			// Suppress unhandled rejection if GPU fence rejects before `take()` awaits `p`.
			p.catch(() => {});
			pending = p;
		},
		async take(): Promise<PrefetchedBoundedWave | undefined> {
			if (!pending) return undefined;
			const p = pending;
			pending = null;
			abortCtrl = null;
			return await p;
		},
		async cancel(): Promise<void> {
			if (abortCtrl) {
				abortCtrl.abort(signal?.aborted ? signal.reason : new Error("Bounded prefill wave prefetch cancelled"));
				abortCtrl = null;
			}
			if (pending) {
				const p = pending;
				pending = null;
				const resolved = await p.catch(() => undefined);
				resolved?.release?.();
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
const REAL_PREFILL_COPY_KV35_SLOTS_WGSL = /* wgsl */ `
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

/** Subgroup-32 Depth AttnRes: zero barriers inside state loop on 4x32 + safe fallback for any WGSL §15.5 layout. */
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
	let qBase = q * vecH;
	let lastS = p.numStates - 1u;
	let scale = inverseSqrt(f32(p.hidden));
	let nSg = min(sgCount, 128u);

	if (sgCount <= 4u) {
		if (sgCount < 4u) {
			if (tid < 64u) { shA[tid] = 0.0; shB[tid] = 0.0; }
			workgroupBarrier();
		}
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
			let sSum = subgroupAdd(ss);
			let qSum = subgroupAdd(qd);
			if (subgroupElect() && sgId < 4u) {
				shA[s * 4u + sgId] = sSum;
				shB[s * 4u + sgId] = qSum;
			}
		}
		workgroupBarrier();
	} else {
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
		for (var s = 0u; s < p.numStates; s++) {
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
		for (var i = tid; i < vecH; i += 128u) {
			var acc = stWts[lastS] * CurX[t * vecH + i];
			for (var s = 0u; s < lastS; s++) {
				acc += stWts[s] * Blocks[(s * p.numTokens + t) * vecH + i];
			}
			Out[outBase + i] = acc;
		}
		return;
	}

	if (vecH <= 640u) {
		var r0 = vec4<f32>(0.0);
		var r1 = vec4<f32>(0.0);
		var r2 = vec4<f32>(0.0);
		var r3 = vec4<f32>(0.0);
		var r4 = vec4<f32>(0.0);
		var outSS = 0.0;
		if (tid < vecH) {
			var acc = stWts[lastS] * CurX[t * vecH + tid];
			for (var s = 0u; s < lastS; s++) { acc += stWts[s] * Blocks[(s * p.numTokens + t) * vecH + tid]; }
			r0 = acc;
			outSS += dot(acc, acc);
		}
		if (tid + 128u < vecH) {
			let i = tid + 128u;
			var acc = stWts[lastS] * CurX[t * vecH + i];
			for (var s = 0u; s < lastS; s++) { acc += stWts[s] * Blocks[(s * p.numTokens + t) * vecH + i]; }
			r1 = acc;
			outSS += dot(acc, acc);
		}
		if (tid + 256u < vecH) {
			let i = tid + 256u;
			var acc = stWts[lastS] * CurX[t * vecH + i];
			for (var s = 0u; s < lastS; s++) { acc += stWts[s] * Blocks[(s * p.numTokens + t) * vecH + i]; }
			r2 = acc;
			outSS += dot(acc, acc);
		}
		if (tid + 384u < vecH) {
			let i = tid + 384u;
			var acc = stWts[lastS] * CurX[t * vecH + i];
			for (var s = 0u; s < lastS; s++) { acc += stWts[s] * Blocks[(s * p.numTokens + t) * vecH + i]; }
			r3 = acc;
			outSS += dot(acc, acc);
		}
		if (tid + 512u < vecH) {
			let i = tid + 512u;
			var acc = stWts[lastS] * CurX[t * vecH + i];
			for (var s = 0u; s < lastS; s++) { acc += stWts[s] * Blocks[(s * p.numTokens + t) * vecH + i]; }
			r4 = acc;
			outSS += dot(acc, acc);
		}
		let sSum = subgroupAdd(outSS);
		if (sgCount != 4u) {
			shA[tid] = 0.0;
			workgroupBarrier();
		}
		if (subgroupElect() && sgId < 128u) { shA[sgId] = sSum; }
		workgroupBarrier();
		var totOut = 0.0;
		if (sgCount == 4u) {
			totOut = shA[0] + shA[1] + shA[2] + shA[3];
		} else {
			for (var k = 0u; k < nSg; k++) { totOut += shA[k]; }
		}
		let invOut = inverseSqrt(totOut / f32(p.hidden) + p.eps);
		if (tid < vecH) { Out[outBase + tid] = r0 * invOut * NormW[qBase + tid]; }
		if (tid + 128u < vecH) { Out[outBase + tid + 128u] = r1 * invOut * NormW[qBase + tid + 128u]; }
		if (tid + 256u < vecH) { Out[outBase + tid + 256u] = r2 * invOut * NormW[qBase + tid + 256u]; }
		if (tid + 384u < vecH) { Out[outBase + tid + 384u] = r3 * invOut * NormW[qBase + tid + 384u]; }
		if (tid + 512u < vecH) { Out[outBase + tid + 512u] = r4 * invOut * NormW[qBase + tid + 512u]; }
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
	let sSum = subgroupAdd(outSS);
	if (sgCount != 4u) {
		shA[tid] = 0.0;
		workgroupBarrier();
	}
	if (subgroupElect() && sgId < 128u) { shA[sgId] = sSum; }
	workgroupBarrier();
	var totOut = 0.0;
	if (sgCount == 4u) {
		totOut = shA[0] + shA[1] + shA[2] + shA[3];
	} else {
		for (var k = 0u; k < nSg; k++) { totOut += shA[k]; }
	}
	let invOut = inverseSqrt(totOut / f32(p.hidden) + p.eps);
	for (var i = tid; i < vecH; i += 128u) {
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
			if (tCount == 8u) {
				for (var i = lane; i < vecIn; i += 32u) {
					let wp = DownBf16[wBase + i];
					let wv = vec4<f32>(unpack_bf16_lo(wp.x), unpack_bf16_hi(wp.x), unpack_bf16_lo(wp.y), unpack_bf16_hi(wp.y));
					let hb = hmBase + i;
					a0 += dot(wv, Hm[hb]);
					a1 += dot(wv, Hm[hb + vecIn]);
					a2 += dot(wv, Hm[hb + 2u * vecIn]);
					a3 += dot(wv, Hm[hb + 3u * vecIn]);
					a4 += dot(wv, Hm[hb + 4u * vecIn]);
					a5 += dot(wv, Hm[hb + 5u * vecIn]);
					a6 += dot(wv, Hm[hb + 6u * vecIn]);
					a7 += dot(wv, Hm[hb + 7u * vecIn]);
				}
			} else {
				for (var i = lane; i < vecIn; i += 32u) {
					let wp = DownBf16[wBase + i];
					let wv = vec4<f32>(unpack_bf16_lo(wp.x), unpack_bf16_hi(wp.x), unpack_bf16_lo(wp.y), unpack_bf16_hi(wp.y));
					let hb = hmBase + i;
					a0 += dot(wv, Hm[hb]);
					if (tCount > 1u) { a1 += dot(wv, Hm[hb + vecIn]); }
					if (tCount > 2u) { a2 += dot(wv, Hm[hb + 2u * vecIn]); }
					if (tCount > 3u) { a3 += dot(wv, Hm[hb + 3u * vecIn]); }
					if (tCount > 4u) { a4 += dot(wv, Hm[hb + 4u * vecIn]); }
					if (tCount > 5u) { a5 += dot(wv, Hm[hb + 5u * vecIn]); }
					if (tCount > 6u) { a6 += dot(wv, Hm[hb + 6u * vecIn]); }
				}
			}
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
			if (tCount == 8u) {
				for (var i = lane; i < vecH; i += 32u) {
					let wp = WBf16[wBase + i];
					let wv = vec4<f32>(unpack_bf16_lo(wp.x), unpack_bf16_hi(wp.x), unpack_bf16_lo(wp.y), unpack_bf16_hi(wp.y));
					let xb = xBase + i;
					a0 += dot(wv, X[xb]);
					a1 += dot(wv, X[xb + vecH]);
					a2 += dot(wv, X[xb + 2u * vecH]);
					a3 += dot(wv, X[xb + 3u * vecH]);
					a4 += dot(wv, X[xb + 4u * vecH]);
					a5 += dot(wv, X[xb + 5u * vecH]);
					a6 += dot(wv, X[xb + 6u * vecH]);
					a7 += dot(wv, X[xb + 7u * vecH]);
				}
			} else {
				for (var i = lane; i < vecH; i += 32u) {
					let wp = WBf16[wBase + i];
					let wv = vec4<f32>(unpack_bf16_lo(wp.x), unpack_bf16_hi(wp.x), unpack_bf16_lo(wp.y), unpack_bf16_hi(wp.y));
					let xb = xBase + i;
					a0 += dot(wv, X[xb]);
					if (tCount > 1u) { a1 += dot(wv, X[xb + vecH]); }
					if (tCount > 2u) { a2 += dot(wv, X[xb + 2u * vecH]); }
					if (tCount > 3u) { a3 += dot(wv, X[xb + 3u * vecH]); }
					if (tCount > 4u) { a4 += dot(wv, X[xb + 4u * vecH]); }
					if (tCount > 5u) { a5 += dot(wv, X[xb + 5u * vecH]); }
					if (tCount > 6u) { a6 += dot(wv, X[xb + 6u * vecH]); }
				}
			}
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
	readonly qgrsOffF32: readonly [number, number, number, number]; // [q, gate, r, sink]
	readonly qProjSlice: PrefillSliceBinding;
	readonly gateProjSlice: PrefillSliceBinding;
	readonly rProjSlice: PrefillSliceBinding;
	readonly sinkProjSlice: PrefillSliceBinding;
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

export class InklingRealBatchedPrefill {
	private readonly device: GPUDevice;
	private readonly denseFormat: "q3a" | "q4";
	private readonly q3a: Q3APrefillGemmPipelines | null;
	private readonly q4: Q4PrefillGemmPipelines | null;
	private readonly kv35Multi: InklingKv35MultiPipelines;
	private readonly kv35Fa2: InklingKv35PrefillFa2Pipelines;
	private readonly q25KStep: Q25KStepPipelines | null;
	private readonly q3KStep: Q3KStepPipelines | null;
	private readonly q25PrefillF16: Q25PrefillF16Pipelines | null;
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
	prefillSubmitChunks = REAL_PREFILL_DEFAULT_SUBMIT_CHUNKS;
	/**
	 * Token ceiling per FIFO `queue.submit()` inside layer-major bounded super-batch loops (`preEnc`, `waveEnc`,
	 * and resident-layer passes) when `prefillSubmitChunks > 1`. Default `512` (e.g., 4 FIFO submits per 2048-token
	 * layer/wave with 0 extra CPU-GPU waits). Ignored when `prefillSubmitChunks === 1`.
	 */
	superBatchSubmitTokens = REAL_PREFILL_DEFAULT_LAYER_SUBMIT_TOKENS;
	private readonly staticSconv: GPUComputePipeline;
	private readonly dynamicSconv: GPUComputePipeline;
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
	private readonly routerLogits: GPUComputePipeline;
	private readonly routerTopK: GPUComputePipeline;
	private readonly packKv35Prep: GPUComputePipeline;
	private readonly copyKv35Slots: GPUComputePipeline;
	private readonly addInplace: GPUComputePipeline;
	private readonly copySlice: GPUComputePipeline;

	constructor(host: InklingRealPrefillHost) {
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
		this.q4 = host.denseFormat === "q4" ? createQ4PrefillGemmPipelines(host.device) : null;
		const group = cfg.numAttentionHeads / cfg.numKeyValueHeads;
		this.kv35Multi = createInklingKv35MultiPipelines(host.device, group, undefined, host.kv35UseSubgroups, false, true);
		this.kv35Fa2 = createInklingKv35PrefillFa2Pipelines(host.device);

		const hasQ25 = host.layers.some((l) => l.q25W13 !== undefined && l.q25W2 !== undefined);
		const hasQ3 = host.layers.some((l) => l.q3W13 !== undefined && l.q3W2 !== undefined);
		this.q25KStep = hasQ25
			? createQ25KStepPipelines(host.device, {
				gateCap: cfg.mlpGateSoftcap,
				upCap: cfg.mlpUpSoftcap,
				forceWorkgroupFallback: !host.useSubgroups,
				lazy: true,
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
				? createQ25PrefillF16Pipelines(host.device, { gateCap: cfg.mlpGateSoftcap, upCap: cfg.mlpUpSoftcap })
				: null;

		// Eagerly warm only the active lazy prefill pipelines so timed prefill compiles zero shaders
		// while unused K-step/M2/requant/KV35-attention variants stay uncompiled.
		void this.kv35Multi.prep;
		if (this.q25KStep) {
			void this.q25KStep.reduceTokens;
			if (!this.q25PrefillF16) {
				void this.q25KStep.buildTiles;
				void this.q25KStep.gateUpDirect;
				void this.q25KStep.downDirect;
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
			if (!hasQ25 && !hasQ3) return false;
			if (hasQ25 && (H % 128 !== 0 || I % 128 !== 0)) return false;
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
			const qgrsBytes =
				(alignUp(alignUp(alignUp(capT * nQ, alignF32) + capT * nQ, alignF32) + capT * nR, alignF32) +
					capT * cfg.numAttentionHeads) *
				4;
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

			const qOff = 0;
			const gateOff = alignUp(qOff + capT * nQ, alignF32);
			const rOff = alignUp(gateOff + capT * nQ, alignF32);
			const sinkOff = alignUp(rOff + capT * nR, alignF32);
			const qgrsBytes = (sinkOff + capT * cfg.numAttentionHeads) * 4;

			const m2Bound = Math.min(capT, REAL_PREFILL_TILE8_MIN_CHUNK - 1);
			const maxMoeTiles = Math.max(
				maxKStepTiles(capT, topK, E),
				maxQ25M2Tiles(m2Bound, topK, E),
				maxQ3M2Tiles(m2Bound, topK, E),
			);
			const moeTileBytes = Math.max(
				maxMoeTiles * KSTEP_EXPERT_TILE_BYTES,
				this.q25PrefillF16?.gateUpM16 ? maxQ25PrefillTilesM16(capT, topK, E) * Q25_PREFILL_M16_TILE_BYTES : 0,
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
				qgrsOffF32: [qOff, gateOff, rOff, sinkOff],
				qProjSlice: { buffer: workMidQgrsMixed, offset: qOff * 4, size: capT * nQ * 4 },
				gateProjSlice: { buffer: workMidQgrsMixed, offset: gateOff * 4, size: capT * nQ * 4 },
				rProjSlice: { buffer: workMidQgrsMixed, offset: rOff * 4, size: capT * nR * 4 },
				sinkProjSlice: { buffer: workMidQgrsMixed, offset: sinkOff * 4, size: capT * cfg.numAttentionHeads * 4 },
				kDynBuf: mkStorage(capT * cfg.numKeyValueHeads * 4 * 4),
				vDynBuf: mkStorage(capT * cfg.numKeyValueHeads * 4 * 4),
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
			};
			return arena;
		} catch (error) {
			for (const buffer of buffers) buffer.destroy();
			throw error;
		}
	}

	destroyEphemeral(arena: TransientPrefillArena): void {
		for (const b of arena.ephemeralUniforms) b.destroy();
		arena.ephemeralUniforms.length = 0;
	}

	destroyArena(arena: TransientPrefillArena): void {
		this.destroyEphemeral(arena);
		for (const b of arena.buffers) b.destroy();
		arena.buffers.length = 0;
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
	): void {
		const totalVisits = host.schedule.length;
		let enc = this.device.createCommandEncoder();
		let pass: GPUComputePassEncoder | null = enc.beginComputePass();
		try {
			cx.encodeEmbed(pass);
			if (totalVisits === 0) {
				pass.end();
				pass = null;
				this.device.queue.submit([enc.finish()]);
				return;
			}
			let visitsInEnc = 0;
			for (let v = 0; v < totalVisits; v++) {
				const layerIdx = host.schedule[v]!.layerIdx;
				cx.encodeVisitPreMoe(pass, v);
				cx.encodeVisitMoe(pass, layerIdx, host.layers[layerIdx]!, true);
				cx.encodeVisitPostMoe(pass, v);
				visitsInEnc++;
				if (visitsInEnc >= visitsPerSubmit && v + 1 < totalVisits) {
					pass.end();
					pass = null;
					this.device.queue.submit([enc.finish()]);
					enc = this.device.createCommandEncoder();
					pass = enc.beginComputePass();
					visitsInEnc = 0;
				}
			}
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
	): void {
		const { visitsPerSubmit } = this.resolveSubmitSplit(host.schedule.length);
		if (host.boundedExperts?.plan.isBounded) {
			throw new Error("Bounded expert cache requires encodeAndSubmitChunkDemand()");
		}
		if (host.progressiveExperts?.hasColdExperts()) {
			throw new Error("Cold progressive experts require encodeAndSubmitChunkDemand()");
		}
		const cx = this.createChunkEncoder(host, arena, chunkTokens, basePos);
		cx.prepareEmbed();
		this.encodeResidentSchedule(host, cx, visitsPerSubmit);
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
		chunkTokens: readonly number[],
		basePos: number,
		opts: { signal?: AbortSignal } = {},
	): Promise<void> {
		const { submitChunks, visitsPerSubmit } = this.resolveSubmitSplit(host.schedule.length);
		const bounded = host.boundedExperts;
		const progressive = host.progressiveExperts;
		const hasBounded = bounded?.plan.isBounded ?? false;
		const hasColdProgressive = !hasBounded && (progressive?.hasColdExperts() ?? false);
		if (!hasBounded && !hasColdProgressive) {
			const paged = host.pagedCpuEmbed;
			if (!paged || paged.hasAllRows(chunkTokens)) {
				this.encodeAndSubmitChunk(host, arena, chunkTokens, basePos);
				return;
			}
			const cx = this.createChunkEncoder(host, arena, chunkTokens, basePos);
			await cx.prepareEmbedAsync(opts.signal);
			this.encodeResidentSchedule(host, cx, visitsPerSubmit);
			return;
		}
		if (!arena.routerIdsRead) {
			throw new Error("TransientPrefillArena missing routerIdsRead buffer for demand prefill");
		}
		const T = chunkTokens.length;
		const topK = host.config.numExpertsPerTok;
		const routeBytes = T * topK * 4;
		const cx = this.createChunkEncoder(host, arena, chunkTokens, basePos);
		await cx.prepareEmbedAsync(opts.signal);

		let enc: GPUCommandEncoder | null = this.device.createCommandEncoder();
		let pass: GPUComputePassEncoder | null = enc.beginComputePass();
		let submitted = false;
		let visitsInEnc = 0;
		const ensureOpen = (): GPUComputePassEncoder => {
			if (!enc) enc = this.device.createCommandEncoder();
			if (!pass) pass = enc.beginComputePass();
			return pass;
		};
		const flushEnc = () => {
			if (pass) {
				pass.end();
				pass = null;
			}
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

				const useBounded = bounded?.needsResolution(step.layerIdx) ?? false;
				const useProgressive = !hasBounded && !useBounded && (progressive?.hasColdExperts(step.layerIdx) ?? false);
				if (!useBounded && !useProgressive) {
					cx.encodeVisitMoe(ensureOpen(), step.layerIdx, lw, true);
				} else {
					if (pass) {
						pass.end();
						pass = null;
					}
					const activeEnc = enc!;
					const rbStart = useBounded ? performance.now() : 0;
					activeEnc.copyBufferToBuffer(arena.routerIds, 0, arena.routerIdsRead, 0, routeBytes);
					this.device.queue.submit([activeEnc.finish()]);
					submitted = true;
					enc = null;
					visitsInEnc = 0;

					await arena.routerIdsRead.mapAsync(GPUMapMode.READ);
					let rawIds: Uint32Array;
					try {
						rawIds = new Uint32Array(arena.routerIdsRead.getMappedRange()).slice(0, T * topK);
					} finally {
						arena.routerIdsRead.unmap();
					}
					opts.signal?.throwIfAborted();

					if (useBounded) {
						bounded!.recordReadback(performance.now() - rbStart);
						const waves = bounded!.planPrefillWaves(step.layerIdx, rawIds);
						const prefetcher = createBoundedWavePrefetcher(bounded!, step.layerIdx, waves, opts.signal);
						try {
							for (let w = 0; w < waves.length; w++) {
								opts.signal?.throwIfAborted();
								const prefetched = await prefetcher.take();
								if (opts.signal?.aborted) {
									prefetched?.release?.();
									opts.signal.throwIfAborted();
								}
								const mappedIds = await bounded!.ensureWaveAndMap(step.layerIdx, waves[w]!, rawIds, {
									signal: opts.signal,
									...(prefetched ? { prefetched } : {}),
								});
								this.device.queue.writeBuffer(arena.routerIds, 0, mappedIds as Uint32Array<ArrayBuffer>);
								const isLast = w === waves.length - 1;
								cx.encodeVisitMoe(ensureOpen(), step.layerIdx, lw, isLast);
								if (!isLast) {
									flushEnc();
									prefetcher.start(w + 1);
									await this.device.queue.onSubmittedWorkDone();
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
							await progressive!.ensureExperts(step.layerIdx, coldIds, { signal: opts.signal });
						}
						opts.signal?.throwIfAborted();
						cx.encodeVisitMoe(ensureOpen(), step.layerIdx, lw, true);
					}
				}

				cx.encodeVisitPostMoe(ensureOpen(), v);
				visitsInEnc++;
				if (submitChunks > 1 && visitsInEnc >= visitsPerSubmit && v + 1 < host.schedule.length) {
					flushEnc();
				}
			}
			flushEnc();
		} catch (err) {
			if (pass) {
				try {
					pass.end();
				} catch {
					// Ignore encoder close errors during abort/error unwind.
				}
				pass = null;
			}
			enc = null;
			if (submitted) {
				await this.device.queue.onSubmittedWorkDone().catch(() => {});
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
		const { submitChunks, visitsPerSubmit, layerSubmitTokens } = this.resolveSubmitSplit(host.schedule.length);
		if (chunks.length === 0) return;
		if (chunks.length === 1) {
			await this.encodeAndSubmitChunkBounded(host, arena, chunks[0]!.tokens, chunks[0]!.basePos, { signal: opts.signal });
			await this.device.queue.onSubmittedWorkDone();
			this.destroyEphemeral(arena);
			return;
		}
		const bounded = host.boundedExperts;
		const sb = arena.superBatch;
		if (!bounded?.plan.isBounded || !sb) {
			for (const chunk of chunks) {
				await this.encodeAndSubmitChunkBounded(host, arena, chunk.tokens, chunk.basePos, { signal: opts.signal });
				await this.device.queue.onSubmittedWorkDone();
				this.destroyEphemeral(arena);
			}
			return;
		}

		const phasePlan = InklingRealBatchedPrefill.planBoundedPhases(host);
		if (!phasePlan.hasLayerMajor) {
			for (const chunk of chunks) {
				await this.encodeAndSubmitChunkBounded(host, arena, chunk.tokens, chunk.basePos, { signal: opts.signal });
				await this.device.queue.onSubmittedWorkDone();
				this.destroyEphemeral(arena);
			}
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

		const encoders = chunks.map((c) => this.createChunkEncoder(host, arena, c.tokens, c.basePos));
		let submitted = false;
		const submitEnc = (enc: GPUCommandEncoder) => {
			this.device.queue.submit([enc.finish()]);
			submitted = true;
		};

		try {
			// Step 0: Embed gather + embed_norm for each chunk into `sb.xCur` (FIFO queue order, 0 CPU waits on warm rows).
			const paged = host.pagedCpuEmbed;
			if (paged) {
				const allSuperTokens = new Uint32Array(totalTokens);
				for (let m = 0; m < M; m++) allSuperTokens.set(chunks[m]!.tokens, chunkTokenOffs[m]!);
				if (!paged.hasAllRows(allSuperTokens) && paged.fitsDistinctInCapacity(allSuperTokens)) {
					await paged.ensureRows(allSuperTokens, opts.signal);
				}
			}
			for (let m = 0; m < M; m++) {
				opts.signal?.throwIfAborted();
				const T = chunks[m]!.tokens.length;
				const off = chunkTokenOffs[m]!;
				await encoders[m]!.prepareEmbedAsync(opts.signal);
				const enc = this.device.createCommandEncoder();
				const pass = enc.beginComputePass();
				encoders[m]!.encodeEmbed(pass);
				pass.end();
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
						let enc: GPUCommandEncoder | null = this.device.createCommandEncoder();
						let pass: GPUComputePassEncoder | null = null;
						let visitsInEnc = 0;
						const ensureOpen = (): GPUComputePassEncoder => {
							if (!enc) enc = this.device.createCommandEncoder();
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
									cx.encodeVisitMoe(ensureOpen(), step.layerIdx, lw, true);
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

									await arena.routerIdsRead.mapAsync(GPUMapMode.READ);
									let rawIds: Uint32Array;
									try {
										rawIds = new Uint32Array(arena.routerIdsRead.getMappedRange()).slice(0, T * topK);
									} finally {
										arena.routerIdsRead.unmap();
									}
									bounded.recordReadback(performance.now() - rbStart);

									const waves = bounded.planPrefillWaves(step.layerIdx, rawIds);
									const prefetcher = createBoundedWavePrefetcher(bounded, step.layerIdx, waves, opts.signal);
									try {
										for (let w = 0; w < waves.length; w++) {
											opts.signal?.throwIfAborted();
											const prefetched = await prefetcher.take();
											if (opts.signal?.aborted) {
												prefetched?.release?.();
												opts.signal.throwIfAborted();
											}
											const mappedIds = await bounded.ensureWaveAndMap(step.layerIdx, waves[w]!, rawIds, {
												signal: opts.signal,
												...(prefetched ? { prefetched } : {}),
											});
											this.device.queue.writeBuffer(arena.routerIds, 0, mappedIds as Uint32Array<ArrayBuffer>);
											const isLast = w === waves.length - 1;
											cx.encodeVisitMoe(ensureOpen(), step.layerIdx, lw, isLast);
											if (!isLast) {
												flushEnc();
												prefetcher.start(w + 1);
												await this.device.queue.onSubmittedWorkDone();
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
								if (!enc) enc = this.device.createCommandEncoder();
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
							await this.device.queue.onSubmittedWorkDone();
							await sleepFn(gapMs, opts.signal);
						}
					}
					continue;
				}

				// Layer-major bounded phase: advance all `M` chunks through visit `v` before moving to `v + 1`.
				// Track 6h: for multi-pass looped layers, snapshot `sb.xCur -> sb.preX` once on Pass 0 entry,
				// compute 4-query cross-pass messages on-the-fly during Pass p >= 1 from `sb.prevPass*` into
				// `sb.layerMessages` (aliased with dead `moePair`), and snapshot Pass p -> Pass p+1 at pass exit.
				if (phase.savesPreLoop && sb.preX) {
					const preLoopEnc = this.device.createCommandEncoder();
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
						let enc = this.device.createCommandEncoder();
						let tokensInEnc = 0;
						for (let m = 0; m < M; m++) {
							const T = chunks[m]!.tokens.length;
							if (submitChunks > 1 && tokensInEnc > 0 && tokensInEnc + T > layerSubmitTokens) {
								submitEnc(enc);
								enc = this.device.createCommandEncoder();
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
							const pass = enc.beginComputePass();
							cx.encodeVisitPreMoe(pass, v, layerMsgOpts, skipLocalLoopPrep);
							cx.encodeVisitMoe(pass, step.layerIdx, lw, true);
							cx.encodeVisitPostMoe(pass, v);
							pass.end();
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
					let preEnc = this.device.createCommandEncoder();
					let preTokensInEnc = 0;
					let rbStart = 0;
					for (let m = 0; m < M; m++) {
						const T = chunks[m]!.tokens.length;
						if (submitChunks > 1 && preTokensInEnc > 0 && preTokensInEnc + T > layerSubmitTokens) {
							if (rbStart === 0) rbStart = performance.now();
							submitEnc(preEnc);
							preEnc = this.device.createCommandEncoder();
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
						const pass = preEnc.beginComputePass();
						cx.encodeVisitPreMoe(pass, v, layerMsgOpts, skipLocalLoopPrep);
						pass.end();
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

					await sb.routerIdsRead.mapAsync(GPUMapMode.READ);
					let rawIdsAll: Uint32Array;
					try {
						rawIdsAll = new Uint32Array(sb.routerIdsRead.getMappedRange()).slice(0, totalTokens * topK);
					} finally {
						sb.routerIdsRead.unmap();
					}
					bounded.recordReadback(performance.now() - rbStart);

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
							if (opts.signal?.aborted) {
								prefetched?.release?.();
								opts.signal.throwIfAborted();
							}
							const mappedAll = await bounded.ensureWaveAndMap(step.layerIdx, waves[w]!, rawIdsAll, {
								signal: opts.signal,
								...(prefetched ? { prefetched } : {}),
							});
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
								if (!waveEnc) waveEnc = this.device.createCommandEncoder();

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
									const pass = waveEnc.beginComputePass();
									cx.encodeVisitMoe(pass, step.layerIdx, lw, false);
									cx.encodeVisitReduce(pass, lw, outWritten[m] === 1);
									pass.end();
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
									const pass = waveEnc.beginComputePass();
									if (active) {
										cx.encodeVisitMoe(pass, step.layerIdx, lw, true);
									}
									cx.encodeVisitPostMoe(pass, v);
									pass.end();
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
									const pass = waveEnc.beginComputePass();
									if (active) {
										cx.encodeVisitMoe(pass, step.layerIdx, lw, false);
										cx.encodeVisitReduce(pass, lw, outWritten[m] === 1);
									}
									cx.encodeVisitPostMoe(pass, v);
									pass.end();
									if (keepXCur) {
										waveEnc.copyBufferToBuffer(arena.xCur, 0, sb.xCur, off * H * 4, T * H * 4);
									}
								}
								waveTokensInEnc += T;
							}
							if (waveEnc) submitEnc(waveEnc);

							if (!isLast) {
								prefetcher.start(w + 1);
								await this.device.queue.onSubmittedWorkDone();
							}
						}
					} finally {
						await prefetcher.cancel();
					}

					if (gapMs > 0 && sleepFn && v + 1 < phase.vEnd) {
						await this.device.queue.onSubmittedWorkDone();
						await sleepFn(gapMs, opts.signal);
					}
				}

				if (phase.snapshotsPrevPass) {
					const snapEnc = this.device.createCommandEncoder();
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
				await this.device.queue.onSubmittedWorkDone();
			}
			this.destroyEphemeral(arena);
		} catch (err) {
			if (submitted) {
				await this.device.queue.onSubmittedWorkDone().catch(() => {});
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
		opts: { signal?: AbortSignal } = {},
	): Promise<void> {
		return this.encodeAndSubmitChunkDemand(host, arena, chunkTokens, basePos, opts);
	}

	private createChunkEncoder(
		host: InklingRealPrefillHost,
		arena: TransientPrefillArena,
		chunkTokens: readonly number[],
		basePos: number,
	) {
		const T = chunkTokens.length;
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
		const epsU32 = new Uint32Array(new Float32Array([eps]).buffer)[0]!;
		const routeScaleU32 = new Uint32Array(new Float32Array([cfg.routeScale]).buffer)[0]!;

		// Step 0: Embed gather into arena.xTmp [T, H] (called right before encodeEmbed to stay FIFO hazard-free across chunks)
		const prepareEmbed = () => {
			if (host.cpuEmbedUploader) {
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
			const paged = host.pagedCpuEmbed;
			if (!paged || !host.cpuEmbedUploader || paged.hasAllRows(chunkTokens)) {
				prepareEmbed();
				return;
			}
			if (paged.fitsDistinctInCapacity(chunkTokens)) {
				await paged.ensureRows(chunkTokens, signal);
				prepareEmbed();
				return;
			}
			const step = Math.max(1, Math.min(host.cpuEmbedUploader.table.maxBatchTokens, paged.capacity));
			for (let off = 0; off < T; off += step) {
				signal?.throwIfAborted();
				const slice = chunkTokens.slice(off, Math.min(T, off + step));
				await paged.ensureRows(slice, signal);
				host.cpuEmbedUploader.uploadAndEncode(slice, arena.xTmp, { dstOffsetFloats: off * H });
			}
		};

		// Pre-cached per-T uniforms (constant across all 48 visits in this chunk)
		const rmsU = this.getUniform(arena, `rms:${T}`, () => u32Ab([T, H, epsU32, 0]));
		const sconvHU = this.getUniform(arena, `scH:${T}`, () => prefillSconvParams(T, H, cfg.numKeyValueHeads, cfg.headDim));
		const sconvKVU = this.getUniform(arena, `scKV:${T}`, () => prefillSconvParams(T, nKV, cfg.numKeyValueHeads, cfg.headDim));
		const packKv35U = this.getUniform(arena, `packKv35:${T}`, () => u32Ab([T, nQ, nKV, nR]));
		const addHVec4U = this.getUniform(arena, `addH4:${T}`, () => u32Ab([(T * H) >> 2, 0, 0, 0]));
		const copyStateKVU = this.getUniform(arena, "cpStKV", () => u32Ab([3 * nKV, 0, 0, 0]));
		const copyStateHU = this.getUniform(arena, "cpStH", () => u32Ab([3 * H, 0, 0, 0]));
		const convWgY = Math.ceil(T / SCONV_TILE_T);
		const routerLogitsU = this.getUniform(arena, `rLog:${T}`, () => u32Ab([T, E, H, 0]));
		const routerTopKU = this.getUniform(arena, `rTopK:${T}`, () => u32Ab([T, E, topK, routeScaleU32]));

		const woDisp = q3aPrefillGemmDispatch(H, nQ, T);
		const woU = this.getUniform(arena, `q3Wo:${T}`, () => woDisp.uniform);
		const dynDisp = q3aPrefillGemmDispatch(cfg.numKeyValueHeads * 4, H, T);
		const dynU = this.getUniform(arena, `q3Dyn:${T}`, () => dynDisp.uniform);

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
		const fusedSepDisp = q3aPrefillFusedAttnDispatch({
			cols: H,
			numTokens: T,
			xSlot1OffVec4: (T * H) >> 2,
			xSlot2OffVec4: (2 * T * H) >> 2,
			layout: fusedLayout,
			outOffsetsF32: fusedOutOffs,
		});
		const fusedSharedDisp = q3aPrefillFusedAttnDispatch({
			cols: H,
			numTokens: T,
			xSlot1OffVec4: 0,
			xSlot2OffVec4: 0,
			layout: fusedLayout,
			outOffsetsF32: fusedOutOffs,
		});
		const fusedSepU = this.getUniform(arena, `q3FusedSep:${T}`, () => fusedSepDisp.uniform);
		const fusedSharedU = this.getUniform(arena, `q3FusedSh:${T}`, () => fusedSharedDisp.uniform);

		const useTile8 = T >= REAL_PREFILL_TILE8_MIN_CHUNK;
		const useQ25F16 = this.useF16PrefillMoe && T >= REAL_PREFILL_F16_MOE_MIN_CHUNK && this.q25PrefillF16 !== null;
		const useQ25F16M16 =
			useQ25F16 &&
			this.useQ25M16Prefill &&
			T >= REAL_PREFILL_Q25_M16_MIN_CHUNK &&
			this.q25PrefillF16?.buildTilesM16 != null &&
			this.q25PrefillF16?.gateUpM16 != null &&
			this.q25PrefillF16?.downM16 != null &&
			E <= KSTEP_PLANNER_MAX_EXPERTS;
		const q3F32XPipes =
			this.useQ3F32XPrefillMoe && T >= REAL_PREFILL_F16_MOE_MIN_CHUNK ? this.ensureQ3PrefillF32X() : null;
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
		const q25PlanU = this.q25KStep
			? this.getUniform(arena, `q25Plan:${useQ25F16M16 ? "f16m16" : useQ25F16 ? "f16m8" : useTile8 ? "m8" : "m2"}:${T}`, () =>
				kstepPlanUniform(
					T,
					topK,
					E,
					useQ25F16
						? q25PrefillGateUpWorkgroupsX(I)
						: useTile8
							? q25KStepDirectGateUpWorkgroupsX(I)
							: q25M2GateUpWorkgroupsX(I),
					useQ25F16
						? q25PrefillDownWorkgroupsX(H)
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
		const q25DirectWgY = Math.min(32, Math.max(1, useTile8 ? maxKStepTiles(T, topK, E) : maxQ25M2Tiles(T, topK, E)));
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
		const slideCopyInU =
			arena.slideKv35Data && histLen > 0
				? this.makeEphemeralUniform(arena, u32Ab([histLen, cfg.numKeyValueHeads, pStart, W, 0, 0, 0, 0]))
				: null;
		const slideCopyOutU = arena.slideKv35Data
			? this.makeEphemeralUniform(
				arena,
				u32Ab([keepCount, cfg.numKeyValueHeads, histLen + T - keepCount, 0, basePos + T - keepCount, W, 0, 0]),
			)
			: null;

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
			const u = this.getUniform(arena, key, () => u32Ab([count, srcOff, dstOff, 0]));
			pass.setPipeline(this.copySlice);
			pass.setBindGroup(0, this.bgCached(arena, host, bgKey, this.copySlice, [[0, u], [1, src], [2, dst]]));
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
		};

		const encodeDenseGemm = (
			bgKey: string,
			uniform: GPUBuffer,
			weights: readonly GPUBuffer[],
			input: GPUBuffer | PrefillSliceBinding,
			output: GPUBuffer,
			disp: Q4PrefillGemmDispatch,
		) => {
			if (this.denseFormat === "q3a") {
				pass.setPipeline(this.q3a!.gemm);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, bgKey, this.q3a!.gemm, [
						[0, uniform],
						[1, weights[0]!],
						[2, weights[1]!],
						[3, weights[2]!],
						[4, input],
						[5, output],
					]),
				);
			} else {
				pass.setPipeline(this.q4!.gemm);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, bgKey, this.q4!.gemm, [
						[0, uniform],
						[1, weights[0]!],
						[2, weights[1]!],
						[3, input],
						[4, output],
					]),
				);
			}
			pass.dispatchWorkgroups(disp.wgX, disp.wgY);
		};

		const encodeFusedAttnGemm = (
			bgKey: string,
			uniform: GPUBuffer,
			weights: readonly GPUBuffer[],
			disp: Q4PrefillGemmDispatch,
		) => {
			if (this.denseFormat === "q3a") {
				pass.setPipeline(this.q3a!.fusedAttnGemm);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, bgKey, this.q3a!.fusedAttnGemm, [
						[0, uniform],
						[1, weights[0]!],
						[2, weights[1]!],
						[3, weights[2]!],
						[4, arena.qkvNormed],
						[5, arena.kvStage],
						[6, arena.qgrs],
					]),
				);
			} else {
				pass.setPipeline(this.q4!.fusedAttnGemm);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, bgKey, this.q4!.fusedAttnGemm, [
						[0, uniform],
						[1, weights[0]!],
						[2, weights[1]!],
						[3, arena.qkvNormed],
						[4, arena.kvStage],
						[5, arena.qgrs],
					]),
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
			// Finish GPU embed gather if Q4 or BF16 GPU embed is active, then embed_norm -> arena.xCur
			if (host.q4Embed && arena.embedIds) {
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
			} else if (host.embedWeight && this.bf16Embed && arena.embedIds) {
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
			pass.setPipeline(this.rmsNormBf16);
			pass.setBindGroup(
				0,
				this.bgCached(arena, host, `embRms:${T}`, this.rmsNormBf16, [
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
				const cpKey = `${cpTag}:${T}:${effectiveMsgOpts.prevPassCachedBlocks}:${qOff}:${packedSrcLayout}`;
				const cpU = this.getUniform(arena, cpKey, () =>
					u32Ab([T, 0, effectiveMsgOpts.prevPassCachedBlocks, 4, H, epsU32, qOff, packedSrcLayout]),
				);
				pass.setPipeline(this.crossPass);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, cpKey, this.crossPass, [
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
				pass.setPipeline(this.rmsNormBf16);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, `vRms:${step.layerIdx}:${T}`, this.rmsNormBf16, [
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
				pass.setPipeline(this.attnRes);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, `arA:${step.layerIdx}:${arKey}`, this.attnRes, [
						[0, arU],
						[1, arena.blocks],
						[2, arena.xCur],
						[3, lw.attnQuery],
						[4, applyNorm ? lw.attnNormF32Buf : arena.dummyNormF32],
						[5, applyNorm ? arena.qkvNormed : arena.qkvMixed],
					]),
				);
				pass.dispatchWorkgroups(Q, T);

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

			// 2. Q3A/Q4 6-way Fused Attention GEMM -> kvStage [k, v] + qgrs [q, gate, r, sink]
			const separateQkv = !lw.isSliding || isMsgPass;
			const fusedW = host.fusedAttnWeightsOf(lw)!;
			encodeFusedAttnGemm(
				`fused:${step.layerIdx}:${T}:${separateQkv ? 1 : 0}`,
				separateQkv ? fusedSepU : fusedSharedU,
				fusedW,
				separateQkv ? fusedSepDisp : fusedSharedDisp,
			);

			// 3. K & V short convolutions (static for sliding, dynamic for global) -> kConvOut, vConvOut + update vc.k/vConvState
			const kvConvWgX = Math.ceil(nKV / 64);
			if (lw.isSliding) {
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
				pass.setPipeline(this.copySlice);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, `cpStK:${step.cacheIdx}`, this.copySlice, [
						[0, copyStateKVU],
						[1, arena.stateTmpKV],
						[2, vc.kConvState],
					]),
				);
				pass.dispatchWorkgroups(Math.ceil((3 * nKV) / 64));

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
				pass.setPipeline(this.copySlice);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, `cpStV:${step.cacheIdx}`, this.copySlice, [
						[0, copyStateKVU],
						[1, arena.stateTmpKV],
						[2, vc.vConvState],
					]),
				);
				pass.dispatchWorkgroups(Math.ceil((3 * nKV) / 64));
			} else {
				const kInSlice: PrefillSliceBinding = { buffer: arena.qkvNormed, offset: T * H * 4, size: arena.capT * H * 4 };
				const vInSlice: PrefillSliceBinding = { buffer: arena.qkvNormed, offset: 2 * T * H * 4, size: arena.capT * H * 4 };
				const kDynW = host.quantizedWeightsOf(lw.kDynProj!)!;
				const vDynW = host.quantizedWeightsOf(lw.vDynProj!)!;

				encodeDenseGemm(`kDyn:${step.layerIdx}:${T}`, dynU, kDynW, kInSlice, arena.kDynBuf, dynDisp);
				encodeDenseGemm(`vDyn:${step.layerIdx}:${T}`, dynU, vDynW, vInSlice, arena.vDynBuf, dynDisp);

				pass.setPipeline(this.dynamicSconv);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, `dscK:${step.layerIdx}:${step.cacheIdx}:${T}`, this.dynamicSconv, [
						[0, sconvKVU],
						[1, arena.kStageSlice],
						[2, lw.kDynStaticW!],
						[3, arena.kDynBuf],
						[4, vc.kConvState],
						[5, arena.stateTmpKV],
						[6, arena.kConvOut],
					]),
				);
				pass.dispatchWorkgroups(kvConvWgX, convWgY);
				pass.setPipeline(this.copySlice);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, `cpStK:${step.cacheIdx}`, this.copySlice, [
						[0, copyStateKVU],
						[1, arena.stateTmpKV],
						[2, vc.kConvState],
					]),
				);
				pass.dispatchWorkgroups(Math.ceil((3 * nKV) / 64));

				pass.setPipeline(this.dynamicSconv);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, `dscV:${step.layerIdx}:${step.cacheIdx}:${T}`, this.dynamicSconv, [
						[0, sconvKVU],
						[1, arena.vStageSlice],
						[2, lw.vDynStaticW!],
						[3, arena.vDynBuf],
						[4, vc.vConvState],
						[5, arena.stateTmpKV],
						[6, arena.vConvOut],
					]),
				);
				pass.dispatchWorkgroups(kvConvWgX, convWgY);
				pass.setPipeline(this.copySlice);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, `cpStV:${step.cacheIdx}`, this.copySlice, [
						[0, copyStateKVU],
						[1, arena.stateTmpKV],
						[2, vc.vConvState],
					]),
				);
				pass.dispatchWorkgroups(Math.ceil((3 * nKV) / 64));
			}

			// 4. Pack [Q, K, V, R] -> KV35 Hadamard Prep + BQ=32 FlashAttention-2 (all 48 visits!)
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

			const prepRows = 2 * cfg.numAttentionHeads + cfg.numKeyValueHeads;
			if (lw.isSliding) {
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
							[5, arena.slideKv35Data!],
							[6, arena.slideKv35Meta!],
						]),
					);
					pass.dispatchWorkgroups(prepRows, ps.subT);
					vc.packDispatches++;
				}

				pass.setPipeline(this.kv35Fa2.attention);
				pass.setBindGroup(
					0,
					this.bg(this.kv35Fa2.attention, [
						[0, slideFa2U!],
						[1, arena.qPrepped],
						[2, arena.slideKv35Data!],
						[3, arena.slideKv35Meta!],
						[4, arena.rPrepped],
						[5, lw.relTableBuf],
						[6, arena.sinkProjSlice],
						[7, arena.gateProjSlice],
						[8, arena.attnOut],
					]),
				);
				pass.dispatchWorkgroups(slideFa2Disp!.wgX, slideFa2Disp!.wgY);
				vc.sdpaDispatches++;

				pass.setPipeline(this.copyKv35Slots);
				pass.setBindGroup(
					0,
					this.bg(this.copyKv35Slots, [
						[0, slideCopyOutU!],
						[1, arena.slideKv35Data!],
						[2, arena.slideKv35Meta!],
						[3, vc.slotA],
						[4, vc.slotB],
					]),
				);
				pass.dispatchWorkgroups(keepCount, cfg.numKeyValueHeads);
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
				vc.sdpaDispatches++;
			}

			// 5. Q3A/Q4 Wo projection + post-attention static short-conv + residual/boundary update
			const woW = host.quantizedWeightsOf(lw.wo)!;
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
			pass.setPipeline(this.copySlice);
			pass.setBindGroup(
				0,
				this.bgCached(arena, host, `cpStA:${step.cacheIdx}`, this.copySlice, [
					[0, copyStateHU],
					[1, arena.stateTmpH],
					[2, vc.attnConvState],
				]),
			);
			pass.dispatchWorkgroups(Math.ceil((3 * H) / 64));

			if (step.isBoundary) {
				copyFloats(arena.xCur, 0, arena.blocks, numBlocks * T * H, T * H, `cpBlk:${T}:${numBlocks}`, `cp:x2blk:${T}:${numBlocks}`);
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

			// 6. MLP input (AttnRes + optional MessageGate + RMSNorm) -> arena.mlpIn
			const mlpS = numBlocks + 1;
			const mlpApplyNorm = !isMsgPass ? 1 : 0;
			const mlpArKey = `ar:${T}:${mlpS}:1:${mlpApplyNorm}`;
			const mlpArU = this.getUniform(arena, mlpArKey, () =>
				u32Ab([T, mlpS, 1, H, mlpApplyNorm, epsU32, 0, 0]),
			);
			pass.setPipeline(this.attnRes);
			pass.setBindGroup(
				0,
				this.bgCached(arena, host, `arM:${step.layerIdx}:${mlpArKey}`, this.attnRes, [
					[0, mlpArU],
					[1, arena.blocks],
					[2, arena.xCur],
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
			pass.setPipeline(this.routerLogits);
			pass.setBindGroup(
				0,
				this.bgCached(arena, host, `rLog:${step.layerIdx}:${T}`, this.routerLogits, [
					[0, routerLogitsU],
					[1, arena.mlpIn],
					[2, lw.gateWeight],
					[3, arena.routerLogits],
				]),
			);
			pass.dispatchWorkgroups(Math.ceil(E / 4), Math.ceil(T / 8));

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

		const encodeVisitReduce = (activePass: GPUComputePassEncoder, lw: PrefillLayerView, addResidual = false) => {
			pass = activePass;
			const reduceU = addResidual
				? this.getUniform(arena, `moeRedAdd:${T}`, () => {
						const u = reduceTokensUniform(T, H, topK, true);
						return u.slice().buffer;
					})
				: moeReduceU;
			const reduceKey = addResidual ? "moeRedAdd" : "moeRed";
			if (lw.q25W13 && lw.q25W2 && this.q25KStep) {
				pass.setPipeline(this.q25KStep.reduceTokens);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, `${reduceKey}:q25:${T}`, this.q25KStep.reduceTokens, [
						[0, reduceU],
						[1, arena.moePair],
						[2, arena.moeOut],
					]),
				);
				pass.dispatchWorkgroups(Math.ceil(H / 64), T);
			} else if (lw.q3W13 && lw.q3W2 && this.q3KStep) {
				pass.setPipeline(this.q3KStep.reduceTokens);
				pass.setBindGroup(
					0,
					this.bgCached(arena, host, `${reduceKey}:q3:${T}`, this.q3KStep.reduceTokens, [
						[0, reduceU],
						[1, arena.moePair],
						[2, arena.moeOut],
					]),
				);
				pass.dispatchWorkgroups(Math.ceil(H / 64), T);
			} else {
				throw new Error("Batched prefill requires Q2.5_G64 or Q3_G64 expert weights on every layer");
			}
		};

		const encodeVisitMoe = (activePass: GPUComputePassEncoder, layerIdx: number, lw: PrefillLayerView, runReduce: boolean) => {
			pass = activePass;
			// 8. Batched K-Step MoE: 0-ULP 2D f16 BK=64 TILE_M=16 for Q2.5 T >= 128, TILE_M=8 for T >= 96,
			//    TILE_M=8 direct grid-stride for T >= 64, TILE_M=2 for small T < 64.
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
				} else {
					const q25Build = useTile8
						? (this.useQ25M16Prefill ? this.q25PrefillF16?.buildTilesFastM8 : null) ?? this.q25KStep.buildTiles
						: this.q25KStep.buildTilesM2;
					const q25Gu = useTile8 ? this.q25KStep.gateUpDirect : this.q25KStep.gateUpM2Direct;
					const q25Dn = useTile8 ? this.q25KStep.downDirect : this.q25KStep.downM2Direct;
					const q25GuWgX = useTile8 ? q25KStepDirectGateUpWorkgroupsX(I) : q25M2GateUpWorkgroupsX(I);
					const q25DnWgX = useTile8 ? q25KStepDirectDownWorkgroupsX(H) : q25M2DownWorkgroupsX(H);
					const q25Tag = useTile8
						? this.useQ25M16Prefill && this.q25PrefillF16?.buildTilesFastM8
							? "m8df"
							: "m8d"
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
					pass.dispatchWorkgroups(q25GuWgX, q25DirectWgY);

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
					pass.dispatchWorkgroups(q25DnWgX, q25DirectWgY);
				}

				if (runReduce) encodeVisitReduce(pass, lw);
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

				if (runReduce) encodeVisitReduce(pass, lw);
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
			pass.setPipeline(this.copySlice);
			pass.setBindGroup(
				0,
				this.bgCached(arena, host, `cpStM:${step.cacheIdx}`, this.copySlice, [
					[0, copyStateHU],
					[1, arena.stateTmpH],
					[2, vc.mlpConvState],
				]),
			);
			pass.dispatchWorkgroups(Math.ceil((3 * H) / 64));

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
		};

		return { prepareEmbed, prepareEmbedAsync, encodeEmbed, encodeVisitPreMoe, encodeVisitMoe, encodeVisitReduce, encodeVisitPostMoe };
	}
}
