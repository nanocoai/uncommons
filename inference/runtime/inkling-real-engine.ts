// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Production zero-conversion WebGPU forward-pass engine for published `thinkingmachines/Inkling-2-Mini @ fcd43a4`.
// Loads native BF16 + NVFP4 + MXFP8 safetensors directly into 256B-aligned multi-GPUBuffer banks
// (skipping the 0.637 GB vision tower; zero Python conversion) and executes the complete 48-visit
// looped MoE forward pass in ONE GPU command-buffer submission per token, wiring:
//   - `inference/loader/safetensors.ts`        (HTTP 206 Range parser, 256B bank planner, quant validator)
//   - `inference/webgpu/bf16-dense.ts`         (BF16 embed, matvec/softcap, static & dynamic sconv, AttnRes)
//   - `inference/webgpu/inkling-attention.ts`  (L2-clip + V-norm + log-scale prep, f16/Q8 KV, biased+sink+gated SDPA)
//   - `inference/webgpu/inkling-loop-router.ts`(BF16 sigmoid+bias router, Cross-Pass AttnRes, BF16-down MessageGate)
//   - `inference/webgpu/nvfp4-kernels.ts`      (native interleaved NVFP4 & MXFP8 SiTU expertGateUp + expertDown)

import {
	decodeBf16ToF32,
	extractInklingMessageQueries,
	fetchSafetensorsHeader,
	parseInklingQuantConfig,
	parseSafetensorsBuffer,
	planSafetensorsGpuBanks,
	type GpuBankPlan,
} from "../loader/safetensors.ts";
import { sleepAbortable, type InklingGpuPacing } from "./inkling-power-policy.ts";
import {
	CpuEmbedGpuUploader,
	CpuIndexedEmbedTable,
	type PagedCpuEmbedStats,
	type PagedCpuEmbedTable,
} from "../loader/inkling-cpu-embed.ts";
import {
	BOUNDED_GATE_MAX_TOPK,
	BOUNDED_GATE_MAX_VISITS,
	BOUNDED_GATE_MISS,
	BoundedIndirectGate,
	type BoundedGateReadback,
} from "../webgpu/inkling-bounded-indirect-gate.ts";
import { inklingExpertUploadBatchSize, planInklingExpertUploads } from "../loader/inkling-expert-upload-plan.ts";
import type { OpenPack } from "../loader/inkling-opfs-store.ts";
import type {
	BoundedExpertCacheStats,
	BoundedExpertController,
	BoundedExpertEvictionPolicy,
	BoundedExpertPlacementPolicy,
} from "../loader/inkling-bounded-expert-cache.ts";
import {
	loadPreQuantizedPackToGpu,
	type PreQuantizedEngineWeights,
	type ProgressiveExpertController,
	type ProgressiveExpertCoord,
	type ProgressiveExpertProgress,
} from "../loader/inkling-pack-loader.ts";
import {
	STATIC_SCONV_INV_SCALE,
	attnResParams,
	bf16EmbedParams,
	bf16MatvecParams,
	bf16MatvecWorkgroups,
	createBf16DensePipelines,
	sconvParams,
	type Bf16DensePipelines,
} from "../webgpu/bf16-dense.ts";
import {
	CHUNK,
	createInklingAttentionPipelines,
	inklingAttentionEncoder,
	inklingAttentionParams,
	inklingAttentionSpan,
	inklingPrepCall,
	inklingPrepParams,
	kvCombinedMetaWordsQ8,
	kvCombinedWordsQ8,
	kvSlotWordsF16,
	packPrepScales,
	transposeRelProj,
	type InklingAttentionPipelines,
	type KvFormat,
} from "../webgpu/inkling-attention.ts";
import {
	buildQ4EmbedTable,
	Q4_EMBED_GATHER_WGSL,
	q4EmbedGatherParams,
	q4EmbedGatherWorkgroups,
	type Q4EmbedTable,
} from "../loader/inkling-gpu-embed-q4.ts";
import {
	createInklingKv35Pipelines,
	inklingAttentionKv35Encoder,
	inklingPrepKv35Call,
	kvCombinedMetaWordsKv35,
	kvCombinedWordsKv35,
	type InklingKv35Pipelines,
} from "../kv/inkling-hadamard-kv35.ts";
import { DEPTH_MIX_MAX_BLOCKS, createInklingDepthMixPipelines } from "../webgpu/inkling-depth-mix.ts";
import {
	FUSED_VISIT_MAX_BLOCKS,
	FUSED_VISIT_MAX_HIDDEN,
	createInklingFusedVisitPipelines,
	crossPassMessagesCachedParams,
	depthMixConvTailMultiQParams,
	kvSconvPackDynamicParams,
	kvSconvPackStaticParams,
	kvSconvPackWorkgroups,
	msgGateDownFusedNormParams,
	msgGatePostNormVec4Params,
	msgGatePostNormVec4Workgroups,
	type InklingFusedVisitPipelines,
} from "../webgpu/inkling-fused-visit-ops.ts";
import {
	createInklingDenseQuantPipelines,
	denseQuantBufferSizes,
	denseQuantMatvecParams,
	denseQuantMatvecWorkgroups,
	denseQuantizeDispatch,
	denseQuantizeParams,
	type DenseQuantRowsPerSubgroup,
	type DenseQuantStorageFormat,
} from "../webgpu/inkling-dense-quant.ts";
import { createInklingDenseQ3Pipelines, q3DenseBufferSizes, q3DenseQuantizeDispatch } from "../quant/inkling-dense-q3.ts";
import {
	createInklingLoopRouterPipelines,
	type InklingLoopRouterPipelines,
} from "../webgpu/inkling-loop-router.ts";
import { nvfp4ExpertScales } from "../webgpu/fp-formats.ts";
import { SAMPLE_PARAMS_BYTES, compileSampledPipeline, sampleParams, sampledRealArgmaxPass1WGSL, type InklingSampling } from "../webgpu/inkling-sampling.ts";
import {
	createFpDecodePipeline,
	fpDims,
	fpWorkgroupsFor,
	type FpVariant,
} from "../webgpu/nvfp4-kernels.ts";
import {
	createQ3KStepPipelines,
	mxfp8ToQ3WGSL,
	nvfp4ToQ3WGSL,
	q3KStepDims,
	q3RequantDispatch,
} from "../webgpu/inkling-q3-kstep-moe.ts";
import {
	createStreamingMoePipelines,
	streamingMoeDispatch,
	streamingReduceUniform,
} from "../webgpu/inkling-streaming-moe.ts";
import { reduceTokensUniform } from "../webgpu/nvfp4-grouped-moe.ts";
import {
	mxfp8ToQ25WGSL,
	nvfp4ToQ25WGSL,
	planInklingMixedQuantization,
	q25RequantDispatch,
} from "../quant/inkling-mixed-moe-quant.ts";
import { createQ25StreamingPipelines, q25StreamingDispatch } from "../quant/inkling-q25-streaming-moe.ts";
import {
	KSTEP_EXPERT_TILE_BYTES,
	kstepDownWorkgroupsX,
	kstepGateUpWorkgroupsX,
	kstepPlanUniform,
	maxKStepTiles,
} from "../webgpu/nvfp4-kstep-moe.ts";
import {
	buildVisitSchedule,
	isLoopLayer,
	isSlidingLayer,
	logicalVisits,
	parseInklingNativeCapture,
	parseInklingRealConfig,
	validateInklingSafetensorsHeader,
	type InklingHeaderValidation,
	type InklingRealConfig,
	type VisitStepSpec,
} from "./inkling-real-types.ts";
import {
	BOUNDED_PREFILL_DEFAULT_SUPER_BATCH_TOKENS,
	InklingRealBatchedPrefill,
	REAL_PREFILL_MAX_CHUNK,
	REAL_PREFILL_MIN_CHUNK,
	type BoundedSuperBatchChunk,
	type InklingRealPrefillHost,
	type PrefillFusedAttnStarts,
} from "./inkling-real-prefill.ts";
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

// ---------------------------------------------------------------------------
// Minimal Engine Glue WGSL (RMSNorm-BF16, VecAdd, PackAttnPrep, 2-Pass Argmax)
// ---------------------------------------------------------------------------

const WEIGHTED_RMS_NORM_BF16_WGSL = /* wgsl */ `
struct RmsParams { hidden: u32, eps: f32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<uniform> p: RmsParams;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> Wbf16: array<u32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;
var<workgroup> sh_ss: array<f32, 128>;
var<workgroup> sh_inv: f32;

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) lid: u32) {
	let H = p.hidden;
	var acc = 0.0;
	var i = lid;
	while (i < H) {
		let v = X[i];
		acc += v * v;
		i += 128u;
	}
	sh_ss[lid] = acc;
	workgroupBarrier();
	for (var st = 64u; st > 0u; st >>= 1u) {
		if (lid < st) { sh_ss[lid] += sh_ss[lid + st]; }
		workgroupBarrier();
	}
	if (lid == 0u) { sh_inv = inverseSqrt(sh_ss[0] / f32(H) + p.eps); }
	workgroupBarrier();
	let inv = sh_inv;
	let pairs = H >> 1u;
	var pi = lid;
	while (pi < pairs) {
		let w = Wbf16[pi];
		let w0 = bitcast<f32>(w << 16u);
		let w1 = bitcast<f32>(w & 0xffff0000u);
		let j = pi << 1u;
		Out[j] = X[j] * inv * w0;
		Out[j + 1u] = X[j + 1u] * inv * w1;
		pi += 128u;
	}
}`;

/**
 * In-pass vec4 copy and zero fill. They replace encoder-level copyBufferToBuffer / clearBuffer inside decode,
 * so an unprofiled token records into one compute pass (WebGPU scopes usage per dispatch, so ordering holds).
 */
const COPY_FILL_VEC4_WGSL = /* wgsl */ `
struct CopyParams { count: u32, srcOff: u32, dstOff: u32, fill: u32 }
@group(0) @binding(0) var<uniform> p: CopyParams;
@group(0) @binding(1) var<storage, read> Src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> Dst: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let i = gid.x;
	if (i >= p.count) { return; }
	Dst[p.dstOff + i] = select(Src[p.srcOff + i], vec4<f32>(0.0), p.fill != 0u);
}`;

const VEC_ADD_WGSL = /* wgsl */ `
struct AddParams { len: u32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> p: AddParams;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let i = gid.x;
	if (i >= p.len) { return; }
	Out[i] = A[i] + B[i];
}`;

const PACK_ATTN_PREP_WGSL = /* wgsl */ `
struct PackParams { nQ: u32, nKV: u32, nR: u32, _p0: u32 }
@group(0) @binding(0) var<uniform> p: PackParams;
@group(0) @binding(1) var<storage, read> Q: array<f32>;
@group(0) @binding(2) var<storage, read> K: array<f32>;
@group(0) @binding(3) var<storage, read> V: array<f32>;
@group(0) @binding(4) var<storage, read> R: array<f32>;
@group(0) @binding(5) var<storage, read_write> Out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let i = gid.x;
	let o1 = p.nQ;
	let o2 = o1 + p.nKV;
	let o3 = o2 + p.nKV;
	let tot = o3 + p.nR;
	if (i >= tot) { return; }
	if (i < o1) { Out[i] = Q[i]; }
	else if (i < o2) { Out[i] = K[i - o1]; }
	else if (i < o3) { Out[i] = V[i - o2]; }
	else { Out[i] = R[i - o3]; }
}`;

const PACK_QR_WGSL = /* wgsl */ `
struct PackQrParams { nQ: u32, nKV: u32, nR: u32, _p0: u32 }
@group(0) @binding(0) var<uniform> p: PackQrParams;
@group(0) @binding(1) var<storage, read> Q: array<f32>;
@group(0) @binding(2) var<storage, read> R: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let i = gid.x;
	if (i < p.nQ) {
		Out[i] = Q[i];
	} else {
		let r = i - p.nQ;
		if (r < p.nR) { Out[p.nQ + 2u * p.nKV + r] = R[r]; }
	}
}`;

const FUSED_PROJ_KV_SCONV_PACK_STATIC_WGSL = /* wgsl */ `
const INV_SCALE: f32 = ${STATIC_SCONV_INV_SCALE};
struct Params { nQ: u32, nKV: u32, nR: u32, qOff: u32, kOff: u32, vOff: u32, rOff: u32, _p0: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> ProjOut: array<f32>;
@group(0) @binding(2) var<storage, read> KW: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> VW: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> KState: array<f32>;
@group(0) @binding(5) var<storage, read_write> VState: array<f32>;
@group(0) @binding(6) var<storage, read_write> PrepOut: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let idx = gid.x;
	let o1 = p.nQ;
	let o2 = o1 + p.nKV;
	let o3 = o2 + p.nKV;
	let tot = o3 + p.nR;
	if (idx >= tot) { return; }
	if (idx < o1) {
		PrepOut[idx] = ProjOut[p.qOff + idx];
		return;
	}
	if (idx < o2) {
		let c = idx - o1;
		let C = p.nKV;
		let s0 = KState[c];
		let s1 = KState[C + c];
		let s2 = KState[2u * C + c];
		let x = ProjOut[p.kOff + c];
		let wp = KW[c];
		let w0 = bitcast<f32>(wp.x << 16u);
		let w1 = bitcast<f32>(wp.x & 0xffff0000u);
		let w2 = bitcast<f32>(wp.y << 16u);
		let w3 = bitcast<f32>(wp.y & 0xffff0000u);
		KState[c] = s1;
		KState[C + c] = s2;
		KState[2u * C + c] = x;
		PrepOut[idx] = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * x + x) * INV_SCALE;
		return;
	}
	if (idx < o3) {
		let c = idx - o2;
		let C = p.nKV;
		let s0 = VState[c];
		let s1 = VState[C + c];
		let s2 = VState[2u * C + c];
		let x = ProjOut[p.vOff + c];
		let wp = VW[c];
		let w0 = bitcast<f32>(wp.x << 16u);
		let w1 = bitcast<f32>(wp.x & 0xffff0000u);
		let w2 = bitcast<f32>(wp.y << 16u);
		let w3 = bitcast<f32>(wp.y & 0xffff0000u);
		VState[c] = s1;
		VState[C + c] = s2;
		VState[2u * C + c] = x;
		PrepOut[idx] = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * x + x) * INV_SCALE;
		return;
	}
	PrepOut[idx] = ProjOut[p.rOff + (idx - o3)];
}`;

const FUSED_PROJ_KV_SCONV_PACK_DYNAMIC_WGSL = /* wgsl */ `
const INV_SCALE: f32 = 0.3333333333333333;
struct Params {
	nQ: u32, nKV: u32, nR: u32, numHeads: u32,
	headDim: u32, vDynHeadOff: u32, qOff: u32, kOff: u32,
	vOff: u32, rOff: u32, _p0: u32, _p1: u32,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> ProjOut: array<f32>;
@group(0) @binding(2) var<storage, read> KStaticW: array<u32>;
@group(0) @binding(3) var<storage, read> VStaticW: array<u32>;
@group(0) @binding(4) var<storage, read> KVDynW: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> KState: array<f32>;
@group(0) @binding(6) var<storage, read_write> VState: array<f32>;
@group(0) @binding(7) var<storage, read_write> PrepOut: array<f32>;

fn readBf16K(bufIdx: u32) -> f32 {
	let w = KStaticW[bufIdx >> 1u];
	return select(bitcast<f32>(w << 16u), bitcast<f32>(w & 0xffff0000u), (bufIdx & 1u) != 0u);
}
fn readBf16V(bufIdx: u32) -> f32 {
	let w = VStaticW[bufIdx >> 1u];
	return select(bitcast<f32>(w << 16u), bitcast<f32>(w & 0xffff0000u), (bufIdx & 1u) != 0u);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let idx = gid.x;
	let o1 = p.nQ;
	let o2 = o1 + p.nKV;
	let o3 = o2 + p.nKV;
	let tot = o3 + p.nR;
	if (idx >= tot) { return; }
	if (idx < o1) {
		PrepOut[idx] = ProjOut[p.qOff + idx];
		return;
	}
	if (idx < o2) {
		let c = idx - o1;
		let C = p.nKV;
		let h = c / p.headDim;
		let s0 = KState[c];
		let s1 = KState[C + c];
		let s2 = KState[2u * C + c];
		let x = ProjOut[p.kOff + c];
		let dw = KVDynW[h];
		let w0 = readBf16K(c) + dw.x;
		let w1 = readBf16K(C + c) + dw.y;
		let w2 = readBf16K(2u * C + c) + dw.z;
		let w3 = readBf16K(3u * C + c) + dw.w;
		KState[c] = s1;
		KState[C + c] = s2;
		KState[2u * C + c] = x;
		PrepOut[idx] = (w0 * x + w1 * s2 + w2 * s1 + w3 * s0 + x) * INV_SCALE;
		return;
	}
	if (idx < o3) {
		let c = idx - o2;
		let C = p.nKV;
		let h = c / p.headDim;
		let s0 = VState[c];
		let s1 = VState[C + c];
		let s2 = VState[2u * C + c];
		let x = ProjOut[p.vOff + c];
		let dw = KVDynW[p.vDynHeadOff + h];
		let w0 = readBf16V(c) + dw.x;
		let w1 = readBf16V(C + c) + dw.y;
		let w2 = readBf16V(2u * C + c) + dw.z;
		let w3 = readBf16V(3u * C + c) + dw.w;
		VState[c] = s1;
		VState[C + c] = s2;
		VState[2u * C + c] = x;
		PrepOut[idx] = (w0 * x + w1 * s2 + w2 * s1 + w3 * s0 + x) * INV_SCALE;
		return;
	}
	PrepOut[idx] = ProjOut[p.rOff + (idx - o3)];
}`;

const ARGMAX_PASS1_WGSL = /* wgsl */ `
struct ArgmaxParams { len: u32, numGroups: u32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<uniform> p: ArgmaxParams;
@group(0) @binding(1) var<storage, read> Logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> OutVal: array<f32>;
@group(0) @binding(3) var<storage, read_write> OutIdx: array<u32>;
var<workgroup> sh_v: array<f32, 256>;
var<workgroup> sh_i: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
	let stride = p.numGroups * 256u;
	var negativeInfinityBits = 0xff800000u;
	var bestV = bitcast<f32>(negativeInfinityBits);
	var bestI = p.len;
	var idx = wg.x * 256u + lid;
	while (idx < p.len) {
		let v = Logits[idx];
		if (v > bestV || (v == bestV && idx < bestI)) {
			bestV = v;
			bestI = idx;
		}
		idx += stride;
	}
	sh_v[lid] = bestV;
	sh_i[lid] = bestI;
	workgroupBarrier();
	for (var st = 128u; st > 0u; st >>= 1u) {
		if (lid < st) {
			let rv = sh_v[lid + st];
			let ri = sh_i[lid + st];
			if (rv > sh_v[lid] || (rv == sh_v[lid] && ri < sh_i[lid])) {
				sh_v[lid] = rv;
				sh_i[lid] = ri;
			}
		}
		workgroupBarrier();
	}
	if (lid == 0u) {
		OutVal[wg.x] = sh_v[0];
		OutIdx[wg.x] = sh_i[0];
	}
}`;

const ARGMAX_PASS2_WGSL = /* wgsl */ `
struct ArgmaxParams { len: u32, numGroups: u32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<uniform> p: ArgmaxParams;
@group(0) @binding(1) var<storage, read> InVal: array<f32>;
@group(0) @binding(2) var<storage, read> InIdx: array<u32>;
@group(0) @binding(3) var<storage, read_write> OutToken: array<u32>;
var<workgroup> sh_v: array<f32, 256>;
var<workgroup> sh_i: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
	var negativeInfinityBits = 0xff800000u;
	var bestV = bitcast<f32>(negativeInfinityBits);
	var bestI = 0xffffffffu;
	var g = lid;
	while (g < p.numGroups) {
		let v = InVal[g];
		let i = InIdx[g];
		if (v > bestV || (v == bestV && i < bestI)) {
			bestV = v;
			bestI = i;
		}
		g += 256u;
	}
	sh_v[lid] = bestV;
	sh_i[lid] = bestI;
	workgroupBarrier();
	for (var st = 128u; st > 0u; st >>= 1u) {
		if (lid < st) {
			let rv = sh_v[lid + st];
			let ri = sh_i[lid + st];
			if (rv > sh_v[lid] || (rv == sh_v[lid] && ri < sh_i[lid])) {
				sh_v[lid] = rv;
				sh_i[lid] = ri;
			}
		}
		workgroupBarrier();
	}
	if (lid == 0u) { OutToken[0] = sh_i[0]; }
}`;

// ---------------------------------------------------------------------------
// Engine Options, Stats & Internal Resource Descriptors
// ---------------------------------------------------------------------------

/** Prompt-token submissions `runPrefill` lets run ahead of the GPU before waiting for it. */
const PREFILL_SUBMITS_IN_FLIGHT = 8;

/**
 * Largest step, in positions, by which the global KV cache grows. Below this size the cache doubles; from here on a
 * long chat holds at most this many unused positions instead of up to half the context window.
 */
const KV_GROWTH_STEP_POSITIONS = 32768;

/**
 * WebGPU reports out-of-memory as a GPUOutOfMemoryError, which isn't an Error: the handler printed it as
 * "[object GPUOutOfMemoryError]" and kept the runtime, so every later turn tried the same growth and failed. Throw an
 * Error that says "WebGPU out of memory" instead; the handler treats that like a lost device, so the host reloads the
 * runtime (which can lower the expert budget) rather than keep a runtime that can't grow, or one that was destroyed.
 */
function kvGrowthError(error: unknown, rollbackError: unknown, positions: number): unknown {
	const OutOfMemory = (globalThis as { GPUOutOfMemoryError?: abstract new (...args: never[]) => { message: string } }).GPUOutOfMemoryError;
	const outOfMemory = OutOfMemory && [error, rollbackError].find((e): e is { message: string } => e instanceof OutOfMemory);
	if (!outOfMemory) return error;
	const destroyed = rollbackError === undefined ? "" : "; undoing it failed too, so the engine was destroyed";
	return new Error(`WebGPU out of memory growing the KV cache to ${positions} positions${destroyed}: ${outOfMemory.message}`, { cause: error });
}

export type RealEngineKvFormat = KvFormat | "kv35_hadamard";

export interface InklingKvVisitStats {
	cacheIdx: number;
	layerIdx: number;
	passIdx: number;
	isSliding: boolean;
	kvFormat: RealEngineKvFormat;
	slotABytes: number;
	slotBBytes: number;
	packDispatches: number;
	sdpaDispatches: number;
	resetClears: number;
}

export interface InklingKvCacheSummary {
	kvFormat: RealEngineKvFormat;
	kv35SubgroupsActive: boolean;
	physicalLayersCovered: number;
	visitCount: number;
	totalBytes: number;
	resetCount: number;
	perVisit: ReadonlyArray<InklingKvVisitStats>;
}

function validateRealKvFormat(kvFormat: RealEngineKvFormat | undefined, headDim: number): RealEngineKvFormat {
	const fmt = kvFormat ?? "f16";
	if (fmt !== "f16" && fmt !== "q8" && fmt !== "kv35_hadamard") {
		throw new RangeError(`Unknown kvFormat "${String(fmt)}"`);
	}
	if (fmt === "kv35_hadamard" && headDim !== 128) {
		throw new RangeError(`kvFormat "kv35_hadamard" requires headDim === 128 (got ${headDim})`);
	}
	return fmt;
}

function resolveDenseFormats(opts: InklingRealEngineOptions): {
	denseFormat: "bf16" | InklingDenseFormat;
	lmHeadFormat: "bf16" | InklingDenseFormat;
} {
	const denseFormat = opts.denseFormat ?? "bf16";
	const lmHeadFormat = opts.lmHeadFormat ?? denseFormat;
	for (const [name, format] of [["denseFormat", denseFormat], ["lmHeadFormat", lmHeadFormat]] as const) {
		if (!["bf16", "q8", "q6", "q4", "q3a", "q3s"].includes(format)) {
			throw new RangeError(`Unknown ${name} "${String(format)}"`);
		}
	}
	return { denseFormat, lmHeadFormat };
}

function resolveEmbedPlacement(opts: InklingRealEngineOptions): "gpu" | "cpu" {
	const placement = opts.embedPlacement ?? "gpu";
	if (placement !== "gpu" && placement !== "cpu") throw new RangeError(`Unknown embedPlacement "${String(placement)}"`);
	return placement;
}

export interface InklingRealEngineOptions {
	/** Cancel a remote checkpoint load, including metadata and streamed tensor requests. */
	signal?: AbortSignal;
	/** Keep the BF16 embedding table on the CPU and upload one decoded row per step. Default "gpu".
	 * CPU placement uses serial decode even when pipelined is requested, since the next row ID needs a CPU readback.
	 */
	embedPlacement?: "gpu" | "cpu";
	/**
	 * With `embedPlacement: "cpu"`, quantize the host embedding into a GPU Q4_G64 table (259 MB for Inkling 2 Mini) at
	 * load, look rows up on the GPU and release the 922 MB host table. Token IDs can then come from the previous step's
	 * GPU argmax, so pipelined decode works on the 16 GB profile. Rows differ from BF16 by Q4 rounding (measured at the
	 * BF16-ulp noise floor on teacher-forced top-1). Default false.
	 */
	gpuQ4Embed?: boolean;
	/**
	 * Track 6m: Keep `embedPlacement: "cpu"` rows in a bounded lazy-slab OPFS-backed LRU cache on `fromPack`
	 * (default `true` whenever local OPFS or explicitly enabled, and `!gpuQ4Embed`). Pass `false` for legacy
	 * monolithic 883.4 MiB CPU RAM loading.
	 */
	pagedCpuEmbed?: boolean;
	/** Max rows held in `PagedCpuEmbedTable` (default `8192` -> <= 36.9 MiB on Inkling 2 Mini). */
	cpuEmbedMaxCacheRows?: number;
	/** Native expert uploads per requantization batch in fromUrl. Default 8; the expert count restores whole-tensor loading. */
	expertUploadBatchSize?: number;
	/**
	 * KV cache storage and attention format. `"f16"` (default) and `"q8"` run `inkling-attention.ts`;
	 * `"kv35_hadamard"` (opt-in, requires `headDim === 128`) runs the 3.5-bit orthogonal Hadamard
	 * PosBlock8 KV cache (`inference/kv/inkling-hadamard-kv35.ts`, 112 B/slot, 4.57x smaller than f16)
	 * across all logical visits.
	 */
	kvFormat?: RealEngineKvFormat;
	/**
	 * Optional lossy dense projections and LM head. Published BF16 weights remain the default.
	 * `"q3a"` (3.50 bpw, asymmetric) and `"q3s"` (3.25 bpw, symmetric 8-level) are Q3_G64 with MSE outlier clipping
	 * (`inference/quant/inkling-dense-q3.ts`); both cut dense bytes per token by about a quarter vs `"q4"`.
	 */
	denseFormat?: "bf16" | InklingDenseFormat;
	/** LM-head precision, defaulting to denseFormat. Allows Q3A/Q3S attention with a Q4 head, or a retained BF16 head. */
	lmHeadFormat?: "bf16" | InklingDenseFormat;
	/**
	 * With Q8/Q6 dense projections, run the six attention input projections (k, v, q, gate, r, sink) as one
	 * matvec per visit over row-concatenated weights, each row block reading its own q/k/v input. Results are
	 * bitwise identical to separate dispatches. Default true; false keeps one dispatch per projection for A/B checks.
	 */
	fusedAttnProjections?: boolean;
	/**
	 * With Q8/Q6/Q4 dense projections loaded through `fromUrl`, plan the BF16 dense projection and unembed tensors into
	 * banks of their own and destroy those banks once they are re-quantized, so they do not stay resident next to
	 * their quantized copies (2.22 GB on the published checkpoint). Default true; false keeps them resident.
	 */
	releaseQuantizedSources?: boolean;
	/**
	 * Routed-expert weight format. `"native"` (default) runs the published NVFP4/MXFP8 experts. The others re-quantize
	 * every expert on the GPU at load, at a measured quality cost (real checkpoint, teacher-forced top-1 agreement with
	 * native; docs/benchmarks/2b.1-*.md):
	 * - `"q3"`: sym-MSE `Q3_G64` (3.25 bpw), kernels per `q3Kernel`. Top-1 93.9% on code, 90.2% on prose.
	 * - `"q25"`: `Q25_G64` (2.75 bpw, 5-level Lloyd-Max) with the streaming K=1 kernels of `inkling-q25-streaming-moe.ts`.
	 *   Top-1 91.8% / 87.0%.
	 * - `"mixed"`: Q3 on `mixedQ3Layers`, Q25 elsewhere.
	 * Through `fromUrl` each native expert tensor streams through a staging buffer into its low-bit format and is never
	 * resident; `releaseQuantizedSources: false` plans them into the banks and re-quantizes in place instead.
	 */
	moeFormat?: "native" | "q3" | "q25" | "mixed";
	/**
	 * Layers kept at Q3_G64 when `moeFormat` is `"mixed"`; every other layer runs Q25_G64 (2.75 bpw, 5-level Lloyd-Max,
	 * `inference/quant/`). Defaults to the `balanced-9.3gib` plan: the entry layer, the global-attention layers and the
	 * MXFP8 epilogue (0, 5, 11, 17, 20–23), so 36 of 48 expert visits run Q25 on the published model. Specify layers explicitly for other layer counts. Quality of that mix vs
	 * native: top-1 93.6% on code, 89.6% on prose (2b.1 doc). `"q25"` puts every layer at Q25.
	 */
	mixedQ3Layers?: readonly number[];
	/**
	 * Q3 expert kernels, for the Q3 layers of moeFormat "q3" or "mixed" (Q25 layers always use the streaming kernels).
	 * `"stream"` (default): K=1 streaming gateUp, topK-parallel down and topK reduce from `inkling-streaming-moe.ts`.
	 * `"kstep"`: the Q3 K-step kernels at K=1 (tile planner, gateUp, down, reduce), kept for A/B checks. Both read the
	 * same Q3_G64 buffers.
	 */
	q3Kernel?: "stream" | "kstep";
	/**
	 * Track 6e: on bounded-expert decode, check each capped layer's routed experts on the GPU instead of reading them
	 * back. All-hit tokens finish in one submit; the first miss turns the rest of the token into zero-workgroup indirect
	 * dispatches, and the CPU loads that layer's experts and resumes at its MoE. Same outputs and cache state as the
	 * readback path. Default false until a full-checkpoint A/B weighs saved syncs against Dawn's indirect validation.
	 */
	boundedIndirectGate?: boolean;
	messageGateDownPolicy?: "stored_bf16" | "float32";
	/** Hard limit on cached positions. Existing eager-allocation behavior is unchanged by default. */
	maxGlobalPositions?: number;
	/** Allocate global KV and attention scratch for this many positions initially, doubling on demand up to the hard limit. */
	initialGlobalPositions?: number;
	/** Use the unfused path for A/B parity and timing checks. */
	fusedDepthMix?: boolean;
	/**
	 * Wire Lever 2 fused visit ops (`inkling-fused-visit-ops.ts`: multi-query depthMixConvTailMultiQ,
	 * fused KV sconv+pack, fused MessageGate down-norm + vec4 post-norm, and cached cross-pass messages).
	 * Cuts ~344+ small dispatches/token (up to ~392 with Q3 MoE) on the 48-visit schedule. Default true when geometry is eligible.
	 */
	fusedVisitOps?: boolean;
	/**
	 * Run the fused visit ops' depth-mix tail with batched reductions (`depthMixConvTailMultiQBatched`):
	 * bit-identical output, one barrier pair per phase instead of one reduction per cached block per query.
	 * Needs subgroups with a subgroup size >= 8; otherwise the original tail runs. Default true.
	 */
	batchedDepthMixTail?: boolean;
	/**
	 * Run the depth-mix tail as the register-resident kernel (`depthMixConvTailMultiQReg`, 2.4j step 2). It uses 576
	 * threads when the caller created the device with `maxComputeInvocationsPerWorkgroup` and `maxComputeWorkgroupSizeX`
	 * >= 576 and the adapter reports subgroups of 32..64; otherwise 256 threads. It takes precedence over
	 * `batchedDepthMixTail` when available. Its reduction order differs, so logits match the batched tail only within
	 * FP32 rounding: on the full checkpoint, teacher-forced top-1 agreed on 254/256 steps for about 0.1 ms/token saved.
	 * Default false.
	 */
	regDepthMixTail?: boolean;
	forceWorkgroup?: boolean;
	maxBankBytes?: number;
	/** Number of checkpoint banks to stream concurrently. Defaults to one. */
	parallelTransfers?: number;
	useOpfsCache?: boolean;
	opfsCacheKey?: string;
	/** Enable Mission 2c.6 progressive boot on `fromPack`: load core tensors first, lazy-fetch cold experts on demand, and background-fill OPFS. */
	progressive?: boolean;
	/** Optional hot-expert list uploaded upfront during progressive boot before marking ready. */
	prewarmExperts?: ReadonlyArray<ProgressiveExpertCoord>;
	/** Auto-start background OPFS shard fill & GPU pump after progressive `fromPack` succeeds (default true). */
	autoBackgroundFill?: boolean;
	/** Concurrency for background OPFS shard fill (default 2). */
	backgroundFillConcurrency?: number;
	/**
	 * Minimum prompt token count in `prefill()` that switches a cold progressive engine to parallel bulk
	 * shard hydration (`hydrateAll`) before token 0 (default `32`, where expected unique expert coverage is
	 * ~87%). Short prompts (< threshold) stay on lazy on-demand `ensureExperts`; set `Infinity` to disable.
	 */
	progressiveBulkHydrateMinTokens?: number;
	/**
	 * Track 6a bounded GPU expert cache on `fromPack`: cap total GPU expert buffer bytes across all layers
	 * (e.g. `5.5 * 1024**3` or `6.0 * 1024**3` for `16gb-q25-v1`) with exact output parity and zero repack.
	 */
	maxExpertGpuBytes?: number;
	/** Optional explicit per-layer GPU expert slot capacities (`topK <= C_l <= E`) on `fromPack`. */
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
	 * Track 6c: Max tokens grouped into one phase-grouped layer-major bounded prefill super-batch
	 * (default 2048, clamped to <= 256 MiB transient GPU state; set 0 to force chunk-by-chunk prefill).
	 */
	boundedPrefillSuperBatchTokens?: number;
	onProgress?: (info: { phase: string; loadedBytes: number; totalBytes: number; percent: number }) => void;
	onProgressiveProgress?: (info: ProgressiveExpertProgress) => void;
}

/** Routed-expert storage: published NVFP4/MXFP8, or GPU re-quantized Q3_G64, Q25_G64, or a per-layer Q3/Q25 mix. */
export type InklingExpertFormat = "native" | "q3" | "q25" | "mixed";

/** Quantized dense projection formats: Q8/Q6/Q4 G64 (`inkling-dense-quant.ts`) or MSE-clipped Q3 G64. */
export type InklingDenseFormat = DenseQuantStorageFormat | "q3a" | "q3s";

/** Q3 layers of the `balanced-9.3gib` plan (inference/quant/inkling-mixed-moe-quant.ts), the default `mixedQ3Layers`. */
function balancedQ3Layers(): number[] {
	return planInklingMixedQuantization("balanced-9.3gib").layers.filter((l) => l.w13Precision === "q3").map((l) => l.layerIdx);
}

export type InklingGpuStage =
	"embed" | "loopMessages" | "attentionInput" | "attention" | "depthMix" | "router" | "experts" | "mlpConvolution" | "output";

interface InklingStepOptions {
	/** Prefill only: checked between prompt tokens, so a cancelled request stops reading its prompt. */
	signal?: AbortSignal;
	/** Optional battery-aware GPU pacing (caps prefill chunk width and inserts abortable cooldowns between drained chunks). */
	pacing?: InklingGpuPacing;
	profileStages?: boolean;
	readLogits?: boolean;
	captureTaps?: boolean;
}

export interface InklingGenerationResult {
	tokenIds: number[];
	ttftMs: number;
	decodeWallMs: number;
	decodeGpuMs: number | null;
	decodeTokensPerSecond: number | null;
	stopReason: "eos" | "length";
	/** Pipelined generate only: decode steps that ran after EOS because they were already in flight (0 or 1). */
	extraStepsAfterStop: number;
}

export interface InklingDecodeStreamOptions {
	/** Most tokens to emit (one decode step each). */
	maxNewTokens: number;
	/** Stop after emitting any of these ids. Defaults to the config EOS (none when it is null). */
	stopTokenIds?: readonly number[];
	/** Two steps in flight with GPU token feedback (default true). CPU embedding always runs serially. Tokens are identical either way. */
	pipelined?: boolean;
	/** Checked as each token arrives; once aborted, decoding stops after that token. */
	signal?: AbortSignal;
	/** Optional battery-aware GPU burst pacing (drains GPU queue every `decodeBurstTokens` for `decodeBurstGapMs`). */
	pacing?: InklingGpuPacing;
	/** Called for each emitted token, in order. Return false to stop after this token. Must not call the engine. */
	onToken?: (tokenId: number, index: number) => boolean | void;
}

export interface InklingDecodeStreamResult {
	/** Emitted tokens, in order. */
	tokenIds: number[];
	/**
	 * Tokens appended to the cache, in order: the anchor, then each emitted token but the last, and the last one too
	 * when a pipelined step was already in flight at the stop.
	 */
	fedTokenIds: number[];
	/**
	 * The newest token not yet in the cache; pass it to the next `decodeStream` call to continue. It is the last
	 * emitted token (or the anchor if none), except when the in-flight step also ran (`fedTokenIds.length ===
	 * tokenIds.length`): then it is that step's greedy prediction, which was not emitted, so a continuation should
	 * output it first.
	 */
	nextAnchor: number;
	/** "stop": a stop id was emitted; "callback": onToken returned false; "length": maxNewTokens reached. */
	stopReason: "stop" | "callback" | "aborted" | "length";
	wallMs: number;
	gpuMs: number | null;
	tokensPerSecond: number | null;
}

export interface InklingGpuStepResult {
	tokenId: number;
	nextToken: number;
	gpuMs: number | null;
	stageGpuMs?: Partial<Record<InklingGpuStage, number>>;
	wallMs: number;
	logits: Float32Array | null;
	taps: Map<number, Float32Array>;
}

export interface InklingCaptureParityReport {
	ok: boolean;
	stepsChecked: number;
	exactGreedyTokens: number;
	totalGreedyTokens: number;
	worstLogitMaxAbsErr: number;
	worstLogitRelErr: number;
	worstTapMaxAbsErr: number;
	worstTapRelErr: number;
	perStep: Array<{
		step: number;
		expectedToken: number;
		gpuToken: number;
		logitMaxAbsErr: number;
		tapMaxAbsErr: number;
	}>;
}

/** BF16 tensors that the Q8/Q6/Q4 dense path re-quantizes: attention projections, dynamic-conv projections, unembed. */
const QUANTIZED_SOURCE_RE =
	/^model\.llm\.(?:layers\.\d+\.attn\.(?:wq_du|gate_attn|wr_du|attn_sink_proj|wk_dv|wv_dv|wo_ud)\.weight|layers\.\d+\.attn\.[kv]_sconv\.weight_proj|unembed\.weight)$/;
function isQuantizedSource(name: string): boolean {
	return QUANTIZED_SOURCE_RE.test(name);
}

/** Where a token halted by the Track 6e expert gate picks up after the CPU loads the missing experts. */
interface GateResume {
	/** Schedule index whose experts missed; its attention and router already ran. */
	readonly visit: number;
	/** The first attempt's start, so wallMs covers the whole token. */
	readonly wallStart: number;
}

/** Internal Track 6v deferred-settle handle for 2-deep pipelined GPU-gated bounded decode. */
interface GatedPipelineAttempt {
	readonly gate: BoundedIndirectGate;
	readonly chainFrom: BoundedIndirectGate | null;
	submitted?: {
		readonly pos: number;
		readonly wallStart: number;
		readonly gate: BoundedIndirectGate;
		readonly statusPromise: Promise<BoundedGateReadback>;
	};
}

/** Wrap a compute pass so dispatchWorkgroups is a no-op while `skip()` is true (debugAblateStages). */
function gateDispatches(pass: GPUComputePassEncoder, skip: () => boolean): GPUComputePassEncoder {
	return new Proxy(pass, {
		get(target, prop) {
			if (prop === "dispatchWorkgroups") {
				return (x: number, y?: number, z?: number) => {
					if (!skip()) target.dispatchWorkgroups(x, y, z);
				};
			}
			if (prop === "dispatchWorkgroupsIndirect") {
				return (buffer: GPUBuffer, offset: number) => {
					if (!skip()) target.dispatchWorkgroupsIndirect(buffer, offset);
				};
			}
			const value = Reflect.get(target, prop, target);
			return typeof value === "function" ? value.bind(target) : value;
		},
	});
}

/** Native routed-expert tensors that the low-bit moeFormats re-quantize (weights and block scales; amax stays on the CPU). */
const EXPERT_SOURCE_RE = /^model\.llm\.layers\.\d+\.mlp\.experts\.w(?:13|2)_weight(?:_scale)?$/;
function isExpertSource(name: string): boolean {
	return EXPERT_SOURCE_RE.test(name);
}

interface GpuSliceBinding {
	buffer: GPUBuffer;
	offset: number;
	size: number;
}

interface QuantizedProjection {
	pipe: GPUComputePipeline;
	params: GPUBuffer;
	weights: GPUBuffer[];
	workgroups: number;
}

/** Outputs of the six attention input projections: separate buffers, or slices of one fused output buffer. */
interface AttnProjectionOutputs {
	q: GpuSliceBinding;
	gate: GpuSliceBinding;
	r: GpuSliceBinding;
	sink: GpuSliceBinding;
	k: GpuSliceBinding;
	v: GpuSliceBinding;
}

/** One quantized matvec per visit for all six attention input projections (see `fusedAttnProjections`). */
interface FusedAttnProjection {
	pipe: GPUComputePipeline;
	/** Input slots for visits that read separate q/k/v inputs: k rows slot 1, v rows slot 2, the rest slot 0. */
	paramsSeparate: GPUBuffer;
	/** All rows read slot 0 (sliding layers outside message passes share one normalized input). */
	paramsShared: GPUBuffer;
	output: GPUBuffer;
	workgroups: number;
	weightsByLayer: Map<GpuLayerResources, GPUBuffer[]>;
	starts: PrefillFusedAttnStarts;
	packStaticParams: GPUBuffer;
	packDynamicParams: GPUBuffer;
}

interface GpuLayerResources {
	isSliding: boolean;
	mode: "nvfp4" | "mxfp8";
	attnQuery: GpuSliceBinding | null;
	mlpQuery: GpuSliceBinding;
	wq: GpuSliceBinding;
	wGate: GpuSliceBinding;
	wr: GpuSliceBinding;
	wSink: GpuSliceBinding;
	wk: GpuSliceBinding;
	wv: GpuSliceBinding;
	wo: GpuSliceBinding;
	attnSconv: GpuSliceBinding;
	mlpSconv: GpuSliceBinding;
	prepScalesBuf: GPUBuffer;
	relTableBuf: GPUBuffer;
	attnNormF32Buf: GPUBuffer; // [H] for sliding, [3*H] for global
	mlpNormF32Buf: GPUBuffer; // [H]
	// Sliding-only
	attnNormBf16?: GpuSliceBinding;
	kSconvStatic?: GpuSliceBinding;
	vSconvStatic?: GpuSliceBinding;
	// Global-only
	kDynStaticW?: GpuSliceBinding;
	kDynProj?: GpuSliceBinding;
	vDynStaticW?: GpuSliceBinding;
	vDynProj?: GpuSliceBinding;
	// Loop controller packed tiny buffers (layers [loopStart, loopEnd))
	ctrl3DownBuf?: GPUBuffer;
	ctrl3FgBuf?: GPUBuffer;
	ctrl3NormBf16Buf?: GPUBuffer;
	ctrlMlpDownBuf?: GPUBuffer;
	ctrlMlpFgBuf?: GPUBuffer;
	ctrlMlpNormBf16Buf?: GPUBuffer;
	// MoE
	gateWeight: GpuSliceBinding;
	gateBias: GpuSliceBinding;
	// Native expert slices; absent when fromUrl streams the experts straight into their low-bit format.
	w13Weight?: GpuSliceBinding;
	w13Scale?: GpuSliceBinding;
	w13ExpertScalesBuf?: GPUBuffer;
	w2Weight?: GpuSliceBinding;
	w2Scale?: GpuSliceBinding;
	w2ExpertScalesBuf?: GPUBuffer;
	// Re-quantized experts (moeFormat "q3" | "q25" | "mixed"): one format per layer.
	expertFormat?: "q3" | "q25";
	q3W13?: Q3ExpertBuffers;
	q3W2?: Q3ExpertBuffers;
	q25W13?: Q25ExpertBuffers;
	q25W2?: Q25ExpertBuffers;
}

interface Q25ExpertBuffers {
	packed: GPUBuffer;
	scales: GPUBuffer;
}

interface Q3ExpertBuffers {
	lo: GPUBuffer;
	hi: GPUBuffer;
	scales: GPUBuffer;
}

/** One expert dispatch: pipeline, its dims uniform and a fixed grid. */
interface Q3MoeStage {
	pipe: GPUComputePipeline;
	params: GPUBuffer;
	wgX: number;
	wgY: number;
}

/** Q3_G64 expert kernels (streaming or K-step at K=1) and their per-token scratch. */
type Q3MoeResources =
	| { kernel: "stream"; gateUp?: Q3MoeStage; down?: Q3MoeStage; reduce: Q3MoeStage; pair: GPUBuffer }
	| {
		kernel: "kstep";
		buildTiles: GPUComputePipeline;
		gateUp: GPUComputePipeline;
		down: GPUComputePipeline;
		reduce: Q3MoeStage;
		planParams: GPUBuffer;
		gateUpDims: GPUBuffer;
		downDims: GPUBuffer;
		tiles: GPUBuffer;
		indGateUp: GPUBuffer;
		indDown: GPUBuffer;
		pair: GPUBuffer;
	};

interface GpuVisitCacheResources {
	slotA: GPUBuffer;
	slotB: GPUBuffer;
	slots: number;
	kConvState: GPUBuffer;
	vConvState: GPUBuffer;
	attnConvState: GPUBuffer;
	mlpConvState: GPUBuffer;
	prepParamsBuf: GPUBuffer;
	attnParamsBuf: GPUBuffer;
	packDispatches: number;
	sdpaDispatches: number;
	resetClears: number;
}

function alignUp4(n: number): number {
	return Math.max(4, Math.ceil(n / 4) * 4);
}

function toArrayBuffer(view: ArrayBufferView): ArrayBuffer {
	const ab = new ArrayBuffer(view.byteLength);
	new Uint8Array(ab).set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
	return ab;
}

function makeU32UniformAb(vals: number[]): ArrayBuffer {
	const ab = new ArrayBuffer(Math.max(16, vals.length * 4));
	new Uint32Array(ab, 0, vals.length).set(vals);
	return ab;
}

// ---------------------------------------------------------------------------
// InklingRealEngine
// ---------------------------------------------------------------------------

type SubgroupWidthInfo = { subgroupMinSize?: number; subgroupMaxSize?: number };

/**
 * Subgroup shaders in this engine reduce with subgroupAdd and keep lane 0.
 * That sum is complete only when every subgroup is 32 lanes. Any other width,
 * or a missing size, uses the workgroup sum. A locked 32-lane device is unchanged.
 */
export function realEngineSubgroupsUsable(
	device: { features: { has(name: string): boolean }; adapterInfo?: SubgroupWidthInfo },
	forceWorkgroup = false,
): boolean {
	if (forceWorkgroup || !device.features.has("subgroups")) return false;
	const info = device.adapterInfo;
	return info?.subgroupMinSize === 32 && info.subgroupMaxSize === 32;
}

class GlobalKvGrewDuringExport extends Error {}

export class InklingRealEngine {
	readonly device: GPUDevice;
	readonly config: InklingRealConfig;
	readonly kvFormat: RealEngineKvFormat;
	/** True when `kvFormat === "kv35_hadamard"` uses the 32-lane subgroup FWHT/dot path (false on workgroup fallback). */
	readonly kv35SubgroupsActive: boolean;
	/** Runtime toggle: batched T=16..32 Q3A + Q2.5/Q3 + KV35 FA2 prompt prefill (0 extra decode VRAM). */
	useBatchedPrefill = true;
	/**
	 * Track 6c runtime toggle: max tokens grouped into one phase-grouped layer-major bounded prefill
	 * super-batch (default 2048; set 0 for chunk-by-chunk A/B parity & timing comparison without reload).
	 */
	boundedPrefillSuperBatchTokens: number;
	private readonly prefillUseSubgroups: boolean;
	private readonly maxAttnResBlocks: number;
	private batchedPrefill: InklingRealBatchedPrefill | null = null;
	readonly denseFormat: "bf16" | InklingDenseFormat;
	readonly lmHeadFormat: "bf16" | InklingDenseFormat;
	readonly embedPlacement: "gpu" | "cpu";
	readonly expertUploadBatchSize: number;
	readonly moeFormat: InklingExpertFormat;
	readonly q3Kernel: "stream" | "kstep";
	/** True when the six attention input projections run as one quantized matvec per visit. */
	fusedAttnProjections = false;
	/** True when geometry supports Lever 2 fused visit ops (`inkling-fused-visit-ops.ts`). */
	readonly fusedVisitOpsSupported: boolean;
	/** Runtime toggle for Lever 2 fused visit ops (for zero-reload paired A/B checks). */
	useFusedVisitOps: boolean;
	/** Use the batched-reduction depth-mix tail when available (see `batchedDepthMixTail`); toggle between tokens. */
	batchedDepthMixTail: boolean;
	/** True when the bit-identical batched depth-mix tail pipeline exists on this device. */
	readonly batchedDepthMixTailSupported: boolean;
	/** Use the register-resident depth-mix tail when available (see `regDepthMixTail`); toggle between tokens. */
	regDepthMixTail: boolean;
	/** Workgroup width of the register-resident depth-mix tail on this device (576 | 256), or null when unavailable. */
	readonly regDepthMixTailWidth: 576 | 256 | null;
	readonly messageGateDownPolicy: "stored_bf16" | "float32";
	readonly reduceMode: "subgroup" | "workgroup";
	readonly maxGlobalPositions: number;
	private allocatedGlobalPositions: number;
	private globalGrowth: Promise<void> | null = null;
	private globalGrowthEpoch = 0;
	readonly headerValidation: InklingHeaderValidation;
	readonly bankPlan: GpuBankPlan;
	readonly hasTimestampQuery: boolean;

	private readonly ownedBuffers: GPUBuffer[] = [];
	private readonly bankBuffers: GPUBuffer[] = [];
	private readonly quantizedProjections = new Map<GpuSliceBinding, QuantizedProjection>();
	private q3Moe: Q3MoeResources | null = null;
	private q3RequantPipes: { nvfp4: GPUComputePipeline; mxfp8: GPUComputePipeline } | null = null;
	private q25RequantPipes: { nvfp4: GPUComputePipeline; mxfp8: GPUComputePipeline } | null = null;
	/** Q25_G64 streaming K=1 gateUp/down (`inkling-q25-streaming-moe.ts`); they share the Q3 path's pair buffer and reduce. */
	private q25Moe: { gateUp: Q3MoeStage; down: Q3MoeStage } | null = null;
	private readonly q3RequantUniforms = new Map<string, GPUBuffer>();
	/** Native expert bytes streamed through staging buffers into Q3_G64/Q25_G64, never resident (fromUrl, low-bit moeFormat). */
	q3StreamedExpertBytes = 0;
	/** Native expert slices with a Q3 replacement, keyed by bank buffer then byte offset. */
	private readonly q3ReplacedSources = new Map<GPUBuffer, Set<number>>();
	private fusedAttnProjection: FusedAttnProjection | null = null;
	/** Bytes of BF16 source banks destroyed after re-quantization (0 unless `releaseQuantizedSources`). */
	releasedSourceBytes = 0;
	private attnProjOut!: AttnProjectionOutputs;
	private readonly schedule: VisitStepSpec[];
	private readonly layers: GpuLayerResources[] = [];
	private readonly visitCaches: GpuVisitCacheResources[];
	/** Attention prep/SDPA uniforms shared by every sliding visit and by every global visit (written once per token). */
	private readonly attnStepUniforms: Record<"sliding" | "global", { prep: GPUBuffer; attn: GPUBuffer }>;
	/** Per schedule step: the attention prep and SDPA encoders. Their bindings never change, so the bind groups are built once. */
	private readonly attentionEncoders = new Map<VisitStepSpec, {
		prep: (pass: GPUComputePassEncoder) => void;
		sdpa: (pass: GPUComputePassEncoder, chunks: number) => void;
	}>();

	// Landed production pipelines
	private readonly bf16Pipes: Bf16DensePipelines;
	private readonly attnPipes: InklingAttentionPipelines | null;
	private readonly kv35Pipes: InklingKv35Pipelines | null;
	private readonly loopPipes: InklingLoopRouterPipelines;
	private readonly fusedVisitPipes: InklingFusedVisitPipelines | null;
	private readonly nvfp4Variant: FpVariant;
	private readonly mxfp8Variant: FpVariant;
	private readonly nvfp4GateUp: GPUComputePipeline | null;
	private readonly nvfp4Down: GPUComputePipeline | null;
	private readonly mxfp8GateUp: GPUComputePipeline | null;
	private readonly mxfp8Down: GPUComputePipeline | null;

	// Minimal glue pipelines
	private readonly rmsNormBf16Pipe: GPUComputePipeline;
	private readonly vecAddPipe: GPUComputePipeline;
	private readonly copyFillPipe: GPUComputePipeline;
	private readonly copyFillUniforms = new Map<string, GPUBuffer>();
	private readonly packAttnPrepPipe: GPUComputePipeline;
	private readonly packQrPipe: GPUComputePipeline;
	private readonly fusedProjKvStaticPipe: GPUComputePipeline;
	private readonly fusedProjKvDynamicPipe: GPUComputePipeline;
	private readonly argmaxPass1Pipe: GPUComputePipeline;
	private readonly argmaxPass2Pipe: GPUComputePipeline;
	/** See `setSampling`. */
	private sampling: InklingSampling | null = null;
	/** Sampled argmax pass 1 and its per-step params, built on the first sampled turn. */
	private sampledPass1: { pipe: GPUComputePipeline; params: GPUBuffer } | null = null;

	// Top-level weights
	private readonly embedWeight: GpuSliceBinding | null;
	private pagedCpuEmbed: PagedCpuEmbedTable | null = null;
	private cpuEmbedUploader: CpuEmbedGpuUploader | null = null;
	/** GPU Q4 embedding (opt-in `gpuQ4Embed`): table, gather pipeline, its uniform and the 1-token id buffer. */
	private q4Embed: { table: Q4EmbedTable; pipe: GPUComputePipeline; params: GPUBuffer; ids: GPUBuffer } | null = null;
	/** Resolves once the GPU Q4 embedding is built; every engine call awaits it first. */
	private q4EmbedReady: Promise<void> | null = null;
	/** True when lookups use the GPU Q4 table (set at construction, before the table finishes building). */
	readonly usesGpuQ4Embed: boolean;
	private readonly embedNormBf16: GpuSliceBinding;
	private readonly unembedWeight: GpuSliceBinding;
	private readonly outputQuery: GpuSliceBinding;
	private readonly finalNormF32Buf: GPUBuffer;
	private readonly messageQueriesBuf: GPUBuffer;
	private readonly dummyNormBuf: GPUBuffer;

	// Reusable scratch & activation buffers
	private readonly xCurBuf: GPUBuffer;
	private readonly xTmpBuf: GPUBuffer;
	private readonly preXBuf: GPUBuffer;
	private readonly residualBuf: GPUBuffer;
	private readonly blocksPoolBuf: GPUBuffer; // [maxBlocks + 1, H]
	private readonly depthMixTailSupported: boolean;
	private depthMixTail: GPUComputePipeline | null;
	private readonly normBlocksBuf: GPUBuffer | null;
	private readonly depthMixUniforms = new Map<number, GPUBuffer>();
	private readonly prevStatesBuf: GPUBuffer; // [maxBlocks + 1, H]
	private readonly allMessagesBuf: GPUBuffer; // [numLoop * 4, H]
	private readonly qkvMixedBuf: GPUBuffer; // [3 * H]
	private readonly qkvNormedBuf: GPUBuffer; // [3 * H]
	private readonly mlpMixedBuf: GPUBuffer; // [H]
	private readonly mlpInBuf: GPUBuffer; // [H]
	private readonly msgHmBuf: GPUBuffer; // [3 * 2 * H]
	private readonly msgZBuf: GPUBuffer; // [3 * gateRank]
	private readonly msgMixedOutBuf: GPUBuffer; // [3 * H]
	private readonly msgPartialsBuf: GPUBuffer; // [3 * ceil(H/128)]
	private readonly qProjBuf: GPUBuffer;
	private readonly gateProjBuf: GPUBuffer;
	private readonly rProjBuf: GPUBuffer;
	private readonly sinkProjBuf: GPUBuffer;
	private readonly kProjBuf: GPUBuffer;
	private readonly vProjBuf: GPUBuffer;
	private readonly kConvOutBuf: GPUBuffer;
	private readonly vConvOutBuf: GPUBuffer;
	private readonly kvDynBuf: GPUBuffer;
	private readonly kDynSlice: GpuSliceBinding;
	private readonly vDynSlice: GpuSliceBinding;
	private readonly vDynHeadOffset: number;
	private readonly prepInActBuf: GPUBuffer;
	private readonly qPreppedBuf: GPUBuffer;
	private readonly rPreppedBuf: GPUBuffer;
	private attnScratch: { m: GPUBuffer; l: GPUBuffer; o: GPUBuffer };
	private readonly attnOutBuf: GPUBuffer;
	private readonly oProjBuf: GPUBuffer;
	private readonly attnConvOutBuf: GPUBuffer;
	private readonly routerLogitsBuf: GPUBuffer;
	private readonly routerIdsBuf: GPUBuffer;
	private readonly routerIdsReadBuf: GPUBuffer | null = null;
	private progressiveExperts: ProgressiveExpertController | null = null;
	private boundedExperts: BoundedExpertController | null = null;
	private progressiveOpfsQuotaFull = false;
	private readonly progressiveBulkHydrateMinTokens: number;
	private readonly routerWtsBuf: GPUBuffer;
	private readonly moeActBuf: GPUBuffer;
	private readonly moeOutBuf: GPUBuffer;
	private readonly mlpConvOutBuf: GPUBuffer;
	private readonly finalHiddenBuf: GPUBuffer;
	private readonly logitsBuf: GPUBuffer;
	private readonly argmaxValBuf: GPUBuffer;
	private readonly argmaxIdxBuf: GPUBuffer;
	private readonly argmaxTokenBuf: GPUBuffer;
	private readonly tapScratchBufs: Map<number, GPUBuffer> = new Map();

	// Pre-allocated static uniform buffers (zero intra-submit race conditions!)
	private readonly embedParamsBuf: GPUBuffer;
	private readonly rmsParamsBuf: GPUBuffer;
	private readonly vecAddHParamsBuf: GPUBuffer;
	private readonly packAttnParamsBuf: GPUBuffer;
	private readonly kvSconvStaticParamsBuf: GPUBuffer;
	private readonly kvSconvDynamicParamsBuf: GPUBuffer;
	private readonly mvQParamsBuf: GPUBuffer;
	private readonly mvKVParamsBuf: GPUBuffer;
	private readonly mvRParamsBuf: GPUBuffer;
	private readonly mvSinkParamsBuf: GPUBuffer;
	private readonly mvOParamsBuf: GPUBuffer;
	private readonly mvDynParamsBuf: GPUBuffer;
	private readonly mvUnembedParamsBuf: GPUBuffer;
	private readonly sconvHParamsBuf: GPUBuffer;
	private readonly sconvKVParamsBuf: GPUBuffer;
	private readonly routerLogitsParamsBuf: GPUBuffer;
	private readonly routerTopKParamsBuf: GPUBuffer;
	private readonly nvfp4GateUpDimsBuf: GPUBuffer;
	private readonly nvfp4DownDimsBuf: GPUBuffer;
	private readonly mxfp8GateUpDimsBuf: GPUBuffer;
	private readonly mxfp8DownDimsBuf: GPUBuffer;
	private readonly argmaxParamsBuf: GPUBuffer;
	private readonly argmaxGroups: number;
	private readonly attnResUniforms = new Map<string, GPUBuffer>();
	private readonly crossPassUniforms = new Map<number, GPUBuffer>();
	private readonly msgPrepUniforms = new Map<string, GPUBuffer>();
	private readonly msgDownUniforms = new Map<number, GPUBuffer>();
	private readonly msgUpUniforms = new Map<string, GPUBuffer>();
	private readonly msgPostUniforms = new Map<string, GPUBuffer>();
	private readonly fusedTailUniforms = new Map<string, GPUBuffer>();
	private readonly crossPassCachedUniforms = new Map<string, GPUBuffer>();
	private readonly msgDownFusedUniforms = new Map<string, GPUBuffer>();
	private readonly msgPostVec4Uniforms = new Map<string, GPUBuffer>();

	private position = 0;
	private kvResetCount = 0;
	private busy = false;
	private destroyed = false;
	private readonly destroyAbort = new AbortController();
	private stateSnapshots: InklingStateSnapshots | null = null;

	private constructor(
		device: GPUDevice,
		cfg: InklingRealConfig,
		headerValidation: InklingHeaderValidation,
		bankPlan: GpuBankPlan,
		bankBuffers: GPUBuffer[],
		tensorReader: (name: string) => Uint8Array,
		expertModes: ReadonlyMap<number, "nvfp4" | "mxfp8">,
		opts: InklingRealEngineOptions,
		preQuantized?: PreQuantizedEngineWeights,
		onOwned?: (engine: InklingRealEngine) => void,
		preBuiltQ4Embed?: Q4EmbedTable | null,
	) {
		this.device = device;
		this.config = cfg;
		const bulkHydrateMin = opts.progressiveBulkHydrateMinTokens ?? 32;
		if (typeof bulkHydrateMin !== "number" || Number.isNaN(bulkHydrateMin) || bulkHydrateMin < 0) {
			throw new RangeError(`progressiveBulkHydrateMinTokens (${bulkHydrateMin}) must be >= 0 or Infinity`);
		}
		this.progressiveBulkHydrateMinTokens = bulkHydrateMin;
		this.headerValidation = headerValidation;
		this.bankPlan = bankPlan;
		this.bankBuffers = bankBuffers;
		this.ownedBuffers.push(...bankBuffers);
		if (preQuantized) this.ownedBuffers.push(...preQuantized.ownedBuffers);
		if (preBuiltQ4Embed) {
			if (!this.ownedBuffers.includes(preBuiltQ4Embed.lo4)) this.ownedBuffers.push(preBuiltQ4Embed.lo4);
			if (!this.ownedBuffers.includes(preBuiltQ4Embed.meta)) this.ownedBuffers.push(preBuiltQ4Embed.meta);
		}
		// Factories own cleanup if any later constructor step fails.
		onOwned?.(this);
		if (preQuantized) {
			if (preQuantized.progressive) {
				this.progressiveExperts = preQuantized.progressive;
			}
			if (preQuantized.boundedExperts) {
				this.boundedExperts = preQuantized.boundedExperts;
			}
			if (this.progressiveExperts || this.boundedExperts) {
				this.routerIdsReadBuf = device.createBuffer({
					size: alignUp4(cfg.numExpertsPerTok * 4),
					usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
				});
				this.ownedBuffers.push(this.routerIdsReadBuf);
			}
		}
		this.kvFormat = validateRealKvFormat(opts.kvFormat, cfg.headDim);
		const denseFormats = resolveDenseFormats(opts);
		this.denseFormat = denseFormats.denseFormat;
		this.lmHeadFormat = denseFormats.lmHeadFormat;
		this.embedPlacement = resolveEmbedPlacement(opts);
		this.expertUploadBatchSize = Math.min(cfg.nRoutedExperts, inklingExpertUploadBatchSize(opts.expertUploadBatchSize));
		this.moeFormat = opts.moeFormat ?? "native";
		if (this.moeFormat !== "native" && this.moeFormat !== "q3" && this.moeFormat !== "q25" && this.moeFormat !== "mixed") {
			throw new RangeError(`Unknown moeFormat "${String(this.moeFormat)}"`);
		}
		if (this.moeFormat === "mixed" && opts.mixedQ3Layers === undefined && cfg.numHiddenLayers !== 24) {
			throw new RangeError("Specify mixedQ3Layers for mixed expert format on models with other than 24 layers");
		}
		const mixedQ3 = this.moeFormat === "mixed" ? (opts.mixedQ3Layers ?? balancedQ3Layers()) : [];
		for (const l of mixedQ3) {
			if (!Number.isInteger(l) || l < 0 || l >= cfg.numHiddenLayers) {
				throw new RangeError(`mixedQ3Layers entry ${l} is outside 0..${cfg.numHiddenLayers - 1}`);
			}
		}
		const mixedQ3Set = new Set(mixedQ3);
		const layerExpertFormat = (layer: number): "q3" | "q25" | undefined =>
			this.moeFormat === "native" ? undefined
			: this.moeFormat === "q3" ? "q3"
			: this.moeFormat === "q25" ? "q25"
			: mixedQ3Set.has(layer) ? "q3" : "q25";
		this.q3Kernel = opts.q3Kernel ?? "stream";
		if (this.q3Kernel !== "stream" && this.q3Kernel !== "kstep") {
			throw new RangeError(`Unknown q3Kernel "${String(this.q3Kernel)}"`);
		}
		this.messageGateDownPolicy = opts.messageGateDownPolicy ?? "stored_bf16";
		this.boundedIndirectGate = opts.boundedIndirectGate ?? false;
		this.maxGlobalPositions = opts.maxGlobalPositions ?? 2048;
		if (!Number.isSafeInteger(this.maxGlobalPositions) || this.maxGlobalPositions < 1) {
			throw new RangeError("maxGlobalPositions must be a positive safe integer");
		}
		this.allocatedGlobalPositions = opts.initialGlobalPositions ?? this.maxGlobalPositions;
		if (!Number.isSafeInteger(this.allocatedGlobalPositions) || this.allocatedGlobalPositions < 1 ||
			this.allocatedGlobalPositions > this.maxGlobalPositions) {
			throw new RangeError("initialGlobalPositions must be a positive safe integer no greater than maxGlobalPositions");
		}
		const adapterInfo = (
			device as GPUDevice & { adapterInfo?: SubgroupWidthInfo }
		).adapterInfo;
		const useSubgroups = realEngineSubgroupsUsable(
			{ features: device.features, adapterInfo },
			!!opts.forceWorkgroup,
		);
		this.reduceMode = useSubgroups ? "subgroup" : "workgroup";
		this.hasTimestampQuery = device.features.has("timestamp-query");
		this.schedule = buildVisitSchedule(cfg);

		const H = cfg.hiddenSize;
		const nQ = cfg.numAttentionHeads * cfg.headDim;
		const nKV = cfg.numKeyValueHeads * cfg.headDim;
		const nR = cfg.numAttentionHeads * cfg.dRel;
		const E = cfg.nRoutedExperts;
		const I = cfg.intermediateSize;
		const topK = cfg.numExpertsPerTok;
		const group = cfg.numAttentionHeads / cfg.numKeyValueHeads;
		const numLoop = cfg.loopEnd - cfg.loopStart;
		const R = cfg.gateRank;
		const maxBlocks = Math.min(15, Math.ceil(cfg.numHiddenLayers / cfg.nLayersPerAttnResBlock) + 2);
		this.prefillUseSubgroups = useSubgroups;
		this.maxAttnResBlocks = maxBlocks;
		this.boundedPrefillSuperBatchTokens =
			opts.boundedPrefillSuperBatchTokens !== undefined
				? Math.max(0, Math.floor(opts.boundedPrefillSuperBatchTokens))
				: BOUNDED_PREFILL_DEFAULT_SUPER_BATCH_TOKENS;

		// Build landed production pipelines (lazy where only a subset is active for the chosen formats/schedule).
		this.bf16Pipes = createBf16DensePipelines(device, useSubgroups, { lazy: true });
		const kv35UseSubgroups =
			useSubgroups && adapterInfo?.subgroupMinSize === 32 && adapterInfo?.subgroupMaxSize === 32;
		this.kv35SubgroupsActive = this.kvFormat === "kv35_hadamard" && kv35UseSubgroups;
		if (this.kvFormat === "kv35_hadamard") {
			this.attnPipes = null;
			this.kv35Pipes = createInklingKv35Pipelines(device, group, undefined, kv35UseSubgroups);
		} else {
			this.attnPipes = createInklingAttentionPipelines(device, group, this.kvFormat, undefined, useSubgroups);
			this.kv35Pipes = null;
		}
		this.loopPipes = createInklingLoopRouterPipelines(device, {
			forceWorkgroup: !useSubgroups,
			bf16DownOutput: this.messageGateDownPolicy === "stored_bf16",
			lazy: true,
		});
		const reduce = this.reduceMode;
		const expertVariant = { load: "vec2", rowsPerLane: 2, decode: "f16bits", reduce } as const;
		this.nvfp4Variant = { format: "nvfp4", ...expertVariant };
		this.mxfp8Variant = { format: "mxfp8", ...expertVariant };
		const boundaryCount = Math.ceil(cfg.numHiddenLayers / cfg.nLayersPerAttnResBlock);
		const loopBlocksPerPass = Math.ceil(numLoop / cfg.nLayersPerAttnResBlock);
		this.depthMixTailSupported =
			opts.fusedDepthMix !== false && cfg.attnResNormalizeValues && H % 4 === 0 && boundaryCount <= DEPTH_MIX_MAX_BLOCKS;
		this.fusedVisitOpsSupported =
			opts.fusedDepthMix !== false &&
			cfg.attnResNormalizeValues &&
			H <= FUSED_VISIT_MAX_HIDDEN &&
			H % 8 === 0 &&
			boundaryCount <= FUSED_VISIT_MAX_BLOCKS &&
			loopBlocksPerPass <= 7 &&
			// Cached cross-pass params accept at most 256 queries (four per loop layer).
			(cfg.numPasses <= 1 || numLoop <= 64);
		this.fusedVisitPipes = this.fusedVisitOpsSupported
			? createInklingFusedVisitPipelines(device, {
				forceWorkgroup: !useSubgroups,
				bf16DownOutput: this.messageGateDownPolicy === "stored_bf16",
			})
			: null;
		this.useFusedVisitOps = this.fusedVisitOpsSupported && opts.fusedVisitOps !== false;
		// Only compile unfused depthMixTail eagerly when fused visit ops are inactive; compiles lazily if toggled off later.
		this.depthMixTail =
			this.depthMixTailSupported && !this.useFusedVisitOps
				? createInklingDepthMixPipelines(device, { forceWorkgroup: !useSubgroups }).depthMixConvTail
				: null;
		this.batchedDepthMixTailSupported = this.fusedVisitPipes?.depthMixConvTailMultiQBatched != null;
		this.batchedDepthMixTail = opts.batchedDepthMixTail !== false;
		this.regDepthMixTailWidth = this.fusedVisitPipes?.depthMixConvTailMultiQReg ? this.fusedVisitPipes.depthMixConvTailMultiQRegWidth : null;
		this.regDepthMixTail = opts.regDepthMixTail === true;
		const hasNativeNvfp4 = this.moeFormat === "native" && [...expertModes.values()].includes("nvfp4");
		const hasNativeMxfp8 = this.moeFormat === "native" && [...expertModes.values()].includes("mxfp8");
		this.nvfp4GateUp = hasNativeNvfp4
			? createFpDecodePipeline(device, this.nvfp4Variant, "expertGateUp", {
				gateCap: cfg.mlpGateSoftcap,
				upCap: cfg.mlpUpSoftcap,
			})
			: null;
		this.nvfp4Down = hasNativeNvfp4 ? createFpDecodePipeline(device, this.nvfp4Variant, "expertDown") : null;
		this.mxfp8GateUp = hasNativeMxfp8
			? createFpDecodePipeline(device, this.mxfp8Variant, "expertGateUp", {
				gateCap: cfg.mlpGateSoftcap,
				upCap: cfg.mlpUpSoftcap,
			})
			: null;
		this.mxfp8Down = hasNativeMxfp8 ? createFpDecodePipeline(device, this.mxfp8Variant, "expertDown") : null;

		const makePipe = (label: string, code: string) =>
			device.createComputePipeline({
				label,
				layout: "auto",
				compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
			});
		this.rmsNormBf16Pipe = makePipe("inkling_rms_norm_bf16", WEIGHTED_RMS_NORM_BF16_WGSL);
		this.vecAddPipe = makePipe("inkling_vec_add", VEC_ADD_WGSL);
		this.copyFillPipe = makePipe("inkling_copy_fill_vec4", COPY_FILL_VEC4_WGSL);
		this.packAttnPrepPipe = makePipe("inkling_pack_attn_prep", PACK_ATTN_PREP_WGSL);
		this.packQrPipe = makePipe("inkling_pack_qr", PACK_QR_WGSL);
		this.fusedProjKvStaticPipe = makePipe("inkling_fused_proj_kv_static", FUSED_PROJ_KV_SCONV_PACK_STATIC_WGSL);
		this.fusedProjKvDynamicPipe = makePipe("inkling_fused_proj_kv_dynamic", FUSED_PROJ_KV_SCONV_PACK_DYNAMIC_WGSL);
		this.argmaxPass1Pipe = makePipe("inkling_argmax_pass1", ARGMAX_PASS1_WGSL);
		this.argmaxPass2Pipe = makePipe("inkling_argmax_pass2", ARGMAX_PASS2_WGSL);

		this.dummyNormBuf = this.makeStorageBytes(3 * H * 4);
		const densePlaceholders = new Map<GpuSliceBinding, string>();
		const sliceOf = (name: string): GpuSliceBinding => {
			if (preQuantized && isQuantizedSource(name)) {
				const placeholder: GpuSliceBinding = { buffer: this.dummyNormBuf, offset: 0, size: 4 };
				densePlaceholders.set(placeholder, name);
				return placeholder;
			}
			const s = bankPlan.byName.get(name);
			if (!s) throw new RangeError(`Missing GPU bank slice for ${name}`);
			return {
				buffer: bankBuffers[s.bankIndex]!,
				offset: s.bankOffset,
				size: alignUp4(s.byteLength),
			};
		};
		const optionalSliceOf = (name: string): GpuSliceBinding | undefined => {
			if (bankPlan.byName.has(name)) return sliceOf(name);
			if (this.moeFormat === "native") throw new RangeError(`Missing GPU bank slice for ${name}`);
			return undefined;
		};

		// Top-level bindings
		this.embedWeight = this.embedPlacement === "gpu" ? sliceOf("model.llm.embed.weight") : null;
		this.usesGpuQ4Embed = this.embedPlacement === "cpu" && opts.gpuQ4Embed === true;
		if (this.embedPlacement === "cpu" && !this.usesGpuQ4Embed) {
			// Factories supply an owned, tensor-sized allocation (or a Track 6m lazy-slab OPFS LRU table).
			const paged = preQuantized?.pagedCpuEmbed ?? null;
			const table =
				paged ??
				new CpuIndexedEmbedTable(tensorReader("model.llm.embed.weight"), {
					vocabSize: cfg.vocabSize, hiddenSize: H, dtype: "bf16", maxBatchTokens: 1,
				});
			this.pagedCpuEmbed = paged;
			this.cpuEmbedUploader = new CpuEmbedGpuUploader(device, table, { mode: "direct_f32" });
		} else if (this.usesGpuQ4Embed) {
			const ids = this.makeStorageBytes(16);
			const pipe = device.createComputePipeline({
				label: "inkling_q4_embed_gather",
				layout: "auto",
				compute: { module: device.createShaderModule({ code: Q4_EMBED_GATHER_WGSL }), entryPoint: "main" },
			});
			const params = this.makeUniformAb(q4EmbedGatherParams({ vocab: cfg.vocabSize, hidden: H }, 1));
			const prebuilt = preBuiltQ4Embed ?? preQuantized?.q4EmbedTable ?? null;
			if (prebuilt) {
				if (prebuilt.vocab !== cfg.vocabSize || prebuilt.hidden !== H) {
					throw new RangeError(
						`Prebuilt Q4 embed table shape [${prebuilt.vocab}, ${prebuilt.hidden}] != [${cfg.vocabSize}, ${H}]`,
					);
				}
				if (!this.ownedBuffers.includes(prebuilt.lo4)) this.ownedBuffers.push(prebuilt.lo4);
				if (!this.ownedBuffers.includes(prebuilt.meta)) this.ownedBuffers.push(prebuilt.meta);
				this.q4Embed = { table: prebuilt, pipe, params, ids };
				this.q4EmbedReady = null;
			} else {
				let host: Uint8Array | null = tensorReader("model.llm.embed.weight");
				const rowBytes = H * 2;
				if (host.byteLength !== cfg.vocabSize * rowBytes) throw new RangeError("embed.weight size does not match vocab x hidden BF16");
				this.q4EmbedReady = buildQ4EmbedTable(
					device,
					(start, count) => host!.subarray(start * rowBytes, (start + count) * rowBytes),
					cfg.vocabSize,
					H,
					{ signal: this.destroyAbort.signal },
				)
					.then((table) => {
						if (this.destroyed) {
							table.lo4.destroy();
							table.meta.destroy();
							return;
						}
						this.ownedBuffers.push(table.lo4, table.meta);
						this.q4Embed = { table, pipe, params, ids };
					})
					.finally(() => {
						host = null; // release the 922 MB host table
					});
				// Surface build failures on the next engine call, not as an unhandled rejection.
				this.q4EmbedReady.catch(() => {});
			}
		}
		this.embedNormBf16 = sliceOf("model.llm.embed_norm.weight");
		this.unembedWeight = sliceOf("model.llm.unembed.weight");
		this.outputQuery = sliceOf("model.llm.attn_res.output_query");
		this.finalNormF32Buf = this.makeStorageF32(decodeBf16ToF32(tensorReader("model.llm.norm.weight")));

		const cpQ = new Float32Array(toArrayBuffer(tensorReader("model.llm.middle_cycle_cross_pass_queries")));
		const cpKV = new Float32Array(toArrayBuffer(tensorReader("model.llm.middle_cycle_cross_pass_kv_queries")));
		this.messageQueriesBuf = this.makeStorageF32(extractInklingMessageQueries(cpQ, cpKV, numLoop, H));

		// Build per-layer bindings + tiny precomputed metadata buffers
		for (let i = 0; i < cfg.numHiddenLayers; i++) {
			const sliding = isSlidingLayer(cfg, i);
			const mode = expertModes.get(i)!;
			const p = `model.llm.layers.${i}`;
			const expertFormat = layerExpertFormat(i);
			const relExt = sliding ? cfg.slidingWindowSize : cfg.relExtent;
			const qScale = decodeBf16ToF32(tensorReader(`${p}.attn.q_l2_clip.scale`));
			const relScale = decodeBf16ToF32(tensorReader(`${p}.attn.rel_l2_clip.scale`));
			const relProj = decodeBf16ToF32(tensorReader(`${p}.attn.rel_logits_proj.proj`));
			const relTable = transposeRelProj(relProj, cfg.dRel, relExt);

			const mlpNormBytes = tensorReader(`${p}.mlp_norm.weight`);
			const mlpNormF32 = decodeBf16ToF32(mlpNormBytes);
			let attnNormF32: Float32Array;
			let ctrl3NormBytes: Uint8Array;
			if (sliding) {
				const anBytes = tensorReader(`${p}.attn_norm.weight`);
				attnNormF32 = decodeBf16ToF32(anBytes);
				ctrl3NormBytes = anBytes;
			} else {
				const qn = tensorReader(`${p}.q_input_norm.weight`);
				const kn = tensorReader(`${p}.k_input_norm.weight`);
				const vn = tensorReader(`${p}.v_input_norm.weight`);
				ctrl3NormBytes = new Uint8Array(qn.byteLength + kn.byteLength + vn.byteLength);
				ctrl3NormBytes.set(qn, 0);
				ctrl3NormBytes.set(kn, qn.byteLength);
				ctrl3NormBytes.set(vn, qn.byteLength + kn.byteLength);
				attnNormF32 = decodeBf16ToF32(ctrl3NormBytes);
			}

			const res: GpuLayerResources = {
				isSliding: sliding,
				mode,
				attnQuery: i > 0 ? sliceOf(`model.llm.attn_res.attn_queries.${i - 1}`) : null,
				mlpQuery: sliceOf(`model.llm.attn_res.mlp_queries.${i}`),
				wq: sliceOf(`${p}.attn.wq_du.weight`),
				wGate: sliceOf(`${p}.attn.gate_attn.weight`),
				wr: sliceOf(`${p}.attn.wr_du.weight`),
				wSink: sliceOf(`${p}.attn.attn_sink_proj.weight`),
				wk: sliceOf(`${p}.attn.wk_dv.weight`),
				wv: sliceOf(`${p}.attn.wv_dv.weight`),
				wo: sliceOf(`${p}.attn.wo_ud.weight`),
				attnSconv: sliceOf(`${p}.attn_sconv.weight`),
				mlpSconv: sliceOf(`${p}.mlp_sconv.weight`),
				prepScalesBuf: this.makeStorageF32(packPrepScales(qScale, relScale)),
				relTableBuf: this.makeStorageF32(relTable),
				attnNormF32Buf: this.makeStorageF32(attnNormF32),
				mlpNormF32Buf: this.makeStorageF32(mlpNormF32),
				gateWeight: sliceOf(`${p}.mlp.gate.weight`),
				gateBias: sliceOf(`${p}.mlp.gate.bias`),
				w13Weight: optionalSliceOf(`${p}.mlp.experts.w13_weight`),
				w13Scale: optionalSliceOf(`${p}.mlp.experts.w13_weight_scale`),
				w2Weight: optionalSliceOf(`${p}.mlp.experts.w2_weight`),
				w2Scale: optionalSliceOf(`${p}.mlp.experts.w2_weight_scale`),
			};

			if (sliding) {
				res.attnNormBf16 = sliceOf(`${p}.attn_norm.weight`);
				res.kSconvStatic = sliceOf(`${p}.attn.k_sconv.weight`);
				res.vSconvStatic = sliceOf(`${p}.attn.v_sconv.weight`);
			} else {
				res.kDynStaticW = sliceOf(`${p}.attn.k_sconv.static_w`);
				res.kDynProj = sliceOf(`${p}.attn.k_sconv.weight_proj`);
				res.vDynStaticW = sliceOf(`${p}.attn.v_sconv.static_w`);
				res.vDynProj = sliceOf(`${p}.attn.v_sconv.weight_proj`);
			}

			if (isLoopLayer(cfg, i)) {
				const concatU8 = (arrs: Uint8Array[]) => {
					const out = new Uint8Array(arrs.reduce((a, b) => a + b.byteLength, 0));
					let off = 0;
					for (const a of arrs) {
						out.set(a, off);
						off += a.byteLength;
					}
					return out;
				};
				res.ctrl3DownBuf = this.makeStorageU8(
					concatU8([
						tensorReader(`${p}.controllers.attn.down_weight`),
						tensorReader(`${p}.controllers.k.down_weight`),
						tensorReader(`${p}.controllers.v.down_weight`),
					]),
				);
				res.ctrl3FgBuf = this.makeStorageU8(
					concatU8([
						tensorReader(`${p}.controllers.attn.forget_weight`),
						tensorReader(`${p}.controllers.k.forget_weight`),
						tensorReader(`${p}.controllers.v.forget_weight`),
						tensorReader(`${p}.controllers.attn.gain_weight`),
						tensorReader(`${p}.controllers.k.gain_weight`),
						tensorReader(`${p}.controllers.v.gain_weight`),
					]),
				);
				res.ctrl3NormBf16Buf = this.makeStorageU8(ctrl3NormBytes);
				res.ctrlMlpDownBuf = this.makeStorageU8(tensorReader(`${p}.controllers.mlp.down_weight`));
				res.ctrlMlpFgBuf = this.makeStorageU8(
					concatU8([
						tensorReader(`${p}.controllers.mlp.forget_weight`),
						tensorReader(`${p}.controllers.mlp.gain_weight`),
					]),
				);
				res.ctrlMlpNormBf16Buf = this.makeStorageU8(mlpNormBytes);
			}

			if (mode === "nvfp4" && !preQuantized) {
				const amax13 = new Float32Array(toArrayBuffer(tensorReader(`${p}.mlp.experts.w13_weight_amax`)));
				const den13 = new Float32Array(toArrayBuffer(tensorReader(`${p}.mlp.experts.w13_weight_outer_scale_denominator`)))[0]!;
				const amax2 = new Float32Array(toArrayBuffer(tensorReader(`${p}.mlp.experts.w2_weight_amax`)));
				const den2 = new Float32Array(toArrayBuffer(tensorReader(`${p}.mlp.experts.w2_weight_outer_scale_denominator`)))[0]!;
				const sc13 = nvfp4ExpertScales(
					amax13,
					den13,
					`${p}.mlp.experts.w13_weight_amax`,
					`${p}.mlp.experts.w13_weight_outer_scale_denominator`,
				);
				const sc2 = nvfp4ExpertScales(
					amax2,
					den2,
					`${p}.mlp.experts.w2_weight_amax`,
					`${p}.mlp.experts.w2_weight_outer_scale_denominator`,
				);
				res.w13ExpertScalesBuf = this.makeStorageF32(sc13);
				res.w2ExpertScalesBuf = this.makeStorageF32(sc2);
			}

			if (expertFormat) res.expertFormat = expertFormat;
			this.layers.push(res);
		}

		// Per-visit KV caches + 4 conv states (indexed by spec.cacheIdx!). A token's attention uniforms depend only on its
		// position and on whether the visit is sliding, so all sliding visits share one prep/attention uniform pair and all
		// global visits another: four uniform writes per token instead of two per visit.
		this.attnStepUniforms = {
			sliding: { prep: this.makeUniformEmpty(32), attn: this.makeUniformEmpty(48) },
			global: { prep: this.makeUniformEmpty(32), attn: this.makeUniformEmpty(48) },
		};
		this.visitCaches = new Array<GpuVisitCacheResources>(this.schedule.length);
		for (const spec of this.schedule) {
			const maxSlots = spec.isSliding ? cfg.slidingWindowSize : this.allocatedGlobalPositions;
			const [slotA, slotB] = this.makeKvBuffers(maxSlots);
			this.ownedBuffers.push(slotA, slotB);
			this.visitCaches[spec.cacheIdx] = {
				slotA,
				slotB,
				slots: maxSlots,
				kConvState: this.makeStorageBytes(3 * nKV * 4),
				vConvState: this.makeStorageBytes(3 * nKV * 4),
				attnConvState: this.makeStorageBytes(3 * H * 4),
				mlpConvState: this.makeStorageBytes(3 * H * 4),
				prepParamsBuf: (spec.isSliding ? this.attnStepUniforms.sliding : this.attnStepUniforms.global).prep,
				attnParamsBuf: (spec.isSliding ? this.attnStepUniforms.sliding : this.attnStepUniforms.global).attn,
				packDispatches: 0,
				sdpaDispatches: 0,
				resetClears: 0,
			};
		}

		// Scratch activation buffers
		this.xCurBuf = this.makeStorageBytes(H * 4);
		this.xTmpBuf = this.makeStorageBytes(H * 4);
		this.preXBuf = this.makeStorageBytes(H * 4);
		this.residualBuf = this.makeStorageBytes(H * 4);
		this.blocksPoolBuf = this.makeStorageBytes((maxBlocks + 1) * H * 4);
		this.normBlocksBuf = this.depthMixTailSupported || this.fusedVisitPipes ? this.makeStorageBytes(maxBlocks * H * 4) : null;
		this.prevStatesBuf = this.makeStorageBytes((maxBlocks + 1) * H * 4);
		this.allMessagesBuf = this.makeStorageBytes(numLoop * 4 * H * 4);
		this.qkvMixedBuf = this.makeStorageBytes(3 * H * 4);
		this.qkvNormedBuf = this.makeStorageBytes(3 * H * 4);
		this.mlpMixedBuf = this.makeStorageBytes(H * 4);
		this.mlpInBuf = this.makeStorageBytes(H * 4);
		this.msgHmBuf = this.makeStorageBytes(3 * 2 * H * 4);
		this.msgZBuf = this.makeStorageBytes(3 * R * 4);
		this.msgMixedOutBuf = this.makeStorageBytes(3 * H * 4);
		this.msgPartialsBuf = this.makeStorageBytes(3 * Math.ceil(H / 128) * 4);
		this.qProjBuf = this.makeStorageBytes(nQ * 4);
		this.gateProjBuf = this.makeStorageBytes(nQ * 4);
		this.rProjBuf = this.makeStorageBytes(nR * 4);
		this.sinkProjBuf = this.makeStorageBytes(cfg.numAttentionHeads * 4);
		this.kProjBuf = this.makeStorageBytes(nKV * 4);
		this.vProjBuf = this.makeStorageBytes(nKV * 4);
		const whole = (buffer: GPUBuffer, floats: number): GpuSliceBinding => ({ buffer, offset: 0, size: floats * 4 });
		this.attnProjOut = {
			q: whole(this.qProjBuf, nQ),
			gate: whole(this.gateProjBuf, nQ),
			r: whole(this.rProjBuf, nR),
			sink: whole(this.sinkProjBuf, cfg.numAttentionHeads),
			k: whole(this.kProjBuf, nKV),
			v: whole(this.vProjBuf, nKV),
		};
		this.kConvOutBuf = this.makeStorageBytes(nKV * 4);
		this.vConvOutBuf = this.makeStorageBytes(nKV * 4);
		const alignVec4 = Math.max(16, Math.ceil(Math.max(256, device.limits.minStorageBufferOffsetAlignment) / 16));
		this.vDynHeadOffset = Math.max(Math.ceil(cfg.numKeyValueHeads / alignVec4) * alignVec4, alignVec4);
		this.kvDynBuf = this.makeStorageBytes((this.vDynHeadOffset + cfg.numKeyValueHeads) * 16);
		this.kDynSlice = { buffer: this.kvDynBuf, offset: 0, size: cfg.numKeyValueHeads * 16 };
		this.vDynSlice = { buffer: this.kvDynBuf, offset: this.vDynHeadOffset * 16, size: cfg.numKeyValueHeads * 16 };
		this.prepInActBuf = this.makeStorageBytes((nQ + 2 * nKV + nR) * 4);
		this.qPreppedBuf = this.makeStorageBytes(nQ * 4);
		this.rPreppedBuf = this.makeStorageBytes(nR * 4);
		const maxChunks = Math.max(1, Math.ceil(Math.max(cfg.slidingWindowSize, this.allocatedGlobalPositions) / CHUNK));
		this.attnScratch = this.makeAttentionScratch(maxChunks);
		this.ownedBuffers.push(this.attnScratch.m, this.attnScratch.l, this.attnScratch.o);
		this.attnOutBuf = this.makeStorageBytes(nQ * 4);
		this.oProjBuf = this.makeStorageBytes(H * 4);
		this.attnConvOutBuf = this.makeStorageBytes(H * 4);
		this.routerLogitsBuf = this.makeStorageBytes(E * 4);
		this.routerIdsBuf = this.makeStorageBytes(topK * 4);
		this.routerWtsBuf = this.makeStorageBytes(topK * 4);
		this.moeActBuf = this.makeStorageBytes(topK * I * 4);
		this.moeOutBuf = this.makeStorageBytes(H * 4);
		this.mlpConvOutBuf = this.makeStorageBytes(H * 4);
		this.finalHiddenBuf = this.makeStorageBytes(H * 4);
		this.logitsBuf = this.makeStorageBytes(cfg.unpaddedVocabSize * 4);
		this.argmaxGroups = Math.min(256, Math.max(1, Math.ceil(cfg.unpaddedVocabSize / 256)));
		this.argmaxValBuf = this.makeStorageBytes(this.argmaxGroups * 4);
		this.argmaxIdxBuf = this.makeStorageBytes(this.argmaxGroups * 4);
		this.argmaxTokenBuf = this.makeStorageBytes(4);

		for (const tapV of cfg.targetLayerIds) {
			this.tapScratchBufs.set(tapV, this.makeStorageBytes(H * 4));
		}

		// Static uniforms
		this.embedParamsBuf = this.makeUniformEmpty(16);
		const rmsAb = new ArrayBuffer(16);
		new Uint32Array(rmsAb, 0, 1)[0] = H;
		new Float32Array(rmsAb, 4, 1)[0] = cfg.rmsNormEps;
		this.rmsParamsBuf = this.makeUniformAb(rmsAb);
		this.vecAddHParamsBuf = this.makeUniformAb(makeU32UniformAb([H, 0, 0, 0]));
		this.packAttnParamsBuf = this.makeUniformAb(makeU32UniformAb([nQ, nKV, nR, 0]));
		this.kvSconvStaticParamsBuf = this.makeUniformAb(kvSconvPackStaticParams(nKV, nQ, nQ + nKV));
		this.kvSconvDynamicParamsBuf = this.makeUniformAb(
			kvSconvPackDynamicParams(nKV, cfg.numKeyValueHeads, cfg.headDim, nQ, nQ + nKV, this.vDynHeadOffset),
		);
		this.mvQParamsBuf = this.makeUniformAb(bf16MatvecParams(nQ, H));
		this.mvKVParamsBuf = this.makeUniformAb(bf16MatvecParams(nKV, H));
		this.mvRParamsBuf = this.makeUniformAb(bf16MatvecParams(nR, H));
		this.mvSinkParamsBuf = this.makeUniformAb(bf16MatvecParams(cfg.numAttentionHeads, H));
		this.mvOParamsBuf = this.makeUniformAb(bf16MatvecParams(H, nQ));
		this.mvDynParamsBuf = this.makeUniformAb(bf16MatvecParams(cfg.numKeyValueHeads * 4, H));
		this.mvUnembedParamsBuf = this.makeUniformAb(
			bf16MatvecParams(cfg.unpaddedVocabSize, H, cfg.finalLogitSoftcapping),
		);
		this.sconvHParamsBuf = this.makeUniformAb(sconvParams(H, 1, H));
		this.sconvKVParamsBuf = this.makeUniformAb(sconvParams(nKV, cfg.numKeyValueHeads, cfg.headDim));
		this.routerLogitsParamsBuf = this.makeUniformAb(makeU32UniformAb([E, H, 0, 0]));
		const topKAb = new ArrayBuffer(16);
		new Uint32Array(topKAb, 0, 3).set([E, topK, 0]);
		new Float32Array(topKAb, 12, 1)[0] = cfg.routeScale;
		this.routerTopKParamsBuf = this.makeUniformAb(topKAb);
		this.nvfp4GateUpDimsBuf = this.makeUniformAb(toArrayBuffer(fpDims("nvfp4", this.nvfp4Variant.load, I, H, topK)));
		this.nvfp4DownDimsBuf = this.makeUniformAb(toArrayBuffer(fpDims("nvfp4", this.nvfp4Variant.load, H, I, topK)));
		this.mxfp8GateUpDimsBuf = this.makeUniformAb(toArrayBuffer(fpDims("mxfp8", this.mxfp8Variant.load, I, H, topK)));
		this.mxfp8DownDimsBuf = this.makeUniformAb(toArrayBuffer(fpDims("mxfp8", this.mxfp8Variant.load, H, I, topK)));
		this.argmaxParamsBuf = this.makeUniformAb(makeU32UniformAb([cfg.unpaddedVocabSize, this.argmaxGroups, 0, 0]));
		if (this.denseFormat !== "bf16") {
			this.initDenseProjections(
				this.denseFormat, !useSubgroups, opts.fusedAttnProjections !== false,
				this.lmHeadFormat === this.denseFormat ? "all" : "attention",
				preQuantized, densePlaceholders,
			);
		}
		if (this.lmHeadFormat !== this.denseFormat && this.lmHeadFormat !== "bf16") {
			this.initDenseProjections(this.lmHeadFormat, !useSubgroups, false, "head", preQuantized, densePlaceholders);
		}
		if (this.moeFormat !== "native") this.initLowBitExperts(!useSubgroups, preQuantized);

		// Eagerly warm only the lazy bf16/loop pipelines used by the active configuration so steady-state
		// decode incurs zero shader compilation while unused pipelines remain uncompiled.
		if (this.denseFormat === "bf16") void this.bf16Pipes.matvec;
		if (this.lmHeadFormat === "bf16") void this.bf16Pipes.matvecSoftcap;
		if (this.embedPlacement === "gpu") void this.bf16Pipes.embed;
		void this.bf16Pipes.staticSconv;
		void this.loopPipes.routerLogitsBf16;
		void this.loopPipes.routerSigmoidBiasTopK;
		void this.loopPipes.msgGateUpMixSplit;
		if (!this.useFusedVisitOps) {
			void this.bf16Pipes.dynamicSconv;
			void this.bf16Pipes.attnRes;
			void this.loopPipes.crossPassMessages;
			void this.loopPipes.msgGatePrep;
			void this.loopPipes.msgGateDownBf16;
			void this.loopPipes.msgGatePostNorm;
		}
	}

	private getDepthMixTail(): GPUComputePipeline | null {
		if (!this.depthMixTailSupported) return null;
		if (!this.depthMixTail) {
			this.depthMixTail = createInklingDepthMixPipelines(this.device, {
				forceWorkgroup: this.reduceMode !== "subgroup",
			}).depthMixConvTail;
		}
		return this.depthMixTail;
	}

	/**
	 * Set up the low-bit expert kernels (Q3_G64 streaming or K-step, Q25_G64 streaming) and GPU re-quantize every layer's
	 * NVFP4/MXFP8 experts that are resident in the banks into its format. Both formats share one pair buffer and reduce.
	 */
	private initLowBitExperts(forceWorkgroupFallback: boolean, preQuantized?: PreQuantizedEngineWeights): void {
		const cfg = this.config;
		const H = cfg.hiddenSize;
		const I = cfg.intermediateSize;
		const E = cfg.nRoutedExperts;
		const topK = cfg.numExpertsPerTok;
		if (H % 128 !== 0 || I % 128 !== 0) {
			throw new RangeError(`moeFormat "${this.moeFormat}" requires hiddenSize (${H}) and intermediateSize (${I}) divisible by 128`);
		}
		const kernel = this.q3Kernel;
		const hasQ3 = this.layers.some((lw) => lw.expertFormat === "q3");
		const pair = this.makeStorageBytes(topK * H * 4);
		if (kernel === "stream") {
			const sp = createStreamingMoePipelines(this.device, {
				forceWorkgroupFallback,
				gateCap: cfg.mlpGateSoftcap,
				upCap: cfg.mlpUpSoftcap,
				lazy: true,
			});
			let gateUp: Q3MoeStage | undefined;
			let down: Q3MoeStage | undefined;
			if (hasQ3) {
				const gu = streamingMoeDispatch(sp.q3GateUpSpec, I, H, topK);
				const dn = streamingMoeDispatch(sp.q3DownSpec, H, I, topK);
				gateUp = { pipe: sp.q3GateUp, params: this.makeUniformAb(gu.uniform), wgX: gu.wgX, wgY: gu.wgY };
				down = { pipe: sp.q3Down, params: this.makeUniformAb(dn.uniform), wgX: dn.wgX, wgY: dn.wgY };
			}
			this.q3Moe = {
				kernel,
				...(gateUp && down ? { gateUp, down } : {}),
				reduce: { pipe: sp.reduceTopK, params: this.makeUniformAb(streamingReduceUniform(H, topK)), wgX: Math.ceil(H / 64), wgY: 1 },
				pair,
			};
		} else {
			const kp = createQ3KStepPipelines(this.device, {
				gateCap: cfg.mlpGateSoftcap,
				upCap: cfg.mlpUpSoftcap,
				forceWorkgroupFallback,
			});
			const maxT = maxKStepTiles(1, topK, E);
			const indirect = () => {
				const b = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT });
				this.ownedBuffers.push(b);
				return b;
			};
			this.q3Moe = {
				kernel,
				buildTiles: kp.buildTiles,
				gateUp: kp.gateUp,
				down: kp.down,
				reduce: {
					pipe: kp.reduceTokens,
					params: this.makeUniformAb(toArrayBuffer(reduceTokensUniform(1, H, topK, false))),
					wgX: Math.ceil(H / 64),
					wgY: 1,
				},
				planParams: this.makeUniformAb(kstepPlanUniform(1, topK, E, kstepGateUpWorkgroupsX(I), kstepDownWorkgroupsX(H))),
				gateUpDims: this.makeUniformAb(q3KStepDims(I, H, topK, maxT)),
				downDims: this.makeUniformAb(q3KStepDims(H, I, topK, maxT)),
				tiles: this.makeStorageBytes(maxT * KSTEP_EXPERT_TILE_BYTES),
				indGateUp: indirect(),
				indDown: indirect(),
				pair,
			};
		}
		const mkRequant = (label: string, code: string) =>
			this.device.createComputePipeline({
				label,
				layout: "auto",
				compute: { module: this.device.createShaderModule({ label, code }), entryPoint: "main" },
			});
		if (!preQuantized && this.layers.some((lw) => lw.expertFormat === "q3")) {
			this.q3RequantPipes = { nvfp4: mkRequant("q3_requant_nvfp4", nvfp4ToQ3WGSL()), mxfp8: mkRequant("q3_requant_mxfp8", mxfp8ToQ3WGSL()) };
		}
		if (this.layers.some((lw) => lw.expertFormat === "q25")) {
			const zp = createQ25StreamingPipelines(this.device, {
				forceWorkgroupFallback,
				gateCap: cfg.mlpGateSoftcap,
				upCap: cfg.mlpUpSoftcap,
			});
			const gu = q25StreamingDispatch(zp.gateUpSpec, I, H, topK);
			const dn = q25StreamingDispatch(zp.downSpec, H, I, topK);
			this.q25Moe = {
				gateUp: { pipe: zp.gateUp, params: this.makeUniformAb(gu.uniform), wgX: gu.wgX, wgY: gu.wgY },
				down: { pipe: zp.down, params: this.makeUniformAb(dn.uniform), wgX: dn.wgX, wgY: dn.wgY },
			};
			if (!preQuantized) {
				this.q25RequantPipes = {
					nvfp4: mkRequant("q25_requant_nvfp4", nvfp4ToQ25WGSL()),
					mxfp8: mkRequant("q25_requant_mxfp8", mxfp8ToQ25WGSL()),
				};
			}
		}

		if (preQuantized) {
			for (let i = 0; i < this.layers.length; i++) {
				const lw = this.layers[i]!;
				const ex = preQuantized.expertsByLayer[i];
				if (!ex) throw new Error(`Missing pre-quantized experts for layer ${i}`);
				if (lw.expertFormat === "q25") {
					if (!ex.q25W13 || !ex.q25W2) throw new Error(`Missing pre-quantized Q25 experts for layer ${i}`);
					lw.q25W13 = ex.q25W13;
					lw.q25W2 = ex.q25W2;
				} else {
					if (!ex.q3W13 || !ex.q3W2) throw new Error(`Missing pre-quantized Q3 experts for layer ${i}`);
					lw.q3W13 = ex.q3W13;
					lw.q3W2 = ex.q3W2;
				}
			}
			return;
		}

		// Experts resident in the banks are re-quantized now; fromUrl streams the rest layer by layer instead.
		const inBanks = this.layers.filter((lw) => lw.w13Weight && lw.w13Scale && lw.w2Weight && lw.w2Scale);
		if (inBanks.length === 0) return;
		if (inBanks.length !== this.layers.length) throw new Error("Expert tensors must be all in banks or all streamed");
		const enc = this.device.createCommandEncoder();
		const pass = enc.beginComputePass();
		for (const lw of inBanks) {
			if (lw.expertFormat === "q25") {
				lw.q25W13 = this.encodeQ25Requant(pass, lw.mode, lw.w13Weight!, lw.w13Scale!, lw.w13ExpertScalesBuf, 2 * I, H);
				lw.q25W2 = this.encodeQ25Requant(pass, lw.mode, lw.w2Weight!, lw.w2Scale!, lw.w2ExpertScalesBuf, H, I);
			} else {
				lw.q3W13 = this.encodeQ3Requant(pass, lw.mode, lw.w13Weight!, lw.w13Scale!, lw.w13ExpertScalesBuf, 2 * I, H);
				lw.q3W2 = this.encodeQ3Requant(pass, lw.mode, lw.w2Weight!, lw.w2Scale!, lw.w2ExpertScalesBuf, H, I);
			}
			for (const src of [lw.w13Weight!, lw.w13Scale!, lw.w2Weight!, lw.w2Scale!]) {
				let offsets = this.q3ReplacedSources.get(src.buffer);
				if (!offsets) {
					offsets = new Set();
					this.q3ReplacedSources.set(src.buffer, offsets);
				}
				offsets.add(src.offset);
			}
		}
		pass.end();
		this.device.queue.submit([enc.finish()]);
	}

	/** Re-quantize one streamed native expert tensor (in staging buffers) into this layer's Q3_G64 or Q25_G64 w13 or w2. */
	private requantStreamedExperts(
		layerIdx: number,
		which: "w13" | "w2",
		stageW: GPUBuffer,
		weightBytes: number,
		stageS: GPUBuffer,
		scaleBytes: number,
	): void {
		const lw = this.layers[layerIdx];
		if (!lw) throw new RangeError(`Layer ${layerIdx} out of range`);
		const H = this.config.hiddenSize;
		const I = this.config.intermediateSize;
		const enc = this.device.createCommandEncoder();
		const pass = enc.beginComputePass();
		const weight = { buffer: stageW, offset: 0, size: alignUp4(weightBytes) };
		const scale = { buffer: stageS, offset: 0, size: alignUp4(scaleBytes) };
		const expertScales = which === "w13" ? lw.w13ExpertScalesBuf : lw.w2ExpertScalesBuf;
		const rows = which === "w13" ? 2 * I : H;
		const cols = which === "w13" ? H : I;
		if (lw.expertFormat === "q25") {
			const out = this.encodeQ25Requant(pass, lw.mode, weight, scale, expertScales, rows, cols);
			if (which === "w13") lw.q25W13 = out;
			else lw.q25W2 = out;
		} else {
			const out = this.encodeQ3Requant(pass, lw.mode, weight, scale, expertScales, rows, cols);
			if (which === "w13") lw.q3W13 = out;
			else lw.q3W2 = out;
		}
		pass.end();
		this.device.queue.submit([enc.finish()]);
	}

	/** Requantize bounded source staging, then copy its packed output into the complete layer tensor. */
	private async requantStreamedExpertBatch(
		layerIdx: number, which: "w13" | "w2", firstExpert: number, experts: number,
		stageW: GPUBuffer, weightBytes: number, stageS: GPUBuffer, scaleBytes: number,
		stageCoefficients: GPUBuffer,
	): Promise<void> {
		const lw = this.layers[layerIdx]!;
		const rows = which === "w13" ? 2 * this.config.intermediateSize : this.config.hiddenSize;
		const cols = which === "w13" ? this.config.hiddenSize : this.config.intermediateSize;
		const totalExperts = this.config.nRoutedExperts;
		const q25 = lw.expertFormat === "q25";
		if (firstExpert === 0) {
			if (q25) {
				const req = q25RequantDispatch(lw.mode, totalExperts, rows, cols);
				const out = { packed: this.makeStorageBytes(req.packedBytes), scales: this.makeStorageBytes(req.scalesBytes) };
				if (which === "w13") lw.q25W13 = out;
				else lw.q25W2 = out;
			} else {
				const req = q3RequantDispatch(lw.mode, totalExperts, rows, cols);
				const out = { lo: this.makeStorageBytes(req.loBytes), hi: this.makeStorageBytes(req.hiBytes), scales: this.makeStorageBytes(req.scalesBytes) };
				if (which === "w13") lw.q3W13 = out;
				else lw.q3W2 = out;
			}
		}
		const destination = q25 ? (which === "w13" ? lw.q25W13 : lw.q25W2) : (which === "w13" ? lw.q3W13 : lw.q3W2);
		if (!destination) throw new Error("Missing batched expert destination");
		const buffers = (out: Q25ExpertBuffers | Q3ExpertBuffers): GPUBuffer[] =>
			"packed" in out ? [out.packed, out.scales] : [out.lo, out.hi, out.scales];
		const enc = this.device.createCommandEncoder();
		if (lw.mode === "nvfp4") {
			const source = which === "w13" ? lw.w13ExpertScalesBuf : lw.w2ExpertScalesBuf;
			if (!source) throw new Error("Missing native expert coefficients");
			enc.copyBufferToBuffer(source, firstExpert * 4, stageCoefficients, 0, experts * 4);
		}
		const pass = enc.beginComputePass();
		let temporary: Q25ExpertBuffers | Q3ExpertBuffers | undefined;
		try {
			const weight = { buffer: stageW, offset: 0, size: weightBytes };
			const scale = { buffer: stageS, offset: 0, size: scaleBytes };
			temporary = q25
				? this.encodeQ25Requant(pass, lw.mode, weight, scale, stageCoefficients, rows, cols, experts)
				: this.encodeQ3Requant(pass, lw.mode, weight, scale, stageCoefficients, rows, cols, experts);
			pass.end();
			const destinations = buffers(destination);
			buffers(temporary).forEach((buffer, i) => {
				enc.copyBufferToBuffer(buffer, 0, destinations[i]!, firstExpert * destinations[i]!.size / totalExperts, buffer.size);
			});
			this.device.queue.submit([enc.finish()]);
			// Bound live native allocations too: do not enqueue unbounded output scratch awaiting destruction.
			await this.device.queue.onSubmittedWorkDone();
		} finally {
			if (temporary) for (const buffer of buffers(temporary)) {
				const at = this.ownedBuffers.indexOf(buffer);
				if (at >= 0) this.ownedBuffers.splice(at, 1);
				buffer.destroy();
			}
		}
	}

	/** Encode one NVFP4/MXFP8 -> Q25_G64 re-quantization of a whole w13 or w2 tensor (all experts). */
	private encodeQ25Requant(
		pass: GPUComputePassEncoder,
		mode: "nvfp4" | "mxfp8",
		weight: GPUBuffer | GpuSliceBinding,
		scale: GPUBuffer | GpuSliceBinding,
		expertScales: GPUBuffer | undefined,
		rowsPerExpert: number,
		cols: number,
		experts = this.config.nRoutedExperts,
	): Q25ExpertBuffers {
		const pipes = this.q25RequantPipes;
		if (!pipes) throw new Error("Q25 re-quantizer is not initialized");
		if (mode === "nvfp4" && !expertScales) throw new Error("Missing NVFP4 per-expert scales for Q25 re-quantization");
		const req = q25RequantDispatch(mode, experts, rowsPerExpert, cols);
		const out: Q25ExpertBuffers = {
			packed: this.makeStorageBytes(req.packedBytes),
			scales: this.makeStorageBytes(req.scalesBytes),
		};
		const key = `q25_${mode}_${rowsPerExpert}_${cols}_${experts}`;
		let params = this.q3RequantUniforms.get(key);
		if (!params) {
			params = this.makeUniformAb(req.uniform);
			this.q3RequantUniforms.set(key, params);
		}
		const pipe = pipes[mode];
		const entries: Array<[number, GPUBuffer | GpuSliceBinding]> =
			mode === "nvfp4"
				? [[0, weight], [1, scale], [2, expertScales!], [3, out.packed], [4, out.scales], [5, params]]
				: [[0, weight], [1, scale], [2, out.packed], [3, out.scales], [4, params]];
		pass.setPipeline(pipe);
		// One-off bind group, as in encodeQ3Requant: staging buffers are reused across tensors.
		pass.setBindGroup(0, this.device.createBindGroup({
			layout: pipe.getBindGroupLayout(0),
			entries: entries.map(([binding, b]) => ({
				binding,
				resource: b instanceof GPUBuffer ? { buffer: b } : { buffer: b.buffer, offset: b.offset, size: b.size },
			})),
		}));
		pass.dispatchWorkgroups(req.wgX, req.wgY);
		return out;
	}

	/** Encode one NVFP4/MXFP8 -> Q3_G64 re-quantization of a whole w13 or w2 tensor (all experts). */
	private encodeQ3Requant(
		pass: GPUComputePassEncoder,
		mode: "nvfp4" | "mxfp8",
		weight: GPUBuffer | GpuSliceBinding,
		scale: GPUBuffer | GpuSliceBinding,
		expertScales: GPUBuffer | undefined,
		rowsPerExpert: number,
		cols: number,
		experts = this.config.nRoutedExperts,
	): Q3ExpertBuffers {
		const pipes = this.q3RequantPipes;
		if (!pipes) throw new Error("Q3 re-quantizer is not initialized");
		if (mode === "nvfp4" && !expertScales) throw new Error("Missing NVFP4 per-expert scales for Q3 re-quantization");
		const req = q3RequantDispatch(mode, experts, rowsPerExpert, cols);
		const out: Q3ExpertBuffers = {
			lo: this.makeStorageBytes(req.loBytes),
			hi: this.makeStorageBytes(req.hiBytes),
			scales: this.makeStorageBytes(req.scalesBytes),
		};
		const key = `${mode}_${rowsPerExpert}_${cols}_${experts}`;
		let params = this.q3RequantUniforms.get(key);
		if (!params) {
			params = this.makeUniformAb(req.uniform);
			this.q3RequantUniforms.set(key, params);
		}
		const pipe = pipes[mode];
		const entries: Array<[number, GPUBuffer | GpuSliceBinding]> =
			mode === "nvfp4"
				? [[0, weight], [1, scale], [2, expertScales!], [3, out.lo], [4, out.hi], [5, out.scales], [6, params]]
				: [[0, weight], [1, scale], [2, out.lo], [3, out.hi], [4, out.scales], [5, params]];
		pass.setPipeline(pipe);
		// One-off bind group: streamed staging buffers are reused across tensors, so it must not enter the cache.
		pass.setBindGroup(0, this.device.createBindGroup({
			layout: pipe.getBindGroupLayout(0),
			entries: entries.map(([binding, b]) => ({
				binding,
				resource: b instanceof GPUBuffer ? { buffer: b } : { buffer: b.buffer, offset: b.offset, size: b.size },
			})),
		}));
		pass.dispatchWorkgroups(req.wgX, req.wgY);
		return out;
	}

	private initDenseProjections(
		format: InklingDenseFormat,
		forceWorkgroup: boolean,
		fuseAttnProjections: boolean,
		selection: "all" | "attention" | "head" = "all",
		preQuantized?: PreQuantizedEngineWeights,
		densePlaceholders?: ReadonlyMap<GpuSliceBinding, string>,
	): void {
		const cfg = this.config;
		const h = cfg.hiddenSize;
		const q = cfg.numAttentionHeads * cfg.headDim;
		const kv = cfg.numKeyValueHeads * cfg.headDim;
		const rel = cfg.numAttentionHeads * cfg.dRel;
		const dyn = cfg.numKeyValueHeads * cfg.sconvKernelSize;
		type DenseKind = {
			quant: () => GPUComputePipeline;
			matvec: () => GPUComputePipeline;
			softcap: () => GPUComputePipeline;
			rowsPerSg: DenseQuantRowsPerSubgroup;
		};
		let kind: DenseKind;
		if (format === "q3a" || format === "q3s") {
			const q3 = createInklingDenseQ3Pipelines(this.device, { forceWorkgroup, lazy: true });
			const rowsPerSg = q3.rowsPerSubgroup; // same row tiling as Q4/Q6, so the shared workgroup math applies
			kind = format === "q3a"
				? { quant: () => q3.quantizeQ3A, matvec: () => q3.q3aMatvec, softcap: () => q3.q3aMatvecSoftcap, rowsPerSg }
				: { quant: () => q3.quantizeQ3S, matvec: () => q3.q3sMatvec, softcap: () => q3.q3sMatvecSoftcap, rowsPerSg };
		} else {
			const pipes = createInklingDenseQuantPipelines(this.device, { forceWorkgroup, lazy: true });
			const table: Record<DenseQuantStorageFormat, DenseKind> = {
				q8: { quant: () => pipes.quantizeQ8, matvec: () => pipes.q8Matvec, softcap: () => pipes.q8MatvecSoftcap, rowsPerSg: pipes.q8RowsPerSubgroup },
				q6: { quant: () => pipes.quantizeQ6, matvec: () => pipes.q6Matvec, softcap: () => pipes.q6MatvecSoftcap, rowsPerSg: pipes.q6RowsPerSubgroup },
				q4: { quant: () => pipes.quantizeQ4, matvec: () => pipes.q4Matvec, softcap: () => pipes.q4MatvecSoftcap, rowsPerSg: pipes.q4RowsPerSubgroup },
			};
			const k = table[format];
			if (!k) throw new RangeError("Unknown dense format");
			kind = k;
		}
		const quant = preQuantized ? null : kind.quant();
		// Weight planes in bind order, then metadata: Q8 data | Q6 lo4 + hi2 | Q4 lo4 | Q3 lo2 + hi1.
		const layout = (rows: number, cols: number): { planes: number[]; metaBytes: number } => {
			if (format === "q3a" || format === "q3s") {
				const z = q3DenseBufferSizes(format, rows, cols);
				return { planes: [z.lo2Bytes, z.hi1Bytes], metaBytes: z.metaBytes };
			}
			const z = denseQuantBufferSizes(format, rows, cols);
			return {
				planes: format === "q8" ? [z.dataBytes] : format === "q6" ? [z.lo4Bytes, z.hi2Bytes] : [z.lo4Bytes],
				metaBytes: z.metaBytes,
			};
		};
		const quantizeDispatch = (rows: number, cols: number): [number, number, number] =>
			format === "q3a" || format === "q3s" ? q3DenseQuantizeDispatch(format, rows, cols) : denseQuantizeDispatch(rows, cols);
		const enc = preQuantized ? null : this.device.createCommandEncoder();
		const pass = enc ? enc.beginComputePass() : null;
		const prepare = (source: GpuSliceBinding, rows: number, cols: number, softcap = 0) => {
			let weights: GPUBuffer[];
			if (preQuantized) {
				const srcName = densePlaceholders?.get(source);
				const pre = srcName ? preQuantized.denseByName.get(srcName) : undefined;
				if (!pre) throw new Error(`Missing pre-quantized dense weights for ${srcName ?? "unknown"}`);
				weights = pre;
			} else {
				const sizes = layout(rows, cols);
				weights = sizes.planes.map((bytes) => this.makeStorageBytes(bytes));
				weights.push(this.makeStorageBytes(sizes.metaBytes));
				const quantParams = this.makeUniformAb(denseQuantizeParams(rows, cols));
				pass!.setPipeline(quant!);
				pass!.setBindGroup(0, this.bg(quant!, [
					[0, quantParams], [1, source], ...weights.map((buffer, i): [number, GPUBuffer] => [i + 2, buffer]),
				]));
				pass!.dispatchWorkgroups(...quantizeDispatch(rows, cols));
			}
			const pipe = softcap > 0 ? kind.softcap() : kind.matvec();
			this.quantizedProjections.set(source, {
				pipe, weights,
				params: this.makeUniformAb(denseQuantMatvecParams(rows, cols, { softcap })),
				workgroups: denseQuantMatvecWorkgroups(rows, kind.rowsPerSg),
			});
		};
		// Fused attention input projections: row blocks [k | v | q | gate | r | sink] in one weight set per layer.
		// Each block starts on a storage-offset boundary so consumers can bind it as a slice of one output buffer;
		// padding rows are zero weights and never read. k rows read input slot 1, v rows slot 2, the rest slot 0.
		const alignRows = Math.max(16, Math.max(256, this.device.limits.minStorageBufferOffsetAlignment) / 4);
		const blocks: [keyof AttnProjectionOutputs, number][] = [
			["k", kv], ["v", kv], ["q", q], ["gate", q], ["r", rel], ["sink", cfg.numAttentionHeads],
		];
		const starts = new Map<keyof AttnProjectionOutputs, number>();
		let fusedRows = 0;
		for (const [name, rows] of blocks) {
			fusedRows = Math.ceil(fusedRows / alignRows) * alignRows;
			starts.set(name, fusedRows);
			fusedRows += rows;
		}
		const fuse = selection !== "head" && fuseAttnProjections && Number.isInteger(alignRows) && alignRows % 16 === 0;
		if (fuse) {
			const sizes = layout(fusedRows, h);
			const rowsPerSg = kind.rowsPerSg;
			const split = { split0: starts.get("v")!, split1: starts.get("q")! };
			const output = this.makeStorageBytes(fusedRows * 4);
			const fused: FusedAttnProjection = {
				pipe: kind.matvec(),
				paramsSeparate: this.makeUniformAb(denseQuantMatvecParams(fusedRows, h, { inputSplit: { ...split, slots: [1, 2, 0] } })),
				paramsShared: this.makeUniformAb(denseQuantMatvecParams(fusedRows, h, { inputSplit: { ...split, slots: [0, 0, 0] } })),
				output,
				workgroups: denseQuantMatvecWorkgroups(fusedRows, rowsPerSg),
				weightsByLayer: new Map(),
				starts: {
					k: starts.get("k")!,
					v: starts.get("v")!,
					q: starts.get("q")!,
					gate: starts.get("gate")!,
					r: starts.get("r")!,
					sink: starts.get("sink")!,
				},
				packStaticParams: this.makeUniformAb(
					makeU32UniformAb([q, kv, rel, starts.get("q")!, starts.get("k")!, starts.get("v")!, starts.get("r")!, 0]),
				),
				packDynamicParams: this.makeUniformAb(
					makeU32UniformAb([
						q, kv, rel, cfg.numKeyValueHeads,
						cfg.headDim, this.vDynHeadOffset, starts.get("q")!, starts.get("k")!,
						starts.get("v")!, starts.get("r")!, 0, 0,
					]),
				),
			};
			for (let li = 0; li < this.layers.length; li++) {
				const layer = this.layers[li]!;
				if (preQuantized) {
					const weights = preQuantized.fusedAttnByLayer?.[li];
					if (!weights) throw new Error(`Missing pre-quantized fused attention weights for layer ${li}`);
					fused.weightsByLayer.set(layer, weights);
					continue;
				}
				const weights = sizes.planes.map((bytes) => this.makeStorageBytes(bytes));
				weights.push(this.makeStorageBytes(sizes.metaBytes));
				const sources: Record<keyof AttnProjectionOutputs, GpuSliceBinding> = {
					k: layer.wk, v: layer.wv, q: layer.wq, gate: layer.wGate, r: layer.wr, sink: layer.wSink,
				};
				for (const [name, rows] of blocks) {
					const quantParams = this.makeUniformAb(denseQuantizeParams(rows, h, 0, starts.get(name)!));
					pass!.setPipeline(quant!);
					pass!.setBindGroup(0, this.bg(quant!, [
						[0, quantParams], [1, sources[name]], ...weights.map((buffer, i): [number, GPUBuffer] => [i + 2, buffer]),
					]));
					pass!.dispatchWorkgroups(...quantizeDispatch(rows, h));
				}
				fused.weightsByLayer.set(layer, weights);
			}
			const slice = (name: keyof AttnProjectionOutputs, rows: number): GpuSliceBinding =>
				({ buffer: output, offset: starts.get(name)! * 4, size: rows * 4 });
			this.attnProjOut = {
				q: slice("q", q), gate: slice("gate", q), r: slice("r", rel),
				sink: slice("sink", cfg.numAttentionHeads), k: slice("k", kv), v: slice("v", kv),
			};
			this.fusedAttnProjection = fused;
			this.fusedAttnProjections = true;
		}
		for (const layer of selection === "head" ? [] : this.layers) {
			if (!fuse) {
				prepare(layer.wq, q, h);
				prepare(layer.wGate, q, h);
				prepare(layer.wr, rel, h);
				prepare(layer.wSink, cfg.numAttentionHeads, h);
				prepare(layer.wk, kv, h);
				prepare(layer.wv, kv, h);
			}
			prepare(layer.wo, h, q);
			if (layer.kDynProj) prepare(layer.kDynProj, dyn, h);
			if (layer.vDynProj) prepare(layer.vDynProj, dyn, h);
		}
		if (selection !== "attention") {
			prepare(this.unembedWeight, cfg.unpaddedVocabSize, h, cfg.finalLogitSoftcapping);
		}
		if (pass && enc) {
			pass.end();
			this.device.queue.submit([enc.finish()]);
		}
	}

	private encodeQuantizedProjection(
		pass: GPUComputePassEncoder, source: GpuSliceBinding, input: GpuSliceBinding | GPUBuffer, output: GpuSliceBinding | GPUBuffer,
	): boolean {
		const projection = this.quantizedProjections.get(source);
		if (!projection) return false;
		const { pipe, params, weights, workgroups } = projection;
		pass.setPipeline(pipe);
		pass.setBindGroup(0, this.bg(pipe, [
			[0, params], ...weights.map((buffer, i): [number, GPUBuffer] => [i + 1, buffer]),
			[weights.length + 1, input], [weights.length + 2, output],
		]));
		pass.dispatchWorkgroups(workgroups);
		return true;
	}

	/** Load directly from an in-memory binary `.safetensors` buffer (zero conversion). */
	static fromBuffer(
		device: GPUDevice,
		safetensorsBytes: Uint8Array,
		configJson: unknown,
		hfQuantConfigJson: unknown,
		opts: InklingRealEngineOptions = {},
	): InklingRealEngine {
		resolveDenseFormats(opts);
		const embedPlacement = resolveEmbedPlacement(opts);
		inklingExpertUploadBatchSize(opts.expertUploadBatchSize);
		const cfg = parseInklingRealConfig(configJson);
		validateRealKvFormat(opts.kvFormat, cfg.headDim);
		const modes = parseInklingQuantConfig(hfQuantConfigJson);
		const header = parseSafetensorsBuffer(safetensorsBytes);
		const validation = validateInklingSafetensorsHeader(header, cfg, modes);
		if (!validation.ok) {
			throw new Error(
				`Safetensors schema mismatch: missing=${validation.missing.length}, mismatched=${validation.mismatched.length}, unexpected=${validation.unexpectedLlm.length}`,
			);
		}
		const maxBufferBytes = Math.min(
			opts.maxBankBytes ?? device.limits.maxBufferSize,
			device.limits.maxBufferSize,
			device.limits.maxStorageBufferBindingSize,
		);
		const plan = planSafetensorsGpuBanks(header, {
			includePrefixes: ["model.llm."],
			maxBufferBytes,
			alignBytes: Math.max(256, device.limits.minStorageBufferOffsetAlignment),
			exclude: (name) => embedPlacement === "cpu" && name === "model.llm.embed.weight",
		});

		const bankBuffers: GPUBuffer[] = [];
		let engine: InklingRealEngine | undefined;
		try {
			for (const bank of plan.banks) {
				const buf = device.createBuffer({
					size: Math.max(4, bank.byteLength),
					usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
				});
				bankBuffers.push(buf);
				for (const s of bank.slices) {
					const raw = safetensorsBytes.subarray(s.fileOffset, s.fileOffset + s.byteLength);
					const paddedLen = alignUp4(s.byteLength);
					const ab = new ArrayBuffer(paddedLen);
					new Uint8Array(ab).set(raw);
					device.queue.writeBuffer(buf, s.bankOffset, ab);
				}
			}
			const reader = (name: string) => {
				const e = header.tensors.get(name);
				if (!e) throw new RangeError(`Missing tensor ${name}`);
				const raw = safetensorsBytes.subarray(e.fileOffset, e.fileOffset + e.byteLength);
				return embedPlacement === "cpu" && name === "model.llm.embed.weight" ? raw.slice() : raw;
			};
			engine = new InklingRealEngine(device, cfg, validation, plan, bankBuffers, reader, modes, opts, undefined, (owned) => { engine = owned; });
			return engine;
		} catch (err) {
			if (engine) engine.destroy();
			else for (const b of bankBuffers) b.destroy();
			throw err;
		}
	}

	/**
	 * Stream a published `thinkingmachines/Inkling-2-Mini` safetensors URL directly into WebGPU via
	 * HTTP 206 Range requests (with optional OPFS persistence), skipping all 422 vision tensors (0.637 GB).
	 */
	static async fromUrl(
		device: GPUDevice,
		urls: { safetensorsUrl: string; configUrl: string; quantConfigUrl: string },
		opts: InklingRealEngineOptions = {},
	): Promise<InklingRealEngine> {
		opts.signal?.throwIfAborted();
		const fetchLoad: typeof fetch = opts.signal
			? (input, init) => fetch(input, { ...init, signal: opts.signal })
			: fetch;
		const { denseFormat, lmHeadFormat } = resolveDenseFormats(opts);
		const embedPlacement = resolveEmbedPlacement(opts);
		const expertUploadBatchSize = inklingExpertUploadBatchSize(opts.expertUploadBatchSize);
		const [cfgRes, qRes] = await Promise.all([fetchLoad(urls.configUrl), fetchLoad(urls.quantConfigUrl)]);
		if (!cfgRes.ok) throw new Error(`Failed to fetch config.json: HTTP ${cfgRes.status}`);
		if (!qRes.ok) throw new Error(`Failed to fetch hf_quant_config.json: HTTP ${qRes.status}`);
		const cfg = parseInklingRealConfig(await cfgRes.json());
		validateRealKvFormat(opts.kvFormat, cfg.headDim);
		const modes = parseInklingQuantConfig(await qRes.json());
		const header = await fetchSafetensorsHeader(urls.safetensorsUrl, { fetchFn: fetchLoad });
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
		const quantizedForLoad = (name: string): boolean =>
			isQuantizedSource(name) &&
			(name === "model.llm.unembed.weight" ? lmHeadFormat !== "bf16" : denseFormat !== "bf16");
		const releaseSources =
			(denseFormat !== "bf16" || lmHeadFormat !== "bf16") && opts.releaseQuantizedSources !== false;
		// Low-bit moeFormat: stream each native expert tensor through a staging buffer into Q3_G64/Q25_G64 instead of
		// planning it into the banks, so the native experts (15.7 GB on fcd43a4) are never resident.
		// releaseQuantizedSources: false keeps them in the banks and re-quantizes in place (A/B and debugging).
		const streamExperts = opts.moeFormat !== undefined && opts.moeFormat !== "native" && opts.releaseQuantizedSources !== false;
		const plan = planSafetensorsGpuBanks(header, {
			includePrefixes: ["model.llm."],
			maxBufferBytes,
			alignBytes: Math.max(256, device.limits.minStorageBufferOffsetAlignment),
			...(releaseSources ? { placeLast: quantizedForLoad } : {}),
			exclude: (name) => (streamExperts && isExpertSource(name)) ||
				(embedPlacement === "cpu" && name === "model.llm.embed.weight"),
		});
		const streamedExpertEntries = streamExperts
			? Array.from({ length: cfg.numHiddenLayers }, (_, i) => {
				const p = `model.llm.layers.${i}.mlp.experts`;
				const get = (n: string) => {
					const e = header.tensors.get(n);
					if (!e) throw new RangeError(`Missing expert tensor ${n}`);
					return e;
				};
				const entry = {
					w13: get(`${p}.w13_weight`), w13Scale: get(`${p}.w13_weight_scale`),
					w2: get(`${p}.w2_weight`), w2Scale: get(`${p}.w2_weight_scale`),
				};
				const plan13 = planInklingExpertUploads({ srcFormat: modes.get(i)!, experts: cfg.nRoutedExperts, rowsPerExpert: 2 * cfg.intermediateSize, cols: cfg.hiddenSize, maxBatchExperts: expertUploadBatchSize });
				const plan2 = planInklingExpertUploads({ srcFormat: modes.get(i)!, experts: cfg.nRoutedExperts, rowsPerExpert: cfg.hiddenSize, cols: cfg.intermediateSize, maxBatchExperts: expertUploadBatchSize });
				if (entry.w13.byteLength !== plan13.weightBytes || entry.w13Scale.byteLength !== plan13.scaleBytes ||
					entry.w2.byteLength !== plan2.weightBytes || entry.w2Scale.byteLength !== plan2.scaleBytes) {
					throw new RangeError(`Native expert byte layout does not match layer ${i}`);
				}
				return { ...entry, plan13, plan2 };
			})
			: [];
		const streamedExpertBytes = streamedExpertEntries.reduce(
			(a, e) => a + e.w13.byteLength + e.w13Scale.byteLength + e.w2.byteLength + e.w2Scale.byteLength, 0);

		const needCpuMetadata = new Set<string>([
			"model.llm.norm.weight",
			"model.llm.middle_cycle_cross_pass_queries",
			"model.llm.middle_cycle_cross_pass_kv_queries",
		]);
		for (let i = 0; i < cfg.numHiddenLayers; i++) {
			const p = `model.llm.layers.${i}`;
			needCpuMetadata.add(`${p}.attn.q_l2_clip.scale`);
			needCpuMetadata.add(`${p}.attn.rel_l2_clip.scale`);
			needCpuMetadata.add(`${p}.attn.rel_logits_proj.proj`);
			needCpuMetadata.add(`${p}.mlp_norm.weight`);
			if (isSlidingLayer(cfg, i)) {
				needCpuMetadata.add(`${p}.attn_norm.weight`);
			} else {
				needCpuMetadata.add(`${p}.q_input_norm.weight`);
				needCpuMetadata.add(`${p}.k_input_norm.weight`);
				needCpuMetadata.add(`${p}.v_input_norm.weight`);
			}
			if (isLoopLayer(cfg, i)) {
				for (const role of ["attn", "k", "v", "mlp"] as const) {
					needCpuMetadata.add(`${p}.controllers.${role}.down_weight`);
					needCpuMetadata.add(`${p}.controllers.${role}.forget_weight`);
					needCpuMetadata.add(`${p}.controllers.${role}.gain_weight`);
				}
			}
			if (modes.get(i) === "nvfp4") {
				needCpuMetadata.add(`${p}.mlp.experts.w13_weight_amax`);
				needCpuMetadata.add(`${p}.mlp.experts.w13_weight_outer_scale_denominator`);
				needCpuMetadata.add(`${p}.mlp.experts.w2_weight_amax`);
				needCpuMetadata.add(`${p}.mlp.experts.w2_weight_outer_scale_denominator`);
			}
		}

		const parallel = opts.parallelTransfers ?? 1;
		if (!Number.isInteger(parallel) || parallel < 1 || parallel > 4) {
			throw new RangeError("parallelTransfers must be within 1..4");
		}
		const transfers = new AbortController();
		const transferSignal = opts.signal ? AbortSignal.any([transfers.signal, opts.signal]) : transfers.signal;
		const fetchRangeStrict = async (start: number, end: number): Promise<Response> => {
			const res = await fetch(urls.safetensorsUrl, {
				headers: { Range: `bytes=${start}-${end}` },
				signal: transferSignal,
			});
			if (res.status !== 206) {
				if (res.body && !res.body.locked) await res.body.cancel().catch(() => {});
				throw new Error(`Expected HTTP 206 Partial Content for bytes=${start}-${end}, got HTTP ${res.status}`);
			}
			const cr = res.headers.get("content-range") || "";
			const m = cr.match(/^bytes\s+(\d+)-(\d+)\/(\d+)$/i);
			if (!m || Number(m[1]) !== start || Number(m[2]) !== end) {
				if (res.body && !res.body.locked) await res.body.cancel().catch(() => {});
				throw new Error(`Invalid Content-Range "${cr}" for bytes=${start}-${end}`);
			}
			const total = Number(m[3]);
			if (header.totalFileBytes !== null && total !== header.totalFileBytes) {
				if (res.body && !res.body.locked) await res.body.cancel().catch(() => {});
				throw new Error(`Remote safetensors size changed during streaming (${total} != ${header.totalFileBytes})`);
			}
			return res;
		};

		const cpuMeta = new Map<string, Uint8Array>();
		const bankBuffers: GPUBuffer[] = [];
		let loadedBytes = 0;
		const hostEmbed = embedPlacement === "cpu" ? header.tensors.get("model.llm.embed.weight")! : undefined;
		const totalBytes = plan.includedBytes + streamedExpertBytes + (hostEmbed?.byteLength ?? 0);
		const MAX_COALESCED_BYTES = 16 * 1024 * 1024;
		const reportProgress = (bank: number) => opts.onProgress?.({
			phase: `bank ${bank + 1}/${plan.banks.length}`,
			loadedBytes,
			totalBytes,
			percent: totalBytes > 0 ? Math.min(100, loadedBytes * 100 / totalBytes) : 100,
		});
		const streamSlice = async (res: Response, buf: GPUBuffer, offset: number, count: number, bank: number) => {
			if (!res.body) throw new Error("Missing HTTP 206 response body");
			const reader = res.body.getReader();
			const staged = new Uint8Array(MAX_COALESCED_BYTES);
			let used = 0;
			let uploaded = 0;
			let received = 0;
			try {
				for (;;) {
					const { value, done } = await reader.read();
					if (done) break;
					received += value.byteLength;
					if (received > count) throw new Error("Oversized HTTP 206 body");
					for (let cursor = 0; cursor < value.byteLength;) {
						const size = Math.min(value.byteLength - cursor, staged.length - used);
						staged.set(value.subarray(cursor, cursor + size), used);
						used += size;
						cursor += size;
						if (used === staged.length) {
							device.queue.writeBuffer(buf, offset + uploaded, staged);
							await device.queue.onSubmittedWorkDone();
							uploaded += used;
							loadedBytes += used;
							used = 0;
							reportProgress(bank);
						}
					}
				}
				if (received !== count) throw new Error(`Short HTTP 206 body: got ${received}, expected ${count}`);
				if (used) {
					const aligned = alignUp4(used);
					staged.fill(0, used, aligned);
					device.queue.writeBuffer(buf, offset + uploaded, staged, 0, aligned);
					loadedBytes += used;
					reportProgress(bank);
				}
			} finally {
				await reader.cancel().catch(() => {});
				reader.releaseLock();
			}
		};

		const uploadBank = async (bank: GpuBankPlan["banks"][number]) => {
			const buf = device.createBuffer({
				size: Math.max(4, bank.byteLength),
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
			});
			bankBuffers[bank.bankIndex] = buf;
			// Coalesce strictly contiguous file-offset slices into <=16 MiB HTTP 206 bursts (never fetches skipped vision gaps)
			let i = 0;
			while (i < bank.slices.length) {
				const first = bank.slices[i]!;
				const runStart = first.fileOffset;
				let runEnd = first.fileOffset + first.byteLength;
				let j = i + 1;
				while (j < bank.slices.length) {
					const nxt = bank.slices[j]!;
					if (nxt.fileOffset !== runEnd) break;
					if (runEnd + nxt.byteLength - runStart > MAX_COALESCED_BYTES) break;
					runEnd += nxt.byteLength;
					j++;
				}
				const response = await fetchRangeStrict(runStart, runEnd - 1);
				const count = runEnd - runStart;
				if (count > MAX_COALESCED_BYTES && !needCpuMetadata.has(first.name)) {
					await streamSlice(response, buf, first.bankOffset, first.byteLength, bank.bankIndex);
					i = j;
					continue;
				}
				const chunk = new Uint8Array(await response.arrayBuffer());
				if (chunk.byteLength !== count) throw new Error(`Short HTTP 206 body: got ${chunk.byteLength}, expected ${count}`);
				for (let k = i; k < j; k++) {
					const s = bank.slices[k]!;
					const relOff = s.fileOffset - runStart;
					const raw = chunk.subarray(relOff, relOff + s.byteLength);
					if (needCpuMetadata.has(s.name)) cpuMeta.set(s.name, new Uint8Array(raw));
					const ab = new ArrayBuffer(alignUp4(s.byteLength));
					new Uint8Array(ab).set(raw);
					device.queue.writeBuffer(buf, s.bankOffset, ab);
					loadedBytes += s.byteLength;
				}
				reportProgress(bank.bankIndex);
				i = j;
			}
		};

		let engine: InklingRealEngine | undefined;
		let preBuiltQ4Embed: Q4EmbedTable | null = null;
		try {
			if (hostEmbed) {
				if (opts.gpuQ4Embed === true) {
					const rowBytes = cfg.hiddenSize * 2;
					if (hostEmbed.byteLength !== cfg.vocabSize * rowBytes) {
						throw new RangeError("embed.weight size does not match vocab x hidden BF16");
					}
					preBuiltQ4Embed = await buildQ4EmbedTable(
						device,
						async (start, count) => {
							const byteOff = start * rowBytes;
							const byteLen = count * rowBytes;
							const response = await fetchRangeStrict(
								hostEmbed.fileOffset + byteOff,
								hostEmbed.fileOffset + byteOff + byteLen - 1,
							);
							const chunk = new Uint8Array(await response.arrayBuffer());
							if (chunk.byteLength !== byteLen) {
								throw new Error(`Invalid embedding HTTP 206 body: got ${chunk.byteLength}, expected ${byteLen}`);
							}
							return chunk;
						},
						cfg.vocabSize,
						cfg.hiddenSize,
						{
							chunkRows: Math.min(cfg.vocabSize, 2048),
							signal: transferSignal,
							onChunk: (count) => {
								loadedBytes += count;
								opts.onProgress?.({ phase: "GPU Q4 embedding", loadedBytes, totalBytes, percent: loadedBytes * 100 / totalBytes });
							},
						},
					);
				} else {
					const owned = new Uint8Array(hostEmbed.byteLength);
					for (let offset = 0; offset < owned.byteLength; offset += MAX_COALESCED_BYTES) {
						const count = Math.min(MAX_COALESCED_BYTES, owned.byteLength - offset);
						const response = await fetchRangeStrict(hostEmbed.fileOffset + offset, hostEmbed.fileOffset + offset + count - 1);
						const chunk = new Uint8Array(await response.arrayBuffer());
						if (chunk.byteLength !== count) throw new Error(`Invalid embedding HTTP 206 body: got ${chunk.byteLength}, expected ${count}`);
						owned.set(chunk, offset);
						loadedBytes += count;
						opts.onProgress?.({ phase: "CPU embedding", loadedBytes, totalBytes, percent: loadedBytes * 100 / totalBytes });
					}
					cpuMeta.set("model.llm.embed.weight", owned);
				}
			}
			let cursor = 0;
			const workers = Array.from({ length: Math.min(parallel, plan.banks.length) }, async () => {
				try {
					while (cursor < plan.banks.length && !transferSignal.aborted) {
						await uploadBank(plan.banks[cursor++]!);
					}
				} catch (error) {
					transfers.abort(error);
				}
			});
			await Promise.all(workers);
			transferSignal.throwIfAborted();
			const reader = (name: string) => {
				const b = cpuMeta.get(name);
				if (!b) throw new RangeError(`Missing cached metadata tensor ${name}`);
				return b;
			};
			engine = new InklingRealEngine(
				device,
				cfg,
				validation,
				plan,
				bankBuffers,
				reader,
				modes,
				opts,
				undefined,
				(owned) => { engine = owned; },
				preBuiltQ4Embed,
			);
			if (releaseSources) {
				// The quantizer dispatches read these banks; free them only after that work has finished.
				await device.queue.onSubmittedWorkDone();
				engine.releaseSourceBanks(quantizedForLoad);
			}
			if (streamExperts) {
				let maxW = 0;
				let maxS = 0;
				for (const e of streamedExpertEntries) {
					maxW = Math.max(maxW, e.plan13.stagingWeightBytes, e.plan2.stagingWeightBytes);
					maxS = Math.max(maxS, e.plan13.stagingScaleBytes, e.plan2.stagingScaleBytes);
				}
				if (maxW > maxBufferBytes || maxS > maxBufferBytes) {
					throw new RangeError(`Expert tensor (${Math.max(maxW, maxS)} B) exceeds maxBufferBytes (${maxBufferBytes} B)`);
				}
				const stageW = device.createBuffer({ size: maxW, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
				let stageS: GPUBuffer | undefined;
				let stageCoefficients: GPUBuffer | undefined;
				try {
					stageS = device.createBuffer({ size: maxS, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
					stageCoefficients = device.createBuffer({ size: Math.max(4, Math.min(cfg.nRoutedExperts, expertUploadBatchSize) * 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
					const fill = async (entry: { fileOffset: number; byteLength: number }, buf: GPUBuffer) => {
						const res = await fetchRangeStrict(entry.fileOffset, entry.fileOffset + entry.byteLength - 1);
						await streamSlice(res, buf, 0, entry.byteLength, plan.banks.length - 1);
					};
					for (let i = 0; i < streamedExpertEntries.length; i++) {
						const e = streamedExpertEntries[i]!;
						for (const [w, sc, which, transfer] of [[e.w13, e.w13Scale, "w13", e.plan13], [e.w2, e.w2Scale, "w2", e.plan2]] as const) {
							for (const batch of transfer.batches) {
								await fill({ fileOffset: w.fileOffset + batch.weightOffset, byteLength: batch.weightBytes }, stageW);
								await fill({ fileOffset: sc.fileOffset + batch.scaleOffset, byteLength: batch.scaleBytes }, stageS);
								if (batch.experts === cfg.nRoutedExperts) {
									engine.requantStreamedExperts(i, which, stageW, batch.weightBytes, stageS, batch.scaleBytes);
								} else {
									await engine.requantStreamedExpertBatch(i, which, batch.firstExpert, batch.experts,
										stageW, batch.weightBytes, stageS, batch.scaleBytes, stageCoefficients);
								}
								engine.q3StreamedExpertBytes += batch.weightBytes + batch.scaleBytes;
							}
						}
					}
					await device.queue.onSubmittedWorkDone();
				} finally {
					stageW.destroy();
					stageS?.destroy();
					stageCoefficients?.destroy();
				}
			}
			transferSignal.throwIfAborted();
			return engine;
		} catch (err) {
			if (engine) {
				engine.destroy();
			} else {
				preBuiltQ4Embed?.lo4.destroy();
				preBuiltQ4Embed?.meta.destroy();
				for (const b of bankBuffers) b?.destroy();
			}
			throw err;
		}
	}

	/**
	 * Load a pre-quantized Mission 2c.2/2c.3 `OpenPack` (`16gb-q25-v1` or `m5-spec-v1`) directly
	 * into WebGPU storage buffers with bounded <= 16 MiB staging and zero GPU re-quantization.
	 */
	static async fromPack(
		device: GPUDevice,
		pack: OpenPack,
		opts: InklingRealEngineOptions = {},
	): Promise<InklingRealEngine> {
		const loaded = await loadPreQuantizedPackToGpu(device, pack, opts);
		const mergedOpts: InklingRealEngineOptions = {
			...opts,
			denseFormat: loaded.resolvedOpts.denseFormat,
			lmHeadFormat: loaded.resolvedOpts.lmHeadFormat,
			moeFormat: loaded.resolvedOpts.moeFormat,
			embedPlacement: loaded.resolvedOpts.embedPlacement,
			kvFormat: loaded.resolvedOpts.kvFormat,
			fusedAttnProjections: loaded.resolvedOpts.fusedAttnProjections,
		};
		const reader = (name: string): Uint8Array => {
			const b = loaded.cpuMeta.get(name);
			if (!b) throw new RangeError(`Missing cached pack metadata tensor ${name}`);
			return b;
		};
		let engine: InklingRealEngine | undefined;
		try {
			engine = new InklingRealEngine(
				device,
				loaded.config,
				loaded.validation,
				loaded.bankPlan,
				loaded.bankBuffers,
				reader,
				loaded.expertModes,
				mergedOpts,
				loaded.preQuantized,
				(owned) => { engine = owned; },
			);
			if (loaded.coreHydrateQuotaExceeded) {
				engine.progressiveOpfsQuotaFull = true;
			}
			if (opts.progressive && opts.autoBackgroundFill !== false && engine.progressiveExperts) {
				if (loaded.coreHydrateQuotaExceeded) {
					opts.onProgressiveProgress?.(engine.progressiveExperts.getProgress());
				} else {
					engine.progressiveExperts.startBackgroundFill({
						concurrency: opts.backgroundFillConcurrency,
						onProgress: opts.onProgressiveProgress,
					});
				}
			}
			return engine;
		} catch (err) {
			if (engine) {
				engine.destroy();
			} else {
				loaded.preQuantized.pagedCpuEmbed?.destroy();
				loaded.preQuantized.progressive?.stop();
				loaded.preQuantized.boundedExperts?.stop();
				for (const b of loaded.preQuantized.ownedBuffers) b.destroy();
				for (const b of loaded.bankBuffers) b.destroy();
			}
			throw err;
		}
	}

	/** Current progressive expert residency & background OPFS fill snapshot, or `null` when not loaded progressively. */
	get progressiveProgress(): ProgressiveExpertProgress | null {
		return this.progressiveExperts?.getProgress() ?? null;
	}

	/** True while progressive boot still has cold experts not yet resident in GPU VRAM. */
	get hasColdProgressiveExperts(): boolean {
		return this.progressiveExperts?.hasColdExperts() ?? false;
	}

	/** True when the engine is running with Track 6a bounded-VRAM per-layer GPU expert slot caching. */
	get hasBoundedExperts(): boolean {
		return this.boundedExperts?.plan.isBounded ?? false;
	}

	/** Live bounded GPU expert slot cache telemetry, or `null` when running full-resident experts. */
	get boundedExpertStats(): BoundedExpertCacheStats | null {
		return this.boundedExperts?.getStats() ?? null;
	}

	/** Reset bounded GPU expert slot cache hit/miss/byte counters (keeps currently cached GPU slots warm). */
	resetBoundedExpertStats(): void {
		this.boundedExperts?.resetStats();
	}

	/** Pause background OPFS & GPU expert fill (ref-counted). */
	pauseBackgroundFill(): void {
		this.progressiveExperts?.pauseBackground();
	}

	/** Resume background OPFS & GPU expert fill (ref-counted). */
	resumeBackgroundFill(): void {
		this.progressiveExperts?.resumeBackground();
	}

	/** Start (or attach to) background OPFS shard fill & GPU expert upload pump. */
	startBackgroundFill(opts?: {
		concurrency?: number;
		onProgress?: (progress: ProgressiveExpertProgress) => void;
	}): import("../loader/inkling-opfs-store.ts").BackgroundFillHandle | null {
		return this.progressiveExperts?.startBackgroundFill(opts) ?? null;
	}

	/** Upload any cold experts whose shards are already committed in OPFS. */
	async pumpCachedProgressiveExperts(): Promise<number> {
		return (await this.progressiveExperts?.pumpCachedExperts()) ?? 0;
	}

	/** Bulk-hydrate all remaining cold shards to OPFS in parallel and upload every cold expert to GPU VRAM. */
	async hydrateProgressiveExperts(opts?: { concurrency?: number; signal?: AbortSignal }): Promise<number> {
		return this.runExclusive(async () => {
			if (!this.progressiveExperts?.hasColdExperts()) return 0;
			return await this.progressiveExperts.hydrateAll(opts);
		});
	}

	/**
	 * Destroy banks whose every tensor matches `isSource` (BF16 weights already re-quantized on the GPU). Each released
	 * tensor must have a quantized replacement; the BF16 dense path must not run afterwards.
	 */
	private releaseSourceBanks(isSource: (name: string) => boolean): void {
		for (const bank of this.bankPlan.banks) {
			if (bank.slices.length === 0 || !bank.slices.every((s) => isSource(s.name))) continue;
			const buf = this.bankBuffers[bank.bankIndex];
			if (!buf) continue;
			for (const s of bank.slices) {
				if (!this.hasQuantizedReplacement(buf, s.bankOffset)) throw new Error(`Cannot release ${s.name}: no quantized replacement`);
			}
			const at = this.ownedBuffers.indexOf(buf);
			if (at >= 0) this.ownedBuffers.splice(at, 1);
			this.releasedSourceBytes += buf.size;
			buf.destroy();
		}
	}

	private hasQuantizedReplacement(buffer: GPUBuffer, offset: number): boolean {
		if (this.q3ReplacedSources.get(buffer)?.has(offset)) return true;
		for (const source of this.quantizedProjections.keys()) {
			if (source.buffer === buffer && source.offset === offset) return true;
		}
		const fused = this.fusedAttnProjection;
		if (!fused) return false;
		for (const layer of this.layers) {
			if (!fused.weightsByLayer.has(layer)) continue;
			for (const w of [layer.wk, layer.wv, layer.wq, layer.wGate, layer.wr, layer.wSink]) {
				if (w.buffer === buffer && w.offset === offset) return true;
			}
		}
		return false;
	}

	/** Bytes in GPU buffers owned by the loaded engine, excluding per-token staging buffers. */
	get residentGpuBufferBytes(): number {
		this.assertAlive();
		return this.ownedBuffers.reduce((total, buffer) => total + buffer.size, 0);
	}

	/** Retained host embedding tensor bytes (actual live paged slab + index bytes when Track 6m is active). */
	get cpuEmbeddingHostBytes(): number {
		this.assertAlive();
		return this.cpuEmbedUploader?.table.hostResidentBytes ?? 0;
	}

	/** Live Track 6m paged CPU embedding cache telemetry, or `null` when using eager RAM or GPU embeddings. */
	get pagedCpuEmbedStats(): PagedCpuEmbedStats | null {
		this.assertAlive();
		return this.pagedCpuEmbed?.getStats() ?? null;
	}

	/** Reset Track 6m paged CPU embedding lookup/fetch counters (keeps currently cached rows warm). */
	resetPagedCpuEmbedStats(): void {
		this.assertAlive();
		this.pagedCpuEmbed?.resetStats();
	}

	/** Exact allocated GPU KV cache bytes and per-visit pack/SDPA/reset provenance counters across all logical visits. */
	get kvCacheSummary(): InklingKvCacheSummary {
		this.assertAlive();
		let totalBytes = 0;
		const layersSeen = new Set<number>();
		const perVisit: InklingKvVisitStats[] = this.schedule.map((step) => {
			const vc = this.visitCaches[step.cacheIdx]!;
			const slotABytes = vc.slotA.size;
			const slotBBytes = vc.slotB.size;
			totalBytes += slotABytes + slotBBytes;
			layersSeen.add(step.layerIdx);
			return {
				cacheIdx: step.cacheIdx,
				layerIdx: step.layerIdx,
				passIdx: step.passIdx,
				isSliding: step.isSliding,
				kvFormat: this.kvFormat,
				slotABytes,
				slotBBytes,
				packDispatches: vc.packDispatches,
				sdpaDispatches: vc.sdpaDispatches,
				resetClears: vc.resetClears,
			};
		});
		return {
			kvFormat: this.kvFormat,
			kv35SubgroupsActive: this.kv35SubgroupsActive,
			physicalLayersCovered: layersSeen.size,
			visitCount: perVisit.length,
			totalBytes,
			resetCount: this.kvResetCount,
			perVisit,
		};
	}

	/** Reset KV caches, short-conv states, and token position to 0. */
	reset(): void {
		this.assertIdle();
		this.clearState();
	}

	/** Tokens currently held in the KV cache. */
	get currentPosition(): number {
		return this.position;
	}

	/** Positions currently allocated in each global KV visit; grows on demand up to maxGlobalPositions. */
	get globalPositionCapacity(): number {
		this.assertAlive();
		return this.allocatedGlobalPositions;
	}

	/**
	 * Copy the decode state at the current position (sliding-window KV rings and every visit's four short-conv
	 * states) to a new GPU buffer. Global KV is position-indexed and stays in place, so the snapshot stays restorable
	 * until reset() or a restore to an earlier position. Await `snapshot.ready` before restoring; `destroy()` frees it.
	 */
	captureState(): InklingStateSnapshot {
		this.assertIdle();
		this.stateSnapshots ??= new InklingStateSnapshots(this.device, "InklingRealEngine");
		return this.stateSnapshots.capture(this.position, this.stateSources());
	}

	/** Resume at a snapshot taken by `captureState`; later snapshots become invalid. */
	restoreState(snapshot: InklingStateSnapshot): void {
		this.assertIdle();
		if (!this.stateSnapshots) throw new Error("InklingRealEngine: snapshot was not captured by this engine");
		this.position = this.stateSnapshots.restore(snapshot);
	}

	/** Monotonic prefix-intactness cursor for fail-closed incremental KV delta export. */
	getPrefixMark(): InklingStatePrefixMark | undefined {
		return this.stateSnapshots?.getPrefixMark();
	}

	/** True iff no reset, import, or rewind below `position` has occurred since `mark`. */
	isPrefixIntact(mark: InklingStatePrefixMark, position: number): boolean {
		return this.stateSnapshots?.isPrefixIntact(mark, position) ?? false;
	}

	private exportGlobalsMeta(position: number) {
		const blocked = this.kvFormat === "kv35_hadamard";
		const slotDivisor = blocked
			? Math.ceil(this.allocatedGlobalPositions / 8) * 8
			: this.allocatedGlobalPositions;
		return this.globalKvBuffers().map((buffer) => {
			if (slotDivisor <= 0 || buffer.size % slotDivisor !== 0) {
				throw new RangeError(`InklingRealEngine: KV buffer of ${buffer.size} bytes is not ${slotDivisor} equal slots`);
			}
			return {
				buffer,
				bytes: kvPrefixBytes(buffer, this.allocatedGlobalPositions, position, blocked),
				strideBytes: buffer.size / slotDivisor,
			};
		});
	}

	private async withStableGlobalKv<T>(run: (checkEpoch: () => void) => Promise<T>): Promise<T> {
		for (let attempt = 0; ; attempt++) {
			while (this.globalGrowth) await this.globalGrowth.catch(() => {});
			this.assertAlive();
			const epoch = this.globalGrowthEpoch;
			try {
				return await run(() => {
					if (this.globalGrowthEpoch !== epoch) throw new GlobalKvGrewDuringExport();
				});
			} catch (err) {
				if (err instanceof GlobalKvGrewDuringExport && attempt < 4) continue;
				throw err;
			}
		}
	}

	/**
	 * Copy a valid snapshot's decode state to the CPU for persistence: the global-KV prefix for positions below it
	 * (read from the live caches, unchanged while the snapshot is valid) plus its sliding rings and conv states.
	 */
	async exportState(snapshot: InklingStateSnapshot, maxStateBytes = Number.POSITIVE_INFINITY): Promise<InklingExportedState> {
		return this.withStableGlobalKv((checkEpoch) => {
			if (!this.stateSnapshots) throw new Error("InklingRealEngine: snapshot was not captured by this engine");
			const globals = this.exportGlobalsMeta(snapshot.position);
			if (snapshot.bytes + globals.reduce((sum, range) => sum + range.bytes, 0) > maxStateBytes) {
				throw new RangeError("InklingRealEngine: checkpoint exceeds the export byte budget");
			}
			return this.stateSnapshots.exportSnapshot(snapshot, this.stateLayout(), globals, checkEpoch);
		});
	}

	/**
	 * Copy only newly grown global-KV ranges `[startPosition .. snapshot.position)` plus the sliding/conv snapshot
	 * to the CPU for incremental v3 persistence.
	 */
	async exportStateDelta(
		snapshot: InklingStateSnapshot,
		startPosition: number,
		maxStateBytes = Number.POSITIVE_INFINITY,
	): Promise<InklingDeltaExportedState> {
		return this.withStableGlobalKv((checkEpoch) => {
			if (!this.stateSnapshots) throw new Error("InklingRealEngine: snapshot was not captured by this engine");
			if (!Number.isSafeInteger(startPosition) || startPosition < 0 || startPosition > snapshot.position || startPosition % 8 !== 0) {
				throw new RangeError(`InklingRealEngine: invalid delta startPosition ${startPosition}`);
			}
			const meta = this.exportGlobalsMeta(snapshot.position);
			const fullTotal = snapshot.bytes + meta.reduce((sum, range) => sum + range.bytes, 0);
			if (fullTotal > maxStateBytes) {
				throw new RangeError("InklingRealEngine: checkpoint exceeds the export byte budget");
			}
			const globals = meta.map((g) => {
				const offset = startPosition * g.strideBytes;
				return {
					buffer: g.buffer,
					offset,
					bytes: g.bytes - offset,
					fullBytes: g.bytes,
					strideBytes: g.strideBytes,
				};
			});
			return this.stateSnapshots.exportSnapshotRange(snapshot, this.stateLayout(), globals, startPosition, checkEpoch);
		});
	}

	/** Bytes `exportState` returns for a snapshot at `position`, without reading anything back. */
	exportBytes(position: number): number {
		const blocked = this.kvFormat === "kv35_hadamard";
		let bytes = 0;
		for (const step of this.schedule) {
			if (step.isSliding) continue;
			const vc = this.visitCaches[step.cacheIdx]!;
			bytes += kvPrefixBytes(vc.slotA, vc.slots, position, blocked);
			bytes += kvPrefixBytes(vc.slotB, vc.slots, position, blocked);
		}
		for (const buffer of this.stateSources()) bytes += buffer.size;
		return bytes;
	}

	/** Load a state from `exportState` (same layout, enough positions); snapshots above `preserveSnapshotsThrough` become invalid. */
	async importState(
		state: InklingExportedState,
		_prefixTokens?: readonly number[],
		preserveSnapshotsThrough?: number,
	): Promise<void> {
		await this.runExclusive(async () => {
			if (!Number.isSafeInteger(state.position) || state.position < 0 || state.position > this.maxGlobalPositions) {
				throw new RangeError(`InklingRealEngine: exported position ${state.position} exceeds maxGlobalPositions`);
			}
			if (state.position > this.allocatedGlobalPositions) await this.ensureGlobalPositions(state.position);
			this.stateSnapshots ??= new InklingStateSnapshots(this.device, "InklingRealEngine");
			await this.stateSnapshots.importStateChecked(state, this.stateLayout(), this.globalKvBuffers(), this.stateSources(), {
				slots: this.allocatedGlobalPositions,
				blockedBy8: this.kvFormat === "kv35_hadamard",
			}, () => this.clearState(), (position) => {
				this.position = position;
			}, preserveSnapshotsThrough);
		});
	}

	/** Stream a verified v3 state directly into GPU buffers in bounded batches without buffering the whole state in JS RAM. */
	async importStateStream(
		header: InklingStateImportHeader,
		stream: (writer: InklingStateStreamWriter) => Promise<void>,
		_prefixTokens?: readonly number[],
		preserveSnapshotsThrough?: number,
	): Promise<void> {
		await this.runExclusive(async () => {
			if (!Number.isSafeInteger(header.position) || header.position < 0 || header.position > this.maxGlobalPositions) {
				throw new RangeError(`InklingRealEngine: exported position ${header.position} exceeds maxGlobalPositions`);
			}
			if (header.position > this.allocatedGlobalPositions) await this.ensureGlobalPositions(header.position);
			this.stateSnapshots ??= new InklingStateSnapshots(this.device, "InklingRealEngine");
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
				() => this.clearState(),
				(position) => {
					this.position = position;
				},
				preserveSnapshotsThrough,
			);
		});
	}

	/** Buffers `captureState` copies: sliding-window KV rings and every visit's four short-conv states. */
	private stateSources(): GPUBuffer[] {
		const sources: GPUBuffer[] = [];
		for (const step of this.schedule) {
			const vc = this.visitCaches[step.cacheIdx]!;
			if (step.isSliding) sources.push(vc.slotA, vc.slotB);
			sources.push(vc.kConvState, vc.vConvState, vc.attnConvState, vc.mlpConvState);
		}
		return sources;
	}

	private globalKvBuffers(): GPUBuffer[] {
		const out: GPUBuffer[] = [];
		for (const step of this.schedule) {
			const vc = this.visitCaches[step.cacheIdx]!;
			if (!step.isSliding) out.push(vc.slotA, vc.slotB);
		}
		return out;
	}

	/** Exported states import only into an engine with the same KV format and per-visit cache geometry. */
	private stateLayout(): string {
		const blocked = this.kvFormat === "kv35_hadamard";
		const visits = this.schedule.map((step) => {
			const vc = this.visitCaches[step.cacheIdx]!;
			const padded = blocked ? Math.ceil(vc.slots / 8) * 8 : vc.slots;
			return step.isSliding ? `s${vc.slotA.size}/${vc.slotB.size}` : `g${vc.slotA.size / padded}/${vc.slotB.size / padded}`;
		});
		return `real:${this.kvFormat}:${visits.join(",")}`;
	}

	private clearState(): void {
		this.position = 0;
		this.kvResetCount++;
		this.stateSnapshots?.invalidateAll();
		const enc = this.device.createCommandEncoder();
		for (const vc of this.visitCaches) {
			enc.clearBuffer(vc.slotA);
			enc.clearBuffer(vc.slotB);
			enc.clearBuffer(vc.kConvState);
			enc.clearBuffer(vc.vConvState);
			enc.clearBuffer(vc.attnConvState);
			enc.clearBuffer(vc.mlpConvState);
			vc.resetClears++;
		}
		this.device.queue.submit([enc.finish()]);
	}

	/**
	 * Sample each next token instead of taking the argmax, until reset to `null`. The noise depends only on
	 * (seed, predicted position, token), the same rule as the M5 engine. `null` runs exactly the greedy kernels.
	 * The first sampled call compiles the sampled kernel and rejects if it fails, leaving the engine greedy.
	 */
	async setSampling(s: InklingSampling | null): Promise<void> {
		this.assertAlive();
		if (s && !(s.temperature > 0 && Number.isFinite(s.temperature))) throw new RangeError(`temperature (${s.temperature}) must be finite and > 0`);
		this.sampling = null;
		if (s && !this.sampledPass1) {
			const pipe = await compileSampledPipeline(this.device, "inkling_argmax_pass1_sampled", sampledRealArgmaxPass1WGSL(ARGMAX_PASS1_WGSL));
			this.assertAlive();
			if (!this.sampledPass1) {
				const params = this.device.createBuffer({ size: SAMPLE_PARAMS_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
				this.ownedBuffers.push(params);
				this.sampledPass1 = { pipe, params };
			}
		}
		this.sampling = s ? { temperature: s.temperature, seed: s.seed >>> 0 } : null;
	}

	/**
	 * Execute ONE complete 48-visit published Inkling 2 Mini forward step in a single GPU submission.
	 * Reads back only 4 bytes (nextToken) unless `readLogits` or `captureTaps` are requested.
	 */
	async forwardToken(tokenId: number, opts: InklingStepOptions = {}): Promise<InklingGpuStepResult> {
		return this.runExclusive(() => this.runToken(tokenId, opts));
	}

	/** Append prompt tokens, projecting logits and reading back only the last token's prediction. */
	async prefill(promptTokens: readonly number[], opts: InklingStepOptions = {}): Promise<InklingGpuStepResult> {
		return this.runExclusive(() => this.runPrefill([...promptTokens], opts));
	}

	/**
	 * Append prompt tokens and greedily generate. The last returned token has not been fed into the cache.
	 * `pipelined`: keep two decode steps in flight, feeding each step's argmax to the next step on the GPU, so the
	 * readback and GPU-process latency of step N overlaps step N+1. Tokens are identical; if EOS arrives, the step
	 * already in flight still runs, so the cache then holds one more position (reported as extraStepsAfterStop).
	 */
	async generate(
		promptTokens: readonly number[],
		opts: { maxNewTokens: number; eosTokenId?: number | null; pipelined?: boolean },
	): Promise<InklingGenerationResult> {
		return this.runExclusive(async () => {
			const tokens = [...promptTokens];
			const { maxNewTokens } = opts;
			const eos = opts.eosTokenId === undefined ? this.config.eosTokenId : opts.eosTokenId;
			if (!Number.isSafeInteger(maxNewTokens) || maxNewTokens < 1) {
				throw new RangeError("maxNewTokens must be a positive safe integer");
			}
			if (eos !== null && (!Number.isInteger(eos) || eos < 0 || eos >= this.config.unpaddedVocabSize)) {
				throw new RangeError("eosTokenId is outside the unpadded vocabulary");
			}
			this.assertCapacity(tokens.length + maxNewTokens - 1);
			const start = performance.now();
			const { nextToken: first } = await this.runPrefill(tokens, {});
			const decodeStart = performance.now();
			const tokenIds = [first];
			let decodeGpuMs: number | null = this.hasTimestampQuery && this.timeTokens ? 0 : null;
			let extraStepsAfterStop = 0;
			// Step k consumes token k and produces token k+1; maxNewTokens - 1 steps are needed after prefill.
			if (first !== eos && maxNewTokens > 1) {
				const stream = await this.runDecode(first, {
					maxNewTokens: maxNewTokens - 1,
					stops: new Set(eos === null ? [] : [eos]),
					pipelined: opts.pipelined === true,
				});
				for (let i = 0; i < stream.tokenIds.length; i++) tokenIds.push(stream.tokenIds[i]!);
				decodeGpuMs = stream.gpuMs;
				extraStepsAfterStop = stream.fedTokenIds.length - stream.tokenIds.length;
			}
			const decoded = tokenIds.length - 1;
			const decodeWallMs = decoded ? performance.now() - decodeStart : 0;
			return {
				tokenIds, ttftMs: decodeStart - start, decodeWallMs, decodeGpuMs,
				decodeTokensPerSecond: decodeWallMs > 0 ? 1000 * decoded / decodeWallMs : null,
				stopReason: tokenIds[tokenIds.length - 1] === eos ? "eos" : "length",
				extraStepsAfterStop,
			};
		});
	}

	/**
	 * Greedily decode from the current cache, starting at `anchorToken`: the newest token, not yet fed into the cache
	 * (for example the `nextToken` of `prefill`). Every step feeds one token and emits the next, and `onToken` sees each
	 * emitted token as soon as it is read back. Pipelined (the default) keeps two steps in flight with GPU token
	 * feedback, as `generate` does; the tokens are identical either way. A stop after a token (stop id, `onToken`
	 * returning false, `signal` aborted, or `maxNewTokens`) cannot cancel the step already in flight, so the cache may
	 * then also hold the last emitted token: `fedTokenIds` lists exactly what was appended to the cache, in order.
	 * `onToken` runs while the engine is busy, so it must not call engine methods. If decoding throws, `reset()` first.
	 */
	async decodeStream(anchorToken: number, opts: InklingDecodeStreamOptions): Promise<InklingDecodeStreamResult> {
		return this.runExclusive(async () => {
			const { maxNewTokens } = opts;
			this.assertToken(anchorToken);
			if (!Number.isSafeInteger(maxNewTokens) || maxNewTokens < 1) {
				throw new RangeError("maxNewTokens must be a positive safe integer");
			}
			const eos = this.config.eosTokenId;
			const stopIds = opts.stopTokenIds ?? (eos === null ? [] : [eos]);
			for (const id of stopIds) {
				if (!Number.isInteger(id) || id < 0 || id >= this.config.unpaddedVocabSize) {
					throw new RangeError(`stop token ${id} is outside the unpadded vocabulary`);
				}
			}
			this.assertCapacity(maxNewTokens);
			return await this.runDecode(anchorToken, {
				maxNewTokens,
				stops: new Set(stopIds),
				pipelined: opts.pipelined !== false,
				signal: opts.signal,
				pacing: opts.pacing,
				onToken: opts.onToken,
			});
		});
	}

	/** Decode loop shared by `generate` and `decodeStream`; callers validate and hold the exclusive lock. */
	private async runDecode(
		anchor: number,
		o: {
			maxNewTokens: number;
			stops: ReadonlySet<number>;
			pipelined: boolean;
			signal?: AbortSignal;
			pacing?: InklingGpuPacing;
			onToken?: InklingDecodeStreamOptions["onToken"];
		},
	): Promise<InklingDecodeStreamResult> {
		const start = performance.now();
		const tokenIds: number[] = [];
		const fedTokenIds: number[] = [];
		let gpuMs: number | null = this.hasTimestampQuery && this.timeTokens ? 0 : null;
		let stopReason: InklingDecodeStreamResult["stopReason"] = "length";
		let predicted: number | null = null;
		const finish = (): InklingDecodeStreamResult => {
			const wallMs = performance.now() - start;
			return {
				tokenIds, fedTokenIds, stopReason, wallMs, gpuMs,
				nextAnchor: predicted ?? (tokenIds.length ? tokenIds[tokenIds.length - 1]! : anchor),
				tokensPerSecond: tokenIds.length && wallMs > 0 ? 1000 * tokenIds.length / wallMs : null,
			};
		};
		if (o.signal?.aborted) {
			stopReason = "aborted";
			return finish();
		}
		// Records one emitted token; true when decoding stops after it.
		const accept = (step: InklingGpuStepResult): boolean => {
			if (gpuMs !== null && step.gpuMs !== null) gpuMs += step.gpuMs;
			if (o.signal?.aborted) {
				stopReason = "aborted";
				return true;
			}
			const token = step.nextToken;
			tokenIds.push(token);
			const keepGoing = o.onToken?.(token, tokenIds.length - 1) !== false;
			if (o.stops.has(token)) stopReason = "stop";
			else if (!keepGoing) stopReason = "callback";
			else if (o.signal?.aborted) stopReason = "aborted";
			else return tokenIds.length >= o.maxNewTokens;
			return true;
		};
		const pacing = o.pacing;
		const burstTokens =
			pacing && pacing.decodeBurstTokens > 0 && pacing.decodeBurstGapMs > 0
				? Math.floor(pacing.decodeBurstTokens)
				: 0;
		const burstGapMs = burstTokens > 0 ? pacing!.decodeBurstGapMs : 0;
		const paceSleep = pacing?.sleep ?? sleepAbortable;
		const waitBurstCooldown = async (): Promise<boolean> => {
			try {
				await paceSleep(burstGapMs, o.signal);
			} catch (err) {
				if (o.signal?.aborted) {
					stopReason = "aborted";
					return false;
				}
				throw err;
			}
			if (o.signal?.aborted) {
				stopReason = "aborted";
				return false;
			}
			return true;
		};
		const canPipelineBounded = (): boolean =>
			this.hasBoundedExperts &&
			this.boundedIndirectGate &&
			!this.hasColdProgressiveExperts &&
			this.q3Kernel === "stream" &&
			this.ensureExpertGatePair() !== null;
		if (
			!o.pipelined ||
			(this.embedPlacement === "cpu" && !this.usesGpuQ4Embed) ||
			this.hasColdProgressiveExperts ||
			(this.hasBoundedExperts && !canPipelineBounded())
		) {
			let token = anchor;
			let burstCount = 0;
			for (;;) {
				if (this.position === this.allocatedGlobalPositions) {
					await this.ensureGlobalPositions(this.position + 1);
					if (o.signal?.aborted) {
						stopReason = "aborted";
						return finish();
					}
				}
				const step = await this.runToken(
					token,
					(this.hasBoundedExperts || this.hasColdProgressiveExperts || this.pagedCpuEmbed) && o.signal ? { signal: o.signal } : {},
				);
				fedTokenIds.push(token);
				predicted = step.nextToken;
				if (accept(step)) return finish();
				token = step.nextToken;
				if (burstTokens > 0 && ++burstCount >= burstTokens) {
					burstCount = 0;
					if (!(await waitBurstCooldown())) return finish();
				}
			}
		}
		if (this.hasBoundedExperts) {
			// Track 6v: 2-deep pipelined GPU-gated bounded decode. Keeps two gated tokens in flight on
			// ping-pong gates sharing `slotMapBuf`. If Token N halts on a miss, Token N+1's chained init
			// carries over the halt (`GateState[0] = 2`) and executes 0 workgroups (0 KV/conv/state mutation).
			const [gate0, gate1] = this.ensureExpertGatePair()!;
			const bounded = this.boundedExperts!;
			type PendingGated = {
				readonly tokenId: number;
				readonly feedback: boolean;
				readonly pos: number;
				readonly wallStart: number;
				readonly gate: BoundedIndirectGate;
				readonly status: Promise<{ status: BoundedGateReadback } | { error: unknown }>;
			};
			const submitGated = (
				tokenId: number | null,
				gate: BoundedIndirectGate,
				chainFrom: BoundedIndirectGate | null,
			): PendingGated => {
				const feedback = tokenId === null;
				const attempt: GatedPipelineAttempt = { gate, chainFrom };
				const runPromise = this.runToken(feedback ? 0 : tokenId, {}, false, feedback, null, attempt);
				if (!attempt.submitted) {
					return {
						tokenId: feedback ? 0 : tokenId,
						feedback,
						pos: this.position,
						wallStart: performance.now(),
						gate,
						status: runPromise.then(
							() => ({ error: new Error("Pipelined bounded gate attempt did not submit") }),
							(error: unknown) => ({ error }),
						),
					};
				}
				void runPromise.catch(() => {});
				const sub = attempt.submitted;
				return {
					tokenId: feedback ? 0 : tokenId,
					feedback,
					pos: sub.pos,
					wallStart: sub.wallStart,
					gate: sub.gate,
					status: sub.statusPromise.then(
						(status) => ({ status }),
						(error: unknown) => ({ error }),
					),
				};
			};
			const replayHits = (status: BoundedGateReadback) => {
				for (const hit of status.hits) {
					bounded.recordGpuDecodeHits(this.schedule[hit.visitIdx]!.layerIdx, hit.expertIds);
				}
			};
			const finishHalted = async (
				pending: PendingGated,
				status: BoundedGateReadback,
				waitStart: number,
				drainAfterAbort = false,
			): Promise<InklingGpuStepResult> => {
				const signal = drainAfterAbort ? undefined : o.signal;
				bounded.recordReadback(performance.now() - waitStart);
				const mapped = await bounded.ensureAndMapDecode(status.missLayer, status.missExperts, { signal });
				this.device.queue.writeBuffer(this.routerIdsBuf, 0, mapped as Uint32Array<ArrayBuffer>);
				return (await this.runToken(
					pending.tokenId,
					signal ? { signal } : {},
					false,
					pending.feedback,
					{ visit: status.missVisit, wallStart: pending.wallStart },
				))!;
			};

			if (this.position === this.allocatedGlobalPositions) {
				await this.ensureGlobalPositions(this.position + 1);
				if (o.signal?.aborted) {
					stopReason = "aborted";
					return finish();
				}
			}
			let inflight: PendingGated | undefined = submitGated(anchor, gate0, null);
			let fedAnchor = anchor;
			let scheduled = 1;
			let burstCount = 0;

			while (inflight) {
				const atBurstEnd = burstTokens > 0 && burstCount + 1 >= burstTokens;
				const otherGate: BoundedIndirectGate = inflight.gate === gate0 ? gate1 : gate0;
				const following: PendingGated | undefined =
					!atBurstEnd &&
					canPipelineBounded() &&
					scheduled < o.maxNewTokens &&
					!o.signal?.aborted &&
					this.position < this.allocatedGlobalPositions
						? submitGated(null, otherGate, inflight.gate)
						: undefined;
				if (following) scheduled++;

				const waitStart = performance.now();
				const settled = await inflight.status;
				if ("error" in settled) {
					await following?.status;
					throw settled.error;
				}
				const st = settled.status;
				replayHits(st);

				let step: InklingGpuStepResult;
				let cancelledFollowing = false;
				if (!st.halted) {
					step = {
						tokenId: inflight.feedback ? -1 : inflight.tokenId,
						nextToken: st.extraToken,
						gpuMs: null,
						wallMs: performance.now() - inflight.wallStart,
						logits: null,
						taps: new Map(),
					};
				} else {
					if (following) {
						const fRes = await following.status;
						if ("error" in fRes) throw fRes.error;
						if (!fRes.status.carriedOver) {
							throw new Error("BoundedIndirectGate pipeline invariant violated: successor did not carry over halt");
						}
						scheduled--;
						cancelledFollowing = true;
					}
					this.position = inflight.pos;
					step = await finishHalted(inflight, st, waitStart);
				}

				fedTokenIds.push(fedAnchor);
				const nextToken = step.nextToken;
				predicted = nextToken;
				const liveFollowing: PendingGated | undefined = cancelledFollowing ? undefined : following;

				let stop: boolean;
				try {
					stop = accept(step);
				} catch (error) {
					await liveFollowing?.status;
					throw error;
				}
				if (stop) {
					if (liveFollowing) {
						const fWait = performance.now();
						const fRes = await liveFollowing.status;
						if ("error" in fRes) throw fRes.error;
						replayHits(fRes.status);
						let extraNext: number;
						if (!fRes.status.halted) {
							extraNext = fRes.status.extraToken;
						} else {
							this.position = liveFollowing.pos;
							const resumed = await finishHalted(liveFollowing, fRes.status, fWait, o.signal?.aborted ?? false);
							extraNext = resumed.nextToken;
						}
						fedTokenIds.push(nextToken);
						predicted = extraNext;
					}
					return finish();
				}

				if (!liveFollowing && scheduled < o.maxNewTokens && !o.signal?.aborted) {
					if (atBurstEnd) {
						burstCount = 0;
						if (!(await waitBurstCooldown())) return finish();
					} else {
						burstCount++;
					}
					if (this.position === this.allocatedGlobalPositions) {
						await this.ensureGlobalPositions(this.position + 1);
						if (o.signal?.aborted) {
							stopReason = "aborted";
							return finish();
						}
					}
					if (!canPipelineBounded()) {
						let token = nextToken;
						for (;;) {
							if (this.position === this.allocatedGlobalPositions) {
								await this.ensureGlobalPositions(this.position + 1);
								if (o.signal?.aborted) {
									stopReason = "aborted";
									return finish();
								}
							}
							const serialStep = await this.runToken(token, o.signal ? { signal: o.signal } : {});
							fedTokenIds.push(token);
							predicted = serialStep.nextToken;
							if (accept(serialStep)) return finish();
							token = serialStep.nextToken;
							if (burstTokens > 0 && ++burstCount >= burstTokens) {
								burstCount = 0;
								if (!(await waitBurstCooldown())) return finish();
							}
						}
					}
					inflight = submitGated(nextToken, gate0, null);
					fedAnchor = nextToken;
					scheduled++;
				} else {
					burstCount = atBurstEnd ? 0 : burstCount + 1;
					inflight = liveFollowing;
					fedAnchor = nextToken;
				}
			}
			return finish();
		}
		const submit = (tokenId: number | null) => {
			const before = this.position;
			const pending = tokenId === null ? this.runToken(0, {}, false, true) : this.runToken(tokenId, {});
			return {
				submitted: this.position > before,
				result: pending.then((step) => ({ step }), (error: unknown) => ({ error })),
			};
		};
		if (this.position === this.allocatedGlobalPositions) {
			await this.ensureGlobalPositions(this.position + 1);
			if (o.signal?.aborted) {
				stopReason = "aborted";
				return finish();
			}
		}
		let inflight: ReturnType<typeof submit> | undefined = submit(anchor);
		let fedAnchor = anchor;
		let scheduled = 1;
		let burstCount = 0;
		while (inflight) {
			// At a battery-pacing burst boundary, omit the pipelined successor so the GPU queue drains cleanly before sleeping.
			const atBurstEnd = burstTokens > 0 && burstCount + 1 >= burstTokens;
			// Queue a successor only after the current step has submitted its argmax write.
			const following: ReturnType<typeof submit> | undefined = !atBurstEnd && inflight.submitted && scheduled < o.maxNewTokens && !o.signal?.aborted && this.position < this.allocatedGlobalPositions
				? submit(null) : undefined;
			if (following) scheduled++;
			const result = await inflight.result;
			if ("error" in result) {
				await following?.result;
				throw result.error;
			}
			// Step i consumed the anchor (i = 0) or, through GPU feedback, the token emitted by step i - 1.
			fedTokenIds.push(fedAnchor);
			const nextToken = result.step.nextToken;
			predicted = nextToken;
			let stop: boolean;
			try {
				stop = accept(result.step);
			} catch (error) {
				await following?.result;
				throw error;
			}
			if (stop) {
				if (following) {
					const extra = await following.result;
					if ("error" in extra) throw extra.error;
					fedTokenIds.push(nextToken);
					predicted = extra.step.nextToken;
				}
				return finish();
			}
			if (!following && inflight.submitted && scheduled < o.maxNewTokens && (atBurstEnd || this.position === this.allocatedGlobalPositions)) {
				if (atBurstEnd) {
					burstCount = 0;
					if (!(await waitBurstCooldown())) return finish();
				} else {
					burstCount++;
				}
				if (this.position === this.allocatedGlobalPositions) {
					await this.ensureGlobalPositions(this.position + 1);
					if (o.signal?.aborted) {
						stopReason = "aborted";
						return finish();
					}
				}
				inflight = submit(nextToken);
				fedAnchor = nextToken;
				scheduled++;
			} else {
				burstCount = atBurstEnd ? 0 : burstCount + 1;
				inflight = following;
				fedAnchor = nextToken;
			}
		}
		return finish();
	}

	private async runPrefill(tokens: readonly number[], opts: InklingStepOptions): Promise<InklingGpuStepResult> {
		if (!tokens.length) throw new RangeError("promptTokens must be non-empty");
		this.assertCapacity(tokens.length);
		for (const token of tokens) this.assertToken(token);
		const start = performance.now();
		opts.signal?.throwIfAborted();
		if (this.position + tokens.length > this.allocatedGlobalPositions) {
			await this.ensureGlobalPositions(this.position + tokens.length);
		}
		if (
			this.hasColdProgressiveExperts &&
			!this.progressiveOpfsQuotaFull &&
			tokens.length >= this.progressiveBulkHydrateMinTokens
		) {
			try {
				await this.progressiveExperts!.hydrateAll({ signal: opts.signal });
			} catch (error) {
				opts.signal?.throwIfAborted();
				if ((error as { name?: unknown } | null)?.name !== "QuotaExceededError") throw error;
				this.progressiveOpfsQuotaFull = true;
			}
		}
		if (
			this.pagedCpuEmbed &&
			!this.pagedCpuEmbed.hasAllRows(tokens) &&
			this.pagedCpuEmbed.fitsDistinctInCapacity(tokens)
		) {
			await this.pagedCpuEmbed.ensureRows(tokens, opts.signal);
		}
		// Prompt tokens before the last read nothing back, so their submissions queue back to back: queue order keeps
		// each step's parameter writes after the previous step's commands. Waiting for the GPU every
		// PREFILL_SUBMITS_IN_FLIGHT tokens keeps encoding a bounded distance ahead of it.
		let drainedPosition = this.position;
		let i = 0;
		const prefixCount = tokens.length - 1;
		const prefillPacing = opts.pacing;
		const prefillGapMs = prefillPacing && prefillPacing.prefillChunkGapMs > 0 ? prefillPacing.prefillChunkGapMs : 0;
		const prefillSleep = prefillPacing?.sleep ?? sleepAbortable;
		const requestedPrefillCap =
			prefillPacing?.maxPrefillChunkTokens && prefillPacing.maxPrefillChunkTokens > 0
				? Math.min(REAL_PREFILL_MAX_CHUNK, Math.floor(prefillPacing.maxPrefillChunkTokens), prefixCount)
				: Math.min(REAL_PREFILL_MAX_CHUNK, prefixCount);
		try {
			if (this.useBatchedPrefill && prefixCount >= REAL_PREFILL_MIN_CHUNK && !opts.profileStages) {
				const host = this.buildBatchedPrefillHost();
				const capT = host ? InklingRealBatchedPrefill.chooseCapT(host, requestedPrefillCap) : 0;
				if (host && capT >= REAL_PREFILL_MIN_CHUNK) {
					this.batchedPrefill ??= new InklingRealBatchedPrefill(host);
					const superT = this.hasBoundedExperts
						? InklingRealBatchedPrefill.chooseBoundedSuperBatchT(
								host,
								capT,
								prefixCount,
								this.boundedPrefillSuperBatchTokens,
							)
						: 0;
					const superPlan = superT > capT ? InklingRealBatchedPrefill.planBoundedPhases(host) : null;
					const arena = this.batchedPrefill.allocateArena(
						host,
						capT,
						superPlan ? { capSuperT: superT, maxSuperBlocks: superPlan.maxSuperBlocks } : undefined,
					);
					let chunksInFlight = 0;
					try {
						if (superPlan && superT > capT) {
							while (prefixCount - i >= REAL_PREFILL_MIN_CHUNK) {
								opts.signal?.throwIfAborted();
								const superChunks: BoundedSuperBatchChunk[] = [];
								let superLen = 0;
								while (prefixCount - (i + superLen) >= REAL_PREFILL_MIN_CHUNK && superLen < superT) {
									const nextLen = Math.min(capT, prefixCount - (i + superLen));
									if (superLen + nextLen > superT) break;
									superChunks.push({
										tokens: tokens.slice(i + superLen, i + superLen + nextLen),
										basePos: this.position + superLen,
									});
									superLen += nextLen;
								}
								if (superChunks.length > 1) {
									await this.batchedPrefill.encodeAndSubmitSuperBatchBounded(host, arena, superChunks, {
										signal: opts.signal,
										prefillGapMs,
										sleep: prefillSleep,
									});
									this.position += superLen;
									drainedPosition = this.position;
									i += superLen;
									if (prefillGapMs > 0 && prefixCount - i >= REAL_PREFILL_MIN_CHUNK) {
										await prefillSleep(prefillGapMs, opts.signal);
									}
								} else {
									const chunk = superChunks[0]!;
									await this.batchedPrefill.encodeAndSubmitChunkBounded(
										host,
										arena,
										chunk.tokens,
										chunk.basePos,
										{ signal: opts.signal },
									);
									this.position += chunk.tokens.length;
									i += chunk.tokens.length;
									await this.device.queue.onSubmittedWorkDone();
									drainedPosition = this.position;
									this.batchedPrefill.destroyEphemeral(arena);
									if (prefillGapMs > 0 && prefixCount - i >= REAL_PREFILL_MIN_CHUNK) {
										await prefillSleep(prefillGapMs, opts.signal);
									}
								}
							}
						} else {
							while (prefixCount - i >= REAL_PREFILL_MIN_CHUNK) {
								opts.signal?.throwIfAborted();
								const chunkLen = Math.min(capT, prefixCount - i);
								const chunkSlice = tokens.slice(i, i + chunkLen);
								const needsPagedEmbed =
									this.pagedCpuEmbed !== null && !this.pagedCpuEmbed.hasAllRows(chunkSlice);
								const needsDemand =
									this.hasBoundedExperts || this.hasColdProgressiveExperts || needsPagedEmbed;
								const maxInFlight = needsDemand || prefillGapMs > 0 || capT >= 128 ? 1 : 2;
								if (needsDemand) {
									if (chunksInFlight > 0) {
										await this.device.queue.onSubmittedWorkDone();
										drainedPosition = this.position;
										this.batchedPrefill.destroyEphemeral(arena);
										chunksInFlight = 0;
									}
									await this.batchedPrefill.encodeAndSubmitChunkDemand(
										host,
										arena,
										chunkSlice,
										this.position,
										{ signal: opts.signal },
									);
								} else {
									this.batchedPrefill.encodeAndSubmitChunk(host, arena, chunkSlice, this.position);
								}
								this.position += chunkLen;
								i += chunkLen;
								chunksInFlight++;
								if (chunksInFlight >= maxInFlight || prefixCount - i < REAL_PREFILL_MIN_CHUNK) {
									await this.device.queue.onSubmittedWorkDone();
									drainedPosition = this.position;
									this.batchedPrefill.destroyEphemeral(arena);
									chunksInFlight = 0;
									if (prefillGapMs > 0 && prefixCount - i >= REAL_PREFILL_MIN_CHUNK) {
										await prefillSleep(prefillGapMs, opts.signal);
									}
								}
							}
						}
					} finally {
						if (this.position > drainedPosition) {
							await this.device.queue.onSubmittedWorkDone().catch(() => {});
							drainedPosition = this.position;
						}
						this.batchedPrefill.destroyArena(arena);
					}
				}
			}
			for (; i < prefixCount; i++) {
				opts.signal?.throwIfAborted();
				await this.runToken(tokens[i]!, opts.signal ? { signal: opts.signal } : {}, true);
				if (this.hasBoundedExperts || (i + 1) % PREFILL_SUBMITS_IN_FLIGHT === 0) {
					await this.device.queue.onSubmittedWorkDone();
					drainedPosition = this.position;
					if (prefillGapMs > 0 && i + 1 < prefixCount) {
						await prefillSleep(prefillGapMs, opts.signal);
					}
				}
			}
			opts.signal?.throwIfAborted();
			const last = await this.runToken(tokens[tokens.length - 1]!, opts);
			return { ...last, wallMs: performance.now() - start };
		} catch (error) {
			if (this.position > drainedPosition) {
				// Keep the sequence locked until submitted prompt work has settled, even if encoding fails.
				await this.device.queue.onSubmittedWorkDone().catch(() => {});
			}
			throw error;
		}
	}

	private buildBatchedPrefillHost(): InklingRealPrefillHost | null {
		if (
			(this.denseFormat !== "q3a" && this.denseFormat !== "q4") ||
			this.kvFormat !== "kv35_hadamard" ||
			!this.fusedAttnProjection ||
			(this.usesGpuQ4Embed && !this.q4Embed)
		) {
			return null;
		}
		const fused = this.fusedAttnProjection;
		const host: InklingRealPrefillHost = {
			device: this.device,
			denseFormat: this.denseFormat,
			config: this.config,
			schedule: this.schedule,
			layers: this.layers,
			visitCaches: this.visitCaches,
			fusedAttnStarts: fused.starts,
			fusedAttnWeightsOf: (layer) => fused.weightsByLayer.get(layer as GpuLayerResources),
			quantizedWeightsOf: (source) => this.quantizedProjections.get(source)?.weights,
			embedNormBf16: this.embedNormBf16,
			embedWeight: this.embedWeight,
			q4Embed: this.q4Embed,
			cpuEmbedUploader: this.cpuEmbedUploader,
			pagedCpuEmbed: this.pagedCpuEmbed,
			messageQueriesBuf: this.messageQueriesBuf,
			bf16RoundMsgGate: this.messageGateDownPolicy === "stored_bf16",
			useSubgroups: this.prefillUseSubgroups,
			kv35UseSubgroups: this.kv35SubgroupsActive,
			maxBlocks: this.maxAttnResBlocks,
			boundedExperts: this.boundedExperts,
			progressiveExperts: this.progressiveExperts,
		};
		return InklingRealBatchedPrefill.isEligible(host) ? host : null;
	}

	private runToken(tokenId: number, opts: InklingStepOptions): Promise<InklingGpuStepResult>;
	private runToken(tokenId: number, opts: InklingStepOptions, skipHead: true): Promise<null>;
	private runToken(tokenId: number, opts: InklingStepOptions, skipHead: false, feedback: true): Promise<InklingGpuStepResult>;
	private runToken(
		tokenId: number,
		opts: InklingStepOptions,
		skipHead: boolean,
		feedback: boolean,
		resume: GateResume,
	): Promise<InklingGpuStepResult | null>;
	private runToken(
		tokenId: number,
		opts: InklingStepOptions,
		skipHead: false,
		feedback: boolean,
		resume: null,
		pipelinedGate: GatedPipelineAttempt,
	): Promise<null>;
	/**
	 * Encode and submit one decode step. Once capacity is available, everything up to queue.submit runs synchronously
	 * (no awaits), so a caller may start the next step before awaiting this one. A growth boundary first waits for the
	 * replacement caches to pass GPU error checks. With `feedback`, the input token is not written from the CPU:
	 * the command buffer first copies the previous step's GPU argmax into the embed parameters (queue order guarantees
	 * the previous step has finished writing it), so consecutive steps need no CPU round trip in between.
	 */
	private async runToken(
		tokenId: number,
		opts: InklingStepOptions,
		skipHead = false,
		feedback = false,
		resume: GateResume | null = null,
		pipelinedGate: GatedPipelineAttempt | null = null,
	): Promise<InklingGpuStepResult | null> {
		this.assertAlive();
		if (feedback && this.embedPlacement === "cpu" && !this.usesGpuQ4Embed) throw new Error("CPU embedding requires a CPU token ID; GPU feedback is unavailable");
		const cfg = this.config;
		const H = cfg.hiddenSize;
		const nQ = cfg.numAttentionHeads * cfg.headDim;
		const nKV = cfg.numKeyValueHeads * cfg.headDim;
		const nR = cfg.numAttentionHeads * cfg.dRel;
		const E = cfg.nRoutedExperts;
		const I = cfg.intermediateSize;
		const topK = cfg.numExpertsPerTok;
		const numLoop = cfg.loopEnd - cfg.loopStart;
		const R = cfg.gateRank;

		if (!feedback) this.assertToken(tokenId);
		this.assertCapacity(1);
		if (this.position + 1 > this.allocatedGlobalPositions) await this.ensureGlobalPositions(this.position + 1);
		if (this.pagedCpuEmbed && !resume && !feedback) {
			if (this.pagedCpuEmbed.hasRow(tokenId)) {
				this.pagedCpuEmbed.recordSyncHits(1);
			} else {
				await this.pagedCpuEmbed.ensureRows([tokenId], opts.signal);
			}
		}
		const pos = this.position;
		const seqLen = pos + 1;

		const attemptStart = performance.now();
		const wallStart = resume?.wallStart ?? attemptStart;

		// 1. Update dynamic per-step uniform buffers ONCE before command encoding (zero hazards!)
		// With feedback, only hiddenSize matters here; the token id is copied from argmaxTokenBuf on the GPU below.
		this.device.queue.writeBuffer(this.embedParamsBuf, 0, bf16EmbedParams(feedback ? 0 : tokenId, H));
		// This step's head picks the token at position pos + 1.
		const sampled = !skipHead && this.sampling ? this.sampledPass1! : null;
		if (sampled) this.device.queue.writeBuffer(sampled.params, 0, sampleParams(this.sampling!, pos + 1));
		for (const isSliding of [true, false]) {
			const uniforms = isSliding ? this.attnStepUniforms.sliding : this.attnStepUniforms.global;
			const ring = isSliding ? cfg.slidingWindowSize : 0;
			this.device.queue.writeBuffer(
				uniforms.prep,
				0,
				inklingPrepParams({
					numHeads: cfg.numAttentionHeads,
					kvHeads: cfg.numKeyValueHeads,
					position: pos,
					ring,
					logScaling: !isSliding,
					qkClip: cfg.qkL2ClipThreshold,
					relClip: cfg.relL2ClipThreshold,
					rmsEps: cfg.rmsNormEps,
					logAlpha: cfg.logScalingAlpha,
					logNFloor: cfg.logScalingNFloor,
				}),
			);
			this.device.queue.writeBuffer(
				uniforms.attn,
				0,
				inklingAttentionParams(
					{
						seqLen,
						window: isSliding ? cfg.slidingWindowSize : 0,
						ring,
						relExtent: isSliding ? cfg.slidingWindowSize : cfg.relExtent,
						useSink: true,
						useGate: true,
					},
					cfg.numKeyValueHeads,
					CHUNK,
				),
			);
		}

		const dynamicExperts = this.hasColdProgressiveExperts || this.hasBoundedExperts;
		// Track 6e/6v: gate capped layers on the GPU. K-step experts issue their own indirect dispatches, so they keep readbacks.
		const gate = pipelinedGate
			? pipelinedGate.gate
			: resume || (this.boundedIndirectGate && this.hasBoundedExperts && !this.hasColdProgressiveExperts && this.q3Kernel === "stream")
				? this.ensureExpertGate()
				: null;
		// A resumed attempt re-encodes the token but drops every dispatch up to the halted visit's experts, which already ran.
		let resumeSkipping = gate !== null && resume !== null;
		let gateBegun = false;
		let gatedPass: GPUComputePassEncoder | null = null;
		let indirectDispatches = 0;
		if (gate) {
			// Primary gate owns `slotMapBuf`; chained gates share it and see 0 writes on unchanged slot tables.
			this.syncDirtyGateSlots(this.expertGate!, this.boundedExperts!);
		}
		// Optional GPU timestamp query around the full 48-visit token pass
		let tsQuerySet: GPUQuerySet | null = null;
		let tsResolveBuf: GPUBuffer | null = null;
		let tsReadBuf: GPUBuffer | null = null;
		const profileStages = !skipHead && !dynamicExperts && this.hasTimestampQuery && opts.profileStages === true;
		const chunks = Math.floor(this.serialSubmitChunks);
		const splitEvery = !skipHead && !feedback && !profileStages && !dynamicExperts && chunks > 1 ? Math.ceil(this.schedule.length / Math.min(chunks, this.schedule.length)) : 0;
		let submits = 1;
		const stageOrder: InklingGpuStage[] = [];
		// At most eight profiled compute passes per visit, plus embedding and output.
		const queryCount = profileStages ? 2 * (this.schedule.length * 8 + 2) : 2;
		if (profileStages && queryCount > 4096) throw new RangeError("Too many stages for WebGPU timestamp queries");
		if (!skipHead && !dynamicExperts && this.hasTimestampQuery && (this.timeTokens || profileStages)) {
			tsQuerySet = this.device.createQuerySet({ type: "timestamp", count: queryCount });
			tsResolveBuf = this.device.createBuffer({
				size: 8 * queryCount,
				usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
			});
			tsReadBuf = this.device.createBuffer({
				size: 8 * queryCount,
				usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
			});
		}

		let enc = this.device.createCommandEncoder();
		if (feedback) enc.copyBufferToBuffer(this.argmaxTokenBuf, 0, this.embedParamsBuf, 0, 4);
		const q4e = this.q4Embed;
		if (q4e) {
			if (feedback) enc.copyBufferToBuffer(this.argmaxTokenBuf, 0, q4e.ids, 0, 4);
			else this.device.queue.writeBuffer(q4e.ids, 0, new Uint32Array([tokenId]));
		}
		let passes = 0;
		let dispatches = 0;
		let numBlocks = 0;
		let numPreBlocks = 0;
		let prevPassIdx = 0;
		const runFusedVisit = this.useFusedVisitOps && this.fusedVisitPipes !== null;
		const fvp = this.fusedVisitPipes;
		const tailPipe = fvp
			? (this.regDepthMixTail ? fvp.depthMixConvTailMultiQReg : null) ??
				(this.batchedDepthMixTail ? fvp.depthMixConvTailMultiQBatched : null) ??
				fvp.depthMixConvTailMultiQ
			: null;

		let stage: InklingGpuStage = "embed";
		// Unprofiled tokens record every dispatch into one compute pass. Encoder-level copies and clears inside
		// decode are in-pass dispatches (copyH / clearH below), so the pass never has to split; its timestamps
		// bracket the whole token. Profiled tokens keep one pass per stage for per-stage timestamps.
		let sharedPass: GPUComputePassEncoder | null = null;
		let tokenTimed = false; // the token's begin/end timestamps were already written by an earlier shared pass
		const endSharedPass = () => {
			if (sharedPass) {
				sharedPass.end();
				sharedPass = null;
				gatedPass = null;
			}
		};
		const needsLayerResolution = (layerIdx: number): boolean =>
			(this.boundedExperts?.needsResolution(layerIdx) ?? false) ||
			(this.progressiveExperts?.hasColdExperts(layerIdx) ?? false);
		const flushAndEnsureLayerExperts = async (layerIdx: number): Promise<void> => {
			const useBounded = this.boundedExperts?.needsResolution(layerIdx) ?? false;
			const useProgressive = !useBounded && (this.progressiveExperts?.hasColdExperts(layerIdx) ?? false);
			if (!useBounded && !useProgressive) return;
			endSharedPass();
			const readBuf = this.routerIdsReadBuf!;
			const rbStart = useBounded ? performance.now() : 0;
			enc.copyBufferToBuffer(this.routerIdsBuf, 0, readBuf, 0, topK * 4);
			this.device.queue.submit([enc.finish()]);
			submits++;
			await readBuf.mapAsync(GPUMapMode.READ);
			let picked: Uint32Array;
			try {
				picked = new Uint32Array(readBuf.getMappedRange()).slice(0, topK);
			} finally {
				readBuf.unmap();
			}
			if (useBounded) {
				this.boundedExperts!.recordReadback(performance.now() - rbStart);
				const mapped = await this.boundedExperts!.ensureAndMapDecode(layerIdx, picked, { signal: opts.signal });
				this.device.queue.writeBuffer(this.routerIdsBuf, 0, mapped as Uint32Array<ArrayBuffer>);
			} else {
				await this.progressiveExperts!.ensureExperts(layerIdx, picked, { signal: opts.signal });
			}
			enc = this.device.createCommandEncoder();
		};
		// Track 6e replacement for flushAndEnsureLayerExperts: no readback, the GPU checks the experts and halts on a miss.
		const gateVisitExperts = (v: number, layerIdx: number) => {
			if (resumeSkipping) {
				// The CPU already loaded this visit's experts and wrote their slots into routerIdsBuf.
				if (v === resume!.visit) resumeSkipping = false;
				return;
			}
			if (!this.boundedExperts!.needsResolution(layerIdx)) return;
			dispatchCompute(() => {}); // opens the shared pass if this visit has none yet
			gate!.encodeExpertGate(sharedPass!, v, layerIdx);
			dispatches++;
		};
		// After the first gate, every dispatch reads its workgroup counts from the gate's indirect buffer.
		// Pre-bind hot pass methods once per pass so dispatch/pipeline/bindGroup calls allocate nothing.
		const wrapGated = (target: GPUComputePassEncoder, g: BoundedIndirectGate): GPUComputePassEncoder => {
			const setPipeline = target.setPipeline.bind(target);
			const setBindGroup = target.setBindGroup.bind(target);
			const dispatchWorkgroups = (x: number, y = 1, z = 1) => {
				if (g.recorder.isGated) indirectDispatches++;
				g.dispatchGated(target, x, y, z);
			};
			const dispatchWorkgroupsIndirect = (buffer: GPUBuffer, offset: number) => {
				if (g.recorder.isGated) throw new Error("Ungated indirect dispatch after a bounded expert gate");
				target.dispatchWorkgroupsIndirect(buffer, offset);
			};
			return new Proxy(target, {
				get(t, prop) {
					if (prop === "dispatchWorkgroups") return dispatchWorkgroups;
					if (prop === "setPipeline") return setPipeline;
					if (prop === "setBindGroup") return setBindGroup;
					if (prop === "dispatchWorkgroupsIndirect") return dispatchWorkgroupsIndirect;
					const value = Reflect.get(t, prop, t);
					return typeof value === "function" ? value.bind(t) : value;
				},
			});
		};
		// Serial decode: submit the visits encoded so far so the GPU starts while the rest is encoded.
		const submitChunk = (v: number) => {
			if (!splitEvery || v === 0 || v % splitEvery !== 0) return;
			endSharedPass();
			this.device.queue.submit([enc.finish()]);
			submits++;
			enc = this.device.createCommandEncoder();
		};
		const dispatchCompute = (
			fn: (pass: GPUComputePassEncoder, nextStage: (stage: InklingGpuStage) => GPUComputePassEncoder) => void,
			tsStart = false,
			tsEnd = false,
		) => {
			if (!profileStages) {
				if (!sharedPass) {
					const desc: GPUComputePassDescriptor = {};
					if (tsQuerySet && !tokenTimed) {
						// A split token begins in its first pass and ends in its last (each later pass rewrites index 1).
						desc.timestampWrites = splitEvery
							? { querySet: tsQuerySet, beginningOfPassWriteIndex: 0 }
							: { querySet: tsQuerySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
						tokenTimed = true;
					} else if (tsQuerySet && splitEvery) {
						desc.timestampWrites = { querySet: tsQuerySet, endOfPassWriteIndex: 1 };
					}
					passes++;
					sharedPass = enc.beginComputePass(desc);
					if (gate) {
						if (!gateBegun) {
							if (pipelinedGate?.chainFrom) {
								gate.beginChainedSubmission(sharedPass, pipelinedGate.chainFrom);
							} else {
								gate.beginSubmission(sharedPass);
							}
							gateBegun = true;
							dispatches++;
						}
						gatedPass = wrapGated(sharedPass, gate);
					}
				}
				const pass = gatedPass ?? sharedPass;
				const ablate = this.debugAblateStages;
				if (resumeSkipping || (ablate && ablate.size > 0)) {
					const gated = gateDispatches(pass, () => resumeSkipping || (ablate?.has(stage) ?? false));
					fn(gated, (next) => {
						stage = next;
						return gated;
					});
				} else {
					fn(pass, () => pass);
				}
				if (tsEnd) endSharedPass();
				return;
			}
			const begin = () => {
				const desc: GPUComputePassDescriptor = {};
				if (tsQuerySet && profileStages) {
					const index = 2 * stageOrder.length;
					stageOrder.push(stage);
					desc.timestampWrites = {
						querySet: tsQuerySet,
						beginningOfPassWriteIndex: index,
						endOfPassWriteIndex: index + 1,
					};
				} else if (tsQuerySet && (tsStart || tsEnd)) {
					desc.timestampWrites = {
						querySet: tsQuerySet,
						...(tsStart ? { beginningOfPassWriteIndex: 0 } : {}),
						...(tsEnd ? { endOfPassWriteIndex: 1 } : {}),
					};
				}
				passes++;
				return enc.beginComputePass(desc);
			};
			let pass = begin();
			fn(pass, (next) => {
				if (profileStages) {
					pass.end();
					stage = next;
					pass = begin();
				}
				return pass;
			});
			pass.end();
		};

		// Step 0: Embed gather + embed_norm -> xCurBuf
		// Serial CPU decode submits each write before this token's pass and after the preceding token's submission.
		if (this.cpuEmbedUploader && !resume) this.cpuEmbedUploader.uploadAndEncode([tokenId], this.xTmpBuf);
		dispatchCompute((pass) => {
			if (q4e) {
				pass.setPipeline(q4e.pipe);
				pass.setBindGroup(0, this.bg(q4e.pipe, [[0, q4e.params], [1, q4e.ids], [2, q4e.table.lo4], [3, q4e.table.meta], [4, this.xTmpBuf]]));
				pass.dispatchWorkgroups(...q4EmbedGatherWorkgroups(H, 1));
				dispatches++;
			}
			if (this.embedWeight) {
				pass.setPipeline(this.bf16Pipes.embed);
				pass.setBindGroup(
					0,
					this.bg(this.bf16Pipes.embed, [
						[0, this.embedParamsBuf],
						[1, this.embedWeight],
						[2, this.xTmpBuf],
					]),
				);
				pass.dispatchWorkgroups(Math.ceil((H >> 1) / 64));
				dispatches++;
			}

			pass.setPipeline(this.rmsNormBf16Pipe);
			pass.setBindGroup(
				0,
				this.bg(this.rmsNormBf16Pipe, [
					[0, this.rmsParamsBuf],
					[1, this.xTmpBuf],
					[2, this.embedNormBf16],
					[3, this.xCurBuf],
				]),
			);
			pass.dispatchWorkgroups(1);
			dispatches++;
		}, true, false);

		const copyBytes = (src: GPUBuffer, srcOff: number, dst: GPUBuffer, dstOff: number, bytes: number) => {
			if (profileStages) {
				enc.copyBufferToBuffer(src, srcOff, dst, dstOff, bytes);
				return;
			}
			dispatchCompute((pass) => {
				pass.setPipeline(this.copyFillPipe);
				pass.setBindGroup(0, this.bg(this.copyFillPipe, [
					[0, this.getCopyFillUniform(bytes, srcOff, dstOff, false)], [1, src], [2, dst],
				]));
				pass.dispatchWorkgroups(Math.ceil(bytes / 16 / 64));
				dispatches++;
			});
		};
		const copyH = (src: GPUBuffer, srcOff: number, dst: GPUBuffer, dstOff: number) => copyBytes(src, srcOff, dst, dstOff, H * 4);

		const encodeExperts = (pass: GPUComputePassEncoder, lw: GpuLayerResources) => {
			const q3 = this.q3Moe;
			if (q3) {
				const q25 = this.q25Moe;
				if (lw.expertFormat === "q25") {
					if (!q25 || !lw.q25W13 || !lw.q25W2) throw new Error("Missing Q25_G64 expert weights");
					pass.setPipeline(q25.gateUp.pipe);
					pass.setBindGroup(0, this.bg(q25.gateUp.pipe, [
						[0, lw.q25W13.packed], [1, lw.q25W13.scales], [2, this.mlpInBuf], [3, this.moeActBuf], [4, q25.gateUp.params],
						[5, this.routerIdsBuf],
					]));
					pass.dispatchWorkgroups(q25.gateUp.wgX, q25.gateUp.wgY);
					dispatches++;
					pass.setPipeline(q25.down.pipe);
					pass.setBindGroup(0, this.bg(q25.down.pipe, [
						[0, lw.q25W2.packed], [1, lw.q25W2.scales], [2, this.moeActBuf], [3, q3.pair], [4, q25.down.params],
						[5, this.routerIdsBuf], [6, this.routerWtsBuf],
					]));
					pass.dispatchWorkgroups(q25.down.wgX, q25.down.wgY);
					dispatches++;
				} else if (!lw.q3W13 || !lw.q3W2) {
					throw new Error("Missing Q3_G64 expert weights");
				} else if (q3.kernel === "stream") {
					if (!q3.gateUp || !q3.down) throw new Error("Missing Q3_G64 expert pipelines");
					const w13 = lw.q3W13;
					const w2 = lw.q3W2;
					pass.setPipeline(q3.gateUp.pipe);
					pass.setBindGroup(0, this.bg(q3.gateUp.pipe, [
						[0, w13.lo], [1, w13.hi], [2, w13.scales], [3, this.mlpInBuf], [4, this.moeActBuf], [5, q3.gateUp.params],
						[6, this.routerIdsBuf],
					]));
					pass.dispatchWorkgroups(q3.gateUp.wgX, q3.gateUp.wgY);
					dispatches++;
					pass.setPipeline(q3.down.pipe);
					pass.setBindGroup(0, this.bg(q3.down.pipe, [
						[0, w2.lo], [1, w2.hi], [2, w2.scales], [3, this.moeActBuf], [4, q3.pair], [5, q3.down.params],
						[6, this.routerIdsBuf], [7, this.routerWtsBuf],
					]));
					pass.dispatchWorkgroups(q3.down.wgX, q3.down.wgY);
					dispatches++;
				} else {
					const w13 = lw.q3W13;
					const w2 = lw.q3W2;
					pass.setPipeline(q3.buildTiles);
					pass.setBindGroup(0, this.bg(q3.buildTiles, [
						[0, q3.planParams], [1, this.routerIdsBuf], [2, q3.tiles], [3, q3.indGateUp], [4, q3.indDown],
					]));
					pass.dispatchWorkgroups(1);
					dispatches++;
					pass.setPipeline(q3.gateUp);
					pass.setBindGroup(0, this.bg(q3.gateUp, [
						[0, w13.lo], [1, w13.hi], [2, w13.scales], [3, this.mlpInBuf], [4, this.moeActBuf], [5, q3.gateUpDims],
						[6, q3.tiles],
					]));
					pass.dispatchWorkgroupsIndirect(q3.indGateUp, 0);
					dispatches++;
					pass.setPipeline(q3.down);
					pass.setBindGroup(0, this.bg(q3.down, [
						[0, w2.lo], [1, w2.hi], [2, w2.scales], [3, this.moeActBuf], [4, q3.pair], [5, q3.downDims], [6, q3.tiles],
						[7, this.routerWtsBuf],
					]));
					pass.dispatchWorkgroupsIndirect(q3.indDown, 0);
					dispatches++;
				}
				pass.setPipeline(q3.reduce.pipe);
				pass.setBindGroup(0, this.bg(q3.reduce.pipe, [[0, q3.reduce.params], [1, q3.pair], [2, this.moeOutBuf]]));
				pass.dispatchWorkgroups(q3.reduce.wgX, q3.reduce.wgY);
				dispatches++;
			} else if (!lw.w13Weight || !lw.w13Scale || !lw.w2Weight || !lw.w2Scale) {
				throw new Error("Missing native expert weights");
			} else if (lw.mode === "nvfp4") {
				if (!this.nvfp4GateUp || !this.nvfp4Down) throw new Error("Missing NVFP4 expert pipelines");
				pass.setPipeline(this.nvfp4GateUp);
				pass.setBindGroup(
					0,
					this.bg(this.nvfp4GateUp, [
						[0, lw.w13Weight],
						[1, lw.w13Scale],
						[2, this.mlpInBuf],
						[3, this.moeActBuf],
						[4, this.nvfp4GateUpDimsBuf],
						[5, lw.w13ExpertScalesBuf!],
						[6, this.routerIdsBuf],
					]),
				);
				pass.dispatchWorkgroups(fpWorkgroupsFor(I, this.nvfp4Variant), topK);
				dispatches++;

				pass.setPipeline(this.nvfp4Down);
				pass.setBindGroup(
					0,
					this.bg(this.nvfp4Down, [
						[0, lw.w2Weight],
						[1, lw.w2Scale],
						[2, this.moeActBuf],
						[3, this.moeOutBuf],
						[4, this.nvfp4DownDimsBuf],
						[5, lw.w2ExpertScalesBuf!],
						[6, this.routerIdsBuf],
						[7, this.routerWtsBuf],
					]),
				);
				pass.dispatchWorkgroups(fpWorkgroupsFor(H, this.nvfp4Variant), 1);
				dispatches++;
			} else {
				if (!this.mxfp8GateUp || !this.mxfp8Down) throw new Error("Missing MXFP8 expert pipelines");
				pass.setPipeline(this.mxfp8GateUp);
				pass.setBindGroup(
					0,
					this.bg(this.mxfp8GateUp, [
						[0, lw.w13Weight],
						[1, lw.w13Scale],
						[2, this.mlpInBuf],
						[3, this.moeActBuf],
						[4, this.mxfp8GateUpDimsBuf],
						[6, this.routerIdsBuf],
					]),
				);
				pass.dispatchWorkgroups(fpWorkgroupsFor(I, this.mxfp8Variant), topK);
				dispatches++;

				pass.setPipeline(this.mxfp8Down);
				pass.setBindGroup(
					0,
					this.bg(this.mxfp8Down, [
						[0, lw.w2Weight],
						[1, lw.w2Scale],
						[2, this.moeActBuf],
						[3, this.moeOutBuf],
						[4, this.mxfp8DownDimsBuf],
						[6, this.routerIdsBuf],
						[7, this.routerWtsBuf],
					]),
				);
				pass.dispatchWorkgroups(fpWorkgroupsFor(H, this.mxfp8Variant), 1);
				dispatches++;
			}
		};

		if (runFusedVisit && fvp) {
			// Lever 2 fused 48-visit schedule: collapses ~344+ small dispatches (392 with Q3 MoE) and eliminates all blocksPool/prevStates copies.
			const firstLw = this.layers[this.schedule[0]!.layerIdx]!;
			stage = "attentionInput";
			dispatchCompute((pass) => {
				pass.setPipeline(this.rmsNormBf16Pipe);
				pass.setBindGroup(
					0,
					this.bg(this.rmsNormBf16Pipe, [
						[0, this.rmsParamsBuf],
						[1, this.xCurBuf],
						[2, firstLw.attnNormBf16!],
						[3, this.qkvNormedBuf],
					]),
				);
				pass.dispatchWorkgroups(1);
				dispatches++;
			});

			for (let v = 0; v < this.schedule.length; v++) {
				submitChunk(v);
				const step = this.schedule[v]!;
				if (step.visit === cfg.loopStart) {
					copyH(this.xCurBuf, 0, this.preXBuf, 0);
					numPreBlocks = numBlocks;
				}
				if (opts.captureTaps && this.tapScratchBufs.has(step.visit)) {
					copyH(this.xCurBuf, 0, this.tapScratchBufs.get(step.visit)!, 0);
				}

				const lw = this.layers[step.layerIdx]!;
				const vc = this.visitCaches[step.cacheIdx]!;
				const isMsgPass = step.loopOffset >= 0;

				if (isMsgPass) {
					stage = "attentionInput";
					const mOff = step.loopOffset * 4 * H;
					const wgsPerGate = Math.ceil(H / 128);
					const downU = this.getMsgDownFusedUniform(3, lw.isSliding, mOff);
					const upU = this.getMsgUpUniform(3, lw.isSliding ? 1 : 0, mOff, 0, (3 * H * R) >> 1);
					const postU = this.getMsgPostVec4Uniform(3, lw.isSliding);
					const [postWgX, postWgY] = msgGatePostNormVec4Workgroups(H, 3);
					dispatchCompute((pass) => {
						pass.setPipeline(fvp.msgGateDownFusedNorm);
						pass.setBindGroup(
							0,
							this.bg(fvp.msgGateDownFusedNorm, [
								[0, downU],
								[1, this.qkvMixedBuf],
								[2, this.allMessagesBuf],
								[3, lw.ctrl3DownBuf!],
								[4, this.msgZBuf],
							]),
						);
						pass.dispatchWorkgroups(Math.ceil(R / 4), 3);
						dispatches++;

						pass.setPipeline(this.loopPipes.msgGateUpMixSplit);
						pass.setBindGroup(
							0,
							this.bg(this.loopPipes.msgGateUpMixSplit, [
								[0, upU],
								[1, this.msgZBuf],
								[2, this.qkvMixedBuf],
								[3, this.allMessagesBuf],
								[4, lw.ctrl3FgBuf!],
								[5, this.msgMixedOutBuf],
								[6, this.msgPartialsBuf],
							]),
						);
						pass.dispatchWorkgroups(wgsPerGate, 3);
						dispatches++;

						pass.setPipeline(fvp.msgGatePostNormVec4);
						pass.setBindGroup(
							0,
							this.bg(fvp.msgGatePostNormVec4, [
								[0, postU],
								[1, this.msgMixedOutBuf],
								[2, this.msgPartialsBuf],
								[3, lw.ctrl3NormBf16Buf!],
								[4, this.qkvNormedBuf],
							]),
						);
						pass.dispatchWorkgroups(postWgX, postWgY);
						dispatches++;
					});
				}

				const separateQkv = !lw.isSliding || isMsgPass;
				const qInSlice: GpuSliceBinding = { buffer: this.qkvNormedBuf, offset: 0, size: H * 4 };
				const kInSlice: GpuSliceBinding = separateQkv
					? { buffer: this.qkvNormedBuf, offset: H * 4, size: H * 4 }
					: qInSlice;
				const vInSlice: GpuSliceBinding = separateQkv
					? { buffer: this.qkvNormedBuf, offset: 2 * H * 4, size: H * 4 }
					: qInSlice;

				stage = "attention";
				const { chunks } = inklingAttentionSpan(
					{
						seqLen,
						window: step.isSliding ? cfg.slidingWindowSize : 0,
						ring: step.isSliding ? cfg.slidingWindowSize : 0,
					},
					CHUNK,
				);
				const { prep: prepCall, sdpa } = this.attentionEncodersFor(step, vc, lw);
				const attnCall = (pass: GPUComputePassEncoder) => sdpa(pass, chunks);

				dispatchCompute((pass) => {
					const mv = (params: GPUBuffer, w: GpuSliceBinding, x: GpuSliceBinding | GPUBuffer, y: GpuSliceBinding | GPUBuffer, rows: number) => {
						dispatches++;
						if (this.encodeQuantizedProjection(pass, w, x, y)) return;
						pass.setPipeline(this.bf16Pipes.matvec);
						pass.setBindGroup(
							0,
							this.bg(this.bf16Pipes.matvec, [
								[0, params],
								[1, w],
								[2, x],
								[3, y],
							]),
						);
						pass.dispatchWorkgroups(bf16MatvecWorkgroups(rows));
					};

					const fused = this.fusedAttnProjection;
					const fusedWeights = fused?.weightsByLayer.get(lw);
					if (fused && fusedWeights) {
						pass.setPipeline(fused.pipe);
						pass.setBindGroup(0, this.bg(fused.pipe, [
							[0, separateQkv ? fused.paramsSeparate : fused.paramsShared],
							...fusedWeights.map((buffer, i): [number, GPUBuffer] => [i + 1, buffer]),
							[fusedWeights.length + 1, { buffer: this.qkvNormedBuf, offset: 0, size: 3 * H * 4 }],
							[fusedWeights.length + 2, fused.output],
						]));
						pass.dispatchWorkgroups(fused.workgroups);
						dispatches++;

						if (lw.isSliding) {
							pass.setPipeline(this.fusedProjKvStaticPipe);
							pass.setBindGroup(0, this.bg(this.fusedProjKvStaticPipe, [
								[0, fused.packStaticParams],
								[1, fused.output],
								[2, lw.kSconvStatic!],
								[3, lw.vSconvStatic!],
								[4, vc.kConvState],
								[5, vc.vConvState],
								[6, this.prepInActBuf],
							]));
							pass.dispatchWorkgroups(Math.ceil((nQ + 2 * nKV + nR) / 64));
							dispatches++;
						} else {
							mv(this.mvDynParamsBuf, lw.kDynProj!, kInSlice, this.kDynSlice, cfg.numKeyValueHeads * 4);
							mv(this.mvDynParamsBuf, lw.vDynProj!, vInSlice, this.vDynSlice, cfg.numKeyValueHeads * 4);

							pass.setPipeline(this.fusedProjKvDynamicPipe);
							pass.setBindGroup(0, this.bg(this.fusedProjKvDynamicPipe, [
								[0, fused.packDynamicParams],
								[1, fused.output],
								[2, lw.kDynStaticW!],
								[3, lw.vDynStaticW!],
								[4, this.kvDynBuf],
								[5, vc.kConvState],
								[6, vc.vConvState],
								[7, this.prepInActBuf],
							]));
							pass.dispatchWorkgroups(Math.ceil((nQ + 2 * nKV + nR) / 64));
							dispatches++;
						}
					} else {
						const out = this.attnProjOut;
						mv(this.mvQParamsBuf, lw.wq, qInSlice, out.q, nQ);
						mv(this.mvQParamsBuf, lw.wGate, qInSlice, out.gate, nQ);
						mv(this.mvRParamsBuf, lw.wr, qInSlice, out.r, nR);
						mv(this.mvSinkParamsBuf, lw.wSink, qInSlice, out.sink, cfg.numAttentionHeads);
						mv(this.mvKVParamsBuf, lw.wk, kInSlice, out.k, nKV);
						mv(this.mvKVParamsBuf, lw.wv, vInSlice, out.v, nKV);

						if (lw.isSliding) {
							pass.setPipeline(fvp.kvSconvPackStatic);
							pass.setBindGroup(0, this.bg(fvp.kvSconvPackStatic, [
								[0, this.kvSconvStaticParamsBuf],
								[1, out.k],
								[2, out.v],
								[3, lw.kSconvStatic!],
								[4, lw.vSconvStatic!],
								[5, vc.kConvState],
								[6, vc.vConvState],
								[7, this.prepInActBuf],
							]));
							pass.dispatchWorkgroups(kvSconvPackWorkgroups(nKV));
							dispatches++;
						} else {
							mv(this.mvDynParamsBuf, lw.kDynProj!, kInSlice, this.kDynSlice, cfg.numKeyValueHeads * 4);
							mv(this.mvDynParamsBuf, lw.vDynProj!, vInSlice, this.vDynSlice, cfg.numKeyValueHeads * 4);

							pass.setPipeline(fvp.kvSconvPackDynamic);
							pass.setBindGroup(0, this.bg(fvp.kvSconvPackDynamic, [
								[0, this.kvSconvDynamicParamsBuf],
								[1, out.k],
								[2, out.v],
								[3, lw.kDynStaticW!],
								[4, lw.vDynStaticW!],
								[5, this.kvDynBuf],
								[6, vc.kConvState],
								[7, vc.vConvState],
								[8, this.prepInActBuf],
							]));
							pass.dispatchWorkgroups(kvSconvPackWorkgroups(nKV));
							dispatches++;
						}
						pass.setPipeline(this.packQrPipe);
						pass.setBindGroup(0, this.bg(this.packQrPipe, [
							[0, this.packAttnParamsBuf],
							[1, out.q],
							[2, out.r],
							[3, this.prepInActBuf],
						]));
						pass.dispatchWorkgroups(Math.ceil((nQ + nR) / 64));
						dispatches++;
					}

					prepCall(pass);
					vc.packDispatches++;
					dispatches++;
					attnCall(pass);
					vc.sdpaDispatches++;
					dispatches += 2;

					mv(this.mvOParamsBuf, lw.wo, this.attnOutBuf, this.oProjBuf, H);
				});

				stage = "depthMix";
				const mlpTailU = this.getFusedTailUniform(numBlocks, 1, !isMsgPass, step.isBoundary, false);
				if (step.isBoundary) numBlocks++;

				// Native NVFP4/MXFP8 expertDown accumulates into moeOutBuf; Q3 reduce overwrites it directly.
				if (!this.q3Moe) {
					if (profileStages) {
						enc.clearBuffer(this.moeOutBuf);
					} else {
						dispatchCompute((pass) => {
							pass.setPipeline(this.copyFillPipe);
							pass.setBindGroup(0, this.bg(this.copyFillPipe, [
								[0, this.getCopyFillUniform(this.moeOutBuf.size, 0, 0, true)], [1, this.xTmpBuf], [2, this.moeOutBuf],
							]));
							pass.dispatchWorkgroups(Math.ceil(this.moeOutBuf.size / 16 / 64));
							dispatches++;
						});
					}
				}

				dispatchCompute((pass, nextStage) => {
					// Post-attention static sconv + in-place xCurBuf update + boundary normBlocks push + MLP AttnRes (+ optional RMSNorm)
					pass.setPipeline(tailPipe!);
					pass.setBindGroup(0, this.bg(tailPipe!, [
						[0, mlpTailU],
						[1, this.normBlocksBuf!],
						[2, this.oProjBuf],
						[3, lw.attnSconv],
						[4, vc.attnConvState],
						[5, this.xCurBuf],
						[6, lw.mlpQuery],
						[7, !isMsgPass ? lw.mlpNormF32Buf : this.dummyNormBuf],
						[8, isMsgPass ? this.mlpMixedBuf : this.mlpInBuf],
					]));
					pass.dispatchWorkgroups(1);
					dispatches++;

					if (isMsgPass) {
						const mOff = (step.loopOffset * 4 + 3) * H;
						const wgsPerGate = Math.ceil(H / 128);
						const downU = this.getMsgDownFusedUniform(1, true, mOff);
						const upU = this.getMsgUpUniform(1, 1, mOff, 0, (H * R) >> 1);
						const postU = this.getMsgPostVec4Uniform(1, true);
						const [postWgX, postWgY] = msgGatePostNormVec4Workgroups(H, 1);

						pass.setPipeline(fvp.msgGateDownFusedNorm);
						pass.setBindGroup(
							0,
							this.bg(fvp.msgGateDownFusedNorm, [
								[0, downU],
								[1, this.mlpMixedBuf],
								[2, this.allMessagesBuf],
								[3, lw.ctrlMlpDownBuf!],
								[4, this.msgZBuf],
							]),
						);
						pass.dispatchWorkgroups(Math.ceil(R / 4), 1);
						dispatches++;

						pass.setPipeline(this.loopPipes.msgGateUpMixSplit);
						pass.setBindGroup(
							0,
							this.bg(this.loopPipes.msgGateUpMixSplit, [
								[0, upU],
								[1, this.msgZBuf],
								[2, this.mlpMixedBuf],
								[3, this.allMessagesBuf],
								[4, lw.ctrlMlpFgBuf!],
								[5, this.msgMixedOutBuf],
								[6, this.msgPartialsBuf],
							]),
						);
						pass.dispatchWorkgroups(wgsPerGate, 1);
						dispatches++;

						pass.setPipeline(fvp.msgGatePostNormVec4);
						pass.setBindGroup(
							0,
							this.bg(fvp.msgGatePostNormVec4, [
								[0, postU],
								[1, this.msgMixedOutBuf],
								[2, this.msgPartialsBuf],
								[3, lw.ctrlMlpNormBf16Buf!],
								[4, this.mlpInBuf],
							]),
						);
						pass.dispatchWorkgroups(postWgX, postWgY);
						dispatches++;
					}

					pass = nextStage("router");
					pass.setPipeline(this.loopPipes.routerLogitsBf16);
					pass.setBindGroup(
						0,
						this.bg(this.loopPipes.routerLogitsBf16, [
							[0, this.routerLogitsParamsBuf],
							[1, this.mlpInBuf],
							[2, lw.gateWeight],
							[3, this.routerLogitsBuf],
						]),
					);
					pass.dispatchWorkgroups(Math.ceil(E / 4));
					dispatches++;

					pass.setPipeline(this.loopPipes.routerSigmoidBiasTopK);
					pass.setBindGroup(
						0,
						this.bg(this.loopPipes.routerSigmoidBiasTopK, [
							[0, this.routerTopKParamsBuf],
							[1, this.routerLogitsBuf],
							[2, lw.gateBias],
							[3, this.routerIdsBuf],
							[4, this.routerWtsBuf],
						]),
					);
					pass.dispatchWorkgroups(1);
					dispatches++;
				});
				if (gate) gateVisitExperts(v, step.layerIdx);
				else if (needsLayerResolution(step.layerIdx)) {
					await flushAndEnsureLayerExperts(step.layerIdx);
				}
				stage = "experts";
				dispatchCompute((pass, nextStage) => {
					encodeExperts(pass, lw);

					pass = nextStage("mlpConvolution");
					const nextStep = this.schedule[v + 1];
					const nextIsPassTransition = nextStep !== undefined && nextStep.passIdx > prevPassIdx;
					if (nextStep !== undefined && !nextIsPassTransition) {
						const nextLw = this.layers[nextStep.layerIdx]!;
						const nextIsMsgPass = nextStep.loopOffset >= 0;
						const nextQ = nextLw.isSliding ? 1 : 3;
						const nextTailU = this.getFusedTailUniform(numBlocks, nextQ, !nextIsMsgPass, false, false);
						pass.setPipeline(tailPipe!);
						pass.setBindGroup(0, this.bg(tailPipe!, [
							[0, nextTailU],
							[1, this.normBlocksBuf!],
							[2, this.moeOutBuf],
							[3, lw.mlpSconv],
							[4, vc.mlpConvState],
							[5, this.xCurBuf],
							[6, nextLw.attnQuery!],
							[7, !nextIsMsgPass ? nextLw.attnNormF32Buf : this.dummyNormBuf],
							[8, !nextIsMsgPass ? this.qkvNormedBuf : this.qkvMixedBuf],
						]));
						pass.dispatchWorkgroups(1);
						dispatches++;
					} else if (nextStep !== undefined && nextIsPassTransition) {
						// End of loop pass 0 or 1: finish MLP sconv+residual -> xTmpBuf, compute cached cross-pass messages, reset xCurBuf
						pass.setPipeline(this.bf16Pipes.staticSconv);
						pass.setBindGroup(
							0,
							this.bg(this.bf16Pipes.staticSconv, [
								[0, this.sconvHParamsBuf],
								[1, this.moeOutBuf],
								[2, lw.mlpSconv],
								[3, vc.mlpConvState],
								[4, this.mlpConvOutBuf],
							]),
						);
						pass.dispatchWorkgroups(Math.ceil(H / 64));
						dispatches++;

						pass.setPipeline(this.vecAddPipe);
						pass.setBindGroup(
							0,
							this.bg(this.vecAddPipe, [
								[0, this.vecAddHParamsBuf],
								[1, this.mlpConvOutBuf],
								[2, this.xCurBuf],
								[3, this.xTmpBuf],
							]),
						);
						pass.dispatchWorkgroups(Math.ceil(H / 64));
						dispatches++;

						pass = nextStage("loopMessages");
						const startBlock = numPreBlocks + 1;
						const cachedBlocks = numBlocks - startBlock;
						const cpU = this.getCrossPassCachedUniform(startBlock, cachedBlocks);
						pass.setPipeline(fvp.crossPassMessagesCached);
						pass.setBindGroup(
							0,
							this.bg(fvp.crossPassMessagesCached, [
								[0, cpU],
								[1, this.normBlocksBuf!],
								[2, this.xTmpBuf],
								[3, this.messageQueriesBuf],
								[4, this.allMessagesBuf],
							]),
						);
						pass.dispatchWorkgroups(numLoop * 4);
						dispatches++;

						pass.setPipeline(this.copyFillPipe);
						pass.setBindGroup(0, this.bg(this.copyFillPipe, [
							[0, this.getCopyFillUniform(H * 4, 0, 0, false)],
							[1, this.preXBuf],
							[2, this.xCurBuf],
						]));
						pass.dispatchWorkgroups(Math.ceil((H * 4) / 16 / 64));
						dispatches++;

						numBlocks = numPreBlocks;
						prevPassIdx = nextStep.passIdx;

						pass = nextStage("attentionInput");
						const nextLw = this.layers[nextStep.layerIdx]!;
						const nextIsMsgPass = nextStep.loopOffset >= 0;
						const nextQ = nextLw.isSliding ? 1 : 3;
						const resetTailU = this.getFusedTailUniform(numBlocks, nextQ, !nextIsMsgPass, false, true);
						pass.setPipeline(tailPipe!);
						pass.setBindGroup(0, this.bg(tailPipe!, [
							[0, resetTailU],
							[1, this.normBlocksBuf!],
							[2, this.moeOutBuf],
							[3, lw.mlpSconv],
							[4, vc.mlpConvState],
							[5, this.xCurBuf],
							[6, nextLw.attnQuery!],
							[7, !nextIsMsgPass ? nextLw.attnNormF32Buf : this.dummyNormBuf],
							[8, !nextIsMsgPass ? this.qkvNormedBuf : this.qkvMixedBuf],
						]));
						pass.dispatchWorkgroups(1);
						dispatches++;
					} else if (skipHead) {
						pass.setPipeline(this.bf16Pipes.staticSconv);
						pass.setBindGroup(
							0,
							this.bg(this.bf16Pipes.staticSconv, [
								[0, this.sconvHParamsBuf],
								[1, this.moeOutBuf],
								[2, lw.mlpSconv],
								[3, vc.mlpConvState],
								[4, this.mlpConvOutBuf],
							]),
						);
						pass.dispatchWorkgroups(Math.ceil(H / 64));
						dispatches++;
					} else {
						// Final visit 47: fuse post-MLP sconv+residual directly with final AttnRes + final RMSNorm -> finalHiddenBuf
						const finalTailU = this.getFusedTailUniform(numBlocks, 1, true, false, false);
						pass.setPipeline(tailPipe!);
						pass.setBindGroup(0, this.bg(tailPipe!, [
							[0, finalTailU],
							[1, this.normBlocksBuf!],
							[2, this.moeOutBuf],
							[3, lw.mlpSconv],
							[4, vc.mlpConvState],
							[5, this.xCurBuf],
							[6, this.outputQuery],
							[7, this.finalNormF32Buf],
							[8, this.finalHiddenBuf],
						]));
						pass.dispatchWorkgroups(1);
						dispatches++;
					}
				});
			}
		} else {
		// Execute all 48 logical layer visits (baseline path for runtime A/B or ineligible geometry)
		for (const [v, step] of this.schedule.entries()) {
			submitChunk(v);
			// Save pre-loop hidden state before pass 0 of the middle cycle
			if (step.visit === cfg.loopStart) {
				copyH(this.xCurBuf, 0, this.preXBuf, 0);
				numPreBlocks = numBlocks;
			}
			stage = "loopMessages";
			// Cross-pass AttnRes on entering loop pass p >= 1
			if (step.passIdx > prevPassIdx) {
				const prevBlockCount = numBlocks - (numPreBlocks + 1);
				if (prevBlockCount > 0) {
					copyBytes(this.blocksPoolBuf, (numPreBlocks + 1) * H * 4, this.prevStatesBuf, 0, prevBlockCount * H * 4);
				}
				copyH(this.xCurBuf, 0, this.prevStatesBuf, prevBlockCount * H * 4);
				const prevS = prevBlockCount + 1;
				const cpUniform = this.getCrossPassUniform(prevS);
				dispatchCompute((pass) => {
					pass.setPipeline(this.loopPipes.crossPassMessages);
					pass.setBindGroup(
						0,
						this.bg(this.loopPipes.crossPassMessages, [
							[0, cpUniform],
							[1, this.prevStatesBuf],
							[2, this.messageQueriesBuf],
							[3, this.allMessagesBuf],
						]),
					);
					pass.dispatchWorkgroups(numLoop * 4);
					dispatches++;
				});
				// Reset x & blocks to pre-loop state
				copyH(this.preXBuf, 0, this.xCurBuf, 0);
				numBlocks = numPreBlocks;
				prevPassIdx = step.passIdx;
			}

			// Optional feature tap right before executing visit
			if (opts.captureTaps && this.tapScratchBufs.has(step.visit)) {
				copyH(this.xCurBuf, 0, this.tapScratchBufs.get(step.visit)!, 0);
			}

			const lw = this.layers[step.layerIdx]!;
			const vc = this.visitCaches[step.cacheIdx]!;
			const isMsgPass = step.loopOffset >= 0;

			stage = "attentionInput";
			// 1. Attention input (AttnRes + optional MessageGate + RMSNorm) -> qkvNormedBuf
			if (lw.attnQuery === null) {
				dispatchCompute((pass) => {
					pass.setPipeline(this.rmsNormBf16Pipe);
					pass.setBindGroup(
						0,
						this.bg(this.rmsNormBf16Pipe, [
							[0, this.rmsParamsBuf],
							[1, this.xCurBuf],
							[2, lw.attnNormBf16!],
							[3, this.qkvNormedBuf],
						]),
					);
					pass.dispatchWorkgroups(1);
					dispatches++;
				});
			} else {
				// Place current x at slot `numBlocks` of blocksPoolBuf
				copyH(this.xCurBuf, 0, this.blocksPoolBuf, numBlocks * H * 4);
				const S = numBlocks + 1;
				const Q = lw.isSliding ? 1 : 3;
				const arParams = this.getAttnResUniform(S, Q, !isMsgPass);
				dispatchCompute((pass) => {
					pass.setPipeline(this.bf16Pipes.attnRes);
					pass.setBindGroup(
						0,
						this.bg(this.bf16Pipes.attnRes, [
							[0, arParams],
							[1, this.blocksPoolBuf],
							[2, lw.attnQuery!],
							[3, !isMsgPass ? lw.attnNormF32Buf : this.dummyNormBuf],
							[4, !isMsgPass ? this.qkvNormedBuf : this.qkvMixedBuf],
						]),
					);
					pass.dispatchWorkgroups(Q);
					dispatches++;

					if (isMsgPass) {
						const mOff = step.loopOffset * 4 * H;
						const wgsPerGate = Math.ceil(H / 128);
						const prepU = this.getMsgPrepUniform(3, lw.isSliding ? 1 : 0, mOff);
						const downU = this.getMsgDownUniform(3);
						const upU = this.getMsgUpUniform(3, lw.isSliding ? 1 : 0, mOff, 0, (3 * H * R) >> 1);
						const postU = this.getMsgPostUniform(3, lw.isSliding ? 1 : 0);

						pass.setPipeline(this.loopPipes.msgGatePrep);
						pass.setBindGroup(
							0,
							this.bg(this.loopPipes.msgGatePrep, [
								[0, prepU],
								[1, this.qkvMixedBuf],
								[2, this.allMessagesBuf],
								[3, this.msgHmBuf],
							]),
						);
						pass.dispatchWorkgroups(6);
						dispatches++;

						pass.setPipeline(this.loopPipes.msgGateDownBf16);
						pass.setBindGroup(
							0,
							this.bg(this.loopPipes.msgGateDownBf16, [
								[0, downU],
								[1, this.msgHmBuf],
								[2, lw.ctrl3DownBuf!],
								[3, this.msgZBuf],
							]),
						);
						pass.dispatchWorkgroups(Math.ceil(R / 4), 3);
						dispatches++;

						pass.setPipeline(this.loopPipes.msgGateUpMixSplit);
						pass.setBindGroup(
							0,
							this.bg(this.loopPipes.msgGateUpMixSplit, [
								[0, upU],
								[1, this.msgZBuf],
								[2, this.qkvMixedBuf],
								[3, this.allMessagesBuf],
								[4, lw.ctrl3FgBuf!],
								[5, this.msgMixedOutBuf],
								[6, this.msgPartialsBuf],
							]),
						);
						pass.dispatchWorkgroups(wgsPerGate, 3);
						dispatches++;

						pass.setPipeline(this.loopPipes.msgGatePostNorm);
						pass.setBindGroup(
							0,
							this.bg(this.loopPipes.msgGatePostNorm, [
								[0, postU],
								[1, this.msgMixedOutBuf],
								[2, this.msgPartialsBuf],
								[3, lw.ctrl3NormBf16Buf!],
								[4, this.qkvNormedBuf],
							]),
						);
						pass.dispatchWorkgroups(3);
						dispatches++;
					}
				});
			}

			// Select Q, K, V input slices inside qkvNormedBuf
			const separateQkv = !lw.isSliding || isMsgPass;
			const qInSlice: GpuSliceBinding = { buffer: this.qkvNormedBuf, offset: 0, size: H * 4 };
			const kInSlice: GpuSliceBinding = separateQkv
				? { buffer: this.qkvNormedBuf, offset: H * 4, size: H * 4 }
				: qInSlice;
			const vInSlice: GpuSliceBinding = separateQkv
				? { buffer: this.qkvNormedBuf, offset: 2 * H * 4, size: H * 4 }
				: qInSlice;

			stage = "attention";
			// 2 & 3. Attention projections + KV short convolutions + prep + SDPA + O-proj + attn_sconv
			const { chunks } = inklingAttentionSpan(
				{
					seqLen,
					window: step.isSliding ? cfg.slidingWindowSize : 0,
					ring: step.isSliding ? cfg.slidingWindowSize : 0,
				},
				CHUNK,
			);
			const { prep: prepCall, sdpa } = this.attentionEncodersFor(step, vc, lw);
			const attnCall = (pass: GPUComputePassEncoder) => sdpa(pass, chunks);

			dispatchCompute((pass) => {
				const mv = (params: GPUBuffer, w: GpuSliceBinding, x: GpuSliceBinding | GPUBuffer, y: GpuSliceBinding | GPUBuffer, rows: number) => {
					dispatches++;
					if (this.encodeQuantizedProjection(pass, w, x, y)) return;
					pass.setPipeline(this.bf16Pipes.matvec);
					pass.setBindGroup(
						0,
						this.bg(this.bf16Pipes.matvec, [
							[0, params],
							[1, w],
							[2, x],
							[3, y],
						]),
					);
					pass.dispatchWorkgroups(bf16MatvecWorkgroups(rows));
				};

				const fused = this.fusedAttnProjection;
				const fusedWeights = fused?.weightsByLayer.get(lw);
				if (fused && fusedWeights) {
					pass.setPipeline(fused.pipe);
					pass.setBindGroup(0, this.bg(fused.pipe, [
						[0, separateQkv ? fused.paramsSeparate : fused.paramsShared],
						...fusedWeights.map((buffer, i): [number, GPUBuffer] => [i + 1, buffer]),
						[fusedWeights.length + 1, { buffer: this.qkvNormedBuf, offset: 0, size: 3 * H * 4 }],
						[fusedWeights.length + 2, fused.output],
					]));
					pass.dispatchWorkgroups(fused.workgroups);
					dispatches++;
				} else {
					const out = this.attnProjOut;
					mv(this.mvQParamsBuf, lw.wq, qInSlice, out.q, nQ);
					mv(this.mvQParamsBuf, lw.wGate, qInSlice, out.gate, nQ);
					mv(this.mvRParamsBuf, lw.wr, qInSlice, out.r, nR);
					mv(this.mvSinkParamsBuf, lw.wSink, qInSlice, out.sink, cfg.numAttentionHeads);
					mv(this.mvKVParamsBuf, lw.wk, kInSlice, out.k, nKV);
					mv(this.mvKVParamsBuf, lw.wv, vInSlice, out.v, nKV);
				}

				if (lw.isSliding) {
					pass.setPipeline(this.bf16Pipes.staticSconv);
					pass.setBindGroup(
						0,
						this.bg(this.bf16Pipes.staticSconv, [
							[0, this.sconvKVParamsBuf],
							[1, this.attnProjOut.k],
							[2, lw.kSconvStatic!],
							[3, vc.kConvState],
							[4, this.kConvOutBuf],
						]),
					);
					pass.dispatchWorkgroups(Math.ceil(nKV / 64));
					dispatches++;

					pass.setBindGroup(
						0,
						this.bg(this.bf16Pipes.staticSconv, [
							[0, this.sconvKVParamsBuf],
							[1, this.attnProjOut.v],
							[2, lw.vSconvStatic!],
							[3, vc.vConvState],
							[4, this.vConvOutBuf],
						]),
					);
					pass.dispatchWorkgroups(Math.ceil(nKV / 64));
					dispatches++;
				} else {
					mv(this.mvDynParamsBuf, lw.kDynProj!, kInSlice, this.kDynSlice, cfg.numKeyValueHeads * 4);
					mv(this.mvDynParamsBuf, lw.vDynProj!, vInSlice, this.vDynSlice, cfg.numKeyValueHeads * 4);

					pass.setPipeline(this.bf16Pipes.dynamicSconv);
					pass.setBindGroup(
						0,
						this.bg(this.bf16Pipes.dynamicSconv, [
							[0, this.sconvKVParamsBuf],
							[1, this.attnProjOut.k],
							[2, lw.kDynStaticW!],
							[3, this.kDynSlice],
							[4, vc.kConvState],
							[5, this.kConvOutBuf],
						]),
					);
					pass.dispatchWorkgroups(Math.ceil(nKV / 64));
					dispatches++;

					pass.setBindGroup(
						0,
						this.bg(this.bf16Pipes.dynamicSconv, [
							[0, this.sconvKVParamsBuf],
							[1, this.attnProjOut.v],
							[2, lw.vDynStaticW!],
							[3, this.vDynSlice],
							[4, vc.vConvState],
							[5, this.vConvOutBuf],
						]),
					);
					pass.dispatchWorkgroups(Math.ceil(nKV / 64));
					dispatches++;
				}

				// Pack [q | k | v | r] -> prepInActBuf, run inklingAttnPrep + inklingAttention
				pass.setPipeline(this.packAttnPrepPipe);
				pass.setBindGroup(
					0,
					this.bg(this.packAttnPrepPipe, [
						[0, this.packAttnParamsBuf],
						[1, this.attnProjOut.q],
						[2, this.kConvOutBuf],
						[3, this.vConvOutBuf],
						[4, this.attnProjOut.r],
						[5, this.prepInActBuf],
					]),
				);
				pass.dispatchWorkgroups(Math.ceil((nQ + 2 * nKV + nR) / 64));
				dispatches++;

				prepCall(pass);
				vc.packDispatches++;
				dispatches++;
				attnCall(pass);
				vc.sdpaDispatches++;
				dispatches += 2;

				// O-proj + post-attention static short-conv
				mv(this.mvOParamsBuf, lw.wo, this.attnOutBuf, this.oProjBuf, H);
				const depthMixTail = this.getDepthMixTail();
				if (!depthMixTail) {
					pass.setPipeline(this.bf16Pipes.staticSconv);
					pass.setBindGroup(
						0,
						this.bg(this.bf16Pipes.staticSconv, [
							[0, this.sconvHParamsBuf],
							[1, this.oProjBuf],
							[2, lw.attnSconv],
							[3, vc.attnConvState],
							[4, this.attnConvOutBuf],
						]),
					);
					pass.dispatchWorkgroups(Math.ceil(H / 64));
					dispatches++;
				}
			});

			// The fused path keeps a parallel cache of normalized blocks for MLP input.
			// Raw boundary states remain available for attention and cross-pass messages.
			const depthMixTail = this.getDepthMixTail();
			if (depthMixTail) {
				copyH(this.xCurBuf, 0, this.residualBuf, 0);
				if (step.isBoundary) copyH(this.xCurBuf, 0, this.blocksPoolBuf, numBlocks * H * 4);
			} else if (step.isBoundary) {
				copyH(this.xCurBuf, 0, this.blocksPoolBuf, numBlocks * H * 4);
				numBlocks++;
				copyH(this.attnConvOutBuf, 0, this.residualBuf, 0);
			} else {
				dispatchCompute((pass) => {
					pass.setPipeline(this.vecAddPipe);
					pass.setBindGroup(
						0,
						this.bg(this.vecAddPipe, [
							[0, this.vecAddHParamsBuf],
							[1, this.attnConvOutBuf],
							[2, this.xCurBuf],
							[3, this.residualBuf],
						]),
					);
					pass.dispatchWorkgroups(Math.ceil(H / 64));
					dispatches++;
				});
			}

			stage = "depthMix";
			// 4. MLP input (AttnRes + optional MessageGate + RMSNorm) -> mlpInBuf
			if (!depthMixTail) copyH(this.residualBuf, 0, this.blocksPoolBuf, numBlocks * H * 4);
			const mlpArU = depthMixTail
				? this.getDepthMixUniform(numBlocks, step.isBoundary, !isMsgPass)
				: this.getAttnResUniform(numBlocks + 1, 1, !isMsgPass);
			if (depthMixTail && step.isBoundary) numBlocks++;

			// Zero moeOutBuf before expertDown (expertDown adds into Y)
			if (profileStages) {
				enc.clearBuffer(this.moeOutBuf);
			} else {
				dispatchCompute((pass) => {
					pass.setPipeline(this.copyFillPipe);
					pass.setBindGroup(0, this.bg(this.copyFillPipe, [
						[0, this.getCopyFillUniform(this.moeOutBuf.size, 0, 0, true)], [1, this.xTmpBuf], [2, this.moeOutBuf],
					]));
					pass.dispatchWorkgroups(Math.ceil(this.moeOutBuf.size / 16 / 64));
					dispatches++;
				});
			}

			dispatchCompute((pass, nextStage) => {
				if (depthMixTail) {
					pass.setPipeline(depthMixTail);
					pass.setBindGroup(0, this.bg(depthMixTail, [
						[0, mlpArU],
						[1, this.normBlocksBuf!],
						[2, this.oProjBuf],
						[3, lw.attnSconv],
						[4, vc.attnConvState],
						[5, this.residualBuf],
						[6, lw.mlpQuery],
						[7, lw.mlpNormF32Buf],
						[8, isMsgPass ? this.mlpMixedBuf : this.mlpInBuf],
					]));
					pass.dispatchWorkgroups(1);
					dispatches++;
				} else {
					pass.setPipeline(this.bf16Pipes.attnRes);
					pass.setBindGroup(
						0,
						this.bg(this.bf16Pipes.attnRes, [
							[0, mlpArU],
							[1, this.blocksPoolBuf],
							[2, lw.mlpQuery],
							[3, !isMsgPass ? lw.mlpNormF32Buf : this.dummyNormBuf],
							[4, !isMsgPass ? this.mlpInBuf : this.mlpMixedBuf],
						]),
					);
					pass.dispatchWorkgroups(1);
					dispatches++;
				}

				if (isMsgPass) {
					const mOff = (step.loopOffset * 4 + 3) * H;
					const wgsPerGate = Math.ceil(H / 128);
					const prepU = this.getMsgPrepUniform(1, 1, mOff);
					const downU = this.getMsgDownUniform(1);
					const upU = this.getMsgUpUniform(1, 1, mOff, 0, (H * R) >> 1);
					const postU = this.getMsgPostUniform(1, 1);

					pass.setPipeline(this.loopPipes.msgGatePrep);
					pass.setBindGroup(
						0,
						this.bg(this.loopPipes.msgGatePrep, [
							[0, prepU],
							[1, this.mlpMixedBuf],
							[2, this.allMessagesBuf],
							[3, this.msgHmBuf],
						]),
					);
					pass.dispatchWorkgroups(2);
					dispatches++;

					pass.setPipeline(this.loopPipes.msgGateDownBf16);
					pass.setBindGroup(
						0,
						this.bg(this.loopPipes.msgGateDownBf16, [
							[0, downU],
							[1, this.msgHmBuf],
							[2, lw.ctrlMlpDownBuf!],
							[3, this.msgZBuf],
						]),
					);
					pass.dispatchWorkgroups(Math.ceil(R / 4), 1);
					dispatches++;

					pass.setPipeline(this.loopPipes.msgGateUpMixSplit);
					pass.setBindGroup(
						0,
						this.bg(this.loopPipes.msgGateUpMixSplit, [
							[0, upU],
							[1, this.msgZBuf],
							[2, this.mlpMixedBuf],
							[3, this.allMessagesBuf],
							[4, lw.ctrlMlpFgBuf!],
							[5, this.msgMixedOutBuf],
							[6, this.msgPartialsBuf],
						]),
					);
					pass.dispatchWorkgroups(wgsPerGate, 1);
					dispatches++;

					pass.setPipeline(this.loopPipes.msgGatePostNorm);
					pass.setBindGroup(
						0,
						this.bg(this.loopPipes.msgGatePostNorm, [
							[0, postU],
							[1, this.msgMixedOutBuf],
							[2, this.msgPartialsBuf],
							[3, lw.ctrlMlpNormBf16Buf!],
							[4, this.mlpInBuf],
						]),
					);
					pass.dispatchWorkgroups(1);
					dispatches++;
				}

				pass = nextStage("router");
				// 5. BF16 Sigmoid+Bias Router
				pass.setPipeline(this.loopPipes.routerLogitsBf16);
				pass.setBindGroup(
					0,
					this.bg(this.loopPipes.routerLogitsBf16, [
						[0, this.routerLogitsParamsBuf],
						[1, this.mlpInBuf],
						[2, lw.gateWeight],
						[3, this.routerLogitsBuf],
					]),
				);
				pass.dispatchWorkgroups(Math.ceil(E / 4));
				dispatches++;

				pass.setPipeline(this.loopPipes.routerSigmoidBiasTopK);
				pass.setBindGroup(
					0,
					this.bg(this.loopPipes.routerSigmoidBiasTopK, [
						[0, this.routerTopKParamsBuf],
						[1, this.routerLogitsBuf],
						[2, lw.gateBias],
						[3, this.routerIdsBuf],
						[4, this.routerWtsBuf],
					]),
				);
				pass.dispatchWorkgroups(1);
				dispatches++;
			});
			if (gate) gateVisitExperts(v, step.layerIdx);
			else if (needsLayerResolution(step.layerIdx)) {
				await flushAndEnsureLayerExperts(step.layerIdx);
			}
			stage = "experts";
			dispatchCompute((pass, nextStage) => {
				// 6. Native NVFP4 / MXFP8 Interleaved SiTU MoE FFN, or Q3_G64 K-step/streaming experts at K=1
				encodeExperts(pass, lw);

				pass = nextStage("mlpConvolution");
				// 7. Post-MLP static sconv + residual add -> xCurBuf
				pass.setPipeline(this.bf16Pipes.staticSconv);
				pass.setBindGroup(
					0,
					this.bg(this.bf16Pipes.staticSconv, [
						[0, this.sconvHParamsBuf],
						[1, this.moeOutBuf],
						[2, lw.mlpSconv],
						[3, vc.mlpConvState],
						[4, this.mlpConvOutBuf],
					]),
				);
				pass.dispatchWorkgroups(Math.ceil(H / 64));
				dispatches++;

				pass.setPipeline(this.vecAddPipe);
				pass.setBindGroup(
					0,
					this.bg(this.vecAddPipe, [
						[0, this.vecAddHParamsBuf],
						[1, this.mlpConvOutBuf],
						[2, this.residualBuf],
						[3, this.xCurBuf],
					]),
				);
				pass.dispatchWorkgroups(Math.ceil(H / 64));
				dispatches++;
			});
		}
		}

		// A resumed attempt adds to the halted attempts' counts; the gate's state readback rides on the token's last submit.
		const finishTokenStats = (extraTokenBuf?: GPUBuffer) => {
			if (gate) {
				gate.flushUploads();
				gate.encodeReadback(enc, extraTokenBuf);
			}
			this.lastTokenPasses = (resume ? this.lastTokenPasses : 0) + passes;
			this.lastTokenDispatches = (resume ? this.lastTokenDispatches : 0) + dispatches;
			this.lastTokenSubmits = (resume ? this.lastTokenSubmits : 0) + submits;
			this.lastTokenIndirectDispatches = (resume ? this.lastTokenIndirectDispatches : 0) + indirectDispatches;
		};

		// Earlier prompt tokens only need to populate KV and short-conv state.
		if (skipHead) {
			endSharedPass();
			finishTokenStats();
			const finished = enc.finish();
			this.lastEncodeMs = performance.now() - attemptStart;
			this.device.queue.submit([finished]);
			if (gate) {
				const settled = await this.settleExpertGate(gate, opts.signal);
				if (settled.missVisit >= 0) return this.runToken(tokenId, opts, true, false, { visit: settled.missVisit, wallStart });
			}
			this.position++;
			return null;
		}

		stage = "output";
		// Final block AttnRes + final RMSNorm + Unembed + Softcap(30) + GPU Argmax
		if (!runFusedVisit) {
			copyH(this.xCurBuf, 0, this.blocksPoolBuf, numBlocks * H * 4);
		}
		const finalArU = runFusedVisit ? null : this.getAttnResUniform(numBlocks + 1, 1, true);
		dispatchCompute(
			(pass) => {
				if (finalArU) {
					pass.setPipeline(this.bf16Pipes.attnRes);
					pass.setBindGroup(
						0,
						this.bg(this.bf16Pipes.attnRes, [
							[0, finalArU],
							[1, this.blocksPoolBuf],
							[2, this.outputQuery],
							[3, this.finalNormF32Buf],
							[4, this.finalHiddenBuf],
						]),
					);
					pass.dispatchWorkgroups(1);
					dispatches++;
				}

				dispatches++;
				if (!this.encodeQuantizedProjection(pass, this.unembedWeight, this.finalHiddenBuf, this.logitsBuf)) {
					pass.setPipeline(this.bf16Pipes.matvecSoftcap);
					pass.setBindGroup(
						0,
						this.bg(this.bf16Pipes.matvecSoftcap, [
							[0, this.mvUnembedParamsBuf],
							[1, this.unembedWeight],
							[2, this.finalHiddenBuf],
							[3, this.logitsBuf],
						]),
					);
					pass.dispatchWorkgroups(bf16MatvecWorkgroups(cfg.unpaddedVocabSize));
				}

				const pass1Pipe = sampled ? sampled.pipe : this.argmaxPass1Pipe;
				pass.setPipeline(pass1Pipe);
				pass.setBindGroup(
					0,
					this.bg(pass1Pipe, [
						[0, this.argmaxParamsBuf],
						[1, this.logitsBuf],
						[2, this.argmaxValBuf],
						[3, this.argmaxIdxBuf],
						...(sampled ? [[4, sampled.params] as [number, GPUBuffer]] : []),
					]),
				);
				pass.dispatchWorkgroups(this.argmaxGroups);
				dispatches++;

				pass.setPipeline(this.argmaxPass2Pipe);
				pass.setBindGroup(
					0,
					this.bg(this.argmaxPass2Pipe, [
						[0, this.argmaxParamsBuf],
						[1, this.argmaxValBuf],
						[2, this.argmaxIdxBuf],
						[3, this.argmaxTokenBuf],
					]),
				);
				pass.dispatchWorkgroups(1);
				dispatches++;
			},
			false,
			true,
		);

		const totalV = logicalVisits(cfg);
		if (opts.captureTaps && this.tapScratchBufs.has(totalV)) {
			copyH(this.finalHiddenBuf, 0, this.tapScratchBufs.get(totalV)!, 0);
		}

		endSharedPass();
		// Staging readbacks (4-byte token + optional timestamps/logits/taps).
		// On gated tokens, `argmaxTokenBuf` rides inside `gate.readbackBuf` (1 mapAsync total, 0 per-token tokRead alloc).
		const tokRead = gate
			? null
			: this.device.createBuffer({ size: 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
		if (tokRead) enc.copyBufferToBuffer(this.argmaxTokenBuf, 0, tokRead, 0, 4);

		let logitsRead: GPUBuffer | null = null;
		if (opts.readLogits) {
			logitsRead = this.device.createBuffer({
				size: cfg.unpaddedVocabSize * 4,
				usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
			});
			enc.copyBufferToBuffer(this.logitsBuf, 0, logitsRead, 0, cfg.unpaddedVocabSize * 4);
		}
		const tapReads = new Map<number, GPUBuffer>();
		if (opts.captureTaps) {
			for (const [tapV, buf] of this.tapScratchBufs) {
				const st = this.device.createBuffer({ size: H * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
				enc.copyBufferToBuffer(buf, 0, st, 0, H * 4);
				tapReads.set(tapV, st);
			}
		}
		if (tsQuerySet && tsResolveBuf && tsReadBuf) {
			const count = profileStages ? 2 * stageOrder.length : 2;
			enc.resolveQuerySet(tsQuerySet, 0, count, tsResolveBuf, 0);
			enc.copyBufferToBuffer(tsResolveBuf, 0, tsReadBuf, 0, count * 8);
		}

		finishTokenStats(this.argmaxTokenBuf);
		const finished = enc.finish();
		this.lastEncodeMs = performance.now() - attemptStart;
		this.device.queue.submit([finished]);
		if (pipelinedGate) {
			const activeGate = pipelinedGate.gate;
			this.position++;
			pipelinedGate.submitted = {
				pos,
				wallStart,
				gate: activeGate,
				statusPromise: activeGate.readStatus(),
			};
			return null;
		}
		if (!gate) this.position++;

		try {
			let nextToken: number;
			if (gate) {
				const settled = await this.settleExpertGate(gate, opts.signal);
				if (settled.missVisit >= 0) return await this.runToken(tokenId, opts, skipHead, feedback, { visit: settled.missVisit, wallStart });
				this.position++;
				nextToken = settled.extraToken;
			} else {
				await tokRead!.mapAsync(GPUMapMode.READ);
				nextToken = new Uint32Array(tokRead!.getMappedRange())[0]!;
				tokRead!.unmap();
			}

			let gpuMs: number | null = null;
			let stageGpuMs: InklingGpuStepResult["stageGpuMs"];
			if (tsReadBuf) {
				await tsReadBuf.mapAsync(GPUMapMode.READ);
				const ts = new BigUint64Array(tsReadBuf.getMappedRange());
				const elapsed = (start: number, end: number) =>
					ts[end]! >= ts[start]! ? Number(ts[end]! - ts[start]!) / 1e6 : 0;
				gpuMs = elapsed(0, profileStages ? 2 * stageOrder.length - 1 : 1);
				if (profileStages) {
					stageGpuMs = {};
					for (const [i, name] of stageOrder.entries()) {
						stageGpuMs[name] = (stageGpuMs[name] ?? 0) + elapsed(2 * i, 2 * i + 1);
					}
				}
				tsReadBuf.unmap();
			}

			let logits: Float32Array | null = null;
			if (logitsRead) {
				await logitsRead.mapAsync(GPUMapMode.READ);
				logits = new Float32Array(logitsRead.getMappedRange().slice(0));
				logitsRead.unmap();
			}

			const taps = new Map<number, Float32Array>();
			for (const [tapV, st] of tapReads) {
				await st.mapAsync(GPUMapMode.READ);
				taps.set(tapV, new Float32Array(st.getMappedRange().slice(0)));
				st.unmap();
			}

			return {
				tokenId: feedback ? -1 : tokenId,
				nextToken,
				gpuMs,
				...(stageGpuMs ? { stageGpuMs } : {}),
				wallMs: performance.now() - wallStart,
				logits,
				taps,
			};
		} finally {
			tokRead?.destroy();
			logitsRead?.destroy();
			for (const st of tapReads.values()) st.destroy();
			tsReadBuf?.destroy();
			tsResolveBuf?.destroy();
			tsQuerySet?.destroy();
		}
	}

	/** The Track 6e expert gate, created on first use; null when the schedule or top-k exceeds its fixed buffers. */
	private ensureExpertGate(): BoundedIndirectGate | null {
		const bounded = this.boundedExperts;
		if (!bounded || this.schedule.length > BOUNDED_GATE_MAX_VISITS || this.config.numExpertsPerTok > BOUNDED_GATE_MAX_TOPK) return null;
		if (!this.expertGate) {
			this.expertGate = new BoundedIndirectGate(this.device, {
				numLayers: bounded.numLayers,
				expertsPerLayer: bounded.expertsPerLayer,
				topK: this.config.numExpertsPerTok,
				numVisits: this.schedule.length,
				routerIdsBuf: this.routerIdsBuf,
				// Each dispatch after the first gate takes at most one slot; a token has well under 1,000.
				maxIndirectSlots: 4096,
			});
			this.gateSyncedVersions = null;
		}
		return this.expertGate;
	}

	/** Track 6v: ping-pong gate pair sharing one `slotMapBuf` (~111 KiB extra VRAM, allocated lazily on pipelined bounded decode). */
	private ensureExpertGatePair(): readonly [BoundedIndirectGate, BoundedIndirectGate] | null {
		const primary = this.ensureExpertGate();
		if (!primary) return null;
		if (!this.expertGate2) {
			const bounded = this.boundedExperts!;
			this.expertGate2 = new BoundedIndirectGate(this.device, {
				numLayers: bounded.numLayers,
				expertsPerLayer: bounded.expertsPerLayer,
				topK: this.config.numExpertsPerTok,
				numVisits: this.schedule.length,
				routerIdsBuf: this.routerIdsBuf,
				sharedSlotMapBuf: primary.slotMapBuf,
				maxIndirectSlots: 4096,
			});
		}
		return [primary, this.expertGate2];
	}

	/**
	 * Track 6e/6f: sync only layers whose slot table changed since the last gated submit.
	 * Cold first call uploads all layers in one 12 KiB write; steady-state all-hit tokens upload 0 B;
	 * a single-layer miss/resume uploads only that layer's 512 B row.
	 */
	private syncDirtyGateSlots(gate: BoundedIndirectGate, bounded: BoundedExpertController): void {
		const nLayers = bounded.numLayers;
		if (!this.gateSyncedVersions || this.gateSyncedVersions.length !== nLayers) {
			gate.syncAllSlots((layerIdx, expertId) => (bounded.needsResolution(layerIdx) ? bounded.slotOf(layerIdx, expertId) : -1));
			const versions = new Int32Array(nLayers);
			for (let l = 0; l < nLayers; l++) versions[l] = bounded.layerTableVersion(l);
			this.gateSyncedVersions = versions;
			return;
		}
		const synced = this.gateSyncedVersions;
		for (let l = 0; l < nLayers; l++) {
			const ver = bounded.layerTableVersion(l);
			if (synced[l] === ver) continue;
			if (bounded.needsResolution(l)) {
				gate.syncLayerFrom(l, (row) => bounded.copyLayerSlotTable(l, row, BOUNDED_GATE_MISS));
			} else {
				gate.syncLayerFrom(l, (row) => row.fill(BOUNDED_GATE_MISS));
			}
			synced[l] = ver;
		}
	}

	/**
	 * Track 6e/6f: after a gated submit, synchronously replay GPU-verified hit visits into the expert cache
	 * via `recordGpuDecodeHits` (zero Promise chains / zero allocations, bit-exact hybrid/LRU state).
	 * On a halt, load only the missed layer's experts, write their slots into `routerIdsBuf`, and return
	 * `missVisit >= 0` to resume at its MoE; otherwise return `missVisit = -1` plus the fused `extraToken`.
	 */
	private async settleExpertGate(
		gate: BoundedIndirectGate,
		signal?: AbortSignal,
	): Promise<{ missVisit: number; extraToken: number }> {
		const bounded = this.boundedExperts!;
		const waitStart = performance.now();
		const status = await gate.readStatus();
		for (const hit of status.hits) {
			bounded.recordGpuDecodeHits(this.schedule[hit.visitIdx]!.layerIdx, hit.expertIds);
		}
		if (!status.halted) return { missVisit: -1, extraToken: status.extraToken };
		// Only a halt is a mid-token sync, so readbackCount stays comparable with the readback path.
		bounded.recordReadback(performance.now() - waitStart);
		const mapped = await bounded.ensureAndMapDecode(status.missLayer, status.missExperts, { signal });
		this.device.queue.writeBuffer(this.routerIdsBuf, 0, mapped as Uint32Array<ArrayBuffer>);
		return { missVisit: status.missVisit, extraToken: status.extraToken };
	}

	/**
	 * Verify this WebGPU engine directly against a `training/native/capture.py` `capture.safetensors` fixture:
	 * runs prompt prefill + autoregressive steps and measures exact feature-tap, logit & greedy-token parity.
	 */
	async verifyAgainstCapture(
		captureBytes: Uint8Array,
		promptTokens: number[],
		opts: { maxLogitErr?: number; maxTapErr?: number; maxLogitRelErr?: number; maxTapRelErr?: number } = {},
	): Promise<InklingCaptureParityReport> {
		return this.runExclusive(() => this.runCaptureParity(captureBytes, [...promptTokens], opts));
	}

	private async runCaptureParity(
		captureBytes: Uint8Array,
		promptTokens: number[],
		opts: { maxLogitErr?: number; maxTapErr?: number; maxLogitRelErr?: number; maxTapRelErr?: number },
	): Promise<InklingCaptureParityReport> {
		if (promptTokens.length < 1) throw new RangeError("promptTokens must be non-empty");
		const cap = parseInklingNativeCapture(captureBytes);
		const cfg = this.config;
		const H = cfg.hiddenSize;
		const tapIds = cfg.targetLayerIds;
		if (cap.unpaddedVocab !== cfg.unpaddedVocabSize) {
			throw new RangeError(`Capture vocab (${cap.unpaddedVocab}) != config (${cfg.unpaddedVocabSize})`);
		}
		if (cap.featureWidth !== tapIds.length * H) {
			throw new RangeError(`Capture featureWidth (${cap.featureWidth}) != ${tapIds.length * H}`);
		}

		this.clearState();
		const lastRes = await this.runPrefill(promptTokens, { readLogits: true, captureTaps: true });

		let exactGreedyTokens = 0;
		let worstLogitMaxAbsErr = 0;
		let worstLogitRelErr = 0;
		let worstTapMaxAbsErr = 0;
		let worstTapRelErr = 0;
		const perStep: InklingCaptureParityReport["perStep"] = [];
		const totalGreedy = cap.greedyTokens.length;
		let prevGpuTok = lastRes.nextToken;

		for (let s = 0; s < totalGreedy; s++) {
			const needDetail = s < cap.steps;
			const res = s === 0 ? lastRes : await this.runToken(prevGpuTok, { readLogits: needDetail, captureTaps: needDetail });
			const expTok = cap.greedyTokens[s]!;
			if (res.nextToken === expTok) exactGreedyTokens++;
			prevGpuTok = res.nextToken;

			if (needDetail) {
				let lMax = 0;
				let lRefMax = 1e-12;
				const lOff = s * cap.unpaddedVocab;
				for (let v = 0; v < cap.unpaddedVocab; v++) {
					const rv = cap.logits[lOff + v]!;
					const gv = res.logits![v]!;
					if (!Number.isFinite(gv)) throw new Error(`Non-finite GPU logit at step ${s}, vocab ${v}`);
					const d = Math.abs(gv - rv);
					if (d > lMax) lMax = d;
					if (Math.abs(rv) > lRefMax) lRefMax = Math.abs(rv);
				}
				const lRel = lMax / lRefMax;
				if (lMax > worstLogitMaxAbsErr) worstLogitMaxAbsErr = lMax;
				if (lRel > worstLogitRelErr) worstLogitRelErr = lRel;

				let tMax = 0;
				let tRefMax = 1e-12;
				for (let ti = 0; ti < tapIds.length; ti++) {
					const tapArr = res.taps.get(tapIds[ti]!)!;
					const fOff = (s * tapIds.length + ti) * H;
					for (let d = 0; d < H; d++) {
						const rv = cap.features[fOff + d]!;
						const gv = tapArr[d]!;
						if (!Number.isFinite(gv)) throw new Error(`Non-finite GPU tap at step ${s}, tap ${tapIds[ti]}`);
						const diff = Math.abs(gv - rv);
						if (diff > tMax) tMax = diff;
						if (Math.abs(rv) > tRefMax) tRefMax = Math.abs(rv);
					}
				}
				const tRel = tMax / tRefMax;
				if (tMax > worstTapMaxAbsErr) worstTapMaxAbsErr = tMax;
				if (tRel > worstTapRelErr) worstTapRelErr = tRel;

				perStep.push({
					step: s,
					expectedToken: expTok,
					gpuToken: res.nextToken,
					logitMaxAbsErr: lMax,
					tapMaxAbsErr: tMax,
				});
			}
		}

		const maxLogitErr = opts.maxLogitErr ?? 5e-3;
		const maxTapErr = opts.maxTapErr ?? 5e-3;
		const maxLogitRelErr = opts.maxLogitRelErr ?? 1e-2;
		const maxTapRelErr = opts.maxTapRelErr ?? 1e-2;
		const ok =
			exactGreedyTokens === totalGreedy &&
			worstLogitMaxAbsErr <= maxLogitErr &&
			worstTapMaxAbsErr <= maxTapErr &&
			worstLogitRelErr <= maxLogitRelErr &&
			worstTapRelErr <= maxTapRelErr;
		return {
			ok,
			stepsChecked: cap.steps,
			exactGreedyTokens,
			totalGreedyTokens: totalGreedy,
			worstLogitMaxAbsErr,
			worstLogitRelErr,
			worstTapMaxAbsErr,
			worstTapRelErr,
			perStep,
		};
	}

	/** Release all owned GPU buffers cleanly. */
	destroy(): void {
		if (this.destroyed) return;
		this.destroyed = true;
		this.destroyAbort.abort(new DOMException("InklingRealEngine destroyed", "AbortError"));
		this.stateSnapshots?.destroyAll();
		this.progressiveExperts?.stop();
		this.progressiveExperts = null;
		this.boundedExperts?.stop();
		this.boundedExperts = null;
		this.expertGate2?.destroy();
		this.expertGate2 = null;
		this.expertGate?.destroy();
		this.expertGate = null;
		this.gateSyncedVersions = null;
		this.cpuEmbedUploader?.destroy();
		this.cpuEmbedUploader = null;
		this.pagedCpuEmbed?.destroy();
		this.pagedCpuEmbed = null;
		for (const b of this.ownedBuffers) b.destroy();
		this.ownedBuffers.length = 0;
		this.bindGroupCache.clear();
	}

	// ---- Internal Helpers ----

	private async runExclusive<T>(run: () => Promise<T>): Promise<T> {
		this.assertIdle();
		this.busy = true;
		const prog = this.progressiveExperts;
		if (prog?.pauseGpuUploads) prog.pauseGpuUploads();
		else prog?.pauseBackground();
		try {
			if (this.q4EmbedReady) await this.q4EmbedReady;
			return await run();
		} finally {
			if (prog?.resumeGpuUploads) prog.resumeGpuUploads();
			else prog?.resumeBackground();
			this.busy = false;
		}
	}

	private assertIdle(): void {
		this.assertAlive();
		if (this.busy) throw new Error("InklingRealEngine is already processing a sequence");
	}

	private assertToken(tokenId: number): void {
		if (!Number.isInteger(tokenId) || tokenId < 0 || tokenId >= this.config.vocabSize) {
			throw new RangeError(`tokenId ${tokenId} out of bounds [0, ${this.config.vocabSize})`);
		}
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
			for (const buffer of buffers) buffer.destroy();
			throw error;
		}
	}

	private makeKvBuffers(maxSlots: number): [GPUBuffer, GPUBuffer] {
		const kvHeads = this.config.numKeyValueHeads;
		const sizes = this.kvFormat === "f16"
			? [kvSlotWordsF16(maxSlots, kvHeads) * 4, kvSlotWordsF16(maxSlots, kvHeads) * 4]
			: this.kvFormat === "kv35_hadamard"
				? [kvCombinedWordsKv35(maxSlots, kvHeads) * 4, kvCombinedMetaWordsKv35(maxSlots, kvHeads) * 4]
				: [kvCombinedWordsQ8(maxSlots, kvHeads) * 4, kvCombinedMetaWordsQ8(maxSlots, kvHeads) * 4];
		return this.makeBufferSet(sizes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST) as [GPUBuffer, GPUBuffer];
	}

	private makeAttentionScratch(maxChunks: number): { m: GPUBuffer; l: GPUBuffer; o: GPUBuffer } {
		const heads = this.config.numAttentionHeads;
		const [m, l, o] = this.makeBufferSet(
			[heads * maxChunks * 4, heads * maxChunks * 4, heads * maxChunks * this.config.headDim * 4],
			GPUBufferUsage.STORAGE,
		);
		return { m: m!, l: l!, o: o! };
	}

	/**
	 * Grow every global KV visit to hold `required` positions. Visits are resized one at a time (allocate, copy, wait,
	 * free the old pair), so growing needs one visit's new pair on top of the cache, not a second copy of all of it.
	 */
	private async ensureGlobalPositions(required: number): Promise<void> {
		if (required <= this.allocatedGlobalPositions) return;
		while (required > this.allocatedGlobalPositions) {
			if (!this.globalGrowth) {
				this.globalGrowthEpoch++;
				this.globalGrowth = this.growGlobalPositions(required);
			}
			const growth = this.globalGrowth;
			try {
				await growth;
			} finally {
				if (this.globalGrowth === growth) this.globalGrowth = null;
			}
		}
	}

	private async growGlobalPositions(required: number): Promise<void> {
		const current = this.allocatedGlobalPositions;
		let next = current;
		while (next < required) next += Math.min(next, KV_GROWTH_STEP_POSITIONS, this.maxGlobalPositions - next);
		const maxChunks = Math.max(1, Math.ceil(Math.max(this.config.slidingWindowSize, next) / CHUNK));
		const visits = this.schedule.filter((step) => !step.isSliding).map((step) => this.visitCaches[step.cacheIdx]!);
		const destroyScratch = (s: { m: GPUBuffer; l: GPUBuffer; o: GPUBuffer }) => [s.m, s.l, s.o].forEach((b) => b.destroy());
		let scratch: { m: GPUBuffer; l: GPUBuffer; o: GPUBuffer } | undefined;
		let grown = 0;
		try {
			scratch = await this.inGpuErrorScopes(() => this.makeAttentionScratch(maxChunks), destroyScratch);
			for (; grown < visits.length; grown++) await this.resizeVisitKv(visits[grown]!, next);
		} catch (error) {
			if (scratch) destroyScratch(scratch);
			// Shrinking back in reverse order never holds more than a growth step that already succeeded. If even that
			// fails, destroy the engine rather than leave visits of different sizes.
			let rollbackError: unknown;
			try {
				while (grown > 0 && !this.destroyed) await this.resizeVisitKv(visits[--grown]!, current);
			} catch (undoError) {
				rollbackError = undoError ?? new Error("KV cache rollback failed");
				this.destroy();
			}
			throw kvGrowthError(error, rollbackError, next);
		} finally {
			this.attentionEncoders.clear();
			this.bindGroupCache.clear();
		}
		const retired = [this.attnScratch.m, this.attnScratch.l, this.attnScratch.o];
		for (let i = this.ownedBuffers.length - 1; i >= 0; i--) {
			if (retired.includes(this.ownedBuffers[i]!)) this.ownedBuffers.splice(i, 1);
		}
		retired.forEach((b) => b.destroy());
		this.attnScratch = scratch;
		this.ownedBuffers.push(scratch.m, scratch.l, scratch.o);
		this.allocatedGlobalPositions = next;
	}

	/** Replace one global visit's KV pair with a pair for `slots` positions, keeping the positions both sizes hold. */
	private async resizeVisitKv(vc: GpuVisitCacheResources, slots: number): Promise<void> {
		const pair = await this.inGpuErrorScopes(() => {
			const made = this.makeKvBuffers(slots);
			const enc = this.device.createCommandEncoder();
			enc.copyBufferToBuffer(vc.slotA, 0, made[0], 0, Math.min(vc.slotA.size, made[0].size));
			enc.copyBufferToBuffer(vc.slotB, 0, made[1], 0, Math.min(vc.slotB.size, made[1].size));
			this.device.queue.submit([enc.finish()]);
			return made;
		}, (made) => made.forEach((b) => b.destroy()));
		for (const [old, fresh] of [[vc.slotA, pair[0]], [vc.slotB, pair[1]]] as const) {
			const at = this.ownedBuffers.indexOf(old);
			if (at >= 0) this.ownedBuffers[at] = fresh;
			else this.ownedBuffers.push(fresh);
			old.destroy();
		}
		vc.slotA = pair[0];
		vc.slotB = pair[1];
		vc.slots = slots;
	}

	/** Run `build` inside out-of-memory and validation scopes and wait for the GPU; on any error, `undo` what it made. */
	private async inGpuErrorScopes<T>(build: () => T, undo: (made: T) => void): Promise<T> {
		this.device.pushErrorScope("validation");
		this.device.pushErrorScope("out-of-memory");
		let made: T | undefined;
		let failure: unknown;
		try {
			made = build();
		} catch (error) {
			failure = error;
		}
		try {
			const [outOfMemoryError, validationError] = await Promise.all([
				this.device.popErrorScope(),
				this.device.popErrorScope(),
				this.device.queue.onSubmittedWorkDone(),
			]);
			failure ??= outOfMemoryError ?? validationError ?? undefined;
			if (failure === undefined) this.assertAlive();
		} catch (error) {
			failure ??= error;
		}
		if (failure !== undefined) {
			if (made !== undefined) undo(made);
			throw failure;
		}
		return made!;
	}

	private assertCapacity(count: number): void {
		if (count > this.maxGlobalPositions - this.position) {
			throw new RangeError(`Sequence length ${this.position + count} exceeds maxGlobalPositions ${this.maxGlobalPositions}`);
		}
	}

	private assertAlive(): void {
		if (this.destroyed) throw new Error("InklingRealEngine has already been destroyed");
	}

	private makeStorageBytes(byteLength: number): GPUBuffer {
		const b = this.device.createBuffer({
			size: alignUp4(byteLength),
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
		});
		this.ownedBuffers.push(b);
		return b;
	}

	private makeStorageF32(data: Float32Array): GPUBuffer {
		const b = this.makeStorageBytes(data.byteLength);
		this.device.queue.writeBuffer(b, 0, toArrayBuffer(data));
		return b;
	}

	private makeStorageU8(data: Uint8Array): GPUBuffer {
		const ab = new ArrayBuffer(alignUp4(data.byteLength));
		new Uint8Array(ab).set(data);
		const b = this.makeStorageBytes(ab.byteLength);
		this.device.queue.writeBuffer(b, 0, ab);
		return b;
	}

	private makeUniformEmpty(byteLength: number): GPUBuffer {
		const b = this.device.createBuffer({
			size: Math.max(16, alignUp4(byteLength)),
			usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
		});
		this.ownedBuffers.push(b);
		return b;
	}

	private makeUniformAb(ab: ArrayBuffer): GPUBuffer {
		const b = this.makeUniformEmpty(ab.byteLength);
		this.device.queue.writeBuffer(b, 0, ab);
		return b;
	}

	/**
	 * Reuse bind groups across tokens (default on). Every bind group in a decode step references persistent buffers
	 * (weights, per-visit caches, cached uniforms), so the same few thousand groups recur on every token; creating them
	 * afresh costs one createBindGroup + getBindGroupLayout per dispatch per token on the CPU.
	 */
	cacheBindGroups = true;
	/** Time each decode token on the GPU (timestamp query + resolve + readback). Off saves that per-token work. */
	timeTokens = true;
	/**
	 * Benchmark only: skip every dispatch issued while one of these stages is current (unprofiled shared pass only).
	 * Outputs become garbage but every buffer stays valid, so a pipelined decode with fixed length and no stop tokens
	 * measures each stage's true in-pass cost by difference. Null or empty (default) changes nothing.
	 */
	debugAblateStages: ReadonlySet<InklingGpuStage> | null = null;
	/** Compute passes opened by the most recent token (diagnostics). */
	lastTokenPasses = 0;
	/** Compute dispatches issued by the most recent token (diagnostics). */
	lastTokenDispatches = 0;
	/** CPU milliseconds spent encoding the most recent token up to queue.submit (diagnostics). */
	lastEncodeMs = 0;
	/**
	 * Submits per serially decoded token (one that is read back before the next is encoded, e.g. CPU-embed decode).
	 * With more than one, the token's visits are split into this many command buffers and each is submitted as soon
	 * as it is encoded, so the GPU starts on the first visits while later ones are still being encoded and
	 * translated. The commands are identical, so outputs are unchanged. Prompt tokens and GPU-feedback steps
	 * already queue back to back and always use one submit. Default 4: on the 16 GB pack (CPU embed, serial decode)
	 * 4 submits beat 1 in 5/5 paired rounds on an M5 Max (wall 16.8 -> 15.8 ms/token); 8+ adds more gaps than it hides.
	 */
	serialSubmitChunks = 4;
	/** Command-buffer submits used to encode the most recent token, including progressive expert readbacks. */
	lastTokenSubmits = 0;
	/** Track 6e GPU expert gate on bounded decode (see `InklingRealEngineOptions.boundedIndirectGate`); safe to flip between tokens. */
	boundedIndirectGate = false;
	/** Indirect dispatches the gate issued for the most recent token, across resumes (Dawn validates each one). */
	lastTokenIndirectDispatches = 0;
	private expertGate: BoundedIndirectGate | null = null;
	private expertGate2: BoundedIndirectGate | null = null;
	private gateSyncedVersions: Int32Array | null = null;
	private readonly bindGroupCache = new Map<GPUComputePipeline, Map<string, GPUBindGroup>>();
	private readonly bufferIds = new WeakMap<GPUBuffer, number>();
	private nextBufferId = 1;
	private static readonly MAX_CACHED_GROUPS_PER_PIPELINE = 8192;

	/** Number of cached bind groups (for leak checks: must stop growing after the first token at a given shape). */
	get bindGroupCacheSize(): number {
		let n = 0;
		for (const m of this.bindGroupCache.values()) n += m.size;
		return n;
	}

	private attentionEncodersFor(step: VisitStepSpec, vc: GpuVisitCacheResources, lw: GpuLayerResources) {
		let encoders = this.attentionEncoders.get(step);
		if (encoders) return encoders;
		const cfg = this.config;
		const prepBindings = {
			params: vc.prepParamsBuf,
			inAct: this.prepInActBuf,
			scales: lw.prepScalesBuf,
			qOut: this.qPreppedBuf,
			rOut: this.rPreppedBuf,
			slotA: vc.slotA,
			slotB: vc.slotB,
		};
		const attnBindings = {
			params: vc.attnParamsBuf,
			q: this.qPreppedBuf,
			r: this.rPreppedBuf,
			relTable: lw.relTableBuf,
			sinks: this.attnProjOut.sink,
			gate: this.attnProjOut.gate,
			slotA: vc.slotA,
			slotB: vc.slotB,
			scratch: this.attnScratch,
			out: this.attnOutBuf,
		};
		encoders = this.kv35Pipes
			? {
					prep: inklingPrepKv35Call(this.device, this.kv35Pipes, prepBindings, cfg.numAttentionHeads, cfg.numKeyValueHeads),
					sdpa: inklingAttentionKv35Encoder(this.device, this.kv35Pipes, attnBindings, cfg.numKeyValueHeads),
				}
			: {
					prep: inklingPrepCall(this.device, this.attnPipes!, prepBindings, cfg.numAttentionHeads, cfg.numKeyValueHeads),
					sdpa: inklingAttentionEncoder(this.device, this.attnPipes!, attnBindings, cfg.numKeyValueHeads),
				};
		this.attentionEncoders.set(step, encoders);
		return encoders;
	}

	private bufferId(b: GPUBuffer): number {
		let id = this.bufferIds.get(b);
		if (id === undefined) {
			id = this.nextBufferId++;
			this.bufferIds.set(b, id);
		}
		return id;
	}

	private bg(pipeline: GPUComputePipeline, entries: Array<[number, GPUBuffer | GpuSliceBinding]>): GPUBindGroup {
		const create = () =>
			this.device.createBindGroup({
				layout: pipeline.getBindGroupLayout(0),
				entries: entries.map(([binding, res]) => ({
					binding,
					resource: "buffer" in res ? res : { buffer: res },
				})),
			});
		if (!this.cacheBindGroups) return create();
		let byPipeline = this.bindGroupCache.get(pipeline);
		if (!byPipeline) {
			byPipeline = new Map();
			this.bindGroupCache.set(pipeline, byPipeline);
		}
		let key = "";
		for (const [binding, res] of entries) {
			key += "buffer" in res
				? `${binding}:${this.bufferId(res.buffer)}:${res.offset}:${res.size};`
				: `${binding}:${this.bufferId(res)};`;
		}
		let group = byPipeline.get(key);
		if (!group) {
			// Bounded: a binding that varied every token would otherwise grow the cache without limit.
			if (byPipeline.size >= InklingRealEngine.MAX_CACHED_GROUPS_PER_PIPELINE) byPipeline.clear();
			group = create();
			byPipeline.set(key, group);
		}
		return group;
	}

	private getDepthMixUniform(numBlocks: number, boundary: boolean, applyNorm: boolean): GPUBuffer {
		const flags = (boundary ? 4 : 0) | (applyNorm ? 1 : 0);
		const key = numBlocks * 8 + flags;
		let b = this.depthMixUniforms.get(key);
		if (!b) {
			b = this.makeUniformAb(makeU32UniformAb([numBlocks, this.config.hiddenSize, flags, 0, 0, 0, 0, 0]));
			this.depthMixUniforms.set(key, b);
		}
		return b;
	}

	/** Uniform for COPY_FILL_VEC4_WGSL; byte counts and offsets must be multiples of 16. */
	private getCopyFillUniform(bytes: number, srcOffBytes: number, dstOffBytes: number, fill: boolean): GPUBuffer {
		if (bytes % 16 !== 0 || srcOffBytes % 16 !== 0 || dstOffBytes % 16 !== 0) {
			throw new RangeError("In-pass copies need 16-byte aligned sizes and offsets");
		}
		const key = `${bytes}:${srcOffBytes}:${dstOffBytes}:${fill ? 1 : 0}`;
		let b = this.copyFillUniforms.get(key);
		if (!b) {
			b = this.makeUniformAb(makeU32UniformAb([bytes / 16, srcOffBytes / 16, dstOffBytes / 16, fill ? 1 : 0]));
			this.copyFillUniforms.set(key, b);
		}
		return b;
	}

	private getAttnResUniform(numStates: number, numQueries: number, applyOutNorm: boolean): GPUBuffer {
		const key = `${numStates}:${numQueries}:${applyOutNorm ? 1 : 0}`;
		let b = this.attnResUniforms.get(key);
		if (!b) {
			b = this.makeUniformAb(attnResParams(numStates, numQueries, this.config.hiddenSize, applyOutNorm));
			this.attnResUniforms.set(key, b);
		}
		return b;
	}

	private getCrossPassUniform(numStates: number): GPUBuffer {
		let b = this.crossPassUniforms.get(numStates);
		if (!b) {
			const ab = new ArrayBuffer(16);
			const numLoop = this.config.loopEnd - this.config.loopStart;
			new Uint32Array(ab, 0, 3).set([numStates, numLoop * 4, this.config.hiddenSize]);
			new Float32Array(ab, 12, 1)[0] = this.config.rmsNormEps;
			b = this.makeUniformAb(ab);
			this.crossPassUniforms.set(numStates, b);
		}
		return b;
	}

	private getMsgPrepUniform(numGates: number, sharedH: number, mOffset: number): GPUBuffer {
		const key = `${numGates}:${sharedH}:${mOffset}`;
		let b = this.msgPrepUniforms.get(key);
		if (!b) {
			const ab = new ArrayBuffer(32);
			const bf16Round = this.messageGateDownPolicy === "stored_bf16" ? 1 : 0;
			new Uint32Array(ab, 0, 5).set([numGates, this.config.hiddenSize, sharedH, bf16Round, mOffset]);
			new Float32Array(ab, 20, 1)[0] = this.config.rmsNormEps;
			b = this.makeUniformAb(ab);
			this.msgPrepUniforms.set(key, b);
		}
		return b;
	}

	private getMsgDownUniform(numGates: number): GPUBuffer {
		let b = this.msgDownUniforms.get(numGates);
		if (!b) {
			b = this.makeUniformAb(makeU32UniformAb([numGates, this.config.gateRank, 2 * this.config.hiddenSize, 0]));
			this.msgDownUniforms.set(numGates, b);
		}
		return b;
	}

	private getMsgUpUniform(
		numGates: number,
		sharedH: number,
		mOffset: number,
		forgetU32Off: number,
		gainU32Off: number,
	): GPUBuffer {
		const key = `${numGates}:${sharedH}:${mOffset}:${forgetU32Off}:${gainU32Off}`;
		let b = this.msgUpUniforms.get(key);
		if (!b) {
			const wgsPerGate = Math.ceil(this.config.hiddenSize / 128);
			b = this.makeUniformAb(
				makeU32UniformAb([
					numGates,
					this.config.hiddenSize,
					this.config.gateRank,
					sharedH,
					mOffset,
					forgetU32Off,
					gainU32Off,
					wgsPerGate,
				]),
			);
			this.msgUpUniforms.set(key, b);
		}
		return b;
	}

	private getMsgPostUniform(numGates: number, sharedNorm: number): GPUBuffer {
		const key = `${numGates}:${sharedNorm}`;
		let b = this.msgPostUniforms.get(key);
		if (!b) {
			const ab = new ArrayBuffer(32);
			const wgsPerGate = Math.ceil(this.config.hiddenSize / 128);
			new Uint32Array(ab, 0, 5).set([numGates, this.config.hiddenSize, wgsPerGate, sharedNorm, 0]);
			new Float32Array(ab, 20, 1)[0] = this.config.rmsNormEps;
			b = this.makeUniformAb(ab);
			this.msgPostUniforms.set(key, b);
		}
		return b;
	}

	private getFusedTailUniform(
		numBlocks: number,
		numQueries: number,
		applyNorm: boolean,
		isBoundary: boolean,
		skipSconv: boolean,
	): GPUBuffer {
		const key = `${numBlocks}:${numQueries}:${applyNorm ? 1 : 0}:${isBoundary ? 1 : 0}:${skipSconv ? 1 : 0}`;
		let b = this.fusedTailUniforms.get(key);
		if (!b) {
			b = this.makeUniformAb(
				depthMixConvTailMultiQParams({
					numBlocks,
					numQueries,
					hidden: this.config.hiddenSize,
					applyNorm,
					sharedNorm: false,
					isBoundary,
					normIsBf16: false,
					skipSconv,
					writeBlockIdx: numBlocks,
					eps: this.config.rmsNormEps,
				}),
			);
			this.fusedTailUniforms.set(key, b);
		}
		return b;
	}

	private getCrossPassCachedUniform(startBlock: number, numCachedBlocks: number): GPUBuffer {
		const key = `${startBlock}:${numCachedBlocks}`;
		let b = this.crossPassCachedUniforms.get(key);
		if (!b) {
			const numLoop = this.config.loopEnd - this.config.loopStart;
			b = this.makeUniformAb(
				crossPassMessagesCachedParams(
					startBlock,
					numCachedBlocks,
					numLoop * 4,
					this.config.hiddenSize,
					this.config.rmsNormEps,
				),
			);
			this.crossPassCachedUniforms.set(key, b);
		}
		return b;
	}

	private getMsgDownFusedUniform(numGates: number, sharedH: boolean, mOffset: number): GPUBuffer {
		const key = `${numGates}:${sharedH ? 1 : 0}:${mOffset}`;
		let b = this.msgDownFusedUniforms.get(key);
		if (!b) {
			b = this.makeUniformAb(
				msgGateDownFusedNormParams({
					numGates,
					hidden: this.config.hiddenSize,
					gateRank: this.config.gateRank,
					sharedH,
					bf16RoundInput: this.messageGateDownPolicy === "stored_bf16",
					mOffset,
					eps: this.config.rmsNormEps,
				}),
			);
			this.msgDownFusedUniforms.set(key, b);
		}
		return b;
	}

	private getMsgPostVec4Uniform(numGates: number, sharedNorm: boolean): GPUBuffer {
		const key = `${numGates}:${sharedNorm ? 1 : 0}`;
		let b = this.msgPostVec4Uniforms.get(key);
		if (!b) {
			const wgsPerGate = Math.ceil(this.config.hiddenSize / 128);
			b = this.makeUniformAb(
				msgGatePostNormVec4Params(numGates, this.config.hiddenSize, sharedNorm, wgsPerGate, this.config.rmsNormEps),
			);
			this.msgPostVec4Uniforms.set(key, b);
		}
		return b;
	}
}
