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

import type { InklingVoiceFork, InklingVoiceForkOptions } from "./inkling-real-voice-fork.ts";
import {
	decodeBf16ToF32,
	extractInklingMessageQueries,
	fetchSafetensorsHeader,
	parseInklingQuantConfig,
	parseSafetensorsBuffer,
	planSafetensorsGpuBanks,
	readExactSafetensorsRangeBody,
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
import type {
	FixedExpertSubsetPinInput,
	ResolvedFixedExpertSubsetIdentity,
} from "../expert-subset.ts";
import type { OpenPack } from "../loader/inkling-opfs-store.ts";
import type {
	BoundedExpertCacheStats,
	BoundedExpertChoiceTraceCapture,
	BoundedExpertChoiceTraceOptions,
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
	Q4EmbedRowUploader,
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
import {
	KV35_LONG_SCAN_MIN_POSITIONS,
	createInklingKv35LongScanPipelines,
	kv35MultiAttnParams,
	kv35MultiAttnParamsBytes,
	kv35SharedChunk,
} from "../kv/inkling-kv35-multi.ts";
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
	Q4_MATVEC_MAX_INPUTS,
	Q4_MATVEC_SHX_MAX_INPUTS,
	Q4_MATVEC_SHX_ROWS_PER_WG,
	q4MatvecRowsParams,
	q4MatvecRowsShXParams,
	q4MatvecRowsShXWorkgroups,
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
import { InklingHeadPreview } from "../webgpu/inkling-head-preview.ts";
import { nvfp4ExpertScales } from "../webgpu/fp-formats.ts";
import { SAMPLE_PARAMS_BYTES, compileSampledPipeline, sampleParams, sampledRealArgmaxPass1WGSL, sampledSpecTreeArgmaxPass1WGSL, snapshotSampling, writeSampleParams, type InklingSampling } from "../webgpu/inkling-sampling.ts";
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
import { createQ25Compact19StreamingPipelines } from "../quant/inkling-q25-compact19.ts";
import { createQ25Compact20StreamingPipelines } from "../quant/inkling-q25-compact20.ts";
import {
	cptcCodecsShareTable,
	cptcCodecSupportsLut4096,
	createCptcLut4096Buffer,
	createCptcPairLutBuffer,
	createCptcStreamingPipelines,
	cptcStreamingDispatch,
	snapshotCptcCodec,
	type CptcCodecSpec,
} from "../quant/inkling-cptc.ts";
import {
	createTrellisCodebookBuffer,
	createTrellisKStepPipelines,
	trellisDownWorkgroupsX,
	trellisGateUpWorkgroupsX,
	trellisK1PlanUniform,
	trellisLayerMetaOffsets,
	type TrellisCodebookConfig,
	type TrellisKStepPipelines,
} from "../quant/inkling-trellis-vhash.ts";
import { EarlyExperts, REDO_STRIDE } from "../webgpu/inkling-early-experts.ts";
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
	REAL_PREFILL_COPY_KV35_SLOTS_WGSL,
	prefillTreeStageLayout,
	type BoundedSuperBatchChunk,
	type InklingRealPrefillHost,
	type PrefillFinalHidden,
	type PrefillFusedAttnStarts,
	type PrefillTreeStageLayout,
	type PrefillTreeVerifyContext,
} from "./inkling-real-prefill.ts";
import {
	DFLASH_TREE_ACCEPT_STATE_U32S,
	DFLASH_TREE_MAX_WIDTH,
	DFLASH_TREE_META_U32S,
	DFLASH_TREE_ROOT_PARENT,
	dflashTreeChooseParams,
	packDFlashTreeMetaCpu,
} from "../webgpu/inkling-dflash-tree.ts";
import { kv35TreeAttnSpan, kv35TreeSharedChunk } from "../kv/inkling-kv35-tree-attention.ts";
import {
	SPEC_ARGMAX_CHUNKS,
	SPEC_ARGMAX_PASS1_WG_WGSL,
	SPEC_ARGMAX_PASS1_WGSL,
	specArgmaxParams,
} from "../webgpu/inkling-spec-verify.ts";
import type {
	InklingVerifyTreeInput,
	InklingVerifyTreeOptions,
	InklingVerifyTreeResult,
} from "./inkling-spec-engine.ts";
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
 * Smaller global KV growth step when bounded experts are active (8 GB unified-memory laptops): stepping by 1,024
 * positions (`7.00 MiB` per step on 8 KV35 global visits) avoids doubling `2048 -> 4096` (`+14.00 MiB`) on 2.4K
 * contexts or `4096 -> 8192` (`+28.00 MiB`) on 4.5K contexts, saving `-7.00 MiB` peak VRAM at 2.4K (0-ULP exact).
 */
const KV_GROWTH_STEP_POSITIONS_BOUNDED = 1024;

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
	 * BF16-ulp noise floor on teacher-forced top-1). Default false. A capped `fromPack` engine loaded without
	 * `boundedIndirectGate` decodes serially, so it skips the table and quantizes only the rows it uses, to the same bits.
	 */
	gpuQ4Embed?: boolean;
	/**
	 * Track 6m: Keep `embedPlacement: "cpu"` rows in a bounded lazy-slab OPFS-backed LRU cache on `fromPack`
	 * (default `true` whenever local OPFS or explicitly enabled, unless `gpuQ4Embed` builds its table). Pass `false` for legacy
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
	 * From 16,384 positions on, global KV35 visits use the spec engine's shared-decode scan, which reads a long chat
	 * faster (default `true`; needs subgroups of exactly 32 lanes). Sums run in another order, so logits can differ in
	 * the last bits; `false` keeps the single-token kernels at every length (A/B).
	 */
	kv35SharedAttention?: boolean;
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
	 * - `"cptc"`: pre-quantized Balin CPTC K=2 trellis-coded experts (`inkling-cptc.ts`, `fromPack` only).
	 * Through `fromUrl` each native expert tensor streams through a staging buffer into its low-bit format and is never
	 * resident; `releaseQuantizedSources: false` plans them into the banks and re-quantizes in place instead.
	 */
	moeFormat?: "native" | "q3" | "q25" | "mixed" | "cptc" | "trellis";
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
	/**
	 * First zero-based schedule visit eligible for GPU expert checks when boundedIndirectGate is on.
	 * Earlier visits use direct readbacks. Default 0 (full gate). A later start requires serial decode
	 * because a chained successor must be guarded from its first dispatch. Use 42 for Mini's last six visits.
	 */
	boundedGateStartVisit?: number;
	/**
	 * On bounded-expert decode, run a capped layer's experts while the CPU reads the router's picks, then redo only the
	 * picks that were not loaded. Same outputs and cache state as waiting first. Needs streaming Q3 or Q25 experts. Default true.
	 */
	earlyExperts?: boolean;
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
	/**
	 * `fromPack` with a Q4 head:
	 * - `true`: build the shared 42.74 MiB RaBitQ preview table and accelerate target greedy/batch/sampled head selection.
	 * - `"table-only"`: build ONLY the shared 42.74 MiB RaBitQ preview table for drafters (`getHeadPreviewTable()`),
	 *   keeping target decode/verify/sampling 100% exact Q4 with zero target shortlist dispatches.
	 * Default `false`.
	 */
	headPreview?: boolean | "table-only";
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
	 * Track 6c: Max tokens grouped into one phase-grouped layer-major bounded prefill super-batch
	 * (default 2048, clamped to <= 256 MiB transient GPU state; set 0 to force chunk-by-chunk prefill).
	 */
	boundedPrefillSuperBatchTokens?: number;
	/** Opt-in digest-pinned per-layer fixed expert subset binding (#27947; null/omitted = full model). */
	expertSubset?: FixedExpertSubsetPinInput | null;
	/**
	 * Opt-in all-layer 19-bit Q25 pair packing on `fromPack` (`2,612,736 B/expert`, −4.55% GPU VRAM inside the
	 * same fixed `maxExpertGpuBytes` budget) with on-GPU repacking from existing Q25 packs (default `false`).
	 */
	compact19Q25?: boolean;
	/**
	 * Opt-in `compact20` Q25 on `fromPack` (`2,489,344 B/expert`, −9.05% GPU VRAM): 20 B/group plus a 512 B f16 scale
	 * palette per expert plane, GPU-repacked from existing Q25 packs. Batched prefill and `verify` use the compact20
	 * prefill kernels (default `false`).
	 */
	compact20Q25?: boolean;
	/**
	 * Opt-in 0-ULP tuned Q25 K=1 streaming geometry (`gateUp` T=64 L=4, `down` T=128 L=2 with
	 * strict two-accumulator `exactL4Order` matching L=4 bit-for-bit; default `false`).
	 */
	q25DownL2?: boolean;
	/**
	 * Opt-in sequential-row TILE_M=3 Q25 MoE kernels for batched chunks below 64 tokens (`verify` and short prompt
	 * tails); see `q25SmallTSeqH` in `inkling-real-prefill.ts`. Defaults to `smallTFastPath` (or `false`).
	 */
	q25SmallTSeqH?: boolean;
	/**
	 * Opt-in small-T (`T <= 8`) batched prefill / `verify` fast path: enables small-T Q3A dense/fused-attention,
	 * KV35 Multi attention, parallel-H MsgUp, and shared-X single-pass multi-row Q4 head (`T >= 2`, up to 8 rows/pass),
	 * plus `smallTQ3AF16ShX`, `q25SeqHM2F16ShX`, and `q25SmallTSeqH` unless individually set to `false`.
	 * Default `false` (preserves the 0-ULP default path).
	 */
	smallTFastPath?: boolean;
	/**
	 * Opt-in upgrade for `smallTFastPath` Q3A dense & fused-attention to shared-X FP16-ALU kernels when supported.
	 * Defaults to `smallTFastPath` (or `false`).
	 */
	smallTQ3AF16ShX?: boolean;
	/**
	 * Opt-in shared-X FP16-ALU TILE_M=2 Q25 seqH MoE kernel for small `T < 64` when supported.
	 * Defaults to `smallTFastPath` (or `false`).
	 */
	q25SeqHM2F16ShX?: boolean;
	/**
	 * Opt-in per-load startup storage-to-device upload rate cap in bytes/sec (positive finite number, e.g. `48 * 1024 * 1024`).
	 * Applies ONLY during `fromPack` until engine ready; live expert misses run unpaced (#22621).
	 */
	startupUploadBytesPerSec?: number;
	onProgress?: (info: { phase: string; loadedBytes: number; totalBytes: number; percent: number }) => void;
	onProgressiveProgress?: (info: ProgressiveExpertProgress) => void;
}

/** Routed-expert storage: published NVFP4/MXFP8, GPU re-quantized Q3_G64/Q25_G64/mixed, or pre-quantized CPTC K=2. */
export type InklingExpertFormat = "native" | "q3" | "q25" | "mixed" | "cptc" | "trellis";

/** Quantized dense projection formats: Q8/Q6/Q4 G64 (`inkling-dense-quant.ts`) or MSE-clipped Q3 G64. */
export type InklingDenseFormat = DenseQuantStorageFormat | "q3a" | "q3s";

/** Q3 layers of the `balanced-9.3gib` plan (inference/quant/inkling-mixed-moe-quant.ts), the default `mixedQ3Layers`. */
function balancedQ3Layers(): number[] {
	return planInklingMixedQuantization("balanced-9.3gib").layers.filter((l) => l.w13Precision === "q3").map((l) => l.layerIdx);
}

export type InklingGpuStage =
	"embed" | "loopMessages" | "attentionInput" | "attention" | "depthMix" | "router" | "experts" | "mlpConvolution" | "output";

export interface InklingStepOptions {
	/** Prefill only: checked between prompt tokens, so a cancelled request stops reading its prompt. */
	signal?: AbortSignal;
	/** Optional battery-aware GPU pacing (caps prefill chunk width and inserts abortable cooldowns between drained chunks). */
	pacing?: InklingGpuPacing;
	profileStages?: boolean;
	readLogits?: boolean;
	captureTaps?: boolean;
	/**
	 * Optional early notification for a single projected frame (`forwardToken` / final `prefill` token).
	 * Delivers an owned `Float32Array` copy of the final hidden state (`logicalVisits(config)`, e.g. 48) as soon
	 * as the transformer body finishes on the GPU while vocabulary projection (`unembed` + argmax + logits readback)
	 * executes in flight (#21867). Paths that cannot split (e.g. GPU-gated bounded decode or head preview) retain
	 * the single-submit path and deliver the owned vector once the frame settles. Must not call the engine reentrantly.
	 */
	onFinalTap?: (hidden: Float32Array) => void;
}

export interface InklingPrefillGpuChunkTaps {
	/**
	 * Caller-owned GPU buffers (`STORAGE`, sized at least `H * 4` bytes each; up to `REAL_PREFILL_MAX_CHUNK * H * 4`
	 * bytes to preserve default batched prefill chunking) keyed by logical visit ID in `0..logicalVisits(config)`.
	 * Snapshotted synchronously before `prefill()` awaits; must not alias engine buffers or each other.
	 */
	tapOutputs: ReadonlyMap<number, GPUBuffer>;
	/**
	 * Invoked after each submitted piece of the prompt (each batched chunk, each 1-token leftover, and the final token),
	 * in exact prompt order, before the next piece overwrites `tapOutputs`. Must not call the engine reentrantly.
	 */
	onChunk: (rows: number, startPos: number) => void | Promise<void>;
}

export interface InklingPrefillOptions extends InklingStepOptions {
	/**
	 * Optional GPU-resident hidden-state tap capture across every fed prompt token (batched chunks, 1-token leftovers,
	 * and the final token) for speculative drafting context commit. Disables multi-chunk `superPlan` batching while
	 * active. Default omitted: 0-ULP unchanged prefill path.
	 */
	gpuChunkTaps?: InklingPrefillGpuChunkTaps;
}

interface InternalInklingStepOptions extends InklingStepOptions {
	gpuTapOutputs?: ReadonlyMap<number, GPUBuffer>;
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
	 * Tokens appended to the cache, in order, starting with the input anchor if any step ran.
	 * An abort between readbacks can leave up to two steps whose predictions were never emitted.
	 */
	fedTokenIds: number[];
	/**
	 * Pass this token to the next `decodeStream` call to continue. When the two arrays have equal length,
	 * it is the last emitted token (or the original anchor if no step ran). When `fedTokenIds` is longer,
	 * first deliver the pending predictions in order: `...fedTokenIds.slice(tokenIds.length + 1), nextAnchor`.
	 */
	nextAnchor: number;
	/** "stop": a stop id was emitted; "callback": onToken returned false; "aborted": signal fired; "length": limit reached. */
	stopReason: "stop" | "callback" | "aborted" | "length";
	/** True when this decode stream ran with GPU-feedback pipelining; false when serial. */
	pipelined?: boolean;
	wallMs: number;
	gpuMs: number | null;
	tokensPerSecond: number | null;
}

/** Most drafts one `verify` call checks; the anchor makes it one more row. */
export const INKLING_VERIFY_MAX_DRAFTS = 15;

export interface InklingVerifyOptions {
	signal?: AbortSignal;
	/**
	 * Optional caller-owned GPU buffers keyed by logical visit ID (`0..logicalVisits(config)`), each sized at least
	 * `(drafts.length + 1) * hiddenSize * 4` bytes with `GPUBufferUsage.STORAGE`. Snapshotted synchronously before any
	 * `await`; must not alias engine buffers (including `verifyCache.rows` even at the final visit) or each other.
	 * Written during the initial batched verify pass and preserved across rollback / snapshot replay.
	 */
	tapOutputs?: ReadonlyMap<number, GPUBuffer>;
	/** Optional turn-end token ID (0 = disabled): accept no draft after a pick equal to `turnEndTokenId` so trailing post-turn drafts never enter KV. */
	turnEndTokenId?: number;
}

export interface InklingRealDrafterBindings {
	/** Target-owned GPU BF16 `model.llm.embed.weight` slice when `embedPlacement === "gpu"`, else `null` (use `copyBf16EmbedRowToGpu` with a two-row anchor buffer). */
	embed: { buffer: GPUBuffer; offset: number; size: number } | null;
	/** True when `copyBf16EmbedRowToGpu()` can supply individual BF16 embed rows on demand (paged or eager CPU BF16 embeddings). */
	supportsTwoRowAnchorEmbed: boolean;
	/** Target-owned Q4_G64 unembed over the unpadded vocabulary when `lmHeadFormat === "q4"`, else `null`. */
	unembedQ4: {
		format: "q4_g64";
		lo4: { buffer: GPUBuffer; offset: number; size: number };
		meta: { buffer: GPUBuffer; offset: number; size: number };
	} | null;
	/** Optional borrowed RaBitQ head preview table (`getHeadPreviewTable()`). */
	headPreviewTable: GPUBuffer | null;
	/** Optional borrowed disjoint-lifetime `verify_logits` scratch buffer (`getVerifyLogitsScratch()`). */
	logitsScratch: GPUBuffer | null;
}

function snapshotCallerTapOutputs(
	tapOutputs: ReadonlyMap<number, GPUBuffer> | undefined,
	totalVisits: number,
	minBytes: number,
	maxBind: number | undefined,
): Map<number, GPUBuffer> | null {
	if (tapOutputs === undefined) return null;
	if (
		tapOutputs === null ||
		typeof tapOutputs !== "object" ||
		typeof (tapOutputs as ReadonlyMap<number, GPUBuffer>)[Symbol.iterator] !== "function"
	) {
		throw new TypeError("tapOutputs must be a ReadonlyMap<number, GPUBuffer>");
	}
	const snapshot = new Map<number, GPUBuffer>();
	const seen = new Set<GPUBuffer>();
	for (const entry of tapOutputs) {
		if (!Array.isArray(entry) || entry.length < 2) {
			throw new TypeError("tapOutputs must yield [visitId, GPUBuffer] entries");
		}
		const [visitId, buf] = entry as [number, GPUBuffer];
		if (!Number.isInteger(visitId) || visitId < 0 || visitId > totalVisits) {
			throw new RangeError(`tapOutputs visit id (${visitId}) must be an integer in 0..${totalVisits}`);
		}
		if (!buf || typeof buf !== "object" || typeof buf.size !== "number") {
			throw new TypeError(`tapOutputs[${visitId}] must be a GPUBuffer`);
		}
		if (seen.has(buf)) {
			throw new RangeError(`tapOutputs[${visitId}] buffer duplicates another tapOutputs destination`);
		}
		if (buf.size < minBytes) {
			throw new RangeError(`tapOutputs[${visitId}] buffer (${buf.size} B) smaller than required ${minBytes} B`);
		}
		if (typeof buf.usage === "number" && (buf.usage & GPUBufferUsage.STORAGE) === 0) {
			throw new RangeError(`tapOutputs[${visitId}] buffer requires GPUBufferUsage.STORAGE`);
		}
		if (typeof maxBind === "number" && minBytes > maxBind) {
			throw new RangeError(`tapOutputs required size (${minBytes} B) exceeds maxStorageBufferBindingSize (${maxBind} B)`);
		}
		seen.add(buf);
		snapshot.set(visitId, buf);
	}
	return snapshot;
}

export interface InklingVerifyResult {
	/** Greedy pick after the anchor (`picks[0]`) and after each draft (`picks[i + 1]` follows `drafts[i]`). */
	picks: number[];
	/** Leading drafts equal to the pick before them. The cache now ends with the anchor and these drafts. */
	accepted: number;
	/** `picks[accepted]`: the newest token, not yet fed into the cache. Pass it as the next anchor. */
	nextAnchor: number;
}

export interface InklingRealVerifyTreeOptions extends InklingVerifyTreeOptions {
	/** Stop accepting children at this pick, leaving it as the next anchor (0 disables). */
	turnEndTokenId?: number;
	/**
	 * The paged path submits draft commands before loading embeddings. Later errors or
	 * cancellation can leave these commands submitted, without committing either cache.
	 * Only the target and drafter commits share the final submission.
	 */
	preCommandBuffers?: readonly GPUCommandBuffer[];
	/**
	 * Optional CPU token IDs matching `tree.tokens[0..tree.width-1]` for GPU tree inputs.
	 * When provided (e.g., after `drafter.draftTree()`), skips the 4*W+4 byte GPU->CPU readback
	 * needed to upload CPU-paged embeddings on 16 GB packs. Must not be set on CPU tree inputs.
	 */
	readonly tokenIdsHint?: readonly number[];
	/**
	 * Optional caller-owned GPU tap output buffers keyed by logical visit ID (`0..logicalVisits(config)`),
	 * sized at least `width * hiddenSize * 4` bytes with `GPUBufferUsage.STORAGE`. Cannot be combined with
	 * `gpuTreeTapCommit` or `readTaps`.
	 */
	tapOutputs?: ReadonlyMap<number, GPUBuffer>;
	/**
	 * When `true` on GPU-buffer tree inputs without `tokenIdsHint`, accept any GPU-selected width
	 * `1 <= meta[8] <= tree.width` (as produced by `DF2_TREE_BUILD_ADAPTIVE_WGSL`), verify only the
	 * leading `meta[8]` tree rows, and return `width: meta[8]`. Default `false` (require exact `tree.width`).
	 */
	acceptAdaptiveWidth?: boolean;
}

const REAL_TREE_META_UNIFORM_BYTES = 48;
const ZERO_TREE_TOKENS_U32 = new Uint32Array(DFLASH_TREE_MAX_WIDTH);

function asAbortSignal(sig?: Pick<AbortSignal, "throwIfAborted">): AbortSignal | undefined {
	if (!sig) return undefined;
	return typeof (sig as AbortSignal).addEventListener === "function" && typeof (sig as AbortSignal).aborted === "boolean"
		? (sig as AbortSignal)
		: undefined;
}

function packRealTreeMetaUniform(meta: Uint32Array): ArrayBuffer {
	const ab = new ArrayBuffer(REAL_TREE_META_UNIFORM_BYTES);
	new Uint32Array(ab, 0, DFLASH_TREE_META_U32S).set(meta.subarray(0, DFLASH_TREE_META_U32S));
	return ab;
}

type ParsedRealVerifyTreeInput =
	| { mode: "cpu"; width: number; tokenIds: Uint32Array; parents: Uint32Array; metaUniform: ArrayBuffer }
	| {
			mode: "gpu";
			width: number;
			tokens: GPUBuffer;
			parents: GPUBuffer;
			meta: GPUBuffer;
			tokenIdsHint: number[] | null;
	  };

function validateRealVerifyTreeInput(
	tree: InklingVerifyTreeInput,
	vocabSize: number,
	rawTokenIdsHint?: readonly number[],
): ParsedRealVerifyTreeInput {
	if (!tree || typeof tree !== "object") {
		throw new TypeError("forwardVerifyTree input must be an object");
	}
	if (!Number.isInteger(vocabSize) || vocabSize < 1 || vocabSize > 0xffffffff) {
		throw new RangeError(`vocabSize (${vocabSize}) must be a positive u32 integer`);
	}
	const hasTokenIds = "tokenIds" in tree;
	const hasMeta = "meta" in tree;
	if (hasTokenIds && hasMeta) {
		throw new TypeError("Tree input must be either GPU { width, tokens, parents, meta } or CPU { tokenIds, parents }, not both");
	}
	if (!hasTokenIds) {
		const width = tree.width;
		if (!Number.isInteger(width) || width < 1 || width > DFLASH_TREE_MAX_WIDTH) {
			throw new RangeError(`Tree width (${width}) must be in 1..${DFLASH_TREE_MAX_WIDTH}`);
		}
		const tokens = tree.tokens;
		const parents = tree.parents;
		const meta = tree.meta;
		if (!tokens || typeof tokens !== "object" || typeof tokens.size !== "number") {
			throw new TypeError("tree.tokens must be a GPUBuffer");
		}
		if (!parents || typeof parents !== "object" || typeof parents.size !== "number") {
			throw new TypeError("tree.parents must be a GPUBuffer");
		}
		if (!meta || typeof meta !== "object" || typeof meta.size !== "number") {
			throw new TypeError("tree.meta must be a GPUBuffer");
		}
		if (tokens.size < width * 4) {
			throw new RangeError(`tree.tokens (${tokens.size} B) smaller than ${width * 4} B`);
		}
		if (typeof tokens.usage === "number" && (tokens.usage & GPUBufferUsage.COPY_SRC) === 0) {
			throw new RangeError("tree.tokens buffer requires COPY_SRC usage");
		}
		const minParentsBytes = DFLASH_TREE_MAX_WIDTH * 4;
		if (parents.size < minParentsBytes) {
			throw new RangeError(`tree.parents (${parents.size} B) smaller than ${minParentsBytes} B`);
		}
		if (typeof parents.usage === "number" && (parents.usage & GPUBufferUsage.STORAGE) === 0) {
			throw new RangeError("tree.parents buffer requires STORAGE usage");
		}
		if (meta.size < REAL_TREE_META_UNIFORM_BYTES) {
			throw new RangeError(`tree.meta (${meta.size} B) smaller than ${REAL_TREE_META_UNIFORM_BYTES} B`);
		}
		if (
			typeof meta.usage === "number" &&
			((meta.usage & GPUBufferUsage.STORAGE) === 0 || (meta.usage & GPUBufferUsage.UNIFORM) === 0)
		) {
			throw new RangeError("tree.meta buffer requires both STORAGE and UNIFORM usage");
		}
		if (tokens === parents || tokens === meta || parents === meta) {
			throw new RangeError("tree.tokens, tree.parents, and tree.meta must be distinct GPUBuffers");
		}
		let tokenIdsHint: number[] | null = null;
		if (rawTokenIdsHint !== undefined) {
			if (!Array.isArray(rawTokenIdsHint) && !ArrayBuffer.isView(rawTokenIdsHint)) {
				throw new TypeError("opts.tokenIdsHint must be an array of token IDs");
			}
			if (rawTokenIdsHint.length !== width) {
				throw new RangeError(`opts.tokenIdsHint.length (${rawTokenIdsHint.length}) must equal width (${width})`);
			}
			tokenIdsHint = new Array<number>(width);
			for (let i = 0; i < width; i++) {
				const tok = rawTokenIdsHint[i]!;
				if (!Number.isInteger(tok) || tok < 0 || tok >= vocabSize) {
					throw new RangeError(`opts.tokenIdsHint[${i}] (${tok}) out of bounds [0, ${vocabSize})`);
				}
				tokenIdsHint[i] = tok;
			}
		}
		return { mode: "gpu", width, tokens, parents, meta, tokenIdsHint };
	}

	if (rawTokenIdsHint !== undefined) {
		throw new TypeError("opts.tokenIdsHint is only valid for GPU tree inputs");
	}
	const rawTokens = tree.tokenIds;
	const rawParents = tree.parents;
	if (!rawTokens || typeof rawTokens.length !== "number" || !rawParents || typeof rawParents.length !== "number") {
		throw new TypeError("CPU tree input requires tokenIds and parents arrays");
	}
	const width = rawTokens.length;
	if (!Number.isInteger(width) || width < 1 || width > DFLASH_TREE_MAX_WIDTH) {
		throw new RangeError(`Tree width (${width}) must be in 1..${DFLASH_TREE_MAX_WIDTH}`);
	}
	if (rawParents.length !== width) {
		throw new RangeError(`parents.length (${rawParents.length}) must equal tokenIds.length (${width})`);
	}
	const meta = packDFlashTreeMetaCpu(rawParents, width);
	if (meta[DFLASH_TREE_META_U32S - 1] !== width) {
		throw new RangeError("Invalid tree parents (require parents[0] = -1/0xffffffff and 0 <= parents[i] < i)");
	}
	const tokenIds = new Uint32Array(DFLASH_TREE_MAX_WIDTH);
	const parents = new Uint32Array(DFLASH_TREE_MAX_WIDTH);
	for (let i = 0; i < width; i++) {
		const tok = rawTokens[i]!;
		if (!Number.isInteger(tok) || tok < 0 || tok >= vocabSize) {
			throw new RangeError(`tokenIds[${i}] (${tok}) out of bounds [0, ${vocabSize})`);
		}
		tokenIds[i] = tok;
		const par = rawParents[i]!;
		parents[i] = i === 0 ? DFLASH_TREE_ROOT_PARENT : par;
		if (i > 0) {
			for (let earlier = 1; earlier < i; earlier++) {
				if (parents[earlier] === parents[i] && tokenIds[earlier] === tokenIds[i]) {
					throw new RangeError(`Duplicate sibling token ${tok} under parent ${par} at rows ${earlier} and ${i}`);
				}
			}
		}
	}
	return { mode: "cpu", width, tokenIds, parents, metaUniform: packRealTreeMetaUniform(meta) };
}

interface RealVerifyTreeCache {
	maxChunks: number;
	layout: PrefillTreeStageLayout;
	kvStage: GPUBuffer;
	attnStage: GPUBuffer;
	mlpStage: GPUBuffer;
	kv35StagedData: GPUBuffer;
	kv35StagedMeta: GPUBuffer;
	pm: GPUBuffer;
	pl: GPUBuffer;
	po: GPUBuffer;
	prepSlideU: GPUBuffer;
	prepGlobU: GPUBuffer;
	attnSlideU: GPUBuffer;
	attnGlobU: GPUBuffer;
	kvCommitSlideU: GPUBuffer;
	kvCommitGlobU: GPUBuffer;
	cpuTokensBuf: GPUBuffer;
	cpuParentsBuf: GPUBuffer;
	cpuMetaBuf: GPUBuffer;
	gpuMetaReadBuf: GPUBuffer;
	specArgmax1Uni: GPUBuffer;
	argmaxChunkVal: GPUBuffer;
	argmaxChunkIdx: GPUBuffer;
	specArgmax1Bg: GPUBindGroup | null;
	specArgmax1Logits: GPUBuffer | null;
	sampledSpecTreeArgmax1BgCache: WeakMap<GPUBuffer, { logits: GPUBuffer; params: GPUBuffer; bg: GPUBindGroup }>;
	chooseUni: GPUBuffer;
	picksBuf: GPUBuffer;
	acceptStateBuf: GPUBuffer;
	acceptReadBuf: GPUBuffer;
	tapBufs: Map<number, GPUBuffer> | null;
	chooseBgCache: WeakMap<GPUBuffer, WeakMap<GPUBuffer, { choose?: GPUBindGroup; argmax?: GPUBindGroup }>>;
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
	/** Unmapped output buffers owned by the earlier attempt until this retry settles. */
	readonly staged?: ReadonlyMap<GPUBuffer, unknown>;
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

type BindGroupEntry = [number, GPUBuffer | GpuSliceBinding];

interface CachedBindGroup {
	signature: number[];
	group: GPUBindGroup;
	index: number;
}

interface PipelineBindGroupCache {
	byKey: Map<string, CachedBindGroup>;
	sequence: CachedBindGroup[];
	cursor: number;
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
	// Re-quantized / pre-quantized experts (moeFormat "q3" | "q25" | "mixed" | "cptc" | "trellis"): one format per layer.
	expertFormat?: "q3" | "q25" | "cptc" | "trellis";
	q3W13?: Q3ExpertBuffers;
	q3W2?: Q3ExpertBuffers;
	q25W13?: Q25ExpertBuffers;
	q25W2?: Q25ExpertBuffers;
	cptcW13?: Q25ExpertBuffers;
	cptcW2?: Q25ExpertBuffers;
	trellis?: { codes: GPUBuffer; pageTable: GPUBuffer; meta: GPUBuffer; hasRareFormats?: boolean; hasRareGu?: boolean; hasRareDn?: boolean; rareGuMask?: Uint32Array; rareDnMask?: Uint32Array };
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

function destroyResourceSafely(resource: { destroy(): void } | null | undefined): void {
	if (!resource) return;
	try {
		resource.destroy();
	} catch {
		// Best-effort teardown on lost/errored WebGPU device; never mask primary error or leak siblings.
	}
}

function unmapBufferSafely(buffer: GPUBuffer | null | undefined): void {
	if (!buffer) return;
	try {
		buffer.unmap();
	} catch {
		// Best-effort unmap on lost/errored WebGPU buffer; never mask primary error.
	}
}

function runCleanupSafely(fn: () => void): void {
	try {
		fn();
	} catch {
		// Best-effort cleanup isolation; never mask primary error or skip subsequent teardown.
	}
}

function abortReason(signal: AbortSignal): unknown {
	return signal.reason !== undefined ? signal.reason : new DOMException("The operation was aborted", "AbortError");
}

function cancelResponseBodySafely(response: Response | null | undefined, signal?: AbortSignal): void {
	if (response?.body && !response.body.locked) {
		void response.body.cancel(signal?.aborted ? abortReason(signal) : undefined).catch(() => {});
	}
}

function combineAbortSignals(a?: AbortSignal, b?: AbortSignal): AbortSignal | undefined {
	if (!a) return b;
	if (!b || a === b) return a;
	return AbortSignal.any([a, b]);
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
	fetchFn: typeof fetch,
	input: RequestInfo | URL,
	init: RequestInit | undefined,
	signal?: AbortSignal,
): Promise<Response> {
	const effective = combineAbortSignals(init?.signal ?? undefined, signal);
	if (effective?.aborted) throw abortReason(effective);
	let settled = false;
	const reqInit: RequestInit | undefined = effective ? { ...init, signal: effective } : init;
	const fetchP = new Promise<Response>((resolve, reject) => {
		try {
			Promise.resolve(fetchFn(input, reqInit)).then(resolve, reject);
		} catch (err) {
			reject(err);
		}
	});
	fetchP.then(
		(lateRes) => {
			if (!settled && effective?.aborted) cancelResponseBodySafely(lateRes, effective);
		},
		() => {},
	);
	const response = await raceAbort(fetchP, effective);
	settled = true;
	if (effective?.aborted) {
		cancelResponseBodySafely(response, effective);
		throw abortReason(effective);
	}
	return response;
}

function readStreamChunkWithAbort(
	reader: ReadableStreamDefaultReader<Uint8Array>,
	signal: AbortSignal | undefined,
	setWake: (wake: ((err: unknown) => void) | undefined) => void,
): Promise<ReadableStreamReadResult<Uint8Array>> {
	return new Promise<ReadableStreamReadResult<Uint8Array>>((resolve, reject) => {
		let readSettled = false;
		setWake((err) => {
			if (readSettled) return;
			readSettled = true;
			reject(err);
		});
		reader.read().then(
			(res) => {
				if (readSettled) return;
				readSettled = true;
				setWake(undefined);
				resolve(res);
			},
			(err) => {
				if (readSettled) return;
				readSettled = true;
				setWake(undefined);
				reject(signal?.aborted ? abortReason(signal) : err);
			},
		);
	});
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
	const reader = response.body.getReader();
	const decoder = new TextDecoder("utf-8", { fatal: true });
	let complete = false;
	let cancelled = false;
	let wakeRead: ((err: unknown) => void) | undefined;
	const cancelOnce = () => {
		if (cancelled || complete) return;
		cancelled = true;
		void reader.cancel(signal?.aborted ? abortReason(signal) : undefined).catch(() => {});
	};
	const onAbort = () => {
		cancelOnce();
		const wake = wakeRead;
		wakeRead = undefined;
		wake?.(abortReason(signal!));
	};
	if (signal) {
		if (signal.aborted) {
			cancelOnce();
			runCleanupSafely(() => reader.releaseLock());
			throw abortReason(signal);
		}
		signal.addEventListener("abort", onAbort, { once: true });
	}
	let text = "";
	try {
		for (;;) {
			if (signal?.aborted) throw abortReason(signal);
			const next = await readStreamChunkWithAbort(reader, signal, (w) => { wakeRead = w; });
			if (signal?.aborted) throw abortReason(signal);
			if (next.done) {
				complete = true;
				break;
			}
			const chunk = next.value;
			if (!chunk || chunk.byteLength === 0) continue;
			text += decoder.decode(chunk, { stream: true });
		}
		text += decoder.decode();
		return text;
	} finally {
		wakeRead = undefined;
		signal?.removeEventListener("abort", onAbort);
		if (!complete) cancelOnce();
		runCleanupSafely(() => reader.releaseLock());
	}
}

async function waitQueueWorkDone(device: GPUDevice, signal?: AbortSignal): Promise<void> {
	signal?.throwIfAborted();
	let workDone: Promise<void>;
	try {
		workDone = Promise.resolve(device.queue.onSubmittedWorkDone());
	} catch (err) {
		throw err;
	}
	await raceAbort(workDone, signal);
	signal?.throwIfAborted();
}

async function drainQueueOnError(device: GPUDevice, signal?: AbortSignal): Promise<void> {
	if (signal?.aborted) return;
	try {
		await waitQueueWorkDone(device, signal);
	} catch {
		// Best-effort GPU fence drain on unwind; never hang on abort or mask the primary error.
	}
}

async function awaitMapRead(buffer: GPUBuffer, signal?: AbortSignal): Promise<void> {
	signal?.throwIfAborted();
	const mapP = Promise.resolve(buffer.mapAsync(GPUMapMode.READ));
	let mapped = false;
	try {
		await raceAbort(mapP, signal);
		mapped = true;
		signal?.throwIfAborted();
	} catch (err) {
		if (mapped) {
			unmapBufferSafely(buffer);
		} else {
			void mapP.then(
				() => {
					unmapBufferSafely(buffer);
				},
				() => {},
			);
			unmapBufferSafely(buffer);
		}
		throw err;
	}
}

async function readMappedU32(buffer: GPUBuffer, count: number, signal?: AbortSignal): Promise<Uint32Array> {
	signal?.throwIfAborted();
	const mapP = Promise.resolve(buffer.mapAsync(GPUMapMode.READ));
	let mapped = false;
	try {
		await raceAbort(mapP, signal);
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
			unmapBufferSafely(buffer);
		}
		throw err;
	} finally {
		if (mapped) unmapBufferSafely(buffer);
	}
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

export type InklingVoiceForkResources = ReturnType<InklingRealEngine["voiceForkResources"]>;

/** Opaque identity for one side of a public call rebuild. */
export interface InklingVoiceHistory {
	readonly currentPosition: number;
}

export interface InklingVoiceHistoryPair {
	readonly original: InklingVoiceHistory;
	readonly candidate: InklingVoiceHistory;
	readonly active: InklingVoiceHistory;
	readonly capacity: number;
	readonly extraBytes: number;
	/** Hand the idle engine to this history. All ordinary decode operations use the selected side. */
	select(history: InklingVoiceHistory): void;
	/** Retain this history for ordinary decoding and retire the other side, including its snapshots. */
	keep(history: InklingVoiceHistory, expectedPosition: number): void;
	/** Retain the original, including any rows it has processed since opening. Idempotent. */
	cancel(): void;
}

export class InklingRealEngine {
	readonly device: GPUDevice;
	readonly config: InklingRealConfig;
	readonly kvFormat: RealEngineKvFormat;
	/** True when `kvFormat === "kv35_hadamard"` uses the 32-lane subgroup FWHT/dot path (false on workgroup fallback). */
	readonly kv35SubgroupsActive: boolean;
	/** Signals `InklingSpecLoop` that `forwardVerifyTree` supports `acceptAdaptiveWidth` without extra readbacks. */
	readonly supportsAdaptiveVerifyTree = true;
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
	private readonly q25Compact19: boolean;
	private readonly q25Compact20: boolean;
	private readonly q25DownL2: boolean;
	private readonly q25SmallTSeqH: boolean;
	private readonly smallTFastPath: boolean;
	private readonly smallTQ3AF16ShX: boolean;
	private readonly q25SeqHM2F16ShX: boolean;
	/** Q25_G64 streaming K=1 gateUp/down (`inkling-q25-streaming-moe.ts`); they share the Q3 path's pair buffer and reduce. */
	private q25Moe: { gateUp: Q3MoeStage; down: Q3MoeStage } | null = null;
	private readonly cptcCodecs: { w13: CptcCodecSpec; w2: CptcCodecSpec } | null;
	private cptcPairLutBuf: GPUBuffer | null = null;
	private cptcLut4096Buf: GPUBuffer | null = null;
	/** CPTC K=2 streaming K=1 gateUp/down (`inkling-cptc.ts`); shares the Q3 path's pair buffer and reduce. */
	private cptcMoe: { gateUp: Q3MoeStage; down: Q3MoeStage; usesPairLut: boolean; usesLut4096: boolean } | null = null;
	private readonly trellisConfig: TrellisCodebookConfig | null;
	private trellisCodebookBuf: GPUBuffer | null = null;
	private trellisMoe: {
		pipes: TrellisKStepPipelines;
		buildTiles: GPUComputePipeline;
		planU: GPUBuffer;
		tiles: GPUBuffer;
		wgXGu: number;
		wgXDn: number;
		xRotGu: GPUBuffer;
		zGu: GPUBuffer;
		xRotDn: GPUBuffer;
		zDn: GPUBuffer;
		rotInU: GPUBuffer;
		guU: GPUBuffer;
		swiU: GPUBuffer;
		dnU: GPUBuffer;
		rotOutU: GPUBuffer;
	} | null = null;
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
	private attentionEncoders = new Map<VisitStepSpec, {
		prep: (pass: GPUComputePassEncoder) => void;
		sdpa: (pass: GPUComputePassEncoder, seqLen: number) => void;
	}>();

	// Landed production pipelines
	private readonly bf16Pipes: Bf16DensePipelines;
	private readonly attnPipes: InklingAttentionPipelines | null;
	private readonly kv35Pipes: InklingKv35Pipelines | null;
	/** Scan and uniform for global visits from KV35_LONG_SCAN_MIN_POSITIONS on; null keeps `kv35Pipes` at every length. */
	private readonly kv35LongScan: { pipes: NonNullable<ReturnType<typeof createInklingKv35LongScanPipelines>>; params: GPUBuffer } | null;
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
	private samplingSeq = 0;
	/** Sampled argmax pass 1 and its per-step params, built on the first sampled turn. */
	private sampledPass1: { pipe: GPUComputePipeline; params: GPUBuffer } | null = null;
	private headPreview: InklingHeadPreview | null = null;
	private headPreviewTableOnlyBuf: GPUBuffer | null = null;
	private sharedVerifyLogitsBuf: GPUBuffer | null = null;
	/**
	 * Multi-row softcap Q4 head for `verify`, set when the head is Q4 with a softcap; same arithmetic as the 1-row
	 * head. `params(i)` is the uniform for pass i, which reads rows from i * Q4_MATVEC_MAX_INPUTS.
	 */
	private q4HeadRows: { pipe: (inputs: number) => GPUComputePipeline; params: (pass: number) => GPUBuffer } | null = null;
	/**
	 * Opt-in shared-X multi-row softcap Q4 head for `verify` (`smallTFastPath && T >= 2`, up to
	 * `Q4_MATVEC_SHX_MAX_INPUTS` rows per weight pass). Lazily compiles pipelines and uniforms on first use.
	 */
	private q4HeadRowsShX: {
		pipe: (inputs: number) => GPUComputePipeline;
		params: (pass: number, batchRows: number) => GPUBuffer;
		workgroups: number;
	} | null = null;

	// Top-level weights
	private readonly embedWeight: GpuSliceBinding | null;
	private pagedCpuEmbed: PagedCpuEmbedTable | null = null;
	private cpuEmbedUploader: CpuEmbedGpuUploader | Q4EmbedRowUploader | null = null;
	/** True when each step uploads its embedding row, so it needs the token ID on the CPU. */
	private readonly embedsFromCpu: boolean;
	/** GPU Q4 embedding (opt-in `gpuQ4Embed`): table, gather pipeline, its uniform and the 1-token id buffer. */
	private q4Embed: { table: Q4EmbedTable; pipe: GPUComputePipeline; params: GPUBuffer; ids: GPUBuffer } | null = null;
	/** Resolves once the GPU Q4 embedding is built; every engine call awaits it first. */
	private q4EmbedReady: Promise<void> | null = null;
	/** True when lookups use Q4 rows: the GPU table (even before it finishes building), or rows quantized on demand. */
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
	private readonly resolvedExpertSubsetIdentity: ResolvedFixedExpertSubsetIdentity | null = null;
	private boundedFillPauses = 0;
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
	private voiceHistory: { retire(): void; isCandidate(): boolean } | null = null;
	private stateSnapshots: InklingStateSnapshots | null = null;
	private kv35SlotCopyPipe: GPUComputePipeline | null = null;
	private specArgmax1Pipe: GPUComputePipeline | null = null;
	private sampledSpecTreeArgmax1Pipe: GPUComputePipeline | null = null;
	private verifyCache: {
		prefill: InklingRealBatchedPrefill;
		host: InklingRealPrefillHost;
		maxCapT: number;
		capT: number;
		rows: GPUBuffer;
		picksBuf: GPUBuffer;
		read: GPUBuffer;
		logits: GPUBuffer | null;
		headBindGroups: Map<string, GPUBindGroup>;
		sample: {
			stride: number;
			paramsBuf: GPUBuffer;
			staging: Uint8Array<ArrayBuffer>;
			pass1BindGroups: GPUBindGroup[];
		} | null;
		arena: ReturnType<InklingRealBatchedPrefill["allocateArena"]>;
		rollback: {
			rowBytes: readonly number[];
			visitRowBytes: number;
			visits: readonly { vc: GpuVisitCacheResources; sliding: boolean; states: readonly GPUBuffer[] }[];
			sliding: readonly GpuVisitCacheResources[];
			tPadMax: number;
			stride: number;
			history: GPUBuffer;
			saved: GPUBuffer;
			slotsData: GPUBuffer | null;
			slotsMeta: GPUBuffer | null;
			params: GPUBuffer | null;
			paramsData: Uint32Array<ArrayBuffer> | null;
			saveBindGroups: readonly GPUBindGroup[];
			restoreBindGroups: readonly GPUBindGroup[];
		} | null;
		tree: RealVerifyTreeCache | null;
	} | null = null;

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
		this.q25Compact19 = preQuantized?.q25Compact19 === true;
		this.q25Compact20 = preQuantized?.q25Compact20 === true;
		this.cptcCodecs = preQuantized?.cptcCodecs
			? { w13: snapshotCptcCodec(preQuantized.cptcCodecs.w13), w2: snapshotCptcCodec(preQuantized.cptcCodecs.w2) }
			: null;
		this.trellisConfig = preQuantized?.trellisConfig ?? null;
		this.q25DownL2 = opts.q25DownL2 === true;
		this.smallTFastPath = opts.smallTFastPath === true;
		this.smallTQ3AF16ShX = opts.smallTQ3AF16ShX ?? this.smallTFastPath;
		this.q25SeqHM2F16ShX = opts.q25SeqHM2F16ShX ?? this.smallTFastPath;
		this.q25SmallTSeqH = opts.q25SmallTSeqH ?? this.smallTFastPath;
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
			if (preQuantized.pagedCpuEmbed) {
				this.pagedCpuEmbed = preQuantized.pagedCpuEmbed;
			}
			if (preQuantized.progressive) {
				this.progressiveExperts = preQuantized.progressive;
			}
			if (preQuantized.boundedExperts) {
				this.boundedExperts = preQuantized.boundedExperts;
			}
			if (preQuantized.expertSubsetIdentity) {
				this.resolvedExpertSubsetIdentity = preQuantized.expertSubsetIdentity;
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
		if (
			this.moeFormat !== "native" &&
			this.moeFormat !== "q3" &&
			this.moeFormat !== "q25" &&
			this.moeFormat !== "mixed" &&
			this.moeFormat !== "cptc" &&
			this.moeFormat !== "trellis"
		) {
			throw new RangeError(`Unknown moeFormat "${String(this.moeFormat)}"`);
		}
		if (this.moeFormat === "cptc" && (!preQuantized || !this.cptcCodecs)) {
			throw new RangeError('moeFormat "cptc" is only supported via pre-quantized packs (InklingRealEngine.fromPack)');
		}
		if (this.moeFormat === "trellis" && (!preQuantized || !this.trellisConfig)) {
			throw new RangeError('moeFormat "trellis" is only supported via pre-quantized packs (InklingRealEngine.fromPack)');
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
		const layerExpertFormat = (layer: number): "q3" | "q25" | "cptc" | "trellis" | undefined =>
			this.moeFormat === "native" ? undefined
			: this.moeFormat === "q3" ? "q3"
			: this.moeFormat === "q25" ? "q25"
			: this.moeFormat === "cptc" ? "cptc"
			: this.moeFormat === "trellis" ? "trellis"
			: mixedQ3Set.has(layer) ? "q3" : "q25";
		this.q3Kernel = opts.q3Kernel ?? "stream";
		if (this.q3Kernel !== "stream" && this.q3Kernel !== "kstep") {
			throw new RangeError(`Unknown q3Kernel "${String(this.q3Kernel)}"`);
		}
		this.messageGateDownPolicy = opts.messageGateDownPolicy ?? "stored_bf16";
		this.boundedIndirectGate = opts.boundedIndirectGate ?? false;
		this.earlyExperts = opts.earlyExperts ?? true;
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
		this.boundedGateStartVisit = opts.boundedGateStartVisit ?? 0;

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
		// Cap bounded-VRAM prefill super-batch at 512 tokens by default (eliminates the +102.4 MiB long_ctx
		// GPU allocation spike on 8 GiB Apple Silicon while preserving 2048 on full-resident 16+ GiB rigs).
		this.boundedPrefillSuperBatchTokens =
			opts.boundedPrefillSuperBatchTokens !== undefined
				? Math.max(0, Math.floor(opts.boundedPrefillSuperBatchTokens))
				: this.boundedExperts
					? 512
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
		const longScanPipes =
			this.kv35SubgroupsActive && opts.kv35SharedAttention !== false ? createInklingKv35LongScanPipelines(device, group) : null;
		this.kv35LongScan = longScanPipes && { pipes: longScanPipes, params: this.makeUniformEmpty(kv35MultiAttnParamsBytes) };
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
		const paged = preQuantized?.pagedCpuEmbed ?? null;
		this.embedsFromCpu = this.embedPlacement === "cpu" && (!this.usesGpuQ4Embed || paged !== null);
		if (this.embedsFromCpu) {
			// Factories supply an owned, tensor-sized allocation (or a Track 6m lazy-slab OPFS LRU table).
			const table =
				paged ??
				new CpuIndexedEmbedTable(tensorReader("model.llm.embed.weight"), {
					vocabSize: cfg.vocabSize, hiddenSize: H, dtype: "bf16", maxBatchTokens: 1,
				});
			this.pagedCpuEmbed = paged;
			this.cpuEmbedUploader = this.usesGpuQ4Embed
				? new Q4EmbedRowUploader(device, table)
				: new CpuEmbedGpuUploader(device, table, { mode: "direct_f32" });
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
							destroyResourceSafely(table.lo4);
							destroyResourceSafely(table.meta);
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
			const q25Opts = {
				forceWorkgroupFallback,
				gateCap: cfg.mlpGateSoftcap,
				upCap: cfg.mlpUpSoftcap,
				...(this.q25DownL2
					? {
						gateUp: { wgThreads: 64 as const, lanesPerRow: 4 as const },
						down: { wgThreads: 128 as const, lanesPerRow: 2 as const, exactL4Order: true },
					}
					: {}),
			};
			const zp = this.q25Compact20
				? createQ25Compact20StreamingPipelines(this.device, q25Opts)
				: this.q25Compact19
					? createQ25Compact19StreamingPipelines(this.device, q25Opts)
					: createQ25StreamingPipelines(this.device, q25Opts);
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
		if (this.layers.some((lw) => lw.expertFormat === "cptc")) {
			if (!this.cptcCodecs) throw new Error("Missing CPTC codec configuration");
			const { w13: w13Codec, w2: w2Codec } = this.cptcCodecs;
			const sameCptcTable = cptcCodecsShareTable(w13Codec, w2Codec);
			const canSharedLut4096 = sameCptcTable && cptcCodecSupportsLut4096(w13Codec) && cptcCodecSupportsLut4096(w2Codec);
			const cp = createCptcStreamingPipelines(this.device, {
				w13Codec,
				w2Codec,
				...(canSharedLut4096 ? { decodeMode: "sh_lut4096_buf" as const } : {}),
				forceWorkgroupFallback,
				gateCap: cfg.mlpGateSoftcap,
				upCap: cfg.mlpUpSoftcap,
			});
			const usesPairLut = cp.decodeMode === "pair_lut";
			const usesLut4096 = cp.decodeMode === "sh_lut4096_buf";
			if (usesPairLut || usesLut4096) {
				if (!sameCptcTable) {
					throw new RangeError("CPTC w13 and w2 codecs must share identical (a0, a1, lut127) for shared LUT buffer");
				}
				if (usesPairLut) {
					this.cptcPairLutBuf = createCptcPairLutBuffer(this.device, w13Codec);
					this.ownedBuffers.push(this.cptcPairLutBuf);
				} else {
					this.cptcLut4096Buf = createCptcLut4096Buffer(this.device, w13Codec);
					this.ownedBuffers.push(this.cptcLut4096Buf);
				}
			}
			const gu = cptcStreamingDispatch(cp.gateUpSpec, I, H, topK);
			const dn = cptcStreamingDispatch(cp.downSpec, H, I, topK);
			this.cptcMoe = {
				gateUp: { pipe: cp.gateUp, params: this.makeUniformAb(gu.uniform), wgX: gu.wgX, wgY: gu.wgY },
				down: { pipe: cp.down, params: this.makeUniformAb(dn.uniform), wgX: dn.wgX, wgY: dn.wgY },
				usesPairLut,
				usesLut4096,
			};
		}

		if (this.layers.some((lw) => lw.expertFormat === "trellis")) {
			if (!this.trellisConfig) throw new Error("Missing trellis codebook configuration");
			if (cfg.hiddenSize % 768 !== 0 || cfg.intermediateSize % 384 !== 0) {
				throw new RangeError(
					`Trellis MoE requires hiddenSize (${cfg.hiddenSize}) divisible by 768 and intermediateSize (${cfg.intermediateSize}) divisible by 384`,
				);
			}
			this.trellisCodebookBuf = createTrellisCodebookBuffer(this.device, this.trellisConfig);
			this.ownedBuffers.push(this.trellisCodebookBuf);
			const useTrellisSg32 = realEngineSubgroupsUsable(this.device, forceWorkgroupFallback);
			const pipes = createTrellisKStepPipelines(this.device, {
				useF16: this.device.features.has("shader-f16"),
				useSubgroups: useTrellisSg32,
				fixedSubgroups32: useTrellisSg32,
				gateCap: cfg.mlpGateSoftcap,
				upCap: cfg.mlpUpSoftcap,
				rs: 4,
				blkStep: cfg.hiddenSize % 384 === 0 && cfg.intermediateSize % 384 === 0 ? 24 : cfg.hiddenSize % 192 === 0 && cfg.intermediateSize % 192 === 0 ? 12 : 8,
			});
			const wgXGu = trellisGateUpWorkgroupsX(I, pipes.rs);
			const wgXDn = trellisDownWorkgroupsX(H, pipes.rs);
			const metaOff = trellisLayerMetaOffsets(E);
			const mkU32 = (vals: number[]) => this.makeUniformAb(new Uint32Array(vals).buffer);
			this.trellisMoe = {
				pipes,
				buildTiles: pipes.buildTilesK1,
				planU: this.makeUniformAb(trellisK1PlanUniform(topK, E)),
				tiles: this.makeStorageBytes(topK * KSTEP_EXPERT_TILE_BYTES),
				wgXGu,
				wgXDn,
				xRotGu: this.makeStorageBytes(2 * topK * H * (pipes.usesF16 ? 2 : 4)),
				zGu: this.makeStorageBytes(2 * topK * I * 4),
				xRotDn: this.makeStorageBytes(topK * I * (pipes.usesF16 ? 2 : 4)),
				zDn: this.makeStorageBytes(topK * H * 4),
				rotInU: mkU32([topK, topK, H, E, metaOff.signWordOff, H / 4, 0, 0]),
				guU: mkU32([I, H, topK, H / 4, topK, topK, 0, metaOff.gammaWordOff]),
				swiU: mkU32([topK, I, E, metaOff.signWordOff, I / 4, 0, 0, 0]),
				dnU: mkU32([H, I, topK, I / 4, topK, topK, 2, metaOff.gammaWordOff]),
				rotOutU: mkU32([topK, H, E, metaOff.signWordOff]),
			};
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
				} else if (lw.expertFormat === "cptc") {
					if (!ex.cptcW13 || !ex.cptcW2) throw new Error(`Missing pre-quantized CPTC experts for layer ${i}`);
					lw.cptcW13 = ex.cptcW13;
					lw.cptcW2 = ex.cptcW2;
				} else if (lw.expertFormat === "trellis") {
					if (!ex.trellis) throw new Error(`Missing pre-quantized trellis experts for layer ${i}`);
					lw.trellis = ex.trellis;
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
		const enc = this.device.createCommandEncoder({ label: "real_load_experts" });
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
		const enc = this.device.createCommandEncoder({ label: "real_load_experts" });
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
		signal?: AbortSignal,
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
		const enc = this.device.createCommandEncoder({ label: "real_load_experts" });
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
			await waitQueueWorkDone(this.device, signal);
		} finally {
			if (temporary) for (const buffer of buffers(temporary)) {
				const at = this.ownedBuffers.indexOf(buffer);
				if (at >= 0) this.ownedBuffers.splice(at, 1);
				destroyResourceSafely(buffer);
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
		let headRows: ((inputs: number) => GPUComputePipeline) | null = null;
		let headRowsShX: ((inputs: number) => GPUComputePipeline) | null = null;
		if (format === "q3a" || format === "q3s") {
			const q3 = createInklingDenseQ3Pipelines(this.device, { forceWorkgroup, lazy: true });
			const rowsPerSg = q3.rowsPerSubgroup; // same row tiling as Q4/Q6, so the shared workgroup math applies
			kind = format === "q3a"
				? { quant: () => q3.quantizeQ3A, matvec: () => q3.q3aMatvec, softcap: () => q3.q3aMatvecSoftcap, rowsPerSg }
				: { quant: () => q3.quantizeQ3S, matvec: () => q3.q3sMatvec, softcap: () => q3.q3sMatvecSoftcap, rowsPerSg };
		} else {
			const pipes = createInklingDenseQuantPipelines(this.device, { forceWorkgroup, lazy: true });
			headRows = (inputs) => pipes.q4MatvecRowsSoftcap(inputs);
			headRowsShX = (inputs) => pipes.q4MatvecRowsShXSoftcap(inputs);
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
		const enc = preQuantized ? null : this.device.createCommandEncoder({ label: "real_load_dense" });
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
			const kDynStart = Math.ceil(fusedRows / alignRows) * alignRows;
			const vDynStart = Math.ceil((kDynStart + dyn) / alignRows) * alignRows;
			const fusedRowsGlobal = vDynStart + dyn;
			const maxBuf = Math.min(this.device.limits.maxBufferSize, this.device.limits.maxStorageBufferBindingSize);
			const globalDynCount = this.layers.reduce(
				(acc, l) => acc + (!l.isSliding && l.kDynProj && l.vDynProj ? 1 : 0),
				0,
			);
			const sizesGlobal =
				(format === "q3a" || format === "q4") && globalDynCount > 0 ? layout(fusedRowsGlobal, h) : null;
			const sizesGlobalPlanes = sizesGlobal ? [...sizesGlobal.planes, sizesGlobal.metaBytes] : null;
			const canFuseDyn =
				sizesGlobalPlanes !== null && sizesGlobalPlanes.every((bytes) => bytes <= maxBuf);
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
			if (preQuantized) {
				const basePlaneBytes = [...sizes.planes, sizes.metaBytes];
				const rowLayout = canFuseDyn ? layout(1, h) : null;
				const rowBytes = rowLayout ? [...rowLayout.planes, rowLayout.metaBytes] : null;
				const dynLayout = canFuseDyn ? layout(dyn, h) : null;
				const dynPlaneBytes = dynLayout ? [...dynLayout.planes, dynLayout.metaBytes] : null;
				const globalUpgrades: Array<{
					layer: GpuLayerResources;
					oldWeights: GPUBuffer[];
					kDynWeights: GPUBuffer[];
					vDynWeights: GPUBuffer[];
				}> = [];
				let canUpgradePreQuant =
					canFuseDyn &&
					rowBytes !== null &&
					dynPlaneBytes !== null &&
					rowBytes.every((b) => b > 0 && b % 4 === 0);
				for (let li = 0; li < this.layers.length; li++) {
					const layer = this.layers[li]!;
					const weights = preQuantized.fusedAttnByLayer?.[li];
					if (!weights) throw new Error(`Missing pre-quantized fused attention weights for layer ${li}`);
					fused.weightsByLayer.set(layer, weights);
					if (!layer.isSliding && layer.kDynProj && layer.vDynProj && canUpgradePreQuant) {
						const kDynName = densePlaceholders?.get(layer.kDynProj);
						const vDynName = densePlaceholders?.get(layer.vDynProj);
						const kDynWeights = kDynName ? preQuantized.denseByName.get(kDynName) : undefined;
						const vDynWeights = vDynName ? preQuantized.denseByName.get(vDynName) : undefined;
						if (
							kDynWeights &&
							vDynWeights &&
							weights.length === sizesGlobalPlanes!.length &&
							kDynWeights.length === sizesGlobalPlanes!.length &&
							vDynWeights.length === sizesGlobalPlanes!.length &&
							weights.every((b, p) => b.size >= basePlaneBytes[p]!) &&
							kDynWeights.every((b, p) => b.size >= dynPlaneBytes![p]!) &&
							vDynWeights.every((b, p) => b.size >= dynPlaneBytes![p]!)
						) {
							globalUpgrades.push({ layer, oldWeights: weights, kDynWeights, vDynWeights });
						} else {
							canUpgradePreQuant = false;
						}
					}
				}
				if (canUpgradePreQuant && globalUpgrades.length === globalDynCount && globalUpgrades.length > 0) {
					const copyPipe = this.device.createComputePipeline({
						label: "real_load_dense_fuse_dyn_copy",
						layout: "auto",
						compute: {
							module: this.device.createShaderModule({
								label: "real_load_dense_fuse_dyn_copy",
								code: `struct CopyU32Params { count: u32, dstOff: u32, stride: u32, _pad: u32 }
@group(0) @binding(0) var<uniform> p: CopyU32Params;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let i = gid.y * p.stride + gid.x;
	if (i < p.count) { dst[p.dstOff + i] = src[i]; }
}`,
							}),
							entryPoint: "main",
						},
					});
					const ephemeralUniforms: GPUBuffer[] = [];
					const retiredOldWeights: GPUBuffer[] = [];
					const copyEnc = this.device.createCommandEncoder({ label: "real_load_dense_fuse_dyn" });
					try {
						const copyPass = copyEnc.beginComputePass();
						copyPass.setPipeline(copyPipe);
						const maxWg = Math.max(1, Math.min(65535, this.device.limits.maxComputeWorkgroupsPerDimension || 65535));
						const encodeCopyU32 = (src: GPUBuffer, dst: GPUBuffer, countWords: number, dstOffWords: number) => {
							if (countWords <= 0) return;
							const totalWg = Math.ceil(countWords / 256);
							const wgX = Math.min(maxWg, totalWg);
							const wgY = Math.ceil(totalWg / wgX);
							const uBuf = this.device.createBuffer({
								size: 16,
								usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
							});
							ephemeralUniforms.push(uBuf);
							this.device.queue.writeBuffer(uBuf, 0, new Uint32Array([countWords, dstOffWords, wgX * 256, 0]));
							copyPass.setBindGroup(0, this.bg(copyPipe, [[0, uBuf], [1, src], [2, dst]]));
							copyPass.dispatchWorkgroups(wgX, wgY);
						};
						for (const { layer, oldWeights, kDynWeights, vDynWeights } of globalUpgrades) {
							const dstWeights = sizesGlobalPlanes!.map((bytes) => this.makeStorageBytes(bytes));
							for (let p = 0; p < dstWeights.length; p++) {
								const rowWords = rowBytes![p]! >>> 2;
								encodeCopyU32(oldWeights[p]!, dstWeights[p]!, basePlaneBytes[p]! >>> 2, 0);
								encodeCopyU32(kDynWeights[p]!, dstWeights[p]!, dynPlaneBytes![p]! >>> 2, kDynStart * rowWords);
								encodeCopyU32(vDynWeights[p]!, dstWeights[p]!, dynPlaneBytes![p]! >>> 2, vDynStart * rowWords);
							}
							fused.weightsByLayer.set(layer, dstWeights);
							retiredOldWeights.push(...oldWeights);
						}
						copyPass.end();
						this.device.queue.submit([copyEnc.finish()]);
					} finally {
						for (const u of ephemeralUniforms) destroyResourceSafely(u);
					}
					const stillReferenced = new Set<GPUBuffer>();
					for (const ws of fused.weightsByLayer.values()) for (const b of ws) stillReferenced.add(b);
					for (const ws of preQuantized.denseByName.values()) for (const b of ws) stillReferenced.add(b);
					for (const oldBuf of retiredOldWeights) {
						if (stillReferenced.has(oldBuf)) continue;
						const at = this.ownedBuffers.indexOf(oldBuf);
						if (at >= 0) {
							this.ownedBuffers.splice(at, 1);
							destroyResourceSafely(oldBuf);
						}
					}
					fused.starts.kDyn = kDynStart;
					fused.starts.vDyn = vDynStart;
				}
			} else {
				for (let li = 0; li < this.layers.length; li++) {
					const layer = this.layers[li]!;
					const fuseGlobalDyn = !layer.isSliding && canFuseDyn && layer.kDynProj !== undefined && layer.vDynProj !== undefined;
					const weights = fuseGlobalDyn
						? sizesGlobalPlanes!.map((bytes) => this.makeStorageBytes(bytes))
						: [...sizes.planes.map((bytes) => this.makeStorageBytes(bytes)), this.makeStorageBytes(sizes.metaBytes)];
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
					if (fuseGlobalDyn) {
						for (const [src, rowOff] of [[layer.kDynProj!, kDynStart], [layer.vDynProj!, vDynStart]] as const) {
							const quantParams = this.makeUniformAb(denseQuantizeParams(dyn, h, 0, rowOff));
							pass!.setPipeline(quant!);
							pass!.setBindGroup(0, this.bg(quant!, [
								[0, quantParams], [1, src], ...weights.map((buffer, i): [number, GPUBuffer] => [i + 2, buffer]),
							]));
							pass!.dispatchWorkgroups(...quantizeDispatch(dyn, h));
						}
					}
					fused.weightsByLayer.set(layer, weights);
				}
				if (canFuseDyn) {
					fused.starts.kDyn = kDynStart;
					fused.starts.vDyn = vDynStart;
				}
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
			this.q4HeadRows = null;
			this.q4HeadRowsShX = null;
			if (headRows && format === "q4" && cfg.finalLogitSoftcapping > 0) {
				const V = cfg.unpaddedVocabSize, softcap = cfg.finalLogitSoftcapping, perPass: GPUBuffer[] = [];
				const at = (i: number) => i * Q4_MATVEC_MAX_INPUTS;
				this.q4HeadRows = {
					pipe: headRows,
					params: (i) => (perPass[i] ??= this.makeUniformAb(q4MatvecRowsParams(V, h, { softcap, inputOffset: at(i), outOffset: at(i) * V }))),
				};
				if (headRowsShX && Math.ceil(V / Q4_MATVEC_SHX_ROWS_PER_WG) <= 65535) {
					const perPassShX: GPUBuffer[] = [];
					const atShX = (i: number) => i * Q4_MATVEC_SHX_MAX_INPUTS;
					const workgroups = q4MatvecRowsShXWorkgroups(V);
					this.q4HeadRowsShX = {
						pipe: headRowsShX,
						params: (i, batchRows) =>
							(perPassShX[i] ??= this.makeUniformAb(
								q4MatvecRowsShXParams(V, h, { softcap, inputOffset: atShX(i), outOffset: atShX(i) * V, inputs: batchRows }),
							)),
						workgroups,
					};
				}
			}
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
			if (engine) runCleanupSafely(() => engine!.destroy());
			else for (const b of bankBuffers) destroyResourceSafely(b);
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
		if (opts.moeFormat === "cptc" || opts.moeFormat === "trellis") {
			throw new RangeError(`moeFormat "${opts.moeFormat}" is only supported via pre-quantized packs (InklingRealEngine.fromPack)`);
		}
		if (opts.expertSubset !== undefined && opts.expertSubset !== null) {
			throw new RangeError("expertSubset requires a manifest-verified pack (InklingRealEngine.fromPack)");
		}
		const fetchLoad: typeof fetch = opts.signal
			? (((input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) =>
					fetchWithAbort(fetch, input, init, opts.signal)) as typeof fetch)
			: fetch;
		const { denseFormat, lmHeadFormat } = resolveDenseFormats(opts);
		const embedPlacement = resolveEmbedPlacement(opts);
		const expertUploadBatchSize = inklingExpertUploadBatchSize(opts.expertUploadBatchSize);
		const metadata = new AbortController();
		const metadataSignal = opts.signal ? AbortSignal.any([opts.signal, metadata.signal]) : metadata.signal;
		const readMetadata = async (url: string, name: string): Promise<unknown> => {
			const response = await fetchWithAbort(fetch, url, { signal: metadataSignal }, metadataSignal);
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
			readMetadata(urls.configUrl, "config.json").then(raw => {
				const config = parseInklingRealConfig(raw);
				validateRealKvFormat(opts.kvFormat, config.headDim);
				return config;
			}),
			readMetadata(urls.quantConfigUrl, "hf_quant_config.json").then(parseInklingQuantConfig),
		]).catch(error => {
			metadata.abort(error);
			if (opts.signal?.aborted) throw abortReason(opts.signal);
			throw error;
		});
		opts.signal?.throwIfAborted();
		const header = await fetchSafetensorsHeader(urls.safetensorsUrl, {
			fetchFn: fetchLoad,
			...(opts.signal ? { signal: opts.signal } : {}),
		});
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
		let expectedTotalBytes = header.totalFileBytes;
		const fetchRangeStrict = async (start: number, end: number): Promise<Response> => {
			if (transferSignal.aborted) throw abortReason(transferSignal);
			const res = await fetchWithAbort(
				fetch,
				urls.safetensorsUrl,
				{
					headers: { Range: `bytes=${start}-${end}` },
					signal: transferSignal,
				},
				transferSignal,
			);
			if (res.status !== 206) {
				// Don't let upstream cancellation delay the transfer error and bank cleanup.
				cancelResponseBodySafely(res, transferSignal);
				throw new Error(`Expected HTTP 206 Partial Content for bytes=${start}-${end}, got HTTP ${res.status}`);
			}
			const cr = res.headers.get("content-range") || "";
			const m = cr.match(/^bytes\s+(\d+)-(\d+)\/(\d+)$/i);
			const first = Number(m?.[1]);
			const last = Number(m?.[2]);
			const total = Number(m?.[3]);
			if (!m || ![first, last, total].every(Number.isSafeInteger) || first !== start || last !== end || total <= end) {
				cancelResponseBodySafely(res, transferSignal);
				throw new Error(`Invalid Content-Range "${cr}" for bytes=${start}-${end}`);
			}
			if (expectedTotalBytes !== null && total !== expectedTotalBytes) {
				cancelResponseBodySafely(res, transferSignal);
				throw new Error(`Remote safetensors size changed during streaming (${total} != ${expectedTotalBytes})`);
			}
			expectedTotalBytes ??= total;
			const length = res.headers.get("content-length");
			const trimmedLength = length?.trim() ?? null;
			if (trimmedLength !== null && (!/^\d+$/.test(trimmedLength) || Number(trimmedLength) !== end - start + 1)) {
				cancelResponseBodySafely(res, transferSignal);
				throw new Error("Safetensors Content-Length does not match requested bytes");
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
			if (transferSignal.aborted) {
				cancelResponseBodySafely(res, transferSignal);
				throw abortReason(transferSignal);
			}
			if (!res.body) throw new Error("Missing HTTP 206 response body");
			const reader = res.body.getReader();
			const staged = new Uint8Array(MAX_COALESCED_BYTES);
			let used = 0;
			let uploaded = 0;
			let received = 0;
			let complete = false;
			let cancelled = false;
			let wakeRead: ((err: unknown) => void) | undefined;
			const cancelOnce = () => {
				if (cancelled || complete) return;
				cancelled = true;
				void reader.cancel(transferSignal.aborted ? abortReason(transferSignal) : undefined).catch(() => {});
			};
			const onAbort = () => {
				cancelOnce();
				const wake = wakeRead;
				wakeRead = undefined;
				wake?.(abortReason(transferSignal));
			};
			if (transferSignal.aborted) {
				cancelOnce();
				runCleanupSafely(() => reader.releaseLock());
				throw abortReason(transferSignal);
			}
			transferSignal.addEventListener("abort", onAbort, { once: true });
			try {
				for (;;) {
					if (transferSignal.aborted) throw abortReason(transferSignal);
					const next = await readStreamChunkWithAbort(reader, transferSignal, (w) => { wakeRead = w; });
					if (transferSignal.aborted) throw abortReason(transferSignal);
					if (next.done) {
						complete = true;
						break;
					}
					const value = next.value;
					if (!value || value.byteLength === 0) continue;
					received += value.byteLength;
					if (received > count) throw new Error("Oversized HTTP 206 body");
					for (let cursor = 0; cursor < value.byteLength;) {
						const size = Math.min(value.byteLength - cursor, staged.length - used);
						staged.set(value.subarray(cursor, cursor + size), used);
						used += size;
						cursor += size;
						if (used === staged.length) {
							if (transferSignal.aborted) throw abortReason(transferSignal);
							device.queue.writeBuffer(buf, offset + uploaded, staged);
							await waitQueueWorkDone(device, transferSignal);
							uploaded += used;
							loadedBytes += used;
							used = 0;
							reportProgress(bank);
						}
					}
				}
				if (received !== count) throw new Error(`Short HTTP 206 body: got ${received}, expected ${count}`);
				if (used) {
					if (transferSignal.aborted) throw abortReason(transferSignal);
					const aligned = alignUp4(used);
					staged.fill(0, used, aligned);
					device.queue.writeBuffer(buf, offset + uploaded, staged, 0, aligned);
					loadedBytes += used;
					reportProgress(bank);
				}
			} finally {
				wakeRead = undefined;
				transferSignal.removeEventListener("abort", onAbort);
				if (!complete) cancelOnce();
				runCleanupSafely(() => reader.releaseLock());
			}
		};

		const uploadBank = async (bank: GpuBankPlan["banks"][number]) => {
			if (transferSignal.aborted) throw abortReason(transferSignal);
			const buf = device.createBuffer({
				size: Math.max(4, bank.byteLength),
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
			});
			bankBuffers[bank.bankIndex] = buf;
			// Coalesce strictly contiguous file-offset slices into <=16 MiB HTTP 206 bursts (never fetches skipped vision gaps)
			let i = 0;
			while (i < bank.slices.length) {
				if (transferSignal.aborted) throw abortReason(transferSignal);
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
				const chunk = await readExactSafetensorsRangeBody(response, count, transferSignal);
				if (transferSignal.aborted) throw abortReason(transferSignal);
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
							return readExactSafetensorsRangeBody(response, byteLen, transferSignal);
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
						if (transferSignal.aborted) throw abortReason(transferSignal);
						const count = Math.min(MAX_COALESCED_BYTES, owned.byteLength - offset);
						const response = await fetchRangeStrict(hostEmbed.fileOffset + offset, hostEmbed.fileOffset + offset + count - 1);
						const chunk = await readExactSafetensorsRangeBody(response, count, transferSignal);
						owned.set(chunk, offset);
						loadedBytes += count;
						opts.onProgress?.({ phase: "CPU embedding", loadedBytes, totalBytes, percent: loadedBytes * 100 / totalBytes });
					}
					cpuMeta.set("model.llm.embed.weight", owned);
				}
			}
			let cursor = 0;
			let hasWorkerError = false;
			let workerError: unknown;
			const workers = Array.from({ length: Math.min(parallel, plan.banks.length) }, async () => {
				try {
					while (cursor < plan.banks.length && !transferSignal.aborted) {
						await uploadBank(plan.banks[cursor++]!);
					}
				} catch (error) {
					if (!hasWorkerError && !opts.signal?.aborted) {
						hasWorkerError = true;
						workerError = error;
					}
					transfers.abort(error);
				}
			});
			await Promise.all(workers);
			if (opts.signal?.aborted) throw abortReason(opts.signal);
			if (hasWorkerError) throw workerError;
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
				await waitQueueWorkDone(device, transferSignal);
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
								if (transferSignal.aborted) throw abortReason(transferSignal);
								await fill({ fileOffset: w.fileOffset + batch.weightOffset, byteLength: batch.weightBytes }, stageW);
								await fill({ fileOffset: sc.fileOffset + batch.scaleOffset, byteLength: batch.scaleBytes }, stageS);
								if (batch.experts === cfg.nRoutedExperts) {
									engine.requantStreamedExperts(i, which, stageW, batch.weightBytes, stageS, batch.scaleBytes);
								} else {
									await engine.requantStreamedExpertBatch(i, which, batch.firstExpert, batch.experts,
										stageW, batch.weightBytes, stageS, batch.scaleBytes, stageCoefficients, transferSignal);
								}
								engine.q3StreamedExpertBytes += batch.weightBytes + batch.scaleBytes;
							}
						}
					}
					await waitQueueWorkDone(device, transferSignal);
				} finally {
					destroyResourceSafely(stageW);
					destroyResourceSafely(stageS);
					destroyResourceSafely(stageCoefficients);
				}
			}
			transferSignal.throwIfAborted();
			return engine;
		} catch (err) {
			runCleanupSafely(() => transfers.abort(err));
			if (engine) {
				runCleanupSafely(() => engine!.destroy());
			} else {
				destroyResourceSafely(preBuiltQ4Embed?.lo4);
				destroyResourceSafely(preBuiltQ4Embed?.meta);
				for (const b of bankBuffers) destroyResourceSafely(b);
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
			mixedQ3Layers: loaded.resolvedOpts.mixedQ3Layers,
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
			opts.signal?.throwIfAborted();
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
			// Constructor consumed all cpuMeta entries synchronously (GPU uploads + optional CpuIndexedEmbedTable ref).
			// Clear the Map immediately so ~60 MiB of controller/router BF16 buffers are not pinned in loader closures.
			loaded.cpuMeta.clear();
			opts.signal?.throwIfAborted();
			if (opts.headPreview === true) {
				await engine.initHeadPreview(opts.forceWorkgroup === true);
				opts.signal?.throwIfAborted();
			} else if (opts.headPreview === "table-only") {
				await engine.initHeadPreviewTableOnly();
				opts.signal?.throwIfAborted();
			}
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
				runCleanupSafely(() => engine!.destroy());
			} else {
				runCleanupSafely(() => loaded.preQuantized.pagedCpuEmbed?.destroy());
				runCleanupSafely(() => loaded.preQuantized.progressive?.stop());
				runCleanupSafely(() => loaded.preQuantized.boundedExperts?.stop());
				for (const b of loaded.preQuantized.ownedBuffers) destroyResourceSafely(b);
				for (const b of loaded.bankBuffers) destroyResourceSafely(b);
			}
			throw err;
		} finally {
			loaded.cpuMeta.clear();
		}
	}

	private async initHeadPreview(forceWorkgroup: boolean): Promise<void> {
		const head = this.quantizedProjections.get(this.unembedWeight);
		if (this.lmHeadFormat !== "q4" || !head) return;
		const { reduce, q4RowsPerSubgroup } = createInklingDenseQuantPipelines(this.device, { forceWorkgroup, lazy: true });
		const preview = await InklingHeadPreview.create(this.device, {
			rows: this.config.unpaddedVocabSize,
			cols: this.config.hiddenSize,
			softcap: this.config.finalLogitSoftcapping,
			lo4: head.weights[0]!,
			meta: head.weights[1]!,
			hidden: this.finalHiddenBuf,
			scores: this.logitsBuf,
			token: this.argmaxTokenBuf,
			useSubgroups: reduce === "subgroup",
			rowsPerSubgroup: q4RowsPerSubgroup,
		});
		if (!preview) return;
		this.ownedBuffers.push(...preview.buffers);
		this.headPreview = preview;
	}

	private async initHeadPreviewTableOnly(): Promise<void> {
		const head = this.quantizedProjections.get(this.unembedWeight);
		if (this.lmHeadFormat !== "q4" || !head) return;
		const table = await InklingHeadPreview.buildTableOnly(this.device, {
			rows: this.config.unpaddedVocabSize,
			cols: this.config.hiddenSize,
			lo4: head.weights[0]!,
			meta: head.weights[1]!,
		});
		if (!table) return;
		this.ownedBuffers.push(table);
		this.headPreviewTableOnlyBuf = table;
	}

	/** Shared 42.74 MiB RaBitQ head preview table (null when `headPreview` is off or engine is destroyed), borrowable by drafters at +0 B VRAM. */
	getHeadPreviewTable(): GPUBuffer | null {
		return this.destroyed ? null : (this.headPreview?.tableBuffer ?? this.headPreviewTableOnlyBuf);
	}

	/**
	 * Shared disjoint-lifetime `verify_logits` scratch buffer (`>= 8 * unpaddedVocabSize * 4` B = `6.11 MiB` on Inkling 2 Mini),
	 * borrowable by a paired speculative drafter (`borrowed.logitsScratch`) that runs sequentially before/after target verify (-5.34 MiB, 0-ULP).
	 * Owned by the engine for its entire lifetime (destroyed only in `engine.destroy()`). Returns null if destroyed or exceeding device limits.
	 */
	getVerifyLogitsScratch(minBytes = 0): GPUBuffer | null {
		if (this.destroyed) return null;
		if (typeof minBytes !== "number" || !Number.isFinite(minBytes) || minBytes < 0) return null;
		const defaultBytes = DFLASH_TREE_MAX_WIDTH * this.config.unpaddedVocabSize * 4;
		const reqBytes = Math.ceil(Math.max(defaultBytes, minBytes) / 16) * 16;
		const maxBuf = Math.min(this.device.limits.maxBufferSize, this.device.limits.maxStorageBufferBindingSize);
		if (reqBytes > maxBuf) return null;
		if (this.sharedVerifyLogitsBuf) {
			return this.sharedVerifyLogitsBuf.size >= reqBytes ? this.sharedVerifyLogitsBuf : null;
		}
		const reqUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
		const existing = this.verifyCache?.logits;
		if (
			existing &&
			existing.size >= reqBytes &&
			(typeof existing.usage !== "number" || (existing.usage & reqUsage) === reqUsage)
		) {
			this.sharedVerifyLogitsBuf = existing;
			this.ownedBuffers.push(existing);
			return existing;
		}
		const buf = this.device.createBuffer({
			label: "verify_logits",
			size: reqBytes,
			usage: reqUsage,
		});
		this.sharedVerifyLogitsBuf = buf;
		this.ownedBuffers.push(buf);
		if (this.verifyCache && !this.verifyCache.logits && buf.size >= this.verifyCache.capT * this.config.unpaddedVocabSize * 4) {
			this.verifyCache.logits = buf;
		}
		return buf;
	}

	/**
	 * Public zero-copy weight & scratch bindings for pairing a speculative drafter (e.g. `InklingDFlash2Drafter`)
	 * with this `InklingRealEngine` without private-field access.
	 */
	getDrafterWeightBindings(): InklingRealDrafterBindings {
		this.assertAlive();
		const embed = this.embedWeight
			? { buffer: this.embedWeight.buffer, offset: this.embedWeight.offset, size: this.embedWeight.size }
			: null;
		const supportsTwoRowAnchorEmbed = Boolean(
			this.cpuEmbedUploader && this.cpuEmbedUploader.table.spec.dtype === "bf16",
		);
		let unembedQ4: InklingRealDrafterBindings["unembedQ4"] = null;
		if (this.lmHeadFormat === "q4") {
			const head = this.quantizedProjections.get(this.unembedWeight);
			if (head && head.weights.length === 2) {
				const [lo4, meta] = head.weights as [GPUBuffer, GPUBuffer];
				unembedQ4 = {
					format: "q4_g64",
					lo4: { buffer: lo4, offset: 0, size: lo4.size },
					meta: { buffer: meta, offset: 0, size: meta.size },
				};
			}
		}
		return {
			embed,
			supportsTwoRowAnchorEmbed,
			unembedQ4,
			headPreviewTable: this.getHeadPreviewTable(),
			logitsScratch: this.getVerifyLogitsScratch(),
		};
	}

	/**
	 * Upload one raw BF16 embedding row (`hiddenSize * 2` bytes) for `tokenId` into a caller-owned GPU buffer
	 * (e.g. a two-row `[anchor, mask]` DFlash 2 anchor buffer when `embedPlacement !== "gpu"`).
	 */
	async copyBf16EmbedRowToGpu(
		tokenId: number,
		dst: GPUBuffer,
		dstByteOffset = 0,
		signal?: AbortSignal,
	): Promise<void> {
		this.assertAlive();
		signal?.throwIfAborted();
		this.assertToken(tokenId);
		const rowBytes = this.config.hiddenSize * 2;
		if (!dst || typeof dst.size !== "number") {
			throw new TypeError("copyBf16EmbedRowToGpu requires a valid GPUBuffer");
		}
		if (typeof dst.usage === "number" && (dst.usage & GPUBufferUsage.COPY_DST) === 0) {
			throw new RangeError("copyBf16EmbedRowToGpu target buffer requires COPY_DST usage");
		}
		if (
			!Number.isSafeInteger(dstByteOffset) ||
			dstByteOffset < 0 ||
			dstByteOffset % 4 !== 0 ||
			dstByteOffset + rowBytes > dst.size
		) {
			throw new RangeError(
				`copyBf16EmbedRowToGpu offset ${dstByteOffset} + ${rowBytes} out of bounds for buffer (${dst.size} B)`,
			);
		}
		const uploader = this.cpuEmbedUploader;
		if (!uploader || uploader.table.spec.dtype !== "bf16") {
			throw new Error("InklingRealEngine has no CPU BF16 embedding table for two-row anchor upload");
		}
		if (this.pagedCpuEmbed && !this.pagedCpuEmbed.hasRow(tokenId)) {
			await this.pagedCpuEmbed.ensureRows([tokenId], signal);
			this.assertAlive();
			signal?.throwIfAborted();
		}
		const raw = uploader.table.gatherRawRows([tokenId]).view;
		if (raw.byteLength !== rowBytes) {
			throw new RangeError(`Expected ${rowBytes}-byte BF16 embed row, got ${raw.byteLength}`);
		}
		this.device.queue.writeBuffer(dst, dstByteOffset, raw.buffer, raw.byteOffset, raw.byteLength);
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

	/** True when `decodeStream({ pipelined: true })` can keep two decode steps in flight on this engine. */
	get canPipelineDecode(): boolean {
		if (this.embedsFromCpu) return false;
		if (this.hasColdProgressiveExperts) return false;
		if (!this.hasBoundedExperts) return true;
		return (
			this.boundedIndirectGate &&
			this.boundedGateStartVisit === 0 &&
			(this.q3Kernel === "stream" || this.moeFormat === "trellis") &&
			this.schedule.length <= BOUNDED_GATE_MAX_VISITS &&
			this.config.numExpertsPerTok <= BOUNDED_GATE_MAX_TOPK
		);
	}

	/** Live bounded GPU expert slot cache telemetry, or `null` when running full-resident experts. */
	get boundedExpertStats(): BoundedExpertCacheStats | null {
		return this.boundedExperts?.getStats() ?? null;
	}

	/** Verified fixed expert subset identity when running a bound expert subset, or `null` for full-model runs (#27947). */
	get expertSubsetIdentity(): ResolvedFixedExpertSubsetIdentity | null {
		return this.resolvedExpertSubsetIdentity;
	}

	/** Reset bounded GPU expert slot cache hit/miss/byte counters (keeps currently cached GPU slots warm). */
	resetBoundedExpertStats(): void {
		this.boundedExperts?.resetStats();
	}

	/**
	 * Opt-in local raw top-k expert-choice trace capture on bounded runs (off by default, zero extra GPU readbacks).
	 * Returns `true` if a bounded expert controller is active and tracing started.
	 */
	startBoundedExpertTrace(opts?: BoundedExpertChoiceTraceOptions): boolean {
		if (!this.boundedExperts) return false;
		this.boundedExperts.startExpertChoiceTrace(opts);
		return true;
	}

	/** Stop and return the active bounded expert-choice trace capture, or `null` if none is active. */
	finishBoundedExpertTrace(): BoundedExpertChoiceTraceCapture | null {
		return this.boundedExperts?.stopExpertChoiceTrace() ?? null;
	}

	/** Pause background OPFS & GPU expert fill (ref-counted). */
	pauseBackgroundFill(): void {
		this.progressiveExperts?.pauseBackground();
		const uploads = this.boundedExperts?.backgroundUploads;
		if (uploads && this.boundedFillPauses++ === 0) uploads.pause();
	}

	/** Resume background OPFS & GPU expert fill (ref-counted). */
	resumeBackgroundFill(): void {
		this.progressiveExperts?.resumeBackground();
		// An extra public resume must never release the engine's own hold.
		if (this.boundedFillPauses && --this.boundedFillPauses === 0) this.boundedExperts?.backgroundUploads?.resume();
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
			destroyResourceSafely(buf);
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

	private verifyCacheBytes(): number {
		const cache = this.verifyCache;
		if (!cache) return 0;
		const ownLogitsBytes = cache.logits && cache.logits !== this.sharedVerifyLogitsBuf ? cache.logits.size : 0;
		let total = cache.rows.size + cache.picksBuf.size + cache.read.size + ownLogitsBytes + (cache.sample?.paramsBuf.size ?? 0);
		for (const b of cache.arena.buffers) total += b.size;
		if (cache.rollback) {
			total += cache.rollback.history.size + cache.rollback.saved.size;
			total +=
				(cache.rollback.slotsData?.size ?? 0) +
				(cache.rollback.slotsMeta?.size ?? 0) +
				(cache.rollback.params?.size ?? 0);
		}
		if (cache.tree) {
			const tr = cache.tree;
			total +=
				tr.kvStage.size +
				tr.attnStage.size +
				tr.mlpStage.size +
				tr.kv35StagedData.size +
				tr.kv35StagedMeta.size +
				tr.pm.size +
				tr.pl.size +
				(tr.po === cache.logits ? 0 : tr.po.size) +
				tr.prepSlideU.size +
				tr.prepGlobU.size +
				tr.attnSlideU.size +
				tr.attnGlobU.size +
				tr.kvCommitSlideU.size +
				tr.kvCommitGlobU.size +
				tr.cpuTokensBuf.size +
				tr.cpuParentsBuf.size +
				tr.cpuMetaBuf.size +
				tr.gpuMetaReadBuf.size +
				tr.specArgmax1Uni.size +
				tr.argmaxChunkVal.size +
				tr.argmaxChunkIdx.size +
				tr.chooseUni.size +
				tr.picksBuf.size +
				tr.acceptStateBuf.size +
				tr.acceptReadBuf.size;
			if (tr.tapBufs) {
				for (const tb of tr.tapBufs.values()) total += tb.size;
			}
		}
		return total;
	}

	private destroyVerifyTreeCache(cache: NonNullable<InklingRealEngine["verifyCache"]>): void {
		const tr = cache.tree;
		if (!tr) return;
		cache.tree = null;
		destroyResourceSafely(tr.kvStage);
		destroyResourceSafely(tr.attnStage);
		destroyResourceSafely(tr.mlpStage);
		destroyResourceSafely(tr.kv35StagedData);
		destroyResourceSafely(tr.kv35StagedMeta);
		destroyResourceSafely(tr.pm);
		destroyResourceSafely(tr.pl);
		if (tr.po !== cache.logits) destroyResourceSafely(tr.po);
		destroyResourceSafely(tr.prepSlideU);
		destroyResourceSafely(tr.prepGlobU);
		destroyResourceSafely(tr.attnSlideU);
		destroyResourceSafely(tr.attnGlobU);
		destroyResourceSafely(tr.kvCommitSlideU);
		destroyResourceSafely(tr.kvCommitGlobU);
		destroyResourceSafely(tr.cpuTokensBuf);
		destroyResourceSafely(tr.cpuParentsBuf);
		destroyResourceSafely(tr.cpuMetaBuf);
		destroyResourceSafely(tr.gpuMetaReadBuf);
		destroyResourceSafely(tr.specArgmax1Uni);
		destroyResourceSafely(tr.argmaxChunkVal);
		destroyResourceSafely(tr.argmaxChunkIdx);
		destroyResourceSafely(tr.chooseUni);
		destroyResourceSafely(tr.picksBuf);
		destroyResourceSafely(tr.acceptStateBuf);
		destroyResourceSafely(tr.acceptReadBuf);
		if (tr.tapBufs) {
			for (const tb of tr.tapBufs.values()) destroyResourceSafely(tb);
		}
	}

	/** Destroy any cached persistent verify arena, rollback/tree buffers, and bind groups. */
	private destroyVerifyCache(): void {
		const cache = this.verifyCache;
		if (!cache) return;
		this.verifyCache = null;
		this.destroyVerifyTreeCache(cache);
		runCleanupSafely(() => cache.prefill.destroyArena(cache.arena));
		destroyResourceSafely(cache.rows);
		destroyResourceSafely(cache.picksBuf);
		destroyResourceSafely(cache.read);
		if (cache.logits && cache.logits !== this.sharedVerifyLogitsBuf) {
			destroyResourceSafely(cache.logits);
		}
		if (cache.sample) {
			destroyResourceSafely(cache.sample.paramsBuf);
		}
		if (cache.rollback) {
			destroyResourceSafely(cache.rollback.history);
			destroyResourceSafely(cache.rollback.saved);
			destroyResourceSafely(cache.rollback.slotsData);
			destroyResourceSafely(cache.rollback.slotsMeta);
			destroyResourceSafely(cache.rollback.params);
		}
		cache.headBindGroups.clear();
	}

	/** Bytes in GPU buffers owned by the loaded engine, excluding per-token staging buffers. */
	get residentGpuBufferBytes(): number {
		this.assertAlive();
		return this.ownedBuffers.reduce((total, buffer) => total + buffer.size, 0) + this.verifyCacheBytes();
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

	/** Active history KV bytes and per-visit counters across all histories. See residentGpuBufferBytes for total storage. */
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

	/** Rebuild a shorter public call on this engine's weights, one writer at a time.
	 * Reserve enough positions for both histories up front. Finish or cancel before
	 * growing again. A switch moves no GPU data. It requires an idle engine, including
	 * draining any private fork. Only the original can start a private fork until keep().
	 * The caller still owns playback, cutover and the public generation counter.
	 */
	async createVoiceHistoryPair(capacity = this.allocatedGlobalPositions): Promise<InklingVoiceHistoryPair> {
		return this.runExclusive(async () => {
			if (this.voiceHistory) throw new Error("A voice history pair is already open");
			if (this.kvFormat !== "kv35_hadamard") throw new Error("Voice histories require KV35");
			await this.ensureGlobalPositions(capacity);
			this.assertAlive();
			const fields = ["slotA", "slotB", "kConvState", "vConvState", "attnConvState", "mlpConvState"] as const;
			const spare: GPUBuffer[] = [];
			const free = () => { for (const buffer of spare) destroyResourceSafely(buffer); };
			try {
				await this.inGpuErrorScopes(() => {
					for (const visit of this.visitCaches) for (const key of fields) {
						const { size, usage } = visit[key];
						spare.push(this.device.createBuffer({ size, usage }));
					}
				}, () => {});
				this.assertAlive();
			} catch (error) {
				free();
				throw error;
			}
			this.ownedBuffers.push(...spare);
			this.stateSnapshots ??= new InklingStateSnapshots(this.device, "InklingRealEngine");
			let inactiveSnapshots = new InklingStateSnapshots(this.device, "InklingRealEngine");
			let encoders: typeof this.attentionEncoders = new Map();
			let otherPosition = 0;
			let closed = false;
			const history = (): InklingVoiceHistory => {
				const side = Object.freeze({ get currentPosition(): number { return position(side); } });
				return side;
			};
			const original = history(), candidate = history();
			let active = original;
			const position = (side: InklingVoiceHistory) => {
				this.assertAlive();
				if (closed || (side !== original && side !== candidate)) throw new Error("Stale voice history");
				return side === active ? this.position : otherPosition;
			};
			const select = (side: InklingVoiceHistory) => {
				this.assertIdle();
				position(side);
				if (active === side) return;
				// Prebuilt encoders and verification scratch can retain bindings to a specific history.
				this.destroyVerifyCache();
				[this.attentionEncoders, encoders] = [encoders, this.attentionEncoders];
				inactiveSnapshots.resumeAfterSwitch(this.stateSnapshots!);
				[this.stateSnapshots, inactiveSnapshots] = [inactiveSnapshots, this.stateSnapshots!];
				let i = 0;
				for (const visit of this.visitCaches) for (const key of fields) {
					const buffer = visit[key];
					visit[key] = spare[i]!;
					spare[i++] = buffer;
				}
				[this.position, otherPosition] = [otherPosition, this.position];
				active = side;
			};
			const retire = () => {
				closed = true;
				this.voiceHistory = null;
				inactiveSnapshots.destroyAll();
				encoders.clear();
				// Engine destruction already frees every buffer on the owner list.
				if (!this.destroyed) {
					this.bindGroupCache.clear();
					const retired = new Set(spare);
					let n = 0;
					for (const buffer of this.ownedBuffers) if (!retired.has(buffer)) this.ownedBuffers[n++] = buffer;
					this.ownedBuffers.length = n;
					free();
				}
				spare.length = 0;
			};
			this.voiceHistory = { retire, isCandidate: () => active === candidate };
			const keep = (side: InklingVoiceHistory, expectedPosition: number) => {
				this.assertIdle();
				if (position(side) !== expectedPosition) throw new Error("Voice history position changed");
				select(side);
				retire();
			};
			return {
				original, candidate, get active() { return active; },
				capacity: this.allocatedGlobalPositions,
				extraBytes: spare.reduce((sum, buffer) => sum + buffer.size, 0),
				select, keep,
				cancel: () => { if (!closed && !this.destroyed) keep(original, position(original)); },
			};
		});
	}

	/** Optional two-row voice decoder. The engine is exclusive while a fork is open.
	 * Call discardFork and await drained() before returning to ordinary decoding.
	 * The regular single-stream path owns no paired buffers or pipelines.
	 */
	async createVoiceFork(options: InklingVoiceForkOptions): Promise<InklingVoiceFork> {
		this.assertIdle();
		const { createInklingRealVoiceFork } = await import("./inkling-real-voice-fork.ts");
		this.assertIdle();
		return this.inGpuErrorScopes(
			() => createInklingRealVoiceFork(this.voiceForkResources(), options),
			(fork) => { void fork.destroy().catch(() => {}); },
		);
	}

	// Narrow, typed access for the optional decoder, without exporting mutable engine state.
	private voiceForkResources() {
		const engine = this;
		return {
			destroyed: this.destroyAbort.signal,
			set position(value: number) { engine.position = value; },
			get position() { return engine.position; },
			get sampling() { return engine.sampling; },
			get headPreview() { return engine.headPreview; },
			get useFusedVisitOps() { return engine.useFusedVisitOps; },
			get regDepthMixTail() { return engine.regDepthMixTail; },
			get batchedDepthMixTail() { return engine.batchedDepthMixTail; },
			get fusedAttnProjections() { return engine.fusedAttnProjections; },
			assertAlive: this.assertAlive.bind(this),
			assertIdle: this.assertIdle.bind(this),
			assertToken: this.assertToken.bind(this),
			ensureGlobalPositions: this.ensureGlobalPositions.bind(this),
			runExclusive: <T>(run: () => Promise<T>) => this.runExclusive(() => {
				// The unfinished candidate can have the same position as a public fork ticket.
				if (this.voiceHistory?.isCandidate()) throw new Error("Cannot fork a provisional voice history");
				return run();
			}),
			getCopyFillUniform: this.getCopyFillUniform.bind(this),
			getCrossPassCachedUniform: this.getCrossPassCachedUniform.bind(this),
			getFusedTailUniform: this.getFusedTailUniform.bind(this),
			getMsgDownFusedUniform: this.getMsgDownFusedUniform.bind(this),
			getMsgPostVec4Uniform: this.getMsgPostVec4Uniform.bind(this),
			getMsgUpUniform: this.getMsgUpUniform.bind(this),
			allMessagesBuf: this.allMessagesBuf,
			argmaxGroups: this.argmaxGroups,
			argmaxIdxBuf: this.argmaxIdxBuf,
			argmaxParamsBuf: this.argmaxParamsBuf,
			argmaxPass1Pipe: this.argmaxPass1Pipe,
			argmaxPass2Pipe: this.argmaxPass2Pipe,
			argmaxValBuf: this.argmaxValBuf,
			bf16Pipes: this.bf16Pipes,
			boundedExperts: this.boundedExperts,
			config: this.config,
			copyFillPipe: this.copyFillPipe,
			cpuEmbedUploader: this.cpuEmbedUploader,
			device: this.device,
			dummyNormBuf: this.dummyNormBuf,
			embedNormBf16: this.embedNormBf16,
			finalNormF32Buf: this.finalNormF32Buf,
			fusedAttnProjection: this.fusedAttnProjection,
			fusedVisitPipes: this.fusedVisitPipes,
			hasBoundedExperts: this.hasBoundedExperts,
			hasColdProgressiveExperts: this.hasColdProgressiveExperts,
			kvFormat: this.kvFormat,
			layers: this.layers,
			loopPipes: this.loopPipes,
			maxGlobalPositions: this.maxGlobalPositions,
			messageQueriesBuf: this.messageQueriesBuf,
			msgPartialsBuf: this.msgPartialsBuf,
			normBlocksBuf: this.normBlocksBuf,
			outputQuery: this.outputQuery,
			pagedCpuEmbed: this.pagedCpuEmbed,
			q25Compact19: this.q25Compact19,
			q25Compact20: this.q25Compact20,
			q25DownL2: this.q25DownL2,
			q25Moe: this.q25Moe,
			q3Kernel: this.q3Kernel,
			q4HeadRows: this.q4HeadRows,
			quantizedProjections: this.quantizedProjections,
			rmsNormBf16Pipe: this.rmsNormBf16Pipe,
			rmsParamsBuf: this.rmsParamsBuf,
			routerTopKParamsBuf: this.routerTopKParamsBuf,
			schedule: this.schedule,
			sconvHParamsBuf: this.sconvHParamsBuf,
			unembedWeight: this.unembedWeight,
			vecAddHParamsBuf: this.vecAddHParamsBuf,
			vecAddPipe: this.vecAddPipe,
			visitCaches: this.visitCaches,
			messageGateDownPolicy: this.messageGateDownPolicy,
			reduceMode: this.reduceMode,
		};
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
				blockHeads: blocked ? this.config.numKeyValueHeads : 1,
			};
		});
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
					err instanceof GlobalKvGrewDuringExport ||
					(!this.destroyed && snapshot.valid && this.globalGrowthEpoch !== epoch);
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
			throw new RangeError(`InklingRealEngine: invalid maxStateBytes ${maxStateBytes}`);
		}
		return this.withStableGlobalKv(snapshot, (checkEpoch) => {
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
		if (typeof maxStateBytes !== "number" || Number.isNaN(maxStateBytes) || maxStateBytes < 0) {
			throw new RangeError(`InklingRealEngine: invalid maxStateBytes ${maxStateBytes}`);
		}
		return this.withStableGlobalKv(snapshot, (checkEpoch) => {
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
					blockHeads: g.blockHeads,
				};
			});
			return this.stateSnapshots.exportSnapshotRange(snapshot, this.stateLayout(), globals, startPosition, checkEpoch);
		});
	}

	/** Bytes `exportState` returns for a snapshot at `position`, without reading anything back. */
	exportBytes(position: number): number {
		this.assertAlive();
		if (!Number.isSafeInteger(position) || position < 0 || position > this.maxGlobalPositions) {
			throw new RangeError(`InklingRealEngine: position ${position} exceeds maxGlobalPositions ${this.maxGlobalPositions}`);
		}
		const blocked = this.kvFormat === "kv35_hadamard";
		const targetSlots =
			position <= this.allocatedGlobalPositions
				? this.allocatedGlobalPositions
				: this.nextAllocatedGlobalPositions(position);
		const exportSlots = blocked
			? Math.ceil(position / 8) * 8
			: Math.min(targetSlots, Math.ceil(position / 8) * 8);
		let bytes = 0;
		for (const step of this.schedule) {
			if (step.isSliding) continue;
			const vc = this.visitCaches[step.cacheIdx]!;
			const padded = blocked ? Math.ceil(vc.slots / 8) * 8 : vc.slots;
			if (padded <= 0 || vc.slotA.size % padded !== 0 || vc.slotB.size % padded !== 0) {
				throw new RangeError(`InklingRealEngine: KV buffer size is not divisible by ${padded} slots`);
			}
			bytes += exportSlots * (vc.slotA.size / padded) + exportSlots * (vc.slotB.size / padded);
		}
		for (const buffer of this.stateSources()) bytes += buffer.size;
		return bytes;
	}

	/** Validate engine/layout/part lengths before growing lazy global KV buffers on GPU. */
	private validateImportPreflight(header: InklingStateImportHeader): void {
		if (!Number.isSafeInteger(header.position) || header.position < 0 || header.position > this.maxGlobalPositions) {
			throw new RangeError(`InklingRealEngine: exported position ${header.position} exceeds maxGlobalPositions`);
		}
		if (header.engine !== "InklingRealEngine" || header.layout !== this.stateLayout()) {
			throw new Error("InklingRealEngine: exported state is for a different engine or layout");
		}
		const globals = this.globalKvBuffers();
		const sources = this.stateSources();
		if (!Array.isArray(header.partLengths) || header.partLengths.length !== globals.length + 1) {
			throw new Error(
				`InklingRealEngine: exported state has ${Array.isArray(header.partLengths) ? header.partLengths.length : "invalid"} parts`,
			);
		}
		let expectedSnap = 0;
		for (const b of sources) {
			if (!Number.isSafeInteger(b.size) || b.size < 0 || b.size % 4 !== 0) {
				throw new RangeError(`InklingRealEngine: state buffer size ${b.size} is not a multiple of 4`);
			}
			expectedSnap += b.size;
		}
		if (header.partLengths[globals.length] !== expectedSnap) {
			throw new Error("InklingRealEngine: exported state bytes do not match the engine");
		}
		const blocked = this.kvFormat === "kv35_hadamard";
		const slotDivisor = blocked
			? Math.ceil(this.allocatedGlobalPositions / 8) * 8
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
				throw new Error("InklingRealEngine: exported KV prefix length does not match the saved position");
			}
		}
	}

	/** Load a state from `exportState` (same layout, enough positions); snapshots above `preserveSnapshotsThrough` become invalid. */
	async importState(
		state: InklingExportedState,
		_prefixTokens?: readonly number[],
		preserveSnapshotsThrough?: number,
	): Promise<void> {
		await this.runExclusive(async () => {
			if (!Array.isArray(state.parts)) {
				throw new Error("InklingRealEngine: exported state parts must be an array");
			}
			this.validateImportPreflight({
				engine: state.engine,
				layout: state.layout,
				position: state.position,
				partLengths: state.parts.map((p) => p.byteLength),
			});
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
			this.validateImportPreflight(header);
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
		const enc = this.device.createCommandEncoder({ label: "real_reset" });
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
	private canUseSubgroupSpecArgmax1(): boolean {
		const wgslFeatures =
			typeof navigator !== "undefined"
				? (navigator as Navigator & { gpu?: { wgslLanguageFeatures?: ReadonlySet<string> } }).gpu?.wgslLanguageFeatures
				: undefined;
		return (
			this.prefillUseSubgroups &&
			this.device.features.has("subgroups") &&
			(wgslFeatures === undefined || wgslFeatures.has("subgroup_id"))
		);
	}

	async setSampling(s: InklingSampling | null): Promise<void> {
		this.assertIdle();
		const next = snapshotSampling(s);
		const seq = ++this.samplingSeq;
		this.sampling = null;
		if (next && !this.sampledPass1) {
			const pipe = await compileSampledPipeline(this.device, "inkling_argmax_pass1_sampled", sampledRealArgmaxPass1WGSL(ARGMAX_PASS1_WGSL));
			this.assertAlive();
			if (!this.sampledPass1) {
				const params = this.device.createBuffer({ size: SAMPLE_PARAMS_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
				this.ownedBuffers.push(params);
				this.sampledPass1 = { pipe, params };
			}
		}
		if (next && !this.sampledSpecTreeArgmax1Pipe && this.quantizedProjections.has(this.unembedWeight) && this.q4HeadRows) {
			const useSubgroup = this.canUseSubgroupSpecArgmax1();
			const pipe = await compileSampledPipeline(
				this.device,
				useSubgroup ? "verify_tree_spec_argmax_pass1_sampled" : "verify_tree_spec_argmax_pass1_wg_sampled",
				sampledSpecTreeArgmaxPass1WGSL(useSubgroup ? SPEC_ARGMAX_PASS1_WGSL : SPEC_ARGMAX_PASS1_WG_WGSL),
			);
			this.assertAlive();
			if (!this.sampledSpecTreeArgmax1Pipe) {
				this.sampledSpecTreeArgmax1Pipe = pipe;
			}
		}
		if (next) await this.headPreview?.enableSampling(this.sampledPass1!.params);
		if (seq === this.samplingSeq) {
			this.assertIdle();
			this.sampling = next;
		}
	}

	/**
	 * Append one token ID or a hiddenSize-wide embedding before input normalization. An embedding
	 * consumes one position and returns tokenId = -1. Use captureTaps for the final hidden state.
	 * Reads back only 4 bytes (nextToken) unless `readLogits` or `captureTaps` are requested.
	 */
	async forwardToken(input: number | Float32Array, opts: InklingStepOptions = {}): Promise<InklingGpuStepResult> {
		if (opts.onFinalTap !== undefined && typeof opts.onFinalTap !== "function") {
			throw new TypeError("onFinalTap must be a function");
		}
		const cleanOpts: InternalInklingStepOptions = {
			signal: opts.signal,
			pacing: opts.pacing,
			profileStages: opts.profileStages,
			readLogits: opts.readLogits,
			captureTaps: opts.captureTaps,
			onFinalTap: opts.onFinalTap,
		};
		if (typeof input === "number") return this.runExclusive(() => this.runToken(input, cleanOpts));
		if (!(input instanceof Float32Array) || input.length !== this.config.hiddenSize) {
			throw new RangeError(`Expected a Float32Array of length ${this.config.hiddenSize}`);
		}
		// The caller can reuse its frame while we wait for GPU initialization or cache growth.
		const row = new Float32Array(input);
		if (!row.every(Number.isFinite)) throw new RangeError("Embedding values must be finite");
		return this.runExclusive(() => this.runToken(row, cleanOpts));
	}

	/**
	 * Append already-computed, pre-normalization speech embeddings and skip the vocabulary head.
	 * The caller owns the next token. After failure or cancellation, restore a snapshot or reset.
	 * Groups of 16 opt into the bounded Q25 path. Set batchShortTail for a final group of 8–15.
	 * Smaller tails and pacing limits below 16 use the serial path.
	 */
	async prefillEmbeddings(
		input: Float32Array,
		opts: Pick<InklingStepOptions, "signal" | "pacing"> & { batchShortTail?: boolean } = {},
	): Promise<void> {
		const H = this.config.hiddenSize;
		if (!(input instanceof Float32Array) || input.length === 0 || input.length % H !== 0) {
			throw new RangeError("Expected complete embedding rows");
		}
		const rows = input.length / H;
		const { signal, pacing } = opts;
		signal?.throwIfAborted();
		this.assertCapacity(rows);
		// Copy before waiting for device readiness or cache growth. Callers may immediately reuse their frame.
		const owned = new Float32Array(input);
		if (!owned.every(Number.isFinite)) throw new RangeError("Embedding values must be finite");
		const gap = pacing?.prefillChunkGapMs ?? 0;
		const sleep = pacing?.sleep ?? sleepAbortable;
		const limit = pacing?.maxPrefillChunkTokens ?? 0;
		const minRows = opts.batchShortTail === true ? 8 : 16;
		const grouped = this.useBatchedPrefill && rows >= minRows && (limit <= 0 || limit >= 16);

		return this.runExclusive(async () => {
			signal?.throwIfAborted();
			if (this.position + rows > this.allocatedGlobalPositions) {
				await this.ensureGlobalPositions(this.position + rows);
				signal?.throwIfAborted();
			}
			let i = 0;
			try {
				if (grouped) {
					const host = this.buildBatchedPrefillHost();
					if (!host || !host.boundedExperts?.plan.isBounded || InklingRealBatchedPrefill.chooseCapT(host, 16) < 16) {
						throw new RangeError("Grouped speech prefill needs a bounded Q25 engine with room for 16 rows");
					}
					const prefill = this.batchedPrefill ??= new InklingRealBatchedPrefill(host);
					const arena = prefill.allocateArena(host, 16);
					try {
						while (i + minRows <= rows) {
							signal?.throwIfAborted();
							const end = Math.min(i + 16, rows);
							const chunk = owned.subarray(i * H, end * H);
							await prefill.encodeAndSubmitChunkDemand(host, arena, chunk, this.position, {
								signal, earlyBoundedPrefill: false,
							});
							await waitQueueWorkDone(this.device, signal);
							this.position += end - i;
							i = end;
							prefill.destroyEphemeral(arena);
							if (gap > 0 && i < rows) await sleep(gap, signal);
						}
					} finally {
						runCleanupSafely(() => prefill.destroyArena(arena));
					}
				}
				for (; i < rows; i++) {
					signal?.throwIfAborted();
					await this.runToken(owned.subarray(i * H, (i + 1) * H), { signal }, true);
					if (this.hasBoundedExperts || (i + 1) % PREFILL_SUBMITS_IN_FLIGHT === 0 || i + 1 === rows) {
						await waitQueueWorkDone(this.device, signal);
						if (gap > 0 && i + 1 < rows) await sleep(gap, signal);
					}
				}
				signal?.throwIfAborted();
			} catch (error) {
				await drainQueueOnError(this.device, signal);
				throw error;
			}
		});
	}

	/**
	 * Append one final speech group followed by known marker IDs. The last
	 * marker predicts the first answer token. For 1–4 listener rows, set batchShortTail explicitly.
	 * Restore or reset on failure.
	 */
	async predictSpeechSuffix(
		input: Float32Array, suffix: readonly number[],
		opts: Pick<InklingStepOptions, "signal" | "readLogits" | "onFinalTap"> & { batchShortTail?: boolean } = {},
	) {
		const { signal, onFinalTap } = opts;
		const inspect = opts.readLogits === true;
		signal?.throwIfAborted();
		if (onFinalTap !== undefined && typeof onFinalTap !== "function") throw new TypeError("Invalid final tap");
		if (!Array.isArray(suffix) || suffix.length !== 3) throw new RangeError("Expected three role tokens");
		const ids = [...suffix];
		for (const id of ids) this.assertToken(id);
		const H = this.config.hiddenSize;
		const V = this.config.unpaddedVocabSize;
		const n = input.length / H;
		const T = n + ids.length;
		const shortSpeechSuffix = opts.batchShortTail === true && T < 8;
		if (!(input instanceof Float32Array) || !Number.isInteger(n) || T < (shortSpeechSuffix ? 4 : 8) || T > 16) {
			throw new RangeError(opts.batchShortTail ? "Expected 1 to 13 complete speech rows" : "Expected 5 to 13 complete speech rows");
		}
		const rows = new Float32Array(T * H);
		rows.set(input);
		if (!rows.every(Number.isFinite)) throw new RangeError("Non-finite speech embedding");

		return this.runExclusive(async () => {
			signal?.throwIfAborted();
			this.assertCapacity(T);
			const table = this.pagedCpuEmbed;
			if (!this.useBatchedPrefill || !table || !this.embedsFromCpu || this.usesGpuQ4Embed ||
				this.sampling || this.headPreview?.ready(false) || !table.fitsDistinctInCapacity(ids)) {
				throw new RangeError("Expected paged CPU embeddings, full greedy head and grouped speech");
			}
			const start = this.position;
			if (start + T > this.allocatedGlobalPositions) await this.ensureGlobalPositions(start + T);
			signal?.throwIfAborted();
			const host = this.buildBatchedPrefillHost();
			if (!host?.boundedExperts?.plan.isBounded || InklingRealBatchedPrefill.chooseCapT(host, 16) < 16) {
				throw new RangeError("Expected bounded speech prefill with room for 16 rows");
			}
			// Use the same BF16-to-F32 expansion as the direct CPU uploader.
			await table.ensureRows(ids, signal);
			signal?.throwIfAborted();
			const tail = rows.subarray(n * H);
			table.lookupF32(ids, tail);
			if (!tail.every(Number.isFinite)) throw new RangeError("Non-finite marker embedding");
			const prefill = this.batchedPrefill ??= new InklingRealBatchedPrefill(host);
			const arena = prefill.allocateArena(host, 16);
			let hidden: GPUBuffer | undefined, read: GPUBuffer | undefined;
			try {
				hidden = this.device.createBuffer({
					label: "speech_suffix_hidden", size: T * H * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
				});
				await prefill.encodeAndSubmitChunkDemand(host, arena, rows, start, {
					signal, earlyBoundedPrefill: false, shortSpeechSuffix,
					finalHidden: { outputQuery: this.outputQuery, finalNormF32: this.finalNormF32Buf, out: hidden },
				});
				signal?.throwIfAborted();
				const count = inspect ? ids.length : 1;
				const readHidden = inspect || onFinalTap !== undefined;
				const stride = 1 + (readHidden ? H : 0) + (inspect ? V : 0);
				read = this.device.createBuffer({
					label: "speech_suffix_read", size: count * stride * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
				});
				const enc = this.device.createCommandEncoder({ label: "speech_suffix_head" });
				for (let j = 0; j < count; j++) {
					const off = j * stride * 4;
					enc.copyBufferToBuffer(hidden, (T - count + j) * H * 4, this.finalHiddenBuf, 0, H * 4);
					const pass = enc.beginComputePass();
					this.encodeGreedyHead(pass);
					pass.end();
					enc.copyBufferToBuffer(this.argmaxTokenBuf, 0, read, off, 4);
					if (readHidden) enc.copyBufferToBuffer(this.finalHiddenBuf, 0, read, off + 4, H * 4);
					if (inspect) enc.copyBufferToBuffer(this.logitsBuf, 0, read, off + (H + 1) * 4, V * 4);
				}
				this.device.queue.submit([enc.finish()]);
				const data = await readMappedU32(read, count * stride, signal);
				signal?.throwIfAborted();
				const floats = new Float32Array(data.buffer);
				const last = (count - 1) * stride;
				const nextToken = data[last]!;
				this.assertToken(nextToken);
				const inspected = inspect ? ids.map((_, j) => {
					const off = j * stride;
					return {
						nextToken: data[off]!,
						hidden: floats.slice(off + 1, off + 1 + H),
						logits: floats.slice(off + H + 1, off + stride),
					};
				}) : undefined;
				this.position = start + T;
				onFinalTap?.(floats.slice(last + 1, last + 1 + H));
				signal?.throwIfAborted();
				return { nextToken, inspected };
			} catch (error) {
				await drainQueueOnError(this.device, signal);
				throw error;
			} finally {
				runCleanupSafely(() => read?.destroy());
				runCleanupSafely(() => hidden?.destroy());
				runCleanupSafely(() => prefill.destroyArena(arena));
			}
		});
	}

	/** Append prompt tokens, projecting logits and reading back only the last token's prediction. */
	async prefill(promptTokens: readonly number[], opts: InklingPrefillOptions = {}): Promise<InklingGpuStepResult> {
		if (opts.onFinalTap !== undefined && typeof opts.onFinalTap !== "function") {
			throw new TypeError("onFinalTap must be a function");
		}
		let gpuChunkTaps: { tapOutputs: Map<number, GPUBuffer>; onChunk: (rows: number, startPos: number) => void | Promise<void> } | null = null;
		if (opts.gpuChunkTaps !== undefined) {
			if (opts.gpuChunkTaps === null || typeof opts.gpuChunkTaps !== "object") {
				throw new TypeError("gpuChunkTaps must be an object with tapOutputs and onChunk");
			}
			if (typeof opts.gpuChunkTaps.onChunk !== "function") {
				throw new TypeError("gpuChunkTaps.onChunk must be a function");
			}
			if (opts.gpuChunkTaps.tapOutputs === undefined) {
				throw new TypeError("gpuChunkTaps.tapOutputs must be a ReadonlyMap<number, GPUBuffer>");
			}
			const tapOutputs = snapshotCallerTapOutputs(
				opts.gpuChunkTaps.tapOutputs,
				this.schedule.length,
				this.config.hiddenSize * 4,
				this.device.limits?.maxStorageBufferBindingSize,
			)!;
			gpuChunkTaps = { tapOutputs, onChunk: opts.gpuChunkTaps.onChunk };
		}
		const cleanOpts: InklingStepOptions = {
			signal: opts.signal,
			pacing: opts.pacing,
			profileStages: opts.profileStages,
			readLogits: opts.readLogits,
			captureTaps: opts.captureTaps,
			onFinalTap: opts.onFinalTap,
		};
		return this.runExclusive(() => this.runPrefill([...promptTokens], cleanOpts, gpuChunkTaps));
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
	 * feedback, as `generate` does. Steps already in flight can finish after a stop. See `fedTokenIds` for exactly
	 * what was appended to the cache and `nextAnchor` for how to resume without skipping predictions.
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

	/**
	 * Check drafted tokens in one batched pass. Feeds `anchorToken` (the newest token, not yet in the cache, as for
	 * `decodeStream`) and `drafts` through the batched prefill path, takes the greedy (or Gumbel-max sampled when
	 * `setSampling` is active, matching `decodeStream` and `InklingSpecEngine.setSampling`) pick at every row, and keeps
	 * only the anchor plus the accepted prefix of `drafts` in the cache. On a rejection it rebuilds the conv states from
	 * the pass's saved inputs and puts back the sliding-window slots of the rejected positions, without feeding any token
	 * again. Batches longer than the sliding window use snapshot and replay instead. Throws when this engine cannot use
	 * the batched prefill path. Picks can differ from serial decode where two logits nearly tie, since batched kernels
	 * sum in another order. If it throws, `reset()` first.
	 */
	async verify(anchorToken: number, drafts: readonly number[], opts: InklingVerifyOptions = {}): Promise<InklingVerifyResult> {
		// The caller may reuse its draft array or mutate tapOutputs while the engine waits for GPU work.
		const tokens = [anchorToken, ...drafts];
		const draftCount = tokens.length - 1;
		const signal = opts.signal;
		const turnEnd = opts.turnEndTokenId ?? 0;
		if (!Number.isInteger(turnEnd) || turnEnd < 0 || turnEnd >= this.config.unpaddedVocabSize) {
			throw new RangeError(`turnEndTokenId (${String(opts.turnEndTokenId)}) is outside the unpadded vocabulary`);
		}
		const rawTapSnapshot = snapshotCallerTapOutputs(
			opts.tapOutputs,
			this.schedule.length,
			tokens.length * this.config.hiddenSize * 4,
			this.device.limits?.maxStorageBufferBindingSize,
		);
		const tapSnapshot = rawTapSnapshot && rawTapSnapshot.size > 0 ? rawTapSnapshot : null;
		return this.runExclusive(async () => {
			for (const token of tokens) this.assertToken(token);
			if (draftCount > INKLING_VERIFY_MAX_DRAFTS) {
				throw new RangeError(`verify takes at most ${INKLING_VERIFY_MAX_DRAFTS} drafts`);
			}
			const sampling = this.sampling;
			if (!this.useBatchedPrefill) {
				throw new Error("InklingRealEngine.verify needs the batched prefill path (q3a/q4 dense, kv35_hadamard)");
			}
			let initialHost: InklingRealPrefillHost | null = null;
			let initialMaxCapT: number;
			if (this.verifyCache) {
				initialMaxCapT = this.verifyCache.maxCapT;
			} else {
				initialHost = this.buildBatchedPrefillHost();
				initialMaxCapT = initialHost ? InklingRealBatchedPrefill.chooseCapT(initialHost, REAL_PREFILL_MIN_CHUNK) : 0;
			}
			if (initialMaxCapT < tokens.length) {
				throw new Error("InklingRealEngine.verify needs the batched prefill path (q3a/q4 dense, kv35_hadamard)");
			}
			this.assertCapacity(tokens.length);
			if (tapSnapshot) this.assertTapOutputsAllowed(tapSnapshot);
			signal?.throwIfAborted();
			let grewGlobal = false;
			if (this.position + tokens.length > this.allocatedGlobalPositions) {
				await this.ensureGlobalPositions(this.position + tokens.length);
				grewGlobal = true;
				signal?.throwIfAborted();
			}
			if (!this.batchedPrefill) {
				const initHost = (!grewGlobal ? initialHost : null) ?? this.buildBatchedPrefillHost();
				if (!initHost) {
					throw new Error("InklingRealEngine.verify needs the batched prefill path (q3a/q4 dense, kv35_hadamard)");
				}
				this.batchedPrefill = new InklingRealBatchedPrefill(initHost);
				initialHost = initHost;
			}
			const prefill = this.batchedPrefill;
			const H = this.config.hiddenSize;
			const T = tokens.length;
			const start = this.position;
			let cache: NonNullable<InklingRealEngine["verifyCache"]> | null = null;
			let snapshot: InklingStateSnapshot | undefined;
			let settled = true;
			try {
				cache = this.ensureVerifyCache(prefill, T, grewGlobal ? null : initialHost, initialMaxCapT);
				const { host, arena, rows, picksBuf, read } = cache;
				const sampleCache = sampling ? this.ensureVerifySampleCache(cache) : null;
				if (sampling && sampleCache) {
					for (let r = 0; r < T; r++) {
						writeSampleParams(sampleCache.staging.buffer, r * sampleCache.stride, sampling, start + 1 + r);
					}
					this.device.queue.writeBuffer(sampleCache.paramsBuf, 0, sampleCache.staging, 0, T * sampleCache.stride);
				}
				const finalHidden: PrefillFinalHidden = { outputQuery: this.outputQuery, finalNormF32: this.finalNormF32Buf, out: rows };
				// A batch wider than the ring can overwrite a kept slot with a rejected row.
				const needsSnapshot = T > this.config.slidingWindowSize;
				const rollback = needsSnapshot ? undefined : this.ensureVerifyRollback(cache);
				if (tapSnapshot) this.assertTapOutputsAllowed(tapSnapshot, cache);
				settled = false;
				if (needsSnapshot) {
					this.stateSnapshots ??= new InklingStateSnapshots(this.device, "InklingRealEngine");
					snapshot = this.stateSnapshots.capture(start, this.stateSources());
				} else {
					this.encodeVerifyRollbackSave(rollback!, T, start);
				}
				await prefill.encodeAndSubmitChunkDemand(host, arena, tokens, start, {
					signal,
					finalHidden,
					convHistory: rollback?.history,
					...(tapSnapshot ? { tapOutputs: tapSnapshot } : {}),
				});
				this.position = start + T;
				const enc = this.device.createCommandEncoder({ label: "verify_head" });
				const head = this.quantizedProjections.get(this.unembedWeight);
				const V = this.config.unpaddedVocabSize;
				const useBatchPreview =
					!sampling &&
					Boolean(this.headPreview?.ready(false)) &&
					T >= 2 &&
					T <= InklingHeadPreview.MAX_BATCH &&
					cache.capT * V * 4 <= this.device.limits.maxStorageBufferBindingSize;
				const useShXHead = this.smallTFastPath && T >= 2 && this.q4HeadRowsShX !== null;
				const headRows =
					head && (!this.headPreview?.ready(false) || sampling !== null) && cache.capT * V * 4 <= this.device.limits.maxStorageBufferBindingSize
						? useShXHead
							? this.q4HeadRowsShX
							: this.q4HeadRows
						: null;
				if (useBatchPreview) {
					const logits = (cache.logits ??= this.device.createBuffer({
						label: "verify_logits",
						size: cache.capT * V * 4,
						usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
					}));
					const pass = enc.beginComputePass({ label: "verify_head_preview_batch" });
					this.headPreview!.encodeBatch(pass, T, rows, logits, picksBuf);
					pass.end();
				} else if (head && headRows) {
					// Each dispatch reads the head weights once for up to maxInputs rows; each row then runs the
					// decode argmax (greedy or sampled).
					const logits = (cache.logits ??= this.device.createBuffer({
						label: "verify_logits",
						size: cache.capT * V * 4,
						usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
					}));
					const maxInputs = useShXHead ? Q4_MATVEC_SHX_MAX_INPUTS : Q4_MATVEC_MAX_INPUTS;
					const headWorkgroups = useShXHead ? this.q4HeadRowsShX!.workgroups : head.workgroups;
					const bgPrefix = useShXHead ? "shx:" : "";
					const pass = enc.beginComputePass();
					for (let i = 0; i * maxInputs < T; i++) {
						const batchRows = Math.min(maxInputs, T - i * maxInputs);
						const pipe = headRows.pipe(batchRows);
						pass.setPipeline(pipe);
						const bgKey = `${bgPrefix}${i}:${batchRows}`;
						let bg = cache.headBindGroups.get(bgKey);
						if (!bg) {
							const paramsBuf = useShXHead ? this.q4HeadRowsShX!.params(i, batchRows) : this.q4HeadRows!.params(i);
							bg = this.device.createBindGroup({
								layout: pipe.getBindGroupLayout(0),
								entries: [paramsBuf, ...head.weights, rows, logits].map((buffer, binding) => ({ binding, resource: { buffer } })),
							});
							cache.headBindGroups.set(bgKey, bg);
						}
						pass.setBindGroup(0, bg);
						pass.dispatchWorkgroups(headWorkgroups);
					}
					pass.end();
					for (let r = 0; r < T; r++) {
						enc.copyBufferToBuffer(logits, r * V * 4, this.logitsBuf, 0, V * 4);
						const argmax = enc.beginComputePass();
						if (sampleCache) this.encodeSampledArgmax(argmax, sampleCache.pass1BindGroups[r]!);
						else this.encodeGreedyArgmax(argmax);
						argmax.end();
						enc.copyBufferToBuffer(this.argmaxTokenBuf, 0, picksBuf, r * 4, 4);
					}
				} else {
					for (let r = 0; r < T; r++) {
						enc.copyBufferToBuffer(rows, r * H * 4, this.finalHiddenBuf, 0, H * 4);
						const pass = enc.beginComputePass();
						if (sampleCache) this.encodeSampledHead(pass, sampleCache.pass1BindGroups[r]!);
						else this.encodeGreedyHead(pass);
						pass.end();
						enc.copyBufferToBuffer(this.argmaxTokenBuf, 0, picksBuf, r * 4, 4);
					}
				}
				enc.copyBufferToBuffer(picksBuf, 0, read, 0, T * 4);
				this.device.queue.submit([enc.finish()]);
				const picks = Array.from(await readMappedU32(read, T, signal));
				settled = true;
				let accepted = 0;
				while (
					accepted < draftCount &&
					!(turnEnd !== 0 && picks[accepted] === turnEnd) &&
					tokens[accepted + 1] === picks[accepted]
				) {
					accepted++;
				}
				if (accepted < draftCount) {
					settled = false;
					if (snapshot) {
						await snapshot.ready;
						this.position = this.stateSnapshots!.restore(snapshot);
						prefill.destroyEphemeral(arena);
						await prefill.encodeAndSubmitChunkDemand(host, arena, tokens.slice(0, accepted + 1), start, { signal });
						this.position = start + accepted + 1;
						await waitQueueWorkDone(this.device, signal);
					} else {
						// Fast rollback only reads persistent `cache.rollback` buffers and writes persistent visit caches;
						// WebGPU FIFO queue ordering serializes it strictly before any subsequent submit/writeBuffer.
						this.encodeVerifyRollbackRestore(rollback!, T, start, accepted);
						this.position = start + accepted + 1;
					}
					settled = true;
				}
				return { picks, accepted, nextAnchor: picks[accepted]! };
			} finally {
				if (!settled) {
					await drainQueueOnError(this.device, signal);
					this.destroyVerifyCache();
				} else if (cache) {
					const arenaToClean = cache.arena;
					runCleanupSafely(() => prefill.destroyEphemeral(arenaToClean));
				}
				if (snapshot) runCleanupSafely(() => snapshot!.destroy());
			}
		});
	}

	private ensureVerifyTree(
		cache: NonNullable<InklingRealEngine["verifyCache"]>,
		prefill: InklingRealBatchedPrefill,
		basePos: number,
		width: number,
		needTapBufs: boolean,
	): RealVerifyTreeCache {
		const cfg = this.config;
		const W = cfg.slidingWindowSize;
		const { kv35TreePipes } = prefill.ensureTreePipelines(cache.host);
		const useShared =
			kv35TreePipes.sharedCommittedPartials !== null && kv35TreePipes.parallelCombine !== null;
		let hasSliding = false;
		let hasGlobal = false;
		for (let v = 0; v < this.schedule.length; v++) {
			if (isSlidingLayer(cfg, this.schedule[v]!.layerIdx)) hasSliding = true;
			else hasGlobal = true;
		}
		const treeChunk = 128;
		const slideCommitLen = basePos > 0 ? basePos - (W > 0 && basePos + 1 > W ? basePos + 1 - W : 0) : 0;
		const slideChunkSize = useShared && slideCommitLen > 0 ? kv35TreeSharedChunk(slideCommitLen) : treeChunk;
		const globalChunkSize = useShared && basePos > 0 ? kv35TreeSharedChunk(basePos) : treeChunk;
		const slideSpan = hasSliding ? kv35TreeAttnSpan(basePos, width, W, slideChunkSize) : null;
		const globalSpan = hasGlobal ? kv35TreeAttnSpan(basePos, width, 0, globalChunkSize) : null;
		const reqChunks = Math.max(1, slideSpan?.totalChunks ?? 0, globalSpan?.totalChunks ?? 0);

		const allocTapBufs = (): Map<number, GPUBuffer> => {
			const map = new Map<number, GPUBuffer>();
			const tapBytes = DFLASH_TREE_MAX_WIDTH * cfg.hiddenSize * 4;
			const created: GPUBuffer[] = [];
			try {
				for (const tid of cfg.targetLayerIds) {
					if (map.has(tid)) continue;
					const b = this.device.createBuffer({
						label: `verify_tree_tap_${tid}`,
						size: tapBytes,
						usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
					});
					created.push(b);
					map.set(tid, b);
				}
				return map;
			} catch (err) {
				for (const b of created) destroyResourceSafely(b);
				throw err;
			}
		};

		if (cache.tree && cache.tree.maxChunks >= reqChunks) {
			if (needTapBufs && !cache.tree.tapBufs) {
				cache.tree.tapBufs = allocTapBufs();
			}
			return cache.tree;
		}

		let maxChunks = 64;
		while (maxChunks < reqChunks && maxChunks < 65535) {
			maxChunks = Math.min(65535, maxChunks * 2);
		}
		if (maxChunks < reqChunks) {
			throw new RangeError(`Required tree attention chunks (${reqChunks}) exceeds 65535`);
		}
		const alignBytes = this.device.limits.minStorageBufferOffsetAlignment ?? 256;
		const layout = prefillTreeStageLayout(cfg, this.schedule.length, maxChunks, alignBytes);
		const maxBind = this.device.limits.maxStorageBufferBindingSize;
		const maxBuf = this.device.limits.maxBufferSize;
		for (const [name, sz] of [
			["kvStage", layout.kvStageBytes],
			["attnStage", layout.attnStageBytes],
			["mlpStage", layout.mlpStageBytes],
			["kv35StagedData", layout.kv35StagedDataBytes],
			["kv35StagedMeta", layout.kv35StagedMetaBytes],
			["pm", layout.pmBytes],
			["pl", layout.plBytes],
			["po", layout.poBytes],
		] as const) {
			if (sz > maxBuf) {
				throw new RangeError(`verifyTree ${name} (${sz} B) exceeds device maxBufferSize (${maxBuf} B)`);
			}
		}
		for (const [name, sz] of [
			["pm", layout.pmBytes],
			["pl", layout.plBytes],
			["po", layout.poBytes],
		] as const) {
			if (sz > maxBind) {
				throw new RangeError(`verifyTree ${name} (${sz} B) exceeds maxStorageBufferBindingSize (${maxBind} B)`);
			}
		}

		this.destroyVerifyTreeCache(cache);
		const created: GPUBuffer[] = [];
		const mk = (label: string, size: number, usage: number): GPUBuffer => {
			const b = this.device.createBuffer({ label, size, usage });
			created.push(b);
			return b;
		};
		const S = GPUBufferUsage.STORAGE;
		const U = GPUBufferUsage.UNIFORM;
		const D = GPUBufferUsage.COPY_DST;
		const C = GPUBufferUsage.COPY_SRC;
		const R = GPUBufferUsage.MAP_READ;
		let tapBufs: Map<number, GPUBuffer> | null = null;
		const logitsBytes = cache.capT * this.config.unpaddedVocabSize * 4;
		// Tree attention split-KV output (`po`) is only live during the 48 transformer visits, while `cache.logits`
		// is only live in the subsequent verify-head pass: alias onto `cache.logits` (sized to max(logitsBytes, poBytes))
		// whenever it fits inside binding/buffer limits (-6.13 MiB even at 2400+ context, 0-ULP bit-exact).
		const aliasedBytes = Math.max(logitsBytes, layout.poBytes);
		const sharedPinned = Boolean(this.sharedVerifyLogitsBuf && cache.logits === this.sharedVerifyLogitsBuf);
		const aliasPoToLogits =
			aliasedBytes <= maxBind &&
			aliasedBytes <= maxBuf &&
			(!sharedPinned || this.sharedVerifyLogitsBuf!.size >= aliasedBytes);
		try {
			let poBuf: GPUBuffer;
			if (aliasPoToLogits) {
				if (!cache.logits || cache.logits.size < aliasedBytes) {
					if (cache.logits && cache.logits !== this.sharedVerifyLogitsBuf) {
						destroyResourceSafely(cache.logits);
					}
					cache.logits = null;
					cache.headBindGroups.clear();
					cache.logits =
						this.sharedVerifyLogitsBuf && this.sharedVerifyLogitsBuf.size >= aliasedBytes
							? this.sharedVerifyLogitsBuf
							: this.device.createBuffer({
									label: "verify_logits",
									size: aliasedBytes,
									usage: S | C,
								});
				}
				poBuf = cache.logits;
			} else {
				poBuf = mk("verify_tree_po", layout.poBytes, S);
			}
			const tr: RealVerifyTreeCache = {
				maxChunks,
				layout,
				kvStage: mk("verify_tree_kv_stage", layout.kvStageBytes, S),
				attnStage: mk("verify_tree_attn_stage", layout.attnStageBytes, S),
				mlpStage: mk("verify_tree_mlp_stage", layout.mlpStageBytes, S),
				kv35StagedData: mk("verify_tree_kv35_data", layout.kv35StagedDataBytes, S),
				kv35StagedMeta: mk("verify_tree_kv35_meta", layout.kv35StagedMetaBytes, S),
				pm: mk("verify_tree_pm", layout.pmBytes, S),
				pl: mk("verify_tree_pl", layout.plBytes, S),
				po: poBuf,
				prepSlideU: mk("verify_tree_prep_slide_u", layout.prepUniformBytes, U | D),
				prepGlobU: mk("verify_tree_prep_glob_u", layout.prepUniformBytes, U | D),
				attnSlideU: mk("verify_tree_attn_slide_u", layout.attnUniformBytes, U | D),
				attnGlobU: mk("verify_tree_attn_glob_u", layout.attnUniformBytes, U | D),
				kvCommitSlideU: mk("verify_tree_kvc_slide_u", layout.kvCommitUniformBytes, U | D),
				kvCommitGlobU: mk("verify_tree_kvc_glob_u", layout.kvCommitUniformBytes, U | D),
				cpuTokensBuf: mk("verify_tree_cpu_tokens", DFLASH_TREE_MAX_WIDTH * 4, S | D),
				cpuParentsBuf: mk("verify_tree_cpu_parents", DFLASH_TREE_MAX_WIDTH * 4, S | D),
				cpuMetaBuf: mk("verify_tree_cpu_meta", REAL_TREE_META_UNIFORM_BYTES, S | U | D),
				gpuMetaReadBuf: mk("verify_tree_gpu_meta_read", (DFLASH_TREE_MAX_WIDTH + 1) * 4, D | R),
				specArgmax1Uni: mk("verify_tree_arg1_u", 16, U | D),
				argmaxChunkVal: mk("verify_tree_arg_cval", DFLASH_TREE_MAX_WIDTH * SPEC_ARGMAX_CHUNKS * 4, S),
				argmaxChunkIdx: mk("verify_tree_arg_cidx", DFLASH_TREE_MAX_WIDTH * SPEC_ARGMAX_CHUNKS * 4, S),
				specArgmax1Bg: null,
				specArgmax1Logits: null,
				sampledSpecTreeArgmax1BgCache: new WeakMap(),
				chooseUni: mk("verify_tree_choose_u", 16, U | D),
				picksBuf: mk("verify_tree_picks", DFLASH_TREE_MAX_WIDTH * 4, S | D),
				acceptStateBuf: mk("verify_tree_accept_state", DFLASH_TREE_ACCEPT_STATE_U32S * 4, S | C),
				acceptReadBuf: mk("verify_tree_accept_read", DFLASH_TREE_ACCEPT_STATE_U32S * 4, D | R),
				tapBufs: null,
				chooseBgCache: new WeakMap(),
			};
			if (needTapBufs) {
				tapBufs = allocTapBufs();
				tr.tapBufs = tapBufs;
			}
			cache.tree = tr;
			return tr;
		} catch (err) {
			for (const b of created) destroyResourceSafely(b);
			if (tapBufs) {
				for (const b of tapBufs.values()) destroyResourceSafely(b);
			}
			throw err;
		}
	}

	/**
	 * Opt-in W <= 8 non-destructive speculative tree verification with single-pass GPU branch selection,
	 * winning-path KV35 + SConv commit, and optional atomic drafter GPU tree-tap commit.
	 * Matches `InklingSpecEngine.forwardVerifyTree` input, options, and result semantics.
	 * Zero overhead when unused: leaves `prefill()`, `verify()`, and `forwardToken()` untouched.
	 */
	async forwardVerifyTree(
		tree: InklingVerifyTreeInput,
		opts: InklingRealVerifyTreeOptions = {},
	): Promise<InklingVerifyTreeResult> {
		this.assertAlive();
		opts.signal?.throwIfAborted();
		const turnEnd = opts.turnEndTokenId ?? 0;
		if (!Number.isInteger(turnEnd) || turnEnd < 0 || turnEnd >= this.config.unpaddedVocabSize || turnEnd > 0x7fffff) {
			throw new RangeError("Invalid tree turn-end token");
		}
		const parsed = validateRealVerifyTreeInput(tree, this.config.unpaddedVocabSize, opts.tokenIdsHint);
		const W = parsed.width;
		if (opts.acceptAdaptiveWidth !== undefined && typeof opts.acceptAdaptiveWidth !== "boolean") {
			throw new TypeError(`Invalid acceptAdaptiveWidth option: ${String(opts.acceptAdaptiveWidth)} (expected boolean)`);
		}
		const acceptAdaptiveWidth = opts.acceptAdaptiveWidth === true;
		if (acceptAdaptiveWidth && parsed.mode === "gpu" && !parsed.tokenIdsHint) {
			const canReadMetaEarly =
				typeof parsed.meta.usage !== "number" || (parsed.meta.usage & GPUBufferUsage.COPY_SRC) !== 0;
			if (!canReadMetaEarly) {
				throw new RangeError("acceptAdaptiveWidth requires tree.meta to have COPY_SRC usage");
			}
		}
		const gpuTreeTapCommit = opts.gpuTreeTapCommit;
		const readTaps = opts.readTaps === true;
		const readLogits = opts.readLogits === true;
		if (gpuTreeTapCommit && (gpuTreeTapCommit.device !== this.device || readTaps || opts.tapOutputs !== undefined)) {
			throw new Error("GPU tree tap commit requires a same-device verify without host tap readback or tapOutputs");
		}
		if (readTaps && opts.tapOutputs !== undefined) {
			throw new Error("readTaps cannot be combined with tapOutputs");
		}
		const preCommands = opts.preCommandBuffers ? [...opts.preCommandBuffers] : [];
		const rawTapSnapshot = snapshotCallerTapOutputs(
			opts.tapOutputs,
			this.schedule.length,
			W * this.config.hiddenSize * 4,
			this.device.limits?.maxStorageBufferBindingSize,
		);
		const tapSnapshot = rawTapSnapshot && rawTapSnapshot.size > 0 ? rawTapSnapshot : null;

		return this.runExclusive(async () => {
			const wallStart = performance.now();
			const abortSig = asAbortSignal(opts.signal);
			opts.signal?.throwIfAborted();
			const sampling = this.sampling;
			let treeDepths: Uint32Array | null = null;
			if (sampling && parsed.mode === "cpu") {
				treeDepths = new Uint32Array(W);
				for (let r = 1; r < W; r++) {
					const p = parsed.parents[r]!;
					treeDepths[r] = treeDepths[p]! + 1;
				}
			}
			if (!this.useBatchedPrefill) {
				throw new Error("InklingRealEngine.forwardVerifyTree needs the batched prefill path (q3a/q4 dense, kv35_hadamard)");
			}
			let initialHost: InklingRealPrefillHost | null = null;
			let initialMaxCapT: number;
			if (this.verifyCache) {
				initialMaxCapT = this.verifyCache.maxCapT;
			} else {
				initialHost = this.buildBatchedPrefillHost();
				initialMaxCapT = initialHost ? InklingRealBatchedPrefill.chooseCapT(initialHost, REAL_PREFILL_MIN_CHUNK) : 0;
			}
			if (initialMaxCapT < W) {
				throw new Error("InklingRealEngine.forwardVerifyTree needs the batched prefill path (q3a/q4 dense, kv35_hadamard)");
			}
			if (sampling && parsed.mode === "gpu") {
				const effCapT =
					this.verifyCache && this.verifyCache.capT >= W
						? this.verifyCache.capT
						: Math.min(initialMaxCapT, 8);
				const hasSampledTreeHead = Boolean(
					this.quantizedProjections.has(this.unembedWeight) &&
					this.q4HeadRows &&
					this.sampledSpecTreeArgmax1Pipe &&
					effCapT * this.config.unpaddedVocabSize * 4 <= this.device.limits.maxStorageBufferBindingSize,
				);
				if (!hasSampledTreeHead) {
					throw new Error("Sampled GPU tree verify requires Q4 lm_head; pass a CPU tree or use verify()");
				}
			}
			this.assertCapacity(W);

			const assertExternalTreeBuffersAllowed = (extraCache?: InklingRealEngine["verifyCache"]) => {
				if (tapSnapshot) this.assertTapOutputsAllowed(tapSnapshot, extraCache);
				if (parsed.mode === "gpu") {
					const forbidden = this.collectEngineForbiddenTapBuffers(extraCache);
					for (const [name, buf] of [
						["tokens", parsed.tokens],
						["parents", parsed.parents],
						["meta", parsed.meta],
					] as const) {
						if (forbidden.has(buf)) {
							throw new RangeError(`tree.${name} buffer must not alias internal engine buffers`);
						}
						if (tapSnapshot) {
							for (const [visitId, tb] of tapSnapshot) {
								if (tb === buf) {
									throw new RangeError(`tree.${name} buffer must not alias tapOutputs[${visitId}]`);
								}
							}
						}
					}
				}
			};
			assertExternalTreeBuffersAllowed();
			opts.signal?.throwIfAborted();

			let grewGlobal = false;
			if (this.position + W > this.allocatedGlobalPositions) {
				await this.ensureGlobalPositions(this.position + W);
				this.assertAlive();
				grewGlobal = true;
				opts.signal?.throwIfAborted();
			}
			if (!this.batchedPrefill) {
				const initHost = (!grewGlobal ? initialHost : null) ?? this.buildBatchedPrefillHost();
				if (!initHost) {
					throw new Error("InklingRealEngine.forwardVerifyTree needs the batched prefill path (q3a/q4 dense, kv35_hadamard)");
				}
				this.batchedPrefill = new InklingRealBatchedPrefill(initHost);
				initialHost = initHost;
			}
			const prefill = this.batchedPrefill;
			const H = this.config.hiddenSize;
			const V = this.config.unpaddedVocabSize;
			const start = this.position;

			let cache: NonNullable<InklingRealEngine["verifyCache"]> | null = null;
			let tr: RealVerifyTreeCache | null = null;
			let logitsReadBuf: GPUBuffer | null = null;
			const tapReadBufs = new Map<number, GPUBuffer>();
			let drafterCommitted = false;
			let submittedCommit = false;
			let settled = true;

			const rejectedResult = (): InklingVerifyTreeResult => ({
				completed: false,
				basePos: start,
				width: W,
				winnerRow: 0,
				winnerMask: 0,
				accepted: 0,
				committed: 0,
				nextAnchor: 0,
				newPosition: start,
				emittedTokens: [],
				gpuMs: null,
				wallMs: performance.now() - wallStart,
			});

			const resetTreeState = () => {
				if (drafterCommitted) {
					try {
						gpuTreeTapCommit!.reset();
					} catch {
						// Isolate drafter reset errors so target reset still runs and primary errors are preserved.
					}
				}
				try {
					this.clearState();
				} catch {
					this.position = 0;
				}
			};

			try {
				cache = this.ensureVerifyCache(prefill, W, grewGlobal ? null : initialHost, initialMaxCapT);
				tr = this.ensureVerifyTree(cache, prefill, start, W, Boolean(gpuTreeTapCommit || readTaps));
				if (tr.acceptReadBuf.mapState !== "unmapped" || tr.gpuMetaReadBuf.mapState !== "unmapped") {
					throw new Error("A previous forwardVerifyTree readback is still in flight");
				}
				assertExternalTreeBuffersAllowed(cache);
				opts.signal?.throwIfAborted();

				const { host, arena, rows } = cache;
				const { treePipes } = prefill.ensureTreePipelines(host);
				const tokensBuf = tr.cpuTokensBuf;
				let parentsBuf: GPUBuffer;
				let metaBuf: GPUBuffer;
				let tokenIds: number[];
				let effW = W;
				let copyGpuTokensInCommitEnc = false;

				if (parsed.mode === "cpu") {
					settled = false;
					if (preCommands.length > 0) this.device.queue.submit(preCommands);
					this.device.queue.writeBuffer(tr.cpuTokensBuf, 0, parsed.tokenIds as Uint32Array<ArrayBuffer>);
					this.device.queue.writeBuffer(tr.cpuParentsBuf, 0, parsed.parents as Uint32Array<ArrayBuffer>);
					this.device.queue.writeBuffer(tr.cpuMetaBuf, 0, parsed.metaUniform);
					parentsBuf = tr.cpuParentsBuf;
					metaBuf = tr.cpuMetaBuf;
					tokenIds = Array.from(parsed.tokenIds.subarray(0, W));
				} else {
					parentsBuf = parsed.parents;
					metaBuf = parsed.meta;
					if (parsed.tokenIdsHint) {
						settled = false;
						if (preCommands.length > 0) this.device.queue.submit(preCommands);
						if (W < DFLASH_TREE_MAX_WIDTH) {
							this.device.queue.writeBuffer(tr.cpuTokensBuf, W * 4, ZERO_TREE_TOKENS_U32.subarray(W));
						}
						copyGpuTokensInCommitEnc = true;
						tokenIds = parsed.tokenIdsHint;
					} else {
						const canReadMeta =
							typeof metaBuf.usage !== "number" || (metaBuf.usage & GPUBufferUsage.COPY_SRC) !== 0;
						if (W < DFLASH_TREE_MAX_WIDTH) {
							this.device.queue.writeBuffer(tr.cpuTokensBuf, W * 4, ZERO_TREE_TOKENS_U32.subarray(W));
						}
						const readEnc = this.device.createCommandEncoder({ label: "verify_tree_read_gpu_tokens" });
						readEnc.copyBufferToBuffer(parsed.tokens, 0, tr.cpuTokensBuf, 0, W * 4);
						readEnc.copyBufferToBuffer(parsed.tokens, 0, tr.gpuMetaReadBuf, 0, W * 4);
						if (canReadMeta) {
							readEnc.copyBufferToBuffer(
								metaBuf,
								(DFLASH_TREE_META_U32S - 1) * 4,
								tr.gpuMetaReadBuf,
								DFLASH_TREE_MAX_WIDTH * 4,
								4,
							);
						}
						settled = false;
						this.device.queue.submit([...preCommands, readEnc.finish()]);
						const raw = await readMappedU32(tr.gpuMetaReadBuf, canReadMeta ? DFLASH_TREE_MAX_WIDTH + 1 : W, abortSig);
						this.assertAlive();
						opts.signal?.throwIfAborted();
						if (canReadMeta) {
							const metaW = raw[DFLASH_TREE_MAX_WIDTH]!;
							if (acceptAdaptiveWidth) {
								if (metaW < 1 || metaW > W) {
									settled = true;
									return rejectedResult();
								}
								effW = metaW;
								if (effW < W) {
									this.device.queue.writeBuffer(tr.cpuTokensBuf, effW * 4, ZERO_TREE_TOKENS_U32.subarray(effW, W));
								}
							} else if (metaW !== W) {
								settled = true;
								return rejectedResult();
							}
						}
						tokenIds = new Array<number>(effW);
						for (let i = 0; i < effW; i++) {
							const tok = raw[i]!;
							if (tok >= V) {
								settled = true;
								return rejectedResult();
							}
							tokenIds[i] = tok;
						}
					}
				}

				const finalHidden: PrefillFinalHidden = {
					outputQuery: this.outputQuery,
					finalNormF32: this.finalNormF32Buf,
					out: rows,
				};
				const rawActiveTaps = tapSnapshot ?? (gpuTreeTapCommit || readTaps ? tr.tapBufs! : undefined);
				const activeTapOutputs = rawActiveTaps && rawActiveTaps.size > 0 ? rawActiveTaps : undefined;
				const treeCtx: PrefillTreeVerifyContext = {
					metaBuf,
					kvStage: tr.kvStage,
					attnStage: tr.attnStage,
					mlpStage: tr.mlpStage,
					kv35StagedData: tr.kv35StagedData,
					kv35StagedMeta: tr.kv35StagedMeta,
					pm: tr.pm,
					pl: tr.pl,
					po: tr.po,
					maxChunks: tr.maxChunks,
					prepSlideU: tr.prepSlideU,
					prepGlobU: tr.prepGlobU,
					attnSlideU: tr.attnSlideU,
					attnGlobU: tr.attnGlobU,
					kvCommitSlideU: tr.kvCommitSlideU,
					kvCommitGlobU: tr.kvCommitGlobU,
				};

				await prefill.encodeAndSubmitChunkDemand(host, arena, tokenIds, start, {
					signal: abortSig,
					finalHidden,
					...(activeTapOutputs ? { tapOutputs: activeTapOutputs } : {}),
					treeCtx,
				});
				this.assertAlive();
				opts.signal?.throwIfAborted();

				const head = this.quantizedProjections.get(this.unembedWeight);
				const useShXHead = this.smallTFastPath && effW >= 2 && this.q4HeadRowsShX !== null;
				const usePreview = !sampling && !readLogits && Boolean(this.headPreview?.ready(false));
				const useBatchPreview =
					usePreview &&
					effW >= 2 &&
					effW <= InklingHeadPreview.MAX_BATCH &&
					cache.capT * V * 4 <= this.device.limits.maxStorageBufferBindingSize;
				const headRows =
					head && (!usePreview || sampling !== null) && cache.capT * V * 4 <= this.device.limits.maxStorageBufferBindingSize
						? useShXHead
							? this.q4HeadRowsShX
							: this.q4HeadRows
						: null;
				const canSpecArgmax1 = this.canUseSubgroupSpecArgmax1();
				const useSampledSpecTreeArgmax1 = Boolean(sampling && this.sampledSpecTreeArgmax1Pipe && head && headRows);
				let treeSampleCache: NonNullable<NonNullable<InklingRealEngine["verifyCache"]>["sample"]> | null = null;
				if (sampling) {
					if (useSampledSpecTreeArgmax1) {
						this.device.queue.writeBuffer(this.sampledPass1!.params, 0, sampleParams(sampling, start + 1));
					} else {
						treeSampleCache = this.ensureVerifySampleCache(cache);
						for (let r = 0; r < effW; r++) {
							writeSampleParams(
								treeSampleCache.staging.buffer,
								r * treeSampleCache.stride,
								sampling,
								start + 1 + treeDepths![r]!,
							);
						}
						this.device.queue.writeBuffer(
							treeSampleCache.paramsBuf,
							0,
							treeSampleCache.staging,
							0,
							effW * treeSampleCache.stride,
						);
					}
				}

				this.device.queue.writeBuffer(tr.chooseUni, 0, dflashTreeChooseParams(effW, start, V, SPEC_ARGMAX_CHUNKS, turnEnd));
				const enc = this.device.createCommandEncoder({ label: "verify_tree_head_choose_commit" });
				if (copyGpuTokensInCommitEnc && parsed.mode === "gpu") {
					enc.copyBufferToBuffer(parsed.tokens, 0, tr.cpuTokensBuf, 0, effW * 4);
				}

				// Neither caller-owned buffer should retain old pairings when the other rotates.
				let byParents = tr.chooseBgCache.get(metaBuf);
				if (!byParents) {
					byParents = new WeakMap();
					tr.chooseBgCache.set(metaBuf, byParents);
				}
				let bindings = byParents.get(parentsBuf);
				if (!bindings) {
					bindings = {};
					byParents.set(parentsBuf, bindings);
				}

				const encodeChooseAndCommit = (pass: GPUComputePassEncoder) => {
					let chBg = bindings.choose;
					if (!chBg) {
						chBg = this.device.createBindGroup({
							layout: treePipes.chooseBranch.getBindGroupLayout(0),
							entries: [
								{ binding: 0, resource: { buffer: tr!.chooseUni } },
								{ binding: 1, resource: { buffer: parentsBuf } },
								{ binding: 2, resource: { buffer: tokensBuf } },
								{ binding: 3, resource: { buffer: tr!.picksBuf } },
								{ binding: 4, resource: { buffer: metaBuf } },
								{ binding: 5, resource: { buffer: tr!.acceptStateBuf } },
							],
						});
						bindings.choose = chBg;
					}
					pass.setPipeline(treePipes.chooseBranch);
					pass.setBindGroup(0, chBg);
					pass.dispatchWorkgroups(1);
					prefill.encodeTreeCommit(pass, host, arena, treeCtx, tr!.acceptStateBuf, effW, start, this.allocatedGlobalPositions);
				};

				if (useBatchPreview) {
					const logits = (cache.logits ??= this.device.createBuffer({
						label: "verify_logits",
						size: cache.capT * V * 4,
						usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
					}));
					const pass = enc.beginComputePass({ label: "verify_tree_preview_choose_commit" });
					this.headPreview!.encodeBatch(pass, effW, rows, logits, tr.picksBuf);
					encodeChooseAndCommit(pass);
					pass.end();
				} else if (head && headRows) {
					const logits = (cache.logits ??= this.device.createBuffer({
						label: "verify_logits",
						size: cache.capT * V * 4,
						usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
					}));
					const maxInputs = useShXHead ? Q4_MATVEC_SHX_MAX_INPUTS : Q4_MATVEC_MAX_INPUTS;
					const headWorkgroups = useShXHead ? this.q4HeadRowsShX!.workgroups : head.workgroups;
					const bgPrefix = useShXHead ? "shx:" : "";

					const pass = enc.beginComputePass({ label: "verify_tree_head_argmax_choose_commit" });
					for (let i = 0; i * maxInputs < effW; i++) {
						const batchRows = Math.min(maxInputs, effW - i * maxInputs);
						const pipe = headRows.pipe(batchRows);
						pass.setPipeline(pipe);
						const bgKey = `${bgPrefix}${i}:${batchRows}`;
						let bg = cache.headBindGroups.get(bgKey);
						if (!bg) {
							const paramsBuf = useShXHead ? this.q4HeadRowsShX!.params(i, batchRows) : this.q4HeadRows!.params(i);
							bg = this.device.createBindGroup({
								layout: pipe.getBindGroupLayout(0),
								entries: [paramsBuf, ...head.weights, rows, logits].map((buffer, binding) => ({
									binding,
									resource: { buffer },
								})),
							});
							cache.headBindGroups.set(bgKey, bg);
						}
						pass.setBindGroup(0, bg);
						pass.dispatchWorkgroups(headWorkgroups);
					}

					if ((!sampling && canSpecArgmax1) || useSampledSpecTreeArgmax1) {
						this.device.queue.writeBuffer(tr.specArgmax1Uni, 0, specArgmaxParams(effW, V, V));
						if (useSampledSpecTreeArgmax1) {
							const pipe = this.sampledSpecTreeArgmax1Pipe!;
							const params = this.sampledPass1!.params;
							pass.setPipeline(pipe);
							let cached = tr.sampledSpecTreeArgmax1BgCache.get(metaBuf);
							if (!cached || cached.logits !== logits || cached.params !== params) {
								const bg = this.device.createBindGroup({
									layout: pipe.getBindGroupLayout(0),
									entries: [
										{ binding: 0, resource: { buffer: tr.specArgmax1Uni } },
										{ binding: 1, resource: { buffer: logits } },
										{ binding: 2, resource: { buffer: tr.argmaxChunkVal } },
										{ binding: 3, resource: { buffer: tr.argmaxChunkIdx } },
										{ binding: 4, resource: { buffer: params } },
										{ binding: 5, resource: { buffer: metaBuf } },
									],
								});
								cached = { logits, params, bg };
								tr.sampledSpecTreeArgmax1BgCache.set(metaBuf, cached);
							}
							pass.setBindGroup(0, cached.bg);
						} else {
							this.specArgmax1Pipe ??= this.device.createComputePipeline({
								label: "verify_tree_spec_argmax_pass1",
								layout: "auto",
								compute: { module: this.device.createShaderModule({ code: SPEC_ARGMAX_PASS1_WGSL }), entryPoint: "main" },
							});
							pass.setPipeline(this.specArgmax1Pipe);
							if (!tr.specArgmax1Bg || tr.specArgmax1Logits !== logits) {
								tr.specArgmax1Bg = this.device.createBindGroup({
									layout: this.specArgmax1Pipe.getBindGroupLayout(0),
									entries: [
										{ binding: 0, resource: { buffer: tr.specArgmax1Uni } },
										{ binding: 1, resource: { buffer: logits } },
										{ binding: 2, resource: { buffer: tr.argmaxChunkVal } },
										{ binding: 3, resource: { buffer: tr.argmaxChunkIdx } },
									],
								});
								tr.specArgmax1Logits = logits;
							}
							pass.setBindGroup(0, tr.specArgmax1Bg);
						}
						pass.dispatchWorkgroups(SPEC_ARGMAX_CHUNKS, effW);

						let acBg = bindings.argmax;
						if (!acBg) {
							acBg = this.device.createBindGroup({
								layout: treePipes.argmaxChooseBranch.getBindGroupLayout(0),
								entries: [
									{ binding: 0, resource: { buffer: tr.chooseUni } },
									{ binding: 1, resource: { buffer: tr.argmaxChunkVal } },
									{ binding: 2, resource: { buffer: tr.argmaxChunkIdx } },
									{ binding: 3, resource: { buffer: parentsBuf } },
									{ binding: 4, resource: { buffer: tokensBuf } },
									{ binding: 5, resource: { buffer: metaBuf } },
									{ binding: 6, resource: { buffer: tr.acceptStateBuf } },
								],
							});
							bindings.argmax = acBg;
						}
						pass.setPipeline(treePipes.argmaxChooseBranch);
						pass.setBindGroup(0, acBg);
						pass.dispatchWorkgroups(1);

						prefill.encodeTreeCommit(pass, host, arena, treeCtx, tr.acceptStateBuf, effW, start, this.allocatedGlobalPositions);
						pass.end();
					} else {
						pass.end();
						for (let r = 0; r < effW; r++) {
							enc.copyBufferToBuffer(logits, r * V * 4, this.logitsBuf, 0, V * 4);
							const argmax = enc.beginComputePass();
							if (treeSampleCache) this.encodeSampledArgmax(argmax, treeSampleCache.pass1BindGroups[r]!);
							else this.encodeGreedyArgmax(argmax);
							argmax.end();
							enc.copyBufferToBuffer(this.argmaxTokenBuf, 0, tr.picksBuf, r * 4, 4);
						}
						const commitPass = enc.beginComputePass({ label: "verify_tree_choose_commit" });
						encodeChooseAndCommit(commitPass);
						commitPass.end();
					}

					if (readLogits) {
						const nBytes = effW * V * 4;
						logitsReadBuf = this.device.createBuffer({
							label: "verify_tree_logits_read",
							size: nBytes,
							usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
						});
						enc.copyBufferToBuffer(logits, 0, logitsReadBuf, 0, nBytes);
					}
				} else {
					if (readLogits) {
						const nBytes = effW * V * 4;
						logitsReadBuf = this.device.createBuffer({
							label: "verify_tree_logits_read",
							size: nBytes,
							usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
						});
					}
					for (let r = 0; r < effW; r++) {
						enc.copyBufferToBuffer(rows, r * H * 4, this.finalHiddenBuf, 0, H * 4);
						const hp = enc.beginComputePass();
						if (treeSampleCache) {
							this.encodeSampledHead(hp, treeSampleCache.pass1BindGroups[r]!);
						} else if (readLogits) {
							if (!this.encodeQuantizedProjection(hp, this.unembedWeight, this.finalHiddenBuf, this.logitsBuf)) {
								hp.setPipeline(this.bf16Pipes.matvecSoftcap);
								hp.setBindGroup(
									0,
									this.bg(this.bf16Pipes.matvecSoftcap, [
										[0, this.mvUnembedParamsBuf],
										[1, this.unembedWeight],
										[2, this.finalHiddenBuf],
										[3, this.logitsBuf],
									]),
								);
								hp.dispatchWorkgroups(bf16MatvecWorkgroups(V));
							}
							this.encodeGreedyArgmax(hp);
						} else {
							this.encodeGreedyHead(hp);
						}
						hp.end();
						enc.copyBufferToBuffer(this.argmaxTokenBuf, 0, tr.picksBuf, r * 4, 4);
						if (logitsReadBuf) {
							enc.copyBufferToBuffer(this.logitsBuf, 0, logitsReadBuf, r * V * 4, V * 4);
						}
					}
					const pass = enc.beginComputePass({ label: "verify_tree_choose_commit" });
					encodeChooseAndCommit(pass);
					pass.end();
				}

				enc.copyBufferToBuffer(tr.acceptStateBuf, 0, tr.acceptReadBuf, 0, DFLASH_TREE_ACCEPT_STATE_U32S * 4);
				if (readTaps && tr.tapBufs) {
					const nBytes = effW * H * 4;
					for (const [vid, tb] of tr.tapBufs.entries()) {
						const rb = this.device.createBuffer({
							label: `verify_tree_tap_read_${vid}`,
							size: nBytes,
							usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
						});
						tapReadBufs.set(vid, rb);
						enc.copyBufferToBuffer(tb, 0, rb, 0, nBytes);
					}
				}

				const commands: GPUCommandBuffer[] = [enc.finish()];
				if (gpuTreeTapCommit) {
					const commitEncoder = this.device.createCommandEncoder({ label: "verify_tree_drafter_commit" });
					gpuTreeTapCommit.encodeCommitTreeFromGpu(commitEncoder, {
						tapBufs: tr.tapBufs!,
						tapIds: this.config.targetLayerIds,
						width: effW,
						acceptState: tr.acceptStateBuf,
						meta: metaBuf,
					});
					drafterCommitted = true;
					try {
						commands.push(commitEncoder.finish());
					} catch (error) {
						try {
							gpuTreeTapCommit.advanceContext(0);
							drafterCommitted = false;
						} catch {
							resetTreeState();
						}
						throw error;
					}
				}

				settled = false;
				submittedCommit = true;
				this.device.queue.submit(commands);

				// The branch is irrevocably submitted. Finish all reads even on a late stop
				// so the caller receives the committed tokens and both cursors advance together.
				const commitSignal = this.destroyAbort.signal;
				const acceptP = readMappedU32(tr.acceptReadBuf, DFLASH_TREE_ACCEPT_STATE_U32S, commitSignal);
				const logitsP = logitsReadBuf
					? awaitMapRead(logitsReadBuf, commitSignal).then(() => {
							const out = new Float32Array(logitsReadBuf!.getMappedRange()).slice();
							unmapBufferSafely(logitsReadBuf!);
							return out;
						})
					: Promise.resolve(undefined);
				const tapEntries = Array.from(tapReadBufs.entries());
				const tapsP = Promise.all(
					tapEntries.map(async ([vid, rb]) => {
						await awaitMapRead(rb, commitSignal);
						const out = new Float32Array(rb.getMappedRange()).slice();
						unmapBufferSafely(rb);
						return [vid, out] as const;
					}),
				);
				const [accRes, logitsRes, tapsRes] = await Promise.allSettled([acceptP, logitsP, tapsP]);
				this.assertAlive();
				if (accRes.status === "rejected") throw accRes.reason;
				const st = accRes.value;
				const completed = st[0] === effW;
				const committed = completed ? st[2]! : 0;
				if (completed && (committed < 1 || committed > effW)) {
					throw new Error(`Tree verify returned invalid committed count ${committed} for width ${effW}`);
				}
				const newPosition = start + committed;
				// Settle both cursors before reporting optional diagnostic failures.
				if (drafterCommitted) {
					gpuTreeTapCommit!.advanceContext(committed);
					drafterCommitted = false;
				}
				this.position = newPosition;
				settled = true;

				if (logitsRes.status === "rejected") throw logitsRes.reason;
				if (tapsRes.status === "rejected") throw tapsRes.reason;

				let taps: Map<number, Float32Array> | undefined;
				if (readTaps) {
					taps = new Map(tapsRes.value);
				}
				return {
					completed,
					basePos: start,
					width: effW,
					winnerRow: completed ? st[1]! : 0,
					winnerMask: completed ? st[14]! : 0,
					accepted: completed ? st[5]! : 0,
					committed,
					nextAnchor: completed ? st[3]! : 0,
					newPosition,
					emittedTokens: Array.from({ length: committed }, (_, idx) => st[6 + idx]!),
					gpuMs: null,
					wallMs: performance.now() - wallStart,
					...(logitsRes.value !== undefined ? { logits: logitsRes.value } : {}),
					...(taps !== undefined ? { taps } : {}),
				};
			} finally {
				destroyResourceSafely(logitsReadBuf);
				for (const rb of tapReadBufs.values()) destroyResourceSafely(rb);
				if (!settled) {
					if (submittedCommit) resetTreeState();
					await drainQueueOnError(this.device, abortSig);
					this.destroyVerifyCache();
				} else if (cache) {
					const arenaToClean = cache.arena;
					runCleanupSafely(() => prefill.destroyEphemeral(arenaToClean));
				}
			}
		});
	}

	private collectEngineForbiddenTapBuffers(extraCache?: InklingRealEngine["verifyCache"]): Set<GPUBuffer> {
		const forbidden = new Set<GPUBuffer>();
		const add = (buf: GPUBuffer | GpuSliceBinding | null | undefined) => {
			if (!buf) return;
			forbidden.add("buffer" in buf ? buf.buffer : buf);
		};
		for (const b of this.ownedBuffers) forbidden.add(b);
		for (const b of this.bankBuffers) forbidden.add(b);
		for (const vc of this.visitCaches) {
			add(vc.slotA);
			add(vc.slotB);
			add(vc.kConvState);
			add(vc.vConvState);
			add(vc.attnConvState);
			add(vc.mlpConvState);
		}
		add(this.attnScratch.m);
		add(this.attnScratch.l);
		add(this.attnScratch.o);
		if (this.q4Embed) {
			add(this.q4Embed.table.lo4);
			add(this.q4Embed.table.meta);
			add(this.q4Embed.params);
			add(this.q4Embed.ids);
		}
		for (const qp of this.quantizedProjections.values()) {
			add(qp.params);
			for (const w of qp.weights) forbidden.add(w);
		}
		if (this.fusedAttnProjection) {
			add(this.fusedAttnProjection.paramsSeparate);
			add(this.fusedAttnProjection.paramsShared);
			add(this.fusedAttnProjection.output);
			add(this.fusedAttnProjection.packStaticParams);
			add(this.fusedAttnProjection.packDynamicParams);
			for (const ws of this.fusedAttnProjection.weightsByLayer.values()) {
				for (const w of ws) forbidden.add(w);
			}
		}
		if (this.q3Moe) {
			add(this.q3Moe.pair);
			add(this.q3Moe.reduce.params);
			if (this.q3Moe.kernel === "stream") {
				add(this.q3Moe.gateUp?.params);
				add(this.q3Moe.down?.params);
			} else {
				add(this.q3Moe.planParams);
				add(this.q3Moe.gateUpDims);
				add(this.q3Moe.downDims);
				add(this.q3Moe.tiles);
				add(this.q3Moe.indGateUp);
				add(this.q3Moe.indDown);
			}
		}
		if (this.q25Moe) {
			add(this.q25Moe.gateUp.params);
			add(this.q25Moe.down.params);
		}
		if (this.cptcMoe) {
			add(this.cptcMoe.gateUp.params);
			add(this.cptcMoe.down.params);
		}
		add(this.cptcPairLutBuf);
		add(this.cptcLut4096Buf);
		add(this.trellisCodebookBuf);
		if (this.trellisMoe) {
			add(this.trellisMoe.planU);
			add(this.trellisMoe.tiles);
			add(this.trellisMoe.xRotGu);
			add(this.trellisMoe.zGu);
			add(this.trellisMoe.xRotDn);
			add(this.trellisMoe.zDn);
			add(this.trellisMoe.rotInU);
			add(this.trellisMoe.guU);
			add(this.trellisMoe.swiU);
			add(this.trellisMoe.dnU);
			add(this.trellisMoe.rotOutU);
		}
		for (const lw of this.layers) {
			if (lw.trellis) {
				add(lw.trellis.codes);
				add(lw.trellis.pageTable);
				add(lw.trellis.meta);
			}
		}
		if (this.headPreview) {
			for (const b of this.headPreview.buffers) forbidden.add(b);
		}
		add(this.headPreviewTableOnlyBuf);
		add(this.sharedVerifyLogitsBuf);
		if (this.earlyExpertRun) {
			add(this.earlyExpertRun.redoSlots);
			add(this.earlyExpertRun.redoWeights);
		}
		const addCache = (c: InklingRealEngine["verifyCache"]) => {
			if (!c) return;
			add(c.rows);
			add(c.picksBuf);
			add(c.read);
			add(c.logits);
			add(c.sample?.paramsBuf);
			for (const b of c.arena.buffers) forbidden.add(b);
			for (const b of c.arena.uniforms.values()) forbidden.add(b);
			if (c.rollback) {
				add(c.rollback.history);
				add(c.rollback.saved);
				add(c.rollback.slotsData);
				add(c.rollback.slotsMeta);
				add(c.rollback.params);
			}
			if (c.tree) {
				const tr = c.tree;
				add(tr.kvStage);
				add(tr.attnStage);
				add(tr.mlpStage);
				add(tr.kv35StagedData);
				add(tr.kv35StagedMeta);
				add(tr.pm);
				add(tr.pl);
				add(tr.po);
				add(tr.prepSlideU);
				add(tr.prepGlobU);
				add(tr.attnSlideU);
				add(tr.attnGlobU);
				add(tr.kvCommitSlideU);
				add(tr.kvCommitGlobU);
				add(tr.cpuTokensBuf);
				add(tr.cpuParentsBuf);
				add(tr.cpuMetaBuf);
				add(tr.gpuMetaReadBuf);
				add(tr.specArgmax1Uni);
				add(tr.argmaxChunkVal);
				add(tr.argmaxChunkIdx);
				add(tr.chooseUni);
				add(tr.picksBuf);
				add(tr.acceptStateBuf);
				add(tr.acceptReadBuf);
				if (tr.tapBufs) {
					for (const tb of tr.tapBufs.values()) add(tb);
				}
			}
		};
		addCache(this.verifyCache);
		if (extraCache && extraCache !== this.verifyCache) addCache(extraCache);
		return forbidden;
	}

	private assertTapOutputsAllowed(
		tapOutputs: ReadonlyMap<number, GPUBuffer>,
		extraCache?: InklingRealEngine["verifyCache"],
	): void {
		const forbidden = this.collectEngineForbiddenTapBuffers(extraCache);
		for (const [visitId, buf] of tapOutputs) {
			if (forbidden.has(buf)) {
				throw new RangeError(`tapOutputs[${visitId}] buffer must not alias internal engine buffers`);
			}
		}
	}

	/**
	 * Reuse or lazily allocate the persistent verify arena and staging buffers sized for `T <= 8 ? 8 : INKLING_VERIFY_MAX_DRAFTS + 1`
	 * (capped at `maxCapT`). Caching `host` preserves `arena.bindGroupHost === host` so `bgCached()` stays hot across calls.
	 */
	private ensureVerifyCache(
		prefill: InklingRealBatchedPrefill,
		T: number,
		prebuiltHost: InklingRealPrefillHost | null,
		prebuiltMaxCapT: number,
	): NonNullable<InklingRealEngine["verifyCache"]> {
		if (this.verifyCache && this.verifyCache.capT >= T) return this.verifyCache;
		this.destroyVerifyCache();
		const host = prebuiltHost ?? this.buildBatchedPrefillHost();
		if (!host) {
			throw new Error("InklingRealEngine.verify needs the batched prefill path (q3a/q4 dense, kv35_hadamard)");
		}
		const maxCapT = prebuiltMaxCapT > 0 ? prebuiltMaxCapT : InklingRealBatchedPrefill.chooseCapT(host, REAL_PREFILL_MIN_CHUNK);
		if (maxCapT < T) {
			throw new Error("InklingRealEngine.verify needs the batched prefill path (q3a/q4 dense, kv35_hadamard)");
		}
		const capT = Math.min(maxCapT, T <= 8 ? 8 : INKLING_VERIFY_MAX_DRAFTS + 1);
		const H = this.config.hiddenSize;
		let rows: GPUBuffer | null = null;
		let picksBuf: GPUBuffer | null = null;
		let read: GPUBuffer | null = null;
		let arena: ReturnType<InklingRealBatchedPrefill["allocateArena"]> | null = null;
		let headBindGroups: Map<string, GPUBindGroup>;
		try {
			rows = this.device.createBuffer({ label: "verify_rows", size: capT * H * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			picksBuf = this.device.createBuffer({ label: "verify_picks", size: capT * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
			read = this.device.createBuffer({ label: "verify_read", size: capT * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
			arena = prefill.allocateArena(host, capT);
			headBindGroups = new Map();
		} catch (error) {
			if (arena) runCleanupSafely(() => prefill.destroyArena(arena!));
			destroyResourceSafely(rows);
			destroyResourceSafely(picksBuf);
			destroyResourceSafely(read);
			throw error;
		}
		const sharedLogits =
			this.sharedVerifyLogitsBuf && this.sharedVerifyLogitsBuf.size >= capT * this.config.unpaddedVocabSize * 4
				? this.sharedVerifyLogitsBuf
				: null;
		const cache: NonNullable<InklingRealEngine["verifyCache"]> = {
			prefill,
			host,
			maxCapT,
			capT,
			rows,
			picksBuf,
			read,
			logits: sharedLogits,
			headBindGroups,
			sample: null,
			arena,
			rollback: null,
			tree: null,
		};
		this.verifyCache = cache;
		return cache;
	}

	/**
	 * Lazily allocate persistent rollback scratch buffers and cached KV35 slot-copy bind groups on `cache`,
	 * sized for `cache.capT` so repeated verify calls of any `T <= cache.capT` reuse the exact same buffers.
	 */
	private ensureVerifyRollback(
		cache: NonNullable<InklingRealEngine["verifyCache"]>,
	): NonNullable<NonNullable<InklingRealEngine["verifyCache"]>["rollback"]> {
		if (cache.rollback) return cache.rollback;
		const cfg = this.config;
		const kvHeads = cfg.numKeyValueHeads;
		const nKV = kvHeads * cfg.headDim;
		const rowBytes = [nKV, nKV, cfg.hiddenSize, cfg.hiddenSize].map((c) => c * 4);
		const visitRowBytes = rowBytes.reduce((a, b) => a + b, 0);
		const visits = this.schedule.map((step) => {
			const vc = this.visitCaches[step.cacheIdx]!;
			return { vc, sliding: step.isSliding, states: [vc.kConvState, vc.vConvState, vc.attnConvState, vc.mlpConvState] };
		});
		const sliding = visits.filter((v) => v.sliding).map((v) => v.vc);
		// Each sliding visit's saved slots start on a fresh 8-slot block, in the same layout as the ring.
		const tPadMax = Math.ceil(cache.capT / 8) * 8;
		const align = this.device.limits.minUniformBufferOffsetAlignment;
		const stride = Math.ceil(32 / align) * align;
		let history: GPUBuffer | null = null;
		let saved: GPUBuffer | null = null;
		let slotsData: GPUBuffer | null = null;
		let slotsMeta: GPUBuffer | null = null;
		let params: GPUBuffer | null = null;
		let paramsData: Uint32Array<ArrayBuffer> | null = null;
		let saveBindGroups: GPUBindGroup[] = [];
		let restoreBindGroups: GPUBindGroup[] = [];
		try {
			history = this.device.createBuffer({
				label: "verify_conv_history",
				size: visits.length * cache.capT * visitRowBytes,
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
			});
			saved = this.device.createBuffer({
				label: "verify_conv_saved",
				size: visits.length * 3 * visitRowBytes,
				usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
			});
			if (sliding.length) {
				slotsData = this.device.createBuffer({
					label: "verify_slots_data",
					size: sliding.length * tPadMax * kvHeads * 96,
					usage: GPUBufferUsage.STORAGE,
				});
				slotsMeta = this.device.createBuffer({
					label: "verify_slots_meta",
					size: sliding.length * tPadMax * kvHeads * 16,
					usage: GPUBufferUsage.STORAGE,
				});
				params = this.device.createBuffer({
					label: "verify_slots_params",
					size: sliding.length * stride,
					usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
				});
				paramsData = new Uint32Array((sliding.length * stride) / 4);
				this.kv35SlotCopyPipe ??= this.device.createComputePipeline({
					label: "verify_copy_kv35_slots",
					layout: "auto",
					compute: { module: this.device.createShaderModule({ code: REAL_PREFILL_COPY_KV35_SLOTS_WGSL }), entryPoint: "main" },
				});
				const layout = this.kv35SlotCopyPipe.getBindGroupLayout(0);
				const scratch = [slotsData, slotsMeta];
				saveBindGroups = sliding.map((vc, i) => {
					const entries = [{ buffer: params!, offset: i * stride, size: 32 }, ...[vc.slotA, vc.slotB, ...scratch].map((b) => ({ buffer: b }))];
					return this.device.createBindGroup({ layout, entries: entries.map((resource, binding) => ({ binding, resource })) });
				});
				restoreBindGroups = sliding.map((vc, i) => {
					const entries = [{ buffer: params!, offset: i * stride, size: 32 }, ...[...scratch, vc.slotA, vc.slotB].map((b) => ({ buffer: b }))];
					return this.device.createBindGroup({ layout, entries: entries.map((resource, binding) => ({ binding, resource })) });
				});
			}
		} catch (error) {
			destroyResourceSafely(history);
			destroyResourceSafely(saved);
			destroyResourceSafely(slotsData);
			destroyResourceSafely(slotsMeta);
			destroyResourceSafely(params);
			throw error;
		}
		const rollback = {
			rowBytes,
			visitRowBytes,
			visits,
			sliding,
			tPadMax,
			stride,
			history,
			saved,
			slotsData,
			slotsMeta,
			params,
			paramsData,
			saveBindGroups,
			restoreBindGroups,
		};
		cache.rollback = rollback;
		return rollback;
	}

	/**
	 * Submit copies of what a `T`-token verify at `start` overwrites: every visit's conv states, and each sliding visit's
	 * ring slots for positions `start..start+T-1`. Global KV is indexed by position, so moving the position back undoes it.
	 */
	private encodeVerifyRollbackSave(
		rollback: NonNullable<NonNullable<InklingRealEngine["verifyCache"]>["rollback"]>,
		T: number,
		start: number,
	): void {
		const kvHeads = this.config.numKeyValueHeads;
		const W = this.config.slidingWindowSize;
		const { rowBytes, visitRowBytes, visits, sliding, tPadMax, stride, saved, params, paramsData, saveBindGroups } = rollback;
		const enc = this.device.createCommandEncoder({ label: "verify_save" });
		visits.forEach(({ states }, v) => {
			let off = v * 3 * visitRowBytes;
			states.forEach((b, k) => {
				enc.copyBufferToBuffer(b, 0, saved, off, 3 * rowBytes[k]!);
				off += 3 * rowBytes[k]!;
			});
		});
		if (sliding.length) {
			const data = paramsData!;
			const strideWords = stride / 4;
			for (let i = 0; i < sliding.length; i++) {
				const base = i * strideWords;
				data[base] = T;
				data[base + 1] = kvHeads;
				data[base + 2] = start;
				data[base + 3] = W;
				data[base + 4] = i * tPadMax;
				data[base + 5] = 0;
				data[base + 6] = 0;
				data[base + 7] = 0;
			}
			this.device.queue.writeBuffer(params!, 0, data);
			const pass = enc.beginComputePass({ label: "verify_copy_kv35_slots" });
			pass.setPipeline(this.kv35SlotCopyPipe!);
			for (let i = 0; i < sliding.length; i++) {
				pass.setBindGroup(0, saveBindGroups[i]!);
				pass.dispatchWorkgroups(T, kvHeads);
			}
			pass.end();
		}
		this.device.queue.submit([enc.finish()]);
	}

	/** Rebuild conv states from saved inputs + verify `history` and put back rejected sliding-window ring slots. */
	private encodeVerifyRollbackRestore(
		rollback: NonNullable<NonNullable<InklingRealEngine["verifyCache"]>["rollback"]>,
		T: number,
		start: number,
		j: number,
	): void {
		const kvHeads = this.config.numKeyValueHeads;
		const W = this.config.slidingWindowSize;
		const { rowBytes, visitRowBytes, visits, sliding, tPadMax, stride, history, saved, params, paramsData, restoreBindGroups } = rollback;
		// Kept conv state = rows j+1..j+3 of [saved 3 rows | inputs 0..T-1].
		const fromSaved = Math.max(0, 2 - j);
		const enc = this.device.createCommandEncoder({ label: "verify_rollback" });
		visits.forEach(({ states }, v) => {
			let savedOff = v * 3 * visitRowBytes;
			let histOff = v * T * visitRowBytes;
			states.forEach((b, k) => {
				const C = rowBytes[k]!;
				if (fromSaved) enc.copyBufferToBuffer(saved, savedOff + (j + 1) * C, b, 0, fromSaved * C);
				enc.copyBufferToBuffer(history, histOff + Math.max(0, j - 2) * C, b, fromSaved * C, (3 - fromSaved) * C);
				savedOff += 3 * C;
				histOff += T * C;
			});
		});
		if (sliding.length) {
			const count = T - 1 - j;
			const data = paramsData!;
			const strideWords = stride / 4;
			for (let i = 0; i < sliding.length; i++) {
				const base = i * strideWords;
				data[base] = count;
				data[base + 1] = kvHeads;
				data[base + 2] = i * tPadMax + j + 1;
				data[base + 3] = 0;
				data[base + 4] = start + j + 1;
				data[base + 5] = W;
				data[base + 6] = 0;
				data[base + 7] = 0;
			}
			this.device.queue.writeBuffer(params!, 0, data);
			const pass = enc.beginComputePass({ label: "verify_copy_kv35_slots" });
			pass.setPipeline(this.kv35SlotCopyPipe!);
			for (let i = 0; i < sliding.length; i++) {
				pass.setBindGroup(0, restoreBindGroups[i]!);
				pass.dispatchWorkgroups(count, kvHeads);
			}
			pass.end();
		}
		this.device.queue.submit([enc.finish()]);
	}

	/** Lazily allocate aligned per-row `SampleParams` uniform slots & bind groups for sampled `verify()`. */
	private ensureVerifySampleCache(
		cache: NonNullable<InklingRealEngine["verifyCache"]>,
	): NonNullable<NonNullable<InklingRealEngine["verifyCache"]>["sample"]> {
		if (cache.sample) return cache.sample;
		const sampledPipe = this.sampledPass1?.pipe;
		if (!sampledPipe) {
			throw new Error("Sampled verify requires setSampling() to compile sampledPass1 first");
		}
		const align = Math.max(SAMPLE_PARAMS_BYTES, this.device.limits.minUniformBufferOffsetAlignment || 256);
		const stride = Math.ceil(SAMPLE_PARAMS_BYTES / align) * align;
		const paramsBuf = this.device.createBuffer({
			label: "verify_sample_params",
			size: cache.capT * stride,
			usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
		});
		const pass1BindGroups: GPUBindGroup[] = [];
		try {
			const layout = sampledPipe.getBindGroupLayout(0);
			for (let r = 0; r < cache.capT; r++) {
				pass1BindGroups.push(
					this.device.createBindGroup({
						layout,
						entries: [
							{ binding: 0, resource: { buffer: this.argmaxParamsBuf } },
							{ binding: 1, resource: { buffer: this.logitsBuf } },
							{ binding: 2, resource: { buffer: this.argmaxValBuf } },
							{ binding: 3, resource: { buffer: this.argmaxIdxBuf } },
							{ binding: 4, resource: { buffer: paramsBuf, offset: r * stride, size: SAMPLE_PARAMS_BYTES } },
						],
					}),
				);
			}
		} catch (error) {
			destroyResourceSafely(paramsBuf);
			throw error;
		}
		cache.sample = {
			stride,
			paramsBuf,
			staging: new Uint8Array(new ArrayBuffer(cache.capT * stride)),
			pass1BindGroups,
		};
		return cache.sample;
	}

	/** Exact full-vocabulary projection + Gumbel-max sampled argmax on `finalHiddenBuf` into `argmaxTokenBuf`. */
	private encodeSampledHead(pass: GPUComputePassEncoder, pass1Bg: GPUBindGroup): void {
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
			pass.dispatchWorkgroups(bf16MatvecWorkgroups(this.config.unpaddedVocabSize));
		}
		this.encodeSampledArgmax(pass, pass1Bg);
	}

	/** Gumbel-max sampled argmax of `logitsBuf` into `argmaxTokenBuf` using a row-specific `SampleParams` bind group. */
	private encodeSampledArgmax(pass: GPUComputePassEncoder, pass1Bg: GPUBindGroup): void {
		pass.setPipeline(this.sampledPass1!.pipe);
		pass.setBindGroup(0, pass1Bg);
		pass.dispatchWorkgroups(this.argmaxGroups);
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
	}

	/** Greedy head on `finalHiddenBuf` into `argmaxTokenBuf`, as the decode step encodes it with sampling off. */
	private encodeGreedyHead(pass: GPUComputePassEncoder): void {
		if (this.headPreview?.ready(false)) {
			this.headPreview.encode(pass, false);
			return;
		}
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
			pass.dispatchWorkgroups(bf16MatvecWorkgroups(this.config.unpaddedVocabSize));
		}
		this.encodeGreedyArgmax(pass);
	}

	/** Greedy argmax of `logitsBuf` into `argmaxTokenBuf`. */
	private encodeGreedyArgmax(pass: GPUComputePassEncoder): void {
		pass.setPipeline(this.argmaxPass1Pipe);
		pass.setBindGroup(
			0,
			this.bg(this.argmaxPass1Pipe, [
				[0, this.argmaxParamsBuf],
				[1, this.logitsBuf],
				[2, this.argmaxValBuf],
				[3, this.argmaxIdxBuf],
			]),
		);
		pass.dispatchWorkgroups(this.argmaxGroups);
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
		let effectivePipelined = false;
		const finish = (): InklingDecodeStreamResult => {
			const wallMs = performance.now() - start;
			return {
				tokenIds, fedTokenIds, stopReason, pipelined: effectivePipelined, wallMs, gpuMs,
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
			// Dynamic experts can skip timestamps even on a timestamp-capable device.
			gpuMs = gpuMs === null || step.gpuMs === null ? null : gpuMs + step.gpuMs;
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
			this.boundedGateStartVisit === 0 &&
			!this.hasColdProgressiveExperts &&
			(this.q3Kernel === "stream" || this.moeFormat === "trellis") &&
			this.ensureExpertGatePair() !== null;
		if (
			!o.pipelined ||
			this.embedsFromCpu ||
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
				const step = await this.runToken(token, {
					signal: this.hasBoundedExperts || this.hasColdProgressiveExperts || this.pagedCpuEmbed ? o.signal : undefined,
					allowUnfedAbort: true,
				});
				if (!step) {
					stopReason = "aborted";
					return finish();
				}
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
		effectivePipelined = true;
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
				signal?.throwIfAborted();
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

	private async runPrefill(
		tokens: readonly number[],
		opts: InklingStepOptions,
		gpuChunkTaps: { tapOutputs: Map<number, GPUBuffer>; onChunk: (rows: number, startPos: number) => void | Promise<void> } | null = null,
	): Promise<InklingGpuStepResult> {
		if (!tokens.length) throw new RangeError("promptTokens must be non-empty");
		this.assertCapacity(tokens.length);
		for (const token of tokens) this.assertToken(token);
		if (gpuChunkTaps && gpuChunkTaps.tapOutputs.size > 0) {
			this.assertTapOutputsAllowed(gpuChunkTaps.tapOutputs);
		}
		const start = performance.now();
		opts.signal?.throwIfAborted();
		if (this.position + tokens.length > this.allocatedGlobalPositions) {
			await this.ensureGlobalPositions(this.position + tokens.length);
			opts.signal?.throwIfAborted();
			if (gpuChunkTaps && gpuChunkTaps.tapOutputs.size > 0) {
				this.assertTapOutputsAllowed(gpuChunkTaps.tapOutputs);
			}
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
			opts.signal?.throwIfAborted();
		}
		if (
			this.pagedCpuEmbed &&
			!this.pagedCpuEmbed.hasAllRows(tokens) &&
			this.pagedCpuEmbed.fitsDistinctInCapacity(tokens)
		) {
			await this.pagedCpuEmbed.ensureRows(tokens, opts.signal);
			opts.signal?.throwIfAborted();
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
		let requestedPrefillCap =
			prefillPacing?.maxPrefillChunkTokens && prefillPacing.maxPrefillChunkTokens > 0
				? Math.min(REAL_PREFILL_MAX_CHUNK, Math.floor(prefillPacing.maxPrefillChunkTokens), prefixCount)
				: Math.min(REAL_PREFILL_MAX_CHUNK, prefixCount);
		const totalV = this.schedule.length;
		if (gpuChunkTaps && gpuChunkTaps.tapOutputs.size > 0) {
			const rowBytes = this.config.hiddenSize * 4;
			let minTapRows = Infinity;
			for (const buf of gpuChunkTaps.tapOutputs.values()) {
				minTapRows = Math.min(minTapRows, Math.floor(buf.size / rowBytes));
			}
			const maxBind = this.device.limits?.maxStorageBufferBindingSize;
			if (typeof maxBind === "number") {
				minTapRows = Math.min(minTapRows, Math.floor(maxBind / rowBytes));
			}
			requestedPrefillCap = Math.min(requestedPrefillCap, minTapRows);
		}
		try {
			if (this.useBatchedPrefill && requestedPrefillCap >= REAL_PREFILL_MIN_CHUNK && !opts.profileStages) {
				const host = this.buildBatchedPrefillHost();
				const capT = host ? InklingRealBatchedPrefill.chooseCapT(host, requestedPrefillCap) : 0;
				if (host && capT >= REAL_PREFILL_MIN_CHUNK) {
					this.batchedPrefill ??= new InklingRealBatchedPrefill(host);
					const superT = !gpuChunkTaps && this.hasBoundedExperts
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
									await waitQueueWorkDone(this.device, opts.signal);
									drainedPosition = this.position;
									this.batchedPrefill.destroyEphemeral(arena);
									if (prefillGapMs > 0 && prefixCount - i >= REAL_PREFILL_MIN_CHUNK) {
										await prefillSleep(prefillGapMs, opts.signal);
									}
								}
							}
						} else {
							const chunkTapOutputs = gpuChunkTaps && gpuChunkTaps.tapOutputs.size > 0 ? gpuChunkTaps.tapOutputs : undefined;
							const chunkFinalHidden: PrefillFinalHidden | undefined =
								chunkTapOutputs && chunkTapOutputs.has(totalV)
									? { outputQuery: this.outputQuery, finalNormF32: this.finalNormF32Buf, out: chunkTapOutputs.get(totalV)! }
									: undefined;
							while (prefixCount - i >= REAL_PREFILL_MIN_CHUNK) {
								opts.signal?.throwIfAborted();
								const chunkLen = Math.min(capT, prefixCount - i);
								const chunkStartPos = this.position;
								const chunkSlice = tokens.slice(i, i + chunkLen);
								const needsPagedEmbed =
									this.pagedCpuEmbed !== null && !this.pagedCpuEmbed.hasAllRows(chunkSlice);
								const needsDemand =
									this.hasBoundedExperts || this.hasColdProgressiveExperts || needsPagedEmbed;
								const maxInFlight = needsDemand || prefillGapMs > 0 || capT >= 128 || gpuChunkTaps !== null ? 1 : 2;
								if (needsDemand) {
									if (chunksInFlight > 0) {
										await waitQueueWorkDone(this.device, opts.signal);
										drainedPosition = this.position;
										this.batchedPrefill.destroyEphemeral(arena);
										chunksInFlight = 0;
									}
									await this.batchedPrefill.encodeAndSubmitChunkDemand(
										host,
										arena,
										chunkSlice,
										chunkStartPos,
										{
											signal: opts.signal,
											...(chunkFinalHidden ? { finalHidden: chunkFinalHidden } : {}),
											...(chunkTapOutputs ? { tapOutputs: chunkTapOutputs } : {}),
										},
									);
								} else {
									this.batchedPrefill.encodeAndSubmitChunk(
										host,
										arena,
										chunkSlice,
										chunkStartPos,
										chunkFinalHidden,
										undefined,
										chunkTapOutputs,
									);
								}
								this.position += chunkLen;
								i += chunkLen;
								chunksInFlight++;
								if (gpuChunkTaps) {
									await gpuChunkTaps.onChunk(chunkLen, chunkStartPos);
									opts.signal?.throwIfAborted();
								}
								if (chunksInFlight >= maxInFlight || prefixCount - i < REAL_PREFILL_MIN_CHUNK) {
									await waitQueueWorkDone(this.device, opts.signal);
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
						try {
							if (this.position > drainedPosition) {
								await drainQueueOnError(this.device, opts.signal);
								drainedPosition = this.position;
							}
						} finally {
							runCleanupSafely(() => this.batchedPrefill?.destroyArena(arena));
						}
					}
				}
			}
			const leftoverOpts: InternalInklingStepOptions = {
				...(opts.signal ? { signal: opts.signal } : {}),
				...(gpuChunkTaps && gpuChunkTaps.tapOutputs.size > 0 ? { gpuTapOutputs: gpuChunkTaps.tapOutputs } : {}),
			};
			for (; i < prefixCount; i++) {
				opts.signal?.throwIfAborted();
				const tokenStartPos = this.position;
				await this.runToken(tokens[i]!, leftoverOpts, true);
				if (gpuChunkTaps) {
					await gpuChunkTaps.onChunk(1, tokenStartPos);
					opts.signal?.throwIfAborted();
				}
				if (this.hasBoundedExperts || (i + 1) % PREFILL_SUBMITS_IN_FLIGHT === 0) {
					await waitQueueWorkDone(this.device, opts.signal);
					drainedPosition = this.position;
					if (prefillGapMs > 0 && i + 1 < prefixCount) {
						await prefillSleep(prefillGapMs, opts.signal);
					}
				}
			}
			opts.signal?.throwIfAborted();
			const lastStartPos = this.position;
			const lastOpts: InternalInklingStepOptions =
				gpuChunkTaps && gpuChunkTaps.tapOutputs.size > 0
					? { ...opts, gpuTapOutputs: gpuChunkTaps.tapOutputs }
					: opts;
			const last = await this.runToken(tokens[tokens.length - 1]!, lastOpts);
			if (gpuChunkTaps) {
				await gpuChunkTaps.onChunk(1, lastStartPos);
			}
			drainedPosition = this.position;
			return { ...last, wallMs: performance.now() - start };
		} catch (error) {
			if (this.position > drainedPosition) {
				// Keep the sequence locked until submitted prompt work has settled, without hanging on abort.
				await drainQueueOnError(this.device, opts.signal);
			}
			throw error;
		}
	}

	private buildBatchedPrefillHost(): InklingRealPrefillHost | null {
		if (
			(this.denseFormat !== "q3a" && this.denseFormat !== "q4") ||
			this.kvFormat !== "kv35_hadamard" ||
			!this.fusedAttnProjection ||
			(this.usesGpuQ4Embed && !this.q4Embed && !this.embedsFromCpu)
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
			q25Compact19: this.q25Compact19,
			q25Compact20: this.q25Compact20,
			cptcCodecs: this.cptcCodecs,
			cptcPairLutBuf: this.cptcPairLutBuf,
			cptcLut4096Buf: this.cptcLut4096Buf,
			trellisConfig: this.trellisConfig,
			trellisCodebookBuf: this.trellisCodebookBuf,
			q25SmallTSeqH: this.q25SmallTSeqH,
			smallTFastPath: this.smallTFastPath,
			smallTQ3AF16ShX: this.smallTQ3AF16ShX,
			q25SeqHM2F16ShX: this.q25SeqHM2F16ShX,
		};
		return InklingRealBatchedPrefill.isEligible(host) ? host : null;
	}

	private runToken(tokenId: number, opts: InternalInklingStepOptions & { allowUnfedAbort: true }): Promise<InklingGpuStepResult | null>;
	private runToken(input: number | Float32Array<ArrayBuffer>, opts: InternalInklingStepOptions): Promise<InklingGpuStepResult>;
	private runToken(input: number | Float32Array<ArrayBuffer>, opts: InternalInklingStepOptions, skipHead: true): Promise<null>;
	private runToken(tokenId: number, opts: InternalInklingStepOptions, skipHead: false, feedback: true): Promise<InklingGpuStepResult>;
	private runToken(
		input: number | Float32Array<ArrayBuffer>,
		opts: InternalInklingStepOptions,
		skipHead: boolean,
		feedback: boolean,
		resume: GateResume,
	): Promise<InklingGpuStepResult | null>;
	private runToken(
		tokenId: number,
		opts: InternalInklingStepOptions,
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
		input: number | Float32Array<ArrayBuffer>,
		opts: InternalInklingStepOptions & { allowUnfedAbort?: true },
		skipHead = false,
		feedback = false,
		resume: GateResume | null = null,
		pipelinedGate: GatedPipelineAttempt | null = null,
	): Promise<InklingGpuStepResult | null> {
		this.assertAlive();
		if (feedback && this.embedsFromCpu) throw new Error("CPU embedding requires a CPU token ID; GPU feedback is unavailable");
		const cfg = this.config;
		const H = cfg.hiddenSize;
		const totalV = logicalVisits(cfg);
		const gpuTapOutputs = opts.gpuTapOutputs;
		const needFinalGpuTap = gpuTapOutputs !== undefined && gpuTapOutputs.has(totalV);
		const nQ = cfg.numAttentionHeads * cfg.headDim;
		const nKV = cfg.numKeyValueHeads * cfg.headDim;
		const nR = cfg.numAttentionHeads * cfg.dRel;
		const E = cfg.nRoutedExperts;
		const I = cfg.intermediateSize;
		const topK = cfg.numExpertsPerTok;
		const numLoop = cfg.loopEnd - cfg.loopStart;
		const R = cfg.gateRank;

		const embedding = typeof input === "number" ? null : input;
		const tokenId = typeof input === "number" ? input : -1;
		if (!feedback && !embedding) this.assertToken(tokenId);
		this.assertCapacity(1);
		if (this.position + 1 > this.allocatedGlobalPositions) await this.ensureGlobalPositions(this.position + 1);
		if (resume || embedding) opts.signal?.throwIfAborted();
		if (this.pagedCpuEmbed && !resume && !feedback && !embedding) {
			if (this.pagedCpuEmbed.hasRow(tokenId)) {
				this.pagedCpuEmbed.recordSyncHits(1);
			} else {
				try {
					await this.pagedCpuEmbed.ensureRows([tokenId], opts.signal);
					opts.signal?.throwIfAborted();
				} catch (error) {
					// Only this row read precedes all model writes. A later stop can leave partial KV even at the same position.
					if (opts.allowUnfedAbort && opts.signal?.aborted && Object.is(error, opts.signal.reason)) return null;
					throw error;
				}
			}
		}
		const pos = this.position;
		const seqLen = pos + 1;

		const attemptStart = performance.now();
		const wallStart = resume?.wallStart ?? attemptStart;

		// 1. Update dynamic per-step uniform buffers ONCE before command encoding (zero hazards!)
		// With feedback, only hiddenSize matters here; the token id is copied from argmaxTokenBuf on the GPU below.
		if (!embedding) this.device.queue.writeBuffer(this.embedParamsBuf, 0, bf16EmbedParams(feedback ? 0 : tokenId, H));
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
			const attnStep = {
				seqLen,
				window: isSliding ? cfg.slidingWindowSize : 0,
				ring,
				relExtent: isSliding ? cfg.slidingWindowSize : cfg.relExtent,
				useSink: true,
				useGate: true,
			};
			const longScan = !isSliding && seqLen >= KV35_LONG_SCAN_MIN_POSITIONS ? this.kv35LongScan : null;
			if (longScan) {
				const { params } = kv35MultiAttnParams([attnStep], {
					kvHeads: cfg.numKeyValueHeads,
					numHeads: cfg.numAttentionHeads,
					qStride: cfg.numAttentionHeads * cfg.headDim,
					rStride: cfg.numAttentionHeads * cfg.dRel,
					outStride: cfg.numAttentionHeads * cfg.headDim,
					gateStride: cfg.numAttentionHeads * cfg.headDim,
					chunkFor: kv35SharedChunk,
				});
				this.device.queue.writeBuffer(longScan.params, 0, params);
			} else {
				this.device.queue.writeBuffer(uniforms.attn, 0, inklingAttentionParams(attnStep, cfg.numKeyValueHeads, CHUNK));
			}
		}

		const dynamicExperts = this.hasColdProgressiveExperts || this.hasBoundedExperts;
		// Track 6e/6v: gate capped layers on the GPU (streaming experts and K=1 trellis direct tiles; Q3/Q25 kstep still use GPU-written indirects).
		const gateFrom = this.boundedIndirectGate && this.hasBoundedExperts && !this.hasColdProgressiveExperts && (this.q3Kernel === "stream" || this.moeFormat === "trellis")
			? this.boundedGateStartVisit : -1;
		let gate = pipelinedGate?.gate ?? (resume || gateFrom === 0 ? this.ensureExpertGate() : null);
		// Walk the schedule to rebuild block indices, but only encode from the halted visit's experts onward.
		let resumeSkipping = gate !== null && resume !== null;
		let gateBegun = false;
		let gatedPass: GPUComputePassEncoder | null = null;
		let indirectDispatches = 0;
		// Optional GPU timestamp query & per-token staging readbacks (freed in finally on every exit path).
		let tsQuerySet: GPUQuerySet | null = null;
		let tsResolveBuf: GPUBuffer | null = null;
		let tsReadBuf: GPUBuffer | null = null;
		let tokRead: GPUBuffer | null = null;
		let earlyTapRead: GPUBuffer | null = null;
		const onFinalTap = !skipHead && !pipelinedGate ? opts.onFinalTap : undefined;
		if (onFinalTap !== undefined && typeof onFinalTap !== "function") {
			throw new TypeError("onFinalTap must be a function");
		}
		const willUseHeadPreview = !dynamicExperts && !gate && !opts.readLogits && Boolean(this.headPreview?.ready(sampled !== null));
		const maySplitFinalTap = onFinalTap !== undefined && !willUseHeadPreview;
		// Detailed results share a mapping. Numeric keys identify the original tap visits.
		type OutputField = { key: "token" | "logits" | "finalTap" | number; offset: number; bytes: number };
		const outputReads = new Map<GPUBuffer, OutputField[]>();
		const profileStages = !skipHead && !dynamicExperts && this.hasTimestampQuery && opts.profileStages === true;
		const chunks = Math.floor(this.serialSubmitChunks);
		const splitEvery = !skipHead && !feedback && !profileStages && !dynamicExperts && chunks > 1 ? Math.ceil(this.schedule.length / Math.min(chunks, this.schedule.length)) : 0;
		const splitPassTimestamps = Boolean(splitEvery) || maySplitFinalTap;
		let submits = 1;
		const stageOrder: InklingGpuStage[] = [];
		// At most eight profiled compute passes per visit, plus embedding and up to two output passes when splitting final tap.
		const queryCount = profileStages ? 2 * (this.schedule.length * 8 + (maySplitFinalTap ? 3 : 2)) : 2;
		if (profileStages && queryCount > 4096) throw new RangeError("Too many stages for WebGPU timestamp queries");
		try {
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

		let enc = this.device.createCommandEncoder({ label: "real_decode" });
		if (feedback) enc.copyBufferToBuffer(this.argmaxTokenBuf, 0, this.embedParamsBuf, 0, 4);
		const q4e = embedding ? null : this.q4Embed;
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
		/** Returns the picks whose experts still have to run, or null for all of them. */
		const flushAndEnsureLayerExperts = async (layerIdx: number, earlyLw?: GpuLayerResources): Promise<number[] | null> => {
			const useBounded = this.boundedExperts?.needsResolution(layerIdx) ?? false;
			const useProgressive = !useBounded && (this.progressiveExperts?.hasColdExperts(layerIdx) ?? false);
			if (!useBounded && !useProgressive) return null;
			endSharedPass();
			const readBuf = this.routerIdsReadBuf!;
			const rbStart = useBounded ? performance.now() : 0;
			enc.copyBufferToBuffer(this.routerIdsBuf, 0, readBuf, 0, topK * 4);
			this.device.queue.submit([enc.finish()]);
			submits++;
			const picksRead = readMappedU32(readBuf, topK, opts.signal);
			const early = useBounded && earlyLw ? this.ensureEarlyExperts() : null;
			if (early) {
				// A submission of its own, so the picks still arrive as soon as the router is done.
				const earlyEnc = this.device.createCommandEncoder({ label: "real_decode_early_experts" });
				const pass = earlyEnc.beginComputePass();
				pass.setPipeline(early.pipe);
				pass.setBindGroup(0, this.bg(early.pipe, [[0, early.currentRow(layerIdx)], [1, this.routerIdsBuf]]));
				pass.dispatchWorkgroups(1);
				dispatches++;
				encodeExperts(pass, earlyLw!);
				pass.end();
				this.device.queue.submit([earlyEnc.finish()]);
				submits++;
			}
			const picked = await picksRead;
			let redo: number[] | null = null;
			let mapped: Uint32Array<ArrayBuffer> | null = null;
			if (useBounded) {
				this.boundedExperts!.recordReadback(performance.now() - rbStart);
				if (early) redo = early.notRun(layerIdx, picked);
				mapped = (await this.boundedExperts!.ensureAndMapDecode(layerIdx, picked, { signal: opts.signal })) as Uint32Array<ArrayBuffer>;
				opts.signal?.throwIfAborted();
			} else {
				await this.progressiveExperts!.ensureExperts(layerIdx, picked, { signal: opts.signal });
				opts.signal?.throwIfAborted();
			}
			enc = this.device.createCommandEncoder({ label: "real_decode" });
			if (redo && redo.length * 2 <= topK) {
				for (const i of redo) {
					this.device.queue.writeBuffer(early!.redoSlots, i * REDO_STRIDE, mapped!, i, 1);
					enc.copyBufferToBuffer(this.routerWtsBuf, i * 4, early!.redoWeights, i * REDO_STRIDE, 4);
				}
				return redo;
			}
			if (mapped) this.device.queue.writeBuffer(this.routerIdsBuf, 0, mapped);
			return null;
		};
		// A direct prefix can evict experts used again in the loop. Sync the slot map after those
		// uploads and encode the initializer in the submission that consumes its indirect bounds.
		const beginGate = (pass: GPUComputePassEncoder, g: BoundedIndirectGate) => {
			if (!gateBegun) {
				this.syncDirtyGateSlots(this.expertGate!, this.boundedExperts!);
				if (pipelinedGate?.chainFrom) g.beginChainedSubmission(pass, pipelinedGate.chainFrom);
				else g.beginSubmission(pass);
				gateBegun = true;
				dispatches++;
			}
			gatedPass = wrapGated(pass, g);
		};
		const needsExpertReadback = (v: number, layerIdx: number): boolean => {
			if (resumeSkipping) {
				// The CPU already loaded this visit's experts and wrote their slots into routerIdsBuf.
				if (v === resume!.visit) resumeSkipping = false;
				return false;
			}
			if (!needsLayerResolution(layerIdx)) return false;
			if (!gate) {
				if (gateFrom <= 0 || v < gateFrom) return true;
				gate = this.ensureExpertGate();
				if (!gate) return true;
				beginGate(sharedPass!, gate); // the router just ran in this pass
			}
			dispatchCompute(() => {}); // opens the shared pass if this visit has none yet
			gate.encodeExpertGate(sharedPass!, v, layerIdx);
			dispatches++;
			return false;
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
			enc = this.device.createCommandEncoder({ label: "real_decode" });
		};
		const dispatchCompute = (
			fn: (pass: GPUComputePassEncoder, nextStage: (stage: InklingGpuStage) => GPUComputePassEncoder) => void,
			tsStart = false,
			tsEnd = false,
		) => {
			if (resumeSkipping) return;
			if (!profileStages) {
				if (!sharedPass) {
					const desc: GPUComputePassDescriptor = {};
					if (tsQuerySet && !tokenTimed) {
						// A split token begins in its first pass and ends in its last (each later pass rewrites index 1).
						desc.timestampWrites = splitPassTimestamps
							? { querySet: tsQuerySet, beginningOfPassWriteIndex: 0 }
							: { querySet: tsQuerySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
						tokenTimed = true;
					} else if (tsQuerySet && splitPassTimestamps) {
						desc.timestampWrites = { querySet: tsQuerySet, endOfPassWriteIndex: 1 };
					}
					passes++;
					sharedPass = enc.beginComputePass(desc);
					if (gate) beginGate(sharedPass, gate);
				}
				const pass = gatedPass ?? sharedPass;
				const ablate = this.debugAblateStages;
				if (ablate && ablate.size > 0) {
					const gated = gateDispatches(pass, () => ablate.has(stage));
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
		if (!resume) {
			if (embedding) this.device.queue.writeBuffer(this.xTmpBuf, 0, embedding);
			else this.cpuEmbedUploader?.uploadAndEncode([tokenId], this.xTmpBuf);
		}
		dispatchCompute((pass) => {
			if (q4e) {
				pass.setPipeline(q4e.pipe);
				pass.setBindGroup(0, this.bg(q4e.pipe, [[0, q4e.params], [1, q4e.ids], [2, q4e.table.lo4], [3, q4e.table.meta], [4, this.xTmpBuf]]));
				pass.dispatchWorkgroups(...q4EmbedGatherWorkgroups(H, 1));
				dispatches++;
			}
			if (this.embedWeight && !embedding) {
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
		// Uncached bind group so caller-owned tap buffers are never retained in `this.bindGroupCache`,
		// and bound to `[0, H * 4)` so multi-row caller buffers stay within `maxStorageBufferBindingSize`.
		const copyHToCallerTap = (src: GPUBuffer, dst: GPUBuffer) => {
			if (resumeSkipping) return;
			const encode = (pass: GPUComputePassEncoder) => {
				pass.setPipeline(this.copyFillPipe);
				pass.setBindGroup(
					0,
					this.device.createBindGroup({
						layout: this.copyFillPipe.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: this.getCopyFillUniform(H * 4, 0, 0, false) } },
							{ binding: 1, resource: { buffer: src } },
							{ binding: 2, resource: { buffer: dst, offset: 0, size: H * 4 } },
						],
					}),
				);
				pass.dispatchWorkgroups(Math.ceil((H * 4) / 16 / 64));
				dispatches++;
			};
			if (profileStages) {
				passes++;
				const pass = enc.beginComputePass();
				encode(pass);
				pass.end();
				return;
			}
			dispatchCompute(encode);
		};

		/** Run the experts of all picks, or only of `redo` (streaming Q3/Q25 kernels). The next step adds up all 8 outputs. */
		const encodeExperts = (pass: GPUComputePassEncoder, lw: GpuLayerResources, redo: number[] | null = null) => {
			const q3 = this.q3Moe;
			if (q3) {
				// A redo is one small dispatch per pick, with only that pick's part of each buffer bound. i = -1 is all picks at once.
				const part = (buffer: GPUBuffer, i: number, bytes: number) => (i < 0 ? buffer : { buffer, offset: i * bytes, size: bytes });
				const slots = (i: number) => (i < 0 ? this.routerIdsBuf : part(this.earlyExpertRun!.redoSlots, i, REDO_STRIDE));
				const weights = (i: number) => (i < 0 ? this.routerWtsBuf : part(this.earlyExpertRun!.redoWeights, i, REDO_STRIDE));
				const stream = (kernel: { pipe: GPUComputePipeline; wgX: number; wgY: number }, entries: (i: number) => BindGroupEntry[]) => {
					pass.setPipeline(kernel.pipe);
					for (const i of redo ?? [-1]) {
						pass.setBindGroup(0, this.bg(kernel.pipe, entries(i)));
						pass.dispatchWorkgroups(kernel.wgX, i < 0 ? kernel.wgY : 1);
						dispatches++;
					}
				};
				const q25 = this.q25Moe;
				if (lw.expertFormat === "q25") {
					if (!q25 || !lw.q25W13 || !lw.q25W2) throw new Error("Missing Q25_G64 expert weights");
					const w13 = lw.q25W13;
					const w2 = lw.q25W2;
					stream(q25.gateUp, (i) => [
						[0, w13.packed], [1, w13.scales], [2, this.mlpInBuf], [3, part(this.moeActBuf, i, I * 4)], [4, q25.gateUp.params],
						[5, slots(i)],
					]);
					stream(q25.down, (i) => [
						[0, w2.packed], [1, w2.scales], [2, part(this.moeActBuf, i, I * 4)], [3, part(q3.pair, i, H * 4)], [4, q25.down.params],
						[5, slots(i)], [6, weights(i)],
					]);
				} else if (lw.expertFormat === "cptc") {
					const cptc = this.cptcMoe;
					if (!cptc || !lw.cptcW13 || !lw.cptcW2) throw new Error("Missing CPTC expert weights");
					if (cptc.usesPairLut && !this.cptcPairLutBuf) throw new Error("Missing CPTC pair LUT buffer");
					if (cptc.usesLut4096 && !this.cptcLut4096Buf) throw new Error("Missing CPTC LUT4096 buffer");
					const lutBuf = cptc.usesPairLut ? this.cptcPairLutBuf! : cptc.usesLut4096 ? this.cptcLut4096Buf! : null;
					const w13 = lw.cptcW13;
					const w2 = lw.cptcW2;
					stream(cptc.gateUp, (i) => {
						const entries: BindGroupEntry[] = [
							[0, w13.packed], [1, w13.scales], [2, this.mlpInBuf], [3, part(this.moeActBuf, i, I * 4)], [4, cptc.gateUp.params],
							[5, slots(i)],
						];
						if (lutBuf) entries.push([6, lutBuf]);
						return entries;
					});
					stream(cptc.down, (i) => {
						const entries: BindGroupEntry[] = [
							[0, w2.packed], [1, w2.scales], [2, part(this.moeActBuf, i, I * 4)], [3, part(q3.pair, i, H * 4)], [4, cptc.down.params],
							[5, slots(i)], [6, weights(i)],
						];
						if (lutBuf) entries.push([7, lutBuf]);
						return entries;
					});
				} else if (lw.expertFormat === "trellis") {
					const tm = this.trellisMoe;
					if (!tm || !lw.trellis || !this.trellisCodebookBuf) throw new Error("Missing trellis expert weights");
					const tr = lw.trellis;
					pass.setPipeline(tm.buildTiles);
					pass.setBindGroup(0, this.bg(tm.buildTiles, [
						[0, tm.planU], [1, this.routerIdsBuf], [2, tm.tiles],
					]));
					pass.dispatchWorkgroups(1);
					pass.setPipeline(tm.pipes.rotInGu);
					pass.setBindGroup(0, this.bg(tm.pipes.rotInGu, [
						[0, tm.rotInU], [1, this.mlpInBuf], [2, this.routerIdsBuf], [3, tr.meta], [4, tm.xRotGu],
					]));
					pass.dispatchWorkgroups(this.config.hiddenSize / 768, topK, 2);
					const guEntries: BindGroupEntry[] = [
						[0, tr.codes], [1, tr.pageTable], [2, tr.meta], [3, this.trellisCodebookBuf],
						[4, tm.xRotGu], [5, tm.zGu], [6, tm.guU], [7, tm.tiles],
					];
					pass.setPipeline(tm.pipes.matvecFastM2);
					pass.setBindGroup(0, this.bg(tm.pipes.matvecFastM2, guEntries));
					pass.dispatchWorkgroups(tm.wgXGu, topK);
					if (tr.hasRareGu ?? tr.hasRareFormats !== false) {
						pass.setPipeline(tm.pipes.matvecRareM2);
						pass.setBindGroup(0, this.bg(tm.pipes.matvecRareM2, guEntries));
						pass.dispatchWorkgroups(tm.wgXGu, topK);
						dispatches++;
					}
					pass.setPipeline(tm.pipes.swigluRotDn);
					pass.setBindGroup(0, this.bg(tm.pipes.swigluRotDn, [
						[0, tm.swiU], [1, tm.zGu], [2, this.routerIdsBuf], [3, tr.meta], [4, tm.xRotDn],
					]));
					pass.dispatchWorkgroups(this.config.intermediateSize / 384, topK);
					const dnEntries: BindGroupEntry[] = [
						[0, tr.codes], [1, tr.pageTable], [2, tr.meta], [3, this.trellisCodebookBuf],
						[4, tm.xRotDn], [5, tm.zDn], [6, tm.dnU], [7, tm.tiles],
					];
					pass.setPipeline(tm.pipes.matvecFastM2);
					pass.setBindGroup(0, this.bg(tm.pipes.matvecFastM2, dnEntries));
					pass.dispatchWorkgroups(tm.wgXDn, topK);
					if (tr.hasRareDn ?? tr.hasRareFormats !== false) {
						pass.setPipeline(tm.pipes.matvecRareM2);
						pass.setBindGroup(0, this.bg(tm.pipes.matvecRareM2, dnEntries));
						pass.dispatchWorkgroups(tm.wgXDn, topK);
						dispatches++;
					}
					pass.setPipeline(tm.pipes.rotOutDn);
					pass.setBindGroup(0, this.bg(tm.pipes.rotOutDn, [
						[0, tm.rotOutU], [1, tm.zDn], [2, this.routerIdsBuf], [3, this.routerWtsBuf], [4, tr.meta], [5, q3.pair],
					]));
					pass.dispatchWorkgroups(this.config.hiddenSize / 768, topK);
					dispatches += 6;
				} else if (!lw.q3W13 || !lw.q3W2) {
					throw new Error("Missing Q3_G64 expert weights");
				} else if (q3.kernel === "stream") {
					if (!q3.gateUp || !q3.down) throw new Error("Missing Q3_G64 expert pipelines");
					const w13 = lw.q3W13;
					const w2 = lw.q3W2;
					stream(q3.gateUp, (i) => [
						[0, w13.lo], [1, w13.hi], [2, w13.scales], [3, this.mlpInBuf], [4, part(this.moeActBuf, i, I * 4)], [5, q3.gateUp!.params],
						[6, slots(i)],
					]);
					stream(q3.down, (i) => [
						[0, w2.lo], [1, w2.hi], [2, w2.scales], [3, part(this.moeActBuf, i, I * 4)], [4, part(q3.pair, i, H * 4)], [5, q3.down!.params],
						[6, slots(i)], [7, weights(i)],
					]);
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
				const gpuTapBuf = gpuTapOutputs?.get(step.visit);
				if (gpuTapBuf) copyHToCallerTap(this.xCurBuf, gpuTapBuf);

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
				const { prep: prepCall, sdpa } = this.attentionEncodersFor(step, vc, lw);
				const attnCall = (pass: GPUComputePassEncoder) => sdpa(pass, seqLen);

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
				let redo: number[] | null = null;
				if (needsExpertReadback(v, step.layerIdx)) {
					redo = await flushAndEnsureLayerExperts(step.layerIdx, lw);
					opts.signal?.throwIfAborted();
				}
				stage = "experts";
				const nextStep = this.schedule[v + 1];
				const nextIsPassTransition = nextStep !== undefined && nextStep.passIdx > prevPassIdx;
				dispatchCompute((pass, nextStage) => {
					if (!redo || redo.length > 0) encodeExperts(pass, lw, redo);

					pass = nextStage("mlpConvolution");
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

						pass = nextStage("attentionInput");
						const nextLw = this.layers[nextStep.layerIdx]!;
						const nextIsMsgPass = nextStep.loopOffset >= 0;
						const nextQ = nextLw.isSliding ? 1 : 3;
						const resetTailU = this.getFusedTailUniform(numPreBlocks, nextQ, !nextIsMsgPass, false, true);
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
					} else if (skipHead && !needFinalGpuTap) {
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
				// Loop transitions still advance the CPU schedule when a resume skips this pass.
				if (nextIsPassTransition) {
					numBlocks = numPreBlocks;
					prevPassIdx = nextStep.passIdx;
				}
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
			const gpuTapBuf = gpuTapOutputs?.get(step.visit);
			if (gpuTapBuf) copyHToCallerTap(this.xCurBuf, gpuTapBuf);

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
			const { prep: prepCall, sdpa } = this.attentionEncodersFor(step, vc, lw);
			const attnCall = (pass: GPUComputePassEncoder) => sdpa(pass, seqLen);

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
			if (needsExpertReadback(v, step.layerIdx)) {
				await flushAndEnsureLayerExperts(step.layerIdx);
				opts.signal?.throwIfAborted();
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

		// Earlier prompt tokens only need to populate KV and short-conv state (plus final hidden tap when requested).
		if (skipHead) {
			if (needFinalGpuTap) {
				if (!runFusedVisit) {
					copyH(this.xCurBuf, 0, this.blocksPoolBuf, numBlocks * H * 4);
					const finalArU = this.getAttnResUniform(numBlocks + 1, 1, true);
					dispatchCompute((pass) => {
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
					});
				}
				copyHToCallerTap(this.finalHiddenBuf, gpuTapOutputs!.get(totalV)!);
			}
			endSharedPass();
			finishTokenStats();
			const finished = enc.finish();
			this.lastEncodeMs = performance.now() - attemptStart;
			this.device.queue.submit([finished]);
			if (gate) {
				const settled = await this.settleExpertGate(gate, opts.signal);
				if (settled.missVisit >= 0) return this.runToken(input, opts, true, false, { visit: settled.missVisit, wallStart });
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
		const useHeadPreview = !gate && !opts.readLogits && Boolean(this.headPreview?.ready(sampled !== null));
		const splitFinalTap = onFinalTap !== undefined && !gate && !pipelinedGate && !useHeadPreview;
		const usage = GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ;

		if (splitFinalTap) {
			if (finalArU) {
				dispatchCompute((pass) => {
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
				});
			}
			endSharedPass();
			earlyTapRead = this.device.createBuffer({ size: H * 4, usage });
			enc.copyBufferToBuffer(this.finalHiddenBuf, 0, earlyTapRead, 0, H * 4);
			this.device.queue.submit([enc.finish()]);
			submits++;
			enc = this.device.createCommandEncoder({ label: "real_decode_output" });
		}

		dispatchCompute(
			(pass) => {
				if (finalArU && !splitFinalTap) {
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

				// The preview's second step is an indirect dispatch of its own, which gated tokens cannot skip.
				if (useHeadPreview) {
					this.headPreview!.encode(pass, sampled !== null);
					dispatches += InklingHeadPreview.DISPATCHES;
					return;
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

		if (opts.captureTaps && this.tapScratchBufs.has(totalV) && !splitFinalTap) {
			copyH(this.finalHiddenBuf, 0, this.tapScratchBufs.get(totalV)!, 0);
		}
		if (needFinalGpuTap) {
			copyHToCallerTap(this.finalHiddenBuf, gpuTapOutputs!.get(totalV)!);
		}

		endSharedPass();
		// The expert gate already returns the token. Preserve the 4-byte ungated decode path.
		const logitsBytes = opts.readLogits ? cfg.unpaddedVocabSize * 4 : 0;
		const stagedTaps: Array<[number, GPUBuffer]> = [];
		if (opts.captureTaps) {
			for (const [visit, buf] of this.tapScratchBufs) {
				if (splitFinalTap && visit === totalV) continue;
				stagedTaps.push([visit, buf]);
			}
		}
		const needFallbackFinalTap =
			onFinalTap !== undefined && !splitFinalTap && (!opts.captureTaps || !this.tapScratchBufs.has(totalV));
		const tapCount = stagedTaps.length + (needFallbackFinalTap ? 1 : 0);
		if (logitsBytes || tapCount) {
			const total = (gate ? 0 : 4) + logitsBytes + tapCount * H * 4;
			// A custom model can fit its fields individually but exceed the limit in aggregate.
			const together = total <= this.device.limits.maxBufferSize;
			const previous = resume?.staged?.keys();
			let dst: GPUBuffer | undefined, offset = 0;
			const stageOutput = (key: OutputField["key"], src: GPUBuffer, bytes: number) => {
				if (!dst || !together) {
					const size = together ? total : bytes;
					const prior = previous?.next().value;
					dst = prior?.size === size ? prior : this.device.createBuffer({ size, usage });
					outputReads.set(dst, []);
					offset = 0;
				}
				outputReads.get(dst)!.push({ key, offset, bytes });
				enc.copyBufferToBuffer(src, 0, dst, offset, bytes);
				offset += bytes;
			};
			if (!gate) stageOutput("token", this.argmaxTokenBuf, 4);
			if (logitsBytes) stageOutput("logits", this.logitsBuf, logitsBytes);
			for (const [visit, buf] of stagedTaps) stageOutput(visit, buf, H * 4);
			if (needFallbackFinalTap) stageOutput("finalTap", this.finalHiddenBuf, H * 4);
		} else if (!gate) {
			tokRead = this.device.createBuffer({ size: 4, usage });
			enc.copyBufferToBuffer(this.argmaxTokenBuf, 0, tokRead, 0, 4);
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

		// When splitting the final tap, start mapping both the body's early final-hidden buffer and the
		// head's output buffers immediately so the GPU vocabulary projection overlaps CPU callback work.
		const preStartedMaps = new Map<GPUBuffer, Promise<void>>();
		const startMapEarly = (buf: GPUBuffer | null) => {
			if (!buf) return;
			const p = awaitMapRead(buf, opts.signal);
			p.catch(() => {});
			preStartedMaps.set(buf, p);
		};
		const settlePreStartedMaps = async () => {
			if (preStartedMaps.size === 0) return;
			await Promise.allSettled(preStartedMaps.values());
			for (const buf of preStartedMaps.keys()) unmapBufferSafely(buf);
			preStartedMaps.clear();
		};
		const awaitBufferMap = (buf: GPUBuffer): Promise<void> => {
			const existing = preStartedMaps.get(buf);
			if (existing) {
				preStartedMaps.delete(buf);
				return existing;
			}
			return awaitMapRead(buf, opts.signal);
		};

		let earlyFinalTap: Float32Array | null = null;
		let callbackError: { has: boolean; error: unknown } = { has: false, error: undefined };
		if (earlyTapRead) {
			startMapEarly(earlyTapRead);
			startMapEarly(tokRead);
			startMapEarly(tsReadBuf);
			for (const st of outputReads.keys()) startMapEarly(st);
			try {
				await awaitBufferMap(earlyTapRead);
				try {
					earlyFinalTap = new Float32Array(earlyTapRead.getMappedRange().slice(0));
				} finally {
					unmapBufferSafely(earlyTapRead);
				}
				if (!opts.signal?.aborted) {
					try {
						onFinalTap!(earlyFinalTap.slice());
					} catch (err) {
						callbackError = { has: true, error: err };
					}
				}
			} catch (err) {
				await settlePreStartedMaps();
				await drainQueueOnError(this.device, opts.signal);
				throw err;
			}
			if (callbackError.has) {
				await settlePreStartedMaps();
				await drainQueueOnError(this.device, opts.signal);
				throw callbackError.error;
			}
		}

		let nextToken = -1;
		if (gate) {
			const settled = await this.settleExpertGate(gate, opts.signal);
			if (settled.missVisit >= 0) {
				// Status has settled. Reuse the unmapped outputs and await the retry before cleanup.
				return await this.runToken(input, opts, skipHead, feedback, { visit: settled.missVisit, wallStart, staged: outputReads });
			}
			this.position++;
			nextToken = settled.extraToken;
		} else if (tokRead) {
			await awaitBufferMap(tokRead);
			try {
				nextToken = new Uint32Array(tokRead.getMappedRange())[0]!;
			} finally {
				unmapBufferSafely(tokRead);
			}
		}

		let gpuMs: number | null = null;
		let stageGpuMs: InklingGpuStepResult["stageGpuMs"];
		if (tsReadBuf) {
			await awaitBufferMap(tsReadBuf);
			try {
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
			} finally {
				unmapBufferSafely(tsReadBuf);
			}
		}

		let logits: Float32Array | null = null;
		let fallbackFinalTap: Float32Array | null = null;
		const taps = new Map<number, Float32Array>();
		for (const [st, fields] of outputReads) {
			await awaitBufferMap(st);
			try {
				// Map at offset zero. Each returned array owns its bytes after unmapping.
				const data = st.getMappedRange();
				for (const { key, offset, bytes } of fields) {
					if (key === "token") nextToken = new Uint32Array(data, offset, 1)[0]!;
					else if (key === "finalTap") fallbackFinalTap = new Float32Array(data.slice(offset, offset + bytes));
					else {
						const values = new Float32Array(data.slice(offset, offset + bytes));
						if (key === "logits") logits = values;
						else taps.set(key, values);
					}
				}
			} finally {
				unmapBufferSafely(st);
			}
		}
		if (earlyFinalTap && opts.captureTaps && this.tapScratchBufs.has(totalV)) {
			taps.set(totalV, earlyFinalTap);
		}
		if (onFinalTap && !splitFinalTap && !opts.signal?.aborted) {
			const hidden = fallbackFinalTap ?? taps.get(totalV)?.slice() ?? null;
			if (hidden) onFinalTap(hidden);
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
			destroyResourceSafely(earlyTapRead);
			destroyResourceSafely(tokRead);
			for (const st of outputReads.keys()) {
				if (!resume?.staged?.has(st)) destroyResourceSafely(st);
			}
			destroyResourceSafely(tsReadBuf);
			destroyResourceSafely(tsResolveBuf);
			destroyResourceSafely(tsQuerySet);
		}
	}

	/** The early expert run for capped layers, created on first use; null when it is off or the expert kernels cannot redo one pick. */
	private ensureEarlyExperts(): EarlyExperts | null {
		if (!this.earlyExperts || this.q3Moe?.kernel !== "stream" || this.moeFormat === "trellis") return null;
		if (!this.earlyExpertRun) {
			const align = this.device.limits.minStorageBufferOffsetAlignment;
			if ([REDO_STRIDE, this.config.hiddenSize * 4, this.config.intermediateSize * 4].some((bytes) => bytes % align !== 0)) return null;
			this.earlyExpertRun = new EarlyExperts(this.device, this.boundedExperts!, this.config.numExpertsPerTok, (bytes) => this.makeStorageBytes(bytes));
		}
		return this.earlyExpertRun;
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
		signal?.throwIfAborted();
		// Only a halt is a mid-token sync, so readbackCount stays comparable with the readback path.
		bounded.recordReadback(performance.now() - waitStart);
		const mapped = await bounded.ensureAndMapDecode(status.missLayer, status.missExperts, { signal });
		signal?.throwIfAborted();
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
		runCleanupSafely(() => this.destroyAbort.abort(new DOMException("InklingRealEngine destroyed", "AbortError")));
		runCleanupSafely(() => this.voiceHistory?.retire());
		this.destroyVerifyCache();
		const preview = this.headPreview;
		this.headPreview = null;
		this.headPreviewTableOnlyBuf = null;
		this.sharedVerifyLogitsBuf = null;
		runCleanupSafely(() => preview?.destroy());
		const snapshots = this.stateSnapshots;
		this.stateSnapshots = null;
		runCleanupSafely(() => snapshots?.destroyAll());
		const prog = this.progressiveExperts;
		this.progressiveExperts = null;
		runCleanupSafely(() => prog?.stop());
		const bounded = this.boundedExperts;
		this.boundedExperts = null;
		runCleanupSafely(() => bounded?.stop());
		const gate2 = this.expertGate2;
		this.expertGate2 = null;
		runCleanupSafely(() => gate2?.destroy());
		const gate1 = this.expertGate;
		this.expertGate = null;
		this.gateSyncedVersions = null;
		runCleanupSafely(() => gate1?.destroy());
		const cpuUp = this.cpuEmbedUploader;
		this.cpuEmbedUploader = null;
		runCleanupSafely(() => cpuUp?.destroy());
		const paged = this.pagedCpuEmbed;
		this.pagedCpuEmbed = null;
		runCleanupSafely(() => paged?.destroy());
		const owned = this.ownedBuffers.splice(0, this.ownedBuffers.length);
		for (const b of owned) destroyResourceSafely(b);
		this.bindGroupCache.clear();
		this.attentionEncoders.clear();
		this.q3RequantUniforms.clear();
	}

	// ---- Internal Helpers ----

	private async runExclusive<T>(run: () => Promise<T>): Promise<T> {
		this.assertIdle();
		this.busy = true;
		const prog = this.progressiveExperts;
		const uploads = this.boundedExperts?.backgroundUploads;
		let paused = false;
		try {
			uploads?.pause();
			if (prog?.pauseGpuUploads) {
				prog.pauseGpuUploads();
				paused = true;
			} else if (prog) {
				prog.pauseBackground();
				paused = true;
			}
			if (this.q4EmbedReady) {
				await this.q4EmbedReady;
				this.assertAlive();
			}
			return await run();
		} finally {
			this.busy = false;
			uploads?.resume();
			if (paused && !this.destroyed && prog) {
				runCleanupSafely(() => {
					if (prog.resumeGpuUploads) prog.resumeGpuUploads();
					else prog.resumeBackground();
				});
			}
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
			for (const buffer of buffers) destroyResourceSafely(buffer);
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

	private nextAllocatedGlobalPositions(required: number): number {
		let next = this.allocatedGlobalPositions;
		const maxStep = this.boundedExperts ? KV_GROWTH_STEP_POSITIONS_BOUNDED : KV_GROWTH_STEP_POSITIONS;
		while (next < required) {
			const step = Math.min(next, maxStep, this.maxGlobalPositions - next);
			if (step <= 0) break;
			next += step;
		}
		return next;
	}

	/**
	 * Grow every global KV visit to hold `required` positions. Visits are resized one at a time (allocate, copy, wait,
	 * free the old pair), so growing needs one visit's new pair on top of the cache, not a second copy of all of it.
	 */
	private async ensureGlobalPositions(required: number): Promise<void> {
		this.assertAlive();
		if (!Number.isSafeInteger(required) || required < 0 || required > this.maxGlobalPositions) {
			throw new RangeError(`InklingRealEngine: required global positions (${required}) must be in 0..${this.maxGlobalPositions}`);
		}
		if (required <= this.allocatedGlobalPositions) return;
		if (this.voiceHistory) throw new RangeError("Finish the voice history pair before growing the KV cache");
		while (required > this.allocatedGlobalPositions) {
			this.assertAlive();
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
		const next = this.nextAllocatedGlobalPositions(required);
		const maxChunks = Math.max(1, Math.ceil(Math.max(this.config.slidingWindowSize, next) / CHUNK));
		const visits = this.schedule.filter((step) => !step.isSliding).map((step) => this.visitCaches[step.cacheIdx]!);
		const destroyScratch = (s: { m: GPUBuffer; l: GPUBuffer; o: GPUBuffer }) => {
			destroyResourceSafely(s.m);
			destroyResourceSafely(s.l);
			destroyResourceSafely(s.o);
		};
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
			this.destroyVerifyCache();
			this.attentionEncoders.clear();
			this.bindGroupCache.clear();
		}
		const retired = [this.attnScratch.m, this.attnScratch.l, this.attnScratch.o];
		for (let i = this.ownedBuffers.length - 1; i >= 0; i--) {
			if (retired.includes(this.ownedBuffers[i]!)) this.ownedBuffers.splice(i, 1);
		}
		this.attnScratch = scratch;
		this.ownedBuffers.push(scratch.m, scratch.l, scratch.o);
		this.allocatedGlobalPositions = next;
		for (const b of retired) destroyResourceSafely(b);
	}

	/** Replace one global visit's KV pair with a pair for `slots` positions, keeping the positions both sizes hold. */
	private async resizeVisitKv(vc: GpuVisitCacheResources, slots: number): Promise<void> {
		const destroyPair = (pair: [GPUBuffer, GPUBuffer]): void => {
			for (const buffer of pair) destroyResourceSafely(buffer);
		};
		const pair = await this.inGpuErrorScopes(() => {
			const made = this.makeKvBuffers(slots);
			try {
				const enc = this.device.createCommandEncoder({ label: "real_kv_resize" });
				enc.copyBufferToBuffer(vc.slotA, 0, made[0], 0, Math.min(vc.slotA.size, made[0].size));
				enc.copyBufferToBuffer(vc.slotB, 0, made[1], 0, Math.min(vc.slotB.size, made[1].size));
				this.device.queue.submit([enc.finish()]);
				return made;
			} catch (error) {
				destroyPair(made);
				throw error;
			}
		}, destroyPair);
		const oldA = vc.slotA;
		const oldB = vc.slotB;
		for (const [old, fresh] of [[oldA, pair[0]], [oldB, pair[1]]] as const) {
			const at = this.ownedBuffers.indexOf(old);
			if (at >= 0) this.ownedBuffers[at] = fresh;
			else this.ownedBuffers.push(fresh);
		}
		vc.slotA = pair[0];
		vc.slotB = pair[1];
		vc.slots = slots;
		this.destroyVerifyCache();
		this.attentionEncoders.clear();
		this.bindGroupCache.clear();
		destroyResourceSafely(oldA);
		destroyResourceSafely(oldB);
	}

	/** Run `build` inside out-of-memory and validation scopes and wait for the GPU; on any error, `undo` what it made. */
	private async inGpuErrorScopes<T>(build: () => T, undo: (made: T) => void): Promise<T> {
		let pushedScopes = 0;
		let made: T | undefined;
		let failure: unknown;
		try {
			this.device.pushErrorScope("validation");
			pushedScopes++;
			this.device.pushErrorScope("out-of-memory");
			pushedScopes++;
			made = build();
		} catch (error) {
			failure = error;
		}
		const pops: Promise<GPUError | null>[] = [];
		for (let i = 0; i < pushedScopes; i++) {
			try {
				pops.push(Promise.resolve(this.device.popErrorScope()));
			} catch (error) {
				pops.push(Promise.reject(error));
			}
		}
		let workDone: Promise<void>;
		if (pushedScopes === 2) {
			try {
				workDone = Promise.resolve(this.device.queue.onSubmittedWorkDone());
			} catch (error) {
				workDone = Promise.reject(error);
			}
		} else {
			workDone = Promise.resolve();
		}
		const settled = await Promise.allSettled([...pops, workDone]);
		for (let i = 0; i < pops.length; i++) {
			const res = settled[i]!;
			if (res.status === "rejected") {
				failure ??= res.reason;
			} else if (res.value) {
				failure ??= res.value;
			}
		}
		const wdResult = settled[pops.length]!;
		if (wdResult.status === "rejected") {
			failure ??= wdResult.reason;
		}
		if (failure === undefined) {
			try {
				this.assertAlive();
			} catch (error) {
				failure = error;
			}
		}
		if (failure !== undefined) {
			if (made !== undefined) runCleanupSafely(() => undo(made!));
			throw failure;
		}
		return made!;
	}

	private assertCapacity(count: number): void {
		if (this.voiceHistory && count > this.allocatedGlobalPositions - this.position) {
			throw new RangeError("Request exceeds reserved voice history capacity");
		}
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
	/** Run capped experts while their picks are read back (see `InklingRealEngineOptions.earlyExperts`); safe to flip between tokens. */
	earlyExperts = true;
	private earlyExpertRun: EarlyExperts | null = null;
	private gateStartVisit = 0;
	/** See `InklingRealEngineOptions.boundedGateStartVisit`. Change only between tokens. */
	get boundedGateStartVisit(): number { return this.gateStartVisit; }
	set boundedGateStartVisit(visit: number) {
		if (!Number.isInteger(visit) || visit < 0 || visit >= this.schedule.length) {
			throw new RangeError(`boundedGateStartVisit must be an integer in [0, ${this.schedule.length})`);
		}
		this.gateStartVisit = visit;
	}
	/** Indirect dispatches the gate issued for the most recent token, across resumes (Dawn validates each one). */
	lastTokenIndirectDispatches = 0;
	private expertGate: BoundedIndirectGate | null = null;
	private expertGate2: BoundedIndirectGate | null = null;
	private gateSyncedVersions: Int32Array | null = null;
	private readonly bindGroupCache = new Map<GPUComputePipeline, PipelineBindGroupCache>();
	private readonly bufferIds = new WeakMap<GPUBuffer, number>();
	private nextBufferId = 1;
	private static readonly MAX_CACHED_GROUPS_PER_PIPELINE = 8192;

	/** Number of cached bind groups (for leak checks: must stop growing after the first token at a given shape). */
	get bindGroupCacheSize(): number {
		let n = 0;
		for (const m of this.bindGroupCache.values()) n += m.byKey.size;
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
		const scan = this.kv35Pipes
			? inklingAttentionKv35Encoder(this.device, this.kv35Pipes, attnBindings, cfg.numKeyValueHeads)
			: inklingAttentionEncoder(this.device, this.attnPipes!, attnBindings, cfg.numKeyValueHeads);
		const longScan = this.kv35LongScan && !step.isSliding
			? inklingAttentionKv35Encoder(this.device, this.kv35LongScan.pipes, { ...attnBindings, params: this.kv35LongScan.params }, cfg.numKeyValueHeads)
			: null;
		const window = step.isSliding ? cfg.slidingWindowSize : 0;
		encoders = {
			prep: this.kv35Pipes
				? inklingPrepKv35Call(this.device, this.kv35Pipes, prepBindings, cfg.numAttentionHeads, cfg.numKeyValueHeads)
				: inklingPrepCall(this.device, this.attnPipes!, prepBindings, cfg.numAttentionHeads, cfg.numKeyValueHeads),
			sdpa: (pass, seqLen) =>
				longScan && seqLen >= KV35_LONG_SCAN_MIN_POSITIONS
					? longScan(pass, Math.ceil(seqLen / kv35SharedChunk(seqLen)))
					: scan(pass, inklingAttentionSpan({ seqLen, window, ring: window }, CHUNK).chunks),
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

	private sameBindGroupSignature(signature: readonly number[], entries: BindGroupEntry[]): boolean {
		if (signature.length !== entries.length * 4) return false;
		for (let i = 0; i < entries.length; i++) {
			const [binding, res] = entries[i]!;
			const buffer = "buffer" in res ? res.buffer : res;
			const offset = "buffer" in res ? res.offset : -1;
			const size = "buffer" in res ? res.size : -1;
			const j = i * 4;
			if (signature[j] !== binding || signature[j + 1] !== this.bufferId(buffer) || signature[j + 2] !== offset || signature[j + 3] !== size) return false;
		}
		return true;
	}

	private bg(pipeline: GPUComputePipeline, entries: BindGroupEntry[]): GPUBindGroup {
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
			byPipeline = { byKey: new Map(), sequence: [], cursor: 0 };
			this.bindGroupCache.set(pipeline, byPipeline);
		}
		const next = byPipeline.sequence[byPipeline.cursor];
		if (next && this.sameBindGroupSignature(next.signature, entries)) {
			byPipeline.cursor = (byPipeline.cursor + 1) % byPipeline.sequence.length;
			return next.group;
		}
		let key = "";
		for (const [binding, res] of entries) {
			key += "buffer" in res
				? `${binding}:${this.bufferId(res.buffer)}:${res.offset}:${res.size};`
				: `${binding}:${this.bufferId(res)};`;
		}
		const existing = byPipeline.byKey.get(key);
		if (existing) {
			byPipeline.cursor = (existing.index + 1) % byPipeline.sequence.length;
			return existing.group;
		}
		// Bounded: a binding that varied every token would otherwise grow the cache without limit.
		if (byPipeline.byKey.size >= InklingRealEngine.MAX_CACHED_GROUPS_PER_PIPELINE) {
			byPipeline.byKey.clear();
			byPipeline.sequence.length = 0;
			byPipeline.cursor = 0;
		}
		const signature: number[] = [];
		for (const [binding, res] of entries) {
			signature.push(binding, this.bufferId("buffer" in res ? res.buffer : res), "buffer" in res ? res.offset : -1, "buffer" in res ? res.size : -1);
		}
		const cached = { signature, group: create(), index: byPipeline.sequence.length };
		byPipeline.byKey.set(key, cached);
		byPipeline.sequence.push(cached);
		return cached.group;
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
