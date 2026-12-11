// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// End-to-End 48-Visit Batched T-Token Prompt Prefill Engine for Published Inkling 2 Mini.
//
// Composes landed `inkling-prefill.ts` (2D tiled BF16 GEMM, banded/sink/gated FlashAttention-2,
// batched static & dynamic 4-tap short-convs) + landed `nvfp4-prefill-moe.ts` (TILE_M=16 2D-tiled
// native NVFP4/MXFP8 MoE, with pluggable `PrefillMoeBackend` also supporting `nvfp4-grouped-moe.ts`
// TILE_M=4) + 12 batched T-token Inkling prefill ops (`embedNorm`, `rmsNorm`, `normCopy`,
// pre-normalized `AttnRes` Q=1/3/48, 2D `MessageGate+RMSNorm`, per-position global log-scaled
// `QRPrep`, packed-f16 `KVScatter`, batched `SigmoidBiasRouter`, `residualAdd`, `copy`, and
// last-token `unembed+softcap+argmax`). All 48 visits execute in ONE unsplit compute pass/chunk.
//
// Reads raw published `.safetensors` bytes directly with zero offline weight conversion,
// allocates `slidingRing = slidingWindowSize + maxChunkTokens` KV slots so batched `kvScatter`
// never aliases live sliding-window keys across chunks, auto-chunks prompts to `<= maxChunkTokens`,
// and preserves exact KV + 3-slot sconv state across chunked multi-turn prefills.

import {
	decodeBf16ToF32,
	extractInklingMessageQueries,
	parseInklingQuantConfig,
	parseSafetensorsBuffer,
} from "../loader/safetensors.ts";
import { RMS_NORM_EPS } from "../webgpu/bf16-dense.ts";
import {
	GEMM_BM,
	GEMM_BN,
	HEAD_DIM,
	PREFILL_BQ,
	SCONV_TILE_T,
	bf16GemmParams,
	createInklingPrefillPipelines,
	prefillAttentionParams,
	prefillSconvParams,
	transposeRelProj,
	type InklingPrefillPipelines,
} from "../webgpu/inkling-prefill.ts";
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
import type { FpFormat } from "../webgpu/nvfp4-kernels.ts";
import {
	PREFILL_EXPERT_TILE_BYTES,
	createPrefillMoePipelines,
	maxPrefillTiles,
	prefillDownWorkgroupsX,
	prefillGateUpWorkgroupsX,
	prefillMoeDims,
	prefillPlanUniform,
} from "../webgpu/nvfp4-prefill-moe.ts";
import { nvfp4ExpertScales } from "../webgpu/fp-formats.ts";
import {
	buildVisitSchedule,
	isLoopLayer,
	isSlidingLayer,
	logicalVisits,
	parseInklingRealConfig,
	validateInklingSafetensorsHeader,
	type InklingRealConfig,
	type VisitStepSpec,
} from "./inkling-real-types.ts";

const ALIGN_256 = 256;
const align256 = (bytes: number) => Math.max(ALIGN_256, Math.ceil(bytes / ALIGN_256) * ALIGN_256);
const align16 = (bytes: number) => Math.max(16, Math.ceil(bytes / 16) * 16);

// ------------------------------------------------------------------ 1. Batched T-Token Inkling Prefill Glue WGSL

const BF16_HELPERS_WGSL = /* wgsl */ `
fn read_bf16(buf: ptr<storage, array<u32>, read>, elemIdx: u32) -> f32 {
	let w = (*buf)[elemIdx >> 1u];
	return select(bitcast<f32>(w << 16u), bitcast<f32>(w & 0xffff0000u), (elemIdx & 1u) != 0u);
}
fn round_bf16_f32(x: f32) -> f32 {
	let u = bitcast<u32>(x);
	if ((u & 0x7f800000u) == 0x7f800000u) { return x; }
	let lsb = (u >> 16u) & 1u;
	return bitcast<f32>((u + 0x7fffu + lsb) & 0xffff0000u);
}
`;

/** Batched T-token BF16 embedding gather + weighted RMSNorm. Dispatched (1, T, 1). Storage: 4. */
export const PREFILL_EMBED_NORM_WGSL = /* wgsl */ `
struct EmbedParams { T: u32, H: u32, eps: f32, _p: u32 }
@group(0) @binding(0) var<uniform> d: EmbedParams;
@group(0) @binding(1) var<storage, read> TokenIds: array<u32>;
@group(0) @binding(2) var<storage, read> EmbedW: array<u32>;
@group(0) @binding(3) var<storage, read> NormW: array<f32>;
@group(0) @binding(4) var<storage, read_write> Out: array<f32>;

var<workgroup> shSum: array<f32, 64>;

${BF16_HELPERS_WGSL}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let t = wg.y;
	if (t >= d.T) { return; }
	let tid = lid.x;
	let tok = TokenIds[t];
	let eBase = tok * d.H;
	let oBase = t * d.H;
	var ss = 0.0;
	for (var i = tid; i < d.H; i += 64u) {
		let v = read_bf16(&EmbedW, eBase + i);
		Out[oBase + i] = v;
		ss += v * v;
	}
	shSum[tid] = ss;
	workgroupBarrier();
	for (var s = 32u; s > 0u; s >>= 1u) {
		if (tid < s) { shSum[tid] += shSum[tid + s]; }
		workgroupBarrier();
	}
	let inv = inverseSqrt(shSum[0] / f32(d.H) + d.eps);
	for (var i = tid; i < d.H; i += 64u) {
		Out[oBase + i] = Out[oBase + i] * inv * NormW[i];
	}
}`;

/** Batched T-token weighted RMSNorm (Layer 0 attn_norm). Dispatched (1, T, 1). Storage: 3. */
export const PREFILL_RMS_NORM_WGSL = /* wgsl */ `
struct RmsParams { T: u32, H: u32, eps: f32, _p: u32 }
@group(0) @binding(0) var<uniform> d: RmsParams;
@group(0) @binding(1) var<storage, read> In: array<f32>;
@group(0) @binding(2) var<storage, read> NormW: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

var<workgroup> shSum: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let t = wg.y;
	if (t >= d.T) { return; }
	let tid = lid.x;
	let base = t * d.H;
	var ss = 0.0;
	for (var i = tid; i < d.H; i += 64u) {
		let v = In[base + i];
		ss += v * v;
	}
	shSum[tid] = ss;
	workgroupBarrier();
	for (var s = 32u; s > 0u; s >>= 1u) {
		if (tid < s) { shSum[tid] += shSum[tid + s]; }
		workgroupBarrier();
	}
	let inv = inverseSqrt(shSum[0] / f32(d.H) + d.eps);
	for (var i = tid; i < d.H; i += 64u) {
		Out[base + i] = In[base + i] * inv * NormW[i];
	}
}`;

/** Batched T-token unweighted RMSNorm copy into pre-normalized AttnRes block cache slot `slotIdx`. Dispatched (1, T, 1). Storage: 2. */
export const PREFILL_NORM_COPY_WGSL = /* wgsl */ `
struct NormCopyParams { T: u32, H: u32, slotOffsetFloats: u32, eps: f32 }
@group(0) @binding(0) var<uniform> d: NormCopyParams;
@group(0) @binding(1) var<storage, read> Src: array<f32>;
@group(0) @binding(2) var<storage, read_write> Blocks: array<f32>;

var<workgroup> shSum: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let t = wg.y;
	if (t >= d.T) { return; }
	let tid = lid.x;
	let sBase = t * d.H;
	var ss = 0.0;
	for (var i = tid; i < d.H; i += 64u) {
		let v = Src[sBase + i];
		ss += v * v;
	}
	shSum[tid] = ss;
	workgroupBarrier();
	for (var s = 32u; s > 0u; s >>= 1u) {
		if (tid < s) { shSum[tid] += shSum[tid + s]; }
		workgroupBarrier();
	}
	let inv = inverseSqrt(shSum[0] / f32(d.H) + d.eps);
	let dBase = d.slotOffsetFloats + sBase;
	for (var i = tid; i < d.H; i += 64u) {
		Blocks[dBase + i] = Src[sBase + i] * inv;
	}
}`;

/**
 * Unified batched T-token AttnRes & Cross-Pass Message depth-mixing (Q = 1, 3, or 4*numLoop).
 * `Blocks` holds pre-normalized prior block states [maxBlocks, slotStrideFloats] where each token t
 * occupies [t*H .. (t+1)*H). `CurX` is the unnormalized running residual [T, H].
 * Writes `Out[q * qStrideFloats + t * H + i]` (256B-aligned per query slice `q`).
 * Dispatched (Q, T, 1). Storage: 5.
 */
export const PREFILL_ATTN_RES_WGSL = /* wgsl */ `
struct AttnResParams {
	T: u32,
	H: u32,
	numBlocks: u32,
	numQueries: u32,
	blockOffset: u32,
	slotStrideFloats: u32,
	qStrideFloats: u32,
	applyOutNorm: u32,
	eps: f32,
	invSqrtH: f32,
	_p0: u32,
	_p1: u32,
}
@group(0) @binding(0) var<uniform> d: AttnResParams;
@group(0) @binding(1) var<storage, read> Blocks: array<f32>;
@group(0) @binding(2) var<storage, read> CurX: array<f32>;
@group(0) @binding(3) var<storage, read> Queries: array<f32>;
@group(0) @binding(4) var<storage, read> OutNormW: array<f32>;
@group(0) @binding(5) var<storage, read_write> Out: array<f32>;

var<workgroup> shSum: array<f32, 64>;
var<workgroup> shW: array<f32, 16>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let q = wg.x;
	let t = wg.y;
	if (q >= d.numQueries || t >= d.T) { return; }
	let tid = lid.x;
	let tOff = t * d.H;
	let qOff = q * d.H;

	// 1. RMS-normalize CurX[t] on the fly
	var ssCur = 0.0;
	for (var i = tid; i < d.H; i += 64u) {
		let v = CurX[tOff + i];
		ssCur += v * v;
	}
	shSum[tid] = ssCur;
	workgroupBarrier();
	for (var s = 32u; s > 0u; s >>= 1u) {
		if (tid < s) { shSum[tid] += shSum[tid + s]; }
		workgroupBarrier();
	}
	let invCur = inverseSqrt(shSum[0] / f32(d.H) + d.eps);
	workgroupBarrier();

	// 2. Compute dot(key_s, query_q) * invSqrtH for s = 0..numBlocks (numBlocks = CurX)
	let totalS = d.numBlocks + 1u;
	for (var s = 0u; s < totalS; s++) {
		var acc = 0.0;
		if (s < d.numBlocks) {
			let bBase = (d.blockOffset + s) * d.slotStrideFloats + tOff;
			for (var i = tid; i < d.H; i += 64u) {
				acc += Blocks[bBase + i] * Queries[qOff + i];
			}
		} else {
			for (var i = tid; i < d.H; i += 64u) {
				acc += (CurX[tOff + i] * invCur) * Queries[qOff + i];
			}
		}
		shSum[tid] = acc;
		workgroupBarrier();
		for (var st = 32u; st > 0u; st >>= 1u) {
			if (tid < st) { shSum[tid] += shSum[tid + st]; }
			workgroupBarrier();
		}
		if (tid == 0u) { shW[s] = shSum[0] * d.invSqrtH; }
		workgroupBarrier();
	}

	// 3. Softmax over S <= 16 depth states
	if (tid == 0u) {
		var mx = shW[0];
		for (var s = 1u; s < totalS; s++) { mx = max(mx, shW[s]); }
		var wSum = 0.0;
		for (var s = 0u; s < totalS; s++) {
			let w = exp(shW[s] - mx);
			shW[s] = w;
			wSum += w;
		}
		let invSum = 1.0 / wSum;
		for (var s = 0u; s < totalS; s++) { shW[s] *= invSum; }
	}
	workgroupBarrier();

	// 4. Weighted sum of normalized states -> Out[q, t, :] + optional output RMSNorm
	let oBase = q * d.qStrideFloats + tOff;
	var ssOut = 0.0;
	for (var i = tid; i < d.H; i += 64u) {
		var acc = 0.0;
		for (var s = 0u; s < d.numBlocks; s++) {
			acc += shW[s] * Blocks[(d.blockOffset + s) * d.slotStrideFloats + tOff + i];
		}
		acc += shW[d.numBlocks] * (CurX[tOff + i] * invCur);
		Out[oBase + i] = acc;
		ssOut += acc * acc;
	}
	if (d.applyOutNorm != 0u) {
		shSum[tid] = ssOut;
		workgroupBarrier();
		for (var st = 32u; st > 0u; st >>= 1u) {
			if (tid < st) { shSum[tid] += shSum[tid + st]; }
			workgroupBarrier();
		}
		let invOut = inverseSqrt(shSum[0] / f32(d.H) + d.eps);
		for (var i = tid; i < d.H; i += 64u) {
			Out[oBase + i] = Out[oBase + i] * invOut * OutNormW[qOff + i];
		}
	}
}`;

/**
 * High-occupancy 2D batched T-token MessageGate + RMSNorm matching `cpuMessageGateNorm` bit-for-bit.
 * Dispatched (numGates, T, 1) with `@workgroup_size(64, 1, 1)` (1 thread per rank `r < R <= 64`).
 * Flags: bit 0 = sharedH, bit 1 = sharedNorm, bit 2 = stored_bf16 down input/output rounding.
 * Storage: 7.
 */
export const PREFILL_MSG_GATE_NORM_WGSL = /* wgsl */ `
struct MsgGateParams {
	T: u32,
	H: u32,
	R: u32,
	numGates: u32,
	mGateBase: u32,
	qStrideFloats: u32,
	flags: u32,
	eps: f32,
}
@group(0) @binding(0) var<uniform> d: MsgGateParams;
@group(0) @binding(1) var<storage, read> HIn: array<f32>;
@group(0) @binding(2) var<storage, read> MIn: array<f32>;
@group(0) @binding(3) var<storage, read> DownW: array<u32>;
@group(0) @binding(4) var<storage, read> ForgetW: array<u32>;
@group(0) @binding(5) var<storage, read> GainW: array<u32>;
@group(0) @binding(6) var<storage, read> NormW: array<u32>;
@group(0) @binding(7) var<storage, read_write> Out: array<f32>;

var<workgroup> shSum: array<f32, 64>;
var<workgroup> shZ: array<f32, 64>;

${BF16_HELPERS_WGSL}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let g = wg.x;
	let t = wg.y;
	if (g >= d.numGates || t >= d.T) { return; }
	let tid = lid.x;
	let sharedH = (d.flags & 1u) != 0u;
	let sharedNorm = (d.flags & 2u) != 0u;
	let bf16Down = (d.flags & 4u) != 0u;

	let hBase = select(g * d.qStrideFloats, 0u, sharedH) + t * d.H;
	let mBase = (d.mGateBase + g) * d.qStrideFloats + t * d.H;

	var ssh = 0.0;
	var ssm = 0.0;
	for (var i = tid; i < d.H; i += 64u) {
		let hv = HIn[hBase + i];
		let mv = MIn[mBase + i];
		ssh += hv * hv;
		ssm += mv * mv;
	}
	shSum[tid] = ssh;
	workgroupBarrier();
	for (var s = 32u; s > 0u; s >>= 1u) {
		if (tid < s) { shSum[tid] += shSum[tid + s]; }
		workgroupBarrier();
	}
	let invH = inverseSqrt(shSum[0] / f32(d.H) + d.eps);
	workgroupBarrier();

	shSum[tid] = ssm;
	workgroupBarrier();
	for (var s = 32u; s > 0u; s >>= 1u) {
		if (tid < s) { shSum[tid] += shSum[tid + s]; }
		workgroupBarrier();
	}
	let invM = inverseSqrt(shSum[0] / f32(d.H) + d.eps);

	// Rank projection z[r] = DownW[g, r, :] dot [rms(h), rms(m)] (supports R <= 64)
	if (tid < d.R) {
		let rowOff = (g * d.R + tid) * (2u * d.H);
		var acc = 0.0;
		for (var i = 0u; i < d.H; i++) {
			var hn = HIn[hBase + i] * invH;
			var mn = MIn[mBase + i] * invM;
			if (bf16Down) {
				hn = round_bf16_f32(hn);
				mn = round_bf16_f32(mn);
			}
			acc += read_bf16(&DownW, rowOff + i) * hn + read_bf16(&DownW, rowOff + d.H + i) * mn;
		}
		shZ[tid] = select(acc, round_bf16_f32(acc), bf16Down);
	}
	workgroupBarrier();

	let fgGateOff = g * d.H * d.R;
	let oBase = g * d.qStrideFloats + t * d.H;
	var ssOut = 0.0;
	for (var j = tid; j < d.H; j += 64u) {
		let rowOff = fgGateOff + j * d.R;
		var fAcc = 0.0;
		var gAcc = 0.0;
		for (var r = 0u; r < d.R; r++) {
			let zv = shZ[r];
			fAcc += read_bf16(&ForgetW, rowOff + r) * zv;
			gAcc += read_bf16(&GainW, rowOff + r) * zv;
		}
		let f = tanh(clamp(fAcc, -20.0, 20.0));
		let ga = tanh(clamp(gAcc, -20.0, 20.0));
		let mv = (1.0 - f) * HIn[hBase + j] + ga * MIn[mBase + j];
		Out[oBase + j] = mv;
		ssOut += mv * mv;
	}
	shSum[tid] = ssOut;
	workgroupBarrier();
	for (var s = 32u; s > 0u; s >>= 1u) {
		if (tid < s) { shSum[tid] += shSum[tid + s]; }
		workgroupBarrier();
	}
	let invOut = inverseSqrt(shSum[0] / f32(d.H) + d.eps);
	let nBase = select(g * d.H, 0u, sharedNorm);
	for (var j = tid; j < d.H; j += 64u) {
		Out[oBase + j] = Out[oBase + j] * invOut * read_bf16(&NormW, nBase + j);
	}
}`;

/**
 * In-place batched T-token Q/R L2-clip + per-position global log-scaling (`tau(offset + t)`).
 * Dispatched (numHeads, T, 1) with `@workgroup_size(64, 1, 1)`. Storage: 4.
 */
export const PREFILL_QR_PREP_WGSL = /* wgsl */ `
struct QrPrepParams {
	T: u32,
	numHeads: u32,
	offset: u32,
	logScaling: u32,
	qkClip: f32,
	relClip: f32,
	logAlpha: f32,
	logNFloor: f32,
}
@group(0) @binding(0) var<uniform> d: QrPrepParams;
@group(0) @binding(1) var<storage, read_write> Q: array<f32>;
@group(0) @binding(2) var<storage, read_write> R: array<f32>;
@group(0) @binding(3) var<storage, read> QScale: array<f32>;
@group(0) @binding(4) var<storage, read> RelScale: array<f32>;

var<workgroup> shSum: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let h = wg.x;
	let t = wg.y;
	if (h >= d.numHeads || t >= d.T) { return; }
	let tid = lid.x;
	let pos = d.offset + t;
	var tau = 1.0;
	if (d.logScaling != 0u) {
		let ratio = max(f32(pos + 1u) / d.logNFloor, 1.0);
		tau = 1.0 + d.logAlpha * log(ratio);
	}

	// Q head [128]: 2 elems per thread
	let qHeadOff = h * 128u;
	let qBase = (t * d.numHeads + h) * 128u;
	let v0 = Q[qBase + tid] * QScale[qHeadOff + tid];
	let v1 = Q[qBase + tid + 64u] * QScale[qHeadOff + tid + 64u];
	shSum[tid] = v0 * v0 + v1 * v1;
	workgroupBarrier();
	for (var s = 32u; s > 0u; s >>= 1u) {
		if (tid < s) { shSum[tid] += shSum[tid + s]; }
		workgroupBarrier();
	}
	let fq = min(d.qkClip / (sqrt(shSum[0]) + 1e-6), 1.0) * tau;
	Q[qBase + tid] = v0 * fq;
	Q[qBase + tid + 64u] = v1 * fq;
	workgroupBarrier();

	// R head [16]: first 16 threads
	let rHeadOff = h * 16u;
	let rBase = (t * d.numHeads + h) * 16u;
	var rv = 0.0;
	if (tid < 16u) { rv = R[rBase + tid] * RelScale[rHeadOff + tid]; }
	shSum[tid] = rv * rv;
	workgroupBarrier();
	for (var s = 8u; s > 0u; s >>= 1u) {
		if (tid < s) { shSum[tid] += shSum[tid + s]; }
		workgroupBarrier();
	}
	if (tid < 16u) {
		let fr = min(d.relClip / (sqrt(shSum[0]) + 1e-6), 1.0) * tau;
		R[rBase + tid] = rv * fr;
	}
}`;

/**
 * Batched T-token K L2-clip + V RMSNorm + packed-f16 KV-cache scatter (linear or ring-wrapped).
 * Dispatched (kvHeads, T, 1) with `@workgroup_size(64, 1, 1)`. Storage: 4.
 */
export const PREFILL_KV_SCATTER_WGSL = /* wgsl */ `
struct KvScatterParams {
	T: u32,
	kvHeads: u32,
	offset: u32,
	ring: u32,
	qkClip: f32,
	eps: f32,
	_p0: u32,
	_p1: u32,
}
@group(0) @binding(0) var<uniform> d: KvScatterParams;
@group(0) @binding(1) var<storage, read> KIn: array<f32>;
@group(0) @binding(2) var<storage, read> VIn: array<f32>;
@group(0) @binding(3) var<storage, read_write> KvK: array<u32>;
@group(0) @binding(4) var<storage, read_write> KvV: array<u32>;

var<workgroup> shSumK: array<f32, 64>;
var<workgroup> shSumV: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let kh = wg.x;
	let t = wg.y;
	if (kh >= d.kvHeads || t >= d.T) { return; }
	let tid = lid.x;
	let inBase = (t * d.kvHeads + kh) * 128u;
	let i0 = tid * 2u;
	let i1 = i0 + 1u;
	let k0 = KIn[inBase + i0];
	let k1 = KIn[inBase + i1];
	let v0 = VIn[inBase + i0];
	let v1 = VIn[inBase + i1];
	shSumK[tid] = k0 * k0 + k1 * k1;
	shSumV[tid] = v0 * v0 + v1 * v1;
	workgroupBarrier();
	for (var s = 32u; s > 0u; s >>= 1u) {
		if (tid < s) {
			shSumK[tid] += shSumK[tid + s];
			shSumV[tid] += shSumV[tid + s];
		}
		workgroupBarrier();
	}
	let fK = min(d.qkClip / (sqrt(shSumK[0]) + 1e-6), 1.0);
	let invV = inverseSqrt(shSumV[0] / 128.0 + d.eps);
	let pos = d.offset + t;
	let slotPos = select(pos, pos % d.ring, d.ring > 0u);
	let dst = (slotPos * d.kvHeads + kh) * 64u + tid;
	KvK[dst] = pack2x16float(vec2<f32>(k0 * fK, k1 * fK));
	KvV[dst] = pack2x16float(vec2<f32>(v0 * invV, v1 * invV));
}`;

/**
 * Batched T-token Sigmoid+Bias Top-K MoE Router (up to 128 experts, deterministic lowest-index tie break).
 * Dispatched (1, T, 1) with `@workgroup_size(128, 1, 1)`. Storage: 5.
 */
export const PREFILL_ROUTER_WGSL = /* wgsl */ `
struct RouterParams {
	T: u32,
	H: u32,
	numExperts: u32,
	topK: u32,
	routeScale: f32,
	_p0: u32,
	_p1: u32,
	_p2: u32,
}
@group(0) @binding(0) var<uniform> d: RouterParams;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> GateW: array<u32>;
@group(0) @binding(3) var<storage, read> GateBias: array<f32>;
@group(0) @binding(4) var<storage, read_write> RouteIds: array<u32>;
@group(0) @binding(5) var<storage, read_write> RouteWeights: array<f32>;

var<workgroup> shScore: array<f32, 128>;
var<workgroup> shKey: array<f32, 128>;

${BF16_HELPERS_WGSL}

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let t = wg.y;
	if (t >= d.T) { return; }
	let e = lid.x;
	if (e < d.numExperts) {
		let xBase = t * d.H;
		let wBase = e * d.H;
		var acc = 0.0;
		for (var i = 0u; i < d.H; i++) {
			acc += read_bf16(&GateW, wBase + i) * X[xBase + i];
		}
		let sc = 1.0 / (1.0 + exp(-acc));
		shScore[e] = sc;
		shKey[e] = sc + GateBias[e];
	}
	workgroupBarrier();

	if (e == 0u) {
		var taken: array<u32, 4>;
		taken[0] = 0u; taken[1] = 0u; taken[2] = 0u; taken[3] = 0u;
		var selIdx: array<u32, 16>;
		var selSc: array<f32, 16>;
		var scoreSum = 0.0;
		for (var k = 0u; k < d.topK; k++) {
			var bestVal = -3.4028234e38;
			var bestIdx = d.numExperts;
			for (var j = 0u; j < d.numExperts; j++) {
				if (((taken[j >> 5u] >> (j & 31u)) & 1u) != 0u) { continue; }
				let v = shKey[j];
				if (v > bestVal || (v == bestVal && j < bestIdx)) {
					bestVal = v;
					bestIdx = j;
				}
			}
			taken[bestIdx >> 5u] |= (1u << (bestIdx & 31u));
			selIdx[k] = bestIdx;
			let sc = shScore[bestIdx];
			selSc[k] = sc;
			scoreSum += sc;
		}
		let inv = d.routeScale / (scoreSum + 1e-20);
		let oBase = t * d.topK;
		for (var k = 0u; k < d.topK; k++) {
			RouteIds[oBase + k] = selIdx[k];
			RouteWeights[oBase + k] = selSc[k] * inv;
		}
	}
}`;

/** Batched elementwise residual add `Out[i] = A[i] + B[i]`. Dispatched (ceil(N/64), 1, 1). Storage: 3. */
export const PREFILL_RESIDUAL_ADD_WGSL = /* wgsl */ `
struct AddParams { count: u32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> d: AddParams;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let i = gid.x;
	if (i < d.count) { Out[i] = A[i] + B[i]; }
}`;

/** In-pass float copy `Dst[dstOff + i] = Src[srcOff + i]` eliminating compute-pass splits. Storage: 2. */
export const PREFILL_COPY_WGSL = /* wgsl */ `
struct CopyParams { count: u32, srcOff: u32, dstOff: u32, _p0: u32 }
@group(0) @binding(0) var<uniform> d: CopyParams;
@group(0) @binding(1) var<storage, read> Src: array<f32>;
@group(0) @binding(2) var<storage, read_write> Dst: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let i = gid.x;
	if (i < d.count) { Dst[d.dstOff + i] = Src[d.srcOff + i]; }
}`;

/** Final-token BF16 unembed + logit softcap over `unpaddedVocabSize`. Dispatched (ceil(V/64), 1, 1). Storage: 3. */
export const PREFILL_UNEMBED_SOFTCAP_WGSL = /* wgsl */ `
struct UnembedParams { V: u32, H: u32, tokenOffsetFloats: u32, softcap: f32 }
@group(0) @binding(0) var<uniform> d: UnembedParams;
@group(0) @binding(1) var<storage, read> W: array<u32>;
@group(0) @binding(2) var<storage, read> Hidden: array<f32>;
@group(0) @binding(3) var<storage, read_write> Logits: array<f32>;

${BF16_HELPERS_WGSL}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let v = gid.x;
	if (v >= d.V) { return; }
	let wBase = v * d.H;
	let hBase = d.tokenOffsetFloats;
	var acc = 0.0;
	for (var i = 0u; i < d.H; i++) {
		acc += read_bf16(&W, wBase + i) * Hidden[hBase + i];
	}
	if (d.softcap > 0.0) {
		acc = d.softcap * tanh(clamp(acc / d.softcap, -20.0, 20.0));
	}
	Logits[v] = acc;
}`;

/** Single-workgroup deterministic argmax over `unpaddedVocabSize` logits. Dispatched (1, 1, 1). Storage: 2. */
export const PREFILL_ARGMAX_WGSL = /* wgsl */ `
struct ArgmaxParams { V: u32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> d: ArgmaxParams;
@group(0) @binding(1) var<storage, read> Logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> OutToken: array<u32>;

var<workgroup> shVal: array<f32, 256>;
var<workgroup> shIdx: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
	let tid = lid.x;
	var bestV = -3.4028234e38;
	var bestI = 0u;
	var hasAny = false;
	for (var i = tid; i < d.V; i += 256u) {
		let v = Logits[i];
		if (!hasAny || v > bestV || (v == bestV && i < bestI)) {
			bestV = v;
			bestI = i;
			hasAny = true;
		}
	}
	shVal[tid] = select(-3.4028234e38, bestV, hasAny);
	shIdx[tid] = select(0xffffffffu, bestI, hasAny);
	workgroupBarrier();
	for (var s = 128u; s > 0u; s >>= 1u) {
		if (tid < s) {
			let lv = shVal[tid];
			let rv = shVal[tid + s];
			let li = shIdx[tid];
			let ri = shIdx[tid + s];
			if (rv > lv || (rv == lv && ri < li)) {
				shVal[tid] = rv;
				shIdx[tid] = ri;
			}
		}
		workgroupBarrier();
	}
	if (tid == 0u) { OutToken[0] = shIdx[0]; }
}`;

// ------------------------------------------------------------------ 2. Pluggable MoE Backend & Options

export interface PrefillMoeBackend {
	pipelines: GroupedMoePipelines;
	tileBytes: number;
	maxTiles: (numTokens: number, topK: number, numExperts: number) => number;
	planUniform: (numTokens: number, topK: number, numExperts: number, gateUpWgX: number, downWgX: number) => ArrayBuffer | Uint32Array;
	moeDims: (format: FpFormat, rows: number, cols: number, topK: number, numTiles: number) => ArrayBuffer | Uint32Array;
	gateUpWorkgroupsX: (inter: number) => number;
	downWorkgroupsX: (hidden: number) => number;
}

export function prefillMoeTile16Backend(device: GPUDevice, cfg: InklingRealConfig): PrefillMoeBackend {
	return {
		pipelines: createPrefillMoePipelines(device, { gateCap: cfg.mlpGateSoftcap, upCap: cfg.mlpUpSoftcap }),
		tileBytes: PREFILL_EXPERT_TILE_BYTES,
		maxTiles: maxPrefillTiles,
		planUniform: prefillPlanUniform,
		moeDims: prefillMoeDims,
		gateUpWorkgroupsX: prefillGateUpWorkgroupsX,
		downWorkgroupsX: prefillDownWorkgroupsX,
	};
}

export function groupedMoeTile4Backend(device: GPUDevice, cfg: InklingRealConfig): PrefillMoeBackend {
	return {
		pipelines: createGroupedMoePipelines(device, { gateCap: cfg.mlpGateSoftcap, upCap: cfg.mlpUpSoftcap }),
		tileBytes: EXPERT_TILE_BYTES,
		maxTiles: maxGroupedTiles,
		planUniform: groupedPlanUniform,
		moeDims: groupedMoeDims,
		gateUpWorkgroupsX: groupedGateUpWorkgroupsX,
		downWorkgroupsX: groupedDownWorkgroupsX,
	};
}

export const defaultGroupedMoeBackend = groupedMoeTile4Backend;

export interface InklingPrefillEngineOptions {
	maxGlobalPositions?: number;
	maxChunkTokens?: number;
	messageGateDownPolicy?: "stored_bf16" | "float32";
	moeBackend?: PrefillMoeBackend;
	timeChunks?: boolean;
}

export interface InklingPrefillResult {
	position: number;
	tokensProcessed: number;
	chunks: number;
	nextToken: number;
	logits?: Float32Array;
	taps?: Map<number, Float32Array>;
	wallMs: number;
	gpuMs: number | null;
}

// ------------------------------------------------------------------ 3. Uniform Arena & Internal State

class UniformArena {
	readonly gpuBuffer: GPUBuffer;
	private readonly host: Uint8Array;
	private cursor = 0;

	constructor(device: GPUDevice, maxSlots: number) {
		const byteLen = maxSlots * ALIGN_256;
		this.host = new Uint8Array(byteLen);
		this.gpuBuffer = device.createBuffer({
			label: "prefill_uniform_arena",
			size: byteLen,
			usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
		});
	}

	reset(): void {
		this.cursor = 0;
	}

	alloc(src: ArrayBuffer | ArrayBufferView): { buffer: GPUBuffer; offset: number; size: number } {
		const bytes = ArrayBuffer.isView(src)
			? new Uint8Array(src.buffer, src.byteOffset, src.byteLength)
			: new Uint8Array(src);
		const slotSize = align16(bytes.byteLength);
		if (this.cursor + ALIGN_256 > this.host.byteLength) {
			throw new RangeError(`UniformArena exhausted at ${this.cursor} bytes`);
		}
		const offset = this.cursor;
		this.host.set(bytes, offset);
		this.cursor += ALIGN_256;
		return { buffer: this.gpuBuffer, offset, size: slotSize };
	}

	flush(device: GPUDevice): void {
		if (this.cursor === 0) return;
		const ab = this.host.buffer.slice(0, this.cursor) as ArrayBuffer;
		device.queue.writeBuffer(this.gpuBuffer, 0, ab);
	}

	destroy(): void {
		this.gpuBuffer.destroy();
	}
}

interface GpuPrefillLayerWeights {
	isSliding: boolean;
	mode: FpFormat;
	attnQuery: GPUBuffer | null;
	mlpQuery: GPUBuffer;
	wq: GPUBuffer;
	wGate: GPUBuffer;
	wr: GPUBuffer;
	wSink: GPUBuffer;
	wk: GPUBuffer;
	wv: GPUBuffer;
	wo: GPUBuffer;
	qScale: GPUBuffer;
	relScale: GPUBuffer;
	relTable: GPUBuffer;
	attnSconv: GPUBuffer;
	mlpSconv: GPUBuffer;
	attnNormF32: GPUBuffer; // [H] for sliding, [3*H] for global
	attnNormBf16: GPUBuffer; // raw BF16 [H] or [3*H] for MessageGate
	mlpNormF32: GPUBuffer;
	mlpNormBf16: GPUBuffer;
	kSconvStatic?: GPUBuffer;
	vSconvStatic?: GPUBuffer;
	kDynStaticW?: GPUBuffer;
	kDynProj?: GPUBuffer;
	vDynStaticW?: GPUBuffer;
	vDynProj?: GPUBuffer;
	ctrl3Down?: GPUBuffer;
	ctrl3Forget?: GPUBuffer;
	ctrl3Gain?: GPUBuffer;
	ctrlMlpDown?: GPUBuffer;
	ctrlMlpForget?: GPUBuffer;
	ctrlMlpGain?: GPUBuffer;
	gateWeight: GPUBuffer;
	gateBias: GPUBuffer;
	w13Data: GPUBuffer;
	w13Scales: GPUBuffer;
	w13ExpertScales?: GPUBuffer;
	w2Data: GPUBuffer;
	w2Scales: GPUBuffer;
	w2ExpertScales?: GPUBuffer;
}

interface GpuVisitCache {
	kvK: GPUBuffer;
	kvV: GPUBuffer;
	kConv: [GPUBuffer, GPUBuffer];
	vConv: [GPUBuffer, GPUBuffer];
	attnConv: [GPUBuffer, GPUBuffer];
	mlpConv: [GPUBuffer, GPUBuffer];
	kFlip: 0 | 1;
	vFlip: 0 | 1;
	attnFlip: 0 | 1;
	mlpFlip: 0 | 1;
}

interface GluePipelines {
	embedNorm: GPUComputePipeline;
	rmsNorm: GPUComputePipeline;
	normCopy: GPUComputePipeline;
	attnRes: GPUComputePipeline;
	msgGateNorm: GPUComputePipeline;
	qrPrep: GPUComputePipeline;
	kvScatter: GPUComputePipeline;
	router: GPUComputePipeline;
	residualAdd: GPUComputePipeline;
	copy: GPUComputePipeline;
	unembedSoftcap: GPUComputePipeline;
	argmax: GPUComputePipeline;
}

function bufferSize(device: GPUDevice, bytes: number, usage: GPUBufferUsageFlags): number {
	if (!Number.isSafeInteger(bytes) || bytes < 1) throw new RangeError("Invalid GPU buffer size");
	const size = align16(bytes);
	const limit = usage & GPUBufferUsage.STORAGE
		? Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize)
		: device.limits.maxBufferSize;
	if (size > limit) throw new RangeError(`GPU buffer size ${size} exceeds limit ${limit}`);
	return size;
}

function makeBuf(device: GPUDevice, size: number, usage: GPUBufferUsageFlags, label: string): GPUBuffer {
	return device.createBuffer({ label, size: bufferSize(device, size, usage), usage });
}

function uploadBytes(device: GPUDevice, bytes: Uint8Array, usage: GPUBufferUsageFlags, label: string): GPUBuffer {
	const aligned = bufferSize(device, bytes.byteLength, usage);
	const buf = device.createBuffer({ label, size: aligned, usage: usage | GPUBufferUsage.COPY_DST });
	const ab = new ArrayBuffer(aligned);
	new Uint8Array(ab).set(bytes);
	device.queue.writeBuffer(buf, 0, ab);
	return buf;
}

function uploadF32(device: GPUDevice, data: Float32Array, usage: GPUBufferUsageFlags, label: string): GPUBuffer {
	const aligned = bufferSize(device, data.byteLength, usage);
	const buf = device.createBuffer({ label, size: aligned, usage: usage | GPUBufferUsage.COPY_DST });
	const ab = new ArrayBuffer(aligned);
	new Uint8Array(ab).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
	device.queue.writeBuffer(buf, 0, ab);
	return buf;
}

// ------------------------------------------------------------------ 4. End-to-End 48-Visit InklingPrefillEngine

export class InklingPrefillEngine {
	readonly config: InklingRealConfig;
	readonly maxGlobalPositions: number;
	readonly maxChunkTokens: number;
	readonly effectiveChunkLimit: number;
	readonly slidingRing: number;
	private readonly device: GPUDevice;
	private readonly schedule: VisitStepSpec[];
	private readonly prefillPipes: InklingPrefillPipelines;
	private readonly glue: GluePipelines;
	private readonly moe: PrefillMoeBackend;
	private readonly messageGateDownPolicy: "stored_bf16" | "float32";
	private readonly hasTimestamp: boolean;
	private readonly timeChunks: boolean;
	private readonly arena: UniformArena;
	private readonly ownedBuffers: GPUBuffer[] = [];

	private readonly embedW: GPUBuffer;
	private readonly embedNormW: GPUBuffer;
	private readonly finalNormW: GPUBuffer;
	private readonly outputQuery: GPUBuffer;
	private readonly unembedW: GPUBuffer;
	private readonly messageQueries: GPUBuffer;
	private readonly layers: GpuPrefillLayerWeights[];
	private readonly caches: GpuVisitCache[];

	// Chunk-sized scratch buffers (allocated once for maxChunkTokens)
	private readonly tokenIdsBuf: GPUBuffer;
	private readonly xBuf: GPUBuffer;
	private readonly preXBuf: GPUBuffer;
	private readonly resBuf: GPUBuffer;
	private readonly blockNormBuf: GPUBuffer;
	private readonly passMsgBuf: GPUBuffer;
	private readonly attnMixBuf: GPUBuffer;
	private readonly attnInBuf: GPUBuffer;
	private readonly mlpMixBuf: GPUBuffer;
	private readonly mlpInBuf: GPUBuffer;
	private readonly qProjBuf: GPUBuffer;
	private readonly gateProjBuf: GPUBuffer;
	private readonly rProjBuf: GPUBuffer;
	private readonly sinkProjBuf: GPUBuffer;
	private readonly kProjBuf: GPUBuffer;
	private readonly vProjBuf: GPUBuffer;
	private readonly kDynBuf: GPUBuffer;
	private readonly vDynBuf: GPUBuffer;
	private readonly kConvOutBuf: GPUBuffer;
	private readonly vConvOutBuf: GPUBuffer;
	private readonly attnOutBuf: GPUBuffer;
	private readonly oProjBuf: GPUBuffer;
	private readonly attnSconvOutBuf: GPUBuffer;
	private readonly routeIdsBuf: GPUBuffer;
	private readonly routeWeightsBuf: GPUBuffer;
	private readonly moeTilesBuf: GPUBuffer;
	private readonly moeIndGU: GPUBuffer;
	private readonly moeIndDN: GPUBuffer;
	private readonly moeActBuf: GPUBuffer;
	private readonly moePairBuf: GPUBuffer;
	private readonly moeOutBuf: GPUBuffer;
	private readonly mlpSconvOutBuf: GPUBuffer;
	private readonly finalHiddenBuf: GPUBuffer;
	private readonly logitsBuf: GPUBuffer;
	private readonly nextTokenBuf: GPUBuffer;
	private readonly nextTokenReadBuf: GPUBuffer;
	private readonly tsQuerySet: GPUQuerySet | null;
	private readonly tsResolveBuf: GPUBuffer | null;
	private readonly tsReadBuf: GPUBuffer | null;

	private position = 0;
	private destroyed = false;
	private inFlight = false;
	private readonly maxBlocks: number;
	private readonly sliceBytesMax: number;

	static fromBuffer(
		device: GPUDevice,
		safetensorsBytes: Uint8Array,
		configJson: unknown,
		hfQuantConfigJson: unknown,
		opts: InklingPrefillEngineOptions = {},
	): InklingPrefillEngine {
		const cfg = parseInklingRealConfig(configJson);
		const modes = parseInklingQuantConfig(hfQuantConfigJson);
		const header = parseSafetensorsBuffer(safetensorsBytes);
		const val = validateInklingSafetensorsHeader(header, cfg, modes);
		if (!val.ok) {
			throw new Error(
				`Invalid Inkling safetensors checkpoint: missing=${val.missing.length}, mismatched=${val.mismatched.length}, unexpected=${val.unexpectedLlm.length}`,
			);
		}
		return new InklingPrefillEngine(device, safetensorsBytes, header, cfg, modes, opts);
	}

	private constructor(
		device: GPUDevice,
		safetensorsBytes: Uint8Array,
		header: ReturnType<typeof parseSafetensorsBuffer>,
		cfg: InklingRealConfig,
		modes: Map<number, FpFormat>,
		opts: InklingPrefillEngineOptions,
	) {
		if (!device.features.has("subgroups")) {
			throw new Error("InklingPrefillEngine requires WebGPU subgroups (for landed INKLING_PREFILL_ATTENTION_WGSL)");
		}
		if (cfg.headDim !== HEAD_DIM) throw new RangeError(`Expected headDim=${HEAD_DIM}, got ${cfg.headDim}`);
		if (cfg.dRel !== 16) throw new RangeError(`Expected dRel=16, got ${cfg.dRel}`);
		if (cfg.sconvKernelSize !== 4) throw new RangeError(`Expected sconvKernelSize=4, got ${cfg.sconvKernelSize}`);
		if (cfg.gateRank < 1 || cfg.gateRank > 64) throw new RangeError(`gateRank (${cfg.gateRank}) must be in [1, 64]`);
		if (cfg.nRoutedExperts < 1 || cfg.nRoutedExperts > 128) {
			throw new RangeError(`nRoutedExperts (${cfg.nRoutedExperts}) must be in [1, 128]`);
		}
		if (cfg.numExpertsPerTok < 1 || cfg.numExpertsPerTok > 16) {
			throw new RangeError(`numExpertsPerTok (${cfg.numExpertsPerTok}) must be in [1, 16]`);
		}
		if (cfg.hiddenSize % 4 !== 0) throw new RangeError(`hiddenSize (${cfg.hiddenSize}) must be divisible by 4`);
		const maxGlobalPositions = opts.maxGlobalPositions ?? 256;
		const maxChunkTokens = opts.maxChunkTokens ?? 64;
		if (!Number.isSafeInteger(maxGlobalPositions) || maxGlobalPositions < 1 || maxGlobalPositions > 0xffffffff) {
			throw new RangeError(`Invalid maxGlobalPositions: ${maxGlobalPositions}`);
		}
		if (!Number.isSafeInteger(maxChunkTokens) || maxChunkTokens < 1 || maxChunkTokens > 65535) {
			throw new RangeError(`Invalid maxChunkTokens: ${maxChunkTokens}`);
		}
		if (opts.messageGateDownPolicy !== undefined && !["stored_bf16", "float32"].includes(opts.messageGateDownPolicy)) {
			throw new RangeError("Invalid messageGateDownPolicy");
		}
		const maxAttnBlocks = Math.ceil(cfg.numHiddenLayers / cfg.nLayersPerAttnResBlock) + 1;
		if (maxAttnBlocks > 15) {
			throw new RangeError(`Config requires ${maxAttnBlocks} AttnRes blocks (> 15 supported by PREFILL_ATTN_RES_WGSL)`);
		}

		this.device = device;
		this.config = cfg;
		this.schedule = buildVisitSchedule(cfg);
		this.maxGlobalPositions = maxGlobalPositions;
		this.maxChunkTokens = maxChunkTokens;
		this.effectiveChunkLimit = this.maxChunkTokens;
		this.slidingRing = cfg.slidingWindowSize + this.maxChunkTokens;
		this.messageGateDownPolicy = opts.messageGateDownPolicy ?? "stored_bf16";
		this.hasTimestamp = device.features.has("timestamp-query");
		this.timeChunks = opts.timeChunks !== false && this.hasTimestamp;
		this.arena = new UniformArena(device, 2560);
		this.maxBlocks = 16;
		this.sliceBytesMax = align256(this.effectiveChunkLimit * cfg.hiddenSize * 4);

		try {
			this.prefillPipes = createInklingPrefillPipelines(device);
			const mk = (label: string, code: string) =>
				device.createComputePipeline({
					label,
					layout: "auto",
					compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
				});
			this.glue = {
				embedNorm: mk("pf_embed_norm", PREFILL_EMBED_NORM_WGSL),
				rmsNorm: mk("pf_rms_norm", PREFILL_RMS_NORM_WGSL),
				normCopy: mk("pf_norm_copy", PREFILL_NORM_COPY_WGSL),
				attnRes: mk("pf_attn_res", PREFILL_ATTN_RES_WGSL),
				msgGateNorm: mk("pf_msg_gate_norm", PREFILL_MSG_GATE_NORM_WGSL),
				qrPrep: mk("pf_qr_prep", PREFILL_QR_PREP_WGSL),
				kvScatter: mk("pf_kv_scatter", PREFILL_KV_SCATTER_WGSL),
				router: mk("pf_router", PREFILL_ROUTER_WGSL),
				residualAdd: mk("pf_residual_add", PREFILL_RESIDUAL_ADD_WGSL),
				copy: mk("pf_copy", PREFILL_COPY_WGSL),
				unembedSoftcap: mk("pf_unembed_softcap", PREFILL_UNEMBED_SOFTCAP_WGSL),
				argmax: mk("pf_argmax", PREFILL_ARGMAX_WGSL),
			};
			this.moe = opts.moeBackend ?? prefillMoeTile16Backend(device, cfg);

		const track = (b: GPUBuffer) => {
			this.ownedBuffers.push(b);
			return b;
		};
		const getBytes = (name: string): Uint8Array => {
			const e = header.tensors.get(name);
			if (!e) throw new RangeError(`Missing tensor ${name}`);
			return safetensorsBytes.subarray(e.fileOffset, e.fileOffset + e.byteLength);
		};
		const getF32 = (name: string): Float32Array => {
			const raw = getBytes(name);
			const copy = new Uint8Array(raw.byteLength);
			copy.set(raw);
			return new Float32Array(copy.buffer);
		};
		const upRaw = (name: string, label: string) => track(uploadBytes(device, getBytes(name), GPUBufferUsage.STORAGE, label));
		const upF32 = (arr: Float32Array, label: string) => track(uploadF32(device, arr, GPUBufferUsage.STORAGE, label));

		const H = cfg.hiddenSize;
		const E = cfg.nRoutedExperts;
		const I = cfg.intermediateSize;
		const nQ = cfg.numAttentionHeads * HEAD_DIM;
		const nKV = cfg.numKeyValueHeads * HEAD_DIM;
		const nR = cfg.numAttentionHeads * cfg.dRel;
		const numLoop = cfg.loopEnd - cfg.loopStart;

		this.embedW = upRaw("model.llm.embed.weight", "embed_w");
		this.embedNormW = upF32(decodeBf16ToF32(getBytes("model.llm.embed_norm.weight")), "embed_norm");
		this.finalNormW = upF32(decodeBf16ToF32(getBytes("model.llm.norm.weight")), "final_norm");
		this.outputQuery = upF32(getF32("model.llm.attn_res.output_query"), "out_q");
		this.unembedW = upRaw("model.llm.unembed.weight", "unembed_w");
		this.messageQueries = upF32(
			extractInklingMessageQueries(
				getF32("model.llm.middle_cycle_cross_pass_queries"),
				getF32("model.llm.middle_cycle_cross_pass_kv_queries"),
				numLoop,
				H,
			),
			"msg_q",
		);

		this.layers = [];
		for (let i = 0; i < cfg.numHiddenLayers; i++) {
			const sliding = isSlidingLayer(cfg, i);
			const mode = modes.get(i)!;
			const p = `model.llm.layers.${i}`;
			const relExt = sliding ? cfg.slidingWindowSize : cfg.relExtent;
			let attnNormBytes: Uint8Array;
			if (sliding) {
				attnNormBytes = getBytes(`${p}.attn_norm.weight`);
			} else {
				const qn = getBytes(`${p}.q_input_norm.weight`);
				const kn = getBytes(`${p}.k_input_norm.weight`);
				const vn = getBytes(`${p}.v_input_norm.weight`);
				attnNormBytes = new Uint8Array(qn.byteLength + kn.byteLength + vn.byteLength);
				attnNormBytes.set(qn, 0);
				attnNormBytes.set(kn, qn.byteLength);
				attnNormBytes.set(vn, qn.byteLength + kn.byteLength);
			}
			const mlpNormBytes = getBytes(`${p}.mlp_norm.weight`);
			const lw: GpuPrefillLayerWeights = {
				isSliding: sliding,
				mode,
				attnQuery: i > 0 ? upF32(getF32(`model.llm.attn_res.attn_queries.${i - 1}`), `aq_${i}`) : null,
				mlpQuery: upF32(getF32(`model.llm.attn_res.mlp_queries.${i}`), `mq_${i}`),
				wq: upRaw(`${p}.attn.wq_du.weight`, `wq_${i}`),
				wGate: upRaw(`${p}.attn.gate_attn.weight`, `wg_${i}`),
				wr: upRaw(`${p}.attn.wr_du.weight`, `wr_${i}`),
				wSink: upRaw(`${p}.attn.attn_sink_proj.weight`, `ws_${i}`),
				wk: upRaw(`${p}.attn.wk_dv.weight`, `wk_${i}`),
				wv: upRaw(`${p}.attn.wv_dv.weight`, `wv_${i}`),
				wo: upRaw(`${p}.attn.wo_ud.weight`, `wo_${i}`),
				qScale: upF32(decodeBf16ToF32(getBytes(`${p}.attn.q_l2_clip.scale`)), `qs_${i}`),
				relScale: upF32(decodeBf16ToF32(getBytes(`${p}.attn.rel_l2_clip.scale`)), `rs_${i}`),
				relTable: upF32(
					transposeRelProj(decodeBf16ToF32(getBytes(`${p}.attn.rel_logits_proj.proj`)), cfg.dRel, relExt),
					`rt_${i}`,
				),
				attnSconv: upRaw(`${p}.attn_sconv.weight`, `asc_${i}`),
				mlpSconv: upRaw(`${p}.mlp_sconv.weight`, `msc_${i}`),
				attnNormF32: upF32(decodeBf16ToF32(attnNormBytes), `anf_${i}`),
				attnNormBf16: track(uploadBytes(device, attnNormBytes, GPUBufferUsage.STORAGE, `anb_${i}`)),
				mlpNormF32: upF32(decodeBf16ToF32(mlpNormBytes), `mnf_${i}`),
				mlpNormBf16: track(uploadBytes(device, mlpNormBytes, GPUBufferUsage.STORAGE, `mnb_${i}`)),
				gateWeight: upRaw(`${p}.mlp.gate.weight`, `gw_${i}`),
				gateBias: upF32(getF32(`${p}.mlp.gate.bias`), `gb_${i}`),
				w13Data: upRaw(`${p}.mlp.experts.w13_weight`, `w13d_${i}`),
				w13Scales: upRaw(`${p}.mlp.experts.w13_weight_scale`, `w13s_${i}`),
				w2Data: upRaw(`${p}.mlp.experts.w2_weight`, `w2d_${i}`),
				w2Scales: upRaw(`${p}.mlp.experts.w2_weight_scale`, `w2s_${i}`),
			};
			if (sliding) {
				lw.kSconvStatic = upRaw(`${p}.attn.k_sconv.weight`, `ksc_${i}`);
				lw.vSconvStatic = upRaw(`${p}.attn.v_sconv.weight`, `vsc_${i}`);
			} else {
				lw.kDynStaticW = upRaw(`${p}.attn.k_sconv.static_w`, `kdsw_${i}`);
				lw.kDynProj = upRaw(`${p}.attn.k_sconv.weight_proj`, `kdp_${i}`);
				lw.vDynStaticW = upRaw(`${p}.attn.v_sconv.static_w`, `vdsw_${i}`);
				lw.vDynProj = upRaw(`${p}.attn.v_sconv.weight_proj`, `vdp_${i}`);
			}
			if (isLoopLayer(cfg, i)) {
				const concat = (arrs: Uint8Array[]) => {
					const tot = arrs.reduce((a, b) => a + b.byteLength, 0);
					const out = new Uint8Array(tot);
					let off = 0;
					for (const x of arrs) {
						out.set(x, off);
						off += x.byteLength;
					}
					return out;
				};
				lw.ctrl3Down = track(uploadBytes(device, concat([
					getBytes(`${p}.controllers.attn.down_weight`),
					getBytes(`${p}.controllers.k.down_weight`),
					getBytes(`${p}.controllers.v.down_weight`),
				]), GPUBufferUsage.STORAGE, `c3d_${i}`));
				lw.ctrl3Forget = track(uploadBytes(device, concat([
					getBytes(`${p}.controllers.attn.forget_weight`),
					getBytes(`${p}.controllers.k.forget_weight`),
					getBytes(`${p}.controllers.v.forget_weight`),
				]), GPUBufferUsage.STORAGE, `c3f_${i}`));
				lw.ctrl3Gain = track(uploadBytes(device, concat([
					getBytes(`${p}.controllers.attn.gain_weight`),
					getBytes(`${p}.controllers.k.gain_weight`),
					getBytes(`${p}.controllers.v.gain_weight`),
				]), GPUBufferUsage.STORAGE, `c3g_${i}`));
				lw.ctrlMlpDown = upRaw(`${p}.controllers.mlp.down_weight`, `cmd_${i}`);
				lw.ctrlMlpForget = upRaw(`${p}.controllers.mlp.forget_weight`, `cmf_${i}`);
				lw.ctrlMlpGain = upRaw(`${p}.controllers.mlp.gain_weight`, `cmg_${i}`);
			}
			if (mode === "nvfp4") {
				const amax13 = getF32(`${p}.mlp.experts.w13_weight_amax`);
				const den13 = getF32(`${p}.mlp.experts.w13_weight_outer_scale_denominator`)[0]!;
				const amax2 = getF32(`${p}.mlp.experts.w2_weight_amax`);
				const den2 = getF32(`${p}.mlp.experts.w2_weight_outer_scale_denominator`)[0]!;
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
				lw.w13ExpertScales = upF32(sc13, `w13e_${i}`);
				lw.w2ExpertScales = upF32(sc2, `w2e_${i}`);
			}
			this.layers.push(lw);
		}

		// Per-visit KV & ping-pong 3-slot sconv state caches
		const zeroStorage = (bytes: number, label: string) =>
			track(makeBuf(device, bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label));
		this.caches = new Array<GpuVisitCache>(this.schedule.length);
		for (const step of this.schedule) {
			const slots = step.isSliding ? this.slidingRing : this.maxGlobalPositions;
			const kvBytes = slots * nKV * 2; // packed f16
			this.caches[step.cacheIdx] = {
				kvK: zeroStorage(kvBytes, `kvk_${step.cacheIdx}`),
				kvV: zeroStorage(kvBytes, `kvv_${step.cacheIdx}`),
				kConv: [zeroStorage(3 * nKV * 4, `kcA_${step.cacheIdx}`), zeroStorage(3 * nKV * 4, `kcB_${step.cacheIdx}`)],
				vConv: [zeroStorage(3 * nKV * 4, `vcA_${step.cacheIdx}`), zeroStorage(3 * nKV * 4, `vcB_${step.cacheIdx}`)],
				attnConv: [zeroStorage(3 * H * 4, `acA_${step.cacheIdx}`), zeroStorage(3 * H * 4, `acB_${step.cacheIdx}`)],
				mlpConv: [zeroStorage(3 * H * 4, `mcA_${step.cacheIdx}`), zeroStorage(3 * H * 4, `mcB_${step.cacheIdx}`)],
				kFlip: 0,
				vFlip: 0,
				attnFlip: 0,
				mlpFlip: 0,
			};
		}

		// Allocate chunk-sized scratch buffers
		const Tmax = this.effectiveChunkLimit;
		const sliceBytesMax = this.sliceBytesMax;
		const sc = (bytes: number, label: string, extra = 0) =>
			track(makeBuf(device, bytes, GPUBufferUsage.STORAGE | extra, label));

		this.tokenIdsBuf = sc(Tmax * 4, "sc_toks", GPUBufferUsage.COPY_DST);
		this.xBuf = sc(Tmax * H * 4, "sc_x", GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
		this.preXBuf = sc(Tmax * H * 4, "sc_prex", GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
		this.resBuf = sc(Tmax * H * 4, "sc_res", GPUBufferUsage.COPY_DST);
		this.blockNormBuf = sc(this.maxBlocks * sliceBytesMax, "sc_blocks");
		this.passMsgBuf = sc(Math.max(1, numLoop * 4) * sliceBytesMax, "sc_pmsg");
		this.attnMixBuf = sc(3 * sliceBytesMax, "sc_amix");
		this.attnInBuf = sc(3 * sliceBytesMax, "sc_ain");
		this.mlpMixBuf = sc(sliceBytesMax, "sc_mmix");
		this.mlpInBuf = sc(sliceBytesMax, "sc_min");
		this.qProjBuf = sc(Tmax * nQ * 4, "sc_q");
		this.gateProjBuf = sc(Tmax * nQ * 4, "sc_gate");
		this.rProjBuf = sc(Tmax * nR * 4, "sc_r");
		this.sinkProjBuf = sc(Tmax * cfg.numAttentionHeads * 4, "sc_sink");
		this.kProjBuf = sc(Tmax * nKV * 4, "sc_k");
		this.vProjBuf = sc(Tmax * nKV * 4, "sc_v");
		this.kDynBuf = sc(Tmax * cfg.numKeyValueHeads * cfg.sconvKernelSize * 4, "sc_kdyn");
		this.vDynBuf = sc(Tmax * cfg.numKeyValueHeads * cfg.sconvKernelSize * 4, "sc_vdyn");
		this.kConvOutBuf = sc(Tmax * nKV * 4, "sc_kcout");
		this.vConvOutBuf = sc(Tmax * nKV * 4, "sc_vcout");
		this.attnOutBuf = sc(Tmax * nQ * 4, "sc_aout");
		this.oProjBuf = sc(Tmax * H * 4, "sc_oproj");
		this.attnSconvOutBuf = sc(Tmax * H * 4, "sc_ascout", GPUBufferUsage.COPY_SRC);
		this.routeIdsBuf = sc(Tmax * cfg.numExpertsPerTok * 4, "sc_rids");
		this.routeWeightsBuf = sc(Tmax * cfg.numExpertsPerTok * 4, "sc_rwts");
		const maxTiles = this.moe.maxTiles(Tmax, cfg.numExpertsPerTok, E);
		this.moeTilesBuf = sc(maxTiles * this.moe.tileBytes, "sc_mtiles");
		this.moeIndGU = sc(16, "sc_migu", GPUBufferUsage.INDIRECT);
		this.moeIndDN = sc(16, "sc_midn", GPUBufferUsage.INDIRECT);
		this.moeActBuf = sc(Tmax * cfg.numExpertsPerTok * I * 4, "sc_mact");
		this.moePairBuf = sc(Tmax * cfg.numExpertsPerTok * H * 4, "sc_mpair");
		this.moeOutBuf = sc(Tmax * H * 4, "sc_mout");
		this.mlpSconvOutBuf = sc(Tmax * H * 4, "sc_mscout");
		this.finalHiddenBuf = sc(Tmax * H * 4, "sc_fhid", GPUBufferUsage.COPY_SRC);
		this.logitsBuf = sc(cfg.unpaddedVocabSize * 4, "sc_logits", GPUBufferUsage.COPY_SRC);
		this.nextTokenBuf = sc(16, "sc_next", GPUBufferUsage.COPY_SRC);
		this.nextTokenReadBuf = track(makeBuf(device, 16, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, "sc_next_rd"));

		if (this.timeChunks) {
			this.tsQuerySet = device.createQuerySet({ type: "timestamp", count: 2 });
			this.tsResolveBuf = track(makeBuf(device, 16, GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC, "ts_res"));
			this.tsReadBuf = track(makeBuf(device, 16, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, "ts_rd"));
		} else {
			this.tsQuerySet = null;
			this.tsResolveBuf = null;
			this.tsReadBuf = null;
		}
		} catch (err) {
			this.destroy();
			throw err;
		}
	}

	get currentPosition(): number {
		return this.position;
	}

	reset(): void {
		if (this.destroyed) throw new Error("InklingPrefillEngine has been destroyed");
		if (this.inFlight) throw new Error("Cannot reset InklingPrefillEngine while prefill() is in flight");
		this.position = 0;
		const enc = this.device.createCommandEncoder();
		for (const c of this.caches) {
			enc.clearBuffer(c.kvK);
			enc.clearBuffer(c.kvV);
			enc.clearBuffer(c.kConv[0]);
			enc.clearBuffer(c.kConv[1]);
			enc.clearBuffer(c.vConv[0]);
			enc.clearBuffer(c.vConv[1]);
			enc.clearBuffer(c.attnConv[0]);
			enc.clearBuffer(c.attnConv[1]);
			enc.clearBuffer(c.mlpConv[0]);
			enc.clearBuffer(c.mlpConv[1]);
			c.kFlip = 0;
			c.vFlip = 0;
			c.attnFlip = 0;
			c.mlpFlip = 0;
		}
		this.device.queue.submit([enc.finish()]);
	}

	destroy(): void {
		if (this.destroyed) return;
		this.destroyed = true;
		this.arena.destroy();
		this.tsQuerySet?.destroy();
		for (const b of this.ownedBuffers) b.destroy();
		this.ownedBuffers.length = 0;
	}

	async prefill(
		promptTokens: readonly number[],
		opts: { readLogits?: boolean; captureTaps?: number[] } = {},
	): Promise<InklingPrefillResult> {
		if (this.destroyed) throw new Error("InklingPrefillEngine has been destroyed");
		if (this.inFlight) throw new Error("Concurrent prefill() calls are not supported");
		if (promptTokens.length < 1) throw new RangeError("promptTokens must be non-empty");
		if (this.position + promptTokens.length > this.maxGlobalPositions) {
			throw new RangeError(
				`Prefill end position ${this.position + promptTokens.length} exceeds maxGlobalPositions ${this.maxGlobalPositions}`,
			);
		}
		for (let i = 0; i < promptTokens.length; i++) {
			const tok = promptTokens[i]!;
			if (!Number.isInteger(tok) || tok < 0 || tok >= this.config.vocabSize) {
				throw new RangeError(`promptTokens[${i}] (${tok}) out of bounds [0, ${this.config.vocabSize})`);
			}
		}
		if (opts.captureTaps) {
			const maxV = logicalVisits(this.config);
			for (const v of opts.captureTaps) {
				if (!Number.isInteger(v) || v < 0 || v > maxV) {
					throw new RangeError(`captureTaps entry (${v}) must be an integer in [0, ${maxV}]`);
				}
			}
		}

		this.inFlight = true;
		try {
			const t0 = performance.now();
			let totalGpuMs = 0;
			let hasGpuMs = this.timeChunks;
			let chunks = 0;
			let finalRes: { nextToken: number; logits?: Float32Array; taps?: Map<number, Float32Array> } = { nextToken: 0 };

			for (let start = 0; start < promptTokens.length; start += this.effectiveChunkLimit) {
				const end = Math.min(promptTokens.length, start + this.effectiveChunkLimit);
				const isLast = end === promptTokens.length;
				const slice = promptTokens.slice(start, end);
				const r = await this.runChunk(slice, isLast, isLast && !!opts.readLogits, isLast ? opts.captureTaps : undefined);
				chunks++;
				if (r.gpuMs !== null) totalGpuMs += r.gpuMs;
				else hasGpuMs = false;
				if (isLast) finalRes = r;
			}

			return {
				position: this.position,
				tokensProcessed: promptTokens.length,
				chunks,
				nextToken: finalRes.nextToken,
				logits: finalRes.logits,
				taps: finalRes.taps,
				wallMs: performance.now() - t0,
				gpuMs: hasGpuMs ? totalGpuMs : null,
			};
		} finally {
			this.inFlight = false;
		}
	}

	private async runChunk(
		tokens: number[],
		computeLogits: boolean,
		readLogits: boolean,
		captureTaps?: number[],
	): Promise<{ nextToken: number; logits?: Float32Array; taps?: Map<number, Float32Array>; gpuMs: number | null }> {
		const device = this.device;
		const cfg = this.config;
		const T = tokens.length;
		const offset = this.position;
		const H = cfg.hiddenSize;
		const E = cfg.nRoutedExperts;
		const I = cfg.intermediateSize;
		const topK = cfg.numExpertsPerTok;
		const nQ = cfg.numAttentionHeads * HEAD_DIM;
		const nKV = cfg.numKeyValueHeads * HEAD_DIM;
		const nR = cfg.numAttentionHeads * cfg.dRel;
		const numLoop = cfg.loopEnd - cfg.loopStart;
		const sliceBytes = align256(T * H * 4);
		const sliceFloats = sliceBytes / 4;
		const totalV = logicalVisits(cfg);
		const tapVisits = Array.from(new Set(captureTaps ?? [])).sort((a, b) => a - b);
		const tapSlotByVisit = new Map<number, number>();
		tapVisits.forEach((v, idx) => tapSlotByVisit.set(v, idx));
		const tapStoreBuf =
			tapVisits.length > 0
				? makeBuf(device, tapVisits.length * H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "tap_store")
				: null;
		let tapReadBuf: GPUBuffer | null = null;
		let logitsReadBuf: GPUBuffer | null = null;
		const flipsBefore = this.caches.map((c) => [c.kFlip, c.vFlip, c.attnFlip, c.mlpFlip] as const);
		const mapOps: Promise<void>[] = [];
		let submitted = false;
		let readbackComplete = false;

		try {
		// Upload chunk token IDs
		const tokAb = new ArrayBuffer(align16(T * 4));
		new Uint32Array(tokAb, 0, T).set(tokens);
		device.queue.writeBuffer(this.tokenIdsBuf, 0, tokAb);

		this.arena.reset();
		const enc = device.createCommandEncoder();
		const pass = enc.beginComputePass(
			this.tsQuerySet
				? { timestampWrites: { querySet: this.tsQuerySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } }
				: undefined,
		);

		const u32Buf = (vals: number[]) => {
			const ab = new ArrayBuffer(align16(vals.length * 4));
			new Uint32Array(ab).set(vals);
			return this.arena.alloc(ab);
		};
		const dispatchCopy = (src: GPUBuffer, srcOffFloats: number, dst: GPUBuffer, dstOffFloats: number, count: number) => {
			const u = u32Buf([count, srcOffFloats, dstOffFloats, 0]);
			pass.setPipeline(this.glue.copy);
			pass.setBindGroup(
				0,
				device.createBindGroup({
					layout: this.glue.copy.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: u },
						{ binding: 1, resource: { buffer: src } },
						{ binding: 2, resource: { buffer: dst } },
					],
				}),
			);
			pass.dispatchWorkgroups(Math.ceil(count / 64), 1, 1);
		};
		const mixBuf = (u32s: Array<number>, f32s: Record<number, number>) => {
			const ab = new ArrayBuffer(align16(u32s.length * 4));
			const u = new Uint32Array(ab);
			const f = new Float32Array(ab);
			u.set(u32s);
			for (const [idx, val] of Object.entries(f32s)) f[Number(idx)] = val;
			return this.arena.alloc(ab);
		};

		const dispatchGemm = (w: GPUBuffer, x: GPUBuffer, xOff: number, y: GPUBuffer, M: number, K: number) => {
			const u = this.arena.alloc(bf16GemmParams(M, T, K));
			pass.setPipeline(this.prefillPipes.gemm);
			pass.setBindGroup(
				0,
				device.createBindGroup({
					layout: this.prefillPipes.gemm.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: u },
						{ binding: 1, resource: { buffer: w } },
						{ binding: 2, resource: { buffer: x, offset: xOff, size: T * K * 4 } },
						{ binding: 3, resource: { buffer: y } },
					],
				}),
			);
			pass.dispatchWorkgroups(Math.ceil(M / GEMM_BM), Math.ceil(T / GEMM_BN), 1);
		};

		const dispatchAttnRes = (
			curX: GPUBuffer,
			queries: GPUBuffer,
			outNormW: GPUBuffer,
			out: GPUBuffer,
			numBlocks: number,
			numQueries: number,
			blockOffset: number,
			applyOutNorm: boolean,
		) => {
			const u = mixBuf(
				[T, H, numBlocks, numQueries, blockOffset, sliceFloats, sliceFloats, applyOutNorm ? 1 : 0, 0, 0, 0, 0],
				{ 8: cfg.rmsNormEps, 9: 1 / Math.sqrt(H) },
			);
			pass.setPipeline(this.glue.attnRes);
			pass.setBindGroup(
				0,
				device.createBindGroup({
					layout: this.glue.attnRes.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: u },
						{ binding: 1, resource: { buffer: this.blockNormBuf } },
						{ binding: 2, resource: { buffer: curX } },
						{ binding: 3, resource: { buffer: queries } },
						{ binding: 4, resource: { buffer: outNormW } },
						{ binding: 5, resource: { buffer: out } },
					],
				}),
			);
			pass.dispatchWorkgroups(numQueries, T, 1);
		};

		const dispatchMsgGate = (
			hIn: GPUBuffer,
			downW: GPUBuffer,
			forgetW: GPUBuffer,
			gainW: GPUBuffer,
			normBf16: GPUBuffer,
			out: GPUBuffer,
			numGates: number,
			mGateBase: number,
			sharedH: boolean,
			sharedNorm: boolean,
		) => {
			const flags =
				(sharedH ? 1 : 0) |
				(sharedNorm ? 2 : 0) |
				(this.messageGateDownPolicy === "stored_bf16" ? 4 : 0);
			const u = mixBuf([T, H, cfg.gateRank, numGates, mGateBase, sliceFloats, flags, 0], { 7: cfg.rmsNormEps });
			pass.setPipeline(this.glue.msgGateNorm);
			pass.setBindGroup(
				0,
				device.createBindGroup({
					layout: this.glue.msgGateNorm.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: u },
						{ binding: 1, resource: { buffer: hIn } },
						{ binding: 2, resource: { buffer: this.passMsgBuf } },
						{ binding: 3, resource: { buffer: downW } },
						{ binding: 4, resource: { buffer: forgetW } },
						{ binding: 5, resource: { buffer: gainW } },
						{ binding: 6, resource: { buffer: normBf16 } },
						{ binding: 7, resource: { buffer: out } },
					],
				}),
			);
			pass.dispatchWorkgroups(numGates, T, 1);
		};

		// 1. Batched BF16 embedding gather + weighted RMSNorm -> xBuf
		{
			const u = mixBuf([T, H, 0, 0], { 2: cfg.rmsNormEps });
			pass.setPipeline(this.glue.embedNorm);
			pass.setBindGroup(
				0,
				device.createBindGroup({
					layout: this.glue.embedNorm.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: u },
						{ binding: 1, resource: { buffer: this.tokenIdsBuf } },
						{ binding: 2, resource: { buffer: this.embedW } },
						{ binding: 3, resource: { buffer: this.embedNormW } },
						{ binding: 4, resource: { buffer: this.xBuf } },
					],
				}),
			);
			pass.dispatchWorkgroups(1, T, 1);
		}

		let numBlocks = 0;
		let numPreBlocks = 0;
		let prevPassIdx = 0;
		const sconvWgY = Math.ceil(T / SCONV_TILE_T);
		const addWgX = Math.ceil((T * H) / 64);
		const moeMaxT = this.moe.maxTiles(T, topK, E);

		for (const step of this.schedule) {
			if (step.visit === cfg.loopStart) {
				dispatchCopy(this.xBuf, 0, this.preXBuf, 0, T * H);
				numPreBlocks = numBlocks;
			}
			if (step.passIdx > prevPassIdx) {
				const blockOffset = numPreBlocks + 1;
				const prevBlockCount = Math.max(0, numBlocks - blockOffset);
				dispatchAttnRes(
					this.xBuf,
					this.messageQueries,
					this.finalNormW,
					this.passMsgBuf,
					prevBlockCount,
					numLoop * 4,
					blockOffset,
					false,
				);
				dispatchCopy(this.preXBuf, 0, this.xBuf, 0, T * H);
				numBlocks = numPreBlocks;
				prevPassIdx = step.passIdx;
			}
			const tapSlot = tapSlotByVisit.get(step.visit);
			if (tapSlot !== undefined && tapStoreBuf) {
				dispatchCopy(this.xBuf, (T - 1) * H, tapStoreBuf, tapSlot * H, H);
			}

			const lw = this.layers[step.layerIdx]!;
			const cache = this.caches[step.cacheIdx]!;
			const hasMsgs = step.loopOffset >= 0 && prevPassIdx > 0;

			// 2. Attention input -> attnInBuf ([qIn, kIn, vIn] or shared [qIn])
			let kInOff = 0;
			let vInOff = 0;
			if (lw.attnQuery === null) {
				const u = mixBuf([T, H, 0, 0], { 2: cfg.rmsNormEps });
				pass.setPipeline(this.glue.rmsNorm);
				pass.setBindGroup(
					0,
					device.createBindGroup({
						layout: this.glue.rmsNorm.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: u },
							{ binding: 1, resource: { buffer: this.xBuf } },
							{ binding: 2, resource: { buffer: lw.attnNormF32 } },
							{ binding: 3, resource: { buffer: this.attnInBuf } },
						],
					}),
				);
				pass.dispatchWorkgroups(1, T, 1);
			} else if (!hasMsgs) {
				const Q = lw.isSliding ? 1 : 3;
				dispatchAttnRes(this.xBuf, lw.attnQuery, lw.attnNormF32, this.attnInBuf, numBlocks, Q, 0, true);
				if (!lw.isSliding) {
					kInOff = sliceBytes;
					vInOff = 2 * sliceBytes;
				}
			} else {
				const Q = lw.isSliding ? 1 : 3;
				dispatchAttnRes(this.xBuf, lw.attnQuery, lw.attnNormF32, this.attnMixBuf, numBlocks, Q, 0, false);
				dispatchMsgGate(
					this.attnMixBuf,
					lw.ctrl3Down!,
					lw.ctrl3Forget!,
					lw.ctrl3Gain!,
					lw.attnNormBf16,
					this.attnInBuf,
					3,
					step.loopOffset * 4,
					lw.isSliding,
					lw.isSliding,
				);
				kInOff = sliceBytes;
				vInOff = 2 * sliceBytes;
			}

			// 3. Attention BF16 GEMM projections
			dispatchGemm(lw.wq, this.attnInBuf, 0, this.qProjBuf, nQ, H);
			dispatchGemm(lw.wGate, this.attnInBuf, 0, this.gateProjBuf, nQ, H);
			dispatchGemm(lw.wr, this.attnInBuf, 0, this.rProjBuf, nR, H);
			dispatchGemm(lw.wSink, this.attnInBuf, 0, this.sinkProjBuf, cfg.numAttentionHeads, H);
			dispatchGemm(lw.wk, this.attnInBuf, kInOff, this.kProjBuf, nKV, H);
			dispatchGemm(lw.wv, this.attnInBuf, vInOff, this.vProjBuf, nKV, H);

			// 4. Batched KV short convolutions (with ping-pong 3-slot state handoff)
			const kvConvWgX = Math.ceil(nKV / 64);
			if (lw.isSliding) {
				const uKv = this.arena.alloc(prefillSconvParams(T, nKV, cfg.numKeyValueHeads, HEAD_DIM));
				const kInS = cache.kConv[cache.kFlip];
				const kOutS = cache.kConv[1 - cache.kFlip];
				pass.setPipeline(this.prefillPipes.staticSconv);
				pass.setBindGroup(
					0,
					device.createBindGroup({
						layout: this.prefillPipes.staticSconv.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: uKv },
							{ binding: 1, resource: { buffer: this.kProjBuf } },
							{ binding: 2, resource: { buffer: lw.kSconvStatic! } },
							{ binding: 3, resource: { buffer: kInS } },
							{ binding: 4, resource: { buffer: kOutS } },
							{ binding: 5, resource: { buffer: this.kConvOutBuf } },
						],
					}),
				);
				pass.dispatchWorkgroups(kvConvWgX, sconvWgY, 1);
				cache.kFlip = (1 - cache.kFlip) as 0 | 1;

				const vInS = cache.vConv[cache.vFlip];
				const vOutS = cache.vConv[1 - cache.vFlip];
				pass.setBindGroup(
					0,
					device.createBindGroup({
						layout: this.prefillPipes.staticSconv.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: uKv },
							{ binding: 1, resource: { buffer: this.vProjBuf } },
							{ binding: 2, resource: { buffer: lw.vSconvStatic! } },
							{ binding: 3, resource: { buffer: vInS } },
							{ binding: 4, resource: { buffer: vOutS } },
							{ binding: 5, resource: { buffer: this.vConvOutBuf } },
						],
					}),
				);
				pass.dispatchWorkgroups(kvConvWgX, sconvWgY, 1);
				cache.vFlip = (1 - cache.vFlip) as 0 | 1;
			} else {
				const dynM = cfg.numKeyValueHeads * cfg.sconvKernelSize;
				dispatchGemm(lw.kDynProj!, this.attnInBuf, kInOff, this.kDynBuf, dynM, H);
				dispatchGemm(lw.vDynProj!, this.attnInBuf, vInOff, this.vDynBuf, dynM, H);
				const uKv = this.arena.alloc(prefillSconvParams(T, nKV, cfg.numKeyValueHeads, HEAD_DIM));
				const kInS = cache.kConv[cache.kFlip];
				const kOutS = cache.kConv[1 - cache.kFlip];
				pass.setPipeline(this.prefillPipes.dynamicSconv);
				pass.setBindGroup(
					0,
					device.createBindGroup({
						layout: this.prefillPipes.dynamicSconv.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: uKv },
							{ binding: 1, resource: { buffer: this.kProjBuf } },
							{ binding: 2, resource: { buffer: lw.kDynStaticW! } },
							{ binding: 3, resource: { buffer: this.kDynBuf } },
							{ binding: 4, resource: { buffer: kInS } },
							{ binding: 5, resource: { buffer: kOutS } },
							{ binding: 6, resource: { buffer: this.kConvOutBuf } },
						],
					}),
				);
				pass.dispatchWorkgroups(kvConvWgX, sconvWgY, 1);
				cache.kFlip = (1 - cache.kFlip) as 0 | 1;

				const vInS = cache.vConv[cache.vFlip];
				const vOutS = cache.vConv[1 - cache.vFlip];
				pass.setBindGroup(
					0,
					device.createBindGroup({
						layout: this.prefillPipes.dynamicSconv.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: uKv },
							{ binding: 1, resource: { buffer: this.vProjBuf } },
							{ binding: 2, resource: { buffer: lw.vDynStaticW! } },
							{ binding: 3, resource: { buffer: this.vDynBuf } },
							{ binding: 4, resource: { buffer: vInS } },
							{ binding: 5, resource: { buffer: vOutS } },
							{ binding: 6, resource: { buffer: this.vConvOutBuf } },
						],
					}),
				);
				pass.dispatchWorkgroups(kvConvWgX, sconvWgY, 1);
				cache.vFlip = (1 - cache.vFlip) as 0 | 1;
			}

			// 5. Q/R L2-clip + per-position global log-scaling & K/V clip/norm + packed-f16 KV scatter
			const ring = lw.isSliding ? this.slidingRing : 0;
			{
				const uQR = mixBuf([T, cfg.numAttentionHeads, offset, lw.isSliding ? 0 : 1, 0, 0, 0, 0], {
					4: cfg.qkL2ClipThreshold,
					5: cfg.relL2ClipThreshold,
					6: cfg.logScalingAlpha,
					7: cfg.logScalingNFloor,
				});
				pass.setPipeline(this.glue.qrPrep);
				pass.setBindGroup(
					0,
					device.createBindGroup({
						layout: this.glue.qrPrep.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: uQR },
							{ binding: 1, resource: { buffer: this.qProjBuf } },
							{ binding: 2, resource: { buffer: this.rProjBuf } },
							{ binding: 3, resource: { buffer: lw.qScale } },
							{ binding: 4, resource: { buffer: lw.relScale } },
						],
					}),
				);
				pass.dispatchWorkgroups(cfg.numAttentionHeads, T, 1);

				const uKV = mixBuf([T, cfg.numKeyValueHeads, offset, ring, 0, 0, 0, 0], {
					4: cfg.qkL2ClipThreshold,
					5: cfg.rmsNormEps,
				});
				pass.setPipeline(this.glue.kvScatter);
				pass.setBindGroup(
					0,
					device.createBindGroup({
						layout: this.glue.kvScatter.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: uKV },
							{ binding: 1, resource: { buffer: this.kConvOutBuf } },
							{ binding: 2, resource: { buffer: this.vConvOutBuf } },
							{ binding: 3, resource: { buffer: cache.kvK } },
							{ binding: 4, resource: { buffer: cache.kvV } },
						],
					}),
				);
				pass.dispatchWorkgroups(cfg.numKeyValueHeads, T, 1);
			}

			// 6. Banded + sink + gated FlashAttention-2 prefill (landed inkling-prefill.ts)
			{
				const uAttn = this.arena.alloc(
					prefillAttentionParams({
						qLen: T,
						offset,
						numHeads: cfg.numAttentionHeads,
						kvHeads: cfg.numKeyValueHeads,
						window: lw.isSliding ? cfg.slidingWindowSize : 0,
						ring,
						relExtent: lw.isSliding ? cfg.slidingWindowSize : cfg.relExtent,
						useSink: true,
						useGate: true,
					}),
				);
				pass.setPipeline(this.prefillPipes.attention);
				pass.setBindGroup(
					0,
					device.createBindGroup({
						layout: this.prefillPipes.attention.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: uAttn },
							{ binding: 1, resource: { buffer: this.qProjBuf } },
							{ binding: 2, resource: { buffer: cache.kvK } },
							{ binding: 3, resource: { buffer: cache.kvV } },
							{ binding: 4, resource: { buffer: this.rProjBuf } },
							{ binding: 5, resource: { buffer: lw.relTable } },
							{ binding: 6, resource: { buffer: this.sinkProjBuf } },
							{ binding: 7, resource: { buffer: this.gateProjBuf } },
							{ binding: 8, resource: { buffer: this.attnOutBuf } },
						],
					}),
				);
				pass.dispatchWorkgroups(cfg.numAttentionHeads, Math.ceil(T / PREFILL_BQ), 1);
			}

			// 7. O-proj + post-attention static sconv + block boundary push / residual add -> resBuf
			dispatchGemm(lw.wo, this.attnOutBuf, 0, this.oProjBuf, H, nQ);
			{
				const uH = this.arena.alloc(prefillSconvParams(T, H, 1, H));
				const aInS = cache.attnConv[cache.attnFlip];
				const aOutS = cache.attnConv[1 - cache.attnFlip];
				pass.setPipeline(this.prefillPipes.staticSconv);
				pass.setBindGroup(
					0,
					device.createBindGroup({
						layout: this.prefillPipes.staticSconv.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: uH },
							{ binding: 1, resource: { buffer: this.oProjBuf } },
							{ binding: 2, resource: { buffer: lw.attnSconv } },
							{ binding: 3, resource: { buffer: aInS } },
							{ binding: 4, resource: { buffer: aOutS } },
							{ binding: 5, resource: { buffer: this.attnSconvOutBuf } },
						],
					}),
				);
				pass.dispatchWorkgroups(Math.ceil(H / 64), sconvWgY, 1);
				cache.attnFlip = (1 - cache.attnFlip) as 0 | 1;
			}
			if (step.isBoundary) {
				const uNC = mixBuf([T, H, numBlocks * sliceFloats, 0], { 3: cfg.rmsNormEps });
				pass.setPipeline(this.glue.normCopy);
				pass.setBindGroup(
					0,
					device.createBindGroup({
						layout: this.glue.normCopy.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: uNC },
							{ binding: 1, resource: { buffer: this.xBuf } },
							{ binding: 2, resource: { buffer: this.blockNormBuf } },
						],
					}),
				);
				pass.dispatchWorkgroups(1, T, 1);
				numBlocks++;
				dispatchCopy(this.attnSconvOutBuf, 0, this.resBuf, 0, T * H);
			} else {
				const uAdd = u32Buf([T * H, 0, 0, 0]);
				pass.setPipeline(this.glue.residualAdd);
				pass.setBindGroup(
					0,
					device.createBindGroup({
						layout: this.glue.residualAdd.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: uAdd },
							{ binding: 1, resource: { buffer: this.attnSconvOutBuf } },
							{ binding: 2, resource: { buffer: this.xBuf } },
							{ binding: 3, resource: { buffer: this.resBuf } },
						],
					}),
				);
				pass.dispatchWorkgroups(addWgX, 1, 1);
			}

			// 8. MLP input (AttnRes + optional MessageGate + RMSNorm) -> mlpInBuf
			if (!hasMsgs) {
				dispatchAttnRes(this.resBuf, lw.mlpQuery, lw.mlpNormF32, this.mlpInBuf, numBlocks, 1, 0, true);
			} else {
				dispatchAttnRes(this.resBuf, lw.mlpQuery, lw.mlpNormF32, this.mlpMixBuf, numBlocks, 1, 0, false);
				dispatchMsgGate(
					this.mlpMixBuf,
					lw.ctrlMlpDown!,
					lw.ctrlMlpForget!,
					lw.ctrlMlpGain!,
					lw.mlpNormBf16,
					this.mlpInBuf,
					1,
					step.loopOffset * 4 + 3,
					true,
					true,
				);
			}

			// 9. Batched Sigmoid+Bias Router -> grouped NVFP4/MXFP8 MoE -> post-MLP sconv + residual -> xBuf
			{
				const uRt = mixBuf([T, H, E, topK, 0, 0, 0, 0], { 4: cfg.routeScale });
				pass.setPipeline(this.glue.router);
				pass.setBindGroup(
					0,
					device.createBindGroup({
						layout: this.glue.router.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: uRt },
							{ binding: 1, resource: { buffer: this.mlpInBuf } },
							{ binding: 2, resource: { buffer: lw.gateWeight } },
							{ binding: 3, resource: { buffer: lw.gateBias } },
							{ binding: 4, resource: { buffer: this.routeIdsBuf } },
							{ binding: 5, resource: { buffer: this.routeWeightsBuf } },
						],
					}),
				);
				pass.dispatchWorkgroups(1, T, 1);

				const uPlan = this.arena.alloc(
					this.moe.planUniform(T, topK, E, this.moe.gateUpWorkgroupsX(I), this.moe.downWorkgroupsX(H)),
				);
				const uGU = this.arena.alloc(this.moe.moeDims(lw.mode, I, H, topK, moeMaxT));
				const uDN = this.arena.alloc(this.moe.moeDims(lw.mode, H, I, topK, moeMaxT));
				const uRed = this.arena.alloc(reduceTokensUniform(T, H, topK, false));

				pass.setPipeline(this.moe.pipelines.buildTiles);
				pass.setBindGroup(
					0,
					device.createBindGroup({
						layout: this.moe.pipelines.buildTiles.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: uPlan },
							{ binding: 1, resource: { buffer: this.routeIdsBuf } },
							{ binding: 2, resource: { buffer: this.moeTilesBuf } },
							{ binding: 3, resource: { buffer: this.moeIndGU } },
							{ binding: 4, resource: { buffer: this.moeIndDN } },
						],
					}),
				);
				pass.dispatchWorkgroups(1);

				const guPipe = lw.mode === "nvfp4" ? this.moe.pipelines.nvfp4GateUp : this.moe.pipelines.mxfp8GateUp;
				const guE: GPUBindGroupEntry[] = [
					{ binding: 0, resource: { buffer: lw.w13Data } },
					{ binding: 1, resource: { buffer: lw.w13Scales } },
					{ binding: 2, resource: { buffer: this.mlpInBuf } },
					{ binding: 3, resource: { buffer: this.moeActBuf } },
					{ binding: 4, resource: uGU },
					{ binding: 5, resource: { buffer: this.moeTilesBuf } },
				];
				if (lw.w13ExpertScales) guE.push({ binding: 6, resource: { buffer: lw.w13ExpertScales } });
				pass.setPipeline(guPipe);
				pass.setBindGroup(0, device.createBindGroup({ layout: guPipe.getBindGroupLayout(0), entries: guE }));
				pass.dispatchWorkgroupsIndirect(this.moeIndGU, 0);

				const dnPipe = lw.mode === "nvfp4" ? this.moe.pipelines.nvfp4Down : this.moe.pipelines.mxfp8Down;
				const dnE: GPUBindGroupEntry[] = [
					{ binding: 0, resource: { buffer: lw.w2Data } },
					{ binding: 1, resource: { buffer: lw.w2Scales } },
					{ binding: 2, resource: { buffer: this.moeActBuf } },
					{ binding: 3, resource: { buffer: this.moePairBuf } },
					{ binding: 4, resource: uDN },
					{ binding: 5, resource: { buffer: this.moeTilesBuf } },
					{ binding: 6, resource: { buffer: this.routeWeightsBuf } },
				];
				if (lw.w2ExpertScales) dnE.push({ binding: 7, resource: { buffer: lw.w2ExpertScales } });
				pass.setPipeline(dnPipe);
				pass.setBindGroup(0, device.createBindGroup({ layout: dnPipe.getBindGroupLayout(0), entries: dnE }));
				pass.dispatchWorkgroupsIndirect(this.moeIndDN, 0);

				pass.setPipeline(this.moe.pipelines.reduceTokens);
				pass.setBindGroup(
					0,
					device.createBindGroup({
						layout: this.moe.pipelines.reduceTokens.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: uRed },
							{ binding: 1, resource: { buffer: this.moePairBuf } },
							{ binding: 2, resource: { buffer: this.moeOutBuf } },
						],
					}),
				);
				pass.dispatchWorkgroups(Math.ceil(H / 64), T, 1);

				const uH = this.arena.alloc(prefillSconvParams(T, H, 1, H));
				const mInS = cache.mlpConv[cache.mlpFlip];
				const mOutS = cache.mlpConv[1 - cache.mlpFlip];
				pass.setPipeline(this.prefillPipes.staticSconv);
				pass.setBindGroup(
					0,
					device.createBindGroup({
						layout: this.prefillPipes.staticSconv.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: uH },
							{ binding: 1, resource: { buffer: this.moeOutBuf } },
							{ binding: 2, resource: { buffer: lw.mlpSconv } },
							{ binding: 3, resource: { buffer: mInS } },
							{ binding: 4, resource: { buffer: mOutS } },
							{ binding: 5, resource: { buffer: this.mlpSconvOutBuf } },
						],
					}),
				);
				pass.dispatchWorkgroups(Math.ceil(H / 64), sconvWgY, 1);
				cache.mlpFlip = (1 - cache.mlpFlip) as 0 | 1;

				const uAdd = u32Buf([T * H, 0, 0, 0]);
				pass.setPipeline(this.glue.residualAdd);
				pass.setBindGroup(
					0,
					device.createBindGroup({
						layout: this.glue.residualAdd.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: uAdd },
							{ binding: 1, resource: { buffer: this.mlpSconvOutBuf } },
							{ binding: 2, resource: { buffer: this.resBuf } },
							{ binding: 3, resource: { buffer: this.xBuf } },
						],
					}),
				);
				pass.dispatchWorkgroups(addWgX, 1, 1);
			}
		}

		// 10. Final AttnRes + RMSNorm + last-token unembed + softcap + argmax
		const finalTapSlot = tapSlotByVisit.get(totalV);
		if (computeLogits || finalTapSlot !== undefined) {
			dispatchAttnRes(this.xBuf, this.outputQuery, this.finalNormW, this.finalHiddenBuf, numBlocks, 1, 0, true);
			if (finalTapSlot !== undefined && tapStoreBuf) {
				dispatchCopy(this.finalHiddenBuf, (T - 1) * H, tapStoreBuf, finalTapSlot * H, H);
			}
			if (computeLogits) {
				const uUn = mixBuf([cfg.unpaddedVocabSize, H, (T - 1) * H, 0], { 3: cfg.finalLogitSoftcapping });
				pass.setPipeline(this.glue.unembedSoftcap);
				pass.setBindGroup(
					0,
					device.createBindGroup({
						layout: this.glue.unembedSoftcap.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: uUn },
							{ binding: 1, resource: { buffer: this.unembedW } },
							{ binding: 2, resource: { buffer: this.finalHiddenBuf } },
							{ binding: 3, resource: { buffer: this.logitsBuf } },
						],
					}),
				);
				pass.dispatchWorkgroups(Math.ceil(cfg.unpaddedVocabSize / 64), 1, 1);

				const uArg = u32Buf([cfg.unpaddedVocabSize, 0, 0, 0]);
				pass.setPipeline(this.glue.argmax);
				pass.setBindGroup(
					0,
					device.createBindGroup({
						layout: this.glue.argmax.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: uArg },
							{ binding: 1, resource: { buffer: this.logitsBuf } },
							{ binding: 2, resource: { buffer: this.nextTokenBuf } },
						],
					}),
				);
				pass.dispatchWorkgroups(1);
			}
		}

		pass.end();
		if (computeLogits) {
			enc.copyBufferToBuffer(this.nextTokenBuf, 0, this.nextTokenReadBuf, 0, 4);
			if (readLogits) {
				logitsReadBuf = makeBuf(device, cfg.unpaddedVocabSize * 4, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, "logits_rd");
				enc.copyBufferToBuffer(this.logitsBuf, 0, logitsReadBuf, 0, cfg.unpaddedVocabSize * 4);
			}
		}
		if (tapStoreBuf && tapVisits.length > 0) {
			tapReadBuf = makeBuf(device, tapVisits.length * H * 4, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, "tap_rd");
			enc.copyBufferToBuffer(tapStoreBuf, 0, tapReadBuf, 0, tapVisits.length * H * 4);
		}
		if (this.tsQuerySet && this.tsResolveBuf && this.tsReadBuf) {
			enc.resolveQuerySet(this.tsQuerySet, 0, 2, this.tsResolveBuf, 0);
			enc.copyBufferToBuffer(this.tsResolveBuf, 0, this.tsReadBuf, 0, 16);
		}

		this.arena.flush(device);
		device.queue.submit([enc.finish()]);
		submitted = true;
		this.position += T;

		let nextToken = 0;
		let logits: Float32Array | undefined;
		let taps: Map<number, Float32Array> | undefined;
		let gpuMs: number | null = null;

		if (computeLogits) mapOps.push(this.nextTokenReadBuf.mapAsync(GPUMapMode.READ));
		if (logitsReadBuf) mapOps.push(logitsReadBuf.mapAsync(GPUMapMode.READ));
		if (this.tsReadBuf) mapOps.push(this.tsReadBuf.mapAsync(GPUMapMode.READ));
		if (tapReadBuf) mapOps.push(tapReadBuf.mapAsync(GPUMapMode.READ));
		const mapped = await Promise.allSettled(mapOps);
		const rejected = mapped.find((r): r is PromiseRejectedResult => r.status === "rejected");
		if (rejected) throw rejected.reason;

		if (computeLogits) {
			nextToken = new Uint32Array(this.nextTokenReadBuf.getMappedRange(0, 4).slice(0))[0]!;
			this.nextTokenReadBuf.unmap();
		}
		if (logitsReadBuf) {
			logits = new Float32Array(logitsReadBuf.getMappedRange(0, cfg.unpaddedVocabSize * 4).slice(0));
			logitsReadBuf.unmap();
		}
		if (this.tsReadBuf) {
			const q = new BigUint64Array(this.tsReadBuf.getMappedRange(0, 16).slice(0));
			this.tsReadBuf.unmap();
			if (q[1]! > q[0]!) gpuMs = Number(q[1]! - q[0]!) / 1e6;
		}
		if (tapReadBuf && tapVisits.length > 0) {
			const raw = new Float32Array(tapReadBuf.getMappedRange(0, tapVisits.length * H * 4).slice(0));
			tapReadBuf.unmap();
			taps = new Map();
			for (let idx = 0; idx < tapVisits.length; idx++) {
				taps.set(tapVisits[idx]!, new Float32Array(raw.subarray(idx * H, (idx + 1) * H)));
			}
		}
		readbackComplete = true;
		return { nextToken, logits, taps, gpuMs };
		} finally {
			if (!submitted) {
				this.caches.forEach((c, i) => {
					[c.kFlip, c.vFlip, c.attnFlip, c.mlpFlip] = flipsBefore[i]!;
				});
			} else if (!readbackComplete) {
				// Settle all mappings before reuse, even if one rejected before its siblings completed.
				await Promise.allSettled(mapOps);
				await device.queue.onSubmittedWorkDone().catch(() => {});
			}
			for (const b of [this.nextTokenReadBuf, this.tsReadBuf, logitsReadBuf, tapReadBuf]) {
				if (b && b.mapState !== "unmapped") b.unmap();
			}
			logitsReadBuf?.destroy();
			tapReadBuf?.destroy();
			tapStoreBuf?.destroy();
		}
	}
}

export { RMS_NORM_EPS };
