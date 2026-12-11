// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// R.6 Research Prototype: Qwen4-35B-A3B (`Qwen/Qwen4-35B-A3B @ 849378c8db0d`) Browser WebGPU Feasibility.
//   1. Exact published 33-shard parameter & VRAM/bandwidth budget calculator (Q4_G64, Q3/IQ3, Q2_K vs Inkling 2 Mini).
//   2. Exact Gated DeltaNet (GDN) recurrent-step WGSL compute shaders (f32 & packed-f16 state, 2:1 GQA head broadcast,
//      L2-normalized Q/K, exp(-exp(A_log)*softplus(a+dt_bias)) decay, delta-rule state update) + FP64 CPU reference.
//   3. Zero-dependency OPFS random-row Engram lookup protocol helpers (SyncAccessHandle worker + File.slice fallback).
//   4. Research-only source-pinned resident Engram gather (u32-pair 64-bit hash WGSL + exact CPU oracle and fit gate).

export const QWEN4_HF_REPO = "Qwen/Qwen4-35B-A3B";
export const QWEN4_HF_COMMIT = "849378c8db0d4537b7c6731738147378729d8920";

/** Exact published architecture parameters from `Qwen/Qwen4-35B-A3B @ 849378c8db0d` `config.json`. */
export const QWEN4_CONFIG = {
	hiddenSize: 2048,
	numLayers: 40,
	numLinearLayers: 30, // 3:1 hybrid ratio (10 blocks x [3 Gated DeltaNet + 1 QSA])
	numSparseAttnLayers: 10,
	gdnNumKeyHeads: 16,
	gdnNumValueHeads: 32,
	gdnKeyHeadDim: 128,
	gdnValueHeadDim: 128,
	gdnConvKernel: 4,
	qsaNumHeads: 16,
	qsaNumKvHeads: 2,
	qsaHeadDim: 256,
	qsaIndexerBudget: 2048,
	numExperts: 256,
	numExpertsPerTok: 8,
	moeIntermediateSize: 512,
	sharedExpertIntermediateSize: 512,
	vocabSize: 248320,
	maxPositionEmbeddings: 1_048_576,
	hcCount: 4,
	hcLowrank: 256,
	// Layer-1 (1-based Layer 2) Engram / Per-Layer Embedding (PLE) N-gram table
	ngramSize: 3, // bigrams + trigrams -> 2 orders
	headsPerNgram: 8, // 2 x 8 = 16 random row lookups per token
	engramLookupsPerToken: 16,
	engramRowDim: 128, // 16 x 128 = 2048 = ple_embed_dim
	engramShards: 128,
	engramRowsPerShard: 1_250_028,
	mtpNumLayers: 1,
} as const;

/** Exact tensor parameter counts audited across all 33 safetensors headers of `Qwen/Qwen4-35B-A3B @ 849378c8db0d`. */
export const QWEN4_PUBLISHED_PARAMS = {
	moeExperts: 32_212_254_720, // 80 tensors: 40 x ([256,1024,2048] + [256,2048,512])
	engramTables: 20_480_458_752, // 130 tensors: 128 x [1250028,128] + multipliers/meta
	gdnLinearAttn: 1_011_515_392, // 270 tensors (30 Gated DeltaNet layers)
	mtp: 858_690_048, // 31 tensors (1 full-attn MoE MTP layer)
	lmHead: 508_559_360, // [248320, 2048]
	embedTokens: 508_559_360, // [248320, 2048]
	hyperConnections: 343_146_496, // 323 tensors (hc_count=4 mixers)
	qsaFullAttn: 285_605_888, // 90 tensors (10 QSA layers + sparse indexers)
	sharedExpert: 125_911_040, // 160 tensors (40 layers)
	engramProj: 20_992_000, // 7 tensors (Layer 1 PLE projections)
	moeRouter: 20_971_520, // 40 x [256, 2048]
	visionTower: 446_597_167, // 333 tensors (skipped in text-only mode)
} as const;

export interface Qwen4BudgetProfile {
	name: string;
	expertBpw: number;
	denseBpw: number;
	lmHeadBpw: number;
	offloadEngramToOpfs: boolean;
	offloadEmbedToOpfs: boolean;
	includeMtp: boolean;
	gdnStatePrecision: "f32" | "f16";
	contextLen: number;
	vramWeightsGB: number;
	vramStateAndKvGB: number;
	vramTotalGB: number;
	opfsStreamedGB: number;
	activeDramReadGBPerTok: number;
	engramReadBytesPerTok: number;
	fits16GBLaptop: boolean; // <= 11.5 GB safe WebGPU ceiling on 16 GB unified-RAM laptop
	fits24GiBChromeCap: boolean; // <= 22.5 GB safe multi-buffer ceiling under Chrome/Dawn 24 GiB envelope
	fits32GBMac: boolean; // <= 24.0 GB
	fits128GBM5Max: boolean;
}

/** Exact bytes/weight for Uncommons block-64 formats (G=64 + 4B f16 scale/min metadata). */
export const FORMAT_BYTES_PER_WEIGHT = {
	bf16: 2.0,
	q8_g64: 1.0625, // 68 B / 64 wts (8.5 bpw)
	q6_g64: 0.8125, // 52 B / 64 wts (6.5 bpw)
	q4_g64: 0.5625, // 36 B / 64 wts (4.5 bpw)
	q3_iq3: 0.4375, // ~3.5 bpw (IQ3_M / Q3_K_M)
	q2_iq2: 0.3125, // ~2.5 bpw (IQ2_XS / Q2_K)
} as const;

export function computeQwen4Budget(opts: {
	name: string;
	expertBytesPerWt: number;
	denseBytesPerWt: number;
	lmHeadBytesPerWt: number;
	engramBytesPerWt: number;
	offloadEngramToOpfs: boolean;
	offloadEmbedToOpfs: boolean;
	includeMtp: boolean;
	gdnStatePrecision: "f32" | "f16";
	contextLen: number;
}): Qwen4BudgetProfile {
	const P = QWEN4_PUBLISHED_PARAMS;
	const C = QWEN4_CONFIG;

	const moeBytes = P.moeExperts * opts.expertBytesPerWt;
	const denseBytes = (P.gdnLinearAttn + P.qsaFullAttn + P.sharedExpert + P.hyperConnections) * opts.denseBytesPerWt;
	const smallBf16Bytes = (P.moeRouter + P.engramProj) * 2;
	const lmHeadBytes = P.lmHead * opts.lmHeadBytesPerWt;
	const embedBytes = P.embedTokens * opts.denseBytesPerWt;
	const mtpBytes = opts.includeMtp ? P.mtp * opts.expertBytesPerWt : 0;
	const engramBytes = P.engramTables * opts.engramBytesPerWt;

	const vramWeightsBytes =
		moeBytes +
		denseBytes +
		smallBf16Bytes +
		lmHeadBytes +
		(opts.offloadEmbedToOpfs ? 0 : embedBytes) +
		(opts.offloadEngramToOpfs ? 0 : engramBytes) +
		mtpBytes;

	const opfsStreamedBytes = (opts.offloadEngramToOpfs ? engramBytes : 0) + (opts.offloadEmbedToOpfs ? embedBytes : 0);

	// State & KV cache:
	// - 30 Gated DeltaNet layers: 30 * 32 * 128 * 128 * (4B f32 or 2B f16) — O(1) constant at 1M context!
	// - 10 QSA layers: 10 * 2 (K+V) * 2 kv_heads * 256 head_dim * contextLen * 2B (f16)
	// - Plus ~0.35 GB activations/scratch/short-conv state
	const gdnElemBytes = opts.gdnStatePrecision === "f32" ? 4 : 2;
	const gdnStateBytes = C.numLinearLayers * C.gdnNumValueHeads * C.gdnKeyHeadDim * C.gdnValueHeadDim * gdnElemBytes;
	const qsaKvBytes = C.numSparseAttnLayers * 2 * C.qsaNumKvHeads * C.qsaHeadDim * opts.contextLen * 2;
	const scratchBytes = 350 * 1e6;
	const vramStateAndKvBytes = gdnStateBytes + qsaKvBytes + scratchBytes;

	// Per-token active DRAM reads:
	// - Active MoE: 40 * 8 routed experts * 3 * 2048 * 512 = 1.0066B params
	// - Dense projections + shared experts + HC + routers + lm_head = 2.317B params
	// - GDN state read+write (2x stateBytes) + QSA sparse KV read (min(contextLen, 2048) tokens!)
	const activeMoeParams = C.numLayers * C.numExpertsPerTok * 3 * C.hiddenSize * C.moeIntermediateSize;
	const activeQsaTokens = Math.min(opts.contextLen, C.qsaIndexerBudget);
	const qsaActiveKvRead = C.numSparseAttnLayers * 2 * C.qsaNumKvHeads * C.qsaHeadDim * activeQsaTokens * 2;
	const activeDramBytes =
		activeMoeParams * opts.expertBytesPerWt +
		denseBytes +
		smallBf16Bytes +
		lmHeadBytes +
		2 * gdnStateBytes +
		qsaActiveKvRead;

	const engramReadBytesPerTok = Math.round(C.engramLookupsPerToken * C.engramRowDim * opts.engramBytesPerWt);

	const vramWeightsGB = vramWeightsBytes / 1e9;
	const vramStateAndKvGB = vramStateAndKvBytes / 1e9;
	const vramTotalGB = vramWeightsGB + vramStateAndKvGB;

	return {
		name: opts.name,
		expertBpw: opts.expertBytesPerWt * 8,
		denseBpw: opts.denseBytesPerWt * 8,
		lmHeadBpw: opts.lmHeadBytesPerWt * 8,
		offloadEngramToOpfs: opts.offloadEngramToOpfs,
		offloadEmbedToOpfs: opts.offloadEmbedToOpfs,
		includeMtp: opts.includeMtp,
		gdnStatePrecision: opts.gdnStatePrecision,
		contextLen: opts.contextLen,
		vramWeightsGB,
		vramStateAndKvGB,
		vramTotalGB,
		opfsStreamedGB: opfsStreamedBytes / 1e9,
		activeDramReadGBPerTok: activeDramBytes / 1e9,
		engramReadBytesPerTok,
		fits16GBLaptop: vramTotalGB <= 11.5,
		fits24GiBChromeCap: vramTotalGB <= 22.5,
		fits32GBMac: vramTotalGB <= 24.0,
		fits128GBM5Max: vramTotalGB <= 96.0,
	};
}

export function buildStandardQwen4Profiles(contextLen = 32768): Qwen4BudgetProfile[] {
	return [
		computeQwen4Budget({
			name: "Qwen4 Q4_G64 (OPFS Engram + MTP, f32 GDN)",
			expertBytesPerWt: FORMAT_BYTES_PER_WEIGHT.q4_g64,
			denseBytesPerWt: FORMAT_BYTES_PER_WEIGHT.q4_g64,
			lmHeadBytesPerWt: FORMAT_BYTES_PER_WEIGHT.q8_g64,
			engramBytesPerWt: FORMAT_BYTES_PER_WEIGHT.q4_g64,
			offloadEngramToOpfs: true,
			offloadEmbedToOpfs: true,
			includeMtp: true,
			gdnStatePrecision: "f32",
			contextLen,
		}),
		computeQwen4Budget({
			name: "Qwen4 Q3/IQ3 (OPFS Engram + Embed + MTP, f32 GDN)",
			expertBytesPerWt: FORMAT_BYTES_PER_WEIGHT.q3_iq3,
			denseBytesPerWt: FORMAT_BYTES_PER_WEIGHT.q4_g64,
			lmHeadBytesPerWt: FORMAT_BYTES_PER_WEIGHT.q6_g64,
			engramBytesPerWt: FORMAT_BYTES_PER_WEIGHT.q4_g64,
			offloadEngramToOpfs: true,
			offloadEmbedToOpfs: true,
			includeMtp: true,
			gdnStatePrecision: "f32",
			contextLen,
		}),
		computeQwen4Budget({
			name: "Qwen4 IQ2_XS/Q2_K (16 GB Laptop Fit, OPFS Engram+Embed)",
			expertBytesPerWt: FORMAT_BYTES_PER_WEIGHT.q2_iq2,
			denseBytesPerWt: FORMAT_BYTES_PER_WEIGHT.q4_g64,
			lmHeadBytesPerWt: FORMAT_BYTES_PER_WEIGHT.q4_g64,
			engramBytesPerWt: FORMAT_BYTES_PER_WEIGHT.q4_g64,
			offloadEngramToOpfs: true,
			offloadEmbedToOpfs: true,
			includeMtp: false,
			gdnStatePrecision: "f16",
			contextLen: 8192,
		}),
		computeQwen4Budget({
			name: "Qwen4 Q4_G64 All-In-VRAM (No OPFS Offload)",
			expertBytesPerWt: FORMAT_BYTES_PER_WEIGHT.q4_g64,
			denseBytesPerWt: FORMAT_BYTES_PER_WEIGHT.q4_g64,
			lmHeadBytesPerWt: FORMAT_BYTES_PER_WEIGHT.q8_g64,
			engramBytesPerWt: FORMAT_BYTES_PER_WEIGHT.q4_g64,
			offloadEngramToOpfs: false,
			offloadEmbedToOpfs: false,
			includeMtp: true,
			gdnStatePrecision: "f32",
			contextLen,
		}),
	];
}

// ---------------------------------------------------------------------------
// 2. Gated DeltaNet Recurrent Step WGSL Kernel (f32 & packed-f16 state)
// ---------------------------------------------------------------------------

export type GdnStateFormat = "f32" | "f16";

export interface GdnStepConfig {
	numKeyHeads: number; // 16 in Qwen4-35B-A3B
	numValueHeads: number; // 32 in Qwen4-35B-A3B (2:1 GQA head broadcast)
	headDim: number; // 128 in Qwen4-35B-A3B
	eps?: number;
}

export function validateGdnConfig(cfg: GdnStepConfig): void {
	if (!Number.isInteger(cfg.numKeyHeads) || cfg.numKeyHeads < 1) throw new RangeError("numKeyHeads >= 1");
	if (!Number.isInteger(cfg.numValueHeads) || cfg.numValueHeads < cfg.numKeyHeads || cfg.numValueHeads % cfg.numKeyHeads !== 0) {
		throw new RangeError("numValueHeads must be a positive multiple of numKeyHeads");
	}
	if (cfg.headDim !== 128) throw new RangeError("Gated DeltaNet probe supports exact Qwen4 headDim=128");
}

/** Uniform buffer (32 bytes): numKeyHeads, numValueHeads, headDim, layerOffset, eps. */
export function gdnStepParams(cfg: GdnStepConfig, stateLayerOffsetElems = 0): ArrayBuffer {
	validateGdnConfig(cfg);
	if (!Number.isInteger(stateLayerOffsetElems) || stateLayerOffsetElems < 0) {
		throw new RangeError("stateLayerOffsetElems must be >= 0");
	}
	const ab = new ArrayBuffer(32);
	new Uint32Array(ab, 0, 4).set([cfg.numKeyHeads, cfg.numValueHeads, cfg.headDim, stateLayerOffsetElems]);
	new Float32Array(ab, 16, 1)[0] = cfg.eps ?? 1e-6;
	return ab;
}

/**
 * Exact Gated DeltaNet single-token recurrent decode WGSL kernel (`d_k = d_v = 128`, 2:1 GQA broadcast).
 *   - `format="f32"`: `@workgroup_size(128)` — 1 thread per `v` column (`128 x 4B = 512B` coalesced stride per `k`).
 *   - `format="f16"`: `@workgroup_size(64)` — 1 thread per 2 packed `f16` `v` columns (`64 x 4B = 256B` coalesced stride).
 *   - Zero subgroup dependency (portable across all WebGPU adapters; 6 storage buffers <= WebGPU minimum 8):
 *       0 params, 1 Q [nkh*128], 2 K [nkh*128], 3 V [nvh*128], 4 GateParams [nvh*4: a, b, A_log, dt_bias],
 *       5 State [layers * nvh * 128 * (128 f32 | 64 u32-packed-f16)], 6 Out [nvh*128].
 */
export function qwen4GatedDeltaNetWGSL(format: GdnStateFormat = "f32"): string {
	const commonHeader = /* wgsl */ `
struct GdnParams {
	numKeyHeads: u32,
	numValueHeads: u32,
	headDim: u32,
	stateBase: u32,
	eps: f32,
	_p0: u32,
	_p1: u32,
	_p2: u32,
}
@group(0) @binding(0) var<uniform> p: GdnParams;
@group(0) @binding(1) var<storage, read> Q: array<f32>;
@group(0) @binding(2) var<storage, read> K: array<f32>;
@group(0) @binding(3) var<storage, read> V: array<f32>;
@group(0) @binding(4) var<storage, read> Gates: array<vec4<f32>>; // (a, b, A_log, dt_bias) per vHead
`;

	if (format === "f32") {
		return /* wgsl */ `${commonHeader}
@group(0) @binding(5) var<storage, read_write> State: array<f32>;
@group(0) @binding(6) var<storage, read_write> Out: array<f32>;

var<workgroup> sh_q: array<f32, 128>;
var<workgroup> sh_k: array<f32, 128>;
var<workgroup> sh_nq: array<f32, 128>;
var<workgroup> sh_nk: array<f32, 128>;
var<workgroup> sh_alpha: f32;
var<workgroup> sh_beta: f32;

fn softplus(x: f32) -> f32 {
	return select(x + log(1.0 + exp(-x)), log(1.0 + exp(x)), x < 20.0);
}

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
	let vh = wg.x;
	if (vh >= p.numValueHeads) { return; }
	let groupRatio = p.numValueHeads / p.numKeyHeads;
	let kh = vh / groupRatio;

	let qv = Q[kh * 128u + tid];
	let kv = K[kh * 128u + tid];
	sh_q[tid] = qv;
	sh_k[tid] = kv;
	sh_nq[tid] = qv * qv;
	sh_nk[tid] = kv * kv;
	workgroupBarrier();

	for (var st = 64u; st > 0u; st >>= 1u) {
		if (tid < st) {
			sh_nq[tid] += sh_nq[tid + st];
			sh_nk[tid] += sh_nk[tid + st];
		}
		workgroupBarrier();
	}
	if (tid == 0u) {
		let g = Gates[vh];
		let dt = softplus(g.x + g.w);
		sh_alpha = exp(-exp(g.z) * dt);
		sh_beta = 1.0 / (1.0 + exp(-g.y));
	}
	let invQ = inverseSqrt(sh_nq[0] + p.eps);
	let invK = inverseSqrt(sh_nk[0] + p.eps);
	// L2-normalized q is also scaled by 1/sqrt(d_k) = 1/sqrt(128), as in the standard gated delta rule.
	sh_q[tid] = qv * invQ * 0.08838834764831845;
	sh_k[tid] = kv * invK;
	workgroupBarrier();

	let alpha = sh_alpha;
	let beta = sh_beta;
	let headBase = p.stateBase + vh * 16384u;

	// Pass 1: v_hat[tid] = sum_k (alpha * S[k, tid]) * k_norm[k]
	var vHat = 0.0;
	for (var k = 0u; k < 128u; k++) {
		vHat += State[headBase + k * 128u + tid] * sh_k[k];
	}
	vHat *= alpha;
	let delta = beta * (V[vh * 128u + tid] - vHat);

	// Pass 2: S_new[k, tid] = alpha * S[k, tid] + k_norm[k] * delta; o[tid] = sum_k S_new[k, tid] * q_norm[k]
	var outAcc = 0.0;
	for (var k = 0u; k < 128u; k++) {
		let idx = headBase + k * 128u + tid;
		let sNew = alpha * State[idx] + sh_k[k] * delta;
		State[idx] = sNew;
		outAcc += sNew * sh_q[k];
	}
	Out[vh * 128u + tid] = outAcc;
}`;
	}

	// Packed f16 state variant: 64 threads/WG, each owns 2 adjacent v columns via pack2x16float/unpack2x16float.
	return /* wgsl */ `${commonHeader}
@group(0) @binding(5) var<storage, read_write> State: array<u32>;
@group(0) @binding(6) var<storage, read_write> Out: array<f32>;

var<workgroup> sh_q: array<f32, 128>;
var<workgroup> sh_k: array<f32, 128>;
var<workgroup> sh_nq: array<f32, 64>;
var<workgroup> sh_nk: array<f32, 64>;
var<workgroup> sh_alpha: f32;
var<workgroup> sh_beta: f32;

fn softplus(x: f32) -> f32 {
	return select(x + log(1.0 + exp(-x)), log(1.0 + exp(x)), x < 20.0);
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
	let vh = wg.x;
	if (vh >= p.numValueHeads) { return; }
	let groupRatio = p.numValueHeads / p.numKeyHeads;
	let kh = vh / groupRatio;

	let c0 = tid * 2u;
	let c1 = c0 + 1u;
	let q0 = Q[kh * 128u + c0]; let q1 = Q[kh * 128u + c1];
	let k0 = K[kh * 128u + c0]; let k1 = K[kh * 128u + c1];
	sh_nq[tid] = q0 * q0 + q1 * q1;
	sh_nk[tid] = k0 * k0 + k1 * k1;
	workgroupBarrier();

	for (var st = 32u; st > 0u; st >>= 1u) {
		if (tid < st) {
			sh_nq[tid] += sh_nq[tid + st];
			sh_nk[tid] += sh_nk[tid + st];
		}
		workgroupBarrier();
	}
	if (tid == 0u) {
		let g = Gates[vh];
		let dt = softplus(g.x + g.w);
		sh_alpha = exp(-exp(g.z) * dt);
		sh_beta = 1.0 / (1.0 + exp(-g.y));
	}
	let invQ = inverseSqrt(sh_nq[0] + p.eps);
	let invK = inverseSqrt(sh_nk[0] + p.eps);
	let qScale = invQ * 0.08838834764831845; // L2 norm then 1/sqrt(d_k)
	sh_q[c0] = q0 * qScale; sh_q[c1] = q1 * qScale;
	sh_k[c0] = k0 * invK; sh_k[c1] = k1 * invK;
	workgroupBarrier();

	let alpha = sh_alpha;
	let beta = sh_beta;
	let headBase = p.stateBase + vh * 8192u; // 128 * 64 packed u32 words per head

	var vHat = vec2<f32>(0.0, 0.0);
	for (var k = 0u; k < 128u; k++) {
		vHat += unpack2x16float(State[headBase + k * 64u + tid]) * sh_k[k];
	}
	vHat *= alpha;
	let vIn = vec2<f32>(V[vh * 128u + c0], V[vh * 128u + c1]);
	let delta = beta * (vIn - vHat);

	var outAcc = vec2<f32>(0.0, 0.0);
	for (var k = 0u; k < 128u; k++) {
		let idx = headBase + k * 64u + tid;
		let sNew = alpha * unpack2x16float(State[idx]) + sh_k[k] * delta;
		State[idx] = pack2x16float(sNew);
		outAcc += sNew * sh_q[k];
	}
	Out[vh * 128u + c0] = outAcc.x;
	Out[vh * 128u + c1] = outAcc.y;
}`;
}

export interface GdnPipelines {
	f32: GPUComputePipeline;
	f16: GPUComputePipeline;
}

export function createGdnPipelines(device: GPUDevice): GdnPipelines {
	const make = (label: string, code: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
		});
	return {
		f32: make("qwen4_gdn_step_f32", qwen4GatedDeltaNetWGSL("f32")),
		f16: make("qwen4_gdn_step_f16", qwen4GatedDeltaNetWGSL("f16")),
	};
}

/** Exact FP64 CPU reference for one Gated DeltaNet recurrent step (updates `state` in place). */
export function referenceGatedDeltaNetStep(
	cfg: GdnStepConfig,
	q: Float32Array,
	k: Float32Array,
	v: Float32Array,
	gates: Float32Array, // [numValueHeads * 4]: (a, b, A_log, dt_bias)
	state: Float32Array, // [numValueHeads * headDim * headDim], modified in place
): Float32Array {
	validateGdnConfig(cfg);
	const D = cfg.headDim;
	const eps = cfg.eps ?? 1e-6;
	const groupRatio = cfg.numValueHeads / cfg.numKeyHeads;
	const out = new Float32Array(cfg.numValueHeads * D);
	const qNorm = new Float64Array(D);
	const kNorm = new Float64Array(D);

	for (let vh = 0; vh < cfg.numValueHeads; vh++) {
		const kh = Math.floor(vh / groupRatio);
		let nq = 0;
		let nk = 0;
		for (let i = 0; i < D; i++) {
			const qv = q[kh * D + i]!;
			const kv = k[kh * D + i]!;
			nq += qv * qv;
			nk += kv * kv;
		}
		const invQ = 1 / Math.sqrt(nq + eps);
		const invK = 1 / Math.sqrt(nk + eps);
		for (let i = 0; i < D; i++) {
			qNorm[i] = (q[kh * D + i]! * invQ) / Math.sqrt(D);
			kNorm[i] = k[kh * D + i]! * invK;
		}

		const a = gates[vh * 4]!;
		const b = gates[vh * 4 + 1]!;
		const aLog = gates[vh * 4 + 2]!;
		const dtBias = gates[vh * 4 + 3]!;
		const x = a + dtBias;
		const dt = x < 20 ? Math.log(1 + Math.exp(x)) : x + Math.log(1 + Math.exp(-x));
		const alpha = Math.exp(-Math.exp(aLog) * dt);
		const beta = 1 / (1 + Math.exp(-b));

		const headBase = vh * D * D;
		for (let col = 0; col < D; col++) {
			let vHat = 0;
			for (let row = 0; row < D; row++) {
				vHat += state[headBase + row * D + col]! * kNorm[row]!;
			}
			vHat *= alpha;
			const delta = beta * (v[vh * D + col]! - vHat);
			let acc = 0;
			for (let row = 0; row < D; row++) {
				const idx = headBase + row * D + col;
				const sNew = alpha * state[idx]! + kNorm[row]! * delta;
				state[idx] = sNew;
				acc += sNew * qNorm[row]!;
			}
			out[vh * D + col] = acc;
		}
	}
	return out;
}

// ---------------------------------------------------------------------------
// 3. Deterministic OPFS Engram Row Stamp Helpers (Integrity Verification)
// ---------------------------------------------------------------------------

/** Exact 4-byte deterministic stamp for `(shardIdx, slotIdx)` to verify zero-corruption OPFS random reads. */
export function engramSlotStamp(shardIdx: number, slotIdx: number): number {
	let h = ((shardIdx * 0x9e3779b1) ^ (slotIdx * 0x85ebca6b) ^ 0x517cc1b7) >>> 0;
	h = Math.imul(h ^ (h >>> 16), 0x7feb352d) >>> 0;
	return (h ^ (h >>> 15)) >>> 0;
}

/** Qwen4 Engram row byte widths across quantization formats (`128` elements/row). */
export const QWEN4_ENGRAM_ROW_BYTES = {
	q4_g64: 72, // 2 x 36 B (64-wt Q4_G64 groups) -> 16 rows = 1,152 B/token
	q8_g64: 136, // 2 x 68 B (64-wt Q8_G64 groups) -> 16 rows = 2,176 B/token
	bf16: 256, // 128 x 2 B -> 16 rows = 4,096 B/token
} as const;

// ---------------------------------------------------------------------------
// 4. Research-only resident Engram gather (affine/raw ngram_table.bin rows)
// ---------------------------------------------------------------------------

export const QWEN4_ENGRAM_MLX_SERVE_COMMIT = "53f26289875acae7577062416e334115b7d53275";
export const QWEN4_ENGRAM_HEADROOM_BYTES = 16 * 1024 ** 3;
const QWEN4_ENGRAM_MAX_VOCAB = 1 << 28;
const QWEN4_ENGRAM_MAX_HEADS = 32; // Each parameter table has 32 slots.
const QWEN4_ENGRAM_PARAM_WORDS = 96;

export interface Qwen4EngramHash {
	numHeads: number;
	headsPerNgram: number;
	ngramSize: number;
	eos: number;
	multipliers: readonly bigint[];
	vocab: readonly number[];
	offsets: readonly number[];
}

export interface Qwen4EngramTable {
	data: Uint8Array;
	rows: number;
	dim: number;
	bits: 2 | 3 | 4 | 5 | 6 | 8 | 16;
	groupSize: number;
	weightCols: number;
	scaleCols: number;
	weightOffset: number;
	scaleOffset: number;
	biasOffset: number;
	weightScale?: number;
}

export interface Qwen4EngramDispatchPlan {
	batchSize: number;
	seqLen: number;
	rowCount: number;
	outputPairs: number;
	outputBytes: number;
	workgroups: number;
}

function validateQwen4EngramHeadCount(numHeads: number): void {
	if (!Number.isInteger(numHeads) || numHeads < 1 || numHeads > QWEN4_ENGRAM_MAX_HEADS) {
		throw new RangeError(`numHeads must be 1..${QWEN4_ENGRAM_MAX_HEADS}`);
	}
}

function validateQwen4Engram(hash: Qwen4EngramHash, table: Qwen4EngramTable): void {
	validateQwen4EngramHeadCount(hash.numHeads);
	if (!Number.isInteger(hash.ngramSize) || hash.ngramSize < 2 || hash.ngramSize > 8) throw new RangeError("ngramSize must be 2..8");
	if (!Number.isInteger(hash.headsPerNgram) || hash.headsPerNgram < 1) throw new RangeError("headsPerNgram must be positive");
	if (hash.numHeads !== (hash.ngramSize - 1) * hash.headsPerNgram) throw new RangeError("numHeads does not match n-gram geometry");
	if (hash.multipliers.length < hash.ngramSize || hash.vocab.length < hash.numHeads || hash.offsets.length < hash.numHeads) {
		throw new RangeError("hash parameter arrays are too short");
	}
	if (!Number.isInteger(hash.eos) || hash.eos < 0 || hash.eos > 0xffffffff) throw new RangeError("eos must be u32");
	for (let i = 0; i < hash.ngramSize; i++) {
		const m = hash.multipliers[i]!;
		if (m < 0n || m > 0x7fffffffffffffffn) throw new RangeError("multipliers must be positive signed 64-bit values");
	}
	for (let h = 0; h < hash.numHeads; h++) {
		const vocab = hash.vocab[h]!;
		const offset = hash.offsets[h]!;
		if (!Number.isInteger(vocab) || vocab < 1 || vocab > QWEN4_ENGRAM_MAX_VOCAB) throw new RangeError("vocab must be 1..2^28");
		if (!Number.isInteger(offset) || offset < 0 || offset > 0xffffffff || offset + vocab > table.rows) {
			throw new RangeError("hash row range exceeds the table");
		}
	}
	if (!Number.isInteger(table.rows) || table.rows < 1 || table.rows > 0xffffffff) throw new RangeError("rows must be 1..2^32-1");
	if (!Number.isInteger(table.dim) || table.dim < 2 || table.dim % 2 !== 0) throw new RangeError("dim must be positive and even");
	if (![2, 3, 4, 5, 6, 8, 16].includes(table.bits)) throw new RangeError("unsupported row width");
	for (const off of [table.weightOffset, table.scaleOffset, table.biasOffset]) {
		if (!Number.isSafeInteger(off) || off < 0 || off > 0xffffffff) throw new RangeError("table offsets must be u32");
	}
	if (table.data.byteLength > 0xffffffff) throw new RangeError("WGSL table bindings cannot exceed 4 GiB");
	if (table.bits === 16) {
		if (table.weightOffset + table.rows * table.dim * 2 > table.data.byteLength) throw new RangeError("truncated BF16 table");
		return;
	}
	if (!Number.isInteger(table.groupSize) || table.groupSize < 1 || table.dim % table.groupSize !== 0) {
		throw new RangeError("groupSize must divide dim");
	}
	if (table.weightCols * 32 !== table.dim * table.bits || table.scaleCols * table.groupSize !== table.dim) {
		throw new RangeError("packed row geometry mismatch");
	}
	if (table.weightOffset + table.rows * table.weightCols * 4 > table.data.byteLength) throw new RangeError("truncated packed weights");
	if (table.scaleOffset + table.rows * table.scaleCols * 2 > table.data.byteLength) throw new RangeError("truncated scales");
	if (table.biasOffset + table.rows * table.scaleCols * 2 > table.data.byteLength) throw new RangeError("truncated biases");
}

export function qwen4EngramDispatchPlan(
	hash: Qwen4EngramHash,
	table: Qwen4EngramTable,
	batchSize: number,
	seqLen: number,
	rowCount = batchSize * seqLen,
): Qwen4EngramDispatchPlan {
	validateQwen4Engram(hash, table);
	if (!Number.isInteger(batchSize) || batchSize < 1 || !Number.isInteger(seqLen) || seqLen < 1) {
		throw new RangeError("batchSize and seqLen must be positive integers");
	}
	if (!Number.isInteger(rowCount) || rowCount !== batchSize * seqLen) {
		throw new RangeError(`row count ${rowCount} does not match batch ${batchSize} x sequence ${seqLen}`);
	}
	const outputPairs = rowCount * hash.numHeads * (table.dim / 2);
	if (!Number.isSafeInteger(outputPairs) || outputPairs > 0xffffffff) throw new RangeError("output is too wide for WGSL u32 indexing");
	const workgroups = Math.ceil(outputPairs / 256);
	if (workgroups > 65535) throw new RangeError("output exceeds the WebGPU dispatch limit");
	return { batchSize, seqLen, rowCount, outputPairs, outputBytes: outputPairs * 4, workgroups };
}

/** Storage-buffer words: scalar geometry, eight u64-as-u32-pair multipliers, vocab and row offsets. */
export function qwen4EngramParamBuffer(
	hash: Qwen4EngramHash,
	table: Qwen4EngramTable,
	plan: Qwen4EngramDispatchPlan,
): ArrayBuffer {
	validateQwen4EngramHeadCount(hash.numHeads);
	const ab = new ArrayBuffer(QWEN4_ENGRAM_PARAM_WORDS * 4);
	const p = new Uint32Array(ab);
	p.set(
		[
			plan.batchSize,
			plan.seqLen,
			hash.numHeads,
			hash.headsPerNgram,
			hash.ngramSize,
			hash.eos,
			table.dim,
			table.bits,
			table.groupSize,
			table.weightCols,
			table.scaleCols,
			table.weightOffset,
			table.scaleOffset,
			table.biasOffset,
			0,
			plan.outputPairs,
		],
		0,
	);
	new Float32Array(ab, 14 * 4, 1)[0] = Math.fround(table.weightScale ?? 1);
	for (let i = 0; i < hash.ngramSize; i++) {
		const m = BigInt.asUintN(64, hash.multipliers[i]!);
		p[16 + i * 2] = Number(m & 0xffffffffn);
		p[17 + i * 2] = Number(m >> 32n);
	}
	for (let h = 0; h < hash.numHeads; h++) {
		p[32 + h] = hash.vocab[h]!;
		p[64 + h] = hash.offsets[h]!;
	}
	return ab;
}

const engramScalar = new ArrayBuffer(4);
const engramF32 = new Float32Array(engramScalar);
const engramU32 = new Uint32Array(engramScalar);

function engramBf16ToF32(bits: number): number {
	engramU32[0] = bits << 16;
	return engramF32[0]!;
}

function engramF32ToBf16(value: number): number {
	engramF32[0] = value;
	const u = engramU32[0]!;
	return (u + 0x7fff + ((u >>> 16) & 1)) >>> 16;
}

function engramRead16(data: Uint8Array, off: number): number {
	return data[off]! | (data[off + 1]! << 8);
}

function engramRead32(data: Uint8Array, off: number): number {
	return (engramRead16(data, off) | (engramRead16(data, off + 2) << 16)) >>> 0;
}

/** Source-pinned NgramHash.rowIds, including wrapping signed multiplication and Zig's non-negative @mod. */
export function referenceQwen4EngramRowIds(
	hash: Qwen4EngramHash,
	prev: Uint32Array,
	ids: Uint32Array,
	batchSize: number,
	seqLen: number,
	table?: Qwen4EngramTable,
): Uint32Array {
	if (table) qwen4EngramDispatchPlan(hash, table, batchSize, seqLen);
	if (prev.length !== batchSize * (hash.ngramSize - 1) || ids.length !== batchSize * seqLen) {
		throw new RangeError("token/history lengths do not match the dispatch");
	}
	const ctx = hash.ngramSize - 1;
	const out = new Uint32Array(batchSize * seqLen * hash.numHeads);
	for (let b = 0; b < batchSize; b++) {
		const tokAt = (t: number) => (t < ctx ? prev[b * ctx + t]! : ids[b * seqLen + t - ctx]!);
		let lastEos = -1;
		for (let t = 0; t < ctx + seqLen; t++) {
			const tok = tokAt(t);
			if (t >= ctx) {
				const segPos = t - (lastEos + 1);
				let mixed = BigInt.asUintN(64, BigInt(tok) * hash.multipliers[0]!);
				let pos = 1;
				for (let n = 2; n <= hash.ngramSize; n++) {
					for (; pos < n; pos++) {
						const shifted = segPos >= pos && t >= pos ? tokAt(t - pos) : hash.eos;
						mixed = BigInt.asUintN(64, mixed ^ BigInt.asUintN(64, BigInt(shifted) * hash.multipliers[pos]!));
					}
					const h0 = (n - 2) * hash.headsPerNgram;
					for (let h = h0; h < h0 + hash.headsPerNgram; h++) {
						const signed = BigInt.asIntN(64, mixed);
						const vocab = BigInt(hash.vocab[h]!);
						let r = signed % vocab;
						if (r < 0n) r += vocab;
						out[(b * seqLen + t - ctx) * hash.numHeads + h] = Number(r) + hash.offsets[h]!;
					}
				}
			}
			if (tok === hash.eos) lastEos = t;
		}
	}
	return out;
}

/** Source-pinned NgramTable.gather + bf16Rne; returned values are raw BF16 bit patterns. */
export function referenceQwen4EngramGather(
	hash: Qwen4EngramHash,
	table: Qwen4EngramTable,
	prev: Uint32Array,
	ids: Uint32Array,
	batchSize: number,
	seqLen: number,
): Uint16Array {
	const plan = qwen4EngramDispatchPlan(hash, table, batchSize, seqLen);
	const rows = referenceQwen4EngramRowIds(hash, prev, ids, batchSize, seqLen);
	const out = new Uint16Array(plan.rowCount * hash.numHeads * table.dim);
	const weightScale = Math.fround(table.weightScale ?? 1);
	for (let r = 0; r < rows.length; r++) {
		const row = rows[r]!;
		for (let i = 0; i < table.dim; i++) {
			const outIdx = r * table.dim + i;
			if (table.bits === 16) {
				out[outIdx] = engramRead16(table.data, table.weightOffset + (row * table.dim + i) * 2);
				continue;
			}
			const off = i * table.bits;
			const word = table.weightOffset + row * table.weightCols * 4 + Math.floor(off / 32) * 4;
			const shift = off % 32;
			let v = engramRead32(table.data, word) >>> shift;
			if (shift + table.bits > 32) v |= engramRead32(table.data, word + 4) << (32 - shift);
			const q = v & ((1 << table.bits) - 1);
			const g = Math.floor(i / table.groupSize);
			const scale = engramBf16ToF32(engramRead16(table.data, table.scaleOffset + (row * table.scaleCols + g) * 2));
			const bias = engramBf16ToF32(engramRead16(table.data, table.biasOffset + (row * table.scaleCols + g) * 2));
			const value = Math.fround(Math.fround(Math.fround(q * scale) + bias) * weightScale);
			out[outIdx] = engramF32ToBf16(value);
		}
	}
	return out;
}

/**
 * Research port of ple_gather.metal at QWEN4_ENGRAM_MLX_SERVE_COMMIT.
 * One invocation emits two BF16 values packed in one u32; the bound output contains exactly plan.outputBytes.
 */
export function qwen4EngramGatherWGSL(): string {
	return /* wgsl */ `
@group(0) @binding(0) var<storage, read> Table: array<u32>;
@group(0) @binding(1) var<storage, read> Ids: array<u32>;
@group(0) @binding(2) var<storage, read> Prev: array<u32>;
@group(0) @binding(3) var<storage, read> Params: array<u32>;
@group(0) @binding(4) var<storage, read_write> Out: array<u32>;

fn byteAt(off: u32) -> u32 {
	return (Table[off >> 2u] >> ((off & 3u) * 8u)) & 255u;
}
fn halfAt(off: u32) -> u32 {
	return byteAt(off) | (byteAt(off + 1u) << 8u);
}
fn wordAt(off: u32) -> u32 {
	return halfAt(off) | (halfAt(off + 2u) << 16u);
}
fn mulWide32(a: u32, b: u32) -> vec2<u32> {
	let a0 = a & 65535u;
	let a1 = a >> 16u;
	let b0 = b & 65535u;
	let b1 = b >> 16u;
	let p00 = a0 * b0;
	let p01 = a0 * b1;
	let p10 = a1 * b0;
	let p11 = a1 * b1;
	let mid = (p00 >> 16u) + (p01 & 65535u) + (p10 & 65535u);
	let hiBase = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
	return vec2<u32>((p00 & 65535u) | (mid << 16u), hiBase);
}
fn mul64x32(a: vec2<u32>, b: u32) -> vec2<u32> {
	let wide = mulWide32(a.x, b);
	return vec2<u32>(wide.x, wide.y + a.y * b);
}
fn neg64(a: vec2<u32>) -> vec2<u32> {
	let lo = ~a.x + 1u;
	return vec2<u32>(lo, ~a.y + select(0u, 1u, lo == 0u));
}
fn mod64(a: vec2<u32>, vocab: u32) -> u32 {
	var rem = 0u;
	for (var shift = 60u; ; shift -= 4u) {
		let word = select(a.x, a.y, shift >= 32u);
		let nibble = (word >> (shift & 31u)) & 15u;
		rem = (rem * 16u + nibble) % vocab;
		if (shift == 0u) { break; }
	}
	return rem;
}
fn signedMod64(a: vec2<u32>, vocab: u32) -> u32 {
	if ((a.y & 0x80000000u) == 0u) { return mod64(a, vocab); }
	let rem = mod64(neg64(a), vocab);
	return select(vocab - rem, 0u, rem == 0u);
}
fn tokAt(batch: u32, c: u32) -> u32 {
	let ctx = Params[4] - 1u;
	if (c < ctx) { return Prev[batch * ctx + c]; }
	return Ids[batch * Params[1] + c - ctx];
}
fn dequant(row: u32, i: u32) -> u32 {
	let dim = Params[6];
	let bits = Params[7];
	if (bits == 16u) {
		return halfAt(Params[11] + (row * dim + i) * 2u);
	}
	let off = i * bits;
	let word = Params[11] + row * Params[9] * 4u + (off / 32u) * 4u;
	let shift = off % 32u;
	var v = wordAt(word) >> shift;
	if (shift + bits > 32u) { v |= wordAt(word + 4u) << (32u - shift); }
	let q = v & ((1u << bits) - 1u);
	let g = (row * Params[10]) + (i / Params[8]);
	let scale = bitcast<f32>(halfAt(Params[12] + g * 2u) << 16u);
	let bias = bitcast<f32>(halfAt(Params[13] + g * 2u) << 16u);
	let value = (f32(q) * scale + bias) * bitcast<f32>(Params[14]);
	let u = bitcast<u32>(value);
	return (u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u;
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let idx = gid.x;
	if (idx >= Params[15] || idx >= arrayLength(&Out)) { return; }
	let dim = Params[6];
	let element = idx * 2u;
	let i = element % dim;
	let tokenHead = element / dim;
	let h = tokenHead % Params[2];
	let tFlat = tokenHead / Params[2];
	let batch = tFlat / Params[1];
	let seq = tFlat % Params[1];
	let c = seq + Params[4] - 1u;
	var mixed = mul64x32(vec2<u32>(Params[16], Params[17]), tokAt(batch, c));
	var cut = false;
	let order = 2u + h / Params[3];
	for (var pos = 1u; pos < order; pos++) {
		let tok = tokAt(batch, c - pos);
		cut = cut || tok == Params[5];
		let shifted = select(tok, Params[5], cut);
		let product = mul64x32(vec2<u32>(Params[16 + pos * 2u], Params[17 + pos * 2u]), shifted);
		mixed ^= product;
	}
	let row = signedMod64(mixed, Params[32 + h]) + Params[64 + h];
	Out[idx] = dequant(row, i) | (dequant(row, i + 1u) << 16u);
}`;
}

export function createQwen4EngramPipeline(device: GPUDevice): GPUComputePipeline {
	return device.createComputePipeline({
		label: "qwen4_engram_resident_gather_research",
		layout: "auto",
		compute: {
			module: device.createShaderModule({ label: "qwen4_engram_resident_gather_research", code: qwen4EngramGatherWGSL() }),
			entryPoint: "main",
		},
	});
}

export interface Qwen4EngramResidencyInput {
	mode: "auto" | "on" | "off";
	bits: number;
	modelBytes: number;
	tableBytes: number;
	kvBytes: number;
	headroomBytes?: number;
	ramBytes: number;
	workingSetBytes: number;
	maxBufferSize: number;
	maxStorageBufferBindingSize: number;
}

export interface Qwen4EngramResidencyDecision {
	arm: "resident" | "opfs";
	reason: "off" | "bits" | "too_large" | "low_memory" | "auto_tight" | "fits";
	requiredBytes: number;
	residentBytes: number;
}

export function chooseQwen4EngramResidency(input: Qwen4EngramResidencyInput): Qwen4EngramResidencyDecision {
	const headroom = input.headroomBytes ?? QWEN4_ENGRAM_HEADROOM_BYTES;
	for (const value of [
		input.modelBytes,
		input.tableBytes,
		input.kvBytes,
		headroom,
		input.ramBytes,
		input.workingSetBytes,
		input.maxBufferSize,
		input.maxStorageBufferBindingSize,
	]) {
		if (!Number.isSafeInteger(value) || value < 0) throw new RangeError("memory inputs must be non-negative safe integers");
	}
	// The WGSL table is bound as u32 words, including padding for a partial last word.
	const tableBindingBytes = Math.ceil(input.tableBytes / 4) * 4;
	const requiredBytes = input.modelBytes + tableBindingBytes + input.kvBytes + headroom;
	if (!Number.isSafeInteger(requiredBytes)) throw new RangeError("memory total exceeds safe integer range");
	const decline = (reason: Qwen4EngramResidencyDecision["reason"]) => ({ arm: "opfs" as const, reason, requiredBytes, residentBytes: 0 });
	if (input.mode === "off") return decline("off");
	if (![2, 3, 4, 5, 6, 8, 16].includes(input.bits)) return decline("bits");
	if (
		input.tableBytes > 0xffffffff ||
		tableBindingBytes > input.maxBufferSize ||
		tableBindingBytes > input.maxStorageBufferBindingSize
	) {
		return decline("too_large");
	}
	if (requiredBytes > input.workingSetBytes) return decline("low_memory");
	if (input.mode === "auto" && requiredBytes > input.ramBytes) return decline("auto_tight");
	return { arm: "resident", reason: "fits", requiredBytes, residentBytes: tableBindingBytes };
}
