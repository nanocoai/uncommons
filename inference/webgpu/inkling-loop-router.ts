// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Production Inkling 2 Mini WebGPU kernels + exact CPU FP32 references for:
//   1) Zero-copy BF16 Sigmoid + Correction-Bias Top-K MoE Router (`route_scale = 8.0`, E=128 top-8)
//   2) Batched Cross-Pass Message Attention-Residual (`middle_cycle_cross_pass_*` -> 48 messages in 1 dispatch)
//   3) Zero-copy BF16 Recurrent Loop `MessageGate` (`(1 - tanh(F z)) * h + tanh(G z) * m`, z = D [rms(h), rms(m)])
//      with fused post-gate RMSNorm (`attn_norm` / `q,k,v_input_norm` / `mlp_norm`)
//
// Matches `thinkingmachines/Inkling-2-Mini @ fcd43a4` and `Quorafind/inkling2-mlx @ 495e4a9`
// equations and raw safetensors byte layouts directly. Supports both `subgroups` and workgroup fallback.

import { decodeBf16ToF32, roundToBf16AsF32 } from "../loader/safetensors.ts";

export interface InklingLoopRouterVariant {
	reduce: "subgroup" | "workgroup";
	bf16DownOutput: boolean;
}

export interface InklingLoopRouterPipelines {
	variant: InklingLoopRouterVariant;
	/** 32-WG (4 rows/WG) zero-copy BF16 router logits: logits[e] = dot(W_bf16[e], x_f32). */
	routerLogitsBf16: GPUComputePipeline;
	/** 1-WG (E threads, E <= 256) sigmoid + correction-bias top-K router with deterministic tie-breaking. */
	routerSigmoidBiasTopK: GPUComputePipeline;
	/** Q-WG (48 WGs for 12 loop layers x 4 slots) batched cross-pass attention residual over S <= 8 states. */
	crossPassMessages: GPUComputePipeline;
	/** 2*G-WG unweighted RMSNorm + BF16-round of [h, m] inputs into hmNorm[G, 2H]. */
	msgGatePrep: GPUComputePipeline;
	/** G*ceil(R/4)-WG zero-copy BF16 down projection: z[g, r] = dot(down_bf16[g, r], hmNorm[g]). */
	msgGateDownBf16: GPUComputePipeline;
	/** Split multi-WG variant: G*ceil(H/128)-WG forget/gain tanh + residual mix + partial sumsq. */
	msgGateUpMixSplit: GPUComputePipeline;
	/** Split multi-WG epilogue: G-WG post-gate RMSNorm with raw BF16 norm weight. */
	msgGatePostNorm: GPUComputePipeline;
	/** Single-WG-per-gate fused variant: G-WG forget/gain tanh + mix + RMSNorm in 1 dispatch (A/B baseline). */
	msgGateUpMixNormFused: GPUComputePipeline;
}

// ---------------------------------------------------------------------------
// Exact CPU Reference Implementations (match inkling2_mini/model.py & decode_kernels.py)
// ---------------------------------------------------------------------------

/** Exact CPU reference for Inkling 2 Mini sigmoid + e_score_correction_bias top-K router. */
export function cpuSigmoidBiasRoute(
	x: Float32Array,
	gateWeightBf16Bytes: Uint8Array,
	bias: Float32Array,
	numExperts: number,
	hiddenSize: number,
	topK: number,
	routeScale: number,
): { logits: Float32Array; indices: Uint32Array; weights: Float32Array } {
	if (!Number.isInteger(numExperts) || numExperts < 1) throw new RangeError(`numExperts (${numExperts}) must be >= 1`);
	if (!Number.isInteger(hiddenSize) || hiddenSize < 1) throw new RangeError(`hiddenSize (${hiddenSize}) must be >= 1`);
	if (!Number.isInteger(topK) || topK < 1 || topK > numExperts) {
		throw new RangeError(`topK (${topK}) must be an integer in [1, ${numExperts}]`);
	}
	if (!Number.isFinite(routeScale)) throw new RangeError(`routeScale (${routeScale}) must be finite`);
	if (x.length < hiddenSize) throw new RangeError(`x.length (${x.length}) < hiddenSize (${hiddenSize})`);
	if (bias.length < numExperts) throw new RangeError(`bias.length (${bias.length}) < numExperts (${numExperts})`);
	if (gateWeightBf16Bytes.byteLength < numExperts * hiddenSize * 2) {
		throw new RangeError(`gateWeightBf16Bytes too short for [${numExperts}, ${hiddenSize}] BF16`);
	}
	const w = decodeBf16ToF32(gateWeightBf16Bytes);
	const logits = new Float32Array(numExperts);
	const scores = new Float32Array(numExperts);
	const keys = new Float32Array(numExperts);
	for (let e = 0; e < numExperts; e++) {
		let acc = 0;
		const rowOff = e * hiddenSize;
		for (let i = 0; i < hiddenSize; i++) acc += w[rowOff + i]! * x[i]!;
		logits[e] = acc;
		const sc = 1 / (1 + Math.exp(-acc));
		scores[e] = sc;
		keys[e] = sc + bias[e]!;
	}
	const taken = new Uint8Array(numExperts);
	const indices = new Uint32Array(topK);
	const selScores = new Float32Array(topK);
	let scoreSum = 0;
	for (let k = 0; k < topK; k++) {
		let bestVal = -Infinity;
		let bestIdx = numExperts;
		for (let e = 0; e < numExperts; e++) {
			if (taken[e]) continue;
			const v = keys[e]!;
			if (v > bestVal || (v === bestVal && e < bestIdx)) {
				bestVal = v;
				bestIdx = e;
			}
		}
		taken[bestIdx] = 1;
		indices[k] = bestIdx;
		selScores[k] = scores[bestIdx]!;
		scoreSum += scores[bestIdx]!;
	}
	const weights = new Float32Array(topK);
	const inv = routeScale / (scoreSum + 1e-20);
	for (let k = 0; k < topK; k++) weights[k] = selScores[k]! * inv;
	return { logits, indices, weights };
}

/** Exact CPU reference for Inkling 2 Mini cross-pass message attention residual (`attn_res_normalize_values = true`). */
export function cpuCrossPassMessages(
	prevStates: Float32Array, // [S, H]
	queries: Float32Array, // [Q, H]
	numStates: number,
	numQueries: number,
	hiddenSize: number,
	eps = 1e-6,
): Float32Array {
	if (!Number.isInteger(numStates) || numStates < 1) throw new RangeError(`numStates (${numStates}) must be >= 1`);
	if (!Number.isInteger(numQueries) || numQueries < 1) throw new RangeError(`numQueries (${numQueries}) must be >= 1`);
	if (!Number.isInteger(hiddenSize) || hiddenSize < 1) throw new RangeError(`hiddenSize (${hiddenSize}) must be >= 1`);
	if (!Number.isFinite(eps) || eps < 0) throw new RangeError(`eps (${eps}) must be finite >= 0`);
	if (prevStates.length < numStates * hiddenSize) throw new RangeError("prevStates shorter than numStates * hiddenSize");
	if (queries.length < numQueries * hiddenSize) throw new RangeError("queries shorter than numQueries * hiddenSize");
	const xs = new Float32Array(numStates * hiddenSize);
	for (let s = 0; s < numStates; s++) {
		const off = s * hiddenSize;
		let ss = 0;
		for (let i = 0; i < hiddenSize; i++) {
			const v = prevStates[off + i]!;
			ss += v * v;
		}
		const inv = 1 / Math.sqrt(ss / hiddenSize + eps);
		for (let i = 0; i < hiddenSize; i++) xs[off + i] = prevStates[off + i]! * inv;
	}
	const scale = 1 / Math.sqrt(hiddenSize);
	const out = new Float32Array(numQueries * hiddenSize);
	const scores = new Float32Array(numStates);
	const wts = new Float32Array(numStates);
	for (let q = 0; q < numQueries; q++) {
		const qOff = q * hiddenSize;
		let maxScore = -Infinity;
		for (let s = 0; s < numStates; s++) {
			const sOff = s * hiddenSize;
			let dot = 0;
			for (let i = 0; i < hiddenSize; i++) dot += xs[sOff + i]! * queries[qOff + i]!;
			const sc = dot * scale;
			scores[s] = sc;
			if (sc > maxScore) maxScore = sc;
		}
		let wSum = 0;
		for (let s = 0; s < numStates; s++) {
			const w = Math.exp(scores[s]! - maxScore);
			wts[s] = w;
			wSum += w;
		}
		const invSum = 1 / wSum;
		for (let i = 0; i < hiddenSize; i++) {
			let acc = 0;
			for (let s = 0; s < numStates; s++) acc += wts[s]! * xs[s * hiddenSize + i]!;
			out[qOff + i] = acc * invSum;
		}
	}
	return out;
}

/**
 * Exact CPU reference for Inkling 2 Mini `MessageGate` + fused post-gate RMSNorm:
 *   z = D @ bf16([rms_unweighted(h), rms_unweighted(m)])
 *   mixed = (1 - tanh(F @ z)) * h + tanh(G @ z) * m
 *   out = rms_norm(mixed, normWeight, eps)
 */
export function cpuMessageGateNorm(opts: {
	h: Float32Array; // [H] if sharedH else [G, H]
	m: Float32Array; // [G, H]
	downBf16: Uint8Array; // [G, R, 2H] BF16
	forgetBf16: Uint8Array; // [G, H, R] BF16
	gainBf16: Uint8Array; // [G, H, R] BF16
	normBf16: Uint8Array; // [H] if sharedNorm else [G, H] BF16
	numGates: number;
	hiddenSize: number;
	gateRank: number;
	eps?: number;
	sharedH?: boolean;
	sharedNorm?: boolean;
	bf16DownInput?: boolean;
	bf16DownOutput?: boolean;
}): { z: Float32Array; mixed: Float32Array; normed: Float32Array } {
	const {
		h,
		m,
		numGates: G,
		hiddenSize: H,
		gateRank: R,
		eps = 1e-6,
		sharedH = false,
		sharedNorm = false,
		bf16DownInput = true,
		bf16DownOutput = true,
	} = opts;
	const downF32 = decodeBf16ToF32(opts.downBf16);
	const forgetF32 = decodeBf16ToF32(opts.forgetBf16);
	const gainF32 = decodeBf16ToF32(opts.gainBf16);
	const normF32 = decodeBf16ToF32(opts.normBf16);

	const z = new Float32Array(G * R);
	const mixed = new Float32Array(G * H);
	const normed = new Float32Array(G * H);
	const hm = new Float32Array(2 * H);

	for (let g = 0; g < G; g++) {
		const hOff = sharedH ? 0 : g * H;
		const mOff = g * H;
		let ssh = 0;
		let ssm = 0;
		for (let i = 0; i < H; i++) {
			const hv = h[hOff + i]!;
			const mv = m[mOff + i]!;
			ssh += hv * hv;
			ssm += mv * mv;
		}
		const invH = 1 / Math.sqrt(ssh / H + eps);
		const invM = 1 / Math.sqrt(ssm / H + eps);
		for (let i = 0; i < H; i++) {
			const hn = h[hOff + i]! * invH;
			const mn = m[mOff + i]! * invM;
			hm[i] = bf16DownInput ? roundToBf16AsF32(hn) : hn;
			hm[H + i] = bf16DownInput ? roundToBf16AsF32(mn) : mn;
		}
		const dGateOff = g * R * 2 * H;
		for (let r = 0; r < R; r++) {
			let acc = 0;
			const rowOff = dGateOff + r * 2 * H;
			for (let i = 0; i < 2 * H; i++) acc += downF32[rowOff + i]! * hm[i]!;
			// The stored-BF16 down linear returns BF16 before the FP32 gate projections.
			z[g * R + r] = bf16DownOutput ? roundToBf16AsF32(acc) : acc;
		}
		const fgGateOff = g * H * R;
		let ssOut = 0;
		for (let j = 0; j < H; j++) {
			let fAcc = 0;
			let gAcc = 0;
			const rowOff = fgGateOff + j * R;
			for (let r = 0; r < R; r++) {
				const zv = z[g * R + r]!;
				fAcc += forgetF32[rowOff + r]! * zv;
				gAcc += gainF32[rowOff + r]! * zv;
			}
			const f = Math.tanh(Math.max(-20, Math.min(20, fAcc)));
			const ga = Math.tanh(Math.max(-20, Math.min(20, gAcc)));
			const mv = (1 - f) * h[hOff + j]! + ga * m[mOff + j]!;
			mixed[g * H + j] = mv;
			ssOut += mv * mv;
		}
		const invOut = 1 / Math.sqrt(ssOut / H + eps);
		const nOff = sharedNorm ? 0 : g * H;
		for (let j = 0; j < H; j++) {
			normed[g * H + j] = mixed[g * H + j]! * invOut * normF32[nOff + j]!;
		}
	}
	return { z, mixed, normed };
}

// ---------------------------------------------------------------------------
// WGSL Shaders (zero-copy packed BF16 -> F32 math, subgroup + workgroup paths)
// ---------------------------------------------------------------------------

const BF16_WGSL_HELPERS = /* wgsl */ `
fn unpack_bf16_lo(packed: u32) -> f32 {
  return bitcast<f32>((packed & 0xffffu) << 16u);
}
fn unpack_bf16_hi(packed: u32) -> f32 {
  return bitcast<f32>(packed & 0xffff0000u);
}
fn round_bf16_f32(x: f32) -> f32 {
  let u = bitcast<u32>(x);
  if ((u & 0x7f800000u) == 0x7f800000u) { return x; }
  let lsb = (u >> 16u) & 1u;
  return bitcast<f32>((u + 0x7fffu + lsb) & 0xffff0000u);
}
fn safe_tanh(x: f32) -> f32 {
  return tanh(clamp(x, -20.0, 20.0));
}
`;

const ROW_SUM_WORKGROUP_WGSL = /* wgsl */ `
var<workgroup> sh_red: array<f32, 128>;
fn sum_row_workgroup(acc: f32, lid: u32, lane: u32) -> f32 {
  sh_red[lid] = acc;
  workgroupBarrier();
  for (var stride = 16u; stride > 0u; stride >>= 1u) {
    if (lane < stride) { sh_red[lid] += sh_red[lid + stride]; }
    workgroupBarrier();
  }
  return sh_red[lid];
}
`;

/** Four 32-lane rows, independent of how WGSL maps local indices to subgroups. */
function fixed32RowReduction(useSubgroups: boolean) {
	const header = useSubgroups ? "enable subgroups;\nrequires subgroup_id;\n" : "";
	const builtins = useSubgroups
		? /* wgsl */ `
  @builtin(subgroup_id) sg_id: u32,
  @builtin(subgroup_invocation_id) sg_lane: u32,
  @builtin(num_subgroups) sg_count: u32,`
		: "";
	const mapping = useSubgroups
		? /* wgsl */ `
  // Four subgroups means all 128 invocations belong to full 32-lane subgroups.
  let full_subgroups = sg_count == 4u;
  let sub = select(lid >> 5u, sg_id, full_subgroups);
  let lane = select(lid & 31u, sg_lane, full_subgroups);`
		: /* wgsl */ `
  let sub = lid >> 5u;
  let lane = lid & 31u;`;
	const sum = useSubgroups
		? /* wgsl */ `
  var sum: f32;
  if (full_subgroups) {
    sum = subgroupAdd(acc);
  } else {
    sum = sum_row_workgroup(acc, lid, lane);
  }`
		: "let sum = sum_row_workgroup(acc, lid, lane);";
	return { header, builtins, mapping, sum };
}

export function routerLogitsBf16WGSL(useSubgroups: boolean, grouped = false): string {
	const { header, builtins, mapping, sum } = fixed32RowReduction(useSubgroups);
	return /* wgsl */ `${header}
struct RouterLogitsParams {
  num_experts: u32,
  hidden: u32,
  w_u32_offset: u32,
  ${grouped ? "tokens: u32" : "_pad: u32"},
}
@group(0) @binding(0) var<uniform> p: RouterLogitsParams;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> w_bf16: array<u32>;
@group(0) @binding(3) var<storage, read_write> logits_out: array<f32>;
${BF16_WGSL_HELPERS}
${ROW_SUM_WORKGROUP_WGSL}
// 4 experts per workgroup (128 threads = 4 x 32 lanes), vec4<u32> (8 BF16) coalesced loads. At E=128 -> 32 WGs.
@compute @workgroup_size(128)
fn main(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,${builtins}
) {
  ${mapping}
  let row = wgid.x * 4u + sub;
  let pairs = p.hidden >> 1u;
  let quads = pairs >> 2u;
  var acc: f32 = 0.0;
  if (row < p.num_experts) {
    let base = p.w_u32_offset + row * pairs;
    var qi = lane;
    while (qi < quads) {
      let p0 = base + (qi << 2u);
      let w0 = w_bf16[p0];
      let w1 = w_bf16[p0 + 1u];
      let w2 = w_bf16[p0 + 2u];
      let w3 = w_bf16[p0 + 3u];
      let x0 = ${grouped ? "wgid.y * p.hidden + (qi << 3u)" : "qi << 3u"};
      acc += unpack_bf16_lo(w0) * x_in[x0] + unpack_bf16_hi(w0) * x_in[x0 + 1u]
           + unpack_bf16_lo(w1) * x_in[x0 + 2u] + unpack_bf16_hi(w1) * x_in[x0 + 3u]
           + unpack_bf16_lo(w2) * x_in[x0 + 4u] + unpack_bf16_hi(w2) * x_in[x0 + 5u]
           + unpack_bf16_lo(w3) * x_in[x0 + 6u] + unpack_bf16_hi(w3) * x_in[x0 + 7u];
      qi += 32u;
    }
    var tail_p = (quads << 2u) + lane;
    while (tail_p < pairs) {
      let pk = w_bf16[base + tail_p];
      let idx = ${grouped ? "wgid.y * p.hidden + (tail_p << 1u)" : "tail_p << 1u"};
      acc += unpack_bf16_lo(pk) * x_in[idx] + unpack_bf16_hi(pk) * x_in[idx + 1u];
      tail_p += 32u;
    }
  }
  ${sum}
  if (lane == 0u && row < p.num_experts) {
    ${grouped ? "logits_out[wgid.y * p.num_experts + row]" : "logits_out[row]"} = sum;
  }
}
`;
}

function routerSigmoidBiasTopKWGSL(useSubgroups: boolean): string {
	const header = useSubgroups ? "enable subgroups;\nrequires subgroup_id;\n" : "";
	const findMax = useSubgroups
		? /* wgsl */ `
    let sg_m = subgroupMax(val);
    let cand_i = select(128u, lid, alive && val == sg_m);
    let sg_i = subgroupMin(cand_i);
    if (subgroupElect()) {
      sh_val[sg_id] = sg_m;
      sh_idx[sg_id] = sg_i;
    }
    workgroupBarrier();
    if (lid == 0u) {
      var bm = -3.4028234e38;
      var bi = 128u;
      for (var s = 0u; s < sg_count; s++) {
        let vm = sh_val[s];
        let vi = sh_idx[s];
        if (vm > bm || (vm == bm && vi < bi)) { bm = vm; bi = vi; }
      }
      sh_best_idx = bi;
    }
    workgroupBarrier();`
		: /* wgsl */ `
    sh_val[lid] = val;
    sh_idx[lid] = select(128u, lid, lid < p.num_experts && alive);
    workgroupBarrier();
    for (var stride = 64u; stride > 0u; stride >>= 1u) {
      if (lid < stride) {
        let va = sh_val[lid]; let ia = sh_idx[lid];
        let vb = sh_val[lid + stride]; let ib = sh_idx[lid + stride];
        if (vb > va || (vb == va && ib < ia)) {
          sh_val[lid] = vb;
          sh_idx[lid] = ib;
        }
      }
      workgroupBarrier();
    }
    if (lid == 0u) { sh_best_idx = sh_idx[0]; }
    workgroupBarrier();`;

	const sgBuiltins = useSubgroups
		? ",\n  @builtin(subgroup_id) sg_id: u32,\n  @builtin(num_subgroups) sg_count: u32"
		: "";

	return /* wgsl */ `${header}
struct TopKParams {
  num_experts: u32,
  top_k: u32,
  bias_offset: u32,
  route_scale: f32,
}
@group(0) @binding(0) var<uniform> p: TopKParams;
@group(0) @binding(1) var<storage, read> logits_in: array<f32>;
@group(0) @binding(2) var<storage, read> bias_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> indices_out: array<u32>;
@group(0) @binding(4) var<storage, read_write> weights_out: array<f32>;

var<workgroup> sh_val: array<f32, 128>;
var<workgroup> sh_idx: array<u32, 128>;
var<workgroup> sh_sel_idx: array<u32, 32>;
var<workgroup> sh_sel_score: array<f32, 32>;
var<workgroup> sh_best_idx: u32;

@compute @workgroup_size(128)
fn main(
  @builtin(local_invocation_index) lid: u32${sgBuiltins}
) {
  var score: f32 = 0.0;
  var key: f32 = -3.4028234e38;
  var alive: bool = lid < p.num_experts;
  if (alive) {
    let l = logits_in[lid];
    score = 1.0 / (1.0 + exp(-l));
    key = score + bias_in[p.bias_offset + lid];
  }
  for (var k = 0u; k < p.top_k; k++) {
    let val = select(-3.4028234e38, key, alive);
    ${findMax}
    let bi = sh_best_idx;
    if (lid == bi) {
      alive = false;
      sh_sel_idx[k] = bi;
      sh_sel_score[k] = score;
    }
    workgroupBarrier();
  }
  if (lid < p.top_k) {
    var tot: f32 = 0.0;
    for (var k = 0u; k < p.top_k; k++) { tot += sh_sel_score[k]; }
    indices_out[lid] = sh_sel_idx[lid];
    weights_out[lid] = (sh_sel_score[lid] / (tot + 1e-20)) * p.route_scale;
  }
}
`;
}

const MESSAGE_SUBGROUP_HEADER = "enable subgroups;\nrequires subgroup_id;\n";
const MESSAGE_SUBGROUP_BUILTINS = ",\n  @builtin(subgroup_id) sg_id: u32,\n  @builtin(num_subgroups) sg_count: u32";

function canUseMessageSubgroups(subgroupsEnabled: boolean): boolean {
	return subgroupsEnabled && (globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("subgroup_id") ?? false);
}

function crossPassMessagesWGSL(subgroupsEnabled: boolean): string {
	const useSubgroups = canUseMessageSubgroups(subgroupsEnabled);
	const header = useSubgroups ? MESSAGE_SUBGROUP_HEADER : "";
	const reduceBlock = (accExpr: string, outExpr: string) =>
		useSubgroups
			? /* wgsl */ `
    {
      let sg_sum = subgroupAdd(${accExpr});
      if (subgroupElect()) { sh_red[sg_id] = sg_sum; }
      workgroupBarrier();
      if (lid == 0u) {
        var tot: f32 = 0.0;
        for (var g = 0u; g < sg_count; g++) { tot += sh_red[g]; }
        sh_scalar = tot;
      }
      workgroupBarrier();
      ${outExpr} = sh_scalar;
    }`
			: /* wgsl */ `
    {
      sh_red[lid] = ${accExpr};
      workgroupBarrier();
      for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if (lid < stride) { sh_red[lid] += sh_red[lid + stride]; }
        workgroupBarrier();
      }
      ${outExpr} = sh_red[0];
      workgroupBarrier();
    }`;
	const sgBuiltins = useSubgroups ? MESSAGE_SUBGROUP_BUILTINS : "";

	return /* wgsl */ `${header}
struct CrossPassParams {
  num_states: u32,
  num_queries: u32,
  hidden: u32,
  eps: f32,
}
@group(0) @binding(0) var<uniform> p: CrossPassParams;
@group(0) @binding(1) var<storage, read> states_in: array<f32>;
@group(0) @binding(2) var<storage, read> queries_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> messages_out: array<f32>;

var<workgroup> sh_red: array<f32, 256>;
var<workgroup> sh_scalar: f32;
var<workgroup> sh_inv_rms: array<f32, 8>;
var<workgroup> sh_scores: array<f32, 8>;
var<workgroup> sh_wts: array<f32, 8>;

// 1 workgroup per query (48 WGs for 12 loop layers x 4 [Q, K, V, MLP] messages).
@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_index) lid: u32${sgBuiltins}
) {
  let q = wgid.x;
  if (q >= p.num_queries) { return; }
  let H = p.hidden;
  let S = p.num_states;
  let q_base = q * H;
  let scale = inverseSqrt(f32(H));

  // 1. Compute unweighted RMS inverse and normalized query dot score for each state s.
  for (var s = 0u; s < S; s++) {
    let s_base = s * H;
    var ss: f32 = 0.0;
    var dot: f32 = 0.0;
    var i = lid;
    while (i < H) {
      let v = states_in[s_base + i];
      ss += v * v;
      dot += v * queries_in[q_base + i];
      i += 256u;
    }
    var tot_ss: f32 = 0.0;
    ${reduceBlock("ss", "tot_ss")}
    var tot_dot: f32 = 0.0;
    ${reduceBlock("dot", "tot_dot")}
    if (lid == 0u) {
      let inv_r = inverseSqrt(tot_ss / f32(H) + p.eps);
      sh_inv_rms[s] = inv_r;
      sh_scores[s] = (tot_dot * inv_r) * scale;
    }
    workgroupBarrier();
  }

  // 2. Softmax over S states.
  if (lid == 0u) {
    var m: f32 = -3.4028234e38;
    for (var s = 0u; s < S; s++) { m = max(m, sh_scores[s]); }
    var wsum: f32 = 0.0;
    for (var s = 0u; s < S; s++) {
      let w = exp(sh_scores[s] - m);
      sh_wts[s] = w;
      wsum += w;
    }
    let inv_sum = 1.0 / wsum;
    for (var s = 0u; s < S; s++) {
      sh_wts[s] = sh_wts[s] * inv_sum * sh_inv_rms[s];
    }
  }
  workgroupBarrier();

  // 3. Weighted sum of normalized states -> messages_out[q, 0..H-1].
  var i = lid;
  while (i < H) {
    var acc: f32 = 0.0;
    for (var s = 0u; s < S; s++) {
      acc += sh_wts[s] * states_in[s * H + i];
    }
    messages_out[q_base + i] = acc;
    i += 256u;
  }
}
`;
}

function msgGatePrepWGSL(subgroupsEnabled: boolean): string {
	const useSubgroups = canUseMessageSubgroups(subgroupsEnabled);
	const header = useSubgroups ? MESSAGE_SUBGROUP_HEADER : "";
	const reduce = useSubgroups
		? /* wgsl */ `
  let sg_sum = subgroupAdd(ss);
  if (subgroupElect()) { sh_red[sg_id] = sg_sum; }
  workgroupBarrier();
  if (lid == 0u) {
    var tot: f32 = 0.0;
    for (var g = 0u; g < sg_count; g++) { tot += sh_red[g]; }
    sh_inv = inverseSqrt(tot / f32(H) + p.eps);
  }
  workgroupBarrier();`
		: /* wgsl */ `
  sh_red[lid] = ss;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride >>= 1u) {
    if (lid < stride) { sh_red[lid] += sh_red[lid + stride]; }
    workgroupBarrier();
  }
  if (lid == 0u) { sh_inv = inverseSqrt(sh_red[0] / f32(H) + p.eps); }
  workgroupBarrier();`;
	const sgBuiltins = useSubgroups ? MESSAGE_SUBGROUP_BUILTINS : "";

	return /* wgsl */ `${header}
struct PrepParams {
  num_gates: u32,
  hidden: u32,
  shared_h: u32,
  bf16_round: u32,
  m_offset: u32,
  eps: f32,
  _p0: u32,
  _p1: u32,
}
@group(0) @binding(0) var<uniform> p: PrepParams;
@group(0) @binding(1) var<storage, read> h_in: array<f32>;
@group(0) @binding(2) var<storage, read> m_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> hm_out: array<f32>;
${BF16_WGSL_HELPERS}
var<workgroup> sh_red: array<f32, 256>;
var<workgroup> sh_inv: f32;

// Dispatch (2 * num_gates, 1, 1): wgid.x = g*2 (h half) or g*2+1 (m half).
@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_index) lid: u32${sgBuiltins}
) {
  let g = wgid.x >> 1u;
  let is_m = (wgid.x & 1u) != 0u;
  if (g >= p.num_gates) { return; }
  let H = p.hidden;
  let src_base = select(select(g * H, 0u, p.shared_h != 0u), p.m_offset + g * H, is_m);
  var ss: f32 = 0.0;
  var i = lid;
  while (i < H) {
    var v: f32;
    if (is_m) {
      v = m_in[src_base + i];
    } else {
      v = h_in[src_base + i];
    }
    ss += v * v;
    i += 256u;
  }
  ${reduce}
  let inv = sh_inv;
  let dst_base = g * 2u * H + select(0u, H, is_m);
  i = lid;
  while (i < H) {
    var raw: f32;
    if (is_m) {
      raw = m_in[src_base + i];
    } else {
      raw = h_in[src_base + i];
    }
    let v = raw * inv;
    hm_out[dst_base + i] = select(v, round_bf16_f32(v), p.bf16_round != 0u);
    i += 256u;
  }
}
`;
}

function msgGateDownBf16WGSL(useSubgroups: boolean, bf16Output: boolean): string {
	const { header, builtins, mapping, sum } = fixed32RowReduction(useSubgroups);

	return /* wgsl */ `${header}
struct DownParams {
  num_gates: u32,
  gate_rank: u32,
  in_dim: u32, // 2 * hidden
  w_u32_offset: u32,
}
@group(0) @binding(0) var<uniform> p: DownParams;
@group(0) @binding(1) var<storage, read> hm_in: array<f32>;
@group(0) @binding(2) var<storage, read> down_bf16: array<u32>;
@group(0) @binding(3) var<storage, read_write> z_out: array<f32>;
${BF16_WGSL_HELPERS}
${ROW_SUM_WORKGROUP_WGSL}
// Dispatch (ceil(R/4), G, 1): 4 rank rows per WG (128 threads = 4 x 32 lanes), 4x unrolled coalesced BF16 loads.
@compute @workgroup_size(128)
fn main(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,${builtins}
) {
  let g = wgid.y;
  ${mapping}
  let r = wgid.x * 4u + sub;
  let pairs = p.in_dim >> 1u;
  let quads = pairs >> 2u;
  var acc: f32 = 0.0;
  if (g < p.num_gates && r < p.gate_rank) {
    let w_base = p.w_u32_offset + (g * p.gate_rank + r) * pairs;
    let x_base = g * p.in_dim;
    var qi = lane;
    while (qi < quads) {
      let p0 = w_base + (qi << 2u);
      let w0 = down_bf16[p0];
      let w1 = down_bf16[p0 + 1u];
      let w2 = down_bf16[p0 + 2u];
      let w3 = down_bf16[p0 + 3u];
      let x0 = x_base + (qi << 3u);
      acc += unpack_bf16_lo(w0) * hm_in[x0] + unpack_bf16_hi(w0) * hm_in[x0 + 1u]
           + unpack_bf16_lo(w1) * hm_in[x0 + 2u] + unpack_bf16_hi(w1) * hm_in[x0 + 3u]
           + unpack_bf16_lo(w2) * hm_in[x0 + 4u] + unpack_bf16_hi(w2) * hm_in[x0 + 5u]
           + unpack_bf16_lo(w3) * hm_in[x0 + 6u] + unpack_bf16_hi(w3) * hm_in[x0 + 7u];
      qi += 32u;
    }
    var tail_p = (quads << 2u) + lane;
    while (tail_p < pairs) {
      let pk = down_bf16[w_base + tail_p];
      let idx = x_base + (tail_p << 1u);
      acc += unpack_bf16_lo(pk) * hm_in[idx] + unpack_bf16_hi(pk) * hm_in[idx + 1u];
      tail_p += 32u;
    }
  }
  ${sum}
  if (lane == 0u && g < p.num_gates && r < p.gate_rank) {
    z_out[g * p.gate_rank + r] = ${bf16Output ? "round_bf16_f32(sum)" : "sum"};
  }
}
`;
}

/**
 * Variant A (Split Multi-WG): 128 output channels/WG (18 WGs/gate at H=2304), caches z[R] in shared memory,
 * 4x-unrolled BF16 loads with zero shuffle overhead, writing partial sum-of-squares for the G-WG RMSNorm epilogue.
 */
export function msgGateUpMixSplitWGSL(subgroupsEnabled: boolean, grouped = false): string {
	const useSubgroups = canUseMessageSubgroups(subgroupsEnabled);
	const header = useSubgroups ? MESSAGE_SUBGROUP_HEADER : "";
	const reduceSs = useSubgroups
		? /* wgsl */ `
  let sg_ss = subgroupAdd(my_ss);
  if (subgroupElect()) { sh_red[sg_id] = sg_ss; }
  workgroupBarrier();
  if (lid == 0u && g < p.num_gates && wgid.x < p.wgs_per_gate) {
    var tot: f32 = 0.0;
    for (var s = 0u; s < sg_count; s++) { tot += sh_red[s]; }
    partials_out[${grouped ? "slot" : "g"} * p.wgs_per_gate + wgid.x] = tot;
  }`
		: /* wgsl */ `
  sh_red[lid] = my_ss;
  workgroupBarrier();
  for (var stride = 64u; stride > 0u; stride >>= 1u) {
    if (lid < stride) { sh_red[lid] += sh_red[lid + stride]; }
    workgroupBarrier();
  }
  if (lid == 0u && g < p.num_gates && wgid.x < p.wgs_per_gate) { partials_out[${grouped ? "slot" : "g"} * p.wgs_per_gate + wgid.x] = sh_red[0]; }`;
	const sgBuiltins = useSubgroups ? MESSAGE_SUBGROUP_BUILTINS : "";

	return /* wgsl */ `${header}
struct UpParams {
  num_gates: u32,
  hidden: u32,
  gate_rank: u32,
  shared_h: u32,
  m_offset: u32,
  forget_u32_offset: u32,
  gain_u32_offset: u32,
  wgs_per_gate: u32,
}
@group(0) @binding(0) var<uniform> p: UpParams;
@group(0) @binding(1) var<storage, read> z_in: array<f32>;
@group(0) @binding(2) var<storage, read> h_in: array<f32>;
@group(0) @binding(3) var<storage, read> m_in: array<f32>;
@group(0) @binding(4) var<storage, read> fg_bf16: array<u32>; // forget + gain weights in one bank
@group(0) @binding(5) var<storage, read_write> mixed_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> partials_out: array<f32>;
${BF16_WGSL_HELPERS}
var<workgroup> sh_z: array<f32, 128>;
var<workgroup> sh_red: array<f32, 128>;

// Dispatch (ceil(H / 128), G, 1): 128 threads/WG, 1 output channel per thread, 4x-unrolled BF16 dot.
@compute @workgroup_size(128)
fn main(
  @builtin(workgroup_id) wgid: vec3<u32>${grouped ? ", @builtin(num_workgroups) extent: vec3<u32>" : ""},
  @builtin(local_invocation_index) lid: u32${sgBuiltins}
) {
  let g = wgid.y;${grouped ? " let nrow = extent.z; let row = wgid.z; let slot = g * nrow + row;" : ""}
  let R = p.gate_rank;
  let H = p.hidden;
  if (lid < R && g < p.num_gates) {
    sh_z[lid] = z_in[${grouped ? "slot" : "g"} * R + lid];
  }
  workgroupBarrier();

  let j = wgid.x * 128u + lid;
  var my_ss: f32 = 0.0;
  if (g < p.num_gates && j < H) {
    let pairs = R >> 1u;
    let f_base = p.forget_u32_offset + (g * H + j) * pairs;
    let g_base = p.gain_u32_offset + (g * H + j) * pairs;
    var f_acc: f32 = 0.0;
    var g_acc: f32 = 0.0;
    var pi = 0u;
    while (pi + 3u < pairs) {
      let r0 = pi << 1u;
      let z0 = sh_z[r0];      let z1 = sh_z[r0 + 1u];
      let z2 = sh_z[r0 + 2u]; let z3 = sh_z[r0 + 3u];
      let z4 = sh_z[r0 + 4u]; let z5 = sh_z[r0 + 5u];
      let z6 = sh_z[r0 + 6u]; let z7 = sh_z[r0 + 7u];
      let f0 = fg_bf16[f_base + pi];      let f1 = fg_bf16[f_base + pi + 1u];
      let f2 = fg_bf16[f_base + pi + 2u]; let f3 = fg_bf16[f_base + pi + 3u];
      let g0 = fg_bf16[g_base + pi];      let g1 = fg_bf16[g_base + pi + 1u];
      let g2 = fg_bf16[g_base + pi + 2u]; let g3 = fg_bf16[g_base + pi + 3u];
      f_acc += unpack_bf16_lo(f0) * z0 + unpack_bf16_hi(f0) * z1
             + unpack_bf16_lo(f1) * z2 + unpack_bf16_hi(f1) * z3
             + unpack_bf16_lo(f2) * z4 + unpack_bf16_hi(f2) * z5
             + unpack_bf16_lo(f3) * z6 + unpack_bf16_hi(f3) * z7;
      g_acc += unpack_bf16_lo(g0) * z0 + unpack_bf16_hi(g0) * z1
             + unpack_bf16_lo(g1) * z2 + unpack_bf16_hi(g1) * z3
             + unpack_bf16_lo(g2) * z4 + unpack_bf16_hi(g2) * z5
             + unpack_bf16_lo(g3) * z6 + unpack_bf16_hi(g3) * z7;
      pi += 4u;
    }
    while (pi < pairs) {
      let r0 = pi << 1u;
      let z0 = sh_z[r0];
      let z1 = sh_z[r0 + 1u];
      let fp = fg_bf16[f_base + pi];
      let gp = fg_bf16[g_base + pi];
      f_acc += unpack_bf16_lo(fp) * z0 + unpack_bf16_hi(fp) * z1;
      g_acc += unpack_bf16_lo(gp) * z0 + unpack_bf16_hi(gp) * z1;
      pi += 1u;
    }
    let f = safe_tanh(f_acc);
    let ga = safe_tanh(g_acc);
    let h_idx = ${grouped ? "select(slot, row, p.shared_h != 0u) * H + j" : "select(g * H + j, j, p.shared_h != 0u)"};
    let m_idx = ${grouped ? "p.m_offset * nrow + slot * H + j" : "p.m_offset + g * H + j"};
    let mv = (1.0 - f) * h_in[h_idx] + ga * m_in[m_idx];
    mixed_out[${grouped ? "slot" : "g"} * H + j] = mv;
    my_ss = mv * mv;
  }
  ${reduceSs}
}
`;
}

/** Variant A epilogue: G workgroups finalize RMSNorm from pre-accumulated partials + raw BF16 norm weight. */
function msgGatePostNormWGSL(): string {
	return /* wgsl */ `
struct PostNormParams {
  num_gates: u32,
  hidden: u32,
  wgs_per_gate: u32,
  shared_norm: u32,
  norm_u32_offset: u32,
  eps: f32,
  _p0: u32,
  _p1: u32,
}
@group(0) @binding(0) var<uniform> p: PostNormParams;
@group(0) @binding(1) var<storage, read> mixed_in: array<f32>;
@group(0) @binding(2) var<storage, read> partials_in: array<f32>;
@group(0) @binding(3) var<storage, read> norm_bf16: array<u32>;
@group(0) @binding(4) var<storage, read_write> normed_out: array<f32>;
${BF16_WGSL_HELPERS}
var<workgroup> sh_inv: f32;

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let g = wgid.x;
  if (g >= p.num_gates) { return; }
  if (lid == 0u) {
    var tot: f32 = 0.0;
    let p_base = g * p.wgs_per_gate;
    for (var w = 0u; w < p.wgs_per_gate; w++) { tot += partials_in[p_base + w]; }
    sh_inv = inverseSqrt(tot / f32(p.hidden) + p.eps);
  }
  workgroupBarrier();
  let inv = sh_inv;
  let H = p.hidden;
  let pairs = H >> 1u;
  let n_base = p.norm_u32_offset + select(g * pairs, 0u, p.shared_norm != 0u);
  let base = g * H;
  var pi = lid;
  while (pi < pairs) {
    let np = norm_bf16[n_base + pi];
    let j = pi << 1u;
    normed_out[base + j] = mixed_in[base + j] * inv * unpack_bf16_lo(np);
    normed_out[base + j + 1u] = mixed_in[base + j + 1u] * inv * unpack_bf16_hi(np);
    pi += 256u;
  }
}
`;
}

/** Variant B (Single-WG-per-gate fused A/B baseline): G workgroups compute forget/gain + mix + RMSNorm in 1 pass. */
function msgGateUpMixNormFusedWGSL(subgroupsEnabled: boolean): string {
	const useSubgroups = canUseMessageSubgroups(subgroupsEnabled);
	const header = useSubgroups ? MESSAGE_SUBGROUP_HEADER : "";
	const reduce = useSubgroups
		? /* wgsl */ `
  let sg_ss = subgroupAdd(ss);
  if (subgroupElect()) { sh_red[sg_id] = sg_ss; }
  workgroupBarrier();
  if (lid == 0u) {
    var tot: f32 = 0.0;
    for (var s = 0u; s < sg_count; s++) { tot += sh_red[s]; }
    sh_inv = inverseSqrt(tot / f32(H) + p.eps);
  }
  workgroupBarrier();`
		: /* wgsl */ `
  sh_red[lid] = ss;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride >>= 1u) {
    if (lid < stride) { sh_red[lid] += sh_red[lid + stride]; }
    workgroupBarrier();
  }
  if (lid == 0u) { sh_inv = inverseSqrt(sh_red[0] / f32(H) + p.eps); }
  workgroupBarrier();`;
	const sgBuiltins = useSubgroups ? MESSAGE_SUBGROUP_BUILTINS : "";

	return /* wgsl */ `${header}
struct FusedUpParams {
  num_gates: u32,
  hidden: u32,
  gate_rank: u32,
  shared_h: u32,
  m_offset: u32,
  forget_u32_offset: u32,
  gain_u32_offset: u32,
  shared_norm: u32,
  norm_u32_offset: u32,
  eps: f32,
  _p0: u32,
  _p1: u32,
}
@group(0) @binding(0) var<uniform> p: FusedUpParams;
@group(0) @binding(1) var<storage, read> z_in: array<f32>;
@group(0) @binding(2) var<storage, read> h_in: array<f32>;
@group(0) @binding(3) var<storage, read> m_in: array<f32>;
@group(0) @binding(4) var<storage, read> fg_bf16: array<u32>;
@group(0) @binding(5) var<storage, read> norm_bf16: array<u32>;
@group(0) @binding(6) var<storage, read_write> normed_out: array<f32>;
${BF16_WGSL_HELPERS}
var<workgroup> sh_z: array<f32, 128>;
var<workgroup> sh_red: array<f32, 256>;
var<workgroup> sh_inv: f32;

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_index) lid: u32${sgBuiltins}
) {
  let g = wgid.x;
  if (g >= p.num_gates) { return; }
  let H = p.hidden;
  let R = p.gate_rank;
  let pairs = R >> 1u;
  if (lid < R) { sh_z[lid] = z_in[g * R + lid]; }
  workgroupBarrier();

  var ss: f32 = 0.0;
  var j = lid;
  while (j < H) {
    let f_base = p.forget_u32_offset + (g * H + j) * pairs;
    let g_base = p.gain_u32_offset + (g * H + j) * pairs;
    var f_acc: f32 = 0.0;
    var g_acc: f32 = 0.0;
    var pi = 0u;
    while (pi + 3u < pairs) {
      let r0 = pi << 1u;
      let z0 = sh_z[r0];      let z1 = sh_z[r0 + 1u];
      let z2 = sh_z[r0 + 2u]; let z3 = sh_z[r0 + 3u];
      let z4 = sh_z[r0 + 4u]; let z5 = sh_z[r0 + 5u];
      let z6 = sh_z[r0 + 6u]; let z7 = sh_z[r0 + 7u];
      let f0 = fg_bf16[f_base + pi];      let f1 = fg_bf16[f_base + pi + 1u];
      let f2 = fg_bf16[f_base + pi + 2u]; let f3 = fg_bf16[f_base + pi + 3u];
      let g0 = fg_bf16[g_base + pi];      let g1 = fg_bf16[g_base + pi + 1u];
      let g2 = fg_bf16[g_base + pi + 2u]; let g3 = fg_bf16[g_base + pi + 3u];
      f_acc += unpack_bf16_lo(f0) * z0 + unpack_bf16_hi(f0) * z1
             + unpack_bf16_lo(f1) * z2 + unpack_bf16_hi(f1) * z3
             + unpack_bf16_lo(f2) * z4 + unpack_bf16_hi(f2) * z5
             + unpack_bf16_lo(f3) * z6 + unpack_bf16_hi(f3) * z7;
      g_acc += unpack_bf16_lo(g0) * z0 + unpack_bf16_hi(g0) * z1
             + unpack_bf16_lo(g1) * z2 + unpack_bf16_hi(g1) * z3
             + unpack_bf16_lo(g2) * z4 + unpack_bf16_hi(g2) * z5
             + unpack_bf16_lo(g3) * z6 + unpack_bf16_hi(g3) * z7;
      pi += 4u;
    }
    while (pi < pairs) {
      let r0 = pi << 1u;
      let z0 = sh_z[r0];
      let z1 = sh_z[r0 + 1u];
      let fp = fg_bf16[f_base + pi];
      let gp = fg_bf16[g_base + pi];
      f_acc += unpack_bf16_lo(fp) * z0 + unpack_bf16_hi(fp) * z1;
      g_acc += unpack_bf16_lo(gp) * z0 + unpack_bf16_hi(gp) * z1;
      pi += 1u;
    }
    let f = safe_tanh(f_acc);
    let ga = safe_tanh(g_acc);
    let h_idx = select(g * H + j, j, p.shared_h != 0u);
    let m_idx = p.m_offset + g * H + j;
    let mv = (1.0 - f) * h_in[h_idx] + ga * m_in[m_idx];
    normed_out[g * H + j] = mv;
    ss += mv * mv;
    j += 256u;
  }
  ${reduce}
  let inv = sh_inv;
  let n_base = p.norm_u32_offset + select(g * (H >> 1u), 0u, p.shared_norm != 0u);
  j = lid;
  while (j < H) {
    let pk = norm_bf16[n_base + (j >> 1u)];
    let nw = select(unpack_bf16_lo(pk), unpack_bf16_hi(pk), (j & 1u) != 0u);
    normed_out[g * H + j] = normed_out[g * H + j] * inv * nw;
    j += 256u;
  }
}
`;
}

export function createInklingLoopRouterPipelines(
	device: GPUDevice,
	opts: { forceWorkgroup?: boolean; bf16DownOutput?: boolean; lazy?: boolean } = {},
): InklingLoopRouterPipelines {
	const useSubgroups = !opts.forceWorkgroup && device.features.has("subgroups");
	const bf16DownOutput = opts.bf16DownOutput ?? true;
	const supportsSubgroupId = globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("subgroup_id") ?? false;
	// Both dot products can assign a row to each subgroup only with 32 lanes and
	// real subgroup IDs. Local invocation indices do not define subgroup membership.
	const sgInfo = (
		device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }
	).adapterInfo;
	const subgroup32 =
		useSubgroups && supportsSubgroupId && sgInfo?.subgroupMinSize === 32 && sgInfo?.subgroupMaxSize === 32;
	const make = (label: string, code: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
		});
	const canSubgroups = useSubgroups && supportsSubgroupId;
	const out = {
		variant: { reduce: canSubgroups ? "subgroup" : "workgroup", bf16DownOutput },
	} as InklingLoopRouterPipelines;
	const lazy = opts.lazy === true;
	const bind = (key: keyof InklingLoopRouterPipelines, create: () => GPUComputePipeline) => {
		if (!lazy) {
			(out as unknown as Record<string, unknown>)[key] = create();
			return;
		}
		Object.defineProperty(out, key, {
			enumerable: true,
			configurable: true,
			get() {
				const value = create();
				Object.defineProperty(out, key, { value, enumerable: true, writable: false, configurable: false });
				return value;
			},
		});
	};
	bind("routerLogitsBf16", () => make("inkling_router_logits_bf16", routerLogitsBf16WGSL(subgroup32)));
	bind("routerSigmoidBiasTopK", () =>
		make("inkling_router_sigmoid_bias_topk", routerSigmoidBiasTopKWGSL(useSubgroups && supportsSubgroupId)),
	);
	bind("crossPassMessages", () => make("inkling_cross_pass_messages", crossPassMessagesWGSL(useSubgroups)));
	bind("msgGatePrep", () => make("inkling_msg_gate_prep", msgGatePrepWGSL(useSubgroups)));
	bind("msgGateDownBf16", () => make("inkling_msg_gate_down_bf16", msgGateDownBf16WGSL(subgroup32, bf16DownOutput)));
	bind("msgGateUpMixSplit", () => make("inkling_msg_gate_up_mix_split", msgGateUpMixSplitWGSL(useSubgroups)));
	bind("msgGatePostNorm", () => make("inkling_msg_gate_post_norm", msgGatePostNormWGSL()));
	bind("msgGateUpMixNormFused", () =>
		make("inkling_msg_gate_up_mix_norm_fused", msgGateUpMixNormFusedWGSL(useSubgroups)),
	);
	return out;
}

