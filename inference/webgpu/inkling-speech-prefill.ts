// SPDX-License-Identifier: MIT
// Sorrel's 16-row speech path, ported by Pipit from the paired M1 comparison (art_4ffec6ee34).
// Keep the serial reduction order through projection, attention, the message gates and the router.
import { createCptcStreamingPipelines, cptcStreamingDispatch, type CptcCodecSpec } from "../quant/inkling-cptc.ts";
import { q3aKRowWGSL } from "../quant/inkling-dense-q3.ts";
import { q25StreamingDispatch, q25StreamingWGSL, type Q25StreamingSpec } from "../quant/inkling-q25-streaming-moe.ts";
import type { InklingRealConfig } from "../runtime/inkling-real-types.ts";
import { msgGateDownFusedNormWGSL, msgGatePostNormVec4WGSL } from "./inkling-fused-visit-ops.ts";
import { msgGateUpMixSplitWGSL, routerLogitsBf16WGSL } from "./inkling-loop-router.ts";
import { INKLING_PREFILL_DYNAMIC_SCONV_ROWS_WGSL } from "./inkling-prefill.ts";

const SG32_HEADER_WGSL = `enable subgroups;
requires subgroup_id;
diagnostic(off, subgroup_uniformity);`;

const ROW_NORM_WGSL = /* wgsl */ `
struct RmsParams { tokens: u32, hidden: u32, eps: f32, _p0: u32 }
@group(0) @binding(0) var<uniform> p: RmsParams;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> Wbf16: array<u32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;
var<workgroup> sh_ss: array<f32, 128>;
var<workgroup> sh_inv: f32;

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
	let base = wg.x * p.hidden;
	let H = p.hidden;
	var acc = 0.0;
	var i = lid;
	while (i < H) {
		let v = X[base + i];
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
		let j = base + (pi << 1u);
		Out[j] = X[j] * inv * w0;
		Out[j + 1u] = X[j + 1u] * inv * w1;
		pi += 128u;
	}
}`;

const ROW_BOUND_WGSL = /* wgsl */ `${SG32_HEADER_WGSL}
var<workgroup> pieces: array<f32, 256>;
fn sum256(v: f32, sg: u32, count: u32) -> f32 {
	let k = subgroupAdd(v);
	workgroupBarrier();
	if (subgroupElect()) { pieces[sg] = k; }
	workgroupBarrier();
	var z = 0.0;
	for (var j = 0u; j < count; j++) { z += pieces[j]; }
	return z;
}

struct Params { tokens: u32, hidden: u32, eps: f32, pad: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> InputData: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32,
	@builtin(subgroup_id) sg: u32, @builtin(num_subgroups) count: u32) {

	let h = p.hidden >> 2u;
	let b = wg.x * h;
	var ss = 0.0;
	for (var i = lane; i < h; i += 256u) { let v = InputData[b + i]; ss += dot(v, v); }
	let inv = inverseSqrt(sum256(ss, sg, count) / f32(p.hidden) + p.eps);
	for (var i = lane; i < h; i += 256u) { dst[b + i] = InputData[b + i] * inv; }
}
`;

const ROW_ATTN_RES_WGSL = /* wgsl */ `enable subgroups;
requires subgroup_id;
const SCONV_INV_SCALE: f32 = 0.4472135954999579;
const S: u32 = 32u;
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
@group(0) @binding(1) var<storage, read> norm_blocks: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> CurX: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> queries: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> norm_w: array<u32>;
@group(0) @binding(5) var<storage, read_write> out: array<vec4<f32>>;


fn unpack_bf16_lo(p: u32) -> f32 { return bitcast<f32>((p & 0xffffu) << 16u); }
fn unpack_bf16_hi(p: u32) -> f32 { return bitcast<f32>(p & 0xffff0000u); }
fn unpack_bf16_vec4(p0: u32, p1: u32) -> vec4<f32> {
	return vec4<f32>(unpack_bf16_lo(p0), unpack_bf16_hi(p0), unpack_bf16_lo(p1), unpack_bf16_hi(p1));
}
fn round_bf16_f32(x: f32) -> f32 {
	let u = bitcast<u32>(x);
	if ((u & 0x7f800000u) == 0x7f800000u) { return x; }
	let lsb = (u >> 16u) & 1u;
	return bitcast<f32>((u + 0x7fffu + lsb) & 0xffff0000u);
}
fn round_bf16_vec4(v: vec4<f32>) -> vec4<f32> {
	return vec4<f32>(round_bf16_f32(v.x), round_bf16_f32(v.y), round_bf16_f32(v.z), round_bf16_f32(v.w));
}

var<workgroup> sh_res: array<vec4<f32>, 576>;
var<workgroup> sh_part: array<f32, 1536>; // [slot][subgroup] partial sums
var<workgroup> sh_dots: array<f32, 48>; // 3 queries x 16 states
var<workgroup> sh_wts: array<f32, 48>;  // 3 queries x 16 states

// Sum of the per-subgroup partials of one slot, in subgroup order (matches reduce256).
fn slot_total(slot: u32, nsg: u32) -> f32 {
	var acc: f32 = 0.0;
	for (var s = 0u; s < nsg; s++) { acc += sh_part[slot * S + s]; }
	return acc;
}

fn wg_sum(v: f32, lid: u32) -> f32 {
	sh_part[lid] = v;
	workgroupBarrier();
	for (var st = 128u; st > 0u; st >>= 1u) {
		if (lid < st) { sh_part[lid] += sh_part[lid + st]; }
		workgroupBarrier();
	}
	let tot = sh_part[0];
	workgroupBarrier();
	return tot;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32,
	@builtin(subgroup_id) sg_id: u32,
	@builtin(num_subgroups) nsg: u32) {
	let vec_h = p.hidden >> 2u;
	let apply_norm = p.applyNorm != 0u;
	let shared_norm = false;
	let norm_bf16 = false;
	let Q = p.numQueries;
	let eff_nb = p.numStates - 1u;
	let base = wg.y * vec_h;
	let span = p.numTokens * vec_h;
	var ss_prev: f32 = 0.0;
	var ss_res: f32 = 0.0;
	for (var i = lid; i < vec_h; i += 256u) {
		let r_out = CurX[base + i];
		ss_res += dot(r_out, r_out);
		sh_res[i] = r_out;
	}
	var tot_res: f32 = 0.0;
	var tot_prev: f32 = 0.0;
	if (nsg <= S) {
		if (lid < nsg) { sh_part[lid] = 0.0; sh_part[S + lid] = 0.0; }
		workgroupBarrier();
		let a = subgroupAdd(ss_res);
		let b = subgroupAdd(ss_prev);
		if (subgroupElect()) { sh_part[sg_id] = a; sh_part[S + sg_id] = b; }
		workgroupBarrier();
		tot_res = slot_total(0u, nsg);
		tot_prev = slot_total(1u, nsg);
		workgroupBarrier();
	} else {
		tot_res = wg_sum(ss_res, lid);
		tot_prev = wg_sum(ss_prev, lid);
	}
	let inv_res = inverseSqrt(tot_res / f32(p.hidden) + p.eps);

	// Pass 2: per-thread partial dots of all eff_nb cached blocks + live sh_res against Q=1..3 queries.
	// Subgroup totals land in sh_part[(b * 3 + q) * S + sg] when the count fits.
	let q_off = 0u;
	let scale = inverseSqrt(f32(p.hidden));
	if (nsg <= S) {
		let nslots = (eff_nb + 1u) * 3u;
		if (lid < nslots) {
			for (var s = 0u; s < nsg; s++) { sh_part[lid * S + s] = 0.0; }
		}
		workgroupBarrier();
	}
	for (var b = 0u; b < eff_nb; b++) {
		let b_base = b * span + base;
		var d0: f32 = 0.0;
		var d1: f32 = 0.0;
		var d2: f32 = 0.0;
		for (var i = lid; i < vec_h; i += 256u) {
			let nbv = norm_blocks[b_base + i];
			d0 += dot(nbv, queries[q_off + i]);
			if (Q > 1u) { d1 += dot(nbv, queries[q_off + vec_h + i]); }
			if (Q > 2u) { d2 += dot(nbv, queries[q_off + 2u * vec_h + i]); }
		}
		let v0 = d0;
		let v1 = d1;
		let v2 = d2;
		if (nsg <= S) {
			let s0 = subgroupAdd(v0);
			let s1 = subgroupAdd(v1);
			let s2 = subgroupAdd(v2);
			if (subgroupElect()) {
				sh_part[(b * 3u) * S + sg_id] = s0;
				sh_part[(b * 3u + 1u) * S + sg_id] = s1;
				sh_part[(b * 3u + 2u) * S + sg_id] = s2;
			}
		} else {
			let t0 = wg_sum(v0, lid);
			let t1 = wg_sum(v1, lid);
			let t2 = wg_sum(v2, lid);
			if (lid == 0u) {
				sh_dots[b] = t0 * scale;
				if (Q > 1u) { sh_dots[16u + b] = t1 * scale; }
				if (Q > 2u) { sh_dots[32u + b] = t2 * scale; }
			}
		}
	}
	{
		var d0: f32 = 0.0;
		var d1: f32 = 0.0;
		var d2: f32 = 0.0;
		for (var i = lid; i < vec_h; i += 256u) {
			let rv = sh_res[i];
			d0 += dot(rv, queries[q_off + i]);
			if (Q > 1u) { d1 += dot(rv, queries[q_off + vec_h + i]); }
			if (Q > 2u) { d2 += dot(rv, queries[q_off + 2u * vec_h + i]); }
		}
		let v0 = d0;
		let v1 = d1;
		let v2 = d2;
		if (nsg <= S) {
			let s0 = subgroupAdd(v0);
			let s1 = subgroupAdd(v1);
			let s2 = subgroupAdd(v2);
			if (subgroupElect()) {
				sh_part[(eff_nb * 3u) * S + sg_id] = s0;
				sh_part[(eff_nb * 3u + 1u) * S + sg_id] = s1;
				sh_part[(eff_nb * 3u + 2u) * S + sg_id] = s2;
			}
		} else {
			let t0 = wg_sum(v0, lid);
			let t1 = wg_sum(v1, lid);
			let t2 = wg_sum(v2, lid);
			if (lid == 0u) {
				sh_dots[eff_nb] = (t0 * inv_res) * scale;
				if (Q > 1u) { sh_dots[16u + eff_nb] = (t1 * inv_res) * scale; }
				if (Q > 2u) { sh_dots[32u + eff_nb] = (t2 * inv_res) * scale; }
			}
		}
	}
	if (nsg <= S) {
		workgroupBarrier();
		if (lid < (eff_nb + 1u) * 3u) {
			let b = lid / 3u;
			let q = lid - 3u * b;
			if (q < Q) {
				let t = slot_total(lid, nsg);
				sh_dots[q * 16u + b] = select(t * scale, (t * inv_res) * scale, b == eff_nb);
			}
		}
	}
	workgroupBarrier();

	// Softmax over eff_nb + 1 states for each query q in 0..Q-1
	if (lid < Q) {
		let q = lid;
		let base = q * 16u;
		var mx: f32 = sh_dots[base];
		for (var s = 1u; s <= eff_nb; s++) { mx = max(mx, sh_dots[base + s]); }
		var denom: f32 = 0.0;
		for (var s = 0u; s <= eff_nb; s++) {
			let e = exp(sh_dots[base + s] - mx);
			sh_wts[base + s] = e;
			denom += e;
		}
		let inv_d = 1.0 / denom;
		for (var s = 0u; s < eff_nb; s++) { sh_wts[base + s] *= inv_d; }
		sh_wts[base + eff_nb] = sh_wts[base + eff_nb] * inv_d * inv_res;
	}
	workgroupBarrier();

	// Pass 3: mix & optional RMSNorm for each query q in 0..Q-1 (reading norm_blocks ONCE across Q!)
	if (!apply_norm) {
		for (var i = lid; i < vec_h; i += 256u) {
			let rv = sh_res[i];
			var a0 = rv * sh_wts[eff_nb];
			var a1 = rv * sh_wts[16u + eff_nb];
			var a2 = rv * sh_wts[32u + eff_nb];
			for (var b = 0u; b < eff_nb; b++) {
				let nbv = norm_blocks[b * span + base + i];
				a0 += nbv * sh_wts[b];
				if (Q > 1u) { a1 += nbv * sh_wts[16u + b]; }
				if (Q > 2u) { a2 += nbv * sh_wts[32u + b]; }
			}
			out[base + i] = a0;
			if (Q > 1u) { out[base + span + i] = a1; }
			if (Q > 2u) { out[base + 2u * span + i] = a2; }
		}
	} else {
		var ss0: f32 = 0.0;
		var ss1: f32 = 0.0;
		var ss2: f32 = 0.0;
		for (var i = lid; i < vec_h; i += 256u) {
			let rv = sh_res[i];
			var a0 = rv * sh_wts[eff_nb];
			var a1 = rv * sh_wts[16u + eff_nb];
			var a2 = rv * sh_wts[32u + eff_nb];
			for (var b = 0u; b < eff_nb; b++) {
				let nbv = norm_blocks[b * span + base + i];
				a0 += nbv * sh_wts[b];
				if (Q > 1u) { a1 += nbv * sh_wts[16u + b]; }
				if (Q > 2u) { a2 += nbv * sh_wts[32u + b]; }
			}
			out[base + i] = a0;
			ss0 += dot(a0, a0);
			if (Q > 1u) { out[base + span + i] = a1; ss1 += dot(a1, a1); }
			if (Q > 2u) { out[base + 2u * span + i] = a2; ss2 += dot(a2, a2); }
		}
		var inv0: f32 = 1.0;
		var inv1: f32 = 1.0;
		var inv2: f32 = 1.0;
		if (nsg <= S) {
			if (lid < nsg) {
				sh_part[lid] = 0.0;
				sh_part[S + lid] = 0.0;
				sh_part[2u * S + lid] = 0.0;
			}
			workgroupBarrier();
			let a = subgroupAdd(ss0);
			let b = subgroupAdd(ss1);
			let c = subgroupAdd(ss2);
			if (subgroupElect()) { sh_part[sg_id] = a; sh_part[S + sg_id] = b; sh_part[2u * S + sg_id] = c; }
			workgroupBarrier();
			inv0 = inverseSqrt(slot_total(0u, nsg) / f32(p.hidden) + p.eps);
			if (Q > 1u) { inv1 = inverseSqrt(slot_total(1u, nsg) / f32(p.hidden) + p.eps); }
			if (Q > 2u) { inv2 = inverseSqrt(slot_total(2u, nsg) / f32(p.hidden) + p.eps); }
		} else {
			inv0 = inverseSqrt(wg_sum(ss0, lid) / f32(p.hidden) + p.eps);
			if (Q > 1u) { inv1 = inverseSqrt(wg_sum(ss1, lid) / f32(p.hidden) + p.eps); }
			if (Q > 2u) { inv2 = inverseSqrt(wg_sum(ss2, lid) / f32(p.hidden) + p.eps); }
		}
		for (var q = 0u; q < Q; q++) {
			let invq = select(select(inv0, inv1, q == 1u), inv2, q == 2u);
			let nw_q = select(q, 0u, shared_norm);
			let nw_base = select(nw_q * p.hidden, nw_q * (p.hidden >> 1u), norm_bf16);
			let o_base = base + q * span;
			for (var i = lid; i < vec_h; i += 256u) {
				var wv: vec4<f32>;
				if (norm_bf16) {
					let bi = nw_base + i * 2u;
					wv = unpack_bf16_vec4(norm_w[bi], norm_w[bi + 1u]);
				} else {
					let fi = nw_base + i * 4u;
					wv = vec4<f32>(
						bitcast<f32>(norm_w[fi]),
						bitcast<f32>(norm_w[fi + 1u]),
						bitcast<f32>(norm_w[fi + 2u]),
						bitcast<f32>(norm_w[fi + 3u]),
					);
				}
				out[o_base + i] = out[o_base + i] * invq * wv;
			}
		}
	}
}`;

const ROW_CROSS_WGSL = /* wgsl */ `${SG32_HEADER_WGSL}
var<workgroup> pieces: array<f32, 256>;
fn sum256(v: f32, sg: u32, count: u32) -> f32 {
	let k = subgroupAdd(v);
	workgroupBarrier();
	if (subgroupElect()) { pieces[sg] = k; }
	workgroupBarrier();
	var z = 0.0;
	for (var j = 0u; j < count; j++) { z += pieces[j]; }
	return z;
}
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
@group(0) @binding(2) var<storage, read> CurX: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> Query: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Out: array<vec4<f32>>;


var<workgroup> scores: array<f32, 16>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32,
	@builtin(subgroup_id) sg: u32, @builtin(num_subgroups) count: u32) {
	let h = p.hidden >> 2u;

	let srcStride = p.packedSrcLayout & 0xffffu;
	let stride = select(srcStride, p.numTokens, srcStride == 0u);
	let t = (p.packedSrcLayout >> 16u) + wg.y;
	let qBase = (p.queryOffset + wg.x) * h;
	let base = (p.startBlock * stride + t) * h;
	let last = p.cachedBlocks;

	let outBase = (wg.x * p.numTokens + wg.y) * h;
	let scale = inverseSqrt(f32(p.hidden));
	for (var k = 0u; k < last; k++) {
		var a = 0.0;
		for (var i = lane; i < h; i += 256u) { a += dot(Blocks[base + k * stride * h + i], Query[qBase + i]); }
		let d = sum256(a, sg, count);
		if (lane == 0u) { scores[k] = d * scale; }
	}
	var sx = 0.0;
	var dx = 0.0;
	for (var i = lane; i < h; i += 256u) {
		let v = CurX[t * h + i];
		sx += dot(v, v);
		dx += dot(v, Query[qBase + i]);
	}
	let ss = sum256(sx, sg, count);
	let d = sum256(dx, sg, count);
	let inv = inverseSqrt(ss / f32(p.hidden) + p.eps);
	if (lane == 0u) {
		scores[last] = (d * inv) * scale;
		var mx = scores[0u];
		for (var k = 1u; k <= last; k++) { mx = max(mx, scores[k]); }
		var den = 0.0;
		for (var k = 0u; k <= last; k++) {
			let w = exp(scores[k] - mx);
			den += w;
			scores[k] = w;
		}
		let q = 1.0 / den;
		for (var k = 0u; k < last; k++) { scores[k] *= q; }
		scores[last] = scores[last] * q * inv;
	}
	workgroupBarrier();
	var outSS = 0.0;
	for (var i = lane; i < h; i += 256u) {
		var z = CurX[t * h + i] * scores[last];
		for (var k = 0u; k < last; k++) { z += Blocks[base + k * stride * h + i] * scores[k]; }
		Out[outBase + i] = z;
		outSS += dot(z, z);
	}
}
`;

/** Compile only on the first eligible speech batch. Text and tree verification keep their original pipelines. */
export function createSpeechPrefillPipelines(device: GPUDevice, cfg: InklingRealConfig,
	codecs?: { w13: CptcCodecSpec; w2: CptcCodecSpec },
) {
	const mk = (name: string, code: string) => {
		const label = "speech_prefill_" + name;
		return device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
		});
	};
	const { hiddenSize: H, intermediateSize: I, numExpertsPerTok: topK } = cfg;
	const spec: Q25StreamingSpec = {
		decodeMode: "quad_f16", lanesPerRow: 4, rowsPerGroup: 1, wgThreads: 128,
		useSubgroups: true, gateCap: cfg.mlpGateSoftcap, upCap: cfg.mlpUpSoftcap,
	};
	// CPTC uses the same pair ordering and shared lookup as single-row decode.
	const cp = codecs && createCptcStreamingPipelines(device, {
		w13Codec: codecs.w13, w2Codec: codecs.w2, decodeMode: "sh_lut4096_buf",
		pairedTopK: topK, gateCap: cfg.mlpGateSoftcap, upCap: cfg.mlpUpSoftcap,
	});
	return {
		cptc: !!cp,
		rms: mk("rms", ROW_NORM_WGSL),
		q3: mk("q3", q3aKRowWGSL(4)),
		dynamic: mk("dynamic", INKLING_PREFILL_DYNAMIC_SCONV_ROWS_WGSL),
		boundary: mk("boundary", ROW_BOUND_WGSL),
		attention: mk("attention", ROW_ATTN_RES_WGSL),
		cross: mk("cross", ROW_CROSS_WGSL),
		down: mk("down", msgGateDownFusedNormWGSL(true, true, true)),
		mix: mk("mix", msgGateUpMixSplitWGSL(true, true)),
		norm: mk("norm", msgGatePostNormVec4WGSL(true)),
		router: mk("router", routerLogitsBf16WGSL(true, true)),
		pairGate: cp ? cp.gateUpPaired! : mk("gate", q25StreamingWGSL(spec, "gateUp", topK)),
		pairDown: cp ? cp.downPaired! : mk("project", q25StreamingWGSL(spec, "down", topK)),
		gateDispatch: cp ? cptcStreamingDispatch(cp.gateUpSpec, I, H, topK) : q25StreamingDispatch(spec, I, H, topK),
		downDispatch: cp ? cptcStreamingDispatch(cp.downSpec, H, I, topK) : q25StreamingDispatch(spec, H, I, topK),
	};
}
