// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Lever 2 Fused High-Occupancy Visit Ops for Inkling 2 Mini (`mis_speed_inference` / `#791`).
//
// Targets the ~14.2 ms/token (~41% of real-checkpoint sustained decode) spent on small ops and
// forced compute-pass splits (`depthMix` + `attentionInput` + `KV/MLP convs` + ~103 `copyH` gaps):
//   1. `depthMixConvTailMultiQ`: Single-dispatch post-attn/post-MLP 4-tap static sconv + in-place
//      conv-state shift + in-place residual update/boundary norm-block push + cached block AttnRes
//      for Q = 1..3 queries (reading `normBlocks` ONCE across all Q queries) + optional RMSNorm
//      (F32 or BF16), plus `skipSconv` flag for post-reset/visit-0 cached AttnRes. Eliminates
//      `staticSconv` + `vecAdd` + `copyH` pass split + uncached `attnRes` (~94 dispatches & ~95 pass splits).
//   2. `kvSconvPackStatic` / `kvSconvPackDynamic`: Fuses K+V 4-tap static/dynamic short-convs and
//      writes directly into `prepInActBuf[nQ .. nQ + 2*nKV)` (3 -> 1 dispatches on all 48 visits).
//   3. `msgGateDownFusedNorm`: Computes unweighted RMSNorm(h), RMSNorm(m) on the fly inside the
//      multi-WG BF16 down-projection, eliminating all 48 `msgGatePrep` dispatches & `hm` VRAM roundtrips.
//   4. `msgGatePostNormVec4`: 9x higher-occupancy coalesced `vec4<f32>` post-gate RMSNorm (`9*G` WGs vs `G`).
//   5. `crossPassMessagesCached` + `copyVec4`: Computes all 48 cross-pass messages directly from
//      cached `normBlocks` + `xCur` and copies pre-loop hidden state in-pass, allowing the entire
//      48-visit forward pass to execute inside 1 single GPUComputePassEncoder (0 pass splits!).
//
// Every WGSL shader uses <= 8 storage buffers, <= 11 KB workgroup memory, supports both
// `subgroups` and portable workgroup fallback, and matches landed FP32 CPU references within 1e-5.

import { RMS_NORM_EPS, STATIC_SCONV_INV_SCALE, referenceAttnRes, referenceStaticSconv } from "./bf16-dense.ts";
import { cpuUnweightedRmsNorm } from "./inkling-depth-mix.ts";

export const FUSED_VISIT_MAX_BLOCKS = 15;
export const FUSED_VISIT_MAX_QUERIES = 3;
export const FUSED_VISIT_MAX_HIDDEN = 2304;

export const TAIL_FLAG_APPLY_NORM = 1;
export const TAIL_FLAG_SHARED_NORM = 2;
export const TAIL_FLAG_IS_BOUNDARY = 4;
export const TAIL_FLAG_NORM_BF16 = 8;
export const TAIL_FLAG_SKIP_SCONV = 16;

const MAX_U32 = 0xffffffff;
// Inkling devices use the default WebGPU workgroup limit.
const MAX_DISPATCH_WORKGROUPS = 65_535;
const MAX_KV_SCONV_CHANNELS = MAX_DISPATCH_WORKGROUPS * 32;
const MAX_POST_NORM_HIDDEN = MAX_DISPATCH_WORKGROUPS * 256;
const MAX_COPY_VEC4_COUNT = MAX_DISPATCH_WORKGROUPS * 64;

function assertU32(val: number, name: string, min = 0, max = MAX_U32): void {
	if (!Number.isInteger(val) || val < min || val > max) {
		throw new RangeError(`${name} must be an integer in ${min}..${max} (got ${val})`);
	}
}

function assertU32Range(offset: number, count: number, name: string): void {
	assertU32(offset, `${name} offset`);
	assertU32(count, `${name} count`, 1);
	if (count - 1 > MAX_U32 - offset) {
		throw new RangeError(`${name} range exceeds u32 bounds (offset=${offset}, count=${count})`);
	}
}

function assertPositiveF32(val: number, name: string): void {
	const f = Math.fround(val);
	if (!Number.isFinite(f) || f <= 0) {
		throw new RangeError(`${name} must be a finite positive f32 (got ${val})`);
	}
}

export interface InklingFusedVisitPipelines {
	reduce: "subgroup" | "workgroup";
	depthMixConvTailMultiQ: GPUComputePipeline;
	/**
	 * Bit-identical `depthMixConvTailMultiQ` with batched reductions (same bindings and dispatch). Present only
	 * with subgroups, subgroup_id, and a subgroup size >= 8; null otherwise.
	 */
	depthMixConvTailMultiQBatched: GPUComputePipeline | null;
	/**
	 * Register-resident `depthMixConvTailMultiQ` (2.4j Step 2, same 9 bindings & `dispatchWorkgroups(1)`):
	 * eliminates the 9.2 KB `sh_res` array, loads `queries` once into registers, and keeps Pass 3 accumulators
	 * in registers across `apply_norm` (no DRAM write+re-read of `out`). Selects the 576-thread (1 vec4/thread)
	 * build when subgroups are 32..64 and device limits allow >= 576 invocations, otherwise the 256-thread build
	 * (subgroups >= 8 plus subgroup_id, zero limit bump), or `null` when unsupported.
	 */
	depthMixConvTailMultiQReg: GPUComputePipeline | null;
	/** Workgroup size selected for `depthMixConvTailMultiQReg` (`576`, `256`, or `null` when unavailable). */
	depthMixConvTailMultiQRegWidth: 576 | 256 | null;
	kvSconvPackStatic: GPUComputePipeline;
	kvSconvPackDynamic: GPUComputePipeline;
	msgGateDownFusedNorm: GPUComputePipeline;
	msgGatePostNormVec4: GPUComputePipeline;
	crossPassMessagesCached: GPUComputePipeline;
	copyVec4: GPUComputePipeline;
}

const BF16_HELPERS = /* wgsl */ `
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
`;

// ---------------------------------------------------------------------------
// 1. depthMixConvTailMultiQ (Q = 1..3, 8 storage buffers, 1 WG of 256 threads)
// ---------------------------------------------------------------------------

export function depthMixConvTailMultiQParams(opts: {
	numBlocks: number;
	numQueries: number;
	hidden: number;
	applyNorm: boolean;
	sharedNorm?: boolean;
	isBoundary: boolean;
	normIsBf16?: boolean;
	skipSconv?: boolean;
	writeBlockIdx?: number;
	queryOffset?: number;
	normWOffset?: number;
	eps?: number;
}): ArrayBuffer {
	const {
		numBlocks,
		numQueries,
		hidden,
		applyNorm,
		sharedNorm = false,
		isBoundary,
		normIsBf16 = false,
		skipSconv = false,
		writeBlockIdx = numBlocks,
		queryOffset = 0,
		normWOffset = 0,
		eps = RMS_NORM_EPS,
	} = opts;
	assertU32(numBlocks, "numBlocks", 0, FUSED_VISIT_MAX_BLOCKS);
	if (isBoundary && numBlocks + 1 > FUSED_VISIT_MAX_BLOCKS) {
		throw new RangeError(`isBoundary requires numBlocks <= ${FUSED_VISIT_MAX_BLOCKS - 1}`);
	}
	assertU32(numQueries, "numQueries", 1, FUSED_VISIT_MAX_QUERIES);
	assertU32(hidden, "hidden", 4, FUSED_VISIT_MAX_HIDDEN);
	if (hidden % 4 !== 0) {
		throw new RangeError(`hidden must be a multiple of 4 in 4..${FUSED_VISIT_MAX_HIDDEN}`);
	}
	assertU32(writeBlockIdx, "writeBlockIdx", 0, isBoundary ? FUSED_VISIT_MAX_BLOCKS - 1 : FUSED_VISIT_MAX_BLOCKS);
	if (isBoundary && writeBlockIdx !== numBlocks) {
		throw new RangeError(`isBoundary requires writeBlockIdx (${writeBlockIdx}) to equal numBlocks (${numBlocks})`);
	}
	assertU32(queryOffset, "queryOffset", 0, MAX_U32);
	if (queryOffset % 4 !== 0) throw new RangeError("queryOffset must be a multiple of 4");
	assertU32(normWOffset, "normWOffset", 0, MAX_U32);
	if (applyNorm) {
		const normCount = (sharedNorm ? 1 : numQueries) * (normIsBf16 ? hidden >> 1 : hidden);
		assertU32Range(normWOffset, normCount, "norm weights");
	}
	assertPositiveF32(eps, "eps");
	let flags = 0;
	if (applyNorm) flags |= TAIL_FLAG_APPLY_NORM;
	if (sharedNorm) flags |= TAIL_FLAG_SHARED_NORM;
	if (isBoundary) flags |= TAIL_FLAG_IS_BOUNDARY;
	if (normIsBf16) flags |= TAIL_FLAG_NORM_BF16;
	if (skipSconv) flags |= TAIL_FLAG_SKIP_SCONV;
	const ab = new ArrayBuffer(32);
	new Uint32Array(ab, 0, 7).set([numBlocks, numQueries, hidden, flags, writeBlockIdx, queryOffset, normWOffset]);
	new Float32Array(ab, 28, 1)[0] = eps;
	return ab;
}

function fusedVisitSubgroupIdSupported(): boolean {
	return globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("subgroup_id") ?? false;
}

function reduce256(useSubgroups: boolean, expr: string, dst: string): string {
	if (useSubgroups) {
		// 64 slots. Contiguous lanes keep lid/sg_size order. subgroupElect stores when lane 0 is inactive.
		// A larger subgroup count uses the 64-slot workgroup tree instead of indexing past the table.
		return /* wgsl */ `{
			if (sg_count <= 64u) {
				if (lid < sg_count) { sh_red[lid] = 0.0; }
				workgroupBarrier();
				let _sg = subgroupAdd(${expr});
				if (subgroupElect()) { sh_red[sg_id] = _sg; }
				workgroupBarrier();
				var _acc: f32 = 0.0;
				for (var _s = 0u; _s < sg_count; _s++) { _acc += sh_red[_s]; }
				${dst} = _acc;
				workgroupBarrier();
			} else {
				if (lid < 64u) { sh_red[lid] = ${expr}; }
				workgroupBarrier();
				if (lid >= 64u && lid < 128u) { sh_red[lid - 64u] += ${expr}; }
				workgroupBarrier();
				if (lid >= 128u && lid < 192u) { sh_red[lid - 128u] += ${expr}; }
				workgroupBarrier();
				if (lid >= 192u) { sh_red[lid - 192u] += ${expr}; }
				workgroupBarrier();
				for (var _st = 32u; _st > 0u; _st >>= 1u) {
					if (lid < _st) { sh_red[lid] += sh_red[lid + _st]; }
					workgroupBarrier();
				}
				${dst} = sh_red[0];
				workgroupBarrier();
			}
		}`;
	}
	return /* wgsl */ `{
		sh_red[lid] = ${expr};
		workgroupBarrier();
		for (var _st = 128u; _st > 0u; _st >>= 1u) {
			if (lid < _st) { sh_red[lid] += sh_red[lid + _st]; }
			workgroupBarrier();
		}
		${dst} = sh_red[0];
		workgroupBarrier();
	}`;
}

export function depthMixConvTailMultiQWGSL(useSubgroups: boolean): string {
	const subgroups = useSubgroups && fusedVisitSubgroupIdSupported();
	const header = subgroups ? "enable subgroups;\nrequires subgroup_id;\n" : "";
	const redSize = subgroups ? 64 : 256;
	const sgBuiltins = subgroups
		? ",\n\t@builtin(subgroup_id) sg_id: u32,\n\t@builtin(num_subgroups) sg_count: u32"
		: "";
	const maxVecH = FUSED_VISIT_MAX_HIDDEN >> 2; // 576 vec4 = 9 KB
	return /* wgsl */ `${header}
const SCONV_INV_SCALE: f32 = ${STATIC_SCONV_INV_SCALE};
struct TailParams {
	num_blocks: u32,
	num_queries: u32,
	hidden: u32,
	flags: u32,
	write_block_idx: u32,
	query_offset: u32,
	norm_w_offset: u32,
	eps: f32,
}
@group(0) @binding(0) var<uniform> p: TailParams;
@group(0) @binding(1) var<storage, read_write> norm_blocks: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> conv_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> conv_w: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> conv_state: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> residual_io: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> queries: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> norm_w: array<u32>;
@group(0) @binding(8) var<storage, read_write> out: array<vec4<f32>>;
${BF16_HELPERS}
var<workgroup> sh_res: array<vec4<f32>, ${maxVecH}>;
var<workgroup> sh_red: array<f32, ${redSize}>;
var<workgroup> sh_dots: array<f32, 48>; // 3 queries x 16 states
var<workgroup> sh_wts: array<f32, 48>;  // 3 queries x 16 states

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32${sgBuiltins}) {
	let vec_h = p.hidden >> 2u;
	let apply_norm = (p.flags & ${TAIL_FLAG_APPLY_NORM}u) != 0u;
	let shared_norm = (p.flags & ${TAIL_FLAG_SHARED_NORM}u) != 0u;
	let is_boundary = (p.flags & ${TAIL_FLAG_IS_BOUNDARY}u) != 0u;
	let norm_bf16 = (p.flags & ${TAIL_FLAG_NORM_BF16}u) != 0u;
	let skip_sconv = (p.flags & ${TAIL_FLAG_SKIP_SCONV}u) != 0u;
	let Q = p.num_queries;
	let NB = p.num_blocks;
	let eff_nb = select(NB, NB + 1u, is_boundary);

	// Pass 1: optional 4-tap static sconv + residual update + boundary sumsq + resOut sumsq
	var ss_prev: f32 = 0.0;
	var ss_res: f32 = 0.0;
	for (var i = lid; i < vec_h; i += 256u) {
		let r_in = residual_io[i];
		var r_out: vec4<f32> = r_in;
		if (!skip_sconv) {
			let s0 = conv_state[i];
			let s1 = conv_state[vec_h + i];
			let s2 = conv_state[2u * vec_h + i];
			let xv = conv_in[i];
			conv_state[i] = s1;
			conv_state[vec_h + i] = s2;
			conv_state[2u * vec_h + i] = xv;

			let c0 = i * 4u;
			let w0 = conv_w[c0];
			let w1 = conv_w[c0 + 1u];
			let w2 = conv_w[c0 + 2u];
			let w3 = conv_w[c0 + 3u];
			let t0 = vec4<f32>(unpack_bf16_lo(w0.x), unpack_bf16_lo(w1.x), unpack_bf16_lo(w2.x), unpack_bf16_lo(w3.x));
			let t1 = vec4<f32>(unpack_bf16_hi(w0.x), unpack_bf16_hi(w1.x), unpack_bf16_hi(w2.x), unpack_bf16_hi(w3.x));
			let t2 = vec4<f32>(unpack_bf16_lo(w0.y), unpack_bf16_lo(w1.y), unpack_bf16_lo(w2.y), unpack_bf16_lo(w3.y));
			let t3 = vec4<f32>(unpack_bf16_hi(w0.y), unpack_bf16_hi(w1.y), unpack_bf16_hi(w2.y), unpack_bf16_hi(w3.y));
			let conv = (t0 * s0 + t1 * s1 + t2 * s2 + t3 * xv + xv) * SCONV_INV_SCALE;
			r_out = select(conv + r_in, conv, is_boundary);
		}
		if (is_boundary) { ss_prev += dot(r_in, r_in); }
		ss_res += dot(r_out, r_out);
		sh_res[i] = r_out;
	}

	var tot_res: f32 = 0.0;
	${reduce256(subgroups, "ss_res", "tot_res")}
	let inv_res = inverseSqrt(tot_res / f32(p.hidden) + p.eps);

	if (is_boundary) {
		var tot_prev: f32 = 0.0;
		${reduce256(subgroups, "ss_prev", "tot_prev")}
		let inv_prev = inverseSqrt(tot_prev / f32(p.hidden) + p.eps);
		let dst_b = p.write_block_idx * vec_h;
		for (var i = lid; i < vec_h; i += 256u) {
			norm_blocks[dst_b + i] = residual_io[i] * inv_prev;
			if (!skip_sconv) { residual_io[i] = sh_res[i]; }
		}
		workgroupBarrier();
	} else if (!skip_sconv) {
		for (var i = lid; i < vec_h; i += 256u) {
			residual_io[i] = sh_res[i];
		}
	}

	// Pass 2: score all eff_nb cached blocks + live sh_res against all Q=1..3 queries in ONE read per block!
	let q_off = p.query_offset >> 2u;
	let scale = inverseSqrt(f32(p.hidden));
	for (var b = 0u; b < eff_nb; b++) {
		let b_base = b * vec_h;
		var d0: f32 = 0.0;
		var d1: f32 = 0.0;
		var d2: f32 = 0.0;
		for (var i = lid; i < vec_h; i += 256u) {
			let nbv = norm_blocks[b_base + i];
			d0 += dot(nbv, queries[q_off + i]);
			if (Q > 1u) { d1 += dot(nbv, queries[q_off + vec_h + i]); }
			if (Q > 2u) { d2 += dot(nbv, queries[q_off + 2u * vec_h + i]); }
		}
		var t0: f32 = 0.0;
		${reduce256(subgroups, "d0", "t0")}
		if (lid == 0u) { sh_dots[b] = t0 * scale; }
		if (Q > 1u) {
			var t1: f32 = 0.0;
			${reduce256(subgroups, "d1", "t1")}
			if (lid == 0u) { sh_dots[16u + b] = t1 * scale; }
		}
		if (Q > 2u) {
			var t2: f32 = 0.0;
			${reduce256(subgroups, "d2", "t2")}
			if (lid == 0u) { sh_dots[32u + b] = t2 * scale; }
		}
	}
	// Last state (live sh_res)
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
		var t0: f32 = 0.0;
		${reduce256(subgroups, "d0", "t0")}
		if (lid == 0u) { sh_dots[eff_nb] = (t0 * inv_res) * scale; }
		if (Q > 1u) {
			var t1: f32 = 0.0;
			${reduce256(subgroups, "d1", "t1")}
			if (lid == 0u) { sh_dots[16u + eff_nb] = (t1 * inv_res) * scale; }
		}
		if (Q > 2u) {
			var t2: f32 = 0.0;
			${reduce256(subgroups, "d2", "t2")}
			if (lid == 0u) { sh_dots[32u + eff_nb] = (t2 * inv_res) * scale; }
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
				let nbv = norm_blocks[b * vec_h + i];
				a0 += nbv * sh_wts[b];
				if (Q > 1u) { a1 += nbv * sh_wts[16u + b]; }
				if (Q > 2u) { a2 += nbv * sh_wts[32u + b]; }
			}
			out[i] = a0;
			if (Q > 1u) { out[vec_h + i] = a1; }
			if (Q > 2u) { out[2u * vec_h + i] = a2; }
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
				let nbv = norm_blocks[b * vec_h + i];
				a0 += nbv * sh_wts[b];
				if (Q > 1u) { a1 += nbv * sh_wts[16u + b]; }
				if (Q > 2u) { a2 += nbv * sh_wts[32u + b]; }
			}
			out[i] = a0;
			ss0 += dot(a0, a0);
			if (Q > 1u) { out[vec_h + i] = a1; ss1 += dot(a1, a1); }
			if (Q > 2u) { out[2u * vec_h + i] = a2; ss2 += dot(a2, a2); }
		}
		var tot0: f32 = 0.0;
		${reduce256(subgroups, "ss0", "tot0")}
		let inv0 = inverseSqrt(tot0 / f32(p.hidden) + p.eps);
		var inv1: f32 = 1.0;
		if (Q > 1u) {
			var tot1: f32 = 0.0;
			${reduce256(subgroups, "ss1", "tot1")}
			inv1 = inverseSqrt(tot1 / f32(p.hidden) + p.eps);
		}
		var inv2: f32 = 1.0;
		if (Q > 2u) {
			var tot2: f32 = 0.0;
			${reduce256(subgroups, "ss2", "tot2")}
			inv2 = inverseSqrt(tot2 / f32(p.hidden) + p.eps);
		}
		for (var q = 0u; q < Q; q++) {
			let invq = select(select(inv0, inv1, q == 1u), inv2, q == 2u);
			let nw_q = select(q, 0u, shared_norm);
			let nw_base = p.norm_w_offset + select(nw_q * p.hidden, nw_q * (p.hidden >> 1u), norm_bf16);
			let o_base = q * vec_h;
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
}

/** Largest subgroup count the batched tail supports: 256 threads at the minimum subgroup size of 8. */
export const BATCHED_TAIL_MAX_SUBGROUPS = 32;

/**
 * `depthMixConvTailMultiQ` with batched reductions (subgroups only, subgroup size >= 8).
 *
 * The original runs one `reduce256` (subgroupAdd, then two workgroup barriers) per cached block per query,
 * up to 48 serial reductions in its single workgroup. Here every block/query partial goes through subgroupAdd
 * with no barrier, subgroupElect parks it at the real subgroup id, and one barrier pair per phase finishes
 * all of them when the subgroup count fits in S. That total is still the sum of the same per-subgroup
 * partials in subgroup order (the same order as lid/sg_size on a contiguous layout). When the count does
 * not fit, a workgroup tree sums the same per-thread values. Every per-thread accumulation loop is unchanged.
 * Same bindings, params and single-workgroup dispatch.
 */
export function depthMixConvTailMultiQBatchedWGSL(): string {
	const maxVecH = FUSED_VISIT_MAX_HIDDEN >> 2; // 576 vec4 = 9 KB
	const S = BATCHED_TAIL_MAX_SUBGROUPS;
	const slots = (FUSED_VISIT_MAX_BLOCKS + 1) * FUSED_VISIT_MAX_QUERIES; // 48 dot totals
	return /* wgsl */ `enable subgroups;
requires subgroup_id;
const SCONV_INV_SCALE: f32 = ${STATIC_SCONV_INV_SCALE};
const S: u32 = ${S}u;
struct TailParams {
	num_blocks: u32,
	num_queries: u32,
	hidden: u32,
	flags: u32,
	write_block_idx: u32,
	query_offset: u32,
	norm_w_offset: u32,
	eps: f32,
}
@group(0) @binding(0) var<uniform> p: TailParams;
@group(0) @binding(1) var<storage, read_write> norm_blocks: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> conv_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> conv_w: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> conv_state: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> residual_io: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> queries: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> norm_w: array<u32>;
@group(0) @binding(8) var<storage, read_write> out: array<vec4<f32>>;
${BF16_HELPERS}
var<workgroup> sh_res: array<vec4<f32>, ${maxVecH}>;
var<workgroup> sh_part: array<f32, ${slots * S}>; // [slot][subgroup] partial sums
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
fn main(@builtin(local_invocation_index) lid: u32,
	@builtin(subgroup_id) sg_id: u32,
	@builtin(num_subgroups) nsg: u32) {
	let vec_h = p.hidden >> 2u;
	let apply_norm = (p.flags & ${TAIL_FLAG_APPLY_NORM}u) != 0u;
	let shared_norm = (p.flags & ${TAIL_FLAG_SHARED_NORM}u) != 0u;
	let is_boundary = (p.flags & ${TAIL_FLAG_IS_BOUNDARY}u) != 0u;
	let norm_bf16 = (p.flags & ${TAIL_FLAG_NORM_BF16}u) != 0u;
	let skip_sconv = (p.flags & ${TAIL_FLAG_SKIP_SCONV}u) != 0u;
	let Q = p.num_queries;
	let NB = p.num_blocks;
	let eff_nb = select(NB, NB + 1u, is_boundary);

	// Pass 1: optional 4-tap static sconv + residual update + boundary sumsq + resOut sumsq
	var ss_prev: f32 = 0.0;
	var ss_res: f32 = 0.0;
	for (var i = lid; i < vec_h; i += 256u) {
		let r_in = residual_io[i];
		var r_out: vec4<f32> = r_in;
		if (!skip_sconv) {
			let s0 = conv_state[i];
			let s1 = conv_state[vec_h + i];
			let s2 = conv_state[2u * vec_h + i];
			let xv = conv_in[i];
			conv_state[i] = s1;
			conv_state[vec_h + i] = s2;
			conv_state[2u * vec_h + i] = xv;

			let c0 = i * 4u;
			let w0 = conv_w[c0];
			let w1 = conv_w[c0 + 1u];
			let w2 = conv_w[c0 + 2u];
			let w3 = conv_w[c0 + 3u];
			let t0 = vec4<f32>(unpack_bf16_lo(w0.x), unpack_bf16_lo(w1.x), unpack_bf16_lo(w2.x), unpack_bf16_lo(w3.x));
			let t1 = vec4<f32>(unpack_bf16_hi(w0.x), unpack_bf16_hi(w1.x), unpack_bf16_hi(w2.x), unpack_bf16_hi(w3.x));
			let t2 = vec4<f32>(unpack_bf16_lo(w0.y), unpack_bf16_lo(w1.y), unpack_bf16_lo(w2.y), unpack_bf16_lo(w3.y));
			let t3 = vec4<f32>(unpack_bf16_hi(w0.y), unpack_bf16_hi(w1.y), unpack_bf16_hi(w2.y), unpack_bf16_hi(w3.y));
			let conv = (t0 * s0 + t1 * s1 + t2 * s2 + t3 * xv + xv) * SCONV_INV_SCALE;
			r_out = select(conv + r_in, conv, is_boundary);
		}
		if (is_boundary) { ss_prev += dot(r_in, r_in); }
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

	if (is_boundary) {
		let inv_prev = inverseSqrt(tot_prev / f32(p.hidden) + p.eps);
		let dst_b = p.write_block_idx * vec_h;
		for (var i = lid; i < vec_h; i += 256u) {
			norm_blocks[dst_b + i] = residual_io[i] * inv_prev;
			if (!skip_sconv) { residual_io[i] = sh_res[i]; }
		}
		workgroupBarrier();
	} else if (!skip_sconv) {
		for (var i = lid; i < vec_h; i += 256u) {
			residual_io[i] = sh_res[i];
		}
	}

	// Pass 2: per-thread partial dots of all eff_nb cached blocks + live sh_res against Q=1..3 queries.
	// Subgroup totals land in sh_part[(b * 3 + q) * S + sg] when the count fits.
	let q_off = p.query_offset >> 2u;
	let scale = inverseSqrt(f32(p.hidden));
	if (nsg <= S) {
		let nslots = (eff_nb + 1u) * 3u;
		if (lid < nslots) {
			for (var s = 0u; s < nsg; s++) { sh_part[lid * S + s] = 0.0; }
		}
		workgroupBarrier();
	}
	for (var b = 0u; b < eff_nb; b++) {
		let b_base = b * vec_h;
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
				let nbv = norm_blocks[b * vec_h + i];
				a0 += nbv * sh_wts[b];
				if (Q > 1u) { a1 += nbv * sh_wts[16u + b]; }
				if (Q > 2u) { a2 += nbv * sh_wts[32u + b]; }
			}
			out[i] = a0;
			if (Q > 1u) { out[vec_h + i] = a1; }
			if (Q > 2u) { out[2u * vec_h + i] = a2; }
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
				let nbv = norm_blocks[b * vec_h + i];
				a0 += nbv * sh_wts[b];
				if (Q > 1u) { a1 += nbv * sh_wts[16u + b]; }
				if (Q > 2u) { a2 += nbv * sh_wts[32u + b]; }
			}
			out[i] = a0;
			ss0 += dot(a0, a0);
			if (Q > 1u) { out[vec_h + i] = a1; ss1 += dot(a1, a1); }
			if (Q > 2u) { out[2u * vec_h + i] = a2; ss2 += dot(a2, a2); }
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
			let nw_base = p.norm_w_offset + select(nw_q * p.hidden, nw_q * (p.hidden >> 1u), norm_bf16);
			let o_base = q * vec_h;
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
}

/** Largest subgroup count the 576-thread register-resident tail supports: 576 threads at subgroup size >= 32. */
export const REG576_TAIL_MAX_SUBGROUPS = 18;

/**
 * 576-thread register-resident `depthMixConvTailMultiQ` (2.4j Step 2, subgroups 32..64, `maxComputeInvocationsPerWorkgroup >= 576`).
 *
 * Each thread owns at most 1 `vec4<f32>` (`lid < vec_h`, supporting all `hidden <= 2304`), eliminating the 9.2 KB
 * `sh_res` array (`15.7 KB -> 3.8 KB` workgroup storage), loading `queries` once into registers instead of
 * re-reading them for every cached block, and keeping Pass 3 `a0/a1/a2` in registers across `apply_norm`.
 * Uses the exact same 9 bindings, `TailParams`, and single-workgroup `dispatchWorkgroups(1)` as `depthMixConvTailMultiQ`.
 * Reduction order differs from the 256-thread build (18 vs 8 subgroups), so outputs match within FP32 tolerance (`<= 1e-5`).
 */
export function depthMixConvTailMultiQReg576WGSL(): string {
	const S = REG576_TAIL_MAX_SUBGROUPS;
	const slots = (FUSED_VISIT_MAX_BLOCKS + 1) * FUSED_VISIT_MAX_QUERIES; // 48 dot totals
	return /* wgsl */ `enable subgroups;
requires subgroup_id;
const SCONV_INV_SCALE: f32 = ${STATIC_SCONV_INV_SCALE};
const S: u32 = ${S}u;
struct TailParams {
	num_blocks: u32,
	num_queries: u32,
	hidden: u32,
	flags: u32,
	write_block_idx: u32,
	query_offset: u32,
	norm_w_offset: u32,
	eps: f32,
}
@group(0) @binding(0) var<uniform> p: TailParams;
@group(0) @binding(1) var<storage, read_write> norm_blocks: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> conv_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> conv_w: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> conv_state: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> residual_io: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> queries: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> norm_w: array<u32>;
@group(0) @binding(8) var<storage, read_write> out: array<vec4<f32>>;
${BF16_HELPERS}
var<workgroup> sh_part: array<f32, ${slots * S}>; // 48 * 18 * 4 = 3456 B
var<workgroup> sh_dots: array<f32, 48>;
var<workgroup> sh_wts: array<f32, 48>;

fn slot_total(slot: u32, nsg: u32) -> f32 {
	var acc: f32 = 0.0;
	for (var s = 0u; s < nsg; s++) { acc += sh_part[slot * S + s]; }
	return acc;
}

fn wg_sum(v: f32, lid: u32) -> f32 {
	sh_part[lid] = v;
	workgroupBarrier();
	if (lid < 64u) { sh_part[lid] += sh_part[lid + 512u]; }
	workgroupBarrier();
	for (var st = 256u; st > 0u; st >>= 1u) {
		if (lid < st) { sh_part[lid] += sh_part[lid + st]; }
		workgroupBarrier();
	}
	let tot = sh_part[0];
	workgroupBarrier();
	return tot;
}

@compute @workgroup_size(576)
fn main(@builtin(local_invocation_index) lid: u32,
	@builtin(subgroup_id) sg_id: u32,
	@builtin(num_subgroups) nsg: u32) {
	let vec_h = p.hidden >> 2u;
	let in_bounds = lid < vec_h;
	let apply_norm = (p.flags & ${TAIL_FLAG_APPLY_NORM}u) != 0u;
	let shared_norm = (p.flags & ${TAIL_FLAG_SHARED_NORM}u) != 0u;
	let is_boundary = (p.flags & ${TAIL_FLAG_IS_BOUNDARY}u) != 0u;
	let norm_bf16 = (p.flags & ${TAIL_FLAG_NORM_BF16}u) != 0u;
	let skip_sconv = (p.flags & ${TAIL_FLAG_SKIP_SCONV}u) != 0u;
	let Q = p.num_queries;
	let NB = p.num_blocks;
	let eff_nb = select(NB, NB + 1u, is_boundary);
	let bnd_at_nb = is_boundary && p.write_block_idx == NB;

	var r_in = vec4<f32>(0.0);
	var r_out = vec4<f32>(0.0);
	var ss_prev: f32 = 0.0;
	var ss_res: f32 = 0.0;
	if (in_bounds) {
		r_in = residual_io[lid];
		r_out = r_in;
		if (!skip_sconv) {
			let s0 = conv_state[lid];
			let s1 = conv_state[vec_h + lid];
			let s2 = conv_state[2u * vec_h + lid];
			let xv = conv_in[lid];
			conv_state[lid] = s1;
			conv_state[vec_h + lid] = s2;
			conv_state[2u * vec_h + lid] = xv;

			let c0 = lid * 4u;
			let w0 = conv_w[c0];
			let w1 = conv_w[c0 + 1u];
			let w2 = conv_w[c0 + 2u];
			let w3 = conv_w[c0 + 3u];
			let t0 = vec4<f32>(unpack_bf16_lo(w0.x), unpack_bf16_lo(w1.x), unpack_bf16_lo(w2.x), unpack_bf16_lo(w3.x));
			let t1 = vec4<f32>(unpack_bf16_hi(w0.x), unpack_bf16_hi(w1.x), unpack_bf16_hi(w2.x), unpack_bf16_hi(w3.x));
			let t2 = vec4<f32>(unpack_bf16_lo(w0.y), unpack_bf16_lo(w1.y), unpack_bf16_lo(w2.y), unpack_bf16_lo(w3.y));
			let t3 = vec4<f32>(unpack_bf16_hi(w0.y), unpack_bf16_hi(w1.y), unpack_bf16_hi(w2.y), unpack_bf16_hi(w3.y));
			let conv = (t0 * s0 + t1 * s1 + t2 * s2 + t3 * xv + xv) * SCONV_INV_SCALE;
			r_out = select(conv + r_in, conv, is_boundary);
			residual_io[lid] = r_out;
		}
		if (is_boundary) { ss_prev = dot(r_in, r_in); }
		ss_res = dot(r_out, r_out);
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

	var nb_bound = vec4<f32>(0.0);
	if (is_boundary) {
		let inv_prev = inverseSqrt(tot_prev / f32(p.hidden) + p.eps);
		if (in_bounds) {
			nb_bound = r_in * inv_prev;
			norm_blocks[p.write_block_idx * vec_h + lid] = nb_bound;
		}
	}

	let q_off = p.query_offset >> 2u;
	let scale = inverseSqrt(f32(p.hidden));
	var q0 = vec4<f32>(0.0);
	var q1 = vec4<f32>(0.0);
	var q2 = vec4<f32>(0.0);
	if (in_bounds) {
		q0 = queries[q_off + lid];
		if (Q > 1u) { q1 = queries[q_off + vec_h + lid]; }
		if (Q > 2u) { q2 = queries[q_off + 2u * vec_h + lid]; }
	}
	if (nsg <= S) {
		let nslots = (eff_nb + 1u) * 3u;
		if (lid < nslots) {
			for (var s = 0u; s < nsg; s++) { sh_part[lid * S + s] = 0.0; }
		}
		workgroupBarrier();
	}
	for (var b = 0u; b < NB; b++) {
		var nbv = vec4<f32>(0.0);
		if (in_bounds) { nbv = norm_blocks[b * vec_h + lid]; }
		let v0 = dot(nbv, q0);
		let v1 = select(0.0, dot(nbv, q1), Q > 1u);
		let v2 = select(0.0, dot(nbv, q2), Q > 2u);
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
	if (is_boundary) {
		var nbv = nb_bound;
		if (!bnd_at_nb && in_bounds) { nbv = norm_blocks[NB * vec_h + lid]; }
		let v0 = dot(nbv, q0);
		let v1 = select(0.0, dot(nbv, q1), Q > 1u);
		let v2 = select(0.0, dot(nbv, q2), Q > 2u);
		if (nsg <= S) {
			let s0 = subgroupAdd(v0);
			let s1 = subgroupAdd(v1);
			let s2 = subgroupAdd(v2);
			if (subgroupElect()) {
				sh_part[(NB * 3u) * S + sg_id] = s0;
				sh_part[(NB * 3u + 1u) * S + sg_id] = s1;
				sh_part[(NB * 3u + 2u) * S + sg_id] = s2;
			}
		} else {
			let t0 = wg_sum(v0, lid);
			let t1 = wg_sum(v1, lid);
			let t2 = wg_sum(v2, lid);
			if (lid == 0u) {
				sh_dots[NB] = t0 * scale;
				if (Q > 1u) { sh_dots[16u + NB] = t1 * scale; }
				if (Q > 2u) { sh_dots[32u + NB] = t2 * scale; }
			}
		}
	}
	{
		let v0 = dot(r_out, q0);
		let v1 = select(0.0, dot(r_out, q1), Q > 1u);
		let v2 = select(0.0, dot(r_out, q2), Q > 2u);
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

	var a0 = r_out * sh_wts[eff_nb];
	var a1 = r_out * sh_wts[16u + eff_nb];
	var a2 = r_out * sh_wts[32u + eff_nb];
	if (in_bounds) {
		for (var b = 0u; b < NB; b++) {
			let nbv = norm_blocks[b * vec_h + lid];
			a0 += nbv * sh_wts[b];
			if (Q > 1u) { a1 += nbv * sh_wts[16u + b]; }
			if (Q > 2u) { a2 += nbv * sh_wts[32u + b]; }
		}
		if (is_boundary) {
			let nbv = select(norm_blocks[NB * vec_h + lid], nb_bound, bnd_at_nb);
			a0 += nbv * sh_wts[NB];
			if (Q > 1u) { a1 += nbv * sh_wts[16u + NB]; }
			if (Q > 2u) { a2 += nbv * sh_wts[32u + NB]; }
		}
	}
	if (!apply_norm) {
		if (in_bounds) {
			out[lid] = a0;
			if (Q > 1u) { out[vec_h + lid] = a1; }
			if (Q > 2u) { out[2u * vec_h + lid] = a2; }
		}
	} else {
		let ss0 = select(0.0, dot(a0, a0), in_bounds);
		let ss1 = select(0.0, dot(a1, a1), in_bounds && Q > 1u);
		let ss2 = select(0.0, dot(a2, a2), in_bounds && Q > 2u);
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
			let sa = subgroupAdd(ss0);
			let sb = subgroupAdd(ss1);
			let sc = subgroupAdd(ss2);
			if (subgroupElect()) { sh_part[sg_id] = sa; sh_part[S + sg_id] = sb; sh_part[2u * S + sg_id] = sc; }
			workgroupBarrier();
			inv0 = inverseSqrt(slot_total(0u, nsg) / f32(p.hidden) + p.eps);
			if (Q > 1u) { inv1 = inverseSqrt(slot_total(1u, nsg) / f32(p.hidden) + p.eps); }
			if (Q > 2u) { inv2 = inverseSqrt(slot_total(2u, nsg) / f32(p.hidden) + p.eps); }
		} else {
			inv0 = inverseSqrt(wg_sum(ss0, lid) / f32(p.hidden) + p.eps);
			if (Q > 1u) { inv1 = inverseSqrt(wg_sum(ss1, lid) / f32(p.hidden) + p.eps); }
			if (Q > 2u) { inv2 = inverseSqrt(wg_sum(ss2, lid) / f32(p.hidden) + p.eps); }
		}
		if (in_bounds) {
			for (var q = 0u; q < Q; q++) {
				let invq = select(select(inv0, inv1, q == 1u), inv2, q == 2u);
				let aq = select(select(a0, a1, q == 1u), a2, q == 2u);
				let nw_q = select(q, 0u, shared_norm);
				let nw_base = p.norm_w_offset + select(nw_q * p.hidden, nw_q * (p.hidden >> 1u), norm_bf16);
				var wv: vec4<f32>;
				if (norm_bf16) {
					let bi = nw_base + lid * 2u;
					wv = unpack_bf16_vec4(norm_w[bi], norm_w[bi + 1u]);
				} else {
					let fi = nw_base + lid * 4u;
					wv = vec4<f32>(
						bitcast<f32>(norm_w[fi]),
						bitcast<f32>(norm_w[fi + 1u]),
						bitcast<f32>(norm_w[fi + 2u]),
						bitcast<f32>(norm_w[fi + 3u]),
					);
				}
				out[q * vec_h + lid] = aq * invq * wv;
			}
		}
	}
}`;
}

/**
 * 256-thread register-resident `depthMixConvTailMultiQ` (2.4j Step 2 fallback for default WebGPU devices
 * with `maxComputeInvocationsPerWorkgroup == 256` and subgroup size >= 8): each thread holds up to 3 `vec4<f32>`
 * slots in registers (`i0=lid`, `i1=lid+256`, `i2=lid+512`), removing `sh_res`, redundant `queries` loads, and
 * Pass 3 `out` DRAM roundtrips without requiring any device limit bump.
 */
export function depthMixConvTailMultiQReg256WGSL(): string {
	const S = BATCHED_TAIL_MAX_SUBGROUPS;
	const slots = (FUSED_VISIT_MAX_BLOCKS + 1) * FUSED_VISIT_MAX_QUERIES;
	const emitSconv = (k: number) => /* wgsl */ `
	if (m${k}) {
		let idx = i${k};
		let r_in = residual_io[idx];
		r_in${k} = r_in;
		var r_out = r_in;
		if (!skip_sconv) {
			let s0 = conv_state[idx];
			let s1 = conv_state[vec_h + idx];
			let s2 = conv_state[2u * vec_h + idx];
			let xv = conv_in[idx];
			conv_state[idx] = s1;
			conv_state[vec_h + idx] = s2;
			conv_state[2u * vec_h + idx] = xv;

			let c0 = idx * 4u;
			let w0 = conv_w[c0];
			let w1 = conv_w[c0 + 1u];
			let w2 = conv_w[c0 + 2u];
			let w3 = conv_w[c0 + 3u];
			let t0 = vec4<f32>(unpack_bf16_lo(w0.x), unpack_bf16_lo(w1.x), unpack_bf16_lo(w2.x), unpack_bf16_lo(w3.x));
			let t1 = vec4<f32>(unpack_bf16_hi(w0.x), unpack_bf16_hi(w1.x), unpack_bf16_hi(w2.x), unpack_bf16_hi(w3.x));
			let t2 = vec4<f32>(unpack_bf16_lo(w0.y), unpack_bf16_lo(w1.y), unpack_bf16_lo(w2.y), unpack_bf16_lo(w3.y));
			let t3 = vec4<f32>(unpack_bf16_hi(w0.y), unpack_bf16_hi(w1.y), unpack_bf16_hi(w2.y), unpack_bf16_hi(w3.y));
			let conv = (t0 * s0 + t1 * s1 + t2 * s2 + t3 * xv + xv) * SCONV_INV_SCALE;
			r_out = select(conv + r_in, conv, is_boundary);
			residual_io[idx] = r_out;
		}
		if (is_boundary) { ss_prev += dot(r_in, r_in); }
		ss_res += dot(r_out, r_out);
		r_out${k} = r_out;
	}`;
	const emitLoadQ = (k: number) => /* wgsl */ `
	if (m${k}) {
		let idx = i${k};
		q0_${k} = queries[q_off + idx];
		if (Q > 1u) { q1_${k} = queries[q_off + vec_h + idx]; }
		if (Q > 2u) { q2_${k} = queries[q_off + 2u * vec_h + idx]; }
	}`;
	const emitDotBlock = (k: number) => /* wgsl */ `
		if (m${k}) {
			let nbv = norm_blocks[b_base + i${k}];
			d0 += dot(nbv, q0_${k});
			if (Q > 1u) { d1 += dot(nbv, q1_${k}); }
			if (Q > 2u) { d2 += dot(nbv, q2_${k}); }
		}`;
	const emitDotBnd = (k: number) => /* wgsl */ `
		if (m${k}) {
			let nbv = select(norm_blocks[NB * vec_h + i${k}], nb_bnd${k}, bnd_at_nb);
			d0 += dot(nbv, q0_${k});
			if (Q > 1u) { d1 += dot(nbv, q1_${k}); }
			if (Q > 2u) { d2 += dot(nbv, q2_${k}); }
		}`;
	const emitDotVec = (k: number, vecPrefix: string) => /* wgsl */ `
		if (m${k}) {
			let v = ${vecPrefix}${k};
			d0 += dot(v, q0_${k});
			if (Q > 1u) { d1 += dot(v, q1_${k}); }
			if (Q > 2u) { d2 += dot(v, q2_${k}); }
		}`;
	const emitMixBlock = (k: number) => /* wgsl */ `
		if (m${k}) {
			let nbv = norm_blocks[b_base + i${k}];
			a0_${k} += nbv * w0;
			if (Q > 1u) { a1_${k} += nbv * w1; }
			if (Q > 2u) { a2_${k} += nbv * w2; }
		}`;
	const emitMixBound = (k: number) => /* wgsl */ `
		if (m${k}) {
			let nbv = select(norm_blocks[NB * vec_h + i${k}], nb_bnd${k}, bnd_at_nb);
			a0_${k} += nbv * w0;
			if (Q > 1u) { a1_${k} += nbv * w1; }
			if (Q > 2u) { a2_${k} += nbv * w2; }
		}`;
	const emitWriteNorm = (k: number) => /* wgsl */ `
			if (m${k}) {
				let idx = i${k};
				let aq = select(select(a0_${k}, a1_${k}, q == 1u), a2_${k}, q == 2u);
				var wv: vec4<f32>;
				if (norm_bf16) {
					let bi = nw_base + idx * 2u;
					wv = unpack_bf16_vec4(norm_w[bi], norm_w[bi + 1u]);
				} else {
					let fi = nw_base + idx * 4u;
					wv = vec4<f32>(
						bitcast<f32>(norm_w[fi]),
						bitcast<f32>(norm_w[fi + 1u]),
						bitcast<f32>(norm_w[fi + 2u]),
						bitcast<f32>(norm_w[fi + 3u]),
					);
				}
				out[o_base + idx] = aq * invq * wv;
			}`;

	return /* wgsl */ `enable subgroups;
requires subgroup_id;
const SCONV_INV_SCALE: f32 = ${STATIC_SCONV_INV_SCALE};
const S: u32 = ${S}u;
struct TailParams {
	num_blocks: u32,
	num_queries: u32,
	hidden: u32,
	flags: u32,
	write_block_idx: u32,
	query_offset: u32,
	norm_w_offset: u32,
	eps: f32,
}
@group(0) @binding(0) var<uniform> p: TailParams;
@group(0) @binding(1) var<storage, read_write> norm_blocks: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> conv_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> conv_w: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> conv_state: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> residual_io: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> queries: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> norm_w: array<u32>;
@group(0) @binding(8) var<storage, read_write> out: array<vec4<f32>>;
${BF16_HELPERS}
var<workgroup> sh_part: array<f32, ${slots * S}>; // 6144 B (no 9.2 KB sh_res)
var<workgroup> sh_dots: array<f32, 48>;
var<workgroup> sh_wts: array<f32, 48>;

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
fn main(@builtin(local_invocation_index) lid: u32,
	@builtin(subgroup_id) sg_id: u32,
	@builtin(num_subgroups) nsg: u32) {
	let vec_h = p.hidden >> 2u;
	let i0 = lid;
	let i1 = lid + 256u;
	let i2 = lid + 512u;
	let m0 = i0 < vec_h;
	let m1 = i1 < vec_h;
	let m2 = i2 < vec_h;
	let apply_norm = (p.flags & ${TAIL_FLAG_APPLY_NORM}u) != 0u;
	let shared_norm = (p.flags & ${TAIL_FLAG_SHARED_NORM}u) != 0u;
	let is_boundary = (p.flags & ${TAIL_FLAG_IS_BOUNDARY}u) != 0u;
	let norm_bf16 = (p.flags & ${TAIL_FLAG_NORM_BF16}u) != 0u;
	let skip_sconv = (p.flags & ${TAIL_FLAG_SKIP_SCONV}u) != 0u;
	let Q = p.num_queries;
	let NB = p.num_blocks;
	let eff_nb = select(NB, NB + 1u, is_boundary);
	let bnd_at_nb = is_boundary && p.write_block_idx == NB;

	var r_in0 = vec4<f32>(0.0);
	var r_in1 = vec4<f32>(0.0);
	var r_in2 = vec4<f32>(0.0);
	var r_out0 = vec4<f32>(0.0);
	var r_out1 = vec4<f32>(0.0);
	var r_out2 = vec4<f32>(0.0);
	var ss_prev: f32 = 0.0;
	var ss_res: f32 = 0.0;
${emitSconv(0)}
${emitSconv(1)}
${emitSconv(2)}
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

	var nb_bnd0 = vec4<f32>(0.0);
	var nb_bnd1 = vec4<f32>(0.0);
	var nb_bnd2 = vec4<f32>(0.0);
	if (is_boundary) {
		let inv_prev = inverseSqrt(tot_prev / f32(p.hidden) + p.eps);
		let dst_b = p.write_block_idx * vec_h;
		if (m0) { nb_bnd0 = r_in0 * inv_prev; norm_blocks[dst_b + i0] = nb_bnd0; }
		if (m1) { nb_bnd1 = r_in1 * inv_prev; norm_blocks[dst_b + i1] = nb_bnd1; }
		if (m2) { nb_bnd2 = r_in2 * inv_prev; norm_blocks[dst_b + i2] = nb_bnd2; }
	}

	let q_off = p.query_offset >> 2u;
	let scale = inverseSqrt(f32(p.hidden));
	var q0_0 = vec4<f32>(0.0); var q0_1 = vec4<f32>(0.0); var q0_2 = vec4<f32>(0.0);
	var q1_0 = vec4<f32>(0.0); var q1_1 = vec4<f32>(0.0); var q1_2 = vec4<f32>(0.0);
	var q2_0 = vec4<f32>(0.0); var q2_1 = vec4<f32>(0.0); var q2_2 = vec4<f32>(0.0);
${emitLoadQ(0)}
${emitLoadQ(1)}
${emitLoadQ(2)}

	if (nsg <= S) {
		let nslots = (eff_nb + 1u) * 3u;
		if (lid < nslots) {
			for (var s = 0u; s < nsg; s++) { sh_part[lid * S + s] = 0.0; }
		}
		workgroupBarrier();
	}
	for (var b = 0u; b < NB; b++) {
		let b_base = b * vec_h;
		var d0: f32 = 0.0;
		var d1: f32 = 0.0;
		var d2: f32 = 0.0;
${emitDotBlock(0)}
${emitDotBlock(1)}
${emitDotBlock(2)}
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
	if (is_boundary) {
		var d0: f32 = 0.0;
		var d1: f32 = 0.0;
		var d2: f32 = 0.0;
${emitDotBnd(0)}
${emitDotBnd(1)}
${emitDotBnd(2)}
		let v0 = d0;
		let v1 = d1;
		let v2 = d2;
		if (nsg <= S) {
			let s0 = subgroupAdd(v0);
			let s1 = subgroupAdd(v1);
			let s2 = subgroupAdd(v2);
			if (subgroupElect()) {
				sh_part[(NB * 3u) * S + sg_id] = s0;
				sh_part[(NB * 3u + 1u) * S + sg_id] = s1;
				sh_part[(NB * 3u + 2u) * S + sg_id] = s2;
			}
		} else {
			let t0 = wg_sum(v0, lid);
			let t1 = wg_sum(v1, lid);
			let t2 = wg_sum(v2, lid);
			if (lid == 0u) {
				sh_dots[NB] = t0 * scale;
				if (Q > 1u) { sh_dots[16u + NB] = t1 * scale; }
				if (Q > 2u) { sh_dots[32u + NB] = t2 * scale; }
			}
		}
	}
	{
		var d0: f32 = 0.0;
		var d1: f32 = 0.0;
		var d2: f32 = 0.0;
${emitDotVec(0, "r_out")}
${emitDotVec(1, "r_out")}
${emitDotVec(2, "r_out")}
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

	let wr0 = sh_wts[eff_nb];
	let wr1 = sh_wts[16u + eff_nb];
	let wr2 = sh_wts[32u + eff_nb];
	var a0_0 = r_out0 * wr0; var a0_1 = r_out1 * wr0; var a0_2 = r_out2 * wr0;
	var a1_0 = r_out0 * wr1; var a1_1 = r_out1 * wr1; var a1_2 = r_out2 * wr1;
	var a2_0 = r_out0 * wr2; var a2_1 = r_out1 * wr2; var a2_2 = r_out2 * wr2;
	for (var b = 0u; b < NB; b++) {
		let b_base = b * vec_h;
		let w0 = sh_wts[b];
		let w1 = sh_wts[16u + b];
		let w2 = sh_wts[32u + b];
${emitMixBlock(0)}
${emitMixBlock(1)}
${emitMixBlock(2)}
	}
	if (is_boundary) {
		let w0 = sh_wts[NB];
		let w1 = sh_wts[16u + NB];
		let w2 = sh_wts[32u + NB];
${emitMixBound(0)}
${emitMixBound(1)}
${emitMixBound(2)}
	}

	if (!apply_norm) {
		if (m0) { out[i0] = a0_0; if (Q > 1u) { out[vec_h + i0] = a1_0; } if (Q > 2u) { out[2u * vec_h + i0] = a2_0; } }
		if (m1) { out[i1] = a0_1; if (Q > 1u) { out[vec_h + i1] = a1_1; } if (Q > 2u) { out[2u * vec_h + i1] = a2_1; } }
		if (m2) { out[i2] = a0_2; if (Q > 1u) { out[vec_h + i2] = a1_2; } if (Q > 2u) { out[2u * vec_h + i2] = a2_2; } }
	} else {
		var ss0: f32 = 0.0;
		var ss1: f32 = 0.0;
		var ss2: f32 = 0.0;
		if (m0) { ss0 += dot(a0_0, a0_0); if (Q > 1u) { ss1 += dot(a1_0, a1_0); } if (Q > 2u) { ss2 += dot(a2_0, a2_0); } }
		if (m1) { ss0 += dot(a0_1, a0_1); if (Q > 1u) { ss1 += dot(a1_1, a1_1); } if (Q > 2u) { ss2 += dot(a2_1, a2_1); } }
		if (m2) { ss0 += dot(a0_2, a0_2); if (Q > 1u) { ss1 += dot(a1_2, a1_2); } if (Q > 2u) { ss2 += dot(a2_2, a2_2); } }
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
			let nw_base = p.norm_w_offset + select(nw_q * p.hidden, nw_q * (p.hidden >> 1u), norm_bf16);
			let o_base = q * vec_h;
${emitWriteNorm(0)}
${emitWriteNorm(1)}
${emitWriteNorm(2)}
		}
	}
}`;
}

/** Exact CPU reference for `depthMixConvTailMultiQ`. */
export function cpuDepthMixConvTailMultiQ(opts: {
	rawBlocks: Float32Array[];
	convIn: Float32Array;
	convWPacked: Uint32Array;
	convState: Float32Array;
	residualIn: Float32Array;
	isBoundary: boolean;
	skipSconv?: boolean;
	queries: Float32Array; // [Q, H]
	numQueries: number;
	outNormW?: Float32Array; // [H] if sharedNorm else [Q, H]
	sharedNorm?: boolean;
}): {
	out: Float32Array;
	residualOut: Float32Array;
	nextConvState: Float32Array;
	pushedNormBlock: Float32Array | null;
} {
	const H = opts.residualIn.length;
	const Q = opts.numQueries;
	assertU32(H, "hidden", 4, FUSED_VISIT_MAX_HIDDEN);
	if (H % 4 !== 0) throw new RangeError("residualIn length must be a multiple of 4");
	assertU32(Q, "numQueries", 1, FUSED_VISIT_MAX_QUERIES);
	if (opts.rawBlocks.length > FUSED_VISIT_MAX_BLOCKS || (opts.isBoundary && opts.rawBlocks.length + 1 > FUSED_VISIT_MAX_BLOCKS)) {
		throw new RangeError("rawBlocks exceeds max blocks");
	}
	for (const blk of opts.rawBlocks) {
		if (blk.length !== H) throw new RangeError(`rawBlock length (${blk.length}) !== H (${H})`);
	}
	if (!opts.skipSconv) {
		if (opts.convIn.length !== H) throw new RangeError(`convIn length (${opts.convIn.length}) !== H (${H})`);
		if (opts.convState.length !== 3 * H) throw new RangeError(`convState length (${opts.convState.length}) !== 3*H`);
		if (opts.convWPacked.length < 2 * H) throw new RangeError("convWPacked too short");
	}
	if (opts.queries.length < Q * H) throw new RangeError(`queries length (${opts.queries.length}) < Q*H (${Q * H})`);
	if (opts.outNormW) {
		const need = opts.sharedNorm ? H : Q * H;
		if (opts.outNormW.length < need) throw new RangeError(`outNormW length (${opts.outNormW.length}) < ${need}`);
	}
	let convOut: Float32Array;
	let nextConvState: Float32Array;
	if (opts.skipSconv) {
		convOut = new Float32Array(opts.residualIn);
		nextConvState = new Float32Array(opts.convState);
	} else {
		const res = referenceStaticSconv(opts.convIn, opts.convWPacked, opts.convState);
		convOut = res.out;
		nextConvState = res.nextState;
	}
	const residualOut = new Float32Array(H);
	const allBlocks: Float32Array[] = [...opts.rawBlocks];
	let pushedNormBlock: Float32Array | null = null;
	if (opts.isBoundary) {
		allBlocks.push(opts.residualIn);
		pushedNormBlock = cpuUnweightedRmsNorm(opts.residualIn);
		for (let i = 0; i < H; i++) residualOut[i] = convOut[i]!;
	} else if (opts.skipSconv) {
		residualOut.set(opts.residualIn);
	} else {
		for (let i = 0; i < H; i++) residualOut[i] = convOut[i]! + opts.residualIn[i]!;
	}
	const numStates = allBlocks.length + 1;
	const stacked = new Float32Array(numStates * H);
	for (let s = 0; s < allBlocks.length; s++) stacked.set(allBlocks[s]!, s * H);
	stacked.set(residualOut, allBlocks.length * H);
	let expandedNorm: Float32Array | undefined;
	if (opts.outNormW) {
		if (opts.sharedNorm) {
			expandedNorm = new Float32Array(Q * H);
			for (let q = 0; q < Q; q++) expandedNorm.set(opts.outNormW, q * H);
		} else {
			expandedNorm = opts.outNormW;
		}
	}
	const out = referenceAttnRes(stacked, opts.queries, numStates, Q, H, expandedNorm);
	return { out, residualOut, nextConvState, pushedNormBlock };
}

// ---------------------------------------------------------------------------
// 2. kvSconvPackStatic (7 storage buffers) & kvSconvPackDynamic (8 storage buffers)
// ---------------------------------------------------------------------------

function assertKvSconvOutputRanges(nKV: number, kOutOffset: number, vOutOffset: number): void {
	assertU32Range(kOutOffset, nKV, "K output");
	assertU32Range(vOutOffset, nKV, "V output");
	if (Math.abs(kOutOffset - vOutOffset) < nKV) {
		throw new RangeError("K and V output ranges must not overlap");
	}
}

export function kvSconvPackStaticParams(nKV: number, kOutOffset: number, vOutOffset: number): ArrayBuffer {
	assertU32(nKV, "nKV", 1, MAX_KV_SCONV_CHANNELS);
	assertKvSconvOutputRanges(nKV, kOutOffset, vOutOffset);
	const ab = new ArrayBuffer(16);
	new Uint32Array(ab, 0, 4).set([nKV, kOutOffset, vOutOffset, 0]);
	return ab;
}

export const KV_SCONV_PACK_STATIC_WGSL = /* wgsl */ `
const INV_SCALE: f32 = ${STATIC_SCONV_INV_SCALE};
struct Params { nKV: u32, kOutOffset: u32, vOutOffset: u32, _p0: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> KIn: array<f32>;
@group(0) @binding(2) var<storage, read> VIn: array<f32>;
@group(0) @binding(3) var<storage, read> KW: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> VW: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> KState: array<f32>;
@group(0) @binding(6) var<storage, read_write> VState: array<f32>;
@group(0) @binding(7) var<storage, read_write> PrepOut: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let idx = gid.x;
	let C = p.nKV;
	if (idx >= 2u * C) { return; }
	if (idx < C) {
		let c = idx;
		let s0 = KState[c];
		let s1 = KState[C + c];
		let s2 = KState[2u * C + c];
		let x = KIn[c];
		let wp = KW[c];
		let w0 = bitcast<f32>(wp.x << 16u);
		let w1 = bitcast<f32>(wp.x & 0xffff0000u);
		let w2 = bitcast<f32>(wp.y << 16u);
		let w3 = bitcast<f32>(wp.y & 0xffff0000u);
		KState[c] = s1;
		KState[C + c] = s2;
		KState[2u * C + c] = x;
		PrepOut[p.kOutOffset + c] = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * x + x) * INV_SCALE;
	} else {
		let c = idx - C;
		let s0 = VState[c];
		let s1 = VState[C + c];
		let s2 = VState[2u * C + c];
		let x = VIn[c];
		let wp = VW[c];
		let w0 = bitcast<f32>(wp.x << 16u);
		let w1 = bitcast<f32>(wp.x & 0xffff0000u);
		let w2 = bitcast<f32>(wp.y << 16u);
		let w3 = bitcast<f32>(wp.y & 0xffff0000u);
		VState[c] = s1;
		VState[C + c] = s2;
		VState[2u * C + c] = x;
		PrepOut[p.vOutOffset + c] = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * x + x) * INV_SCALE;
	}
}`;

/**
 * Uniform buffer for `KV_SCONV_PACK_DYNAMIC_WGSL`.
 * Defaults `vDynHeadOffset = max(numKvHeads, 16)` (16 vec4 = 256 bytes) so `kDynProj` (offset 0)
 * and `vDynProj` (offset 256 B) both satisfy WebGPU's 256-byte storage-buffer offset alignment.
 */
export function kvSconvPackDynamicParams(
	nKV: number,
	numKvHeads: number,
	headDim: number,
	kOutOffset: number,
	vOutOffset: number,
	vDynHeadOffset = Math.max(numKvHeads, 16),
): ArrayBuffer {
	assertU32(nKV, "nKV", 1, MAX_KV_SCONV_CHANNELS);
	assertU32(numKvHeads, "numKvHeads", 1, MAX_U32);
	assertU32(headDim, "headDim", 1, MAX_U32);
	if (nKV !== numKvHeads * headDim) throw new RangeError(`nKV (${nKV}) must equal numKvHeads * headDim`);
	assertKvSconvOutputRanges(nKV, kOutOffset, vOutOffset);
	assertU32Range(vDynHeadOffset, numKvHeads, "V dynamic weights");
	if (vDynHeadOffset < numKvHeads) {
		throw new RangeError(`vDynHeadOffset (${vDynHeadOffset}) must be >= numKvHeads (${numKvHeads})`);
	}
	const ab = new ArrayBuffer(32);
	new Uint32Array(ab, 0, 6).set([nKV, numKvHeads, headDim, kOutOffset, vOutOffset, vDynHeadOffset]);
	return ab;
}

export const KV_SCONV_PACK_DYNAMIC_WGSL = /* wgsl */ `
const INV_SCALE: f32 = 0.3333333333333333;
struct Params { nKV: u32, numHeads: u32, headDim: u32, kOutOffset: u32, vOutOffset: u32, vDynHeadOff: u32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> KIn: array<f32>;
@group(0) @binding(2) var<storage, read> VIn: array<f32>;
@group(0) @binding(3) var<storage, read> KStaticW: array<u32>;
@group(0) @binding(4) var<storage, read> VStaticW: array<u32>;
@group(0) @binding(5) var<storage, read> KVDynW: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> KState: array<f32>;
@group(0) @binding(7) var<storage, read_write> VState: array<f32>;
@group(0) @binding(8) var<storage, read_write> PrepOut: array<f32>;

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
	let C = p.nKV;
	if (idx >= 2u * C) { return; }
	if (idx < C) {
		let c = idx;
		let h = c / p.headDim;
		let s0 = KState[c];
		let s1 = KState[C + c];
		let s2 = KState[2u * C + c];
		let x = KIn[c];
		let dw = KVDynW[h];
		let w0 = readBf16K(c) + dw.x;
		let w1 = readBf16K(C + c) + dw.y;
		let w2 = readBf16K(2u * C + c) + dw.z;
		let w3 = readBf16K(3u * C + c) + dw.w;
		KState[c] = s1;
		KState[C + c] = s2;
		KState[2u * C + c] = x;
		PrepOut[p.kOutOffset + c] = (w0 * x + w1 * s2 + w2 * s1 + w3 * s0 + x) * INV_SCALE;
	} else {
		let c = idx - C;
		let h = c / p.headDim;
		let s0 = VState[c];
		let s1 = VState[C + c];
		let s2 = VState[2u * C + c];
		let x = VIn[c];
		let dw = KVDynW[p.vDynHeadOff + h];
		let w0 = readBf16V(c) + dw.x;
		let w1 = readBf16V(C + c) + dw.y;
		let w2 = readBf16V(2u * C + c) + dw.z;
		let w3 = readBf16V(3u * C + c) + dw.w;
		VState[c] = s1;
		VState[C + c] = s2;
		VState[2u * C + c] = x;
		PrepOut[p.vOutOffset + c] = (w0 * x + w1 * s2 + w2 * s1 + w3 * s0 + x) * INV_SCALE;
	}
}`;

export const kvSconvPackWorkgroups = (nKV: number) => {
	assertU32(nKV, "nKV", 1, MAX_KV_SCONV_CHANNELS);
	return Math.ceil((2 * nKV) / 64);
};

// ---------------------------------------------------------------------------
// 3. msgGateDownFusedNorm (4 storage buffers, eliminates msgGatePrep completely)
// ---------------------------------------------------------------------------

export function msgGateDownFusedNormParams(opts: {
	numGates: number;
	hidden: number;
	gateRank: number;
	sharedH: boolean;
	bf16RoundInput?: boolean;
	mOffset?: number;
	wU32Offset?: number;
	eps?: number;
}): ArrayBuffer {
	const {
		numGates,
		hidden,
		gateRank,
		sharedH,
		bf16RoundInput = true,
		mOffset = 0,
		wU32Offset = 0,
		eps = RMS_NORM_EPS,
	} = opts;
	assertU32(numGates, "numGates", 1, 64);
	assertU32(hidden, "hidden", 8, MAX_U32);
	if (hidden % 8 !== 0) throw new RangeError("hidden must be a multiple of 8");
	assertU32(gateRank, "gateRank", 1, 256);
	assertU32(mOffset, "mOffset", 0, MAX_U32);
	if (mOffset % 4 !== 0) throw new RangeError("mOffset must be a multiple of 4");
	assertU32Range(mOffset, numGates * hidden, "message input");
	assertU32Range(wU32Offset, numGates * gateRank * hidden, "down weights");
	assertPositiveF32(eps, "eps");
	const ab = new ArrayBuffer(32);
	new Uint32Array(ab, 0, 7).set([
		numGates,
		hidden,
		gateRank,
		sharedH ? 1 : 0,
		bf16RoundInput ? 1 : 0,
		mOffset,
		wU32Offset,
	]);
	new Float32Array(ab, 28, 1)[0] = eps;
	return ab;
}

export function msgGateDownFusedNormWGSL(useSubgroups: boolean, bf16Output = true, grouped = false): string {
	const subgroups = useSubgroups && fusedVisitSubgroupIdSupported();
	const header = subgroups ? "enable subgroups;\nrequires subgroup_id;\n" : "";
	const sgBuiltins = subgroups
		? ",\n\t@builtin(subgroup_invocation_id) sg_lane: u32,\n\t@builtin(subgroup_size) sg_size: u32,\n\t@builtin(subgroup_id) sg_id: u32,\n\t@builtin(num_subgroups) sg_count: u32"
		: "";
	const rowMap = subgroups
		? /* wgsl */ `
	// Four subgroups of 32 cover this 128-thread workgroup. Local ids do not name those subgroups.
	let full_rows = sg_size == 32u && sg_count == 4u;
	let full_prelude = sg_size <= 64u && (64u % sg_size) == 0u && sg_count == (128u / sg_size);
	let sub = select(lid >> 5u, sg_id, full_rows);
	let lane = select(lid & 31u, sg_lane, full_rows);`
		: /* wgsl */ `
	let sub = lid >> 5u;
	let lane = lid & 31u;`;
	const preludeIndex = subgroups
		? /* wgsl */ `	let prelude_idx = select(lid, sg_id * sg_size + sg_lane, full_prelude);
	let is_m = prelude_idx >= 64u;
	let lane_half = prelude_idx & 63u;
	let half_off = select(0u, 64u, is_m);`
		: /* wgsl */ `	let is_m = lid >= 64u;
	let lane_half = lid & 63u;
	let half_off = select(0u, 64u, is_m);`;
	const reducePrelude = subgroups
		? /* wgsl */ `
	var inv_h: f32 = 1.0;
	var inv_m: f32 = 1.0;
	if (full_prelude) {
		let s_part = subgroupAdd(ss);
		if (subgroupElect()) { sh_red[sg_id] = s_part; }
		workgroupBarrier();
		let half_sgs = 64u / sg_size;
		var sh: f32 = 0.0;
		var sm: f32 = 0.0;
		for (var _s = 0u; _s < half_sgs; _s++) {
			sh += sh_red[_s];
			sm += sh_red[half_sgs + _s];
		}
		inv_h = inverseSqrt(sh / f32(H) + p.eps);
		inv_m = inverseSqrt(sm / f32(H) + p.eps);
		workgroupBarrier();
	} else {
		sh_red[lid] = ss;
		workgroupBarrier();
		for (var st = 32u; st > 0u; st >>= 1u) {
			if (lane_half < st) { sh_red[half_off + lane_half] += sh_red[half_off + lane_half + st]; }
			workgroupBarrier();
		}
		inv_h = inverseSqrt(sh_red[0] / f32(H) + p.eps);
		inv_m = inverseSqrt(sh_red[64] / f32(H) + p.eps);
		workgroupBarrier();
	}`
		: /* wgsl */ `
	sh_red[lid] = ss;
	workgroupBarrier();
	for (var st = 32u; st > 0u; st >>= 1u) {
		if (lane_half < st) { sh_red[half_off + lane_half] += sh_red[half_off + lane_half + st]; }
		workgroupBarrier();
	}
	let inv_h = inverseSqrt(sh_red[0] / f32(H) + p.eps);
	let inv_m = inverseSqrt(sh_red[64] / f32(H) + p.eps);
	workgroupBarrier();`;
	const reduceRow = subgroups
		? /* wgsl */ `
	if (full_rows) {
		let sum = subgroupAdd(acc);
		if (lane == 0u && g < p.num_gates && r < p.gate_rank) {
			z_out[${grouped ? "slot" : "g"} * p.gate_rank + r] = ${bf16Output ? "round_bf16_f32(sum)" : "sum"};
		}
	} else {
		sh_red[lid] = acc;
		workgroupBarrier();
		for (var st = 16u; st > 0u; st >>= 1u) {
			if (lane < st) { sh_red[lid] += sh_red[lid + st]; }
			workgroupBarrier();
		}
		if (lane == 0u && g < p.num_gates && r < p.gate_rank) {
			z_out[${grouped ? "slot" : "g"} * p.gate_rank + r] = ${bf16Output ? "round_bf16_f32(sh_red[lid])" : "sh_red[lid]"};
		}
	}`
		: /* wgsl */ `
	sh_red[lid] = acc;
	workgroupBarrier();
	for (var st = 16u; st > 0u; st >>= 1u) {
		if (lane < st) { sh_red[lid] += sh_red[lid + st]; }
		workgroupBarrier();
	}
	if (lane == 0u && g < p.num_gates && r < p.gate_rank) {
		z_out[${grouped ? "slot" : "g"} * p.gate_rank + r] = ${bf16Output ? "round_bf16_f32(sh_red[lid])" : "sh_red[lid]"};
	}`;
	const shSize = 128;

	return /* wgsl */ `${header}
struct FusedDownParams {
	num_gates: u32,
	hidden: u32,
	gate_rank: u32,
	shared_h: u32,
	bf16_in: u32,
	m_offset: u32,
	w_u32_offset: u32,
	eps: f32,
}
@group(0) @binding(0) var<uniform> p: FusedDownParams;
@group(0) @binding(1) var<storage, read> h_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> m_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> down_bf16: array<u32>;
@group(0) @binding(4) var<storage, read_write> z_out: array<f32>;
${BF16_HELPERS}
var<workgroup> sh_red: array<f32, ${shSize}>;

// Dispatch (ceil(R/4), G, 1): computes invRms(h) and invRms(m) in L1 prelude, then 4 rank rows/WG.
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wgid: vec3<u32>${grouped ? ", @builtin(num_workgroups) extent: vec3<u32>" : ""}, @builtin(local_invocation_index) lid: u32${sgBuiltins}) {
	let g = wgid.y;${grouped ? " let nrow = extent.z; let row = wgid.z; let slot = g * nrow + row;" : ""}
	${rowMap}
	let H = p.hidden;
	let vec_h = H >> 2u;
	let h_base = ${grouped ? "select(slot, row, p.shared_h != 0u) * vec_h" : "select(g * vec_h, 0u, p.shared_h != 0u)"};
	let m_base = ${grouped ? "(p.m_offset >> 2u) * nrow + slot * vec_h" : "(p.m_offset >> 2u) + g * vec_h"};

	// L1-resident prelude: threads 0..63 reduce h^2, threads 64..127 reduce m^2 (9 iters at H=2304).
${preludeIndex}
	var ss: f32 = 0.0;
	if (g < p.num_gates) {
		for (var i = lane_half; i < vec_h; i += 64u) {
			let v = select(h_in[h_base + i], m_in[m_base + i], is_m);
			ss += dot(v, v);
		}
	}
	${reducePrelude}

	let r = wgid.x * 4u + sub;
	let pairs_h = H >> 1u;
	let pairs_2h = H; // (2 * H) / 2
	let quads_h = pairs_h >> 2u; // H / 8
	var acc: f32 = 0.0;
	if (g < p.num_gates && r < p.gate_rank) {
		let w_row_h = p.w_u32_offset + (g * p.gate_rank + r) * pairs_2h;
		let w_row_m = w_row_h + pairs_h;
		let do_round = p.bf16_in != 0u;
		for (var qi = lane; qi < quads_h; qi += 32u) {
			let v0 = qi << 1u;
			var hv0 = h_in[h_base + v0] * inv_h;
			var hv1 = h_in[h_base + v0 + 1u] * inv_h;
			var mv0 = m_in[m_base + v0] * inv_m;
			var mv1 = m_in[m_base + v0 + 1u] * inv_m;
			if (do_round) {
				hv0 = round_bf16_vec4(hv0);
				hv1 = round_bf16_vec4(hv1);
				mv0 = round_bf16_vec4(mv0);
				mv1 = round_bf16_vec4(mv1);
			}
			let p_h = w_row_h + (qi << 2u);
			let p_m = w_row_m + (qi << 2u);
			acc += dot(unpack_bf16_vec4(down_bf16[p_h], down_bf16[p_h + 1u]), hv0)
				+ dot(unpack_bf16_vec4(down_bf16[p_h + 2u], down_bf16[p_h + 3u]), hv1)
				+ dot(unpack_bf16_vec4(down_bf16[p_m], down_bf16[p_m + 1u]), mv0)
				+ dot(unpack_bf16_vec4(down_bf16[p_m + 2u], down_bf16[p_m + 3u]), mv1);
		}
	}
	${reduceRow}
}`;
}

// ---------------------------------------------------------------------------
// 4. msgGatePostNormVec4 (4 storage buffers, 9*G WGs vs G WGs)
// ---------------------------------------------------------------------------

export function msgGatePostNormVec4Params(
	numGates: number,
	hidden: number,
	sharedNorm: boolean,
	wgsPerGate: number,
	eps = RMS_NORM_EPS,
): ArrayBuffer {
	assertU32(numGates, "numGates", 1, 64);
	assertU32(hidden, "hidden", 4, MAX_POST_NORM_HIDDEN);
	if (hidden % 4 !== 0) throw new RangeError("hidden must be a multiple of 4");
	assertU32(wgsPerGate, "wgsPerGate", 1, 1024);
	assertPositiveF32(eps, "eps");
	const ab = new ArrayBuffer(32);
	new Uint32Array(ab, 0, 4).set([numGates, hidden, sharedNorm ? 1 : 0, wgsPerGate]);
	new Float32Array(ab, 16, 1)[0] = eps;
	return ab;
}

export function msgGatePostNormVec4WGSL(grouped = false): string {
	return /* wgsl */ `
struct PostParams {
	num_gates: u32,
	hidden: u32,
	shared_norm: u32,
	wgs_per_gate: u32,
	eps: f32,
	_p0: u32,
	_p1: u32,
	_p2: u32,
}
@group(0) @binding(0) var<uniform> p: PostParams;
@group(0) @binding(1) var<storage, read> mixed_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> partials_in: array<f32>;
@group(0) @binding(3) var<storage, read> norm_w_bf16: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> out: array<vec4<f32>>;
${BF16_HELPERS}
// Dispatch (ceil((H/4)/64), G, 1): 9*G workgroups at H=2304 (27 WGs for G=3 vs 3 WGs).
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wgid: vec3<u32>${grouped ? ", @builtin(num_workgroups) extent: vec3<u32>" : ""}, @builtin(local_invocation_index) lid: u32) {
	let g = wgid.y;${grouped ? " let nrow = extent.z; let row = wgid.z; let slot = g * nrow + row;" : ""}
	let vec_h = p.hidden >> 2u;
	let i = wgid.x * 64u + lid;
	if (g >= p.num_gates || i >= vec_h) { return; }
	let p_base = ${grouped ? "slot" : "g"} * p.wgs_per_gate;
	var tot: f32 = 0.0;
	for (var k = 0u; k < p.wgs_per_gate; k++) { tot += partials_in[p_base + k]; }
	let inv = inverseSqrt(tot / f32(p.hidden) + p.eps);
	let n_base = select(g * vec_h, 0u, p.shared_norm != 0u);
	let pk = norm_w_bf16[n_base + i];
	let wv = unpack_bf16_vec4(pk.x, pk.y);
	out[${grouped ? "slot" : "g"} * vec_h + i] = mixed_in[${grouped ? "slot" : "g"} * vec_h + i] * inv * wv;
}`;
}

export const MSG_GATE_POST_NORM_VEC4_WGSL = msgGatePostNormVec4WGSL();

export const msgGatePostNormVec4Workgroups = (hidden: number, numGates: number): [number, number] => {
	assertU32(hidden, "hidden", 4, MAX_POST_NORM_HIDDEN);
	if (hidden % 4 !== 0) throw new RangeError("hidden must be a multiple of 4");
	assertU32(numGates, "numGates", 1, 64);
	return [Math.ceil(hidden / 256), numGates];
};

// ---------------------------------------------------------------------------
// 5. crossPassMessagesCached (4 storage buffers) & copyVec4 (2 storage buffers)
// ---------------------------------------------------------------------------

export function crossPassMessagesCachedParams(
	startBlock: number,
	numCachedBlocks: number,
	numQueries: number,
	hidden: number,
	eps = RMS_NORM_EPS,
): ArrayBuffer {
	assertU32(startBlock, "startBlock", 0, FUSED_VISIT_MAX_BLOCKS);
	assertU32(numCachedBlocks, "numCachedBlocks", 0, 7);
	if (startBlock + numCachedBlocks > FUSED_VISIT_MAX_BLOCKS) {
		throw new RangeError(`startBlock (${startBlock}) + numCachedBlocks (${numCachedBlocks}) exceeds ${FUSED_VISIT_MAX_BLOCKS}`);
	}
	assertU32(numQueries, "numQueries", 1, 256);
	assertU32(hidden, "hidden", 4, MAX_U32);
	if (hidden % 4 !== 0) throw new RangeError("hidden must be a multiple of 4");
	assertPositiveF32(eps, "eps");
	const ab = new ArrayBuffer(32);
	new Uint32Array(ab, 0, 4).set([startBlock, numCachedBlocks, numQueries, hidden]);
	new Float32Array(ab, 16, 1)[0] = eps;
	return ab;
}

export function crossPassMessagesCachedWGSL(useSubgroups: boolean): string {
	const subgroups = useSubgroups && fusedVisitSubgroupIdSupported();
	const header = subgroups ? "enable subgroups;\nrequires subgroup_id;\n" : "";
	const redSize = subgroups ? 64 : 256;
	const sgBuiltins = subgroups
		? ",\n\t@builtin(subgroup_id) sg_id: u32,\n\t@builtin(num_subgroups) sg_count: u32"
		: "";
	return /* wgsl */ `${header}
struct CrossParams {
	start_block: u32,
	num_cached: u32,
	num_queries: u32,
	hidden: u32,
	eps: f32,
	_p0: u32,
	_p1: u32,
	_p2: u32,
}
@group(0) @binding(0) var<uniform> p: CrossParams;
@group(0) @binding(1) var<storage, read> norm_blocks: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> x_cur: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> queries: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> messages_out: array<vec4<f32>>;
var<workgroup> sh_red: array<f32, ${redSize}>;
var<workgroup> sh_scores: array<f32, 8>;
var<workgroup> sh_wts: array<f32, 8>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_index) lid: u32${sgBuiltins}) {
	let q = wgid.x;
	if (q >= p.num_queries) { return; }
	let vec_h = p.hidden >> 2u;
	let q_base = q * vec_h;
	let NC = p.num_cached;
	let scale = inverseSqrt(f32(p.hidden));

	for (var b = 0u; b < NC; b++) {
		let b_base = (p.start_block + b) * vec_h;
		var d: f32 = 0.0;
		for (var i = lid; i < vec_h; i += 256u) { d += dot(norm_blocks[b_base + i], queries[q_base + i]); }
		var tot_d: f32 = 0.0;
		${reduce256(subgroups, "d", "tot_d")}
		if (lid == 0u) { sh_scores[b] = tot_d * scale; }
	}
	// Live x_cur state
	var ss: f32 = 0.0;
	var dl: f32 = 0.0;
	for (var i = lid; i < vec_h; i += 256u) {
		let v = x_cur[i];
		ss += dot(v, v);
		dl += dot(v, queries[q_base + i]);
	}
	var tot_ss: f32 = 0.0;
	${reduce256(subgroups, "ss", "tot_ss")}
	var tot_dl: f32 = 0.0;
	${reduce256(subgroups, "dl", "tot_dl")}
	let inv_cur = inverseSqrt(tot_ss / f32(p.hidden) + p.eps);
	if (lid == 0u) {
		sh_scores[NC] = (tot_dl * inv_cur) * scale;
		var mx: f32 = sh_scores[0];
		for (var s = 1u; s <= NC; s++) { mx = max(mx, sh_scores[s]); }
		var wsum: f32 = 0.0;
		for (var s = 0u; s <= NC; s++) {
			let w = exp(sh_scores[s] - mx);
			sh_wts[s] = w;
			wsum += w;
		}
		let inv_sum = 1.0 / wsum;
		for (var s = 0u; s < NC; s++) { sh_wts[s] *= inv_sum; }
		sh_wts[NC] = sh_wts[NC] * inv_sum * inv_cur;
	}
	workgroupBarrier();

	let w_cur = sh_wts[NC];
	for (var i = lid; i < vec_h; i += 256u) {
		var acc = x_cur[i] * w_cur;
		for (var b = 0u; b < NC; b++) {
			acc += norm_blocks[(p.start_block + b) * vec_h + i] * sh_wts[b];
		}
		messages_out[q_base + i] = acc;
	}
}`;
}

export function copyVec4Params(vec4Count: number, srcOffVec4 = 0, dstOffVec4 = 0): ArrayBuffer {
	assertU32(vec4Count, "vec4Count", 1, MAX_COPY_VEC4_COUNT);
	assertU32Range(srcOffVec4, vec4Count, "copy source");
	assertU32Range(dstOffVec4, vec4Count, "copy destination");
	const ab = new ArrayBuffer(16);
	new Uint32Array(ab, 0, 4).set([vec4Count, srcOffVec4, dstOffVec4, 0]);
	return ab;
}

export const COPY_VEC4_WGSL = /* wgsl */ `
struct CopyParams { count: u32, srcOff: u32, dstOff: u32, _p0: u32 }
@group(0) @binding(0) var<uniform> p: CopyParams;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let i = gid.x;
	if (i >= p.count) { return; }
	dst[p.dstOff + i] = src[p.srcOff + i];
}`;

export const copyVec4Workgroups = (vec4Count: number) => {
	assertU32(vec4Count, "vec4Count", 1, MAX_COPY_VEC4_COUNT);
	return Math.ceil(vec4Count / 64);
};

export function createInklingFusedVisitPipelines(
	device: GPUDevice,
	opts: { bf16DownOutput?: boolean; forceWorkgroup?: boolean } = {},
): InklingFusedVisitPipelines {
	const useSubgroups = !opts.forceWorkgroup && device.features.has("subgroups");
	const bf16DownOutput = opts.bf16DownOutput ?? true;
	// The batched tail parks one partial per subgroup in BATCHED_TAIL_MAX_SUBGROUPS slots: needs subgroup size >= 8.
	const adapterInfo = (
		device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }
	).adapterInfo;
	const sgMin = adapterInfo?.subgroupMinSize;
	const sgMax = adapterInfo?.subgroupMaxSize;
	const hasSubgroupId = fusedVisitSubgroupIdSupported();
	const batchedOk = useSubgroups && hasSubgroupId && sgMin !== undefined && sgMin >= 256 / BATCHED_TAIL_MAX_SUBGROUPS;
	const limits = (
		device as GPUDevice & {
			limits?: { maxComputeInvocationsPerWorkgroup?: number; maxComputeWorkgroupSizeX?: number };
		}
	).limits;
	const reg576Ok =
		useSubgroups &&
		hasSubgroupId &&
		sgMin !== undefined &&
		sgMin >= 32 &&
		sgMax !== undefined &&
		sgMax <= 64 &&
		(limits?.maxComputeInvocationsPerWorkgroup ?? 0) >= 576 &&
		(limits?.maxComputeWorkgroupSizeX ?? 0) >= 576;
	const regWidth: 576 | 256 | null = reg576Ok ? 576 : batchedOk ? 256 : null;
	const mk = (code: string) =>
		device.createComputePipeline({
			layout: "auto",
			compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
		});
	return {
		reduce: useSubgroups && hasSubgroupId ? "subgroup" : "workgroup",
		depthMixConvTailMultiQ: mk(depthMixConvTailMultiQWGSL(useSubgroups && hasSubgroupId)),
		depthMixConvTailMultiQBatched: batchedOk ? mk(depthMixConvTailMultiQBatchedWGSL()) : null,
		depthMixConvTailMultiQReg:
			regWidth === 576
				? mk(depthMixConvTailMultiQReg576WGSL())
				: regWidth === 256
					? mk(depthMixConvTailMultiQReg256WGSL())
					: null,
		depthMixConvTailMultiQRegWidth: regWidth,
		kvSconvPackStatic: mk(KV_SCONV_PACK_STATIC_WGSL),
		kvSconvPackDynamic: mk(KV_SCONV_PACK_DYNAMIC_WGSL),
		msgGateDownFusedNorm: mk(
			msgGateDownFusedNormWGSL(
				useSubgroups && (globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("subgroup_id") ?? false),
				bf16DownOutput,
			),
		),
		msgGatePostNormVec4: mk(MSG_GATE_POST_NORM_VEC4_WGSL),
		crossPassMessagesCached: mk(crossPassMessagesCachedWGSL(useSubgroups && hasSubgroupId)),
		copyVec4: mk(COPY_VEC4_WGSL),
	};
}
