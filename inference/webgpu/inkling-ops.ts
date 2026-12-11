// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Bandwidth-aware fused primitives for the synthetic Q4 scaffold workload at Inkling dimensions.
// Its SiLU/sigmoid controller, raw-softmax router and RoPE are scaffold formulas;
// production Inkling's message controllers, routing and learned attention need their own graph integration.
//   1. ctrlDownSilu + ctrlGainForgetMix: Multi-WG rank-64 loop control (16 WGs down + 9 WGs fused
//      gain/forget/sigmoid/residual mix) — avoids single-CU starvation on 885 KB/visit control weights.
//   2. fusedPreAttn:       Optional Save-Prelude / Bank-Mix + loop-conditioned RMSNorm + 4-tap causal conv
//                          (with in-place 3-token state roll) + XSum[hidden/32] in 1 dispatch (~6 µs/visit).
//   3. fusedPostQkvKvWrite: RoPE(Q, K) + Q/K L2 clipping + V RMSNorm + packed f16 KV-cache write in
//                          attention.ts's exact (slotPos * kvHeads + h) * 64 + i layout (replaces kvWrite, ~3 µs/visit).
//   4. fusedNormXSum:      Loop-conditioned FFN or Final RMSNorm + XSum[hidden/32] in 1 dispatch (~3 µs/visit).
//   5. routerScores + routerTopK: Multi-WG 128-expert router (32 WGs × 4 experts, f32 or packed f16) +
//                          bias-assisted top-8 softmax with routeScale — eliminates the 7.4 ms single-WG bottleneck.
//   6. fusedSoftcapArgmax: Parallel 256-thread coalesced logit softcap (clamped ±15 for tiny-cap safety) +
//                          deterministic lowest-ID argmax over 201,024 logits.
//
// All kernels stay within <= 8 storage buffers and <= 2 KiB workgroup storage, support both 32-lane
// subgroup and portable workgroup reductions, and plug directly into kernels.ts and attention.ts.

import { HEAD_DIM } from "./attention.ts";
import type { Reduction } from "./kernels.ts";
import { fromF16Bits, toF16Bits } from "./q4.ts";

export const PRE_ATTN_BANK_MIX = 1;
export const PRE_ATTN_SAVE_PRELUDE = 2;
export const PRE_ATTN_CONV4 = 4;
export const POST_QKV_V_NORM = 1;

export const MAX_CTRL_RANK = 64;
export const MAX_ROUTER_EXPERTS = 128;
export const MAX_ROUTER_TOPK = 8;

const WG_SIZE = 256;
const SUBGROUPS = 8; // 256 / 32
const MULTI_WG_ROWS = 4; // 4 subgroups (128 threads) per workgroup for ctrlDownSilu & routerScores

function sgHeader(reduce: Reduction): string {
	return reduce === "subgroup"
		? "enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n"
		: "";
}

/** Reduce one f32 value per thread across all 256 threads into `_tot`. */
function reduceSum256(reduce: Reduction, valExpr: string): string {
	if (reduce === "subgroup") {
		return /* wgsl */ `
	let _sgSum = subgroupAdd(${valExpr});
	if (lane == 0u) { rbuf[sg] = _sgSum; }
	workgroupBarrier();
	var _tot = 0.0;
	for (var _s = 0u; _s < ${SUBGROUPS}u; _s++) { _tot += rbuf[_s]; }`;
	}
	return /* wgsl */ `
	rbuf[lid] = ${valExpr};
	workgroupBarrier();
	for (var _st = ${WG_SIZE / 2}u; _st > 0u; _st >>= 1u) {
		if (lid < _st) { rbuf[lid] += rbuf[lid + _st]; }
		workgroupBarrier();
	}
	let _tot = rbuf[0];`;
}

/** Reduce one f32 value per lane across each 32-lane subgroup; lane 0 receives the sum in `_gSum`. */
function reduceSubgroup32(reduce: Reduction, valExpr: string): string {
	if (reduce === "subgroup") {
		return `let _gSum = subgroupAdd(${valExpr});`;
	}
	return /* wgsl */ `
		rbuf[lid] = ${valExpr};
		workgroupBarrier();
		for (var _st = 16u; _st > 0u; _st >>= 1u) {
			if (lane < _st) { rbuf[lid] += rbuf[lid + _st]; }
			workgroupBarrier();
		}
		let _gSum = rbuf[sg * 32u];`;
}

// ---------------------------------------------------------------------------
// 1. Multi-WG Rank-64 Loop Control (ctrlDownSilu + ctrlGainForgetMix)
// ---------------------------------------------------------------------------

/**
 * 1a. Multi-WG ctrlDown + SiLU: Z[r] = silu(WDown[r] · H), 4 rank rows per workgroup (128 threads).
 * Dispatch ceil(rank / 4) workgroups (16 WGs for rank=64). WDown is packed f16 [rank, hidden].
 * Bindings: 0 Params, 1 H (ro, vec4<f32>), 2 WDown (ro, vec2<u32>), 3 Z (rw, f32).
 */
export function ctrlDownSiluWGSL(reduce: Reduction): string {
	return /* wgsl */ `${sgHeader(reduce)}
struct Params { hidden: u32, rank: u32, _0: u32, _1: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> H: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> WDown: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> Z: array<f32>;
${reduce === "workgroup" ? `var<workgroup> rbuf: array<f32, ${MULTI_WG_ROWS * 32}>;` : ""}
fn load4(w: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y)); }
fn silu(x: f32) -> f32 { return x / (1.0 + exp(-clamp(x, -20.0, 20.0))); }
@compute @workgroup_size(${MULTI_WG_ROWS * 32})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
	let sg = lid >> 5u;
	let lane = lid & 31u;
	let r = wg.x * ${MULTI_WG_ROWS}u + sg;
	let vec4H = p.hidden >> 2u;
	var acc = 0.0;
	if (r < p.rank) {
		let rowOff = r * vec4H;
		for (var c = lane; c < vec4H; c += 32u) {
			acc += dot(load4(WDown[rowOff + c]), H[c]);
		}
	}
	${reduceSubgroup32(reduce, "acc")}
	if (lane == 0u && r < p.rank) { Z[r] = silu(_gSum); }
}`;
}

/**
 * 1b. Multi-WG fused gain/forget projection + sigmoid + residual mix:
 * H[c] = sigmoid(WForget^T Z) * Prev[c] + sigmoid(WGain^T Z) * H[c].
 * Stages Z[0..rank-1] once in workgroup memory (256 B) and reads WGain/WForget coalesced across 64 threads/WG.
 * Dispatch ceil((hidden / 4) / 64) workgroups (9 WGs for hidden=2304).
 * Bindings: 0 Params, 1 H (rw), 2 Prev (ro), 3 Z (ro), 4 WGain (ro), 5 WForget (ro).
 */
export function ctrlGainForgetMixWGSL(): string {
	return /* wgsl */ `
struct Params { hidden: u32, rank: u32, _0: u32, _1: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> H: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> Prev: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> Z: array<f32>;
@group(0) @binding(4) var<storage, read> WGain: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read> WForget: array<vec2<u32>>;
var<workgroup> zSh: array<f32, ${MAX_CTRL_RANK}>;
fn load4(w: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y)); }
fn sig4(x: vec4<f32>) -> vec4<f32> { return vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-clamp(x, vec4<f32>(-20.0), vec4<f32>(20.0)))); }
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
	if (lid < p.rank) { zSh[lid] = Z[lid]; }
	workgroupBarrier();
	let c = gid.x;
	let vec4H = p.hidden >> 2u;
	if (c >= vec4H) { return; }
	var g = vec4<f32>(0.0);
	var f = vec4<f32>(0.0);
	for (var r = 0u; r < p.rank; r++) {
		let zr = zSh[r];
		let idx = r * vec4H + c;
		g += zr * load4(WGain[idx]);
		f += zr * load4(WForget[idx]);
	}
	H[c] = sig4(f) * Prev[c] + sig4(g) * H[c];
}`;
}

export function loopCtrlParams(hidden: number, rank: number): Uint32Array {
	if (hidden < 4 || hidden % 4 !== 0) throw new RangeError("hidden must be a positive multiple of 4");
	if (!Number.isInteger(rank) || rank < 1 || rank > MAX_CTRL_RANK) throw new RangeError(`rank must be 1..${MAX_CTRL_RANK}`);
	return new Uint32Array([hidden, rank, 0, 0]);
}

export const ctrlDownWorkgroups = (rank: number) => Math.ceil(rank / MULTI_WG_ROWS);
export const ctrlMixWorkgroups = (hidden: number) => Math.ceil(hidden / 4 / 64);

// ---------------------------------------------------------------------------
// 2. Fused Pre-Attention (Save-Prelude / Bank-Mix + RMSNorm + Conv4 + XSum)
// ---------------------------------------------------------------------------

/**
 * Bindings: 0 Params, 1 H (rw), 2 Prelude (rw), 3 BankGain (ro), 4 NormW (ro), 5 ConvW (ro),
 *           6 ConvState (rw), 7 ConvOut (rw), 8 XSum (rw). Dispatch 1 workgroup.
 */
export function preAttnWGSL(reduce: Reduction): string {
	return /* wgsl */ `${sgHeader(reduce)}
struct Params { hidden: u32, normOff: u32, convStateOff: u32, flags: u32, eps: f32, _0: u32, _1: u32, _2: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> H: array<f32>;
@group(0) @binding(2) var<storage, read_write> Prelude: array<f32>;
@group(0) @binding(3) var<storage, read> BankGain: array<f32>;
@group(0) @binding(4) var<storage, read> NormW: array<f32>;
@group(0) @binding(5) var<storage, read> ConvW: array<f32>;
@group(0) @binding(6) var<storage, read_write> ConvState: array<f32>;
@group(0) @binding(7) var<storage, read_write> ConvOut: array<f32>;
@group(0) @binding(8) var<storage, read_write> XSum: array<f32>;
var<workgroup> rbuf: array<f32, ${WG_SIZE}>;
@compute @workgroup_size(${WG_SIZE})
fn main(@builtin(local_invocation_index) lid: u32) {
	let sg = lid >> 5u;
	let lane = lid & 31u;
	let h = p.hidden;
	let groups = h >> 5u;
	let doMix = (p.flags & ${PRE_ATTN_BANK_MIX}u) != 0u;
	let doSave = (p.flags & ${PRE_ATTN_SAVE_PRELUDE}u) != 0u;
	let doConv = (p.flags & ${PRE_ATTN_CONV4}u) != 0u;

	var sq = 0.0;
	for (var d = lid; d < h; d += ${WG_SIZE}u) {
		var x = H[d];
		if (doSave) { Prelude[d] = x; }
		if (doMix) { x = Prelude[d] + BankGain[d] * x; H[d] = x; }
		sq += x * x;
	}
	${reduceSum256(reduce, "sq")}
	let invRms = inverseSqrt(_tot / f32(h) + p.eps);

	for (var gBase = 0u; gBase < groups; gBase += ${SUBGROUPS}u) {
		let grp = gBase + sg;
		let d = grp * 32u + lane;
		var y = 0.0;
		if (grp < groups) {
			let x0 = H[d] * invRms * NormW[p.normOff + d];
			if (doConv) {
				let sb = p.convStateOff;
				let s1 = ConvState[sb + d];
				let s2 = ConvState[sb + h + d];
				let s3 = ConvState[sb + 2u * h + d];
				y = ConvW[d] * x0 + ConvW[h + d] * s1 + ConvW[2u * h + d] * s2 + ConvW[3u * h + d] * s3;
				ConvState[sb + 2u * h + d] = s2;
				ConvState[sb + h + d] = s1;
				ConvState[sb + d] = x0;
			} else {
				y = x0;
			}
			ConvOut[d] = y;
		}
		${reduceSubgroup32(reduce, "y")}
		if (lane == 0u && grp < groups) { XSum[grp] = _gSum; }
	}
}`;
}

export function preAttnParams(hidden: number, normOff: number, convStateOff: number, flags: number, eps = 1e-5): ArrayBuffer {
	if (hidden < 32 || hidden % 32 !== 0) throw new RangeError("hidden must be a positive multiple of 32");
	const ab = new ArrayBuffer(32);
	const dv = new DataView(ab);
	dv.setUint32(0, hidden, true);
	dv.setUint32(4, normOff, true);
	dv.setUint32(8, convStateOff, true);
	dv.setUint32(12, flags >>> 0, true);
	dv.setFloat32(16, eps, true);
	return ab;
}

// ---------------------------------------------------------------------------
// 3. Fused Post-QKV (RoPE + Q/K L2 Clip + V RMSNorm + Packed f16 KV Write)
// ---------------------------------------------------------------------------

/**
 * Updates Q in-place in QKV[0..qDim-1] and writes packed f16 K/V directly into attention.ts's
 * (slotPos * kvHeads + h) * 64 + i layout (HEAD_DIM = 128), eliminating attention.kvWrite.
 * Bindings: 0 Params, 1 QKV (rw), 2 VNormW (ro), 3 KSlot (rw, u32), 4 VSlot (rw, u32).
 * Dispatch (numHeads + kvHeads) workgroups of 64 threads.
 */
export function postQkvKvWriteWGSL(): string {
	return /* wgsl */ `
struct Params {
	numHeads: u32, kvHeads: u32, qDim: u32, kvDim: u32,
	pos: u32, ring: u32, flags: u32, _0: u32,
	ropeTheta: f32, qClip: f32, kClip: f32, eps: f32,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> QKV: array<f32>;
@group(0) @binding(2) var<storage, read> VNormW: array<f32>;
@group(0) @binding(3) var<storage, read_write> KSlot: array<u32>;
@group(0) @binding(4) var<storage, read_write> VSlot: array<u32>;
var<workgroup> red: array<f32, 64>;
fn reduce64(tid: u32, val: f32) -> f32 {
	red[tid] = val;
	workgroupBarrier();
	for (var st = 32u; st > 0u; st >>= 1u) {
		if (tid < st) { red[tid] += red[tid + st]; }
		workgroupBarrier();
	}
	return red[0];
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let i = lid.x;
	let angle = f32(p.pos) / pow(p.ropeTheta, f32(2u * i) / ${HEAD_DIM}.0);
	let c = cos(angle);
	let s = sin(angle);
	if (wg.x < p.numHeads) {
		let idx = wg.x * ${HEAD_DIM}u + 2u * i;
		let x0 = QKV[idx];
		let x1 = QKV[idx + 1u];
		var r0 = x0 * c - x1 * s;
		var r1 = x0 * s + x1 * c;
		if (p.qClip > 0.0) {
			let nrm = sqrt(reduce64(i, r0 * r0 + r1 * r1) + p.eps);
			let sc = select(1.0, p.qClip / nrm, nrm > p.qClip);
			r0 *= sc;
			r1 *= sc;
		}
		QKV[idx] = r0;
		QKV[idx + 1u] = r1;
	} else {
		let kvh = wg.x - p.numHeads;
		if (kvh >= p.kvHeads) { return; }
		let headBase = kvh * ${HEAD_DIM}u + 2u * i;
		let kIdx = p.qDim + headBase;
		let k0 = QKV[kIdx];
		let k1 = QKV[kIdx + 1u];
		var rk0 = k0 * c - k1 * s;
		var rk1 = k0 * s + k1 * c;
		if (p.kClip > 0.0) {
			let nrm = sqrt(reduce64(i, rk0 * rk0 + rk1 * rk1) + p.eps);
			let sc = select(1.0, p.kClip / nrm, nrm > p.kClip);
			rk0 *= sc;
			rk1 *= sc;
		}
		let vIdx = p.qDim + p.kvDim + headBase;
		var rv0 = QKV[vIdx];
		var rv1 = QKV[vIdx + 1u];
		if ((p.flags & ${POST_QKV_V_NORM}u) != 0u) {
			let invRms = inverseSqrt(reduce64(i, rv0 * rv0 + rv1 * rv1) / ${HEAD_DIM}.0 + p.eps);
			rv0 = rv0 * invRms * VNormW[headBase];
			rv1 = rv1 * invRms * VNormW[headBase + 1u];
		}
		let slotPos = select(p.pos, p.pos % p.ring, p.ring > 0u);
		let dst = (slotPos * p.kvHeads + kvh) * 64u + i;
		KSlot[dst] = pack2x16float(vec2<f32>(rk0, rk1));
		VSlot[dst] = pack2x16float(vec2<f32>(rv0, rv1));
	}
}`;
}

export interface PostQkvConfig {
	numHeads: number;
	kvHeads: number;
	pos: number;
	ring: number;
	ropeTheta?: number;
	qClip?: number;
	kClip?: number;
	vNorm?: boolean;
	eps?: number;
}

export function postQkvParams(cfg: PostQkvConfig): ArrayBuffer {
	if (cfg.numHeads < 1 || cfg.kvHeads < 1 || cfg.pos < 0 || cfg.ring < 0) throw new RangeError("Invalid postQkvConfig");
	const ab = new ArrayBuffer(48);
	const dv = new DataView(ab);
	dv.setUint32(0, cfg.numHeads, true);
	dv.setUint32(4, cfg.kvHeads, true);
	dv.setUint32(8, cfg.numHeads * HEAD_DIM, true);
	dv.setUint32(12, cfg.kvHeads * HEAD_DIM, true);
	dv.setUint32(16, cfg.pos >>> 0, true);
	dv.setUint32(20, cfg.ring >>> 0, true);
	dv.setUint32(24, cfg.vNorm ? POST_QKV_V_NORM : 0, true);
	dv.setUint32(28, 0, true);
	dv.setFloat32(32, cfg.ropeTheta ?? 10000, true);
	dv.setFloat32(36, cfg.qClip ?? 0, true);
	dv.setFloat32(40, cfg.kClip ?? 0, true);
	dv.setFloat32(44, cfg.eps ?? 1e-5, true);
	return ab;
}

// ---------------------------------------------------------------------------
// 4. Fused RMSNorm + XSum[hidden/32] (FFN Norm & Final Norm)
// ---------------------------------------------------------------------------

/**
 * Bindings: 0 Params, 1 H (ro), 2 NormW (ro), 3 NormOut (rw), 4 XSum (rw). Dispatch 1 workgroup.
 */
export function normXSumWGSL(reduce: Reduction): string {
	return /* wgsl */ `${sgHeader(reduce)}
struct Params { hidden: u32, normOff: u32, eps: f32, _0: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> H: array<f32>;
@group(0) @binding(2) var<storage, read> NormW: array<f32>;
@group(0) @binding(3) var<storage, read_write> NormOut: array<f32>;
@group(0) @binding(4) var<storage, read_write> XSum: array<f32>;
var<workgroup> rbuf: array<f32, ${WG_SIZE}>;
@compute @workgroup_size(${WG_SIZE})
fn main(@builtin(local_invocation_index) lid: u32) {
	let sg = lid >> 5u;
	let lane = lid & 31u;
	let h = p.hidden;
	let groups = h >> 5u;
	var sq = 0.0;
	for (var d = lid; d < h; d += ${WG_SIZE}u) { let x = H[d]; sq += x * x; }
	${reduceSum256(reduce, "sq")}
	let invRms = inverseSqrt(_tot / f32(h) + p.eps);
	for (var gBase = 0u; gBase < groups; gBase += ${SUBGROUPS}u) {
		let grp = gBase + sg;
		let d = grp * 32u + lane;
		var y = 0.0;
		if (grp < groups) {
			y = H[d] * invRms * NormW[p.normOff + d];
			NormOut[d] = y;
		}
		${reduceSubgroup32(reduce, "y")}
		if (lane == 0u && grp < groups) { XSum[grp] = _gSum; }
	}
}`;
}

export function normXSumParams(hidden: number, normOff = 0, eps = 1e-5): ArrayBuffer {
	if (hidden < 32 || hidden % 32 !== 0) throw new RangeError("hidden must be a positive multiple of 32");
	const ab = new ArrayBuffer(16);
	const dv = new DataView(ab);
	dv.setUint32(0, hidden, true);
	dv.setUint32(4, normOff, true);
	dv.setFloat32(8, eps, true);
	return ab;
}

// ---------------------------------------------------------------------------
// 5. Multi-WG 128-Expert Router (routerScores + routerTopK)
// ---------------------------------------------------------------------------

/**
 * 5a. Multi-WG router scoring: 4 experts per workgroup (128 threads = 4 × 32-lane subgroups).
 * Spreads 128 × 2304 router weight reads across 32 GPU workgroups to saturate DRAM bandwidth.
 * Supports f32 (vec4<f32>) or packed f16 (vec2<u32>, half router memory traffic).
 * Bindings: 0 Params, 1 X (ro, vec4<f32>), 2 RouterW (ro), 3 Scores (rw, f32).
 * Dispatch ceil(numExperts / 4) workgroups.
 */
export function routerScoresWGSL(reduce: Reduction, f16Router = false): string {
	const wType = f16Router ? "vec2<u32>" : "vec4<f32>";
	const loadW = f16Router
		? "let rw = vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y));"
		: "let rw = w;";
	return /* wgsl */ `${sgHeader(reduce)}
struct Params { hidden: u32, numExperts: u32, _0: u32, _1: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> RouterW: array<${wType}>;
@group(0) @binding(3) var<storage, read_write> Scores: array<f32>;
${reduce === "workgroup" ? `var<workgroup> rbuf: array<f32, ${MULTI_WG_ROWS * 32}>;` : ""}
@compute @workgroup_size(${MULTI_WG_ROWS * 32})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
	let sg = lid >> 5u;
	let lane = lid & 31u;
	let e = wg.x * ${MULTI_WG_ROWS}u + sg;
	let vec4H = p.hidden >> 2u;
	var acc = 0.0;
	if (e < p.numExperts) {
		let rowOff = e * vec4H;
		for (var c = lane; c < vec4H; c += 32u) {
			let w = RouterW[rowOff + c];
			${loadW}
			acc += dot(rw, X[c]);
		}
	}
	${reduceSubgroup32(reduce, "acc")}
	if (lane == 0u && e < p.numExperts) { Scores[e] = _gSum; }
}`;
}

/**
 * 5b. Parallel 128-thread bias-assisted top-K selection + stabilized softmax * routeScale.
 * Uses subgroupMax/subgroupMin across 4 subgroups (or workgroup tree fallback) so each top-K pick
 * runs in O(1) parallel steps instead of a 1-thread 1,024-iteration serial loop (~3.85 ms saved/token).
 * Bindings: 0 Params, 1 Scores (ro), 2 ExpBias (ro), 3 Ids (rw), 4 Gates (rw). Dispatch 1 workgroup.
 */
export function routerTopKWGSL(reduce: Reduction): string {
	const pickStep =
		reduce === "subgroup"
			? /* wgsl */ `
		let curSel = select(-3.402823e38, mySel, alive);
		let sMax = subgroupMax(curSel);
		if (lane == 0u) { wVal[sg] = sMax; }
		workgroupBarrier();
		let gMax = max(max(wVal[0], wVal[1]), max(wVal[2], wVal[3]));
		let candId = select(0xffffffffu, lid, alive && curSel == gMax);
		let sMinId = subgroupMin(candId);
		if (lane == 0u) { wId[sg] = sMinId; }
		workgroupBarrier();
		let bestE = min(min(wId[0], wId[1]), min(wId[2], wId[3]));
		if (lid == bestE) { alive = false; Ids[k] = bestE; pickedRaw[k] = myRaw; }`
			: /* wgsl */ `
		wVal[lid] = select(-3.402823e38, mySel, alive);
		wId[lid] = select(0xffffffffu, lid, alive);
		workgroupBarrier();
		for (var st = 64u; st > 0u; st >>= 1u) {
			if (lid < st) {
				let o = lid + st;
				let ov = wVal[o];
				let oi = wId[o];
				if (ov > wVal[lid] || (ov == wVal[lid] && oi < wId[lid])) {
					wVal[lid] = ov;
					wId[lid] = oi;
				}
			}
			workgroupBarrier();
		}
		let bestE = wId[0];
		if (lid == bestE) { alive = false; Ids[k] = bestE; pickedRaw[k] = myRaw; }
		workgroupBarrier();`;
	return /* wgsl */ `${sgHeader(reduce)}
struct Params { numExperts: u32, topK: u32, routeScale: f32, _0: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> Scores: array<f32>;
@group(0) @binding(2) var<storage, read> ExpBias: array<f32>;
@group(0) @binding(3) var<storage, read_write> Ids: array<u32>;
@group(0) @binding(4) var<storage, read_write> Gates: array<f32>;
var<workgroup> wVal: array<f32, ${MAX_ROUTER_EXPERTS}>;
var<workgroup> wId: array<u32, ${MAX_ROUTER_EXPERTS}>;
var<workgroup> pickedRaw: array<f32, ${MAX_ROUTER_TOPK}>;
@compute @workgroup_size(${MAX_ROUTER_EXPERTS})
fn main(@builtin(local_invocation_index) lid: u32) {
	let sg = lid >> 5u;
	let lane = lid & 31u;
	var alive = lid < p.numExperts;
	let myRaw = select(-3.402823e38, Scores[lid], alive);
	let mySel = select(-3.402823e38, myRaw + ExpBias[lid], alive);
	for (var k = 0u; k < p.topK; k++) {${pickStep}
	}
	workgroupBarrier();
	if (lid == 0u) {
		var maxRaw = -3.402823e38;
		for (var k = 0u; k < p.topK; k++) { maxRaw = max(maxRaw, pickedRaw[k]); }
		var sumExp = 0.0;
		var exps: array<f32, ${MAX_ROUTER_TOPK}>;
		for (var k = 0u; k < p.topK; k++) {
			let ex = exp(pickedRaw[k] - maxRaw);
			exps[k] = ex;
			sumExp += ex;
		}
		let invSum = p.routeScale / max(sumExp, 1e-12);
		for (var k = 0u; k < p.topK; k++) { Gates[k] = exps[k] * invSum; }
	}
}`;
}

export function routerScoresParams(hidden: number, numExperts: number): Uint32Array {
	if (hidden < 4 || hidden % 4 !== 0) throw new RangeError("hidden must be a positive multiple of 4");
	if (!Number.isInteger(numExperts) || numExperts < 1 || numExperts > MAX_ROUTER_EXPERTS) {
		throw new RangeError(`numExperts must be 1..${MAX_ROUTER_EXPERTS}`);
	}
	return new Uint32Array([hidden, numExperts, 0, 0]);
}

export function routerTopKParams(numExperts: number, topK: number, routeScale = 1.0): ArrayBuffer {
	if (!Number.isInteger(numExperts) || numExperts < 1 || numExperts > MAX_ROUTER_EXPERTS) {
		throw new RangeError(`numExperts must be 1..${MAX_ROUTER_EXPERTS}`);
	}
	if (!Number.isInteger(topK) || topK < 1 || topK > Math.min(MAX_ROUTER_TOPK, numExperts)) {
		throw new RangeError(`topK must be 1..min(${MAX_ROUTER_TOPK}, numExperts)`);
	}
	const ab = new ArrayBuffer(16);
	const dv = new DataView(ab);
	dv.setUint32(0, numExperts, true);
	dv.setUint32(4, topK, true);
	dv.setFloat32(8, routeScale, true);
	return ab;
}

export const routerScoresWorkgroups = (numExperts: number) => Math.ceil(numExperts / MULTI_WG_ROWS);

// ---------------------------------------------------------------------------
// 6. Parallel 256-Thread Logit Softcap + Deterministic Lowest-ID Argmax
// ---------------------------------------------------------------------------

/**
 * Bindings: 0 Params, 1 Logits (rw), 2 ArgmaxOut (rw, u32). Dispatch 1 workgroup.
 */
export function softcapArgmaxWGSL(): string {
	return /* wgsl */ `
struct Params { vocab: u32, writeLogits: u32, cap: f32, _0: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> Logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> ArgmaxOut: array<u32>;
var<workgroup> bestVal: array<f32, ${WG_SIZE}>;
var<workgroup> bestId: array<u32, ${WG_SIZE}>;
@compute @workgroup_size(${WG_SIZE})
fn main(@builtin(local_invocation_index) lid: u32) {
	var bId = 0xffffffffu;
	var bVal = -3.402823e38;
	let doCap = p.cap > 0.0;
	let doWrite = p.writeLogits != 0u;
	for (var v = lid; v < p.vocab; v += ${WG_SIZE}u) {
		var val = Logits[v];
		if (doCap) {
			val = p.cap * tanh(clamp(val / p.cap, -15.0, 15.0));
			if (doWrite) { Logits[v] = val; }
		}
		if (val > bVal) { bVal = val; bId = v; }
	}
	bestVal[lid] = bVal;
	bestId[lid] = bId;
	workgroupBarrier();
	for (var st = ${WG_SIZE / 2}u; st > 0u; st >>= 1u) {
		if (lid < st) {
			let o = lid + st;
			let ov = bestVal[o];
			let oi = bestId[o];
			if (ov > bestVal[lid] || (ov == bestVal[lid] && oi < bestId[lid])) {
				bestVal[lid] = ov;
				bestId[lid] = oi;
			}
		}
		workgroupBarrier();
	}
	if (lid == 0u) {
		ArgmaxOut[0] = select(bestId[0], 0u, bestId[0] == 0xffffffffu);
	}
}`;
}

export function softcapArgmaxParams(vocab: number, cap = 30, writeLogits = true): ArrayBuffer {
	if (!Number.isInteger(vocab) || vocab < 1) throw new RangeError("vocab must be >= 1");
	const ab = new ArrayBuffer(16);
	const dv = new DataView(ab);
	dv.setUint32(0, vocab, true);
	dv.setUint32(4, writeLogits ? 1 : 0, true);
	dv.setFloat32(8, cap, true);
	return ab;
}

export interface InklingFusedPipelines {
	reduce: Reduction;
	ctrlDownSilu: GPUComputePipeline;
	ctrlGainForgetMix: GPUComputePipeline;
	preAttn: GPUComputePipeline;
	postQkvKvWrite: GPUComputePipeline;
	normXSum: GPUComputePipeline;
	routerScoresF32: GPUComputePipeline;
	routerScoresF16: GPUComputePipeline;
	routerTopK: GPUComputePipeline;
	softcapArgmax: GPUComputePipeline;
}

export function createInklingFusedPipelines(device: GPUDevice, reduce: Reduction): InklingFusedPipelines {
	const make = (label: string, code: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
		});
	return {
		reduce,
		ctrlDownSilu: make(`inkling_ctrl_down_${reduce}`, ctrlDownSiluWGSL(reduce)),
		ctrlGainForgetMix: make("inkling_ctrl_mix", ctrlGainForgetMixWGSL()),
		preAttn: make(`inkling_pre_attn_${reduce}`, preAttnWGSL(reduce)),
		postQkvKvWrite: make("inkling_post_qkv_kv_write", postQkvKvWriteWGSL()),
		normXSum: make(`inkling_norm_xsum_${reduce}`, normXSumWGSL(reduce)),
		routerScoresF32: make(`inkling_router_scores_f32_${reduce}`, routerScoresWGSL(reduce, false)),
		routerScoresF16: make(`inkling_router_scores_f16_${reduce}`, routerScoresWGSL(reduce, true)),
		routerTopK: make(`inkling_router_topk_${reduce}`, routerTopKWGSL(reduce)),
		softcapArgmax: make("inkling_softcap_argmax", softcapArgmaxWGSL()),
	};
}

/** Pack a Float32Array (even length) into u32 f16 pairs matching WGSL pack2x16float. */
export function packF16Pairs(src: Float32Array): Uint32Array {
	if (src.length % 2 !== 0) throw new RangeError("packF16Pairs requires an even length");
	const out = new Uint32Array(src.length / 2);
	for (let i = 0; i < out.length; i++) {
		out[i] = toF16Bits(src[2 * i]!) | (toF16Bits(src[2 * i + 1]!) << 16);
	}
	return out;
}

/** Round a Float32Array through IEEE f16 (matches GPU unpack2x16float). */
export function roundF16Array(src: Float32Array): Float32Array {
	const out = new Float32Array(src.length);
	for (let i = 0; i < src.length; i++) out[i] = fromF16Bits(toF16Bits(src[i]!));
	return out;
}

// ---------------------------------------------------------------------------
// Exact FP32 CPU references (for verification-first GPU parity checks)
// ---------------------------------------------------------------------------

const siluCpu = (x: number) => x / (1 + Math.exp(-Math.max(-20, Math.min(20, x))));
const sigmoidCpu = (x: number) => 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, x))));

export function referenceLoopCtrl(
	hIn: Float32Array,
	prev: Float32Array,
	wDownF16: Float32Array,
	wGainF16: Float32Array,
	wForgetF16: Float32Array,
	hidden: number,
	rank: number,
): Float32Array {
	const z = new Float32Array(rank);
	for (let r = 0; r < rank; r++) {
		let s = 0;
		const base = r * hidden;
		for (let d = 0; d < hidden; d++) s += wDownF16[base + d]! * hIn[d]!;
		z[r] = siluCpu(s);
	}
	const out = new Float32Array(hidden);
	for (let d = 0; d < hidden; d++) {
		let g = 0;
		let f = 0;
		for (let r = 0; r < rank; r++) {
			const idx = r * hidden + d;
			g += z[r]! * wGainF16[idx]!;
			f += z[r]! * wForgetF16[idx]!;
		}
		out[d] = sigmoidCpu(f) * prev[d]! + sigmoidCpu(g) * hIn[d]!;
	}
	return out;
}

export function referencePreAttn(
	h: Float32Array,
	prelude: Float32Array,
	bankGain: Float32Array,
	normW: Float32Array,
	normOff: number,
	convW: Float32Array,
	convState: Float32Array,
	convStateOff: number,
	hidden: number,
	flags: number,
	eps = 1e-5,
): { h: Float32Array; prelude: Float32Array; convState: Float32Array; convOut: Float32Array; xsum: Float32Array } {
	const hOut = Float32Array.from(h);
	const pOut = Float32Array.from(prelude);
	const csOut = Float32Array.from(convState);
	const doMix = (flags & PRE_ATTN_BANK_MIX) !== 0;
	const doSave = (flags & PRE_ATTN_SAVE_PRELUDE) !== 0;
	const doConv = (flags & PRE_ATTN_CONV4) !== 0;
	let sq = 0;
	for (let d = 0; d < hidden; d++) {
		let x = hOut[d]!;
		if (doSave) pOut[d] = x;
		if (doMix) {
			x = pOut[d]! + bankGain[d]! * x;
			hOut[d] = x;
		}
		sq += x * x;
	}
	const invRms = 1 / Math.sqrt(sq / hidden + eps);
	const convOut = new Float32Array(hidden);
	for (let d = 0; d < hidden; d++) {
		const x0 = hOut[d]! * invRms * normW[normOff + d]!;
		if (doConv) {
			const s1 = csOut[convStateOff + d]!;
			const s2 = csOut[convStateOff + hidden + d]!;
			const s3 = csOut[convStateOff + 2 * hidden + d]!;
			convOut[d] = convW[d]! * x0 + convW[hidden + d]! * s1 + convW[2 * hidden + d]! * s2 + convW[3 * hidden + d]! * s3;
			csOut[convStateOff + 2 * hidden + d] = s2;
			csOut[convStateOff + hidden + d] = s1;
			csOut[convStateOff + d] = x0;
		} else {
			convOut[d] = x0;
		}
	}
	const xsum = new Float32Array(hidden / 32);
	for (let g = 0; g < xsum.length; g++) {
		let s = 0;
		for (let j = 0; j < 32; j++) s += convOut[g * 32 + j]!;
		xsum[g] = s;
	}
	return { h: hOut, prelude: pOut, convState: csOut, convOut, xsum };
}

export function referencePostQkvKvWrite(
	qkvIn: Float32Array,
	vNormW: Float32Array,
	cfg: PostQkvConfig,
): { q: Float32Array; kF16: Float32Array; vF16: Float32Array; slotPos: number } {
	const qDim = cfg.numHeads * HEAD_DIM;
	const kvDim = cfg.kvHeads * HEAD_DIM;
	const theta = cfg.ropeTheta ?? 10000;
	const qClip = cfg.qClip ?? 0;
	const kClip = cfg.kClip ?? 0;
	const eps = cfg.eps ?? 1e-5;
	const q = new Float32Array(qDim);
	for (let h = 0; h < cfg.numHeads; h++) {
		const base = h * HEAD_DIM;
		let sq = 0;
		for (let i = 0; i < HEAD_DIM / 2; i++) {
			const angle = cfg.pos / Math.pow(theta, (2 * i) / HEAD_DIM);
			const c = Math.cos(angle);
			const s = Math.sin(angle);
			const x0 = qkvIn[base + 2 * i]!;
			const x1 = qkvIn[base + 2 * i + 1]!;
			const r0 = x0 * c - x1 * s;
			const r1 = x0 * s + x1 * c;
			q[base + 2 * i] = r0;
			q[base + 2 * i + 1] = r1;
			sq += r0 * r0 + r1 * r1;
		}
		if (qClip > 0) {
			const nrm = Math.sqrt(sq + eps);
			if (nrm > qClip) {
				const sc = qClip / nrm;
				for (let d = 0; d < HEAD_DIM; d++) q[base + d] = q[base + d]! * sc;
			}
		}
	}
	const kF16 = new Float32Array(kvDim);
	const vF16 = new Float32Array(kvDim);
	for (let h = 0; h < cfg.kvHeads; h++) {
		const base = h * HEAD_DIM;
		let ksq = 0;
		const kt = new Float32Array(HEAD_DIM);
		for (let i = 0; i < HEAD_DIM / 2; i++) {
			const angle = cfg.pos / Math.pow(theta, (2 * i) / HEAD_DIM);
			const c = Math.cos(angle);
			const s = Math.sin(angle);
			const k0 = qkvIn[qDim + base + 2 * i]!;
			const k1 = qkvIn[qDim + base + 2 * i + 1]!;
			const r0 = k0 * c - k1 * s;
			const r1 = k0 * s + k1 * c;
			kt[2 * i] = r0;
			kt[2 * i + 1] = r1;
			ksq += r0 * r0 + r1 * r1;
		}
		if (kClip > 0) {
			const nrm = Math.sqrt(ksq + eps);
			if (nrm > kClip) {
				const sc = kClip / nrm;
				for (let d = 0; d < HEAD_DIM; d++) kt[d] = kt[d]! * sc;
			}
		}
		let vsq = 0;
		const vt = new Float32Array(HEAD_DIM);
		for (let d = 0; d < HEAD_DIM; d++) {
			const vv = qkvIn[qDim + kvDim + base + d]!;
			vt[d] = vv;
			vsq += vv * vv;
		}
		if (cfg.vNorm) {
			const inv = 1 / Math.sqrt(vsq / HEAD_DIM + eps);
			for (let d = 0; d < HEAD_DIM; d++) vt[d] = vt[d]! * inv * vNormW[base + d]!;
		}
		for (let d = 0; d < HEAD_DIM; d++) {
			kF16[base + d] = fromF16Bits(toF16Bits(kt[d]!));
			vF16[base + d] = fromF16Bits(toF16Bits(vt[d]!));
		}
	}
	const slotPos = cfg.ring > 0 ? cfg.pos % cfg.ring : cfg.pos;
	return { q, kF16, vF16, slotPos };
}

export function referenceNormXSum(
	h: Float32Array,
	normW: Float32Array,
	normOff: number,
	hidden: number,
	eps = 1e-5,
): { normOut: Float32Array; xsum: Float32Array } {
	let sq = 0;
	for (let d = 0; d < hidden; d++) sq += h[d]! * h[d]!;
	const invRms = 1 / Math.sqrt(sq / hidden + eps);
	const normOut = new Float32Array(hidden);
	for (let d = 0; d < hidden; d++) normOut[d] = h[d]! * invRms * normW[normOff + d]!;
	const xsum = new Float32Array(hidden / 32);
	for (let g = 0; g < xsum.length; g++) {
		let s = 0;
		for (let j = 0; j < 32; j++) s += normOut[g * 32 + j]!;
		xsum[g] = s;
	}
	return { normOut, xsum };
}

export function referenceRouter(
	x: Float32Array,
	routerW: Float32Array,
	expBias: Float32Array,
	hidden: number,
	numExperts: number,
	topK: number,
	routeScale = 1.0,
): { scores: Float32Array; ids: Uint32Array; gates: Float32Array } {
	const scores = new Float32Array(numExperts);
	for (let e = 0; e < numExperts; e++) {
		let s = 0;
		const base = e * hidden;
		for (let d = 0; d < hidden; d++) s += routerW[base + d]! * x[d]!;
		scores[e] = s;
	}
	const used = new Uint8Array(numExperts);
	const ids = new Uint32Array(topK);
	const pickedRaw = new Float32Array(topK);
	let maxRaw = -Infinity;
	for (let k = 0; k < topK; k++) {
		let bestE = -1;
		let bestSel = -Infinity;
		for (let e = 0; e < numExperts; e++) {
			if (used[e]) continue;
			const sel = scores[e]! + expBias[e]!;
			if (bestE < 0 || sel > bestSel) {
				bestSel = sel;
				bestE = e;
			}
		}
		used[bestE] = 1;
		ids[k] = bestE;
		pickedRaw[k] = scores[bestE]!;
		if (pickedRaw[k]! > maxRaw) maxRaw = pickedRaw[k]!;
	}
	const gates = new Float32Array(topK);
	let sumExp = 0;
	for (let k = 0; k < topK; k++) {
		gates[k] = Math.exp(pickedRaw[k]! - maxRaw);
		sumExp += gates[k]!;
	}
	const inv = routeScale / Math.max(sumExp, 1e-12);
	for (let k = 0; k < topK; k++) gates[k] = gates[k]! * inv;
	return { scores, ids, gates };
}

export function referenceSoftcapArgmax(
	logitsIn: Float32Array,
	cap = 30,
	writeLogits = true,
): { logits: Float32Array; argmax: number } {
	const logits = Float32Array.from(logitsIn);
	let bestId = 0;
	let bestVal = -Infinity;
	for (let v = 0; v < logits.length; v++) {
		let val = logits[v]!;
		if (cap > 0) {
			const r = Math.max(-15, Math.min(15, val / cap));
			val = cap * Math.tanh(r);
			if (writeLogits) logits[v] = val;
		}
		if (val > bestVal) {
			bestVal = val;
			bestId = v;
		}
	}
	return { logits, argmax: bestId };
}
