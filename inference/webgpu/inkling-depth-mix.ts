// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Fused single-pass WebGPU Depth-Mix kernels for Inkling 2 Mini (`inkling2_mini/depth_kernels.py`):
//   1) `depthMixStep`: Cached pre-normalized block AttnRes over NB <= 15 cached blocks + 1 partial state
//      using 128-bit `vec4<f32>` coalesced loads, 128-thread workgroups (4 subgroups), 296 B subgroup / 648 B fallback workgroup
//      shared memory, uniform-guarded multi-block reduction,
//      optional fused output RMSNorm (F32 or raw BF16 weights), and optional block-norm cache append.
//   2) `depthMixConvTail`: Razor-tight Q=1 fused post-attention / post-MLP 4-tap static short-convolution +
//      residual add + in-place 3-slot conv-state shift + optional block-boundary norm-cache push +
//      cached block AttnRes + optional output RMSNorm in ONE single dispatch (strictly <= 8 storage buffers).
//
// Matches within FP32 reduction tolerance against `bf16-dense.ts` (`referenceStaticSconv` + `referenceAttnRes`).

import { referenceAttnRes, referenceStaticSconv, RMS_NORM_EPS, STATIC_SCONV_INV_SCALE } from "./bf16-dense.ts";

export const DEPTH_MIX_MAX_BLOCKS = 15; // Completed blocks + running state <= 16; a boundary push needs NB <= 14.
export const DEPTH_MIX_MAX_QUERIES = 4;

export interface InklingDepthMixPipelines {
	reduce: "subgroup" | "workgroup";
	/** Cached block AttnRes (NB pre-normalized blocks + 1 partial state) across Q=1..4 parallel WGs + optional RMSNorm & block append. */
	depthMixStep: GPUComputePipeline;
	/** Fused Q=1 static 4-tap sconv + residual + conv-state shift + optional block-boundary push + cached block AttnRes + optional RMSNorm. */
	depthMixConvTail: GPUComputePipeline;
}

/** Pre-normalize a state vector `x` with unweighted RMSNorm (`1 / sqrt(mean(x^2) + eps)`). */
export function cpuUnweightedRmsNorm(x: Float32Array, eps = RMS_NORM_EPS): Float32Array {
	if (x.length === 0) throw new RangeError("cpuUnweightedRmsNorm expects non-empty input");
	if (!Number.isFinite(eps) || eps < 0) throw new RangeError(`cpuUnweightedRmsNorm eps (${eps}) must be finite and >= 0`);
	let ss = 0;
	for (let i = 0; i < x.length; i++) ss += x[i]! * x[i]!;
	const denom = ss / x.length + eps;
	if (!(denom > 0) || !Number.isFinite(denom)) {
		throw new RangeError("cpuUnweightedRmsNorm requires positive finite mean square + eps");
	}
	const inv = 1 / Math.sqrt(denom);
	const out = new Float32Array(x.length);
	for (let i = 0; i < x.length; i++) out[i] = x[i]! * inv;
	return out;
}

/** Exact CPU reference for fused Q=1 `depthMixConvTail` (matches `model.py` + `depth_kernels.py`). */
export function cpuDepthMixConvTail(opts: {
	rawBlocks: Float32Array[]; // NB raw unnormalized prior blocks (each [H])
	convIn: Float32Array; // [H]
	convWPacked: Uint32Array; // packed BF16 [H, 4]
	convState: Float32Array; // [3 * H]
	residualIn: Float32Array; // [H] current running residual x
	isBlockBoundary: boolean; // if true: push residualIn to blocks, new residual = sconv(convIn); else residual = sconv(convIn) + residualIn
	query: Float32Array; // [H]
	outNormW?: Float32Array; // [H]
}): {
	out: Float32Array;
	residualOut: Float32Array;
	nextConvState: Float32Array;
	pushedNormBlock: Float32Array | null;
} {
	const H = opts.convIn.length;
	if (H === 0) throw new RangeError("cpuDepthMixConvTail expects non-empty convIn");
	const maxPrior = opts.isBlockBoundary ? DEPTH_MIX_MAX_BLOCKS - 1 : DEPTH_MIX_MAX_BLOCKS;
	if (opts.rawBlocks.length > maxPrior) {
		throw new RangeError(`cpuDepthMixConvTail rawBlocks (${opts.rawBlocks.length}) exceeds max (${maxPrior})`);
	}
	if (opts.residualIn.length !== H || opts.query.length !== H) {
		throw new RangeError(`cpuDepthMixConvTail expects residualIn/query length ${H}`);
	}
	if (opts.convState.length !== 3 * H || opts.convWPacked.length !== 2 * H) {
		throw new RangeError(`cpuDepthMixConvTail expects convState (${3 * H}) and convWPacked (${2 * H})`);
	}
	if (opts.outNormW !== undefined && opts.outNormW.length !== H) {
		throw new RangeError(`cpuDepthMixConvTail expects outNormW length ${H} (got ${opts.outNormW.length})`);
	}
	for (let i = 0; i < opts.rawBlocks.length; i++) {
		if (opts.rawBlocks[i]!.length !== H) {
			throw new RangeError(`cpuDepthMixConvTail rawBlocks[${i}] length (${opts.rawBlocks[i]!.length}) !== ${H}`);
		}
	}
	const { out: convOut, nextState: nextConvState } = referenceStaticSconv(opts.convIn, opts.convWPacked, opts.convState);
	const residualOut = new Float32Array(H);
	const allBlocks: Float32Array[] = [...opts.rawBlocks];
	let pushedNormBlock: Float32Array | null = null;
	if (opts.isBlockBoundary) {
		allBlocks.push(opts.residualIn);
		pushedNormBlock = cpuUnweightedRmsNorm(opts.residualIn);
		for (let i = 0; i < H; i++) residualOut[i] = convOut[i]!;
	} else {
		for (let i = 0; i < H; i++) residualOut[i] = convOut[i]! + opts.residualIn[i]!;
	}
	const numStates = allBlocks.length + 1;
	const stacked = new Float32Array(numStates * H);
	for (let s = 0; s < allBlocks.length; s++) stacked.set(allBlocks[s]!, s * H);
	stacked.set(residualOut, allBlocks.length * H);
	const out = referenceAttnRes(stacked, opts.query, numStates, 1, H, opts.outNormW);
	return { out, residualOut, nextConvState, pushedNormBlock };
}

const BF16_VEC4_HELPERS = /* wgsl */ `
fn unpack_bf16_lo(packed: u32) -> f32 {
  return bitcast<f32>((packed & 0xffffu) << 16u);
}
fn unpack_bf16_hi(packed: u32) -> f32 {
  return bitcast<f32>(packed & 0xffff0000u);
}
fn unpack_bf16_vec4(p0: u32, p1: u32) -> vec4<f32> {
  return vec4<f32>(unpack_bf16_lo(p0), unpack_bf16_hi(p0), unpack_bf16_lo(p1), unpack_bf16_hi(p1));
}
`;

const DEPTH_MIX_SG_HEADER = "enable subgroups;\nrequires subgroup_id;\ndiagnostic(off, subgroup_uniformity);\n";

function reduce128Single(useSubgroups: boolean, aExpr: string, outA: string): string {
	return useSubgroups
		? /* wgsl */ `
    {
      let sa = subgroupAdd(${aExpr});
      if (subgroupElect()) { sh_red[sg] = sa; }
      workgroupBarrier();
      var _acc: f32 = sh_red[0];
      for (var _s = 1u; _s < sg_count; _s++) { _acc += sh_red[_s]; }
      ${outA} = _acc;
      workgroupBarrier();
    }`
		: /* wgsl */ `
    {
      sh_red[lid] = ${aExpr};
      workgroupBarrier();
      for (var st = 64u; st > 0u; st >>= 1u) {
        if (lid < st) { sh_red[lid] += sh_red[lid + st]; }
        workgroupBarrier();
      }
      ${outA} = sh_red[0];
      workgroupBarrier();
    }`;
}

function reduce10Slots(useSubgroups: boolean, nbVar: string): string {
	if (useSubgroups) {
		const sgSlot = (expr: string, dst: string) => /* wgsl */ `{
          let sv = subgroupAdd(${expr});
          if (subgroupElect()) { sh_red[sg] = sv; }
          workgroupBarrier();
          if (lid == 0u) {
            var acc = sh_red[0];
            for (var s = 1u; s < sg_count; s++) { acc += sh_red[s]; }
            ${dst} = acc;
          }
          workgroupBarrier();
        }`;
		return /* wgsl */ `
    {
      // 10 * 12 = 120 <= 128 floats: 64-lane (2), 32-lane (4), 16-lane (8), and mildly partial layouts
      // all take the 1-barrier batched path; <=8-lane or heavily partial WGSL §15.5 layouts (13..128) reduce slot-by-slot.
      if (sg_count <= 12u) {
        let s_dl = subgroupAdd(dl);
        let s_ss = subgroupAdd(ss_v);
        if (subgroupElect()) {
          sh_red[8u * sg_count + sg] = s_dl;
          sh_red[9u * sg_count + sg] = s_ss;
        }
        if (${nbVar} > 0u) { let s0 = subgroupAdd(d0); if (subgroupElect()) { sh_red[0u * sg_count + sg] = s0; } }
        if (${nbVar} > 1u) { let s1 = subgroupAdd(d1); if (subgroupElect()) { sh_red[1u * sg_count + sg] = s1; } }
        if (${nbVar} > 2u) { let s2 = subgroupAdd(d2); if (subgroupElect()) { sh_red[2u * sg_count + sg] = s2; } }
        if (${nbVar} > 3u) { let s3 = subgroupAdd(d3); if (subgroupElect()) { sh_red[3u * sg_count + sg] = s3; } }
        if (${nbVar} > 4u) { let s4 = subgroupAdd(d4); if (subgroupElect()) { sh_red[4u * sg_count + sg] = s4; } }
        if (${nbVar} > 5u) { let s5 = subgroupAdd(d5); if (subgroupElect()) { sh_red[5u * sg_count + sg] = s5; } }
        if (${nbVar} > 6u) { let s6 = subgroupAdd(d6); if (subgroupElect()) { sh_red[6u * sg_count + sg] = s6; } }
        if (${nbVar} > 7u) { let s7 = subgroupAdd(d7); if (subgroupElect()) { sh_red[7u * sg_count + sg] = s7; } }
        workgroupBarrier();
        if (lid == 0u) {
          let lim = min(${nbVar}, 8u);
          for (var k = 0u; k < lim; k++) {
            let base = k * sg_count;
            var acc = sh_red[base];
            for (var s = 1u; s < sg_count; s++) { acc += sh_red[base + s]; }
            sh_tot[k] = acc;
          }
          var acc_dl = sh_red[8u * sg_count];
          var acc_ss = sh_red[9u * sg_count];
          for (var s = 1u; s < sg_count; s++) {
            acc_dl += sh_red[8u * sg_count + s];
            acc_ss += sh_red[9u * sg_count + s];
          }
          sh_tot[16] = acc_dl;
          sh_tot[17] = acc_ss;
        }
        workgroupBarrier();
      } else {
        ${sgSlot("dl", "sh_tot[16]")}
        ${sgSlot("ss_v", "sh_tot[17]")}
        if (${nbVar} > 0u) ${sgSlot("d0", "sh_tot[0]")}
        if (${nbVar} > 1u) ${sgSlot("d1", "sh_tot[1]")}
        if (${nbVar} > 2u) ${sgSlot("d2", "sh_tot[2]")}
        if (${nbVar} > 3u) ${sgSlot("d3", "sh_tot[3]")}
        if (${nbVar} > 4u) ${sgSlot("d4", "sh_tot[4]")}
        if (${nbVar} > 5u) ${sgSlot("d5", "sh_tot[5]")}
        if (${nbVar} > 6u) ${sgSlot("d6", "sh_tot[6]")}
        if (${nbVar} > 7u) ${sgSlot("d7", "sh_tot[7]")}
      }
    }`;
	}
	const slotCode = (expr: string, dst: string) => /* wgsl */ `
      sh_red[lid] = ${expr};
      workgroupBarrier();
      for (var st = 64u; st > 0u; st >>= 1u) { if (lid < st) { sh_red[lid] += sh_red[lid + st]; } workgroupBarrier(); }
      if (lid == 0u) { ${dst} = sh_red[0]; }
      workgroupBarrier();`;
	return /* wgsl */ `
    {
      ${slotCode("dl", "sh_tot[16]")}
      ${slotCode("ss_v", "sh_tot[17]")}
      if (${nbVar} > 0u) { ${slotCode("d0", "sh_tot[0]")} }
      if (${nbVar} > 1u) { ${slotCode("d1", "sh_tot[1]")} }
      if (${nbVar} > 2u) { ${slotCode("d2", "sh_tot[2]")} }
      if (${nbVar} > 3u) { ${slotCode("d3", "sh_tot[3]")} }
      if (${nbVar} > 4u) { ${slotCode("d4", "sh_tot[4]")} }
      if (${nbVar} > 5u) { ${slotCode("d5", "sh_tot[5]")} }
      if (${nbVar} > 6u) { ${slotCode("d6", "sh_tot[6]")} }
      if (${nbVar} > 7u) { ${slotCode("d7", "sh_tot[7]")} }
    }`;
}

function depthMixStepWGSL(useSubgroups: boolean): string {
	const header = useSubgroups ? DEPTH_MIX_SG_HEADER : "";
	const redSize = 128;
	const sgArgs = useSubgroups
		? "\n  @builtin(subgroup_id) sg: u32,\n  @builtin(num_subgroups) sg_count: u32,"
		: "";

	return /* wgsl */ `${header}
struct StepParams {
  num_blocks: u32,
  num_queries: u32,
  hidden: u32,
  flags: u32,           // bit0: apply_norm, bit1: shared_norm, bit2: write_norm_block, bit3: norm_w_is_bf16
  write_block_idx: u32, // slot >= num_blocks when write_norm_block is set
  query_offset: u32,    // float offset into queries (multiple of 4)
  norm_w_offset: u32,   // u32 offset into norm_w (f32 or packed bf16)
  eps: f32,
}
@group(0) @binding(0) var<uniform> p: StepParams;
@group(0) @binding(1) var<storage, read_write> norm_blocks: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> last_state: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> queries: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> norm_w: array<u32>;
@group(0) @binding(5) var<storage, read_write> out: array<vec4<f32>>;
${BF16_VEC4_HELPERS}
var<workgroup> sh_red: array<f32, ${redSize}>;
var<workgroup> sh_tot: array<f32, 18>;
var<workgroup> sh_wts: array<f32, 16>;

@compute @workgroup_size(128)
fn main(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,${sgArgs}
) {
  let q = wgid.x;
  if (q >= p.num_queries) { return; }
  let vec_h = p.hidden >> 2u;
  let NB = p.num_blocks;
  let q_base = (p.query_offset >> 2u) + q * vec_h;
  let scale = inverseSqrt(f32(p.hidden));

  // Pass 1: single loop reading Query ONCE, last_state ONCE, and norm_blocks[0..min(NB,8)-1] ONCE!
  var ss_v: f32 = 0.0;
  var dl: f32 = 0.0;
  var d0: f32 = 0.0; var d1: f32 = 0.0; var d2: f32 = 0.0; var d3: f32 = 0.0;
  var d4: f32 = 0.0; var d5: f32 = 0.0; var d6: f32 = 0.0; var d7: f32 = 0.0;
  for (var i = lid; i < vec_h; i += 128u) {
    let qv = queries[q_base + i];
    let r = last_state[i];
    ss_v += dot(r, r);
    dl += dot(r, qv);
    if (NB > 0u) { d0 += dot(norm_blocks[i], qv); }
    if (NB > 1u) { d1 += dot(norm_blocks[vec_h + i], qv); }
    if (NB > 2u) { d2 += dot(norm_blocks[2u * vec_h + i], qv); }
    if (NB > 3u) { d3 += dot(norm_blocks[3u * vec_h + i], qv); }
    if (NB > 4u) { d4 += dot(norm_blocks[4u * vec_h + i], qv); }
    if (NB > 5u) { d5 += dot(norm_blocks[5u * vec_h + i], qv); }
    if (NB > 6u) { d6 += dot(norm_blocks[6u * vec_h + i], qv); }
    if (NB > 7u) { d7 += dot(norm_blocks[7u * vec_h + i], qv); }
  }
  ${reduce10Slots(useSubgroups, "NB")}

  for (var b = 8u; b < NB; b++) {
    var db: f32 = 0.0;
    let b_base = b * vec_h;
    for (var i = lid; i < vec_h; i += 128u) { db += dot(norm_blocks[b_base + i], queries[q_base + i]); }
    var tdb: f32 = 0.0;
    ${reduce128Single(useSubgroups, "db", "tdb")}
    if (lid == 0u) { sh_tot[b] = tdb; }
  }
  if (NB > 8u) { workgroupBarrier(); }

  let rl = inverseSqrt(sh_tot[17] / f32(p.hidden) + p.eps);
  if (lid == 0u) {
    var mx: f32 = (sh_tot[16] * rl) * scale;
    sh_wts[NB] = mx;
    for (var s = 0u; s < NB; s++) {
      let sc = sh_tot[s] * scale;
      sh_wts[s] = sc;
      mx = max(mx, sc);
    }
    var denom: f32 = 0.0;
    for (var s = 0u; s <= NB; s++) {
      let e = exp(sh_wts[s] - mx);
      sh_wts[s] = e;
      denom += e;
    }
    let inv_d = 1.0 / denom;
    for (var s = 0u; s <= NB; s++) { sh_wts[s] *= inv_d; }
  }
  workgroupBarrier();

  let w_last = sh_wts[NB] * rl;
  let apply_norm = (p.flags & 1u) != 0u;
  let write_block = (p.flags & 4u) != 0u && q == 0u;
  let dst_block_base = p.write_block_idx * vec_h;
  let out_base = q * vec_h;

  if (!apply_norm) {
    for (var i = lid; i < vec_h; i += 128u) {
      let r = last_state[i];
      if (write_block) { norm_blocks[dst_block_base + i] = r * rl; }
      var acc = w_last * r;
      for (var s = 0u; s < NB; s++) { acc += sh_wts[s] * norm_blocks[s * vec_h + i]; }
      out[out_base + i] = acc;
    }
    return;
  }

  var mix_ss: f32 = 0.0;
  for (var i = lid; i < vec_h; i += 128u) {
    let r = last_state[i];
    if (write_block) { norm_blocks[dst_block_base + i] = r * rl; }
    var acc = w_last * r;
    for (var s = 0u; s < NB; s++) { acc += sh_wts[s] * norm_blocks[s * vec_h + i]; }
    out[out_base + i] = acc;
    mix_ss += dot(acc, acc);
  }
  var tot_mix: f32 = 0.0;
  ${reduce128Single(useSubgroups, "mix_ss", "tot_mix")}
  let out_inv = inverseSqrt(tot_mix / f32(p.hidden) + p.eps);

  let shared_norm = (p.flags & 2u) != 0u;
  let is_bf16 = (p.flags & 8u) != 0u;
  let nw_row = select(q, 0u, shared_norm);
  for (var i = lid; i < vec_h; i += 128u) {
    var nw: vec4<f32>;
    if (is_bf16) {
      let b_off = p.norm_w_offset + nw_row * (p.hidden >> 1u) + i * 2u;
      nw = unpack_bf16_vec4(norm_w[b_off], norm_w[b_off + 1u]);
    } else {
      let f_off = p.norm_w_offset + nw_row * p.hidden + i * 4u;
      nw = vec4<f32>(
        bitcast<f32>(norm_w[f_off]),
        bitcast<f32>(norm_w[f_off + 1u]),
        bitcast<f32>(norm_w[f_off + 2u]),
        bitcast<f32>(norm_w[f_off + 3u]),
      );
    }
    out[out_base + i] = (out[out_base + i] * out_inv) * nw;
  }
}
`;
}

/** Q=1 fused tail: NB <= 15, or NB <= 14 when appending a boundary block. */
function depthMixConvTailWGSL(useSubgroups: boolean): string {
	const header = useSubgroups ? DEPTH_MIX_SG_HEADER : "";
	const redSize = 128;
	const sgArgs = useSubgroups
		? ", @builtin(subgroup_id) sg: u32, @builtin(num_subgroups) sg_count: u32"
		: "";

	return /* wgsl */ `${header}
struct ConvTailParams {
  num_blocks: u32,      // NB prior normalized blocks BEFORE optional boundary push
  hidden: u32,          // H (multiple of 4)
  flags: u32,           // bit0: apply_norm, bit2: is_block_boundary, bit3: norm_w_is_bf16
  conv_w_u32_off: u32,  // u32 offset into conv_w (2 u32s = 4 BF16 taps per channel)
  conv_state_off: u32,  // float offset into conv_state ([3, H] per visit, multiple of 4)
  query_offset: u32,    // float offset into queries (multiple of 4)
  norm_w_offset: u32,   // u32 offset into norm_w
  _pad: u32,
}
@group(0) @binding(0) var<uniform> p: ConvTailParams;
@group(0) @binding(1) var<storage, read_write> norm_blocks: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> conv_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> conv_w: array<u32>;
@group(0) @binding(4) var<storage, read_write> conv_state: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> residual_io: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> queries: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> norm_w: array<u32>;
@group(0) @binding(8) var<storage, read_write> out: array<vec4<f32>>;
${BF16_VEC4_HELPERS}
const INV_SQRT5: f32 = ${STATIC_SCONV_INV_SCALE};
const EPS: f32 = ${RMS_NORM_EPS};
var<workgroup> sh_red: array<f32, ${redSize}>;
var<workgroup> sh_tot: array<f32, 18>;
var<workgroup> sh_wts: array<f32, 16>;

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) lid: u32${sgArgs}) {
  let vec_h = p.hidden >> 2u;
  let is_boundary = (p.flags & 4u) != 0u;
  let apply_norm = (p.flags & 1u) != 0u;
  let is_bf16 = (p.flags & 8u) != 0u;
  let st_voff = p.conv_state_off >> 2u;
  let q_base = p.query_offset >> 2u;
  let NB = p.num_blocks;
  let scale = inverseSqrt(f32(p.hidden));

  // Pass 1: Fused 4-tap static sconv + residual + shift state + ALL NB+1 scores in ONE loop!
  var ss_v: f32 = 0.0;
  var ss_old: f32 = 0.0;
  var dl: f32 = 0.0;
  var d0: f32 = 0.0; var d1: f32 = 0.0; var d2: f32 = 0.0; var d3: f32 = 0.0;
  var d4: f32 = 0.0; var d5: f32 = 0.0; var d6: f32 = 0.0; var d7: f32 = 0.0;

  for (var i = lid; i < vec_h; i += 128u) {
    let a0 = conv_in[i];
    let s0 = conv_state[st_voff + i];
    let s1 = conv_state[st_voff + vec_h + i];
    let s2 = conv_state[st_voff + 2u * vec_h + i];

    let cw0 = p.conv_w_u32_off + i * 8u;
    let w0a = conv_w[cw0];      let w0b = conv_w[cw0 + 1u];
    let w1a = conv_w[cw0 + 2u]; let w1b = conv_w[cw0 + 3u];
    let w2a = conv_w[cw0 + 4u]; let w2b = conv_w[cw0 + 5u];
    let w3a = conv_w[cw0 + 6u]; let w3b = conv_w[cw0 + 7u];
    let c0 = (unpack_bf16_lo(w0a) * s0.x + unpack_bf16_hi(w0a) * s1.x + unpack_bf16_lo(w0b) * s2.x + unpack_bf16_hi(w0b) * a0.x + a0.x) * INV_SQRT5;
    let c1 = (unpack_bf16_lo(w1a) * s0.y + unpack_bf16_hi(w1a) * s1.y + unpack_bf16_lo(w1b) * s2.y + unpack_bf16_hi(w1b) * a0.y + a0.y) * INV_SQRT5;
    let c2 = (unpack_bf16_lo(w2a) * s0.z + unpack_bf16_hi(w2a) * s1.z + unpack_bf16_lo(w2b) * s2.z + unpack_bf16_hi(w2b) * a0.z + a0.z) * INV_SQRT5;
    let c3 = (unpack_bf16_lo(w3a) * s0.w + unpack_bf16_hi(w3a) * s1.w + unpack_bf16_lo(w3b) * s2.w + unpack_bf16_hi(w3b) * a0.w + a0.w) * INV_SQRT5;
    let cv = vec4<f32>(c0, c1, c2, c3);

    conv_state[st_voff + i] = s1;
    conv_state[st_voff + vec_h + i] = s2;
    conv_state[st_voff + 2u * vec_h + i] = a0;

    let prev_x = residual_io[i];
    if (is_boundary) {
      norm_blocks[NB * vec_h + i] = prev_x;
      ss_old += dot(prev_x, prev_x);
    }
    let r = select(cv + prev_x, cv, is_boundary);
    residual_io[i] = r;
    ss_v += dot(r, r);

    let qv = queries[q_base + i];
    dl += dot(r, qv);
    if (NB > 0u) { d0 += dot(norm_blocks[i], qv); }
    if (NB > 1u) { d1 += dot(norm_blocks[vec_h + i], qv); }
    if (NB > 2u) { d2 += dot(norm_blocks[2u * vec_h + i], qv); }
    if (NB > 3u) { d3 += dot(norm_blocks[3u * vec_h + i], qv); }
    if (NB > 4u) { d4 += dot(norm_blocks[4u * vec_h + i], qv); }
    if (NB > 5u) { d5 += dot(norm_blocks[5u * vec_h + i], qv); }
    if (NB > 6u) { d6 += dot(norm_blocks[6u * vec_h + i], qv); }
    if (NB > 7u) { d7 += dot(norm_blocks[7u * vec_h + i], qv); }
  }

  ${reduce10Slots(useSubgroups, "NB")}

  var eff_nb = NB;
  if (is_boundary) {
    var tot_old: f32 = 0.0;
    ${reduce128Single(useSubgroups, "ss_old", "tot_old")}
    let inv_old = inverseSqrt(tot_old / f32(p.hidden) + EPS);
    let dst_b = NB * vec_h;
    var d_new: f32 = 0.0;
    for (var i = lid; i < vec_h; i += 128u) {
      let nb_v = norm_blocks[dst_b + i] * inv_old;
      norm_blocks[dst_b + i] = nb_v;
      d_new += dot(nb_v, queries[q_base + i]);
    }
    var td_new: f32 = 0.0;
    ${reduce128Single(useSubgroups, "d_new", "td_new")}
    if (lid == 0u) { sh_tot[NB] = td_new; }
    eff_nb = NB + 1u;
  }
  for (var b = 8u; b < NB; b++) {
    var db: f32 = 0.0;
    let b_base = b * vec_h;
    for (var i = lid; i < vec_h; i += 128u) { db += dot(norm_blocks[b_base + i], queries[q_base + i]); }
    var tdb: f32 = 0.0;
    ${reduce128Single(useSubgroups, "db", "tdb")}
    if (lid == 0u) { sh_tot[b] = tdb; }
  }
  if (is_boundary || NB > 8u) { workgroupBarrier(); }

  let rl = inverseSqrt(sh_tot[17] / f32(p.hidden) + EPS);
  if (lid == 0u) {
    var mx: f32 = (sh_tot[16] * rl) * scale;
    sh_wts[eff_nb] = mx;
    for (var s = 0u; s < eff_nb; s++) {
      let sc = sh_tot[s] * scale;
      sh_wts[s] = sc;
      mx = max(mx, sc);
    }
    var denom: f32 = 0.0;
    for (var s = 0u; s <= eff_nb; s++) {
      let e = exp(sh_wts[s] - mx);
      sh_wts[s] = e;
      denom += e;
    }
    let inv_d = 1.0 / denom;
    for (var s = 0u; s <= eff_nb; s++) { sh_wts[s] *= inv_d; }
  }
  workgroupBarrier();

  let w_last = sh_wts[eff_nb] * rl;
  if (!apply_norm) {
    for (var i = lid; i < vec_h; i += 128u) {
      var acc = w_last * residual_io[i];
      for (var s = 0u; s < eff_nb; s++) { acc += sh_wts[s] * norm_blocks[s * vec_h + i]; }
      out[i] = acc;
    }
    return;
  }

  var mix_ss: f32 = 0.0;
  for (var i = lid; i < vec_h; i += 128u) {
    var acc = w_last * residual_io[i];
    for (var s = 0u; s < eff_nb; s++) { acc += sh_wts[s] * norm_blocks[s * vec_h + i]; }
    out[i] = acc;
    mix_ss += dot(acc, acc);
  }
  var tot_mix: f32 = 0.0;
  ${reduce128Single(useSubgroups, "mix_ss", "tot_mix")}
  let out_inv = inverseSqrt(tot_mix / f32(p.hidden) + EPS);
  for (var i = lid; i < vec_h; i += 128u) {
    var nw: vec4<f32>;
    if (is_bf16) {
      let b_off = p.norm_w_offset + i * 2u;
      nw = unpack_bf16_vec4(norm_w[b_off], norm_w[b_off + 1u]);
    } else {
      let f_off = p.norm_w_offset + i * 4u;
      nw = vec4<f32>(
        bitcast<f32>(norm_w[f_off]),
        bitcast<f32>(norm_w[f_off + 1u]),
        bitcast<f32>(norm_w[f_off + 2u]),
        bitcast<f32>(norm_w[f_off + 3u]),
      );
    }
    out[i] = (out[i] * out_inv) * nw;
  }
}
`;
}

export function createInklingDepthMixPipelines(
	device: GPUDevice,
	opts: { forceWorkgroup?: boolean } = {},
): InklingDepthMixPipelines {
	// Workgroup-wide subgroupAdd folds arbitrary subgroup widths (4..128) and WGSL §15.5
	// partially-filled subgroups using subgroupElect(), @builtin(subgroup_id), and
	// @builtin(num_subgroups) inside sh_red[128]. Fall back to the workgroup tree only
	// when subgroups or the WGSL subgroup_id feature are unavailable (or forced off).
	const wgslFeatures = globalThis.navigator?.gpu?.wgslLanguageFeatures;
	const hasSubgroupId = typeof wgslFeatures?.has === "function" && wgslFeatures.has("subgroup_id");
	const useSubgroups =
		!opts.forceWorkgroup &&
		device.features.has("subgroups") &&
		hasSubgroupId;
	const make = (label: string, code: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
		});
	return {
		reduce: useSubgroups ? "subgroup" : "workgroup",
		depthMixStep: make("inkling_depth_mix_step", depthMixStepWGSL(useSubgroups)),
		depthMixConvTail: make("inkling_depth_mix_conv_tail", depthMixConvTailWGSL(useSubgroups)),
	};
}
