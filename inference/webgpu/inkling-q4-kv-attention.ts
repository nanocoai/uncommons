// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// 1-Cacheline (128 B) Interleaved Q4_G64 Inkling 2 Mini Single-Token Decode Attention
// ===================================================================================
// Packs K (64 B) and V (64 B) for each (pos, kvHead) into ONE exact 128-byte cache line
// plus one 16-byte vec4<u32> metadata word (144 B total per (pos, kvHead)):
//   - 3.56x smaller than f16 (512 B) — saves 0.77 GB at 32K context across the 8 global visits
//   - 1.89x smaller than Q8  (272 B) — saves 0.27 GB at 32K context across the 8 global visits
//
// PosBlock8 Head-Major Layout (zero extra stride params; 100% drop-in with PrepParams/AttnParams):
//   headSlot(slotPos, h) = ((slotPos >> 3) * kvHeads + h) * 8 + (slotPos & 7)
//   Because the 8 subgroups in a partial workgroup process 8 consecutive positions t0..t0+7
//   for the SAME kvHead h:
//     - KVMeta[headSlot] reads 8 x 16 B = ONE SINGLE shared 128-byte cache line across all 8
//       subgroups (8x less KVMeta cacheline traffic than pos-major!).
//     - KVData[headSlot * 32 + lane] streams 8 x 128 B = 1,024 B contiguous bursts with zero
//       cross-head stride jumps.
//   Inside each 128-byte KVData slot (32 u32 words, HEAD_DIM = 128, group size = 64):
//     byte b in [0..3] of KVData[headSlot * 32 + lane] (dims d = lane*4 + b):
//       low  nibble (bits 0..3): qK in [0..15]
//       high nibble (bits 4..7): qV in [0..15]
//   KVMeta[headSlot] (vec4<u32>, 16 B):
//     .x = pack2x16float(kSpan0, kMin0), .y = pack2x16float(kSpan1, kMin1)
//     .z = pack2x16float(vSpan0, vMin0), .w = pack2x16float(vSpan1, vMin1)
//
// Zero-Hadamard 1-instruction decode + branchless TILE_T=2 register-blocked online softmax:
//   unpack4x8unorm(kv & 0x0f0f0f0fu)         * (kSb.x * 17.0) + kSb.y   // 255 / 15 = 17.0 exact
//   unpack4x8unorm((kv >> 4u) & 0x0f0f0f0fu) * (vSb.x * 17.0) + vSb.y
//   On the zero-bias long-context fast path, pairing 2 adjacent PosBlock8 tokens per iteration
//   issues 2 KV+Meta loads in parallel, cuts o *= corr rescales 2x, and cuts exp2() calls 25%
//   with zero data-dependent branches so Metal-3 software-pipelines across iterations.
//
// Fits within WebGPU's default maxStorageBuffersPerShaderStage = 8 and reuses landed
// INKLING_ATTENTION_COMBINE_WGSL, AttnParams, PrepParams, and scratch helpers from
// inference/webgpu/inkling-attention.ts.

import {
	CHUNK,
	D_REL,
	HEAD_DIM,
	INKLING_ATTENTION_COMBINE_WGSL,
	type InklingAttentionBindings,
	type InklingPrepBindings,
	createInklingAttentionScratch,
	f16BitsToFloat,
	floatToF16Bits,
} from "./inkling-attention.ts";

export const Q4_KV_GROUP = 64;
export const Q4_KV_GROUPS_PER_HEAD = HEAD_DIM / Q4_KV_GROUP; // 2
export const Q4_KV_POS_BLOCK = 8;
export const Q4_KV_BYTES_PER_HEAD_SLOT = 128 + 16; // 144 B (128 B payload + 16 B meta)
export const Q4_UNORM_SCALE_FACTOR = 17.0; // 255.0 / 15.0 exact

const defaultSubgroups = (group: number) => (group <= 3 ? 8 : group <= 4 ? 4 : 2);
const range = (n: number) => Array.from({ length: n }, (_, i) => i);

/** Position capacity rounded up to PosBlock8 granularity (no padding overhead for multiples of 8). */
export function kvPaddedPositionsQ4(positions: number): number {
	if (!Number.isInteger(positions) || positions < 1) throw new RangeError("positions must be an integer >= 1");
	return Math.ceil(positions / Q4_KV_POS_BLOCK) * Q4_KV_POS_BLOCK;
}

/** Map (slotPos, kvHead) -> PosBlock8 headSlot index matching WGSL shaders. */
export function kvHeadSlotQ4(slotPos: number, kvHead: number, kvHeads: number): number {
	return ((slotPos >>> 3) * kvHeads + kvHead) * 8 + (slotPos & 7);
}

/** Interleaved K+V payload words in PosBlock8 1-cacheline (128 B) Q4_G64 format. */
export function kvCombinedWordsQ4(positions: number, kvHeads: number): number {
	if (!Number.isInteger(kvHeads) || kvHeads < 1) throw new RangeError("kvHeads must be an integer >= 1");
	return kvPaddedPositionsQ4(positions) * kvHeads * (HEAD_DIM / 4);
}

/** Interleaved KMeta+VMeta words in PosBlock8 Q4_G64 format (4 u32 words / 16 B per headSlot). */
export function kvCombinedMetaWordsQ4(positions: number, kvHeads: number): number {
	if (!Number.isInteger(kvHeads) || kvHeads < 1) throw new RangeError("kvHeads must be an integer >= 1");
	return kvPaddedPositionsQ4(positions) * kvHeads * Q4_KV_GROUPS_PER_HEAD * 2;
}

/** Total KV bytes per visit for Q4_G64 (144 B per padded (pos, kvHead)). */
export function kvBytesQ4(positions: number, kvHeads: number): number {
	return kvCombinedWordsQ4(positions, kvHeads) * 4 + kvCombinedMetaWordsQ4(positions, kvHeads) * 4;
}

const ATTN_PARAMS_WGSL = /* wgsl */ `
struct AttnParams {
	seqLen: u32,
	start: u32,
	ring: u32,
	chunks: u32,
	kvHeads: u32,
	chunkSize: u32,
	relExtent: u32,
	flags: u32,
	scale: f32,
	_p0: u32,
	_p1: u32,
	_p2: u32,
}
@group(0) @binding(0) var<uniform> p: AttnParams;`;

/**
 * Race-free fused pre-attention prep + PosBlock8 1-cacheline interleaved Q4_G64 KV cache write.
 * Dispatch: (2 * numHeads + kvHeads, 1, 1) with @workgroup_size(32, 1, 1).
 *   - row < H:           Q head -> L2-clip + log-scale tau -> qOut
 *   - H <= row < H + KV: KV head (fused K L2-clip + V RMSNorm + Q4_G64 nibble pack) -> KVData & KVMeta
 *   - H + KV <= row:     R head -> L2-clip + log-scale tau -> rOut
 *
 * Bindings (6 storage buffers, identical slots to inklingAttnPrepWGSL):
 *   0 params, 1 inAct, 2 scales, 3 qOut, 4 rOut, 5 KVData (u32), 6 KVMeta (u32)
 */
export function inklingAttnPrepQ4WGSL(useSubgroups = true): string {
	const sgHeader = useSubgroups ? "enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n" : "";
	const wgDecl = useSubgroups
		? ""
		: "var<workgroup> wgSum: array<f32, 32>;\nvar<workgroup> wgMin: array<f32, 32>;\nvar<workgroup> wgMax: array<f32, 32>;";

	const reduceSum = (varName: string, initVal: string) =>
		useSubgroups
			? `let ${varName} = subgroupAdd(${initVal});`
			: `wgSum[lane] = ${initVal};
		workgroupBarrier();
		if (lane < 16u) { wgSum[lane] += wgSum[lane + 16u]; } workgroupBarrier();
		if (lane < 8u) { wgSum[lane] += wgSum[lane + 8u]; } workgroupBarrier();
		if (lane < 4u) { wgSum[lane] += wgSum[lane + 4u]; } workgroupBarrier();
		if (lane < 2u) { wgSum[lane] += wgSum[lane + 2u]; } workgroupBarrier();
		if (lane == 0u) { wgSum[0] += wgSum[1]; } workgroupBarrier();
		let ${varName} = wgSum[0];`;

	const quantizeHalfBlock = (prefix: string, vecExpr: string) =>
		useSubgroups
			? `var ${prefix}Min = min(min(${vecExpr}.x, ${vecExpr}.y), min(${vecExpr}.z, ${vecExpr}.w));
		var ${prefix}Max = max(max(${vecExpr}.x, ${vecExpr}.y), max(${vecExpr}.z, ${vecExpr}.w));
		${prefix}Min = min(${prefix}Min, subgroupShuffleXor(${prefix}Min, 8u));
		${prefix}Max = max(${prefix}Max, subgroupShuffleXor(${prefix}Max, 8u));
		${prefix}Min = min(${prefix}Min, subgroupShuffleXor(${prefix}Min, 4u));
		${prefix}Max = max(${prefix}Max, subgroupShuffleXor(${prefix}Max, 4u));
		${prefix}Min = min(${prefix}Min, subgroupShuffleXor(${prefix}Min, 2u));
		${prefix}Max = max(${prefix}Max, subgroupShuffleXor(${prefix}Max, 2u));
		${prefix}Min = min(${prefix}Min, subgroupShuffleXor(${prefix}Min, 1u));
		${prefix}Max = max(${prefix}Max, subgroupShuffleXor(${prefix}Max, 1u));
		let ${prefix}Span = ${prefix}Max - ${prefix}Min;
		let ${prefix}Meta = pack2x16float(vec2<f32>(${prefix}Span, ${prefix}Min));
		let ${prefix}Sb = unpack2x16float(${prefix}Meta);
		let ${prefix}InvSpan = select(0.0, 1.0 / ${prefix}Sb.x, ${prefix}Sb.x > 0.0);
		let ${prefix}Norm = clamp((${vecExpr} - vec4<f32>(${prefix}Sb.y)) * ${prefix}InvSpan, vec4<f32>(0.0), vec4<f32>(1.0));
		let ${prefix}Q = vec4<u32>(floor(${prefix}Norm * 15.0 + 0.5));`
			: `wgMin[lane] = min(min(${vecExpr}.x, ${vecExpr}.y), min(${vecExpr}.z, ${vecExpr}.w));
		wgMax[lane] = max(max(${vecExpr}.x, ${vecExpr}.y), max(${vecExpr}.z, ${vecExpr}.w));
		workgroupBarrier();
		if ((lane & 15u) < 8u) {
			wgMin[lane] = min(wgMin[lane], wgMin[lane + 8u]);
			wgMax[lane] = max(wgMax[lane], wgMax[lane + 8u]);
		}
		workgroupBarrier();
		if ((lane & 15u) < 4u) {
			wgMin[lane] = min(wgMin[lane], wgMin[lane + 4u]);
			wgMax[lane] = max(wgMax[lane], wgMax[lane + 4u]);
		}
		workgroupBarrier();
		if ((lane & 15u) < 2u) {
			wgMin[lane] = min(wgMin[lane], wgMin[lane + 2u]);
			wgMax[lane] = max(wgMax[lane], wgMax[lane + 2u]);
		}
		workgroupBarrier();
		if ((lane & 15u) == 0u) {
			wgMin[gBase] = min(wgMin[gBase], wgMin[gBase + 1u]);
			wgMax[gBase] = max(wgMax[gBase], wgMax[gBase + 1u]);
		}
		workgroupBarrier();
		let ${prefix}Min = wgMin[gBase];
		let ${prefix}Span = wgMax[gBase] - ${prefix}Min;
		let ${prefix}Meta = pack2x16float(vec2<f32>(${prefix}Span, ${prefix}Min));
		let ${prefix}Sb = unpack2x16float(${prefix}Meta);
		let ${prefix}InvSpan = select(0.0, 1.0 / ${prefix}Sb.x, ${prefix}Sb.x > 0.0);
		let ${prefix}Norm = clamp((${vecExpr} - vec4<f32>(${prefix}Sb.y)) * ${prefix}InvSpan, vec4<f32>(0.0), vec4<f32>(1.0));
		let ${prefix}Q = vec4<u32>(floor(${prefix}Norm * 15.0 + 0.5));`;

	return /* wgsl */ `${sgHeader}struct PrepParams {
	numHeads: u32,
	kvHeads: u32,
	position: u32,
	ring: u32,
	qkClip: f32,
	relClip: f32,
	rmsEps: f32,
	tau: f32,
}
@group(0) @binding(0) var<uniform> p: PrepParams;
@group(0) @binding(1) var<storage, read> inAct: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> scales: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> qOut: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> rOut: array<f32>;
@group(0) @binding(5) var<storage, read_write> KVData: array<u32>;
@group(0) @binding(6) var<storage, read_write> KVMeta: array<u32>;
${wgDecl}

@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lane = lid.x;
	let row = wg.x;
	let H = p.numHeads;
	let KV = p.kvHeads;
	var slotPos = p.position;
	if (p.ring > 0u) { slotPos = p.position % p.ring; }

	if (row < H) {
		let idx = row * 32u + lane;
		let xv = inAct[idx] * scales[idx];
		${reduceSum("ss", "dot(xv, xv)")}
		let f = min(p.qkClip / (sqrt(ss) + 1e-6), 1.0);
		qOut[idx] = (xv * f) * p.tau;
		return;
	}
	if (row < H + KV) {
		let h = row - H;
		let grp = lane >> 4u;
		let gBase = grp * 16u;
		let xk = inAct[(H + h) * 32u + lane];
		${reduceSum("ssK", "dot(xk, xk)")}
		let fK = min(p.qkClip / (sqrt(ssK) + 1e-6), 1.0);
		let outK = xk * fK;
		${quantizeHalfBlock("k", "outK")}

		let xv = inAct[(H + KV + h) * 32u + lane];
		${reduceSum("ssV", "dot(xv, xv)")}
		let invRms = inverseSqrt(ssV / 128.0 + p.rmsEps);
		let outV = xv * invRms;
		${quantizeHalfBlock("v", "outV")}

		let packedBytes = kQ | (vQ << vec4<u32>(4u));
		let headSlot = ((slotPos >> 3u) * p.kvHeads + h) * 8u + (slotPos & 7u);
		KVData[headSlot * 32u + lane] =
			packedBytes.x | (packedBytes.y << 8u) | (packedBytes.z << 16u) | (packedBytes.w << 24u);
		if ((lane & 15u) == 0u) {
			KVMeta[headSlot * 4u + grp] = kMeta;
			KVMeta[headSlot * 4u + 2u + grp] = vMeta;
		}
		return;
	}
	let h = row - H - KV;
	if (h < H) {
		var a = 0.0;
		if (lane < ${D_REL}u) {
			let rVecBase = (H + 2u * KV) * 32u + h * 4u;
			let sVecBase = H * 32u + h * 4u;
			let vIdx = lane >> 2u;
			let comp = lane & 3u;
			a = inAct[rVecBase + vIdx][comp] * scales[sVecBase + vIdx][comp];
		}
		${reduceSum("ss", "a * a")}
		let f = min(p.relClip / (sqrt(ss) + 1e-6), 1.0);
		if (lane < ${D_REL}u) {
			rOut[h * ${D_REL}u + lane] = (a * f) * p.tau;
		}
	}
}`;
}

/**
 * Partial pass for PosBlock8 1-cacheline (128 B) interleaved Q4_G64 Inkling 2 Mini GQA flash-decoding.
 * Supports both subgroup fast path (useSubgroups = true, branchless TILE_T=2 register-blocked softmax)
 * and portable workgroup-reduction fallback (useSubgroups = false, uniform loop barriers).
 *
 * Bindings (exactly 8 storage buffers, identical slots to inkling-attention.ts):
 *   0 params, 1 Q, 2 KVData (u32, 32 words/slot), 3 KVMeta (vec4<u32>),
 *   4 Pm, 5 Pl, 6 Po, 7 R, 8 RelTable
 */
export function inklingAttentionPartialQ4WGSL(
	group: number,
	subgroups = defaultSubgroups(group),
	useSubgroups = true,
): string {
	if (!Number.isInteger(group) || group < 1 || group > 8) {
		throw new RangeError("group must be 1..8 query heads per KV head");
	}
	if (!Number.isInteger(subgroups) || subgroups < 1 || subgroups > 8) {
		throw new RangeError("subgroups must be 1..8");
	}
	const wgReduceBytes = useSubgroups ? 0 : subgroups * 32 * 4;
	if (subgroups * group * 32 * 16 + subgroups * group * 8 + wgReduceBytes > 16384) {
		throw new RangeError("subgroups * group exceeds 16 KB workgroup storage limit");
	}

	const G = range(group);
	const SUBGROUPS = subgroups;
	const sgHeader = useSubgroups ? "enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n" : "";
	const wgDotDecl = useSubgroups ? "" : `var<workgroup> wgDot: array<f32, ${SUBGROUPS * 32}>;\n`;

	const loadKV = `let headSlot = ((slotPos >> 3u) * p.kvHeads + h) * 8u + (slotPos & 7u);
			let kv = KVData[headSlot * 32u + lane];
			let meta4 = KVMeta[headSlot];
			let kSb = unpack2x16float(select(meta4.x, meta4.y, grp != 0u));
			let vSb = unpack2x16float(select(meta4.z, meta4.w, grp != 0u));
			let k = unpack4x8unorm(kv & 0x0f0f0f0fu) * (kSb.x * 17.0) + vec4<f32>(kSb.y);
			let v = unpack4x8unorm((kv >> 4u) & 0x0f0f0f0fu) * (vSb.x * 17.0) + vec4<f32>(vSb.y);`;

	let fastLoop: string;
	let biasedLoop: string;

	if (useSubgroups) {
		// Branchless TILE_T=2 register-blocked online softmax on the zero-bias fast path:
		// issues 2 adjacent PosBlock8 KV+Meta loads in parallel, cuts o *= corr 2x and exp2() 25%
		// with zero data-dependent branches so Metal-3 pipelines loads across iterations.
		const fastPairBody = G.map(
			(g) => `			{
				let s0 = subgroupAdd(dot(q${g}, k0));
				let s1 = subgroupAdd(dot(q${g}, k1));
				let mNew = max(m${g}, max(s0, s1));
				let corr = exp2(m${g} - mNew);
				let e0 = exp2(s0 - mNew);
				let e1 = exp2(s1 - mNew);
				l${g} = l${g} * corr + e0 + e1;
				o${g} = o${g} * corr + e0 * v0 + e1 * v1;
				m${g} = mNew;
			}`,
		).join("\n");

		const fastSingleBody = G.map(
			(g) => `			{
				let s = subgroupAdd(dot(q${g}, k));
				let mNew = max(m${g}, s);
				let corr = exp2(m${g} - mNew);
				let e = exp2(s - mNew);
				l${g} = l${g} * corr + e;
				o${g} = o${g} * corr + e * v;
				m${g} = mNew;
			}`,
		).join("\n");

		const biasedBody = G.map(
			(g) => `			{
				var s = subgroupAdd(dot(q${g}, k));
				if (hasBias) {
					s += subgroupAdd(rq${g} * relVal);
				}
				let mNew = max(m${g}, s);
				let corr = exp2(m${g} - mNew);
				let e = exp2(s - mNew);
				l${g} = l${g} * corr + e;
				o${g} = o${g} * corr + e * v;
				m${g} = mNew;
			}`,
		).join("\n");

		fastLoop = `		var t = t0 + sg * 2u;
		for (; t + 1u < t1; t += ${SUBGROUPS * 2}u) {
			var sp0 = t;
			var sp1 = t + 1u;
			if (p.ring > 0u) { sp0 = sp0 % p.ring; sp1 = sp1 % p.ring; }
			let hs0 = ((sp0 >> 3u) * p.kvHeads + h) * 8u + (sp0 & 7u);
			let hs1 = ((sp1 >> 3u) * p.kvHeads + h) * 8u + (sp1 & 7u);
			let kv0 = KVData[hs0 * 32u + lane];
			let meta0 = KVMeta[hs0];
			let kv1 = KVData[hs1 * 32u + lane];
			let meta1 = KVMeta[hs1];
			let kSb0 = unpack2x16float(select(meta0.x, meta0.y, grp != 0u));
			let vSb0 = unpack2x16float(select(meta0.z, meta0.w, grp != 0u));
			let k0 = unpack4x8unorm(kv0 & 0x0f0f0f0fu) * (kSb0.x * 17.0) + vec4<f32>(kSb0.y);
			let v0 = unpack4x8unorm((kv0 >> 4u) & 0x0f0f0f0fu) * (vSb0.x * 17.0) + vec4<f32>(vSb0.y);
			let kSb1 = unpack2x16float(select(meta1.x, meta1.y, grp != 0u));
			let vSb1 = unpack2x16float(select(meta1.z, meta1.w, grp != 0u));
			let k1 = unpack4x8unorm(kv1 & 0x0f0f0f0fu) * (kSb1.x * 17.0) + vec4<f32>(kSb1.y);
			let v1 = unpack4x8unorm((kv1 >> 4u) & 0x0f0f0f0fu) * (vSb1.x * 17.0) + vec4<f32>(vSb1.y);
${fastPairBody}
		}
		if (t < t1) {
			var slotPos = t;
			if (p.ring > 0u) { slotPos = t % p.ring; }
			${loadKV}
${fastSingleBody}
		}`;

		biasedLoop = `		for (var t = t0 + sg; t < t1; t += ${SUBGROUPS}u) {
			var slotPos = t;
			if (p.ring > 0u) { slotPos = t % p.ring; }
			${loadKV}
			let dist = qPos - t;
			let hasBias = dist < p.relExtent;
			var relVal = 0.0;
			if (hasBias && lane < ${D_REL}u) {
				relVal = RelTable[dist * ${D_REL}u + lane];
			}
${biasedBody}
		}`;
	} else {
		const wgReduceExpr = (valExpr: string) => `wgDot[sgBase + lane] = ${valExpr};
				workgroupBarrier();
				if (lane < 16u) { wgDot[sgBase + lane] += wgDot[sgBase + lane + 16u]; } workgroupBarrier();
				if (lane < 8u) { wgDot[sgBase + lane] += wgDot[sgBase + lane + 8u]; } workgroupBarrier();
				if (lane < 4u) { wgDot[sgBase + lane] += wgDot[sgBase + lane + 4u]; } workgroupBarrier();
				if (lane < 2u) { wgDot[sgBase + lane] += wgDot[sgBase + lane + 2u]; } workgroupBarrier();
				if (lane == 0u) { wgDot[sgBase] += wgDot[sgBase + 1u]; } workgroupBarrier();
				let s = wgDot[sgBase];
				workgroupBarrier(); // every lane reads s before the next reduction overwrites wgDot[sgBase]`;

		const fastBody = G.map(
			(g) => `			{
				${wgReduceExpr(`select(0.0, dot(q${g}, k), valid)`)}
				if (valid) {
					let mNew = max(m${g}, s);
					let corr = exp2(m${g} - mNew);
					let e = exp2(s - mNew);
					l${g} = l${g} * corr + e;
					o${g} = o${g} * corr + e * v;
					m${g} = mNew;
				}
			}`,
		).join("\n");

		const biasedBody = G.map(
			(g) => `			{
				${wgReduceExpr(`select(0.0, dot(q${g}, k) + select(0.0, rq${g} * relVal, hasBias), valid)`)}
				if (valid) {
					let mNew = max(m${g}, s);
					let corr = exp2(m${g} - mNew);
					let e = exp2(s - mNew);
					l${g} = l${g} * corr + e;
					o${g} = o${g} * corr + e * v;
					m${g} = mNew;
				}
			}`,
		).join("\n");

		fastLoop = `		let sgBase = sg * 32u;
		for (var baseT = t0; baseT < t1; baseT += ${SUBGROUPS}u) {
			let t = baseT + sg;
			let valid = t < t1;
			var k = vec4<f32>(0.0);
			var v = vec4<f32>(0.0);
			if (valid) {
				var slotPos = t;
				if (p.ring > 0u) { slotPos = t % p.ring; }
				let headSlot = ((slotPos >> 3u) * p.kvHeads + h) * 8u + (slotPos & 7u);
				let kv = KVData[headSlot * 32u + lane];
				let meta4 = KVMeta[headSlot];
				let kSb = unpack2x16float(select(meta4.x, meta4.y, grp != 0u));
				let vSb = unpack2x16float(select(meta4.z, meta4.w, grp != 0u));
				k = unpack4x8unorm(kv & 0x0f0f0f0fu) * (kSb.x * 17.0) + vec4<f32>(kSb.y);
				v = unpack4x8unorm((kv >> 4u) & 0x0f0f0f0fu) * (vSb.x * 17.0) + vec4<f32>(vSb.y);
			}
${fastBody}
		}`;

		biasedLoop = `		let sgBase = sg * 32u;
		for (var baseT = t0; baseT < t1; baseT += ${SUBGROUPS}u) {
			let t = baseT + sg;
			let valid = t < t1;
			var k = vec4<f32>(0.0);
			var v = vec4<f32>(0.0);
			var hasBias = false;
			var relVal = 0.0;
			if (valid) {
				var slotPos = t;
				if (p.ring > 0u) { slotPos = t % p.ring; }
				let headSlot = ((slotPos >> 3u) * p.kvHeads + h) * 8u + (slotPos & 7u);
				let kv = KVData[headSlot * 32u + lane];
				let meta4 = KVMeta[headSlot];
				let kSb = unpack2x16float(select(meta4.x, meta4.y, grp != 0u));
				let vSb = unpack2x16float(select(meta4.z, meta4.w, grp != 0u));
				k = unpack4x8unorm(kv & 0x0f0f0f0fu) * (kSb.x * 17.0) + vec4<f32>(kSb.y);
				v = unpack4x8unorm((kv >> 4u) & 0x0f0f0f0fu) * (vSb.x * 17.0) + vec4<f32>(vSb.y);
				let dist = qPos - t;
				hasBias = dist < p.relExtent;
				if (hasBias && lane < ${D_REL}u) {
					relVal = RelTable[dist * ${D_REL}u + lane];
				}
			}
${biasedBody}
		}`;
	}

	return /* wgsl */ `${sgHeader}const LOG2E: f32 = 1.4426950408889634;
${ATTN_PARAMS_WGSL}
@group(0) @binding(1) var<storage, read> Q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> KVData: array<u32>;
@group(0) @binding(3) var<storage, read> KVMeta: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> Pm: array<f32>;
@group(0) @binding(5) var<storage, read_write> Pl: array<f32>;
@group(0) @binding(6) var<storage, read_write> Po: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> R: array<f32>;
@group(0) @binding(8) var<storage, read> RelTable: array<f32>;

var<workgroup> wm: array<f32, ${SUBGROUPS * group}>;
var<workgroup> wl: array<f32, ${SUBGROUPS * group}>;
var<workgroup> wo: array<vec4<f32>, ${SUBGROUPS * group * 32}>;
${wgDotDecl}
@compute @workgroup_size(32, ${SUBGROUPS}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lane = lid.x;
	let sg = lid.y;
	let h = wg.x;
	let c = wg.y;
	let qPos = p.seqLen - 1u;
	let qScale2 = p.scale * LOG2E;
	let grp = lane >> 4u;
${G.map(
	(g) => `	let q${g} = Q[(h * ${group}u + ${g}u) * 32u + lane] * qScale2;
	var m${g} = -1e30; var l${g} = 0.0; var o${g} = vec4<f32>(0.0);`,
).join("\n")}
	let t0 = p.start + c * p.chunkSize;
	let t1 = min(t0 + p.chunkSize, p.seqLen);
	let chunkHasBias = p.relExtent > 0u && (qPos - (t1 - 1u)) < p.relExtent;
	if (!chunkHasBias) {
${fastLoop}
	} else {
${G.map(
	(g) => `		let rq${g} = select(0.0, R[(h * ${group}u + ${g}u) * ${D_REL}u + lane] * LOG2E, lane < ${D_REL}u);`,
).join("\n")}
${biasedLoop}
	}
${G.map(
	(g) => `	wo[(${g}u * ${SUBGROUPS}u + sg) * 32u + lane] = o${g};
	if (lane == 0u) { wm[${g}u * ${SUBGROUPS}u + sg] = m${g}; wl[${g}u * ${SUBGROUPS}u + sg] = l${g}; }`,
).join("\n")}
	workgroupBarrier();
	for (var g = sg; g < ${group}u; g += ${SUBGROUPS}u) {
		let base = g * ${SUBGROUPS}u;
		var M = wm[base];
		for (var i = 1u; i < ${SUBGROUPS}u; i++) { M = max(M, wm[base + i]); }
		var L = 0.0;
		var O = vec4<f32>(0.0);
		for (var i = 0u; i < ${SUBGROUPS}u; i++) {
			let w = exp2(wm[base + i] - M);
			L += w * wl[base + i];
			O += w * wo[(base + i) * 32u + lane];
		}
		let row = (h * ${group}u + g) * p.chunks + c;
		Po[row * 32u + lane] = O;
		if (lane == 0u) { Pm[row] = M; Pl[row] = L; }
	}
}`;
}

export interface InklingQ4KvAttentionPipelines {
	group: number;
	kvFormat: "q4";
	useSubgroups: boolean;
	prep: GPUComputePipeline;
	partial: GPUComputePipeline;
	combine: GPUComputePipeline;
}

export function createInklingQ4KvAttentionPipelines(
	device: GPUDevice,
	group: number,
	subgroups?: number,
	useSubgroups = true,
): InklingQ4KvAttentionPipelines {
	if (!Number.isInteger(group) || group < 1 || group > 8) {
		throw new RangeError("group must be 1..8 query heads per KV head");
	}
	const make = (code: string) =>
		device.createComputePipeline({
			layout: "auto",
			compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
		});
	return {
		group,
		kvFormat: "q4",
		useSubgroups,
		prep: make(inklingAttnPrepQ4WGSL(useSubgroups)),
		partial: make(inklingAttentionPartialQ4WGSL(group, subgroups, useSubgroups)),
		combine: make(INKLING_ATTENTION_COMBINE_WGSL),
	};
}

export function inklingPrepQ4Call(
	device: GPUDevice,
	pipes: InklingQ4KvAttentionPipelines,
	b: InklingPrepBindings,
	numHeads: number,
	kvHeads: number,
) {
	if (!Number.isInteger(numHeads) || numHeads < 1) throw new RangeError("numHeads must be an integer >= 1");
	if (!Number.isInteger(kvHeads) || kvHeads < 1) throw new RangeError("kvHeads must be an integer >= 1");
	const list: [number, GPUBuffer][] = [
		[0, b.params],
		[1, b.inAct],
		[2, b.scales],
		[3, b.qOut],
		[4, b.rOut],
		[5, b.slotA],
		[6, b.slotB],
	];
	const bg = device.createBindGroup({
		layout: pipes.prep.getBindGroupLayout(0),
		entries: list.map(([binding, buffer]) => ({ binding, resource: { buffer } })),
	});
	const workgroups = 2 * numHeads + kvHeads;
	return (pass: GPUComputePassEncoder) => {
		pass.setPipeline(pipes.prep);
		pass.setBindGroup(0, bg);
		pass.dispatchWorkgroups(workgroups);
	};
}

export function inklingAttentionQ4Call(
	device: GPUDevice,
	pipes: InklingQ4KvAttentionPipelines,
	b: InklingAttentionBindings,
	kvHeads: number,
	chunks: number,
) {
	if (!Number.isInteger(kvHeads) || kvHeads < 1) throw new RangeError("kvHeads must be an integer >= 1");
	if (!Number.isInteger(chunks) || chunks < 1) throw new RangeError("chunks must be an integer >= 1");
	const entries = (pipeline: GPUComputePipeline, list: [number, GPUBuffer | GPUBufferBinding][]) =>
		device.createBindGroup({
			layout: pipeline.getBindGroupLayout(0),
			entries: list.map(([binding, res]) => ({ binding, resource: "buffer" in res ? res : { buffer: res } })),
		});
	const partial = entries(pipes.partial, [
		[0, b.params],
		[1, b.q],
		[2, b.slotA],
		[3, b.slotB],
		[4, b.scratch.m],
		[5, b.scratch.l],
		[6, b.scratch.o],
		[7, b.r],
		[8, b.relTable],
	]);
	const combine = entries(pipes.combine, [
		[0, b.params],
		[4, b.scratch.m],
		[5, b.scratch.l],
		[6, b.scratch.o],
		[7, b.out],
		[8, b.sinks],
		[9, b.gate],
	]);
	return (pass: GPUComputePassEncoder) => {
		pass.setPipeline(pipes.partial);
		pass.setBindGroup(0, partial);
		pass.dispatchWorkgroups(kvHeads, chunks);
		pass.setPipeline(pipes.combine);
		pass.setBindGroup(0, combine);
		pass.dispatchWorkgroups(kvHeads * pipes.group);
	};
}

export { CHUNK, createInklingAttentionScratch };

// ------------------------------------------------------------------ CPU Reference Codec

function quantizeGroup64Q4(
	src: Float32Array,
	off: number,
): { nibbles: Uint8Array; metaWord: number } {
	let lo = Infinity;
	let hi = -Infinity;
	for (let i = 0; i < Q4_KV_GROUP; i++) {
		const v = src[off + i]!;
		if (v < lo) lo = v;
		if (v > hi) hi = v;
	}
	const spanBits = floatToF16Bits(hi - lo);
	const minBits = floatToF16Bits(lo);
	const metaWord = (spanBits | (minBits << 16)) >>> 0;
	const spanF16 = f16BitsToFloat(spanBits);
	const minF16 = f16BitsToFloat(minBits);
	const invSpan = spanF16 > 0 ? 1 / spanF16 : 0;
	const nibbles = new Uint8Array(Q4_KV_GROUP);
	for (let i = 0; i < Q4_KV_GROUP; i++) {
		const norm = Math.max(0, Math.min(1, (src[off + i]! - minF16) * invSpan));
		nibbles[i] = Math.floor(norm * 15 + 0.5);
	}
	return { nibbles, metaWord };
}

/**
 * Pack K and V Float32Arrays ([positions * kvHeads * 128] each) into PosBlock8 1-cacheline (128 B)
 * interleaved Q4_G64 (KVData, KVMeta) buffers matching inklingAttnPrepQ4WGSL bit-for-bit.
 */
export function packCombinedKvQ4Cpu(
	keys: Float32Array,
	values: Float32Array,
	kvHeads = 1,
): { data: Uint32Array; meta: Uint32Array } {
	if (keys.length !== values.length) throw new RangeError("keys and values must have equal length");
	if (!Number.isInteger(kvHeads) || kvHeads < 1) throw new RangeError("kvHeads must be an integer >= 1");
	const stride = kvHeads * HEAD_DIM;
	if (keys.length % stride !== 0) throw new RangeError("length must be a multiple of kvHeads * HEAD_DIM");
	const positions = keys.length / stride;
	const paddedPos = kvPaddedPositionsQ4(positions);
	const data = new Uint32Array(paddedPos * kvHeads * 32);
	const meta = new Uint32Array(paddedPos * kvHeads * 4);
	for (let pos = 0; pos < positions; pos++) {
		for (let h = 0; h < kvHeads; h++) {
			const srcHead = pos * kvHeads + h;
			const dstSlot = kvHeadSlotQ4(pos, h, kvHeads);
			for (let g = 0; g < Q4_KV_GROUPS_PER_HEAD; g++) {
				const off = srcHead * HEAD_DIM + g * Q4_KV_GROUP;
				const qk = quantizeGroup64Q4(keys, off);
				const qv = quantizeGroup64Q4(values, off);
				meta[dstSlot * 4 + g] = qk.metaWord;
				meta[dstSlot * 4 + 2 + g] = qv.metaWord;
				const wordBase = dstSlot * 32 + g * 16;
				for (let w = 0; w < 16; w++) {
					const b0 = qk.nibbles[w * 4]! | (qv.nibbles[w * 4]! << 4);
					const b1 = qk.nibbles[w * 4 + 1]! | (qv.nibbles[w * 4 + 1]! << 4);
					const b2 = qk.nibbles[w * 4 + 2]! | (qv.nibbles[w * 4 + 2]! << 4);
					const b3 = qk.nibbles[w * 4 + 3]! | (qv.nibbles[w * 4 + 3]! << 4);
					data[wordBase + w] = (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)) >>> 0;
				}
			}
		}
	}
	return { data, meta };
}

/**
 * Dequantize PosBlock8 1-cacheline interleaved Q4_G64 (KVData, KVMeta) back to [positions, kvHeads, 128]
 * separate K and V Float32Arrays (matching referenceInklingAttention's [pos, kvHead, d] layout).
 */
export function dequantizeCombinedKvQ4Cpu(
	data: Uint32Array,
	meta: Uint32Array,
	kvHeads = 1,
	positions?: number,
): { keys: Float32Array; values: Float32Array } {
	if (!Number.isInteger(kvHeads) || kvHeads < 1) throw new RangeError("kvHeads must be an integer >= 1");
	const wordsPerPos = kvHeads * 32;
	if (data.length % wordsPerPos !== 0) throw new RangeError("data length must be a multiple of kvHeads * 32");
	const paddedPos = data.length / wordsPerPos;
	if (meta.length !== paddedPos * kvHeads * 4) throw new RangeError("meta length must equal paddedPos * kvHeads * 4");
	const outPos = positions ?? paddedPos;
	if (!Number.isInteger(outPos) || outPos < 1 || outPos > paddedPos) {
		throw new RangeError("positions must be 1..paddedPos");
	}
	const keys = new Float32Array(outPos * kvHeads * HEAD_DIM);
	const values = new Float32Array(outPos * kvHeads * HEAD_DIM);
	for (let pos = 0; pos < outPos; pos++) {
		for (let h = 0; h < kvHeads; h++) {
			const srcSlot = kvHeadSlotQ4(pos, h, kvHeads);
			const dstHead = pos * kvHeads + h;
			for (let g = 0; g < Q4_KV_GROUPS_PER_HEAD; g++) {
				const kMeta = meta[srcSlot * 4 + g]!;
				const vMeta = meta[srcSlot * 4 + 2 + g]!;
				const kSpan = f16BitsToFloat(kMeta & 0xffff);
				const kMin = f16BitsToFloat(kMeta >>> 16);
				const vSpan = f16BitsToFloat(vMeta & 0xffff);
				const vMin = f16BitsToFloat(vMeta >>> 16);
				const kScale = kSpan / 15;
				const vScale = vSpan / 15;
				const off = dstHead * HEAD_DIM + g * Q4_KV_GROUP;
				const wordBase = srcSlot * 32 + g * 16;
				for (let w = 0; w < 16; w++) {
					const word = data[wordBase + w]!;
					for (let b = 0; b < 4; b++) {
						const byte = (word >>> (b * 8)) & 0xff;
						const qk = byte & 0x0f;
						const qv = (byte >>> 4) & 0x0f;
						keys[off + w * 4 + b] = qk * kScale + kMin;
						values[off + w * 4 + b] = qv * vScale + vMin;
					}
				}
			}
		}
	}
	return { keys, values };
}
