// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Tiled FlashAttention-2 (BQ=32, BK=16/32) Prefill Kernel directly over PosBlock8 3.5-Bit Hadamard KV
// ===================================================================================================
// Eliminates the 32x redundant global KV35 DRAM reads of per-query / K=8 split-K prefill attention:
//   - Each workgroup handles BQ=32 queries for 1 query head, cooperatively dequantizing each BK=16 or
//     BK=32 PosBlock8 KV35 tile (KVData + KVMeta) into workgroup SRAM ONCE and reusing it across all
//     32 queries in the rotated FWHT_128 basis (dot(Q_rot, K_rot) == dot(Q, K)).
//   - Zero inverse Hadamard transform inside the K/V loop: accumulates O_rot in FP32 registers and
//     performs ONE FP32 inverse FWHT_128 + signV unflip + sigmoid output gate per query at the end,
//     reusing smS (512 f32s = 4 x 128 dims) in-place. The subgroup path adds two scalar workgroup words for the lane vote.
//   - Fits within 8 storage buffers (Q_rot, KVData, KVMeta, R, RelTable, Sinks, Gate, Out), <= 15.1 KiB
//     SRAM in packed_bk16 (portable 16 KiB limit) and <= 23.4 KiB SRAM in f16_bk32 (Apple Metal-3 32 KiB).
//   - Supports both subgroup-shuffle FWHT (32-lane Metal/WebGPU) and uniform-barrier workgroup FWHT.

import {
	PREFILL_FA2_LARGE_MIN_SMEM,
	type PrefillAttentionFa2Variant,
	prefillAttentionFa2Dispatch,
} from "../webgpu/inkling-prefill.ts";
import {
	KV35_DATA_WORDS_PER_SLOT,
	KV35_SIGN_V_WORDS,
} from "./inkling-hadamard-kv35.ts";

export { prefillAttentionFa2Dispatch, PREFILL_FA2_LARGE_MIN_SMEM, type PrefillAttentionFa2Variant };

// Workgroup storage requirements: packed_bk16/f16_bk16 use 15,104 B; subgroup vote adds 32 B.
const PREFILL_KV35_FA2_PORTABLE_MIN_SMEM = 15104;
const PREFILL_KV35_FA2_VOTE_SMEM = 32;

function assertKv35Fa2Variant(variant: string): asserts variant is PrefillAttentionFa2Variant {
	if (variant !== "packed_bk16" && variant !== "f16_bk16" && variant !== "f16_bk32") {
		throw new RangeError(`Unknown PrefillAttentionFa2Variant "${String(variant)}"`);
	}
}

export interface InklingKv35PrefillFa2Options {
	/** Force a specific SRAM/tile variant (testing/A-B). Defaults to f16_bk32 when supported else packed_bk16. */
	variant?: PrefillAttentionFa2Variant;
	/** Force portable packed_bk16 even when shader-f16 is available. */
	forcePortableFallback?: boolean;
	/** Use 32-lane subgroupShuffleXor for final inverse FWHT_128 (auto-detected from adapterInfo when omitted). */
	useSubgroups?: boolean;
}

export interface InklingKv35PrefillFa2Pipelines {
	attention: GPUComputePipeline;
	variant: PrefillAttentionFa2Variant;
	useSubgroups: boolean;
}

/** Fail closed: a missing feature list must not emit `requires subgroup_id`. */
function fa2SubgroupIdPresent(): boolean {
	const features = globalThis.navigator?.gpu?.wgslLanguageFeatures;
	if (!features || typeof features.has !== "function") return false;
	return features.has("subgroup_id");
}

/**
 * Generate the BQ=32 tiled FlashAttention-2 WGSL kernel directly over PosBlock8 KV35 (`KVData` + `KVMeta`).
 *
 * Bindings (1 uniform + 8 storage buffers, matching `prefillAttentionFa2Dispatch` uniform layout):
 *   0: PrefillAttnParams (48 B)
 *   1: Q_rot [qLen, numHeads, 128] (vec4<f32>, pre-rotated by `kv35MultiPrep`)
 *   2: KVData (PosBlock8 packed 3-bit K+V words)
 *   3: KVMeta (PosBlock8 packed vec4<u32> group-64 f16 span/min)
 *   4: R [qLen, numHeads, 16] (vec4<f32>)
 *   5: RelTable [relExtent, 16] (vec4<f32>)
 *   6: Sinks [qLen, numHeads] (f32)
 *   7: Gate [qLen, numHeads, 128] (vec4<f32>)
 *   8: Out [qLen, numHeads, 128] (vec4<f32>, final un-rotated gated attention output)
 */
export function prefillAttentionKv35Fa2WGSL(
	variant: PrefillAttentionFa2Variant = "packed_bk16",
	useSubgroups = true,
): string {
	assertKv35Fa2Variant(variant);
	const BQ = 32;
	const WG_X = 8;
	const WG_Y = 16;
	const STR = 33;
	const useF16 = variant !== "packed_bk16";
	const BK = variant === "f16_bk32" ? 32 : 16;
	const RK = BK / WG_Y; // 1 for BK=16, 2 for BK=32
	const wordsPerThread = BK / 16;
	const threadsPerKey = 128 / BK;
	// Decode the tile's keys or values into smKV. Each thread unpacks its own 16-dim words of one slot, so no word is read twice.
	const loadTile = (value: boolean) => `		{
			let j = tid / ${threadsPerKey}u;
			let part = (tid % ${threadsPerKey}u) * ${wordsPerThread}u;
			if (j < kCount) {
				var sp = k0 + j;
				if (p.ring > 0u) { sp = sp % p.ring; }
				let hs = ((sp >> 3u) * p.kvHeads + kvHead) * 8u + (sp & 7u);
				let kvMeta = KVMeta[hs];
				let sb = unpack2x16float(select(${value ? "kvMeta.z, kvMeta.w" : "kvMeta.x, kvMeta.y"}, part >= 4u));
				for (var w = part; w < part + ${wordsPerThread}u; w++) {
					let lo = KVData[hs * ${KV35_DATA_WORDS_PER_SLOT}u + ${value ? "8u + " : ""}w];
					let hi = KVData[hs * ${KV35_DATA_WORDS_PER_SLOT}u + 16u + w]${value ? " >> 4u" : ""};
					for (var b = 0u; b < 4u; b++) {
						let kv = fma(decode3bit4((lo >> (b * 8u)) & 0xffu, (hi >> (b * 8u)) & 15u), vec4<f32>(sb.x * INV7), vec4<f32>(sb.y));
						smKV[j * ${STR}u + w * 4u + b] = ${packVec4("kv")};
					}
				}
			}
		}`;

	const smElemType = useF16 ? "vec4<f16>" : "vec2<u32>";
	const packVec4 = (expr: string) =>
		useF16
			? `vec4<f16>(clamp(${expr}, vec4<f32>(-65504.0), vec4<f32>(65504.0)))`
			: `vec2<u32>(pack2x16float(clamp((${expr}).xy, vec2<f32>(-65504.0), vec2<f32>(65504.0))), pack2x16float(clamp((${expr}).zw, vec2<f32>(-65504.0), vec2<f32>(65504.0))))`;
	const readSm = (expr: string) => (useF16 ? `vec4<f32>(${expr})` : `loadPackedF16x4(${expr})`);

	const p1ScoreInit =
		RK === 1
			? `var s0 = 0.0; var s1 = 0.0; var s2 = 0.0; var s3 = 0.0;`
			: `var s0a = 0.0; var s1a = 0.0; var s2a = 0.0; var s3a = 0.0;
		var s0b = 0.0; var s1b = 0.0; var s2b = 0.0; var s3b = 0.0;`;

	const useSmR = RK === 2;
	const dot4Rel = (rPfx: string) =>
		`(dot(${rPfx}0, e0) + dot(${rPfx}1, e1) + dot(${rPfx}2, e2) + dot(${rPfx}3, e3))`;

	const p1DotBody =
		RK === 1
			? `		let kIdx = ty;
		if (kIdx < kCount) {
			let kb = kIdx * ${STR}u;
			for (var d = 0u; d < 32u; d++) {
				let kv = ${readSm("smKV[kb + d]")};
				s0 += dot(${readSm("smQ[qb0 + d]")}, kv);
				s1 += dot(${readSm("smQ[qb1 + d]")}, kv);
				s2 += dot(${readSm("smQ[qb2 + d]")}, kv);
				s3 += dot(${readSm("smQ[qb3 + d]")}, kv);
			}
			let t = k0 + kIdx;
			if (tileNeedsBias) {
				let relLim = select(p.relExtent, min(p.relExtent, p.window), p.window > 0u);
				for (var mq = 0u; mq < 4u; mq++) {
					let ql = tx * 4u + mq;
					let qIdx = qBase + ql;
					let qPos = p.offset + qIdx;
					if (qIdx < p.qLen && t <= qPos) {
						let dist = qPos - t;
						if (dist < relLim) {
							let rOff4 = (qIdx * p.numHeads + head) * 4u;
							let tb4 = dist * 4u;
							let rb = (dot(R[rOff4], RelTable[tb4]) + dot(R[rOff4 + 1u], RelTable[tb4 + 1u]) +
								dot(R[rOff4 + 2u], RelTable[tb4 + 2u]) + dot(R[rOff4 + 3u], RelTable[tb4 + 3u])) * LOG2E;
							if (mq == 0u) { s0 += rb; } else if (mq == 1u) { s1 += rb; } else if (mq == 2u) { s2 += rb; } else { s3 += rb; }
						}
					}
				}
			}
		}
		let sq = (tx * ${BK}u + kIdx) * 4u;
		smS[sq] = s0; smS[sq + 1u] = s1; smS[sq + 2u] = s2; smS[sq + 3u] = s3;`
			: `		let kA = ty * 2u;
		let kB = kA + 1u;
		let vA = kA < kCount;
		let vB = kB < kCount;
		let kbA = min(kA, kCount - 1u) * ${STR}u;
		let kbB = min(kB, kCount - 1u) * ${STR}u;
		if (vA) {
			for (var d = 0u; d < 32u; d++) {
				let q0 = ${readSm("smQ[qb0 + d]")}; let q1 = ${readSm("smQ[qb1 + d]")};
				let q2 = ${readSm("smQ[qb2 + d]")}; let q3 = ${readSm("smQ[qb3 + d]")};
				let kvA = ${readSm("smKV[kbA + d]")};
				let kvB = ${readSm("smKV[kbB + d]")};
				s0a += dot(q0, kvA); s1a += dot(q1, kvA); s2a += dot(q2, kvA); s3a += dot(q3, kvA);
				s0b += dot(q0, kvB); s1b += dot(q1, kvB); s2b += dot(q2, kvB); s3b += dot(q3, kvB);
			}
			if (tileNeedsBias) {
				let relLim = select(p.relExtent, min(p.relExtent, p.window), p.window > 0u);
				let tA = k0 + kA; let tB = k0 + kB;
				let q0Idx = qBase + tx * 4u;
				let q0Pos = p.offset + q0Idx;
				let rb = tx * 16u;
				let r00 = smR[rb]; let r01 = smR[rb + 1u]; let r02 = smR[rb + 2u]; let r03 = smR[rb + 3u];
				let r10 = smR[rb + 4u]; let r11 = smR[rb + 5u]; let r12 = smR[rb + 6u]; let r13 = smR[rb + 7u];
				let r20 = smR[rb + 8u]; let r21 = smR[rb + 9u]; let r22 = smR[rb + 10u]; let r23 = smR[rb + 11u];
				let r30 = smR[rb + 12u]; let r31 = smR[rb + 13u]; let r32 = smR[rb + 14u]; let r33 = smR[rb + 15u];
				if (vB && q0Idx < p.qLen && q0Pos >= tB) {
					let dist = q0Pos - tB;
					if (dist < relLim) {
						let tb = dist * 4u;
						let e0 = RelTable[tb]; let e1 = RelTable[tb + 1u]; let e2 = RelTable[tb + 2u]; let e3 = RelTable[tb + 3u];
						s0b += ${dot4Rel("r0")};
					}
				}
				if (q0Pos >= tA) {
					let dist = q0Pos - tA;
					if (dist < relLim) {
						let tb = dist * 4u;
						let e0 = RelTable[tb]; let e1 = RelTable[tb + 1u]; let e2 = RelTable[tb + 2u]; let e3 = RelTable[tb + 3u];
						if (q0Idx < p.qLen) { s0a += ${dot4Rel("r0")}; }
						if (vB && q0Idx + 1u < p.qLen) { s1b += ${dot4Rel("r1")}; }
					}
				}
				if (q0Pos + 1u >= tA) {
					let dist = (q0Pos + 1u) - tA;
					if (dist < relLim) {
						let tb = dist * 4u;
						let e0 = RelTable[tb]; let e1 = RelTable[tb + 1u]; let e2 = RelTable[tb + 2u]; let e3 = RelTable[tb + 3u];
						if (q0Idx + 1u < p.qLen) { s1a += ${dot4Rel("r1")}; }
						if (vB && q0Idx + 2u < p.qLen) { s2b += ${dot4Rel("r2")}; }
					}
				}
				if (q0Pos + 2u >= tA) {
					let dist = (q0Pos + 2u) - tA;
					if (dist < relLim) {
						let tb = dist * 4u;
						let e0 = RelTable[tb]; let e1 = RelTable[tb + 1u]; let e2 = RelTable[tb + 2u]; let e3 = RelTable[tb + 3u];
						if (q0Idx + 2u < p.qLen) { s2a += ${dot4Rel("r2")}; }
						if (vB && q0Idx + 3u < p.qLen) { s3b += ${dot4Rel("r3")}; }
					}
				}
				if (q0Idx + 3u < p.qLen && q0Pos + 3u >= tA) {
					let dist = (q0Pos + 3u) - tA;
					if (dist < relLim) {
						let tb = dist * 4u;
						let e0 = RelTable[tb]; let e1 = RelTable[tb + 1u]; let e2 = RelTable[tb + 2u]; let e3 = RelTable[tb + 3u];
						s3a += ${dot4Rel("r3")};
					}
				}
			}
		}
		let sq = (tx * ${BK}u + kA) * 4u;
		smS[sq] = s0a; smS[sq + 1u] = s1a; smS[sq + 2u] = s2a; smS[sq + 3u] = s3a;
		smS[sq + 4u] = s0b; smS[sq + 5u] = s1b; smS[sq + 6u] = s2b; smS[sq + 7u] = s3b;`;

	const fwhtWorkgroup = `		res = fwht4(res);
		workgroupBarrier();
		for (var bit = 1u; bit < 32u; bit <<= 1u) {
			smS[sOff] = res.x; smS[sOff + 1u] = res.y; smS[sOff + 2u] = res.z; smS[sOff + 3u] = res.w;
			workgroupBarrier();
			let pOff = (mq * 32u + (lane ^ bit)) * 4u;
			let peer = vec4<f32>(smS[pOff], smS[pOff + 1u], smS[pOff + 2u], smS[pOff + 3u]);
			workgroupBarrier();
			res = select(res + peer, peer - res, (lane & bit) != 0u);
		}
		res *= INV_SQRT_128;`;
	const fwhtBody = useSubgroups
		? `		if (kv35_mapped) {
			res = fwht4(res);
			for (var bit = 1u; bit < 32u; bit <<= 1u) {
				let peer = subgroupShuffleXor(res, bit);
				res = select(res + peer, peer - res, (lane & bit) != 0u);
			}
			res *= INV_SQRT_128;
		} else {
			res = fwht4(res);
			workgroupBarrier();
			for (var bit = 1u; bit < 32u; bit <<= 1u) {
				smS[sOff] = res.x; smS[sOff + 1u] = res.y; smS[sOff + 2u] = res.z; smS[sOff + 3u] = res.w;
				workgroupBarrier();
				let pOff = (mq * 32u + (lane ^ bit)) * 4u;
				let peer = vec4<f32>(smS[pOff], smS[pOff + 1u], smS[pOff + 2u], smS[pOff + 3u]);
				workgroupBarrier();
				res = select(res + peer, peer - res, (lane & bit) != 0u);
			}
			res *= INV_SQRT_128;
		}`
		: fwhtWorkgroup;

	const enables = `${useSubgroups ? "enable subgroups;\nrequires subgroup_id;\ndiagnostic(off, subgroup_uniformity);\n" : ""}${useF16 ? "enable f16;\n" : ""}`;

	return /* wgsl */ `${enables}const LOG2E: f32 = 1.4426950408889634;
const INV_SQRT_128: f32 = 0.08838834764831845;
const INV7: f32 = 0.14285714285714285;
const BQ: u32 = ${BQ}u;
const BK: u32 = ${BK}u;

struct PrefillAttnParams {
	qLen: u32,
	offset: u32,
	numHeads: u32,
	kvHeads: u32,
	group: u32,
	window: u32,
	ring: u32,
	relExtent: u32,
	flags: u32,
	_pad0: u32,
	scale: f32,
	_pad1: u32,
}
@group(0) @binding(0) var<uniform> p: PrefillAttnParams;
@group(0) @binding(1) var<storage, read> Q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> KVData: array<u32>;
@group(0) @binding(3) var<storage, read> KVMeta: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> R: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> RelTable: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> Sinks: array<f32>;
@group(0) @binding(7) var<storage, read> Gate: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> Out: array<vec4<f32>>;

var<workgroup> smQ: array<${smElemType}, ${BQ * STR}>;
var<workgroup> smKV: array<${smElemType}, ${BK * STR}>;
var<workgroup> smS: array<f32, ${BQ * BK}>;${useSmR ? `\nvar<workgroup> smR: array<vec4<f32>, ${BQ * 4}>;` : ""}
var<workgroup> smM: array<f32, ${BQ}>;
var<workgroup> smL: array<f32, ${BQ}>;
var<workgroup> smCorr: array<f32, ${BQ}>;${useSubgroups ? "\nvar<workgroup> kv35_bad: atomic<u32>;\nvar<workgroup> kv35_flag: u32;" : ""}

${useF16 ? "" : `fn loadPackedF16x4(w: vec2<u32>) -> vec4<f32> {
	return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y));
}
`}fn decode3bit4(loByte: u32, hiNib: u32) -> vec4<f32> {
	let c0 = (loByte & 3u) | ((hiNib & 1u) << 2u);
	let c1 = ((loByte >> 2u) & 3u) | ((hiNib & 2u) << 1u);
	let c2 = ((loByte >> 4u) & 3u) | (hiNib & 4u);
	let c3 = ((loByte >> 6u) & 3u) | ((hiNib & 8u) >> 1u);
	return vec4<f32>(f32(c0), f32(c1), f32(c2), f32(c3));
}

fn signV(lane: u32) -> vec4<f32> {
	let wordIdx = lane >> 3u;
	let word = select(
		select(${KV35_SIGN_V_WORDS[2]}u, ${KV35_SIGN_V_WORDS[3]}u, wordIdx == 3u),
		select(${KV35_SIGN_V_WORDS[0]}u, ${KV35_SIGN_V_WORDS[1]}u, wordIdx == 1u),
		wordIdx < 2u,
	);
	let m = word >> ((lane & 7u) * 4u);
	return vec4<f32>(
		select(-1.0, 1.0, (m & 1u) != 0u),
		select(-1.0, 1.0, (m & 2u) != 0u),
		select(-1.0, 1.0, (m & 4u) != 0u),
		select(-1.0, 1.0, (m & 8u) != 0u),
	);
}

fn fwht4(v: vec4<f32>) -> vec4<f32> {
	let a0 = v.x + v.y;
	let a1 = v.x - v.y;
	let a2 = v.z + v.w;
	let a3 = v.z - v.w;
	return vec4<f32>(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
}

fn sigmoid4(x: vec4<f32>) -> vec4<f32> {
	let c = clamp(x, vec4<f32>(-40.0), vec4<f32>(40.0));
	return vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-c));
}

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${useSubgroups ? `,
	@builtin(subgroup_invocation_id) sg_lane: u32,
	@builtin(subgroup_size) sg_size: u32,
	@builtin(subgroup_id) sg_id: u32` : ""}) {
	let tid = lid.x;${useSubgroups ? `
	if (tid == 0u) { atomicStore(&kv35_bad, 0u); }
	workgroupBarrier();
	if (sg_size != 32u || sg_id * 32u + sg_lane != tid) { atomicStore(&kv35_bad, 1u); }
	workgroupBarrier();
	if (tid == 0u) { kv35_flag = atomicLoad(&kv35_bad); }
	workgroupBarrier();
	let kv35_mapped = workgroupUniformLoad(&kv35_flag) == 0u;` : ""}
	let tx = tid & 7u;
	let ty = tid >> 3u;
	let head = wg.x;
	let kvHead = head / p.group;
	let qBase = wg.y * BQ;
	let useSink = (p.flags & 1u) != 0u;
	let useGate = (p.flags & 2u) != 0u;
	let qScale = p.scale * LOG2E;

	for (var step = 0u; step < 8u; step++) {
		let idx = tid + step * 128u;
		let ql = idx >> 5u;
		let d4 = idx & 31u;
		let qIdx = qBase + ql;
		var qv = vec4<f32>(0.0);
		if (qIdx < p.qLen) {
			qv = Q[(qIdx * p.numHeads + head) * 32u + d4] * qScale;
		}
		smQ[ql * ${STR}u + d4] = ${packVec4("qv")};
	}${
		useSmR
			? `
	{
		let rQl = tid >> 2u;
		let rD4 = tid & 3u;
		let rQIdx = qBase + rQl;
		var rv = vec4<f32>(0.0);
		if (p.relExtent > 0u && rQIdx < p.qLen) {
			rv = R[(rQIdx * p.numHeads + head) * 4u + rD4] * LOG2E;
		}
		smR[tid] = rv;
	}`
			: ""
	}
	if (tid < BQ) {
		let qIdx = qBase + tid;
		let sink2 = select(-1e30, Sinks[min(qIdx, p.qLen - 1u) * p.numHeads + head] * LOG2E, useSink && qIdx < p.qLen);
		smM[tid] = sink2;
		smL[tid] = select(0.0, 1.0, useSink);
	}
	workgroupBarrier();

	var o0a = vec4<f32>(0.0); var o0b = vec4<f32>(0.0);
	var o1a = vec4<f32>(0.0); var o1b = vec4<f32>(0.0);
	var o2a = vec4<f32>(0.0); var o2b = vec4<f32>(0.0);
	var o3a = vec4<f32>(0.0); var o3b = vec4<f32>(0.0);

	let qb0 = (tx * 4u + 0u) * ${STR}u;
	let qb1 = (tx * 4u + 1u) * ${STR}u;
	let qb2 = (tx * 4u + 2u) * ${STR}u;
	let qb3 = (tx * 4u + 3u) * ${STR}u;
	let dA = ty * 2u;
	let dB = dA + 1u;

	let tileMinPos = p.offset + qBase;
	let tileMaxPos = p.offset + min(qBase + BQ - 1u, p.qLen - 1u);
	let keyStart = select(0u, select(0u, tileMinPos + 1u - p.window, tileMinPos + 1u > p.window), p.window > 0u);
	let keyEnd = tileMaxPos + 1u;

	for (var k0 = keyStart; k0 < keyEnd; k0 += BK) {
		let kEnd = min(k0 + BK, keyEnd);
		let kCount = kEnd - k0;

${loadTile(false)}
		workgroupBarrier();

		let tileNeedsBias = p.relExtent > 0u && !(kEnd <= tileMinPos && (tileMinPos - (kEnd - 1u)) >= p.relExtent);
		${p1ScoreInit}
${p1DotBody}
		workgroupBarrier();

		if (tid < BQ) {
			let qIdx = qBase + tid;
			let qPos = p.offset + qIdx;
			let sBase = (tid >> 2u) * BK * 4u + (tid & 3u);
			if (p.window > 0u || kEnd > tileMinPos) {
				// Some keys are outside some queries' view; keys past kCount are later than every query.
				for (var j = 0u; j < BK; j++) {
					let t = k0 + j;
					if (t > qPos || (p.window > 0u && qPos - t >= p.window)) { smS[sBase + j * 4u] = -2e30; }
				}
			}
			var rMax = -2e30;
			for (var j = 0u; j < BK; j++) { rMax = max(rMax, smS[sBase + j * 4u]); }
			let mOld = smM[tid];
			let mNew = max(mOld, rMax);
			let corr = exp2(mOld - mNew);
			var rSum = 0.0;
			for (var j = 0u; j < BK; j++) {
				let pv = exp2(smS[sBase + j * 4u] - mNew);
				smS[sBase + j * 4u] = pv;
				rSum += pv;
			}
			smM[tid] = mNew;
			smL[tid] = smL[tid] * corr + rSum;
			smCorr[tid] = corr;
		}
${loadTile(true)}
		workgroupBarrier();

		let ql0 = tx * 4u;
		let c0 = smCorr[ql0 + 0u]; let c1 = smCorr[ql0 + 1u];
		let c2 = smCorr[ql0 + 2u]; let c3 = smCorr[ql0 + 3u];
		o0a *= c0; o0b *= c0; o1a *= c1; o1b *= c1;
		o2a *= c2; o2b *= c2; o3a *= c3; o3b *= c3;
		let sb = ql0 * BK;
		for (var j = 0u; j < BK; j++) {
			let vb = j * ${STR}u;
			let vA = ${readSm("smKV[vb + dA]")};
			let vB = ${readSm("smKV[vb + dB]")};
			let pj = sb + j * 4u;
			let p0 = smS[pj]; let p1 = smS[pj + 1u]; let p2 = smS[pj + 2u]; let p3 = smS[pj + 3u];
			o0a = fma(vec4<f32>(p0), vA, o0a); o0b = fma(vec4<f32>(p0), vB, o0b);
			o1a = fma(vec4<f32>(p1), vA, o1a); o1b = fma(vec4<f32>(p1), vB, o1b);
			o2a = fma(vec4<f32>(p2), vA, o2a); o2b = fma(vec4<f32>(p2), vB, o2b);
			o3a = fma(vec4<f32>(p3), vA, o3a); o3b = fma(vec4<f32>(p3), vB, o3b);
		}
		workgroupBarrier();
	}

	// Single FP32 inverse FWHT_128 + signV + Gate epilogue, reusing smS (512 f32s = 4 queries x 128 dims) in-place.
	let mq = tid >> 5u;
	let lane = tid & 31u;
	let sOff = (mq * 32u + lane) * 4u;
	for (var g = 0u; g < 8u; g++) {
		if (tx == g) {
			for (var qm = 0u; qm < 4u; qm++) {
				let ql = g * 4u + qm;
				let lVal = smL[ql];
				let invL = select(0.0, 1.0 / lVal, lVal > 0.0);
				var rA = o0a; var rB = o0b;
				if (qm == 1u) { rA = o1a; rB = o1b; }
				else if (qm == 2u) { rA = o2a; rB = o2b; }
				else if (qm == 3u) { rA = o3a; rB = o3b; }
				rA *= invL; rB *= invL;
				let aOff = (qm * 32u + dA) * 4u;
				let bOff = (qm * 32u + dB) * 4u;
				smS[aOff] = rA.x; smS[aOff + 1u] = rA.y; smS[aOff + 2u] = rA.z; smS[aOff + 3u] = rA.w;
				smS[bOff] = rB.x; smS[bOff + 1u] = rB.y; smS[bOff + 2u] = rB.z; smS[bOff + 3u] = rB.w;
			}
		}
		workgroupBarrier();

		var res = vec4<f32>(smS[sOff], smS[sOff + 1u], smS[sOff + 2u], smS[sOff + 3u]);
${fwhtBody}
		res = res * signV(lane);
		let qIdx = qBase + g * 4u + mq;
		if (qIdx < p.qLen) {
			let rowOff = (qIdx * p.numHeads + head) * 32u;
			if (useGate) {
				res = res * sigmoid4(Gate[rowOff + lane]);
			}
			Out[rowOff + lane] = res;
		}
		workgroupBarrier();
	}
}`;
}

/** Compile the best supported BQ=32 KV35 FlashAttention-2 prefill pipeline for `device`. */
export function createInklingKv35PrefillFa2Pipelines(
	device: GPUDevice,
	opts: InklingKv35PrefillFa2Options = {},
): InklingKv35PrefillFa2Pipelines {
	const hasF16 = device.features.has("shader-f16");
	const maxSmem = device.limits.maxComputeWorkgroupStorageSize;
	let variant: PrefillAttentionFa2Variant;
	if (opts.variant !== undefined) {
		assertKv35Fa2Variant(opts.variant);
		if (opts.variant !== "packed_bk16" && !hasF16) {
			throw new Error(`PrefillAttentionFa2Variant "${opts.variant}" requires WebGPU shader-f16`);
		}
		const reqSmem = opts.variant === "f16_bk32" ? PREFILL_FA2_LARGE_MIN_SMEM : PREFILL_KV35_FA2_PORTABLE_MIN_SMEM;
		if (maxSmem < reqSmem) {
			throw new RangeError(
				`PrefillAttentionFa2Variant "${opts.variant}" requires maxComputeWorkgroupStorageSize >= ${reqSmem} (got ${maxSmem})`,
			);
		}
		variant = opts.variant;
	} else if (!opts.forcePortableFallback && hasF16 && maxSmem >= PREFILL_FA2_LARGE_MIN_SMEM) {
		variant = "f16_bk32";
	} else {
		if (maxSmem < PREFILL_KV35_FA2_PORTABLE_MIN_SMEM) {
			throw new RangeError(
				`PrefillAttentionFa2Variant "packed_bk16" requires maxComputeWorkgroupStorageSize >= ${PREFILL_KV35_FA2_PORTABLE_MIN_SMEM} (got ${maxSmem})`,
			);
		}
		variant = "packed_bk16";
	}

	const adapterInfo = (
		device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }
	).adapterInfo;
	const requestedSubgroups =
		opts.useSubgroups !== undefined
			? opts.useSubgroups
			: device.features.has("subgroups") &&
				adapterInfo?.subgroupMinSize === 32 &&
				adapterInfo?.subgroupMaxSize === 32;
	const minSmemForVariant = variant === "f16_bk32" ? PREFILL_FA2_LARGE_MIN_SMEM : PREFILL_KV35_FA2_PORTABLE_MIN_SMEM;
	const subgroupStorageFits = maxSmem >= minSmemForVariant + PREFILL_KV35_FA2_VOTE_SMEM;
	const useSubgroups = requestedSubgroups && device.features.has("subgroups") && fa2SubgroupIdPresent() && subgroupStorageFits;

	const label = `kv35_prefill_fa2_${variant}_${useSubgroups ? "sg32" : "wg"}`;
	const code = prefillAttentionKv35Fa2WGSL(variant, useSubgroups);
	const attention = device.createComputePipeline({
		label,
		layout: "auto",
		compute: {
			module: device.createShaderModule({ label, code }),
			entryPoint: "main",
		},
	});
	return { attention, variant, useSubgroups };
}
