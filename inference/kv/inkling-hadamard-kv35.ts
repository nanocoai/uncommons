// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Plug-In 3.5-Bit Walsh-Hadamard KV Cache & Decode Attention Adapter for Inkling 2 Mini
// =====================================================================================
// Compresses each (pos, kvHead) pair (K[128] + V[128] = 256 values) to EXACTLY 112 bytes
// (3.50 bits/value — 4.57x smaller than f16 [512 B], 2.43x smaller than Q8 [272 B],
// 1.29x smaller than Q4_G64 [144 B]):
//
//   - Orthogonal Sign-Randomized FWHT_128:
//       K_rot = (1/sqrt(128)) * H_128 * (s_k * K),   Q_rot = (1/sqrt(128)) * H_128 * (s_k * Q)
//       V_rot = (1/sqrt(128)) * H_128 * (s_v * V)
//     Because H_128 is orthogonal and symmetric (H^T H = I), dot(Q_rot, K_rot) == dot(Q, K)
//     with ZERO inverse transform inside the attention K-dot loop, and only ONE inverse FWHT_128
//     per query head in combine (O = s_v * FWHT_128(O_rot / L)) prior to the sigmoid output gate.
//     Spreading outlier channels across all 128 coordinates before 3-bit quantization cuts MSE
//     sharply on spiky attention keys/values compared to unrotated 3-bit quantization.
//
//   - Byte-Aligned Split lo2 + hi1 3-Bit Layout in PosBlock8 Head-Major Order:
//       headSlot(slotPos, h) = ((slotPos >> 3) * kvHeads + h) * 8 + (slotPos & 7)
//       KVData[headSlot * 24 + 0..7]   (32 B): K low 2-bit codes (1 byte = 4 dims/lane)
//       KVData[headSlot * 24 + 8..15]  (32 B): V low 2-bit codes (1 byte = 4 dims/lane)
//       KVData[headSlot * 24 + 16..23] (32 B): Interleaved K/V high 1-bit MSBs
//                                              (1 byte/lane: low nibble = 4 K MSBs, high = 4 V MSBs)
//       KVMeta[headSlot]               (16 B): vec4<u32> f16 (span, min) for K[0..63], K[64..127],
//                                              V[0..63], V[64..127] (shared 128 B cacheline / 8 slots).
//       Total = 96 B + 16 B = 112 B per (pos, kvHead) = 3.500 bits/value exact.
//
//   - Drop-in Adapter Interface:
//     Reuses landed PrepParams, AttnParams, InklingAttentionScratch, InklingPrepBindings, and
//     InklingAttentionBindings from inference/webgpu/inkling-attention.ts (<= 8 storage buffers
//     per shader stage; subgroup fast path + race-free uniform-barrier workgroup fallback).
//     Purely additive in inference/kv/ — ready to plug into Track A engines once settled.

import {
	CHUNK,
	D_REL,
	HEAD_DIM,
	type InklingAttentionBindings,
	type InklingPrepBindings,
	createInklingAttentionScratch,
	f16BitsToFloat,
	floatToF16Bits,
} from "../webgpu/inkling-attention.ts";

export type InklingAttentionScratch = ReturnType<typeof createInklingAttentionScratch>;

export const KV35_GROUP = 64;
export const KV35_GROUPS_PER_HEAD = HEAD_DIM / KV35_GROUP; // 2
export const KV35_POS_BLOCK = 8;
export const KV35_DATA_WORDS_PER_SLOT = 24; // 96 B (32 B K_lo2 + 32 B V_lo2 + 32 B KV_hi1)
export const KV35_META_WORDS_PER_SLOT = 4; // 16 B (vec4<u32> group-64 f16 span/min for K0,K1,V0,V1)
export const KV35_BYTES_PER_HEAD_SLOT = (KV35_DATA_WORDS_PER_SLOT + KV35_META_WORDS_PER_SLOT) * 4; // 112 B
export const KV35_BITS_PER_VALUE = (KV35_BYTES_PER_HEAD_SLOT * 8) / (2 * HEAD_DIM); // 3.5
export const KV35_SHRINK_VS_F16 = (2 * HEAD_DIM * 2) / KV35_BYTES_PER_HEAD_SLOT; // 512 / 112 = 4.5714...
export const KV35_INV_SQRT_128 = 1 / Math.sqrt(HEAD_DIM); // 0.08838834764831845

/**
 * Deterministic balanced 128-bit Rademacher sign masks (4 x u32 each) for K/Q and V.
 * Bit (d & 31) of word (d >>> 5) selects +1 (1) or -1 (0) for dimension d in [0..127].
 */
export const KV35_SIGN_K_WORDS: readonly [number, number, number, number] = [
	0x96a5c369,
	0x3c5a6996,
	0xa5695ac3,
	0x693cc3a5,
];
export const KV35_SIGN_V_WORDS: readonly [number, number, number, number] = [
	0x5ac3963c,
	0xc369a55a,
	0x3c9669a5,
	0xa55a3c96,
];

const defaultSubgroups = (group: number) => (group <= 3 ? 8 : group <= 4 ? 4 : 2);
const range = (n: number) => Array.from({ length: n }, (_, i) => i);

/** Position capacity rounded up to PosBlock8 granularity. */
export function kvPaddedPositionsKv35(positions: number): number {
	if (!Number.isInteger(positions) || positions < 1) {
		throw new RangeError("positions must be an integer >= 1");
	}
	return Math.ceil(positions / KV35_POS_BLOCK) * KV35_POS_BLOCK;
}

/** Map (slotPos, kvHead) -> PosBlock8 headSlot index matching WGSL shaders. */
export function kvHeadSlotKv35(slotPos: number, kvHead: number, kvHeads: number): number {
	return ((slotPos >>> 3) * kvHeads + kvHead) * 8 + (slotPos & 7);
}

/** Packed 3-bit K+V payload u32 words (24 u32 / 96 B per padded (pos, kvHead)). */
export function kvCombinedWordsKv35(positions: number, kvHeads: number): number {
	if (!Number.isInteger(kvHeads) || kvHeads < 1) {
		throw new RangeError("kvHeads must be an integer >= 1");
	}
	return kvPaddedPositionsKv35(positions) * kvHeads * KV35_DATA_WORDS_PER_SLOT;
}

/** Packed group-64 K+V metadata u32 words (4 u32 / 16 B per padded (pos, kvHead)). */
export function kvCombinedMetaWordsKv35(positions: number, kvHeads: number): number {
	if (!Number.isInteger(kvHeads) || kvHeads < 1) {
		throw new RangeError("kvHeads must be an integer >= 1");
	}
	return kvPaddedPositionsKv35(positions) * kvHeads * KV35_META_WORDS_PER_SLOT;
}

/** Total KV bytes per visit for KV35_H128 (112 B per padded (pos, kvHead)). */
export function kvBytesKv35(positions: number, kvHeads: number): number {
	return kvCombinedWordsKv35(positions, kvHeads) * 4 + kvCombinedMetaWordsKv35(positions, kvHeads) * 4;
}

/** Exact memory accounting across global + sliding visits compared to f16 and Q4_G64. */
export function inklingKv35MemoryStats(opts: {
	globalVisits?: number;
	slidingVisits?: number;
	kvHeads?: number;
	maxGlobalPositions: number;
	slidingWindowSize?: number;
}): {
	kv35Bytes: number;
	f16Bytes: number;
	q4Bytes: number;
	shrinkVsF16: number;
	savedVsF16Bytes: number;
} {
	const globalVisits = opts.globalVisits ?? 8; // Inkling 2 Mini: layers 5, 11, 17, 23 visited 1+3+3+1 = 8 times
	const slidingVisits = opts.slidingVisits ?? 40;
	const kvHeads = opts.kvHeads ?? 8;
	const slidingWindow = opts.slidingWindowSize ?? 1024;
	if (!Number.isInteger(globalVisits) || globalVisits < 0) throw new RangeError("Invalid globalVisits");
	if (!Number.isInteger(slidingVisits) || slidingVisits < 0) throw new RangeError("Invalid slidingVisits");
	if (!Number.isInteger(kvHeads) || kvHeads < 1) throw new RangeError("Invalid kvHeads");

	const gKv35 = globalVisits > 0 ? globalVisits * kvBytesKv35(opts.maxGlobalPositions, kvHeads) : 0;
	const sKv35 = slidingVisits > 0 ? slidingVisits * kvBytesKv35(slidingWindow, kvHeads) : 0;
	const kv35Bytes = gKv35 + sKv35;

	const f16PerSlot = 2 * HEAD_DIM * 2; // 512 B
	const q4PerSlot = 144;
	const gSlots = globalVisits > 0 ? globalVisits * opts.maxGlobalPositions * kvHeads : 0;
	const sSlots = slidingVisits > 0 ? slidingVisits * slidingWindow * kvHeads : 0;
	const f16Bytes = (gSlots + sSlots) * f16PerSlot;
	const q4Bytes =
		((globalVisits > 0 ? globalVisits * kvPaddedPositionsKv35(opts.maxGlobalPositions) : 0) +
			(slidingVisits > 0 ? slidingVisits * kvPaddedPositionsKv35(slidingWindow) : 0)) *
		kvHeads *
		q4PerSlot;
	return {
		kv35Bytes,
		f16Bytes,
		q4Bytes,
		shrinkVsF16: kv35Bytes > 0 ? f16Bytes / kv35Bytes : 0,
		savedVsF16Bytes: f16Bytes - kv35Bytes,
	};
}

// ------------------------------------------------------------------ Shared WGSL Building Blocks

const SIGN_HELPERS_WGSL = /* wgsl */ `
const INV_SQRT_128: f32 = 0.08838834764831845;
const INV7: f32 = 0.14285714285714285;

fn signMask4(lane: u32, w0: u32, w1: u32, w2: u32, w3: u32) -> vec4<f32> {
	let wordIdx = lane >> 3u;
	let word = select(select(w2, w3, wordIdx == 3u), select(w0, w1, wordIdx == 1u), wordIdx < 2u);
	let m = word >> ((lane & 7u) * 4u);
	return vec4<f32>(
		select(-1.0, 1.0, (m & 1u) != 0u),
		select(-1.0, 1.0, (m & 2u) != 0u),
		select(-1.0, 1.0, (m & 4u) != 0u),
		select(-1.0, 1.0, (m & 8u) != 0u),
	);
}

fn signK(lane: u32) -> vec4<f32> {
	return signMask4(lane, ${KV35_SIGN_K_WORDS[0]}u, ${KV35_SIGN_K_WORDS[1]}u, ${KV35_SIGN_K_WORDS[2]}u, ${KV35_SIGN_K_WORDS[3]}u);
}

fn signV(lane: u32) -> vec4<f32> {
	return signMask4(lane, ${KV35_SIGN_V_WORDS[0]}u, ${KV35_SIGN_V_WORDS[1]}u, ${KV35_SIGN_V_WORDS[2]}u, ${KV35_SIGN_V_WORDS[3]}u);
}

fn fwht4(v: vec4<f32>) -> vec4<f32> {
	let a0 = v.x + v.y;
	let a1 = v.x - v.y;
	let a2 = v.z + v.w;
	let a3 = v.z - v.w;
	return vec4<f32>(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
}`;

const KV35_SUBGROUP_HEADER = "enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n";
const KV35_MAPPED_SUBGROUP_HEADER = KV35_SUBGROUP_HEADER + "requires subgroup_id;\n";
const KV35_SUBGROUP_BUILTINS = `,
	@builtin(subgroup_invocation_id) sg_lane: u32,
	@builtin(subgroup_size) sg_size: u32,
	@builtin(subgroup_id) sg_id: u32`;
const KV35_MAP_STATE = `var<workgroup> kv35_bad: atomic<u32>;
var<workgroup> kv35_bad_uniform: u32;`;
// Workgroup atomics start at zero. Publish once through a uniform load so fallback barriers are legal.
const KV35_MAP_VOTE = `	if (sg_size != 32u || sg_id * sg_size + sg_lane != lane + lid.y * 32u) { atomicStore(&kv35_bad, 1u); }
	workgroupBarrier();
	if (lane == 0u && lid.y == 0u) { kv35_bad_uniform = atomicLoad(&kv35_bad); }
	let kv35_mapped = workgroupUniformLoad(&kv35_bad_uniform) == 0u;
`;

/** Subgroup shuffles follow subgroup lanes. KV35 stores values by local lane. */
export function kv35SubgroupsSupported(device: GPUDevice): boolean {
	return device.features.has("subgroups") &&
		(globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("subgroup_id") ?? false);
}

function emitFwht128(varName: string, useSubgroups: boolean, guardSubgroupLayout = true): string {
	const subgroupBody = `		${varName} = fwht4(${varName});
		for (var bit = 1u; bit < 32u; bit <<= 1u) {
			let peer = subgroupShuffleXor(${varName}, bit);
			${varName} = select(${varName} + peer, peer - ${varName}, (lane & bit) != 0u);
		}
		${varName} *= INV_SQRT_128;`;
	// Unroll the 5 butterfly stages explicitly: a runtime loop with back-edge workgroupBarrier()
	// over wgFwht triggers an intermittent 2-4 float race on Apple Silicon Metal-3 (@workgroup_size(32)).
	const workgroupStages = [1, 2, 4, 8, 16]
		.map(
			(bit) => `		{
			wgFwht[lane] = ${varName};
			workgroupBarrier();
			let peer = wgFwht[lane ^ ${bit}u];
			workgroupBarrier();
			${varName} = select(${varName} + peer, peer - ${varName}, (lane & ${bit}u) != 0u);
		}`,
		)
		.join("\n");
	const workgroupBody = `		${varName} = fwht4(${varName});
${workgroupStages}
		${varName} *= INV_SQRT_128;`;
	if (!useSubgroups) return workgroupBody;
	if (!guardSubgroupLayout) return subgroupBody;
	const nest = (body: string) => body.split("\n").map((line) => (line.length ? `\t${line}` : line)).join("\n");
	return `		if (kv35_mapped) {
${nest(subgroupBody)}
		} else {
${nest(workgroupBody)}
		}`;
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

// ------------------------------------------------------------------ 1. Prep + FWHT_128 + 3.5-Bit Pack

/**
 * Race-free fused pre-attention prep + orthogonal FWHT_128 rotation + PosBlock8 3.5-bit KV write.
 * Dispatch: (2 * numHeads + kvHeads, 1, 1) with @workgroup_size(32, 1, 1).
 *   - row < H:           Q head -> L2-clip + tau + signK + FWHT_128 -> qOut (rotated Q_rot)
 *   - H <= row < H + KV: KV head -> K L2-clip + signK + FWHT_128 + 3-bit pack,
 *                                   V RMSNorm + signV + FWHT_128 + 3-bit pack -> KVData & KVMeta
 *   - H + KV <= row:     R head -> L2-clip + tau -> rOut
 *
 * Bindings (6 storage buffers, identical slots to InklingPrepBindings):
 *   0 params, 1 inAct, 2 scales, 3 qOut, 4 rOut, 5 KVData (u32), 6 KVMeta (u32)
 */
export function inklingAttnPrepKv35WGSL(useSubgroups = true): string {
	const sgHeader = useSubgroups ? KV35_MAPPED_SUBGROUP_HEADER : "";
	const prepWgDecl = `var<workgroup> wgSum: array<f32, 32>;
var<workgroup> wgMin: array<f32, 32>;
var<workgroup> wgMax: array<f32, 32>;
var<workgroup> wgFwht: array<vec4<f32>, 32>;
var<workgroup> wgPackK: array<u32, 32>;
var<workgroup> wgPackV: array<u32, 32>;
var<workgroup> wgPackH: array<u32, 32>;`;
	const wgDecl = useSubgroups ? `${prepWgDecl}\n${KV35_MAP_STATE}` : prepWgDecl;

	const reduceSum = (varName: string, initVal: string) => {
		const workgroupSum = `wgSum[lane] = ${initVal};
		workgroupBarrier();
		if (lane < 16u) { wgSum[lane] += wgSum[lane + 16u]; } workgroupBarrier();
		if (lane < 8u) { wgSum[lane] += wgSum[lane + 8u]; } workgroupBarrier();
		if (lane < 4u) { wgSum[lane] += wgSum[lane + 4u]; } workgroupBarrier();
		if (lane < 2u) { wgSum[lane] += wgSum[lane + 2u]; } workgroupBarrier();
		if (lane == 0u) { wgSum[0] += wgSum[1]; } workgroupBarrier();
		let ${varName} = wgSum[0];
		workgroupBarrier();`;
		if (!useSubgroups) return workgroupSum;
		return `var ${varName} = 0.0;
		if (kv35_mapped) {
			${varName} = subgroupAdd(${initVal});
		} else {
			wgSum[lane] = ${initVal};
			workgroupBarrier();
			if (lane < 16u) { wgSum[lane] += wgSum[lane + 16u]; } workgroupBarrier();
			if (lane < 8u) { wgSum[lane] += wgSum[lane + 8u]; } workgroupBarrier();
			if (lane < 4u) { wgSum[lane] += wgSum[lane + 4u]; } workgroupBarrier();
			if (lane < 2u) { wgSum[lane] += wgSum[lane + 2u]; } workgroupBarrier();
			if (lane == 0u) { wgSum[0] += wgSum[1]; } workgroupBarrier();
			${varName} = wgSum[0];
			workgroupBarrier();
		}`;
	};

	const quantizeHalfBlock3Bit = (prefix: string, vecExpr: string) => {
		const workgroupQuant = `wgMin[lane] = min(min(${vecExpr}.x, ${vecExpr}.y), min(${vecExpr}.z, ${vecExpr}.w));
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
		workgroupBarrier();
		let ${prefix}Meta = pack2x16float(vec2<f32>(${prefix}Span, ${prefix}Min));
		let ${prefix}Sb = unpack2x16float(${prefix}Meta);
		let ${prefix}InvSpan = select(0.0, 1.0 / ${prefix}Sb.x, ${prefix}Sb.x > 0.0);
		let ${prefix}Norm = clamp((${vecExpr} - vec4<f32>(${prefix}Sb.y)) * ${prefix}InvSpan, vec4<f32>(0.0), vec4<f32>(1.0));
		let ${prefix}Q = vec4<u32>(floor(${prefix}Norm * 7.0 + 0.5));`;
		if (!useSubgroups) return workgroupQuant;
		return `var ${prefix}Min = 0.0;
		var ${prefix}Max = 0.0;
		if (kv35_mapped) {
			${prefix}Min = min(min(${vecExpr}.x, ${vecExpr}.y), min(${vecExpr}.z, ${vecExpr}.w));
			${prefix}Max = max(max(${vecExpr}.x, ${vecExpr}.y), max(${vecExpr}.z, ${vecExpr}.w));
			${prefix}Min = min(${prefix}Min, subgroupShuffleXor(${prefix}Min, 8u));
			${prefix}Max = max(${prefix}Max, subgroupShuffleXor(${prefix}Max, 8u));
			${prefix}Min = min(${prefix}Min, subgroupShuffleXor(${prefix}Min, 4u));
			${prefix}Max = max(${prefix}Max, subgroupShuffleXor(${prefix}Max, 4u));
			${prefix}Min = min(${prefix}Min, subgroupShuffleXor(${prefix}Min, 2u));
			${prefix}Max = max(${prefix}Max, subgroupShuffleXor(${prefix}Max, 2u));
			${prefix}Min = min(${prefix}Min, subgroupShuffleXor(${prefix}Min, 1u));
			${prefix}Max = max(${prefix}Max, subgroupShuffleXor(${prefix}Max, 1u));
		} else {
			wgMin[lane] = min(min(${vecExpr}.x, ${vecExpr}.y), min(${vecExpr}.z, ${vecExpr}.w));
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
			${prefix}Min = wgMin[gBase];
			${prefix}Max = wgMax[gBase];
			workgroupBarrier();
		}
		let ${prefix}Span = ${prefix}Max - ${prefix}Min;
		let ${prefix}Meta = pack2x16float(vec2<f32>(${prefix}Span, ${prefix}Min));
		let ${prefix}Sb = unpack2x16float(${prefix}Meta);
		let ${prefix}InvSpan = select(0.0, 1.0 / ${prefix}Sb.x, ${prefix}Sb.x > 0.0);
		let ${prefix}Norm = clamp((${vecExpr} - vec4<f32>(${prefix}Sb.y)) * ${prefix}InvSpan, vec4<f32>(0.0), vec4<f32>(1.0));
		let ${prefix}Q = vec4<u32>(floor(${prefix}Norm * 7.0 + 0.5));`;
	};

	const packSubgroup = `let kLo1 = subgroupShuffleXor(kLoByte, 1u);
		let kLo2 = subgroupShuffleXor(kLoByte, 2u);
		let kLo3 = subgroupShuffleXor(kLoByte, 3u);
		let vLo1 = subgroupShuffleXor(vLoByte, 1u);
		let vLo2 = subgroupShuffleXor(vLoByte, 2u);
		let vLo3 = subgroupShuffleXor(vLoByte, 3u);
		let h1 = subgroupShuffleXor(hiByte, 1u);
		let h2 = subgroupShuffleXor(hiByte, 2u);
		let h3 = subgroupShuffleXor(hiByte, 3u);
		if ((lane & 3u) == 0u) {
			let w = lane >> 2u;
			KVData[headSlot * ${KV35_DATA_WORDS_PER_SLOT}u + w] = kLoByte | (kLo1 << 8u) | (kLo2 << 16u) | (kLo3 << 24u);
			KVData[headSlot * ${KV35_DATA_WORDS_PER_SLOT}u + 8u + w] = vLoByte | (vLo1 << 8u) | (vLo2 << 16u) | (vLo3 << 24u);
			KVData[headSlot * ${KV35_DATA_WORDS_PER_SLOT}u + 16u + w] = hiByte | (h1 << 8u) | (h2 << 16u) | (h3 << 24u);
		}`;
	const packWorkgroup = `wgPackK[lane] = kLoByte;
		wgPackV[lane] = vLoByte;
		wgPackH[lane] = hiByte;
		workgroupBarrier();
		if ((lane & 3u) == 0u) {
			let w = lane >> 2u;
			KVData[headSlot * ${KV35_DATA_WORDS_PER_SLOT}u + w] =
				wgPackK[lane] | (wgPackK[lane + 1u] << 8u) | (wgPackK[lane + 2u] << 16u) | (wgPackK[lane + 3u] << 24u);
			KVData[headSlot * ${KV35_DATA_WORDS_PER_SLOT}u + 8u + w] =
				wgPackV[lane] | (wgPackV[lane + 1u] << 8u) | (wgPackV[lane + 2u] << 16u) | (wgPackV[lane + 3u] << 24u);
			KVData[headSlot * ${KV35_DATA_WORDS_PER_SLOT}u + 16u + w] =
				wgPackH[lane] | (wgPackH[lane + 1u] << 8u) | (wgPackH[lane + 2u] << 16u) | (wgPackH[lane + 3u] << 24u);
		}`;
	const packWords = !useSubgroups ? packWorkgroup : `if (kv35_mapped) {
			${packSubgroup.replaceAll("\n", "\n\t")}
		} else {
			${packWorkgroup.replaceAll("\n", "\n\t")}
		}`;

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
${SIGN_HELPERS_WGSL}

@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${useSubgroups ? KV35_SUBGROUP_BUILTINS : ""}) {
	let lane = lid.x;
${useSubgroups ? KV35_MAP_VOTE : ""}	let row = wg.x;
	let H = p.numHeads;
	let KV = p.kvHeads;
	var slotPos = p.position;
	if (p.ring > 0u) { slotPos = p.position % p.ring; }

	if (row < H) {
		let idx = row * 32u + lane;
		let xv = inAct[idx] * scales[idx];
		${reduceSum("ss", "dot(xv, xv)")}
		let f = min(p.qkClip / (sqrt(ss) + 1e-6), 1.0);
		var qRot = ((xv * f) * p.tau) * signK(lane);
${emitFwht128("qRot", useSubgroups)}
		qOut[idx] = qRot;
		return;
	}
	if (row < H + KV) {
		let h = row - H;
		let grp = lane >> 4u;
		let gBase = grp * 16u;

		let xk = inAct[(H + h) * 32u + lane];
		${reduceSum("ssK", "dot(xk, xk)")}
		let fK = min(p.qkClip / (sqrt(ssK) + 1e-6), 1.0);
		var rotK = (xk * fK) * signK(lane);
${emitFwht128("rotK", useSubgroups)}
		${quantizeHalfBlock3Bit("k", "rotK")}

		let xv = inAct[(H + KV + h) * 32u + lane];
		${reduceSum("ssV", "dot(xv, xv)")}
		let invRms = inverseSqrt(ssV / 128.0 + p.rmsEps);
		var rotV = (xv * invRms) * signV(lane);
${emitFwht128("rotV", useSubgroups)}
		${quantizeHalfBlock3Bit("v", "rotV")}

		let kLoByte = (kQ.x & 3u) | ((kQ.y & 3u) << 2u) | ((kQ.z & 3u) << 4u) | ((kQ.w & 3u) << 6u);
		let vLoByte = (vQ.x & 3u) | ((vQ.y & 3u) << 2u) | ((vQ.z & 3u) << 4u) | ((vQ.w & 3u) << 6u);
		let kHiNib = ((kQ.x >> 2u) & 1u) | (((kQ.y >> 2u) & 1u) << 1u) | (((kQ.z >> 2u) & 1u) << 2u) | (((kQ.w >> 2u) & 1u) << 3u);
		let vHiNib = ((vQ.x >> 2u) & 1u) | (((vQ.y >> 2u) & 1u) << 1u) | (((vQ.z >> 2u) & 1u) << 2u) | (((vQ.w >> 2u) & 1u) << 3u);
		let hiByte = kHiNib | (vHiNib << 4u);

		let headSlot = ((slotPos >> 3u) * p.kvHeads + h) * 8u + (slotPos & 7u);
		${packWords}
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

// ------------------------------------------------------------------ 2. Split-K Decode Partial (Zero Inverse Hadamard in Loop!)

/**
 * Split-K Inkling decode attention partial over PosBlock8 3.5-bit Hadamard KV.
 * Operates directly in the rotated domain (dot(Q_rot, K_rot) == dot(Q, K), accumulates O_rot).
 * Dispatch: (kvHeads, chunks, 1) with @workgroup_size(32, SUBGROUPS, 1).
 * Bindings (8 storage buffers, identical to InklingAttentionBindings):
 *   0 params, 1 Q_rot, 2 KVData, 3 KVMeta, 4 Pm, 5 Pl, 6 Po_rot, 7 R, 8 RelTable
 */
export function inklingAttentionPartialKv35WGSL(
	group: number,
	subgroups?: number,
	useSubgroups = true,
): string {
	if (!Number.isInteger(group) || group < 1 || group > 8) {
		throw new RangeError("group must be 1..8 query heads per KV head");
	}
	const SUBGROUPS = subgroups ?? defaultSubgroups(group);
	if (!Number.isInteger(SUBGROUPS) || SUBGROUPS < 1 || SUBGROUPS > 8) {
		throw new RangeError("subgroups must be 1..8");
	}
	const G = range(group);
	const sgHeader = useSubgroups ? KV35_MAPPED_SUBGROUP_HEADER : "";
	const wgDotDecl = useSubgroups ? KV35_MAP_STATE : `var<workgroup> wgDot: array<f32, ${SUBGROUPS * 32}>;`;
	const dotSum = (name: string, expr: string) => {
		// The partial outputs overwrite wo only after all slot reductions have finished.
		const dotSlot = (index: string) => useSubgroups ? `wo[${index}].x` : `wgDot[${index}]`;
		const workgroupDot = `${dotSlot("sgBase + lane")} = ${expr};
				workgroupBarrier();
				if (lane < 16u) { ${dotSlot("sgBase + lane")} += ${dotSlot("sgBase + lane + 16u")}; } workgroupBarrier();
				if (lane < 8u) { ${dotSlot("sgBase + lane")} += ${dotSlot("sgBase + lane + 8u")}; } workgroupBarrier();
				if (lane < 4u) { ${dotSlot("sgBase + lane")} += ${dotSlot("sgBase + lane + 4u")}; } workgroupBarrier();
				if (lane < 2u) { ${dotSlot("sgBase + lane")} += ${dotSlot("sgBase + lane + 2u")}; } workgroupBarrier();
				if (lane == 0u) { ${dotSlot("sgBase")} += ${dotSlot("sgBase + 1u")}; } workgroupBarrier();
				${useSubgroups ? "" : "let "}${name} = ${dotSlot("sgBase")};
				workgroupBarrier();`;
		if (!useSubgroups) return workgroupDot;
		return `var ${name} = 0.0;
				if (kv35_mapped) {
					${name} = subgroupAdd(${expr});
				} else {
					${workgroupDot.replaceAll("\n", "\n\t")}
				}`;
	};

	const slotStep = (withBias: boolean) => {
		const loadKv = `let sp = select(t, t % p.ring, p.ring > 0u);
			let hs = ((sp >> 3u) * p.kvHeads + h) * 8u + (sp & 7u);
			let kvMeta = KVMeta[hs];
			let kSb = unpack2x16float(select(kvMeta.x, kvMeta.y, grp1));
			let vSb = unpack2x16float(select(kvMeta.z, kvMeta.w, grp1));
			let baseW = hs * ${KV35_DATA_WORDS_PER_SLOT}u + wordInQuad;
			let kLoB = (KVData[baseW] >> byteShift) & 0xffu;
			let vLoB = (KVData[baseW + 8u] >> byteShift) & 0xffu;
			let hiB = (KVData[baseW + 16u] >> byteShift) & 0xffu;
			let k = fma(decode3bit4(kLoB, hiB & 15u), vec4<f32>(kSb.x * INV7), vec4<f32>(kSb.y));
			let v = fma(decode3bit4(vLoB, hiB >> 4u), vec4<f32>(vSb.x * INV7), vec4<f32>(vSb.y));`;

		const biasDecls = withBias
			? `let dist = qPos - t;
			let inBias = dist < p.relExtent;
			let rb = select(0.0, RelTable[dist * ${D_REL}u + lane], inBias && lane < ${D_REL}u);`
			: "";

		const updateGroups = G.map((g) =>
			withBias
				? `			{
				${dotSum("s", `dot(q${g}, k) + rq${g} * rb`)}
				if (valid) {
					let mn = max(m${g}, s);
					let corr = exp2(m${g} - mn);
					let w = exp2(s - mn);
					l${g} = l${g} * corr + w;
					o${g} = o${g} * corr + w * v;
					m${g} = mn;
				}
			}`
				: `			{
				${dotSum("s", `dot(q${g}, k)`)}
				if (valid) {
					let mn = max(m${g}, s);
					let corr = exp2(m${g} - mn);
					let w = exp2(s - mn);
					l${g} = l${g} * corr + w;
					o${g} = o${g} * corr + w * v;
					m${g} = mn;
				}
			}`,
		).join("\n");

		// One loop on every lane map, so a fallback barrier is reached by the whole workgroup.
		return `		for (var tb = t0; tb < t1; tb += ${SUBGROUPS}u) {
			let tRaw = tb + sg;
			let valid = tRaw < t1;
			let t = min(tRaw, t1 - 1u);
			${loadKv}
			${biasDecls}
${updateGroups}
		}`;
	};

	return /* wgsl */ `${sgHeader}const LOG2E: f32 = 1.4426950408889634;
const INV7: f32 = 0.14285714285714285;
${ATTN_PARAMS_WGSL}
@group(0) @binding(1) var<storage, read> Q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> KVData: array<u32>;
@group(0) @binding(3) var<storage, read> KVMeta: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> Pm: array<f32>;
@group(0) @binding(5) var<storage, read_write> Pl: array<f32>;
@group(0) @binding(6) var<storage, read_write> Po: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> R: array<f32>;
@group(0) @binding(8) var<storage, read> RelTable: array<f32>;

var<workgroup> wm: array<f32, ${group * SUBGROUPS}>;
var<workgroup> wl: array<f32, ${group * SUBGROUPS}>;
var<workgroup> wo: array<vec4<f32>, ${group * SUBGROUPS * 32}>;
${wgDotDecl}

fn decode3bit4(loByte: u32, hiNib: u32) -> vec4<f32> {
	let c0 = (loByte & 3u) | ((hiNib & 1u) << 2u);
	let c1 = ((loByte >> 2u) & 3u) | ((hiNib & 2u) << 1u);
	let c2 = ((loByte >> 4u) & 3u) | (hiNib & 4u);
	let c3 = ((loByte >> 6u) & 3u) | ((hiNib & 8u) >> 1u);
	return vec4<f32>(f32(c0), f32(c1), f32(c2), f32(c3));
}

@compute @workgroup_size(32, ${SUBGROUPS}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${useSubgroups ? KV35_SUBGROUP_BUILTINS : ""}) {
	let lane = lid.x;
${useSubgroups ? KV35_MAP_VOTE : ""}	let sg = lid.y;
	let sgBase = sg * 32u;
	let h = wg.x;
	let c = wg.y;
	let grp1 = lane >= 16u;
	let wordInQuad = lane >> 2u;
	let byteShift = (lane & 3u) * 8u;
	let qPos = p.seqLen - 1u;
	let qScale2 = p.scale * LOG2E;
${G.map(
	(g) => `	let q${g} = Q[(h * ${group}u + ${g}u) * 32u + lane] * qScale2;
	var m${g} = -1e30; var l${g} = 0.0; var o${g} = vec4<f32>(0.0);`,
).join("\n")}
	let t0 = p.start + c * p.chunkSize;
	let t1 = min(t0 + p.chunkSize, p.seqLen);
	let chunkHasBias = p.relExtent > 0u && t0 < t1 && (qPos - (t1 - 1u)) < p.relExtent;
	if (!chunkHasBias) {
${slotStep(false)}
	} else {
${G.map(
	(g) => `		let rq${g} = select(0.0, R[(h * ${group}u + ${g}u) * ${D_REL}u + lane] * LOG2E, lane < ${D_REL}u);`,
).join("\n")}
${slotStep(true)}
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

// ------------------------------------------------------------------ 3. Combine + Single Inverse FWHT_128 + Gate

/**
 * Split-K combine + attention sink + ONE inverse FWHT_128 & signV unflip per query head + sigmoid gate.
 * Bindings (6 storage buffers, identical to INKLING_ATTENTION_COMBINE_WGSL):
 *   0 params, 4 Pm, 5 Pl, 6 Po_rot, 7 Out [H*128], 8 Sinks [H], 9 Gate [H*128].
 */
export function inklingAttentionCombineKv35WGSL(useSubgroups = true, guardSubgroupLayout = true): string {
	const useLayoutVote = useSubgroups && guardSubgroupLayout;
	const sgHeader = useLayoutVote ? KV35_MAPPED_SUBGROUP_HEADER : useSubgroups ? KV35_SUBGROUP_HEADER : "";
	const wgFwhtDecl = "var<workgroup> wgFwht: array<vec4<f32>, 32>;";
	const wgDecl = useLayoutVote ? `${wgFwhtDecl}\n${KV35_MAP_STATE}` : useSubgroups ? "" : wgFwhtDecl;
	return /* wgsl */ `${sgHeader}const LOG2E: f32 = 1.4426950408889634;
${ATTN_PARAMS_WGSL}
@group(0) @binding(4) var<storage, read> Pm: array<f32>;
@group(0) @binding(5) var<storage, read> Pl: array<f32>;
@group(0) @binding(6) var<storage, read> Po: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> Out: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> Sinks: array<f32>;
@group(0) @binding(9) var<storage, read> Gate: array<vec4<f32>>;
${wgDecl}
${SIGN_HELPERS_WGSL}

fn sigmoid4(x: vec4<f32>) -> vec4<f32> {
	let c = clamp(x, vec4<f32>(-40.0), vec4<f32>(40.0));
	return vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-c));
}

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${useLayoutVote ? KV35_SUBGROUP_BUILTINS : ""}) {
	let lane = lid.x;
${useLayoutVote ? KV35_MAP_VOTE : ""}	let head = wg.x;
	let base = head * p.chunks;
	let useSink = (p.flags & 1u) != 0u;
	let useGate = (p.flags & 2u) != 0u;
	let sink2 = Sinks[head] * LOG2E;

	var M = select(-1e30, sink2, useSink);
	for (var c = 0u; c < p.chunks; c++) {
		M = max(M, Pm[base + c]);
	}
	var L = select(0.0, exp2(sink2 - M), useSink);
	var O = vec4<f32>(0.0);
	for (var c = 0u; c < p.chunks; c++) {
		let w = exp2(Pm[base + c] - M);
		L += w * Pl[base + c];
		O += w * Po[(base + c) * 32u + lane];
	}
	var res = O / L;
${emitFwht128("res", useSubgroups, guardSubgroupLayout)}
	res = res * signV(lane);
	if (useGate) {
		res = res * sigmoid4(Gate[head * 32u + lane]);
	}
	Out[head * 32u + lane] = res;
}`;
}

// ------------------------------------------------------------------ 4. Pipelines & Clean Plug-In Adapter Interface

export interface InklingKv35Pipelines {
	group: number;
	kvFormat: "kv35_hadamard";
	useSubgroups: boolean;
	prep: GPUComputePipeline;
	partial: GPUComputePipeline;
	combine: GPUComputePipeline;
}

export function createInklingKv35Pipelines(
	device: GPUDevice,
	group: number,
	subgroups?: number,
	useSubgroups = true,
): InklingKv35Pipelines {
	if (!Number.isInteger(group) || group < 1 || group > 8) {
		throw new RangeError("group must be 1..8 query heads per KV head");
	}
	const subgroupsOn = useSubgroups && kv35SubgroupsSupported(device);
	const make = (label: string, code: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
		});
	return {
		group,
		kvFormat: "kv35_hadamard",
		useSubgroups: subgroupsOn,
		prep: make("kv35_hadamard_prep", inklingAttnPrepKv35WGSL(subgroupsOn)),
		partial: make("kv35_hadamard_partial", inklingAttentionPartialKv35WGSL(group, subgroups, subgroupsOn)),
		combine: make("kv35_hadamard_combine", inklingAttentionCombineKv35WGSL(subgroupsOn)),
	};
}

export function inklingPrepKv35Call(
	device: GPUDevice,
	pipes: InklingKv35Pipelines,
	b: InklingPrepBindings,
	numHeads: number,
	kvHeads: number,
) {
	if (!Number.isInteger(numHeads) || numHeads < 1) throw new RangeError("numHeads must be >= 1");
	if (!Number.isInteger(kvHeads) || kvHeads < 1) throw new RangeError("kvHeads must be >= 1");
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

export function inklingAttentionKv35Call(
	device: GPUDevice,
	pipes: InklingKv35Pipelines,
	b: InklingAttentionBindings,
	kvHeads: number,
	chunks: number,
) {
	if (!Number.isInteger(chunks) || chunks < 1) throw new RangeError("chunks must be >= 1");
	const encode = inklingAttentionKv35Encoder(device, pipes, b, kvHeads);
	return (pass: GPUComputePassEncoder) => encode(pass, chunks);
}

/**
 * Same dispatches as `inklingAttentionKv35Call`, but the chunk count is given per call, so one encoder (and its two
 * bind groups) can be kept for a visit and reused for every token instead of creating bind groups per token.
 */
export function inklingAttentionKv35Encoder(
	device: GPUDevice,
	pipes: Pick<InklingKv35Pipelines, "group" | "partial" | "combine">,
	b: InklingAttentionBindings,
	kvHeads: number,
): (pass: GPUComputePassEncoder, chunks: number) => void {
	if (!Number.isInteger(kvHeads) || kvHeads < 1) throw new RangeError("kvHeads must be >= 1");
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
	return (pass: GPUComputePassEncoder, chunks: number) => {
		if (!Number.isInteger(chunks) || chunks < 1) throw new RangeError("chunks must be >= 1");
		pass.setPipeline(pipes.partial);
		pass.setBindGroup(0, partial);
		pass.dispatchWorkgroups(kvHeads, chunks);
		pass.setPipeline(pipes.combine);
		pass.setBindGroup(0, combine);
		pass.dispatchWorkgroups(kvHeads * pipes.group);
	};
}

/**
 * Engine-agnostic plug-in KV cache adapter interface so Track A settled engines can plug in
 * 3.5-bit Hadamard KV (or swap formats) without coupling to internal shader or buffer layouts.
 */
export interface InklingKvSlotAllocation {
	readonly format: "kv35_hadamard";
	readonly positions: number;
	readonly paddedPositions: number;
	readonly kvHeads: number;
	readonly slotA: GPUBuffer; // KVData
	readonly slotB: GPUBuffer; // KVMeta
	readonly byteLength: number;
	clear(enc: GPUCommandEncoder): void;
	destroy(): void;
}

export interface InklingKvCacheAdapter {
	readonly format: "kv35_hadamard";
	readonly bitsPerValue: number;
	readonly bytesPerHeadSlot: number;
	readonly shrinkVsF16: number;
	readonly group: number;
	readonly useSubgroups: boolean;
	readonly pipelines: InklingKv35Pipelines;
	estimateBytes(positions: number, kvHeads: number): number;
	allocateVisitCache(positions: number, kvHeads: number, labelPrefix?: string): InklingKvSlotAllocation;
	createScratch(numHeads: number, maxChunks: number): InklingAttentionScratch;
	makePrepCall(b: InklingPrepBindings, numHeads: number, kvHeads: number): (pass: GPUComputePassEncoder) => void;
	makeAttentionCall(b: InklingAttentionBindings, kvHeads: number, chunks: number): (pass: GPUComputePassEncoder) => void;
}

export function createInklingHadamardKv35Adapter(
	device: GPUDevice,
	opts: { group: number; subgroups?: number; useSubgroups?: boolean },
): InklingKvCacheAdapter {
	const useSubgroups = opts.useSubgroups ?? device.features.has("subgroups");
	const pipelines = createInklingKv35Pipelines(device, opts.group, opts.subgroups, useSubgroups);
	return {
		format: "kv35_hadamard",
		bitsPerValue: KV35_BITS_PER_VALUE,
		bytesPerHeadSlot: KV35_BYTES_PER_HEAD_SLOT,
		shrinkVsF16: KV35_SHRINK_VS_F16,
		group: opts.group,
		useSubgroups: pipelines.useSubgroups,
		pipelines,
		estimateBytes: (positions: number, kvHeads: number) => kvBytesKv35(positions, kvHeads),
		allocateVisitCache(positions: number, kvHeads: number, labelPrefix = "kv35"): InklingKvSlotAllocation {
			const paddedPositions = kvPaddedPositionsKv35(positions);
			const dataBytes = kvCombinedWordsKv35(positions, kvHeads) * 4;
			const metaBytes = kvCombinedMetaWordsKv35(positions, kvHeads) * 4;
			const limit = Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize);
			if (dataBytes > limit || metaBytes > limit) {
				throw new RangeError(`KV35 visit cache (${dataBytes} B) exceeds device limit (${limit} B)`);
			}
			const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
			const slotA = device.createBuffer({ label: `${labelPrefix}_data`, size: dataBytes, usage });
			let slotB: GPUBuffer;
			try {
				slotB = device.createBuffer({ label: `${labelPrefix}_meta`, size: metaBytes, usage });
			} catch (err) {
				slotA.destroy();
				throw err;
			}
			let destroyed = false;
			return {
				format: "kv35_hadamard",
				positions,
				paddedPositions,
				kvHeads,
				slotA,
				slotB,
				byteLength: dataBytes + metaBytes,
				clear(enc: GPUCommandEncoder) {
					if (destroyed) throw new Error("KV35 visit cache has been destroyed");
					enc.clearBuffer(slotA);
					enc.clearBuffer(slotB);
				},
				destroy() {
					if (destroyed) return;
					destroyed = true;
					slotA.destroy();
					slotB.destroy();
				},
			};
		},
		createScratch: (numHeads: number, maxChunks: number) => createInklingAttentionScratch(device, numHeads, maxChunks),
		makePrepCall: (b: InklingPrepBindings, numHeads: number, kvHeads: number) =>
			inklingPrepKv35Call(device, pipelines, b, numHeads, kvHeads),
		makeAttentionCall: (b: InklingAttentionBindings, kvHeads: number, chunks: number) =>
			inklingAttentionKv35Call(device, pipelines, b, kvHeads, chunks),
	};
}

// ------------------------------------------------------------------ 5. Exact CPU Reference Codec & FWHT_128

function signAt(words: readonly [number, number, number, number], d: number): number {
	return ((words[d >>> 5]! >>> (d & 31)) & 1) !== 0 ? 1 : -1;
}

/** Exact normalized 7-stage Walsh-Hadamard transform on length-128 slice (involution: fwht128(fwht128(x)) == x). */
export function fwht128Cpu(src: Float32Array, srcOffset = 0, signWords?: readonly [number, number, number, number]): Float32Array {
	if (!Number.isInteger(srcOffset) || srcOffset < 0 || srcOffset + HEAD_DIM > src.length) {
		throw new RangeError("fwht128Cpu slice out of bounds");
	}
	const a = new Float32Array(HEAD_DIM);
	if (signWords) {
		for (let i = 0; i < HEAD_DIM; i++) a[i] = src[srcOffset + i]! * signAt(signWords, i);
	} else {
		for (let i = 0; i < HEAD_DIM; i++) a[i] = src[srcOffset + i]!;
	}
	for (let stride = 1; stride < HEAD_DIM; stride <<= 1) {
		for (let i = 0; i < HEAD_DIM; i += stride << 1) {
			for (let j = 0; j < stride; j++) {
				const u = a[i + j]!;
				const v = a[i + j + stride]!;
				a[i + j] = u + v;
				a[i + j + stride] = u - v;
			}
		}
	}
	for (let i = 0; i < HEAD_DIM; i++) a[i] = a[i]! * KV35_INV_SQRT_128;
	return a;
}

/** Inverse randomized Hadamard transform: s * FWHT_128(y). */
export function invHadamard128Cpu(src: Float32Array, srcOffset: number, signWords: readonly [number, number, number, number]): Float32Array {
	const out = fwht128Cpu(src, srcOffset);
	for (let i = 0; i < HEAD_DIM; i++) out[i] = out[i]! * signAt(signWords, i);
	return out;
}

/** Rotate Q heads [numHeads * 128] using KV35_SIGN_K_WORDS + FWHT_128 (matches inklingAttnPrepKv35WGSL). */
export function rotateQueriesKv35Cpu(q: Float32Array): Float32Array {
	if (q.length % HEAD_DIM !== 0) throw new RangeError("q length must be a multiple of HEAD_DIM");
	const out = new Float32Array(q.length);
	for (let off = 0; off < q.length; off += HEAD_DIM) {
		out.set(fwht128Cpu(q, off, KV35_SIGN_K_WORDS), off);
	}
	return out;
}

function quantizeGroup64Q3(src: Float32Array, off: number): { codes: Uint8Array; metaWord: number } {
	let lo = Infinity;
	let hi = -Infinity;
	for (let i = 0; i < KV35_GROUP; i++) {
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
	const codes = new Uint8Array(KV35_GROUP);
	for (let i = 0; i < KV35_GROUP; i++) {
		const norm = Math.max(0, Math.min(1, (src[off + i]! - minF16) * invSpan));
		codes[i] = Math.floor(norm * 7 + 0.5);
	}
	return { codes, metaWord };
}

/**
 * Rotate K and V with FWHT_128 + Rademacher signs and pack into PosBlock8 112 B 3.5-bit KV buffers
 * matching inklingAttnPrepKv35WGSL bit-for-bit.
 */
export function packCombinedKv35Cpu(
	keys: Float32Array,
	values: Float32Array,
	kvHeads = 1,
	opts: { skipHadamard?: boolean } = {},
): { data: Uint32Array; meta: Uint32Array } {
	if (keys.length !== values.length) throw new RangeError("keys and values must have equal length");
	if (!Number.isInteger(kvHeads) || kvHeads < 1) throw new RangeError("kvHeads must be >= 1");
	const stride = kvHeads * HEAD_DIM;
	if (keys.length % stride !== 0) throw new RangeError("length must be a multiple of kvHeads * HEAD_DIM");
	const positions = keys.length / stride;
	const paddedPos = kvPaddedPositionsKv35(positions);
	const data = new Uint32Array(paddedPos * kvHeads * KV35_DATA_WORDS_PER_SLOT);
	const meta = new Uint32Array(paddedPos * kvHeads * KV35_META_WORDS_PER_SLOT);

	const kCodes = new Uint8Array(HEAD_DIM);
	const vCodes = new Uint8Array(HEAD_DIM);

	for (let pos = 0; pos < positions; pos++) {
		for (let h = 0; h < kvHeads; h++) {
			const srcOff = (pos * kvHeads + h) * HEAD_DIM;
			const kVec = opts.skipHadamard
				? keys.subarray(srcOff, srcOff + HEAD_DIM)
				: fwht128Cpu(keys, srcOff, KV35_SIGN_K_WORDS);
			const vVec = opts.skipHadamard
				? values.subarray(srcOff, srcOff + HEAD_DIM)
				: fwht128Cpu(values, srcOff, KV35_SIGN_V_WORDS);
			const dstSlot = kvHeadSlotKv35(pos, h, kvHeads);

			for (let g = 0; g < KV35_GROUPS_PER_HEAD; g++) {
				const qk = quantizeGroup64Q3(kVec, g * KV35_GROUP);
				const qv = quantizeGroup64Q3(vVec, g * KV35_GROUP);
				meta[dstSlot * 4 + g] = qk.metaWord;
				meta[dstSlot * 4 + 2 + g] = qv.metaWord;
				kCodes.set(qk.codes, g * KV35_GROUP);
				vCodes.set(qv.codes, g * KV35_GROUP);
			}

			const base = dstSlot * KV35_DATA_WORDS_PER_SLOT;
			for (let w = 0; w < 8; w++) {
				let kLoWord = 0;
				let vLoWord = 0;
				let hiWord = 0;
				for (let laneOff = 0; laneOff < 4; laneOff++) {
					const lane = w * 4 + laneOff;
					const d = lane * 4;
					const k0 = kCodes[d]!;
					const k1 = kCodes[d + 1]!;
					const k2 = kCodes[d + 2]!;
					const k3 = kCodes[d + 3]!;
					const v0 = vCodes[d]!;
					const v1 = vCodes[d + 1]!;
					const v2 = vCodes[d + 2]!;
					const v3 = vCodes[d + 3]!;
					const kLoB = (k0 & 3) | ((k1 & 3) << 2) | ((k2 & 3) << 4) | ((k3 & 3) << 6);
					const vLoB = (v0 & 3) | ((v1 & 3) << 2) | ((v2 & 3) << 4) | ((v3 & 3) << 6);
					const kHiN = ((k0 >>> 2) & 1) | (((k1 >>> 2) & 1) << 1) | (((k2 >>> 2) & 1) << 2) | (((k3 >>> 2) & 1) << 3);
					const vHiN = ((v0 >>> 2) & 1) | (((v1 >>> 2) & 1) << 1) | (((v2 >>> 2) & 1) << 2) | (((v3 >>> 2) & 1) << 3);
					const sh = laneOff * 8;
					kLoWord |= kLoB << sh;
					vLoWord |= vLoB << sh;
					hiWord |= (kHiN | (vHiN << 4)) << sh;
				}
				data[base + w] = kLoWord >>> 0;
				data[base + 8 + w] = vLoWord >>> 0;
				data[base + 16 + w] = hiWord >>> 0;
			}
		}
	}
	return { data, meta };
}

/**
 * Dequantize PosBlock8 112 B 3.5-bit KV buffers back to [positions, kvHeads, 128] K and V
 * in original space (applying inverse FWHT_128 + Rademacher sign unflip unless `skipHadamard` is set).
 */
export function dequantizeCombinedKv35Cpu(
	data: Uint32Array,
	meta: Uint32Array,
	kvHeads = 1,
	positions?: number,
	opts: { skipHadamard?: boolean } = {},
): { keys: Float32Array; values: Float32Array } {
	if (!Number.isInteger(kvHeads) || kvHeads < 1) throw new RangeError("kvHeads must be >= 1");
	const wordsPerPos = kvHeads * KV35_DATA_WORDS_PER_SLOT;
	if (data.length % wordsPerPos !== 0) throw new RangeError("data length must be a multiple of kvHeads * 24");
	const paddedPos = data.length / wordsPerPos;
	if (meta.length !== paddedPos * kvHeads * KV35_META_WORDS_PER_SLOT) {
		throw new RangeError("meta length must equal paddedPos * kvHeads * 4");
	}
	const outPos = positions ?? paddedPos;
	if (!Number.isInteger(outPos) || outPos < 1 || outPos > paddedPos) {
		throw new RangeError("positions must be 1..paddedPos");
	}
	const keys = new Float32Array(outPos * kvHeads * HEAD_DIM);
	const values = new Float32Array(outPos * kvHeads * HEAD_DIM);
	const kTmp = new Float32Array(HEAD_DIM);
	const vTmp = new Float32Array(HEAD_DIM);

	for (let pos = 0; pos < outPos; pos++) {
		for (let h = 0; h < kvHeads; h++) {
			const srcSlot = kvHeadSlotKv35(pos, h, kvHeads);
			const base = srcSlot * KV35_DATA_WORDS_PER_SLOT;
			const kMeta0 = meta[srcSlot * 4]!;
			const kMeta1 = meta[srcSlot * 4 + 1]!;
			const vMeta0 = meta[srcSlot * 4 + 2]!;
			const vMeta1 = meta[srcSlot * 4 + 3]!;
			const kScale0 = f16BitsToFloat(kMeta0 & 0xffff) / 7;
			const kMin0 = f16BitsToFloat(kMeta0 >>> 16);
			const kScale1 = f16BitsToFloat(kMeta1 & 0xffff) / 7;
			const kMin1 = f16BitsToFloat(kMeta1 >>> 16);
			const vScale0 = f16BitsToFloat(vMeta0 & 0xffff) / 7;
			const vMin0 = f16BitsToFloat(vMeta0 >>> 16);
			const vScale1 = f16BitsToFloat(vMeta1 & 0xffff) / 7;
			const vMin1 = f16BitsToFloat(vMeta1 >>> 16);

			for (let lane = 0; lane < 32; lane++) {
				const w = lane >>> 2;
				const sh = (lane & 3) * 8;
				const kLoB = (data[base + w]! >>> sh) & 0xff;
				const vLoB = (data[base + 8 + w]! >>> sh) & 0xff;
				const hiB = (data[base + 16 + w]! >>> sh) & 0xff;
				const kHi = hiB & 15;
				const vHi = hiB >>> 4;
				const grp1 = lane >= 16;
				const ks = grp1 ? kScale1 : kScale0;
				const km = grp1 ? kMin1 : kMin0;
				const vs = grp1 ? vScale1 : vScale0;
				const vm = grp1 ? vMin1 : vMin0;
				const d = lane * 4;
				kTmp[d] = ((kLoB & 3) | ((kHi & 1) << 2)) * ks + km;
				kTmp[d + 1] = (((kLoB >>> 2) & 3) | ((kHi & 2) << 1)) * ks + km;
				kTmp[d + 2] = (((kLoB >>> 4) & 3) | (kHi & 4)) * ks + km;
				kTmp[d + 3] = (((kLoB >>> 6) & 3) | ((kHi & 8) >>> 1)) * ks + km;
				vTmp[d] = ((vLoB & 3) | ((vHi & 1) << 2)) * vs + vm;
				vTmp[d + 1] = (((vLoB >>> 2) & 3) | ((vHi & 2) << 1)) * vs + vm;
				vTmp[d + 2] = (((vLoB >>> 4) & 3) | (vHi & 4)) * vs + vm;
				vTmp[d + 3] = (((vLoB >>> 6) & 3) | ((vHi & 8) >>> 1)) * vs + vm;
			}

			const dstOff = (pos * kvHeads + h) * HEAD_DIM;
			if (opts.skipHadamard) {
				keys.set(kTmp, dstOff);
				values.set(vTmp, dstOff);
			} else {
				keys.set(invHadamard128Cpu(kTmp, 0, KV35_SIGN_K_WORDS), dstOff);
				values.set(invHadamard128Cpu(vTmp, 0, KV35_SIGN_V_WORDS), dstOff);
			}
		}
	}
	return { keys, values };
}

export { CHUNK, createInklingAttentionScratch };
