// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Self-contained WebGPU prompt prefill (TTFT) kernels for published Inkling 2 Mini:
//   1. inklingPrefillAttention (8 storage buffers): FlashAttention-2 tiled causal banded
//      relative-position bias + learned per-head attention sinks + fused output sigmoid gate
//      over f16 KV cache slots (supports initial & chunked prefill, linear global & 1024-ring
//      sliding layers, zero [H, T, S] score/bias materialization). Stages BK=32 packed f16 K/V
//      tiles in 8 KB shared memory reused across BQ=4 queries per workgroup.
//   2. bf16Gemm (3 storage buffers): 2D register-tiled (BM=64, BN=64, BK=16, 4x4 thread tile)
//      native raw-BF16 GEMM [T, K] @ [N, K]^T with optional fused residual add, reusing each
//      BF16 weight up to 64x across prompt tokens (no subgroup requirement).
//   3. inklingPrefillStaticSconv / inklingPrefillDynamicSconv: batched T-token causal 4-tap
//      short convolutions with exact Inkling residual scaling (1/sqrt(5) static, 1/3 global
//      dynamic) and exact final 3-slot shift-state update for seamless decode handoff.
//
//   4. inklingPrefillAttentionFa2 (8 storage buffers): Zero-subgroup 2D register-tiled
//      FlashAttention-2 (BQ=32, BK=32/16, padded stride 33) with banded relative-position bias,
//      learned sinks, and fused sigmoid gate over f16 KV caches (linear global & ring sliding).
//      Auto-selects f16 BK=32 (23.4 KB), f16 BK=16 (15.1 KB), or pure WebGPU 1.0 packed-u32
//      BK=16 (15.1 KB, zero shader-f16 & zero subgroups required).
//   5. q4PrefillGemm / q4PrefillFusedAttnGemm: Zero-transpose vectorized Q4_G64 prefill dense
//      GEMMs (BM=64, BN=32, 128 threads, 4.8–6.0 KB smem) operating directly on unmodified
//      InklingSpecEngine Q4Lo4/Q4Meta buffers (both shader-f16 BK=32 and pure-f32 BK=16),
//      including 6/8-way fused attention projections over [3, T, H] inputs with per-block WG mapping.
//
// All kernels fit within WebGPU's default maxStorageBuffersPerShaderStage = 8.
// Matches thinkingmachines/Inkling-2-Mini @ fcd43a4 (modeling_inkling2_loop.py).

export const HEAD_DIM = 128;
export const D_REL = 16;
export const REL_EXTENT = 1024;
export const SLIDING_WINDOW = 1024;
export const STATIC_SCONV_INV_SCALE = 1 / Math.sqrt(5);
export const DYNAMIC_SCONV_INV_SCALE = 1 / 3;
export const PREFILL_BQ = 4;
export const PREFILL_BK = 32;
export const PREFILL_FA2_BQ = 32;
export const PREFILL_FA2_BK_LARGE = 32;
export const PREFILL_FA2_BK_COMPACT = 16;
export const PREFILL_FA2_LARGE_MIN_SMEM = 23424;
export const GEMM_BM = 64;
export const GEMM_BN = 64;
export const GEMM_BK = 16;
export const Q4_PREFILL_BM = 64;
export const Q4_PREFILL_BN = 32;
export const Q4_PREFILL_BK_F16_64 = 64;
export const Q4_PREFILL_BK_F16 = 32;
export const Q4_PREFILL_BK_F32 = 16;
export const SCONV_TILE_T = 4;

// ------------------------------------------------------------------ Self-contained Codecs

const f32Tmp = new Float32Array(1);
const u32Tmp = new Uint32Array(f32Tmp.buffer);

export function floatToBf16Bits(val: number): number {
	f32Tmp[0] = val;
	let x = u32Tmp[0]!;
	if ((x & 0x7fffffff) > 0x7f800000) return ((x >>> 16) | 0x0040) & 0xffff;
	const lsb = (x >>> 16) & 1;
	x = (x + 0x7fff + lsb) >>> 0;
	return (x >>> 16) & 0xffff;
}

export function bf16BitsToFloat(bits: number): number {
	u32Tmp[0] = (bits & 0xffff) << 16;
	return f32Tmp[0]!;
}

export function packBf16(src: Float32Array): Uint32Array {
	if (src.length % 2 !== 0) throw new RangeError(`packBf16 requires even length (got ${src.length})`);
	const out = new Uint32Array(src.length / 2);
	for (let i = 0; i < out.length; i++) {
		out[i] = (floatToBf16Bits(src[i * 2]!) | (floatToBf16Bits(src[i * 2 + 1]!) << 16)) >>> 0;
	}
	return out;
}

export function unpackBf16(packed: Uint32Array): Float32Array {
	const out = new Float32Array(packed.length * 2);
	for (let i = 0; i < packed.length; i++) {
		const w = packed[i]!;
		out[i * 2] = bf16BitsToFloat(w & 0xffff);
		out[i * 2 + 1] = bf16BitsToFloat(w >>> 16);
	}
	return out;
}

export function floatToF16Bits(val: number): number {
	f32Tmp[0] = val;
	const x = u32Tmp[0]!;
	const sign = (x >>> 16) & 0x8000;
	const exp = (x >>> 23) & 0xff;
	const mant = x & 0x7fffff;
	if (exp === 0xff) return sign | 0x7c00 | (mant ? 0x0200 : 0);
	const hExp = exp - 127 + 15;
	if (hExp >= 31) return sign | 0x7c00;
	if (hExp <= 0) {
		if (hExp < -10) return sign;
		const full = mant | 0x800000;
		const shift = 14 - hExp;
		const half = full >>> shift;
		const rem = full & ((1 << shift) - 1);
		const mid = 1 << (shift - 1);
		return sign | (half + (rem > mid || (rem === mid && (half & 1) !== 0) ? 1 : 0));
	}
	const half = (hExp << 10) | (mant >>> 13);
	const rem = mant & 0x1fff;
	return sign | (half + (rem > 0x1000 || (rem === 0x1000 && (half & 1) !== 0) ? 1 : 0));
}

export function f16BitsToFloat(bits: number): number {
	const sign = bits & 0x8000 ? -1 : 1;
	const exp = (bits >>> 10) & 0x1f;
	const mant = bits & 0x3ff;
	if (exp === 0) return sign * Math.pow(2, -14) * (mant / 1024);
	if (exp === 31) return mant ? NaN : sign * Infinity;
	return sign * Math.pow(2, exp - 15) * (1 + mant / 1024);
}

export function packF16Slot(src: Float32Array): Uint32Array {
	if (src.length % 2 !== 0) throw new RangeError(`packF16Slot requires even length (got ${src.length})`);
	const out = new Uint32Array(src.length / 2);
	for (let i = 0; i < out.length; i++) {
		out[i] = (floatToF16Bits(src[i * 2]!) | (floatToF16Bits(src[i * 2 + 1]!) << 16)) >>> 0;
	}
	return out;
}

export function unpackF16Slot(packed: Uint32Array): Float32Array {
	const out = new Float32Array(packed.length * 2);
	for (let i = 0; i < packed.length; i++) {
		const w = packed[i]!;
		out[i * 2] = f16BitsToFloat(w & 0xffff);
		out[i * 2 + 1] = f16BitsToFloat(w >>> 16);
	}
	return out;
}

export function transposeRelProj(proj: Float32Array, dRel = D_REL, relExtent = REL_EXTENT): Float32Array {
	const table = new Float32Array(relExtent * dRel);
	for (let d = 0; d < dRel; d++) {
		for (let dist = 0; dist < relExtent; dist++) table[dist * dRel + d] = proj[d * relExtent + dist]!;
	}
	return table;
}

// ------------------------------------------------------------------ 1. Tiled Banded Flash-Prefill Attention

export interface PrefillAttentionConfig {
	/** Number of query tokens in this prefill chunk (T >= 1). */
	qLen: number;
	/** Position of the first query token in the sequence (0 for first chunk, >0 for chunked prefill). */
	offset: number;
	/** Total query heads (24 for Inkling 2 Mini). */
	numHeads: number;
	/** Total KV heads (8 for Inkling 2 Mini). */
	kvHeads: number;
	/** Sliding window size (0 = global causal attention). */
	window: number;
	/** Ring buffer capacity (0 = linear KV slot). */
	ring: number;
	/** Relative-position bias extent (default 1024; 0 disables bias). */
	relExtent?: number;
	useSink?: boolean;
	useGate?: boolean;
	scale?: number;
}

/**
 * Uniform buffer (48 bytes) for inklingPrefillAttention:
 *   u32[0..9]: qLen, offset, numHeads, kvHeads, group, window, ring, relExtent, flags, _pad
 *   f32[10]:   scale (1 / sqrt(128))
 */
export function prefillAttentionParams(cfg: PrefillAttentionConfig): ArrayBuffer {
	boundedPrefillInt("qLen", cfg.qLen, 1, 0xffffffff);
	boundedPrefillInt("offset", cfg.offset, 0, 0xffffffff - cfg.qLen);
	boundedPrefillInt("numHeads", cfg.numHeads, 1, 0xffffffff);
	boundedPrefillInt("kvHeads", cfg.kvHeads, 1, cfg.numHeads);
	if (cfg.numHeads % cfg.kvHeads !== 0) throw new RangeError("numHeads must be divisible by kvHeads");
	boundedPrefillInt("window", cfg.window, 0, 0xffffffff);
	boundedPrefillInt("ring", cfg.ring, 0, 0xffffffff);
	if (cfg.ring > 0 && (cfg.window < 1 || cfg.window > cfg.ring)) throw new RangeError("ring requires 1 <= window <= ring");
	const group = cfg.numHeads / cfg.kvHeads;
	const relExtent = cfg.relExtent ?? REL_EXTENT;
	boundedPrefillInt("relExtent", relExtent, 0, 0xffffffff);
	const scale = Math.fround(cfg.scale ?? 1 / Math.sqrt(HEAD_DIM));
	if (!Number.isFinite(scale) || scale <= 0) throw new RangeError(`scale (${cfg.scale}) must be finite and > 0 as f32`);
	const flags = (cfg.useSink === false ? 0 : 1) | (cfg.useGate === false ? 0 : 2);
	const buf = new ArrayBuffer(48);
	new Uint32Array(buf, 0, 9).set([cfg.qLen, cfg.offset, cfg.numHeads, cfg.kvHeads, group, cfg.window, cfg.ring, relExtent, flags]);
	new Float32Array(buf, 40, 1)[0] = scale;
	return buf;
}

/**
 * Tiled Flash-Prefill attention with Inkling banded relative-position bias, learned attention sinks,
 * and fused output sigmoid gate.
 *   - Dispatched (numHeads, ceil(qLen / 4), 1) with workgroup_size(32, 4, 1) (4 queries/workgroup).
 *   - `useSubgroups = true`: requires `subgroup_id` and takes the exact BK = 32 subgroup fast path
 *     only when `subgroup_size == 32u && num_subgroups == 4u` (zero extra barriers, exact 16,384 B
 *     workgroup storage). Any non-32 or WGSL §15.5 partial-subgroup schedule falls back to a
 *     workgroup-uniform BK = 28 loop that reuses the disjoint `smK[896..1023]` tail (128 vec2<u32>
 *     slots) as reduction scratch — 0 extra bytes of workgroup storage.
 *   - `useSubgroups = false`: pure WebGPU 1.0 WGSL with zero subgroup constructs, BK = 30 K/V tiles
 *     plus a 128-float reduction buffer (15,872 B <= 16,384 B).
 *   - Zero [H, T, S] score or bias matrix materialization; exactly 8 storage buffers.
 *
 * Bindings:
 *   0 params (uniform), 1 Q [T*H*128], 2 KSlot (f16 vec2<u32>), 3 VSlot (f16 vec2<u32>),
 *   4 R [T*H*16], 5 RelTable [relExtent*16], 6 Sinks [T*H], 7 Gate [T*H*128], 8 Out [T*H*128].
 */
export function inklingPrefillAttentionWGSL(useSubgroups = true): string {
	const FB_BK = 28;
	const FB_RED_BASE = FB_BK * 32; // 896; leaves 128 disjoint vec2<u32> slots [896..1023] in smK
	const WG_BK = 30; // 30 * 32 * 8 B * 2 + 128 * 4 B = 15,872 B <= 16,384 B

	const sgHeader = useSubgroups
		? "enable subgroups;\nrequires subgroup_id;\ndiagnostic(off, subgroup_uniformity);\n"
		: "";
	const sgBuiltins = useSubgroups
		? ", @builtin(subgroup_invocation_id) sgLane: u32, @builtin(subgroup_id) sgId: u32, @builtin(subgroup_size) sgSize: u32, @builtin(num_subgroups) sgCount: u32"
		: "";
	const laneInit = useSubgroups
		? `	let fullGroups = sgSize == 32u && sgCount == BQ;
	let lane = select(lid.x, sgLane, fullGroups);
	let sg = select(lid.y, sgId, fullGroups);`
		: `	let lane = lid.x;
	let sg = lid.y;`;

	const smemDecls = useSubgroups
		? `// 32 keys x 32 lanes x 8 B = 8 KB each -> 16,384 B total (exact 16 KiB WebGPU 1.0 ceiling)
var<workgroup> smK: array<vec2<u32>, ${PREFILL_BK * 32}>;
var<workgroup> smV: array<vec2<u32>, ${PREFILL_BK * 32}>;`
		: `// 30 keys x 32 lanes x 8 B x 2 (15,360 B) + 128 f32 reduction scratch (512 B) = 15,872 B <= 16 KiB
var<workgroup> smK: array<vec2<u32>, ${WG_BK * 32}>;
var<workgroup> smV: array<vec2<u32>, ${WG_BK * 32}>;
var<workgroup> shRed: array<f32, 128>;`;

	const emitWgFallbackLoop = (tileBk: number, useSmKTail: boolean): string => {
		const redTree = useSmKTail
			? `				let redIdx = ${FB_RED_BASE}u + slot;
				let rowBase = ${FB_RED_BASE}u + sg * 32u;
				smK[redIdx] = vec2<u32>(bitcast<u32>(dot(q, kv) + relTerm), 0u);
				workgroupBarrier();
				if (lane < 16u) {
					smK[redIdx] = vec2<u32>(bitcast<u32>(bitcast<f32>(smK[redIdx].x) + bitcast<f32>(smK[redIdx + 16u].x)), 0u);
				}
				workgroupBarrier();
				if (lane < 8u) {
					smK[redIdx] = vec2<u32>(bitcast<u32>(bitcast<f32>(smK[redIdx].x) + bitcast<f32>(smK[redIdx + 8u].x)), 0u);
				}
				workgroupBarrier();
				if (lane < 4u) {
					smK[redIdx] = vec2<u32>(bitcast<u32>(bitcast<f32>(smK[redIdx].x) + bitcast<f32>(smK[redIdx + 4u].x)), 0u);
				}
				workgroupBarrier();
				if (lane < 2u) {
					smK[redIdx] = vec2<u32>(bitcast<u32>(bitcast<f32>(smK[redIdx].x) + bitcast<f32>(smK[redIdx + 2u].x)), 0u);
				}
				workgroupBarrier();
				let s = bitcast<f32>(smK[rowBase].x) + bitcast<f32>(smK[rowBase + 1u].x);
				workgroupBarrier();`
			: `				shRed[slot] = dot(q, kv) + relTerm;
				workgroupBarrier();
				if (lane < 16u) { shRed[slot] += shRed[slot + 16u]; } workgroupBarrier();
				if (lane < 8u) { shRed[slot] += shRed[slot + 8u]; } workgroupBarrier();
				if (lane < 4u) { shRed[slot] += shRed[slot + 4u]; } workgroupBarrier();
				if (lane < 2u) { shRed[slot] += shRed[slot + 2u]; } workgroupBarrier();
				let s = shRed[sg * 32u] + shRed[sg * 32u + 1u];
				workgroupBarrier();`;

		return `		let slot = sg * 32u + lane;
		for (var k0 = keyStart; k0 < keyEnd; k0 += ${tileBk}u) {
			let kEnd = min(k0 + ${tileBk}u, keyEnd);
			let kCount = kEnd - k0;

			for (var j = sg; j < kCount; j += BQ) {
				let t = k0 + j;
				let slotPos = select(t, t % p.ring, p.ring > 0u);
				let at = (slotPos * p.kvHeads + kvHead) * 32u + lane;
				smK[j * 32u + lane] = K[at];
				smV[j * 32u + lane] = V[at];
			}
			workgroupBarrier();

			for (var j = 0u; j < kCount; j++) {
				let t = k0 + j;
				let kv = loadF16x4(smK[j * 32u + lane]);
				let vv = loadF16x4(smV[j * 32u + lane]);
				let causal = qValid && t <= qPos;
				let dist = select(0u, qPos - t, causal);
				let activeKey = causal && (p.window == 0u || dist < p.window);
				var relTerm = 0.0;
				if (activeKey && p.relExtent > 0u && dist < p.relExtent && lane < ${D_REL}u) {
					relTerm = rq * RelTable[dist * ${D_REL}u + lane];
				}
${redTree}
				if (activeKey) {
					let mNew = max(m, s);
					let corr = exp2(m - mNew);
					let e = exp2(s - mNew);
					l = l * corr + e;
					o = o * corr + e * vv;
					m = mNew;
				}
			}
			workgroupBarrier();
		}`;
	};

	const fastSubgroupLoop = `		for (var k0 = keyStart; k0 < keyEnd; k0 += BK) {
			let kEnd = min(k0 + BK, keyEnd);
			let kCount = kEnd - k0;

			// Cooperatively stage BK packed f16 K and V rows into shared memory
			for (var j = sg; j < kCount; j += BQ) {
				let t = k0 + j;
				let slotPos = select(t, t % p.ring, p.ring > 0u);
				let at = (slotPos * p.kvHeads + kvHead) * 32u + lane;
				smK[j * 32u + lane] = K[at];
				smV[j * 32u + lane] = V[at];
			}
			workgroupBarrier();

			if (qValid) {
				let kHi = min(kEnd, qPos + 1u);
				if (k0 < kHi) {
					let kLo = select(k0, max(k0, select(0u, qPos + 1u - p.window, qPos + 1u > p.window)), p.window > 0u);
					// Fast inner loop when entire [kLo, kHi) is outside relExtent
					let tileNeedsBias = p.relExtent > 0u && (qPos - (kHi - 1u)) < p.relExtent;
					if (!tileNeedsBias) {
						for (var t = kLo; t < kHi; t++) {
							let j = t - k0;
							let kv = loadF16x4(smK[j * 32u + lane]);
							let vv = loadF16x4(smV[j * 32u + lane]);
							let s = subgroupAdd(dot(q, kv));
							let mNew = max(m, s);
							let corr = exp2(m - mNew);
							let e = exp2(s - mNew);
							l = l * corr + e;
							o = o * corr + e * vv;
							m = mNew;
						}
					} else {
						for (var t = kLo; t < kHi; t++) {
							let j = t - k0;
							let kv = loadF16x4(smK[j * 32u + lane]);
							let vv = loadF16x4(smV[j * 32u + lane]);
							var s = subgroupAdd(dot(q, kv));
							let dist = qPos - t;
							if (dist < p.relExtent) {
								var relVal = 0.0;
								if (lane < ${D_REL}u) { relVal = RelTable[dist * ${D_REL}u + lane]; }
								s += subgroupAdd(rq * relVal);
							}
							let mNew = max(m, s);
							let corr = exp2(m - mNew);
							let e = exp2(s - mNew);
							l = l * corr + e;
							o = o * corr + e * vv;
							m = mNew;
						}
					}
				}
			}
			workgroupBarrier();
		}`;

	const attentionBody = useSubgroups
		? `	if (fullGroups) {
${fastSubgroupLoop}
	} else {
${emitWgFallbackLoop(FB_BK, true)}
	}`
		: emitWgFallbackLoop(WG_BK, false);

	return /* wgsl */ `${sgHeader}const LOG2E: f32 = 1.4426950408889634;
const BQ: u32 = ${PREFILL_BQ}u;
const BK: u32 = ${PREFILL_BK}u;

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
@group(0) @binding(2) var<storage, read> K: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> V: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> R: array<f32>;
@group(0) @binding(5) var<storage, read> RelTable: array<f32>;
@group(0) @binding(6) var<storage, read> Sinks: array<f32>;
@group(0) @binding(7) var<storage, read> Gate: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> Out: array<vec4<f32>>;

${smemDecls}

fn loadF16x4(w: vec2<u32>) -> vec4<f32> {
	return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y));
}

fn sigmoid4(x: vec4<f32>) -> vec4<f32> {
	let c = clamp(x, vec4<f32>(-40.0), vec4<f32>(40.0));
	return vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-c));
}

@compute @workgroup_size(32, ${PREFILL_BQ}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${sgBuiltins}) {
${laneInit}
	let head = wg.x;
	let kvHead = head / p.group;
	let qBase = wg.y * BQ;
	let qIdx = qBase + sg;
	let qValid = qIdx < p.qLen;
	let qRow = min(qIdx, p.qLen - 1u) * p.numHeads + head;
	let qPos = p.offset + min(qIdx, p.qLen - 1u);

	let q = Q[qRow * 32u + lane] * (p.scale * LOG2E);
	var rq = 0.0;
	if (lane < ${D_REL}u) { rq = R[qRow * ${D_REL}u + lane] * LOG2E; }

	let useSink = (p.flags & 1u) != 0u;
	let useGate = (p.flags & 2u) != 0u;
	let sink2 = Sinks[qRow] * LOG2E;

	// Seed online softmax with the virtual zero-value attention sink when enabled
	var m = select(-1e30, sink2, useSink);
	var l = select(0.0, 1.0, useSink);
	var o = vec4<f32>(0.0);

	// Tight causal & sliding-window key span for this BQ-query tile
	let tileMinPos = p.offset + qBase;
	let tileMaxPos = p.offset + min(qBase + BQ - 1u, p.qLen - 1u);
	let keyStart = select(0u, select(0u, tileMinPos + 1u - p.window, tileMinPos + 1u > p.window), p.window > 0u);
	let keyEnd = tileMaxPos + 1u;

${attentionBody}

	if (qValid) {
		var res = o / l;
		if (useGate) {
			res = res * sigmoid4(Gate[qRow * 32u + lane]);
		}
		Out[qRow * 32u + lane] = res;
	}
}`;
}

export const INKLING_PREFILL_ATTENTION_WGSL = inklingPrefillAttentionWGSL(true);

// ------------------------------------------------------------------ 2. 2D Register-Tiled Native BF16 GEMM

/** Uniform buffer (16 bytes) for bf16Gemm: M (output rows), N (prompt tokens T), K (input dim). */
export function bf16GemmParams(M: number, N: number, K: number): ArrayBuffer {
	boundedPrefillInt("M", M, 1, 0xffffffff);
	boundedPrefillInt("N", N, 1, 0xffffffff);
	boundedPrefillInt("K", K, 2, 0xffffffff);
	if (K % 2 !== 0) throw new RangeError("bf16Gemm K must be even");
	const buf = new ArrayBuffer(16);
	new Uint32Array(buf, 0, 3).set([M, N, K]);
	return buf;
}

/**
 * 2D register-tiled native raw-BF16 GEMM for prompt prefill:
 *   Y[t, r] = dot(W[r, :], X[t, :])  (+ Y[t, r] when addResidual=true)
 *   - Output layout Y: [N (=T), M] row-major (token-major, matching attention inputs/outputs).
 *   - Input layout X:  [N (=T), K] row-major.
 *   - Weight layout W: [M, K] raw HF BF16 packed u32 (2 BF16s/u32, LSB-first).
 *   - Workgroup (16, 16, 1) computes a 64x64 tile (4x4 micro-tile/thread), staging 64x16 W and 64x16 X
 *     in 8 KB shared memory (64x weight reuse across prompt tokens; zero subgroup requirement).
 *   - Dispatched (ceil(M / 64), ceil(N / 64), 1). Bindings: 3 storage buffers.
 */
export function bf16GemmWGSL(addResidual = false): string {
	const writeRow = (ni: number, vecVar: string) =>
		addResidual
			? `let t${ni} = nBase + ty * 4u + ${ni}u;
	if (t${ni} < p.N) {
		if (r0 < p.M) { Y[t${ni} * p.M + r0] = Y[t${ni} * p.M + r0] + ${vecVar}.x; }
		if (r1 < p.M) { Y[t${ni} * p.M + r1] = Y[t${ni} * p.M + r1] + ${vecVar}.y; }
		if (r2 < p.M) { Y[t${ni} * p.M + r2] = Y[t${ni} * p.M + r2] + ${vecVar}.z; }
		if (r3 < p.M) { Y[t${ni} * p.M + r3] = Y[t${ni} * p.M + r3] + ${vecVar}.w; }
	}`
			: `let t${ni} = nBase + ty * 4u + ${ni}u;
	if (t${ni} < p.N) {
		if (r0 < p.M) { Y[t${ni} * p.M + r0] = ${vecVar}.x; }
		if (r1 < p.M) { Y[t${ni} * p.M + r1] = ${vecVar}.y; }
		if (r2 < p.M) { Y[t${ni} * p.M + r2] = ${vecVar}.z; }
		if (r3 < p.M) { Y[t${ni} * p.M + r3] = ${vecVar}.w; }
	}`;

	// Transposed shared-memory layout [BK, 64] as array<vec4<f32>> -> 16 * 16 = 256 vec4s = 4 KB each (8 KB total)
	return /* wgsl */ `
struct GemmParams { M: u32, N: u32, K: u32, _pad: u32 }
@group(0) @binding(0) var<uniform> p: GemmParams;
@group(0) @binding(1) var<storage, read> W: array<u32>;
@group(0) @binding(2) var<storage, read> X: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;

var<workgroup> smW: array<f32, ${GEMM_BK * (GEMM_BM + 4)}>;
var<workgroup> smX: array<f32, ${GEMM_BK * (GEMM_BN + 4)}>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let tx = lid.x;
	let ty = lid.y;
	let tid = ty * 16u + tx;
	let mBase = wg.x * ${GEMM_BM}u;
	let nBase = wg.y * ${GEMM_BN}u;
	let halfK = p.K >> 1u;
	let sStride = ${GEMM_BM + 4}u;

	var a0 = vec4<f32>(0.0);
	var a1 = vec4<f32>(0.0);
	var a2 = vec4<f32>(0.0);
	var a3 = vec4<f32>(0.0);

	for (var k0 = 0u; k0 < p.K; k0 += ${GEMM_BK}u) {
		for (var step = 0u; step < 2u; step++) {
			let idx = tid + step * 256u;
			let localRow = idx >> 3u;
			let pairCol = idx & 7u;
			let gRow = mBase + localRow;
			let gCol = k0 + pairCol * 2u;
			var v0 = 0.0;
			var v1 = 0.0;
			if (gRow < p.M && gCol < p.K) {
				let w = W[gRow * halfK + (gCol >> 1u)];
				v0 = bitcast<f32>(w << 16u);
				v1 = select(0.0, bitcast<f32>(w & 0xffff0000u), gCol + 1u < p.K);
			}
			smW[(pairCol * 2u) * sStride + localRow] = v0;
			smW[(pairCol * 2u + 1u) * sStride + localRow] = v1;
		}
		for (var step = 0u; step < 4u; step++) {
			let idx = tid + step * 256u;
			let localTok = idx >> 4u;
			let localCol = idx & 15u;
			let gTok = nBase + localTok;
			let gCol = k0 + localCol;
			var x = 0.0;
			if (gTok < p.N && gCol < p.K) { x = X[gTok * p.K + gCol]; }
			smX[localCol * sStride + localTok] = x;
		}
		workgroupBarrier();

		let wOff = tx * 4u;
		let xOff = ty * 4u;
		for (var kk = 0u; kk < ${GEMM_BK}u; kk++) {
			let kb = kk * sStride;
			let wv = vec4<f32>(smW[kb + wOff], smW[kb + wOff + 1u], smW[kb + wOff + 2u], smW[kb + wOff + 3u]);
			let xv = vec4<f32>(smX[kb + xOff], smX[kb + xOff + 1u], smX[kb + xOff + 2u], smX[kb + xOff + 3u]);
			a0 = fma(wv, vec4<f32>(xv.x), a0);
			a1 = fma(wv, vec4<f32>(xv.y), a1);
			a2 = fma(wv, vec4<f32>(xv.z), a2);
			a3 = fma(wv, vec4<f32>(xv.w), a3);
		}
		workgroupBarrier();
	}

	let r0 = mBase + tx * 4u;
	let r1 = r0 + 1u;
	let r2 = r0 + 2u;
	let r3 = r0 + 3u;
	${writeRow(0, "a0")}
	${writeRow(1, "a1")}
	${writeRow(2, "a2")}
	${writeRow(3, "a3")}
}`;
}

// ------------------------------------------------------------------ 3. Batched Static & Dynamic Short-Conv Prefill

/** Uniform buffer (16 bytes) for prefill short-conv: seqLen (T), channels (C), numHeads, headDim. */
export function prefillSconvParams(seqLen: number, channels: number, numHeads = 8, headDim = 128): ArrayBuffer {
	boundedPrefillInt("seqLen", seqLen, 1, 0xffffffff);
	boundedPrefillInt("channels", channels, 1, 0xffffffff);
	boundedPrefillInt("numHeads", numHeads, 1, 0xffffffff);
	boundedPrefillInt("headDim", headDim, 1, 0xffffffff);
	const buf = new ArrayBuffer(16);
	new Uint32Array(buf, 0, 4).set([seqLen, channels, numHeads, headDim]);
	return buf;
}

/**
 * Batched T-token causal Inkling2LoopShortConvolution prefill (K=4, scale = 1/sqrt(5)):
 *   - Reads prior 3-slot StateIn [3, C] (slot 0 = -3, slot 1 = -2, slot 2 = -1) and X [T, C].
 *   - Writes all T outputs Out [T, C] AND exact final 3-slot StateOut [3, C] for decode handoff.
 *   - 2D parallel across (channels, token tiles of SCONV_TILE_T=4) so all GPU cores stay busy.
 *   - Dispatched (ceil(C / 64), ceil(T / SCONV_TILE_T), 1). Bindings: 5 storage buffers.
 */
export const INKLING_PREFILL_STATIC_SCONV_WGSL = /* wgsl */ `
const INV_SCALE: f32 = 0.4472135954999579;
struct ConvPrefillParams { seqLen: u32, channels: u32, numHeads: u32, headDim: u32 }
@group(0) @binding(0) var<uniform> p: ConvPrefillParams;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> StateIn: array<f32>;
@group(0) @binding(4) var<storage, read_write> StateOut: array<f32>;
@group(0) @binding(5) var<storage, read_write> Out: array<f32>;

fn loadHist(idx: i32, c: u32, C: u32) -> f32 {
	if (idx < 0) {
		return StateIn[u32(idx + 3) * C + c];
	}
	return X[u32(idx) * C + c];
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let c = gid.x;
	let tStart = gid.y * ${SCONV_TILE_T}u;
	if (c >= p.channels || tStart >= p.seqLen) { return; }
	let C = p.channels;
	let t0 = i32(tStart);
	var s0 = loadHist(t0 - 3, c, C);
	var s1 = loadHist(t0 - 2, c, C);
	var s2 = loadHist(t0 - 1, c, C);
	let tEnd = min(tStart + ${SCONV_TILE_T}u, p.seqLen);
	for (var t = tStart; t < tEnd; t++) {
		let x = X[t * C + c];
		// Unpack W[c] per iteration (L1-resident) so Metal/LLVM LICM cannot hoist (w3 + 1.0) or * INV_SCALE
		// across the loop, matching INKLING_STATIC_SCONV_WGSL / SPEC_SCONV_STATIC_FWD_WGSL at 0-ULP.
		let wp = W[c];
		let w0 = bitcast<f32>(wp.x << 16u);
		let w1 = bitcast<f32>(wp.x & 0xffff0000u);
		let w2 = bitcast<f32>(wp.y << 16u);
		let w3 = bitcast<f32>(wp.y & 0xffff0000u);
		let conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
		Out[t * C + c] = (conv + x) * INV_SCALE;
		s0 = s1;
		s1 = s2;
		s2 = x;
	}
	if (tEnd == p.seqLen) {
		StateOut[c] = s0;
		StateOut[C + c] = s1;
		StateOut[2u * C + c] = s2;
	}
}`;

/**
 * Batched T-token causal Inkling2LoopDynamicShortConvolution prefill (K=4, scale = 1/3, global layers):
 *   - DynW [T, numHeads * 4] holds per-token dynamic weights from bf16Gemm(weight_proj, dynamic_input).
 *   - StaticW [4, C] raw BF16 (lag 0 = current token, lag 1 = t-1, lag 2 = t-2, lag 3 = t-3).
 *   - Dispatched (ceil(C / 64), ceil(T / SCONV_TILE_T), 1). Bindings: 6 storage buffers.
 */
const PREFILL_DYNAMIC_SCONV_START = /* wgsl */ `
const INV_SCALE: f32 = 0.3333333333333333;
struct ConvPrefillParams { seqLen: u32, channels: u32, numHeads: u32, headDim: u32 }
@group(0) @binding(0) var<uniform> p: ConvPrefillParams;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> StaticW: array<u32>;
@group(0) @binding(3) var<storage, read> DynW: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> StateIn: array<f32>;
@group(0) @binding(5) var<storage, read_write> StateOut: array<f32>;
@group(0) @binding(6) var<storage, read_write> Out: array<f32>;

fn readBf16(bufIdx: u32) -> f32 {
	let w = StaticW[bufIdx >> 1u];
	return select(bitcast<f32>(w << 16u), bitcast<f32>(w & 0xffff0000u), (bufIdx & 1u) != 0u);
}

fn loadHist(idx: i32, c: u32, C: u32) -> f32 {
	if (idx < 0) {
		return StateIn[u32(idx + 3) * C + c];
	}
	return X[u32(idx) * C + c];
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let c = gid.x;
`;

export const INKLING_PREFILL_DYNAMIC_SCONV_WGSL = /* wgsl */ `${PREFILL_DYNAMIC_SCONV_START}	let tStart = gid.y * ${SCONV_TILE_T}u;
	if (c >= p.channels || tStart >= p.seqLen) { return; }
	let C = p.channels;
	let h = c / p.headDim;
	let sw0 = readBf16(c);
	let sw1 = readBf16(C + c);
	let sw2 = readBf16(2u * C + c);
	let sw3 = readBf16(3u * C + c);

	let t0 = i32(tStart);
	var s0 = loadHist(t0 - 3, c, C);
	var s1 = loadHist(t0 - 2, c, C);
	var s2 = loadHist(t0 - 1, c, C);
	let tEnd = min(tStart + ${SCONV_TILE_T}u, p.seqLen);
	for (var t = tStart; t < tEnd; t++) {
		let x = X[t * C + c];
		let dw = DynW[t * p.numHeads + h];
		let conv = (sw0 + dw.x) * x + (sw1 + dw.y) * s2 + (sw2 + dw.z) * s1 + (sw3 + dw.w) * s0;
		Out[t * C + c] = (conv + x) * INV_SCALE;
		s0 = s1;
		s1 = s2;
		s2 = x;
	}
	if (tEnd == p.seqLen) {
		StateOut[c] = s0;
		StateOut[C + c] = s1;
		StateOut[2u * C + c] = s2;
	}
}`;

// One invocation per time step. Dispatch ceil(channels / 64) by T, using the same previous state.
export const INKLING_PREFILL_DYNAMIC_SCONV_ROWS_WGSL = /* wgsl */ `${PREFILL_DYNAMIC_SCONV_START}	let t = gid.y;
	if (c >= p.channels || t >= p.seqLen) { return; }
	let C = p.channels;
	let h = c / p.headDim;
	let s0 = loadHist(i32(t) - 3, c, C);
	let s1 = loadHist(i32(t) - 2, c, C);
	let s2 = loadHist(i32(t) - 1, c, C);
	let x = X[t * C + c];
	let dw = DynW[t * p.numHeads + h];
	let w0 = readBf16(c) + dw.x;
	let w1 = readBf16(C + c) + dw.y;
	let w2 = readBf16(2u * C + c) + dw.z;
	let w3 = readBf16(3u * C + c) + dw.w;
	Out[t * C + c] = (w0 * x + w1 * s2 + w2 * s1 + w3 * s0 + x) * INV_SCALE;
	if (t + 1u == p.seqLen) {
		StateOut[c] = s1;
		StateOut[C + c] = s2;
		StateOut[2u * C + c] = x;
	}
}`;

export interface InklingPrefillPipelines {
	attention: GPUComputePipeline;
	gemm: GPUComputePipeline;
	gemmAdd: GPUComputePipeline;
	staticSconv: GPUComputePipeline;
	dynamicSconv: GPUComputePipeline;
}

/**
 * Subgroup prefill attention requires WebGPU `subgroups`, WGSL `subgroup_id`,
 * and an adapter locked to 32-lane subgroups (`subgroupMinSize === 32 && subgroupMaxSize === 32`).
 * Missing `adapterInfo` or WGSL language features fail closed to the pure WebGPU 1.0 shader.
 */
export function inklingPrefillAttentionSubgroupsEnabled(
	device: GPUDevice,
	forceWorkgroupFallback = false,
	wgslLanguageFeatures?: ReadonlySet<string> | { has(name: string): boolean } | null,
): boolean {
	if (forceWorkgroupFallback) return false;
	if (!device.features.has("subgroups")) return false;
	const feats =
		wgslLanguageFeatures !== undefined
			? wgslLanguageFeatures
			: (globalThis as { navigator?: { gpu?: { wgslLanguageFeatures?: { has(name: string): boolean } } } })
					.navigator?.gpu?.wgslLanguageFeatures;
	if (!feats?.has("subgroup_id")) return false;
	const info = (device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } })
		.adapterInfo;
	return info?.subgroupMinSize === 32 && info.subgroupMaxSize === 32;
}

export function createInklingPrefillPipelines(
	device: GPUDevice,
	opts?: { forceWorkgroupFallback?: boolean },
): InklingPrefillPipelines {
	const useSubgroups = inklingPrefillAttentionSubgroupsEnabled(device, opts?.forceWorkgroupFallback ?? false);
	const make = (code: string) =>
		device.createComputePipeline({
			layout: "auto",
			compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
		});
	return {
		attention: make(inklingPrefillAttentionWGSL(useSubgroups)),
		gemm: make(bf16GemmWGSL(false)),
		gemmAdd: make(bf16GemmWGSL(true)),
		staticSconv: make(INKLING_PREFILL_STATIC_SCONV_WGSL),
		dynamicSconv: make(INKLING_PREFILL_DYNAMIC_SCONV_WGSL),
	};
}

// ------------------------------------------------------------------ Exact FP64 CPU References

export function referencePrefillAttention(
	qAll: Float32Array,
	keys: Float32Array,
	values: Float32Array,
	rAll: Float32Array,
	relTable: Float32Array,
	sinksAll: Float32Array,
	gateAll: Float32Array,
	cfg: PrefillAttentionConfig,
): Float32Array {
	const group = cfg.numHeads / cfg.kvHeads;
	const relExtent = cfg.relExtent ?? REL_EXTENT;
	const useSink = cfg.useSink !== false;
	const useGate = cfg.useGate !== false;
	const scale = cfg.scale ?? 1 / Math.sqrt(HEAD_DIM);
	const out = new Float32Array(cfg.qLen * cfg.numHeads * HEAD_DIM);

	for (let qi = 0; qi < cfg.qLen; qi++) {
		const qPos = cfg.offset + qi;
		const start = cfg.window > 0 ? Math.max(0, qPos + 1 - cfg.window) : 0;
		for (let h = 0; h < cfg.numHeads; h++) {
			const kvH = Math.floor(h / group);
			const qRow = qi * cfg.numHeads + h;
			const scores: number[] = [];
			let maxS = useSink ? sinksAll[qRow]! : -Infinity;
			for (let t = start; t <= qPos; t++) {
				const slotPos = cfg.ring > 0 ? t % cfg.ring : t;
				const kvOff = (slotPos * cfg.kvHeads + kvH) * HEAD_DIM;
				let dotQK = 0;
				for (let d = 0; d < HEAD_DIM; d++) dotQK += qAll[qRow * HEAD_DIM + d]! * keys[kvOff + d]!;
				let s = dotQK * scale;
				const dist = qPos - t;
				if (dist < relExtent) {
					let bias = 0;
					for (let d = 0; d < D_REL; d++) bias += rAll[qRow * D_REL + d]! * relTable[dist * D_REL + d]!;
					s += bias;
				}
				scores.push(s);
				if (s > maxS) maxS = s;
			}
			let denom = useSink ? Math.exp(sinksAll[qRow]! - maxS) : 0;
			const w = new Float64Array(scores.length);
			for (let i = 0; i < scores.length; i++) {
				const e = Math.exp(scores[i]! - maxS);
				w[i] = e;
				denom += e;
			}
			const acc = new Float64Array(HEAD_DIM);
			for (let i = 0; i < scores.length; i++) {
				const t = start + i;
				const slotPos = cfg.ring > 0 ? t % cfg.ring : t;
				const kvOff = (slotPos * cfg.kvHeads + kvH) * HEAD_DIM;
				const prob = w[i]! / denom;
				for (let d = 0; d < HEAD_DIM; d++) acc[d]! += prob * values[kvOff + d]!;
			}
			for (let d = 0; d < HEAD_DIM; d++) {
				let val = acc[d]!;
				if (useGate) {
					const g = Math.max(-40, Math.min(40, gateAll[qRow * HEAD_DIM + d]!));
					val *= 1 / (1 + Math.exp(-g));
				}
				out[qRow * HEAD_DIM + d] = val;
			}
		}
	}
	return out;
}

export function referenceBf16Gemm(
	wPacked: Uint32Array,
	x: Float32Array,
	M: number,
	N: number,
	K: number,
	addTo?: Float32Array,
): Float32Array {
	const w = unpackBf16(wPacked);
	const out = new Float32Array(N * M);
	for (let t = 0; t < N; t++) {
		const xOff = t * K;
		const yOff = t * M;
		for (let r = 0; r < M; r++) {
			let acc = addTo ? addTo[yOff + r]! : 0;
			const wOff = r * K;
			for (let k = 0; k < K; k++) acc += w[wOff + k]! * x[xOff + k]!;
			out[yOff + r] = acc;
		}
	}
	return out;
}

export function referencePrefillStaticSconv(
	x: Float32Array,
	wPacked: Uint32Array,
	stateIn: Float32Array,
	seqLen: number,
	channels: number,
): { out: Float32Array; stateOut: Float32Array } {
	const w = unpackBf16(wPacked);
	const out = new Float32Array(seqLen * channels);
	const stateOut = new Float32Array(3 * channels);
	for (let c = 0; c < channels; c++) {
		let s0 = stateIn[c]!;
		let s1 = stateIn[channels + c]!;
		let s2 = stateIn[2 * channels + c]!;
		const w0 = w[c * 4]!;
		const w1 = w[c * 4 + 1]!;
		const w2 = w[c * 4 + 2]!;
		const w3 = w[c * 4 + 3]!;
		for (let t = 0; t < seqLen; t++) {
			const xv = x[t * channels + c]!;
			out[t * channels + c] = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * xv + xv) * STATIC_SCONV_INV_SCALE;
			s0 = s1;
			s1 = s2;
			s2 = xv;
		}
		stateOut[c] = s0;
		stateOut[channels + c] = s1;
		stateOut[2 * channels + c] = s2;
	}
	return { out, stateOut };
}

export function referencePrefillDynamicSconv(
	x: Float32Array,
	staticWPacked: Uint32Array,
	dynW: Float32Array,
	stateIn: Float32Array,
	seqLen: number,
	channels: number,
	numHeads = 8,
	headDim = 128,
): { out: Float32Array; stateOut: Float32Array } {
	const sw = unpackBf16(staticWPacked);
	const out = new Float32Array(seqLen * channels);
	const stateOut = new Float32Array(3 * channels);
	for (let c = 0; c < channels; c++) {
		const h = Math.floor(c / headDim);
		let s0 = stateIn[c]!;
		let s1 = stateIn[channels + c]!;
		let s2 = stateIn[2 * channels + c]!;
		const sw0 = sw[c]!;
		const sw1 = sw[channels + c]!;
		const sw2 = sw[2 * channels + c]!;
		const sw3 = sw[3 * channels + c]!;
		for (let t = 0; t < seqLen; t++) {
			const xv = x[t * channels + c]!;
			const dOff = (t * numHeads + h) * 4;
			const conv =
				(sw0 + dynW[dOff]!) * xv +
				(sw1 + dynW[dOff + 1]!) * s2 +
				(sw2 + dynW[dOff + 2]!) * s1 +
				(sw3 + dynW[dOff + 3]!) * s0;
			out[t * channels + c] = (conv + xv) * DYNAMIC_SCONV_INV_SCALE;
			s0 = s1;
			s1 = s2;
			s2 = xv;
		}
		stateOut[c] = s0;
		stateOut[channels + c] = s1;
		stateOut[2 * channels + c] = s2;
	}
	return { out, stateOut };
}


// ------------------------------------------------------------------ 4. Zero-Subgroup 2D FlashAttention-2 Prefill

export type PrefillAttentionFa2Variant = "f16_bk32" | "f16_bk16" | "packed_bk16";

export interface PrefillAttentionFa2Dispatch {
	uniform: ArrayBuffer;
	wgX: number;
	wgY: number;
}

export interface InklingPrefillFa2Pipelines {
	readonly variant: PrefillAttentionFa2Variant;
	readonly blockQ: number;
	readonly blockK: number;
	readonly attention: GPUComputePipeline;
}

export interface InklingPrefillFa2Options {
	/** Explicitly pick a shader variant instead of auto-selecting from device features/limits. */
	variant?: PrefillAttentionFa2Variant;
	/** Force the pure WebGPU 1.0 packed-u32 BK=16 path (zero shader-f16 & zero subgroups). */
	forcePortableFallback?: boolean;
}

function boundedPrefillInt(name: string, val: number, min: number, max: number): void {
	if (!Number.isSafeInteger(val) || val < min || val > max) {
		throw new RangeError(`${name} (${val}) must be an integer in [${min}, ${max}]`);
	}
}

/** Build uniform buffer (48 B) and 2D dispatch geometry for `inklingPrefillAttentionFa2WGSL`. */
export function prefillAttentionFa2Dispatch(cfg: PrefillAttentionConfig): PrefillAttentionFa2Dispatch {
	boundedPrefillInt("qLen", cfg.qLen, 1, 65535 * PREFILL_FA2_BQ);
	boundedPrefillInt("offset", cfg.offset, 0, 0xffffffff - cfg.qLen);
	boundedPrefillInt("numHeads", cfg.numHeads, 1, 65535);
	boundedPrefillInt("kvHeads", cfg.kvHeads, 1, cfg.numHeads);
	const wgY = Math.ceil(cfg.qLen / PREFILL_FA2_BQ);
	if (wgY > 65535) throw new RangeError(`prefillAttentionFa2 wgY (${wgY}) exceeds 65535`);
	return {
		uniform: prefillAttentionParams(cfg),
		wgX: cfg.numHeads,
		wgY,
	};
}

/**
 * Zero-subgroup 2D register-tiled FlashAttention-2 prefill kernel (BQ=32, D=128, 8 storage buffers):
 *   - Exact ABI compatibility with `prefillAttentionParams` and `InklingSpecEngine` f16 KV caches
 *     (linear global & ring sliding, banded relative-position bias, learned attention sinks, fused gate).
 *   - Eliminates per-key `subgroupAdd` latency by computing `Q @ K^T` and `P @ V` as 2D register-tiled
 *     matrix blocks (`@workgroup_size(8, 16, 1)` = 128 threads, 4 queries/thread, padded stride 33).
 *   - Variants:
 *     - `"f16_bk32"`: `shader-f16`, BK=32, 23.4 KB smem (requires `maxComputeWorkgroupStorageSize >= 23424`).
 *     - `"f16_bk16"`: `shader-f16`, BK=16, 15.1 KB smem (fits default 16 KB WebGPU limit).
 *     - `"packed_bk16"`: pure WebGPU 1.0 (`vec2<u32>` packed f16), BK=16, 15.1 KB smem (zero features).
 */
export function inklingPrefillAttentionFa2WGSL(variant: PrefillAttentionFa2Variant = "f16_bk32"): string {
	const useF16 = variant !== "packed_bk16";
	const BK = variant === "f16_bk32" ? PREFILL_FA2_BK_LARGE : PREFILL_FA2_BK_COMPACT;
	const BQ = PREFILL_FA2_BQ;
	const WG_X = 8;
	const WG_Y = 16;
	const RK = BK / 16;
	const STR = 33; // odd stride eliminates 16-way bank conflicts across queries/keys
	const kvLoadIters = (BK * 32) / (WG_X * WG_Y); // 4 for BK=16, 8 for BK=32

	const smElemType = useF16 ? "vec4<f16>" : "vec2<u32>";
	const packQ = useF16
		? "vec4<f16>(clamp(qv, vec4<f32>(-65504.0), vec4<f32>(65504.0)))"
		: "vec2<u32>(pack2x16float(clamp(qv.xy, vec2<f32>(-65504.0), vec2<f32>(65504.0))), pack2x16float(clamp(qv.zw, vec2<f32>(-65504.0), vec2<f32>(65504.0))))";
	const stageKv = useF16
		? "vec4<f16>(bitcast<vec2<f16>>(w.x), bitcast<vec2<f16>>(w.y))"
		: "w";
	const readSm = (expr: string) =>
		useF16 ? `vec4<f32>(${expr})` : `loadPackedF16x4(${expr})`;

	const p1ScoreInit =
		RK === 1
			? `var s0 = 0.0; var s1 = 0.0; var s2 = 0.0; var s3 = 0.0;`
			: `var s0a = 0.0; var s1a = 0.0; var s2a = 0.0; var s3a = 0.0;
		var s0b = 0.0; var s1b = 0.0; var s2b = 0.0; var s3b = 0.0;`;

	const useSmR = RK === 2; // 2048 B smR is included in f16_bk32's 23,424 B declaration; BK=16 stays at 15.1 KB (<= 16 KB default limit)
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
		smS[(tx * 4u + 0u) * ${BK}u + kIdx] = s0;
		smS[(tx * 4u + 1u) * ${BK}u + kIdx] = s1;
		smS[(tx * 4u + 2u) * ${BK}u + kIdx] = s2;
		smS[(tx * 4u + 3u) * ${BK}u + kIdx] = s3;`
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
		smS[(tx * 4u + 0u) * ${BK}u + kA] = s0a; smS[(tx * 4u + 0u) * ${BK}u + kB] = s0b;
		smS[(tx * 4u + 1u) * ${BK}u + kA] = s1a; smS[(tx * 4u + 1u) * ${BK}u + kB] = s1b;
		smS[(tx * 4u + 2u) * ${BK}u + kA] = s2a; smS[(tx * 4u + 2u) * ${BK}u + kB] = s2b;
		smS[(tx * 4u + 3u) * ${BK}u + kA] = s3a; smS[(tx * 4u + 3u) * ${BK}u + kB] = s3b;`;

	return /* wgsl */ `${useF16 ? "enable f16;\n" : ""}const LOG2E: f32 = 1.4426950408889634;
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
@group(0) @binding(2) var<storage, read> K: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> V: array<vec2<u32>>;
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
var<workgroup> smCorr: array<f32, ${BQ}>;

${useF16 ? "" : `fn loadPackedF16x4(w: vec2<u32>) -> vec4<f32> {
	return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y));
}
`}fn sigmoid4(x: vec4<f32>) -> vec4<f32> {
	let c = clamp(x, vec4<f32>(-40.0), vec4<f32>(40.0));
	return vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-c));
}

@compute @workgroup_size(${WG_X}, ${WG_Y}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let tx = lid.x;
	let ty = lid.y;
	let tid = ty * ${WG_X}u + tx;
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
		smQ[ql * ${STR}u + d4] = ${packQ};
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

		for (var step = 0u; step < ${kvLoadIters}u; step++) {
			let idx = tid + step * 128u;
			let j = idx >> 5u;
			let d4 = idx & 31u;
			if (j < kCount) {
				let t = k0 + j;
				let sp = select(t, t % p.ring, p.ring > 0u);
				let w = K[(sp * p.kvHeads + kvHead) * 32u + d4];
				smKV[j * ${STR}u + d4] = ${stageKv};
			}
		}
		workgroupBarrier();

		let tileNeedsBias = p.relExtent > 0u && !(kEnd <= tileMinPos && (tileMinPos - (kEnd - 1u)) >= p.relExtent);
		${p1ScoreInit}
${p1DotBody}
		workgroupBarrier();

		if (tid < BQ) {
			let qIdx = qBase + tid;
			let qPos = p.offset + qIdx;
			let sBase = tid * BK;
			if (qIdx < p.qLen) {
				var rMax = -1e30;
				for (var j = 0u; j < kCount; j++) {
					let t = k0 + j;
					let ok = (t <= qPos) && (p.window == 0u || (qPos - t) < p.window);
					let sv = select(-1e30, smS[sBase + j], ok);
					smS[sBase + j] = sv;
					rMax = max(rMax, sv);
				}
				if (rMax > -1e29) {
					let mOld = smM[tid];
					let mNew = max(mOld, rMax);
					let corr = exp2(mOld - mNew);
					var rSum = 0.0;
					for (var j = 0u; j < kCount; j++) {
						let sv = smS[sBase + j];
						let pv = select(0.0, exp2(sv - mNew), sv > -1e29);
						smS[sBase + j] = pv;
						rSum += pv;
					}
					smM[tid] = mNew;
					smL[tid] = smL[tid] * corr + rSum;
					smCorr[tid] = corr;
				} else {
					for (var j = 0u; j < kCount; j++) { smS[sBase + j] = 0.0; }
					smCorr[tid] = 1.0;
				}
			} else {
				smCorr[tid] = 1.0;
			}
		}
		for (var step = 0u; step < ${kvLoadIters}u; step++) {
			let idx = tid + step * 128u;
			let j = idx >> 5u;
			let d4 = idx & 31u;
			if (j < kCount) {
				let t = k0 + j;
				let sp = select(t, t % p.ring, p.ring > 0u);
				let w = V[(sp * p.kvHeads + kvHead) * 32u + d4];
				smKV[j * ${STR}u + d4] = ${stageKv};
			}
		}
		workgroupBarrier();

		let ql0 = tx * 4u;
		let c0 = smCorr[ql0 + 0u]; let c1 = smCorr[ql0 + 1u];
		let c2 = smCorr[ql0 + 2u]; let c3 = smCorr[ql0 + 3u];
		o0a *= c0; o0b *= c0; o1a *= c1; o1b *= c1;
		o2a *= c2; o2b *= c2; o3a *= c3; o3b *= c3;
		let sb0 = (ql0 + 0u) * BK; let sb1 = (ql0 + 1u) * BK;
		let sb2 = (ql0 + 2u) * BK; let sb3 = (ql0 + 3u) * BK;
		for (var j = 0u; j < kCount; j++) {
			let vb = j * ${STR}u;
			let vA = ${readSm("smKV[vb + dA]")};
			let vB = ${readSm("smKV[vb + dB]")};
			let p0 = smS[sb0 + j]; let p1 = smS[sb1 + j];
			let p2 = smS[sb2 + j]; let p3 = smS[sb3 + j];
			o0a = fma(vec4<f32>(p0), vA, o0a); o0b = fma(vec4<f32>(p0), vB, o0b);
			o1a = fma(vec4<f32>(p1), vA, o1a); o1b = fma(vec4<f32>(p1), vB, o1b);
			o2a = fma(vec4<f32>(p2), vA, o2a); o2b = fma(vec4<f32>(p2), vB, o2b);
			o3a = fma(vec4<f32>(p3), vA, o3a); o3b = fma(vec4<f32>(p3), vB, o3b);
		}
		workgroupBarrier();
	}

	for (var mq = 0u; mq < 4u; mq++) {
		let ql = tx * 4u + mq;
		let qIdx = qBase + ql;
		if (qIdx < p.qLen) {
			let lVal = smL[ql];
			let invL = select(0.0, 1.0 / lVal, lVal > 0.0);
			var rA = o0a; var rB = o0b;
			if (mq == 1u) { rA = o1a; rB = o1b; }
			else if (mq == 2u) { rA = o2a; rB = o2b; }
			else if (mq == 3u) { rA = o3a; rB = o3b; }
			rA *= invL; rB *= invL;
			let rowOff = (qIdx * p.numHeads + head) * 32u;
			if (useGate) {
				rA *= sigmoid4(Gate[rowOff + dA]);
				rB *= sigmoid4(Gate[rowOff + dB]);
			}
			Out[rowOff + dA] = rA;
			Out[rowOff + dB] = rB;
		}
	}
}`;
}

/** Compile the best supported zero-subgroup 2D FlashAttention-2 prefill pipeline for `device`. */
export function createInklingPrefillFa2Pipelines(
	device: GPUDevice,
	opts: InklingPrefillFa2Options = {},
): InklingPrefillFa2Pipelines {
	const hasF16 = device.features.has("shader-f16");
	const maxSmem = device.limits.maxComputeWorkgroupStorageSize;
	let variant: PrefillAttentionFa2Variant;
	if (opts.variant) {
		if (opts.variant !== "packed_bk16" && !hasF16) {
			throw new Error(`PrefillAttentionFa2Variant "${opts.variant}" requires WebGPU shader-f16`);
		}
		if (opts.variant === "f16_bk32" && maxSmem < PREFILL_FA2_LARGE_MIN_SMEM) {
			throw new Error(
				`PrefillAttentionFa2Variant "f16_bk32" requires maxComputeWorkgroupStorageSize >= ${PREFILL_FA2_LARGE_MIN_SMEM} (got ${maxSmem})`,
			);
		}
		variant = opts.variant;
	} else if (!opts.forcePortableFallback && hasF16 && maxSmem >= PREFILL_FA2_LARGE_MIN_SMEM) {
		variant = "f16_bk32";
	} else if (!opts.forcePortableFallback && hasF16) {
		variant = "f16_bk16";
	} else {
		variant = "packed_bk16";
	}
	const attention = device.createComputePipeline({
		label: `inkling_prefill_fa2_${variant}`,
		layout: "auto",
		compute: {
			module: device.createShaderModule({ code: inklingPrefillAttentionFa2WGSL(variant) }),
			entryPoint: "main",
		},
	});
	return {
		variant,
		blockQ: PREFILL_FA2_BQ,
		blockK: variant === "f16_bk32" ? PREFILL_FA2_BK_LARGE : PREFILL_FA2_BK_COMPACT,
		attention,
	};
}

// ------------------------------------------------------------------ 5. Zero-Transpose Vectorized Q4_G64 Prefill GEMMs

export type Q4PrefillGemmVariant = "f16_bk64" | "f16_bk32" | "f32_bk16";

export interface Q4PrefillGemmDispatch {
	uniform: ArrayBuffer;
	wgX: number;
	wgY: number;
}

export interface Q4PrefillFusedAttnLayout {
	readonly starts: readonly [number, number, number, number, number, number, number, number];
	readonly rows: readonly [number, number, number, number, number, number, number, number];
	readonly totalRows: number;
}

export interface Q4PrefillFusedAttnCallConfig {
	layout: Q4PrefillFusedAttnLayout;
	cols: number;
	numTokens: number;
	/** vec4<f32> offset into X for blocks 0 (k) & 6 (kDyn); `numTokens * (cols / 4)` for `[3, T, H]`, or `0` when shared. */
	xSlot1OffVec4: number;
	/** vec4<f32> offset into X for blocks 1 (v) & 7 (vDyn); `2 * numTokens * (cols / 4)` for `[3, T, H]`, or `0` when shared. */
	xSlot2OffVec4: number;
	/** f32 element offsets for `[k, v, q, gate, r, sink, kDyn, vDyn]` (blocks 0..1 -> KvStageOut, 2..7 -> QgrsOut). */
	outOffsetsF32: readonly [number, number, number, number, number, number, number, number];
}

export type Q4SmallTShXTileTokens = 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8;

export const Q4_SMALL_T_LANES_PER_ROW = 4;
export const Q4_SMALL_T_SHX_ROWS_PER_WG = 32;

export interface Q4PrefillGemmPipelines {
	readonly variant: Q4PrefillGemmVariant;
	readonly usesFixedSubgroups32: boolean;
	readonly blockM: number;
	readonly blockN: number;
	readonly blockK: number;
	readonly gemm: GPUComputePipeline;
	readonly gemmAdd: GPUComputePipeline;
	readonly fusedAttnGemm: GPUComputePipeline;
	/** Lazily compiled shared-X small-T Q4_G64 GEMM pipelines for `T = 1..8` (`32` rows/WG). */
	readonly smallTGemmShX1: GPUComputePipeline;
	readonly smallTGemmShX2: GPUComputePipeline;
	readonly smallTGemmShX3: GPUComputePipeline;
	readonly smallTGemmShX4: GPUComputePipeline;
	readonly smallTGemmShX5: GPUComputePipeline;
	readonly smallTGemmShX6: GPUComputePipeline;
	readonly smallTGemmShX7: GPUComputePipeline;
	readonly smallTGemmShX8: GPUComputePipeline;
	/** Lazily compiled shared-X small-T 6/8-way fused attention Q4_G64 GEMM pipelines for `T = 1..8`. */
	readonly smallTFusedAttnShX1: GPUComputePipeline;
	readonly smallTFusedAttnShX2: GPUComputePipeline;
	readonly smallTFusedAttnShX3: GPUComputePipeline;
	readonly smallTFusedAttnShX4: GPUComputePipeline;
	readonly smallTFusedAttnShX5: GPUComputePipeline;
	readonly smallTFusedAttnShX6: GPUComputePipeline;
	readonly smallTFusedAttnShX7: GPUComputePipeline;
	readonly smallTFusedAttnShX8: GPUComputePipeline;
}

export interface Q4PrefillGemmOptions {
	/** Use workgroup reductions for small batches even when the device supports subgroups. */
	forceWorkgroupFallback?: boolean;
	variant?: Q4PrefillGemmVariant;
	/** Force pure-f32 WebGPU 1.0 kernels even when `shader-f16` is available (1.2e-6 FP32 parity). */
	forceF32?: boolean;
}

/** Uniform buffer (16 B) matching `specQ4GemmWGSL`: `{ rows, cols, numTokens, softcap }`. */
export function q4PrefillGemmParams(rows: number, cols: number, numTokens: number, softcap = 0): ArrayBuffer {
	boundedPrefillInt("rows", rows, 1, 65535 * Q4_PREFILL_BM);
	boundedPrefillInt("cols", cols, 64, 0xffffff);
	if (cols % 64 !== 0) throw new RangeError(`q4PrefillGemm cols (${cols}) must be divisible by 64`);
	boundedPrefillInt("numTokens", numTokens, 1, 65535 * Q4_PREFILL_BN);
	if (!Number.isFinite(softcap) || softcap < 0) {
		throw new RangeError(`q4PrefillGemm softcap (${softcap}) must be finite and >= 0`);
	}
	const buf = new ArrayBuffer(16);
	new Uint32Array(buf, 0, 3).set([rows, cols, numTokens]);
	new Float32Array(buf, 12, 1)[0] = softcap;
	return buf;
}

/** Build uniform buffer (16 B) and 2D dispatch geometry for `q4PrefillGemmWGSL`. */
export function q4PrefillGemmDispatch(
	rows: number,
	cols: number,
	numTokens: number,
	softcap = 0,
): Q4PrefillGemmDispatch {
	const uniform = q4PrefillGemmParams(rows, cols, numTokens, softcap);
	const wgX = Math.ceil(rows / Q4_PREFILL_BM);
	const wgY = Math.ceil(numTokens / Q4_PREFILL_BN);
	if (wgX > 65535 || wgY > 65535) {
		throw new RangeError(`q4PrefillGemm dispatch (${wgX}, ${wgY}) exceeds WebGPU limit 65535`);
	}
	return { uniform, wgX, wgY };
}

/**
 * Build uniform buffer (144 B) and 2D dispatch geometry for `q4PrefillFusedAttnGemmWGSL`.
 * Assigns each non-empty block `[k, v, q, gate, r, sink, kDyn, vDyn]` its own contiguous range of
 * 64-row workgroups so every workgroup has uniform `xBase` / output target with zero cross-block bleed.
 */
export function q4PrefillFusedAttnDispatch(cfg: Q4PrefillFusedAttnCallConfig): Q4PrefillGemmDispatch {
	boundedPrefillInt("cols", cfg.cols, 64, 0xffffff);
	if (cfg.cols % 64 !== 0) throw new RangeError(`q4PrefillFusedAttn cols (${cfg.cols}) must be divisible by 64`);
	boundedPrefillInt("numTokens", cfg.numTokens, 1, 65535 * Q4_PREFILL_BN);
	boundedPrefillInt("xSlot1OffVec4", cfg.xSlot1OffVec4, 0, 0xffffffff);
	boundedPrefillInt("xSlot2OffVec4", cfg.xSlot2OffVec4, 0, 0xffffffff);
	const wgStarts = new Uint32Array(8);
	let wgX = 0;
	for (let b = 0; b < 8; b++) {
		const r = cfg.layout.rows[b]!;
		boundedPrefillInt(`layout.rows[${b}]`, r, 0, 0xffffff);
		boundedPrefillInt(`layout.starts[${b}]`, cfg.layout.starts[b]!, 0, 0xffffffff);
		boundedPrefillInt(`outOffsetsF32[${b}]`, cfg.outOffsetsF32[b]!, 0, 0xffffffff);
		wgStarts[b] = wgX;
		if (r > 0) wgX += Math.ceil(r / Q4_PREFILL_BM);
	}
	if (wgX < 1 || wgX > 65535) throw new RangeError(`q4PrefillFusedAttn wgX (${wgX}) must be in 1..65535`);
	const wgY = Math.ceil(cfg.numTokens / Q4_PREFILL_BN);
	if (wgY > 65535) throw new RangeError(`q4PrefillFusedAttn wgY (${wgY}) exceeds 65535`);
	const buf = new ArrayBuffer(144); // 9 x vec4<u32>
	new Uint32Array(buf).set([
		cfg.numTokens, cfg.cols, cfg.xSlot1OffVec4, cfg.xSlot2OffVec4,
		cfg.layout.starts[0], cfg.layout.starts[1], cfg.layout.starts[2], cfg.layout.starts[3],
		cfg.layout.starts[4], cfg.layout.starts[5], cfg.layout.starts[6], cfg.layout.starts[7],
		cfg.layout.rows[0], cfg.layout.rows[1], cfg.layout.rows[2], cfg.layout.rows[3],
		cfg.layout.rows[4], cfg.layout.rows[5], cfg.layout.rows[6], cfg.layout.rows[7],
		cfg.outOffsetsF32[0], cfg.outOffsetsF32[1], cfg.outOffsetsF32[2], cfg.outOffsetsF32[3],
		cfg.outOffsetsF32[4], cfg.outOffsetsF32[5], cfg.outOffsetsF32[6], cfg.outOffsetsF32[7],
		wgStarts[0]!, wgStarts[1]!, wgStarts[2]!, wgStarts[3]!,
		wgStarts[4]!, wgStarts[5]!, wgStarts[6]!, wgStarts[7]!,
	]);
	return { uniform: buf, wgX, wgY };
}

/**
 * Zero-transpose vectorized Q4_G64 prefill dense GEMM (`BM=64, BN=32`, `@workgroup_size(16, 8, 1)` = 128 threads):
 *   - Operates directly on unmodified `InklingSpecEngine` `Q4Lo4` + `Q4Meta` buffers (zero repacking).
 *   - `"f16_bk64"`: `shader-f16` `vec4<f16>` staging (`BK=64` = 1 full Q4_G64 group, 12.75 KiB smem <= 16 KiB,
 *     4x fewer `Q4Meta` reads & 2x fewer barriers vs `f16_bk32`, 2x unrolled widened FP32 `dot()`, 0-ULP bit-exact vs `f16_bk32`).
 *   - `"f16_bk32"`: `shader-f16` `vec4<f16>` staging (`BK=32`, 6.75 KiB smem, FP32 accumulators).
 *   - `"f32_bk16"`: pure WebGPU 1.0 `vec4<f32>` staging (`BK=16`, 7.50 KiB smem, ~1.2e-6 FP32 parity).
 *   - Supports optional `softcap` (`p.softcap > 0`) and fused `addResidual`. Storage buffers: 4.
 */
export function q4PrefillGemmWGSL(variant: Q4PrefillGemmVariant = "f16_bk32", addResidual = false): string {
	const isBk64 = variant === "f16_bk64";
	const useF16 = isBk64 || variant === "f16_bk32";
	const BM = Q4_PREFILL_BM;
	const BN = Q4_PREFILL_BN;
	const BK = isBk64 ? Q4_PREFILL_BK_F16_64 : useF16 ? Q4_PREFILL_BK_F16 : Q4_PREFILL_BK_F32;
	const WG_X = 16;
	const WG_Y = 8;
	const nThreads = WG_X * WG_Y; // 128
	const k4Steps = BK / 4; // 16 for f16_bk64, 8 for f16_bk32, 4 for f32_bk16
	const STR = k4Steps + 1; // 17, 9, or 5 (odd stride eliminates bank conflicts)
	const smType = useF16 ? "vec4<f16>" : "vec4<f32>";
	const wU32Total = BM * (BK / 8); // 512 for BK=64, 256 for BK=32, 128 for BK=16
	const wIters = wU32Total / nThreads; // 4, 2, or 1
	const wShift = BK === 32 ? 2 : 1;
	const wMask = BK === 32 ? 3 : 1;
	const xVec4Total = BN * k4Steps; // 512 for BK=64, 256 for BK=32, 128 for BK=16
	const xIters = xVec4Total / nThreads; // 4, 2, or 1
	const xShift = isBk64 ? 4 : BK === 32 ? 3 : 2;
	const xMask = k4Steps - 1;
	const toSm = (v: string) => (useF16 ? `vec4<f16>(clamp(${v}, vec4<f32>(-65504.0), vec4<f32>(65504.0)))` : v);
	const fromSm = (v: string) => (useF16 ? `vec4<f32>(${v})` : v);

	const loadW = isBk64
		? `\t\t{
			let wRow = tid >> 1u;
			let wHalf = tid & 1u;
			let gRow = mBase + wRow;
			let smWBase = wRow * ${STR}u + wHalf * 8u;
			if (gRow < p.rows) {
				let mIdx = gRow * groupsPerRow + g;
				let sb = unpack2x16float(Q4Meta[mIdx]);
				let sc = sb.x * SCALE15;
				let b0 = vec4<f32>(sb.y);
				let loBase = mIdx * 8u + wHalf * 4u;
				${[0, 1, 2, 3]
					.map(
						(j) =>
							`{ let lo = Q4Lo4[loBase + ${j}u]; smW[smWBase + ${j * 2}u] = ${toSm("unpack4x8unorm(lo & 0x0f0f0f0fu) * sc + b0")}; smW[smWBase + ${j * 2 + 1}u] = ${toSm("unpack4x8unorm((lo >> 4u) & 0x0f0f0f0fu) * sc + b0")}; }`,
					)
					.join("\n\t\t\t\t")}
			} else {
				for (var j = 0u; j < 8u; j++) { smW[smWBase + j] = vec4<f16>(0.0); }
			}
		}`
		: Array.from({ length: wIters }, (_, it) => `\t\t{
			let idx = tid + ${it * nThreads}u;
			let wRow = idx >> ${wShift}u;
			let wSub = idx & ${wMask}u;
			let gRow = mBase + wRow;
			var wA = vec4<f32>(0.0); var wB = vec4<f32>(0.0);
			if (gRow < p.rows) {
				let mIdx = gRow * groupsPerRow + g;
				let sb = unpack2x16float(Q4Meta[mIdx]);
				let sc = sb.x * SCALE15;
				let lo = Q4Lo4[mIdx * 8u + pInGrpBase + wSub];
				wA = unpack4x8unorm(lo & 0x0f0f0f0fu) * sc + vec4<f32>(sb.y);
				wB = unpack4x8unorm((lo >> 4u) & 0x0f0f0f0fu) * sc + vec4<f32>(sb.y);
			}
			smW[wRow * ${STR}u + wSub * 2u] = ${toSm("wA")};
			smW[wRow * ${STR}u + wSub * 2u + 1u] = ${toSm("wB")};
		}`).join("\n");

	const loadX = Array.from({ length: xIters }, (_, it) => `\t\t{
			let idx = tid + ${it * nThreads}u;
			let lt = idx >> ${xShift}u;
			let lc4 = idx & ${xMask}u;
			let gt = nBase + lt;
			var xv = vec4<f32>(0.0);
			if (gt < p.numTokens) { xv = X[gt * cols4 + k4Base + lc4]; }
			smX[lt * ${STR}u + lc4] = ${toSm("xv")};
		}`).join("\n");

	const innerDot = isBk64
		? `\t\tfor (var k4 = 0u; k4 < ${k4Steps}u; k4 += 2u) {
			{
				let w0 = ${fromSm("smW[wb0 + k4]")}; let w1 = ${fromSm("smW[wb1 + k4]")};
				let w2 = ${fromSm("smW[wb2 + k4]")}; let w3 = ${fromSm("smW[wb3 + k4]")};
				let x0 = ${fromSm("smX[xb0 + k4]")}; let x1 = ${fromSm("smX[xb1 + k4]")};
				let x2 = ${fromSm("smX[xb2 + k4]")}; let x3 = ${fromSm("smX[xb3 + k4]")};
				a0 += vec4<f32>(dot(w0, x0), dot(w1, x0), dot(w2, x0), dot(w3, x0));
				a1 += vec4<f32>(dot(w0, x1), dot(w1, x1), dot(w2, x1), dot(w3, x1));
				a2 += vec4<f32>(dot(w0, x2), dot(w1, x2), dot(w2, x2), dot(w3, x2));
				a3 += vec4<f32>(dot(w0, x3), dot(w1, x3), dot(w2, x3), dot(w3, x3));
			}
			{
				let k4b = k4 + 1u;
				let w0 = ${fromSm("smW[wb0 + k4b]")}; let w1 = ${fromSm("smW[wb1 + k4b]")};
				let w2 = ${fromSm("smW[wb2 + k4b]")}; let w3 = ${fromSm("smW[wb3 + k4b]")};
				let x0 = ${fromSm("smX[xb0 + k4b]")}; let x1 = ${fromSm("smX[xb1 + k4b]")};
				let x2 = ${fromSm("smX[xb2 + k4b]")}; let x3 = ${fromSm("smX[xb3 + k4b]")};
				a0 += vec4<f32>(dot(w0, x0), dot(w1, x0), dot(w2, x0), dot(w3, x0));
				a1 += vec4<f32>(dot(w0, x1), dot(w1, x1), dot(w2, x1), dot(w3, x1));
				a2 += vec4<f32>(dot(w0, x2), dot(w1, x2), dot(w2, x2), dot(w3, x2));
				a3 += vec4<f32>(dot(w0, x3), dot(w1, x3), dot(w2, x3), dot(w3, x3));
			}
		}`
		: `\t\tfor (var k4 = 0u; k4 < ${k4Steps}u; k4++) {
			let w0 = ${fromSm("smW[wb0 + k4]")}; let w1 = ${fromSm("smW[wb1 + k4]")};
			let w2 = ${fromSm("smW[wb2 + k4]")}; let w3 = ${fromSm("smW[wb3 + k4]")};
			let x0 = ${fromSm("smX[xb0 + k4]")}; let x1 = ${fromSm("smX[xb1 + k4]")};
			let x2 = ${fromSm("smX[xb2 + k4]")}; let x3 = ${fromSm("smX[xb3 + k4]")};
			a0 += vec4<f32>(dot(w0, x0), dot(w1, x0), dot(w2, x0), dot(w3, x0));
			a1 += vec4<f32>(dot(w0, x1), dot(w1, x1), dot(w2, x1), dot(w3, x1));
			a2 += vec4<f32>(dot(w0, x2), dot(w1, x2), dot(w2, x2), dot(w3, x2));
			a3 += vec4<f32>(dot(w0, x3), dot(w1, x3), dot(w2, x3), dot(w3, x3));
		}`;

	const storeElem = (rVar: string, valExpr: string) =>
		addResidual
			? `if (${rVar} < p.rows) { let yi = gt * p.rows + ${rVar}; Y[yi] = Y[yi] + ${valExpr}; }`
			: `if (${rVar} < p.rows) { Y[gt * p.rows + ${rVar}] = ${valExpr}; }`;

	return /* wgsl */ `${useF16 ? "enable f16;\n" : ""}const SCALE15: f32 = 17.0;
struct Q4PrefillParams { rows: u32, cols: u32, numTokens: u32, softcap: f32 }
@group(0) @binding(0) var<uniform> p: Q4PrefillParams;
@group(0) @binding(1) var<storage, read> Q4Lo4: array<u32>;
@group(0) @binding(2) var<storage, read> Q4Meta: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;

var<workgroup> smW: array<${smType}, ${BM * STR}>;
var<workgroup> smX: array<${smType}, ${BN * STR}>;

@compute @workgroup_size(${WG_X}, ${WG_Y}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let tx = lid.x; let ty = lid.y; let tid = ty * ${WG_X}u + tx;
	let mBase = wg.x * ${BM}u; let nBase = wg.y * ${BN}u;
	let groupsPerRow = p.cols >> 6u; let cols4 = p.cols >> 2u;

	var a0 = vec4<f32>(0.0); var a1 = vec4<f32>(0.0); var a2 = vec4<f32>(0.0); var a3 = vec4<f32>(0.0);
	let wb0 = (tx * 4u + 0u) * ${STR}u; let wb1 = (tx * 4u + 1u) * ${STR}u;
	let wb2 = (tx * 4u + 2u) * ${STR}u; let wb3 = (tx * 4u + 3u) * ${STR}u;
	let xb0 = (ty * 4u + 0u) * ${STR}u; let xb1 = (ty * 4u + 1u) * ${STR}u;
	let xb2 = (ty * 4u + 2u) * ${STR}u; let xb3 = (ty * 4u + 3u) * ${STR}u;

	for (var k0 = 0u; k0 < p.cols; k0 += ${BK}u) {
		let g = k0 >> 6u;
		${isBk64 ? "" : "let pInGrpBase = (k0 & 63u) >> 3u;\n\t\t"}let k4Base = k0 >> 2u;
${loadW}
${loadX}
		workgroupBarrier();

${innerDot}
		workgroupBarrier();
	}

	let hasCap = p.softcap > 0.0;
	let r0 = mBase + tx * 4u; let r1 = r0 + 1u; let r2 = r0 + 2u; let r3 = r0 + 3u;
	for (var ni = 0u; ni < 4u; ni++) {
		let gt = nBase + ty * 4u + ni;
		if (gt < p.numTokens) {
			var av = a0;
			if (ni == 1u) { av = a1; } else if (ni == 2u) { av = a2; } else if (ni == 3u) { av = a3; }
			if (hasCap) { av = p.softcap * tanh(clamp(av / p.softcap, vec4<f32>(-20.0), vec4<f32>(20.0))); }
			${storeElem("r0", "av.x")}
			${storeElem("r1", "av.y")}
			${storeElem("r2", "av.z")}
			${storeElem("r3", "av.w")}
		}
	}
}`;
}

/**
 * Zero-transpose vectorized 6/8-way fused attention Q4_G64 prefill GEMM (`BM=64, BN=32`, 128 threads):
 *   - Drop-in wide-T companion to `specFusedAttnGemmWGSL("q4", K)`, reading `[3, T, H]` (or shared `[T, H]`)
 *     from `X` and writing `[k, v]` to `KvStageOut` and `[q, gate, r, sink (, kDyn, vDyn)]` to `QgrsOut`.
 *   - Uses per-block cumulative WG starts (`w03`/`w47`) so every workgroup belongs to exactly one block
 *     with uniform `xBase` and zero cross-block bleed even on non-64-aligned blocks (`sink=24, kDyn=32, vDyn=32`).
 *   - Storage buffers: 5 (`Q4Lo4`, `Q4Meta`, `X`, `KvStageOut`, `QgrsOut`).
 */
export function q4PrefillFusedAttnGemmWGSL(variant: Q4PrefillGemmVariant = "f16_bk32"): string {
	const isBk64 = variant === "f16_bk64";
	const useF16 = isBk64 || variant === "f16_bk32";
	const BM = Q4_PREFILL_BM;
	const BN = Q4_PREFILL_BN;
	const BK = isBk64 ? Q4_PREFILL_BK_F16_64 : useF16 ? Q4_PREFILL_BK_F16 : Q4_PREFILL_BK_F32;
	const WG_X = 16;
	const WG_Y = 8;
	const nThreads = WG_X * WG_Y;
	const k4Steps = BK / 4;
	const STR = k4Steps + 1;
	const smType = useF16 ? "vec4<f16>" : "vec4<f32>";
	const wU32Total = BM * (BK / 8);
	const wIters = wU32Total / nThreads;
	const wShift = BK === 32 ? 2 : 1;
	const wMask = BK === 32 ? 3 : 1;
	const xVec4Total = BN * k4Steps;
	const xIters = xVec4Total / nThreads;
	const xShift = isBk64 ? 4 : BK === 32 ? 3 : 2;
	const xMask = k4Steps - 1;
	const toSm = (v: string) => (useF16 ? `vec4<f16>(clamp(${v}, vec4<f32>(-65504.0), vec4<f32>(65504.0)))` : v);
	const fromSm = (v: string) => (useF16 ? `vec4<f32>(${v})` : v);

	const loadW = isBk64
		? `\t\t{
			let wRow = tid >> 1u;
			let wHalf = tid & 1u;
			let rLocal = localMBase + wRow;
			let smWBase = wRow * ${STR}u + wHalf * 8u;
			if (rLocal < bRows) {
				let mIdx = (bStart + rLocal) * groupsPerRow + g;
				let sb = unpack2x16float(Q4Meta[mIdx]);
				let sc = sb.x * SCALE15;
				let b0 = vec4<f32>(sb.y);
				let loBase = mIdx * 8u + wHalf * 4u;
				${[0, 1, 2, 3]
					.map(
						(j) =>
							`{ let lo = Q4Lo4[loBase + ${j}u]; smW[smWBase + ${j * 2}u] = ${toSm("unpack4x8unorm(lo & 0x0f0f0f0fu) * sc + b0")}; smW[smWBase + ${j * 2 + 1}u] = ${toSm("unpack4x8unorm((lo >> 4u) & 0x0f0f0f0fu) * sc + b0")}; }`,
					)
					.join("\n\t\t\t\t")}
			} else {
				for (var j = 0u; j < 8u; j++) { smW[smWBase + j] = vec4<f16>(0.0); }
			}
		}`
		: Array.from({ length: wIters }, (_, it) => `\t\t{
			let idx = tid + ${it * nThreads}u;
			let wRow = idx >> ${wShift}u;
			let wSub = idx & ${wMask}u;
			let rLocal = localMBase + wRow;
			var wA = vec4<f32>(0.0); var wB = vec4<f32>(0.0);
			if (rLocal < bRows) {
				let mIdx = (bStart + rLocal) * groupsPerRow + g;
				let sb = unpack2x16float(Q4Meta[mIdx]);
				let sc = sb.x * SCALE15;
				let lo = Q4Lo4[mIdx * 8u + pInGrpBase + wSub];
				wA = unpack4x8unorm(lo & 0x0f0f0f0fu) * sc + vec4<f32>(sb.y);
				wB = unpack4x8unorm((lo >> 4u) & 0x0f0f0f0fu) * sc + vec4<f32>(sb.y);
			}
			smW[wRow * ${STR}u + wSub * 2u] = ${toSm("wA")};
			smW[wRow * ${STR}u + wSub * 2u + 1u] = ${toSm("wB")};
		}`).join("\n");

	const loadX = Array.from({ length: xIters }, (_, it) => `\t\t{
			let idx = tid + ${it * nThreads}u;
			let lt = idx >> ${xShift}u;
			let lc4 = idx & ${xMask}u;
			let gt = nBase + lt;
			var xv = vec4<f32>(0.0);
			if (gt < numTokens) { xv = X[xBase + gt * cols4 + k4Base + lc4]; }
			smX[lt * ${STR}u + lc4] = ${toSm("xv")};
		}`).join("\n");

	const innerDot = isBk64
		? `\t\tfor (var k4 = 0u; k4 < ${k4Steps}u; k4 += 2u) {
			{
				let w0 = ${fromSm("smW[wb0 + k4]")}; let w1 = ${fromSm("smW[wb1 + k4]")};
				let w2 = ${fromSm("smW[wb2 + k4]")}; let w3 = ${fromSm("smW[wb3 + k4]")};
				let x0 = ${fromSm("smX[xb0 + k4]")}; let x1 = ${fromSm("smX[xb1 + k4]")};
				let x2 = ${fromSm("smX[xb2 + k4]")}; let x3 = ${fromSm("smX[xb3 + k4]")};
				a0 += vec4<f32>(dot(w0, x0), dot(w1, x0), dot(w2, x0), dot(w3, x0));
				a1 += vec4<f32>(dot(w0, x1), dot(w1, x1), dot(w2, x1), dot(w3, x1));
				a2 += vec4<f32>(dot(w0, x2), dot(w1, x2), dot(w2, x2), dot(w3, x2));
				a3 += vec4<f32>(dot(w0, x3), dot(w1, x3), dot(w2, x3), dot(w3, x3));
			}
			{
				let k4b = k4 + 1u;
				let w0 = ${fromSm("smW[wb0 + k4b]")}; let w1 = ${fromSm("smW[wb1 + k4b]")};
				let w2 = ${fromSm("smW[wb2 + k4b]")}; let w3 = ${fromSm("smW[wb3 + k4b]")};
				let x0 = ${fromSm("smX[xb0 + k4b]")}; let x1 = ${fromSm("smX[xb1 + k4b]")};
				let x2 = ${fromSm("smX[xb2 + k4b]")}; let x3 = ${fromSm("smX[xb3 + k4b]")};
				a0 += vec4<f32>(dot(w0, x0), dot(w1, x0), dot(w2, x0), dot(w3, x0));
				a1 += vec4<f32>(dot(w0, x1), dot(w1, x1), dot(w2, x1), dot(w3, x1));
				a2 += vec4<f32>(dot(w0, x2), dot(w1, x2), dot(w2, x2), dot(w3, x2));
				a3 += vec4<f32>(dot(w0, x3), dot(w1, x3), dot(w2, x3), dot(w3, x3));
			}
		}`
		: `\t\tfor (var k4 = 0u; k4 < ${k4Steps}u; k4++) {
			let w0 = ${fromSm("smW[wb0 + k4]")}; let w1 = ${fromSm("smW[wb1 + k4]")};
			let w2 = ${fromSm("smW[wb2 + k4]")}; let w3 = ${fromSm("smW[wb3 + k4]")};
			let x0 = ${fromSm("smX[xb0 + k4]")}; let x1 = ${fromSm("smX[xb1 + k4]")};
			let x2 = ${fromSm("smX[xb2 + k4]")}; let x3 = ${fromSm("smX[xb3 + k4]")};
			a0 += vec4<f32>(dot(w0, x0), dot(w1, x0), dot(w2, x0), dot(w3, x0));
			a1 += vec4<f32>(dot(w0, x1), dot(w1, x1), dot(w2, x1), dot(w3, x1));
			a2 += vec4<f32>(dot(w0, x2), dot(w1, x2), dot(w2, x2), dot(w3, x2));
			a3 += vec4<f32>(dot(w0, x3), dot(w1, x3), dot(w2, x3), dot(w3, x3));
		}`;

	return /* wgsl */ `${useF16 ? "enable f16;\n" : ""}const SCALE15: f32 = 17.0;
struct Q4PrefillFusedAttnParams {
	dims: vec4<u32>, // (numTokens, cols, xSlot1OffVec4, xSlot2OffVec4)
	s03: vec4<u32>,  // row starts [k, v, q, gate]
	s47: vec4<u32>,  // row starts [r, sink, kDyn, vDyn]
	n03: vec4<u32>,  // rows       [k, v, q, gate]
	n47: vec4<u32>,  // rows       [r, sink, kDyn, vDyn]
	o03: vec4<u32>,  // outOff f32 [k, v, q, gate]
	o47: vec4<u32>,  // outOff f32 [r, sink, kDyn, vDyn]
	w03: vec4<u32>,  // wg starts  [k, v, q, gate]
	w47: vec4<u32>,  // wg starts  [r, sink, kDyn, vDyn]
}
@group(0) @binding(0) var<uniform> p: Q4PrefillFusedAttnParams;
@group(0) @binding(1) var<storage, read> Q4Lo4: array<u32>;
@group(0) @binding(2) var<storage, read> Q4Meta: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> KvStageOut: array<f32>;
@group(0) @binding(5) var<storage, read_write> QgrsOut: array<f32>;

var<workgroup> smW: array<${smType}, ${BM * STR}>;
var<workgroup> smX: array<${smType}, ${BN * STR}>;

@compute @workgroup_size(${WG_X}, ${WG_Y}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let tx = lid.x; let ty = lid.y; let tid = ty * ${WG_X}u + tx;
	let numTokens = p.dims.x;
	let cols = p.dims.y;
	let groupsPerRow = cols >> 6u;
	let cols4 = cols >> 2u;

	var blk = 0u;
	var bStart = 0u;
	var bRows = 0u;
	var outOff = 0u;
	var bWgStart = 0u;
	var xBase = 0u;
	if (p.n03.x > 0u && wg.x >= p.w03.x) { blk = 0u; bStart = p.s03.x; bRows = p.n03.x; outOff = p.o03.x; bWgStart = p.w03.x; xBase = p.dims.z; }
	if (p.n03.y > 0u && wg.x >= p.w03.y) { blk = 1u; bStart = p.s03.y; bRows = p.n03.y; outOff = p.o03.y; bWgStart = p.w03.y; xBase = p.dims.w; }
	if (p.n03.z > 0u && wg.x >= p.w03.z) { blk = 2u; bStart = p.s03.z; bRows = p.n03.z; outOff = p.o03.z; bWgStart = p.w03.z; xBase = 0u; }
	if (p.n03.w > 0u && wg.x >= p.w03.w) { blk = 3u; bStart = p.s03.w; bRows = p.n03.w; outOff = p.o03.w; bWgStart = p.w03.w; xBase = 0u; }
	if (p.n47.x > 0u && wg.x >= p.w47.x) { blk = 4u; bStart = p.s47.x; bRows = p.n47.x; outOff = p.o47.x; bWgStart = p.w47.x; xBase = 0u; }
	if (p.n47.y > 0u && wg.x >= p.w47.y) { blk = 5u; bStart = p.s47.y; bRows = p.n47.y; outOff = p.o47.y; bWgStart = p.w47.y; xBase = 0u; }
	if (p.n47.z > 0u && wg.x >= p.w47.z) { blk = 6u; bStart = p.s47.z; bRows = p.n47.z; outOff = p.o47.z; bWgStart = p.w47.z; xBase = p.dims.z; }
	if (p.n47.w > 0u && wg.x >= p.w47.w) { blk = 7u; bStart = p.s47.w; bRows = p.n47.w; outOff = p.o47.w; bWgStart = p.w47.w; xBase = p.dims.w; }
	if (bRows == 0u) { return; }

	let isKv = blk < 2u;
	let localMBase = (wg.x - bWgStart) * ${BM}u;
	if (localMBase >= bRows) { return; }
	let nBase = wg.y * ${BN}u;

	var a0 = vec4<f32>(0.0); var a1 = vec4<f32>(0.0); var a2 = vec4<f32>(0.0); var a3 = vec4<f32>(0.0);
	let wb0 = (tx * 4u + 0u) * ${STR}u; let wb1 = (tx * 4u + 1u) * ${STR}u;
	let wb2 = (tx * 4u + 2u) * ${STR}u; let wb3 = (tx * 4u + 3u) * ${STR}u;
	let xb0 = (ty * 4u + 0u) * ${STR}u; let xb1 = (ty * 4u + 1u) * ${STR}u;
	let xb2 = (ty * 4u + 2u) * ${STR}u; let xb3 = (ty * 4u + 3u) * ${STR}u;

	for (var k0 = 0u; k0 < cols; k0 += ${BK}u) {
		let g = k0 >> 6u;
		${isBk64 ? "" : "let pInGrpBase = (k0 & 63u) >> 3u;\n\t\t"}let k4Base = k0 >> 2u;
${loadW}
${loadX}
		workgroupBarrier();

${innerDot}
		workgroupBarrier();
	}

	let r0 = localMBase + tx * 4u; let r1 = r0 + 1u; let r2 = r0 + 2u; let r3 = r0 + 3u;
	for (var ni = 0u; ni < 4u; ni++) {
		let gt = nBase + ty * 4u + ni;
		if (gt < numTokens) {
			var av = a0;
			if (ni == 1u) { av = a1; } else if (ni == 2u) { av = a2; } else if (ni == 3u) { av = a3; }
			let yBase = outOff + gt * bRows;
			if (isKv) {
				if (r0 < bRows) { KvStageOut[yBase + r0] = av.x; }
				if (r1 < bRows) { KvStageOut[yBase + r1] = av.y; }
				if (r2 < bRows) { KvStageOut[yBase + r2] = av.z; }
				if (r3 < bRows) { KvStageOut[yBase + r3] = av.w; }
			} else {
				if (r0 < bRows) { QgrsOut[yBase + r0] = av.x; }
				if (r1 < bRows) { QgrsOut[yBase + r1] = av.y; }
				if (r2 < bRows) { QgrsOut[yBase + r2] = av.z; }
				if (r3 < bRows) { QgrsOut[yBase + r3] = av.w; }
			}
		}
	}
}`;
}

function validateQ4SmallTShXTileTokens(tileTokens: number): asserts tileTokens is Q4SmallTShXTileTokens {
	if (!Number.isInteger(tileTokens) || tileTokens < 1 || tileTokens > 8) {
		throw new RangeError(`q4PrefillSmallTShX tileTokens (${tileTokens}) must be an integer in 1..8`);
	}
}

function q4SmallTShXGroupsPerBlock(tileTokens: Q4SmallTShXTileTokens, useF16: boolean): 1 | 2 | 4 {
	// G=4 for T=1..6 halves outer barriers while keeping shX <= 3 KiB; G=2 for T=7..8 keeps shX <= 2 KiB for higher M1 occupancy (<= 3,976 B total wg storage).
	if (useF16) return tileTokens >= 7 ? 2 : 4;
	return tileTokens <= 4 ? 2 : 1;
}

/** Build uniform buffer (16 B) and 2D dispatch geometry for `q4PrefillSmallTShXGemmWGSL`. */
export function q4PrefillSmallTShXGemmDispatch(
	rows: number,
	cols: number,
	numTokens: number,
	tileTokens: Q4SmallTShXTileTokens,
	softcap = 0,
): Q4PrefillGemmDispatch {
	validateQ4SmallTShXTileTokens(tileTokens);
	const f32Cap = Math.fround(softcap);
	if (!Number.isFinite(f32Cap) || (softcap > 0 && f32Cap === 0)) {
		throw new RangeError(`q4PrefillSmallTShXGemm softcap (${softcap}) is outside the f32 range`);
	}
	const uniform = q4PrefillGemmParams(rows, cols, numTokens, softcap);
	const wgX = Math.ceil(rows / Q4_SMALL_T_SHX_ROWS_PER_WG);
	const wgY = Math.ceil(numTokens / tileTokens);
	if (wgX > 65535 || wgY > 65535) {
		throw new RangeError(`q4PrefillSmallTShXGemm dispatch (${wgX}, ${wgY}) exceeds WebGPU limit 65535`);
	}
	return { uniform, wgX, wgY };
}

/** Build uniform buffer (144 B) and 2D dispatch geometry for `q4PrefillSmallTShXFusedAttnWGSL`. */
export function q4PrefillSmallTShXFusedAttnDispatch(
	cfg: Q4PrefillFusedAttnCallConfig,
	tileTokens: Q4SmallTShXTileTokens,
): Q4PrefillGemmDispatch {
	validateQ4SmallTShXTileTokens(tileTokens);
	boundedPrefillInt("cols", cfg.cols, 64, 0xffffff);
	if (cfg.cols % 64 !== 0) throw new RangeError(`q4PrefillSmallTShXFusedAttn cols (${cfg.cols}) must be divisible by 64`);
	boundedPrefillInt("numTokens", cfg.numTokens, 1, 65535 * tileTokens);
	boundedPrefillInt("xSlot1OffVec4", cfg.xSlot1OffVec4, 0, 0xffffffff);
	boundedPrefillInt("xSlot2OffVec4", cfg.xSlot2OffVec4, 0, 0xffffffff);
	const wgStarts = new Uint32Array(8);
	let wgX = 0;
	for (let b = 0; b < 8; b++) {
		const r = cfg.layout.rows[b]!;
		boundedPrefillInt(`layout.rows[${b}]`, r, 0, 0xffffff);
		boundedPrefillInt(`layout.starts[${b}]`, cfg.layout.starts[b]!, 0, 0xffffffff);
		boundedPrefillInt(`outOffsetsF32[${b}]`, cfg.outOffsetsF32[b]!, 0, 0xffffffff);
		wgStarts[b] = wgX;
		if (r > 0) wgX += Math.ceil(r / Q4_SMALL_T_SHX_ROWS_PER_WG);
	}
	if (wgX < 1 || wgX > 65535) throw new RangeError(`q4PrefillSmallTShXFusedAttn wgX (${wgX}) must be in 1..65535`);
	const wgY = Math.ceil(cfg.numTokens / tileTokens);
	if (wgY > 65535) throw new RangeError(`q4PrefillSmallTShXFusedAttn wgY (${wgY}) exceeds WebGPU limit 65535`);
	const buf = new ArrayBuffer(144);
	new Uint32Array(buf).set([
		cfg.numTokens, cfg.cols, cfg.xSlot1OffVec4, cfg.xSlot2OffVec4,
		cfg.layout.starts[0], cfg.layout.starts[1], cfg.layout.starts[2], cfg.layout.starts[3],
		cfg.layout.starts[4], cfg.layout.starts[5], cfg.layout.starts[6], cfg.layout.starts[7],
		cfg.layout.rows[0], cfg.layout.rows[1], cfg.layout.rows[2], cfg.layout.rows[3],
		cfg.layout.rows[4], cfg.layout.rows[5], cfg.layout.rows[6], cfg.layout.rows[7],
		cfg.outOffsetsF32[0], cfg.outOffsetsF32[1], cfg.outOffsetsF32[2], cfg.outOffsetsF32[3],
		cfg.outOffsetsF32[4], cfg.outOffsetsF32[5], cfg.outOffsetsF32[6], cfg.outOffsetsF32[7],
		wgStarts[0]!, wgStarts[1]!, wgStarts[2]!, wgStarts[3]!,
		wgStarts[4]!, wgStarts[5]!, wgStarts[6]!, wgStarts[7]!,
	]);
	return { uniform: buf, wgX, wgY };
}

function emitQ4SmallTShXGroupLoop(
	tileTokens: Q4SmallTShXTileTokens,
	xBaseExpr: string,
	useF16: boolean,
	useSubgroups: boolean,
	fixedSubgroups32: boolean,
): string {
	const G = q4SmallTShXGroupsPerBlock(tileTokens, useF16);
	const wgThreads = Q4_SMALL_T_LANES_PER_ROW * Q4_SMALL_T_SHX_ROWS_PER_WG; // 128
	const vec4PerTokBlk = G * 16; // 16, 32, or 64
	const vec4Shift = G === 4 ? 6 : G === 2 ? 5 : 4;
	const vec4Mask = vec4PerTokBlk - 1;
	const chunksPerBlk = G * 4;
	const xItems = tileTokens * vec4PerTokBlk;
	const loadRounds = Math.ceil(xItems / wgThreads);
	const ts = Array.from({ length: tileTokens }, (_, i) => i);
	const gs = Array.from({ length: G }, (_, i) => i);
	const storeShX = useF16
		? "shX[i] = vec4<f16>(clamp(xv, vec4<f32>(-65504.0), vec4<f32>(65504.0)));"
		: "shX[i] = xv;";
	const readShX = (idx: string) => (useF16 ? `vec4<f32>(shX[${idx}])` : `shX[${idx}]`);

	const emitWgRound = (rnd: number) => {
		const baseOff = rnd * wgThreads;
		const fullRound = baseOff + wgThreads <= xItems;
		const iExpr = baseOff === 0 ? "tid" : `${baseOff}u + tid`;
		const guard = fullRound ? "" : `i < ${xItems}u && `;
		return [
			`\t\t{`,
			`\t\t\tlet i = ${iExpr};`,
			...(fullRound ? [] : [`\t\t\tif (i < ${xItems}u) {`]),
			`\t\t\tlet tk = i >> ${vec4Shift}u;`,
			`\t\t\tlet v = i & ${vec4Mask}u;`,
			`\t\t\tlet colV = g0Vec + v;`,
			`\t\t\tvar xv = vec4<f32>(0.0);`,
			`\t\t\tif (colV < cols4) {`,
			`\t\t\t\txv = X[${xBaseExpr}min(t0 + tk, lastTok) * cols4 + colV];`,
			`\t\t\t}`,
			`\t\t\t${storeShX}`,
			`\t\t\twgRed[tid] = dot(xv, vec4<f32>(1.0));`,
			...(fullRound ? [] : [`\t\t\t}`]),
			`\t\t\tworkgroupBarrier();`,
			`\t\t\tif (${guard}(tid & 3u) < 2u) {`,
			`\t\t\t\twgRed[tid] += wgRed[tid + 2u];`,
			`\t\t\t}`,
			`\t\t\tworkgroupBarrier();`,
			`\t\t\tif (${guard}(tid & 3u) == 0u) {`,
			`\t\t\t\tshXSum[i >> 2u] = wgRed[tid] + wgRed[tid + 1u];`,
			`\t\t\t}`,
			...(rnd + 1 < loadRounds ? [`\t\t\tworkgroupBarrier();`] : []),
			`\t\t}`,
		].join("\n");
	};
	const emitSgRound = (rnd: number) => {
		const baseOff = rnd * wgThreads;
		const fullRound = baseOff + wgThreads <= xItems;
		const iExpr = baseOff === 0 ? "tid" : `${baseOff}u + tid`;
		const guard = fullRound ? "" : `i < ${xItems}u && `;
		return [
			`\t\t\t{`,
			`\t\t\t\tlet i = ${iExpr};`,
			`\t\t\t\tvar s4 = 0.0;`,
			...(fullRound ? [] : [`\t\t\t\tif (i < ${xItems}u) {`]),
			`\t\t\t\tlet tk = i >> ${vec4Shift}u;`,
			`\t\t\t\tlet v = i & ${vec4Mask}u;`,
			`\t\t\t\tlet colV = g0Vec + v;`,
			`\t\t\t\tvar xv = vec4<f32>(0.0);`,
			`\t\t\t\tif (colV < cols4) {`,
			`\t\t\t\t\txv = X[${xBaseExpr}min(t0 + tk, lastTok) * cols4 + colV];`,
			`\t\t\t\t}`,
			`\t\t\t\t${storeShX}`,
			`\t\t\t\ts4 = dot(xv, vec4<f32>(1.0));`,
			...(fullRound ? [] : [`\t\t\t\t}`]),
			`\t\t\t\tlet s2 = s4 + subgroupShuffleXor(s4, 2u);`,
			`\t\t\t\tlet s1 = s2 + subgroupShuffleXor(s2, 1u);`,
			`\t\t\t\tif (${guard}(tid & 3u) == 0u) {`,
			`\t\t\t\t\tshXSum[i >> 2u] = s1;`,
			`\t\t\t\t}`,
			`\t\t\t}`,
		].join("\n");
	};
	const sgLoadAndSum = Array.from({ length: loadRounds }, (_, rnd) => emitSgRound(rnd)).join("\n");
	const wgLoadAndSum = Array.from({ length: loadRounds }, (_, rnd) => emitWgRound(rnd)).join("\n");
	const loadAndSum = fixedSubgroups32
		? sgLoadAndSum.split("\n").map((l) => (l.startsWith("\t") ? l.slice(1) : l)).join("\n")
		: useSubgroups
			? `\t\tif (fullSubgroups) {\n${sgLoadAndSum}\n\t\t} else {\n${wgLoadAndSum.split("\n").map((l) => "\t" + l).join("\n")}\n\t\t}`
			: wgLoadAndSum;

	const groupSteps = gs
		.map(
			(gi) => `\t\tif (g0 + ${gi}u < groupsPerRow) {
			let g = g0 + ${gi}u;
			let mIdx = m0 + g;
			let w = Q4Lo4[mIdx * 4u + lane];
			let w0 = w.x;
			let w1 = w.y;
${
	useF16
		? `\t\t\t// Exact 0-ULP IEEE-754 f16 bitcast unpack for 4-bit integers q in 0..15:
			// 0x6400 = 1024.0h (1 ULP = 1.0h), so bitcast<vec2<f16>>((w & 0x000f000fu) | 0x64006400u) - 1024.0h
			// produces bit-identical f16(q) without slow unpack4x8unorm on Metal-3.
			let pa0 = bitcast<vec2<f16>>((w0 & 0x000f000fu) | 0x64006400u) - biasH;
			let pa1 = bitcast<vec2<f16>>(((w0 >> 8u) & 0x000f000fu) | 0x64006400u) - biasH;
			let ua = vec4<f32>(vec4<f16>(pa0.x, pa1.x, pa0.y, pa1.y));
			let pb0 = bitcast<vec2<f16>>(((w0 >> 4u) & 0x000f000fu) | 0x64006400u) - biasH;
			let pb1 = bitcast<vec2<f16>>(((w0 >> 12u) & 0x000f000fu) | 0x64006400u) - biasH;
			let ub = vec4<f32>(vec4<f16>(pb0.x, pb1.x, pb0.y, pb1.y));
			let pc0 = bitcast<vec2<f16>>((w1 & 0x000f000fu) | 0x64006400u) - biasH;
			let pc1 = bitcast<vec2<f16>>(((w1 >> 8u) & 0x000f000fu) | 0x64006400u) - biasH;
			let uc = vec4<f32>(vec4<f16>(pc0.x, pc1.x, pc0.y, pc1.y));
			let pd0 = bitcast<vec2<f16>>(((w1 >> 4u) & 0x000f000fu) | 0x64006400u) - biasH;
			let pd1 = bitcast<vec2<f16>>(((w1 >> 12u) & 0x000f000fu) | 0x64006400u) - biasH;
			let ud = vec4<f32>(vec4<f16>(pd0.x, pd1.x, pd0.y, pd1.y));
			let sb = unpack2x16float(Q4Meta[mIdx]);
			let sc = sb.x * INV15;`
		: `\t\t\tlet ua = unpack4x8unorm(w0 & 0x0f0f0f0fu);
			let ub = unpack4x8unorm((w0 >> 4u) & 0x0f0f0f0fu);
			let uc = unpack4x8unorm(w1 & 0x0f0f0f0fu);
			let ud = unpack4x8unorm((w1 >> 4u) & 0x0f0f0f0fu);
			let sb = unpack2x16float(Q4Meta[mIdx]);
			let sc = sb.x * SCALE15;`
}
			let b0 = sb.y;
${ts
	.map(
		(t) => `\t\t\t{
				let sbOff = ${t * vec4PerTokBlk + gi * 16}u + chOff;
				let dp = dot(ua, ${readShX("sbOff")}) +
					dot(ub, ${readShX("sbOff + 1u")}) +
					dot(uc, ${readShX("sbOff + 2u")}) +
					dot(ud, ${readShX("sbOff + 3u")});
				acc${t} += sc * dp + b0 * shXSum[${t * chunksPerBlk + gi * 4}u + lane];
			}`,
	)
	.join("\n")}
		}`,
		)
		.join("\n");

	return `${useF16 ? "\tlet biasH = vec2<f16>(1024.0h);\n" : ""}\tlet chOff = lane * 4u;
	for (var g0 = 0u; g0 < groupsPerRow; g0 += ${G}u) {
		let g0Vec = g0 * 16u;
${loadAndSum}
		workgroupBarrier();
${groupSteps}
		workgroupBarrier();
	}`;
}

/**
 * Shared-X small-T Q4_G64 GEMM (`@workgroup_size(4, 32, 1)`, 32 rows per workgroup, `T = 1..8`).
 * Stages `X` once per group block in workgroup memory (`vec4<f16>` when `useF16`, else `vec4<f32>`;
 * peak workgroup storage <= 3,976 B across all `T = 1..8`), reads coalesced `vec2<u32>` 64-bit words
 * with exact 0-ULP IEEE-754 `f16` bitcast nibble unpack (`0x64006400u - 1024.0h`) on `f16`, and
 * accumulates `sc * dp + b0 * shXSum` in FP32. Eliminates ~85% wasted `BN=32` prefill GEMM tile
 * padding during DFlash2 `W2..W8` verify.
 */
export function q4PrefillSmallTShXGemmWGSL(
	tileTokens: Q4SmallTShXTileTokens,
	useF16 = true,
	addResidual = false,
	useSubgroups = true,
	fixedSubgroups32 = false,
): string {
	validateQ4SmallTShXTileTokens(tileTokens);
	if (fixedSubgroups32 && !useSubgroups) {
		throw new RangeError("q4PrefillSmallTShXGemmWGSL fixedSubgroups32 requires useSubgroups=true");
	}
	const G = q4SmallTShXGroupsPerBlock(tileTokens, useF16);
	const L = Q4_SMALL_T_LANES_PER_ROW;
	const rowsPerWg = Q4_SMALL_T_SHX_ROWS_PER_WG;
	const wgThreads = L * rowsPerWg;
	const shXType = useF16 ? "vec4<f16>" : "vec4<f32>";
	const ts = Array.from({ length: tileTokens }, (_, i) => i);
	const reduceAndWrite = (t: number) => {
		const store = addResidual ? `Y[outIdx] = Y[outIdx] + v;` : `Y[outIdx] = v;`;
		const red = fixedSubgroups32
			? `let s2 = acc${t} + subgroupShuffleXor(acc${t}, 2u);
		let s = s2 + subgroupShuffleXor(s2, 1u);`
			: useSubgroups
				? `var s = 0.0;
		if (fullSubgroups) {
			let s2 = acc${t} + subgroupShuffleXor(acc${t}, 2u);
			s = s2 + subgroupShuffleXor(s2, 1u);
		} else {
			let rBase = rowLocal * 4u;
			wgRed[rBase + lane] = acc${t};
			workgroupBarrier();
			if (lane < 2u) { wgRed[rBase + lane] += wgRed[rBase + lane + 2u]; }
			workgroupBarrier();
			s = wgRed[rBase] + wgRed[rBase + 1u];
			workgroupBarrier();
		}`
				: `let rBase = rowLocal * 4u;
		wgRed[rBase + lane] = acc${t};
		workgroupBarrier();
		if (lane < 2u) { wgRed[rBase + lane] += wgRed[rBase + lane + 2u]; }
		workgroupBarrier();
		let s = wgRed[rBase] + wgRed[rBase + 1u];
		workgroupBarrier();`;
		return `	{
		${red}
		let gt = t0 + ${t}u;
		if (lane == 0u && gRow < p.rows && gt < p.numTokens) {
			var v = s;
			if (p.softcap > 0.0) {
				v = p.softcap * tanh(clamp(s / p.softcap, -20.0, 20.0));
			}
			let outIdx = gt * p.rows + gRow;
			${store}
		}
	}`;
	};
	const header = `${fixedSubgroups32 ? "requires subgroup_id;\n" : ""}${useSubgroups ? "enable subgroups;\n" : ""}${useF16 ? "enable f16;\n" : ""}`;
	const wgScratchDecl = fixedSubgroups32
		? ""
		: `var<workgroup> wgRed: array<f32, ${wgThreads}>;\n${useSubgroups ? "var<workgroup> wgSgFail: atomic<u32>;\nvar<workgroup> wgSgOk: u32;\n" : ""}`;
	const entryArgs = fixedSubgroups32
		? `	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(subgroup_id) sgId: u32,
	@builtin(subgroup_invocation_id) sgLane: u32,`
		: `	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,${useSubgroups ? `
	@builtin(subgroup_size) sgSize: u32,
	@builtin(subgroup_invocation_id) sgLane: u32,` : ""}`;
	const idxSetup = fixedSubgroups32
		? `	let tid = sgId * 32u + sgLane;
	let lane = tid & 3u;
	let rowLocal = tid >> 2u;`
		: `	let lane = lid.x;
	let rowLocal = lid.y;
	let tid = rowLocal * 4u + lane;${useSubgroups ? `
	if (tid == 0u) { atomicStore(&wgSgFail, 0u); }
	workgroupBarrier();
	let sgBase = subgroupBroadcastFirst(tid & 0xffffffe0u);
	let mapped = subgroupBallot(tid == sgBase + sgLane);
	if (sgSize != 32u || mapped.x != 0xffffffffu) { atomicStore(&wgSgFail, 1u); }
	workgroupBarrier();
	if (tid == 0u) { wgSgOk = select(0u, 1u, atomicLoad(&wgSgFail) == 0u); }
	let fullSubgroups = workgroupUniformLoad(&wgSgOk) == 1u;` : ""}`;
	return /* wgsl */ `${header}${useF16 ? "const INV15: f32 = 0.06666666666666667;" : "const SCALE15: f32 = 17.0;"}
struct Q4PrefillParams { rows: u32, cols: u32, numTokens: u32, softcap: f32 }
@group(0) @binding(0) var<uniform> p: Q4PrefillParams;
@group(0) @binding(1) var<storage, read> Q4Lo4: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> Q4Meta: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
var<workgroup> shX: array<${shXType}, ${tileTokens * G * 16}>;
var<workgroup> shXSum: array<f32, ${tileTokens * G * 4}>;
${wgScratchDecl}@compute @workgroup_size(${L}, ${rowsPerWg}, 1)
fn main(
${entryArgs}
) {
${idxSetup}
	let gRow = wg.x * ${rowsPerWg}u + rowLocal;
	let wr = min(gRow, p.rows - 1u);
	let t0 = wg.y * ${tileTokens}u;
	let lastTok = p.numTokens - 1u;
	let cols4 = p.cols >> 2u;
	let groupsPerRow = p.cols >> 6u;
	let m0 = wr * groupsPerRow;
${ts.map((t) => `	var acc${t} = 0.0;`).join("\n")}
${emitQ4SmallTShXGroupLoop(tileTokens, "", useF16, useSubgroups, fixedSubgroups32)}
${ts.map(reduceAndWrite).join("\n")}
}`;
}

/**
 * Shared-X small-T 6/8-way fused attention Q4_G64 GEMM (`@workgroup_size(4, 32, 1)`, 32 rows/WG, `T = 1..8`).
 * Reuses the exact 144-byte `Q4PrefillFusedAttnParams` uniform and 6 bindings of `q4PrefillFusedAttnGemmWGSL`.
 */
export function q4PrefillSmallTShXFusedAttnWGSL(
	tileTokens: Q4SmallTShXTileTokens,
	useF16 = true,
	useSubgroups = true,
	fixedSubgroups32 = false,
): string {
	validateQ4SmallTShXTileTokens(tileTokens);
	if (fixedSubgroups32 && !useSubgroups) {
		throw new RangeError("q4PrefillSmallTShXFusedAttnWGSL fixedSubgroups32 requires useSubgroups=true");
	}
	const G = q4SmallTShXGroupsPerBlock(tileTokens, useF16);
	const L = Q4_SMALL_T_LANES_PER_ROW;
	const rowsPerWg = Q4_SMALL_T_SHX_ROWS_PER_WG;
	const wgThreads = L * rowsPerWg;
	const shXType = useF16 ? "vec4<f16>" : "vec4<f32>";
	const ts = Array.from({ length: tileTokens }, (_, i) => i);
	const reduceAndWrite = (t: number) => {
		const red = fixedSubgroups32
			? `let s2 = acc${t} + subgroupShuffleXor(acc${t}, 2u);
		let s = s2 + subgroupShuffleXor(s2, 1u);`
			: useSubgroups
				? `var s = 0.0;
		if (fullSubgroups) {
			let s2 = acc${t} + subgroupShuffleXor(acc${t}, 2u);
			s = s2 + subgroupShuffleXor(s2, 1u);
		} else {
			let rBase = rowLocal * 4u;
			wgRed[rBase + lane] = acc${t};
			workgroupBarrier();
			if (lane < 2u) { wgRed[rBase + lane] += wgRed[rBase + lane + 2u]; }
			workgroupBarrier();
			s = wgRed[rBase] + wgRed[rBase + 1u];
			workgroupBarrier();
		}`
				: `let rBase = rowLocal * 4u;
		wgRed[rBase + lane] = acc${t};
		workgroupBarrier();
		if (lane < 2u) { wgRed[rBase + lane] += wgRed[rBase + lane + 2u]; }
		workgroupBarrier();
		let s = wgRed[rBase] + wgRed[rBase + 1u];
		workgroupBarrier();`;
		return `	{
		${red}
		let gt = t0 + ${t}u;
		if (lane == 0u && rLocal < bRows && gt < numTokens) {
			let yIdx = outOff + gt * bRows + rLocal;
			if (isKv) { KvStageOut[yIdx] = s; } else { QgrsOut[yIdx] = s; }
		}
	}`;
	};
	const header = `${fixedSubgroups32 ? "requires subgroup_id;\n" : ""}${useSubgroups ? "enable subgroups;\n" : ""}${useF16 ? "enable f16;\n" : ""}`;
	const wgScratchDecl = fixedSubgroups32
		? ""
		: `var<workgroup> wgRed: array<f32, ${wgThreads}>;\n${useSubgroups ? "var<workgroup> wgSgFail: atomic<u32>;\nvar<workgroup> wgSgOk: u32;\n" : ""}`;
	const entryArgs = fixedSubgroups32
		? `	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(subgroup_id) sgId: u32,
	@builtin(subgroup_invocation_id) sgLane: u32,`
		: `	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,${useSubgroups ? `
	@builtin(subgroup_size) sgSize: u32,
	@builtin(subgroup_invocation_id) sgLane: u32,` : ""}`;
	const tidSetup = fixedSubgroups32
		? `	let tid = sgId * 32u + sgLane;
	let lane = tid & 3u;
	let rowLocal = tid >> 2u;`
		: `	let lane = lid.x;
	let rowLocal = lid.y;
	let tid = rowLocal * 4u + lane;`;
	const sgCheck = !fixedSubgroups32 && useSubgroups
		? `	if (tid == 0u) { atomicStore(&wgSgFail, 0u); }
	workgroupBarrier();
	let sgBase = subgroupBroadcastFirst(tid & 0xffffffe0u);
	let mapped = subgroupBallot(tid == sgBase + sgLane);
	if (sgSize != 32u || mapped.x != 0xffffffffu) { atomicStore(&wgSgFail, 1u); }
	workgroupBarrier();
	if (tid == 0u) { wgSgOk = select(0u, 1u, atomicLoad(&wgSgFail) == 0u); }
	let fullSubgroups = workgroupUniformLoad(&wgSgOk) == 1u;\n`
		: "";
	return /* wgsl */ `${header}${useF16 ? "const INV15: f32 = 0.06666666666666667;" : "const SCALE15: f32 = 17.0;"}
struct Q4PrefillFusedAttnParams {
	dims: vec4<u32>,
	s03: vec4<u32>,
	s47: vec4<u32>,
	n03: vec4<u32>,
	n47: vec4<u32>,
	o03: vec4<u32>,
	o47: vec4<u32>,
	w03: vec4<u32>,
	w47: vec4<u32>,
}
@group(0) @binding(0) var<uniform> p: Q4PrefillFusedAttnParams;
@group(0) @binding(1) var<storage, read> Q4Lo4: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> Q4Meta: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> KvStageOut: array<f32>;
@group(0) @binding(5) var<storage, read_write> QgrsOut: array<f32>;
var<workgroup> shX: array<${shXType}, ${tileTokens * G * 16}>;
var<workgroup> shXSum: array<f32, ${tileTokens * G * 4}>;
${wgScratchDecl}@compute @workgroup_size(${L}, ${rowsPerWg}, 1)
fn main(
${entryArgs}
) {
${tidSetup}
	let numTokens = p.dims.x;
	let cols = p.dims.y;
	var blk = 0u;
	var bStart = 0u;
	var bRows = 0u;
	var outOff = 0u;
	var bWgStart = 0u;
	var xBase = 0u;
	if (p.n03.x > 0u && wg.x >= p.w03.x) { blk = 0u; bStart = p.s03.x; bRows = p.n03.x; outOff = p.o03.x; bWgStart = p.w03.x; xBase = p.dims.z; }
	if (p.n03.y > 0u && wg.x >= p.w03.y) { blk = 1u; bStart = p.s03.y; bRows = p.n03.y; outOff = p.o03.y; bWgStart = p.w03.y; xBase = p.dims.w; }
	if (p.n03.z > 0u && wg.x >= p.w03.z) { blk = 2u; bStart = p.s03.z; bRows = p.n03.z; outOff = p.o03.z; bWgStart = p.w03.z; xBase = 0u; }
	if (p.n03.w > 0u && wg.x >= p.w03.w) { blk = 3u; bStart = p.s03.w; bRows = p.n03.w; outOff = p.o03.w; bWgStart = p.w03.w; xBase = 0u; }
	if (p.n47.x > 0u && wg.x >= p.w47.x) { blk = 4u; bStart = p.s47.x; bRows = p.n47.x; outOff = p.o47.x; bWgStart = p.w47.x; xBase = 0u; }
	if (p.n47.y > 0u && wg.x >= p.w47.y) { blk = 5u; bStart = p.s47.y; bRows = p.n47.y; outOff = p.o47.y; bWgStart = p.w47.y; xBase = 0u; }
	if (p.n47.z > 0u && wg.x >= p.w47.z) { blk = 6u; bStart = p.s47.z; bRows = p.n47.z; outOff = p.o47.z; bWgStart = p.w47.z; xBase = p.dims.z; }
	if (p.n47.w > 0u && wg.x >= p.w47.w) { blk = 7u; bStart = p.s47.w; bRows = p.n47.w; outOff = p.o47.w; bWgStart = p.w47.w; xBase = p.dims.w; }
	if (bRows == 0u) { return; }
	let localMBase = (wg.x - bWgStart) * ${rowsPerWg}u;
	if (localMBase >= bRows) { return; }
${sgCheck}	let isKv = blk < 2u;
	let rLocal = localMBase + rowLocal;
	let wr = bStart + min(rLocal, bRows - 1u);
	let t0 = wg.y * ${tileTokens}u;
	let lastTok = numTokens - 1u;
	let cols4 = cols >> 2u;
	let groupsPerRow = cols >> 6u;
	let m0 = wr * groupsPerRow;
${ts.map((t) => `	var acc${t} = 0.0;`).join("\n")}
${emitQ4SmallTShXGroupLoop(tileTokens, "xBase + ", useF16, useSubgroups, fixedSubgroups32)}
${ts.map(reduceAndWrite).join("\n")}
}`;
}

/** Compile the best supported zero-transpose vectorized Q4_G64 prefill GEMM pipelines for `device`. */
export function createQ4PrefillGemmPipelines(
	device: GPUDevice,
	opts: Q4PrefillGemmOptions = {},
): Q4PrefillGemmPipelines {
	const hasF16 = device.features.has("shader-f16");
	let variant: Q4PrefillGemmVariant;
	if (opts.variant) {
		if ((opts.variant === "f16_bk64" || opts.variant === "f16_bk32") && !hasF16) {
			throw new Error(`Q4PrefillGemmVariant "${opts.variant}" requires WebGPU shader-f16`);
		}
		variant = opts.variant;
	} else {
		variant = !opts.forceF32 && hasF16 ? "f16_bk64" : "f32_bk16";
	}
	const make = (label: string, code: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
		});
	const adapterInfo = (device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }).adapterInfo;
	const minSg = adapterInfo?.subgroupMinSize ?? 0;
	const maxSg = adapterInfo?.subgroupMaxSize ?? 0;
	const hasSg = !opts.forceWorkgroupFallback && device.features.has("subgroups");
	const hasSgId = globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("subgroup_id") ?? false;
	const usesFixedSubgroups32 = hasSg && hasSgId && minSg === 32 && maxSg === 32;
	const useF16SmallT = hasF16 && !opts.forceF32 && variant !== "f32_bk16";
	const smallTag = `${useF16SmallT ? "f16" : "f32"}${usesFixedSubgroups32 ? "_fsg32" : hasSg ? "_sg" : "_wg"}`;
	const out = {
		variant,
		usesFixedSubgroups32,
		blockM: Q4_PREFILL_BM,
		blockN: Q4_PREFILL_BN,
		blockK:
			variant === "f16_bk64"
				? Q4_PREFILL_BK_F16_64
				: variant === "f16_bk32"
					? Q4_PREFILL_BK_F16
					: Q4_PREFILL_BK_F32,
		gemm: make(`q4_prefill_gemm_${variant}`, q4PrefillGemmWGSL(variant, false)),
		gemmAdd: make(`q4_prefill_gemm_add_${variant}`, q4PrefillGemmWGSL(variant, true)),
		fusedAttnGemm: make(`q4_prefill_fused_attn_${variant}`, q4PrefillFusedAttnGemmWGSL(variant)),
	} as Q4PrefillGemmPipelines;
	const lazy = (
		key:
			| "smallTGemmShX1"
			| "smallTGemmShX2"
			| "smallTGemmShX3"
			| "smallTGemmShX4"
			| "smallTGemmShX5"
			| "smallTGemmShX6"
			| "smallTGemmShX7"
			| "smallTGemmShX8"
			| "smallTFusedAttnShX1"
			| "smallTFusedAttnShX2"
			| "smallTFusedAttnShX3"
			| "smallTFusedAttnShX4"
			| "smallTFusedAttnShX5"
			| "smallTFusedAttnShX6"
			| "smallTFusedAttnShX7"
			| "smallTFusedAttnShX8",
		build: () => GPUComputePipeline,
	) => {
		Object.defineProperty(out, key, {
			enumerable: true,
			configurable: true,
			get() {
				const p = build();
				Object.defineProperty(out, key, { value: p, enumerable: true, writable: false, configurable: false });
				return p;
			},
		});
	};
	for (const t of [1, 2, 3, 4, 5, 6, 7, 8] as const) {
		lazy(`smallTGemmShX${t}`, () =>
			make(`q4_prefill_smallt_shx_gemm_t${t}_${smallTag}`, q4PrefillSmallTShXGemmWGSL(t, useF16SmallT, false, hasSg, usesFixedSubgroups32)),
		);
		lazy(`smallTFusedAttnShX${t}`, () =>
			make(`q4_prefill_smallt_shx_fused_t${t}_${smallTag}`, q4PrefillSmallTShXFusedAttnWGSL(t, useF16SmallT, hasSg, usesFixedSubgroups32)),
		);
	}
	return out;
}

/** Exact FP64 CPU reference for `q4PrefillGemmWGSL` over unmodified `Q4Lo4` + `Q4Meta` buffers. */
export function referenceQ4PrefillGemm(
	lo4: Uint32Array,
	meta: Uint32Array,
	x: Float32Array,
	rows: number,
	cols: number,
	numTokens: number,
	opts: { addTo?: Float32Array; softcap?: number } = {},
): Float32Array {
	const groupsPerRow = cols >> 6;
	const softcap = opts.softcap ?? 0;
	const out = new Float32Array(numTokens * rows);
	for (let r = 0; r < rows; r++) {
		const mBase = r * groupsPerRow;
		for (let t = 0; t < numTokens; t++) {
			const xOff = t * cols;
			let acc = 0;
			for (let g = 0; g < groupsPerRow; g++) {
				const mIdx = mBase + g;
				const mw = meta[mIdx]!;
				const sc = f16BitsToFloat(mw & 0xffff) / 15;
				const bias = f16BitsToFloat(mw >>> 16);
				for (let p = 0; p < 8; p++) {
					const lo = lo4[mIdx * 8 + p]!;
					const cBase = g * 64 + p * 8;
					for (let b = 0; b < 4; b++) {
						const qA = (lo >>> (b * 8)) & 0x0f;
						const qB = (lo >>> (b * 8 + 4)) & 0x0f;
						acc += (qA * sc + bias) * x[xOff + cBase + b]!;
						acc += (qB * sc + bias) * x[xOff + cBase + 4 + b]!;
					}
				}
			}
			if (softcap > 0) {
				const c = Math.max(-20, Math.min(20, acc / softcap));
				acc = softcap * Math.tanh(c);
			}
			const yIdx = t * rows + r;
			out[yIdx] = opts.addTo ? opts.addTo[yIdx]! + acc : acc;
		}
	}
	return out;
}

// ------------------------------------------------------------------ 4. Fused Post-MoE Strip Epilogue (mlx-serve#1489 STRIP pattern)

export const PREFILL_MOE_STRIP_ROWS = 16;

/**
 * Race-free sliding-row post-MoE prefill epilogue: fuses `reduceTokens` + `sconvStaticFwd` + 3-row `State` commit +
 * `Residual` add into 1 dispatch (5 storage buffers, 0 workgroup memory). Strip 0 exclusively reads and commits
 * `State[0..2, c]`; strips `wg.y >= 1` warm up their 3-token halo from immutable `PairOut`, eliminating any
 * workgroup-ordering data race while matching the 4-dispatch path at 0-ULP.
 */
export const PREFILL_MOE_SCONV_RES_STRIP_WGSL = /* wgsl */ `
const INV_SCALE: f32 = 0.4472135954999579; // 1 / sqrt(5)
struct MoeSconvStripParams { numTokens: u32, hidden: u32, topK: u32, stripRows: u32 }
@group(0) @binding(0) var<uniform> p: MoeSconvStripParams;
@group(0) @binding(1) var<storage, read> PairOut: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> Residual: array<f32>;
@group(0) @binding(4) var<storage, read_write> State: array<f32>;
@group(0) @binding(5) var<storage, read_write> Out: array<f32>;

fn reduceRow(t: u32, h: u32, H: u32, topK: u32) -> f32 {
	var sum = 0.0;
	let pairBase = t * topK;
	for (var k = 0u; k < topK; k++) {
		sum += PairOut[(pairBase + k) * H + h];
	}
	return sum;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>) {
	let c = gid.x;
	if (c >= p.hidden) { return; }
	let H = p.hidden;
	let T = p.numTokens;
	let topK = p.topK;
	let t0 = wg.y * p.stripRows;
	if (t0 >= T) { return; }
	let tEnd = min(T, t0 + p.stripRows);

	var s0 = 0.0;
	var s1 = 0.0;
	var s2 = 0.0;
	if (wg.y == 0u) {
		s0 = State[c];
		s1 = State[H + c];
		s2 = State[2u * H + c];
	} else {
		s0 = reduceRow(t0 - 3u, c, H, topK);
		s1 = reduceRow(t0 - 2u, c, H, topK);
		s2 = reduceRow(t0 - 1u, c, H, topK);
	}

	for (var t = t0; t < tEnd; t++) {
		let x = reduceRow(t, c, H, topK);
		// Unpack W[c] per iteration (L1-resident) so Metal/LLVM LICM cannot hoist (w3 + 1.0) or * INV_SCALE
		// across the loop, matching SPEC_SCONV_STATIC_FWD_WGSL at 0-ULP.
		let wp = W[c];
		let w0 = bitcast<f32>(wp.x << 16u);
		let w1 = bitcast<f32>(wp.x & 0xffff0000u);
		let w2 = bitcast<f32>(wp.y << 16u);
		let w3 = bitcast<f32>(wp.y & 0xffff0000u);
		let conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
		let idx = t * H + c;
		// Force IEEE-754 f32 rounding before Residual add (matches SPEC_SCONV_STATIC_FWD_ADD_WGSL 0-ULP).
		let y = bitcast<f32>(bitcast<u32>((conv + x) * INV_SCALE) ^ (H >> 31u));
		Out[idx] = y + Residual[idx];
		s0 = s1;
		s1 = s2;
		s2 = x;
	}

	if (wg.y == 0u) {
		if (T > p.stripRows) {
			s0 = reduceRow(T - 3u, c, H, topK);
			s1 = reduceRow(T - 2u, c, H, topK);
			s2 = reduceRow(T - 1u, c, H, topK);
		}
		State[c] = s0;
		State[H + c] = s1;
		State[2u * H + c] = s2;
	}
}`;

export function prefillMoeSconvStripDispatch(
	numTokens: number,
	hidden: number,
	topK: number,
	stripRows = PREFILL_MOE_STRIP_ROWS,
): { uniform: Uint32Array; wgX: number; wgY: number } {
	if (!Number.isInteger(numTokens) || numTokens < 1 || numTokens > 0xffffffff) {
		throw new RangeError(`prefillMoeSconvStrip numTokens (${numTokens}) must be a positive u32`);
	}
	if (!Number.isInteger(hidden) || hidden < 1 || hidden > 0x7fffffff) {
		throw new RangeError(`prefillMoeSconvStrip hidden (${hidden}) must be in 1..2147483647`);
	}
	if (!Number.isInteger(topK) || topK < 1 || topK > 0xffffffff) {
		throw new RangeError(`prefillMoeSconvStrip topK (${topK}) must be a positive u32`);
	}
	if (!Number.isInteger(stripRows) || stripRows < 3 || stripRows > 0xffffffff) {
		throw new RangeError(`prefillMoeSconvStrip stripRows (${stripRows}) must be >= 3`);
	}
	const wgX = Math.ceil(hidden / 64);
	const wgY = Math.ceil(numTokens / stripRows);
	if (wgX > 65535 || wgY > 65535) {
		throw new RangeError(`prefillMoeSconvStrip dispatch (${wgX}, ${wgY}) exceeds WebGPU 65535 workgroup limit`);
	}
	// The last element index must fit u32, and the strip end is added before it is clamped.
	if (numTokens * topK * hidden > 0x100000000 || wgY * stripRows > 0xffffffff) {
		throw new RangeError("prefillMoeSconvStrip indexing exceeds u32 bounds");
	}
	return { uniform: new Uint32Array([numTokens, hidden, topK, stripRows]), wgX, wgY };
}

/**
 * Race-free sliding-row post-attention prefill epilogue: fuses `sconvStaticFwd` + 3-row `State` commit +
 * optional `Residual` add (writing directly into `Out` without an intermediate `hConvOutWide` pass,
 * 5 storage buffers, 0 workgroup memory). Strip 0 exclusively reads and commits `State[0..2, c]`;
 * strips `wg.y >= 1` warm up their 3-token halo from immutable `X`.
 */
export const PREFILL_SCONV_RES_STRIP_WGSL = /* wgsl */ `
const INV_SCALE: f32 = 0.4472135954999579; // 1 / sqrt(5)
struct SconvStripParams { numTokens: u32, hidden: u32, stripRows: u32, addResidual: u32 }
@group(0) @binding(0) var<uniform> p: SconvStripParams;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> Residual: array<f32>;
@group(0) @binding(4) var<storage, read_write> State: array<f32>;
@group(0) @binding(5) var<storage, read_write> Out: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>) {
	let c = gid.x;
	if (c >= p.hidden) { return; }
	let H = p.hidden;
	let T = p.numTokens;
	let t0 = wg.y * p.stripRows;
	if (t0 >= T) { return; }
	let tEnd = t0 + min(T - t0, p.stripRows);

	var s0 = 0.0;
	var s1 = 0.0;
	var s2 = 0.0;
	if (wg.y == 0u) {
		s0 = State[c];
		s1 = State[H + c];
		s2 = State[2u * H + c];
	} else {
		s0 = X[(t0 - 3u) * H + c];
		s1 = X[(t0 - 2u) * H + c];
		s2 = X[(t0 - 1u) * H + c];
	}

	for (var t = t0; t < tEnd; t++) {
		let idx = t * H + c;
		let x = X[idx];
		// Unpack W[c] per iteration (L1-resident) so Metal/LLVM LICM cannot hoist (w3 + 1.0) or * INV_SCALE
		// across the loop, matching SPEC_SCONV_STATIC_FWD_WGSL at 0-ULP.
		let wp = W[c];
		let w0 = bitcast<f32>(wp.x << 16u);
		let w1 = bitcast<f32>(wp.x & 0xffff0000u);
		let w2 = bitcast<f32>(wp.y << 16u);
		let w3 = bitcast<f32>(wp.y & 0xffff0000u);
		let conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
		// Force IEEE-754 f32 rounding before Residual add (matches SPEC_SCONV_STATIC_FWD_ADD_WGSL 0-ULP).
		let y = bitcast<f32>(bitcast<u32>((conv + x) * INV_SCALE) ^ (H >> 31u));
		if (p.addResidual != 0u) {
			Out[idx] = y + Residual[idx];
		} else {
			Out[idx] = y;
		}
		s0 = s1;
		s1 = s2;
		s2 = x;
	}

	if (wg.y == 0u) {
		if (T > p.stripRows) {
			s0 = X[(T - 3u) * H + c];
			s1 = X[(T - 2u) * H + c];
			s2 = X[(T - 1u) * H + c];
		}
		State[c] = s0;
		State[H + c] = s1;
		State[2u * H + c] = s2;
	}
}`;

export function prefillSconvStripDispatch(
	numTokens: number,
	hidden: number,
	addResidual: boolean,
	stripRows = PREFILL_MOE_STRIP_ROWS,
): { uniform: Uint32Array; wgX: number; wgY: number } {
	if (!Number.isInteger(numTokens) || numTokens < 1 || numTokens > 0xffffffff) {
		throw new RangeError(`prefillSconvStrip numTokens (${numTokens}) must be a positive u32`);
	}
	if (!Number.isInteger(hidden) || hidden < 1 || hidden > 0x7fffffff) {
		throw new RangeError(`prefillSconvStrip hidden (${hidden}) must be in 1..2147483647`);
	}
	if (!Number.isInteger(stripRows) || stripRows < 3 || stripRows > 0xffffffff) {
		throw new RangeError(`prefillSconvStrip stripRows (${stripRows}) must be >= 3`);
	}
	const wgX = Math.ceil(hidden / 64);
	const wgY = Math.ceil(numTokens / stripRows);
	if (wgX > 65535 || wgY > 65535) {
		throw new RangeError(`prefillSconvStrip dispatch (${wgX}, ${wgY}) exceeds WebGPU 65535 workgroup limit`);
	}
	if (numTokens * hidden > 0x100000000 || 3 * hidden > 0x100000000 || wgY * stripRows > 0xffffffff) {
		throw new RangeError("prefillSconvStrip indexing exceeds u32 bounds");
	}
	return { uniform: new Uint32Array([numTokens, hidden, stripRows, addResidual ? 1 : 0]), wgX, wgY };
}
