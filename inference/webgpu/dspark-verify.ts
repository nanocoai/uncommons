// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Self-contained WebGPU speculative verification & DSpark recurrent Markov head kernels for Inkling 2 Mini:
//   1. dsparkVerifyPartial / dsparkVerifyCombine: multi-token (L = 1..8) causal biased + sink +
//      gated flash-decoding attention over f16 or interleaved Q8 KV caches. Processes tileQ queries
//      (default 4 when L >= 4) per workgroup so each K/V token is read once across up to 12 query
//      heads (4 tokens x 3 GQA heads), matching sequential single-token Inkling attention within FP32.
//   2. dsparkMarkovStep: exact recurrent Markov head (rank = 256, raw BF16 markov_w1 [V, 256] and
//      rnn_proj [768, 512] + precomputed context [768]) updating state and latent in 1 dispatch.
//   3. dsparkChunkTopK + dsparkScreenedFold + dsparkFinalArgmax: Strata-style screened Markov logit
//      scoring over 256 x 16 = 4,096 vocabulary candidates (48.8x less fold-weight bandwidth than
//      full 200,058-vocab projection per draft step) with softcap = 30.0 and lowest-ID tie breaking.
//   4. verifyGreedyDraft: exact target-sample acceptance + KV/conv rollback contract.
//
// All kernels fit within WebGPU's default maxStorageBuffersPerShaderStage = 8.
// Matches thinkingmachines/Inkling-2-Mini @ fcd43a4 (mtp.safetensors) and
// Quorafind/inkling2-mlx @ 495e4a9 (speculative.py, decode_attention.py).

export const HEAD_DIM = 128;
export const D_REL = 16;
export const REL_EXTENT = 1024;
export const SLIDING_WINDOW = 1024;
export const CHUNK = 128;
export const Q8_GROUP = 64;
export const Q8_GROUPS_PER_HEAD = HEAD_DIM / Q8_GROUP; // 2
export const LOGIT_SOFTCAP = 30.0;
export const MAX_VERIFY_TOKENS = 8;
export const MARKOV_RANK = 256;
export const SCREEN_CHUNKS = 256;
export const SCREEN_K = 16;
export const SCREEN_TOTAL = SCREEN_CHUNKS * SCREEN_K; // 4096

export type KvFormat = "f16" | "q8";

const range = (n: number) => Array.from({ length: n }, (_, i) => i);

/** u32 words per K (or V) slot in f16 format (pack2x16float, compatible with attention.ts). */
export const kvSlotWordsF16 = (positions: number, kvHeads: number) => positions * kvHeads * (HEAD_DIM / 2);

/** Interleaved K+V payload words in 128-byte-aligned Q8 format (64 u32s/head: 32 K + 32 V). */
export const kvCombinedWordsQ8 = (positions: number, kvHeads: number) => positions * kvHeads * 64;

/** Interleaved KMeta+VMeta words in Q8 format (4 u32s/head: 1 vec4<u32>). */
export const kvCombinedMetaWordsQ8 = (positions: number, kvHeads: number) => positions * kvHeads * 4;

// ------------------------------------------------------------------ Self-contained Codec Helpers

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
	if (src.length % 2 !== 0) {
		throw new RangeError(`packBf16 expects even length (got ${src.length})`);
	}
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
	if (src.length % 2 !== 0) {
		throw new RangeError(`packF16Slot expects even length (got ${src.length})`);
	}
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

function quantizeHalfQ8(src: Float32Array): { data: Uint32Array; meta: Uint32Array } {
	const totalHeads = src.length / HEAD_DIM;
	const data = new Uint32Array(totalHeads * 32);
	const meta = new Uint32Array(totalHeads * 2);
	for (let h = 0; h < totalHeads; h++) {
		for (let g = 0; g < 2; g++) {
			const off = h * HEAD_DIM + g * Q8_GROUP;
			let lo = Infinity;
			let hi = -Infinity;
			for (let i = 0; i < Q8_GROUP; i++) {
				const v = src[off + i]!;
				if (v < lo) lo = v;
				if (v > hi) hi = v;
			}
			const spanBits = floatToF16Bits(hi - lo);
			const minBits = floatToF16Bits(lo);
			meta[h * 2 + g] = (spanBits | (minBits << 16)) >>> 0;
			const spanF16 = f16BitsToFloat(spanBits);
			const minF16 = f16BitsToFloat(minBits);
			const invSpan = spanF16 > 0 ? 1 / spanF16 : 0;
			const wordBase = h * 32 + g * 16;
			for (let w = 0; w < 16; w++) {
				const q = (idx: number) => Math.floor(Math.max(0, Math.min(1, (src[off + idx]! - minF16) * invSpan)) * 255 + 0.5);
				data[wordBase + w] = (q(w * 4) | (q(w * 4 + 1) << 8) | (q(w * 4 + 2) << 16) | (q(w * 4 + 3) << 24)) >>> 0;
			}
		}
	}
	return { data, meta };
}

function dequantizeHalfQ8(data: Uint32Array, meta: Uint32Array): Float32Array {
	const totalHeads = data.length / 32;
	const out = new Float32Array(totalHeads * HEAD_DIM);
	for (let h = 0; h < totalHeads; h++) {
		for (let g = 0; g < 2; g++) {
			const packed = meta[h * 2 + g]!;
			const scale = f16BitsToFloat(packed & 0xffff) / 255;
			const min = f16BitsToFloat(packed >>> 16);
			const off = h * HEAD_DIM + g * Q8_GROUP;
			const wordBase = h * 32 + g * 16;
			for (let w = 0; w < 16; w++) {
				const word = data[wordBase + w]!;
				out[off + w * 4] = (word & 255) * scale + min;
				out[off + w * 4 + 1] = ((word >>> 8) & 255) * scale + min;
				out[off + w * 4 + 2] = ((word >>> 16) & 255) * scale + min;
				out[off + w * 4 + 3] = ((word >>> 24) & 255) * scale + min;
			}
		}
	}
	return out;
}

export function packCombinedKvQ8Cpu(keys: Float32Array, values: Float32Array): { data: Uint32Array; meta: Uint32Array } {
	if (keys.length !== values.length || keys.length === 0 || keys.length % HEAD_DIM !== 0) {
		throw new RangeError(
			`packCombinedKvQ8Cpu expects matching non-empty multiples of ${HEAD_DIM} (got keys=${keys.length}, values=${values.length})`,
		);
	}
	const qk = quantizeHalfQ8(keys);
	const qv = quantizeHalfQ8(values);
	const totalHeads = keys.length / HEAD_DIM;
	const data = new Uint32Array(totalHeads * 64);
	const meta = new Uint32Array(totalHeads * 4);
	for (let h = 0; h < totalHeads; h++) {
		data.set(qk.data.subarray(h * 32, (h + 1) * 32), h * 64);
		data.set(qv.data.subarray(h * 32, (h + 1) * 32), h * 64 + 32);
		meta[h * 4] = qk.meta[h * 2]!;
		meta[h * 4 + 1] = qk.meta[h * 2 + 1]!;
		meta[h * 4 + 2] = qv.meta[h * 2]!;
		meta[h * 4 + 3] = qv.meta[h * 2 + 1]!;
	}
	return { data, meta };
}

export function dequantizeCombinedKvQ8Cpu(data: Uint32Array, meta: Uint32Array): { keys: Float32Array; values: Float32Array } {
	if (data.length === 0 || data.length % 64 !== 0) {
		throw new RangeError(`dequantizeCombinedKvQ8Cpu expects non-empty data multiple of 64 u32s (got ${data.length})`);
	}
	const totalHeads = data.length / 64;
	if (meta.length !== totalHeads * 4) {
		throw new RangeError(`dequantizeCombinedKvQ8Cpu expects meta length ${totalHeads * 4} (got ${meta.length})`);
	}
	const kData = new Uint32Array(totalHeads * 32);
	const vData = new Uint32Array(totalHeads * 32);
	const kMeta = new Uint32Array(totalHeads * 2);
	const vMeta = new Uint32Array(totalHeads * 2);
	for (let h = 0; h < totalHeads; h++) {
		kData.set(data.subarray(h * 64, h * 64 + 32), h * 32);
		vData.set(data.subarray(h * 64 + 32, h * 64 + 64), h * 32);
		kMeta[h * 2] = meta[h * 4]!;
		kMeta[h * 2 + 1] = meta[h * 4 + 1]!;
		vMeta[h * 2] = meta[h * 4 + 2]!;
		vMeta[h * 2 + 1] = meta[h * 4 + 3]!;
	}
	return { keys: dequantizeHalfQ8(kData, kMeta), values: dequantizeHalfQ8(vData, vMeta) };
}

export function transposeRelProj(proj: Float32Array, dRel = D_REL, relExtent = REL_EXTENT): Float32Array {
	if (!Number.isSafeInteger(dRel) || dRel < 1 || !Number.isSafeInteger(relExtent) || relExtent < 1) {
		throw new RangeError(`transposeRelProj expects positive integer dimensions (got dRel=${dRel}, relExtent=${relExtent})`);
	}
	if (proj.length !== dRel * relExtent) {
		throw new RangeError(`transposeRelProj expects proj length ${dRel * relExtent} (got ${proj.length})`);
	}
	const table = new Float32Array(relExtent * dRel);
	for (let d = 0; d < dRel; d++) {
		for (let dist = 0; dist < relExtent; dist++) table[dist * dRel + d] = proj[d * relExtent + dist]!;
	}
	return table;
}

// ------------------------------------------------------------------ Multi-Token Verify Attention

export interface VerifyAttentionStep {
	/** Total tokens in KV cache INCLUDING the L newly written candidate tokens (new tokens at basePos..seqLen-1). */
	seqLen: number;
	/** Number of candidate queries verified in parallel (1..8). */
	numQueries: number;
	/** Sliding window size (0 = full causal history). */
	window: number;
	/** Ring buffer capacity (0 = linear slot position t). */
	ring: number;
	/** Relative-position bias extent (default 1024; 0 disables bias). */
	relExtent?: number;
	/** Enable per-head learned attention sinks (default true). */
	useSink?: boolean;
	/** Enable fused output sigmoid gate (default true). */
	useGate?: boolean;
}

const isVerifyU32 = (n: number) => Number.isInteger(n) && n >= 0 && n <= 0xffffffff;

export function verifyAttentionSpan(step: VerifyAttentionStep, chunk = CHUNK) {
	if (!isVerifyU32(chunk) || chunk < 1) {
		throw new RangeError("chunk must be a positive integer");
	}
	if (!Number.isInteger(step.numQueries) || step.numQueries < 1 || step.numQueries > MAX_VERIFY_TOKENS) {
		throw new RangeError(`numQueries must be 1..${MAX_VERIFY_TOKENS}`);
	}
	if (!isVerifyU32(step.seqLen) || step.seqLen < step.numQueries) {
		throw new RangeError("seqLen must be >= numQueries");
	}
	if (!isVerifyU32(step.window) || !isVerifyU32(step.ring)) {
		throw new RangeError("window and ring must be non-negative integers");
	}
	if (step.ring > 0 && (step.window < 1 || step.window > step.ring)) {
		throw new RangeError("ring slot requires 1 <= window <= ring");
	}
	const basePos = step.seqLen - step.numQueries;
	// Align the sliding start to the chunk grid: each key then lands in the same chunk and subgroup
	// whether its query is verified alone or batched (bit-identical reduction order). Extra keys are masked per query.
	const start = step.window > 0 ? Math.floor(Math.max(0, basePos - (step.window - 1)) / chunk) * chunk : 0;
	const chunks = Math.ceil((step.seqLen - start) / chunk);
	// The shader adds one chunk before clamping its end and advances key positions by up to eight.
	if (start + chunks * chunk > 0xffffffff || step.seqLen > 0xffffffff - 7) {
		throw new RangeError("attention chunk iteration exceeds u32 position bounds");
	}
	return { basePos, start, chunks };
}

export function verifyAttentionParams(
	step: VerifyAttentionStep,
	kvHeads: number,
	chunk = CHUNK,
	scale = 1 / Math.sqrt(HEAD_DIM),
): ArrayBuffer {
	const { basePos, start, chunks } = verifyAttentionSpan(step, chunk);
	if (!isVerifyU32(kvHeads) || kvHeads < 1) {
		throw new RangeError("kvHeads must be a positive integer");
	}
	const scaleF32 = Math.fround(scale);
	if (!Number.isFinite(scaleF32) || scaleF32 <= 0) {
		throw new RangeError("scale must encode as a finite positive f32");
	}
	const relExtent = step.relExtent ?? REL_EXTENT;
	if (!isVerifyU32(relExtent)) {
		throw new RangeError("relExtent must be a non-negative integer");
	}
	const flags = (step.useSink === false ? 0 : 1) | (step.useGate === false ? 0 : 2);
	const buf = new ArrayBuffer(48);
	new Uint32Array(buf, 0, 11).set([
		step.seqLen,
		basePos,
		step.numQueries,
		start,
		step.window,
		step.ring,
		chunks,
		kvHeads,
		chunk,
		relExtent,
		flags,
	]);
	new Float32Array(buf, 44, 1)[0] = scaleF32;
	return buf;
}

const VERIFY_PARAMS_WGSL = /* wgsl */ `
struct VerifyParams {
	seqLen: u32,
	basePos: u32,
	numQueries: u32,
	start: u32,
	window: u32,
	ring: u32,
	chunks: u32,
	kvHeads: u32,
	chunkSize: u32,
	relExtent: u32,
	flags: u32,
	scale: f32,
}
@group(0) @binding(0) var<uniform> p: VerifyParams;`;

/**
 * Multi-token (L = 1..8) causal biased + sink + gated flash-decoding partial pass (<= 8 storage buffers).
 * Opt into subgroups only after checking device and WGSL support.
 */
export function dsparkVerifyPartialWGSL(group: number, kvFormat: KvFormat = "f16", tileQ = 4, useSubgroups = false): string {
	if (!Number.isSafeInteger(group) || group < 1) {
		throw new RangeError(`dsparkVerifyPartialWGSL group (${group}) must be a positive integer`);
	}
	if (!Number.isSafeInteger(tileQ) || tileQ < 1 || tileQ > MAX_VERIFY_TOKENS) {
		throw new RangeError(`dsparkVerifyPartialWGSL tileQ (${tileQ}) must be an integer in 1..${MAX_VERIFY_TOKENS}`);
	}
	if (kvFormat !== "f16" && kvFormat !== "q8") {
		throw new RangeError(`dsparkVerifyPartialWGSL kvFormat ("${String(kvFormat)}") must be "f16" or "q8"`);
	}
	const totalHeadsPerWg = tileQ * group;
	const subgroups = Math.max(1, Math.min(8, Math.floor(24 / totalHeadsPerWg)));
	if (subgroups * totalHeadsPerWg * 32 * 16 + subgroups * totalHeadsPerWg * 8 + subgroups * 32 * 4 > 16384) {
		throw new RangeError("tileQ * group * subgroups exceeds 16 KB workgroup storage");
	}
	const Q_INDICES = range(tileQ);
	const G_INDICES = range(group);
	const PAIRS = Q_INDICES.flatMap((qi) => G_INDICES.map((g) => ({ qi, g, idx: qi * group + g })));

	const kvDecl =
		kvFormat === "f16"
			? `@group(0) @binding(2) var<storage, read> K: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> V: array<vec2<u32>>;
fn loadF16x4(w: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y)); }`
			: `@group(0) @binding(2) var<storage, read> KVData: array<u32>;
@group(0) @binding(3) var<storage, read> KVMeta: array<vec4<u32>>;
fn loadQ8x4(w: u32, sbPacked: u32) -> vec4<f32> {
	let sb = unpack2x16float(sbPacked);
	return unpack4x8unorm(w) * sb.x + vec4<f32>(sb.y);
}`;

	const kvSetup = kvFormat === "f16" ? "" : `	let grp = lane >> 4u;`;
	const loadKV =
		kvFormat === "f16"
			? `let at = (slotPos * p.kvHeads + h) * 32u + lane;
		let k = loadF16x4(K[at]);
		let v = loadF16x4(V[at]);`
			: `let headSlot = slotPos * p.kvHeads + h;
		let dataBase = headSlot * 64u + lane;
		let meta4 = KVMeta[headSlot];
		let kMeta = select(meta4.x, meta4.y, grp != 0u);
		let vMeta = select(meta4.z, meta4.w, grp != 0u);
		let k = loadQ8x4(KVData[dataBase], kMeta);
		let v = loadQ8x4(KVData[dataBase + 32u], vMeta);`;

	const fastAccum = PAIRS.map(
		({ idx }) => `		{
			let s = subgroupAdd(dot(q${idx}, k));
			let mNew = max(m${idx}, s);
			let corr = exp2(m${idx} - mNew);
			let e = exp2(s - mNew);
			l${idx} = l${idx} * corr + e;
			o${idx} = o${idx} * corr + e * v;
			m${idx} = mNew;
		}`,
	).join("\n");

	const generalAccum = Q_INDICES.map((qi) => {
		const headUpdates = G_INDICES.map((g) => {
			const idx = qi * group + g;
			return `				{
					var s = subgroupAdd(dot(q${idx}, k));
					if (hasBias_${qi}) {
						s += subgroupAdd(rq${idx} * relVal_${qi});
					}
					let mNew = max(m${idx}, s);
					let corr = exp2(m${idx} - mNew);
					let e = exp2(s - mNew);
					l${idx} = l${idx} * corr + e;
					o${idx} = o${idx} * corr + e * v;
					m${idx} = mNew;
				}`;
		}).join("\n");
		return `		if (lValid_${qi}) {
			let qPos_${qi} = p.basePos + lIdx_${qi};
			if (t <= qPos_${qi}) {
				let dist_${qi} = qPos_${qi} - t;
				if (p.window == 0u || dist_${qi} < p.window) {
					let hasBias_${qi} = dist_${qi} < p.relExtent;
					var relVal_${qi} = 0.0;
					if (hasBias_${qi} && lane < ${D_REL}u) {
						relVal_${qi} = RelTable[dist_${qi} * ${D_REL}u + lane];
					}
${headUpdates}
				}
			}
		}`;
	}).join("\n");

	const wgDotBody = (idx: number, valExpr: string, active = "valid") => `				{
					let db = sg * 32u;
					wgDot[db + lane] = ${valExpr};
					workgroupBarrier();
					if (lane < 16u) { wgDot[db + lane] += wgDot[db + lane + 16u]; } workgroupBarrier();
					if (lane < 8u) { wgDot[db + lane] += wgDot[db + lane + 8u]; } workgroupBarrier();
					if (lane < 4u) { wgDot[db + lane] += wgDot[db + lane + 4u]; } workgroupBarrier();
					if (lane < 2u) { wgDot[db + lane] += wgDot[db + lane + 2u]; } workgroupBarrier();
					let s = wgDot[db] + wgDot[db + 1u];
					workgroupBarrier();
					if (${active}) {
						let mNew = max(m${idx}, s);
						let corr = exp2(m${idx} - mNew);
						let e = exp2(s - mNew);
						l${idx} = l${idx} * corr + e;
						o${idx} = o${idx} * corr + e * v;
						m${idx} = mNew;
					}
				}`;

	const fastAccumWg = PAIRS.map(({ idx }) => wgDotBody(idx, `dot(q${idx}, k)`)).join("\n");
	const generalAccumWg = Q_INDICES.map((qi) => {
		const headUpdates = G_INDICES.map((g) => {
			const idx = qi * group + g;
			return wgDotBody(idx, `dot(q${idx}, k) + select(0.0, rq${idx} * relVal_${qi}, hasBias_${qi})`, `active_${qi}`);
		}).join("\n");
		return `			{
				let qPos_${qi} = p.basePos + lIdx_${qi};
				let dist_${qi} = qPos_${qi} - t;
				let active_${qi} = valid && lValid_${qi} && t <= qPos_${qi} && (p.window == 0u || dist_${qi} < p.window);
				let hasBias_${qi} = active_${qi} && dist_${qi} < p.relExtent;
				var relVal_${qi} = 0.0;
				if (hasBias_${qi} && lane < ${D_REL}u) {
					relVal_${qi} = RelTable[dist_${qi} * ${D_REL}u + lane];
				}
${headUpdates}
			}`;
	}).join("\n");

	const fastLoopWg = `		for (var tb = t0; tb < t1; tb += ${subgroups}u) {
			let tRaw = tb + sg;
			let valid = tRaw < t1;
			let t = min(tRaw, t1 - 1u);
			let slotPos = select(t, t % p.ring, p.ring > 0u);
			${loadKV}
${fastAccumWg}
		}`;
	const generalLoopWg = `		for (var tb = t0; tb < t1; tb += ${subgroups}u) {
			let tRaw = tb + sg;
			let valid = tRaw < t1;
			let t = min(tRaw, t1 - 1u);
			let slotPos = select(t, t % p.ring, p.ring > 0u);
			${loadKV}
${generalAccumWg}
		}`;
	const fastLoop = useSubgroups
		? `		if (fullSubgroups) {
			for (var t = t0 + sg; t < t1; t += ${subgroups}u) {
				let slotPos = select(t, t % p.ring, p.ring > 0u);
				${loadKV}
${fastAccum}
			}
		} else {
${fastLoopWg}
		}`
		: fastLoopWg;
	const generalLoop = useSubgroups
		? `		if (fullSubgroups) {
			for (var t = t0 + sg; t < t1; t += ${subgroups}u) {
				let slotPos = select(t, t % p.ring, p.ring > 0u);
				${loadKV}
${generalAccum}
			}
		} else {
${generalLoopWg}
		}`
		: generalLoopWg;
	const sgHeader = useSubgroups
		? "enable subgroups;\nrequires subgroup_id;\ndiagnostic(off, subgroup_uniformity);\n"
		: "";
	const sgInputs = useSubgroups
		? ", @builtin(subgroup_id) sgId: u32, @builtin(subgroup_invocation_id) sgLane: u32, @builtin(subgroup_size) sgSize: u32, @builtin(num_subgroups) sgCount: u32"
		: "";
	const laneMapping = useSubgroups
		? `	let fullSubgroups = sgSize == 32u && sgCount == ${subgroups}u;
	let lane = select(lid.x, sgLane, fullSubgroups);
	let sg = select(lid.y, sgId, fullSubgroups);`
		: `	let lane = lid.x;
	let sg = lid.y;`;

	return /* wgsl */ `${sgHeader}const LOG2E: f32 = 1.4426950408889634;
${VERIFY_PARAMS_WGSL}
@group(0) @binding(1) var<storage, read> Q: array<vec4<f32>>;
${kvDecl}
@group(0) @binding(4) var<storage, read_write> Pm: array<f32>;
@group(0) @binding(5) var<storage, read_write> Pl: array<f32>;
@group(0) @binding(6) var<storage, read_write> Po: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> R: array<f32>;
@group(0) @binding(8) var<storage, read> RelTable: array<f32>;

var<workgroup> wm: array<f32, ${subgroups * totalHeadsPerWg}>;
var<workgroup> wl: array<f32, ${subgroups * totalHeadsPerWg}>;
var<workgroup> wo: array<vec4<f32>, ${subgroups * totalHeadsPerWg * 32}>;
var<workgroup> wgDot: array<f32, ${subgroups * 32}>;

@compute @workgroup_size(32, ${subgroups}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${sgInputs}) {
${laneMapping}
	let h = wg.x;
	let c = wg.y;
	let qTileBase = wg.z * ${tileQ}u;
	let numH = p.kvHeads * ${group}u;
	let qScale2 = p.scale * LOG2E;
${kvSetup}
${Q_INDICES.map(
	(qi) => `	let lIdx_${qi} = min(qTileBase + ${qi}u, p.numQueries - 1u);
	let lValid_${qi} = (qTileBase + ${qi}u) < p.numQueries;`,
).join("\n")}
${PAIRS.map(
	({ qi, g, idx }) => `	let qRow_${idx} = lIdx_${qi} * numH + h * ${group}u + ${g}u;
	let q${idx} = Q[qRow_${idx} * 32u + lane] * qScale2;
	var m${idx} = -1e30; var l${idx} = 0.0; var o${idx} = vec4<f32>(0.0);`,
).join("\n")}
	let t0 = p.start + c * p.chunkSize;
	let t1 = min(t0 + p.chunkSize, p.seqLen);
	let newestT = t1 - 1u;
	let minQPos = p.basePos + qTileBase;
	// The first query is closest to the newest key, so it reaches the bias extent last.
	let fastChunk = (p.window == 0u) && (newestT <= minQPos) && (p.relExtent == 0u || (minQPos - newestT) >= p.relExtent);

	if (fastChunk) {
${fastLoop}
	} else {
${PAIRS.map(
	({ idx }) => `		let rq${idx} = select(0.0, R[qRow_${idx} * ${D_REL}u + lane] * LOG2E, lane < ${D_REL}u);`,
).join("\n")}
${generalLoop}
	}
${PAIRS.map(
	({ idx }) => `	wo[(${idx}u * ${subgroups}u + sg) * 32u + lane] = o${idx};
	if (lane == 0u) { wm[${idx}u * ${subgroups}u + sg] = m${idx}; wl[${idx}u * ${subgroups}u + sg] = l${idx}; }`,
).join("\n")}
	workgroupBarrier();

	for (var pIdx = sg; pIdx < ${totalHeadsPerWg}u; pIdx += ${subgroups}u) {
		let qi = pIdx / ${group}u;
		let g = pIdx % ${group}u;
		if (qTileBase + qi < p.numQueries) {
			let base = pIdx * ${subgroups}u;
			var M = wm[base];
			for (var i = 1u; i < ${subgroups}u; i++) { M = max(M, wm[base + i]); }
			var L = 0.0;
			var O = vec4<f32>(0.0);
			for (var i = 0u; i < ${subgroups}u; i++) {
				let w = exp2(wm[base + i] - M);
				L += w * wl[base + i];
				O += w * wo[(base + i) * 32u + lane];
			}
			let row = ((qTileBase + qi) * numH + h * ${group}u + g) * p.chunks + c;
			Po[row * 32u + lane] = O;
			if (lane == 0u) { Pm[row] = M; Pl[row] = L; }
		}
	}
}`;
}

function dsparkVerifyCombineWGSL(group: number): string {
	if (!Number.isSafeInteger(group) || group < 1) {
		throw new RangeError(`dsparkVerifyCombineWGSL group (${group}) must be a positive integer`);
	}
	return /* wgsl */ `
const LOG2E: f32 = 1.4426950408889634;
${VERIFY_PARAMS_WGSL}
@group(0) @binding(4) var<storage, read> Pm: array<f32>;
@group(0) @binding(5) var<storage, read> Pl: array<f32>;
@group(0) @binding(6) var<storage, read> Po: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> Out: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> Sinks: array<f32>;
@group(0) @binding(9) var<storage, read> Gate: array<vec4<f32>>;

fn sigmoid4(x: vec4<f32>) -> vec4<f32> {
	let c = clamp(x, vec4<f32>(-40.0), vec4<f32>(40.0));
	return vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-c));
}

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lane = lid.x;
	let head = wg.x;
	let qi = wg.y;
	let numH = p.kvHeads * ${group}u;
	let qRow = qi * numH + head;
	let base = qRow * p.chunks;
	let useSink = (p.flags & 1u) != 0u;
	let useGate = (p.flags & 2u) != 0u;
	let sink2 = Sinks[qRow] * LOG2E;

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
	if (useGate) {
		res = res * sigmoid4(Gate[qRow * 32u + lane]);
	}
	Out[qRow * 32u + lane] = res;
}`;
}

export const DSPARK_VERIFY_COMBINE_WGSL = dsparkVerifyCombineWGSL(3);

// ------------------------------------------------------------------ DSpark Recurrent Markov Head

export function markovStepParams(stepIdx: number, rank = MARKOV_RANK): ArrayBuffer {
	if (!isVerifyU32(stepIdx) || !isVerifyU32(rank) || rank < 1) {
		throw new RangeError(`markovStepParams expects u32 stepIdx and positive u32 rank (got stepIdx=${stepIdx}, rank=${rank})`);
	}
	const buf = new ArrayBuffer(16);
	new Uint32Array(buf, 0, 2).set([stepIdx, rank]);
	return buf;
}

export const DSPARK_MARKOV_STEP_WGSL = /* wgsl */ `
struct MarkovParams { stepIdx: u32, rank: u32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<uniform> p: MarkovParams;
@group(0) @binding(1) var<storage, read> PrevToken: array<u32>;
@group(0) @binding(2) var<storage, read> MarkovW1: array<u32>;
@group(0) @binding(3) var<storage, read> RnnProj: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> Context: array<f32>;
@group(0) @binding(5) var<storage, read_write> State: array<f32>;
@group(0) @binding(6) var<storage, read_write> Latent: array<f32>;

var<workgroup> wgIn: array<vec4<f32>, 128>;

fn bf16Dot8(w: vec4<u32>, xLo: vec4<f32>, xHi: vec4<f32>) -> f32 {
	let wLo = vec4<f32>(
		bitcast<f32>(w.x << 16u), bitcast<f32>(w.x & 0xffff0000u),
		bitcast<f32>(w.y << 16u), bitcast<f32>(w.y & 0xffff0000u),
	);
	let wHi = vec4<f32>(
		bitcast<f32>(w.z << 16u), bitcast<f32>(w.z & 0xffff0000u),
		bitcast<f32>(w.w << 16u), bitcast<f32>(w.w & 0xffff0000u),
	);
	return dot(wLo, xLo) + dot(wHi, xHi);
}

fn sigmoid1(x: f32) -> f32 {
	let c = clamp(x, -40.0, 40.0);
	return 1.0 / (1.0 + exp(-c));
}

fn tanh1(x: f32) -> f32 {
	return tanh(clamp(x, -20.0, 20.0));
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
	let i = lid.x;
	let tok = PrevToken[0];
	if (i < 64u) {
		wgIn[i] = vec4<f32>(State[i * 4u], State[i * 4u + 1u], State[i * 4u + 2u], State[i * 4u + 3u]);
		let wBase = tok * 128u + i * 2u;
		let wa = MarkovW1[wBase];
		let wb = MarkovW1[wBase + 1u];
		wgIn[64u + i] = vec4<f32>(
			bitcast<f32>(wa << 16u), bitcast<f32>(wa & 0xffff0000u),
			bitcast<f32>(wb << 16u), bitcast<f32>(wb & 0xffff0000u),
		);
	}
	workgroupBarrier();

	let ctxBase = p.stepIdx * 768u;
	var gAcc = Context[ctxBase + i];
	var cAcc = Context[ctxBase + 256u + i];
	var oAcc = Context[ctxBase + 512u + i];
	let gRow = i * 64u;
	let cRow = (256u + i) * 64u;
	let oRow = (512u + i) * 64u;

	for (var k = 0u; k < 64u; k++) {
		let xLo = wgIn[k * 2u];
		let xHi = wgIn[k * 2u + 1u];
		gAcc += bf16Dot8(RnnProj[gRow + k], xLo, xHi);
		cAcc += bf16Dot8(RnnProj[cRow + k], xLo, xHi);
		oAcc += bf16Dot8(RnnProj[oRow + k], xLo, xHi);
	}
	let prevS = State[i];
	let gate = sigmoid1(gAcc);
	let cand = tanh1(cAcc);
	workgroupBarrier();
	State[i] = gate * prevS + (1.0 - gate) * cand;
	Latent[i] = tanh1(oAcc);
}`;

export function chunkTopKParams(validVocab: number, stride = validVocab, numChunks = SCREEN_CHUNKS, k = SCREEN_K): ArrayBuffer {
	if (
		!isVerifyU32(validVocab) ||
		validVocab < 1 ||
		!isVerifyU32(stride) ||
		stride < validVocab ||
		!isVerifyU32(numChunks) ||
		numChunks < 1 ||
		!isVerifyU32(k) ||
		k < 1
	) {
		throw new RangeError(
			`chunkTopKParams invalid args (validVocab=${validVocab}, stride=${stride}, numChunks=${numChunks}, k=${k})`,
		);
	}
	const buf = new ArrayBuffer(16);
	new Uint32Array(buf, 0, 4).set([validVocab, stride, numChunks, k]);
	return buf;
}

export function dsparkChunkTopKWGSL(k = SCREEN_K, preservePadding = false): string {
	if (!Number.isSafeInteger(k) || k < 1 || k > 64) {
		throw new RangeError(`dsparkChunkTopKWGSL k (${k}) must be an integer in 1..64`);
	}
	const paddingId = preservePadding ? "0xffffffffu" : "v0";
	return /* wgsl */ `
struct TopKParams { validVocab: u32, stride: u32, numChunks: u32, k: u32 }
@group(0) @binding(0) var<uniform> p: TopKParams;
@group(0) @binding(1) var<storage, read> StaticLogits: array<f32>;
@group(0) @binding(2) var<storage, read_write> CandVals: array<f32>;
@group(0) @binding(3) var<storage, read_write> CandIds: array<u32>;

var<workgroup> wgVal: array<f32, 64>;
var<workgroup> wgId: array<u32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let tid = lid.x;
	let c = wg.x;
	let r = wg.y;
	let chunk = (p.validVocab + p.numChunks - 1u) / p.numChunks;
	let v0 = c * chunk;
	let v1 = min(p.validVocab, v0 + chunk);

	var lv: array<f32, ${k}>;
	var li: array<u32, ${k}>;
	for (var j = 0u; j < ${k}u; j++) { lv[j] = -1e30; li[j] = 0xffffffffu; }

	let rowBase = r * p.stride;
	for (var v = v0 + tid; v < v1; v += 64u) {
		let x = StaticLogits[rowBase + v];
		if (x > lv[${k - 1}u] || (x == lv[${k - 1}u] && v < li[${k - 1}u])) {
			var pos = ${k - 1}u;
			while (pos > 0u && (x > lv[pos - 1u] || (x == lv[pos - 1u] && v < li[pos - 1u]))) {
				lv[pos] = lv[pos - 1u];
				li[pos] = li[pos - 1u];
				pos -= 1u;
			}
			lv[pos] = x;
			li[pos] = v;
		}
	}

	var head = 0u;
	let outBase = (r * p.numChunks + c) * ${k}u;
	for (var round = 0u; round < ${k}u; round++) {
		wgVal[tid] = select(-1e30, lv[head], head < ${k}u);
		wgId[tid] = select(0xffffffffu, li[head], head < ${k}u);
		workgroupBarrier();
		for (var s = 32u; s > 0u; s >>= 1u) {
			if (tid < s) {
				let ov = wgVal[tid + s];
				let oi = wgId[tid + s];
				let bv = wgVal[tid];
				let bi = wgId[tid];
				if (ov > bv || (ov == bv && oi < bi)) {
					wgVal[tid] = ov;
					wgId[tid] = oi;
				}
			}
			workgroupBarrier();
		}
		let winV = wgVal[0];
		let winI = wgId[0];
		if (tid == 0u) {
			CandVals[outBase + round] = winV;
			CandIds[outBase + round] = select(${paddingId}, winI, winI < p.validVocab);
		}
		if (head < ${k}u && li[head] == winI) { head += 1u; }
		workgroupBarrier();
	}
}`;
}

export const SCREEN_FAST_MAX_CHUNK = 1024;

/**
 * Fast 2D-batched `(SCREEN_CHUNKS, numRows)` ChunkTopK staging each chunk's logits (`<= 1024` floats)
 * once in workgroup SRAM with zero thread-private array spill and 2-barrier subgroup reduction
 * (`4.99x` faster on M5 Max vs `dsparkChunkTopKWGSL`, 0-ULP bit-identical tie-breaking).
 * Requires `ceil(validVocab / numChunks) <= SCREEN_FAST_MAX_CHUNK` (`782 <= 1024` for Inkling 2 Mini).
 */
export function dsparkChunkTopKFastWGSL(k = SCREEN_K, useSubgroups32 = true, preservePadding = false): string {
	const paddingId = preservePadding ? "0xffffffffu" : "v0";
	if (!Number.isSafeInteger(k) || k < 1 || k > 64) {
		throw new RangeError(`dsparkChunkTopKFastWGSL k (${k}) must be in 1..64`);
	}
	if (useSubgroups32) {
		return /* wgsl */ `enable subgroups;
requires subgroup_id;
diagnostic(off, subgroup_uniformity);
struct TopKParams { validVocab: u32, stride: u32, numChunks: u32, k: u32 }
@group(0) @binding(0) var<uniform> p: TopKParams;
@group(0) @binding(1) var<storage, read> StaticLogits: array<f32>;
@group(0) @binding(2) var<storage, read_write> CandVals: array<f32>;
@group(0) @binding(3) var<storage, read_write> CandIds: array<u32>;

var<workgroup> shVals: array<f32, ${SCREEN_FAST_MAX_CHUNK}>;
var<workgroup> sgBestV: array<f32, 2>;
var<workgroup> sgBestI: array<u32, 2>;

@compute @workgroup_size(64, 1, 1)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_invocation_id) sgLane: u32,
	@builtin(subgroup_id) sgId: u32,
) {
	let tid = lid.x;
	let c = wg.x;
	let r = wg.y;
	let chunk = (p.validVocab + p.numChunks - 1u) / p.numChunks;
	let v0 = c * chunk;
	let v1 = min(p.validVocab, v0 + chunk);
	let n = select(0u, v1 - v0, v1 > v0);
	let rowBase = r * p.stride + v0;

	for (var i = tid; i < n; i += 64u) {
		shVals[i] = StaticLogits[rowBase + i];
	}
	workgroupBarrier();

	let outBase = (r * p.numChunks + c) * ${k}u;
	for (var round = 0u; round < ${k}u; round++) {
		var bv = -1e30;
		var bi = 0xffffffffu;
		for (var i = tid; i < n; i += 64u) {
			let x = shVals[i];
			if (x > bv || (x == bv && i < bi)) { bv = x; bi = i; }
		}
		let maxV = subgroupMax(bv);
		let tieI = select(0xffffffffu, bi, bv == maxV);
		let minI = subgroupMin(tieI);
		if (sgLane == 0u) {
			sgBestV[sgId] = maxV;
			sgBestI[sgId] = minI;
		}
		workgroupBarrier();
		if (tid == 0u) {
			let vA = sgBestV[0]; let iA = sgBestI[0];
			let vB = sgBestV[1]; let iB = sgBestI[1];
			let winA = vA > vB || (vA == vB && iA <= iB);
			let wv = select(vB, vA, winA);
			let wi = select(iB, iA, winA);
			CandVals[outBase + round] = wv;
			CandIds[outBase + round] = select(${paddingId}, v0 + wi, wi < n);
			if (wi < n) { shVals[wi] = -3.4028234e38; }
		}
		workgroupBarrier();
	}
}`;
	}
	return /* wgsl */ `
struct TopKParams { validVocab: u32, stride: u32, numChunks: u32, k: u32 }
@group(0) @binding(0) var<uniform> p: TopKParams;
@group(0) @binding(1) var<storage, read> StaticLogits: array<f32>;
@group(0) @binding(2) var<storage, read_write> CandVals: array<f32>;
@group(0) @binding(3) var<storage, read_write> CandIds: array<u32>;

var<workgroup> shVals: array<f32, ${SCREEN_FAST_MAX_CHUNK}>;
var<workgroup> wgVal: array<f32, 64>;
var<workgroup> wgId: array<u32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let tid = lid.x;
	let c = wg.x;
	let r = wg.y;
	let chunk = (p.validVocab + p.numChunks - 1u) / p.numChunks;
	let v0 = c * chunk;
	let v1 = min(p.validVocab, v0 + chunk);
	let n = select(0u, v1 - v0, v1 > v0);
	let rowBase = r * p.stride + v0;

	for (var i = tid; i < n; i += 64u) {
		shVals[i] = StaticLogits[rowBase + i];
	}
	workgroupBarrier();

	let outBase = (r * p.numChunks + c) * ${k}u;
	for (var round = 0u; round < ${k}u; round++) {
		var bv = -1e30;
		var bi = 0xffffffffu;
		for (var i = tid; i < n; i += 64u) {
			let x = shVals[i];
			if (x > bv || (x == bv && i < bi)) { bv = x; bi = i; }
		}
		wgVal[tid] = bv;
		wgId[tid] = bi;
		workgroupBarrier();
		for (var s = 32u; s > 0u; s >>= 1u) {
			if (tid < s) {
				let ov = wgVal[tid + s];
				let oi = wgId[tid + s];
				let cv = wgVal[tid];
				let ci = wgId[tid];
				if (ov > cv || (ov == cv && oi < ci)) {
					wgVal[tid] = ov;
					wgId[tid] = oi;
				}
			}
			workgroupBarrier();
		}
		if (tid == 0u) {
			let wv = wgVal[0];
			let wi = wgId[0];
			CandVals[outBase + round] = wv;
			CandIds[outBase + round] = select(${paddingId}, v0 + wi, wi < n);
			if (wi < n) { shVals[wi] = -3.4028234e38; }
		}
		workgroupBarrier();
	}
}`;
}

export function screenedFoldParams(stepIdx: number, numCandidates = SCREEN_TOTAL, rank = MARKOV_RANK, softcap = LOGIT_SOFTCAP): ArrayBuffer {
	if (
		!isVerifyU32(stepIdx) ||
		!isVerifyU32(numCandidates) ||
		numCandidates < 1 ||
		!isVerifyU32(rank) ||
		rank < 1 ||
		!Number.isFinite(softcap) ||
		softcap < 0
	) {
		throw new RangeError(
			`screenedFoldParams invalid args (stepIdx=${stepIdx}, numCandidates=${numCandidates}, rank=${rank}, softcap=${softcap})`,
		);
	}
	const buf = new ArrayBuffer(16);
	new Uint32Array(buf, 0, 3).set([stepIdx, numCandidates, rank]);
	new Float32Array(buf, 12, 1)[0] = softcap;
	return buf;
}

export function dsparkScreenedFoldWGSL(useSubgroups: boolean): string {
	if (useSubgroups) {
		return /* wgsl */ `enable subgroups;
diagnostic(off, subgroup_uniformity);
struct FoldParams { stepIdx: u32, numCandidates: u32, rank: u32, softcap: f32 }
@group(0) @binding(0) var<uniform> p: FoldParams;
@group(0) @binding(1) var<storage, read> FoldW: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> Latent: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> CandVals: array<f32>;
@group(0) @binding(4) var<storage, read> CandIds: array<u32>;
@group(0) @binding(5) var<storage, read_write> BlockBestVal: array<f32>;
@group(0) @binding(6) var<storage, read_write> BlockBestId: array<u32>;

var<workgroup> wgV: array<f32, 4>;
var<workgroup> wgI: array<u32, 4>;

fn bf16Dot8(w: vec4<u32>, xLo: vec4<f32>, xHi: vec4<f32>) -> f32 {
	let wLo = vec4<f32>(
		bitcast<f32>(w.x << 16u), bitcast<f32>(w.x & 0xffff0000u),
		bitcast<f32>(w.y << 16u), bitcast<f32>(w.y & 0xffff0000u),
	);
	let wHi = vec4<f32>(
		bitcast<f32>(w.z << 16u), bitcast<f32>(w.z & 0xffff0000u),
		bitcast<f32>(w.w << 16u), bitcast<f32>(w.w & 0xffff0000u),
	);
	return dot(wLo, xLo) + dot(wHi, xHi);
}

@compute @workgroup_size(32, 4, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lane = lid.x;
	let sg = lid.y;
	let rowBase = p.stepIdx * p.numCandidates;
	let tileStart = wg.x * 64u;
	let xLo = Latent[lane * 2u];
	let xHi = Latent[lane * 2u + 1u];

	var bestV = -1e30;
	var bestI = 0xffffffffu;
	for (var off = sg; off < 64u; off += 4u) {
		let j = tileStart + off;
		if (j < p.numCandidates) {
			let tokId = CandIds[rowBase + j];
			let dynDot = subgroupAdd(bf16Dot8(FoldW[tokId * 32u + lane], xLo, xHi));
			if (lane == 0u) {
				let raw = CandVals[rowBase + j] + dynDot;
				let v = select(raw, p.softcap * tanh(clamp(raw / p.softcap, -20.0, 20.0)), p.softcap > 0.0);
				if (v > bestV || (v == bestV && tokId < bestI)) {
					bestV = v;
					bestI = tokId;
				}
			}
		}
	}
	if (lane == 0u) { wgV[sg] = bestV; wgI[sg] = bestI; }
	workgroupBarrier();
	if (sg == 0u && lane == 0u) {
		var bv = wgV[0];
		var bi = wgI[0];
		for (var s = 1u; s < 4u; s++) {
			if (wgV[s] > bv || (wgV[s] == bv && wgI[s] < bi)) { bv = wgV[s]; bi = wgI[s]; }
		}
		BlockBestVal[wg.x] = bv;
		BlockBestId[wg.x] = bi;
	}
}`;
	}
	return /* wgsl */ `
struct FoldParams { stepIdx: u32, numCandidates: u32, rank: u32, softcap: f32 }
@group(0) @binding(0) var<uniform> p: FoldParams;
@group(0) @binding(1) var<storage, read> FoldW: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> Latent: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> CandVals: array<f32>;
@group(0) @binding(4) var<storage, read> CandIds: array<u32>;
@group(0) @binding(5) var<storage, read_write> BlockBestVal: array<f32>;
@group(0) @binding(6) var<storage, read_write> BlockBestId: array<u32>;

var<workgroup> wgV: array<f32, 4>;
var<workgroup> wgI: array<u32, 4>;
var<workgroup> wgDot: array<f32, 128>;

fn bf16Dot8(w: vec4<u32>, xLo: vec4<f32>, xHi: vec4<f32>) -> f32 {
	let wLo = vec4<f32>(
		bitcast<f32>(w.x << 16u), bitcast<f32>(w.x & 0xffff0000u),
		bitcast<f32>(w.y << 16u), bitcast<f32>(w.y & 0xffff0000u),
	);
	let wHi = vec4<f32>(
		bitcast<f32>(w.z << 16u), bitcast<f32>(w.z & 0xffff0000u),
		bitcast<f32>(w.w << 16u), bitcast<f32>(w.w & 0xffff0000u),
	);
	return dot(wLo, xLo) + dot(wHi, xHi);
}

@compute @workgroup_size(32, 4, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lane = lid.x;
	let sg = lid.y;
	let rowBase = p.stepIdx * p.numCandidates;
	let tileStart = wg.x * 64u;
	let xLo = Latent[lane * 2u];
	let xHi = Latent[lane * 2u + 1u];
	let db = sg * 32u;

	var bestV = -1e30;
	var bestI = 0xffffffffu;
	for (var step = 0u; step < 16u; step++) {
		let j = tileStart + step * 4u + sg;
		let valid = j < p.numCandidates;
		var tokId = 0u;
		var partial = 0.0;
		if (valid) {
			tokId = CandIds[rowBase + j];
			partial = bf16Dot8(FoldW[tokId * 32u + lane], xLo, xHi);
		}
		wgDot[db + lane] = partial;
		workgroupBarrier();
		if (lane < 16u) { wgDot[db + lane] += wgDot[db + lane + 16u]; } workgroupBarrier();
		if (lane < 8u) { wgDot[db + lane] += wgDot[db + lane + 8u]; } workgroupBarrier();
		if (lane < 4u) { wgDot[db + lane] += wgDot[db + lane + 4u]; } workgroupBarrier();
		if (lane < 2u) { wgDot[db + lane] += wgDot[db + lane + 2u]; } workgroupBarrier();
		let dynDot = wgDot[db] + wgDot[db + 1u];
		workgroupBarrier();
		if (valid && lane == 0u) {
			let raw = CandVals[rowBase + j] + dynDot;
			let v = select(raw, p.softcap * tanh(clamp(raw / p.softcap, -20.0, 20.0)), p.softcap > 0.0);
			if (v > bestV || (v == bestV && tokId < bestI)) {
				bestV = v;
				bestI = tokId;
			}
		}
	}
	if (lane == 0u) { wgV[sg] = bestV; wgI[sg] = bestI; }
	workgroupBarrier();
	if (sg == 0u && lane == 0u) {
		var bv = wgV[0];
		var bi = wgI[0];
		for (var s = 1u; s < 4u; s++) {
			if (wgV[s] > bv || (wgV[s] == bv && wgI[s] < bi)) { bv = wgV[s]; bi = wgI[s]; }
		}
		BlockBestVal[wg.x] = bv;
		BlockBestId[wg.x] = bi;
	}
}`;
}

export const DSPARK_SCREENED_FOLD_WGSL = dsparkScreenedFoldWGSL(true);

export const DSPARK_FINAL_ARGMAX_WGSL = /* wgsl */ `
struct ReduceParams { stepIdx: u32, numBlocks: u32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<uniform> p: ReduceParams;
@group(0) @binding(1) var<storage, read> BlockBestVal: array<f32>;
@group(0) @binding(2) var<storage, read> BlockBestId: array<u32>;
@group(0) @binding(3) var<storage, read_write> PrevToken: array<u32>;
@group(0) @binding(4) var<storage, read_write> DraftOut: array<u32>;

var<workgroup> wgV: array<f32, 64>;
var<workgroup> wgI: array<u32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
	let tid = lid.x;
	var bv = -1e30;
	var bi = 0xffffffffu;
	for (var i = tid; i < p.numBlocks; i += 64u) {
		let v = BlockBestVal[i];
		let id = BlockBestId[i];
		if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
	}
	wgV[tid] = bv;
	wgI[tid] = bi;
	workgroupBarrier();
	for (var s = 32u; s > 0u; s >>= 1u) {
		if (tid < s) {
			if (wgV[tid + s] > wgV[tid] || (wgV[tid + s] == wgV[tid] && wgI[tid + s] < wgI[tid])) {
				wgV[tid] = wgV[tid + s];
				wgI[tid] = wgI[tid + s];
			}
		}
		workgroupBarrier();
	}
	if (tid == 0u) {
		PrevToken[0] = wgI[0];
		DraftOut[p.stepIdx] = wgI[0];
	}
}`;

export interface DSparkVerifyPipelines {
	partialF16: GPUComputePipeline;
	partialQ8: GPUComputePipeline;
	combine: GPUComputePipeline;
	markovStep: GPUComputePipeline;
	chunkTopK: GPUComputePipeline;
	screenedFold: GPUComputePipeline;
	finalArgmax: GPUComputePipeline;
	tileQ: number;
}

export function createDSparkVerifyPipelines(device: GPUDevice, group = 3, tileQ = 2): DSparkVerifyPipelines {
	const info = (device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }).adapterInfo;
	const wgslFeatures = globalThis.navigator?.gpu?.wgslLanguageFeatures;
	const hasSubgroupId = typeof wgslFeatures?.has === "function" && wgslFeatures.has("subgroup_id");
	const useSubgroups =
		device.features.has("subgroups") &&
		hasSubgroupId &&
		info?.subgroupMinSize === 32 && info.subgroupMaxSize === 32;
	const make = (code: string) =>
		device.createComputePipeline({
			layout: "auto",
			compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
		});
	return {
		partialF16: make(dsparkVerifyPartialWGSL(group, "f16", tileQ, useSubgroups)),
		partialQ8: make(dsparkVerifyPartialWGSL(group, "q8", tileQ, useSubgroups)),
		combine: make(dsparkVerifyCombineWGSL(group)),
		markovStep: make(DSPARK_MARKOV_STEP_WGSL),
		chunkTopK: make(dsparkChunkTopKWGSL(SCREEN_K)),
		screenedFold: make(dsparkScreenedFoldWGSL(useSubgroups)),
		finalArgmax: make(DSPARK_FINAL_ARGMAX_WGSL),
		tileQ,
	};
}

// ------------------------------------------------------------------ Self-Contained CPU References

function singleQueryInklingAttentionRef(
	q: Float32Array,
	keys: Float32Array,
	values: Float32Array,
	r: Float32Array,
	relTable: Float32Array,
	sinks: Float32Array,
	gate: Float32Array,
	kvHeads: number,
	group: number,
	seqLen: number,
	window: number,
	ring: number,
	relExtent: number,
	useSink: boolean,
	useGate: boolean,
	scale: number,
): Float32Array {
	const start = window > 0 ? Math.max(0, seqLen - window) : 0;
	const heads = kvHeads * group;
	const qPos = seqLen - 1;
	const out = new Float32Array(heads * HEAD_DIM);
	for (let qh = 0; qh < heads; qh++) {
		const kvH = Math.floor(qh / group);
		const scores: number[] = [];
		let maxScore = useSink ? sinks[qh]! : -Infinity;
		for (let t = start; t < seqLen; t++) {
			const slotPos = ring > 0 ? t % ring : t;
			const kvOff = (slotPos * kvHeads + kvH) * HEAD_DIM;
			let dotQK = 0;
			for (let d = 0; d < HEAD_DIM; d++) dotQK += q[qh * HEAD_DIM + d]! * keys[kvOff + d]!;
			let s = dotQK * scale;
			const dist = qPos - t;
			if (dist < relExtent) {
				let bias = 0;
				const rOff = qh * D_REL;
				const tabOff = dist * D_REL;
				for (let d = 0; d < D_REL; d++) bias += r[rOff + d]! * relTable[tabOff + d]!;
				s += bias;
			}
			scores.push(s);
			if (s > maxScore) maxScore = s;
		}
		let denom = useSink ? Math.exp(sinks[qh]! - maxScore) : 0;
		const weights = new Float64Array(scores.length);
		for (let i = 0; i < scores.length; i++) {
			const e = Math.exp(scores[i]! - maxScore);
			weights[i] = e;
			denom += e;
		}
		const acc = new Float64Array(HEAD_DIM);
		for (let i = 0; i < scores.length; i++) {
			const t = start + i;
			const slotPos = ring > 0 ? t % ring : t;
			const kvOff = (slotPos * kvHeads + kvH) * HEAD_DIM;
			const prob = weights[i]! / denom;
			for (let d = 0; d < HEAD_DIM; d++) acc[d]! += prob * values[kvOff + d]!;
		}
		for (let d = 0; d < HEAD_DIM; d++) {
			let val = acc[d]!;
			if (useGate) {
				const g = Math.max(-40, Math.min(40, gate[qh * HEAD_DIM + d]!));
				val *= 1 / (1 + Math.exp(-g));
			}
			out[qh * HEAD_DIM + d] = val;
		}
	}
	return out;
}

export function referenceVerifyAttention(
	qAll: Float32Array,
	keys: Float32Array,
	values: Float32Array,
	rAll: Float32Array,
	relTable: Float32Array,
	sinksAll: Float32Array,
	gateAll: Float32Array,
	kvHeads: number,
	group: number,
	step: VerifyAttentionStep,
	scale = 1 / Math.sqrt(HEAD_DIM),
): Float32Array {
	const heads = kvHeads * group;
	const basePos = step.seqLen - step.numQueries;
	const relExtent = step.relExtent ?? REL_EXTENT;
	const useSink = step.useSink !== false;
	const useGate = step.useGate !== false;
	const out = new Float32Array(step.numQueries * heads * HEAD_DIM);
	for (let qi = 0; qi < step.numQueries; qi++) {
		const res = singleQueryInklingAttentionRef(
			qAll.subarray(qi * heads * HEAD_DIM, (qi + 1) * heads * HEAD_DIM),
			keys,
			values,
			rAll.subarray(qi * heads * D_REL, (qi + 1) * heads * D_REL),
			relTable,
			sinksAll.subarray(qi * heads, (qi + 1) * heads),
			gateAll.subarray(qi * heads * HEAD_DIM, (qi + 1) * heads * HEAD_DIM),
			kvHeads,
			group,
			basePos + qi + 1,
			step.window,
			step.ring,
			relExtent,
			useSink,
			useGate,
			scale,
		);
		out.set(res, qi * heads * HEAD_DIM);
	}
	return out;
}

export function referenceBf16DotRows(wPacked: Uint32Array, x: Float32Array, rows: number, cols: number): Float32Array {
	const w = unpackBf16(wPacked);
	const out = new Float32Array(rows);
	for (let r = 0; r < rows; r++) {
		let acc = 0;
		const off = r * cols;
		for (let c = 0; c < cols; c++) acc += w[off + c]! * x[c]!;
		out[r] = acc;
	}
	return out;
}

export function referenceMarkovStep(
	state: Float32Array,
	prevToken: number,
	markovW1Packed: Uint32Array,
	rnnProjPacked: Uint32Array,
	contextStep: Float32Array,
): { nextState: Float32Array; latent: Float32Array } {
	const w1Row = unpackBf16(markovW1Packed.subarray(prevToken * (MARKOV_RANK / 2), (prevToken + 1) * (MARKOV_RANK / 2)));
	const rnnW = unpackBf16(rnnProjPacked);
	const inp = new Float64Array(2 * MARKOV_RANK);
	for (let i = 0; i < MARKOV_RANK; i++) {
		inp[i] = state[i]!;
		inp[MARKOV_RANK + i] = w1Row[i]!;
	}
	const raw = new Float64Array(3 * MARKOV_RANK);
	for (let r = 0; r < 3 * MARKOV_RANK; r++) {
		let acc = contextStep[r]!;
		const off = r * (2 * MARKOV_RANK);
		for (let c = 0; c < 2 * MARKOV_RANK; c++) acc += rnnW[off + c]! * inp[c]!;
		raw[r] = acc;
	}
	const nextState = new Float32Array(MARKOV_RANK);
	const latent = new Float32Array(MARKOV_RANK);
	for (let i = 0; i < MARKOV_RANK; i++) {
		const g = 1 / (1 + Math.exp(-Math.max(-40, Math.min(40, raw[i]!))));
		const cand = Math.tanh(Math.max(-20, Math.min(20, raw[MARKOV_RANK + i]!)));
		nextState[i] = g * state[i]! + (1 - g) * cand;
		latent[i] = Math.tanh(Math.max(-20, Math.min(20, raw[2 * MARKOV_RANK + i]!)));
	}
	return { nextState, latent };
}

export interface GreedyVerifyOutcome {
	acceptedDrafts: number;
	emittedTokens: number[];
	nextKvLen: number;
	convRestoreStep: number;
}

export function verifyGreedyDraft(
	baseKvLen: number,
	draftTokens: readonly number[],
	targetSamples: readonly number[],
): GreedyVerifyOutcome {
	if (!Number.isSafeInteger(baseKvLen) || baseKvLen < 0) {
		throw new RangeError(`baseKvLen (${baseKvLen}) must be a non-negative integer`);
	}
	if (targetSamples.length !== draftTokens.length + 1) {
		throw new RangeError("targetSamples must have length draftTokens.length + 1");
	}
	let accepted = 0;
	const emitted: number[] = [];
	while (accepted < draftTokens.length && targetSamples[accepted] === draftTokens[accepted]) {
		emitted.push(draftTokens[accepted]!);
		accepted++;
	}
	emitted.push(targetSamples[accepted]!);
	return {
		acceptedDrafts: accepted,
		emittedTokens: emitted,
		nextKvLen: baseKvLen + accepted + 1,
		convRestoreStep: accepted,
	};
}
