// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Q4G64: the 4-bit weight layout the WebGPU kernels read directly. It is MLX's affine 4-bit format
// (mx.quantize(w, group_size=64, bits=4)), so an MLX export can be copied without re-quantizing; only
// the scale/bias dtype changes (bf16 -> f16, interleaved into one u32 per group).
//
// A weight matrix W has `rows` outputs and `cols` inputs (row-major, y = W·x), cols % 64 === 0.
// Each run of 64 inputs of one row is a group:  value = scale * q + bias,  q in 0..15.
// Two flat little-endian arrays:
//   qweight:    u32[rows * cols / 8]. Word n*(cols/8) + k/8 holds inputs k..k+7 of row n;
//               nibble i (bits 4i..4i+3) is input k+i (MLX's packing order).
//   scaleBias:  u32[rows * cols / 64]. Group g = n*(cols/64) + k/64 is pack2x16float(scale, bias)
//               (low half = scale, high half = bias); the GPU reads it with unpack2x16float.
// MoE experts with the same shape are stacked along rows: expert e, row n is row e*rows + n.
// 4.5 bits per weight.

export const Q4_GROUP = 64;

export interface Q4Matrix {
	rows: number;
	cols: number;
	qweight: Uint32Array;
	scaleBias: Uint32Array;
}

function validateQ4Shape(rows: number, cols: number): void {
	if (!Number.isSafeInteger(rows) || rows < 1) {
		throw new RangeError(`rows (${rows}) must be a positive safe integer`);
	}
	if (!Number.isSafeInteger(cols) || cols < Q4_GROUP || cols % Q4_GROUP !== 0) {
		throw new RangeError(`cols (${cols}) must be a positive multiple of ${Q4_GROUP}`);
	}
	if (!Number.isSafeInteger(rows * cols)) {
		throw new RangeError(`rows * cols (${rows} * ${cols}) exceeds safe integer range`);
	}
}

export function q4ByteLength(rows: number, cols: number): number {
	validateQ4Shape(rows, cols);
	return (rows * cols) / 2 + ((rows * cols) / Q4_GROUP) * 4;
}

const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);

/** Round-to-nearest-even float32 -> IEEE half bits. */
export function toF16Bits(value: number): number {
	f32[0] = value;
	const x = u32[0]!;
	const sign = (x >>> 16) & 0x8000;
	const exp = (x >>> 23) & 0xff;
	let mant = x & 0x7fffff;
	if (exp === 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0);
	const e = exp - 127 + 15;
	if (e >= 0x1f) return sign | 0x7c00;
	if (e <= 0) {
		if (e < -10) return sign;
		mant |= 0x800000;
		const shift = 14 - e;
		let half = mant >>> shift;
		const rem = mant & ((1 << shift) - 1);
		const mid = 1 << (shift - 1);
		if (rem > mid || (rem === mid && (half & 1))) half++;
		return sign | half;
	}
	let half = (e << 10) | (mant >>> 13);
	const rem = mant & 0x1fff;
	if (rem > 0x1000 || (rem === 0x1000 && (half & 1))) half++;
	return sign | half;
}

export function fromF16Bits(h: number): number {
	const sign = h & 0x8000 ? -1 : 1;
	const exp = (h >>> 10) & 0x1f;
	const mant = h & 0x3ff;
	if (exp === 0) return sign * mant * 2 ** -24;
	if (exp === 0x1f) return mant ? NaN : sign * Infinity;
	return sign * (1 + mant / 1024) * 2 ** (exp - 15);
}

/** MLX-style affine quantization (scale = (max - min) / 15, bias = min), f16 scale and bias. */
export function quantizeQ4(weights: Float32Array, rows: number, cols: number): Q4Matrix {
	validateQ4Shape(rows, cols);
	if (weights.length !== rows * cols) throw new RangeError("weights.length must equal rows * cols");
	const groups = (rows * cols) / Q4_GROUP;
	const qweight = new Uint32Array((rows * cols) / 8);
	const scaleBias = new Uint32Array(groups);
	for (let g = 0; g < groups; g++) {
		const base = g * Q4_GROUP;
		let lo = Infinity;
		let hi = -Infinity;
		for (let i = 0; i < Q4_GROUP; i++) {
			const w = weights[base + i]!;
			if (!Number.isFinite(w)) throw new RangeError(`weights[${base + i}] must be finite (got ${w})`);
			lo = Math.min(lo, w);
			hi = Math.max(hi, w);
		}
		const scaleBits = toF16Bits((hi - lo) / 15);
		const biasBits = toF16Bits(lo);
		const scale = fromF16Bits(scaleBits);
		const bias = fromF16Bits(biasBits);
		if (!Number.isFinite(scale) || !Number.isFinite(bias)) {
			throw new RangeError(`Q4 group ${g} range [${lo}, ${hi}] overflows FP16 scale/bias`);
		}
		scaleBias[g] = scaleBits | (biasBits << 16);
		for (let i = 0; i < Q4_GROUP; i++) {
			const q = scale > 0 ? Math.min(15, Math.max(0, Math.round((weights[base + i]! - bias) / scale))) : 0;
			qweight[(base + i) >> 3]! |= q << (((base + i) & 7) * 4);
		}
	}
	return { rows, cols, qweight, scaleBias };
}

export function dequantizeQ4(m: Q4Matrix): Float32Array {
	validateQ4Shape(m.rows, m.cols);
	const needQ = (m.rows * m.cols) / 8;
	const needSb = (m.rows * m.cols) / Q4_GROUP;
	if (m.qweight.length < needQ) throw new RangeError(`qweight.length (${m.qweight.length}) < ${needQ}`);
	if (m.scaleBias.length < needSb) throw new RangeError(`scaleBias.length (${m.scaleBias.length}) < ${needSb}`);
	const out = new Float32Array(m.rows * m.cols);
	for (let i = 0; i < out.length; i++) {
		const sb = m.scaleBias[(i / Q4_GROUP) | 0]!;
		const q = (m.qweight[i >> 3]! >>> ((i & 7) * 4)) & 0xf;
		out[i] = fromF16Bits(sb & 0xffff) * q + fromF16Bits(sb >>> 16);
	}
	return out;
}

/** FP32 reference y = W·x (W row-major, rows × cols), accumulated in float64. */
export function referenceMatVec(weights: Float32Array, rows: number, cols: number, x: Float32Array): Float32Array {
	if (!Number.isSafeInteger(rows) || rows < 1 || !Number.isSafeInteger(cols) || cols < 1 || !Number.isSafeInteger(rows * cols)) {
		throw new RangeError(`rows (${rows}) and cols (${cols}) must be positive safe integers`);
	}
	if (weights.length < rows * cols) throw new RangeError(`weights.length (${weights.length}) < rows * cols (${rows * cols})`);
	if (x.length < cols) throw new RangeError(`x.length (${x.length}) < cols (${cols})`);
	const y = new Float32Array(rows);
	for (let n = 0; n < rows; n++) {
		let acc = 0;
		const base = n * cols;
		for (let k = 0; k < cols; k++) acc += weights[base + k]! * x[k]!;
		y[n] = acc;
	}
	return y;
}

/** Deterministic xorshift32 generator for reproducible test tensors. */
export function seededRandom(seed: number): () => number {
	let s = seed >>> 0 || 1;
	return () => {
		s ^= s << 13;
		s >>>= 0;
		s ^= s >>> 17;
		s ^= s << 5;
		s >>>= 0;
		return s / 0x100000000;
	};
}
