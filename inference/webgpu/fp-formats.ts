// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Native floating-point block weight codecs matching the published thinkingmachines/Inkling-2-Mini
// checkpoint (commit fcd43a4241eb71e9f56f5f4d4bb125438cc613d9, 40 NVFP4 + 8 MXFP8 expert tensors):
//
//   NVFP4 (layers 0..19, 44 of 48 logical visits, group_size = 16, 4.5 bits/weight):
//     weight:       u8[rows * cols / 2] (row-major; low nibble = even col, high nibble = odd col, FP4 E2M1)
//     scales:       u8[rows * cols / 16] (FP8 E4M3fn unsigned block scale per 16 inputs)
//     expertScales: f32[experts] (per-expert outer scale = amax[e] / outer_scale_denominator, denom = 2688 = 448*6)
//     value = fp4_e2m1(nibble) * fp8_e4m3(scale) * expertScales[e]
//
//   MXFP8 (layers 20..23, 4 of 48 logical visits, group_size = 32, 8.25 bits/weight):
//     weight:       u8[rows * cols] (row-major FP8 E4M3fn)
//     scales:       u8[rows * cols / 32] (OCP MX UE8M0 unsigned power-of-2 block scale per 32 inputs)
//     value = fp8_e4m3(weight) * 2^(scale - 127)
//
// w13 (gate and up projections, 2*inter rows per expert) interleaves its rows: row 2n is gate row n and
// row 2n+1 is up row n, for both the weights and their block scales. llama.cpp's converter de-interleaves
// them the same way (conversion/inkling2.py; tests/test_conversion_fp8.py: "w13 rows alternate gate, up").
//
// All Inkling 2 Mini expert shapes (hidden=2304, inter=1152, w13=[128,2304,2304], w2=[128,2304,1152])
// have row byte lengths divisible by 16 for weights and 4 for scales, so raw safetensors bytes upload
// directly to WebGPU storage buffers without transposing or repacking.

export const NVFP4_GROUP = 16;
export const MXFP8_GROUP = 32;
export const F4E2M1_MAX = 6.0;
export const F8E4M3_MAX = 448.0;
export const NVFP4_OUTER_DENOM = F8E4M3_MAX * F4E2M1_MAX; // 2688.0

/** Signed FP4 E2M1 lookup table indexed by 4-bit nibble (bit 3 = sign, bits 2..0 = magnitude). */
export const FP4_E2M1_LUT = new Float32Array([
	0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
	-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]);

/** Decode an 8-bit FP8 E4M3fn byte (1 sign, 4 exp bias 7, 3 mant, 0x7f/0xff = NaN). */
export function fromF8E4M3(b: number): number {
	const u = b & 0xff;
	const sign = u & 0x80 ? -1 : 1;
	const exp = (u >>> 3) & 0x0f;
	const mant = u & 0x07;
	if (exp === 0x0f && mant === 0x07) return NaN;
	if (exp === 0) return sign * mant * 2 ** -9;
	return sign * (1 + mant / 8) * 2 ** (exp - 7);
}

/** Precomputed 256-entry FP8 E4M3fn decode table for fast CPU reference dequantization. */
export const F8E4M3_LUT = Float32Array.from({ length: 256 }, (_, i) => fromF8E4M3(i));

const _f32 = new Float32Array(1);
const _u32 = new Uint32Array(_f32.buffer);

/** Round-to-nearest-even float -> FP8 E4M3fn byte, clamped to [-448, 448] (fast IEEE-754 bit extraction). */
export function toF8E4M3(value: number): number {
	if (Number.isNaN(value)) return 0x7f;
	_f32[0] = value;
	const bits = _u32[0]!;
	const sign = (bits >>> 24) & 0x80;
	const absBits = bits & 0x7fffffff;
	if (absBits === 0) return sign;
	if (absBits >= 0x43e00000) return sign | 0x7e; // >= 448.0
	const exp32 = absBits >>> 23;
	let mant32 = absBits & 0x7fffff;
	// Subnormal FP8: value < 2^-6 (exp32 < 121)
	if (exp32 < 121) {
		if (exp32 < 117) return sign; // < 2^-10, rounds to 0
		const shift = 121 - exp32 + 20; // 21..24
		const full = mant32 | 0x800000;
		let m = full >>> shift;
		const rem = full & ((1 << shift) - 1);
		const mid = 1 << (shift - 1);
		if (rem > mid || (rem === mid && (m & 1))) m++;
		if (m >= 8) return sign | 0x08;
		return sign | m;
	}
	let exp = exp32 - 120; // 1..15
	let mant = mant32 >>> 20;
	const rem = mant32 & 0xfffff;
	if (rem > 0x80000 || (rem === 0x80000 && (mant & 1))) {
		mant++;
		if (mant >= 8) {
			mant = 0;
			exp++;
		}
	}
	if (exp >= 15 && mant >= 7) return sign | 0x7e;
	return sign | ((exp & 0x0f) << 3) | (mant & 0x07);
}

/** Round-to-nearest-even float -> 4-bit FP4 E2M1 nibble (exact midpoints: 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0). */
export function toF4E2M1(value: number): number {
	if (Number.isNaN(value)) return 0;
	const sign = value < 0 || Object.is(value, -0) ? 8 : 0;
	const a = Math.abs(value);
	// Even indices: 0(0), 2(1.0), 4(2.0), 6(4.0). Ties round to even index!
	let idx: number;
	if (a <= 0.25) idx = 0;
	else if (a < 0.75) idx = 1;
	else if (a <= 1.25) idx = 2;
	else if (a < 1.75) idx = 3;
	else if (a <= 2.5) idx = 4;
	else if (a < 3.5) idx = 5;
	else if (a <= 5.0) idx = 6;
	else idx = 7;
	return sign | idx;
}

/** Decode an OCP MX UE8M0 scale byte: 2^(b - 127) for 0..254, NaN for 255. */
export function fromUE8M0(b: number): number {
	const u = b & 0xff;
	if (u === 255) return NaN;
	return 2 ** (u - 127);
}

export function nvfp4ExpertScales(
	amax: ArrayLike<number>,
	denominator: number,
	amaxName: string,
	denominatorName: string,
): Float32Array {
	if (!Number.isFinite(denominator) || denominator <= 0) {
		throw new RangeError(`${denominatorName} must be finite and positive; got ${denominator}`);
	}
	const scales = Float32Array.from(amax, (value) => value / denominator);
	for (let expert = 0; expert < scales.length; expert++) {
		const scale = scales[expert]!;
		if (!Number.isFinite(scale) || scale <= 0) {
			throw new RangeError(
				`${amaxName}[${expert}] / ${denominatorName} must produce a finite positive f32 scale; ` +
				`got ${scale} from ${amax[expert]} / ${denominator}`,
			);
		}
	}
	return scales;
}

/** Encode a positive scale into UE8M0 (ceiling power of two so max|w|/scale <= 448). */
export function toUE8M0(scale: number): number {
	if (!Number.isFinite(scale) || scale <= 0) return 0;
	const e = Math.ceil(Math.log2(scale)) + 127;
	return Math.max(0, Math.min(254, e));
}

export interface NVFP4Tensor {
	experts: number;
	rowsPerExpert: number;
	cols: number;
	/** Packed FP4 nibbles: u8[experts * rowsPerExpert * (cols / 2)], 16-byte row-aligned when cols % 32 === 0. */
	weight: Uint8Array;
	/** FP8 E4M3fn block-16 scales: u8[experts * rowsPerExpert * (cols / 16)], 4-byte row-aligned when cols % 64 === 0. */
	scales: Uint8Array;
	/** Per-expert outer scale = amax[e] / NVFP4_OUTER_DENOM: f32[experts]. */
	expertScales: Float32Array;
}

export interface MXFP8Tensor {
	experts: number;
	rowsPerExpert: number;
	cols: number;
	/** FP8 E4M3fn weights: u8[experts * rowsPerExpert * cols]. */
	weight: Uint8Array;
	/** UE8M0 block-32 scales: u8[experts * rowsPerExpert * (cols / 32)]. */
	scales: Uint8Array;
}

export function nvfp4ByteLength(experts: number, rowsPerExpert: number, cols: number): number {
	const totalRows = experts * rowsPerExpert;
	return (totalRows * cols) / 2 + (totalRows * cols) / NVFP4_GROUP + experts * 4;
}

export function mxfp8ByteLength(experts: number, rowsPerExpert: number, cols: number): number {
	const totalRows = experts * rowsPerExpert;
	return totalRows * cols + (totalRows * cols) / MXFP8_GROUP;
}

/** Quantize a stacked [experts, rowsPerExpert, cols] float32 tensor into Inkling's native NVFP4 layout. */
export function quantizeNVFP4(
	weights: Float32Array,
	experts: number,
	rowsPerExpert: number,
	cols: number,
): NVFP4Tensor {
	if (!Number.isInteger(experts) || experts < 1 || !Number.isInteger(rowsPerExpert) || rowsPerExpert < 1) {
		throw new RangeError(`NVFP4 experts (${experts}) and rowsPerExpert (${rowsPerExpert}) must be positive integers`);
	}
	if (!Number.isInteger(cols) || cols < 64 || cols % 64 !== 0) throw new RangeError("NVFP4 cols must be a positive multiple of 64");
	const totalRows = experts * rowsPerExpert;
	if (weights.length !== totalRows * cols) throw new RangeError("weights.length mismatch");

	const weight = new Uint8Array((totalRows * cols) / 2);
	const scales = new Uint8Array((totalRows * cols) / NVFP4_GROUP);
	const expertScales = new Float32Array(experts);
	const elemsPerExpert = rowsPerExpert * cols;

	for (let e = 0; e < experts; e++) {
		const eBase = e * elemsPerExpert;
		let amax = 0;
		for (let i = 0; i < elemsPerExpert; i++) {
			const a = Math.abs(weights[eBase + i]!);
			if (a > amax) amax = a;
		}
		const gscale = amax > 0 ? amax / NVFP4_OUTER_DENOM : 0;
		expertScales[e] = gscale;

		const blocksPerExpert = elemsPerExpert / NVFP4_GROUP;
		const sBase = e * blocksPerExpert;
		for (let b = 0; b < blocksPerExpert; b++) {
			const off = eBase + b * NVFP4_GROUP;
			let bmax = 0;
			for (let j = 0; j < NVFP4_GROUP; j++) {
				const a = Math.abs(weights[off + j]!);
				if (a > bmax) bmax = a;
			}
			const rawBlockScale = gscale > 0 ? bmax / (F4E2M1_MAX * gscale) : 0;
			const sByte = toF8E4M3(rawBlockScale);
			scales[sBase + b] = sByte;
			const effScale = F8E4M3_LUT[sByte]! * gscale;
			const invScale = effScale > 0 ? 1 / effScale : 0;
			const wOut = off >>> 1;
			for (let j = 0; j < NVFP4_GROUP; j += 2) {
				const q0 = toF4E2M1(weights[off + j]! * invScale);
				const q1 = toF4E2M1(weights[off + j + 1]! * invScale);
				weight[wOut + (j >>> 1)] = q0 | (q1 << 4);
			}
		}
	}
	return { experts, rowsPerExpert, cols, weight, scales, expertScales };
}

/** Dequantize an NVFP4Tensor back to FP32. */
export function dequantizeNVFP4(t: NVFP4Tensor): Float32Array {
	if (!Number.isInteger(t.experts) || t.experts < 1 || !Number.isInteger(t.rowsPerExpert) || t.rowsPerExpert < 1) {
		throw new RangeError(`dequantizeNVFP4: experts (${t.experts}) and rowsPerExpert (${t.rowsPerExpert}) must be positive integers`);
	}
	if (!Number.isInteger(t.cols) || t.cols < NVFP4_GROUP || t.cols % NVFP4_GROUP !== 0) {
		throw new RangeError(`dequantizeNVFP4: cols (${t.cols}) must be a positive multiple of ${NVFP4_GROUP}`);
	}
	const totalRows = t.experts * t.rowsPerExpert;
	const expectedWeight = (totalRows * t.cols) / 2;
	const expectedScales = (totalRows * t.cols) / NVFP4_GROUP;
	if (t.weight.length < expectedWeight) {
		throw new RangeError(`dequantizeNVFP4: weight buffer too small (${t.weight.length} < ${expectedWeight})`);
	}
	if (t.scales.length < expectedScales) {
		throw new RangeError(`dequantizeNVFP4: scales buffer too small (${t.scales.length} < ${expectedScales})`);
	}
	if (t.expertScales.length < t.experts) {
		throw new RangeError(`dequantizeNVFP4: expertScales too small (${t.expertScales.length} < ${t.experts})`);
	}
	const out = new Float32Array(totalRows * t.cols);
	const blocksPerRow = t.cols / NVFP4_GROUP;
	const bytesPerRow = t.cols / 2;
	for (let e = 0; e < t.experts; e++) {
		const gs = t.expertScales[e]!;
		for (let r = 0; r < t.rowsPerExpert; r++) {
			const rowIdx = e * t.rowsPerExpert + r;
			const wRow = rowIdx * bytesPerRow;
			const sRow = rowIdx * blocksPerRow;
			const oRow = rowIdx * t.cols;
			for (let b = 0; b < blocksPerRow; b++) {
				const sc = F8E4M3_LUT[t.scales[sRow + b]!]! * gs;
				const wb = wRow + b * 8;
				const ob = oRow + b * 16;
				for (let j = 0; j < 8; j++) {
					const packed = t.weight[wb + j]!;
					out[ob + 2 * j] = FP4_E2M1_LUT[packed & 0x0f]! * sc;
					out[ob + 2 * j + 1] = FP4_E2M1_LUT[(packed >>> 4) & 0x0f]! * sc;
				}
			}
		}
	}
	return out;
}

/** Quantize a stacked [experts, rowsPerExpert, cols] float32 tensor into Inkling's native MXFP8 layout. */
export function quantizeMXFP8(
	weights: Float32Array,
	experts: number,
	rowsPerExpert: number,
	cols: number,
): MXFP8Tensor {
	if (!Number.isInteger(experts) || experts < 1 || !Number.isInteger(rowsPerExpert) || rowsPerExpert < 1) {
		throw new RangeError(`MXFP8 experts (${experts}) and rowsPerExpert (${rowsPerExpert}) must be positive integers`);
	}
	if (!Number.isInteger(cols) || cols < 128 || cols % 128 !== 0) throw new RangeError("MXFP8 cols must be a positive multiple of 128");
	const totalRows = experts * rowsPerExpert;
	if (weights.length !== totalRows * cols) throw new RangeError("weights.length mismatch");

	const weight = new Uint8Array(totalRows * cols);
	const scales = new Uint8Array((totalRows * cols) / MXFP8_GROUP);
	const totalBlocks = (totalRows * cols) / MXFP8_GROUP;

	for (let b = 0; b < totalBlocks; b++) {
		const off = b * MXFP8_GROUP;
		let bmax = 0;
		for (let j = 0; j < MXFP8_GROUP; j++) {
			const a = Math.abs(weights[off + j]!);
			if (a > bmax) bmax = a;
		}
		const sByte = bmax > 0 ? toUE8M0(bmax / F8E4M3_MAX) : 0;
		scales[b] = sByte;
		const effScale = fromUE8M0(sByte);
		const invScale = effScale > 0 ? 1 / effScale : 0;
		for (let j = 0; j < MXFP8_GROUP; j++) {
			weight[off + j] = toF8E4M3(weights[off + j]! * invScale);
		}
	}
	return { experts, rowsPerExpert, cols, weight, scales };
}

/** Dequantize an MXFP8Tensor back to FP32. */
export function dequantizeMXFP8(t: MXFP8Tensor): Float32Array {
	if (!Number.isInteger(t.experts) || t.experts < 1 || !Number.isInteger(t.rowsPerExpert) || t.rowsPerExpert < 1) {
		throw new RangeError(`dequantizeMXFP8: experts (${t.experts}) and rowsPerExpert (${t.rowsPerExpert}) must be positive integers`);
	}
	if (!Number.isInteger(t.cols) || t.cols < MXFP8_GROUP || t.cols % MXFP8_GROUP !== 0) {
		throw new RangeError(`dequantizeMXFP8: cols (${t.cols}) must be a positive multiple of ${MXFP8_GROUP}`);
	}
	const total = t.experts * t.rowsPerExpert * t.cols;
	const totalBlocks = total / MXFP8_GROUP;
	if (t.weight.length < total) {
		throw new RangeError(`dequantizeMXFP8: weight buffer too small (${t.weight.length} < ${total})`);
	}
	if (t.scales.length < totalBlocks) {
		throw new RangeError(`dequantizeMXFP8: scales buffer too small (${t.scales.length} < ${totalBlocks})`);
	}
	const out = new Float32Array(total);
	for (let b = 0; b < totalBlocks; b++) {
		const sc = fromUE8M0(t.scales[b]!);
		const off = b * MXFP8_GROUP;
		for (let j = 0; j < MXFP8_GROUP; j++) {
			out[off + j] = F8E4M3_LUT[t.weight[off + j]!]! * sc;
		}
	}
	return out;
}

/**
 * Inkling 2 Mini's exact Inkling2LoopSoftcappedSwiGLU (SiTU):
 *   sigmoid sees the RAW gate; softcaps bound only the linear gate factor and up.
 *   When gateCap === 0 && upCap === 0, reduces to standard silu(gate) * up.
 */
export function inklingSiTU(gate: number, up: number, gateCap = 4.0, upCap = 25.0): number {
	const sig = gate >= 0 ? 1 / (1 + Math.exp(-gate)) : (() => { const e = Math.exp(gate); return e / (1 + e); })();
	const g = gateCap > 0 ? gateCap * Math.tanh(gate / gateCap) : gate;
	const u = upCap > 0 ? upCap * Math.tanh(up / upCap) : up;
	return g * sig * u;
}

/**
 * FP64-accumulated reference for routed Inkling MoE FFN: w13 [E, 2*inter, H] with gate/up rows interleaved
 * (row 2n = gate n, row 2n+1 = up n) -> SiTU -> w2 [E, H, inter].
 */
export function referenceInklingMoEFfn(
	w13: Float32Array,
	w2: Float32Array,
	x: Float32Array,
	residual: Float32Array,
	ids: Uint32Array,
	gates: Float32Array,
	hidden: number,
	inter: number,
	gateCap = 4.0,
	upCap = 25.0,
): { act: Float32Array; out: Float32Array } {
	const topK = ids.length;
	const act = new Float32Array(topK * inter);
	for (let r = 0; r < topK; r++) {
		const e = ids[r]!;
		const expertBase = e * 2 * inter * hidden;
		for (let n = 0; n < inter; n++) {
			let gAcc = 0;
			let uAcc = 0;
			const gOff = expertBase + 2 * n * hidden;
			const uOff = gOff + hidden;
			for (let k = 0; k < hidden; k++) {
				const xv = x[k]!;
				gAcc += w13[gOff + k]! * xv;
				uAcc += w13[uOff + k]! * xv;
			}
			act[r * inter + n] = inklingSiTU(gAcc, uAcc, gateCap, upCap);
		}
	}
	const out = new Float32Array(residual);
	for (let n = 0; n < hidden; n++) {
		let acc = out[n]!;
		for (let r = 0; r < topK; r++) {
			const e = ids[r]!;
			const wOff = (e * hidden + n) * inter;
			const aOff = r * inter;
			let dot = 0;
			for (let k = 0; k < inter; k++) dot += w2[wOff + k]! * act[aOff + k]!;
			acc += gates[r]! * dot;
		}
		out[n] = acc;
	}
	return { act, out };
}
