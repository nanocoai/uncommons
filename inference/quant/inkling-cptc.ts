// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/quant/inkling-cptc.ts
//
// Computed Permutation Trellis Coding (CPTC, Balin arXiv:2611.22019) K=2, L<=16, Q=6
// CPU codec & complete WebGPU MoE kernel suite for Inkling 2 Mini:
//   - 2-plane binary layout (`cptc_k2_packed` + `cptc_k2_scales`) matching Inkling's
//     2-plane bounded expert cache (`InklingBoundedExpertCache`) with zero extra slots:
//       * Plane 0 (`cptc_k2_packed`): 2 bits/weight (16 weights/u32), tail-biting blocks
//         of `blockSize` weights (`128` or `256`).
//       * Plane 1 (`cptc_k2_scales`): raw IEEE-754 binary16 scales packed 2 per u32
//         per `scaleGroupSize` weights (`64`, `128`, or `256`).
//   - Flat-within-expert (`flat64`) addressing seamlessly supports BOTH row-aligned
//     (`T=128`, `G=128/256`) and flattened (`T=256, G=256` on odd-group `w2` `cols=1152`)
//     packs with zero runtime branches.
//   - Four decode engines:
//       * `"sh_lut4096_buf"` (`L <= 12` & f16-representable LUT): populates the same `8 KiB`
//         on-chip `var<workgroup> shLut` from a single shared `8 KiB` static GPU buffer
//         (`createCptcLut4096Buffer`) via coalesced `vec4<f16>`/`vec4<u32>` loads, eliminating
//         per-workgroup ALU LUT initialization while keeping every gather on-chip.
//       * `"sh_lut4096"` (`L <= 12` & f16-representable LUT, zero-buffer default for K=1
//         streaming & batched verify `SeqHM2`): `8 KiB` on-chip `var<workgroup> shLut`
//         (`array<f16, 4096>` with `shader-f16`, or portable WebGPU 1.0 `array<u32, 2048>`
//         packed 2×FP16 without `shader-f16`) populated on-chip once per workgroup from
//         `(a0, a1, lut127)`. Eliminates global `PairLut` L1/L2 cache thrashing on high-entropy
//         real trellis bits, uses zero extra GPU buffers, and fits within WebGPU's mandatory
//         `16 KiB` workgroup storage minimum.
//       * `"mul_f32"` (any `L <= 16`, default for `PrefillF16` M8/M16): exact FP32 two-multiply
//         decoder using `A0 = a0 << 16`, `A1 = a1 << 16` (`((A0 * q) >> 26) + ((A1 * q) >> 26)`,
//         bit-exact mod 2^16 with zero mask) + `512 B` `var<workgroup>` 127-entry LUT.
//         Keeps `PrefillF16` M16 under `12 KiB` SMEM for full occupancy (`12.98 vs 17.57 ms/L`).
//       * `"pair_lut"` (`L <= 12`, opt-in): static `64 KiB` global GPU buffer of `16,384`
//         `pack2x16float(w_t, w_{t+1})` pairs indexed by each 14-bit trellis window.
//   - Full kernel coverage:
//       * K=1 streaming (`gateUp` + `down`, optional `pairedTopK` for EarlyExperts)
//       * Batched verify (`SeqHM2F16ShX` + portable F32 `SeqHM2F32ShX`, indirect + direct)
//       * Batched prefill (`PrefillF16` `TILE_M=8` and `TILE_M=16`)

export const CPTC_K = 2;
export const CPTC_Q = 6;
export const CPTC_LUT_LEN = (1 << (CPTC_Q + 1)) - 1; // 127
export const CPTC_WEIGHTS_PER_U32 = 32 / CPTC_K; // 16
export const CPTC_LUT4096_ENTRIES = 1 << 12; // 4,096
export const CPTC_LUT4096_BYTES = CPTC_LUT4096_ENTRIES * 2; // 8,192 B (8 KiB)
export const CPTC_PAIR_LUT_ENTRIES = 1 << 14; // 16,384
export const CPTC_PAIR_LUT_BYTES = CPTC_PAIR_LUT_ENTRIES * 4; // 65,536 B (64 KiB)
export const CPTC_SEQH_M3_WG_SIZE = 256;
export const CPTC_SEQH_M3_BN = CPTC_SEQH_M3_WG_SIZE / 2; // 128 output rows/WG (exact divisor of I=1152 and H=2304)
export const CPTC_SEQH_M4_WG_SIZE = 256;
export const CPTC_SEQH_M4_BN = CPTC_SEQH_M4_WG_SIZE / 2; // 128 output rows/WG (exact divisor of I=1152 and H=2304)

/** Table 6 of arXiv:2611.22019: recommended (a0, a1) for L=12, K=2, Q=6. */
export const CPTC_L12_K2_A0 = 0x77d0;
export const CPTC_L12_K2_A1 = 0xc7a0;

export type CptcDecodeMode = "sh_lut4096_buf" | "sh_lut4096" | "pair_lut" | "mul_f32";

export interface CptcCodecSpec {
	/** 16-bit CPTC multiplier a0 (with `16 - L` trailing zero bits). */
	readonly a0: number;
	/** 16-bit CPTC multiplier a1 (with `16 - L` trailing zero bits). */
	readonly a1: number;
	/** Tail-biting trellis block length in weights (128 or 256). */
	readonly blockSize: 128 | 256;
	/** Per-group FP16 scale granularity in weights (64, 128, or 256). */
	readonly scaleGroupSize: 64 | 128 | 256;
	/** Full 127-entry signed reproduction table T[0..126] (indexed by x0 + x1). */
	readonly lut127: readonly number[];
}

export interface CptcStreamingSpec {
	decodeMode: CptcDecodeMode;
	lanesPerRow: 2 | 4 | 8;
	rowsPerGroup: 1 | 2;
	wgThreads: 64 | 128;
	useSubgroups?: boolean;
	/** When `decodeMode` is `"sh_lut4096"` or `"sh_lut4096_buf"`, store the 8 KiB on-chip LUT as `array<f16, 4096>` (requires `shader-f16`); defaults to portable WebGPU 1.0 `array<u32, 2048>`. */
	useF16?: boolean;
	gateCap?: number;
	upCap?: number;
	codec: CptcCodecSpec;
}

export interface CptcStreamingDispatch {
	uniform: ArrayBuffer;
	wgX: number;
	wgY: number;
	rowsPerWg: number;
}

export interface CptcStreamingPipelines {
	readonly usesSubgroups: boolean;
	readonly decodeMode: CptcDecodeMode;
	readonly gateUp: GPUComputePipeline;
	readonly down: GPUComputePipeline;
	readonly gateUpPaired?: GPUComputePipeline;
	readonly downPaired?: GPUComputePipeline;
	readonly gateUpSpec: CptcStreamingSpec;
	readonly downSpec: CptcStreamingSpec;
}

export interface CptcStreamingPipelineOptions {
	w13Codec: CptcCodecSpec;
	w2Codec: CptcCodecSpec;
	decodeMode?: CptcDecodeMode;
	forceWorkgroupFallback?: boolean;
	gateCap?: number;
	upCap?: number;
	/** When > 0, also compile `pairedTopK` pipelines for `EarlyExperts` overlap. */
	pairedTopK?: number;
	gateUp?: Partial<Pick<CptcStreamingSpec, "lanesPerRow" | "rowsPerGroup" | "wgThreads">>;
	down?: Partial<Pick<CptcStreamingSpec, "lanesPerRow" | "rowsPerGroup" | "wgThreads">>;
}

export interface CptcKStepPipelines {
	readonly supportsF16: boolean;
	readonly supportsSeqHM3: boolean;
	readonly supportsSeqHM4: boolean;
	readonly usesSubgroups: boolean;
	readonly usesSubgroupsM3: boolean;
	readonly usesFixedSubgroups32: boolean;
	readonly usesPairLutW13: boolean;
	readonly usesPairLutW2: boolean;
	readonly usesLut4096W13: boolean;
	readonly usesLut4096W2: boolean;
	readonly gateUpSeqHM2F32ShX: GPUComputePipeline;
	readonly downSeqHM2F32ShX: GPUComputePipeline;
	readonly gateUpSeqHM2F32ShXDirect: GPUComputePipeline;
	readonly downSeqHM2F32ShXDirect: GPUComputePipeline;
	readonly gateUpSeqHM2F16ShX: GPUComputePipeline | null;
	readonly downSeqHM2F16ShX: GPUComputePipeline | null;
	readonly gateUpSeqHM2F16ShXDirect: GPUComputePipeline | null;
	readonly downSeqHM2F16ShXDirect: GPUComputePipeline | null;
	readonly gateUpSeqHM3F32ShX: GPUComputePipeline | null;
	readonly downSeqHM3F32ShX: GPUComputePipeline | null;
	readonly gateUpSeqHM3F32ShXDirect: GPUComputePipeline | null;
	readonly downSeqHM3F32ShXDirect: GPUComputePipeline | null;
	readonly gateUpSeqHM3F16ShX: GPUComputePipeline | null;
	readonly downSeqHM3F16ShX: GPUComputePipeline | null;
	readonly gateUpSeqHM3F16ShXDirect: GPUComputePipeline | null;
	readonly downSeqHM3F16ShXDirect: GPUComputePipeline | null;
	readonly gateUpSeqHM4F32ShX: GPUComputePipeline | null;
	readonly downSeqHM4F32ShX: GPUComputePipeline | null;
	readonly gateUpSeqHM4F32ShXDirect: GPUComputePipeline | null;
	readonly downSeqHM4F32ShXDirect: GPUComputePipeline | null;
	readonly gateUpSeqHM4F16ShX: GPUComputePipeline | null;
	readonly downSeqHM4F16ShX: GPUComputePipeline | null;
	readonly gateUpSeqHM4F16ShXDirect: GPUComputePipeline | null;
	readonly downSeqHM4F16ShXDirect: GPUComputePipeline | null;
}

export interface CptcPrefillF16Pipelines {
	readonly usesPairLutW13: boolean;
	readonly usesPairLutW2: boolean;
	readonly usesLut4096W13: boolean;
	readonly usesLut4096W2: boolean;
	readonly gateUpM8: GPUComputePipeline;
	readonly downM8: GPUComputePipeline;
	readonly gateUpM16: GPUComputePipeline;
	readonly downM16: GPUComputePipeline;
}

export interface CptcBatchedPipelineOptions {
	w13Codec: CptcCodecSpec;
	w2Codec: CptcCodecSpec;
	decodeMode?: CptcDecodeMode;
	forceWorkgroupFallback?: boolean;
	forceF32?: boolean;
	gateCap?: number;
	upCap?: number;
	/**
	 * Optional caller guarantee that every `W13` / `W2` dispatch on these pipelines has even
	 * `groupsPerRow` (`cols % 128 === 0`). Enables branchless `subgroupShuffleXor` lookahead on
	 * `fixedSubgroups32` (`blockSize === 128`); defaults to `false` (fails closed to global
	 * lookahead so arbitrary callers with odd `groupsPerRow` remain 0-ULP bit-exact).
	 */
	evenGroupsPerRowW13?: boolean;
	evenGroupsPerRowW2?: boolean;
}

const range = (n: number) => Array.from({ length: n }, (_, i) => i);

const softcapExpr = (x: string, c: number) =>
	c > 0 ? `(${fmtF32(c)} * tanh(clamp(${x} / ${fmtF32(c)}, -20.0, 20.0)))` : x;

function fmtF32(v: number): string {
	const f = Math.fround(v);
	return Number.isInteger(f) && Math.abs(f) < 1e21 ? `${f}.0` : String(f);
}

function assertPositiveSafeInt(name: string, val: number): void {
	if (!Number.isSafeInteger(val) || val <= 0) {
		throw new RangeError(`${name} (${val}) must be a positive safe integer`);
	}
}

function assertValidCap(name: string, val: number | undefined): number {
	const v = val ?? (name === "gateCap" ? 4.0 : 25.0);
	if (typeof v !== "number" || !Number.isFinite(Math.fround(v)) || v < 0 || (v > 0 && Math.fround(v) === 0)) {
		throw new RangeError(`${name} (${String(val)}) must be finite, non-negative and representable in f32`);
	}
	return v;
}

/** Exact IEEE-754 binary16 round-to-nearest-even encoder matching WebGPU `pack2x16float`. */
export function f32ToF16Bits(val: number): number {
	const f32 = new Float32Array(1);
	const u32 = new Uint32Array(f32.buffer);
	f32[0] = val;
	const x = u32[0]!;
	const sign = (x >>> 16) & 0x8000;
	let exp = ((x >>> 23) & 0xff) - 127 + 15;
	let mant = x & 0x007fffff;
	if (((x >>> 23) & 0xff) === 0xff) {
		return sign | 0x7c00 | (mant ? 0x0200 | (mant >>> 13) : 0);
	}
	if (exp <= 0) {
		if (exp < -10) return sign;
		mant |= 0x00800000;
		const shift = 14 - exp;
		const half = 1 << (shift - 1);
		const rem = mant & ((1 << shift) - 1);
		let rounded = mant >>> shift;
		if (rem > half || (rem === half && (rounded & 1) !== 0)) rounded++;
		return sign | rounded;
	}
	if (exp >= 31) return sign | 0x7c00;
	const rem = mant & 0x1fff;
	let rounded = mant >>> 13;
	if (rem > 0x1000 || (rem === 0x1000 && (rounded & 1) !== 0)) {
		rounded++;
		if (rounded === 0x0400) {
			rounded = 0;
			exp++;
			if (exp >= 31) return sign | 0x7c00;
		}
	}
	return sign | (exp << 10) | rounded;
}

/** Exact IEEE-754 binary16 decoder matching WebGPU `unpack2x16float`. */
export function f16BitsToF32(h: number): number {
	const sign = (h & 0x8000) !== 0 ? -1 : 1;
	const exp = (h >>> 10) & 0x1f;
	const mant = h & 0x03ff;
	if (exp === 0) return sign * mant * Math.pow(2, -24);
	if (exp === 31) return mant === 0 ? sign * Infinity : NaN;
	return sign * (1 + mant / 1024) * Math.pow(2, exp - 15);
}

/** Inverse standard normal CDF (Acklam rational approximation, max error < 1.15e-9). */
function normInv(p: number): number {
	const a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.38357751867269e2, -3.066479806614716e1, 2.506628277459239];
	const b = [-5.447683028665376e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1];
	const c = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
	const d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];
	const pLow = 0.02425;
	const pHigh = 1 - pLow;
	if (p < pLow) {
		const q = Math.sqrt(-2 * Math.log(p));
		return (((((c[0]! * q + c[1]!) * q + c[2]!) * q + c[3]!) * q + c[4]!) * q + c[5]!) /
			((((d[0]! * q + d[1]!) * q + d[2]!) * q + d[3]!) * q + 1);
	}
	if (p <= pHigh) {
		const q = p - 0.5;
		const r = q * q;
		return ((((((a[0]! * r + a[1]!) * r + a[2]!) * r + a[3]!) * r + a[4]!) * r + a[5]!) * q) /
			(((((b[0]! * r + b[1]!) * r + b[2]!) * r + b[3]!) * r + b[4]!) * r + 1);
	}
	const q = Math.sqrt(-2 * Math.log(1 - p));
	return -(((((c[0]! * q + c[1]!) * q + c[2]!) * q + c[3]!) * q + c[4]!) * q + c[5]!) /
		((((d[0]! * q + d[1]!) * q + d[2]!) * q + d[3]!) * q + 1);
}

/** Build Equation (2) Gaussian starting table (127 entries) for `(a0, a1)` at `Q=6`. */
export function buildCptcGaussianInitLut127(a0: number, a1: number, roundToF16 = false): number[] {
	if (!Number.isInteger(a0) || a0 < 0 || a0 > 0xffff) throw new RangeError(`a0 (${a0}) must be uint16`);
	if (!Number.isInteger(a1) || a1 < 0 || a1 > 0xffff) throw new RangeError(`a1 (${a1}) must be uint16`);
	if ((a0 | a1) === 0) throw new RangeError("a0 | a1 must be non-zero");
	const hist = new Uint32Array(CPTC_LUT_LEN);
	const A0 = (a0 << 16) >>> 0;
	const A1 = (a1 << 16) >>> 0;
	for (let q = 0; q < 65536; q++) {
		const x0 = Math.imul(A0, q) >>> 26;
		const x1 = Math.imul(A1, q) >>> 26;
		hist[x0 + x1]!++;
	}
	const lut = new Array<number>(CPTC_LUT_LEN);
	let cum = 0;
	for (let i = 0; i < CPTC_LUT_LEN; i++) {
		const h = hist[i]!;
		const pMid = (cum + 0.5 * h) / 65536;
		cum += h;
		const v = Math.fround(normInv(Math.min(1 - 1e-7, Math.max(1e-7, pMid))));
		lut[i] = roundToF16 ? f16BitsToF32(f32ToF16Bits(v)) : v;
	}
	return lut;
}

export function cptcLFromCoeffs(a0: number, a1: number): number {
	if (!Number.isInteger(a0) || a0 < 0 || a0 > 0xffff) throw new RangeError(`a0 (${a0}) must be uint16`);
	if (!Number.isInteger(a1) || a1 < 0 || a1 > 0xffff) throw new RangeError(`a1 (${a1}) must be uint16`);
	const m = (a0 | a1) & 0xffff;
	if (m === 0) throw new RangeError("a0 | a1 must be non-zero");
	let tz = 0;
	while (tz < 16 && ((m >>> tz) & 1) === 0) tz++;
	return 16 - tz;
}

/** Validate and defensively snapshot a `CptcCodecSpec`. */
export function snapshotCptcCodec(codec: CptcCodecSpec): CptcCodecSpec {
	if (!codec || typeof codec !== "object") throw new TypeError("codec must be an object");
	if (!Number.isInteger(codec.a0) || codec.a0 < 0 || codec.a0 > 0xffff) {
		throw new RangeError(`codec.a0 (${String(codec.a0)}) must be uint16`);
	}
	if (!Number.isInteger(codec.a1) || codec.a1 < 0 || codec.a1 > 0xffff) {
		throw new RangeError(`codec.a1 (${String(codec.a1)}) must be uint16`);
	}
	if ((codec.a0 | codec.a1) === 0) throw new RangeError("codec.a0 | codec.a1 must be non-zero");
	if (codec.blockSize !== 128 && codec.blockSize !== 256) {
		throw new RangeError(`codec.blockSize (${String(codec.blockSize)}) must be 128 or 256`);
	}
	if (codec.scaleGroupSize !== 64 && codec.scaleGroupSize !== 128 && codec.scaleGroupSize !== 256) {
		throw new RangeError(`codec.scaleGroupSize (${String(codec.scaleGroupSize)}) must be 64, 128, or 256`);
	}
	if (!Array.isArray(codec.lut127) && !(ArrayBuffer.isView(codec.lut127))) {
		throw new TypeError("codec.lut127 must be an array of 127 finite numbers");
	}
	if (codec.lut127.length !== CPTC_LUT_LEN) {
		throw new RangeError(`codec.lut127 length (${codec.lut127.length}) must be ${CPTC_LUT_LEN}`);
	}
	const lutCopy = new Array<number>(CPTC_LUT_LEN);
	for (let i = 0; i < CPTC_LUT_LEN; i++) {
		const v = codec.lut127[i];
		if (typeof v !== "number" || !Number.isFinite(Math.fround(v))) {
			throw new RangeError(`codec.lut127[${i}] (${String(v)}) must be finite in f32`);
		}
		lutCopy[i] = Math.fround(v);
	}
	return {
		a0: codec.a0,
		a1: codec.a1,
		blockSize: codec.blockSize,
		scaleGroupSize: codec.scaleGroupSize,
		lut127: lutCopy,
	};
}

export function assertCptcTensorGeometry(
	experts: number,
	rowsPerExpert: number,
	cols: number,
	blockSize: 128 | 256,
	scaleGroupSize: 64 | 128 | 256,
): void {
	assertPositiveSafeInt("experts", experts);
	assertPositiveSafeInt("rowsPerExpert", rowsPerExpert);
	assertPositiveSafeInt("cols", cols);
	if (cols % 64 !== 0) {
		throw new RangeError(`cols (${cols}) must be a positive multiple of 64`);
	}
	const weightsPerExp = rowsPerExpert * cols;
	if (!Number.isSafeInteger(weightsPerExp) || weightsPerExp % blockSize !== 0) {
		throw new RangeError(`rowsPerExpert * cols (${weightsPerExp}) must be divisible by blockSize (${blockSize})`);
	}
	if (weightsPerExp % scaleGroupSize !== 0) {
		throw new RangeError(`rowsPerExpert * cols (${weightsPerExp}) must be divisible by scaleGroupSize (${scaleGroupSize})`);
	}
	const groupsPerExp = weightsPerExp / scaleGroupSize;
	if (groupsPerExp % 2 !== 0) {
		throw new RangeError(`groupsPerExp (${groupsPerExp}) must be even for f16x2 scale packing`);
	}
}

export function cptcPackedByteLength(
	experts: number,
	rowsPerExpert: number,
	cols: number,
	blockSize: 128 | 256 = 128,
): number {
	if (blockSize !== 128 && blockSize !== 256) {
		throw new RangeError(`blockSize (${String(blockSize)}) must be 128 or 256`);
	}
	assertPositiveSafeInt("experts", experts);
	assertPositiveSafeInt("rowsPerExpert", rowsPerExpert);
	assertPositiveSafeInt("cols", cols);
	if (cols % 64 !== 0) throw new RangeError(`cols (${cols}) must be a positive multiple of 64`);
	const weightsPerExp = rowsPerExpert * cols;
	if (!Number.isSafeInteger(weightsPerExp) || weightsPerExp % blockSize !== 0) {
		throw new RangeError(`rowsPerExpert * cols (${weightsPerExp}) must be divisible by blockSize (${blockSize})`);
	}
	return experts * rowsPerExpert * (cols / 4);
}

export function cptcScalesByteLength(
	experts: number,
	rowsPerExpert: number,
	cols: number,
	scaleGroupSize: 64 | 128 | 256,
): number {
	if (scaleGroupSize !== 64 && scaleGroupSize !== 128 && scaleGroupSize !== 256) {
		throw new RangeError(`scaleGroupSize (${String(scaleGroupSize)}) must be 64, 128, or 256`);
	}
	assertPositiveSafeInt("experts", experts);
	assertPositiveSafeInt("rowsPerExpert", rowsPerExpert);
	assertPositiveSafeInt("cols", cols);
	if (cols % 64 !== 0) throw new RangeError(`cols (${cols}) must be a positive multiple of 64`);
	const weightsPerExp = rowsPerExpert * cols;
	if (!Number.isSafeInteger(weightsPerExp) || weightsPerExp % scaleGroupSize !== 0) {
		throw new RangeError(`rowsPerExpert * cols (${weightsPerExp}) must be divisible by scaleGroupSize (${scaleGroupSize})`);
	}
	const groupsPerExp = weightsPerExp / scaleGroupSize;
	if (groupsPerExp % 2 !== 0) {
		throw new RangeError(`groupsPerExp (${groupsPerExp}) must be even for f16x2 scale packing`);
	}
	return experts * groupsPerExp * 2;
}

export function cptcByteLength(
	experts: number,
	rowsPerExpert: number,
	cols: number,
	codec: Pick<CptcCodecSpec, "blockSize" | "scaleGroupSize">,
): number {
	return (
		cptcPackedByteLength(experts, rowsPerExpert, cols, codec.blockSize) +
		cptcScalesByteLength(experts, rowsPerExpert, cols, codec.scaleGroupSize)
	);
}

/** Build the 16 KiB exact FP32 state LUT for trellis depth `L <= 12`. */
export function buildCptcLut4096F32(a0: number, a1: number, lut127: readonly number[]): Float32Array {
	const L = cptcLFromCoeffs(a0, a1);
	if (L > 12) throw new RangeError(`buildCptcLut4096F32 requires trellis depth L <= 12 (got L=${L})`);
	if (lut127.length !== CPTC_LUT_LEN) throw new RangeError(`lut127 length must be ${CPTC_LUT_LEN}`);
	const out = new Float32Array(4096);
	const A0 = (a0 << 16) >>> 0;
	const A1 = (a1 << 16) >>> 0;
	for (let q = 0; q < 4096; q++) {
		const idx = (Math.imul(A0, q) >>> 26) + (Math.imul(A1, q) >>> 26);
		out[q] = Math.fround(lut127[idx]!);
	}
	return out;
}

// Ties at 65520 round up to infinity in binary16.
function lutFitsHalf(lut: readonly number[]): boolean {
	for (let i = 0; i < lut.length; i++) {
		if (!(Math.abs(Math.fround(lut[i]!)) < 65520)) return false;
	}
	return true;
}

function assertHalfLut(lut: readonly number[]): void {
	for (let i = 0; i < lut.length; i++) {
		if (!(Math.abs(Math.fround(lut[i]!)) < 65520)) {
			throw new RangeError(`lut127[${i}] must be finite in f16`);
		}
	}
}

/** Check whether a CPTC codec satisfies `L <= 12` and f16-representable LUT bounds for `sh_lut4096*`. */
export function cptcCodecSupportsLut4096(codec: CptcCodecSpec): boolean {
	return cptcLFromCoeffs(codec.a0, codec.a1) <= 12 && lutFitsHalf(codec.lut127);
}

/** Check whether two CPTC codecs share identical `(a0, a1, lut127)` tables for sharing a LUT buffer. */
export function cptcCodecsShareTable(a: CptcCodecSpec, b: CptcCodecSpec): boolean {
	return (
		a.a0 === b.a0 &&
		a.a1 === b.a1 &&
		a.lut127.length === b.lut127.length &&
		a.lut127.every((v, idx) => Object.is(Math.fround(v), Math.fround(b.lut127[idx]!)))
	);
}

/** Build the 8 KiB static L<=12 state LUT (`2,048 u32`, each `pack2x16float(w_{2i}, w_{2i+1})`). */
export function buildCptcLut4096F16Packed(a0: number, a1: number, lut127: readonly number[]): Uint32Array {
	const lut4096 = buildCptcLut4096F32(a0, a1, lut127);
	assertHalfLut(lut127);
	const out = new Uint32Array(CPTC_LUT4096_ENTRIES / 2);
	for (let i = 0; i < out.length; i++) {
		const lo = f32ToF16Bits(lut4096[i * 2]!);
		const hi = f32ToF16Bits(lut4096[i * 2 + 1]!);
		out[i] = (lo | (hi << 16)) >>> 0;
	}
	return out;
}

export function createCptcLut4096Buffer(device: GPUDevice, codec: CptcCodecSpec): GPUBuffer {
	const snap = snapshotCptcCodec(codec);
	const data = buildCptcLut4096F16Packed(snap.a0, snap.a1, snap.lut127);
	const buf = device.createBuffer({
		label: "cptc_lut_4096_f16",
		size: data.byteLength,
		usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
	});
	device.queue.writeBuffer(buf, 0, data.buffer, data.byteOffset, data.byteLength);
	return buf;
}

/** Build the 64 KiB static L<=12 pair LUT (`16,384 u32`, each `pack2x16float(w_t, w_{t+1})`). */
export function buildCptcPairLut16384(a0: number, a1: number, lut127: readonly number[]): Uint32Array {
	const lut4096 = buildCptcLut4096F32(a0, a1, lut127);
	assertHalfLut(lut127);
	const out = new Uint32Array(CPTC_PAIR_LUT_ENTRIES);
	for (let q14 = 0; q14 < CPTC_PAIR_LUT_ENTRIES; q14++) {
		const w0 = lut4096[q14 & 4095]!;
		const w1 = lut4096[(q14 >>> 2) & 4095]!;
		out[q14] = (f32ToF16Bits(w0) | (f32ToF16Bits(w1) << 16)) >>> 0;
	}
	return out;
}

export function createCptcPairLutBuffer(device: GPUDevice, codec: CptcCodecSpec): GPUBuffer {
	const snap = snapshotCptcCodec(codec);
	const data = buildCptcPairLut16384(snap.a0, snap.a1, snap.lut127);
	const buf = device.createBuffer({
		label: "cptc_pair_lut_16384",
		size: data.byteLength,
		usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
	});
	device.queue.writeBuffer(buf, 0, data.buffer, data.byteOffset, data.byteLength);
	return buf;
}

/**
 * Golden CPU reference decoder implementing Algorithm 1 + Algorithm 2 of arXiv:2611.22019
 * using flat-within-expert block and scale-group indexing.
 */
export function dequantizeCptcCpu(
	packed: Uint32Array,
	scales: Uint32Array,
	experts: number,
	rowsPerExpert: number,
	cols: number,
	codec: CptcCodecSpec,
): Float32Array {
	const snap = snapshotCptcCodec(codec);
	assertCptcTensorGeometry(experts, rowsPerExpert, cols, snap.blockSize, snap.scaleGroupSize);
	const weightsPerExp = rowsPerExpert * cols;
	const packedWordsPerExp = weightsPerExp / CPTC_WEIGHTS_PER_U32;
	const scWordsPerExp = weightsPerExp / (snap.scaleGroupSize * 2);
	if (packed.length !== experts * packedWordsPerExp) {
		throw new RangeError(`packed length (${packed.length}) != expected ${experts * packedWordsPerExp}`);
	}
	if (scales.length !== experts * scWordsPerExp) {
		throw new RangeError(`scales length (${scales.length}) != expected ${experts * scWordsPerExp}`);
	}
	const blocksPerExp = weightsPerExp / snap.blockSize;
	const wordsPerBlock = snap.blockSize / CPTC_WEIGHTS_PER_U32;
	const totalBits = snap.blockSize * CPTC_K;
	const out = new Float32Array(experts * weightsPerExp);

	for (let e = 0; e < experts; e++) {
		const expPBase = e * packedWordsPerExp;
		const expScBase = e * scWordsPerExp;
		const expOutBase = e * weightsPerExp;
		for (let b = 0; b < blocksPerExp; b++) {
			const blkPBase = expPBase + b * wordsPerBlock;
			const blkWBase = b * snap.blockSize;
			for (let t = 0; t < snap.blockSize; t++) {
				const bitPos = t * CPTC_K;
				let q = 0;
				for (let k = 0; k < 16; k++) {
					const bp = (bitPos + k) % totalBits;
					const w = packed[blkPBase + (bp >>> 5)]!;
					q |= ((w >>> (bp & 31)) & 1) << k;
				}
				const x0 = ((snap.a0 * q) & 0xffff) >>> 10;
				const x1 = ((snap.a1 * q) & 0xffff) >>> 10;
				const flatW = blkWBase + t;
				const fg = Math.floor(flatW / snap.scaleGroupSize);
				const scWord = scales[expScBase + (fg >>> 1)]!;
				const sc = f16BitsToF32((fg & 1) === 0 ? (scWord & 0xffff) : (scWord >>> 16));
				out[expOutBase + flatW] = Math.fround(snap.lut127[x0 + x1]! * sc);
			}
		}
	}
	return out;
}

/**
 * Exact CPU tail-biting Viterbi encoder (Section 3.2 & Appendix A.1 of arXiv:2611.22019)
 * for `K=2, L <= 12` synthetic testing and offline small-tensor validation.
 * Encodes each block of `codec.blockSize` weights using two Viterbi passes (rotated by T/2
 * to pin the cyclic seam state, then pinned forward pass on the original block).
 */
export function encodeCptcViterbiCpu(
	weights: Float32Array,
	experts: number,
	rowsPerExpert: number,
	cols: number,
	codec: CptcCodecSpec,
): { packed: Uint32Array; scales: Uint32Array } {
	const snap = snapshotCptcCodec(codec);
	const L = cptcLFromCoeffs(snap.a0, snap.a1);
	if (L < 4 || L > 12 || L % CPTC_K !== 0) {
		throw new RangeError(`encodeCptcViterbiCpu requires even trellis depth L in [4, 12] (got L=${L})`);
	}
	assertCptcTensorGeometry(experts, rowsPerExpert, cols, snap.blockSize, snap.scaleGroupSize);
	const weightsPerExp = rowsPerExpert * cols;
	if (weights.length !== experts * weightsPerExp) {
		throw new RangeError(`weights length (${weights.length}) != expected ${experts * weightsPerExp}`);
	}
	for (let i = 0; i < weights.length; i++) {
		if (!Number.isFinite(weights[i]!)) {
			throw new RangeError(`weights[${i}] (${weights[i]}) must be finite`);
		}
	}

	const numStates = 1 << (L - CPTC_K); // 2^(L-2) = 1024 for L=12
	const stateMask = numStates - 1;
	const stateVals = buildCptcLut4096F32(snap.a0, snap.a1, snap.lut127);
	const T = snap.blockSize;
	const wordsPerBlock = T / CPTC_WEIGHTS_PER_U32;
	const blocksPerExp = weightsPerExp / T;
	const packedWordsPerExp = weightsPerExp / CPTC_WEIGHTS_PER_U32;
	const groupsPerExp = weightsPerExp / snap.scaleGroupSize;
	const scWordsPerExp = groupsPerExp / 2;

	const packed = new Uint32Array(experts * packedWordsPerExp);
	const scales = new Uint32Array(experts * scWordsPerExp);
	const normBuf = new Float32Array(weightsPerExp);

	// Reusable Viterbi buffers
	let curCost = new Float32Array(numStates);
	let nxtCost = new Float32Array(numStates);
	const backPtr = new Uint16Array(T * numStates);
	const seq = new Float32Array(T);
	const codes = new Uint8Array(T);

	const runViterbi = (target: Float32Array, pinnedState: number): { endState: number; bestCode: Uint8Array } => {
		if (pinnedState >= 0) {
			curCost.fill(1e30);
			curCost[pinnedState] = 0;
		} else {
			curCost.fill(0);
		}
		// At step t, entering state `s` holds the (L-2) lower bits of window q_t = b[2t .. 2t+L-3];
		// choosing next 2-bit symbol `u` (placed at bit position 2t+L-2..2t+L-1) forms full L-bit window
		// q_t = s | (u << (L-2)), and transitions to next state s' = (s >>> 2) | (u << (L-4)).
		const topShift = L - CPTC_K;
		const nextShift = L - 2 * CPTC_K;
		for (let t = 0; t < T; t++) {
			const y = target[t]!;
			nxtCost.fill(1e30);
			const bpOff = t * numStates;
			for (let s = 0; s < numStates; s++) {
				const c0 = curCost[s]!;
				if (c0 >= 1e29) continue;
				const sShift = s >>> 2;
				for (let u = 0; u < 4; u++) {
					const q = s | (u << topShift);
					const diff = y - stateVals[q]!;
					const cand = c0 + diff * diff;
					const ns = sShift | (u << nextShift);
					if (cand < nxtCost[ns]!) {
						nxtCost[ns] = cand;
						backPtr[bpOff + ns] = s;
					}
				}
			}
			const tmp = curCost;
			curCost = nxtCost;
			nxtCost = tmp;
		}
		let endState = pinnedState;
		if (endState < 0) {
			let best = 1e30;
			endState = 0;
			for (let s = 0; s < numStates; s++) {
				if (curCost[s]! < best) {
					best = curCost[s]!;
					endState = s;
				}
			}
		}
		// Backtrace: at step t, transition s -> ns shifted in `u = ns >>> nextShift`,
		// which corresponds to bitstream symbol at cyclic position (t + (L/2 - 1)) % T!
		const symShift = L / CPTC_K - 1; // 5 for L=12
		let st = endState;
		for (let t = T - 1; t >= 0; t--) {
			const u = (st >>> nextShift) & 3;
			codes[(t + symShift) % T] = u;
			st = backPtr[t * numStates + st]!;
		}
		// Return the state at t = T/2 (or final state)
		let midState = endState;
		for (let t = T - 1; t >= T / 2; t--) {
			midState = backPtr[t * numStates + midState]!;
		}
		return { endState: midState & stateMask, bestCode: codes };
	};

	for (let e = 0; e < experts; e++) {
		const wBase = e * weightsPerExp;
		const scBase = e * scWordsPerExp;
		// Compute RMS group scales (N(0,1) normalized per group)
		for (let fg = 0; fg < groupsPerExp; fg++) {
			const gOff = wBase + fg * snap.scaleGroupSize;
			let sq = 0;
			for (let i = 0; i < snap.scaleGroupSize; i++) {
				const v = weights[gOff + i]!;
				sq += v * v;
			}
			const rms = Math.sqrt(sq / snap.scaleGroupSize);
			const h = f32ToF16Bits(rms);
			const sc = f16BitsToF32(h);
			if (!Number.isFinite(sc)) throw new RangeError(`expert ${e}, group ${fg} scale overflows f16`);
			const scWordIdx = scBase + (fg >>> 1);
			if ((fg & 1) === 0) scales[scWordIdx] = h;
			else scales[scWordIdx] = (scales[scWordIdx]! | (h << 16)) >>> 0;
			const inv = sc > 0 ? 1 / sc : 0;
			for (let i = 0; i < snap.scaleGroupSize; i++) {
				normBuf[fg * snap.scaleGroupSize + i] = weights[gOff + i]! * inv;
			}
		}

		const pBase = e * packedWordsPerExp;
		const half = T >>> 1;
		for (let b = 0; b < blocksPerExp; b++) {
			const bOff = b * T;
			// Pass 1: rotated by T/2 to estimate cyclic seam state at t=0
			for (let i = 0; i < T; i++) seq[i] = normBuf[bOff + ((i + half) % T)]!;
			const seamState = runViterbi(seq, -1).endState;
			// Pass 2: original order with start & end state pinned to seamState
			for (let i = 0; i < T; i++) seq[i] = normBuf[bOff + i]!;
			const { bestCode } = runViterbi(seq, seamState);
			const blkPBase = pBase + b * wordsPerBlock;
			for (let wi = 0; wi < wordsPerBlock; wi++) {
				let word = 0;
				const base = wi * CPTC_WEIGHTS_PER_U32;
				for (let bi = 0; bi < CPTC_WEIGHTS_PER_U32; bi++) {
					word |= (bestCode[base + bi]! & 3) << (bi * 2);
				}
				packed[blkPBase + wi] = word >>> 0;
			}
		}
	}

	return { packed, scales };
}

function lookaheadNextExpr(blockSize: 128 | 256, flat64Var: string, pBaseVar: string): string {
	return blockSize === 128
		? `Packed[select(${pBaseVar} + 4u, ${pBaseVar} - 4u, (${flat64Var} & 1u) != 0u)]`
		: `Packed[select(${pBaseVar} + 4u, ${pBaseVar} - 12u, (${flat64Var} & 3u) == 3u)]`;
}

function lookaheadNextVec4Expr(blockSize: 128 | 256, flat64Var: string): string {
	return blockSize === 128
		? `Packed[select(${flat64Var} + 1u, ${flat64Var} - 1u, (${flat64Var} & 1u) != 0u)].x`
		: `Packed[select(${flat64Var} + 1u, ${flat64Var} - 3u, (${flat64Var} & 3u) == 3u)].x`;
}

function scaleShiftFor64(scaleGroupSize: 64 | 128 | 256): number {
	return scaleGroupSize === 64 ? 0 : scaleGroupSize === 128 ? 1 : 2;
}

function emitShLut4096Decls(codec: CptcCodecSpec, useF16: boolean, fromBuf: boolean): string {
	const initConst = fromBuf ? "" : `const CPTC_LUT_INIT: array<f32, 127> = array<f32, 127>(${codec.lut127.map(fmtF32).join(", ")});\n`;
	if (useF16) {
		return `${initConst}var<workgroup> shLut: array<f16, 4096>;`;
	}
	return `${initConst}var<workgroup> shLut: array<u32, 2048>;\nfn sh_lut_f32(q: u32) -> f32 {\n\tlet p = unpack2x16float(shLut[q >> 1u]);\n\treturn select(p.x, p.y, (q & 1u) != 0u);\n}`;
}

function emitShLut4096BufBinding(bindingIdx: number, useF16: boolean): string {
	return useF16
		? `@group(0) @binding(${bindingIdx}) var<storage, read> LutBuf: array<vec4<f16>, 1024>;`
		: `@group(0) @binding(${bindingIdx}) var<storage, read> LutBuf: array<vec4<u32>, 512>;`;
}

function emitShLut4096Init(
	A0: string,
	A1: string,
	wgThreads: number,
	useF16: boolean,
	withBarrier: boolean,
	fromBuf: boolean,
	useShRedStage = false,
): string {
	const barrier = withBarrier ? "\n\tworkgroupBarrier();" : "";
	if (fromBuf) {
		if (useF16) {
			return `\tfor (var li = tid; li < 512u; li += ${wgThreads}u) {\n\t\tlet v0 = LutBuf[li];\n\t\tlet v1 = LutBuf[li + 512u];\n\t\tlet b0 = li << 2u;\n\t\tlet b1 = (li + 512u) << 2u;\n\t\tshLut[b0] = v0.x; shLut[b0 + 1u] = v0.y; shLut[b0 + 2u] = v0.z; shLut[b0 + 3u] = v0.w;\n\t\tshLut[b1] = v1.x; shLut[b1 + 1u] = v1.y; shLut[b1 + 2u] = v1.z; shLut[b1 + 3u] = v1.w;\n\t}${barrier}`;
		}
		return `\tfor (var li = tid; li < 512u; li += ${wgThreads}u) {\n\t\tlet v = LutBuf[li];\n\t\tlet b = li << 2u;\n\t\tshLut[b] = v.x; shLut[b + 1u] = v.y; shLut[b + 2u] = v.z; shLut[b + 3u] = v.w;\n\t}${barrier}`;
	}
	const stage = useShRedStage && wgThreads >= 128;
	const src = stage ? "shRed" : "CPTC_LUT_INIT";
	const stagePrefix = stage ? `\tif (tid < 127u) { shRed[tid] = CPTC_LUT_INIT[tid]; }\n\tworkgroupBarrier();\n` : "";
	if (useF16) {
		return `${stagePrefix}\tfor (var li = tid; li < 4096u; li += ${wgThreads}u) {\n\t\tlet lidx = ((${A0}u * li) >> 26u) + ((${A1}u * li) >> 26u);\n\t\tshLut[li] = f16(${src}[lidx]);\n\t}${barrier}`;
	}
	return `${stagePrefix}\tfor (var li = tid; li < 2048u; li += ${wgThreads}u) {\n\t\tlet q0 = li << 1u;\n\t\tlet q1 = q0 | 1u;\n\t\tlet i0 = ((${A0}u * q0) >> 26u) + ((${A1}u * q0) >> 26u);\n\t\tlet i1 = ((${A0}u * q1) >> 26u) + ((${A1}u * q1) >> 26u);\n\t\tshLut[li] = pack2x16float(vec2<f32>(${src}[i0], ${src}[i1]));\n\t}${barrier}`;
}

function emitShLut4096DecodeWord(
	curVar: string,
	nxtVar: string,
	dstFn: (qIdx: number, vec4Expr: string) => string,
	qBase: number,
	asF16: boolean,
	lutIsF16: boolean,
): string {
	const ext12 = (v: string, off: number) => (off === 0 ? `(${v} & 4095u)` : `((${v} >> ${off}u) & 4095u)`);
	const quad = (q0: string, q1: string, q2: string, q3: string) =>
		lutIsF16
			? asF16
				? `vec4<f16>(shLut[${q0}], shLut[${q1}], shLut[${q2}], shLut[${q3}])`
				: `vec4<f32>(f32(shLut[${q0}]), f32(shLut[${q1}]), f32(shLut[${q2}]), f32(shLut[${q3}]))`
			: `vec4<f32>(sh_lut_f32(${q0}), sh_lut_f32(${q1}), sh_lut_f32(${q2}), sh_lut_f32(${q3}))`;
	return `{
		let hi = (${curVar} >> 22u) | (${nxtVar} << 10u);
		${dstFn(qBase + 0, quad(ext12(curVar, 0), ext12(curVar, 2), ext12(curVar, 4), ext12(curVar, 6)))}
		${dstFn(qBase + 1, quad(ext12(curVar, 8), ext12(curVar, 10), ext12(curVar, 12), ext12(curVar, 14)))}
		${dstFn(qBase + 2, quad(ext12(curVar, 16), ext12(curVar, 18), ext12(curVar, 20), ext12("hi", 0)))}
		${dstFn(qBase + 3, quad(ext12("hi", 2), ext12("hi", 4), ext12("hi", 6), ext12("hi", 8)))}
	}`;
}

function validateCptcDecodeMode(mode: CptcDecodeMode, L: number, codec: CptcCodecSpec): void {
	if (mode !== "sh_lut4096_buf" && mode !== "sh_lut4096" && mode !== "pair_lut" && mode !== "mul_f32") {
		throw new RangeError(`Unknown decodeMode "${String(mode)}"`);
	}
	if ((mode === "pair_lut" || mode === "sh_lut4096" || mode === "sh_lut4096_buf") && L > 12) {
		throw new RangeError(`${mode} decodeMode requires trellis depth L <= 12 (got L=${L})`);
	}
	if (mode === "sh_lut4096" || mode === "sh_lut4096_buf") {
		assertHalfLut(codec.lut127);
	}
}

function emitPairLutDecodeWord(
	curVar: string,
	nxtVar: string,
	dstFn: (qIdx: number, vec4Expr: string) => string,
	qBase: number,
	asF16: boolean,
): string {
	const wrap = (a: string, b: string) =>
		asF16
			? `vec4<f16>(vec2<f16>(unpack2x16float(${a})), vec2<f16>(unpack2x16float(${b})))`
			: `vec4<f32>(unpack2x16float(${a}), unpack2x16float(${b}))`;
	return `{
		let t14 = (${curVar} >> 20u) | (${nxtVar} << 12u);
		${dstFn(qBase + 0, wrap(`PairLut[${curVar} & 16383u]`, `PairLut[(${curVar} >> 4u) & 16383u]`))}
		${dstFn(qBase + 1, wrap(`PairLut[(${curVar} >> 8u) & 16383u]`, `PairLut[(${curVar} >> 12u) & 16383u]`))}
		${dstFn(qBase + 2, wrap(`PairLut[(${curVar} >> 16u) & 16383u]`, `PairLut[t14 & 16383u]`))}
		${dstFn(qBase + 3, wrap(`PairLut[(t14 >> 4u) & 16383u]`, `PairLut[(t14 >> 8u) & 16383u]`))}
	}`;
}

function emitMulWgDecodeWord(
	curVar: string,
	nxtVar: string,
	A0: string,
	A1: string,
	dstFn: (qIdx: number, vec4Expr: string) => string,
	qBase: number,
	asF16: boolean,
): string {
	const quad = (q0: string, q1: string, q2: string, q3: string, tag: string, qIdx: number) => {
		const wExpr = asF16
			? `vec4<f16>(f16(cptcLut[${tag}.x]), f16(cptcLut[${tag}.y]), f16(cptcLut[${tag}.z]), f16(cptcLut[${tag}.w]))`
			: `vec4<f32>(cptcLut[${tag}.x], cptcLut[${tag}.y], cptcLut[${tag}.z], cptcLut[${tag}.w])`;
		return `{
			let ${tag}_q = vec4<u32>(${q0}, ${q1}, ${q2}, ${q3});
			let ${tag} = ((${A0}u * ${tag}_q) >> vec4<u32>(26u)) + ((${A1}u * ${tag}_q) >> vec4<u32>(26u));
			${dstFn(qIdx, wExpr)}
		}`;
	};
	return `{
		let c1 = ${curVar} >> 8u;
		let t2 = (${curVar} >> 18u) | (${nxtVar} << 14u);
		${quad(curVar, `${curVar} >> 2u`, `${curVar} >> 4u`, `${curVar} >> 6u`, "ia", qBase + 0)}
		${quad("c1", "c1 >> 2u", "c1 >> 4u", "c1 >> 6u", "ib", qBase + 1)}
		${quad(`${curVar} >> 16u`, "t2", "t2 >> 2u", "t2 >> 4u", "ic", qBase + 2)}
		${quad("t2 >> 6u", "t2 >> 8u", "t2 >> 10u", "t2 >> 12u", "id", qBase + 3)}
	}`;
}

const CPTC_SUBGROUP_DIRECTIVES = "enable subgroups;\nrequires subgroup_id;\ndiagnostic(off, subgroup_uniformity);\n";
const CPTC_SUBGROUP_PARAMS =
	", @builtin(subgroup_invocation_id) sgLane: u32, @builtin(subgroup_id) sgId: u32, @builtin(subgroup_size) sgSize: u32, @builtin(num_subgroups) sgCount: u32";

function resolveSubgroupSupport(device: GPUDevice, lanes: number, wgThreads: number, forceFallback: boolean): boolean {
	if (forceFallback || !device.features.has("subgroups")) return false;
	const hasSubgroupId = globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("subgroup_id") ?? false;
	if (!hasSubgroupId) return false;
	const info = (device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }).adapterInfo;
	const minSz = info?.subgroupMinSize;
	const maxSz = info?.subgroupMaxSize;
	if (minSz !== undefined && (minSz < lanes || (minSz & (minSz - 1)) !== 0)) return false;
	if (maxSz !== undefined && (maxSz > wgThreads || (maxSz & (maxSz - 1)) !== 0)) return false;
	return true;
}

export function cptcStreamingRowsPerWg(spec: Pick<CptcStreamingSpec, "wgThreads" | "lanesPerRow" | "rowsPerGroup">): number {
	if (spec.wgThreads !== 64 && spec.wgThreads !== 128) {
		throw new RangeError(`wgThreads (${String(spec.wgThreads)}) must be 64 or 128`);
	}
	if (spec.lanesPerRow !== 2 && spec.lanesPerRow !== 4 && spec.lanesPerRow !== 8) {
		throw new RangeError(`lanesPerRow (${String(spec.lanesPerRow)}) must be 2, 4, or 8`);
	}
	if (spec.rowsPerGroup !== 1 && spec.rowsPerGroup !== 2) {
		throw new RangeError(`rowsPerGroup (${String(spec.rowsPerGroup)}) must be 1 or 2`);
	}
	return (spec.wgThreads / spec.lanesPerRow) * spec.rowsPerGroup;
}

/**
 * Uniform buffer (16 B) and 2D dispatch geometry for direct K=1 streaming CPTC.
 *   d.rows:         output rows per expert (`I` for gateUp, `H` for down)
 *   d.groupsPerRow: `cols / 64` (36 for H=2304, 18 for I=1152)
 *   d.wordsPerRow:  `cols / 16` (144 for H=2304, 72 for I=1152)
 *   d.xVec4Stride:  `cols / 4`
 */
export function cptcStreamingDispatch(
	spec: Pick<CptcStreamingSpec, "wgThreads" | "lanesPerRow" | "rowsPerGroup">,
	rows: number,
	cols: number,
	topK: number,
): CptcStreamingDispatch {
	assertPositiveSafeInt("rows", rows);
	assertPositiveSafeInt("cols", cols);
	assertPositiveSafeInt("topK", topK);
	if (cols % 64 !== 0) throw new RangeError(`cols (${cols}) must be divisible by 64`);
	const uniform = new ArrayBuffer(16);
	const u32 = new Uint32Array(uniform);
	u32[0] = rows >>> 0;
	u32[1] = (cols / 64) >>> 0;
	u32[2] = (cols / CPTC_WEIGHTS_PER_U32) >>> 0;
	u32[3] = (cols / 4) >>> 0;
	const rowsPerWg = cptcStreamingRowsPerWg(spec);
	return { uniform, wgX: Math.ceil(rows / rowsPerWg), wgY: topK, rowsPerWg };
}

/**
 * Generate K=1 streaming CPTC WGSL shader (`gateUp` or parallel `wg.y = topK` `down`).
 * Bindings:
 *   gateUp: 0 Packed, 1 Sc, 2 X, 3 Y, 4 d(uniform), 5 Ids[, 6 PairLut (when pair_lut)]
 *   down:   0 Packed, 1 Sc, 2 X, 3 Y, 4 d(uniform), 5 Ids, 6 Gates[, 7 PairLut (when pair_lut)]
 */
export function cptcStreamingWGSL(spec: CptcStreamingSpec, op: "gateUp" | "down", pairedTopK = 0): string {
	const codec = snapshotCptcCodec(spec.codec);
	if (op !== "gateUp" && op !== "down") throw new RangeError(`Unknown op "${String(op)}"`);
	validateCptcDecodeMode(spec.decodeMode, cptcLFromCoeffs(codec.a0, codec.a1), codec);
	const useShLutBuf = spec.decodeMode === "sh_lut4096_buf";
	const useShLut = spec.decodeMode === "sh_lut4096" || useShLutBuf;
	const emitF16 = useShLut && spec.useF16 === true;
	if (spec.wgThreads !== 64 && spec.wgThreads !== 128) throw new RangeError(`wgThreads (${spec.wgThreads}) must be 64 or 128`);
	if (spec.lanesPerRow !== 2 && spec.lanesPerRow !== 4 && spec.lanesPerRow !== 8) {
		throw new RangeError(`lanesPerRow (${spec.lanesPerRow}) must be 2, 4, or 8`);
	}
	if (spec.rowsPerGroup !== 1 && spec.rowsPerGroup !== 2) throw new RangeError(`rowsPerGroup (${spec.rowsPerGroup}) must be 1 or 2`);
	if (pairedTopK !== 0 && (!Number.isSafeInteger(pairedTopK) || pairedTopK < 1 || pairedTopK > 255)) {
		throw new RangeError(`pairedTopK (${pairedTopK}) must be 0 or an integer in [1, 255]`);
	}
	const gCap = assertValidCap("gateCap", spec.gateCap);
	const uCap = assertValidCap("upCap", spec.upCap);
	const isGateUp = op === "gateUp";
	const useSg = spec.useSubgroups === true;
	const L = spec.lanesPerRow;
	const G = spec.wgThreads / L;
	const R = spec.rowsPerGroup;
	const scShift = scaleShiftFor64(codec.scaleGroupSize);
	const blockWords = codec.blockSize / CPTC_WEIGHTS_PER_U32;
	const blockMask = blockWords - 1;
	const A0 = ((codec.a0 << 16) >>> 0).toString();
	const A1 = ((codec.a1 << 16) >>> 0).toString();

	const bindings = [
		`@group(0) @binding(0) var<storage, read> Packed: array<u32>;`,
		`@group(0) @binding(1) var<storage, read> Sc: array<u32>;`,
		`@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;`,
		`@group(0) @binding(3) var<storage, read_write> Y: array<f32>;`,
		`@group(0) @binding(4) var<uniform> d: CptcStreamDims;`,
		`@group(0) @binding(5) var<storage, read> Ids: array<u32>;`,
	];
	if (!isGateUp) bindings.push(`@group(0) @binding(6) var<storage, read> Gates: array<f32>;`);
	if (spec.decodeMode === "pair_lut") {
		bindings.push(`@group(0) @binding(${isGateUp ? 6 : 7}) var<storage, read> PairLut: array<u32>;`);
	} else if (useShLutBuf) {
		bindings.push(emitShLut4096BufBinding(isGateUp ? 6 : 7, emitF16));
	}

	const lutDecls =
		useShLut
			? emitShLut4096Decls(codec, emitF16, useShLutBuf)
			: spec.decodeMode === "mul_f32"
				? `const CPTC_LUT_INIT: array<f32, 127> = array<f32, 127>(${codec.lut127.map(fmtF32).join(", ")});\nvar<workgroup> cptcLut: array<f32, 128>;`
				: "";
	const lutInit =
		useShLut
			? emitShLut4096Init(A0, A1, spec.wgThreads, emitF16, true, useShLutBuf, true)
			: spec.decodeMode === "mul_f32"
				? `\tfor (var li = tid; li < 127u; li += ${spec.wgThreads}u) { cptcLut[li] = CPTC_LUT_INIT[li]; }\n\tworkgroupBarrier();`
				: "";

	const decodeWord = (curV: string, nxtV: string, xIdxExpr: string, accV: string): string => {
		const dst = (qIdx: number, wExpr: string) => `${accV} += dot(${wExpr}, X[${xIdxExpr} + ${qIdx}u]);`;
		return useShLut
			? emitShLut4096DecodeWord(curV, nxtV, dst, 0, false, emitF16)
			: spec.decodeMode === "pair_lut"
				? emitPairLutDecodeWord(curV, nxtV, dst, 0, false)
				: emitMulWgDecodeWord(curV, nxtV, A0, A1, dst, 0, false);
	};

	// Step by 2-word (32-weight) chunks (`wi = kLane * 2u; wi < d.wordsPerRow; wi += L * 2u`)
	// Zero load imbalance for BOTH w13 (144 words -> 72 chunks) and w2 (72 words -> 36 chunks)!
	const decodeRowLoop = (rowVar: string, accVar: string): string => `{
		let rowWordBase = ${rowVar} * d.wordsPerRow;
		for (var wi = kLane * 2u; wi < d.wordsPerRow; wi += ${L * 2}u) {
			let flatW = rowWordBase + wi;
			let bStart = flatW & ~${blockMask}u;
			let inBlk = flatW & ${blockMask}u;
			let w0 = Packed[flatW];
			let w1 = Packed[flatW + 1u];
			let wN = Packed[bStart + ((inBlk + 2u) & ${blockMask}u)];
			let scFlat = flatW >> ${scShift + 2}u;
			let scP = unpack2x16float(Sc[scFlat >> 1u]);
			let sc = select(scP.x, scP.y, (scFlat & 1u) != 0u);
			let xb = xOff + wi * 4u;
			var dot32 = 0.0;
			${decodeWord("w0", "w1", "xb", "dot32")}
			${decodeWord("w1", "wN", "xb + 4u", "dot32")}
			${accVar} = fma(dot32, sc, ${accVar});
		}
	}`;

	const emitWgReduce = (accExpr: string, outVar: string, declare: boolean): string => {
		const steps: string[] = [
			`\t${declare ? `var ${outVar}: f32;\n\t` : ""}shRed[redBase + kLane] = ${accExpr};`,
			`\tworkgroupBarrier();`,
		];
		for (let m = L >> 1; m >= 1; m >>= 1) {
			steps.push(`\tif (kLane < ${m}u) { shRed[redBase + kLane] += shRed[redBase + kLane + ${m}u]; }`);
			steps.push(`\tworkgroupBarrier();`);
		}
		// Only lane zero consumes the result and overwrites this slot in the next reduction.
		steps.push(`\tif (kLane == 0u) { ${outVar} = shRed[redBase]; }`);
		return steps.join("\n");
	};

	const emitReduce = (accExpr: string, outVar: string): string => {
		if (!useSg) return emitWgReduce(accExpr, outVar, true);
		const xors: string[] = [];
		for (let m = L >> 1; m >= 1; m >>= 1) xors.push(`\t\t${outVar} += subgroupShuffleXor(${outVar}, ${m}u);`);
		return `\tvar ${outVar}: f32;\n\tif (fullSubgroups) {\n\t\t${outVar} = ${accExpr};\n${xors.join("\n")}\n\t} else {\n${emitWgReduce(accExpr, outVar, false)}\n\t}`;
	};

	const rowBodyAndStore = range(R)
		.map((r) => {
			if (isGateUp) {
				const rG = emitReduce(`accG${r}`, `sg_${r}`);
				const rU = emitReduce(`accU${r}`, `su_${r}`);
				const situ = `${softcapExpr(`sg_${r}`, gCap)} * sigmoid_safe(sg_${r}) * ${softcapExpr(`su_${r}`, uCap)}`;
				return `\tlet rClamped${r} = min(outRow + ${r}u, d.rows - 1u);
\tlet rowG${r} = baseRow + 2u * rClamped${r};
\tlet rowU${r} = rowG${r} + 1u;
\tvar accG${r} = 0.0;
\t${decodeRowLoop(`rowG${r}`, `accG${r}`)}
${rG}
\tvar accU${r} = 0.0;
\t${decodeRowLoop(`rowU${r}`, `accU${r}`)}
${rU}
\tif (kLane == 0u && outRow + ${r}u < d.rows) { Y[route * d.rows + outRow + ${r}u] = ${situ}; }`;
			}
			const rD = emitReduce(`acc${r} * effScale`, `sd_${r}`);
			return `\tlet row${r} = baseRow + min(outRow + ${r}u, d.rows - 1u);
\tvar acc${r} = 0.0;
\t${decodeRowLoop(`row${r}`, `acc${r}`)}
${rD}
\tif (kLane == 0u && outRow + ${r}u < d.rows) { Y[route * d.rows + outRow + ${r}u] = sd_${r}; }`;
		})
		.join("\n");

	const laneSetup = useSg
		? `\tlet fullSubgroups = sgSize >= ${L}u && (sgSize & (sgSize - 1u)) == 0u && sgSize * sgCount == ${spec.wgThreads}u;
\tlet tid = select(lid.y * ${L}u + lid.x, sgId * sgSize + sgLane, fullSubgroups);
\tlet kLane = select(lid.x, sgLane % ${L}u, fullSubgroups);
\tlet grp = select(lid.y, sgId * (sgSize / ${L}u) + sgLane / ${L}u, fullSubgroups);
\tlet redBase = grp * ${L}u;`
		: `\tlet tid = lid.y * ${L}u + lid.x;
\tlet kLane = lid.x;
\tlet grp = lid.y;
\tlet redBase = grp * ${L}u;`;

	return /* wgsl */ `${emitF16 ? "enable f16;\n" : ""}${useSg ? CPTC_SUBGROUP_DIRECTIVES : ""}struct CptcStreamDims {
	rows: u32,
	groupsPerRow: u32,
	wordsPerRow: u32,
	xVec4Stride: u32,
}
fn sigmoid_safe(x: f32) -> f32 {
	let s = 1.0 / (1.0 + exp(-abs(x)));
	return select(1.0 - s, s, x >= 0.0);
}
${bindings.join("\n")}
${lutDecls}
var<workgroup> shRed: array<f32, ${spec.wgThreads}>;

@compute @workgroup_size(${L}, ${G}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${useSg ? CPTC_SUBGROUP_PARAMS : ""}) {
${laneSetup}
${lutInit}
	${pairedTopK ? "let pairAndSlot = Ids[wg.y]; let route = pairAndSlot >> 8u;" : "let route = wg.y;"}
	let expert = ${pairedTopK ? "pairAndSlot & 255u" : "Ids[route]"};
	let xOff = ${!isGateUp ? "route * d.xVec4Stride" : pairedTopK ? `(route / ${pairedTopK}u) * d.xVec4Stride` : "0u"};
	let outRow = (wg.x * ${G}u + grp) * ${R}u;
	let baseRow = expert * ${isGateUp ? "2u * " : ""}d.rows;
	let effScale = ${isGateUp ? "1.0" : "Gates[route]"};
${rowBodyAndStore}
}`;
}

export function createCptcStreamingPipelines(
	device: GPUDevice,
	opts: CptcStreamingPipelineOptions,
): CptcStreamingPipelines {
	const w13Codec = snapshotCptcCodec(opts.w13Codec);
	const w2Codec = snapshotCptcCodec(opts.w2Codec);
	const l13 = cptcLFromCoeffs(w13Codec.a0, w13Codec.a1);
	const l2 = cptcLFromCoeffs(w2Codec.a0, w2Codec.a1);
	const maxL = Math.max(l13, l2);
	const canShLut = maxL <= 12 && lutFitsHalf(w13Codec.lut127) && lutFitsHalf(w2Codec.lut127);
	const decodeMode: CptcDecodeMode = opts.decodeMode ?? (canShLut ? "sh_lut4096" : "mul_f32");
	validateCptcDecodeMode(decodeMode, l13, w13Codec);
	validateCptcDecodeMode(decodeMode, l2, w2Codec);
	const forceFb = opts.forceWorkgroupFallback === true;
	const gateCap = assertValidCap("gateCap", opts.gateCap);
	const upCap = assertValidCap("upCap", opts.upCap);

	const isShLut = decodeMode === "sh_lut4096" || decodeMode === "sh_lut4096_buf";
	const useF16Lut = isShLut && device.features.has("shader-f16");
	const guLanes = opts.gateUp?.lanesPerRow ?? (isShLut ? 2 : 4);
	const dnLanes = opts.down?.lanesPerRow ?? 2;
	const guWg = opts.gateUp?.wgThreads ?? (isShLut ? 128 : 64);
	const dnWg = opts.down?.wgThreads ?? (isShLut ? 128 : 64);
	const guR = opts.gateUp?.rowsPerGroup ?? (isShLut ? 1 : 2);
	const dnR = opts.down?.rowsPerGroup ?? (isShLut ? 1 : 2);

	const guSg = resolveSubgroupSupport(device, guLanes, guWg, forceFb);
	const dnSg = resolveSubgroupSupport(device, dnLanes, dnWg, forceFb);

	const gateUpSpec: CptcStreamingSpec = {
		decodeMode,
		lanesPerRow: guLanes,
		rowsPerGroup: guR,
		wgThreads: guWg,
		useSubgroups: guSg,
		useF16: useF16Lut,
		gateCap,
		upCap,
		codec: w13Codec,
	};
	const downSpec: CptcStreamingSpec = {
		decodeMode,
		lanesPerRow: dnLanes,
		rowsPerGroup: dnR,
		wgThreads: dnWg,
		useSubgroups: dnSg,
		useF16: useF16Lut,
		gateCap,
		upCap,
		codec: w2Codec,
	};

	const mk = (label: string, code: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
		});

	const gateUp = mk(`cptc_stream_${decodeMode}_gateUp`, cptcStreamingWGSL(gateUpSpec, "gateUp", 0));
	const down = mk(`cptc_stream_${decodeMode}_down`, cptcStreamingWGSL(downSpec, "down", 0));
	const pairedTopK = opts.pairedTopK ?? 0;
	const gateUpPaired = pairedTopK > 0 ? mk(`cptc_stream_${decodeMode}_gateUp_paired`, cptcStreamingWGSL(gateUpSpec, "gateUp", pairedTopK)) : undefined;
	const downPaired = pairedTopK > 0 ? mk(`cptc_stream_${decodeMode}_down_paired`, cptcStreamingWGSL(downSpec, "down", pairedTopK)) : undefined;

	return {
		usesSubgroups: guSg && dnSg,
		decodeMode,
		gateUp,
		down,
		...(gateUpPaired ? { gateUpPaired } : {}),
		...(downPaired ? { downPaired } : {}),
		gateUpSpec,
		downSpec,
	};
}

/**
 * Shared-X TILE_M=2 CPTC verify/small-T MoE shader supporting BOTH `useF16 = true` (1 KiB `shX`)
 * and portable WebGPU 1.0 `useF16 = false` (2 KiB `shX`, zero `shader-f16` requirement!),
 * plus both `pair_lut` (`L <= 12`) and `mul_f32` (`L <= 16`).
 */
export function emitCptcSeqHM2ShXShader(
	isGateUp: boolean,
	codecInput: CptcCodecSpec,
	opts: { decodeMode?: CptcDecodeMode; useF16?: boolean; direct?: boolean; useSubgroups?: boolean; gateCap?: number; upCap?: number } = {},
): string {
	const codec = snapshotCptcCodec(codecInput);
	const useF16 = opts.useF16 === true;
	const direct = opts.direct === true;
	const useSg = opts.useSubgroups === true;
	const gCap = assertValidCap("gateCap", opts.gateCap);
	const uCap = assertValidCap("upCap", opts.upCap);
	const L = cptcLFromCoeffs(codec.a0, codec.a1);
	const mode: CptcDecodeMode = opts.decodeMode ?? (L <= 12 && lutFitsHalf(codec.lut127) ? "sh_lut4096" : "mul_f32");
	validateCptcDecodeMode(mode, L, codec);
	const usePairLut = mode === "pair_lut";
	const useShLutBuf = mode === "sh_lut4096_buf";
	const useShLut = mode === "sh_lut4096" || useShLutBuf;
	const hasLutBuf = usePairLut || useShLutBuf;
	const scShift = scaleShiftFor64(codec.scaleGroupSize);
	const A0 = ((codec.a0 << 16) >>> 0).toString();
	const A1 = ((codec.a1 << 16) >>> 0).toString();
	const WG_SIZE = 128;
	const BN = 64;

	const decodeWord = (curV: string, nxtV: string, dotQuad: (q: number, wExpr: string) => string, qBase: number) =>
		useShLut
			? emitShLut4096DecodeWord(curV, nxtV, dotQuad, qBase, false, useF16)
			: usePairLut
				? emitPairLutDecodeWord(curV, nxtV, dotQuad, qBase, false)
				: emitMulWgDecodeWord(curV, nxtV, A0, A1, dotQuad, qBase, false);

	const emitLoop = (rowVar: string, accPfx: string, nTok: number): string => {
		const ms = range(nTok);
		const gStep = nTok === 1 ? 8 : 4;
		const mStride = gStep * 16;
		const initG = ms.map((m) => `\t\t\t\t\tvar g_${m} = 0.0;`).join("\n");
		const upd = ms.map((m) => `\t\t\t\t\t${accPfx}_${m} = fma(sc, g_${m}, ${accPfx}_${m});`).join("\n");
		const readShX = (idx: string) => (useF16 ? `vec4<f32>(shX[${idx}])` : `shX[${idx}]`);
		const storeShX = (src: string) => (useF16 ? `vec4<f16>(clamp(${src}, vec4<f32>(-65504.0), vec4<f32>(65504.0)))` : src);
		const dotQuad = (q: number, wExpr: string) => {
			const dots = ms.map((m) => `g_${m} += dot(wv, ${readShX(`${m * mStride}u + kOff + ${q}u`)});`).join(" ");
			return `{ let wv = ${wExpr}; ${dots} }`;
		};
		const loadX =
			nTok === 1
				? `\t\t\t\tif (gg + (tid >> 4u) < d.groupsPerRow) {
\t\t\t\t\tshX[tid] = ${storeShX("X[xBase_0 + gg * 16u + tid]")};
\t\t\t\t}`
				: `\t\t\t\tlet tm = tid >> 6u;
\t\t\t\tlet tk = tid & 63u;
\t\t\t\tlet xb = select(xBase_0, xBase_1, tm != 0u);
\t\t\t\tif (gg + (tk >> 4u) < d.groupsPerRow) {
\t\t\t\t\tshX[tid] = ${storeShX("X[xb + gg * 16u + tk]")};
\t\t\t\t}`;
		return `\t\t\tfor (var gg = 0u; gg < d.groupsPerRow; gg += ${gStep}u) {
${loadX}
\t\t\t\tworkgroupBarrier();
\t\t\t\tfor (var sub = 0u; sub < ${gStep}u; sub += 2u) {
\t\t\t\t\tlet g = gg + sub + kLane;
\t\t\t\t\tif (g < d.groupsPerRow) {
\t\t\t\t\t\tlet kOff = (sub + kLane) * 16u;
\t\t\t\t\t\tlet flat64 = ${rowVar} * d.groupsPerRow + g;
\t\t\t\t\t\tlet v = Packed[flat64];
\t\t\t\t\t\tlet w0 = v.x; let w1 = v.y; let w2 = v.z; let w3 = v.w;
\t\t\t\t\t\tlet wN = ${lookaheadNextVec4Expr(codec.blockSize, "flat64")};
\t\t\t\t\t\tlet scFlat = flat64 >> ${scShift}u;
\t\t\t\t\t\tlet scP = unpack2x16float(Sc[scFlat >> 1u]);
\t\t\t\t\t\tlet sc = select(scP.x, scP.y, (scFlat & 1u) != 0u);
${initG}
\t\t\t\t\t\t${decodeWord("w0", "w1", dotQuad, 0)}
\t\t\t\t\t\t${decodeWord("w1", "w2", dotQuad, 4)}
\t\t\t\t\t\t${decodeWord("w2", "w3", dotQuad, 8)}
\t\t\t\t\t\t${decodeWord("w3", "wN", dotQuad, 12)}
${upd}
\t\t\t\t\t}
\t\t\t\t}
\t\t\t\tworkgroupBarrier();
\t\t\t}`;
	};

	const emitRed = (accVar: string, outVar: string) =>
		useSg
			? `\t\t\tvar ${outVar}: f32;\n\t\t\tif (fullSg) { ${outVar} = ${accVar} + subgroupShuffleXor(${accVar}, 1u); } else { ${outVar} = reduce_pair_wg(${accVar}, tid, grp); }`
			: `\t\t\tlet ${outVar} = reduce_pair_wg(${accVar}, tid, grp);`;

	const emitSlice = (nTok: number): string => {
		const ms = range(nTok);
		const hdr = isGateUp
			? ms.map((m) => `\t\t\tlet p_${m} = tile.p0[${m}]; let xBase_${m} = (p_${m} >> 8u) * d.xRowVec4;`).join("\n")
			: ms.map((m) => `\t\t\tlet p_${m} = tile.p0[${m}]; let pairIdx_${m} = (p_${m} >> 8u) * d.topK + (p_${m} & 0xffu); let xBase_${m} = pairIdx_${m} * d.xRowVec4;`).join("\n");
		if (isGateUp) {
			const initG = ms.map((m) => `\t\t\tvar ag_${m} = 0.0;`).join("\n");
			const redG = ms.map((m) => emitRed(`ag_${m}`, `sg_${m}`)).join("\n");
			const initU = ms.map((m) => `\t\t\tvar au_${m} = 0.0;`).join("\n");
			const redU = ms.map((m) => emitRed(`au_${m}`, `su_${m}`)).join("\n");
			const stores = ms
				.map(
					(m) => `\t\t\tif (kLane == 0u && validRow) {
\t\t\t\tlet pairIdx = (p_${m} >> 8u) * d.topK + (p_${m} & 0xffu);
\t\t\t\tMid[pairIdx * d.rows + outRow] = ${softcapExpr(`sg_${m}`, gCap)} * sigmoid_safe(sg_${m}) * ${softcapExpr(`su_${m}`, uCap)};
\t\t\t}`,
				)
				.join("\n");
			return `${hdr}\n\t\t\tlet rowG = expert * (d.rows << 1u) + (rClamped << 1u);\n\t\t\tlet rowU = rowG + 1u;\n${initG}\n${emitLoop("rowG", "ag", nTok)}\n${redG}\n${initU}\n${emitLoop("rowU", "au", nTok)}\n${redU}\n${stores}`;
		}
		const initA = ms.map((m) => `\t\t\tvar ad_${m} = 0.0;`).join("\n");
		const redWrite = ms
			.map(
				(m) => `${emitRed(`ad_${m}`, `sd_${m}`)}
\t\t\tif (kLane == 0u && validRow) {
\t\t\t\tPair[pairIdx_${m} * d.rows + outRow] = sd_${m} * RouteW[pairIdx_${m}];
\t\t\t}`,
			)
			.join("\n");
		return `${hdr}\n\t\t\tlet rowD = expert * d.rows + rClamped;\n${initA}\n${emitLoop("rowD", "ad", nTok)}\n${redWrite}`;
	};

	const bindingsList = isGateUp
		? [
				`@group(0) @binding(0) var<storage, read> Packed: array<vec4<u32>>;`,
				`@group(0) @binding(1) var<storage, read> Sc: array<u32>;`,
				`@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;`,
				`@group(0) @binding(3) var<storage, read_write> Mid: array<f32>;`,
				`@group(0) @binding(4) var<uniform> d: Q25KStepDims;`,
				`@group(0) @binding(5) var<storage, read> Tiles: array<KStepExpertTile>;`,
				...(usePairLut ? [`@group(0) @binding(6) var<storage, read> PairLut: array<u32>;`] : useShLutBuf ? [emitShLut4096BufBinding(6, useF16)] : []),
				...(direct ? [`@group(0) @binding(${hasLutBuf ? 7 : 6}) var<storage, read> TileArgs: array<u32>;`] : []),
			]
		: [
				`@group(0) @binding(0) var<storage, read> Packed: array<vec4<u32>>;`,
				`@group(0) @binding(1) var<storage, read> Sc: array<u32>;`,
				`@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;`,
				`@group(0) @binding(3) var<storage, read_write> Pair: array<f32>;`,
				`@group(0) @binding(4) var<uniform> d: Q25KStepDims;`,
				`@group(0) @binding(5) var<storage, read> Tiles: array<KStepExpertTile>;`,
				`@group(0) @binding(6) var<storage, read> RouteW: array<f32>;`,
				...(usePairLut ? [`@group(0) @binding(7) var<storage, read> PairLut: array<u32>;`] : useShLutBuf ? [emitShLut4096BufBinding(7, useF16)] : []),
				...(direct ? [`@group(0) @binding(${hasLutBuf ? 8 : 7}) var<storage, read> TileArgs: array<u32>;`] : []),
			];

	const lutDecl = useShLut
		? emitShLut4096Decls(codec, useF16, useShLutBuf)
		: usePairLut
			? ""
			: `const CPTC_LUT_INIT: array<f32, 127> = array<f32, 127>(${codec.lut127.map(fmtF32).join(", ")});\nvar<workgroup> cptcLut: array<f32, 128>;`;
	const lutInit = useShLut
		? emitShLut4096Init(A0, A1, WG_SIZE, useF16, true, useShLutBuf, true)
		: usePairLut
			? ""
			: `\tif (tid < 127u) { cptcLut[tid] = CPTC_LUT_INIT[tid]; }\n\tworkgroupBarrier();`;

	const extraParam = direct ? ", @builtin(num_workgroups) nwg: vec3<u32>" : "";
	const laneSetup = useSg
		? `\tlet fullSg = sgSize >= 2u && (sgSize & (sgSize - 1u)) == 0u && sgSize * sgCount == ${WG_SIZE}u;\n\tlet tid = select(lid.x, sgId * sgSize + sgLane, fullSg);`
		: `\tlet tid = lid.x;`;
	const tileOpen = direct
		? `\tlet totalTiles = TileArgs[1];\n\tfor (var tileIdx = wg.y; tileIdx < totalTiles; tileIdx += nwg.y) {\n\t\tlet tile = Tiles[tileIdx];\n\t\tlet expert = tile.expert;\n\t\tlet cnt = tile.count;\n\t\tif (cnt == 0u) { continue; }`
		: `\tlet tile = Tiles[wg.y];\n\tlet expert = tile.expert;\n\tlet cnt = tile.count;\n\tif (cnt == 0u) { return; }\n\t{`;

	return /* wgsl */ `${useF16 ? "enable f16;\n" : ""}${useSg ? CPTC_SUBGROUP_DIRECTIVES : ""}struct Q25KStepDims {
	rows: u32,
	groupsPerRow: u32,
	scWordsPerRow: u32,
	topK: u32,
	xRowVec4: u32,
	numTiles: u32,
	_p0: u32,
	_p1: u32,
}
struct KStepExpertTile {
	expert: u32,
	count: u32,
	_pad0: u32,
	_pad1: u32,
	p0: vec4<u32>,
	p1: vec4<u32>,
}
fn sigmoid_safe(x: f32) -> f32 {
	let s = 1.0 / (1.0 + exp(-abs(x)));
	return select(1.0 - s, s, x >= 0.0);
}
${bindingsList.join("\n")}
${lutDecl}
var<workgroup> shX: array<${useF16 ? "vec4<f16>" : "vec4<f32>"}, ${WG_SIZE}>;
var<workgroup> shRed: array<f32, ${WG_SIZE}>;
fn reduce_pair_wg(v: f32, tid: u32, grp: u32) -> f32 {
	shRed[tid] = v;
	workgroupBarrier();
	let s = shRed[grp * 2u] + shRed[grp * 2u + 1u];
	workgroupBarrier();
	return s;
}
@compute @workgroup_size(${WG_SIZE}, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${extraParam}${useSg ? CPTC_SUBGROUP_PARAMS : ""}) {
	if (d.rows == 0u${direct ? "" : " || wg.y >= d.numTiles"}) { return; }
${laneSetup}
${lutInit}
	let grp = tid >> 1u;
	let kLane = tid & 1u;
	let outRow = wg.x * ${BN}u + grp;
	let validRow = outRow < d.rows;
	let rClamped = min(outRow, d.rows - 1u);
${tileOpen}
		if (cnt == 1u) {
${emitSlice(1)}
		} else {
${emitSlice(2)}
		}
	}
}`;
}

export function cptcSeqHM3GateUpWorkgroupsX(intermediateSize: number): number {
	assertPositiveSafeInt("intermediateSize", intermediateSize);
	return Math.ceil(intermediateSize / CPTC_SEQH_M3_BN);
}

export function cptcSeqHM3DownWorkgroupsX(hiddenSize: number): number {
	assertPositiveSafeInt("hiddenSize", hiddenSize);
	return Math.ceil(hiddenSize / CPTC_SEQH_M3_BN);
}

export function cptcSeqHM4GateUpWorkgroupsX(intermediateSize: number): number {
	assertPositiveSafeInt("intermediateSize", intermediateSize);
	return Math.ceil(intermediateSize / CPTC_SEQH_M4_BN);
}

export function cptcSeqHM4DownWorkgroupsX(hiddenSize: number): number {
	assertPositiveSafeInt("hiddenSize", hiddenSize);
	return Math.ceil(hiddenSize / CPTC_SEQH_M4_BN);
}

export interface CptcSeqHShXShaderOptions {
	decodeMode?: CptcDecodeMode;
	useF16?: boolean;
	direct?: boolean;
	useSubgroups?: boolean;
	/**
	 * Specialize for adapters reporting width 32. Each dispatch still checks that all
	 * eight subgroups are full before pairing lanes. Requires `useSubgroups: true`.
	 */
	fixedSubgroups32?: boolean;
	/**
	 * Caller guarantee that every dispatch has even `groupsPerRow` (`cols % 128 === 0`).
	 * Used only with `fixedSubgroups32: true` and `blockSize === 128` to allow branchless
	 * `subgroupShuffleXor(w0, 1u)` lookahead; defaults to `false` (fail-closed global lookahead).
	 */
	evenGroupsPerRow?: boolean;
	gateCap?: number;
	upCap?: number;
}

function emitCptcSeqHM34ShXShader(
	maxTileM: 3 | 4,
	isGateUp: boolean,
	codecInput: CptcCodecSpec,
	opts: CptcSeqHShXShaderOptions = {},
): string {
	const codec = snapshotCptcCodec(codecInput);
	const useF16 = opts.useF16 === true;
	const direct = opts.direct === true;
	const useSg = opts.useSubgroups === true;
	if (opts.fixedSubgroups32 !== undefined && typeof opts.fixedSubgroups32 !== "boolean") {
		throw new RangeError("fixedSubgroups32 must be a boolean");
	}
	const fixedSg32 = opts.fixedSubgroups32 === true;
	if (fixedSg32 && !useSg) {
		throw new RangeError("fixedSubgroups32 requires useSubgroups: true");
	}
	if (opts.evenGroupsPerRow !== undefined && typeof opts.evenGroupsPerRow !== "boolean") {
		throw new RangeError("evenGroupsPerRow must be a boolean");
	}
	const evenGprGuaranteed = opts.evenGroupsPerRow === true;
	const gCap = assertValidCap("gateCap", opts.gateCap);
	const uCap = assertValidCap("upCap", opts.upCap);
	const L = cptcLFromCoeffs(codec.a0, codec.a1);
	const mode: CptcDecodeMode = opts.decodeMode ?? (L <= 12 && lutFitsHalf(codec.lut127) ? "sh_lut4096" : "mul_f32");
	validateCptcDecodeMode(mode, L, codec);
	const usePairLut = mode === "pair_lut";
	const useShLutBuf = mode === "sh_lut4096_buf";
	const useShLut = mode === "sh_lut4096" || useShLutBuf;
	const hasLutBuf = usePairLut || useShLutBuf;
	const canShufWN = useSg && codec.blockSize === 128;
	const scShift = scaleShiftFor64(codec.scaleGroupSize);
	const A0 = ((codec.a0 << 16) >>> 0).toString();
	const A1 = ((codec.a1 << 16) >>> 0).toString();
	const WG_SIZE = CPTC_SEQH_M3_WG_SIZE;
	const BN = CPTC_SEQH_M3_BN;

	const decodeWord = (curV: string, nxtV: string, dotQuad: (q: number, wExpr: string) => string, qBase: number) =>
		useShLut
			? emitShLut4096DecodeWord(curV, nxtV, dotQuad, qBase, false, useF16)
			: usePairLut
				? emitPairLutDecodeWord(curV, nxtV, dotQuad, qBase, false)
				: emitMulWgDecodeWord(curV, nxtV, A0, A1, dotQuad, qBase, false);

	const emitLoop = (rowVar: string, accPfx: string, nTok: number, fastSgPath: boolean): string => {
		const ms = range(nTok);
		const gStep = nTok === 1 ? 8 : nTok === 2 ? 4 : 2;
		const mStride = gStep * 16;
		const initG = ms.map((m) => `\t\t\t\t\tvar g_${m} = 0.0;`).join("\n");
		const upd = ms.map((m) => `\t\t\t\t\t${accPfx}_${m} = fma(sc, g_${m}, ${accPfx}_${m});`).join("\n");
		const readShX = (idx: string) => (useF16 ? `vec4<f32>(shX[${idx}])` : `shX[${idx}]`);
		const storeShX = (src: string) => (useF16 ? `vec4<f16>(clamp(${src}, vec4<f32>(-65504.0), vec4<f32>(65504.0)))` : src);
		const dotQuad = (q: number, wExpr: string) => {
			const dots = ms.map((m) => `g_${m} += dot(wv, ${readShX(`${m * mStride}u + kOff + ${q}u`)});`).join(" ");
			return `{ let wv = ${wExpr}; ${dots} }`;
		};
		const loadX =
			nTok === 1
				? `\t\t\t\tif (tid < 128u && gg + (tid >> 4u) < d.groupsPerRow) {
\t\t\t\t\tshX[tid] = ${storeShX("X[shXBase[0] + gg * 16u + tid]")};
\t\t\t\t}`
				: nTok === 2
					? `\t\t\t\tif (tid < 128u) {
\t\t\t\t\tlet tm = tid >> 6u;
\t\t\t\t\tlet tk = tid & 63u;
\t\t\t\t\tif (gg + (tk >> 4u) < d.groupsPerRow) {
\t\t\t\t\t\tshX[tid] = ${storeShX("X[shXBase[tm] + gg * 16u + tk]")};
\t\t\t\t\t}
\t\t\t\t}`
					: nTok === 3
						? `\t\t\t\tif (tid < 96u) {
\t\t\t\t\tlet tm = tid >> 5u;
\t\t\t\t\tlet tk = tid & 31u;
\t\t\t\t\tif (gg + (tk >> 4u) < d.groupsPerRow) {
\t\t\t\t\t\tshX[tid] = ${storeShX("X[shXBase[tm] + gg * 16u + tk]")};
\t\t\t\t\t}
\t\t\t\t}`
						: `\t\t\t\tif (tid < 128u) {
\t\t\t\t\tlet tm = tid >> 5u;
\t\t\t\t\tlet tk = tid & 31u;
\t\t\t\t\tif (gg + (tk >> 4u) < d.groupsPerRow) {
\t\t\t\t\t\tshX[tid] = ${storeShX("X[shXBase[tm] + gg * 16u + tk]")};
\t\t\t\t\t}
\t\t\t\t}`;
		const wNDecl =
			fastSgPath && canShufWN && (!fixedSg32 || evenGprGuaranteed)
				? `\t\t\t\t\t\tlet wN = subgroupShuffleXor(w0, 1u);`
				: `\t\t\t\t\t\tlet wN = ${lookaheadNextVec4Expr(codec.blockSize, "flat64")};`;
		const subOpen =
			gStep === 2
				? `\t\t\t\t{\n\t\t\t\t\tlet g = gg + kLane;\n\t\t\t\t\tif (g < d.groupsPerRow) {\n\t\t\t\t\t\tlet kOff = kLane * 16u;`
				: `\t\t\t\tfor (var sub = 0u; sub < ${gStep}u; sub += 2u) {\n\t\t\t\t\tlet g = gg + sub + kLane;\n\t\t\t\t\tif (g < d.groupsPerRow) {\n\t\t\t\t\t\tlet kOff = (sub + kLane) * 16u;`;
		return `\t\t\tfor (var gg = 0u; gg < d.groupsPerRow; gg += ${gStep}u) {
${loadX}
\t\t\t\tworkgroupBarrier();
${subOpen}
\t\t\t\t\t\tlet flat64 = (${rowVar}) * d.groupsPerRow + g;
\t\t\t\t\t\tlet v = Packed[flat64];
\t\t\t\t\t\tlet w0 = v.x; let w1 = v.y; let w2 = v.z; let w3 = v.w;
${wNDecl}
\t\t\t\t\t\tlet scFlat = flat64 >> ${scShift}u;
\t\t\t\t\t\tlet scP = unpack2x16float(Sc[scFlat >> 1u]);
\t\t\t\t\t\tlet sc = select(scP.x, scP.y, (scFlat & 1u) != 0u);
${initG}
\t\t\t\t\t\t${decodeWord("w0", "w1", dotQuad, 0)}
\t\t\t\t\t\t${decodeWord("w1", "w2", dotQuad, 4)}
\t\t\t\t\t\t${decodeWord("w2", "w3", dotQuad, 8)}
\t\t\t\t\t\t${decodeWord("w3", "wN", dotQuad, 12)}
${upd}
\t\t\t\t\t}
\t\t\t\t}
\t\t\t\tworkgroupBarrier();
\t\t\t}`;
	};

	// Fused single-token (cnt == 1) gate + up loop sharing one shX fill and barrier pair per 8-group tile.
	// Keeps only 2 f32 accumulators (ag_0, au_0) so Apple Silicon stays below the register-spill threshold
	// while cutting cnt == 1 shX loads & barriers in half (exact 0-ULP accumulation order per row).
	const emitFusedGateUpLoop1 = (fastSgPath: boolean): string => {
		const readShX = (idx: string) => (useF16 ? `vec4<f32>(shX[${idx}])` : `shX[${idx}]`);
		const storeShX = (src: string) => (useF16 ? `vec4<f16>(clamp(${src}, vec4<f32>(-65504.0), vec4<f32>(65504.0)))` : src);
		const dotQuad = (q: number, wExpr: string) => `{ let wv = ${wExpr}; g_0 += dot(wv, ${readShX(`kOff + ${q}u`)}); }`;
		const wNDecl =
			fastSgPath && canShufWN && (!fixedSg32 || evenGprGuaranteed)
				? `\t\t\t\t\t\t\tlet wN = subgroupShuffleXor(w0, 1u);`
				: `\t\t\t\t\t\t\tlet wN = ${lookaheadNextVec4Expr(codec.blockSize, "flat64")};`;
		const oneRow = (rowExpr: string, accVar: string) => `\t\t\t\t\t\t{
\t\t\t\t\t\t\tlet flat64 = (${rowExpr}) * d.groupsPerRow + g;
\t\t\t\t\t\t\tlet v = Packed[flat64];
\t\t\t\t\t\t\tlet w0 = v.x; let w1 = v.y; let w2 = v.z; let w3 = v.w;
${wNDecl}
\t\t\t\t\t\t\tlet scFlat = flat64 >> ${scShift}u;
\t\t\t\t\t\t\tlet scP = unpack2x16float(Sc[scFlat >> 1u]);
\t\t\t\t\t\t\tlet sc = select(scP.x, scP.y, (scFlat & 1u) != 0u);
\t\t\t\t\t\t\tvar g_0 = 0.0;
\t\t\t\t\t\t\t${decodeWord("w0", "w1", dotQuad, 0)}
\t\t\t\t\t\t\t${decodeWord("w1", "w2", dotQuad, 4)}
\t\t\t\t\t\t\t${decodeWord("w2", "w3", dotQuad, 8)}
\t\t\t\t\t\t\t${decodeWord("w3", "wN", dotQuad, 12)}
\t\t\t\t\t\t\t${accVar} = fma(sc, g_0, ${accVar});
\t\t\t\t\t\t}`;
		return `\t\t\tfor (var gg = 0u; gg < d.groupsPerRow; gg += 8u) {
\t\t\t\tif (tid < 128u && gg + (tid >> 4u) < d.groupsPerRow) {
\t\t\t\t\tshX[tid] = ${storeShX("X[shXBase[0] + gg * 16u + tid]")};
\t\t\t\t}
\t\t\t\tworkgroupBarrier();
\t\t\t\tfor (var sub = 0u; sub < 8u; sub += 2u) {
\t\t\t\t\tlet g = gg + sub + kLane;
\t\t\t\t\tif (g < d.groupsPerRow) {
\t\t\t\t\t\tlet kOff = (sub + kLane) * 16u;
${oneRow("rowG", "ag_0")}
${oneRow("rowG + 1u", "au_0")}
\t\t\t\t\t}
\t\t\t\t}
\t\t\t\tworkgroupBarrier();
\t\t\t}`;
	};

	const emitRedExpr = (accVar: string, fastSgPath: boolean) =>
		fastSgPath ? `${accVar} + subgroupShuffleXor(${accVar}, 1u)` : `reduce_pair_wg(${accVar}, kLane, grp)`;

	const emitRed = (accVar: string, outVar: string, fastSgPath: boolean) =>
		`\t\t\tlet ${outVar} = ${emitRedExpr(accVar, fastSgPath)};`;

	const emitSlice = (nTok: number, fastSgPath: boolean): string => {
		const ms = range(nTok);
		if (isGateUp) {
			if (nTok === 1) {
				const store0 = `\t\t\tif (kLane == 0u && validRow) {
\t\t\t\tlet pm = tile.p0[0];
\t\t\t\tlet pairIdx = (pm >> 8u) * d.topK + (pm & 0xffu);
\t\t\t\tMid[pairIdx * d.rows + outRow] = ${softcapExpr("sg_0", gCap)} * sigmoid_safe(sg_0) * ${softcapExpr("su_0", uCap)};
\t\t\t}`;
				return `\t\t\tlet rowG = expert * (d.rows << 1u) + (rClamped << 1u);\n\t\t\tvar ag_0 = 0.0;\n\t\t\tvar au_0 = 0.0;\n${emitFusedGateUpLoop1(fastSgPath)}\n${emitRed("ag_0", "sg_0", fastSgPath)}\n${emitRed("au_0", "su_0", fastSgPath)}\n${store0}`;
			}
			// Compact 2-pass loop sharing one decode body across gate (guP=0) and up (guP=1):
			// cuts gateUp shader body in half to prevent Metal I-cache/register spilling (0-ULP bit-exact).
			const initSaved = ms.map((m) => `\t\t\tvar sg_${m} = 0.0;`).join("\n");
			const initA = ms.map((m) => `\t\t\t\tvar a_${m} = 0.0;`).join("\n");
			const saveG = ms.map((m) => `\t\t\t\t\tsg_${m} = ${emitRedExpr(`a_${m}`, fastSgPath)};`).join("\n");
			const finishStores = ms
				.map(
					(m) => `\t\t\t\t\t{
\t\t\t\t\t\tlet su = ${emitRedExpr(`a_${m}`, fastSgPath)};
\t\t\t\t\t\tif (kLane == 0u && validRow) {
\t\t\t\t\t\t\tlet pm = tile.p0[${m}];
\t\t\t\t\t\t\tlet pairIdx = (pm >> 8u) * d.topK + (pm & 0xffu);
\t\t\t\t\t\t\tMid[pairIdx * d.rows + outRow] = ${softcapExpr(`sg_${m}`, gCap)} * sigmoid_safe(sg_${m}) * ${softcapExpr("su", uCap)};
\t\t\t\t\t\t}
\t\t\t\t\t}`,
				)
				.join("\n");
			return `\t\t\tlet rowG = expert * (d.rows << 1u) + (rClamped << 1u);
${initSaved}
\t\t\tfor (var guP = 0u; guP < 2u; guP++) {
${initA}
${emitLoop("rowG + guP", "a", nTok, fastSgPath)}
\t\t\t\tif (guP == 0u) {
${saveG}
\t\t\t\t} else {
${finishStores}
\t\t\t\t}
\t\t\t}`;
		}
		const initA = ms.map((m) => `\t\t\tvar ad_${m} = 0.0;`).join("\n");
		const redWrite = ms
			.map(
				(m) => `${emitRed(`ad_${m}`, `sd_${m}`, fastSgPath)}
\t\t\tif (kLane == 0u && validRow) {
\t\t\t\tlet pm = tile.p0[${m}];
\t\t\t\tlet pairIdx = (pm >> 8u) * d.topK + (pm & 0xffu);
\t\t\t\tPair[pairIdx * d.rows + outRow] = sd_${m} * RouteW[pairIdx];
\t\t\t}`,
			)
			.join("\n");
		return `\t\t\tlet rowD = expert * d.rows + rClamped;\n${initA}\n${emitLoop("rowD", "ad", nTok, fastSgPath)}\n${redWrite}`;
	};

	const emitDispatch = (fastSgPath: boolean) =>
		maxTileM === 4
			? `\t\tif (cnt == 1u) {
${emitSlice(1, fastSgPath)}
\t\t} else if (cnt == 2u) {
${emitSlice(2, fastSgPath)}
\t\t} else if (cnt == 3u) {
${emitSlice(3, fastSgPath)}
\t\t} else {
${emitSlice(4, fastSgPath)}
\t\t}`
			: `\t\tif (cnt == 1u) {
${emitSlice(1, fastSgPath)}
\t\t} else if (cnt == 2u) {
${emitSlice(2, fastSgPath)}
\t\t} else {
${emitSlice(3, fastSgPath)}
\t\t}`;

	const bindingsList = isGateUp
		? [
				`@group(0) @binding(0) var<storage, read> Packed: array<vec4<u32>>;`,
				`@group(0) @binding(1) var<storage, read> Sc: array<u32>;`,
				`@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;`,
				`@group(0) @binding(3) var<storage, read_write> Mid: array<f32>;`,
				`@group(0) @binding(4) var<uniform> d: Q25KStepDims;`,
				`@group(0) @binding(5) var<storage, read> Tiles: array<KStepExpertTile>;`,
				...(usePairLut ? [`@group(0) @binding(6) var<storage, read> PairLut: array<u32>;`] : useShLutBuf ? [emitShLut4096BufBinding(6, useF16)] : []),
				...(direct ? [`@group(0) @binding(${hasLutBuf ? 7 : 6}) var<storage, read> TileArgs: array<u32>;`] : []),
			]
		: [
				`@group(0) @binding(0) var<storage, read> Packed: array<vec4<u32>>;`,
				`@group(0) @binding(1) var<storage, read> Sc: array<u32>;`,
				`@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;`,
				`@group(0) @binding(3) var<storage, read_write> Pair: array<f32>;`,
				`@group(0) @binding(4) var<uniform> d: Q25KStepDims;`,
				`@group(0) @binding(5) var<storage, read> Tiles: array<KStepExpertTile>;`,
				`@group(0) @binding(6) var<storage, read> RouteW: array<f32>;`,
				...(usePairLut ? [`@group(0) @binding(7) var<storage, read> PairLut: array<u32>;`] : useShLutBuf ? [emitShLut4096BufBinding(7, useF16)] : []),
				...(direct ? [`@group(0) @binding(${hasLutBuf ? 8 : 7}) var<storage, read> TileArgs: array<u32>;`] : []),
			];

	const lutDecl = useShLut
		? emitShLut4096Decls(codec, useF16, useShLutBuf)
		: usePairLut
			? ""
			: `const CPTC_LUT_INIT: array<f32, 127> = array<f32, 127>(${codec.lut127.map(fmtF32).join(", ")});\nvar<workgroup> cptcLut: array<f32, 128>;`;
	const lutInit = useShLut
		? emitShLut4096Init(A0, A1, WG_SIZE, useF16, true, useShLutBuf, !fixedSg32)
		: usePairLut
			? ""
			: `\tif (tid < 127u) { cptcLut[tid] = CPTC_LUT_INIT[tid]; }\n\tworkgroupBarrier();`;

	const extraParam = direct ? ", @builtin(num_workgroups) nwg: vec3<u32>" : "";
	const shXBaseWrite = `\tif (tid < min(cnt, ${maxTileM}u)) {
\t\tlet pm = tile.p0[tid];
\t\tshXBase[tid] = ${isGateUp ? "(pm >> 8u) * d.xRowVec4" : "((pm >> 8u) * d.topK + (pm & 0xffu)) * d.xRowVec4"};
\t}`;

	const emitRowSetup = (fastSgPath: boolean) =>
		fastSgPath
			? `\t\tlet sgTid = sgId * ${fixedSg32 ? "32u" : "sgSize"} + sgLane;
\t\tlet grp = sgTid >> 1u;
\t\tlet kLane = sgTid & 1u;
\t\tlet outRow = wg.x * ${BN}u + grp;
\t\tlet validRow = outRow < d.rows;
\t\tlet rClamped = min(outRow, d.rows - 1u);`
			: `\t\tlet grp = tid >> 1u;
\t\tlet kLane = tid & 1u;
\t\tlet outRow = wg.x * ${BN}u + grp;
\t\tlet validRow = outRow < d.rows;
\t\tlet rClamped = min(outRow, d.rows - 1u);`;

	// A fixed subgroup width still permits partially filled subgroups. Use local IDs
	// for shared loads and the workgroup fallback unless the full tile is covered.
	const fastSgCond = fixedSg32
		? `sgSize == 32u && sgCount == ${WG_SIZE / 32}u`
		: canShufWN
			? `sgSize >= 2u && (sgSize & (sgSize - 1u)) == 0u && sgSize * sgCount == ${WG_SIZE}u && (d.groupsPerRow & 1u) == 0u`
			: `sgSize >= 2u && (sgSize & (sgSize - 1u)) == 0u && sgSize * sgCount == ${WG_SIZE}u`;

	const emitDirectBranch = (fastSgPath: boolean) => `${emitRowSetup(fastSgPath)}
\t\tfor (var tileIdx = wg.y; tileIdx < totalTiles; tileIdx += nwg.y) {
\t\t\tlet tile = Tiles[tileIdx];
\t\t\tlet expert = tile.expert;
\t\t\tlet cnt = tile.count;
\t\t\tif (cnt == 0u) { continue; }
${shXBaseWrite}
\t\t\tworkgroupBarrier();
${emitDispatch(fastSgPath)}
\t\t}`;

	const emitIndirectBranch = (fastSgPath: boolean) => `${emitRowSetup(fastSgPath)}
${emitDispatch(fastSgPath)}`;

	// For indirect (single tile per WG), populate shXBase before lutInit's workgroupBarrier() for zero extra barriers.
	const mainBody = direct
		? `${lutInit}
\tlet totalTiles = TileArgs[1];
${
	useSg
		? `\tlet fastSg = ${fastSgCond};
\tif (fastSg) {
${emitDirectBranch(true)}
\t} else {
${emitDirectBranch(false)}
\t}`
		: emitDirectBranch(false)
}`
		: `\tlet tile = Tiles[wg.y];
\tlet expert = tile.expert;
\tlet cnt = tile.count;
${shXBaseWrite}
${lutInit}${usePairLut ? "\n\tworkgroupBarrier();" : ""}
\tif (cnt == 0u) { return; }
${
	useSg
		? `\tlet fastSg = ${fastSgCond};
\tif (fastSg) {
${emitIndirectBranch(true)}
\t} else {
${emitIndirectBranch(false)}
\t}`
		: emitIndirectBranch(false)
}`;

	return /* wgsl */ `${useF16 ? "enable f16;\n" : ""}${useSg ? CPTC_SUBGROUP_DIRECTIVES : ""}struct Q25KStepDims {
	rows: u32,
	groupsPerRow: u32,
	scWordsPerRow: u32,
	topK: u32,
	xRowVec4: u32,
	numTiles: u32,
	_p0: u32,
	_p1: u32,
}
struct KStepExpertTile {
	expert: u32,
	count: u32,
	_pad0: u32,
	_pad1: u32,
	p0: vec4<u32>,
	p1: vec4<u32>,
}
fn sigmoid_safe(x: f32) -> f32 {
	let s = 1.0 / (1.0 + exp(-abs(x)));
	return select(1.0 - s, s, x >= 0.0);
}
${bindingsList.join("\n")}
${lutDecl}
var<workgroup> shX: array<${useF16 ? "vec4<f16>" : "vec4<f32>"}, 128>;
var<workgroup> shXBase: array<u32, 4>;
var<workgroup> shRed: array<f32, ${BN}>;
fn reduce_pair_wg(v: f32, kLane: u32, grp: u32) -> f32 {
	if (kLane == 1u) { shRed[grp] = v; }
	workgroupBarrier();
	let s = v + shRed[grp];
	workgroupBarrier();
	return s;
}
@compute @workgroup_size(${WG_SIZE}, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${extraParam}${useSg ? CPTC_SUBGROUP_PARAMS : ""}) {
	if (d.rows == 0u${direct ? "" : " || wg.y >= d.numTiles"}) { return; }
	let tid = lid.x;
${mainBody}
}`;
}

/**
 * Shared-X TILE_M=3, WG_SIZE=256 (`BN=128`) CPTC verify/small-T MoE shader supporting BOTH
 * `useF16 = true` (up to 9,744 B workgroup storage) and portable WebGPU 1.0 `useF16 = false`,
 * plus all four CPTC decode modes (`sh_lut4096_buf`, `sh_lut4096`, `pair_lut`, `mul_f32`).
 */
export function emitCptcSeqHM3ShXShader(
	isGateUp: boolean,
	codecInput: CptcCodecSpec,
	opts: CptcSeqHShXShaderOptions = {},
): string {
	return emitCptcSeqHM34ShXShader(3, isGateUp, codecInput, opts);
}

/**
 * Shared-X TILE_M=4, WG_SIZE=256 (`BN=128`) CPTC verify/small-T MoE shader for `T >= 4`
 * (`buildTilesM4`). Packs up to 4 tokens per expert tile in a single DRAM weight pass while
 * keeping `shX` at 128 vec4 with a 128-float fallback reduction
 * and using a compact 2-pass `gateUp` loop (0-ULP bit-exact vs `SeqHM3`/`SeqHM2`).
 */
export function emitCptcSeqHM4ShXShader(
	isGateUp: boolean,
	codecInput: CptcCodecSpec,
	opts: CptcSeqHShXShaderOptions = {},
): string {
	return emitCptcSeqHM34ShXShader(4, isGateUp, codecInput, opts);
}

export function createCptcKStepPipelines(device: GPUDevice, opts: CptcBatchedPipelineOptions): CptcKStepPipelines {
	const w13Codec = snapshotCptcCodec(opts.w13Codec);
	const w2Codec = snapshotCptcCodec(opts.w2Codec);
	const l13 = cptcLFromCoeffs(w13Codec.a0, w13Codec.a1);
	const l2 = cptcLFromCoeffs(w2Codec.a0, w2Codec.a1);
	const mode13: CptcDecodeMode = opts.decodeMode ?? (l13 <= 12 && lutFitsHalf(w13Codec.lut127) ? "sh_lut4096" : "mul_f32");
	const mode2: CptcDecodeMode = opts.decodeMode ?? (l2 <= 12 && lutFitsHalf(w2Codec.lut127) ? "sh_lut4096" : "mul_f32");
	validateCptcDecodeMode(mode13, l13, w13Codec);
	validateCptcDecodeMode(mode2, l2, w2Codec);
	const forceFb = opts.forceWorkgroupFallback === true;
	const useSg = resolveSubgroupSupport(device, 2, 128, forceFb);
	const useSgM3 = resolveSubgroupSupport(device, 2, CPTC_SEQH_M3_WG_SIZE, forceFb);
	const adapterInfo = (device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }).adapterInfo;
	const usesFixedSubgroups32 =
		!forceFb &&
		useSgM3 &&
		adapterInfo?.subgroupMinSize === 32 &&
		adapterInfo?.subgroupMaxSize === 32;
	const supportsF16 = opts.forceF32 !== true && device.features.has("shader-f16");
	const maxWgX = device.limits?.maxComputeWorkgroupSizeX ?? CPTC_SEQH_M3_WG_SIZE;
	const maxInvoc = device.limits?.maxComputeInvocationsPerWorkgroup ?? CPTC_SEQH_M3_WG_SIZE;
	const supportsSeqHM3 = maxWgX >= CPTC_SEQH_M3_WG_SIZE && maxInvoc >= CPTC_SEQH_M3_WG_SIZE;
	const supportsSeqHM4 = maxWgX >= CPTC_SEQH_M4_WG_SIZE && maxInvoc >= CPTC_SEQH_M4_WG_SIZE;
	const gateCap = assertValidCap("gateCap", opts.gateCap);
	const upCap = assertValidCap("upCap", opts.upCap);

	const mk = (label: string, code: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
		});

	const common13 = { decodeMode: mode13, useSubgroups: useSg, gateCap, upCap };
	const common2 = { decodeMode: mode2, useSubgroups: useSg, gateCap, upCap };
	const commonM3_13 = {
		decodeMode: mode13,
		useSubgroups: useSgM3,
		fixedSubgroups32: usesFixedSubgroups32,
		evenGroupsPerRow: opts.evenGroupsPerRowW13 === true,
		gateCap,
		upCap,
	};
	const commonM3_2 = {
		decodeMode: mode2,
		useSubgroups: useSgM3,
		fixedSubgroups32: usesFixedSubgroups32,
		evenGroupsPerRow: opts.evenGroupsPerRowW2 === true,
		gateCap,
		upCap,
	};

	const out: Record<string, unknown> = {
		supportsF16,
		supportsSeqHM3,
		supportsSeqHM4,
		usesSubgroups: useSg,
		usesSubgroupsM3: useSgM3,
		usesFixedSubgroups32,
		usesPairLutW13: mode13 === "pair_lut",
		usesPairLutW2: mode2 === "pair_lut",
		usesLut4096W13: mode13 === "sh_lut4096_buf",
		usesLut4096W2: mode2 === "sh_lut4096_buf",
	};
	const bindLazy = <T>(key: keyof CptcKStepPipelines, create: () => T) => {
		Object.defineProperty(out, key, {
			enumerable: true,
			configurable: true,
			get() {
				const value = create();
				Object.defineProperty(out, key, { value, enumerable: true, writable: false, configurable: false });
				return value;
			},
		});
	};
	bindLazy("gateUpSeqHM2F32ShX", () => mk("cptc_seqh_m2_f32_gu", emitCptcSeqHM2ShXShader(true, w13Codec, { ...common13, useF16: false, direct: false })));
	bindLazy("downSeqHM2F32ShX", () => mk("cptc_seqh_m2_f32_dn", emitCptcSeqHM2ShXShader(false, w2Codec, { ...common2, useF16: false, direct: false })));
	bindLazy("gateUpSeqHM2F32ShXDirect", () => mk("cptc_seqh_m2_f32_gu_dir", emitCptcSeqHM2ShXShader(true, w13Codec, { ...common13, useF16: false, direct: true })));
	bindLazy("downSeqHM2F32ShXDirect", () => mk("cptc_seqh_m2_f32_dn_dir", emitCptcSeqHM2ShXShader(false, w2Codec, { ...common2, useF16: false, direct: true })));
	bindLazy("gateUpSeqHM2F16ShX", () => (supportsF16 ? mk("cptc_seqh_m2_f16_gu", emitCptcSeqHM2ShXShader(true, w13Codec, { ...common13, useF16: true, direct: false })) : null));
	bindLazy("downSeqHM2F16ShX", () => (supportsF16 ? mk("cptc_seqh_m2_f16_dn", emitCptcSeqHM2ShXShader(false, w2Codec, { ...common2, useF16: true, direct: false })) : null));
	bindLazy("gateUpSeqHM2F16ShXDirect", () => (supportsF16 ? mk("cptc_seqh_m2_f16_gu_dir", emitCptcSeqHM2ShXShader(true, w13Codec, { ...common13, useF16: true, direct: true })) : null));
	bindLazy("downSeqHM2F16ShXDirect", () => (supportsF16 ? mk("cptc_seqh_m2_f16_dn_dir", emitCptcSeqHM2ShXShader(false, w2Codec, { ...common2, useF16: true, direct: true })) : null));
	bindLazy("gateUpSeqHM3F32ShX", () => (supportsSeqHM3 ? mk("cptc_seqh_m3_f32_gu", emitCptcSeqHM3ShXShader(true, w13Codec, { ...commonM3_13, useF16: false, direct: false })) : null));
	bindLazy("downSeqHM3F32ShX", () => (supportsSeqHM3 ? mk("cptc_seqh_m3_f32_dn", emitCptcSeqHM3ShXShader(false, w2Codec, { ...commonM3_2, useF16: false, direct: false })) : null));
	bindLazy("gateUpSeqHM3F32ShXDirect", () => (supportsSeqHM3 ? mk("cptc_seqh_m3_f32_gu_dir", emitCptcSeqHM3ShXShader(true, w13Codec, { ...commonM3_13, useF16: false, direct: true })) : null));
	bindLazy("downSeqHM3F32ShXDirect", () => (supportsSeqHM3 ? mk("cptc_seqh_m3_f32_dn_dir", emitCptcSeqHM3ShXShader(false, w2Codec, { ...commonM3_2, useF16: false, direct: true })) : null));
	bindLazy("gateUpSeqHM3F16ShX", () => (supportsSeqHM3 && supportsF16 ? mk("cptc_seqh_m3_f16_gu", emitCptcSeqHM3ShXShader(true, w13Codec, { ...commonM3_13, useF16: true, direct: false })) : null));
	bindLazy("downSeqHM3F16ShX", () => (supportsSeqHM3 && supportsF16 ? mk("cptc_seqh_m3_f16_dn", emitCptcSeqHM3ShXShader(false, w2Codec, { ...commonM3_2, useF16: true, direct: false })) : null));
	bindLazy("gateUpSeqHM3F16ShXDirect", () => (supportsSeqHM3 && supportsF16 ? mk("cptc_seqh_m3_f16_gu_dir", emitCptcSeqHM3ShXShader(true, w13Codec, { ...commonM3_13, useF16: true, direct: true })) : null));
	bindLazy("downSeqHM3F16ShXDirect", () => (supportsSeqHM3 && supportsF16 ? mk("cptc_seqh_m3_f16_dn_dir", emitCptcSeqHM3ShXShader(false, w2Codec, { ...commonM3_2, useF16: true, direct: true })) : null));
	bindLazy("gateUpSeqHM4F32ShX", () => (supportsSeqHM4 ? mk("cptc_seqh_m4_f32_gu", emitCptcSeqHM4ShXShader(true, w13Codec, { ...commonM3_13, useF16: false, direct: false })) : null));
	bindLazy("downSeqHM4F32ShX", () => (supportsSeqHM4 ? mk("cptc_seqh_m4_f32_dn", emitCptcSeqHM4ShXShader(false, w2Codec, { ...commonM3_2, useF16: false, direct: false })) : null));
	bindLazy("gateUpSeqHM4F32ShXDirect", () => (supportsSeqHM4 ? mk("cptc_seqh_m4_f32_gu_dir", emitCptcSeqHM4ShXShader(true, w13Codec, { ...commonM3_13, useF16: false, direct: true })) : null));
	bindLazy("downSeqHM4F32ShXDirect", () => (supportsSeqHM4 ? mk("cptc_seqh_m4_f32_dn_dir", emitCptcSeqHM4ShXShader(false, w2Codec, { ...commonM3_2, useF16: false, direct: true })) : null));
	bindLazy("gateUpSeqHM4F16ShX", () => (supportsSeqHM4 && supportsF16 ? mk("cptc_seqh_m4_f16_gu", emitCptcSeqHM4ShXShader(true, w13Codec, { ...commonM3_13, useF16: true, direct: false })) : null));
	bindLazy("downSeqHM4F16ShX", () => (supportsSeqHM4 && supportsF16 ? mk("cptc_seqh_m4_f16_dn", emitCptcSeqHM4ShXShader(false, w2Codec, { ...commonM3_2, useF16: true, direct: false })) : null));
	bindLazy("gateUpSeqHM4F16ShXDirect", () => (supportsSeqHM4 && supportsF16 ? mk("cptc_seqh_m4_f16_gu_dir", emitCptcSeqHM4ShXShader(true, w13Codec, { ...commonM3_13, useF16: true, direct: true })) : null));
	bindLazy("downSeqHM4F16ShXDirect", () => (supportsSeqHM4 && supportsF16 ? mk("cptc_seqh_m4_f16_dn_dir", emitCptcSeqHM4ShXShader(false, w2Codec, { ...commonM3_2, useF16: true, direct: true })) : null));
	return out as unknown as CptcKStepPipelines;
}

/**
 * Tiled F16 CPTC prefill MoE shader (`TILE_M = 8` or `16`), drop-in compatible with
 * `Q25PrefillTile`, `Q25KStepDims`, `buildTilesFastM8`/`buildTilesM16`, and `reduceTokens`.
 */
export function emitCptcPrefillTiledF16Shader(
	isGateUp: boolean,
	tileM: 8 | 16,
	codecInput: CptcCodecSpec,
	opts: { decodeMode?: CptcDecodeMode; gateCap?: number; upCap?: number } = {},
): string {
	const codec = snapshotCptcCodec(codecInput);
	if (tileM !== 8 && tileM !== 16) throw new RangeError(`tileM (${String(tileM)}) must be 8 or 16`);
	assertHalfLut(codec.lut127);
	const BM = 64;
	const BN = tileM;
	const WG_X = 16;
	const WG_Y = tileM === 8 ? 4 : 8;
	const nThreads = WG_X * WG_Y;
	const k4Steps = 16;
	const STR = k4Steps + 1;
	const mPerT = BN / WG_Y;
	const gCap = assertValidCap("gateCap", opts.gateCap);
	const uCap = assertValidCap("upCap", opts.upCap);
	const scShift = scaleShiftFor64(codec.scaleGroupSize);
	const L = cptcLFromCoeffs(codec.a0, codec.a1);
	const mode: CptcDecodeMode = opts.decodeMode ?? "mul_f32";
	validateCptcDecodeMode(mode, L, codec);
	const usePairLut = mode === "pair_lut";
	const useShLutBuf = mode === "sh_lut4096_buf";
	const useShLut = mode === "sh_lut4096" || useShLutBuf;
	const A0 = ((codec.a0 << 16) >>> 0).toString();
	const A1 = ((codec.a1 << 16) >>> 0).toString();

	const tileStruct =
		tileM === 8
			? `struct Q25PrefillTile { expert: u32, count: u32, _pad0: u32, _pad1: u32, p0: vec4<u32>, p1: vec4<u32>, }`
			: `struct Q25PrefillTile { expert: u32, count: u32, _pad0: u32, _pad1: u32, p: array<vec4<u32>, 4>, }`;

	const loadMeta =
		tileM === 8
			? `\tif (tid < cnt) {
		let p = select(tile.p1[tid & 3u], tile.p0[tid & 3u], tid < 4u);
		let tok = p >> 8u;
		let pair = tok * d.topK + (p & 0xffu);
		shPair[tid] = pair;
		shRow[tid] = ${isGateUp ? "tok * d.xRowVec4" : "pair * d.xRowVec4"};
		${isGateUp ? "" : "shWt[tid] = RouteWeights[pair];"}
	}`
			: `\tif (tid < cnt) {
		let p = tile.p[tid >> 2u][tid & 3u];
		let tok = p >> 8u;
		let pair = tok * d.topK + (p & 0xffu);
		shPair[tid] = pair;
		shRow[tid] = ${isGateUp ? "tok * d.xRowVec4" : "pair * d.xRowVec4"};
		${isGateUp ? "" : "shWt[tid] = RouteWeights[pair];"}
	}`;

	const xIters = (BN * k4Steps) / nThreads;
	const loadX = range(xIters)
		.map(
			(it) => `\t\t{
			let idx = tid + ${it * nThreads}u;
			let xm = idx >> 4u;
			let c4 = idx & 15u;
			var v = vec4<f32>(0.0);
			if (xm < cnt) { v = X[shRow[xm] + xOff + c4]; }
			smX[xm * ${STR}u + c4] = vec4<f16>(clamp(v, vec4<f32>(-65504.0), vec4<f32>(65504.0)));
		}`,
		)
		.join("\n");

	const storeSmW = (q: number, expr: string) => `smW[dw + ${q}u] = ${expr};`;
	const decW = (curV: string, nxtV: string, qBase: number) =>
		useShLut
			? emitShLut4096DecodeWord(curV, nxtV, storeSmW, qBase, true, true)
			: usePairLut
				? emitPairLutDecodeWord(curV, nxtV, storeSmW, qBase, true)
				: emitMulWgDecodeWord(curV, nxtV, A0, A1, storeSmW, qBase, true);

	const loadW =
		tileM === 8
			? `\t\t{
			let rawRow = rawRowBlock + tid;
			let dw = tid * ${STR}u;
			if (rawRow < rawRows) {
				let flat64 = (expert * rawRows + rawRow) * d.groupsPerRow + gi;
				let pBase = flat64 * 4u;
				let w0 = Packed[pBase]; let w1 = Packed[pBase + 1u]; let w2 = Packed[pBase + 2u]; let w3 = Packed[pBase + 3u];
				let wN = ${lookaheadNextExpr(codec.blockSize, "flat64", "pBase")};
				let scFlat = flat64 >> ${scShift}u;
				let scP = unpack2x16float(Sc[scFlat >> 1u]);
				smW[dw + 16u] = vec4<f16>(f16(select(scP.x, scP.y, (scFlat & 1u) != 0u)), 0.0h, 0.0h, 0.0h);
				${decW("w0", "w1", 0)}
				${decW("w1", "w2", 4)}
				${decW("w2", "w3", 8)}
				${decW("w3", "wN", 12)}
			} else {
				for (var k4 = 0u; k4 <= 16u; k4++) { smW[dw + k4] = vec4<f16>(0.0h); }
			}
		}`
			: `\t\t{
			let wRow = tid & 63u;
			let wHalf = tid >> 6u;
			let rawRow = rawRowBlock + wRow;
			let dw = wRow * ${STR}u;
			if (rawRow < rawRows) {
				let flat64 = (expert * rawRows + rawRow) * d.groupsPerRow + gi;
				let pBase = flat64 * 4u;
				if (wHalf == 0u) {
					let w0 = Packed[pBase]; let w1 = Packed[pBase + 1u]; let w2 = Packed[pBase + 2u];
					let scFlat = flat64 >> ${scShift}u;
					let scP = unpack2x16float(Sc[scFlat >> 1u]);
					smW[dw + 16u] = vec4<f16>(f16(select(scP.x, scP.y, (scFlat & 1u) != 0u)), 0.0h, 0.0h, 0.0h);
					${decW("w0", "w1", 0)}
					${decW("w1", "w2", 4)}
				} else {
					let w2 = Packed[pBase + 2u]; let w3 = Packed[pBase + 3u];
					let wN = ${lookaheadNextExpr(codec.blockSize, "flat64", "pBase")};
					${decW("w2", "w3", 8)}
					${decW("w3", "wN", 12)}
				}
			} else if (wHalf == 0u) {
				for (var k4 = 0u; k4 < 8u; k4++) { smW[dw + k4] = vec4<f16>(0.0h); }
				smW[dw + 16u] = vec4<f16>(0.0h);
			} else {
				for (var k4 = 8u; k4 < 16u; k4++) { smW[dw + k4] = vec4<f16>(0.0h); }
			}
		}`;

	const bindingsList = isGateUp
		? [
				`@group(0) @binding(0) var<storage, read> Packed: array<u32>;`,
				`@group(0) @binding(1) var<storage, read> Sc: array<u32>;`,
				`@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;`,
				`@group(0) @binding(3) var<storage, read_write> Act: array<f32>;`,
				`@group(0) @binding(4) var<uniform> d: Q25KStepDims;`,
				`@group(0) @binding(5) var<storage, read> Tiles: array<Q25PrefillTile>;`,
				...(usePairLut ? [`@group(0) @binding(6) var<storage, read> PairLut: array<u32>;`] : useShLutBuf ? [emitShLut4096BufBinding(6, true)] : []),
			]
		: [
				`@group(0) @binding(0) var<storage, read> Packed: array<u32>;`,
				`@group(0) @binding(1) var<storage, read> Sc: array<u32>;`,
				`@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;`,
				`@group(0) @binding(3) var<storage, read_write> PairOut: array<f32>;`,
				`@group(0) @binding(4) var<uniform> d: Q25KStepDims;`,
				`@group(0) @binding(5) var<storage, read> Tiles: array<Q25PrefillTile>;`,
				`@group(0) @binding(6) var<storage, read> RouteWeights: array<f32>;`,
				...(usePairLut ? [`@group(0) @binding(7) var<storage, read> PairLut: array<u32>;`] : useShLutBuf ? [emitShLut4096BufBinding(7, true)] : []),
			];

	const lutDecl = useShLut
		? emitShLut4096Decls(codec, true, useShLutBuf)
		: usePairLut
			? ""
			: `const CPTC_LUT_INIT: array<f32, 127> = array<f32, 127>(${codec.lut127.map(fmtF32).join(", ")});\nvar<workgroup> cptcLut: array<f32, 128>;`;
	const lutInit = useShLut
		? emitShLut4096Init(A0, A1, nThreads, true, false, useShLutBuf, false)
		: usePairLut
			? ""
			: `\tfor (var li = tid; li < 127u; li += ${nThreads}u) { cptcLut[li] = CPTC_LUT_INIT[li]; }`;

	const outSetup = isGateUp ? `\tlet oc0 = (rawRowBlock + rBase) >> 1u;\n\tlet oc1 = oc0 + 1u;` : `\tlet outBase = rawRowBlock + rBase;`;
	const storeLines = range(mPerT)
		.map((m) =>
			isGateUp
				? `\tif (mBase + ${m}u < cnt) {
		let pair = shPair[mBase + ${m}u];
		let s = a_${m};
		if (oc0 < d.rows) { Act[pair * d.rows + oc0] = ${softcapExpr("s.x", gCap)} * sigmoid_safe(s.x) * ${softcapExpr("s.y", uCap)}; }
		if (oc1 < d.rows) { Act[pair * d.rows + oc1] = ${softcapExpr("s.z", gCap)} * sigmoid_safe(s.z) * ${softcapExpr("s.w", uCap)}; }
	}`
				: `\tif (mBase + ${m}u < cnt) {
		let dst = shPair[mBase + ${m}u] * d.rows + outBase;
		let s = a_${m} * shWt[mBase + ${m}u];
		if (outBase < d.rows) { PairOut[dst] = s.x; }
		if (outBase + 1u < d.rows) { PairOut[dst + 1u] = s.y; }
		if (outBase + 2u < d.rows) { PairOut[dst + 2u] = s.z; }
		if (outBase + 3u < d.rows) { PairOut[dst + 3u] = s.w; }
	}`,
		)
		.join("\n");

	return /* wgsl */ `enable f16;
struct Q25KStepDims {
	rows: u32,
	groupsPerRow: u32,
	scWordsPerRow: u32,
	topK: u32,
	xRowVec4: u32,
	numTiles: u32,
	_p0: u32,
	_p1: u32,
}
${tileStruct}
fn sigmoid_safe(x: f32) -> f32 {
	let s = 1.0 / (1.0 + exp(-abs(x)));
	return select(1.0 - s, s, x >= 0.0);
}
${bindingsList.join("\n")}
${lutDecl}
var<workgroup> smW: array<vec4<f16>, ${BM * STR}>;
var<workgroup> smX: array<vec4<f16>, ${BN * STR}>;
var<workgroup> shRow: array<u32, ${BN}>;
var<workgroup> shPair: array<u32, ${BN}>;
${isGateUp ? "" : `var<workgroup> shWt: array<f32, ${BN}>;`}

@compute @workgroup_size(${WG_X}, ${WG_Y}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let tx = lid.x;
	let ty = lid.y;
	let tid = ty * ${WG_X}u + tx;
	let tile = Tiles[wg.y];
	let expert = tile.expert;
	let cnt = min(tile.count, ${BN}u);
	if (cnt == 0u) { return; }
${lutInit}
${loadMeta}
	workgroupBarrier();

	let rawRows = ${isGateUp ? "d.rows << 1u" : "d.rows"};
	let rawRowBlock = wg.x * ${BM}u;
	let rBase = tx * 4u;
	let mBase = ty * ${mPerT}u;
	var a_0 = vec4<f32>(0.0);
	var a_1 = vec4<f32>(0.0);

	for (var gi = 0u; gi < d.groupsPerRow; gi++) {
		let xOff = gi * 16u;
${loadX}
${loadW}
		workgroupBarrier();
		if (mBase < cnt) {
			let sc4 = vec4<f32>(
				f32(smW[(rBase + 0u) * ${STR}u + 16u].x),
				f32(smW[(rBase + 1u) * ${STR}u + 16u].x),
				f32(smW[(rBase + 2u) * ${STR}u + 16u].x),
				f32(smW[(rBase + 3u) * ${STR}u + 16u].x),
			);
			var g_0 = vec4<f32>(0.0);
			var g_1 = vec4<f32>(0.0);
			let hasM1 = mBase + 1u < cnt;
			for (var k4 = 0u; k4 < 16u; k4++) {
				let w0 = vec4<f32>(smW[(rBase + 0u) * ${STR}u + k4]);
				let w1 = vec4<f32>(smW[(rBase + 1u) * ${STR}u + k4]);
				let w2 = vec4<f32>(smW[(rBase + 2u) * ${STR}u + k4]);
				let w3 = vec4<f32>(smW[(rBase + 3u) * ${STR}u + k4]);
				let x0 = vec4<f32>(smX[mBase * ${STR}u + k4]);
				g_0 += vec4<f32>(dot(w0, x0), dot(w1, x0), dot(w2, x0), dot(w3, x0));
				if (hasM1) {
					let x1 = vec4<f32>(smX[(mBase + 1u) * ${STR}u + k4]);
					g_1 += vec4<f32>(dot(w0, x1), dot(w1, x1), dot(w2, x1), dot(w3, x1));
				}
			}
			a_0 = fma(g_0, sc4, a_0);
			if (hasM1) { a_1 = fma(g_1, sc4, a_1); }
		}
		workgroupBarrier();
	}
${outSetup}
${storeLines}
}`;
}

export function createCptcPrefillF16Pipelines(
	device: GPUDevice,
	opts: Pick<CptcBatchedPipelineOptions, "w13Codec" | "w2Codec" | "decodeMode" | "gateCap" | "upCap">,
): CptcPrefillF16Pipelines {
	if (!device.features.has("shader-f16")) {
		throw new Error("createCptcPrefillF16Pipelines requires WebGPU feature shader-f16");
	}
	const w13Codec = snapshotCptcCodec(opts.w13Codec);
	const w2Codec = snapshotCptcCodec(opts.w2Codec);
	const l13 = cptcLFromCoeffs(w13Codec.a0, w13Codec.a1);
	const l2 = cptcLFromCoeffs(w2Codec.a0, w2Codec.a1);
	const mode13: CptcDecodeMode = opts.decodeMode ?? "mul_f32";
	const mode2: CptcDecodeMode = opts.decodeMode ?? "mul_f32";
	validateCptcDecodeMode(mode13, l13, w13Codec);
	validateCptcDecodeMode(mode2, l2, w2Codec);
	if (mode13 === "sh_lut4096" || mode2 === "sh_lut4096" || mode13 === "sh_lut4096_buf" || mode2 === "sh_lut4096_buf") {
		const maxSmem = device.limits?.maxComputeWorkgroupStorageSize ?? 16384;
		if (maxSmem < 19264) {
			throw new RangeError(`PrefillF16 ${mode13 === "sh_lut4096_buf" || mode2 === "sh_lut4096_buf" ? "sh_lut4096_buf" : "sh_lut4096"} requires maxComputeWorkgroupStorageSize >= 19264 (got ${maxSmem})`);
		}
	}
	const gateCap = assertValidCap("gateCap", opts.gateCap);
	const upCap = assertValidCap("upCap", opts.upCap);
	const mk = (label: string, code: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
		});
	return {
		usesPairLutW13: mode13 === "pair_lut",
		usesPairLutW2: mode2 === "pair_lut",
		usesLut4096W13: mode13 === "sh_lut4096_buf",
		usesLut4096W2: mode2 === "sh_lut4096_buf",
		gateUpM8: mk("cptc_prefill_f16_m8_gu", emitCptcPrefillTiledF16Shader(true, 8, w13Codec, { decodeMode: mode13, gateCap, upCap })),
		downM8: mk("cptc_prefill_f16_m8_dn", emitCptcPrefillTiledF16Shader(false, 8, w2Codec, { decodeMode: mode2, gateCap, upCap })),
		gateUpM16: mk("cptc_prefill_f16_m16_gu", emitCptcPrefillTiledF16Shader(true, 16, w13Codec, { decodeMode: mode13, gateCap, upCap })),
		downM16: mk("cptc_prefill_f16_m16_dn", emitCptcPrefillTiledF16Shader(false, 16, w2Codec, { decodeMode: mode2, gateCap, upCap })),
	};
}
