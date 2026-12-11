// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/quant/inkling-dense-q3.ts
//
// Track B (2b.6, purely additive in inference/quant/ — zero edits to inkling-real-engine.ts,
// inkling-spec-engine.ts, or inkling-dense-quant.ts):
//
// Clock-invariant byte-cut kernels & quality/memory analysis for Inkling 2 Mini dense attention
// projections (48 visits: fusedQKV 8600x2304 + wo_ud 2304x3072) and LM head (201,024x2304):
//   - Q3A_G64 (asymmetric 3-bit, 3.50 bpw, -22.2% vs Q4_G64 4.50 bpw):
//       lo2 (2.00 bpw) + hi1 (1.00 bpw) + f16(span, lo) per 64 weights (0.50 bpw).
//   - Q3S_G64 (MSE-clipped symmetric 3-bit, 3.25 bpw, -27.8% vs Q4_G64 4.50 bpw):
//       lo2 (2.00 bpw) + hi1 (1.00 bpw) + packed pair of f16 scales per 128 weights (0.25 bpw).
//
// Drop-in compatible with `inkling-dense-quant.ts`:
//   - Same `MatvecParams` (rows, cols, rowOffset, outOffset, softcap, xSplit0, xSplit1, xSlots)
//   - Same `epilogue: "none" | "add" | "softcap"` & `INKLING_FUSED_QKV_SLICES`
//   - Same 2D (wg.y, wg.z) quantizer dispatch grid supporting 201,024-row LM head
//   - <= 5 storage buffers per stage, coalesced 32-weight `lo2 + hi1` `unpack4x8unorm` inner loop,
//     subgroup + portable uniform-barrier workgroup fallback.

import { bf16BitsToFloat, type Bf16Epilogue } from "../webgpu/bf16-dense.ts";
import {
	DENSE_QUANT_GROUP,
	DENSE_QUANT_QUANT_TILE_Y,
	DENSE_QUANT_SUBGROUPS,
	denseQuantMatvecParams,
	denseQuantMatvecWorkgroups,
	denseQuantRowsPerWorkgroup,
	denseQuantizeDispatch,
	denseQuantizeParams,
	dequantizeQ4G64Cpu,
	quantizeBf16ToQ4G64Cpu,
	type DenseQuantInputSplit,
	type DenseQuantRowsPerSubgroup,
} from "../webgpu/inkling-dense-quant.ts";
import { parseSafetensorsBuffer } from "../loader/safetensors.ts";
import {
	InklingRealCpuReference,
	buildSyntheticInklingCheckpoint,
	encodeSafetensors,
	type RawTensorInput,
} from "../runtime/inkling-real-reference.ts";
import { INKLING_PARITY_48_CONFIG, type InklingRealConfig } from "../runtime/inkling-real-types.ts";

export type Q3DenseFormat = "q3a" | "q3s";
export type DenseOrLmFormat = "bf16" | "q6" | "q4" | "q3a" | "q3s";

export const Q3_DENSE_GROUP = DENSE_QUANT_GROUP; // 64
export const Q3S_DENSE_PAIR_SIZE = 128; // 2 groups of 64 per packed f16x2 scale word
export const Q3_DENSE_DEFAULT_ROWS_PER_SG: DenseQuantRowsPerSubgroup = 2; // empirical Chrome 158 Metal-3 winner (Williams 4x4: 1.25x Q3S / 1.23x Q3A 48v dense, flat 1.00x LM head)
/** Empirically tuned MSE clip grids for Q3S_G64 (3.25 bpw) & Q3A_G64 (3.50 bpw, matches #1535 real fcd43a4). */
export const Q3S_DENSE_MSE_CLIPS = [1.0, 0.9, 0.82, 0.74] as const;
export const Q3A_DENSE_MSE_CLIPS = [1.0, 0.9, 0.8, 0.72] as const;

const _f32 = new Float32Array(1);
const _u32 = new Uint32Array(_f32.buffer);

export function f32ToF16BitsQ3(val: number): number {
	_f32[0] = val;
	const x = _u32[0]!;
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

export function f16BitsToF32Q3(bits: number): number {
	const sign = bits & 0x8000 ? -1 : 1;
	const exp = (bits >>> 10) & 0x1f;
	const mant = bits & 0x3ff;
	if (exp === 0) return sign * Math.pow(2, -14) * (mant / 1024);
	if (exp === 31) return mant ? NaN : sign * Infinity;
	return sign * Math.pow(2, exp - 15) * (1 + mant / 1024);
}

function u32Bound(value: number, name: string, min = 0): void {
	if (!Number.isSafeInteger(value) || value < min || value > 0xffffffff) {
		throw new RangeError(`${name} (${value}) exceeds u32 bounds`);
	}
}

export function validateQ3DenseShape(format: Q3DenseFormat, rows: number, cols: number): void {
	if (format !== "q3a" && format !== "q3s") {
		throw new RangeError(`Unknown Q3 dense format "${String(format)}"`);
	}
	u32Bound(rows, "rows", 1);
	const align = format === "q3s" ? Q3S_DENSE_PAIR_SIZE : Q3_DENSE_GROUP;
	u32Bound(cols, "cols", 1);
	if (rows * cols > 0x100000000) {
		throw new RangeError("Dense element indices exceed u32");
	}
	if (!Number.isInteger(cols) || cols < align || cols % align !== 0) {
		throw new RangeError(`${format.toUpperCase()} requires cols (${cols}) to be a positive multiple of ${align}`);
	}
}

export interface Q3DenseBufferSizes {
	readonly format: Q3DenseFormat;
	readonly groupsPerRow: number;
	readonly chunksPerRow: number;
	readonly lo2Bytes: number;
	readonly hi1Bytes: number;
	readonly metaBytes: number;
	readonly totalBytes: number;
	readonly bitsPerWeight: number;
}

export function q3DenseBufferSizes(format: Q3DenseFormat, rows: number, cols: number): Q3DenseBufferSizes {
	validateQ3DenseShape(format, rows, cols);
	const groupsPerRow = cols / Q3_DENSE_GROUP;
	const chunksPerRow = cols / 32;
	const lo2Bytes = (rows * cols) / 4; // 2 bits/weight
	const hi1Bytes = (rows * cols) / 8; // 1 bit/weight
	const metaBytes = format === "q3a" ? rows * groupsPerRow * 4 : rows * (groupsPerRow / 2) * 4;
	const totalBytes = lo2Bytes + hi1Bytes + metaBytes;
	return {
		format,
		groupsPerRow,
		chunksPerRow,
		lo2Bytes,
		hi1Bytes,
		metaBytes,
		totalBytes,
		bitsPerWeight: (totalBytes * 8) / (rows * cols),
	};
}

export function q3DenseQuantizeDispatch(format: Q3DenseFormat, rows: number, cols: number): [number, number, number] {
	validateQ3DenseShape(format, rows, cols);
	if (format === "q3a") return denseQuantizeDispatch(rows, cols);
	const pairsPerRow = cols / Q3S_DENSE_PAIR_SIZE;
	const wgY = Math.min(rows, DENSE_QUANT_QUANT_TILE_Y);
	const wgZ = Math.ceil(rows / DENSE_QUANT_QUANT_TILE_Y);
	if (pairsPerRow > 65535 || wgZ > 65535) {
		throw new RangeError("Q3S quantization dispatch exceeds WebGPU grid limits");
	}
	return [pairsPerRow, wgY, wgZ];
}

export function q3DenseQuantizeParams(
	format: Q3DenseFormat,
	rows: number,
	cols: number,
	srcRowOffset = 0,
	dstRowOffset = 0,
): ArrayBuffer {
	validateQ3DenseShape(format, rows, cols);
	return denseQuantizeParams(rows, cols, srcRowOffset, dstRowOffset);
}

export function q3DenseMatvecParams(
	format: Q3DenseFormat,
	rows: number,
	cols: number,
	opts: { rowOffset?: number; outOffset?: number; softcap?: number; inputSplit?: DenseQuantInputSplit } = {},
): ArrayBuffer {
	validateQ3DenseShape(format, rows, cols);
	return denseQuantMatvecParams(rows, cols, opts);
}

export function q3DenseMatvecWorkgroups(
	rows: number,
	rowsPerSubgroup: DenseQuantRowsPerSubgroup = Q3_DENSE_DEFAULT_ROWS_PER_SG,
): number {
	return denseQuantMatvecWorkgroups(rows, rowsPerSubgroup);
}

// -----------------------------------------------------------------------------
// 1. On-the-Fly GPU BF16 -> Q3A_G64 (3.50 bpw) & Q3S_G64 (3.25 bpw, MSE-clipped)
// -----------------------------------------------------------------------------

export const QUANTIZE_BF16_TO_Q3A_G64_WGSL = /* wgsl */ `
struct QuantParams { rows: u32, cols: u32, srcRowOffset: u32, dstRowOffset: u32 }
@group(0) @binding(0) var<uniform> p: QuantParams;
@group(0) @binding(1) var<storage, read> SrcBf16: array<u32>;
@group(0) @binding(2) var<storage, read_write> Q3Lo2: array<u32>;
@group(0) @binding(3) var<storage, read_write> Q3Hi1: array<u32>;
@group(0) @binding(4) var<storage, read_write> Q3Meta: array<u32>;
var<workgroup> sh_min: array<f32, 64>;
var<workgroup> sh_max: array<f32, 64>;
var<workgroup> sh_err: array<f32, 64>;
var<workgroup> sh_q: array<u32, 64>;
var<workgroup> sh_best_meta: u32;
var<workgroup> sh_best_err: f32;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
	let localRow = wg.z * ${DENSE_QUANT_QUANT_TILE_Y}u + wg.y;
	if (localRow >= p.rows) { return; }
	let g = wg.x;
	let groupsPerRow = p.cols >> 6u;
	let srcRow = p.srcRowOffset + localRow;
	let dstRow = p.dstRowOffset + localRow;
	let col = g * 64u + tid;
	let elemIdx = srcRow * p.cols + col;
	let pk = SrcBf16[elemIdx >> 1u];
	let v = select(bitcast<f32>(pk << 16u), bitcast<f32>(pk & 0xffff0000u), (elemIdx & 1u) != 0u);

	sh_min[tid] = v;
	sh_max[tid] = v;
	workgroupBarrier();
	for (var st = 32u; st > 0u; st >>= 1u) {
		if (tid < st) {
			sh_min[tid] = min(sh_min[tid], sh_min[tid + st]);
			sh_max[tid] = max(sh_max[tid], sh_max[tid + st]);
		}
		workgroupBarrier();
	}
	let rawLo = sh_min[0];
	let rawHi = sh_max[0];
	let mid = 0.5 * (rawLo + rawHi);
	let halfSpan = 0.5 * (rawHi - rawLo);
	if (tid == 0u) {
		sh_best_meta = pack2x16float(vec2<f32>(rawHi - rawLo, rawLo));
		sh_best_err = 1e30;
	}
	workgroupBarrier();

	let clips = array<f32, 4>(${Q3A_DENSE_MSE_CLIPS.map((c) => c.toFixed(4)).join(", ")});
	for (var ci = 0u; ci < 4u; ci++) {
		let hs = halfSpan * clips[ci];
		let cLo = mid - hs;
		let cSpan = 2.0 * hs;
		let packed = pack2x16float(vec2<f32>(cSpan, cLo));
		let sb = unpack2x16float(packed);
		let norm = clamp(select(0.0, (v - sb.y) / sb.x, sb.x > 0.0), 0.0, 1.0);
		let qf = floor(norm * 7.0 + 0.5);
		let deq = qf * (sb.x / 7.0) + sb.y;
		let diff = v - deq;
		sh_err[tid] = diff * diff;
		workgroupBarrier();
		for (var st = 32u; st > 0u; st >>= 1u) {
			if (tid < st) {
				sh_err[tid] += sh_err[tid + st];
			}
			workgroupBarrier();
		}
		if (tid == 0u) {
			if (sh_err[0] < sh_best_err) {
				sh_best_err = sh_err[0];
				sh_best_meta = packed;
			}
		}
		workgroupBarrier();
	}

	if (tid == 0u) {
		Q3Meta[dstRow * groupsPerRow + g] = sh_best_meta;
	}
	let sb = unpack2x16float(sh_best_meta);
	let norm = clamp(select(0.0, (v - sb.y) / sb.x, sb.x > 0.0), 0.0, 1.0);
	sh_q[tid] = u32(floor(norm * 7.0 + 0.5));
	workgroupBarrier();

	let grpIdx = dstRow * groupsPerRow + g;
	if (tid < 4u) {
		let base = tid * 16u;
		var loWord = 0u;
		for (var b = 0u; b < 4u; b++) {
			let q0 = sh_q[base + b] & 3u;
			let q4 = sh_q[base + b + 4u] & 3u;
			let q8 = sh_q[base + b + 8u] & 3u;
			let q12 = sh_q[base + b + 12u] & 3u;
			loWord |= (q0 | (q4 << 2u) | (q8 << 4u) | (q12 << 6u)) << (b * 8u);
		}
		Q3Lo2[grpIdx * 4u + tid] = loWord;
	}
	if (tid < 2u) {
		let base = tid * 32u;
		var hiWord = 0u;
		for (var b = 0u; b < 4u; b++) {
			var byteVal = 0u;
			for (var k = 0u; k < 8u; k++) {
				byteVal |= ((sh_q[base + k * 4u + b] >> 2u) & 1u) << k;
			}
			hiWord |= byteVal << (b * 8u);
		}
		Q3Hi1[grpIdx * 2u + tid] = hiWord;
	}
}`;

/**
 * BF16 -> Q3S_G64 (3.25 bpw exact): 128-thread workgroup processes 2 consecutive 64-weight groups
 * (one 128-weight pair) with 4-point MSE-optimal clipping and race-free packed f16x2 scale write.
 */
export const QUANTIZE_BF16_TO_Q3S_G64_WGSL = /* wgsl */ `
struct QuantParams { rows: u32, cols: u32, srcRowOffset: u32, dstRowOffset: u32 }
@group(0) @binding(0) var<uniform> p: QuantParams;
@group(0) @binding(1) var<storage, read> SrcBf16: array<u32>;
@group(0) @binding(2) var<storage, read_write> Q3Lo2: array<u32>;
@group(0) @binding(3) var<storage, read_write> Q3Hi1: array<u32>;
@group(0) @binding(4) var<storage, read_write> Q3Scales: array<u32>;

var<workgroup> sh_max: array<f32, 128>;
var<workgroup> sh_err: array<f32, 128>;
var<workgroup> sh_q: array<u32, 128>;
var<workgroup> sh_best_sc: array<f32, 2>;
var<workgroup> sh_best_err: array<f32, 2>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
	let localRow = wg.z * ${DENSE_QUANT_QUANT_TILE_Y}u + wg.y;
	if (localRow >= p.rows) { return; }
	let pairIdx = wg.x;
	let pairsPerRow = p.cols >> 7u;
	let groupsPerRow = p.cols >> 6u;
	let half = tid >> 6u;
	let lane = tid & 63u;
	let halfBase = half * 64u;
	let srcRow = p.srcRowOffset + localRow;
	let dstRow = p.dstRowOffset + localRow;
	let col = pairIdx * 128u + tid;
	let elemIdx = srcRow * p.cols + col;
	let pk = SrcBf16[elemIdx >> 1u];
	let v = select(bitcast<f32>(pk << 16u), bitcast<f32>(pk & 0xffff0000u), (elemIdx & 1u) != 0u);

	sh_max[tid] = abs(v);
	workgroupBarrier();
	for (var st = 32u; st > 0u; st >>= 1u) {
		if (lane < st) {
			sh_max[halfBase + lane] = max(sh_max[halfBase + lane], sh_max[halfBase + lane + st]);
		}
		workgroupBarrier();
	}
	let maxAbs = sh_max[halfBase];
	if (lane == 0u) {
		sh_best_sc[half] = 0.0;
		sh_best_err[half] = 1e30;
	}
	workgroupBarrier();

	let clips = array<f32, 4>(${Q3S_DENSE_MSE_CLIPS.map((c) => c.toFixed(4)).join(", ")});
	for (var ci = 0u; ci < 4u; ci++) {
		let rawSc = (maxAbs * clips[ci]) / 3.5;
		let sc = unpack2x16float(pack2x16float(vec2<f32>(rawSc, 0.0))).x;
		var qf = 3.0;
		var deq = 0.0;
		if (sc > 0.0) {
			qf = clamp(floor(v / sc + 4.0), 0.0, 7.0);
			deq = (qf - 3.5) * sc;
		}
		let diff = v - deq;
		sh_err[tid] = diff * diff;
		workgroupBarrier();
		for (var st = 32u; st > 0u; st >>= 1u) {
			if (lane < st) {
				sh_err[halfBase + lane] += sh_err[halfBase + lane + st];
			}
			workgroupBarrier();
		}
		if (lane == 0u) {
			let tot = sh_err[halfBase];
			if (tot < sh_best_err[half]) {
				sh_best_err[half] = tot;
				sh_best_sc[half] = sc;
			}
		}
		workgroupBarrier();
	}

	let bestSc = sh_best_sc[half];
	var qCode = 3u;
	if (bestSc > 0.0) {
		qCode = u32(clamp(floor(v / bestSc + 4.0), 0.0, 7.0));
	}
	sh_q[tid] = qCode;
	workgroupBarrier();

	let grp0 = dstRow * groupsPerRow + pairIdx * 2u;
	if (tid < 8u) {
		let h = tid >> 2u;
		let w = tid & 3u;
		let base = h * 64u + w * 16u;
		var loWord = 0u;
		for (var b = 0u; b < 4u; b++) {
			let q0 = sh_q[base + b] & 3u;
			let q4 = sh_q[base + b + 4u] & 3u;
			let q8 = sh_q[base + b + 8u] & 3u;
			let q12 = sh_q[base + b + 12u] & 3u;
			loWord |= (q0 | (q4 << 2u) | (q8 << 4u) | (q12 << 6u)) << (b * 8u);
		}
		Q3Lo2[(grp0 + h) * 4u + w] = loWord;
	}
	if (tid < 4u) {
		let h = tid >> 1u;
		let w = tid & 1u;
		let base = h * 64u + w * 32u;
		var hiWord = 0u;
		for (var b = 0u; b < 4u; b++) {
			var byteVal = 0u;
			for (var k = 0u; k < 8u; k++) {
				byteVal |= ((sh_q[base + k * 4u + b] >> 2u) & 1u) << k;
			}
			hiWord |= byteVal << (b * 8u);
		}
		Q3Hi1[(grp0 + h) * 2u + w] = hiWord;
	}
	if (tid == 0u) {
		Q3Scales[dstRow * pairsPerRow + pairIdx] = pack2x16float(vec2<f32>(sh_best_sc[0], sh_best_sc[1]));
	}
}`;

// -----------------------------------------------------------------------------
// 2. Coalesced 32-Weight Q3A_G64 & Q3S_G64 MatVec WGSL (subgroup + workgroup)
// -----------------------------------------------------------------------------

function validateEpilogue(epilogue: Bf16Epilogue): void {
	if (epilogue !== "none" && epilogue !== "add" && epilogue !== "softcap") {
		throw new RangeError(`Unknown epilogue "${String(epilogue)}"`);
	}
}

function makeEpilogueWrite(epilogue: Bf16Epilogue, rIdx: number, valExpr: string): string {
	validateEpilogue(epilogue);
	const outIdx = `p.outOffset + r${rIdx}`;
	if (epilogue === "add") {
		return `if (r${rIdx} < p.rows) { Y[${outIdx}] = Y[${outIdx}] + ${valExpr}; }`;
	}
	if (epilogue === "softcap") {
		return `if (r${rIdx} < p.rows) {
		let v = ${valExpr};
		Y[${outIdx}] = select(v, p.softcap * tanh(clamp(v / p.softcap, -20.0, 20.0)), p.softcap > 0.0);
	}`;
	}
	return `if (r${rIdx} < p.rows) { Y[${outIdx}] = ${valExpr}; }`;
}

function makeSubgroupOrWgReduce(
	epilogue: Bf16Epilogue,
	rowsPerSg: DenseQuantRowsPerSubgroup,
	useSubgroups: boolean,
): { wgDecl: string; reduceCode: string } {
	const idxs = rowsPerSg === 2 ? [0, 1] : [0, 1, 2, 3];
	const workgroup = {
		wgDecl: "var<workgroup> wgRed: array<f32, 128>;",
		reduceCode: `	let sb = sg * 32u;
${idxs
	.map(
		(i) => `	wgRed[sb + lane] = acc${i};
	workgroupBarrier();
	if (lane < 16u) { wgRed[sb + lane] += wgRed[sb + lane + 16u]; } workgroupBarrier();
	if (lane < 8u) { wgRed[sb + lane] += wgRed[sb + lane + 8u]; } workgroupBarrier();
	if (lane < 4u) { wgRed[sb + lane] += wgRed[sb + lane + 4u]; } workgroupBarrier();
	if (lane < 2u) { wgRed[sb + lane] += wgRed[sb + lane + 2u]; } workgroupBarrier();
	if (lane == 0u) { ${makeEpilogueWrite(epilogue, i, "wgRed[sb] + wgRed[sb + 1u]")} }
	workgroupBarrier();`,
	)
	.join("\n")}`,
	};
	if (!useSubgroups) return workgroup;
	const subgroup = idxs
		.map(
			(i) => `	let s${i} = subgroupAdd(acc${i});
	if (lane == 0u) { ${makeEpilogueWrite(epilogue, i, `s${i}`)} }`,
		)
		.join("\n");
	return {
		wgDecl: workgroup.wgDecl,
		reduceCode: `	if (fullSubgroups) {
${subgroup}
	} else {
${workgroup.reduceCode}
	}`,
	};
}

const Q3_DENSE_SG_HEADER = "enable subgroups;\nrequires subgroup_id;\ndiagnostic(off, subgroup_uniformity);\n";
function q3DenseMainEntry(useSubgroups: boolean): string {
	return useSubgroups
		? "fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(subgroup_id) sgId: u32, @builtin(subgroup_invocation_id) sgLane: u32, @builtin(subgroup_size) sgSize: u32, @builtin(num_subgroups) sgCount: u32) {\n\tlet fullSubgroups = sgSize == 32u && sgCount == 4u;\n\tlet sg = select(lid.y, sgId, fullSubgroups);\n\tlet lane = select(lid.x, sgLane, fullSubgroups);"
		: "fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {\n\tlet lane = lid.x;\n\tlet sg = lid.y;";
}

const Q3_DOT16_FN = /* wgsl */ `
fn q3Dot16(
	lo: u32,
	hiWord: u32,
	hiShift: u32,
	x0: vec4<f32>,
	x1: vec4<f32>,
	x2: vec4<f32>,
	x3: vec4<f32>,
) -> f32 {
	let h = hiWord >> hiShift;
	let b0 = (lo & 0x03030303u) | ((h << 2u) & 0x04040404u);
	let b1 = ((lo >> 2u) & 0x03030303u) | ((h << 1u) & 0x04040404u);
	let b2 = ((lo >> 4u) & 0x03030303u) | (h & 0x04040404u);
	let b3 = ((lo >> 6u) & 0x03030303u) | ((h >> 1u) & 0x04040404u);
	return dot(unpack4x8unorm(b0), x0)
		+ dot(unpack4x8unorm(b1), x1)
		+ dot(unpack4x8unorm(b2), x2)
		+ dot(unpack4x8unorm(b3), x3);
}`;

/** Q3A_G64 matvec (3.50 bpw asymmetric, 5 storage buffers, low-register 16-weight loop matching Q4_G64 occupancy). */
export function q3aMatvecWGSL(
	epilogue: Bf16Epilogue = "none",
	useSubgroups = true,
	rowsPerSg: DenseQuantRowsPerSubgroup = Q3_DENSE_DEFAULT_ROWS_PER_SG,
): string {
	denseQuantRowsPerWorkgroup(rowsPerSg);
	const sgHeader = useSubgroups ? Q3_DENSE_SG_HEADER : "";
	const mainEntry = q3DenseMainEntry(useSubgroups);
	const { wgDecl, reduceCode } = makeSubgroupOrWgReduce(epilogue, rowsPerSg, useSubgroups);
	const rowsPerWg = DENSE_QUANT_SUBGROUPS * rowsPerSg;
	const idxs = rowsPerSg === 2 ? [0, 1] : [0, 1, 2, 3];
	const rowDecls = idxs.map((i) => `	let r${i} = rowBase + ${i}u;`).join("\n");
	const wrDecls = idxs.map((i) => `	let wr${i} = p.rowOffset + min(r${i}, maxLocal);`).join("\n");
	const baseDecls = idxs
		.map(
			(i) =>
				`	let c${i} = wr${i} * chunksPerRow;\n	let h${i} = wr${i} * hiChunksPerRow;\n	let m${i} = wr${i} * groupsPerRow;`,
		)
		.join("\n");
	const accDecls = idxs.map((i) => `	var acc${i} = 0.0;`).join("\n");
	const loopBody = idxs
		.map(
			(i) => `		let sb${i} = unpack2x16float(Q3Meta[m${i} + grp]);
		acc${i} += (sb${i}.x * SCALE7) * q3Dot16(Q3Lo2[c${i} + idx], Q3Hi1[h${i} + hiIdx], hiShift, x0, x1, x2, x3) + sb${i}.y * xsum;`,
		)
		.join("\n");

	return /* wgsl */ `${sgHeader}const SCALE7: f32 = 36.42857142857143; // 255.0 / 7.0
struct MatvecParams {
	rows: u32, cols: u32, rowOffset: u32, outOffset: u32,
	softcap: f32, xSplit0: u32, xSplit1: u32, xSlots: u32,
}
@group(0) @binding(0) var<uniform> p: MatvecParams;
@group(0) @binding(1) var<storage, read> Q3Lo2: array<u32>;
@group(0) @binding(2) var<storage, read> Q3Hi1: array<u32>;
@group(0) @binding(3) var<storage, read> Q3Meta: array<u32>;
@group(0) @binding(4) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> Y: array<f32>;
${wgDecl}
${Q3_DOT16_FN}
@compute @workgroup_size(32, 4, 1)
${mainEntry}
	let hiShift = (lane & 1u) * 4u;
	let rowBase = wg.x * ${rowsPerWg}u + sg * ${rowsPerSg}u;
	let xRegion = select(select(2u, 1u, rowBase < p.xSplit1), 0u, rowBase < p.xSplit0);
	let xBase = ((p.xSlots >> (xRegion * 2u)) & 3u) * (p.cols >> 2u);
${rowDecls}
	let maxLocal = p.rows - 1u;
${wrDecls}
	let chunksPerRow = p.cols >> 4u;   // 16 weights per u32 Q3Lo2
	let hiChunksPerRow = p.cols >> 5u; // 32 weights per u32 Q3Hi1 (shared by adjacent lanes)
	let groupsPerRow = p.cols >> 6u;   // 64 weights per group
${baseDecls}
${accDecls}
	for (var idx = lane; idx < chunksPerRow; idx += 32u) {
		let xb = xBase + (idx << 2u);
		let x0 = X[xb];
		let x1 = X[xb + 1u];
		let x2 = X[xb + 2u];
		let x3 = X[xb + 3u];
		let xsum = dot((x0 + x1) + (x2 + x3), vec4<f32>(1.0));
		let hiIdx = idx >> 1u;
		let grp = idx >> 2u;
${loopBody}
	}
${reduceCode}
}`;
}

/** Q3S_G64 matvec (3.25 bpw MSE-clipped symmetric, 5 storage buffers, low-register 16-weight loop). */
export function q3sMatvecWGSL(
	epilogue: Bf16Epilogue = "none",
	useSubgroups = true,
	rowsPerSg: DenseQuantRowsPerSubgroup = Q3_DENSE_DEFAULT_ROWS_PER_SG,
): string {
	denseQuantRowsPerWorkgroup(rowsPerSg);
	const sgHeader = useSubgroups ? Q3_DENSE_SG_HEADER : "";
	const mainEntry = q3DenseMainEntry(useSubgroups);
	const { wgDecl, reduceCode } = makeSubgroupOrWgReduce(epilogue, rowsPerSg, useSubgroups);
	const rowsPerWg = DENSE_QUANT_SUBGROUPS * rowsPerSg;
	const idxs = rowsPerSg === 2 ? [0, 1] : [0, 1, 2, 3];
	const rowDecls = idxs.map((i) => `	let r${i} = rowBase + ${i}u;`).join("\n");
	const wrDecls = idxs.map((i) => `	let wr${i} = p.rowOffset + min(r${i}, maxLocal);`).join("\n");
	const baseDecls = idxs
		.map(
			(i) =>
				`	let c${i} = wr${i} * chunksPerRow;\n	let h${i} = wr${i} * hiChunksPerRow;\n	let m${i} = wr${i} * pairsPerRow;`,
		)
		.join("\n");
	const accDecls = idxs.map((i) => `	var acc${i} = 0.0;`).join("\n");
	const loopBody = idxs
		.map(
			(i) => `		let scPair${i} = unpack2x16float(Q3Scales[m${i} + pairIdx]);
		let sc${i} = select(scPair${i}.x, scPair${i}.y, isOddGrp);
		acc${i} += sc${i} * (255.0 * q3Dot16(Q3Lo2[c${i} + idx], Q3Hi1[h${i} + hiIdx], hiShift, x0, x1, x2, x3) - xsum35);`,
		)
		.join("\n");

	return /* wgsl */ `${sgHeader}struct MatvecParams {
	rows: u32, cols: u32, rowOffset: u32, outOffset: u32,
	softcap: f32, xSplit0: u32, xSplit1: u32, xSlots: u32,
}
@group(0) @binding(0) var<uniform> p: MatvecParams;
@group(0) @binding(1) var<storage, read> Q3Lo2: array<u32>;
@group(0) @binding(2) var<storage, read> Q3Hi1: array<u32>;
@group(0) @binding(3) var<storage, read> Q3Scales: array<u32>;
@group(0) @binding(4) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> Y: array<f32>;
${wgDecl}
${Q3_DOT16_FN}
@compute @workgroup_size(32, 4, 1)
${mainEntry}
	let hiShift = (lane & 1u) * 4u;
	let isOddGrp = ((lane >> 2u) & 1u) != 0u;
	let rowBase = wg.x * ${rowsPerWg}u + sg * ${rowsPerSg}u;
	let xRegion = select(select(2u, 1u, rowBase < p.xSplit1), 0u, rowBase < p.xSplit0);
	let xBase = ((p.xSlots >> (xRegion * 2u)) & 3u) * (p.cols >> 2u);
${rowDecls}
	let maxLocal = p.rows - 1u;
${wrDecls}
	let chunksPerRow = p.cols >> 4u;   // 16 weights per u32 Q3Lo2
	let hiChunksPerRow = p.cols >> 5u; // 32 weights per u32 Q3Hi1 (shared by adjacent lanes)
	let pairsPerRow = p.cols >> 7u;    // 128 weights (2 groups) per u32 f16x2 scale
${baseDecls}
${accDecls}
	for (var idx = lane; idx < chunksPerRow; idx += 32u) {
		let xb = xBase + (idx << 2u);
		let x0 = X[xb];
		let x1 = X[xb + 1u];
		let x2 = X[xb + 2u];
		let x3 = X[xb + 3u];
		let xsum35 = 3.5 * dot((x0 + x1) + (x2 + x3), vec4<f32>(1.0));
		let hiIdx = idx >> 1u;
		let pairIdx = idx >> 3u;
${loopBody}
	}
${reduceCode}
}`;
}

/**
 * K-row Q3A_G64 GEMM for prompt chunks: `tileTokens` tokens per workgroup share every decoded weight word, so a chunk
 * of T tokens reads the weights ceil(T / tileTokens) times instead of T times. Each output is bit-identical to
 * `q3aMatvecWGSL` run on that token alone: same lane mapping (32 lanes, 16 weights per lane step), same per-step
 * expression `(scale * 255/7) * dot16 + bias * xsum`, same left-to-right dot16 sum, same `subgroupAdd` reduction.
 * Inputs are token-major (`X[t * xTokenStrideVec4 + slot * cols / 4 + i]`, honouring the matvec's input split) and
 * outputs go to `Y[t * yTokenStride + outOffset + row]`. Subgroups and `subgroup_id` are required; partial groups use workgroup reduction.
 */
export function q3aKRowWGSL(tileTokens: number, epilogue: Bf16Epilogue = "none", rowsPerSg: DenseQuantRowsPerSubgroup = Q3_DENSE_DEFAULT_ROWS_PER_SG): string {
	if (!Number.isInteger(tileTokens) || tileTokens < 1 || tileTokens > 16) throw new RangeError("tileTokens must be an integer in 1..16");
	validateEpilogue(epilogue);
	denseQuantRowsPerWorkgroup(rowsPerSg);
	const mainEntry = q3DenseMainEntry(true);
	const rowsPerWg = DENSE_QUANT_SUBGROUPS * rowsPerSg;
	const rs = Array.from({ length: rowsPerSg }, (_, i) => i);
	const ts = Array.from({ length: tileTokens }, (_, i) => i);
	const write = (t: number, r: number, v: string) => {
		const idx = `(t0 + ${t}u) * p.yTokenStride + p.outOffset + r${r}`;
		if (epilogue === "add") return `Y[${idx}] = Y[${idx}] + ${v};`;
		if (epilogue === "softcap") return `let v = ${v}; Y[${idx}] = select(v, p.softcap * tanh(clamp(v / p.softcap, -20.0, 20.0)), p.softcap > 0.0);`;
		return `Y[${idx}] = ${v};`;
	};
	return /* wgsl */ `${Q3_DENSE_SG_HEADER}const SCALE7: f32 = 36.42857142857143; // 255.0 / 7.0
struct KRowParams {
	rows: u32, cols: u32, rowOffset: u32, outOffset: u32,
	softcap: f32, xSplit0: u32, xSplit1: u32, xSlots: u32,
	tokens: u32, xTokenStrideVec4: u32, yTokenStride: u32, _pad: u32,
}
@group(0) @binding(0) var<uniform> p: KRowParams;
@group(0) @binding(1) var<storage, read> Q3Lo2: array<u32>;
@group(0) @binding(2) var<storage, read> Q3Hi1: array<u32>;
@group(0) @binding(3) var<storage, read> Q3Meta: array<u32>;
@group(0) @binding(4) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> Y: array<f32>;
var<workgroup> wgRed: array<f32, 128>;
@compute @workgroup_size(32, 4, 1)
${mainEntry}
	let hiShift = (lane & 1u) * 4u;
	let rowBase = wg.x * ${rowsPerWg}u + sg * ${rowsPerSg}u;
	let t0 = wg.y * ${tileTokens}u;
	let xRegion = select(select(2u, 1u, rowBase < p.xSplit1), 0u, rowBase < p.xSplit0);
	let xBase = ((p.xSlots >> (xRegion * 2u)) & 3u) * (p.cols >> 2u);
	let lastTok = p.tokens - 1u;
${ts.map((t) => `	let xt${t} = min(t0 + ${t}u, lastTok) * p.xTokenStrideVec4 + xBase;`).join("\n")}
${rs.map((r) => `	let r${r} = rowBase + ${r}u;`).join("\n")}
	let maxLocal = p.rows - 1u;
${rs.map((r) => `	let wr${r} = p.rowOffset + min(r${r}, maxLocal);`).join("\n")}
	let chunksPerRow = p.cols >> 4u;
	let hiChunksPerRow = p.cols >> 5u;
	let groupsPerRow = p.cols >> 6u;
${rs.map((r) => `	let c${r} = wr${r} * chunksPerRow;\n	let h${r} = wr${r} * hiChunksPerRow;\n	let m${r} = wr${r} * groupsPerRow;`).join("\n")}
${ts.flatMap((t) => rs.map((r) => `	var acc${t}_${r} = 0.0;`)).join("\n")}
	for (var idx = lane; idx < chunksPerRow; idx += 32u) {
		let hiIdx = idx >> 1u;
		let grp = idx >> 2u;
${rs
	.map(
		(r) => `		let lo${r} = Q3Lo2[c${r} + idx];
		let hh${r} = Q3Hi1[h${r} + hiIdx] >> hiShift;
		let u${r}a = unpack4x8unorm((lo${r} & 0x03030303u) | ((hh${r} << 2u) & 0x04040404u));
		let u${r}b = unpack4x8unorm(((lo${r} >> 2u) & 0x03030303u) | ((hh${r} << 1u) & 0x04040404u));
		let u${r}c = unpack4x8unorm(((lo${r} >> 4u) & 0x03030303u) | (hh${r} & 0x04040404u));
		let u${r}d = unpack4x8unorm(((lo${r} >> 6u) & 0x03030303u) | ((hh${r} >> 1u) & 0x04040404u));
		let sb${r} = unpack2x16float(Q3Meta[m${r} + grp]);
		let sc${r} = sb${r}.x * SCALE7;`,
	)
	.join("\n")}
${ts
	.map(
		(t) => `		{
			let xb = xt${t} + (idx << 2u);
			let x0 = X[xb];
			let x1 = X[xb + 1u];
			let x2 = X[xb + 2u];
			let x3 = X[xb + 3u];
			let xsum = dot((x0 + x1) + (x2 + x3), vec4<f32>(1.0));
${rs.map((r) => `			acc${t}_${r} += sc${r} * (dot(u${r}a, x0) + dot(u${r}b, x1) + dot(u${r}c, x2) + dot(u${r}d, x3)) + sb${r}.y * xsum;`).join("\n")}
		}`,
	)
	.join("\n")}
	}
${ts
	.flatMap((t) =>
		rs.map(
			(r) => `	{
		var s = 0.0;
		if (fullSubgroups) {
			s = subgroupAdd(acc${t}_${r});
		} else {
			let sb = sg * 32u;
			wgRed[sb + lane] = acc${t}_${r};
			workgroupBarrier();
			if (lane < 16u) { wgRed[sb + lane] += wgRed[sb + lane + 16u]; } workgroupBarrier();
			if (lane < 8u) { wgRed[sb + lane] += wgRed[sb + lane + 8u]; } workgroupBarrier();
			if (lane < 4u) { wgRed[sb + lane] += wgRed[sb + lane + 4u]; } workgroupBarrier();
			if (lane < 2u) { wgRed[sb + lane] += wgRed[sb + lane + 2u]; } workgroupBarrier();
			s = wgRed[sb] + wgRed[sb + 1u];
			workgroupBarrier();
		}
		if (lane == 0u && r${r} < p.rows && t0 + ${t}u < p.tokens) { ${write(t, r, "s")} }
	}`,
		),
	)
	.join("\n")}
}`;
}

/** Uniform (48 bytes) for `q3aKRowWGSL`: the matvec fields plus token count and token strides. */
export function q3aKRowParams(
	rows: number,
	cols: number,
	tokens: number,
	opts: { xTokenStride: number; yTokenStride: number; rowOffset?: number; outOffset?: number; softcap?: number; inputSplit?: DenseQuantInputSplit },
): ArrayBuffer {
	validateQ3DenseShape("q3a", rows, cols);
	if (!Number.isSafeInteger(tokens) || tokens < 1 || tokens > 0xffffffff) throw new RangeError("tokens must be a positive u32");
	const head = denseQuantMatvecParams(rows, cols, opts);
	const inputFloats = (opts.inputSplit ? Math.max(...opts.inputSplit.slots) + 1 : 1) * cols;
	if (!Number.isSafeInteger(opts.xTokenStride) || opts.xTokenStride < inputFloats || opts.xTokenStride % 4 !== 0 ||
		opts.xTokenStride / 4 > 0xffffffff || (tokens - 1) * (opts.xTokenStride / 4) + inputFloats / 4 > 0x100000000) {
		throw new RangeError("xTokenStride must fit all input slots and keep the input span in u32 vec4 indices");
	}
	const outputFloats = (opts.outOffset ?? 0) + rows;
	if (!Number.isSafeInteger(opts.yTokenStride) || opts.yTokenStride < outputFloats || opts.yTokenStride > 0xffffffff ||
		(tokens - 1) * opts.yTokenStride + outputFloats > 0x100000000) {
		throw new RangeError("yTokenStride must fit all output rows and keep the output span in u32 indices");
	}
	const ab = new ArrayBuffer(48);
	new Uint8Array(ab).set(new Uint8Array(head), 0);
	new Uint32Array(ab, 32, 3).set([tokens, opts.xTokenStride / 4, opts.yTokenStride]);
	return ab;
}

/** Dispatch grid for `q3aKRowWGSL`: [row workgroups, token tiles]. */
export function q3aKRowWorkgroups(rows: number, tokens: number, tileTokens: number, rowsPerSg: DenseQuantRowsPerSubgroup = Q3_DENSE_DEFAULT_ROWS_PER_SG): [number, number] {
	if (!Number.isSafeInteger(tokens) || tokens < 1 || tokens > 0xffffffff) throw new RangeError("tokens must be a positive u32");
	if (!Number.isInteger(tileTokens) || tileTokens < 1 || tileTokens > 16) throw new RangeError("tileTokens must be an integer in 1..16");
	const x = q3DenseMatvecWorkgroups(rows, rowsPerSg);
	const y = Math.ceil(tokens / tileTokens);
	if (y > 65535) throw new RangeError("K-row dispatch exceeds WebGPU grid limits");
	return [x, y];
}

export interface InklingDenseQ3Pipelines {
	readonly reduce: "subgroup" | "workgroup";
	readonly rowsPerSubgroup: DenseQuantRowsPerSubgroup;
	readonly quantizeQ3A: GPUComputePipeline;
	readonly quantizeQ3S: GPUComputePipeline;
	readonly q3aMatvec: GPUComputePipeline;
	readonly q3aMatvecAdd: GPUComputePipeline;
	readonly q3aMatvecSoftcap: GPUComputePipeline;
	readonly q3sMatvec: GPUComputePipeline;
	readonly q3sMatvecAdd: GPUComputePipeline;
	readonly q3sMatvecSoftcap: GPUComputePipeline;
}

export function createInklingDenseQ3Pipelines(
	device: GPUDevice,
	opts: { forceWorkgroup?: boolean; rowsPerSubgroup?: DenseQuantRowsPerSubgroup; lazy?: boolean } = {},
): InklingDenseQ3Pipelines {
	const sgInfo = (
		device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }
	).adapterInfo;
	const useSubgroups =
		!opts.forceWorkgroup &&
		device.features.has("subgroups") &&
		(globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("subgroup_id") ?? false) &&
		sgInfo?.subgroupMinSize === 32 &&
		sgInfo?.subgroupMaxSize === 32;
	const rowsPerSg = opts.rowsPerSubgroup ?? Q3_DENSE_DEFAULT_ROWS_PER_SG;
	const make = (label: string, code: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
		});
	const out = {
		reduce: useSubgroups ? "subgroup" : "workgroup",
		rowsPerSubgroup: rowsPerSg,
	} as InklingDenseQ3Pipelines;
	const lazy = opts.lazy === true;
	const bind = (key: keyof InklingDenseQ3Pipelines, create: () => GPUComputePipeline) => {
		if (!lazy) {
			(out as unknown as Record<string, unknown>)[key] = create();
			return;
		}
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
	bind("quantizeQ3A", () => make("quantize_bf16_to_q3a_g64", QUANTIZE_BF16_TO_Q3A_G64_WGSL));
	bind("quantizeQ3S", () => make("quantize_bf16_to_q3s_g64", QUANTIZE_BF16_TO_Q3S_G64_WGSL));
	bind("q3aMatvec", () => make(`q3a_g64_matvec_r${rowsPerSg}`, q3aMatvecWGSL("none", useSubgroups, rowsPerSg)));
	bind("q3aMatvecAdd", () => make(`q3a_g64_matvec_add_r${rowsPerSg}`, q3aMatvecWGSL("add", useSubgroups, rowsPerSg)));
	bind("q3aMatvecSoftcap", () => make(`q3a_g64_matvec_softcap_r${rowsPerSg}`, q3aMatvecWGSL("softcap", useSubgroups, rowsPerSg)));
	bind("q3sMatvec", () => make(`q3s_g64_matvec_r${rowsPerSg}`, q3sMatvecWGSL("none", useSubgroups, rowsPerSg)));
	bind("q3sMatvecAdd", () => make(`q3s_g64_matvec_add_r${rowsPerSg}`, q3sMatvecWGSL("add", useSubgroups, rowsPerSg)));
	bind("q3sMatvecSoftcap", () => make(`q3s_g64_matvec_softcap_r${rowsPerSg}`, q3sMatvecWGSL("softcap", useSubgroups, rowsPerSg)));
	return out;
}

// -----------------------------------------------------------------------------
// 3. Exact Bit-Matching CPU References (Quantize + Dequantize + Row-Sliced MatVec)
// -----------------------------------------------------------------------------

export interface Q3ADenseCpuTensor {
	readonly format: "q3a";
	readonly rows: number;
	readonly cols: number;
	readonly lo2: Uint32Array; // [rows * (cols / 16)]
	readonly hi1: Uint32Array; // [rows * (cols / 32)]
	readonly meta: Uint32Array; // [rows * (cols / 64)]
}

export interface Q3SDenseCpuTensor {
	readonly format: "q3s";
	readonly rows: number;
	readonly cols: number;
	readonly lo2: Uint32Array; // [rows * (cols / 16)]
	readonly hi1: Uint32Array; // [rows * (cols / 32)]
	readonly scales: Uint32Array; // [rows * (cols / 128)] packed f16x2
}

function decodeBf16Element(srcU32: Uint32Array, elemIdx: number): number {
	const w = srcU32[elemIdx >>> 1]!;
	const bits = (elemIdx & 1) === 0 ? w & 0xffff : (w >>> 16) & 0xffff;
	return bf16BitsToFloat(bits);
}

function packQ3Group(codes: Uint32Array, codeOffset: number, lo2: Uint32Array, hi1: Uint32Array, grpIdx: number): void {
	for (let w = 0; w < 4; w++) {
		const b0 = codeOffset + w * 16;
		let loWord = 0;
		for (let b = 0; b < 4; b++) {
			const q0 = codes[b0 + b]! & 3;
			const q4 = codes[b0 + b + 4]! & 3;
			const q8 = codes[b0 + b + 8]! & 3;
			const q12 = codes[b0 + b + 12]! & 3;
			loWord |= (q0 | (q4 << 2) | (q8 << 4) | (q12 << 6)) << (b * 8);
		}
		lo2[grpIdx * 4 + w] = loWord >>> 0;
	}
	for (let w = 0; w < 2; w++) {
		const b0 = codeOffset + w * 32;
		let hiWord = 0;
		for (let b = 0; b < 4; b++) {
			let byteVal = 0;
			for (let k = 0; k < 8; k++) {
				byteVal |= ((codes[b0 + k * 4 + b]! >>> 2) & 1) << k;
			}
			hiWord |= byteVal << (b * 8);
		}
		hi1[grpIdx * 2 + w] = hiWord >>> 0;
	}
}

function unpackQ3Code(lo2: Uint32Array, hi1: Uint32Array, grpIdx: number, t64: number): number {
	const wLo = t64 >>> 4; // 0..3
	const inLo = t64 & 15;
	const byte = inLo & 3;
	const sub = inLo >>> 2; // 0..3
	const loWord = lo2[grpIdx * 4 + wLo]!;
	const loBits = (loWord >>> (byte * 8 + sub * 2)) & 3;

	const wHi = t64 >>> 5; // 0..1
	const inHi = t64 & 31;
	const kHi = inHi >>> 2; // 0..7
	const hiWord = hi1[grpIdx * 2 + wHi]!;
	const hiBit = (hiWord >>> (byte * 8 + kHi)) & 1;
	return loBits | (hiBit << 2);
}

export function quantizeBf16ToQ3AG64Cpu(
	srcBf16U32: Uint32Array,
	rows: number,
	cols: number,
	opts: { mseClip?: boolean } = {},
): Q3ADenseCpuTensor {
	validateQ3DenseShape("q3a", rows, cols);
	if (srcBf16U32.length < (rows * cols) / 2) {
		throw new RangeError("srcBf16U32 shorter than rows * cols / 2");
	}
	const clips = opts.mseClip === false ? ([1.0] as const) : Q3A_DENSE_MSE_CLIPS;
	const groupsPerRow = cols / Q3_DENSE_GROUP;
	const lo2 = new Uint32Array((rows * cols) / 16);
	const hi1 = new Uint32Array((rows * cols) / 32);
	const meta = new Uint32Array(rows * groupsPerRow);
	const vals = new Float32Array(Q3_DENSE_GROUP);
	const errs = new Float32Array(Q3_DENSE_GROUP);
	const codes = new Uint32Array(Q3_DENSE_GROUP);

	for (let r = 0; r < rows; r++) {
		for (let g = 0; g < groupsPerRow; g++) {
			let rawLo = Infinity;
			let rawHi = -Infinity;
			const base = r * cols + g * Q3_DENSE_GROUP;
			for (let t = 0; t < Q3_DENSE_GROUP; t++) {
				const v = decodeBf16Element(srcBf16U32, base + t);
				vals[t] = v;
				if (v < rawLo) rawLo = v;
				if (v > rawHi) rawHi = v;
			}
			const mid = Math.fround(0.5 * Math.fround(rawLo + rawHi));
			const halfSpan = Math.fround(0.5 * Math.fround(rawHi - rawLo));
			let bestMeta = (f32ToF16BitsQ3(Math.fround(rawHi - rawLo)) | (f32ToF16BitsQ3(rawLo) << 16)) >>> 0;
			let bestSpanF16 = f16BitsToF32Q3(bestMeta & 0xffff);
			let bestLoF16 = f16BitsToF32Q3(bestMeta >>> 16);
			let bestErr = 1e30;

			for (let ci = 0; ci < clips.length; ci++) {
				const hs = Math.fround(halfSpan * Math.fround(clips[ci]!));
				const cLo = Math.fround(mid - hs);
				const cSpan = Math.fround(2.0 * hs);
				const spanBits = f32ToF16BitsQ3(cSpan);
				const loBits = f32ToF16BitsQ3(cLo);
				const packed = (spanBits | (loBits << 16)) >>> 0;
				const spanF16 = f16BitsToF32Q3(spanBits);
				const loF16 = f16BitsToF32Q3(loBits);
				const step = Math.fround(spanF16 / 7);
				for (let t = 0; t < Q3_DENSE_GROUP; t++) {
					const v = vals[t]!;
					const raw = spanF16 > 0 ? Math.fround(Math.fround(v - loF16) / spanF16) : 0;
					const norm = Math.max(0, Math.min(1, raw));
					const qf = Math.floor(Math.fround(Math.fround(norm * 7) + 0.5));
					const deq = Math.fround(Math.fround(qf * step) + loF16);
					const diff = Math.fround(v - deq);
					errs[t] = Math.fround(diff * diff);
				}
				// Match GPU 64-lane binary tree reduction order for bit-exact clip selection
				for (let st = 32; st > 0; st >>= 1) {
					for (let i = 0; i < st; i++) errs[i] = Math.fround(errs[i]! + errs[i + st]!);
				}
				if (errs[0]! < bestErr) {
					bestErr = errs[0]!;
					bestMeta = packed;
					bestSpanF16 = spanF16;
					bestLoF16 = loF16;
				}
			}

			const grpIdx = r * groupsPerRow + g;
			meta[grpIdx] = bestMeta;
			for (let t = 0; t < Q3_DENSE_GROUP; t++) {
				const v = vals[t]!;
				const raw = bestSpanF16 > 0 ? Math.fround(Math.fround(v - bestLoF16) / bestSpanF16) : 0;
				const norm = Math.max(0, Math.min(1, raw));
				codes[t] = Math.floor(Math.fround(Math.fround(norm * 7) + 0.5));
			}
			packQ3Group(codes, 0, lo2, hi1, grpIdx);
		}
	}
	return { format: "q3a", rows, cols, lo2, hi1, meta };
}

export function quantizeBf16ToQ3SG64Cpu(
	srcBf16U32: Uint32Array,
	rows: number,
	cols: number,
	opts: { mseClip?: boolean } = {},
): Q3SDenseCpuTensor {
	validateQ3DenseShape("q3s", rows, cols);
	if (srcBf16U32.length < (rows * cols) / 2) {
		throw new RangeError("srcBf16U32 shorter than rows * cols / 2");
	}
	const clips = opts.mseClip === false ? ([1.0] as const) : Q3S_DENSE_MSE_CLIPS;
	const groupsPerRow = cols / Q3_DENSE_GROUP;
	const pairsPerRow = cols / Q3S_DENSE_PAIR_SIZE;
	const lo2 = new Uint32Array((rows * cols) / 16);
	const hi1 = new Uint32Array((rows * cols) / 32);
	const scales = new Uint32Array(rows * pairsPerRow);
	const vals = new Float32Array(Q3_DENSE_GROUP);
	const errs = new Float32Array(Q3_DENSE_GROUP);
	const codes = new Uint32Array(Q3_DENSE_GROUP);

	for (let r = 0; r < rows; r++) {
		for (let p = 0; p < pairsPerRow; p++) {
			let scBits0 = 0;
			let scBits1 = 0;
			for (let h = 0; h < 2; h++) {
				const g = p * 2 + h;
				const base = r * cols + g * Q3_DENSE_GROUP;
				let maxAbs = 0;
				for (let t = 0; t < Q3_DENSE_GROUP; t++) {
					const v = decodeBf16Element(srcBf16U32, base + t);
					vals[t] = v;
					const a = Math.abs(v);
					if (a > maxAbs) maxAbs = a;
				}
				let bestScBits = 0;
				let bestSc = 0;
				let bestErr = 1e30;
				for (let ci = 0; ci < clips.length; ci++) {
					const rawSc = Math.fround(Math.fround(maxAbs * Math.fround(clips[ci]!)) / 3.5);
					const scBits = f32ToF16BitsQ3(rawSc);
					const sc = f16BitsToF32Q3(scBits);
					for (let t = 0; t < Q3_DENSE_GROUP; t++) {
						const v = vals[t]!;
						let deq = 0;
						if (sc > 0) {
							const qf = Math.max(0, Math.min(7, Math.floor(Math.fround(Math.fround(v / sc) + 4.0))));
							deq = Math.fround(Math.fround(qf - 3.5) * sc);
						}
						const diff = Math.fround(v - deq);
						errs[t] = Math.fround(diff * diff);
					}
					for (let st = 32; st > 0; st >>= 1) {
						for (let i = 0; i < st; i++) errs[i] = Math.fround(errs[i]! + errs[i + st]!);
					}
					if (errs[0]! < bestErr) {
						bestErr = errs[0]!;
						bestSc = sc;
						bestScBits = scBits;
					}
				}
				if (h === 0) scBits0 = bestScBits;
				else scBits1 = bestScBits;

				for (let t = 0; t < Q3_DENSE_GROUP; t++) {
					codes[t] =
						bestSc > 0 ? Math.max(0, Math.min(7, Math.floor(Math.fround(Math.fround(vals[t]! / bestSc) + 4.0)))) : 3;
				}
				packQ3Group(codes, 0, lo2, hi1, r * groupsPerRow + g);
			}
			scales[r * pairsPerRow + p] = (scBits0 | (scBits1 << 16)) >>> 0;
		}
	}
	return { format: "q3s", rows, cols, lo2, hi1, scales };
}

function validateQ3ATensor(t: Q3ADenseCpuTensor): void {
	validateQ3DenseShape("q3a", t.rows, t.cols);
	const needLo2 = (t.rows * t.cols) / 16;
	const needHi1 = (t.rows * t.cols) / 32;
	const needMeta = (t.rows * t.cols) / Q3_DENSE_GROUP;
	if (t.lo2.length < needLo2 || t.hi1.length < needHi1 || t.meta.length < needMeta) {
		throw new RangeError("Q3A tensor buffers shorter than shape requires");
	}
}

function validateQ3STensor(t: Q3SDenseCpuTensor): void {
	validateQ3DenseShape("q3s", t.rows, t.cols);
	const needLo2 = (t.rows * t.cols) / 16;
	const needHi1 = (t.rows * t.cols) / 32;
	const needScales = (t.rows * t.cols) / Q3S_DENSE_PAIR_SIZE;
	if (t.lo2.length < needLo2 || t.hi1.length < needHi1 || t.scales.length < needScales) {
		throw new RangeError("Q3S tensor buffers shorter than shape requires");
	}
}

export function dequantizeQ3AG64Cpu(t: Q3ADenseCpuTensor): Float32Array {
	validateQ3ATensor(t);
	const groupsPerRow = t.cols / Q3_DENSE_GROUP;
	const out = new Float32Array(t.rows * t.cols);
	for (let r = 0; r < t.rows; r++) {
		for (let g = 0; g < groupsPerRow; g++) {
			const grpIdx = r * groupsPerRow + g;
			const packed = t.meta[grpIdx]!;
			const scale = f16BitsToF32Q3(packed & 0xffff) / 7;
			const lo = f16BitsToF32Q3(packed >>> 16);
			const rowCol = r * t.cols + g * Q3_DENSE_GROUP;
			for (let e = 0; e < Q3_DENSE_GROUP; e++) {
				out[rowCol + e] = unpackQ3Code(t.lo2, t.hi1, grpIdx, e) * scale + lo;
			}
		}
	}
	return out;
}

export function dequantizeQ3SG64Cpu(t: Q3SDenseCpuTensor): Float32Array {
	validateQ3STensor(t);
	const groupsPerRow = t.cols / Q3_DENSE_GROUP;
	const pairsPerRow = t.cols / Q3S_DENSE_PAIR_SIZE;
	const out = new Float32Array(t.rows * t.cols);
	for (let r = 0; r < t.rows; r++) {
		for (let g = 0; g < groupsPerRow; g++) {
			const grpIdx = r * groupsPerRow + g;
			const pair = t.scales[r * pairsPerRow + (g >>> 1)]!;
			const sc = f16BitsToF32Q3((g & 1) === 0 ? pair & 0xffff : pair >>> 16);
			const rowCol = r * t.cols + g * Q3_DENSE_GROUP;
			for (let e = 0; e < Q3_DENSE_GROUP; e++) {
				out[rowCol + e] = (unpackQ3Code(t.lo2, t.hi1, grpIdx, e) - 3.5) * sc;
			}
		}
	}
	return out;
}

function validateMatvecSlice(
	tRows: number,
	tCols: number,
	x: Float32Array,
	rowOffset: number,
	rows: number,
	epilogue: Bf16Epilogue,
	residual?: Float32Array,
): void {
	if (!Number.isInteger(rowOffset) || rowOffset < 0 || !Number.isInteger(rows) || rows < 1 || rowOffset + rows > tRows) {
		throw new RangeError(`slice [${rowOffset}, ${rowOffset + rows}) out of bounds for rows=${tRows}`);
	}
	if (x.length < tCols) {
		throw new RangeError(`x.length (${x.length}) < cols (${tCols})`);
	}
	if (epilogue === "add" && (!residual || residual.length < rows)) {
		throw new RangeError("residual must be provided with length >= rows for epilogue='add'");
	}
}

export function referenceQ3DenseMatvec(
	t: Q3ADenseCpuTensor | Q3SDenseCpuTensor,
	x: Float32Array,
	opts: {
		rowOffset?: number;
		rows?: number;
		epilogue?: Bf16Epilogue;
		residual?: Float32Array;
		softcap?: number;
		inputSplit?: DenseQuantInputSplit;
	} = {},
): Float32Array {
	if (t.format === "q3a") validateQ3ATensor(t);
	else if (t.format === "q3s") validateQ3STensor(t);
	else throw new RangeError(`Unknown Q3 dense format "${String((t as { format?: unknown }).format)}"`);
	const rowOffset = opts.rowOffset ?? 0;
	const rows = opts.rows ?? t.rows - rowOffset;
	const epilogue = opts.epilogue ?? "none";
	validateEpilogue(epilogue);
	const softcap = opts.softcap ?? 0;
	if (!Number.isFinite(softcap) || softcap < 0) {
		throw new RangeError(`softcap (${softcap}) must be finite and >= 0`);
	}
	validateMatvecSlice(t.rows, t.cols, x, rowOffset, rows, epilogue, opts.residual);
	if (opts.inputSplit) {
		denseQuantMatvecParams(rows, t.cols, { rowOffset, inputSplit: opts.inputSplit });
		const required = (Math.max(...opts.inputSplit.slots) + 1) * t.cols;
		if (x.length < required) throw new RangeError(`inputSplit needs at least ${required} input elements; got ${x.length}`);
	}
	const groupsPerRow = t.cols / Q3_DENSE_GROUP;
	const pairsPerRow = t.cols / Q3S_DENSE_PAIR_SIZE;
	const out = new Float32Array(rows);

	for (let lr = 0; lr < rows; lr++) {
		const r = rowOffset + lr;
		let xSlot = 0;
		if (opts.inputSplit) {
			xSlot =
				lr < opts.inputSplit.split0
					? opts.inputSplit.slots[0]
					: lr < opts.inputSplit.split1
						? opts.inputSplit.slots[1]
						: opts.inputSplit.slots[2];
		}
		const xBase = xSlot * t.cols;
		let acc = 0;
		for (let g = 0; g < groupsPerRow; g++) {
			const grpIdx = r * groupsPerRow + g;
			const colBase = g * Q3_DENSE_GROUP;
			if (t.format === "q3a") {
				const packed = t.meta[grpIdx]!;
				const scale = f16BitsToF32Q3(packed & 0xffff) / 7;
				const lo = f16BitsToF32Q3(packed >>> 16);
				for (let e = 0; e < Q3_DENSE_GROUP; e++) {
					acc += (unpackQ3Code(t.lo2, t.hi1, grpIdx, e) * scale + lo) * x[xBase + colBase + e]!;
				}
			} else {
				const pair = t.scales[r * pairsPerRow + (g >>> 1)]!;
				const sc = f16BitsToF32Q3((g & 1) === 0 ? pair & 0xffff : pair >>> 16);
				for (let e = 0; e < Q3_DENSE_GROUP; e++) {
					acc += (unpackQ3Code(t.lo2, t.hi1, grpIdx, e) - 3.5) * sc * x[xBase + colBase + e]!;
				}
			}
		}
		if (epilogue === "add" && opts.residual) acc += opts.residual[lr]!;
		else if (epilogue === "softcap" && softcap > 0) {
			acc = softcap * Math.tanh(Math.max(-20, Math.min(20, acc / softcap)));
		}
		out[lr] = acc;
	}
	return out;
}

// -----------------------------------------------------------------------------
// 4. Published Inkling 2 Mini Byte-Cut & Stage 2 Headroom Planner
// -----------------------------------------------------------------------------

export interface DenseLmHeadByteCutPlan {
	readonly denseFormat: DenseOrLmFormat;
	readonly lmHeadFormat: DenseOrLmFormat;
	readonly denseBpw: number;
	readonly lmHeadBpw: number;
	readonly denseVramBytes: number;
	readonly denseReadBytesPerToken48v: number;
	readonly lmHeadVramBytes: number;
	readonly lmHeadReadBytesPerToken: number;
	readonly totalVramBytes: number;
	readonly totalReadBytesPerToken: number;
	readonly vramSavedVsQ4Bytes: number;
	readonly readBytesSavedPerTokenVsQ4: number;
	readonly readBytesCutPctVsQ4: number;
	/** Extra Stage 2 Q25 expert slots (2,737,152 B each) unlocked inside a fixed 16 GB ceiling. */
	readonly extraStage2Q25ExpertSlots: number;
}

function formatBpw(fmt: DenseOrLmFormat): number {
	if (fmt === "bf16") return 16.0;
	if (fmt === "q6") return 6.5;
	if (fmt === "q4") return 4.5;
	if (fmt === "q3a") return 3.5;
	if (fmt === "q3s") return 3.25;
	throw new RangeError(`Unknown format "${String(fmt)}"`);
}

/** Exact published `thinkingmachines/Inkling-2-Mini @ fcd43a4` dense + LM head byte/VRAM savings vs Q4_G64. */
export function planDenseLmHeadByteCut(
	denseFormat: DenseOrLmFormat,
	lmHeadFormat: DenseOrLmFormat,
): DenseLmHeadByteCutPlan {
	const L = 24;
	const visits = 48;
	const H = 2304;
	const qDim = 3072;
	const fusedQkvRows = 8600; // q(3072)+gate(3072)+r(384)+sink(24)+k(1024)+v(1024)
	const vocab = 201024;
	const denseParamsPerLayer = fusedQkvRows * H + H * qDim; // 26,892,288
	const lmHeadParams = vocab * H; // 463,159,296
	const q25ExpertSlabBytes = 2737152; // exact Stage 2 Q25 expert slab bytes

	const denseBpw = formatBpw(denseFormat);
	const lmHeadBpw = formatBpw(lmHeadFormat);
	const denseVramBytes = Math.round((L * denseParamsPerLayer * denseBpw) / 8);
	const denseReadBytesPerToken48v = Math.round((visits * denseParamsPerLayer * denseBpw) / 8);
	const lmHeadVramBytes = Math.round((lmHeadParams * lmHeadBpw) / 8);
	const lmHeadReadBytesPerToken = lmHeadVramBytes;

	const q4DenseVram = Math.round((L * denseParamsPerLayer * 4.5) / 8);
	const q4DenseRead = Math.round((visits * denseParamsPerLayer * 4.5) / 8);
	const q4LmVram = Math.round((lmHeadParams * 4.5) / 8);
	const q4TotalVram = q4DenseVram + q4LmVram;
	const q4TotalRead = q4DenseRead + q4LmVram;

	const totalVramBytes = denseVramBytes + lmHeadVramBytes;
	const totalReadBytesPerToken = denseReadBytesPerToken48v + lmHeadReadBytesPerToken;
	const vramSavedVsQ4Bytes = q4TotalVram - totalVramBytes;
	const readBytesSavedPerTokenVsQ4 = q4TotalRead - totalReadBytesPerToken;

	return {
		denseFormat,
		lmHeadFormat,
		denseBpw,
		lmHeadBpw,
		denseVramBytes,
		denseReadBytesPerToken48v,
		lmHeadVramBytes,
		lmHeadReadBytesPerToken,
		totalVramBytes,
		totalReadBytesPerToken,
		vramSavedVsQ4Bytes,
		readBytesSavedPerTokenVsQ4,
		readBytesCutPctVsQ4: (readBytesSavedPerTokenVsQ4 / q4TotalRead) * 100,
		extraStage2Q25ExpertSlots: Math.floor(Math.max(0, vramSavedVsQ4Bytes) / q25ExpertSlabBytes),
	};
}

// -----------------------------------------------------------------------------
// 5. Per-Tensor SQNR + 48-Visit End-to-End Dense/LM-Head Quality Evaluator
// -----------------------------------------------------------------------------

export interface TensorQuantErrorMetrics {
	readonly format: string;
	readonly distribution: "gaussian" | "heavy_tailed";
	readonly bpw: number;
	readonly sqnrDb: number;
	readonly cosSim: number;
	readonly matvecRelL2: number;
}

export interface EndToEndDenseVariantMetrics {
	readonly id: string;
	readonly denseFormat: DenseOrLmFormat;
	readonly lmHeadFormat: DenseOrLmFormat;
	readonly readBytesPerTokenMiB: number;
	readonly readCutPctVsQ4: number;
	readonly vramSavedVsQ4MiB: number;
	readonly meanKlNats: number;
	readonly expMeanKl: number;
	readonly top1MatchRate: number;
	readonly top5OverlapRate: number;
	readonly logitCosSim: number;
	readonly tapCosSim: number;
	readonly scriptedPrefixAcceptRate: number;
	readonly scriptedPrefixRetention: number;
}

export interface DenseQ3QualityReport {
	readonly tensorMetrics: TensorQuantErrorMetrics[];
	readonly tokensEvaluated: number;
	readonly variants: EndToEndDenseVariantMetrics[];
}

function mulberry32(seed: number): () => number {
	let s = seed >>> 0;
	return () => {
		s = (s + 0x6d2b79f5) >>> 0;
		let t = Math.imul(s ^ (s >>> 15), 1 | s);
		t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

function encodeF32ToBf16Bytes(src: Float32Array): Uint8Array {
	const out = new Uint8Array(src.length * 2);
	const dv = new DataView(out.buffer);
	const tmp = new ArrayBuffer(4);
	const f32 = new Float32Array(tmp);
	const u32 = new Uint32Array(tmp);
	for (let i = 0; i < src.length; i++) {
		f32[0] = src[i]!;
		const bits = u32[0]!;
		const roundBit = 0x7fff + ((bits >>> 16) & 1);
		dv.setUint16(i * 2, ((bits + roundBit) >>> 16) & 0xffff, true);
	}
	return out;
}

function bf16BytesToU32(bytes: Uint8Array): Uint32Array {
	const aligned = bytes.byteOffset % 4 === 0 ? bytes : bytes.slice();
	return new Uint32Array(aligned.buffer, aligned.byteOffset, aligned.byteLength / 4);
}

function quantizeDenseRawBf16(raw: Uint8Array, rows: number, cols: number, fmt: DenseOrLmFormat): Uint8Array {
	if (fmt === "bf16") return raw;
	const u32 = bf16BytesToU32(raw);
	if (fmt === "q4") return encodeF32ToBf16Bytes(dequantizeQ4G64Cpu(quantizeBf16ToQ4G64Cpu(u32, rows, cols)));
	if (fmt === "q3a") return encodeF32ToBf16Bytes(dequantizeQ3AG64Cpu(quantizeBf16ToQ3AG64Cpu(u32, rows, cols)));
	if (fmt === "q3s") return encodeF32ToBf16Bytes(dequantizeQ3SG64Cpu(quantizeBf16ToQ3SG64Cpu(u32, rows, cols)));
	throw new RangeError(`Unsupported dense format "${fmt}" in evaluator`);
}

function cosSimF32(a: Float32Array, b: Float32Array): number {
	let dot = 0;
	let na = 0;
	let nb = 0;
	for (let i = 0; i < a.length; i++) {
		const va = a[i]!;
		const vb = b[i]!;
		dot += va * vb;
		na += va * va;
		nb += vb * vb;
	}
	return na > 0 && nb > 0 ? dot / Math.sqrt(na * nb) : 0;
}

function sqnrDbF32(ref: Float32Array, approx: Float32Array): number {
	let sig = 0;
	let err = 0;
	for (let i = 0; i < ref.length; i++) {
		const r = ref[i]!;
		const d = r - approx[i]!;
		sig += r * r;
		err += d * d;
	}
	return err > 0 ? 10 * Math.log10(sig / err) : 99;
}

function softmax(logits: Float32Array): Float32Array {
	let m = -Infinity;
	for (let i = 0; i < logits.length; i++) if (logits[i]! > m) m = logits[i]!;
	const out = new Float32Array(logits.length);
	let sum = 0;
	for (let i = 0; i < logits.length; i++) {
		const e = Math.exp(logits[i]! - m);
		out[i] = e;
		sum += e;
	}
	for (let i = 0; i < out.length; i++) out[i]! /= sum;
	return out;
}

function klDiv(p: Float32Array, q: Float32Array): number {
	let kl = 0;
	for (let i = 0; i < p.length; i++) {
		const pi = p[i]!;
		if (pi > 1e-12) kl += pi * Math.log(pi / Math.max(q[i]!, 1e-12));
	}
	return Math.max(0, kl);
}

function argmax(v: Float32Array): number {
	let best = 0;
	for (let i = 1; i < v.length; i++) if (v[i]! > v[best]!) best = i;
	return best;
}

function topKSet(v: Float32Array, k: number): Set<number> {
	const idx = Array.from({ length: v.length }, (_, i) => i);
	idx.sort((a, b) => v[b]! - v[a]!);
	return new Set(idx.slice(0, k));
}

function matvecF32(w: Float32Array, x: Float32Array, rows: number, cols: number): Float32Array {
	const out = new Float32Array(rows);
	for (let r = 0; r < rows; r++) {
		let acc = 0;
		const base = r * cols;
		for (let c = 0; c < cols; c++) acc += w[base + c]! * x[c]!;
		out[r] = acc;
	}
	return out;
}

/**
 * Measure per-tensor SQNR/cosine on Gaussian & heavy-tailed outlier weights PLUS 48-visit
 * end-to-end InklingRealCpuReference KL / top-1 / DSpark K=4 acceptance across Q4 / Q3A / Q3S.
 */
export function evaluateDenseQ3Quality(opts: { seed?: number; tokens?: number } = {}): DenseQ3QualityReport {
	const seed = opts.seed ?? 20260601;
	const tokens = opts.tokens ?? 16;
	const rng = mulberry32(seed);
	const randn = () => {
		const u1 = Math.max(1e-7, rng());
		const u2 = rng();
		return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
	};

	// 1. Per-tensor SQNR & matvec error on Gaussian vs heavy-tailed (5% 5x outlier) matrices
	const tRows = 64;
	const tCols = 256;
	const xVec = new Float32Array(tCols);
	for (let i = 0; i < tCols; i++) xVec[i] = randn() * 0.5;
	const tensorMetrics: TensorQuantErrorMetrics[] = [];

	for (const dist of ["gaussian", "heavy_tailed"] as const) {
		const wF32 = new Float32Array(tRows * tCols);
		for (let i = 0; i < wF32.length; i++) {
			let v = randn() * 0.04;
			if (dist === "heavy_tailed" && rng() < 0.03) v *= 5.0;
			wF32[i] = v;
		}
		const bf16Bytes = encodeF32ToBf16Bytes(wF32);
		const bf16U32 = bf16BytesToU32(bf16Bytes);
		// Exact BF16 reference weights
		const refW = new Float32Array(tRows * tCols);
		for (let i = 0; i < refW.length; i++) refW[i] = decodeBf16Element(bf16U32, i);
		const refY = matvecF32(refW, xVec, tRows, tCols);
		let refYNorm = 0;
		for (let i = 0; i < refY.length; i++) refYNorm += refY[i]! * refY[i]!;
		refYNorm = Math.sqrt(refYNorm);

		const candidates: Array<{ label: string; bpw: number; deq: Float32Array }> = [
			{ label: "Q4_G64", bpw: 4.5, deq: dequantizeQ4G64Cpu(quantizeBf16ToQ4G64Cpu(bf16U32, tRows, tCols)) },
			{
				label: "Q3A_G64_minmax",
				bpw: 3.5,
				deq: dequantizeQ3AG64Cpu(quantizeBf16ToQ3AG64Cpu(bf16U32, tRows, tCols, { mseClip: false })),
			},
			{
				label: "Q3A_G64_mse",
				bpw: 3.5,
				deq: dequantizeQ3AG64Cpu(quantizeBf16ToQ3AG64Cpu(bf16U32, tRows, tCols, { mseClip: true })),
			},
			{
				label: "Q3S_G64_minmax",
				bpw: 3.25,
				deq: dequantizeQ3SG64Cpu(quantizeBf16ToQ3SG64Cpu(bf16U32, tRows, tCols, { mseClip: false })),
			},
			{
				label: "Q3S_G64_mse",
				bpw: 3.25,
				deq: dequantizeQ3SG64Cpu(quantizeBf16ToQ3SG64Cpu(bf16U32, tRows, tCols, { mseClip: true })),
			},
		];
		for (const c of candidates) {
			const approxY = matvecF32(c.deq, xVec, tRows, tCols);
			let errNorm = 0;
			for (let i = 0; i < refY.length; i++) {
				const d = refY[i]! - approxY[i]!;
				errNorm += d * d;
			}
			tensorMetrics.push({
				format: c.label,
				distribution: dist,
				bpw: c.bpw,
				sqnrDb: Number(sqnrDbF32(refW, c.deq).toFixed(2)),
				cosSim: Number(cosSimF32(refW, c.deq).toFixed(5)),
				matvecRelL2: Number((Math.sqrt(errNorm) / Math.max(refYNorm, 1e-12)).toFixed(5)),
			});
		}
	}

	// 2. Full 48-visit CPU reference + scripted K=4 prefix retention diagnostic
	// INKLING_PARITY_48_CONFIG already has hiddenSize=128 and qDim=256 (both divisible by 128 -> Q3A & Q3S cover every dense + LM head tensor!)
	const cfg: InklingRealConfig = INKLING_PARITY_48_CONFIG;
	const builtBase = buildSyntheticInklingCheckpoint(cfg, seed);
	const baseHdr = parseSafetensorsBuffer(builtBase.safetensorsBytes);

	const refEngine = new InklingRealCpuReference(builtBase.safetensorsBytes, cfg, builtBase.hfQuantConfigJson, {
		kvPrecision: "f16",
		maxGlobalPositions: 64,
	});

	const promptTokens = Array.from({ length: tokens }, (_, i) => (i * 17 + 3) % cfg.unpaddedVocabSize);
	const refLogits: Float32Array[] = [];
	const refProbs: Float32Array[] = [];
	const refTop1: number[] = [];
	const refTapsFlat: Float32Array[] = [];
	const verifyK = 4;
	const nDraft = verifyK - 1;

	refEngine.reset();
	for (let pos = 0; pos < tokens; pos++) {
		const step = refEngine.forwardToken(promptTokens[pos]!);
		refLogits.push(step.logits.slice());
		refProbs.push(softmax(step.logits));
		refTop1.push(step.nextToken);
		const tapVec = new Float32Array(cfg.targetLayerIds.length * cfg.hiddenSize);
		for (let t = 0; t < cfg.targetLayerIds.length; t++) {
			tapVec.set(step.taps.get(cfg.targetLayerIds[t]!)!, t * cfg.hiddenSize);
		}
		refTapsFlat.push(tapVec);
	}

	// These are scripted against reference top-1, not drafter predictions.
	const draftProposalsPerStep: number[][] = [];
	for (let s = 0; s <= tokens - verifyK; s++) {
		const prop: number[] = [];
		for (let j = 0; j < nDraft; j++) {
			const matches = j === 0 || (j === 1 && s % 2 === 0);
			const truth = refTop1[s + j]!;
			prop.push(matches ? truth : (truth + 7) % cfg.unpaddedVocabSize);
		}
		draftProposalsPerStep.push(prop);
	}
	const measureAcceptRate = (predTop1: number[]): number => {
		let accepted = 0;
		let total = 0;
		for (let s = 0; s < draftProposalsPerStep.length; s++) {
			const prop = draftProposalsPerStep[s]!;
			total += prop.length;
			for (let j = 0; j < prop.length; j++) {
				if (prop[j] === predTop1[s + j]) accepted++;
				else break;
			}
		}
		return total > 0 ? accepted / total : 0;
	};
	const refAcceptRate = measureAcceptRate(refTop1);

	const variantSpecs: Array<{ id: string; dense: DenseOrLmFormat; lm: DenseOrLmFormat }> = [
		{ id: "q4_dense_q4_lm", dense: "q4", lm: "q4" },
		{ id: "q3a_dense_q4_lm", dense: "q3a", lm: "q4" },
		{ id: "q3s_dense_q4_lm", dense: "q3s", lm: "q4" },
		{ id: "q3s_dense_q3a_lm", dense: "q3s", lm: "q3a" },
		{ id: "q3a_dense_q3a_lm", dense: "q3a", lm: "q3a" },
		{ id: "q3s_dense_q3s_lm", dense: "q3s", lm: "q3s" },
	];

	const denseAttnPattern = /\.(wq_du|gate_attn|wr_du|wk_dv|wv_dv|wo_ud)\.weight$/;
	const variants: EndToEndDenseVariantMetrics[] = [];

	for (const spec of variantSpecs) {
		const plan = planDenseLmHeadByteCut(spec.dense, spec.lm);
		const inputs: RawTensorInput[] = [];
		for (const [name, entry] of baseHdr.tensors.entries()) {
			const raw = builtBase.safetensorsBytes.subarray(entry.fileOffset, entry.fileOffset + entry.byteLength);
			let bytes = raw;
			if (entry.dtype === "BF16" && entry.shape.length === 2) {
				const rows = entry.shape[0]!;
				const cols = entry.shape[1]!;
				if (denseAttnPattern.test(name) && cols % 128 === 0) {
					bytes = quantizeDenseRawBf16(raw, rows, cols, spec.dense);
				} else if (name === "model.llm.unembed.weight" && cols % 128 === 0) {
					bytes = quantizeDenseRawBf16(raw, rows, cols, spec.lm);
				}
			}
			inputs.push({ name, dtype: entry.dtype, shape: entry.shape, bytes });
		}
		const varCkpt = encodeSafetensors(inputs);
		const varEngine = new InklingRealCpuReference(varCkpt, cfg, builtBase.hfQuantConfigJson, {
			kvPrecision: "f16",
			maxGlobalPositions: 64,
		});

		let klSum = 0;
		let top1Matches = 0;
		let top5Sum = 0;
		let logitCosSum = 0;
		let tapCosSum = 0;
		const varTop1: number[] = [];

		varEngine.reset();
		for (let pos = 0; pos < tokens; pos++) {
			const step = varEngine.forwardToken(promptTokens[pos]!);
			const vp = softmax(step.logits);
			klSum += klDiv(refProbs[pos]!, vp);
			varTop1.push(step.nextToken);
			if (refTop1[pos] === step.nextToken) top1Matches++;
			const r5 = topKSet(refLogits[pos]!, 5);
			const v5 = topKSet(step.logits, 5);
			let inter = 0;
			for (const id of r5) if (v5.has(id)) inter++;
			top5Sum += inter / 5;
			logitCosSum += cosSimF32(refLogits[pos]!, step.logits);
			const tapVec = new Float32Array(cfg.targetLayerIds.length * cfg.hiddenSize);
			for (let t = 0; t < cfg.targetLayerIds.length; t++) {
				tapVec.set(step.taps.get(cfg.targetLayerIds[t]!)!, t * cfg.hiddenSize);
			}
			tapCosSum += cosSimF32(refTapsFlat[pos]!, tapVec);
		}

		const meanKl = klSum / tokens;
		const acceptRate = measureAcceptRate(varTop1);

		variants.push({
			id: spec.id,
			denseFormat: spec.dense,
			lmHeadFormat: spec.lm,
			readBytesPerTokenMiB: Number((plan.totalReadBytesPerToken / (1024 * 1024)).toFixed(2)),
			readCutPctVsQ4: Number(plan.readBytesCutPctVsQ4.toFixed(2)),
			vramSavedVsQ4MiB: Number((plan.vramSavedVsQ4Bytes / (1024 * 1024)).toFixed(2)),
			meanKlNats: Number(meanKl.toFixed(6)),
			expMeanKl: Number(Math.exp(meanKl).toFixed(6)),
			top1MatchRate: Number((top1Matches / tokens).toFixed(4)),
			top5OverlapRate: Number((top5Sum / tokens).toFixed(4)),
			logitCosSim: Number((logitCosSum / tokens).toFixed(5)),
			tapCosSim: Number((tapCosSum / tokens).toFixed(5)),
			scriptedPrefixAcceptRate: Number(acceptRate.toFixed(4)),
			scriptedPrefixRetention: Number((refAcceptRate > 0 ? acceptRate / refAcceptRate : 1).toFixed(4)),
		});
	}

	return { tensorMetrics, tokensEvaluated: tokens, variants };
}
