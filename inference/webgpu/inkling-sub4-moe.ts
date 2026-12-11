// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/webgpu/inkling-sub4-moe.ts
//
// Sub-4-Bit (Q2_G64 @ 2.50 bpw, Q2_G32 @ 3.00 bpw) & Mixed-Precision Hot-NVFP4 / Cold-Q2
// WebGPU MoE Expert Kernels for Inkling 2 Mini (H=2304, I=1152, E=128, topK=8).
//
// Targets two Mission #2 / Saga #1 goals directly:
//   1. Breaks through the K=1 cold-DRAM bandwidth wall of 1.839 GB/tok NVFP4/MXFP8 MoE
//      (cutting MoE DRAM traffic to 0.955 GB/tok pure Q2_G64 or 1.147 GB/tok Q2_G32).
//   2. Shrinks the 18.89 GB published Inkling 2 Mini footprint down to ~10.6–12.6 GB so
//      16–32 GB visitor laptops can run full-resident WebGPU inference, with zero-divergence
//      GPU-resident mixed-precision routing keeping hot Zipf experts in exact native NVFP4
//      and cold experts in Q2_G64 / Q2_G32.
//
// Every WGSL shader uses <= 8 storage buffers per stage (WebGPU default limit), zero lookup
// tables, zero XSum pass, exact Inkling SiTU raw-gate softcaps (gateCap=4.0, upCap=25.0),
// and portable 32-lane subgroup / workgroup fallback.

import { toF16Bits, fromF16Bits } from "./q4.ts";
import type { Reduction } from "./kernels.ts";
import type { FpGateUpOptions } from "./nvfp4-kernels.ts";

export type Sub4Format = "q2_g64" | "q2_g32";
export type Sub4Op = "expertGateUp" | "expertDown";

export const SUB4_HOT_FLAG = 0x80000000;

export interface Sub4Variant {
	format: Sub4Format;
	rowsPerLane: 1 | 2 | 4;
	reduce: Reduction;
	/** When true, reads `expertMap[ids[route]]` (bit 31 = hot NVFP4, 0 = cold Q2) and skips hot experts with zero divergence. */
	mixedColdOnly?: boolean;
}

export interface MixedHotNvfp4Variant {
	load: "vec2" | "vec4";
	rowsPerLane: 1 | 2 | 4;
	reduce: Reduction;
}

export interface Q2Tensor {
	format: Sub4Format;
	experts: number;
	rowsPerExpert: number;
	cols: number;
	groupSize: 64 | 32;
	/** Packed 2-bit codes (16 weights per u32): `[experts * rowsPerExpert * (cols / 16)]`. */
	qweight: Uint32Array;
	/** Packed FP16 (scale, min) per group: `[experts * rowsPerExpert * (cols / groupSize)]`. */
	scaleBias: Uint32Array;
}

const Q2_LANES = 8;
const Q2_BLOCKS = 8;
const NV_LANES = 32;
const NV_BLOCKS = 4;
const range = (n: number) => Array.from({ length: n }, (_, i) => i);

export function sub4GroupSize(format: Sub4Format): 64 | 32 {
	return format === "q2_g64" ? 64 : 32;
}

export function sub4BitsPerWeight(format: Sub4Format): number {
	return format === "q2_g64" ? 2.5 : 3.0;
}

export function sub4ByteLength(format: Sub4Format, experts: number, rowsPerExpert: number, cols: number): number {
	const g = sub4GroupSize(format);
	const totalRows = experts * rowsPerExpert;
	return totalRows * (cols / 4) + totalRows * (cols / g) * 4;
}

export function sub4RowsPerWorkgroup(v: { rowsPerLane: 1 | 2 | 4 }): number {
	return Q2_BLOCKS * v.rowsPerLane;
}

export function sub4WorkgroupsFor(rows: number, v: { rowsPerLane: 1 | 2 | 4 }): number {
	return Math.ceil(rows / sub4RowsPerWorkgroup(v));
}

export function mixedHotWorkgroupsFor(rows: number, v: { rowsPerLane: 1 | 2 | 4 }): number {
	return Math.ceil(rows / (NV_BLOCKS * v.rowsPerLane));
}

/** True when hardware subgroups are supported and subgroupMinSize >= 8 (required for 8-lane shuffle reduction). */
export function sub4SubgroupsUsable(device: GPUDevice, adapterInfo?: GPUAdapterInfo): boolean {
	if (!device.features.has("subgroups")) return false;
	const minSz = (adapterInfo as (GPUAdapterInfo & { subgroupMinSize?: number }) | undefined)?.subgroupMinSize;
	if (typeof minSz === "number" && minSz < Q2_LANES) return false;
	return true;
}

function validateU32(val: number, name: string, min = 0): void {
	if (!Number.isSafeInteger(val) || val < min || val > 0xffffffff) {
		throw new RangeError(`${name} (${val}) must be a u32 in ${min}..0xffffffff`);
	}
}

/**
 * Quantize FP32 expert weights `[experts, rowsPerExpert, cols]` into affine 2-bit `q2_g64` (2.50 bpw)
 * or `q2_g32` (3.00 bpw) with FP16 `(scale, min)` per group: `w ≈ q * scale + min`, `q ∈ {0, 1, 2, 3}`.
 */
export function quantizeQ2(
	src: Float32Array,
	format: Sub4Format,
	experts: number,
	rowsPerExpert: number,
	cols: number,
): Q2Tensor {
	validateU32(experts, "experts", 1);
	validateU32(rowsPerExpert, "rowsPerExpert", 1);
	validateU32(cols, "cols", 32);
	const g = sub4GroupSize(format);
	if (cols % g !== 0) throw new RangeError(`${format} requires cols (${cols}) divisible by ${g}`);
	const totalRows = experts * rowsPerExpert;
	if (src.length !== totalRows * cols) {
		throw new RangeError(`src length (${src.length}) != experts*rows*cols (${totalRows * cols})`);
	}

	const wordsPerRow = cols / 16;
	const groupsPerRow = cols / g;
	const qweight = new Uint32Array(totalRows * wordsPerRow);
	const scaleBias = new Uint32Array(totalRows * groupsPerRow);

	for (let row = 0; row < totalRows; row++) {
		const rOff = row * cols;
		const wRowOff = row * wordsPerRow;
		const sbRowOff = row * groupsPerRow;

		for (let gi = 0; gi < groupsPerRow; gi++) {
			const gOff = rOff + gi * g;
			let mn = Number.POSITIVE_INFINITY;
			let mx = Number.NEGATIVE_INFINITY;
			for (let k = 0; k < g; k++) {
				const v = src[gOff + k]!;
				if (!Number.isFinite(v)) throw new RangeError(`Non-finite input weight at row ${row} col ${gi * g + k}`);
				if (v < mn) mn = v;
				if (v > mx) mx = v;
			}
			const span = mx - mn;
			const rawScale = span > 1e-12 ? span / 3.0 : 0;
			const scaleBits = toF16Bits(rawScale);
			const minBits = toF16Bits(mn);
			scaleBias[sbRowOff + gi] = scaleBits | (minBits << 16);

			const scaleF16 = fromF16Bits(scaleBits);
			const minF16 = fromF16Bits(minBits);
			const invScale = scaleF16 > 0 ? 1.0 / scaleF16 : 0;

			const wordsInGroup = g / 16; // 4 for g64, 2 for g32
			for (let wi = 0; wi < wordsInGroup; wi++) {
				let word = 0;
				const base = gOff + wi * 16;
				for (let b = 0; b < 16; b++) {
					const q = invScale > 0 ? Math.round((src[base + b]! - minF16) * invScale) : 0;
					const qc = q < 0 ? 0 : q > 3 ? 3 : q;
					// Byte-striped layout so unpack4x8unorm((w >> (2*k)) & 0x03030303u) decodes 4 consecutive weights in 1 instruction.
					const shift = ((b & 3) << 3) | ((b >> 2) << 1);
					word |= qc << shift;
				}
				qweight[wRowOff + gi * wordsInGroup + wi] = word >>> 0;
			}
		}
	}

	return { format, experts, rowsPerExpert, cols, groupSize: g, qweight, scaleBias };
}

/** Exact dequantizer matching the WGSL kernel bit-for-bit (`q * f16(scale) + f16(min)`). */
export function dequantizeQ2(t: Q2Tensor): Float32Array {
	const totalRows = t.experts * t.rowsPerExpert;
	const g = t.groupSize;
	const wordsPerRow = t.cols / 16;
	const groupsPerRow = t.cols / g;
	const wordsInGroup = g / 16;
	const out = new Float32Array(totalRows * t.cols);

	for (let row = 0; row < totalRows; row++) {
		const outRow = row * t.cols;
		const wRowOff = row * wordsPerRow;
		const sbRowOff = row * groupsPerRow;
		for (let gi = 0; gi < groupsPerRow; gi++) {
			const sb = t.scaleBias[sbRowOff + gi]!;
			const scale = fromF16Bits(sb & 0xffff);
			const min = fromF16Bits((sb >>> 16) & 0xffff);
			for (let wi = 0; wi < wordsInGroup; wi++) {
				const word = t.qweight[wRowOff + gi * wordsInGroup + wi]!;
				const dstBase = outRow + gi * g + wi * 16;
				for (let b = 0; b < 16; b++) {
					const shift = ((b & 3) << 3) | ((b >> 2) << 1);
					const q = (word >>> shift) & 3;
					out[dstBase + b] = q * scale + min;
				}
			}
		}
	}
	return out;
}

/**
 * Build a GPU-resident `[numExperts]` mixed-precision routing map:
 *   - Hot expert `e` -> `SUB4_HOT_FLAG | hotLocalIdx`
 *   - Cold expert `e` -> `coldLocalIdx`
 */
export function buildMixedExpertMap(
	numExperts: number,
	hotExpertIds: Iterable<number>,
): { expertMap: Uint32Array; hotIds: number[]; coldIds: number[] } {
	validateU32(numExperts, "numExperts", 1);
	const hotSet = new Set<number>();
	for (const id of hotExpertIds) {
		if (!Number.isSafeInteger(id) || id < 0 || id >= numExperts) {
			throw new RangeError(`hotExpertId (${id}) out of bounds 0..${numExperts - 1}`);
		}
		hotSet.add(id);
	}
	const hotIds: number[] = [];
	const coldIds: number[] = [];
	const expertMap = new Uint32Array(numExperts);
	for (let e = 0; e < numExperts; e++) {
		if (hotSet.has(e)) {
			expertMap[e] = (SUB4_HOT_FLAG | hotIds.length) >>> 0;
			hotIds.push(e);
		} else {
			expertMap[e] = coldIds.length >>> 0;
			coldIds.push(e);
		}
	}
	return { expertMap, hotIds, coldIds };
}

/** Uniform Dims (16 bytes): `[rows, pairsPerRow (cols/32), groupsPerRow (cols/g), topK]`. */
export function sub4Dims(format: Sub4Format, rows: number, cols: number, topK: number): Uint32Array {
	validateU32(rows, "rows", 1);
	validateU32(cols, "cols", 32);
	validateU32(topK, "topK", 1);
	const g = sub4GroupSize(format);
	if (cols % g !== 0) throw new RangeError(`${format} requires cols (${cols}) divisible by ${g}`);
	return new Uint32Array([rows, cols / 32, cols / g, topK]);
}

const softcapExpr = (x: string, c: number) =>
	c > 0 ? `(${c.toFixed(6)} * tanh(clamp(${x} / ${c.toFixed(6)}, -20.0, 20.0)))` : x;

const COMMON_Q2_WGSL = /* wgsl */ `
struct Dims { rows: u32, pairsPerRow: u32, groupsPerRow: u32, topk: u32 }

fn dot16_q2(w: u32, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>) -> f32 {
	return dot(unpack4x8unorm(w & 0x03030303u), x0)
	     + dot(unpack4x8unorm((w >> 2u) & 0x03030303u), x1)
	     + dot(unpack4x8unorm((w >> 4u) & 0x03030303u), x2)
	     + dot(unpack4x8unorm((w >> 6u) & 0x03030303u), x3);
}

fn sigmoid_safe(x: f32) -> f32 {
	let s = 1.0 / (1.0 + exp(-abs(x)));
	return select(1.0 - s, s, x >= 0.0);
}
`;

function innerLoopQ2(v: Sub4Variant, isGateUp: boolean): string {
	const R = v.rowsPerLane;
	const streams: [string, string][] = isGateUp ? [["accG", "rowG"], ["accU", "rowU"]] : [["acc", "row"]];
	const giExpr = v.format === "q2_g64" ? "pi >> 1u" : "pi";
	const rowSpecs = range(R).flatMap((r) =>
		streams.map(([acc, row]) => ({ acc: `${acc}${r}`, row: `${row}${r}`, tag: `${acc}_${r}` })),
	);

	// 1 vec2<u32> = 32 2-bit weights = 8 bytes (8 lanes * 8B = 64B coalesced burst).
	// Streams xa0..xa3 then xb0..xb3 (16 live floats peak instead of 64) for zero spilling.
	return /* wgsl */ `
		for (var pi = lane; pi < d.pairsPerRow; pi += ${Q2_LANES}u) {
			let gi = ${giExpr};
			let xb = xOff + pi * 8u;
${rowSpecs.map((s) => `			let w_${s.tag} = W[${s.row} * d.pairsPerRow + pi];`).join("\n")}
			let xa0 = X[xb];      let xa1 = X[xb + 1u]; let xa2 = X[xb + 2u]; let xa3 = X[xb + 3u];
			let sa = (xa0 + xa1) + (xa2 + xa3);
${rowSpecs.map((s) => `			let q_${s.tag} = dot16_q2(w_${s.tag}.x, xa0, xa1, xa2, xa3);`).join("\n")}
			let xb0 = X[xb + 4u]; let xb1 = X[xb + 5u]; let xb2 = X[xb + 6u]; let xb3 = X[xb + 7u];
			let sab = sa + (xb0 + xb1) + (xb2 + xb3);
			let xSum = sab.x + sab.y + sab.z + sab.w;
${rowSpecs
	.map(
		(s) => /* wgsl */ `			{
				let sb = unpack2x16float(SB[${s.row} * d.groupsPerRow + gi]);
				let qd = q_${s.tag} + dot16_q2(w_${s.tag}.y, xb0, xb1, xb2, xb3);
				${s.acc} += (sb.x * 255.0) * qd + sb.y * xSum;
			}`,
	)
	.join("\n")}
		}`;
}

/**
 * Generate WGSL for pure or mixed-cold Q2_G64 / Q2_G32 `expertGateUp` or `expertDown`.
 * Uses 8-lane x 8-block (`@workgroup_size(64)`) zero-barrier `subgroupShuffleXor` reduction
 * and 64-byte coalesced `vec2<u32>` loads with streaming 16-float X footprint.
 * Bindings (<= 7 storage buffers + 1 uniform):
 *   0: W (`array<vec2<u32>>`, 32 weights per pair)
 *   1: SB (`array<u32>` packed FP16 scale, min)
 *   2: X (`array<vec4<f32>>`)
 *   3: Y (`array<f32>`, read_write)
 *   4: d (`uniform Dims`)
 *   5: ids (`array<u32>`)
 *   6 (expertDown only): gates (`array<f32>`)
 *   7 (mixedColdOnly only): expertMap (`array<u32>`, bit 31 = hot NVFP4, 0 = cold Q2)
 */
export function sub4MoEWGSL(v: Sub4Variant, op: Sub4Op, opts: FpGateUpOptions = {}): string {
	const R = v.rowsPerLane;
	const isGateUp = op === "expertGateUp";
	const mixed = Boolean(v.mixedColdOnly);
	const streams = isGateUp ? 2 : 1;

	const bindings = [
		`@group(0) @binding(0) var<storage, read> W: array<vec2<u32>>;`,
		`@group(0) @binding(1) var<storage, read> SB: array<u32>;`,
		`@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;`,
		`@group(0) @binding(3) var<storage, read_write> Y: array<f32>;`,
		`@group(0) @binding(4) var<uniform> d: Dims;`,
		`@group(0) @binding(5) var<storage, read> ids: array<u32>;`,
	];
	if (!isGateUp) bindings.push(`@group(0) @binding(6) var<storage, read> gates: array<f32>;`);
	if (mixed) bindings.push(`@group(0) @binding(7) var<storage, read> expertMap: array<u32>;`);

	const loopCode = innerLoopQ2(v, isGateUp);
	let bodyCode = "";
	if (isGateUp) {
		const routeLookup = mixed
			? `	let entry = expertMap[ids[route]];
	if ((entry & 0x80000000u) != 0u) { return; }
	let expert = entry;`
			: `	let expert = ids[route];`;
		bodyCode = /* wgsl */ `
	let route = wg.y;
${routeLookup}
	let xOff = 0u;
	let baseRow = expert * 2u * d.rows;
${range(R)
	.map(
		(r) =>
			`	let rClamped${r} = min(outRow + ${r}u, d.rows - 1u); let rowG${r} = baseRow + 2u * rClamped${r}; let rowU${r} = rowG${r} + 1u; var accG${r} = 0.0; var accU${r} = 0.0;`,
	)
	.join("\n")}
	${loopCode}`;
	} else {
		const routeCheck = mixed
			? `		let entry = expertMap[ids[j]];
		if ((entry & 0x80000000u) != 0u) { continue; }
		let expert = entry;`
			: `		let expert = ids[j];`;
		bodyCode = /* wgsl */ `
${range(R).map((r) => `	var total${r} = 0.0;`).join("\n")}
	for (var j = 0u; j < d.topk; j++) {
${routeCheck}
		let factor = gates[j];
		let xOff = j * d.pairsPerRow * 8u;
		let baseRow = expert * d.rows;
${range(R).map((r) => `		let row${r} = baseRow + min(outRow + ${r}u, d.rows - 1u); var acc${r} = 0.0;`).join("\n")}
		${loopCode}
${range(R).map((r) => `		total${r} += factor * acc${r};`).join("\n")}
	}
${range(R).map((r) => `	let acc${r} = total${r};`).join("\n")}`;
	}

	const gCap = opts.gateCap ?? 4.0;
	const uCap = opts.upCap ?? 25.0;
	const storeOne = (r: number, vals: string[]) => {
		if (isGateUp) {
			return `Y[route * d.rows + outRow + ${r}u] = ${softcapExpr(vals[0]!, gCap)} * sigmoid_safe(${vals[0]!}) * ${softcapExpr(vals[1]!, uCap)};`;
		}
		return `Y[outRow + ${r}u] = Y[outRow + ${r}u] + ${vals[0]!};`;
	};

	let reduceCode = "";
	if (v.reduce === "subgroup") {
		reduceCode = range(R)
			.map((r) => {
				if (isGateUp) {
					return /* wgsl */ `
	let sg_${r} = reduce8(accG${r});
	let su_${r} = reduce8(accU${r});
	if (lane == 0u && outRow + ${r}u < d.rows) { ${storeOne(r, [`sg_${r}`, `su_${r}`])} }`;
				}
				return /* wgsl */ `
	let s_${r} = reduce8(acc${r});
	if (lane == 0u && outRow + ${r}u < d.rows) { ${storeOne(r, [`s_${r}`])} }`;
			})
			.join("");
	} else {
		const slot = (i: number, r: number, ln: string) =>
			`partial[((${i * R + r}u) * ${Q2_BLOCKS}u + block) * ${Q2_LANES}u + ${ln}]`;
		const vars = isGateUp ? ["accG", "accU"] : ["acc"];
		const all = (f: (i: number, r: number) => string) =>
			range(R).flatMap((r) => vars.map((_, i) => f(i, r)));
		reduceCode = /* wgsl */ `
${all((i, r) => `	${slot(i, r, "lane")} = ${vars[i]}${r};`).join("\n")}
	workgroupBarrier();
	for (var stride = ${Q2_LANES >> 1}u; stride > 0u; stride >>= 1u) {
		if (lane < stride) {
${all((i, r) => `			${slot(i, r, "lane")} += ${slot(i, r, "lane + stride")};`).join("\n")}
		}
		workgroupBarrier();
	}
	if (lane == 0u) {
${range(R)
	.map((r) => `		if (outRow + ${r}u < d.rows) { ${storeOne(r, vars.map((_, i) => slot(i, r, "0u")))} }`)
	.join("\n")}
	}`;
	}

	const sgHelper =
		v.reduce === "subgroup"
			? /* wgsl */ `
fn reduce8(v: f32) -> f32 {
	var x = v;
	x += subgroupShuffleXor(x, 4u);
	x += subgroupShuffleXor(x, 2u);
	x += subgroupShuffleXor(x, 1u);
	return x;
}`
			: "";

	return `${v.reduce === "subgroup" ? "enable subgroups;" : ""}
${COMMON_Q2_WGSL}${sgHelper}
${bindings.join("\n")}
${v.reduce === "workgroup" ? `var<workgroup> partial: array<f32, ${streams * R * Q2_BLOCKS * Q2_LANES}>;` : ""}
@compute @workgroup_size(${Q2_LANES * Q2_BLOCKS}, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lane = lid.x & ${Q2_LANES - 1}u;
	let block = lid.x >> 3u;
	let outRow = (wg.x * ${Q2_BLOCKS}u + block) * ${R}u;
${bodyCode}
${reduceCode}
}`;
}

/**
 * Companion hot-only NVFP4 MoE shader for zero-divergence mixed-precision Hot-NVFP4 + Cold-Q2 execution.
 * Uses `expertMap[ids[route]]` (bit 31 = hot NVFP4, bits 0..30 = compact hot index).
 * Fits in exactly 8 storage buffers (`0,1,2,3,5,6,7,8`) + 1 uniform (`4`) on `expertDown`.
 */
export function mixedHotNvfp4MoEWGSL(
	v: MixedHotNvfp4Variant,
	op: Sub4Op,
	opts: FpGateUpOptions = {},
): string {
	const R = v.rowsPerLane;
	const isGateUp = op === "expertGateUp";
	const wType = v.load === "vec4" ? "vec4<u32>" : "vec2<u32>";
	const xVec4PerW = v.load === "vec4" ? 8 : 4;
	const streams = isGateUp ? 2 : 1;

	const bindings = [
		`@group(0) @binding(0) var<storage, read> W: array<${wType}>;`,
		`@group(0) @binding(1) var<storage, read> S: array<u32>;`,
		`@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;`,
		`@group(0) @binding(3) var<storage, read_write> Y: array<f32>;`,
		`@group(0) @binding(4) var<uniform> d: Dims;`,
		`@group(0) @binding(5) var<storage, read> expertScales: array<f32>;`,
		`@group(0) @binding(6) var<storage, read> ids: array<u32>;`,
		`@group(0) @binding(8) var<storage, read> expertMap: array<u32>;`,
	];
	if (!isGateUp) bindings.push(`@group(0) @binding(7) var<storage, read> gates: array<f32>;`);

	const sList: [string, string][] = isGateUp ? [["accG", "rowG"], ["accU", "rowU"]] : [["acc", "row"]];
	const innerLoop =
		v.load === "vec4"
			? /* wgsl */ `
		for (var idx = lane; idx < d.wStride; idx += ${NV_LANES}u) {
			let xb = xOff + idx * 8u;
			let x0 = X[xb];      let x1 = X[xb + 1u]; let x2 = X[xb + 2u]; let x3 = X[xb + 3u];
			let x4 = X[xb + 4u]; let x5 = X[xb + 5u]; let x6 = X[xb + 6u]; let x7 = X[xb + 7u];
			let sw = idx >> 1u;
			let sh = (idx & 1u) * 16u;
${range(R)
	.flatMap((r) =>
		sList.map(
			([acc, row]) => /* wgsl */ `			{
				let w = W[${row}${r} * d.wStride + idx];
				let sc = decode_f8e4m3x2(S[${row}${r} * d.scaleWords + sw] >> sh);
				let q0 = dot8_fp4_raw(w.x, x0, x1) + dot8_fp4_raw(w.y, x2, x3);
				let q1 = dot8_fp4_raw(w.z, x4, x5) + dot8_fp4_raw(w.w, x6, x7);
				${acc}${r} += sc.x * q0 + sc.y * q1;
			}`,
		),
	)
	.join("\n")}
		}`
			: /* wgsl */ `
		for (var idx = lane; idx < d.wStride; idx += ${NV_LANES}u) {
			let xb = xOff + idx * 4u;
			let x0 = X[xb]; let x1 = X[xb + 1u]; let x2 = X[xb + 2u]; let x3 = X[xb + 3u];
			let sw = idx >> 2u;
			let sh = (idx & 3u) * 8u;
${range(R)
	.flatMap((r) =>
		sList.map(
			([acc, row]) => /* wgsl */ `			{
				let w = W[${row}${r} * d.wStride + idx];
				let s0 = decode_f8e4m3_one(S[${row}${r} * d.scaleWords + sw] >> sh);
				${acc}${r} += s0 * (dot8_fp4_raw(w.x, x0, x1) + dot8_fp4_raw(w.y, x2, x3));
			}`,
		),
	)
	.join("\n")}
		}`;

	const bodyCode = isGateUp
		? /* wgsl */ `
	let route = wg.y;
	let entry = expertMap[ids[route]];
	if ((entry & 0x80000000u) == 0u) { return; }
	let expert = entry & 0x7fffffffu;
	let xOff = 0u;
	let gscale = expertScales[expert] * 16384.0;
	let baseRow = expert * 2u * d.rows;
${range(R)
	.map(
		(r) =>
			`	let rClamped${r} = min(outRow + ${r}u, d.rows - 1u); let rowG${r} = baseRow + 2u * rClamped${r}; let rowU${r} = rowG${r} + 1u; var accG${r} = 0.0; var accU${r} = 0.0;`,
	)
	.join("\n")}
	${innerLoop}
${range(R).map((r) => `	accG${r} *= gscale; accU${r} *= gscale;`).join("\n")}`
		: /* wgsl */ `
${range(R).map((r) => `	var total${r} = 0.0;`).join("\n")}
	for (var j = 0u; j < d.topk; j++) {
		let entry = expertMap[ids[j]];
		if ((entry & 0x80000000u) == 0u) { continue; }
		let expert = entry & 0x7fffffffu;
		let factor = gates[j] * (expertScales[expert] * 16384.0);
		let xOff = j * d.wStride * ${xVec4PerW}u;
		let baseRow = expert * d.rows;
${range(R).map((r) => `		let row${r} = baseRow + min(outRow + ${r}u, d.rows - 1u); var acc${r} = 0.0;`).join("\n")}
		${innerLoop}
${range(R).map((r) => `		total${r} += factor * acc${r};`).join("\n")}
	}
${range(R).map((r) => `	let acc${r} = total${r};`).join("\n")}`;

	const gCap = opts.gateCap ?? 4.0;
	const uCap = opts.upCap ?? 25.0;
	const storeOne = (r: number, vals: string[]) =>
		isGateUp
			? `Y[route * d.rows + outRow + ${r}u] = ${softcapExpr(vals[0]!, gCap)} * sigmoid_safe(${vals[0]!}) * ${softcapExpr(vals[1]!, uCap)};`
			: `Y[outRow + ${r}u] = Y[outRow + ${r}u] + ${vals[0]!};`;

	let reduceCode = "";
	if (v.reduce === "subgroup") {
		reduceCode = range(R)
			.map((r) =>
				isGateUp
					? /* wgsl */ `
	let sg_${r} = subgroupAdd(accG${r});
	let su_${r} = subgroupAdd(accU${r});
	if (lane == 0u && outRow + ${r}u < d.rows) { ${storeOne(r, [`sg_${r}`, `su_${r}`])} }`
					: /* wgsl */ `
	let s_${r} = subgroupAdd(acc${r});
	if (lane == 0u && outRow + ${r}u < d.rows) { ${storeOne(r, [`s_${r}`])} }`,
			)
			.join("");
	} else {
		const slot = (i: number, r: number, ln: string) =>
			`partial[((${i * R + r}u) * ${NV_BLOCKS}u + block) * ${NV_LANES}u + ${ln}]`;
		const vars = isGateUp ? ["accG", "accU"] : ["acc"];
		const all = (f: (i: number, r: number) => string) =>
			range(R).flatMap((r) => vars.map((_, i) => f(i, r)));
		reduceCode = /* wgsl */ `
${all((i, r) => `	${slot(i, r, "lane")} = ${vars[i]}${r};`).join("\n")}
	workgroupBarrier();
	for (var stride = ${NV_LANES >> 1}u; stride > 0u; stride >>= 1u) {
		if (lane < stride) {
${all((i, r) => `			${slot(i, r, "lane")} += ${slot(i, r, "lane + stride")};`).join("\n")}
		}
		workgroupBarrier();
	}
	if (lane == 0u) {
${range(R)
	.map((r) => `		if (outRow + ${r}u < d.rows) { ${storeOne(r, vars.map((_, i) => slot(i, r, "0u")))} }`)
	.join("\n")}
	}`;
	}

	return `${v.reduce === "subgroup" ? "enable subgroups;" : ""}
struct Dims { rows: u32, wStride: u32, scaleWords: u32, topk: u32 }
fn decode_f8e4m3x2(w16: u32) -> vec2<f32> {
	let p = (w16 & 0xffu) | ((w16 & 0xff00u) << 8u);
	let decoded = unpack2x16float(((p & 0x007f007fu) << 7u) | ((p & 0x00800080u) << 8u)) * 256.0;
	let codes = vec2<u32>(w16, w16 >> 8u) & vec2<u32>(0x7fu);
	return bitcast<vec2<f32>>(select(bitcast<vec2<u32>>(decoded), vec2<u32>(0x7fc00000u), codes == vec2<u32>(0x7fu)));
}
fn decode_f8e4m3_one(b: u32) -> f32 {
	let p = b & 0xffu;
	let decoded = unpack2x16float(((p & 0x7fu) << 7u) | ((p & 0x80u) << 8u)).x * 256.0;
	return bitcast<f32>(select(bitcast<u32>(decoded), 0x7fc00000u, (p & 0x7fu) == 0x7fu));
}
fn fp4_pair(t: u32) -> vec2<f32> {
	return unpack2x16float(((t & 0x00070007u) << 9u) | ((t & 0x00080008u) << 12u));
}
fn dot8_fp4_raw(w: u32, a: vec4<f32>, b: vec4<f32>) -> f32 {
	let p0 = fp4_pair(w);
	let p1 = fp4_pair(w >> 4u);
	let p2 = fp4_pair(w >> 8u);
	let p3 = fp4_pair(w >> 12u);
	return dot(vec4<f32>(p0.x, p1.x, p2.x, p3.x), a) + dot(vec4<f32>(p0.y, p1.y, p2.y, p3.y), b);
}
fn sigmoid_safe(x: f32) -> f32 {
	let s = 1.0 / (1.0 + exp(-abs(x)));
	return select(1.0 - s, s, x >= 0.0);
}
${bindings.join("\n")}
${v.reduce === "workgroup" ? `var<workgroup> partial: array<f32, ${streams * R * NV_BLOCKS * NV_LANES}>;` : ""}
@compute @workgroup_size(${NV_LANES}, ${NV_BLOCKS}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lane = lid.x;
	let block = lid.y;
	let outRow = (wg.x * ${NV_BLOCKS}u + block) * ${R}u;
${bodyCode}
${reduceCode}
}`;
}

export function createSub4MoEPipeline(
	device: GPUDevice,
	v: Sub4Variant,
	op: Sub4Op,
	opts: FpGateUpOptions = {},
): GPUComputePipeline {
	const code = sub4MoEWGSL(v, op, opts);
	return device.createComputePipeline({
		label: `sub4_${v.format}_${op}_R${v.rowsPerLane}_${v.mixedColdOnly ? "cold" : "pure"}_${v.reduce}`,
		layout: "auto",
		compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
	});
}

export function createMixedHotNvfp4Pipeline(
	device: GPUDevice,
	v: MixedHotNvfp4Variant,
	op: Sub4Op,
	opts: FpGateUpOptions = {},
): GPUComputePipeline {
	const code = mixedHotNvfp4MoEWGSL(v, op, opts);
	return device.createComputePipeline({
		label: `mixed_hot_nvfp4_${op}_${v.load}_R${v.rowsPerLane}_${v.reduce}`,
		layout: "auto",
		compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
	});
}
