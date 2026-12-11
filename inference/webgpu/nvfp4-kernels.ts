// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Native NVFP4 & MXFP8 WebGPU decode and MoE kernels reading thinkingmachines/Inkling-2-Mini's
// raw safetensors expert layouts directly (zero repacking, zero XSum pass, exact SiTU raw-gate sigmoid):
//
//   Formats:
//     nvfp4: FP4 E2M1 packed nibbles (u8, group 16) + FP8 E4M3fn block scales (u8) + f32 per-expert scale.
//            Used by physical layers 0..19 (44 of Inkling 2 Mini's 48 logical layer visits).
//     mxfp8: FP8 E4M3fn weights (u8, group 32) + OCP MX UE8M0 power-of-2 block scales (u8).
//            Used by physical layers 20..23 (4 of Inkling 2 Mini's 48 logical layer visits).
//
//   Ops:
//     matvec / matvecAdd:  y = W·x  or  y += W·x  (single expert / dense matrix, expert 0)
//     expertGateUp:        act[r, n] = SiTU(W_gate[ids[r], n]·x, W_up[ids[r], n]·x)
//                          2D dispatch (workgroupsFor(inter, v), topK) — zero cross-expert divergence!
//     expertDown:          y[n] += Σ_r gates[r] · (W_down[ids[r], n] · act[r])
//                          1D dispatch (workgroupsFor(hidden, v), 1) — residual add folded in!

import type { Reduction } from "./kernels.ts";

export type FpFormat = "nvfp4" | "mxfp8";
export type FpDecodeOp = "matvec" | "matvecAdd" | "expertGateUp" | "expertDown";

export interface FpVariant {
	format: FpFormat;
	/** NVFP4: "vec4" = 32 weights (2 blocks) per lane/iter, "vec2" = 16 weights (1 block). MXFP8: "vec4" = 16 weights, "vec2" = 8 weights. */
	load: "vec2" | "vec4";
	/** Output rows per 32-lane row-block (1, 2, or 4). */
	rowsPerLane: 1 | 2 | 4;
	reduce: Reduction;
	/**
	 * How FP4/FP8 weights become f32 (default "f16bits"). "f16bits" places the code bits into fp16 bit positions and
	 * converts two at a time with unpack2x16float (exact weights, about half the ALU work; sums may round in a
	 * different order). "alu" is the original per-element bit decode, kept for A/B measurement.
	 */
	decode?: "f16bits" | "alu";
}

export interface FpGateUpOptions {
	/** Inkling 2 Mini SiTU softcaps: linear gate = gateCap*tanh(g/gateCap), raw g enters sigmoid, up = upCap*tanh(u/upCap). 0 = uncapped. */
	gateCap?: number;
	upCap?: number;
}

const LANES = 32;
const BLOCKS = 4;

export function fpRowsPerWorkgroup(v: Pick<FpVariant, "rowsPerLane">): number {
	return BLOCKS * v.rowsPerLane;
}

export function fpWorkgroupsFor(rows: number, v: Pick<FpVariant, "rowsPerLane">): number {
	if (!Number.isSafeInteger(rows) || rows < 1) {
		throw new RangeError(`fpWorkgroupsFor rows (${rows}) must be a positive integer`);
	}
	return Math.ceil(rows / fpRowsPerWorkgroup(v));
}

/**
 * Uniform Dims (16 bytes):
 *   rows:            output rows per expert (inter for expertGateUp; hidden for matvec/matvecAdd/expertDown)
 *   wStride:         weight elements per row in the shader's storage type (vec4<u32> or vec2<u32>)
 *   scaleWordsPerRow: u32 words of block scales per row (NVFP4: cols/64; MXFP8: cols/128)
 *   topK:            routed experts per token (unused for matvec/matvecAdd)
 */
export function fpDims(format: FpFormat, load: "vec2" | "vec4", rows: number, cols: number, topK = 0): Uint32Array {
	if (format !== "nvfp4" && format !== "mxfp8") throw new RangeError(`Unknown FP format: ${String(format)}`);
	if (load !== "vec2" && load !== "vec4") throw new RangeError(`Unknown FP load width: ${String(load)}`);
	if (!Number.isSafeInteger(rows) || rows < 1 || rows > 0xffffffff) {
		throw new RangeError(`fpDims rows (${rows}) must be a positive u32`);
	}
	if (!Number.isSafeInteger(cols) || cols < 1 || cols > 0xffffffff) {
		throw new RangeError(`fpDims cols (${cols}) must be a positive u32`);
	}
	if (!Number.isSafeInteger(topK) || topK < 0 || topK > 0xffffffff) {
		throw new RangeError(`fpDims topK (${topK}) must be a non-negative u32`);
	}
	const bytesPerWeightVec = load === "vec4" ? 16 : 8;
	const rowBytes = format === "nvfp4" ? cols / 2 : cols;
	const scaleBytes = format === "nvfp4" ? cols / 16 : cols / 32;
	if (rowBytes % bytesPerWeightVec !== 0) {
		throw new RangeError(`${format}/${load} requires rowBytes (${rowBytes}) divisible by ${bytesPerWeightVec}`);
	}
	if (scaleBytes % 4 !== 0) {
		throw new RangeError(`${format} requires scaleBytes (${scaleBytes}) divisible by 4 (cols=${cols})`);
	}
	return new Uint32Array([rows, rowBytes / bytesPerWeightVec, scaleBytes / 4, topK]);
}

const range = (n: number) => Array.from({ length: n }, (_, i) => i);

/** Exact branchless SIMD FP4 E2M1, FP8 E4M3fn (scalar & vec4), and UE8M0 decoders — zero LUT register pressure. */
const COMMON_FP_WGSL = /* wgsl */ `
struct Dims { rows: u32, wStride: u32, scaleWords: u32, topk: u32 }

fn decode_fp4x4(nib: vec4<u32>) -> vec4<f32> {
	let sign = (nib & vec4<u32>(8u)) << vec4<u32>(28u);
	let m = nib & vec4<u32>(7u);
	let norm = (m + vec4<u32>(252u)) << vec4<u32>(22u);
	let small = select(vec4<u32>(0x3f000000u), vec4<u32>(0u), m == vec4<u32>(0u));
	return bitcast<vec4<f32>>(sign | select(norm, small, m < vec4<u32>(2u)));
}

fn decode_f8e4m3(b: u32) -> f32 {
	let v = b & 0x7fu;
	return unpack2x16float(
		(v << 7u) |
		(((v + 1u) >> 7u) << 14u) |
		((b & 0x80u) << 8u)
	).x * 256.0;
}

fn decode_ue8m0(b: u32) -> f32 {
	let bits = select(b << 23u, 0x00400000u, b == 0u);
	return bitcast<f32>(select(bits, 0x7fc00000u, b == 0xffu));
}

fn sigmoid_safe(x: f32) -> f32 {
	let s = 1.0 / (1.0 + exp(-abs(x)));
	return select(1.0 - s, s, x >= 0.0);
}
`;

/** FP8x4 and FP4x8 dot helpers, selected by FpVariant.decode. Both decode every weight exactly. */
const DECODE_F16BITS_WGSL = /* wgsl */ `
fn decode_f8e4m3x4(w: u32) -> vec4<f32> {
	// E4M3 byte (s eeee mmm) -> f16 bits (s 0eeee mmm0000000): same value scaled by 2^-8 (subnormals included),
	// converted two at a time by unpack2x16float. Bytes 0,2 come from w and bytes 1,3 from w >> 8. Exact.
	let lo = unpack2x16float(
		((w & 0x007f007fu) << 7u) |
		((((w & 0x007f007fu) + 0x00010001u) & 0x00800080u) << 7u) |
		((w & 0x00800080u) << 8u)
	);
	let w8 = w >> 8u;
	let hi = unpack2x16float(
		((w8 & 0x007f007fu) << 7u) |
		((((w8 & 0x007f007fu) + 0x00010001u) & 0x00800080u) << 7u) |
		((w8 & 0x00800080u) << 8u)
	);
	return vec4<f32>(lo.x, hi.x, lo.y, hi.y) * 256.0;
}

fn fp4_pair(t: u32) -> vec2<f32> {
	// Nibbles at bits 0-3 and 16-19 of t: E2M1 (s e1 e0 m) -> f16 bits (s 000 e1e0 m 000000000), the same value
	// scaled by 2^-14 (subnormal m=1 included). unpack2x16float converts both halves at once. Exact.
	return unpack2x16float(((t & 0x00070007u) << 9u) | ((t & 0x00080008u) << 12u));
}

fn dot8_fp4(w: u32, a: vec4<f32>, b: vec4<f32>) -> f32 {
	// Pairs (n0,n4), (n1,n5), (n2,n6), (n3,n7). Every decoded weight is exact and the 2^14 fix-up is a power of two,
	// so this matches decoding each nibble to f32 first up to f32 summation order, at about half the ALU work.
	let p0 = fp4_pair(w);
	let p1 = fp4_pair(w >> 4u);
	let p2 = fp4_pair(w >> 8u);
	let p3 = fp4_pair(w >> 12u);
	return (dot(vec4<f32>(p0.x, p1.x, p2.x, p3.x), a) + dot(vec4<f32>(p0.y, p1.y, p2.y, p3.y), b)) * 16384.0;
}
`;

const DECODE_ALU_WGSL = /* wgsl */ `
fn decode_f8e4m3x4(w: u32) -> vec4<f32> {
	let b = vec4<u32>(w, w >> 8u, w >> 16u, w >> 24u) & vec4<u32>(0xffu);
	let sign = (b & vec4<u32>(0x80u)) << vec4<u32>(24u);
	let exp = (b >> vec4<u32>(3u)) & vec4<u32>(0x0fu);
	let mant = b & vec4<u32>(0x07u);
	let normal = bitcast<vec4<f32>>(sign | ((exp + vec4<u32>(120u)) << vec4<u32>(23u)) | (mant << vec4<u32>(20u)));
	let sub = bitcast<vec4<f32>>(sign | bitcast<vec4<u32>>(vec4<f32>(mant) * 0.001953125));
	let decoded = select(normal, sub, exp == vec4<u32>(0u));
	return select(
		decoded,
		bitcast<vec4<f32>>(sign | vec4<u32>(0x7fc00000u)),
		(b & vec4<u32>(0x7fu)) == vec4<u32>(0x7fu),
	);
}

fn dot8_fp4(w: u32, a: vec4<f32>, b: vec4<f32>) -> f32 {
	let lo = decode_fp4x4(vec4<u32>(w, w >> 4u, w >> 8u, w >> 12u) & vec4<u32>(15u));
	let hi = decode_fp4x4(vec4<u32>(w >> 16u, w >> 20u, w >> 24u, w >> 28u) & vec4<u32>(15u));
	return dot(lo, a) + dot(hi, b);
}
`;

function innerLoopNVFP4(v: FpVariant, isGateUp: boolean): string {
	const R = v.rowsPerLane;
	const streams: [string, string][] = isGateUp ? [["accG", "rowG"], ["accU", "rowU"]] : [["acc", "row"]];
	if (v.load === "vec4") {
		// 1 vec4<u32> = 16 bytes = 32 FP4 weights = 2 consecutive block-16 scales (2 bytes in S)
		return /* wgsl */ `
		for (var idx = lane; idx < d.wStride; idx += ${LANES}u) {
			let xb = xOff + idx * 8u;
			let x0 = X[xb];      let x1 = X[xb + 1u]; let x2 = X[xb + 2u]; let x3 = X[xb + 3u];
			let x4 = X[xb + 4u]; let x5 = X[xb + 5u]; let x6 = X[xb + 6u]; let x7 = X[xb + 7u];
			let sw = idx >> 1u;
			let sh0 = (idx & 1u) * 16u;
${range(R).flatMap((r) => streams.map(([acc, row]) => /* wgsl */ `			{
				let w = W[${row}${r} * d.wStride + idx];
				let sp = S[${row}${r} * d.scaleWords + sw];
				let s0 = decode_f8e4m3((sp >> sh0) & 0xffu);
				let s1 = decode_f8e4m3((sp >> (sh0 + 8u)) & 0xffu);
				let q0 = dot8_fp4(w.x, x0, x1) + dot8_fp4(w.y, x2, x3);
				let q1 = dot8_fp4(w.z, x4, x5) + dot8_fp4(w.w, x6, x7);
				${acc}${r} += s0 * q0 + s1 * q1;
			}`)).join("\n")}
		}`;
	}
	// vec2<u32> = 8 bytes = 16 FP4 weights = 1 block-16 scale (1 byte in S)
	return /* wgsl */ `
		for (var idx = lane; idx < d.wStride; idx += ${LANES}u) {
			let xb = xOff + idx * 4u;
			let x0 = X[xb]; let x1 = X[xb + 1u]; let x2 = X[xb + 2u]; let x3 = X[xb + 3u];
			let sw = idx >> 2u;
			let sh = (idx & 3u) * 8u;
${range(R).flatMap((r) => streams.map(([acc, row]) => /* wgsl */ `			{
				let w = W[${row}${r} * d.wStride + idx];
				let s0 = decode_f8e4m3((S[${row}${r} * d.scaleWords + sw] >> sh) & 0xffu);
				${acc}${r} += s0 * (dot8_fp4(w.x, x0, x1) + dot8_fp4(w.y, x2, x3));
			}`)).join("\n")}
		}`;
}

function innerLoopMXFP8(v: FpVariant, isGateUp: boolean): string {
	const R = v.rowsPerLane;
	const streams: [string, string][] = isGateUp ? [["accG", "rowG"], ["accU", "rowU"]] : [["acc", "row"]];
	if (v.load === "vec4") {
		// 1 vec4<u32> = 16 bytes = 16 FP8 weights = half of one block-32 UE8M0 scale
		return /* wgsl */ `
		for (var idx = lane; idx < d.wStride; idx += ${LANES}u) {
			let xb = xOff + idx * 4u;
			let x0 = X[xb]; let x1 = X[xb + 1u]; let x2 = X[xb + 2u]; let x3 = X[xb + 3u];
			let blk = idx >> 1u;
			let sw = blk >> 2u;
			let sh = (blk & 3u) * 8u;
${range(R).flatMap((r) => streams.map(([acc, row]) => /* wgsl */ `			{
				let w = W[${row}${r} * d.wStride + idx];
				let sc = decode_ue8m0((S[${row}${r} * d.scaleWords + sw] >> sh) & 0xffu);
				let q = dot(decode_f8e4m3x4(w.x), x0) + dot(decode_f8e4m3x4(w.y), x1)
				      + dot(decode_f8e4m3x4(w.z), x2) + dot(decode_f8e4m3x4(w.w), x3);
				${acc}${r} += sc * q;
			}`)).join("\n")}
		}`;
	}
	// vec2<u32> = 8 bytes = 8 FP8 weights = quarter of one block-32 UE8M0 scale
	return /* wgsl */ `
		for (var idx = lane; idx < d.wStride; idx += ${LANES}u) {
			let xb = xOff + idx * 2u;
			let x0 = X[xb]; let x1 = X[xb + 1u];
			let blk = idx >> 2u;
			let sw = blk >> 2u;
			let sh = (blk & 3u) * 8u;
${range(R).flatMap((r) => streams.map(([acc, row]) => /* wgsl */ `			{
				let w = W[${row}${r} * d.wStride + idx];
				let sc = decode_ue8m0((S[${row}${r} * d.scaleWords + sw] >> sh) & 0xffu);
				${acc}${r} += sc * (dot(decode_f8e4m3x4(w.x), x0) + dot(decode_f8e4m3x4(w.y), x1));
			}`)).join("\n")}
		}`;
}

const softcapExpr = (x: string, c: number) => {
	if (!Number.isFinite(c) || c < 0) throw new RangeError(`softcap (${c}) must be finite and >= 0`);
	return c > 0 ? `(${c.toFixed(6)} * tanh(clamp(${x} / ${c.toFixed(6)}, -20.0, 20.0)))` : x;
};

function situStore(outIdx: string, g: string, u: string, opts: FpGateUpOptions): string {
	const gCap = opts.gateCap ?? 4.0;
	const uCap = opts.upCap ?? 25.0;
	return `Y[${outIdx}] = ${softcapExpr(g, gCap)} * sigmoid_safe(${g}) * ${softcapExpr(u, uCap)};`;
}

/**
 * Generate WGSL shader for one (FpVariant, FpDecodeOp).
 * Bindings:
 *   0: W (array<vec4<u32>> or array<vec2<u32>>) — raw safetensors weight bytes
 *   1: S (array<u32>)                           — raw safetensors scale bytes
 *   2: X (array<vec4<f32>>)                     — input vector(s)
 *   3: Y (array<f32>, read_write)               — output vector
 *   4: d (uniform Dims)
 *   5 (nvfp4 only): expertScales (array<f32>)   — amax[e] / 2688.0
 *   6 (expertGateUp, expertDown): ids (array<u32>)
 *   7 (expertDown only): gates (array<f32>)
 */
export function fpDecodeWGSL(v: FpVariant, op: FpDecodeOp, opts: FpGateUpOptions = {}): string {
	const R = v.rowsPerLane;
	const isNV = v.format === "nvfp4";
	const isGateUp = op === "expertGateUp";
	const wType = v.load === "vec4" ? "vec4<u32>" : "vec2<u32>";
	const xVec4PerW = isNV ? (v.load === "vec4" ? 8 : 4) : (v.load === "vec4" ? 4 : 2);
	const streams = isGateUp ? 2 : 1;

	const bindings = [
		`@group(0) @binding(0) var<storage, read> W: array<${wType}>;`,
		`@group(0) @binding(1) var<storage, read> S: array<u32>;`,
		`@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;`,
		`@group(0) @binding(3) var<storage, read_write> Y: array<f32>;`,
		`@group(0) @binding(4) var<uniform> d: Dims;`,
	];
	if (isNV) bindings.push(`@group(0) @binding(5) var<storage, read> expertScales: array<f32>;`);
	if (op === "expertGateUp" || op === "expertDown") {
		bindings.push(`@group(0) @binding(6) var<storage, read> ids: array<u32>;`);
	}
	if (op === "expertDown") {
		bindings.push(`@group(0) @binding(7) var<storage, read> gates: array<f32>;`);
	}

	const loopCode = isNV ? innerLoopNVFP4(v, isGateUp) : innerLoopMXFP8(v, isGateUp);

	let bodyCode = "";
	if (op === "matvec" || op === "matvecAdd") {
		bodyCode = /* wgsl */ `
	let xOff = 0u;
	${isNV ? "let gscale = expertScales[0];" : ""}
${range(R).map((r) => `	let row${r} = min(outRow + ${r}u, d.rows - 1u); var acc${r} = 0.0;`).join("\n")}
	${loopCode}
${isNV ? range(R).map((r) => `	acc${r} *= gscale;`).join("\n") : ""}`;
	} else if (op === "expertGateUp") {
		bodyCode = /* wgsl */ `
	let route = wg.y;
	let expert = ids[route];
	let xOff = 0u;
	${isNV ? "let gscale = expertScales[expert];" : ""}
	let baseRow = expert * 2u * d.rows;
${range(R).map((r) => `	let rClamped${r} = min(outRow + ${r}u, d.rows - 1u); let rowG${r} = baseRow + 2u * rClamped${r}; let rowU${r} = rowG${r} + 1u; var accG${r} = 0.0; var accU${r} = 0.0;`).join("\n")}
	${loopCode}
${isNV ? range(R).map((r) => `	accG${r} *= gscale; accU${r} *= gscale;`).join("\n") : ""}`;
	} else {
		// expertDown: accumulate weighted per-expert dot products across topK routes
		bodyCode = /* wgsl */ `
${range(R).map((r) => `	var total${r} = 0.0;`).join("\n")}
	for (var j = 0u; j < d.topk; j++) {
		let expert = ids[j];
		let factor = gates[j]${isNV ? " * expertScales[expert]" : ""};
		let xOff = j * d.wStride * ${xVec4PerW}u;
		let baseRow = expert * d.rows;
${range(R).map((r) => `		let row${r} = baseRow + min(outRow + ${r}u, d.rows - 1u); var acc${r} = 0.0;`).join("\n")}
		${loopCode}
${range(R).map((r) => `		total${r} += factor * acc${r};`).join("\n")}
	}
${range(R).map((r) => `	let acc${r} = total${r};`).join("\n")}`;
	}

	const storeOne = (r: number, vals: string[]) => {
		if (op === "matvec") return `Y[outRow + ${r}u] = ${vals[0]};`;
		if (op === "matvecAdd" || op === "expertDown") return `Y[outRow + ${r}u] = Y[outRow + ${r}u] + ${vals[0]};`;
		return situStore(`route * d.rows + outRow + ${r}u`, vals[0]!, vals[1]!, opts);
	};

	const useSubgroups = v.reduce === "subgroup";
	const subgroupReduce = useSubgroups
		? range(R).map((r) => {
			if (isGateUp) {
				return /* wgsl */ `
	let sg_${r} = subgroupAdd(accG${r});
	let su_${r} = subgroupAdd(accU${r});
	if (lane == 0u && outRow + ${r}u < d.rows) { ${storeOne(r, [`sg_${r}`, `su_${r}`])} }`;
			}
			return /* wgsl */ `
	let s_${r} = subgroupAdd(acc${r});
	if (lane == 0u && outRow + ${r}u < d.rows) { ${storeOne(r, [`s_${r}`])} }`;
		}).join("")
		: "";
	const slot = (i: number, r: number, ln: string) => `partial[((${i * R + r}u) * ${BLOCKS}u + block) * ${LANES}u + ${ln}]`;
	const vars = isGateUp ? ["accG", "accU"] : ["acc"];
	const all = (f: (i: number, r: number) => string) => range(R).flatMap((r) => vars.map((_, i) => f(i, r)));
	const workgroupReduce = /* wgsl */ `
${all((i, r) => `	${slot(i, r, "lane")} = ${vars[i]}${r};`).join("\n")}
	workgroupBarrier();
	for (var stride = ${LANES / 2}u; stride > 0u; stride >>= 1u) {
		if (lane < stride) {
${all((i, r) => `			${slot(i, r, "lane")} += ${slot(i, r, "lane + stride")};`).join("\n")}
		}
		workgroupBarrier();
	}
	if (lane == 0u) {
${range(R).map((r) => `		if (outRow + ${r}u < d.rows) { ${storeOne(r, vars.map((_, i) => slot(i, r, "0u")))} }`).join("\n")}
	}`;
	const sgHeader = useSubgroups
		? "enable subgroups;\nrequires subgroup_id;\n"
		: "\n";
	const sgInputs = useSubgroups
		? ", @builtin(subgroup_id) sgBlock: u32, @builtin(subgroup_invocation_id) sgLane: u32, @builtin(subgroup_size) sgSize: u32, @builtin(num_subgroups) sgCount: u32"
		: "";
	// A reported subgroup size is a maximum. The count proves that all 128
	// invocations fill four groups; otherwise local IDs partition the full dot.
	const rowMapping = useSubgroups
		? `	let fullSubgroups = sgSize == ${LANES}u && sgCount == ${BLOCKS}u;
	let lane = select(lid.x, sgLane, fullSubgroups);
	let block = select(lid.y, sgBlock, fullSubgroups);`
		: `	let lane = lid.x;
	let block = lid.y;`;
	const reduceCode = useSubgroups
		? `	if (fullSubgroups) {
${subgroupReduce}
		return;
	}
${workgroupReduce}`
		: workgroupReduce;

	return `${sgHeader}${COMMON_FP_WGSL}
${v.decode === "alu" ? DECODE_ALU_WGSL : DECODE_F16BITS_WGSL}
${bindings.join("\n")}
var<workgroup> partial: array<f32, ${streams * R * BLOCKS * LANES}>;
@compute @workgroup_size(${LANES}, ${BLOCKS}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${sgInputs}) {
${rowMapping}
	let outRow = (wg.x * ${BLOCKS}u + block) * ${R}u;
${bodyCode}
${reduceCode}
}`;
}

/** Subgroup row reduce is valid only for a locked 32-lane subgroup named by subgroup_id. */
function fpVariantForDevice(device: GPUDevice, v: FpVariant): FpVariant {
	if (v.reduce !== "subgroup") return v;
	const info = (
		device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }
	).adapterInfo;
	const hasSubgroupId = globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("subgroup_id") ?? false;
	const locked32 = device.features.has("subgroups") && hasSubgroupId &&
		info?.subgroupMinSize === LANES && info?.subgroupMaxSize === LANES;
	return locked32 ? v : { ...v, reduce: "workgroup" };
}

export function createFpDecodePipeline(
	device: GPUDevice,
	v: FpVariant,
	op: FpDecodeOp,
	opts: FpGateUpOptions = {},
): GPUComputePipeline {
	const resolved = fpVariantForDevice(device, v);
	const code = fpDecodeWGSL(resolved, op, opts);
	return device.createComputePipeline({
		label: `${resolved.format}_${op}_${resolved.load}_R${resolved.rowsPerLane}_${resolved.reduce}_${resolved.decode ?? "f16bits"}`,
		layout: "auto",
		compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
	});
}

export function createFpDecodePipelineAsync(
	device: GPUDevice,
	v: FpVariant,
	op: FpDecodeOp,
	opts: FpGateUpOptions = {},
): Promise<GPUComputePipeline> {
	const resolved = fpVariantForDevice(device, v);
	const code = fpDecodeWGSL(resolved, op, opts);
	return device.createComputePipelineAsync({
		label: `${resolved.format}_${op}_${resolved.load}_R${resolved.rowsPerLane}_${resolved.reduce}_${resolved.decode ?? "f16bits"}`,
		layout: "auto",
		compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
	});
}
