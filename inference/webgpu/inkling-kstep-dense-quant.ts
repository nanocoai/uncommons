// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Batched K=1..8 (and multi-tile T-token prefill) Q8_G64 & Q6_G64 dense GEMM kernels
// for Inkling 2 Mini speculative target-verify and chunked prefill.
//
// Architecture (zero-barrier 16x8 4-weight-streamed GEMM, 0 B shared memory on subgroup path):
//   - Consumes the exact Q8Data/Q8Meta and Q6Lo4/Q6Hi2/Q6Meta GPU buffers produced by
//     `inkling-dense-quant.ts` with zero extra VRAM copies:
//       Y[k * outStride + outOffset + r] = dot(W[rowOffset + r, :], X[k * xStride + :])
//   - 16 lanes per row x 16 weights per lane = 256 weights/iter (9.0 exact full-warp iters
//     for cols=2304, 12.0 for cols=3072) using 128-bit vec4<u32> loads for Q8_G64 and
//     16-weight (vec2<u32> lo4 + u32 hi2) chunks for Q6_G64.
//   - Streams 4 weights (1 vec4<f32>) per row at a time across all tileK tokens with zero
//     workgroup barriers and zero shared memory on the subgroup path (16-28 live float regs).
//     tileK=8 reads weights once for K=8 but is slower on Apple Metal-3; the default tileK=4
//     reads each weight once per 4 tokens (twice at K=8).
//   - The 16-lane shuffle reduction assumes subgroups of >= 16 lanes (Apple: 32); use
//     `forceWorkgroup` on devices with smaller subgroups.
//   - Supports row-sliced INKLING_FUSED_QKV_SLICES, 200,058 x 2304 lm_head (2D row tiling),
//     epilogues ("none" | "add" | "softcap"), subgroupShuffleXor & workgroup fallback,
//     and <= 5 storage buffers per stage.

import { LOGIT_SOFTCAP, type Bf16Epilogue } from "./bf16-dense.ts";
import {
	DENSE_QUANT_GROUP,
	referenceQ6G64Matvec,
	referenceQ8G64Matvec,
	validateDenseShape,
	type DenseQuantFormat,
	type Q6G64CpuTensor,
	type Q8G64CpuTensor,
} from "./inkling-dense-quant.ts";

export const KSTEP_DQ_LANES_PER_ROW = 16;
export const KSTEP_DQ_ROW_GROUPS_PER_WG = 8; // @workgroup_size(16, 8, 1) = 128 threads
export const KSTEP_DQ_MAX_TILE_K = 8;
export const KSTEP_DQ_ROW_WG_X_MAX = 65535;
export const KSTEP_DQ_DEFAULT_Q8_ROWS_PER_GROUP: KStepDenseQuantRowsPerGroup = 1; // 8 rows/WG (empirical Metal-3 winner)
export const KSTEP_DQ_DEFAULT_Q6_ROWS_PER_GROUP: KStepDenseQuantRowsPerGroup = 1; // 8 rows/WG (empirical Metal-3 winner)
export const KSTEP_DQ_DEFAULT_TILE_K: KStepDenseQuantTileK = 4; // empirical Metal-3 winner (zero spill)

export type KStepDenseQuantTileK = 4 | 8;
export type KStepDenseQuantRowsPerGroup = 1 | 2;

export interface KStepDenseQuantConfig {
	rows: number;
	cols: number;
	numTokens: number;
	rowOffset?: number;
	outOffset?: number;
	outStride?: number;
	xStride?: number;
	softcap?: number;
}

function assertU32(val: number, name: string, min = 0): void {
	if (!Number.isSafeInteger(val) || val < min || val > 0xffffffff) {
		throw new RangeError(`${name} (${val}) must be an integer in [${min}, 0xffffffff]`);
	}
}

export function validateKStepDenseQuantConfig(cfg: KStepDenseQuantConfig): {
	rows: number;
	cols: number;
	numTokens: number;
	rowOffset: number;
	outOffset: number;
	outStride: number;
	xStride: number;
	softcap: number;
} {
	validateDenseShape(cfg.rows, cfg.cols);
	assertU32(cfg.numTokens, "numTokens", 1);
	const rowOffset = cfg.rowOffset ?? 0;
	const outOffset = cfg.outOffset ?? 0;
	const outStride = cfg.outStride ?? outOffset + cfg.rows;
	const xStride = cfg.xStride ?? cfg.cols;
	const softcap = cfg.softcap ?? 0.0;

	assertU32(rowOffset, "rowOffset", 0);
	assertU32(outOffset, "outOffset", 0);
	assertU32(outStride, "outStride", 1);
	assertU32(xStride, "xStride", DENSE_QUANT_GROUP);

	if ((rowOffset + cfg.rows) * cfg.cols > 0x100000000) {
		throw new RangeError("Dense weight row span exceeds u32 element indices");
	}
	if (outStride < outOffset + cfg.rows) {
		throw new RangeError(`outStride (${outStride}) must be >= outOffset + rows (${outOffset + cfg.rows})`);
	}
	if (cfg.numTokens * outStride > 0x100000000) {
		throw new RangeError("Output buffer span (numTokens * outStride) exceeds u32 indices");
	}
	if (xStride < cfg.cols || xStride % 4 !== 0) {
		throw new RangeError(`xStride (${xStride}) must be >= cols (${cfg.cols}) and a multiple of 4`);
	}
	if (cfg.numTokens * xStride > 0x100000000) {
		throw new RangeError("Input buffer span (numTokens * xStride) exceeds u32 indices");
	}
	const softcapF32 = Math.fround(softcap);
	if (!Number.isFinite(softcapF32) || softcap < 0 || (softcap > 0 && softcapF32 === 0)) {
		throw new RangeError(`softcap (${softcap}) must be a finite nonnegative f32`);
	}
	return {
		rows: cfg.rows,
		cols: cfg.cols,
		numTokens: cfg.numTokens,
		rowOffset,
		outOffset,
		outStride,
		xStride,
		softcap,
	};
}

/** Packs 32-byte uniform buffer for batched K-step Q8_G64 / Q6_G64 dense GEMM. */
export function kstepDenseQuantParams(cfg: KStepDenseQuantConfig): ArrayBuffer {
	const v = validateKStepDenseQuantConfig(cfg);
	const ab = new ArrayBuffer(32);
	new Uint32Array(ab, 0, 7).set([
		v.rows,
		v.cols,
		v.numTokens,
		v.rowOffset,
		v.outOffset,
		v.outStride,
		v.xStride,
	]);
	new Float32Array(ab, 28, 1)[0] = v.softcap;
	return ab;
}

export function kstepDenseQuantRowsPerWg(rowsPerGroup: KStepDenseQuantRowsPerGroup): number {
	if (rowsPerGroup !== 1 && rowsPerGroup !== 2) {
		throw new RangeError(`rowsPerGroup must be 1 or 2 (got ${rowsPerGroup})`);
	}
	return KSTEP_DQ_ROW_GROUPS_PER_WG * rowsPerGroup;
}

/**
 * Computes WebGPU 3D dispatch [wgX, wgY, wgZ]:
 *   wgX, wgZ cover rows via `wgRow = wg.z * 65535 + wg.x` (supports 200,058+ lm_head in 1D wgX)
 *   wgY covers token tiles `ceil(numTokens / tileK)` (1 for K<=tileK; >1 for chunked prefill).
 */
export function kstepDenseQuantDispatch(
	rows: number,
	numTokens: number,
	tileK: KStepDenseQuantTileK = KSTEP_DQ_DEFAULT_TILE_K,
	rowsPerGroup: KStepDenseQuantRowsPerGroup = KSTEP_DQ_DEFAULT_Q8_ROWS_PER_GROUP,
): [number, number, number] {
	assertU32(rows, "rows", 1);
	assertU32(numTokens, "numTokens", 1);
	if (tileK !== 4 && tileK !== 8) {
		throw new RangeError(`tileK must be 4 or 8 (got ${tileK})`);
	}
	const rowsPerWg = kstepDenseQuantRowsPerWg(rowsPerGroup);
	const totalRowWgs = Math.ceil(rows / rowsPerWg);
	const wgX = Math.min(totalRowWgs, KSTEP_DQ_ROW_WG_X_MAX);
	const wgZ = Math.ceil(totalRowWgs / KSTEP_DQ_ROW_WG_X_MAX);
	const wgY = Math.ceil(numTokens / tileK);
	if (wgX > 65535 || wgY > 65535 || wgZ > 65535) {
		throw new RangeError(`Dispatch [${wgX}, ${wgY}, ${wgZ}] exceeds WebGPU 65535 grid limit`);
	}
	return [wgX, wgY, wgZ];
}

// ------------------------------------------------------------------ Shared WGSL Helpers

function makeEpilogueStore(epilogue: Bf16Epilogue, rowVar: string, kIdx: number, valExpr: string): string {
	const tExpr = `tBase + ${kIdx}u`;
	const yIdx = `(${tExpr}) * p.outStride + p.outOffset + ${rowVar}`;
	if (epilogue === "add") {
		return `if (${rowVar} < p.rows && (${tExpr}) < p.numTokens) { Y[${yIdx}] = Y[${yIdx}] + ${valExpr}; }`;
	}
	if (epilogue === "softcap") {
		return `if (${rowVar} < p.rows && (${tExpr}) < p.numTokens) {
			let v = ${valExpr};
			Y[${yIdx}] = select(v, p.softcap * tanh(clamp(v / p.softcap, -20.0, 20.0)), p.softcap > 0.0);
		}`;
	}
	return `if (${rowVar} < p.rows && (${tExpr}) < p.numTokens) { Y[${yIdx}] = ${valExpr}; }`;
}

function make16LaneReduction(
	epilogue: Bf16Epilogue,
	rowsPerGroup: KStepDenseQuantRowsPerGroup,
	tileK: KStepDenseQuantTileK,
	useSubgroups: boolean,
): { wgDecl: string; reduceCode: string } {
	const rIdxs = rowsPerGroup === 1 ? [0] : [0, 1];
	const kIdxs = Array.from({ length: tileK }, (_, k) => k);
	if (useSubgroups) {
		const lines: string[] = [];
		for (const r of rIdxs) {
			for (const k of kIdxs) {
				lines.push(
					`	{
		var s = acc_${r}_${k};
		s += subgroupShuffleXor(s, 8u);
		s += subgroupShuffleXor(s, 4u);
		s += subgroupShuffleXor(s, 2u);
		s += subgroupShuffleXor(s, 1u);
		if (lx == 0u) { ${makeEpilogueStore(epilogue, `r${r}`, k, "s")} }
	}`,
				);
			}
		}
		return { wgDecl: "", reduceCode: lines.join("\n") };
	}
	const lines: string[] = ["	let rb = ly * 16u;"];
	for (const r of rIdxs) {
		for (const k of kIdxs) {
			lines.push(
				`	wgRed[rb + lx] = acc_${r}_${k};
	workgroupBarrier();
	if (lx < 8u) { wgRed[rb + lx] += wgRed[rb + lx + 8u]; } workgroupBarrier();
	if (lx < 4u) { wgRed[rb + lx] += wgRed[rb + lx + 4u]; } workgroupBarrier();
	if (lx < 2u) { wgRed[rb + lx] += wgRed[rb + lx + 2u]; } workgroupBarrier();
	if (lx == 0u) { ${makeEpilogueStore(epilogue, `r${r}`, k, "wgRed[rb] + wgRed[rb + 1u]")} }
	workgroupBarrier();`,
			);
		}
	}
	return { wgDecl: "var<workgroup> wgRed: array<f32, 128>;", reduceCode: lines.join("\n") };
}

function makeStreamedQuadDot(
	rIdxs: number[],
	kIdxs: number[],
	xSubOff: number,
	wExprs: (r: number) => string,
): string {
	const wDecls = rIdxs.map((r) => `			let w${r} = ${wExprs(r)};`).join("\n");
	const xOffExpr = xSubOff === 0 ? "xb" : `(xb + ${xSubOff}u)`;
	const kLines = kIdxs
		.map((k) => {
			const dots = rIdxs.map((r) => `				acc_${r}_${k} += dot(w${r}, xv);`).join("\n");
			return `			{
				let xv = X[tx${k} + ${xOffExpr}];
${dots}
			}`;
		})
		.join("\n");
	return `		{\n${wDecls}\n${kLines}\n		}`;
}

// ------------------------------------------------------------------ 1. Batched K-Step Q8_G64 GEMM

/**
 * Generates zero-barrier 16x8 4-weight-streamed batched K-step Q8_G64 dense GEMM WGSL.
 * Loads 16 weights via a 128-bit `vec4<u32>` read from `Q8Data` + 1 `u32` from `Q8Meta`,
 * streams 4 weights (1 vec4<f32>) at a time across all `tileK` tokens directly from L1-cached X
 * with zero barriers and minimal live registers.
 */
export function q8KStepGemmWGSL(
	epilogue: Bf16Epilogue = "none",
	tileK: KStepDenseQuantTileK = KSTEP_DQ_DEFAULT_TILE_K,
	useSubgroups = true,
	rowsPerGroup: KStepDenseQuantRowsPerGroup = KSTEP_DQ_DEFAULT_Q8_ROWS_PER_GROUP,
): string {
	kstepDenseQuantRowsPerWg(rowsPerGroup);
	if (tileK !== 4 && tileK !== 8) throw new RangeError(`tileK must be 4 or 8 (got ${tileK})`);
	const sgHeader = useSubgroups ? "enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n" : "";
	const { wgDecl, reduceCode } = make16LaneReduction(epilogue, rowsPerGroup, tileK, useSubgroups);
	const rowsPerWg = KSTEP_DQ_ROW_GROUPS_PER_WG * rowsPerGroup;
	const rIdxs = rowsPerGroup === 1 ? [0] : [0, 1];
	const kIdxs = Array.from({ length: tileK }, (_, k) => k);

	const rowDecls = rIdxs.map((r) => `	let r${r} = rowBase + ${r}u;`).join("\n");
	const wrDecls = rIdxs.map((r) => `	let wr${r} = p.rowOffset + min(r${r}, maxLocal);`).join("\n");
	const baseDecls = rIdxs
		.map((r) => `	let d${r} = wr${r} * chunksPerRow;\n	let m${r} = wr${r} * groupsPerRow;`)
		.join("\n");
	const txDecls = kIdxs
		.map((k) => `	let tx${k} = min(tBase + ${k}u, maxTok) * xVec4Stride;`)
		.join("\n");
	const accDecls = rIdxs
		.flatMap((r) => kIdxs.map((k) => `	var acc_${r}_${k} = 0.0;`))
		.join("\n");

	const rawLoads = rIdxs
		.map(
			(r) => `		let sb${r} = unpack2x16float(Q8Meta[m${r} + grp]);
		let q${r} = Q8Data[d${r} + idx];`,
		)
		.join("\n");

	const comps = ["x", "y", "z", "w"] as const;
	const quads = comps
		.map((c, qi) =>
			makeStreamedQuadDot(
				rIdxs,
				kIdxs,
				qi,
				(r) => `fma(unpack4x8unorm(q${r}.${c}), vec4<f32>(sb${r}.x), vec4<f32>(sb${r}.y))`,
			),
		)
		.join("\n");

	return /* wgsl */ `${sgHeader}struct KStepQuantParams {
	rows: u32,
	cols: u32,
	numTokens: u32,
	rowOffset: u32,
	outOffset: u32,
	outStride: u32,
	xStride: u32,
	softcap: f32,
}
@group(0) @binding(0) var<uniform> p: KStepQuantParams;
@group(0) @binding(1) var<storage, read> Q8Data: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> Q8Meta: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
${wgDecl}
@compute @workgroup_size(${KSTEP_DQ_LANES_PER_ROW}, ${KSTEP_DQ_ROW_GROUPS_PER_WG}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lx = lid.x;
	let ly = lid.y;
	let wgRow = wg.z * ${KSTEP_DQ_ROW_WG_X_MAX}u + wg.x;
	if (wgRow * ${rowsPerWg}u >= p.rows) { return; }
	let rowBase = wgRow * ${rowsPerWg}u + ly * ${rowsPerGroup}u;
	let tBase = wg.y * ${tileK}u;
${rowDecls}
	let maxLocal = p.rows - 1u;
	let maxTok = p.numTokens - 1u;
${wrDecls}
	let chunksPerRow = p.cols >> 4u;
	let groupsPerRow = p.cols >> 6u;
	let xVec4Stride = p.xStride >> 2u;
${baseDecls}
${txDecls}
${accDecls}
	for (var idx = lx; idx < chunksPerRow; idx += 16u) {
		let xb = idx << 2u;
		let grp = idx >> 2u;
${rawLoads}
${quads}
	}
${reduceCode}
}`;
}

// ------------------------------------------------------------------ 2. Batched K-Step Q6_G64 GEMM

/**
 * Generates zero-barrier 16x8 4-weight-streamed batched K-step Q6_G64 dense GEMM WGSL.
 * Loads 16 weights from `Q6Lo4` (vec2<u32>) + `Q6Hi2` (u32) + `Q6Meta` (u32), unpacks and
 * streams 4 weights (1 vec4<f32>) at a time across all `tileK` tokens with zero barriers.
 */
export function q6KStepGemmWGSL(
	epilogue: Bf16Epilogue = "none",
	tileK: KStepDenseQuantTileK = KSTEP_DQ_DEFAULT_TILE_K,
	useSubgroups = true,
	rowsPerGroup: KStepDenseQuantRowsPerGroup = KSTEP_DQ_DEFAULT_Q6_ROWS_PER_GROUP,
): string {
	kstepDenseQuantRowsPerWg(rowsPerGroup);
	if (tileK !== 4 && tileK !== 8) throw new RangeError(`tileK must be 4 or 8 (got ${tileK})`);
	const sgHeader = useSubgroups ? "enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n" : "";
	const { wgDecl, reduceCode } = make16LaneReduction(epilogue, rowsPerGroup, tileK, useSubgroups);
	const rowsPerWg = KSTEP_DQ_ROW_GROUPS_PER_WG * rowsPerGroup;
	const rIdxs = rowsPerGroup === 1 ? [0] : [0, 1];
	const kIdxs = Array.from({ length: tileK }, (_, k) => k);

	const rowDecls = rIdxs.map((r) => `	let r${r} = rowBase + ${r}u;`).join("\n");
	const wrDecls = rIdxs.map((r) => `	let wr${r} = p.rowOffset + min(r${r}, maxLocal);`).join("\n");
	const baseDecls = rIdxs
		.map((r) => `	let c${r} = wr${r} * chunksPerRow;\n	let m${r} = wr${r} * groupsPerRow;`)
		.join("\n");
	const txDecls = kIdxs
		.map((k) => `	let tx${k} = min(tBase + ${k}u, maxTok) * xVec4Stride;`)
		.join("\n");
	const accDecls = rIdxs
		.flatMap((r) => kIdxs.map((k) => `	var acc_${r}_${k} = 0.0;`))
		.join("\n");

	const rawLoads = rIdxs
		.map(
			(r) => `		let sb${r} = unpack2x16float(Q6Meta[m${r} + grp]);
		let sc${r} = sb${r}.x * SCALE63;
		let lo${r} = Q6Lo4[c${r} + idx];
		let hi${r} = Q6Hi2[c${r} + idx];`,
		)
		.join("\n");

	const bitExprs: Array<(r: number) => string> = [
		(r) => `((lo${r}.x & 0x0f0f0f0fu) | (hi${r} & 0x30303030u))`,
		(r) => `(((lo${r}.x >> 4u) & 0x0f0f0f0fu) | ((hi${r} >> 2u) & 0x30303030u))`,
		(r) => `((lo${r}.y & 0x0f0f0f0fu) | ((hi${r} << 4u) & 0x30303030u))`,
		(r) => `(((lo${r}.y >> 4u) & 0x0f0f0f0fu) | ((hi${r} << 2u) & 0x30303030u))`,
	];
	const quads = bitExprs
		.map((be, qi) =>
			makeStreamedQuadDot(
				rIdxs,
				kIdxs,
				qi,
				(r) => `fma(unpack4x8unorm(${be(r)}), vec4<f32>(sc${r}), vec4<f32>(sb${r}.y))`,
			),
		)
		.join("\n");

	return /* wgsl */ `${sgHeader}const SCALE63: f32 = 4.0476190476190474; // 255.0 / 63.0
struct KStepQuantParams {
	rows: u32,
	cols: u32,
	numTokens: u32,
	rowOffset: u32,
	outOffset: u32,
	outStride: u32,
	xStride: u32,
	softcap: f32,
}
@group(0) @binding(0) var<uniform> p: KStepQuantParams;
@group(0) @binding(1) var<storage, read> Q6Lo4: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> Q6Hi2: array<u32>;
@group(0) @binding(3) var<storage, read> Q6Meta: array<u32>;
@group(0) @binding(4) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> Y: array<f32>;
${wgDecl}
@compute @workgroup_size(${KSTEP_DQ_LANES_PER_ROW}, ${KSTEP_DQ_ROW_GROUPS_PER_WG}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lx = lid.x;
	let ly = lid.y;
	let wgRow = wg.z * ${KSTEP_DQ_ROW_WG_X_MAX}u + wg.x;
	if (wgRow * ${rowsPerWg}u >= p.rows) { return; }
	let rowBase = wgRow * ${rowsPerWg}u + ly * ${rowsPerGroup}u;
	let tBase = wg.y * ${tileK}u;
${rowDecls}
	let maxLocal = p.rows - 1u;
	let maxTok = p.numTokens - 1u;
${wrDecls}
	let chunksPerRow = p.cols >> 4u;
	let groupsPerRow = p.cols >> 6u;
	let xVec4Stride = p.xStride >> 2u;
${baseDecls}
${txDecls}
${accDecls}
	for (var idx = lx; idx < chunksPerRow; idx += 16u) {
		let xb = idx << 2u;
		let grp = idx >> 2u;
${rawLoads}
${quads}
	}
${reduceCode}
}`;
}

// ------------------------------------------------------------------ 3. Pipeline Bundle

export interface InklingKStepDenseQuantPipelines {
	reduce: "subgroup" | "workgroup";
	q8RowsPerGroup: KStepDenseQuantRowsPerGroup;
	q6RowsPerGroup: KStepDenseQuantRowsPerGroup;
	q8Gemm4: GPUComputePipeline;
	q8Gemm4Add: GPUComputePipeline;
	q8Gemm4Softcap: GPUComputePipeline;
	q8Gemm8: GPUComputePipeline;
	q8Gemm8Add: GPUComputePipeline;
	q8Gemm8Softcap: GPUComputePipeline;
	q6Gemm4: GPUComputePipeline;
	q6Gemm4Add: GPUComputePipeline;
	q6Gemm4Softcap: GPUComputePipeline;
	q6Gemm8: GPUComputePipeline;
	q6Gemm8Add: GPUComputePipeline;
	q6Gemm8Softcap: GPUComputePipeline;
}

export function createInklingKStepDenseQuantPipelines(
	device: GPUDevice,
	opts: {
		forceWorkgroup?: boolean;
		q8RowsPerGroup?: KStepDenseQuantRowsPerGroup;
		q6RowsPerGroup?: KStepDenseQuantRowsPerGroup;
	} = {},
): InklingKStepDenseQuantPipelines {
	const useSubgroups = !opts.forceWorkgroup && device.features.has("subgroups");
	const q8RowsPerGroup = opts.q8RowsPerGroup ?? KSTEP_DQ_DEFAULT_Q8_ROWS_PER_GROUP;
	const q6RowsPerGroup = opts.q6RowsPerGroup ?? KSTEP_DQ_DEFAULT_Q6_ROWS_PER_GROUP;
	const make = (code: string, label: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
		});
	return {
		reduce: useSubgroups ? "subgroup" : "workgroup",
		q8RowsPerGroup,
		q6RowsPerGroup,
		q8Gemm4: make(q8KStepGemmWGSL("none", 4, useSubgroups, q8RowsPerGroup), "kstep_q8_t4_none"),
		q8Gemm4Add: make(q8KStepGemmWGSL("add", 4, useSubgroups, q8RowsPerGroup), "kstep_q8_t4_add"),
		q8Gemm4Softcap: make(q8KStepGemmWGSL("softcap", 4, useSubgroups, q8RowsPerGroup), "kstep_q8_t4_softcap"),
		q8Gemm8: make(q8KStepGemmWGSL("none", 8, useSubgroups, q8RowsPerGroup), "kstep_q8_t8_none"),
		q8Gemm8Add: make(q8KStepGemmWGSL("add", 8, useSubgroups, q8RowsPerGroup), "kstep_q8_t8_add"),
		q8Gemm8Softcap: make(q8KStepGemmWGSL("softcap", 8, useSubgroups, q8RowsPerGroup), "kstep_q8_t8_softcap"),
		q6Gemm4: make(q6KStepGemmWGSL("none", 4, useSubgroups, q6RowsPerGroup), "kstep_q6_t4_none"),
		q6Gemm4Add: make(q6KStepGemmWGSL("add", 4, useSubgroups, q6RowsPerGroup), "kstep_q6_t4_add"),
		q6Gemm4Softcap: make(q6KStepGemmWGSL("softcap", 4, useSubgroups, q6RowsPerGroup), "kstep_q6_t4_softcap"),
		q6Gemm8: make(q6KStepGemmWGSL("none", 8, useSubgroups, q6RowsPerGroup), "kstep_q6_t8_none"),
		q6Gemm8Add: make(q6KStepGemmWGSL("add", 8, useSubgroups, q6RowsPerGroup), "kstep_q6_t8_add"),
		q6Gemm8Softcap: make(q6KStepGemmWGSL("softcap", 8, useSubgroups, q6RowsPerGroup), "kstep_q6_t8_softcap"),
	};
}

/** Selects optimal tileK (defaults to empirical Metal-3 winner tileK=4; overridable via forceTileK). */
export function selectKStepDenseQuantPipeline(
	pipes: InklingKStepDenseQuantPipelines,
	format: DenseQuantFormat,
	numTokens: number,
	epilogue: Bf16Epilogue = "none",
	forceTileK?: KStepDenseQuantTileK,
): { pipeline: GPUComputePipeline; tileK: KStepDenseQuantTileK; rowsPerGroup: KStepDenseQuantRowsPerGroup } {
	assertU32(numTokens, "numTokens", 1);
	const tileK: KStepDenseQuantTileK = forceTileK ?? KSTEP_DQ_DEFAULT_TILE_K;
	const rowsPerGroup = format === "q8" ? pipes.q8RowsPerGroup : pipes.q6RowsPerGroup;
	if (format === "q8") {
		const pipeline =
			tileK === 4
				? epilogue === "add"
					? pipes.q8Gemm4Add
					: epilogue === "softcap"
						? pipes.q8Gemm4Softcap
						: pipes.q8Gemm4
				: epilogue === "add"
					? pipes.q8Gemm8Add
					: epilogue === "softcap"
						? pipes.q8Gemm8Softcap
						: pipes.q8Gemm8;
		return { pipeline, tileK, rowsPerGroup };
	}
	const pipeline =
		tileK === 4
			? epilogue === "add"
				? pipes.q6Gemm4Add
				: epilogue === "softcap"
					? pipes.q6Gemm4Softcap
					: pipes.q6Gemm4
			: epilogue === "add"
				? pipes.q6Gemm8Add
				: epilogue === "softcap"
					? pipes.q6Gemm8Softcap
					: pipes.q6Gemm8;
	return { pipeline, tileK, rowsPerGroup };
}

// ------------------------------------------------------------------ 4. CPU Exact Reference

export interface ReferenceKStepDenseQuantOpts {
	rowOffset?: number;
	rows?: number;
	outOffset?: number;
	outStride?: number;
	xStride?: number;
	epilogue?: Bf16Epilogue;
	initialOut?: Float32Array;
	softcap?: number;
}

function runReferenceKStepDenseQuant(
	format: DenseQuantFormat,
	tensor: Q8G64CpuTensor | Q6G64CpuTensor,
	x: Float32Array,
	numTokens: number,
	opts: ReferenceKStepDenseQuantOpts = {},
): Float32Array {
	const rowOffset = opts.rowOffset ?? 0;
	const rows = opts.rows ?? tensor.rows - rowOffset;
	const outOffset = opts.outOffset ?? 0;
	const outStride = opts.outStride ?? outOffset + rows;
	const xStride = opts.xStride ?? tensor.cols;
	const epilogue = opts.epilogue ?? "none";
	const softcap = opts.softcap ?? (epilogue === "softcap" ? LOGIT_SOFTCAP : 0);

	validateKStepDenseQuantConfig({
		rows,
		cols: tensor.cols,
		numTokens,
		rowOffset,
		outOffset,
		outStride,
		xStride,
		softcap,
	});
	if (rowOffset + rows > tensor.rows) {
		throw new RangeError(`row slice [${rowOffset}, ${rowOffset + rows}) exceeds tensor.rows (${tensor.rows})`);
	}
	if (x.length < (numTokens - 1) * xStride + tensor.cols) {
		throw new RangeError(`x.length (${x.length}) too small for numTokens=${numTokens}, xStride=${xStride}, cols=${tensor.cols}`);
	}

	const out = new Float32Array(new ArrayBuffer(numTokens * outStride * 4));
	if (opts.initialOut) {
		if (opts.initialOut.length < out.length) {
			throw new RangeError(`initialOut.length (${opts.initialOut.length}) < required (${out.length})`);
		}
		out.set(opts.initialOut.subarray(0, out.length));
	} else if (epilogue === "add") {
		throw new RangeError("initialOut must be provided for epilogue='add'");
	}

	for (let k = 0; k < numTokens; k++) {
		const xTok = x.subarray(k * xStride, k * xStride + tensor.cols);
		const resTok =
			epilogue === "add" ? out.subarray(k * outStride + outOffset, k * outStride + outOffset + rows) : undefined;
		const yTok =
			format === "q8"
				? referenceQ8G64Matvec(tensor as Q8G64CpuTensor, xTok, {
						rowOffset,
						rows,
						epilogue,
						residual: resTok,
						softcap,
					})
				: referenceQ6G64Matvec(tensor as Q6G64CpuTensor, xTok, {
						rowOffset,
						rows,
						epilogue,
						residual: resTok,
						softcap,
					});
		out.set(yTok, k * outStride + outOffset);
	}
	return out;
}

export function referenceKStepQ8G64Gemm(
	tensor: Q8G64CpuTensor,
	x: Float32Array,
	numTokens: number,
	opts: ReferenceKStepDenseQuantOpts = {},
): Float32Array {
	return runReferenceKStepDenseQuant("q8", tensor, x, numTokens, opts);
}

export function referenceKStepQ6G64Gemm(
	tensor: Q6G64CpuTensor,
	x: Float32Array,
	numTokens: number,
	opts: ReferenceKStepDenseQuantOpts = {},
): Float32Array {
	return runReferenceKStepDenseQuant("q6", tensor, x, numTokens, opts);
}
