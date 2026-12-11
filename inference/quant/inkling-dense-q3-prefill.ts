// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Zero-Transpose Vectorized Q3A_G64 Batched Prefill GEMM & 6/8-Way Fused Attention GEMM
// =====================================================================================
// Operates directly on unmodified `Q3A_G64` (`Q3Lo2` + `Q3Hi1` + `Q3Meta`) buffers produced by
// `inference/quant/inkling-dense-q3.ts` and `16gb-q25-v1` packs (zero weight repacking):
//   - `BM=64, BN=32`, `@workgroup_size(16, 8, 1)` = 128 threads, FP32 4x4 register accumulators.
//   - `"f16_bk64"`: `shader-f16` `vec4<f16>` SRAM staging (`BK=64` = 1 full Q3A_G64 group, 12.75 KiB smem <= 16 KiB,
//     2x fewer `Q3Meta`/`Q3Hi1` reads & barriers vs `f16_bk32`, 2x unrolled widened FP32 `dot()`, 0-ULP bit-exact vs `f16_bk32`).
//   - `"f16_bk32"`: `shader-f16` `vec4<f16>` SRAM staging (`BK=32`, 6.75 KiB smem, 1 load iter/WG).
//   - `"f32_bk16"`: pure WebGPU 1.0 `vec4<f32>` SRAM staging (`BK=16`, 7.50 KiB smem, FP32 parity).
//   - Reuses the exact `q4PrefillGemmDispatch` / `q4PrefillFusedAttnDispatch` uniform layouts.
//   - Fits within WebGPU default 8 storage buffers (5 for gemm/gemmAdd, 6 for fusedAttnGemm).

import {
	Q4_PREFILL_BK_F16,
	Q4_PREFILL_BK_F16_64,
	Q4_PREFILL_BK_F32,
	Q4_PREFILL_BM,
	Q4_PREFILL_BN,
	type Q4PrefillFusedAttnLayout,
	type Q4PrefillGemmDispatch,
	type Q4PrefillGemmVariant,
	q4PrefillFusedAttnDispatch,
	q4PrefillGemmDispatch,
} from "../webgpu/inkling-prefill.ts";

export const Q3A_PREFILL_BM = Q4_PREFILL_BM; // 64
export const Q3A_PREFILL_BN = Q4_PREFILL_BN; // 32
export const Q3A_PREFILL_BK_F16_64 = Q4_PREFILL_BK_F16_64; // 64
export const Q3A_PREFILL_BK_F16 = Q4_PREFILL_BK_F16; // 32
export const Q3A_PREFILL_BK_F32 = Q4_PREFILL_BK_F32; // 16

export type Q3APrefillGemmVariant = Q4PrefillGemmVariant;
export type Q3APrefillGemmDispatch = Q4PrefillGemmDispatch;
export type Q3APrefillFusedAttnLayout = Q4PrefillFusedAttnLayout;
export type Q3APrefillFusedAttnDispatch = Q4PrefillGemmDispatch;

export const q3aPrefillGemmDispatch = q4PrefillGemmDispatch;
export const q3aPrefillFusedAttnDispatch = q4PrefillFusedAttnDispatch;

export interface Q3APrefillGemmOptions {
	variant?: Q3APrefillGemmVariant;
	forceF32?: boolean;
}

export interface Q3APrefillGemmPipelines {
	variant: Q3APrefillGemmVariant;
	blockM: number;
	blockN: number;
	blockK: number;
	gemm: GPUComputePipeline;
	gemmAdd: GPUComputePipeline;
	fusedAttnGemm: GPUComputePipeline;
}

const SCALE7 = 255.0 / 7.0; // unpack4x8unorm(q in 0..7) * (span * 255/7) + lo == q * (span / 7) + lo

function emitQ3ALoadW(
	variant: Q3APrefillGemmVariant,
	str: number,
	rowGuard: { rowExpr: string; limitExpr: string; mIdxExpr: string },
): string {
	const isBk64 = variant === "f16_bk64";
	const useF16 = isBk64 || variant === "f16_bk32";
	const toSm = (v: string) =>
		useF16 ? `vec4<f16>(clamp(${v}, vec4<f32>(-65504.0), vec4<f32>(65504.0)))` : v;
	if (isBk64) {
		// BK=64: 64 rows x 1 full Q3A_G64 group -> 2 threads/row each decode 32 weights (2 Q3Lo2 + 1 Q3Hi1 + 1 Q3Meta).
		return `\t\t{
			let wRow = tid >> 1u;
			let wHalf = tid & 1u;
			let ${rowGuard.rowExpr};
			let smBase = wRow * ${str}u + wHalf * 8u;
			if (${rowGuard.limitExpr}) {
				let mIdx = ${rowGuard.mIdxExpr};
				let sb = unpack2x16float(Q3Meta[mIdx]);
				let sc = sb.x * SCALE7;
				let b0 = vec4<f32>(sb.y);
				let lo0 = Q3Lo2[mIdx * 4u + wHalf * 2u];
				let lo1 = Q3Lo2[mIdx * 4u + wHalf * 2u + 1u];
				let hi0 = Q3Hi1[mIdx * 2u + wHalf];
				let hi1 = hi0 >> 4u;
				smW[smBase + 0u] = ${toSm("unpack4x8unorm((lo0 & 0x03030303u) | ((hi0 & 0x01010101u) << 2u)) * sc + b0")};
				smW[smBase + 1u] = ${toSm("unpack4x8unorm(((lo0 >> 2u) & 0x03030303u) | (((hi0 >> 1u) & 0x01010101u) << 2u)) * sc + b0")};
				smW[smBase + 2u] = ${toSm("unpack4x8unorm(((lo0 >> 4u) & 0x03030303u) | (((hi0 >> 2u) & 0x01010101u) << 2u)) * sc + b0")};
				smW[smBase + 3u] = ${toSm("unpack4x8unorm(((lo0 >> 6u) & 0x03030303u) | (((hi0 >> 3u) & 0x01010101u) << 2u)) * sc + b0")};
				smW[smBase + 4u] = ${toSm("unpack4x8unorm((lo1 & 0x03030303u) | ((hi1 & 0x01010101u) << 2u)) * sc + b0")};
				smW[smBase + 5u] = ${toSm("unpack4x8unorm(((lo1 >> 2u) & 0x03030303u) | (((hi1 >> 1u) & 0x01010101u) << 2u)) * sc + b0")};
				smW[smBase + 6u] = ${toSm("unpack4x8unorm(((lo1 >> 4u) & 0x03030303u) | (((hi1 >> 2u) & 0x01010101u) << 2u)) * sc + b0")};
				smW[smBase + 7u] = ${toSm("unpack4x8unorm(((lo1 >> 6u) & 0x03030303u) | (((hi1 >> 3u) & 0x01010101u) << 2u)) * sc + b0")};
			} else {
				for (var j = 0u; j < 8u; j++) { smW[smBase + j] = vec4<f16>(0.0); }
			}
		}`;
	}
	if (useF16) {
		// BK=32: 64 rows x 2 Q3Lo2 words = 128 words -> exactly 1 word per thread (16 weights = 4 vec4s).
		return `\t\t{
			let wRow = tid >> 1u;
			let wSub = tid & 1u;
			let ${rowGuard.rowExpr};
			var w0 = vec4<f32>(0.0); var w1 = vec4<f32>(0.0);
			var w2 = vec4<f32>(0.0); var w3 = vec4<f32>(0.0);
			if (${rowGuard.limitExpr}) {
				let mIdx = ${rowGuard.mIdxExpr};
				let sb = unpack2x16float(Q3Meta[mIdx]);
				let sc = sb.x * SCALE7;
				let b0 = vec4<f32>(sb.y);
				let lo = Q3Lo2[mIdx * 4u + halfInGrp * 2u + wSub];
				let hiRaw = Q3Hi1[mIdx * 2u + halfInGrp];
				let hi = select(hiRaw, hiRaw >> 4u, wSub != 0u);
				w0 = unpack4x8unorm((lo & 0x03030303u) | ((hi & 0x01010101u) << 2u)) * sc + b0;
				w1 = unpack4x8unorm(((lo >> 2u) & 0x03030303u) | (((hi >> 1u) & 0x01010101u) << 2u)) * sc + b0;
				w2 = unpack4x8unorm(((lo >> 4u) & 0x03030303u) | (((hi >> 2u) & 0x01010101u) << 2u)) * sc + b0;
				w3 = unpack4x8unorm(((lo >> 6u) & 0x03030303u) | (((hi >> 3u) & 0x01010101u) << 2u)) * sc + b0;
			}
			let smBase = wRow * ${str}u + wSub * 4u;
			smW[smBase + 0u] = ${toSm("w0")};
			smW[smBase + 1u] = ${toSm("w1")};
			smW[smBase + 2u] = ${toSm("w2")};
			smW[smBase + 3u] = ${toSm("w3")};
		}`;
	}
	// BK=16: 64 rows x 1 Q3Lo2 word = 64 words -> threads 0..63 each decode 16 weights = 4 vec4s.
	return `\t\tif (tid < 64u) {
			let wRow = tid;
			let ${rowGuard.rowExpr};
			var w0 = vec4<f32>(0.0); var w1 = vec4<f32>(0.0);
			var w2 = vec4<f32>(0.0); var w3 = vec4<f32>(0.0);
			if (${rowGuard.limitExpr}) {
				let mIdx = ${rowGuard.mIdxExpr};
				let sb = unpack2x16float(Q3Meta[mIdx]);
				let sc = sb.x * SCALE7;
				let b0 = vec4<f32>(sb.y);
				let lo = Q3Lo2[mIdx * 4u + qSub];
				let hiRaw = Q3Hi1[mIdx * 2u + (qSub >> 1u)];
				let hi = select(hiRaw, hiRaw >> 4u, (qSub & 1u) != 0u);
				w0 = unpack4x8unorm((lo & 0x03030303u) | ((hi & 0x01010101u) << 2u)) * sc + b0;
				w1 = unpack4x8unorm(((lo >> 2u) & 0x03030303u) | (((hi >> 1u) & 0x01010101u) << 2u)) * sc + b0;
				w2 = unpack4x8unorm(((lo >> 4u) & 0x03030303u) | (((hi >> 2u) & 0x01010101u) << 2u)) * sc + b0;
				w3 = unpack4x8unorm(((lo >> 6u) & 0x03030303u) | (((hi >> 3u) & 0x01010101u) << 2u)) * sc + b0;
			}
			let smBase = wRow * ${str}u;
			smW[smBase + 0u] = w0;
			smW[smBase + 1u] = w1;
			smW[smBase + 2u] = w2;
			smW[smBase + 3u] = w3;
		}`;
}

/**
 * Zero-transpose vectorized Q3A_G64 prefill dense GEMM (`BM=64, BN=32`, `@workgroup_size(16, 8, 1)` = 128 threads).
 * Bindings (1 uniform + 5 storage buffers):
 *   0: Q3APrefillParams (16 B: rows, cols, numTokens, softcap)
 *   1: Q3Lo2 [rows * cols / 16] (u32)
 *   2: Q3Hi1 [rows * cols / 32] (u32)
 *   3: Q3Meta [rows * cols / 64] (u32, packed f16(span, lo))
 *   4: X [numTokens, cols/4] (vec4<f32>)
 *   5: Y [numTokens, rows] (f32)
 */
export function q3aPrefillGemmWGSL(variant: Q3APrefillGemmVariant = "f16_bk32", addResidual = false): string {
	const isBk64 = variant === "f16_bk64";
	const useF16 = isBk64 || variant === "f16_bk32";
	const BM = Q3A_PREFILL_BM;
	const BN = Q3A_PREFILL_BN;
	const BK = isBk64 ? Q3A_PREFILL_BK_F16_64 : useF16 ? Q3A_PREFILL_BK_F16 : Q3A_PREFILL_BK_F32;
	const WG_X = 16;
	const WG_Y = 8;
	const nThreads = WG_X * WG_Y; // 128
	const k4Steps = BK / 4; // 16, 8, or 4
	const STR = k4Steps + 1; // 17, 9, or 5
	const smType = useF16 ? "vec4<f16>" : "vec4<f32>";
	const xVec4Total = BN * k4Steps; // 512, 256, or 128
	const xIters = xVec4Total / nThreads; // 4, 2, or 1
	const xShift = isBk64 ? 4 : BK === 32 ? 3 : 2;
	const xMask = k4Steps - 1;
	const toSm = (v: string) =>
		useF16 ? `vec4<f16>(clamp(${v}, vec4<f32>(-65504.0), vec4<f32>(65504.0)))` : v;
	const fromSm = (v: string) => (useF16 ? `vec4<f32>(${v})` : v);

	const loadW = emitQ3ALoadW(variant, STR, {
		rowExpr: "gRow = mBase + wRow",
		limitExpr: "gRow < p.rows",
		mIdxExpr: "gRow * groupsPerRow + g",
	});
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

	const kTileHdr = isBk64
		? ""
		: useF16
			? `let halfInGrp = (k0 & 63u) >> 5u;\n\t\t`
			: `let qSub = (k0 & 63u) >> 4u;\n\t\t`;

	return /* wgsl */ `${useF16 ? "enable f16;\n" : ""}const SCALE7: f32 = ${SCALE7};
struct Q3APrefillParams { rows: u32, cols: u32, numTokens: u32, softcap: f32 }
@group(0) @binding(0) var<uniform> p: Q3APrefillParams;
@group(0) @binding(1) var<storage, read> Q3Lo2: array<u32>;
@group(0) @binding(2) var<storage, read> Q3Hi1: array<u32>;
@group(0) @binding(3) var<storage, read> Q3Meta: array<u32>;
@group(0) @binding(4) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> Y: array<f32>;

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
		${kTileHdr}let k4Base = k0 >> 2u;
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
 * Zero-transpose vectorized 6/8-way fused attention Q3A_G64 prefill GEMM (`BM=64, BN=32`, 128 threads).
 * Exact wide-T companion to `q4PrefillFusedAttnGemmWGSL` over `Q3Lo2`/`Q3Hi1`/`Q3Meta`.
 * Bindings (1 uniform + 6 storage buffers):
 *   0: Q3APrefillFusedAttnParams (144 B, identical to q4PrefillFusedAttnDispatch)
 *   1: Q3Lo2, 2: Q3Hi1, 3: Q3Meta, 4: X, 5: KvStageOut, 6: QgrsOut
 */
export function q3aPrefillFusedAttnGemmWGSL(variant: Q3APrefillGemmVariant = "f16_bk32"): string {
	const isBk64 = variant === "f16_bk64";
	const useF16 = isBk64 || variant === "f16_bk32";
	const BM = Q3A_PREFILL_BM;
	const BN = Q3A_PREFILL_BN;
	const BK = isBk64 ? Q3A_PREFILL_BK_F16_64 : useF16 ? Q3A_PREFILL_BK_F16 : Q3A_PREFILL_BK_F32;
	const WG_X = 16;
	const WG_Y = 8;
	const nThreads = WG_X * WG_Y; // 128
	const k4Steps = BK / 4; // 16, 8, or 4
	const STR = k4Steps + 1; // 17, 9, or 5
	const smType = useF16 ? "vec4<f16>" : "vec4<f32>";
	const xVec4Total = BN * k4Steps;
	const xIters = xVec4Total / nThreads;
	const xShift = isBk64 ? 4 : BK === 32 ? 3 : 2;
	const xMask = k4Steps - 1;
	const toSm = (v: string) =>
		useF16 ? `vec4<f16>(clamp(${v}, vec4<f32>(-65504.0), vec4<f32>(65504.0)))` : v;
	const fromSm = (v: string) => (useF16 ? `vec4<f32>(${v})` : v);

	const loadW = emitQ3ALoadW(variant, STR, {
		rowExpr: "rLocal = localMBase + wRow",
		limitExpr: "rLocal < bRows",
		mIdxExpr: "(bStart + rLocal) * groupsPerRow + g",
	});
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

	const kTileHdr = isBk64
		? ""
		: useF16
			? `let halfInGrp = (k0 & 63u) >> 5u;\n\t\t`
			: `let qSub = (k0 & 63u) >> 4u;\n\t\t`;

	return /* wgsl */ `${useF16 ? "enable f16;\n" : ""}const SCALE7: f32 = ${SCALE7};
struct Q3APrefillFusedAttnParams {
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
@group(0) @binding(0) var<uniform> p: Q3APrefillFusedAttnParams;
@group(0) @binding(1) var<storage, read> Q3Lo2: array<u32>;
@group(0) @binding(2) var<storage, read> Q3Hi1: array<u32>;
@group(0) @binding(3) var<storage, read> Q3Meta: array<u32>;
@group(0) @binding(4) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> KvStageOut: array<f32>;
@group(0) @binding(6) var<storage, read_write> QgrsOut: array<f32>;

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
		${kTileHdr}let k4Base = k0 >> 2u;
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

/** Compile the best supported zero-transpose vectorized Q3A_G64 prefill GEMM pipelines for `device`. */
export function createQ3APrefillGemmPipelines(
	device: GPUDevice,
	opts: Q3APrefillGemmOptions = {},
): Q3APrefillGemmPipelines {
	const hasF16 = device.features.has("shader-f16");
	let variant: Q3APrefillGemmVariant;
	if (opts.variant) {
		if ((opts.variant === "f16_bk64" || opts.variant === "f16_bk32") && !hasF16) {
			throw new Error(`Q3APrefillGemmVariant "${opts.variant}" requires WebGPU shader-f16`);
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
	return {
		variant,
		blockM: Q3A_PREFILL_BM,
		blockN: Q3A_PREFILL_BN,
		blockK:
			variant === "f16_bk64"
				? Q3A_PREFILL_BK_F16_64
				: variant === "f16_bk32"
					? Q3A_PREFILL_BK_F16
					: Q3A_PREFILL_BK_F32,
		gemm: make(`q3a_prefill_gemm_${variant}`, q3aPrefillGemmWGSL(variant, false)),
		gemmAdd: make(`q3a_prefill_gemm_add_${variant}`, q3aPrefillGemmWGSL(variant, true)),
		fusedAttnGemm: make(`q3a_prefill_fused_attn_${variant}`, q3aPrefillFusedAttnGemmWGSL(variant)),
	};
}
