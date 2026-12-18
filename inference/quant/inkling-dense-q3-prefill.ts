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
	type Q4PrefillFusedAttnCallConfig,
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
	/** Always-lazy small-T (T<=8) low-register R=1 L=4 Q3A GEMM (tileTokens=4). */
	smallTGemm4: GPUComputePipeline;
	/** Always-lazy small-T (T=5, K=4 verify) low-register R=1 L=4 Q3A GEMM (tileTokens=5). */
	smallTGemm5: GPUComputePipeline;
	/** Always-lazy small-T (T<=8) low-register R=1 L=4 Q3A GEMM (tileTokens=8). */
	smallTGemm8: GPUComputePipeline;
	/** Always-lazy small-T (T<=8) low-register R=1 L=4 Q3A fused attention GEMM (tileTokens=4). */
	smallTFusedAttn4: GPUComputePipeline;
	/** Always-lazy small-T (T=5, K=4 verify) low-register R=1 L=4 Q3A fused attention GEMM (tileTokens=5). */
	smallTFusedAttn5: GPUComputePipeline;
	/** Always-lazy small-T (T<=8) low-register R=1 L=4 Q3A fused attention GEMM (tileTokens=8). */
	smallTFusedAttn8: GPUComputePipeline;
	/** Always-lazy grouped-barrier shared-X FP16-ALU small-T Q3A GEMM (tileTokens=1); null without shader-f16 or when f32_bk16 / forceF32 is selected. */
	smallTGemmF16ShX1: GPUComputePipeline | null;
	/** Always-lazy grouped-barrier shared-X FP16-ALU small-T Q3A GEMM (tileTokens=2); null without shader-f16 or when f32_bk16 / forceF32 is selected. */
	smallTGemmF16ShX2: GPUComputePipeline | null;
	/** Always-lazy grouped-barrier shared-X FP16-ALU small-T Q3A GEMM (tileTokens=3); null without shader-f16 or when f32_bk16 / forceF32 is selected. */
	smallTGemmF16ShX3: GPUComputePipeline | null;
	/** Always-lazy grouped-barrier shared-X FP16-ALU small-T Q3A GEMM (tileTokens=4); null without shader-f16 or when f32_bk16 / forceF32 is selected. */
	smallTGemmF16ShX4: GPUComputePipeline | null;
	/** Always-lazy grouped-barrier shared-X FP16-ALU small-T Q3A GEMM (tileTokens=5); null without shader-f16 or when f32_bk16 / forceF32 is selected. */
	smallTGemmF16ShX5: GPUComputePipeline | null;
	/** Always-lazy grouped-barrier shared-X FP16-ALU small-T Q3A GEMM (tileTokens=6); null without shader-f16 or when f32_bk16 / forceF32 is selected. */
	smallTGemmF16ShX6: GPUComputePipeline | null;
	/** Always-lazy grouped-barrier shared-X FP16-ALU small-T Q3A GEMM (tileTokens=7); null without shader-f16 or when f32_bk16 / forceF32 is selected. */
	smallTGemmF16ShX7: GPUComputePipeline | null;
	/** Always-lazy grouped-barrier shared-X FP16-ALU small-T Q3A GEMM (tileTokens=8); null without shader-f16 or when f32_bk16 / forceF32 is selected. */
	smallTGemmF16ShX8: GPUComputePipeline | null;
	/** Always-lazy grouped-barrier shared-X FP16-ALU small-T Q3A fused attention GEMM (tileTokens=1); null without shader-f16 or when f32_bk16 / forceF32 is selected. */
	smallTFusedAttnF16ShX1: GPUComputePipeline | null;
	/** Always-lazy grouped-barrier shared-X FP16-ALU small-T Q3A fused attention GEMM (tileTokens=2); null without shader-f16 or when f32_bk16 / forceF32 is selected. */
	smallTFusedAttnF16ShX2: GPUComputePipeline | null;
	/** Always-lazy grouped-barrier shared-X FP16-ALU small-T Q3A fused attention GEMM (tileTokens=3); null without shader-f16 or when f32_bk16 / forceF32 is selected. */
	smallTFusedAttnF16ShX3: GPUComputePipeline | null;
	/** Always-lazy grouped-barrier shared-X FP16-ALU small-T Q3A fused attention GEMM (tileTokens=4); null without shader-f16 or when f32_bk16 / forceF32 is selected. */
	smallTFusedAttnF16ShX4: GPUComputePipeline | null;
	/** Always-lazy grouped-barrier shared-X FP16-ALU small-T Q3A fused attention GEMM (tileTokens=5); null without shader-f16 or when f32_bk16 / forceF32 is selected. */
	smallTFusedAttnF16ShX5: GPUComputePipeline | null;
	/** Always-lazy grouped-barrier shared-X FP16-ALU small-T Q3A fused attention GEMM (tileTokens=6); null without shader-f16 or when f32_bk16 / forceF32 is selected. */
	smallTFusedAttnF16ShX6: GPUComputePipeline | null;
	/** Always-lazy grouped-barrier shared-X FP16-ALU small-T Q3A fused attention GEMM (tileTokens=7); null without shader-f16 or when f32_bk16 / forceF32 is selected. */
	smallTFusedAttnF16ShX7: GPUComputePipeline | null;
	/** Always-lazy grouped-barrier shared-X FP16-ALU small-T Q3A fused attention GEMM (tileTokens=8); null without shader-f16 or when f32_bk16 / forceF32 is selected. */
	smallTFusedAttnF16ShX8: GPUComputePipeline | null;
	/** True when small-T F16ShX pipelines use fixed 32-lane subgroups (zero wgRed, zero startup barriers). */
	readonly usesFixedSubgroups32?: boolean;
}

const SCALE7 = 255.0 / 7.0; // unpack4x8unorm(q in 0..7) * (span * 255/7) + lo == q * (span / 7) + lo
const SMALL_T_F16_SCALE7 = 1.0 / 7.0; // exact dyadic (f16(q) - 3.5h) * (span / 7) + (lo + span / 2)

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


/** Small-T (T <= 8) low-register R=1 L=4 chunk-strided Q3A K-row geometry: 4 lanes/row, 16 rows/WG (64 threads). */
export const Q3A_SMALL_T_LANES_PER_ROW = 4;
export const Q3A_SMALL_T_ROWS_PER_WG = 16;

function validateSmallTTileTokens(tileTokens: number): asserts tileTokens is 4 | 5 | 8 {
	if (tileTokens !== 4 && tileTokens !== 5 && tileTokens !== 8) {
		throw new RangeError(`q3aPrefillSmallT tileTokens (${tileTokens}) must be 4, 5, or 8`);
	}
}

function validateSmallTInt(name: string, value: number, min: number, max: number): void {
	if (!Number.isSafeInteger(value) || value < min || value > max) {
		throw new RangeError(`q3aPrefillSmallT ${name} (${value}) must be an integer in ${min}..${max}`);
	}
}

/** Dispatch helper for `q3aPrefillSmallTGemmWGSL`: reuses exact 16-byte `q3aPrefillGemmDispatch` uniform layout. */
export function q3aPrefillSmallTGemmDispatch(
	rows: number,
	cols: number,
	numTokens: number,
	tileTokens: 4 | 5 | 8,
	softcap = 0,
): Q3APrefillGemmDispatch {
	validateSmallTTileTokens(tileTokens);
	const base = q3aPrefillGemmDispatch(rows, cols, numTokens, softcap);
	const wgX = Math.ceil(rows / Q3A_SMALL_T_ROWS_PER_WG);
	const wgY = Math.ceil(numTokens / tileTokens);
	if (wgX < 1 || wgX > 65535 || wgY < 1 || wgY > 65535) {
		throw new RangeError(`q3aPrefillSmallTGemm dispatch (${wgX}, ${wgY}) exceeds WebGPU limits`);
	}
	return { uniform: base.uniform, wgX, wgY };
}

/** Dispatch helper for `q3aPrefillSmallTFusedAttnWGSL`: exact 144-byte `Q3APrefillFusedAttnParams` with 16 rows/WG. */
export function q3aPrefillSmallTFusedAttnDispatch(
	cfg: Q4PrefillFusedAttnCallConfig,
	tileTokens: 4 | 5 | 8,
): Q3APrefillFusedAttnDispatch {
	validateSmallTTileTokens(tileTokens);
	validateSmallTInt("cols", cfg.cols, 64, 0xffffff);
	if (cfg.cols % 64 !== 0) throw new RangeError(`q3aPrefillSmallTFusedAttn cols (${cfg.cols}) must be divisible by 64`);
	validateSmallTInt("numTokens", cfg.numTokens, 1, 65535 * tileTokens);
	validateSmallTInt("xSlot1OffVec4", cfg.xSlot1OffVec4, 0, 0xffffffff);
	validateSmallTInt("xSlot2OffVec4", cfg.xSlot2OffVec4, 0, 0xffffffff);
	const wgStarts = new Uint32Array(8);
	let wgX = 0;
	for (let b = 0; b < 8; b++) {
		const r = cfg.layout.rows[b]!;
		validateSmallTInt(`layout.rows[${b}]`, r, 0, 0xffffff);
		validateSmallTInt(`layout.starts[${b}]`, cfg.layout.starts[b]!, 0, 0xffffffff);
		validateSmallTInt(`outOffsetsF32[${b}]`, cfg.outOffsetsF32[b]!, 0, 0xffffffff);
		wgStarts[b] = wgX;
		if (r > 0) wgX += Math.ceil(r / Q3A_SMALL_T_ROWS_PER_WG);
	}
	if (wgX < 1 || wgX > 65535) throw new RangeError(`q3aPrefillSmallTFusedAttn wgX (${wgX}) must be in 1..65535`);
	const wgY = Math.ceil(cfg.numTokens / tileTokens);
	if (wgY > 65535) throw new RangeError(`q3aPrefillSmallTFusedAttn wgY (${wgY}) exceeds 65535`);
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

/**
 * Low-register chunk-strided R=1 L=4 Q3A_G64 GEMM for small-T verify & prefill (T <= 8).
 * Reuses the exact 16-byte `Q3APrefillParams` uniform and 6 bindings of `q3aPrefillGemmWGSL`.
 * Uses strictly race-free WGSL §15.5 subgroup guard and bit-identical ((v0+v2)+(v1+v3)) reduction order in sg & wg paths.
 */
export function q3aPrefillSmallTGemmWGSL(
	tileTokens: 4 | 5 | 8,
	addResidual = false,
	useSubgroups = true,
): string {
	validateSmallTTileTokens(tileTokens);
	const L = Q3A_SMALL_T_LANES_PER_ROW;
	const rowsPerWg = Q3A_SMALL_T_ROWS_PER_WG;
	const wgThreads = L * rowsPerWg; // 64
	const ts = Array.from({ length: tileTokens }, (_, i) => i);
	const reduceAndWrite = (t: number) => {
		const store = addResidual ? `Y[outIdx] = Y[outIdx] + v;` : `Y[outIdx] = v;`;
		const red = useSubgroups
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
			let v = select(s, p.softcap * tanh(clamp(s / p.softcap, -20.0, 20.0)), p.softcap > 0.0);
			let outIdx = gt * p.rows + gRow;
			${store}
		}
	}`;
	};
	return /* wgsl */ `${useSubgroups ? "enable subgroups;\n" : ""}const SCALE7: f32 = ${SCALE7};
struct Q3APrefillParams { rows: u32, cols: u32, numTokens: u32, softcap: f32 }
@group(0) @binding(0) var<uniform> p: Q3APrefillParams;
@group(0) @binding(1) var<storage, read> Q3Lo2: array<u32>;
@group(0) @binding(2) var<storage, read> Q3Hi1: array<u32>;
@group(0) @binding(3) var<storage, read> Q3Meta: array<u32>;
@group(0) @binding(4) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> Y: array<f32>;
var<workgroup> wgRed: array<f32, ${wgThreads}>;
${useSubgroups ? "var<workgroup> wgSgFail: atomic<u32>;\nvar<workgroup> wgSgOk: u32;\n" : ""}@compute @workgroup_size(${L}, ${rowsPerWg}, 1)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,${useSubgroups ? `
	@builtin(subgroup_size) sgSize: u32,
	@builtin(subgroup_invocation_id) sgLane: u32,` : ""}
) {
	let lane = lid.x;
	let rowLocal = lid.y;
${useSubgroups ? `	if (lane == 0u && rowLocal == 0u) { atomicStore(&wgSgFail, 0u); }
	workgroupBarrier();
	// A lane can have the right column but belong to another row. Require a complete 32-lane block.
	let localIdx = rowLocal * 4u + lane;
	let sgBase = subgroupBroadcastFirst(localIdx & 32u);
	let mapped = subgroupBallot(localIdx == sgBase + sgLane);
	if (sgSize != 32u || mapped.x != 0xffffffffu) { atomicStore(&wgSgFail, 1u); }
	workgroupBarrier();
	if (lane == 0u && rowLocal == 0u) { wgSgOk = select(0u, 1u, atomicLoad(&wgSgFail) == 0u); }
	let fullSubgroups = workgroupUniformLoad(&wgSgOk) == 1u;\n` : ""}	let gRow = wg.x * ${rowsPerWg}u + rowLocal;
	let wr = min(gRow, p.rows - 1u);
	let t0 = wg.y * ${tileTokens}u;
	let lastTok = p.numTokens - 1u;
	let cols4 = p.cols >> 2u;
${ts.map((t) => `	let xt${t} = min(t0 + ${t}u, lastTok) * cols4;`).join("\n")}
	let chunksPerRow = p.cols >> 4u;
	let hiChunksPerRow = p.cols >> 5u;
	let groupsPerRow = p.cols >> 6u;
	let c0 = wr * chunksPerRow;
	let h0 = wr * hiChunksPerRow;
	let m0 = wr * groupsPerRow;
	let hiShift = (lane & 1u) * 4u;
${ts.map((t) => `	var acc${t} = 0.0;`).join("\n")}
	for (var idx = lane; idx < chunksPerRow; idx += ${L}u) {
		let lo = Q3Lo2[c0 + idx];
		let hh = Q3Hi1[h0 + (idx >> 1u)] >> hiShift;
		let ua = unpack4x8unorm((lo & 0x03030303u) | ((hh << 2u) & 0x04040404u));
		let ub = unpack4x8unorm(((lo >> 2u) & 0x03030303u) | ((hh << 1u) & 0x04040404u));
		let uc = unpack4x8unorm(((lo >> 4u) & 0x03030303u) | (hh & 0x04040404u));
		let ud = unpack4x8unorm(((lo >> 6u) & 0x03030303u) | ((hh >> 1u) & 0x04040404u));
		let sb = unpack2x16float(Q3Meta[m0 + (idx >> 2u)]);
		let sc = sb.x * SCALE7;
${ts.map((t) => `		{
			let xb = xt${t} + (idx << 2u);
			let x0 = X[xb]; let x1 = X[xb + 1u]; let x2 = X[xb + 2u]; let x3 = X[xb + 3u];
			let xsum = dot((x0 + x1) + (x2 + x3), vec4<f32>(1.0));
			acc${t} += sc * (dot(ua, x0) + dot(ub, x1) + dot(uc, x2) + dot(ud, x3)) + sb.y * xsum;
		}`).join("\n")}
	}
${ts.map(reduceAndWrite).join("\n")}
}`;
}

/**
 * Low-register chunk-strided R=1 L=4 6/8-way fused attention Q3A_G64 GEMM for small-T verify & prefill (T <= 8).
 * Reuses the exact 144-byte `Q3APrefillFusedAttnParams` uniform and 7 bindings of `q3aPrefillFusedAttnGemmWGSL`.
 */
export function q3aPrefillSmallTFusedAttnWGSL(
	tileTokens: 4 | 5 | 8,
	useSubgroups = true,
): string {
	validateSmallTTileTokens(tileTokens);
	const L = Q3A_SMALL_T_LANES_PER_ROW;
	const rowsPerWg = Q3A_SMALL_T_ROWS_PER_WG;
	const wgThreads = L * rowsPerWg; // 64
	const ts = Array.from({ length: tileTokens }, (_, i) => i);
	const reduceAndWrite = (t: number) => {
		const red = useSubgroups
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
	return /* wgsl */ `${useSubgroups ? "enable subgroups;\n" : ""}const SCALE7: f32 = ${SCALE7};
struct Q3APrefillFusedAttnParams {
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
@group(0) @binding(0) var<uniform> p: Q3APrefillFusedAttnParams;
@group(0) @binding(1) var<storage, read> Q3Lo2: array<u32>;
@group(0) @binding(2) var<storage, read> Q3Hi1: array<u32>;
@group(0) @binding(3) var<storage, read> Q3Meta: array<u32>;
@group(0) @binding(4) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> KvStageOut: array<f32>;
@group(0) @binding(6) var<storage, read_write> QgrsOut: array<f32>;
var<workgroup> wgRed: array<f32, ${wgThreads}>;
${useSubgroups ? "var<workgroup> wgSgFail: atomic<u32>;\nvar<workgroup> wgSgOk: u32;\n" : ""}@compute @workgroup_size(${L}, ${rowsPerWg}, 1)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,${useSubgroups ? `
	@builtin(subgroup_size) sgSize: u32,
	@builtin(subgroup_invocation_id) sgLane: u32,` : ""}
) {
	let lane = lid.x;
	let rowLocal = lid.y;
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
${useSubgroups ? `	if (lane == 0u && rowLocal == 0u) { atomicStore(&wgSgFail, 0u); }
	workgroupBarrier();
	// A lane can have the right column but belong to another row. Require a complete 32-lane block.
	let localIdx = rowLocal * 4u + lane;
	let sgBase = subgroupBroadcastFirst(localIdx & 32u);
	let mapped = subgroupBallot(localIdx == sgBase + sgLane);
	if (sgSize != 32u || mapped.x != 0xffffffffu) { atomicStore(&wgSgFail, 1u); }
	workgroupBarrier();
	if (lane == 0u && rowLocal == 0u) { wgSgOk = select(0u, 1u, atomicLoad(&wgSgFail) == 0u); }
	let fullSubgroups = workgroupUniformLoad(&wgSgOk) == 1u;\n` : ""}	let isKv = blk < 2u;
	let rLocal = localMBase + rowLocal;
	let wr = bStart + min(rLocal, bRows - 1u);
	let t0 = wg.y * ${tileTokens}u;
	let lastTok = numTokens - 1u;
	let cols4 = cols >> 2u;
${ts.map((t) => `	let xt${t} = xBase + min(t0 + ${t}u, lastTok) * cols4;`).join("\n")}
	let chunksPerRow = cols >> 4u;
	let hiChunksPerRow = cols >> 5u;
	let groupsPerRow = cols >> 6u;
	let c0 = wr * chunksPerRow;
	let h0 = wr * hiChunksPerRow;
	let m0 = wr * groupsPerRow;
	let hiShift = (lane & 1u) * 4u;
${ts.map((t) => `	var acc${t} = 0.0;`).join("\n")}
	for (var idx = lane; idx < chunksPerRow; idx += ${L}u) {
		let lo = Q3Lo2[c0 + idx];
		let hh = Q3Hi1[h0 + (idx >> 1u)] >> hiShift;
		let ua = unpack4x8unorm((lo & 0x03030303u) | ((hh << 2u) & 0x04040404u));
		let ub = unpack4x8unorm(((lo >> 2u) & 0x03030303u) | ((hh << 1u) & 0x04040404u));
		let uc = unpack4x8unorm(((lo >> 4u) & 0x03030303u) | (hh & 0x04040404u));
		let ud = unpack4x8unorm(((lo >> 6u) & 0x03030303u) | ((hh >> 1u) & 0x04040404u));
		let sb = unpack2x16float(Q3Meta[m0 + (idx >> 2u)]);
		let sc = sb.x * SCALE7;
${ts.map((t) => `		{
			let xb = xt${t} + (idx << 2u);
			let x0 = X[xb]; let x1 = X[xb + 1u]; let x2 = X[xb + 2u]; let x3 = X[xb + 3u];
			let xsum = dot((x0 + x1) + (x2 + x3), vec4<f32>(1.0));
			acc${t} += sc * (dot(ua, x0) + dot(ub, x1) + dot(uc, x2) + dot(ud, x3)) + sb.y * xsum;
		}`).join("\n")}
	}
${ts.map(reduceAndWrite).join("\n")}
}`;
}

/** Output rows computed per workgroup by `q3aPrefillSmallTF16ShXGemmWGSL` and `q3aPrefillSmallTF16ShXFusedAttnWGSL` (128 threads/WG). */
export const Q3A_SMALL_T_F16_SHX_ROWS_PER_WG = 32;

/** Supported token tile widths for `q3aPrefillSmallTF16ShX*` kernels (exact tiles 1..8 for linear/adaptive tree verify). */
export type Q3ASmallTF16ShXTileTokens = 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8;

function validateSmallTF16ShXTileTokens(tileTokens: number): asserts tileTokens is Q3ASmallTF16ShXTileTokens {
	if (!Number.isInteger(tileTokens) || tileTokens < 1 || tileTokens > 8) {
		throw new RangeError(`q3aPrefillSmallTF16ShX tileTokens (${tileTokens}) must be an integer in 1..8`);
	}
}

function validateSmallTF16ShXFixedSubgroups32(useSubgroups: boolean, fixedSubgroups32: boolean): void {
	if (typeof fixedSubgroups32 !== "boolean") {
		throw new RangeError("q3aPrefillSmallTF16ShX fixedSubgroups32 must be boolean");
	}
	if (fixedSubgroups32 && !useSubgroups) {
		throw new RangeError("q3aPrefillSmallTF16ShX fixedSubgroups32 requires useSubgroups=true");
	}
}

function smallTF16ShXGroupsPerBlock(tileTokens: Q3ASmallTF16ShXTileTokens): 2 | 4 {
	// G=4 (256 cols/barrier) maximizes barrier amortization for T=1/2/3/4/6 while G=2 (128 cols/barrier) keeps shX <= 2 KiB for T=5/7/8.
	return tileTokens === 5 || tileTokens >= 7 ? 2 : 4;
}

/** Dispatch helper for `q3aPrefillSmallTF16ShXGemmWGSL`: exact 16-byte `Q3APrefillParams` uniform with 32 rows/WG. */
export function q3aPrefillSmallTF16ShXGemmDispatch(
	rows: number,
	cols: number,
	numTokens: number,
	tileTokens: Q3ASmallTF16ShXTileTokens,
	softcap = 0,
): Q3APrefillGemmDispatch {
	validateSmallTF16ShXTileTokens(tileTokens);
	const base = q3aPrefillGemmDispatch(rows, cols, numTokens, softcap);
	// A finite JS number can overflow the f32 uniform or silently disable a positive cap.
	const f32Cap = Math.fround(softcap);
	if (!Number.isFinite(f32Cap) || (softcap > 0 && f32Cap === 0)) {
		throw new RangeError(`q3aPrefillSmallTF16ShXGemm softcap (${softcap}) is outside the f32 range`);
	}
	const wgX = Math.ceil(rows / Q3A_SMALL_T_F16_SHX_ROWS_PER_WG);
	const wgY = Math.ceil(numTokens / tileTokens);
	if (wgX < 1 || wgX > 65535 || wgY < 1 || wgY > 65535) {
		throw new RangeError(`q3aPrefillSmallTF16ShXGemm dispatch (${wgX}, ${wgY}) exceeds WebGPU limits`);
	}
	return { uniform: base.uniform, wgX, wgY };
}

/** Dispatch helper for `q3aPrefillSmallTF16ShXFusedAttnWGSL`: exact 144-byte `Q3APrefillFusedAttnParams` with 32 rows/WG. */
export function q3aPrefillSmallTF16ShXFusedAttnDispatch(
	cfg: Q4PrefillFusedAttnCallConfig,
	tileTokens: Q3ASmallTF16ShXTileTokens,
): Q3APrefillFusedAttnDispatch {
	validateSmallTF16ShXTileTokens(tileTokens);
	validateSmallTInt("cols", cfg.cols, 64, 0xffffff);
	if (cfg.cols % 64 !== 0) throw new RangeError(`q3aPrefillSmallTF16ShXFusedAttn cols (${cfg.cols}) must be divisible by 64`);
	validateSmallTInt("numTokens", cfg.numTokens, 1, 65535 * tileTokens);
	validateSmallTInt("xSlot1OffVec4", cfg.xSlot1OffVec4, 0, 0xffffffff);
	validateSmallTInt("xSlot2OffVec4", cfg.xSlot2OffVec4, 0, 0xffffffff);
	const wgStarts = new Uint32Array(8);
	let wgX = 0;
	for (let b = 0; b < 8; b++) {
		const r = cfg.layout.rows[b]!;
		validateSmallTInt(`layout.rows[${b}]`, r, 0, 0xffffff);
		validateSmallTInt(`layout.starts[${b}]`, cfg.layout.starts[b]!, 0, 0xffffffff);
		validateSmallTInt(`outOffsetsF32[${b}]`, cfg.outOffsetsF32[b]!, 0, 0xffffffff);
		wgStarts[b] = wgX;
		if (r > 0) wgX += Math.ceil(r / Q3A_SMALL_T_F16_SHX_ROWS_PER_WG);
	}
	if (wgX < 1 || wgX > 65535) throw new RangeError(`q3aPrefillSmallTF16ShXFusedAttn wgX (${wgX}) must be in 1..65535`);
	const wgY = Math.ceil(cfg.numTokens / tileTokens);
	if (wgY > 65535) throw new RangeError(`q3aPrefillSmallTF16ShXFusedAttn wgY (${wgY}) exceeds 65535`);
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

function emitSmallTF16ShXGroupLoop(
	tileTokens: Q3ASmallTF16ShXTileTokens,
	xBaseExpr: string,
	useSubgroups: boolean,
	fixedSubgroups32: boolean,
): string {
	const G = smallTF16ShXGroupsPerBlock(tileTokens);
	const wgThreads = Q3A_SMALL_T_LANES_PER_ROW * Q3A_SMALL_T_F16_SHX_ROWS_PER_WG; // 128
	const vec4PerTokBlk = G * 16; // 32 (G=2) or 64 (G=4), always power of 2
	const vec4Shift = G === 4 ? 6 : 5;
	const vec4Mask = vec4PerTokBlk - 1;
	const chunksPerBlk = G * 4;
	const xItems = tileTokens * vec4PerTokBlk; // 128, 160, 256, or 384
	const loadRounds = Math.ceil(xItems / wgThreads);
	const ts = Array.from({ length: tileTokens }, (_, i) => i);
	const gs = Array.from({ length: G }, (_, i) => i);
	// Bit-exact ((s0 + s2) + (s1 + s3)) chunk-sum reduction order across both fullSubgroups and workgroup fallback paths.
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
			`\t\t\tshX[i] = vec4<f16>(clamp(xv, vec4<f32>(-65504.0), vec4<f32>(65504.0)));`,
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
			`\t\t\t\tshX[i] = vec4<f16>(clamp(xv, vec4<f32>(-65504.0), vec4<f32>(65504.0)));`,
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
	// Unroll each group with a uniform `g0 + gi < groupsPerRow` fence: preserves constant shX offsets while
	// preventing cross-group weight hoisting and register spilling on Metal-3.
	const groupSteps = gs
		.map(
			(gi) => `\t\tif (g0 + ${gi}u < groupsPerRow) {
			let g = g0 + ${gi}u;
			let idx = g * 4u + lane;
			let lo = Q3Lo2[c0 + idx];
			let hh = Q3Hi1[h0 + (idx >> 1u)] >> hiShift;
			// Exact 0-ULP IEEE-754 f16 bitcast unpack for 3-bit integers q in 0..7:
			// 0x6000 = 512.0h (1 ULP = 0.5h), so bitcast<vec2<f16>>(((w << 1u) & 0x000e000eu) | 0x60006000u)
			// yields exact vec2<f16>(512.0 + q0, 512.0 + q2); subtracting 515.5h (0x6007, exact) produces
			// bit-identical f16(q) - 3.5h without 16 scalar u32->f16 casts.
			// span * q/7 + lo = span * (q - 3.5)/7 + (lo + span/2).
			let w_ua = (lo & 0x03030303u) | ((hh << 2u) & 0x04040404u);
			let w_ub = ((lo >> 2u) & 0x03030303u) | ((hh << 1u) & 0x04040404u);
			let w_uc = ((lo >> 4u) & 0x03030303u) | (hh & 0x04040404u);
			let w_ud = ((lo >> 6u) & 0x03030303u) | ((hh >> 1u) & 0x04040404u);
			let pa0 = bitcast<vec2<f16>>(((w_ua << 1u) & 0x000e000eu) | 0x60006000u) - biasH;
			let pa1 = bitcast<vec2<f16>>(((w_ua >> 7u) & 0x000e000eu) | 0x60006000u) - biasH;
			let ua = vec4<f16>(pa0.x, pa1.x, pa0.y, pa1.y);
			let pb0 = bitcast<vec2<f16>>(((w_ub << 1u) & 0x000e000eu) | 0x60006000u) - biasH;
			let pb1 = bitcast<vec2<f16>>(((w_ub >> 7u) & 0x000e000eu) | 0x60006000u) - biasH;
			let ub = vec4<f16>(pb0.x, pb1.x, pb0.y, pb1.y);
			let pc0 = bitcast<vec2<f16>>(((w_uc << 1u) & 0x000e000eu) | 0x60006000u) - biasH;
			let pc1 = bitcast<vec2<f16>>(((w_uc >> 7u) & 0x000e000eu) | 0x60006000u) - biasH;
			let uc = vec4<f16>(pc0.x, pc1.x, pc0.y, pc1.y);
			let pd0 = bitcast<vec2<f16>>(((w_ud << 1u) & 0x000e000eu) | 0x60006000u) - biasH;
			let pd1 = bitcast<vec2<f16>>(((w_ud >> 7u) & 0x000e000eu) | 0x60006000u) - biasH;
			let ud = vec4<f16>(pd0.x, pd1.x, pd0.y, pd1.y);
			let sb = unpack2x16float(Q3Meta[m0 + g]);
			let sc = sb.x * SCALE7;
			let mid = sb.y + sb.x * 0.5;
${ts
	.map(
		(t) => `\t\t\t{
				let sbOff = ${t * vec4PerTokBlk + gi * 16}u + chOff;
				// Widen before multiplying. A lane can sum 16 * 3.5 * 65504, well beyond finite f16.
				let dp = dot(vec4<f32>(ua), vec4<f32>(shX[sbOff])) +
					dot(vec4<f32>(ub), vec4<f32>(shX[sbOff + 1u])) +
					dot(vec4<f32>(uc), vec4<f32>(shX[sbOff + 2u])) +
					dot(vec4<f32>(ud), vec4<f32>(shX[sbOff + 3u]));
				acc${t} += sc * dp + mid * shXSum[${t * chunksPerBlk + gi * 4}u + lane];
			}`,
	)
	.join("\n")}
		}`,
		)
		.join("\n");
	return `\tlet biasH = vec2<f16>(515.5h);
	let chOff = lane * 4u;
	for (var g0 = 0u; g0 < groupsPerRow; g0 += ${G}u) {
		let g0Vec = g0 * 16u;
${loadAndSum}
		workgroupBarrier();
${groupSteps}
		workgroupBarrier();
	}`;
}

/**
 * Shared-X FP16 small-T Q3A_G64 GEMM (`@workgroup_size(4, 32, 1)`, 32 rows per workgroup).
 * Unpacks exact centered dyadic 3-bit weights `f16(q) - 3.5h` and accumulates the products in f32.
 * Peak workgroup storage (T=6, G=4): 3,456 B (`shX` 3,072 B + `shXSum` 384 B) in `fixedSubgroups32` mode
 * (zero `wgRed`, zero startup barriers), 3,968 B in workgroup fallback (`+ wgRed` 512 B), or 3,976 B data /
 * 4,000 B WebGPU 16-byte-aligned (`+ wgSgFail`/`wgSgOk`, 16 B each) in portable subgroup mode.
 * All three execution paths (`fixedSubgroups32`, portable subgroups, workgroup fallback) are 0-ULP bit-exact.
 */
export function q3aPrefillSmallTF16ShXGemmWGSL(
	tileTokens: Q3ASmallTF16ShXTileTokens,
	addResidual = false,
	useSubgroups = true,
	fixedSubgroups32 = false,
): string {
	validateSmallTF16ShXTileTokens(tileTokens);
	validateSmallTF16ShXFixedSubgroups32(useSubgroups, fixedSubgroups32);
	const G = smallTF16ShXGroupsPerBlock(tileTokens);
	const L = Q3A_SMALL_T_LANES_PER_ROW;
	const rowsPerWg = Q3A_SMALL_T_F16_SHX_ROWS_PER_WG;
	const wgThreads = L * rowsPerWg;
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
			let v = select(s, p.softcap * tanh(clamp(s / p.softcap, -20.0, 20.0)), p.softcap > 0.0);
			let outIdx = gt * p.rows + gRow;
			${store}
		}
	}`;
	};
	const header = `${fixedSubgroups32 ? "requires subgroup_id;\n" : ""}${useSubgroups ? "enable subgroups;\n" : ""}enable f16;`;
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
	// Require every 32-lane subgroup to cover an exact contiguous 32-thread block [32k..32k+31].
	let sgBase = subgroupBroadcastFirst(tid & 0xffffffe0u);
	let mapped = subgroupBallot(tid == sgBase + sgLane);
	if (sgSize != 32u || mapped.x != 0xffffffffu) { atomicStore(&wgSgFail, 1u); }
	workgroupBarrier();
	if (tid == 0u) { wgSgOk = select(0u, 1u, atomicLoad(&wgSgFail) == 0u); }
	let fullSubgroups = workgroupUniformLoad(&wgSgOk) == 1u;` : ""}`;
	return /* wgsl */ `${header}
const SCALE7: f32 = ${SMALL_T_F16_SCALE7};
struct Q3APrefillParams { rows: u32, cols: u32, numTokens: u32, softcap: f32 }
@group(0) @binding(0) var<uniform> p: Q3APrefillParams;
@group(0) @binding(1) var<storage, read> Q3Lo2: array<u32>;
@group(0) @binding(2) var<storage, read> Q3Hi1: array<u32>;
@group(0) @binding(3) var<storage, read> Q3Meta: array<u32>;
@group(0) @binding(4) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> Y: array<f32>;
var<workgroup> shX: array<vec4<f16>, ${tileTokens * G * 16}>;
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
	let chunksPerRow = p.cols >> 4u;
	let hiChunksPerRow = p.cols >> 5u;
	let groupsPerRow = p.cols >> 6u;
	let c0 = wr * chunksPerRow;
	let h0 = wr * hiChunksPerRow;
	let m0 = wr * groupsPerRow;
	let hiShift = (lane & 1u) * 4u;
${ts.map((t) => `	var acc${t} = 0.0;`).join("\n")}
${emitSmallTF16ShXGroupLoop(tileTokens, "", useSubgroups, fixedSubgroups32)}
${ts.map(reduceAndWrite).join("\n")}
}`;
}

/**
 * Shared-X FP16 small-T 6/8-way fused attention Q3A_G64 GEMM (`@workgroup_size(4, 32, 1)`, 32 rows per workgroup).
 * Uses the same block storage and synchronization as `q3aPrefillSmallTF16ShXGemmWGSL`.
 * Reuses the exact 144-byte `Q3APrefillFusedAttnParams` uniform and 7 bindings of `q3aPrefillFusedAttnGemmWGSL`.
 */
export function q3aPrefillSmallTF16ShXFusedAttnWGSL(
	tileTokens: Q3ASmallTF16ShXTileTokens,
	useSubgroups = true,
	fixedSubgroups32 = false,
): string {
	validateSmallTF16ShXTileTokens(tileTokens);
	validateSmallTF16ShXFixedSubgroups32(useSubgroups, fixedSubgroups32);
	const G = smallTF16ShXGroupsPerBlock(tileTokens);
	const L = Q3A_SMALL_T_LANES_PER_ROW;
	const rowsPerWg = Q3A_SMALL_T_F16_SHX_ROWS_PER_WG;
	const wgThreads = L * rowsPerWg;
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
	const header = `${fixedSubgroups32 ? "requires subgroup_id;\n" : ""}${useSubgroups ? "enable subgroups;\n" : ""}enable f16;`;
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
	// Require every 32-lane subgroup to cover an exact contiguous 32-thread block [32k..32k+31].
	let sgBase = subgroupBroadcastFirst(tid & 0xffffffe0u);
	let mapped = subgroupBallot(tid == sgBase + sgLane);
	if (sgSize != 32u || mapped.x != 0xffffffffu) { atomicStore(&wgSgFail, 1u); }
	workgroupBarrier();
	if (tid == 0u) { wgSgOk = select(0u, 1u, atomicLoad(&wgSgFail) == 0u); }
	let fullSubgroups = workgroupUniformLoad(&wgSgOk) == 1u;\n`
		: "";
	return /* wgsl */ `${header}
const SCALE7: f32 = ${SMALL_T_F16_SCALE7};
struct Q3APrefillFusedAttnParams {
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
@group(0) @binding(0) var<uniform> p: Q3APrefillFusedAttnParams;
@group(0) @binding(1) var<storage, read> Q3Lo2: array<u32>;
@group(0) @binding(2) var<storage, read> Q3Hi1: array<u32>;
@group(0) @binding(3) var<storage, read> Q3Meta: array<u32>;
@group(0) @binding(4) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> KvStageOut: array<f32>;
@group(0) @binding(6) var<storage, read_write> QgrsOut: array<f32>;
var<workgroup> shX: array<vec4<f16>, ${tileTokens * G * 16}>;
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
	let chunksPerRow = cols >> 4u;
	let hiChunksPerRow = cols >> 5u;
	let groupsPerRow = cols >> 6u;
	let c0 = wr * chunksPerRow;
	let h0 = wr * hiChunksPerRow;
	let m0 = wr * groupsPerRow;
	let hiShift = (lane & 1u) * 4u;
${ts.map((t) => `	var acc${t} = 0.0;`).join("\n")}
${emitSmallTF16ShXGroupLoop(tileTokens, "xBase + ", useSubgroups, fixedSubgroups32)}
${ts.map(reduceAndWrite).join("\n")}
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
	const adapterInfo = (device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }).adapterInfo;
	const minSg = adapterInfo?.subgroupMinSize ?? 0;
	const maxSg = adapterInfo?.subgroupMaxSize ?? 0;
	const hasSg = device.features.has("subgroups");
	const hasSgId = globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("subgroup_id") ?? false;
	const usesFixedSubgroups32 = hasSg && hasSgId && minSg === 32 && maxSg === 32;
	const out = {
		variant,
		usesFixedSubgroups32,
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
	} as Q3APrefillGemmPipelines;
	const lazy = (key: "smallTGemm4" | "smallTGemm5" | "smallTGemm8" | "smallTFusedAttn4" | "smallTFusedAttn5" | "smallTFusedAttn8", build: () => GPUComputePipeline) => {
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
	lazy("smallTGemm4", () => make("q3a_prefill_smallt_gemm_t4", q3aPrefillSmallTGemmWGSL(4, false, hasSg)));
	lazy("smallTGemm5", () => make("q3a_prefill_smallt_gemm_t5", q3aPrefillSmallTGemmWGSL(5, false, hasSg)));
	lazy("smallTGemm8", () => make("q3a_prefill_smallt_gemm_t8", q3aPrefillSmallTGemmWGSL(8, false, hasSg)));
	lazy("smallTFusedAttn4", () => make("q3a_prefill_smallt_fused_t4", q3aPrefillSmallTFusedAttnWGSL(4, hasSg)));
	lazy("smallTFusedAttn5", () => make("q3a_prefill_smallt_fused_t5", q3aPrefillSmallTFusedAttnWGSL(5, hasSg)));
	lazy("smallTFusedAttn8", () => make("q3a_prefill_smallt_fused_t8", q3aPrefillSmallTFusedAttnWGSL(8, hasSg)));
	const lazyOpt = (
		key:
			| "smallTGemmF16ShX1"
			| "smallTGemmF16ShX2"
			| "smallTGemmF16ShX3"
			| "smallTGemmF16ShX4"
			| "smallTGemmF16ShX5"
			| "smallTGemmF16ShX6"
			| "smallTGemmF16ShX7"
			| "smallTGemmF16ShX8"
			| "smallTFusedAttnF16ShX1"
			| "smallTFusedAttnF16ShX2"
			| "smallTFusedAttnF16ShX3"
			| "smallTFusedAttnF16ShX4"
			| "smallTFusedAttnF16ShX5"
			| "smallTFusedAttnF16ShX6"
			| "smallTFusedAttnF16ShX7"
			| "smallTFusedAttnF16ShX8",
		build: () => GPUComputePipeline | null,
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
	const allowF16SmallT = hasF16 && !opts.forceF32 && variant !== "f32_bk16";
	const f16SgTag = usesFixedSubgroups32 ? "_fsg32" : hasSg ? "_sg" : "_wg";
	lazyOpt("smallTGemmF16ShX1", () => allowF16SmallT ? make(`q3a_prefill_smallt_f16shx_gemm_t1${f16SgTag}`, q3aPrefillSmallTF16ShXGemmWGSL(1, false, hasSg, usesFixedSubgroups32)) : null);
	lazyOpt("smallTGemmF16ShX2", () => allowF16SmallT ? make(`q3a_prefill_smallt_f16shx_gemm_t2${f16SgTag}`, q3aPrefillSmallTF16ShXGemmWGSL(2, false, hasSg, usesFixedSubgroups32)) : null);
	lazyOpt("smallTGemmF16ShX3", () => allowF16SmallT ? make(`q3a_prefill_smallt_f16shx_gemm_t3${f16SgTag}`, q3aPrefillSmallTF16ShXGemmWGSL(3, false, hasSg, usesFixedSubgroups32)) : null);
	lazyOpt("smallTGemmF16ShX4", () => allowF16SmallT ? make(`q3a_prefill_smallt_f16shx_gemm_t4${f16SgTag}`, q3aPrefillSmallTF16ShXGemmWGSL(4, false, hasSg, usesFixedSubgroups32)) : null);
	lazyOpt("smallTGemmF16ShX5", () => allowF16SmallT ? make(`q3a_prefill_smallt_f16shx_gemm_t5${f16SgTag}`, q3aPrefillSmallTF16ShXGemmWGSL(5, false, hasSg, usesFixedSubgroups32)) : null);
	lazyOpt("smallTGemmF16ShX6", () => allowF16SmallT ? make(`q3a_prefill_smallt_f16shx_gemm_t6${f16SgTag}`, q3aPrefillSmallTF16ShXGemmWGSL(6, false, hasSg, usesFixedSubgroups32)) : null);
	lazyOpt("smallTGemmF16ShX7", () => allowF16SmallT ? make(`q3a_prefill_smallt_f16shx_gemm_t7${f16SgTag}`, q3aPrefillSmallTF16ShXGemmWGSL(7, false, hasSg, usesFixedSubgroups32)) : null);
	lazyOpt("smallTGemmF16ShX8", () => allowF16SmallT ? make(`q3a_prefill_smallt_f16shx_gemm_t8${f16SgTag}`, q3aPrefillSmallTF16ShXGemmWGSL(8, false, hasSg, usesFixedSubgroups32)) : null);
	lazyOpt("smallTFusedAttnF16ShX1", () => allowF16SmallT ? make(`q3a_prefill_smallt_f16shx_fused_t1${f16SgTag}`, q3aPrefillSmallTF16ShXFusedAttnWGSL(1, hasSg, usesFixedSubgroups32)) : null);
	lazyOpt("smallTFusedAttnF16ShX2", () => allowF16SmallT ? make(`q3a_prefill_smallt_f16shx_fused_t2${f16SgTag}`, q3aPrefillSmallTF16ShXFusedAttnWGSL(2, hasSg, usesFixedSubgroups32)) : null);
	lazyOpt("smallTFusedAttnF16ShX3", () => allowF16SmallT ? make(`q3a_prefill_smallt_f16shx_fused_t3${f16SgTag}`, q3aPrefillSmallTF16ShXFusedAttnWGSL(3, hasSg, usesFixedSubgroups32)) : null);
	lazyOpt("smallTFusedAttnF16ShX4", () => allowF16SmallT ? make(`q3a_prefill_smallt_f16shx_fused_t4${f16SgTag}`, q3aPrefillSmallTF16ShXFusedAttnWGSL(4, hasSg, usesFixedSubgroups32)) : null);
	lazyOpt("smallTFusedAttnF16ShX5", () => allowF16SmallT ? make(`q3a_prefill_smallt_f16shx_fused_t5${f16SgTag}`, q3aPrefillSmallTF16ShXFusedAttnWGSL(5, hasSg, usesFixedSubgroups32)) : null);
	lazyOpt("smallTFusedAttnF16ShX6", () => allowF16SmallT ? make(`q3a_prefill_smallt_f16shx_fused_t6${f16SgTag}`, q3aPrefillSmallTF16ShXFusedAttnWGSL(6, hasSg, usesFixedSubgroups32)) : null);
	lazyOpt("smallTFusedAttnF16ShX7", () => allowF16SmallT ? make(`q3a_prefill_smallt_f16shx_fused_t7${f16SgTag}`, q3aPrefillSmallTF16ShXFusedAttnWGSL(7, hasSg, usesFixedSubgroups32)) : null);
	lazyOpt("smallTFusedAttnF16ShX8", () => allowF16SmallT ? make(`q3a_prefill_smallt_f16shx_fused_t8${f16SgTag}`, q3aPrefillSmallTF16ShXFusedAttnWGSL(8, hasSg, usesFixedSubgroups32)) : null);
	return out;
}
