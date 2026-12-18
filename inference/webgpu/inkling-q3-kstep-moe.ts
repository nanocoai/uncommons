// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/webgpu/inkling-q3-kstep-moe.ts
//
// Sub-12 GB Q3_G64 Symmetric MSE-Clipped (3.25 bpw) GPU Streaming Re-Quantizer + Zero-Barrier
// 8-Lane TILE_M=8 Batched K-Step MoE Kernels (K = 1..8) for Inkling 2 Mini (H=2304, I=1152, E=128).
//
// Real-weight motivation (published thinkingmachines/Inkling-2-Mini@fcd43a4 Layer 0 NVFP4 experts,
// kurtosis = 3.15):
//   - Q2_G64 min-max (2.50 bpw): 0.9100 weight cos / 0.7767 MoE FFN cos (too lossy for full-model).
//   - Q3_G64 sym-MSE (3.25 bpw): 0.9819 weight cos / 0.9511 MoE FFN cos (>5x lower squared error),
//     zero runtime Hadamard overhead, shrinking full published Inkling 2 Mini (with Q4 dense) from
//     17.59 GB down to ~11.9 GB (-5.7 GB) and cutting MoE traffic 1.48x (1.839 -> 1.242 GB/tok).
//
// Planar byte-striped layout (32 weights/pair = 12 bytes; 64 weights/group + 1 f16 scale = 3.25 bpw):
//   - Lo: array<vec2<u32>> (low 2 bits byte-striped, 64B coalesced burst per 8 lanes)
//   - Hi: array<u32>       (high 1 bit byte-striped, 32B coalesced burst per 8 lanes)
//   - Sc: array<u32>       (2 packed FP16 symmetric scales per 128 weights; val = (q - 3.5) * scale)
// Every WGSL kernel fits in <= 7 storage buffers/stage, uses 100% WebGPU 1.0 portable
// `unpack4x8unorm` decoding, zero-barrier `subgroupShuffleXor` reduction (with portable workgroup
// fallback), and drop-in `BUILD_KSTEP_TILES_WGSL` / `REDUCE_TOKENS_WGSL` compatibility.

import { MXFP8_GROUP, NVFP4_GROUP } from "./fp-formats.ts";
import { REDUCE_TOKENS_WGSL } from "./nvfp4-grouped-moe.ts";
import {
	BUILD_KSTEP_TILES_WGSL,
	KSTEP_BN_DOWN,
	KSTEP_BN_GATEUP,
	KSTEP_LANES,
	KSTEP_ROW_GROUPS,
	type KStepMoePipelineOptions,
} from "./nvfp4-kstep-moe.ts";
import { fromF16Bits, toF16Bits } from "./q4.ts";

export const Q3_GROUP_SIZE = 64;
export const Q3_BPW = 3.25;
export const Q3_MSE_CLIPS = [1.0, 0.85, 0.72, 0.6] as const;

export const Q3_M2_EXACT_ROW_GROUPS = 4; // @workgroup_size(8, 4, 1) = 32 threads (1 Apple Metal subgroup)
export const Q3_M2_EXACT_WG_SIZE = KSTEP_LANES * Q3_M2_EXACT_ROW_GROUPS;
export const Q3_M2_EXACT_BN_GATEUP = Q3_M2_EXACT_ROW_GROUPS; // 4 (gate, up) pairs/WG -> wgX = 288 on I=1152
export const Q3_M2_EXACT_BN_DOWN = Q3_M2_EXACT_ROW_GROUPS * 2; // 8 hidden rows/WG -> wgX = 288 on H=2304
export const Q3_M2_TILE_M = 2;
export const Q3_M2_WG_SIZE = 64;
export const Q3_M2_GU_LANES = 8;
export const Q3_M2_GU_WG_Y = 8; // @workgroup_size(8, 8, 1) = 64 threads (2 Apple Metal subgroups)
export const Q3_M2_BN_GATEUP = 8; // 8 (gate, up) pairs/WG -> wgX = 144 on I=1152
export const Q3_M2_DN_LANES = 4; // exact divisor of I/32 = 36 (9 iters, zero 50% tail waste)
export const Q3_M2_DN_WG_Y = 16; // @workgroup_size(4, 16, 1) = 64 threads (2 Apple Metal subgroups)
export const Q3_M2_BN_DOWN = 32; // 16 groups * 2 rows/group = 32 rows/WG -> wgX = 72 on H=2304

export const Q3_G16_WG_SIZE = 64; // 2 Apple Metal subgroups
export const Q3_G16_GU_LANES = 32; // 16w/lane * 32 lanes = 128B full-cacheline Lo, single subgroupAdd
export const Q3_G16_GU_WG_Y = 2; // @workgroup_size(32, 2, 1) = 64 threads
export const Q3_G16_BN_GATEUP = 2; // 2 (gate, up) pairs/WG -> wgX = 576 on I=1152
export const Q3_G16_DN_LANES = 16; // 16w/lane * 16 lanes = 64B Lo, avoids L=32 75% tail on I=1152
export const Q3_G16_DN_WG_Y = 4; // @workgroup_size(16, 4, 1) = 64 threads
export const Q3_G16_BN_DOWN = 8; // 4 groups * 2 rows/group = 8 rows/WG -> wgX = 288 on H=2304

export const Q3_PREFILL_BM = 64; // 64 raw rows/WG: 32 (gate, up) pairs in gateUp, 64 hidden outputs in down
export const Q3_PREFILL_BN_GATEUP = 32; // intermediate channels per WG -> wgX = 36 on I=1152
export const Q3_PREFILL_BN_DOWN = 64; // hidden channels per WG -> wgX = 36 on H=2304
export const Q3_PREFILL_BK = 64; // 1 full Q3_G64 scale group = 2 pairs of 32 weights
export const Q3_PREFILL_M8_TILE_M = 8; // @workgroup_size(16, 4, 1) = 64 threads (reuses TILE_M=8 KStepExpertTile)
export const Q3_PREFILL_M16_TILE_M = 16; // @workgroup_size(16, 8, 1) = 128 threads (80-byte Q3PrefillTile16, mPerT=2)
export const Q3_PREFILL_M16_TILE_BYTES = 80;
export const Q3_PREFILL_M32_TILE_M = 32; // @workgroup_size(16, 8, 1) = 128 threads (144-byte Q3PrefillTile32)
export const Q3_PREFILL_M32_TILE_BYTES = 144;
export const Q3_PREFILL_M8_SMEM_BYTES = 9888; // (64*17 + 8*17)*8 + 3*8*4
export const Q3_PREFILL_M16_SMEM_BYTES = 11072; // (64*17 + 16*17)*8 + 3*16*4
export const Q3_PREFILL_M32_SMEM_BYTES = 13440; // (64*17 + 32*17)*8 + 3*32*4
export const Q3_PREFILL_F32X_M8_SMEM_BYTES = 10976; // (64*17)*8 + (8*17)*16 + 3*8*4
export const Q3_PREFILL_F32X_M16_SMEM_BYTES = 13248; // (64*17)*8 + (16*17)*16 + 3*16*4
export const Q3_PREFILL_F32X_M32_SMEM_BYTES = 17792; // (64*17)*8 + (32*17)*16 + 3*32*4

export const Q3_ROWS4_ROW_GROUPS = 32; // @workgroup_size(8, 32, 1) = 256 threads, 4 raw rows per thread
export const Q3_ROWS4_BN_GATEUP = Q3_ROWS4_ROW_GROUPS * 2; // (gate, up) pairs/WG -> wgX = 18 on I=1152
export const Q3_ROWS4_BN_DOWN = Q3_ROWS4_ROW_GROUPS * 4; // hidden rows/WG -> wgX = 18 on H=2304

export interface Q3PackedTensor {
	experts: number;
	rowsPerExpert: number;
	cols: number;
	/** Low 2 bits byte-striped (16 weights/u32): `[experts * rowsPerExpert * (cols / 16)]`. */
	lo: Uint32Array;
	/** High 1 bit byte-striped (32 weights/u32): `[experts * rowsPerExpert * (cols / 32)]`. */
	hi: Uint32Array;
	/** Packed pairs of FP16 scales (2 groups of 64 = 128 weights/u32): `[experts * rowsPerExpert * (cols / 128)]`. */
	scales: Uint32Array;
}

export interface Q3RequantDispatch {
	uniform: ArrayBuffer;
	wgX: number;
	wgY: number;
	totalPairs128: number;
	loBytes: number;
	hiBytes: number;
	scalesBytes: number;
}

export interface Q3PrefillF16Pipelines {
	readonly buildTilesFastM8: GPUComputePipeline;
	readonly buildTilesM16: GPUComputePipeline;
	readonly buildTilesM32: GPUComputePipeline;
	readonly gateUpM8: GPUComputePipeline;
	readonly downM8: GPUComputePipeline;
	readonly gateUpM16: GPUComputePipeline;
	readonly downM16: GPUComputePipeline;
	readonly gateUpM32: GPUComputePipeline;
	readonly downM32: GPUComputePipeline;
}

export interface Q3PrefillRows4Pipelines {
	readonly gateUp: GPUComputePipeline;
	readonly down: GPUComputePipeline;
}

export interface Q3KStepPipelines {
	readonly usesSubgroups: boolean;
	readonly usesSubgroupsM2: boolean;
	readonly usesSubgroupsG16: boolean;
	/** True when `buildTilesM2` uses the fixed-32-lane subgroup planner (`Q3_BUILD_TILES_M2_SG32_WGSL`). */
	readonly usesBuildTilesM2Sg32?: boolean;
	readonly nvfp4ToQ3: GPUComputePipeline;
	readonly mxfp8ToQ3: GPUComputePipeline;
	readonly buildTiles: GPUComputePipeline;
	/** Portable WebGPU 1.0 O(totalPairs / 128) atomic-histogram TILE_M=8 planner (0 subgroups, 10,240 B smem). */
	readonly buildTilesFastM8: GPUComputePipeline;
	readonly buildTilesM2: GPUComputePipeline;
	readonly gateUp: GPUComputePipeline;
	readonly down: GPUComputePipeline;
	readonly gateUpDirect: GPUComputePipeline;
	readonly downDirect: GPUComputePipeline;
	readonly gateUpG16: GPUComputePipeline;
	readonly downG16: GPUComputePipeline;
	readonly gateUpG16Direct: GPUComputePipeline;
	readonly downG16Direct: GPUComputePipeline;
	readonly gateUpM2: GPUComputePipeline;
	readonly downM2: GPUComputePipeline;
	readonly gateUpM2Direct: GPUComputePipeline;
	readonly downM2Direct: GPUComputePipeline;
	/** 0-ULP bit-exact 32-thread 8-lane TILE_M=2 Q3_G64 decode kernels (wgX via q3M2Exact*WorkgroupsX). */
	readonly gateUpM2Exact: GPUComputePipeline;
	readonly downM2Exact: GPUComputePipeline;
	readonly gateUpM2ExactDirect: GPUComputePipeline;
	readonly downM2ExactDirect: GPUComputePipeline;
	readonly reduceTokens: GPUComputePipeline;
}

const REQUANT_WG_SIZE = 64;
const range = (n: number) => Array.from({ length: n }, (_, i) => i);

function boundedInt(name: string, val: number, min: number, max: number): void {
	if (!Number.isSafeInteger(val) || val < min || val > max) {
		throw new RangeError(`${name} (${val}) must be an integer in [${min}, ${max}]`);
	}
}

export function q3ByteLength(experts: number, rowsPerExpert: number, cols: number): number {
	boundedInt("experts", experts, 1, 0xffffff);
	boundedInt("rowsPerExpert", rowsPerExpert, 1, 0xffffff);
	boundedInt("cols", cols, 128, 0xffffff);
	if (cols % 128 !== 0) throw new RangeError(`Q3_G64 requires cols (${cols}) divisible by 128`);
	const totalRows = experts * rowsPerExpert;
	return totalRows * (cols / 4) + totalRows * (cols / 8) + totalRows * (cols / 32);
}

/** Exact CPU symmetric MSE-clipped Q3_G64 quantizer matching GPU `nvfp4ToQ3` / `mxfp8ToQ3`. */
export function quantizeQ3Cpu(
	src: Float32Array,
	experts: number,
	rowsPerExpert: number,
	cols: number,
): Q3PackedTensor {
	boundedInt("experts", experts, 1, 0xffffff);
	boundedInt("rowsPerExpert", rowsPerExpert, 1, 0xffffff);
	boundedInt("cols", cols, 128, 0xffffff);
	if (cols % 128 !== 0) throw new RangeError(`Q3_G64 requires cols (${cols}) divisible by 128`);
	const totalRows = experts * rowsPerExpert;
	if (src.length !== totalRows * cols) {
		throw new RangeError(`src.length (${src.length}) !== experts*rows*cols (${totalRows * cols})`);
	}

	const loWordsPerRow = cols / 16;
	const hiWordsPerRow = cols / 32;
	const scWordsPerRow = cols / 128;
	const lo = new Uint32Array(totalRows * loWordsPerRow);
	const hi = new Uint32Array(totalRows * hiWordsPerRow);
	const scales = new Uint32Array(totalRows * scWordsPerRow);

	const quantGroup64 = (baseOff: number, loOff: number, hiOff: number): number => {
		let am = 0;
		for (let k = 0; k < 64; k++) {
			const v = src[baseOff + k]!;
			if (!Number.isFinite(v)) throw new RangeError(`Non-finite input weight at index ${baseOff + k}`);
			const av = Math.abs(v);
			if (av > am) am = av;
		}
		let bestErr = Number.POSITIVE_INFINITY;
		let bestBits = 0;
		let bestSc = 0;
		for (let ci = 0; ci < Q3_MSE_CLIPS.length; ci++) {
			const bits = toF16Bits((am * Q3_MSE_CLIPS[ci]!) / 3.5);
			const sc = fromF16Bits(bits);
			const inv = sc > 0 ? 1.0 / sc : 0;
			let err = 0;
			for (let k = 0; k < 64; k++) {
				const v = src[baseOff + k]!;
				const qRaw = inv > 0 ? Math.floor(v * inv + 4.0) : 0; // floor(v/sc + 3.5 + 0.5)
				const q = qRaw < 0 ? 0 : qRaw > 7 ? 7 : qRaw;
				const d = (q - 3.5) * sc - v;
				err += d * d;
			}
			if (err < bestErr) {
				bestErr = err;
				bestBits = bits;
				bestSc = sc;
			}
		}
		const inv = bestSc > 0 ? 1.0 / bestSc : 0;
		for (let pair = 0; pair < 2; pair++) {
			let lo0 = 0;
			let lo1 = 0;
			let hiW = 0;
			const pBase = baseOff + pair * 32;
			for (let b = 0; b < 16; b++) {
				const qRaw0 = inv > 0 ? Math.floor(src[pBase + b]! * inv + 4.0) : 0;
				const q0 = qRaw0 < 0 ? 0 : qRaw0 > 7 ? 7 : qRaw0;
				lo0 |= (q0 & 3) << (((b & 3) << 3) | ((b >> 2) << 1));
				hiW |= ((q0 >>> 2) & 1) << (((b & 3) << 3) | (b >> 2));

				const qRaw1 = inv > 0 ? Math.floor(src[pBase + 16 + b]! * inv + 4.0) : 0;
				const q1 = qRaw1 < 0 ? 0 : qRaw1 > 7 ? 7 : qRaw1;
				lo1 |= (q1 & 3) << (((b & 3) << 3) | ((b >> 2) << 1));
				hiW |= ((q1 >>> 2) & 1) << (((b & 3) << 3) | (4 + (b >> 2)));
			}
			lo[loOff + pair * 2] = lo0 >>> 0;
			lo[loOff + pair * 2 + 1] = lo1 >>> 0;
			hi[hiOff + pair] = hiW >>> 0;
		}
		return bestBits;
	};

	for (let row = 0; row < totalRows; row++) {
		const rOff = row * cols;
		const loRow = row * loWordsPerRow;
		const hiRow = row * hiWordsPerRow;
		const scRow = row * scWordsPerRow;
		for (let p128 = 0; p128 < scWordsPerRow; p128++) {
			const s0 = quantGroup64(rOff + p128 * 128, loRow + p128 * 8, hiRow + p128 * 4);
			const s1 = quantGroup64(rOff + p128 * 128 + 64, loRow + p128 * 8 + 4, hiRow + p128 * 4 + 2);
			scales[scRow + p128] = (s0 | (s1 << 16)) >>> 0;
		}
	}
	return { experts, rowsPerExpert, cols, lo, hi, scales };
}

/** Exact CPU dequantizer for `Q3PackedTensor`: `w = (q - 3.5) * f16(scale)`. */
export function dequantizeQ3Cpu(t: Q3PackedTensor): Float32Array {
	boundedInt("experts", t.experts, 1, 0xffffff);
	boundedInt("rowsPerExpert", t.rowsPerExpert, 1, 0xffffff);
	boundedInt("cols", t.cols, 128, 0xffffff);
	if (t.cols % 128 !== 0) throw new RangeError(`dequantizeQ3Cpu requires cols (${t.cols}) divisible by 128`);
	const totalRows = t.experts * t.rowsPerExpert;
	const loWordsPerRow = t.cols / 16;
	const hiWordsPerRow = t.cols / 32;
	const scWordsPerRow = t.cols / 128;
	if (t.lo.length < totalRows * loWordsPerRow) {
		throw new RangeError(`dequantizeQ3Cpu: lo buffer too small (${t.lo.length} < ${totalRows * loWordsPerRow})`);
	}
	if (t.hi.length < totalRows * hiWordsPerRow) {
		throw new RangeError(`dequantizeQ3Cpu: hi buffer too small (${t.hi.length} < ${totalRows * hiWordsPerRow})`);
	}
	if (t.scales.length < totalRows * scWordsPerRow) {
		throw new RangeError(`dequantizeQ3Cpu: scales buffer too small (${t.scales.length} < ${totalRows * scWordsPerRow})`);
	}
	const out = new Float32Array(totalRows * t.cols);

	for (let row = 0; row < totalRows; row++) {
		const outRow = row * t.cols;
		const loRow = row * loWordsPerRow;
		const hiRow = row * hiWordsPerRow;
		const scRow = row * scWordsPerRow;
		for (let gi = 0; gi < t.cols / 64; gi++) {
			const scWord = t.scales[scRow + (gi >>> 1)]!;
			const sc = fromF16Bits((scWord >>> ((gi & 1) * 16)) & 0xffff);
			for (let pair = 0; pair < 2; pair++) {
				const lo0 = t.lo[loRow + gi * 4 + pair * 2]!;
				const lo1 = t.lo[loRow + gi * 4 + pair * 2 + 1]!;
				const hiW = t.hi[hiRow + gi * 2 + pair]!;
				const dstBase = outRow + gi * 64 + pair * 32;
				for (let b = 0; b < 16; b++) {
					const lShift = ((b & 3) << 3) | ((b >> 2) << 1);
					const hShift0 = ((b & 3) << 3) | (b >> 2);
					const hShift1 = ((b & 3) << 3) | (4 + (b >> 2));
					const q0 = ((lo0 >>> lShift) & 3) | (((hiW >>> hShift0) & 1) << 2);
					const q1 = ((lo1 >>> lShift) & 3) | (((hiW >>> hShift1) & 1) << 2);
					out[dstBase + b] = (q0 - 3.5) * sc;
					out[dstBase + 16 + b] = (q1 - 3.5) * sc;
				}
			}
		}
	}
	return out;
}

// ------------------------------------------------------------------ 1. GPU Streaming Re-Quantizers

/** Compute dispatch dimensions & 32-byte uniform for GPU NVFP4/MXFP8 -> Q3_G64 (1 thread / 128 weights, zero atomics). */
export function q3RequantDispatch(
	srcFormat: "nvfp4" | "mxfp8",
	experts: number,
	rowsPerExpert: number,
	cols: number,
): Q3RequantDispatch {
	if (srcFormat !== "nvfp4" && srcFormat !== "mxfp8") {
		throw new RangeError(`q3RequantDispatch unknown srcFormat: ${String(srcFormat)}`);
	}
	boundedInt("experts", experts, 1, 0xffffff);
	boundedInt("rowsPerExpert", rowsPerExpert, 1, 0xffffff);
	boundedInt("cols", cols, 128, 0xffffff);
	if (cols % 128 !== 0) {
		throw new RangeError(`${srcFormat}->q3_g64 requires cols (${cols}) divisible by 128`);
	}
	const totalRows = experts * rowsPerExpert;
	const pairs128PerRow = cols / 128;
	const totalPairs128 = totalRows * pairs128PerRow;
	if (totalPairs128 > 0xffffffff || totalRows * (cols / 16) > 0xffffffff) {
		throw new RangeError(`q3RequantDispatch indexing exceeds u32 bounds (totalPairs128=${totalPairs128})`);
	}
	const totalWgs = Math.ceil(totalPairs128 / REQUANT_WG_SIZE);
	const wgX = Math.min(totalWgs, 65535);
	const wgY = Math.ceil(totalWgs / wgX);
	if (wgY > 65535) throw new RangeError(`Q3 requant dispatch (${wgX}x${wgY}) exceeds WebGPU limits`);

	const srcScaleWordsPerRow = srcFormat === "nvfp4" ? cols / (NVFP4_GROUP * 4) : cols / (MXFP8_GROUP * 4);
	const ab = new ArrayBuffer(32);
	new Uint32Array(ab).set([
		rowsPerExpert,
		pairs128PerRow,
		totalPairs128,
		wgX,
		srcScaleWordsPerRow,
		cols / 16, // lo u32 words per row
		cols / 32, // hi u32 words per row
		0,
	]);
	return {
		uniform: ab,
		wgX,
		wgY,
		totalPairs128,
		loBytes: totalRows * (cols / 4),
		hiBytes: totalRows * (cols / 8),
		scalesBytes: totalPairs128 * 4,
	};
}

const Q3_REQUANT_COMMON_WGSL = /* wgsl */ `
struct Q3RequantDims {
	rowsPerExpert: u32,
	pairs128PerRow: u32,
	totalPairs128: u32,
	wgX: u32,
	srcScaleWordsPerRow: u32,
	loWordsPerRow: u32,
	hiWordsPerRow: u32,
	_p0: u32,
}

fn decode_f8e4m3x4_raw(w: u32) -> vec4<f32> {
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
	return vec4<f32>(lo.x, hi.x, lo.y, hi.y);
}

fn decode_ue8m0(b: u32) -> f32 {
	let bits = select(b << 23u, 0x00400000u, b == 0u);
	return bitcast<f32>(select(bits, 0x7fc00000u, b == 0xffu));
}

fn fp4_pair(t: u32) -> vec2<f32> {
	return unpack2x16float(((t & 0x00070007u) << 9u) | ((t & 0x00080008u) << 12u));
}

fn quant16_lo_hi(
	v0: vec4<f32>, v1: vec4<f32>, v2: vec4<f32>, v3: vec4<f32>,
	inv: f32, hiShiftBase: u32,
) -> vec2<u32> {
	let q0 = vec4<u32>(clamp(floor(v0 * inv + vec4<f32>(4.0)), vec4<f32>(0.0), vec4<f32>(7.0)));
	let q1 = vec4<u32>(clamp(floor(v1 * inv + vec4<f32>(4.0)), vec4<f32>(0.0), vec4<f32>(7.0)));
	let q2 = vec4<u32>(clamp(floor(v2 * inv + vec4<f32>(4.0)), vec4<f32>(0.0), vec4<f32>(7.0)));
	let q3 = vec4<u32>(clamp(floor(v3 * inv + vec4<f32>(4.0)), vec4<f32>(0.0), vec4<f32>(7.0)));

	let l0 = q0 & vec4<u32>(3u);
	let l1 = q1 & vec4<u32>(3u);
	let l2 = q2 & vec4<u32>(3u);
	let l3 = q3 & vec4<u32>(3u);
	let loW = (l0.x | (l0.y << 8u) | (l0.z << 16u) | (l0.w << 24u))
	        | ((l1.x << 2u) | (l1.y << 10u) | (l1.z << 18u) | (l1.w << 26u))
	        | ((l2.x << 4u) | (l2.y << 12u) | (l2.z << 20u) | (l2.w << 28u))
	        | ((l3.x << 6u) | (l3.y << 14u) | (l3.z << 22u) | (l3.w << 30u));

	let h0 = (q0 >> vec4<u32>(2u)) & vec4<u32>(1u);
	let h1 = (q1 >> vec4<u32>(2u)) & vec4<u32>(1u);
	let h2 = (q2 >> vec4<u32>(2u)) & vec4<u32>(1u);
	let h3 = (q3 >> vec4<u32>(2u)) & vec4<u32>(1u);
	let b0 = h0.x | (h1.x << 1u) | (h2.x << 2u) | (h3.x << 3u);
	let b1 = h0.y | (h1.y << 1u) | (h2.y << 2u) | (h3.y << 3u);
	let b2 = h0.z | (h1.z << 1u) | (h2.z << 2u) | (h3.z << 3u);
	let b3 = h0.w | (h1.w << 1u) | (h2.w << 2u) | (h3.w << 3u);
	let hiW = (b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u)) << hiShiftBase;
	return vec2<u32>(loW, hiW);
}

fn find_best_q3_scale(vals: ptr<function, array<vec4<f32>, 16>>, am: f32) -> f32 {
	let clips = array<f32, 4>(1.0, 0.85, 0.72, 0.60);
	var bestErr = 3.402823e38;
	var bestSc = 0.0;
	for (var ci = 0u; ci < 4u; ci++) {
		let sc = unpack2x16float(pack2x16float(vec2<f32>((am * clips[ci]) / 3.5, 0.0))).x;
		let inv = select(0.0, 1.0 / sc, sc > 0.0);
		var err = 0.0;
		for (var k = 0u; k < 16u; k++) {
			let v = (*vals)[k];
			let q = clamp(floor(v * inv + vec4<f32>(4.0)), vec4<f32>(0.0), vec4<f32>(7.0));
			let diff = (q - vec4<f32>(3.5)) * sc - v;
			err += dot(diff, diff);
		}
		if (err < bestErr) {
			bestErr = err;
			bestSc = sc;
		}
	}
	return bestSc;
}
`;

/** GPU NVFP4 -> Q3_G64 sym-MSE streaming re-quantizer (`6` storage buffers + `1` uniform, zero atomics). */
export function nvfp4ToQ3WGSL(): string {
	const emitGroup = (gIdx: 0 | 1) => /* wgsl */ `
	var bestSc_${gIdx} = 0.0;
	{
		let gi = p128 * 2u + ${gIdx}u;
		let sc4 = decode_f8e4m3x4_raw(SrcS[row * d.srcScaleWordsPerRow + gi]);
		let srcWBase = (row * (d.pairs128PerRow * 2u) + gi) * 8u;
		var vals: array<vec4<f32>, 16>;
		var vAm = vec4<f32>(0.0);
${range(4)
	.map((b) => {
		const comp = ["x", "y", "z", "w"][b]!;
		return /* wgsl */ `		{
			let sc = sc4.${comp} * gscale;
			let w0 = SrcW[srcWBase + ${b * 2}u];
			let w1 = SrcW[srcWBase + ${b * 2 + 1}u];
			let p0 = fp4_pair(w0); let p1 = fp4_pair(w0 >> 4u); let p2 = fp4_pair(w0 >> 8u); let p3 = fp4_pair(w0 >> 12u);
			let a0 = vec4<f32>(p0.x, p1.x, p2.x, p3.x) * sc;
			let a1 = vec4<f32>(p0.y, p1.y, p2.y, p3.y) * sc;
			let q0 = fp4_pair(w1); let q1 = fp4_pair(w1 >> 4u); let q2 = fp4_pair(w1 >> 8u); let q3 = fp4_pair(w1 >> 12u);
			let a2 = vec4<f32>(q0.x, q1.x, q2.x, q3.x) * sc;
			let a3 = vec4<f32>(q0.y, q1.y, q2.y, q3.y) * sc;
			vals[${b * 4}u] = a0; vals[${b * 4 + 1}u] = a1; vals[${b * 4 + 2}u] = a2; vals[${b * 4 + 3}u] = a3;
			vAm = max(vAm, max(max(abs(a0), abs(a1)), max(abs(a2), abs(a3))));
		}`;
	})
	.join("\n")}
		let am = max(max(vAm.x, vAm.y), max(vAm.z, vAm.w));
		bestSc_${gIdx} = find_best_q3_scale(&vals, am);
		let inv = select(0.0, 1.0 / bestSc_${gIdx}, bestSc_${gIdx} > 0.0);
		let loBase = row * d.loWordsPerRow + gi * 4u;
		let hiBase = row * d.hiWordsPerRow + gi * 2u;
		let lh0 = quant16_lo_hi(vals[0], vals[1], vals[2], vals[3], inv, 0u);
		let lh1 = quant16_lo_hi(vals[4], vals[5], vals[6], vals[7], inv, 4u);
		DstLo[loBase] = lh0.x; DstLo[loBase + 1u] = lh1.x; DstHi[hiBase] = lh0.y | lh1.y;
		let lh2 = quant16_lo_hi(vals[8], vals[9], vals[10], vals[11], inv, 0u);
		let lh3 = quant16_lo_hi(vals[12], vals[13], vals[14], vals[15], inv, 4u);
		DstLo[loBase + 2u] = lh2.x; DstLo[loBase + 3u] = lh3.x; DstHi[hiBase + 1u] = lh2.y | lh3.y;
	}`;

	return /* wgsl */ `${Q3_REQUANT_COMMON_WGSL}
@group(0) @binding(0) var<storage, read> SrcW: array<u32>;
@group(0) @binding(1) var<storage, read> SrcS: array<u32>;
@group(0) @binding(2) var<storage, read> ExpertScales: array<f32>;
@group(0) @binding(3) var<storage, read_write> DstLo: array<u32>;
@group(0) @binding(4) var<storage, read_write> DstHi: array<u32>;
@group(0) @binding(5) var<storage, read_write> DstSc: array<u32>;
@group(0) @binding(6) var<uniform> d: Q3RequantDims;

@compute @workgroup_size(${REQUANT_WG_SIZE}, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let pid = (wg.y * d.wgX + wg.x) * ${REQUANT_WG_SIZE}u + lid.x;
	if (pid >= d.totalPairs128) { return; }
	let row = pid / d.pairs128PerRow;
	let p128 = pid - row * d.pairs128PerRow;
	let expert = row / d.rowsPerExpert;
	let gscale = ExpertScales[expert] * 4194304.0;
${emitGroup(0)}
${emitGroup(1)}
	DstSc[pid] = pack2x16float(vec2<f32>(bestSc_0, bestSc_1));
}`;
}

/** GPU MXFP8 -> Q3_G64 sym-MSE streaming re-quantizer (`5` storage buffers + `1` uniform, zero atomics). */
export function mxfp8ToQ3WGSL(): string {
	const emitGroup = (gIdx: 0 | 1) => /* wgsl */ `
	var bestSc_${gIdx} = 0.0;
	{
		let gi = p128 * 2u + ${gIdx}u;
		var vals: array<vec4<f32>, 16>;
		var vAm = vec4<f32>(0.0);
${range(2)
	.map(
		(b) => /* wgsl */ `		{
			let sByte = (sWord >> ${(gIdx * 2 + b) * 8}u) & 0xffu;
			let sc = decode_ue8m0(sByte) * 256.0;
			let wOff = (row * (d.pairs128PerRow * 2u) + gi) * 16u + ${b * 8}u;
${range(8)
	.map(
		(k) => /* wgsl */ `			{
				let v = decode_f8e4m3x4_raw(SrcW[wOff + ${k}u]) * sc;
				vals[${b * 8 + k}u] = v;
				vAm = max(vAm, abs(v));
			}`,
	)
	.join("\n")}
		}`,
	)
	.join("\n")}
		let am = max(max(vAm.x, vAm.y), max(vAm.z, vAm.w));
		bestSc_${gIdx} = find_best_q3_scale(&vals, am);
		let inv = select(0.0, 1.0 / bestSc_${gIdx}, bestSc_${gIdx} > 0.0);
		let loBase = row * d.loWordsPerRow + gi * 4u;
		let hiBase = row * d.hiWordsPerRow + gi * 2u;
		let lh0 = quant16_lo_hi(vals[0], vals[1], vals[2], vals[3], inv, 0u);
		let lh1 = quant16_lo_hi(vals[4], vals[5], vals[6], vals[7], inv, 4u);
		DstLo[loBase] = lh0.x; DstLo[loBase + 1u] = lh1.x; DstHi[hiBase] = lh0.y | lh1.y;
		let lh2 = quant16_lo_hi(vals[8], vals[9], vals[10], vals[11], inv, 0u);
		let lh3 = quant16_lo_hi(vals[12], vals[13], vals[14], vals[15], inv, 4u);
		DstLo[loBase + 2u] = lh2.x; DstLo[loBase + 3u] = lh3.x; DstHi[hiBase + 1u] = lh2.y | lh3.y;
	}`;

	return /* wgsl */ `${Q3_REQUANT_COMMON_WGSL}
@group(0) @binding(0) var<storage, read> SrcW: array<u32>;
@group(0) @binding(1) var<storage, read> SrcS: array<u32>;
@group(0) @binding(2) var<storage, read_write> DstLo: array<u32>;
@group(0) @binding(3) var<storage, read_write> DstHi: array<u32>;
@group(0) @binding(4) var<storage, read_write> DstSc: array<u32>;
@group(0) @binding(5) var<uniform> d: Q3RequantDims;

@compute @workgroup_size(${REQUANT_WG_SIZE}, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let pid = (wg.y * d.wgX + wg.x) * ${REQUANT_WG_SIZE}u + lid.x;
	if (pid >= d.totalPairs128) { return; }
	let row = pid / d.pairs128PerRow;
	let p128 = pid - row * d.pairs128PerRow;
	let sWord = SrcS[row * d.srcScaleWordsPerRow + p128];
${emitGroup(0)}
${emitGroup(1)}
	DstSc[pid] = pack2x16float(vec2<f32>(bestSc_0, bestSc_1));
}`;
}

// ------------------------------------------------------------------ 2. Zero-Barrier 8-Lane TILE_M=8 Q3_G64 MoE

/** Uniform buffer (32 bytes) for `q3KStepGateUpWGSL` & `q3KStepDownWGSL`. */
export function q3KStepDims(rows: number, cols: number, topK: number, numTiles: number): ArrayBuffer {
	boundedInt("rows", rows, 1, 0xffffffff);
	boundedInt("cols", cols, 128, 0xffffffff);
	boundedInt("topK", topK, 1, 255);
	boundedInt("numTiles", numTiles, 0, 0xffffffff);
	if (cols % 128 !== 0) throw new RangeError(`Q3_G64 kstep MoE requires cols (${cols}) divisible by 128`);
	const ab = new ArrayBuffer(32);
	new Uint32Array(ab).set([rows, cols / 32, cols / 128, topK, cols / 4, numTiles, 0, 0]);
	return ab;
}

const COMMON_Q3_KSTEP_WGSL = /* wgsl */ `
struct Q3KStepDims {
	rows: u32,
	pairsPerRow: u32,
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

fn tile_pair(tile: KStepExpertTile, m: u32) -> u32 {
	if (m < 4u) { return tile.p0[m]; }
	return tile.p1[m - 4u];
}
`;

const softcapExpr = (x: string, c: number) => {
	if (!Number.isFinite(c) || c < 0) throw new RangeError(`softcap (${c}) must be finite and >= 0`);
	return c > 0 ? `(${c.toFixed(6)} * tanh(clamp(${x} / ${c.toFixed(6)}, -20.0, 20.0)))` : x;
};

const Q3_SUBGROUP_DIRECTIVES = "enable subgroups;\nrequires subgroup_id;\ndiagnostic(off, subgroup_uniformity);\n";
const Q3_SUBGROUP_PARAMETERS =
	", @builtin(subgroup_invocation_id) sgLane: u32, @builtin(subgroup_id) sgId: u32, @builtin(subgroup_size) sgSize: u32, @builtin(num_subgroups) sgCount: u32";

const unpackQ3Expr = (loExpr: string, hiExpr: string, sVar: string, bVar: string, sub: number): string => {
	if (sub === 0) return `unpack4x8unorm((${loExpr} & 0x03030303u) | ((${hiExpr} << 2u) & 0x04040404u)) * ${sVar} + vec4<f32>(${bVar})`;
	if (sub === 1) return `unpack4x8unorm(((${loExpr} >> 2u) & 0x03030303u) | ((${hiExpr} << 1u) & 0x04040404u)) * ${sVar} + vec4<f32>(${bVar})`;
	if (sub === 2) return `unpack4x8unorm(((${loExpr} >> 4u) & 0x03030303u) | (${hiExpr} & 0x04040404u)) * ${sVar} + vec4<f32>(${bVar})`;
	return `unpack4x8unorm(((${loExpr} >> 6u) & 0x03030303u) | ((${hiExpr} >> 1u) & 0x04040404u)) * ${sVar} + vec4<f32>(${bVar})`;
};

function emitQ3WgFallback(
	isGateUp: boolean,
	isDirect: boolean,
	gCap: number,
	uCap: number,
	rowGroups = KSTEP_ROW_GROUPS,
): string {
	const workgroupSize = KSTEP_LANES * rowGroups;
	const bnGateUp = rowGroups;
	const bnDown = rowGroups * 2;
	const emitHalf = (lo0Expr: string, hi0Expr: string, lo1Expr: string, hi1Expr: string, baseOff: number) =>
		[0, 1, 2, 3]
			.map(
				(sub) => /* wgsl */ `				{
					let u0 = ${unpackQ3Expr(lo0Expr, hi0Expr, "s0", "b0", sub)};
					let u1 = ${unpackQ3Expr(lo1Expr, hi1Expr, "s1", "b1", sub)};
					let xv = X[xBase + xOff + ${baseOff + sub}u];
					a0 += dot(u0, xv);
					a1 += dot(u1, xv);
				}`,
			)
			.join("\n");

	const rowSetup = isGateUp
		? `	let outRow = wg.x * ${bnGateUp}u + rowLocal;
	let validRow = outRow < d.rows;
	let rClamped = min(outRow, d.rows - 1u);`
		: `	let outRow0 = wg.x * ${bnDown}u + rowLocal * 2u;
	let outRow1 = outRow0 + 1u;
	let validRow0 = outRow0 < d.rows;
	let validRow1 = outRow1 < d.rows;
	let rc0 = min(outRow0, d.rows - 1u);
	let rc1 = min(outRow1, d.rows - 1u);`;

	const rowIndices = isGateUp
		? `let row0 = expert * 2u * d.rows + 2u * rClamped; let row1 = row0 + 1u;`
		: `let row0 = expert * d.rows + rc0; let row1 = expert * d.rows + rc1;`;

	const storeBody = isGateUp
		? `if (validRow) { Act[pairIdx * d.rows + outRow] = ${softcapExpr("s0", gCap)} * sigmoid_safe(s0) * ${softcapExpr("s1", uCap)}; }`
		: `let gw = RouteWeights[pairIdx]; if (validRow0) { PairOut[pairIdx * d.rows + outRow0] = gw * s0; } if (validRow1) { PairOut[pairIdx * d.rows + outRow1] = gw * s1; }`;

	return /* wgsl */ `var<workgroup> shRed: array<f32, ${workgroupSize}>;

fn reduce8_wg(val: f32, redBase: u32, kLane: u32) -> f32 {
	shRed[redBase + kLane] = val;
	workgroupBarrier();
	if (kLane < 4u) { shRed[redBase + kLane] += shRed[redBase + kLane + 4u]; }
	workgroupBarrier();
	if (kLane < 2u) { shRed[redBase + kLane] += shRed[redBase + kLane + 2u]; }
	workgroupBarrier();
	let out = shRed[redBase] + shRed[redBase + 1u];
	workgroupBarrier();
	return out;
}

fn run_wg8(wg: vec3<u32>, lid: vec3<u32>${isDirect ? ", nwgY: u32" : ""}) {
	let kLane = lid.x;
	let rowLocal = lid.y;
	let redBase = rowLocal * ${KSTEP_LANES}u;
${rowSetup}
${isDirect ? "\tlet totalTiles = TileArgs[1];\n\tfor (var tileIdx = wg.y; tileIdx < totalTiles; tileIdx += nwgY) {" : "\tlet tileIdx = wg.y; {"}
		let tile = Tiles[tileIdx];
		let expert = tile.expert;
		let cnt = tile.count;
		if (cnt == 0u) { ${isDirect ? "continue;" : "return;"} }
		${rowIndices}
		for (var m = 0u; m < cnt; m++) {
			let p = tile_pair(tile, m);
			let xBase = ${isGateUp ? "(p >> 8u) * d.xRowVec4" : "((p >> 8u) * d.topK + (p & 0xffu)) * d.xRowVec4"};
			var a0 = 0.0;
			var a1 = 0.0;
			for (var pi = kLane; pi < d.pairsPerRow; pi += ${KSTEP_LANES}u) {
				let lo0 = Lo[row0 * d.pairsPerRow + pi];
				let lo1 = Lo[row1 * d.pairsPerRow + pi];
				let hi0 = Hi[row0 * d.pairsPerRow + pi];
				let hi1 = Hi[row1 * d.pairsPerRow + pi];
				let scW = pi >> 2u;
				let hiHalf = (pi & 2u) != 0u;
				let sc0p = unpack2x16float(Sc[row0 * d.scWordsPerRow + scW]);
				let sc1p = unpack2x16float(Sc[row1 * d.scWordsPerRow + scW]);
				let sc0 = select(sc0p.x, sc0p.y, hiHalf);
				let sc1 = select(sc1p.x, sc1p.y, hiHalf);
				let s0 = sc0 * 255.0; let b0 = -3.5 * sc0;
				let s1 = sc1 * 255.0; let b1 = -3.5 * sc1;
				let xOff = pi * 8u;
${emitHalf("lo0.x", "hi0", "lo1.x", "hi1", 0)}
				let h0b = hi0 >> 4u;
				let h1b = hi1 >> 4u;
${emitHalf("lo0.y", "h0b", "lo1.y", "h1b", 4)}
			}
			let s0 = reduce8_wg(a0, redBase, kLane);
			let s1 = reduce8_wg(a1, redBase, kLane);
			if (kLane == 0u) {
				let pairIdx = (p >> 8u) * d.topK + (p & 0xffu);
				${storeBody}
			}
		}
	}
}`;
}

function emitQ3FastSlice(
	startM: number,
	n: number,
	isGateUp: boolean,
	gCap: number,
	uCap: number,
): string {
	const pExpr = (m: number) => (m < 4 ? `tile.p0[${m}]` : `tile.p1[${m - 4}]`);
	const ms = range(n).map((k) => startM + k);
	const header = ms
		.map((m) => {
			const xBase = isGateUp
				? `(p_${m} >> 8u) * d.xRowVec4`
				: `((p_${m} >> 8u) * d.topK + (p_${m} & 0xffu)) * d.xRowVec4`;
			return `		let p_${m} = ${pExpr(m)}; let xBase_${m} = ${xBase}; var a0_${m} = 0.0; var a1_${m} = 0.0;`;
		})
		.join("\n");

	// Unified unfactored Q3 dot formula across ALL n = 1..4 (and run_wg8) guarantees 0-ULP batch invariance
	// between K=1 serial reference and K=2..8 batched verify, while streaming 1 vec4 weight pair (8 regs)
	// + 1 vec4 X (4 regs) to cap peak registers across all cnt = 1..8.
	const emitHalf = (lo0Expr: string, hi0Expr: string, lo1Expr: string, hi1Expr: string, baseOff: number) =>
		[0, 1, 2, 3]
			.map(
				(sub) => /* wgsl */ `			{
				let u0 = ${unpackQ3Expr(lo0Expr, hi0Expr, "s0", "b0", sub)};
				let u1 = ${unpackQ3Expr(lo1Expr, hi1Expr, "s1", "b1", sub)};
${ms
	.map(
		(m) =>
			`				{ let xv = X[xBase_${m} + xOff + ${baseOff + sub}u]; a0_${m} += dot(u0, xv); a1_${m} += dot(u1, xv); }`,
	)
	.join("\n")}
			}`,
			)
			.join("\n");

	const loopBody = /* wgsl */ `		for (var pi = kLane; pi < d.pairsPerRow; pi += ${KSTEP_LANES}u) {
			let lo0 = Lo[row0 * d.pairsPerRow + pi];
			let lo1 = Lo[row1 * d.pairsPerRow + pi];
			let hi0 = Hi[row0 * d.pairsPerRow + pi];
			let hi1 = Hi[row1 * d.pairsPerRow + pi];
			let scW = pi >> 2u;
			let hiHalf = (pi & 2u) != 0u;
			let sc0p = unpack2x16float(Sc[row0 * d.scWordsPerRow + scW]);
			let sc1p = unpack2x16float(Sc[row1 * d.scWordsPerRow + scW]);
			let sc0 = select(sc0p.x, sc0p.y, hiHalf);
			let sc1 = select(sc1p.x, sc1p.y, hiHalf);
			let s0 = sc0 * 255.0; let b0 = -3.5 * sc0;
			let s1 = sc1 * 255.0; let b1 = -3.5 * sc1;
			let xOff = pi * 8u;
${emitHalf("lo0.x", "hi0", "lo1.x", "hi1", 0)}
			let h0b = hi0 >> 4u;
			let h1b = hi1 >> 4u;
${emitHalf("lo0.y", "h0b", "lo1.y", "h1b", 4)}
		}`;

	const sgReduce8 = (accExpr: string, outVar: string) =>
		`		var ${outVar} = ${accExpr}; ${outVar} += subgroupShuffleXor(${outVar}, 4u); ${outVar} += subgroupShuffleXor(${outVar}, 2u); ${outVar} += subgroupShuffleXor(${outVar}, 1u);`;

	const stores = ms
		.map((m) => {
			const r0 = sgReduce8(`a0_${m}`, `s0_${m}`);
			const r1 = sgReduce8(`a1_${m}`, `s1_${m}`);
			if (isGateUp) {
				const sit = `${softcapExpr(`s0_${m}`, gCap)} * sigmoid_safe(s0_${m}) * ${softcapExpr(`s1_${m}`, uCap)}`;
				return /* wgsl */ `${r0}
${r1}
		if (kLane == 0u && validRow) {
			let pairIdx = (p_${m} >> 8u) * d.topK + (p_${m} & 0xffu);
			Act[pairIdx * d.rows + outRow] = ${sit};
		}`;
			}
			return /* wgsl */ `${r0}
${r1}
		if (kLane == 0u) {
			let pairIdx = (p_${m} >> 8u) * d.topK + (p_${m} & 0xffu);
			let gw = RouteWeights[pairIdx];
			if (validRow0) { PairOut[pairIdx * d.rows + outRow0] = gw * s0_${m}; }
			if (validRow1) { PairOut[pairIdx * d.rows + outRow1] = gw * s1_${m}; }
		}`;
		})
		.join("\n");

	return /* wgsl */ `		{
${header}
${loopBody}
${stores}
		}`;
}

function emitQ3FastBranch(cnt: number, isGateUp: boolean, gCap: number, uCap: number): string {
	if (cnt <= 4) {
		return emitQ3FastSlice(0, cnt, isGateUp, gCap, uCap);
	}
	// Split cnt = 5..8 into two <=4-token register-resident chunks (m = 0..3, then m = 4..cnt-1),
	// eliminating register spill on Apple Metal-3 while keeping 0-ULP batch invariance across cnt = 1..8.
	return `${emitQ3FastSlice(0, 4, isGateUp, gCap, uCap)}\n${emitQ3FastSlice(4, cnt - 4, isGateUp, gCap, uCap)}`;
}

function emitQ3FastLadder(isGateUp: boolean, gCap = 4.0, uCap = 25.0, maxTileTokens: 2 | 8 = 8): string {
	if (maxTileTokens === 2) {
		return `\tif (cnt == 1u) {\n${emitQ3FastSlice(0, 1, isGateUp, gCap, uCap)}\n\t}\n\telse {\n${emitQ3FastSlice(0, 2, isGateUp, gCap, uCap)}\n\t}`;
	}
	return range(8)
		.map((idx) => {
			const c = idx + 1;
			const kw = idx === 0 ? "if" : idx === 7 ? "else" : "else if";
			const cond = idx === 7 ? "" : ` (cnt == ${c}u)`;
			return `\t${kw}${cond} {\n${emitQ3FastBranch(c, isGateUp, gCap, uCap)}\n\t}`;
		})
		.join("\n");
}

function emitQ3KStepShader(
	isGateUp: boolean,
	isDirect: boolean,
	useSubgroups: boolean,
	gCap: number,
	uCap: number,
	maxTileTokens: 2 | 8 = 8,
	rowGroups = KSTEP_ROW_GROUPS,
): string {
	const workgroupSize = KSTEP_LANES * rowGroups;
	const bnGateUp = rowGroups;
	const bnDown = rowGroups * 2;
	const extraParam = isDirect ? ", @builtin(num_workgroups) nwg: vec3<u32>" : "";
	const wgCall = `run_wg8(wg, lid${isDirect ? ", nwg.y" : ""});`;

	const bindings = isGateUp
		? `@group(0) @binding(0) var<storage, read> Lo: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> Hi: array<u32>;
@group(0) @binding(2) var<storage, read> Sc: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Act: array<f32>;
@group(0) @binding(5) var<uniform> d: Q3KStepDims;
@group(0) @binding(6) var<storage, read> Tiles: array<KStepExpertTile>;${isDirect ? "\n@group(0) @binding(7) var<storage, read> TileArgs: array<u32>;" : ""}`
		: `@group(0) @binding(0) var<storage, read> Lo: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> Hi: array<u32>;
@group(0) @binding(2) var<storage, read> Sc: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> PairOut: array<f32>;
@group(0) @binding(5) var<uniform> d: Q3KStepDims;
@group(0) @binding(6) var<storage, read> Tiles: array<KStepExpertTile>;
@group(0) @binding(7) var<storage, read> RouteWeights: array<f32>;${isDirect ? "\n@group(0) @binding(8) var<storage, read> TileArgs: array<u32>;" : ""}`;

	if (!useSubgroups) {
		return /* wgsl */ `${COMMON_Q3_KSTEP_WGSL}
${bindings}
${emitQ3WgFallback(isGateUp, isDirect, gCap, uCap, rowGroups)}

@compute @workgroup_size(${KSTEP_LANES}, ${rowGroups}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${extraParam}) {
	${wgCall}
}`;
	}

	const fastRowSetup = isGateUp
		? `	let outRow = wg.x * ${bnGateUp}u + rowLocal;
	let validRow = outRow < d.rows;
	let rClamped = min(outRow, d.rows - 1u);`
		: `	let outRow0 = wg.x * ${bnDown}u + rowLocal * 2u;
	let outRow1 = outRow0 + 1u;
	let validRow0 = outRow0 < d.rows;
	let validRow1 = outRow1 < d.rows;
	let rc0 = min(outRow0, d.rows - 1u);
	let rc1 = min(outRow1, d.rows - 1u);`;

	const fastRowIndices = isGateUp
		? `	let row0 = expert * 2u * d.rows + 2u * rClamped;
	let row1 = row0 + 1u;`
		: `	let row0 = expert * d.rows + rc0;
	let row1 = expert * d.rows + rc1;`;

	const fastTileBody = `${fastRowIndices}\n\n${emitQ3FastLadder(isGateUp, gCap, uCap, maxTileTokens)}`;
	const fastWrap = isDirect
		? `	let totalTiles = TileArgs[1];
	for (var tileIdx = wg.y; tileIdx < totalTiles; tileIdx += nwg.y) {
		let tile = Tiles[tileIdx];
		let expert = tile.expert;
		let cnt = tile.count;
		if (cnt == 0u) { continue; }
${fastTileBody}
	}`
		: `	let tile = Tiles[wg.y];
	let expert = tile.expert;
	let cnt = tile.count;
	if (cnt == 0u) { return; }
${fastTileBody}`;

	return /* wgsl */ `${Q3_SUBGROUP_DIRECTIVES}${COMMON_Q3_KSTEP_WGSL}
${bindings}
${emitQ3WgFallback(isGateUp, isDirect, gCap, uCap, rowGroups)}

@compute @workgroup_size(${KSTEP_LANES}, ${rowGroups}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${Q3_SUBGROUP_PARAMETERS}${extraParam}) {
	// Single uniform WGSL §15.5 partial-subgroup guard at entry keeps the fast sg8 path zero-barrier.
	if (sgSize < ${KSTEP_LANES}u || sgSize * sgCount != ${workgroupSize}u) {
		${wgCall}
		return;
	}
	let subgroupIndex = sgId * sgSize + sgLane;
	let kLane = subgroupIndex & ${KSTEP_LANES - 1}u;
	let rowLocal = subgroupIndex >> 3u;
${fastRowSetup}
${fastWrap}
}`;
}

/** Zero-barrier 8-lane TILE_M=8 Q3_G64 `gate_up` shader (`6` storage buffers + `1` uniform). */
export function q3KStepGateUpWGSL(opts: KStepMoePipelineOptions = {}, useSubgroups = true): string {
	return emitQ3KStepShader(true, false, useSubgroups, opts.gateCap ?? 4.0, opts.upCap ?? 25.0);
}

/** Zero-barrier 8-lane TILE_M=8 Q3_G64 `down` shader (`7` storage buffers + `1` uniform). */
export function q3KStepDownWGSL(useSubgroups = true): string {
	return emitQ3KStepShader(false, false, useSubgroups, 4.0, 25.0);
}

/** Direct grid-stride 8-lane TILE_M=8 Q3_G64 `gate_up` shader (`7` storage buffers + `1` uniform; reads `TileArgs[1]`). */
export function q3KStepGateUpDirectWGSL(opts: KStepMoePipelineOptions = {}, useSubgroups = true): string {
	return emitQ3KStepShader(true, true, useSubgroups, opts.gateCap ?? 4.0, opts.upCap ?? 25.0);
}

/** Direct grid-stride 8-lane TILE_M=8 Q3_G64 `down` shader (`8` storage buffers + `1` uniform; reads `TileArgs[1]`). */
export function q3KStepDownDirectWGSL(useSubgroups = true): string {
	return emitQ3KStepShader(false, true, useSubgroups, 4.0, 25.0);
}

export function q3M2ExactGateUpWorkgroupsX(inter: number): number {
	boundedInt("inter", inter, 1, 65535 * Q3_M2_EXACT_BN_GATEUP);
	const wgX = Math.ceil(inter / Q3_M2_EXACT_BN_GATEUP);
	if (wgX > 65535) throw new RangeError(`q3M2ExactGateUpWorkgroupsX (${wgX}) exceeds 65535`);
	return wgX;
}

export function q3M2ExactDownWorkgroupsX(hidden: number): number {
	boundedInt("hidden", hidden, 1, 65535 * Q3_M2_EXACT_BN_DOWN);
	const wgX = Math.ceil(hidden / Q3_M2_EXACT_BN_DOWN);
	if (wgX > 65535) throw new RangeError(`q3M2ExactDownWorkgroupsX (${wgX}) exceeds 65535`);
	return wgX;
}

/**
 * Zero-barrier 32-thread 8-lane TILE_M=2 Q3_G64 `gate_up` shader (0-ULP bit-exact vs `q3KStepGateUpWGSL`).
 * Uses `buildTilesM2` tiles (`cnt <= 2`) and `q3M2ExactGateUpWorkgroupsX(I)` (`@workgroup_size(8, 4, 1)`,
 * 4 pairs/WG -> `wgX = 288` on `I = 1152`); eliminates `cnt = 3..8` register pressure and straggler tails
 * while preserving exact `fma((q - 3.5) * sc)` arithmetic, XOR 4->2->1 reduction, and WGSL §15.5 fallback.
 */
export function q3M2ExactGateUpWGSL(opts: KStepMoePipelineOptions = {}, useSubgroups = true): string {
	return emitQ3KStepShader(true, false, useSubgroups, opts.gateCap ?? 4.0, opts.upCap ?? 25.0, 2, Q3_M2_EXACT_ROW_GROUPS);
}

/** Zero-barrier 32-thread 8-lane TILE_M=2 Q3_G64 `down` shader (0-ULP bit-exact vs `q3KStepDownWGSL`). */
export function q3M2ExactDownWGSL(useSubgroups = true): string {
	return emitQ3KStepShader(false, false, useSubgroups, 4.0, 25.0, 2, Q3_M2_EXACT_ROW_GROUPS);
}

/** Direct grid-stride 32-thread 8-lane TILE_M=2 Q3_G64 `gate_up` shader (0-ULP bit-exact vs `q3KStepGateUpDirectWGSL`). */
export function q3M2ExactGateUpDirectWGSL(opts: KStepMoePipelineOptions = {}, useSubgroups = true): string {
	return emitQ3KStepShader(true, true, useSubgroups, opts.gateCap ?? 4.0, opts.upCap ?? 25.0, 2, Q3_M2_EXACT_ROW_GROUPS);
}

/** Direct grid-stride 32-thread 8-lane TILE_M=2 Q3_G64 `down` shader (0-ULP bit-exact vs `q3KStepDownDirectWGSL`). */
export function q3M2ExactDownDirectWGSL(useSubgroups = true): string {
	return emitQ3KStepShader(false, true, useSubgroups, 4.0, 25.0, 2, Q3_M2_EXACT_ROW_GROUPS);
}

// ------------------------------------------------------------------ 3. Fast TILE_M=2 Decode-Once Q3_G64 MoE (T=64, L=8/L=4)

export function q3M2GateUpWorkgroupsX(inter: number): number {
	boundedInt("inter", inter, 1, 65535 * Q3_M2_BN_GATEUP);
	const wgX = Math.ceil(inter / Q3_M2_BN_GATEUP);
	if (wgX > 65535) throw new RangeError(`q3M2GateUpWorkgroupsX (${wgX}) exceeds 65535`);
	return wgX;
}

export function q3M2DownWorkgroupsX(hidden: number): number {
	boundedInt("hidden", hidden, 1, 65535 * Q3_M2_BN_DOWN);
	const wgX = Math.ceil(hidden / Q3_M2_BN_DOWN);
	if (wgX > 65535) throw new RangeError(`q3M2DownWorkgroupsX (${wgX}) exceeds 65535`);
	return wgX;
}

/** Safe upper bound on `TILE_M=2` tiles for `(numTokens, topK, numExperts)` (always <= `numTokens * topK`). */
export function maxQ3M2Tiles(numTokens: number, topK: number, numExperts: number): number {
	boundedInt("numTokens", numTokens, 1, 0xffffff);
	boundedInt("topK", topK, 1, 255);
	boundedInt("numExperts", numExperts, 1, 128);
	const pairs = numTokens * topK;
	return Math.max(1, Math.min(pairs, Math.floor((pairs + Math.min(pairs, numExperts)) / Q3_M2_TILE_M)));
}

/**
 * Single-workgroup GPU-resident `TILE_M=2` expert tile planner (fallback when fused router-tile planner is off).
 * Same 4 storage + 1 uniform bindings as `BUILD_KSTEP_TILES_WGSL`, capping `tile.count <= 2` so hot multi-token
 * experts split across workgroups instead of forming cnt=3..4 straggler tails.
 */
export const Q3_BUILD_TILES_M2_WGSL = /* wgsl */ `
struct PlanUniform {
	numTokens: u32,
	topK: u32,
	numExperts: u32,
	gateUpWgX: u32,
	downWgX: u32,
	_p0: u32,
	_p1: u32,
	_p2: u32,
}
struct KStepExpertTile {
	expert: u32,
	count: u32,
	_pad0: u32,
	_pad1: u32,
	p0: vec4<u32>,
	p1: vec4<u32>,
}
@group(0) @binding(0) var<uniform> d: PlanUniform;
@group(0) @binding(1) var<storage, read> RouteIds: array<u32>;
@group(0) @binding(2) var<storage, read_write> Tiles: array<KStepExpertTile>;
@group(0) @binding(3) var<storage, read_write> IndirectGateUp: array<u32>;
@group(0) @binding(4) var<storage, read_write> IndirectDown: array<u32>;

var<workgroup> shIds: array<u32, 1024>;
var<workgroup> shScan: array<u32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
	let e = lid.x;
	let totalPairs = d.numTokens * d.topK;
	let useShared = totalPairs <= 1024u;

	if (useShared) {
		for (var i = e; i < totalPairs; i += 128u) {
			shIds[i] = RouteIds[i];
		}
	}
	workgroupBarrier();

	var cnt = 0u;
	if (e < d.numExperts) {
		if (useShared) {
			for (var i = 0u; i < totalPairs; i++) {
				if (shIds[i] == e) { cnt += 1u; }
			}
		} else {
			for (var i = 0u; i < totalPairs; i++) {
				if (RouteIds[i] == e) { cnt += 1u; }
			}
		}
	}
	let nTiles = (cnt + 1u) >> 1u;
	shScan[e] = nTiles;
	workgroupBarrier();

	for (var offset = 1u; offset < 128u; offset <<= 1u) {
		var addVal = 0u;
		if (e >= offset) { addVal = shScan[e - offset]; }
		workgroupBarrier();
		shScan[e] = shScan[e] + addVal;
		workgroupBarrier();
	}

	let tileBase = shScan[e] - nTiles;
	if (e == 127u) {
		let totalTiles = shScan[127];
		IndirectGateUp[0] = d.gateUpWgX;
		IndirectGateUp[1] = totalTiles;
		IndirectGateUp[2] = 1u;
		IndirectDown[0] = d.downWgX;
		IndirectDown[1] = totalTiles;
		IndirectDown[2] = 1u;
	}

	if (cnt == 0u || e >= d.numExperts) { return; }

	var tOff = 0u;
	var cur = 0u;
	var buf0 = 0u;
	var buf1 = 0u;

	for (var i = 0u; i < totalPairs; i++) {
		var rid: u32;
		if (useShared) { rid = shIds[i]; } else { rid = RouteIds[i]; }
		if (rid == e) {
			let tok = i / d.topK;
			let slot = i - tok * d.topK;
			let packed = (tok << 8u) | slot;
			if (cur == 0u) {
				buf0 = packed;
				cur = 1u;
			} else {
				buf1 = packed;
				Tiles[tileBase + tOff] = KStepExpertTile(
					e, 2u, 0u, 0u,
					vec4<u32>(buf0, buf1, buf0, buf0),
					vec4<u32>(buf0, buf0, buf0, buf0),
				);
				tOff += 1u;
				cur = 0u;
			}
		}
	}
	if (cur == 1u) {
		Tiles[tileBase + tOff] = KStepExpertTile(
			e, 1u, 0u, 0u,
			vec4<u32>(buf0, buf0, buf0, buf0),
			vec4<u32>(buf0, buf0, buf0, buf0),
		);
	}
}`;

/**
 * True when `device` supports fixed 32-lane subgroups with `subgroup_id` (`subgroupMinSize === 32` and
 * `subgroupMaxSize === 32`) and `forceWorkgroupFallback` is not set. Under this contract, `@workgroup_size(128, 1, 1)`
 * partitions into 4 full 32-lane subgroups so `Q3_BUILD_TILES_M2_SG32_WGSL` can replace the 14-barrier Hillis-Steele
 * prefix scan with a 1-barrier `subgroupInclusiveAdd` scan plus single-pass `u64` bitmask emit for `totalPairs <= 64`.
 */
export function q3BuildTilesM2Sg32Supported(
	device: GPUDevice,
	forceWorkgroupFallback = false,
	wgslLanguageFeatures: ReadonlySet<string> | undefined = globalThis.navigator?.gpu?.wgslLanguageFeatures,
): boolean {
	if (forceWorkgroupFallback) return false;
	if (!device.features.has("subgroups")) return false;
	if (!wgslLanguageFeatures?.has("subgroup_id")) return false;
	const info = (
		device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }
	).adapterInfo;
	return info?.subgroupMinSize === 32 && info?.subgroupMaxSize === 32;
}

/**
 * Fixed-32-lane subgroup `TILE_M=2` expert tile planner (bit-exact drop-in for `Q3_BUILD_TILES_M2_WGSL`).
 * Uses a single-pass `u64` (`maskLo`/`maskHi`) bitmask when `totalPairs <= 64` (`T <= 8`, `topK <= 8`), an atomic
 * histogram Pass 1 when `totalPairs > 64`, and a 1-barrier `subgroupInclusiveAdd` prefix scan replacing the 14-barrier
 * Hillis-Steele loop.
 */
export const Q3_BUILD_TILES_M2_SG32_WGSL = /* wgsl */ `enable subgroups;
requires subgroup_id;
diagnostic(off, subgroup_uniformity);
struct PlanUniform {
	numTokens: u32,
	topK: u32,
	numExperts: u32,
	gateUpWgX: u32,
	downWgX: u32,
	_p0: u32,
	_p1: u32,
	_p2: u32,
}
struct KStepExpertTile {
	expert: u32,
	count: u32,
	_pad0: u32,
	_pad1: u32,
	p0: vec4<u32>,
	p1: vec4<u32>,
}
@group(0) @binding(0) var<uniform> d: PlanUniform;
@group(0) @binding(1) var<storage, read> RouteIds: array<u32>;
@group(0) @binding(2) var<storage, read_write> Tiles: array<KStepExpertTile>;
@group(0) @binding(3) var<storage, read_write> IndirectGateUp: array<u32>;
@group(0) @binding(4) var<storage, read_write> IndirectDown: array<u32>;

var<workgroup> shIds: array<u32, 1024>;
var<workgroup> shCnt: array<atomic<u32>, 128>;
var<workgroup> shSgTotals: array<u32, 4>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(subgroup_id) sgId: u32, @builtin(subgroup_invocation_id) sgLane: u32) {
	let e = sgId * 32u + sgLane;
	let totalPairs = d.numTokens * d.topK;
	let useMask = totalPairs <= 64u;
	let useShared = totalPairs <= 1024u;

	var cnt = 0u;
	var maskLo = 0u;
	var maskHi = 0u;
	if (useMask) {
		if (e < totalPairs) { shIds[e] = RouteIds[e]; }
		workgroupBarrier();
		if (e < d.numExperts) {
			let loEnd = min(totalPairs, 32u);
			for (var i = 0u; i < loEnd; i++) {
				if (shIds[i] == e) { maskLo |= (1u << i); }
			}
			for (var i = 32u; i < totalPairs; i++) {
				if (shIds[i] == e) { maskHi |= (1u << (i - 32u)); }
			}
			cnt = countOneBits(maskLo) + countOneBits(maskHi);
		}
	} else {
		atomicStore(&shCnt[e], 0u);
		workgroupBarrier();
		for (var i = e; i < totalPairs; i += 128u) {
			let rid = RouteIds[i];
			if (useShared) { shIds[i] = rid; }
			if (rid < d.numExperts && rid < 128u) { atomicAdd(&shCnt[rid], 1u); }
		}
		workgroupBarrier();
		if (e < d.numExperts) { cnt = atomicLoad(&shCnt[e]); }
	}

	let nTiles = (cnt + 1u) >> 1u;
	let sgInc = subgroupInclusiveAdd(nTiles);
	if (sgLane == 31u) { shSgTotals[sgId] = sgInc; }
	workgroupBarrier();
	var sgOff = 0u;
	if (sgId > 0u) { sgOff += shSgTotals[0]; }
	if (sgId > 1u) { sgOff += shSgTotals[1]; }
	if (sgId > 2u) { sgOff += shSgTotals[2]; }
	let tileEnd = sgOff + sgInc;
	let tileBase = tileEnd - nTiles;
	if (e == 127u) {
		IndirectGateUp[0] = d.gateUpWgX;
		IndirectGateUp[1] = tileEnd;
		IndirectGateUp[2] = 1u;
		IndirectDown[0] = d.downWgX;
		IndirectDown[1] = tileEnd;
		IndirectDown[2] = 1u;
	}

	if (cnt == 0u || e >= d.numExperts) { return; }

	var tOff = 0u;
	var cur = 0u;
	var buf0 = 0u;
	if (useMask) {
		var m = maskLo;
		while (m != 0u) {
			let i = countTrailingZeros(m);
			m &= m - 1u;
			let tok = i / d.topK;
			let packed = (tok << 8u) | (i - tok * d.topK);
			if (cur == 0u) {
				buf0 = packed;
				cur = 1u;
			} else {
				Tiles[tileBase + tOff] = KStepExpertTile(
					e, 2u, 0u, 0u,
					vec4<u32>(buf0, packed, buf0, buf0),
					vec4<u32>(buf0, buf0, buf0, buf0),
				);
				tOff += 1u;
				cur = 0u;
			}
		}
		m = maskHi;
		while (m != 0u) {
			let i = 32u + countTrailingZeros(m);
			m &= m - 1u;
			let tok = i / d.topK;
			let packed = (tok << 8u) | (i - tok * d.topK);
			if (cur == 0u) {
				buf0 = packed;
				cur = 1u;
			} else {
				Tiles[tileBase + tOff] = KStepExpertTile(
					e, 2u, 0u, 0u,
					vec4<u32>(buf0, packed, buf0, buf0),
					vec4<u32>(buf0, buf0, buf0, buf0),
				);
				tOff += 1u;
				cur = 0u;
			}
		}
	} else {
		for (var i = 0u; i < totalPairs; i++) {
			var rid: u32;
			if (useShared) { rid = shIds[i]; } else { rid = RouteIds[i]; }
			if (rid == e) {
				let tok = i / d.topK;
				let packed = (tok << 8u) | (i - tok * d.topK);
				if (cur == 0u) {
					buf0 = packed;
					cur = 1u;
				} else {
					Tiles[tileBase + tOff] = KStepExpertTile(
						e, 2u, 0u, 0u,
						vec4<u32>(buf0, packed, buf0, buf0),
						vec4<u32>(buf0, buf0, buf0, buf0),
					);
					tOff += 1u;
					cur = 0u;
				}
			}
		}
	}
	if (cur == 1u) {
		Tiles[tileBase + tOff] = KStepExpertTile(
			e, 1u, 0u, 0u,
			vec4<u32>(buf0, buf0, buf0, buf0),
			vec4<u32>(buf0, buf0, buf0, buf0),
		);
	}
}`;

const unpackQ3RawExpr = (loExpr: string, hiExpr: string, sub: number): string => {
	if (sub === 0) return `unpack4x8unorm((${loExpr} & 0x03030303u) | ((${hiExpr} << 2u) & 0x04040404u))`;
	if (sub === 1) return `unpack4x8unorm(((${loExpr} >> 2u) & 0x03030303u) | ((${hiExpr} << 1u) & 0x04040404u))`;
	if (sub === 2) return `unpack4x8unorm(((${loExpr} >> 4u) & 0x03030303u) | (${hiExpr} & 0x04040404u))`;
	return `unpack4x8unorm(((${loExpr} >> 6u) & 0x03030303u) | ((${hiExpr} >> 1u) & 0x04040404u))`;
};

function emitQ3M2InnerLoop(lanes: number, nTok: 1 | 2): string {
	const ms = range(nTok);
	const emitHalf = (loSuffix: string, hiVarPrefix: string, baseOff: number) =>
		[0, 1, 2, 3]
			.map(
				(sub) => /* wgsl */ `			{
				let w0 = ${unpackQ3RawExpr(`lo0.${loSuffix}`, `${hiVarPrefix}0`, sub)};
				let w1 = ${unpackQ3RawExpr(`lo1.${loSuffix}`, `${hiVarPrefix}1`, sub)};
${ms
	.map(
		(m) =>
			`				{ let xv = X[xBase_${m} + xb + ${baseOff + sub}u]; xSumV_${m} += xv; q0_${m} += dot(w0, xv); q1_${m} += dot(w1, xv); }`,
	)
	.join("\n")}
			}`,
			)
			.join("\n");

	return /* wgsl */ `		for (var pi = kLane; pi < d.pairsPerRow; pi += ${lanes}u) {
			let scW = pi >> 2u;
			let hiHalf = (pi & 2u) != 0u;
			let xb = pi * 8u;
			let lo0 = Lo[row0 * d.pairsPerRow + pi];
			let hi0 = Hi[row0 * d.pairsPerRow + pi];
			let sc0p = unpack2x16float(Sc[row0 * d.scWordsPerRow + scW]);
			let sc0 = select(sc0p.x, sc0p.y, hiHalf);
			let lo1 = Lo[row1 * d.pairsPerRow + pi];
			let hi1 = Hi[row1 * d.pairsPerRow + pi];
			let sc1p = unpack2x16float(Sc[row1 * d.scWordsPerRow + scW]);
			let sc1 = select(sc1p.x, sc1p.y, hiHalf);
${ms.map((m) => `\t\t\tvar xSumV_${m} = vec4<f32>(0.0); var q0_${m} = 0.0; var q1_${m} = 0.0;`).join("\n")}
${emitHalf("x", "hi", 0)}
			let hb0 = hi0 >> 4u;
			let hb1 = hi1 >> 4u;
${emitHalf("y", "hb", 4)}
${ms
	.map(
		(m) =>
			`\t\t\t{ let xSum = xSumV_${m}.x + xSumV_${m}.y + xSumV_${m}.z + xSumV_${m}.w; a0_${m} += sc0 * (255.0 * q0_${m} - 3.5 * xSum); a1_${m} += sc1 * (255.0 * q1_${m} - 3.5 * xSum); }`,
	)
	.join("\n")}
		}`;
}

function emitQ3M2Shader(
	isGateUp: boolean,
	isDirect: boolean,
	useSubgroups: boolean,
	gCap: number,
	uCap: number,
): string {
	const lanes = isGateUp ? Q3_M2_GU_LANES : Q3_M2_DN_LANES;
	const wgY = isGateUp ? Q3_M2_GU_WG_Y : Q3_M2_DN_WG_Y;
	const laneShift = isGateUp ? 3 : 2;
	const extraParam = isDirect ? ", @builtin(num_workgroups) nwg: vec3<u32>" : "";

	const bindings = isGateUp
		? `@group(0) @binding(0) var<storage, read> Lo: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> Hi: array<u32>;
@group(0) @binding(2) var<storage, read> Sc: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Act: array<f32>;
@group(0) @binding(5) var<uniform> d: Q3KStepDims;
@group(0) @binding(6) var<storage, read> Tiles: array<KStepExpertTile>;${isDirect ? "\n@group(0) @binding(7) var<storage, read> TileArgs: array<u32>;" : ""}`
		: `@group(0) @binding(0) var<storage, read> Lo: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> Hi: array<u32>;
@group(0) @binding(2) var<storage, read> Sc: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> PairOut: array<f32>;
@group(0) @binding(5) var<uniform> d: Q3KStepDims;
@group(0) @binding(6) var<storage, read> Tiles: array<KStepExpertTile>;
@group(0) @binding(7) var<storage, read> RouteWeights: array<f32>;${isDirect ? "\n@group(0) @binding(8) var<storage, read> TileArgs: array<u32>;" : ""}`;

	const rowSetup = isGateUp
		? `\tlet outRow = wg.x * ${Q3_M2_BN_GATEUP}u + grp;
\tlet validRow = outRow < d.rows;
\tlet rClamped = min(outRow, d.rows - 1u);`
		: `\tlet outRow0 = wg.x * ${Q3_M2_BN_DOWN}u + grp * 2u;
\tlet outRow1 = outRow0 + 1u;
\tlet validRow0 = outRow0 < d.rows;
\tlet validRow1 = outRow1 < d.rows;
\tlet rc0 = min(outRow0, d.rows - 1u);
\tlet rc1 = min(outRow1, d.rows - 1u);`;

	const rowIndices = isGateUp
		? `\t\tlet row0 = expert * 2u * d.rows + 2u * rClamped;\n\t\tlet row1 = row0 + 1u;`
		: `\t\tlet row0 = expert * d.rows + rc0;\n\t\tlet row1 = expert * d.rows + rc1;`;

	const xBaseFor = (pVar: string) =>
		isGateUp ? `(${pVar} >> 8u) * d.xRowVec4` : `((${pVar} >> 8u) * d.topK + (${pVar} & 0xffu)) * d.xRowVec4`;

	const emitStore = (s0Var: string, s1Var: string, pairIdxVar: string) =>
		isGateUp
			? `if (validRow) { Act[${pairIdxVar} * d.rows + outRow] = ${softcapExpr(s0Var, gCap)} * sigmoid_safe(${s0Var}) * ${softcapExpr(s1Var, uCap)}; }`
			: `let gw = RouteWeights[${pairIdxVar}]; if (validRow0) { PairOut[${pairIdxVar} * d.rows + outRow0] = gw * ${s0Var}; } if (validRow1) { PairOut[${pairIdxVar} * d.rows + outRow1] = gw * ${s1Var}; }`;

	const wgRedSteps: string[] = [];
	for (let s = lanes >> 1; s >= 2; s >>= 1) {
		wgRedSteps.push(`\tif (kLane < ${s}u) { shRed[redBase + kLane] += shRed[redBase + kLane + ${s}u]; }\n\tworkgroupBarrier();`);
	}

	const tileOpen = isDirect
		? `\tlet totalTiles = TileArgs[1];\n\tfor (var tileIdx = wg.y; tileIdx < totalTiles; tileIdx += nwgY) {\n\t\tlet tile = Tiles[tileIdx];\n\t\tlet expert = tile.expert;\n\t\tlet cnt = tile.count;\n\t\tif (cnt == 0u) { continue; }`
		: `\tlet tile = Tiles[wg.y];\n\tlet expert = tile.expert;\n\tlet cnt = tile.count;\n\tif (cnt == 0u) { return; }\n\t{`;

	const fallbackFn = /* wgsl */ `var<workgroup> shRed: array<f32, ${Q3_M2_WG_SIZE}>;

fn reduce_m2_wg(val: f32, redBase: u32, kLane: u32) -> f32 {
	shRed[redBase + kLane] = val;
	workgroupBarrier();
${wgRedSteps.join("\n")}
	let out = shRed[redBase] + shRed[redBase + 1u];
	workgroupBarrier();
	return out;
}

fn run_m2_wg(wg: vec3<u32>, lid: vec3<u32>${isDirect ? ", nwgY: u32" : ""}) {
	let kLane = lid.x;
	let grp = lid.y;
	let redBase = grp * ${lanes}u;
${rowSetup}
${tileOpen}
${rowIndices}
		for (var m = 0u; m < cnt; m++) {
			let p_0 = tile_pair(tile, m);
			let xBase_0 = ${xBaseFor("p_0")};
			var a0_0 = 0.0;
			var a1_0 = 0.0;
${emitQ3M2InnerLoop(lanes, 1)}
			let s0 = reduce_m2_wg(a0_0, redBase, kLane);
			let s1 = reduce_m2_wg(a1_0, redBase, kLane);
			if (kLane == 0u) {
				let pairIdx = (p_0 >> 8u) * d.topK + (p_0 & 0xffu);
				${emitStore("s0", "s1", "pairIdx")}
			}
		}
	}
}`;

	const wgCall = `run_m2_wg(wg, lid${isDirect ? ", nwg.y" : ""});`;
	if (!useSubgroups) {
		return /* wgsl */ `${COMMON_Q3_KSTEP_WGSL}
${bindings}
${fallbackFn}

@compute @workgroup_size(${lanes}, ${wgY}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${extraParam}) {
	${wgCall}
}`;
	}

	const sgMasks = lanes === 8 ? [4, 2, 1] : [2, 1];
	const sgRed = (acc: string, outVar: string) =>
		`\t\t\tvar ${outVar} = ${acc}; ${sgMasks.map((k) => `${outVar} += subgroupShuffleXor(${outVar}, ${k}u);`).join(" ")}`;

	const emitFastSlice = (nTok: 1 | 2) => {
		const ms = range(nTok);
		const hdr = ms
			.map((m) => `\t\t\tlet p_${m} = tile.p0[${m}]; let xBase_${m} = ${xBaseFor(`p_${m}`)}; var a0_${m} = 0.0; var a1_${m} = 0.0;`)
			.join("\n");
		const stores = ms
			.map(
				(m) => `${sgRed(`a0_${m}`, `s0_${m}`)}
${sgRed(`a1_${m}`, `s1_${m}`)}
\t\t\tif (kLane == 0u) {
\t\t\t\tlet pairIdx = (p_${m} >> 8u) * d.topK + (p_${m} & 0xffu);
\t\t\t\t${emitStore(`s0_${m}`, `s1_${m}`, "pairIdx")}
\t\t\t}`,
			)
			.join("\n");
		return `\t\t{\n${hdr}\n${emitQ3M2InnerLoop(lanes, nTok)}\n${stores}\n\t\t}`;
	};

	return /* wgsl */ `${Q3_SUBGROUP_DIRECTIVES}${COMMON_Q3_KSTEP_WGSL}
${bindings}
${fallbackFn}

@compute @workgroup_size(${lanes}, ${wgY}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${Q3_SUBGROUP_PARAMETERS}${extraParam}) {
	// Single uniform WGSL §15.5 partial-subgroup guard keeps the fast TILE_M=2 path zero-barrier.
	if (sgSize < ${lanes}u || sgSize * sgCount != ${Q3_M2_WG_SIZE}u) {
		${wgCall}
		return;
	}
	${isDirect ? "let nwgY = nwg.y;" : ""}
	let subgroupIndex = sgId * sgSize + sgLane;
	let kLane = subgroupIndex & ${lanes - 1}u;
	let grp = subgroupIndex >> ${laneShift}u;
${rowSetup}
${tileOpen}
${rowIndices}
		if (cnt == 1u) {
${emitFastSlice(1)}
		} else {
${emitFastSlice(2)}
		}
	}
}`;
}

/** Fast 64-thread 8-lane `TILE_M=2` decode-once factored Q3_G64 `gate_up` shader (requires `tile.count <= 2`). */
export function q3M2GateUpWGSL(opts: KStepMoePipelineOptions = {}, useSubgroups = true): string {
	return emitQ3M2Shader(true, false, useSubgroups, opts.gateCap ?? 4.0, opts.upCap ?? 25.0);
}

/** Fast 64-thread exact-divisor 4-lane `TILE_M=2` decode-once factored Q3_G64 `down` shader (requires `tile.count <= 2`). */
export function q3M2DownWGSL(useSubgroups = true): string {
	return emitQ3M2Shader(false, false, useSubgroups, 4.0, 25.0);
}

/** Direct grid-stride 64-thread 8-lane `TILE_M=2` decode-once Q3_G64 `gate_up` shader (reads `TileArgs[1]`). */
export function q3M2GateUpDirectWGSL(opts: KStepMoePipelineOptions = {}, useSubgroups = true): string {
	return emitQ3M2Shader(true, true, useSubgroups, opts.gateCap ?? 4.0, opts.upCap ?? 25.0);
}

/** Direct grid-stride 64-thread 4-lane `TILE_M=2` decode-once Q3_G64 `down` shader (reads `TileArgs[1]`). */
export function q3M2DownDirectWGSL(useSubgroups = true): string {
	return emitQ3M2Shader(false, true, useSubgroups, 4.0, 25.0);
}

// ------------------------------------------------------------------ 4. Coalesced 16w/lane Hybrid Q3_G64 MoE (GU L=32 + DN L=16, T=64)

export function q3G16GateUpWorkgroupsX(inter: number): number {
	boundedInt("inter", inter, 1, 65535 * Q3_G16_BN_GATEUP);
	const wgX = Math.ceil(inter / Q3_G16_BN_GATEUP);
	if (wgX > 65535) throw new RangeError(`q3G16GateUpWorkgroupsX (${wgX}) exceeds 65535`);
	return wgX;
}

export function q3G16DownWorkgroupsX(hidden: number): number {
	boundedInt("hidden", hidden, 1, 65535 * Q3_G16_BN_DOWN);
	const wgX = Math.ceil(hidden / Q3_G16_BN_DOWN);
	if (wgX > 65535) throw new RangeError(`q3G16DownWorkgroupsX (${wgX}) exceeds 65535`);
	return wgX;
}

function emitQ3G16WgFallback(isGateUp: boolean, isDirect: boolean, gCap: number, uCap: number): string {
	const lanes = isGateUp ? Q3_G16_GU_LANES : Q3_G16_DN_LANES;
	const redSteps = lanes === 32 ? [16, 8, 4, 2] : [8, 4, 2];
	const redBody = redSteps
		.map((s) => `\tif (kLane < ${s}u) { shRed[redBase + kLane] += shRed[redBase + kLane + ${s}u]; }\n\tworkgroupBarrier();`)
		.join("\n");
	const emitSub4 = [0, 1, 2, 3]
		.map(
			(sub) => /* wgsl */ `				{
					let u0 = ${unpackQ3Expr("lo0", "hi0", "s0", "b0", sub)};
					let u1 = ${unpackQ3Expr("lo1", "hi1", "s1", "b1", sub)};
					let xv = X[xBase + xOff + ${sub}u];
					a0 += dot(u0, xv);
					a1 += dot(u1, xv);
				}`,
		)
		.join("\n");

	const rowSetup = isGateUp
		? `	let outRow = wg.x * ${Q3_G16_BN_GATEUP}u + rowLocal;
	let validRow = outRow < d.rows;
	let rClamped = min(outRow, d.rows - 1u);`
		: `	let outRow0 = wg.x * ${Q3_G16_BN_DOWN}u + rowLocal * 2u;
	let outRow1 = outRow0 + 1u;
	let validRow0 = outRow0 < d.rows;
	let validRow1 = outRow1 < d.rows;
	let rc0 = min(outRow0, d.rows - 1u);
	let rc1 = min(outRow1, d.rows - 1u);`;

	const rowIndices = isGateUp
		? `let row0 = expert * 2u * d.rows + 2u * rClamped; let row1 = row0 + 1u;`
		: `let row0 = expert * d.rows + rc0; let row1 = expert * d.rows + rc1;`;

	const storeBody = isGateUp
		? `if (validRow) { Act[pairIdx * d.rows + outRow] = ${softcapExpr("s0", gCap)} * sigmoid_safe(s0) * ${softcapExpr("s1", uCap)}; }`
		: `let gw = RouteWeights[pairIdx]; if (validRow0) { PairOut[pairIdx * d.rows + outRow0] = gw * s0; } if (validRow1) { PairOut[pairIdx * d.rows + outRow1] = gw * s1; }`;

	return /* wgsl */ `var<workgroup> shRed: array<f32, ${Q3_G16_WG_SIZE}>;

fn reduce_g16_wg(val: f32, redBase: u32, kLane: u32) -> f32 {
	shRed[redBase + kLane] = val;
	workgroupBarrier();
${redBody}
	let out = shRed[redBase] + shRed[redBase + 1u];
	workgroupBarrier();
	return out;
}

fn run_wg_g16(wg: vec3<u32>, lid: vec3<u32>${isDirect ? ", nwgY: u32" : ""}) {
	let kLane = lid.x;
	let rowLocal = lid.y;
	let redBase = rowLocal * ${lanes}u;
	let loWordsPerRow = d.pairsPerRow * 2u;
${rowSetup}
${isDirect ? "\tlet totalTiles = TileArgs[1];\n\tfor (var tileIdx = wg.y; tileIdx < totalTiles; tileIdx += nwgY) {" : "\tlet tileIdx = wg.y; {"}
		let tile = Tiles[tileIdx];
		let expert = tile.expert;
		let cnt = tile.count;
		if (cnt == 0u) { ${isDirect ? "continue;" : "return;"} }
		${rowIndices}
		for (var m = 0u; m < cnt; m++) {
			let p = tile_pair(tile, m);
			let xBase = ${isGateUp ? "(p >> 8u) * d.xRowVec4" : "((p >> 8u) * d.topK + (p & 0xffu)) * d.xRowVec4"};
			var a0 = 0.0;
			var a1 = 0.0;
			for (var wi = kLane; wi < loWordsPerRow; wi += ${lanes}u) {
				let hiIdx = wi >> 1u;
				let hiShift = (wi & 1u) * 4u;
				let scW = wi >> 3u;
				let hiHalf = (wi & 4u) != 0u;
				let lo0 = Lo[row0 * loWordsPerRow + wi];
				let lo1 = Lo[row1 * loWordsPerRow + wi];
				let hi0 = Hi[row0 * d.pairsPerRow + hiIdx] >> hiShift;
				let hi1 = Hi[row1 * d.pairsPerRow + hiIdx] >> hiShift;
				let sc0p = unpack2x16float(Sc[row0 * d.scWordsPerRow + scW]);
				let sc1p = unpack2x16float(Sc[row1 * d.scWordsPerRow + scW]);
				let sc0 = select(sc0p.x, sc0p.y, hiHalf);
				let sc1 = select(sc1p.x, sc1p.y, hiHalf);
				let s0 = sc0 * 255.0; let b0 = -3.5 * sc0;
				let s1 = sc1 * 255.0; let b1 = -3.5 * sc1;
				let xOff = wi * 4u;
${emitSub4}
			}
			let s0 = reduce_g16_wg(a0, redBase, kLane);
			let s1 = reduce_g16_wg(a1, redBase, kLane);
			if (kLane == 0u) {
				let pairIdx = (p >> 8u) * d.topK + (p & 0xffu);
				${storeBody}
			}
		}
	}
}`;
}

function emitQ3G16FastSlice(
	startM: number,
	n: number,
	isGateUp: boolean,
	gCap: number,
	uCap: number,
): string {
	const lanes = isGateUp ? Q3_G16_GU_LANES : Q3_G16_DN_LANES;
	const pExpr = (m: number) => (m < 4 ? `tile.p0[${m}]` : `tile.p1[${m - 4}]`);
	const ms = range(n).map((k) => startM + k);
	const header = ms
		.map((m) => {
			const xBase = isGateUp
				? `(p_${m} >> 8u) * d.xRowVec4`
				: `((p_${m} >> 8u) * d.topK + (p_${m} & 0xffu)) * d.xRowVec4`;
			return `		let p_${m} = ${pExpr(m)}; let xBase_${m} = ${xBase}; var a0_${m} = 0.0; var a1_${m} = 0.0;`;
		})
		.join("\n");

	const subs = [0, 1, 2, 3]
		.map(
			(sub) => /* wgsl */ `			{
				let u0 = ${unpackQ3Expr("lo0", "hi0", "s0", "b0", sub)};
				let u1 = ${unpackQ3Expr("lo1", "hi1", "s1", "b1", sub)};
${ms
	.map(
		(m) =>
			`				{ let xv = X[xBase_${m} + xOff + ${sub}u]; a0_${m} += dot(u0, xv); a1_${m} += dot(u1, xv); }`,
	)
	.join("\n")}
			}`,
		)
		.join("\n");

	const loopBody = /* wgsl */ `		for (var wi = kLane; wi < loWordsPerRow; wi += ${lanes}u) {
			let hiIdx = wi >> 1u;
			let hiShift = (wi & 1u) * 4u;
			let scW = wi >> 3u;
			let hiHalf = (wi & 4u) != 0u;
			let lo0 = Lo[row0 * loWordsPerRow + wi];
			let lo1 = Lo[row1 * loWordsPerRow + wi];
			let hi0 = Hi[row0 * d.pairsPerRow + hiIdx] >> hiShift;
			let hi1 = Hi[row1 * d.pairsPerRow + hiIdx] >> hiShift;
			let sc0p = unpack2x16float(Sc[row0 * d.scWordsPerRow + scW]);
			let sc1p = unpack2x16float(Sc[row1 * d.scWordsPerRow + scW]);
			let sc0 = select(sc0p.x, sc0p.y, hiHalf);
			let sc1 = select(sc1p.x, sc1p.y, hiHalf);
			let s0 = sc0 * 255.0; let b0 = -3.5 * sc0;
			let s1 = sc1 * 255.0; let b1 = -3.5 * sc1;
			let xOff = wi * 4u;
${subs}
		}`;

	const sgReduce = (accExpr: string, outVar: string) =>
		lanes === 32
			? `		let ${outVar} = subgroupAdd(${accExpr});`
			: `		var ${outVar} = ${accExpr}; ${outVar} += subgroupShuffleXor(${outVar}, 8u); ${outVar} += subgroupShuffleXor(${outVar}, 4u); ${outVar} += subgroupShuffleXor(${outVar}, 2u); ${outVar} += subgroupShuffleXor(${outVar}, 1u);`;

	const stores = ms
		.map((m) => {
			const r0 = sgReduce(`a0_${m}`, `s0_${m}`);
			const r1 = sgReduce(`a1_${m}`, `s1_${m}`);
			if (isGateUp) {
				const sit = `${softcapExpr(`s0_${m}`, gCap)} * sigmoid_safe(s0_${m}) * ${softcapExpr(`s1_${m}`, uCap)}`;
				return /* wgsl */ `${r0}
${r1}
		if (kLane == 0u && validRow) {
			let pairIdx = (p_${m} >> 8u) * d.topK + (p_${m} & 0xffu);
			Act[pairIdx * d.rows + outRow] = ${sit};
		}`;
			}
			return /* wgsl */ `${r0}
${r1}
		if (kLane == 0u) {
			let pairIdx = (p_${m} >> 8u) * d.topK + (p_${m} & 0xffu);
			let gw = RouteWeights[pairIdx];
			if (validRow0) { PairOut[pairIdx * d.rows + outRow0] = gw * s0_${m}; }
			if (validRow1) { PairOut[pairIdx * d.rows + outRow1] = gw * s1_${m}; }
		}`;
		})
		.join("\n");

	return /* wgsl */ `		{
${header}
${loopBody}
${stores}
		}`;
}

function emitQ3G16FastLadder(isGateUp: boolean, gCap: number, uCap: number): string {
	return range(8)
		.map((idx) => {
			const c = idx + 1;
			const kw = idx === 0 ? "if" : idx === 7 ? "else" : "else if";
			const cond = idx === 7 ? "" : ` (cnt == ${c}u)`;
			const body =
				c <= 4
					? emitQ3G16FastSlice(0, c, isGateUp, gCap, uCap)
					: `${emitQ3G16FastSlice(0, 4, isGateUp, gCap, uCap)}\n${emitQ3G16FastSlice(4, c - 4, isGateUp, gCap, uCap)}`;
			return `\t${kw}${cond} {\n${body}\n\t}`;
		})
		.join("\n");
}

function emitQ3G16Shader(isGateUp: boolean, isDirect: boolean, useSubgroups: boolean, gCap: number, uCap: number): string {
	const lanes = isGateUp ? Q3_G16_GU_LANES : Q3_G16_DN_LANES;
	const wgY = isGateUp ? Q3_G16_GU_WG_Y : Q3_G16_DN_WG_Y;
	const extraParam = isDirect ? ", @builtin(num_workgroups) nwg: vec3<u32>" : "";
	const wgCall = `run_wg_g16(wg, lid${isDirect ? ", nwg.y" : ""});`;

	const bindings = isGateUp
		? `@group(0) @binding(0) var<storage, read> Lo: array<u32>;
@group(0) @binding(1) var<storage, read> Hi: array<u32>;
@group(0) @binding(2) var<storage, read> Sc: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Act: array<f32>;
@group(0) @binding(5) var<uniform> d: Q3KStepDims;
@group(0) @binding(6) var<storage, read> Tiles: array<KStepExpertTile>;${isDirect ? "\n@group(0) @binding(7) var<storage, read> TileArgs: array<u32>;" : ""}`
		: `@group(0) @binding(0) var<storage, read> Lo: array<u32>;
@group(0) @binding(1) var<storage, read> Hi: array<u32>;
@group(0) @binding(2) var<storage, read> Sc: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> PairOut: array<f32>;
@group(0) @binding(5) var<uniform> d: Q3KStepDims;
@group(0) @binding(6) var<storage, read> Tiles: array<KStepExpertTile>;
@group(0) @binding(7) var<storage, read> RouteWeights: array<f32>;${isDirect ? "\n@group(0) @binding(8) var<storage, read> TileArgs: array<u32>;" : ""}`;

	if (!useSubgroups) {
		return /* wgsl */ `${COMMON_Q3_KSTEP_WGSL}
${bindings}
${emitQ3G16WgFallback(isGateUp, isDirect, gCap, uCap)}

@compute @workgroup_size(${lanes}, ${wgY}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${extraParam}) {
	${wgCall}
}`;
	}

	const fastRowSetup = isGateUp
		? `	let outRow = wg.x * ${Q3_G16_BN_GATEUP}u + rowLocal;
	let validRow = outRow < d.rows;
	let rClamped = min(outRow, d.rows - 1u);`
		: `	let outRow0 = wg.x * ${Q3_G16_BN_DOWN}u + rowLocal * 2u;
	let outRow1 = outRow0 + 1u;
	let validRow0 = outRow0 < d.rows;
	let validRow1 = outRow1 < d.rows;
	let rc0 = min(outRow0, d.rows - 1u);
	let rc1 = min(outRow1, d.rows - 1u);`;

	const fastRowIndices = isGateUp
		? `	let row0 = expert * 2u * d.rows + 2u * rClamped;
	let row1 = row0 + 1u;`
		: `	let row0 = expert * d.rows + rc0;
	let row1 = expert * d.rows + rc1;`;

	const fastTileBody = `${fastRowIndices}\n\n${emitQ3G16FastLadder(isGateUp, gCap, uCap)}`;
	const fastWrap = isDirect
		? `	let totalTiles = TileArgs[1];
	for (var tileIdx = wg.y; tileIdx < totalTiles; tileIdx += nwg.y) {
		let tile = Tiles[tileIdx];
		let expert = tile.expert;
		let cnt = tile.count;
		if (cnt == 0u) { continue; }
${fastTileBody}
	}`
		: `	let tile = Tiles[wg.y];
	let expert = tile.expert;
	let cnt = tile.count;
	if (cnt == 0u) { return; }
${fastTileBody}`;

	const sgGuard = isGateUp
		? `sgSize != 32u || sgSize * sgCount != ${Q3_G16_WG_SIZE}u`
		: `sgSize < 16u || sgSize * sgCount != ${Q3_G16_WG_SIZE}u`;
	const sgMap = isGateUp
		? `	let kLane = sgLane;\n\tlet rowLocal = sgId;`
		: `	let subgroupIndex = sgId * sgSize + sgLane;\n\tlet kLane = subgroupIndex & 15u;\n\tlet rowLocal = subgroupIndex >> 4u;`;

	return /* wgsl */ `${Q3_SUBGROUP_DIRECTIVES}${COMMON_Q3_KSTEP_WGSL}
${bindings}
${emitQ3G16WgFallback(isGateUp, isDirect, gCap, uCap)}

@compute @workgroup_size(${lanes}, ${wgY}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${Q3_SUBGROUP_PARAMETERS}${extraParam}) {
	// Single uniform WGSL §15.5 partial-subgroup guard keeps the fast 16w/lane path zero-barrier.
	if (${sgGuard}) {
		${wgCall}
		return;
	}
${sgMap}
	let loWordsPerRow = d.pairsPerRow * 2u;
${fastRowSetup}
${fastWrap}
}`;
}

/** Coalesced 16w/lane 32-lane TILE_M=8 Q3_G64 `gate_up` shader (128B full-cacheline Lo, unmodified Lo/Hi/Sc). */
export function q3KStepGateUpG16WGSL(opts: KStepMoePipelineOptions = {}, useSubgroups = true): string {
	return emitQ3G16Shader(true, false, useSubgroups, opts.gateCap ?? 4.0, opts.upCap ?? 25.0);
}

/** Coalesced 16w/lane 16-lane TILE_M=8 Q3_G64 `down` shader (unmodified Lo/Hi/Sc, avoids L=32 tail on I=1152). */
export function q3KStepDownG16WGSL(useSubgroups = true): string {
	return emitQ3G16Shader(false, false, useSubgroups, 4.0, 25.0);
}

/** Direct grid-stride coalesced 16w/lane 32-lane TILE_M=8 Q3_G64 `gate_up` shader (reads `TileArgs[1]`). */
export function q3KStepGateUpG16DirectWGSL(opts: KStepMoePipelineOptions = {}, useSubgroups = true): string {
	return emitQ3G16Shader(true, true, useSubgroups, opts.gateCap ?? 4.0, opts.upCap ?? 25.0);
}

/** Direct grid-stride coalesced 16w/lane 16-lane TILE_M=8 Q3_G64 `down` shader (reads `TileArgs[1]`). */
export function q3KStepDownG16DirectWGSL(useSubgroups = true): string {
	return emitQ3G16Shader(false, true, useSubgroups, 4.0, 25.0);
}

export function createQ3KStepPipelines(
	device: GPUDevice,
	opts: KStepMoePipelineOptions = {},
): Q3KStepPipelines {
	const adapterInfo = (
		device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }
	).adapterInfo;
	const minSg = adapterInfo?.subgroupMinSize ?? 0;
	const maxSg = adapterInfo?.subgroupMaxSize ?? 0;
	const isPow2 = (n: number) => Number.isInteger(n) && n > 0 && (n & (n - 1)) === 0;
	const wgSize = KSTEP_LANES * KSTEP_ROW_GROUPS;
	const hasSgId = globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("subgroup_id") ?? false;
	const useSubgroups =
		!opts.forceWorkgroupFallback &&
		device.features.has("subgroups") &&
		isPow2(minSg) &&
		isPow2(maxSg) &&
		minSg >= KSTEP_LANES &&
		maxSg >= minSg &&
		maxSg <= wgSize &&
		hasSgId;
	const useSubgroupsM2 =
		!opts.forceWorkgroupFallback &&
		device.features.has("subgroups") &&
		isPow2(minSg) &&
		isPow2(maxSg) &&
		minSg >= Q3_M2_GU_LANES &&
		maxSg >= minSg &&
		maxSg <= Q3_M2_WG_SIZE &&
		hasSgId;
	const useSubgroupsM2Exact =
		!opts.forceWorkgroupFallback &&
		device.features.has("subgroups") &&
		isPow2(minSg) &&
		isPow2(maxSg) &&
		minSg >= KSTEP_LANES &&
		maxSg >= minSg &&
		maxSg <= Q3_M2_EXACT_WG_SIZE &&
		hasSgId;
	const useSubgroupsG16Gu =
		!opts.forceWorkgroupFallback &&
		device.features.has("subgroups") &&
		minSg === 32 &&
		maxSg === 32 &&
		hasSgId;
	const useSubgroupsG16Dn =
		!opts.forceWorkgroupFallback &&
		device.features.has("subgroups") &&
		isPow2(minSg) &&
		isPow2(maxSg) &&
		minSg >= Q3_G16_DN_LANES &&
		maxSg >= minSg &&
		maxSg <= Q3_G16_WG_SIZE &&
		hasSgId;
	const useSubgroupsG16 = useSubgroupsG16Gu && useSubgroupsG16Dn;
	const tag = useSubgroups ? "sg8" : "wg8";
	const tagM2 = useSubgroupsM2 ? "sg" : "wg";
	const tagM2Exact = useSubgroupsM2Exact ? "sg8" : "wg8";
	const tagG16Gu = useSubgroupsG16Gu ? "sg32" : "wg32";
	const tagG16Dn = useSubgroupsG16Dn ? "sg16" : "wg16";
	const mk = (label: string, code: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
		});
	const usesBuildTilesM2Sg32 = q3BuildTilesM2Sg32Supported(device, opts.forceWorkgroupFallback === true);
	return {
		usesSubgroups: useSubgroups,
		usesSubgroupsM2: useSubgroupsM2,
		usesSubgroupsG16: useSubgroupsG16,
		usesBuildTilesM2Sg32,
		nvfp4ToQ3: mk("q3_g64_requant_nvfp4", nvfp4ToQ3WGSL()),
		mxfp8ToQ3: mk("q3_g64_requant_mxfp8", mxfp8ToQ3WGSL()),
		buildTiles: mk("q3_kstep_build_tiles_m8", BUILD_KSTEP_TILES_WGSL),
		buildTilesFastM8: mk("q3_kstep_build_tiles_fast_m8", Q3_BUILD_TILES_FAST_M8_WGSL),
		buildTilesM2: mk(
			usesBuildTilesM2Sg32 ? "q3_kstep_build_tiles_m2_sg32" : "q3_kstep_build_tiles_m2",
			usesBuildTilesM2Sg32 ? Q3_BUILD_TILES_M2_SG32_WGSL : Q3_BUILD_TILES_M2_WGSL,
		),
		gateUp: mk(`q3_kstep_g64_gate_up_${tag}`, q3KStepGateUpWGSL(opts, useSubgroups)),
		down: mk(`q3_kstep_g64_down_${tag}`, q3KStepDownWGSL(useSubgroups)),
		gateUpDirect: mk(`q3_kstep_g64_gate_up_direct_${tag}`, q3KStepGateUpDirectWGSL(opts, useSubgroups)),
		downDirect: mk(`q3_kstep_g64_down_direct_${tag}`, q3KStepDownDirectWGSL(useSubgroups)),
		gateUpG16: mk(`q3_kstep_g16_gate_up_${tagG16Gu}`, q3KStepGateUpG16WGSL(opts, useSubgroupsG16Gu)),
		downG16: mk(`q3_kstep_g16_down_${tagG16Dn}`, q3KStepDownG16WGSL(useSubgroupsG16Dn)),
		gateUpG16Direct: mk(`q3_kstep_g16_gate_up_direct_${tagG16Gu}`, q3KStepGateUpG16DirectWGSL(opts, useSubgroupsG16Gu)),
		downG16Direct: mk(`q3_kstep_g16_down_direct_${tagG16Dn}`, q3KStepDownG16DirectWGSL(useSubgroupsG16Dn)),
		gateUpM2: mk(`q3_m2_g64_gate_up_${tagM2}`, q3M2GateUpWGSL(opts, useSubgroupsM2)),
		downM2: mk(`q3_m2_g64_down_${tagM2}`, q3M2DownWGSL(useSubgroupsM2)),
		gateUpM2Direct: mk(`q3_m2_g64_gate_up_direct_${tagM2}`, q3M2GateUpDirectWGSL(opts, useSubgroupsM2)),
		downM2Direct: mk(`q3_m2_g64_down_direct_${tagM2}`, q3M2DownDirectWGSL(useSubgroupsM2)),
		gateUpM2Exact: mk(`q3_m2_exact_g64_gate_up_${tagM2Exact}`, q3M2ExactGateUpWGSL(opts, useSubgroupsM2Exact)),
		downM2Exact: mk(`q3_m2_exact_g64_down_${tagM2Exact}`, q3M2ExactDownWGSL(useSubgroupsM2Exact)),
		gateUpM2ExactDirect: mk(`q3_m2_exact_g64_gate_up_direct_${tagM2Exact}`, q3M2ExactGateUpDirectWGSL(opts, useSubgroupsM2Exact)),
		downM2ExactDirect: mk(`q3_m2_exact_g64_down_direct_${tagM2Exact}`, q3M2ExactDownDirectWGSL(useSubgroupsM2Exact)),
		reduceTokens: mk("q3_kstep_reduce_tokens", REDUCE_TOKENS_WGSL),
	};
}

// ------------------------------------------------------------------ 5. 2D Shared-Memory vec4<f16> BK=64 Prefill MoE (TILE_M=8 & TILE_M=32)

export function q3PrefillGateUpWorkgroupsX(inter: number): number {
	boundedInt("inter", inter, 1, 65535 * Q3_PREFILL_BN_GATEUP);
	const wgX = Math.ceil(inter / Q3_PREFILL_BN_GATEUP);
	if (wgX > 65535) throw new RangeError(`q3PrefillGateUpWorkgroupsX (${wgX}) exceeds 65535`);
	return wgX;
}

export function q3PrefillDownWorkgroupsX(hidden: number): number {
	boundedInt("hidden", hidden, 1, 65535 * Q3_PREFILL_BN_DOWN);
	const wgX = Math.ceil(hidden / Q3_PREFILL_BN_DOWN);
	if (wgX > 65535) throw new RangeError(`q3PrefillDownWorkgroupsX (${wgX}) exceeds 65535`);
	return wgX;
}

/** Safe upper bound on `TILE_M=16` prefill tiles for `(numTokens, topK, numExperts)`. */
export function maxQ3PrefillTilesM16(numTokens: number, topK: number, numExperts: number): number {
	boundedInt("numTokens", numTokens, 1, 0xffffff);
	boundedInt("topK", topK, 1, 255);
	boundedInt("numExperts", numExperts, 1, 128);
	const pairs = numTokens * topK;
	if (pairs > 0x7fffffff) throw new RangeError("numTokens * topK exceeds safe planner bounds");
	return Math.max(1, Math.min(pairs, Math.min(pairs, numExperts) + Math.floor(pairs / Q3_PREFILL_M16_TILE_M)));
}

/** Safe upper bound on `TILE_M=32` prefill tiles for `(numTokens, topK, numExperts)`. */
export function maxQ3PrefillTilesM32(numTokens: number, topK: number, numExperts: number): number {
	boundedInt("numTokens", numTokens, 1, 0xffffff);
	boundedInt("topK", topK, 1, 255);
	boundedInt("numExperts", numExperts, 1, 128);
	const pairs = numTokens * topK;
	if (pairs > 0x7fffffff) throw new RangeError("numTokens * topK exceeds safe planner bounds");
	return Math.max(1, Math.min(pairs, Math.min(pairs, numExperts) + Math.floor(pairs / Q3_PREFILL_M32_TILE_M)));
}

/**
 * Portable WebGPU 1.0 O(totalPairs / 128) atomic-histogram expert tile planner (`TILE_M = 8`, `16`, or `32`;
 * zero subgroups, `10,240 B` workgroup storage <= 16 KiB, fast path up to 4096 pairs with global fallback).
 * Skips inactive bounded-prefill sentinel IDs (`rid >= d.numExperts`, e.g. `255`) cleanly.
 */
function emitQ3BuildPrefillTilesFastWGSL(tileM: 8 | 16 | 32): string {
	const shift = tileM === 8 ? 3 : tileM === 16 ? 4 : 5;
	const mask = tileM - 1;
	const tileStruct =
		tileM === 8
			? `struct Q3PrefillTile { expert: u32, count: u32, _pad0: u32, _pad1: u32, p0: vec4<u32>, p1: vec4<u32> }`
			: `struct Q3PrefillTile { expert: u32, count: u32, _pad0: u32, _pad1: u32, p: array<vec4<u32>, ${tileM / 4}> }`;
	const emitFastTiles =
		tileM === 8
			? `		for (var tOff = 0u; tOff < nTiles; tOff++) {
			let start = pairBase + (tOff << 3u);
			let tCnt = min(8u, cnt - (tOff << 3u));
			var v0 = vec4<u32>(fill);
			var v1 = vec4<u32>(fill);
			for (var m = 0u; m < tCnt; m++) {
				let idx = start + m;
				let p16 = (atomicLoad(&shPairs[idx >> 1u]) >> ((idx & 1u) << 4u)) & 0xffffu;
				let pk = ((p16 >> 4u) << 8u) | (p16 & 0xfu);
				if (m < 4u) { v0[m] = pk; } else { v1[m - 4u] = pk; }
			}
			Tiles[tileBase + tOff] = Q3PrefillTile(e, tCnt, 0u, 0u, v0, v1);
		}`
			: `		for (var tOff = 0u; tOff < nTiles; tOff++) {
			let start = pairBase + (tOff << ${shift}u);
			let tCnt = min(${tileM}u, cnt - (tOff << ${shift}u));
			var pArr: array<vec4<u32>, ${tileM / 4}>;
			for (var g = 0u; g < ${tileM / 4}u; g++) { pArr[g] = vec4<u32>(fill); }
			for (var m = 0u; m < tCnt; m++) {
				let idx = start + m;
				let p16 = (atomicLoad(&shPairs[idx >> 1u]) >> ((idx & 1u) << 4u)) & 0xffffu;
				let pk = ((p16 >> 4u) << 8u) | (p16 & 0xfu);
				pArr[m >> 2u][m & 3u] = pk;
			}
			Tiles[tileBase + tOff] = Q3PrefillTile(e, tCnt, 0u, 0u, pArr);
		}`;
	const emitFallbackStore = (cntExpr: string) =>
		tileM === 8
			? `Tiles[tileBase + tOff] = Q3PrefillTile(e, ${cntExpr}, 0u, 0u, vec4<u32>(buf[0], buf[1], buf[2], buf[3]), vec4<u32>(buf[4], buf[5], buf[6], buf[7]));`
			: `{ var pArr: array<vec4<u32>, ${tileM / 4}>; for (var g = 0u; g < ${tileM / 4}u; g++) { pArr[g] = vec4<u32>(buf[g * 4u], buf[g * 4u + 1u], buf[g * 4u + 2u], buf[g * 4u + 3u]); } Tiles[tileBase + tOff] = Q3PrefillTile(e, ${cntExpr}, 0u, 0u, pArr); }`;

	return /* wgsl */ `struct PlanUniform {
	numTokens: u32,
	topK: u32,
	numExperts: u32,
	gateUpWgX: u32,
	downWgX: u32,
	_p0: u32,
	_p1: u32,
	_p2: u32,
}
${tileStruct}
@group(0) @binding(0) var<uniform> d: PlanUniform;
@group(0) @binding(1) var<storage, read> RouteIds: array<u32>;
@group(0) @binding(2) var<storage, read_write> Tiles: array<Q3PrefillTile>;
@group(0) @binding(3) var<storage, read_write> IndirectGateUp: array<u32>;
@group(0) @binding(4) var<storage, read_write> IndirectDown: array<u32>;

var<workgroup> shCnt: array<atomic<u32>, 128>;
var<workgroup> shCur: array<atomic<u32>, 128>;
var<workgroup> shPairBase: array<u32, 128>;
var<workgroup> shTileBase: array<u32, 128>;
var<workgroup> shPairs: array<atomic<u32>, 2048>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(local_invocation_index) e: u32) {
	let totalPairs = d.numTokens * d.topK;
	let useFast = totalPairs <= 4096u && d.topK <= 16u && d.numTokens <= 4096u && d.numExperts <= 128u;
	atomicStore(&shCnt[e], 0u);
	atomicStore(&shCur[e], 0u);
	if (useFast) {
		let clearWords = (totalPairs + 1u) >> 1u;
		for (var w = e; w < clearWords; w += 128u) {
			atomicStore(&shPairs[w], 0u);
		}
	}
	workgroupBarrier();

	if (useFast) {
		for (var i = e; i < totalPairs; i += 128u) {
			let rid = RouteIds[i];
			if (rid < d.numExperts) { atomicAdd(&shCnt[rid], 1u); }
		}
	} else if (e < d.numExperts) {
		var c = 0u;
		for (var i = 0u; i < totalPairs; i++) {
			if (RouteIds[i] == e) { c += 1u; }
		}
		atomicStore(&shCnt[e], c);
	}
	workgroupBarrier();

	let cnt = select(0u, atomicLoad(&shCnt[e]), e < d.numExperts);
	let nTiles = (cnt + ${mask}u) >> ${shift}u;
	shPairBase[e] = cnt;
	shTileBase[e] = nTiles;
	workgroupBarrier();

	for (var offset = 1u; offset < 128u; offset <<= 1u) {
		var addP = 0u;
		var addT = 0u;
		if (e >= offset) {
			addP = shPairBase[e - offset];
			addT = shTileBase[e - offset];
		}
		workgroupBarrier();
		shPairBase[e] = shPairBase[e] + addP;
		shTileBase[e] = shTileBase[e] + addT;
		workgroupBarrier();
	}

	let pairBase = shPairBase[e] - cnt;
	let tileBase = shTileBase[e] - nTiles;
	shPairBase[e] = pairBase;
	if (e == 127u) {
		let totalTiles = tileBase + nTiles;
		IndirectGateUp[0] = d.gateUpWgX;
		IndirectGateUp[1] = totalTiles;
		IndirectGateUp[2] = 1u;
		IndirectDown[0] = d.downWgX;
		IndirectDown[1] = totalTiles;
		IndirectDown[2] = 1u;
	}
	workgroupBarrier();

	if (useFast) {
		for (var i = e; i < totalPairs; i += 128u) {
			let rid = RouteIds[i];
			if (rid < d.numExperts) {
				let pos = atomicAdd(&shCur[rid], 1u);
				let idx = shPairBase[rid] + pos;
				let tok = i / d.topK;
				let slot = i - tok * d.topK;
				let p16 = ((tok << 4u) | (slot & 0xfu)) & 0xffffu;
				atomicOr(&shPairs[idx >> 1u], p16 << ((idx & 1u) << 4u));
			}
		}
		workgroupBarrier();

		if (cnt == 0u || e >= d.numExperts) { return; }
		let firstP16 = (atomicLoad(&shPairs[pairBase >> 1u]) >> ((pairBase & 1u) << 4u)) & 0xffffu;
		let fill = ((firstP16 >> 4u) << 8u) | (firstP16 & 0xfu);
${emitFastTiles}
		return;
	}

	if (cnt == 0u || e >= d.numExperts) { return; }
	var tOff = 0u;
	var cur = 0u;
	var buf: array<u32, ${tileM}>;
	for (var i = 0u; i < totalPairs; i++) {
		if (RouteIds[i] == e) {
			let tok = i / d.topK;
			let slot = i - tok * d.topK;
			buf[cur] = (tok << 8u) | slot;
			cur += 1u;
			if (cur == ${tileM}u) {
				${emitFallbackStore(`${tileM}u`)}
				tOff += 1u;
				cur = 0u;
			}
		}
	}
	if (cur > 0u) {
		let fill = buf[0];
		for (var m = cur; m < ${tileM}u; m++) { buf[m] = fill; }
		${emitFallbackStore("cur")}
	}
}`;
}

/** Portable WebGPU 1.0 O(totalPairs / 128) atomic-histogram `TILE_M=8` planner (48-byte `KStepExpertTile`, 10,240 B smem). */
export const Q3_BUILD_TILES_FAST_M8_WGSL = emitQ3BuildPrefillTilesFastWGSL(8);

/** Portable WebGPU 1.0 O(totalPairs / 128) atomic-histogram `TILE_M=16` planner (80-byte `Q3PrefillTile16`, 10,240 B smem). */
export const Q3_BUILD_TILES_M16_WGSL = emitQ3BuildPrefillTilesFastWGSL(16);

/** Portable WebGPU 1.0 O(totalPairs / 128) atomic-histogram `TILE_M=32` planner (144-byte `Q3PrefillTile32`, 10,240 B smem). */
export const Q3_BUILD_TILES_FAST_M32_WGSL = emitQ3BuildPrefillTilesFastWGSL(32);

/**
 * Single-workgroup GPU-resident `TILE_M=32` expert tile planner (up to 128 experts; shared-memory fast path
 * up to 4096 pairs = T=512 x topK=8, global fallback above). Produces 144-byte `Q3PrefillTile32` descriptors
 * and populates indirect dispatch args for `gateUpM32` and `downM32`. Storage buffers: 4.
 */
export const Q3_BUILD_TILES_M32_WGSL = /* wgsl */ `
struct PlanUniform {
	numTokens: u32,
	topK: u32,
	numExperts: u32,
	gateUpWgX: u32,
	downWgX: u32,
	_p0: u32,
	_p1: u32,
	_p2: u32,
}
struct Q3PrefillTile32 {
	expert: u32,
	count: u32,
	_pad0: u32,
	_pad1: u32,
	p: array<vec4<u32>, 8>,
}
@group(0) @binding(0) var<uniform> d: PlanUniform;
@group(0) @binding(1) var<storage, read> RouteIds: array<u32>;
@group(0) @binding(2) var<storage, read_write> Tiles: array<Q3PrefillTile32>;
@group(0) @binding(3) var<storage, read_write> IndirectGateUp: array<u32>;
@group(0) @binding(4) var<storage, read_write> IndirectDown: array<u32>;

// Packed 4x u8/u32: covers 4096 pairs (T=512 x topK=8) in 4096 B + 512 B shScan = 4608 B total smem (< 16 KiB).
var<workgroup> shIds: array<u32, 1024>;
var<workgroup> shScan: array<u32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(local_invocation_index) e: u32) {
	let totalPairs = d.numTokens * d.topK;
	let useShared = totalPairs <= 4096u && d.numExperts <= 128u;
	if (useShared) {
		let words = (totalPairs + 3u) >> 2u;
		for (var w = e; w < words; w += 128u) {
			let b0 = w << 2u;
			let r0 = min(RouteIds[b0], 255u);
			let lastIdx = totalPairs - 1u;
			let r1 = select(255u, min(RouteIds[min(b0 + 1u, lastIdx)], 255u), b0 + 1u < totalPairs);
			let r2 = select(255u, min(RouteIds[min(b0 + 2u, lastIdx)], 255u), b0 + 2u < totalPairs);
			let r3 = select(255u, min(RouteIds[min(b0 + 3u, lastIdx)], 255u), b0 + 3u < totalPairs);
			shIds[w] = r0 | (r1 << 8u) | (r2 << 16u) | (r3 << 24u);
		}
	}
	workgroupBarrier();

	var cnt = 0u;
	if (e < d.numExperts) {
		if (useShared) {
			for (var i = 0u; i < totalPairs; i++) {
				let rid = (shIds[i >> 2u] >> ((i & 3u) << 3u)) & 0xffu;
				if (rid == e) { cnt += 1u; }
			}
		} else {
			for (var i = 0u; i < totalPairs; i++) {
				if (RouteIds[i] == e) { cnt += 1u; }
			}
		}
	}
	let nTiles = (cnt + 31u) >> 5u;
	shScan[e] = nTiles;
	workgroupBarrier();

	for (var offset = 1u; offset < 128u; offset <<= 1u) {
		var addVal = 0u;
		if (e >= offset) { addVal = shScan[e - offset]; }
		workgroupBarrier();
		shScan[e] = shScan[e] + addVal;
		workgroupBarrier();
	}

	let tileBase = shScan[e] - nTiles;
	if (e == 127u) {
		let totalTiles = shScan[127];
		IndirectGateUp[0] = d.gateUpWgX;
		IndirectGateUp[1] = totalTiles;
		IndirectGateUp[2] = 1u;
		IndirectDown[0] = d.downWgX;
		IndirectDown[1] = totalTiles;
		IndirectDown[2] = 1u;
	}

	if (cnt == 0u || e >= d.numExperts) { return; }

	var tOff = 0u;
	var cur = 0u;
	var buf: array<u32, 32>;
	for (var i = 0u; i < totalPairs; i++) {
		var rid: u32;
		if (useShared) { rid = (shIds[i >> 2u] >> ((i & 3u) << 3u)) & 0xffu; } else { rid = RouteIds[i]; }
		if (rid == e) {
			let tok = i / d.topK;
			let slot = i - tok * d.topK;
			buf[cur] = (tok << 8u) | slot;
			cur += 1u;
			if (cur == 32u) {
				var pArr: array<vec4<u32>, 8>;
				for (var g = 0u; g < 8u; g++) {
					pArr[g] = vec4<u32>(buf[g * 4u], buf[g * 4u + 1u], buf[g * 4u + 2u], buf[g * 4u + 3u]);
				}
				Tiles[tileBase + tOff] = Q3PrefillTile32(e, 32u, 0u, 0u, pArr);
				tOff += 1u;
				cur = 0u;
			}
		}
	}
	if (cur > 0u) {
		let fill = buf[0];
		for (var m = cur; m < 32u; m++) {
			buf[m] = fill;
		}
		var pArr: array<vec4<u32>, 8>;
		for (var g = 0u; g < 8u; g++) {
			pArr[g] = vec4<u32>(buf[g * 4u], buf[g * 4u + 1u], buf[g * 4u + 2u], buf[g * 4u + 3u]);
		}
		Tiles[tileBase + tOff] = Q3PrefillTile32(e, cur, 0u, 0u, pArr);
	}
}`;

function emitQ3PrefillTiledF16Shader(
	isGateUp: boolean,
	tileM: 8 | 16 | 32,
	gCap: number,
	uCap: number,
	keepXF32 = false,
): string {
	const BM = Q3_PREFILL_BM;
	const BN = tileM;
	const WG_X = 16;
	const WG_Y = tileM === 8 ? 4 : 8;
	const nThreads = WG_X * WG_Y;
	const k4Steps = Q3_PREFILL_BK / 4;
	const STR = k4Steps + 1;
	const rPerT = BM / WG_X;
	const mPerT = BN / WG_Y;

	const tileStruct =
		tileM === 8
			? `struct Q3PrefillTile { expert: u32, count: u32, _pad0: u32, _pad1: u32, p0: vec4<u32>, p1: vec4<u32> }`
			: `struct Q3PrefillTile { expert: u32, count: u32, _pad0: u32, _pad1: u32, p: array<vec4<u32>, ${tileM / 4}> }`;

	const loadMeta =
		tileM === 8
			? `if (tid < 8u) {
		var p: u32;
		if (tid < 4u) { p = tile.p0[tid]; } else { p = tile.p1[tid - 4u]; }
		let tok = p >> 8u;
		let pair = tok * d.topK + (p & 0xffu);
		shPair[tid] = pair;
		shRow[tid] = ${isGateUp ? "tok * d.xRowVec4" : "pair * d.xRowVec4"};
		${isGateUp ? "" : "if (tid < cnt) { shWt[tid] = RouteWeights[pair]; } else { shWt[tid] = 0.0; }"}
	}`
			: `if (tid < ${tileM}u) {
		let p = tile.p[tid >> 2u][tid & 3u];
		let tok = p >> 8u;
		let pair = tok * d.topK + (p & 0xffu);
		shPair[tid] = pair;
		shRow[tid] = ${isGateUp ? "tok * d.xRowVec4" : "pair * d.xRowVec4"};
		${isGateUp ? "" : "if (tid < cnt) { shWt[tid] = RouteWeights[pair]; } else { shWt[tid] = 0.0; }"}
	}`;

	const unpackSub = (loE: string, hiE: string, sub: number) =>
		`vec4<f16>(${unpackQ3Expr(loE, hiE, "255.0", "-3.5", sub)})`;

	const pIters = (BM * 2) / nThreads;
	const loadW = range(pIters)
		.map(
			(it) => `		{
			let idx = tid + ${it * nThreads}u;
			let wr = idx >> 1u;
			let subP = idx & 1u;
			let rawRow = rawRowBlock + wr;
			let dw = wr * ${STR}u + subP * 8u;
			if (rawRow < rawRows) {
				let gRow = expert * rawRows + rawRow;
				let lo = Lo[gRow * d.pairsPerRow + pi + subP];
				let hi = Hi[gRow * d.pairsPerRow + pi + subP];
				if (subP == 0u) {
					let scp = unpack2x16float(Sc[gRow * d.scWordsPerRow + scW]);
					// Pack the original f16 group scale in the unused odd-stride padding slot (0 extra smem,
					// keeps exact {-3.5..+3.5} unit Q3 weights in smW with zero scale-induced f16 overflow).
					smW[wr * ${STR}u + 16u] = vec4<f16>(f16(select(scp.x, scp.y, hiHalf)), 0.0h, 0.0h, 0.0h);
				}
				smW[dw + 0u] = ${unpackSub("lo.x", "hi", 0)};
				smW[dw + 1u] = ${unpackSub("lo.x", "hi", 1)};
				smW[dw + 2u] = ${unpackSub("lo.x", "hi", 2)};
				smW[dw + 3u] = ${unpackSub("lo.x", "hi", 3)};
				let hb = hi >> 4u;
				smW[dw + 4u] = ${unpackSub("lo.y", "hb", 0)};
				smW[dw + 5u] = ${unpackSub("lo.y", "hb", 1)};
				smW[dw + 6u] = ${unpackSub("lo.y", "hb", 2)};
				smW[dw + 7u] = ${unpackSub("lo.y", "hb", 3)};
			} else {
				for (var k4 = 0u; k4 < 8u; k4++) { smW[dw + k4] = vec4<f16>(0.0h); }
				if (subP == 0u) { smW[wr * ${STR}u + 16u] = vec4<f16>(0.0h); }
			}
		}`,
		)
		.join("\n");

	const xIters = (BN * k4Steps) / nThreads;
	const loadX = range(xIters)
		.map(
			(it) => `		{
			let idx = tid + ${it * nThreads}u;
			let xm = idx >> 4u;
			let c4 = idx & 15u;
			var v = vec4<f32>(0.0);
			if (xm < cnt) { v = X[shRow[xm] + xOff + c4]; }
			smX[xm * ${STR}u + c4] = ${keepXF32 ? "v" : "vec4<f16>(clamp(v, vec4<f32>(-65504.0), vec4<f32>(65504.0)))"};
		}`,
		)
		.join("\n");

	const accDecls = range(mPerT)
		.map((m) => `var a_${m} = vec4<f32>(0.0);`)
		.join(" ");
	const gDecls = range(mPerT)
		.map((m) => `var g_${m} = vec4<f32>(0.0);`)
		.join(" ");
	const flushLines = range(mPerT)
		.map((m) => `a_${m} += sc4 * g_${m};`)
		.join(" ");

	const emitInnerDots = (kExpr: string): string => {
		const lines: string[] = [];
		for (let r = 0; r < rPerT; r++) {
			lines.push(`					let w${r} = vec4<f32>(smW[(rBase + ${r}u) * ${STR}u + ${kExpr}]);`);
		}
		for (let m = 0; m < mPerT; m++) {
			lines.push(
				keepXF32
					? `					let x${m} = smX[(mBase + ${m}u) * ${STR}u + ${kExpr}];`
					: `					let x${m} = vec4<f32>(smX[(mBase + ${m}u) * ${STR}u + ${kExpr}]);`,
			);
		}
		for (let m = 0; m < mPerT; m++) {
			lines.push(`					g_${m} += vec4<f32>(dot(w0, x${m}), dot(w1, x${m}), dot(w2, x${m}), dot(w3, x${m}));`);
		}
		return lines.join("\n");
	};

	const storeLines = range(mPerT)
		.map((m) =>
			isGateUp
				? `	if (mBase + ${m}u < cnt) {
		let pair = shPair[mBase + ${m}u];
		let s = a_${m};
		if (oc0 < d.rows) { Act[pair * d.rows + oc0] = ${softcapExpr("s.x", gCap)} * sigmoid_safe(s.x) * ${softcapExpr("s.y", uCap)}; }
		if (oc1 < d.rows) { Act[pair * d.rows + oc1] = ${softcapExpr("s.z", gCap)} * sigmoid_safe(s.z) * ${softcapExpr("s.w", uCap)}; }
	}`
				: `	if (mBase + ${m}u < cnt) {
		let dst = shPair[mBase + ${m}u] * d.rows + outBase;
		let s = a_${m} * shWt[mBase + ${m}u];
		if (outBase < d.rows) { PairOut[dst] = s.x; }
		if (outBase + 1u < d.rows) { PairOut[dst + 1u] = s.y; }
		if (outBase + 2u < d.rows) { PairOut[dst + 2u] = s.z; }
		if (outBase + 3u < d.rows) { PairOut[dst + 3u] = s.w; }
	}`,
		)
		.join("\n");

	const bindings = isGateUp
		? `@group(0) @binding(0) var<storage, read> Lo: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> Hi: array<u32>;
@group(0) @binding(2) var<storage, read> Sc: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Act: array<f32>;
@group(0) @binding(5) var<uniform> d: Q3KStepDims;
@group(0) @binding(6) var<storage, read> Tiles: array<Q3PrefillTile>;`
		: `@group(0) @binding(0) var<storage, read> Lo: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> Hi: array<u32>;
@group(0) @binding(2) var<storage, read> Sc: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> PairOut: array<f32>;
@group(0) @binding(5) var<uniform> d: Q3KStepDims;
@group(0) @binding(6) var<storage, read> Tiles: array<Q3PrefillTile>;
@group(0) @binding(7) var<storage, read> RouteWeights: array<f32>;`;

	return /* wgsl */ `enable f16;
struct Q3KStepDims {
	rows: u32,
	pairsPerRow: u32,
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

${bindings}

var<workgroup> smW: array<vec4<f16>, ${BM * STR}>;
var<workgroup> smX: array<${keepXF32 ? "vec4<f32>" : "vec4<f16>"}, ${BN * STR}>;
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
	${loadMeta}
	workgroupBarrier();

	let rawRows = ${isGateUp ? "d.rows << 1u" : "d.rows"};
	let rawRowBlock = wg.x * ${BM}u;
	let rBase = tx * ${rPerT}u;
	let mBase = ty * ${mPerT}u;
	${accDecls}

	for (var pi = 0u; pi < d.pairsPerRow; pi += 2u) {
		let scW = pi >> 2u;
		let hiHalf = (pi & 2u) != 0u;
		let xOff = pi * 8u;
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
			${gDecls}
			for (var k4 = 0u; k4 < ${k4Steps}u; k4 += 2u) {
				{
${emitInnerDots("k4")}
				}
				{
					let k1 = k4 + 1u;
${emitInnerDots("k1")}
				}
			}
			${flushLines}
		}
		workgroupBarrier();
	}

	${isGateUp ? `let oc0 = wg.x * ${Q3_PREFILL_BN_GATEUP}u + (tx << 1u);\n\tlet oc1 = oc0 + 1u;` : `let outBase = rawRowBlock + (tx << 2u);`}
${storeLines}
}`;
}

/** 2D shared-memory `vec4<f16>` `BK=64` Q3_G64 prefill `gate_up` + SiTU shader (`tileM` = 8, 16, or 32; 6 storage buffers). */
export function q3PrefillGateUpF16WGSL(tileM: 8 | 16 | 32, opts: KStepMoePipelineOptions = {}): string {
	return emitQ3PrefillTiledF16Shader(true, tileM, opts.gateCap ?? 4.0, opts.upCap ?? 25.0, false);
}

/** 2D shared-memory `vec4<f16>` `BK=64` Q3_G64 prefill `down` shader (`tileM` = 8, 16, or 32; 7 storage buffers). */
export function q3PrefillDownF16WGSL(tileM: 8 | 16 | 32): string {
	return emitQ3PrefillTiledF16Shader(false, tileM, 4.0, 25.0, false);
}

/**
 * 2D shared-memory `BK=64` Q3_G64 prefill `gate_up` + SiTU shader with lossless `vec4<f32>` activation staging (`smX`)
 * and exact `vec4<f16>` Q3 unit weights (`{-3.5..+3.5}`). Eliminates f16 activation quantization while keeping 2D tiling.
 */
export function q3PrefillGateUpF32XWGSL(tileM: 8 | 16 | 32, opts: KStepMoePipelineOptions = {}): string {
	return emitQ3PrefillTiledF16Shader(true, tileM, opts.gateCap ?? 4.0, opts.upCap ?? 25.0, true);
}

/** 2D shared-memory `BK=64` Q3_G64 prefill `down` shader with lossless `vec4<f32>` activation staging (`smX`). */
export function q3PrefillDownF32XWGSL(tileM: 8 | 16 | 32): string {
	return emitQ3PrefillTiledF16Shader(false, tileM, 4.0, 25.0, true);
}

/** Lazily create 2D shared-memory `vec4<f16>` `BK=64` Q3_G64 prefill MoE pipelines (requires `shader-f16`). */
export function createQ3PrefillF16Pipelines(
	device: GPUDevice,
	opts: KStepMoePipelineOptions = {},
): Q3PrefillF16Pipelines {
	if (!device.features.has("shader-f16")) {
		throw new Error("createQ3PrefillF16Pipelines requires WebGPU feature shader-f16");
	}
	if (device.limits.maxComputeWorkgroupStorageSize < Q3_PREFILL_M32_SMEM_BYTES) {
		throw new Error(
			`createQ3PrefillF16Pipelines requires >= ${Q3_PREFILL_M32_SMEM_BYTES} B workgroup storage (device has ${device.limits.maxComputeWorkgroupStorageSize} B)`,
		);
	}
	const mk = (label: string, code: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
		});
	return {
		buildTilesFastM8: mk("q3_prefill_build_tiles_fast_m8", Q3_BUILD_TILES_FAST_M8_WGSL),
		buildTilesM16: mk("q3_prefill_build_tiles_m16", Q3_BUILD_TILES_M16_WGSL),
		buildTilesM32: mk("q3_prefill_build_tiles_fast_m32", Q3_BUILD_TILES_FAST_M32_WGSL),
		gateUpM8: mk("q3_prefill_f16_bk64_gate_up_m8", q3PrefillGateUpF16WGSL(8, opts)),
		downM8: mk("q3_prefill_f16_bk64_down_m8", q3PrefillDownF16WGSL(8)),
		gateUpM16: mk("q3_prefill_f16_bk64_gate_up_m16", q3PrefillGateUpF16WGSL(16, opts)),
		downM16: mk("q3_prefill_f16_bk64_down_m16", q3PrefillDownF16WGSL(16)),
		gateUpM32: mk("q3_prefill_f16_bk64_gate_up_m32", q3PrefillGateUpF16WGSL(32, opts)),
		downM32: mk("q3_prefill_f16_bk64_down_m32", q3PrefillDownF16WGSL(32)),
	};
}

/**
 * Lazily create 2D `BK=64` Q3_G64 prefill MoE pipelines with lossless `vec4<f32>` activation staging (`smX`) and exact
 * `vec4<f16>` Q3 unit weights (`13,248 B` smem on `TILE_M=16`, `17,792 B` on `TILE_M=32`).
 */
export function createQ3PrefillF32XPipelines(
	device: GPUDevice,
	opts: KStepMoePipelineOptions = {},
): Q3PrefillF16Pipelines {
	if (!device.features.has("shader-f16")) {
		throw new Error("createQ3PrefillF32XPipelines requires WebGPU feature shader-f16");
	}
	if (device.limits.maxComputeWorkgroupStorageSize < Q3_PREFILL_F32X_M32_SMEM_BYTES) {
		throw new Error(
			`createQ3PrefillF32XPipelines requires >= ${Q3_PREFILL_F32X_M32_SMEM_BYTES} B workgroup storage (device has ${device.limits.maxComputeWorkgroupStorageSize} B)`,
		);
	}
	const mk = (label: string, code: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
		});
	return {
		buildTilesFastM8: mk("q3_prefill_build_tiles_fast_m8", Q3_BUILD_TILES_FAST_M8_WGSL),
		buildTilesM16: mk("q3_prefill_build_tiles_m16", Q3_BUILD_TILES_M16_WGSL),
		buildTilesM32: mk("q3_prefill_build_tiles_fast_m32", Q3_BUILD_TILES_FAST_M32_WGSL),
		gateUpM8: mk("q3_prefill_f32x_bk64_gate_up_m8", q3PrefillGateUpF32XWGSL(8, opts)),
		downM8: mk("q3_prefill_f32x_bk64_down_m8", q3PrefillDownF32XWGSL(8)),
		gateUpM16: mk("q3_prefill_f32x_bk64_gate_up_m16", q3PrefillGateUpF32XWGSL(16, opts)),
		downM16: mk("q3_prefill_f32x_bk64_down_m16", q3PrefillDownF32XWGSL(16)),
		gateUpM32: mk("q3_prefill_f32x_bk64_gate_up_m32", q3PrefillGateUpF32XWGSL(32, opts)),
		downM32: mk("q3_prefill_f32x_bk64_down_m32", q3PrefillDownF32XWGSL(32)),
	};
}

export function q3Rows4GateUpWorkgroupsX(inter: number): number {
	boundedInt("inter", inter, 1, 65535 * Q3_ROWS4_BN_GATEUP);
	return Math.ceil(inter / Q3_ROWS4_BN_GATEUP);
}

export function q3Rows4DownWorkgroupsX(hidden: number): number {
	boundedInt("hidden", hidden, 1, 65535 * Q3_ROWS4_BN_DOWN);
	return Math.ceil(hidden / Q3_ROWS4_BN_DOWN);
}

/**
 * Prefill variant of `emitQ3KStepShader`: four raw rows per thread share each X load and a tile's <=8 tokens run in
 * one pass. Every (row, token) keeps the stock dot order, lanes and reduction, so outputs match it bit for bit.
 */
function emitQ3Rows4Shader(isGateUp: boolean, gCap: number, uCap: number): string {
	const rows = range(4);
	const outs = isGateUp ? 2 : 4;
	const emitPass = (n: number): string => {
		const ms = range(n);
		const header = ms
			.map((m) => {
				const xBase = isGateUp ? `(p${m} >> 8u) * d.xRowVec4` : `((p${m} >> 8u) * d.topK + (p${m} & 0xffu)) * d.xRowVec4`;
				return `let p${m} = tile.p${m >> 2}[${m & 3}]; let xBase${m} = ${xBase}; ${rows.map((r) => `var a${r}_${m} = 0.0;`).join(" ")}`;
			})
			.join("\n");
		const loads = rows
			.map(
				(r) => `let lo${r} = Lo[row${r} * d.pairsPerRow + pi]; let hi${r} = Hi[row${r} * d.pairsPerRow + pi];
let sp${r} = unpack2x16float(Sc[row${r} * d.scWordsPerRow + (pi >> 2u)]); let sc${r} = select(sp${r}.x, sp${r}.y, hiHalf);
let s${r} = sc${r} * 255.0; let b${r} = -3.5 * sc${r}; let hb${r} = hi${r} >> 4u;`,
			)
			.join("\n");
		const half = (part: "x" | "y", hi: "hi" | "hb", off: number) =>
			range(4)
				.map(
					(sub) => `{
${ms.map((m) => `let x${m} = X[xBase${m} + xOff + ${off + sub}u];`).join(" ")}
${rows.map((r) => `{ let u = ${unpackQ3Expr(`lo${r}.${part}`, `${hi}${r}`, `s${r}`, `b${r}`, sub)}; ${ms.map((m) => `a${r}_${m} += dot(u, x${m});`).join(" ")} }`).join("\n")}
}`,
				)
				.join("\n");
		const stores = ms
			.map((m) => {
				const reduce = rows
					.map((r) => [4, 2, 1].map((x) => `a${r}_${m} += subgroupShuffleXor(a${r}_${m}, ${x}u);`).join(" "))
					.join("\n");
				const store = isGateUp
					? range(2).map((k) => {
							const g = `a${2 * k}_${m}`;
							return `if (outRow + ${k}u < d.rows) { Act[pairIdx * d.rows + outRow + ${k}u] = ${softcapExpr(g, gCap)} * sigmoid_safe(${g}) * ${softcapExpr(`a${2 * k + 1}_${m}`, uCap)}; }`;
						})
					: rows.map((r) => `if (outRow + ${r}u < d.rows) { PairOut[pairIdx * d.rows + outRow + ${r}u] = RouteWeights[pairIdx] * a${r}_${m}; }`);
				return `${reduce}
if (kLane == 0u && ${m}u < cnt) {
let pairIdx = (p${m} >> 8u) * d.topK + (p${m} & 0xffu);
${store.join("\n")}
}`;
			})
			.join("\n");
		return `{
${header}
for (var pi = kLane; pi < d.pairsPerRow; pi += ${KSTEP_LANES}u) {
let hiHalf = (pi & 2u) != 0u; let xOff = pi * 8u;
${loads}
${half("x", "hi", 0)}
${half("y", "hb", 4)}
}
${stores}
}`;
	};
	const out = isGateUp ? "Act" : "PairOut";
	// Odd counts use the next even pass and skip the spare store: half the shader to compile, same speed.
	return /* wgsl */ `${Q3_SUBGROUP_DIRECTIVES}${COMMON_Q3_KSTEP_WGSL}
@group(0) @binding(0) var<storage, read> Lo: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> Hi: array<u32>;
@group(0) @binding(2) var<storage, read> Sc: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> ${out}: array<f32>;
@group(0) @binding(5) var<uniform> d: Q3KStepDims;
@group(0) @binding(6) var<storage, read> Tiles: array<KStepExpertTile>;
${isGateUp ? "" : "@group(0) @binding(7) var<storage, read> RouteWeights: array<f32>;"}
${emitQ3WgFallback(isGateUp, false, gCap, uCap, Q3_ROWS4_ROW_GROUPS)}

@compute @workgroup_size(${KSTEP_LANES}, ${Q3_ROWS4_ROW_GROUPS}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${Q3_SUBGROUP_PARAMETERS}) {
	// The fallback covers two rows per thread, so it runs once for each half of this workgroup's rows.
	if (sgSize < ${KSTEP_LANES}u || sgSize * sgCount != ${KSTEP_LANES * Q3_ROWS4_ROW_GROUPS}u) {
		run_wg8(vec3<u32>(wg.x * 2u, wg.y, wg.z), lid);
		run_wg8(vec3<u32>(wg.x * 2u + 1u, wg.y, wg.z), lid);
		return;
	}
	let subgroupIndex = sgId * sgSize + sgLane;
	let kLane = subgroupIndex & ${KSTEP_LANES - 1}u;
	let outRow = (wg.x * ${Q3_ROWS4_ROW_GROUPS}u + (subgroupIndex >> 3u)) * ${outs}u;
	let tile = Tiles[wg.y];
	let cnt = tile.count;
	if (cnt == 0u) { return; }
	let rawRows = ${isGateUp ? "2u * d.rows" : "d.rows"};
	let firstRaw = outRow * ${isGateUp ? 2 : 1}u;
${rows.map((r) => `	let row${r} = tile.expert * rawRows + min(firstRaw + ${r}u, rawRows - 1u);`).join("\n")}
	if (cnt <= 2u) ${emitPass(2)}
	else if (cnt <= 4u) ${emitPass(4)}
	else if (cnt <= 6u) ${emitPass(6)}
	else ${emitPass(8)}
}`;
}

/** Four-row prefill `gate_up` shader (6 storage buffers + 1 uniform), bit-identical to `q3KStepGateUpWGSL`. */
export function q3Rows4GateUpWGSL(opts: KStepMoePipelineOptions = {}): string {
	return emitQ3Rows4Shader(true, opts.gateCap ?? 4.0, opts.upCap ?? 25.0);
}

/** Four-row prefill `down` shader (7 storage buffers + 1 uniform), bit-identical to `q3KStepDownWGSL`. */
export function q3Rows4DownWGSL(): string {
	return emitQ3Rows4Shader(false, 4.0, 25.0);
}

function assertQ3Rows4Subgroups(device: GPUDevice): void {
	if (!device.features.has("subgroups")) {
		throw new Error("Q3 prefill rows4 pipelines require WebGPU feature subgroups");
	}
	if (!(globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("subgroup_id") ?? false)) {
		throw new Error("Q3 prefill rows4 pipelines require WGSL language feature subgroup_id");
	}
}

/** Compile the four-row prefill pipelines synchronously (0-ULP bit-exact vs `q3KStep`; requires `subgroups` + `subgroup_id`). */
export function createQ3PrefillRows4PipelinesSync(
	device: GPUDevice,
	opts: KStepMoePipelineOptions = {},
): Q3PrefillRows4Pipelines {
	assertQ3Rows4Subgroups(device);
	const mk = (label: string, code: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
		});
	return {
		gateUp: mk("q3_prefill_rows4_gate_up", q3Rows4GateUpWGSL(opts)),
		down: mk("q3_prefill_rows4_down", q3Rows4DownWGSL()),
	};
}

/** Compile the four-row prefill pipelines off the main path (the shaders are large). */
export async function createQ3PrefillRows4Pipelines(
	device: GPUDevice,
	opts: KStepMoePipelineOptions = {},
): Promise<Q3PrefillRows4Pipelines> {
	assertQ3Rows4Subgroups(device);
	const mk = (label: string, code: string) =>
		device.createComputePipelineAsync({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
		});
	const [gateUp, down] = await Promise.all([
		mk("q3_prefill_rows4_gate_up", q3Rows4GateUpWGSL(opts)),
		mk("q3_prefill_rows4_down", q3Rows4DownWGSL()),
	]);
	return { gateUp, down };
}
