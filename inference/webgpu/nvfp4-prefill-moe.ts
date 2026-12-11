// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// 2D Shared-Memory + Register-Tiled Native NVFP4 & MXFP8 Grouped MoE Prefill GEMM (TILE_M = 16)
// for Inkling 2 Mini prompt prefill (TTFT).
//
// Closes the routed MoE prefill GEMM gap for T=16..256+ prompt chunks with zero weight repacking:
//   - Reads thinkingmachines/Inkling-2-Mini @ fcd43a4 raw NVFP4 (layers 0..19, 44 visits) and
//     MXFP8 (layers 20..23, 4 visits) expert buffers directly, including alternating w13
//     (gate, up, gate, up) row interleave, per-expert NVFP4 float32 scales, and exact raw-gate SiTU:
//       SiTU(g, u) = (4 * tanh(g / 4)) * sigmoid(g) * (25 * tanh(u / 25))
//   - GPU-resident TILE_M=16 planner (`BUILD_PREFILL_TILES_WGSL`) buckets up to 128 experts into
//     80-byte PrefillExpertTile descriptors and writes indirect dispatch args (zero CPU readback).
//   - 2D tiled GEMM (`BM=16, BN=64 raw rows`, `@workgroup_size(16, 8, 1)` = 128 threads, 4x2 per thread):
//       * Default exact-FP32 path (`BK=32`, row-major padded `vec4<f32>` SRAM `smW[64*9]` + `smX[16*9]` = 11.4 KiB):
//         2 threads/row decode 32 weights/tile with zero bank conflicts, zero `shader-f16` requirement, and exact FP32 parity.
//       * Opt-in `useF16` path (`BK=64`, row-major padded `vec4<f16>` SRAM `smW[64*17]` + `smX[16*17]` = 10.8 KiB):
//         folds NVFP4 `expertScales` into `smW` for full `f16` dynamic range, widens operands before the dot product
//         so the FP32 partial sums cannot overflow f16.
//       * Zero subgroup requirement (portable across all WebGPU GPUs) & <= 7 storage buffers per stage.
//   - Reuses landed `REDUCE_TOKENS_WGSL` / `reduceTokensUniform` from `nvfp4-grouped-moe.ts` unchanged.

import { MXFP8_GROUP, NVFP4_GROUP } from "./fp-formats.ts";
import {
	GROUPED_PLANNER_MAX_EXPERTS,
	REDUCE_TOKENS_WGSL,
	referenceGroupedMoe,
	type GroupedMoePipelines,
} from "./nvfp4-grouped-moe.ts";
import type { FpFormat, FpGateUpOptions } from "./nvfp4-kernels.ts";

export const PREFILL_TILE_M = 16;
export const PREFILL_BN_RAW = 64; // 64 raw rows/WG: 32 (gate,up) pairs in gateUp, 64 hidden outputs in down
export const PREFILL_BN_GATEUP = 32; // intermediate channels per WG
export const PREFILL_BN_DOWN = 64; // hidden channels per WG
export const PREFILL_BK = 16; // 1 NVFP4 group of 16 (vec2<u32>) or 1/2 MXFP8 group of 32 (vec4<u32>)
export const PREFILL_EXPERT_TILE_BYTES = 80; // 20 u32s (16-byte aligned)
export const PREFILL_EXPERT_TILE_U32S = 20;
export const PREFILL_PLANNER_MAX_EXPERTS = GROUPED_PLANNER_MAX_EXPERTS; // 128

export interface PrefillMoeOptions extends FpGateUpOptions {
	/**
	 * Opt-in `shader-f16` storage with FP32 dot products and accumulation.
	 * Defaults to FP32 storage and does not require the `shader-f16` feature.
	 */
	useF16?: boolean;
}

export interface PrefillMoeTilePlan {
	numTokens: number;
	topK: number;
	numExperts: number;
	activeExperts: number;
	numTiles: number;
	/** Packed 80-byte PrefillExpertTile descriptors ready for GPU upload. */
	tileData: Uint32Array;
}

function boundedInt(name: string, val: number, min: number, max: number): void {
	if (!Number.isSafeInteger(val) || val < min || val > max) {
		throw new RangeError(`${name} (${val}) must be an integer in [${min}, ${max}]`);
	}
}

function validatePrefillRoutes(numTokens: number, topK: number, numExperts: number): void {
	boundedInt("numTokens", numTokens, 1, 0xffffff);
	boundedInt("topK", topK, 1, 255);
	boundedInt("numExperts", numExperts, 1, PREFILL_PLANNER_MAX_EXPERTS);
	if (numTokens * topK > 0x7fffffff) {
		throw new RangeError("numTokens * topK exceeds safe planner bounds");
	}
}

/** Exact worst-case number of TILE_M=16 expert tiles for given (numTokens, topK, numExperts). */
export function maxPrefillTiles(numTokens: number, topK: number, numExperts: number): number {
	validatePrefillRoutes(numTokens, topK, numExperts);
	const pairs = numTokens * topK;
	return Math.max(1, Math.min(pairs, Math.min(pairs, numExperts) + Math.floor(pairs / PREFILL_TILE_M)));
}

/** CPU reference TILE_M=16 expert tile-bucket plan, bit-identical to `BUILD_PREFILL_TILES_WGSL`. */
export function buildPrefillMoePlan(
	routeIds: Uint32Array,
	numTokens: number,
	topK: number,
	numExperts: number,
): PrefillMoeTilePlan {
	validatePrefillRoutes(numTokens, topK, numExperts);
	const totalPairs = numTokens * topK;
	if (routeIds.length < totalPairs) {
		throw new RangeError(`routeIds.length (${routeIds.length}) < numTokens*topK (${totalPairs})`);
	}
	const buckets: number[][] = Array.from({ length: numExperts }, () => []);
	for (let i = 0; i < totalPairs; i++) {
		const e = routeIds[i]!;
		if (e >= numExperts) {
			throw new RangeError(`routeIds[${i}] (${e}) >= numExperts (${numExperts})`);
		}
		const tok = Math.floor(i / topK);
		const slot = i - tok * topK;
		buckets[e]!.push(((tok << 8) | slot) >>> 0);
	}
	let activeExperts = 0;
	let numTiles = 0;
	for (let e = 0; e < numExperts; e++) {
		const len = buckets[e]!.length;
		if (len > 0) {
			activeExperts++;
			numTiles += Math.ceil(len / PREFILL_TILE_M);
		}
	}
	const tileData = new Uint32Array(Math.max(1, numTiles) * PREFILL_EXPERT_TILE_U32S);
	let tIdx = 0;
	for (let e = 0; e < numExperts; e++) {
		const list = buckets[e]!;
		for (let off = 0; off < list.length; off += PREFILL_TILE_M) {
			const cnt = Math.min(PREFILL_TILE_M, list.length - off);
			const base = tIdx * PREFILL_EXPERT_TILE_U32S;
			tileData[base] = e;
			tileData[base + 1] = cnt;
			tileData[base + 2] = 0;
			tileData[base + 3] = 0;
			const first = list[off]!;
			for (let m = 0; m < PREFILL_TILE_M; m++) {
				tileData[base + 4 + m] = m < cnt ? list[off + m]! : first;
			}
			tIdx++;
		}
	}
	return { numTokens, topK, numExperts, activeExperts, numTiles, tileData };
}

export function prefillGateUpWorkgroupsX(inter: number): number {
	boundedInt("inter", inter, 1, 65535 * PREFILL_BN_GATEUP);
	const wgX = Math.ceil(inter / PREFILL_BN_GATEUP);
	if (wgX > 65535) throw new RangeError(`prefillGateUpWorkgroupsX (${wgX}) exceeds 65535`);
	return wgX;
}

export function prefillDownWorkgroupsX(hidden: number): number {
	boundedInt("hidden", hidden, 1, 65535 * PREFILL_BN_DOWN);
	const wgX = Math.ceil(hidden / PREFILL_BN_DOWN);
	if (wgX > 65535) throw new RangeError(`prefillDownWorkgroupsX (${wgX}) exceeds 65535`);
	return wgX;
}

/** Uniform buffer (32 bytes) for `BUILD_PREFILL_TILES_WGSL`. */
export function prefillPlanUniform(
	numTokens: number,
	topK: number,
	numExperts: number,
	gateUpWgX: number,
	downWgX: number,
): ArrayBuffer {
	validatePrefillRoutes(numTokens, topK, numExperts);
	boundedInt("gateUpWgX", gateUpWgX, 1, 65535);
	boundedInt("downWgX", downWgX, 1, 65535);
	const ab = new ArrayBuffer(32);
	new Uint32Array(ab).set([numTokens, topK, numExperts, gateUpWgX, downWgX, 0, 0, 0]);
	return ab;
}

/**
 * Uniform buffer (32 bytes) for `prefillGateUpWGSL` and `prefillDownWGSL`.
 * For `prefillGateUpWGSL`, `rows` is `inter` (number of `(gate, up)` pairs; raw w13 has `2 * inter` rows).
 * For `prefillDownWGSL`, `rows` is `hidden`.
 * Requires `cols` divisible by 64 for NVFP4 (4 scale bytes/u32) and by 128 for MXFP8 (4 scale bytes/u32).
 */
export function prefillMoeDims(
	format: FpFormat,
	rows: number,
	cols: number,
	topK: number,
	numTiles: number,
): ArrayBuffer {
	if (format !== "nvfp4" && format !== "mxfp8") throw new RangeError(`Unknown FP format: ${format}`);
	boundedInt("rows", rows, 1, 0xffffffff);
	boundedInt("cols", cols, 1, 0xffffffff);
	boundedInt("topK", topK, 1, 255);
	boundedInt("numTiles", numTiles, 0, 0xffffffff);
	if (cols % PREFILL_BK !== 0) {
		throw new RangeError(`${format} prefill MoE requires cols (${cols}) divisible by ${PREFILL_BK}`);
	}
	const scaleBytes = format === "nvfp4" ? cols / NVFP4_GROUP : cols / MXFP8_GROUP;
	if (scaleBytes % 4 !== 0) {
		throw new RangeError(`${format} prefill MoE requires scaleBytes (${scaleBytes}) divisible by 4`);
	}
	// NVFP4: W is array<vec2<u32>> (8 bytes = 16 nibbles = 1 kTile -> wStride = cols / 16)
	// MXFP8: W is array<vec4<u32>> (16 bytes = 16 fp8 = 1 kTile -> wStride = cols / 16)
	const wStride = cols / PREFILL_BK;
	const scaleWords = scaleBytes / 4;
	const kTiles = cols / PREFILL_BK;
	const ab = new ArrayBuffer(32);
	new Uint32Array(ab).set([rows, wStride, scaleWords, topK, cols / 4, kTiles, numTiles, 0]);
	return ab;
}

// ------------------------------------------------------------------ 1. GPU TILE_M=16 Planner

/**
 * Single-workgroup GPU-resident expert tile-bucket planner (`TILE_M = 16`, up to 128 experts;
 * shared-memory fast path up to 2048 pairs = T=256 x topK=8, global fallback for larger T).
 * Produces `PrefillExpertTile[]` bit-identical to `buildPrefillMoePlan()` and populates
 * indirect dispatch arguments for `prefillGateUp` and `prefillDown`.
 * Storage buffers: 4.
 */
export const BUILD_PREFILL_TILES_WGSL = /* wgsl */ `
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
struct PrefillExpertTile {
	expert: u32,
	count: u32,
	_pad0: u32,
	_pad1: u32,
	p0: vec4<u32>,
	p1: vec4<u32>,
	p2: vec4<u32>,
	p3: vec4<u32>,
}

@group(0) @binding(0) var<uniform> d: PlanUniform;
@group(0) @binding(1) var<storage, read> RouteIds: array<u32>;
@group(0) @binding(2) var<storage, read_write> Tiles: array<PrefillExpertTile>;
@group(0) @binding(3) var<storage, read_write> IndirectGateUp: array<u32>;
@group(0) @binding(4) var<storage, read_write> IndirectDown: array<u32>;

var<workgroup> shIds: array<u32, 2048>;
var<workgroup> shScan: array<u32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(local_invocation_index) e: u32) {
	let totalPairs = d.numTokens * d.topK;
	let useShared = totalPairs <= 2048u;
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
	let nTiles = (cnt + 15u) >> 4u;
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
	var buf: array<u32, 16>;

	for (var i = 0u; i < totalPairs; i++) {
		var rid: u32;
		if (useShared) { rid = shIds[i]; } else { rid = RouteIds[i]; }
		if (rid == e) {
			let tok = i / d.topK;
			let slot = i - tok * d.topK;
			let packed = (tok << 8u) | slot;
			buf[cur] = packed;
			cur += 1u;
			if (cur == 16u) {
				Tiles[tileBase + tOff] = PrefillExpertTile(
					e, 16u, 0u, 0u,
					vec4<u32>(buf[0], buf[1], buf[2], buf[3]),
					vec4<u32>(buf[4], buf[5], buf[6], buf[7]),
					vec4<u32>(buf[8], buf[9], buf[10], buf[11]),
					vec4<u32>(buf[12], buf[13], buf[14], buf[15]),
				);
				tOff += 1u;
				cur = 0u;
			}
		}
	}
	if (cur > 0u) {
		let fill = buf[0];
		for (var m = cur; m < 16u; m++) {
			buf[m] = fill;
		}
		Tiles[tileBase + tOff] = PrefillExpertTile(
			e, cur, 0u, 0u,
			vec4<u32>(buf[0], buf[1], buf[2], buf[3]),
			vec4<u32>(buf[4], buf[5], buf[6], buf[7]),
			vec4<u32>(buf[8], buf[9], buf[10], buf[11]),
			vec4<u32>(buf[12], buf[13], buf[14], buf[15]),
		);
	}
}`;

// ------------------------------------------------------------------ 2. Shared 2D Tiled Decode Helpers

const COMMON_PREFILL_FP_WGSL = /* wgsl */ `
struct PrefillDims {
	rows: u32,
	wStride: u32,
	scaleWords: u32,
	topK: u32,
	xRowVec4: u32,
	kTiles: u32,
	numTiles: u32,
	_p0: u32,
}
struct PrefillExpertTile {
	expert: u32,
	count: u32,
	_pad0: u32,
	_pad1: u32,
	p0: vec4<u32>,
	p1: vec4<u32>,
	p2: vec4<u32>,
	p3: vec4<u32>,
}

fn decode_f8e4m3(b: u32) -> f32 {
	let v = b & 0x7fu;
	return unpack2x16float(
		(v << 7u) |
		(((v + 1u) >> 7u) << 14u) |
		((b & 0x80u) << 8u)
	).x * 256.0;
}

fn decode_f8e4m3x4(w: u32) -> vec4<f32> {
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

fn decode_ue8m0(b: u32) -> f32 {
	let bits = select(b << 23u, 0x00400000u, b == 0u);
	return bitcast<f32>(select(bits, 0x7fc00000u, b == 0xffu));
}

fn fp4_pair(t: u32) -> vec2<f32> {
	return unpack2x16float(((t & 0x00070007u) << 9u) | ((t & 0x00080008u) << 12u));
}

fn sigmoid_safe(x: f32) -> f32 {
	let s = 1.0 / (1.0 + exp(-abs(x)));
	return select(1.0 - s, s, x >= 0.0);
}
`;

const softcapExpr = (x: string, c: number) =>
	c > 0 ? `(${c.toFixed(6)} * tanh(clamp(${x} / ${c.toFixed(6)}, -20.0, 20.0)))` : x;

function emitLoadSmW(isNV: boolean, useF16: boolean): string {
	const str = useF16 ? 17 : 9;
	const store = (expr: string) =>
		useF16 ? `vec4<f16>(clamp(${expr}, vec4<f32>(-65504.0), vec4<f32>(65504.0)))` : expr;

	if (!useF16) {
		// BK=32, WG=128 (2 threads/row: wr = tid >> 1, wh = tid & 1 -> 1 kTile of 16 weights per thread)
		if (isNV) {
			return /* wgsl */ `		let dw = wr * ${str}u + (wh << 2u);
		if (rowValid) {
			let kti = kt + wh;
			let w = W[wRowBase + kti];
			let s = decode_f8e4m3((S[sRowBase + (kti >> 2u)] >> ((kti & 3u) * 8u)) & 0xffu) * 16384.0;
			{ let p0 = fp4_pair(w.x); let p1 = fp4_pair(w.x >> 4u); let p2 = fp4_pair(w.x >> 8u); let p3 = fp4_pair(w.x >> 12u); smW[dw + 0u] = vec4<f32>(p0.x, p1.x, p2.x, p3.x) * s; smW[dw + 1u] = vec4<f32>(p0.y, p1.y, p2.y, p3.y) * s; }
			{ let p0 = fp4_pair(w.y); let p1 = fp4_pair(w.y >> 4u); let p2 = fp4_pair(w.y >> 8u); let p3 = fp4_pair(w.y >> 12u); smW[dw + 2u] = vec4<f32>(p0.x, p1.x, p2.x, p3.x) * s; smW[dw + 3u] = vec4<f32>(p0.y, p1.y, p2.y, p3.y) * s; }
		} else {
			smW[dw + 0u] = vec4<f32>(0.0); smW[dw + 1u] = vec4<f32>(0.0);
			smW[dw + 2u] = vec4<f32>(0.0); smW[dw + 3u] = vec4<f32>(0.0);
		}`;
		}
		return /* wgsl */ `		let dw = wr * ${str}u + (wh << 2u);
		if (rowValid) {
			let grp = kt >> 1u;
			let sc = decode_ue8m0((S[sRowBase + (grp >> 2u)] >> ((grp & 3u) * 8u)) & 0xffu);
			let w = W[wRowBase + kt + wh];
			smW[dw + 0u] = decode_f8e4m3x4(w.x) * sc; smW[dw + 1u] = decode_f8e4m3x4(w.y) * sc;
			smW[dw + 2u] = decode_f8e4m3x4(w.z) * sc; smW[dw + 3u] = decode_f8e4m3x4(w.w) * sc;
		} else {
			smW[dw + 0u] = vec4<f32>(0.0); smW[dw + 1u] = vec4<f32>(0.0);
			smW[dw + 2u] = vec4<f32>(0.0); smW[dw + 3u] = vec4<f32>(0.0);
		}`;
	}

	// BK=64, WG=128 (2 threads/row: each thread decodes 2 kTiles = 32 weights into vec4<f16> smW)
	if (isNV) {
		return /* wgsl */ `		let dw = wr * ${str}u + (wh << 3u);
		if (rowValid) {
			let sWord = S[sRowBase + (kt >> 2u)] >> (wh * 16u);
			let s0 = decode_f8e4m3(sWord & 0xffu) * gscale16k;
			let s1 = decode_f8e4m3((sWord >> 8u) & 0xffu) * gscale16k;
			let w0 = W[wRowBase + kt + (wh << 1u)];
			let w1 = W[wRowBase + kt + (wh << 1u) + 1u];
			{ let p0 = fp4_pair(w0.x); let p1 = fp4_pair(w0.x >> 4u); let p2 = fp4_pair(w0.x >> 8u); let p3 = fp4_pair(w0.x >> 12u); smW[dw + 0u] = ${store("vec4<f32>(p0.x, p1.x, p2.x, p3.x) * s0")}; smW[dw + 1u] = ${store("vec4<f32>(p0.y, p1.y, p2.y, p3.y) * s0")}; }
			{ let p0 = fp4_pair(w0.y); let p1 = fp4_pair(w0.y >> 4u); let p2 = fp4_pair(w0.y >> 8u); let p3 = fp4_pair(w0.y >> 12u); smW[dw + 2u] = ${store("vec4<f32>(p0.x, p1.x, p2.x, p3.x) * s0")}; smW[dw + 3u] = ${store("vec4<f32>(p0.y, p1.y, p2.y, p3.y) * s0")}; }
			{ let p0 = fp4_pair(w1.x); let p1 = fp4_pair(w1.x >> 4u); let p2 = fp4_pair(w1.x >> 8u); let p3 = fp4_pair(w1.x >> 12u); smW[dw + 4u] = ${store("vec4<f32>(p0.x, p1.x, p2.x, p3.x) * s1")}; smW[dw + 5u] = ${store("vec4<f32>(p0.y, p1.y, p2.y, p3.y) * s1")}; }
			{ let p0 = fp4_pair(w1.y); let p1 = fp4_pair(w1.y >> 4u); let p2 = fp4_pair(w1.y >> 8u); let p3 = fp4_pair(w1.y >> 12u); smW[dw + 6u] = ${store("vec4<f32>(p0.x, p1.x, p2.x, p3.x) * s1")}; smW[dw + 7u] = ${store("vec4<f32>(p0.y, p1.y, p2.y, p3.y) * s1")}; }
		} else {
			for (var j = 0u; j < 8u; j++) { smW[dw + j] = vec4<f16>(0.0); }
		}`;
	}
	return /* wgsl */ `		let dw = wr * ${str}u + (wh << 3u);
		if (rowValid) {
			let grp = (kt >> 1u) + wh;
			let sc = decode_ue8m0((S[sRowBase + (grp >> 2u)] >> ((grp & 3u) * 8u)) & 0xffu);
			let w0 = W[wRowBase + kt + (wh << 1u)];
			let w1 = W[wRowBase + kt + (wh << 1u) + 1u];
			smW[dw + 0u] = ${store("decode_f8e4m3x4(w0.x) * sc")}; smW[dw + 1u] = ${store("decode_f8e4m3x4(w0.y) * sc")};
			smW[dw + 2u] = ${store("decode_f8e4m3x4(w0.z) * sc")}; smW[dw + 3u] = ${store("decode_f8e4m3x4(w0.w) * sc")};
			smW[dw + 4u] = ${store("decode_f8e4m3x4(w1.x) * sc")}; smW[dw + 5u] = ${store("decode_f8e4m3x4(w1.y) * sc")};
			smW[dw + 6u] = ${store("decode_f8e4m3x4(w1.z) * sc")}; smW[dw + 7u] = ${store("decode_f8e4m3x4(w1.w) * sc")};
		} else {
			for (var j = 0u; j < 8u; j++) { smW[dw + j] = vec4<f16>(0.0); }
		}`;
}

function emitLoadSmX(useF16: boolean): string {
	if (!useF16) {
		return /* wgsl */ `		{
			var xv = vec4<f32>(0.0);
			if (xValid) { xv = X[xRow + (kt << 2u) + xk4]; }
			smX[xm * 9u + xk4] = xv;
		}`;
	}
	return /* wgsl */ `		{
			var xv0 = vec4<f32>(0.0);
			var xv1 = vec4<f32>(0.0);
			if (xValid) {
				let xb = xRow + (kt << 2u) + xk4;
				xv0 = X[xb];
				xv1 = X[xb + 8u];
			}
			smX[xm * 17u + xk4] = vec4<f16>(clamp(xv0, vec4<f32>(-65504.0), vec4<f32>(65504.0)));
			smX[xm * 17u + xk4 + 8u] = vec4<f16>(clamp(xv1, vec4<f32>(-65504.0), vec4<f32>(65504.0)));
		}`;
}

function emitDot4x2(useF16: boolean): string {
	const k4Count = useF16 ? 16 : 8;
	const str = useF16 ? 17 : 9;
	const load = (value: string) => useF16 ? `vec4<f32>(${value})` : value;
	return /* wgsl */ `		if (xOff < cnt) {
			for (var k4 = 0u; k4 < ${k4Count}u; k4++) {
				let w0 = ${load(`smW[(wOff + 0u) * ${str}u + k4]`)};
				let w1 = ${load(`smW[(wOff + 1u) * ${str}u + k4]`)};
				let w2 = ${load(`smW[(wOff + 2u) * ${str}u + k4]`)};
				let w3 = ${load(`smW[(wOff + 3u) * ${str}u + k4]`)};
				let x0 = ${load(`smX[(xOff + 0u) * ${str}u + k4]`)};
				let x1 = ${load(`smX[(xOff + 1u) * ${str}u + k4]`)};
				a0 += vec4<f32>(dot(w0, x0), dot(w1, x0), dot(w2, x0), dot(w3, x0));
				a1 += vec4<f32>(dot(w0, x1), dot(w1, x1), dot(w2, x1), dot(w3, x1));
			}
		}`;
}

// ------------------------------------------------------------------ 3. 2D Tiled Prefill Gate/Up + SiTU

/**
 * Generates 2D 4x2 vectorized row-major SRAM NVFP4 or MXFP8 alternating-w13 + exact SiTU gate/up prefill shader (`TILE_M = 16`).
 * 128 threads (`@workgroup_size(16, 8, 1)`), 11.4 KiB FP32 (`BK=32`, default) or 10.8 KiB FP16 (`BK=64`, `opts.useF16`),
 * 8 FP32 accumulator registers, zero epilogue barrier, zero subgroup requirement.
 * Storage buffers: 6 (NVFP4) or 5 (MXFP8).
 * Dispatched `(ceil(inter / 32), numTiles, 1)` or via `dispatchWorkgroupsIndirect`.
 */
export function prefillGateUpWGSL(format: FpFormat, opts: PrefillMoeOptions = {}): string {
	const isNV = format === "nvfp4";
	const useF16 = Boolean(opts.useF16);
	const wType = isNV ? "vec2<u32>" : "vec4<u32>";
	const smType = useF16 ? "vec4<f16>" : "vec4<f32>";
	const str = useF16 ? 17 : 9;
	const ktStep = useF16 ? 4 : 2;
	const foldGscale = isNV && useF16;
	const gCap = opts.gateCap ?? 4.0;
	const uCap = opts.upCap ?? 25.0;
	const gScaleApply = isNV && !foldGscale ? " * gscale" : "";
	const emitStoreJ = (j: number) => `	if (xOff + ${j}u < cnt) {
		let pair = shPair[xOff + ${j}u];
		let s = a${j}${gScaleApply};
		if (outCol0 < d.rows) {
			Act[pair * d.rows + outCol0] = ${softcapExpr("s.x", gCap)} * sigmoid_safe(s.x) * ${softcapExpr("s.y", uCap)};
		}
		if (outCol1 < d.rows) {
			Act[pair * d.rows + outCol1] = ${softcapExpr("s.z", gCap)} * sigmoid_safe(s.z) * ${softcapExpr("s.w", uCap)};
		}
	}`;

	return /* wgsl */ `${useF16 ? "enable f16;\n" : ""}${COMMON_PREFILL_FP_WGSL}
@group(0) @binding(0) var<storage, read> W: array<${wType}>;
@group(0) @binding(1) var<storage, read> S: array<u32>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Act: array<f32>;
@group(0) @binding(4) var<uniform> d: PrefillDims;
@group(0) @binding(5) var<storage, read> Tiles: array<PrefillExpertTile>;
${isNV ? "@group(0) @binding(6) var<storage, read> expertScales: array<f32>;" : ""}

var<workgroup> smW: array<${smType}, ${64 * str}>;
var<workgroup> smX: array<${smType}, ${16 * str}>;
var<workgroup> shRow: array<u32, 16>;
var<workgroup> shPair: array<u32, 16>;

@compute @workgroup_size(16, 8, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	if (wg.y >= d.numTiles) { return; }
	let tx = lid.x;
	let ty = lid.y;
	let tid = ty * 16u + tx;
	let tile = Tiles[wg.y];
	let expert = tile.expert;
	let cnt = tile.count;
	if (cnt == 0u) { return; }
	${isNV ? `let gscale = expertScales[expert];${foldGscale ? "\n\tlet gscale16k = 16384.0 * gscale;" : ""}` : ""}
	if (tid < 16u) {
		var p = 0u;
		if (tid < 4u) { p = tile.p0[tid]; }
		else if (tid < 8u) { p = tile.p1[tid - 4u]; }
		else if (tid < 12u) { p = tile.p2[tid - 8u]; }
		else { p = tile.p3[tid - 12u]; }
		let tok = p >> 8u;
		shRow[tid] = tok * d.xRowVec4;
		shPair[tid] = tok * d.topK + (p & 0xffu);
	}
	workgroupBarrier();

	let rawRows = d.rows << 1u;
	let rawRowBlock = wg.x * 64u;
	let wr = tid >> 1u;
	let wh = tid & 1u;
	let rawRow = rawRowBlock + wr;
	let rowValid = rawRow < rawRows;
	let gRow = select(0u, expert * rawRows + rawRow, rowValid);
	let wRowBase = gRow * d.wStride;
	let sRowBase = gRow * d.scaleWords;

	let xm = tid >> 3u;
	let xk4 = tid & 7u;
	let xValid = xm < cnt;
	let xRow = select(0u, shRow[xm], xValid);
	let wOff = tx << 2u;
	let xOff = ty << 1u;

	var a0 = vec4<f32>(0.0);
	var a1 = vec4<f32>(0.0);

	for (var kt = 0u; kt < d.kTiles; kt += ${ktStep}u) {
${emitLoadSmX(useF16)}
${emitLoadSmW(isNV, useF16)}
		workgroupBarrier();
${emitDot4x2(useF16)}
		workgroupBarrier();
	}

	let outCol0 = wg.x * 32u + (tx << 1u);
	let outCol1 = outCol0 + 1u;
${[0, 1].map(emitStoreJ).join("\n")}
}`;
}

// ------------------------------------------------------------------ 4. 2D Tiled Prefill Down-Projection

/**
 * Generates 2D 4x2 vectorized row-major SRAM NVFP4 or MXFP8 w2 down-projection prefill shader (`TILE_M = 16`).
 * 128 threads (`@workgroup_size(16, 8, 1)`), 11.4 KiB FP32 (`BK=32`, default) or 10.8 KiB FP16 (`BK=64`, `opts.useF16`),
 * 8 FP32 accumulator registers, zero subgroup requirement.
 * Multiplies each output by `RouteWeights[pair]` (and `expertScales[expert]` for NVFP4).
 * Storage buffers: 7 (NVFP4) or 6 (MXFP8).
 * Dispatched `(ceil(hidden / 64), numTiles, 1)` or via `dispatchWorkgroupsIndirect`.
 */
export function prefillDownWGSL(format: FpFormat, opts: Pick<PrefillMoeOptions, "useF16"> = {}): string {
	const isNV = format === "nvfp4";
	const useF16 = Boolean(opts.useF16);
	const wType = isNV ? "vec2<u32>" : "vec4<u32>";
	const smType = useF16 ? "vec4<f16>" : "vec4<f32>";
	const str = useF16 ? 17 : 9;
	const ktStep = useF16 ? 4 : 2;
	const foldGscale = isNV && useF16;
	const gScaleApply = isNV && !foldGscale ? " * gscale" : "";
	const emitStoreJ = (j: number) => `	if (xOff + ${j}u < cnt) {
		let dst = shPair[xOff + ${j}u] * d.rows + outBase;
		let s = a${j} * shWt[xOff + ${j}u];
		if (outBase + 0u < d.rows) { PairOut[dst + 0u] = s.x; }
		if (outBase + 1u < d.rows) { PairOut[dst + 1u] = s.y; }
		if (outBase + 2u < d.rows) { PairOut[dst + 2u] = s.z; }
		if (outBase + 3u < d.rows) { PairOut[dst + 3u] = s.w; }
	}`;

	return /* wgsl */ `${useF16 ? "enable f16;\n" : ""}${COMMON_PREFILL_FP_WGSL}
@group(0) @binding(0) var<storage, read> W: array<${wType}>;
@group(0) @binding(1) var<storage, read> S: array<u32>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> PairOut: array<f32>;
@group(0) @binding(4) var<uniform> d: PrefillDims;
@group(0) @binding(5) var<storage, read> Tiles: array<PrefillExpertTile>;
@group(0) @binding(6) var<storage, read> RouteWeights: array<f32>;
${isNV ? "@group(0) @binding(7) var<storage, read> expertScales: array<f32>;" : ""}

var<workgroup> smW: array<${smType}, ${64 * str}>;
var<workgroup> smX: array<${smType}, ${16 * str}>;
var<workgroup> shRow: array<u32, 16>;
var<workgroup> shPair: array<u32, 16>;
var<workgroup> shWt: array<f32, 16>;

@compute @workgroup_size(16, 8, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	if (wg.y >= d.numTiles) { return; }
	let tx = lid.x;
	let ty = lid.y;
	let tid = ty * 16u + tx;
	let tile = Tiles[wg.y];
	let expert = tile.expert;
	let cnt = tile.count;
	if (cnt == 0u) { return; }
	${isNV ? `let gscale = expertScales[expert];${foldGscale ? "\n\tlet gscale16k = 16384.0 * gscale;" : ""}` : ""}
	if (tid < 16u) {
		var p = 0u;
		if (tid < 4u) { p = tile.p0[tid]; }
		else if (tid < 8u) { p = tile.p1[tid - 4u]; }
		else if (tid < 12u) { p = tile.p2[tid - 8u]; }
		else { p = tile.p3[tid - 12u]; }
		let pair = (p >> 8u) * d.topK + (p & 0xffu);
		shPair[tid] = pair;
		shRow[tid] = pair * d.xRowVec4;
		if (tid < cnt) { shWt[tid] = RouteWeights[pair]${gScaleApply}; } else { shWt[tid] = 0.0; }
	}
	workgroupBarrier();

	let rawRowBlock = wg.x * 64u;
	let wr = tid >> 1u;
	let wh = tid & 1u;
	let rawRow = rawRowBlock + wr;
	let rowValid = rawRow < d.rows;
	let gRow = select(0u, expert * d.rows + rawRow, rowValid);
	let wRowBase = gRow * d.wStride;
	let sRowBase = gRow * d.scaleWords;

	let xm = tid >> 3u;
	let xk4 = tid & 7u;
	let xValid = xm < cnt;
	let xRow = select(0u, shRow[xm], xValid);
	let wOff = tx << 2u;
	let xOff = ty << 1u;

	var a0 = vec4<f32>(0.0);
	var a1 = vec4<f32>(0.0);

	for (var kt = 0u; kt < d.kTiles; kt += ${ktStep}u) {
${emitLoadSmX(useF16)}
${emitLoadSmW(isNV, useF16)}
		workgroupBarrier();
${emitDot4x2(useF16)}
		workgroupBarrier();
	}

	let outBase = rawRowBlock + (tx << 2u);
${[0, 1].map(emitStoreJ).join("\n")}
}`;
}

// ------------------------------------------------------------------ 5. Pipeline Bundle & Reference

export type PrefillMoePipelines = GroupedMoePipelines;

export function createPrefillMoePipelines(
	device: GPUDevice,
	opts: PrefillMoeOptions = {},
): PrefillMoePipelines {
	const useF16 = Boolean(opts.useF16 && device.features.has("shader-f16"));
	const effOpts: PrefillMoeOptions = { ...opts, useF16 };
	const sfx = useF16 ? "_f16" : "";
	const make = (code: string, label: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
		});
	return {
		buildTiles: make(BUILD_PREFILL_TILES_WGSL, "prefill_moe_build_tiles_m16"),
		nvfp4GateUp: make(prefillGateUpWGSL("nvfp4", effOpts), `prefill_moe_nvfp4_gate_up_m16${sfx}`),
		nvfp4Down: make(prefillDownWGSL("nvfp4", effOpts), `prefill_moe_nvfp4_down_m16${sfx}`),
		mxfp8GateUp: make(prefillGateUpWGSL("mxfp8", effOpts), `prefill_moe_mxfp8_gate_up_m16${sfx}`),
		mxfp8Down: make(prefillDownWGSL("mxfp8", effOpts), `prefill_moe_mxfp8_down_m16${sfx}`),
		reduceTokens: make(REDUCE_TOKENS_WGSL, "prefill_moe_reduce_tokens"),
	};
}

/** Exact CPU reference delegated directly to landed `referenceGroupedMoe`. */
export const referencePrefillMoe = referenceGroupedMoe;
