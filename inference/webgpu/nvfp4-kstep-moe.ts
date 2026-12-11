// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Zero-Barrier 8-Lane TILE_M=8 Speculative-Decode Native NVFP4 & MXFP8 Grouped MoE Kernels (K = 1..8)
// for Inkling 2 Mini on published 2304 / 1152 geometry (44 NVFP4 + 4 MXFP8 visits).
//
// Architectural upgrades over landed 32-lane TILE_M=4 `nvfp4-grouped-moe.ts`:
//   - 8 K-lanes x 8-byte `vec2<u32>` (NVFP4, 64B coalesced) or 16-byte `vec4<u32>` (MXFP8, 128B
//     coalesced) = 16 weights/lane with 100.0% lane utilization on BOTH `gate_up` (144/8 = 18 exact
//     iters) AND `down` (72/8 = 9 exact iters, vs 75% in 32-lane TILE_M=4) at Inkling 2304 / 1152.
//   - TILE_M = 8 guarantees ZERO tile splits for all K = 1..8 speculative steps (up to 2x fewer
//     expert weight reads than TILE_M = 4 when >= 5 draft tokens hit the same hot expert).
//   - Zero workgroup shared memory and ZERO workgroup barriers on the subgroup path (`subgroupShuffleXor`
//     over 8 lanes, `R = 2` raw rows per 8-lane group = 1 `(gate, up)` pair or 2 `down` rows,
//     16 pairs/WG in `gate_up`, 32 rows/WG in `down`).
//   - Specialized branch-free loops for `cnt = 1..8` declaring only `2 * cnt` FP32 accumulators
//     (`2/4/6/8` accs for `cnt = 1..4`, max `16` at `cnt = 8`), single `unpack2x16float` f16bits
//     NVFP4 scale/nibble decode (`2^22` folded into `gscale`) and MXFP8 `* 256.0` hoisted out of
//     the K loop.
//   - Portable workgroup-reduction fallback (`useSubgroups = false`) & drop-in `GroupedMoePipelines`
//     interface reusing landed `REDUCE_TOKENS_WGSL` and `referenceGroupedMoe`.

import { MXFP8_GROUP, NVFP4_GROUP } from "./fp-formats.ts";
import {
	GROUPED_PLANNER_MAX_EXPERTS,
	REDUCE_TOKENS_WGSL,
	referenceGroupedMoe,
	type GroupedMoePipelines,
} from "./nvfp4-grouped-moe.ts";
import type { FpFormat, FpGateUpOptions } from "./nvfp4-kernels.ts";

export const KSTEP_TILE_M = 8;
export const KSTEP_LANES = 8;
export const KSTEP_ROW_GROUPS = 16; // @workgroup_size(8, 16, 1) = 128 threads = 4 subgroups
export const KSTEP_BN_GATEUP = 16; // 16 (gate, up) pairs/WG (R=2 raw rows per 8-lane group)
export const KSTEP_BN_DOWN = 32; // 32 hidden rows/WG (R=2 raw rows per 8-lane group)
export const KSTEP_EXPERT_TILE_BYTES = 48; // 12 u32s (16-byte aligned)
export const KSTEP_EXPERT_TILE_U32S = 12;
export const KSTEP_PLANNER_MAX_EXPERTS = GROUPED_PLANNER_MAX_EXPERTS; // 128

export interface KStepMoeTilePlan {
	numTokens: number;
	topK: number;
	numExperts: number;
	activeExperts: number;
	numTiles: number;
	/** Packed 48-byte KStepExpertTile descriptors ready for GPU upload. */
	tileData: Uint32Array;
}

export interface KStepMoePipelineOptions extends FpGateUpOptions {
	/** Force portable workgroup reduction even when WebGPU subgroups are available (for parity tests). */
	forceWorkgroupFallback?: boolean;
}

function boundedInt(name: string, val: number, min: number, max: number): void {
	if (!Number.isSafeInteger(val) || val < min || val > max) {
		throw new RangeError(`${name} (${val}) must be an integer in [${min}, ${max}]`);
	}
}

function validateKStepRoutes(numTokens: number, topK: number, numExperts: number): void {
	boundedInt("numTokens", numTokens, 1, 0xffffff);
	boundedInt("topK", topK, 1, 255);
	boundedInt("numExperts", numExperts, 1, KSTEP_PLANNER_MAX_EXPERTS);
	if (numTokens * topK > 0x7fffffff) {
		throw new RangeError("numTokens * topK exceeds safe planner bounds");
	}
}

/** Exact worst-case number of TILE_M=8 expert tiles for given (numTokens, topK, numExperts). */
export function maxKStepTiles(numTokens: number, topK: number, numExperts: number): number {
	validateKStepRoutes(numTokens, topK, numExperts);
	const pairs = numTokens * topK;
	return Math.max(1, Math.min(pairs, Math.min(pairs, numExperts) + Math.floor(pairs / KSTEP_TILE_M)));
}

/** CPU reference TILE_M=8 expert tile-bucket plan, bit-identical to `BUILD_KSTEP_TILES_WGSL`. */
export function buildKStepMoePlan(
	routeIds: Uint32Array,
	numTokens: number,
	topK: number,
	numExperts: number,
): KStepMoeTilePlan {
	validateKStepRoutes(numTokens, topK, numExperts);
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
			numTiles += Math.ceil(len / KSTEP_TILE_M);
		}
	}
	const tileData = new Uint32Array(Math.max(1, numTiles) * KSTEP_EXPERT_TILE_U32S);
	let tIdx = 0;
	for (let e = 0; e < numExperts; e++) {
		const list = buckets[e]!;
		for (let off = 0; off < list.length; off += KSTEP_TILE_M) {
			const cnt = Math.min(KSTEP_TILE_M, list.length - off);
			const base = tIdx * KSTEP_EXPERT_TILE_U32S;
			tileData[base] = e;
			tileData[base + 1] = cnt;
			tileData[base + 2] = 0;
			tileData[base + 3] = 0;
			const first = list[off]!;
			for (let m = 0; m < KSTEP_TILE_M; m++) {
				tileData[base + 4 + m] = m < cnt ? list[off + m]! : first;
			}
			tIdx++;
		}
	}
	return { numTokens, topK, numExperts, activeExperts, numTiles, tileData };
}

export function kstepGateUpWorkgroupsX(inter: number): number {
	boundedInt("inter", inter, 1, 65535 * KSTEP_BN_GATEUP);
	const wgX = Math.ceil(inter / KSTEP_BN_GATEUP);
	if (wgX > 65535) throw new RangeError(`kstepGateUpWorkgroupsX (${wgX}) exceeds 65535`);
	return wgX;
}

export function kstepDownWorkgroupsX(hidden: number): number {
	boundedInt("hidden", hidden, 1, 65535 * KSTEP_BN_DOWN);
	const wgX = Math.ceil(hidden / KSTEP_BN_DOWN);
	if (wgX > 65535) throw new RangeError(`kstepDownWorkgroupsX (${wgX}) exceeds 65535`);
	return wgX;
}

/** Uniform buffer (32 bytes) for `BUILD_KSTEP_TILES_WGSL`. */
export function kstepPlanUniform(
	numTokens: number,
	topK: number,
	numExperts: number,
	gateUpWgX: number,
	downWgX: number,
): ArrayBuffer {
	validateKStepRoutes(numTokens, topK, numExperts);
	boundedInt("gateUpWgX", gateUpWgX, 1, 65535);
	boundedInt("downWgX", downWgX, 1, 65535);
	const ab = new ArrayBuffer(32);
	new Uint32Array(ab).set([numTokens, topK, numExperts, gateUpWgX, downWgX, 0, 0, 0]);
	return ab;
}

/**
 * Uniform buffer (32 bytes) for `kstepGateUpWGSL` and `kstepDownWGSL`.
 * Matches `groupedMoeDims`: `wStride = rowBytes / 16` (`wStride2 = wStride * 2` vec2<u32> words/row).
 * Requires `cols` divisible by 64 for NVFP4 (4 scale bytes/u32) and by 128 for MXFP8 (4 scale bytes/u32).
 */
export function kstepMoeDims(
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
	const rowBytes = format === "nvfp4" ? cols / 2 : cols;
	const scaleBytes = format === "nvfp4" ? cols / NVFP4_GROUP : cols / MXFP8_GROUP;
	if (rowBytes % 16 !== 0) {
		throw new RangeError(`${format} kstep MoE requires rowBytes (${rowBytes}) divisible by 16`);
	}
	if (scaleBytes % 4 !== 0) {
		throw new RangeError(`${format} kstep MoE requires scaleBytes (${scaleBytes}) divisible by 4`);
	}
	const ab = new ArrayBuffer(32);
	new Uint32Array(ab).set([rows, rowBytes / 16, scaleBytes / 4, topK, cols / 4, numTiles, 0, 0]);
	return ab;
}

// ------------------------------------------------------------------ 1. GPU TILE_M=8 Planner

/**
 * Single-workgroup GPU-resident expert tile-bucket planner (`TILE_M = 8`, up to 128 experts;
 * shared-memory fast path up to 1024 pairs = K=128 x topK=8, global fallback for larger batches).
 * Produces `KStepExpertTile[]` bit-identical to `buildKStepMoePlan()` and populates
 * indirect dispatch arguments for `kstepGateUp` and `kstepDown`.
 * Storage buffers: 4.
 */
export const BUILD_KSTEP_TILES_WGSL = /* wgsl */ `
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
	// Pack 4x u8 route IDs per u32 in shIds[1024] (unchanged 4,608 B smem <= 16 KiB, covers T <= 512 x topK=8).
	let useShared = totalPairs <= 4096u;
	let shWords = (totalPairs + 3u) >> 2u;

	if (useShared) {
		for (var wi = e; wi < shWords; wi += 128u) {
			let base = wi << 2u;
			var packed = 0u;
			if (base < totalPairs) { packed |= min(RouteIds[base], 255u); }
			if (base + 1u < totalPairs) { packed |= min(RouteIds[base + 1u], 255u) << 8u; }
			if (base + 2u < totalPairs) { packed |= min(RouteIds[base + 2u], 255u) << 16u; }
			if (base + 3u < totalPairs) { packed |= min(RouteIds[base + 3u], 255u) << 24u; }
			shIds[wi] = packed;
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
	let nTiles = (cnt + 7u) >> 3u;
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
	var buf: array<u32, 8>;

	for (var i = 0u; i < totalPairs; i++) {
		var rid: u32;
		if (useShared) { rid = (shIds[i >> 2u] >> ((i & 3u) << 3u)) & 0xffu; } else { rid = RouteIds[i]; }
		if (rid == e) {
			let tok = i / d.topK;
			let slot = i - tok * d.topK;
			buf[cur] = (tok << 8u) | slot;
			cur += 1u;
			if (cur == 8u) {
				Tiles[tileBase + tOff] = KStepExpertTile(
					e, 8u, 0u, 0u,
					vec4<u32>(buf[0], buf[1], buf[2], buf[3]),
					vec4<u32>(buf[4], buf[5], buf[6], buf[7]),
				);
				tOff += 1u;
				cur = 0u;
			}
		}
	}
	if (cur > 0u) {
		let fill = buf[0];
		for (var m = cur; m < 8u; m++) {
			buf[m] = fill;
		}
		Tiles[tileBase + tOff] = KStepExpertTile(
			e, cur, 0u, 0u,
			vec4<u32>(buf[0], buf[1], buf[2], buf[3]),
			vec4<u32>(buf[4], buf[5], buf[6], buf[7]),
		);
	}
}`;

// ------------------------------------------------------------------ 2. Zero-Barrier Hoisted 8-Lane Helpers

const COMMON_KSTEP_FP_WGSL = /* wgsl */ `
struct KStepDims {
	rows: u32,
	wStride: u32,
	scaleWords: u32,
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

fn decode_f8e4m3_1_raw(b: u32) -> f32 {
	// Single E4M3 byte -> f16 bits scaled by 2^-8 (subnormals included), via unpack2x16float.
	let v = b & 0x7fu;
	return unpack2x16float(
		(v << 7u) |
		(((v + 1u) >> 7u) << 14u) |
		((b & 0x80u) << 8u)
	).x;
}

fn decode_f8e4m3x4_raw(w: u32) -> vec4<f32> {
	// Four E4M3 bytes -> f16 bits scaled by 2^-8 (subnormals included); * 256.0 applied once after reduction.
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
	// Nibbles at bits 0-3 and 16-19 -> f16 bits scaled by 2^-14; folding 2^22 (4194304.0) into gscale restores magnitude.
	return unpack2x16float(((t & 0x00070007u) << 9u) | ((t & 0x00080008u) << 12u));
}

fn sigmoid_safe(x: f32) -> f32 {
	let s = 1.0 / (1.0 + exp(-abs(x)));
	return select(1.0 - s, s, x >= 0.0);
}
`;

const softcapExpr = (x: string, c: number) => {
	if (!Number.isFinite(c) || c < 0) throw new RangeError(`softcap (${c}) must be finite and >= 0`);
	return c > 0 ? `(${c.toFixed(6)} * tanh(clamp(${x} / ${c.toFixed(6)}, -20.0, 20.0)))` : x;
};

const P_EXPR = [
	"tile.p0.x",
	"tile.p0.y",
	"tile.p0.z",
	"tile.p0.w",
	"tile.p1.x",
	"tile.p1.y",
	"tile.p1.z",
	"tile.p1.w",
] as const;

const KSTEP_WG_THREADS = KSTEP_LANES * KSTEP_ROW_GROUPS; // 128

const KSTEP_WG_REDUCE8_WGSL = /* wgsl */ `fn wg_reduce8(acc: f32, redBase: u32, kLane: u32) -> f32 {
	shRed[redBase + kLane] = acc;
	workgroupBarrier();
	if (kLane < 4u) { shRed[redBase + kLane] += shRed[redBase + kLane + 4u]; }
	workgroupBarrier();
	if (kLane < 2u) { shRed[redBase + kLane] += shRed[redBase + kLane + 2u]; }
	workgroupBarrier();
	let out = shRed[redBase] + shRed[redBase + 1u];
	workgroupBarrier();
	return out;
}`;

/**
 * Eight column lanes are one octet of a subgroup, which matches local x only on a contiguous map.
 * Under WGSL §15.5, partial subgroups (num_subgroups != 128 / subgroup_size) or an unsafe subgroup
 * size uniformly fall back to local IDs and the shared-memory tree (`wg_reduce8`).
 */
function kstepMainOpen(useSubgroups: boolean): string {
	if (!useSubgroups) {
		return `@compute @workgroup_size(${KSTEP_LANES}, ${KSTEP_ROW_GROUPS}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let kLane = lid.x;
	let rowLocal = lid.y;`;
	}
	return `@compute @workgroup_size(${KSTEP_LANES}, ${KSTEP_ROW_GROUPS}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(subgroup_id) sgId: u32, @builtin(subgroup_invocation_id) sgLane: u32, @builtin(subgroup_size) sgSize: u32, @builtin(num_subgroups) sgCount: u32) {
	let fullSubgroups = sgSize >= ${KSTEP_LANES}u && (sgSize & ${KSTEP_LANES - 1}u) == 0u && (${KSTEP_WG_THREADS}u % sgSize) == 0u && sgCount == ${KSTEP_WG_THREADS}u / sgSize;
	let subgroupIndex = sgId * sgSize + sgLane;
	let kLane = select(lid.x, subgroupIndex % ${KSTEP_LANES}u, fullSubgroups);
	let rowLocal = select(lid.y, subgroupIndex / ${KSTEP_LANES}u, fullSubgroups);`;
}

function emitReduce8(accVar: string, outVar: string, useSubgroups: boolean): string {
	if (useSubgroups) {
		return `var ${outVar}: f32; if (fullSubgroups) { ${outVar} = ${accVar}; ${outVar} += subgroupShuffleXor(${outVar}, 4u); ${outVar} += subgroupShuffleXor(${outVar}, 2u); ${outVar} += subgroupShuffleXor(${outVar}, 1u); } else { ${outVar} = wg_reduce8(${accVar}, redBase, kLane); }`;
	}
	return `shRed[redBase + kLane] = ${accVar}; workgroupBarrier(); if (kLane < 4u) { shRed[redBase + kLane] += shRed[redBase + kLane + 4u]; } workgroupBarrier(); if (kLane < 2u) { shRed[redBase + kLane] += shRed[redBase + kLane + 2u]; } workgroupBarrier(); let ${outVar} = shRed[redBase] + shRed[redBase + 1u]; workgroupBarrier();`;
}

function emitHoisted8Branch(
	isNV: boolean,
	isGateUp: boolean,
	cnt: number,
	useSubgroups: boolean,
	gCap = 4.0,
	uCap = 25.0,
): string {
	const range = (n: number) => Array.from({ length: n }, (_, i) => i);
	// R = 2 raw rows per 8-lane group: [G, U] for gate_up (1 pair), [0, 1] for down (2 hidden rows).
	const streams = isGateUp ? ["G", "U"] : ["0", "1"];
	const accs = streams.flatMap((s) => range(cnt).map((m) => `var acc${s}_${m} = 0.0;`));
	const xOffDecls = range(cnt).map((m) =>
		isGateUp
			? `let xOff${m} = (${P_EXPR[m]} >> 8u) * d.xRowVec4;`
			: `let pair${m} = (${P_EXPR[m]} >> 8u) * d.topK + (${P_EXPR[m]} & 0xffu); let xOff${m} = pair${m} * d.xRowVec4;`,
	);
	const header = isNV
		? `let sw = idx >> 2u; let sh = (idx & 3u) * 8u; let xIdx = idx * 4u;`
		: `let blk = idx >> 1u; let sw = blk >> 2u; let sh = (blk & 3u) * 8u; let xIdx = idx * 4u;`;

	let loopBody: string;
	if (isNV) {
		// Load W + S for both rows once, then half-split X (2 vec4s/token live instead of 4) to prevent
		// register spilling at cnt=4..8, and factor `* sc` after the 16-element group dot (cnt FMAs vs 16 muls).
		const wLoads = streams
			.map(
				(s) =>
					`\t\t\tlet w${s} = W[row${s} * wStride2 + idx]; let sc${s} = decode_f8e4m3_1_raw((S[row${s} * d.scaleWords + sw] >> sh) & 0xffu);`,
			)
			.join("\n");
		const dDecls = `\t\t\t${streams.flatMap((s) => range(cnt).map((m) => `var d${s}_${m} = 0.0;`)).join(" ")}`;
		const xHalf = (off: number) =>
			range(cnt)
				.map((m) => `let x${m}_a = X[xOff${m} + xIdx + ${off}u]; let x${m}_b = X[xOff${m} + xIdx + ${off + 1}u];`)
				.join(" ");
		const partA = streams
			.map((s) => {
				const dots = range(cnt)
					.map((m) => `d${s}_${m} = dot(wa, x${m}_a) + dot(wb, x${m}_b);`)
					.join(" ");
				return `\t\t\t\t{ let p0 = fp4_pair(w${s}.x); let p1 = fp4_pair(w${s}.x >> 4u); let p2 = fp4_pair(w${s}.x >> 8u); let p3 = fp4_pair(w${s}.x >> 12u); let wa = vec4<f32>(p0.x, p1.x, p2.x, p3.x); let wb = vec4<f32>(p0.y, p1.y, p2.y, p3.y); ${dots} }`;
			})
			.join("\n");
		const partB = streams
			.map((s) => {
				const dots = range(cnt)
					.map((m) => `acc${s}_${m} = fma(sc${s}, d${s}_${m} + dot(wa, x${m}_a) + dot(wb, x${m}_b), acc${s}_${m});`)
					.join(" ");
				return `\t\t\t\t{ let p0 = fp4_pair(w${s}.y); let p1 = fp4_pair(w${s}.y >> 4u); let p2 = fp4_pair(w${s}.y >> 8u); let p3 = fp4_pair(w${s}.y >> 12u); let wa = vec4<f32>(p0.x, p1.x, p2.x, p3.x); let wb = vec4<f32>(p0.y, p1.y, p2.y, p3.y); ${dots} }`;
			})
			.join("\n");
		loopBody = `${wLoads}\n${dDecls}\n\t\t\t{\n\t\t\t\t${xHalf(0)}\n${partA}\n\t\t\t}\n\t\t\t{\n\t\t\t\t${xHalf(2)}\n${partB}\n\t\t\t}`;
	} else {
		// Quarter-split X (1 vec4/token live instead of 4) to eliminate register spilling while staying 0-ULP bit-exact.
		const wLoads = streams
			.map(
				(s) =>
					`\t\t\tlet w${s} = W[row${s} * d.wStride + idx]; let sc${s} = decode_ue8m0((S[row${s} * d.scaleWords + sw] >> sh) & 0xffu);`,
			)
			.join("\n");
		const comps = ["x", "y", "z", "w"] as const;
		const quarters = comps
			.map((comp, ci) => {
				const xLoad = range(cnt)
					.map((m) => `let x${m} = X[xOff${m} + xIdx + ${ci}u];`)
					.join(" ");
				const sWork = streams
					.map((s) => {
						const dots = range(cnt)
							.map((m) => `acc${s}_${m} += dot(wv, x${m});`)
							.join(" ");
						return `{ let wv = decode_f8e4m3x4_raw(w${s}.${comp}) * sc${s}; ${dots} }`;
					})
					.join(" ");
				return `\t\t\t{ ${xLoad} ${sWork} }`;
			})
			.join("\n");
		loopBody = `${wLoads}\n${quarters}`;
	}

	const postScale = isNV ? "gscale" : "256.0";
	const stores = range(cnt).map((m) => {
		if (isGateUp) {
			return `\t\t{ let pair = (${P_EXPR[m]} >> 8u) * d.topK + (${P_EXPR[m]} & 0xffu); ${emitReduce8(`accG_${m}`, `rg_${m}`, useSubgroups)} ${emitReduce8(`accU_${m}`, `ru_${m}`, useSubgroups)} if (kLane == 0u && validRow) { let sg = rg_${m} * ${postScale}; let su = ru_${m} * ${postScale}; Act[pair * d.rows + outRow] = ${softcapExpr("sg", gCap)} * sigmoid_safe(sg) * ${softcapExpr("su", uCap)}; } }`;
		}
		return `\t\t{ let wt = RouteWeights[pair${m}] * ${postScale}; ${emitReduce8(`acc0_${m}`, `r0_${m}`, useSubgroups)} ${emitReduce8(`acc1_${m}`, `r1_${m}`, useSubgroups)} if (kLane == 0u) { if (validRow0) { PairOut[pair${m} * d.rows + outRow0] = r0_${m} * wt; } if (validRow1) { PairOut[pair${m} * d.rows + outRow1] = r1_${m} * wt; } } }`;
	});

	const loopLimit = isNV ? "wStride2" : "d.wStride";
	return `{
		${xOffDecls.join(" ")}
		${accs.join(" ")}
		for (var idx = kLane; idx < ${loopLimit}; idx += ${KSTEP_LANES}u) {
			${header}
${loopBody}
		}
${stores.join("\n")}
	}`;
}

function emitBranchLadder(
	isNV: boolean,
	isGateUp: boolean,
	useSubgroups: boolean,
	gCap = 4.0,
	uCap = 25.0,
): string {
	return Array.from({ length: 8 }, (_, idx) => {
		const c = idx + 1;
		const head = c === 1 ? "if (cnt == 1u)" : c < 8 ? `else if (cnt == ${c}u)` : "else";
		return `\t${head} ${emitHoisted8Branch(isNV, isGateUp, c, useSubgroups, gCap, uCap)}`;
	}).join("\n");
}

// ------------------------------------------------------------------ 3. Zero-Barrier 8-Lane TILE_M=8 Gate/Up + SiTU

/**
 * Generates zero-barrier 8-lane TILE_M=8 NVFP4 or MXFP8 alternating-w13 + exact SiTU gate/up shader.
 * 128 threads (`@workgroup_size(8, 16, 1)` = 16 `(gate, up)` pairs/WG, 0 shared memory & 0 barriers
 * on subgroup path). Storage buffers: 6 (NVFP4) or 5 (MXFP8). Dispatched `(ceil(inter / 16), numTiles, 1)`.
 */
export function kstepGateUpWGSL(
	format: FpFormat,
	opts: FpGateUpOptions = {},
	useSubgroups = true,
): string {
	const isNV = format === "nvfp4";
	const gCap = opts.gateCap ?? 4.0;
	const uCap = opts.upCap ?? 25.0;

	const wType = isNV ? "vec2<u32>" : "vec4<u32>";
	return /* wgsl */ `${useSubgroups ? "enable subgroups;\nrequires subgroup_id;\ndiagnostic(off, subgroup_uniformity);\n" : ""}${COMMON_KSTEP_FP_WGSL}
@group(0) @binding(0) var<storage, read> W: array<${wType}>;
@group(0) @binding(1) var<storage, read> S: array<u32>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Act: array<f32>;
@group(0) @binding(4) var<uniform> d: KStepDims;
@group(0) @binding(5) var<storage, read> Tiles: array<KStepExpertTile>;
${isNV ? "@group(0) @binding(6) var<storage, read> expertScales: array<f32>;" : ""}
var<workgroup> shRed: array<f32, 128>;${useSubgroups ? `\n${KSTEP_WG_REDUCE8_WGSL}` : ""}

${kstepMainOpen(useSubgroups)}
	let tile = Tiles[wg.y];
	let expert = tile.expert;
	let cnt = tile.count;
	if (cnt == 0u) { return; }
	${isNV ? "let gscale = expertScales[expert] * 4194304.0;" : ""}
	let redBase = rowLocal * 8u;

	let outRow = wg.x * ${KSTEP_BN_GATEUP}u + rowLocal;
	let validRow = outRow < d.rows;
	let rClamped = min(outRow, d.rows - 1u);
	let rowG = expert * 2u * d.rows + 2u * rClamped;
	let rowU = rowG + 1u;
	${isNV ? "let wStride2 = d.wStride * 2u;" : ""}

${emitBranchLadder(isNV, true, useSubgroups, gCap, uCap)}
}`;
}

// ------------------------------------------------------------------ 4. Zero-Barrier 8-Lane TILE_M=8 Down-Projection

/**
 * Generates zero-barrier 8-lane TILE_M=8 NVFP4 or MXFP8 w2 down-projection shader.
 * 128 threads (`@workgroup_size(8, 16, 1)` = 32 hidden rows/WG, R=2 rows per 8-lane group,
 * 0 shared memory & 0 barriers on subgroup path). Storage buffers: 7 (NVFP4) or 6 (MXFP8).
 * Dispatched `(ceil(hidden / 32), numTiles, 1)`.
 */
export function kstepDownWGSL(format: FpFormat, useSubgroups = true): string {
	const isNV = format === "nvfp4";

	const wType = isNV ? "vec2<u32>" : "vec4<u32>";
	return /* wgsl */ `${useSubgroups ? "enable subgroups;\nrequires subgroup_id;\ndiagnostic(off, subgroup_uniformity);\n" : ""}${COMMON_KSTEP_FP_WGSL}
@group(0) @binding(0) var<storage, read> W: array<${wType}>;
@group(0) @binding(1) var<storage, read> S: array<u32>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> PairOut: array<f32>;
@group(0) @binding(4) var<uniform> d: KStepDims;
@group(0) @binding(5) var<storage, read> Tiles: array<KStepExpertTile>;
@group(0) @binding(6) var<storage, read> RouteWeights: array<f32>;
${isNV ? "@group(0) @binding(7) var<storage, read> expertScales: array<f32>;" : ""}
var<workgroup> shRed: array<f32, 128>;${useSubgroups ? `\n${KSTEP_WG_REDUCE8_WGSL}` : ""}

${kstepMainOpen(useSubgroups)}
	let tile = Tiles[wg.y];
	let expert = tile.expert;
	let cnt = tile.count;
	if (cnt == 0u) { return; }
	${isNV ? "let gscale = expertScales[expert] * 4194304.0;" : ""}
	let redBase = rowLocal * 8u;

	let outRow0 = wg.x * ${KSTEP_BN_DOWN}u + rowLocal * 2u;
	let outRow1 = outRow0 + 1u;
	let validRow0 = outRow0 < d.rows;
	let validRow1 = outRow1 < d.rows;
	let row0 = expert * d.rows + min(outRow0, d.rows - 1u);
	let row1 = expert * d.rows + min(outRow1, d.rows - 1u);
	${isNV ? "let wStride2 = d.wStride * 2u;" : ""}

${emitBranchLadder(isNV, false, useSubgroups)}
}`;
}

// ------------------------------------------------------------------ 5. Pipeline Bundle & Reference

export type KStepMoePipelines = GroupedMoePipelines & { readonly usesSubgroups: boolean };

/**
 * Subgroup shuffle is safe when each row is one octet of a real subgroup.
 * Fail closed when `adapterInfo` or `subgroup_id` is absent, and match landed
 * `inkling-q3-kstep-moe.ts` by accepting any power-of-two range in `[8, 128]`.
 * Partial subgroups fall back cleanly to `wg_reduce8` inside the shader via `num_subgroups`.
 */
function kstepSubgroupsEnabled(device: GPUDevice, forceWorkgroup: boolean | undefined): boolean {
	if (forceWorkgroup || !device.features.has("subgroups")) return false;
	const hasSubgroupId = globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("subgroup_id") ?? false;
	if (!hasSubgroupId) return false;
	const info = (
		device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }
	).adapterInfo;
	const min = info?.subgroupMinSize ?? 0;
	const max = info?.subgroupMaxSize ?? 0;
	const isPow2 = (n: number) => Number.isInteger(n) && n > 0 && (n & (n - 1)) === 0;
	return isPow2(min) && isPow2(max) && min >= KSTEP_LANES && max >= min && max <= KSTEP_WG_THREADS;
}

export function createKStepMoePipelines(
	device: GPUDevice,
	opts: KStepMoePipelineOptions = {},
): KStepMoePipelines {
	const useSubgroups = kstepSubgroupsEnabled(device, opts.forceWorkgroupFallback);
	const tag = useSubgroups ? "sg8" : "wg8";
	const mk = (label: string, code: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
		});
	return {
		usesSubgroups: useSubgroups,
		buildTiles: mk("kstep_moe_build_tiles_m8", BUILD_KSTEP_TILES_WGSL),
		nvfp4GateUp: mk(`kstep_moe_nvfp4_gate_up_${tag}`, kstepGateUpWGSL("nvfp4", opts, useSubgroups)),
		nvfp4Down: mk(`kstep_moe_nvfp4_down_${tag}`, kstepDownWGSL("nvfp4", useSubgroups)),
		mxfp8GateUp: mk(`kstep_moe_mxfp8_gate_up_${tag}`, kstepGateUpWGSL("mxfp8", opts, useSubgroups)),
		mxfp8Down: mk(`kstep_moe_mxfp8_down_${tag}`, kstepDownWGSL("mxfp8", useSubgroups)),
		reduceTokens: mk("kstep_moe_reduce_tokens", REDUCE_TOKENS_WGSL),
	};
}

/** Exact CPU reference delegated directly to landed `referenceGroupedMoe`. */
export const referenceKStepMoe = referenceGroupedMoe;
