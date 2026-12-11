// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Grouped multi-token (K=1..8 DSpark speculative verification & T-token prompt prefill)
// native NVFP4 & MXFP8 MoE WebGPU kernels built directly on landed fp-formats.ts layouts:
//
//   - Zero weight repacking: reads thinkingmachines/Inkling-2-Mini @ fcd43a4 raw NVFP4
//     (layers 0..19, 44 visits) and MXFP8 (layers 20..23, 4 visits) bytes directly,
//     including alternating w13 (gate, up, gate, up) row interleave and exact raw-gate SiTU:
//       SiTU(g, u) = (4 * tanh(g / 4)) * sigmoid(g) * (25 * tanh(u / 25))
//   - Expert-grouped 4-token tiling (TILE_M = 4). The fast path is still zero-barrier when the
//     workgroup is exactly four 32-lane subgroups. Every other layout sums each row in a
//     128-float workgroup tree (512 bytes). That tree is declared on the subgroup module too,
//     because a 32/32 adapter can still dispatch a partial subgroup count.
//       1. buildGroupedTilesWGSL: single-WG GPU-resident planner buckets all T * topK routes
//          by expert ID into 32-byte ExpertTile descriptors (up to 4 tokens/tile) and populates
//          indirect dispatch args (zero CPU readback of router IDs).
//       2. groupedGateUpWGSL (R=2 rows/block): hoists tile token-count dispatch (cnt=1..4)
//          outside the inner loop, loads X once across 2x2 (gate, up) rows per block, and
//          decodes raw FP4/FP8 weights once per 8-byte vec2.
//       3. groupedDownWGSL (R=4 rows/block): hoists cnt=1..4 outside the inner loop, reuses X
//          across 4 output rows/block, and writes route-weighted PairOut[pair, hidden].
//       4. reduceTokensWGSL: deterministic token-level topK reduction (+ optional residual add),
//          zero floating-point atomics.
//
// Every shader fits within WebGPU's default maxStorageBuffersPerShaderStage = 8.

import {
	F8E4M3_LUT,
	FP4_E2M1_LUT,
	MXFP8_GROUP,
	NVFP4_GROUP,
	fromUE8M0,
	type MXFP8Tensor,
	type NVFP4Tensor,
} from "./fp-formats.ts";
import type { FpFormat, FpGateUpOptions } from "./nvfp4-kernels.ts";

export const GROUPED_TILE_M = 4;
export const GROUPED_LANES = 32;
export const GROUPED_BLOCKS = 4;
export const GROUPED_GATEUP_R = 2;
export const GROUPED_DOWN_R = 4;
/** Bytes per ExpertTile descriptor in GPU storage buffer (expert, count, pad0, pad1, p: vec4<u32>). */
export const EXPERT_TILE_BYTES = 32;
export const EXPERT_TILE_U32S = 8;

export interface GroupedMoeTilePlan {
	numTokens: number;
	topK: number;
	numExperts: number;
	activeExperts: number;
	numTiles: number;
	/** Packed ExpertTile buffer ready to upload directly to WebGPU storage buffer. */
	tileData: Uint32Array;
}

/** GPU planner has one thread per expert. Preserved from Quill’s deployed review. */
export const GROUPED_PLANNER_MAX_EXPERTS = 128;

function boundedInt(name: string, value: number, min: number, max: number): void {
	if (!Number.isSafeInteger(value) || value < min || value > max) throw new RangeError(`${name} must be an integer in ${min}..${max}`);
}

function validateRoutes(numTokens: number, topK: number, numExperts: number): void {
	boundedInt("numTokens", numTokens, 1, 0xffffff);
	boundedInt("topK", topK, 1, 255);
	boundedInt("numExperts", numExperts, 1, GROUPED_PLANNER_MAX_EXPERTS);
	if (numTokens * topK > 0x7fffffff) {
		throw new RangeError("numTokens * topK exceeds safe planner bounds");
	}
}

/**
 * CPU-side expert-grouped tile planner matching buildGroupedTilesWGSL bit-for-bit.
 * Packs (tokenIdx << 8) | slot into p.xyzw so every active expert processes up to 4 tokens per tile.
 */
export function buildGroupedMoePlan(
	routeIds: Uint32Array,
	numTokens: number,
	topK: number,
	numExperts: number,
): GroupedMoeTilePlan {
	validateRoutes(numTokens, topK, numExperts);
	if (routeIds.length !== numTokens * topK) {
		throw new RangeError(`routeIds length ${routeIds.length} != numTokens*topK (${numTokens * topK})`);
	}
	if (topK > 255) throw new RangeError("topK must be <= 255");
	const buckets: number[][] = Array.from({ length: numExperts }, () => []);
	for (let t = 0; t < numTokens; t++) {
		const base = t * topK;
		for (let k = 0; k < topK; k++) {
			const e = routeIds[base + k]!;
			if (e >= numExperts) throw new RangeError(`expert id ${e} >= numExperts (${numExperts})`);
			buckets[e]!.push((t << 8) | k);
		}
	}
	let activeExperts = 0;
	let numTiles = 0;
	for (let e = 0; e < numExperts; e++) {
		const len = buckets[e]!.length;
		if (len > 0) {
			activeExperts++;
			numTiles += Math.ceil(len / GROUPED_TILE_M);
		}
	}
	const tileData = new Uint32Array(Math.max(1, numTiles) * EXPERT_TILE_U32S);
	let ti = 0;
	for (let e = 0; e < numExperts; e++) {
		const list = buckets[e]!;
		for (let off = 0; off < list.length; off += GROUPED_TILE_M) {
			const cnt = Math.min(GROUPED_TILE_M, list.length - off);
			const base = ti * EXPERT_TILE_U32S;
			tileData[base] = e;
			tileData[base + 1] = cnt;
			tileData[base + 2] = 0;
			tileData[base + 3] = 0;
			for (let m = 0; m < GROUPED_TILE_M; m++) {
				tileData[base + 4 + m] = m < cnt ? list[off + m]! : list[off]!;
			}
			ti++;
		}
	}
	return { numTokens, topK, numExperts, activeExperts, numTiles, tileData };
}

/** Upper bound on tile count for pre-allocating the GPU Tiles buffer. */
export function maxGroupedTiles(numTokens: number, topK: number, numExperts: number): number {
	validateRoutes(numTokens, topK, numExperts);
	const pairs = numTokens * topK;
	return Math.max(1, Math.min(pairs, numExperts + Math.floor(pairs / GROUPED_TILE_M)));
}

/** Uniform buffer (32 bytes) for buildGroupedTilesWGSL. */
export function groupedPlanUniform(
	numTokens: number,
	topK: number,
	numExperts: number,
	gateUpWgX: number,
	downWgX: number,
): Uint32Array {
	validateRoutes(numTokens, topK, numExperts);
	boundedInt("gateUpWgX", gateUpWgX, 1, 65535);
	boundedInt("downWgX", downWgX, 1, 65535);
	return new Uint32Array([numTokens, topK, numExperts, gateUpWgX, downWgX, 0, 0, 0]);
}

/** Uniform buffer (32 bytes) for groupedGateUp / groupedDown. */
export function groupedMoeDims(
	format: FpFormat,
	rows: number,
	cols: number,
	topK: number,
	numTiles: number,
): Uint32Array {
	if (format !== "nvfp4" && format !== "mxfp8") throw new RangeError("Unknown floating-point format");
	boundedInt("rows", rows, 1, 0xffffffff);
	boundedInt("cols", cols, 1, 0xffffffff);
	boundedInt("topK", topK, 1, 255);
	boundedInt("numTiles", numTiles, 0, 0xffffffff);
	const rowBytes = format === "nvfp4" ? cols / 2 : cols;
	const scaleBytes = format === "nvfp4" ? cols / NVFP4_GROUP : cols / MXFP8_GROUP;
	if (rowBytes % 16 !== 0) {
		throw new RangeError(`${format} grouped MoE requires rowBytes (${rowBytes}) divisible by 16`);
	}
	if (scaleBytes % 4 !== 0) {
		throw new RangeError(`${format} grouped MoE requires scaleBytes (${scaleBytes}) divisible by 4`);
	}
	return new Uint32Array([rows, rowBytes / 16, scaleBytes / 4, topK, cols / 4, numTiles, 0, 0]);
}

/** Uniform buffer (16 bytes) for reduceTokensWGSL. */
export function reduceTokensUniform(numTokens: number, hidden: number, topK: number, addResidual: boolean): Uint32Array {
	boundedInt("numTokens", numTokens, 1, 0xffffff);
	boundedInt("hidden", hidden, 1, 0xffffffff);
	boundedInt("topK", topK, 1, 255);
	return new Uint32Array([numTokens, hidden, topK, addResidual ? 1 : 0]);
}

export function groupedGateUpWorkgroupsX(inter: number): number {
	const bn = GROUPED_BLOCKS * GROUPED_GATEUP_R;
	boundedInt("inter", inter, 1, 65535 * bn);
	return Math.ceil(inter / bn);
}

export function groupedDownWorkgroupsX(hidden: number): number {
	const bn = GROUPED_BLOCKS * GROUPED_DOWN_R;
	boundedInt("hidden", hidden, 1, 65535 * bn);
	return Math.ceil(hidden / bn);
}

// ------------------------------------------------------------------ 1. GPU Tile-Bucket Planner

/**
 * Single-workgroup GPU-resident expert tile-bucket builder (up to 128 experts; shared-mem fast path up to 2048 pairs).
 * Produces ExpertTile[] (TILE_M = 4) bit-identical to buildGroupedMoePlan() and writes indirect dispatch args.
 * Bindings: 4 storage buffers (<= 8). Dispatched (1, 1, 1).
 */
export const BUILD_GROUPED_TILES_WGSL = /* wgsl */ `
struct PlanDims {
	numTokens: u32,
	topK: u32,
	numExperts: u32,
	gateUpWgX: u32,
	downWgX: u32,
	_p0: u32,
	_p1: u32,
	_p2: u32,
}
struct ExpertTile {
	expert: u32,
	count: u32,
	_pad0: u32,
	_pad1: u32,
	p: vec4<u32>,
}

@group(0) @binding(0) var<uniform> d: PlanDims;
@group(0) @binding(1) var<storage, read> RouteIds: array<u32>;
@group(0) @binding(2) var<storage, read_write> Tiles: array<ExpertTile>;
@group(0) @binding(3) var<storage, read_write> IndirectGateUp: array<u32>;
@group(0) @binding(4) var<storage, read_write> IndirectDown: array<u32>;

var<workgroup> shIds: array<u32, 2048>;
var<workgroup> shScan: array<u32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
	let e = lid.x;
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
	let nTiles = (cnt + 3u) >> 2u;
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
	var v0 = 0u; var v1 = 0u; var v2 = 0u; var v3 = 0u;

	for (var i = 0u; i < totalPairs; i++) {
		var rid: u32;
		if (useShared) { rid = shIds[i]; } else { rid = RouteIds[i]; }
		if (rid == e) {
			let tok = i / d.topK;
			let slot = i - tok * d.topK;
			let packed = (tok << 8u) | slot;
			if (cur == 0u) { v0 = packed; v1 = packed; v2 = packed; v3 = packed; }
			else if (cur == 1u) { v1 = packed; }
			else if (cur == 2u) { v2 = packed; }
			else { v3 = packed; }
			cur += 1u;
			if (cur == 4u) {
				Tiles[tileBase + tOff] = ExpertTile(e, 4u, 0u, 0u, vec4<u32>(v0, v1, v2, v3));
				tOff += 1u;
				cur = 0u;
			}
		}
	}
	if (cur > 0u) {
		Tiles[tileBase + tOff] = ExpertTile(e, cur, 0u, 0u, vec4<u32>(v0, v1, v2, v3));
	}
}`;

// ------------------------------------------------------------------ 2. Zero-Barrier Low-Register Grouped NVFP4 & MXFP8 Shaders

const COMMON_GROUPED_FP_WGSL = /* wgsl */ `
struct GroupedDims {
	rows: u32,
	wStride: u32,
	scaleWords: u32,
	topK: u32,
	xRowVec4: u32,
	numTiles: u32,
	_p0: u32,
	_p1: u32,
}
struct ExpertTile {
	expert: u32,
	count: u32,
	_pad0: u32,
	_pad1: u32,
	p: vec4<u32>,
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
	// Four E4M3 bytes -> f16 bits scaled by 2^-8 (subnormals included); * 256.0 applied once after the row sum.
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
	// Nibbles at bits 0-3 and 16-19 of t: E2M1 (s e1 e0 m) -> f16 bits (s 000 e1e0 m 000000000), scaled by 2^-14.
	// Combined with decode_f8e4m3_1_raw (2^-8), folding 2^22 (4194304.0) into expertScales restores exact magnitude.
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

/**
 * 32-wide workgroup tree for one accumulator. After it returns,
 * wgRed[block * 32] + wgRed[block * 32 + 1] is the full row sum.
 * Barriers stay outside the lane tests so the tree itself is uniform.
 */
function emitRowTree(acc: string): string {
	return `{ let slot = block * 32u + lane; wgRed[slot] = ${acc}; workgroupBarrier(); if (lane < 16u) { wgRed[slot] = wgRed[slot] + wgRed[slot + 16u]; } workgroupBarrier(); if (lane < 8u) { wgRed[slot] = wgRed[slot] + wgRed[slot + 8u]; } workgroupBarrier(); if (lane < 4u) { wgRed[slot] = wgRed[slot] + wgRed[slot + 4u]; } workgroupBarrier(); if (lane < 2u) { wgRed[slot] = wgRed[slot] + wgRed[slot + 2u]; } workgroupBarrier(); }`;
}

function emitHoistedBranch(
	isNV: boolean,
	isGateUp: boolean,
	cnt: number,
	R: number,
	gCap = 4.0,
	uCap = 25.0,
	useSubgroups = true,
): string {
	const range = (n: number) => Array.from({ length: n }, (_, i) => i);
	const streams = isGateUp ? ["G", "U"] : [""];
	const accs = range(R).flatMap((r) =>
		streams.flatMap((s) => range(cnt).map((m) => `var acc${s}_${r}_${m} = 0.0;`)),
	);
	const header = isNV
		? `let sw = idx >> 2u; let sh = (idx & 3u) * 8u; let xIdx = idx * 4u;`
		: `let blk = idx >> 2u; let sw = blk >> 2u; let sh = (blk & 3u) * 8u; let xIdx = idx * 2u;`;

	const xLoads = isNV
		? range(cnt).map(
				(m) =>
					`\t\t\tlet xb${m} = xOff${m} + xIdx; let x${m}_0 = X[xb${m}]; let x${m}_1 = X[xb${m} + 1u]; let x${m}_2 = X[xb${m} + 2u]; let x${m}_3 = X[xb${m} + 3u];`,
			)
		: range(cnt).map(
				(m) => `\t\t\tlet xb${m} = xOff${m} + xIdx; let x${m}_0 = X[xb${m}]; let x${m}_1 = X[xb${m} + 1u];`,
			);

	const rowWork = range(R).flatMap((r) =>
		streams.map((s) => {
			const rowVar = isGateUp ? `row${s}${r}` : `row${r}`;
			if (isNV) {
				const dotW = (comp: string, xi0: number, xi1: number) => {
					const dots = range(cnt)
						.map((m) => `acc${s}_${r}_${m} += dot(wa, x${m}_${xi0}) + dot(wb, x${m}_${xi1});`)
						.join(" ");
					return `{ let p0 = fp4_pair(w.${comp}); let p1 = fp4_pair(w.${comp} >> 4u); let p2 = fp4_pair(w.${comp} >> 8u); let p3 = fp4_pair(w.${comp} >> 12u); let wa = vec4<f32>(p0.x, p1.x, p2.x, p3.x) * sc; let wb = vec4<f32>(p0.y, p1.y, p2.y, p3.y) * sc; ${dots} }`;
				};
				return `\t\t\t{ let w = W[${rowVar} * wStride2 + idx]; let sc = decode_f8e4m3_1_raw((S[${rowVar} * d.scaleWords + sw] >> sh) & 0xffu); ${dotW("x", 0, 1)} ${dotW("y", 2, 3)} }`;
			}
			const dotW = (comp: string, xi: number) => {
				const dots = range(cnt)
					.map((m) => `acc${s}_${r}_${m} += dot(wv, x${m}_${xi});`)
					.join(" ");
				return `{ let wv = decode_f8e4m3x4_raw(w.${comp}) * sc; ${dots} }`;
			};
			return `\t\t\t{ let w = W[${rowVar} * wStride2 + idx]; let sc = decode_ue8m0((S[${rowVar} * d.scaleWords + sw] >> sh) & 0xffu); ${dotW("x", 0)} ${dotW("y", 1)} }`;
		}),
	);

	const postScale = isNV ? "gscale" : "256.0";
	const rowPair = "(wgRed[block * 32u] + wgRed[block * 32u + 1u])";
	const subgroupStores = range(R).flatMap((r) =>
		range(cnt).map((m) => {
			const pc = ["x", "y", "z", "w"][m]!;
			if (isGateUp) {
				return `\t\t{ let pair = (tile.p.${pc} >> 8u) * d.topK + (tile.p.${pc} & 0xffu); let sg = subgroupAdd(accG_${r}_${m}) * ${postScale}; let su = subgroupAdd(accU_${r}_${m}) * ${postScale}; if (lane == 0u && validRow${r}) { Act[pair * d.rows + outRow${r}] = ${softcapExpr("sg", gCap)} * sigmoid_safe(sg) * ${softcapExpr("su", uCap)}; } }`;
			}
			return `\t\t{ let s = subgroupAdd(acc_${r}_${m}) * RouteWeights[pair${m}] * ${postScale}; if (lane == 0u && validRow${r}) { PairOut[pair${m} * d.rows + outRow${r}] = s; } }`;
		}),
	);
	const treeStores = range(R).flatMap((r) =>
		range(cnt).map((m) => {
			const pc = ["x", "y", "z", "w"][m]!;
			if (isGateUp) {
				return `\t\t{ let pair = (tile.p.${pc} >> 8u) * d.topK + (tile.p.${pc} & 0xffu); ${emitRowTree(`accG_${r}_${m}`)} let sg = ${rowPair} * ${postScale}; workgroupBarrier(); ${emitRowTree(`accU_${r}_${m}`)} let su = ${rowPair} * ${postScale}; if (lane == 0u && validRow${r}) { Act[pair * d.rows + outRow${r}] = ${softcapExpr("sg", gCap)} * sigmoid_safe(sg) * ${softcapExpr("su", uCap)}; } workgroupBarrier(); }`;
			}
			return `\t\t{ ${emitRowTree(`acc_${r}_${m}`)} let s = ${rowPair} * RouteWeights[pair${m}] * ${postScale}; if (lane == 0u && validRow${r}) { PairOut[pair${m} * d.rows + outRow${r}] = s; } workgroupBarrier(); }`;
		}),
	);
	const stores = useSubgroups
		? `if (fullGroups) {\n${subgroupStores.join("\n")}\n\t} else {\n${treeStores.join("\n")}\n\t}`
		: treeStores.join("\n");

	return `{
		${accs.join(" ")}
		for (var idx = lane; idx < wStride2; idx += ${GROUPED_LANES}u) {
			${header}
${xLoads.join("\n")}
${rowWork.join("\n")}
		}
	${stores}
	}`;
}

const GROUPED_SUBGROUP_HEADER = `enable subgroups;
requires subgroup_id;
diagnostic(off, subgroup_uniformity);
`;
const GROUPED_SUBGROUP_BUILTINS =
	", @builtin(subgroup_invocation_id) sgLane: u32, @builtin(subgroup_id) sgId: u32, @builtin(subgroup_size) sgSize: u32, @builtin(num_subgroups) sgCount: u32";

/**
 * Grouped NVFP4 or MXFP8 alternating-w13 + exact SiTU gate/up shader (TILE_M = 4, R = 2 rows/block).
 * The subgroup module keeps the zero-barrier sum only when sgSize is 32 and sgCount is 4.
 * Storage buffers: 6 (NVFP4) or 5 (MXFP8). Dispatched (ceil(inter / 8), numTiles, 1) or indirect.
 */
export function groupedGateUpWGSL(format: FpFormat, opts: FpGateUpOptions = {}, useSubgroups = true): string {
	const isNV = format === "nvfp4";
	const gCap = opts.gateCap ?? 4.0;
	const uCap = opts.upCap ?? 25.0;
	const R = GROUPED_GATEUP_R;
	const rowDecls = Array.from(
		{ length: R },
		(_, r) =>
			`let outRow${r} = wg.x * ${GROUPED_BLOCKS * R}u + block * ${R}u + ${r}u; let validRow${r} = outRow${r} < d.rows; let rClamped${r} = min(outRow${r}, d.rows - 1u); let rowG${r} = expert * 2u * d.rows + 2u * rClamped${r}; let rowU${r} = rowG${r} + 1u;`,
	).join("\n\t");
	const ids = useSubgroups
		? `// Fast path only for four full 32-lane subgroups. Partial counts take the local-id tree.
	let fullGroups = sgSize == 32u && sgCount == 4u;
	let lane = select(lid.x, sgLane, fullGroups);
	let block = select(lid.y, sgId, fullGroups);`
		: `let lane = lid.x;
	let block = lid.y;`;

	return /* wgsl */ `${useSubgroups ? GROUPED_SUBGROUP_HEADER : ""}${COMMON_GROUPED_FP_WGSL}
@group(0) @binding(0) var<storage, read> W: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> S: array<u32>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Act: array<f32>;
@group(0) @binding(4) var<uniform> d: GroupedDims;
@group(0) @binding(5) var<storage, read> Tiles: array<ExpertTile>;
${isNV ? "@group(0) @binding(6) var<storage, read> expertScales: array<f32>;" : ""}
var<workgroup> wgRed: array<f32, 128>;

@compute @workgroup_size(${GROUPED_LANES}, ${GROUPED_BLOCKS}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${useSubgroups ? GROUPED_SUBGROUP_BUILTINS : ""}) {
	${ids}
	let tile = Tiles[wg.y];
	let expert = tile.expert;
	let cnt = tile.count;
	if (cnt == 0u) { return; }
	${isNV ? "let gscale = expertScales[expert] * 4194304.0;" : ""}

	${rowDecls}

	let xOff0 = (tile.p.x >> 8u) * d.xRowVec4;
	let xOff1 = (tile.p.y >> 8u) * d.xRowVec4;
	let xOff2 = (tile.p.z >> 8u) * d.xRowVec4;
	let xOff3 = (tile.p.w >> 8u) * d.xRowVec4;
	let wStride2 = d.wStride * 2u;

	if (cnt == 1u) ${emitHoistedBranch(isNV, true, 1, R, gCap, uCap, useSubgroups)}
	else if (cnt == 2u) ${emitHoistedBranch(isNV, true, 2, R, gCap, uCap, useSubgroups)}
	else if (cnt == 3u) ${emitHoistedBranch(isNV, true, 3, R, gCap, uCap, useSubgroups)}
	else ${emitHoistedBranch(isNV, true, 4, R, gCap, uCap, useSubgroups)}
}`;
}

/**
 * Grouped NVFP4 or MXFP8 w2 down-projection (TILE_M = 4, R = 4 rows/block).
 * The subgroup module keeps the zero-barrier sum only when sgSize is 32 and sgCount is 4.
 * Storage buffers: 7 (NVFP4) or 6 (MXFP8). Dispatched (ceil(hidden / 16), numTiles, 1) or indirect.
 */
export function groupedDownWGSL(format: FpFormat, useSubgroups = true): string {
	const isNV = format === "nvfp4";
	const R = GROUPED_DOWN_R;
	const rowDecls = Array.from(
		{ length: R },
		(_, r) =>
			`let outRow${r} = wg.x * ${GROUPED_BLOCKS * R}u + block * ${R}u + ${r}u; let validRow${r} = outRow${r} < d.rows; let row${r} = expert * d.rows + min(outRow${r}, d.rows - 1u);`,
	).join("\n\t");
	const ids = useSubgroups
		? `// Fast path only for four full 32-lane subgroups. Partial counts take the local-id tree.
	let fullGroups = sgSize == 32u && sgCount == 4u;
	let lane = select(lid.x, sgLane, fullGroups);
	let block = select(lid.y, sgId, fullGroups);`
		: `let lane = lid.x;
	let block = lid.y;`;

	return /* wgsl */ `${useSubgroups ? GROUPED_SUBGROUP_HEADER : ""}${COMMON_GROUPED_FP_WGSL}
@group(0) @binding(0) var<storage, read> W: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> S: array<u32>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> PairOut: array<f32>;
@group(0) @binding(4) var<uniform> d: GroupedDims;
@group(0) @binding(5) var<storage, read> Tiles: array<ExpertTile>;
@group(0) @binding(6) var<storage, read> RouteWeights: array<f32>;
${isNV ? "@group(0) @binding(7) var<storage, read> expertScales: array<f32>;" : ""}
var<workgroup> wgRed: array<f32, 128>;

@compute @workgroup_size(${GROUPED_LANES}, ${GROUPED_BLOCKS}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${useSubgroups ? GROUPED_SUBGROUP_BUILTINS : ""}) {
	${ids}
	let tile = Tiles[wg.y];
	let expert = tile.expert;
	let cnt = tile.count;
	if (cnt == 0u) { return; }
	${isNV ? "let gscale = expertScales[expert] * 4194304.0;" : ""}

	${rowDecls}

	let pair0 = (tile.p.x >> 8u) * d.topK + (tile.p.x & 0xffu); let xOff0 = pair0 * d.xRowVec4;
	let pair1 = (tile.p.y >> 8u) * d.topK + (tile.p.y & 0xffu); let xOff1 = pair1 * d.xRowVec4;
	let pair2 = (tile.p.z >> 8u) * d.topK + (tile.p.z & 0xffu); let xOff2 = pair2 * d.xRowVec4;
	let pair3 = (tile.p.w >> 8u) * d.topK + (tile.p.w & 0xffu); let xOff3 = pair3 * d.xRowVec4;
	let wStride2 = d.wStride * 2u;

	if (cnt == 1u) ${emitHoistedBranch(isNV, false, 1, R, 4.0, 25.0, useSubgroups)}
	else if (cnt == 2u) ${emitHoistedBranch(isNV, false, 2, R, 4.0, 25.0, useSubgroups)}
	else if (cnt == 3u) ${emitHoistedBranch(isNV, false, 3, R, 4.0, 25.0, useSubgroups)}
	else ${emitHoistedBranch(isNV, false, 4, R, 4.0, 25.0, useSubgroups)}
}`;
}

// ------------------------------------------------------------------ 3. Deterministic Token-Level Reduction

/**
 * Deterministic topK reduction across PairOut[t * topK + k, h] -> Y[t, h] (+ optional residual add).
 * Zero float atomics. Dispatched (ceil(hidden / 64), numTokens, 1). Bindings: 2 storage buffers.
 */
export const REDUCE_TOKENS_WGSL = /* wgsl */ `
struct ReduceDims { numTokens: u32, hidden: u32, topK: u32, addResidual: u32 }
@group(0) @binding(0) var<uniform> d: ReduceDims;
@group(0) @binding(1) var<storage, read> PairOut: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let h = gid.x;
	let t = gid.y;
	if (h >= d.hidden || t >= d.numTokens) { return; }
	var sum = 0.0;
	let pairBase = t * d.topK;
	for (var k = 0u; k < d.topK; k++) {
		sum += PairOut[(pairBase + k) * d.hidden + h];
	}
	let outIdx = t * d.hidden + h;
	if (d.addResidual != 0u) {
		Y[outIdx] = Y[outIdx] + sum;
	} else {
		Y[outIdx] = sum;
	}
}`;

export interface GroupedMoePipelines {
	buildTiles: GPUComputePipeline;
	nvfp4GateUp: GPUComputePipeline;
	nvfp4Down: GPUComputePipeline;
	mxfp8GateUp: GPUComputePipeline;
	mxfp8Down: GPUComputePipeline;
	reduceTokens: GPUComputePipeline;
}

/** Subgroup shaders only when subgroup_id exists and the adapter is locked to 32 lanes. Missing info fails closed. */
export function groupedMoeUsesSubgroups(device: GPUDevice): boolean {
	if (!device.features.has("subgroups")) return false;
	if (!(globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("subgroup_id") ?? false)) return false;
	const info = (device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }).adapterInfo;
	return info?.subgroupMinSize === 32 && info.subgroupMaxSize === 32;
}

export function createGroupedMoePipelines(
	device: GPUDevice,
	opts: FpGateUpOptions = {},
	forceWorkgroup = false,
): GroupedMoePipelines {
	const useSubgroups = !forceWorkgroup && groupedMoeUsesSubgroups(device);
	const mk = (label: string, code: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
		});
	return {
		buildTiles: mk("grouped_build_tiles", BUILD_GROUPED_TILES_WGSL),
		nvfp4GateUp: mk("grouped_nvfp4_gate_up", groupedGateUpWGSL("nvfp4", opts, useSubgroups)),
		nvfp4Down: mk("grouped_nvfp4_down", groupedDownWGSL("nvfp4", useSubgroups)),
		mxfp8GateUp: mk("grouped_mxfp8_gate_up", groupedGateUpWGSL("mxfp8", opts, useSubgroups)),
		mxfp8Down: mk("grouped_mxfp8_down", groupedDownWGSL("mxfp8", useSubgroups)),
		reduceTokens: mk("grouped_reduce_tokens", REDUCE_TOKENS_WGSL),
	};
}

// ------------------------------------------------------------------ Exact FP64 CPU Reference

function situCpu(g: number, u: number, gateCap = 4.0, upCap = 25.0): number {
	const gLin = gateCap > 0 ? gateCap * Math.tanh(Math.max(-20, Math.min(20, g / gateCap))) : g;
	const uLin = upCap > 0 ? upCap * Math.tanh(Math.max(-20, Math.min(20, u / upCap))) : u;
	const sig = g >= 0 ? 1 / (1 + Math.exp(-g)) : Math.exp(g) / (1 + Math.exp(g));
	return gLin * sig * uLin;
}

function dotNVFP4Row(t: NVFP4Tensor, expert: number, row: number, x: Float32Array, xOff: number): number {
	const rowIdx = expert * t.rowsPerExpert + row;
	const blocks = t.cols / NVFP4_GROUP;
	const wRow = rowIdx * (t.cols / 2);
	const sRow = rowIdx * blocks;
	let acc = 0;
	for (let b = 0; b < blocks; b++) {
		const sc = F8E4M3_LUT[t.scales[sRow + b]!]!;
		const wb = wRow + b * 8;
		const xb = xOff + b * 16;
		let sub = 0;
		for (let j = 0; j < 8; j++) {
			const p = t.weight[wb + j]!;
			sub += FP4_E2M1_LUT[p & 0x0f]! * x[xb + 2 * j]! + FP4_E2M1_LUT[(p >>> 4) & 0x0f]! * x[xb + 2 * j + 1]!;
		}
		acc += sc * sub;
	}
	return acc * t.expertScales[expert]!;
}

function dotMXFP8Row(t: MXFP8Tensor, expert: number, row: number, x: Float32Array, xOff: number): number {
	const rowIdx = expert * t.rowsPerExpert + row;
	const blocks = t.cols / MXFP8_GROUP;
	const wRow = rowIdx * t.cols;
	const sRow = rowIdx * blocks;
	let acc = 0;
	for (let b = 0; b < blocks; b++) {
		const sc = fromUE8M0(t.scales[sRow + b]!);
		const wb = wRow + b * 32;
		const xb = xOff + b * 32;
		let sub = 0;
		for (let j = 0; j < 32; j++) {
			sub += F8E4M3_LUT[t.weight[wb + j]!]! * x[xb + j]!;
		}
		acc += sc * sub;
	}
	return acc;
}

/** Exact FP64 CPU reference for multi-token Inkling 2 Mini MoE (alternating w13 + SiTU + weighted w2 + optional residual). */
export function referenceGroupedMoe(
	format: FpFormat,
	w13: NVFP4Tensor | MXFP8Tensor,
	w2: NVFP4Tensor | MXFP8Tensor,
	x: Float32Array,
	routeIds: Uint32Array,
	routeWeights: Float32Array,
	numTokens: number,
	topK: number,
	residual?: Float32Array,
	opts: FpGateUpOptions = {},
): { act: Float32Array; out: Float32Array } {
	const hidden = w13.cols;
	const inter = w13.rowsPerExpert / 2;
	const act = new Float32Array(numTokens * topK * inter);
	const out = residual ? new Float32Array(residual) : new Float32Array(numTokens * hidden);
	const gCap = opts.gateCap ?? 4.0;
	const uCap = opts.upCap ?? 25.0;

	for (let t = 0; t < numTokens; t++) {
		const xOff = t * hidden;
		const oOff = t * hidden;
		for (let k = 0; k < topK; k++) {
			const pair = t * topK + k;
			const e = routeIds[pair]!;
			const rw = routeWeights[pair]!;
			const aOff = pair * inter;
			for (let i = 0; i < inter; i++) {
				const g = format === "nvfp4"
					? dotNVFP4Row(w13 as NVFP4Tensor, e, 2 * i, x, xOff)
					: dotMXFP8Row(w13 as MXFP8Tensor, e, 2 * i, x, xOff);
				const u = format === "nvfp4"
					? dotNVFP4Row(w13 as NVFP4Tensor, e, 2 * i + 1, x, xOff)
					: dotMXFP8Row(w13 as MXFP8Tensor, e, 2 * i + 1, x, xOff);
				act[aOff + i] = situCpu(g, u, gCap, uCap);
			}
			for (let h = 0; h < hidden; h++) {
				const v = format === "nvfp4"
					? dotNVFP4Row(w2 as NVFP4Tensor, e, h, act, aOff)
					: dotMXFP8Row(w2 as MXFP8Tensor, e, h, act, aOff);
				out[oOff + h] = out[oOff + h]! + rw * v;
			}
		}
	}
	return { act, out };
}
