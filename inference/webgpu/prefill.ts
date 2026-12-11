// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Multi-token Q4G64 WebGPU kernels for speculative verification (T = 1..12) and batched prefill
// (T = 16..256+) over MLX affine 4-bit weights (group_size = 64, layout in q4.ts):
//
// 1) stagedVerify (workgroup-staged X, 32-lane subgroups):
//    - useF16=false: BK = 256, u32 weight loads, f32 xTile (exact <1e-6 vs FP32, fits 16 KiB up to T=16).
//    - useF16=true:  BK = 1024 (T<=12) or BK = 512 (T<=16), vec4<u32> / vec2<u32> coalesced weight
//      loads, f16 workgroup xTile, native f16 dot inner loop with f32 accumulation. Cuts barriers 4x,
//      matches 2.2a's 16-byte coalesced weight reads, eliminates the separate XSum pass, and reuses
//      xTile across 8-16 output rows per workgroup.
//
// 2) tiledGemm (2D register-tiled BM x 32 x 64 Q4G64 GEMM, 4x4 thread micro-tile):
//    Cooperatively dequantizes a BM x 64 Q4 weight group into bank-conflict-free workgroup memory
//    (stride 17 vec4) and computes a 32-token tile per workgroup. Works without subgroups, handles
//    arbitrary T with one pipeline, and uses native f16 inner-loop FMAs (with f32 group accumulation)
//    when useF16=true.
//
// Slot table layout (stride S = maxSlotTokens + 2):
//   slots[u*S + 0]     = expertId (0 for dense)
//   slots[u*S + 1]     = cnt (number of tokens routed to slot u, 1..maxSlotTokens)
//   slots[u*S + 2 + j] = tokenIdx for j < cnt
// Output row for (slot u, local token j) is (u * maxSlotTokens + j).

export interface StagedVerifyVariant {
	/** Maximum tokens per slot (1..16; <=12 enables BK=1024 vec4<u32> when useF16=true). */
	tokens: number;
	/** Output rows per 32-lane subgroup (1 or 2). */
	rowsPerSubgroup: 1 | 2;
	/** Subgroups per workgroup (4 or 8; default 8 -> 256 threads). */
	subgroups?: 4 | 8;
	/** Fused gate*up SwiGLU reading W2/SB2 at bindings 6/7. */
	swiglu: boolean;
	/** Stage X in f16 workgroup memory and use wide vec4<u32> weight loads (requires shader-f16). */
	useF16?: boolean;
}

export interface TiledGemmVariant {
	/** Output rows per workgroup tile (32 or 64; 64+swiglu requires useF16). */
	tileM: 32 | 64;
	/** Fused gate*up SwiGLU reading W2/SB2 at bindings 6/7. */
	swiglu: boolean;
	/** Store dequantized W/X tiles in f16 and run native f16 inner FMAs (requires shader-f16) with f32 accumulation. */
	useF16: boolean;
}

const LANES = 32;
const TILE_N = 32;
const TILE_STRIDE = 17; // 16 vec4 (= 64 floats) + 1 vec4 padding to avoid shared-memory bank conflicts
const range = (n: number) => Array.from({ length: n }, (_, i) => i);

export const slotStride = (maxSlotTokens: number) => maxSlotTokens + 2;

export function stagedWorkgroupsFor(rows: number, v: Pick<StagedVerifyVariant, "rowsPerSubgroup" | "subgroups">): number {
	const sg = v.subgroups ?? 8;
	return Math.ceil(rows / (sg * v.rowsPerSubgroup));
}

export function tiledWorkgroupsFor(rows: number, maxSlotTokens: number, v: Pick<TiledGemmVariant, "tileM">): [number, number] {
	return [Math.ceil(rows / v.tileM), Math.ceil(maxSlotTokens / TILE_N)];
}

/** Required WebGPU workgroup storage bytes for a tiledGemm variant. */
export function tiledWorkgroupStorageBytes(v: TiledGemmVariant): number {
	const vec4Bytes = v.useF16 ? 8 : 16;
	const tiles = (v.swiglu ? 2 * v.tileM : v.tileM) + TILE_N;
	return tiles * TILE_STRIDE * vec4Bytes;
}

/** Required WebGPU workgroup storage bytes for a stagedVerify variant. */
export function stagedWorkgroupStorageBytes(v: StagedVerifyVariant): number {
	if (v.useF16) {
		const bkVec4 = v.tokens <= 12 ? 256 : 128;
		return v.tokens * bkVec4 * 8;
	}
	return v.tokens * 64 * 16;
}

/** Uniform buffer for both stagedVerify and tiledGemm (cols must be a multiple of 64). */
export function prefillDims(rows: number, cols: number, perSlotInput: boolean, maxSlotTokens: number): Uint32Array {
	if (!Number.isInteger(rows) || rows < 1) throw new RangeError("rows must be a positive integer");
	if (!Number.isInteger(cols) || cols < 64 || cols % 64 !== 0) throw new RangeError("cols must be a positive multiple of 64");
	if (!Number.isInteger(maxSlotTokens) || maxSlotTokens < 1) throw new RangeError("maxSlotTokens must be a positive integer");
	return new Uint32Array([rows, cols, perSlotInput ? 1 : 0, maxSlotTokens]);
}

function stagedVerifyF16WGSL(v: StagedVerifyVariant): string {
	const T = v.tokens;
	const R = v.rowsPerSubgroup;
	const SG = v.subgroups ?? 8;
	const wide4 = T <= 12; // BK = 1024 (vec4<u32>, 2 KiB/token -> <=24 KiB) vs BK = 512 (vec2<u32>, 1 KiB/token -> <=16 KiB)
	const bk = wide4 ? 1024 : 512;
	const bkVec4 = bk / 4; // 256 or 128
	const wordsPerLane = wide4 ? 4 : 2;
	const colsPerLane = wordsPerLane * 8; // 32 or 16
	const wType = wide4 ? "vec4<u32>" : "vec2<u32>";
	const wShift = wide4 ? 5 : 4; // cols / 32 or cols / 16
	const wgThreads = LANES * SG;
	const mats = v.swiglu ? ["a", "b"] : ["a"];
	const acc = (m: string, r: number, j: number) => `acc_${m}${r}_${j}`;
	const rm = range(R).flatMap((r) => mats.map((m) => ({ r, m, k: `${m}${r}` })));

	const initAccs = range(R)
		.flatMap((r) => range(T).flatMap((j) => mats.map((m) => `\tvar ${acc(m, r, j)} = 0.0;`)))
		.join("\n");

	const weightLoads = rm
		.map(({ r, m, k }) => {
			const [w, sb] = m === "a" ? ["W", "SB"] : ["W2", "SB2"];
			return /* wgsl */ `
			let row_${k} = expertBase + min(outRow + ${r}u, d.rows - 1u);
			let w_${k} = ${w}[row_${k} * wStride + (kCol >> ${wShift}u)];
			let sb_${k} = vec2<f16>(unpack2x16float(${sb}[row_${k} * groupsPerRow + (kCol >> 6u)]));`;
		})
		.join("");

	const initLocals = range(R)
		.flatMap((r) => range(T).flatMap((j) => mats.map((m) => `\t\t\tvar loc_${m}${r}_${j} = 0.0h;`)))
		.join("\n");

	const wordLoop = range(wordsPerLane)
		.map(
			(c) => /* wgsl */ `
			{
${rm
	.map(
		({ k }) =>
			`\t\t\t\tlet lo_${k} = fma(vec4<f16>(vec4<u32>(w_${k}[${c}], w_${k}[${c}] >> 4u, w_${k}[${c}] >> 8u, w_${k}[${c}] >> 12u) & vec4<u32>(15u)), vec4<f16>(sb_${k}.x), vec4<f16>(sb_${k}.y));
\t\t\t\tlet hi_${k} = fma(vec4<f16>(vec4<u32>(w_${k}[${c}] >> 16u, w_${k}[${c}] >> 20u, w_${k}[${c}] >> 24u, w_${k}[${c}] >> 28u) & vec4<u32>(15u)), vec4<f16>(sb_${k}.x), vec4<f16>(sb_${k}.y));`,
	)
	.join("\n")}
${range(T)
	.map(
		(j) => /* wgsl */ `				if (${j}u < cnt) {
					let xa = xTile[${j}u * ${bkVec4}u + lane * ${wordsPerLane * 2}u + ${2 * c}u];
					let xb = xTile[${j}u * ${bkVec4}u + lane * ${wordsPerLane * 2}u + ${2 * c + 1}u];
${rm.map(({ k }) => `\t\t\t\t\tloc_${k}_${j} += dot(lo_${k}, xa) + dot(hi_${k}, xb);`).join("\n")}
				}`,
	)
	.join("\n")}
			}`,
		)
		.join("");

	const flushLocals = range(R)
		.flatMap((r) => range(T).flatMap((j) => mats.map((m) => `\t\t\t${acc(m, r, j)} += f32(loc_${m}${r}_${j});`)))
		.join("\n");

	const stores = range(T)
		.flatMap((j) =>
			range(R).map((r) => {
				const value = v.swiglu
					? `silu(subgroupAdd(${acc("a", r, j)})) * subgroupAdd(${acc("b", r, j)})`
					: `subgroupAdd(${acc("a", r, j)})`;
				return `\t{ let s = ${value}; if (lane == 0u && ${j}u < cnt && outRow + ${r}u < d.rows) { Y[(slot * ${T}u + ${j}u) * d.rows + outRow + ${r}u] = s; } }`;
			}),
		)
		.join("\n");

	return /* wgsl */ `enable subgroups;
enable f16;
struct Dims { rows: u32, cols: u32, perSlotInput: u32, maxTokens: u32 }
fn silu(v: f32) -> f32 { return v / (1.0 + exp(-clamp(v, -80.0, 80.0))); }
@group(0) @binding(0) var<storage, read> W: array<${wType}>;
@group(0) @binding(1) var<storage, read> SB: array<u32>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<uniform> d: Dims;
@group(0) @binding(5) var<storage, read> slots: array<u32>;
${v.swiglu ? `@group(0) @binding(6) var<storage, read> W2: array<${wType}>;\n@group(0) @binding(7) var<storage, read> SB2: array<u32>;` : ""}
var<workgroup> xTile: array<vec4<f16>, ${T * bkVec4}>;
@compute @workgroup_size(${LANES}, ${SG}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lane = lid.x;
	let tid = lid.y * ${LANES}u + lane;
	let slot = wg.y;
	let outRow = (wg.x * ${SG}u + lid.y) * ${R}u;
	let sbase = slot * ${T + 2}u;
	let expertBase = slots[sbase] * d.rows;
	let cnt = min(slots[sbase + 1u], ${T}u);
	let wStride = d.cols >> ${wShift}u;
	let groupsPerRow = d.cols >> 6u;
	let vec4PerRow = d.cols >> 2u;
${initAccs}
	for (var k0 = 0u; k0 < d.cols; k0 += ${bk}u) {
		let kLen = min(${bk}u, d.cols - k0);
		let kVec4 = kLen >> 2u;
		let totalVec4 = cnt * kVec4;
		for (var i = tid; i < totalVec4; i += ${wgThreads}u) {
			let tj = i / kVec4;
			let kv = i - tj * kVec4;
			let xRow = select(slots[sbase + 2u + tj], slot * ${T}u + tj, d.perSlotInput != 0u);
			xTile[tj * ${bkVec4}u + kv] = vec4<f16>(X[xRow * vec4PerRow + (k0 >> 2u) + kv]);
		}
		workgroupBarrier();
		let kCol = k0 + lane * ${colsPerLane}u;
		if (outRow < d.rows && kCol < d.cols) {${weightLoads}
${initLocals}${wordLoop}
${flushLocals}
		}
		workgroupBarrier();
	}
${stores}
}`;
}

export function stagedVerifyWGSL(v: StagedVerifyVariant): string {
	const T = v.tokens;
	const R = v.rowsPerSubgroup;
	const SG = v.subgroups ?? 8;
	if (!Number.isInteger(T) || T < 1 || T > 16) throw new RangeError("stagedVerify tokens must be 1..16");
	if (R !== 1 && R !== 2) throw new RangeError("rowsPerSubgroup must be 1 or 2");
	if (SG !== 4 && SG !== 8) throw new RangeError("subgroups must be 4 or 8");
	if (v.useF16) return stagedVerifyF16WGSL(v);

	const wgThreads = LANES * SG;
	const mats = v.swiglu ? ["a", "b"] : ["a"];
	const acc = (m: string, r: number, j: number) => `acc_${m}${r}_${j}`;
	const rm = range(R).flatMap((r) => mats.map((m) => ({ r, m, k: `${m}${r}` })));

	const initAccs = range(R)
		.flatMap((r) => range(T).flatMap((j) => mats.map((m) => `\tvar ${acc(m, r, j)} = 0.0;`)))
		.join("\n");

	const weightLoads = rm
		.map(({ r, m, k }) => {
			const [w, sb] = m === "a" ? ["W", "SB"] : ["W2", "SB2"];
			return /* wgsl */ `
			let row_${k} = expertBase + min(outRow + ${r}u, d.rows - 1u);
			let w_${k} = ${w}[row_${k} * wordsPerRow + (kCol >> 3u)];
			let sb_${k} = unpack2x16float(${sb}[row_${k} * groupsPerRow + (kCol >> 6u)]);
			let lo_${k} = sb_${k}.x * vec4<f32>(vec4<u32>(w_${k}, w_${k} >> 4u, w_${k} >> 8u, w_${k} >> 12u) & vec4<u32>(15u));
			let hi_${k} = sb_${k}.x * vec4<f32>(vec4<u32>(w_${k} >> 16u, w_${k} >> 20u, w_${k} >> 24u, w_${k} >> 28u) & vec4<u32>(15u));`;
		})
		.join("");

	const tokenAccum = range(T)
		.map(
			(j) => /* wgsl */ `
			if (${j}u < cnt) {
				let xa = xTile[${j}u * 64u + lane * 2u];
				let xb = xTile[${j}u * 64u + lane * 2u + 1u];
				let sx = dot(xa + xb, vec4<f32>(1.0));
${rm.map(({ k }) => `\t\t\t\tacc_${k}_${j} += dot(lo_${k}, xa) + dot(hi_${k}, xb) + sb_${k}.y * sx;`).join("\n")}
			}`,
		)
		.join("");

	const stores = range(T)
		.flatMap((j) =>
			range(R).map((r) => {
				const value = v.swiglu
					? `silu(subgroupAdd(${acc("a", r, j)})) * subgroupAdd(${acc("b", r, j)})`
					: `subgroupAdd(${acc("a", r, j)})`;
				return `\t{ let s = ${value}; if (lane == 0u && ${j}u < cnt && outRow + ${r}u < d.rows) { Y[(slot * ${T}u + ${j}u) * d.rows + outRow + ${r}u] = s; } }`;
			}),
		)
		.join("\n");

	return /* wgsl */ `enable subgroups;
struct Dims { rows: u32, cols: u32, perSlotInput: u32, maxTokens: u32 }
fn silu(v: f32) -> f32 { return v / (1.0 + exp(-clamp(v, -80.0, 80.0))); }
@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read> SB: array<u32>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<uniform> d: Dims;
@group(0) @binding(5) var<storage, read> slots: array<u32>;
${v.swiglu ? "@group(0) @binding(6) var<storage, read> W2: array<u32>;\n@group(0) @binding(7) var<storage, read> SB2: array<u32>;" : ""}
var<workgroup> xTile: array<vec4<f32>, ${T * 64}>;
@compute @workgroup_size(${LANES}, ${SG}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lane = lid.x;
	let tid = lid.y * ${LANES}u + lane;
	let slot = wg.y;
	let outRow = (wg.x * ${SG}u + lid.y) * ${R}u;
	let sbase = slot * ${T + 2}u;
	let expertBase = slots[sbase] * d.rows;
	let cnt = min(slots[sbase + 1u], ${T}u);
	let wordsPerRow = d.cols >> 3u;
	let groupsPerRow = d.cols >> 6u;
	let vec4PerRow = d.cols >> 2u;
${initAccs}
	for (var k0 = 0u; k0 < d.cols; k0 += 256u) {
		let kLen = min(256u, d.cols - k0);
		let kVec4 = kLen >> 2u;
		let totalVec4 = cnt * kVec4;
		for (var i = tid; i < totalVec4; i += ${wgThreads}u) {
			let tj = i / kVec4;
			let kv = i - tj * kVec4;
			let xRow = select(slots[sbase + 2u + tj], slot * ${T}u + tj, d.perSlotInput != 0u);
			xTile[tj * 64u + kv] = X[xRow * vec4PerRow + (k0 >> 2u) + kv];
		}
		workgroupBarrier();
		let kCol = k0 + lane * 8u;
		if (outRow < d.rows && kCol < d.cols) {${weightLoads}${tokenAccum}
		}
		workgroupBarrier();
	}
${stores}
}`;
}

export function tiledGemmWGSL(v: TiledGemmVariant): string {
	const BM = v.tileM;
	if (BM !== 32 && BM !== 64) throw new RangeError("tileM must be 32 or 64");
	if (v.swiglu && BM === 64 && !v.useF16) {
		throw new RangeError("tileM=64 with swiglu requires useF16 to stay within 32 KiB workgroup memory");
	}
	const wgY = BM / 4; // 8 for BM=32, 16 for BM=64
	const wgThreads = 8 * wgY; // 64 or 128
	const scalar = v.useF16 ? "f16" : "f32";
	const vec4T = `vec4<${scalar}>`;
	const toTile = (expr: string) => (v.useF16 ? `vec4<f16>(${expr})` : expr);
	const mats = v.swiglu ? ["a", "b"] : ["a"];

	const initAccs = mats
		.flatMap((m) => range(4).flatMap((r) => range(4).map((t) => `\tvar c_${m}${r}${t} = 0.0;`)))
		.join("\n");

	const deqLoad = (wBuf: string, sbBuf: string, tileBuf: string) =>
		v.useF16
			? /* wgsl */ `
		for (var i = tid; i < ${BM * 8}u; i += ${wgThreads}u) {
			let r = i >> 3u;
			let wi = i & 7u;
			let gRow = expertBase + min(m0 + r, d.rows - 1u);
			let word = ${wBuf}[gRow * wordsPerRow + (k0 >> 3u) + wi];
			let sb = vec2<f16>(unpack2x16float(${sbBuf}[gRow * groupsPerRow + (k0 >> 6u)]));
			let qLo = vec4<f16>(vec4<u32>(word, word >> 4u, word >> 8u, word >> 12u) & vec4<u32>(15u));
			let qHi = vec4<f16>(vec4<u32>(word >> 16u, word >> 20u, word >> 24u, word >> 28u) & vec4<u32>(15u));
			${tileBuf}[r * ${TILE_STRIDE}u + wi * 2u] = fma(qLo, vec4<f16>(sb.x), vec4<f16>(sb.y));
			${tileBuf}[r * ${TILE_STRIDE}u + wi * 2u + 1u] = fma(qHi, vec4<f16>(sb.x), vec4<f16>(sb.y));
		}`
			: /* wgsl */ `
		for (var i = tid; i < ${BM * 8}u; i += ${wgThreads}u) {
			let r = i >> 3u;
			let wi = i & 7u;
			let gRow = expertBase + min(m0 + r, d.rows - 1u);
			let word = ${wBuf}[gRow * wordsPerRow + (k0 >> 3u) + wi];
			let sb = unpack2x16float(${sbBuf}[gRow * groupsPerRow + (k0 >> 6u)]);
			let qLo = vec4<f32>(vec4<u32>(word, word >> 4u, word >> 8u, word >> 12u) & vec4<u32>(15u));
			let qHi = vec4<f32>(vec4<u32>(word >> 16u, word >> 20u, word >> 24u, word >> 28u) & vec4<u32>(15u));
			${tileBuf}[r * ${TILE_STRIDE}u + wi * 2u] = fma(qLo, vec4<f32>(sb.x), vec4<f32>(sb.y));
			${tileBuf}[r * ${TILE_STRIDE}u + wi * 2u + 1u] = fma(qHi, vec4<f32>(sb.x), vec4<f32>(sb.y));
		}`;

	const initTileF16 = v.useF16
		? mats.flatMap((m) => range(4).flatMap((r) => range(4).map((t) => `\t\tvar t_${m}${r}${t} = 0.0h;`))).join("\n")
		: "";
	const flushTileF16 = v.useF16
		? mats.flatMap((m) => range(4).flatMap((r) => range(4).map((t) => `\t\tc_${m}${r}${t} += f32(t_${m}${r}${t});`))).join("\n")
		: "";

	const fmaBlock = (m: string, tileBuf: string) => /* wgsl */ `
			let ${m}0 = ${tileBuf}[(ty * 4u + 0u) * ${TILE_STRIDE}u + kk];
			let ${m}1 = ${tileBuf}[(ty * 4u + 1u) * ${TILE_STRIDE}u + kk];
			let ${m}2 = ${tileBuf}[(ty * 4u + 2u) * ${TILE_STRIDE}u + kk];
			let ${m}3 = ${tileBuf}[(ty * 4u + 3u) * ${TILE_STRIDE}u + kk];
${range(4)
	.map((r) => `\t\t\t${range(4).map((t) => `${v.useF16 ? "t" : "c"}_${m}${r}${t} += dot(${m}${r}, x${t});`).join(" ")}`)
	.join("\n")}`;

	const stores = range(4)
		.flatMap((r) =>
			range(4).map((t) => {
				const val = v.swiglu ? `silu(c_a${r}${t}) * c_b${r}${t}` : `c_a${r}${t}`;
				return `\t{ let gr = m0 + ty * 4u + ${r}u; let gt = n0 + tx * 4u + ${t}u; if (gr < d.rows && gt < cnt) { Y[(slot * d.maxTokens + gt) * d.rows + gr] = ${val}; } }`;
			}),
		)
		.join("\n");

	return /* wgsl */ `${v.useF16 ? "enable f16;\n" : ""}struct Dims { rows: u32, cols: u32, perSlotInput: u32, maxTokens: u32 }
fn silu(v: f32) -> f32 { return v / (1.0 + exp(-clamp(v, -80.0, 80.0))); }
@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read> SB: array<u32>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<uniform> d: Dims;
@group(0) @binding(5) var<storage, read> slots: array<u32>;
${v.swiglu ? "@group(0) @binding(6) var<storage, read> W2: array<u32>;\n@group(0) @binding(7) var<storage, read> SB2: array<u32>;" : ""}
var<workgroup> wTile: array<${vec4T}, ${BM * TILE_STRIDE}>;
${v.swiglu ? `var<workgroup> wTile2: array<${vec4T}, ${BM * TILE_STRIDE}>;` : ""}
var<workgroup> xTile: array<${vec4T}, ${TILE_N * TILE_STRIDE}>;
@compute @workgroup_size(8, ${wgY}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let tx = lid.x;
	let ty = lid.y;
	let tid = ty * 8u + tx;
	let slot = wg.z;
	let sbase = slot * (d.maxTokens + 2u);
	let cnt = min(slots[sbase + 1u], d.maxTokens);
	let n0 = wg.y * ${TILE_N}u;
	if (n0 >= cnt) { return; }
	let m0 = wg.x * ${BM}u;
	let expertBase = slots[sbase] * d.rows;
	let wordsPerRow = d.cols >> 3u;
	let groupsPerRow = d.cols >> 6u;
	let vec4PerRow = d.cols >> 2u;
${initAccs}
	for (var k0 = 0u; k0 < d.cols; k0 += 64u) {${deqLoad("W", "SB", "wTile")}${v.swiglu ? deqLoad("W2", "SB2", "wTile2") : ""}
		for (var i = tid; i < ${TILE_N * 16}u; i += ${wgThreads}u) {
			let tl = i >> 4u;
			let kv = i & 15u;
			let tj = n0 + tl;
			if (tj < cnt) {
				let xRow = select(slots[sbase + 2u + tj], slot * d.maxTokens + tj, d.perSlotInput != 0u);
				xTile[tl * ${TILE_STRIDE}u + kv] = ${toTile("X[xRow * vec4PerRow + (k0 >> 2u) + kv]")};
			} else {
				xTile[tl * ${TILE_STRIDE}u + kv] = ${vec4T}(0.0);
			}
		}
		workgroupBarrier();
${initTileF16}
		for (var kk = 0u; kk < 16u; kk++) {
			let x0 = xTile[(tx * 4u + 0u) * ${TILE_STRIDE}u + kk];
			let x1 = xTile[(tx * 4u + 1u) * ${TILE_STRIDE}u + kk];
			let x2 = xTile[(tx * 4u + 2u) * ${TILE_STRIDE}u + kk];
			let x3 = xTile[(tx * 4u + 3u) * ${TILE_STRIDE}u + kk];${fmaBlock("a", "wTile")}${v.swiglu ? fmaBlock("b", "wTile2") : ""}
		}
${flushTileF16}
		workgroupBarrier();
	}
${stores}
}`;
}

export const PREFILL_COMBINE_WGSL = /* wgsl */ `
struct CDims { rows: u32, tokens: u32, topk: u32, _pad: u32 }
@group(0) @binding(0) var<storage, read> P: array<f32>;
@group(0) @binding(1) var<storage, read_write> Out: array<f32>;
@group(0) @binding(2) var<storage, read> src: array<u32>;
@group(0) @binding(3) var<storage, read> gates: array<f32>;
@group(0) @binding(4) var<uniform> c: CDims;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	if (gid.x >= c.rows * c.tokens) { return; }
	let t = gid.x / c.rows;
	let n = gid.x % c.rows;
	var s = Out[gid.x];
	for (var i = 0u; i < c.topk; i++) {
		let k = t * c.topk + i;
		s += gates[k] * P[src[k] * c.rows + n];
	}
	Out[gid.x] = s;
}`;

function makeLayout(device: GPUDevice, count: number, writable: number[], uniformAt: number): GPUPipelineLayout {
	const entries: GPUBindGroupLayoutEntry[] = range(count).map((binding) => ({
		binding,
		visibility: GPUShaderStage.COMPUTE,
		buffer: { type: binding === uniformAt ? "uniform" : writable.includes(binding) ? "storage" : "read-only-storage" },
	}));
	return device.createPipelineLayout({ bindGroupLayouts: [device.createBindGroupLayout({ entries })] });
}

export function createStagedVerifyPipeline(device: GPUDevice, v: StagedVerifyVariant): GPUComputePipeline {
	const module = device.createShaderModule({ code: stagedVerifyWGSL(v) });
	return device.createComputePipeline({ layout: makeLayout(device, v.swiglu ? 8 : 6, [3], 4), compute: { module, entryPoint: "main" } });
}

export function createTiledGemmPipeline(device: GPUDevice, v: TiledGemmVariant): GPUComputePipeline {
	const module = device.createShaderModule({ code: tiledGemmWGSL(v) });
	return device.createComputePipeline({ layout: makeLayout(device, v.swiglu ? 8 : 6, [3], 4), compute: { module, entryPoint: "main" } });
}

export function createPrefillCombinePipeline(device: GPUDevice): GPUComputePipeline {
	const module = device.createShaderModule({ code: PREFILL_COMBINE_WGSL });
	return device.createComputePipeline({ layout: makeLayout(device, 5, [1], 4), compute: { module, entryPoint: "main" } });
}

/**
 * Build an MoE expert-union slot table and combine map for T tokens.
 * When `maxSlotTokens < tokens`, any expert assigned more than `maxSlotTokens` tokens is split across
 * consecutive slots so small-slot bandwidth kernels (e.g., stagedVerify with BK=1024 at cap 12) can
 * serve sparse MoE prefill at arbitrary batch size T without padding to BN=32.
 */
export function buildPrefillRouting(tokens: number, routes: number[][], gates: number[][], maxSlotTokens = tokens) {
	if (!Number.isSafeInteger(tokens) || routes.length !== tokens || gates.length !== tokens || tokens < 1) throw new RangeError("routes/gates length must match tokens >= 1");
	if (!Number.isInteger(maxSlotTokens) || maxSlotTokens < 1) throw new RangeError("maxSlotTokens must be >= 1");
	const topk = routes[0]!.length;
	const byExpert = new Map<number, { t: number; i: number }[]>();
	routes.forEach((r, t) => {
		const gateRow = gates[t]!;
		if (r.length !== topk || gateRow.length !== topk || !gateRow.every(Number.isFinite)) {
			throw new RangeError("Every token needs the same number of experts and finite gates");
		}
		r.forEach((e, i) => {
			if (!Number.isInteger(e) || e < 0 || e > 0xffffffff) throw new RangeError("Expert IDs must be u32");
			let list = byExpert.get(e);
			if (!list) { list = []; byExpert.set(e, list); }
			list.push({ t, i });
		});
	});
	const experts = [...byExpert.keys()].sort((a, b) => a - b);
	const slotsMeta: { expert: number; items: { t: number; i: number }[] }[] = [];
	for (const e of experts) {
		const items = byExpert.get(e)!;
		for (let off = 0; off < items.length; off += maxSlotTokens) {
			slotsMeta.push({ expert: e, items: items.slice(off, off + maxSlotTokens) });
		}
	}
	const S = slotStride(maxSlotTokens);
	const table = new Uint32Array(slotsMeta.length * S);
	const src = new Uint32Array(tokens * topk);
	const gateArr = new Float32Array(tokens * topk);
	slotsMeta.forEach((sm, u) => {
		table[u * S] = sm.expert;
		table[u * S + 1] = sm.items.length;
		sm.items.forEach(({ t, i }, j) => {
			table[u * S + 2 + j] = t;
			src[t * topk + i] = u * maxSlotTokens + j;
			gateArr[t * topk + i] = gates[t]![i]!;
		});
	});
	return { experts, slotCount: slotsMeta.length, maxSlotTokens, table, src, gates: gateArr, topk };
}

/** Single-slot table for a dense matrix across all T tokens. */
export function densePrefillSlots(tokens: number): Uint32Array {
	const s = new Uint32Array(slotStride(tokens));
	s[0] = 0;
	s[1] = tokens;
	for (let j = 0; j < tokens; j++) s[2 + j] = j;
	return s;
}
