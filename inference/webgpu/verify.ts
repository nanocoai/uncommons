// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Multi-token Q4G64 kernels for speculative verification: the target model checks T = K+1 positions
// (last committed token + K drafts) in one pass, so each weight is read once for all T tokens.
// Weight layout and the XSum trick are the same as kernels.ts / q4.ts.
//
// The work is described by a slot table. A slot is one weight matrix (a dense matrix, or one MoE
// expert of a stacked tensor) plus the tokens that use it:
//   slots[u*S + 0] = expert id (row offset = id * rows), slots[u*S + 1] = token count c,
//   slots[u*S + 2 + j] = token index of the slot's j-th token (j < c),  S = T + 2.
// Output row for (slot u, j) is u*T + j. Input row is the token index (shared input, e.g. hidden state
// into gate/up), or u*T + j with `perSlotInput` (e.g. the expert's own SwiGLU output into down).
// `swiglu` reads a second matrix (bindings 7/8) and writes silu(W·x) * (W2·x).
// combine: Out[t] += Σ_i gates[t*topk+i] · P[src[t*topk+i]] sums the expert outputs per token.
// A workgroup is 32 lanes × 4 row-blocks, R rows per row-block; slot = workgroup_id.y.
// Subgroup reductions only (32-lane subgroups, see subgroupsUsable in kernels.ts).
//
// int8Input (opt-in, changes numerics): inputs are first quantized per 32 values to int8 with one f32 scale
// (QUANTIZE_X8_WGSL, like llama.cpp's Q8 activations), and each 4-bit weight word meets its 8 inputs in two
// dot4I8Packed calls. Input loads drop from 128 to 32 bytes per 32 weights per token. Decode and verify must
// then share this kernel so greedy outputs stay identical.

export interface BatchVariant {
	/** Tokens per verify step, 1..9 (K = T - 1 drafts). */
	tokens: number;
	/** Rows per 32-lane row-block (1, 2 or 4). */
	rowsPerLane: 1 | 2 | 4;
	swiglu: boolean;
	/** Read int8-quantized inputs (Xq/XD from QUANTIZE_X8_WGSL) instead of f32 X/XSum. */
	int8Input?: boolean;
}

const LANES = 32;
const BLOCKS = 4;
const range = (n: number) => Array.from({ length: n }, (_, i) => i);

export const slotStride = (tokens: number) => tokens + 2;
export const batchWorkgroupsFor = (rows: number, v: Pick<BatchVariant, "rowsPerLane">) => Math.ceil(rows / (BLOCKS * v.rowsPerLane));

export function batchMatVecWGSL(v: BatchVariant): string {
	const T = v.tokens;
	const R = v.rowsPerLane;
	if (!Number.isInteger(T) || T < 1 || T > 9) throw new RangeError("tokens must be 1..9");
	const mats = v.swiglu ? ["a", "b"] : ["a"];
	const acc = (m: string, r: number, j: number) => `acc_${m}${r}_${j}`;
	const rm = range(R).flatMap((r) => mats.map((m) => `${m}${r}`));
	const words = range(4).map((c) => /* wgsl */ `
			{
${rm.map((k) => `			let lo_${k} = sb_${k}.x * vec4<f32>(vec4<u32>(w_${k}[${c}], w_${k}[${c}] >> 4u, w_${k}[${c}] >> 8u, w_${k}[${c}] >> 12u) & vec4<u32>(15u));
			let hi_${k} = sb_${k}.x * vec4<f32>(vec4<u32>(w_${k}[${c}] >> 16u, w_${k}[${c}] >> 20u, w_${k}[${c}] >> 24u, w_${k}[${c}] >> 28u) & vec4<u32>(15u));`).join("\n")}
${range(T).map((j) => `			if (${j}u < cnt) {
				let xa = X[(xrow${j} + idx) * 8u + ${2 * c}u]; let xb = X[(xrow${j} + idx) * 8u + ${2 * c + 1}u];
${rm.map((k) => `				acc_${k}_${j} += dot(lo_${k}, xa) + dot(hi_${k}, xb);`).join("\n")}
			}`).join("\n")}
			}`).join("");
	const sums = range(T).map((j) => `
			if (${j}u < cnt) { let xs = XSum[xrow${j} + idx];
${rm.map((k) => `				acc_${k}_${j} += sb_${k}.y * xs;`).join("\n")}
			}`).join("");
	const q8 = range(T).map((j) => /* wgsl */ `
			if (${j}u < cnt) {
				let qa = Xq[(xrow${j} + idx) * 2u]; let qb = Xq[(xrow${j} + idx) * 2u + 1u];
				let ds = XD[xrow${j} + idx];
${rm.map((k) => `				acc_${k}_${j} += sb_${k}.x * ds.x * f32(dot4I8Packed(w_${k}.x & M, qa.x) + dot4I8Packed((w_${k}.x >> 4u) & M, qa.y) + dot4I8Packed(w_${k}.y & M, qa.z) + dot4I8Packed((w_${k}.y >> 4u) & M, qa.w)
					+ dot4I8Packed(w_${k}.z & M, qb.x) + dot4I8Packed((w_${k}.z >> 4u) & M, qb.y) + dot4I8Packed(w_${k}.w & M, qb.z) + dot4I8Packed((w_${k}.w >> 4u) & M, qb.w)) + sb_${k}.y * ds.y;`).join("\n")}
			}`).join("");
	const body = v.int8Input ? q8 : words + sums;
	const inputs = v.int8Input
		? "@group(0) @binding(2) var<storage, read> Xq: array<vec4<u32>>;\n@group(0) @binding(3) var<storage, read> XD: array<vec2<f32>>;\nconst M = 0x0F0F0F0Fu;"
		: "@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;\n@group(0) @binding(3) var<storage, read> XSum: array<f32>;";
	const loads = range(R).flatMap((r) => mats.map((m) => {
		const [w, sb] = m === "a" ? ["W", "SB"] : ["W2", "SB2"];
		return /* wgsl */ `
			let row${m}${r} = base + min(outRow + ${r}u, d.rows - 1u);
			let w_${m}${r} = ${w}[row${m}${r} * d.vec4PerRow + idx];
			let sb_${m}${r} = unpack2x16float(${sb}[row${m}${r} * d.groupsPerRow + (idx >> 1u)]);`;
	})).join("");
	const store = range(T).flatMap((j) => range(R).map((r) => {
		const value = v.swiglu
			? `silu(subgroupAdd(${acc("a", r, j)})) * subgroupAdd(${acc("b", r, j)})`
			: `subgroupAdd(${acc("a", r, j)})`;
		return /* wgsl */ `
	{ let s = ${value}; if (lane == 0u && ${j}u < cnt && outRow + ${r}u < d.rows) { Y[(slot * ${T}u + ${j}u) * d.rows + outRow + ${r}u] = s; } }`;
	})).join("");
	return /* wgsl */ `enable subgroups;
struct Dims { rows: u32, vec4PerRow: u32, groupsPerRow: u32, perSlotInput: u32 }
fn silu(v: f32) -> f32 { return v / (1.0 + exp(-v)); }
@group(0) @binding(0) var<storage, read> W: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> SB: array<u32>;
${inputs}
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
@group(0) @binding(5) var<uniform> d: Dims;
@group(0) @binding(6) var<storage, read> slots: array<u32>;
${v.swiglu ? "@group(0) @binding(7) var<storage, read> W2: array<vec4<u32>>;\n@group(0) @binding(8) var<storage, read> SB2: array<u32>;" : ""}
@compute @workgroup_size(${LANES}, ${BLOCKS}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lane = lid.x;
	let slot = wg.y;
	let outRow = (wg.x * ${BLOCKS}u + lid.y) * ${R}u;
	let sbase = slot * ${T + 2}u;
	let base = slots[sbase] * d.rows;
	let cnt = slots[sbase + 1u];
${range(T).map((j) => `	let xrow${j} = select(slots[sbase + ${2 + j}u], slot * ${T}u + ${j}u, d.perSlotInput != 0u) * d.vec4PerRow;`).join("\n")}
${range(R).flatMap((r) => range(T).flatMap((j) => mats.map((m) => `	var ${acc(m, r, j)} = 0.0;`))).join("\n")}
	// Rows past the end and tokens past cnt skip work but still reach the subgroup reductions.
	if (outRow < d.rows) {
		for (var idx = lane; idx < d.vec4PerRow; idx += ${LANES}u) {${loads}${body}
		}
	}${store}
}`;
}

/**
 * Per 32 inputs: d = max|x| / 127, q = round(x / d) as int8, XD = (d, Σx). The 8 words of a group are ordered
 * so word 2c holds inputs 8c, 8c+2, 8c+4, 8c+6 and word 2c+1 the odd ones, matching (w & M) and ((w >> 4) & M).
 */
export const QUANTIZE_X8_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read_write> Xq: array<u32>;
@group(0) @binding(2) var<storage, read_write> XD: array<vec2<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let g = gid.x;
	if (g >= arrayLength(&XD)) { return; }
	var amax = 0.0;
	var sum = 0.0;
	for (var i = 0u; i < 32u; i++) { let v = X[g * 32u + i]; amax = max(amax, abs(v)); sum += v; }
	let dq = amax / 127.0;
	let inv = select(0.0, 1.0 / dq, dq > 0.0);
	for (var c = 0u; c < 4u; c++) {
		var even = 0u;
		var odd = 0u;
		for (var t = 0u; t < 4u; t++) {
			let base = g * 32u + c * 8u + 2u * t;
			even |= (u32(i32(round(X[base] * inv))) & 0xFFu) << (8u * t);
			odd |= (u32(i32(round(X[base + 1u] * inv))) & 0xFFu) << (8u * t);
		}
		Xq[g * 8u + 2u * c] = even;
		Xq[g * 8u + 2u * c + 1u] = odd;
	}
	XD[g] = vec2<f32>(dq, sum);
}`;

export const COMBINE_WGSL = /* wgsl */ `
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

function layout(device: GPUDevice, count: number, writable: number[], uniformAt: number): GPUPipelineLayout {
	const entries: GPUBindGroupLayoutEntry[] = range(count).map((binding) => ({
		binding,
		visibility: GPUShaderStage.COMPUTE,
		buffer: { type: binding === uniformAt ? "uniform" : writable.includes(binding) ? "storage" : "read-only-storage" },
	}));
	return device.createPipelineLayout({ bindGroupLayouts: [device.createBindGroupLayout({ entries })] });
}

export function createBatchMatVecPipeline(device: GPUDevice, v: BatchVariant): GPUComputePipeline {
	const module = device.createShaderModule({ code: batchMatVecWGSL(v) });
	return device.createComputePipeline({ layout: layout(device, v.swiglu ? 9 : 7, [4], 5), compute: { module, entryPoint: "main" } });
}

export function createQuantizeX8Pipeline(device: GPUDevice): GPUComputePipeline {
	const module = device.createShaderModule({ code: QUANTIZE_X8_WGSL });
	return device.createComputePipeline({ layout: layout(device, 3, [1, 2], -1), compute: { module, entryPoint: "main" } });
}

export function createCombinePipeline(device: GPUDevice): GPUComputePipeline {
	const module = device.createShaderModule({ code: COMBINE_WGSL });
	return device.createComputePipeline({ layout: layout(device, 5, [1], 4), compute: { module, entryPoint: "main" } });
}

/** Uniform for a rows × cols matrix (cols % 64 === 0). */
export function batchDims(rows: number, cols: number, perSlotInput: boolean): Uint32Array {
	if (cols % 64 !== 0) throw new RangeError("cols must be a multiple of 64");
	return new Uint32Array([rows, cols / 32, cols / 64, perSlotInput ? 1 : 0]);
}

/**
 * Routing for T tokens (routes[t] = that token's top-k expert ids, gates[t] its gate weights) as
 * a slot table over the union of experts, plus the combine map back to tokens.
 */
export function buildRouting(tokens: number, routes: number[][], gates: number[][]) {
	const S = slotStride(tokens);
	const experts = [...new Set(routes.flat())].sort((a, b) => a - b);
	const slotOf = new Map(experts.map((e, u) => [e, u]));
	const table = new Uint32Array(experts.length * S);
	const topk = routes[0]!.length;
	const src = new Uint32Array(tokens * topk);
	const gateArr = new Float32Array(tokens * topk);
	experts.forEach((e, u) => { table[u * S] = e; });
	routes.forEach((r, t) => r.forEach((e, i) => {
		const u = slotOf.get(e)!;
		const j = table[u * S + 1]!++;
		table[u * S + 2 + j] = t;
		src[t * topk + i] = u * tokens + j;
		gateArr[t * topk + i] = gates[t]![i]!;
	}));
	return { experts, table, src, gates: gateArr, topk };
}

/** Slot table for a dense matrix: one slot holding all T tokens. */
export function denseSlots(tokens: number): Uint32Array {
	const s = new Uint32Array(slotStride(tokens));
	s[1] = tokens;
	for (let j = 0; j < tokens; j++) s[2 + j] = j;
	return s;
}
