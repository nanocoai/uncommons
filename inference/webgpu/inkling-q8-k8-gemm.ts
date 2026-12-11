// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Single-Read Batched K = 1..8 Q8_G64 Dense & 200K LM-Head GEMM for Inkling 2 Mini.
//
// Directly solves the K=8 speculative-verify bottleneck where tileK=4 streams every weight from
// DRAM twice (~0.70-0.85x vs BF16) and shared-memory barrier kernels stall on small dense layers:
//   - Consumes landed `inkling-dense-quant.ts` (`QUANTIZE_BF16_TO_Q8_G64_WGSL`) Q8Data + Q8Meta buffers
//     with zero repacking. Q8 saves ~1.04 GB of weight storage only when replacing BF16.
//   - Zero-barrier, zero-shared-memory `vec2<u32>` 8-byte coalesced Q8 streaming (4 groups = 256 cols
//     per iteration -> 9 iterations for H=2304, 12 for WO=3072) with split `pk.x`/`pk.y` weight unpack
//     to halve peak live weight registers.
//   - Three composable single-read schedules (all 8 output rows/WG, 0 barriers, 0 B shared memory):
//     * `mode="r2"` (`workgroup_size(32, 4, 1)`): 2 rows/subgroup, 2x X reuse + split `pk.x`/`pk.y`
//       weight unpack; default for `mode="auto"`; performance is adapter and workload dependent.
//     * `mode="ksplit"` (`workgroup_size(32, 8, 1)`): 4 subgroup-pairs sharing 2 rows in L1 while
//       splitting tokens 0..3 / 4..K-1 (<= 8 accs/thread + 2x X reuse).
//     * `mode="r1"` (`workgroup_size(32, 8, 1)`): 1 row/subgroup, <= 8 accs + 4 weight floats.
//   - Supports rowOffset, outOffset, outStride, xTokenOffset, yTokenOffset, residual add, and
//     final logit softcap (30.0) without WebGPU 256-byte storage-offset alignment traps.
//   - Every WGSL shader uses 4 storage buffers per stage (well within WebGPU's default limit of 8).

import {
	DENSE_QUANT_GROUP,
	dequantizeQ8G64Cpu,
	validateDenseShape,
} from "./inkling-dense-quant.ts";

export const Q8_K8_MAX_K = 8;
export const Q8_K8_ROWS_PER_WG = 8;

export type Q8K8Epilogue = "store" | "add" | "softcap";
export type Q8K8ScheduleMode = "auto" | "r2" | "r1" | "ksplit";
export type Q8K8ResolvedMode = "r2" | "r1" | "ksplit";

export interface Q8K8GemmParamsOpts {
	rowOffset?: number;
	outOffset?: number;
	outStride?: number;
	xTokenOffset?: number;
	yTokenOffset?: number;
	softcap?: number;
}

function validK(K: number): void {
	if (!Number.isSafeInteger(K) || K < 1 || K > Q8_K8_MAX_K) throw new RangeError("K must be in 1..8");
}
function validEpilogue(epilogue: Q8K8Epilogue): void {
	if (!["store", "add", "softcap"].includes(epilogue)) throw new RangeError("Unknown epilogue");
}
function layoutFor(rows: number, cols: number, K: number, opts: Q8K8GemmParamsOpts): Required<Q8K8GemmParamsOpts> {
	validateDenseShape(rows, cols);
	validK(K);
	const rowOffset = opts.rowOffset ?? 0, outOffset = opts.outOffset ?? 0;
	const outStride = opts.outStride ?? outOffset + rows;
	const xTokenOffset = opts.xTokenOffset ?? 0, yTokenOffset = opts.yTokenOffset ?? 0;
	for (const [name, value] of Object.entries({rowOffset,outOffset,outStride,xTokenOffset,yTokenOffset})) {
		if (!Number.isSafeInteger(value) || value < 0 || value > 0xffffffff) throw new RangeError(`${name} exceeds u32 bounds`);
	}
	if (outStride < outOffset + rows) throw new RangeError("Output stride does not cover rows");
	if ((rowOffset + rows) * cols > 0x100000000 || (xTokenOffset + K) * cols > 0x100000000 ||
		(yTokenOffset + K) * outStride > 0x100000000) throw new RangeError("Tensor span exceeds u32 indices");
	const rawCap = opts.softcap ?? 0, softcap = Math.fround(rawCap);
	if (!Number.isFinite(rawCap) || rawCap < 0 || !Number.isFinite(softcap) || (rawCap > 0 && softcap === 0))
		throw new RangeError("softcap must be a nonnegative representable finite f32");
	return {rowOffset,outOffset,outStride,xTokenOffset,yTokenOffset,softcap};
}

/**
 * 32-byte uniform buffer for `q8K8GemmWGSL`:
 * `[rows, cols, rowOffset, outOffset, outStride, xTokenOffset, yTokenOffset, softcapF32]`.
 */
export function q8K8GemmParams(
	rows: number,
	cols: number,
	K: number,
	opts: Q8K8GemmParamsOpts = {},
): ArrayBuffer {
	const {rowOffset,outOffset,outStride,xTokenOffset,yTokenOffset,softcap} = layoutFor(rows,cols,K,opts);

	const ab = new ArrayBuffer(32);
	new Uint32Array(ab, 0, 7).set([rows, cols, rowOffset, outOffset, outStride, xTokenOffset, yTokenOffset]);
	new Float32Array(ab, 28, 1)[0] = softcap;
	return ab;
}

export function resolveQ8K8Mode(K: number, mode: Q8K8ScheduleMode = "auto"): Q8K8ResolvedMode {
	validK(K);
	if (!["auto", "r2", "r1", "ksplit"].includes(mode)) throw new RangeError("Unknown schedule mode");
	if (mode === "r2" || mode === "r1") return mode;
	if (mode === "ksplit") return K > 4 ? "ksplit" : "r2";
	return "r2";
}

export function q8K8Workgroups(rows: number): number {
	if (!Number.isSafeInteger(rows) || rows < 1) throw new RangeError("rows must be >= 1");
	const wg = Math.ceil(rows / Q8_K8_ROWS_PER_WG);
	if (wg > 65535) throw new RangeError(`Workgroup count ${wg} exceeds WebGPU 65535 limit`);
	return wg;
}

function writeExprFor(epilogue: Q8K8Epilogue, idx: string, val: string): string {
	if (epilogue === "add") return `Y[${idx}] = Y[${idx}] + ${val};`;
	if (epilogue === "softcap") {
		return `let v = ${val}; Y[${idx}] = select(v, p.softcap * tanh(clamp(v / p.softcap, -20.0, 20.0)), p.softcap > 0.0);`;
	}
	return `Y[${idx}] = ${val};`;
}

/**
 * Generates zero-barrier, zero-shared-memory single-read Q8_G64 batched GEMM WGSL for K = 1..8.
 * All three modes (`r2`, `r1`, `ksplit`) produce 8 output rows per workgroup (`<= 25,008` WGs for
 * Inkling 2 Mini's 200,058-row `lm_head`) and use 4 storage buffers (`Q8Data`, `Q8Meta`, `X`, `Y`).
 */
export function q8K8GemmWGSL(
	K: number,
	epilogue: Q8K8Epilogue = "store",
	mode: Q8K8ScheduleMode = "auto",
): string {
	validEpilogue(epilogue);
	const resolved = resolveQ8K8Mode(K, mode);

	const header = /* wgsl */ `enable subgroups;
struct Q8K8Params {
	rows: u32,
	cols: u32,
	rowOffset: u32,
	outOffset: u32,
	outStride: u32,
	xTokenOffset: u32,
	yTokenOffset: u32,
	softcap: f32,
}
@group(0) @binding(0) var<uniform> p: Q8K8Params;
@group(0) @binding(1) var<storage, read> Q8Data: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> Q8Meta: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;`;

	if (resolved === "r1") {
		// 8 subgroups x 1 row = 8 rows/WG; <= 8 accumulators + 4 live weight floats (compiler register spills are not measured)
		const ks = Array.from({ length: K }, (_, i) => i);
		const decls = ks.map((k) => `\tvar a_${k} = 0.0;`).join("\n");
		const dotsA = ks
			.map((k) => `\t\t\ta_${k} += dot(w0, X[(p.xTokenOffset + ${k}u) * cols4 + c4]);`)
			.join("\n");
		const dotsB = ks
			.map((k) => `\t\t\ta_${k} += dot(w0, X[(p.xTokenOffset + ${k}u) * cols4 + c4 + 1u]);`)
			.join("\n");
		const stores = ks
			.map((k) => {
				const idx0 = `(p.yTokenOffset + ${k}u) * p.outStride + p.outOffset + r0`;
				return `\t{
		let s0 = subgroupAdd(a_${k});
		if (lane == 0u && v0) { ${writeExprFor(epilogue, idx0, "s0")} }
	}`;
			})
			.join("\n");

		return `${header}

@compute @workgroup_size(32, 8, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lane = lid.x;
	let sg = lid.y;
	let r0 = wg.x * 8u + sg;
	let v0 = r0 < p.rows;
	let rc0 = p.rowOffset + min(r0, p.rows - 1u);
	let groupsPerRow = p.cols >> 6u;
	let cols4 = p.cols >> 2u;
	let mBase0 = rc0 * groupsPerRow;

	let grpInTile = lane >> 3u;
	let posInGrp = lane & 7u;
${decls}
	for (var g = grpInTile; g < groupsPerRow; g += 4u) {
		let c4 = g * 16u + posInGrp * 2u;
		let sb0 = unpack2x16float(Q8Meta[mBase0 + g]);
		let pk0 = Q8Data[(mBase0 + g) * 8u + posInGrp];
		{
			let w0 = unpack4x8unorm(pk0.x) * sb0.x + vec4<f32>(sb0.y);
${dotsA}
		}
		{
			let w0 = unpack4x8unorm(pk0.y) * sb0.x + vec4<f32>(sb0.y);
${dotsB}
		}
	}
${stores}
}`;
	}

	if (resolved === "ksplit") {
		const kLo = 4;
		const kHi = K - 4; // 1..4
		const slots = Array.from({ length: 4 }, (_, i) => i);
		const decls = slots.map((i) => `\tvar a0_${i} = 0.0; var a1_${i} = 0.0;`).join("\n");
		const mkHalfDots = (count: number, cExpr: string) =>
			Array.from({ length: count }, (_, i) =>
				`\t\t\t{ let xv = X[(kBase + ${i}u) * cols4 + ${cExpr}]; a0_${i} += dot(w0, xv); a1_${i} += dot(w1, xv); }`,
			).join("\n");
		const dotBlock = (cExpr: string) =>
			kHi === 4
				? mkHalfDots(4, cExpr)
				: `\t\t\tif (half == 0u) {\n${mkHalfDots(kLo, cExpr)}\n\t\t\t} else {\n${mkHalfDots(kHi, cExpr)}\n\t\t\t}`;
		const stores = slots
			.map((i) => {
				const guard = i < kHi ? "" : " && half == 0u";
				const idx0 = `(yBase + ${i}u) * p.outStride + p.outOffset + r0`;
				const idx1 = `(yBase + ${i}u) * p.outStride + p.outOffset + r1`;
				return `\t{
		let s0 = subgroupAdd(a0_${i});
		let s1 = subgroupAdd(a1_${i});
		if (lane == 0u${guard}) {
			if (v0) { ${writeExprFor(epilogue, idx0, "s0")} }
			if (v1) { ${writeExprFor(epilogue, idx1, "s1")} }
		}
	}`;
			})
			.join("\n");

		return `${header}

@compute @workgroup_size(32, 8, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lane = lid.x;
	let pair = lid.y >> 1u;
	let half = lid.y & 1u;
	let r0 = wg.x * 8u + pair * 2u;
	let r1 = r0 + 1u;
	let v0 = r0 < p.rows;
	let v1 = r1 < p.rows;
	let rc0 = p.rowOffset + min(r0, p.rows - 1u);
	let rc1 = p.rowOffset + min(r1, p.rows - 1u);
	let groupsPerRow = p.cols >> 6u;
	let cols4 = p.cols >> 2u;
	let mBase0 = rc0 * groupsPerRow;
	let mBase1 = rc1 * groupsPerRow;
	let kBase = p.xTokenOffset + half * 4u;
	let yBase = p.yTokenOffset + half * 4u;

	let grpInTile = lane >> 3u;
	let posInGrp = lane & 7u;
${decls}
	for (var g = grpInTile; g < groupsPerRow; g += 4u) {
		let c4 = g * 16u + posInGrp * 2u;
		let sb0 = unpack2x16float(Q8Meta[mBase0 + g]);
		let sb1 = unpack2x16float(Q8Meta[mBase1 + g]);
		let pk0 = Q8Data[(mBase0 + g) * 8u + posInGrp];
		let pk1 = Q8Data[(mBase1 + g) * 8u + posInGrp];
		{
			let w0 = unpack4x8unorm(pk0.x) * sb0.x + vec4<f32>(sb0.y);
			let w1 = unpack4x8unorm(pk1.x) * sb1.x + vec4<f32>(sb1.y);
${dotBlock("c4")}
		}
		{
			let w0 = unpack4x8unorm(pk0.y) * sb0.x + vec4<f32>(sb0.y);
			let w1 = unpack4x8unorm(pk1.y) * sb1.x + vec4<f32>(sb1.y);
${dotBlock("c4 + 1u")}
		}
	}
${stores}
}`;
	}

	// mode === "r2": 4 subgroups x 2 rows = 8 rows/WG
	const ks = Array.from({ length: K }, (_, i) => i);
	const decls = ks.map((k) => `\tvar a0_${k} = 0.0; var a1_${k} = 0.0;`).join("\n");
	const dotsA = ks
		.map((k) => `\t\t\t{ let xv = X[(p.xTokenOffset + ${k}u) * cols4 + c4]; a0_${k} += dot(w0, xv); a1_${k} += dot(w1, xv); }`)
		.join("\n");
	const dotsB = ks
		.map(
			(k) =>
				`\t\t\t{ let xv = X[(p.xTokenOffset + ${k}u) * cols4 + c4 + 1u]; a0_${k} += dot(w0, xv); a1_${k} += dot(w1, xv); }`,
		)
		.join("\n");
	const stores = ks
		.map((k) => {
			const idx0 = `(p.yTokenOffset + ${k}u) * p.outStride + p.outOffset + r0`;
			const idx1 = `(p.yTokenOffset + ${k}u) * p.outStride + p.outOffset + r1`;
			return `\t{
		let s0 = subgroupAdd(a0_${k});
		let s1 = subgroupAdd(a1_${k});
		if (lane == 0u) {
			if (v0) { ${writeExprFor(epilogue, idx0, "s0")} }
			if (v1) { ${writeExprFor(epilogue, idx1, "s1")} }
		}
	}`;
		})
		.join("\n");

	return `${header}

@compute @workgroup_size(32, 4, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lane = lid.x;
	let sg = lid.y;
	let r0 = wg.x * 8u + sg * 2u;
	let r1 = r0 + 1u;
	let v0 = r0 < p.rows;
	let v1 = r1 < p.rows;
	let rc0 = p.rowOffset + min(r0, p.rows - 1u);
	let rc1 = p.rowOffset + min(r1, p.rows - 1u);
	let groupsPerRow = p.cols >> 6u;
	let cols4 = p.cols >> 2u;
	let mBase0 = rc0 * groupsPerRow;
	let mBase1 = rc1 * groupsPerRow;

	let grpInTile = lane >> 3u;
	let posInGrp = lane & 7u;
${decls}
	for (var g = grpInTile; g < groupsPerRow; g += 4u) {
		let c4 = g * 16u + posInGrp * 2u;
		let sb0 = unpack2x16float(Q8Meta[mBase0 + g]);
		let sb1 = unpack2x16float(Q8Meta[mBase1 + g]);
		let pk0 = Q8Data[(mBase0 + g) * 8u + posInGrp];
		let pk1 = Q8Data[(mBase1 + g) * 8u + posInGrp];
		{
			let w0 = unpack4x8unorm(pk0.x) * sb0.x + vec4<f32>(sb0.y);
			let w1 = unpack4x8unorm(pk1.x) * sb1.x + vec4<f32>(sb1.y);
${dotsA}
		}
		{
			let w0 = unpack4x8unorm(pk0.y) * sb0.x + vec4<f32>(sb0.y);
			let w1 = unpack4x8unorm(pk1.y) * sb1.x + vec4<f32>(sb1.y);
${dotsB}
		}
	}
${stores}
}`;
}

/** Exact CPU reference for `q8K8GemmWGSL` over `[K, cols]` input X and quantized Q8_G64 weights. */
export function referenceQ8K8Gemm(
	q8Data: Uint32Array,
	q8Meta: Uint32Array,
	x: Float32Array,
	rows: number,
	cols: number,
	K: number,
	epilogue: Q8K8Epilogue = "store",
	opts: Q8K8GemmParamsOpts = {},
	initialY?: Float32Array,
): Float32Array {
	const {rowOffset,outOffset,outStride,xTokenOffset,yTokenOffset,softcap} = layoutFor(rows,cols,K,opts);
	validEpilogue(epilogue);
	const groupsPerRow = cols / DENSE_QUANT_GROUP;
	if (q8Data.length < (rowOffset+rows)*cols/4 || q8Meta.length < (rowOffset+rows)*groupsPerRow ||
		x.length < (xTokenOffset+K)*cols || (initialY && initialY.length < (yTokenOffset+K)*outStride))
		throw new RangeError("Tensor does not cover the requested layout");
	const wF32 = dequantizeQ8G64Cpu({rows,cols,
		data:q8Data.subarray(rowOffset*cols/4,(rowOffset+rows)*cols/4),
		meta:q8Meta.subarray(rowOffset*groupsPerRow,(rowOffset+rows)*groupsPerRow)});
	const out = initialY ? new Float32Array(initialY) : new Float32Array((yTokenOffset + K) * outStride);
	for (let k = 0; k < K; k++) {
		const xBase = (xTokenOffset + k) * cols;
		const yBase = (yTokenOffset + k) * outStride + outOffset;
		for (let r = 0; r < rows; r++) {
			const wBase = r * cols;
			let acc = 0;
			for (let c = 0; c < cols; c++) acc += wF32[wBase + c]! * x[xBase + c]!;
			if (epilogue === "add") {
				out[yBase + r] = out[yBase + r]! + acc;
			} else if (epilogue === "softcap" && softcap > 0) {
				out[yBase + r] = softcap * Math.tanh(Math.max(-20, Math.min(20, acc / softcap)));
			} else {
				out[yBase + r] = acc;
			}
		}
	}
	return out;
}

export interface Q8K8PipelineCache {
	get(K: number, epilogue?: Q8K8Epilogue, mode?: Q8K8ScheduleMode): GPUComputePipeline;
}

export function createQ8K8PipelineCache(device: GPUDevice): Q8K8PipelineCache {
	const cache = new Map<string, GPUComputePipeline>();
	return {
		get(K: number, epilogue: Q8K8Epilogue = "store", mode: Q8K8ScheduleMode = "auto"): GPUComputePipeline {
			const resolved = resolveQ8K8Mode(K, mode);
			const key = `${K}:${epilogue}:${resolved}`;
			const hit = cache.get(key);
			if (hit) return hit;
			const pipe = device.createComputePipeline({
				layout: "auto",
				compute: {
					module: device.createShaderModule({ code: q8K8GemmWGSL(K, epilogue, resolved) }),
					entryPoint: "main",
				},
			});
			cache.set(key, pipe);
			return pipe;
		},
	};
}
