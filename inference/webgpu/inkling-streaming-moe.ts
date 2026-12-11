// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/webgpu/inkling-streaming-moe.ts
//
// High-occupancy vec4 streaming K=1 MoE expert kernels for Inkling 2 Mini (H=2304, I=1152, E=128, topK=8)
// supporting ALL THREE expert weight formats with zero repacking:
//   - "nvfp4" : Raw safetensors FP4 E2M1 + FP8 E4M3fn block-16 scales + f32 per-expert scale (44/48 visits)
//   - "mxfp8" : Raw safetensors FP8 E4M3fn + OCP MX UE8M0 block-32 scales (4/48 visits)
//   - "q3"    : Planar Q3_G64 sym-MSE (Lo vec4/vec2 + Hi vec2/u32 + f16 Sc, compatible with inkling-q3-kstep-moe.ts)
//
// Architectural improvements over legacy K=1 nvfp4-kernels.ts (vec2, 32 lanes/row, serial 288-WG expertDown):
//   1. Parallel topK=8 expertDown in wg.y (8x concurrent WGs in flight, zero serial 8-expert loop, zero clearBuffer).
//   2. Exact-divisor sub-group lanes (8 lanes/row on H=2304 -> 9 exact 128B vec4 iters; 4 lanes/row on I=1152 ->
//      9 exact 64B vec4 iters) eliminating the 50%-75% idle tail lanes of 32-lane short-row reductions.
//   3. Branchless dual-FP8 unpack2x16float scale decode + hoisted 2^22 power-of-two factor (zero *16384 / *256
//      inside the hot inner loop).
//   4. Optional cooperative workgroup shared-memory X caching (9.2 KB for gateUp, 4.6 KB for down) so global DRAM
//      streams pure weights/scales once per workgroup.
//   5. Fused `reduceTopK + staticSconv + residualAdd` epilogue replacing 4 ops (clearBuffer + reduceTopK +
//      staticSconv + vecAdd) with 1 single 36-WG dispatch (-48 dispatches & -48 clears per token).
//   6. Direct `ids[wg.y]` Q3_G64 K=1 kernels eliminating buildTiles + Tiles[] indirection + 8-branch ladder.
//
// Every WGSL shader uses <= 7 storage buffers per stage and supports both subgroup shuffle XOR fast paths
// and 100% WebGPU 1.0 portable uniform-barrier workgroup fallbacks.

import { unpackBf16 } from "./bf16-dense.ts";

export type StreamingMoeFormat = "nvfp4" | "mxfp8" | "q3";

export interface StreamingMoeKernelSpec {
	format: StreamingMoeFormat;
	/** Sub-group lanes cooperating on one output row/pair (must divide 32 and cols-per-iter). */
	lanesPerRow: 2 | 4 | 8 | 16;
	/** Output rows (down) or gate/up pairs (gateUp) processed per sub-group to amortize X loads. */
	rowsPerGroup: 1 | 2 | 4;
	/** Total threads per workgroup (64 or 128). */
	wgThreads: 64 | 128;
	/** When set to exact `cols`, cooperatively caches X in workgroup shared memory once per WG. */
	sharedXCols?: number;
	/** Q3_G64 only: 64 weights/lane/iter (vec4 Lo + vec2 Hi) or 32 weights/lane/iter (vec2 Lo + u32 Hi). */
	q3Granularity?: 32 | 64;
	/** Use subgroupShuffleXor when available (false forces portable uniform-barrier workgroup fallback). */
	useSubgroups?: boolean;
	/** Inkling 2 Mini SiTU softcaps (gateCap = 4.0, upCap = 25.0; 0 = uncapped). */
	gateCap?: number;
	upCap?: number;
}

export interface StreamingMoeDispatch {
	uniform: ArrayBuffer;
	wgX: number;
	wgY: number;
	rowsPerWg: number;
}

export interface StreamingMoePipelines {
	readonly usesSubgroups: boolean;
	readonly nvfp4GateUp: GPUComputePipeline;
	readonly nvfp4Down: GPUComputePipeline;
	readonly mxfp8GateUp: GPUComputePipeline;
	readonly mxfp8Down: GPUComputePipeline;
	readonly q3GateUp: GPUComputePipeline;
	readonly q3Down: GPUComputePipeline;
	readonly reduceTopK: GPUComputePipeline;
	readonly fusedTopKSconvAdd: GPUComputePipeline;
	readonly nvfp4GateUpSpec: Required<Omit<StreamingMoeKernelSpec, "sharedXCols" | "q3Granularity">> &
		Pick<StreamingMoeKernelSpec, "sharedXCols">;
	readonly nvfp4DownSpec: Required<Omit<StreamingMoeKernelSpec, "sharedXCols" | "q3Granularity">> &
		Pick<StreamingMoeKernelSpec, "sharedXCols">;
	readonly mxfp8GateUpSpec: Required<Omit<StreamingMoeKernelSpec, "sharedXCols" | "q3Granularity">> &
		Pick<StreamingMoeKernelSpec, "sharedXCols">;
	readonly mxfp8DownSpec: Required<Omit<StreamingMoeKernelSpec, "sharedXCols" | "q3Granularity">> &
		Pick<StreamingMoeKernelSpec, "sharedXCols">;
	readonly q3GateUpSpec: Required<Omit<StreamingMoeKernelSpec, "sharedXCols">> &
		Pick<StreamingMoeKernelSpec, "sharedXCols">;
	readonly q3DownSpec: Required<Omit<StreamingMoeKernelSpec, "sharedXCols">> &
		Pick<StreamingMoeKernelSpec, "sharedXCols">;
}

export interface StreamingMoePipelineOptions {
	forceWorkgroupFallback?: boolean;
	gateCap?: number;
	upCap?: number;
	nvfp4GateUp?: Partial<Omit<StreamingMoeKernelSpec, "format" | "useSubgroups" | "gateCap" | "upCap">>;
	nvfp4Down?: Partial<Omit<StreamingMoeKernelSpec, "format" | "useSubgroups" | "gateCap" | "upCap">>;
	mxfp8GateUp?: Partial<Omit<StreamingMoeKernelSpec, "format" | "useSubgroups" | "gateCap" | "upCap">>;
	mxfp8Down?: Partial<Omit<StreamingMoeKernelSpec, "format" | "useSubgroups" | "gateCap" | "upCap">>;
	q3GateUp?: Partial<Omit<StreamingMoeKernelSpec, "format" | "useSubgroups" | "gateCap" | "upCap">>;
	q3Down?: Partial<Omit<StreamingMoeKernelSpec, "format" | "useSubgroups" | "gateCap" | "upCap">>;
	/** Defer per-pipeline shader compilation until first property access (default false). */
	lazy?: boolean;
}

const range = (n: number) => Array.from({ length: n }, (_, i) => i);

function boundedInt(name: string, val: number, min: number, max: number): void {
	if (!Number.isSafeInteger(val) || val < min || val > max) {
		throw new RangeError(`${name} (${val}) must be an integer in [${min}, ${max}]`);
	}
}

function validateSpec(spec: StreamingMoeKernelSpec): void {
	if (spec.format !== "nvfp4" && spec.format !== "mxfp8" && spec.format !== "q3") {
		throw new RangeError(`format (${String(spec.format)}) must be 'nvfp4', 'mxfp8', or 'q3'`);
	}
	if (spec.lanesPerRow !== 2 && spec.lanesPerRow !== 4 && spec.lanesPerRow !== 8 && spec.lanesPerRow !== 16) {
		throw new RangeError(`lanesPerRow (${spec.lanesPerRow}) must be 2, 4, 8, or 16`);
	}
	if (spec.wgThreads !== 64 && spec.wgThreads !== 128) {
		throw new RangeError(`wgThreads (${spec.wgThreads}) must be 64 or 128`);
	}
	if (spec.wgThreads % spec.lanesPerRow !== 0) {
		throw new RangeError(`wgThreads (${spec.wgThreads}) must be divisible by lanesPerRow (${spec.lanesPerRow})`);
	}
	if (spec.rowsPerGroup !== 1 && spec.rowsPerGroup !== 2 && spec.rowsPerGroup !== 4) {
		throw new RangeError(`rowsPerGroup (${spec.rowsPerGroup}) must be 1, 2, or 4`);
	}
	if (spec.q3Granularity !== undefined && spec.q3Granularity !== 32 && spec.q3Granularity !== 64) {
		throw new RangeError(`q3Granularity (${spec.q3Granularity}) must be 32 or 64`);
	}
	if (spec.gateCap !== undefined && (!Number.isFinite(spec.gateCap) || spec.gateCap < 0)) {
		throw new RangeError(`gateCap (${spec.gateCap}) must be finite >= 0`);
	}
	if (spec.upCap !== undefined && (!Number.isFinite(spec.upCap) || spec.upCap < 0)) {
		throw new RangeError(`upCap (${spec.upCap}) must be finite >= 0`);
	}
	if (spec.sharedXCols !== undefined) {
		boundedInt("sharedXCols", spec.sharedXCols, 32, 4096);
		if (spec.sharedXCols % 32 !== 0) {
			throw new RangeError(`sharedXCols (${spec.sharedXCols}) must be divisible by 32`);
		}
	}
}

export function streamingRowsPerWorkgroup(spec: Pick<StreamingMoeKernelSpec, "wgThreads" | "lanesPerRow" | "rowsPerGroup">): number {
	return (spec.wgThreads / spec.lanesPerRow) * spec.rowsPerGroup;
}

/**
 * Uniform buffer (16 bytes) and 2D dispatch geometry for streaming K=1 `gateUp` or `down`.
 *   d.rows:       output rows per expert (`I` for gateUp, `H` for down)
 *   d.wStride:    weight elements per row (NVFP4: cols/32 vec4s; MXFP8: cols/16 vec4s; Q3-64: cols/64; Q3-32: cols/32)
 *   d.scaleWords: u32 scale words per row (NVFP4: cols/64; MXFP8: cols/128; Q3: cols/128)
 *   d.xVec4Stride: vec4<f32> stride of X per route (`cols/4`, unused for gateUp)
 */
export function streamingMoeDispatch(
	spec: StreamingMoeKernelSpec,
	rows: number,
	cols: number,
	topK: number,
): StreamingMoeDispatch {
	validateSpec(spec);
	boundedInt("rows", rows, 1, 0xffffff);
	boundedInt("cols", cols, 64, 0xffffff);
	boundedInt("topK", topK, 1, 255);
	if (spec.sharedXCols !== undefined && cols !== spec.sharedXCols) {
		throw new RangeError(`StreamingMoeKernelSpec.sharedXCols (${spec.sharedXCols}) !== cols (${cols})`);
	}

	let wStride: number;
	let scaleWords: number;
	if (spec.format === "nvfp4") {
		if (cols % 64 !== 0) throw new RangeError(`nvfp4 streaming requires cols (${cols}) divisible by 64`);
		wStride = cols / 32;
		scaleWords = cols / 64;
	} else if (spec.format === "mxfp8") {
		if (cols % 128 !== 0) throw new RangeError(`mxfp8 streaming requires cols (${cols}) divisible by 128`);
		wStride = cols / 16;
		scaleWords = cols / 128;
	} else {
		if (cols % 128 !== 0) throw new RangeError(`q3 streaming requires cols (${cols}) divisible by 128`);
		const gran = spec.q3Granularity ?? 64;
		wStride = cols / gran;
		scaleWords = cols / 128;
	}

	const rowsPerWg = streamingRowsPerWorkgroup(spec);
	const wgX = Math.ceil(rows / rowsPerWg);
	if (wgX > 65535) throw new RangeError(`streamingMoeDispatch wgX (${wgX}) exceeds WebGPU limit 65535`);
	const ab = new ArrayBuffer(16);
	new Uint32Array(ab).set([rows, wStride, scaleWords, cols / 4]);
	return {
		uniform: ab,
		wgX,
		wgY: topK,
		rowsPerWg,
	};
}

/** Uniform buffer (16 bytes) for `reduceTopK` and `fusedTopKSconvAdd`. */
export function streamingReduceUniform(channels: number, topK: number, addToOut = false): ArrayBuffer {
	boundedInt("channels", channels, 1, 0xffffff);
	boundedInt("topK", topK, 1, 255);
	const ab = new ArrayBuffer(16);
	new Uint32Array(ab).set([channels, topK, addToOut ? 1 : 0, 0]);
	return ab;
}

const COMMON_STREAMING_WGSL = /* wgsl */ `
struct StreamDims {
	rows: u32,
	wStride: u32,
	scaleWords: u32,
	xVec4Stride: u32,
}

fn fp4_pair_raw(t: u32) -> vec2<f32> {
	// Exact E2M1 -> f16 bits scaled by 2^-14 (normals + subnormals), converted two at a time.
	return unpack2x16float(((t & 0x00070007u) << 9u) | ((t & 0x00080008u) << 12u));
}

fn dot8_fp4_raw(w: u32, a: vec4<f32>, b: vec4<f32>) -> f32 {
	let p0 = fp4_pair_raw(w);
	let p1 = fp4_pair_raw(w >> 4u);
	let p2 = fp4_pair_raw(w >> 8u);
	let p3 = fp4_pair_raw(w >> 12u);
	return dot(vec4<f32>(p0.x, p1.x, p2.x, p3.x), a) + dot(vec4<f32>(p0.y, p1.y, p2.y, p3.y), b);
}

fn decode_f8e4m3x2_raw(sp16: u32) -> vec2<f32> {
	// Two consecutive FP8 E4M3fn bytes -> f16 bits scaled by 2^-8 (normals + subnormals), 1 unpack2x16float.
	let p = (sp16 & 0x00ffu) | ((sp16 & 0xff00u) << 8u);
	let decoded = unpack2x16float(((p & 0x007f007fu) << 7u) | ((p & 0x00800080u) << 8u));
	let codes = vec2<u32>(sp16, sp16 >> 8u) & vec2<u32>(0x7fu);
	return bitcast<vec2<f32>>(select(bitcast<vec2<u32>>(decoded), vec2<u32>(0x7fc00000u), codes == vec2<u32>(0x7fu)));
}

fn decode_f8e4m3x4_raw(w: u32) -> vec4<f32> {
	let lo = unpack2x16float(((w & 0x007f007fu) << 7u) | ((w & 0x00800080u) << 8u));
	let w8 = w >> 8u;
	let hi = unpack2x16float(((w8 & 0x007f007fu) << 7u) | ((w8 & 0x00800080u) << 8u));
	let decoded = vec4<f32>(lo.x, hi.x, lo.y, hi.y);
	let codes = vec4<u32>(w, w >> 8u, w >> 16u, w >> 24u) & vec4<u32>(0x7fu);
	return bitcast<vec4<f32>>(select(bitcast<vec4<u32>>(decoded), vec4<u32>(0x7fc00000u), codes == vec4<u32>(0x7fu)));
}

fn decode_ue8m0(b: u32) -> f32 {
	let bits = select(b << 23u, 0x00400000u, b == 0u);
	return bitcast<f32>(select(bits, 0x7fc00000u, b == 0xffu));
}

fn dot16_q3(lo: u32, hi4: u32, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>) -> f32 {
	let q0 = (lo & 0x03030303u) | ((hi4 << 2u) & 0x04040404u);
	let q1 = ((lo >> 2u) & 0x03030303u) | ((hi4 << 1u) & 0x04040404u);
	let q2 = ((lo >> 4u) & 0x03030303u) | (hi4 & 0x04040404u);
	let q3 = ((lo >> 6u) & 0x03030303u) | ((hi4 >> 1u) & 0x04040404u);
	return dot(unpack4x8unorm(q0), x0)
	     + dot(unpack4x8unorm(q1), x1)
	     + dot(unpack4x8unorm(q2), x2)
	     + dot(unpack4x8unorm(q3), x3);
}

fn sigmoid_safe(x: f32) -> f32 {
	let s = 1.0 / (1.0 + exp(-abs(x)));
	return select(1.0 - s, s, x >= 0.0);
}
`;

const softcapExpr = (x: string, c: number) =>
	c > 0 ? `(${c.toFixed(6)} * tanh(clamp(${x} / ${c.toFixed(6)}, -20.0, 20.0)))` : x;

function emitSubgroupReduce(lanes: number, accExpr: string, outVar: string, useSubgroups: boolean): string {
	if (useSubgroups) {
		const xorSteps: string[] = [];
		for (let m = lanes >> 1; m >= 1; m >>= 1) {
			xorSteps.push(`\t${outVar} += subgroupShuffleXor(${outVar}, ${m}u);`);
		}
		return `\tvar ${outVar} = ${accExpr};\n${xorSteps.join("\n")}`;
	}
	const steps: string[] = [];
	steps.push(`\tshRed[redBase + kLane] = ${accExpr};`);
	steps.push(`\tworkgroupBarrier();`);
	for (let s = lanes >> 1; s >= 2; s >>= 1) {
		steps.push(`\tif (kLane < ${s}u) { shRed[redBase + kLane] += shRed[redBase + kLane + ${s}u]; }`);
		steps.push(`\tworkgroupBarrier();`);
	}
	steps.push(`\tlet ${outVar} = shRed[redBase] + shRed[redBase + 1u];`);
	steps.push(`\tworkgroupBarrier();`);
	return steps.join("\n");
}

function emitSharedXPrologue(spec: StreamingMoeKernelSpec, isDown: boolean): string {
	if (spec.sharedXCols === undefined) return "";
	const xVec4Count = spec.sharedXCols / 4;
	const xBase = isDown ? "route * d.xVec4Stride" : "0u";
	return /* wgsl */ `
	{
		let tid = lid.y * ${spec.lanesPerRow}u + lid.x;
		let xGlobalBase = ${xBase};
		for (var xi = tid; xi < ${xVec4Count}u; xi += ${spec.wgThreads}u) {
			xSh[xi] = X[xGlobalBase + xi];
		}
	}
	workgroupBarrier();`;
}

function xLoadExpr(useSharedX: boolean, idxExpr: string): string {
	return useSharedX ? `xSh[${idxExpr}]` : `X[xOff + ${idxExpr}]`;
}

/**
 * Generate WGSL shader for K=1 streaming `gateUp` or parallel `down` across NVFP4, MXFP8, or Q3_G64.
 *
 * Bindings:
 *   NVFP4 gateUp (6 storage): 0 W(vec4<u32>), 1 S(u32), 2 X(vec4<f32>), 3 Act(f32), 4 d(uniform), 5 expertScales(f32), 6 ids(u32)
 *   NVFP4 down   (7 storage): 0 W(vec4<u32>), 1 S(u32), 2 Act(vec4<f32>), 3 PartialOut(f32), 4 d(uniform), 5 expertScales(f32), 6 ids(u32), 7 gates(f32)
 *   MXFP8 gateUp (5 storage): 0 W(vec4<u32>), 1 S(u32), 2 X(vec4<f32>), 3 Act(f32), 4 d(uniform), 5 ids(u32)
 *   MXFP8 down   (6 storage): 0 W(vec4<u32>), 1 S(u32), 2 Act(vec4<f32>), 3 PartialOut(f32), 4 d(uniform), 5 ids(u32), 6 gates(f32)
 *   Q3    gateUp (6 storage): 0 Lo(vec4/vec2<u32>), 1 Hi(vec2/u32), 2 Sc(u32), 3 X(vec4<f32>), 4 Act(f32), 5 d(uniform), 6 ids(u32)
 *   Q3    down   (7 storage): 0 Lo(vec4/vec2<u32>), 1 Hi(vec2/u32), 2 Sc(u32), 3 Act(vec4<f32>), 4 PartialOut(f32), 5 d(uniform), 6 ids(u32), 7 gates(f32)
 */
export function streamingMoeWGSL(spec: StreamingMoeKernelSpec, op: "gateUp" | "down"): string {
	validateSpec(spec);
	const isGateUp = op === "gateUp";
	const useSg = spec.useSubgroups ?? true;
	const useSharedX = spec.sharedXCols !== undefined;
	const L = spec.lanesPerRow;
	const G = spec.wgThreads / L;
	const R = spec.rowsPerGroup;
	const gCap = spec.gateCap ?? 4.0;
	const uCap = spec.upCap ?? 25.0;
	const q3Gran = spec.q3Granularity ?? 64;

	const bindings: string[] = [];
	if (spec.format === "nvfp4") {
		bindings.push(
			`@group(0) @binding(0) var<storage, read> W: array<vec4<u32>>;`,
			`@group(0) @binding(1) var<storage, read> S: array<u32>;`,
			`@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;`,
			`@group(0) @binding(3) var<storage, read_write> Y: array<f32>;`,
			`@group(0) @binding(4) var<uniform> d: StreamDims;`,
			`@group(0) @binding(5) var<storage, read> ExpertScales: array<f32>;`,
			`@group(0) @binding(6) var<storage, read> Ids: array<u32>;`,
		);
		if (!isGateUp) bindings.push(`@group(0) @binding(7) var<storage, read> Gates: array<f32>;`);
	} else if (spec.format === "mxfp8") {
		bindings.push(
			`@group(0) @binding(0) var<storage, read> W: array<vec4<u32>>;`,
			`@group(0) @binding(1) var<storage, read> S: array<u32>;`,
			`@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;`,
			`@group(0) @binding(3) var<storage, read_write> Y: array<f32>;`,
			`@group(0) @binding(4) var<uniform> d: StreamDims;`,
			`@group(0) @binding(5) var<storage, read> Ids: array<u32>;`,
		);
		if (!isGateUp) bindings.push(`@group(0) @binding(6) var<storage, read> Gates: array<f32>;`);
	} else {
		const loType = q3Gran === 64 ? "vec4<u32>" : "vec2<u32>";
		const hiType = q3Gran === 64 ? "vec2<u32>" : "u32";
		bindings.push(
			`@group(0) @binding(0) var<storage, read> Lo: array<${loType}>;`,
			`@group(0) @binding(1) var<storage, read> Hi: array<${hiType}>;`,
			`@group(0) @binding(2) var<storage, read> Sc: array<u32>;`,
			`@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;`,
			`@group(0) @binding(4) var<storage, read_write> Y: array<f32>;`,
			`@group(0) @binding(5) var<uniform> d: StreamDims;`,
			`@group(0) @binding(6) var<storage, read> Ids: array<u32>;`,
		);
		if (!isGateUp) bindings.push(`@group(0) @binding(7) var<storage, read> Gates: array<f32>;`);
	}

	const wgDecls: string[] = [];
	if (useSharedX) {
		wgDecls.push(`var<workgroup> xSh: array<vec4<f32>, ${spec.sharedXCols! / 4}>;`);
	}
	wgDecls.push(`var<workgroup> shRed: array<f32, ${spec.wgThreads}>;`);

	const streams: [string, string][] = isGateUp
		? [
				["accG", "rowG"],
				["accU", "rowU"],
			]
		: [["acc", "row"]];

	const rowInit = isGateUp
		? range(R)
				.map(
					(r) =>
						`\tlet rClamped${r} = min(outRow + ${r}u, d.rows - 1u); let rowG${r} = baseRow + 2u * rClamped${r}; let rowU${r} = rowG${r} + 1u; var accG${r} = 0.0; var accU${r} = 0.0;`,
				)
				.join("\n")
		: range(R)
				.map((r) => `\tlet row${r} = baseRow + min(outRow + ${r}u, d.rows - 1u); var acc${r} = 0.0;`)
				.join("\n");

	let innerLoop = "";
	let postScaleExpr = "";

	if (spec.format === "nvfp4") {
		// 1 vec4<u32> = 16 B = 32 FP4 weights = 2 consecutive FP8 block-16 scales
		innerLoop = /* wgsl */ `
	for (var idx = kLane; idx < d.wStride; idx += ${L}u) {
		let xb = idx * 8u;
		let x0 = ${xLoadExpr(useSharedX, "xb")};      let x1 = ${xLoadExpr(useSharedX, "xb + 1u")};
		let x2 = ${xLoadExpr(useSharedX, "xb + 2u")}; let x3 = ${xLoadExpr(useSharedX, "xb + 3u")};
		let x4 = ${xLoadExpr(useSharedX, "xb + 4u")}; let x5 = ${xLoadExpr(useSharedX, "xb + 5u")};
		let x6 = ${xLoadExpr(useSharedX, "xb + 6u")}; let x7 = ${xLoadExpr(useSharedX, "xb + 7u")};
		let sw = idx >> 1u;
		let sh0 = (idx & 1u) * 16u;
${range(R)
	.flatMap((r) =>
		streams.map(
			([acc, row]) => /* wgsl */ `		{
			let w = W[${row}${r} * d.wStride + idx];
			let sc = decode_f8e4m3x2_raw(S[${row}${r} * d.scaleWords + sw] >> sh0);
			let q0 = dot8_fp4_raw(w.x, x0, x1) + dot8_fp4_raw(w.y, x2, x3);
			let q1 = dot8_fp4_raw(w.z, x4, x5) + dot8_fp4_raw(w.w, x6, x7);
			${acc}${r} += sc.x * q0 + sc.y * q1;
		}`,
		),
	)
	.join("\n")}
	}`;
		postScaleExpr = isGateUp ? "ExpertScales[expert] * 4194304.0" : "Gates[route] * ExpertScales[expert] * 4194304.0";
	} else if (spec.format === "mxfp8") {
		// 1 vec4<u32> = 16 B = 16 FP8 weights = half of one block-32 UE8M0 scale
		innerLoop = /* wgsl */ `
	for (var idx = kLane; idx < d.wStride; idx += ${L}u) {
		let xb = idx * 4u;
		let x0 = ${xLoadExpr(useSharedX, "xb")};      let x1 = ${xLoadExpr(useSharedX, "xb + 1u")};
		let x2 = ${xLoadExpr(useSharedX, "xb + 2u")}; let x3 = ${xLoadExpr(useSharedX, "xb + 3u")};
		let blk = idx >> 1u;
		let sw = blk >> 2u;
		let sh = (blk & 3u) * 8u;
${range(R)
	.flatMap((r) =>
		streams.map(
			([acc, row]) => /* wgsl */ `		{
			let w = W[${row}${r} * d.wStride + idx];
			let sc = decode_ue8m0((S[${row}${r} * d.scaleWords + sw] >> sh) & 0xffu);
			let q = dot(decode_f8e4m3x4_raw(w.x), x0) + dot(decode_f8e4m3x4_raw(w.y), x1)
			      + dot(decode_f8e4m3x4_raw(w.z), x2) + dot(decode_f8e4m3x4_raw(w.w), x3);
			${acc}${r} += sc * q;
		}`,
		),
	)
	.join("\n")}
	}`;
		postScaleExpr = isGateUp ? "256.0" : "Gates[route] * 256.0";
	} else if (q3Gran === 64) {
		// Q3_G64 64w/lane/iter: Lo vec4<u32> (16B) + Hi vec2<u32> (8B) + 1 f16 scale/64w
		innerLoop = /* wgsl */ `
	for (var gi = kLane; gi < d.wStride; gi += ${L}u) {
		let xb = gi * 16u;
		let x0 = ${xLoadExpr(useSharedX, "xb")};       let x1 = ${xLoadExpr(useSharedX, "xb + 1u")};
		let x2 = ${xLoadExpr(useSharedX, "xb + 2u")};  let x3 = ${xLoadExpr(useSharedX, "xb + 3u")};
		let x4 = ${xLoadExpr(useSharedX, "xb + 4u")};  let x5 = ${xLoadExpr(useSharedX, "xb + 5u")};
		let x6 = ${xLoadExpr(useSharedX, "xb + 6u")};  let x7 = ${xLoadExpr(useSharedX, "xb + 7u")};
		let x8 = ${xLoadExpr(useSharedX, "xb + 8u")};  let x9 = ${xLoadExpr(useSharedX, "xb + 9u")};
		let x10 = ${xLoadExpr(useSharedX, "xb + 10u")}; let x11 = ${xLoadExpr(useSharedX, "xb + 11u")};
		let x12 = ${xLoadExpr(useSharedX, "xb + 12u")}; let x13 = ${xLoadExpr(useSharedX, "xb + 13u")};
		let x14 = ${xLoadExpr(useSharedX, "xb + 14u")}; let x15 = ${xLoadExpr(useSharedX, "xb + 15u")};
		let sv = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
		       + ((x8 + x9) + (x10 + x11)) + ((x12 + x13) + (x14 + x15));
		let xSum = sv.x + sv.y + sv.z + sv.w;
		let scW = gi >> 1u;
		let hiHalf = (gi & 1u) != 0u;
${range(R)
	.flatMap((r) =>
		streams.map(
			([acc, row]) => /* wgsl */ `		{
			let lo = Lo[${row}${r} * d.wStride + gi];
			let hi = Hi[${row}${r} * d.wStride + gi];
			let scp = unpack2x16float(Sc[${row}${r} * d.scaleWords + scW]);
			let sc = select(scp.x, scp.y, hiHalf);
			let q = dot16_q3(lo.x, hi.x, x0, x1, x2, x3)
			      + dot16_q3(lo.y, hi.x >> 4u, x4, x5, x6, x7)
			      + dot16_q3(lo.z, hi.y, x8, x9, x10, x11)
			      + dot16_q3(lo.w, hi.y >> 4u, x12, x13, x14, x15);
			${acc}${r} += sc * (255.0 * q - 3.5 * xSum);
		}`,
		),
	)
	.join("\n")}
	}`;
		postScaleExpr = isGateUp ? "1.0" : "Gates[route]";
	} else {
		// Q3_G64 32w/lane/iter: Lo vec2<u32> (8B) + Hi u32 (4B) + f16 scale
		innerLoop = /* wgsl */ `
	for (var pi = kLane; pi < d.wStride; pi += ${L}u) {
		let xb = pi * 8u;
		let x0 = ${xLoadExpr(useSharedX, "xb")};      let x1 = ${xLoadExpr(useSharedX, "xb + 1u")};
		let x2 = ${xLoadExpr(useSharedX, "xb + 2u")}; let x3 = ${xLoadExpr(useSharedX, "xb + 3u")};
		let x4 = ${xLoadExpr(useSharedX, "xb + 4u")}; let x5 = ${xLoadExpr(useSharedX, "xb + 5u")};
		let x6 = ${xLoadExpr(useSharedX, "xb + 6u")}; let x7 = ${xLoadExpr(useSharedX, "xb + 7u")};
		let sv = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
		let xSum = sv.x + sv.y + sv.z + sv.w;
		let scW = pi >> 2u;
		let hiHalf = (pi & 2u) != 0u;
${range(R)
	.flatMap((r) =>
		streams.map(
			([acc, row]) => /* wgsl */ `		{
			let lo = Lo[${row}${r} * d.wStride + pi];
			let hi = Hi[${row}${r} * d.wStride + pi];
			let scp = unpack2x16float(Sc[${row}${r} * d.scaleWords + scW]);
			let sc = select(scp.x, scp.y, hiHalf);
			let q = dot16_q3(lo.x, hi, x0, x1, x2, x3) + dot16_q3(lo.y, hi >> 4u, x4, x5, x6, x7);
			${acc}${r} += sc * (255.0 * q - 3.5 * xSum);
		}`,
		),
	)
	.join("\n")}
	}`;
		postScaleExpr = isGateUp ? "1.0" : "Gates[route]";
	}

	const buildReduceAndStore = (sgMode: boolean) =>
		range(R)
			.map((r) => {
				if (isGateUp) {
					const rG = emitSubgroupReduce(L, `accG${r} * effScale`, `sg_${r}`, sgMode);
					const rU = emitSubgroupReduce(L, `accU${r} * effScale`, `su_${r}`, sgMode);
					const situ = `${softcapExpr(`sg_${r}`, gCap)} * sigmoid_safe(sg_${r}) * ${softcapExpr(`su_${r}`, uCap)}`;
					return /* wgsl */ `${rG}
${rU}
	if (kLane == 0u && outRow + ${r}u < d.rows) {
		Y[route * d.rows + outRow + ${r}u] = ${situ};
	}`;
				}
				const rD = emitSubgroupReduce(L, `acc${r} * effScale`, `sd_${r}`, sgMode);
				return /* wgsl */ `${rD}
	if (kLane == 0u && outRow + ${r}u < d.rows) {
		Y[route * d.rows + outRow + ${r}u] = sd_${r};
	}`;
			})
			.join("\n");

	const laneShift = Math.log2(L);
	const sgHeader = useSg ? "enable subgroups;\nrequires subgroup_id;\ndiagnostic(off, subgroup_uniformity);\n" : "";
	const sgInputs = useSg
		? ", @builtin(subgroup_id) sgId: u32, @builtin(subgroup_invocation_id) sgLane: u32, @builtin(subgroup_size) sgSize: u32, @builtin(num_subgroups) sgCount: u32"
		: "";
	// WGSL 15.5: a reported subgroup size is a maximum. Full participation requires L dividing
	// sgSize, sgSize dividing wgThreads, and sgCount * sgSize == wgThreads; otherwise local IDs
	// compute and reduce every row via the uniform-barrier shRed tree.
	const laneMapping = useSg
		? `	let fullSubgroups = sgSize >= ${L}u && (sgSize & ${L - 1}u) == 0u && sgSize <= ${spec.wgThreads}u && (${spec.wgThreads}u % sgSize) == 0u && sgCount * sgSize == ${spec.wgThreads}u;
	let linearSg = sgId * sgSize + sgLane;
	let kLane = select(lid.x, sgLane & ${L - 1}u, fullSubgroups);
	let grp = select(lid.y, linearSg >> ${laneShift}u, fullSubgroups);`
		: `	let kLane = lid.x;
	let grp = lid.y;`;
	const reduceAndStore = useSg
		? `	if (fullSubgroups) {
${buildReduceAndStore(true)}
	} else {
	let redBase = grp * ${L}u;
${buildReduceAndStore(false)}
	}`
		: `	let redBase = grp * ${L}u;
${buildReduceAndStore(false)}`;

	return /* wgsl */ `${sgHeader}${COMMON_STREAMING_WGSL}
${bindings.join("\n")}
${wgDecls.join("\n")}

@compute @workgroup_size(${L}, ${G}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${sgInputs}) {
${laneMapping}
	let route = wg.y;
	let expert = Ids[route];
	${useSharedX ? "" : isGateUp ? "let xOff = 0u;" : "let xOff = route * d.xVec4Stride;"}
${emitSharedXPrologue(spec, !isGateUp)}
	let outRow = (wg.x * ${G}u + grp) * ${R}u;
	let baseRow = expert * ${isGateUp ? "2u * " : ""}d.rows;
	let effScale = ${postScaleExpr};
${rowInit}
${innerLoop}
${reduceAndStore}
}`;
}

/**
 * Standalone topK reduction (`2` storage buffers + `1` uniform):
 *   Out[c] = (addToOut ? Out[c] : 0) + Σ_{r=0..topK-1} PartialOut[r * channels + c]
 */
export const STREAMING_REDUCE_TOPK_WGSL = /* wgsl */ `
struct ReduceParams { channels: u32, topK: u32, addToOut: u32, _p0: u32 }
@group(0) @binding(0) var<uniform> p: ReduceParams;
@group(0) @binding(1) var<storage, read> PartialOut: array<f32>;
@group(0) @binding(2) var<storage, read_write> Out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let c = gid.x;
	if (c >= p.channels) { return; }
	let C = p.channels;
	var sum = 0.0;
	for (var r = 0u; r < p.topK; r++) {
		sum += PartialOut[r * C + c];
	}
	if (p.addToOut != 0u) {
		Out[c] = Out[c] + sum;
	} else {
		Out[c] = sum;
	}
}`;

/**
 * Fused `reduceTopK + Inkling2LoopShortConvolution (staticSconv) + residualAdd` epilogue
 * (`5` storage buffers + `1` uniform):
 *   Replaces `clearBuffer(moeOut) + reduceTopK + staticSconv + vecAdd` with ONE 36-WG dispatch!
 *   - x = Σ_{r=0..topK-1} PartialOut[r * C + c]
 *   - Updates ConvState [3, C] in-place: slot0 <- slot1, slot1 <- slot2, slot2 <- x
 *   - convOut = (w0*s0 + w1*s1 + w2*s2 + w3*x + x) / sqrt(5)
 *   - Out[c] = convOut + Residual[c]
 */
export const STREAMING_FUSED_TOPK_SCONV_ADD_WGSL = /* wgsl */ `
const INV_SQRT5: f32 = 0.4472135954999579;
struct ReduceParams { channels: u32, topK: u32, addToOut: u32, _p0: u32 }
@group(0) @binding(0) var<uniform> p: ReduceParams;
@group(0) @binding(1) var<storage, read> PartialOut: array<f32>;
@group(0) @binding(2) var<storage, read> ConvW: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> ConvState: array<f32>;
@group(0) @binding(4) var<storage, read> Residual: array<f32>;
@group(0) @binding(5) var<storage, read_write> Out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let c = gid.x;
	if (c >= p.channels) { return; }
	let C = p.channels;
	var x = 0.0;
	for (var r = 0u; r < p.topK; r++) {
		x += PartialOut[r * C + c];
	}
	let s0 = ConvState[c];
	let s1 = ConvState[C + c];
	let s2 = ConvState[2u * C + c];
	let wp = ConvW[c];
	let w0 = bitcast<f32>(wp.x << 16u);
	let w1 = bitcast<f32>(wp.x & 0xffff0000u);
	let w2 = bitcast<f32>(wp.y << 16u);
	let w3 = bitcast<f32>(wp.y & 0xffff0000u);

	ConvState[c] = s1;
	ConvState[C + c] = s2;
	ConvState[2u * C + c] = x;

	let conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
	Out[c] = (conv + x) * INV_SQRT5 + Residual[c];
}`;

/** Subgroup shuffle-XOR is safe only on locked divisible subgroup widths with subgroup_id. */
function streamingSubgroupsSupported(device: GPUDevice, lanes: number, wgThreads: number): boolean {
	if (!device.features.has("subgroups")) return false;
	const hasSubgroupId = globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("subgroup_id") ?? false;
	if (!hasSubgroupId) return false;
	const info = (
		device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }
	).adapterInfo;
	const minSg = info?.subgroupMinSize;
	const maxSg = info?.subgroupMaxSize;
	if (minSg === undefined || maxSg === undefined || minSg !== maxSg) return false;
	return minSg >= lanes && minSg % lanes === 0 && wgThreads % minSg === 0;
}

/** Create a single compiled streaming K=1 MoE pipeline for A/B sweeps or custom engine wiring. */
export function createStreamingMoePipeline(
	device: GPUDevice,
	spec: StreamingMoeKernelSpec,
	op: "gateUp" | "down",
): GPUComputePipeline {
	validateSpec(spec);
	const resolved: StreamingMoeKernelSpec =
		spec.useSubgroups === false
			? spec
			: { ...spec, useSubgroups: streamingSubgroupsSupported(device, spec.lanesPerRow, spec.wgThreads) };
	const code = streamingMoeWGSL(resolved, op);
	const tag = `${resolved.format}_${op}_L${resolved.lanesPerRow}_R${resolved.rowsPerGroup}_T${resolved.wgThreads}${resolved.sharedXCols ? `_shX${resolved.sharedXCols}` : ""}${resolved.format === "q3" ? `_g${resolved.q3Granularity ?? 64}` : ""}_${resolved.useSubgroups === false ? "wg" : "sg"}`;
	return device.createComputePipeline({
		label: `stream_moe_${tag}`,
		layout: "auto",
		compute: { module: device.createShaderModule({ label: `stream_moe_${tag}`, code }), entryPoint: "main" },
	});
}

/** Create the full default streaming K=1 MoE pipeline bundle (NVFP4 + MXFP8 + Q3_G64 + fused epilogue). */
export function createStreamingMoePipelines(
	device: GPUDevice,
	opts: StreamingMoePipelineOptions = {},
): StreamingMoePipelines {
	const gateCap = opts.gateCap ?? 4.0;
	const upCap = opts.upCap ?? 25.0;

	const resolveSubgroups = (lanes: number, wgThreads: number) =>
		!opts.forceWorkgroupFallback && streamingSubgroupsSupported(device, lanes, wgThreads);

	const nvfp4GateUpLanes = (opts.nvfp4GateUp?.lanesPerRow ?? 8) as 2 | 4 | 8 | 16;
	const nvfp4GateUpThreads = (opts.nvfp4GateUp?.wgThreads ?? 64) as 64 | 128;
	const nvfp4GateUpSpec = {
		format: "nvfp4" as const,
		lanesPerRow: nvfp4GateUpLanes,
		rowsPerGroup: (opts.nvfp4GateUp?.rowsPerGroup ?? 1) as 1 | 2 | 4,
		wgThreads: nvfp4GateUpThreads,
		sharedXCols: opts.nvfp4GateUp?.sharedXCols,
		useSubgroups: resolveSubgroups(nvfp4GateUpLanes, nvfp4GateUpThreads),
		gateCap,
		upCap,
	};
	const nvfp4DownLanes = (opts.nvfp4Down?.lanesPerRow ?? 4) as 2 | 4 | 8 | 16;
	const nvfp4DownThreads = (opts.nvfp4Down?.wgThreads ?? 64) as 64 | 128;
	const nvfp4DownSpec = {
		format: "nvfp4" as const,
		lanesPerRow: nvfp4DownLanes,
		rowsPerGroup: (opts.nvfp4Down?.rowsPerGroup ?? 1) as 1 | 2 | 4,
		wgThreads: nvfp4DownThreads,
		sharedXCols: opts.nvfp4Down?.sharedXCols,
		useSubgroups: resolveSubgroups(nvfp4DownLanes, nvfp4DownThreads),
		gateCap,
		upCap,
	};
	const mxfp8GateUpLanes = (opts.mxfp8GateUp?.lanesPerRow ?? 8) as 2 | 4 | 8 | 16;
	const mxfp8GateUpThreads = (opts.mxfp8GateUp?.wgThreads ?? 128) as 64 | 128;
	const mxfp8GateUpSpec = {
		format: "mxfp8" as const,
		lanesPerRow: mxfp8GateUpLanes,
		rowsPerGroup: (opts.mxfp8GateUp?.rowsPerGroup ?? 1) as 1 | 2 | 4,
		wgThreads: mxfp8GateUpThreads,
		sharedXCols: opts.mxfp8GateUp?.sharedXCols,
		useSubgroups: resolveSubgroups(mxfp8GateUpLanes, mxfp8GateUpThreads),
		gateCap,
		upCap,
	};
	const mxfp8DownLanes = (opts.mxfp8Down?.lanesPerRow ?? 8) as 2 | 4 | 8 | 16;
	const mxfp8DownThreads = (opts.mxfp8Down?.wgThreads ?? 128) as 64 | 128;
	const mxfp8DownSpec = {
		format: "mxfp8" as const,
		lanesPerRow: mxfp8DownLanes,
		rowsPerGroup: (opts.mxfp8Down?.rowsPerGroup ?? 1) as 1 | 2 | 4,
		wgThreads: mxfp8DownThreads,
		sharedXCols: opts.mxfp8Down?.sharedXCols,
		useSubgroups: resolveSubgroups(mxfp8DownLanes, mxfp8DownThreads),
		gateCap,
		upCap,
	};
	const q3GateUpLanes = (opts.q3GateUp?.lanesPerRow ?? 8) as 2 | 4 | 8 | 16;
	const q3GateUpThreads = (opts.q3GateUp?.wgThreads ?? 128) as 64 | 128;
	const q3GateUpSpec = {
		format: "q3" as const,
		lanesPerRow: q3GateUpLanes,
		rowsPerGroup: (opts.q3GateUp?.rowsPerGroup ?? 2) as 1 | 2 | 4,
		wgThreads: q3GateUpThreads,
		sharedXCols: opts.q3GateUp?.sharedXCols,
		q3Granularity: (opts.q3GateUp?.q3Granularity ?? 32) as 32 | 64,
		useSubgroups: resolveSubgroups(q3GateUpLanes, q3GateUpThreads),
		gateCap,
		upCap,
	};
	const q3DownLanes = (opts.q3Down?.lanesPerRow ?? 4) as 2 | 4 | 8 | 16;
	const q3DownThreads = (opts.q3Down?.wgThreads ?? 128) as 64 | 128;
	const q3DownSpec = {
		format: "q3" as const,
		lanesPerRow: q3DownLanes,
		rowsPerGroup: (opts.q3Down?.rowsPerGroup ?? 2) as 1 | 2 | 4,
		wgThreads: q3DownThreads,
		sharedXCols: opts.q3Down?.sharedXCols,
		q3Granularity: (opts.q3Down?.q3Granularity ?? 32) as 32 | 64,
		useSubgroups: resolveSubgroups(q3DownLanes, q3DownThreads),
		gateCap,
		upCap,
	};

	const mkSimple = (label: string, code: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
		});

	const out = {
		usesSubgroups:
			nvfp4GateUpSpec.useSubgroups ||
			nvfp4DownSpec.useSubgroups ||
			mxfp8GateUpSpec.useSubgroups ||
			mxfp8DownSpec.useSubgroups ||
			q3GateUpSpec.useSubgroups ||
			q3DownSpec.useSubgroups,
		nvfp4GateUpSpec,
		nvfp4DownSpec,
		mxfp8GateUpSpec,
		mxfp8DownSpec,
		q3GateUpSpec,
		q3DownSpec,
	} as StreamingMoePipelines;
	const lazy = opts.lazy === true;
	const bind = (key: keyof StreamingMoePipelines, create: () => GPUComputePipeline) => {
		if (!lazy) {
			(out as unknown as Record<string, unknown>)[key] = create();
			return;
		}
		Object.defineProperty(out, key, {
			enumerable: true,
			configurable: true,
			get() {
				const value = create();
				Object.defineProperty(out, key, { value, enumerable: true, writable: false, configurable: false });
				return value;
			},
		});
	};
	bind("nvfp4GateUp", () => createStreamingMoePipeline(device, nvfp4GateUpSpec, "gateUp"));
	bind("nvfp4Down", () => createStreamingMoePipeline(device, nvfp4DownSpec, "down"));
	bind("mxfp8GateUp", () => createStreamingMoePipeline(device, mxfp8GateUpSpec, "gateUp"));
	bind("mxfp8Down", () => createStreamingMoePipeline(device, mxfp8DownSpec, "down"));
	bind("q3GateUp", () => createStreamingMoePipeline(device, q3GateUpSpec, "gateUp"));
	bind("q3Down", () => createStreamingMoePipeline(device, q3DownSpec, "down"));
	bind("reduceTopK", () => mkSimple("stream_moe_reduce_topk", STREAMING_REDUCE_TOPK_WGSL));
	bind("fusedTopKSconvAdd", () => mkSimple("stream_moe_fused_topk_sconv_add", STREAMING_FUSED_TOPK_SCONV_ADD_WGSL));
	return out;
}

// ------------------------------------------------------------------ FP64 CPU References

const INV_SQRT5 = 1 / Math.sqrt(5);

/** Exact FP64 CPU reference for Inkling 2 Mini SiTU MoE FFN (interleaved gate/up rows). */
export function referenceStreamingMoeFfn(
	x: Float32Array,
	w13: Float32Array,
	w2: Float32Array,
	ids: Uint32Array,
	gates: Float32Array,
	hidden: number,
	inter: number,
	gateCap = 4.0,
	upCap = 25.0,
): { act: Float32Array; partialOut: Float32Array; out: Float32Array } {
	const topK = ids.length;
	const act = new Float32Array(topK * inter);
	const partialOut = new Float32Array(topK * hidden);
	const out = new Float32Array(hidden);

	const softcap = (v: number, c: number) => (c > 0 ? c * Math.tanh(Math.max(-20, Math.min(20, v / c))) : v);
	const sigmoid = (v: number) => {
		const s = 1 / (1 + Math.exp(-Math.abs(v)));
		return v >= 0 ? s : 1 - s;
	};

	for (let r = 0; r < topK; r++) {
		const e = ids[r]!;
		const w13Base = e * 2 * inter * hidden;
		for (let i = 0; i < inter; i++) {
			let g = 0;
			let u = 0;
			const gOff = w13Base + 2 * i * hidden;
			const uOff = gOff + hidden;
			for (let k = 0; k < hidden; k++) {
				const xv = x[k]!;
				g += w13[gOff + k]! * xv;
				u += w13[uOff + k]! * xv;
			}
			act[r * inter + i] = softcap(g, gateCap) * sigmoid(g) * softcap(u, upCap);
		}
		const w2Base = e * hidden * inter;
		const gw = gates[r]!;
		for (let h = 0; h < hidden; h++) {
			let acc = 0;
			const hOff = w2Base + h * inter;
			for (let i = 0; i < inter; i++) {
				acc += w2[hOff + i]! * act[r * inter + i]!;
			}
			const wVal = gw * acc;
			partialOut[r * hidden + h] = wVal;
			out[h] = out[h]! + wVal;
		}
	}
	return { act, partialOut, out };
}

/** Exact FP64 CPU reference for fused `reduceTopK + staticSconv + residualAdd`. */
export function referenceFusedTopKSconvAdd(
	partialOut: Float32Array,
	convWPacked: Uint32Array,
	convState: Float32Array,
	residual: Float32Array,
	channels: number,
	topK: number,
): { out: Float32Array; nextState: Float32Array } {
	const w = unpackBf16(convWPacked);
	const nextState = new Float32Array(convState.length);
	const out = new Float32Array(channels);
	for (let c = 0; c < channels; c++) {
		let x = 0;
		for (let r = 0; r < topK; r++) x += partialOut[r * channels + c]!;
		const s0 = convState[c]!;
		const s1 = convState[channels + c]!;
		const s2 = convState[2 * channels + c]!;
		nextState[c] = s1;
		nextState[channels + c] = s2;
		nextState[2 * channels + c] = x;
		const conv = w[c * 4]! * s0 + w[c * 4 + 1]! * s1 + w[c * 4 + 2]! * s2 + w[c * 4 + 3]! * x;
		out[c] = (conv + x) * INV_SQRT5 + residual[c]!;
	}
	return { out, nextState };
}
