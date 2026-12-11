// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/quant/inkling-slab-streaming-moe.ts
//
// Track B (2b.3, purely additive — zero edits to inkling-real-engine.ts or inkling-spec-engine.ts):
// Single-dispatch (`wgY = topK`) slab-indexed `Q25_G64` (`quad_f16` 5 KB SRAM LUT, hoisted MLP=5)
// and `Q3_G64` (`q3-32`) streaming MoE WebGPU kernels.
//
// Why this exists (#1306 + #1315):
//   - Dispatching `wgY=1 x 8` per-route across pooled multi-slab buffers incurs a 2.57x-2.69x
//     Metal-3 occupancy penalty (`Q25 5.51 -> 14.16 ms`, `Q3 5.70 -> 15.34 ms`).
//   - Placing each physical layer inside ONE dedicated GPU slab buffer (`<= 292 MiB` Q25 /
//     `<= 346 MiB` Q3 at 8.5 GiB, `<= 334 MiB` / `<= 395 MiB` at 9.5 GiB) and indexing
//     `SlotIds[wg.y]` directly inside the shader launches ALL `topK = 8` routes in ONE single
//     `wgY = 8` compute dispatch with zero `copyBufferToBuffer`, <= 5 storage buffers per stage,
//     and 0.00e+0 bit-exact parity against resident `Q25_G64` / `Q3_G64` streaming kernels.

import { Q25_LM5_LEVELS, Q25_WORDS_PER_GROUP } from "./inkling-mixed-moe-quant.ts";
import {
	STREAMING_FUSED_TOPK_SCONV_ADD_WGSL,
	STREAMING_REDUCE_TOPK_WGSL,
} from "../webgpu/inkling-streaming-moe.ts";

export type SlabMoeFormat = "q25" | "q3";

export interface SlabLayoutSlice {
	readonly format: SlabMoeFormat;
	readonly hiddenSize: number;
	readonly intermediateSize: number;
	readonly totalBytes: number;
	/** Byte offset within one expert slot of primary weights (`gateUpPacked` / `gateUpLo2`). */
	readonly gateUpWOffset: number;
	/** Byte offset within one expert slot of auxiliary weights (`0` for Q25, `gateUpHi1` for Q3). */
	readonly gateUpAuxOffset: number;
	/** Byte offset within one expert slot of `gateUp` f16 scales. */
	readonly gateUpScOffset: number;
	/** Byte offset within one expert slot of `down` primary weights (`downPacked` / `downLo2`). */
	readonly downWOffset: number;
	/** Byte offset within one expert slot of `down` auxiliary weights (`0` for Q25, `downHi1` for Q3). */
	readonly downAuxOffset: number;
	/** Byte offset within one expert slot of `down` f16 scales. */
	readonly downScOffset: number;
}

export interface SlabMoeKernelSpec {
	format: SlabMoeFormat;
	/** Sub-group lanes cooperating on one output row/pair (2, 4, or 8). */
	lanesPerRow: 2 | 4 | 8;
	/** Output rows (`down`) or gate/up pairs (`gateUp`) per sub-group (1 or 2). */
	rowsPerGroup: 1 | 2;
	/** Workgroup size (64 or 128). */
	wgThreads: 64 | 128;
	/** Subgroup shuffle XOR fast path (false forces portable uniform-barrier workgroup fallback). */
	useSubgroups?: boolean;
	/** Inkling 2 Mini SiTU softcaps (gateCap = 4.0, upCap = 25.0; 0 = uncapped). */
	gateCap?: number;
	upCap?: number;
}

export interface SlabMoeDispatch {
	/** 32-byte (8 x u32) uniform buffer matching `SlabMoeDims`. */
	uniform: ArrayBuffer;
	wgX: number;
	wgY: number;
	rowsPerWg: number;
}

export interface SlabStreamingMoePipelines {
	readonly usesSubgroups: boolean;
	readonly q25GateUp: GPUComputePipeline;
	readonly q25Down: GPUComputePipeline;
	readonly q3GateUp: GPUComputePipeline;
	readonly q3Down: GPUComputePipeline;
	readonly reduceTopK: GPUComputePipeline;
	readonly fusedTopKSconvAdd: GPUComputePipeline;
	readonly q25GateUpSpec: Required<SlabMoeKernelSpec>;
	readonly q25DownSpec: Required<SlabMoeKernelSpec>;
	readonly q3GateUpSpec: Required<SlabMoeKernelSpec>;
	readonly q3DownSpec: Required<SlabMoeKernelSpec>;
}

export interface SlabStreamingMoePipelineOptions {
	forceWorkgroupFallback?: boolean;
	gateCap?: number;
	upCap?: number;
	q25GateUp?: Partial<Omit<SlabMoeKernelSpec, "format" | "useSubgroups" | "gateCap" | "upCap">>;
	q25Down?: Partial<Omit<SlabMoeKernelSpec, "format" | "useSubgroups" | "gateCap" | "upCap">>;
	q3GateUp?: Partial<Omit<SlabMoeKernelSpec, "format" | "useSubgroups" | "gateCap" | "upCap">>;
	q3Down?: Partial<Omit<SlabMoeKernelSpec, "format" | "useSubgroups" | "gateCap" | "upCap">>;
}

const range = (n: number) => Array.from({ length: n }, (_, i) => i);

function boundedInt(name: string, val: number, min: number, max: number): void {
	if (!Number.isSafeInteger(val) || val < min || val > max) {
		throw new RangeError(`${name} (${val}) must be an integer in [${min}, ${max}]`);
	}
}

function validateGeometry(spec: Pick<SlabMoeKernelSpec, "wgThreads" | "lanesPerRow" | "rowsPerGroup">): void {
	if (spec.wgThreads !== 64 && spec.wgThreads !== 128) {
		throw new RangeError(`wgThreads (${spec.wgThreads}) must be 64 or 128`);
	}
	if (spec.lanesPerRow !== 2 && spec.lanesPerRow !== 4 && spec.lanesPerRow !== 8) {
		throw new RangeError(`lanesPerRow (${spec.lanesPerRow}) must be 2, 4, or 8`);
	}
	if (spec.wgThreads % spec.lanesPerRow !== 0) {
		throw new RangeError(`wgThreads (${spec.wgThreads}) must be divisible by lanesPerRow (${spec.lanesPerRow})`);
	}
	if (spec.rowsPerGroup !== 1 && spec.rowsPerGroup !== 2) {
		throw new RangeError(`rowsPerGroup (${spec.rowsPerGroup}) must be 1 or 2`);
	}
}

function validateSpec(spec: SlabMoeKernelSpec): void {
	if (spec.format !== "q25" && spec.format !== "q3") {
		throw new RangeError(`Unknown SlabMoeFormat "${String(spec.format)}"`);
	}
	validateGeometry(spec);
	if (spec.gateCap !== undefined && (!Number.isFinite(spec.gateCap) || spec.gateCap < 0)) {
		throw new RangeError(`gateCap (${spec.gateCap}) must be finite and >= 0`);
	}
	if (spec.upCap !== undefined && (!Number.isFinite(spec.upCap) || spec.upCap < 0)) {
		throw new RangeError(`upCap (${spec.upCap}) must be finite and >= 0`);
	}
}

function validateOp(op: "gateUp" | "down"): void {
	if (op !== "gateUp" && op !== "down") {
		throw new RangeError(`Unknown slab MoE op "${String(op)}"`);
	}
}

export function slabMoeRowsPerWg(spec: Pick<SlabMoeKernelSpec, "wgThreads" | "lanesPerRow" | "rowsPerGroup">): number {
	validateGeometry(spec);
	return (spec.wgThreads / spec.lanesPerRow) * spec.rowsPerGroup;
}

/**
 * Convert a `Q25ExpertSlabLayout` or `Q3ExpertSlabLayout` (from `inkling-stage2-envelope.ts`)
 * into a unified `SlabLayoutSlice` accepted by `slabMoeDispatch`.
 */
export function toSlabLayoutSlice(
	layout:
		| {
				format: "q25";
				hiddenSize: number;
				intermediateSize: number;
				totalBytes: number;
				gateUpPackedOffset: number;
				gateUpScOffset: number;
				downPackedOffset: number;
				downScOffset: number;
		  }
		| {
				format: "q3";
				hiddenSize: number;
				intermediateSize: number;
				totalBytes: number;
				gateUpLo2Offset: number;
				gateUpHi1Offset: number;
				gateUpScOffset: number;
				downLo2Offset: number;
				downHi1Offset: number;
				downScOffset: number;
		  },
): SlabLayoutSlice {
	if (layout.format === "q25") {
		return {
			format: "q25",
			hiddenSize: layout.hiddenSize,
			intermediateSize: layout.intermediateSize,
			totalBytes: layout.totalBytes,
			gateUpWOffset: layout.gateUpPackedOffset,
			gateUpAuxOffset: 0,
			gateUpScOffset: layout.gateUpScOffset,
			downWOffset: layout.downPackedOffset,
			downAuxOffset: 0,
			downScOffset: layout.downScOffset,
		};
	}
	return {
		format: "q3",
		hiddenSize: layout.hiddenSize,
		intermediateSize: layout.intermediateSize,
		totalBytes: layout.totalBytes,
		gateUpWOffset: layout.gateUpLo2Offset,
		gateUpAuxOffset: layout.gateUpHi1Offset,
		gateUpScOffset: layout.gateUpScOffset,
		downWOffset: layout.downLo2Offset,
		downAuxOffset: layout.downHi1Offset,
		downScOffset: layout.downScOffset,
	};
}

/**
 * Build the 32-byte `SlabMoeDims` uniform and 2D dispatch geometry (`wgY = topK`) for a
 * single-dispatch slab-indexed `Q25_G64` or `Q3_G64` MoE stage (`gateUp` or `down`).
 */
export function slabMoeDispatch(
	spec: SlabMoeKernelSpec,
	layout: SlabLayoutSlice,
	op: "gateUp" | "down",
	topK: number,
): SlabMoeDispatch {
	validateSpec(spec);
	validateOp(op);
	if (spec.format !== layout.format) {
		throw new RangeError(`SlabMoeKernelSpec format (${spec.format}) !== layout format (${layout.format})`);
	}
	boundedInt("topK", topK, 1, 255);
	const rows = op === "gateUp" ? layout.intermediateSize : layout.hiddenSize;
	const cols = op === "gateUp" ? layout.hiddenSize : layout.intermediateSize;
	boundedInt("rows", rows, 1, 0xffffff);
	boundedInt("cols", cols, 128, 0xffffff);
	if (cols % 128 !== 0) {
		throw new RangeError(`Slab ${spec.format} streaming requires cols (${cols}) divisible by 128`);
	}

	const wOff = op === "gateUp" ? layout.gateUpWOffset : layout.downWOffset;
	const auxOff = op === "gateUp" ? layout.gateUpAuxOffset : layout.downAuxOffset;
	const scOff = op === "gateUp" ? layout.gateUpScOffset : layout.downScOffset;
	for (const [label, bytes] of [
		["totalBytes", layout.totalBytes],
		["wOffset", wOff],
		["auxOffset", auxOff],
		["scOffset", scOff],
	] as const) {
		if (!Number.isSafeInteger(bytes) || bytes < 0 || bytes % 4 !== 0) {
			throw new RangeError(`Slab ${label} (${bytes}) must be a non-negative multiple of 4`);
		}
	}
	if (layout.totalBytes < 4 || layout.totalBytes / 4 > 0xffffffff) {
		throw new RangeError(`Slab totalBytes (${layout.totalBytes}) must fit in positive u32 word stride`);
	}
	const matrixRows = op === "gateUp" ? 2 * rows : rows;
	const wBytes =
		spec.format === "q25"
			? matrixRows * (cols / 64) * Q25_WORDS_PER_GROUP * 4
			: matrixRows * (cols / 16) * 4;
	const auxBytes = spec.format === "q3" ? matrixRows * (cols / 32) * 4 : 0;
	const scBytes = matrixRows * (cols / 128) * 4;
	if (
		wOff + wBytes > layout.totalBytes ||
		auxOff + auxBytes > layout.totalBytes ||
		scOff + scBytes > layout.totalBytes
	) {
		throw new RangeError(`Slab ${spec.format} ${op} section offsets exceed totalBytes (${layout.totalBytes})`);
	}

	const wStride = spec.format === "q25" ? cols / 64 : cols / 32;
	const scWordsPerRow = cols / 128;
	const xVec4Stride = cols / 4;
	const rowsPerWg = slabMoeRowsPerWg(spec);

	const ab = new ArrayBuffer(32);
	new Uint32Array(ab).set([
		rows,
		wStride,
		scWordsPerRow,
		xVec4Stride,
		layout.totalBytes / 4,
		wOff / 4,
		auxOff / 4,
		scOff / 4,
	]);
	return {
		uniform: ab,
		wgX: Math.ceil(rows / rowsPerWg),
		wgY: topK,
		rowsPerWg,
	};
}

const LM5_CONST_LEVELS_WGSL = `const LM5_LVL = array<f32, 5>(${Q25_LM5_LEVELS.map((v) => v.toFixed(6)).join(", ")});`;

const COMMON_SLAB_WGSL = /* wgsl */ `
struct SlabMoeDims {
	rows: u32,
	wStride: u32,
	scWordsPerRow: u32,
	xVec4Stride: u32,
	slotStrideU32: u32,
	wBaseU32: u32,
	auxBaseU32: u32,
	scBaseU32: u32,
}

fn sigmoid_safe(x: f32) -> f32 {
	let s = 1.0 / (1.0 + exp(-abs(x)));
	return select(1.0 - s, s, x >= 0.0);
}
`;

const Q3_DOT16_WGSL = /* wgsl */ `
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
`;

const softcapExpr = (x: string, c: number) =>
	c > 0 ? `(${c.toFixed(6)} * tanh(clamp(${x} / ${c.toFixed(6)}, -20.0, 20.0)))` : x;

function emitWorkgroupReduce(lanes: number, accExpr: string, outVar: string, declare: boolean): string {
	const steps: string[] = [];
	steps.push(`\tshRed[redBase + kLane] = ${accExpr};`);
	steps.push(`\tworkgroupBarrier();`);
	for (let s = lanes >> 1; s >= 2; s >>= 1) {
		steps.push(`\tif (kLane < ${s}u) { shRed[redBase + kLane] += shRed[redBase + kLane + ${s}u]; }`);
		steps.push(`\tworkgroupBarrier();`);
	}
	steps.push(declare ? `\tlet ${outVar} = shRed[redBase] + shRed[redBase + 1u];` : `\t${outVar} = shRed[redBase] + shRed[redBase + 1u];`);
	steps.push(`\tworkgroupBarrier();`);
	return steps.join("\n");
}

function emitReduce(lanes: number, accExpr: string, outVar: string, useSubgroups: boolean): string {
	if (!useSubgroups) return emitWorkgroupReduce(lanes, accExpr, outVar, true);
	const xorSteps: string[] = [];
	for (let m = lanes >> 1; m >= 1; m >>= 1) {
		xorSteps.push(`\t\t${outVar} += subgroupShuffleXor(${outVar}, ${m}u);`);
	}
	// A partial subgroup never visits the missing lanes, so the shuffle would
	// store a short dot. Those rows use the workgroup sum instead.
	return `\tvar ${outVar}: f32;\n\tif (fullSubgroups) {\n\t\t${outVar} = ${accExpr};\n${xorSteps.join("\n")}\n\t} else {\n${emitWorkgroupReduce(lanes, accExpr, outVar, false)}\n\t}`;
}

/**
 * Generate a single-dispatch (`wgY = topK`) slab-indexed WGSL shader for `Q25_G64` or `Q3_G64`.
 *
 * Bindings (unified single `Slab` buffer keeps binding count tiny):
 *   gateUp (4 storage + 1 uniform):
 *     0 Slab(u32), 1 X(vec4<f32>), 2 Act(f32), 3 d(uniform), 4 SlotIds(u32)
 *   down   (5 storage + 1 uniform):
 *     0 Slab(u32), 1 Act(vec4<f32>), 2 PartialOut(f32), 3 d(uniform), 4 SlotIds(u32), 5 Gates(f32)
 */
export function slabStreamingMoeWGSL(spec: SlabMoeKernelSpec, op: "gateUp" | "down"): string {
	validateSpec(spec);
	validateOp(op);
	const isGateUp = op === "gateUp";
	const isQ25 = spec.format === "q25";
	const useSg = spec.useSubgroups ?? true;
	const L = spec.lanesPerRow;
	const G = spec.wgThreads / L;
	const R = spec.rowsPerGroup;
	const gCap = spec.gateCap ?? 4.0;
	const uCap = spec.upCap ?? 25.0;

	const bindings = [
		`@group(0) @binding(0) var<storage, read> Slab: array<u32>;`,
		`@group(0) @binding(1) var<storage, read> X: array<vec4<f32>>;`,
		`@group(0) @binding(2) var<storage, read_write> Y: array<f32>;`,
		`@group(0) @binding(3) var<uniform> d: SlabMoeDims;`,
		`@group(0) @binding(4) var<storage, read> SlotIds: array<u32>;`,
	];
	if (!isGateUp) {
		bindings.push(`@group(0) @binding(5) var<storage, read> Gates: array<f32>;`);
	}

	const wgVars: string[] = [];
	if (isQ25) wgVars.push(`var<workgroup> lm5Quad: array<vec2<u32>, 625>;`);
	wgVars.push(`var<workgroup> shRed: array<f32, ${spec.wgThreads}>;`);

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
						`\tlet rClamped${r} = min(outRow + ${r}u, d.rows - 1u); let rowG${r} = 2u * rClamped${r}; let rowU${r} = rowG${r} + 1u; var accG${r} = 0.0; var accU${r} = 0.0;`,
				)
				.join("\n")
		: range(R)
				.map((r) => `\tlet row${r} = min(outRow + ${r}u, d.rows - 1u); var acc${r} = 0.0;`)
				.join("\n");

	let extraDecls = "";
	let prologue = "";
	let innerLoop = "";

	if (isQ25) {
		extraDecls = `${LM5_CONST_LEVELS_WGSL}
fn dot_q25_quad(c: u32, x: vec4<f32>) -> f32 {
	let q = lm5Quad[c];
	return dot(unpack2x16float(q.x), x.xy) + dot(unpack2x16float(q.y), x.zw);
}`;
		prologue = /* wgsl */ `
	{
		let tid = lid.y * LANES_PER_ROW + lid.x;
		for (var idx = tid; idx < 625u; idx += WG_THREADS) {
			let q0 = (idx * 52429u) >> 18u; let d0 = idx - q0 * 5u;
			let q1 = (q0 * 52429u) >> 18u;  let d1 = q0 - q1 * 5u;
			let q2 = (q1 * 52429u) >> 18u;  let d2 = q1 - q2 * 5u;
			let d3 = q2;
			lm5Quad[idx] = vec2<u32>(
				pack2x16float(vec2<f32>(LM5_LVL[d0], LM5_LVL[d1])),
				pack2x16float(vec2<f32>(LM5_LVL[d2], LM5_LVL[d3])),
			);
		}
	}
	workgroupBarrier();`;

		if (!isGateUp && R === 1) {
			// Hoisted MLP=5 single-row lazy X streaming loop (exact match to 4.92 ms Q25 down kernel)
			innerLoop = /* wgsl */ `
	for (var gi = kLane; gi < d.wStride; gi += ${L}u) {
		let xb = xOff + gi * 16u;
		let scW = gi >> 1u;
		let hiHalf = (gi & 1u) != 0u;
		let pBase = wBase + (row0 * d.wStride + gi) * ${Q25_WORDS_PER_GROUP}u;
		let w0 = Slab[pBase];
		let w1 = Slab[pBase + 1u];
		let w2 = Slab[pBase + 2u];
		let w3 = Slab[pBase + 3u];
		let w4 = Slab[pBase + 4u];
		let scp = unpack2x16float(Slab[scBase + row0 * d.scWordsPerRow + scW]);
		let sc = select(scp.x, scp.y, hiHalf);
		let q15 = (w0 >> 30u) | ((w1 >> 30u) << 2u) | ((w2 >> 30u) << 4u) | ((w3 >> 30u) << 6u) | ((w4 >> 30u) << 8u);
		var q = dot_q25_quad(w0 & 0x3ffu, X[xb]) + dot_q25_quad((w0 >> 10u) & 0x3ffu, X[xb + 1u]) + dot_q25_quad((w0 >> 20u) & 0x3ffu, X[xb + 2u]);
		q += dot_q25_quad(w1 & 0x3ffu, X[xb + 3u]) + dot_q25_quad((w1 >> 10u) & 0x3ffu, X[xb + 4u]) + dot_q25_quad((w1 >> 20u) & 0x3ffu, X[xb + 5u]);
		q += dot_q25_quad(w2 & 0x3ffu, X[xb + 6u]) + dot_q25_quad((w2 >> 10u) & 0x3ffu, X[xb + 7u]) + dot_q25_quad((w2 >> 20u) & 0x3ffu, X[xb + 8u]);
		q += dot_q25_quad(w3 & 0x3ffu, X[xb + 9u]) + dot_q25_quad((w3 >> 10u) & 0x3ffu, X[xb + 10u]) + dot_q25_quad((w3 >> 20u) & 0x3ffu, X[xb + 11u]);
		q += dot_q25_quad(w4 & 0x3ffu, X[xb + 12u]) + dot_q25_quad((w4 >> 10u) & 0x3ffu, X[xb + 13u]) + dot_q25_quad((w4 >> 20u) & 0x3ffu, X[xb + 14u]);
		q += dot_q25_quad(q15, X[xb + 15u]);
		acc0 += sc * q;
	}`;
		} else {
			innerLoop = /* wgsl */ `
	for (var gi = kLane; gi < d.wStride; gi += ${L}u) {
		let xb = xOff + gi * 16u;
		let scW = gi >> 1u;
		let hiHalf = (gi & 1u) != 0u;
${range(R)
	.flatMap((r) =>
		streams.map(
			([acc, row]) =>
				`\t\tlet pBase_${acc}_${r} = wBase + (${row}${r} * d.wStride + gi) * ${Q25_WORDS_PER_GROUP}u; var q_${acc}_${r} = 0.0; var q15_${acc}_${r} = 0u;`,
		),
	)
	.join("\n")}
${range(5)
	.map((wIdx) => /* wgsl */ `		{
			let xa = X[xb + ${wIdx * 3}u]; let xb_ = X[xb + ${wIdx * 3 + 1}u]; let xc = X[xb + ${wIdx * 3 + 2}u];
${range(R)
	.flatMap((r) =>
		streams.map(
			([acc]) => /* wgsl */ `			{
				let w = Slab[pBase_${acc}_${r} + ${wIdx}u];
				q_${acc}_${r} += dot_q25_quad(w & 0x3ffu, xa) + dot_q25_quad((w >> 10u) & 0x3ffu, xb_) + dot_q25_quad((w >> 20u) & 0x3ffu, xc);
				q15_${acc}_${r} |= ((w >> 30u) << ${wIdx * 2}u);
			}`,
		),
	)
	.join("\n")}
		}`)
	.join("\n")}
		{
			let xLast = X[xb + 15u];
${range(R)
	.flatMap((r) =>
		streams.map(
			([acc, row]) => /* wgsl */ `			{
				let scp = unpack2x16float(Slab[scBase + ${row}${r} * d.scWordsPerRow + scW]);
				let sc = select(scp.x, scp.y, hiHalf);
				${acc}${r} += sc * (q_${acc}_${r} + dot_q25_quad(q15_${acc}_${r}, xLast));
			}`,
		),
	)
	.join("\n")}
		}
	}`;
		}
	} else {
		// Q3_G64 (32 weights/lane/iter: 2 x u32 Lo + 1 x u32 Hi + f16 Sc — exact match to 5.70 ms Q3 streaming kernel)
		extraDecls = Q3_DOT16_WGSL;
		innerLoop = /* wgsl */ `
	for (var pi = kLane; pi < d.wStride; pi += ${L}u) {
		let xb = xOff + pi * 8u;
		let x0 = X[xb];      let x1 = X[xb + 1u];
		let x2 = X[xb + 2u]; let x3 = X[xb + 3u];
		let x4 = X[xb + 4u]; let x5 = X[xb + 5u];
		let x6 = X[xb + 6u]; let x7 = X[xb + 7u];
		let sv = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
		let xSum = sv.x + sv.y + sv.z + sv.w;
		let scW = pi >> 2u;
		let hiHalf = (pi & 2u) != 0u;
${range(R)
	.flatMap((r) =>
		streams.map(
			([acc, row]) => /* wgsl */ `		{
			let rOff = ${row}${r} * d.wStride + pi;
			let loOff = wBase + rOff * 2u;
			let lo0 = Slab[loOff];
			let lo1 = Slab[loOff + 1u];
			let hi = Slab[auxBase + rOff];
			let scp = unpack2x16float(Slab[scBase + ${row}${r} * d.scWordsPerRow + scW]);
			let sc = select(scp.x, scp.y, hiHalf);
			let q = dot16_q3(lo0, hi, x0, x1, x2, x3) + dot16_q3(lo1, hi >> 4u, x4, x5, x6, x7);
			${acc}${r} += sc * (255.0 * q - 3.5 * xSum);
		}`,
		),
	)
	.join("\n")}
	}`;
	}

	const postScaleExpr = isGateUp ? "1.0" : "Gates[route]";
	const reduceAndStore = range(R)
		.map((r) => {
			if (isGateUp) {
				const rG = emitReduce(L, `accG${r}`, `sg_${r}`, useSg);
				const rU = emitReduce(L, `accU${r}`, `su_${r}`, useSg);
				const situ = `${softcapExpr(`sg_${r}`, gCap)} * sigmoid_safe(sg_${r}) * ${softcapExpr(`su_${r}`, uCap)}`;
				return /* wgsl */ `${rG}
${rU}
	if (kLane == 0u && outRow + ${r}u < d.rows) {
		Y[route * d.rows + outRow + ${r}u] = ${situ};
	}`;
			}
			const rD = emitReduce(L, `acc${r} * effScale`, `sd_${r}`, useSg);
			return /* wgsl */ `${rD}
	if (kLane == 0u && outRow + ${r}u < d.rows) {
		Y[route * d.rows + outRow + ${r}u] = sd_${r};
	}`;
		})
		.join("\n");

	// Pick the lane before the dot. A full subgroup count keeps the stride-4
	// map on the row. A partial count skips columns inside subgroupShuffleXor,
	// so those rows use local ids and the workgroup sum.
	const laneSetup = useSg
		? `	let fullSubgroups = sgCount == WG_THREADS / sgSize;\n	let kLane = select(lid.x, sgLane % LANES_PER_ROW, fullSubgroups);\n	let grp = select(lid.y, sgId * (sgSize / LANES_PER_ROW) + sgLane / LANES_PER_ROW, fullSubgroups);\n	let redBase = grp * LANES_PER_ROW;`
		: `	let kLane = lid.x;\n	let grp = lid.y;\n	let redBase = grp * LANES_PER_ROW;`;
	const entry = useSg
		? `@compute @workgroup_size(${L}, ${G}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(subgroup_id) sgId: u32, @builtin(subgroup_invocation_id) sgLane: u32, @builtin(subgroup_size) sgSize: u32, @builtin(num_subgroups) sgCount: u32) {`
		: `@compute @workgroup_size(${L}, ${G}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {`;

	return /* wgsl */ `${useSg ? "enable subgroups;\nrequires subgroup_id;\ndiagnostic(off, subgroup_uniformity);\n" : ""}const LANES_PER_ROW: u32 = ${L}u;
const WG_THREADS: u32 = ${spec.wgThreads}u;
${COMMON_SLAB_WGSL}
${bindings.join("\n")}
${wgVars.join("\n")}
${extraDecls}

${entry}
${laneSetup}
	let route = wg.y;
	let slot = SlotIds[route];
	let slotOff = slot * d.slotStrideU32;
	let wBase = slotOff + d.wBaseU32;
	${isQ25 ? "" : "let auxBase = slotOff + d.auxBaseU32;"}
	let scBase = slotOff + d.scBaseU32;
	let xOff = ${isGateUp ? "0u" : "route * d.xVec4Stride"};
${prologue}
	let outRow = (wg.x * ${G}u + grp) * ${R}u;
	let effScale = ${postScaleExpr};
${rowInit}
${innerLoop}
${reduceAndStore}
}`;
}

export function createSlabStreamingMoePipeline(
	device: GPUDevice,
	spec: SlabMoeKernelSpec,
	op: "gateUp" | "down",
): GPUComputePipeline {
	validateSpec(spec);
	validateOp(op);
	const code = slabStreamingMoeWGSL(spec, op);
	const tag = `slab_${spec.format}_${op}_L${spec.lanesPerRow}_R${spec.rowsPerGroup}_T${spec.wgThreads}_${spec.useSubgroups === false ? "wg" : "sg"}`;
	return device.createComputePipeline({
		label: tag,
		layout: "auto",
		compute: { module: device.createShaderModule({ label: tag, code }), entryPoint: "main" },
	});
}

/**
 * Create the complete single-dispatch (`wgY = topK`) slab-indexed streaming MoE pipeline bundle
 * for both `Q25_G64` and `Q3_G64` plus the shared `reduceTopK` and fused `sconv + residual` epilogues.
 */
export function createSlabStreamingMoePipelines(
	device: GPUDevice,
	opts: SlabStreamingMoePipelineOptions = {},
): SlabStreamingMoePipelines {
	const adapterInfo = (
		device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }
	).adapterInfo;
	const hasSubgroupId = globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("subgroup_id") ?? false;
	const gateCap = opts.gateCap ?? 4.0;
	const upCap = opts.upCap ?? 25.0;

	// Shuffle is valid only when subgroup size is fixed, divisible by the row width, and divides wgThreads.
	const resolveSg = (lanes: number, wgThreads: number) => {
		const min = adapterInfo?.subgroupMinSize;
		const max = adapterInfo?.subgroupMaxSize;
		return (
			!opts.forceWorkgroupFallback &&
			device.features.has("subgroups") &&
			hasSubgroupId &&
			min !== undefined &&
			max === min &&
			min % lanes === 0 &&
			wgThreads % min === 0
		);
	};

	// Default geometries match the measured Metal-3 winners:
	//   Q25: L=8/4, R=1, T=128 (4.92 ms, 213.8 GB/s)
	//   Q3:  L=8/4, R=2, T=128 (5.70 ms, 217.9 GB/s)
	const q25GateUpLanes = (opts.q25GateUp?.lanesPerRow ?? 8) as 2 | 4 | 8;
	const q25DownLanes = (opts.q25Down?.lanesPerRow ?? 4) as 2 | 4 | 8;
	const q3GateUpLanes = (opts.q3GateUp?.lanesPerRow ?? 8) as 2 | 4 | 8;
	const q3DownLanes = (opts.q3Down?.lanesPerRow ?? 4) as 2 | 4 | 8;
	const q25GateUpThreads = (opts.q25GateUp?.wgThreads ?? 128) as 64 | 128;
	const q25DownThreads = (opts.q25Down?.wgThreads ?? 128) as 64 | 128;
	const q3GateUpThreads = (opts.q3GateUp?.wgThreads ?? 128) as 64 | 128;
	const q3DownThreads = (opts.q3Down?.wgThreads ?? 128) as 64 | 128;

	const q25GateUpSpec: Required<SlabMoeKernelSpec> = {
		format: "q25",
		lanesPerRow: q25GateUpLanes,
		rowsPerGroup: (opts.q25GateUp?.rowsPerGroup ?? 1) as 1 | 2,
		wgThreads: q25GateUpThreads,
		useSubgroups: resolveSg(q25GateUpLanes, q25GateUpThreads),
		gateCap,
		upCap,
	};
	const q25DownSpec: Required<SlabMoeKernelSpec> = {
		format: "q25",
		lanesPerRow: q25DownLanes,
		rowsPerGroup: (opts.q25Down?.rowsPerGroup ?? 1) as 1 | 2,
		wgThreads: q25DownThreads,
		useSubgroups: resolveSg(q25DownLanes, q25DownThreads),
		gateCap,
		upCap,
	};
	const q3GateUpSpec: Required<SlabMoeKernelSpec> = {
		format: "q3",
		lanesPerRow: q3GateUpLanes,
		rowsPerGroup: (opts.q3GateUp?.rowsPerGroup ?? 2) as 1 | 2,
		wgThreads: q3GateUpThreads,
		useSubgroups: resolveSg(q3GateUpLanes, q3GateUpThreads),
		gateCap,
		upCap,
	};
	const q3DownSpec: Required<SlabMoeKernelSpec> = {
		format: "q3",
		lanesPerRow: q3DownLanes,
		rowsPerGroup: (opts.q3Down?.rowsPerGroup ?? 2) as 1 | 2,
		wgThreads: q3DownThreads,
		useSubgroups: resolveSg(q3DownLanes, q3DownThreads),
		gateCap,
		upCap,
	};

	const mkSimple = (label: string, code: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
		});

	return {
		usesSubgroups:
			q25GateUpSpec.useSubgroups &&
			q25DownSpec.useSubgroups &&
			q3GateUpSpec.useSubgroups &&
			q3DownSpec.useSubgroups,
		q25GateUp: createSlabStreamingMoePipeline(device, q25GateUpSpec, "gateUp"),
		q25Down: createSlabStreamingMoePipeline(device, q25DownSpec, "down"),
		q3GateUp: createSlabStreamingMoePipeline(device, q3GateUpSpec, "gateUp"),
		q3Down: createSlabStreamingMoePipeline(device, q3DownSpec, "down"),
		reduceTopK: mkSimple("slab_moe_reduce_topk", STREAMING_REDUCE_TOPK_WGSL),
		fusedTopKSconvAdd: mkSimple("slab_moe_fused_topk_sconv_add", STREAMING_FUSED_TOPK_SCONV_ADD_WGSL),
		q25GateUpSpec,
		q25DownSpec,
		q3GateUpSpec,
		q3DownSpec,
	};
}
