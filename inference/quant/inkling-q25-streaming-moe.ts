// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/quant/inkling-q25-streaming-moe.ts
//
// Track B (2b.1, purely additive) + Track A bytes-lever enabler:
// High-occupancy direct K=1 streaming `Q25_G64` (2.75 bpw, 5-level symmetric Lloyd-Max LM5)
// WebGPU MoE expert kernels reading the EXACT already-landed `Q25PackedTensor` bitstream from
// `inference/quant/inkling-mixed-moe-quant.ts` with zero repacking and zero quality change
// (`93.6%` real-checkpoint code top-1 / `89.6%` prose top-1 for `balanced-9.3gib`, #1116).
//
// Decode strategies benchmarked head-to-head on cold DRAM (H=2304, I=1152, topK=8):
//   - "pair_const" : 1 exact multiply-shift `pHi = (c * 1311u) >> 15u; pLo = c - pHi * 25u` +
//                    compile-time 25-entry `const LM5_PAIR` (`vec2<f32>`), zero barriers, zero SRAM.
//   - "pair_wg"    : Same 1 multiply-shift + 200-byte `var<workgroup> lm5Pair[25]` SRAM LUT.
//   - "quad_f16"   : 5 KB `var<workgroup> lm5Quad[625]` (`vec2<u32>` packed 4x f16) indexed directly
//                    by 10-bit code `c` — ZERO integer multiply/shift/mod/poly per quad!
//   - "poly"       : Direct K=1 streaming ablation with register-only polynomial (no LUT).
//
// All shaders use <= 6 storage buffers per stage, direct `Ids[wg.y]` routing (zero `buildTiles` /
// 8-branch K-step ladder), parallel `wg.y = topK` `down`, 4 live X-registers at a time (LM5 is
// zero-centered with zero `xSum` overhead), and subgroup + portable uniform-barrier `wg` fallbacks.

import { Q25_LM5_LEVELS, Q25_WORDS_PER_GROUP } from "./inkling-mixed-moe-quant.ts";

export type Q25DecodeMode = "pair_const" | "pair_wg" | "quad_f16" | "poly";

export interface Q25StreamingSpec {
	decodeMode: Q25DecodeMode;
	/** Sub-group lanes cooperating on one output row/pair (2, 4, or 8). */
	lanesPerRow: 2 | 4 | 8;
	/** Output rows (`down`) or gate/up pairs (`gateUp`) per sub-group (1 or 2). */
	rowsPerGroup: 1 | 2;
	/** Workgroup size (64 or 128). */
	wgThreads: 64 | 128;
	/**
	 * Subgroup shuffle XOR fast path (false forces the uniform-barrier workgroup sum).
	 * The shuffle runs only when the subgroup count shows every lane participated.
	 * Any other count uses local ids and the workgroup sum, chosen before the dot.
	 */
	useSubgroups?: boolean;
	/** Inkling 2 Mini SiTU softcaps (gateCap = 4.0, upCap = 25.0; 0 = uncapped). */
	gateCap?: number;
	upCap?: number;
	/**
	 * Strict 0-ULP two-accumulator reduction for `down` with `lanesPerRow = 2` and `rowsPerGroup = 1`.
	 * Splits each lane's loop into even/odd `gi & 2u` halves and inserts a bilateral FMA-contraction
	 * barrier so `((s0 + s2) + (s1 + s3))` matches the default `lanesPerRow = 4` rounding bit-for-bit.
	 */
	exactL4Order?: boolean;
}

export interface Q25StreamingDispatch {
	uniform: ArrayBuffer;
	wgX: number;
	wgY: number;
	rowsPerWg: number;
}

export interface Q25StreamingPipelines {
	readonly usesSubgroups: boolean;
	readonly gateUp: GPUComputePipeline;
	readonly down: GPUComputePipeline;
	readonly gateUpSpec: Required<Q25StreamingSpec>;
	readonly downSpec: Required<Q25StreamingSpec>;
}

export interface Q25StreamingPipelineOptions {
	forceWorkgroupFallback?: boolean;
	gateCap?: number;
	upCap?: number;
	gateUp?: Partial<Omit<Q25StreamingSpec, "useSubgroups" | "gateCap" | "upCap">>;
	down?: Partial<Omit<Q25StreamingSpec, "useSubgroups" | "gateCap" | "upCap">>;
}

const range = (n: number) => Array.from({ length: n }, (_, i) => i);

function boundedInt(name: string, val: number, min: number, max: number): void {
	if (!Number.isSafeInteger(val) || val < min || val > max) {
		throw new RangeError(`${name} (${val}) must be an integer in [${min}, ${max}]`);
	}
}

function validateGeometry(spec: Pick<Q25StreamingSpec, "wgThreads" | "lanesPerRow" | "rowsPerGroup">): void {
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

function validateSpec(spec: Q25StreamingSpec): void {
	if (
		spec.decodeMode !== "pair_const" &&
		spec.decodeMode !== "pair_wg" &&
		spec.decodeMode !== "quad_f16" &&
		spec.decodeMode !== "poly"
	) {
		throw new RangeError(`Unknown Q25DecodeMode "${String(spec.decodeMode)}"`);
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
		throw new RangeError(`Unknown Q25 streaming op "${String(op)}"`);
	}
}

export function q25StreamingRowsPerWg(spec: Pick<Q25StreamingSpec, "wgThreads" | "lanesPerRow" | "rowsPerGroup">): number {
	validateGeometry(spec);
	return (spec.wgThreads / spec.lanesPerRow) * spec.rowsPerGroup;
}

/**
 * Uniform buffer (16 bytes) and 2D dispatch geometry for direct K=1 streaming `Q25_G64`.
 *   d.rows:         output rows per expert (`I` for gateUp, `H` for down)
 *   d.groupsPerRow: `cols / 64` (36 for H=2304, 18 for I=1152)
 *   d.scWordsPerRow:`cols / 128` (18 for H=2304, 9 for I=1152)
 *   d.xVec4Stride:  `cols / 4` (vec4<f32> stride per route for `down`)
 */
export function q25StreamingDispatch(
	spec: Q25StreamingSpec,
	rows: number,
	cols: number,
	topK: number,
): Q25StreamingDispatch {
	validateSpec(spec);
	boundedInt("rows", rows, 1, 0xffffff);
	boundedInt("cols", cols, 128, 0xffffff);
	boundedInt("topK", topK, 1, 255);
	if (cols % 128 !== 0) throw new RangeError(`Q25_G64 streaming requires cols (${cols}) divisible by 128`);
	const rowsPerWg = q25StreamingRowsPerWg(spec);
	const ab = new ArrayBuffer(16);
	new Uint32Array(ab).set([rows, cols / 64, cols / 128, cols / 4]);
	return {
		uniform: ab,
		wgX: Math.ceil(rows / rowsPerWg),
		wgY: topK,
		rowsPerWg,
	};
}

function buildConstLm5PairsWGSL(): string {
	const entries: string[] = [];
	for (let d1 = 0; d1 < 5; d1++) {
		for (let d0 = 0; d0 < 5; d0++) {
			entries.push(`vec2<f32>(${Q25_LM5_LEVELS[d0]!.toFixed(6)}, ${Q25_LM5_LEVELS[d1]!.toFixed(6)})`);
		}
	}
	return `const LM5_PAIR = array<vec2<f32>, 25>(\n\t${entries.join(",\n\t")}\n);`;
}

const LM5_CONST_LEVELS_WGSL = `const LM5_LVL = array<f32, 5>(${Q25_LM5_LEVELS.map((v) => v.toFixed(6)).join(", ")});`;

const COMMON_Q25_STREAM_WGSL = /* wgsl */ `
struct Q25StreamDims {
	rows: u32,
	groupsPerRow: u32,
	scWordsPerRow: u32,
	xVec4Stride: u32,
}

fn sigmoid_safe(x: f32) -> f32 {
	let s = 1.0 / (1.0 + exp(-abs(x)));
	return select(1.0 - s, s, x >= 0.0);
}
`;

const softcapExpr = (x: string, c: number) =>
	c > 0 ? `(${c.toFixed(6)} * tanh(clamp(${x} / ${c.toFixed(6)}, -20.0, 20.0)))` : x;

function emitDecodeHelpers(mode: Q25DecodeMode): { decls: string; wgVars: string; prologue: string; dotQuadFn: string } {
	if (mode === "pair_const") {
		return {
			decls: buildConstLm5PairsWGSL(),
			wgVars: "",
			prologue: "",
			dotQuadFn: /* wgsl */ `
fn dot_q25_quad(c: u32, x: vec4<f32>) -> f32 {
	// Exact floor(c / 25) for all 0..624: 624 * 1311 = 818064 -> >> 15 = 24; 25 * 1311 = 32775 -> >> 15 = 1
	let pHi = (c * 1311u) >> 15u;
	let pLo = c - pHi * 25u;
	return dot(LM5_PAIR[pLo], x.xy) + dot(LM5_PAIR[pHi], x.zw);
}`,
		};
	}
	if (mode === "pair_wg") {
		return {
			decls: LM5_CONST_LEVELS_WGSL,
			wgVars: "var<workgroup> lm5Pair: array<vec2<f32>, 25>;",
			prologue: /* wgsl */ `
	{
		let tid = lid.y * LANES_PER_ROW + lid.x;
		if (tid < 25u) {
			let d1 = (tid * 52429u) >> 18u;
			let d0 = tid - d1 * 5u;
			lm5Pair[tid] = vec2<f32>(LM5_LVL[d0], LM5_LVL[d1]);
		}
	}
	workgroupBarrier();`,
			dotQuadFn: /* wgsl */ `
fn dot_q25_quad(c: u32, x: vec4<f32>) -> f32 {
	let pHi = (c * 1311u) >> 15u;
	let pLo = c - pHi * 25u;
	return dot(lm5Pair[pLo], x.xy) + dot(lm5Pair[pHi], x.zw);
}`,
		};
	}
	if (mode === "quad_f16") {
		return {
			decls: LM5_CONST_LEVELS_WGSL,
			wgVars: "var<workgroup> lm5Quad: array<vec2<u32>, 625>;",
			prologue: /* wgsl */ `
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
	workgroupBarrier();`,
			dotQuadFn: /* wgsl */ `
fn dot_q25_quad(c: u32, x: vec4<f32>) -> f32 {
	let q = lm5Quad[c];
	return dot(unpack2x16float(q.x), x.xy) + dot(unpack2x16float(q.y), x.zw);
}`,
		};
	}
	// mode === "poly" (register-only ablation, zero LUT, zero barriers)
	return {
		decls: "",
		wgVars: "",
		prologue: "",
		dotQuadFn: /* wgsl */ `
fn dot_q25_quad(c: u32, x: vec4<f32>) -> f32 {
	let q0 = (c * 52429u) >> 18u; let d0 = f32(i32(c - q0 * 5u) - 2);
	let q1 = (q0 * 52429u) >> 18u; let d1 = f32(i32(q0 - q1 * 5u) - 2);
	let q2 = (q1 * 52429u) >> 18u; let d2 = f32(i32(q1 - q2 * 5u) - 2);
	let d3 = f32(i32(q2) - 2);
	let t = vec4<f32>(d0, d1, d2, d3);
	let w = t * (vec4<f32>(0.732102) + vec4<f32>(0.032493) * t * t);
	return dot(w, x);
}`,
	};
}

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

function emitWorkgroupReduceExactL4(outVar: string, declare: boolean): string {
	return [
		`\tshRed[redBase + kLane] = acc0A * effScale;`,
		`\tworkgroupBarrier();`,
		`\tlet _sA = shRed[redBase + kLane];`,
		`\tworkgroupBarrier();`,
		`\tshRed[redBase + kLane] = acc0B * effScale;`,
		`\tworkgroupBarrier();`,
		`\tlet _sB = shRed[redBase + kLane];`,
		`\tworkgroupBarrier();`,
		`\tshRed[redBase + kLane] = _sA + _sB;`,
		`\tworkgroupBarrier();`,
		declare
			? `\tlet ${outVar} = shRed[redBase] + shRed[redBase + 1u];`
			: `\t${outVar} = shRed[redBase] + shRed[redBase + 1u];`,
		`\tworkgroupBarrier();`,
	].join("\n");
}

function emitReduce(lanes: number, accExpr: string, outVar: string, useSubgroups: boolean, exact2Acc = false): string {
	if (exact2Acc) {
		if (!useSubgroups) return emitWorkgroupReduceExactL4(outVar, true);
		return `\tvar ${outVar}: f32;\n\tif (fullSubgroups) {\n\t\t${outVar} = subgroupShuffleXor(acc0A * effScale, 0u) + subgroupShuffleXor(acc0B * effScale, 0u);\n\t\t${outVar} += subgroupShuffleXor(${outVar}, 1u);\n\t} else {\n${emitWorkgroupReduceExactL4(outVar, false)}\n\t}`;
	}
	if (!useSubgroups) return emitWorkgroupReduce(lanes, accExpr, outVar, true);
	const xorSteps: string[] = [];
	for (let m = lanes >> 1; m >= 1; m >>= 1) {
		xorSteps.push(`\t\t${outVar} += subgroupShuffleXor(${outVar}, ${m}u);`);
	}
	return `\tvar ${outVar}: f32;\n\tif (fullSubgroups) {\n\t\t${outVar} = ${accExpr};\n${xorSteps.join("\n")}\n\t} else {\n${emitWorkgroupReduce(lanes, accExpr, outVar, false)}\n\t}`;
}

/**
 * Generate direct K=1 streaming `Q25_G64` WGSL shader (`gateUp` or parallel `wg.y=topK` `down`).
 * Bindings:
 *   gateUp (5 storage): 0 Packed(u32), 1 Sc(u32), 2 X(vec4<f32>), 3 Act(f32), 4 d(uniform), 5 Ids(u32)
 *   down   (6 storage): 0 Packed(u32), 1 Sc(u32), 2 Act(vec4<f32>), 3 PartialOut(f32), 4 d(uniform), 5 Ids(u32), 6 Gates(f32)
 */
export function q25StreamingWGSL(spec: Q25StreamingSpec, op: "gateUp" | "down", pairedTopK = 0): string {
	return emitQ25Stream(spec, op, pairedTopK, 0);
}

/**
 * Two independent decode rows. Bind the existing KStepExpertTile array at 5,
 * built by buildTilesM2 with numTokens = 2. Use the ordinary streaming X grid
 * and uniform, with one Y workgroup per active tile. X and Y are token-major.
 * Unlike a sorted route list, a two-entry tile reads the packed weights once.
 */
export function q25StreamingTile2WGSL(spec: Q25StreamingSpec, op: "gateUp" | "down", topK: number): string {
	boundedInt("topK", topK, 1, 255);
	if (spec.rowsPerGroup !== 1 || spec.lanesPerRow !== 4 || spec.decodeMode !== "quad_f16") {
		throw new RangeError("Q25 tile pairs require the one-row, four-lane quad_f16 layout");
	}
	return emitQ25Stream(spec, op, 0, topK);
}

function emitQ25Stream(spec: Q25StreamingSpec, op: "gateUp" | "down", pairedTopK: number, tileTopK: number): string {
	// Paired slots pack the original route above a low byte containing its resident expert slot.
	if (pairedTopK !== 0) boundedInt("pairedTopK", pairedTopK, 1, 255);
	validateSpec(spec);
	validateOp(op);
	const isGateUp = op === "gateUp";
	const useSg = spec.useSubgroups ?? true;
	const L = spec.lanesPerRow;
	const G = spec.wgThreads / L;
	const R = spec.rowsPerGroup;
	const gCap = spec.gateCap ?? 4.0;
	const uCap = spec.upCap ?? 25.0;
	const exact2Acc = spec.exactL4Order === true;
	if (exact2Acc && (op !== "down" || L !== 2 || R !== 1)) {
		throw new RangeError(`exactL4Order requires op="down", lanesPerRow=2, rowsPerGroup=1 (got op=${op}, L=${L}, R=${R})`);
	}

	const dec = emitDecodeHelpers(spec.decodeMode);
	const bindings = [
		`@group(0) @binding(0) var<storage, read> Packed: array<u32>;`,
		`@group(0) @binding(1) var<storage, read> Sc: array<u32>;`,
		`@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;`,
		`@group(0) @binding(3) var<storage, read_write> Y: array<f32>;`,
		`@group(0) @binding(4) var<uniform> d: Q25StreamDims;`,
		`@group(0) @binding(5) var<storage, read> Ids: array<u32>;`,
	];
	if (!isGateUp) bindings.push(`@group(0) @binding(6) var<storage, read> Gates: array<f32>;`);

	const wgVars: string[] = [];
	if (dec.wgVars) wgVars.push(dec.wgVars);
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
						`\tlet rClamped${r} = min(outRow + ${r}u, d.rows - 1u); let rowG${r} = baseRow + 2u * rClamped${r}; let rowU${r} = rowG${r} + 1u; var accG${r} = 0.0; var accU${r} = 0.0;`,
				)
				.join("\n")
		: exact2Acc
			? `\tlet row0 = baseRow + min(outRow + 0u, d.rows - 1u); var acc0A = 0.0; var acc0B = 0.0;`
			: range(R)
					.map((r) => `\tlet row${r} = baseRow + min(outRow + ${r}u, d.rows - 1u); var acc${r} = 0.0;`)
					.join("\n");

	// When R=1 and down (1 stream only), hoist all 5 packed u32s + scale (MLP=5) and stream X lazily 1 vec4 at a time!
	const singleRowLazyLoop = /* wgsl */ `
	for (var gi = kLane; gi < d.groupsPerRow; gi += ${L}u) {
		let xb = xOff + gi * 16u;
		let scW = gi >> 1u;
		let hiHalf = (gi & 1u) != 0u;
		let pBase = (row0 * d.groupsPerRow + gi) * ${Q25_WORDS_PER_GROUP}u;
		let w0 = Packed[pBase];
		let w1 = Packed[pBase + 1u];
		let w2 = Packed[pBase + 2u];
		let w3 = Packed[pBase + 3u];
		let w4 = Packed[pBase + 4u];
		let scp = unpack2x16float(Sc[row0 * d.scWordsPerRow + scW]);
		let sc = select(scp.x, scp.y, hiHalf);
		let q15 = (w0 >> 30u) | ((w1 >> 30u) << 2u) | ((w2 >> 30u) << 4u) | ((w3 >> 30u) << 6u) | ((w4 >> 30u) << 8u);
		var q = dot_q25_quad(w0 & 0x3ffu, X[xb]) + dot_q25_quad((w0 >> 10u) & 0x3ffu, X[xb + 1u]) + dot_q25_quad((w0 >> 20u) & 0x3ffu, X[xb + 2u]);
		q += dot_q25_quad(w1 & 0x3ffu, X[xb + 3u]) + dot_q25_quad((w1 >> 10u) & 0x3ffu, X[xb + 4u]) + dot_q25_quad((w1 >> 20u) & 0x3ffu, X[xb + 5u]);
		q += dot_q25_quad(w2 & 0x3ffu, X[xb + 6u]) + dot_q25_quad((w2 >> 10u) & 0x3ffu, X[xb + 7u]) + dot_q25_quad((w2 >> 20u) & 0x3ffu, X[xb + 8u]);
		q += dot_q25_quad(w3 & 0x3ffu, X[xb + 9u]) + dot_q25_quad((w3 >> 10u) & 0x3ffu, X[xb + 10u]) + dot_q25_quad((w3 >> 20u) & 0x3ffu, X[xb + 11u]);
		q += dot_q25_quad(w4 & 0x3ffu, X[xb + 12u]) + dot_q25_quad((w4 >> 10u) & 0x3ffu, X[xb + 13u]) + dot_q25_quad((w4 >> 20u) & 0x3ffu, X[xb + 14u]);
		q += dot_q25_quad(q15, X[xb + 15u]);
		${exact2Acc ? "if ((gi & 2u) == 0u) { acc0A += sc * q; } else { acc0B += sc * q; }" : "acc0 += sc * q;"}
	}`;

	// When gateUp (2 rows/pair) or R=2, stream 1 word-slot (3 vec4 X = 12 regs) across all active rows at once!
	const chunkedMultiRowLoop = /* wgsl */ `
	for (var gi = kLane; gi < d.groupsPerRow; gi += ${L}u) {
		let xb = xOff + gi * 16u;
		let scW = gi >> 1u;
		let hiHalf = (gi & 1u) != 0u;
${range(R)
	.flatMap((r) =>
		streams.map(
			([acc, row]) =>
				`\t\tlet pBase_${acc}_${r} = (${row}${r} * d.groupsPerRow + gi) * ${Q25_WORDS_PER_GROUP}u; var q_${acc}_${r} = 0.0; var q15_${acc}_${r} = 0u;`,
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
				let w = Packed[pBase_${acc}_${r} + ${wIdx}u];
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
				let scp = unpack2x16float(Sc[${row}${r} * d.scWordsPerRow + scW]);
				let sc = select(scp.x, scp.y, hiHalf);
				${acc}${r} += sc * (q_${acc}_${r} + dot_q25_quad(q15_${acc}_${r}, xLast));
			}`,
		),
	)
	.join("\n")}
		}
	}`;

	const innerLoop = !isGateUp && R === 1 ? singleRowLazyLoop : chunkedMultiRowLoop;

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
			const rD = emitReduce(L, `acc${r} * effScale`, `sd_${r}`, useSg, exact2Acc && r === 0);
			return /* wgsl */ `${rD}
	if (kLane == 0u && outRow + ${r}u < d.rows) {
		Y[route * d.rows + outRow + ${r}u] = sd_${r};
	}`;
		})
		.join("\n");

	// Pick the lane before the dot. A full subgroup count keeps the stride-4
	// 32-lane map on the row (18). A partial count would skip columns inside
	// subgroupShuffleXor, so those rows use local ids and the workgroup sum.
	const laneSetup = useSg
		? `	let fullSubgroups = sgCount == WG_THREADS / sgSize;\n	let kLane = select(lid.x, sgLane % LANES_PER_ROW, fullSubgroups);\n	let grp = select(lid.y, sgId * (sgSize / LANES_PER_ROW) + sgLane / LANES_PER_ROW, fullSubgroups);\n	let redBase = grp * LANES_PER_ROW;`
		: `	let kLane = lid.x;\n	let grp = lid.y;\n	let redBase = grp * LANES_PER_ROW;`;
	const entry = useSg
		? `@compute @workgroup_size(${L}, ${G}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(subgroup_id) sgId: u32, @builtin(subgroup_invocation_id) sgLane: u32, @builtin(subgroup_size) sgSize: u32, @builtin(num_subgroups) sgCount: u32) {`
		: `@compute @workgroup_size(${L}, ${G}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {`;

	const header = /* wgsl */ `${useSg ? "enable subgroups;\nrequires subgroup_id;\ndiagnostic(off, subgroup_uniformity);\n" : ""}const LANES_PER_ROW: u32 = ${L}u;
const WG_THREADS: u32 = ${spec.wgThreads}u;
${COMMON_Q25_STREAM_WGSL}
${dec.decls}
${bindings.join("\n")}
${wgVars.join("\n")}
${dec.dotQuadFn}`;
	if (tileTopK) {
		const routeOf = (entry: string) => `((${entry} >> 8u) * ${tileTopK}u + (${entry} & 255u))`;
		const offset = (entry: string) => isGateUp ? `(${entry} >> 8u) * d.xVec4Stride` : `${routeOf(entry)} * d.xVec4Stride`;
		return /* wgsl */ `${header}
var<workgroup> pairCount: u32;

${entry}
${laneSetup}
	let base = wg.y * 12u;
	if (lid.x == 0u && lid.y == 0u) { pairCount = Ids[base + 1u]; }
	let two = workgroupUniformLoad(&pairCount) == 2u;
	let expert = Ids[base];
	let first = Ids[base + 4u];
	let second = Ids[base + 5u];
	let xOff = ${offset("first")};
	let outRow = wg.x * ${G}u + grp;
	let baseRow = expert * ${isGateUp ? "2u * " : ""}d.rows;
${dec.prologue}
${rowInit}
${streams.map(([a]) => `	var ${a}1 = 0.0;`).join("\n")}
	if (two) {
		for (var gi = kLane; gi < d.groupsPerRow; gi += ${L}u) {
			let x0 = xOff + gi * 16u;
			let x1 = ${offset("second")} + gi * 16u;
${sharedTileDots(streams)}
		}
	} else {
${innerLoop}
	}
	{
		let route = ${routeOf("first")};
		let effScale = ${postScaleExpr};
${reduceAndStore}
	}
	if (two) {
		let route = ${routeOf("second")};
		let effScale = ${postScaleExpr};
${streams.map(([a]) => `		${a}0 = ${a}1;`).join("\n")}
${reduceAndStore}
	}
}`;
	}
	return /* wgsl */ `${header}

${entry}
${laneSetup}
	${pairedTopK ? "let pairAndSlot = Ids[wg.y]; let route = pairAndSlot >> 8u;" : "let route = wg.y;"}
	let expert = ${pairedTopK ? "pairAndSlot & 255u" : "Ids[route]"};
	let xOff = ${!isGateUp ? "route * d.xVec4Stride" : pairedTopK ? `(route / ${pairedTopK}u) * d.xVec4Stride` : "0u"};
${dec.prologue}
	let outRow = (wg.x * ${G}u + grp) * ${R}u;
	let baseRow = expert * ${isGateUp ? "2u * " : ""}d.rows;
	let effScale = ${postScaleExpr};
${rowInit}
${innerLoop}
${reduceAndStore}
}`;
}

// Preserve streaming's five sums of three quads, then the split 16th quad.
// Only shared tiles take this path. Both lanes use each packed word and scale.
function sharedTileDots(streams: [string, string][]) {
	return streams.map(([acc, row]) => /* wgsl */ `		{
			let pBase = (${row}0 * d.groupsPerRow + gi) * ${Q25_WORDS_PER_GROUP}u;
			let scale = unpack2x16float(Sc[${row}0 * d.scWordsPerRow + (gi >> 1u)]);
			let sc = select(scale.x, scale.y, (gi & 1u) != 0u);
			var last = 0u;
			var q0 = 0.0;
			var q1 = 0.0;
${range(5).map(j => `			{
				let w = Packed[pBase + ${j}u];
				last |= (w >> 30u) << ${2 * j}u;
${range(2).map(t => `				q${t} += dot_q25_quad(w & 0x3ffu, X[x${t} + ${3*j}u]) + dot_q25_quad((w >> 10u) & 0x3ffu, X[x${t} + ${3*j+1}u]) + dot_q25_quad((w >> 20u) & 0x3ffu, X[x${t} + ${3*j+2}u]);`).join("\n")}
			}`).join("\n")}
			${acc}0 += sc * (q0 + dot_q25_quad(last, X[x0 + 15u]));
			${acc}1 += sc * (q1 + dot_q25_quad(last, X[x1 + 15u]));
		}`).join("\n");
}

export function createQ25StreamingPipeline(
	device: GPUDevice,
	spec: Q25StreamingSpec,
	op: "gateUp" | "down",
): GPUComputePipeline {
	validateSpec(spec);
	validateOp(op);
	const code = q25StreamingWGSL(spec, op);
	const tag = `q25_stream_${spec.decodeMode}_${op}_L${spec.lanesPerRow}_R${spec.rowsPerGroup}_T${spec.wgThreads}_${spec.useSubgroups === false ? "wg" : "sg"}${spec.exactL4Order ? "_exactL4" : ""}`;
	return device.createComputePipeline({
		label: tag,
		layout: "auto",
		compute: { module: device.createShaderModule({ label: tag, code }), entryPoint: "main" },
	});
}

export function createQ25StreamingPipelines(
	device: GPUDevice,
	opts: Q25StreamingPipelineOptions = {},
): Q25StreamingPipelines {
	const adapterInfo = (
		device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }
	).adapterInfo;
	const hasSubgroupId = globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("subgroup_id") ?? false;
	const gateCap = opts.gateCap ?? 4.0;
	const upCap = opts.upCap ?? 25.0;

	const guLanes = (opts.gateUp?.lanesPerRow ?? 4) as 2 | 4 | 8;
	const dnLanes = (opts.down?.lanesPerRow ?? 4) as 2 | 4 | 8;
	const guThreads = (opts.gateUp?.wgThreads ?? 128) as 64 | 128;
	const dnThreads = (opts.down?.wgThreads ?? 128) as 64 | 128;
	// Shuffle is valid only when every subgroup is full and a multiple of the row width.
	const resolveSg = (lanes: number, wgThreads: number) => {
		const min = adapterInfo?.subgroupMinSize;
		const max = adapterInfo?.subgroupMaxSize;
		return !opts.forceWorkgroupFallback
			&& device.features.has("subgroups")
			&& hasSubgroupId
			&& min !== undefined
			&& max === min
			&& min % lanes === 0
			&& wgThreads % min === 0;
	};

	const gateUpSpec: Required<Q25StreamingSpec> = {
		decodeMode: opts.gateUp?.decodeMode ?? "quad_f16",
		lanesPerRow: guLanes,
		rowsPerGroup: (opts.gateUp?.rowsPerGroup ?? 1) as 1 | 2,
		wgThreads: guThreads,
		useSubgroups: resolveSg(guLanes, guThreads),
		gateCap,
		upCap,
		exactL4Order: opts.gateUp?.exactL4Order === true,
	};
	const downSpec: Required<Q25StreamingSpec> = {
		decodeMode: opts.down?.decodeMode ?? "quad_f16",
		lanesPerRow: dnLanes,
		rowsPerGroup: (opts.down?.rowsPerGroup ?? 1) as 1 | 2,
		wgThreads: dnThreads,
		useSubgroups: resolveSg(dnLanes, dnThreads),
		gateCap,
		upCap,
		exactL4Order: opts.down?.exactL4Order === true,
	};
	return {
		usesSubgroups: gateUpSpec.useSubgroups && downSpec.useSubgroups,
		gateUp: createQ25StreamingPipeline(device, gateUpSpec, "gateUp"),
		down: createQ25StreamingPipeline(device, downSpec, "down"),
		gateUpSpec,
		downSpec,
	};
}
