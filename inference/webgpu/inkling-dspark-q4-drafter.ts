// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/webgpu/inkling-dspark-q4-drafter.ts
//
// Bit-compatible Q4_G64 Quantized DFlare Block-8 + Screened Markov Head Drafter Kernels
// for Inkling 2 Mini speculative decoding (H=2304, I=9216, qDim=3072, V=200058).
//
// Uses the EXACT Q4_G64 storage layout emitted by landed `QUANTIZE_BF16_TO_Q4_G64_WGSL`
// (`inference/webgpu/inkling-dense-quant.ts`: per-64-weight `f16(span, min)` in `Q4Meta`
// + byte-striped nibbles in `Q4Lo4`, 4.50 bpw):
//   - Allows `InklingDFlareDrafter` to directly borrow the target engine's ALREADY-QUANTIZED
//     `Q4_G64` `unembed` (260 MB instead of retaining a duplicate 926 MB BF16 unembed copy!).
//   - Quantizes the 3 DFlare transformer layers on-GPU (524 MB BF16 -> 147 MB Q4_G64, -377 MB),
//     cutting total drafter incremental VRAM by ~1.30 GB and cutting per-step drafter weight
//     traffic 3.54x (1.45 GB -> 0.41 GB), with 100% lossless speculative output.
//
// Every WGSL shader uses <= 6 storage buffers per stage (<= 8 WebGPU limit), 16-lane zero-barrier
// `subgroupShuffleXor` reduction (`128 B` full-cacheline coalesced `Q4Lo4` bursts, 100.0% SIMD lane
// utilization on H=2304, qDim=3072, I=9216), 2-row register-resident `X` reuse (halving activation
// loads with zero workgroup barriers), 1-instruction `unpack4x8unorm` decoding (`255/15 = 17.0`),
// and subgroup-defined lane indexing with a portable workgroup fallback.

import { DENSE_QUANT_GROUP, validateDenseShape } from "./inkling-dense-quant.ts";
import { fromF16Bits } from "./q4.ts";

export const Q4_DRAFTER_LANES = 16;
export const Q4_DRAFTER_ROW_GROUPS = 8; // @workgroup_size(16, 8, 1) = 128 threads = 4 subgroups (2 rows/thread)
export const Q4_DRAFTER_ROWS_PER_WG = 16; // unchanged 16 rows/WG -> 100% drop-in dispatch geometry
export const Q4_DRAFTER_FAST_L32_LANES = 32;
export const Q4_DRAFTER_FAST_L32_SUBGROUPS = 4;
export const Q4_DRAFTER_FAST_L32_ROWS_PER_SG = 2;
export const Q4_DRAFTER_FAST_L32_ROWS_PER_WG = Q4_DRAFTER_FAST_L32_SUBGROUPS * Q4_DRAFTER_FAST_L32_ROWS_PER_SG; // 8 rows/WG
export const Q4_DRAFTER_MAX_B = 8;
export const Q4_DRAFTER_F16_SHX_LANES = 4;
export const Q4_DRAFTER_F16_SHX_ROWS_PER_WG = 32; // 32 rows/WG (L=4 wg128 for block matmuls)
export const Q4_DRAFTER_UNEMBED_F16_SHX_ROWS_PER_WG = 128; // 128 rows/WG (L=2 wg256, G=2 groups/barrier for cold-DRAM unembed)

export interface Q4DrafterPipelines {
	readonly usesSubgroups: boolean;
	readonly usesSubgroups32: boolean;
	readonly usesFixedSubgroups16: boolean;
	readonly blockMatmul: GPUComputePipeline;
	readonly blockMatmulAdd: GPUComputePipeline;
	readonly batchedUnembedBase: GPUComputePipeline;
	readonly screenedFold: GPUComputePipeline;
	/** Lazily compiled & cached zero-shRed L32_R2 fixed-B block matmul (`2.28x` faster at B=8 on M5 Max). */
	getBlockMatmulFixedB(B: number, addResidual?: boolean): GPUComputePipeline;
	/** Lazily compiled & cached zero-shRed L16_R2 fixed-B batched unembed (`0-ULP` bit-exact to `batchedUnembedBase`). */
	getBatchedUnembedFixedB(B: number): GPUComputePipeline;
	/** Lazily compiled & cached 0-ULP indirect-vocab fixed-B batched unembed (`VocabIds[row]` into full Q4 unembed). */
	getBatchedUnembedIndirectFixedB(B: number): GPUComputePipeline;
	/** True when shader-f16 is enabled on device and forceF32 is not set. */
	readonly supportsF16ShX: boolean;
	/** True when the lazy shared-X FP16-ALU kernels use subgroup reductions (with runtime WGSL 15.5 fallback). */
	readonly usesF16ShXSubgroups: boolean;
	/** Lazily compiled 2-barrier shared-X FP16-ALU fixed-B block matmul (L=4, 32 rows/WG). Returns null without shader-f16 or when forceF32=true. */
	getBlockMatmulF16ShXFixedB(B: number, addResidual?: boolean): GPUComputePipeline | null;
	/** Lazily compiled grouped-barrier shared-X FP16-ALU fixed-B batched unembed (L=2, 128 rows/WG, G=2). Returns null without shader-f16 or when forceF32=true. */
	getBatchedUnembedF16ShXFixedB(B: number): GPUComputePipeline | null;
	/** Lazily compiled grouped-barrier shared-X FP16-ALU indirect-vocab fixed-B batched unembed (`VocabIds[row]` into full Q4 unembed). Returns null without shader-f16 or when forceF32=true. */
	getBatchedUnembedF16ShXIndirectFixedB(B: number): GPUComputePipeline | null;
}

const range = (n: number) => Array.from({ length: n }, (_, i) => i);

function boundedInt(name: string, val: number, min: number, max: number): void {
	if (!Number.isSafeInteger(val) || val < min || val > max) {
		throw new RangeError(`${name} (${val}) must be an integer in [${min}, ${max}]`);
	}
}

export function q4DrafterWorkgroups(rows: number): number {
	boundedInt("rows", rows, 1, 65535 * Q4_DRAFTER_ROWS_PER_WG);
	const wg = Math.ceil(rows / Q4_DRAFTER_ROWS_PER_WG);
	if (wg > 65535) throw new RangeError(`q4DrafterWorkgroups (${wg}) exceeds 65535`);
	return wg;
}

export function q4DrafterFastWorkgroups(rows: number): number {
	boundedInt("rows", rows, 1, 65535 * Q4_DRAFTER_FAST_L32_ROWS_PER_WG);
	const wg = Math.ceil(rows / Q4_DRAFTER_FAST_L32_ROWS_PER_WG);
	if (wg > 65535) throw new RangeError(`q4DrafterFastWorkgroups (${wg}) exceeds 65535`);
	return wg;
}

export function q4DrafterF16ShXWorkgroups(rows: number): number {
	boundedInt("rows", rows, 1, 65535 * Q4_DRAFTER_F16_SHX_ROWS_PER_WG);
	const wg = Math.ceil(rows / Q4_DRAFTER_F16_SHX_ROWS_PER_WG);
	if (wg > 65535) throw new RangeError(`q4DrafterF16ShXWorkgroups (${wg}) exceeds 65535`);
	return wg;
}

export function q4DrafterUnembedF16ShXWorkgroups(rows: number): number {
	boundedInt("rows", rows, 1, 65535 * Q4_DRAFTER_UNEMBED_F16_SHX_ROWS_PER_WG);
	const wg = Math.ceil(rows / Q4_DRAFTER_UNEMBED_F16_SHX_ROWS_PER_WG);
	if (wg > 65535) throw new RangeError(`q4DrafterUnembedF16ShXWorkgroups (${wg}) exceeds 65535`);
	return wg;
}

/** Uniform buffer (16 bytes) for `q4BlockMatmulWGSL`: `[rows, cols, B, 0]`. */
export function q4BlockMatmulParams(rows: number, cols: number, B: number): ArrayBuffer {
	validateDenseShape(rows, cols);
	boundedInt("B", B, 1, Q4_DRAFTER_MAX_B);
	const ab = new ArrayBuffer(16);
	new Uint32Array(ab).set([rows, cols, B, 0]);
	return ab;
}

/** Uniform buffer (16 bytes) for `q4BatchedUnembedBaseWGSL`: `[validVocab, vocabStride, hidden, B]`. */
export function q4BatchedUnembedParams(
	validVocab: number,
	vocabStride: number,
	hidden: number,
	B: number,
): ArrayBuffer {
	validateDenseShape(validVocab, hidden);
	boundedInt("vocabStride", vocabStride, validVocab, 0xffffffff);
	boundedInt("B", B, 1, Q4_DRAFTER_MAX_B);
	const ab = new ArrayBuffer(16);
	new Uint32Array(ab).set([validVocab, vocabStride, hidden, B]);
	return ab;
}

/** Uniform buffer (32 bytes) for `q4ScreenedFoldWGSL`: `[numCand, hidden, 0, 0, f32(softcap), 0, 0, 0]`. */
export function q4ScreenedFoldParams(numCand: number, hidden: number, softcap: number): ArrayBuffer {
	boundedInt("numCand", numCand, 1, 65535 * Q4_DRAFTER_ROWS_PER_WG);
	if (!Number.isInteger(hidden) || hidden < DENSE_QUANT_GROUP || hidden % DENSE_QUANT_GROUP !== 0) {
		throw new RangeError(`hidden (${hidden}) must be a positive multiple of ${DENSE_QUANT_GROUP}`);
	}
	if (!Number.isFinite(softcap) || softcap < 0) {
		throw new RangeError(`softcap (${softcap}) must be finite and >= 0`);
	}
	const ab = new ArrayBuffer(32);
	new Uint32Array(ab, 0, 4).set([numCand, hidden, 0, 0]);
	new Float32Array(ab, 16, 1)[0] = softcap;
	return ab;
}

/** Exact CPU dequantizer matching landed `QUANTIZE_BF16_TO_Q4_G64_WGSL` bit-for-bit. */
export function dequantizeQ4DenseCpu(
	lo4: Uint32Array,
	meta: Uint32Array,
	rows: number,
	cols: number,
): Float32Array {
	validateDenseShape(rows, cols);
	const groupsPerRow = cols / DENSE_QUANT_GROUP;
	if (meta.length < rows * groupsPerRow) throw new RangeError("meta buffer too small");
	if (lo4.length < rows * groupsPerRow * 8) throw new RangeError("lo4 buffer too small");
	const out = new Float32Array(rows * cols);
	for (let r = 0; r < rows; r++) {
		const outRow = r * cols;
		for (let g = 0; g < groupsPerRow; g++) {
			const grpIdx = r * groupsPerRow + g;
			const packed = meta[grpIdx]!;
			const span = fromF16Bits(packed & 0xffff);
			const lo = fromF16Bits((packed >>> 16) & 0xffff);
			const scale = span / 15.0;
			for (let tid = 0; tid < 8; tid++) {
				const word = lo4[grpIdx * 8 + tid]!;
				const base = outRow + g * 64 + tid * 8;
				for (let b = 0; b < 4; b++) {
					const byte = (word >>> (b * 8)) & 0xff;
					out[base + b] = (byte & 0x0f) * scale + lo;
					out[base + b + 4] = ((byte >>> 4) & 0x0f) * scale + lo;
				}
			}
		}
	}
	return out;
}

const SUBGROUP_DIRECTIVES = "enable subgroups;\nrequires subgroup_id;\n";
const SUBGROUP_PARAMETERS = ", @builtin(subgroup_invocation_id) sgLane: u32, @builtin(subgroup_id) sgId: u32, @builtin(subgroup_size) sgSize: u32, @builtin(num_subgroups) sgCount: u32";

function emitRowMapping(useSubgroups: boolean): string {
	return `
${useSubgroups ? "let fullSubgroups = sgSize * sgCount == 128u;\n\tlet subgroupIndex = sgId * sgSize + sgLane;" : ""}
	let lane = ${useSubgroups ? "select(lid.x, subgroupIndex % 16u, fullSubgroups)" : "lid.x"};
	let rowGroup = ${useSubgroups ? "select(lid.y, subgroupIndex / 16u, fullSubgroups)" : "lid.y"};
	let redBase = rowGroup * 16u;`;
}

function emitReduce16(accExpr: string, outVar: string, useSubgroups: boolean): string {
	const workgroupReduce = /* wgsl */ `
		shRed[redBase + lane] = ${accExpr};
		workgroupBarrier();
		if (lane < 8u) { shRed[redBase + lane] += shRed[redBase + lane + 8u]; }
		workgroupBarrier();
		if (lane < 4u) { shRed[redBase + lane] += shRed[redBase + lane + 4u]; }
		workgroupBarrier();
		if (lane < 2u) { shRed[redBase + lane] += shRed[redBase + lane + 2u]; }
		workgroupBarrier();
		${outVar} = shRed[redBase] + shRed[redBase + 1u];
		workgroupBarrier();`;
	if (!useSubgroups) return `var ${outVar}: f32; ${workgroupReduce}`;
	return /* wgsl */ `
		var ${outVar}: f32;
		if (fullSubgroups) {
			${outVar} = ${accExpr};
			${outVar} += subgroupShuffleXor(${outVar}, 8u);
			${outVar} += subgroupShuffleXor(${outVar}, 4u);
			${outVar} += subgroupShuffleXor(${outVar}, 2u);
			${outVar} += subgroupShuffleXor(${outVar}, 1u);
		} else { ${workgroupReduce} } `;
}

function emitQ4BlockBranch(
	B: number,
	mode: "matmul" | "matmulAdd" | "unembed",
	useSubgroups: boolean,
): string {
	const accDecls = range(B)
		.map((b) => `		var accA_${b} = 0.0; var accB_${b} = 0.0;`)
		.join("\n");

	let loopBody: string;
	if (B === 1) {
		// B=1 fast path: 16-lane coalesced 128B Q4Lo4 burst + 2 output rows sharing each X load & xSum
		loopBody = /* wgsl */ `		for (var idx = lane; idx < pairsPerRow; idx += ${Q4_DRAFTER_LANES}u) {
			let wA = Q4Lo4[wBaseA + idx];
			let wB = Q4Lo4[wBaseB + idx];
			let mOff = idx >> 2u;
			let sbA = unpack2x16float(Q4Meta[mBaseA + mOff]);
			let sbB = unpack2x16float(Q4Meta[mBaseB + mOff]);
			let xb = idx * 4u;
			let x0 = X[xb]; let x1 = X[xb + 1u]; let x2 = X[xb + 2u]; let x3 = X[xb + 3u];
			let xs = (x0 + x1) + (x2 + x3);
			let xSum = xs.x + xs.y + xs.z + xs.w;
			let qA = dot(unpack4x8unorm(wA.x & 0x0f0f0f0fu), x0)
			       + dot(unpack4x8unorm((wA.x >> 4u) & 0x0f0f0f0fu), x1)
			       + dot(unpack4x8unorm(wA.y & 0x0f0f0f0fu), x2)
			       + dot(unpack4x8unorm((wA.y >> 4u) & 0x0f0f0f0fu), x3);
			let qB = dot(unpack4x8unorm(wB.x & 0x0f0f0f0fu), x0)
			       + dot(unpack4x8unorm((wB.x >> 4u) & 0x0f0f0f0fu), x1)
			       + dot(unpack4x8unorm(wB.y & 0x0f0f0f0fu), x2)
			       + dot(unpack4x8unorm((wB.y >> 4u) & 0x0f0f0f0fu), x3);
			accA_0 += (sbA.x * 17.0) * qA + sbA.y * xSum;
			accB_0 += (sbB.x * 17.0) * qB + sbB.y * xSum;
		}`;
	} else {
		// B=2..8 batched path: stream 1 vec4 weight pair (uA, uB) at a time (8 weight regs instead of 16)
		// while reusing each X[b * cols4 + idx * 4 + sub] vector across 2 output rows in registers
		// (halving X reads with zero workgroup barriers, 1.45x at B=3 / 1.32x at B=4 cold DRAM).
		const unpackSub = (wVar: string, scVar: string, loVar: string, sub: number) => {
			if (sub === 0) return `unpack4x8unorm(${wVar}.x & 0x0f0f0f0fu) * ${scVar} + ${loVar}`;
			if (sub === 1) return `unpack4x8unorm((${wVar}.x >> 4u) & 0x0f0f0f0fu) * ${scVar} + ${loVar}`;
			if (sub === 2) return `unpack4x8unorm(${wVar}.y & 0x0f0f0f0fu) * ${scVar} + ${loVar}`;
			return `unpack4x8unorm((${wVar}.y >> 4u) & 0x0f0f0f0fu) * ${scVar} + ${loVar}`;
		};
		const subBlocks = [0, 1, 2, 3]
			.map(
				(sub) => /* wgsl */ `			{
				let uA = ${unpackSub("wA", "scA", "loA", sub)};
				let uB = ${unpackSub("wB", "scB", "loB", sub)};
${range(B)
	.map(
		(b) =>
			`				{ let xv = X[${b}u * cols4 + xOff + ${sub}u]; accA_${b} += dot(uA, xv); accB_${b} += dot(uB, xv); }`,
	)
	.join("\n")}
			}`,
			)
			.join("\n");

		loopBody = /* wgsl */ `		for (var idx = lane; idx < pairsPerRow; idx += ${Q4_DRAFTER_LANES}u) {
			let wA = Q4Lo4[wBaseA + idx];
			let wB = Q4Lo4[wBaseB + idx];
			let mOff = idx >> 2u;
			let sbA = unpack2x16float(Q4Meta[mBaseA + mOff]);
			let sbB = unpack2x16float(Q4Meta[mBaseB + mOff]);
			let scA = sbA.x * 17.0; let loA = vec4<f32>(sbA.y);
			let scB = sbB.x * 17.0; let loB = vec4<f32>(sbB.y);
			let xOff = idx * 4u;
${subBlocks}
		}`;
	}

	const stores = range(B)
		.map((b) => {
			const redA = emitReduce16(`accA_${b}`, `sA_${b}`, useSubgroups);
			const redB = emitReduce16(`accB_${b}`, `sB_${b}`, useSubgroups);
			let writeA: string;
			let writeB: string;
			if (mode === "matmul") {
				writeA = `Y[${b}u * p.rows + rowA] = sA_${b};`;
				writeB = `Y[${b}u * p.rows + rowB] = sB_${b};`;
			} else if (mode === "matmulAdd") {
				writeA = `Y[${b}u * p.rows + rowA] = Y[${b}u * p.rows + rowA] + sA_${b};`;
				writeB = `Y[${b}u * p.rows + rowB] = Y[${b}u * p.rows + rowB] + sB_${b};`;
			} else {
				writeA = `BaseLogits[${b}u * p.vocabStride + rowA] = sA_${b};`;
				writeB = `BaseLogits[${b}u * p.vocabStride + rowB] = sB_${b};`;
			}
			return /* wgsl */ `${redA}
${redB}
		if (lane == 0u) {
			if (validA) { ${writeA} }
			if (validB) { ${writeB} }
		}`;
		})
		.join("\n");

	return /* wgsl */ `${accDecls}
${loopBody}
${stores}`;
}

function emitQ4BlockLadder(mode: "matmul" | "matmulAdd" | "unembed", useSubgroups: boolean): string {
	return range(Q4_DRAFTER_MAX_B)
		.map((idx) => {
			const b = idx + 1;
			const kw = idx === 0 ? "if" : idx === Q4_DRAFTER_MAX_B - 1 ? "else" : "else if";
			const cond = idx === Q4_DRAFTER_MAX_B - 1 ? "" : ` (p.B == ${b}u)`;
			return `\t${kw}${cond} {\n${emitQ4BlockBranch(b, mode, useSubgroups)}\n\t}`;
		})
		.join("\n");
}

/**
 * 1. Q4_G64 Block-B GEMM (`Y[b, r] = dot(W[r], X[b])` or `+=`) for 3-layer DFlare drafter.
 *    Reads `Q4Lo4` + `Q4Meta` ONCE across all `B <= 8` positions (`4` storage buffers + `1` uniform).
 *    Dispatched `(ceil(rows / 16), 1, 1)`, `@workgroup_size(16, 8, 1)` (2 rows/thread = 16 rows/WG).
 */
export function q4BlockMatmulWGSL(addResidual = false, useSubgroups = true): string {
	return /* wgsl */ `${useSubgroups ? SUBGROUP_DIRECTIVES : ""}
struct Q4BlockParams { rows: u32, cols: u32, B: u32, _pad: u32 }
@group(0) @binding(0) var<uniform> p: Q4BlockParams;
@group(0) @binding(1) var<storage, read> Q4Lo4: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> Q4Meta: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
var<workgroup> shRed: array<f32, 128>;

@compute @workgroup_size(${Q4_DRAFTER_LANES}, ${Q4_DRAFTER_ROW_GROUPS}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${useSubgroups ? SUBGROUP_PARAMETERS : ""}) {
	${emitRowMapping(useSubgroups)}
	let rowA = wg.x * ${Q4_DRAFTER_ROWS_PER_WG}u + rowGroup * 2u;
	let rowB = rowA + 1u;
	let validA = rowA < p.rows;
	let validB = rowB < p.rows;
	let rcA = min(rowA, p.rows - 1u);
	let rcB = min(rowB, p.rows - 1u);
	let pairsPerRow = p.cols >> 4u; // 16 weights per vec2<u32>
	let groupsPerRow = p.cols >> 6u; // 64 weights per meta word
	let cols4 = p.cols >> 2u;
	let wBaseA = rcA * pairsPerRow;
	let wBaseB = rcB * pairsPerRow;
	let mBaseA = rcA * groupsPerRow;
	let mBaseB = rcB * groupsPerRow;

${emitQ4BlockLadder(addResidual ? "matmulAdd" : "matmul", useSubgroups)}
}`;
}

/**
 * 2. Single-read Q4_G64 batched base-logit unembed scan for ALL `B <= 8` draft positions:
 *      `BaseLogits[b * vocabStride + v] = dot(Q4Unembed[v], BaseHidden[b])`
 *    Directly borrows target's `Q4_G64` unembed (`260 MB` instead of `926 MB` BF16).
 *    Storage buffers: `4` + `1` uniform. Dispatched `(ceil(validVocab / 16), 1, 1)`.
 */
export function q4BatchedUnembedBaseWGSL(useSubgroups = true): string {
	return /* wgsl */ `${useSubgroups ? SUBGROUP_DIRECTIVES : ""}
struct Q4BatchUnembedParams { validVocab: u32, vocabStride: u32, hidden: u32, B: u32 }
@group(0) @binding(0) var<uniform> p: Q4BatchUnembedParams;
@group(0) @binding(1) var<storage, read> Q4Lo4: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> Q4Meta: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> BaseLogits: array<f32>;
var<workgroup> shRed: array<f32, 128>;

@compute @workgroup_size(${Q4_DRAFTER_LANES}, ${Q4_DRAFTER_ROW_GROUPS}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${useSubgroups ? SUBGROUP_PARAMETERS : ""}) {
	${emitRowMapping(useSubgroups)}
	let rowA = wg.x * ${Q4_DRAFTER_ROWS_PER_WG}u + rowGroup * 2u;
	let rowB = rowA + 1u;
	let validA = rowA < p.validVocab;
	let validB = rowB < p.validVocab;
	let rcA = min(rowA, p.validVocab - 1u);
	let rcB = min(rowB, p.validVocab - 1u);
	let pairsPerRow = p.hidden >> 4u;
	let groupsPerRow = p.hidden >> 6u;
	let cols4 = p.hidden >> 2u;
	let wBaseA = rcA * pairsPerRow;
	let wBaseB = rcB * pairsPerRow;
	let mBaseA = rcA * groupsPerRow;
	let mBaseB = rcB * groupsPerRow;

${emitQ4BlockLadder("unembed", useSubgroups)}
}`;
}

/**
 * 3. Q4_G64 4096-candidate screened Markov fold of `HoDelta` + workgroup-level packed argmax:
 *      `logit[c] = softcap(CandBase[c] + dot(Q4Unembed[CandIdx[c]], HoDelta))`
 *    Reads only `4096` Q4 rows (`5.3 MB` vs `18.8 MB` BF16) with 16-lane coalesced 128B bursts
 *    and 2-candidate register-resident `HoDelta` reuse, emitting 1 packed `vec2<u32>(bits, id)`
 *    per 16-candidate workgroup, drop-in compatible with `FINAL_ARGMAX_PACKED_WGSL`.
 *    Storage buffers: `6` (`<= 8`) + `1` uniform. Dispatched `(ceil(numCand / 16), 1, 1)`.
 */
export function q4ScreenedFoldWGSL(useSubgroups = true): string {
	const redA = emitReduce16("accA", "deltaA", useSubgroups);
	const redB = emitReduce16("accB", "deltaB", useSubgroups);
	return /* wgsl */ `${useSubgroups ? SUBGROUP_DIRECTIVES : ""}
struct Q4FoldParams { numCand: u32, hidden: u32, _p0: u32, _p1: u32, softcap: f32, _p2: u32, _p3: u32, _p4: u32 }
@group(0) @binding(0) var<uniform> p: Q4FoldParams;
@group(0) @binding(1) var<storage, read> Q4Lo4: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> Q4Meta: array<u32>;
@group(0) @binding(3) var<storage, read> HoDelta: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> CandBase: array<f32>;
@group(0) @binding(5) var<storage, read> CandIdx: array<u32>;
@group(0) @binding(6) var<storage, read_write> BlockBest: array<vec2<u32>>;
var<workgroup> shRed: array<f32, 128>;
var<workgroup> shVal: array<f32, ${Q4_DRAFTER_ROWS_PER_WG}>;
var<workgroup> shId: array<u32, ${Q4_DRAFTER_ROWS_PER_WG}>;

@compute @workgroup_size(${Q4_DRAFTER_LANES}, ${Q4_DRAFTER_ROW_GROUPS}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${useSubgroups ? SUBGROUP_PARAMETERS : ""}) {
	${emitRowMapping(useSubgroups)}
	let cA = wg.x * ${Q4_DRAFTER_ROWS_PER_WG}u + rowGroup * 2u;
	let cB = cA + 1u;
	let validA = cA < p.numCand;
	let validB = cB < p.numCand;
	let ccA = min(cA, p.numCand - 1u);
	let ccB = min(cB, p.numCand - 1u);
	let idA = CandIdx[ccA];
	let idB = CandIdx[ccB];
	let vA = idA & 0x7fffffffu;
	let vB = idB & 0x7fffffffu;
	let pairsPerRow = p.hidden >> 4u;
	let groupsPerRow = p.hidden >> 6u;
	let wBaseA = vA * pairsPerRow;
	let wBaseB = vB * pairsPerRow;
	let mBaseA = vA * groupsPerRow;
	let mBaseB = vB * groupsPerRow;

	var accA = 0.0;
	var accB = 0.0;
	for (var idx = lane; idx < pairsPerRow; idx += ${Q4_DRAFTER_LANES}u) {
		let wA = Q4Lo4[wBaseA + idx];
		let wB = Q4Lo4[wBaseB + idx];
		let mOff = idx >> 2u;
		let sbA = unpack2x16float(Q4Meta[mBaseA + mOff]);
		let sbB = unpack2x16float(Q4Meta[mBaseB + mOff]);
		let xb = idx * 4u;
		let x0 = HoDelta[xb]; let x1 = HoDelta[xb + 1u]; let x2 = HoDelta[xb + 2u]; let x3 = HoDelta[xb + 3u];
		let xs = (x0 + x1) + (x2 + x3);
		let xSum = xs.x + xs.y + xs.z + xs.w;
		let qA = dot(unpack4x8unorm(wA.x & 0x0f0f0f0fu), x0)
		       + dot(unpack4x8unorm((wA.x >> 4u) & 0x0f0f0f0fu), x1)
		       + dot(unpack4x8unorm(wA.y & 0x0f0f0f0fu), x2)
		       + dot(unpack4x8unorm((wA.y >> 4u) & 0x0f0f0f0fu), x3);
		let qB = dot(unpack4x8unorm(wB.x & 0x0f0f0f0fu), x0)
		       + dot(unpack4x8unorm((wB.x >> 4u) & 0x0f0f0f0fu), x1)
		       + dot(unpack4x8unorm(wB.y & 0x0f0f0f0fu), x2)
		       + dot(unpack4x8unorm((wB.y >> 4u) & 0x0f0f0f0fu), x3);
		accA += (sbA.x * 17.0) * qA + sbA.y * xSum;
		accB += (sbB.x * 17.0) * qB + sbB.y * xSum;
	}
${redA}
${redB}
	if (lane == 0u) {
		var logitA = -3.4028234e38;
		// Flagged packed slots must stay below softcapped scores. Their safe ID is only a fallback.
		if (validA && idA == vA) {
			let rawA = CandBase[ccA] + deltaA;
			logitA = select(rawA, p.softcap * tanh(clamp(rawA / p.softcap, -20.0, 20.0)), p.softcap > 0.0);
		}
		shVal[rowGroup * 2u] = logitA;
		shId[rowGroup * 2u] = select(0xffffffffu, idA, validA);

		var logitB = -3.4028234e38;
		if (validB && idB == vB) {
			let rawB = CandBase[ccB] + deltaB;
			logitB = select(rawB, p.softcap * tanh(clamp(rawB / p.softcap, -20.0, 20.0)), p.softcap > 0.0);
		}
		shVal[rowGroup * 2u + 1u] = logitB;
		shId[rowGroup * 2u + 1u] = select(0xffffffffu, idB, validB);
	}
	workgroupBarrier();
	if (rowGroup == 0u && lane == 0u) {
		var bv = shVal[0];
		var bi = shId[0];
		for (var i = 1u; i < ${Q4_DRAFTER_ROWS_PER_WG}u; i++) {
			let tv = shVal[i];
			let ti = shId[i];
			if (tv > bv || (tv == bv && ti < bi)) { bv = tv; bi = ti; }
		}
		BlockBest[wg.x] = vec2<u32>(bitcast<u32>(bv), bi);
	}
}`;
}

/**
 * 1b. Specialized fixed-B Q4_G64 Block-B GEMM (`L=32` lanes/row, `R=2` rows/subgroup, `8` rows/WG).
 *     Eliminates the 8-branch `if (p.B)` ladder, `var<workgroup> shRed[128]`, and inline `if (fullSubgroups)`
 *     branch (`2.28x` faster at B=8 on M5 Max: 1.491 -> 0.655 ms, 212.6 GB/s cold DRAM).
 *     Drop-in buffer & uniform layout with `q4BlockMatmulParams(rows, cols, B)`.
 *     Dispatched `(q4DrafterFastWorkgroups(rows), 1, 1)`.
 */
export function q4BlockMatmulFixedBWGSL(B: number, addResidual = false, useSubgroups32 = true): string {
	boundedInt("B", B, 1, Q4_DRAFTER_MAX_B);
	const accDecls = range(B)
		.map((b) => `\tvar a0_${b} = 0.0; var a1_${b} = 0.0;`)
		.join("\n");
	const dotsA = range(B)
		.map((b) => `\t\t\t{ let xv = X[${b}u * cols4 + c4]; a0_${b} += dot(w0, xv); a1_${b} += dot(w1, xv); }`)
		.join("\n");
	const dotsB = range(B)
		.map((b) => `\t\t\t{ let xv = X[${b}u * cols4 + c4 + 1u]; a0_${b} += dot(w0, xv); a1_${b} += dot(w1, xv); }`)
		.join("\n");
	const write = (r: 0 | 1, b: number) =>
		addResidual
			? `if (v${r}) { Y[${b}u * rows + r${r}] = Y[${b}u * rows + r${r}] + s${r}; }`
			: `if (v${r}) { Y[${b}u * rows + r${r}] = s${r}; }`;
	const stores = range(B)
		.map((b) => {
			if (useSubgroups32) {
				return `\t{\n\t\tlet s0 = subgroupAdd(a0_${b});\n\t\tlet s1 = subgroupAdd(a1_${b});\n\t\tif (lane == 0u) { ${write(0, b)} ${write(1, b)} }\n\t}`;
			}
			const wgRed = (acc: string, out: string) => /* wgsl */ `
		shRed[redBase + lane] = ${acc};
		workgroupBarrier();
		if (lane < 16u) { shRed[redBase + lane] += shRed[redBase + lane + 16u]; }
		workgroupBarrier();
		if (lane < 8u) { shRed[redBase + lane] += shRed[redBase + lane + 8u]; }
		workgroupBarrier();
		if (lane < 4u) { shRed[redBase + lane] += shRed[redBase + lane + 4u]; }
		workgroupBarrier();
		if (lane < 2u) { shRed[redBase + lane] += shRed[redBase + lane + 2u]; }
		workgroupBarrier();
		let ${out} = shRed[redBase] + shRed[redBase + 1u];
		workgroupBarrier();`;
			return `\t{${wgRed(`a0_${b}`, "s0")}${wgRed(`a1_${b}`, "s1")}\n\t\tif (lane == 0u) { ${write(0, b)} ${write(1, b)} }\n\t}`;
		})
		.join("\n");

	return /* wgsl */ `${useSubgroups32 ? `${SUBGROUP_DIRECTIVES}diagnostic(off, subgroup_uniformity);\n` : ""}struct Q4BlockParams { rows: u32, cols: u32, B: u32, _pad: u32 }
@group(0) @binding(0) var<uniform> p: Q4BlockParams;
@group(0) @binding(1) var<storage, read> Q4Lo4: array<u32>;
@group(0) @binding(2) var<storage, read> Q4Meta: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
${useSubgroups32 ? "" : "var<workgroup> shRed: array<f32, 128>;\n"}
@compute @workgroup_size(${Q4_DRAFTER_FAST_L32_LANES}, ${Q4_DRAFTER_FAST_L32_SUBGROUPS}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${useSubgroups32 ? ", @builtin(subgroup_invocation_id) subgroupLane: u32, @builtin(subgroup_id) subgroupIndex: u32" : ""}) {
	let lane = ${useSubgroups32 ? "subgroupLane" : "lid.x"};
	let sg = ${useSubgroups32 ? "subgroupIndex" : "lid.y"};
${useSubgroups32 ? "" : "\tlet redBase = sg * 32u;\n"}	let rows = p.rows;
	let cols = p.cols;
	let groupsPerRow = cols >> 6u;
	let cols4 = cols >> 2u;
	let grpInTile = lane >> 3u;
	let posInGrp = lane & 7u;
	let r0 = wg.x * ${Q4_DRAFTER_FAST_L32_ROWS_PER_WG}u + sg * 2u;
	let r1 = r0 + 1u;
	let v0 = r0 < rows;
	let v1 = r1 < rows;
	let mBase0 = min(r0, rows - 1u) * groupsPerRow;
	let mBase1 = min(r1, rows - 1u) * groupsPerRow;
${accDecls}
	for (var g = grpInTile; g < groupsPerRow; g += 4u) {
		let c4 = g * 16u + posInGrp * 2u;
		let g0 = mBase0 + g;
		let sb0 = unpack2x16float(Q4Meta[g0]);
		let sc0 = sb0.x * 17.0;
		let lo0 = Q4Lo4[g0 * 8u + posInGrp];
		let g1 = mBase1 + g;
		let sb1 = unpack2x16float(Q4Meta[g1]);
		let sc1 = sb1.x * 17.0;
		let lo1 = Q4Lo4[g1 * 8u + posInGrp];
		{
			let w0 = unpack4x8unorm(lo0 & 0x0f0f0f0fu) * sc0 + vec4<f32>(sb0.y);
			let w1 = unpack4x8unorm(lo1 & 0x0f0f0f0fu) * sc1 + vec4<f32>(sb1.y);
${dotsA}
		}
		{
			let w0 = unpack4x8unorm((lo0 >> 4u) & 0x0f0f0f0fu) * sc0 + vec4<f32>(sb0.y);
			let w1 = unpack4x8unorm((lo1 >> 4u) & 0x0f0f0f0fu) * sc1 + vec4<f32>(sb1.y);
${dotsB}
		}
	}
${stores}
}`;
}

/**
 * 2b. Specialized zero-shRed fixed-B Q4_G64 batched base-logit unembed (`L=16`, `R=2`, `16` rows/WG).
 *     Eliminates the 8-branch `if (p.B)` ladder, `var<workgroup> shRed[128]`, and `if (fullSubgroups)` branch
 *     while remaining 0-ULP bit-identical to `q4BatchedUnembedBaseWGSL` (`q4DrafterWorkgroups(validVocab)`).
 */
export function q4BatchedUnembedFixedBWGSL(
	B: number,
	useFixedSubgroups16 = true,
	indirectVocab = false,
): string {
	boundedInt("B", B, 1, Q4_DRAFTER_MAX_B);
	if (typeof indirectVocab !== "boolean") {
		throw new RangeError("indirectVocab must be boolean");
	}
	const accDecls = range(B)
		.map((b) => `\tvar accA_${b} = 0.0; var accB_${b} = 0.0;`)
		.join("\n");
	let loopBody: string;
	if (B === 1) {
		loopBody = /* wgsl */ `\tfor (var idx = lane; idx < pairsPerRow; idx += ${Q4_DRAFTER_LANES}u) {
		let wA = Q4Lo4[wBaseA + idx];
		let wB = Q4Lo4[wBaseB + idx];
		let mOff = idx >> 2u;
		let sbA = unpack2x16float(Q4Meta[mBaseA + mOff]);
		let sbB = unpack2x16float(Q4Meta[mBaseB + mOff]);
		let xb = idx * 4u;
		let x0 = X[xb]; let x1 = X[xb + 1u]; let x2 = X[xb + 2u]; let x3 = X[xb + 3u];
		let xs = (x0 + x1) + (x2 + x3);
		let xSum = xs.x + xs.y + xs.z + xs.w;
		let qA = dot(unpack4x8unorm(wA.x & 0x0f0f0f0fu), x0)
		       + dot(unpack4x8unorm((wA.x >> 4u) & 0x0f0f0f0fu), x1)
		       + dot(unpack4x8unorm(wA.y & 0x0f0f0f0fu), x2)
		       + dot(unpack4x8unorm((wA.y >> 4u) & 0x0f0f0f0fu), x3);
		let qB = dot(unpack4x8unorm(wB.x & 0x0f0f0f0fu), x0)
		       + dot(unpack4x8unorm((wB.x >> 4u) & 0x0f0f0f0fu), x1)
		       + dot(unpack4x8unorm(wB.y & 0x0f0f0f0fu), x2)
		       + dot(unpack4x8unorm((wB.y >> 4u) & 0x0f0f0f0fu), x3);
		accA_0 += (sbA.x * 17.0) * qA + sbA.y * xSum;
		accB_0 += (sbB.x * 17.0) * qB + sbB.y * xSum;
	}`;
	} else {
		const unpackSub = (wVar: string, scVar: string, loVar: string, sub: number) => {
			if (sub === 0) return `unpack4x8unorm(${wVar}.x & 0x0f0f0f0fu) * ${scVar} + ${loVar}`;
			if (sub === 1) return `unpack4x8unorm((${wVar}.x >> 4u) & 0x0f0f0f0fu) * ${scVar} + ${loVar}`;
			if (sub === 2) return `unpack4x8unorm(${wVar}.y & 0x0f0f0f0fu) * ${scVar} + ${loVar}`;
			return `unpack4x8unorm((${wVar}.y >> 4u) & 0x0f0f0f0fu) * ${scVar} + ${loVar}`;
		};
		const subBlocks = [0, 1, 2, 3]
			.map(
				(sub) => /* wgsl */ `\t\t{
			let uA = ${unpackSub("wA", "scA", "loA", sub)};
			let uB = ${unpackSub("wB", "scB", "loB", sub)};
${range(B)
	.map((b) => `\t\t\t{ let xv = X[${b}u * cols4 + xOff + ${sub}u]; accA_${b} += dot(uA, xv); accB_${b} += dot(uB, xv); }`)
	.join("\n")}
		}`,
			)
			.join("\n");
		loopBody = /* wgsl */ `\tfor (var idx = lane; idx < pairsPerRow; idx += ${Q4_DRAFTER_LANES}u) {
		let wA = Q4Lo4[wBaseA + idx];
		let wB = Q4Lo4[wBaseB + idx];
		let mOff = idx >> 2u;
		let sbA = unpack2x16float(Q4Meta[mBaseA + mOff]);
		let sbB = unpack2x16float(Q4Meta[mBaseB + mOff]);
		let scA = sbA.x * 17.0; let loA = vec4<f32>(sbA.y);
		let scB = sbB.x * 17.0; let loB = vec4<f32>(sbB.y);
		let xOff = idx * 4u;
${subBlocks}
	}`;
	}
	const red16 = (acc: string, out: string) =>
		useFixedSubgroups16
			? `\t\tvar ${out} = ${acc}; ${out} += subgroupShuffleXor(${out}, 8u); ${out} += subgroupShuffleXor(${out}, 4u); ${out} += subgroupShuffleXor(${out}, 2u); ${out} += subgroupShuffleXor(${out}, 1u);`
			: emitReduce16(acc, out, false);
	const stores = range(B)
		.map(
			(b) => `\t{\n${red16(`accA_${b}`, `sA_${b}`)}\n${red16(`accB_${b}`, `sB_${b}`)}\n\t\tif (lane == 0u) {\n\t\t\tif (validA) { BaseLogits[${b}u * p.vocabStride + rowA] = sA_${b}; }\n\t\t\tif (validB) { BaseLogits[${b}u * p.vocabStride + rowB] = sB_${b}; }\n\t\t}\n\t}`,
		)
		.join("\n");
	const header = useFixedSubgroups16
		? `${SUBGROUP_DIRECTIVES}diagnostic(off, subgroup_uniformity);\n`
		: "";
	const params = useFixedSubgroups16
		? ", @builtin(subgroup_invocation_id) sgLane: u32, @builtin(subgroup_id) sgId: u32, @builtin(subgroup_size) sgSize: u32"
		: "";
	const rowMap = useFixedSubgroups16
		? `\tlet subgroupIndex = sgId * sgSize + sgLane;\n\tlet lane = subgroupIndex & 15u;\n\tlet rowGroup = subgroupIndex >> 4u;`
		: `\tlet lane = lid.x;\n\tlet rowGroup = lid.y;\n\tlet redBase = rowGroup * 16u;`;

	return /* wgsl */ `${header}struct Q4BatchUnembedParams { validVocab: u32, vocabStride: u32, hidden: u32, B: u32 }
@group(0) @binding(0) var<uniform> p: Q4BatchUnembedParams;
@group(0) @binding(1) var<storage, read> Q4Lo4: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> Q4Meta: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> BaseLogits: array<f32>;
${indirectVocab ? "@group(0) @binding(5) var<storage, read> VocabIds: array<u32>;\n" : ""}${useFixedSubgroups16 ? "" : "var<workgroup> shRed: array<f32, 128>;\n"}
@compute @workgroup_size(${Q4_DRAFTER_LANES}, ${Q4_DRAFTER_ROW_GROUPS}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${params}) {
${indirectVocab ? `\tif (p.validVocab == 0u || p.B != ${B}u || p.hidden < 64u || (p.hidden & 63u) != 0u) { return; }\n` : ""}${rowMap}
	let rowA = wg.x * ${Q4_DRAFTER_ROWS_PER_WG}u + rowGroup * 2u;
	let rowB = rowA + 1u;
	let validA = rowA < p.validVocab;
	let validB = rowB < p.validVocab;
	let rcA = min(rowA, p.validVocab - 1u);
	let rcB = min(rowB, p.validVocab - 1u);
	let pairsPerRow = p.hidden >> 4u;
	let groupsPerRow = p.hidden >> 6u;
	let cols4 = p.hidden >> 2u;
${indirectVocab ? `\tlet maxSrcRows = min(arrayLength(&Q4Meta) / groupsPerRow, arrayLength(&Q4Lo4) / pairsPerRow);\n\tif (maxSrcRows == 0u || arrayLength(&VocabIds) < p.validVocab) { return; }\n\tlet srcA = min(VocabIds[rcA], maxSrcRows - 1u);\n\tlet srcB = min(VocabIds[rcB], maxSrcRows - 1u);\n\tlet wBaseA = srcA * pairsPerRow;\n\tlet wBaseB = srcB * pairsPerRow;\n\tlet mBaseA = srcA * groupsPerRow;\n\tlet mBaseB = srcB * groupsPerRow;` : `\tlet wBaseA = rcA * pairsPerRow;\n\tlet wBaseB = rcB * pairsPerRow;\n\tlet mBaseA = rcA * groupsPerRow;\n\tlet mBaseB = rcB * groupsPerRow;`}
${accDecls}
${loopBody}
${stores}
}`;
}

function emitQ4F16ShXFixedBWGSL(
	B: number,
	isUnembed: boolean,
	addResidual: boolean,
	useSubgroups: boolean,
	fixedSubgroups16 = false,
	indirectVocab = false,
): string {
	boundedInt("B", B, 1, Q4_DRAFTER_MAX_B);
	if (typeof addResidual !== "boolean") {
		throw new RangeError("addResidual must be boolean");
	}
	if (typeof useSubgroups !== "boolean") {
		throw new RangeError("useSubgroups must be boolean");
	}
	if (typeof fixedSubgroups16 !== "boolean") {
		throw new RangeError("fixedSubgroups16 must be boolean");
	}
	if (typeof indirectVocab !== "boolean") {
		throw new RangeError("indirectVocab must be boolean");
	}
	if (indirectVocab && !isUnembed) {
		throw new RangeError("indirectVocab requires isUnembed");
	}
	if (fixedSubgroups16 && !useSubgroups) {
		throw new RangeError("fixedSubgroups16 requires useSubgroups");
	}
	// Block matmuls keep L=4 wg128 (32 rows/WG, G=1) for full occupancy on 2304..6912-row layer matrices;
	// batched unembeds use L=2 wg256 (128 rows/WG, G=2 groups/barrier, 1-wave shX load B*32 <= 256, 3.06 KiB smem)
	// to amortize shared-X loads across 128 output rows on cold-DRAM 200K-vocab scans (-9.4% on B=7).
	// Both paths preserve array<vec2<u32>> binding (minBindingSize=8), exact 0-ULP IEEE-754 f16 bitcast nibble
	// unpack (0x4400|(q<<1) - 4.05859375h = (q - 7.5)/128), overflow-free 16-element half-group sums
	// (<= 61,410 < 65,504), and always guard subgroups with a WGSL 15.5 fullSg runtime check + shRed fallback.
	const rowsPerWg = isUnembed ? Q4_DRAFTER_UNEMBED_F16_SHX_ROWS_PER_WG : Q4_DRAFTER_F16_SHX_ROWS_PER_WG;
	const lanes = isUnembed ? 2 : Q4_DRAFTER_F16_SHX_LANES;
	const laneShift = lanes === 4 ? 2 : 1;
	const G = isUnembed ? 2 : 1;
	const wgSize = lanes * rowsPerWg; // 256 for unembed, 128 for block matmul
	const shXLen = B * G * 16; // B * 32 (<= 256) for unembed, B * 16 (<= 128) for block matmul
	const accDecls = range(B)
		.map((b) => `\tvar acc_${b} = 0.0;`)
		.join("\n");
	const outName = isUnembed ? "BaseLogits" : "Y";
	const strideExpr = isUnembed ? "p.vocabStride" : "p.rows";
	const loadBShift = G === 2 ? 5 : 4;
	const loadKMask = G * 16 - 1;
	const xSumIdxExpr = G === 2 ? "linIdx >> 4u" : "loadB";
	const wgPartXSum = `\t\t\tshRed[linIdx] = xSumPart;
\t\t\tworkgroupBarrier();
\t\t\tif (loadK16 < 8u) { shRed[linIdx] += shRed[linIdx + 8u]; }
\t\t\tworkgroupBarrier();
\t\t\tif (loadK16 < 4u) { shRed[linIdx] += shRed[linIdx + 4u]; }
\t\t\tworkgroupBarrier();
\t\t\tif (loadK16 < 2u) { shRed[linIdx] += shRed[linIdx + 2u]; }
\t\t\tworkgroupBarrier();
\t\t\tif (loadB < ${B}u && loadK16 == 0u) { shXSum[${xSumIdxExpr}] = shRed[linIdx] + shRed[linIdx + 1u]; }
\t\t\tworkgroupBarrier();`;
	const sgPartXSum = `\t\t\txSumPart += subgroupShuffleXor(xSumPart, 8u);
\t\t\txSumPart += subgroupShuffleXor(xSumPart, 4u);
\t\t\txSumPart += subgroupShuffleXor(xSumPart, 2u);
\t\t\txSumPart += subgroupShuffleXor(xSumPart, 1u);
\t\t\tif (loadB < ${B}u && loadK16 == 0u) { shXSum[${xSumIdxExpr}] = xSumPart; }
\t\t\tworkgroupBarrier();`;
	const unpackHalf = (wExpr: string, kExpr: string, gi: number) => `\t\t{
\t\t\tlet w = ${wExpr};
\t\t\tlet p0a = bitcast<vec2<f16>>(((w.x << 1u) & 0x001e001eu) | 0x44004400u) - cBias2;
\t\t\tlet p0b = bitcast<vec2<f16>>(((w.x >> 7u) & 0x001e001eu) | 0x44004400u) - cBias2;
\t\t\tlet u0 = vec4<f16>(p0a.x, p0b.x, p0a.y, p0b.y);
\t\t\tlet p1a = bitcast<vec2<f16>>(((w.x >> 3u) & 0x001e001eu) | 0x44004400u) - cBias2;
\t\t\tlet p1b = bitcast<vec2<f16>>(((w.x >> 11u) & 0x001e001eu) | 0x44004400u) - cBias2;
\t\t\tlet u1 = vec4<f16>(p1a.x, p1b.x, p1a.y, p1b.y);
\t\t\tlet p2a = bitcast<vec2<f16>>(((w.y << 1u) & 0x001e001eu) | 0x44004400u) - cBias2;
\t\t\tlet p2b = bitcast<vec2<f16>>(((w.y >> 7u) & 0x001e001eu) | 0x44004400u) - cBias2;
\t\t\tlet u2 = vec4<f16>(p2a.x, p2b.x, p2a.y, p2b.y);
\t\t\tlet p3a = bitcast<vec2<f16>>(((w.y >> 3u) & 0x001e001eu) | 0x44004400u) - cBias2;
\t\t\tlet p3b = bitcast<vec2<f16>>(((w.y >> 11u) & 0x001e001eu) | 0x44004400u) - cBias2;
\t\t\tlet u3 = vec4<f16>(p3a.x, p3b.x, p3a.y, p3b.y);
\t\t\tlet xk = ${kExpr};
${range(B)
	.map(
		(b) =>
			`\t\t\t{ let xb = ${b * G * 16 + gi * 16}u + xk; let d0 = dot(u0, shX[xb]) + dot(u1, shX[xb + 1u]); let d1 = dot(u2, shX[xb + 2u]) + dot(u3, shX[xb + 3u]); acc_${b} += sc * f32(d0 + d1); }`,
	)
	.join("\n")}
\t\t}`;
	const emitGroupStep = (gi: number) => {
		const gExpr = gi === 0 ? "g0" : "g0 + 1u";
		const biasLines = range(B)
			.map((b) => `\t\t\tacc_${b} += mid * shXSum[${b * G + gi}u];`)
			.join("\n");
		const innerDot =
			lanes === 4
				? unpackHalf("Q4Lo4[wRowBase + g * 4u + lane]", "lane * 4u", gi)
				: `\t\tlet wBase = wRowBase + g * 4u + lane;\n${unpackHalf("Q4Lo4[wBase]", "lane * 4u", gi)}\n${unpackHalf("Q4Lo4[wBase + 2u]", "lane * 4u + 8u", gi)}`;
		const body = `\t\tlet g = ${gExpr};
\t\tlet sb = unpack2x16float(Q4Meta[mRowBase + g]);
\t\tlet sc = sb.x * (128.0 / 15.0);
\t\tlet mid = sb.y + sb.x * 0.5;
${innerDot}
\t\tif (lane == 0u) {
${biasLines}
\t\t}`;
		return gi === 0 ? `\t\t{\n${body}\n\t\t}` : `\t\tif (g0 + 1u < groupsPerRow) {\n${body}\n\t\t}`;
	};
	const dotStage = G === 2 ? `${emitGroupStep(0)}\n${emitGroupStep(1)}` : emitGroupStep(0);
	const emitStoreLines = (fastSgPath: boolean) =>
		range(B)
			.map((b) => {
				const idx = `${b}u * ${strideExpr} + row`;
				const wr = addResidual
					? `${outName}[${idx}] = ${outName}[${idx}] + s;`
					: `${outName}[${idx}] = s;`;
				if (fastSgPath) {
					const sgReduce =
						lanes === 4
							? `\t\tvar s = acc_${b};
\t\ts += subgroupShuffleXor(s, 2u);
\t\ts += subgroupShuffleXor(s, 1u);`
							: `\t\tlet s = acc_${b} + subgroupShuffleXor(acc_${b}, 1u);`;
					return `\t{\n${sgReduce}\n\t\tif (lane == 0u && valid) { ${wr} }\n\t}`;
				}
				const wgPart =
					lanes === 4
						? `\t\tshRed[linIdx] = acc_${b};
\t\tworkgroupBarrier();
\t\tif (lane < 2u) { shRed[linIdx] += shRed[linIdx + 2u]; }
\t\tworkgroupBarrier();
\t\tif (lane == 0u && valid) {
\t\t\tlet s = shRed[linIdx] + shRed[linIdx + 1u];
\t\t\t${wr}
\t\t}
\t\tworkgroupBarrier();`
						: `\t\tshRed[linIdx] = acc_${b};
\t\tworkgroupBarrier();
\t\tif (lane == 0u && valid) {
\t\t\tlet s = shRed[linIdx] + shRed[linIdx + 1u];
\t\t\t${wr}
\t\t}
\t\tworkgroupBarrier();`;
				return `\t{\n${wgPart}\n\t}`;
			})
			.join("\n");
	const emitBranch = (fastSgPath: boolean) => {
		const linDecl = fastSgPath ? `\tlet linIdx = sgId * sgSize + sgLane;` : `\tlet linIdx = lid.y * ${lanes}u + lid.x;`;
		const rowBaseSetup = indirectVocab
			? `\tlet srcRow = min(VocabIds[rc], maxSrcRows - 1u);
\tlet mRowBase = srcRow * groupsPerRow;
\tlet wRowBase = srcRow * (groupsPerRow * 4u);`
			: `\tlet mRowBase = rc * groupsPerRow;
\tlet wRowBase = rc * (groupsPerRow * 4u);`;
		const xLoadLine =
			G === 2
				? `\t\t\tlet colV = g0 * 16u + loadK;
\t\t\tvar xc = vec4<f32>(0.0);
\t\t\tif (colV < cols4) {
\t\t\t\txc = clamp(X[loadB * cols4 + colV], vec4<f32>(-65504.0), vec4<f32>(65504.0));
\t\t\t}`
				: `\t\t\tlet xv = X[loadB * cols4 + g0 * 16u + loadK];
\t\t\tlet xc = clamp(xv, vec4<f32>(-65504.0), vec4<f32>(65504.0));`;
		return `${linDecl}
\tlet lane = linIdx & ${lanes - 1}u;
\tlet rowInWg = linIdx >> ${laneShift}u;
\tlet loadB = linIdx >> ${loadBShift}u;
\tlet loadK = linIdx & ${loadKMask}u;
\tlet loadK16 = linIdx & 15u;
\tlet row = wg.x * ${rowsPerWg}u + rowInWg;
\tlet valid = row < ${rowsExpr};
\tlet rc = min(row, ${rowsExpr} - 1u);
${rowBaseSetup}
${accDecls}
\tfor (var g0 = 0u; g0 < groupsPerRow; g0 += ${G}u) {
\t\tvar xSumPart = 0.0;
\t\tif (loadB < ${B}u) {
${xLoadLine}
\t\t\tshX[linIdx] = vec4<f16>(xc);
\t\t\txSumPart = (xc.x + xc.y) + (xc.z + xc.w);
\t\t}
${fastSgPath ? sgPartXSum : wgPartXSum}
${dotStage}
\t\tworkgroupBarrier();
\t}
${emitStoreLines(fastSgPath)}`;
	};
	const pStruct = isUnembed
		? "struct Q4BatchUnembedParams { validVocab: u32, vocabStride: u32, hidden: u32, B: u32 }"
		: "struct Q4BlockParams { rows: u32, cols: u32, B: u32, _pad: u32 }";
	const pType = isUnembed ? "Q4BatchUnembedParams" : "Q4BlockParams";
	const rowsExpr = isUnembed ? "p.validVocab" : "p.rows";
	const colsExpr = isUnembed ? "p.hidden" : "p.cols";
	const sgHeader = useSubgroups ? SUBGROUP_DIRECTIVES + "diagnostic(off, subgroup_uniformity);\n" : "";
	const header = "enable f16;\n" + sgHeader;
	const sgParams = useSubgroups ? SUBGROUP_PARAMETERS : "";
	const body = useSubgroups
		? `\tlet fullSg = sgSize >= 16u && (sgSize & (sgSize - 1u)) == 0u && sgSize * sgCount == ${wgSize}u;
\tif (fullSg) {
${emitBranch(true)}
\t} else {
${emitBranch(false)}
\t}`
		: emitBranch(false);

	return /* wgsl */ `${header}${pStruct}
@group(0) @binding(0) var<uniform> p: ${pType};
@group(0) @binding(1) var<storage, read> Q4Lo4: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> Q4Meta: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> ${outName}: array<f32>;
${indirectVocab ? "@group(0) @binding(5) var<storage, read> VocabIds: array<u32>;\n" : ""}var<workgroup> shX: array<vec4<f16>, ${shXLen}>;
var<workgroup> shXSum: array<f32, ${B * G}>;
var<workgroup> shRed: array<f32, ${wgSize}>;

@compute @workgroup_size(${lanes}, ${rowsPerWg}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${sgParams}) {
	if (${rowsExpr} == 0u || p.B != ${B}u) { return; }
	let groupsPerRow = ${colsExpr} >> 6u;
	let cols4 = ${colsExpr} >> 2u;
${indirectVocab ? `\tif (groupsPerRow == 0u) { return; }\n\tlet maxSrcRows = min(arrayLength(&Q4Meta) / groupsPerRow, arrayLength(&Q4Lo4) / (groupsPerRow * 4u));\n\tif (maxSrcRows == 0u || arrayLength(&VocabIds) < ${rowsExpr}) { return; }\n` : ""}	let cBias2 = vec2<f16>(4.05859375h);
${body}
}`;
}

/**
 * 1c. Opt-in 2-barrier shared-X FP16-ALU fixed-B Q4_G64 block matmul (`L=4` wg128, `32` rows/WG).
 *     Unpacks 4-bit codes via exact 0-ULP IEEE-754 f16 bitcast at `(q - 7.5) / 128` (zero weight
 *     quantization error, provably f16-overflow-free for clamped `|x| <= 65504`) with FP32 group &
 *     offset accumulation and an always-guarded WGSL 15.5 subgroup/workgroup fallback.
 *     Eliminates register spill at `B=4..8` on 16-core Apple Silicon GPUs.
 *     Drop-in buffer & uniform layout with `q4BlockMatmulParams(rows, cols, B)` (requires `p.B == B`).
 *     Dispatched `(q4DrafterF16ShXWorkgroups(rows), 1, 1)`.
 */
export function q4BlockMatmulF16ShXFixedBWGSL(
	B: number,
	addResidual = false,
	useSubgroups = false,
	fixedSubgroups16 = false,
): string {
	return emitQ4F16ShXFixedBWGSL(B, false, addResidual, useSubgroups, fixedSubgroups16);
}

/**
 * 2c. Opt-in grouped-barrier shared-X FP16-ALU fixed-B Q4_G64 batched base-logit unembed (`L=2` wg256, `128` rows/WG, `G=2`).
 *     Drop-in buffer & uniform layout with `q4BatchedUnembedParams(validVocab, vocabStride, hidden, B)`
 *     (requires `p.B == B`). Dispatched `(q4DrafterUnembedF16ShXWorkgroups(validVocab), 1, 1)`.
 */
export function q4BatchedUnembedF16ShXFixedBWGSL(
	B: number,
	useSubgroups = false,
	fixedSubgroups16 = false,
	indirectVocab = false,
): string {
	return emitQ4F16ShXFixedBWGSL(B, true, false, useSubgroups, fixedSubgroups16, indirectVocab);
}

export function createQ4DrafterPipelines(
	device: GPUDevice,
	opts: { forceWorkgroupFallback?: boolean; forceF32?: boolean } = {},
): Q4DrafterPipelines {
	const adapterInfo = (device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }).adapterInfo;
	const minSg = adapterInfo?.subgroupMinSize ?? 0;
	const maxSg = adapterInfo?.subgroupMaxSize ?? 0;
	const hasSg = !opts.forceWorkgroupFallback && device.features.has("subgroups");
	const hasSgId = globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("subgroup_id") ?? false;
	const useSubgroups = hasSg && minSg >= Q4_DRAFTER_LANES && hasSgId;
	const usesSubgroups32 = hasSg && hasSgId && minSg === 32 && maxSg === 32;
	const usesFixedSubgroups16 = useSubgroups && (minSg === 16 || minSg === 32) && minSg === maxSg;
	const tag = useSubgroups ? "sg16" : "wg16";
	const mk = (label: string, code: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
		});
	const fixedMatCache = new Map<string, GPUComputePipeline>();
	const supportsF16ShX = !opts.forceF32 && device.features.has("shader-f16");
	const usesF16ShXSubgroups = supportsF16ShX && useSubgroups;
	const usesFixedF16ShXSubgroups = usesF16ShXSubgroups && usesFixedSubgroups16;
	const fixedUnembedCache = new Map<number, GPUComputePipeline>();
	const fixedIndirectUnembedCache = new Map<number, GPUComputePipeline>();
	const f16ShXMatCache = new Map<string, GPUComputePipeline>();
	const f16ShXUnembedCache = new Map<number, GPUComputePipeline>();
	const f16ShXIndirectUnembedCache = new Map<number, GPUComputePipeline>();
	return {
		usesSubgroups: useSubgroups,
		usesSubgroups32,
		usesFixedSubgroups16,
		blockMatmul: mk(`q4_drafter_block_matmul_${tag}`, q4BlockMatmulWGSL(false, useSubgroups)),
		blockMatmulAdd: mk(`q4_drafter_block_matmul_add_${tag}`, q4BlockMatmulWGSL(true, useSubgroups)),
		batchedUnembedBase: mk(`q4_drafter_batched_unembed_${tag}`, q4BatchedUnembedBaseWGSL(useSubgroups)),
		screenedFold: mk(`q4_drafter_screened_fold_${tag}`, q4ScreenedFoldWGSL(useSubgroups)),
		getBlockMatmulFixedB(B: number, addResidual = false): GPUComputePipeline {
			boundedInt("B", B, 1, Q4_DRAFTER_MAX_B);
			const key = `${B}:${addResidual ? 1 : 0}`;
			let p = fixedMatCache.get(key);
			if (!p) {
				const fTag = usesSubgroups32 ? "sg32" : "wg32";
				p = mk(
					`q4_drafter_fixed_b${B}${addResidual ? "_add" : ""}_${fTag}`,
					q4BlockMatmulFixedBWGSL(B, addResidual, usesSubgroups32),
				);
				fixedMatCache.set(key, p);
			}
			return p;
		},
		getBatchedUnembedFixedB(B: number): GPUComputePipeline {
			boundedInt("B", B, 1, Q4_DRAFTER_MAX_B);
			let p = fixedUnembedCache.get(B);
			if (!p) {
				const fTag = usesFixedSubgroups16 ? "sg16_fast" : "wg16";
				p = mk(`q4_drafter_unembed_b${B}_${fTag}`, q4BatchedUnembedFixedBWGSL(B, usesFixedSubgroups16));
				fixedUnembedCache.set(B, p);
			}
			return p;
		},
		getBatchedUnembedIndirectFixedB(B: number): GPUComputePipeline {
			boundedInt("B", B, 1, Q4_DRAFTER_MAX_B);
			let p = fixedIndirectUnembedCache.get(B);
			if (!p) {
				const fTag = usesFixedSubgroups16 ? "sg16_fast" : "wg16";
				p = mk(`q4_drafter_unembed_indirect_b${B}_${fTag}`, q4BatchedUnembedFixedBWGSL(B, usesFixedSubgroups16, true));
				fixedIndirectUnembedCache.set(B, p);
			}
			return p;
		},
		supportsF16ShX,
		usesF16ShXSubgroups,
		getBlockMatmulF16ShXFixedB(B: number, addResidual = false): GPUComputePipeline | null {
			boundedInt("B", B, 1, Q4_DRAFTER_MAX_B);
			if (typeof addResidual !== "boolean") {
				throw new RangeError("addResidual must be boolean");
			}
			if (!supportsF16ShX) return null;
			const key = `${B}:${addResidual ? 1 : 0}`;
			let p = f16ShXMatCache.get(key);
			if (!p) {
				const fTag = usesFixedF16ShXSubgroups ? "sg16_fast_f16shx" : usesF16ShXSubgroups ? "sg_f16shx" : "wg_f16shx";
				p = mk(
					`q4_drafter_f16shx_b${B}${addResidual ? "_add" : ""}_${fTag}`,
					q4BlockMatmulF16ShXFixedBWGSL(B, addResidual, usesF16ShXSubgroups, usesFixedF16ShXSubgroups),
				);
				f16ShXMatCache.set(key, p);
			}
			return p;
		},
		getBatchedUnembedF16ShXFixedB(B: number): GPUComputePipeline | null {
			boundedInt("B", B, 1, Q4_DRAFTER_MAX_B);
			if (!supportsF16ShX) return null;
			let p = f16ShXUnembedCache.get(B);
			if (!p) {
				const fTag = usesFixedF16ShXSubgroups ? "sg16_fast_f16shx" : usesF16ShXSubgroups ? "sg_f16shx" : "wg_f16shx";
				p = mk(
					`q4_drafter_unembed_f16shx_b${B}_${fTag}`,
					q4BatchedUnembedF16ShXFixedBWGSL(B, usesF16ShXSubgroups, usesFixedF16ShXSubgroups),
				);
				f16ShXUnembedCache.set(B, p);
			}
			return p;
		},
		getBatchedUnembedF16ShXIndirectFixedB(B: number): GPUComputePipeline | null {
			boundedInt("B", B, 1, Q4_DRAFTER_MAX_B);
			if (!supportsF16ShX) return null;
			let p = f16ShXIndirectUnembedCache.get(B);
			if (!p) {
				const fTag = usesFixedF16ShXSubgroups ? "sg16_fast_f16shx" : usesF16ShXSubgroups ? "sg_f16shx" : "wg_f16shx";
				p = mk(
					`q4_drafter_unembed_f16shx_indirect_b${B}_${fTag}`,
					q4BatchedUnembedF16ShXFixedBWGSL(B, usesF16ShXSubgroups, usesFixedF16ShXSubgroups, true),
				);
				f16ShXIndirectUnembedCache.set(B, p);
			}
			return p;
		},
	};
}
