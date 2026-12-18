// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/quant/inkling-mixed-moe-quant.ts
//
// Track B (2b.1, purely additive): Quality-Preserving Sub-9.5 GiB Selective Mixed-Precision
// Quantizer (Q25_G64 + Q3_G64 + Q4/Q6 Dense + BF16 Routers/Norms) & WebGPU K-Step MoE Kernels
// for Published `thinkingmachines/Inkling-2-Mini @ fcd43a4` (H=2304, I=1152, E=128, L=24->48).
//
// Real-weight motivation (measured on real published Layer 0/12 NVFP4 & Layer 20 MXFP8 experts):
//   - Naive Q2_G64 min-max (2.25 bpw): 0.909 weight cos / 0.769 FFN cos / 0.42 dB FFN SQNR (collapses).
//   - Q25_G64 5-level symmetric Lloyd-Max LM5 (2.75 bpw, zero-centered with exact 0):
//       0.960 weight cos (+4.2 dB) / 0.866 FFN cos / 5.94 dB FFN SQNR (+5.52 dB over naive Q2).
//   - Mixed Q25_G64 w13 + Q3_G64 w2 (2.92 bpw): 0.883 FFN cos / 6.51 dB FFN SQNR (+6.09 dB).
//   - Selective mixed published Inkling 2 Mini ("balanced-9.3gib"):
//       BF16 routers/norms/SConv + Q4 embed + Q6 unembed + Q4 attn + 8 sensitive MoE layers at Q3_G64
//       (L0 input, L5/11/17 global attn, L20..23 MXFP8 epilogue) + 16 inner MoE layers at Q25_G64
//       (36 of 48 expert visits) = 9.255 GiB total weights (<= 9.50 GiB ceiling, 251 MiB headroom).
//   - Real fcd43a4 checkpoint, teacher-forced vs native (Q4 dense), code / prose text:
//       uniform Q3: mean KL 0.059 / 0.073, top-1 93.9% / 90.2%
//       balanced-9.3gib experts: 0.070 / 0.115, top-1 93.6% / 89.6%
//       all-Q25: 0.114 / 0.159, top-1 91.8% / 87.0%
//     (docs/benchmarks/2b.1-sub95gib-mixed-moe-quant.md)
//
// Q25_G64 bit-exact layout (2.75 bpw exact, any cols divisible by 128):
//   - 64 weights = 16 quads of 4 base-5 digits (5^4 = 625 < 1024 = 2^10 -> 10 bits/quad = 160 bits)
//   - Packed: 5 u32 words per 64 weights (2.50 bpw):
//       w0..w4 each hold 3 unsplit 10-bit quads at bits [0..9], [10..19], [20..29],
//       plus 2 bits of quad 15 in bits [30..31] (w0:[0..1], w1:[2..3], ..., w4:[8..9]).
//   - Sc: 1 u32 packed pair of FP16 symmetric scales per 128 weights (0.25 bpw).
//   - WGSL decode uses exact reciprocal multiply `q = (c * 52429u) >> 18u` (verified exact for 0..624),
//     zero integer division, zero zero-point bias, <= 6 storage buffers/stage, subgroup + WG fallback.

import { MXFP8_GROUP, NVFP4_GROUP, mxfp8ByteLength, nvfp4ByteLength } from "../webgpu/fp-formats.ts";
import { REDUCE_TOKENS_WGSL } from "../webgpu/nvfp4-grouped-moe.ts";
import {
	BUILD_KSTEP_TILES_WGSL,
	KSTEP_BN_DOWN,
	KSTEP_BN_GATEUP,
	KSTEP_LANES,
	KSTEP_ROW_GROUPS,
	type KStepMoePipelineOptions,
} from "../webgpu/nvfp4-kstep-moe.ts";
import { fromF16Bits, toF16Bits } from "../webgpu/q4.ts";
import {
	Q3_BUILD_TILES_M2_SG32_WGSL,
	Q3_BUILD_TILES_M2_WGSL,
	maxQ3M2Tiles,
	q3BuildTilesM2Sg32Supported,
	q3ByteLength,
} from "../webgpu/inkling-q3-kstep-moe.ts";

export const Q25_GROUP_SIZE = 64;
export const Q25_WORDS_PER_GROUP = 5;
export const Q25_BPW = 2.75;
export const Q25_KSTEP_DIRECT_ROW_GROUPS = 8; // @workgroup_size(8, 8, 1) = 64 threads (2 Apple Metal subgroups)
export const Q25_KSTEP_DIRECT_WG_SIZE = KSTEP_LANES * Q25_KSTEP_DIRECT_ROW_GROUPS; // 64
export const Q25_KSTEP_DIRECT_BN_GATEUP = Q25_KSTEP_DIRECT_ROW_GROUPS; // 8 (gate, up) pairs/WG -> wgX = 144 on I=1152
export const Q25_KSTEP_DIRECT_BN_DOWN = Q25_KSTEP_DIRECT_ROW_GROUPS * 2; // 16 rows/WG -> wgX = 144 on H=2304
export const Q25_M2_TILE_M = 2;
export const Q25_M2_WG_SIZE = 64;
export const Q25_M2_GU_LANES = 8;
export const Q25_M2_GU_WG_Y = 8; // @workgroup_size(8, 8, 1) = 64 threads (2 Apple Metal subgroups)
export const Q25_M2_BN_GATEUP = 8; // 8 (gate, up) pairs/WG -> wgX = 144 on I=1152
export const Q25_M2_DN_LANES = 4; // @workgroup_size(4, 16, 1) = 64 threads (2 Apple Metal subgroups)
export const Q25_M2_DN_WG_Y = 16;
export const Q25_M2_BN_DOWN = 32; // 16 groups * 2 rows/group = 32 rows/WG -> wgX = 72 on H=2304
export const Q25_PREFILL_BM = 64; // 64 raw rows/WG: 32 (gate, up) pairs in gateUp, 64 hidden outputs in down
export const Q25_PREFILL_BN_GATEUP = 32; // intermediate channels per WG -> wgX = 36 on I=1152
export const Q25_PREFILL_BN_DOWN = 64; // hidden channels per WG -> wgX = 36 on H=2304
export const Q25_PREFILL_BK = 64; // 1 full Q2.5_G64 scale group (5 u32 words = 16 quads = 64 weights)
export const Q25_PREFILL_M8_TILE_M = 8; // @workgroup_size(16, 4, 1) = 64 threads (reuses TILE_M=8 KStepExpertTile)
export const Q25_PREFILL_M8_SMEM_BYTES = 9888; // (64*17 + 8*17)*8 + 3*8*4 (group f16 scale packed in smW[dw + 16u].x padding)
export const Q25_PREFILL_M16_TILE_M = 16; // @workgroup_size(16, 8, 1) = 128 threads (2-thread/row Q2.5 decode, mPerT=2)
export const Q25_PREFILL_M16_TILE_BYTES = 80; // 16 B header + 4 * vec4<u32> (16 packed pairs)
export const Q25_PREFILL_M16_SMEM_BYTES = 11072; // (64*17 + 16*17)*8 + 3*16*4 <= 16 KiB
export const Q25_BUILD_TILES_FAST_SMEM_BYTES = 10240; // 4*128*4 + 2048*4 <= 16 KiB (portable WebGPU 1.0 atomic histogram)
export const Q25_LM5_LEVELS = [-1.724148, -0.764595, 0.0, 0.764595, 1.724148] as const;
export const Q25_LM5_THRESHOLDS = [-1.2443715, -0.3822975, 0.3822975, 1.2443715] as const;
export const Q25_LM5_MAX = 1.724148;
export const Q25_MSE_CLIPS = [1.0, 0.88, 0.76, 0.65] as const;

export const SUB_95_GIB_CEILING_BYTES = Math.floor(9.5 * 1024 * 1024 * 1024); // 10,200,547,328 B

export type MixedDensePrecision = "bf16" | "q6" | "q4";
export type MixedExpertPrecision = "nvfp4" | "mxfp8" | "q3" | "q25" | "q2_naive";
export type MixedQuantProfileId = "balanced-9.3gib" | "bf16-embed-9.5gib" | "hot-cold-tiered-9.4gib";

export interface LayerExpertAllocation {
	layerIdx: number;
	/** Published checkpoint format ("nvfp4" for L0..19, "mxfp8" for L20..23). */
	publishedFormat: "nvfp4" | "mxfp8";
	/** Visits in the 24 -> 48 Inkling 2 Mini loop schedule (1 for prologue/epilogue, 3 for core L6..17). */
	loopVisits: number;
	isGlobalAttention: boolean;
	w13Precision: MixedExpertPrecision;
	w2Precision: MixedExpertPrecision;
	/** Number of hot experts per layer promoted to Q3_G64 when w13Precision === "q25" (0 = uniform layer). */
	hotExpertsAtQ3: number;
	layerExpertBytes: number;
}

export interface MixedQuantBudgetPlan {
	profile: MixedQuantProfileId | "custom";
	maxBudgetBytes: number;
	withinBudget: boolean;
	headroomBytes: number;
	embedPrecision: MixedDensePrecision;
	unembedPrecision: MixedDensePrecision;
	attentionPrecision: MixedDensePrecision;
	nonExpertBytes: {
		routersNormsControlBf16: number;
		attention: number;
		embed: number;
		unembed: number;
		total: number;
	};
	expertBytesTotal: number;
	totalWeightBytes: number;
	totalWeightGiB: number;
	effectiveExpertBpw: number;
	/** Exact single-expert byte footprints (`w13 + w2`) ready for 2b.2 OPFS expert cache slot sizing. */
	perExpertBytes: {
		nvfp4: number;
		mxfp8: number;
		q3: number;
		q25: number;
		mixedQ25W13Q3W2: number;
	};
	layers: LayerExpertAllocation[];
}

export interface Q25PackedTensor {
	experts: number;
	rowsPerExpert: number;
	cols: number;
	/** 5 u32 words per 64 weights (`[experts * rowsPerExpert * (cols / 64) * 5]`). */
	packed: Uint32Array;
	/** Packed pairs of FP16 symmetric scales (2 groups of 64 = 128 weights/u32). */
	scales: Uint32Array;
}

export interface Q25RequantDispatch {
	uniform: ArrayBuffer;
	wgX: number;
	wgY: number;
	totalPairs128: number;
	packedBytes: number;
	scalesBytes: number;
}

export type Q25KStepDecodeMode = "lut_f32" | "lut_f16" | "lut_p16" | "poly";

export interface Q25KStepPipelineOptions extends KStepMoePipelineOptions {
	/**
	 * Weight quad decode mode:
	 * - `"lut_f32"` (default): 10 KB `var<workgroup> lm5QuadF32: array<vec4<f32>, 625>` seeded once per WG
	 *   from `decode_quad5` (0-ULP bit-exact parity vs `"poly"`, `1.62x-2.09x` faster on Apple Metal-3).
	 * - `"lut_f16"` (opt-in, requires `shader-f16`): 5 KB `var<workgroup> lm5QuadF16: array<vec4<f16>, 625>`
	 *   seeded once per WG and widened to `vec4<f32>` before FP32 `dot()` (half SRAM vs `lut_f32`, higher occupancy).
	 * - `"lut_p16"` (opt-in): portable 5 KB `var<workgroup> lm5QuadP16: array<vec2<u32>, 625>`
	 *   packed via `pack2x16float`/`unpack2x16float` (half SRAM, zero `shader-f16` requirement, FP32 `dot()`).
	 *   Both half modes round the LM5 levels to f16 (up to 2.7e-4 relative error at +/-1.724148), so they are not
	 *   bit-exact vs `"lut_f32"`; keep them opt-in until real-checkpoint token parity is measured.
	 * - `"poly"`: per-quad polynomial `decode_quad5` (retained opt-in A/B regression control).
	 */
	decodeMode?: Q25KStepDecodeMode;
	/** Defer per-pipeline shader compilation until first property access (default false). */
	lazy?: boolean;
	/** Read compact 19-bit pair-packed Q25 (`21 B/group`, half-size `ScHi`) instead of shipped 22 B/group (default false). */
	compact19?: boolean;
	/** Read compact 20-byte/group Q25 with per-expert-plane 256-entry f16 scale palette (`512 B/plane`, default false). */
	compact20?: boolean;
	/** Disable opt-in shared-X FP16-ALU seqH M4 MoE pipelines so their lazy getters return null (default false). */
	forceF32?: boolean;
}

export interface Q25PrefillF16PipelineOptions extends KStepMoePipelineOptions {
	/** Read compact 19-bit pair-packed Q25 (`21 B/group`, half-size `ScHi`) instead of shipped 22 B/group (default false). */
	compact19?: boolean;
	/** Read compact 20-byte/group Q25 with per-expert-plane 256-entry f16 scale palette (`512 B/plane`, default false). */
	compact20?: boolean;
}

export type Q25CompactMode = false | true | "compact20";

function assertValidQ25CompactMode(mode: Q25CompactMode): void {
	if (mode !== false && mode !== true && mode !== "compact20") {
		throw new RangeError(`Invalid Q25 compact mode: ${String(mode)} (expected false, true, or "compact20")`);
	}
}

function resolveQ25CompactMode(opts: { compact19?: boolean; compact20?: boolean }): Q25CompactMode {
	if (opts.compact19 !== undefined && typeof opts.compact19 !== "boolean") {
		throw new RangeError(`Invalid compact19 option: ${String(opts.compact19)} (expected boolean)`);
	}
	if (opts.compact20 !== undefined && typeof opts.compact20 !== "boolean") {
		throw new RangeError(`Invalid compact20 option: ${String(opts.compact20)} (expected boolean)`);
	}
	if (opts.compact19 === true && opts.compact20 === true) {
		throw new RangeError("Q25 compact19 and compact20 options are mutually exclusive");
	}
	return opts.compact20 === true ? "compact20" : opts.compact19 === true;
}

export interface Q25PrefillF16Pipelines {
	readonly buildTilesFastM8: GPUComputePipeline | null;
	readonly buildTilesM16: GPUComputePipeline | null;
	readonly gateUpM8: GPUComputePipeline;
	readonly downM8: GPUComputePipeline;
	readonly gateUpM16: GPUComputePipeline | null;
	readonly downM16: GPUComputePipeline | null;
}

export interface Q25KStepPipelines {
	readonly usesSubgroups: boolean;
	readonly usesSubgroupsM2: boolean;
	/** True when `buildTilesM2` uses the fixed-32-lane subgroup planner (`Q3_BUILD_TILES_M2_SG32_WGSL`). */
	readonly usesBuildTilesM2Sg32?: boolean;
	readonly decodeMode: Q25KStepDecodeMode;
	readonly nvfp4ToQ25: GPUComputePipeline;
	readonly mxfp8ToQ25: GPUComputePipeline;
	readonly buildTiles: GPUComputePipeline;
	readonly buildTilesM2: GPUComputePipeline;
	readonly gateUp: GPUComputePipeline;
	readonly down: GPUComputePipeline;
	readonly gateUpDirect: GPUComputePipeline;
	readonly downDirect: GPUComputePipeline;
	readonly gateUpM2: GPUComputePipeline;
	readonly downM2: GPUComputePipeline;
	readonly gateUpM2Direct: GPUComputePipeline;
	readonly downM2Direct: GPUComputePipeline;
	readonly buildTilesM3: GPUComputePipeline;
	readonly gateUpSeqH: GPUComputePipeline;
	readonly downSeqH: GPUComputePipeline;
	readonly gateUpSeqHDirect: GPUComputePipeline;
	readonly downSeqHDirect: GPUComputePipeline;
	/** True when shader-f16 is enabled on device and forceF32 is not set. */
	readonly supportsSeqHF16ShX: boolean;
	/** True when the lazy shared-X FP16-ALU seqH M4 pipelines use subgroup reductions (with runtime WGSL 15.5 fallback). */
	readonly usesSubgroupsSeqHF16ShX: boolean;
	/** Always-lazy TILE_M=4 expert tile planner (pure u32, identical bindings to buildTilesM3). */
	readonly buildTilesM4: GPUComputePipeline;
	/** Always-lazy shared-X FP16-ALU TILE_M=4 Q25 seqH gate_up (indirect). Null without shader-f16 or when forceF32=true. */
	readonly gateUpSeqHF16ShX: GPUComputePipeline | null;
	/** Always-lazy shared-X FP16-ALU TILE_M=4 Q25 seqH down (indirect). Null without shader-f16 or when forceF32=true. */
	readonly downSeqHF16ShX: GPUComputePipeline | null;
	/** Always-lazy shared-X FP16-ALU TILE_M=4 Q25 seqH gate_up (direct). Null without shader-f16 or when forceF32=true. */
	readonly gateUpSeqHF16ShXDirect: GPUComputePipeline | null;
	/** Always-lazy shared-X FP16-ALU TILE_M=4 Q25 seqH down (direct). Null without shader-f16 or when forceF32=true. */
	readonly downSeqHF16ShXDirect: GPUComputePipeline | null;
	/** Always-lazy vec4<f16> shared-X TILE_M=2 Q25 seqH gate_up (indirect, pairs with buildTilesM2). Null without shader-f16 or when forceF32=true. */
	readonly gateUpSeqHM2F16ShX: GPUComputePipeline | null;
	/** Always-lazy vec4<f16> shared-X TILE_M=2 Q25 seqH down (indirect, pairs with buildTilesM2). Null without shader-f16 or when forceF32=true. */
	readonly downSeqHM2F16ShX: GPUComputePipeline | null;
	/** Always-lazy vec4<f16> shared-X TILE_M=2 Q25 seqH gate_up (direct, pairs with buildTilesM2). Null without shader-f16 or when forceF32=true. */
	readonly gateUpSeqHM2F16ShXDirect: GPUComputePipeline | null;
	/** Always-lazy vec4<f16> shared-X TILE_M=2 Q25 seqH down (direct, pairs with buildTilesM2). Null without shader-f16 or when forceF32=true. */
	readonly downSeqHM2F16ShXDirect: GPUComputePipeline | null;
	readonly reduceTokens: GPUComputePipeline;
}

const REQUANT_WG_SIZE = 64;
const range = (n: number) => Array.from({ length: n }, (_, i) => i);

function boundedInt(name: string, val: number, min: number, max: number): void {
	if (!Number.isSafeInteger(val) || val < min || val > max) {
		throw new RangeError(`${name} (${val}) must be an integer in [${min}, ${max}]`);
	}
}

export function densePrecisionBytes(prec: MixedDensePrecision, rows: number, cols: number): number {
	boundedInt("rows", rows, 1, 0x1000000);
	boundedInt("cols", cols, 64, 0x1000000);
	if (prec === "bf16") return rows * cols * 2;
	if (prec === "q4") return (rows * cols) / 2 + (rows * cols) / 16; // 4.50 bpw (lo4 + f16 span/min per 64)
	if (prec === "q6") return (rows * cols * 3) / 4 + (rows * cols) / 16; // 6.50 bpw (lo4 + hi2 + f16 span/min per 64)
	throw new RangeError(`Unknown dense precision "${String(prec)}"`);
}

export function q25ByteLength(experts: number, rowsPerExpert: number, cols: number): number {
	boundedInt("experts", experts, 1, 0xffffff);
	boundedInt("rowsPerExpert", rowsPerExpert, 1, 0xffffff);
	boundedInt("cols", cols, 128, 0xffffff);
	if (cols % 128 !== 0) throw new RangeError(`Q25_G64 requires cols (${cols}) divisible by 128`);
	const totalRows = experts * rowsPerExpert;
	const groups64 = totalRows * (cols / 64);
	// 5 u32 = 20 B payload per 64 weights + 2 B FP16 scale per 64 weights = 22 B / 64 = 2.75 bpw
	return groups64 * 20 + groups64 * 2;
}

export function expertMatrixBytes(prec: MixedExpertPrecision, experts: number, rowsPerExpert: number, cols: number): number {
	if (prec === "q25") return q25ByteLength(experts, rowsPerExpert, cols);
	if (prec === "q3") return q3ByteLength(experts, rowsPerExpert, cols);
	if (prec === "nvfp4") return nvfp4ByteLength(experts, rowsPerExpert, cols);
	if (prec === "mxfp8") return mxfp8ByteLength(experts, rowsPerExpert, cols);
	const total = experts * rowsPerExpert * cols;
	if (prec === "q2_naive") return total / 4 + (total / 64) * 4; // 2.50 bpw (2-bit + f16 span/min per 64)
	throw new RangeError(`Unknown expert precision "${String(prec)}"`);
}

/** Exact published `thinkingmachines/Inkling-2-Mini @ fcd43a4` sub-9.5 GiB selective mixed-precision budget planner. */
export function planInklingMixedQuantization(
	profile: MixedQuantProfileId = "balanced-9.3gib",
	opts: {
		maxBudgetBytes?: number;
		enforceBudget?: boolean;
		customLayerQ3Set?: ReadonlySet<number>;
		customW2AtQ3?: boolean;
		customHotExpertsAtQ3?: number;
		embedPrecision?: MixedDensePrecision;
		unembedPrecision?: MixedDensePrecision;
		attentionPrecision?: MixedDensePrecision;
	} = {},
): MixedQuantBudgetPlan {
	const maxBudgetBytes = opts.maxBudgetBytes ?? SUB_95_GIB_CEILING_BYTES;
	if (!Number.isSafeInteger(maxBudgetBytes) || maxBudgetBytes <= 0) {
		throw new RangeError(`maxBudgetBytes (${maxBudgetBytes}) must be a positive integer`);
	}

	// Exact published thinkingmachines/Inkling-2-Mini @ fcd43a4 constants
	const L = 24;
	const H = 2304;
	const I = 1152;
	const E = 128;
	const V = 201024;
	const qDim = 24 * 128; // 3072 (numAttentionHeads=24, headDim=128)
	const kvDim = 8 * 128; // 1024 (numKeyValueHeads=8, headDim=128)
	const rDim = 24 * 16; // 384  (dRel=16)
	const globalLayers = new Set([5, 11, 17, 23]);

	let embedPrecision: MixedDensePrecision;
	let unembedPrecision: MixedDensePrecision;
	let attentionPrecision: MixedDensePrecision;
	let q3Layers: Set<number>;
	let w2AtQ3 = false;
	let hotExpertsAtQ3 = 0;

	if (profile === "balanced-9.3gib") {
		embedPrecision = opts.embedPrecision ?? "q4";
		unembedPrecision = opts.unembedPrecision ?? "q6";
		attentionPrecision = opts.attentionPrecision ?? "q4";
		// Sensitive layers: L0 (embedding entry), L5/11/17 (global attention), L20..23 (published MXFP8 epilogue)
		q3Layers = new Set(opts.customLayerQ3Set ?? [0, 5, 11, 17, 20, 21, 22, 23]);
	} else if (profile === "bf16-embed-9.5gib") {
		embedPrecision = opts.embedPrecision ?? "bf16";
		unembedPrecision = opts.unembedPrecision ?? "q4";
		attentionPrecision = opts.attentionPrecision ?? "q4";
		// Keeps full BF16 embed for zero-conversion DSpark drafter sharing + top-3 most sensitive epilogue/entry layers at Q3
		q3Layers = new Set(opts.customLayerQ3Set ?? [0, 22, 23]);
	} else if (profile === "hot-cold-tiered-9.4gib") {
		embedPrecision = opts.embedPrecision ?? "q4";
		unembedPrecision = opts.unembedPrecision ?? "q4";
		attentionPrecision = opts.attentionPrecision ?? "q4";
		q3Layers = new Set(opts.customLayerQ3Set ?? [0, 20, 21, 22, 23]);
		w2AtQ3 = opts.customW2AtQ3 ?? true;
		hotExpertsAtQ3 = opts.customHotExpertsAtQ3 ?? 16; // top-16 Zipf hot experts in inner layers at Q3_G64
	} else {
		throw new RangeError(`Unknown mixed quant profile "${String(profile)}"`);
	}

	if (opts.customW2AtQ3 !== undefined) w2AtQ3 = opts.customW2AtQ3;
	if (opts.customHotExpertsAtQ3 !== undefined) {
		boundedInt("customHotExpertsAtQ3", opts.customHotExpertsAtQ3, 0, E);
		hotExpertsAtQ3 = opts.customHotExpertsAtQ3;
	}
	for (const idx of q3Layers) boundedInt("layerIdx", idx, 0, L - 1);

	// Routers (24 * 128 * 2304 BF16) + router biases + attn_sink_proj + norms + SConv + loop controllers + rel_pos
	const routerBytes = L * (E * H * 2 + E * 2 + 24 * H * 2);
	const normsAndControlBytes = L * (H * 16 + kvDim * 16 + 16 * 1024 * 2 + 64 * 128 * 2) + 48 * H * 6;
	const routersNormsControlBf16 = routerBytes + normsAndControlBytes;

	// All 6 published attention projections per layer: wq_du, gate_attn, wr_du, wk_dv, wv_dv, wo_ud
	const attention =
		L *
		(densePrecisionBytes(attentionPrecision, qDim, H) * 2 + // wq_du + gate_attn
			densePrecisionBytes(attentionPrecision, rDim, H) + // wr_du
			densePrecisionBytes(attentionPrecision, kvDim, H) * 2 + // wk_dv + wv_dv
			densePrecisionBytes(attentionPrecision, H, qDim)); // wo_ud
	const embed = densePrecisionBytes(embedPrecision, V, H);
	const unembed = densePrecisionBytes(unembedPrecision, V, H);
	const nonExpertTotal = routersNormsControlBf16 + attention + embed + unembed;

	const layers: LayerExpertAllocation[] = [];
	let expertBytesTotal = 0;
	for (let l = 0; l < L; l++) {
		const isQ3Layer = q3Layers.has(l);
		const w13Prec: MixedExpertPrecision = isQ3Layer ? "q3" : "q25";
		const w2Prec: MixedExpertPrecision = isQ3Layer || w2AtQ3 ? "q3" : "q25";
		const layerHot = isQ3Layer ? E : hotExpertsAtQ3;

		let layerBytes: number;
		if (isQ3Layer) {
			layerBytes = expertMatrixBytes("q3", E, 2 * I, H) + expertMatrixBytes("q3", E, H, I);
		} else {
			const coldCount = E - layerHot;
			const w13Bytes =
				(layerHot > 0 ? expertMatrixBytes("q3", layerHot, 2 * I, H) : 0) +
				(coldCount > 0 ? expertMatrixBytes("q25", coldCount, 2 * I, H) : 0);
			const w2Bytes =
				w2Prec === "q3"
					? expertMatrixBytes("q3", E, H, I)
					: (layerHot > 0 ? expertMatrixBytes("q3", layerHot, H, I) : 0) +
						(coldCount > 0 ? expertMatrixBytes("q25", coldCount, H, I) : 0);
			layerBytes = w13Bytes + w2Bytes;
		}
		expertBytesTotal += layerBytes;
		layers.push({
			layerIdx: l,
			publishedFormat: l >= 20 ? "mxfp8" : "nvfp4",
			loopVisits: l >= 6 && l <= 17 ? 3 : 1,
			isGlobalAttention: globalLayers.has(l),
			w13Precision: w13Prec,
			w2Precision: w2Prec,
			hotExpertsAtQ3: layerHot,
			layerExpertBytes: layerBytes,
		});
	}

	const totalWeightBytes = nonExpertTotal + expertBytesTotal;
	const withinBudget = totalWeightBytes <= maxBudgetBytes;
	if ((opts.enforceBudget ?? true) && !withinBudget) {
		throw new RangeError(
			`Mixed quant plan "${profile}" requires ${(totalWeightBytes / 1024 ** 3).toFixed(3)} GiB, exceeding ceiling ${(maxBudgetBytes / 1024 ** 3).toFixed(3)} GiB`,
		);
	}

	const totalExpertParams = L * E * (2 * I * H + H * I);
	return {
		profile: opts.customLayerQ3Set ? "custom" : profile,
		maxBudgetBytes,
		withinBudget,
		headroomBytes: maxBudgetBytes - totalWeightBytes,
		embedPrecision,
		unembedPrecision,
		attentionPrecision,
		nonExpertBytes: {
			routersNormsControlBf16,
			attention,
			embed,
			unembed,
			total: nonExpertTotal,
		},
		expertBytesTotal,
		totalWeightBytes,
		totalWeightGiB: Number((totalWeightBytes / 1024 ** 3).toFixed(4)),
		effectiveExpertBpw: Number(((expertBytesTotal * 8) / totalExpertParams).toFixed(4)),
		perExpertBytes: {
			nvfp4: expertMatrixBytes("nvfp4", 1, 2 * I, H) + expertMatrixBytes("nvfp4", 1, H, I),
			mxfp8: expertMatrixBytes("mxfp8", 1, 2 * I, H) + expertMatrixBytes("mxfp8", 1, H, I),
			q3: expertMatrixBytes("q3", 1, 2 * I, H) + expertMatrixBytes("q3", 1, H, I),
			q25: expertMatrixBytes("q25", 1, 2 * I, H) + expertMatrixBytes("q25", 1, H, I),
			mixedQ25W13Q3W2: expertMatrixBytes("q25", 1, 2 * I, H) + expertMatrixBytes("q3", 1, H, I),
		},
		layers,
	};
}

// ------------------------------------------------------------------ 1. CPU Q25_G64 & Naive Q2 Quantizers

function classifyLm5(u: number): number {
	return (
		(u >= Q25_LM5_THRESHOLDS[0] ? 1 : 0) +
		(u >= Q25_LM5_THRESHOLDS[1] ? 1 : 0) +
		(u >= Q25_LM5_THRESHOLDS[2] ? 1 : 0) +
		(u >= Q25_LM5_THRESHOLDS[3] ? 1 : 0)
	);
}

/** Exact CPU 5-level symmetric Lloyd-Max Q25_G64 quantizer matching GPU `nvfp4ToQ25` / `mxfp8ToQ25`. */
export function quantizeQ25Cpu(
	src: Float32Array,
	experts: number,
	rowsPerExpert: number,
	cols: number,
): Q25PackedTensor {
	boundedInt("experts", experts, 1, 0xffffff);
	boundedInt("rowsPerExpert", rowsPerExpert, 1, 0xffffff);
	boundedInt("cols", cols, 128, 0xffffff);
	if (cols % 128 !== 0) throw new RangeError(`Q25_G64 requires cols (${cols}) divisible by 128`);
	const totalRows = experts * rowsPerExpert;
	if (src.length !== totalRows * cols) {
		throw new RangeError(`src.length (${src.length}) !== experts*rows*cols (${totalRows * cols})`);
	}

	const groupsPerRow = cols / 64;
	const scWordsPerRow = cols / 128;
	const packed = new Uint32Array(totalRows * groupsPerRow * Q25_WORDS_PER_GROUP);
	const scales = new Uint32Array(totalRows * scWordsPerRow);
	const quads = new Uint32Array(16);

	const quantGroup64 = (baseOff: number, dstWordOff: number): number => {
		let am = 0;
		for (let k = 0; k < 64; k++) {
			const v = src[baseOff + k]!;
			if (!Number.isFinite(v)) throw new RangeError(`Non-finite input weight at index ${baseOff + k}`);
			const av = Math.abs(v);
			if (av > am) am = av;
		}
		if (am === 0) return 0;
		let bestErr = Number.POSITIVE_INFINITY;
		let bestScBits = 0;
		let bestSc = 0;
		for (const clip of Q25_MSE_CLIPS) {
			const scBits = toF16Bits((am * clip) / Q25_LM5_MAX);
			const sc = fromF16Bits(scBits);
			if (sc <= 0) continue;
			const inv = 1 / sc;
			let err = 0;
			for (let k = 0; k < 64; k++) {
				const v = src[baseOff + k]!;
				const idx = classifyLm5(v * inv);
				const d = Q25_LM5_LEVELS[idx]! * sc - v;
				err += d * d;
			}
			if (err < bestErr) {
				bestErr = err;
				bestScBits = scBits;
				bestSc = sc;
			}
		}
		// Match the GPU's zero payload when every candidate scale underflows.
		if (bestSc === 0) return 0;
		const inv = 1 / bestSc;
		for (let q = 0; q < 16; q++) {
			const o = baseOff + q * 4;
			const d0 = classifyLm5(src[o]! * inv);
			const d1 = classifyLm5(src[o + 1]! * inv);
			const d2 = classifyLm5(src[o + 2]! * inv);
			const d3 = classifyLm5(src[o + 3]! * inv);
			quads[q] = d0 + 5 * (d1 + 5 * (d2 + 5 * d3));
		}
		const q15 = quads[15]!;
		for (let w = 0; w < 5; w++) {
			const qb = w * 3;
			const top2 = (q15 >>> (w * 2)) & 3;
			packed[dstWordOff + w] = (quads[qb]! | (quads[qb + 1]! << 10) | (quads[qb + 2]! << 20) | (top2 << 30)) >>> 0;
		}
		return bestScBits;
	};

	for (let r = 0; r < totalRows; r++) {
		const rowSrc = r * cols;
		const rowPack = r * groupsPerRow * Q25_WORDS_PER_GROUP;
		const rowSc = r * scWordsPerRow;
		for (let p128 = 0; p128 < scWordsPerRow; p128++) {
			const g0 = p128 * 2;
			const sc0 = quantGroup64(rowSrc + g0 * 64, rowPack + g0 * Q25_WORDS_PER_GROUP);
			const sc1 = quantGroup64(rowSrc + (g0 + 1) * 64, rowPack + (g0 + 1) * Q25_WORDS_PER_GROUP);
			scales[rowSc + p128] = (sc0 | (sc1 << 16)) >>> 0;
		}
	}
	return { experts, rowsPerExpert, cols, packed, scales };
}

/** Exact CPU dequantizer matching GPU `Q25_G64` kernels (using exact reciprocal multiply for 0..624). */
export function dequantizeQ25Cpu(t: Q25PackedTensor): Float32Array {
	const totalRows = t.experts * t.rowsPerExpert;
	const groupsPerRow = t.cols / 64;
	const scWordsPerRow = t.cols / 128;
	const out = new Float32Array(totalRows * t.cols);

	const decodeQuad = (code: number, sc: number, dst: Float32Array, off: number) => {
		const q0 = (code * 52429) >>> 18;
		const d0 = code - q0 * 5;
		const q1 = (q0 * 52429) >>> 18;
		const d1 = q0 - q1 * 5;
		const q2 = (q1 * 52429) >>> 18;
		const d2 = q1 - q2 * 5;
		const d3 = q2;
		dst[off] = Q25_LM5_LEVELS[d0]! * sc;
		dst[off + 1] = Q25_LM5_LEVELS[d1]! * sc;
		dst[off + 2] = Q25_LM5_LEVELS[d2]! * sc;
		dst[off + 3] = Q25_LM5_LEVELS[d3]! * sc;
	};

	for (let r = 0; r < totalRows; r++) {
		const outRow = r * t.cols;
		const packRow = r * groupsPerRow * Q25_WORDS_PER_GROUP;
		const scRow = r * scWordsPerRow;
		for (let g = 0; g < groupsPerRow; g++) {
			const scWord = t.scales[scRow + (g >>> 1)]!;
			const sc = fromF16Bits((g & 1) === 0 ? scWord & 0xffff : (scWord >>> 16) & 0xffff);
			const wBase = packRow + g * Q25_WORDS_PER_GROUP;
			const gOut = outRow + g * 64;
			let q15 = 0;
			for (let w = 0; w < 5; w++) {
				const word = t.packed[wBase + w]!;
				decodeQuad(word & 0x3ff, sc, out, gOut + (w * 3) * 4);
				decodeQuad((word >>> 10) & 0x3ff, sc, out, gOut + (w * 3 + 1) * 4);
				decodeQuad((word >>> 20) & 0x3ff, sc, out, gOut + (w * 3 + 2) * 4);
				q15 |= ((word >>> 30) & 3) << (w * 2);
			}
			decodeQuad(q15, sc, out, gOut + 60);
		}
	}
	return out;
}

/** Naive asymmetric min-max 2-bit quantizer (`Q2_G64`) used as the IQ2_XXS-style failure baseline. */
export function quantizeNaiveQ2Cpu(src: Float32Array): Float32Array {
	if (src.length % 64 !== 0) throw new RangeError("src length must be divisible by 64");
	const out = new Float32Array(src.length);
	for (let base = 0; base < src.length; base += 64) {
		let lo = Number.POSITIVE_INFINITY;
		let hi = Number.NEGATIVE_INFINITY;
		for (let k = 0; k < 64; k++) {
			const v = src[base + k]!;
			if (v < lo) lo = v;
			if (v > hi) hi = v;
		}
		const sc = (hi - lo) / 3;
		for (let k = 0; k < 64; k++) {
			const q = sc > 0 ? Math.max(0, Math.min(3, Math.round((src[base + k]! - lo) / sc))) : 0;
			out[base + k] = lo + q * sc;
		}
	}
	return out;
}

// ------------------------------------------------------------------ 2. GPU Streaming Re-Quantizers

export function q25RequantDispatch(
	srcFormat: "nvfp4" | "mxfp8",
	experts: number,
	rowsPerExpert: number,
	cols: number,
): Q25RequantDispatch {
	boundedInt("experts", experts, 1, 0xffffff);
	boundedInt("rowsPerExpert", rowsPerExpert, 1, 0xffffff);
	boundedInt("cols", cols, 128, 0xffffff);
	if (cols % 128 !== 0) {
		throw new RangeError(`${srcFormat}->q25_g64 requires cols (${cols}) divisible by 128`);
	}
	const totalRows = experts * rowsPerExpert;
	const pairs128PerRow = cols / 128;
	const totalPairs128 = totalRows * pairs128PerRow;
	const totalWgs = Math.ceil(totalPairs128 / REQUANT_WG_SIZE);
	const wgX = Math.min(totalWgs, 65535);
	const wgY = Math.ceil(totalWgs / wgX);
	if (wgY > 65535) throw new RangeError(`Q25 requant dispatch (${wgX}x${wgY}) exceeds WebGPU limits`);

	const srcScaleWordsPerRow = srcFormat === "nvfp4" ? cols / (NVFP4_GROUP * 4) : cols / (MXFP8_GROUP * 4);
	const packWordsPerRow = (cols / 64) * Q25_WORDS_PER_GROUP;
	const ab = new ArrayBuffer(32);
	new Uint32Array(ab).set([
		rowsPerExpert,
		pairs128PerRow,
		totalPairs128,
		wgX,
		srcScaleWordsPerRow,
		packWordsPerRow,
		0,
		0,
	]);
	return {
		uniform: ab,
		wgX,
		wgY,
		totalPairs128,
		packedBytes: totalRows * packWordsPerRow * 4,
		scalesBytes: totalPairs128 * 4,
	};
}

const Q25_REQUANT_COMMON_WGSL = /* wgsl */ `
struct Q25RequantDims {
	rowsPerExpert: u32,
	pairs128PerRow: u32,
	totalPairs128: u32,
	wgX: u32,
	srcScaleWordsPerRow: u32,
	packWordsPerRow: u32,
	_p0: u32,
	_p1: u32,
}

const LM5_L = array<f32, 5>(-1.724148, -0.764595, 0.0, 0.764595, 1.724148);

fn decode_f8e4m3x4_raw(w: u32) -> vec4<f32> {
	let lo = unpack2x16float(((w & 0x007f007fu) << 7u) | ((w & 0x00800080u) << 8u));
	let w8 = w >> 8u;
	let hi = unpack2x16float(((w8 & 0x007f007fu) << 7u) | ((w8 & 0x00800080u) << 8u));
	return vec4<f32>(lo.x, hi.x, lo.y, hi.y);
}

fn decode_ue8m0(b: u32) -> f32 {
	return select(bitcast<f32>(b << 23u), 5.877471754e-39, b == 0u);
}

fn fp4_pair(t: u32) -> vec2<f32> {
	return unpack2x16float(((t & 0x00070007u) << 9u) | ((t & 0x00080008u) << 12u));
}

fn classify_lm5_vec4(u: vec4<f32>) -> vec4<u32> {
	return vec4<u32>(u >= vec4<f32>(-1.2443715))
	     + vec4<u32>(u >= vec4<f32>(-0.3822975))
	     + vec4<u32>(u >= vec4<f32>(0.3822975))
	     + vec4<u32>(u >= vec4<f32>(1.2443715));
}

fn find_best_q25_scale(vals: ptr<function, array<vec4<f32>, 16>>, am: f32) -> f32 {
	if (am <= 0.0) { return 0.0; }
	let clips = array<f32, 4>(1.0, 0.88, 0.76, 0.65);
	var bestErr = 3.402823e38;
	var bestSc = 0.0;
	for (var ci = 0u; ci < 4u; ci++) {
		let sc = unpack2x16float(pack2x16float(vec2<f32>((am * clips[ci]) / 1.724148, 0.0))).x;
		if (sc <= 0.0) { continue; }
		let inv = 1.0 / sc;
		var err = 0.0;
		for (var k = 0u; k < 16u; k++) {
			let v = (*vals)[k];
			let idx = classify_lm5_vec4(v * inv);
			let q = vec4<f32>(LM5_L[idx.x], LM5_L[idx.y], LM5_L[idx.z], LM5_L[idx.w]) * sc;
			let diff = q - v;
			err += dot(diff, diff);
		}
		if (err < bestErr) {
			bestErr = err;
			bestSc = sc;
		}
	}
	return bestSc;
}

fn pack_quad5(v: vec4<f32>, inv: f32) -> u32 {
	let d = classify_lm5_vec4(v * inv);
	return d.x + 5u * (d.y + 5u * (d.z + 5u * d.w));
}
`;

export function nvfp4ToQ25WGSL(): string {
	const emitGroup = (gIdx: 0 | 1) => /* wgsl */ `
	var bestSc_${gIdx} = 0.0;
	{
		let gi = p128 * 2u + ${gIdx}u;
		let sc4 = decode_f8e4m3x4_raw(SrcS[row * d.srcScaleWordsPerRow + gi]);
		let srcWBase = (row * (d.pairs128PerRow * 2u) + gi) * 8u;
		var vals: array<vec4<f32>, 16>;
		var vAm = vec4<f32>(0.0);
${range(4)
	.map((b) => {
		const comp = ["x", "y", "z", "w"][b]!;
		return /* wgsl */ `		{
			let sc = sc4.${comp} * gscale;
			let w0 = SrcW[srcWBase + ${b * 2}u];
			let w1 = SrcW[srcWBase + ${b * 2 + 1}u];
			let p0 = fp4_pair(w0); let p1 = fp4_pair(w0 >> 4u); let p2 = fp4_pair(w0 >> 8u); let p3 = fp4_pair(w0 >> 12u);
			let a0 = vec4<f32>(p0.x, p1.x, p2.x, p3.x) * sc;
			let a1 = vec4<f32>(p0.y, p1.y, p2.y, p3.y) * sc;
			let q0 = fp4_pair(w1); let q1 = fp4_pair(w1 >> 4u); let q2 = fp4_pair(w1 >> 8u); let q3 = fp4_pair(w1 >> 12u);
			let a2 = vec4<f32>(q0.x, q1.x, q2.x, q3.x) * sc;
			let a3 = vec4<f32>(q0.y, q1.y, q2.y, q3.y) * sc;
			vals[${b * 4}u] = a0; vals[${b * 4 + 1}u] = a1; vals[${b * 4 + 2}u] = a2; vals[${b * 4 + 3}u] = a3;
			vAm = max(vAm, max(max(abs(a0), abs(a1)), max(abs(a2), abs(a3))));
		}`;
	})
	.join("\n")}
		let am = max(max(vAm.x, vAm.y), max(vAm.z, vAm.w));
		bestSc_${gIdx} = find_best_q25_scale(&vals, am);
		let inv = select(0.0, 1.0 / bestSc_${gIdx}, bestSc_${gIdx} > 0.0);
		let dstBase = row * d.packWordsPerRow + gi * 5u;
		if (bestSc_${gIdx} <= 0.0) {
			DstPack[dstBase] = 0u; DstPack[dstBase + 1u] = 0u; DstPack[dstBase + 2u] = 0u;
			DstPack[dstBase + 3u] = 0u; DstPack[dstBase + 4u] = 0u;
		} else {
			let q15 = pack_quad5(vals[15], inv);
			DstPack[dstBase]      = pack_quad5(vals[0], inv)  | (pack_quad5(vals[1], inv)  << 10u) | (pack_quad5(vals[2], inv)  << 20u) | ((q15 & 3u) << 30u);
			DstPack[dstBase + 1u] = pack_quad5(vals[3], inv)  | (pack_quad5(vals[4], inv)  << 10u) | (pack_quad5(vals[5], inv)  << 20u) | (((q15 >> 2u) & 3u) << 30u);
			DstPack[dstBase + 2u] = pack_quad5(vals[6], inv)  | (pack_quad5(vals[7], inv)  << 10u) | (pack_quad5(vals[8], inv)  << 20u) | (((q15 >> 4u) & 3u) << 30u);
			DstPack[dstBase + 3u] = pack_quad5(vals[9], inv)  | (pack_quad5(vals[10], inv) << 10u) | (pack_quad5(vals[11], inv) << 20u) | (((q15 >> 6u) & 3u) << 30u);
			DstPack[dstBase + 4u] = pack_quad5(vals[12], inv) | (pack_quad5(vals[13], inv) << 10u) | (pack_quad5(vals[14], inv) << 20u) | (((q15 >> 8u) & 3u) << 30u);
		}
	}`;

	return /* wgsl */ `${Q25_REQUANT_COMMON_WGSL}
@group(0) @binding(0) var<storage, read> SrcW: array<u32>;
@group(0) @binding(1) var<storage, read> SrcS: array<u32>;
@group(0) @binding(2) var<storage, read> ExpertScales: array<f32>;
@group(0) @binding(3) var<storage, read_write> DstPack: array<u32>;
@group(0) @binding(4) var<storage, read_write> DstSc: array<u32>;
@group(0) @binding(5) var<uniform> d: Q25RequantDims;

@compute @workgroup_size(${REQUANT_WG_SIZE}, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let pid = (wg.y * d.wgX + wg.x) * ${REQUANT_WG_SIZE}u + lid.x;
	if (pid >= d.totalPairs128) { return; }
	let row = pid / d.pairs128PerRow;
	let p128 = pid - row * d.pairs128PerRow;
	let expert = row / d.rowsPerExpert;
	let gscale = ExpertScales[expert] * 4194304.0;
${emitGroup(0)}
${emitGroup(1)}
	DstSc[pid] = pack2x16float(vec2<f32>(bestSc_0, bestSc_1));
}`;
}

export function mxfp8ToQ25WGSL(): string {
	const emitGroup = (gIdx: 0 | 1) => /* wgsl */ `
	var bestSc_${gIdx} = 0.0;
	{
		let gi = p128 * 2u + ${gIdx}u;
		var vals: array<vec4<f32>, 16>;
		var vAm = vec4<f32>(0.0);
${range(2)
	.map(
		(b) => /* wgsl */ `		{
			let sByte = (sWord >> ${(gIdx * 2 + b) * 8}u) & 0xffu;
			let sc = decode_ue8m0(sByte) * 256.0;
			let wOff = (row * (d.pairs128PerRow * 2u) + gi) * 16u + ${b * 8}u;
${range(8)
	.map(
		(k) => /* wgsl */ `			{
				let v = decode_f8e4m3x4_raw(SrcW[wOff + ${k}u]) * sc;
				vals[${b * 8 + k}u] = v;
				vAm = max(vAm, abs(v));
			}`,
	)
	.join("\n")}
		}`,
	)
	.join("\n")}
		let am = max(max(vAm.x, vAm.y), max(vAm.z, vAm.w));
		bestSc_${gIdx} = find_best_q25_scale(&vals, am);
		let inv = select(0.0, 1.0 / bestSc_${gIdx}, bestSc_${gIdx} > 0.0);
		let dstBase = row * d.packWordsPerRow + gi * 5u;
		if (bestSc_${gIdx} <= 0.0) {
			DstPack[dstBase] = 0u; DstPack[dstBase + 1u] = 0u; DstPack[dstBase + 2u] = 0u;
			DstPack[dstBase + 3u] = 0u; DstPack[dstBase + 4u] = 0u;
		} else {
			let q15 = pack_quad5(vals[15], inv);
			DstPack[dstBase]      = pack_quad5(vals[0], inv)  | (pack_quad5(vals[1], inv)  << 10u) | (pack_quad5(vals[2], inv)  << 20u) | ((q15 & 3u) << 30u);
			DstPack[dstBase + 1u] = pack_quad5(vals[3], inv)  | (pack_quad5(vals[4], inv)  << 10u) | (pack_quad5(vals[5], inv)  << 20u) | (((q15 >> 2u) & 3u) << 30u);
			DstPack[dstBase + 2u] = pack_quad5(vals[6], inv)  | (pack_quad5(vals[7], inv)  << 10u) | (pack_quad5(vals[8], inv)  << 20u) | (((q15 >> 4u) & 3u) << 30u);
			DstPack[dstBase + 3u] = pack_quad5(vals[9], inv)  | (pack_quad5(vals[10], inv) << 10u) | (pack_quad5(vals[11], inv) << 20u) | (((q15 >> 6u) & 3u) << 30u);
			DstPack[dstBase + 4u] = pack_quad5(vals[12], inv) | (pack_quad5(vals[13], inv) << 10u) | (pack_quad5(vals[14], inv) << 20u) | (((q15 >> 8u) & 3u) << 30u);
		}
	}`;

	return /* wgsl */ `${Q25_REQUANT_COMMON_WGSL}
@group(0) @binding(0) var<storage, read> SrcW: array<u32>;
@group(0) @binding(1) var<storage, read> SrcS: array<u32>;
@group(0) @binding(2) var<storage, read_write> DstPack: array<u32>;
@group(0) @binding(3) var<storage, read_write> DstSc: array<u32>;
@group(0) @binding(4) var<uniform> d: Q25RequantDims;

@compute @workgroup_size(${REQUANT_WG_SIZE}, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let pid = (wg.y * d.wgX + wg.x) * ${REQUANT_WG_SIZE}u + lid.x;
	if (pid >= d.totalPairs128) { return; }
	let row = pid / d.pairs128PerRow;
	let p128 = pid - row * d.pairs128PerRow;
	let sWord = SrcS[row * d.srcScaleWordsPerRow + p128];
${emitGroup(0)}
${emitGroup(1)}
	DstSc[pid] = pack2x16float(vec2<f32>(bestSc_0, bestSc_1));
}`;
}

// ------------------------------------------------------------------ 3. Q25_G64 K-Step MoE Kernels

export function q25KStepDims(rows: number, cols: number, topK: number, numTiles: number): ArrayBuffer {
	boundedInt("rows", rows, 1, 0xffffff);
	boundedInt("cols", cols, 128, 0xffffff);
	if (cols % 128 !== 0) throw new RangeError(`Q25_G64 K-step requires cols (${cols}) divisible by 128`);
	const ab = new ArrayBuffer(32);
	new Uint32Array(ab).set([rows, cols / 64, cols / 128, topK, cols / 4, numTiles, 0, 0]);
	return ab;
}

const COMMON_Q25_KSTEP_WGSL = /* wgsl */ `
struct Q25KStepDims {
	rows: u32,
	groupsPerRow: u32,
	scWordsPerRow: u32,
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

fn decode_quad5(code: u32) -> vec4<f32> {
	let q0 = (code * 52429u) >> 18u;
	let d0 = code - q0 * 5u;
	let q1 = (q0 * 52429u) >> 18u;
	let d1 = q0 - q1 * 5u;
	let q2 = (q1 * 52429u) >> 18u;
	let d2 = q1 - q2 * 5u;
	// Exact polynomial for all 5 LM5 centroids t in {-2,-1,0,1,2}:
	//   t*(0.732102 + 0.032493*t*t) == {-1.724148, -0.764595, 0.0, 0.764595, 1.724148}
	// Eliminates stack-spilled const LUT indexing on Apple Metal-3!
	let t = vec4<f32>(f32(d0), f32(d1), f32(d2), f32(q2)) - vec4<f32>(2.0);
	return t * (vec4<f32>(0.732102) + vec4<f32>(0.032493) * (t * t));
}

fn dot_word3(word: u32, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>) -> f32 {
	return dot(decode_quad5(word & 0x3ffu), x0)
	     + dot(decode_quad5((word >> 10u) & 0x3ffu), x1)
	     + dot(decode_quad5((word >> 20u) & 0x3ffu), x2);
}

fn sigmoid_safe(x: f32) -> f32 {
	let s = 1.0 / (1.0 + exp(-abs(x)));
	return select(1.0 - s, s, x >= 0.0);
}

fn tile_pair(tile: KStepExpertTile, m: u32) -> u32 {
	if (m < 4u) { return tile.p0[m]; }
	return tile.p1[m - 4u];
}
`;

const Q25_SUBGROUP_DIRECTIVES = "enable subgroups;\nrequires subgroup_id;\ndiagnostic(off, subgroup_uniformity);\n";
const Q25_SUBGROUP_PARAMETERS =
	", @builtin(subgroup_invocation_id) sgLane: u32, @builtin(subgroup_id) sgId: u32, @builtin(subgroup_size) sgSize: u32, @builtin(num_subgroups) sgCount: u32";

const softcapExpr = (x: string, c: number) =>
	c > 0 ? `(${c.toFixed(6)} * tanh(clamp(${x} / ${c.toFixed(6)}, -20.0, 20.0)))` : x;

function emitReduce8(accExpr: string, outVar: string, useSubgroups: boolean): string {
	if (useSubgroups) {
		return /* wgsl */ `		var ${outVar} = ${accExpr};
		${outVar} += subgroupShuffleXor(${outVar}, 4u);
		${outVar} += subgroupShuffleXor(${outVar}, 2u);
		${outVar} += subgroupShuffleXor(${outVar}, 1u);`;
	}
	return /* wgsl */ `		shRed[redBase + kLane] = ${accExpr};
		workgroupBarrier();
		if (kLane < 4u) { shRed[redBase + kLane] += shRed[redBase + kLane + 4u]; }
		workgroupBarrier();
		if (kLane < 2u) { shRed[redBase + kLane] += shRed[redBase + kLane + 2u]; }
		workgroupBarrier();
		let ${outVar} = shRed[redBase] + shRed[redBase + 1u];
		workgroupBarrier();`;
}

function assertValidQ25DecodeMode(mode: string): asserts mode is Q25KStepDecodeMode {
	if (mode !== "lut_f32" && mode !== "lut_f16" && mode !== "lut_p16" && mode !== "poly") {
		throw new RangeError(
			`Unknown Q25 K-step decodeMode "${mode}" (expected "lut_f32", "lut_f16", "lut_p16", or "poly")`,
		);
	}
}

function isQ25LutMode(mode: Q25KStepDecodeMode): boolean {
	return mode === "lut_f32" || mode === "lut_f16" || mode === "lut_p16";
}

function q25F16Header(mode: Q25KStepDecodeMode): string {
	return mode === "lut_f16" ? "enable f16;\n" : "";
}

const Q25_LUT_F32_DECL_WGSL = /* wgsl */ `
var<workgroup> lm5QuadF32: array<vec4<f32>, 625>;

fn lut_quad5(code: u32) -> vec4<f32> {
	return lm5QuadF32[min(code, 624u)];
}

fn dot_word3_lut(word: u32, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>) -> f32 {
	return dot(lut_quad5(word & 0x3ffu), x0)
	     + dot(lut_quad5((word >> 10u) & 0x3ffu), x1)
	     + dot(lut_quad5((word >> 20u) & 0x3ffu), x2);
}
`;

const Q25_LUT_F16_DECL_WGSL = /* wgsl */ `
var<workgroup> lm5QuadF16: array<vec4<f16>, 625>;

fn lut_quad5(code: u32) -> vec4<f32> {
	return vec4<f32>(lm5QuadF16[min(code, 624u)]);
}

fn dot_word3_lut(word: u32, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>) -> f32 {
	return dot(lut_quad5(word & 0x3ffu), x0)
	     + dot(lut_quad5((word >> 10u) & 0x3ffu), x1)
	     + dot(lut_quad5((word >> 20u) & 0x3ffu), x2);
}
`;

const Q25_LUT_P16_DECL_WGSL = /* wgsl */ `
var<workgroup> lm5QuadP16: array<vec2<u32>, 625>;

fn lut_quad5(code: u32) -> vec4<f32> {
	let p = lm5QuadP16[min(code, 624u)];
	return vec4<f32>(unpack2x16float(p.x), unpack2x16float(p.y));
}

fn dot_word3_lut(word: u32, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>) -> f32 {
	return dot(lut_quad5(word & 0x3ffu), x0)
	     + dot(lut_quad5((word >> 10u) & 0x3ffu), x1)
	     + dot(lut_quad5((word >> 20u) & 0x3ffu), x2);
}
`;

function q25LutDeclWGSL(mode: Q25KStepDecodeMode): string {
	if (mode === "lut_f32") return Q25_LUT_F32_DECL_WGSL;
	if (mode === "lut_f16") return Q25_LUT_F16_DECL_WGSL;
	if (mode === "lut_p16") return Q25_LUT_P16_DECL_WGSL;
	return "";
}

function q25LutInitWGSL(mode: Q25KStepDecodeMode, lanes: number, wgSize: number): string {
	if (!isQ25LutMode(mode)) return "";
	const body =
		mode === "lut_f32"
			? `\t\tlm5QuadF32[idx] = decode_quad5(idx);`
			: mode === "lut_f16"
				? `\t\tlm5QuadF16[idx] = vec4<f16>(decode_quad5(idx));`
				: `\t\tlet v = decode_quad5(idx);\n\t\tlm5QuadP16[idx] = vec2<u32>(pack2x16float(v.xy), pack2x16float(v.zw));`;
	return `\tlet tid = lid.y * ${lanes}u + lid.x;\n\tfor (var idx = tid; idx < 625u; idx += ${wgSize}u) {\n${body}\n\t}\n\tworkgroupBarrier();`;
}

function emitQ25Branch(
	cnt: number,
	isGateUp: boolean,
	useSubgroups: boolean,
	gCap: number,
	uCap: number,
	decodeMode: Q25KStepDecodeMode,
	compact19: Q25CompactMode = false,
): string {
	const useLut = isQ25LutMode(decodeMode);
	const quadFn = useLut ? "lut_quad5" : "decode_quad5";
	const pExpr = (m: number) => (m < 4 ? `tile.p0[${m}]` : `tile.p1[${m - 4}]`);
	const header = range(cnt)
		.map((m) => {
			const xBase = isGateUp
				? `(p_${m} >> 8u) * d.xRowVec4`
				: `((p_${m} >> 8u) * d.topK + (p_${m} & 0xffu)) * d.xRowVec4`;
			return `		let p_${m} = ${pExpr(m)}; let xBase_${m} = ${xBase}; var a0_${m} = 0.0; var a1_${m} = 0.0;`;
		})
		.join("\n");

	let loopBody: string;
	if (compact19 && cnt === 1) {
		loopBody = /* wgsl */ `		for (var g = kLane; g < d.groupsPerRow; g += ${KSTEP_LANES}u) {
			let fg0 = row0 * d.groupsPerRow + g;
			let fg1 = row1 * d.groupsPerRow + g;
			let pBase0 = fg0 * 5u;
			let pBase1 = fg1 * 5u;
			let xb = xBase_0 + g * 16u;
			let w0_0 = Packed[pBase0]; let w0_1 = Packed[pBase0 + 1u]; let w0_2 = Packed[pBase0 + 2u]; let w0_3 = Packed[pBase0 + 3u]; let w0_4 = Packed[pBase0 + 4u];
			let w1_0 = Packed[pBase1]; let w1_1 = Packed[pBase1 + 1u]; let w1_2 = Packed[pBase1 + 2u]; let w1_3 = Packed[pBase1 + 3u]; let w1_4 = Packed[pBase1 + 4u];
			let p0_0 = (w0_0 & 0xffffu) | ((w0_4 & 7u) << 16u); let p0_1 = (w0_0 >> 16u) | (((w0_4 >> 3u) & 7u) << 16u);
			let p0_2 = (w0_1 & 0xffffu) | (((w0_4 >> 6u) & 7u) << 16u); let p0_3 = (w0_1 >> 16u) | (((w0_4 >> 9u) & 7u) << 16u);
			let p0_4 = (w0_2 & 0xffffu) | (((w0_4 >> 12u) & 7u) << 16u); let p0_5 = (w0_2 >> 16u) | (((w0_4 >> 15u) & 7u) << 16u);
			let p0_6 = (w0_3 & 0xffffu) | (((w0_4 >> 18u) & 7u) << 16u); let p0_7 = (w0_3 >> 16u) | (((w0_4 >> 21u) & 7u) << 16u);
			let c0_1 = (p0_0 * 99u) >> 16u; let c0_0 = p0_0 - c0_1 * 662u; let c0_3 = (p0_1 * 99u) >> 16u; let c0_2 = p0_1 - c0_3 * 662u;
			let c0_5 = (p0_2 * 99u) >> 16u; let c0_4 = p0_2 - c0_5 * 662u; let c0_7 = (p0_3 * 99u) >> 16u; let c0_6 = p0_3 - c0_7 * 662u;
			let c0_9 = (p0_4 * 99u) >> 16u; let c0_8 = p0_4 - c0_9 * 662u; let c0_11 = (p0_5 * 99u) >> 16u; let c0_10 = p0_5 - c0_11 * 662u;
			let c0_13 = (p0_6 * 99u) >> 16u; let c0_12 = p0_6 - c0_13 * 662u; let c0_15 = (p0_7 * 99u) >> 16u; let c0_14 = p0_7 - c0_15 * 662u;
			let p1_0 = (w1_0 & 0xffffu) | ((w1_4 & 7u) << 16u); let p1_1 = (w1_0 >> 16u) | (((w1_4 >> 3u) & 7u) << 16u);
			let p1_2 = (w1_1 & 0xffffu) | (((w1_4 >> 6u) & 7u) << 16u); let p1_3 = (w1_1 >> 16u) | (((w1_4 >> 9u) & 7u) << 16u);
			let p1_4 = (w1_2 & 0xffffu) | (((w1_4 >> 12u) & 7u) << 16u); let p1_5 = (w1_2 >> 16u) | (((w1_4 >> 15u) & 7u) << 16u);
			let p1_6 = (w1_3 & 0xffffu) | (((w1_4 >> 18u) & 7u) << 16u); let p1_7 = (w1_3 >> 16u) | (((w1_4 >> 21u) & 7u) << 16u);
			let c1_1 = (p1_0 * 99u) >> 16u; let c1_0 = p1_0 - c1_1 * 662u; let c1_3 = (p1_1 * 99u) >> 16u; let c1_2 = p1_1 - c1_3 * 662u;
			let c1_5 = (p1_2 * 99u) >> 16u; let c1_4 = p1_2 - c1_5 * 662u; let c1_7 = (p1_3 * 99u) >> 16u; let c1_6 = p1_3 - c1_7 * 662u;
			let c1_9 = (p1_4 * 99u) >> 16u; let c1_8 = p1_4 - c1_9 * 662u; let c1_11 = (p1_5 * 99u) >> 16u; let c1_10 = p1_5 - c1_11 * 662u;
			let c1_13 = (p1_6 * 99u) >> 16u; let c1_12 = p1_6 - c1_13 * 662u; let c1_15 = (p1_7 * 99u) >> 16u; let c1_14 = p1_7 - c1_15 * 662u;
			var s0 = 0.0; var s1 = 0.0;
			{ let xa = X[xb]; let xb1 = X[xb + 1u]; let xc = X[xb + 2u]; s0 += dot(${quadFn}(c0_0), xa) + dot(${quadFn}(c0_1), xb1) + dot(${quadFn}(c0_2), xc); s1 += dot(${quadFn}(c1_0), xa) + dot(${quadFn}(c1_1), xb1) + dot(${quadFn}(c1_2), xc); }
			{ let xa = X[xb + 3u]; let xb1 = X[xb + 4u]; let xc = X[xb + 5u]; s0 += dot(${quadFn}(c0_3), xa) + dot(${quadFn}(c0_4), xb1) + dot(${quadFn}(c0_5), xc); s1 += dot(${quadFn}(c1_3), xa) + dot(${quadFn}(c1_4), xb1) + dot(${quadFn}(c1_5), xc); }
			{ let xa = X[xb + 6u]; let xb1 = X[xb + 7u]; let xc = X[xb + 8u]; s0 += dot(${quadFn}(c0_6), xa) + dot(${quadFn}(c0_7), xb1) + dot(${quadFn}(c0_8), xc); s1 += dot(${quadFn}(c1_6), xa) + dot(${quadFn}(c1_7), xb1) + dot(${quadFn}(c1_8), xc); }
			{ let xa = X[xb + 9u]; let xb1 = X[xb + 10u]; let xc = X[xb + 11u]; s0 += dot(${quadFn}(c0_9), xa) + dot(${quadFn}(c0_10), xb1) + dot(${quadFn}(c0_11), xc); s1 += dot(${quadFn}(c1_9), xa) + dot(${quadFn}(c1_10), xb1) + dot(${quadFn}(c1_11), xc); }
			{ let xa = X[xb + 12u]; let xb1 = X[xb + 13u]; let xc = X[xb + 14u]; s0 += dot(${quadFn}(c0_12), xa) + dot(${quadFn}(c0_13), xb1) + dot(${quadFn}(c0_14), xc); s1 += dot(${quadFn}(c1_12), xa) + dot(${quadFn}(c1_13), xb1) + dot(${quadFn}(c1_14), xc); }
			let x15 = X[xb + 15u];
			s0 += dot(${quadFn}(c0_15), x15);
			s1 += dot(${quadFn}(c1_15), x15);
${compact19 === "compact20" ? `			let pIdx0 = w0_4 >> 24u; let pIdx1 = w1_4 >> 24u;
			let pp0 = unpack2x16float(Sc[tile.expert * 128u + (pIdx0 >> 1u)]);
			let pp1 = unpack2x16float(Sc[tile.expert * 128u + (pIdx1 >> 1u)]);
			let sc0 = select(pp0.x, pp0.y, (pIdx0 & 1u) != 0u);
			let sc1 = select(pp1.x, pp1.y, (pIdx1 & 1u) != 0u);` : `			let sc0Hi = (Sc[fg0 >> 2u] >> ((fg0 & 3u) * 8u)) & 0xffu;
			let sc1Hi = (Sc[fg1 >> 2u] >> ((fg1 & 3u) * 8u)) & 0xffu;
			let sc0 = unpack2x16float((w0_4 >> 24u) | (sc0Hi << 8u)).x;
			let sc1 = unpack2x16float((w1_4 >> 24u) | (sc1Hi << 8u)).x;`}
			a0_0 += sc0 * s0;
			a1_0 += sc1 * s1;
		}`;
	} else if (compact19) {
		const emitQuadStep = (c0Expr: string, c1Expr: string, xOff: number) => {
			const dots = range(cnt)
				.map(
					(m) => /* wgsl */ `					{
						let xv = X[xBase_${m} + g16 + ${xOff}u];
						g0_${m} += dot(u0, xv);
						g1_${m} += dot(u1, xv);
					}`,
				)
				.join("\n");
			return /* wgsl */ `				{
					let u0 = ${quadFn}(${c0Expr});
					let u1 = ${quadFn}(${c1Expr});
${dots}
				}`;
		};
		const words = range(4)
			.map((w) => {
				const shLo = w * 6;
				const shHi = w * 6 + 3;
				const hiTail =
					w < 3
						? `${emitQuadStep("a0_h", "a1_h", w * 4 + 2)}\n${emitQuadStep("b0_h", "b1_h", w * 4 + 3)}`
						: `${emitQuadStep("a0_h", "a1_h", 14)}\n\t\t\t\tq15_0 = b0_h;\n\t\t\t\tq15_1 = b1_h;`;
				return /* wgsl */ `			{
				let w0 = Packed[pBase0 + ${w}u];
				let w1 = Packed[pBase1 + ${w}u];
				let p0_l = (w0 & 0xffffu) | (((w4_0 >> ${shLo}u) & 7u) << 16u);
				let p1_l = (w1 & 0xffffu) | (((w4_1 >> ${shLo}u) & 7u) << 16u);
				let b0_l = (p0_l * 99u) >> 16u; let a0_l = p0_l - b0_l * 662u;
				let b1_l = (p1_l * 99u) >> 16u; let a1_l = p1_l - b1_l * 662u;
${emitQuadStep("a0_l", "a1_l", w * 4)}
${emitQuadStep("b0_l", "b1_l", w * 4 + 1)}
				let p0_h = (w0 >> 16u) | (((w4_0 >> ${shHi}u) & 7u) << 16u);
				let p1_h = (w1 >> 16u) | (((w4_1 >> ${shHi}u) & 7u) << 16u);
				let b0_h = (p0_h * 99u) >> 16u; let a0_h = p0_h - b0_h * 662u;
				let b1_h = (p1_h * 99u) >> 16u; let a1_h = p1_h - b1_h * 662u;
${hiTail}
			}`;
			})
			.join("\n");
		const initGrp = range(cnt)
			.map((m) => `			var g0_${m} = 0.0; var g1_${m} = 0.0;`)
			.join("\n");
		const tailDots = range(cnt)
			.map(
				(m) => /* wgsl */ `			{
				let x15 = X[xBase_${m} + g16 + 15u];
				a0_${m} += sc0 * (g0_${m} + dot(u0_15, x15));
				a1_${m} += sc1 * (g1_${m} + dot(u1_15, x15));
			}`,
			)
			.join("\n");
		loopBody = /* wgsl */ `		for (var g = kLane; g < d.groupsPerRow; g += ${KSTEP_LANES}u) {
			let fg0 = row0 * d.groupsPerRow + g;
			let fg1 = row1 * d.groupsPerRow + g;
			let pBase0 = fg0 * 5u;
			let pBase1 = fg1 * 5u;
			let w4_0 = Packed[pBase0 + 4u];
			let w4_1 = Packed[pBase1 + 4u];
			let g16 = g * 16u;
			var q15_0 = 0u;
			var q15_1 = 0u;
${initGrp}
${words}
			let u0_15 = ${quadFn}(q15_0);
			let u1_15 = ${quadFn}(q15_1);
${compact19 === "compact20" ? `			let pIdx0 = w4_0 >> 24u; let pIdx1 = w4_1 >> 24u;
			let pp0 = unpack2x16float(Sc[tile.expert * 128u + (pIdx0 >> 1u)]);
			let pp1 = unpack2x16float(Sc[tile.expert * 128u + (pIdx1 >> 1u)]);
			let sc0 = select(pp0.x, pp0.y, (pIdx0 & 1u) != 0u);
			let sc1 = select(pp1.x, pp1.y, (pIdx1 & 1u) != 0u);` : `			let sc0Hi = (Sc[fg0 >> 2u] >> ((fg0 & 3u) * 8u)) & 0xffu;
			let sc1Hi = (Sc[fg1 >> 2u] >> ((fg1 & 3u) * 8u)) & 0xffu;
			let sc0 = unpack2x16float((w4_0 >> 24u) | (sc0Hi << 8u)).x;
			let sc1 = unpack2x16float((w4_1 >> 24u) | (sc1Hi << 8u)).x;`}
${tailDots}
		}`;
	} else if (cnt === 1 && useLut) {
		const words = range(5)
			.map(
				(w) => /* wgsl */ `			{
				let w0 = Packed[pBase0 + ${w}u];
				let w1 = Packed[pBase1 + ${w}u];
				q15_0 |= (w0 >> 30u) << ${w * 2}u;
				q15_1 |= (w1 >> 30u) << ${w * 2}u;
				let xa = X[xb + ${w * 3}u]; let xb1 = X[xb + ${w * 3 + 1}u]; let xc = X[xb + ${w * 3 + 2}u];
				s0 += dot_word3_lut(w0, xa, xb1, xc);
				s1 += dot_word3_lut(w1, xa, xb1, xc);
			}`,
			)
			.join("\n");
		loopBody = /* wgsl */ `		for (var g = kLane; g < d.groupsPerRow; g += ${KSTEP_LANES}u) {
			let pBase0 = (row0 * d.groupsPerRow + g) * 5u;
			let pBase1 = (row1 * d.groupsPerRow + g) * 5u;
			let xb = xBase_0 + g * 16u;
			var s0 = 0.0;
			var s1 = 0.0;
			var q15_0 = 0u;
			var q15_1 = 0u;
${words}
			let x15 = X[xb + 15u];
			s0 += dot(lut_quad5(q15_0), x15);
			s1 += dot(lut_quad5(q15_1), x15);
			let scW = g >> 1u;
			let hiHalf = (g & 1u) != 0u;
			let sc0p = unpack2x16float(Sc[row0 * d.scWordsPerRow + scW]);
			let sc1p = unpack2x16float(Sc[row1 * d.scWordsPerRow + scW]);
			a0_0 += select(sc0p.x, sc0p.y, hiHalf) * s0;
			a1_0 += select(sc1p.x, sc1p.y, hiHalf) * s1;
		}`;
	} else if (cnt === 1) {
		// K=1 polynomial control path: stream X once per 64-weight group against BOTH rows
		const words = range(5)
			.map(
				(w) => /* wgsl */ `			let w0_${w} = Packed[pBase0 + ${w}u];
			let w1_${w} = Packed[pBase1 + ${w}u];
			{
				let xa = X[xb + ${w * 3}u]; let xb1 = X[xb + ${w * 3 + 1}u]; let xc = X[xb + ${w * 3 + 2}u];
				s0 += dot_word3(w0_${w}, xa, xb1, xc);
				s1 += dot_word3(w1_${w}, xa, xb1, xc);
			}`,
			)
			.join("\n");
		loopBody = /* wgsl */ `		for (var g = kLane; g < d.groupsPerRow; g += ${KSTEP_LANES}u) {
			let pBase0 = (row0 * d.groupsPerRow + g) * 5u;
			let pBase1 = (row1 * d.groupsPerRow + g) * 5u;
			let xb = xBase_0 + g * 16u;
			var s0 = 0.0;
			var s1 = 0.0;
${words}
			let q15_0 = (w0_0 >> 30u) | ((w0_1 >> 30u) << 2u) | ((w0_2 >> 30u) << 4u) | ((w0_3 >> 30u) << 6u) | ((w0_4 >> 30u) << 8u);
			let q15_1 = (w1_0 >> 30u) | ((w1_1 >> 30u) << 2u) | ((w1_2 >> 30u) << 4u) | ((w1_3 >> 30u) << 6u) | ((w1_4 >> 30u) << 8u);
			let x15 = X[xb + 15u];
			s0 += dot(decode_quad5(q15_0), x15);
			s1 += dot(decode_quad5(q15_1), x15);
			let scW = g >> 1u;
			let hiHalf = (g & 1u) != 0u;
			let sc0p = unpack2x16float(Sc[row0 * d.scWordsPerRow + scW]);
			let sc1p = unpack2x16float(Sc[row1 * d.scWordsPerRow + scW]);
			a0_0 += select(sc0p.x, sc0p.y, hiHalf) * s0;
			a1_0 += select(sc1p.x, sc1p.y, hiHalf) * s1;
		}`;
	} else if (useLut) {
		// Register-trimmed K=2..8 LUT path: incremental q15 (-8 u32 regs) + single quad-pair live (-16 f32 regs)
		const words = range(5)
			.map((w) => {
				const subQuads = [
					{ shift: 0, xOff: w * 3 },
					{ shift: 10, xOff: w * 3 + 1 },
					{ shift: 20, xOff: w * 3 + 2 },
				]
					.map(({ shift, xOff }) => {
						const c0 = shift === 0 ? "w0 & 0x3ffu" : `(w0 >> ${shift}u) & 0x3ffu`;
						const c1 = shift === 0 ? "w1 & 0x3ffu" : `(w1 >> ${shift}u) & 0x3ffu`;
						const dots = range(cnt)
							.map(
								(m) => /* wgsl */ `					{
						let xv = X[xBase_${m} + g16 + ${xOff}u];
						g0_${m} += dot(u0, xv);
						g1_${m} += dot(u1, xv);
					}`,
							)
							.join("\n");
						return /* wgsl */ `				{
					let u0 = lut_quad5(${c0});
					let u1 = lut_quad5(${c1});
${dots}
				}`;
					})
					.join("\n");
				return /* wgsl */ `			{
				let w0 = Packed[pBase0 + ${w}u];
				let w1 = Packed[pBase1 + ${w}u];
				q15_0 |= (w0 >> 30u) << ${w * 2}u;
				q15_1 |= (w1 >> 30u) << ${w * 2}u;
${subQuads}
			}`;
			})
			.join("\n");
		const initGrp = range(cnt)
			.map((m) => `			var g0_${m} = 0.0; var g1_${m} = 0.0;`)
			.join("\n");
		const tailDots = range(cnt)
			.map(
				(m) => /* wgsl */ `			{
				let x15 = X[xBase_${m} + g16 + 15u];
				a0_${m} += sc0 * (g0_${m} + dot(u0_15, x15));
				a1_${m} += sc1 * (g1_${m} + dot(u1_15, x15));
			}`,
			)
			.join("\n");

		loopBody = /* wgsl */ `		for (var g = kLane; g < d.groupsPerRow; g += ${KSTEP_LANES}u) {
			let pBase0 = (row0 * d.groupsPerRow + g) * 5u;
			let pBase1 = (row1 * d.groupsPerRow + g) * 5u;
			let g16 = g * 16u;
			var q15_0 = 0u;
			var q15_1 = 0u;
${initGrp}
${words}
			let u0_15 = lut_quad5(q15_0);
			let u1_15 = lut_quad5(q15_1);
			let scW = g >> 1u;
			let hiHalf = (g & 1u) != 0u;
			let sc0p = unpack2x16float(Sc[row0 * d.scWordsPerRow + scW]);
			let sc1p = unpack2x16float(Sc[row1 * d.scWordsPerRow + scW]);
			let sc0 = select(sc0p.x, sc0p.y, hiHalf);
			let sc1 = select(sc1p.x, sc1p.y, hiHalf);
${tailDots}
		}`;
	} else {
		// Batched K=2..8 polynomial control path: decode each 12-weight word ONCE and reuse across all cnt tokens!
		const words = range(5)
			.map((w) => {
				const dots = range(cnt)
					.map(
						(m) => /* wgsl */ `				{
					let xm = xBase_${m} + g * 16u + ${w * 3}u;
					let xa = X[xm]; let xb1 = X[xm + 1u]; let xc = X[xm + 2u];
					g0_${m} += dot(u0a, xa) + dot(u0b, xb1) + dot(u0c, xc);
					g1_${m} += dot(u1a, xa) + dot(u1b, xb1) + dot(u1c, xc);
				}`,
					)
					.join("\n");
				return /* wgsl */ `			let w0_${w} = Packed[pBase0 + ${w}u];
			let w1_${w} = Packed[pBase1 + ${w}u];
			{
				let u0a = decode_quad5(w0_${w} & 0x3ffu); let u0b = decode_quad5((w0_${w} >> 10u) & 0x3ffu); let u0c = decode_quad5((w0_${w} >> 20u) & 0x3ffu);
				let u1a = decode_quad5(w1_${w} & 0x3ffu); let u1b = decode_quad5((w1_${w} >> 10u) & 0x3ffu); let u1c = decode_quad5((w1_${w} >> 20u) & 0x3ffu);
${dots}
			}`;
			})
			.join("\n");
		const initGrp = range(cnt)
			.map((m) => `			var g0_${m} = 0.0; var g1_${m} = 0.0;`)
			.join("\n");
		const tailDots = range(cnt)
			.map(
				(m) => /* wgsl */ `			{
				let x15 = X[xBase_${m} + g * 16u + 15u];
				a0_${m} += sc0 * (g0_${m} + dot(u0_15, x15));
				a1_${m} += sc1 * (g1_${m} + dot(u1_15, x15));
			}`,
			)
			.join("\n");

		loopBody = /* wgsl */ `		for (var g = kLane; g < d.groupsPerRow; g += ${KSTEP_LANES}u) {
			let pBase0 = (row0 * d.groupsPerRow + g) * 5u;
			let pBase1 = (row1 * d.groupsPerRow + g) * 5u;
${initGrp}
${words}
			let q15_0 = (w0_0 >> 30u) | ((w0_1 >> 30u) << 2u) | ((w0_2 >> 30u) << 4u) | ((w0_3 >> 30u) << 6u) | ((w0_4 >> 30u) << 8u);
			let q15_1 = (w1_0 >> 30u) | ((w1_1 >> 30u) << 2u) | ((w1_2 >> 30u) << 4u) | ((w1_3 >> 30u) << 6u) | ((w1_4 >> 30u) << 8u);
			let u0_15 = decode_quad5(q15_0);
			let u1_15 = decode_quad5(q15_1);
			let scW = g >> 1u;
			let hiHalf = (g & 1u) != 0u;
			let sc0p = unpack2x16float(Sc[row0 * d.scWordsPerRow + scW]);
			let sc1p = unpack2x16float(Sc[row1 * d.scWordsPerRow + scW]);
			let sc0 = select(sc0p.x, sc0p.y, hiHalf);
			let sc1 = select(sc1p.x, sc1p.y, hiHalf);
${tailDots}
		}`;
	}

	const stores = range(cnt)
		.map((m) => {
			const r0 = emitReduce8(`a0_${m}`, `s0_${m}`, useSubgroups);
			const r1 = emitReduce8(`a1_${m}`, `s1_${m}`, useSubgroups);
			if (isGateUp) {
				const gc = softcapExpr(`s0_${m}`, gCap);
				const uc = softcapExpr(`s1_${m}`, uCap);
				return /* wgsl */ `${r0}
${r1}
		if (kLane == 0u && valid) {
			let slot = (p_${m} >> 8u) * d.topK + (p_${m} & 0xffu);
			Mid[slot * d.rows + col] = ${gc} * sigmoid_safe(s0_${m}) * ${uc};
		}`;
			}
			return /* wgsl */ `${r0}
${r1}
		if (kLane == 0u) {
			let slot = (p_${m} >> 8u) * d.topK + (p_${m} & 0xffu);
			let rw = RouteW[slot];
			if (r0Idx < d.rows) { Pair[slot * d.rows + r0Idx] = s0_${m} * rw; }
			if (r1Idx < d.rows) { Pair[slot * d.rows + r1Idx] = s1_${m} * rw; }
		}`;
		})
		.join("\n");

	return /* wgsl */ `${header}
${loopBody}
${stores}`;
}

function emitQ25Ladder(
	isGateUp: boolean,
	useSubgroups: boolean,
	gCap: number,
	uCap: number,
	decodeMode: Q25KStepDecodeMode,
	compact19: Q25CompactMode = false,
): string {
	return range(8)
		.map((idx) => {
			const cnt = idx + 1;
			const kw = idx === 0 ? "if" : idx === 7 ? "else" : "else if";
			const cond = idx === 7 ? "" : ` (cnt == ${cnt}u)`;
			return `\t${kw}${cond} {\n${emitQ25Branch(cnt, isGateUp, useSubgroups, gCap, uCap, decodeMode, compact19)}\n\t}`;
		})
		.join("\n");
}

function emitQ25KStepWgFallback(
	isGateUp: boolean,
	isDirect: boolean,
	gCap: number,
	uCap: number,
	decodeMode: Q25KStepDecodeMode,
	compact19: Q25CompactMode = false,
): string {
	const wgSize = isDirect ? Q25_KSTEP_DIRECT_WG_SIZE : KSTEP_LANES * KSTEP_ROW_GROUPS;
	const bn = isGateUp
		? isDirect
			? Q25_KSTEP_DIRECT_BN_GATEUP
			: KSTEP_BN_GATEUP
		: isDirect
			? Q25_KSTEP_DIRECT_BN_DOWN
			: KSTEP_BN_DOWN;
	const useLut = isQ25LutMode(decodeMode);
	const dotWord3Fn = useLut ? "dot_word3_lut" : "dot_word3";
	const quadFn = useLut ? "lut_quad5" : "decode_quad5";
	const xBaseExpr = isGateUp
		? "(p_0 >> 8u) * d.xRowVec4"
		: "((p_0 >> 8u) * d.topK + (p_0 & 0xffu)) * d.xRowVec4";
	const tileOpen = isDirect
		? `\tlet totalTiles = min(TileArgs[1], d.numTiles);\n\tfor (var tileIdx = wg.y; tileIdx < totalTiles; tileIdx += nwgY) {\n\t\tlet tile = Tiles[tileIdx];\n\t\tlet cnt = min(tile.count, 8u);\n\t\tif (cnt == 0u) { continue; }`
		: `\tlet tile = Tiles[wg.y];\n\tlet cnt = min(tile.count, 8u);\n\tif (cnt == 0u) { return; }\n\t{`;
	const rowDecl = isGateUp
		? `\t\tlet col = wg.x * ${bn}u + lid.y;\n\t\tlet valid = col < d.rows;\n\t\tlet c = min(col, d.rows - 1u);\n\t\tlet row0 = tile.expert * (2u * d.rows) + 2u * c;\n\t\tlet row1 = row0 + 1u;`
		: `\t\tlet r0Idx = wg.x * ${bn}u + lid.y * 2u;\n\t\tlet r1Idx = r0Idx + 1u;\n\t\tlet row0 = tile.expert * d.rows + min(r0Idx, d.rows - 1u);\n\t\tlet row1 = tile.expert * d.rows + min(r1Idx, d.rows - 1u);`;
	const store = isGateUp
		? `\t\t\tif (kLane == 0u && valid) {\n\t\t\t\tlet slot = (p_0 >> 8u) * d.topK + (p_0 & 0xffu);\n\t\t\t\tMid[slot * d.rows + col] = ${softcapExpr("r0", gCap)} * sigmoid_safe(r0) * ${softcapExpr("r1", uCap)};\n\t\t\t}`
		: `\t\t\tif (kLane == 0u) {\n\t\t\t\tlet slot = (p_0 >> 8u) * d.topK + (p_0 & 0xffu);\n\t\t\t\tlet rw = RouteW[slot];\n\t\t\t\tif (r0Idx < d.rows) { Pair[slot * d.rows + r0Idx] = r0 * rw; }\n\t\t\t\tif (r1Idx < d.rows) { Pair[slot * d.rows + r1Idx] = r1 * rw; }\n\t\t\t}`;
	return /* wgsl */ `var<workgroup> shRed: array<f32, ${wgSize}>;

fn reduce_q25_kstep_wg(val: f32, redBase: u32, kLane: u32) -> f32 {
	shRed[redBase + kLane] = val;
	workgroupBarrier();
	if (kLane < 4u) { shRed[redBase + kLane] += shRed[redBase + kLane + 4u]; }
	workgroupBarrier();
	if (kLane < 2u) { shRed[redBase + kLane] += shRed[redBase + kLane + 2u]; }
	workgroupBarrier();
	let out = shRed[redBase] + shRed[redBase + 1u];
	workgroupBarrier();
	return out;
}

fn run_q25_kstep_wg(wg: vec3<u32>, lid: vec3<u32>${isDirect ? ", nwgY: u32" : ""}) {
	let kLane = lid.x;
	let redBase = lid.y * ${KSTEP_LANES}u;
${tileOpen}
${rowDecl}
		for (var m = 0u; m < cnt; m++) {
			let p_0 = tile_pair(tile, m);
			let xBase_0 = ${xBaseExpr};
			var a0 = 0.0;
			var a1 = 0.0;
			for (var g = kLane; g < d.groupsPerRow; g += ${KSTEP_LANES}u) {${
				compact19
					? `
				let fg0 = row0 * d.groupsPerRow + g;
				let fg1 = row1 * d.groupsPerRow + g;
				let pBase0 = fg0 * 5u;
				let pBase1 = fg1 * 5u;
				let xb = xBase_0 + g * 16u;
				let w0_0 = Packed[pBase0]; let w0_1 = Packed[pBase0 + 1u]; let w0_2 = Packed[pBase0 + 2u]; let w0_3 = Packed[pBase0 + 3u]; let w0_4 = Packed[pBase0 + 4u];
				let w1_0 = Packed[pBase1]; let w1_1 = Packed[pBase1 + 1u]; let w1_2 = Packed[pBase1 + 2u]; let w1_3 = Packed[pBase1 + 3u]; let w1_4 = Packed[pBase1 + 4u];
				let p0_0 = (w0_0 & 0xffffu) | ((w0_4 & 7u) << 16u); let p0_1 = (w0_0 >> 16u) | (((w0_4 >> 3u) & 7u) << 16u);
				let p0_2 = (w0_1 & 0xffffu) | (((w0_4 >> 6u) & 7u) << 16u); let p0_3 = (w0_1 >> 16u) | (((w0_4 >> 9u) & 7u) << 16u);
				let p0_4 = (w0_2 & 0xffffu) | (((w0_4 >> 12u) & 7u) << 16u); let p0_5 = (w0_2 >> 16u) | (((w0_4 >> 15u) & 7u) << 16u);
				let p0_6 = (w0_3 & 0xffffu) | (((w0_4 >> 18u) & 7u) << 16u); let p0_7 = (w0_3 >> 16u) | (((w0_4 >> 21u) & 7u) << 16u);
				let c0_1 = (p0_0 * 99u) >> 16u; let c0_0 = p0_0 - c0_1 * 662u; let c0_3 = (p0_1 * 99u) >> 16u; let c0_2 = p0_1 - c0_3 * 662u;
				let c0_5 = (p0_2 * 99u) >> 16u; let c0_4 = p0_2 - c0_5 * 662u; let c0_7 = (p0_3 * 99u) >> 16u; let c0_6 = p0_3 - c0_7 * 662u;
				let c0_9 = (p0_4 * 99u) >> 16u; let c0_8 = p0_4 - c0_9 * 662u; let c0_11 = (p0_5 * 99u) >> 16u; let c0_10 = p0_5 - c0_11 * 662u;
				let c0_13 = (p0_6 * 99u) >> 16u; let c0_12 = p0_6 - c0_13 * 662u; let c0_15 = (p0_7 * 99u) >> 16u; let c0_14 = p0_7 - c0_15 * 662u;
				let p1_0 = (w1_0 & 0xffffu) | ((w1_4 & 7u) << 16u); let p1_1 = (w1_0 >> 16u) | (((w1_4 >> 3u) & 7u) << 16u);
				let p1_2 = (w1_1 & 0xffffu) | (((w1_4 >> 6u) & 7u) << 16u); let p1_3 = (w1_1 >> 16u) | (((w1_4 >> 9u) & 7u) << 16u);
				let p1_4 = (w1_2 & 0xffffu) | (((w1_4 >> 12u) & 7u) << 16u); let p1_5 = (w1_2 >> 16u) | (((w1_4 >> 15u) & 7u) << 16u);
				let p1_6 = (w1_3 & 0xffffu) | (((w1_4 >> 18u) & 7u) << 16u); let p1_7 = (w1_3 >> 16u) | (((w1_4 >> 21u) & 7u) << 16u);
				let c1_1 = (p1_0 * 99u) >> 16u; let c1_0 = p1_0 - c1_1 * 662u; let c1_3 = (p1_1 * 99u) >> 16u; let c1_2 = p1_1 - c1_3 * 662u;
				let c1_5 = (p1_2 * 99u) >> 16u; let c1_4 = p1_2 - c1_5 * 662u; let c1_7 = (p1_3 * 99u) >> 16u; let c1_6 = p1_3 - c1_7 * 662u;
				let c1_9 = (p1_4 * 99u) >> 16u; let c1_8 = p1_4 - c1_9 * 662u; let c1_11 = (p1_5 * 99u) >> 16u; let c1_10 = p1_5 - c1_11 * 662u;
				let c1_13 = (p1_6 * 99u) >> 16u; let c1_12 = p1_6 - c1_13 * 662u; let c1_15 = (p1_7 * 99u) >> 16u; let c1_14 = p1_7 - c1_15 * 662u;
				var s0 = 0.0; var s1 = 0.0;
				{ let xa = X[xb]; let xb1 = X[xb + 1u]; let xc = X[xb + 2u]; s0 += dot(${quadFn}(c0_0), xa) + dot(${quadFn}(c0_1), xb1) + dot(${quadFn}(c0_2), xc); s1 += dot(${quadFn}(c1_0), xa) + dot(${quadFn}(c1_1), xb1) + dot(${quadFn}(c1_2), xc); }
				{ let xa = X[xb + 3u]; let xb1 = X[xb + 4u]; let xc = X[xb + 5u]; s0 += dot(${quadFn}(c0_3), xa) + dot(${quadFn}(c0_4), xb1) + dot(${quadFn}(c0_5), xc); s1 += dot(${quadFn}(c1_3), xa) + dot(${quadFn}(c1_4), xb1) + dot(${quadFn}(c1_5), xc); }
				{ let xa = X[xb + 6u]; let xb1 = X[xb + 7u]; let xc = X[xb + 8u]; s0 += dot(${quadFn}(c0_6), xa) + dot(${quadFn}(c0_7), xb1) + dot(${quadFn}(c0_8), xc); s1 += dot(${quadFn}(c1_6), xa) + dot(${quadFn}(c1_7), xb1) + dot(${quadFn}(c1_8), xc); }
				{ let xa = X[xb + 9u]; let xb1 = X[xb + 10u]; let xc = X[xb + 11u]; s0 += dot(${quadFn}(c0_9), xa) + dot(${quadFn}(c0_10), xb1) + dot(${quadFn}(c0_11), xc); s1 += dot(${quadFn}(c1_9), xa) + dot(${quadFn}(c1_10), xb1) + dot(${quadFn}(c1_11), xc); }
				{ let xa = X[xb + 12u]; let xb1 = X[xb + 13u]; let xc = X[xb + 14u]; s0 += dot(${quadFn}(c0_12), xa) + dot(${quadFn}(c0_13), xb1) + dot(${quadFn}(c0_14), xc); s1 += dot(${quadFn}(c1_12), xa) + dot(${quadFn}(c1_13), xb1) + dot(${quadFn}(c1_14), xc); }
				let x15 = X[xb + 15u];
				s0 += dot(${quadFn}(c0_15), x15);
				s1 += dot(${quadFn}(c1_15), x15);
${compact19 === "compact20" ? `				let pIdx0 = w0_4 >> 24u; let pIdx1 = w1_4 >> 24u;
				let pp0 = unpack2x16float(Sc[tile.expert * 128u + (pIdx0 >> 1u)]);
				let pp1 = unpack2x16float(Sc[tile.expert * 128u + (pIdx1 >> 1u)]);
				a0 += select(pp0.x, pp0.y, (pIdx0 & 1u) != 0u) * s0;
				a1 += select(pp1.x, pp1.y, (pIdx1 & 1u) != 0u) * s1;` : `				let sc0Hi = (Sc[fg0 >> 2u] >> ((fg0 & 3u) * 8u)) & 0xffu;
				let sc1Hi = (Sc[fg1 >> 2u] >> ((fg1 & 3u) * 8u)) & 0xffu;
				a0 += unpack2x16float((w0_4 >> 24u) | (sc0Hi << 8u)).x * s0;
				a1 += unpack2x16float((w1_4 >> 24u) | (sc1Hi << 8u)).x * s1;`}`
					: `
				let pBase0 = (row0 * d.groupsPerRow + g) * 5u;
				let pBase1 = (row1 * d.groupsPerRow + g) * 5u;
				let xb = xBase_0 + g * 16u;
				var s0 = 0.0;
				var s1 = 0.0;
				var q15_0 = 0u;
				var q15_1 = 0u;
				for (var w = 0u; w < 5u; w++) {
					let w0 = Packed[pBase0 + w];
					let w1 = Packed[pBase1 + w];
					q15_0 |= (w0 >> 30u) << (w * 2u);
					q15_1 |= (w1 >> 30u) << (w * 2u);
					let xa = X[xb + w * 3u];
					let xb1 = X[xb + w * 3u + 1u];
					let xc = X[xb + w * 3u + 2u];
					s0 += ${dotWord3Fn}(w0, xa, xb1, xc);
					s1 += ${dotWord3Fn}(w1, xa, xb1, xc);
				}
				let x15 = X[xb + 15u];
				s0 += dot(${quadFn}(q15_0), x15);
				s1 += dot(${quadFn}(q15_1), x15);
				let scW = g >> 1u;
				let hiHalf = (g & 1u) != 0u;
				let sc0p = unpack2x16float(Sc[row0 * d.scWordsPerRow + scW]);
				let sc1p = unpack2x16float(Sc[row1 * d.scWordsPerRow + scW]);
				a0 += select(sc0p.x, sc0p.y, hiHalf) * s0;
				a1 += select(sc1p.x, sc1p.y, hiHalf) * s1;`
			}
			}
			let r0 = reduce_q25_kstep_wg(a0, redBase, kLane);
			let r1 = reduce_q25_kstep_wg(a1, redBase, kLane);
${store}
		}
	}
}`;
}

export function q25KStepGateUpWGSL(
	gateCap = 4.0,
	upCap = 25.0,
	useSubgroups = true,
	decodeMode: Q25KStepDecodeMode = "lut_f32",
	compact19: Q25CompactMode = false,
): string {
	assertValidQ25DecodeMode(decodeMode);
	assertValidQ25CompactMode(compact19);
	const wgSize = KSTEP_LANES * KSTEP_ROW_GROUPS;
	const lutDecl = q25LutDeclWGSL(decodeMode);
	const lutInit = q25LutInitWGSL(decodeMode, KSTEP_LANES, wgSize);
	return /* wgsl */ `${q25F16Header(decodeMode)}${useSubgroups ? Q25_SUBGROUP_DIRECTIVES : ""}${COMMON_Q25_KSTEP_WGSL}
@group(0) @binding(0) var<storage, read> Packed: array<u32>;
@group(0) @binding(1) var<storage, read> Sc: array<u32>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Mid: array<f32>;
@group(0) @binding(4) var<uniform> d: Q25KStepDims;
@group(0) @binding(5) var<storage, read> Tiles: array<KStepExpertTile>;
${lutDecl}
${useSubgroups ? emitQ25KStepWgFallback(true, false, gateCap, upCap, decodeMode, compact19) : "var<workgroup> shRed: array<f32, 128>;"}

@compute @workgroup_size(${KSTEP_LANES}, ${KSTEP_ROW_GROUPS}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${useSubgroups ? Q25_SUBGROUP_PARAMETERS : ""}) {
	let tileIdx = wg.y;
	if (tileIdx >= d.numTiles) { return; }
${lutInit}${useSubgroups ? `\n\t// Single uniform WGSL §15.5 partial-subgroup guard keeps the fast sg8 path zero-barrier.\n\tif (sgSize < ${KSTEP_LANES}u || sgSize * sgCount != ${wgSize}u) {\n\t\trun_q25_kstep_wg(wg, lid);\n\t\treturn;\n\t}` : ""}
	let tile = Tiles[tileIdx];
	let cnt = min(tile.count, 8u);
	if (cnt == 0u) { return; }
${useSubgroups ? `\tlet subgroupIndex = sgId * sgSize + sgLane;\n\tlet kLane = subgroupIndex & ${KSTEP_LANES - 1}u;\n\tlet rowLocal = subgroupIndex >> 3u;\n\tlet col = wg.x * ${KSTEP_BN_GATEUP}u + rowLocal;` : `\tlet kLane = lid.x;\n\tlet col = wg.x * ${KSTEP_BN_GATEUP}u + lid.y;`}
	let valid = col < d.rows;
	let c = min(col, d.rows - 1u);
	let row0 = tile.expert * (2u * d.rows) + 2u * c;
	let row1 = row0 + 1u;
	${useSubgroups ? "" : "let redBase = lid.y * 8u;"}

${emitQ25Ladder(true, useSubgroups, gateCap, upCap, decodeMode, compact19)}
}`;
}

export function q25KStepDownWGSL(useSubgroups = true, decodeMode: Q25KStepDecodeMode = "lut_f32", compact19: Q25CompactMode = false): string {
	assertValidQ25DecodeMode(decodeMode);
	assertValidQ25CompactMode(compact19);
	const wgSize = KSTEP_LANES * KSTEP_ROW_GROUPS;
	const lutDecl = q25LutDeclWGSL(decodeMode);
	const lutInit = q25LutInitWGSL(decodeMode, KSTEP_LANES, wgSize);
	return /* wgsl */ `${q25F16Header(decodeMode)}${useSubgroups ? Q25_SUBGROUP_DIRECTIVES : ""}${COMMON_Q25_KSTEP_WGSL}
@group(0) @binding(0) var<storage, read> Packed: array<u32>;
@group(0) @binding(1) var<storage, read> Sc: array<u32>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Pair: array<f32>;
@group(0) @binding(4) var<uniform> d: Q25KStepDims;
@group(0) @binding(5) var<storage, read> Tiles: array<KStepExpertTile>;
@group(0) @binding(6) var<storage, read> RouteW: array<f32>;
${lutDecl}
${useSubgroups ? emitQ25KStepWgFallback(false, false, 0, 0, decodeMode, compact19) : "var<workgroup> shRed: array<f32, 128>;"}

@compute @workgroup_size(${KSTEP_LANES}, ${KSTEP_ROW_GROUPS}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${useSubgroups ? Q25_SUBGROUP_PARAMETERS : ""}) {
	let tileIdx = wg.y;
	if (tileIdx >= d.numTiles) { return; }
${lutInit}${useSubgroups ? `\n\t// Single uniform WGSL §15.5 partial-subgroup guard keeps the fast sg8 path zero-barrier.\n\tif (sgSize < ${KSTEP_LANES}u || sgSize * sgCount != ${wgSize}u) {\n\t\trun_q25_kstep_wg(wg, lid);\n\t\treturn;\n\t}` : ""}
	let tile = Tiles[tileIdx];
	let cnt = min(tile.count, 8u);
	if (cnt == 0u) { return; }
${useSubgroups ? `\tlet subgroupIndex = sgId * sgSize + sgLane;\n\tlet kLane = subgroupIndex & ${KSTEP_LANES - 1}u;\n\tlet rowLocal = subgroupIndex >> 3u;\n\tlet r0Idx = wg.x * ${KSTEP_BN_DOWN}u + rowLocal * 2u;` : `\tlet kLane = lid.x;\n\tlet r0Idx = wg.x * ${KSTEP_BN_DOWN}u + lid.y * 2u;`}
	let r1Idx = r0Idx + 1u;
	let row0 = tile.expert * d.rows + min(r0Idx, d.rows - 1u);
	let row1 = tile.expert * d.rows + min(r1Idx, d.rows - 1u);
	${useSubgroups ? "" : "let redBase = lid.y * 8u;"}

${emitQ25Ladder(false, useSubgroups, 0, 0, decodeMode, compact19)}
}`;
}

export function q25KStepDirectGateUpWorkgroupsX(inter: number): number {
	boundedInt("inter", inter, 1, 65535 * Q25_KSTEP_DIRECT_BN_GATEUP);
	const wgX = Math.ceil(inter / Q25_KSTEP_DIRECT_BN_GATEUP);
	if (wgX > 65535) throw new RangeError(`q25KStepDirectGateUpWorkgroupsX (${wgX}) exceeds 65535`);
	return wgX;
}

export function q25KStepDirectDownWorkgroupsX(hidden: number): number {
	boundedInt("hidden", hidden, 1, 65535 * Q25_KSTEP_DIRECT_BN_DOWN);
	const wgX = Math.ceil(hidden / Q25_KSTEP_DIRECT_BN_DOWN);
	if (wgX > 65535) throw new RangeError(`q25KStepDirectDownWorkgroupsX (${wgX}) exceeds 65535`);
	return wgX;
}

function emitQ25KStepDirectShader(
	isGateUp: boolean,
	useSubgroups: boolean,
	gCap: number,
	uCap: number,
	decodeMode: Q25KStepDecodeMode,
	compact19: Q25CompactMode = false,
): string {
	assertValidQ25DecodeMode(decodeMode);
	assertValidQ25CompactMode(compact19);
	const useLut = isQ25LutMode(decodeMode);
	const sliceN = 4;
	const bn = isGateUp ? Q25_KSTEP_DIRECT_BN_GATEUP : Q25_KSTEP_DIRECT_BN_DOWN;
	const decodeFn = useLut ? "lut_quad5" : "decode_quad5";

	const decls = range(sliceN)
		.map((k) => {
			const xBase = isGateUp
				? `(p_${k} >> 8u) * d.xRowVec4`
				: `((p_${k} >> 8u) * d.topK + (p_${k} & 0xffu)) * d.xRowVec4`;
			return `\t\t\tlet p_${k} = tile_pair(tile, min(mStart + ${k}u, cnt - 1u)); let xb_${k} = ${xBase}; var a0_${k} = 0.0; var a1_${k} = 0.0;`;
		})
		.join("\n");

	const gInit = range(sliceN)
		.map((k) => `var g0_${k} = 0.0; var g1_${k} = 0.0;`)
		.join(" ");

	const subQuads = [0, 1, 2]
		.map((sq) => {
			const sh = sq * 10;
			const c0 = sh === 0 ? "w0 & 0x3ffu" : `(w0 >> ${sh}u) & 0x3ffu`;
			const c1 = sh === 0 ? "w1 & 0x3ffu" : `(w1 >> ${sh}u) & 0x3ffu`;
			const dots = range(sliceN)
				.map(
					(k) =>
						`\t\t\t\t\t\t{ let xv = X[xb_${k} + xw + ${sq}u]; g0_${k} += dot(u0, xv); g1_${k} += dot(u1, xv); }`,
				)
				.join("\n");
			return `\t\t\t\t\t{\n\t\t\t\t\t\tlet u0 = ${decodeFn}(${c0}); let u1 = ${decodeFn}(${c1});\n${dots}\n\t\t\t\t\t}`;
		})
		.join("\n");

	const tails = range(sliceN)
		.map(
			(k) =>
				`\t\t\t\t{ let x15 = X[xb_${k} + g16 + 15u]; a0_${k} += sc0 * (g0_${k} + dot(u0_15, x15)); a1_${k} += sc1 * (g1_${k} + dot(u1_15, x15)); }`,
		)
		.join("\n");

	const stores = range(sliceN)
		.map((k) => {
			const r0 = emitReduce8(`a0_${k}`, `s0_${k}`, useSubgroups);
			const r1 = emitReduce8(`a1_${k}`, `s1_${k}`, useSubgroups);
			if (isGateUp) {
				const gc = softcapExpr(`s0_${k}`, gCap);
				const uc = softcapExpr(`s1_${k}`, uCap);
				return `\t\t\tif (mStart + ${k}u < cnt) {\n${r0}\n${r1}\n\t\t\t\tif (kLane == 0u && valid) {\n\t\t\t\t\tlet slot = (p_${k} >> 8u) * d.topK + (p_${k} & 0xffu);\n\t\t\t\t\tMid[slot * d.rows + col] = ${gc} * sigmoid_safe(s0_${k}) * ${uc};\n\t\t\t\t}\n\t\t\t}`;
			}
			return `\t\t\tif (mStart + ${k}u < cnt) {\n${r0}\n${r1}\n\t\t\t\tif (kLane == 0u) {\n\t\t\t\t\tlet slot = (p_${k} >> 8u) * d.topK + (p_${k} & 0xffu);\n\t\t\t\t\tlet rw = RouteW[slot];\n\t\t\t\t\tif (r0Idx < d.rows) { Pair[slot * d.rows + r0Idx] = s0_${k} * rw; }\n\t\t\t\t\tif (r1Idx < d.rows) { Pair[slot * d.rows + r1Idx] = s1_${k} * rw; }\n\t\t\t\t}\n\t\t\t}`;
		})
		.join("\n");

	const rowIdxExpr = useSubgroups ? "rowLocal" : "lid.y";
	const rowDecl = isGateUp
		? `\t\tlet col = wg.x * ${bn}u + ${rowIdxExpr};\n\t\tlet valid = col < d.rows;\n\t\tlet c = min(col, d.rows - 1u);\n\t\tlet row0 = tile.expert * (2u * d.rows) + 2u * c;\n\t\tlet row1 = row0 + 1u;`
		: `\t\tlet r0Idx = wg.x * ${bn}u + ${rowIdxExpr} * 2u;\n\t\tlet r1Idx = r0Idx + 1u;\n\t\tlet row0 = tile.expert * d.rows + min(r0Idx, d.rows - 1u);\n\t\tlet row1 = tile.expert * d.rows + min(r1Idx, d.rows - 1u);`;

	const bindings = isGateUp
		? `@group(0) @binding(0) var<storage, read> Packed: array<u32>;
@group(0) @binding(1) var<storage, read> Sc: array<u32>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Mid: array<f32>;
@group(0) @binding(4) var<uniform> d: Q25KStepDims;
@group(0) @binding(5) var<storage, read> Tiles: array<KStepExpertTile>;
@group(0) @binding(6) var<storage, read> TileArgs: array<u32>;`
		: `@group(0) @binding(0) var<storage, read> Packed: array<u32>;
@group(0) @binding(1) var<storage, read> Sc: array<u32>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Pair: array<f32>;
@group(0) @binding(4) var<uniform> d: Q25KStepDims;
@group(0) @binding(5) var<storage, read> Tiles: array<KStepExpertTile>;
@group(0) @binding(6) var<storage, read> RouteW: array<f32>;
@group(0) @binding(7) var<storage, read> TileArgs: array<u32>;`;

	const lutInit = q25LutInitWGSL(decodeMode, KSTEP_LANES, Q25_KSTEP_DIRECT_WG_SIZE);

	return /* wgsl */ `${q25F16Header(decodeMode)}${useSubgroups ? Q25_SUBGROUP_DIRECTIVES : ""}${COMMON_Q25_KSTEP_WGSL}
${bindings}
${q25LutDeclWGSL(decodeMode)}
${useSubgroups ? emitQ25KStepWgFallback(isGateUp, true, gCap, uCap, decodeMode, compact19) : `var<workgroup> shRed: array<f32, ${Q25_KSTEP_DIRECT_WG_SIZE}>;`}

@compute @workgroup_size(${KSTEP_LANES}, ${Q25_KSTEP_DIRECT_ROW_GROUPS}, 1)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,${useSubgroups ? `\n\t@builtin(subgroup_invocation_id) sgLane: u32,\n\t@builtin(subgroup_id) sgId: u32,\n\t@builtin(subgroup_size) sgSize: u32,\n\t@builtin(num_subgroups) sgCount: u32,` : ""}
	@builtin(num_workgroups) nwg: vec3<u32>,
) {
${lutInit}${useSubgroups ? `\n\t// Single uniform WGSL §15.5 partial-subgroup guard keeps the fast direct sg8 path zero-barrier per tile.\n\tif (sgSize < ${KSTEP_LANES}u || sgSize * sgCount != ${Q25_KSTEP_DIRECT_WG_SIZE}u) {\n\t\trun_q25_kstep_wg(wg, lid, nwg.y);\n\t\treturn;\n\t}` : ""}
	let totalTiles = min(TileArgs[1], d.numTiles);
${useSubgroups ? `\tlet subgroupIndex = sgId * sgSize + sgLane;\n\tlet kLane = subgroupIndex & ${KSTEP_LANES - 1}u;\n\tlet rowLocal = subgroupIndex >> 3u;` : `\tlet kLane = lid.x;\n\tlet redBase = lid.y * ${KSTEP_LANES}u;`}
	for (var tileIdx = wg.y; tileIdx < totalTiles; tileIdx += nwg.y) {
		let tile = Tiles[tileIdx];
		let cnt = min(tile.count, 8u);
		if (cnt == 0u) { continue; }
${rowDecl}
		for (var mStart = 0u; mStart < cnt; mStart += ${sliceN}u) {
${decls}
			for (var g = kLane; g < d.groupsPerRow; g += ${KSTEP_LANES}u) {${
				compact19
					? (() => {
							const emitStep = (c0Expr: string, c1Expr: string, xOff: number) => {
								const dots = range(sliceN)
									.map(
										(k) =>
											`\t\t\t\t\t\t{ let xv = X[xb_${k} + g16 + ${xOff}u]; g0_${k} += dot(u0, xv); g1_${k} += dot(u1, xv); }`,
									)
									.join("\n");
								return `\t\t\t\t\t{\n\t\t\t\t\t\tlet u0 = ${decodeFn}(${c0Expr}); let u1 = ${decodeFn}(${c1Expr});\n${dots}\n\t\t\t\t\t}`;
							};
							const compactWords = range(4)
								.map((w) => {
									const shLo = w * 6;
									const shHi = w * 6 + 3;
									const hiPart =
										w < 3
											? `${emitStep("a0_h", "a1_h", w * 4 + 2)}\n${emitStep("b0_h", "b1_h", w * 4 + 3)}`
											: `${emitStep("a0_h", "a1_h", 14)}\n\t\t\t\t\tq15_0 = b0_h;\n\t\t\t\t\tq15_1 = b1_h;`;
									return `\t\t\t\t{\n\t\t\t\t\tlet w0 = Packed[pBase0 + ${w}u];\n\t\t\t\t\tlet w1 = Packed[pBase1 + ${w}u];\n\t\t\t\t\tlet p0_l = (w0 & 0xffffu) | (((w4_0 >> ${shLo}u) & 7u) << 16u);\n\t\t\t\t\tlet p1_l = (w1 & 0xffffu) | (((w4_1 >> ${shLo}u) & 7u) << 16u);\n\t\t\t\t\tlet b0_l = (p0_l * 99u) >> 16u; let a0_l = p0_l - b0_l * 662u;\n\t\t\t\t\tlet b1_l = (p1_l * 99u) >> 16u; let a1_l = p1_l - b1_l * 662u;\n${emitStep("a0_l", "a1_l", w * 4)}\n${emitStep("b0_l", "b1_l", w * 4 + 1)}\n\t\t\t\t\tlet p0_h = (w0 >> 16u) | (((w4_0 >> ${shHi}u) & 7u) << 16u);\n\t\t\t\t\tlet p1_h = (w1 >> 16u) | (((w4_1 >> ${shHi}u) & 7u) << 16u);\n\t\t\t\t\tlet b0_h = (p0_h * 99u) >> 16u; let a0_h = p0_h - b0_h * 662u;\n\t\t\t\t\tlet b1_h = (p1_h * 99u) >> 16u; let a1_h = p1_h - b1_h * 662u;\n${hiPart}\n\t\t\t\t}`;
								})
								.join("\n");
							return `
				let fg0 = row0 * d.groupsPerRow + g;
				let fg1 = row1 * d.groupsPerRow + g;
				let pBase0 = fg0 * 5u;
				let pBase1 = fg1 * 5u;
				let w4_0 = Packed[pBase0 + 4u];
				let w4_1 = Packed[pBase1 + 4u];
				let g16 = g * 16u;
				var q15_0 = 0u;
				var q15_1 = 0u;
				${gInit}
${compactWords}
				let u0_15 = ${decodeFn}(q15_0);
				let u1_15 = ${decodeFn}(q15_1);
${compact19 === "compact20" ? `				let pIdx0 = w4_0 >> 24u; let pIdx1 = w4_1 >> 24u;
				let pp0 = unpack2x16float(Sc[tile.expert * 128u + (pIdx0 >> 1u)]);
				let pp1 = unpack2x16float(Sc[tile.expert * 128u + (pIdx1 >> 1u)]);
				let sc0 = select(pp0.x, pp0.y, (pIdx0 & 1u) != 0u);
				let sc1 = select(pp1.x, pp1.y, (pIdx1 & 1u) != 0u);` : `				let sc0Hi = (Sc[fg0 >> 2u] >> ((fg0 & 3u) * 8u)) & 0xffu;
				let sc1Hi = (Sc[fg1 >> 2u] >> ((fg1 & 3u) * 8u)) & 0xffu;
				let sc0 = unpack2x16float((w4_0 >> 24u) | (sc0Hi << 8u)).x;
				let sc1 = unpack2x16float((w4_1 >> 24u) | (sc1Hi << 8u)).x;`}`;
						})()
					: `
				let pBase0 = (row0 * d.groupsPerRow + g) * 5u;
				let pBase1 = (row1 * d.groupsPerRow + g) * 5u;
				let g16 = g * 16u;
				var q15_0 = 0u;
				var q15_1 = 0u;
				${gInit}
				for (var w = 0u; w < 5u; w++) {
					let xw = g16 + w * 3u;
					let w0 = Packed[pBase0 + w];
					let w1 = Packed[pBase1 + w];
					q15_0 |= (w0 >> 30u) << (w * 2u);
					q15_1 |= (w1 >> 30u) << (w * 2u);
${subQuads}
				}
				let u0_15 = ${decodeFn}(q15_0);
				let u1_15 = ${decodeFn}(q15_1);
				let scW = g >> 1u;
				let hiHalf = (g & 1u) != 0u;
				let sc0p = unpack2x16float(Sc[row0 * d.scWordsPerRow + scW]);
				let sc1p = unpack2x16float(Sc[row1 * d.scWordsPerRow + scW]);
				let sc0 = select(sc0p.x, sc0p.y, hiHalf);
				let sc1 = select(sc1p.x, sc1p.y, hiHalf);`
			}
${tails}
			}
${stores}
		}
	}
}`;
}

/** Direct grid-stride 64-thread 8-lane `TILE_M=8` Q25_G64 `gate_up` shader (LUT seeded once/WG, 0-ULP vs indirect). */
export function q25KStepGateUpDirectWGSL(
	gateCap = 4.0,
	upCap = 25.0,
	useSubgroups = true,
	decodeMode: Q25KStepDecodeMode = "lut_f32",
	compact19: Q25CompactMode = false,
): string {
	return emitQ25KStepDirectShader(true, useSubgroups, gateCap, upCap, decodeMode, compact19);
}

/** Direct grid-stride 64-thread 8-lane `TILE_M=8` Q25_G64 `down` shader (LUT seeded once/WG, 0-ULP vs indirect). */
export function q25KStepDownDirectWGSL(
	useSubgroups = true,
	decodeMode: Q25KStepDecodeMode = "lut_f32",
	compact19: Q25CompactMode = false,
): string {
	return emitQ25KStepDirectShader(false, useSubgroups, 4.0, 25.0, decodeMode, compact19);
}

// ------------------------------------------------------------------ 4. Fast TILE_M=2 Q25_G64 MoE (T=64, L=8/L=4, Workgroup SRAM LUT)

export function q25M2GateUpWorkgroupsX(inter: number): number {
	boundedInt("inter", inter, 1, 65535 * Q25_M2_BN_GATEUP);
	const wgX = Math.ceil(inter / Q25_M2_BN_GATEUP);
	if (wgX > 65535) throw new RangeError(`q25M2GateUpWorkgroupsX (${wgX}) exceeds 65535`);
	return wgX;
}

export function q25M2DownWorkgroupsX(hidden: number): number {
	boundedInt("hidden", hidden, 1, 65535 * Q25_M2_BN_DOWN);
	const wgX = Math.ceil(hidden / Q25_M2_BN_DOWN);
	if (wgX > 65535) throw new RangeError(`q25M2DownWorkgroupsX (${wgX}) exceeds 65535`);
	return wgX;
}

/** Safe upper bound on `TILE_M=2` Q25 tiles for `(numTokens, topK, numExperts)` (always <= `numTokens * topK`). */
export function maxQ25M2Tiles(numTokens: number, topK: number, numExperts: number): number {
	return maxQ3M2Tiles(numTokens, topK, numExperts);
}

function emitQ25M2InnerLoop(lanes: number, nTok: 1 | 2 | 3, decodeMode: Q25KStepDecodeMode, compact19: Q25CompactMode = false): string {
	const quadFn = isQ25LutMode(decodeMode) ? "lut_quad5" : "decode_quad5";
	const ms = range(nTok);
	const initGrp = ms.map((m) => `\t\t\tvar g0_${m} = 0.0; var g1_${m} = 0.0;`).join("\n");
	const tailDots = ms
		.map(
			(m) => /* wgsl */ `			{
				let x15 = X[xBase_${m} + g16 + 15u];
				a0_${m} += sc0 * (g0_${m} + dot(u0_15, x15));
				a1_${m} += sc1 * (g1_${m} + dot(u1_15, x15));
			}`,
		)
		.join("\n");

	if (compact19) {
		const emitStep = (c0Expr: string, c1Expr: string, xOff: number) => {
			const dots = ms
				.map(
					(m) => /* wgsl */ `					{
						let xv = X[xBase_${m} + g16 + ${xOff}u];
						g0_${m} += dot(u0, xv);
						g1_${m} += dot(u1, xv);
					}`,
				)
				.join("\n");
			return /* wgsl */ `				{
					let u0 = ${quadFn}(${c0Expr});
					let u1 = ${quadFn}(${c1Expr});
${dots}
				}`;
		};
		const words = range(4)
			.map((w) => {
				const shLo = w * 6;
				const shHi = w * 6 + 3;
				const hiPart =
					w < 3
						? `${emitStep("a0_h", "a1_h", w * 4 + 2)}\n${emitStep("b0_h", "b1_h", w * 4 + 3)}`
						: `${emitStep("a0_h", "a1_h", 14)}\n\t\t\t\tq15_0 = b0_h;\n\t\t\t\tq15_1 = b1_h;`;
				return /* wgsl */ `			{
				let w0 = Packed[pBase0 + ${w}u];
				let w1 = Packed[pBase1 + ${w}u];
				let p0_l = (w0 & 0xffffu) | (((w4_0 >> ${shLo}u) & 7u) << 16u);
				let p1_l = (w1 & 0xffffu) | (((w4_1 >> ${shLo}u) & 7u) << 16u);
				let b0_l = (p0_l * 99u) >> 16u; let a0_l = p0_l - b0_l * 662u;
				let b1_l = (p1_l * 99u) >> 16u; let a1_l = p1_l - b1_l * 662u;
${emitStep("a0_l", "a1_l", w * 4)}
${emitStep("b0_l", "b1_l", w * 4 + 1)}
				let p0_h = (w0 >> 16u) | (((w4_0 >> ${shHi}u) & 7u) << 16u);
				let p1_h = (w1 >> 16u) | (((w4_1 >> ${shHi}u) & 7u) << 16u);
				let b0_h = (p0_h * 99u) >> 16u; let a0_h = p0_h - b0_h * 662u;
				let b1_h = (p1_h * 99u) >> 16u; let a1_h = p1_h - b1_h * 662u;
${hiPart}
			}`;
			})
			.join("\n");
		return /* wgsl */ `		for (var g = kLane; g < d.groupsPerRow; g += ${lanes}u) {
			let fg0 = row0 * d.groupsPerRow + g;
			let fg1 = row1 * d.groupsPerRow + g;
			let pBase0 = fg0 * 5u;
			let pBase1 = fg1 * 5u;
			let w4_0 = Packed[pBase0 + 4u];
			let w4_1 = Packed[pBase1 + 4u];
			let g16 = g * 16u;
			var q15_0 = 0u;
			var q15_1 = 0u;
${initGrp}
${words}
			let u0_15 = ${quadFn}(q15_0);
			let u1_15 = ${quadFn}(q15_1);
${compact19 === "compact20" ? `			let pIdx0 = w4_0 >> 24u; let pIdx1 = w4_1 >> 24u;
			let pp0 = unpack2x16float(Sc[tile.expert * 128u + (pIdx0 >> 1u)]);
			let pp1 = unpack2x16float(Sc[tile.expert * 128u + (pIdx1 >> 1u)]);
			let sc0 = select(pp0.x, pp0.y, (pIdx0 & 1u) != 0u);
			let sc1 = select(pp1.x, pp1.y, (pIdx1 & 1u) != 0u);` : `			let sc0Hi = (Sc[fg0 >> 2u] >> ((fg0 & 3u) * 8u)) & 0xffu;
			let sc1Hi = (Sc[fg1 >> 2u] >> ((fg1 & 3u) * 8u)) & 0xffu;
			let sc0 = unpack2x16float((w4_0 >> 24u) | (sc0Hi << 8u)).x;
			let sc1 = unpack2x16float((w4_1 >> 24u) | (sc1Hi << 8u)).x;`}
${tailDots}
		}`;
	}

	const words = range(5)
		.map((w) => {
			const subQuads = [
				{ shift: 0, xOff: w * 3 },
				{ shift: 10, xOff: w * 3 + 1 },
				{ shift: 20, xOff: w * 3 + 2 },
			]
				.map(({ shift, xOff }) => {
					const c0 = shift === 0 ? "w0 & 0x3ffu" : `(w0 >> ${shift}u) & 0x3ffu`;
					const c1 = shift === 0 ? "w1 & 0x3ffu" : `(w1 >> ${shift}u) & 0x3ffu`;
					const dots = ms
						.map(
							(m) => /* wgsl */ `					{
						let xv = X[xBase_${m} + g16 + ${xOff}u];
						g0_${m} += dot(u0, xv);
						g1_${m} += dot(u1, xv);
					}`,
						)
						.join("\n");
					return /* wgsl */ `				{
					let u0 = ${quadFn}(${c0});
					let u1 = ${quadFn}(${c1});
${dots}
				}`;
				})
				.join("\n");
			return /* wgsl */ `			{
				let w0 = Packed[pBase0 + ${w}u];
				let w1 = Packed[pBase1 + ${w}u];
				q15_0 |= (w0 >> 30u) << ${w * 2}u;
				q15_1 |= (w1 >> 30u) << ${w * 2}u;
${subQuads}
			}`;
		})
		.join("\n");

	return /* wgsl */ `		for (var g = kLane; g < d.groupsPerRow; g += ${lanes}u) {
			let pBase0 = (row0 * d.groupsPerRow + g) * 5u;
			let pBase1 = (row1 * d.groupsPerRow + g) * 5u;
			let g16 = g * 16u;
			var q15_0 = 0u;
			var q15_1 = 0u;
${initGrp}
${words}
			let u0_15 = ${quadFn}(q15_0);
			let u1_15 = ${quadFn}(q15_1);
			let scW = g >> 1u;
			let hiHalf = (g & 1u) != 0u;
			let sc0p = unpack2x16float(Sc[row0 * d.scWordsPerRow + scW]);
			let sc1p = unpack2x16float(Sc[row1 * d.scWordsPerRow + scW]);
			let sc0 = select(sc0p.x, sc0p.y, hiHalf);
			let sc1 = select(sc1p.x, sc1p.y, hiHalf);
${tailDots}
		}`;
}

function emitQ25M2Shader(
	isGateUp: boolean,
	isDirect: boolean,
	useSubgroups: boolean,
	gCap: number,
	uCap: number,
	decodeMode: Q25KStepDecodeMode,
	tileM: 2 | 3 = 2,
	compact19: Q25CompactMode = false,
): string {
	assertValidQ25DecodeMode(decodeMode);
	assertValidQ25CompactMode(compact19);
	const lanes = isGateUp ? Q25_M2_GU_LANES : Q25_M2_DN_LANES;
	const wgY = isGateUp ? Q25_M2_GU_WG_Y : Q25_M2_DN_WG_Y;
	const laneShift = isGateUp ? 3 : 2;
	const extraParam = isDirect ? ", @builtin(num_workgroups) nwg: vec3<u32>" : "";

	const bindings = isGateUp
		? `@group(0) @binding(0) var<storage, read> Packed: array<u32>;
@group(0) @binding(1) var<storage, read> Sc: array<u32>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Mid: array<f32>;
@group(0) @binding(4) var<uniform> d: Q25KStepDims;
@group(0) @binding(5) var<storage, read> Tiles: array<KStepExpertTile>;${isDirect ? "\n@group(0) @binding(6) var<storage, read> TileArgs: array<u32>;" : ""}`
		: `@group(0) @binding(0) var<storage, read> Packed: array<u32>;
@group(0) @binding(1) var<storage, read> Sc: array<u32>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Pair: array<f32>;
@group(0) @binding(4) var<uniform> d: Q25KStepDims;
@group(0) @binding(5) var<storage, read> Tiles: array<KStepExpertTile>;
@group(0) @binding(6) var<storage, read> RouteW: array<f32>;${isDirect ? "\n@group(0) @binding(7) var<storage, read> TileArgs: array<u32>;" : ""}`;

	const lutInit = q25LutInitWGSL(decodeMode, lanes, Q25_M2_WG_SIZE);

	const rowSetup = isGateUp
		? `\tlet outRow = wg.x * ${Q25_M2_BN_GATEUP}u + grp;
\tlet validRow = outRow < d.rows;
\tlet rClamped = min(outRow, d.rows - 1u);`
		: `\tlet outRow0 = wg.x * ${Q25_M2_BN_DOWN}u + grp * 2u;
\tlet outRow1 = outRow0 + 1u;
\tlet validRow0 = outRow0 < d.rows;
\tlet validRow1 = outRow1 < d.rows;
\tlet rc0 = min(outRow0, d.rows - 1u);
\tlet rc1 = min(outRow1, d.rows - 1u);`;

	const rowIndices = isGateUp
		? `\t\tlet row0 = expert * 2u * d.rows + 2u * rClamped;\n\t\tlet row1 = row0 + 1u;`
		: `\t\tlet row0 = expert * d.rows + rc0;\n\t\tlet row1 = expert * d.rows + rc1;`;

	const xBaseFor = (pVar: string) =>
		isGateUp ? `(${pVar} >> 8u) * d.xRowVec4` : `((${pVar} >> 8u) * d.topK + (${pVar} & 0xffu)) * d.xRowVec4`;

	const emitStore = (s0Var: string, s1Var: string, pairIdxVar: string) =>
		isGateUp
			? `if (validRow) { Mid[${pairIdxVar} * d.rows + outRow] = ${softcapExpr(s0Var, gCap)} * sigmoid_safe(${s0Var}) * ${softcapExpr(s1Var, uCap)}; }`
			: `let rw = RouteW[${pairIdxVar}]; if (validRow0) { Pair[${pairIdxVar} * d.rows + outRow0] = rw * ${s0Var}; } if (validRow1) { Pair[${pairIdxVar} * d.rows + outRow1] = rw * ${s1Var}; }`;

	const wgRedSteps: string[] = [];
	for (let s = lanes >> 1; s >= 2; s >>= 1) {
		wgRedSteps.push(`\tif (kLane < ${s}u) { shRed[redBase + kLane] += shRed[redBase + kLane + ${s}u]; }\n\tworkgroupBarrier();`);
	}

	const tileOpen = isDirect
		? `\tlet totalTiles = TileArgs[1];\n\tfor (var tileIdx = wg.y; tileIdx < totalTiles; tileIdx += nwgY) {\n\t\tlet tile = Tiles[tileIdx];\n\t\tlet expert = tile.expert;\n\t\tlet cnt = tile.count;\n\t\tif (cnt == 0u) { continue; }`
		: `\tlet tile = Tiles[wg.y];\n\tlet expert = tile.expert;\n\tlet cnt = tile.count;\n\tif (cnt == 0u) { return; }\n\t{`;

	const fallbackFn = /* wgsl */ `var<workgroup> shRed: array<f32, ${Q25_M2_WG_SIZE}>;

fn reduce_q25_m2_wg(val: f32, redBase: u32, kLane: u32) -> f32 {
	shRed[redBase + kLane] = val;
	workgroupBarrier();
${wgRedSteps.join("\n")}
	let out = shRed[redBase] + shRed[redBase + 1u];
	workgroupBarrier();
	return out;
}

fn run_q25_m2_wg(wg: vec3<u32>, lid: vec3<u32>${isDirect ? ", nwgY: u32" : ""}) {
	let kLane = lid.x;
	let grp = lid.y;
	let redBase = grp * ${lanes}u;
${rowSetup}
${tileOpen}
${rowIndices}
		let lim = min(cnt, 8u);
		for (var m = 0u; m < lim; m++) {
			let p_0 = tile_pair(tile, m);
			let xBase_0 = ${xBaseFor("p_0")};
			var a0_0 = 0.0;
			var a1_0 = 0.0;
${emitQ25M2InnerLoop(lanes, 1, decodeMode, compact19)}
			let s0 = reduce_q25_m2_wg(a0_0, redBase, kLane);
			let s1 = reduce_q25_m2_wg(a1_0, redBase, kLane);
			if (kLane == 0u) {
				let pairIdx = (p_0 >> 8u) * d.topK + (p_0 & 0xffu);
				${emitStore("s0", "s1", "pairIdx")}
			}
		}
	}
}`;

	const wgCall = `run_q25_m2_wg(wg, lid${isDirect ? ", nwg.y" : ""});`;
	const earlyIndirectGuard = isDirect ? "" : "\tif (wg.y >= d.numTiles) { return; }\n";
	if (!useSubgroups) {
		return /* wgsl */ `${q25F16Header(decodeMode)}${COMMON_Q25_KSTEP_WGSL}
${bindings}
${q25LutDeclWGSL(decodeMode)}
${fallbackFn}

@compute @workgroup_size(${lanes}, ${wgY}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${extraParam}) {
${earlyIndirectGuard}${lutInit}
	${wgCall}
}`;
	}

	const sgMasks = lanes === 8 ? [4, 2, 1] : [2, 1];
	const sgRed = (acc: string, outVar: string) =>
		`\t\t\tvar ${outVar} = ${acc}; ${sgMasks.map((k) => `${outVar} += subgroupShuffleXor(${outVar}, ${k}u);`).join(" ")}`;

	const emitFastSlice = (nTok: 1 | 2 | 3) => {
		const ms = range(nTok);
		const hdr = ms
			.map((m) => `\t\t\tlet p_${m} = tile.p0[${m}]; let xBase_${m} = ${xBaseFor(`p_${m}`)}; var a0_${m} = 0.0; var a1_${m} = 0.0;`)
			.join("\n");
		const stores = ms
			.map(
				(m) => `${sgRed(`a0_${m}`, `s0_${m}`)}
${sgRed(`a1_${m}`, `s1_${m}`)}
\t\t\tif (kLane == 0u) {
\t\t\t\tlet pairIdx = (p_${m} >> 8u) * d.topK + (p_${m} & 0xffu);
\t\t\t\t${emitStore(`s0_${m}`, `s1_${m}`, "pairIdx")}
\t\t\t}`,
			)
			.join("\n");
		return `\t\t{\n${hdr}\n${emitQ25M2InnerLoop(lanes, nTok, decodeMode, compact19)}\n${stores}\n\t\t}`;
	};

	return /* wgsl */ `${q25F16Header(decodeMode)}${Q25_SUBGROUP_DIRECTIVES}${COMMON_Q25_KSTEP_WGSL}
${bindings}
${q25LutDeclWGSL(decodeMode)}
${fallbackFn}

@compute @workgroup_size(${lanes}, ${wgY}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${Q25_SUBGROUP_PARAMETERS}${extraParam}) {
${earlyIndirectGuard}${lutInit}
	// Single uniform WGSL §15.5 partial-subgroup guard keeps the fast TILE_M=2 path zero-barrier per tile.
	if (sgSize < ${lanes}u || sgSize * sgCount != ${Q25_M2_WG_SIZE}u) {
		${wgCall}
		return;
	}
	${isDirect ? "let nwgY = nwg.y;" : ""}
	let subgroupIndex = sgId * sgSize + sgLane;
	let kLane = subgroupIndex & ${lanes - 1}u;
	let grp = subgroupIndex >> ${laneShift}u;
${rowSetup}
${tileOpen}
${rowIndices}
		if (cnt == 1u) {
${emitFastSlice(1)}
		} else {${tileM === 3 ? `
			if (cnt == 2u) {
${emitFastSlice(2)}
			} else {
${emitFastSlice(3)}
			}` : `
${emitFastSlice(2)}`}
		}
	}
}`;
}

/** Fast 64-thread 8-lane `TILE_M=2` Q25_G64 `gate_up` shader (requires `tile.count <= 2`; 10 KB WG SRAM LUT by default). */
export function q25M2GateUpWGSL(
	gateCap = 4.0,
	upCap = 25.0,
	useSubgroups = true,
	decodeMode: Q25KStepDecodeMode = "lut_f32",
	compact19: Q25CompactMode = false,
): string {
	return emitQ25M2Shader(true, false, useSubgroups, gateCap, upCap, decodeMode, 2, compact19);
}

/** Fast 64-thread 4-lane `TILE_M=2` Q25_G64 `down` shader (requires `tile.count <= 2`; 10 KB WG SRAM LUT by default). */
export function q25M2DownWGSL(useSubgroups = true, decodeMode: Q25KStepDecodeMode = "lut_f32", compact19: Q25CompactMode = false): string {
	return emitQ25M2Shader(false, false, useSubgroups, 4.0, 25.0, decodeMode, 2, compact19);
}

/** Direct grid-stride 64-thread 8-lane `TILE_M=2` Q25_G64 `gate_up` shader (reads `TileArgs[1]`, LUT seeded once/WG). */
export function q25M2GateUpDirectWGSL(
	gateCap = 4.0,
	upCap = 25.0,
	useSubgroups = true,
	decodeMode: Q25KStepDecodeMode = "lut_f32",
	compact19: Q25CompactMode = false,
): string {
	return emitQ25M2Shader(true, true, useSubgroups, gateCap, upCap, decodeMode, 2, compact19);
}

/** Direct grid-stride 64-thread 4-lane `TILE_M=2` Q25_G64 `down` shader (reads `TileArgs[1]`, LUT seeded once/WG). */
export function q25M2DownDirectWGSL(
	useSubgroups = true,
	decodeMode: Q25KStepDecodeMode = "lut_f32",
	compact19: Q25CompactMode = false,
): string {
	return emitQ25M2Shader(false, true, useSubgroups, 4.0, 25.0, decodeMode, 2, compact19);
}

/**
 * Opt-in `TILE_M=3` variants of the fast Q25 shaders (requires `tile.count <= 3`). Same bindings, dims and
 * per-token accumulation order as `TILE_M=2`; a tile of three verify rows reads each expert row once instead of twice.
 */
export const Q25_M3_TILE_M = 3;

export function q25M3GateUpWGSL(
	gateCap = 4.0,
	upCap = 25.0,
	useSubgroups = true,
	decodeMode: Q25KStepDecodeMode = "lut_f32",
	direct = false,
	compact19: Q25CompactMode = false,
): string {
	return emitQ25M2Shader(true, direct, useSubgroups, gateCap, upCap, decodeMode, 3, compact19);
}

export function q25M3DownWGSL(
	useSubgroups = true,
	decodeMode: Q25KStepDecodeMode = "lut_f32",
	direct = false,
	compact19: Q25CompactMode = false,
): string {
	return emitQ25M2Shader(false, direct, useSubgroups, 4.0, 25.0, decodeMode, 3, compact19);
}


// ------------------------------------------------------------------ 4b. Low-Register R=1 Sequential-Row Small-K / Verify Q25_G64 MoE (TILE_M=2/3)

export const Q25_SEQH_GU_LANES = 2;
export const Q25_SEQH_GU_WG_Y = 64;
export const Q25_SEQH_GU_WG_SIZE = Q25_SEQH_GU_LANES * Q25_SEQH_GU_WG_Y; // 128 threads, 64 gate/up rows/WG
export const Q25_SEQH_BN_GATEUP = Q25_SEQH_GU_WG_Y; // 64 -> wgX = 18 on I = 1152
export const Q25_SEQH_DN_LANES = 1;
export const Q25_SEQH_DN_WG_Y = 64;
export const Q25_SEQH_DN_WG_SIZE = Q25_SEQH_DN_LANES * Q25_SEQH_DN_WG_Y; // 64 threads, 64 hidden rows/WG (no reduction)
export const Q25_SEQH_BN_DOWN = Q25_SEQH_DN_WG_Y; // 64 -> wgX = 36 on H = 2304

export function q25SeqHGateUpWorkgroupsX(inter: number): number {
	boundedInt("inter", inter, 1, 65535 * Q25_SEQH_BN_GATEUP);
	const wgX = Math.ceil(inter / Q25_SEQH_BN_GATEUP);
	if (wgX > 65535) throw new RangeError(`q25SeqHGateUpWorkgroupsX (${wgX}) exceeds 65535`);
	return wgX;
}

export function q25SeqHDownWorkgroupsX(hidden: number): number {
	boundedInt("hidden", hidden, 1, 65535 * Q25_SEQH_BN_DOWN);
	const wgX = Math.ceil(hidden / Q25_SEQH_BN_DOWN);
	if (wgX > 65535) throw new RangeError(`q25SeqHDownWorkgroupsX (${wgX}) exceeds 65535`);
	return wgX;
}

/** Tight upper bound on `TILE_M=3` Q25 tiles for `(numTokens, topK, numExperts)` (always <= `maxQ25M2Tiles`). */
export function maxQ25M3Tiles(numTokens: number, topK: number, numExperts: number): number {
	boundedInt("numTokens", numTokens, 1, 0xffffff);
	boundedInt("topK", topK, 1, 255);
	boundedInt("numExperts", numExperts, 1, 128);
	const pairs = numTokens * topK;
	return pairs <= numExperts ? pairs : numExperts + Math.floor((pairs - numExperts) / 3);
}

/**
 * Single-workgroup GPU tile builder packing up to `TILE_M=3` token-slot pairs per `KStepExpertTile`.
 * Identical `PlanUniform`, `KStepExpertTile`, and binding layout to `Q3_BUILD_TILES_M2_WGSL`.
 */
export const Q25_BUILD_TILES_M3_WGSL = /* wgsl */ `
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
	let useShared = totalPairs <= 1024u;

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
	let nTiles = (cnt + 2u) / 3u;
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
	var buf0 = 0u;
	var buf1 = 0u;

	for (var i = 0u; i < totalPairs; i++) {
		var rid: u32;
		if (useShared) { rid = shIds[i]; } else { rid = RouteIds[i]; }
		if (rid == e) {
			let tok = i / d.topK;
			let slot = i - tok * d.topK;
			let packed = (tok << 8u) | slot;
			if (cur == 0u) {
				buf0 = packed;
				cur = 1u;
			} else if (cur == 1u) {
				buf1 = packed;
				cur = 2u;
			} else {
				Tiles[tileBase + tOff] = KStepExpertTile(
					e, 3u, 0u, 0u,
					vec4<u32>(buf0, buf1, packed, buf0),
					vec4<u32>(buf0, buf0, buf0, buf0),
				);
				tOff += 1u;
				cur = 0u;
			}
		}
	}
	if (cur == 1u) {
		Tiles[tileBase + tOff] = KStepExpertTile(
			e, 1u, 0u, 0u,
			vec4<u32>(buf0, buf0, buf0, buf0),
			vec4<u32>(buf0, buf0, buf0, buf0),
		);
	} else if (cur == 2u) {
		Tiles[tileBase + tOff] = KStepExpertTile(
			e, 2u, 0u, 0u,
			vec4<u32>(buf0, buf1, buf0, buf0),
			vec4<u32>(buf0, buf0, buf0, buf0),
		);
	}
}`;

function emitQ25SeqHRowLoop(
	rowVar: string,
	accPrefix: string,
	lanes: 1 | 2,
	nTok: 1 | 2 | 3,
	decodeMode: Q25KStepDecodeMode,
	compact19: Q25CompactMode,
): string {
	const quadFn = isQ25LutMode(decodeMode) ? "lut_quad5" : "decode_quad5";
	const ms = range(nTok);
	const loopHdr = lanes === 1
		? "for (var g = 0u; g < d.groupsPerRow; g += 1u)"
		: "for (var g = kLane; g < d.groupsPerRow; g += 2u)";
	const initGrp = ms.map((m) => `\t\t\tvar g_${m} = 0.0;`).join("\n");
	const emitQuad = (codeExpr: string, xOff: number) => {
		const dots = ms.map((m) => `g_${m} += dot(u, X[xBase_${m} + g16 + ${xOff}u]);`).join(" ");
		return `\t\t\t{ let u = ${quadFn}(${codeExpr}); ${dots} }`;
	};
	const accUpd = ms.map((m) => `\t\t\t${accPrefix}_${m} += sc * g_${m};`).join("\n");

	if (compact19) {
		const pairs = range(4)
			.map((w) => {
				const shLo = w * 6;
				const shHi = w * 6 + 3;
				return [
					`\t\t\t{ let pL = (w${w} & 0xffffu) | (((w4 >> ${shLo}u) & 7u) << 16u); let bL = (pL * 99u) >> 16u; let aL = pL - bL * 662u;`,
					`\t\t\t  let pH = (w${w} >> 16u) | (((w4 >> ${shHi}u) & 7u) << 16u); let bH = (pH * 99u) >> 16u; let aH = pH - bH * 662u;`,
					`\t${emitQuad("aL", w * 4)}`,
					`\t${emitQuad("bL", w * 4 + 1)}`,
					`\t${emitQuad("aH", w * 4 + 2)}`,
					`\t${emitQuad("bH", w * 4 + 3)} }`,
				].join("\n");
			})
			.join("\n");
		return /* wgsl */ `		${loopHdr} {
			let fg = ${rowVar} * d.groupsPerRow + g;
			let pBase = fg * 5u;
			let w0 = Packed[pBase]; let w1 = Packed[pBase + 1u]; let w2 = Packed[pBase + 2u]; let w3 = Packed[pBase + 3u]; let w4 = Packed[pBase + 4u];
${compact19 === "compact20" ? `			let pIdx = w4 >> 24u;
			let pp = unpack2x16float(Sc[expert * 128u + (pIdx >> 1u)]);
			let sc = select(pp.x, pp.y, (pIdx & 1u) != 0u);` : `			let scHi = (Sc[fg >> 2u] >> ((fg & 3u) * 8u)) & 0xffu;
			let sc = unpack2x16float((w4 >> 24u) | (scHi << 8u)).x;`}
			let g16 = g * 16u;
${initGrp}
${pairs}
${accUpd}
		}`;
	}

	const words = [
		emitQuad("w0 & 0x3ffu", 0),
		emitQuad("(w0 >> 10u) & 0x3ffu", 1),
		emitQuad("(w0 >> 20u) & 0x3ffu", 2),
		emitQuad("w1 & 0x3ffu", 3),
		emitQuad("(w1 >> 10u) & 0x3ffu", 4),
		emitQuad("(w1 >> 20u) & 0x3ffu", 5),
		emitQuad("w2 & 0x3ffu", 6),
		emitQuad("(w2 >> 10u) & 0x3ffu", 7),
		emitQuad("(w2 >> 20u) & 0x3ffu", 8),
		emitQuad("w3 & 0x3ffu", 9),
		emitQuad("(w3 >> 10u) & 0x3ffu", 10),
		emitQuad("(w3 >> 20u) & 0x3ffu", 11),
		emitQuad("w4 & 0x3ffu", 12),
		emitQuad("(w4 >> 10u) & 0x3ffu", 13),
		emitQuad("(w4 >> 20u) & 0x3ffu", 14),
		emitQuad("q15", 15),
	].join("\n");

	return /* wgsl */ `		${loopHdr} {
			let pBase = (${rowVar} * d.groupsPerRow + g) * 5u;
			let w0 = Packed[pBase]; let w1 = Packed[pBase + 1u]; let w2 = Packed[pBase + 2u]; let w3 = Packed[pBase + 3u]; let w4 = Packed[pBase + 4u];
			let scp = unpack2x16float(Sc[${rowVar} * d.scWordsPerRow + (g >> 1u)]);
			let sc = select(scp.x, scp.y, (g & 1u) != 0u);
			let q15 = (w0 >> 30u) | ((w1 >> 30u) << 2u) | ((w2 >> 30u) << 4u) | ((w3 >> 30u) << 6u) | ((w4 >> 30u) << 8u);
			let g16 = g * 16u;
${initGrp}
${words}
${accUpd}
		}`;
}

/**
 * Low-register `R=1` sequential-row `Q25_G64` `gate_up` shader (`@workgroup_size(2, 64, 1)`, 64 rows/WG,
 * `tile.count <= tileM`). Finishes `rowG` before `rowU` with hoisted `w0..w4` (`MLP=5`) and 1 decoded quad
 * live at a time to avoid register spills on 16-core Apple Metal-3 GPUs during small-K verify/prefill.
 */
export function q25SeqHGateUpWGSL(
	gateCap = 4.0,
	upCap = 25.0,
	useSubgroups = true,
	decodeMode: Q25KStepDecodeMode = "lut_f32",
	tileM: 2 | 3 = 3,
	direct = false,
	compact19: Q25CompactMode = false,
): string {
	assertValidQ25DecodeMode(decodeMode);
	assertValidQ25CompactMode(compact19);
	if (tileM !== 2 && tileM !== 3) {
		throw new RangeError(`q25SeqHGateUpWGSL tileM (${tileM}) must be 2 or 3`);
	}
	const extraParam = direct ? ", @builtin(num_workgroups) nwg: vec3<u32>" : "";
	const bindings = `@group(0) @binding(0) var<storage, read> Packed: array<u32>;
@group(0) @binding(1) var<storage, read> Sc: array<u32>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Mid: array<f32>;
@group(0) @binding(4) var<uniform> d: Q25KStepDims;
@group(0) @binding(5) var<storage, read> Tiles: array<KStepExpertTile>;${direct ? "\n@group(0) @binding(6) var<storage, read> TileArgs: array<u32>;" : ""}`;
	const lutInit = q25LutInitWGSL(decodeMode, Q25_SEQH_GU_LANES, Q25_SEQH_GU_WG_SIZE);
	const tileOpen = direct
		? `\tlet totalTiles = TileArgs[1];\n\tfor (var tileIdx = wg.y; tileIdx < totalTiles; tileIdx += nwgY) {\n\t\tlet tile = Tiles[tileIdx];\n\t\tlet expert = tile.expert;\n\t\tlet cnt = tile.count;\n\t\tif (cnt == 0u) { continue; }`
		: `\tlet tile = Tiles[wg.y];\n\tlet expert = tile.expert;\n\tlet cnt = tile.count;\n\tif (cnt == 0u) { return; }\n\t{`;

	const emitSlice = (nTok: 1 | 2 | 3, sg: boolean) => {
		const ms = range(nTok);
		const hdr = ms.map((m) => `\t\t\tlet p_${m} = tile.p0[${m}]; let xBase_${m} = (p_${m} >> 8u) * d.xRowVec4;`).join("\n");
		const initG = ms.map((m) => `\t\t\tvar aG_${m} = 0.0;`).join("\n");
		const redG = ms
			.map((m) =>
				sg
					? `\t\t\tlet sG_${m} = aG_${m} + subgroupShuffleXor(aG_${m}, 1u);`
					: `\t\t\tlet sG_${m} = reduce_q25_seqh_wg(aG_${m}, redBase, kLane);`,
			)
			.join("\n");
		const initU = ms.map((m) => `\t\t\tvar aU_${m} = 0.0;`).join("\n");
		const redU = ms
			.map((m) =>
				sg
					? `\t\t\tlet sU_${m} = aU_${m} + subgroupShuffleXor(aU_${m}, 1u);`
					: `\t\t\tlet sU_${m} = reduce_q25_seqh_wg(aU_${m}, redBase, kLane);`,
			)
			.join("\n");
		const stores = ms
			.map(
				(m) =>
					`\t\t\t\tlet pairIdx_${m} = (p_${m} >> 8u) * d.topK + (p_${m} & 0xffu); Mid[pairIdx_${m} * d.rows + outRow] = ${softcapExpr(`sG_${m}`, gateCap)} * sigmoid_safe(sG_${m}) * ${softcapExpr(`sU_${m}`, upCap)};`,
			)
			.join("\n");
		return `\t\t{\n${hdr}\n${initG}\n${emitQ25SeqHRowLoop("rowG", "aG", 2, nTok, decodeMode, compact19)}\n${redG}\n${initU}\n${emitQ25SeqHRowLoop("rowU", "aU", 2, nTok, decodeMode, compact19)}\n${redU}\n\t\t\tif (kLane == 0u && validRow) {\n${stores}\n\t\t\t}\n\t\t}`;
	};

	const fallbackFn = /* wgsl */ `var<workgroup> shRed: array<f32, ${Q25_SEQH_GU_WG_SIZE}>;

fn reduce_q25_seqh_wg(val: f32, redBase: u32, kLane: u32) -> f32 {
	shRed[redBase + kLane] = val;
	workgroupBarrier();
	let out = shRed[redBase] + shRed[redBase + 1u];
	workgroupBarrier();
	return out;
}

fn run_q25_seqh_gu_wg(wg: vec3<u32>, lid: vec3<u32>${direct ? ", nwgY: u32" : ""}) {
	let kLane = lid.x;
	let grp = lid.y;
	let redBase = grp * 2u;
	let outRow = wg.x * ${Q25_SEQH_BN_GATEUP}u + grp;
	let validRow = outRow < d.rows;
	let rClamped = min(outRow, d.rows - 1u);
${tileOpen}
		let rowG = expert * 2u * d.rows + 2u * rClamped;
		let rowU = rowG + 1u;
		let lim = min(cnt, 8u);
		for (var m = 0u; m < lim; m++) {
			let p_0 = tile_pair(tile, m);
			let xBase_0 = (p_0 >> 8u) * d.xRowVec4;
			var aG_0 = 0.0;
${emitQ25SeqHRowLoop("rowG", "aG", 2, 1, decodeMode, compact19)}
			let sG_0 = reduce_q25_seqh_wg(aG_0, redBase, kLane);
			var aU_0 = 0.0;
${emitQ25SeqHRowLoop("rowU", "aU", 2, 1, decodeMode, compact19)}
			let sU_0 = reduce_q25_seqh_wg(aU_0, redBase, kLane);
			if (kLane == 0u && validRow) {
				let pairIdx = (p_0 >> 8u) * d.topK + (p_0 & 0xffu);
				Mid[pairIdx * d.rows + outRow] = ${softcapExpr("sG_0", gateCap)} * sigmoid_safe(sG_0) * ${softcapExpr("sU_0", upCap)};
			}
		}
	}
}`;

	const wgCall = `run_q25_seqh_gu_wg(wg, lid${direct ? ", nwg.y" : ""});`;
	const earlyIndirectGuard = direct ? "" : "\tif (wg.y >= d.numTiles) { return; }\n";
	if (!useSubgroups) {
		return /* wgsl */ `${q25F16Header(decodeMode)}${COMMON_Q25_KSTEP_WGSL}
${bindings}
${q25LutDeclWGSL(decodeMode)}
${fallbackFn}

@compute @workgroup_size(${Q25_SEQH_GU_LANES}, ${Q25_SEQH_GU_WG_Y}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${extraParam}) {
${earlyIndirectGuard}${lutInit}
	${wgCall}
}`;
	}

	const dispatchBranches = tileM === 3
		? `\t\tif (cnt == 1u) {\n${emitSlice(1, true)}\n\t\t} else if (cnt == 2u) {\n${emitSlice(2, true)}\n\t\t} else {\n${emitSlice(3, true)}\n\t\t}`
		: `\t\tif (cnt == 1u) {\n${emitSlice(1, true)}\n\t\t} else {\n${emitSlice(2, true)}\n\t\t}`;

	return /* wgsl */ `${q25F16Header(decodeMode)}${Q25_SUBGROUP_DIRECTIVES}${COMMON_Q25_KSTEP_WGSL}
${bindings}
${q25LutDeclWGSL(decodeMode)}
${fallbackFn}

@compute @workgroup_size(${Q25_SEQH_GU_LANES}, ${Q25_SEQH_GU_WG_Y}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${Q25_SUBGROUP_PARAMETERS}${extraParam}) {
${earlyIndirectGuard}${lutInit}
	if (sgSize < 2u || sgSize * sgCount != ${Q25_SEQH_GU_WG_SIZE}u) {
		${wgCall}
		return;
	}
	${direct ? "let nwgY = nwg.y;" : ""}
	let subgroupIndex = sgId * sgSize + sgLane;
	let kLane = subgroupIndex & 1u;
	let grp = subgroupIndex >> 1u;
	let outRow = wg.x * ${Q25_SEQH_BN_GATEUP}u + grp;
	let validRow = outRow < d.rows;
	let rClamped = min(outRow, d.rows - 1u);
${tileOpen}
		let rowG = expert * 2u * d.rows + 2u * rClamped;
		let rowU = rowG + 1u;
${dispatchBranches}
	}
}`;
}

/**
 * Low-register `R=1, L=1` `Q25_G64` `down` shader (`@workgroup_size(1, 64, 1)`, 64 hidden rows/WG,
 * `tile.count <= tileM`). Each thread owns one complete output row with zero subgroup ops or per-tile
 * workgroup reduction barriers, running identically across Metal-3 and software WebGPU adapters.
 */
export function q25SeqHDownWGSL(
	decodeMode: Q25KStepDecodeMode = "lut_f32",
	tileM: 2 | 3 = 3,
	direct = false,
	compact19: Q25CompactMode = false,
): string {
	assertValidQ25DecodeMode(decodeMode);
	assertValidQ25CompactMode(compact19);
	if (tileM !== 2 && tileM !== 3) {
		throw new RangeError(`q25SeqHDownWGSL tileM (${tileM}) must be 2 or 3`);
	}
	const extraParam = direct ? ", @builtin(num_workgroups) nwg: vec3<u32>" : "";
	const bindings = `@group(0) @binding(0) var<storage, read> Packed: array<u32>;
@group(0) @binding(1) var<storage, read> Sc: array<u32>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Pair: array<f32>;
@group(0) @binding(4) var<uniform> d: Q25KStepDims;
@group(0) @binding(5) var<storage, read> Tiles: array<KStepExpertTile>;
@group(0) @binding(6) var<storage, read> RouteW: array<f32>;${direct ? "\n@group(0) @binding(7) var<storage, read> TileArgs: array<u32>;" : ""}`;
	const lutInit = q25LutInitWGSL(decodeMode, Q25_SEQH_DN_LANES, Q25_SEQH_DN_WG_SIZE);
	const earlyIndirectGuard = direct ? "" : "\tif (wg.y >= d.numTiles) { return; }\n";
	const tileOpen = direct
		? `\tlet totalTiles = TileArgs[1];\n\tfor (var tileIdx = wg.y; tileIdx < totalTiles; tileIdx += nwg.y) {\n\t\tlet tile = Tiles[tileIdx];\n\t\tlet expert = tile.expert;\n\t\tlet cnt = tile.count;\n\t\tif (cnt == 0u) { continue; }`
		: `\tlet tile = Tiles[wg.y];\n\tlet expert = tile.expert;\n\tlet cnt = tile.count;\n\tif (cnt == 0u) { return; }\n\t{`;

	const emitSlice = (nTok: 1 | 2 | 3) => {
		const ms = range(nTok);
		const hdr = ms
			.map((m) => `\t\t\tlet p_${m} = tile.p0[${m}]; let pairIdx_${m} = (p_${m} >> 8u) * d.topK + (p_${m} & 0xffu); let xBase_${m} = pairIdx_${m} * d.xRowVec4; var a_${m} = 0.0;`)
			.join("\n");
		const stores = ms
			.map((m) => `\t\t\t\tPair[pairIdx_${m} * d.rows + outRow] = RouteW[pairIdx_${m}] * a_${m};`)
			.join("\n");
		return `\t\t{\n${hdr}\n${emitQ25SeqHRowLoop("row0", "a", 1, nTok, decodeMode, compact19)}\n\t\t\tif (validRow) {\n${stores}\n\t\t\t}\n\t\t}`;
	};

	const dispatchBranches = tileM === 3
		? `\t\tif (cnt == 1u) {\n${emitSlice(1)}\n\t\t} else if (cnt == 2u) {\n${emitSlice(2)}\n\t\t} else {\n${emitSlice(3)}\n\t\t}`
		: `\t\tif (cnt == 1u) {\n${emitSlice(1)}\n\t\t} else {\n${emitSlice(2)}\n\t\t}`;

	return /* wgsl */ `${q25F16Header(decodeMode)}${COMMON_Q25_KSTEP_WGSL}
${bindings}
${q25LutDeclWGSL(decodeMode)}

@compute @workgroup_size(${Q25_SEQH_DN_LANES}, ${Q25_SEQH_DN_WG_Y}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${extraParam}) {
${earlyIndirectGuard}${lutInit}
	let outRow = wg.x * ${Q25_SEQH_BN_DOWN}u + lid.y;
	let validRow = outRow < d.rows;
	let rClamped = min(outRow, d.rows - 1u);
${tileOpen}
		let row0 = expert * d.rows + rClamped;
${dispatchBranches}
	}
}`;
}

export const Q25_M4_TILE_M = 4;
export const Q25_SEQH_F16_SHX_LANES = 2;
export const Q25_SEQH_F16_SHX_WG_Y = 64; // @workgroup_size(2, 64, 1) = 128 threads
export const Q25_SEQH_F16_SHX_WG_SIZE = Q25_SEQH_F16_SHX_LANES * Q25_SEQH_F16_SHX_WG_Y; // 128
export const Q25_SEQH_F16_SHX_BN = 64; // 64 (gate,up) pairs or 64 hidden rows/WG (matches q25SeqH*WorkgroupsX)

/** Tight upper bound on `TILE_M=4` Q25 tiles for `(numTokens, topK, numExperts)` (always <= `maxQ25M3Tiles`). */
export function maxQ25M4Tiles(numTokens: number, topK: number, numExperts: number): number {
	boundedInt("numTokens", numTokens, 1, 0xffffff);
	boundedInt("topK", topK, 1, 255);
	boundedInt("numExperts", numExperts, 1, 128);
	const pairs = numTokens * topK;
	if (pairs > 0x7fffffff) throw new RangeError("numTokens * topK exceeds safe planner bounds");
	return pairs <= numExperts ? pairs : numExperts + Math.floor((pairs - numExperts) / Q25_M4_TILE_M);
}

/**
 * Single-workgroup GPU tile builder packing up to `TILE_M=4` token-slot pairs per `KStepExpertTile`.
 * Identical `PlanUniform`, `KStepExpertTile`, and binding layout to `Q25_BUILD_TILES_M3_WGSL`.
 */
export const Q25_BUILD_TILES_M4_WGSL = /* wgsl */ `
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
	let useShared = totalPairs <= 1024u;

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
	let nTiles = (cnt + 3u) / 4u;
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
	var buf0 = 0u;
	var buf1 = 0u;
	var buf2 = 0u;

	for (var i = 0u; i < totalPairs; i++) {
		var rid: u32;
		if (useShared) { rid = shIds[i]; } else { rid = RouteIds[i]; }
		if (rid == e) {
			let tok = i / d.topK;
			let slot = i - tok * d.topK;
			let packed = (tok << 8u) | slot;
			if (cur == 0u) {
				buf0 = packed;
				cur = 1u;
			} else if (cur == 1u) {
				buf1 = packed;
				cur = 2u;
			} else if (cur == 2u) {
				buf2 = packed;
				cur = 3u;
			} else {
				Tiles[tileBase + tOff] = KStepExpertTile(
					e, 4u, 0u, 0u,
					vec4<u32>(buf0, buf1, buf2, packed),
					vec4<u32>(buf0, buf0, buf0, buf0),
				);
				tOff += 1u;
				cur = 0u;
			}
		}
	}
	if (cur == 1u) {
		Tiles[tileBase + tOff] = KStepExpertTile(
			e, 1u, 0u, 0u,
			vec4<u32>(buf0, buf0, buf0, buf0),
			vec4<u32>(buf0, buf0, buf0, buf0),
		);
	} else if (cur == 2u) {
		Tiles[tileBase + tOff] = KStepExpertTile(
			e, 2u, 0u, 0u,
			vec4<u32>(buf0, buf1, buf0, buf0),
			vec4<u32>(buf0, buf0, buf0, buf0),
		);
	} else if (cur == 3u) {
		Tiles[tileBase + tOff] = KStepExpertTile(
			e, 3u, 0u, 0u,
			vec4<u32>(buf0, buf1, buf2, buf0),
			vec4<u32>(buf0, buf0, buf0, buf0),
		);
	}
}`;

/**
 * Fixed-32-lane subgroup `TILE_M=3` / `TILE_M=4` expert tile planner (bit-exact drop-in for
 * `Q25_BUILD_TILES_M3_WGSL` / `Q25_BUILD_TILES_M4_WGSL`). Uses a single-pass `u64` (`maskLo`/`maskHi`) bitmask
 * when `totalPairs <= 64` (`W <= 8`, `topK <= 8`), an atomic histogram when `totalPairs > 64`, and a 1-barrier
 * `subgroupInclusiveAdd` prefix scan replacing the 14-barrier Hillis-Steele loop (with a WGSL §15.5 runtime
 * workgroup-scan fallback if a driver ever launches partial subgroups).
 */
function emitQ25BuildTilesSg32WGSL(tileM: 3 | 4): string {
	const tileDiv = tileM === 3 ? "(cnt + 2u) / 3u" : "(cnt + 3u) >> 2u";
	const bufDecls = tileM === 3 ? "var buf0 = 0u;\n\tvar buf1 = 0u;" : "var buf0 = 0u;\n\tvar buf1 = 0u;\n\tvar buf2 = 0u;";
	const emitPush = (indent: string) =>
		tileM === 3
			? `${indent}if (cur == 0u) {
${indent}\tbuf0 = packed;
${indent}\tcur = 1u;
${indent}} else if (cur == 1u) {
${indent}\tbuf1 = packed;
${indent}\tcur = 2u;
${indent}} else {
${indent}\tTiles[tileBase + tOff] = KStepExpertTile(
${indent}\t\te, 3u, 0u, 0u,
${indent}\t\tvec4<u32>(buf0, buf1, packed, buf0),
${indent}\t\tvec4<u32>(buf0, buf0, buf0, buf0),
${indent}\t);
${indent}\ttOff += 1u;
${indent}\tcur = 0u;
${indent}}`
			: `${indent}if (cur == 0u) {
${indent}\tbuf0 = packed;
${indent}\tcur = 1u;
${indent}} else if (cur == 1u) {
${indent}\tbuf1 = packed;
${indent}\tcur = 2u;
${indent}} else if (cur == 2u) {
${indent}\tbuf2 = packed;
${indent}\tcur = 3u;
${indent}} else {
${indent}\tTiles[tileBase + tOff] = KStepExpertTile(
${indent}\t\te, 4u, 0u, 0u,
${indent}\t\tvec4<u32>(buf0, buf1, buf2, packed),
${indent}\t\tvec4<u32>(buf0, buf0, buf0, buf0),
${indent}\t);
${indent}\ttOff += 1u;
${indent}\tcur = 0u;
${indent}}`;
	const emitTail =
		tileM === 3
			? `\tif (cur == 1u) {
\t\tTiles[tileBase + tOff] = KStepExpertTile(
\t\t\te, 1u, 0u, 0u,
\t\t\tvec4<u32>(buf0, buf0, buf0, buf0),
\t\t\tvec4<u32>(buf0, buf0, buf0, buf0),
\t\t);
\t} else if (cur == 2u) {
\t\tTiles[tileBase + tOff] = KStepExpertTile(
\t\t\te, 2u, 0u, 0u,
\t\t\tvec4<u32>(buf0, buf1, buf0, buf0),
\t\t\tvec4<u32>(buf0, buf0, buf0, buf0),
\t\t);
\t}`
			: `\tif (cur == 1u) {
\t\tTiles[tileBase + tOff] = KStepExpertTile(
\t\t\te, 1u, 0u, 0u,
\t\t\tvec4<u32>(buf0, buf0, buf0, buf0),
\t\t\tvec4<u32>(buf0, buf0, buf0, buf0),
\t\t);
\t} else if (cur == 2u) {
\t\tTiles[tileBase + tOff] = KStepExpertTile(
\t\t\te, 2u, 0u, 0u,
\t\t\tvec4<u32>(buf0, buf1, buf0, buf0),
\t\t\tvec4<u32>(buf0, buf0, buf0, buf0),
\t\t);
\t} else if (cur == 3u) {
\t\tTiles[tileBase + tOff] = KStepExpertTile(
\t\t\te, 3u, 0u, 0u,
\t\t\tvec4<u32>(buf0, buf1, buf2, buf0),
\t\t\tvec4<u32>(buf0, buf0, buf0, buf0),
\t\t);
\t}`;
	return /* wgsl */ `enable subgroups;
requires subgroup_id;
diagnostic(off, subgroup_uniformity);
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
var<workgroup> shCnt: array<atomic<u32>, 128>;
var<workgroup> shSgTotals: array<u32, 4>;
var<workgroup> shScan: array<u32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_id) sgId: u32,
	@builtin(subgroup_invocation_id) sgLane: u32,
	@builtin(subgroup_size) sgSize: u32,
	@builtin(num_subgroups) sgCount: u32,
) {
	let fullSg32 = sgSize == 32u && sgCount == 4u;
	let e = select(lid.x, sgId * 32u + sgLane, fullSg32);
	let totalPairs = d.numTokens * d.topK;
	let useMask = totalPairs <= 64u;
	let useShared = totalPairs <= 1024u;

	var cnt = 0u;
	var maskLo = 0u;
	var maskHi = 0u;
	if (useMask) {
		if (e < totalPairs) { shIds[e] = RouteIds[e]; }
		workgroupBarrier();
		if (e < d.numExperts) {
			let loEnd = min(totalPairs, 32u);
			for (var i = 0u; i < loEnd; i++) {
				if (shIds[i] == e) { maskLo |= (1u << i); }
			}
			for (var i = 32u; i < totalPairs; i++) {
				if (shIds[i] == e) { maskHi |= (1u << (i - 32u)); }
			}
			cnt = countOneBits(maskLo) + countOneBits(maskHi);
		}
	} else {
		atomicStore(&shCnt[e], 0u);
		workgroupBarrier();
		for (var i = e; i < totalPairs; i += 128u) {
			let rid = RouteIds[i];
			if (useShared) { shIds[i] = rid; }
			if (rid < d.numExperts && rid < 128u) { atomicAdd(&shCnt[rid], 1u); }
		}
		workgroupBarrier();
		if (e < d.numExperts) { cnt = atomicLoad(&shCnt[e]); }
	}

	let nTiles = ${tileDiv};
	var tileEnd = 0u;
	if (fullSg32) {
		let sgInc = subgroupInclusiveAdd(nTiles);
		if (sgLane == 31u) { shSgTotals[sgId] = sgInc; }
		workgroupBarrier();
		var sgOff = 0u;
		if (sgId > 0u) { sgOff += shSgTotals[0]; }
		if (sgId > 1u) { sgOff += shSgTotals[1]; }
		if (sgId > 2u) { sgOff += shSgTotals[2]; }
		tileEnd = sgOff + sgInc;
	} else {
		shScan[e] = nTiles;
		workgroupBarrier();
		for (var offset = 1u; offset < 128u; offset <<= 1u) {
			var addVal = 0u;
			if (e >= offset) { addVal = shScan[e - offset]; }
			workgroupBarrier();
			shScan[e] = shScan[e] + addVal;
			workgroupBarrier();
		}
		tileEnd = shScan[e];
	}
	let tileBase = tileEnd - nTiles;
	if (e == 127u) {
		IndirectGateUp[0] = d.gateUpWgX;
		IndirectGateUp[1] = tileEnd;
		IndirectGateUp[2] = 1u;
		IndirectDown[0] = d.downWgX;
		IndirectDown[1] = tileEnd;
		IndirectDown[2] = 1u;
	}

	if (cnt == 0u || e >= d.numExperts) { return; }

	var tOff = 0u;
	var cur = 0u;
	${bufDecls}
	if (useMask) {
		var m = maskLo;
		while (m != 0u) {
			let i = countTrailingZeros(m);
			m &= m - 1u;
			let tok = i / d.topK;
			let packed = (tok << 8u) | (i - tok * d.topK);
${emitPush("\t\t\t")}
		}
		m = maskHi;
		while (m != 0u) {
			let i = 32u + countTrailingZeros(m);
			m &= m - 1u;
			let tok = i / d.topK;
			let packed = (tok << 8u) | (i - tok * d.topK);
${emitPush("\t\t\t")}
		}
	} else {
		for (var i = 0u; i < totalPairs; i++) {
			var rid: u32;
			if (useShared) { rid = shIds[i]; } else { rid = RouteIds[i]; }
			if (rid == e) {
				let tok = i / d.topK;
				let packed = (tok << 8u) | (i - tok * d.topK);
${emitPush("\t\t\t\t")}
			}
		}
	}
${emitTail}
}`;
}

export const Q25_BUILD_TILES_M3_SG32_WGSL = emitQ25BuildTilesSg32WGSL(3);
export const Q25_BUILD_TILES_M4_SG32_WGSL = emitQ25BuildTilesSg32WGSL(4);

function assertValidQ25SeqHF16ShXCap(name: string, cap: number): void {
	if (typeof cap !== "number" || !Number.isFinite(cap) || cap < 0) {
		throw new RangeError(`q25SeqHF16ShX ${name} (${cap}) must be finite and >= 0`);
	}
	if (cap === 0) return;
	const f32 = Math.fround(cap);
	if (!Number.isFinite(f32)) {
		throw new RangeError(`q25SeqHF16ShX ${name} (${cap}) overflows f32`);
	}
	if (Number(cap.toFixed(6)) === 0) {
		throw new RangeError(`q25SeqHF16ShX ${name} (${cap}) rounds to 0.000000 in WGSL`);
	}
}

function emitQ25SeqHF16ShXM4WGSL(
	isGateUp: boolean,
	gateCap: number,
	upCap: number,
	useSubgroups: boolean,
	direct: boolean,
	compact19: Q25CompactMode,
): string {
	assertValidQ25CompactMode(compact19);
	assertValidQ25SeqHF16ShXCap("gateCap", gateCap);
	assertValidQ25SeqHF16ShXCap("upCap", upCap);
	if (typeof useSubgroups !== "boolean") {
		throw new RangeError("q25SeqHF16ShX useSubgroups must be boolean");
	}
	if (typeof direct !== "boolean") {
		throw new RangeError("q25SeqHF16ShX direct must be boolean");
	}
	const isCompact20 = compact19 === "compact20";

	const xBaseSelectExpr = (nTok: number): string => {
		if (nTok === 1) return "xBase_0";
		if (nTok === 2) return "select(xBase_0, xBase_1, tm == 1u)";
		if (nTok === 3) return "select(select(xBase_0, xBase_1, tm == 1u), xBase_2, tm == 2u)";
		return "select(select(xBase_0, xBase_1, tm == 1u), select(xBase_2, xBase_3, tm == 3u), tm >= 2u)";
	};

	const emitLoop = (rowVar: string, accPfx: string, nTok: number) => {
		const ms = range(nTok);
		const initG = ms.map((m) => `\t\t\t\t\tvar g_${m} = 0.0;`).join("\n");
		const upd = ms.map((m) => `\t\t\t\t\t${accPfx}_${m} += scMax * g_${m};`).join("\n");
		const quad = (expr: string, q: number) => {
			const dots = ms.map((m) => `g_${m} += dot(wv, shX[${m * 32}u + kOff + ${q}u]);`).join(" ");
			return `\t\t\t\t\t{ let wv = vec4<f32>(lm5QuadF16[min(${expr}, 624u)]); ${dots} }`;
		};
		let decodeBody: string;
		if (compact19) {
			const pairs = range(4)
				.map((w) => {
					const shLo = w * 6;
					const shHi = w * 6 + 3;
					return [
						`\t\t\t\t\t{ let pL = (w${w} & 0xffffu) | (((w4 >> ${shLo}u) & 7u) << 16u); let bL = (pL * 99u) >> 16u; let aL = pL - bL * 662u;`,
						`\t\t\t\t\t  let pH = (w${w} >> 16u) | (((w4 >> ${shHi}u) & 7u) << 16u); let bH = (pH * 99u) >> 16u; let aH = pH - bH * 662u;`,
						quad("aL", w * 4),
						quad("bL", w * 4 + 1),
						quad("aH", w * 4 + 2),
						quad("bH", w * 4 + 3) + " }",
					].join("\n");
				})
				.join("\n");
			const scExpr =
				isCompact20
					? `let pIdx = w4 >> 24u; let pp = unpack2x16float(shSc[pIdx >> 1u]); let scMax = select(pp.x, pp.y, (pIdx & 1u) != 0u) * 1.724148;`
					: `let scHi = (Sc[fg >> 2u] >> ((fg & 3u) * 8u)) & 0xffu; let scMax = unpack2x16float((w4 >> 24u) | (scHi << 8u)).x * 1.724148;`;
			decodeBody = `\t\t\t\t\tlet fg = ${rowVar} * d.groupsPerRow + g;
\t\t\t\t\tlet pBase = fg * 5u;
\t\t\t\t\tlet w0 = Packed[pBase]; let w1 = Packed[pBase + 1u]; let w2 = Packed[pBase + 2u]; let w3 = Packed[pBase + 3u]; let w4 = Packed[pBase + 4u];
\t\t\t\t\t${scExpr}
${initG}
${pairs}
${upd}`;
		} else {
			const words = [
				quad("w0 & 0x3ffu", 0),
				quad("(w0 >> 10u) & 0x3ffu", 1),
				quad("(w0 >> 20u) & 0x3ffu", 2),
				quad("w1 & 0x3ffu", 3),
				quad("(w1 >> 10u) & 0x3ffu", 4),
				quad("(w1 >> 20u) & 0x3ffu", 5),
				quad("w2 & 0x3ffu", 6),
				quad("(w2 >> 10u) & 0x3ffu", 7),
				quad("(w2 >> 20u) & 0x3ffu", 8),
				quad("w3 & 0x3ffu", 9),
				quad("(w3 >> 10u) & 0x3ffu", 10),
				quad("(w3 >> 20u) & 0x3ffu", 11),
				quad("w4 & 0x3ffu", 12),
				quad("(w4 >> 10u) & 0x3ffu", 13),
				quad("(w4 >> 20u) & 0x3ffu", 14),
				quad("q15", 15),
			].join("\n");
			decodeBody = `\t\t\t\t\tlet pBase = (${rowVar} * d.groupsPerRow + g) * 5u;
\t\t\t\t\tlet w0 = Packed[pBase]; let w1 = Packed[pBase + 1u]; let w2 = Packed[pBase + 2u]; let w3 = Packed[pBase + 3u]; let w4 = Packed[pBase + 4u];
\t\t\t\t\tlet scp = unpack2x16float(Sc[${rowVar} * d.scWordsPerRow + (g >> 1u)]);
\t\t\t\t\tlet scMax = select(scp.x, scp.y, (g & 1u) != 0u) * 1.724148;
\t\t\t\t\tlet q15 = (w0 >> 30u) | ((w1 >> 30u) << 2u) | ((w2 >> 30u) << 4u) | ((w3 >> 30u) << 6u) | ((w4 >> 30u) << 8u);
${initG}
${words}
${upd}`;
		}
		const loadTotal = nTok * 32;
		const loadX =
			nTok === 1
				? `\t\t\t\tif (tid < 32u) {
\t\t\t\t\tlet tk = tid;
\t\t\t\t\tif (gg + (tk >> 4u) < d.groupsPerRow) {
\t\t\t\t\t\tshX[tid] = clamp(X[xBase_0 + gg * 16u + tk], vec4<f32>(-65504.0), vec4<f32>(65504.0));
\t\t\t\t\t}
\t\t\t\t}`
				: `\t\t\t\tif (tid < ${loadTotal}u) {
\t\t\t\t\tlet tm = tid >> 5u;
\t\t\t\t\tlet tk = tid & 31u;
\t\t\t\t\tlet xb = ${xBaseSelectExpr(nTok)};
\t\t\t\t\tif (gg + (tk >> 4u) < d.groupsPerRow) {
\t\t\t\t\t\tshX[tid] = clamp(X[xb + gg * 16u + tk], vec4<f32>(-65504.0), vec4<f32>(65504.0));
\t\t\t\t\t}
\t\t\t\t}`;
		return `\t\t\tfor (var gg = 0u; gg < d.groupsPerRow; gg += 2u) {
${loadX}
\t\t\t\tworkgroupBarrier();
\t\t\t\tlet g = gg + kLane;
\t\t\t\tif (g < d.groupsPerRow) {
${decodeBody}
\t\t\t\t}
\t\t\t\tworkgroupBarrier();
\t\t\t}`;
	};

	const emitRed = (accVar: string, outVar: string) =>
		useSubgroups
			? `\t\t\tvar ${outVar}: f32;
\t\t\tif (fullSg) {
\t\t\t\t${outVar} = ${accVar} + subgroupShuffleXor(${accVar}, 1u);
\t\t\t} else {
\t\t\t\t${outVar} = reduce_q25_seqh_f16shx_wg(${accVar}, tid, grp);
\t\t\t}`
			: `\t\t\tlet ${outVar} = reduce_q25_seqh_f16shx_wg(${accVar}, tid, grp);`;

	const emitSlice = (nTok: number) => {
		const ms = range(nTok);
		const hdr = isGateUp
			? ms.map((m) => `\t\t\tlet p_${m} = tile.p0[${m}]; let xBase_${m} = (p_${m} >> 8u) * d.xRowVec4;`).join("\n")
			: ms.map((m) => `\t\t\tlet p_${m} = tile.p0[${m}]; let pairIdx_${m} = (p_${m} >> 8u) * d.topK + (p_${m} & 0xffu); let xBase_${m} = pairIdx_${m} * d.xRowVec4;`).join("\n");
		const kOffDecl = `\t\t\tlet kOff = kLane * 16u;`;
		if (isGateUp) {
			const initG = ms.map((m) => `\t\t\tvar aG_${m} = 0.0;`).join("\n");
			const redG = ms.map((m) => emitRed(`aG_${m}`, `sG_${m}`)).join("\n");
			const initU = ms.map((m) => `\t\t\tvar aU_${m} = 0.0;`).join("\n");
			const redU = ms.map((m) => emitRed(`aU_${m}`, `sU_${m}`)).join("\n");
			const stores = ms
				.map(
					(m) =>
						`\t\t\t\tlet pairIdx_${m} = (p_${m} >> 8u) * d.topK + (p_${m} & 0xffu); Mid[pairIdx_${m} * d.rows + outRow] = ${softcapExpr(`sG_${m}`, gateCap)} * sigmoid_safe(sG_${m}) * ${softcapExpr(`sU_${m}`, upCap)};`,
				)
				.join("\n");
			const restoreShSc = isCompact20
				? useSubgroups
					? `\n\t\t\tif (!fullSg) {\n\t\t\t\tshSc[tid] = Sc[expert * 128u + tid];\n\t\t\t\tworkgroupBarrier();\n\t\t\t}`
					: `\n\t\t\tshSc[tid] = Sc[expert * 128u + tid];\n\t\t\tworkgroupBarrier();`
				: "";
			return `\t\t{\n${hdr}\n${kOffDecl}\n${initG}\n${emitLoop("rowG", "aG", nTok)}\n${redG}${restoreShSc}\n${initU}\n${emitLoop("rowU", "aU", nTok)}\n${redU}\n\t\t\tif (kLane == 0u && validRow) {\n${stores}\n\t\t\t}\n\t\t}`;
		}
		const initA = ms.map((m) => `\t\t\tvar a_${m} = 0.0;`).join("\n");
		const reds = ms.map((m) => emitRed(`a_${m}`, `s_${m}`)).join("\n");
		const stores = ms.map((m) => `\t\t\t\tPair[pairIdx_${m} * d.rows + outRow] = RouteW[pairIdx_${m}] * s_${m};`).join("\n");
		return `\t\t{\n${hdr}\n${kOffDecl}\n${initA}\n${emitLoop("row0", "a", nTok)}\n${reds}\n\t\t\tif (kLane == 0u && validRow) {\n${stores}\n\t\t\t}\n\t\t}`;
	};

	const extraParam = direct ? ", @builtin(num_workgroups) nwg: vec3<u32>" : "";
	const bindings = isGateUp
		? `@group(0) @binding(0) var<storage, read> Packed: array<u32>;
@group(0) @binding(1) var<storage, read> Sc: array<u32>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Mid: array<f32>;
@group(0) @binding(4) var<uniform> d: Q25KStepDims;
@group(0) @binding(5) var<storage, read> Tiles: array<KStepExpertTile>;${direct ? "\n@group(0) @binding(6) var<storage, read> TileArgs: array<u32>;" : ""}`
		: `@group(0) @binding(0) var<storage, read> Packed: array<u32>;
@group(0) @binding(1) var<storage, read> Sc: array<u32>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Pair: array<f32>;
@group(0) @binding(4) var<uniform> d: Q25KStepDims;
@group(0) @binding(5) var<storage, read> Tiles: array<KStepExpertTile>;
@group(0) @binding(6) var<storage, read> RouteW: array<f32>;${direct ? "\n@group(0) @binding(7) var<storage, read> TileArgs: array<u32>;" : ""}`;
	const earlyGuard = direct
		? "\tif (d.rows == 0u) { return; }"
		: "\tif (d.rows == 0u || wg.y >= d.numTiles) { return; }";
	const loadShSc = isCompact20 ? `\n\t\tshSc[tid] = Sc[expert * 128u + tid];\n\t\tworkgroupBarrier();` : "";
	const tileOpen = direct
		? `\tlet totalTiles = TileArgs[1];\n\tfor (var tileIdx = wg.y; tileIdx < totalTiles; tileIdx += nwg.y) {\n\t\tlet tile = Tiles[tileIdx];\n\t\tlet expert = tile.expert;\n\t\tlet cnt = tile.count;\n\t\tif (cnt == 0u) { continue; }${loadShSc}`
		: `\tlet tile = Tiles[wg.y];\n\tlet expert = tile.expert;\n\tlet cnt = tile.count;\n\tif (cnt == 0u) { return; }\n\t{${loadShSc}`;
	const branches = `\t\tif (cnt == 1u) {\n${emitSlice(1)}\n\t\t} else if (cnt == 2u) {\n${emitSlice(2)}\n\t\t} else if (cnt == 3u) {\n${emitSlice(3)}\n\t\t} else {\n${emitSlice(4)}\n\t\t}`;
	const redScratchDecl = isCompact20
		? `var<workgroup> shSc: array<u32, ${Q25_SEQH_F16_SHX_WG_SIZE}>;`
		: `var<workgroup> shRed: array<f32, ${Q25_SEQH_F16_SHX_WG_SIZE}>;`;
	const reduceWgFn = isCompact20
		? `fn reduce_q25_seqh_f16shx_wg(val: f32, tid: u32, grp: u32) -> f32 {\n\tshSc[tid] = bitcast<u32>(val);\n\tworkgroupBarrier();\n\tlet out = bitcast<f32>(shSc[grp * 2u]) + bitcast<f32>(shSc[grp * 2u + 1u]);\n\tworkgroupBarrier();\n\treturn out;\n}`
		: `fn reduce_q25_seqh_f16shx_wg(val: f32, tid: u32, grp: u32) -> f32 {\n\tshRed[tid] = val;\n\tworkgroupBarrier();\n\tlet out = shRed[grp * 2u] + shRed[grp * 2u + 1u];\n\tworkgroupBarrier();\n\treturn out;\n}`;
	const tidSetup = useSubgroups
		? `\tlet fullSg = sgSize >= 2u && (sgSize & (sgSize - 1u)) == 0u && sgSize * sgCount == ${Q25_SEQH_F16_SHX_WG_SIZE}u;
\tlet tid = select(lid.y * 2u + lid.x, sgId * sgSize + sgLane, fullSg);`
		: `\tlet tid = lid.y * 2u + lid.x;`;

	return /* wgsl */ `enable f16;
${useSubgroups ? Q25_SUBGROUP_DIRECTIVES : ""}${COMMON_Q25_KSTEP_WGSL}
${bindings}
var<workgroup> lm5QuadF16: array<vec4<f16>, 625>;
var<workgroup> shX: array<vec4<f32>, 128>;
${redScratchDecl}

${reduceWgFn}

@compute @workgroup_size(${Q25_SEQH_F16_SHX_LANES}, ${Q25_SEQH_F16_SHX_WG_Y}, 1)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>${useSubgroups ? Q25_SUBGROUP_PARAMETERS : ""}${extraParam}
) {
${earlyGuard}
${tidSetup}
	for (var idx = tid; idx < 625u; idx += ${Q25_SEQH_F16_SHX_WG_SIZE}u) {
		lm5QuadF16[idx] = vec4<f16>(decode_quad5(idx) * (1.0 / 1.724148));
	}
	workgroupBarrier();
	let kLane = tid & 1u;
	let grp = tid >> 1u;
	let outRow = wg.x * ${Q25_SEQH_F16_SHX_BN}u + grp;
	let validRow = outRow < d.rows;
	let rClamped = min(outRow, d.rows - 1u);
${tileOpen}
		${isGateUp ? "let rowG = expert * 2u * d.rows + 2u * rClamped;\n\t\tlet rowU = rowG + 1u;" : "let row0 = expert * d.rows + rClamped;"}
${branches}
	}
}`;
}

/**
 * Opt-in `lm5QuadF16` shared-`X` `TILE_M=4` (`L=2, wgY=64`, 64 rows/WG) `Q25_G64` `gate_up` shader.
 * Normalizes the 5 KB `lm5QuadF16` LUT by `Q25_LM5_MAX` (`1.724148`) so `+/-1.724148` and `0` are exact in
 * `f16`, and accumulates against `vec4<f32>` shared `X` in FP32 (`~1e-4` relL2 vs `lut_f32`, zero f16
 * overflow for all finite inputs). Supports shipped, `compact19`, and `compact20` (preloading the 512 B
 * per-expert scale palette into `shSc[128]` and aliasing fallback reduction scratch into `shSc` at 7,560 B
 * total workgroup SRAM) plus indirect/direct.
 */
export function q25SeqHF16ShXGateUpWGSL(
	gateCap = 4.0,
	upCap = 25.0,
	useSubgroups = false,
	direct = false,
	compact19: Q25CompactMode = false,
): string {
	return emitQ25SeqHF16ShXM4WGSL(true, gateCap, upCap, useSubgroups, direct, compact19);
}

/**
 * Opt-in `lm5QuadF16` shared-`X` `TILE_M=4` (`L=2, wgY=64`, 64 rows/WG) `Q25_G64` `down` shader.
 * Supports shipped, `compact19`, and `compact20` layouts plus indirect/direct dispatch.
 */
export function q25SeqHF16ShXDownWGSL(
	useSubgroups = false,
	direct = false,
	compact19: Q25CompactMode = false,
): string {
	return emitQ25SeqHF16ShXM4WGSL(false, 4.0, 25.0, useSubgroups, direct, compact19);
}

function emitQ25SeqHF16ShXM2WGSL(
	isGateUp: boolean,
	gateCap: number,
	upCap: number,
	useSubgroups: boolean,
	direct: boolean,
	compact19: Q25CompactMode,
): string {
	assertValidQ25CompactMode(compact19);
	assertValidQ25SeqHF16ShXCap("gateCap", gateCap);
	assertValidQ25SeqHF16ShXCap("upCap", upCap);
	if (typeof useSubgroups !== "boolean") {
		throw new RangeError("q25SeqHM2F16ShX useSubgroups must be boolean");
	}
	if (typeof direct !== "boolean") {
		throw new RangeError("q25SeqHM2F16ShX direct must be boolean");
	}
	const isCompact20 = compact19 === "compact20";

	const emitLoop = (rowVar: string, accPfx: string, nTok: number) => {
		const ms = range(nTok);
		const gStep = nTok === 1 ? 8 : 4;
		const mStride = gStep * 16;
		const initG = ms.map((m) => `\t\t\t\t\tvar g_${m} = 0.0;`).join("\n");
		const upd = ms.map((m) => `\t\t\t\t\t${accPfx}_${m} += scMax * g_${m};`).join("\n");
		const quad = (expr: string, q: number) => {
			const dots = ms.map((m) => `g_${m} += dot(wv, vec4<f32>(shX[${m * mStride}u + kOff + ${q}u]));`).join(" ");
			return `\t\t\t\t\t{ let wv = vec4<f32>(lm5QuadF16[min(${expr}, 624u)]); ${dots} }`;
		};
		let decodeBody: string;
		if (compact19) {
			const pairs = range(4)
				.map((w) => {
					const shLo = w * 6;
					const shHi = w * 6 + 3;
					return [
						`\t\t\t\t\t{ let pL = (w${w} & 0xffffu) | (((w4 >> ${shLo}u) & 7u) << 16u); let bL = (pL * 99u) >> 16u; let aL = pL - bL * 662u;`,
						`\t\t\t\t\t  let pH = (w${w} >> 16u) | (((w4 >> ${shHi}u) & 7u) << 16u); let bH = (pH * 99u) >> 16u; let aH = pH - bH * 662u;`,
						quad("aL", w * 4),
						quad("bL", w * 4 + 1),
						quad("aH", w * 4 + 2),
						quad("bH", w * 4 + 3) + " }",
					].join("\n");
				})
				.join("\n");
			const scExpr =
				isCompact20
					? `let pIdx = w4 >> 24u; let pp = unpack2x16float(shSc[pIdx >> 1u]); let scMax = select(pp.x, pp.y, (pIdx & 1u) != 0u) * 1.724148;`
					: `let scHi = (Sc[fg >> 2u] >> ((fg & 3u) * 8u)) & 0xffu; let scMax = unpack2x16float((w4 >> 24u) | (scHi << 8u)).x * 1.724148;`;
			decodeBody = `\t\t\t\t\tlet fg = ${rowVar} * d.groupsPerRow + g;
\t\t\t\t\tlet pBase = fg * 5u;
\t\t\t\t\tlet w0 = Packed[pBase]; let w1 = Packed[pBase + 1u]; let w2 = Packed[pBase + 2u]; let w3 = Packed[pBase + 3u]; let w4 = Packed[pBase + 4u];
\t\t\t\t\t${scExpr}
${initG}
${pairs}
${upd}`;
		} else {
			const words = [
				quad("w0 & 0x3ffu", 0),
				quad("(w0 >> 10u) & 0x3ffu", 1),
				quad("(w0 >> 20u) & 0x3ffu", 2),
				quad("w1 & 0x3ffu", 3),
				quad("(w1 >> 10u) & 0x3ffu", 4),
				quad("(w1 >> 20u) & 0x3ffu", 5),
				quad("w2 & 0x3ffu", 6),
				quad("(w2 >> 10u) & 0x3ffu", 7),
				quad("(w2 >> 20u) & 0x3ffu", 8),
				quad("w3 & 0x3ffu", 9),
				quad("(w3 >> 10u) & 0x3ffu", 10),
				quad("(w3 >> 20u) & 0x3ffu", 11),
				quad("w4 & 0x3ffu", 12),
				quad("(w4 >> 10u) & 0x3ffu", 13),
				quad("(w4 >> 20u) & 0x3ffu", 14),
				quad("q15", 15),
			].join("\n");
			decodeBody = `\t\t\t\t\tlet pBase = (${rowVar} * d.groupsPerRow + g) * 5u;
\t\t\t\t\tlet w0 = Packed[pBase]; let w1 = Packed[pBase + 1u]; let w2 = Packed[pBase + 2u]; let w3 = Packed[pBase + 3u]; let w4 = Packed[pBase + 4u];
\t\t\t\t\tlet scp = unpack2x16float(Sc[${rowVar} * d.scWordsPerRow + (g >> 1u)]);
\t\t\t\t\tlet scMax = select(scp.x, scp.y, (g & 1u) != 0u) * 1.724148;
\t\t\t\t\tlet q15 = (w0 >> 30u) | ((w1 >> 30u) << 2u) | ((w2 >> 30u) << 4u) | ((w3 >> 30u) << 6u) | ((w4 >> 30u) << 8u);
${initG}
${words}
${upd}`;
		}
		const loadX =
			nTok === 1
				? `\t\t\t\tif (gg + (tid >> 4u) < d.groupsPerRow) {
\t\t\t\t\tshX[tid] = vec4<f16>(clamp(X[xBase_0 + gg * 16u + tid], vec4<f32>(-65504.0), vec4<f32>(65504.0)));
\t\t\t\t}`
				: `\t\t\t\tlet tm = tid >> 6u;
\t\t\t\tlet tk = tid & 63u;
\t\t\t\tlet xb = select(xBase_0, xBase_1, tm != 0u);
\t\t\t\tif (gg + (tk >> 4u) < d.groupsPerRow) {
\t\t\t\t\tshX[tid] = vec4<f16>(clamp(X[xb + gg * 16u + tk], vec4<f32>(-65504.0), vec4<f32>(65504.0)));
\t\t\t\t}`;
		return `\t\t\tfor (var gg = 0u; gg < d.groupsPerRow; gg += ${gStep}u) {
${loadX}
\t\t\t\tworkgroupBarrier();
\t\t\t\tfor (var sub = 0u; sub < ${gStep}u; sub += 2u) {
\t\t\t\t\tlet g = gg + sub + kLane;
\t\t\t\t\tif (g < d.groupsPerRow) {
\t\t\t\t\t\tlet kOff = (sub + kLane) * 16u;
${decodeBody}
\t\t\t\t\t}
\t\t\t\t}
\t\t\t\tworkgroupBarrier();
\t\t\t}`;
	};

	const emitRed = (accVar: string, outVar: string) =>
		useSubgroups
			? `\t\t\tvar ${outVar}: f32;
\t\t\tif (fullSg) {
\t\t\t\t${outVar} = ${accVar} + subgroupShuffleXor(${accVar}, 1u);
\t\t\t} else {
\t\t\t\t${outVar} = reduce_q25_seqh_f16shx_wg(${accVar}, tid, grp);
\t\t\t}`
			: `\t\t\tlet ${outVar} = reduce_q25_seqh_f16shx_wg(${accVar}, tid, grp);`;

	const emitSlice = (nTok: number) => {
		const ms = range(nTok);
		const hdr = isGateUp
			? ms.map((m) => `\t\t\tlet p_${m} = tile.p0[${m}]; let xBase_${m} = (p_${m} >> 8u) * d.xRowVec4;`).join("\n")
			: ms.map((m) => `\t\t\tlet p_${m} = tile.p0[${m}]; let pairIdx_${m} = (p_${m} >> 8u) * d.topK + (p_${m} & 0xffu); let xBase_${m} = pairIdx_${m} * d.xRowVec4;`).join("\n");
		if (isGateUp) {
			const initG = ms.map((m) => `\t\t\tvar aG_${m} = 0.0;`).join("\n");
			const redG = ms.map((m) => emitRed(`aG_${m}`, `sG_${m}`)).join("\n");
			const initU = ms.map((m) => `\t\t\tvar aU_${m} = 0.0;`).join("\n");
			const redU = ms.map((m) => emitRed(`aU_${m}`, `sU_${m}`)).join("\n");
			const stores = ms
				.map(
					(m) =>
						`\t\t\t\tlet pairIdx_${m} = (p_${m} >> 8u) * d.topK + (p_${m} & 0xffu); Mid[pairIdx_${m} * d.rows + outRow] = ${softcapExpr(`sG_${m}`, gateCap)} * sigmoid_safe(sG_${m}) * ${softcapExpr(`sU_${m}`, upCap)};`,
				)
				.join("\n");
			const restoreShSc = isCompact20
				? useSubgroups
					? `\n\t\t\tif (!fullSg) {\n\t\t\t\tshSc[tid] = Sc[expert * 128u + tid];\n\t\t\t\tworkgroupBarrier();\n\t\t\t}`
					: `\n\t\t\tshSc[tid] = Sc[expert * 128u + tid];\n\t\t\tworkgroupBarrier();`
				: "";
			return `\t\t{\n${hdr}\n${initG}\n${emitLoop("rowG", "aG", nTok)}\n${redG}${restoreShSc}\n${initU}\n${emitLoop("rowU", "aU", nTok)}\n${redU}\n\t\t\tif (kLane == 0u && validRow) {\n${stores}\n\t\t\t}\n\t\t}`;
		}
		const initA = ms.map((m) => `\t\t\tvar a_${m} = 0.0;`).join("\n");
		const reds = ms.map((m) => emitRed(`a_${m}`, `s_${m}`)).join("\n");
		const stores = ms.map((m) => `\t\t\t\tPair[pairIdx_${m} * d.rows + outRow] = RouteW[pairIdx_${m}] * s_${m};`).join("\n");
		return `\t\t{\n${hdr}\n${initA}\n${emitLoop("row0", "a", nTok)}\n${reds}\n\t\t\tif (kLane == 0u && validRow) {\n${stores}\n\t\t\t}\n\t\t}`;
	};

	const extraParam = direct ? ", @builtin(num_workgroups) nwg: vec3<u32>" : "";
	const bindings = isGateUp
		? `@group(0) @binding(0) var<storage, read> Packed: array<u32>;
@group(0) @binding(1) var<storage, read> Sc: array<u32>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Mid: array<f32>;
@group(0) @binding(4) var<uniform> d: Q25KStepDims;
@group(0) @binding(5) var<storage, read> Tiles: array<KStepExpertTile>;${direct ? "\n@group(0) @binding(6) var<storage, read> TileArgs: array<u32>;" : ""}`
		: `@group(0) @binding(0) var<storage, read> Packed: array<u32>;
@group(0) @binding(1) var<storage, read> Sc: array<u32>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Pair: array<f32>;
@group(0) @binding(4) var<uniform> d: Q25KStepDims;
@group(0) @binding(5) var<storage, read> Tiles: array<KStepExpertTile>;
@group(0) @binding(6) var<storage, read> RouteW: array<f32>;${direct ? "\n@group(0) @binding(7) var<storage, read> TileArgs: array<u32>;" : ""}`;
	const earlyGuard = direct
		? "\tif (d.rows == 0u) { return; }"
		: "\tif (d.rows == 0u || wg.y >= d.numTiles) { return; }";
	const loadShSc = isCompact20 ? `\n\t\tshSc[tid] = Sc[expert * 128u + tid];\n\t\tworkgroupBarrier();` : "";
	const tileOpen = direct
		? `\tlet totalTiles = TileArgs[1];\n\tfor (var tileIdx = wg.y; tileIdx < totalTiles; tileIdx += nwg.y) {\n\t\tlet tile = Tiles[tileIdx];\n\t\tlet expert = tile.expert;\n\t\tlet cnt = tile.count;\n\t\tif (cnt == 0u) { continue; }${loadShSc}`
		: `\tlet tile = Tiles[wg.y];\n\tlet expert = tile.expert;\n\tlet cnt = tile.count;\n\tif (cnt == 0u) { return; }\n\t{${loadShSc}`;
	const branches = `\t\tif (cnt == 1u) {\n${emitSlice(1)}\n\t\t} else {\n${emitSlice(2)}\n\t\t}`;
	const redScratchDecl = isCompact20
		? `var<workgroup> shSc: array<u32, ${Q25_SEQH_F16_SHX_WG_SIZE}>;`
		: `var<workgroup> shRed: array<f32, ${Q25_SEQH_F16_SHX_WG_SIZE}>;`;
	const reduceWgFn = isCompact20
		? `fn reduce_q25_seqh_f16shx_wg(val: f32, tid: u32, grp: u32) -> f32 {\n\tshSc[tid] = bitcast<u32>(val);\n\tworkgroupBarrier();\n\tlet out = bitcast<f32>(shSc[grp * 2u]) + bitcast<f32>(shSc[grp * 2u + 1u]);\n\tworkgroupBarrier();\n\treturn out;\n}`
		: `fn reduce_q25_seqh_f16shx_wg(val: f32, tid: u32, grp: u32) -> f32 {\n\tshRed[tid] = val;\n\tworkgroupBarrier();\n\tlet out = shRed[grp * 2u] + shRed[grp * 2u + 1u];\n\tworkgroupBarrier();\n\treturn out;\n}`;
	const tidSetup = useSubgroups
		? `\tlet fullSg = sgSize >= 2u && (sgSize & (sgSize - 1u)) == 0u && sgSize * sgCount == ${Q25_SEQH_F16_SHX_WG_SIZE}u;
\tlet tid = select(lid.y * 2u + lid.x, sgId * sgSize + sgLane, fullSg);`
		: `\tlet tid = lid.y * 2u + lid.x;`;

	return /* wgsl */ `enable f16;
${useSubgroups ? Q25_SUBGROUP_DIRECTIVES : ""}${COMMON_Q25_KSTEP_WGSL}
${bindings}
var<workgroup> lm5QuadF16: array<vec4<f16>, 625>;
var<workgroup> shX: array<vec4<f16>, 128>;
${redScratchDecl}

${reduceWgFn}

@compute @workgroup_size(${Q25_SEQH_F16_SHX_LANES}, ${Q25_SEQH_F16_SHX_WG_Y}, 1)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>${useSubgroups ? Q25_SUBGROUP_PARAMETERS : ""}${extraParam}
) {
${earlyGuard}
${tidSetup}
	for (var idx = tid; idx < 625u; idx += ${Q25_SEQH_F16_SHX_WG_SIZE}u) {
		lm5QuadF16[idx] = vec4<f16>(decode_quad5(idx) * (1.0 / 1.724148));
	}
	workgroupBarrier();
	let kLane = tid & 1u;
	let grp = tid >> 1u;
	let outRow = wg.x * ${Q25_SEQH_F16_SHX_BN}u + grp;
	let validRow = outRow < d.rows;
	let rClamped = min(outRow, d.rows - 1u);
${tileOpen}
		${isGateUp ? "let rowG = expert * 2u * d.rows + 2u * rClamped;\n\t\tlet rowU = rowG + 1u;" : "let row0 = expert * d.rows + rClamped;"}
${branches}
	}
}`;
}

/**
 * Opt-in `lm5QuadF16` `vec4<f16>` shared-`X` `TILE_M=2` (`L=2, wgY=64`, 64 rows/WG, `1,024 B` `shX[128]`,
 * `6,536 B` SRAM, cooperative 128-thread `G=8` (`cnt==1`) / `G=4` (`cnt==2`) barrier amortization)
 * `Q25_G64` `gate_up` shader pairing with `Q3_BUILD_TILES_M2_WGSL` / `buildTilesM2`.
 * Normalizes `lm5QuadF16` by `Q25_LM5_MAX` (`1.724148`), clamps `X` to `+/-65504` before `vec4<f16>` staging,
 * and accumulates in FP32 (`~3e-4` relL2 vs `lut_f32`). Supports shipped, `compact19`, and `compact20`
 * (preloading the 512 B per-expert scale palette into `shSc[128]` and aliasing fallback reduction scratch
 * into `shSc` at 6,536 B total workgroup SRAM) plus indirect/direct.
 */
export function q25SeqHM2F16ShXGateUpWGSL(
	gateCap = 4.0,
	upCap = 25.0,
	useSubgroups = false,
	direct = false,
	compact19: Q25CompactMode = false,
): string {
	return emitQ25SeqHF16ShXM2WGSL(true, gateCap, upCap, useSubgroups, direct, compact19);
}

/**
 * Opt-in `lm5QuadF16` `vec4<f16>` shared-`X` `TILE_M=2` (`L=2, wgY=64`, 64 rows/WG, `1,024 B` `shX[128]`, `6,536 B` SRAM,
 * cooperative 128-thread `G=8`/`G=4` barrier amortization) `Q25_G64` `down` shader pairing with `Q3_BUILD_TILES_M2_WGSL` / `buildTilesM2`.
 * Supports shipped, `compact19`, and `compact20` layouts plus indirect/direct dispatch.
 */
export function q25SeqHM2F16ShXDownWGSL(
	useSubgroups = false,
	direct = false,
	compact19: Q25CompactMode = false,
): string {
	return emitQ25SeqHF16ShXM2WGSL(false, 4.0, 25.0, useSubgroups, direct, compact19);
}

export function createQ25KStepPipelines(
	device: GPUDevice,
	opts: Q25KStepPipelineOptions = {},
): Q25KStepPipelines {
	const adapterInfo = (
		device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }
	).adapterInfo;
	const minSg = adapterInfo?.subgroupMinSize ?? 0;
	const maxSg = adapterInfo?.subgroupMaxSize ?? 0;
	const isPow2 = (n: number) => Number.isInteger(n) && n > 0 && (n & (n - 1)) === 0;
	const wgSize = KSTEP_LANES * KSTEP_ROW_GROUPS;
	const hasSgId = globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("subgroup_id") ?? false;
	const usesSubgroups =
		!opts.forceWorkgroupFallback &&
		device.features.has("subgroups") &&
		isPow2(minSg) &&
		isPow2(maxSg) &&
		minSg >= KSTEP_LANES &&
		maxSg >= minSg &&
		maxSg <= wgSize &&
		hasSgId;
	const usesSubgroupsM2 =
		!opts.forceWorkgroupFallback &&
		device.features.has("subgroups") &&
		isPow2(minSg) &&
		isPow2(maxSg) &&
		minSg >= Q25_M2_GU_LANES &&
		maxSg >= minSg &&
		maxSg <= Q25_M2_WG_SIZE &&
		hasSgId;
	const hasF16 = device.features.has("shader-f16");
	const decodeMode: Q25KStepDecodeMode = opts.decodeMode ?? "lut_f32";
	assertValidQ25DecodeMode(decodeMode);
	if (decodeMode === "lut_f16" && !hasF16) {
		throw new Error('createQ25KStepPipelines decodeMode "lut_f16" requires WebGPU feature shader-f16');
	}
	const gateCap = opts.gateCap ?? 4.0;
	const upCap = opts.upCap ?? 25.0;
	const compact19 = resolveQ25CompactMode(opts);
	const c19Suffix = compact19 === "compact20" ? "_c20" : compact19 ? "_c19" : "";
	const tag = `${decodeMode}_${usesSubgroups ? "sg8" : "wg8"}${c19Suffix}`;
	const usesSubgroupsDirect = usesSubgroups && maxSg <= Q25_KSTEP_DIRECT_WG_SIZE;
	const tagDirect = `${decodeMode}_${usesSubgroupsDirect ? "sg8" : "wg8"}${c19Suffix}`;
	const tagM2 = `${decodeMode}_${usesSubgroupsM2 ? "sg" : "wg"}${c19Suffix}`;
	const usesSubgroupsSeqH =
		!opts.forceWorkgroupFallback &&
		device.features.has("subgroups") &&
		isPow2(minSg) &&
		isPow2(maxSg) &&
		minSg >= Q25_SEQH_GU_LANES &&
		maxSg >= minSg &&
		maxSg <= Q25_SEQH_GU_WG_SIZE &&
		hasSgId;
	const seqhMode: Q25KStepDecodeMode = decodeMode;
	const tagSeqHGu = `${seqhMode}_${usesSubgroupsSeqH ? "sg" : "wg"}${c19Suffix}`;
	const tagSeqHDn = `${seqhMode}${c19Suffix}`;
	const supportsSeqHF16ShX = !opts.forceF32 && hasF16;
	const usesSubgroupsSeqHF16ShX = supportsSeqHF16ShX && usesSubgroupsSeqH;
	const tagSeqHF16ShX = `${usesSubgroupsSeqHF16ShX ? "sg" : "wg"}${c19Suffix}`;
	const mk = (label: string, code: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
		});
	const usesBuildTilesM2Sg32 = q3BuildTilesM2Sg32Supported(device, opts.forceWorkgroupFallback === true);
	const out = {
		usesSubgroups,
		usesSubgroupsM2,
		usesBuildTilesM2Sg32,
		decodeMode,
		supportsSeqHF16ShX,
		usesSubgroupsSeqHF16ShX,
	} as Q25KStepPipelines;
	const lazy = opts.lazy === true;
	const bind = (key: keyof Q25KStepPipelines, create: () => GPUComputePipeline) => {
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
	bind("nvfp4ToQ25", () => mk("q25_nvfp4_requant", nvfp4ToQ25WGSL()));
	bind("mxfp8ToQ25", () => mk("q25_mxfp8_requant", mxfp8ToQ25WGSL()));
	bind("buildTiles", () => mk("q25_kstep_build_tiles", BUILD_KSTEP_TILES_WGSL));
	bind("buildTilesM2", () =>
		mk(
			usesBuildTilesM2Sg32 ? "q25_kstep_build_tiles_m2_sg32" : "q25_kstep_build_tiles_m2",
			usesBuildTilesM2Sg32 ? Q3_BUILD_TILES_M2_SG32_WGSL : Q3_BUILD_TILES_M2_WGSL,
		),
	);
	bind("gateUp", () => mk(`q25_kstep_gateup_${tag}`, q25KStepGateUpWGSL(gateCap, upCap, usesSubgroups, decodeMode, compact19)));
	bind("down", () => mk(`q25_kstep_down_${tag}`, q25KStepDownWGSL(usesSubgroups, decodeMode, compact19)));
	bind("gateUpDirect", () =>
		mk(`q25_kstep_gateup_direct_${tagDirect}`, q25KStepGateUpDirectWGSL(gateCap, upCap, usesSubgroupsDirect, decodeMode, compact19)),
	);
	bind("downDirect", () =>
		mk(`q25_kstep_down_direct_${tagDirect}`, q25KStepDownDirectWGSL(usesSubgroupsDirect, decodeMode, compact19)),
	);
	bind("gateUpM2", () => mk(`q25_m2_gateup_${tagM2}`, q25M2GateUpWGSL(gateCap, upCap, usesSubgroupsM2, decodeMode, compact19)));
	bind("downM2", () => mk(`q25_m2_down_${tagM2}`, q25M2DownWGSL(usesSubgroupsM2, decodeMode, compact19)));
	bind("gateUpM2Direct", () =>
		mk(`q25_m2_gateup_direct_${tagM2}`, q25M2GateUpDirectWGSL(gateCap, upCap, usesSubgroupsM2, decodeMode, compact19)),
	);
	bind("downM2Direct", () => mk(`q25_m2_down_direct_${tagM2}`, q25M2DownDirectWGSL(usesSubgroupsM2, decodeMode, compact19)));
	const bindAlwaysLazy = (key: keyof Q25KStepPipelines, create: () => GPUComputePipeline) => {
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
	bindAlwaysLazy("buildTilesM3", () =>
		mk(
			usesBuildTilesM2Sg32 ? "q25_kstep_build_tiles_m3_sg32" : "q25_kstep_build_tiles_m3",
			usesBuildTilesM2Sg32 ? Q25_BUILD_TILES_M3_SG32_WGSL : Q25_BUILD_TILES_M3_WGSL,
		),
	);
	bindAlwaysLazy("gateUpSeqH", () =>
		mk(`q25_seqh_m3_gateup_${tagSeqHGu}`, q25SeqHGateUpWGSL(gateCap, upCap, usesSubgroupsSeqH, seqhMode, 3, false, compact19)),
	);
	bindAlwaysLazy("downSeqH", () =>
		mk(`q25_seqh_m3_down_${tagSeqHDn}`, q25SeqHDownWGSL(seqhMode, 3, false, compact19)),
	);
	bindAlwaysLazy("gateUpSeqHDirect", () =>
		mk(`q25_seqh_m3_gateup_direct_${tagSeqHGu}`, q25SeqHGateUpWGSL(gateCap, upCap, usesSubgroupsSeqH, seqhMode, 3, true, compact19)),
	);
	bindAlwaysLazy("downSeqHDirect", () =>
		mk(`q25_seqh_m3_down_direct_${tagSeqHDn}`, q25SeqHDownWGSL(seqhMode, 3, true, compact19)),
	);
	const bindAlwaysLazyNullable = (key: keyof Q25KStepPipelines, create: () => GPUComputePipeline | null) => {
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
	bindAlwaysLazy("buildTilesM4", () =>
		mk(
			usesBuildTilesM2Sg32 ? "q25_kstep_build_tiles_m4_sg32" : "q25_kstep_build_tiles_m4",
			usesBuildTilesM2Sg32 ? Q25_BUILD_TILES_M4_SG32_WGSL : Q25_BUILD_TILES_M4_WGSL,
		),
	);
	bindAlwaysLazyNullable("gateUpSeqHF16ShX", () => {
		assertValidQ25SeqHF16ShXCap("gateCap", gateCap);
		assertValidQ25SeqHF16ShXCap("upCap", upCap);
		return supportsSeqHF16ShX
			? mk(`q25_seqh_m4_f16shx_gateup_${tagSeqHF16ShX}`, q25SeqHF16ShXGateUpWGSL(gateCap, upCap, usesSubgroupsSeqHF16ShX, false, compact19))
			: null;
	});
	bindAlwaysLazyNullable("downSeqHF16ShX", () =>
		supportsSeqHF16ShX
			? mk(`q25_seqh_m4_f16shx_down_${tagSeqHF16ShX}`, q25SeqHF16ShXDownWGSL(usesSubgroupsSeqHF16ShX, false, compact19))
			: null,
	);
	bindAlwaysLazyNullable("gateUpSeqHF16ShXDirect", () => {
		assertValidQ25SeqHF16ShXCap("gateCap", gateCap);
		assertValidQ25SeqHF16ShXCap("upCap", upCap);
		return supportsSeqHF16ShX
			? mk(`q25_seqh_m4_f16shx_gateup_direct_${tagSeqHF16ShX}`, q25SeqHF16ShXGateUpWGSL(gateCap, upCap, usesSubgroupsSeqHF16ShX, true, compact19))
			: null;
	});
	bindAlwaysLazyNullable("downSeqHF16ShXDirect", () =>
		supportsSeqHF16ShX
			? mk(`q25_seqh_m4_f16shx_down_direct_${tagSeqHF16ShX}`, q25SeqHF16ShXDownWGSL(usesSubgroupsSeqHF16ShX, true, compact19))
			: null,
	);
	bindAlwaysLazyNullable("gateUpSeqHM2F16ShX", () => {
		assertValidQ25SeqHF16ShXCap("gateCap", gateCap);
		assertValidQ25SeqHF16ShXCap("upCap", upCap);
		return supportsSeqHF16ShX
			? mk(`q25_seqh_m2_f16shx_gateup_${tagSeqHF16ShX}`, q25SeqHM2F16ShXGateUpWGSL(gateCap, upCap, usesSubgroupsSeqHF16ShX, false, compact19))
			: null;
	});
	bindAlwaysLazyNullable("downSeqHM2F16ShX", () =>
		supportsSeqHF16ShX
			? mk(`q25_seqh_m2_f16shx_down_${tagSeqHF16ShX}`, q25SeqHM2F16ShXDownWGSL(usesSubgroupsSeqHF16ShX, false, compact19))
			: null,
	);
	bindAlwaysLazyNullable("gateUpSeqHM2F16ShXDirect", () => {
		assertValidQ25SeqHF16ShXCap("gateCap", gateCap);
		assertValidQ25SeqHF16ShXCap("upCap", upCap);
		return supportsSeqHF16ShX
			? mk(`q25_seqh_m2_f16shx_gateup_direct_${tagSeqHF16ShX}`, q25SeqHM2F16ShXGateUpWGSL(gateCap, upCap, usesSubgroupsSeqHF16ShX, true, compact19))
			: null;
	});
	bindAlwaysLazyNullable("downSeqHM2F16ShXDirect", () =>
		supportsSeqHF16ShX
			? mk(`q25_seqh_m2_f16shx_down_direct_${tagSeqHF16ShX}`, q25SeqHM2F16ShXDownWGSL(usesSubgroupsSeqHF16ShX, true, compact19))
			: null,
	);
	bind("reduceTokens", () => mk("q25_kstep_reduce_tokens", REDUCE_TOKENS_WGSL));
	return out;
}

// ------------------------------------------------------------------ 5. Zero-LUT 2D Shared-Memory vec4<f16> BK=64 Prefill MoE (TILE_M=8 & TILE_M=16)

export function q25PrefillGateUpWorkgroupsX(inter: number): number {
	boundedInt("inter", inter, 1, 65535 * Q25_PREFILL_BN_GATEUP);
	const wgX = Math.ceil(inter / Q25_PREFILL_BN_GATEUP);
	if (wgX > 65535) throw new RangeError(`q25PrefillGateUpWorkgroupsX (${wgX}) exceeds 65535`);
	return wgX;
}

export function q25PrefillDownWorkgroupsX(hidden: number): number {
	boundedInt("hidden", hidden, 1, 65535 * Q25_PREFILL_BN_DOWN);
	const wgX = Math.ceil(hidden / Q25_PREFILL_BN_DOWN);
	if (wgX > 65535) throw new RangeError(`q25PrefillDownWorkgroupsX (${wgX}) exceeds 65535`);
	return wgX;
}

/** Safe upper bound on `TILE_M=16` prefill tiles for `(numTokens, topK, numExperts)`. */
export function maxQ25PrefillTilesM16(numTokens: number, topK: number, numExperts: number): number {
	boundedInt("numTokens", numTokens, 1, 0xffffff);
	boundedInt("topK", topK, 1, 255);
	boundedInt("numExperts", numExperts, 1, 128);
	const pairs = numTokens * topK;
	if (pairs > 0x7fffffff) throw new RangeError("numTokens * topK exceeds safe planner bounds");
	return Math.max(1, Math.min(pairs, Math.min(pairs, numExperts) + Math.floor(pairs / Q25_PREFILL_M16_TILE_M)));
}

/**
 * Portable WebGPU 1.0 O(totalPairs / 128) atomic-histogram expert tile planner (`tileM` = 8 or 16).
 * Uses zero subgroup operations and 10,240 B workgroup storage (<= 16 KiB). Fast path packs 2x u16
 * `((tok << 4) | slot)` per atomic u32 for `totalPairs <= 4096 && topK <= 16 && numTokens <= 4096 && numExperts <= 128`,
 * cleanly skipping out-of-range sentinel IDs (e.g. Track 6a/6c `BOUNDED_PREFILL_SKIP_SENTINEL = 255`) and falling back
 * to exact sequential scanning above those bounds. Pair order within an expert is permutation-invariant for MoE
 * `gate_up`/`down` because every `(tok, slot)` writes a disjoint output row (0-ULP identical after `reduceTokens`).
 */
function emitQ25BuildPrefillTilesFastWGSL(tileM: 8 | 16): string {
	const shift = tileM === 8 ? 3 : 4;
	const mask = tileM - 1;
	const tileStruct =
		tileM === 8
			? `struct PrefillTileOut {
	expert: u32,
	count: u32,
	_pad0: u32,
	_pad1: u32,
	p0: vec4<u32>,
	p1: vec4<u32>,
}`
			: `struct PrefillTileOut {
	expert: u32,
	count: u32,
	_pad0: u32,
	_pad1: u32,
	p: array<vec4<u32>, 4>,
}`;
	const emitFastTiles =
		tileM === 8
			? `		for (var t = 0u; t < nTiles; t++) {
			let start = t << 3u;
			let tc = min(8u, cnt - start);
			var buf = array<u32, 8>(fill, fill, fill, fill, fill, fill, fill, fill);
			for (var off = 0u; off < tc; off++) {
				let idx = pairBase + start + off;
				let p16 = (atomicLoad(&shPairs[idx >> 1u]) >> ((idx & 1u) << 4u)) & 0xffffu;
				buf[off] = ((p16 >> 4u) << 8u) | (p16 & 0xfu);
			}
			Tiles[tileBase + t] = PrefillTileOut(
				e, tc, 0u, 0u,
				vec4<u32>(buf[0], buf[1], buf[2], buf[3]),
				vec4<u32>(buf[4], buf[5], buf[6], buf[7]),
			);
		}`
			: `		for (var t = 0u; t < nTiles; t++) {
			let start = t << 4u;
			let tc = min(16u, cnt - start);
			var pArr: array<vec4<u32>, 4>;
			for (var g = 0u; g < 4u; g++) {
				var v = vec4<u32>(fill);
				for (var lane = 0u; lane < 4u; lane++) {
					let off = (g << 2u) + lane;
					if (off < tc) {
						let idx = pairBase + start + off;
						let p16 = (atomicLoad(&shPairs[idx >> 1u]) >> ((idx & 1u) << 4u)) & 0xffffu;
						v[lane] = ((p16 >> 4u) << 8u) | (p16 & 0xfu);
					}
				}
				pArr[g] = v;
			}
			Tiles[tileBase + t] = PrefillTileOut(e, tc, 0u, 0u, pArr);
		}`;
	const emitFallbackStore = (cntExpr: string) =>
		tileM === 8
			? `Tiles[tileBase + tOff] = PrefillTileOut(
					e, ${cntExpr}, 0u, 0u,
					vec4<u32>(buf[0], buf[1], buf[2], buf[3]),
					vec4<u32>(buf[4], buf[5], buf[6], buf[7]),
				);`
			: `var pArr: array<vec4<u32>, 4>;
				for (var g = 0u; g < 4u; g++) {
					pArr[g] = vec4<u32>(buf[g * 4u], buf[g * 4u + 1u], buf[g * 4u + 2u], buf[g * 4u + 3u]);
				}
				Tiles[tileBase + tOff] = PrefillTileOut(e, ${cntExpr}, 0u, 0u, pArr);`;

	return /* wgsl */ `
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
${tileStruct}
@group(0) @binding(0) var<uniform> d: PlanUniform;
@group(0) @binding(1) var<storage, read> RouteIds: array<u32>;
@group(0) @binding(2) var<storage, read_write> Tiles: array<PrefillTileOut>;
@group(0) @binding(3) var<storage, read_write> IndirectGateUp: array<u32>;
@group(0) @binding(4) var<storage, read_write> IndirectDown: array<u32>;

var<workgroup> shCnt: array<atomic<u32>, 128>;
var<workgroup> shCur: array<atomic<u32>, 128>;
var<workgroup> shPairBase: array<u32, 128>;
var<workgroup> shTileBase: array<u32, 128>;
var<workgroup> shPairs: array<atomic<u32>, 2048>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(local_invocation_index) e: u32) {
	let totalPairs = d.numTokens * d.topK;
	let useFast = totalPairs <= 4096u && d.topK <= 16u && d.numTokens <= 4096u && d.numExperts <= 128u;
	atomicStore(&shCnt[e], 0u);
	atomicStore(&shCur[e], 0u);
	if (useFast) {
		let clearWords = (totalPairs + 1u) >> 1u;
		for (var w = e; w < clearWords; w += 128u) {
			atomicStore(&shPairs[w], 0u);
		}
	}
	workgroupBarrier();

	if (useFast) {
		for (var i = e; i < totalPairs; i += 128u) {
			let rid = RouteIds[i];
			if (rid < d.numExperts) { atomicAdd(&shCnt[rid], 1u); }
		}
	} else if (e < d.numExperts) {
		var c = 0u;
		for (var i = 0u; i < totalPairs; i++) {
			if (RouteIds[i] == e) { c += 1u; }
		}
		atomicStore(&shCnt[e], c);
	}
	workgroupBarrier();

	let cnt = select(0u, atomicLoad(&shCnt[e]), e < d.numExperts);
	let nTiles = (cnt + ${mask}u) >> ${shift}u;
	shPairBase[e] = cnt;
	shTileBase[e] = nTiles;
	workgroupBarrier();

	for (var offset = 1u; offset < 128u; offset <<= 1u) {
		var addP = 0u;
		var addT = 0u;
		if (e >= offset) {
			addP = shPairBase[e - offset];
			addT = shTileBase[e - offset];
		}
		workgroupBarrier();
		shPairBase[e] = shPairBase[e] + addP;
		shTileBase[e] = shTileBase[e] + addT;
		workgroupBarrier();
	}

	let pairBase = shPairBase[e] - cnt;
	let tileBase = shTileBase[e] - nTiles;
	shPairBase[e] = pairBase;
	if (e == 127u) {
		let totalTiles = tileBase + nTiles;
		IndirectGateUp[0] = d.gateUpWgX;
		IndirectGateUp[1] = totalTiles;
		IndirectGateUp[2] = 1u;
		IndirectDown[0] = d.downWgX;
		IndirectDown[1] = totalTiles;
		IndirectDown[2] = 1u;
	}
	workgroupBarrier();

	if (useFast) {
		for (var i = e; i < totalPairs; i += 128u) {
			let rid = RouteIds[i];
			if (rid < d.numExperts) {
				let pos = atomicAdd(&shCur[rid], 1u);
				let idx = shPairBase[rid] + pos;
				let tok = i / d.topK;
				let slot = i - tok * d.topK;
				let p16 = ((tok << 4u) | (slot & 0xfu)) & 0xffffu;
				atomicOr(&shPairs[idx >> 1u], p16 << ((idx & 1u) << 4u));
			}
		}
		workgroupBarrier();

		if (cnt == 0u || e >= d.numExperts) { return; }
		let firstP16 = (atomicLoad(&shPairs[pairBase >> 1u]) >> ((pairBase & 1u) << 4u)) & 0xffffu;
		let fill = ((firstP16 >> 4u) << 8u) | (firstP16 & 0xfu);
${emitFastTiles}
		return;
	}

	if (cnt == 0u || e >= d.numExperts) { return; }
	var tOff = 0u;
	var cur = 0u;
	var buf: array<u32, ${tileM}>;
	for (var i = 0u; i < totalPairs; i++) {
		if (RouteIds[i] == e) {
			let tok = i / d.topK;
			let slot = i - tok * d.topK;
			buf[cur] = (tok << 8u) | slot;
			cur += 1u;
			if (cur == ${tileM}u) {
				${emitFallbackStore(`${tileM}u`)}
				tOff += 1u;
				cur = 0u;
			}
		}
	}
	if (cur > 0u) {
		let fill = buf[0];
		for (var m = cur; m < ${tileM}u; m++) { buf[m] = fill; }
		${emitFallbackStore("cur")}
	}
}`;
}

/** Portable WebGPU 1.0 O(totalPairs / 128) atomic-histogram `TILE_M=8` planner (48-byte `KStepExpertTile`, 10,240 B smem). */
export const Q25_BUILD_TILES_FAST_M8_WGSL = emitQ25BuildPrefillTilesFastWGSL(8);

/** Portable WebGPU 1.0 O(totalPairs / 128) atomic-histogram `TILE_M=16` planner (80-byte `Q25PrefillTile16`, 10,240 B smem). */
export const Q25_BUILD_TILES_M16_WGSL = emitQ25BuildPrefillTilesFastWGSL(16);

/**
 * Nearest f16 to each Lloyd-Max centroid in `Q25_LM5_LEVELS`.
 * 1.724148 rounds to 1.724609375. The truncated literal 1.724 rounds to 1.7236328125,
 * which is the farther neighbor and shifts every outer code on the long-prompt path.
 */
const Q25_LM5_LEVELS_F16 = Q25_LM5_LEVELS.map((level) => fromF16Bits(toF16Bits(level)));
const Q25_PAIR25_F16_ENTRIES = Array.from({ length: 25 }, (_, i) => {
	const lo = Q25_LM5_LEVELS_F16[i % 5]!;
	const hi = Q25_LM5_LEVELS_F16[Math.floor(i / 5)]!;
	return `vec2<f16>(${lo}h, ${hi}h)`;
}).join(", ");

function emitQ25PrefillTiledF16Shader(
	isGateUp: boolean,
	tileM: 8 | 16,
	gCap: number,
	uCap: number,
	compact19: Q25CompactMode = false,
): string {
	assertValidQ25CompactMode(compact19);
	const BM = Q25_PREFILL_BM;
	const BN = tileM;
	const WG_X = 16;
	const WG_Y = tileM === 8 ? 4 : 8;
	const nThreads = WG_X * WG_Y; // 64 for M8, 128 for M16
	const k4Steps = Q25_PREFILL_BK / 4; // 16 vec4s = 1 full Q2.5_G64 group
	const STR = k4Steps + 1; // 17 (odd stride eliminates bank conflicts)
	const mPerT = BN / WG_Y; // 2 tokens per thread (keeps low register pressure / full Metal occupancy)

	const tileStruct =
		tileM === 8
			? `struct Q25PrefillTile {
	expert: u32,
	count: u32,
	_pad0: u32,
	_pad1: u32,
	p0: vec4<u32>,
	p1: vec4<u32>,
}`
			: `struct Q25PrefillTile {
	expert: u32,
	count: u32,
	_pad0: u32,
	_pad1: u32,
	p: array<vec4<u32>, 4>,
}`;

	const loadMeta =
		tileM === 8
			? `	if (tid < 8u) {
		let p = select(tile.p1[tid - 4u], tile.p0[tid], tid < 4u);
		let tok = p >> 8u;
		let pair = tok * d.topK + (p & 0xffu);
		shPair[tid] = pair;
		shRow[tid] = ${isGateUp ? "tok * d.xRowVec4" : "pair * d.xRowVec4"};
		${isGateUp ? "" : "shWt[tid] = select(0.0, RouteWeights[pair], tid < cnt);"}
	}`
			: `	if (tid < 16u) {
		let p = tile.p[tid >> 2u][tid & 3u];
		let tok = p >> 8u;
		let pair = tok * d.topK + (p & 0xffu);
		shPair[tid] = pair;
		shRow[tid] = ${isGateUp ? "tok * d.xRowVec4" : "pair * d.xRowVec4"};
		${isGateUp ? "" : "shWt[tid] = select(0.0, RouteWeights[pair], tid < cnt);"}
	}`;

	const xIters = (BN * k4Steps) / nThreads; // 2 for both M8 (64t) and M16 (128t)
	const loadX = range(xIters)
		.map(
			(it) => `		{
			let idx = tid + ${it * nThreads}u;
			let xm = idx >> 4u;
			let c4 = idx & 15u;
			var v = vec4<f32>(0.0);
			if (xm < cnt) { v = X[shRow[xm] + xOff + c4]; }
			smX[xm * ${STR}u + c4] = vec4<f16>(clamp(v, vec4<f32>(-65504.0), vec4<f32>(65504.0)));
		}`,
		)
		.join("\n");

	// M8 (64 threads): 1 thread decodes 1 full row (16 quads + scale).
	// M16 (128 threads): zero-warp-divergence 2-thread-per-row cooperative decode
	//   (tid 0..63 = warps 0..1 decode quads 0..7 + scale; tid 64..127 = warps 2..3 decode quads 8..15).
	const loadW =
		tileM === 8
			? compact19
				? `		{
			let rawRow = rawRowBlock + tid;
			let dw = tid * ${STR}u;
			if (rawRow < rawRows) {
				let flatG = (expert * rawRows + rawRow) * d.groupsPerRow + gi;
				let pBase = flatG * 5u;
				let w0 = Packed[pBase + 0u];
				let w1 = Packed[pBase + 1u];
				let w2 = Packed[pBase + 2u];
				let w3 = Packed[pBase + 3u];
				let w4 = Packed[pBase + 4u];
${compact19 === "compact20" ? `				let pIdx = w4 >> 24u;
				let pp = unpack2x16float(Sc[expert * 128u + (pIdx >> 1u)]);
				smW[dw + 16u] = vec4<f16>(f16(select(pp.x, pp.y, (pIdx & 1u) != 0u)), 0.0h, 0.0h, 0.0h);` : `				let scHi = (Sc[flatG >> 2u] >> ((flatG & 3u) * 8u)) & 0xffu;
				smW[dw + 16u] = vec4<f16>(f16(unpack2x16float((w4 >> 24u) | (scHi << 8u)).x), 0.0h, 0.0h, 0.0h);`}
				let p0 = (w0 & 0xffffu) | ((w4 & 7u) << 16u); let q1 = (p0 * 99u) >> 16u;
				smW[dw + 0u] = decode_quad5_f16(p0 - q1 * 662u); smW[dw + 1u] = decode_quad5_f16(q1);
				let p1 = (w0 >> 16u) | (((w4 >> 3u) & 7u) << 16u); let q3 = (p1 * 99u) >> 16u;
				smW[dw + 2u] = decode_quad5_f16(p1 - q3 * 662u); smW[dw + 3u] = decode_quad5_f16(q3);
				let p2 = (w1 & 0xffffu) | (((w4 >> 6u) & 7u) << 16u); let q5 = (p2 * 99u) >> 16u;
				smW[dw + 4u] = decode_quad5_f16(p2 - q5 * 662u); smW[dw + 5u] = decode_quad5_f16(q5);
				let p3 = (w1 >> 16u) | (((w4 >> 9u) & 7u) << 16u); let q7 = (p3 * 99u) >> 16u;
				smW[dw + 6u] = decode_quad5_f16(p3 - q7 * 662u); smW[dw + 7u] = decode_quad5_f16(q7);
				let p4 = (w2 & 0xffffu) | (((w4 >> 12u) & 7u) << 16u); let q9 = (p4 * 99u) >> 16u;
				smW[dw + 8u] = decode_quad5_f16(p4 - q9 * 662u); smW[dw + 9u] = decode_quad5_f16(q9);
				let p5 = (w2 >> 16u) | (((w4 >> 15u) & 7u) << 16u); let q11 = (p5 * 99u) >> 16u;
				smW[dw + 10u] = decode_quad5_f16(p5 - q11 * 662u); smW[dw + 11u] = decode_quad5_f16(q11);
				let p6 = (w3 & 0xffffu) | (((w4 >> 18u) & 7u) << 16u); let q13 = (p6 * 99u) >> 16u;
				smW[dw + 12u] = decode_quad5_f16(p6 - q13 * 662u); smW[dw + 13u] = decode_quad5_f16(q13);
				let p7 = (w3 >> 16u) | (((w4 >> 21u) & 7u) << 16u); let q15 = (p7 * 99u) >> 16u;
				smW[dw + 14u] = decode_quad5_f16(p7 - q15 * 662u); smW[dw + 15u] = decode_quad5_f16(q15);
			} else {
				for (var k4 = 0u; k4 <= 16u; k4++) { smW[dw + k4] = vec4<f16>(0.0); }
			}
		}`
				: `		{
			let rawRow = rawRowBlock + tid;
			let dw = tid * ${STR}u;
			if (rawRow < rawRows) {
				let gRow = expert * rawRows + rawRow;
				let pBase = (gRow * d.groupsPerRow + gi) * 5u;
				let w0 = Packed[pBase + 0u];
				let w1 = Packed[pBase + 1u];
				let w2 = Packed[pBase + 2u];
				let w3 = Packed[pBase + 3u];
				let w4 = Packed[pBase + 4u];
				let scp = unpack2x16float(Sc[gRow * d.scWordsPerRow + scW]);
				// Pack the original f16 group scale in the unused odd-stride padding slot (0 extra smem).
				smW[dw + 16u] = vec4<f16>(f16(select(scp.x, scp.y, hiHalf)), 0.0h, 0.0h, 0.0h);
				let topBits = ((w0 >> 30u) & 3u)
					| (((w1 >> 30u) & 3u) << 2u)
					| (((w2 >> 30u) & 3u) << 4u)
					| (((w3 >> 30u) & 3u) << 6u)
					| (((w4 >> 30u) & 3u) << 8u);
				smW[dw + 0u] = decode_quad5_f16(w0 & 0x3ffu);
				smW[dw + 1u] = decode_quad5_f16((w0 >> 10u) & 0x3ffu);
				smW[dw + 2u] = decode_quad5_f16((w0 >> 20u) & 0x3ffu);
				smW[dw + 3u] = decode_quad5_f16(w1 & 0x3ffu);
				smW[dw + 4u] = decode_quad5_f16((w1 >> 10u) & 0x3ffu);
				smW[dw + 5u] = decode_quad5_f16((w1 >> 20u) & 0x3ffu);
				smW[dw + 6u] = decode_quad5_f16(w2 & 0x3ffu);
				smW[dw + 7u] = decode_quad5_f16((w2 >> 10u) & 0x3ffu);
				smW[dw + 8u] = decode_quad5_f16((w2 >> 20u) & 0x3ffu);
				smW[dw + 9u] = decode_quad5_f16(w3 & 0x3ffu);
				smW[dw + 10u] = decode_quad5_f16((w3 >> 10u) & 0x3ffu);
				smW[dw + 11u] = decode_quad5_f16((w3 >> 20u) & 0x3ffu);
				smW[dw + 12u] = decode_quad5_f16(w4 & 0x3ffu);
				smW[dw + 13u] = decode_quad5_f16((w4 >> 10u) & 0x3ffu);
				smW[dw + 14u] = decode_quad5_f16((w4 >> 20u) & 0x3ffu);
				smW[dw + 15u] = decode_quad5_f16(topBits);
			} else {
				for (var k4 = 0u; k4 <= 16u; k4++) { smW[dw + k4] = vec4<f16>(0.0); }
			}
		}`
			: compact19
				? `		{
			let wRow = tid & 63u;
			let wHalf = tid >> 6u;
			let rawRow = rawRowBlock + wRow;
			let dw = wRow * ${STR}u;
			if (rawRow < rawRows) {
				let flatG = (expert * rawRows + rawRow) * d.groupsPerRow + gi;
				let pBase = flatG * 5u;
				if (wHalf == 0u) {
					let w0 = Packed[pBase + 0u];
					let w1 = Packed[pBase + 1u];
					let w4 = Packed[pBase + 4u];
${compact19 === "compact20" ? `					let pIdx = w4 >> 24u;
					let pp = unpack2x16float(Sc[expert * 128u + (pIdx >> 1u)]);
					smW[dw + 16u] = vec4<f16>(f16(select(pp.x, pp.y, (pIdx & 1u) != 0u)), 0.0h, 0.0h, 0.0h);` : `					let scHi = (Sc[flatG >> 2u] >> ((flatG & 3u) * 8u)) & 0xffu;
					smW[dw + 16u] = vec4<f16>(f16(unpack2x16float((w4 >> 24u) | (scHi << 8u)).x), 0.0h, 0.0h, 0.0h);`}
					let p0 = (w0 & 0xffffu) | ((w4 & 7u) << 16u); let q1 = (p0 * 99u) >> 16u;
					smW[dw + 0u] = decode_quad5_f16(p0 - q1 * 662u); smW[dw + 1u] = decode_quad5_f16(q1);
					let p1 = (w0 >> 16u) | (((w4 >> 3u) & 7u) << 16u); let q3 = (p1 * 99u) >> 16u;
					smW[dw + 2u] = decode_quad5_f16(p1 - q3 * 662u); smW[dw + 3u] = decode_quad5_f16(q3);
					let p2 = (w1 & 0xffffu) | (((w4 >> 6u) & 7u) << 16u); let q5 = (p2 * 99u) >> 16u;
					smW[dw + 4u] = decode_quad5_f16(p2 - q5 * 662u); smW[dw + 5u] = decode_quad5_f16(q5);
					let p3 = (w1 >> 16u) | (((w4 >> 9u) & 7u) << 16u); let q7 = (p3 * 99u) >> 16u;
					smW[dw + 6u] = decode_quad5_f16(p3 - q7 * 662u); smW[dw + 7u] = decode_quad5_f16(q7);
				} else {
					let w2 = Packed[pBase + 2u];
					let w3 = Packed[pBase + 3u];
					let w4 = Packed[pBase + 4u];
					let p4 = (w2 & 0xffffu) | (((w4 >> 12u) & 7u) << 16u); let q9 = (p4 * 99u) >> 16u;
					smW[dw + 8u] = decode_quad5_f16(p4 - q9 * 662u); smW[dw + 9u] = decode_quad5_f16(q9);
					let p5 = (w2 >> 16u) | (((w4 >> 15u) & 7u) << 16u); let q11 = (p5 * 99u) >> 16u;
					smW[dw + 10u] = decode_quad5_f16(p5 - q11 * 662u); smW[dw + 11u] = decode_quad5_f16(q11);
					let p6 = (w3 & 0xffffu) | (((w4 >> 18u) & 7u) << 16u); let q13 = (p6 * 99u) >> 16u;
					smW[dw + 12u] = decode_quad5_f16(p6 - q13 * 662u); smW[dw + 13u] = decode_quad5_f16(q13);
					let p7 = (w3 >> 16u) | (((w4 >> 21u) & 7u) << 16u); let q15 = (p7 * 99u) >> 16u;
					smW[dw + 14u] = decode_quad5_f16(p7 - q15 * 662u); smW[dw + 15u] = decode_quad5_f16(q15);
				}
			} else if (wHalf == 0u) {
				for (var k4 = 0u; k4 < 8u; k4++) { smW[dw + k4] = vec4<f16>(0.0h); }
				smW[dw + 16u] = vec4<f16>(0.0h);
			} else {
				for (var k4 = 8u; k4 < 16u; k4++) { smW[dw + k4] = vec4<f16>(0.0h); }
			}
		}`
				: `		{
			let wRow = tid & 63u;
			let wHalf = tid >> 6u;
			let rawRow = rawRowBlock + wRow;
			let dw = wRow * ${STR}u;
			if (rawRow < rawRows) {
				let gRow = expert * rawRows + rawRow;
				let pBase = (gRow * d.groupsPerRow + gi) * 5u;
				if (wHalf == 0u) {
					let w0 = Packed[pBase + 0u];
					let w1 = Packed[pBase + 1u];
					let w2 = Packed[pBase + 2u];
					let scp = unpack2x16float(Sc[gRow * d.scWordsPerRow + scW]);
					// Pack the original f16 group scale in the unused odd-stride padding slot (0 extra smem).
					smW[dw + 16u] = vec4<f16>(f16(select(scp.x, scp.y, hiHalf)), 0.0h, 0.0h, 0.0h);
					smW[dw + 0u] = decode_quad5_f16(w0 & 0x3ffu);
					smW[dw + 1u] = decode_quad5_f16((w0 >> 10u) & 0x3ffu);
					smW[dw + 2u] = decode_quad5_f16((w0 >> 20u) & 0x3ffu);
					smW[dw + 3u] = decode_quad5_f16(w1 & 0x3ffu);
					smW[dw + 4u] = decode_quad5_f16((w1 >> 10u) & 0x3ffu);
					smW[dw + 5u] = decode_quad5_f16((w1 >> 20u) & 0x3ffu);
					smW[dw + 6u] = decode_quad5_f16(w2 & 0x3ffu);
					smW[dw + 7u] = decode_quad5_f16((w2 >> 10u) & 0x3ffu);
				} else {
					let w0 = Packed[pBase + 0u];
					let w1 = Packed[pBase + 1u];
					let w2 = Packed[pBase + 2u];
					let w3 = Packed[pBase + 3u];
					let w4 = Packed[pBase + 4u];
					let topBits = ((w0 >> 30u) & 3u)
						| (((w1 >> 30u) & 3u) << 2u)
						| (((w2 >> 30u) & 3u) << 4u)
						| (((w3 >> 30u) & 3u) << 6u)
						| (((w4 >> 30u) & 3u) << 8u);
					smW[dw + 8u] = decode_quad5_f16((w2 >> 20u) & 0x3ffu);
					smW[dw + 9u] = decode_quad5_f16(w3 & 0x3ffu);
					smW[dw + 10u] = decode_quad5_f16((w3 >> 10u) & 0x3ffu);
					smW[dw + 11u] = decode_quad5_f16((w3 >> 20u) & 0x3ffu);
					smW[dw + 12u] = decode_quad5_f16(w4 & 0x3ffu);
					smW[dw + 13u] = decode_quad5_f16((w4 >> 10u) & 0x3ffu);
					smW[dw + 14u] = decode_quad5_f16((w4 >> 20u) & 0x3ffu);
					smW[dw + 15u] = decode_quad5_f16(topBits);
				}
			} else if (wHalf == 0u) {
				for (var k4 = 0u; k4 < 8u; k4++) { smW[dw + k4] = vec4<f16>(0.0h); }
				smW[dw + 16u] = vec4<f16>(0.0h);
			} else {
				for (var k4 = 8u; k4 < 16u; k4++) { smW[dw + k4] = vec4<f16>(0.0h); }
			}
		}`;

	const bindings = isGateUp
		? `@group(0) @binding(0) var<storage, read> Packed: array<u32>;
@group(0) @binding(1) var<storage, read> Sc: array<u32>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Act: array<f32>;
@group(0) @binding(4) var<uniform> d: Q25KStepDims;
@group(0) @binding(5) var<storage, read> Tiles: array<Q25PrefillTile>;`
		: `@group(0) @binding(0) var<storage, read> Packed: array<u32>;
@group(0) @binding(1) var<storage, read> Sc: array<u32>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> PairOut: array<f32>;
@group(0) @binding(4) var<uniform> d: Q25KStepDims;
@group(0) @binding(5) var<storage, read> Tiles: array<Q25PrefillTile>;
@group(0) @binding(6) var<storage, read> RouteWeights: array<f32>;`;

	const storeLines = range(mPerT)
		.map((m) =>
			isGateUp
				? `	if (mBase + ${m}u < cnt) {
		let pair = shPair[mBase + ${m}u];
		let s = a_${m};
		if (oc0 < d.rows) { Act[pair * d.rows + oc0] = ${softcapExpr("s.x", gCap)} * sigmoid_safe(s.x) * ${softcapExpr("s.y", uCap)}; }
		if (oc1 < d.rows) { Act[pair * d.rows + oc1] = ${softcapExpr("s.z", gCap)} * sigmoid_safe(s.z) * ${softcapExpr("s.w", uCap)}; }
	}`
				: `	if (mBase + ${m}u < cnt) {
		let dst = shPair[mBase + ${m}u] * d.rows + outBase;
		let s = a_${m} * shWt[mBase + ${m}u];
		if (outBase < d.rows) { PairOut[dst] = s.x; }
		if (outBase + 1u < d.rows) { PairOut[dst + 1u] = s.y; }
		if (outBase + 2u < d.rows) { PairOut[dst + 2u] = s.z; }
		if (outBase + 3u < d.rows) { PairOut[dst + 3u] = s.w; }
	}`,
		)
		.join("\n");

	return /* wgsl */ `enable f16;
struct Q25KStepDims {
	rows: u32,
	groupsPerRow: u32,
	scWordsPerRow: u32,
	topK: u32,
	xRowVec4: u32,
	numTiles: u32,
	_p0: u32,
	_p1: u32,
}
${tileStruct}

const LM5_PAIR_F16: array<vec2<f16>, 25> = array<vec2<f16>, 25>(${Q25_PAIR25_F16_ENTRIES});

fn decode_quad5_f16(code: u32) -> vec4<f16> {
	let c = min(code, 624u);
	let hi = (c * 5243u) >> 17u;
	let lo = c - hi * 25u;
	return vec4<f16>(LM5_PAIR_F16[lo], LM5_PAIR_F16[hi]);
}

fn sigmoid_safe(x: f32) -> f32 {
	let s = 1.0 / (1.0 + exp(-abs(x)));
	return select(1.0 - s, s, x >= 0.0);
}

${bindings}

var<workgroup> smW: array<vec4<f16>, ${BM * STR}>;
var<workgroup> smX: array<vec4<f16>, ${BN * STR}>;
var<workgroup> shRow: array<u32, ${BN}>;
var<workgroup> shPair: array<u32, ${BN}>;
${isGateUp ? "" : `var<workgroup> shWt: array<f32, ${BN}>;`}

@compute @workgroup_size(${WG_X}, ${WG_Y}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let tx = lid.x;
	let ty = lid.y;
	let tid = ty * ${WG_X}u + tx;
	let tile = Tiles[wg.y];
	let expert = tile.expert;
	let cnt = min(tile.count, ${BN}u);
	if (cnt == 0u) { return; }
${loadMeta}
	workgroupBarrier();

	let rawRows = ${isGateUp ? "d.rows << 1u" : "d.rows"};
	let rawRowBlock = wg.x * ${BM}u;
	let rBase = tx * 4u;
	let mBase = ty * ${mPerT}u;
	var a_0 = vec4<f32>(0.0);
	var a_1 = vec4<f32>(0.0);

	for (var gi = 0u; gi < d.groupsPerRow; gi++) {
		let scW = gi >> 1u;
		let hiHalf = (gi & 1u) != 0u;
		let xOff = gi * 16u;
${loadX}
${loadW}
		workgroupBarrier();
		if (mBase < cnt) {
			let sc4 = vec4<f32>(
				f32(smW[(rBase + 0u) * ${STR}u + 16u].x),
				f32(smW[(rBase + 1u) * ${STR}u + 16u].x),
				f32(smW[(rBase + 2u) * ${STR}u + 16u].x),
				f32(smW[(rBase + 3u) * ${STR}u + 16u].x),
			);
			// Widen f16 shared-memory operands to vec4<f32> before dot() to prevent finite-input f16 dot/accumulator overflow.
			var g_0 = vec4<f32>(0.0);
			var g_1 = vec4<f32>(0.0);
			for (var k4 = 0u; k4 < 16u; k4 += 2u) {
				{
					let w0 = vec4<f32>(smW[(rBase + 0u) * ${STR}u + k4]);
					let w1 = vec4<f32>(smW[(rBase + 1u) * ${STR}u + k4]);
					let w2 = vec4<f32>(smW[(rBase + 2u) * ${STR}u + k4]);
					let w3 = vec4<f32>(smW[(rBase + 3u) * ${STR}u + k4]);
					let x0 = vec4<f32>(smX[(mBase + 0u) * ${STR}u + k4]);
					let x1 = vec4<f32>(smX[(mBase + 1u) * ${STR}u + k4]);
					g_0 += vec4<f32>(dot(w0, x0), dot(w1, x0), dot(w2, x0), dot(w3, x0));
					g_1 += vec4<f32>(dot(w0, x1), dot(w1, x1), dot(w2, x1), dot(w3, x1));
				}
				{
					let k1 = k4 + 1u;
					let w0 = vec4<f32>(smW[(rBase + 0u) * ${STR}u + k1]);
					let w1 = vec4<f32>(smW[(rBase + 1u) * ${STR}u + k1]);
					let w2 = vec4<f32>(smW[(rBase + 2u) * ${STR}u + k1]);
					let w3 = vec4<f32>(smW[(rBase + 3u) * ${STR}u + k1]);
					let x0 = vec4<f32>(smX[(mBase + 0u) * ${STR}u + k1]);
					let x1 = vec4<f32>(smX[(mBase + 1u) * ${STR}u + k1]);
					g_0 += vec4<f32>(dot(w0, x0), dot(w1, x0), dot(w2, x0), dot(w3, x0));
					g_1 += vec4<f32>(dot(w0, x1), dot(w1, x1), dot(w2, x1), dot(w3, x1));
				}
			}
			a_0 += sc4 * g_0;
			a_1 += sc4 * g_1;
		}
		workgroupBarrier();
	}

	${isGateUp ? `let oc0 = wg.x * ${Q25_PREFILL_BN_GATEUP}u + (tx << 1u);\n\tlet oc1 = oc0 + 1u;` : `let outBase = rawRowBlock + (tx << 2u);`}
${storeLines}
}`;
}

/** Zero-LUT 2D shared-memory `vec4<f16>` `BK=64` Q2.5_G64 prefill `gate_up` + SiTU shader (`TILE_M=8`, 9,856 B smem, 5 storage buffers). */
export function q25PrefillGateUpF16WGSL(opts: Q25PrefillF16PipelineOptions = {}): string {
	return emitQ25PrefillTiledF16Shader(true, 8, opts.gateCap ?? 4.0, opts.upCap ?? 25.0, resolveQ25CompactMode(opts));
}

/** Zero-LUT 2D shared-memory `vec4<f16>` `BK=64` Q2.5_G64 prefill `down` shader (`TILE_M=8`, 9,888 B smem, 6 storage buffers). */
export function q25PrefillDownF16WGSL(compact19: Q25CompactMode = false): string {
	return emitQ25PrefillTiledF16Shader(false, 8, 4.0, 25.0, compact19);
}

/** Zero-LUT 2D shared-memory `vec4<f16>` `BK=64` Q2.5_G64 prefill `gate_up` + SiTU shader (`TILE_M=16`, 11,008 B smem, 0-ULP vs M8). */
export function q25PrefillGateUpM16F16WGSL(opts: Q25PrefillF16PipelineOptions = {}): string {
	return emitQ25PrefillTiledF16Shader(true, 16, opts.gateCap ?? 4.0, opts.upCap ?? 25.0, resolveQ25CompactMode(opts));
}

/** Zero-LUT 2D shared-memory `vec4<f16>` `BK=64` Q2.5_G64 prefill `down` shader (`TILE_M=16`, 11,072 B smem, 0-ULP vs M8). */
export function q25PrefillDownM16F16WGSL(compact19: Q25CompactMode = false): string {
	return emitQ25PrefillTiledF16Shader(false, 16, 4.0, 25.0, compact19);
}

/** Create zero-LUT 2D shared-memory `vec4<f16>` `BK=64` Q2.5_G64 prefill MoE pipelines (M8 >= 9,888 B, fast atomic M8 >= 10,240 B, M16 >= 11,072 B smem). */
export function createQ25PrefillF16Pipelines(
	device: GPUDevice,
	opts: Q25PrefillF16PipelineOptions = {},
): Q25PrefillF16Pipelines {
	const compact19 = resolveQ25CompactMode(opts);
	if (!device.features.has("shader-f16")) {
		throw new Error("createQ25PrefillF16Pipelines requires WebGPU feature shader-f16");
	}
	const maxSmem = device.limits.maxComputeWorkgroupStorageSize;
	if (maxSmem < Q25_PREFILL_M8_SMEM_BYTES) {
		throw new Error(
			`createQ25PrefillF16Pipelines requires >= ${Q25_PREFILL_M8_SMEM_BYTES} B workgroup storage (device has ${maxSmem} B)`,
		);
	}
	const mk = (label: string, code: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
		});
	const c19Suffix = compact19 === "compact20" ? "_c20" : compact19 ? "_c19" : "";
	const hasFastM8 = maxSmem >= Q25_BUILD_TILES_FAST_SMEM_BYTES;
	const hasM16 = maxSmem >= Q25_PREFILL_M16_SMEM_BYTES;
	return {
		buildTilesFastM8: hasFastM8 ? mk("q25_prefill_build_tiles_fast_m8", Q25_BUILD_TILES_FAST_M8_WGSL) : null,
		buildTilesM16: hasM16 ? mk("q25_prefill_build_tiles_m16", Q25_BUILD_TILES_M16_WGSL) : null,
		gateUpM8: mk(`q25_prefill_f16_bk64_gate_up_m8${c19Suffix}`, q25PrefillGateUpF16WGSL(opts)),
		downM8: mk(`q25_prefill_f16_bk64_down_m8${c19Suffix}`, q25PrefillDownF16WGSL(compact19)),
		gateUpM16: hasM16 ? mk(`q25_prefill_f16_bk64_gate_up_m16${c19Suffix}`, q25PrefillGateUpM16F16WGSL(opts)) : null,
		downM16: hasM16 ? mk(`q25_prefill_f16_bk64_down_m16${c19Suffix}`, q25PrefillDownM16F16WGSL(compact19)) : null,
	};
}
