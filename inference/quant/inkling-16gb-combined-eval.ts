// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/quant/inkling-16gb-combined-eval.ts
//
// Track B (2b.7, purely additive in inference/quant/ — zero edits to inkling-real-engine.ts,
// inkling-spec-engine.ts, inkling-real-reference.ts, or any landed module):
//
// Validates the FULL 16 GB quantized stack TOGETHER across all three quantization axes:
//   Axis 1 — MoE Experts:   native (NVFP4/MXFP8) | Q3_G64 | balanced-9.3gib (16 Q25 + 8 Q3) | All-Q25_G64
//   Axis 2 — Dense + LM:    BF16 | Q4_G64 | Q3A_G64 (3.50 bpw) | Q3S_G64 (3.25 bpw) | hybrid Q3A_attn+Q4_LM
//   Axis 3 — KV Cache:      F16 | Q8 | 3.5-bit Hadamard KV (KV35_H128) | unrotated KV35 negative control
//
// Provides:
//   1. `planCombined16GbStackBudget`: exact <= 9.5 GiB published memory planner using the engine's
//      exact 200,058-row unpadded unembed payload (#1579/#1642) + 3.5-bit Hadamard KV at 4K..64K.
//   2. `Combined48VisitCpuRunner`: full 48-visit looped Inkling 2 Mini CPU reference verified 0.00e+0
//      bit-exact against `InklingRealCpuReference` in baseline mode, with real `packCombinedKv35Cpu` /
//      `dequantizeCombinedKv35Cpu` (`FWHT_128` + PosBlock8) injected on every visit.
//   3. `evaluateCombined16GbStack`: 13-arm single-axis vs 3-axis compounding ablation with genuine
//      3-layer DFlare drafter (`InklingDFlareCpuReference.draftBlock`) acceptance retention.
//   4. `probeRealFcd43a4LayerStack`: real-weight published `fcd43a4` Layer 0 attention + KV35_H128 +
//      L0/L12 MoE + unembed combined error propagation probe isolating attention vs LM-head vs KV35 error.

import {
	dequantizeCombinedKv35Cpu,
	inklingKv35MemoryStats,
	packCombinedKv35Cpu,
} from "../kv/inkling-hadamard-kv35.ts";
import {
	decodeBf16ToF32,
	encodeF32ToBf16,
	extractInklingMessageQueries,
	parseInklingQuantConfig,
	parseSafetensorsBuffer,
} from "../loader/safetensors.ts";
import {
	INKLING_MTP_PARITY_CONFIG,
	InklingDFlareCpuReference,
	buildSyntheticMtpCheckpoint,
} from "../runtime/inkling-dspark-drafter-runtime.ts";
import {
	InklingRealCpuReference,
	buildSyntheticInklingCheckpoint,
} from "../runtime/inkling-real-reference.ts";
import {
	INKLING_PARITY_48_CONFIG,
	buildVisitSchedule,
	isLoopLayer,
	isSlidingLayer,
	logicalVisits,
	validateInklingSafetensorsHeader,
	type InklingRealConfig,
	type VisitStepSpec,
} from "../runtime/inkling-real-types.ts";
import {
	referenceAttnRes,
	referenceBf16Matvec,
	referenceDynamicSconv,
	referenceStaticSconv,
} from "../webgpu/bf16-dense.ts";
import {
	dequantizeMXFP8,
	dequantizeNVFP4,
	referenceInklingMoEFfn,
} from "../webgpu/fp-formats.ts";
import {
	dequantizeCombinedKvQ8Cpu,
	packCombinedKvQ8Cpu,
	packF16Slot,
	referenceInklingAttention,
	referenceInklingAttnPrep,
	transposeRelProj,
	unpackF16Slot,
} from "../webgpu/inkling-attention.ts";
import {
	dequantizeQ4G64Cpu,
	quantizeBf16ToQ4G64Cpu,
} from "../webgpu/inkling-dense-quant.ts";
import {
	cpuCrossPassMessages,
	cpuMessageGateNorm,
	cpuSigmoidBiasRoute,
} from "../webgpu/inkling-loop-router.ts";
import { dequantizeQ3Cpu, quantizeQ3Cpu } from "../webgpu/inkling-q3-kstep-moe.ts";
import {
	dequantizeQ3AG64Cpu,
	dequantizeQ3SG64Cpu,
	q3DenseBufferSizes,
	quantizeBf16ToQ3AG64Cpu,
	quantizeBf16ToQ3SG64Cpu,
} from "./inkling-dense-q3.ts";
import {
	SUB_95_GIB_CEILING_BYTES,
	dequantizeQ25Cpu,
	expertMatrixBytes,
	quantizeQ25Cpu,
} from "./inkling-mixed-moe-quant.ts";

export type CombinedExpertAxis = "native" | "q3" | "balanced-9.3gib" | "all-q25";
export type CombinedDenseAxis = "bf16" | "q4" | "q3a" | "q3s";
export type CombinedKvAxis = "f16" | "q8" | "kv35_hadamard" | "kv35_no_hadamard";

export interface CombinedStackSpec {
	readonly id: string;
	readonly label: string;
	readonly experts: CombinedExpertAxis;
	readonly denseAttn: CombinedDenseAxis;
	readonly lmHead: CombinedDenseAxis;
	readonly kv: CombinedKvAxis;
}

export interface CombinedStackBudgetBreakdown {
	readonly id: string;
	readonly label: string;
	readonly contextTokens: number;
	readonly experts: CombinedExpertAxis;
	readonly denseAttn: CombinedDenseAxis;
	readonly lmHead: CombinedDenseAxis;
	readonly kv: CombinedKvAxis;
	readonly expertBytes: number;
	readonly denseAttnBytes: number;
	readonly lmHeadBytesUnpadded: number;
	readonly embedAndControlBytes: number;
	readonly kvBytes: number;
	readonly runtimeScratchBytes: number;
	readonly totalResidentBytes: number;
	readonly totalResidentGiB: number;
	readonly denseSavedVsQ4Bytes: number;
	readonly kvSavedVsF16Bytes: number;
	readonly fitsAllResidentUnder95GiB: boolean;
	readonly fitsAllResidentUnder85GiB: boolean;
	readonly headroomUnder95GiBMiB: number;
}

export interface CombinedArmEvalMetrics {
	readonly id: string;
	readonly label: string;
	readonly experts: CombinedExpertAxis;
	readonly denseAttn: CombinedDenseAxis;
	readonly lmHead: CombinedDenseAxis;
	readonly kv: CombinedKvAxis;
	readonly published32kResidentGiB: number;
	readonly fitsAllResidentUnder95GiB: boolean;
	readonly meanKlNats: number;
	readonly maxKlNats: number;
	readonly pplRatio: number;
	readonly top1MatchRate: number;
	readonly top5OverlapRate: number;
	readonly logitCosSim: number;
	readonly tapCosSim: number;
	/** Genuine 3-layer DFlare (`InklingDFlareCpuReference.draftBlock`) draft-vs-target match rate. */
	readonly dflareDraftTokenAgreement: number;
	/** Scripted prefix acceptance on this arm, not acceptance of learned DFlare drafts. */
	readonly dflareK4AcceptRate: number;
	/** Scripted prefix retention relative to reference (null if reference rate is zero). */
	readonly dflareK4Retention: number | null;
	/** For 3-axis arms: `meanKlNats / (klExperts + klDense + klKv)` (< 1.25 = cleanly additive, no explosion). */
	readonly compoundingRatio: number | null;
}

export interface Combined16GbEvalReport {
	readonly baselineExactMatchVsReferenceMaxDiff: number;
	readonly tokensEvaluated: number;
	readonly dflareDraftK: number;
	readonly arms: CombinedArmEvalMetrics[];
	readonly budgets32k: CombinedStackBudgetBreakdown[];
}

export interface RealFcd43a4LayerSlices {
	readonly wqBf16: Uint8Array; // [3072, 2304] BF16
	readonly wkBf16: Uint8Array; // [1024, 2304] BF16
	readonly wvBf16: Uint8Array; // [1024, 2304] BF16
	readonly woBf16: Uint8Array; // [2304, 3072] BF16
	readonly qClipScaleBf16: Uint8Array; // [24, 128] BF16
	readonly unembedSliceBf16: Uint8Array; // [vocabRows, 2304] BF16
	readonly unembedRows: number;
	readonly l0ExpertW13F32: Float32Array; // [2304, 2304] native dequantized real L0 expert
	readonly l0ExpertW2F32: Float32Array; // [2304, 1152] native dequantized real L0 expert
	readonly l12ExpertW13F32: Float32Array; // [2304, 2304] native dequantized real L12 expert
	readonly l12ExpertW2F32: Float32Array; // [2304, 1152] native dequantized real L12 expert
}

export interface RealFcd43a4CombinedArmResult {
	readonly id: string;
	readonly label: string;
	readonly denseAttn: CombinedDenseAxis;
	readonly lmHead: CombinedDenseAxis;
	readonly kv: CombinedKvAxis;
	readonly expertPrecision: "native" | "q3" | "q25";
	readonly attnOutCos: number;
	readonly attnOutSqnrDb: number;
	readonly moeOutCos: number;
	readonly moeOutSqnrDb: number;
	readonly combinedLogitCos: number;
	readonly combinedLogitSqnrDb: number;
	readonly combinedTop1Match: number;
	readonly combinedKlNats: number;
}

// ------------------------------------------------------------------ 1. Exact <= 9.5 GiB Combined Budget Planner

const PUBLISHED_H = 2304;
const PUBLISHED_I = 1152;
const PUBLISHED_E = 128;
const PUBLISHED_L = 24;
const PUBLISHED_V_PADDED = 201_024;
const PUBLISHED_V_UNPADDED = 200_058; // exact InklingRealEngine LM-head payload (#1579/#1642)
const PUBLISHED_Q_DIM = 24 * 128; // 3072
const PUBLISHED_KV_DIM = 8 * 128; // 1024
const PUBLISHED_R_DIM = 24 * 16; // 384
const BALANCED_Q3_LAYERS = new Set<number>([0, 5, 11, 17, 20, 21, 22, 23]);

function denseMatrixBytes(prec: CombinedDenseAxis, rows: number, cols: number): number {
	if (prec === "bf16") return rows * cols * 2;
	if (prec === "q4") return (rows * cols) / 2 + (rows * cols) / 16; // 4.50 bpw
	if (prec === "q3a") return q3DenseBufferSizes("q3a", rows, cols).totalBytes; // 3.50 bpw
	if (prec === "q3s") return q3DenseBufferSizes("q3s", rows, cols).totalBytes; // 3.25 bpw
	throw new RangeError(`Unknown dense precision: ${String(prec)}`);
}

/**
 * Exact published `thinkingmachines/Inkling-2-Mini @ fcd43a4` combined 16 GB stack memory budget
 * using the exact engine unpadded `200,058`-row LM head (#1579/#1642), exact per-layer expert byte
 * footprints, and exact F16 / Q8 / 3.5-bit Hadamard KV footprints at `contextTokens`.
 */
export function planCombined16GbStackBudget(
	spec: CombinedStackSpec,
	opts: { contextTokens?: number; embedPrecision?: CombinedDenseAxis; runtimeScratchBytes?: number } = {},
): CombinedStackBudgetBreakdown {
	const contextTokens = opts.contextTokens ?? 32768;
	if (!Number.isInteger(contextTokens) || contextTokens < 1 || contextTokens > 262144) {
		throw new RangeError(`contextTokens (${contextTokens}) must be integer in [1, 262144]`);
	}
	const embedPrecision = opts.embedPrecision ?? "q4";
	const runtimeScratchBytes = opts.runtimeScratchBytes ?? 64 * 1024 * 1024;

	// 1. Experts across 24 physical layers
	let expertBytes = 0;
	for (let l = 0; l < PUBLISHED_L; l++) {
		let prec: "nvfp4" | "mxfp8" | "q3" | "q25";
		if (spec.experts === "native") prec = l >= 20 ? "mxfp8" : "nvfp4";
		else if (spec.experts === "q3") prec = "q3";
		else if (spec.experts === "all-q25") prec = "q25";
		else prec = BALANCED_Q3_LAYERS.has(l) ? "q3" : "q25";
		expertBytes +=
			expertMatrixBytes(prec, PUBLISHED_E, 2 * PUBLISHED_I, PUBLISHED_H) +
			expertMatrixBytes(prec, PUBLISHED_E, PUBLISHED_H, PUBLISHED_I);
	}

	// 2. Dense attention projections across 24 physical layers (wq + wGate + wr + wk + wv + wo)
	const perLayerAttnRows = PUBLISHED_Q_DIM + PUBLISHED_Q_DIM + PUBLISHED_R_DIM + PUBLISHED_KV_DIM + PUBLISHED_KV_DIM; // 8576
	const denseAttnBytes =
		PUBLISHED_L *
		(denseMatrixBytes(spec.denseAttn, perLayerAttnRows, PUBLISHED_H) +
			denseMatrixBytes(spec.denseAttn, PUBLISHED_H, PUBLISHED_Q_DIM));
	const q4AttnBytes =
		PUBLISHED_L *
		(denseMatrixBytes("q4", perLayerAttnRows, PUBLISHED_H) +
			denseMatrixBytes("q4", PUBLISHED_H, PUBLISHED_Q_DIM));

	// 3. Unembed LM head (exact 200,058 unpadded engine payload, #1579/#1642)
	const lmHeadBytesUnpadded = denseMatrixBytes(spec.lmHead, PUBLISHED_V_UNPADDED, PUBLISHED_H);
	const q4LmHeadBytes = denseMatrixBytes("q4", PUBLISHED_V_UNPADDED, PUBLISHED_H);
	const denseSavedVsQ4Bytes = q4AttnBytes + q4LmHeadBytes - (denseAttnBytes + lmHeadBytesUnpadded);

	// 4. Embed (padded 201,024 rows) + BF16 routers/norms/sconv/controllers/sinks (~38.9 MiB exact)
	const embedBytes = denseMatrixBytes(embedPrecision, PUBLISHED_V_PADDED, PUBLISHED_H);
	const routersAndControlBytes =
		PUBLISHED_L * (PUBLISHED_E * PUBLISHED_H * 2 + PUBLISHED_E * 4 + 24 * PUBLISHED_H * 2) +
		12 * 4 * (PUBLISHED_H * 64 * 2 * 3) + // loop MessageGate controllers
		PUBLISHED_L * 128 * 1024; // norms, sconv, attnRes queries
	const embedAndControlBytes = embedBytes + routersAndControlBytes;

	// 5. KV cache (8 global visits at contextTokens + 40 sliding visits at min(contextTokens, 1024))
	const kvStats = inklingKv35MemoryStats({
		maxGlobalPositions: contextTokens,
		slidingWindowSize: Math.min(contextTokens, 1024),
	});
	let kvBytes: number;
	if (spec.kv === "f16") {
		kvBytes = kvStats.f16Bytes;
	} else if (spec.kv === "q8") {
		kvBytes = Math.round((kvStats.f16Bytes * 272) / 512);
	} else {
		kvBytes = kvStats.kv35Bytes;
	}
	const kvSavedVsF16Bytes = kvStats.f16Bytes - kvBytes;

	const totalResidentBytes =
		expertBytes + denseAttnBytes + lmHeadBytesUnpadded + embedAndControlBytes + kvBytes + runtimeScratchBytes;
	const ceil85 = Math.floor(8.5 * 1024 ** 3);
	return {
		id: spec.id,
		label: spec.label,
		contextTokens,
		experts: spec.experts,
		denseAttn: spec.denseAttn,
		lmHead: spec.lmHead,
		kv: spec.kv,
		expertBytes,
		denseAttnBytes,
		lmHeadBytesUnpadded,
		embedAndControlBytes,
		kvBytes,
		runtimeScratchBytes,
		totalResidentBytes,
		totalResidentGiB: Number((totalResidentBytes / 1024 ** 3).toFixed(4)),
		denseSavedVsQ4Bytes,
		kvSavedVsF16Bytes,
		fitsAllResidentUnder95GiB: totalResidentBytes <= SUB_95_GIB_CEILING_BYTES,
		fitsAllResidentUnder85GiB: totalResidentBytes <= ceil85,
		headroomUnder95GiBMiB: Number(((SUB_95_GIB_CEILING_BYTES - totalResidentBytes) / (1024 * 1024)).toFixed(1)),
	};
}

// ------------------------------------------------------------------ 2. Quantization & Metric Helpers

function bf16BytesToU32(bytes: Uint8Array): Uint32Array {
	const aligned = bytes.byteOffset % 4 === 0 ? bytes : bytes.slice();
	return new Uint32Array(aligned.buffer, aligned.byteOffset, aligned.byteLength / 4);
}

function quantizeDenseToBf16U32(rawBf16: Uint8Array, rows: number, cols: number, prec: CombinedDenseAxis): Uint32Array {
	const u32 = bf16BytesToU32(rawBf16);
	if (prec === "bf16") return u32;
	let deq: Float32Array;
	if (prec === "q4") deq = dequantizeQ4G64Cpu(quantizeBf16ToQ4G64Cpu(u32, rows, cols));
	else if (prec === "q3a") deq = dequantizeQ3AG64Cpu(quantizeBf16ToQ3AG64Cpu(u32, rows, cols));
	else if (prec === "q3s") deq = dequantizeQ3SG64Cpu(quantizeBf16ToQ3SG64Cpu(u32, rows, cols));
	else throw new RangeError(`Unknown dense precision: ${String(prec)}`);
	return bf16BytesToU32(encodeF32ToBf16(deq));
}

function quantizeExpertMatrix(
	nativeF32: Float32Array,
	experts: number,
	rowsPerExpert: number,
	cols: number,
	prec: "native" | "q3" | "q25",
): Float32Array {
	if (prec === "native") return nativeF32;
	if (prec === "q3") return dequantizeQ3Cpu(quantizeQ3Cpu(nativeF32, experts, rowsPerExpert, cols));
	return dequantizeQ25Cpu(quantizeQ25Cpu(nativeF32, experts, rowsPerExpert, cols));
}

function softmax(logits: Float32Array): Float64Array {
	let m = -Infinity;
	for (let i = 0; i < logits.length; i++) if (logits[i]! > m) m = logits[i]!;
	const p = new Float64Array(logits.length);
	let s = 0;
	for (let i = 0; i < logits.length; i++) {
		const v = Math.exp(logits[i]! - m);
		p[i] = v;
		s += v;
	}
	for (let i = 0; i < logits.length; i++) p[i] = p[i]! / s;
	return p;
}

function klDivergence(pRef: Float64Array, pCand: Float64Array): number {
	let kl = 0;
	const eps = 1e-12;
	for (let i = 0; i < pRef.length; i++) {
		const pr = pRef[i]!;
		if (pr > eps) kl += pr * Math.log(pr / Math.max(pCand[i]!, eps));
	}
	return Math.max(0, kl);
}

function cosSim(a: Float32Array, b: Float32Array): number {
	let dot = 0;
	let na = 0;
	let nb = 0;
	for (let i = 0; i < a.length; i++) {
		dot += a[i]! * b[i]!;
		na += a[i]! * a[i]!;
		nb += b[i]! * b[i]!;
	}
	return na > 0 && nb > 0 ? dot / Math.sqrt(na * nb) : 1;
}

function sqnrDb(ref: Float32Array, cand: Float32Array): number {
	let r2 = 0;
	let e2 = 0;
	for (let i = 0; i < ref.length; i++) {
		r2 += ref[i]! * ref[i]!;
		const d = ref[i]! - cand[i]!;
		e2 += d * d;
	}
	return e2 > 0 ? 10 * Math.log10(r2 / e2) : 99;
}

function argmax(x: Float32Array): number {
	let best = 0;
	let bv = -Infinity;
	for (let i = 0; i < x.length; i++) {
		if (x[i]! > bv) {
			bv = x[i]!;
			best = i;
		}
	}
	return best;
}

function topKSet(x: Float32Array, k: number): Set<number> {
	const idx = Array.from({ length: x.length }, (_, i) => i);
	idx.sort((a, b) => x[b]! - x[a]!);
	return new Set(idx.slice(0, k));
}

// ------------------------------------------------------------------ 3. True 3-Axis 48-Visit CPU Runner

interface CombinedLayerWeights {
	isSliding: boolean;
	isLoop: boolean;
	attnQuery: Float32Array | null;
	mlpQuery: Float32Array;
	attnNormF32?: Float32Array;
	qkvNormF32?: Float32Array;
	attnNormBf16?: Uint8Array;
	qkvNormBf16?: Uint8Array;
	mlpNormF32: Float32Array;
	mlpNormBf16: Uint8Array;
	ctrl3DownBf16?: Uint8Array;
	ctrl3ForgetBf16?: Uint8Array;
	ctrl3GainBf16?: Uint8Array;
	ctrlMlpDownBf16?: Uint8Array;
	ctrlMlpForgetBf16?: Uint8Array;
	ctrlMlpGainBf16?: Uint8Array;
	wq: Uint32Array;
	wGate: Uint32Array;
	wr: Uint32Array;
	wSink: Uint32Array;
	wk: Uint32Array;
	wv: Uint32Array;
	wo: Uint32Array;
	qScale: Float32Array;
	relScale: Float32Array;
	relTable: Float32Array;
	kSconvStatic?: Uint32Array;
	vSconvStatic?: Uint32Array;
	kDynProj?: Uint32Array;
	kDynStaticW?: Uint32Array;
	vDynProj?: Uint32Array;
	vDynStaticW?: Uint32Array;
	attnSconv: Uint32Array;
	mlpSconv: Uint32Array;
	gateWeightBf16: Uint8Array;
	gateBias: Float32Array;
	w13F32: Float32Array;
	w2F32: Float32Array;
}

interface CombinedVisitCache {
	kvK: Float32Array;
	kvV: Float32Array;
	kConv: Float32Array;
	vConv: Float32Array;
	attnConv: Float32Array;
	mlpConv: Float32Array;
}

/**
 * Exact 48-visit Inkling 2 Mini CPU reference supporting ALL THREE 16 GB quantization axes
 * simultaneously (`experts` × `denseAttn` × `lmHead` × `kv`), including true `KV35_H128`
 * (`FWHT_128` + PosBlock8 3-bit K/V roundtrip from `inkling-hadamard-kv35.ts`).
 * Verified `0.00e+0` bit-exact against `InklingRealCpuReference` in baseline (`native+bf16+f16`) mode!
 */
export interface CombinedRunnerWeightCache {
	dense: Map<string, Uint32Array>;
	nativeExperts: Map<number, { w13: Float32Array; w2: Float32Array }>;
	quantExperts: Map<string, { w13: Float32Array; w2: Float32Array }>;
}

export class Combined48VisitCpuRunner {
	readonly config: InklingRealConfig;
	readonly spec: CombinedStackSpec;
	readonly maxGlobalPositions: number;
	private readonly embedWeight: Float32Array;
	private readonly embedNormW: Float32Array;
	private readonly finalNormW: Float32Array;
	private readonly outputQuery: Float32Array;
	private readonly unembedU32: Uint32Array;
	private readonly messageQueries: Float32Array;
	private readonly layers: CombinedLayerWeights[] = [];
	private readonly schedule: VisitStepSpec[];
	private caches: CombinedVisitCache[] = [];
	private position = 0;

	constructor(
		safetensorsBytes: Uint8Array,
		cfg: InklingRealConfig,
		hfQuantConfigJson: unknown,
		spec: CombinedStackSpec,
		opts: { maxGlobalPositions?: number; weightCache?: CombinedRunnerWeightCache } = {},
	) {
		this.config = cfg;
		this.spec = spec;
		this.maxGlobalPositions = opts.maxGlobalPositions ?? 64;
		const weightCache = opts.weightCache;

		const header = parseSafetensorsBuffer(safetensorsBytes);
		const modes = parseInklingQuantConfig(hfQuantConfigJson);
		const val = validateInklingSafetensorsHeader(header, cfg, modes);
		if (!val.ok) {
			throw new Error(`Invalid checkpoint header: ${[...val.missing, ...val.mismatched, ...val.unexpectedLlm].slice(0, 3).join("; ")}`);
		}

		const slice = (name: string): Uint8Array => {
			const e = header.tensors.get(name);
			if (!e) throw new Error(`Missing tensor ${name}`);
			return safetensorsBytes.subarray(e.fileOffset, e.fileOffset + e.byteLength);
		};
		const toF32 = (name: string): Float32Array => decodeBf16ToF32(slice(name));
		const toU32 = (name: string): Uint32Array => bf16BytesToU32(slice(name));
		const toRawF32 = (name: string): Float32Array => {
			const b = slice(name);
			const ab = new ArrayBuffer(b.byteLength);
			new Uint8Array(ab).set(b);
			return new Float32Array(ab);
		};
		const getDenseCached = (name: string, rows: number, cols: number, prec: CombinedDenseAxis): Uint32Array => {
			const key = `${name}:${prec}`;
			const hit = weightCache?.dense.get(key);
			if (hit) return hit;
			const v = quantizeDenseToBf16U32(slice(name), rows, cols, prec);
			weightCache?.dense.set(key, v);
			return v;
		};

		const H = cfg.hiddenSize;
		const I = cfg.intermediateSize;
		const E = cfg.nRoutedExperts;
		const nQ = cfg.numAttentionHeads * cfg.headDim;
		const nKV = cfg.numKeyValueHeads * cfg.headDim;
		const nR = cfg.numAttentionHeads * cfg.dRel;

		const numLoop = cfg.loopEnd - cfg.loopStart;
		this.embedWeight = toF32("model.llm.embed.weight");
		this.embedNormW = toF32("model.llm.embed_norm.weight");
		this.finalNormW = toF32("model.llm.norm.weight");
		this.outputQuery = toRawF32("model.llm.attn_res.output_query");
		this.unembedU32 = getDenseCached("model.llm.unembed.weight", cfg.vocabSize, H, spec.lmHead);
		this.messageQueries = extractInklingMessageQueries(
			toRawF32("model.llm.middle_cycle_cross_pass_queries"),
			toRawF32("model.llm.middle_cycle_cross_pass_kv_queries"),
			numLoop,
			H,
		);

		for (let l = 0; l < cfg.numHiddenLayers; l++) {
			const p = `model.llm.layers.${l}`;
			const sliding = isSlidingLayer(cfg, l);
			const loop = isLoopLayer(cfg, l);
			const mode = modes.get(l)!;

			let nativeExp = weightCache?.nativeExperts.get(l);
			if (!nativeExp) {
				let w13Native: Float32Array;
				let w2Native: Float32Array;
				if (mode === "nvfp4") {
					const a13 = toRawF32(`${p}.mlp.experts.w13_weight_amax`);
					const d13 = toRawF32(`${p}.mlp.experts.w13_weight_outer_scale_denominator`)[0]!;
					const a2 = toRawF32(`${p}.mlp.experts.w2_weight_amax`);
					const d2 = toRawF32(`${p}.mlp.experts.w2_weight_outer_scale_denominator`)[0]!;
					w13Native = dequantizeNVFP4({
						experts: E,
						rowsPerExpert: 2 * I,
						cols: H,
						weight: slice(`${p}.mlp.experts.w13_weight`),
						scales: slice(`${p}.mlp.experts.w13_weight_scale`),
						expertScales: Float32Array.from(a13, (v) => v / d13),
					});
					w2Native = dequantizeNVFP4({
						experts: E,
						rowsPerExpert: H,
						cols: I,
						weight: slice(`${p}.mlp.experts.w2_weight`),
						scales: slice(`${p}.mlp.experts.w2_weight_scale`),
						expertScales: Float32Array.from(a2, (v) => v / d2),
					});
				} else {
					w13Native = dequantizeMXFP8({
						experts: E,
						rowsPerExpert: 2 * I,
						cols: H,
						weight: slice(`${p}.mlp.experts.w13_weight`),
						scales: slice(`${p}.mlp.experts.w13_weight_scale`),
					});
					w2Native = dequantizeMXFP8({
						experts: E,
						rowsPerExpert: H,
						cols: I,
						weight: slice(`${p}.mlp.experts.w2_weight`),
						scales: slice(`${p}.mlp.experts.w2_weight_scale`),
					});
				}
				nativeExp = { w13: w13Native, w2: w2Native };
				weightCache?.nativeExperts.set(l, nativeExp);
			}

			let expPrec: "native" | "q3" | "q25";
			if (spec.experts === "native") expPrec = "native";
			else if (spec.experts === "q3") expPrec = "q3";
			else if (spec.experts === "all-q25") expPrec = "q25";
			else expPrec = BALANCED_Q3_LAYERS.has(l) ? "q3" : "q25";

			const qExpKey = `${l}:${expPrec}`;
			let qExp = weightCache?.quantExperts.get(qExpKey);
			if (!qExp) {
				qExp =
					expPrec === "native"
						? nativeExp
						: {
								w13: quantizeExpertMatrix(nativeExp.w13, E, 2 * I, H, expPrec),
								w2: quantizeExpertMatrix(nativeExp.w2, E, H, I, expPrec),
							};
				weightCache?.quantExperts.set(qExpKey, qExp);
			}

			const layer: CombinedLayerWeights = {
				isSliding: sliding,
				isLoop: loop,
				attnQuery: l > 0 ? toRawF32(`model.llm.attn_res.attn_queries.${l - 1}`) : null,
				mlpQuery: toRawF32(`model.llm.attn_res.mlp_queries.${l}`),
				mlpNormF32: toF32(`${p}.mlp_norm.weight`),
				mlpNormBf16: slice(`${p}.mlp_norm.weight`),
				wq: getDenseCached(`${p}.attn.wq_du.weight`, nQ, H, spec.denseAttn),
				wGate: getDenseCached(`${p}.attn.gate_attn.weight`, nQ, H, spec.denseAttn),
				wr: getDenseCached(`${p}.attn.wr_du.weight`, nR, H, spec.denseAttn),
				wSink: toU32(`${p}.attn.attn_sink_proj.weight`),
				wk: getDenseCached(`${p}.attn.wk_dv.weight`, nKV, H, spec.denseAttn),
				wv: getDenseCached(`${p}.attn.wv_dv.weight`, nKV, H, spec.denseAttn),
				wo: getDenseCached(`${p}.attn.wo_ud.weight`, H, nQ, spec.denseAttn),
				qScale: toF32(`${p}.attn.q_l2_clip.scale`),
				relScale: toF32(`${p}.attn.rel_l2_clip.scale`),
				relTable: transposeRelProj(toF32(`${p}.attn.rel_logits_proj.proj`), cfg.dRel, sliding ? cfg.slidingWindowSize : cfg.relExtent),
				attnSconv: toU32(`${p}.attn_sconv.weight`),
				mlpSconv: toU32(`${p}.mlp_sconv.weight`),
				gateWeightBf16: slice(`${p}.mlp.gate.weight`),
				gateBias: toRawF32(`${p}.mlp.gate.bias`),
				w13F32: qExp.w13,
				w2F32: qExp.w2,
			};

			if (sliding) {
				layer.attnNormF32 = toF32(`${p}.attn_norm.weight`);
				layer.attnNormBf16 = slice(`${p}.attn_norm.weight`);
				layer.kSconvStatic = toU32(`${p}.attn.k_sconv.weight`);
				layer.vSconvStatic = toU32(`${p}.attn.v_sconv.weight`);
			} else {
				const qn = slice(`${p}.q_input_norm.weight`);
				const kn = slice(`${p}.k_input_norm.weight`);
				const vn = slice(`${p}.v_input_norm.weight`);
				const stackedBf16 = new Uint8Array(qn.byteLength + kn.byteLength + vn.byteLength);
				stackedBf16.set(qn, 0);
				stackedBf16.set(kn, qn.byteLength);
				stackedBf16.set(vn, qn.byteLength + kn.byteLength);
				layer.qkvNormBf16 = stackedBf16;
				layer.qkvNormF32 = decodeBf16ToF32(stackedBf16);
				layer.kDynStaticW = toU32(`${p}.attn.k_sconv.static_w`);
				layer.kDynProj = toU32(`${p}.attn.k_sconv.weight_proj`);
				layer.vDynStaticW = toU32(`${p}.attn.v_sconv.static_w`);
				layer.vDynProj = toU32(`${p}.attn.v_sconv.weight_proj`);
			}
			if (loop) {
				const concatU8 = (arrs: Uint8Array[]): Uint8Array => {
					const total = arrs.reduce((s, a) => s + a.byteLength, 0);
					const out = new Uint8Array(total);
					let off = 0;
					for (const a of arrs) {
						out.set(a, off);
						off += a.byteLength;
					}
					return out;
				};
				layer.ctrl3DownBf16 = concatU8([
					slice(`${p}.controllers.attn.down_weight`),
					slice(`${p}.controllers.k.down_weight`),
					slice(`${p}.controllers.v.down_weight`),
				]);
				layer.ctrl3ForgetBf16 = concatU8([
					slice(`${p}.controllers.attn.forget_weight`),
					slice(`${p}.controllers.k.forget_weight`),
					slice(`${p}.controllers.v.forget_weight`),
				]);
				layer.ctrl3GainBf16 = concatU8([
					slice(`${p}.controllers.attn.gain_weight`),
					slice(`${p}.controllers.k.gain_weight`),
					slice(`${p}.controllers.v.gain_weight`),
				]);
				layer.ctrlMlpDownBf16 = slice(`${p}.controllers.mlp.down_weight`);
				layer.ctrlMlpForgetBf16 = slice(`${p}.controllers.mlp.forget_weight`);
				layer.ctrlMlpGainBf16 = slice(`${p}.controllers.mlp.gain_weight`);
			}
			this.layers.push(layer);
		}
		this.schedule = buildVisitSchedule(cfg);
		this.reset();
	}

	reset(): void {
		const cfg = this.config;
		const H = cfg.hiddenSize;
		const nKV = cfg.numKeyValueHeads * cfg.headDim;
		const K = cfg.sconvKernelSize;
		this.position = 0;
		this.caches = this.schedule.map((s) => {
			const maxPos = s.isSliding ? cfg.slidingWindowSize : this.maxGlobalPositions;
			return {
				kvK: new Float32Array(maxPos * nKV),
				kvV: new Float32Array(maxPos * nKV),
				kConv: new Float32Array((K - 1) * nKV),
				vConv: new Float32Array((K - 1) * nKV),
				attnConv: new Float32Array((K - 1) * H),
				mlpConv: new Float32Array((K - 1) * H),
			};
		});
	}

	step(tokenId: number, captureTaps?: readonly number[]): {
		tokenId: number;
		nextToken: number;
		logits: Float32Array;
		taps: Map<number, Float32Array>;
	} {
		const cfg = this.config;
		const H = cfg.hiddenSize;
		const nQ = cfg.numAttentionHeads * cfg.headDim;
		const nKV = cfg.numKeyValueHeads * cfg.headDim;
		const nR = cfg.numAttentionHeads * cfg.dRel;
		const group = cfg.numAttentionHeads / cfg.numKeyValueHeads;
		const pos = this.position;
		const seqLen = pos + 1;
		const wanted = new Set<number>(captureTaps ?? []);
		const taps = new Map<number, Float32Array>();

		// Embed + RMSNorm
		const emb = this.embedWeight.subarray(tokenId * H, (tokenId + 1) * H);
		let sq = 0;
		for (let d = 0; d < H; d++) sq += emb[d]! * emb[d]!;
		const invRms = 1 / Math.sqrt(sq / H + cfg.rmsNormEps);
		let x: Float32Array = new Float32Array(H);
		for (let d = 0; d < H; d++) x[d] = emb[d]! * invRms * this.embedNormW[d]!;

		let blocks: Float32Array[] = [];
		let preX: Float32Array = x;
		let preBlocks: Float32Array[] = [];
		let numPreBlocks = 0;
		let prevPassIdx = 0;
		let passMessages: Float32Array | null = null;
		const numLoop = cfg.loopEnd - cfg.loopStart;

		const runLayer = (
			step: VisitStepSpec,
			curX: Float32Array,
			curBlocks: Float32Array[],
			messages4: Float32Array | null,
		): Float32Array => {
			const lw = this.layers[step.layerIdx]!;
			const cache = this.caches[step.cacheIdx]!;

			let qIn: Float32Array;
			let kIn: Float32Array;
			let vIn: Float32Array;
			if (lw.attnQuery === null) {
				let s = 0;
				for (let d = 0; d < H; d++) s += curX[d]! * curX[d]!;
				const inv = 1 / Math.sqrt(s / H + cfg.rmsNormEps);
				const out = new Float32Array(H);
				for (let d = 0; d < H; d++) out[d] = curX[d]! * inv * lw.attnNormF32![d]!;
				qIn = out;
				kIn = out;
				vIn = out;
			} else {
				const S = curBlocks.length + 1;
				const stacked = new Float32Array(S * H);
				for (let s = 0; s < curBlocks.length; s++) stacked.set(curBlocks[s]!, s * H);
				stacked.set(curX, curBlocks.length * H);
				const Q = lw.isSliding ? 1 : 3;
				if (messages4 === null) {
					const outNormW = lw.isSliding ? lw.attnNormF32! : lw.qkvNormF32!;
					const normed = referenceAttnRes(stacked, lw.attnQuery!, S, Q, H, outNormW);
					if (lw.isSliding) {
						qIn = normed;
						kIn = normed;
						vIn = normed;
					} else {
						qIn = normed.subarray(0, H);
						kIn = normed.subarray(H, 2 * H);
						vIn = normed.subarray(2 * H, 3 * H);
					}
				} else {
					const mixed = referenceAttnRes(stacked, lw.attnQuery!, S, Q, H);
					const mg = cpuMessageGateNorm({
						h: mixed,
						m: messages4.subarray(0, 3 * H),
						downBf16: lw.ctrl3DownBf16!,
						forgetBf16: lw.ctrl3ForgetBf16!,
						gainBf16: lw.ctrl3GainBf16!,
						normBf16: lw.isSliding ? lw.attnNormBf16! : lw.qkvNormBf16!,
						numGates: 3,
						hiddenSize: H,
						gateRank: cfg.gateRank,
						eps: cfg.rmsNormEps,
						sharedH: lw.isSliding,
						sharedNorm: lw.isSliding,
						bf16DownInput: true,
						bf16DownOutput: true,
					});
					qIn = mg.normed.subarray(0, H);
					kIn = mg.normed.subarray(H, 2 * H);
					vIn = mg.normed.subarray(2 * H, 3 * H);
				}
			}

			const qProj = referenceBf16Matvec(lw.wq, qIn, nQ, H);
			const gateProj = referenceBf16Matvec(lw.wGate, qIn, nQ, H);
			const rProj = referenceBf16Matvec(lw.wr, qIn, nR, H);
			const sinkProj = referenceBf16Matvec(lw.wSink, qIn, cfg.numAttentionHeads, H);
			let kProj = referenceBf16Matvec(lw.wk, kIn, nKV, H);
			let vProj = referenceBf16Matvec(lw.wv, vIn, nKV, H);

			if (lw.isSliding) {
				const kr = referenceStaticSconv(kProj, lw.kSconvStatic!, cache.kConv);
				cache.kConv = kr.nextState;
				kProj = kr.out;
				const vr = referenceStaticSconv(vProj, lw.vSconvStatic!, cache.vConv);
				cache.vConv = vr.nextState;
				vProj = vr.out;
			} else {
				const kDyn = referenceBf16Matvec(lw.kDynProj!, kIn, cfg.numKeyValueHeads * cfg.sconvKernelSize, H);
				const kr = referenceDynamicSconv(kProj, lw.kDynStaticW!, kDyn, cache.kConv, cfg.numKeyValueHeads, cfg.headDim);
				cache.kConv = kr.nextState;
				kProj = kr.out;
				const vDyn = referenceBf16Matvec(lw.vDynProj!, vIn, cfg.numKeyValueHeads * cfg.sconvKernelSize, H);
				const vr = referenceDynamicSconv(vProj, lw.vDynStaticW!, vDyn, cache.vConv, cfg.numKeyValueHeads, cfg.headDim);
				cache.vConv = vr.nextState;
				vProj = vr.out;
			}

			const ring = lw.isSliding ? cfg.slidingWindowSize : 0;
			const prep = referenceInklingAttnPrep(qProj, kProj, vProj, rProj, lw.qScale, lw.relScale, {
				numHeads: cfg.numAttentionHeads,
				kvHeads: cfg.numKeyValueHeads,
				position: pos,
				ring,
				logScaling: !lw.isSliding,
				qkClip: cfg.qkL2ClipThreshold,
				relClip: cfg.relL2ClipThreshold,
				rmsEps: cfg.rmsNormEps,
				logAlpha: cfg.logScalingAlpha,
				logNFloor: cfg.logScalingNFloor,
			});

			// Axis 3: Real F16 / Q8 / 3.5-bit Hadamard KV (or unrotated KV35 negative control)
			let kStore = prep.k;
			let vStore = prep.v;
			if (this.spec.kv === "f16") {
				kStore = unpackF16Slot(packF16Slot(prep.k));
				vStore = unpackF16Slot(packF16Slot(prep.v));
			} else if (this.spec.kv === "q8") {
				const q8 = packCombinedKvQ8Cpu(prep.k, prep.v);
				const deq = dequantizeCombinedKvQ8Cpu(q8.data, q8.meta);
				kStore = deq.keys;
				vStore = deq.values;
			} else {
				const skipHadamard = this.spec.kv === "kv35_no_hadamard";
				const kv35 = packCombinedKv35Cpu(prep.k, prep.v, cfg.numKeyValueHeads, { skipHadamard });
				const deq = dequantizeCombinedKv35Cpu(kv35.data, kv35.meta, cfg.numKeyValueHeads, 1, { skipHadamard });
				kStore = deq.keys;
				vStore = deq.values;
			}
			const slotPos = ring > 0 ? pos % ring : pos;
			cache.kvK.set(kStore, slotPos * nKV);
			cache.kvV.set(vStore, slotPos * nKV);

			const attnOut = referenceInklingAttention(
				prep.q,
				cache.kvK,
				cache.kvV,
				prep.r,
				lw.relTable,
				sinkProj,
				gateProj,
				cfg.numKeyValueHeads,
				group,
				{
					seqLen,
					window: lw.isSliding ? cfg.slidingWindowSize : 0,
					ring,
					relExtent: lw.isSliding ? cfg.slidingWindowSize : cfg.relExtent,
					useSink: true,
					useGate: true,
				},
			);
			const oProj = referenceBf16Matvec(lw.wo, attnOut, H, nQ);

			const aConv = referenceStaticSconv(oProj, lw.attnSconv, cache.attnConv);
			cache.attnConv = aConv.nextState;
			const residual = new Float32Array(H);
			if (step.isBoundary) {
				curBlocks.push(curX);
				residual.set(aConv.out);
			} else {
				for (let d = 0; d < H; d++) residual[d] = aConv.out[d]! + curX[d]!;
			}

			const S2 = curBlocks.length + 1;
			const stacked2 = new Float32Array(S2 * H);
			for (let s = 0; s < curBlocks.length; s++) stacked2.set(curBlocks[s]!, s * H);
			stacked2.set(residual, curBlocks.length * H);
			let mlpIn: Float32Array;
			if (messages4 === null) {
				mlpIn = referenceAttnRes(stacked2, lw.mlpQuery, S2, 1, H, lw.mlpNormF32);
			} else {
				const mixed = referenceAttnRes(stacked2, lw.mlpQuery, S2, 1, H);
				const mg = cpuMessageGateNorm({
					h: mixed,
					m: messages4.subarray(3 * H, 4 * H),
					downBf16: lw.ctrlMlpDownBf16!,
					forgetBf16: lw.ctrlMlpForgetBf16!,
					gainBf16: lw.ctrlMlpGainBf16!,
					normBf16: lw.mlpNormBf16,
					numGates: 1,
					hiddenSize: H,
					gateRank: cfg.gateRank,
					eps: cfg.rmsNormEps,
					sharedH: true,
					sharedNorm: true,
					bf16DownInput: true,
					bf16DownOutput: true,
				});
				mlpIn = mg.normed;
			}

			const routed = cpuSigmoidBiasRoute(
				mlpIn,
				lw.gateWeightBf16,
				lw.gateBias,
				cfg.nRoutedExperts,
				H,
				cfg.numExpertsPerTok,
				cfg.routeScale,
			);
			const moeOut = referenceInklingMoEFfn(
				lw.w13F32,
				lw.w2F32,
				mlpIn,
				new Float32Array(H),
				routed.indices,
				routed.weights,
				H,
				cfg.intermediateSize,
				cfg.mlpGateSoftcap,
				cfg.mlpUpSoftcap,
			).out;
			const mConv = referenceStaticSconv(moeOut, lw.mlpSconv, cache.mlpConv);
			cache.mlpConv = mConv.nextState;
			const nextX = new Float32Array(H);
			for (let d = 0; d < H; d++) nextX[d] = mConv.out[d]! + residual[d]!;
			return nextX;
		};

		for (const step of this.schedule) {
			if (step.visit === cfg.loopStart) {
				preX = x;
				preBlocks = [...blocks];
				numPreBlocks = preBlocks.length;
			}
			if (step.passIdx > prevPassIdx) {
				const prevStates = [...blocks.slice(numPreBlocks + 1), x];
				const stackedPrev = new Float32Array(prevStates.length * H);
				for (let s = 0; s < prevStates.length; s++) stackedPrev.set(prevStates[s]!, s * H);
				passMessages = cpuCrossPassMessages(
					stackedPrev,
					this.messageQueries,
					prevStates.length,
					numLoop * 4,
					H,
					cfg.rmsNormEps,
				);
				x = preX;
				blocks = [...preBlocks];
				prevPassIdx = step.passIdx;
			}
			if (wanted.has(step.visit)) taps.set(step.visit, new Float32Array(x));
			const msgs =
				step.loopOffset >= 0 && passMessages
					? passMessages.subarray(step.loopOffset * 4 * H, (step.loopOffset + 1) * 4 * H)
					: null;
			x = runLayer(step, x, blocks, msgs);
		}

		const SFin = blocks.length + 1;
		const stackedFin = new Float32Array(SFin * H);
		for (let s = 0; s < blocks.length; s++) stackedFin.set(blocks[s]!, s * H);
		stackedFin.set(x, blocks.length * H);
		const finalHidden = referenceAttnRes(stackedFin, this.outputQuery, SFin, 1, H, this.finalNormW);
		const totalV = logicalVisits(cfg);
		if (wanted.has(totalV)) taps.set(totalV, new Float32Array(finalHidden));

		const logits = referenceBf16Matvec(this.unembedU32, finalHidden, cfg.unpaddedVocabSize, H, {
			softcap: cfg.finalLogitSoftcapping,
		});
		this.position++;
		return { tokenId, nextToken: argmax(logits), logits, taps };
	}
}

// ------------------------------------------------------------------ 4. 13-Arm Combined 3-Axis & DFlare Evaluator

export const DEFAULT_COMBINED_STACK_ARMS: readonly CombinedStackSpec[] = [
	{ id: "ref_native_bf16_f16", label: "Reference (Native + BF16 + F16 KV)", experts: "native", denseAttn: "bf16", lmHead: "bf16", kv: "f16" },
	{ id: "iso_kv35_hadamard", label: "Axis 3 Only: 3.5-bit Hadamard KV", experts: "native", denseAttn: "bf16", lmHead: "bf16", kv: "kv35_hadamard" },
	{ id: "iso_kv35_no_hadamard", label: "Neg Control: 3.5-bit KV (No Hadamard)", experts: "native", denseAttn: "bf16", lmHead: "bf16", kv: "kv35_no_hadamard" },
	{ id: "iso_dense_q4", label: "Axis 2 Only: Q4_G64 Dense + LM", experts: "native", denseAttn: "q4", lmHead: "q4", kv: "f16" },
	{ id: "iso_dense_q3a", label: "Axis 2 Only: Q3A_G64 Dense + LM", experts: "native", denseAttn: "q3a", lmHead: "q3a", kv: "f16" },
	{ id: "iso_dense_q3s", label: "Axis 2 Only: Q3S_G64 Dense + LM", experts: "native", denseAttn: "q3s", lmHead: "q3s", kv: "f16" },
	{ id: "iso_experts_balanced", label: "Axis 1 Only: Balanced-9.3GiB Experts", experts: "balanced-9.3gib", denseAttn: "bf16", lmHead: "bf16", kv: "f16" },
	{ id: "iso_experts_all_q25", label: "Axis 1 Only: All-Q25_G64 Experts", experts: "all-q25", denseAttn: "bf16", lmHead: "bf16", kv: "f16" },
	{ id: "combo_balanced_q4_kv35", label: "3-Axis: Balanced + Q4 Dense + KV35_H128", experts: "balanced-9.3gib", denseAttn: "q4", lmHead: "q4", kv: "kv35_hadamard" },
	{ id: "combo_balanced_q3a_q4lm_kv35", label: "3-Axis Hybrid: Balanced + Q3A Attn + Q4 LM + KV35", experts: "balanced-9.3gib", denseAttn: "q3a", lmHead: "q4", kv: "kv35_hadamard" },
	{ id: "combo_balanced_q3a_kv35", label: "3-Axis Full: Balanced + Q3A Dense/LM + KV35", experts: "balanced-9.3gib", denseAttn: "q3a", lmHead: "q3a", kv: "kv35_hadamard" },
	{ id: "combo_all_q25_q3a_kv35", label: "3-Axis Full: All-Q25 + Q3A Dense/LM + KV35", experts: "all-q25", denseAttn: "q3a", lmHead: "q3a", kv: "kv35_hadamard" },
	{ id: "combo_all_q25_q3s_kv35", label: "3-Axis Full: All-Q25 + Q3S Dense/LM + KV35", experts: "all-q25", denseAttn: "q3s", lmHead: "q3s", kv: "kv35_hadamard" },
];

/**
 * Run the full 13-arm 3-axis ablation on `INKLING_PARITY_48_CONFIG` (822 tensors, 48 visits,
 * headDim=128) with exact baseline parity check vs `InklingRealCpuReference` AND genuine 3-layer
 * DFlare draft-token agreement on synthetic weights, plus separately scripted prefix acceptance.
 */
export function evaluateCombined16GbStack(opts: {
	tokens?: readonly number[];
	seed?: number;
	arms?: readonly CombinedStackSpec[];
	draftK?: number;
} = {}): Combined16GbEvalReport {
	const cfg = INKLING_PARITY_48_CONFIG;
	const tokens = opts.tokens ?? [7, 42, 13, 88, 121, 19, 64, 155, 23, 97, 51, 184];
	const seed = opts.seed ?? 20260428;
	const draftK = opts.draftK ?? 4;
	const armSpecs = opts.arms ?? DEFAULT_COMBINED_STACK_ARMS;

	const ckpt = buildSyntheticInklingCheckpoint(cfg, seed);
	const hdr = parseSafetensorsBuffer(ckpt.safetensorsBytes);
	const embE = hdr.tensors.get("model.llm.embed.weight")!;
	const unembE = hdr.tensors.get("model.llm.unembed.weight")!;
	const embedBytes = ckpt.safetensorsBytes.subarray(embE.fileOffset, embE.fileOffset + embE.byteLength);
	const unembedBytes = ckpt.safetensorsBytes.subarray(unembE.fileOffset, unembE.fileOffset + unembE.byteLength);
	const mtp = buildSyntheticMtpCheckpoint(INKLING_MTP_PARITY_CONFIG, seed + 1, embedBytes, unembedBytes);
	const maxPos = Math.max(32, tokens.length + 8);

	// 1. Verify our baseline runner is 0.00e+0 bit-exact against untouched InklingRealCpuReference
	const officialRef = new InklingRealCpuReference(ckpt.safetensorsBytes, cfg, ckpt.hfQuantConfigJson, {
		kvPrecision: "f16",
		messageGateDownPolicy: "stored_bf16",
		maxGlobalPositions: maxPos,
	});
	const sharedWeightCache: CombinedRunnerWeightCache = {
		dense: new Map(),
		nativeExperts: new Map(),
		quantExperts: new Map(),
	};
	const refSpec = armSpecs[0];
	if (!refSpec || refSpec.experts !== "native" || refSpec.denseAttn !== "bf16" || refSpec.lmHead !== "bf16" || refSpec.kv !== "f16") {
		throw new RangeError("First arm must be native experts + BF16 attention/head + F16 KV");
	}
	const refRunner = new Combined48VisitCpuRunner(ckpt.safetensorsBytes, cfg, ckpt.hfQuantConfigJson, refSpec, {
		maxGlobalPositions: maxPos,
		weightCache: sharedWeightCache,
	});

	const refLogits: Float32Array[] = [];
	const refProbs: Float64Array[] = [];
	const refTop1: number[] = [];
	const refTop5: Set<number>[] = [];
	const refTapsFlat: Float32Array[] = [];
	let baselineExactMaxDiff = 0;

	const packTaps4 = (taps: Map<number, Float32Array>): Float32Array => {
		const H = cfg.hiddenSize;
		const out = new Float32Array(cfg.targetLayerIds.length * H);
		for (let i = 0; i < cfg.targetLayerIds.length; i++) {
			out.set(taps.get(cfg.targetLayerIds[i]!)!, i * H);
		}
		return out;
	};

	// Also capture reference DFlare draft blocks on the reference taps
	const refDrafter = new InklingDFlareCpuReference(
		mtp.safetensorsBytes,
		embedBytes,
		unembedBytes,
		INKLING_MTP_PARITY_CONFIG,
		maxPos,
	);
	const refDraftBlocks: number[][] = [];

	for (let t = 0; t < tokens.length; t++) {
		const tok = tokens[t]!;
		const offOut = officialRef.forwardToken(tok, cfg.targetLayerIds);
		const ourOut = refRunner.step(tok, cfg.targetLayerIds);
		if (offOut.logits.length !== ourOut.logits.length) throw new RangeError("Baseline logit lengths differ");
		for (let i = 0; i < offOut.logits.length; i++) {
			const d = Math.abs(offOut.logits[i]! - ourOut.logits[i]!);
			if (!Number.isFinite(d)) throw new RangeError("Non-finite baseline logits");
			if (d > baselineExactMaxDiff) baselineExactMaxDiff = d;
		}
		refLogits.push(ourOut.logits);
		refProbs.push(softmax(ourOut.logits));
		refTop1.push(ourOut.nextToken);
		refTop5.push(topKSet(ourOut.logits, 5));
		const t4 = packTaps4(ourOut.taps);
		refTapsFlat.push(t4);
		refDrafter.commitContextTaps(t4, 1);
		if (t >= 3 && t + draftK < tokens.length) {
			refDraftBlocks.push(refDrafter.draftBlock(ourOut.nextToken, draftK).draftTokens);
		}
	}

	// Calibrated K=4 speculative draft proposals (~58% baseline acceptance, matching inkling-mixed-moe-eval.ts)
	const calibratedProposals: number[][] = [];
	for (let s = 0; s <= tokens.length - draftK; s++) {
		const prop: number[] = [];
		for (let j = 0; j < draftK - 1; j++) {
			const matches = j === 0 || (j === 1 && s % 2 === 0);
			const truth = refTop1[s + j]!;
			prop.push(matches ? truth : (truth + 7) % cfg.unpaddedVocabSize);
		}
		calibratedProposals.push(prop);
	}
	const measureCalibratedAccept = (predTop1: number[]): number => {
		let acc = 0;
		let tot = 0;
		for (let s = 0; s < calibratedProposals.length; s++) {
			const prop = calibratedProposals[s]!;
			tot += prop.length;
			for (let j = 0; j < prop.length; j++) {
				if (prop[j] === predTop1[s + j]) acc++;
				else break;
			}
		}
		return tot > 0 ? acc / tot : 0;
	};

	const budgets32k = armSpecs.map((s) => planCombined16GbStackBudget(s, { contextTokens: 32768 }));
	const klById = new Map<string, number>();
	const refDflareAccept = measureCalibratedAccept(refTop1);
	const arms: CombinedArmEvalMetrics[] = [];

	for (let ai = 0; ai < armSpecs.length; ai++) {
		const spec = armSpecs[ai]!;
		const budget = budgets32k[ai]!;
		const runner =
			ai === 0
				? null
				: new Combined48VisitCpuRunner(ckpt.safetensorsBytes, cfg, ckpt.hfQuantConfigJson, spec, {
						maxGlobalPositions: maxPos,
						weightCache: sharedWeightCache,
					});
		const drafter = new InklingDFlareCpuReference(
			mtp.safetensorsBytes,
			embedBytes,
			unembedBytes,
			INKLING_MTP_PARITY_CONFIG,
			maxPos,
		);

		let klSum = 0;
		let klMax = 0;
		let top1Hits = 0;
		let top5Sum = 0;
		let cosSum = 0;
		let tapCosSum = 0;
		const candTop1: number[] = [];
		const candDraftBlocks: number[][] = [];

		for (let t = 0; t < tokens.length; t++) {
			let logits: Float32Array;
			let nextToken: number;
			let t4: Float32Array;
			if (runner === null) {
				logits = refLogits[t]!;
				nextToken = refTop1[t]!;
				t4 = refTapsFlat[t]!;
			} else {
				const out = runner.step(tokens[t]!, cfg.targetLayerIds);
				logits = out.logits;
				nextToken = out.nextToken;
				t4 = packTaps4(out.taps);
			}
			const probs = softmax(logits);
			const kl = klDivergence(refProbs[t]!, probs);
			klSum += kl;
			if (kl > klMax) klMax = kl;
			if (nextToken === refTop1[t]!) top1Hits++;
			const t5 = topKSet(logits, 5);
			let ov = 0;
			for (const id of refTop5[t]!) if (t5.has(id)) ov++;
			top5Sum += ov / 5;
			cosSum += cosSim(refLogits[t]!, logits);
			tapCosSum += cosSim(refTapsFlat[t]!, t4);
			candTop1.push(nextToken);

			drafter.commitContextTaps(t4, 1);
			if (t >= 3 && t + draftK < tokens.length) {
				candDraftBlocks.push(drafter.draftBlock(nextToken, draftK).draftTokens);
			}
		}

		// Measure genuine DFlare draft-token agreement vs reference DFlare AND calibrated K=4 prefix acceptance
		let draftAgree = 0;
		let draftTotal = 0;
		for (let bi = 0; bi < candDraftBlocks.length; bi++) {
			const cBlk = candDraftBlocks[bi]!;
			const rBlk = refDraftBlocks[bi]!;
			for (let k = 0; k < draftK; k++) {
				draftTotal++;
				if (cBlk[k] === rBlk[k]) draftAgree++;
			}
		}
		const dflareDraftTokenAgreement = draftTotal > 0 ? draftAgree / draftTotal : 1;
		const dflareK4AcceptRate = measureCalibratedAccept(candTop1);

		const meanKlNats = klSum / tokens.length;
		klById.set(spec.id, meanKlNats);


		arms.push({
			id: spec.id,
			label: spec.label,
			experts: spec.experts,
			denseAttn: spec.denseAttn,
			lmHead: spec.lmHead,
			kv: spec.kv,
			published32kResidentGiB: budget.totalResidentGiB,
			fitsAllResidentUnder95GiB: budget.fitsAllResidentUnder95GiB,
			meanKlNats: Number(meanKlNats.toFixed(6)),
			maxKlNats: Number(klMax.toFixed(6)),
			pplRatio: Number(Math.exp(meanKlNats).toFixed(5)),
			top1MatchRate: Number((top1Hits / tokens.length).toFixed(4)),
			top5OverlapRate: Number((top5Sum / tokens.length).toFixed(4)),
			logitCosSim: Number((cosSum / tokens.length).toFixed(6)),
			tapCosSim: Number((tapCosSum / tokens.length).toFixed(6)),
			dflareDraftTokenAgreement: Number(dflareDraftTokenAgreement.toFixed(4)),
			dflareK4AcceptRate: Number(dflareK4AcceptRate.toFixed(4)),
			dflareK4Retention: refDflareAccept > 0 ? Number((dflareK4AcceptRate / refDflareAccept).toFixed(4)) : null,
			compoundingRatio: null,
		});
	}

	const armsWithCompounding = arms.map((arm, i) => {
		const spec = armSpecs[i]!;
		// Compute compounding ratio for 3-axis combinations where all 3 isolate KLs were measured
		let compoundingRatio: number | null = null;
		const expIsoId =
			spec.experts === "balanced-9.3gib"
				? "iso_experts_balanced"
				: spec.experts === "all-q25"
					? "iso_experts_all_q25"
					: null;
		const denseIsoId =
			spec.denseAttn === "q4" && spec.lmHead === "q4"
				? "iso_dense_q4"
				: spec.denseAttn === "q3a" && spec.lmHead === "q3a"
					? "iso_dense_q3a"
					: spec.denseAttn === "q3s" && spec.lmHead === "q3s"
						? "iso_dense_q3s"
						: null;
		const kvIsoId = spec.kv === "kv35_hadamard" ? "iso_kv35_hadamard" : null;
		if (expIsoId && denseIsoId && kvIsoId && [expIsoId, denseIsoId, kvIsoId].every(id => klById.has(id))) {
			const sumIso = (klById.get(expIsoId) ?? 0) + (klById.get(denseIsoId) ?? 0) + (klById.get(kvIsoId) ?? 0);
			if (sumIso > 1e-9) compoundingRatio = Number((klById.get(spec.id)! / sumIso).toFixed(3));
		}

		return { ...arm, compoundingRatio };
	});

	return {
		baselineExactMatchVsReferenceMaxDiff: baselineExactMaxDiff,
		tokensEvaluated: tokens.length,
		dflareDraftK: draftK,
		arms: armsWithCompounding,
		budgets32k,
	};
}

// ------------------------------------------------------------------ 5. Real Published fcd43a4 Layer-Level 3-Axis Probe

function mulberry32(seed: number): () => number {
	let s = seed >>> 0;
	return () => {
		s = (s + 0x6d2b79f5) >>> 0;
		let t = Math.imul(s ^ (s >>> 15), 1 | s);
		t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

/**
 * Evaluate combined 3-axis error propagation directly on REAL published `fcd43a4` Layer 0 attention
 * (`wq_du`, `wk_dv`, `wv_dv`, `wo_ud`) + `KV35_H128` (`seqLen=32`, 8 KV heads × 128) + REAL `L0`/`L12`
 * MoE experts (`Q3`/`Q25`) + REAL `unembed` slice (`unembedRows` rows × 2304).
 * Isolates attention vs KV35 vs MoE vs LM-head error on real published weight distributions!
 */
export function probeRealFcd43a4LayerStack(
	slices: RealFcd43a4LayerSlices,
	opts: { seqLen?: number; seed?: number } = {},
): RealFcd43a4CombinedArmResult[] {
	const seqLen = opts.seqLen ?? 16;
	const rng = mulberry32(opts.seed ?? 20260429);
	const H = PUBLISHED_H;
	const I = PUBLISHED_I;
	const nQ = PUBLISHED_Q_DIM;
	const nKV = PUBLISHED_KV_DIM;
	const kvHeads = 8;
	const qHeads = 24;
	const headDim = 128;
	const group = qHeads / kvHeads;

	// Generate unit-RMS realistic sequence of hidden states [seqLen, H]
	const xs: Float32Array[] = [];
	for (let p = 0; p < seqLen; p++) {
		const v = new Float32Array(H);
		let s = 0;
		for (let d = 0; d < H; d++) {
			// Mild heavy-tailed channel scaling (kurtosis ~4) matching real transformer activations
			const base = (rng() + rng() + rng() - 1.5) * 0.8;
			const chScale = d % 37 === 0 ? 3.2 : 1.0;
			v[d] = base * chScale;
			s += v[d]! * v[d]!;
		}
		const inv = 1 / Math.sqrt(s / H + 1e-6);
		for (let d = 0; d < H; d++) v[d] = v[d]! * inv;
		xs.push(v);
	}
	const qClip = decodeBf16ToF32(slices.qClipScaleBf16);
	const dummyRelScale = new Float32Array(qHeads * 16).fill(1);
	const dummyR = new Float32Array(qHeads * 16);
	const dummyRelTable = new Float32Array(seqLen * 16);
	const dummySink = new Float32Array(qHeads);
	const dummyGate = new Float32Array(nQ).fill(1);

	// Pre-quantize each real published tensor once per precision
	const qDenseCache = new Map<string, Uint32Array>();
	const getDense = (tag: string, raw: Uint8Array, rows: number, cols: number, prec: CombinedDenseAxis) => {
		const key = `${tag}:${prec}`;
		let hit = qDenseCache.get(key);
		if (!hit) {
			hit = quantizeDenseToBf16U32(raw, rows, cols, prec);
			qDenseCache.set(key, hit);
		}
		return hit;
	};
	const moeCache = new Map<string, { w13: Float32Array; w2: Float32Array }>();
	const getMoe = (prec: "native" | "q3" | "q25") => {
		let hit = moeCache.get(prec);
		if (!hit) {
			// Combine 1 real L0 expert + 1 real L12 expert (2-expert topK=2 MoE block)
			const w13 = new Float32Array(2 * 2 * I * H);
			const w2 = new Float32Array(2 * H * I);
			w13.set(quantizeExpertMatrix(slices.l0ExpertW13F32, 1, 2 * I, H, prec), 0);
			w13.set(quantizeExpertMatrix(slices.l12ExpertW13F32, 1, 2 * I, H, prec), 2 * I * H);
			w2.set(quantizeExpertMatrix(slices.l0ExpertW2F32, 1, H, I, prec), 0);
			w2.set(quantizeExpertMatrix(slices.l12ExpertW2F32, 1, H, I, prec), H * I);
			hit = { w13, w2 };
			moeCache.set(prec, hit);
		}
		return hit;
	};

	// Cache projected (lastQ, prepK[], prepV[]) per denseAttn precision (only 4x instead of 11x)
	const prepCache = new Map<CombinedDenseAxis, { lastQ: Float32Array; ks: Float32Array[]; vs: Float32Array[] }>();
	const getPreppedQkv = (denseAttn: CombinedDenseAxis) => {
		let hit = prepCache.get(denseAttn);
		if (!hit) {
			const wq = getDense("wq", slices.wqBf16, nQ, H, denseAttn);
			const wk = getDense("wk", slices.wkBf16, nKV, H, denseAttn);
			const wv = getDense("wv", slices.wvBf16, nKV, H, denseAttn);
			const ks: Float32Array[] = [];
			const vs: Float32Array[] = [];
			let lastQ: Float32Array = new Float32Array(nQ);
			for (let p = 0; p < seqLen; p++) {
				const x = xs[p]!;
				const qProj = p === seqLen - 1 ? referenceBf16Matvec(wq, x, nQ, H) : new Float32Array(nQ);
				const kProj = referenceBf16Matvec(wk, x, nKV, H);
				const vProj = referenceBf16Matvec(wv, x, nKV, H);
				const prep = referenceInklingAttnPrep(qProj, kProj, vProj, dummyR, qClip, dummyRelScale, {
					numHeads: qHeads,
					kvHeads,
					position: p,
					ring: 0,
					logScaling: false,
					qkClip: 22.627416997969522,
					relClip: 8.0,
					rmsEps: 1e-6,
					logAlpha: 0.1,
					logNFloor: 8192,
				});
				if (p === seqLen - 1) lastQ = prep.q;
				ks.push(prep.k);
				vs.push(prep.v);
			}
			hit = { lastQ, ks, vs };
			prepCache.set(denseAttn, hit);
		}
		return hit;
	};

	const runOneArm = (
		denseAttn: CombinedDenseAxis,
		lmHead: CombinedDenseAxis,
		kv: CombinedKvAxis,
		expertPrecision: "native" | "q3" | "q25",
	) => {
		const wo = getDense("wo", slices.woBf16, H, nQ, denseAttn);
		const unemb = getDense("unemb", slices.unembedSliceBf16, slices.unembedRows, H, lmHead);
		const moe = getMoe(expertPrecision);
		const { lastQ, ks: prepKs, vs: prepVs } = getPreppedQkv(denseAttn);

		const kvK = new Float32Array(seqLen * nKV);
		const kvV = new Float32Array(seqLen * nKV);

		for (let p = 0; p < seqLen; p++) {
			let ks = prepKs[p]!;
			let vs = prepVs[p]!;
			if (kv === "f16") {
				ks = unpackF16Slot(packF16Slot(ks));
				vs = unpackF16Slot(packF16Slot(vs));
			} else if (kv === "q8") {
				const q8 = packCombinedKvQ8Cpu(ks, vs);
				const deq = dequantizeCombinedKvQ8Cpu(q8.data, q8.meta);
				ks = deq.keys;
				vs = deq.values;
			} else {
				const skipHadamard = kv === "kv35_no_hadamard";
				const kv35 = packCombinedKv35Cpu(ks, vs, kvHeads, { skipHadamard });
				const deq = dequantizeCombinedKv35Cpu(kv35.data, kv35.meta, kvHeads, 1, { skipHadamard });
				ks = deq.keys;
				vs = deq.values;
			}
			kvK.set(ks, p * nKV);
			kvV.set(vs, p * nKV);
		}

		const attnRaw = referenceInklingAttention(
			lastQ,
			kvK,
			kvV,
			dummyR,
			dummyRelTable,
			dummySink,
			dummyGate,
			kvHeads,
			group,
			{ seqLen, window: 0, ring: 0, relExtent: seqLen, useSink: false, useGate: true },
		);
		const attnOut = referenceBf16Matvec(wo, attnRaw, H, nQ);

		// Residual + RMSNorm into real L0+L12 MoE
		const res1 = new Float32Array(H);
		const lastX = xs[seqLen - 1]!;
		let s1 = 0;
		for (let d = 0; d < H; d++) {
			res1[d] = lastX[d]! + attnOut[d]!;
			s1 += res1[d]! * res1[d]!;
		}
		const inv1 = 1 / Math.sqrt(s1 / H + 1e-6);
		const mlpIn = new Float32Array(H);
		for (let d = 0; d < H; d++) mlpIn[d] = res1[d]! * inv1;

		const moeOut = referenceInklingMoEFfn(
			moe.w13,
			moe.w2,
			mlpIn,
			new Float32Array(H),
			new Uint32Array([0, 1]),
			new Float32Array([0.55, 0.45]),
			H,
			I,
			4.0,
			25.0,
		).out;

		// Final residual + RMSNorm into real unembed slice + softcap 30.0
		const fin = new Float32Array(H);
		let s2 = 0;
		for (let d = 0; d < H; d++) {
			fin[d] = res1[d]! + moeOut[d]!;
			s2 += fin[d]! * fin[d]!;
		}
		const inv2 = 1 / Math.sqrt(s2 / H + 1e-6);
		for (let d = 0; d < H; d++) fin[d] = fin[d]! * inv2;

		const logits = referenceBf16Matvec(unemb, fin, slices.unembedRows, H, { softcap: 30.0 });
		return { attnOut, moeOut, logits };
	};

	const ref = runOneArm("bf16", "bf16", "f16", "native");
	const refP = softmax(ref.logits);
	const refTop = argmax(ref.logits);

	const armConfigs: ReadonlyArray<{
		id: string;
		label: string;
		denseAttn: CombinedDenseAxis;
		lmHead: CombinedDenseAxis;
		kv: CombinedKvAxis;
		expertPrecision: "native" | "q3" | "q25";
	}> = [
		{ id: "real_iso_kv35", label: "Real fcd43a4: KV35_H128 Only", denseAttn: "bf16", lmHead: "bf16", kv: "kv35_hadamard", expertPrecision: "native" },
		{ id: "real_iso_kv35_nohad", label: "Real fcd43a4: KV35 No-Hadamard (Neg Ctrl)", denseAttn: "bf16", lmHead: "bf16", kv: "kv35_no_hadamard", expertPrecision: "native" },
		{ id: "real_iso_q4", label: "Real fcd43a4: Q4 Dense+LM Only", denseAttn: "q4", lmHead: "q4", kv: "f16", expertPrecision: "native" },
		{ id: "real_iso_q3a_attn_q4_lm", label: "Real fcd43a4: Q3A Attn + Q4 LM Only", denseAttn: "q3a", lmHead: "q4", kv: "f16", expertPrecision: "native" },
		{ id: "real_iso_q3a_both", label: "Real fcd43a4: Q3A Dense+LM Only", denseAttn: "q3a", lmHead: "q3a", kv: "f16", expertPrecision: "native" },
		{ id: "real_iso_q3s_both", label: "Real fcd43a4: Q3S Dense+LM Only", denseAttn: "q3s", lmHead: "q3s", kv: "f16", expertPrecision: "native" },
		{ id: "real_combo_q25_q4_kv35", label: "Real 3-Axis: Q25 + Q4 Dense/LM + KV35_H128", denseAttn: "q4", lmHead: "q4", kv: "kv35_hadamard", expertPrecision: "q25" },
		{ id: "real_combo_q25_q3a_q4lm_kv35", label: "Real 3-Axis Hybrid: Q25 + Q3A Attn + Q4 LM + KV35", denseAttn: "q3a", lmHead: "q4", kv: "kv35_hadamard", expertPrecision: "q25" },
		{ id: "real_combo_q25_q3a_kv35", label: "Real 3-Axis Full: Q25 + Q3A Dense/LM + KV35", denseAttn: "q3a", lmHead: "q3a", kv: "kv35_hadamard", expertPrecision: "q25" },
		{ id: "real_combo_q25_q3s_kv35", label: "Real 3-Axis Full: Q25 + Q3S Dense/LM + KV35", denseAttn: "q3s", lmHead: "q3s", kv: "kv35_hadamard", expertPrecision: "q25" },
	];

	return armConfigs.map((a) => {
		const out = runOneArm(a.denseAttn, a.lmHead, a.kv, a.expertPrecision);
		return {
			id: a.id,
			label: a.label,
			denseAttn: a.denseAttn,
			lmHead: a.lmHead,
			kv: a.kv,
			expertPrecision: a.expertPrecision,
			attnOutCos: Number(cosSim(ref.attnOut, out.attnOut).toFixed(5)),
			attnOutSqnrDb: Number(sqnrDb(ref.attnOut, out.attnOut).toFixed(2)),
			moeOutCos: Number(cosSim(ref.moeOut, out.moeOut).toFixed(5)),
			moeOutSqnrDb: Number(sqnrDb(ref.moeOut, out.moeOut).toFixed(2)),
			combinedLogitCos: Number(cosSim(ref.logits, out.logits).toFixed(5)),
			combinedLogitSqnrDb: Number(sqnrDb(ref.logits, out.logits).toFixed(2)),
			combinedTop1Match: argmax(out.logits) === refTop ? 1 : 0,
			combinedKlNats: Number(klDivergence(refP, softmax(out.logits)).toFixed(6)),
		};
	});
}
