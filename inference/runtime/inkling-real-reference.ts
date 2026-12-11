// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Standalone CPU FP32 reference for the COMPLETE published `thinkingmachines/Inkling-2-Mini @ fcd43a4`
// 48-visit looped MoE architecture + deterministic published-format binary `.safetensors` checkpoint
// & `capture.safetensors` fixture builders.

import {
	decodeBf16ToF32,
	encodeF32ToBf16,
	extractInklingMessageQueries,
	parseInklingQuantConfig,
	parseSafetensorsBuffer,
	type SafetensorsDType,
} from "../loader/safetensors.ts";
import {
	referenceAttnRes,
	referenceBf16Matvec,
	referenceDynamicSconv,
	referenceStaticSconv,
} from "../webgpu/bf16-dense.ts";
import {
	dequantizeMXFP8,
	dequantizeNVFP4,
	NVFP4_OUTER_DENOM,
	quantizeMXFP8,
	quantizeNVFP4,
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
	type KvFormat,
} from "../webgpu/inkling-attention.ts";
import { dequantizeCombinedKv35Cpu, packCombinedKv35Cpu } from "../kv/inkling-hadamard-kv35.ts";
import {
	cpuCrossPassMessages,
	cpuMessageGateNorm,
	cpuSigmoidBiasRoute,
} from "../webgpu/inkling-loop-router.ts";
import { dequantizeQ3Cpu, quantizeQ3Cpu } from "../webgpu/inkling-q3-kstep-moe.ts";
import {
	buildVisitSchedule,
	isLoopLayer,
	isSlidingLayer,
	logicalVisits,
	validateInklingSafetensorsHeader,
	type InklingRealConfig,
} from "./inkling-real-types.ts";

// ---------------------------------------------------------------------------
// Binary Safetensors Encoder
// ---------------------------------------------------------------------------

export interface RawTensorInput {
	name: string;
	dtype: SafetensorsDType;
	shape: number[];
	bytes: Uint8Array;
}

/** Serialize tensors into a valid binary `.safetensors` buffer (8B u64 LE header len + UTF-8 JSON + payload). */
export function encodeSafetensors(tensors: RawTensorInput[]): Uint8Array {
	const headerObj: Record<string, { dtype: SafetensorsDType; shape: number[]; data_offsets: [number, number] }> = {};
	let offset = 0;
	for (const t of tensors) {
		const end = offset + t.bytes.byteLength;
		headerObj[t.name] = { dtype: t.dtype, shape: t.shape, data_offsets: [offset, end] };
		offset = end;
	}
	const headerBytes = new TextEncoder().encode(JSON.stringify(headerObj));
	const total = 8 + headerBytes.byteLength + offset;
	const out = new Uint8Array(total);
	new DataView(out.buffer).setBigUint64(0, BigInt(headerBytes.byteLength), true);
	out.set(headerBytes, 8);
	let pos = 8 + headerBytes.byteLength;
	for (const t of tensors) {
		out.set(t.bytes, pos);
		pos += t.bytes.byteLength;
	}
	return out;
}

// ---------------------------------------------------------------------------
// Deterministic Seeded Published-Format Inkling 2 Mini Checkpoint Builder
// ---------------------------------------------------------------------------

function makeRng(seed: number) {
	let s = seed >>> 0;
	return () => {
		s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
		return (s / 0xffffffff) * 2 - 1;
	};
}

function f32Bytes(arr: Float32Array): Uint8Array {
	const ab = new ArrayBuffer(arr.byteLength);
	new Uint8Array(ab).set(new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength));
	return new Uint8Array(ab);
}

function u32Bytes(arr: Uint32Array): Uint8Array {
	const ab = new ArrayBuffer(arr.byteLength);
	new Uint8Array(ab).set(new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength));
	return new Uint8Array(ab);
}

export interface BuiltSyntheticCheckpoint {
	config: InklingRealConfig;
	configJson: Record<string, unknown>;
	hfQuantConfigJson: Record<string, unknown>;
	expertModes: Map<number, "nvfp4" | "mxfp8">;
	safetensorsBytes: Uint8Array;
	tensorCount: number;
}

/**
 * Build a complete, deterministic binary `.safetensors` checkpoint matching the EXACT published
 * `thinkingmachines/Inkling-2-Mini @ fcd43a4` tensor names, dtypes, and layouts
 * (layers 0..L-5 NVFP4, final 4 layers MXFP8 when L >= 8).
 */
export function buildSyntheticInklingCheckpoint(
	cfg: InklingRealConfig,
	seed = 20260417,
	profile: "standard" | "stress" = "standard",
): BuiltSyntheticCheckpoint {
	const stress = profile === "stress";
	const rand = makeRng(seed);
	const H = cfg.hiddenSize;
	const V = cfg.vocabSize;
	const nQ = cfg.numAttentionHeads * cfg.headDim;
	const nKV = cfg.numKeyValueHeads * cfg.headDim;
	const nR = cfg.numAttentionHeads * cfg.dRel;
	const E = cfg.nRoutedExperts;
	const I = cfg.intermediateSize;
	const K = cfg.sconvKernelSize;
	const numLoop = cfg.loopEnd - cfg.loopStart;
	const R = cfg.gateRank;

	const mxfp8Start = Math.max(cfg.loopEnd, cfg.numHiddenLayers - 4);
	const expertModes = new Map<number, "nvfp4" | "mxfp8">();
	const nvfp4Tensors: string[] = [];
	const mxfp8Tensors: string[] = [];
	for (let i = 0; i < cfg.numHiddenLayers; i++) {
		const m: "nvfp4" | "mxfp8" = i >= mxfp8Start ? "mxfp8" : "nvfp4";
		expertModes.set(i, m);
		const w13 = `model.llm.layers.${i}.mlp.experts.w13_weight`;
		const w2 = `model.llm.layers.${i}.mlp.experts.w2_weight`;
		if (m === "nvfp4") nvfp4Tensors.push(w13, w2);
		else mxfp8Tensors.push(w13, w2);
	}

	const genArr = (len: number, scale: number, bias = 0): Float32Array => {
		const a = new Float32Array(len);
		for (let i = 0; i < len; i++) a[i] = rand() * scale + bias;
		return a;
	};

	const rawTensors: RawTensorInput[] = [];
	const pushBf16 = (name: string, shape: number[], data: Float32Array) => {
		rawTensors.push({ name, dtype: "BF16", shape, bytes: encodeF32ToBf16(data) });
	};
	const pushF32 = (name: string, shape: number[], data: Float32Array) => {
		rawTensors.push({ name, dtype: "F32", shape, bytes: f32Bytes(data) });
	};

	// Top-level tensors
	pushBf16("model.llm.embed.weight", [V, H], genArr(V * H, 0.35));
	pushBf16("model.llm.embed_norm.weight", [H], genArr(H, 0.08, 1.0));
	pushBf16("model.llm.norm.weight", [H], genArr(H, 0.08, 1.0));
	pushBf16("model.llm.unembed.weight", [V, H], genArr(V * H, (stress ? 32 : 0.25) / Math.sqrt(H)));
	pushF32("model.llm.attn_res.output_query", [H], genArr(H, 0.4));
	pushF32("model.llm.middle_cycle_cross_pass_queries", [2 * numLoop, H], genArr(2 * numLoop * H, 0.35));
	pushF32("model.llm.middle_cycle_cross_pass_kv_queries", [2 * numLoop, H], genArr(2 * numLoop * H, 0.35));

	const invSqrtH = 1 / Math.sqrt(H);
	const invSqrtQ = 1 / Math.sqrt(nQ);
	const invSqrtI = 1 / Math.sqrt(I);
	const invSqrt2H = 1 / Math.sqrt(2 * H);
	const invSqrtR = 1 / Math.sqrt(R);

	for (let i = 0; i < cfg.numHiddenLayers; i++) {
		const sliding = isSlidingLayer(cfg, i);
		const mode = expertModes.get(i)!;
		const p = `model.llm.layers.${i}`;

		if (i > 0) {
			pushF32(
				`model.llm.attn_res.attn_queries.${i - 1}`,
				sliding ? [H] : [3, H],
				genArr((sliding ? 1 : 3) * H, 0.35),
			);
		}
		pushF32(`model.llm.attn_res.mlp_queries.${i}`, [H], genArr(H, 0.35));

		// Attention projections
		pushBf16(`${p}.attn.wq_du.weight`, [nQ, H], genArr(nQ * H, (stress ? 9 : 0.45) * invSqrtH));
		pushBf16(`${p}.attn.gate_attn.weight`, [nQ, H], genArr(nQ * H, 0.45 * invSqrtH));
		pushBf16(`${p}.attn.wr_du.weight`, [nR, H], genArr(nR * H, (stress ? 8 : 0.4) * invSqrtH));
		pushBf16(`${p}.attn.attn_sink_proj.weight`, [cfg.numAttentionHeads, H], genArr(cfg.numAttentionHeads * H, 0.35 * invSqrtH));
		pushBf16(`${p}.attn.wk_dv.weight`, [nKV, H], genArr(nKV * H, (stress ? 24 : 0.45) * invSqrtH));
		pushBf16(`${p}.attn.wv_dv.weight`, [nKV, H], genArr(nKV * H, 0.45 * invSqrtH));
		pushBf16(`${p}.attn.wo_ud.weight`, [H, nQ], genArr(H * nQ, 0.35 * invSqrtQ));
		pushBf16(`${p}.attn.q_l2_clip.scale`, [cfg.numAttentionHeads, cfg.headDim], genArr(nQ, 0.1, 1.0));
		pushBf16(`${p}.attn.rel_l2_clip.scale`, [cfg.numAttentionHeads, cfg.dRel], genArr(nR, 0.1, 1.0));
		const relExt = sliding ? cfg.slidingWindowSize : cfg.relExtent;
		pushBf16(`${p}.attn.rel_logits_proj.proj`, [cfg.dRel, relExt], genArr(cfg.dRel * relExt, 0.25));

		// Short convolutions + norms
		pushBf16(`${p}.attn_sconv.weight`, [H, 1, K], genArr(H * K, 0.2));
		pushBf16(`${p}.mlp_norm.weight`, [H], genArr(H, 0.08, 1.0));
		pushBf16(`${p}.mlp_sconv.weight`, [H, 1, K], genArr(H * K, 0.2));

		if (sliding) {
			pushBf16(`${p}.attn_norm.weight`, [H], genArr(H, 0.08, 1.0));
			pushBf16(`${p}.attn.k_sconv.weight`, [nKV, 1, K], genArr(nKV * K, 0.2));
			pushBf16(`${p}.attn.v_sconv.weight`, [nKV, 1, K], genArr(nKV * K, 0.2));
		} else {
			pushBf16(`${p}.q_input_norm.weight`, [H], genArr(H, 0.08, 1.0));
			pushBf16(`${p}.k_input_norm.weight`, [H], genArr(H, 0.08, 1.0));
			pushBf16(`${p}.v_input_norm.weight`, [H], genArr(H, 0.08, 1.0));
			pushBf16(`${p}.attn.k_sconv.static_w`, [K, nKV], genArr(K * nKV, 0.2));
			pushBf16(`${p}.attn.k_sconv.weight_proj`, [cfg.numKeyValueHeads * K, H], genArr(cfg.numKeyValueHeads * K * H, 0.25 * invSqrtH));
			pushBf16(`${p}.attn.v_sconv.static_w`, [K, nKV], genArr(K * nKV, 0.2));
			pushBf16(`${p}.attn.v_sconv.weight_proj`, [cfg.numKeyValueHeads * K, H], genArr(cfg.numKeyValueHeads * K * H, 0.25 * invSqrtH));
		}

		// Loop controllers (middle cycle)
		if (isLoopLayer(cfg, i)) {
			for (const role of ["attn", "k", "v", "mlp"] as const) {
				pushBf16(`${p}.controllers.${role}.down_weight`, [R, 2 * H], genArr(R * 2 * H, 0.4 * invSqrt2H));
				pushBf16(`${p}.controllers.${role}.forget_weight`, [H, R], genArr(H * R, 0.35 * invSqrtR));
				pushBf16(`${p}.controllers.${role}.gain_weight`, [H, R], genArr(H * R, 0.35 * invSqrtR));
			}
		}

		// MoE router
		pushBf16(`${p}.mlp.gate.weight`, [E, H], genArr(E * H, 0.6 * invSqrtH));
		pushF32(`${p}.mlp.gate.bias`, [E], genArr(E, 0.15));

		// MoE experts (interleaved w13 [E, 2*I, H] + w2 [E, H, I])
		const w13Raw = genArr(E * 2 * I * H, 0.45 * invSqrtH);
		if (stress) {
			for (let i = 0; i < w13Raw.length; i++) {
				w13Raw[i] = w13Raw[i]! * (Math.floor(i / H) % 2 === 0 ? 32 : 112);
			}
		}
		const w2Raw = genArr(E * H * I, 0.3 * invSqrtI);
		if (mode === "nvfp4") {
			const q13 = quantizeNVFP4(w13Raw, E, 2 * I, H);
			const q2 = quantizeNVFP4(w2Raw, E, H, I);
			const amax13 = Float32Array.from(q13.expertScales, (s) => s * NVFP4_OUTER_DENOM);
			const amax2 = Float32Array.from(q2.expertScales, (s) => s * NVFP4_OUTER_DENOM);
			const denom = new Float32Array([NVFP4_OUTER_DENOM]);
			rawTensors.push(
				{ name: `${p}.mlp.experts.w13_weight`, dtype: "U8", shape: [E, 2 * I, H / 2], bytes: q13.weight },
				{ name: `${p}.mlp.experts.w13_weight_scale`, dtype: "F8_E4M3", shape: [E, 2 * I, H / 16], bytes: q13.scales },
				{ name: `${p}.mlp.experts.w13_weight_amax`, dtype: "F32", shape: [E], bytes: f32Bytes(amax13) },
				{ name: `${p}.mlp.experts.w13_weight_outer_scale_denominator`, dtype: "F32", shape: [1], bytes: f32Bytes(denom) },
				{ name: `${p}.mlp.experts.w2_weight`, dtype: "U8", shape: [E, H, I / 2], bytes: q2.weight },
				{ name: `${p}.mlp.experts.w2_weight_scale`, dtype: "F8_E4M3", shape: [E, H, I / 16], bytes: q2.scales },
				{ name: `${p}.mlp.experts.w2_weight_amax`, dtype: "F32", shape: [E], bytes: f32Bytes(amax2) },
				{ name: `${p}.mlp.experts.w2_weight_outer_scale_denominator`, dtype: "F32", shape: [1], bytes: f32Bytes(denom) },
			);
		} else {
			const q13 = quantizeMXFP8(w13Raw, E, 2 * I, H);
			const q2 = quantizeMXFP8(w2Raw, E, H, I);
			rawTensors.push(
				{ name: `${p}.mlp.experts.w13_weight`, dtype: "F8_E4M3", shape: [E, 2 * I, H], bytes: q13.weight },
				{ name: `${p}.mlp.experts.w13_weight_scale`, dtype: "U8", shape: [E, 2 * I, H / 32], bytes: q13.scales },
				{ name: `${p}.mlp.experts.w2_weight`, dtype: "F8_E4M3", shape: [E, H, I], bytes: q2.weight },
				{ name: `${p}.mlp.experts.w2_weight_scale`, dtype: "U8", shape: [E, H, I / 32], bytes: q2.scales },
			);
		}
	}

	const safetensorsBytes = encodeSafetensors(rawTensors);
	const hfQuantConfigJson = {
		quant_method: "inkling2",
		model: {
			parameter_groups: [
				{ weight_transform: "nvfp4_nearest", tensors: nvfp4Tensors },
				{ weight_transform: "mxfp8_nearest", tensors: mxfp8Tensors },
			],
		},
	};
	const configJson = {
		model_type: "inkling2_loop",
		eos_token_id: cfg.eosTokenId,
		text_config: {
			hidden_size: cfg.hiddenSize,
			num_hidden_layers: cfg.numHiddenLayers,
			vocab_size: cfg.vocabSize,
			unpadded_vocab_size: cfg.unpaddedVocabSize,
			num_attention_heads: cfg.numAttentionHeads,
			num_key_value_heads: cfg.numKeyValueHeads,
			head_dim: cfg.headDim,
			d_rel: cfg.dRel,
			rel_extent: cfg.relExtent,
			sliding_window_size: cfg.slidingWindowSize,
			local_layer_ids: cfg.localLayerIds,
			sconv_kernel_size: cfg.sconvKernelSize,
			n_layers_per_attn_res_block: cfg.nLayersPerAttnResBlock,
			attn_res_normalize_values: cfg.attnResNormalizeValues,
			n_routed_experts: cfg.nRoutedExperts,
			num_experts_per_tok: cfg.numExpertsPerTok,
			intermediate_size: cfg.intermediateSize,
			mlp_gate_softcap: cfg.mlpGateSoftcap,
			mlp_up_softcap: cfg.mlpUpSoftcap,
			route_scale: cfg.routeScale,
			qk_l2_clip_threshold: cfg.qkL2ClipThreshold,
			rel_l2_clip_threshold: cfg.relL2ClipThreshold,
			log_scaling_alpha: cfg.logScalingAlpha,
			log_scaling_n_floor: cfg.logScalingNFloor,
			rms_norm_eps: cfg.rmsNormEps,
			final_logit_softcapping: cfg.finalLogitSoftcapping,
			loop_config: {
				core_start: cfg.loopStart,
				core_end: cfg.loopEnd,
				num_passes: cfg.numPasses,
				gate_rank: cfg.gateRank,
				is_varloop: false,
			},
		},
		mtp_config: { target_layer_ids: cfg.targetLayerIds },
	};

	return {
		config: cfg,
		configJson,
		hfQuantConfigJson,
		expertModes,
		safetensorsBytes,
		tensorCount: rawTensors.length,
	};
}

// ---------------------------------------------------------------------------
// Complete 48-Visit CPU FP32 Reference Forward Pass
// ---------------------------------------------------------------------------

function rmsNormWeightedCpu(x: Float32Array, w: Float32Array, eps: number): Float32Array {
	let ss = 0;
	for (let i = 0; i < x.length; i++) ss += x[i]! * x[i]!;
	const inv = 1 / Math.sqrt(ss / x.length + eps);
	const out = new Float32Array(x.length);
	for (let i = 0; i < x.length; i++) out[i] = x[i]! * inv * w[i]!;
	return out;
}

function bf16BytesToU32(bytes: Uint8Array): Uint32Array {
	const ab = new ArrayBuffer(bytes.byteLength);
	new Uint8Array(ab).set(bytes);
	return new Uint32Array(ab);
}

function f32BytesToF32(bytes: Uint8Array): Float32Array {
	const ab = new ArrayBuffer(bytes.byteLength);
	new Uint8Array(ab).set(bytes);
	return new Float32Array(ab);
}

interface CpuLayerWeights {
	isSliding: boolean;
	mode: "nvfp4" | "mxfp8";
	attnQuery: Float32Array | null;
	mlpQuery: Float32Array;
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
	attnSconv: Uint32Array;
	mlpSconv: Uint32Array;
	mlpNormF32: Float32Array;
	mlpNormBf16: Uint8Array;
	// Sliding-only
	attnNormF32?: Float32Array;
	attnNormBf16?: Uint8Array;
	kSconvStatic?: Uint32Array;
	vSconvStatic?: Uint32Array;
	// Global-only
	qkvNormF32?: Float32Array;
	qkvNormBf16?: Uint8Array;
	kDynStaticW?: Uint32Array;
	kDynProj?: Uint32Array;
	vDynStaticW?: Uint32Array;
	vDynProj?: Uint32Array;
	// Loop controllers
	ctrl3DownBf16?: Uint8Array;
	ctrl3ForgetBf16?: Uint8Array;
	ctrl3GainBf16?: Uint8Array;
	ctrlMlpDownBf16?: Uint8Array;
	ctrlMlpForgetBf16?: Uint8Array;
	ctrlMlpGainBf16?: Uint8Array;
	// MoE
	gateWeightBf16: Uint8Array;
	gateBias: Float32Array;
	w13F32: Float32Array;
	w2F32: Float32Array;
}

interface CpuVisitCache {
	kvK: Float32Array; // [maxSlots * kvHeads * headDim]
	kvV: Float32Array;
	kConv: Float32Array; // [3 * nKV]
	vConv: Float32Array; // [3 * nKV]
	attnConv: Float32Array; // [3 * H]
	mlpConv: Float32Array; // [3 * H]
}

export interface InklingStressCoverage {
	queryNorm: number;
	keyNorm: number;
	relativeNorm: number;
	nvfp4Gate: number;
	nvfp4Up: number;
	mxfp8Gate: number;
	mxfp8Up: number;
	sigmoidDifference: number;
	rawLogit: number;
}

function peakHeadNorm(values: Float32Array, width: number, gains?: Float32Array): number {
	let peak = 0;
	for (let start = 0; start < values.length; start += width) {
		let sum = 0;
		for (let i = start; i < start + width; i++) sum += (values[i]! * (gains?.[i] ?? 1)) ** 2;
		peak = Math.max(peak, Math.sqrt(sum));
	}
	return peak;
}

export interface InklingStepOutput {
	tokenId: number;
	nextToken: number;
	logits: Float32Array; // [unpaddedVocabSize]
	taps: Map<number, Float32Array>;
}

export type ReferenceKvPrecision = "fp32" | KvFormat | "kv35_hadamard";

function validateReferenceKvPrecision(kvPrecision: ReferenceKvPrecision, headDim: number): ReferenceKvPrecision {
	if (kvPrecision !== "fp32" && kvPrecision !== "f16" && kvPrecision !== "q8" && kvPrecision !== "kv35_hadamard") {
		throw new RangeError(`Unknown kvPrecision "${String(kvPrecision)}"`);
	}
	if (kvPrecision === "kv35_hadamard" && headDim !== 128) {
		throw new RangeError(`kvPrecision "kv35_hadamard" requires headDim === 128 (got ${headDim})`);
	}
	return kvPrecision;
}

/**
 * Exact CPU reference reading directly from raw binary `.safetensors` bytes (zero conversion).
 * Matches `InklingRealEngine` layer-by-layer across all 48 logical visits.
 */
export class InklingRealCpuReference {
	readonly config: InklingRealConfig;
	kvPrecision: ReferenceKvPrecision;
	messageGateDownPolicy: "stored_bf16" | "float32";
	readonly maxGlobalPositions: number;
	private readonly embedWeight: Float32Array;
	private readonly embedNormW: Float32Array;
	private readonly finalNormW: Float32Array;
	private readonly outputQuery: Float32Array;
	private readonly unembedU32: Uint32Array;
	private readonly messageQueries: Float32Array;
	private readonly layers: CpuLayerWeights[];
	private readonly schedule: ReturnType<typeof buildVisitSchedule>;
	private caches: CpuVisitCache[] = [];
	private position = 0;

	constructor(
		safetensorsBytes: Uint8Array,
		cfg: InklingRealConfig,
		hfQuantConfigJson: unknown,
		opts: {
			kvPrecision?: ReferenceKvPrecision;
			messageGateDownPolicy?: "stored_bf16" | "float32";
			maxGlobalPositions?: number;
			moeFormat?: "native" | "q3";
		} = {},
	) {
		const moeFormat = opts.moeFormat ?? "native";
		if (moeFormat !== "native" && moeFormat !== "q3") {
			throw new RangeError(`Unknown MoE format: ${String(moeFormat)}`);
		}
		if (moeFormat === "q3" && (cfg.hiddenSize % 128 !== 0 || cfg.intermediateSize % 128 !== 0)) {
			throw new RangeError(
				`Q3_G64 MoE requires hiddenSize (${cfg.hiddenSize}) and intermediateSize (${cfg.intermediateSize}) divisible by 128`,
			);
		}
		this.config = cfg;
		this.kvPrecision = validateReferenceKvPrecision(opts.kvPrecision ?? "f16", cfg.headDim);
		this.messageGateDownPolicy = opts.messageGateDownPolicy ?? "stored_bf16";
		this.maxGlobalPositions = opts.maxGlobalPositions ?? 64;

		const header = parseSafetensorsBuffer(safetensorsBytes);
		const modes = parseInklingQuantConfig(hfQuantConfigJson);
		const val = validateInklingSafetensorsHeader(header, cfg, modes);
		if (!val.ok) {
			throw new Error(
				`Invalid safetensors checkpoint: missing=${val.missing.length}, mismatched=${val.mismatched.length}, unexpected=${val.unexpectedLlm.length}`,
			);
		}

		const getBytes = (name: string): Uint8Array => {
			const e = header.tensors.get(name);
			if (!e) throw new RangeError(`Missing tensor ${name}`);
			return safetensorsBytes.subarray(e.fileOffset, e.fileOffset + e.byteLength);
		};
		const getBf16F32 = (name: string) => decodeBf16ToF32(getBytes(name));
		const getBf16U32 = (name: string) => bf16BytesToU32(getBytes(name));
		const getF32 = (name: string) => f32BytesToF32(getBytes(name));

		const H = cfg.hiddenSize;
		const E = cfg.nRoutedExperts;
		const I = cfg.intermediateSize;
		const numLoop = cfg.loopEnd - cfg.loopStart;

		this.embedWeight = getBf16F32("model.llm.embed.weight");
		this.embedNormW = getBf16F32("model.llm.embed_norm.weight");
		this.finalNormW = getBf16F32("model.llm.norm.weight");
		this.outputQuery = getF32("model.llm.attn_res.output_query");
		this.unembedU32 = getBf16U32("model.llm.unembed.weight");
		this.messageQueries = extractInklingMessageQueries(
			getF32("model.llm.middle_cycle_cross_pass_queries"),
			getF32("model.llm.middle_cycle_cross_pass_kv_queries"),
			numLoop,
			H,
		);

		this.layers = [];
		for (let i = 0; i < cfg.numHiddenLayers; i++) {
			const sliding = isSlidingLayer(cfg, i);
			const mode = modes.get(i)!;
			const p = `model.llm.layers.${i}`;
			const relExt = sliding ? cfg.slidingWindowSize : cfg.relExtent;
			const layer: CpuLayerWeights = {
				isSliding: sliding,
				mode,
				attnQuery: i > 0 ? getF32(`model.llm.attn_res.attn_queries.${i - 1}`) : null,
				mlpQuery: getF32(`model.llm.attn_res.mlp_queries.${i}`),
				wq: getBf16U32(`${p}.attn.wq_du.weight`),
				wGate: getBf16U32(`${p}.attn.gate_attn.weight`),
				wr: getBf16U32(`${p}.attn.wr_du.weight`),
				wSink: getBf16U32(`${p}.attn.attn_sink_proj.weight`),
				wk: getBf16U32(`${p}.attn.wk_dv.weight`),
				wv: getBf16U32(`${p}.attn.wv_dv.weight`),
				wo: getBf16U32(`${p}.attn.wo_ud.weight`),
				qScale: getBf16F32(`${p}.attn.q_l2_clip.scale`),
				relScale: getBf16F32(`${p}.attn.rel_l2_clip.scale`),
				relTable: transposeRelProj(getBf16F32(`${p}.attn.rel_logits_proj.proj`), cfg.dRel, relExt),
				attnSconv: getBf16U32(`${p}.attn_sconv.weight`),
				mlpSconv: getBf16U32(`${p}.mlp_sconv.weight`),
				mlpNormF32: getBf16F32(`${p}.mlp_norm.weight`),
				mlpNormBf16: getBytes(`${p}.mlp_norm.weight`),
				gateWeightBf16: getBytes(`${p}.mlp.gate.weight`),
				gateBias: getF32(`${p}.mlp.gate.bias`),
				w13F32: new Float32Array(0),
				w2F32: new Float32Array(0),
			};

			if (sliding) {
				layer.attnNormF32 = getBf16F32(`${p}.attn_norm.weight`);
				layer.attnNormBf16 = getBytes(`${p}.attn_norm.weight`);
				layer.kSconvStatic = getBf16U32(`${p}.attn.k_sconv.weight`);
				layer.vSconvStatic = getBf16U32(`${p}.attn.v_sconv.weight`);
			} else {
				const qn = getBytes(`${p}.q_input_norm.weight`);
				const kn = getBytes(`${p}.k_input_norm.weight`);
				const vn = getBytes(`${p}.v_input_norm.weight`);
				const stackedBf16 = new Uint8Array(qn.byteLength + kn.byteLength + vn.byteLength);
				stackedBf16.set(qn, 0);
				stackedBf16.set(kn, qn.byteLength);
				stackedBf16.set(vn, qn.byteLength + kn.byteLength);
				layer.qkvNormBf16 = stackedBf16;
				layer.qkvNormF32 = decodeBf16ToF32(stackedBf16);
				layer.kDynStaticW = getBf16U32(`${p}.attn.k_sconv.static_w`);
				layer.kDynProj = getBf16U32(`${p}.attn.k_sconv.weight_proj`);
				layer.vDynStaticW = getBf16U32(`${p}.attn.v_sconv.static_w`);
				layer.vDynProj = getBf16U32(`${p}.attn.v_sconv.weight_proj`);
			}

			if (isLoopLayer(cfg, i)) {
				const concat = (arrs: Uint8Array[]) => {
					const tot = arrs.reduce((a, b) => a + b.byteLength, 0);
					const out = new Uint8Array(tot);
					let off = 0;
					for (const x of arrs) {
						out.set(x, off);
						off += x.byteLength;
					}
					return out;
				};
				layer.ctrl3DownBf16 = concat([
					getBytes(`${p}.controllers.attn.down_weight`),
					getBytes(`${p}.controllers.k.down_weight`),
					getBytes(`${p}.controllers.v.down_weight`),
				]);
				layer.ctrl3ForgetBf16 = concat([
					getBytes(`${p}.controllers.attn.forget_weight`),
					getBytes(`${p}.controllers.k.forget_weight`),
					getBytes(`${p}.controllers.v.forget_weight`),
				]);
				layer.ctrl3GainBf16 = concat([
					getBytes(`${p}.controllers.attn.gain_weight`),
					getBytes(`${p}.controllers.k.gain_weight`),
					getBytes(`${p}.controllers.v.gain_weight`),
				]);
				layer.ctrlMlpDownBf16 = getBytes(`${p}.controllers.mlp.down_weight`);
				layer.ctrlMlpForgetBf16 = getBytes(`${p}.controllers.mlp.forget_weight`);
				layer.ctrlMlpGainBf16 = getBytes(`${p}.controllers.mlp.gain_weight`);
			}

			if (mode === "nvfp4") {
				const amax13 = getF32(`${p}.mlp.experts.w13_weight_amax`);
				const den13 = getF32(`${p}.mlp.experts.w13_weight_outer_scale_denominator`)[0]!;
				const amax2 = getF32(`${p}.mlp.experts.w2_weight_amax`);
				const den2 = getF32(`${p}.mlp.experts.w2_weight_outer_scale_denominator`)[0]!;
				layer.w13F32 = dequantizeNVFP4({
					experts: E,
					rowsPerExpert: 2 * I,
					cols: H,
					weight: getBytes(`${p}.mlp.experts.w13_weight`),
					scales: getBytes(`${p}.mlp.experts.w13_weight_scale`),
					expertScales: Float32Array.from(amax13, (v) => v / den13),
				});
				layer.w2F32 = dequantizeNVFP4({
					experts: E,
					rowsPerExpert: H,
					cols: I,
					weight: getBytes(`${p}.mlp.experts.w2_weight`),
					scales: getBytes(`${p}.mlp.experts.w2_weight_scale`),
					expertScales: Float32Array.from(amax2, (v) => v / den2),
				});
			} else {
				layer.w13F32 = dequantizeMXFP8({
					experts: E,
					rowsPerExpert: 2 * I,
					cols: H,
					weight: getBytes(`${p}.mlp.experts.w13_weight`),
					scales: getBytes(`${p}.mlp.experts.w13_weight_scale`),
				});
				layer.w2F32 = dequantizeMXFP8({
					experts: E,
					rowsPerExpert: H,
					cols: I,
					weight: getBytes(`${p}.mlp.experts.w2_weight`),
					scales: getBytes(`${p}.mlp.experts.w2_weight_scale`),
				});
			}
			if (moeFormat === "q3") {
				layer.w13F32 = dequantizeQ3Cpu(quantizeQ3Cpu(layer.w13F32, E, 2 * I, H));
				layer.w2F32 = dequantizeQ3Cpu(quantizeQ3Cpu(layer.w2F32, E, H, I));
			}
			this.layers.push(layer);
		}

		this.schedule = buildVisitSchedule(cfg);
		this.reset();
	}

	/** Reconfigure KV precision & MessageGate policy without re-dequantizing weights. */
	setPolicy(kvPrecision: ReferenceKvPrecision, messageGateDownPolicy: "stored_bf16" | "float32"): void {
		this.kvPrecision = validateReferenceKvPrecision(kvPrecision, this.config.headDim);
		this.messageGateDownPolicy = messageGateDownPolicy;
		this.reset();
	}

	reset(): void {
		const cfg = this.config;
		const H = cfg.hiddenSize;
		const nKV = cfg.numKeyValueHeads * cfg.headDim;
		this.position = 0;
		this.caches = new Array<CpuVisitCache>(this.schedule.length);
		for (const s of this.schedule) {
			const maxSlots = s.isSliding ? cfg.slidingWindowSize : this.maxGlobalPositions;
			this.caches[s.cacheIdx] = {
				kvK: new Float32Array(maxSlots * nKV),
				kvV: new Float32Array(maxSlots * nKV),
				kConv: new Float32Array(3 * nKV),
				vConv: new Float32Array(3 * nKV),
				attnConv: new Float32Array(3 * H),
				mlpConv: new Float32Array(3 * H),
			};
		}
	}

	forwardToken(tokenId: number, captureVisits?: number[], coverage?: InklingStressCoverage): InklingStepOutput {
		const cfg = this.config;
		const H = cfg.hiddenSize;
		const nQ = cfg.numAttentionHeads * cfg.headDim;
		const nKV = cfg.numKeyValueHeads * cfg.headDim;
		const nR = cfg.numAttentionHeads * cfg.dRel;
		const group = cfg.numAttentionHeads / cfg.numKeyValueHeads;
		const numLoop = cfg.loopEnd - cfg.loopStart;
		const pos = this.position;
		const seqLen = pos + 1;
		if (seqLen > this.maxGlobalPositions) {
			throw new RangeError(`Sequence length ${seqLen} exceeds maxGlobalPositions ${this.maxGlobalPositions}`);
		}
		if (!Number.isInteger(tokenId) || tokenId < 0 || tokenId >= cfg.vocabSize) {
			throw new RangeError(`tokenId ${tokenId} out of bounds [0, ${cfg.vocabSize})`);
		}

		const wanted = new Set(captureVisits ?? cfg.targetLayerIds);
		const taps = new Map<number, Float32Array>();

		const rawEmbed = this.embedWeight.subarray(tokenId * H, (tokenId + 1) * H);
		let x = rmsNormWeightedCpu(rawEmbed, this.embedNormW, cfg.rmsNormEps);
		let blocks: Float32Array[] = [];
		let preX: Float32Array = x;
		let preBlocks: Float32Array[] = [];
		let numPreBlocks = 0;
		let passMessages: Float32Array | null = null;
		let prevPassIdx = 0;

		const runLayer = (
			step: ReturnType<typeof buildVisitSchedule>[number],
			curX: Float32Array,
			curBlocks: Float32Array[],
			messages4: Float32Array | null,
		): Float32Array => {
			const lw = this.layers[step.layerIdx]!;
			const cache = this.caches[step.cacheIdx]!;
			let qIn: Float32Array;
			let kIn: Float32Array;
			let vIn: Float32Array;

			// 1. Attention input (AttnRes + optional MessageGate + RMSNorm)
			if (lw.attnQuery === null) {
				const h = rmsNormWeightedCpu(curX, lw.attnNormF32!, cfg.rmsNormEps);
				qIn = h;
				kIn = h;
				vIn = h;
			} else {
				const S = curBlocks.length + 1;
				const stacked = new Float32Array(S * H);
				for (let s = 0; s < curBlocks.length; s++) stacked.set(curBlocks[s]!, s * H);
				stacked.set(curX, curBlocks.length * H);
				const Q = lw.isSliding ? 1 : 3;
				if (messages4 === null) {
					const outNormW = lw.isSliding ? lw.attnNormF32! : lw.qkvNormF32!;
					const normed = referenceAttnRes(stacked, lw.attnQuery, S, Q, H, outNormW);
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
					const mixed = referenceAttnRes(stacked, lw.attnQuery, S, Q, H);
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
						bf16DownInput: this.messageGateDownPolicy === "stored_bf16",
						bf16DownOutput: this.messageGateDownPolicy === "stored_bf16",
					});
					qIn = mg.normed.subarray(0, H);
					kIn = mg.normed.subarray(H, 2 * H);
					vIn = mg.normed.subarray(2 * H, 3 * H);
				}
			}

			// 2. Attention projections
			const qProj = referenceBf16Matvec(lw.wq, qIn, nQ, H);
			const gateProj = referenceBf16Matvec(lw.wGate, qIn, nQ, H);
			const rProj = referenceBf16Matvec(lw.wr, qIn, nR, H);
			const sinkProj = referenceBf16Matvec(lw.wSink, qIn, cfg.numAttentionHeads, H);
			let kProj = referenceBf16Matvec(lw.wk, kIn, nKV, H);
			let vProj = referenceBf16Matvec(lw.wv, vIn, nKV, H);

			// 3. KV short convolutions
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

			if (coverage) {
				coverage.queryNorm = Math.max(coverage.queryNorm, peakHeadNorm(qProj, cfg.headDim, lw.qScale));
				coverage.keyNorm = Math.max(coverage.keyNorm, peakHeadNorm(kProj, cfg.headDim));
				coverage.relativeNorm = Math.max(coverage.relativeNorm, peakHeadNorm(rProj, cfg.dRel, lw.relScale));
			}

			// 4. Prep (L2 clip + V norm + global log scaling) & KV cache update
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

			let kStore = prep.k;
			let vStore = prep.v;
			if (this.kvPrecision === "f16") {
				kStore = unpackF16Slot(packF16Slot(prep.k));
				vStore = unpackF16Slot(packF16Slot(prep.v));
			} else if (this.kvPrecision === "q8") {
				const q8 = packCombinedKvQ8Cpu(prep.k, prep.v);
				const deq = dequantizeCombinedKvQ8Cpu(q8.data, q8.meta);
				kStore = deq.keys;
				vStore = deq.values;
			} else if (this.kvPrecision === "kv35_hadamard") {
				const kv35 = packCombinedKv35Cpu(prep.k, prep.v, cfg.numKeyValueHeads);
				const deq = dequantizeCombinedKv35Cpu(kv35.data, kv35.meta, cfg.numKeyValueHeads, 1);
				kStore = deq.keys;
				vStore = deq.values;
			}
			const slotPos = ring > 0 ? pos % ring : pos;
			cache.kvK.set(kStore, slotPos * nKV);
			cache.kvV.set(vStore, slotPos * nKV);

			// 5. Biased + sink + gated decode attention + output projection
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

			// 6. Post-attention static sconv + block boundary push / residual add
			const aConv = referenceStaticSconv(oProj, lw.attnSconv, cache.attnConv);
			cache.attnConv = aConv.nextState;
			const residual = new Float32Array(H);
			if (step.isBoundary) {
				curBlocks.push(curX);
				residual.set(aConv.out);
			} else {
				for (let d = 0; d < H; d++) residual[d] = aConv.out[d]! + curX[d]!;
			}

			// 7. MLP input (AttnRes + optional MessageGate + RMSNorm)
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
					bf16DownInput: this.messageGateDownPolicy === "stored_bf16",
					bf16DownOutput: this.messageGateDownPolicy === "stored_bf16",
				});
				mlpIn = mg.normed;
			}

			// 8. Sigmoid+bias router + NVFP4/MXFP8 SiTU MoE + post-MLP sconv + residual
			const routed = cpuSigmoidBiasRoute(
				mlpIn,
				lw.gateWeightBf16,
				lw.gateBias,
				cfg.nRoutedExperts,
				H,
				cfg.numExpertsPerTok,
				cfg.routeScale,
			);
			if (coverage) {
				const gateField = lw.mode === "nvfp4" ? "nvfp4Gate" : "mxfp8Gate";
				const upField = lw.mode === "nvfp4" ? "nvfp4Up" : "mxfp8Up";
				for (const expert of routed.indices) {
					// Sample four actual rows for every routed expert in each visit.
					for (let row = 0; row < Math.min(4, cfg.intermediateSize); row++) {
						const offset = 2 * (expert * cfg.intermediateSize + row) * H;
						let gate = 0;
						let up = 0;
						for (let col = 0; col < H; col++) {
							gate += lw.w13F32[offset + col]! * mlpIn[col]!;
							up += lw.w13F32[offset + H + col]! * mlpIn[col]!;
						}
						coverage[gateField] = Math.max(coverage[gateField], Math.abs(gate));
						coverage[upField] = Math.max(coverage[upField], Math.abs(up));
						const capped = cfg.mlpGateSoftcap * Math.tanh(gate / cfg.mlpGateSoftcap);
						const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
						coverage.sigmoidDifference = Math.max(coverage.sigmoidDifference, Math.abs(sigmoid(gate) - sigmoid(capped)));
					}
				}
			}
			const zeroRes = new Float32Array(H);
			const moeOut = referenceInklingMoEFfn(
				lw.w13F32,
				lw.w2F32,
				mlpIn,
				zeroRes,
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
			// Save pre-loop state right before entering pass 0 of the middle cycle
			if (step.visit === cfg.loopStart) {
				preX = x;
				preBlocks = [...blocks];
				numPreBlocks = preBlocks.length;
			}
			// On entering each subsequent loop pass p >= 1, compute batched cross-pass messages & reset state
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
			if (wanted.has(step.visit)) {
				taps.set(step.visit, new Float32Array(x));
			}
			const msgs =
				step.loopOffset >= 0 && passMessages
					? passMessages.subarray(step.loopOffset * 4 * H, (step.loopOffset + 1) * 4 * H)
					: null;
			x = runLayer(step, x, blocks, msgs);
		}

		// Final block AttnRes + norm
		const SFin = blocks.length + 1;
		const stackedFin = new Float32Array(SFin * H);
		for (let s = 0; s < blocks.length; s++) stackedFin.set(blocks[s]!, s * H);
		stackedFin.set(x, blocks.length * H);
		const finalHidden = referenceAttnRes(stackedFin, this.outputQuery, SFin, 1, H, this.finalNormW);
		const totalV = logicalVisits(cfg);
		if (wanted.has(totalV)) {
			taps.set(totalV, new Float32Array(finalHidden));
		}

		if (coverage) {
			const rawLogits = referenceBf16Matvec(this.unembedU32, finalHidden, cfg.unpaddedVocabSize, H);
			for (const value of rawLogits) coverage.rawLogit = Math.max(coverage.rawLogit, Math.abs(value));
		}

		// Unembed + logit softcap over unpadded_vocab_size
		const logits = referenceBf16Matvec(this.unembedU32, finalHidden, cfg.unpaddedVocabSize, H, {
			softcap: cfg.finalLogitSoftcapping,
		});
		let nextToken = 0;
		let best = -Infinity;
		for (let v = 0; v < logits.length; v++) {
			if (logits[v]! > best) {
				best = logits[v]!;
				nextToken = v;
			}
		}
		this.position++;
		return { tokenId, nextToken, logits, taps };
	}

	/** Build a `training/native/capture.py`-compatible `capture.safetensors` buffer from this CPU reference. */
	buildNativeCaptureFixture(promptTokens: number[], steps: number, coverage?: InklingStressCoverage): Uint8Array {
		if (promptTokens.length < 1 || steps < 1) throw new RangeError("promptTokens and steps must be non-empty");
		this.reset();
		const cfg = this.config;
		const H = cfg.hiddenSize;
		const tapIds = cfg.targetLayerIds;
		const total = steps + 7;
		const features = new Float32Array(steps * tapIds.length * H);
		const logitsArr = new Float32Array(steps * cfg.unpaddedVocabSize);
		const inputTokens = new Uint32Array(steps);
		const greedyTokens = new Uint32Array(total);
		const labels = new Uint32Array(steps * 8);

		let lastStep!: InklingStepOutput;
		for (let i = 0; i < promptTokens.length; i++) {
			lastStep = this.forwardToken(promptTokens[i]!, tapIds, coverage);
		}
		for (let step = 0; step < total; step++) {
			const res = step === 0 ? lastStep : this.forwardToken(greedyTokens[step - 1]!, tapIds, coverage);
			greedyTokens[step] = res.nextToken;
			if (step < steps) {
				inputTokens[step] = step === 0 ? promptTokens[promptTokens.length - 1]! : greedyTokens[step - 1]!;
				logitsArr.set(res.logits, step * cfg.unpaddedVocabSize);
				for (let t = 0; t < tapIds.length; t++) {
					features.set(res.taps.get(tapIds[t]!)!, (step * tapIds.length + t) * H);
				}
			}
		}
		for (let s = 0; s < steps; s++) {
			for (let h = 0; h < 8; h++) labels[s * 8 + h] = greedyTokens[s + h]!;
		}
		return encodeSafetensors([
			{ name: "features", dtype: "F32", shape: [steps, tapIds.length * H], bytes: f32Bytes(features) },
			{ name: "labels", dtype: "U32", shape: [steps, 8], bytes: u32Bytes(labels) },
			{ name: "logits", dtype: "F32", shape: [steps, cfg.unpaddedVocabSize], bytes: f32Bytes(logitsArr) },
			{ name: "input_tokens", dtype: "U32", shape: [steps], bytes: u32Bytes(inputTokens) },
			{ name: "greedy_tokens", dtype: "U32", shape: [total], bytes: u32Bytes(greedyTokens) },
		]);
	}
}
