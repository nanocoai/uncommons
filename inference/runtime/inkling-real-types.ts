// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Published `thinkingmachines/Inkling-2-Mini @ fcd43a4` configuration, schedule helpers,
// complete 822-tensor LLM safetensors schema validator, and `capture.safetensors` parser.
// Matches `Quorafind/inkling2-mlx @ 495e4a9` (`model.py`, `loader.py`) & `training/native/capture.py`.

import {
	parseSafetensorsBuffer,
	type ParsedSafetensorsHeader,
	type SafetensorsDType,
} from "../loader/safetensors.ts";

export interface InklingRealConfig {
	hiddenSize: number;
	numHiddenLayers: number;
	vocabSize: number;
	unpaddedVocabSize: number;
	numAttentionHeads: number;
	numKeyValueHeads: number;
	headDim: number;
	dRel: number;
	relExtent: number;
	slidingWindowSize: number;
	localLayerIds: number[];
	sconvKernelSize: number;
	nLayersPerAttnResBlock: number;
	attnResNormalizeValues: boolean;
	nRoutedExperts: number;
	numExpertsPerTok: number;
	intermediateSize: number;
	mlpGateSoftcap: number;
	mlpUpSoftcap: number;
	routeScale: number;
	qkL2ClipThreshold: number;
	relL2ClipThreshold: number;
	logScalingAlpha: number;
	logScalingNFloor: number;
	rmsNormEps: number;
	finalLogitSoftcapping: number;
	loopStart: number;
	loopEnd: number;
	numPasses: number;
	gateRank: number;
	targetLayerIds: number[];
	eosTokenId: number;
}

/** Exact published `thinkingmachines/Inkling-2-Mini @ fcd43a4` configuration (24 physical -> 48 logical visits). */
export const INKLING_2_MINI_PUBLISHED_CONFIG: InklingRealConfig = {
	hiddenSize: 2304,
	numHiddenLayers: 24,
	vocabSize: 201024,
	unpaddedVocabSize: 200058,
	numAttentionHeads: 24,
	numKeyValueHeads: 8,
	headDim: 128,
	dRel: 16,
	relExtent: 1024,
	slidingWindowSize: 1024,
	localLayerIds: [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
	sconvKernelSize: 4,
	nLayersPerAttnResBlock: 6,
	attnResNormalizeValues: true,
	nRoutedExperts: 128,
	numExpertsPerTok: 8,
	intermediateSize: 1152,
	mlpGateSoftcap: 4.0,
	mlpUpSoftcap: 25.0,
	routeScale: 8.0,
	qkL2ClipThreshold: 22.627416997969522,
	relL2ClipThreshold: 8.0,
	logScalingAlpha: 0.1,
	logScalingNFloor: 8192,
	rmsNormEps: 1e-6,
	finalLogitSoftcapping: 30.0,
	loopStart: 6,
	loopEnd: 18,
	numPasses: 3,
	gateRank: 64,
	targetLayerIds: [5, 23, 41, 48],
	eosTokenId: 200006,
};

/**
 * Compact 24-physical -> 48-logical-visit Inkling 2 Mini parity fixture (~16 MB binary safetensors).
 * Preserves the EXACT production 48-visit schedule (layers 0..5, 6..17 x3 passes, 18..23),
 * global dynamic-sconv 3-norm layers [5, 11, 17, 23], 20 NVFP4 + 4 MXFP8 MoE layers,
 * head_dim=128, d_rel=16, sliding ring wrap-around (window=4), and all 4 capture taps [5, 23, 41, 48].
 */
export const INKLING_PARITY_48_CONFIG: InklingRealConfig = {
	hiddenSize: 128,
	numHiddenLayers: 24,
	vocabSize: 256,
	unpaddedVocabSize: 250,
	numAttentionHeads: 2,
	numKeyValueHeads: 1,
	headDim: 128,
	dRel: 16,
	relExtent: 16,
	slidingWindowSize: 4,
	localLayerIds: [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
	sconvKernelSize: 4,
	nLayersPerAttnResBlock: 6,
	attnResNormalizeValues: true,
	nRoutedExperts: 8,
	numExpertsPerTok: 4,
	intermediateSize: 128,
	mlpGateSoftcap: 4.0,
	mlpUpSoftcap: 25.0,
	routeScale: 8.0,
	qkL2ClipThreshold: 22.627416997969522,
	relL2ClipThreshold: 8.0,
	logScalingAlpha: 0.1,
	logScalingNFloor: 4,
	rmsNormEps: 1e-6,
	finalLogitSoftcapping: 30.0,
	loopStart: 6,
	loopEnd: 18,
	numPasses: 3,
	gateRank: 16,
	targetLayerIds: [5, 23, 41, 48],
	eosTokenId: 249,
};

export function parseInklingRealConfig(raw: unknown): InklingRealConfig {
	if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
		throw new RangeError("Invalid Inkling config JSON");
	}
	const root = raw as Record<string, unknown>;
	const tc = (root.text_config && typeof root.text_config === "object"
		? root.text_config
		: root) as Record<string, unknown>;
	const loop = (tc.loop_config && typeof tc.loop_config === "object"
		? tc.loop_config
		: {}) as Record<string, unknown>;
	const mtp = (root.mtp_config && typeof root.mtp_config === "object"
		? root.mtp_config
		: {}) as Record<string, unknown>;

	const intPos = (val: unknown, fallback: number, name: string): number => {
		const n = val === undefined ? fallback : Number(val);
		if (!Number.isInteger(n) || n < 1) throw new RangeError(`Invalid config.${name}: ${val}`);
		return n;
	};
	const numPos = (val: unknown, fallback: number, name: string): number => {
		const n = val === undefined ? fallback : Number(val);
		if (!Number.isFinite(n) || n < 0) throw new RangeError(`Invalid config.${name}: ${val}`);
		return n;
	};

	const numHiddenLayers = intPos(tc.num_hidden_layers ?? tc.numHiddenLayers, 24, "num_hidden_layers");
	const vocabSize = intPos(tc.vocab_size ?? tc.vocabSize, 201024, "vocab_size");
	const unpaddedVocabSize = intPos(
		tc.unpadded_vocab_size ?? tc.unpaddedVocabSize,
		Math.min(vocabSize, 200058),
		"unpadded_vocab_size",
	);
	if (unpaddedVocabSize > vocabSize) {
		throw new RangeError(`unpadded_vocab_size (${unpaddedVocabSize}) exceeds vocab_size (${vocabSize})`);
	}

	const rawLocal = tc.local_layer_ids ?? tc.localLayerIds;
	const localLayerIds = Array.isArray(rawLocal)
		? rawLocal.map((x) => {
				const n = Number(x);
				if (!Number.isInteger(n) || n < 0 || n >= numHiddenLayers) {
					throw new RangeError(`Invalid local_layer_id: ${x}`);
				}
				return n;
			})
		: INKLING_2_MINI_PUBLISHED_CONFIG.localLayerIds.filter((i) => i < numHiddenLayers);

	const loopStart = Number(loop.core_start ?? tc.loopStart ?? 6);
	const loopEnd = Number(loop.core_end ?? tc.loopEnd ?? 18);
	const numPasses = intPos(loop.num_passes ?? tc.numPasses, 3, "num_passes");
	const gateRank = intPos(loop.gate_rank ?? tc.gateRank, 64, "gate_rank");
	if (!Number.isInteger(loopStart) || !Number.isInteger(loopEnd) || loopStart < 0 || loopEnd <= loopStart || loopEnd > numHiddenLayers) {
		throw new RangeError(`Invalid loop range [${loopStart}, ${loopEnd}) for ${numHiddenLayers} layers`);
	}

	const hiddenSize = intPos(tc.hidden_size ?? tc.hiddenSize, 2304, "hidden_size");
	const numAttentionHeads = intPos(tc.num_attention_heads ?? tc.numAttentionHeads, 24, "num_attention_heads");
	const numKeyValueHeads = intPos(tc.num_key_value_heads ?? tc.numKeyValueHeads, 8, "num_key_value_heads");
	if (numAttentionHeads % numKeyValueHeads !== 0) {
		throw new RangeError(`numAttentionHeads (${numAttentionHeads}) must be divisible by numKeyValueHeads (${numKeyValueHeads})`);
	}

	const rawTaps = mtp.target_layer_ids ?? tc.targetLayerIds;
	const totalVisits = numHiddenLayers + (numPasses - 1) * (loopEnd - loopStart);
	const targetLayerIds = Array.isArray(rawTaps)
		? rawTaps.map((x) => {
				const n = Number(x);
				if (!Number.isInteger(n) || n < 0 || n > totalVisits) {
					throw new RangeError(`Invalid target_layer_id: ${x}`);
				}
				return n;
			})
		: [Math.min(5, totalVisits), Math.min(23, totalVisits), Math.min(41, totalVisits), totalVisits];

	const cfg: InklingRealConfig = {
		hiddenSize,
		numHiddenLayers,
		vocabSize,
		unpaddedVocabSize,
		numAttentionHeads,
		numKeyValueHeads,
		headDim: intPos(tc.head_dim ?? tc.headDim, 128, "head_dim"),
		dRel: intPos(tc.d_rel ?? tc.dRel, 16, "d_rel"),
		relExtent: intPos(tc.rel_extent ?? tc.relExtent, 1024, "rel_extent"),
		slidingWindowSize: intPos(tc.sliding_window_size ?? tc.slidingWindowSize, 1024, "sliding_window_size"),
		localLayerIds,
		sconvKernelSize: intPos(tc.sconv_kernel_size ?? tc.sconvKernelSize, 4, "sconv_kernel_size"),
		nLayersPerAttnResBlock: intPos(
			tc.n_layers_per_attn_res_block ?? tc.nLayersPerAttnResBlock,
			6,
			"n_layers_per_attn_res_block",
		),
		attnResNormalizeValues: Boolean(tc.attn_res_normalize_values ?? tc.attnResNormalizeValues ?? true),
		nRoutedExperts: intPos(tc.n_routed_experts ?? tc.nRoutedExperts, 128, "n_routed_experts"),
		numExpertsPerTok: intPos(tc.num_experts_per_tok ?? tc.numExpertsPerTok, 8, "num_experts_per_tok"),
		intermediateSize: intPos(tc.intermediate_size ?? tc.intermediateSize, 1152, "intermediate_size"),
		mlpGateSoftcap: numPos(tc.mlp_gate_softcap ?? tc.mlpGateSoftcap, 4.0, "mlp_gate_softcap"),
		mlpUpSoftcap: numPos(tc.mlp_up_softcap ?? tc.mlpUpSoftcap, 25.0, "mlp_up_softcap"),
		routeScale: numPos(tc.route_scale ?? tc.routeScale, 8.0, "route_scale"),
		qkL2ClipThreshold: numPos(tc.qk_l2_clip_threshold ?? tc.qkL2ClipThreshold, 22.627416997969522, "qk_l2_clip_threshold"),
		relL2ClipThreshold: numPos(tc.rel_l2_clip_threshold ?? tc.relL2ClipThreshold, 8.0, "rel_l2_clip_threshold"),
		logScalingAlpha: numPos(tc.log_scaling_alpha ?? tc.logScalingAlpha, 0.1, "log_scaling_alpha"),
		logScalingNFloor: intPos(tc.log_scaling_n_floor ?? tc.logScalingNFloor, 8192, "log_scaling_n_floor"),
		rmsNormEps: numPos(tc.rms_norm_eps ?? tc.rmsNormEps, 1e-6, "rms_norm_eps"),
		finalLogitSoftcapping: numPos(tc.final_logit_softcapping ?? tc.finalLogitSoftcapping, 30.0, "final_logit_softcapping"),
		loopStart,
		loopEnd,
		numPasses,
		gateRank,
		targetLayerIds,
		eosTokenId: Number.isInteger(Number(root.eos_token_id ?? tc.eosTokenId))
			? Number(root.eos_token_id ?? tc.eosTokenId)
			: 200006,
	};
	if (cfg.numExpertsPerTok > cfg.nRoutedExperts) {
		throw new RangeError(`numExpertsPerTok (${cfg.numExpertsPerTok}) > nRoutedExperts (${cfg.nRoutedExperts})`);
	}
	if (cfg.sconvKernelSize !== 4) {
		throw new RangeError(`Only sconvKernelSize=4 is supported (got ${cfg.sconvKernelSize})`);
	}
	return cfg;
}

/** Total logical layer visits per token (24 + (3 - 1) * 12 = 48 for Inkling 2 Mini). */
export function logicalVisits(cfg: InklingRealConfig): number {
	return cfg.numHiddenLayers + (cfg.numPasses - 1) * (cfg.loopEnd - cfg.loopStart);
}

/** Whether physical layer `layerIdx` uses sliding-window attention + static KV short-conv. */
export function isSlidingLayer(cfg: InklingRealConfig, layerIdx: number): boolean {
	return cfg.localLayerIds.includes(layerIdx);
}

/** Whether physical layer `layerIdx` starts a new AttnRes block (pushes `x` into `blocks[]`). */
export function isBlockBoundary(cfg: InklingRealConfig, layerIdx: number): boolean {
	return layerIdx % cfg.nLayersPerAttnResBlock === 0;
}

/** Whether physical layer `layerIdx` belongs to the looped middle cycle [loopStart, loopEnd). */
export function isLoopLayer(cfg: InklingRealConfig, layerIdx: number): boolean {
	return layerIdx >= cfg.loopStart && layerIdx < cfg.loopEnd;
}

/**
 * Execution schedule matching `inkling2_mini/model.py` (`TextModel._forward` & `make_cache`):
 *   - Pre-loop layers 0..loopStart-1 -> cache index = layerIdx
 *   - Pass 0 middle layers loopStart..loopEnd-1 -> cache index = layerIdx
 *   - Pass p >= 1 middle layers -> cache index = numHiddenLayers + (p - 1) * numLoopLayers + (layerIdx - loopStart)
 *   - Post-loop layers loopEnd..numHiddenLayers-1 -> cache index = layerIdx
 */
export interface VisitStepSpec {
	visit: number;
	layerIdx: number;
	passIdx: number; // 0 for pre/pass0/post, 1..numPasses-1 for looped message passes
	cacheIdx: number;
	loopOffset: number; // -1 if not a message pass, else 0..numLoopLayers-1
	isSliding: boolean;
	isBoundary: boolean;
}

export function buildVisitSchedule(cfg: InklingRealConfig): VisitStepSpec[] {
	const steps: VisitStepSpec[] = [];
	const numLoop = cfg.loopEnd - cfg.loopStart;
	let visit = 0;

	for (let i = 0; i < cfg.loopStart; i++) {
		steps.push({
			visit: visit++,
			layerIdx: i,
			passIdx: 0,
			cacheIdx: i,
			loopOffset: -1,
			isSliding: isSlidingLayer(cfg, i),
			isBoundary: isBlockBoundary(cfg, i),
		});
	}
	for (let i = cfg.loopStart; i < cfg.loopEnd; i++) {
		steps.push({
			visit: visit++,
			layerIdx: i,
			passIdx: 0,
			cacheIdx: i,
			loopOffset: -1,
			isSliding: isSlidingLayer(cfg, i),
			isBoundary: isBlockBoundary(cfg, i),
		});
	}
	for (let p = 1; p < cfg.numPasses; p++) {
		const cacheBase = cfg.numHiddenLayers + (p - 1) * numLoop;
		for (let j = 0; j < numLoop; j++) {
			const i = cfg.loopStart + j;
			steps.push({
				visit: visit++,
				layerIdx: i,
				passIdx: p,
				cacheIdx: cacheBase + j,
				loopOffset: j,
				isSliding: isSlidingLayer(cfg, i),
				isBoundary: isBlockBoundary(cfg, i),
			});
		}
	}
	for (let i = cfg.loopEnd; i < cfg.numHiddenLayers; i++) {
		steps.push({
			visit: visit++,
			layerIdx: i,
			passIdx: 0,
			cacheIdx: i,
			loopOffset: -1,
			isSliding: isSlidingLayer(cfg, i),
			isBoundary: isBlockBoundary(cfg, i),
		});
	}
	return steps;
}

export interface ExpectedTensorSpec {
	name: string;
	dtype: SafetensorsDType;
	shape: number[];
}

/**
 * Enumerate EVERY LLM tensor in raw published `thinkingmachines/Inkling-2-Mini @ fcd43a4`
 * safetensors format (`822` tensors for the full 24-layer checkpoint; vision tensors excluded).
 */
export function expectedInklingLlmTensors(
	cfg: InklingRealConfig,
	expertModes: ReadonlyMap<number, "nvfp4" | "mxfp8">,
): ExpectedTensorSpec[] {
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

	const specs: ExpectedTensorSpec[] = [
		{ name: "model.llm.embed.weight", dtype: "BF16", shape: [V, H] },
		{ name: "model.llm.embed_norm.weight", dtype: "BF16", shape: [H] },
		{ name: "model.llm.norm.weight", dtype: "BF16", shape: [H] },
		{ name: "model.llm.unembed.weight", dtype: "BF16", shape: [V, H] },
		{ name: "model.llm.attn_res.output_query", dtype: "F32", shape: [H] },
		{ name: "model.llm.middle_cycle_cross_pass_queries", dtype: "F32", shape: [2 * numLoop, H] },
		{ name: "model.llm.middle_cycle_cross_pass_kv_queries", dtype: "F32", shape: [2 * numLoop, H] },
	];

	for (let i = 0; i < cfg.numHiddenLayers; i++) {
		const sliding = isSlidingLayer(cfg, i);
		const mode = expertModes.get(i);
		if (!mode) throw new RangeError(`Missing expert quantization mode for layer ${i}`);

		if (i > 0) {
			specs.push({
				name: `model.llm.attn_res.attn_queries.${i - 1}`,
				dtype: "F32",
				shape: sliding ? [H] : [3, H],
			});
		}
		specs.push({ name: `model.llm.attn_res.mlp_queries.${i}`, dtype: "F32", shape: [H] });

		const p = `model.llm.layers.${i}`;
		specs.push(
			{ name: `${p}.attn.wq_du.weight`, dtype: "BF16", shape: [nQ, H] },
			{ name: `${p}.attn.gate_attn.weight`, dtype: "BF16", shape: [nQ, H] },
			{ name: `${p}.attn.wr_du.weight`, dtype: "BF16", shape: [nR, H] },
			{ name: `${p}.attn.attn_sink_proj.weight`, dtype: "BF16", shape: [cfg.numAttentionHeads, H] },
			{ name: `${p}.attn.wk_dv.weight`, dtype: "BF16", shape: [nKV, H] },
			{ name: `${p}.attn.wv_dv.weight`, dtype: "BF16", shape: [nKV, H] },
			{ name: `${p}.attn.wo_ud.weight`, dtype: "BF16", shape: [H, nQ] },
			{ name: `${p}.attn.q_l2_clip.scale`, dtype: "BF16", shape: [cfg.numAttentionHeads, cfg.headDim] },
			{ name: `${p}.attn.rel_l2_clip.scale`, dtype: "BF16", shape: [cfg.numAttentionHeads, cfg.dRel] },
			{ name: `${p}.attn.rel_logits_proj.proj`, dtype: "BF16", shape: [cfg.dRel, sliding ? cfg.slidingWindowSize : cfg.relExtent] },
			{ name: `${p}.attn_sconv.weight`, dtype: "BF16", shape: [H, 1, K] },
			{ name: `${p}.mlp_norm.weight`, dtype: "BF16", shape: [H] },
			{ name: `${p}.mlp_sconv.weight`, dtype: "BF16", shape: [H, 1, K] },
			{ name: `${p}.mlp.gate.weight`, dtype: "BF16", shape: [E, H] },
			{ name: `${p}.mlp.gate.bias`, dtype: "F32", shape: [E] },
		);

		if (sliding) {
			specs.push(
				{ name: `${p}.attn_norm.weight`, dtype: "BF16", shape: [H] },
				{ name: `${p}.attn.k_sconv.weight`, dtype: "BF16", shape: [nKV, 1, K] },
				{ name: `${p}.attn.v_sconv.weight`, dtype: "BF16", shape: [nKV, 1, K] },
			);
		} else {
			specs.push(
				{ name: `${p}.q_input_norm.weight`, dtype: "BF16", shape: [H] },
				{ name: `${p}.k_input_norm.weight`, dtype: "BF16", shape: [H] },
				{ name: `${p}.v_input_norm.weight`, dtype: "BF16", shape: [H] },
				{ name: `${p}.attn.k_sconv.static_w`, dtype: "BF16", shape: [K, nKV] },
				{ name: `${p}.attn.k_sconv.weight_proj`, dtype: "BF16", shape: [cfg.numKeyValueHeads * K, H] },
				{ name: `${p}.attn.v_sconv.static_w`, dtype: "BF16", shape: [K, nKV] },
				{ name: `${p}.attn.v_sconv.weight_proj`, dtype: "BF16", shape: [cfg.numKeyValueHeads * K, H] },
			);
		}

		if (isLoopLayer(cfg, i)) {
			for (const role of ["attn", "k", "v", "mlp"] as const) {
				specs.push(
					{ name: `${p}.controllers.${role}.down_weight`, dtype: "BF16", shape: [R, 2 * H] },
					{ name: `${p}.controllers.${role}.forget_weight`, dtype: "BF16", shape: [H, R] },
					{ name: `${p}.controllers.${role}.gain_weight`, dtype: "BF16", shape: [H, R] },
				);
			}
		}

		if (mode === "nvfp4") {
			specs.push(
				{ name: `${p}.mlp.experts.w13_weight`, dtype: "U8", shape: [E, 2 * I, H / 2] },
				{ name: `${p}.mlp.experts.w13_weight_scale`, dtype: "F8_E4M3", shape: [E, 2 * I, H / 16] },
				{ name: `${p}.mlp.experts.w13_weight_amax`, dtype: "F32", shape: [E] },
				{ name: `${p}.mlp.experts.w13_weight_outer_scale_denominator`, dtype: "F32", shape: [1] },
				{ name: `${p}.mlp.experts.w2_weight`, dtype: "U8", shape: [E, H, I / 2] },
				{ name: `${p}.mlp.experts.w2_weight_scale`, dtype: "F8_E4M3", shape: [E, H, I / 16] },
				{ name: `${p}.mlp.experts.w2_weight_amax`, dtype: "F32", shape: [E] },
				{ name: `${p}.mlp.experts.w2_weight_outer_scale_denominator`, dtype: "F32", shape: [1] },
			);
		} else {
			specs.push(
				{ name: `${p}.mlp.experts.w13_weight`, dtype: "F8_E4M3", shape: [E, 2 * I, H] },
				{ name: `${p}.mlp.experts.w13_weight_scale`, dtype: "U8", shape: [E, 2 * I, H / 32] },
				{ name: `${p}.mlp.experts.w2_weight`, dtype: "F8_E4M3", shape: [E, H, I] },
				{ name: `${p}.mlp.experts.w2_weight_scale`, dtype: "U8", shape: [E, H, I / 32] },
			);
		}
	}
	return specs;
}

export interface InklingHeaderValidation {
	ok: boolean;
	expectedLlmTensors: number;
	matchedLlmTensors: number;
	skippedVisionTensors: number;
	missing: string[];
	mismatched: string[];
	unexpectedLlm: string[];
	totalLlmBytes: number;
	totalVisionBytes: number;
}

/** Validate a parsed safetensors header against the exact published Inkling 2 Mini LLM schema. */
export function validateInklingSafetensorsHeader(
	header: ParsedSafetensorsHeader,
	cfg: InklingRealConfig,
	expertModes: ReadonlyMap<number, "nvfp4" | "mxfp8">,
): InklingHeaderValidation {
	const expected = expectedInklingLlmTensors(cfg, expertModes);
	const expectedMap = new Map(expected.map((e) => [e.name, e]));
	const missing: string[] = [];
	const mismatched: string[] = [];
	const unexpectedLlm: string[] = [];
	let matched = 0;
	let skippedVisionTensors = 0;
	let totalLlmBytes = 0;
	let totalVisionBytes = 0;

	for (const [name, spec] of expectedMap) {
		const got = header.tensors.get(name);
		if (!got) {
			missing.push(name);
			continue;
		}
		const shapeMatch =
			got.shape.length === spec.shape.length &&
			got.shape.every((dim, idx) => dim === spec.shape[idx]);
		if (got.dtype !== spec.dtype || !shapeMatch) {
			mismatched.push(
				`${name}: expected ${spec.dtype}${JSON.stringify(spec.shape)}, got ${got.dtype}${JSON.stringify(got.shape)}`,
			);
			continue;
		}
		matched++;
		totalLlmBytes += got.byteLength;
	}

	for (const [name, entry] of header.tensors) {
		if (name.startsWith("model.visual.") || name.startsWith("vision_tower.")) {
			skippedVisionTensors++;
			totalVisionBytes += entry.byteLength;
		} else if (!expectedMap.has(name)) {
			unexpectedLlm.push(name);
		}
	}

	return {
		ok: missing.length === 0 && mismatched.length === 0 && unexpectedLlm.length === 0,
		expectedLlmTensors: expected.length,
		matchedLlmTensors: matched,
		skippedVisionTensors,
		missing,
		mismatched,
		unexpectedLlm,
		totalLlmBytes,
		totalVisionBytes,
	};
}

/** Parsed `training/native/capture.py` `capture.safetensors` fixture. */
export interface InklingNativeCapture {
	steps: number;
	featureWidth: number;
	unpaddedVocab: number;
	features: Float32Array; // [steps, 4*H]
	logits: Float32Array; // [steps, unpaddedVocab]
	labels: Uint32Array; // [steps, 8]
	inputTokens: Uint32Array; // [steps]
	greedyTokens: Uint32Array; // [steps + 7]
}

export function parseInklingNativeCapture(bytes: Uint8Array): InklingNativeCapture {
	const header = parseSafetensorsBuffer(bytes);
	const tensor = (name: string, dtype: SafetensorsDType, rank: number) => {
		const entry = header.tensors.get(name);
		if (!entry) throw new RangeError(`capture.safetensors missing tensor ${name}`);
		if (entry.dtype !== dtype) {
			throw new RangeError(`capture.safetensors ${name} expected ${dtype}, got ${entry.dtype}`);
		}
		if (entry.shape.length !== rank || entry.shape.some((dim) => dim === 0)) {
			throw new RangeError(`capture.safetensors ${name} expected non-empty rank ${rank}`);
		}
		return entry;
	};
	const f = tensor("features", "F32", 2);
	const l = tensor("logits", "F32", 2);
	const lab = tensor("labels", "U32", 2);
	const inp = tensor("input_tokens", "U32", 1);
	const gr = tensor("greedy_tokens", "U32", 1);
	const steps = f.shape[0]!;
	if (l.shape[0] !== steps || lab.shape[0] !== steps || inp.shape[0] !== steps) {
		throw new RangeError("Inconsistent step counts in capture.safetensors");
	}
	if (lab.shape[1] !== 8) throw new RangeError("capture.safetensors labels expected eight horizons");
	if (gr.shape[0] !== steps + 7) throw new RangeError("capture.safetensors greedy_tokens expected steps + 7 entries");

	const copy = ({ fileOffset, byteLength }: typeof f) => {
		const ab = new ArrayBuffer(byteLength);
		new Uint8Array(ab).set(bytes.subarray(fileOffset, fileOffset + byteLength));
		return ab;
	};
	const floatTensor = (entry: typeof f) => {
		const values = new Float32Array(copy(entry));
		if (!values.every(Number.isFinite)) {
			throw new RangeError(`Non-finite reference values in capture.safetensors ${entry.name}`);
		}
		return values;
	};
	return {
		steps,
		featureWidth: f.shape[1]!,
		unpaddedVocab: l.shape[1]!,
		features: floatTensor(f),
		logits: floatTensor(l),
		labels: new Uint32Array(copy(lab)),
		inputTokens: new Uint32Array(copy(inp)),
		greedyTokens: new Uint32Array(copy(gr)),
	};
}
