// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/loader/inkling-16gb-profile.ts
//
// Track B Capstone (`2b.9`, purely additive in `inference/loader/` — zero edits to
// `inkling-real-engine.ts` or `inkling-spec-engine.ts`, importing strictly from landed `main` modules):
//
// Plans 16 GB budgets and exposes a single-device component bundle:
//   1. Axis 1 — MoE Experts (`inkling-slab-streaming-moe.ts`, 15e90bb): Q25_G64 / Balanced (16 Q25 + 8 Q3)
//   2. Axis 2 — Dense + LM (`inkling-dense-q3.ts` 6becee1 + `inkling-dense-quant.ts`):
//               Hybrid Q3A Attn + Q4 LM Head (measured on a 1,024-row head slice) or full Q3S/Q3A/Q4
//   3. Axis 3 — KV Cache (`inkling-hadamard-kv35.ts`, f918cc7): 3.5-bit FWHT_128 PosBlock8 KV (4.57x vs F16)
//   4. Axis 4 — Pre-Warmed OPFS Streaming (`inkling-stage2-envelope.ts` + `inkling-stage2-real-streamer.ts` c9b2778):
//               Measured separately; a plan with cold experts needs streaming.

import {
	KV35_BYTES_PER_HEAD_SLOT,
	createInklingHadamardKv35Adapter,
	inklingKv35MemoryStats,
	type InklingKvCacheAdapter,
} from "../kv/inkling-hadamard-kv35.ts";
import {
	createInklingDenseQ3Pipelines,
	q3DenseBufferSizes,
	type InklingDenseQ3Pipelines,
} from "../quant/inkling-dense-q3.ts";
import { SUB_95_GIB_CEILING_BYTES } from "../quant/inkling-mixed-moe-quant.ts";
import {
	createSlabStreamingMoePipelines,
	type SlabStreamingMoePipelines,
} from "../quant/inkling-slab-streaming-moe.ts";
import {
	createInklingDenseQuantPipelines,
	denseQuantBufferSizes,
	type InklingDenseQuantPipelines,
} from "../webgpu/inkling-dense-quant.ts";
import {
	INKLING_EXPERTS,
	INKLING_H,
	INKLING_I,
	INKLING_PHYSICAL_LAYERS,
	INKLING_TOPK,
	STAGE2_DEFAULT_GPU_CEILING_BYTES,
	balanced93GibLayerFormats,
	computeQ25ExpertSlabLayout,
	computeQ3ExpertSlabLayout,
	type Stage2ExpertFormat,
} from "./inkling-stage2-envelope.ts";

// ------------------------------------------------------------------ 1. Profile Types & Exact Published Constants

export type Inkling16GbProfileId =
	| "16gb-all-resident-hybrid"
	| "16gb-all-resident-balanced"
	| "16gb-all-resident-q3s"
	| "16gb-strict-8.5gib-opfs";

export type ProfileExpertMode = "all-q25" | "balanced-9.3gib";
export type ProfileDenseFormat = "q4" | "q3a" | "q3s";
export type ProfileKvFormat = "kv35_hadamard" | "f16";
/**
 * Embedding table placement:
 * - `"bf16_gpu_current"`: matches current `InklingRealEngine` (926.3 MiB BF16 embed resident in VRAM).
 * - `"cpu_indexed_zero_vram"`: token-ID lookup on CPU (uploads only 1 row = 4.5 KiB/token -> 0 B VRAM).
 */
export type ProfileEmbedPolicy = "bf16_gpu_current" | "cpu_indexed_zero_vram";

export interface Inkling16GbProfileSpec {
	readonly id: Inkling16GbProfileId;
	readonly title: string;
	readonly summary: string;
	readonly expertMode: ProfileExpertMode;
	readonly denseAttnFormat: ProfileDenseFormat;
	readonly lmHeadFormat: ProfileDenseFormat;
	readonly kvFormat: ProfileKvFormat;
	readonly gpuCeilingBytes: number;
	/** Catalog default; use the plan flag for the actual budget. */
	readonly usesOpfsStreaming: boolean;
	readonly defaultContextTokens: number;
	readonly qualityNotes: string;
}

export interface Inkling16GbMemoryBreakdown {
	readonly profileId: Inkling16GbProfileId;
	readonly contextTokens: number;
	readonly embedPolicy: ProfileEmbedPolicy;
	readonly gpuCeilingBytes: number;
	readonly gpuCeilingGiB: number;
	readonly totalPublishedExperts: number; // 24 * 128 = 3,072
	readonly q25HotSlots: number;
	readonly q3HotSlots: number;
	readonly residentExpertsInVram: number;
	readonly coldExpertsInOpfs: number;
	readonly hotCoverageRatio: number;
	readonly expertVramBytes: number;
	readonly expertOpfsBytes: number;
	readonly denseAttnBytes: number;
	readonly lmHeadBytesUnpadded: number;
	readonly embedVramBytes: number;
	readonly controlVramBytes: number;
	readonly kvCacheBytes: number;
	readonly runtimeScratchBytes: number;
	readonly totalPeakVramBytes: number;
	readonly totalPeakVramGiB: number;
	readonly headroomBytes: number;
	readonly headroomMiB: number;
	readonly fitsStrictCeiling: boolean;
	readonly fitsUnder95GiB: boolean;
	readonly all3072ExpertsResident: boolean;
	readonly denseSavedVsQ4Bytes: number;
	readonly kvSavedVsF16Bytes: number;
}

export interface Inkling16GbProfilePlan {
	readonly spec: Inkling16GbProfileSpec;
	readonly memory: Inkling16GbMemoryBreakdown;
	readonly requiresOpfsStreaming: boolean;
	readonly layerFormats: readonly Stage2ExpertFormat[];
}

export interface Inkling16GbThroughputModel {
	readonly profileId: Inkling16GbProfileId;
	readonly regime: "cool" | "warmed_component_model";
	readonly denseAttn48vMs: number;
	readonly kv35Attn48vMs: number;
	readonly moe48vMs: number;
	readonly lmHead200kMs: number;
	readonly controlAndNormOverheadMs: number;
	readonly steadyOpfsStallMs: number;
	readonly totalK1MsPerToken: number;
	readonly k1TokPerSec: number;
	readonly specK4ProjectedTokPerSec: number;
	readonly specK4AssumedAcceptPerStep: number;
	readonly specK4VerifyOverheadFactor: number;
}

export const PUBLISHED_V_UNPADDED = 200_058; // exact InklingRealEngine LM-head rows (#1579/#1642)
export const PUBLISHED_V_PADDED = 201_024;
export const PUBLISHED_Q_DIM = 24 * 128; // 3072
export const PUBLISHED_KV_DIM = 8 * 128; // 1024
export const PUBLISHED_R_DIM = 24 * 16; // 384
export const PUBLISHED_GLOBAL_VISITS = 8; // 4 physical global layers x 2 passes (or 1+1+4+2 = 8)
export const PUBLISHED_SLIDING_VISITS = 40;
export const PUBLISHED_SLIDING_WINDOW = 1024;
export const PUBLISHED_KV_HEADS = 8;
export const PUBLISHED_EMBED_BF16_BYTES = PUBLISHED_V_PADDED * INKLING_H * 2; // 926,318,592 B (883.4 MiB)
export const PUBLISHED_CONTROL_BYTES = 36 * 1024 * 1024; // norms, sconv, message controllers, routers, rel tables (36 MiB)
export const PUBLISHED_RUNTIME_SCRATCH_BYTES = 180 * 1024 * 1024; // 180 MiB activations + staging + WebGPU scratch

/**
 * Four verified, memory-enforced <= 9.50 GiB profiles spanning quality-first, balanced-Q3,
 * max-headroom coding/tools, and ultra-tight <= 8.50 GiB OPFS streaming envelopes.
 */
export const INKLING_16GB_PROFILES: Readonly<Record<Inkling16GbProfileId, Inkling16GbProfileSpec>> = {
	"16gb-all-resident-hybrid": {
		id: "16gb-all-resident-hybrid",
		title: "16 GB Hybrid (All-Q25 + Q3A Attn + Q4 LM + KV35_H128)",
		summary:
			"Recommended quality-first 16 GB profile: 100% resident at 4K (9.470 GiB) and 97.9% hot at 32K (9.498 GiB) with current BF16 GPU embed, or 100% all-3,072-resident at 32K (8.799 GiB, 718 MiB free) with CPU-indexed embed.",
		expertMode: "all-q25",
		denseAttnFormat: "q3a",
		lmHeadFormat: "q4",
		kvFormat: "kv35_hadamard",
		gpuCeilingBytes: SUB_95_GIB_CEILING_BYTES,
		usesOpfsStreaming: false,
		defaultContextTokens: 32768,
		qualityNotes:
			"All-Q25 experts: 5/6 coding + 4/4 tools (codex-1 227d316, browser Q4-dense/F16-KV); keeps Q4 LM head (1,024-row fcd43a4 slice probe localized 84.4% of Q3A KL delta to 3-bit LM head).",
	},
	"16gb-all-resident-balanced": {
		id: "16gb-all-resident-balanced",
		title: "16 GB Balanced (16 Q25 + 8 Q3 + Q3A Attn + Q4 LM + KV35_H128)",
		summary:
			"Sensitive-layer Q3 protection (L0, L5, L11, L17, L20..23 in Q3_G64): 92.3% hot at 32K (9.498 GiB) with current BF16 GPU embed, or 100% all-3,072-resident at 32K (9.273 GiB, 232 MiB free) with CPU-indexed embed.",
		expertMode: "balanced-9.3gib",
		denseAttnFormat: "q3a",
		lmHeadFormat: "q4",
		kvFormat: "kv35_hadamard",
		gpuCeilingBytes: SUB_95_GIB_CEILING_BYTES,
		usesOpfsStreaming: false,
		defaultContextTokens: 32768,
		qualityNotes:
			"Balanced-9.3GiB experts: 4/6 coding + 4/4 tools (codex-1 227d316); preserves Q3 on outer/global/MXFP8 layers + Q4 LM head.",
	},
	"16gb-all-resident-q3s": {
		id: "16gb-all-resident-q3s",
		title: "16 GB Max-Headroom Coding/Tools (All-Q25 + Q3S Dense/LM + KV35_H128)",
		summary:
			"Maximum VRAM headroom: 100% all-3,072-resident through 16K (9.466 GiB) and 99.0% hot at 32K (9.499 GiB) with current BF16 GPU embed, or 8.713 GiB (806 MiB free) at 32K with CPU-indexed embed.",
		expertMode: "all-q25",
		denseAttnFormat: "q3s",
		lmHeadFormat: "q3s",
		kvFormat: "kv35_hadamard",
		gpuCeilingBytes: SUB_95_GIB_CEILING_BYTES,
		usesOpfsStreaming: false,
		defaultContextTokens: 32768,
		qualityNotes:
			"Q3S dense: 5/6 coding (219/263 inputs) + 4/4 exact tools (codex-1 art_5e81c51e73/#1696), 50.9 tok/s LPM (quill #1673); higher prose teacher-forced KL (0.828 vs Q4, quill #1639).",
	},
	"16gb-strict-8.5gib-opfs": {
		id: "16gb-strict-8.5gib-opfs",
		title: "16 GB Strict 8.5 GiB OPFS Streaming (Balanced + Q3S + KV35_H128 + Pre-Warmed OPFS)",
		summary:
			"Fits strict <= 8.50 GiB Metal/Chrome working set (8.498 GiB @ 32K): 81.3% hot with BF16 GPU embed (or 91.7% hot with CPU-indexed embed) using 2b.8 LOO pre-warmed OPFS SyncAccessHandle streaming.",
		expertMode: "balanced-9.3gib",
		denseAttnFormat: "q3s",
		lmHeadFormat: "q3s",
		kvFormat: "kv35_hadamard",
		gpuCeilingBytes: STAGE2_DEFAULT_GPU_CEILING_BYTES,
		usesOpfsStreaming: true,
		defaultContextTokens: 32768,
		qualityNotes:
			"Bit-exact (0.00e+0) streaming vs resident parity on real fcd43a4 L0+L12+L20 (2b.8 c9b2778); 12.17x LOO miss cut across 8 real routing traces.",
	},
};

// ------------------------------------------------------------------ 2. Exact Published Memory Planner

function denseMatrixBytes(fmt: ProfileDenseFormat, rows: number, cols: number): number {
	if (fmt === "q4") return denseQuantBufferSizes("q4", rows, cols).totalBytes;
	return q3DenseBufferSizes(fmt, rows, cols).totalBytes;
}

/** Packed payload for the modeled 24-layer attention matrices (`wq`, `gate_attn`, `wk`, `wv`, `wo`, `wr`). */
export function computePublishedDenseAttnBytes(fmt: ProfileDenseFormat): number {
	const perLayer =
		denseMatrixBytes(fmt, PUBLISHED_Q_DIM, INKLING_H) + // wq_du [3072, 2304]
		denseMatrixBytes(fmt, PUBLISHED_Q_DIM, INKLING_H) + // gate_attn [3072, 2304]
		denseMatrixBytes(fmt, PUBLISHED_KV_DIM, INKLING_H) + // wk_dv [1024, 2304]
		denseMatrixBytes(fmt, PUBLISHED_KV_DIM, INKLING_H) + // wv_dv [1024, 2304]
		denseMatrixBytes(fmt, INKLING_H, PUBLISHED_Q_DIM) + // wo_ud [2304, 3072]
		denseMatrixBytes(fmt, PUBLISHED_R_DIM, INKLING_H); // wr_du [384, 2304]
	return perLayer * INKLING_PHYSICAL_LAYERS;
}

/** Exact unpadded 200,058-row LM head (`model.llm.unembed.weight`) bytes matching `InklingRealEngine`. */
export function computePublishedLmHeadBytes(fmt: ProfileDenseFormat): number {
	return denseMatrixBytes(fmt, PUBLISHED_V_UNPADDED, INKLING_H);
}

/** Exact 48-visit KV cache bytes for Inkling 2 Mini (8 global visits @ contextTokens + 40 sliding @ 1024). */
export function computePublishedKvBytes(kvFormat: ProfileKvFormat, contextTokens: number): {
	bytes: number;
	f16Bytes: number;
	savedVsF16Bytes: number;
} {
	if (!Number.isInteger(contextTokens) || contextTokens < 256 || contextTokens > 131_072) {
		throw new RangeError(`contextTokens (${contextTokens}) must be an integer in [256, 131072]`);
	}
	const stats = inklingKv35MemoryStats({
		globalVisits: PUBLISHED_GLOBAL_VISITS,
		maxGlobalPositions: contextTokens,
		slidingVisits: PUBLISHED_SLIDING_VISITS,
		slidingWindowSize: PUBLISHED_SLIDING_WINDOW,
		kvHeads: PUBLISHED_KV_HEADS,
	});
	const bytes = kvFormat === "kv35_hadamard" ? stats.kv35Bytes : stats.f16Bytes;
	return {
		bytes,
		f16Bytes: stats.f16Bytes,
		savedVsF16Bytes: stats.f16Bytes - bytes,
	};
}

/**
 * Compute a modeled resident allocation and compare it with a caller-provided ceiling.
 * Throws if `strictAssert` is true and the profile exceeds `gpuCeilingBytes`.
 */
export function planInkling16GbProfile(
	profileId: Inkling16GbProfileId,
	opts: {
		contextTokens?: number;
		gpuCeilingBytes?: number;
		embedPolicy?: ProfileEmbedPolicy;
		strictAssert?: boolean;
	} = {},
): Inkling16GbProfilePlan {
	if (typeof profileId !== "string" || !Object.hasOwn(INKLING_16GB_PROFILES, profileId)) {
		throw new RangeError(`Unknown 16 GB profile: ${String(profileId)}`);
	}
	const spec = INKLING_16GB_PROFILES[profileId];
	const contextTokens = opts.contextTokens ?? spec.defaultContextTokens;
	const gpuCeilingBytes = opts.gpuCeilingBytes ?? spec.gpuCeilingBytes;
	const embedPolicy: ProfileEmbedPolicy = opts.embedPolicy ?? "bf16_gpu_current";
	if (embedPolicy !== "bf16_gpu_current" && embedPolicy !== "cpu_indexed_zero_vram") {
		throw new RangeError(`Unknown embedding policy: ${embedPolicy}`);
	}
	if (!Number.isFinite(gpuCeilingBytes) || gpuCeilingBytes < 4 * 1024 ** 3) {
		throw new RangeError(`gpuCeilingBytes (${gpuCeilingBytes}) must be >= 4 GiB`);
	}

	const layerFormats: Stage2ExpertFormat[] =
		spec.expertMode === "all-q25"
			? Array.from({ length: INKLING_PHYSICAL_LAYERS }, () => "q25")
			: balanced93GibLayerFormats();

	const denseAttnBytes = computePublishedDenseAttnBytes(spec.denseAttnFormat);
	const lmHeadBytesUnpadded = computePublishedLmHeadBytes(spec.lmHeadFormat);
	const q4DenseRefBytes = computePublishedDenseAttnBytes("q4") + computePublishedLmHeadBytes("q4");
	const denseSavedVsQ4Bytes = q4DenseRefBytes - (denseAttnBytes + lmHeadBytesUnpadded);
	const kvInfo = computePublishedKvBytes(spec.kvFormat, contextTokens);
	const embedVramBytes = embedPolicy === "bf16_gpu_current" ? PUBLISHED_EMBED_BF16_BYTES : 0;
	const controlVramBytes = PUBLISHED_CONTROL_BYTES;
	const nonExpertBytes =
		denseAttnBytes + lmHeadBytesUnpadded + embedVramBytes + controlVramBytes + kvInfo.bytes + PUBLISHED_RUNTIME_SCRATCH_BYTES;

	const q25ExpBytes = computeQ25ExpertSlabLayout(INKLING_H, INKLING_I).totalBytes;
	const q3ExpBytes = computeQ3ExpertSlabLayout(INKLING_H, INKLING_I).totalBytes;
	const q25Layers = layerFormats.filter((f) => f === "q25").length;
	const q3Layers = layerFormats.filter((f) => f === "q3").length;
	const q25TotalExperts = q25Layers * INKLING_EXPERTS;
	const q3TotalExperts = q3Layers * INKLING_EXPERTS;
	const fullExpertBytes = q25TotalExperts * q25ExpBytes + q3TotalExperts * q3ExpBytes;

	const availForExperts = Math.max(0, gpuCeilingBytes - nonExpertBytes);
	let q25HotSlots = q25TotalExperts;
	let q3HotSlots = q3TotalExperts;

	if (fullExpertBytes > availForExperts) {
		// Allocate hot slots proportionally across Q3 and Q25 pools strictly within availForExperts
		const ratio = availForExperts / fullExpertBytes;
		const maxQ3ByBudget = Math.min(q3TotalExperts, Math.floor(availForExperts / q3ExpBytes));
		q3HotSlots = Math.min(maxQ3ByBudget, Math.max(q3Layers * INKLING_TOPK, Math.floor(q3TotalExperts * ratio)));
		const remBytes = Math.max(0, availForExperts - q3HotSlots * q3ExpBytes);
		q25HotSlots = Math.min(q25TotalExperts, Math.floor(remBytes / q25ExpBytes));
		// Fill any spare Q3 slots if Q25 is already saturated
		const spare = availForExperts - (q3HotSlots * q3ExpBytes + q25HotSlots * q25ExpBytes);
		if (q3HotSlots < q3TotalExperts && spare >= q3ExpBytes) {
			const extraQ3 = Math.min(q3TotalExperts - q3HotSlots, Math.floor(spare / q3ExpBytes));
			q3HotSlots += extraQ3;
		}
	}

	const expertVramBytes = q25HotSlots * q25ExpBytes + q3HotSlots * q3ExpBytes;
	const expertOpfsBytes = Math.max(0, fullExpertBytes - expertVramBytes);
	const residentExpertsInVram = q25HotSlots + q3HotSlots;
	const totalPublishedExperts = INKLING_PHYSICAL_LAYERS * INKLING_EXPERTS;
	const coldExpertsInOpfs = totalPublishedExperts - residentExpertsInVram;

	const totalPeakVramBytes = nonExpertBytes + expertVramBytes;
	const headroomBytes = gpuCeilingBytes - totalPeakVramBytes;
	const fitsStrictCeiling = totalPeakVramBytes <= gpuCeilingBytes;
	const fitsUnder95GiB = totalPeakVramBytes <= SUB_95_GIB_CEILING_BYTES;

	if (opts.strictAssert && !fitsStrictCeiling) {
		throw new RangeError(
			`Profile ${profileId} requires ${(totalPeakVramBytes / 1024 ** 3).toFixed(3)} GiB, exceeding ceiling ${(gpuCeilingBytes / 1024 ** 3).toFixed(3)} GiB`,
		);
	}

	return {
		spec,
		layerFormats,
		requiresOpfsStreaming: coldExpertsInOpfs > 0,
		memory: {
			profileId,
			contextTokens,
			embedPolicy,
			gpuCeilingBytes,
			gpuCeilingGiB: Number((gpuCeilingBytes / 1024 ** 3).toFixed(3)),
			totalPublishedExperts,
			q25HotSlots,
			q3HotSlots,
			residentExpertsInVram,
			coldExpertsInOpfs,
			hotCoverageRatio: Number((residentExpertsInVram / totalPublishedExperts).toFixed(4)),
			expertVramBytes,
			expertOpfsBytes,
			denseAttnBytes,
			lmHeadBytesUnpadded,
			embedVramBytes,
			controlVramBytes,
			kvCacheBytes: kvInfo.bytes,
			runtimeScratchBytes: PUBLISHED_RUNTIME_SCRATCH_BYTES,
			totalPeakVramBytes,
			totalPeakVramGiB: Number((totalPeakVramBytes / 1024 ** 3).toFixed(3)),
			headroomBytes,
			headroomMiB: Number((headroomBytes / (1024 * 1024)).toFixed(1)),
			fitsStrictCeiling,
			fitsUnder95GiB,
			all3072ExpertsResident: coldExpertsInOpfs === 0,
			denseSavedVsQ4Bytes,
			kvSavedVsF16Bytes: kvInfo.savedVsF16Bytes,
		},
	};
}

/**
 * Automatic 16 GB profile selector given browser GPU ceiling, context length, and optimization priority.
 */
export function selectInkling16GbProfile(opts: {
	gpuCeilingBytes?: number;
	contextTokens?: number;
	priority?: "quality" | "headroom" | "strict-8.5gib";
} = {}): Inkling16GbProfilePlan {
	const ceiling = opts.gpuCeilingBytes ?? SUB_95_GIB_CEILING_BYTES;
	const contextTokens = opts.contextTokens ?? 32768;
	const priority = opts.priority ?? "quality";

	if (priority === "strict-8.5gib" || ceiling <= STAGE2_DEFAULT_GPU_CEILING_BYTES + 64 * 1024 * 1024) {
		return planInkling16GbProfile("16gb-strict-8.5gib-opfs", {
			contextTokens,
			gpuCeilingBytes: Math.min(ceiling, STAGE2_DEFAULT_GPU_CEILING_BYTES),
			strictAssert: true,
		});
	}
	if (priority === "headroom") {
		return planInkling16GbProfile("16gb-all-resident-q3s", {
			contextTokens,
			gpuCeilingBytes: ceiling,
			strictAssert: true,
		});
	}
	// Quality-first: select hybrid if all experts fit the modeled budget; otherwise select the OPFS profile.
	const hybrid = planInkling16GbProfile("16gb-all-resident-hybrid", { contextTokens, gpuCeilingBytes: ceiling });
	if (hybrid.memory.all3072ExpertsResident && hybrid.memory.fitsStrictCeiling) return hybrid;
	return planInkling16GbProfile("16gb-strict-8.5gib-opfs", { contextTokens, gpuCeilingBytes: ceiling, strictAssert: true });
}

// ------------------------------------------------------------------ 3. Unified Single-Device Pipeline Bundle

export interface Inkling16GbGpuBundle {
	readonly device: GPUDevice;
	readonly plan: Inkling16GbProfilePlan;
	readonly denseQ3: InklingDenseQ3Pipelines;
	readonly denseQ4: InklingDenseQuantPipelines;
	readonly kv35: InklingKvCacheAdapter;
	readonly moe: SlabStreamingMoePipelines;
	readonly q25SlabLayout: ReturnType<typeof computeQ25ExpertSlabLayout>;
	readonly q3SlabLayout: ReturnType<typeof computeQ3ExpertSlabLayout>;
	readonly kvBytesPerHeadSlot: number;
}

/**
 * Create component pipelines on one device; does not allocate a model or initialize OPFS.
 * Supports hybrid dense (`Q3A` attention + `Q4` LM head) as well as uniform `Q3S`/`Q3A`/`Q4`.
 */
export function createInkling16GbGpuBundle(
	device: GPUDevice,
	plan: Inkling16GbProfilePlan,
	opts: { group?: number; forceWorkgroupFallback?: boolean } = {},
): Inkling16GbGpuBundle {
	const group = opts.group ?? 3; // Inkling 2 Mini GQA ratio: 24 Q heads / 8 KV heads = 3
	return {
		device,
		plan,
		denseQ3: createInklingDenseQ3Pipelines(device, { forceWorkgroup: opts.forceWorkgroupFallback }),
		denseQ4: createInklingDenseQuantPipelines(device, { forceWorkgroup: opts.forceWorkgroupFallback }),
		kv35: createInklingHadamardKv35Adapter(device, {
			group,
			useSubgroups: opts.forceWorkgroupFallback ? false : undefined,
		}),
		moe: createSlabStreamingMoePipelines(device, { forceWorkgroupFallback: opts.forceWorkgroupFallback }),
		q25SlabLayout: computeQ25ExpertSlabLayout(INKLING_H, INKLING_I),
		q3SlabLayout: computeQ3ExpertSlabLayout(INKLING_H, INKLING_I),
		kvBytesPerHeadSlot: KV35_BYTES_PER_HEAD_SLOT,
	};
}

// ------------------------------------------------------------------ 4. Component-Measured Throughput Compositor

/**
 * Compose full-token `K=1` latency & speculative `K=4` projection from measured Chrome 158
 * single-submit component timings (all components explicitly separated and audited).
 */
export function compose16GbThroughputModel(opts: {
	profileId: Inkling16GbProfileId;
	regime: "cool" | "warmed_component_model";
	denseAttn48vMs: number;
	kv35Attn48vMs: number;
	moe48vMs: number;
	lmHead200kMs: number;
	controlAndNormOverheadMs?: number;
	steadyOpfsStallMs: number;
	specK4AssumedAcceptPerStep?: number;
	specK4VerifyOverheadFactor?: number;
}): Inkling16GbThroughputModel {
	const controlAndNormOverheadMs = opts.controlAndNormOverheadMs ?? 3.6; // norms, sconv, routers, AttnRes, message gates
	const specK4AssumedAcceptPerStep = opts.specK4AssumedAcceptPerStep ?? 2.35;
	const specK4VerifyOverheadFactor = opts.specK4VerifyOverheadFactor ?? 1.45;
	for (const [name, val] of [
		["denseAttn48vMs", opts.denseAttn48vMs],
		["kv35Attn48vMs", opts.kv35Attn48vMs],
		["moe48vMs", opts.moe48vMs],
		["lmHead200kMs", opts.lmHead200kMs],
		["controlAndNormOverheadMs", controlAndNormOverheadMs],
		["steadyOpfsStallMs", opts.steadyOpfsStallMs],
		["specK4AssumedAcceptPerStep", specK4AssumedAcceptPerStep],
	] as const) {
		if (typeof val !== "number" || !Number.isFinite(val) || val < 0) {
			throw new RangeError(`${name} must be a finite non-negative number (got ${String(val)})`);
		}
	}
	if (typeof specK4VerifyOverheadFactor !== "number" || !Number.isFinite(specK4VerifyOverheadFactor) || specK4VerifyOverheadFactor <= 0) {
		throw new RangeError(`specK4VerifyOverheadFactor must be a finite positive number (got ${String(specK4VerifyOverheadFactor)})`);
	}
	const totalK1MsPerToken =
		opts.denseAttn48vMs +
		opts.kv35Attn48vMs +
		opts.moe48vMs +
		opts.lmHead200kMs +
		controlAndNormOverheadMs +
		opts.steadyOpfsStallMs;
	const k1TokPerSec = totalK1MsPerToken > 0 ? 1000 / totalK1MsPerToken : 0;

	// Scenario inputs: 2.35 emitted tokens/step, with step latency 1.45x K=1. Neither is measured here.
	const specK4ProjectedTokPerSec = k1TokPerSec * (specK4AssumedAcceptPerStep / specK4VerifyOverheadFactor);

	return {
		profileId: opts.profileId,
		regime: opts.regime,
		denseAttn48vMs: Number(opts.denseAttn48vMs.toFixed(3)),
		kv35Attn48vMs: Number(opts.kv35Attn48vMs.toFixed(3)),
		moe48vMs: Number(opts.moe48vMs.toFixed(3)),
		lmHead200kMs: Number(opts.lmHead200kMs.toFixed(3)),
		controlAndNormOverheadMs: Number(controlAndNormOverheadMs.toFixed(3)),
		steadyOpfsStallMs: Number(opts.steadyOpfsStallMs.toFixed(3)),
		totalK1MsPerToken: Number(totalK1MsPerToken.toFixed(3)),
		k1TokPerSec: Number(k1TokPerSec.toFixed(1)),
		specK4ProjectedTokPerSec: Number(specK4ProjectedTokPerSec.toFixed(1)),
		specK4AssumedAcceptPerStep,
		specK4VerifyOverheadFactor,
	};
}

/** Convenience: build all 4 verified 16 GB profile plans across a given context length. */
export function planAllInkling16GbProfiles(contextTokens = 32768): Inkling16GbProfilePlan[] {
	return (Object.keys(INKLING_16GB_PROFILES) as Inkling16GbProfileId[]).map((id) =>
		planInkling16GbProfile(id, { contextTokens, strictAssert: true }),
	);
}

export { INKLING_EXPERTS, INKLING_H, INKLING_I, INKLING_PHYSICAL_LAYERS, INKLING_TOPK };
