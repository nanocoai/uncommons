// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/loader/inkling-stage2-prewarm-e2e.ts
//
// Track B (2b.5, purely additive in inference/loader/ — zero edits to inkling-real-engine.ts,
// inkling-spec-engine.ts, or landed quant/cache/kv modules):
//
// Unifies the landed `ExpertPrewarmManifest` (2b.4, 83f70f7) with `Stage2PerLayerSlabRuntime`
// (2b.3, c207294) and `3.5-bit` Hadamard KV into an end-to-end 16 GB pre-warmed streaming
// planner, post-prefill decode ranker (#1384/#1390), latency telemetry summarizer, and
// measured-OPFS + measured-Metal-3 throughput/tail-stall model.

import {
	buildExpertPrewarmManifest,
	prewarmOrder,
	type ExpertPrewarmManifest,
	type RouteTraceCase,
} from "./inkling-expert-prewarm-manifest.ts";
import { balanced93GibLayerFormats, type Stage2ExpertFormat } from "./inkling-stage2-envelope.ts";
import {
	planDemandSizedLayerSlots,
	planPerLayerStage2Slabs,
	type PerLayerSlabBudgetPlan,
	type PerLayerSlabPlanOptions,
} from "./inkling-stage2-perlayer-slab.ts";

export interface PostPrefillRouteTraceCase extends RouteTraceCase {
	/** First generated (decode-phase) position index; positions < this are treated as prefill. */
	firstGeneratedPosition: number;
}

export interface LatencySummary {
	readonly count: number;
	readonly meanMs: number;
	readonly p50Ms: number;
	readonly p95Ms: number;
	readonly p99Ms: number;
	readonly maxMs: number;
}

export interface Stage2PrewarmPlan {
	readonly budget: PerLayerSlabBudgetPlan;
	readonly layerFormats: readonly Stage2ExpertFormat[];
	readonly sizingMode: "uniform" | "demand_sized";
	readonly slotsPerLayer: readonly number[];
	readonly manifest: ExpertPrewarmManifest;
	readonly prewarmExpertIdsByLayer: readonly (readonly number[])[];
	readonly totalPrewarmedExperts: number;
	readonly totalPrewarmBytes: number;
}

export interface Stage2EndToEndProjectionInput {
	readonly label: string;
	readonly ceilingGiB: number;
	readonly contextTokens: number;
	readonly mode: "cold_reset" | "uniform_prewarm" | "demand_prewarm";
	readonly steadyMissesPerToken: number;
	readonly wholeRunMissesPerToken: number;
	readonly p95ColdMiBPerToken: number;
	readonly p99ColdMiBPerToken: number;
	/** Measured Metal-3 wgY=8 balanced-9.3gib expert compute across 48 visits (e.g. 4.82 ms). */
	readonly expertComputeMsPerToken: number;
	/** Measured non-expert compute ms/tok (dense Q4 + SDPA + LM head + glue). */
	readonly nonExpertComputeMsPerToken: number;
	/** Measured real Chrome OPFS FileSystemSyncAccessHandle read latency for 1 Q25 expert (2.61 MiB). */
	readonly opfsQ25ReadMs: number;
	/** Measured real Chrome OPFS FileSystemSyncAccessHandle read latency for 1 Q3 expert (3.08 MiB). */
	readonly opfsQ3ReadMs: number;
	/** Fraction of cold misses falling on Q25 layers (default 0.75 for 36/48 visits). */
	readonly q25MissFraction?: number;
	/** Optional total experts preloaded at model load time to estimate load-time pre-warm cost. */
	readonly prewarmExpertCount?: number;
}

export interface Stage2EndToEndProjection {
	readonly label: string;
	readonly ceilingGiB: number;
	readonly contextTokens: number;
	readonly mode: "cold_reset" | "uniform_prewarm" | "demand_prewarm";
	readonly expertComputeMs: number;
	readonly nonExpertComputeMs: number;
	readonly blendedOpfsMsPerMiss: number;
	readonly steadyOpfsStallMs: number;
	readonly wholeRunOpfsStallMs: number;
	readonly p95BurstStallMs: number;
	readonly p99BurstStallMs: number;
	readonly steadyTotalMsPerToken: number;
	readonly steadyTokPerSec: number;
	readonly wholeRunTotalMsPerToken: number;
	readonly wholeRunTokPerSec: number;
	readonly estimatedPrewarmLoadMs: number;
}

/** Compute exact mean / p50 / p95 / p99 / max over a list of finite millisecond samples. */
export function summarizeLatencies(samples: readonly number[]): LatencySummary {
	if (samples.length === 0) {
		return { count: 0, meanMs: 0, p50Ms: 0, p95Ms: 0, p99Ms: 0, maxMs: 0 };
	}
	const sorted: number[] = [];
	let sum = 0;
	for (const v of samples) {
		if (!Number.isFinite(v) || v < 0) {
			throw new RangeError(`Latency sample (${v}) must be finite and >= 0`);
		}
		sorted.push(v);
		sum += v;
	}
	sorted.sort((a, b) => a - b);
	const pick = (q: number): number => {
		const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil(q * sorted.length) - 1));
		return sorted[idx]!;
	};
	return {
		count: sorted.length,
		meanMs: sum / sorted.length,
		p50Ms: pick(0.5),
		p95Ms: pick(0.95),
		p99Ms: pick(0.99),
		maxMs: sorted[sorted.length - 1]!,
	};
}

/**
 * Build a decode-focused `ExpertPrewarmManifest` ranking only post-prefill generated positions
 * (`pos >= firstGeneratedPosition`, #1384/#1390), reducing early-decode OPFS burst tails without
 * wasting preload slots on prefill-only experts.
 */
export function buildPostPrefillPrewarmManifest(
	cases: readonly PostPrefillRouteTraceCase[],
	opts: { experts?: number; layers?: number } = {},
): ExpertPrewarmManifest {
	const sliced: RouteTraceCase[] = cases.map((c, idx) => {
		const visits = c.visitToLayer.length;
		if (!Number.isInteger(c.firstGeneratedPosition) || c.firstGeneratedPosition < 0 || c.firstGeneratedPosition > c.positions) {
			throw new RangeError(`case ${idx}: firstGeneratedPosition (${c.firstGeneratedPosition}) out of [0, ${c.positions}]`);
		}
		const stride = visits * c.topK;
		const expectedLength = c.positions * stride;
		if (!Number.isSafeInteger(expectedLength) || c.expertIds.length !== expectedLength) {
			throw new RangeError(`case ${idx}: expertIds length ${c.expertIds.length} != positions*visits*topK`);
		}
		const startOffset = c.firstGeneratedPosition * stride;
		return {
			expertIds: c.expertIds.subarray(startOffset),
			positions: c.positions - c.firstGeneratedPosition,
			visitToLayer: c.visitToLayer,
			topK: c.topK,
		};
	});
	return buildExpertPrewarmManifest(sliced, opts);
}

/**
 * Combine `planPerLayerStage2Slabs`, `buildExpertPrewarmManifest` (83f70f7), and optional
 * `planDemandSizedLayerSlots` (#1372) into one fail-closed `<= 9.5 GiB` load-time pre-warm plan.
 */
export function buildPrewarmedPerLayerPlan(opts: {
	traces: readonly RouteTraceCase[];
	planOptions?: PerLayerSlabPlanOptions;
	layerFormats?: readonly Stage2ExpertFormat[];
	sizingMode?: "uniform" | "demand_sized";
}): Stage2PrewarmPlan {
	const layerFormats = opts.layerFormats ?? balanced93GibLayerFormats();
	const q25LayerCount = layerFormats.filter((f) => f === "q25").length;
	const q3LayerCount = layerFormats.filter((f) => f === "q3").length;
	const experts = opts.planOptions?.expertsPerLayer ?? 128;
	const topK = opts.planOptions?.topK ?? 8;

	const budget = planPerLayerStage2Slabs({
		...opts.planOptions,
		q25LayerCount,
		q3LayerCount,
		expertsPerLayer: experts,
		topK,
	});
	const manifest = buildExpertPrewarmManifest(opts.traces, {
		experts,
		layers: layerFormats.length,
	});

	const sizingMode = opts.sizingMode ?? "demand_sized";
	let slotsPerLayer: number[];
	if (sizingMode === "demand_sized") {
		const freqArrays: Float64Array[] = [];
		for (let l = 0; l < layerFormats.length; l++) {
			const freq = new Float64Array(experts);
			const ranked = manifest.ranked[l]!;
			const counts = manifest.counts[l]!;
			for (let i = 0; i < ranked.length; i++) {
				freq[ranked[i]!] = counts[i]!;
			}
			freqArrays.push(freq);
		}
		slotsPerLayer = planDemandSizedLayerSlots(
			layerFormats,
			budget.q25TotalSlots,
			budget.q3TotalSlots,
			freqArrays,
			Math.min(topK, experts),
			experts,
		);
	} else {
		slotsPerLayer = layerFormats.map((f) => (f === "q25" ? budget.q25SlotsPerLayer : budget.q3SlotsPerLayer));
	}

	const prewarmExpertIdsByLayer: number[][] = [];
	let totalPrewarmedExperts = 0;
	let totalPrewarmBytes = 0;
	for (let l = 0; l < layerFormats.length; l++) {
		const order = prewarmOrder(manifest, l, slotsPerLayer[l]!);
		prewarmExpertIdsByLayer.push(order);
		totalPrewarmedExperts += order.length;
		totalPrewarmBytes += order.length * (layerFormats[l] === "q25" ? budget.q25ExpertBytes : budget.q3ExpertBytes);
	}

	return {
		budget,
		layerFormats,
		sizingMode,
		slotsPerLayer,
		manifest,
		prewarmExpertIdsByLayer,
		totalPrewarmedExperts,
		totalPrewarmBytes,
	};
}

/**
 * Project honest end-to-end 16 GB laptop decode latency & tail bursts by combining live measured
 * Metal-3 wgY=8 compute, live measured Chrome OPFS SyncAccessHandle expert read latency, and
 * real 8-trace routing miss rates.
 */
export function projectStage2EndToEndThroughput(input: Stage2EndToEndProjectionInput): Stage2EndToEndProjection {
	for (const [k, v] of [
		["steadyMissesPerToken", input.steadyMissesPerToken],
		["wholeRunMissesPerToken", input.wholeRunMissesPerToken],
		["p95ColdMiBPerToken", input.p95ColdMiBPerToken],
		["p99ColdMiBPerToken", input.p99ColdMiBPerToken],
		["expertComputeMsPerToken", input.expertComputeMsPerToken],
		["nonExpertComputeMsPerToken", input.nonExpertComputeMsPerToken],
		["opfsQ25ReadMs", input.opfsQ25ReadMs],
		["opfsQ3ReadMs", input.opfsQ3ReadMs],
	] as const) {
		if (!Number.isFinite(v) || v < 0) {
			throw new RangeError(`${k} (${v}) must be finite and >= 0`);
		}
	}
	const q25Frac = input.q25MissFraction ?? 0.75;
	if (!Number.isFinite(q25Frac) || q25Frac < 0 || q25Frac > 1) {
		throw new RangeError(`q25MissFraction (${q25Frac}) must be in [0, 1]`);
	}

	const q25MiB = 2737152 / (1024 * 1024); // 2.610 MiB
	const q3MiB = 3234816 / (1024 * 1024); // 3.085 MiB
	const blendedOpfsMsPerMiss = q25Frac * input.opfsQ25ReadMs + (1 - q25Frac) * input.opfsQ3ReadMs;
	const blendedMiBPerMiss = q25Frac * q25MiB + (1 - q25Frac) * q3MiB;
	const msPerMiB = blendedMiBPerMiss > 0 ? blendedOpfsMsPerMiss / blendedMiBPerMiss : 0;

	const steadyOpfsStallMs = input.steadyMissesPerToken * blendedOpfsMsPerMiss;
	const wholeRunOpfsStallMs = input.wholeRunMissesPerToken * blendedOpfsMsPerMiss;
	const p95BurstStallMs = input.p95ColdMiBPerToken * msPerMiB;
	const p99BurstStallMs = input.p99ColdMiBPerToken * msPerMiB;

	const baseComputeMs = input.expertComputeMsPerToken + input.nonExpertComputeMsPerToken;
	const steadyTotalMsPerToken = baseComputeMs + steadyOpfsStallMs;
	const wholeRunTotalMsPerToken = baseComputeMs + wholeRunOpfsStallMs;
	const prewarmCount = input.prewarmExpertCount ?? 0;

	return {
		label: input.label,
		ceilingGiB: input.ceilingGiB,
		contextTokens: input.contextTokens,
		mode: input.mode,
		expertComputeMs: input.expertComputeMsPerToken,
		nonExpertComputeMs: input.nonExpertComputeMsPerToken,
		blendedOpfsMsPerMiss,
		steadyOpfsStallMs,
		wholeRunOpfsStallMs,
		p95BurstStallMs,
		p99BurstStallMs,
		steadyTotalMsPerToken,
		steadyTokPerSec: steadyTotalMsPerToken > 0 ? 1000 / steadyTotalMsPerToken : 0,
		wholeRunTotalMsPerToken,
		wholeRunTokPerSec: wholeRunTotalMsPerToken > 0 ? 1000 / wholeRunTotalMsPerToken : 0,
		estimatedPrewarmLoadMs: prewarmCount * blendedOpfsMsPerMiss,
	};
}
