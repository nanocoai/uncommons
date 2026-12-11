// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/loader/inkling-stage2-perlayer-slab.ts
//
// Track B (2b.3, purely additive in inference/loader/ — zero edits to inkling-real-engine.ts,
// inkling-spec-engine.ts, or landed quant/cache/kv modules):
//
// Solves the Stage 2 16 GB execution bottleneck (#1306 + #1315):
//   - Gives every physical layer ONE dedicated GPU slab buffer (`<= 292 MiB` Q25 / `<= 346 MiB` Q3
//     at 8.5 GiB; `<= 334 MiB` / `<= 395 MiB` at 9.5 GiB — 100% inside WebGPU storage limits).
//   - Executes ALL `topK = 8` routes in ONE single `wgY = 8` compute dispatch via
//     `inkling-slab-streaming-moe.ts`, recovering the full 2.57x-2.69x Metal-3 occupancy penalty
//     of pooled per-route `wgY = 1 x 8` dispatch (`14.16-15.34 ms -> ~5.0-5.7 ms`).
//   - Uses 256B-aligned multi-visit route ring buffers (`visitsPerSubmit`, default 48 -> 24 KiB)
//     so callers can encode all 48 visits of a token into ONE `GPUCommandEncoder` before a single
//     `queue.submit()` with zero route-weight overwrite (#1326 / #1334).
//   - Accounts EVERY GPU buffer (per-layer slabs, per-layer slot tables, route ring buffers,
//     uniforms, scratch, fixed dense weights, and 3.5-bit Hadamard KV) strictly inside the hard
//     `<= 9.5 GiB` ceiling with fail-closed validation and full partial-allocation rollback.

import {
	createInklingHadamardKv35Adapter,
	inklingKv35MemoryStats,
	type InklingKvCacheAdapter,
	type InklingKvSlotAllocation,
} from "../kv/inkling-hadamard-kv35.ts";
import {
	INKLING_EXPERT_CACHE_HARD_CEILING_BYTES,
	InklingExpertCache,
	type ColdExpertStore,
	type ColdExpertStoreStats,
	type ExpertCacheTelemetry,
	type ExpertEvictionPolicy,
	type ExpertPrefetchPrediction,
	type ExpertReadRequest,
	type ExpertStepLease,
} from "./inkling-expert-cache.ts";
import {
	parseExpertPrewarmManifest,
	prewarmOrder,
	type ExpertPrewarmManifest,
} from "./inkling-expert-prewarm-manifest.ts";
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
	type Q25ExpertSlabLayout,
	type Q3ExpertSlabLayout,
	type Stage2ExpertFormat,
} from "./inkling-stage2-envelope.ts";
import { planInklingMixedQuantization, type MixedDensePrecision } from "../quant/inkling-mixed-moe-quant.ts";
import {
	createSlabStreamingMoePipelines,
	slabMoeDispatch,
	toSlabLayoutSlice,
	type SlabLayoutSlice,
	type SlabStreamingMoePipelineOptions,
	type SlabStreamingMoePipelines,
} from "../quant/inkling-slab-streaming-moe.ts";
import { streamingReduceUniform } from "../webgpu/inkling-streaming-moe.ts";

const ALIGN_256 = 256;
const align256 = (n: number): number => Math.max(ALIGN_256, Math.ceil(n / ALIGN_256) * ALIGN_256);

function toOwnedArrayBuffer(view: ArrayBufferView): ArrayBuffer {
	const out = new ArrayBuffer(view.byteLength);
	new Uint8Array(out).set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
	return out;
}

function assertSafeNonNegInt(name: string, val: number, max = Number.MAX_SAFE_INTEGER): void {
	if (!Number.isSafeInteger(val) || val < 0 || val > max) {
		throw new RangeError(`${name} (${val}) must be a safe integer in [0, ${max}]`);
	}
}

function assertSafePosInt(name: string, val: number, max = Number.MAX_SAFE_INTEGER): void {
	if (!Number.isSafeInteger(val) || val < 1 || val > max) {
		throw new RangeError(`${name} (${val}) must be a safe integer in [1, ${max}]`);
	}
}

// ------------------------------------------------------------------ 1. Zero-Copy Offset-Sliced Cold Store

/**
 * Lightweight zero-copy offset view over a shared `ColdExpertStore` (e.g. one shared OPFS
 * `FileSystemSyncAccessHandle` Worker per precision tier) so each per-layer `InklingExpertCache`
 * reads its own physical layer slice without spawning 24 separate Dedicated Workers.
 * Calling `destroy()` on a slice is a no-op; the caller owns the underlying backing store.
 */
export function createSliceColdExpertStore(
	backing: ColdExpertStore,
	baseOffsetBytes: number,
	sliceTotalBytes: number,
	expertCount: number,
): ColdExpertStore {
	assertSafeNonNegInt("baseOffsetBytes", baseOffsetBytes);
	assertSafePosInt("sliceTotalBytes", sliceTotalBytes);
	assertSafePosInt("expertCount", expertCount);
	if (baseOffsetBytes + sliceTotalBytes > backing.totalBytes) {
		throw new RangeError(
			`Cold store slice [${baseOffsetBytes}, ${baseOffsetBytes + sliceTotalBytes}) exceeds backing totalBytes (${backing.totalBytes})`,
		);
	}
	const validateRange = (offset: number, byteLength: number): number => {
		if (
			!Number.isSafeInteger(offset) ||
			!Number.isSafeInteger(byteLength) ||
			offset < 0 ||
			byteLength < 1 ||
			offset + byteLength > sliceTotalBytes
		) {
			throw new RangeError(`Sliced cold store access out of bounds: ${offset}+${byteLength} > ${sliceTotalBytes}`);
		}
		return baseOffsetBytes + offset;
	};
	return {
		kind: backing.kind,
		totalBytes: sliceTotalBytes,
		expertCount,
		writeExpert(offset: number, bytes: Uint8Array): Promise<void> {
			const absOffset = validateRange(offset, bytes.byteLength);
			return backing.writeExpert(absOffset, bytes);
		},
		readExpert(offset: number, byteLength: number): Promise<Uint8Array> {
			const absOffset = validateRange(offset, byteLength);
			return backing.readExpert(absOffset, byteLength);
		},
		readExpertsBatch(reqs: ReadonlyArray<ExpertReadRequest>): Promise<Map<string, Uint8Array>> {
			const shifted = reqs.map((r) => ({
				key: r.key,
				offset: validateRange(r.offset, r.byteLength),
				byteLength: r.byteLength,
			}));
			return backing.readExpertsBatch(shifted);
		},
		flush(): Promise<void> {
			return backing.flush();
		},
		stats(): ColdExpertStoreStats {
			return backing.stats();
		},
		async destroy(): Promise<void> {
			// Slice does not own the shared backing OPFS worker.
		},
	};
}

// ------------------------------------------------------------------ 2. Per-Layer Single-Slab Budget Planner

export interface PerLayerSlabPlanOptions {
	maxTotalGpuBytes?: number;
	denseFormat?: MixedDensePrecision;
	contextTokens?: number;
	hiddenSize?: number;
	intermediateSize?: number;
	expertsPerLayer?: number;
	topK?: number;
	q25LayerCount?: number;
	q3LayerCount?: number;
	visitsPerSubmit?: number;
	/** Relative extra-slot weighting for Q3 vs Q25 layers after minimum topK reservation (default 1.0 = uniform). */
	q3PriorityWeight?: number;
	/** Optional explicit scratch + runtime overhead bytes (default includes exact route ring + scratch + 64 MiB engine headroom). */
	scratchAndMiscBytes?: number;
}

export interface PerLayerSlabBudgetPlan {
	readonly maxTotalGpuBytes: number;
	readonly hardCeilingBytes: number;
	readonly denseFormat: MixedDensePrecision;
	readonly contextTokens: number;
	readonly fixedDenseBytes: number;
	readonly kv35Bytes: number;
	readonly scratchAndMiscBytes: number;
	readonly slotTablesBytes: number;
	readonly fixedTotalBytes: number;
	readonly availableForSlabsBytes: number;
	readonly q25LayerCount: number;
	readonly q3LayerCount: number;
	readonly q25ExpertBytes: number;
	readonly q3ExpertBytes: number;
	readonly q25SlotsPerLayer: number;
	readonly q3SlotsPerLayer: number;
	readonly q25SlabBytesPerLayer: number;
	readonly q3SlabBytesPerLayer: number;
	readonly q25TotalSlots: number;
	readonly q3TotalSlots: number;
	readonly totalPoolBytes: number;
	readonly totalAccountedGpuBytes: number;
	readonly overallHotCoverage: number;
	readonly q25HotCoverage: number;
	readonly q3HotCoverage: number;
	readonly withinHardCeiling: boolean;
	readonly fitsAllExpertsResident: boolean;
}

/**
 * Plan exact per-layer single-slab expert quotas under a strict `<= 9.5 GiB` ceiling.
 * Reserves `min(topK, expertsPerLayer)` slots on EVERY physical layer BEFORE allocating extra
 * slots between Q3 and Q25 tiers so even extreme `q3PriorityWeight` values can never overrun
 * `maxTotalGpuBytes`.
 */
export function planPerLayerStage2Slabs(opts: PerLayerSlabPlanOptions = {}): PerLayerSlabBudgetPlan {
	const maxTotalGpuBytes = opts.maxTotalGpuBytes ?? STAGE2_DEFAULT_GPU_CEILING_BYTES;
	assertSafePosInt("maxTotalGpuBytes", maxTotalGpuBytes, INKLING_EXPERT_CACHE_HARD_CEILING_BYTES);

	const denseFormat = opts.denseFormat ?? "q4";
	const contextTokens = opts.contextTokens ?? 32768;
	assertSafePosInt("contextTokens", contextTokens, 262144);

	const hiddenSize = opts.hiddenSize ?? INKLING_H;
	const intermediateSize = opts.intermediateSize ?? INKLING_I;
	const expertsPerLayer = opts.expertsPerLayer ?? INKLING_EXPERTS;
	const topK = opts.topK ?? INKLING_TOPK;
	const q25LayerCount = opts.q25LayerCount ?? 16;
	const q3LayerCount = opts.q3LayerCount ?? 8;
	const visitsPerSubmit = opts.visitsPerSubmit ?? 48;
	const q3PriorityWeight = opts.q3PriorityWeight ?? 1.0;

	assertSafePosInt("expertsPerLayer", expertsPerLayer, 4096);
	assertSafePosInt("topK", topK, Math.min(expertsPerLayer, 255));
	assertSafeNonNegInt("q25LayerCount", q25LayerCount, 256);
	assertSafeNonNegInt("q3LayerCount", q3LayerCount, 256);
	if (q25LayerCount + q3LayerCount < 1) {
		throw new RangeError("At least one physical layer (q25LayerCount + q3LayerCount >= 1) is required");
	}
	assertSafePosInt("visitsPerSubmit", visitsPerSubmit, 256);
	if (!Number.isFinite(q3PriorityWeight) || q3PriorityWeight < 0 || q3PriorityWeight > 1000) {
		throw new RangeError(`q3PriorityWeight (${q3PriorityWeight}) must be finite in [0, 1000]`);
	}

	const q25Layout = computeQ25ExpertSlabLayout(hiddenSize, intermediateSize);
	const q3Layout = computeQ3ExpertSlabLayout(hiddenSize, intermediateSize);

	// Only use the resident plan to price non-expert weights; slabs are budgeted below.
	const mixed = planInklingMixedQuantization("balanced-9.3gib", {
		enforceBudget: false,
		embedPrecision: denseFormat,
		unembedPrecision: denseFormat,
		attentionPrecision: denseFormat,
	});
	const fixedDenseBytes = mixed.nonExpertBytes.total;
	const kvStats = inklingKv35MemoryStats({
		maxGlobalPositions: contextTokens,
		slidingWindowSize: Math.min(contextTokens, 1024),
	});
	const kv35Bytes = kvStats.kv35Bytes;

	const minRuntimeScratch =
		align256(topK * intermediateSize * 4) +
		align256(topK * hiddenSize * 4) +
		visitsPerSubmit * align256(topK * 4) * 2 +
		5 * ALIGN_256;
	const scratchAndMiscBytes = opts.scratchAndMiscBytes ?? 64 * 1024 * 1024 + minRuntimeScratch;
	assertSafeNonNegInt("scratchAndMiscBytes", scratchAndMiscBytes);
	if (scratchAndMiscBytes < minRuntimeScratch) {
		throw new RangeError(`scratchAndMiscBytes (${scratchAndMiscBytes}) is below runtime scratch (${minRuntimeScratch})`);
	}

	const totalLayers = q25LayerCount + q3LayerCount;
	const slotTablePerLayerBytes = align256(expertsPerLayer * 4);
	const slotTablesBytes = totalLayers * slotTablePerLayerBytes;
	const fixedTotalBytes = fixedDenseBytes + kv35Bytes + scratchAndMiscBytes + slotTablesBytes;
	const availableForSlabsBytes = maxTotalGpuBytes - fixedTotalBytes;

	const minSlotsPerLayer = Math.min(topK, expertsPerLayer);
	const minRequiredSlabsBytes =
		q25LayerCount * minSlotsPerLayer * q25Layout.totalBytes + q3LayerCount * minSlotsPerLayer * q3Layout.totalBytes;

	if (availableForSlabsBytes < minRequiredSlabsBytes) {
		throw new RangeError(
			`Budget (${maxTotalGpuBytes} B) leaves ${availableForSlabsBytes} B for per-layer slabs, below minimum required ${minRequiredSlabsBytes} B (${minSlotsPerLayer} slots/layer across ${totalLayers} layers)`,
		);
	}

	let q25SlotsPerLayer = q25LayerCount > 0 ? minSlotsPerLayer : 0;
	let q3SlotsPerLayer = q3LayerCount > 0 ? minSlotsPerLayer : 0;

	const remAfterMin = availableForSlabsBytes - minRequiredSlabsBytes;
	const q25StepBytes = q25LayerCount * q25Layout.totalBytes;
	const q3StepBytes = q3LayerCount * q3Layout.totalBytes;

	if (q25LayerCount > 0 && q3LayerCount > 0) {
		// Split remaining bytes according to q3PriorityWeight (1.0 -> equal per-layer slot counts)
		const q3WeightShare = (q3PriorityWeight * q3StepBytes) / (q3PriorityWeight * q3StepBytes + q25StepBytes);
		const q3TargetBytes = Math.floor(remAfterMin * q3WeightShare);
		const extraQ3 = Math.min(expertsPerLayer - q3SlotsPerLayer, Math.floor(q3TargetBytes / q3StepBytes));
		q3SlotsPerLayer += extraQ3;

		const remForQ25 = remAfterMin - extraQ3 * q3StepBytes;
		const extraQ25 = Math.min(expertsPerLayer - q25SlotsPerLayer, Math.floor(remForQ25 / q25StepBytes));
		q25SlotsPerLayer += extraQ25;

		// Roll any leftover budget into whichever tier still has headroom
		let leftover = remForQ25 - extraQ25 * q25StepBytes;
		if (q3SlotsPerLayer < expertsPerLayer && leftover >= q3StepBytes) {
			const addQ3 = Math.min(expertsPerLayer - q3SlotsPerLayer, Math.floor(leftover / q3StepBytes));
			q3SlotsPerLayer += addQ3;
			leftover -= addQ3 * q3StepBytes;
		}
		if (q25SlotsPerLayer < expertsPerLayer && leftover >= q25StepBytes) {
			const addQ25 = Math.min(expertsPerLayer - q25SlotsPerLayer, Math.floor(leftover / q25StepBytes));
			q25SlotsPerLayer += addQ25;
			leftover -= addQ25 * q25StepBytes;
		}
	} else if (q25LayerCount > 0) {
		q25SlotsPerLayer = Math.min(expertsPerLayer, q25SlotsPerLayer + Math.floor(remAfterMin / q25StepBytes));
	} else {
		q3SlotsPerLayer = Math.min(expertsPerLayer, q3SlotsPerLayer + Math.floor(remAfterMin / q3StepBytes));
	}

	const q25SlabBytesPerLayer = q25SlotsPerLayer * q25Layout.totalBytes;
	const q3SlabBytesPerLayer = q3SlotsPerLayer * q3Layout.totalBytes;
	const totalPoolBytes = q25LayerCount * q25SlabBytesPerLayer + q3LayerCount * q3SlabBytesPerLayer + slotTablesBytes;
	const totalAccountedGpuBytes = fixedDenseBytes + kv35Bytes + scratchAndMiscBytes + totalPoolBytes;

	const q25TotalSlots = q25LayerCount * q25SlotsPerLayer;
	const q3TotalSlots = q3LayerCount * q3SlotsPerLayer;
	const totalExperts = totalLayers * expertsPerLayer;
	const q25TotalExperts = q25LayerCount * expertsPerLayer;
	const q3TotalExperts = q3LayerCount * expertsPerLayer;

	return {
		maxTotalGpuBytes,
		hardCeilingBytes: INKLING_EXPERT_CACHE_HARD_CEILING_BYTES,
		denseFormat,
		contextTokens,
		fixedDenseBytes,
		kv35Bytes,
		scratchAndMiscBytes,
		slotTablesBytes,
		fixedTotalBytes,
		availableForSlabsBytes,
		q25LayerCount,
		q3LayerCount,
		q25ExpertBytes: q25Layout.totalBytes,
		q3ExpertBytes: q3Layout.totalBytes,
		q25SlotsPerLayer,
		q3SlotsPerLayer,
		q25SlabBytesPerLayer,
		q3SlabBytesPerLayer,
		q25TotalSlots,
		q3TotalSlots,
		totalPoolBytes,
		totalAccountedGpuBytes,
		overallHotCoverage: (q25TotalSlots + q3TotalSlots) / totalExperts,
		q25HotCoverage: q25TotalExperts > 0 ? q25TotalSlots / q25TotalExperts : 1,
		q3HotCoverage: q3TotalExperts > 0 ? q3TotalSlots / q3TotalExperts : 1,
		withinHardCeiling:
			totalAccountedGpuBytes <= maxTotalGpuBytes && totalAccountedGpuBytes <= INKLING_EXPERT_CACHE_HARD_CEILING_BYTES,
		fitsAllExpertsResident:
			(q25LayerCount === 0 || q25SlotsPerLayer === expertsPerLayer) &&
			(q3LayerCount === 0 || q3SlotsPerLayer === expertsPerLayer),
	};
}

/**
 * Demand-sized per-layer slab quota allocator (#1372): keeps the exact same tier slot totals
 * (`totalQ25Slots`, `totalQ3Slots`) and exact same byte budget as uniform per-layer slabs, but
 * after reserving `minSlotsPerLayer` (`topK`) per layer, greedily assigns remaining slots within
 * each tier to whichever layer's next-ranked expert has the highest observed routing frequency.
 * Cuts 8.5 GiB @ 32K preloaded misses by ~15% (`2.31 -> 1.94` steady / `2.70 -> 2.29` whole-run).
 */
export function planDemandSizedLayerSlots(
	layerFormats: readonly Stage2ExpertFormat[],
	totalQ25Slots: number,
	totalQ3Slots: number,
	layerExpertFrequencies: ReadonlyArray<ArrayLike<number>>,
	minSlotsPerLayer = INKLING_TOPK,
	maxSlotsPerLayer = INKLING_EXPERTS,
): number[] {
	if (layerFormats.length < 1 || layerExpertFrequencies.length !== layerFormats.length) {
		throw new RangeError("layerExpertFrequencies length must match layerFormats length");
	}
	assertSafePosInt("minSlotsPerLayer", minSlotsPerLayer, maxSlotsPerLayer);
	assertSafePosInt("maxSlotsPerLayer", maxSlotsPerLayer, 4096);

	const out = new Array<number>(layerFormats.length).fill(minSlotsPerLayer);

	for (const tier of ["q25", "q3"] as const) {
		const tierLayers: number[] = [];
		for (let l = 0; l < layerFormats.length; l++) {
			if (layerFormats[l] === tier) tierLayers.push(l);
		}
		if (tierLayers.length === 0) continue;
		const tierBudget = tier === "q25" ? totalQ25Slots : totalQ3Slots;
		const minReq = tierLayers.length * minSlotsPerLayer;
		const maxCap = tierLayers.length * maxSlotsPerLayer;
		assertSafePosInt(`${tier}SlotBudget`, tierBudget, maxCap);
		if (tierBudget < minReq) {
			throw new RangeError(`${tier} total slots (${tierBudget}) below minimum (${minReq})`);
		}

		// Sort each layer's expert frequencies descending once
		const sortedFreqs = new Map<number, number[]>();
		for (const l of tierLayers) {
			const raw = layerExpertFrequencies[l]!;
			const arr: number[] = [];
			for (let e = 0; e < raw.length; e++) {
				const v = raw[e]!;
				arr.push(Number.isFinite(v) && v >= 0 ? v : 0);
			}
			arr.sort((a, b) => b - a);
			sortedFreqs.set(l, arr);
		}

		let remaining = tierBudget - minReq;
		while (remaining > 0) {
			let bestLayer = -1;
			let bestScore = -1;
			for (const l of tierLayers) {
				const cur = out[l]!;
				if (cur >= maxSlotsPerLayer) continue;
				const score = sortedFreqs.get(l)![cur] ?? 0;
				if (score > bestScore || (score === bestScore && bestLayer >= 0 && cur < out[bestLayer]!)) {
					bestScore = score;
					bestLayer = l;
				}
			}
			if (bestLayer < 0) break;
			out[bestLayer]!++;
			remaining--;
		}
	}
	return out;
}

// ------------------------------------------------------------------ 3. Per-Layer Single-Slab Runtime

export interface Stage2PerLayerSlabOptions {
	hiddenSize: number;
	intermediateSize: number;
	topK: number;
	numExpertsPerLayer: number;
	layerFormats: readonly Stage2ExpertFormat[];
	/** Per-layer hot slot count for Q25 layers (`min(topK, numExpertsPerLayer) .. numExpertsPerLayer`). */
	q25SlotsPerLayer: number;
	/** Per-layer hot slot count for Q3 layers (`min(topK, numExpertsPerLayer) .. numExpertsPerLayer`). */
	q3SlotsPerLayer: number;
	/** Optional explicit per-layer slot counts (e.g. from `planDemandSizedLayerSlots`); overrides uniform tier counts when set. */
	slotsPerLayer?: readonly number[];
	/** Shared Q25 cold store (`q25Layers * numExpertsPerLayer * q25Layout.totalBytes`) when q25 layers exist. */
	q25ColdStore?: ColdExpertStore;
	/** Shared Q3 cold store (`q3Layers * numExpertsPerLayer * q3Layout.totalBytes`) when q3 layers exist. */
	q3ColdStore?: ColdExpertStore;
	/** Number of visits that can be encoded into one command buffer before `releasePendingLeases()` (default 48). */
	visitsPerSubmit?: number;
	fixedDenseBytes?: number;
	maxTotalGpuBytes?: number;
	kv35?: {
		numAttentionHeads: number;
		numKvHeads: number;
		visitPositions: readonly number[];
	};
	policy?: ExpertEvictionPolicy;
	maxInFlightPrefetchesPerLayer?: number;
	forceWorkgroupFallback?: boolean;
	pipelineOptions?: SlabStreamingMoePipelineOptions;
}

export interface Stage2PerLayerVisitStats {
	readonly physicalLayer: number;
	readonly format: Stage2ExpertFormat;
	readonly ringSlot: number;
	readonly slabByteLength: number;
	readonly gpuHits: number;
	readonly prefetchHits: number;
	readonly coldMisses: number;
	readonly acquireStallMs: number;
	readonly singleDispatchWgY: number;
}

export interface Stage2PerLayerTelemetry {
	readonly maxTotalGpuBytes: number;
	readonly hardCeilingBytes: number;
	readonly layerCount: number;
	readonly q25LayerCount: number;
	readonly q3LayerCount: number;
	readonly q25SlotsPerLayer: number;
	readonly q3SlotsPerLayer: number;
	readonly visitsPerSubmit: number;
	readonly pendingVisits: number;
	readonly fixedDenseBytes: number;
	readonly kv35Bytes: number;
	readonly scratchBytes: number;
	readonly totalSlabsBytes: number;
	readonly totalSlotTablesBytes: number;
	readonly totalAccountedGpuBytes: number;
	readonly peakAccountedGpuBytes: number;
	readonly withinHardCeiling: boolean;
	readonly singleSlabPerLayerInvariant: boolean;
	readonly totalRequests: number;
	readonly gpuHits: number;
	readonly prefetchHits: number;
	readonly coldMisses: number;
	readonly evictions: number;
	readonly combinedEffectiveHitRate: number;
	readonly combinedGpuHotHitRate: number;
	readonly combinedTotalStallMs: number;
	readonly kv35Allocated: boolean;
	readonly perLayer: readonly {
		physicalLayer: number;
		format: Stage2ExpertFormat;
		slabCount: number;
		slabBytes: number;
		telemetry: ExpertCacheTelemetry;
	}[];
}

interface LayerEntry {
	readonly physicalLayer: number;
	readonly format: Stage2ExpertFormat;
	readonly tierLayer: number;
	readonly cache: InklingExpertCache;
	readonly slab: GPUBuffer;
	readonly slabBytes: number;
	readonly slotTableBytes: number;
}

/**
 * Per-layer single-slab Stage 2 16 GB execution runtime:
 * - Every physical layer has ONE dedicated GPU slab buffer (`cache.slabs.length === 1`).
 * - Every visit executes `gateUp` (`wgY = topK`) + `down` (`wgY = topK`) + `reduceTopK` in 3
 *   dispatches total (down from 17 dispatches in `wgY=1 x 8`), with zero `copyBufferToBuffer`.
 * - Multi-visit 256B-aligned route ring buffers (`visitsPerSubmit`) allow encoding an entire
 *   48-visit token into ONE `GPUCommandEncoder` before a single `device.queue.submit()`.
 */
export class Stage2PerLayerSlabRuntime {
	readonly hiddenSize: number;
	readonly intermediateSize: number;
	readonly topK: number;
	readonly numExpertsPerLayer: number;
	readonly visitsPerSubmit: number;
	readonly q25Layout: Q25ExpertSlabLayout;
	readonly q3Layout: Q3ExpertSlabLayout;
	readonly q25Slice: SlabLayoutSlice;
	readonly q3Slice: SlabLayoutSlice;
	readonly pipelines: SlabStreamingMoePipelines;
	readonly kv35Adapter: InklingKvCacheAdapter | null;
	readonly kv35Allocations: readonly InklingKvSlotAllocation[];
	readonly maxTotalGpuBytes: number;
	readonly fixedDenseBytes: number;
	readonly kv35Bytes: number;
	readonly scratchBytes: number;
	readonly totalSlabsBytes: number;
	readonly totalSlotTablesBytes: number;
	readonly totalAccountedGpuBytes: number;

	private readonly device: GPUDevice;
	private readonly layers: readonly LayerEntry[];
	private readonly q25SlotsPerLayer: number;
	private readonly q3SlotsPerLayer: number;

	private readonly actBuf: GPUBuffer;
	private readonly partialOutBuf: GPUBuffer;
	private readonly slotIdsRingBuf: GPUBuffer;
	private readonly gatesRingBuf: GPUBuffer;
	private readonly uQ25Gu: GPUBuffer;
	private readonly uQ25Dn: GPUBuffer;
	private readonly uQ3Gu: GPUBuffer;
	private readonly uQ3Dn: GPUBuffer;
	private readonly uRed: GPUBuffer;
	private readonly q25GuWgX: number;
	private readonly q25DnWgX: number;
	private readonly q3GuWgX: number;
	private readonly q3DnWgX: number;

	private ringCursor = 0;
	private readonly occupiedRouteSlots = new Set<number>();
	private readonly pendingLeases = new Set<ExpertStepLease>();
	private destroyed = false;

	constructor(device: GPUDevice, opts: Stage2PerLayerSlabOptions) {
		assertSafePosInt("hiddenSize", opts.hiddenSize, 65536);
		assertSafePosInt("intermediateSize", opts.intermediateSize, 65536);
		assertSafePosInt("numExpertsPerLayer", opts.numExpertsPerLayer, 4096);
		assertSafePosInt("topK", opts.topK, Math.min(opts.numExpertsPerLayer, 255));
		if (!Array.isArray(opts.layerFormats) || opts.layerFormats.length < 1) {
			throw new RangeError("layerFormats must contain at least 1 physical layer");
		}
		const visitsPerSubmit = opts.visitsPerSubmit ?? 48;
		assertSafePosInt("visitsPerSubmit", visitsPerSubmit, 256);

		const maxTotalGpuBytes = opts.maxTotalGpuBytes ?? STAGE2_DEFAULT_GPU_CEILING_BYTES;
		assertSafePosInt("maxTotalGpuBytes", maxTotalGpuBytes, INKLING_EXPERT_CACHE_HARD_CEILING_BYTES);

		const fixedDenseBytes = opts.fixedDenseBytes ?? 0;
		assertSafeNonNegInt("fixedDenseBytes", fixedDenseBytes, maxTotalGpuBytes);

		const q25LayerCount = opts.layerFormats.filter((f) => f === "q25").length;
		const q3LayerCount = opts.layerFormats.filter((f) => f === "q3").length;
		if (q25LayerCount + q3LayerCount !== opts.layerFormats.length) {
			throw new RangeError('Every layerFormat must be "q25" or "q3"');
		}
		const minSlots = Math.min(opts.topK, opts.numExpertsPerLayer);
		if (q25LayerCount > 0) {
			assertSafePosInt("q25SlotsPerLayer", opts.q25SlotsPerLayer, opts.numExpertsPerLayer);
			if (opts.q25SlotsPerLayer < minSlots) {
				throw new RangeError(`q25SlotsPerLayer (${opts.q25SlotsPerLayer}) must be >= topK (${minSlots})`);
			}
			if (!opts.q25ColdStore) throw new RangeError("q25ColdStore is required when layerFormats includes q25");
		}
		if (q3LayerCount > 0) {
			assertSafePosInt("q3SlotsPerLayer", opts.q3SlotsPerLayer, opts.numExpertsPerLayer);
			if (opts.q3SlotsPerLayer < minSlots) {
				throw new RangeError(`q3SlotsPerLayer (${opts.q3SlotsPerLayer}) must be >= topK (${minSlots})`);
			}
			if (!opts.q3ColdStore) throw new RangeError("q3ColdStore is required when layerFormats includes q3");
		}

		const q25Layout = computeQ25ExpertSlabLayout(opts.hiddenSize, opts.intermediateSize);
		const q3Layout = computeQ3ExpertSlabLayout(opts.hiddenSize, opts.intermediateSize);
		const q25Slice = toSlabLayoutSlice(q25Layout);
		const q3Slice = toSlabLayoutSlice(q3Layout);

		// Resolve per-layer slot counts (either explicit demand-sized array or uniform tier counts)
		const resolvedLayerSlots: number[] = [];
		if (opts.slotsPerLayer !== undefined) {
			if (opts.slotsPerLayer.length !== opts.layerFormats.length) {
				throw new RangeError(
					`slotsPerLayer.length (${opts.slotsPerLayer.length}) !== layerFormats.length (${opts.layerFormats.length})`,
				);
			}
			for (let l = 0; l < opts.layerFormats.length; l++) {
				const sc = opts.slotsPerLayer[l]!;
				assertSafePosInt(`slotsPerLayer[${l}]`, sc, opts.numExpertsPerLayer);
				if (sc < minSlots) {
					throw new RangeError(`slotsPerLayer[${l}] (${sc}) must be >= topK (${minSlots})`);
				}
				resolvedLayerSlots.push(sc);
			}
		} else {
			for (let l = 0; l < opts.layerFormats.length; l++) {
				resolvedLayerSlots.push(opts.layerFormats[l] === "q25" ? opts.q25SlotsPerLayer : opts.q3SlotsPerLayer);
			}
		}

		// Verify single-slab GPU limit BEFORE allocating any buffers
		const maxSingleSlabLimit = Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize);
		let totalSlabsBytes = 0;
		for (let l = 0; l < opts.layerFormats.length; l++) {
			const fmt = opts.layerFormats[l]!;
			const slabBytes = resolvedLayerSlots[l]! * (fmt === "q25" ? q25Layout.totalBytes : q3Layout.totalBytes);
			if (slabBytes > maxSingleSlabLimit) {
				throw new RangeError(
					`Layer ${l} (${fmt}) per-layer slab (${slabBytes} B) exceeds device single-buffer limit (${maxSingleSlabLimit} B)`,
				);
			}
			totalSlabsBytes += slabBytes;
		}

		// Pre-calculate EVERY GPU allocation fail-closed before touching GPUDevice
		const actBytes = align256(opts.topK * opts.intermediateSize * 4);
		const partialBytes = align256(opts.topK * opts.hiddenSize * 4);
		const routeRingBytes = visitsPerSubmit * align256(opts.topK * 4);
		const uniformsBytes = 5 * ALIGN_256;
		const scratchBytes = actBytes + partialBytes + 2 * routeRingBytes + uniformsBytes;

		const slotTablePerLayerBytes = align256(opts.numExpertsPerLayer * 4);
		const totalSlotTablesBytes = opts.layerFormats.length * slotTablePerLayerBytes;

		// Pre-check KV35 bytes if requested (exact formula: 112 B/head/pos for K+V combined 3.5-bit)
		let expectedKv35Bytes = 0;
		if (opts.kv35) {
			for (const maxPos of opts.kv35.visitPositions) {
				assertSafePosInt("kv35.visitPositions[]", maxPos, 262144);
				expectedKv35Bytes += maxPos * opts.kv35.numKvHeads * 112;
			}
		}

		const preCheckTotal = fixedDenseBytes + expectedKv35Bytes + scratchBytes + totalSlabsBytes + totalSlotTablesBytes;
		if (preCheckTotal > maxTotalGpuBytes || preCheckTotal > INKLING_EXPERT_CACHE_HARD_CEILING_BYTES) {
			throw new RangeError(
				`Stage2PerLayerSlabRuntime accounted GPU bytes (${preCheckTotal} B) exceed maxTotalGpuBytes (${maxTotalGpuBytes} B)`,
			);
		}

		this.device = device;
		this.hiddenSize = opts.hiddenSize;
		this.intermediateSize = opts.intermediateSize;
		this.topK = opts.topK;
		this.numExpertsPerLayer = opts.numExpertsPerLayer;
		this.visitsPerSubmit = visitsPerSubmit;
		this.q25Layout = q25Layout;
		this.q3Layout = q3Layout;
		this.q25Slice = q25Slice;
		this.q3Slice = q3Slice;
		this.maxTotalGpuBytes = maxTotalGpuBytes;
		this.fixedDenseBytes = fixedDenseBytes;
		this.scratchBytes = scratchBytes;
		this.totalSlabsBytes = totalSlabsBytes;
		this.totalSlotTablesBytes = totalSlotTablesBytes;
		this.q25SlotsPerLayer = q25LayerCount > 0 ? opts.q25SlotsPerLayer : 0;
		this.q3SlotsPerLayer = q3LayerCount > 0 ? opts.q3SlotsPerLayer : 0;

		// Track all created resources so any partial constructor failure cleans up 100% cleanly
		const createdBuffers: GPUBuffer[] = [];
		const createdCaches: InklingExpertCache[] = [];
		const createdKvAllocs: InklingKvSlotAllocation[] = [];
		const trackBuf = (desc: GPUBufferDescriptor): GPUBuffer => {
			const b = device.createBuffer(desc);
			createdBuffers.push(b);
			return b;
		};

		try {
			this.pipelines = createSlabStreamingMoePipelines(device, {
				...opts.pipelineOptions,
				forceWorkgroupFallback: opts.forceWorkgroupFallback ?? opts.pipelineOptions?.forceWorkgroupFallback,
			});

			let kv35Adapter: InklingKvCacheAdapter | null = null;
			let actualKv35Bytes = 0;
			if (opts.kv35) {
				const adapterInfo = (device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number } }).adapterInfo;
				const useSg = !opts.forceWorkgroupFallback && device.features.has("subgroups") && (adapterInfo?.subgroupMinSize ?? 4) >= 4;
				const group = Math.max(1, Math.floor(opts.kv35.numAttentionHeads / opts.kv35.numKvHeads));
				kv35Adapter = createInklingHadamardKv35Adapter(device, { group, useSubgroups: useSg });
				for (let v = 0; v < opts.kv35.visitPositions.length; v++) {
					const alloc = kv35Adapter.allocateVisitCache(
						opts.kv35.visitPositions[v]!,
						opts.kv35.numKvHeads,
						`s2_pl_kv35_v${v}`,
					);
					createdKvAllocs.push(alloc);
					actualKv35Bytes += alloc.byteLength;
				}
			}
			this.kv35Adapter = kv35Adapter;
			this.kv35Allocations = createdKvAllocs;
			this.kv35Bytes = actualKv35Bytes;

			const actualTotal = fixedDenseBytes + actualKv35Bytes + scratchBytes + totalSlabsBytes + totalSlotTablesBytes;
			if (actualTotal > maxTotalGpuBytes || actualTotal > INKLING_EXPERT_CACHE_HARD_CEILING_BYTES) {
				throw new RangeError(
					`Actual Stage2PerLayerSlabRuntime GPU bytes (${actualTotal} B) exceed maxTotalGpuBytes (${maxTotalGpuBytes} B)`,
				);
			}
			this.totalAccountedGpuBytes = actualTotal;

			// Allocate scratch & 256B-aligned multi-visit route ring buffers
			const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
			const U = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;

			this.actBuf = trackBuf({ label: "s2_pl_act", size: actBytes, usage: S });
			this.partialOutBuf = trackBuf({ label: "s2_pl_partial_out", size: partialBytes, usage: S });
			this.slotIdsRingBuf = trackBuf({ label: "s2_pl_slot_ids_ring", size: routeRingBytes, usage: S });
			this.gatesRingBuf = trackBuf({ label: "s2_pl_gates_ring", size: routeRingBytes, usage: S });

			const dQ25Gu = slabMoeDispatch(this.pipelines.q25GateUpSpec, q25Slice, "gateUp", opts.topK);
			const dQ25Dn = slabMoeDispatch(this.pipelines.q25DownSpec, q25Slice, "down", opts.topK);
			const dQ3Gu = slabMoeDispatch(this.pipelines.q3GateUpSpec, q3Slice, "gateUp", opts.topK);
			const dQ3Dn = slabMoeDispatch(this.pipelines.q3DownSpec, q3Slice, "down", opts.topK);
			this.q25GuWgX = dQ25Gu.wgX;
			this.q25DnWgX = dQ25Dn.wgX;
			this.q3GuWgX = dQ3Gu.wgX;
			this.q3DnWgX = dQ3Dn.wgX;

			const mkUniform = (label: string, ab: ArrayBuffer): GPUBuffer => {
				const buf = trackBuf({ label, size: ALIGN_256, usage: U });
				device.queue.writeBuffer(buf, 0, ab);
				return buf;
			};
			this.uQ25Gu = mkUniform("s2_pl_u_q25_gu", dQ25Gu.uniform);
			this.uQ25Dn = mkUniform("s2_pl_u_q25_dn", dQ25Dn.uniform);
			this.uQ3Gu = mkUniform("s2_pl_u_q3_gu", dQ3Gu.uniform);
			this.uQ3Dn = mkUniform("s2_pl_u_q3_dn", dQ3Dn.uniform);
			this.uRed = mkUniform("s2_pl_u_reduce", streamingReduceUniform(opts.hiddenSize, opts.topK, false));

			// Allocate ONE single-slab InklingExpertCache per physical layer
			const layers: LayerEntry[] = [];
			let q25Idx = 0;
			let q3Idx = 0;
			let runningPoolBytes = 0;
			const baseFixed = fixedDenseBytes + actualKv35Bytes + scratchBytes;

			for (let physicalLayer = 0; physicalLayer < opts.layerFormats.length; physicalLayer++) {
				const fmt = opts.layerFormats[physicalLayer]!;
				const isQ25 = fmt === "q25";
				const tierLayer = isQ25 ? q25Idx++ : q3Idx++;
				const layout = isQ25 ? q25Layout : q3Layout;
				const slotCount = resolvedLayerSlots[physicalLayer]!;
				const backing = isQ25 ? opts.q25ColdStore! : opts.q3ColdStore!;
				const layerColdBytes = opts.numExpertsPerLayer * layout.totalBytes;
				const sliceStore = createSliceColdExpertStore(
					backing,
					tierLayer * layerColdBytes,
					layerColdBytes,
					opts.numExpertsPerLayer,
				);
				const exactSlabBytes = slotCount * layout.totalBytes;

				const cache = new InklingExpertCache(device, {
					numLayers: 1,
					numExpertsPerLayer: opts.numExpertsPerLayer,
					expertByteLength: layout.totalBytes,
					slotCount,
					coldStore: sliceStore,
					fixedResidentBytes: baseFixed + runningPoolBytes,
					maxTotalGpuBytes,
					maxSlabBytes: exactSlabBytes,
					policy: opts.policy ?? "lru",
					minPinCapacity: minSlots,
					maxInFlightPrefetches: opts.maxInFlightPrefetchesPerLayer ?? 4,
				});
				createdCaches.push(cache);

				if (cache.slabs.length !== 1) {
					throw new Error(
						`Layer ${physicalLayer} (${fmt}) unexpectedly split into ${cache.slabs.length} slabs (expected 1 single slab)`,
					);
				}
				runningPoolBytes += cache.poolAllocatedBytes;
				layers.push({
					physicalLayer,
					format: fmt,
					tierLayer,
					cache,
					slab: cache.slabs[0]!,
					slabBytes: exactSlabBytes,
					slotTableBytes: cache.poolAllocatedBytes - exactSlabBytes,
				});
			}
			this.layers = layers;
		} catch (err) {
			for (const c of createdCaches) {
				try {
					c.destroy();
				} catch {
					// ignore rollback errors
				}
			}
			for (const a of createdKvAllocs) {
				try {
					a.destroy();
				} catch {
					// ignore rollback errors
				}
			}
			for (const b of createdBuffers) {
				try {
					b.destroy();
				} catch {
					// ignore rollback errors
				}
			}
			throw err;
		}
	}

	/** Schedule non-blocking OPFS lookahead prefetch for predicted future experts. */
	prefetchLookahead(predictions: readonly ExpertPrefetchPrediction[]): number {
		if (this.destroyed) return 0;
		const byLayer = new Map<number, ExpertPrefetchPrediction[]>();
		for (const p of predictions) {
			const entry = this.layers[p.layer];
			if (!entry) continue;
			let list = byLayer.get(p.layer);
			if (!list) {
				list = [];
				byLayer.set(p.layer, list);
			}
			list.push({ layer: 0, expertId: p.expertId, priority: p.priority });
		}
		let scheduled = 0;
		for (const [layerIdx, list] of byLayer) {
			scheduled += this.layers[layerIdx]!.cache.prefetchLookahead(list);
		}
		return scheduled;
	}

	/** Wait for all in-flight lookahead prefetches across all layers. */
	async drainPrefetches(): Promise<void> {
		if (this.destroyed) return;
		await Promise.all(this.layers.map((l) => l.cache.drainPrefetches()));
	}

	/**
	 * Warm-start preload for a physical layer slab (#1357): loads up to `slotCount` ranked expert IDs
	 * from the OPFS cold store into the layer's GPU slab at model-load time (ordered most-frequent
	 * first so the hottest experts stay at MRU). Releases leases immediately after loading.
	 */
	async preloadLayerExperts(physicalLayer: number, rankedExpertIds: readonly number[]): Promise<number> {
		if (this.destroyed) throw new Error("Stage2PerLayerSlabRuntime has been destroyed");
		const entry = this.layers[physicalLayer];
		if (!entry) throw new RangeError(`Invalid physicalLayer ${physicalLayer}`);
		const cap = entry.cache.slotCount;
		const unique: number[] = [];
		const seen = new Set<number>();
		for (const id of rankedExpertIds) {
			if (!Number.isInteger(id) || id < 0 || id >= this.numExpertsPerLayer) {
				throw new RangeError(`Invalid expertId ${id} in preloadLayerExperts`);
			}
			if (!seen.has(id)) {
				seen.add(id);
				unique.push(id);
				if (unique.length >= cap) break;
			}
		}
		// Load in reverse rank order in batches of topK so highest-frequency experts end up MRU
		const ordered = unique.reverse();
		let loaded = 0;
		for (let i = 0; i < ordered.length; i += this.topK) {
			const batch = ordered.slice(i, i + this.topK);
			const lease = await entry.cache.acquireExperts(0, batch);
			lease.release();
			loaded += batch.length;
		}
		return loaded;
	}

	/**
	 * Load-time pre-warm across every physical layer directly from a validated `ExpertPrewarmManifest`
	 * (`inkling-expert-prewarm-manifest.ts`, 2b.4). Cuts 8.5 GiB whole-run OPFS misses by ~4.5x-6x.
	 */
	async preloadFromManifest(rawManifest: ExpertPrewarmManifest | unknown): Promise<number> {
		const manifest = parseExpertPrewarmManifest(rawManifest);
		if (manifest.layers !== this.layers.length) {
			throw new RangeError(`Manifest layers (${manifest.layers}) !== runtime layers (${this.layers.length})`);
		}
		if (manifest.experts !== this.numExpertsPerLayer) {
			throw new RangeError(
				`Manifest experts (${manifest.experts}) !== runtime numExpertsPerLayer (${this.numExpertsPerLayer})`,
			);
		}
		let totalLoaded = 0;
		for (let l = 0; l < this.layers.length; l++) {
			const order = prewarmOrder(manifest, l, this.layers[l]!.cache.slotCount);
			if (order.length > 0) {
				totalLoaded += await this.preloadLayerExperts(l, order);
			}
		}
		return totalLoaded;
	}

	/**
	 * Acquire all `topK` experts for `physicalLayer` into its single GPU slab and encode ONE
	 * single-dispatch (`wgY = topK`) `gateUp`, ONE single-dispatch (`wgY = topK`) `down`, and ONE
	 * `reduceTopK` dispatch into `encoder`.
	 *
	 * Safe for multi-visit single-encoder submission (up to `visitsPerSubmit` visits before
	 * `queue.submit()` + `releasePendingLeases()`): each call writes its own 256B-aligned slot
	 * inside `slotIdsRingBuf` & `gatesRingBuf` with zero overwrite across visits!
	 */
	async acquireAndEncodeVisit(
		encoder: GPUCommandEncoder,
		physicalLayer: number,
		expertIds: readonly number[],
		routeWeights: Float32Array,
		xBuf: GPUBuffer,
		outBuf: GPUBuffer,
	): Promise<{ lease: ExpertStepLease; stats: Stage2PerLayerVisitStats }> {
		if (this.destroyed) throw new Error("Stage2PerLayerSlabRuntime has been destroyed");
		const entry = this.layers[physicalLayer];
		if (!entry) throw new RangeError(`Invalid physicalLayer ${physicalLayer} (expected 0..${this.layers.length - 1})`);
		if (expertIds.length !== this.topK) {
			throw new RangeError(`expertIds.length (${expertIds.length}) !== topK (${this.topK})`);
		}
		if (routeWeights.length !== this.topK) {
			throw new RangeError(`routeWeights.length (${routeWeights.length}) !== topK (${this.topK})`);
		}
		if (this.occupiedRouteSlots.size >= this.visitsPerSubmit) {
			throw new RangeError(
				`Route ring full (${this.occupiedRouteSlots.size}/${this.visitsPerSubmit} reserved or unflushed visits) — submit command buffer and call releasePendingLeases() first`,
			);
		}

		// Reserve before loading experts, since another visit can start during the read.
		while (this.occupiedRouteSlots.has(this.ringCursor)) {
			this.ringCursor = (this.ringCursor + 1) % this.visitsPerSubmit;
		}
		const ringSlot = this.ringCursor;
		this.occupiedRouteSlots.add(ringSlot);
		this.ringCursor = (ringSlot + 1) % this.visitsPerSubmit;

		let acquiredLease: ExpertStepLease | undefined;
		try {
			const routeWeightBytes = toOwnedArrayBuffer(routeWeights);
			const rawLease = await entry.cache.acquireExperts(0, expertIds);
			acquiredLease = rawLease;
			if (this.destroyed) throw new Error("Stage2PerLayerSlabRuntime has been destroyed");
			const ringByteOffset = ringSlot * align256(this.topK * 4);

			const slotIdsU32 = new Uint32Array(this.topK);
			for (let r = 0; r < this.topK; r++) {
				slotIdsU32[r] = rawLease.slotIndices[r]!;
			}
			this.device.queue.writeBuffer(this.slotIdsRingBuf, ringByteOffset, toOwnedArrayBuffer(slotIdsU32));
			this.device.queue.writeBuffer(this.gatesRingBuf, ringByteOffset, routeWeightBytes);

			const isQ25 = entry.format === "q25";
			const guPipe = isQ25 ? this.pipelines.q25GateUp : this.pipelines.q3GateUp;
			const dnPipe = isQ25 ? this.pipelines.q25Down : this.pipelines.q3Down;
			const uGu = isQ25 ? this.uQ25Gu : this.uQ3Gu;
			const uDn = isQ25 ? this.uQ25Dn : this.uQ3Dn;
			const guWgX = isQ25 ? this.q25GuWgX : this.q3GuWgX;
			const dnWgX = isQ25 ? this.q25DnWgX : this.q3DnWgX;

			const routeSliceBytes = this.topK * 4;
			const bgGu = this.device.createBindGroup({
				layout: guPipe.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: entry.slab, offset: 0, size: entry.slabBytes } },
					{ binding: 1, resource: { buffer: xBuf } },
					{ binding: 2, resource: { buffer: this.actBuf } },
					{ binding: 3, resource: { buffer: uGu } },
					{ binding: 4, resource: { buffer: this.slotIdsRingBuf, offset: ringByteOffset, size: routeSliceBytes } },
				],
			});
			const bgDn = this.device.createBindGroup({
				layout: dnPipe.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: entry.slab, offset: 0, size: entry.slabBytes } },
					{ binding: 1, resource: { buffer: this.actBuf } },
					{ binding: 2, resource: { buffer: this.partialOutBuf } },
					{ binding: 3, resource: { buffer: uDn } },
					{ binding: 4, resource: { buffer: this.slotIdsRingBuf, offset: ringByteOffset, size: routeSliceBytes } },
					{ binding: 5, resource: { buffer: this.gatesRingBuf, offset: ringByteOffset, size: routeSliceBytes } },
				],
			});
			const bgRed = this.device.createBindGroup({
				layout: this.pipelines.reduceTopK.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: this.uRed } },
					{ binding: 1, resource: { buffer: this.partialOutBuf } },
					{ binding: 2, resource: { buffer: outBuf } },
				],
			});

			const pass = encoder.beginComputePass({ label: `s2_pl_visit_L${physicalLayer}_${entry.format}` });
			pass.setPipeline(guPipe);
			pass.setBindGroup(0, bgGu);
			pass.dispatchWorkgroups(guWgX, this.topK);

			pass.setPipeline(dnPipe);
			pass.setBindGroup(0, bgDn);
			pass.dispatchWorkgroups(dnWgX, this.topK);

			pass.setPipeline(this.pipelines.reduceTopK);
			pass.setBindGroup(0, bgRed);
			pass.dispatchWorkgroups(Math.ceil(this.hiddenSize / 64));
			pass.end();

			let released = false;
			const trackedLease: ExpertStepLease = {
				layer: physicalLayer,
				expertIds: rawLease.expertIds,
				slotIndices: rawLease.slotIndices,
				bindings: rawLease.bindings,
				gpuHits: rawLease.gpuHits,
				prefetchHits: rawLease.prefetchHits,
				prefetchCoalesced: rawLease.prefetchCoalesced,
				coldMisses: rawLease.coldMisses,
				stallMs: rawLease.stallMs,
				release: () => {
					if (released) return;
					released = true;
					this.pendingLeases.delete(trackedLease);
					this.occupiedRouteSlots.delete(ringSlot);
					rawLease.release();
				},
			};
			this.pendingLeases.add(trackedLease);

			return {
				lease: trackedLease,
				stats: {
					physicalLayer,
					format: entry.format,
					ringSlot,
					slabByteLength: entry.slabBytes,
					gpuHits: rawLease.gpuHits,
					prefetchHits: rawLease.prefetchHits,
					coldMisses: rawLease.coldMisses,
					acquireStallMs: rawLease.stallMs,
					singleDispatchWgY: this.topK,
				},
			};
		} catch (err) {
			this.occupiedRouteSlots.delete(ringSlot);
			acquiredLease?.release();
			throw err;
		}
	}

	/** Release all leases accumulated across a multi-visit command buffer after `queue.submit()`. */
	releasePendingLeases(): void {
		for (const lease of Array.from(this.pendingLeases)) {
			lease.release();
		}
	}

	telemetry(): Stage2PerLayerTelemetry {
		let totalRequests = 0;
		let gpuHits = 0;
		let prefetchHits = 0;
		let prefetchCoalesced = 0;
		let coldMisses = 0;
		let evictions = 0;
		let totalStallMs = 0;
		let peakExtra = 0;
		let singleSlabPerLayerInvariant = true;

		const perLayer = this.layers.map((l) => {
			const t = l.cache.telemetry();
			totalRequests += t.totalRequests;
			gpuHits += t.gpuHits;
			prefetchHits += t.prefetchHits;
			prefetchCoalesced += t.prefetchCoalesced;
			coldMisses += t.coldMisses;
			evictions += t.evictions;
			totalStallMs += t.totalStallMs;
			peakExtra = Math.max(peakExtra, t.peakAccountedGpuBufferBytes - t.accountedGpuBufferBytes);
			if (t.slabCount !== 1) singleSlabPerLayerInvariant = false;
			return {
				physicalLayer: l.physicalLayer,
				format: l.format,
				slabCount: t.slabCount,
				slabBytes: l.slabBytes,
				telemetry: t,
			};
		});

		const peakAccountedGpuBytes = this.totalAccountedGpuBytes + peakExtra;
		return {
			maxTotalGpuBytes: this.maxTotalGpuBytes,
			hardCeilingBytes: INKLING_EXPERT_CACHE_HARD_CEILING_BYTES,
			layerCount: this.layers.length,
			q25LayerCount: this.layers.filter((l) => l.format === "q25").length,
			q3LayerCount: this.layers.filter((l) => l.format === "q3").length,
			q25SlotsPerLayer: this.q25SlotsPerLayer,
			q3SlotsPerLayer: this.q3SlotsPerLayer,
			visitsPerSubmit: this.visitsPerSubmit,
			pendingVisits: this.pendingLeases.size,
			fixedDenseBytes: this.fixedDenseBytes,
			kv35Bytes: this.kv35Bytes,
			scratchBytes: this.scratchBytes,
			totalSlabsBytes: this.totalSlabsBytes,
			totalSlotTablesBytes: this.totalSlotTablesBytes,
			totalAccountedGpuBytes: this.totalAccountedGpuBytes,
			peakAccountedGpuBytes,
			withinHardCeiling:
				peakAccountedGpuBytes <= this.maxTotalGpuBytes &&
				peakAccountedGpuBytes <= INKLING_EXPERT_CACHE_HARD_CEILING_BYTES,
			singleSlabPerLayerInvariant,
			totalRequests,
			gpuHits,
			prefetchHits,
			coldMisses,
			evictions,
			combinedEffectiveHitRate: totalRequests > 0 ? (gpuHits + prefetchHits + prefetchCoalesced) / totalRequests : 1,
			combinedGpuHotHitRate: totalRequests > 0 ? gpuHits / totalRequests : 1,
			combinedTotalStallMs: totalStallMs,
			kv35Allocated: this.kv35Adapter !== null,
			perLayer,
		};
	}

	destroy(): void {
		if (this.destroyed) return;
		this.destroyed = true;
		this.releasePendingLeases();
		for (const l of this.layers) l.cache.destroy();
		for (const a of this.kv35Allocations) a.destroy();
		this.actBuf.destroy();
		this.partialOutBuf.destroy();
		this.slotIdsRingBuf.destroy();
		this.gatesRingBuf.destroy();
		this.uQ25Gu.destroy();
		this.uQ25Dn.destroy();
		this.uQ3Gu.destroy();
		this.uQ3Dn.destroy();
		this.uRed.destroy();
	}
}

// ------------------------------------------------------------------ 4. Per-Layer LRU Real-Trace Replay

export interface PerLayerTraceReplayResult {
	readonly q25SlotsPerLayer: number;
	readonly q3SlotsPerLayer: number;
	readonly totalPicks: number;
	readonly totalMisses: number;
	readonly overallHitRate: number;
	readonly steadyPicks: number;
	readonly steadyMisses: number;
	readonly steadyHitRate: number;
	readonly steadyMissesPerToken: number;
}

/**
 * Exact per-layer uniform-quota LRU replay for real routing traces (e.g. `art_102f66bada`).
 * Every physical layer maintains its own isolated LRU of `q25SlotsPerLayer` or `q3SlotsPerLayer`.
 */
export function simulatePerLayerTraceReplay(
	visits: ReadonlyArray<{ physicalLayer: number; expertIds: readonly number[]; isGenerated?: boolean }>,
	opts: {
		layerFormats?: readonly Stage2ExpertFormat[];
		q25SlotsPerLayer: number;
		q3SlotsPerLayer: number;
		/** Optional explicit per-layer slot counts (e.g. from `planDemandSizedLayerSlots`). */
		slotsPerLayer?: readonly number[];
		visitsPerToken?: number;
		/** Optional frequency-ranked expert IDs per physical layer to warm-fill each per-layer LRU before replay (#1357). */
		preloadByLayer?: ReadonlyArray<readonly number[]>;
	},
): PerLayerTraceReplayResult {
	const formats = opts.layerFormats ?? balanced93GibLayerFormats();
	const visitsPerToken = opts.visitsPerToken ?? 48;
	const caps =
		opts.slotsPerLayer !== undefined
			? Array.from(opts.slotsPerLayer)
			: formats.map((f) => (f === "q25" ? opts.q25SlotsPerLayer : opts.q3SlotsPerLayer));
	const lrus = formats.map(() => new Map<number, true>());

	if (opts.preloadByLayer) {
		for (let l = 0; l < formats.length; l++) {
			const ranked = opts.preloadByLayer[l];
			const cap = caps[l]!;
			const lru = lrus[l]!;
			if (!ranked) continue;
			const take = ranked.slice(0, cap).reverse();
			for (const e of take) {
				if (lru.has(e)) lru.delete(e);
				lru.set(e, true);
			}
		}
	}

	let totalPicks = 0;
	let totalMisses = 0;
	let steadyPicks = 0;
	let steadyMisses = 0;

	for (const v of visits) {
		const lru = lrus[v.physicalLayer];
		const cap = caps[v.physicalLayer];
		if (!lru || cap === undefined) {
			throw new RangeError(`Invalid physicalLayer ${v.physicalLayer} in trace replay`);
		}
		const isSteady = v.isGenerated === true;
		for (const e of v.expertIds) {
			totalPicks++;
			if (isSteady) steadyPicks++;
			if (lru.has(e)) {
				lru.delete(e);
				lru.set(e, true);
			} else {
				totalMisses++;
				if (isSteady) steadyMisses++;
				if (lru.size >= cap) {
					const oldest = lru.keys().next().value;
					if (oldest !== undefined) lru.delete(oldest);
				}
				lru.set(e, true);
			}
		}
	}

	const steadyTokens = steadyPicks > 0 ? steadyPicks / (visitsPerToken * INKLING_TOPK) : 0;
	return {
		q25SlotsPerLayer: opts.q25SlotsPerLayer,
		q3SlotsPerLayer: opts.q3SlotsPerLayer,
		totalPicks,
		totalMisses,
		overallHitRate: totalPicks > 0 ? (totalPicks - totalMisses) / totalPicks : 1,
		steadyPicks,
		steadyMisses,
		steadyHitRate: steadyPicks > 0 ? (steadyPicks - steadyMisses) / steadyPicks : 1,
		steadyMissesPerToken: steadyTokens > 0 ? steadyMisses / steadyTokens : 0,
	};
}
