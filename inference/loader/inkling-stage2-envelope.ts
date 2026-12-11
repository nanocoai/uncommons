// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/loader/inkling-stage2-envelope.ts
//
// Stage 2 (nod_5777088976, purely additive in inference/loader/ — zero edits to
// inkling-real-engine.ts, inkling-spec-engine.ts, or landed quant/cache/kv modules):
//
// Unifies the four landed Track B building blocks into a single <= 9.5 GiB 16 GB-laptop
// execution adapter:
//   1. `balanced-9.3gib` mixed Q25_G64 (16 inner layers, 2.61 MiB/expert) + Q3_G64
//      (8 outer layers, 3.08 MiB/expert) precision profile (`93.6%` real-checkpoint code top-1).
//   2. Exact 256B-aligned contiguous slab layouts (`Q25ExpertSlabLayout` / `Q3ExpertSlabLayout`)
//      with zero wasted padding at Inkling dimensions (H=2304, I=1152).
//   3. Dual-tier bounded `InklingExpertCache` (Q25 pool + Q3 pool) backed by real OPFS
//      `FileSystemSyncAccessHandle` Worker prefetching + `createInklingHadamardKv35Adapter`
//      (`3.5-bit` KV, `4.57x` shrink) under a single hard <= 9.5 GiB accounted GPUBuffer ceiling.
//   4. Zero-copy slab-direct execution using the exact already-landed `Q25_G64` (`4.92 ms`,
//      `213.8 GB/s`) and `Q3_G64` (`5.70 ms`, `217.9 GB/s`) streaming MoE kernels directly over
//      pinned GPU slab sub-ranges — zero `copyBufferToBuffer` and zero shader duplication.

import {
	createInklingHadamardKv35Adapter,
	inklingKv35MemoryStats,
	kvBytesKv35,
	type InklingKvCacheAdapter,
	type InklingKvSlotAllocation,
} from "../kv/inkling-hadamard-kv35.ts";
import {
	INKLING_EXPERT_CACHE_HARD_CEILING_BYTES,
	InklingExpertCache,
	type ColdExpertStore,
	type ExpertCacheTelemetry,
	type ExpertEvictionPolicy,
	type ExpertPrefetchPrediction,
	type ExpertStepLease,
} from "./inkling-expert-cache.ts";
import {
	Q25_WORDS_PER_GROUP,
	planInklingMixedQuantization,
	type MixedDensePrecision,
	type Q25PackedTensor,
} from "../quant/inkling-mixed-moe-quant.ts";
import {
	createQ25StreamingPipelines,
	q25StreamingDispatch,
	type Q25StreamingPipelineOptions,
	type Q25StreamingPipelines,
} from "../quant/inkling-q25-streaming-moe.ts";
import {
	createStreamingMoePipelines,
	streamingMoeDispatch,
	streamingReduceUniform,
	type StreamingMoePipelines,
} from "../webgpu/inkling-streaming-moe.ts";

export const INKLING_H = 2304;
export const INKLING_I = 1152;
export const INKLING_TOPK = 8;
export const INKLING_EXPERTS = 128;
export const INKLING_PHYSICAL_LAYERS = 24;
export const STAGE2_DEFAULT_GPU_CEILING_BYTES = Math.floor(8.5 * 1024 * 1024 * 1024); // 8.5 GiB (leaves 1.5 GiB Chrome/Metal headroom under 10 GiB)

const VISIT_UNIFORM_BYTES = 5 * 16;

export type Stage2ExpertFormat = "q25" | "q3";

export interface Q25ExpertSlabLayout {
	readonly format: "q25";
	readonly hiddenSize: number;
	readonly intermediateSize: number;
	readonly alignment: number;
	readonly gateUpPackedOffset: number;
	readonly gateUpPackedBytes: number;
	readonly gateUpScOffset: number;
	readonly gateUpScBytes: number;
	readonly downPackedOffset: number;
	readonly downPackedBytes: number;
	readonly downScOffset: number;
	readonly downScBytes: number;
	readonly totalBytes: number;
}

export interface Q3ExpertSlabLayout {
	readonly format: "q3";
	readonly hiddenSize: number;
	readonly intermediateSize: number;
	readonly alignment: number;
	readonly gateUpLo2Offset: number;
	readonly gateUpLo2Bytes: number;
	readonly gateUpHi1Offset: number;
	readonly gateUpHi1Bytes: number;
	readonly gateUpScOffset: number;
	readonly gateUpScBytes: number;
	readonly downLo2Offset: number;
	readonly downLo2Bytes: number;
	readonly downHi1Offset: number;
	readonly downHi1Bytes: number;
	readonly downScOffset: number;
	readonly downScBytes: number;
	readonly totalBytes: number;
}

export interface Stage2BudgetPlan {
	readonly maxTotalGpuBytes: number;
	readonly hardCeilingBytes: number;
	readonly denseFormat: MixedDensePrecision;
	readonly contextTokens: number;
	readonly fixedDenseBytes: number;
	readonly kv35Bytes: number;
	readonly scratchAndMiscBytes: number;
	readonly fixedTotalBytes: number;
	readonly availableForExpertsBytes: number;
	readonly q25LayerCount: number;
	readonly q3LayerCount: number;
	readonly q25ExpertBytes: number;
	readonly q3ExpertBytes: number;
	readonly q25TotalExperts: number;
	readonly q3TotalExperts: number;
	readonly q25AllResidentBytes: number;
	readonly q3AllResidentBytes: number;
	readonly q25HotSlots: number;
	readonly q3HotSlots: number;
	readonly q25PoolBytes: number;
	readonly q3PoolBytes: number;
	readonly totalAccountedGpuBytes: number;
	readonly overallHotCoverage: number;
	readonly q25HotCoverage: number;
	readonly q3HotCoverage: number;
	readonly withinHardCeiling: boolean;
	readonly fitsAllExpertsResident: boolean;
}

export interface Stage2LayerAssignment {
	readonly physicalLayer: number;
	readonly format: Stage2ExpertFormat;
	readonly tierLayer: number;
}

export interface Stage2EnvelopeOptions {
	hiddenSize: number;
	intermediateSize: number;
	topK: number;
	numExpertsPerLayer: number;
	/** Per-physical-layer format assignment (e.g. balanced-9.3gib: outer 8 Q3, inner 16 Q25). */
	layerFormats: readonly Stage2ExpertFormat[];
	q25HotSlots: number;
	q3HotSlots: number;
	q25ColdStore: ColdExpertStore;
	q3ColdStore: ColdExpertStore;
	/** Accounted non-expert fixed bytes (Q4 dense weights, embed/lm_head, etc.). */
	fixedDenseBytes?: number;
	/** Total accounted GPU budget ceiling (strictly <= 9.5 GiB). */
	maxTotalGpuBytes?: number;
	/** Optional 3.5-bit Hadamard KV adapter config; when provided, adapter + visit caches are created & accounted inside ceiling. */
	kv35?: {
		numAttentionHeads: number;
		numKvHeads: number;
		visitPositions: readonly number[];
	};
	policy?: ExpertEvictionPolicy;
	maxSlabBytes?: number;
	maxInFlightPrefetches?: number;
	forceWorkgroupFallback?: boolean;
	q25PipelineOptions?: Q25StreamingPipelineOptions;
}

export interface Stage2VisitStats {
	readonly physicalLayer: number;
	readonly format: Stage2ExpertFormat;
	readonly gpuHits: number;
	readonly prefetchHits: number;
	readonly coldMisses: number;
	readonly acquireStallMs: number;
	readonly usedZeroCopySlabDirect: boolean;
}

export interface Stage2EnvelopeTelemetry {
	readonly maxTotalGpuBytes: number;
	readonly hardCeilingBytes: number;
	readonly fixedDenseBytes: number;
	readonly kv35Bytes: number;
	readonly scratchBytes: number;
	readonly q25PoolBytes: number;
	readonly q3PoolBytes: number;
	readonly totalAccountedGpuBytes: number;
	readonly peakAccountedGpuBytes: number;
	readonly withinHardCeiling: boolean;
	readonly q25: ExpertCacheTelemetry;
	readonly q3: ExpertCacheTelemetry;
	readonly combinedEffectiveHitRate: number;
	readonly combinedGpuHotHitRate: number;
	readonly combinedTotalStallMs: number;
	readonly kv35Allocated: boolean;
}

function alignUp(n: number, align: number): number {
	return Math.ceil(n / align) * align;
}

function toOwnedArrayBuffer(view: ArrayBufferView): ArrayBuffer {
	const out = new ArrayBuffer(view.byteLength);
	new Uint8Array(out).set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
	return out;
}

/**
 * Exact 256B-aligned contiguous slab layout for one `Q25_G64` expert (`gateUp` + `down`).
 * At Inkling dimensions (H=2304, I=1152): totalBytes = 2,737,152 B (2.61 MiB), zero internal padding.
 */
export function computeQ25ExpertSlabLayout(
	hiddenSize = INKLING_H,
	intermediateSize = INKLING_I,
	alignment = 256,
): Q25ExpertSlabLayout {
	if (
		!Number.isInteger(hiddenSize) ||
		hiddenSize <= 0 ||
		hiddenSize % 128 !== 0 ||
		!Number.isInteger(intermediateSize) ||
		intermediateSize <= 0 ||
		intermediateSize % 128 !== 0
	) {
		throw new RangeError(`Q25_G64 requires positive integer H (${hiddenSize}) and I (${intermediateSize}) divisible by 128`);
	}
	if (!Number.isInteger(alignment) || alignment < 4 || (alignment & (alignment - 1)) !== 0) {
		throw new RangeError(`alignment (${alignment}) must be a power of two >= 4`);
	}
	const guRows = 2 * intermediateSize;
	const gateUpPackedBytes = guRows * (hiddenSize / 64) * Q25_WORDS_PER_GROUP * 4;
	const gateUpScBytes = guRows * (hiddenSize / 128) * 4;
	const downPackedBytes = hiddenSize * (intermediateSize / 64) * Q25_WORDS_PER_GROUP * 4;
	const downScBytes = hiddenSize * (intermediateSize / 128) * 4;

	const gateUpPackedOffset = 0;
	const gateUpScOffset = alignUp(gateUpPackedOffset + gateUpPackedBytes, alignment);
	const downPackedOffset = alignUp(gateUpScOffset + gateUpScBytes, alignment);
	const downScOffset = alignUp(downPackedOffset + downPackedBytes, alignment);
	const totalBytes = alignUp(downScOffset + downScBytes, alignment);

	return {
		format: "q25",
		hiddenSize,
		intermediateSize,
		alignment,
		gateUpPackedOffset,
		gateUpPackedBytes,
		gateUpScOffset,
		gateUpScBytes,
		downPackedOffset,
		downPackedBytes,
		downScOffset,
		downScBytes,
		totalBytes,
	};
}

/**
 * Exact 256B-aligned contiguous slab layout for one `Q3_G64` expert (`gateUp` + `down`).
 * At Inkling dimensions (H=2304, I=1152): totalBytes = 3,234,816 B (3.08 MiB), zero internal padding.
 */
export function computeQ3ExpertSlabLayout(
	hiddenSize = INKLING_H,
	intermediateSize = INKLING_I,
	alignment = 256,
): Q3ExpertSlabLayout {
	if (
		!Number.isInteger(hiddenSize) ||
		hiddenSize <= 0 ||
		hiddenSize % 128 !== 0 ||
		!Number.isInteger(intermediateSize) ||
		intermediateSize <= 0 ||
		intermediateSize % 128 !== 0
	) {
		throw new RangeError(`Q3_G64 requires positive integer H (${hiddenSize}) and I (${intermediateSize}) divisible by 128`);
	}
	if (!Number.isInteger(alignment) || alignment < 4 || (alignment & (alignment - 1)) !== 0) {
		throw new RangeError(`alignment (${alignment}) must be a power of two >= 4`);
	}
	const guRows = 2 * intermediateSize;
	const gateUpLo2Bytes = guRows * (hiddenSize / 16) * 4;
	const gateUpHi1Bytes = guRows * (hiddenSize / 32) * 4;
	const gateUpScBytes = guRows * (hiddenSize / 128) * 4;
	const downLo2Bytes = hiddenSize * (intermediateSize / 16) * 4;
	const downHi1Bytes = hiddenSize * (intermediateSize / 32) * 4;
	const downScBytes = hiddenSize * (intermediateSize / 128) * 4;

	const gateUpLo2Offset = 0;
	const gateUpHi1Offset = alignUp(gateUpLo2Offset + gateUpLo2Bytes, alignment);
	const gateUpScOffset = alignUp(gateUpHi1Offset + gateUpHi1Bytes, alignment);
	const downLo2Offset = alignUp(gateUpScOffset + gateUpScBytes, alignment);
	const downHi1Offset = alignUp(downLo2Offset + downLo2Bytes, alignment);
	const downScOffset = alignUp(downHi1Offset + downHi1Bytes, alignment);
	const totalBytes = alignUp(downScOffset + downScBytes, alignment);

	return {
		format: "q3",
		hiddenSize,
		intermediateSize,
		alignment,
		gateUpLo2Offset,
		gateUpLo2Bytes,
		gateUpHi1Offset,
		gateUpHi1Bytes,
		gateUpScOffset,
		gateUpScBytes,
		downLo2Offset,
		downLo2Bytes,
		downHi1Offset,
		downHi1Bytes,
		downScOffset,
		downScBytes,
		totalBytes,
	};
}

/** Pack one Q25_G64 expert's gateUp + down tensors into a single contiguous cold/slab blob. */
export function packQ25ExpertBlob(
	layout: Q25ExpertSlabLayout,
	gateUp: Pick<Q25PackedTensor, "packed" | "scales">,
	down: Pick<Q25PackedTensor, "packed" | "scales">,
): Uint8Array {
	if (gateUp.packed.byteLength !== layout.gateUpPackedBytes || gateUp.scales.byteLength !== layout.gateUpScBytes) {
		throw new RangeError("Q25 gateUp tensor byte lengths do not match slab layout");
	}
	if (down.packed.byteLength !== layout.downPackedBytes || down.scales.byteLength !== layout.downScBytes) {
		throw new RangeError("Q25 down tensor byte lengths do not match slab layout");
	}
	const out = new Uint8Array(layout.totalBytes);
	out.set(new Uint8Array(gateUp.packed.buffer, gateUp.packed.byteOffset, gateUp.packed.byteLength), layout.gateUpPackedOffset);
	out.set(new Uint8Array(gateUp.scales.buffer, gateUp.scales.byteOffset, gateUp.scales.byteLength), layout.gateUpScOffset);
	out.set(new Uint8Array(down.packed.buffer, down.packed.byteOffset, down.packed.byteLength), layout.downPackedOffset);
	out.set(new Uint8Array(down.scales.buffer, down.scales.byteOffset, down.scales.byteLength), layout.downScOffset);
	return out;
}

/** Pack one Q3_G64 expert's gateUp + down (lo2, hi1, scales) tensors into a single contiguous cold/slab blob. */
export function packQ3ExpertBlob(
	layout: Q3ExpertSlabLayout,
	gateUp: { lo2: Uint32Array; hi1: Uint32Array; scales: Uint32Array },
	down: { lo2: Uint32Array; hi1: Uint32Array; scales: Uint32Array },
): Uint8Array {
	if (
		gateUp.lo2.byteLength !== layout.gateUpLo2Bytes ||
		gateUp.hi1.byteLength !== layout.gateUpHi1Bytes ||
		gateUp.scales.byteLength !== layout.gateUpScBytes
	) {
		throw new RangeError("Q3 gateUp tensor byte lengths do not match slab layout");
	}
	if (
		down.lo2.byteLength !== layout.downLo2Bytes ||
		down.hi1.byteLength !== layout.downHi1Bytes ||
		down.scales.byteLength !== layout.downScBytes
	) {
		throw new RangeError("Q3 down tensor byte lengths do not match slab layout");
	}
	const out = new Uint8Array(layout.totalBytes);
	out.set(new Uint8Array(gateUp.lo2.buffer, gateUp.lo2.byteOffset, gateUp.lo2.byteLength), layout.gateUpLo2Offset);
	out.set(new Uint8Array(gateUp.hi1.buffer, gateUp.hi1.byteOffset, gateUp.hi1.byteLength), layout.gateUpHi1Offset);
	out.set(new Uint8Array(gateUp.scales.buffer, gateUp.scales.byteOffset, gateUp.scales.byteLength), layout.gateUpScOffset);
	out.set(new Uint8Array(down.lo2.buffer, down.lo2.byteOffset, down.lo2.byteLength), layout.downLo2Offset);
	out.set(new Uint8Array(down.hi1.buffer, down.hi1.byteOffset, down.hi1.byteLength), layout.downHi1Offset);
	out.set(new Uint8Array(down.scales.buffer, down.scales.byteOffset, down.scales.byteLength), layout.downScOffset);
	return out;
}

/**
 * Default balanced-9.3gib physical-layer precision map:
 * sensitive 8 physical layers (0, 5, 11, 17, 20..23) -> Q3_G64; inner 16 layers -> Q25_G64.
 */
export function balanced93GibLayerFormats(): Stage2ExpertFormat[] {
	const plan = planInklingMixedQuantization("balanced-9.3gib");
	return plan.layers.map((l) => (l.w13Precision === "q25" ? "q25" : "q3"));
}

/**
 * Compute an exact, bounded Stage 2 16 GB laptop GPU buffer plan combining:
 *   - `balanced-9.3gib` mixed Q25_G64 (16 inner layers) + Q3_G64 (8 outer layers)
 *   - Q4 (or Q6) dense weights + embed/lm_head
 *   - 3.5-bit Hadamard KV at `contextTokens`
 *   - Hot Q25 + Q3 expert slab pools strictly within `maxTotalGpuBytes <= 9.5 GiB`.
 */
export function planStage216GbEnvelope(opts: {
	maxTotalGpuBytes?: number;
	contextTokens?: number;
	denseFormat?: MixedDensePrecision;
	scratchAndMiscBytes?: number;
	q3PriorityWeight?: number;
} = {}): Stage2BudgetPlan {
	const maxTotalGpuBytes = opts.maxTotalGpuBytes ?? STAGE2_DEFAULT_GPU_CEILING_BYTES;
	if (!Number.isSafeInteger(maxTotalGpuBytes) || maxTotalGpuBytes <= 0) {
		throw new RangeError(`maxTotalGpuBytes (${maxTotalGpuBytes}) must be a positive safe integer`);
	}
	if (maxTotalGpuBytes > INKLING_EXPERT_CACHE_HARD_CEILING_BYTES) {
		throw new RangeError(
			`maxTotalGpuBytes (${maxTotalGpuBytes}) exceeds hard 9.5 GiB ceiling (${INKLING_EXPERT_CACHE_HARD_CEILING_BYTES})`,
		);
	}
	const contextTokens = opts.contextTokens ?? 32768;
	const denseFormat: MixedDensePrecision = opts.denseFormat ?? "q4";
	const scratchAndMiscBytes = opts.scratchAndMiscBytes ?? 96 * 1024 * 1024; // 96 MiB activations + staging
	const q3PriorityWeight = opts.q3PriorityWeight ?? 1.0;
	if (!Number.isFinite(q3PriorityWeight) || q3PriorityWeight <= 0) {
		throw new RangeError("q3PriorityWeight must be positive and finite");
	}
	if (!Number.isSafeInteger(scratchAndMiscBytes) || scratchAndMiscBytes < 0) {
		throw new RangeError("scratchAndMiscBytes must be a non-negative safe integer");
	}

	const mixed = planInklingMixedQuantization("balanced-9.3gib", {
		embedPrecision: denseFormat,
		unembedPrecision: denseFormat === "q4" ? "q4" : denseFormat,
		attentionPrecision: denseFormat,
	});
	const kvStats = inklingKv35MemoryStats({
		maxGlobalPositions: contextTokens,
		slidingWindowSize: 1024,
		kvHeads: 8,
		globalVisits: 8,
		slidingVisits: 40,
	});
	const q25Layout = computeQ25ExpertSlabLayout(INKLING_H, INKLING_I, 256);
	const q3Layout = computeQ3ExpertSlabLayout(INKLING_H, INKLING_I, 256);

	const q25LayerCount = mixed.layers.filter((l) => l.w13Precision === "q25").length;
	const q3LayerCount = mixed.layers.length - q25LayerCount;
	const q25TotalExperts = q25LayerCount * INKLING_EXPERTS;
	const q3TotalExperts = q3LayerCount * INKLING_EXPERTS;
	const q25AllResidentBytes = q25TotalExperts * q25Layout.totalBytes;
	const q3AllResidentBytes = q3TotalExperts * q3Layout.totalBytes;

	const fixedDenseBytes = mixed.nonExpertBytes.total;
	const kv35Bytes = kvStats.kv35Bytes;
	const q25TableBytes = alignUp(q25TotalExperts * 4, 256);
	const q3TableBytes = alignUp(q3TotalExperts * 4, 256);
	const fixedTotalBytes = fixedDenseBytes + kv35Bytes + scratchAndMiscBytes;
	const availableForExpertsBytes = maxTotalGpuBytes - fixedTotalBytes - q25TableBytes - q3TableBytes;
	if (availableForExpertsBytes < INKLING_TOPK * (q25Layout.totalBytes + q3Layout.totalBytes)) {
		throw new RangeError(
			`Insufficient Stage 2 GPU budget (${maxTotalGpuBytes} B) after fixed dense+KV35+scratch (${fixedTotalBytes} B)`,
		);
	}

	let q25HotSlots: number;
	let q3HotSlots: number;
	const fitsAllExpertsResident = availableForExpertsBytes >= q25AllResidentBytes + q3AllResidentBytes;
	if (fitsAllExpertsResident) {
		q25HotSlots = q25TotalExperts;
		q3HotSlots = q3TotalExperts;
	} else {
		// Split available budget across Q3 outer layers and Q25 inner layers weighted by total expert bytes.
		const q3Share = 1 / (1 + (q25AllResidentBytes / q3AllResidentBytes) / q3PriorityWeight);
		const targetQ3Bytes = Math.min(
			q3AllResidentBytes,
			Math.floor(availableForExpertsBytes * q3Share),
			availableForExpertsBytes - INKLING_TOPK * q25Layout.totalBytes,
		);
		q3HotSlots = Math.max(INKLING_TOPK, Math.min(q3TotalExperts, Math.floor(targetQ3Bytes / q3Layout.totalBytes)));
		const remBytes = availableForExpertsBytes - q3HotSlots * q3Layout.totalBytes;
		q25HotSlots = Math.max(INKLING_TOPK, Math.min(q25TotalExperts, Math.floor(remBytes / q25Layout.totalBytes)));
		if (q25HotSlots === q25TotalExperts) {
			const spareBytes = availableForExpertsBytes - q25HotSlots * q25Layout.totalBytes;
			q3HotSlots = Math.min(q3TotalExperts, Math.max(q3HotSlots, Math.floor(spareBytes / q3Layout.totalBytes)));
		}
	}

	const q25PoolBytes = q25HotSlots * q25Layout.totalBytes + q25TableBytes;
	const q3PoolBytes = q3HotSlots * q3Layout.totalBytes + q3TableBytes;
	const totalAccountedGpuBytes = fixedTotalBytes + q25PoolBytes + q3PoolBytes;

	return {
		maxTotalGpuBytes,
		hardCeilingBytes: INKLING_EXPERT_CACHE_HARD_CEILING_BYTES,
		denseFormat,
		contextTokens,
		fixedDenseBytes,
		kv35Bytes,
		scratchAndMiscBytes,
		fixedTotalBytes,
		availableForExpertsBytes,
		q25LayerCount,
		q3LayerCount,
		q25ExpertBytes: q25Layout.totalBytes,
		q3ExpertBytes: q3Layout.totalBytes,
		q25TotalExperts,
		q3TotalExperts,
		q25AllResidentBytes,
		q3AllResidentBytes,
		q25HotSlots,
		q3HotSlots,
		q25PoolBytes,
		q3PoolBytes,
		totalAccountedGpuBytes,
		overallHotCoverage: (q25HotSlots + q3HotSlots) / (q25TotalExperts + q3TotalExperts),
		q25HotCoverage: q25HotSlots / q25TotalExperts,
		q3HotCoverage: q3HotSlots / q3TotalExperts,
		withinHardCeiling: totalAccountedGpuBytes <= maxTotalGpuBytes && totalAccountedGpuBytes <= INKLING_EXPERT_CACHE_HARD_CEILING_BYTES,
		fitsAllExpertsResident,
	};
}

/**
 * Unified Stage 2 16 GB execution runtime bridging:
 *  - Dual-tier bounded `InklingExpertCache` (Q25_G64 + Q3_G64 slabs backed by OPFS Worker),
 *  - Optional `3.5-bit` Hadamard KV adapter (`createInklingHadamardKv35Adapter`),
 *  - Zero-copy slab-direct execution through the already-landed `Q25_G64` and `Q3_G64` streaming MoE pipelines.
 */
export class InklingStage2EnvelopeRuntime {
	readonly hiddenSize: number;
	readonly intermediateSize: number;
	readonly topK: number;
	readonly numExpertsPerLayer: number;
	readonly q25Layout: Q25ExpertSlabLayout;
	readonly q3Layout: Q3ExpertSlabLayout;
	readonly layerAssignments: readonly Stage2LayerAssignment[];
	readonly q25Cache: InklingExpertCache;
	readonly q3Cache: InklingExpertCache;
	readonly kv35Adapter: InklingKvCacheAdapter | null;
	readonly kv35VisitCaches: readonly InklingKvSlotAllocation[];
	readonly q25Pipelines: Q25StreamingPipelines;
	readonly q3Pipelines: StreamingMoePipelines;
	readonly maxTotalGpuBytes: number;
	readonly fixedDenseBytes: number;
	readonly kv35Bytes: number;
	readonly scratchBytes: number;

	private readonly device: GPUDevice;
	private readonly align: number;
	private readonly zeroIdBuf: GPUBuffer;
	private readonly stridedRouteWeightsBuf: GPUBuffer;
	private readonly midBuf: GPUBuffer;
	private readonly partialOutBuf: GPUBuffer;
	private readonly q25GuUniformBuf: GPUBuffer;
	private readonly q25DnUniformBuf: GPUBuffer;
	private readonly q3GuUniformBuf: GPUBuffer;
	private readonly q3DnUniformBuf: GPUBuffer;
	private readonly reduceUniformBuf: GPUBuffer;
	private readonly q25GuWgX: number;
	private readonly q25DnWgX: number;
	private readonly q3GuWgX: number;
	private readonly q3DnWgX: number;
	private readonly reduceWgX: number;
	private readonly midRouteBytes: number;
	private readonly partialRouteBytes: number;
	private peakAccountedGpuBytes = 0;
	private destroyed = false;
	private visitPending = false;

	constructor(device: GPUDevice, opts: Stage2EnvelopeOptions) {
		this.device = device;
		this.hiddenSize = opts.hiddenSize;
		this.intermediateSize = opts.intermediateSize;
		this.topK = opts.topK;
		this.numExpertsPerLayer = opts.numExpertsPerLayer;
		this.align = Math.max(256, device.limits.minStorageBufferOffsetAlignment ?? 256);

		if (
			!Number.isInteger(this.hiddenSize) ||
			this.hiddenSize <= 0 ||
			this.hiddenSize % 128 !== 0 ||
			!Number.isInteger(this.intermediateSize) ||
			this.intermediateSize <= 0 ||
			this.intermediateSize % 128 !== 0
		) {
			throw new RangeError(`Stage 2 requires positive integer H (${this.hiddenSize}) and I (${this.intermediateSize}) divisible by 128`);
		}
		if (!Number.isInteger(this.topK) || this.topK < 1) {
			throw new RangeError(`Stage 2 requires integer topK >= 1 (got ${this.topK})`);
		}
		if (!Number.isInteger(this.numExpertsPerLayer) || this.numExpertsPerLayer < this.topK) {
			throw new RangeError(`Stage 2 requires integer numExpertsPerLayer (${this.numExpertsPerLayer}) >= topK (${this.topK})`);
		}
		if ((this.hiddenSize * 4) % this.align !== 0 || (this.intermediateSize * 4) % this.align !== 0) {
			throw new RangeError(
				`Zero-copy slab-direct execution requires H*4 (${this.hiddenSize * 4}) and I*4 (${this.intermediateSize * 4}) divisible by storage offset alignment (${this.align})`,
			);
		}
		if (opts.layerFormats.length < 2) {
			throw new RangeError("Stage 2 mixed envelope requires at least 2 layers (1 Q25 + 1 Q3)");
		}

		let q25Layers = 0;
		let q3Layers = 0;
		const assignments: Stage2LayerAssignment[] = [];
		for (let p = 0; p < opts.layerFormats.length; p++) {
			const fmt = opts.layerFormats[p]!;
			if (fmt === "q25") {
				assignments.push({ physicalLayer: p, format: "q25", tierLayer: q25Layers++ });
			} else if (fmt === "q3") {
				assignments.push({ physicalLayer: p, format: "q3", tierLayer: q3Layers++ });
			} else {
				throw new RangeError(`Unsupported Stage 2 layer format at layer ${p}: ${String(fmt)}`);
			}
		}
		if (q25Layers === 0 || q3Layers === 0) {
			throw new RangeError("Stage 2 mixed envelope requires both Q25 and Q3 layers");
		}
		this.layerAssignments = assignments;

		this.q25Layout = computeQ25ExpertSlabLayout(this.hiddenSize, this.intermediateSize, this.align);
		this.q3Layout = computeQ3ExpertSlabLayout(this.hiddenSize, this.intermediateSize, this.align);

		this.maxTotalGpuBytes = opts.maxTotalGpuBytes ?? STAGE2_DEFAULT_GPU_CEILING_BYTES;
		if (!Number.isSafeInteger(this.maxTotalGpuBytes) || this.maxTotalGpuBytes < 256 ||
			this.maxTotalGpuBytes > INKLING_EXPERT_CACHE_HARD_CEILING_BYTES) {
			throw new RangeError(
				`maxTotalGpuBytes (${this.maxTotalGpuBytes}) exceeds hard 9.5 GiB ceiling (${INKLING_EXPERT_CACHE_HARD_CEILING_BYTES})`,
			);
		}
		this.fixedDenseBytes = opts.fixedDenseBytes ?? 0;
		if (!Number.isSafeInteger(this.fixedDenseBytes) || this.fixedDenseBytes < 0) {
			throw new RangeError("fixedDenseBytes must be a non-negative safe integer");
		}

		this.midRouteBytes = this.intermediateSize * 4;
		this.partialRouteBytes = this.hiddenSize * 4;
		const midTotalBytes = this.topK * this.midRouteBytes;
		const partialTotalBytes = this.topK * this.partialRouteBytes;
		const stridedWtsBytes = this.topK * this.align;
		this.scratchBytes = 16 + stridedWtsBytes + midTotalBytes + partialTotalBytes + VISIT_UNIFORM_BYTES;
		const kvExpected = opts.kv35?.visitPositions.reduce((sum, positions) => sum + kvBytesKv35(positions, opts.kv35!.numKvHeads), 0) ?? 0;
		for (const slots of [opts.q25HotSlots, opts.q3HotSlots]) {
			if (!Number.isSafeInteger(slots) || slots < this.topK) {
				throw new RangeError("Each expert cache must have at least topK slots");
			}
		}
		const q25PoolEst = opts.q25HotSlots * this.q25Layout.totalBytes + alignUp(q25Layers * this.numExpertsPerLayer * 4, 256);
		const q3PoolEst = opts.q3HotSlots * this.q3Layout.totalBytes + alignUp(q3Layers * this.numExpertsPerLayer * 4, 256);
		const totalEst = this.fixedDenseBytes + kvExpected + this.scratchBytes + q25PoolEst + q3PoolEst;
		if (totalEst > this.maxTotalGpuBytes) {
			throw new RangeError(`Stage 2 combined GPU footprint (${totalEst} B) exceeds maxTotalGpuBytes (${this.maxTotalGpuBytes} B)`);
		}

		// Optional 3.5-bit Hadamard KV adapter + per-visit caches
		const kvVisitCaches: InklingKvSlotAllocation[] = [];
		if (opts.kv35) {
			if (
				!Number.isInteger(opts.kv35.numAttentionHeads) ||
				opts.kv35.numAttentionHeads < 1 ||
				!Number.isInteger(opts.kv35.numKvHeads) ||
				opts.kv35.numKvHeads < 1 ||
				opts.kv35.numAttentionHeads % opts.kv35.numKvHeads !== 0
			) {
				throw new RangeError(
					`Stage 2 kv35 requires positive integer numAttentionHeads (${opts.kv35.numAttentionHeads}) divisible by numKvHeads (${opts.kv35.numKvHeads})`,
				);
			}
			const group = opts.kv35.numAttentionHeads / opts.kv35.numKvHeads;
			this.kv35Adapter = createInklingHadamardKv35Adapter(device, {
				group,
				useSubgroups: !opts.forceWorkgroupFallback && device.features.has("subgroups"),
			});
			let kvSum = 0;
			try {
				for (let v = 0; v < opts.kv35.visitPositions.length; v++) {
					const alloc = this.kv35Adapter.allocateVisitCache(
						opts.kv35.visitPositions[v]!,
						opts.kv35.numKvHeads,
						`stage2_kv35_v${v}`,
					);
					kvVisitCaches.push(alloc);
					kvSum += alloc.byteLength;
				}
			} catch (err) {
				for (const a of kvVisitCaches) a.destroy();
				throw err;
			}
			this.kv35VisitCaches = kvVisitCaches;
			this.kv35Bytes = kvSum;
		} else {
			this.kv35Adapter = null;
			this.kv35VisitCaches = [];
			this.kv35Bytes = 0;
		}

		const owned: Array<{ destroy(): void }> = [...this.kv35VisitCaches];
		const makeBuffer = (desc: GPUBufferDescriptor): GPUBuffer => {
			const buffer = device.createBuffer(desc);
			owned.push(buffer);
			return buffer;
		};
		try {
			this.zeroIdBuf = makeBuffer({
				size: 16,
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
			});
			device.queue.writeBuffer(this.zeroIdBuf, 0, toOwnedArrayBuffer(new Uint32Array([0, 0, 0, 0])));

			this.stridedRouteWeightsBuf = makeBuffer({
				size: stridedWtsBytes,
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
			});
			this.midBuf = makeBuffer({
				size: midTotalBytes,
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
			});
			this.partialOutBuf = makeBuffer({
				size: partialTotalBytes,
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
			});

			// Create Q25 & Q3 bounded caches; each enforces its share plus all peer/fixed allocations.
			this.q25Cache = new InklingExpertCache(device, {
				numLayers: q25Layers,
				numExpertsPerLayer: this.numExpertsPerLayer,
				expertByteLength: this.q25Layout.totalBytes,
				slotCount: opts.q25HotSlots,
				coldStore: opts.q25ColdStore,
				fixedResidentBytes: this.fixedDenseBytes + this.kv35Bytes + this.scratchBytes + q3PoolEst,
				maxTotalGpuBytes: this.maxTotalGpuBytes,
				maxSlabBytes: opts.maxSlabBytes,
				policy: opts.policy ?? "hybrid",
				minPinCapacity: this.topK,
				maxInFlightPrefetches: opts.maxInFlightPrefetches ?? 8,
			});
			owned.push(this.q25Cache);
			this.q3Cache = new InklingExpertCache(device, {
				numLayers: q3Layers,
				numExpertsPerLayer: this.numExpertsPerLayer,
				expertByteLength: this.q3Layout.totalBytes,
				slotCount: opts.q3HotSlots,
				coldStore: opts.q3ColdStore,
				fixedResidentBytes: this.fixedDenseBytes + this.kv35Bytes + this.scratchBytes + this.q25Cache.poolAllocatedBytes,
				maxTotalGpuBytes: this.maxTotalGpuBytes,
				maxSlabBytes: opts.maxSlabBytes,
				policy: opts.policy ?? "hybrid",
				minPinCapacity: this.topK,
				maxInFlightPrefetches: opts.maxInFlightPrefetches ?? 8,
				});
			owned.push(this.q3Cache);

			// Create already-landed Q25 & Q3 streaming MoE pipelines
			this.q25Pipelines = createQ25StreamingPipelines(device, {
				forceWorkgroupFallback: opts.forceWorkgroupFallback,
				...opts.q25PipelineOptions,
			});
			this.q3Pipelines = createStreamingMoePipelines(device, {
				forceWorkgroupFallback: opts.forceWorkgroupFallback,
			});

			const mkUniform = (ab: ArrayBuffer): GPUBuffer => {
				const b = makeBuffer({ size: Math.max(16, ab.byteLength), usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
				device.queue.writeBuffer(b, 0, ab);
				return b;
			};

			const q25GuDisp = q25StreamingDispatch(this.q25Pipelines.gateUpSpec, this.intermediateSize, this.hiddenSize, 1);
			const q25DnDisp = q25StreamingDispatch(this.q25Pipelines.downSpec, this.hiddenSize, this.intermediateSize, 1);
			this.q25GuUniformBuf = mkUniform(q25GuDisp.uniform);
			this.q25DnUniformBuf = mkUniform(q25DnDisp.uniform);
			this.q25GuWgX = q25GuDisp.wgX;
			this.q25DnWgX = q25DnDisp.wgX;

			const q3GuDisp = streamingMoeDispatch(this.q3Pipelines.q3GateUpSpec, this.intermediateSize, this.hiddenSize, 1);
			const q3DnDisp = streamingMoeDispatch(this.q3Pipelines.q3DownSpec, this.hiddenSize, this.intermediateSize, 1);
			this.q3GuUniformBuf = mkUniform(q3GuDisp.uniform);
			this.q3DnUniformBuf = mkUniform(q3DnDisp.uniform);
			this.q3GuWgX = q3GuDisp.wgX;
			this.q3DnWgX = q3DnDisp.wgX;

			this.reduceUniformBuf = mkUniform(streamingReduceUniform(this.hiddenSize, this.topK));
			this.reduceWgX = Math.ceil(this.hiddenSize / 64);

			this.peakAccountedGpuBytes = this.currentAccountedGpuBytes();
		} catch (err) {
			for (const item of owned.reverse()) item.destroy();
			throw err;
		}
	}

	private currentAccountedGpuBytes(): number {
		return (
			this.fixedDenseBytes +
			this.kv35Bytes +
			this.scratchBytes +
			this.q25Cache.poolAllocatedBytes +
			this.q3Cache.poolAllocatedBytes
		);
	}

	/** Schedule DSpark / router lookahead OPFS prefetches for upcoming physical layers. */
	prefetchLookahead(predictions: readonly { physicalLayer: number; expertId: number; priority?: number }[]): number {
		if (this.destroyed) throw new Error("InklingStage2EnvelopeRuntime destroyed");
		const q25Preds: ExpertPrefetchPrediction[] = [];
		const q3Preds: ExpertPrefetchPrediction[] = [];
		for (const p of predictions) {
			const assign = this.layerAssignments[p.physicalLayer];
			if (!assign) throw new RangeError(`Invalid physicalLayer: ${p.physicalLayer}`);
			if (assign.format === "q25") {
				q25Preds.push({ layer: assign.tierLayer, expertId: p.expertId, priority: p.priority });
			} else {
				q3Preds.push({ layer: assign.tierLayer, expertId: p.expertId, priority: p.priority });
			}
		}
		let scheduled = 0;
		if (q25Preds.length > 0) scheduled += this.q25Cache.prefetchLookahead(q25Preds);
		if (q3Preds.length > 0) scheduled += this.q3Cache.prefetchLookahead(q3Preds);
		return scheduled;
	}

	/** Wait for all in-flight OPFS prefetch uploads across both Q25 and Q3 tiers. */
	async flushPrefetches(): Promise<void> {
		await Promise.all([this.q25Cache.drainPrefetches(), this.q3Cache.drainPrefetches()]);
	}

	/**
	 * Acquire & pin `topK` experts for `physicalLayer` in the appropriate tier cache (Q25 or Q3),
	 * execute zero-copy slab-direct `gateUp -> down -> reduceTopK` into `outBuf` (`H * 4` bytes),
	 * and return the pinned lease. Submit the encoder and release its lease before encoding another visit.
	 * Route weights and intermediate buffers are shared by all visits.
	 */
	async acquireAndEncodeVisit(
		physicalLayer: number,
		expertIds: readonly number[],
		routeWeights: Float32Array,
		xBuf: GPUBuffer,
		outBuf: GPUBuffer,
		encoder: GPUCommandEncoder,
	): Promise<{ lease: ExpertStepLease; stats: Stage2VisitStats }> {
		if (this.destroyed) throw new Error("InklingStage2EnvelopeRuntime destroyed");
		const assign = this.layerAssignments[physicalLayer];
		if (!assign) throw new RangeError(`Invalid physicalLayer: ${physicalLayer}`);
		if (expertIds.length !== this.topK || routeWeights.length !== this.topK) {
			throw new RangeError(`Expected topK=${this.topK} expertIds and routeWeights`);
		}

		const cache = assign.format === "q25" ? this.q25Cache : this.q3Cache;
		if (this.visitPending) throw new Error("Submit and release the previous Stage 2 visit before encoding another");
		this.visitPending = true;
		let pinnedLease: ExpertStepLease | undefined;
		try {
			// Snapshot weights before the cold read, with a legal 256B storage offset for each route.
			const strideU32 = this.align / 4;
			const paddedWts = new Float32Array(this.topK * strideU32);
			for (let k = 0; k < this.topK; k++) paddedWts[k * strideU32] = routeWeights[k]!;
			const lease = await cache.acquireExperts(assign.tierLayer, expertIds);
			pinnedLease = lease;
			if (this.destroyed) throw new Error("InklingStage2EnvelopeRuntime destroyed");
			this.device.queue.writeBuffer(this.stridedRouteWeightsBuf, 0, paddedWts.buffer);

			const pass = encoder.beginComputePass({ label: `stage2_${assign.format}_L${physicalLayer}` });
			try {
			if (assign.format === "q25") {
				const lay = this.q25Layout;
				pass.setPipeline(this.q25Pipelines.gateUp);
				for (let k = 0; k < this.topK; k++) {
					const b = lease.bindings[k]!;
					pass.setBindGroup(
						0,
						this.device.createBindGroup({
							layout: this.q25Pipelines.gateUp.getBindGroupLayout(0),
							entries: [
								{ binding: 0, resource: { buffer: b.buffer, offset: b.offset + lay.gateUpPackedOffset, size: lay.gateUpPackedBytes } },
								{ binding: 1, resource: { buffer: b.buffer, offset: b.offset + lay.gateUpScOffset, size: lay.gateUpScBytes } },
								{ binding: 2, resource: { buffer: xBuf } },
								{ binding: 3, resource: { buffer: this.midBuf, offset: k * this.midRouteBytes, size: this.midRouteBytes } },
								{ binding: 4, resource: { buffer: this.q25GuUniformBuf } },
								{ binding: 5, resource: { buffer: this.zeroIdBuf } },
							],
						}),
					);
					pass.dispatchWorkgroups(this.q25GuWgX, 1, 1);
				}
				pass.setPipeline(this.q25Pipelines.down);
				for (let k = 0; k < this.topK; k++) {
					const b = lease.bindings[k]!;
					pass.setBindGroup(
						0,
						this.device.createBindGroup({
							layout: this.q25Pipelines.down.getBindGroupLayout(0),
							entries: [
								{ binding: 0, resource: { buffer: b.buffer, offset: b.offset + lay.downPackedOffset, size: lay.downPackedBytes } },
								{ binding: 1, resource: { buffer: b.buffer, offset: b.offset + lay.downScOffset, size: lay.downScBytes } },
								{ binding: 2, resource: { buffer: this.midBuf, offset: k * this.midRouteBytes, size: this.midRouteBytes } },
								{ binding: 3, resource: { buffer: this.partialOutBuf, offset: k * this.partialRouteBytes, size: this.partialRouteBytes } },
								{ binding: 4, resource: { buffer: this.q25DnUniformBuf } },
								{ binding: 5, resource: { buffer: this.zeroIdBuf } },
								{ binding: 6, resource: { buffer: this.stridedRouteWeightsBuf, offset: k * this.align, size: 16 } },
							],
						}),
					);
					pass.dispatchWorkgroups(this.q25DnWgX, 1, 1);
				}
			} else {
				const lay = this.q3Layout;
				pass.setPipeline(this.q3Pipelines.q3GateUp);
				for (let k = 0; k < this.topK; k++) {
					const b = lease.bindings[k]!;
					pass.setBindGroup(
						0,
						this.device.createBindGroup({
							layout: this.q3Pipelines.q3GateUp.getBindGroupLayout(0),
							entries: [
								{ binding: 0, resource: { buffer: b.buffer, offset: b.offset + lay.gateUpLo2Offset, size: lay.gateUpLo2Bytes } },
								{ binding: 1, resource: { buffer: b.buffer, offset: b.offset + lay.gateUpHi1Offset, size: lay.gateUpHi1Bytes } },
								{ binding: 2, resource: { buffer: b.buffer, offset: b.offset + lay.gateUpScOffset, size: lay.gateUpScBytes } },
								{ binding: 3, resource: { buffer: xBuf } },
								{ binding: 4, resource: { buffer: this.midBuf, offset: k * this.midRouteBytes, size: this.midRouteBytes } },
								{ binding: 5, resource: { buffer: this.q3GuUniformBuf } },
								{ binding: 6, resource: { buffer: this.zeroIdBuf } },
							],
						}),
					);
					pass.dispatchWorkgroups(this.q3GuWgX, 1, 1);
				}
				pass.setPipeline(this.q3Pipelines.q3Down);
				for (let k = 0; k < this.topK; k++) {
					const b = lease.bindings[k]!;
					pass.setBindGroup(
						0,
						this.device.createBindGroup({
							layout: this.q3Pipelines.q3Down.getBindGroupLayout(0),
							entries: [
								{ binding: 0, resource: { buffer: b.buffer, offset: b.offset + lay.downLo2Offset, size: lay.downLo2Bytes } },
								{ binding: 1, resource: { buffer: b.buffer, offset: b.offset + lay.downHi1Offset, size: lay.downHi1Bytes } },
								{ binding: 2, resource: { buffer: b.buffer, offset: b.offset + lay.downScOffset, size: lay.downScBytes } },
								{ binding: 3, resource: { buffer: this.midBuf, offset: k * this.midRouteBytes, size: this.midRouteBytes } },
								{ binding: 4, resource: { buffer: this.partialOutBuf, offset: k * this.partialRouteBytes, size: this.partialRouteBytes } },
								{ binding: 5, resource: { buffer: this.q3DnUniformBuf } },
								{ binding: 6, resource: { buffer: this.zeroIdBuf } },
								{ binding: 7, resource: { buffer: this.stridedRouteWeightsBuf, offset: k * this.align, size: 16 } },
							],
						}),
					);
					pass.dispatchWorkgroups(this.q3DnWgX, 1, 1);
				}
			}

			// Reduce topK route partials -> outBuf[H]
			pass.setPipeline(this.q3Pipelines.reduceTopK);
			pass.setBindGroup(
				0,
				this.device.createBindGroup({
					layout: this.q3Pipelines.reduceTopK.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: this.reduceUniformBuf } },
						{ binding: 1, resource: { buffer: this.partialOutBuf } },
						{ binding: 2, resource: { buffer: outBuf } },
					],
				}),
			);
			pass.dispatchWorkgroups(this.reduceWgX, 1, 1);
			} finally {
				pass.end();
			}

			this.peakAccountedGpuBytes = Math.max(this.peakAccountedGpuBytes, this.currentAccountedGpuBytes());

			let released = false;
			return {
				lease: { ...lease, release: () => {
					if (released) return;
					released = true;
					try { lease.release(); } finally { this.visitPending = false; }
				} },
				stats: {
					physicalLayer,
					format: assign.format,
					gpuHits: lease.gpuHits,
					prefetchHits: lease.prefetchHits,
					coldMisses: lease.coldMisses,
					acquireStallMs: lease.stallMs,
					usedZeroCopySlabDirect: true,
				},
			};
		} catch (error) {
			try { pinnedLease?.release(); } finally { this.visitPending = false; }
			throw error;
		}
	}

	telemetry(): Stage2EnvelopeTelemetry {
		const q25 = this.q25Cache.telemetry();
		const q3 = this.q3Cache.telemetry();
		const totalReqs = q25.totalRequests + q3.totalRequests;
		const hotHits = q25.gpuHits + q3.gpuHits;
		const effHits = hotHits + q25.prefetchHits + q25.prefetchCoalesced + q3.prefetchHits + q3.prefetchCoalesced;
		const totalAccountedGpuBytes = this.currentAccountedGpuBytes();
		this.peakAccountedGpuBytes = Math.max(this.peakAccountedGpuBytes, totalAccountedGpuBytes);
		return {
			maxTotalGpuBytes: this.maxTotalGpuBytes,
			hardCeilingBytes: INKLING_EXPERT_CACHE_HARD_CEILING_BYTES,
			fixedDenseBytes: this.fixedDenseBytes,
			kv35Bytes: this.kv35Bytes,
			scratchBytes: this.scratchBytes,
			q25PoolBytes: q25.poolAllocatedBytes,
			q3PoolBytes: q3.poolAllocatedBytes,
			totalAccountedGpuBytes,
			peakAccountedGpuBytes: this.peakAccountedGpuBytes,
			withinHardCeiling:
				this.peakAccountedGpuBytes <= this.maxTotalGpuBytes &&
				this.peakAccountedGpuBytes <= INKLING_EXPERT_CACHE_HARD_CEILING_BYTES,
			q25,
			q3,
			combinedEffectiveHitRate: totalReqs > 0 ? effHits / totalReqs : 1,
			combinedGpuHotHitRate: totalReqs > 0 ? hotHits / totalReqs : 1,
			combinedTotalStallMs: q25.totalStallMs + q3.totalStallMs,
			kv35Allocated: this.kv35Adapter !== null,
		};
	}

	destroy(): void {
		if (this.destroyed) return;
		this.destroyed = true;
		this.q25Cache.destroy();
		this.q3Cache.destroy();
		for (const a of this.kv35VisitCaches) a.destroy();
		this.zeroIdBuf.destroy();
		this.stridedRouteWeightsBuf.destroy();
		this.midBuf.destroy();
		this.partialOutBuf.destroy();
		this.q25GuUniformBuf.destroy();
		this.q25DnUniformBuf.destroy();
		this.q3GuUniformBuf.destroy();
		this.q3DnUniformBuf.destroy();
		this.reduceUniformBuf.destroy();
	}
}
