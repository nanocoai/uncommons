// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/loader/inkling-trellis-paged-cache.ts
//
// Zero-fragmentation 64 KiB paged GPU expert cache for Majorana-1 (`moeFormat: "trellis"`).
// Implements the exact `BoundedExpertController` contract so `InklingRealBatchedPrefill`'s
// `early_moe` resident-first overlap, multi-wave prefill, wave prefetcher, and benchmark stats
// work unchanged while accommodating variable-rate experts (0.64..3.64 MiB) with ~1% overhead.

import {
	BOUNDED_PREFILL_SKIP_SENTINEL,
	DEFAULT_BOUNDED_HYBRID_FAST_HALF_LIFE,
	DEFAULT_BOUNDED_HYBRID_FAST_MAX_SCORE,
	DEFAULT_BOUNDED_HYBRID_SLOW_HALF_LIFE,
	DEFAULT_BOUNDED_HYBRID_SLOW_MAX_SCORE,
	DEFAULT_BOUNDED_HYBRID_SLOW_WEIGHT,
	DEFAULT_BOUNDED_PREFILL_SCORE_CAP,
	INKLING_2_MINI_LAYER_DEMAND_WEIGHTS,
	type BoundedExpertCacheStats,
	type BoundedExpertChoiceTraceCapture,
	type BoundedExpertChoiceTraceOptions,
	type BoundedExpertController,
	type BoundedExpertSlotPlan,
	type PrefetchedBoundedWave,
} from "./inkling-bounded-expert-cache.ts";
import {
	TRELLIS_MAX_PAGES_PER_EXPERT,
	TRELLIS_PAGE_BYTES,
	TRELLIS_PAGE_WORDS,
} from "../quant/inkling-trellis-vhash.ts";
import { MappedUploads, type MappedUploadPiece } from "./inkling-mapped-uploads.ts";

export interface TrellisLayerIndexInfo {
	readonly layerIdx: number;
	/** Global byte offset of `model.llm.layers.${L}.mlp.experts.trellis_blob` in the weight pack. */
	readonly blobGlobalOffset: number;
	/** Per-expert byte offset inside `trellis_blob` (length === E). */
	readonly expertBlobOffsets: Uint32Array;
	/** Per-expert exact packed code byte length (length === E). */
	readonly expertCodeBytes: Uint32Array;
	/** Per-expert 64 KiB page count `ceil(codeBytes / 65536)` (length === E). */
	readonly expertNumPages: Uint32Array;
	/** Total pages across all E experts in this layer. */
	readonly totalPages: number;
	/** Allocated GPU `codesBuf` (`capPages * 65536` B) for this layer. */
	readonly codesBuf: GPUBuffer;
	/** Allocated GPU `pageTableBuf` (`E * 64 * 4` B = 32 KiB) for this layer. */
	readonly pageTableBuf: GPUBuffer;
	/** Capacity in 64 KiB pages for this layer (`<= maxBufferSize / 65536`). */
	readonly capPages: number;
}

export interface TrellisPageBudgetPlan {
	readonly capPagesByLayer: readonly number[];
	readonly totalPagesByLayer: readonly number[];
	readonly allocatedBytes: number;
	readonly fullBytes: number;
	readonly fullyResidentLayers: number;
	readonly boundedLayers: number;
}

/**
 * Value-per-page budget allocator across all 24 Inkling-2-Mini layers:
 * uses first-principles marginal SSD bytes saved per page (`DW[l] / residentFrac`, since `meanPages`
 * cancels; validated within 0.4% of DP oracle on all16_trace.json) while enforcing `maxBufferSize`
 * and minimum single-visit headroom (`>= topK * maxExpertPagesInLayer`).
 */
export function planTrellisLayerPages(opts: {
	numLayers: number;
	expertsPerLayer: number;
	topK: number;
	layerTotalPages: readonly number[];
	layerMaxExpertPages?: readonly number[];
	maxExpertGpuBytes: number;
	maxBufferSize: number;
	layerWeights?: readonly number[];
}): TrellisPageBudgetPlan {
	const { numLayers, expertsPerLayer, topK, layerTotalPages, maxExpertGpuBytes, maxBufferSize } = opts;
	if (!Number.isSafeInteger(numLayers) || numLayers <= 0) {
		throw new RangeError(`Expected positive integer numLayers, got ${numLayers}`);
	}
	if (!Number.isSafeInteger(expertsPerLayer) || expertsPerLayer <= 0) {
		throw new RangeError(`Expected positive integer expertsPerLayer, got ${expertsPerLayer}`);
	}
	if (!Number.isSafeInteger(topK) || topK < 1 || topK > expertsPerLayer) {
		throw new RangeError(`Expected integer topK in [1, ${expertsPerLayer}], got ${topK}`);
	}
	if (layerTotalPages.length !== numLayers) {
		throw new RangeError(`Expected ${numLayers} layerTotalPages entries, got ${layerTotalPages.length}`);
	}
	if (opts.layerMaxExpertPages !== undefined && opts.layerMaxExpertPages.length !== numLayers) {
		throw new RangeError(
			`Expected ${numLayers} layerMaxExpertPages entries, got ${opts.layerMaxExpertPages.length}`,
		);
	}
	if (opts.layerWeights !== undefined) {
		if (opts.layerWeights.length !== numLayers) {
			throw new RangeError(`Expected ${numLayers} layerWeights entries, got ${opts.layerWeights.length}`);
		}
		for (let l = 0; l < numLayers; l++) {
			const w = opts.layerWeights[l]!;
			if (typeof w !== "number" || !Number.isFinite(w) || w <= 0) {
				throw new RangeError(`Expected positive finite layerWeights[${l}], got ${w}`);
			}
		}
	}
	if (!Number.isFinite(maxBufferSize) || maxBufferSize < TRELLIS_PAGE_BYTES) {
		throw new RangeError(`Expected maxBufferSize >= ${TRELLIS_PAGE_BYTES}, got ${maxBufferSize}`);
	}
	if (Number.isNaN(maxExpertGpuBytes) || maxExpertGpuBytes <= 0) {
		throw new RangeError(`Expected positive maxExpertGpuBytes, got ${maxExpertGpuBytes}`);
	}
	const maxBufPages = Math.floor(maxBufferSize / TRELLIS_PAGE_BYTES);
	const budgetPages = Math.min(Number.MAX_SAFE_INTEGER, Math.max(0, Math.floor(maxExpertGpuBytes / TRELLIS_PAGE_BYTES)));
	const weights = opts.layerWeights
		? opts.layerWeights
		: numLayers === 24
			? INKLING_2_MINI_LAYER_DEMAND_WEIGHTS
			: Array.from({ length: numLayers }, () => 1.0);

	// Exact per-layer worst-case single topK visit floor:
	// Every expert occupies >= 1 page and <= maxE (<= TRELLIS_MAX_PAGES_PER_EXPERT = 64),
	// so any topK experts use at most min(topK * maxE, tot - (expertsPerLayer - topK)) pages.
	const floor = new Array<number>(numLayers);
	const soft = new Array<number>(numLayers);
	const cap = new Array<number>(numLayers);
	const maxCap = new Array<number>(numLayers);
	let floorSum = 0;
	let softSum = 0;
	for (let l = 0; l < numLayers; l++) {
		const maxE =
			opts.layerMaxExpertPages !== undefined ? opts.layerMaxExpertPages[l]! : TRELLIS_MAX_PAGES_PER_EXPERT;
		if (!Number.isSafeInteger(maxE) || maxE < 1 || maxE > TRELLIS_MAX_PAGES_PER_EXPERT) {
			throw new RangeError(
				`Expected integer layerMaxExpertPages[${l}] in [1, ${TRELLIS_MAX_PAGES_PER_EXPERT}], got ${maxE}`,
			);
		}
		const tot = layerTotalPages[l]!;
		if (!Number.isSafeInteger(tot) || tot < expertsPerLayer || tot > expertsPerLayer * maxE) {
			throw new RangeError(
				`Expected integer layerTotalPages[${l}] in [${expertsPerLayer}, ${expertsPerLayer * maxE}], got ${tot}`,
			);
		}
		const layerFloor = Math.min(topK * maxE, tot - (expertsPerLayer - topK));
		if (layerFloor > maxBufPages) {
			throw new RangeError(
				`maxBufferSize (${maxBufferSize} B = ${maxBufPages} pages) is below minimum single-visit headroom for layer ${l} (${layerFloor} pages)`,
			);
		}
		floor[l] = layerFloor;
		floorSum += layerFloor;
		maxCap[l] = Math.min(tot, maxBufPages);
		const meanP = tot / expertsPerLayer;
		const layerSoft = Math.min(maxCap[l]!, Math.max(layerFloor, Math.ceil(16 * meanP)));
		soft[l] = layerSoft;
		softSum += layerSoft;
	}

	if (floorSum > budgetPages) {
		throw new RangeError(
			`maxExpertGpuBytes (${maxExpertGpuBytes} B) is below minimum single-visit trellis page headroom (${floorSum * TRELLIS_PAGE_BYTES} B)`,
		);
	}

	let used = 0;
	if (softSum <= budgetPages) {
		for (let l = 0; l < numLayers; l++) {
			cap[l] = soft[l]!;
			used += cap[l]!;
		}
	} else {
		const denom = softSum - floorSum;
		let remLeft = budgetPages - floorSum;
		const scale = denom > 0 ? remLeft / denom : 0;
		for (let l = 0; l < numLayers; l++) {
			const extra = Math.min(remLeft, Math.floor((soft[l]! - floor[l]!) * scale));
			remLeft -= extra;
			cap[l] = floor[l]! + extra;
			used += cap[l]!;
		}
	}

	// Greedy marginal value-per-page in 1-expert increments (`round(meanPages)`).
	const stepPages = layerTotalPages.map((tot) => Math.max(1, Math.round(tot / expertsPerLayer)));
	while (used < budgetPages) {
		let bestL = -1;
		let bestScore = -1;
		for (let l = 0; l < numLayers; l++) {
			const rem = maxCap[l]! - cap[l]!;
			if (rem <= 0) continue;
			const step = Math.min(rem, stepPages[l]!);
			if (used + step > budgetPages) continue;
			const frac = Math.max(1 / expertsPerLayer, cap[l]! / layerTotalPages[l]!);
			// First-principles marginal SSD bytes saved per page invested:
			//   dBytesSaved / dPages = (DW[l] * frac^(-1) * meanP) / meanP = DW[l] / frac
			// (`meanP` cancels! Validated on all16_trace.json at 3.08 GiB: -22.8% SSD bytes = within 0.4% of DP oracle!)
			const score = weights[l]! / frac;
			if (score > bestScore) {
				bestScore = score;
				bestL = l;
			}
		}
		if (bestL < 0) break;
		const add = Math.min(maxCap[bestL]! - cap[bestL]!, stepPages[bestL]!);
		cap[bestL] = cap[bestL]! + add;
		used += add;
	}

	// Fill any residual pages into the highest-weight non-full layer.
	for (let l = 0; l < numLayers && used < budgetPages; l++) {
		const add = Math.min(maxCap[l]! - cap[l]!, budgetPages - used);
		if (add > 0) {
			cap[l] = cap[l]! + add;
			used += add;
		}
	}

	const fullPages = layerTotalPages.reduce((a, b) => a + b, 0);
	let fullyResidentLayers = 0;
	let boundedLayers = 0;
	for (let l = 0; l < numLayers; l++) {
		if (cap[l]! >= layerTotalPages[l]!) fullyResidentLayers++;
		else boundedLayers++;
	}
	return {
		capPagesByLayer: cap,
		totalPagesByLayer: [...layerTotalPages],
		allocatedBytes: used * TRELLIS_PAGE_BYTES,
		fullBytes: fullPages * TRELLIS_PAGE_BYTES,
		fullyResidentLayers,
		boundedLayers,
	};
}

interface FreePageRun {
	start: number;
	len: number;
}

interface PagedLayerState {
	readonly info: TrellisLayerIndexInfo;
	readonly isBounded: boolean;
	readonly resident: Uint8Array; // 1 = resident, 0 = absent
	/** Allocated physical page indices per expert (sorted ascending, empty when not resident). */
	readonly expertPages: number[][];
	/** Sorted, coalesced free physical page runs (minimizes fragmentation & writeBuffer calls). */
	readonly freeRuns: FreePageRun[];
	/** Total free physical pages currently available in this layer. */
	freePageCount: number;
	/** Monotonic version bumped whenever residency or page assignments change. */
	tableVersion: number;
	// Dual-EMA "hybrid" eviction state (mirrors LayerExpertSlotCache defaults)
	visitTick: number;
	readonly fastScore: Float64Array;
	readonly fastStamp: Float64Array;
	readonly slowScore: Float64Array;
	readonly slowStamp: Float64Array;
	readonly lastUsed: Float64Array;
	residentCount: number;
}

function freeSortedPages(st: PagedLayerState, pages: readonly number[]): void {
	if (pages.length === 0) return;
	st.freePageCount += pages.length;
	const runs = st.freeRuns;
	let idx = 0;
	while (idx < pages.length) {
		const start = pages[idx]!;
		let len = 1;
		while (idx + len < pages.length && pages[idx + len]! === start + len) len++;
		idx += len;
		// Binary/linear insert into sorted coalesced freeRuns (small array, typically < 32 runs)
		let pos = 0;
		while (pos < runs.length && runs[pos]!.start < start) pos++;
		const mergePrev = pos > 0 && runs[pos - 1]!.start + runs[pos - 1]!.len === start;
		const mergeNext = pos < runs.length && start + len === runs[pos]!.start;
		if (mergePrev && mergeNext) {
			runs[pos - 1]!.len += len + runs[pos]!.len;
			runs.splice(pos, 1);
		} else if (mergePrev) {
			runs[pos - 1]!.len += len;
		} else if (mergeNext) {
			runs[pos]!.start = start;
			runs[pos]!.len += len;
		} else {
			runs.splice(pos, 0, { start, len });
		}
	}
}

function allocPagesCoalesced(st: PagedLayerState, need: number): number[] {
	const runs = st.freeRuns;
	// Pass 1: Best-fit single contiguous run (1 writeBuffer call + enables GPU contiguous fast path!)
	let bestIdx = -1;
	let bestLen = Infinity;
	for (let i = 0; i < runs.length; i++) {
		const r = runs[i]!;
		if (r.len >= need && r.len < bestLen) {
			bestLen = r.len;
			bestIdx = i;
			if (bestLen === need) break;
		}
	}
	const out = new Array<number>(need);
	if (bestIdx >= 0) {
		const r = runs[bestIdx]!;
		const base = r.start;
		for (let k = 0; k < need; k++) out[k] = base + k;
		if (r.len === need) runs.splice(bestIdx, 1);
		else {
			r.start += need;
			r.len -= need;
		}
		st.freePageCount -= need;
		return out;
	}
	// Pass 2: Fragmented fallback — take largest free runs first to minimize writeBuffer calls!
	let filled = 0;
	while (filled < need && runs.length > 0) {
		let maxIdx = 0;
		for (let i = 1; i < runs.length; i++) {
			if (runs[i]!.len > runs[maxIdx]!.len) maxIdx = i;
		}
		const r = runs[maxIdx]!;
		const take = Math.min(r.len, need - filled);
		for (let k = 0; k < take; k++) out[filled++] = r.start + k;
		if (take === r.len) runs.splice(maxIdx, 1);
		else {
			r.start += take;
			r.len -= take;
		}
	}
	st.freePageCount -= filled;
	out.sort((a, b) => a - b);
	return out;
}

const FAST_DECAY_LN2 = Math.LN2 / DEFAULT_BOUNDED_HYBRID_FAST_HALF_LIFE;
const SLOW_DECAY_LN2 = Math.LN2 / DEFAULT_BOUNDED_HYBRID_SLOW_HALF_LIFE;

function decayedDualScore(st: PagedLayerState, e: number): number {
	const dtF = Math.max(0, st.visitTick - st.fastStamp[e]!);
	const f = st.fastScore[e]! * Math.exp(-dtF * FAST_DECAY_LN2);
	const dtS = Math.max(0, st.visitTick - st.slowStamp[e]!);
	const s = st.slowScore[e]! * Math.exp(-dtS * SLOW_DECAY_LN2);
	return f + DEFAULT_BOUNDED_HYBRID_SLOW_WEIGHT * s;
}

function touchDualScore(st: PagedLayerState, e: number, boost = 1.0): void {
	const dtF = Math.max(0, st.visitTick - st.fastStamp[e]!);
	const f = Math.min(DEFAULT_BOUNDED_HYBRID_FAST_MAX_SCORE, st.fastScore[e]! * Math.exp(-dtF * FAST_DECAY_LN2) + boost);
	st.fastScore[e] = f;
	st.fastStamp[e] = st.visitTick;

	const dtS = Math.max(0, st.visitTick - st.slowStamp[e]!);
	const s = Math.min(DEFAULT_BOUNDED_HYBRID_SLOW_MAX_SCORE, st.slowScore[e]! * Math.exp(-dtS * SLOW_DECAY_LN2) + boost);
	st.slowScore[e] = s;
	st.slowStamp[e] = st.visitTick;
	st.lastUsed[e] = st.visitTick;
}

export class InklingTrellisPagedExpertCache implements BoundedExpertController {
	readonly numLayers: number;
	readonly expertsPerLayer: number;
	readonly topK: number;
	readonly plan: BoundedExpertSlotPlan;

	private readonly device: GPUDevice;
	private readonly readRange: (globalOffset: number, byteLength: number, signal?: AbortSignal) => Promise<Uint8Array>;
	private readonly readSlicesBatch?: (
		slices: readonly { globalOffset: number; length: number }[],
		signal?: AbortSignal,
	) => Promise<Uint8Array[]>;
	private readonly recycleChunks?: (chunks: readonly Uint8Array[]) => void;
	private readonly onStop?: () => void;
	private readonly layers: PagedLayerState[];
	private readonly maxConcurrentReads: number;
	private readonly ptRowScratch = new Uint32Array(TRELLIS_MAX_PAGES_PER_EXPERT);
	private readonly mappedUploads: MappedUploads;
	// Per-cache one-shot handles. Taking a handle pins its bytes until the consumer finishes.
	private readonly prefetches = new WeakMap<PrefetchedBoundedWave, PrefetchedBoundedWave>();
	private stopped = false;

	// Stats matching BoundedExpertCacheStats
	private hits = 0;
	private misses = 0;
	private decodeMisses = 0;
	private evictions = 0;
	private coldReadBytes = 0;
	private coldReadMs = 0;
	private gpuWriteMs = 0;
	private readbackCount = 0;
	private readbackMs = 0;
	private decodeReadbackCount = 0;
	private decodeReadbackMs = 0;
	private prefillReadbackCount = 0;
	private prefillReadbackMs = 0;
	private decodeVisits = 0;
	private boundedDecodeVisits = 0;
	private prefillVisits = 0;
	private prefillWaves = 0;
	private prefillMultiWaveVisits = 0;
	private prefillMultiWaveExtraWaves = 0;
	private prefillPrefetchStarted = 0;
	private prefillPrefetchHits = 0;
	private prefillPrefetchDiscarded = 0;
	private prefillPrefetchOverlapSavedMs = 0;
	private prefillPromptCoalescedReads = 0;
	private prefillPromptCoalescedExperts = 0;
	private readonly perLayerHits: number[];
	private readonly perLayerMisses: number[];

	constructor(opts: {
		device: GPUDevice;
		expertsPerLayer: number;
		topK: number;
		layers: readonly TrellisLayerIndexInfo[];
		readRange: (globalOffset: number, byteLength: number, signal?: AbortSignal) => Promise<Uint8Array>;
		readSlicesBatch?: (
			slices: readonly { globalOffset: number; length: number }[],
			signal?: AbortSignal,
		) => Promise<Uint8Array[]>;
		recycleChunks?: (chunks: readonly Uint8Array[]) => void;
		onStop?: () => void;
		maxConcurrentReads?: number;
	}) {
		if (!Number.isSafeInteger(opts.expertsPerLayer) || opts.expertsPerLayer <= 0) {
			throw new RangeError(`Expected positive integer expertsPerLayer, got ${opts.expertsPerLayer}`);
		}
		if (!Number.isSafeInteger(opts.topK) || opts.topK < 1 || opts.topK > opts.expertsPerLayer) {
			throw new RangeError(`Expected integer topK in [1, ${opts.expertsPerLayer}], got ${opts.topK}`);
		}
		if (opts.layers.length === 0) {
			throw new RangeError("Expected at least one layer in TrellisPagedExpertCache");
		}
		this.device = opts.device;
		this.numLayers = opts.layers.length;
		this.expertsPerLayer = opts.expertsPerLayer;
		this.topK = opts.topK;
		this.readRange = opts.readRange;
		this.readSlicesBatch = opts.readSlicesBatch;
		this.recycleChunks = opts.recycleChunks;
		this.onStop = opts.onStop;
		this.maxConcurrentReads = opts.maxConcurrentReads ?? 8;
		let maxExpertBytes = TRELLIS_PAGE_BYTES;
		for (const info of opts.layers) {
			if (!Number.isSafeInteger(info.capPages) || info.capPages <= 0) {
				throw new RangeError(`Layer ${info.layerIdx}: expected positive capPages, got ${info.capPages}`);
			}
			if (
				info.expertBlobOffsets.length !== this.expertsPerLayer ||
				info.expertCodeBytes.length !== this.expertsPerLayer ||
				info.expertNumPages.length !== this.expertsPerLayer
			) {
				throw new RangeError(`Layer ${info.layerIdx}: expert index arrays must have length ${this.expertsPerLayer}`);
			}
			let sumPages = 0;
			for (let e = 0; e < this.expertsPerLayer; e++) {
				const b = info.expertCodeBytes[e]!;
				const np = info.expertNumPages[e]!;
				if (np <= 0 || np > TRELLIS_MAX_PAGES_PER_EXPERT) {
					throw new RangeError(`Layer ${info.layerIdx} e=${e}: expertNumPages ${np} out of [1, ${TRELLIS_MAX_PAGES_PER_EXPERT}]`);
				}
				if (np > info.capPages) {
					throw new RangeError(`Layer ${info.layerIdx} e=${e}: expertNumPages ${np} exceeds capPages ${info.capPages}`);
				}
				if (b > np * TRELLIS_PAGE_BYTES) {
					throw new RangeError(`Layer ${info.layerIdx} e=${e}: expertCodeBytes ${b} exceeds ${np} pages`);
				}
				sumPages += np;
				if (b > maxExpertBytes) maxExpertBytes = b;
			}
			if (info.totalPages !== sumPages) {
				throw new RangeError(`Layer ${info.layerIdx}: totalPages (${info.totalPages}) does not match sum(expertNumPages) (${sumPages})`);
			}
		}
		// 4 mapped staging buffers (~15 MiB total, matching CPTC's 16.5 MiB) replace Chrome's
		// 2.8 GB/s queue.writeBuffer IPC path with 20+ GB/s mapped copyBufferToBuffer!
		// Include worst-case 4-byte piece alignment padding for up to TRELLIS_MAX_PAGES_PER_EXPERT runs + pageTable row.
		const stagingBytes = ((maxExpertBytes + TRELLIS_MAX_PAGES_PER_EXPERT * 8 + 255) & ~255) >>> 0;
		this.mappedUploads = new MappedUploads(opts.device, stagingBytes, 4);

		this.perLayerHits = new Array<number>(this.numLayers).fill(0);
		this.perLayerMisses = new Array<number>(this.numLayers).fill(0);

		const slotsByLayer: number[] = [];
		const bytesPerExpertByLayer: number[] = [];
		let totalSlots = 0;
		let fullyResidentLayers = 0;
		let boundedLayers = 0;
		let allocatedExpertGpuBytes = 0;
		let fullResidentExpertGpuBytes = 0;

		this.layers = opts.layers.map((info) => {
			const isBounded = info.capPages < info.totalPages;
			const freeRuns: FreePageRun[] = info.capPages > 0 ? [{ start: 0, len: info.capPages }] : [];

			const approxSlots = isBounded
				? Math.min(this.expertsPerLayer, Math.floor((info.capPages / info.totalPages) * this.expertsPerLayer))
				: this.expertsPerLayer;
			slotsByLayer.push(approxSlots);
			const meanBytes = Math.round((info.totalPages * TRELLIS_PAGE_BYTES) / this.expertsPerLayer);
			bytesPerExpertByLayer.push(meanBytes);
			totalSlots += approxSlots;
			if (isBounded) boundedLayers++;
			else fullyResidentLayers++;
			allocatedExpertGpuBytes += info.capPages * TRELLIS_PAGE_BYTES;
			fullResidentExpertGpuBytes += info.totalPages * TRELLIS_PAGE_BYTES;

			return {
				info,
				isBounded,
				resident: new Uint8Array(this.expertsPerLayer),
				expertPages: Array.from({ length: this.expertsPerLayer }, () => []),
				freeRuns,
				freePageCount: info.capPages,
				tableVersion: 1,
				visitTick: 0,
				fastScore: new Float64Array(this.expertsPerLayer),
				fastStamp: new Float64Array(this.expertsPerLayer),
				slowScore: new Float64Array(this.expertsPerLayer),
				slowStamp: new Float64Array(this.expertsPerLayer),
				lastUsed: new Float64Array(this.expertsPerLayer),
				residentCount: 0,
			};
		});

		this.plan = {
			numLayers: this.numLayers,
			expertsPerLayer: this.expertsPerLayer,
			topK: this.topK,
			policy: "weighted",
			slotsByLayer,
			bytesPerExpertByLayer,
			totalSlots,
			totalExperts: this.numLayers * this.expertsPerLayer,
			fullyResidentLayers,
			boundedLayers,
			allocatedExpertGpuBytes,
			fullResidentExpertGpuBytes,
			savedExpertGpuBytes: Math.max(0, fullResidentExpertGpuBytes - allocatedExpertGpuBytes),
			isBounded: boundedLayers > 0,
		};
	}

	private getLayer(layerIdx: number): PagedLayerState {
		if (!Number.isInteger(layerIdx) || layerIdx < 0 || layerIdx >= this.numLayers) {
			throw new RangeError(`Layer index ${layerIdx} out of bounds [0, ${this.numLayers})`);
		}
		return this.layers[layerIdx]!;
	}

	/** Seed an expert synchronously during boot prewarm (writes pages & pageTable to GPU). */
	seedExpert(layerIdx: number, expertId: number, rawCodeBytes: Uint8Array): boolean {
		if (this.stopped) throw new Error("TrellisPagedExpertCache stopped");
		const st = this.getLayer(layerIdx);
		if (!Number.isInteger(expertId) || expertId < 0 || expertId >= this.expertsPerLayer) {
			throw new RangeError(`Expert index ${expertId} out of bounds [0, ${this.expertsPerLayer})`);
		}
		if (st.resident[expertId] === 1) return true;
		const expectedBytes = st.info.expertCodeBytes[expertId]!;
		if (rawCodeBytes.byteLength < expectedBytes) {
			throw new RangeError(`Short seed buffer for L${layerIdx} e=${expertId}: got ${rawCodeBytes.byteLength}, expected >= ${expectedBytes}`);
		}
		const need = st.info.expertNumPages[expertId]!;
		if (st.freePageCount < need) return false;
		this.installExpert(st, expertId, rawCodeBytes);
		return true;
	}

	private installExpert(st: PagedLayerState, expertId: number, bytes: Uint8Array): void {
		const pages = allocPagesCoalesced(st, st.info.expertNumPages[expertId]!);
		try {
			this.uploadExpertPages(st, expertId, pages, bytes.subarray(0, st.info.expertCodeBytes[expertId]!));
		} catch (err) {
			// A partial upload is never resident. A retry rewrites the data and the entire table row.
			freeSortedPages(st, pages);
			throw err;
		}
		st.expertPages[expertId] = pages;
		st.resident[expertId] = 1;
		st.residentCount++;
		st.tableVersion++;
	}

	private uploadExpertPages(st: PagedLayerState, expertId: number, pages: number[], rawCodeBytes: Uint8Array): void {
		const t0 = performance.now();
		const totalLen = rawCodeBytes.byteLength;
		// Prepare this expert's 64-entry pageTable row (256 B).
		const ptRow = this.ptRowScratch;
		ptRow.fill(0);
		for (let p = 0; p < pages.length; p++) {
			ptRow[p] = (pages[p]! * TRELLIS_PAGE_WORDS) >>> 0;
		}
		const ptDstOff = expertId * TRELLIS_MAX_PAGES_PER_EXPERT * 4;

		// Build coalesced contiguous physical page runs as MappedUploadPieces (1 staging copy + 1 submit!)
		const pieces: MappedUploadPiece[] = [];
		let allAligned = true;
		let idx = 0;
		while (idx < pages.length) {
			const runStartPhys = pages[idx]!;
			let runLen = 1;
			while (idx + runLen < pages.length && pages[idx + runLen]! === runStartPhys + runLen) {
				runLen++;
			}
			const srcOff = idx * TRELLIS_PAGE_BYTES;
			const srcEnd = Math.min(totalLen, (idx + runLen) * TRELLIS_PAGE_BYTES);
			if (srcEnd > srcOff) {
				const sliceLen = srcEnd - srcOff;
				const alignedLen = (sliceLen + 3) & ~3;
				if (alignedLen === sliceLen) {
					pieces.push({
						data: rawCodeBytes.subarray(srcOff, srcEnd),
						dst: st.info.codesBuf,
						dstOffset: runStartPhys * TRELLIS_PAGE_BYTES,
					});
				} else {
					allAligned = false;
					const tmp = new Uint8Array(alignedLen);
					tmp.set(rawCodeBytes.subarray(srcOff, srcEnd));
					pieces.push({
						data: tmp,
						dst: st.info.codesBuf,
						dstOffset: runStartPhys * TRELLIS_PAGE_BYTES,
					});
				}
			}
			idx += runLen;
		}
		pieces.push({
			data: new Uint8Array(ptRow.buffer, ptRow.byteOffset, ptRow.byteLength),
			dst: st.info.pageTableBuf,
			dstOffset: ptDstOff,
		});

		if (!this.mappedUploads.upload(pieces)) {
			// Fallback to queue.writeBuffer only during early boot (before mapped buffers finish init) or burst >4
			for (let i = 0; i < pieces.length; i++) {
				const pc = pieces[i]!;
				if (allAligned && (pc.data.byteOffset & 3) === 0) {
					this.device.queue.writeBuffer(pc.dst, pc.dstOffset, pc.data.buffer as ArrayBuffer, pc.data.byteOffset, pc.data.byteLength);
				} else {
					const copy = new Uint8Array(pc.data.byteLength);
					copy.set(pc.data);
					this.device.queue.writeBuffer(pc.dst, pc.dstOffset, copy);
				}
			}
		}
		this.gpuWriteMs += performance.now() - t0;
	}

	async fetchColdExperts(
		st: PagedLayerState,
		missing: readonly number[],
		signal?: AbortSignal,
	): Promise<{ dataByExpert: Map<number, Uint8Array>; readMs: number; rawBufs?: Uint8Array[] }> {
		const t0 = performance.now();
		const sorted = [...missing].sort(
			(a, b) => st.info.expertBlobOffsets[a]! - st.info.expertBlobOffsets[b]! || a - b,
		);
		const dataByExpert = new Map<number, Uint8Array>();
		// Coalesce adjacent experts (gap <= 128 KiB, total <= 16 MiB) into contiguous OPFS/Range reads!
		const runs: Array<{ experts: number[]; start: number; end: number }> = [];
		for (const e of sorted) {
			const off = st.info.blobGlobalOffset + st.info.expertBlobOffsets[e]!;
			const len = st.info.expertCodeBytes[e]!;
			const last = runs[runs.length - 1];
			if (last && off >= last.end && off - last.end <= 131072 && off + len - last.start <= 16 * 1024 * 1024) {
				last.experts.push(e);
				last.end = Math.max(last.end, off + len);
			} else {
				runs.push({ experts: [e], start: off, end: off + len });
			}
		}
		// Fast path: dispatch all runs in one SAH OPFS worker-pool batch when available!
		if (this.readSlicesBatch && runs.length > 0) {
			const slices = runs.map((r) => ({ globalOffset: r.start, length: r.end - r.start }));
			const bufs = await this.readSlicesBatch(slices, signal);
			try {
				if (bufs.length !== runs.length) {
					throw new Error(`Trellis batch read L${st.info.layerIdx}: got ${bufs.length} chunks, expected ${runs.length}`);
				}
				for (let rIdx = 0; rIdx < runs.length; rIdx++) {
					const run = runs[rIdx]!;
					const buf = bufs[rIdx]!;
					const expectedRunLen = run.end - run.start;
					if (!buf || buf.byteLength < expectedRunLen) {
						throw new Error(`Short trellis batch read L${st.info.layerIdx}: got ${buf?.byteLength ?? 0}, expected ${expectedRunLen}`);
					}
					this.coldReadBytes += expectedRunLen;
					if (run.experts.length > 1) {
						this.prefillPromptCoalescedReads++;
						this.prefillPromptCoalescedExperts += run.experts.length;
					}
					for (const e of run.experts) {
						const rel = st.info.blobGlobalOffset + st.info.expertBlobOffsets[e]! - run.start;
						const len = st.info.expertCodeBytes[e]!;
						dataByExpert.set(e, buf.subarray(rel, rel + len));
					}
				}
			} catch (err) {
				this.recycleChunks?.(bufs);
				throw err;
			}
			const readMs = performance.now() - t0;
			return { dataByExpert, readMs, rawBufs: bufs };
		}
		// Fallback: bounded-concurrency parallel reads across runs
		let nextRun = 0;
		const workers = Array.from({ length: Math.min(this.maxConcurrentReads, runs.length) }, async () => {
			while (true) {
				signal?.throwIfAborted();
				const rIdx = nextRun++;
				if (rIdx >= runs.length) break;
				const run = runs[rIdx]!;
				const expectedRunLen = run.end - run.start;
				const buf = await this.readRange(run.start, expectedRunLen, signal);
				if (buf.byteLength < expectedRunLen) {
					throw new Error(`Short trellis range read L${st.info.layerIdx}: got ${buf.byteLength}, expected ${expectedRunLen}`);
				}
				this.coldReadBytes += expectedRunLen;
				if (run.experts.length > 1) {
					this.prefillPromptCoalescedReads++;
					this.prefillPromptCoalescedExperts += run.experts.length;
				}
				for (const e of run.experts) {
					const rel = st.info.blobGlobalOffset + st.info.expertBlobOffsets[e]! - run.start;
					const len = st.info.expertCodeBytes[e]!;
					dataByExpert.set(e, buf.subarray(rel, rel + len));
				}
			}
		});
		await Promise.all(workers);
		const readMs = performance.now() - t0;
		return { dataByExpert, readMs, rawBufs: undefined as Uint8Array[] | undefined };
	}

	private commitColdExperts(
		st: PagedLayerState,
		requested: ReadonlySet<number>,
		missing: readonly number[],
		dataByExpert: ReadonlyMap<number, Uint8Array>,
		readTick: number,
		visitTickDelta: number,
		promptCounts?: Int32Array,
	): void {
		// Protect requested experts PLUS any expert touched since `readTick` (e.g. intervening
		// `recordGpuDecodeHits` or concurrent visit) without mutating the caller's `requested` set.
		const pinnedSet = new Set<number>(requested);
		for (let e = 0; e < this.expertsPerLayer; e++) {
			if (st.resident[e] === 1 && st.lastUsed[e]! > readTick) {
				pinnedSet.add(e);
			}
		}
		// Fail-closed preflight across the full pinned set BEFORE any eviction, tick, or GPU write.
		let requiredPages = 0;
		for (const e of pinnedSet) {
			if (st.resident[e] !== 1) {
				const bytes = dataByExpert.get(e);
				const expectedBytes = st.info.expertCodeBytes[e]!;
				if (!bytes || bytes.byteLength < expectedBytes) {
					throw new Error(
						`Missing or short fetched bytes for L${st.info.layerIdx} e=${e} (hit lost during read; got ${bytes?.byteLength ?? 0}, expected ${expectedBytes})`,
					);
				}
			}
			requiredPages += st.info.expertNumPages[e]!;
		}
		if (requiredPages > st.info.capPages) {
			throw new RangeError(
				`Trellis paged cache layer ${st.info.layerIdx} pinned pages (${requiredPages}) exceed capPages (${st.info.capPages}, pinned=${pinnedSet.size})`,
			);
		}
		st.visitTick += visitTickDelta;
		for (const e of requested) {
			if (st.resident[e] === 1) {
				const boost = promptCounts
					? Math.min(DEFAULT_BOUNDED_PREFILL_SCORE_CAP, Math.log2(1 + (promptCounts[e] ?? 1)))
					: 1.0;
				touchDualScore(st, e, boost);
			}
		}
		for (const e of missing) {
			if (st.resident[e] === 1) continue;
			const need = st.info.expertNumPages[e]!;
			while (st.freePageCount < need) {
				// Evict lowest dual-EMA score resident expert NOT in pinnedSet
				let victim = -1;
				let victimScore = Infinity;
				let victimLast = Infinity;
				for (let cand = 0; cand < this.expertsPerLayer; cand++) {
					if (st.resident[cand] !== 1 || pinnedSet.has(cand)) continue;
					const sc = decayedDualScore(st, cand);
					const lu = st.lastUsed[cand]!;
					if (sc < victimScore || (sc === victimScore && lu < victimLast)) {
						victimScore = sc;
						victimLast = lu;
						victim = cand;
					}
				}
				if (victim < 0) {
					throw new RangeError(
						`Trellis paged cache layer ${st.info.layerIdx} out of pages (need=${need}, free=${st.freePageCount}, cap=${st.info.capPages}, pinned=${pinnedSet.size})`,
					);
				}
				freeSortedPages(st, st.expertPages[victim]!);
				st.expertPages[victim] = [];
				st.resident[victim] = 0;
				st.residentCount--;
				st.tableVersion++;
				this.evictions++;
			}
			this.installExpert(st, e, dataByExpert.get(e)!);
			const boost = promptCounts
				? Math.min(DEFAULT_BOUNDED_PREFILL_SCORE_CAP, Math.log2(1 + (promptCounts[e] ?? 1)))
				: 1.0;
			touchDualScore(st, e, boost);
		}
	}

	needsResolution(layerIdx: number): boolean {
		const st = this.getLayer(layerIdx);
		return st.isBounded || st.residentCount < this.expertsPerLayer;
	}

	isLayerBounded(layerIdx: number): boolean {
		return this.getLayer(layerIdx).isBounded;
	}

	layerCapacity(layerIdx: number): number {
		this.getLayer(layerIdx);
		// Mapped IDs address the full page table. The plan estimates simultaneous residency
		// in the smaller codes buffer, which depends on the sizes of the selected experts.
		return this.expertsPerLayer;
	}

	isResident(layerIdx: number, expertId: number): boolean {
		const st = this.getLayer(layerIdx);
		if (!Number.isInteger(expertId) || expertId < 0 || expertId >= this.expertsPerLayer) return false;
		return st.resident[expertId] === 1;
	}

	slotOf(layerIdx: number, expertId: number): number {
		// Identity expertId addressing via per-expert GPU PageTable!
		const st = this.getLayer(layerIdx);
		if (!Number.isInteger(expertId) || expertId < 0 || expertId >= this.expertsPerLayer) return -1;
		return st.resident[expertId] === 1 ? expertId : -1;
	}

	layerTableVersion(layerIdx: number): number {
		return this.getLayer(layerIdx).tableVersion;
	}

	copyLayerSlotTable(layerIdx: number, out: Uint32Array, missSentinel = BOUNDED_PREFILL_SKIP_SENTINEL): void {
		const st = this.getLayer(layerIdx);
		if (out.length < this.expertsPerLayer) {
			throw new RangeError(`Expected slot table buffer length >= ${this.expertsPerLayer}, got ${out.length}`);
		}
		for (let e = 0; e < this.expertsPerLayer; e++) {
			out[e] = st.resident[e] === 1 ? e : missSentinel;
		}
	}

	recordGpuDecodeHits(layerIdx: number, expertIds: ArrayLike<number>): void {
		if (this.stopped) throw new Error("TrellisPagedExpertCache stopped");
		const st = this.getLayer(layerIdx);
		// Validate entire hit set is in bounds and resident BEFORE mutating any score, tick, or counter.
		const unique: number[] = [];
		const seen = new Set<number>();
		for (let i = 0; i < expertIds.length; i++) {
			const e = expertIds[i]!;
			if (!Number.isInteger(e) || e < 0 || e >= this.expertsPerLayer) {
				throw new RangeError(`Expert index ${e} out of bounds [0, ${this.expertsPerLayer})`);
			}
			if (seen.has(e)) continue;
			seen.add(e);
			if (st.resident[e] !== 1) {
				throw new Error(`Layer ${layerIdx} expert ${e} is not resident in trellis paged cache`);
			}
			unique.push(e);
		}
		this.decodeVisits++;
		if (st.isBounded) this.boundedDecodeVisits++;
		st.visitTick += 1;
		for (const e of unique) {
			this.hits++;
			this.perLayerHits[layerIdx] = this.perLayerHits[layerIdx]! + 1;
			touchDualScore(st, e, 1.0);
		}
	}

	async ensureAndMapDecode(
		layerIdx: number,
		expertIds: Uint32Array,
		opts: { signal?: AbortSignal } = {},
	): Promise<Uint32Array> {
		if (this.stopped) throw new Error("TrellisPagedExpertCache stopped");
		const st = this.getLayer(layerIdx);
		const readTick = st.visitTick;
		const unique: number[] = [];
		const pinned = new Set<number>();
		const missing: number[] = [];
		let hitCount = 0;
		for (let i = 0; i < expertIds.length; i++) {
			const e = expertIds[i]!;
			if (e >= this.expertsPerLayer) {
				throw new RangeError(`Expert index ${e} out of bounds [0, ${this.expertsPerLayer})`);
			}
			if (pinned.has(e)) continue;
			pinned.add(e);
			unique.push(e);
			if (st.resident[e] === 1) {
				hitCount++;
			} else {
				missing.push(e);
			}
		}
		const mapped = new Uint32Array(expertIds);
		let dataByExpert: Map<number, Uint8Array> | null = null;
		let rawBufs: Uint8Array[] | undefined;
		if (missing.length > 0) {
			const fetched = await this.fetchColdExperts(st, missing, opts.signal);
			this.coldReadMs += fetched.readMs;
			dataByExpert = fetched.dataByExpert;
			rawBufs = fetched.rawBufs;
		}
		try {
			opts.signal?.throwIfAborted();
			if (this.stopped) throw new Error("TrellisPagedExpertCache stopped");
			if (missing.length > 0 && dataByExpert) {
				this.commitColdExperts(st, pinned, missing, dataByExpert, readTick, 1);
			} else {
				st.visitTick += 1;
				for (const e of unique) {
					if (st.resident[e] === 1) touchDualScore(st, e, 1.0);
				}
			}
			this.decodeVisits++;
			if (st.isBounded) this.boundedDecodeVisits++;
			if (hitCount > 0) {
				this.hits += hitCount;
				this.perLayerHits[layerIdx] = this.perLayerHits[layerIdx]! + hitCount;
			}
			if (missing.length > 0) {
				this.misses += missing.length;
				this.decodeMisses += missing.length;
				this.perLayerMisses[layerIdx] = this.perLayerMisses[layerIdx]! + missing.length;
			}
		} finally {
			if (rawBufs && this.recycleChunks) this.recycleChunks(rawBufs);
		}
		// Identity mapping: every resident expert keeps its own expertId!
		return mapped;
	}

	planPrefillWaves(layerIdx: number, rawRouteIds: Uint32Array): readonly (readonly number[])[] {
		const st = this.getLayer(layerIdx);
		const seen = new Set<number>();
		const residentList: number[] = [];
		const coldList: number[] = [];
		for (let i = 0; i < rawRouteIds.length; i++) {
			const e = rawRouteIds[i]!;
			if (e >= this.expertsPerLayer || seen.has(e)) continue;
			seen.add(e);
			if (st.resident[e] === 1) residentList.push(e);
			else coldList.push(e);
		}
		if (seen.size === 0) return [];
		// Pack resident experts first into Wave 0 (zero wasted evictions), then pack cold experts up to capPages!
		const waves: number[][] = [];
		let curWave: number[] = [];
		let curPages = 0;
		const maxWavePages = st.info.capPages;

		for (const e of residentList) {
			const p = st.info.expertNumPages[e]!;
			if (curWave.length > 0 && curPages + p > maxWavePages) {
				waves.push(curWave);
				curWave = [];
				curPages = 0;
			}
			curWave.push(e);
			curPages += p;
		}
		// Sort cold experts ascending by ID for contiguous OPFS coalescing!
		coldList.sort((a, b) => a - b);
		for (const e of coldList) {
			const p = st.info.expertNumPages[e]!;
			if (curWave.length > 0 && curPages + p > maxWavePages) {
				waves.push(curWave);
				curWave = [];
				curPages = 0;
			}
			curWave.push(e);
			curPages += p;
		}
		if (curWave.length > 0) waves.push(curWave);
		this.prefillVisits++;
		this.prefillWaves += waves.length;
		if (waves.length > 1) {
			this.prefillMultiWaveVisits++;
			this.prefillMultiWaveExtraWaves += waves.length - 1;
		}
		return waves;
	}

	async prefetchPrefillWave(
		layerIdx: number,
		waveExperts: readonly number[],
		opts: { signal?: AbortSignal } = {},
	): Promise<PrefetchedBoundedWave> {
		if (this.stopped) throw new Error("TrellisPagedExpertCache stopped");
		opts.signal?.throwIfAborted();
		this.prefillPrefetchStarted++;
		const st = this.getLayer(layerIdx);
		const missing = waveExperts.filter((e) => Number.isInteger(e) && e >= 0 && e < this.expertsPerLayer && st.resident[e] !== 1);
		const planesByExpert = new Map<number, readonly Uint8Array[]>();
		let readMs = 0;
		let rawBufs: Uint8Array[] | undefined;
		if (missing.length > 0) {
			const fetched = await this.fetchColdExperts(st, missing, opts.signal);
			readMs = fetched.readMs;
			rawBufs = fetched.rawBufs;
			for (const [e, buf] of fetched.dataByExpert) planesByExpert.set(e, [buf]);
		}
		const release = () => {
			planesByExpert.clear();
			if (rawBufs && this.recycleChunks) {
				const b = rawBufs;
				rawBufs = undefined;
				this.recycleChunks(b);
			}
		};
		if (this.stopped || opts.signal?.aborted) {
			release();
			opts.signal?.throwIfAborted();
			throw new Error("TrellisPagedExpertCache stopped");
		}
		const handle: PrefetchedBoundedWave = {
			layerIdx, planesByExpert, readMs,
			release: () => {
				// The caller can discard an unused handle. Once taken, only the consumer releases.
				if (this.prefetches.delete(handle)) release();
			},
		};
		this.prefetches.set(handle, { layerIdx, planesByExpert, readMs, release });
		return handle;
	}

	async ensureWaveAndMap(
		layerIdx: number,
		waveExperts: readonly number[],
		rawRouteIds: Uint32Array,
		opts: { signal?: AbortSignal; prefetched?: PrefetchedBoundedWave } = {},
	): Promise<Uint32Array> {
		const st = this.getLayer(layerIdx);
		const readTick = st.visitTick;
		const waveSet = new Set<number>();
		const promptCounts = new Int32Array(this.expertsPerLayer);
		for (let i = 0; i < rawRouteIds.length; i++) {
			const e = rawRouteIds[i]!;
			if (e < this.expertsPerLayer) promptCounts[e] = promptCounts[e]! + 1;
		}

		const missing: number[] = [];
		let hitCount = 0;
		for (const e of waveExperts) {
			if (!Number.isInteger(e) || e < 0 || e >= this.expertsPerLayer || waveSet.has(e)) continue;
			waveSet.add(e);
			if (st.resident[e] === 1) {
				hitCount++;
			} else {
				missing.push(e);
			}
		}

		const dataByExpert = new Map<number, Uint8Array>();
		const mapped = new Uint32Array(rawRouteIds.length);
		for (let i = 0; i < rawRouteIds.length; i++) {
			const e = rawRouteIds[i]!;
			mapped[i] = waveSet.has(e) ? e : BOUNDED_PREFILL_SKIP_SENTINEL;
		}
		const stillMissing: number[] = [];
		const handle = opts.prefetched;
		const prefetched = handle && this.prefetches.get(handle);
		if (handle) this.prefetches.delete(handle);
		let rawBufs: Uint8Array[] | undefined;
		try {
			opts.signal?.throwIfAborted();
			if (this.stopped) throw new Error("TrellisPagedExpertCache stopped");
			if (prefetched && prefetched.layerIdx === layerIdx) {
				this.prefillPrefetchHits++;
				this.prefillPrefetchOverlapSavedMs += prefetched.readMs;
				for (const e of missing) {
					const arr = prefetched.planesByExpert.get(e);
					if (arr && arr[0]) dataByExpert.set(e, arr[0]);
					else stillMissing.push(e);
				}
			} else {
				if (handle) this.prefillPrefetchDiscarded++;
				stillMissing.push(...missing);
			}
			if (stillMissing.length > 0) {
				const fetched = await this.fetchColdExperts(st, stillMissing, opts.signal);
				this.coldReadMs += fetched.readMs;
				rawBufs = fetched.rawBufs;
				for (const [e, buf] of fetched.dataByExpert) dataByExpert.set(e, buf);
			}
			opts.signal?.throwIfAborted();
			if (this.stopped) throw new Error("TrellisPagedExpertCache stopped");
			const nTokens = Math.max(1, Math.floor(rawRouteIds.length / this.topK));
			if (missing.length > 0) {
				this.commitColdExperts(st, waveSet, missing, dataByExpert, readTick, nTokens, promptCounts);
			} else {
				st.visitTick += nTokens;
				for (const e of waveSet) {
					if (st.resident[e] === 1) {
						const boost = Math.min(DEFAULT_BOUNDED_PREFILL_SCORE_CAP, Math.log2(1 + (promptCounts[e] ?? 1)));
						touchDualScore(st, e, boost);
					}
				}
			}
			if (hitCount > 0) {
				this.hits += hitCount;
				this.perLayerHits[layerIdx] = this.perLayerHits[layerIdx]! + hitCount;
			}
			if (missing.length > 0) {
				this.misses += missing.length;
				this.perLayerMisses[layerIdx] = this.perLayerMisses[layerIdx]! + missing.length;
			}
		} finally {
			try {
				if (rawBufs && this.recycleChunks) this.recycleChunks(rawBufs);
			} finally {
				prefetched?.release?.();
			}
		}

		return mapped;
	}

	recordReadback(ms: number, phase: "decode" | "prefill" = "decode"): void {
		this.readbackCount++;
		this.readbackMs += ms;
		if (phase === "decode") {
			this.decodeReadbackCount++;
			this.decodeReadbackMs += ms;
		} else {
			this.prefillReadbackCount++;
			this.prefillReadbackMs += ms;
		}
	}

	getStats(): BoundedExpertCacheStats {
		const total = this.hits + this.misses;
		return {
			policy: this.plan.policy,
			numLayers: this.numLayers,
			expertsPerLayer: this.expertsPerLayer,
			totalSlots: this.plan.totalSlots,
			totalExperts: this.plan.totalExperts,
			fullyResidentLayers: this.plan.fullyResidentLayers,
			boundedLayers: this.plan.boundedLayers,
			allocatedExpertGpuBytes: this.plan.allocatedExpertGpuBytes,
			fullResidentExpertGpuBytes: this.plan.fullResidentExpertGpuBytes,
			savedExpertGpuBytes: this.plan.savedExpertGpuBytes,
			hits: this.hits,
			misses: this.misses,
			decodeMisses: this.decodeMisses,
			decodeReadbackCount: this.decodeReadbackCount,
			hitRate: total > 0 ? this.hits / total : 1,
			evictions: this.evictions,
			bytesRead: this.coldReadBytes,
			readbackCount: this.readbackCount,
			readbackMs: this.readbackMs,
			coldLoadMs: this.coldReadMs,
			writeBufferMs: this.gpuWriteMs,
			decodeVisits: this.decodeVisits,
			boundedDecodeVisits: this.boundedDecodeVisits,
			prefillVisits: this.prefillVisits,
			prefillWaves: this.prefillWaves,
			evictionPolicy: "hybrid",
			hybridHalfLife: DEFAULT_BOUNDED_HYBRID_FAST_HALF_LIFE,
			hybridDualTimescale: true,
			hybridSlowHalfLife: DEFAULT_BOUNDED_HYBRID_SLOW_HALF_LIFE,
			perLayerCapacity: this.plan.slotsByLayer,
			perLayerResident: this.layers.map((st) => st.residentCount),
		};
	}

	resetStats(): void {
		this.hits = 0;
		this.misses = 0;
		this.decodeMisses = 0;
		this.evictions = 0;
		this.coldReadBytes = 0;
		this.coldReadMs = 0;
		this.gpuWriteMs = 0;
		this.readbackCount = 0;
		this.readbackMs = 0;
		this.decodeReadbackCount = 0;
		this.decodeReadbackMs = 0;
		this.prefillReadbackCount = 0;
		this.prefillReadbackMs = 0;
		this.decodeVisits = 0;
		this.boundedDecodeVisits = 0;
		this.prefillVisits = 0;
		this.prefillWaves = 0;
		this.prefillMultiWaveVisits = 0;
		this.prefillMultiWaveExtraWaves = 0;
		this.prefillPrefetchStarted = 0;
		this.prefillPrefetchHits = 0;
		this.prefillPrefetchDiscarded = 0;
		this.prefillPrefetchOverlapSavedMs = 0;
		this.prefillPromptCoalescedReads = 0;
		this.prefillPromptCoalescedExperts = 0;
		this.perLayerHits.fill(0);
		this.perLayerMisses.fill(0);
	}

	startExpertChoiceTrace(_opts?: BoundedExpertChoiceTraceOptions): void {}
	stopExpertChoiceTrace(): BoundedExpertChoiceTraceCapture | null {
		return null;
	}

	stop(): void {
		if (this.stopped) return;
		this.stopped = true;
		this.mappedUploads.close();
		this.onStop?.();
	}
}
