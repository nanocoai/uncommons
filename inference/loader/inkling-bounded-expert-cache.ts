// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/loader/inkling-bounded-expert-cache.ts
//
// Track 6a (16 GB Compact Active Footprint <= 6.5-7.5 GiB):
// Pure browser-safe per-layer bounded GPU expert slot cache, loop-aware budget planner,
// two-phase abort-safe slot commit, and multi-wave batched prefill planner.
//
// Design invariants:
//   - Zero shader changes & zero pack repacking: bounded layers allocate C_l <= E contiguous
//     expert slots inside the exact existing Q25/Q3 plane GPU buffers; decode and prefill
//     remap expert IDs [0..E-1] -> slot indices [0..C_l-1] in `routerIds`.
//   - Fully resident layers (C_l === E with all E experts loaded) use identity slot mapping
//     and return `needsResolution(layerIdx) === false` so they incur ZERO GPU-CPU readbacks.
//   - Under `"loop-resident"` and `"loop-weighted"` placement on Inkling 2 Mini
//     (loopStart=6, loopEnd=18), looped layers (visited 3x/token = 36/48 visits) fill to full
//     residency first, eliminating 75% of router readbacks. On Inkling 2 Mini the default at or
//     above 60% of full expert residency is `"sync-aware"`, which picks the slots that minimize
//     expected misses plus readbacks; other models default to `"loop-weighted"` at or above 75%.
//   - Two-phase commit: `planResolve()` computes slot assignments without mutating cache
//     metadata; `commitResolve()` runs synchronously right alongside `queue.writeBuffer()` so
//     an aborted or failed OPFS/Range read never corrupts GPU slot residency state.
//   - Multi-wave batched prefill: when a prompt chunk activates more than C_l unique experts,
//     `planBoundedPrefillWaves()` packs already-resident experts into Wave 0 first (zero
//     wasted evictions) and emits disjoint waves using sentinel `255`, which all three GPU
//     tile builders (`BUILD_KSTEP_TILES_WGSL`, `Q3_BUILD_TILES_M2_WGSL`, `Q3_BUILD_TILES_M32_WGSL`)
//     skip automatically so `reduceTokens` produces bit-for-bit identical output.

/**
 * Sentinel route ID written into `routerIds` for `(token, k)` pairs inactive in the current
 * bounded prefill wave. All three GPU tile builders clamp `min(RouteIds[i], 255u)` and only
 * match `e < d.numExperts` (`<= 128`), so `255` is skipped with zero shader changes.
 */
export const BOUNDED_PREFILL_SKIP_SENTINEL = 255;

/** Maximum experts per layer compatible with `BOUNDED_PREFILL_SKIP_SENTINEL = 255`. */
export const BOUNDED_MAX_EXPERTS_PER_LAYER = 254;

export type BoundedExpertPlacementPolicy = "loop-resident" | "uniform" | "loop-weighted" | "weighted" | "sync-aware";

/**
 * Default per-layer working-set demand weights for Inkling 2 Mini's 24 physical layers,
 * calibrated from 8 GB CPTC + DFlash 2 adaptive tree routing traces and validated via
 * strict 4/4 Leave-One-Category-Out CV + held-out long-context 2400 (`-3.48%` held-out misses
 * on top of dual-EMA eviction, `-6.80%` main / `-8.91%` long-ctx combined at +0 B VRAM).
 * Rebalances the 3x-visited mid-loop layers (`L8..L11`) upward from `0.586..0.602` to `0.674..0.739`
 * while trimming lightly loaded pre/post-loop layers (`L4, L19`).
 */
export const INKLING_2_MINI_LAYER_DEMAND_WEIGHTS: readonly number[] = Object.freeze([
	0.804, 0.739, 0.826, 0.826, 0.717, 0.761, // pre-loop L0..5
	1.000, 0.870, 0.696, 0.674, 0.717, 0.739, // loop L6..11
	0.870, 0.739, 0.739, 0.739, 0.739, 0.804, // loop L12..17
	0.413, 0.457, 0.522, 0.609, 0.609, 0.717, // post-loop L18..23
]);

/**
 * Eviction policy on bounded GPU expert layers:
 * - `"hybrid"` (default): capped exponential-decay frequency+recency score for decode combined
 *   with prompt-frequency retention across multi-wave prefill (preserving ascending-ID OPFS
 *   coalescing with zero extra prefill reads).
 * - `"expert-history"` (experimental) uses hybrid retention with a decaying score per expert across evictions.
 *   Sorrel's 16 GB voice experiment (art_eed3364e61) used a 64-visit half-life and a cap of 32.
 * - `"lru"`: plain least-recently-used eviction (legacy Track 6a/6c baseline for A/B checks).
 */
export type BoundedExpertEvictionPolicy = "hybrid" | "lru" | "expert-history";

/** Default visit half-life for `"hybrid"` decayed frequency scoring (balances steady reuse & fast topic shift). */
export const DEFAULT_BOUNDED_HYBRID_HALF_LIFE = 16;

/**
 * Models other than Inkling 2 Mini, with no explicit policy: budgets below this fraction of full expert residency use `"weighted"`.
 * Budgets at or above it use `"loop-weighted"` (full loop layers, demand-weighted outer slots).
 * Passing `layerWeights` still selects `"loop-weighted"` below the fraction. An explicit `policy`
 * always wins. On the 16 GB pack (M5 Max, 2026-12-10) plain `"weighted"` halved misses at both 5.5
 * and 6.5 GiB; it was faster at 5.5 GiB (70% of full) but slower at 6.5 GiB (83%), where its extra
 * per-visit syncs cost more than the misses it saved. `"loop-weighted"` keeps those 12 syncs.
 */
export const BOUNDED_WEIGHTED_DEFAULT_BELOW_FULL_FRACTION = 0.75;
/**
 * Inkling 2 Mini (24 layers, 128 experts, loop layers 6..17 visited 3x/token) with no explicit policy or
 * `layerWeights`: budgets at or above this fraction of full residency use `"sync-aware"`, below it `"weighted"`.
 */
export const BOUNDED_SYNC_AWARE_DEFAULT_MIN_FULL_FRACTION = 0.6;
/**
 * `"sync-aware"` prices each bounded layer visit (one GPU->CPU router readback) at this many expert misses.
 * Measured on the 16 GB pack: a miss costs ~2 ms on the M5 Max and a 16 GB M1, a readback ~0.31 ms on the
 * M5 Max and ~0.49 ms on that M1. Replaying the 8 published routing traces (curve refit leaving each out),
 * 0.45 beat the previous defaults at 5.5 GiB on every trace for readback costs of 0.31-1.6 ms, and at
 * 6.5 GiB on average (7 of 8 traces at 0.31 ms).
 */
export const BOUNDED_SYNC_COST_IN_MISSES = 0.45;
/**
 * Inkling 2 Mini decode misses per token on one layer with demand weight `w` and `s` of 128 slots:
 * `w^2.5 * a * (1 - s/128)^p / (s/128)^q`. Fit to LRU reuse distances of the 8 published routing traces
 * (within ~5% for 16 <= s <= 124); `w^2.5` inverts the `INKLING_2_MINI_LAYER_DEMAND_WEIGHTS` exponent.
 */
const INKLING_2_MINI_MISS_CURVE = { a: 10.66, p: 3.03, q: 0.313 } as const;
const INKLING_2_MINI_LOOP_PASSES = 3;
/** Default upper bound on single-EMA `"hybrid"` slot score so sudden topic shifts evict stale experts cleanly. */
export const DEFAULT_BOUNDED_HYBRID_MAX_SCORE = 6;
/** Default fast-timescale visit half-life for dual-EMA `"hybrid"` scoring. */
export const DEFAULT_BOUNDED_HYBRID_FAST_HALF_LIFE = 8;
/** Default fast-timescale score cap for dual-EMA `"hybrid"` scoring. */
export const DEFAULT_BOUNDED_HYBRID_FAST_MAX_SCORE = 10;
/** Default slow-timescale visit half-life for dual-EMA `"hybrid"` scoring. */
export const DEFAULT_BOUNDED_HYBRID_SLOW_HALF_LIFE = 48;
/** Default slow-timescale score cap for dual-EMA `"hybrid"` scoring. */
export const DEFAULT_BOUNDED_HYBRID_SLOW_MAX_SCORE = 48;
/** Default weight applied to the slow EMA component (`fast + slowWeight * slow`). */
export const DEFAULT_BOUNDED_HYBRID_SLOW_WEIGHT = 0.35;
/** Effective upper bound of the default dual-timescale `"hybrid"` score (`10 + 0.35 * 48 = 26.8`). */
export const DEFAULT_BOUNDED_HYBRID_DUAL_MAX_SCORE = 26.8;
/** Maximum initial score boost seeded from prefill prompt occurrence counts (`log2(1 + count)`). */
export const DEFAULT_BOUNDED_PREFILL_SCORE_CAP = 3;

export interface LayerExpertSlotCacheOptions {
	/** Eviction policy on bounded layers (default `"hybrid"`). */
	evictionPolicy?: BoundedExpertEvictionPolicy;
	/**
	 * Visit half-life for single-EMA `"hybrid"` exponential score decay (finite `> 0`, single-EMA default `16`).
	 * Passing an explicit value selects single-EMA `"hybrid"` honoring the exact half-life and score cap;
	 * omitting both `hybridHalfLife` and `hybridMaxScore` on `"hybrid"` selects the default dual-timescale EMA
	 * (`fast HL=8/cap=10 + 0.35 * slow HL=48/cap=48`, persistent history across eviction).
	 */
	hybridHalfLife?: number;
	/**
	 * Maximum `"hybrid"` slot score cap (finite `>= 1`, single-EMA default `6`).
	 * Passing an explicit value selects single-EMA `"hybrid"` honoring the exact half-life and score cap.
	 */
	hybridMaxScore?: number;
	/**
	 * Explicitly toggle persistent dual-timescale `"hybrid"` EMA (`true`) vs single-EMA (`false`).
	 * Defaults to `true` when `evictionPolicy === "hybrid"` and both `hybridHalfLife` and `hybridMaxScore` are omitted.
	 */
	hybridDualTimescale?: boolean;
}

export interface ResolvedBoundedEvictionPolicy extends Required<LayerExpertSlotCacheOptions> {
	/** Slow-timescale half-life (`48`) when `hybridDualTimescale` is true, else `null`. */
	readonly hybridSlowHalfLife: number | null;
	/** Slow-timescale score cap (`48`) when `hybridDualTimescale` is true, else `null`. */
	readonly hybridSlowMaxScore: number | null;
	/** Slow-timescale weight (`0.35`) when `hybridDualTimescale` is true, else `0`. */
	readonly hybridSlowWeight: number;
}

/** Validate the same settings before pack I/O and for direct slot-cache callers (idempotent when re-passed). */
export function resolveBoundedEvictionPolicy(opts: LayerExpertSlotCacheOptions): ResolvedBoundedEvictionPolicy {
	const { evictionPolicy = "hybrid" } = opts;
	const history = evictionPolicy === "expert-history";
	if (!history && evictionPolicy !== "hybrid" && evictionPolicy !== "lru") {
		throw new RangeError(`Unknown bounded evictionPolicy "${String(evictionPolicy)}"`);
	}
	const explicitHalfLife = opts.hybridHalfLife !== undefined;
	const explicitMaxScore = opts.hybridMaxScore !== undefined;
	if (opts.hybridDualTimescale !== undefined && typeof opts.hybridDualTimescale !== "boolean") {
		throw new RangeError(`hybridDualTimescale (${String(opts.hybridDualTimescale)}) must be a boolean`);
	}
	const hybridDualTimescale =
		opts.hybridDualTimescale !== undefined
			? opts.hybridDualTimescale
			: evictionPolicy === "hybrid" && !explicitHalfLife && !explicitMaxScore;
	if (hybridDualTimescale) {
		if (evictionPolicy !== "hybrid") {
			throw new RangeError(`hybridDualTimescale requires evictionPolicy="hybrid" (got "${evictionPolicy}")`);
		}
		if (
			(explicitHalfLife && opts.hybridHalfLife !== DEFAULT_BOUNDED_HYBRID_FAST_HALF_LIFE) ||
			(explicitMaxScore && opts.hybridMaxScore !== DEFAULT_BOUNDED_HYBRID_DUAL_MAX_SCORE)
		) {
			throw new RangeError(
				`hybridDualTimescale uses fixed fastHalfLife=${DEFAULT_BOUNDED_HYBRID_FAST_HALF_LIFE} and maxScore=${DEFAULT_BOUNDED_HYBRID_DUAL_MAX_SCORE}; omit hybridDualTimescale or set false for custom single-EMA`,
			);
		}
		return {
			evictionPolicy,
			hybridHalfLife: DEFAULT_BOUNDED_HYBRID_FAST_HALF_LIFE,
			hybridMaxScore: DEFAULT_BOUNDED_HYBRID_DUAL_MAX_SCORE,
			hybridDualTimescale: true,
			hybridSlowHalfLife: DEFAULT_BOUNDED_HYBRID_SLOW_HALF_LIFE,
			hybridSlowMaxScore: DEFAULT_BOUNDED_HYBRID_SLOW_MAX_SCORE,
			hybridSlowWeight: DEFAULT_BOUNDED_HYBRID_SLOW_WEIGHT,
		};
	}
	const {
		hybridHalfLife = history ? 64 : DEFAULT_BOUNDED_HYBRID_HALF_LIFE,
		hybridMaxScore = history ? 32 : DEFAULT_BOUNDED_HYBRID_MAX_SCORE,
	} = opts;
	if (history && (hybridHalfLife !== 64 || hybridMaxScore !== 32)) {
		throw new RangeError("expert-history requires a 64-visit half-life and a score cap of 32");
	}
	if (!Number.isFinite(hybridHalfLife) || hybridHalfLife <= 0) {
		throw new RangeError(`boundedHybridHalfLife (${hybridHalfLife}) must be a positive finite number`);
	}
	if (!Number.isFinite(hybridMaxScore) || hybridMaxScore < 1) {
		throw new RangeError(`hybridMaxScore (${hybridMaxScore}) must be a finite number >= 1`);
	}
	return {
		evictionPolicy,
		hybridHalfLife,
		hybridMaxScore,
		hybridDualTimescale: false,
		hybridSlowHalfLife: null,
		hybridSlowMaxScore: null,
		hybridSlowWeight: 0,
	};
}

export interface BoundedResolveOptions {
	/**
	 * Optional per-expert retention priority (length `>= expertsPerLayer`) used during multi-wave
	 * prefill under `"hybrid"` so cold waves evict low-priority slots instead of trashing the prompt's
	 * hottest experts while keeping Track 6c's contiguous ascending-ID OPFS coalescing intact.
	 */
	priorityByExpert?: ArrayLike<number>;
	/** Optional per-expert prompt occurrence counts used to seed bounded `"hybrid"` scores on commit. */
	promptCounts?: ArrayLike<number>;
	/**
	 * Whether committing this resolve advances the logical visit tick (default `true`).
	 * Waves 2..N of the same prefill pass `false` so Wave 0's surviving hot experts do not decay
	 * against later cold waves of the same prompt.
	 */
	advanceVisitTick?: boolean;
	/**
	 * Optional finite non-negative visit-tick delta applied on commit (default `1` when
	 * `advanceVisitTick !== false`, `0` when `advanceVisitTick === false`). Used by multi-token
	 * `"hybrid"` waves so exponential score decay scales with token count rather than visit count.
	 */
	visitTickDelta?: number;
}

export interface BoundedExpertSlotPlanOptions {
	numLayers: number;
	expertsPerLayer: number;
	topK: number;
	/** Exact byte size of one expert across all planes in each layer (length === numLayers). */
	bytesPerExpertByLayer: readonly number[];
	/** Hard ceiling on total allocated GPU expert buffer bytes across all layers. */
	maxExpertGpuBytes?: number;
	/** Optional explicit per-layer slot capacities (each in [topK, expertsPerLayer]). */
	slotsByLayer?: readonly number[];
	/**
	 * Slot distribution strategy when `maxExpertGpuBytes` is set without `slotsByLayer` (default `"loop-weighted"`
	 * at or above `BOUNDED_WEIGHTED_DEFAULT_BELOW_FULL_FRACTION` of full residency, `"weighted"` below that,
	 * and `"loop-weighted"` whenever `layerWeights` is given; on Inkling 2 Mini, `"sync-aware"` at or above
	 * `BOUNDED_SYNC_AWARE_DEFAULT_MIN_FULL_FRACTION` and `"weighted"` below it):
	 * - `"loop-resident"`: fills looped layers to full residency, splits remaining budget evenly across non-loop layers.
	 * - `"uniform"`: splits budget evenly across all layers.
	 * - `"loop-weighted"`: fills looped layers to full residency, allocates non-loop layers proportionally to `layerWeights`.
	 * - `"weighted"`: allocates all layers proportionally to `layerWeights` via strictly-monotonic D'Hondt apportionment.
	 * - `"sync-aware"`: Inkling 2 Mini only; the per-layer slots that minimize expected decode misses plus router readbacks
	 *   (each priced at `BOUNDED_SYNC_COST_IN_MISSES` misses) within the budget.
	 */
	policy?: BoundedExpertPlacementPolicy;
	/**
	 * Optional positive finite per-layer demand weights (length === `numLayers`) used by `"loop-weighted"` and `"weighted"`.
	 * Defaults to `INKLING_2_MINI_LAYER_DEMAND_WEIGHTS` when `numLayers === 24`, or uniform weights otherwise.
	 */
	layerWeights?: readonly number[];
	/** Inclusive start of looped layer block visited multiple times per token (e.g. 6 for Inkling 2 Mini). */
	loopStart?: number;
	/** Exclusive end of looped layer block (e.g. 18 for Inkling 2 Mini). */
	loopEnd?: number;
	/**
	 * Minimum slots reserved per bounded layer when budget allows
	 * (default `Math.max(topK, 32)` for `"loop-resident"`, `Math.max(topK, 16)` for `"loop-weighted"` / `"weighted"`).
	 */
	minBoundedSlots?: number;
}

export interface BoundedExpertSlotPlan {
	readonly numLayers: number;
	readonly expertsPerLayer: number;
	readonly topK: number;
	readonly policy: BoundedExpertPlacementPolicy | "custom";
	readonly slotsByLayer: readonly number[];
	readonly bytesPerExpertByLayer: readonly number[];
	readonly totalSlots: number;
	readonly totalExperts: number;
	readonly fullyResidentLayers: number;
	readonly boundedLayers: number;
	readonly allocatedExpertGpuBytes: number;
	readonly fullResidentExpertGpuBytes: number;
	readonly savedExpertGpuBytes: number;
	/** True when at least one layer has `slotsByLayer[l] < expertsPerLayer`. */
	readonly isBounded: boolean;
}

export interface BoundedSlotAssignment {
	readonly expertId: number;
	readonly slot: number;
	/** Previous expert evicted from `slot`, or `-1` if the slot was empty. */
	readonly evictedExpert: number;
}

export interface BoundedResolvePlan {
	readonly hits: readonly { readonly expertId: number; readonly slot: number }[];
	readonly assignments: readonly BoundedSlotAssignment[];
	/** Logical visit-tick behavior carried from `planResolve` into `commitResolve` (default `true`). */
	readonly advanceVisitTick?: boolean;
	/** Logical visit-tick increment carried from `planResolve` into `commitResolve` (default `1` when advancing). */
	readonly visitTickDelta?: number;
	/** Optional per-expert `"hybrid"` score weights computed from prefill prompt counts. */
	readonly scoreBoosts?: ReadonlyMap<number, number>;
}

export interface PrefetchedBoundedWave {
	readonly layerIdx: number;
	readonly planesByExpert: ReadonlyMap<number, readonly Uint8Array[]>;
	readonly readMs: number;
	/**
	 * Release retained JS plane staging buffers held by this prefetch handle so peak live JS
	 * staging stays strictly bounded (`<= maxColdExpertsPerFetchBatch`) across subsequent
	 * micro-batches or discarded prefetches.
	 */
	release?: () => void;
}

export interface BoundedExpertCacheStats {
	readonly policy: BoundedExpertPlacementPolicy | "custom";
	readonly numLayers: number;
	readonly expertsPerLayer: number;
	readonly totalSlots: number;
	readonly totalExperts: number;
	readonly fullyResidentLayers: number;
	readonly boundedLayers: number;
	readonly allocatedExpertGpuBytes: number;
	readonly fullResidentExpertGpuBytes: number;
	readonly savedExpertGpuBytes: number;
	readonly hits: number;
	readonly misses: number;
	/** Committed decode slot writes only. Total misses also include prefill waves. */
	readonly decodeMisses: number;
	readonly decodeReadbackCount: number;
	readonly hitRate: number;
	readonly evictions: number;
	readonly bytesRead: number;
	readonly readbackCount: number;
	readonly readbackMs: number;
	readonly coldLoadMs: number;
	/**
	 * Store-wide bulk ranges completed by the File fallback since the last reset. Includes non-expert
	 * reads on the same store. Absent when the reader cannot report it.
	 */
	readonly fileFallbackReads?: number;
	readonly writeBufferMs: number;
	readonly decodeVisits: number;
	readonly boundedDecodeVisits: number;
	readonly prefillVisits: number;
	readonly prefillWaves: number;
	readonly evictionPolicy?: BoundedExpertEvictionPolicy;
	/** Active visit half-life (`8` fast half-life for default dual-timescale `"hybrid"`, explicit value for single-EMA `"hybrid"`, fixed at `64` for `"expert-history"`). */
	readonly hybridHalfLife?: number;
	/** True when default persistent dual-timescale `"hybrid"` EMA (`fast HL=8/cap=10 + 0.35 * slow HL=48/cap=48`) is active. */
	readonly hybridDualTimescale?: boolean;
	/** Slow-timescale visit half-life (`48`) when `hybridDualTimescale` is true. */
	readonly hybridSlowHalfLife?: number;
	readonly perLayerCapacity: readonly number[];
	readonly perLayerResident: readonly number[];
}

export const BOUNDED_EXPERT_TRACE_DEFAULT_MAX_EVENTS = 4096;
export const BOUNDED_EXPERT_TRACE_MAX_EVENTS_CAP = 16384;
export const BOUNDED_EXPERT_TRACE_DEFAULT_MAX_RAW_IDS = 65536;
export const BOUNDED_EXPERT_TRACE_MAX_RAW_IDS_CAP = 262144;

export interface BoundedExpertChoiceTraceEvent {
	/** Monotonic zero-based sequence number across prefill & decode visits in this capture. */
	readonly seq: number;
	readonly phase: "prefill" | "decode";
	readonly layerIdx: number;
	/** Number of routed tokens represented by `rawExpertIds` (`rawExpertIds.length / topK`, floored at 1). */
	readonly tokens: number;
	readonly topK: number;
	/** Raw top-k expert IDs copied from CPU before GPU slot mapping (flattened `[tokens * topK]`). */
	readonly rawExpertIds: readonly number[];
}

export interface BoundedExpertChoiceTraceOptions {
	/** Maximum trace events retained before stopping capture and flagging truncation (default 4096, max 16384). */
	readonly maxEvents?: number;
	/** Maximum raw expert IDs retained across all events (default 65536, max 262144). */
	readonly maxRawIds?: number;
}

export interface BoundedExpertChoiceTraceCapture {
	readonly active: boolean;
	readonly numLayers: number;
	readonly expertsPerLayer: number;
	readonly topK: number;
	readonly policy: BoundedExpertSlotPlan["policy"];
	readonly evictionPolicy: BoundedExpertEvictionPolicy;
	readonly perLayerCapacity: readonly number[];
	/** Layers where `needsResolution(layerIdx)` was false (fully resident, so router IDs are not read back to CPU). */
	readonly untracedLayers: readonly number[];
	readonly maxEvents: number;
	readonly maxRawIds: number;
	readonly truncated: boolean;
	readonly incomplete: boolean;
	readonly incompleteReasons: readonly string[];
	readonly capturedEvents: number;
	readonly droppedEvents: number;
	readonly capturedRawIds: number;
	readonly droppedRawIds: number;
	readonly events: readonly BoundedExpertChoiceTraceEvent[];
}

export interface BoundedExpertController {
	/** Hold idle identity-slot uploads across foreground work, including gated GPU submissions. */
	readonly backgroundUploads?: { pause(): void; resume(): void };
	readonly numLayers: number;
	readonly expertsPerLayer: number;
	readonly plan: BoundedExpertSlotPlan;
	/**
	 * True when `layerIdx` requires router ID readback/remapping (either `capacity < expertsPerLayer`
	 * or a full-capacity progressive layer still missing unuploaded experts).
	 */
	needsResolution(layerIdx: number): boolean;
	/** True when `layerIdx` has a strictly bounded GPU slot table (`capacity < expertsPerLayer`). */
	isLayerBounded(layerIdx: number): boolean;
	layerCapacity(layerIdx: number): number;
	isResident(layerIdx: number, expertId: number): boolean;
	/** GPU slot currently holding `expertId` in `layerIdx`'s table, or -1 when it is not resident. */
	slotOf(layerIdx: number, expertId: number): number;
	/** Monotonic per-layer version bumped only when a slot assignment changes (0 writes on all-hit GPU syncs). */
	layerTableVersion(layerIdx: number): number;
	/** Copy `layerIdx`'s `expertId -> slot | missSentinel` table into `out` (length `>= expertsPerLayer`). */
	copyLayerSlotTable(layerIdx: number, out: Uint32Array, missSentinel?: number): void;
	/**
	 * Replay one GPU-verified all-hit decode visit (e.g. Track 6e `HitLog`) onto `layerIdx`'s cache
	 * so hit counters and hybrid/LRU eviction metadata stay bit-for-bit aligned with CPU decode.
	 * If a cold load for this layer is still between plan and commit, the named experts stay in
	 * their slots: that load does not overwrite them, and it fails instead of installing the miss.
	 */
	recordGpuDecodeHits(layerIdx: number, expertIds: ArrayLike<number>): void;
	/**
	 * Ensure all decode `expertIds` (length `<= topK <= capacity`) are resident in `layerIdx`'s
	 * GPU slot table and return a `Uint32Array` of matching slot indices in `[0, capacity)`.
	 */
	ensureAndMapDecode(
		layerIdx: number,
		expertIds: Uint32Array,
		opts?: { signal?: AbortSignal },
	): Promise<Uint32Array>;
	/**
	 * Partition the unique experts referenced by batched prefill `rawRouteIds` (`[T * topK]`)
	 * into disjoint waves that respect both slot capacity and the cold-read limit, placing
	 * already-resident experts in Wave 0 so they are never evicted before use.
	 */
	planPrefillWaves(layerIdx: number, rawRouteIds: Uint32Array): readonly (readonly number[])[];
	/**
	 * Track 6i: Read-only OPFS/Range prefetch for a future prefill wave (`waves[w + 1]`) so SSD/pack
	 * reads overlap with the GPU execution of `waves[w]`. Never mutates GPU buffers or cache slots;
	 * pass the resolved handle into `ensureWaveAndMap(..., { prefetched })` after `onSubmittedWorkDone()`.
	 */
	prefetchPrefillWave?(
		layerIdx: number,
		waveExperts: readonly number[],
		opts?: { signal?: AbortSignal },
	): Promise<PrefetchedBoundedWave>;
	/**
	 * Load any missing experts in `waveExperts` into `layerIdx`'s GPU slots (two-phase abort-safe)
	 * and return a remapped `Uint32Array(rawRouteIds.length)` where pairs in `waveExperts` carry
	 * their GPU slot `[0, capacity)` and all other pairs carry `BOUNDED_PREFILL_SKIP_SENTINEL` (`255`).
	 */
	ensureWaveAndMap(
		layerIdx: number,
		waveExperts: readonly number[],
		rawRouteIds: Uint32Array,
		opts?: { signal?: AbortSignal; prefetched?: PrefetchedBoundedWave },
	): Promise<Uint32Array>;
	/** Record one GPU->CPU router ID readback latency sample (separating readback sync time from cold OPFS reads). */
	recordReadback(ms: number, phase?: "decode" | "prefill"): void;
	getStats(): BoundedExpertCacheStats;
	resetStats(): void;
	/**
	 * Opt-in local raw top-k expert-choice trace capture (off by default, zero extra GPU readbacks).
	 * Copies CPU-resident raw expert IDs at `planPrefillWaves` and `ensureAndMapDecode` before slot mapping.
	 */
	startExpertChoiceTrace(opts?: BoundedExpertChoiceTraceOptions): void;
	/** Finish and return the captured bounded expert-choice trace (clearing internal buffers), or `null` if inactive. */
	stopExpertChoiceTrace(): BoundedExpertChoiceTraceCapture | null;
	/** Permanently stop further GPU writes (called from `InklingRealEngine.destroy()`). */
	stop(): void;
}

function assertSafeInt(name: string, val: number, min: number, max = Number.MAX_SAFE_INTEGER): void {
	if (!Number.isSafeInteger(val) || val < min || val > max) {
		throw new RangeError(`${name} (${val}) must be a safe integer in [${min}, ${max}]`);
	}
}

/**
 * Logical visit-tick advance for one multi-token `"hybrid"` wave visit (`ensureWaveAndMap`).
 * Single-token `K=1` decode advances by `1` (`DEFAULT_BOUNDED_HYBRID_HALF_LIFE = 16` tokens);
 * multi-token speculative verify (`W=2..8`) and prefill chunks scale by `0.5 * tokens` (floored
 * at `1`) so exponential decay stays calibrated to accepted token age rather than visit count.
 */
export function computeHybridBatchVisitTickDelta(rawRouteIdCount: number, topK: number): number {
	if (!Number.isSafeInteger(rawRouteIdCount) || rawRouteIdCount < 0) {
		throw new RangeError(`rawRouteIdCount (${rawRouteIdCount}) must be a non-negative safe integer`);
	}
	assertSafeInt("topK", topK, 1, BOUNDED_MAX_EXPERTS_PER_LAYER);
	const tokens = Math.max(1, Math.floor(rawRouteIdCount / topK));
	return Math.max(1, tokens * 0.5);
}

/**
 * Plan exact per-layer GPU expert slot capacities under a strict byte ceiling (`maxExpertGpuBytes`)
 * or explicit per-layer quotas (`slotsByLayer`). Fail-closed on infeasible budgets or invalid inputs.
 */
export function planBoundedExpertSlots(opts: BoundedExpertSlotPlanOptions): BoundedExpertSlotPlan {
	const { numLayers, expertsPerLayer, topK, bytesPerExpertByLayer } = opts;
	assertSafeInt("numLayers", numLayers, 1, 512);
	assertSafeInt("expertsPerLayer", expertsPerLayer, 1, BOUNDED_MAX_EXPERTS_PER_LAYER);
	assertSafeInt("topK", topK, 1, expertsPerLayer);
	if (bytesPerExpertByLayer.length !== numLayers) {
		throw new RangeError(
			`bytesPerExpertByLayer length (${bytesPerExpertByLayer.length}) must equal numLayers (${numLayers})`,
		);
	}
	const expertBytes = new Array<number>(numLayers);
	let fullBytes = 0;
	let minBytes = 0;
	for (let l = 0; l < numLayers; l++) {
		const b = bytesPerExpertByLayer[l]!;
		assertSafeInt(`bytesPerExpertByLayer[${l}]`, b, 1);
		expertBytes[l] = b;
		fullBytes += b * expertsPerLayer;
		minBytes += b * topK;
	}

	if (opts.maxExpertGpuBytes !== undefined) {
		assertSafeInt("maxExpertGpuBytes", opts.maxExpertGpuBytes, 1);
	}

	if (opts.policy !== undefined) {
		if (
			opts.policy !== "loop-resident" &&
			opts.policy !== "uniform" &&
			opts.policy !== "loop-weighted" &&
			opts.policy !== "weighted" &&
			opts.policy !== "sync-aware"
		) {
			throw new RangeError(`Unknown boundedExpertPolicy "${String(opts.policy)}"`);
		}
	}
	// `"sync-aware"` uses Inkling 2 Mini's measured miss curve, layer weights and loop shape.
	const isInkling2Mini =
		numLayers === INKLING_2_MINI_LAYER_DEMAND_WEIGHTS.length &&
		expertsPerLayer === 128 &&
		opts.loopStart === 6 &&
		opts.loopEnd === 18;
	if (opts.policy === "sync-aware" && !isInkling2Mini) {
		throw new RangeError(`boundedExpertPolicy "sync-aware" needs Inkling 2 Mini's shape (24 layers, 128 experts, loop 6..18)`);
	}

	let validatedWeights: number[] | null = null;
	if (opts.layerWeights !== undefined) {
		if (opts.layerWeights.length !== numLayers) {
			throw new RangeError(
				`layerWeights length (${opts.layerWeights.length}) must equal numLayers (${numLayers})`,
			);
		}
		validatedWeights = new Array<number>(numLayers);
		for (let l = 0; l < numLayers; l++) {
			const w = opts.layerWeights[l]!;
			if (typeof w !== "number" || !Number.isFinite(w) || w <= 0) {
				throw new RangeError(`layerWeights[${l}] (${w}) must be a positive finite number`);
			}
			validatedWeights[l] = w;
		}
	}

	const resolveWeights = (): readonly number[] => {
		if (validatedWeights) return validatedWeights;
		if (numLayers === INKLING_2_MINI_LAYER_DEMAND_WEIGHTS.length) {
			return INKLING_2_MINI_LAYER_DEMAND_WEIGHTS;
		}
		return new Array<number>(numLayers).fill(1);
	};

	let slots: number[];
	let resolvedPolicy: BoundedExpertPlacementPolicy | "custom";

	if (opts.slotsByLayer !== undefined) {
		if (opts.slotsByLayer.length !== numLayers) {
			throw new RangeError(
				`slotsByLayer length (${opts.slotsByLayer.length}) must equal numLayers (${numLayers})`,
			);
		}
		slots = new Array<number>(numLayers);
		let allocated = 0;
		for (let l = 0; l < numLayers; l++) {
			const c = opts.slotsByLayer[l]!;
			assertSafeInt(`slotsByLayer[${l}]`, c, topK, expertsPerLayer);
			slots[l] = c;
			allocated += c * expertBytes[l]!;
		}
		if (opts.maxExpertGpuBytes !== undefined && allocated > opts.maxExpertGpuBytes) {
			throw new RangeError(
				`Custom slotsByLayer allocates ${allocated} B, exceeding maxExpertGpuBytes (${opts.maxExpertGpuBytes} B)`,
			);
		}
		resolvedPolicy = "custom";
	} else if (opts.maxExpertGpuBytes === undefined || opts.maxExpertGpuBytes >= fullBytes) {
		slots = new Array<number>(numLayers).fill(expertsPerLayer);
		resolvedPolicy = opts.policy ?? (validatedWeights ? "loop-weighted" : "loop-resident");
	} else {
		const budget = opts.maxExpertGpuBytes;
		if (budget < minBytes) {
			throw new RangeError(
				`maxExpertGpuBytes (${budget} B) is below minimum required ${minBytes} B (${topK} slots/layer across ${numLayers} layers)`,
			);
		}
		const highBudget = !(budget < fullBytes * BOUNDED_WEIGHTED_DEFAULT_BELOW_FULL_FRACTION);
		const syncAwareBudget = isInkling2Mini && !(budget < fullBytes * BOUNDED_SYNC_AWARE_DEFAULT_MIN_FULL_FRACTION);
		const defaultPolicy: BoundedExpertPlacementPolicy = validatedWeights
			? "loop-weighted"
			: isInkling2Mini
				? syncAwareBudget ? "sync-aware" : "weighted"
				: highBudget ? "loop-weighted" : "weighted";
		const requestedPolicy: BoundedExpertPlacementPolicy = opts.policy ?? defaultPolicy;
		slots = new Array<number>(numLayers).fill(topK);
		let remaining = budget - minBytes;

		const validLoopBounds =
			opts.loopStart !== undefined &&
			opts.loopEnd !== undefined &&
			Number.isSafeInteger(opts.loopStart) &&
			Number.isSafeInteger(opts.loopEnd) &&
			opts.loopStart >= 0 &&
			opts.loopEnd > opts.loopStart &&
			opts.loopEnd <= numLayers &&
			opts.loopEnd - opts.loopStart < numLayers;
		const hasLoopBlock =
			(requestedPolicy === "loop-resident" || requestedPolicy === "loop-weighted") && validLoopBounds;

		const fillRoundRobin = (layerIndices: readonly number[], cap: number): void => {
			for (;;) {
				let grew = false;
				for (const l of layerIndices) {
					const cost = expertBytes[l]!;
					if (slots[l]! < cap && cost <= remaining) {
						slots[l]!++;
						remaining -= cost;
						grew = true;
					}
				}
				if (!grew) break;
			}
		};

		// Strict prefix-stopping helpers for `"weighted"` and `"loop-weighted"`: every grant is chosen
		// from a budget-independent sequence and stops at the first unaffordable step (returning false
		// so later phases do not jump ahead), guaranteeing `slots[l](B2) >= slots[l](B1)` for all
		// `B2 >= B1 >= minBytes`, all positive weights, and all mixed `bytesPerExpertByLayer`.
		const fillRoundRobinStrict = (layerIndices: readonly number[], cap: number): boolean => {
			for (;;) {
				let anyBelow = false;
				for (const l of layerIndices) {
					if (slots[l]! >= cap) continue;
					anyBelow = true;
					const cost = expertBytes[l]!;
					if (cost > remaining) return false;
					slots[l]!++;
					remaining -= cost;
				}
				if (!anyBelow) return true;
			}
		};

		const fillWeightedStrict = (layerIndices: readonly number[], cap: number, weights: readonly number[]): boolean => {
			for (;;) {
				let best = -1;
				let bestScore = -1;
				let bestWeight = -1;
				for (const l of layerIndices) {
					const c = slots[l]!;
					if (c >= cap) continue;
					const cost = expertBytes[l]!;
					const w = weights[l]!;
					const score = w / ((c + 1) * cost);
					if (score > bestScore || (score === bestScore && (w > bestWeight || (w === bestWeight && l < best)))) {
						bestScore = score;
						bestWeight = w;
						best = l;
					}
				}
				if (best < 0) return true;
				const cost = expertBytes[best]!;
				if (cost > remaining) return false;
				slots[best]!++;
				remaining -= cost;
			}
		};

		if (hasLoopBlock) {
			const loopStart = opts.loopStart!;
			const loopEnd = opts.loopEnd!;
			const loopLayers: number[] = [];
			const nonLoopLayers: number[] = [];
			for (let l = 0; l < numLayers; l++) {
				if (l >= loopStart && l < loopEnd) loopLayers.push(l);
				else nonLoopLayers.push(l);
			}
			const isWeighted = requestedPolicy === "loop-weighted";
			const weightedFloor = Math.min(16, Math.floor(expertsPerLayer / 4));
			const defaultFloor = Math.min(expertsPerLayer, Math.max(topK, isWeighted ? weightedFloor : 32));
			const floorCap = opts.minBoundedSlots ?? defaultFloor;
			assertSafeInt("minBoundedSlots", floorCap, topK, expertsPerLayer);

			if (isWeighted) {
				const weights = resolveWeights();
				const promoteOrder = [...loopLayers].sort((a, b) => weights[b]! - weights[a]! || a - b);
				// Single budget-independent prefix sequence: balanced floor -> loop layers to E in descending
				// weight order -> D'Hondt weighted non-loop layers. Stops immediately on first unaffordable slot.
				if (fillRoundRobinStrict([...nonLoopLayers, ...loopLayers], floorCap)) {
					let loopComplete = true;
					for (const l of promoteOrder) {
						while (slots[l]! < expertsPerLayer) {
							const cost = expertBytes[l]!;
							if (cost > remaining) {
								loopComplete = false;
								break;
							}
							slots[l]!++;
							remaining -= cost;
						}
						if (!loopComplete) break;
					}
					if (loopComplete) {
						fillWeightedStrict(nonLoopLayers, expertsPerLayer, weights);
					}
				}
				resolvedPolicy = "loop-weighted";
			} else {
				// 1. Reserve a balanced floor across all layers so non-loop layers never starve.
				fillRoundRobin([...nonLoopLayers, ...loopLayers], floorCap);

				// 2. Promote whole looped layers to full residency (E slots = 0 readbacks on 3 visits/token!).
				for (const l of loopLayers) {
					const need = expertsPerLayer - slots[l]!;
					const cost = need * expertBytes[l]!;
					if (need > 0 && cost <= remaining) {
						slots[l] = expertsPerLayer;
						remaining -= cost;
					}
				}

				// 3. Distribute any remaining budget across remaining non-full loop layers, then non-loop layers.
				fillRoundRobin(loopLayers, expertsPerLayer);
				fillRoundRobin(nonLoopLayers, expertsPerLayer);
				resolvedPolicy = "loop-resident";
			}
		} else if (requestedPolicy === "sync-aware") {
			// Minimize expected misses + readbacks. Q25 and Q3 have different byte costs, so solve each
			// size separately and combine their slot counts under the byte budget. Unlike the
			// prefix-filled policies, a bigger budget can shrink a layer when it lets another become fully resident.
			const weights = resolveWeights();
			const { a, p, q } = INKLING_2_MINI_MISS_CURVE;
			const floorCap =
				opts.minBoundedSlots ?? Math.min(expertsPerLayer, Math.max(topK, Math.min(16, Math.floor(expertsPerLayer / 4))));
			assertSafeInt("minBoundedSlots", floorCap, topK, expertsPerLayer);
			const large = Math.max(...expertBytes);
			// More than two sizes: retain the conservative largest-slot bound.
			const small = new Set(expertBytes).size === 2 ? Math.min(...expertBytes) : large;
			const cheap: number[] = [];
			const costly: number[] = [];
			for (let l = 0; l < numLayers; l++) {
				if (small < large && expertBytes[l] === small) cheap.push(l);
				else costly.push(l);
			}
			if (budget < floorCap * (cheap.length * small + costly.length * large)) {
				fillRoundRobinStrict(Array.from({ length: numLayers }, (_, i) => i), floorCap);
			} else {
				// Keep every feasible path finite, even if an explicit finite weight
				// would overflow when raised to the miss-curve exponent.
				const maxLayerCost = Number.MAX_VALUE / (2 * numLayers);
				const solve = (layers: number[], price: number) => {
					const span = Math.min(layers.length * expertsPerLayer, Math.floor(budget / price)) + 1;
					let best = new Float64Array(span).fill(Infinity);
					best[0] = 0;
					const picks: Uint8Array[] = [];
					for (const l of layers) {
						const visits = l >= 6 && l < 18 ? INKLING_2_MINI_LOOP_PASSES : 1;
						const layerCost = new Float64Array(expertsPerLayer + 1);
						for (let c = floorCap; c < expertsPerLayer; c++) {
							const x = c / expertsPerLayer;
							const misses = weights[l]! ** 2.5 * a * (1 - x) ** p / x ** q;
							layerCost[c] = Math.min(maxLayerCost, misses + BOUNDED_SYNC_COST_IN_MISSES * visits);
						}
						const next = new Float64Array(span).fill(Infinity);
						const pick = new Uint8Array(span);
						for (let u = 0; u < span; u++) {
							const before = best[u]!;
							if (before === Infinity) continue;
							for (let c = floorCap; c <= expertsPerLayer && u + c < span; c++) {
								const v = before + layerCost[c]!;
								if (v < next[u + c]!) {
									next[u + c] = v;
									pick[u + c] = c;
								}
							}
						}
						picks.push(pick);
						best = next;
					}
					const restore = (used: number) => {
						for (let i = layers.length - 1; i >= 0; i--) {
							const c = picks[i]![used]!;
							slots[layers[i]!] = c;
							used -= c;
						}
					};
					return { best, restore };
				};
				const largePlan = solve(costly, large);
				const smallPlan = solve(cheap, small);
				// Extra slots never increase a layer's cost. For each large count, take as many
				// small slots as fit. With one size, this is the original ascending count scan.
				let largeCount = 0;
				let smallCount = 0;
				let minCost = Infinity;
				for (let i = costly.length * floorCap; i < largePlan.best.length; i++) {
					const j = Math.min(smallPlan.best.length - 1, Math.floor((budget - i * large) / small));
					if (j < cheap.length * floorCap) break;
					const cost = largePlan.best[i]! + smallPlan.best[j]!;
					if (cost < minCost) {
						minCost = cost;
						largeCount = i;
						smallCount = j;
					}
				}
				largePlan.restore(largeCount);
				smallPlan.restore(smallCount);
			}
			resolvedPolicy = "sync-aware";
		} else if (requestedPolicy === "weighted" || requestedPolicy === "loop-weighted") {
			const allLayers = Array.from({ length: numLayers }, (_, i) => i);
			const weights = resolveWeights();
			const floorCap =
				opts.minBoundedSlots ?? Math.min(expertsPerLayer, Math.max(topK, Math.min(16, Math.floor(expertsPerLayer / 4))));
			assertSafeInt("minBoundedSlots", floorCap, topK, expertsPerLayer);
			if (fillRoundRobinStrict(allLayers, floorCap)) {
				fillWeightedStrict(allLayers, expertsPerLayer, weights);
			}
			resolvedPolicy = "weighted";
		} else {
			const allLayers = Array.from({ length: numLayers }, (_, i) => i);
			fillRoundRobin(allLayers, expertsPerLayer);
			resolvedPolicy = "uniform";
		}
	}

	let totalSlots = 0;
	let fullyResidentLayers = 0;
	let allocatedExpertGpuBytes = 0;
	for (let l = 0; l < numLayers; l++) {
		const c = slots[l]!;
		totalSlots += c;
		if (c === expertsPerLayer) fullyResidentLayers++;
		allocatedExpertGpuBytes += c * expertBytes[l]!;
	}
	const totalExperts = numLayers * expertsPerLayer;
	return {
		numLayers,
		expertsPerLayer,
		topK,
		policy: resolvedPolicy,
		slotsByLayer: slots,
		bytesPerExpertByLayer: expertBytes,
		totalSlots,
		totalExperts,
		fullyResidentLayers,
		boundedLayers: numLayers - fullyResidentLayers,
		allocatedExpertGpuBytes,
		fullResidentExpertGpuBytes: fullBytes,
		savedExpertGpuBytes: fullBytes - allocatedExpertGpuBytes,
		isBounded: totalSlots < totalExperts,
	};
}

/**
 * Deterministic per-layer GPU expert slot cache with scan-resistant hybrid (decayed frequency + LRU)
 * or plain LRU eviction, current-step protection, and two-phase commit (pure `planResolve` followed
 * by atomic `commitResolve`).
 */
export class LayerExpertSlotCache {
	readonly layerIdx: number;
	readonly expertsPerLayer: number;
	readonly capacity: number;
	readonly isBounded: boolean;
	readonly evictionPolicy: BoundedExpertEvictionPolicy;
	readonly hybridHalfLife: number;
	readonly hybridMaxScore: number;
	readonly hybridDualTimescale: boolean;
	readonly hybridSlowHalfLife: number | null;
	readonly hybridSlowMaxScore: number | null;
	readonly hybridSlowWeight: number;

	private readonly expertToSlot: Int32Array;
	private readonly slotToExpert: Int32Array;
	private readonly slotLastUse: Float64Array;
	private readonly lastVisit: Float64Array;
	private readonly scores: Float64Array;
	private readonly slowScores: Float64Array | null;
	private readonly persistHistory: boolean;
	private readonly fastHalfLife: number;
	private readonly fastMaxScore: number;
	private readonly slowHalfLife: number;
	private readonly slowMaxScore: number;
	private readonly slowWeight: number;
	private useTick = 0;
	private visitTick = 0;
	private residentCount = 0;
	private version = 0;

	hits = 0;
	misses = 0;
	evictions = 0;

	constructor(
		layerIdx: number,
		expertsPerLayer: number,
		capacity: number,
		opts: LayerExpertSlotCacheOptions = {},
	) {
		assertSafeInt("layerIdx", layerIdx, 0, 511);
		assertSafeInt("expertsPerLayer", expertsPerLayer, 1, BOUNDED_MAX_EXPERTS_PER_LAYER);
		assertSafeInt("capacity", capacity, 1, expertsPerLayer);
		const resolved = resolveBoundedEvictionPolicy(opts);
		const { evictionPolicy, hybridHalfLife, hybridMaxScore, hybridDualTimescale } = resolved;
		this.layerIdx = layerIdx;
		this.expertsPerLayer = expertsPerLayer;
		this.capacity = capacity;
		this.isBounded = capacity < expertsPerLayer;
		this.evictionPolicy = evictionPolicy;
		this.hybridHalfLife = hybridHalfLife;
		this.hybridMaxScore = hybridMaxScore;
		this.hybridDualTimescale = hybridDualTimescale;
		this.hybridSlowHalfLife = resolved.hybridSlowHalfLife;
		this.hybridSlowMaxScore = resolved.hybridSlowMaxScore;
		this.hybridSlowWeight = resolved.hybridSlowWeight;
		this.persistHistory = evictionPolicy === "expert-history" || hybridDualTimescale;
		this.fastHalfLife = hybridHalfLife;
		this.fastMaxScore = hybridDualTimescale ? DEFAULT_BOUNDED_HYBRID_FAST_MAX_SCORE : hybridMaxScore;
		this.slowHalfLife = resolved.hybridSlowHalfLife ?? 0;
		this.slowMaxScore = resolved.hybridSlowMaxScore ?? 0;
		this.slowWeight = resolved.hybridSlowWeight;
		this.expertToSlot = new Int32Array(expertsPerLayer).fill(-1);
		this.slotToExpert = new Int32Array(capacity).fill(-1);
		this.slotLastUse = new Float64Array(capacity);
		const size = this.persistHistory ? expertsPerLayer : capacity;
		this.lastVisit = new Float64Array(size);
		this.scores = new Float64Array(size);
		this.slowScores = hybridDualTimescale ? new Float64Array(size) : null;
	}

	// Only index occupied slots. Invalidation clears the score even when eviction would retain it.
	private scoreIndex(slot: number): number {
		return this.persistHistory ? this.slotToExpert[slot]! : slot;
	}

	private decayedScore(index: number, atVisitTick: number): number {
		const delta = atVisitTick - this.lastVisit[index]!;
		const fast = this.scores[index]! * (delta <= 0 ? 1 : Math.pow(0.5, delta / this.fastHalfLife));
		if (!this.slowScores) return fast;
		const slow = this.slowScores[index]! * (delta <= 0 ? 1 : Math.pow(0.5, delta / this.slowHalfLife));
		return fast + this.slowWeight * slow;
	}

	private decayedSlotScore(slot: number, atVisitTick: number): number {
		return this.decayedScore(this.scoreIndex(slot), atVisitTick);
	}

	private touchSlot(slot: number, boost: number, assigned = false): void {
		const i = this.scoreIndex(slot);
		const delta = this.visitTick - this.lastVisit[i]!;
		const keepPrior = !assigned || this.persistHistory;
		const priorFast = keepPrior
			? this.scores[i]! * (delta <= 0 ? 1 : Math.pow(0.5, delta / this.fastHalfLife))
			: 0;
		this.scores[i] = Math.min(this.fastMaxScore, priorFast + boost);
		if (this.slowScores) {
			const priorSlow = keepPrior
				? this.slowScores[i]! * (delta <= 0 ? 1 : Math.pow(0.5, delta / this.slowHalfLife))
				: 0;
			this.slowScores[i] = Math.min(this.slowMaxScore, priorSlow + boost);
		}
		this.lastVisit[i] = this.visitTick;
		this.slotLastUse[slot] = ++this.useTick;
	}

	get resident(): number {
		return this.residentCount;
	}

	/** Monotonic version incremented only when `expertToSlot` changes (seed or miss commit). */
	get tableVersion(): number {
		return this.version;
	}

	/** True when this layer still requires router ID resolution (bounded OR full-capacity with cold experts). */
	get needsResolution(): boolean {
		return this.isBounded || this.residentCount < this.expertsPerLayer;
	}

	isResident(expertId: number): boolean {
		if (!Number.isInteger(expertId) || expertId < 0 || expertId >= this.expertsPerLayer) return false;
		return this.expertToSlot[expertId]! >= 0;
	}

	slotOf(expertId: number): number {
		if (!Number.isInteger(expertId) || expertId < 0 || expertId >= this.expertsPerLayer) {
			throw new RangeError(`Expert index ${expertId} out of bounds [0, ${this.expertsPerLayer})`);
		}
		return this.expertToSlot[expertId]!;
	}

	/** Copy `expertId -> gpuSlot | missSentinel` into `out` (for Track 6e GPU slot-table sync). */
	copySlotTable(out: Uint32Array, missSentinel = 0xffffffff): void {
		if (out.length < this.expertsPerLayer) {
			throw new RangeError(
				`copySlotTable output length (${out.length}) must be >= expertsPerLayer (${this.expertsPerLayer})`,
			);
		}
		for (let e = 0; e < this.expertsPerLayer; e++) {
			const s = this.expertToSlot[e]!;
			out[e] = s >= 0 ? s : missSentinel;
		}
	}

	/**
	 * Snapshot prompt occurrence counts plus decayed warm-slot retention scores at the start of a
	 * bounded prefill chunk so cold waves evict low-priority slots instead of trashing hot experts.
	 */
	computePrefillRetentionPriority(rawRouteIds: Uint32Array): { counts: Int32Array; priority: Float64Array } {
		const counts = new Int32Array(this.expertsPerLayer);
		for (let i = 0; i < rawRouteIds.length; i++) {
			const e = rawRouteIds[i]!;
			if (e < this.expertsPerLayer) counts[e] = counts[e]! + 1;
		}
		const priority = new Float64Array(this.expertsPerLayer);
		for (let e = 0; e < this.expertsPerLayer; e++) priority[e] = counts[e]!;
		const nextTick = this.visitTick + 1;
		for (let s = 0; s < this.capacity; s++) {
			const occupant = this.slotToExpert[s]!;
			if (occupant >= 0) {
				priority[occupant] = priority[occupant]! + this.decayedSlotScore(s, nextTick);
			}
		}
		return { counts, priority };
	}

	/** Mark every expert `0..E-1` as resident at its identity slot (`slot === expertId`). Only valid when `!isBounded`. */
	seedIdentityAll(): void {
		if (this.isBounded) {
			throw new Error(`Cannot seed identity residency on bounded layer ${this.layerIdx} (capacity ${this.capacity} < ${this.expertsPerLayer})`);
		}
		for (let e = 0; e < this.expertsPerLayer; e++) {
			this.expertToSlot[e] = e;
			this.slotToExpert[e] = e;
			this.slotLastUse[e] = ++this.useTick;
			this.lastVisit[e] = this.visitTick;
			this.scores[e] = 1;
			if (this.slowScores) this.slowScores[e] = 1;
		}
		this.residentCount = this.expertsPerLayer;
		this.version++;
	}

	/**
	 * Reserve a slot for an expert loaded during initial warm-up.
	 * On full-capacity layers (`!isBounded`), always assigns identity slot `expertId`.
	 * On bounded layers, assigns the next free slot (or returns existing slot if already seeded),
	 * or returns `-1` if the cache is already full.
	 */
	seedSlot(expertId: number): number {
		assertSafeInt("expertId", expertId, 0, this.expertsPerLayer - 1);
		const existing = this.expertToSlot[expertId]!;
		if (existing >= 0) return existing;
		let slot = -1;
		if (!this.isBounded) {
			slot = expertId;
		} else {
			for (let s = 0; s < this.capacity; s++) {
				if (this.slotToExpert[s] === -1) {
					slot = s;
					break;
				}
			}
		}
		if (slot < 0) return -1;
		this.expertToSlot[expertId] = slot;
		this.slotToExpert[slot] = expertId;
		this.slotLastUse[slot] = ++this.useTick;
		const i = this.scoreIndex(slot);
		this.lastVisit[i] = this.visitTick;
		this.scores[i] = 1;
		if (this.slowScores) this.slowScores[i] = 1;
		this.residentCount++;
		this.version++;
		return slot;
	}

	/**
	 * Pure Phase-1 planner: validates `requestedExperts`, protects every requested expert from
	 * eviction, and selects target slots (identity slot on full-capacity layers, free slot first
	 * then hybrid/LRU non-protected slot on bounded layers) WITHOUT mutating cache state.
	 */
	planResolve(requestedExperts: Iterable<number>, opts: BoundedResolveOptions = {}): BoundedResolvePlan {
		const unique: number[] = [];
		const seen = new Set<number>();
		for (const e of requestedExperts) {
			if (!Number.isInteger(e) || e < 0 || e >= this.expertsPerLayer) {
				throw new RangeError(`Expert index ${e} out of bounds [0, ${this.expertsPerLayer})`);
			}
			if (seen.has(e)) continue;
			seen.add(e);
			unique.push(e);
		}
		if (unique.length > this.capacity) {
			throw new RangeError(
				`Layer ${this.layerIdx} requested ${unique.length} unique experts, exceeding slot capacity ${this.capacity}`,
			);
		}

		if (opts.visitTickDelta !== undefined && (!Number.isFinite(opts.visitTickDelta) || opts.visitTickDelta < 0)) {
			throw new RangeError(`visitTickDelta (${opts.visitTickDelta}) must be a finite non-negative number`);
		}
		if (opts.advanceVisitTick === false && opts.visitTickDelta !== undefined && opts.visitTickDelta !== 0) {
			throw new RangeError(
				`Conflicting resolve options: advanceVisitTick=false with non-zero visitTickDelta (${opts.visitTickDelta})`,
			);
		}
		const visitTickDelta = opts.advanceVisitTick === false ? 0 : (opts.visitTickDelta ?? 1);
		const nextTick = this.visitTick + visitTickDelta;
		const useHybrid = this.evictionPolicy !== "lru";
		const priorityByExpert = useHybrid ? opts.priorityByExpert : undefined;
		if (priorityByExpert !== undefined && priorityByExpert.length < this.expertsPerLayer) {
			throw new RangeError(
				`priorityByExpert length (${priorityByExpert.length}) must be >= expertsPerLayer (${this.expertsPerLayer})`,
			);
		}
		const promptCounts = useHybrid ? opts.promptCounts : undefined;
		if (promptCounts !== undefined && promptCounts.length < this.expertsPerLayer) {
			throw new RangeError(
				`promptCounts length (${promptCounts.length}) must be >= expertsPerLayer (${this.expertsPerLayer})`,
			);
		}

		const hits: Array<{ expertId: number; slot: number }> = [];
		const misses: number[] = [];
		for (const e of unique) {
			const s = this.expertToSlot[e]!;
			if (s >= 0) hits.push({ expertId: e, slot: s });
			else misses.push(e);
		}

		const assignments: BoundedSlotAssignment[] = [];
		if (misses.length > 0) {
			let freeSlot = 0;
			let victims: { slot: number; priority: number; score: number; tick: number }[] | undefined;
			const claimedSlots = new Uint8Array(this.capacity);
			for (const h of hits) claimedSlots[h.slot] = 1;

			for (const e of misses) {
				let chosen = -1;
				if (!this.isBounded) {
					chosen = e;
				} else {
					// Slots only become claimed during planning, so each free slot needs one scan.
					while (freeSlot < this.capacity && this.slotToExpert[freeSlot] !== -1) freeSlot++;
					if (freeSlot < this.capacity) chosen = freeSlot++;
					if (chosen < 0) {
						if (priorityByExpert !== undefined) {
							// A prompt wave shares one priority snapshot and tick. Sort once so pop() returns the lowest priority.
							if (!victims) {
								victims = [];
								for (let s = 0; s < this.capacity; s++) {
									if (claimedSlots[s]) continue;
									const raw = priorityByExpert[this.slotToExpert[s]!]!;
									victims.push({
										slot: s,
										priority: Number.isFinite(raw) ? raw : 0,
										score: this.decayedSlotScore(s, nextTick),
										tick: this.slotLastUse[s]!,
									});
								}
								victims.sort((a, b) => b.priority - a.priority || b.score - a.score || b.tick - a.tick || b.slot - a.slot);
							}
							chosen = victims.pop()?.slot ?? -1;
						} else if (useHybrid) {
							let bestScore = Infinity;
							let bestTick = Infinity;
							for (let s = 0; s < this.capacity; s++) {
								if (claimedSlots[s]) continue;
								const occupant = this.slotToExpert[s]!;
								if (occupant >= 0 && seen.has(occupant)) continue;
								const score = this.decayedSlotScore(s, nextTick);
								const t = this.slotLastUse[s]!;
								if (score < bestScore || (score === bestScore && t < bestTick)) {
									bestScore = score;
									bestTick = t;
									chosen = s;
								}
							}
						} else {
							let bestTick = Infinity;
							for (let s = 0; s < this.capacity; s++) {
								if (claimedSlots[s]) continue;
								const occupant = this.slotToExpert[s]!;
								if (occupant >= 0 && seen.has(occupant)) continue;
								const t = this.slotLastUse[s]!;
								if (t < bestTick) {
									bestTick = t;
									chosen = s;
								}
							}
						}
					}
				}
				if (chosen < 0) {
					throw new Error(
						`Layer ${this.layerIdx} failed to allocate slot for expert ${e} (capacity=${this.capacity}, unique=${unique.length})`,
					);
				}
				claimedSlots[chosen] = 1;
				assignments.push({
					expertId: e,
					slot: chosen,
					evictedExpert: this.slotToExpert[chosen]!,
				});
			}
		}

		let scoreBoosts: Map<number, number> | undefined;
		if (promptCounts !== undefined) {
			scoreBoosts = new Map<number, number>();
			for (const e of unique) {
				const rawCount = promptCounts[e]!;
				const count = Number.isFinite(rawCount) && rawCount > 0 ? rawCount : 1;
				const hitCap =
					this.expertToSlot[e]! >= 0
						? (this.hybridDualTimescale ? DEFAULT_BOUNDED_HYBRID_MAX_SCORE : this.hybridMaxScore)
						: DEFAULT_BOUNDED_PREFILL_SCORE_CAP;
			scoreBoosts.set(e, Math.min(hitCap, Math.max(1, Math.log2(1 + count))));
			}
		}

		return {
			hits,
			assignments,
			...(visitTickDelta === 0 ? { advanceVisitTick: false } : {}),
			...(visitTickDelta !== 1 ? { visitTickDelta } : {}),
			...(scoreBoosts ? { scoreBoosts } : {}),
		};
	}

	/**
	 * Synchronous Phase-2 commit: atomically applies a `planResolve()` result to slot tables and
	 * telemetry counters. Call only after all OPFS/Range reads succeed and right alongside GPU uploads.
	 */
	commitResolve(plan: BoundedResolvePlan): void {
		for (const h of plan.hits) {
			if (this.expertToSlot[h.expertId] !== h.slot || this.slotToExpert[h.slot] !== h.expertId) {
				throw new Error(
					`Stale resolve plan on layer ${this.layerIdx}: hit expert ${h.expertId} is no longer in slot ${h.slot}`,
				);
			}
		}
		for (const a of plan.assignments) {
			if (this.expertToSlot[a.expertId] !== -1) {
				throw new Error(
					`Stale resolve plan on layer ${this.layerIdx}: expert ${a.expertId} is already resident in slot ${this.expertToSlot[a.expertId]}`,
				);
			}
			if (this.slotToExpert[a.slot] !== a.evictedExpert) {
				throw new Error(
					`Stale resolve plan on layer ${this.layerIdx}: slot ${a.slot} occupant changed (expected ${a.evictedExpert}, found ${this.slotToExpert[a.slot]})`,
				);
			}
		}
		const tickDelta =
			plan.visitTickDelta !== undefined
				? plan.visitTickDelta
				: plan.advanceVisitTick === false
					? 0
					: 1;
		if (!Number.isFinite(tickDelta) || tickDelta < 0) {
			throw new RangeError(`Invalid resolve plan visitTickDelta (${tickDelta})`);
		}
		if (plan.advanceVisitTick === false && tickDelta !== 0) {
			throw new RangeError(
				`Conflicting resolve plan: advanceVisitTick=false with non-zero visitTickDelta (${tickDelta})`,
			);
		}
		if (tickDelta > 0) this.visitTick += tickDelta;
		for (const h of plan.hits) {
			this.touchSlot(h.slot, plan.scoreBoosts?.get(h.expertId) ?? 1);
			this.hits++;
		}
		for (const a of plan.assignments) {
			const prev = this.slotToExpert[a.slot]!;
			if (prev >= 0) {
				this.expertToSlot[prev] = -1;
				this.evictions++;
			} else {
				this.residentCount++;
			}
			this.slotToExpert[a.slot] = a.expertId;
			this.expertToSlot[a.expertId] = a.slot;
			this.touchSlot(a.slot, plan.scoreBoosts?.get(a.expertId) ?? 1, true);
			this.misses++;
		}
		if (plan.assignments.length > 0) this.version++;
	}

	/** Invalidate a slot whose plane uploads may have stopped midway. */
	invalidateSlot(slot: number): void {
		assertSafeInt("slot", slot, 0, this.capacity - 1);
		const expertId = this.slotToExpert[slot]!;
		if (expertId < 0) return;
		const i = this.scoreIndex(slot);
		this.scores[i] = 0;
		if (this.slowScores) this.slowScores[i] = 0;
		this.lastVisit[i] = 0;
		this.slotLastUse[slot] = 0;
		this.expertToSlot[expertId] = -1;
		this.slotToExpert[slot] = -1;
		this.residentCount--;
		this.version++;
	}

	/**
	 * Atomically record one GPU-verified all-hit decode visit (zero misses, zero slot writes).
	 * Validates all expert IDs and residency before mutating any state so a corrupt/stale log fails cleanly.
	 */
	recordAllHitDecode(expertIds: ArrayLike<number>): void {
		const uniqueSlots: number[] = [];
		const seen = new Set<number>();
		for (let i = 0; i < expertIds.length; i++) {
			const e = expertIds[i]!;
			if (!Number.isInteger(e) || e < 0 || e >= this.expertsPerLayer) {
				throw new RangeError(`Expert index ${e} out of bounds [0, ${this.expertsPerLayer})`);
			}
			if (seen.has(e)) continue;
			seen.add(e);
			const s = this.expertToSlot[e]!;
			if (s < 0) {
				throw new Error(`Layer ${this.layerIdx} expert ${e} is not resident in GPU slot cache`);
			}
			uniqueSlots.push(s);
		}
		if (uniqueSlots.length > this.capacity) {
			throw new RangeError(
				`Layer ${this.layerIdx} requested ${uniqueSlots.length} unique experts, exceeding slot capacity ${this.capacity}`,
			);
		}
		this.visitTick++;
		for (const s of uniqueSlots) {
			this.touchSlot(s, 1);
			this.hits++;
		}
	}

	/** Map an array of raw expert IDs into their currently resident GPU slots (every ID must be resident). */
	mapResidentIds(rawIds: Uint32Array): Uint32Array {
		const out = new Uint32Array(rawIds.length);
		for (let i = 0; i < rawIds.length; i++) {
			const e = rawIds[i]!;
			const s = this.slotOf(e);
			if (s < 0) {
				throw new Error(`Layer ${this.layerIdx} expert ${e} is not resident in GPU slot cache`);
			}
			out[i] = s;
		}
		return out;
	}

	/** Map raw prefill route IDs for one wave: experts in `waveSet` map to GPU slots; all others map to `255`. */
	mapWaveIds(rawIds: Uint32Array, waveSet: ReadonlySet<number>): Uint32Array {
		const out = new Uint32Array(rawIds.length);
		for (let i = 0; i < rawIds.length; i++) {
			const e = rawIds[i]!;
			if (!waveSet.has(e)) {
				out[i] = BOUNDED_PREFILL_SKIP_SENTINEL;
				continue;
			}
			const s = this.slotOf(e);
			if (s < 0) {
				throw new Error(`Layer ${this.layerIdx} wave expert ${e} is not resident in GPU slot cache`);
			}
			out[i] = s;
		}
		return out;
	}
}

/** Maximum largest-plane byte span per coalesced bounded cold-expert read run. */
export const MAX_BOUNDED_COALESCED_EXPERT_READ_BYTES = 8 * 1024 * 1024;
/** Default maximum concurrent cold-expert read runs across a bounded controller. */
export const DEFAULT_BOUNDED_READ_CONCURRENCY = 4;

export interface BoundedExpertRun {
	readonly start: number;
	readonly count: number;
}

/**
 * Group sorted unique expert IDs into exact contiguous runs (zero skipped experts / zero wasted bytes),
 * splitting across cache-locality boundaries (e.g. OPFS-cached vs network) and capping the largest
 * plane slice per run at `maxRunBytes`.
 */
export function planBoundedContiguousRuns(
	sortedUniqueExpertIds: readonly number[],
	maxPlaneExpertBytes: number,
	isCached?: (expertId: number) => boolean,
	maxRunBytes = MAX_BOUNDED_COALESCED_EXPERT_READ_BYTES,
): BoundedExpertRun[] {
	const runs: BoundedExpertRun[] = [];
	const perExpert = Math.max(1, maxPlaneExpertBytes);
	const cap = Math.max(1, maxRunBytes);
	let runStart = -1;
	let runCount = 0;
	let runCached = false;
	for (const id of sortedUniqueExpertIds) {
		const cached = isCached ? isCached(id) : false;
		if (
			runCount > 0 &&
			id === runStart + runCount &&
			cached === runCached &&
			(runCount + 1) * perExpert <= cap
		) {
			runCount++;
		} else {
			if (runCount > 0) runs.push({ start: runStart, count: runCount });
			runStart = id;
			runCount = 1;
			runCached = cached;
		}
	}
	if (runCount > 0) runs.push({ start: runStart, count: runCount });
	return runs;
}

/**
 * Partition all unique experts referenced in `rawRouteIds` into disjoint waves of length `<= capacity`.
 * Already-resident experts are placed FIRST in Wave 0 so Wave 0 never evicts a needed resident expert
 * and minimizes total cold OPFS/Range reads across the prompt chunk.
 * Cold experts are sorted ascending by expert ID within each wave so each wave forms contiguous runs
 * for coalesced reads.
 *
 * When `opts.priorityByExpert` is provided (Track 6k hybrid retention):
 * - If all unique prompt experts fit in a single wave (`resident + cold <= capacity` and `cold <= maxColdExperts`),
 *   returns 1 single wave (zero inter-wave GPU fences and zero `moePair` save/restore copies).
 * - Otherwise separates cold experts into `coldHot` (top-`capacity` by retention priority, tie-breaking by
 *   prompt recency `lastPos` then ascending ID) and `coldTail` (lower-priority tail). Wave 0 packs `coldTail`
 *   (not `coldHot`) into free slots and subsequent `coldTail` waves stay sized to non-`keep` scratch slots
 *   (with a `floor(capacity / 2)` floor) BEFORE final `coldHot` waves, so `coldTail` never evicts hot prompt
 *   experts prematurely and final `coldHot` waves reclaim tail slots for decode.
 */
export function planBoundedPrefillWaves(
	rawRouteIds: Uint32Array,
	expertsPerLayer: number,
	capacity: number,
	isResident: (expertId: number) => boolean,
	maxColdExperts = capacity,
	opts?: { readonly priorityByExpert?: ArrayLike<number> },
): number[][] {
	assertSafeInt("expertsPerLayer", expertsPerLayer, 1, BOUNDED_MAX_EXPERTS_PER_LAYER);
	assertSafeInt("capacity", capacity, 1, expertsPerLayer);
	assertSafeInt("maxColdExperts", maxColdExperts, 1, BOUNDED_MAX_EXPERTS_PER_LAYER);
	if (rawRouteIds.length === 0) {
		throw new RangeError("rawRouteIds must be non-empty");
	}
	const priorityByExpert = opts?.priorityByExpert;
	if (priorityByExpert !== undefined && priorityByExpert.length < expertsPerLayer) {
		throw new RangeError(
			`priorityByExpert length (${priorityByExpert.length}) must be >= expertsPerLayer (${expertsPerLayer})`,
		);
	}
	const seen = new Uint8Array(expertsPerLayer);
	const lastPos = new Int32Array(expertsPerLayer).fill(-1);
	const resident: number[] = [];
	const cold: number[] = [];
	for (let i = 0; i < rawRouteIds.length; i++) {
		const e = rawRouteIds[i]!;
		if (!Number.isInteger(e) || e < 0 || e >= expertsPerLayer) {
			throw new RangeError(`Prefill route expert index ${e} out of bounds [0, ${expertsPerLayer})`);
		}
		lastPos[e] = i;
		if (seen[e]) continue;
		seen[e] = 1;
		if (isResident(e)) resident.push(e);
		else cold.push(e);
	}
	if (resident.length > capacity) {
		throw new RangeError(
			`isResident reported ${resident.length} resident experts in rawRouteIds, exceeding capacity ${capacity}`,
		);
	}
	cold.sort((a, b) => a - b);
	if (!priorityByExpert) {
		const firstColdCount = Math.min(capacity - resident.length, maxColdExperts, cold.length);
		const waves = [resident.concat(cold.slice(0, firstColdCount))];
		const laterWaveSize = Math.min(capacity, maxColdExperts);
		for (let off = firstColdCount; off < cold.length; off += laterWaveSize) {
			waves.push(cold.slice(off, off + laterWaveSize));
		}
		return waves;
	}
	// Fast path: all prompt experts fit in a single GPU wave (zero fences, zero moePair copies).
	if (resident.length + cold.length <= capacity && cold.length <= maxColdExperts) {
		return [resident.concat(cold)];
	}
	// Multi-wave hybrid keep-preserving path: rank top-`capacity` experts by priority (tie-breaking by
	// prompt recency so tail experts activated closest to decode survive), run `coldTail` in Wave 0's
	// free slots and scratch-bounded tail waves, then run `coldHot` last to reclaim scratch slots.
	const ranked = new Int32Array(expertsPerLayer);
	for (let e = 0; e < expertsPerLayer; e++) ranked[e] = e;
	ranked.sort((a, b) => {
		const pa = priorityByExpert[a]!;
		const pb = priorityByExpert[b]!;
		const fa = Number.isFinite(pa) ? pa : 0;
		const fb = Number.isFinite(pb) ? pb : 0;
		return (fb - fa) || (lastPos[b]! - lastPos[a]!) || (a - b);
	});
	const keep = new Uint8Array(expertsPerLayer);
	for (let i = 0; i < capacity; i++) keep[ranked[i]!] = 1;

	const coldHot: number[] = [];
	const coldTail: number[] = [];
	for (let i = 0; i < cold.length; i++) {
		const e = cold[i]!;
		if (keep[e]) coldHot.push(e);
		else coldTail.push(e);
	}

	const waves: number[][] = [];
	const hotStep = Math.min(capacity, maxColdExperts);
	if (coldTail.length === 0) {
		const firstHot = resident.length > 0 ? Math.min(capacity - resident.length, maxColdExperts, coldHot.length) : 0;
		if (resident.length > 0) {
			waves.push(resident.concat(coldHot.slice(0, firstHot)));
		}
		for (let off = firstHot; off < coldHot.length; off += hotStep) {
			waves.push(coldHot.slice(off, off + hotStep));
		}
		return waves;
	}

	let resKeepTotal = 0;
	for (let e = 0; e < expertsPerLayer; e++) {
		if (keep[e] && isResident(e)) resKeepTotal++;
	}
	const scratchSlots = Math.max(0, capacity - resKeepTotal);
	const firstTail = resident.length > 0 ? Math.min(capacity - resident.length, maxColdExperts, coldTail.length) : 0;
	if (resident.length > 0) {
		waves.push(resident.concat(coldTail.slice(0, firstTail)));
	}
	const tailFloor = Math.max(1, Math.floor(capacity / 2));
	const tailStep = Math.min(capacity, maxColdExperts, Math.max(scratchSlots, tailFloor));
	for (let off = firstTail; off < coldTail.length; off += tailStep) {
		waves.push(coldTail.slice(off, off + tailStep));
	}
	for (let off = 0; off < coldHot.length; off += hotStep) {
		waves.push(coldHot.slice(off, off + hotStep));
	}
	return waves;
}

export interface BoundedExpertControllerDeps {
	backgroundUploads?: BoundedExpertController["backgroundUploads"];
	plan: BoundedExpertSlotPlan;
	/** Read raw packed plane slices for one `(layerIdx, expertId)` from OPFS or Range store. */
	readExpertPlanes: (
		layerIdx: number,
		expertId: number,
		signal?: AbortSignal,
	) => Promise<readonly Uint8Array[]>;
	/**
	 * Optional coalesced contiguous multi-expert reader: reads `count` consecutive experts
	 * `[startExpert .. startExpert + count - 1]` and returns `count` per-expert plane arrays.
	 */
	readExpertRun?: (
		layerIdx: number,
		startExpert: number,
		count: number,
		signal?: AbortSignal,
	) => Promise<readonly (readonly Uint8Array[])[]>;
	/**
	 * Optional multi-run batched reader: reads all contiguous runs of a fetch micro-batch
	 * in one batched OPFS/Range scatter-gather call, returning per-run arrays of per-expert
	 * plane slices matching `runs[i].count`.
	 */
	readExpertRuns?: (
		layerIdx: number,
		runs: readonly BoundedExpertRun[],
		signal?: AbortSignal,
	) => Promise<readonly (readonly (readonly Uint8Array[])[])[]>;
	/** Called only after all synchronous decode uploads from a fetch batch are finished. */
	recycleDecodeBatch?: (chunks: readonly Uint8Array[]) => void;
	/** Optional monotonic count of bulk ranges served by the File fallback (see `fileFallbackReads`). */
	fileFallbackReadCount?: () => number | undefined;
	/** Optional largest single-plane byte size per expert in each layer (for the 8 MiB coalesced run cap). */
	maxPlaneBytesByLayer?: readonly number[];
	/** Optional cache-locality predicate to split OPFS-cached vs network-cold experts into separate runs. */
	isExpertCached?: (layerIdx: number, expertId: number) => boolean;
	/** Max concurrent cold-expert read runs across this controller (default 4). */
	maxConcurrentReads?: number;
	/** Optional hooks invoked around foreground cold reads (e.g. to pause/resume background OPFS hydration). */
	onForegroundReadStart?: () => void;
	onForegroundReadEnd?: () => void;
	/** Write the read plane slices synchronously into `layerIdx`'s GPU buffers at `slot`. */
	writeExpertSlot: (
		layerIdx: number,
		slot: number,
		chunks: readonly Uint8Array[],
	) => void;
	/**
	 * Optional explicit cap on cold experts executed per prefill GPU wave (legacy `--wave-cold` control).
	 * When omitted (Track 6k default), GPU waves fill up to each layer's slot capacity while peak JS OPFS
	 * staging stays independently capped by `maxColdExpertsPerFetchBatch`.
	 */
	maxColdExpertsPerPrefillWave?: number;
	/**
	 * Max cold experts held simultaneously in JS staging buffers per OPFS/Range micro-batch upload
	 * (default `8` -> `<= 20.9 MiB` JS RAM on `16gb-q25-v1`, 0 extra GPU VRAM).
	 */
	maxColdExpertsPerFetchBatch?: number;
	/** See BoundedExpertEvictionPolicy. Defaults to `"hybrid"`. */
	evictionPolicy?: BoundedExpertEvictionPolicy;
	/** Optional visit half-life for single-EMA `"hybrid"` decay scoring (passing an explicit value opts out of default dual-timescale EMA). */
	hybridHalfLife?: number;
	/** Optional upper bound on single-EMA `"hybrid"` slot score (passing an explicit value opts out of default dual-timescale EMA). */
	hybridMaxScore?: number;
	/** Optional explicit toggle for persistent dual-timescale `"hybrid"` EMA (default true when both `hybridHalfLife` and `hybridMaxScore` are omitted). */
	hybridDualTimescale?: boolean;
	/** Optional initial residency hook (called right after layer caches are constructed). */
	seedCaches?: (caches: readonly LayerExpertSlotCache[]) => void;
	/** Optional abort/stop callback when `stop()` is called (e.g. to stop background OPFS fill). */
	onStop?: () => void;
}

/**
 * Create a `BoundedExpertController` backed by per-layer `LayerExpertSlotCache` tables and
 * abort-safe two-phase OPFS/Range -> GPU slot loading.
 */
export function createBoundedExpertController(deps: BoundedExpertControllerDeps): BoundedExpertController {
	const { plan, readExpertPlanes, readExpertRun, readExpertRuns, writeExpertSlot } = deps;
	const explicitMaxColdPerWave = deps.maxColdExpertsPerPrefillWave;
	if (explicitMaxColdPerWave !== undefined) {
		assertSafeInt("maxColdExpertsPerPrefillWave", explicitMaxColdPerWave, 1, BOUNDED_MAX_EXPERTS_PER_LAYER);
	}
	const maxFetchBatch = deps.maxColdExpertsPerFetchBatch ?? 8;
	assertSafeInt("maxColdExpertsPerFetchBatch", maxFetchBatch, 1, BOUNDED_MAX_EXPERTS_PER_LAYER);
	const waveColdLimit = (cache: LayerExpertSlotCache): number => explicitMaxColdPerWave ?? cache.capacity;
	const maxConcurrentReads = deps.maxConcurrentReads ?? DEFAULT_BOUNDED_READ_CONCURRENCY;
	assertSafeInt("maxConcurrentReads", maxConcurrentReads, 1, 64);
	const cacheOpts = resolveBoundedEvictionPolicy(deps);
	const { evictionPolicy } = cacheOpts;
	const caches: LayerExpertSlotCache[] = [];
	for (let l = 0; l < plan.numLayers; l++) {
		caches.push(new LayerExpertSlotCache(l, plan.expertsPerLayer, plan.slotsByLayer[l]!, cacheOpts));
	}
	deps.seedCaches?.(caches);

	let stopped = false;
	const stopAbort = new AbortController();
	let activeReadSlots = 0;
	interface ReadSlotWaiter {
		grant: () => void;
	}
	const readWaitQueue: ReadSlotWaiter[] = [];
	const releaseReadSlot = () => {
		const next = readWaitQueue.shift();
		if (next) {
			next.grant();
		} else {
			activeReadSlots = Math.max(0, activeReadSlots - 1);
		}
	};
	const acquireReadSlot = (signal: AbortSignal): Promise<() => void> => {
		signal.throwIfAborted();
		if (activeReadSlots < maxConcurrentReads) {
			activeReadSlots++;
			let released = false;
			return Promise.resolve(() => {
				if (released) return;
				released = true;
				releaseReadSlot();
			});
		}
		return new Promise<() => void>((resolve, reject) => {
			let settled = false;
			const waiter: ReadSlotWaiter = {
				grant: () => {
					if (settled) return;
					settled = true;
					signal.removeEventListener("abort", onAbort);
					if (signal.aborted) {
						releaseReadSlot();
						reject(signal.reason);
						return;
					}
					let released = false;
					resolve(() => {
						if (released) return;
						released = true;
						releaseReadSlot();
					});
				},
			};
			const onAbort = () => {
				if (settled) return;
				settled = true;
				const idx = readWaitQueue.indexOf(waiter);
				if (idx >= 0) readWaitQueue.splice(idx, 1);
				reject(signal.reason);
			};
			signal.addEventListener("abort", onAbort, { once: true });
			readWaitQueue.push(waiter);
		});
	};

	let bytesRead = 0;
	// Experts named by recordGpuDecodeHits while this layer is between plan and commit.
	// The in-flight plan already chose its victim, so commit must not overwrite those slots.
	const inflightProtected: Array<Set<number> | null> = caches.map(() => null);
	let readbackCount = 0;
	let decodeReadbackCount = 0;
	let decodeMisses = 0;
	let readbackMs = 0;
	let coldLoadMs = 0;
	let writeBufferMs = 0;
	let decodeVisits = 0;
	let boundedDecodeVisits = 0;
	let prefillVisits = 0;
	let prefillWaves = 0;
	let fileFallbackBase = deps.fileFallbackReadCount?.() ?? 0;

	interface ActiveExpertChoiceTrace {
		maxEvents: number;
		maxRawIds: number;
		nextSeq: number;
		truncated: boolean;
		droppedEvents: number;
		capturedRawIds: number;
		droppedRawIds: number;
		untracedAtStart: Set<number>;
		events: BoundedExpertChoiceTraceEvent[];
	}
	let expertChoiceTrace: ActiveExpertChoiceTrace | null = null;

	const recordExpertChoiceTrace = (
		phase: "prefill" | "decode",
		layerIdx: number,
		rawIds: ArrayLike<number>,
	): void => {
		const trace = expertChoiceTrace;
		if (!trace) return;
		const len = rawIds.length;
		if (len <= 0) return;
		if (
			trace.truncated ||
			trace.events.length >= trace.maxEvents ||
			trace.capturedRawIds + len > trace.maxRawIds
		) {
			trace.truncated = true;
			trace.droppedEvents++;
			trace.droppedRawIds += len;
			return;
		}
		const copied = new Array<number>(len);
		for (let i = 0; i < len; i++) copied[i] = rawIds[i]!;
		const topK = Math.max(1, plan.topK);
		const tokens = Math.max(1, Math.floor(len / topK));
		trace.events.push({
			seq: trace.nextSeq++,
			phase,
			layerIdx,
			tokens,
			topK,
			rawExpertIds: copied,
		});
		trace.capturedRawIds += len;
	};

	const getLayer = (layerIdx: number): LayerExpertSlotCache => {
		if (!Number.isInteger(layerIdx) || layerIdx < 0 || layerIdx >= plan.numLayers) {
			throw new RangeError(`Layer index ${layerIdx} out of bounds [0, ${plan.numLayers})`);
		}
		return caches[layerIdx]!;
	};

	interface LayerPrefillRetentionContext {
		gen: number;
		rawRouteIds: Uint32Array;
		counts: Int32Array;
		priority: Float64Array;
		visitCommitted: boolean;
		/** Populated only if a later batch fails after this visit already touched slots. */
		retryHits?: Set<number>;
	}
	const prefillGen = new Int32Array(plan.numLayers);
	const prefillCtx: Array<LayerPrefillRetentionContext | null> = caches.map(() => null);
	const consumedPrefetches = new WeakSet<PrefetchedBoundedWave>();
	const prefetchBackingMaps = new WeakMap<PrefetchedBoundedWave, Map<number, readonly Uint8Array[]>>();
	const prefetchActivePins = new WeakMap<PrefetchedBoundedWave, number>();
	const prefetchDeferredRelease = new WeakMap<PrefetchedBoundedWave, () => void>();
	const pinPrefetchHandle = (handle: PrefetchedBoundedWave): void => {
		prefetchActivePins.set(handle, (prefetchActivePins.get(handle) ?? 0) + 1);
	};
	const unpinPrefetchHandle = (handle: PrefetchedBoundedWave): number => {
		const next = Math.max(0, (prefetchActivePins.get(handle) ?? 0) - 1);
		if (next === 0) prefetchActivePins.delete(handle);
		else prefetchActivePins.set(handle, next);
		return next;
	};
	const isPrefetchPinned = (handle: PrefetchedBoundedWave): boolean => (prefetchActivePins.get(handle) ?? 0) > 0;
	const recycleChunksBestEffort = (chunks: readonly Uint8Array[]): void => {
		if (chunks.length === 0 || !deps.recycleDecodeBatch) return;
		try {
			deps.recycleDecodeBatch(chunks);
		} catch {
			// Recycling is best effort; never mask primary commit or error state.
		}
	};
	const recycleExpertMapBestEffort = (map: ReadonlyMap<number, readonly Uint8Array[]>): void => {
		if (map.size === 0 || !deps.recycleDecodeBatch) return;
		const chunks: Uint8Array[] = [];
		for (const list of map.values()) {
			for (const chunk of list) chunks.push(chunk);
		}
		recycleChunksBestEffort(chunks);
	};

	const fetchMissingExpertPlanes = async (
		layerIdx: number,
		missingIds: readonly number[],
		signal?: AbortSignal,
	): Promise<{ fetchedByExpert: Map<number, readonly Uint8Array[]>; readMs: number }> => {
		const fetchedByExpert = new Map<number, readonly Uint8Array[]>();
		if (missingIds.length === 0) return { fetchedByExpert, readMs: 0 };
		signal?.throwIfAborted();
		if (stopped) throw new Error("BoundedExpertController has been stopped");
		const readStart = performance.now();
		const readAbort = new AbortController();
		const signals: AbortSignal[] = [stopAbort.signal, readAbort.signal];
		if (signal) signals.push(signal);
		const readSignal = AbortSignal.any(signals);

		deps.onForegroundReadStart?.();
		try {
			if (readExpertRuns) {
				const sortedIds = [...missingIds].sort((a, b) => a - b);
				const maxPlaneBytes = deps.maxPlaneBytesByLayer?.[layerIdx] ?? plan.bytesPerExpertByLayer[layerIdx]!;
				const isCached = deps.isExpertCached
					? (e: number) => deps.isExpertCached!(layerIdx, e)
					: undefined;
				const runs = planBoundedContiguousRuns(sortedIds, maxPlaneBytes, isCached);
				const release = await acquireReadSlot(readSignal);
				try {
					readSignal.throwIfAborted();
					const batchChunks = await readExpertRuns(layerIdx, runs, readSignal);
					try {
						readSignal.throwIfAborted();
						if (stopped) throw new Error("BoundedExpertController has been stopped");
						if (batchChunks.length !== runs.length) {
							throw new Error(
								`Bounded expert batch L${layerIdx} returned ${batchChunks.length} runs, expected ${runs.length}`,
							);
						}
						for (let r = 0; r < runs.length; r++) {
							const run = runs[r]!;
							const runChunks = batchChunks[r]!;
							if (runChunks.length !== run.count) {
								throw new Error(
									`Bounded expert run L${layerIdx} E${run.start}..${run.start + run.count - 1} returned ${runChunks.length} experts, expected ${run.count}`,
								);
							}
							for (let offset = 0; offset < run.count; offset++) {
								fetchedByExpert.set(run.start + offset, runChunks[offset]!);
							}
						}
					} catch (innerErr) {
						const flat: Uint8Array[] = [];
						for (const runChunks of batchChunks) {
							if (!Array.isArray(runChunks)) continue;
							for (const expChunks of runChunks) {
								if (!Array.isArray(expChunks)) continue;
								for (const chunk of expChunks) flat.push(chunk);
							}
						}
						fetchedByExpert.clear();
						recycleChunksBestEffort(flat);
						throw innerErr;
					}
				} catch (err) {
					recycleExpertMapBestEffort(fetchedByExpert);
					fetchedByExpert.clear();
					readAbort.abort(err);
					throw err;
				} finally {
					release();
				}
			} else if (readExpertRun) {
				const sortedIds = [...missingIds].sort((a, b) => a - b);
				const maxPlaneBytes = deps.maxPlaneBytesByLayer?.[layerIdx] ?? plan.bytesPerExpertByLayer[layerIdx]!;
				const isCached = deps.isExpertCached
					? (e: number) => deps.isExpertCached!(layerIdx, e)
					: undefined;
				const runs = planBoundedContiguousRuns(sortedIds, maxPlaneBytes, isCached);
				let nextIdx = 0;
				const firstError: { has: boolean; error: unknown } = { has: false, error: undefined };
				const workerCount = Math.min(maxConcurrentReads, runs.length);
				const workers = Array.from({ length: workerCount }, async () => {
					for (;;) {
						readSignal.throwIfAborted();
						const idx = nextIdx++;
						if (idx >= runs.length) return;
						const run = runs[idx]!;
						const release = await acquireReadSlot(readSignal);
						try {
							readSignal.throwIfAborted();
							const runChunks = await readExpertRun(layerIdx, run.start, run.count, readSignal);
							try {
								readSignal.throwIfAborted();
								if (stopped) throw new Error("BoundedExpertController has been stopped");
								if (runChunks.length !== run.count) {
									throw new Error(
										`Bounded expert run L${layerIdx} E${run.start}..${run.start + run.count - 1} returned ${runChunks.length} experts, expected ${run.count}`,
									);
								}
								for (let offset = 0; offset < run.count; offset++) {
									fetchedByExpert.set(run.start + offset, runChunks[offset]!);
								}
							} catch (innerErr) {
								const flat: Uint8Array[] = [];
								for (const expChunks of runChunks) {
									if (!Array.isArray(expChunks)) continue;
									for (const chunk of expChunks) flat.push(chunk);
								}
								recycleChunksBestEffort(flat);
								throw innerErr;
							}
						} catch (err) {
							if (!firstError.has) {
								firstError.has = true;
								firstError.error = err;
							}
							// Abort sibling workers and queued readWaitQueue waiters BEFORE releasing the read slot.
							readAbort.abort(firstError.error);
							throw err;
						} finally {
							release();
						}
					}
				});
				try {
					await Promise.all(workers);
				} catch (err) {
					const cause = firstError.has ? firstError.error : err;
					readAbort.abort(cause);
					await Promise.allSettled(workers);
					recycleExpertMapBestEffort(fetchedByExpert);
					fetchedByExpert.clear();
					throw cause;
				}
			} else {
				let nextIdx = 0;
				const firstError: { has: boolean; error: unknown } = { has: false, error: undefined };
				const workerCount = Math.min(maxConcurrentReads, missingIds.length);
				const workers = Array.from({ length: workerCount }, async () => {
					for (;;) {
						readSignal.throwIfAborted();
						const idx = nextIdx++;
						if (idx >= missingIds.length) return;
						const expertId = missingIds[idx]!;
						const release = await acquireReadSlot(readSignal);
						try {
							readSignal.throwIfAborted();
							const chunks = await readExpertPlanes(layerIdx, expertId, readSignal);
							try {
								readSignal.throwIfAborted();
								if (stopped) throw new Error("BoundedExpertController has been stopped");
								fetchedByExpert.set(expertId, chunks);
							} catch (innerErr) {
								recycleChunksBestEffort(chunks);
								throw innerErr;
							}
						} catch (err) {
							if (!firstError.has) {
								firstError.has = true;
								firstError.error = err;
							}
							// Abort sibling workers and queued readWaitQueue waiters BEFORE releasing the read slot.
							readAbort.abort(firstError.error);
							throw err;
						} finally {
							release();
						}
					}
				});
				try {
					await Promise.all(workers);
				} catch (err) {
					const cause = firstError.has ? firstError.error : err;
					readAbort.abort(cause);
					await Promise.allSettled(workers);
					recycleExpertMapBestEffort(fetchedByExpert);
					fetchedByExpert.clear();
					throw cause;
				}
			}
			if (signal?.aborted) {
				recycleExpertMapBestEffort(fetchedByExpert);
				fetchedByExpert.clear();
				signal.throwIfAborted();
			}
			if (stopped) {
				recycleExpertMapBestEffort(fetchedByExpert);
				fetchedByExpert.clear();
				throw new Error("BoundedExpertController has been stopped");
			}
		} finally {
			deps.onForegroundReadEnd?.();
		}
		return { fetchedByExpert, readMs: performance.now() - readStart };
	};

	const loadAndCommit = async (
		phase: "prefill" | "decode",
		cache: LayerExpertSlotCache,
		requested: Iterable<number>,
		signal?: AbortSignal,
		maxMisses = plan.topK,
		resolveOpts?: BoundedResolveOptions,
		prefetched?: PrefetchedBoundedWave,
		releaseOwnedPrefetch?: () => void,
		retryContext?: LayerPrefillRetentionContext,
	): Promise<void> => {
		let ownedPrefetch = prefetched && prefetched.layerIdx === cache.layerIdx ? prefetched : undefined;
		const releasePrefetch = (): void => {
			const handle = ownedPrefetch;
			ownedPrefetch = undefined;
			if (releaseOwnedPrefetch) {
				releaseOwnedPrefetch();
			} else if (handle && !isPrefetchPinned(handle)) {
				handle.release?.();
				prefetchDeferredRelease.get(handle)?.();
			}
		};
		try {
			signal?.throwIfAborted();
			if (stopped) throw new Error("BoundedExpertController has been stopped");

			const planned = cache.planResolve(requested, resolveOpts);
			// Plan with the full set so a retry still protects every resident from eviction.
			const retryHits = retryContext?.retryHits;
			const resolvePlan = retryHits
				? { ...planned, hits: planned.hits.filter((hit) => !retryHits.has(hit.expertId)) }
				: planned;
			if (resolvePlan.assignments.length > maxMisses) {
				throw new RangeError(`Layer ${cache.layerIdx} requested ${resolvePlan.assignments.length} cold experts; limit is ${maxMisses}`);
			}
			if (resolvePlan.assignments.length > 0) {
				const protectedHits = new Set<number>();
				// A direct controller user can have an uncommitted load even outside engine.runExclusive.
				deps.backgroundUploads?.pause();
				inflightProtected[cache.layerIdx] = protectedHits;
				let hitsCommitted = false;
				try {
				let activePrefetch = ownedPrefetch;
				const prefetchBacking = activePrefetch ? prefetchBackingMaps.get(activePrefetch) : undefined;
				let orderedAssignments = resolvePlan.assignments;
				let prefetchedCount = 0;
				if (activePrefetch) {
					const prefetchedFirst: BoundedSlotAssignment[] = [];
					const unprefetchedRest: BoundedSlotAssignment[] = [];
					const neededIds = new Set<number>();
					for (const assignment of resolvePlan.assignments) {
						neededIds.add(assignment.expertId);
						if (activePrefetch.planesByExpert.has(assignment.expertId)) {
							prefetchedFirst.push(assignment);
						} else {
							unprefetchedRest.push(assignment);
						}
					}
					if (prefetchBacking) {
						for (const key of [...prefetchBacking.keys()]) {
							if (!neededIds.has(key)) prefetchBacking.delete(key);
						}
					}
					prefetchedCount = prefetchedFirst.length;
					if (prefetchedCount === 0) {
						releasePrefetch();
						activePrefetch = undefined;
					} else {
						orderedAssignments = prefetchedFirst.concat(unprefetchedRest);
					}
				}
				const batchCap = Math.min(maxFetchBatch, maxMisses);
				for (let start = 0; start < orderedAssignments.length; start += batchCap) {
					signal?.throwIfAborted();
					if (stopped) throw new Error("BoundedExpertController has been stopped");
					const batchAssignments = orderedAssignments.slice(start, start + batchCap);
					const fetchedByExpert = new Map<number, readonly Uint8Array[]>();
					const fetchedNowChunks: Uint8Array[] = [];
					const unprefetchedIds: number[] = [];
					let usedPrefetch = false;
					for (const assignment of batchAssignments) {
						const preChunks = activePrefetch?.planesByExpert.get(assignment.expertId);
						if (preChunks !== undefined) {
							fetchedByExpert.set(assignment.expertId, preChunks);
							usedPrefetch = true;
						} else {
							unprefetchedIds.push(assignment.expertId);
						}
					}
					if (unprefetchedIds.length > 0) {
						const { fetchedByExpert: fetchedNow, readMs } = await fetchMissingExpertPlanes(
							cache.layerIdx,
							unprefetchedIds,
							signal,
						);
						for (const [expertId, chunks] of fetchedNow) {
							fetchedByExpert.set(expertId, chunks);
							for (const chunk of chunks) fetchedNowChunks.push(chunk);
						}
						coldLoadMs += readMs;
					}
					try {
						if (usedPrefetch && activePrefetch && !consumedPrefetches.has(activePrefetch)) {
							consumedPrefetches.add(activePrefetch);
							if (Number.isFinite(activePrefetch.readMs) && activePrefetch.readMs > 0) {
								coldLoadMs += activePrefetch.readMs;
							}
						}
						signal?.throwIfAborted();
						if (stopped) throw new Error("BoundedExpertController has been stopped");
						const kept: BoundedSlotAssignment[] = [];
						const blockedExperts: number[] = [];
						for (const assignment of batchAssignments) {
							if (assignment.evictedExpert >= 0 && protectedHits.has(assignment.evictedExpert)) {
								blockedExperts.push(assignment.evictedExpert);
							} else {
								kept.push(assignment);
							}
						}
						if (kept.length > 0 || blockedExperts.length === 0) {
							const writeStart = performance.now();
							const written: BoundedSlotAssignment[] = [];
							let writeFailure: { error: unknown } | undefined;
							for (const assignment of kept) {
								const chunks = fetchedByExpert.get(assignment.expertId)!;
								try {
									writeExpertSlot(cache.layerIdx, assignment.slot, chunks);
								} catch (error) {
									cache.invalidateSlot(assignment.slot);
									writeFailure = { error };
									break;
								}
								for (const chunk of chunks) bytesRead += chunk.byteLength;
								written.push(assignment);
							}
							writeBufferMs += performance.now() - writeStart;
							if (written.length > 0 || (writeFailure === undefined && blockedExperts.length === 0)) {
								const batchPlan: BoundedResolvePlan = !hitsCommitted
									? {
											hits: resolvePlan.hits,
											assignments: written,
											...(resolvePlan.advanceVisitTick === false ? { advanceVisitTick: false } : {}),
											...(resolvePlan.visitTickDelta !== undefined ? { visitTickDelta: resolvePlan.visitTickDelta } : {}),
											...(resolvePlan.scoreBoosts ? { scoreBoosts: resolvePlan.scoreBoosts } : {}),
										}
									: {
											hits: [],
											assignments: written,
											advanceVisitTick: false,
											...(resolvePlan.scoreBoosts ? { scoreBoosts: resolvePlan.scoreBoosts } : {}),
										};
								cache.commitResolve(batchPlan);
								if (phase === "decode") decodeMisses += written.length;
								hitsCommitted = true;
							}
							if (writeFailure) throw writeFailure.error;
						}
						if (activePrefetch) {
							if (prefetchBacking) {
								for (const assignment of batchAssignments) {
									prefetchBacking.delete(assignment.expertId);
								}
								if (prefetchBacking.size === 0) {
									releasePrefetch();
									activePrefetch = undefined;
								}
							} else if (start + batchCap >= prefetchedCount) {
								releasePrefetch();
								activePrefetch = undefined;
							}
						}
						if (blockedExperts.length > 0) {
							throw new Error(
								`Layer ${cache.layerIdx} kept GPU-hit expert ${blockedExperts.join(", ")} resident and did not overwrite its slot`,
							);
						}
					} finally {
						// Recycle freshly fetched micro-batch buffers for BOTH decode and prefill/verify once
						// writeExpertSlot has consumed them synchronously. Prefetched wave buffers stay alive
						// until handle.release() so shared multi-expert ArrayBuffers remain valid across batches.
						recycleChunksBestEffort(fetchedNowChunks);
						fetchedByExpert.clear();
					}
				}
				return;
				} catch (error) {
					if (hitsCommitted && retryContext) {
						// Completed writes survive a later abort. Charge their tick and boosts once,
						// even across repeated retries of this layer, generation and route array.
						retryContext.visitCommitted = true;
						const touched = (retryContext.retryHits ??= new Set<number>());
						for (const h of resolvePlan.hits) touched.add(h.expertId);
						for (const a of resolvePlan.assignments) {
							if (cache.isResident(a.expertId)) touched.add(a.expertId);
						}
					}
					throw error;
				} finally {
					inflightProtected[cache.layerIdx] = null;
					deps.backgroundUploads?.resume();
				}
			}
			cache.commitResolve(resolvePlan);
		} finally {
			releasePrefetch();
		}
	};

	// Concurrent calls may select the same free slot before their reads finish. Serialize each layer's
	// plan/read/commit transaction, while the controller-wide read queue still permits coalesced parallel runs.
	const loadChains: Promise<void>[] = caches.map(() => Promise.resolve());
	const queueLoad = (
		cache: LayerExpertSlotCache,
		requested: Iterable<number>,
		signal: AbortSignal | undefined,
		maxMisses?: number,
		prefillRawRouteIds?: Uint32Array,
		prefetched?: PrefetchedBoundedWave,
	): Promise<void> => {
		const ownedPrefetch = prefetched && prefetched.layerIdx === cache.layerIdx ? prefetched : undefined;
		let ownsPrefetchPin = false;
		let releasedThisCall = false;
		const releaseOwnedPrefetch = () => {
			if (releasedThisCall) return;
			releasedThisCall = true;
			if (!ownedPrefetch) return;
			let remainingPins = prefetchActivePins.get(ownedPrefetch) ?? 0;
			if (ownsPrefetchPin) {
				ownsPrefetchPin = false;
				remainingPins = unpinPrefetchHandle(ownedPrefetch);
			}
			if (remainingPins === 0) {
				ownedPrefetch.release?.();
				prefetchDeferredRelease.get(ownedPrefetch)?.();
			}
		};
		if (signal?.aborted) {
			try {
				releaseOwnedPrefetch();
			} catch {
				// Preserve caller abort reason.
			}
			return Promise.reject(signal.reason);
		}
		if (stopped) {
			try {
				releaseOwnedPrefetch();
			} catch {
				// Preserve stopped error.
			}
			return Promise.reject(new Error("BoundedExpertController has been stopped"));
		}
		if (ownedPrefetch) {
			pinPrefetchHandle(ownedPrefetch);
			ownsPrefetchPin = true;
		}

		const prev = loadChains[cache.layerIdx]!;
		let started = false;
		let cancelledBeforeStart = false;
		let runResolve!: () => void;
		let runReject!: (err: unknown) => void;
		const callerPromise = new Promise<void>((resolve, reject) => {
			runResolve = resolve;
			runReject = reject;
		});
		const cleanupWaitListeners = () => {
			signal?.removeEventListener("abort", onSignalAbort);
			stopAbort.signal.removeEventListener("abort", onStopAbort);
		};
		const cancelQueued = (reason: unknown) => {
			if (started || cancelledBeforeStart) return;
			cancelledBeforeStart = true;
			cleanupWaitListeners();
			try {
				releaseOwnedPrefetch();
			} catch {
				// Preserve abort/stop rejection even if a custom prefetch release hook throws.
			}
			runReject(reason);
		};
		const onSignalAbort = () => cancelQueued(signal!.reason);
		const onStopAbort = () => cancelQueued(new Error("BoundedExpertController has been stopped"));
		signal?.addEventListener("abort", onSignalAbort, { once: true });
		stopAbort.signal.addEventListener("abort", onStopAbort, { once: true });

		const chainTask = prev.then(async () => {
			cleanupWaitListeners();
			if (cancelledBeforeStart) return;
			started = true;
			try {
				if (signal?.aborted) {
					releaseOwnedPrefetch();
					throw signal.reason;
				}
				if (stopped) {
					releaseOwnedPrefetch();
					throw new Error("BoundedExpertController has been stopped");
				}
				if (prefillRawRouteIds && evictionPolicy !== "lru" && cache.isBounded) {
					const gen = prefillGen[cache.layerIdx]!;
					let ctx = prefillCtx[cache.layerIdx];
					if (!ctx || ctx.gen !== gen || ctx.rawRouteIds !== prefillRawRouteIds) {
						const { counts, priority } = cache.computePrefillRetentionPriority(prefillRawRouteIds);
						ctx = { gen, rawRouteIds: prefillRawRouteIds, counts, priority, visitCommitted: false };
						prefillCtx[cache.layerIdx] = ctx;
					}
					const visitTickDelta =
						ctx.visitCommitted
							? 0
							: evictionPolicy === "hybrid"
								? computeHybridBatchVisitTickDelta(prefillRawRouteIds.length, plan.topK)
								: 1;
					await loadAndCommit(
						"prefill",
						cache,
						requested,
						signal,
						maxMisses,
						{
							priorityByExpert: ctx.priority,
							promptCounts: ctx.counts,
							advanceVisitTick: visitTickDelta > 0,
							...(visitTickDelta > 0 && visitTickDelta !== 1 ? { visitTickDelta } : {}),
						},
						ownedPrefetch,
						releaseOwnedPrefetch,
						evictionPolicy === "hybrid" && prefillRawRouteIds.length >= 2 * plan.topK ? ctx : undefined,
					);
					ctx.visitCommitted = true;
					runResolve();
					return;
				}
				prefillCtx[cache.layerIdx] = null;
				await loadAndCommit(
					prefillRawRouteIds ? "prefill" : "decode",
					cache,
					requested,
					signal,
					maxMisses,
					undefined,
					ownedPrefetch,
					releaseOwnedPrefetch,
				);
				runResolve();
			} catch (err) {
				try {
					releaseOwnedPrefetch();
				} catch {
					// Preserve primary failure reason.
				}
				runReject(err);
			}
		});
		loadChains[cache.layerIdx] = chainTask.catch(() => {});
		return callerPromise;
	};

	return {
		backgroundUploads: deps.backgroundUploads,
		numLayers: plan.numLayers,
		expertsPerLayer: plan.expertsPerLayer,
		plan,
		needsResolution(layerIdx: number): boolean {
			return getLayer(layerIdx).needsResolution;
		},
		isLayerBounded(layerIdx: number): boolean {
			return getLayer(layerIdx).isBounded;
		},
		layerCapacity(layerIdx: number): number {
			return getLayer(layerIdx).capacity;
		},
		isResident(layerIdx: number, expertId: number): boolean {
			return getLayer(layerIdx).isResident(expertId);
		},
		slotOf(layerIdx: number, expertId: number): number {
			return getLayer(layerIdx).slotOf(expertId);
		},
		layerTableVersion(layerIdx: number): number {
			return getLayer(layerIdx).tableVersion;
		},
		copyLayerSlotTable(layerIdx: number, out: Uint32Array, missSentinel = 0xffffffff): void {
			getLayer(layerIdx).copySlotTable(out, missSentinel);
		},
		recordGpuDecodeHits(layerIdx: number, expertIds: ArrayLike<number>): void {
			if (stopped) throw new Error("BoundedExpertController has been stopped");
			const cache = getLayer(layerIdx);
			if (expertChoiceTrace) recordExpertChoiceTrace("decode", cache.layerIdx, expertIds);
			cache.recordAllHitDecode(expertIds);
			const protectedHits = inflightProtected[layerIdx];
			if (protectedHits) {
				for (let i = 0; i < expertIds.length; i++) protectedHits.add(expertIds[i]!);
			}
			prefillCtx[layerIdx] = null;
			decodeVisits++;
			if (cache.isBounded) boundedDecodeVisits++;
		},
		async ensureAndMapDecode(
			layerIdx: number,
			expertIds: Uint32Array,
			opts: { signal?: AbortSignal } = {},
		): Promise<Uint32Array> {
			const cache = getLayer(layerIdx);
			if (expertChoiceTrace) recordExpertChoiceTrace("decode", cache.layerIdx, expertIds);
			await queueLoad(cache, expertIds, opts.signal);
			decodeVisits++;
			if (cache.isBounded) boundedDecodeVisits++;
			return cache.mapResidentIds(expertIds);
		},
		planPrefillWaves(layerIdx: number, rawRouteIds: Uint32Array): readonly (readonly number[])[] {
			const cache = getLayer(layerIdx);
			if (expertChoiceTrace) recordExpertChoiceTrace("prefill", cache.layerIdx, rawRouteIds);
			const limit = waveColdLimit(cache);
			const waveOpts =
				explicitMaxColdPerWave === undefined && evictionPolicy !== "lru" && cache.isBounded
					? { priorityByExpert: cache.computePrefillRetentionPriority(rawRouteIds).priority }
					: undefined;
			const waves = planBoundedPrefillWaves(
				rawRouteIds,
				plan.expertsPerLayer,
				cache.capacity,
				(e) => cache.isResident(e),
				limit,
				waveOpts,
			);
			prefillGen[layerIdx] = prefillGen[layerIdx]! + 1;
			prefillVisits++;
			prefillWaves += waves.length;
			return waves;
		},
		async prefetchPrefillWave(
			layerIdx: number,
			waveExperts: readonly number[],
			opts: { signal?: AbortSignal } = {},
		): Promise<PrefetchedBoundedWave> {
			const cache = getLayer(layerIdx);
			opts.signal?.throwIfAborted();
			if (stopped) throw new Error("BoundedExpertController has been stopped");
			const seen = new Set<number>();
			const missingIds: number[] = [];
			for (const e of waveExperts) {
				assertSafeInt("expertId", e, 0, plan.expertsPerLayer - 1);
				if (seen.has(e)) continue;
				seen.add(e);
				if (!cache.isResident(e)) missingIds.push(e);
			}
			const limit = waveColdLimit(cache);
			if (missingIds.length > limit) {
				throw new RangeError(
					`Layer ${cache.layerIdx} requested ${missingIds.length} cold experts; limit is ${limit}`,
				);
			}
			// Keep prefetched JS staging strictly bounded to <= maxFetchBatch (first micro-batch of Wave w+1).
			const prefetchCap = Math.min(maxFetchBatch, limit);
			const prefetchIds = missingIds.length > prefetchCap ? missingIds.slice(0, prefetchCap) : missingIds;
			const { fetchedByExpert, readMs } = await fetchMissingExpertPlanes(cache.layerIdx, prefetchIds, opts.signal);
			if (opts.signal?.aborted) {
				recycleExpertMapBestEffort(fetchedByExpert);
				fetchedByExpert.clear();
				opts.signal.throwIfAborted();
			}
			if (stopped) {
				recycleExpertMapBestEffort(fetchedByExpert);
				fetchedByExpert.clear();
				throw new Error("BoundedExpertController has been stopped");
			}
			const allPrefetchChunks: Uint8Array[] = [];
			for (const list of fetchedByExpert.values()) {
				for (const chunk of list) allPrefetchChunks.push(chunk);
			}
			let releaseRequested = false;
			let released = false;
			const finalizeRelease = () => {
				if (released || !releaseRequested || isPrefetchPinned(handle)) return;
				released = true;
				prefetchDeferredRelease.delete(handle);
				fetchedByExpert.clear();
				if (allPrefetchChunks.length > 0) {
					recycleChunksBestEffort(allPrefetchChunks.splice(0));
				}
			};
			const handle: PrefetchedBoundedWave = {
				layerIdx: cache.layerIdx,
				planesByExpert: fetchedByExpert,
				readMs,
				release() {
					releaseRequested = true;
					finalizeRelease();
				},
			};
			prefetchBackingMaps.set(handle, fetchedByExpert);
			prefetchDeferredRelease.set(handle, finalizeRelease);
			return handle;
		},
		async ensureWaveAndMap(
			layerIdx: number,
			waveExperts: readonly number[],
			rawRouteIds: Uint32Array,
			opts: { signal?: AbortSignal; prefetched?: PrefetchedBoundedWave } = {},
		): Promise<Uint32Array> {
			const cache = getLayer(layerIdx);
			await queueLoad(cache, waveExperts, opts.signal, waveColdLimit(cache), rawRouteIds, opts.prefetched);
			const waveSet = new Set(waveExperts);
			return cache.mapWaveIds(rawRouteIds, waveSet);
		},
		recordReadback(ms: number, phase = "decode"): void {
			readbackCount++;
			if (phase === "decode") decodeReadbackCount++;
			if (Number.isFinite(ms) && ms >= 0) readbackMs += ms;
		},
		getStats(): BoundedExpertCacheStats {
			let hits = 0;
			let misses = 0;
			let evictions = 0;
			const perLayerCapacity: number[] = [];
			const perLayerResident: number[] = [];
			for (const c of caches) {
				hits += c.hits;
				misses += c.misses;
				evictions += c.evictions;
				perLayerCapacity.push(c.capacity);
				perLayerResident.push(c.resident);
			}
			const totalLookups = hits + misses;
			const fileFallbackNow = deps.fileFallbackReadCount?.();
			return {
				policy: plan.policy,
				numLayers: plan.numLayers,
				expertsPerLayer: plan.expertsPerLayer,
				totalSlots: plan.totalSlots,
				totalExperts: plan.totalExperts,
				fullyResidentLayers: plan.fullyResidentLayers,
				boundedLayers: plan.boundedLayers,
				allocatedExpertGpuBytes: plan.allocatedExpertGpuBytes,
				fullResidentExpertGpuBytes: plan.fullResidentExpertGpuBytes,
				savedExpertGpuBytes: plan.savedExpertGpuBytes,
				hits,
				misses,
				hitRate: totalLookups > 0 ? hits / totalLookups : 1,
				evictions,
				bytesRead,
				readbackCount,
				decodeMisses,
				decodeReadbackCount,
				readbackMs,
				coldLoadMs,
				...(fileFallbackNow !== undefined ? { fileFallbackReads: Math.max(0, fileFallbackNow - fileFallbackBase) } : {}),
				writeBufferMs,
				decodeVisits,
				boundedDecodeVisits,
				prefillVisits,
				prefillWaves,
				evictionPolicy,
				hybridHalfLife: cacheOpts.hybridHalfLife,
				hybridDualTimescale: cacheOpts.hybridDualTimescale,
				...(cacheOpts.hybridSlowHalfLife !== null ? { hybridSlowHalfLife: cacheOpts.hybridSlowHalfLife } : {}),
				perLayerCapacity,
				perLayerResident,
			};
		},
		resetStats(): void {
			bytesRead = 0;
			readbackCount = 0;
			decodeMisses = 0;
			decodeReadbackCount = 0;
			readbackMs = 0;
			coldLoadMs = 0;
			writeBufferMs = 0;
			fileFallbackBase = deps.fileFallbackReadCount?.() ?? 0;
			decodeVisits = 0;
			boundedDecodeVisits = 0;
			prefillVisits = 0;
			prefillWaves = 0;
			for (const c of caches) {
				c.hits = 0;
				c.misses = 0;
				c.evictions = 0;
			}
		},
		startExpertChoiceTrace(opts: BoundedExpertChoiceTraceOptions = {}): void {
			const rawMaxEvents = opts.maxEvents ?? BOUNDED_EXPERT_TRACE_DEFAULT_MAX_EVENTS;
			const maxEvents = Number.isFinite(rawMaxEvents)
				? Math.max(1, Math.min(BOUNDED_EXPERT_TRACE_MAX_EVENTS_CAP, Math.floor(rawMaxEvents)))
				: BOUNDED_EXPERT_TRACE_DEFAULT_MAX_EVENTS;
			const rawMaxRawIds = opts.maxRawIds ?? BOUNDED_EXPERT_TRACE_DEFAULT_MAX_RAW_IDS;
			const minRawIds = Math.max(1, plan.topK);
			const maxRawIds = Number.isFinite(rawMaxRawIds)
				? Math.max(minRawIds, Math.min(BOUNDED_EXPERT_TRACE_MAX_RAW_IDS_CAP, Math.floor(rawMaxRawIds)))
				: BOUNDED_EXPERT_TRACE_DEFAULT_MAX_RAW_IDS;
			const untracedAtStart = new Set<number>();
			for (const c of caches) {
				if (!c.needsResolution) untracedAtStart.add(c.layerIdx);
			}
			expertChoiceTrace = {
				maxEvents,
				maxRawIds,
				nextSeq: 0,
				truncated: false,
				droppedEvents: 0,
				capturedRawIds: 0,
				droppedRawIds: 0,
				untracedAtStart,
				events: [],
			};
		},
		stopExpertChoiceTrace(): BoundedExpertChoiceTraceCapture | null {
			const trace = expertChoiceTrace;
			expertChoiceTrace = null;
			if (!trace) return null;
			const untracedSet = new Set<number>(trace.untracedAtStart);
			const perLayerCapacity: number[] = [];
			for (const c of caches) {
				perLayerCapacity.push(c.capacity);
				if (!c.needsResolution) untracedSet.add(c.layerIdx);
			}
			const untracedLayers = [...untracedSet].sort((a, b) => a - b);
			const incompleteReasons: string[] = [];
			if (trace.truncated) incompleteReasons.push("trace_cap_exceeded");
			if (stopped) incompleteReasons.push("controller_stopped");
			if (untracedLayers.length > 0) incompleteReasons.push("full_resident_layers_not_read_back");
			return {
				active: true,
				numLayers: plan.numLayers,
				expertsPerLayer: plan.expertsPerLayer,
				topK: plan.topK,
				policy: plan.policy,
				evictionPolicy,
				perLayerCapacity,
				untracedLayers,
				maxEvents: trace.maxEvents,
				maxRawIds: trace.maxRawIds,
				truncated: trace.truncated,
				incomplete: incompleteReasons.length > 0,
				incompleteReasons,
				capturedEvents: trace.events.length,
				droppedEvents: trace.droppedEvents,
				capturedRawIds: trace.capturedRawIds,
				droppedRawIds: trace.droppedRawIds,
				events: trace.events,
			};
		},
		stop(): void {
			if (stopped) return;
			stopped = true;
			expertChoiceTrace = null;
			prefillCtx.fill(null);
			stopAbort.abort(new Error("BoundedExpertController has been stopped"));
			deps.onStop?.();
		},
	};
}
