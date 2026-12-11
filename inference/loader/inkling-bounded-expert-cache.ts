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
//   - Under `"loop-resident"` placement on Inkling 2 Mini (loopStart=6, loopEnd=18), looped
//     layers (visited 3x/token = 36/48 visits) fill to full residency first, eliminating 75%
//     of router readbacks while capping total GPU expert buffers to 5.0-6.0 GiB.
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

export type BoundedExpertPlacementPolicy = "loop-resident" | "uniform" | "loop-weighted" | "weighted";

/**
 * Default per-layer working-set demand weights for Inkling 2 Mini's 24 physical layers
 * (`w_l = (misses_at_64 / max)^0.4` from the 8 published routing traces, validated 48/48 LOO-CV
 * across 5.0–7.5 GiB under Track 6f hybrid eviction). Early pre-loop layers (`0..5`) and loop
 * entry/midpoint (`6, 12`) carry broad working sets, while mid-loop (`8, 9, 11`) and early
 * post-loop (`18..21`) are heavily concentrated and need far fewer GPU expert slots.
 */
export const INKLING_2_MINI_LAYER_DEMAND_WEIGHTS: readonly number[] = Object.freeze([
	0.794, 0.795, 0.910, 0.922, 0.843, 0.840, // pre-loop L0..5
	1.000, 0.787, 0.602, 0.591, 0.698, 0.586, // loop L6..11
	0.893, 0.789, 0.798, 0.778, 0.812, 0.834, // loop L12..17
	0.426, 0.527, 0.525, 0.577, 0.674, 0.774, // post-loop L18..23
]);

/**
 * Eviction policy on bounded GPU expert layers:
 * - `"hybrid"` (default): capped exponential-decay frequency+recency score for decode combined
 *   with prompt-frequency retention across multi-wave prefill (preserving ascending-ID OPFS
 *   coalescing with zero extra prefill reads).
 * - `"lru"`: plain least-recently-used eviction (legacy Track 6a/6c baseline for A/B checks).
 */
export type BoundedExpertEvictionPolicy = "hybrid" | "lru";

/** Default visit half-life for `"hybrid"` decayed frequency scoring (balances steady reuse & fast topic shift). */
export const DEFAULT_BOUNDED_HYBRID_HALF_LIFE = 16;

/**
 * With no explicit policy or layer weights, budgets below this fraction of full expert residency use `"weighted"`
 * instead of `"loop-resident"`. On the 16 GB pack (M5 Max, 2026-12-10) weighted halved misses at both 5.5 and
 * 6.5 GiB; it was faster at 5.5 GiB (70% of full) but slower at 6.5 GiB (83%), where its extra per-visit syncs
 * cost more than the misses it saved.
 */
export const BOUNDED_WEIGHTED_DEFAULT_BELOW_FULL_FRACTION = 0.75;
/** Default upper bound on `"hybrid"` slot score so sudden topic shifts evict stale experts cleanly. */
export const DEFAULT_BOUNDED_HYBRID_MAX_SCORE = 6;
/** Maximum initial score boost seeded from prefill prompt occurrence counts (`log2(1 + count)`). */
export const DEFAULT_BOUNDED_PREFILL_SCORE_CAP = 3;

export interface LayerExpertSlotCacheOptions {
	/** Eviction policy on bounded layers (default `"hybrid"`). */
	evictionPolicy?: BoundedExpertEvictionPolicy;
	/** Visit half-life for `"hybrid"` exponential score decay (finite `> 0`, default `16`). */
	hybridHalfLife?: number;
	/** Maximum `"hybrid"` slot score cap (finite `>= 1`, default `6`). */
	hybridMaxScore?: number;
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
	 * Slot distribution strategy when `maxExpertGpuBytes` is set without `slotsByLayer` (default `"loop-resident"`, or `"weighted"`
	 * below `BOUNDED_WEIGHTED_DEFAULT_BELOW_FULL_FRACTION` of full residency; `"loop-weighted"` when `layerWeights` is given):
	 * - `"loop-resident"`: fills looped layers to full residency, splits remaining budget evenly across non-loop layers.
	 * - `"uniform"`: splits budget evenly across all layers.
	 * - `"loop-weighted"`: fills looped layers to full residency, allocates non-loop layers proportionally to `layerWeights`.
	 * - `"weighted"`: allocates all layers proportionally to `layerWeights` via strictly-monotonic D'Hondt apportionment.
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
	readonly hitRate: number;
	readonly evictions: number;
	readonly bytesRead: number;
	readonly readbackCount: number;
	readonly readbackMs: number;
	readonly coldLoadMs: number;
	readonly writeBufferMs: number;
	readonly decodeVisits: number;
	readonly boundedDecodeVisits: number;
	readonly prefillVisits: number;
	readonly prefillWaves: number;
	readonly evictionPolicy?: BoundedExpertEvictionPolicy;
	readonly perLayerCapacity: readonly number[];
	readonly perLayerResident: readonly number[];
}

export interface BoundedExpertController {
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
	recordReadback(ms: number): void;
	getStats(): BoundedExpertCacheStats;
	resetStats(): void;
	/** Permanently stop further GPU writes (called from `InklingRealEngine.destroy()`). */
	stop(): void;
}

function assertSafeInt(name: string, val: number, min: number, max = Number.MAX_SAFE_INTEGER): void {
	if (!Number.isSafeInteger(val) || val < min || val > max) {
		throw new RangeError(`${name} (${val}) must be a safe integer in [${min}, ${max}]`);
	}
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
			opts.policy !== "weighted"
		) {
			throw new RangeError(`Unknown boundedExpertPolicy "${String(opts.policy)}"`);
		}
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
		const requestedPolicy: BoundedExpertPlacementPolicy =
			opts.policy ??
			(validatedWeights
				? "loop-weighted"
				: budget < fullBytes * BOUNDED_WEIGHTED_DEFAULT_BELOW_FULL_FRACTION
					? "weighted"
					: "loop-resident");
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

	private readonly expertToSlot: Int32Array;
	private readonly slotToExpert: Int32Array;
	private readonly slotLastUse: Float64Array;
	private readonly slotLastVisit: Float64Array;
	private readonly slotScore: Float64Array;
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
		const evictionPolicy = opts.evictionPolicy ?? "hybrid";
		if (evictionPolicy !== "hybrid" && evictionPolicy !== "lru") {
			throw new RangeError(`Unknown bounded evictionPolicy "${String(evictionPolicy)}"`);
		}
		const hybridHalfLife = opts.hybridHalfLife ?? DEFAULT_BOUNDED_HYBRID_HALF_LIFE;
		if (!Number.isFinite(hybridHalfLife) || hybridHalfLife <= 0) {
			throw new RangeError(`hybridHalfLife (${hybridHalfLife}) must be a positive finite number`);
		}
		const hybridMaxScore = opts.hybridMaxScore ?? DEFAULT_BOUNDED_HYBRID_MAX_SCORE;
		if (!Number.isFinite(hybridMaxScore) || hybridMaxScore < 1) {
			throw new RangeError(`hybridMaxScore (${hybridMaxScore}) must be a finite number >= 1`);
		}
		this.layerIdx = layerIdx;
		this.expertsPerLayer = expertsPerLayer;
		this.capacity = capacity;
		this.isBounded = capacity < expertsPerLayer;
		this.evictionPolicy = evictionPolicy;
		this.hybridHalfLife = hybridHalfLife;
		this.hybridMaxScore = hybridMaxScore;
		this.expertToSlot = new Int32Array(expertsPerLayer).fill(-1);
		this.slotToExpert = new Int32Array(capacity).fill(-1);
		this.slotLastUse = new Float64Array(capacity);
		this.slotLastVisit = new Float64Array(capacity);
		this.slotScore = new Float64Array(capacity);
	}

	private decayFactor(deltaVisits: number): number {
		return deltaVisits <= 0 ? 1 : Math.pow(0.5, deltaVisits / this.hybridHalfLife);
	}

	private decayedSlotScore(slot: number, atVisitTick: number): number {
		return this.slotScore[slot]! * this.decayFactor(atVisitTick - this.slotLastVisit[slot]!);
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
			this.slotLastVisit[e] = this.visitTick;
			this.slotScore[e] = 1;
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
		this.slotLastVisit[slot] = this.visitTick;
		this.slotScore[slot] = 1;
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

		const advanceVisitTick = opts.advanceVisitTick !== false;
		const nextTick = advanceVisitTick ? this.visitTick + 1 : this.visitTick;
		const useHybrid = this.evictionPolicy === "hybrid";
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
			const claimedSlots = new Uint8Array(this.capacity);
			for (const h of hits) claimedSlots[h.slot] = 1;

			for (const e of misses) {
				let chosen = -1;
				if (!this.isBounded) {
					chosen = e;
				} else {
					// Prefer free slot first
					for (let s = 0; s < this.capacity; s++) {
						if (!claimedSlots[s] && this.slotToExpert[s] === -1) {
							chosen = s;
							break;
						}
					}
					// Otherwise evict lowest-priority / lowest-hybrid-score / LRU non-protected slot
					if (chosen < 0) {
						if (priorityByExpert !== undefined) {
							let bestPriority = Infinity;
							let bestScore = Infinity;
							let bestTick = Infinity;
							for (let s = 0; s < this.capacity; s++) {
								if (claimedSlots[s]) continue;
								const occupant = this.slotToExpert[s]!;
								if (occupant >= 0 && seen.has(occupant)) continue;
								const rawPriority = occupant >= 0 ? priorityByExpert[occupant]! : -1;
								const priority = Number.isFinite(rawPriority) ? rawPriority : 0;
								const score = this.decayedSlotScore(s, nextTick);
								const t = this.slotLastUse[s]!;
								if (
									priority < bestPriority ||
									(priority === bestPriority && (score < bestScore || (score === bestScore && t < bestTick)))
								) {
									bestPriority = priority;
									bestScore = score;
									bestTick = t;
									chosen = s;
								}
							}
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
				const hitCap = this.expertToSlot[e]! >= 0 ? this.hybridMaxScore : DEFAULT_BOUNDED_PREFILL_SCORE_CAP;
			scoreBoosts.set(e, Math.min(hitCap, Math.max(1, Math.log2(1 + count))));
			}
		}

		return {
			hits,
			assignments,
			...(advanceVisitTick ? {} : { advanceVisitTick: false }),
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
		if (plan.advanceVisitTick !== false) this.visitTick++;
		for (const h of plan.hits) {
			const boost = plan.scoreBoosts?.get(h.expertId) ?? 1;
			this.slotScore[h.slot] = Math.min(
				this.hybridMaxScore,
				this.decayedSlotScore(h.slot, this.visitTick) + boost,
			);
			this.slotLastVisit[h.slot] = this.visitTick;
			this.slotLastUse[h.slot] = ++this.useTick;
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
			const initScore = plan.scoreBoosts?.get(a.expertId) ?? 1;
			this.slotScore[a.slot] = Math.min(this.hybridMaxScore, initScore);
			this.slotLastVisit[a.slot] = this.visitTick;
			this.slotLastUse[a.slot] = ++this.useTick;
			this.misses++;
		}
		if (plan.assignments.length > 0) this.version++;
	}

	/** Invalidate a slot whose plane uploads may have stopped midway. */
	invalidateSlot(slot: number): void {
		assertSafeInt("slot", slot, 0, this.capacity - 1);
		const expertId = this.slotToExpert[slot]!;
		if (expertId < 0) return;
		this.expertToSlot[expertId] = -1;
		this.slotToExpert[slot] = -1;
		this.slotScore[slot] = 0;
		this.slotLastUse[slot] = 0;
		this.slotLastVisit[slot] = 0;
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
			this.slotScore[s] = Math.min(this.hybridMaxScore, this.decayedSlotScore(s, this.visitTick) + 1);
			this.slotLastVisit[s] = this.visitTick;
			this.slotLastUse[s] = ++this.useTick;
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
	/** Eviction policy on bounded layers (`"hybrid"` default, or `"lru"` for legacy A/B baseline). */
	evictionPolicy?: BoundedExpertEvictionPolicy;
	/** Optional visit half-life for `"hybrid"` decay scoring (default `16`). */
	hybridHalfLife?: number;
	/** Optional upper bound on `"hybrid"` slot score (default `6`). */
	hybridMaxScore?: number;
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
	const { plan, readExpertPlanes, readExpertRun, writeExpertSlot } = deps;
	const explicitMaxColdPerWave = deps.maxColdExpertsPerPrefillWave;
	if (explicitMaxColdPerWave !== undefined) {
		assertSafeInt("maxColdExpertsPerPrefillWave", explicitMaxColdPerWave, 1, BOUNDED_MAX_EXPERTS_PER_LAYER);
	}
	const maxFetchBatch = deps.maxColdExpertsPerFetchBatch ?? 8;
	assertSafeInt("maxColdExpertsPerFetchBatch", maxFetchBatch, 1, BOUNDED_MAX_EXPERTS_PER_LAYER);
	const waveColdLimit = (cache: LayerExpertSlotCache): number => explicitMaxColdPerWave ?? cache.capacity;
	const maxConcurrentReads = deps.maxConcurrentReads ?? DEFAULT_BOUNDED_READ_CONCURRENCY;
	assertSafeInt("maxConcurrentReads", maxConcurrentReads, 1, 64);
	const evictionPolicy: BoundedExpertEvictionPolicy = deps.evictionPolicy ?? "hybrid";
	const cacheOpts: LayerExpertSlotCacheOptions = {
		evictionPolicy,
		...(deps.hybridHalfLife !== undefined ? { hybridHalfLife: deps.hybridHalfLife } : {}),
		...(deps.hybridMaxScore !== undefined ? { hybridMaxScore: deps.hybridMaxScore } : {}),
	};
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
	let readbackMs = 0;
	let coldLoadMs = 0;
	let writeBufferMs = 0;
	let decodeVisits = 0;
	let boundedDecodeVisits = 0;
	let prefillVisits = 0;
	let prefillWaves = 0;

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
		committedWaves: number;
	}
	const prefillGen = new Int32Array(plan.numLayers);
	const prefillCtx: Array<LayerPrefillRetentionContext | null> = caches.map(() => null);
	const consumedPrefetches = new WeakSet<PrefetchedBoundedWave>();
	const prefetchBackingMaps = new WeakMap<PrefetchedBoundedWave, Map<number, readonly Uint8Array[]>>();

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
			if (readExpertRun) {
				const sortedIds = [...missingIds].sort((a, b) => a - b);
				const maxPlaneBytes = deps.maxPlaneBytesByLayer?.[layerIdx] ?? plan.bytesPerExpertByLayer[layerIdx]!;
				const isCached = deps.isExpertCached
					? (e: number) => deps.isExpertCached!(layerIdx, e)
					: undefined;
				const runs = planBoundedContiguousRuns(sortedIds, maxPlaneBytes, isCached);
				let nextIdx = 0;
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
							if (runChunks.length !== run.count) {
								throw new Error(
									`Bounded expert run L${layerIdx} E${run.start}..${run.start + run.count - 1} returned ${runChunks.length} experts, expected ${run.count}`,
								);
							}
							for (let offset = 0; offset < run.count; offset++) {
								fetchedByExpert.set(run.start + offset, runChunks[offset]!);
							}
						} finally {
							release();
						}
					}
				});
				try {
					await Promise.all(workers);
				} catch (err) {
					readAbort.abort(err);
					await Promise.allSettled(workers);
					throw err;
				}
			} else {
				let nextIdx = 0;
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
							fetchedByExpert.set(expertId, chunks);
						} finally {
							release();
						}
					}
				});
				try {
					await Promise.all(workers);
				} catch (err) {
					readAbort.abort(err);
					await Promise.allSettled(workers);
					throw err;
				}
			}
		} finally {
			deps.onForegroundReadEnd?.();
		}
		return { fetchedByExpert, readMs: performance.now() - readStart };
	};

	const loadAndCommit = async (
		cache: LayerExpertSlotCache,
		requested: Iterable<number>,
		signal?: AbortSignal,
		maxMisses = plan.topK,
		resolveOpts?: BoundedResolveOptions,
		prefetched?: PrefetchedBoundedWave,
	): Promise<void> => {
		let ownedPrefetch = prefetched && prefetched.layerIdx === cache.layerIdx ? prefetched : undefined;
		const releasePrefetch = (): void => {
			if (!ownedPrefetch) return;
			const handle = ownedPrefetch;
			ownedPrefetch = undefined;
			handle.release?.();
		};
		try {
			signal?.throwIfAborted();
			if (stopped) throw new Error("BoundedExpertController has been stopped");

			const resolvePlan = cache.planResolve(requested, resolveOpts);
			if (resolvePlan.assignments.length > maxMisses) {
				throw new RangeError(`Layer ${cache.layerIdx} requested ${resolvePlan.assignments.length} cold experts; limit is ${maxMisses}`);
			}
			if (resolvePlan.assignments.length > 0) {
				const protectedHits = new Set<number>();
				inflightProtected[cache.layerIdx] = protectedHits;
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
				let hitsCommitted = false;
				for (let start = 0; start < orderedAssignments.length; start += batchCap) {
					signal?.throwIfAborted();
					if (stopped) throw new Error("BoundedExpertController has been stopped");
					const batchAssignments = orderedAssignments.slice(start, start + batchCap);
					const fetchedByExpert = new Map<number, readonly Uint8Array[]>();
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
						}
						coldLoadMs += readMs;
					}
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
										...(resolvePlan.scoreBoosts ? { scoreBoosts: resolvePlan.scoreBoosts } : {}),
									}
								: {
										hits: [],
										assignments: written,
										advanceVisitTick: false,
										...(resolvePlan.scoreBoosts ? { scoreBoosts: resolvePlan.scoreBoosts } : {}),
									};
							cache.commitResolve(batchPlan);
							hitsCommitted = true;
						}
						if (writeFailure) throw writeFailure.error;
					}
					fetchedByExpert.clear();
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
				}
				return;
				} finally {
					inflightProtected[cache.layerIdx] = null;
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
		const result = loadChains[cache.layerIdx]!.then(async () => {
			if (prefillRawRouteIds && evictionPolicy === "hybrid" && cache.isBounded) {
				const gen = prefillGen[cache.layerIdx]!;
				let ctx = prefillCtx[cache.layerIdx];
				if (!ctx || ctx.gen !== gen || ctx.rawRouteIds !== prefillRawRouteIds) {
					const { counts, priority } = cache.computePrefillRetentionPriority(prefillRawRouteIds);
					ctx = { gen, rawRouteIds: prefillRawRouteIds, counts, priority, committedWaves: 0 };
					prefillCtx[cache.layerIdx] = ctx;
				}
				await loadAndCommit(cache, requested, signal, maxMisses, {
					priorityByExpert: ctx.priority,
					promptCounts: ctx.counts,
					advanceVisitTick: ctx.committedWaves === 0,
				}, prefetched);
				ctx.committedWaves++;
				return;
			}
			prefillCtx[cache.layerIdx] = null;
			await loadAndCommit(cache, requested, signal, maxMisses, undefined, prefetched);
		});
		loadChains[cache.layerIdx] = result.catch(() => {});
		return result;
	};

	return {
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
			await queueLoad(cache, expertIds, opts.signal);
			decodeVisits++;
			if (cache.isBounded) boundedDecodeVisits++;
			return cache.mapResidentIds(expertIds);
		},
		planPrefillWaves(layerIdx: number, rawRouteIds: Uint32Array): readonly (readonly number[])[] {
			const cache = getLayer(layerIdx);
			const limit = waveColdLimit(cache);
			const waveOpts =
				explicitMaxColdPerWave === undefined && evictionPolicy === "hybrid" && cache.isBounded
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
			const handle: PrefetchedBoundedWave = {
				layerIdx: cache.layerIdx,
				planesByExpert: fetchedByExpert,
				readMs,
				release() {
					fetchedByExpert.clear();
				},
			};
			prefetchBackingMaps.set(handle, fetchedByExpert);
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
		recordReadback(ms: number): void {
			readbackCount++;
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
				readbackMs,
				coldLoadMs,
				writeBufferMs,
				decodeVisits,
				boundedDecodeVisits,
				prefillVisits,
				prefillWaves,
				evictionPolicy,
				perLayerCapacity,
				perLayerResident,
			};
		},
		resetStats(): void {
			bytesRead = 0;
			readbackCount = 0;
			readbackMs = 0;
			coldLoadMs = 0;
			writeBufferMs = 0;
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
		stop(): void {
			if (stopped) return;
			stopped = true;
			prefillCtx.fill(null);
			stopAbort.abort(new Error("BoundedExpertController has been stopped"));
			deps.onStop?.();
		},
	};
}
