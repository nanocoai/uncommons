// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Routing-Aware Dynamic-K Speculative Verify Controller for Inkling 2 Mini (128-Expert MoE).
//
// Unlike dense models where verifying K=8 tokens costs ~1.05x K=1, MoE speculative verification
// scales with unique routed experts U(K) across 48 visits (44 NVFP4 + 4 MXFP8). Low-confidence tails can load
// more expert weights without increasing the accepted prefix.
//
// `InklingDynamicKController`:
//   1. Calibrates per-position draft acceptance probabilities p_j from drafter top-1/top-2 logit
//      margins (or raw draft probabilities) with online temperature/bias updates.
//   2. Tracks live EMA GPU verification latency T_verify(K) for K = 1..8 (seeded from an exact
//      MoE unique-expert occupancy model U(K) + fixed dense/attention floor).
//   3. Picks K* = argmax_{K in 1..maxK} E[committed(K)] / (T_draft(K-1) + T_verify(K)), plus
//      early-stop predicate `shouldStopDrafting` to halt the Markov drafter before low-yield steps.

export const INKLING_MOE_EXPERTS = 128;
export const INKLING_MOE_TOPK = 8;
export const INKLING_MAX_SPEC_K = 8;
/** A slow timing sample counts as at most this multiple of the width's current estimate. */
const MAX_SLOW_SAMPLE_RATIO = 1.5;

export interface DynamicKCostModelConfig {
	/** Maximum verify batch width K (anchor + up to K-1 draft tokens). Defaults to 8. */
	maxK?: number;
	/** Number of routed experts per MoE layer. Defaults to 128. */
	numExperts?: number;
	/** Active experts per token per layer. Defaults to 8. */
	topK?: number;
	/** Fixed non-MoE verify latency floor in ms (embed + dense + attention + unembed). */
	fixedVerifyMs?: number;
	/** Linear per-token non-MoE latency slope in ms/token. */
	perTokenVerifyMs?: number;
	/** Cost in ms per unique active expert loaded across all 48 visits. */
	msPerUniqueExpert?: number;
	/** Effective Zipf overlap factor in (0, 1] scaling unique expert growth (1.0 = uniform, ~0.72 = Zipf text). */
	routingOverlapScale?: number;
	/** Fixed DFlare 3-layer body cost in ms. */
	draftBodyMs?: number;
	/** Incremental per-draft-token Recurrent Markov Head cost in ms. */
	draftPerTokMs?: number;
	/** Exponential moving average weight for online latency updates in (0, 1]. Defaults to 0.2. */
	latencyEmaAlpha?: number;
	/** Online acceptance calibration learning rate in [0, 0.5]. Defaults to 0.08. */
	calibrationLr?: number;
}

export interface DynamicKDecision {
	/** Chosen verify batch size K in 1..maxK (1 = no draft, K = 1 anchor + K-1 draft tokens). */
	chosenK: number;
	/** Number of draft tokens to verify (chosenK - 1). */
	numDraft: number;
	/** Expected committed tokens for chosenK (`1 + sum_{m=1..K-1} prod_{j<m} p_j`). */
	expectedCommitted: number;
	/** Estimated step latency in ms (`T_draft + T_verify(chosenK)`). */
	estimatedStepMs: number;
	/** Expected throughput in tok/s for chosenK. */
	expectedTokPerSec: number;
	/** Calibrated per-draft-position acceptance probabilities used for the decision. */
	calibratedProbs: number[];
	/** Expected unique experts loaded per layer for chosenK. */
	expectedUniqueExperts: number;
}

export interface DynamicKStepObservation {
	/** Actual verify batch width K that ran (1..maxK). */
	K: number;
	/** Actual number of accepted draft tokens in `0..K-1`. */
	accepted: number;
	/** Measured GPU verify latency in ms (finite, > 0). */
	verifyMs: number;
	/** Optional measured drafter latency in ms. */
	draftMs?: number;
	/** Optional logit margins (top1 - top2) for the `K-1` drafted tokens to update online calibration. */
	margins?: readonly number[];
	/** Optional raw draft probabilities for the `K-1` drafted tokens. */
	rawProbs?: readonly number[];
}

export interface DynamicKStats {
	steps: number;
	totalCommitted: number;
	totalDrafted: number;
	totalAccepted: number;
	totalVerifyMs: number;
	totalDraftMs: number;
	kHistogram: number[];
	emaVerifyMs: number[];
	calibrationTemp: number;
	calibrationBias: number;
}

function clamp(x: number, lo: number, hi: number): number {
	return x < lo ? lo : x > hi ? hi : x;
}

function finiteRange(value: number, name: string, min: number, max = Number.MAX_VALUE): void {
	if (!Number.isFinite(value) || value < min || value > max) throw new RangeError(`${name} out of range`);
}
function integerRange(value: number, name: string, min: number, max = Number.MAX_SAFE_INTEGER): void {
	if (!Number.isSafeInteger(value) || value < min || value > max) throw new RangeError(`${name} must be an integer in ${min}..${max}`);
}
function expertShape(numExperts: number, topK: number): void {
	integerRange(numExperts, "numExperts", 1);
	integerRange(topK, "topK", 1, numExperts);
}
function finiteInputs(values: readonly number[]): void {
	for (const value of values) if (!Number.isFinite(value)) throw new RangeError("Inputs must be finite");
}

export function sigmoid(x: number): number {
	if (x >= 0) {
		const z = Math.exp(-x);
		return 1 / (1 + z);
	}
	const z = Math.exp(x);
	return z / (1 + z);
}

/**
 * Expected unique routed experts loaded per MoE layer when verifying `K` tokens with `topK` of `E`
 * experts active per token. For uniform routing (`overlapScale = 1.0`), this is the exact coupon
 * occupancy formula `E * (1 - (1 - topK / E)^K)`. Lower `overlapScale` models Zipf hot-expert reuse.
 */
export function expectedUniqueExpertsPerLayer(
	K: number,
	numExperts = INKLING_MOE_EXPERTS,
	topK = INKLING_MOE_TOPK,
	overlapScale = 1.0,
): number {
	if (!Number.isSafeInteger(K) || K < 1) throw new RangeError(`K must be >= 1 (got ${K})`);
	expertShape(numExperts, topK);
	finiteRange(overlapScale, "overlapScale", Number.MIN_VALUE, 1);
	if (K === 1) return Math.min(topK, numExperts);
	const effK = 1 + (K - 1) * overlapScale;
	const missProb = Math.pow(Math.max(0, 1 - topK / numExperts), effK);
	return numExperts * (1 - missProb);
}

/**
 * Exact expected committed tokens when verifying `K` tokens (`1` anchor + `K-1` drafts) whose
 * marginal conditional acceptance probabilities are `probs[0..K-2]`:
 *   E[committed(K)] = 1 + sum_{m=1}^{K-1} prod_{j=0}^{m-1} p_j
 */
export function expectedCommittedTokens(probs: readonly number[], K: number): number {
	if (!Number.isSafeInteger(K) || K < 1) throw new RangeError(`K must be >= 1 (got ${K})`);
	finiteInputs(probs);
	let total = 1.0;
	let cum = 1.0;
	const nDraft = Math.min(K - 1, probs.length);
	for (let j = 0; j < nDraft; j++) {
		const p = clamp(probs[j]!, 0, 1);
		cum *= p;
		total += cum;
	}
	return total;
}

/**
 * Generate realistic Zipfian or uniform MoE routing IDs `[numTokens, topK]` (strictly distinct experts
 * per token) for controlled WebGPU MoE kernel bandwidth benchmarking across K=1..8.
 */
export function sampleRoutedExpertIds(
	numTokens: number,
	topK: number,
	numExperts: number,
	zipfExponent: number,
	seed = 20260424,
): { routeIds: Uint32Array; uniqueExperts: number } {
	if (!Number.isSafeInteger(numTokens) || numTokens < 1) throw new RangeError("numTokens must be >= 1");
	expertShape(numExperts, topK);
	if (!Number.isFinite(zipfExponent) || zipfExponent < 0) throw new RangeError("zipfExponent must be >= 0");

	const weights = new Float64Array(numExperts);
	let wSum = 0;
	for (let e = 0; e < numExperts; e++) {
		const w = zipfExponent === 0 ? 1.0 : 1.0 / Math.pow(e + 1, zipfExponent);
		weights[e] = w;
		wSum += w;
	}
	const cdf = new Float64Array(numExperts);
	let acc = 0;
	for (let e = 0; e < numExperts; e++) {
		acc += weights[e]! / wSum;
		cdf[e] = acc;
	}
	cdf[numExperts - 1] = 1.0;

	let s = seed >>> 0;
	const nextRand = () => {
		s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
		return s / 0x100000000;
	};

	const routeIds = new Uint32Array(numTokens * topK);
	const seenGlobal = new Uint8Array(numExperts);
	const seenTok = new Uint8Array(numExperts);

	for (let t = 0; t < numTokens; t++) {
		seenTok.fill(0);
		for (let k = 0; k < topK; k++) {
			let picked = -1;
			for (let tries = 0; tries < 64; tries++) {
				const u = nextRand();
				let lo = 0;
				let hi = numExperts - 1;
				while (lo < hi) {
					const mid = (lo + hi) >>> 1;
					if (cdf[mid]! < u) lo = mid + 1;
					else hi = mid;
				}
				if (!seenTok[lo]) {
					picked = lo;
					break;
				}
			}
			if (picked === -1) {
				for (let e = 0; e < numExperts; e++) {
					if (!seenTok[e]) {
						picked = e;
						break;
					}
				}
			}
			seenTok[picked] = 1;
			seenGlobal[picked] = 1;
			routeIds[t * topK + k] = picked;
		}
	}

	let uniqueExperts = 0;
	for (let e = 0; e < numExperts; e++) if (seenGlobal[e]) uniqueExperts++;
	return { routeIds, uniqueExperts };
}

/**
 * Online Routing-Aware Dynamic-K Speculative Verify Controller.
 */
export class InklingDynamicKController {
	readonly maxK: number;
	readonly numExperts: number;
	readonly topK: number;
	readonly routingOverlapScale: number;
	private readonly emaAlpha: number;
	private readonly calLr: number;
	private draftBodyMs: number;
	private draftPerTokMs: number;

	// Online EMA verify latencies indexed by K (1..maxK); only meaningful where observedVerify[K] is set
	private readonly emaVerifyMs: Float64Array;
	// Analytic prior curve used as the shape coordinate for bracketing interpolation and nearest-anchor scaling
	// of widths not yet measured, avoiding order-dependent single-scalar drift across mixed timing regimes.
	private readonly priorVerifyMs: Float64Array;
	private readonly observedVerify: Uint8Array;
	private observedVerifyCount = 0;
	private readonly kHistogram: Uint32Array;
	// Online logistic calibration for margin -> acceptance probability: p = sigmoid(calSlope * margin + calBias)
	private calSlope = 1.0;
	private calBias = 0.0;

	private steps = 0;
	private totalCommitted = 0;
	private totalDrafted = 0;
	private totalAccepted = 0;
	private totalVerifyMs = 0;
	private totalDraftMs = 0;

	constructor(cfg: DynamicKCostModelConfig = {}) {
		this.maxK = cfg.maxK ?? INKLING_MAX_SPEC_K;
		if (!Number.isSafeInteger(this.maxK) || this.maxK < 2 || this.maxK > 16) {
			throw new RangeError(`maxK must be in 2..16 (got ${this.maxK})`);
		}
		this.numExperts = cfg.numExperts ?? INKLING_MOE_EXPERTS;
		this.topK = cfg.topK ?? INKLING_MOE_TOPK;
		this.routingOverlapScale = cfg.routingOverlapScale ?? 0.85;
		this.emaAlpha = cfg.latencyEmaAlpha ?? 0.2;
		this.calLr = cfg.calibrationLr ?? 0.08;
		this.draftBodyMs = cfg.draftBodyMs ?? 2.5;
		this.draftPerTokMs = cfg.draftPerTokMs ?? 1.2;

		const fixedVerifyMs = cfg.fixedVerifyMs ?? 16.0;
		const perTokenVerifyMs = cfg.perTokenVerifyMs ?? 1.5;
		const msPerUniqueExpert = cfg.msPerUniqueExpert ?? 1.05;

		expertShape(this.numExperts, this.topK);
		finiteRange(this.routingOverlapScale, "routingOverlapScale", Number.MIN_VALUE, 1);
		finiteRange(this.emaAlpha, "latencyEmaAlpha", Number.MIN_VALUE, 1);
		finiteRange(this.calLr, "calibrationLr", 0, 0.5);
		for (const cost of [this.draftBodyMs, this.draftPerTokMs, fixedVerifyMs, perTokenVerifyMs, msPerUniqueExpert]) finiteRange(cost, "cost", 0);
		this.emaVerifyMs = new Float64Array(this.maxK + 1);
		this.priorVerifyMs = new Float64Array(this.maxK + 1);
		this.observedVerify = new Uint8Array(this.maxK + 1);
		this.kHistogram = new Uint32Array(this.maxK + 1);
		for (let k = 1; k <= this.maxK; k++) {
			const u = expectedUniqueExpertsPerLayer(k, this.numExperts, this.topK, this.routingOverlapScale);
			const value = fixedVerifyMs + perTokenVerifyMs * k + msPerUniqueExpert * u;
			finiteRange(value, "verify latency", Number.MIN_VALUE);
			this.emaVerifyMs[k] = value;
			this.priorVerifyMs[k] = value;
		}
	}

	/**
	 * Measured EMA latency for width `K`, or an order-invariant estimate from observed neighbors:
	 *   - bracketed by observed `lo < K < hi`: interpolate along `priorVerifyMs` between `emaVerifyMs[lo]` and `emaVerifyMs[hi]`;
	 *   - single-sided (`lo` or `hi` only): scale `priorVerifyMs[K]` by the nearest observed neighbor's measured/prior ratio;
	 *   - no widths observed yet: fall back to `priorVerifyMs[K]`.
	 */
	private verifyBaseMs(K: number): number {
		if (this.observedVerify[K]) return this.emaVerifyMs[K]!;
		if (this.observedVerifyCount === 0) return this.priorVerifyMs[K]!;
		let lo = 0;
		for (let j = K - 1; j >= 1; j--) {
			if (this.observedVerify[j]) {
				lo = j;
				break;
			}
		}
		let hi = 0;
		for (let j = K + 1; j <= this.maxK; j++) {
			if (this.observedVerify[j]) {
				hi = j;
				break;
			}
		}
		if (lo > 0 && hi > 0) {
			const pLo = this.priorVerifyMs[lo]!;
			const pHi = this.priorVerifyMs[hi]!;
			const span = pHi - pLo;
			const t = span > 0 ? clamp((this.priorVerifyMs[K]! - pLo) / span, 0, 1) : (K - lo) / (hi - lo);
			return this.emaVerifyMs[lo]! + t * (this.emaVerifyMs[hi]! - this.emaVerifyMs[lo]!);
		}
		const anchor = lo > 0 ? lo : hi;
		return this.priorVerifyMs[K]! * (this.emaVerifyMs[anchor]! / this.priorVerifyMs[anchor]!);
	}

	/** Seed the exact measured GPU verification latency curve `T_verify(1..maxK)` from a live hardware sweep. */
	seedVerifyCurve(measuredMsByK: Record<number, number>): void {
		for (let k = 1; k <= this.maxK; k++) if (measuredMsByK[k] !== undefined) finiteRange(measuredMsByK[k]!, "verify latency", Number.MIN_VALUE);
		for (let k = 1; k <= this.maxK; k++) {
			const v = measuredMsByK[k];
			if (typeof v === "number" && Number.isFinite(v) && v > 0) {
				this.emaVerifyMs[k] = v;
				if (!this.observedVerify[k]) {
					this.observedVerify[k] = 1;
					this.observedVerifyCount++;
				}
			}
		}
	}

	/** Discard measurements taken with a different timing source, retaining decode counters. */
	resetVerifyLatencyModel(): void {
		this.emaVerifyMs.set(this.priorVerifyMs);
		this.observedVerify.fill(0);
		this.observedVerifyCount = 0;
	}

	/** Current draft latency model (see `setDraftLatencyModel`). */
	getDraftLatencyModel(): { draftBodyMs: number; draftPerTokMs: number } {
		return { draftBodyMs: this.draftBodyMs, draftPerTokMs: this.draftPerTokMs };
	}

	/** Update draft latency model from live measurements. */
	setDraftLatencyModel(draftBodyMs: number, draftPerTokMs: number): void {
		if (!Number.isFinite(draftBodyMs) || draftBodyMs < 0) throw new RangeError("Invalid draftBodyMs");
		if (!Number.isFinite(draftPerTokMs) || draftPerTokMs < 0) throw new RangeError("Invalid draftPerTokMs");
		this.draftBodyMs = draftBodyMs;
		this.draftPerTokMs = draftPerTokMs;
	}

	/** Convert drafter top-1/top-2 logit margins into calibrated acceptance probabilities. */
	calibrateMargins(margins: readonly number[]): number[] {
		finiteInputs(margins);
		return margins.map((m) => clamp(sigmoid(this.calSlope * m + this.calBias), 0.001, 0.999));
	}

	/** Estimated cost of a nonnegative draft count, including drafts already computed before truncation. */
	estimateDraftMs(numDraft: number): number {
		integerRange(numDraft, "numDraft", 0);
		if (numDraft <= 0) return 0;
		const value = this.draftBodyMs + this.draftPerTokMs * numDraft;
		finiteRange(value, "draft latency", 0);
		return value;
	}

	/** Estimated verify latency for width `K` (optionally adjusted by observed/predicted unique experts). */
	estimateVerifyMs(K: number, predictedUniqueExperts?: number): number {
		integerRange(K, "K", 1, this.maxK);
		if (predictedUniqueExperts !== undefined) finiteRange(predictedUniqueExperts, "predictedUniqueExperts", Number.MIN_VALUE, this.numExperts);
		const base = this.verifyBaseMs(K);
		if (predictedUniqueExperts === undefined || !Number.isFinite(predictedUniqueExperts) || predictedUniqueExperts <= 0) {
			return base;
		}
		const expU = expectedUniqueExpertsPerLayer(K, this.numExperts, this.topK, this.routingOverlapScale);
		// Adjust only the MoE-variable fraction proportional to unique-expert ratio
		const ratio = clamp(predictedUniqueExperts / Math.max(1, expU), 0.5, 1.5);
		const k1 = this.verifyBaseMs(1);
		const variable = Math.max(0, base - k1 * 0.65);
		return k1 * 0.65 + variable * ratio;
	}

	/**
	 * Choose the throughput-maximizing verify width `K* in 1..limitK` given either:
	 *   - `probs`: direct per-draft-token acceptance probabilities `p[0..n-1]`, OR
	 *   - `margins`: drafter top-1 minus top-2 logit margins `m[0..n-1]`.
	 * Optional `predictedUniqueExpertsByK[K]` allows routing-aware expert-budget adjustments.
	 */
	chooseOptimalK(input: {
		probs?: readonly number[];
		margins?: readonly number[];
		maxAllowedK?: number;
		predictedUniqueExpertsByK?: Readonly<Record<number, number>>;
		/** If true, draft body cost is already sunk before choosing verify width K (draft-then-truncate). */
		draftCostSunk?: boolean;
	}): DynamicKDecision {
		if (input.maxAllowedK !== undefined) integerRange(input.maxAllowedK, "maxAllowedK", 1);
		if (input.probs) finiteInputs(input.probs);
		const probs = input.probs
			? input.probs.map((p) => clamp(p, 0, 1))
			: input.margins
				? this.calibrateMargins(input.margins)
				: [];
		const limitK = Math.min(this.maxK, input.maxAllowedK ?? this.maxK, probs.length + 1);
		const sunkDraftMs = input.draftCostSunk ? this.estimateDraftMs(probs.length) : 0;

		let bestK = 1;
		let bestTps = -1;
		let bestCommit = 1;
		let bestMs = this.estimateVerifyMs(1, input.predictedUniqueExpertsByK?.[1]) + sunkDraftMs;

		for (let k = 1; k <= limitK; k++) {
			const eCommit = expectedCommittedTokens(probs, k);
			const draftMs = input.draftCostSunk ? sunkDraftMs : this.estimateDraftMs(k - 1);
			const verifyMs = this.estimateVerifyMs(k, input.predictedUniqueExpertsByK?.[k]);
			const totalMs = draftMs + verifyMs;
			const tps = totalMs > 0 ? (eCommit * 1000) / totalMs : 0;
			if (tps > bestTps) {
				bestTps = tps;
				bestK = k;
				bestCommit = eCommit;
				bestMs = totalMs;
			}
		}

		return {
			chosenK: bestK,
			numDraft: bestK - 1,
			expectedCommitted: bestCommit,
			estimatedStepMs: bestMs,
			expectedTokPerSec: bestTps,
			calibratedProbs: probs.slice(0, Math.max(0, bestK - 1)),
			expectedUniqueExperts:
				input.predictedUniqueExpertsByK?.[bestK] ??
				expectedUniqueExpertsPerLayer(bestK, this.numExperts, this.topK, this.routingOverlapScale),
		};
	}

	/**
	 * Online early-stop predicate during Recurrent Markov Head drafting:
	 * returns true once adding another draft token cannot improve expected tok/s over stopping at `draftedSoFar + 1`.
	 */
	shouldStopDrafting(probsSoFar: readonly number[]): boolean {
		finiteInputs(probsSoFar);
		const curK = probsSoFar.length + 1;
		if (curK >= this.maxK) return true;
		if (curK === 1) return false;
		let prefix = 1;
		for (const p of probsSoFar) prefix *= clamp(p, 0, 1);
		const curCommit = expectedCommittedTokens(probsSoFar, curK);
		const curMs = this.estimateDraftMs(curK - 1) + this.estimateVerifyMs(curK);
		// Every remaining conditional probability can be1. Check every reachable width,
		// since a measured cost curve need not be monotonic.
		for (let k = curK + 1; k <= this.maxK; k++) {
			const upperCommit = curCommit + prefix * (k - curK);
			const ms = this.estimateDraftMs(k - 1) + this.estimateVerifyMs(k);
			if (upperCommit / ms >= curCommit / curMs) return false;
		}
		return true;
	}

	/** Record an observed speculative verify step to update EMA latencies & online margin calibration. */
	observe(obs: DynamicKStepObservation): void {
		if (!Number.isSafeInteger(obs.K) || obs.K < 1 || obs.K > this.maxK) {
			throw new RangeError(`Observed K (${obs.K}) out of range 1..${this.maxK}`);
		}
		if (!Number.isFinite(obs.verifyMs) || obs.verifyMs <= 0) {
			throw new RangeError(`verifyMs must be finite and > 0 (got ${obs.verifyMs})`);
		}
		const nDraft = obs.K - 1;
		integerRange(obs.accepted, "accepted", 0, nDraft);
		if (obs.draftMs !== undefined) finiteRange(obs.draftMs, "draftMs", 0);
		if (obs.margins) finiteInputs(obs.margins);
		if (obs.rawProbs) finiteInputs(obs.rawProbs);
		const accepted = obs.accepted;

		this.steps++;
		this.kHistogram[obs.K] = (this.kHistogram[obs.K] ?? 0) + 1;
		this.totalCommitted += accepted + 1;
		this.totalDrafted += nDraft;
		this.totalAccepted += accepted;
		this.totalVerifyMs += obs.verifyMs;
		if (obs.draftMs !== undefined && Number.isFinite(obs.draftMs) && obs.draftMs >= 0) {
			this.totalDraftMs += obs.draftMs;
		}

		// Update EMA verify latency for K. The first measurement on an uncalibrated model replaces the prior outright;
		// once any width has been observed or seeded, cap transient stalls relative to the calibrated estimate.
		// A width that looks slow stops being picked and re-timed, so one stalled step could rule it out for the session.
		const verifyMs = this.observedVerifyCount > 0
			? Math.min(obs.verifyMs, MAX_SLOW_SAMPLE_RATIO * this.verifyBaseMs(obs.K))
			: obs.verifyMs;
		this.emaVerifyMs[obs.K] = this.observedVerify[obs.K]
			? (1 - this.emaAlpha) * this.emaVerifyMs[obs.K]! + this.emaAlpha * verifyMs
			: verifyMs;
		if (!this.observedVerify[obs.K]) {
			this.observedVerify[obs.K] = 1;
			this.observedVerifyCount++;
		}

		// Online logistic SGD update on margins (all positions 0..min(accepted, nDraft-1) have observed labels!)
		if (obs.margins && this.calLr > 0 && nDraft > 0) {
			const observedPositions = Math.min(accepted + 1, nDraft, obs.margins.length);
			for (let j = 0; j < observedPositions; j++) {
				const m = obs.margins[j]!;
				if (!Number.isFinite(m)) continue;
				const y = j < accepted ? 1.0 : 0.0;
				const pred = sigmoid(this.calSlope * m + this.calBias);
				const err = y - pred;
				this.calSlope = clamp(this.calSlope + this.calLr * err * clamp(m, -6, 6), 0.1, 4.0);
				this.calBias = clamp(this.calBias + this.calLr * err, -4.0, 4.0);
			}
		}
	}

	getStats(): DynamicKStats {
		return {
			steps: this.steps,
			totalCommitted: this.totalCommitted,
			totalDrafted: this.totalDrafted,
			totalAccepted: this.totalAccepted,
			totalVerifyMs: this.totalVerifyMs,
			totalDraftMs: this.totalDraftMs,
			kHistogram: Array.from(this.kHistogram),
			emaVerifyMs: Array.from(this.emaVerifyMs, (_, k) => (k === 0 ? 0 : this.verifyBaseMs(k))),
			calibrationTemp: this.calSlope,
			calibrationBias: this.calBias,
		};
	}
}
