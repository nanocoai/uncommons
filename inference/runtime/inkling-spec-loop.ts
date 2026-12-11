// inference/runtime/inkling-spec-loop.ts
//
// End-to-End Speculative Decoding Loop for Inkling 2 Mini in Browser WebGPU.
//
// Composes three landed Mission #2 runtime modules with zero modifications to any existing file:
//   1. `InklingSpecEngine` (`inference/runtime/inkling-spec-engine.ts`) — 48-visit batched K=1..8
//      NVFP4/MXFP8 target verifier with capture taps `[5, 23, 41, 48]` & ring-safe KV/SConv rollback
//   2. `InklingDFlareDrafter` (`inference/runtime/inkling-dspark-drafter-runtime.ts`) — 3-layer
//      DFlare + Recurrent Markov Head drafter with rollback-safe incremental context KV commit
//   3. `InklingDynamicKController` (`inference/runtime/inkling-dynamic-spec.ts`) — online
//      routing-aware adaptive verify width controller `K ∈ 1..8`
//
// Strict invariants enforced on every step:
//   - Only the `committed` (`1..K`) accepted target positions' 4-tap stacks are committed into the
//     drafter KV cache, so `target.currentPosition === drafter.contextLength` after every prefill,
//     accept-all, partial-accept, and reject-all step (zero drafter KV drift on rollback).
//   - Lossless greedy equivalence with sequential K=1 `InklingSpecEngine` decode across all fixed
//     widths `K ∈ 1..8` and adaptive dynamic-K policies.

import type {
	InklingBurstStepResult,
	InklingDecodeBackend,
	InklingStreamDecodeOptions,
	InklingStreamDecodeResult,
} from "../generate/inkling-chat.ts";
import {
	InklingKvCheckpoints,
	combineStateSnapshots,
	prefillWithCheckpoints,
	type InklingCheckpointable,
	type InklingDeltaExportedState,
	type InklingExportedState,
	type InklingKvCheckpointOptions,
	type InklingStateImportHeader,
	type InklingStatePrefixMark,
	type InklingStateSnapshot,
} from "./inkling-kv-checkpoints.ts";
import {
	InklingKvPersistence,
	type InklingComposedStreamContext,
	type InklingKvPersistOptions,
	type InklingKvPrefixStore,
	type InklingPersistable,
} from "./inkling-kv-store.ts";
import type { OpenPack } from "../loader/inkling-opfs-store.ts";
import type { InklingSampling } from "../webgpu/inkling-sampling.ts";
import {
	fetchSafetensorsHeader,
	fetchSafetensorsTensor,
	parseSafetensorsBuffer,
} from "../loader/safetensors.ts";
import {
	INKLING_MTP_PUBLISHED_CONFIG,
	InklingDFlareCpuReference,
	InklingDFlareDrafter,
	hasPackedMtpDrafter,
	type GpuCommitSource,
	type InklingDFlareDrafterOptions,
	type InklingMtpConfig,
} from "./inkling-dspark-drafter-runtime.ts";
import {
	INKLING_MAX_SPEC_K,
	InklingDynamicKController,
	type DynamicKCostModelConfig,
	type DynamicKStats,
} from "./inkling-dynamic-spec.ts";
import {
	InklingRealCpuReference,
} from "./inkling-real-reference.ts";
import {
	INKLING_2_MINI_PUBLISHED_CONFIG,
	type InklingRealConfig,
} from "./inkling-real-types.ts";
import {
	InklingSpecEngine,
	type GpuTreeTapCommit,
	type InklingDrafterWeightBindings,
	type InklingSpecEngineOptions,
	type InklingSpecPackOptions,
	type InklingVerifyBatchResult,
	type InklingVerifyTreeResult,
} from "./inkling-spec-engine.ts";
import {
	matchPromptCopySuffix,
	type DFlash2DraftTreeBuffers,
	type DFlash2DraftTreeOptions,
	type DFlash2DraftTreeResult,
} from "./inkling-dflash2-drafter.ts";

// The opt-in DFlash 2 drafter, for `PackSpecLoopOptions.drafterFactory` (re-exported so callers that lazy-load this
// module get it without a second loader entry).
export {
	DFLASH2_HF_REVISION,
	DFLASH2_HF_URL,
	DFLASH2_WEIGHTS_ID,
	InklingDFlash2Drafter,
	dflash2DrafterFactory,
	matchPromptCopySuffix,
	readPackEmbedNorm,
} from "./inkling-dflash2-drafter.ts";

/** In dynamic mode, after this many consecutive K=1 steps the loop verifies one draft (K=2) to refresh acceptance stats. */
export const DYNAMIC_K1_PROBE_EVERY = 16;
/** With `confidenceMaxK`: one-token steps to take before drafting again once drafting looks slower. */
const CONFIDENCE_K1_RUN = 8;

export interface EmpiricalAcceptanceTrackerOptions {
	maxDraft?: number;
	priorAlpha?: number;
	priorStrength?: number;
	emaDecay?: number;
}

/**
 * Online estimator of conditional per-draft-position acceptance probabilities:
 *   p_j = P(draft[j] accepted | draft[0..j-1] accepted)
 * Uses Laplace-smoothed EMA updates so rejected trailing positions (never reached conditionally)
 * are not falsely penalized, matching `expectedCommittedTokens` in `InklingDynamicKController`.
 */
export class EmpiricalAcceptanceTracker {
	readonly maxDraft: number;
	readonly priorAlpha: number;
	readonly priorStrength: number;
	readonly emaDecay: number;
	private readonly successes: Float64Array;
	private readonly trials: Float64Array;
	// K=1 steps elapsed since the last draft observation (capped at 4); applied lazily on the next
	// draft observation so K=1 steps never drift `getProbs()` toward `priorAlpha`, while a probe after
	// a low-acceptance stretch can recover rapidly when acceptance shifts upward.
	private staleSteps = 0;

	constructor(opts: EmpiricalAcceptanceTrackerOptions = {}) {
		this.maxDraft = opts.maxDraft ?? INKLING_MAX_SPEC_K - 1;
		this.priorAlpha = opts.priorAlpha ?? 0.65;
		this.priorStrength = opts.priorStrength ?? 2.0;
		this.emaDecay = opts.emaDecay ?? 0.92;
		if (!Number.isSafeInteger(this.maxDraft) || this.maxDraft < 1 || this.maxDraft > INKLING_MAX_SPEC_K - 1) {
			throw new RangeError(`maxDraft (${this.maxDraft}) must be in 1..${INKLING_MAX_SPEC_K - 1}`);
		}
		if (!Number.isFinite(this.priorAlpha) || this.priorAlpha < 0 || this.priorAlpha > 1) {
			throw new RangeError(`priorAlpha (${this.priorAlpha}) must be in [0, 1]`);
		}
		if (!Number.isFinite(this.priorStrength) || this.priorStrength <= 0) {
			throw new RangeError(`priorStrength (${this.priorStrength}) must be > 0`);
		}
		if (!Number.isFinite(this.emaDecay) || this.emaDecay <= 0 || this.emaDecay > 1) {
			throw new RangeError(`emaDecay (${this.emaDecay}) must be in (0, 1]`);
		}
		this.successes = new Float64Array(this.maxDraft);
		this.trials = new Float64Array(this.maxDraft);
	}

	reset(): void {
		this.successes.fill(0);
		this.trials.fill(0);
		this.staleSteps = 0;
	}

	observe(numDraft: number, accepted: number): void {
		if (!Number.isSafeInteger(numDraft) || numDraft < 0 || numDraft > this.maxDraft) {
			throw new RangeError(`numDraft (${numDraft}) out of bounds 0..${this.maxDraft}`);
		}
		if (!Number.isSafeInteger(accepted) || accepted < 0 || accepted > numDraft) {
			throw new RangeError(`accepted (${accepted}) out of bounds 0..${numDraft}`);
		}
		if (numDraft === 0) {
			if (this.staleSteps < 4) this.staleSteps++;
			return;
		}
		const staleFactor = this.staleSteps > 0 ? Math.pow(this.emaDecay, this.staleSteps) : 1;
		const stepFactor = staleFactor * this.emaDecay;
		this.staleSteps = 0;
		const nAccept = Math.min(accepted, numDraft);
		for (let j = 0; j < nAccept; j++) {
			this.trials[j] = this.trials[j]! * stepFactor + 1;
			this.successes[j] = this.successes[j]! * stepFactor + 1;
		}
		if (accepted < numDraft) {
			this.trials[accepted] = this.trials[accepted]! * stepFactor + 1;
			this.successes[accepted] = this.successes[accepted]! * stepFactor;
			// Unreached positions within the drafted prefix only age by elapsed K=1 steps (not penalized).
			if (staleFactor !== 1) {
				for (let j = accepted + 1; j < numDraft; j++) {
					this.trials[j] = this.trials[j]! * staleFactor;
					this.successes[j] = this.successes[j]! * staleFactor;
				}
			}
		}
		// Decay deeper positions beyond `numDraft` so stale misses fade and hierarchical shrinkage can re-widen K.
		for (let j = numDraft; j < this.maxDraft; j++) {
			this.trials[j] = this.trials[j]! * stepFactor;
			this.successes[j] = this.successes[j]! * stepFactor;
		}
	}

	getProbs(count = this.maxDraft): number[] {
		if (!Number.isSafeInteger(count) || count < 0 || count > this.maxDraft) {
			throw new RangeError(`count (${count}) out of bounds 0..${this.maxDraft}`);
		}
		const out: number[] = [];
		for (let j = 0; j < count; j++) {
			// Hierarchical prior: position j shrinks toward position j-1's estimate (not a fixed prior), so deeper positions
			// that were rarely or never reached follow the observed acceptance and the controller can widen K again.
			const prior = j === 0 ? this.priorAlpha : out[j - 1]!;
			const p = (this.successes[j]! + this.priorStrength * prior) / (this.trials[j]! + this.priorStrength);
			out.push(p < 0 ? 0 : p > 1 ? 1 : p);
		}
		return out;
	}
}

/**
 * Transpose `InklingSpecEngine` tap readbacks (`Map<visitId, Float32Array[K * H]>`) into the exact
 * contiguous `[committedCount, targetLayerIds.length, hiddenSize]` buffer expected by
 * `InklingDFlareDrafter.commitContextTaps`, strictly dropping rejected positions `[committed..K-1]`.
 */
/** Verify GPU time plus draft GPU time. A missing sample on either side stays missing. */
export function decodeStepGpuMs(verifyGpuMs: number | null, draftGpuMs: number | null): number | null {
	if (verifyGpuMs === null || draftGpuMs === null) return null;
	return verifyGpuMs + draftGpuMs;
}

export function packCommittedTaps(
	taps: Map<number, Float32Array>,
	targetLayerIds: readonly number[],
	committedCount: number,
	hiddenSize: number,
): Float32Array {
	if (!Number.isSafeInteger(committedCount) || committedCount < 1) {
		throw new RangeError(`committedCount (${committedCount}) must be >= 1`);
	}
	if (!Number.isSafeInteger(hiddenSize) || hiddenSize < 1) {
		throw new RangeError(`hiddenSize (${hiddenSize}) must be >= 1`);
	}
	const numTaps = targetLayerIds.length;
	if (numTaps < 1) throw new RangeError("targetLayerIds must be non-empty");

	const arrays: Float32Array[] = [];
	const minLen = committedCount * hiddenSize;
	for (let ti = 0; ti < numTaps; ti++) {
		const vid = targetLayerIds[ti]!;
		const arr = taps.get(vid);
		if (!arr) throw new RangeError(`Missing capture tap for visit ${vid}`);
		if (arr.length < minLen) {
			throw new RangeError(`Capture tap visit ${vid} too short: got ${arr.length}, need >= ${minLen}`);
		}
		arrays.push(arr);
	}

	const out = new Float32Array(committedCount * numTaps * hiddenSize);
	for (let p = 0; p < committedCount; p++) {
		const srcOff = p * hiddenSize;
		for (let ti = 0; ti < numTaps; ti++) {
			const dstOff = (p * numTaps + ti) * hiddenSize;
			out.set(arrays[ti]!.subarray(srcOff, srcOff + hiddenSize), dstOff);
		}
	}
	return out;
}

export interface InklingSpecLoopOptions {
	controller?: InklingDynamicKController;
	controllerConfig?: DynamicKCostModelConfig;
	trackerOptions?: EmpiricalAcceptanceTrackerOptions;
	/** Default decode width policy (`"dynamic"` uses `InklingDynamicKController`; `"fixed"` uses `verifyK`). */
	defaultMode?: "dynamic" | "fixed";
	defaultVerifyK?: number;
	/**
	 * With a shared device, the drafter leaves its draft ids in a GPU buffer and the verify reads them from there in queue
	 * order, so a step waits on one readback (the verify's) instead of two. Wide prefill chunks also hand their taps to
	 * the drafter on the GPU, queued behind the chunk, with no tap readback. Separate devices use host draft ids and
	 * host tap commits. Default false.
	 */
	gpuChained?: boolean;
	/** Commit verifier taps on the GPU. Prefill tails (verify-path chunks) still use the host path. */
	gpuTapCommit?: boolean;
	/**
	 * Skip the verify's GPU timestamp readback on steps whose width choice does not use it: fixed-width steps, and K>1
	 * steps on the `"hybrid"` clock. Their reported GPU times are null. Dynamic K=1 steps retain timing, including when pipelined. Default false.
	 */
	skipUnusedGpuTiming?: boolean;
	/**
	 * In `streamDecode`, pipeline consecutive K=1 steps: each next step is submitted before the previous one is read
	 * back, with its anchor fed from the previous verify's argmax on the GPU and its taps committed to the drafter on
	 * the GPU. Tokens are identical; on a stop the step already in flight still runs (reported in `fedTokens`).
	 * Default false.
	 */
	pipelineK1?: boolean;
	/**
	 * Which costs the dynamic-K controller learns. `"gpu"` (default): every step's verify GPU span plus the draft's GPU
	 * time. `"hybrid"`: K=1 steps keep their GPU span, which is what they cost once `pipelineK1` overlaps them, while
	 * wider steps are scored at their full wall time (start of step to readback), which includes the CPU/readback gap
	 * the GPU span misses and, when GPU-chained, the draft itself, so the controller's separate draft estimate is zeroed
	 * while it is active. Scoring every step at wall time instead fails: a lone K=1 step never pipelines, looks
	 * expensive and is never sampled again. Can be changed between steps.
	 */
	controllerClock?: "gpu" | "hybrid";
	/**
	 * Read prompts in wide chunks of this many tokens (a multiple of 8, 16..`InklingSpecEngine.MAX_WIDE_PREFILL_TOKENS`) with `InklingSpecEngine.prefillWide`
	 * when the target supports it (Q3 experts): all chunk tokens share one routed-expert pass per visit. Output, KV and
	 * conv state are bit-identical to 8-token chunks. 0 (default) keeps 8-token chunks.
	 */
	widePrefillTokens?: number;
	/**
	 * Opt-in W <= 8 DFlash2 GPU best-first draft tree + ancestor-masked tree verification (`forwardVerifyTree`).
	 * Requires a tree-capable drafter (`InklingDFlash2Drafter`) on the same GPUDevice. Default false.
	 */
	useDraftTree?: boolean;
	/** When `useDraftTree` is true, merge prompt/history suffix n-gram continuations via `matchPromptCopySuffix`. Default true. */
	treePromptCopy?: boolean;
	/** Optional overrides forwarded to `drafter.draftTree()` when `useDraftTree` is true. */
	treeOptions?: Omit<DFlash2DraftTreeOptions, "gpuOnly" | "copyIds">;
	/**
	 * In `streamDecode`, when the last `promptCopyMinMatch` tokens already occurred in the recent history, draft what
	 * followed them there (up to 7 tokens within the verify-width limit) instead of running the drafter. Pays off when the output
	 * repeats the prompt, such as rewriting a file; 16 was faster than 5 or 8. Not used with `useDraftTree`. 0 (default): off.
	 */
	promptCopyMinMatch?: number;
	/**
	 * Widest verify (`1..8`) for a copied draft in dynamic mode, replacing the call's `maxVerifyK` for that step only.
	 * Copied text is accepted far more often than drafted text, so a wider step pays off. 0 (default): `maxVerifyK` applies.
	 */
	promptCopyMaxK?: number;
	/**
	 * In dynamic mode, draft this many tokens minus one (`2..8`), read back how sure the drafter is of each, and verify
	 * only as many as pay off. `streamDecode` uses it instead of a `maxVerifyK` above 1. Needs a drafter with
	 * `hasDraftConfidence` and the `"gpu"` clock; not used with `useDraftTree`. 0 (default): the controller picks the
	 * width from past acceptance.
	 */
	confidenceMaxK?: number;
}

export interface SpecLoopPrefillResult {
	anchorToken: number;
	position: number;
	drafterContextLength: number;
	prefillWallMs: number;
	targetGpuMs: number | null;
	drafterCommitWallMs: number;
}

export interface SpecLoopStepRecord {
	stepIndex: number;
	basePos: number;
	chosenK: number;
	anchorToken: number;
	/** Drafted token ids. With `gpuChained` only the accepted prefix is known on the CPU; use `numDrafted` for counts. */
	draftedTokens: number[];
	/** Number of tokens drafted this step. */
	numDrafted: number;
	accepted: number;
	committed: number;
	emittedTokens: number[];
	nextAnchor: number;
	targetPosition: number;
	drafterContextLength: number;
	draftWallMs: number;
	/** Draft GPU time. `0` when this step ran no GPU draft. `null` when a GPU draft ran and was not timed. */
	draftGpuMs: number | null;
	verifyWallMs: number;
	verifyGpuMs: number | null;
	commitWallMs: number;
	stepWallMs: number;
}

export interface SpecLoopStepOptions {
	mode?: "dynamic" | "fixed";
	verifyK?: number;
	maxVerifyK?: number;
	/** With `promptCopyMinMatch`: more text `streamDecode` may copy drafts from, although it is not in the context. */
	copySource?: readonly number[];
	/** Time a confidence draft. Off unless a caller asks, so ordinary chat does not wait on draft timestamps. */
	timeDraftGpu?: boolean;
	/** Optional test hook to override drafted tokens while keeping real drafter KV commit synchronized. */
	draftOverride?: (ctx: {
		anchorToken: number;
		numDraft: number;
		stepIndex: number;
		basePos: number;
	}) => Promise<number[]> | number[];
}

export interface SpecLoopStreamOptions extends SpecLoopStepOptions {
	/** Emitting any of these ends the stream after it. */
	stopTokenIds?: readonly number[];
	/**
	 * The token that usually ends a turn. Drafts after it are not accepted, so a turn ending inside a block leaves nothing
	 * extra in the caches and the next prompt can reuse them. Unlike `stopTokenIds` it does not end the stream.
	 */
	turnEndTokenId?: number;
	signal?: AbortSignal;
	/** Sees every emitted token in order, stop tokens included; return false to stop after it. */
	onToken?: (tokenId: number) => boolean | void;
}

export interface SpecLoopStreamResult {
	emittedTokens: number[];
	/** Tokens appended to the target and drafter caches, in order (the anchor first); may include the last emitted token. */
	fedTokens: number[];
	stopReason: "stop" | "callback" | "aborted" | "length";
	/** The next anchor: the newest token, not yet fed (the token after the last fed one). */
	nextAnchor: number;
	steps: number;
	/** Steps submitted before the previous step was read back (K=1 with GPU anchor feedback). */
	pipelinedSteps: number;
	drafted: number;
	accepted: number;
	gpuMs: number | null;
}

export interface SpecLoopGenerateOptions {
	mode?: "dynamic" | "fixed";
	verifyK?: number;
	maxVerifyK?: number;
	prefillChunkSize?: number;
	/** Truncates returned tokens at EOS; caches retain the whole accepted block. Reset before replaying a truncated prefix. */
	stopOnEos?: boolean;
	recordStepTrace?: boolean;
	onToken?: (tokenId: number, step: SpecLoopStepRecord) => void;
	draftOverride?: SpecLoopStepOptions["draftOverride"];
}

export interface SpecLoopGenerateResult {
	mode: "dynamic" | "fixed";
	promptTokens: number[];
	generatedTokens: number[];
	steps: number;
	totalDrafted: number;
	totalAccepted: number;
	totalCommittedDecode: number;
	meanCommittedPerStep: number;
	acceptanceRate: number;
	prefillWallMs: number;
	prefillTargetGpuMs: number | null;
	prefillDrafterCommitMs: number;
	decodeWallMs: number;
	decodeDraftWallMs: number;
	decodeDraftGpuMs: number | null;
	decodeVerifyWallMs: number;
	decodeVerifyGpuMs: number | null;
	decodeCommitWallMs: number;
	decodeTokPerSec: number;
	finalTargetPosition: number;
	finalDrafterContextLength: number;
	kHistogram: number[];
	controllerStats: DynamicKStats;
	stepTrace?: SpecLoopStepRecord[];
}

/** What `PackSpecLoopOptions.drafterFactory` gets once the pack's target is loaded. */
export interface SpecDrafterFactoryContext {
	device: GPUDevice;
	pack: OpenPack;
	target: InklingSpecEngine;
	/** The target's shared embed / unembed weights (`target.getDrafterWeightBindings()`). */
	bindings: InklingDrafterWeightBindings;
	signal?: AbortSignal;
}

export interface PackSpecLoopOptions {
	targetOptions?: InklingSpecPackOptions;
	/**
	 * Build the drafter for the pack's target instead of the pack's DSpark head, whose weights are then not loaded
	 * (e.g. `dflash2DrafterFactory(url)`). `drafterOptions`, `drafterPack`, `mtpSafetensorsUrl` and `mtpConfig` are
	 * then unused. A drafter the factory returns is destroyed with the loop, or if the loop cannot be built.
	 */
	drafterFactory?: (ctx: SpecDrafterFactoryContext) => Promise<InklingSpecDrafter>;
	drafterOptions?: InklingDFlareDrafterOptions;
	/** Optional separate `OpenPack` containing pre-quantized MTP drafter tensors if not bundled in `pack`. */
	drafterPack?: OpenPack;
	/** Optional fallback raw `mtp.safetensors` URL if neither `pack` nor `drafterPack` bundles MTP tensors. */
	mtpSafetensorsUrl?: string;
	mtpConfig?: InklingMtpConfig;
	loopOptions?: InklingSpecLoopOptions;
}

export interface PublishedSpecLoopUrls {
	modelSafetensorsUrl: string;
	mtpSafetensorsUrl: string;
	configUrl: string;
	quantConfigUrl: string;
}

/**
 * What `InklingSpecLoop` needs from a drafter. Implemented by `InklingDFlareDrafter` (the bundled DSpark head) and
 * `InklingDFlash2Drafter` (the released DFlash 2 head); any drafter over the same target taps and vocabulary fits.
 */
export interface InklingSpecDrafter {
	readonly device: GPUDevice;
	readonly config: {
		readonly hiddenSize: number;
		readonly numTaps: number;
		/** Target layers whose taps the drafter reads, in order; when present the target's taps must match exactly. */
		readonly targetLayerIds?: readonly number[];
		readonly unpaddedVocabSize: number;
		/** Draft block size: the largest verify width is `min(INKLING_MAX_SPEC_K, blockSize)`. */
		readonly blockSize: number;
		/** Non-empty when the drafter keeps a sliding context window; GPU tap commits are then capped at `min(blockSize, slidingWindowSize)` rows. */
		readonly localLayerIds: readonly number[];
		readonly slidingWindowSize: number;
	};
	/** Context rows committed so far; always equal to the target's current position between steps. */
	readonly contextLength: number;
	readonly maxGlobalPositions: number;
	readonly globalPositionCapacity: number;
	ensureContextCapacity(positions: number): Promise<void>;
	/** Append target taps `[count, numTaps, hiddenSize]` as context rows. */
	commitContextTaps(taps4: Float32Array, count: number, opts?: { noWait?: boolean }): Promise<void>;
	/** Optional zero-submit GPU linear block draft encoder (`InklingDFlash2Drafter.encodeDraftBlock`). */
	encodeDraftBlock?(
		enc: GPUCommandEncoder,
		anchorToken: number,
		numDraft: number,
	): { buffer: GPUBuffer; offset: number; size: number };
	/** Draft `numDraft` tokens after `anchorToken`; with `gpuOnly` the ids stay on the GPU in `draftTokenIds`. */
	draftBlock(
		anchorToken: number,
		numDraft: number,
		opts?: { gpuOnly?: boolean },
	): Promise<{ draftTokens: number[]; wallMs: number; gpuMs: number | null; draftTokenIds?: { buffer: GPUBuffer; offset: number; size: number } }>;
	/** Optional: add the target's sampling noise to drafts (`InklingDFlareDrafter.setSampling`). Without it drafts stay greedy. */
	setSampling?(s: InklingSampling | null): void | Promise<void>;
	/** Whether `draftWithConfidence` works on this drafter. */
	readonly hasDraftConfidence?: boolean;
	/** Draft `numDraft` tokens with each one's chance of being accepted once those before it are.
	 * Pass `readGpuMs` only when the caller is already collecting GPU time. */
	draftWithConfidence?(
		anchorToken: number,
		numDraft: number,
		opts?: { readGpuMs?: boolean },
	): Promise<{ draftTokens: number[]; acceptProbs: number[]; gpuMs?: number | null }>;
	/** Encode a commit of the verify step's tap rows straight from the target's GPU buffers (chained loop). */
	encodeCommitFromGpu(enc: GPUCommandEncoder, src: GpuCommitSource): void;
	/** Optional zero-submit GPU-resident W <= 8 best-first tree encoder (`InklingDFlash2Drafter.encodeDraftTree`). */
	encodeDraftTree?(
		enc: GPUCommandEncoder,
		anchorToken: number,
		width: number,
		opts?: Omit<DFlash2DraftTreeOptions, "gpuOnly">,
	): DFlash2DraftTreeBuffers;
	/** Optional GPU-resident W <= 8 best-first tree drafter (`InklingDFlash2Drafter.draftTree`). */
	draftTree?(anchorToken: number, width: number, opts?: DFlash2DraftTreeOptions): Promise<DFlash2DraftTreeResult>;
	/** Optional tree-aware GPU tap commit (`InklingDFlash2Drafter.encodeCommitTreeFromGpu`). */
	encodeCommitTreeFromGpu?: GpuTreeTapCommit["encodeCommitTreeFromGpu"];
	/** Advance the context by the committed row count of the last `encodeCommitFromGpu`. */
	advanceContext(committed: number): void;
	reset(): void;
	captureState(): InklingStateSnapshot;
	restoreState(snapshot: InklingStateSnapshot): void;
	exportState(snapshot: InklingStateSnapshot): Promise<InklingExportedState>;
	/** Optional lower bound on exported bytes, available without reading GPU buffers. */
	exportBytes?(snapshot: InklingStateSnapshot): number;
	importState(state: InklingExportedState, preserveSnapshotsThrough?: number): Promise<void>;
	/** Optional preflights: throw where `restoreState`/`importState` would, before anything is written, so the loop can
	 * reject a drafter part before it touches the target. */
	validateRestoreState?(snapshot: InklingStateSnapshot): void;
	validateImportState?(state: InklingExportedState): void;
	destroy(): void;
}

/**
 * Stateful end-to-end speculative decoding coordinator pairing `InklingSpecEngine` (48-visit target)
 * with `InklingDFlareDrafter` (3-layer DFlare + RMH) and `InklingDynamicKController`.
 */
export class InklingSpecLoop {
	readonly target: InklingSpecEngine;
	readonly drafter: InklingSpecDrafter;
	readonly controller: InklingDynamicKController;
	readonly tracker: EmpiricalAcceptanceTracker;
	readonly defaultMode: "dynamic" | "fixed";
	readonly defaultVerifyK: number;
	/** See `InklingSpecLoopOptions.gpuChained`; can be toggled between steps. */
	gpuChained: boolean;
	gpuTapCommit: boolean;
	/** See `InklingSpecLoopOptions.skipUnusedGpuTiming`; can be toggled between steps. */
	skipUnusedGpuTiming: boolean;
	/** See `InklingSpecLoopOptions.pipelineK1`; can be toggled between calls. */
	pipelineK1: boolean;
	private clock: "gpu" | "hybrid" = "gpu";
	private gpuClockDraftModel: { draftBodyMs: number; draftPerTokMs: number } | null = null;
	/** See `InklingSpecLoopOptions.widePrefillTokens`; can be changed between calls. */
	widePrefillTokens: number;
	/** See `InklingSpecLoopOptions.useDraftTree`; can be toggled between steps. */
	useDraftTree: boolean;
	/** See `setSampling`. */
	private sampling = false;
	/** See `InklingSpecLoopOptions.treePromptCopy`; can be toggled between steps. */
	treePromptCopy: boolean;
	/** Optional overrides forwarded to `drafter.draftTree()` when `useDraftTree` is true. */
	treeOptions: Omit<DFlash2DraftTreeOptions, "gpuOnly" | "copyIds"> | undefined;
	private readonly promptCopyMinMatch: number;
	private readonly promptCopyMaxK: number;
	/** See `InklingSpecLoopOptions.confidenceMaxK`; can be changed between calls. */
	confidenceMaxK: number;
	/** One-token steps left before the next confidence-picked draft. */
	private confidenceK1Left = 0;
	/** Running expected tokens per ms of confidence-picked steps (0 = none yet). */
	private confidenceRate = 0;
	/** Running time such a step spends outside the verify: drafting, its readback and the commit. */
	private confidenceOverheadMs = 5;
	private readonly tokenHistory: number[] = [];
	private static readonly MAX_TOKEN_HISTORY = 8192;
	/** Copying can reach text from much earlier in a conversation, such as a file read many turns ago. */
	private static readonly MAX_COPY_HISTORY = 65_536;
	private get maxTokenHistory(): number {
		return !this.useDraftTree && this.promptCopyMinMatch > 0
			? InklingSpecLoop.MAX_COPY_HISTORY
			: InklingSpecLoop.MAX_TOKEN_HISTORY;
	}
	private readonly maxVerifyKCap: number;
	/** Row-0-based staging for GPU tap commits of wide prefill chunks: one buffer per tap, and the constants 1..rows. */
	private wideCommitStage: { rows: number; rowBytes: number; taps: Map<number, GPUBuffer>; counts: GPUBuffer } | null = null;
	private destroyed = false;
	private busy = false;
	private stepCounter = 0;
	/** Consecutive dynamic-mode steps that chose K=1; see DYNAMIC_K1_PROBE_EVERY. */
	private dynamicK1Streak = 0;
	private readonly stateSnapshots = new WeakMap<InklingStateSnapshot, {
		target: InklingStateSnapshot;
		drafter: InklingStateSnapshot;
		tokenHistory: number[];
		settled: boolean;
	}>();

	constructor(
		target: InklingSpecEngine,
		drafter: InklingSpecDrafter,
		opts: InklingSpecLoopOptions = {},
	) {
		if (target.config.hiddenSize !== drafter.config.hiddenSize) {
			throw new RangeError(
				`Target/drafter hiddenSize mismatch: ${target.config.hiddenSize} vs ${drafter.config.hiddenSize}`,
			);
		}
		if (target.config.targetLayerIds.length !== drafter.config.numTaps) {
			throw new RangeError(
				`Target/drafter tap count mismatch: ${target.config.targetLayerIds.length} vs ${drafter.config.numTaps}`,
			);
		}
		const tapIds = drafter.config.targetLayerIds;
		if (tapIds && (tapIds.length !== target.config.targetLayerIds.length || tapIds.some((id, i) => id !== target.config.targetLayerIds[i]))) {
			throw new RangeError(`Target/drafter tap layers mismatch: [${target.config.targetLayerIds.join(",")}] vs [${tapIds.join(",")}]`);
		}
		if (target.config.unpaddedVocabSize !== drafter.config.unpaddedVocabSize) {
			throw new RangeError(
				`Target/drafter unpaddedVocabSize mismatch: ${target.config.unpaddedVocabSize} vs ${drafter.config.unpaddedVocabSize}`,
			);
		}
		this.target = target;
		this.drafter = drafter;
		this.maxVerifyKCap = Math.min(INKLING_MAX_SPEC_K, drafter.config.blockSize);
		this.defaultMode = opts.defaultMode ?? "dynamic";
		this.checkMode(this.defaultMode);
		this.defaultVerifyK = opts.defaultVerifyK ?? Math.min(4, this.maxVerifyKCap);
		if (!Number.isSafeInteger(this.defaultVerifyK) || this.defaultVerifyK < 1 || this.defaultVerifyK > this.maxVerifyKCap) {
			throw new RangeError(`defaultVerifyK (${this.defaultVerifyK}) must be in 1..${this.maxVerifyKCap}`);
		}
		this.controller =
			opts.controller ??
			new InklingDynamicKController({
				maxK: this.maxVerifyKCap,
				numExperts: target.config.nRoutedExperts,
				topK: target.config.numExpertsPerTok,
				...opts.controllerConfig,
			});
		this.tracker = new EmpiricalAcceptanceTracker({
			maxDraft: this.maxVerifyKCap - 1,
			...opts.trackerOptions,
		});
		this.gpuChained = opts.gpuChained === true;
		this.gpuTapCommit = opts.gpuTapCommit === true;
		this.skipUnusedGpuTiming = opts.skipUnusedGpuTiming === true;
		this.pipelineK1 = opts.pipelineK1 === true;
		if (opts.controllerClock !== undefined) this.controllerClock = opts.controllerClock;
		this.widePrefillTokens = opts.widePrefillTokens ?? 0;
		this.useDraftTree = opts.useDraftTree === true;
		this.treePromptCopy = opts.treePromptCopy !== false;
		this.treeOptions = opts.treeOptions;
		this.promptCopyMinMatch = opts.promptCopyMinMatch ?? 0;
		if (!Number.isSafeInteger(this.promptCopyMinMatch) || this.promptCopyMinMatch < 0) {
			throw new RangeError("promptCopyMinMatch must be a non-negative integer");
		}
		this.promptCopyMaxK = opts.promptCopyMaxK ?? 0;
		if (!Number.isSafeInteger(this.promptCopyMaxK) || this.promptCopyMaxK < 0 || this.promptCopyMaxK > this.maxVerifyKCap) {
			throw new RangeError(`promptCopyMaxK must be in 0..${this.maxVerifyKCap}`);
		}
		this.confidenceMaxK = opts.confidenceMaxK ?? 0;
		if (!Number.isSafeInteger(this.confidenceMaxK) || this.confidenceMaxK < 0 || this.confidenceMaxK > this.maxVerifyKCap) {
			throw new RangeError(`confidenceMaxK must be in 0..${this.maxVerifyKCap}`);
		}
	}

	/**
	 * Load both the 19.53 GB target (`model.safetensors`) and bundled 3-layer DFlare drafter
	 * (`mtp.safetensors`) over OPFS-backed HTTP 206, borrowing retained target BF16 matrices.
	 * If quantization released the BF16 unembed bank, fetch and upload only that matrix for the drafter.
	 * The drafter's 3 layers default to `drafterFormat: "q4"` here: on the published checkpoint this cuts draft time by
	 * 3.0–4.4 ms per step with unchanged coding acceptance (docs/benchmarks/2.4k-q4-drafter-published.md). Pass
	 * `drafterOptions.drafterFormat: "bf16"` to keep the BF16 drafter.
	 */
	static async fromPublishedUrls(
		device: GPUDevice,
		urls: PublishedSpecLoopUrls,
		opts: {
			targetOptions?: InklingSpecEngineOptions;
			drafterOptions?: InklingDFlareDrafterOptions;
			mtpConfig?: InklingMtpConfig;
			loopOptions?: InklingSpecLoopOptions;
		} = {},
	): Promise<InklingSpecLoop> {
		const target = await InklingSpecEngine.fromUrl(
			device,
			{
				safetensorsUrl: urls.modelSafetensorsUrl,
				configUrl: urls.configUrl,
				quantConfigUrl: urls.quantConfigUrl,
			},
			opts.targetOptions,
		);
		let drafter: InklingDFlareDrafter | undefined;
		try {
			const bindings = target.getDrafterWeightBindings();
			const unembed = bindings.unembed ?? (await fetchSafetensorsTensor(
				urls.modelSafetensorsUrl,
				await fetchSafetensorsHeader(urls.modelSafetensorsUrl),
				"model.llm.unembed.weight",
			)).bytes;
			drafter = await InklingDFlareDrafter.fromUrl(
				device,
				urls.mtpSafetensorsUrl,
				bindings.embed,
				unembed,
				opts.mtpConfig ?? INKLING_MTP_PUBLISHED_CONFIG,
				{
					...opts.drafterOptions,
					drafterFormat: opts.drafterOptions?.drafterFormat === undefined
						? "q4"
						: opts.drafterOptions.drafterFormat,
				},
			);
			return new InklingSpecLoop(target, drafter, opts.loopOptions);
		} catch (err) {
			drafter?.destroy();
			target.destroy();
			throw err;
		}
	}

	/**
	 * Load both the Q3/Q4 target (`InklingSpecEngine.fromPack`) and 3-layer Q4 DFlare drafter
	 * (`InklingDFlareDrafter.fromPack` or `mtpSafetensorsUrl` fallback) directly from a pre-quantized
	 * `m5-spec-v1` `OpenPack`, zero-copy sharing both BF16 `embed` and Q4_G64 `unembed` with zero GPU re-quantization.
	 * With `drafterFactory` the drafter comes from the factory instead (e.g. the opt-in DFlash 2 head).
	 */
	static async fromPack(
		device: GPUDevice,
		pack: OpenPack,
		opts: PackSpecLoopOptions = {},
	): Promise<InklingSpecLoop> {
		const targetSignal = opts.targetOptions?.signal;
		const drafterSignal = opts.drafterOptions?.signal;
		const loadSignal = targetSignal && drafterSignal && targetSignal !== drafterSignal
			? AbortSignal.any([targetSignal, drafterSignal])
			: targetSignal ?? drafterSignal;
		loadSignal?.throwIfAborted();
		const target = await InklingSpecEngine.fromPack(device, pack, {
			...opts.targetOptions,
			...(loadSignal ? { signal: loadSignal } : {}),
		});
		let drafter: InklingSpecDrafter | undefined;
		try {
			loadSignal?.throwIfAborted();
			const bindings = target.getDrafterWeightBindings();
			if (opts.drafterFactory) {
				drafter = await opts.drafterFactory({ device, pack, target, bindings, ...(loadSignal ? { signal: loadSignal } : {}) });
				loadSignal?.throwIfAborted();
				return new InklingSpecLoop(target, drafter, opts.loopOptions);
			}
			const unembedSource = bindings.unembedQ4 ?? bindings.unembed;
			if (!unembedSource) {
				throw new Error("Target engine did not expose an embed/unembed binding for the DFlare drafter");
			}
			const mtpCfg = opts.mtpConfig ?? INKLING_MTP_PUBLISHED_CONFIG;
			const packedDrafterSource = opts.drafterPack ?? (hasPackedMtpDrafter(pack.manifest) ? pack : null);
			if (packedDrafterSource) {
				if (opts.drafterOptions?.drafterFormat !== undefined && opts.drafterOptions.drafterFormat !== "q4") {
					throw new RangeError(
						`InklingSpecLoop.fromPack with pre-quantized MTP pack requires drafterFormat "q4" (received "${opts.drafterOptions.drafterFormat}")`,
					);
				}
				drafter = await InklingDFlareDrafter.fromPack(
					device,
					packedDrafterSource,
					bindings.embed,
					unembedSource,
					mtpCfg,
					{ ...opts.drafterOptions, drafterFormat: "q4", ...(loadSignal ? { signal: loadSignal } : {}) },
				);
			} else if (opts.mtpSafetensorsUrl) {
				drafter = await InklingDFlareDrafter.fromUrl(
					device,
					opts.mtpSafetensorsUrl,
					bindings.embed,
					unembedSource,
					mtpCfg,
					{
						...opts.drafterOptions,
						drafterFormat: opts.drafterOptions?.drafterFormat === undefined ? "q4" : opts.drafterOptions.drafterFormat,
						...(loadSignal ? { signal: loadSignal } : {}),
					},
				);
			} else {
				throw new Error(
					`Pack "${pack.manifest.profile}" does not bundle MTP drafter tensors and no drafterPack or mtpSafetensorsUrl was supplied`,
				);
			}
			loadSignal?.throwIfAborted();
			return new InklingSpecLoop(target, drafter, opts.loopOptions);
		} catch (err) {
			drafter?.destroy();
			target.destroy();
			throw err;
		}
	}

	/**
	 * Load a paired compact or custom checkpoint directly from in-memory binary `.safetensors` buffers,
	 * automatically extracting shared `model.llm.embed.weight` and `model.llm.unembed.weight`.
	 */
	static fromSafetensorsBuffers(
		device: GPUDevice,
		targetBytes: Uint8Array,
		mtpBytes: Uint8Array,
		targetCfg: InklingRealConfig,
		hfQuantConfigJson: unknown,
		mtpCfg: InklingMtpConfig,
		opts: {
			targetOptions?: InklingSpecEngineOptions;
			drafterOptions?: InklingDFlareDrafterOptions;
			loopOptions?: InklingSpecLoopOptions;
		} = {},
	): InklingSpecLoop {
		const header = parseSafetensorsBuffer(targetBytes);
		const embedEntry = header.tensors.get("model.llm.embed.weight");
		const unembedEntry = header.tensors.get("model.llm.unembed.weight");
		if (!embedEntry || !unembedEntry) {
			throw new RangeError("Target safetensors missing model.llm.embed.weight or model.llm.unembed.weight");
		}
		const embedBytes = targetBytes.subarray(embedEntry.fileOffset, embedEntry.fileOffset + embedEntry.byteLength);
		const unembedBytes = targetBytes.subarray(unembedEntry.fileOffset, unembedEntry.fileOffset + unembedEntry.byteLength);

		const target = InklingSpecEngine.fromSafetensorsBuffer(
			device,
			targetBytes,
			targetCfg,
			hfQuantConfigJson,
			opts.targetOptions,
		);
		let drafter: InklingDFlareDrafter | undefined;
		try {
			drafter = InklingDFlareDrafter.fromSafetensorsBuffer(
				device,
				mtpBytes,
				embedBytes,
				unembedBytes,
				mtpCfg,
				opts.drafterOptions,
			);
			return new InklingSpecLoop(target, drafter, opts.loopOptions);
		} catch (err) {
			drafter?.destroy();
			target.destroy();
			throw err;
		}
	}

	/**
	 * Create a paired full-dimension (`H=2304, 48 visits, 128 experts top-8, 3-layer DFlare + RMH,
	 * V=201024`) synthetic timing rig on a single `GPUDevice` for Chrome end-to-end latency profiling.
	 * Note: shared dense/tiled expert banks yield optimistic memory-bandwidth timings vs 18.89 GB.
	 */
	static createFullDimTimingRig(
		device: GPUDevice,
		opts: {
			maxGlobalPositions?: number;
			targetOptions?: InklingSpecEngineOptions;
			drafterOptions?: InklingDFlareDrafterOptions;
			loopOptions?: InklingSpecLoopOptions;
		} = {},
	): InklingSpecLoop {
		const maxGlobalPositions = opts.maxGlobalPositions ?? 128;
		const target = InklingSpecEngine.createFullDimTimingRig(device, {
			maxGlobalPositions,
			...opts.targetOptions,
		});
		let drafter: InklingDFlareDrafter | undefined;
		try {
			drafter = InklingDFlareDrafter.createFullDimTimingRig(device, {
				maxGlobalPositions,
				...opts.drafterOptions,
			});
			return new InklingSpecLoop(target, drafter, opts.loopOptions);
		} catch (err) {
			drafter?.destroy();
			target.destroy();
			throw err;
		}
	}

	private assertIdle(): void {
		if (this.destroyed) throw new Error("InklingSpecLoop has been destroyed");
		if (this.busy) throw new Error("InklingSpecLoop does not allow concurrent operations");
	}

	private checkMode(mode: "dynamic" | "fixed"): void {
		if (mode !== "dynamic" && mode !== "fixed") throw new RangeError("Unknown verify mode");
	}

	private checkStepOptions(opts: SpecLoopStepOptions): void {
		this.checkMode(opts.mode ?? this.defaultMode);
		if (opts.maxVerifyK !== undefined && (!Number.isSafeInteger(opts.maxVerifyK) || opts.maxVerifyK < 1)) {
			throw new RangeError("maxVerifyK must be a positive safe integer");
		}
		if (opts.verifyK !== undefined && (!Number.isSafeInteger(opts.verifyK) || opts.verifyK < 1 || opts.verifyK > this.maxVerifyKCap)) {
			throw new RangeError(`verifyK must be in 1..${this.maxVerifyKCap}`);
		}
	}

	private checkedPrompt(promptTokens: readonly number[]): number[] {
		if (promptTokens.length === 0) throw new RangeError("promptTokens must be non-empty");
		const tokens = [...promptTokens];
		for (const tok of tokens) {
			if (!Number.isInteger(tok) || tok < 0 || tok >= this.target.config.vocabSize) {
				throw new RangeError("Prompt token outside target vocabulary");
			}
		}
		return tokens;
	}

	get targetPosition(): number {
		return this.target.currentPosition;
	}

	get drafterContextLength(): number {
		return this.drafter.contextLength;
	}

	/**
	 * Sample instead of decoding greedily until reset to `null` (see `InklingSpecEngine.setSampling`). The drafter adds
	 * the same noise when it can, so drafts keep matching. Emitted tokens are exactly sequential sampling either way.
	 */
	async setSampling(s: InklingSampling | null): Promise<void> {
		this.assertIdle();
		if (s && this.useDraftTree) throw new Error("Sampling needs linear speculative decoding (useDraftTree is on)");
		this.busy = true;
		this.sampling = false;
		try {
			await this.target.setSampling(s);
			await this.drafter.setSampling?.(s);
			this.sampling = s !== null;
		} catch (err) {
			// All or nothing: a failed sampled compile leaves both models greedy.
			if (s) {
				const rollbackErrors: unknown[] = [];
				try {
					await this.target.setSampling(null);
				} catch (rollbackErr) {
					rollbackErrors.push(rollbackErr);
				}
				try {
					await this.drafter.setSampling?.(null);
				} catch (rollbackErr) {
					rollbackErrors.push(rollbackErr);
				}
				if (rollbackErrors.length > 0) {
					throw new AggregateError(
						[err, ...rollbackErrors],
						"InklingSpecLoop.setSampling failed and greedy rollback also threw",
					);
				}
			}
			throw err;
		} finally {
			this.busy = false;
		}
	}

	/** Reset both target & drafter KV/conv caches and online acceptance state. */
	reset(): void {
		this.assertIdle();
		this.resetInternal();
	}

	private resetInternal(): void {
		this.target.reset();
		this.drafter.reset();
		this.tracker.reset();
		this.tokenHistory.length = 0;
		this.stepCounter = 0;
		this.dynamicK1Streak = 0;
		this.confidenceK1Left = 0;
		this.confidenceRate = 0;
	}

	/**
	 * Reset both caches and loop state after a mid-flight failure without letting a synchronous
	 * reset error interrupt cleanup or hide `primaryError`. Rethrows `primaryError` directly when
	 * cleanup succeeds, or an `AggregateError([primaryError, ...cleanupErrors])` otherwise.
	 */
	private resetAfterFailure(primaryError: unknown): never {
		const cleanupErrors: unknown[] = [];
		try {
			this.target.reset();
		} catch (err) {
			cleanupErrors.push(err);
		}
		try {
			this.drafter.reset();
		} catch (err) {
			cleanupErrors.push(err);
		}
		this.tracker.reset();
		this.tokenHistory.length = 0;
		this.stepCounter = 0;
		this.dynamicK1Streak = 0;
		this.confidenceK1Left = 0;
		this.confidenceRate = 0;
		if (cleanupErrors.length > 0) {
			throw new AggregateError(
				[primaryError, ...cleanupErrors],
				"InklingSpecLoop operation failed and cache reset also threw",
			);
		}
		throw primaryError;
	}

	private appendTokenHistory(tokens: readonly number[]): void {
		for (let i = 0; i < tokens.length; i++) this.tokenHistory.push(tokens[i]!);
		const excess = this.tokenHistory.length - this.maxTokenHistory;
		if (excess > 0) this.tokenHistory.splice(0, excess);
	}

	/** Up to `maxTokens` tokens that followed the longest earlier occurrence (newest on ties) of the current suffix; [] if fewer than 3. */
	private copyDraft(anchorToken: number, opts: SpecLoopStepOptions, remaining: number): number[] {
		const n = this.promptCopyMinMatch;
		if (n === 0 || this.useDraftTree) return [];
		const fixed = (opts.mode ?? this.defaultMode) === "fixed";
		const fixedK = fixed ? opts.verifyK ?? this.defaultVerifyK : this.maxVerifyKCap;
		const posCap = Math.min(this.target.maxGlobalPositions, this.drafter.maxGlobalPositions) - this.target.currentPosition;
		const widthOpts = !fixed && this.promptCopyMaxK > 0 ? { ...opts, maxVerifyK: this.promptCopyMaxK } : opts;
		const maxTokens = Math.min(this.verifyWidthCap(widthOpts, posCap), fixedK, remaining) - 1;
		if (maxTokens < 3) return [];
		const h = this.tokenHistory;
		if (h.length + 1 < n) return [];
		const minTail = fixed ? maxTokens : 3;
		const maxMatch = Math.min(h.length + 1, Math.max(n, 256));
		// Match anchor + reversed history while scanning each source backwards. A
		// prefix table prevents repetitive tokens from rescanning the same suffix.
		const pattern = new Float64Array(maxMatch);
		pattern[0] = anchorToken;
		for (let j = 1; j < maxMatch; j++) pattern[j] = h[h.length - j]!;
		const fallback = new Uint32Array(maxMatch);
		for (let j = 1, k = 0; j < maxMatch; j++) {
			const token = pattern[j];
			while (k > 0 && token !== pattern[k]) k = fallback[k - 1]!;
			if (token === pattern[k]) k++;
			fallback[j] = k;
		}
		const longest = (src: readonly number[]): { index: number; len: number } => {
			let bestIndex = -1;
			let bestLen = n - 1;
			for (let i = src.length - 1 - minTail, len = 0; i >= 0; i--) {
				const token = src[i];
				if (len === 0) {
					// Most positions are not the anchor: skip them without touching the table.
					if (token !== anchorToken) continue;
					len = 1;
				} else {
					while (len > 0 && token !== pattern[len]) len = fallback[len - 1]!;
					if (token === pattern[len]) len++;
				}
				// Equal-length matches are visited newest-first.
				if (len > bestLen) {
					bestLen = len;
					bestIndex = i + len - 1;
					if (len === maxMatch) break;
				}
			}
			return { index: bestIndex, len: bestLen };
		};
		const own = longest(h);
		const source = opts.copySource ?? [];
		if (own.index >= 0 && own.len === maxMatch) return h.slice(own.index + 1, own.index + 1 + maxTokens);
		const other = longest(source);
		// Inside one line both can match; the longer match shows which form (raw or escaped) is being written.
		if (other.index >= 0 && (own.index < 0 || other.len > own.len)) return source.slice(other.index + 1, other.index + 1 + maxTokens);
		return own.index >= 0 ? h.slice(own.index + 1, own.index + 1 + maxTokens) : [];
	}

	/** Whether `streamDecode` drafts by copying, so a caller can skip preparing a `copySource`. */
	get copiesText(): boolean {
		return this.promptCopyMinMatch > 0 && !this.useDraftTree;
	}

	/** KV position shared by the target and the drafter (they agree whenever the loop is idle). */
	get currentPosition(): number {
		return this.target.currentPosition;
	}

	/** Snapshot the target and drafter decode state at the current position (see `InklingSpecEngine.captureState`). */
	captureState(): InklingStateSnapshot {
		this.assertIdle();
		const position = this.target.currentPosition;
		if (position !== this.drafter.contextLength) {
			throw new Error(`Target/drafter position desync before snapshot: ${position} vs ${this.drafter.contextLength}`);
		}
		const target = this.target.captureState();
		try {
			const drafter = this.drafter.captureState();
			const snapshot = combineStateSnapshots(position, [target, drafter]);
			const state = { target, drafter, tokenHistory: [...this.tokenHistory], settled: false };
			this.stateSnapshots.set(snapshot, state);
			void snapshot.ready.then(() => { state.settled = true; }, () => {});
			return snapshot;
		} catch (err) {
			target.destroy();
			throw err;
		}
	}

	/** Resume target and drafter at a snapshot taken by `captureState`. */
	restoreState(snapshot: InklingStateSnapshot): void {
		this.assertIdle();
		const state = this.stateSnapshots.get(snapshot);
		if (!state) throw new Error("Spec loop snapshot was not captured by this loop");
		// One part can settle before the other; reject before either engine copies state back.
		if (!state.settled) throw new Error("Spec loop: await snapshot.ready before restoring it");
		const { target, drafter } = state;
		if (!snapshot.valid || !target.valid || !drafter.valid) throw new Error(`Spec loop snapshot at position ${snapshot.position} is no longer valid`);
		this.drafter.validateRestoreState?.(drafter);
		this.target.restoreState(target);
		try {
			this.drafter.restoreState(drafter);
		} catch (err) {
			this.resetAfterFailure(err);
		}
		this.tokenHistory.length = 0;
		this.appendTokenHistory(state.tokenHistory);
	}

	/** Monotonic target prefix-intactness cursor for incremental v3 persistence. */
	getPrefixMark(): InklingStatePrefixMark {
		return this.target.getPrefixMark();
	}

	/** True iff target global KV `[0..position)` remained untouched since `mark`. */
	isPrefixIntact(mark: InklingStatePrefixMark, position: number): boolean {
		return this.target.isPrefixIntact(mark, position);
	}

	/** Exact target-plus-drafter export size for a captured snapshot, without reading GPU buffers. */
	exportSnapshotBytes(snapshot: InklingStateSnapshot): number | undefined {
		const state = this.stateSnapshots.get(snapshot);
		if (!state) throw new Error("Spec loop snapshot was not captured by this loop");
		const drafterBytes = this.drafter.exportBytes?.(state.drafter);
		return drafterBytes === undefined ? undefined : this.target.exportBytes(state.target) + drafterBytes;
	}

	/** Copy a valid snapshot's target and drafter state to the CPU for persistence (see `InklingSpecEngine.exportState`). */
	async exportState(snapshot: InklingStateSnapshot, maxStateBytes = Number.POSITIVE_INFINITY): Promise<InklingExportedState> {
		const state = this.stateSnapshots.get(snapshot);
		if (!state) throw new Error("Spec loop snapshot was not captured by this loop");
		const { target, drafter } = state;
		if (maxStateBytes !== Number.POSITIVE_INFINITY) {
			const targetBytes = this.target.exportBytes(target);
			const drafterBytes = this.drafter.exportBytes?.(drafter) ?? 0;
			if (targetBytes + drafterBytes > maxStateBytes) {
				throw new RangeError("InklingSpecLoop: checkpoint exceeds the export byte budget");
			}
		}
		const children = [await this.target.exportState(target), await this.drafter.exportState(drafter)];
		return { engine: "InklingSpecLoop", layout: "target+drafter", position: snapshot.position, parts: [], children };
	}

	/** Copy only newly grown target global-KV ranges `[startPosition .. snapshot.position)` plus target snapshot & drafter state. */
	async exportStateDelta(
		snapshot: InklingStateSnapshot,
		startPosition: number,
		maxStateBytes = Number.POSITIVE_INFINITY,
	): Promise<InklingDeltaExportedState> {
		const state = this.stateSnapshots.get(snapshot);
		if (!state) throw new Error("Spec loop snapshot was not captured by this loop");
		const { target, drafter } = state;
		if (maxStateBytes !== Number.POSITIVE_INFINITY) {
			const targetBytes = this.target.exportBytes(target);
			const drafterBytes = this.drafter.exportBytes?.(drafter) ?? 0;
			if (targetBytes + drafterBytes > maxStateBytes) {
				throw new RangeError("InklingSpecLoop: checkpoint exceeds the export byte budget");
			}
		}
		const targetDelta = await this.target.exportStateDelta(target, startPosition);
		const drafterState = await this.drafter.exportState(drafter);
		return {
			engine: "InklingSpecLoop",
			layout: "target+drafter",
			startPosition,
			position: snapshot.position,
			fullPartLengths: [],
			globalPartStrides: [],
			parts: [],
			children: [targetDelta, drafterState],
		};
	}

	/** Load a state from `exportState` into target and drafter; on any failure both are reset so they stay in lockstep. */
	async importState(
		state: InklingExportedState,
		prefixTokens?: readonly number[],
		preserveSnapshotsThrough?: number,
	): Promise<void> {
		this.assertIdle();
		const [target, drafter] = state.children ?? [];
		if (state.engine !== "InklingSpecLoop" || !target || !drafter || target.position !== state.position || drafter.position !== state.position) {
			throw new Error("Exported state is not a spec loop state");
		}
		if (prefixTokens !== undefined && prefixTokens.length !== state.position) {
			throw new RangeError("Restored prefix length must match the spec loop state position");
		}
		const history = prefixTokens?.slice(-this.maxTokenHistory) ?? [];
		if (history.length > 0) this.checkedPrompt(history);
		// Reject an incompatible drafter part before the target is overwritten (a failure after that resets both).
		this.drafter.validateImportState?.(drafter);
		this.busy = true;
		try {
			await this.target.importState(target, prefixTokens, preserveSnapshotsThrough);
			await this.drafter.importState(drafter, preserveSnapshotsThrough);
			this.tokenHistory.length = 0;
			this.appendTokenHistory(history);
		} catch (err) {
			this.resetAfterFailure(err);
		} finally {
			this.busy = false;
		}
	}

	/** Stream a verified composed v3 state into target and drafter, validating drafter compatibility before touching target GPU KV. */
	async importComposedStateStream(
		header: InklingStateImportHeader,
		run: (ctx: InklingComposedStreamContext) => Promise<void>,
		prefixTokens?: readonly number[],
		preserveSnapshotsThrough?: number,
	): Promise<void> {
		this.assertIdle();
		const [targetHdr, drafterHdr] = header.children ?? [];
		if (
			header.engine !== "InklingSpecLoop" ||
			header.layout !== "target+drafter" ||
			!targetHdr ||
			!drafterHdr ||
			header.children!.length !== 2 ||
			targetHdr.position !== header.position ||
			drafterHdr.position !== header.position
		) {
			throw new Error("Exported state is not a spec loop state");
		}
		if (prefixTokens !== undefined && prefixTokens.length !== header.position) {
			throw new RangeError("Restored prefix length must match the spec loop state position");
		}
		const history = prefixTokens?.slice(-this.maxTokenHistory) ?? [];
		if (history.length > 0) this.checkedPrompt(history);
		let validatedDrafter: InklingExportedState | undefined;
		let targetTouched = false;
		let finishedChildren = false;
		this.busy = true;
		try {
			await run({
				validateChildren: (children) => {
					if (children.length !== 1 || children[0]!.position !== header.position) {
						throw new Error("Exported state is not a spec loop state");
					}
					this.drafter.validateImportState?.(children[0]!);
					validatedDrafter = children[0]!;
				},
				streamChild0: async (stream) => {
					if (!validatedDrafter) throw new Error("Spec loop drafter must be validated before streaming target");
					targetTouched = true;
					await this.target.importStateStream(targetHdr, stream, prefixTokens, preserveSnapshotsThrough);
				},
				finishChildren: async () => {
					if (!targetTouched || !validatedDrafter) throw new Error("Spec loop target stream must finish before importing drafter");
					await this.drafter.importState(validatedDrafter, preserveSnapshotsThrough);
					this.tokenHistory.length = 0;
					this.appendTokenHistory(history);
					finishedChildren = true;
				},
			});
			if (!finishedChildren) throw new Error("Spec loop composed streaming import did not finish");
		} catch (err) {
			if (targetTouched) this.resetAfterFailure(err);
			throw err;
		} finally {
			this.busy = false;
		}
	}

	/**
	 * Prefill `promptTokens` in batches of `<= chunkSize`, committing every prompt position's
	 * 4-tap stack into the 3-layer DFlare context KV cache so target & drafter start in lockstep.
	 */
	async prefill(
		promptTokens: number[],
		opts: { chunkSize?: number; signal?: AbortSignal; interior?: boolean } = {},
	): Promise<SpecLoopPrefillResult> {
		this.assertIdle();
		this.busy = true;
		try {
			return await this.prefillInternal(promptTokens, opts);
		} finally {
			this.busy = false;
		}
	}

	private async prefillInternal(
		promptTokens: number[],
		opts: { chunkSize?: number; signal?: AbortSignal; interior?: boolean } = {},
	): Promise<SpecLoopPrefillResult> {
		const tokens = this.checkedPrompt(promptTokens);
		const chunkSize = opts.chunkSize ?? this.maxVerifyKCap;
		if (!Number.isSafeInteger(chunkSize) || chunkSize < 1 || chunkSize > INKLING_MAX_SPEC_K) {
			throw new RangeError(`chunkSize (${chunkSize}) must be in 1..${INKLING_MAX_SPEC_K}`);
		}
		const maxPos = Math.min(this.target.maxGlobalPositions, this.drafter.maxGlobalPositions);
		if (this.target.currentPosition + tokens.length > maxPos) {
			throw new RangeError(
				`Prefill would exceed maxGlobalPositions (${this.target.currentPosition + tokens.length} > ${maxPos})`,
			);
		}
		if (this.target.currentPosition !== this.drafter.contextLength) {
			throw new Error(
				`Target/drafter position desync before prefill: ${this.target.currentPosition} vs ${this.drafter.contextLength}`,
			);
		}

		const wallStart = performance.now();
		let anchorToken = 0;
		let gpuSum = 0;
		let hasGpu = true;
		let commitWallMs = 0;
		const H = this.target.config.hiddenSize;
		const tapIds = this.target.config.targetLayerIds;

		const wide = this.widePrefillTokens;
		if (wide !== 0 && (!Number.isSafeInteger(wide) || wide < 16 || wide % 8 !== 0 || wide > InklingSpecEngine.MAX_WIDE_PREFILL_TOKENS)) {
			throw new RangeError(`widePrefillTokens (${wide}) must be 0 or a multiple of 8 in 16..${InklingSpecEngine.MAX_WIDE_PREFILL_TOKENS}`);
		}
		const useWide = wide !== 0 && this.target.supportsWidePrefill;
		for (let i = 0; i < tokens.length; ) {
			// Target and drafter agree at every chunk boundary, so a cancelled request can stop here (callers reset).
			opts.signal?.throwIfAborted();
			const remaining = tokens.length - i;
			const wideN = useWide ? Math.min(wide, remaining - (remaining % 8)) : 0;
			if (wideN >= 16) {
				const skipLogits = i + wideN < tokens.length || opts.interior === true;
				// The drafter commits at most min(8, maxCommitRows) rows per call.
				const dCfg = this.drafter.config;
				const maxCommitRows = dCfg?.localLayerIds?.length
					? Math.min(dCfg.blockSize, dCfg.slidingWindowSize)
					: (dCfg?.blockSize ?? 8);
				const commitStep = Math.max(1, Math.min(8, maxCommitRows));
				let res: Awaited<ReturnType<InklingSpecEngine["prefillWide"]>>;
				if (this.gpuChained && this.target.device === this.drafter.device) {
					// Chained: the commits are queued behind the chunk straight from its GPU taps, so nothing waits on a tap
					// readback and the next chunk starts as soon as this one ends.
					await this.drafter.ensureContextCapacity(this.drafter.contextLength + wideN);
					opts.signal?.throwIfAborted();
					const stage = this.prepareWideCommitStage(commitStep);
					let commitStarted = false;
					try {
						res = await this.target.prefillWide(tokens.slice(i, i + wideN), {
							...(skipLogits ? { skipLogits: true } : {}),
							onTapsSubmitted: (taps, rows) => {
								commitStarted = true;
								const c0 = performance.now();
								this.commitWideTapsFromGpu(taps, rows, commitStep, stage);
								commitWallMs += performance.now() - c0;
							},
						});
					} catch (error) {
						// The chunk was submitted before the callback. A partial commit or failed readback invalidates both caches.
						if (commitStarted || this.target.currentPosition !== this.drafter.contextLength) this.resetAfterFailure(error);
						throw error;
					}
				} else {
					res = await this.target.prefillWide(
						tokens.slice(i, i + wideN),
						skipLogits ? { readTaps: true, skipLogits: true } : { readTaps: true },
					);
					try {
						if (!res.taps) throw new Error("Target prefillWide did not return capture taps");
						const taps4 = packCommittedTaps(res.taps, tapIds, wideN, H);
						const stride = tapIds.length * H;
						const c0 = performance.now();
						// Queue all but the last commit without waiting.
						for (let r = 0; r < wideN; r += commitStep) {
							const take = Math.min(commitStep, wideN - r);
							await this.drafter.commitContextTaps(taps4.subarray(r * stride, (r + take) * stride), take, {
								noWait: r + take < wideN,
							});
						}
						commitWallMs += performance.now() - c0;
					} catch (error) {
						this.resetAfterFailure(error);
					}
				}
				if (res.gpuMs !== null) gpuSum += res.gpuMs;
				else hasGpu = false;
				this.appendTokenHistory(tokens.slice(i, i + wideN));
				if (!skipLogits) anchorToken = res.nextAnchor;
				i += wideN;
				continue;
			}
			const chunk = tokens.slice(i, i + Math.min(chunkSize, this.maxVerifyKCap));
			i += chunk.length;
			const res = await this.target.forwardVerifyBatch(chunk, { mode: "prefill", readTaps: true });
			if (res.gpuMs !== null) gpuSum += res.gpuMs;
			else hasGpu = false;
			try {
				if (!res.taps) throw new Error("Target forwardVerifyBatch did not return capture taps");
				const taps4 = packCommittedTaps(res.taps, tapIds, chunk.length, H);
				const c0 = performance.now();
				await this.drafter.commitContextTaps(taps4, chunk.length);
				commitWallMs += performance.now() - c0;
			} catch (error) {
				this.resetAfterFailure(error);
			}
			this.appendTokenHistory(chunk);
			anchorToken = res.nextAnchor;
		}

		if (this.target.currentPosition !== this.drafter.contextLength) {
			throw new Error(
				`Target/drafter position desync after prefill: ${this.target.currentPosition} vs ${this.drafter.contextLength}`,
			);
		}
		opts.signal?.throwIfAborted();
		return {
			anchorToken,
			position: this.target.currentPosition,
			drafterContextLength: this.drafter.contextLength,
			prefillWallMs: performance.now() - wallStart,
			targetGpuMs: hasGpu ? gpuSum : null,
			drafterCommitWallMs: commitWallMs,
		};
	}

	/** Allocate scratch before submitting the target chunk, preserving the previous stage on failure. */
	private prepareWideCommitStage(step: number) {
		const device = this.target.device;
		const tapIds = this.target.config.targetLayerIds;
		const rowBytes = this.target.config.hiddenSize * 4;
		const current = this.wideCommitStage;
		if (current && current.rows >= step && current.rowBytes === rowBytes) return current;
		const counts = device.createBuffer({ size: step * 4, usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
		const staged = new Map<number, GPUBuffer>();
		try {
			new Uint32Array(counts.getMappedRange()).set(Array.from({ length: step }, (_, k) => k + 1));
			counts.unmap();
			for (const id of tapIds) {
				staged.set(id, device.createBuffer({ size: step * rowBytes, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST }));
			}
		} catch (error) {
			counts.destroy();
			for (const buffer of staged.values()) buffer.destroy();
			throw error;
		}
		const stage = { rows: step, rowBytes, taps: staged, counts };
		this.wideCommitStage = stage;
		if (current) {
			for (const buffer of current.taps.values()) buffer.destroy();
			current.counts.destroy();
		}
		return stage;
	}

	/** Queue the staged slices in order, one submission per slice because commits share uniforms. */
	private commitWideTapsFromGpu(
		taps: ReadonlyMap<number, GPUBuffer>,
		rows: number,
		step: number,
		stage: NonNullable<InklingSpecLoop["wideCommitStage"]>,
	): void {
		const device = this.target.device;
		const tapIds = this.target.config.targetLayerIds;
		const { rowBytes } = stage;
		for (let r = 0; r < rows; r += step) {
			const take = Math.min(step, rows - r);
			const enc = device.createCommandEncoder();
			for (const id of tapIds) {
				const src = taps.get(id);
				if (!src) throw new Error(`Target prefillWide did not capture tap ${id}`);
				enc.copyBufferToBuffer(src, r * rowBytes, stage.taps.get(id)!, 0, take * rowBytes);
			}
			this.drafter.encodeCommitFromGpu(enc, {
				tapBufs: stage.taps,
				tapIds,
				numRows: take,
				committed: { buffer: stage.counts, offset: (take - 1) * 4 },
			});
			device.queue.submit([enc.finish()]);
			this.drafter.advanceContext(take);
		}
	}

	/**
	 * Execute ONE complete speculative step:
	 *   1. Select verify width `K` (`1..maxVerifyK`) via fixed policy or `InklingDynamicKController`.
	 *   2. If `K >= 2`, draft `K - 1` tokens with `InklingDFlareDrafter.draftBlock` (or test override).
	 *   3. Verify `[anchorToken, ...drafted]` in ONE batched 48-visit GPU submission (`readTaps: true`).
	 *   4. Commit ONLY the `committed = accepted + 1` accepted positions' 4-tap stacks into the drafter.
	 *   5. Update online acceptance probabilities & `InklingDynamicKController` latency EMAs.
	 */
	async step(anchorToken: number, opts: SpecLoopStepOptions = {}): Promise<SpecLoopStepRecord> {
		this.assertIdle();
		this.busy = true;
		try {
			return await this.stepInternal(anchorToken, opts);
		} finally {
			this.busy = false;
		}
	}

	/** See `InklingSpecLoopOptions.controllerClock`. */
	get controllerClock(): "gpu" | "hybrid" {
		return this.clock;
	}

	set controllerClock(clock: "gpu" | "hybrid") {
		if (clock !== "gpu" && clock !== "hybrid") throw new RangeError(`Unknown controller clock ${String(clock)}`);
		if (clock === this.clock) return;
		this.assertIdle();
		if (clock === "hybrid") {
			this.gpuClockDraftModel = this.controller.getDraftLatencyModel();
			this.controller.setDraftLatencyModel(0, 0);
		} else if (this.gpuClockDraftModel) {
			this.controller.setDraftLatencyModel(this.gpuClockDraftModel.draftBodyMs, this.gpuClockDraftModel.draftPerTokMs);
		}
		this.controller.resetVerifyLatencyModel();
		this.clock = clock;
	}

	/**
	 * Greedy speculative decode from `anchorToken` until a stop token, `onToken` returning false, `signal`, or
	 * `maxEmit` emitted tokens. Steps are the same as `step()`. With `pipelineK1`, consecutive K=1 steps overlap: the
	 * next K=1 verify is submitted before the current one is read back, its anchor copied from the current verify's
	 * argmax on the GPU and its taps committed to the drafter on the GPU, so no CPU round trip separates them. Tokens
	 * are identical. A stop cannot cancel a step already in flight, so the caches may then also hold the last emitted
	 * token: `fedTokens` lists exactly what was appended. Tokens of an accepted block after a stop are not emitted.
	 */
	async streamDecode(anchorToken: number, maxEmit: number, opts: SpecLoopStreamOptions = {}): Promise<SpecLoopStreamResult> {
		this.assertIdle();
		if (!Number.isSafeInteger(maxEmit) || maxEmit < 1) throw new RangeError(`maxEmit (${maxEmit}) must be a positive integer`);
		this.checkStepOptions(opts);
		this.busy = true;
		this.target.turnEndToken = opts.turnEndTokenId ?? 0;
		try {
			return await this.streamDecodeInternal(anchorToken, maxEmit, opts);
		} finally {
			this.target.turnEndToken = 0;
			this.busy = false;
		}
	}

	private async streamDecodeInternal(anchorToken: number, maxEmit: number, opts: SpecLoopStreamOptions): Promise<SpecLoopStreamResult> {
		const stops = new Set(opts.stopTokenIds ?? []);
		const stepOpts: SpecLoopStepOptions = { mode: opts.mode, verifyK: opts.verifyK, maxVerifyK: opts.maxVerifyK, copySource: opts.copySource, draftOverride: opts.draftOverride, timeDraftGpu: opts.timeDraftGpu };
		const res: SpecLoopStreamResult = {
			emittedTokens: [], fedTokens: [], stopReason: "length", nextAnchor: anchorToken,
			steps: 0, pipelinedSteps: 0, drafted: 0, accepted: 0, gpuMs: 0,
		};
		const addGpu = (ms: number | null) => {
			res.gpuMs = res.gpuMs === null || ms === null ? null : res.gpuMs + ms;
		};
		// Records emitted tokens in order; true when the stream stops after one of them.
		const accept = (tokens: readonly number[]): boolean => {
			if (opts.signal?.aborted) {
				res.stopReason = "aborted";
				return true;
			}
			for (const t of tokens) {
				res.emittedTokens.push(t);
				const keepGoing = opts.onToken?.(t) !== false;
				if (stops.has(t)) res.stopReason = "stop";
				else if (!keepGoing) res.stopReason = "callback";
				else if (opts.signal?.aborted) res.stopReason = "aborted";
				else if (res.emittedTokens.length >= maxEmit) res.stopReason = "length";
				else continue;
				return true;
			}
			return false;
		};
		if (opts.signal?.aborted) {
			res.stopReason = "aborted";
			return res;
		}
		let anchor = anchorToken;
		let presetK: number | undefined;
		let streakBeforePreset: number | undefined;
		let mayCopy = !opts.draftOverride;
		for (;;) {
			const remaining = maxEmit - res.emittedTokens.length;
			const widest = this.usesConfidence(stepOpts) ? this.confidenceMaxK : stepOpts.maxVerifyK ?? this.maxVerifyKCap;
			const capped: SpecLoopStepOptions = { ...stepOpts, maxVerifyK: Math.min(widest, remaining) };
			const copied = mayCopy ? this.copyDraft(anchor, capped, remaining) : [];
			const copying = copied.length > 0;
			mayCopy = !opts.draftOverride;
			// A copied burst takes precedence over an unused pipelined width choice.
			if (copying && streakBeforePreset !== undefined) this.dynamicK1Streak = streakBeforePreset;
			const k = copying ? copied.length + 1 : presetK ?? this.chooseVerifyK(capped, this.remainingPositions());
			presetK = undefined;
			streakBeforePreset = undefined;
			if (k === 1 && this.pipelineK1 && this.target.device === this.drafter.device) {
				const run = await this.runPipelinedK1(anchor, remaining, capped, accept, res, addGpu, opts.signal);
				res.nextAnchor = run.nextAnchor;
				if (run.stopped) return res;
				anchor = run.nextAnchor;
				presetK = run.nextK;
				streakBeforePreset = run.streakBeforeNextK;
				continue;
			}
			// Reserve outside the step so cancellation during growth cannot start a draft or verify.
			if (this.drafter.contextLength + k > this.drafter.globalPositionCapacity) {
				await this.drafter.ensureContextCapacity(this.drafter.contextLength + k);
			}
			if (opts.signal?.aborted) {
				res.stopReason = "aborted";
				return res;
			}
			// The linear verifier can also wait for a target KV copy before it encodes.
			if (!this.useDraftTree && this.target.currentPosition + k > this.target.globalPositionCapacity) {
				await this.target.ensureGlobalPositions(this.target.currentPosition + k);
				if (opts.signal?.aborted) {
					res.stopReason = "aborted";
					return res;
				}
			}
			const rec = await this.stepInternal(anchor, copying ? { ...capped, draftOverride: () => copied } : capped, k, !copying);
			// After a poor copy, let the drafter take one step before trying again.
			if (copying && rec.accepted < 2) mayCopy = false;
			res.steps++;
			res.drafted += rec.numDrafted;
			res.accepted += rec.accepted;
			addGpu(decodeStepGpuMs(rec.verifyGpuMs, rec.draftGpuMs));
			// The block's last emitted token (the bonus) is the next anchor, not yet fed.
			res.fedTokens.push(anchor, ...rec.emittedTokens.slice(0, -1));
			res.nextAnchor = rec.nextAnchor;
			if (accept(rec.emittedTokens)) return res;
			anchor = rec.nextAnchor;
		}
	}

	private remainingPositions(): number {
		const maxPos = Math.min(this.target.maxGlobalPositions, this.drafter.maxGlobalPositions);
		const posCap = maxPos - this.target.currentPosition;
		if (posCap < 1) throw new RangeError(`No remaining context capacity at position ${this.target.currentPosition}/${maxPos}`);
		return posCap;
	}

	/**
	 * K=1 steps from `anchor` with up to two verifies in flight. Before reading step i back, the next width is chosen;
	 * if it is 1 again, step i + 1 is submitted with `anchorFromPrevious` (its anchor is step i's argmax, still on the
	 * GPU). Any other width ends the run and is returned as `nextK` for the caller's next step.
	 */
	private async runPipelinedK1(
		anchor: number,
		remaining: number,
		stepOpts: SpecLoopStepOptions,
		accept: (tokens: readonly number[]) => boolean,
		res: SpecLoopStreamResult,
		addGpu: (ms: number | null) => void,
		signal: AbortSignal | undefined,
	): Promise<{ stopped: boolean; nextAnchor: number; nextK?: number; streakBeforeNextK?: number }> {
		if (this.target.currentPosition !== this.drafter.contextLength) {
			throw new Error(`Target/drafter position desync before step: ${this.target.currentPosition} vs ${this.drafter.contextLength}`);
		}
		const target = this.target;
		const skipTiming = this.skipUnusedGpuTiming && (stepOpts.mode ?? this.defaultMode) === "fixed";
		let historyPosition = target.currentPosition;
		const discardHistoryIfAdvanced = () => {
			// A queued step may commit before its readback or callback fails.
			if (target.currentPosition !== historyPosition || this.drafter.contextLength !== historyPosition) {
				this.tokenHistory.length = 0;
			}
		};
		const submit = (cpuAnchor: number | null) => {
			const before = target.currentPosition;
			const pending = target.forwardVerifyBatch([cpuAnchor ?? 0], {
				mode: "speculative",
				readGpuMs: !skipTiming,
				readTaps: false,
				gpuTapCommit: this.drafter,
				anchorFromPrevious: cpuAnchor === null,
			});
			return {
				gpuAnchor: cpuAnchor === null,
				submitted: target.currentPosition > before,
				result: pending.then((v) => ({ v }), (error: unknown) => ({ error })),
			};
		};
		const observe = (v: InklingVerifyBatchResult) => {
			res.steps++;
			addGpu(v.gpuMs);
			this.tracker.observe(0, 0);
			if (!skipTiming) {
				this.controller.observe({ K: 1, accepted: 0, verifyMs: Math.max(1e-3, v.gpuMs ?? v.wallMs), draftMs: 0 });
			}
			this.stepCounter++;
		};
		// Each submit encodes the drafter's GPU tap commit synchronously, so the drafter needs room for it beforehand.
		const drafterMax = this.drafter.maxGlobalPositions;
		await this.drafter.ensureContextCapacity(Math.min(drafterMax, this.drafter.contextLength + Math.min(2, remaining)));
		if (signal?.aborted) {
			res.stopReason = "aborted";
			return { stopped: true, nextAnchor: anchor };
		}
		let inflight = submit(anchor);
		let fedAnchor = anchor;
		let scheduled = 1;
		// Set when a copied draft is available: let the step in flight finish, then hand back to `streamDecode`.
		let draining = false;
		for (;;) {
			let following: ReturnType<typeof submit> | undefined;
			let nextK: number | undefined;
			const streakBeforeLookahead = this.dynamicK1Streak;
			if (!draining && inflight.submitted && scheduled < remaining && !signal?.aborted && target.currentPosition < target.globalPositionCapacity) {
				const posCap = Math.min(target.maxGlobalPositions, this.drafter.maxGlobalPositions) - target.currentPosition;
				if (posCap >= 1) {
					nextK = this.chooseVerifyK({ ...stepOpts, maxVerifyK: Math.min(stepOpts.maxVerifyK ?? this.maxVerifyKCap, remaining - scheduled) }, posCap);
					// Without room for the next commit, end the run; the next run grows the drafter first.
					if (nextK === 1 && this.drafter.contextLength + 1 <= this.drafter.globalPositionCapacity) {
						following = submit(null);
						scheduled++;
						nextK = undefined;
					}
				}
			}
			const r = await inflight.result;
			if ("error" in r) {
				await following?.result;
				this.resetAfterFailure(r.error);
			}
			observe(r.v);
			if (inflight.gpuAnchor) res.pipelinedSteps++;
			res.fedTokens.push(fedAnchor);
			this.appendTokenHistory([fedAnchor]);
			historyPosition++;
			const token = r.v.nextAnchor;
			let stop: boolean;
			try {
				stop = accept([token]);
			} catch (error) {
				await following?.result;
				discardHistoryIfAdvanced();
				throw error;
			}
			if (stop) {
				if (!following) {
					this.dynamicK1Streak = streakBeforeLookahead;
					return { stopped: true, nextAnchor: token };
				}
				const extra = await following.result;
				if ("error" in extra) {
					this.resetAfterFailure(extra.error);
				}
				observe(extra.v);
				res.pipelinedSteps++;
				res.fedTokens.push(token);
				this.appendTokenHistory([token]);
				return { stopped: true, nextAnchor: extra.v.nextAnchor };
			}
			draining ||= !stepOpts.draftOverride && this.copyDraft(token, stepOpts, remaining - scheduled).length > 0;
			if (!following) return { stopped: false, nextAnchor: token, ...(nextK !== undefined ? { nextK, streakBeforeNextK: streakBeforeLookahead } : {}) };
			inflight = following;
			fedAnchor = token;
		}
	}

	private verifyWidthCap(opts: SpecLoopStepOptions, posCap: number): number {
		return Math.min(
			opts.maxVerifyK ?? this.maxVerifyKCap,
			this.maxVerifyKCap,
			posCap,
			this.controller.maxK,
			this.tracker.maxDraft + 1,
		);
	}

	private usesConfidence(opts: SpecLoopStepOptions): boolean {
		// The confidence curve is fitted to greedy acceptance, and noisy fold values would skew its rest mass.
		return this.confidenceMaxK > 1 && opts.maxVerifyK !== 1 && (opts.mode ?? this.defaultMode) === "dynamic" && this.clock === "gpu"
			&& !this.useDraftTree && !opts.draftOverride && this.drafter.hasDraftConfidence === true && !this.sampling;
	}

	/** The width with the most expected tokens per ms; schedules one-token steps when those have been faster. */
	private confidentVerifyK(acceptProbs: readonly number[]): number {
		let bestK = 1;
		let bestRate = 0;
		let expected = 0;
		let reach = 1;
		for (let k = 1; k <= acceptProbs.length + 1; k++) {
			expected += reach;
			reach *= acceptProbs[k - 1] ?? 0;
			const rate = expected / (this.confidenceOverheadMs + this.controller.estimateVerifyMs(k));
			if (rate > bestRate) {
				bestRate = rate;
				bestK = k;
			}
		}
		this.confidenceRate = this.confidenceRate ? 0.85 * this.confidenceRate + 0.15 * bestRate : bestRate;
		if (this.confidenceRate * this.controller.estimateVerifyMs(1) < 1) this.confidenceK1Left = CONFIDENCE_K1_RUN;
		return bestK;
	}

	/**
	 * Verify width for the next step (fixed policy or `InklingDynamicKController`), capped by `opts.maxVerifyK` and the
	 * remaining context `posCap`. Dynamic mode also counts the K=1 streak (see DYNAMIC_K1_PROBE_EVERY).
	 */
	private chooseVerifyK(opts: SpecLoopStepOptions, posCap: number): number {
		const mode = opts.mode ?? this.defaultMode;
		// Both observers must be able to record the chosen width after the caches advance.
		const upperK = this.verifyWidthCap(opts, posCap);
		if (!Number.isSafeInteger(upperK) || upperK < 1) {
			throw new RangeError(`maxVerifyK (${upperK}) must be >= 1`);
		}
		if (mode === "fixed") {
			const reqK = opts.verifyK ?? this.defaultVerifyK;
			if (!Number.isSafeInteger(reqK) || reqK < 1 || reqK > this.maxVerifyKCap) {
				throw new RangeError(`verifyK (${reqK}) must be in 1..${this.maxVerifyKCap}`);
			}
			return Math.min(reqK, upperK);
		}
		if (upperK === 1) return 1;
		if (this.usesConfidence(opts)) {
			if (this.confidenceK1Left > 0) {
				this.confidenceK1Left--;
				return 1;
			}
			// The step drafts this wide, then keeps what `confidentVerifyK` picks.
			return upperK;
		}
		const probs = this.tracker.getProbs(upperK - 1);
		const decision = this.controller.chooseOptimalK({ probs, maxAllowedK: upperK });
		let chosenK = Math.min(decision.chosenK, upperK);
		// K=1 drafts nothing, so acceptance stats would freeze and K=1 would be absorbing. Probe one draft periodically.
		if (chosenK === 1 && ++this.dynamicK1Streak >= DYNAMIC_K1_PROBE_EVERY) {
			chosenK = 2;
			this.dynamicK1Streak = 0;
		} else if (chosenK > 1) {
			this.dynamicK1Streak = 0;
		}
		return chosenK;
	}

	/** `observe: false` keeps a step the drafter did not draft out of the width controller's statistics. */
	private async stepInternal(anchorToken: number, opts: SpecLoopStepOptions = {}, presetK?: number, observe = true): Promise<SpecLoopStepRecord> {
		this.checkStepOptions(opts);
		if (this.target.currentPosition !== this.drafter.contextLength) {
			throw new Error(
				`Target/drafter position desync before step: ${this.target.currentPosition} vs ${this.drafter.contextLength}`,
			);
		}
		const maxPos = Math.min(this.target.maxGlobalPositions, this.drafter.maxGlobalPositions);
		const posCap = maxPos - this.target.currentPosition;
		if (posCap < 1) {
			throw new RangeError(`No remaining context capacity at position ${this.target.currentPosition}/${maxPos}`);
		}

		let chosenK = presetK ?? this.chooseVerifyK(opts, posCap);
		// The GPU tap commit is encoded synchronously inside the verify, so the drafter needs room for it first.
		if (this.drafter.contextLength + chosenK > this.drafter.globalPositionCapacity) {
			await this.drafter.ensureContextCapacity(this.drafter.contextLength + chosenK);
		}

		const stepStart = performance.now();
		const basePos = this.target.currentPosition;
		const stepIndex = this.stepCounter;
		let confidentDraft: number[] | undefined;
		let confidentDraftGpuMs: number | null = null;
		if (chosenK > 1 && this.usesConfidence(opts)) {
			// Ordinary chat leaves this off. The speed test sets it on the request.
			const readGpuMs = opts.timeDraftGpu === true;
			const d = await this.drafter.draftWithConfidence!(
				anchorToken,
				Math.min(chosenK, this.confidenceMaxK) - 1,
				readGpuMs ? { readGpuMs: true } : undefined,
			);
			chosenK = this.confidentVerifyK(d.acceptProbs);
			confidentDraft = d.draftTokens.slice(0, chosenK - 1);
			confidentDraftGpuMs = readGpuMs ? (d.gpuMs ?? null) : null;
		}
		const numDraft = chosenK - 1;
		const cfg = this.drafter.config;
		const maxCommitRows = cfg.localLayerIds.length ? Math.min(cfg.blockSize, cfg.slidingWindowSize) : cfg.blockSize;
		// "hybrid": K=1 steps are scored at their GPU span (what they cost once pipelined), wider steps at wall time.
		const wallClock = this.clock === "hybrid" && chosenK > 1;
		const skipTiming = this.skipUnusedGpuTiming && (wallClock || (opts.mode ?? this.defaultMode) === "fixed");

		if (this.useDraftTree && chosenK >= 2 && !opts.draftOverride) {
			const hasEncodeDraftTree = typeof this.drafter.encodeDraftTree === "function";
			if (
				this.target.device !== this.drafter.device ||
				(!hasEncodeDraftTree && typeof this.drafter.draftTree !== "function") ||
				typeof this.drafter.encodeCommitTreeFromGpu !== "function"
			) {
				throw new Error("useDraftTree requires a tree-capable drafter (e.g. InklingDFlash2Drafter) on the same GPUDevice");
			}
			if (chosenK > maxCommitRows) {
				throw new RangeError(`Tree width (${chosenK}) exceeds drafter GPU commit capacity (${maxCommitRows})`);
			}
			let copyIds: Uint32Array | undefined;
			if (this.treePromptCopy && this.tokenHistory.length >= 2) {
				this.tokenHistory.push(anchorToken);
				try {
					const matched = matchPromptCopySuffix(this.tokenHistory, {
						maxCopyLen: chosenK - 1,
						vocab: this.target.config.unpaddedVocabSize,
					});
					if (matched.length > 0) copyIds = matched;
				} finally {
					this.tokenHistory.pop();
				}
			}
			const treeOpts: Omit<DFlash2DraftTreeOptions, "gpuOnly"> = {
				...this.treeOptions,
				...(copyIds ? { copyIds } : {}),
			};
			if (treeOpts.numDraft !== undefined) {
				treeOpts.numDraft = Math.min(treeOpts.numDraft, chosenK - 1);
			}
			let treeBuffers: DFlash2DraftTreeBuffers;
			let preCommandBuffers: readonly GPUCommandBuffer[] | undefined;
			let draftWallMsTree: number;
			if (hasEncodeDraftTree) {
				const d0 = performance.now();
				const draftEnc = this.drafter.device.createCommandEncoder({ label: "df2_draft_tree" });
				treeBuffers = this.drafter.encodeDraftTree!(draftEnc, anchorToken, chosenK, treeOpts);
				preCommandBuffers = [draftEnc.finish()];
				draftWallMsTree = performance.now() - d0;
			} else {
				const dRes = await this.drafter.draftTree!(anchorToken, chosenK, { ...treeOpts, gpuOnly: true });
				treeBuffers = dRes.buffers;
				draftWallMsTree = dRes.wallMs;
			}
			let vRes: InklingVerifyTreeResult;
			try {
				vRes = await this.target.forwardVerifyTree(
					{ width: chosenK, ...treeBuffers },
					{
						readTaps: false,
						readGpuMs: !skipTiming,
						gpuTreeTapCommit: this.drafter as GpuTreeTapCommit,
						...(preCommandBuffers ? { preCommandBuffers } : {}),
					},
				);
			} catch (err) {
				// A rejected readback after GPU tree tap commit may leave both GPU caches ahead of host cursors
				// and leave the drafter's pending GPU commit unadvanced.
				this.resetAfterFailure(err);
			}
			if (!vRes.completed) {
				if (vRes.committed !== 0 || this.target.currentPosition !== basePos || this.drafter.contextLength !== basePos) {
					throw new Error(`Rejected GPU draft tree changed state at position ${basePos}`);
				}
				// The draft builder can produce fewer rows than requested. The verifier rejects that
				// tree without writes, so continue from the same anchor using the serial path.
				const fallback = await this.stepInternal(anchorToken, opts, 1);
				return {
					...fallback,
					draftWallMs: draftWallMsTree,
					draftGpuMs: null,
					verifyWallMs: vRes.wallMs + fallback.verifyWallMs,
					verifyGpuMs: vRes.gpuMs === null || fallback.verifyGpuMs === null ? null : vRes.gpuMs + fallback.verifyGpuMs,
					stepWallMs: performance.now() - stepStart,
				};
			}
			if (this.target.currentPosition !== this.drafter.contextLength) {
				throw new Error(
					`Target/drafter position desync after tree step ${stepIndex}: ${this.target.currentPosition} vs ${this.drafter.contextLength}`,
				);
			}
			const numDraftedTree = chosenK - 1;
			const draftedTokensTree = vRes.emittedTokens.slice(0, vRes.accepted);
			this.appendTokenHistory([anchorToken, ...vRes.emittedTokens.slice(0, -1)]);
			this.tracker.observe(numDraftedTree, vRes.accepted);
			const verifyMsObs = Math.max(1e-3, wallClock ? performance.now() - stepStart : vRes.gpuMs ?? vRes.wallMs);
			const draftMsObs = !wallClock ? Math.max(0, draftWallMsTree) : 0;
			if (wallClock || !skipTiming) {
				this.controller.observe({
					K: chosenK,
					accepted: vRes.accepted,
					verifyMs: verifyMsObs,
					draftMs: draftMsObs,
				});
			}
			this.stepCounter++;
			return {
				stepIndex,
				basePos,
				chosenK,
				anchorToken,
				draftedTokens: draftedTokensTree,
				numDrafted: numDraftedTree,
				accepted: vRes.accepted,
				committed: vRes.committed,
				emittedTokens: vRes.emittedTokens,
				nextAnchor: vRes.nextAnchor,
				targetPosition: this.target.currentPosition,
				drafterContextLength: this.drafter.contextLength,
				draftWallMs: draftWallMsTree,
				draftGpuMs: null,
				verifyWallMs: vRes.wallMs,
				verifyGpuMs: vRes.gpuMs,
				commitWallMs: 0,
				stepWallMs: performance.now() - stepStart,
			};
		}

		let draftedTokens: number[] = [];
		let draftWallMs = 0;
		let draftGpuMs: number | null = 0;
		let gpuDraftIds: { buffer: GPUBuffer; offset: number; size: number } | undefined;
		let preCommandBuffers: readonly GPUCommandBuffer[] | undefined;
		let numDrafted = 0;

		if (confidentDraft) {
			draftedTokens = confidentDraft;
			draftWallMs = performance.now() - stepStart;
			draftGpuMs = confidentDraftGpuMs;
		} else if (numDraft > 0) {
			if (opts.draftOverride) {
				const d0 = performance.now();
				const overridden = await opts.draftOverride({
					anchorToken,
					numDraft,
					stepIndex,
					basePos,
				});
				draftWallMs = performance.now() - d0;
				// A caller-supplied draft does not run a GPU draft, so its GPU time is zero rather than missing.
				draftGpuMs = 0;
				draftedTokens = overridden.slice(0, numDraft);
				chosenK = 1 + draftedTokens.length;
			} else if (this.gpuChained && this.target.device === this.drafter.device) {
				if (typeof this.drafter.encodeDraftBlock === "function") {
					const d0 = performance.now();
					const draftEnc = this.drafter.device.createCommandEncoder({ label: "df2_draft" });
					gpuDraftIds = this.drafter.encodeDraftBlock(draftEnc, anchorToken, numDraft);
					preCommandBuffers = [draftEnc.finish()];
					draftWallMs = performance.now() - d0;
					draftGpuMs = null;
				} else {
					const dRes = await this.drafter.draftBlock(anchorToken, numDraft, { gpuOnly: true });
					gpuDraftIds = dRes.draftTokenIds;
					draftWallMs = dRes.wallMs;
					draftGpuMs = null;
				}
			} else {
				const dRes = await this.drafter.draftBlock(anchorToken, numDraft);
				draftedTokens = dRes.draftTokens;
				draftWallMs = dRes.wallMs;
				draftGpuMs = dRes.gpuMs;
			}
		}
		numDrafted = gpuDraftIds ? numDraft : draftedTokens.length;

		const gpuTapCommit = this.gpuTapCommit && chosenK <= maxCommitRows && this.target.device === this.drafter.device
			? this.drafter
			: undefined;
		const verifyTokens = gpuDraftIds
			? [anchorToken, ...new Array<number>(numDraft).fill(0)]
			: [anchorToken, ...draftedTokens];
		const combineGpuTapCommit = preCommandBuffers !== undefined && gpuTapCommit instanceof InklingDFlareDrafter;
		let vRes: InklingVerifyBatchResult;
		try {
			vRes = await this.target.forwardVerifyBatch(verifyTokens, {
				mode: "speculative",
				readTaps: !gpuTapCommit,
				readGpuMs: !skipTiming,
				gpuTapCommit,
				tokenIdsSource: gpuDraftIds,
				...(preCommandBuffers ? { preCommandBuffers } : {}),
				combineGpuTapCommit,
			});
		} catch (error) {
			// A rejected readback after GPU tap commit (combined or split) may leave both GPU caches ahead of
			// their host cursors and leave the drafter's pending GPU commit unadvanced.
			if (gpuTapCommit) this.resetAfterFailure(error);
			throw error;
		}
		// With GPU-held drafts only the accepted prefix is known on the CPU (it equals the emitted tokens).
		if (gpuDraftIds) draftedTokens = vRes.emittedTokens.slice(0, vRes.accepted);

		let commitWallMs = 0;
		if (!gpuTapCommit) {
			try {
				if (!vRes.taps) throw new Error("Target verify step did not return capture taps");
				const taps4 = packCommittedTaps(
					vRes.taps,
					this.target.config.targetLayerIds,
					vRes.committed,
					this.target.config.hiddenSize,
				);
				const c0 = performance.now();
				// Chained steps only queue the commit; the next draft is ordered after it on the same queue.
				await this.drafter.commitContextTaps(taps4, vRes.committed, { noWait: this.gpuChained });
				commitWallMs = performance.now() - c0;
			} catch (error) {
				this.resetAfterFailure(error);
			}
		}

		if (this.target.currentPosition !== this.drafter.contextLength) {
			throw new Error(
				`Target/drafter position desync after step ${stepIndex}: ${this.target.currentPosition} vs ${this.drafter.contextLength}`,
			);
		}
		this.appendTokenHistory([anchorToken, ...vRes.emittedTokens.slice(0, -1)]);

		if (observe) {
			this.tracker.observe(numDrafted, vRes.accepted);
		}
		const verifyMsObs = Math.max(1e-3, wallClock ? performance.now() - stepStart : vRes.gpuMs ?? vRes.wallMs);
		const draftMsObs = numDrafted > 0 && !wallClock ? Math.max(0, draftGpuMs ?? draftWallMs) : 0;
		if (confidentDraft) {
			const overheadMs = Math.max(0, performance.now() - stepStart - verifyMsObs);
			this.confidenceOverheadMs += 0.1 * (Math.min(overheadMs, 2 * this.confidenceOverheadMs) - this.confidenceOverheadMs);
		}
		// An untimed fixed step has no GPU span; don't teach the controller its wall time instead.
		if (observe && (wallClock || !skipTiming)) {
			this.controller.observe({
				K: chosenK,
				accepted: vRes.accepted,
				verifyMs: verifyMsObs,
				draftMs: draftMsObs,
			});
		}

		this.stepCounter++;
		return {
			stepIndex,
			basePos,
			chosenK,
			anchorToken,
			draftedTokens,
			numDrafted,
			accepted: vRes.accepted,
			committed: vRes.committed,
			emittedTokens: vRes.emittedTokens,
			nextAnchor: vRes.nextAnchor,
			targetPosition: this.target.currentPosition,
			drafterContextLength: this.drafter.contextLength,
			draftWallMs,
			draftGpuMs,
			verifyWallMs: vRes.wallMs,
			verifyGpuMs: vRes.gpuMs,
			commitWallMs,
			stepWallMs: performance.now() - stepStart,
		};
	}

	/**
	 * Complete end-to-end speculative generation loop:
	 *   reset -> chunked prefill (+ drafter tap commit) -> iterative speculative decode until `maxNewTokens` or EOS.
	 */
	async generate(
		promptTokens: number[],
		maxNewTokens: number,
		opts: SpecLoopGenerateOptions = {},
	): Promise<SpecLoopGenerateResult> {
		if (!Number.isSafeInteger(maxNewTokens) || maxNewTokens < 1) {
			throw new RangeError(`maxNewTokens (${maxNewTokens}) must be a positive integer`);
		}
		this.assertIdle();
		this.checkStepOptions(opts);
		const tokens = this.checkedPrompt(promptTokens);
		if (tokens.length > Math.min(this.target.maxGlobalPositions, this.drafter.maxGlobalPositions)) throw new RangeError("Prompt exceeds context capacity");
		const chunkSize = opts.prefillChunkSize ?? this.maxVerifyKCap;
		if (!Number.isSafeInteger(chunkSize) || chunkSize < 1 || chunkSize > INKLING_MAX_SPEC_K) throw new RangeError("Invalid prefillChunkSize");
		const mode = opts.mode ?? this.defaultMode;
		const stopOnEos = opts.stopOnEos ?? false;
		const recordTrace = opts.recordStepTrace ?? false;
		const maxVerifyK = Math.min(opts.maxVerifyK ?? this.maxVerifyKCap, this.maxVerifyKCap);

		this.busy = true;
		try {
			this.resetInternal();
			const pf = await this.prefillInternal(tokens, { chunkSize });

			const generated: number[] = [pf.anchorToken];
			const kHistogram = new Array<number>(this.maxVerifyKCap + 1).fill(0);
			const stepTrace: SpecLoopStepRecord[] = [];

			let steps = 0;
			let totalDrafted = 0;
			let totalAccepted = 0;
			let totalCommittedDecode = 0;
			let decodeDraftWallMs = 0;
			let decodeDraftGpuSum = 0;
			let hasDraftGpu = true;
			let decodeVerifyWallMs = 0;
			let decodeVerifyGpuSum = 0;
			let hasVerifyGpu = true;
			let decodeCommitWallMs = 0;

			if (stopOnEos && pf.anchorToken === this.target.config.eosTokenId) {
				return {
					mode,
					promptTokens: [...tokens],
					generatedTokens: generated,
					steps: 0,
					totalDrafted: 0,
					totalAccepted: 0,
					totalCommittedDecode: 0,
					meanCommittedPerStep: 0,
					acceptanceRate: 0,
					prefillWallMs: pf.prefillWallMs,
					prefillTargetGpuMs: pf.targetGpuMs,
					prefillDrafterCommitMs: pf.drafterCommitWallMs,
					decodeWallMs: 0,
					decodeDraftWallMs: 0,
					decodeDraftGpuMs: 0,
					decodeVerifyWallMs: 0,
					decodeVerifyGpuMs: 0,
					decodeCommitWallMs: 0,
					decodeTokPerSec: 0,
					finalTargetPosition: this.target.currentPosition,
					finalDrafterContextLength: this.drafter.contextLength,
					kHistogram,
					controllerStats: this.controller.getStats(),
					...(recordTrace ? { stepTrace } : {}),
				};
			}

			const decodeStart = performance.now();
			let anchor = pf.anchorToken;
			let hitEos = false;

			while (generated.length < maxNewTokens && !hitEos) {
				const remaining = maxNewTokens - generated.length;
				const stepUpperK = Math.min(maxVerifyK, remaining);
				const rec = await this.stepInternal(anchor, {
					mode,
					verifyK: opts.verifyK,
					maxVerifyK: stepUpperK,
					draftOverride: opts.draftOverride,
				});

				steps++;
				kHistogram[rec.chosenK] = (kHistogram[rec.chosenK] ?? 0) + 1;
				totalDrafted += rec.numDrafted;
				totalAccepted += rec.accepted;
				decodeDraftWallMs += rec.draftWallMs;
				if (rec.draftGpuMs !== null) decodeDraftGpuSum += rec.draftGpuMs;
				else if (rec.numDrafted > 0) hasDraftGpu = false;
				decodeVerifyWallMs += rec.verifyWallMs;
				if (rec.verifyGpuMs !== null) decodeVerifyGpuSum += rec.verifyGpuMs;
				else hasVerifyGpu = false;
				decodeCommitWallMs += rec.commitWallMs;
				if (recordTrace) stepTrace.push(rec);

				for (const tok of rec.emittedTokens) {
					if (generated.length >= maxNewTokens) break;
					generated.push(tok);
					totalCommittedDecode++;
					opts.onToken?.(tok, rec);
					if (stopOnEos && tok === this.target.config.eosTokenId) {
						hitEos = true;
						break;
					}
				}
				anchor = rec.nextAnchor;
			}

			const decodeWallMs = performance.now() - decodeStart;
			return {
				mode,
				promptTokens: [...tokens],
				generatedTokens: generated,
				steps,
				totalDrafted,
				totalAccepted,
				totalCommittedDecode,
				meanCommittedPerStep: steps > 0 ? totalCommittedDecode / steps : 0,
				acceptanceRate: totalDrafted > 0 ? totalAccepted / totalDrafted : 0,
				prefillWallMs: pf.prefillWallMs,
				prefillTargetGpuMs: pf.targetGpuMs,
				prefillDrafterCommitMs: pf.drafterCommitWallMs,
				decodeWallMs,
				decodeDraftWallMs,
				decodeDraftGpuMs: hasDraftGpu ? decodeDraftGpuSum : null,
				decodeVerifyWallMs,
				decodeVerifyGpuMs: hasVerifyGpu ? decodeVerifyGpuSum : null,
				decodeCommitWallMs,
				decodeTokPerSec: decodeWallMs > 0 ? (totalCommittedDecode * 1000) / decodeWallMs : 0,
				finalTargetPosition: this.target.currentPosition,
				finalDrafterContextLength: this.drafter.contextLength,
				kHistogram,
				controllerStats: this.controller.getStats(),
				...(recordTrace ? { stepTrace } : {}),
			};
		} finally {
			this.busy = false;
		}
	}

	/** Destroy both owned target & drafter engines (idempotent). */
	destroy(): void {
		if (this.destroyed) return;
		if (this.busy) throw new Error("Cannot destroy InklingSpecLoop during an operation");
		this.destroyed = true;
		if (this.wideCommitStage) {
			for (const b of this.wideCommitStage.taps.values()) b.destroy();
			this.wideCommitStage.counts.destroy();
			this.wideCommitStage = null;
		}
		this.drafter.destroy();
		this.target.destroy();
	}
}

/**
 * Exact end-to-end CPU oracle composing `InklingRealCpuReference` + `InklingDFlareCpuReference`
 * for bit-exact verification of GPU `InklingSpecLoop` emitted tokens AND drafted tokens.
 */
export class InklingSpecLoopCpuReference {
	readonly target: InklingRealCpuReference;
	readonly drafter: InklingDFlareCpuReference;

	constructor(
		targetBytes: Uint8Array,
		mtpBytes: Uint8Array,
		targetCfg: InklingRealConfig,
		hfQuantConfigJson: unknown,
		mtpCfg: InklingMtpConfig,
		opts: { maxGlobalPositions?: number } = {},
	) {
		const header = parseSafetensorsBuffer(targetBytes);
		const embedEntry = header.tensors.get("model.llm.embed.weight");
		const unembedEntry = header.tensors.get("model.llm.unembed.weight");
		if (!embedEntry || !unembedEntry) {
			throw new RangeError("Target safetensors missing model.llm.embed.weight or model.llm.unembed.weight");
		}
		const embedBytes = targetBytes.subarray(embedEntry.fileOffset, embedEntry.fileOffset + embedEntry.byteLength);
		const unembedBytes = targetBytes.subarray(unembedEntry.fileOffset, unembedEntry.fileOffset + unembedEntry.byteLength);
		const maxGlobalPositions = opts.maxGlobalPositions ?? 64;
		this.target = new InklingRealCpuReference(targetBytes, targetCfg, hfQuantConfigJson, {
			kvPrecision: "f16",
			maxGlobalPositions,
		});
		this.drafter = new InklingDFlareCpuReference(mtpBytes, embedBytes, unembedBytes, mtpCfg, maxGlobalPositions);
	}

	generateFixedK(
		promptTokens: number[],
		maxNewTokens: number,
		verifyK: number,
	): {
		generatedTokens: number[];
		stepDrafts: number[][];
		stepAccepted: number[];
	} {
		if (promptTokens.length === 0) throw new RangeError("promptTokens must be non-empty");
		if (!Number.isSafeInteger(maxNewTokens) || maxNewTokens < 1) throw new RangeError("maxNewTokens must be >= 1");
		if (!Number.isSafeInteger(verifyK) || verifyK < 1 || verifyK > this.drafter.config.blockSize) {
			throw new RangeError(`verifyK (${verifyK}) out of bounds`);
		}
		this.target.reset();
		this.drafter.reset();

		const H = this.target.config.hiddenSize;
		const tapIds = this.target.config.targetLayerIds;
		const numTaps = tapIds.length;

		let anchor = 0;
		for (const tok of promptTokens) {
			const out = this.target.forwardToken(tok, tapIds);
			const taps4 = new Float32Array(numTaps * H);
			for (let ti = 0; ti < numTaps; ti++) {
				taps4.set(out.taps.get(tapIds[ti]!)!, ti * H);
			}
			this.drafter.commitContextTaps(taps4, 1);
			anchor = out.nextToken;
		}

		const generated: number[] = [anchor];
		const stepDrafts: number[][] = [];
		const stepAccepted: number[] = [];

		while (generated.length < maxNewTokens) {
			const remaining = maxNewTokens - generated.length;
			const K = Math.min(verifyK, remaining);
			const numDraft = K - 1;
			const drafted = numDraft > 0 ? this.drafter.draftBlock(anchor, numDraft).draftTokens : [];
			stepDrafts.push(drafted);

			// Exact sequential target verification + rollback-free tap collection
			const committedTaps: Float32Array[] = [];
			let cur = anchor;
			let accepted = 0;
			let bonus = 0;
			for (let i = 0; i <= drafted.length; i++) {
				const out = this.target.forwardToken(cur, tapIds);
				const one = new Float32Array(numTaps * H);
				for (let ti = 0; ti < numTaps; ti++) {
					one.set(out.taps.get(tapIds[ti]!)!, ti * H);
				}
				committedTaps.push(one);
				if (i < drafted.length && out.nextToken === drafted[i]!) {
					accepted++;
					cur = drafted[i]!;
				} else {
					bonus = out.nextToken;
					break;
				}
			}
			stepAccepted.push(accepted);

			const committed = accepted + 1;
			const packed = new Float32Array(committed * numTaps * H);
			for (let p = 0; p < committed; p++) packed.set(committedTaps[p]!, p * numTaps * H);
			this.drafter.commitContextTaps(packed, committed);

			for (let i = 0; i < accepted && generated.length < maxNewTokens; i++) {
				generated.push(drafted[i]!);
			}
			if (generated.length < maxNewTokens) {
				generated.push(bonus);
			}
			anchor = bonus;
		}

		return { generatedTokens: generated, stepDrafts, stepAccepted };
	}
}

export interface InklingSpecLoopLike {
	reset(): void;
	prefill(promptTokens: number[], opts?: { chunkSize?: number; signal?: AbortSignal; interior?: boolean }): Promise<SpecLoopPrefillResult>;
	step(anchorToken: number, opts?: SpecLoopStepOptions): Promise<SpecLoopStepRecord>;
	/** Present on `InklingSpecLoop`; needed for `streamDecode` in the backend. */
	streamDecode?(anchorToken: number, maxEmit: number, opts?: SpecLoopStreamOptions): Promise<SpecLoopStreamResult>;
	readonly copiesText?: boolean;
	/** Present on `InklingSpecLoop`; needed for request `temperature`. */
	setSampling?(s: InklingSampling | null): Promise<void>;
	/** Present on `InklingSpecLoop`; needed for `checkpoints`. */
	readonly currentPosition?: number;
	captureState?(): InklingStateSnapshot;
	restoreState?(snapshot: InklingStateSnapshot): void;
	exportState?(snapshot: InklingStateSnapshot): Promise<InklingExportedState>;
	importState?(state: InklingExportedState, prefixTokens?: readonly number[], preserveSnapshotsThrough?: number): void | Promise<void>;
	getPrefixMark?(): InklingStatePrefixMark | undefined;
	isPrefixIntact?(mark: InklingStatePrefixMark, position: number): boolean;
	exportStateDelta?(
		snapshot: InklingStateSnapshot,
		startPosition: number,
		maxStateBytes?: number,
	): Promise<InklingDeltaExportedState>;
	importComposedStateStream?(
		header: InklingStateImportHeader,
		run: (ctx: InklingComposedStreamContext) => Promise<void>,
		prefixTokens?: readonly number[],
		preserveSnapshotsThrough?: number,
	): Promise<void>;
}

export interface SpecLoopBackendOptions {
	/** Prompt prefill batch width `1..8` (default `INKLING_MAX_SPEC_K = 8`). */
	prefillChunkSize?: number;
	/** Speculative width policy passed to `loop.step()` (defaults to the loop's own default). */
	mode?: "fixed" | "dynamic";
	/** Fixed verify width `1..8` when `mode === "fixed"`. */
	verifyK?: number;
	/** Upper verify width cap `1..8` per step (always clamped by `maxEmit`). */
	maxVerifyK?: number;
	/**
	 * Keep KV checkpoints (target + drafter) so a prompt that diverges from the cached one resumes from the latest
	 * checkpoint inside the shared prefix (`rewindTo`) instead of a full reset. Needs a loop with `captureState`.
	 */
	checkpoints?: InklingKvCheckpointOptions;
	/** With `checkpoints`: persist shared-prefix checkpoints here and load them on a cold start (`restorePrefix`). */
	prefixStore?: InklingKvPrefixStore;
	/**
	 * Decode each turn with `loop.streamDecode` (exposed as `streamFromAnchor`) instead of one `step` per call, so a
	 * loop with `pipelineK1` can overlap consecutive K=1 steps. Needs a loop with `streamDecode`. Default false.
	 */
	streamDecode?: boolean;
}

function validateSpecChunkSize(chunkSize: number, label: string): number {
	if (!Number.isSafeInteger(chunkSize) || chunkSize < 1 || chunkSize > INKLING_MAX_SPEC_K) {
		throw new RangeError(`${label} (${chunkSize}) must be an integer in 1..${INKLING_MAX_SPEC_K}`);
	}
	return chunkSize;
}

/**
 * Wrap `InklingSpecLoop` as an `InklingDecodeBackend` for `InklingChatSession` /
 * `createInklingOpenAIHandler`. Prefills prompt deltas in batched `K <= 8` chunks while keeping
 * target & drafter KV caches in lockstep across multi-turn prefix reuse, and clamps each
 * speculative step's verify width `K` to `maxEmit` so burst commits stay exact.
 */
export function createSpecLoopBackend(
	loop: InklingSpecLoopLike,
	opts: SpecLoopBackendOptions = {},
): InklingDecodeBackend {
	const prefillChunkSize = validateSpecChunkSize(opts.prefillChunkSize ?? INKLING_MAX_SPEC_K, "prefillChunkSize");
	const maxVerifyKCap = validateSpecChunkSize(opts.maxVerifyK ?? INKLING_MAX_SPEC_K, "maxVerifyK");
	if (opts.verifyK !== undefined) {
		validateSpecChunkSize(opts.verifyK, "verifyK");
	}
	const checkpointable = typeof loop.captureState === "function" && typeof loop.restoreState === "function";
	if (opts.checkpoints && !checkpointable) throw new Error("checkpoints need a loop with captureState/restoreState");
	const checkpoints = opts.checkpoints ? new InklingKvCheckpoints(loop as InklingCheckpointable, opts.checkpoints) : null;
	const persistable = checkpointable && typeof loop.exportState === "function" && typeof loop.importState === "function";
	if (opts.prefixStore && !persistable) throw new Error("prefixStore needs a loop with exportState/importState");
	const persistence =
		checkpoints && opts.prefixStore ? new InklingKvPersistence(loop as InklingPersistable, checkpoints, opts.prefixStore, true) : null;
	if (opts.streamDecode && typeof loop.streamDecode !== "function") throw new Error("streamDecode needs a loop with streamDecode");
	const streamDecode = opts.streamDecode ? loop.streamDecode!.bind(loop) : null;
	return {
		mode: "speculative",
		...(typeof loop.currentPosition === "number" ? { currentPosition: () => loop.currentPosition! } : {}),
		...(typeof loop.setSampling === "function" ? { setSampling: loop.setSampling.bind(loop) } : {}),
		get copiesText() {
			return streamDecode !== null && loop.copiesText === true;
		},
		...(streamDecode
			? {
					async streamFromAnchor(anchorToken: number, maxEmit: number, o: InklingStreamDecodeOptions): Promise<InklingStreamDecodeResult> {
						const r = await streamDecode(anchorToken, maxEmit, {
							mode: opts.mode,
							verifyK: opts.verifyK,
							maxVerifyK: maxVerifyKCap,
							stopTokenIds: o.stopTokenIds,
							...(o.turnEndTokenId !== undefined ? { turnEndTokenId: o.turnEndTokenId } : {}),
							...(o.copySource ? { copySource: o.copySource } : {}),
							...(o.signal ? { signal: o.signal } : {}),
							...(o.timeDraftGpu ? { timeDraftGpu: true } : {}),
							onToken: (tokenId) => o.onToken(tokenId),
						});
						return {
							emittedTokens: r.emittedTokens,
							fedTokens: r.fedTokens,
							stopReason: r.stopReason,
							gpuMs: r.gpuMs,
							steps: r.steps,
							drafted: r.drafted,
							accepted: r.accepted,
						};
					},
				}
			: {}),
		reset() {
			loop.reset();
			checkpoints?.clear();
			persistence?.onReset();
		},
		async prefillDelta(tokenIds: readonly number[], o?: Parameters<InklingDecodeBackend["prefillDelta"]>[1]) {
			if (tokenIds.length === 0) {
				throw new RangeError("prefillDelta requires at least 1 token");
			}
			const signalOpt = o?.signal ? { signal: o.signal } : {};
			const end = (loop.currentPosition ?? 0) + tokenIds.length;
			const results = await prefillWithCheckpoints(checkpoints, loop.currentPosition ?? 0, tokenIds, o?.checkpointAt, (seg) =>
				loop.prefill([...seg], { chunkSize: prefillChunkSize, ...signalOpt, interior: (loop.currentPosition ?? 0) + seg.length < end }),
				o?.checkpoint,
				o?.onProgress,
			);
			persistence?.onPrefill();
			const gpu = results.every((r) => r.targetGpuMs !== null) ? results.reduce((sum, r) => sum + r.targetGpuMs!, 0) : null;
			return { nextToken: results[results.length - 1]!.anchorToken, gpuMs: gpu };
		},
		...(checkpoints
			? {
					rewindTo: async (position: number) => {
						const kept = await checkpoints.rewindTo(position);
						if (kept > 0) persistence?.onRewind(kept);
						return kept;
					},
				}
			: {}),
		...(persistable
			? {
					async saveChat() {
						const snapshot = loop.captureState!();
						try {
							await snapshot.ready;
							return await loop.exportState!(snapshot);
						} finally {
							snapshot.destroy();
						}
					},
					async loadChat(state: InklingExportedState, tokens: readonly number[], preservePrefixTokens?: number) {
						const posBefore = loop.currentPosition;
						const keep =
							preservePrefixTokens !== undefined &&
							Number.isSafeInteger(preservePrefixTokens) &&
							preservePrefixTokens > 0 &&
							posBefore !== undefined
								? Math.min(preservePrefixTokens, posBefore, state.position)
								: 0;
						try {
							await loop.importState!(state, tokens, keep);
						} catch (err) {
							if (posBefore === undefined || loop.currentPosition !== posBefore) {
								checkpoints?.clear();
								persistence?.onReset();
							}
							throw err;
						}
						if (keep > 0) checkpoints?.clearAbove(keep, state.position);
						else checkpoints?.clear();
						checkpoints?.save("turn");
						persistence?.onChatLoaded();
					},
				}
			: {}),
		...(persistence
			? {
					restorePrefix: (promptTokens: readonly number[], signal?: AbortSignal, activeTokens?: readonly number[]) =>
						persistence.restorePrefix(promptTokens, signal, activeTokens),
					savedChats: () => persistence.store.chats(),
					sharedStoredPrefix: (promptTokens: readonly number[]) => persistence.sharedStoredPrefix(promptTokens),
					storedPrefixLength: (promptTokens: readonly number[]) => persistence.storedPrefixLength(promptTokens),
					persistPrefixes: (tokens: readonly number[], retainedCheckpoint?: boolean, persistOpts?: InklingKvPersistOptions) => persistence.persist(tokens, retainedCheckpoint, persistOpts),
				}
			: {}),
		async stepFromAnchor(anchorToken: number, maxEmit: number): Promise<InklingBurstStepResult> {
			if (!Number.isFinite(maxEmit) || maxEmit < 1) {
				throw new RangeError(`maxEmit (${maxEmit}) must be >= 1`);
			}
			const clampedK = Math.min(maxVerifyKCap, Math.floor(maxEmit));
			const rec = await loop.step(anchorToken, {
				mode: opts.mode,
				verifyK: opts.verifyK,
				maxVerifyK: clampedK,
			});
			return {
				emittedTokens: rec.emittedTokens,
				nextAnchor: rec.nextAnchor,
				drafted: rec.numDrafted,
				accepted: rec.accepted,
				gpuMs: decodeStepGpuMs(rec.verifyGpuMs, rec.draftGpuMs),
			};
		},
	};
}

export interface InklingSpecTargetLike {
	readonly config: { readonly vocabSize: number };
	readonly maxGlobalPositions: number;
	readonly currentPosition: number;
	reset(): void;
	forwardVerifyBatch(
		tokens: readonly number[],
		opts?: { mode?: "speculative" | "prefill"; readTaps?: boolean },
	): Promise<{ nextAnchor: number; gpuMs: number | null }>;
}

/**
 * Wrap a standalone `InklingSpecEngine` (without a drafter) as an `InklingDecodeBackend` with
 * batched `K <= 8` multi-token prompt prefill (`mode: "prefill"`, `readTaps: false`) and single-step
 * greedy decode.
 */
export function createSpecTargetBackend(
	target: InklingSpecTargetLike,
	opts: { prefillChunkSize?: number } = {},
): InklingDecodeBackend {
	const prefillChunkSize = validateSpecChunkSize(opts.prefillChunkSize ?? INKLING_MAX_SPEC_K, "prefillChunkSize");
	return {
		mode: "single",
		currentPosition: () => target.currentPosition,
		reset() {
			target.reset();
		},
		async prefillDelta(tokenIds: readonly number[], o?: { signal?: AbortSignal }) {
			if (tokenIds.length === 0) {
				throw new RangeError("prefillDelta requires at least 1 token");
			}
			if (target.currentPosition + tokenIds.length > target.maxGlobalPositions) {
				throw new RangeError(
					`prefillDelta would exceed maxGlobalPositions (${target.currentPosition + tokenIds.length} > ${target.maxGlobalPositions})`,
				);
			}
			for (let i = 0; i < tokenIds.length; i++) {
				const token = tokenIds[i]!;
				if (!Number.isInteger(token) || token < 0 || token >= target.config.vocabSize) {
					throw new RangeError(`Prompt token at index ${i} outside target vocabulary`);
				}
			}
			let nextToken = 0;
			let gpuSum = 0;
			let hasGpu = true;
			for (let i = 0; i < tokenIds.length; i += prefillChunkSize) {
				o?.signal?.throwIfAborted();
				const chunk = tokenIds.slice(i, i + prefillChunkSize);
				const res = await target.forwardVerifyBatch(chunk, { mode: "prefill", readTaps: false });
				if (res.gpuMs !== null) gpuSum += res.gpuMs;
				else hasGpu = false;
				nextToken = res.nextAnchor;
			}
			o?.signal?.throwIfAborted();
			return { nextToken, gpuMs: hasGpu ? gpuSum : null };
		},
		async stepFromAnchor(anchorToken: number): Promise<InklingBurstStepResult> {
			const res = await target.forwardVerifyBatch([anchorToken], { mode: "speculative", readTaps: false });
			return {
				emittedTokens: [res.nextAnchor],
				nextAnchor: res.nextAnchor,
				drafted: 0,
				accepted: 0,
				gpuMs: res.gpuMs,
			};
		},
	};
}

export { INKLING_2_MINI_PUBLISHED_CONFIG, INKLING_MTP_PUBLISHED_CONFIG };
