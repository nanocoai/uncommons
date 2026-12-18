// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Speculative Decoding Loop & InklingDecodeBackend Adapter for InklingRealEngine + InklingDFlash2Drafter.
//
// Brings 20+ tok/s speculative decoding to 8-16 GB real-engine packs (e.g. `8gb-majorana1s-v2`) with:
//   - Zero-copy weight & scratch sharing (`getDrafterWeightBindings()`: Q4 unembed, RaBitQ head preview table,
//     disjoint `verify_logits` scratch, and two-row `[anchor, mask]` BF16 upload when embeddings stay on CPU).
//   - Automatic greedy-tree / sampled-linear routing:
//       * Greedy (`setSampling(null)`): adaptive W <= 8 DFlash 2 tree verification (`forwardVerifyTree` +
//         `gpuTreeTapCommit`, `BOUNDED_8GB_DEFAULT_TREE_COST_MS`, prompt-copy suffix matching).
//       * Sampled (`setSampling({ temperature, seed })`): exact Gumbel-max non-destructive linear speculative decoding
//         (`drafter.setSampling` + `draftBlock` + sampled CPU linear-chain `forwardVerifyTree` with 1-pass
//         `sampledSpecArgmaxPass1WGSL` + atomic `gpuTreeTapCommit` + online `InklingDynamicKController` +
//         `EmpiricalAcceptanceTracker`).
//   - Lockstep target+drafter KV checkpointing (`captureState`/`restoreState`) and v3 OPFS persistence
//     (`exportState`/`exportStateDelta`/`importState`/`importComposedStateStream`), exposing a drop-in
//     `InklingDecodeBackend` via `createRealDFlash2Backend()`.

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
	type InklingKvRestoreOptions,
	type InklingPersistable,
} from "./inkling-kv-store.ts";
import { sleepAbortable, type InklingGpuPacing } from "./inkling-power-policy.ts";
import { snapshotSampling, type InklingSampling } from "../webgpu/inkling-sampling.ts";
import {
	DFLASH2_HIDDEN,
	DFLASH2_MASK_TOKEN,
	DFLASH2_TARGET_LAYER_IDS,
	DFLASH2_TWO_ROW_EMBED_BYTES,
	DFLASH2_WEIGHTS_ID,
	InklingDFlash2Drafter,
	matchPromptCopySuffix,
	readPackEmbedNorm,
	type DFlash2LowMemoryOptions,
	type DFlash2PackSource,
} from "./inkling-dflash2-drafter.ts";
import {
	INKLING_MAX_SPEC_K,
	InklingDynamicKController,
	type DynamicKCostModelConfig,
	type DynamicKStats,
} from "./inkling-dynamic-spec.ts";
import {
	BOUNDED_8GB_DEFAULT_TREE_COST_MS,
	DYNAMIC_K1_PROBE_EVERY,
	EmpiricalAcceptanceTracker,
	decodeStepGpuMs,
	type EmpiricalAcceptanceTrackerOptions,
	type InklingSpecLoopLike,
	type SpecLoopPrefillResult,
	type SpecLoopStepOptions,
	type SpecLoopStepRecord,
	type SpecLoopStreamOptions,
	type SpecLoopStreamResult,
} from "./inkling-spec-loop.ts";
import type { InklingRealEngine } from "./inkling-real-engine.ts";

/** Rows buffered per GPU prefill tap chunk (`4 * 128 * 2304 * 4 = 4.5 MiB`, reused across prefill & linear verify). */
const TAP_CHUNK_ROWS = 128;
/** Max rows accepted in a single `drafter.encodeCommitFromGpu` call. */
const DRAFTER_COMMIT_CHUNK_ROWS = 8;
/** Default max recent token history retained for prompt-copy tree suffix matching. */
const DEFAULT_MAX_TOKEN_HISTORY = 4096;
/** Longest chat saved in full on 8-16 GB real-engine packs (matches `createRealEngineBackend`). */
const REAL_DFLASH2_MAX_CHAT_TOKENS = 65_536;
/** Delta-save stride on 8-16 GB real-engine packs (matches `createRealEngineBackend`). */
const REAL_DFLASH2_DELTA_SAVE_TOKENS = 256;

const REAL_DFLASH2_DEFAULT_CONTROLLER_CONFIG: DynamicKCostModelConfig = {
	maxK: INKLING_MAX_SPEC_K,
	fixedVerifyMs: 42,
	perTokenVerifyMs: 6.5,
	msPerUniqueExpert: 3.1,
	routingOverlapScale: 0.72,
	draftBodyMs: 7.0,
	draftPerTokMs: 0.3,
	latencyEmaAlpha: 0.25,
};

/** Pre-built linear-chain parent arrays `[-1, 0, 1, ..., W-2]` for sampled `forwardVerifyTree`. */
const LINEAR_TREE_PARENTS: readonly (readonly number[])[] = Array.from({ length: INKLING_MAX_SPEC_K + 1 }, (_, w) =>
	Array.from({ length: w }, (_, i) => i - 1),
);

function destroyResourceSafely(resource: { destroy(): void } | null | undefined): void {
	if (!resource) return;
	try {
		resource.destroy();
	} catch {
		// Ignore cleanup errors on already-destroyed or lost-device resources.
	}
}

function samePrefixMark(a: InklingStatePrefixMark | undefined, b: InklingStatePrefixMark | undefined): boolean {
	if (a === b) return true;
	if (!a || !b) return false;
	return a.generation === b.generation && a.rewindSeq === b.rewindSeq;
}

function exportedStatePartBytes(state: InklingExportedState): number {
	let total = 0;
	for (const part of state.parts) total += part.byteLength;
	if (state.children) {
		for (const child of state.children) total += exportedStatePartBytes(child);
	}
	return total;
}

function validateSpecWidth(width: number, label: string, max = INKLING_MAX_SPEC_K): number {
	if (!Number.isSafeInteger(width) || width < 1 || width > max) {
		throw new RangeError(`${label} (${width}) must be an integer in 1..${max}`);
	}
	return width;
}

async function awaitWithAbort<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
	if (!signal) return promise;
	signal.throwIfAborted();
	let onAbort: (() => void) | null = null;
	try {
		return await new Promise<T>((resolve, reject) => {
			onAbort = () => reject(signal.reason ?? new DOMException("Aborted", "AbortError"));
			signal.addEventListener("abort", onAbort, { once: true });
			promise.then(resolve, reject);
		});
	} finally {
		if (onAbort) signal.removeEventListener("abort", onAbort);
	}
}

export interface RealDFlash2LoopOptions {
	/** Maximum speculative verify width `1..8` (default `8`). */
	maxVerifyK?: number;
	/** Default verify width policy (`"dynamic"` uses adaptive tree on greedy / dynamic-K on sampled; `"fixed"` uses `defaultVerifyK`). */
	defaultMode?: "dynamic" | "fixed";
	/** Fixed width `1..8` when `defaultMode === "fixed"` (default `maxVerifyK`). */
	defaultVerifyK?: number;
	/** Enable adaptive-width DFlash 2 draft trees on greedy turns (default `true`). */
	adaptiveTree?: boolean;
	/** Minimum adaptive tree width (`1..maxVerifyK`, default `2`). */
	minAdaptiveWidth?: number;
	/** Per-width `[W=1..8]` tree verify cost curve in ms (defaults to `BOUNDED_8GB_DEFAULT_TREE_COST_MS`). */
	treeCostMs?: readonly number[];
	/** Adaptive tree probability exponent beta (default `1.0`). */
	treeProbBeta?: number;
	/** Adaptive tree probability multiplier alpha (default `1.0`). */
	treeProbAlpha?: number;
	/**
	 * Use exact Gumbel-max adaptive DFlash 2 draft trees on sampled (`temperature > 0`) turns (default `true`).
	 * Set `false` to use linear `draftBlock` + `InklingDynamicKController` instead.
	 */
	sampledTree?: boolean;
	/** Optional per-width `[W=1..8]` tree verify cost curve in ms for sampled tree turns (defaults to `treeCostMs`). */
	sampledTreeCostMs?: readonly number[];
	/** Optional adaptive tree probability exponent beta for sampled tree turns (defaults to `treeProbBeta`). */
	sampledTreeProbBeta?: number;
	/** Optional adaptive tree probability multiplier alpha for sampled tree turns (defaults to `treeProbAlpha`). */
	sampledTreeProbAlpha?: number;
	/**
	 * Chain `encodeDraftTree` + `forwardVerifyTree({ acceptAdaptiveWidth: true, preCommandBuffers })`
	 * instead of a 2-step `draftTree` + `forwardVerifyTree({ tokenIdsHint })` round trip on greedy tree steps
	 * (default `false`, which avoids GPU-token readback overhead with paged CPU embeddings).
	 */
	chainedTree?: boolean;
	/** Prompt-copy suffix matching scan window on greedy tree steps (`0` disables; default `2048`). */
	promptCopyScanWindow?: number;
	/** Online dynamic-K controller config for sampled linear speculative decoding. */
	controllerConfig?: DynamicKCostModelConfig;
	/** Optional pre-built controller instance for sampled linear speculative decoding. */
	controller?: InklingDynamicKController;
	/** Online acceptance tracker config for sampled linear speculative decoding. */
	trackerOptions?: EmpiricalAcceptanceTrackerOptions;
	/**
	 * Optional caller-provided two-row `[anchor, mask]` BF16 GPU buffer when `drafter` was created with
	 * `twoRowAnchorEmbed: true` (populated automatically by `InklingRealDFlash2Loop.attachDFlash2`).
	 */
	twoRowEmbedBuf?: GPUBuffer | null;
	/** Whether `destroy()` destroys `twoRowEmbedBuf` (default `true` when supplied via `attachDFlash2`). */
	ownsTwoRowEmbedBuf?: boolean;
	/** Whether `destroy()` destroys `drafter` (default `true`). */
	ownsDrafter?: boolean;
	/** Whether `destroy()` destroys `target` (`InklingRealEngine`) too (default `false`). */
	ownsTarget?: boolean;
	/** Max recent tokens kept in memory for prompt-copy matching (default `4096`). */
	maxTokenHistory?: number;
}

export interface AttachRealDFlash2Options extends Omit<RealDFlash2LoopOptions, "twoRowEmbedBuf" | "ownsTwoRowEmbedBuf" | "ownsDrafter"> {
	/** DFlash 2 drafter weights identity for KV persistence validation (defaults to `DFLASH2_WEIGHTS_ID`). */
	weightsId?: string;
	/** Drafter max global positions (defaults to `engine.maxGlobalPositions`). */
	maxGlobalPositions?: number;
	/** Custom fetch implementation for loading DFlash 2 safetensors. */
	fetchFn?: typeof fetch;
	/** Optional abort signal for drafter load and mask-row upload. */
	signal?: AbortSignal;
	/** Enable GPU timestamps on the drafter (default `false`). */
	timing?: boolean;
	/** Use f16 shared-X Q4 head kernels on the drafter (defaults to `device.features.has("shader-f16")`). */
	useF16ShXQ4?: boolean;
	/** Target shortlist count `K` when borrowing `headPreviewTable` (default `256`). */
	headPreviewKTarget?: number;
	/** Low-memory drafter quantization options (defaults to `{ lowMemory: true, kvQuant: "q4" }`). */
	lowMemory?: DFlash2LowMemoryOptions["lowMemory"];
	codebookQuant?: DFlash2LowMemoryOptions["codebookQuant"];
	kvQuant?: DFlash2LowMemoryOptions["kvQuant"];
	convProjQuant?: DFlash2LowMemoryOptions["convProjQuant"];
	/** Called if one drafter URL fails before falling back to the next URL. */
	onSourceError?: (url: string, error: unknown) => void;
}

export interface RealDFlash2BackendOptions {
	/** Prompt prefill chunk size (kept for API compatibility with `SpecLoopBackendOptions`; `InklingRealEngine` batches internally). */
	prefillChunkSize?: number;
	/** Speculative width policy (`"dynamic"` default, or `"fixed"`). */
	mode?: "fixed" | "dynamic";
	/** Fixed verify width `1..8` when `mode === "fixed"`. */
	verifyK?: number;
	/** Upper verify width cap `1..8` per step (default `loop.maxVerifyK`). */
	maxVerifyK?: number;
	/** Keep lockstep target+drafter KV checkpoints in memory for multi-turn `rewindTo`. */
	checkpoints?: InklingKvCheckpointOptions;
	/** With `checkpoints`: persist target+drafter shared prefixes & chats in OPFS / storage (`restorePrefix`). */
	prefixStore?: InklingKvPrefixStore;
	/** Expose `streamFromAnchor` via `loop.streamDecode` (default `true`). */
	streamDecode?: boolean;
	/** Max full-save chat length in tokens for `InklingKvPersistence` (default `65_536`). */
	maxChatTokens?: number;
	/** Delta-save stride in tokens for `InklingKvPersistence` (default `256`). */
	deltaSaveTokens?: number;
}

interface RealDFlash2SnapshotRecord {
	target: InklingStateSnapshot;
	drafter: InklingStateSnapshot;
	tokenHistory: number[];
	settled: boolean;
	failed: boolean;
}

/**
 * Lockstep speculative decoding loop pairing `InklingRealEngine` with `InklingDFlash2Drafter`.
 *
 * - On greedy turns (`setSampling(null)`), runs adaptive W <= 8 DFlash 2 tree verification with atomic
 *   GPU drafter tap commit (`forwardVerifyTree` + `gpuTreeTapCommit`).
 * - On sampled turns (`setSampling({ temperature, seed })`), automatically switches to exact Gumbel-max
 *   non-destructive linear speculative decoding (`drafter.setSampling` + `draftBlock` + sampled CPU linear-chain
 *   `forwardVerifyTree` + atomic `gpuTreeTapCommit` + online dynamic-K selection) with zero changes required by the caller.
 */
export class InklingRealDFlash2Loop implements InklingSpecLoopLike, InklingCheckpointable, InklingPersistable {
	readonly target: InklingRealEngine;
	readonly drafter: InklingDFlash2Drafter;
	readonly maxVerifyK: number;

	private readonly defaultMode: "dynamic" | "fixed";
	private readonly defaultVerifyK: number;
	private readonly adaptiveTree: boolean;
	private readonly minAdaptiveWidth: number;
	private readonly treeCostMs: readonly number[];
	private readonly treeProbBeta: number;
	private readonly treeProbAlpha: number;
	private readonly sampledTree: boolean;
	private readonly sampledTreeCostMs: readonly number[];
	private readonly sampledTreeProbBeta: number;
	private readonly sampledTreeProbAlpha: number;
	private readonly chainedTree: boolean;
	private readonly promptCopyScanWindow: number;
	private readonly controller: InklingDynamicKController;
	private readonly acceptanceTracker: EmpiricalAcceptanceTracker;
	private readonly twoRowEmbedBuf: GPUBuffer | null;
	private readonly ownsTwoRowEmbedBuf: boolean;
	private readonly ownsDrafter: boolean;
	private readonly ownsTarget: boolean;
	private readonly maxTokenHistory: number;

	private readonly tapOutputs: Map<number, GPUBuffer>;
	private readonly tapSliceBufs: Map<number, GPUBuffer>;
	private readonly dummyCommittedBuf: GPUBuffer;
	private readonly ownedBuffers: GPUBuffer[] = [];

	private readonly tokenHistory: number[] = [];
	private readonly stateSnapshots = new WeakMap<InklingStateSnapshot, RealDFlash2SnapshotRecord>();
	private sampling: InklingSampling | null = null;
	private samplingEpoch = 0;
	private busy = false;
	private destroyed = false;
	private stepCounter = 0;
	private dynamicK1Streak = 0;
	private lastAnchorRowToken = -1;

	/**
	 * Load `InklingDFlash2Drafter` directly over an already-loaded `InklingRealEngine` + pack (borrowing its
	 * Q4 unembed, RaBitQ head preview table, disjoint `verify_logits` scratch, and either GPU BF16 embed or a
	 * 9 KiB two-row `[anchor, mask]` CPU-fed buffer) and return a ready `InklingRealDFlash2Loop`.
	 */
	static async attachDFlash2(
		engine: InklingRealEngine,
		pack: DFlash2PackSource,
		dflash2Url: string | readonly string[],
		opts: AttachRealDFlash2Options = {},
	): Promise<InklingRealDFlash2Loop> {
		const urls = typeof dflash2Url === "string" ? [dflash2Url] : [...dflash2Url];
		if (urls.length === 0 || urls.some((u) => typeof u !== "string" || !u.trim())) {
			throw new RangeError("attachDFlash2 needs at least one non-empty DFlash 2 URL");
		}
		const signal = opts.signal;
		signal?.throwIfAborted();
		const bindings = engine.getDrafterWeightBindings();
		if (!bindings.unembedQ4) {
			throw new Error("InklingRealDFlash2Loop requires a Q4 lm_head on InklingRealEngine (lmHeadFormat === \"q4\")");
		}
		const useTwoRow = bindings.embed === null;
		if (useTwoRow && !bindings.supportsTwoRowAnchorEmbed) {
			throw new Error("InklingRealDFlash2Loop requires either GPU BF16 embeddings or CPU BF16 embeddings");
		}
		const device = engine.device;
		let twoRowEmbedBuf: GPUBuffer | null = null;
		let drafter: InklingDFlash2Drafter | null = null;
		try {
			const embedNorm = await readPackEmbedNorm(pack, signal);
			signal?.throwIfAborted();
			let embedSlice: { buffer: GPUBuffer; offset: number; size: number };
			if (useTwoRow) {
				twoRowEmbedBuf = device.createBuffer({
					label: "real_df2_two_row_embed",
					size: DFLASH2_TWO_ROW_EMBED_BYTES,
					usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
				});
				await engine.copyBf16EmbedRowToGpu(DFLASH2_MASK_TOKEN, twoRowEmbedBuf, DFLASH2_HIDDEN * 2, signal);
				signal?.throwIfAborted();
				embedSlice = { buffer: twoRowEmbedBuf, offset: 0, size: DFLASH2_TWO_ROW_EMBED_BYTES };
			} else {
				embedSlice = bindings.embed!;
			}
			const useLowMemory = opts.lowMemory ?? true;
			const loadOpts: NonNullable<Parameters<typeof InklingDFlash2Drafter.fromUrl>[3]> = {
				weightsId: opts.weightsId ?? DFLASH2_WEIGHTS_ID,
				maxGlobalPositions: opts.maxGlobalPositions ?? engine.maxGlobalPositions,
				twoRowAnchorEmbed: useTwoRow,
				useF16ShXQ4: opts.useF16ShXQ4 ?? device.features.has("shader-f16"),
				headPreviewKTarget: opts.headPreviewKTarget ?? 256,
				lowMemory: useLowMemory,
				kvQuant: opts.kvQuant ?? "q4",
				...(opts.codebookQuant !== undefined ? { codebookQuant: opts.codebookQuant } : {}),
				...(opts.convProjQuant !== undefined ? { convProjQuant: opts.convProjQuant } : {}),
				...(opts.fetchFn ? { fetchFn: opts.fetchFn } : {}),
				...(opts.timing ? { timing: true } : {}),
				...(signal ? { signal } : {}),
			};
			const borrowed = {
				embed: embedSlice,
				embedNorm,
				unembedQ4: bindings.unembedQ4,
				...(bindings.headPreviewTable ? { headPreviewTable: bindings.headPreviewTable } : {}),
				...(bindings.logitsScratch ? { logitsScratch: bindings.logitsScratch } : {}),
			};
			for (let i = 0; ; i++) {
				signal?.throwIfAborted();
				try {
					drafter = await InklingDFlash2Drafter.fromUrl(device, urls[i]!, borrowed, loadOpts);
					break;
				} catch (error) {
					if (signal?.aborted || i === urls.length - 1) throw error;
					opts.onSourceError?.(urls[i]!, error);
					signal?.throwIfAborted();
					await awaitWithAbort(device.queue.onSubmittedWorkDone(), signal);
				}
			}
			signal?.throwIfAborted();
			return new InklingRealDFlash2Loop(engine, drafter, {
				...opts,
				twoRowEmbedBuf,
				ownsTwoRowEmbedBuf: true,
				ownsDrafter: true,
			});
		} catch (error) {
			destroyResourceSafely(drafter);
			destroyResourceSafely(twoRowEmbedBuf);
			throw error;
		}
	}

	constructor(target: InklingRealEngine, drafter: InklingDFlash2Drafter, opts: RealDFlash2LoopOptions = {}) {
		if (target.device !== drafter.device) {
			throw new Error("InklingRealDFlash2Loop requires target and drafter to share one GPUDevice");
		}
		if (target.config.hiddenSize !== DFLASH2_HIDDEN) {
			throw new RangeError(`InklingRealDFlash2Loop requires hiddenSize ${DFLASH2_HIDDEN}, got ${target.config.hiddenSize}`);
		}
		this.target = target;
		this.drafter = drafter;
		this.maxVerifyK = validateSpecWidth(opts.maxVerifyK ?? INKLING_MAX_SPEC_K, "maxVerifyK");
		this.defaultMode = opts.defaultMode ?? "dynamic";
		this.defaultVerifyK = validateSpecWidth(opts.defaultVerifyK ?? this.maxVerifyK, "defaultVerifyK", this.maxVerifyK);
		this.adaptiveTree = opts.adaptiveTree ?? true;
		this.minAdaptiveWidth = validateSpecWidth(opts.minAdaptiveWidth ?? Math.min(2, this.maxVerifyK), "minAdaptiveWidth", this.maxVerifyK);
		const costMs = opts.treeCostMs ?? BOUNDED_8GB_DEFAULT_TREE_COST_MS;
		if (costMs.length < this.maxVerifyK || costMs.some((v) => !Number.isFinite(v) || v <= 0)) {
			throw new RangeError(`treeCostMs must contain at least ${this.maxVerifyK} positive finite numbers`);
		}
		this.treeCostMs = [...costMs];
		this.treeProbBeta = opts.treeProbBeta ?? 1.0;
		this.treeProbAlpha = opts.treeProbAlpha ?? 1.0;
		if (!Number.isFinite(this.treeProbBeta) || this.treeProbBeta <= 0) {
			throw new RangeError(`treeProbBeta (${this.treeProbBeta}) must be finite and > 0`);
		}
		if (!Number.isFinite(this.treeProbAlpha) || this.treeProbAlpha <= 0) {
			throw new RangeError(`treeProbAlpha (${this.treeProbAlpha}) must be finite and > 0`);
		}
		this.sampledTree = opts.sampledTree ?? true;
		const sampledCostMs = opts.sampledTreeCostMs ?? this.treeCostMs;
		if (sampledCostMs.length < this.maxVerifyK || sampledCostMs.some((v) => !Number.isFinite(v) || v <= 0)) {
			throw new RangeError(`sampledTreeCostMs must contain at least ${this.maxVerifyK} positive finite numbers`);
		}
		this.sampledTreeCostMs = [...sampledCostMs];
		this.sampledTreeProbBeta = opts.sampledTreeProbBeta ?? this.treeProbBeta;
		this.sampledTreeProbAlpha = opts.sampledTreeProbAlpha ?? this.treeProbAlpha;
		if (!Number.isFinite(this.sampledTreeProbBeta) || this.sampledTreeProbBeta <= 0) {
			throw new RangeError(`sampledTreeProbBeta (${this.sampledTreeProbBeta}) must be finite and > 0`);
		}
		if (!Number.isFinite(this.sampledTreeProbAlpha) || this.sampledTreeProbAlpha <= 0) {
			throw new RangeError(`sampledTreeProbAlpha (${this.sampledTreeProbAlpha}) must be finite and > 0`);
		}
		this.chainedTree = opts.chainedTree ?? false;
		this.promptCopyScanWindow = opts.promptCopyScanWindow ?? 2048;
		if (!Number.isSafeInteger(this.promptCopyScanWindow) || this.promptCopyScanWindow < 0) {
			throw new RangeError(`promptCopyScanWindow (${this.promptCopyScanWindow}) must be a non-negative integer`);
		}
		this.controller =
			opts.controller ??
			new InklingDynamicKController({
				...REAL_DFLASH2_DEFAULT_CONTROLLER_CONFIG,
				...(opts.controllerConfig ?? {}),
				maxK: Math.max(2, this.maxVerifyK),
			});
		this.acceptanceTracker = new EmpiricalAcceptanceTracker({
			maxDraft: Math.max(1, this.maxVerifyK - 1),
			priorAlpha: 0.72,
			priorStrength: 2.0,
			emaDecay: 0.9,
			...(opts.trackerOptions ?? {}),
		});
		this.twoRowEmbedBuf = opts.twoRowEmbedBuf ?? null;
		this.ownsTwoRowEmbedBuf = opts.ownsTwoRowEmbedBuf ?? false;
		this.ownsDrafter = opts.ownsDrafter ?? true;
		this.ownsTarget = opts.ownsTarget ?? false;
		this.maxTokenHistory = opts.maxTokenHistory ?? DEFAULT_MAX_TOKEN_HISTORY;
		if (!Number.isSafeInteger(this.maxTokenHistory) || this.maxTokenHistory < 1) {
			throw new RangeError(`maxTokenHistory (${this.maxTokenHistory}) must be >= 1`);
		}

		const device = target.device;
		const rowBytes = DFLASH2_HIDDEN * 4;
		this.tapOutputs = new Map<number, GPUBuffer>();
		this.tapSliceBufs = new Map<number, GPUBuffer>();
		try {
			for (const id of DFLASH2_TARGET_LAYER_IDS) {
				const fullBuf = device.createBuffer({
					label: `real_df2_tap_${id}`,
					size: TAP_CHUNK_ROWS * rowBytes,
					usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
				});
				this.ownedBuffers.push(fullBuf);
				this.tapOutputs.set(id, fullBuf);

				const sliceBuf = device.createBuffer({
					label: `real_df2_tap_slice_${id}`,
					size: DRAFTER_COMMIT_CHUNK_ROWS * rowBytes,
					usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
				});
				this.ownedBuffers.push(sliceBuf);
				this.tapSliceBufs.set(id, sliceBuf);
			}
			this.dummyCommittedBuf = device.createBuffer({
				label: "real_df2_dummy_committed",
				size: 16,
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
			});
			this.ownedBuffers.push(this.dummyCommittedBuf);
			device.queue.writeBuffer(this.dummyCommittedBuf, 0, new Uint32Array([DRAFTER_COMMIT_CHUNK_ROWS, 0, 0, 0]));
		} catch (error) {
			for (const buf of this.ownedBuffers.splice(0)) destroyResourceSafely(buf);
			throw error;
		}
	}

	/** Total GPU bytes held by the target, drafter, and loop tap/anchor staging buffers. */
	get residentGpuBufferBytes(): number {
		let ownBytes = this.twoRowEmbedBuf && this.ownsTwoRowEmbedBuf ? this.twoRowEmbedBuf.size : 0;
		for (const buf of this.ownedBuffers) ownBytes += buf.size;
		return this.target.residentGpuBufferBytes + this.drafter.residentGpuBufferBytes + ownBytes;
	}

	/** KV position shared by target and drafter (equal whenever idle). */
	get currentPosition(): number {
		return this.target.currentPosition;
	}

	/** Prompt-copy is active on greedy tree turns when `promptCopyScanWindow > 0`. */
	get copiesText(): boolean {
		return this.promptCopyScanWindow > 0 && this.maxVerifyK >= 2;
	}

	get minCopyWidth(): number {
		return 2;
	}

	getDynamicKStats(): DynamicKStats {
		return this.controller.getStats();
	}

	private assertIdle(): void {
		if (this.destroyed) throw new Error("InklingRealDFlash2Loop has been destroyed");
		if (this.busy) throw new Error("InklingRealDFlash2Loop is busy");
	}

	private maxSharedPositions(): number {
		return Math.min(this.target.maxGlobalPositions, this.drafter.maxGlobalPositions);
	}

	private checkedTokens(tokens: readonly number[]): number[] {
		if (!tokens.length) throw new RangeError("promptTokens must be non-empty");
		const vocab = this.target.config.unpaddedVocabSize;
		const out = new Array<number>(tokens.length);
		for (let i = 0; i < tokens.length; i++) {
			const t = tokens[i]!;
			if (!Number.isInteger(t) || t < 0 || t >= vocab) {
				throw new RangeError(`Token at index ${i} (${String(t)}) outside target vocabulary [0, ${vocab - 1}]`);
			}
			out[i] = t;
		}
		return out;
	}

	private appendTokenHistory(tokens: readonly number[]): void {
		for (let i = 0; i < tokens.length; i++) this.tokenHistory.push(tokens[i]!);
		const excess = this.tokenHistory.length - this.maxTokenHistory;
		if (excess > 0) this.tokenHistory.splice(0, excess);
	}

	private resetAfterFailure(primaryError: unknown): never {
		const cleanupErrors: unknown[] = [];
		try {
			this.target.reset();
		} catch (e) {
			cleanupErrors.push(e);
		}
		try {
			this.drafter.reset();
		} catch (e) {
			cleanupErrors.push(e);
		}
		this.tokenHistory.length = 0;
		this.dynamicK1Streak = 0;
		if (cleanupErrors.length > 0) {
			throw new AggregateError(
				[primaryError, ...cleanupErrors],
				"InklingRealDFlash2Loop operation failed and cache reset also threw",
			);
		}
		throw primaryError;
	}

	/** Reset both target and drafter caches cleanly (keeps online latency estimates warm). */
	reset(): void {
		this.assertIdle();
		const errors: unknown[] = [];
		try {
			this.target.reset();
		} catch (e) {
			errors.push(e);
		}
		try {
			this.drafter.reset();
		} catch (e) {
			errors.push(e);
		}
		this.tokenHistory.length = 0;
		this.dynamicK1Streak = 0;
		if (errors.length === 1) throw errors[0];
		if (errors.length > 1) {
			throw new AggregateError(errors, "InklingRealDFlash2Loop.reset encountered multiple errors");
		}
	}

	/**
	 * Sample every next token (Gumbel-max keyed by `(seed, pos, tokenId)`) until reset to `null` (greedy).
	 * Automatically switches decode steps between greedy adaptive tree verification and sampled linear speculative
	 * verification with matching Gumbel noise on both target and drafter.
	 */
	async setSampling(s: InklingSampling | null): Promise<void> {
		this.assertIdle();
		const next = snapshotSampling(s);
		const epoch = ++this.samplingEpoch;
		this.busy = true;
		try {
			await this.target.setSampling(next);
			await this.drafter.setSampling(next);
			if (epoch === this.samplingEpoch) {
				this.sampling = next;
			}
		} catch (error) {
			const rollbackErrors: unknown[] = [];
			try {
				await this.target.setSampling(null);
			} catch (e) {
				rollbackErrors.push(e);
			}
			try {
				await this.drafter.setSampling(null);
			} catch (e) {
				rollbackErrors.push(e);
			}
			this.sampling = null;
			if (rollbackErrors.length > 0) {
				throw new AggregateError(
					[error, ...rollbackErrors],
					"InklingRealDFlash2Loop.setSampling failed and greedy rollback also threw",
				);
			}
			throw error;
		} finally {
			this.busy = false;
		}
	}

	// ------------------------------------------------------------------ Checkpointing & Persistence

	captureState(): InklingStateSnapshot {
		this.assertIdle();
		const position = this.target.currentPosition;
		if (position !== this.drafter.contextLength) {
			throw new Error(`Target/drafter position desync before snapshot: ${position} vs ${this.drafter.contextLength}`);
		}
		const target = this.target.captureState();
		let drafter: InklingStateSnapshot | undefined;
		try {
			drafter = this.drafter.captureState();
			const snapshot = combineStateSnapshots(position, [target, drafter]);
			const rec: RealDFlash2SnapshotRecord = {
				target,
				drafter,
				tokenHistory: [...this.tokenHistory],
				settled: false,
				failed: false,
			};
			this.stateSnapshots.set(snapshot, rec);
			void snapshot.ready.then(
				() => {
					rec.settled = true;
				},
				() => {
					rec.settled = true;
					rec.failed = true;
				},
			);
			return snapshot;
		} catch (error) {
			destroyResourceSafely(drafter);
			destroyResourceSafely(target);
			throw error;
		}
	}

	restoreState(snapshot: InklingStateSnapshot): void {
		this.assertIdle();
		const state = this.stateSnapshots.get(snapshot);
		if (!state) throw new Error("RealDFlash2Loop snapshot was not captured by this loop");
		if (!state.settled) throw new Error("RealDFlash2Loop: await snapshot.ready before restoring it");
		const { target, drafter } = state;
		if (state.failed || !snapshot.valid || !target.valid || !drafter.valid) {
			throw new Error(`RealDFlash2Loop snapshot at position ${snapshot.position} is no longer valid`);
		}
		this.drafter.validateRestoreState(drafter);
		this.target.restoreState(target);
		try {
			this.drafter.restoreState(drafter);
		} catch (error) {
			this.resetAfterFailure(error);
		}
		this.tokenHistory.length = 0;
		this.appendTokenHistory(state.tokenHistory);
		this.dynamicK1Streak = 0;
	}

	getPrefixMark(): InklingStatePrefixMark | undefined {
		return this.target.getPrefixMark();
	}

	isPrefixIntact(mark: InklingStatePrefixMark, position: number): boolean {
		return this.target.isPrefixIntact(mark, position);
	}

	exportCurrentBytes(): number | undefined {
		this.assertIdle();
		if (this.target.currentPosition !== this.drafter.contextLength) {
			throw new Error("Target/drafter position desync before export sizing");
		}
		const drafterBytes = this.drafter.exportCurrentBytes();
		return this.target.exportBytes(this.target.currentPosition) + drafterBytes;
	}

	exportSnapshotBytes(snapshot: InklingStateSnapshot): number | undefined {
		const state = this.stateSnapshots.get(snapshot);
		if (!state) throw new Error("RealDFlash2Loop snapshot was not captured by this loop");
		return this.target.exportBytes(state.target.position) + this.drafter.exportBytes(state.drafter);
	}

	async exportState(snapshot: InklingStateSnapshot, maxStateBytes = Number.POSITIVE_INFINITY): Promise<InklingExportedState> {
		if (this.destroyed) throw new Error("InklingRealDFlash2Loop has been destroyed");
		if (maxStateBytes !== Number.POSITIVE_INFINITY && (!Number.isFinite(maxStateBytes) || maxStateBytes < 0)) {
			throw new RangeError(`InklingRealDFlash2Loop: invalid export byte budget (${maxStateBytes})`);
		}
		const state = this.stateSnapshots.get(snapshot);
		if (!state) throw new Error("RealDFlash2Loop snapshot was not captured by this loop");
		const { target, drafter } = state;
		if (!state.settled || state.failed || !snapshot.valid || !target.valid || !drafter.valid) {
			throw new Error(`RealDFlash2Loop snapshot at position ${snapshot.position} is not exportable`);
		}
		if (maxStateBytes !== Number.POSITIVE_INFINITY) {
			const totalEst = this.target.exportBytes(target.position) + this.drafter.exportBytes(drafter);
			if (totalEst > maxStateBytes) {
				throw new RangeError("InklingRealDFlash2Loop: checkpoint exceeds the export byte budget");
			}
		}
		const targetState = await this.target.exportState(target, maxStateBytes);
		if (this.destroyed) throw new Error("InklingRealDFlash2Loop has been destroyed");
		const drafterState = await this.drafter.exportState(drafter);
		if (this.destroyed) throw new Error("InklingRealDFlash2Loop has been destroyed");
		if (
			maxStateBytes !== Number.POSITIVE_INFINITY &&
			exportedStatePartBytes(targetState) + exportedStatePartBytes(drafterState) > maxStateBytes
		) {
			throw new RangeError("InklingRealDFlash2Loop: checkpoint exceeds the export byte budget");
		}
		return {
			engine: "InklingRealDFlash2Loop",
			layout: "target+drafter",
			position: snapshot.position,
			parts: [],
			children: [targetState, drafterState],
		};
	}

	async exportStateDelta(
		snapshot: InklingStateSnapshot,
		startPosition: number,
		maxStateBytes = Number.POSITIVE_INFINITY,
	): Promise<InklingDeltaExportedState> {
		if (this.destroyed) throw new Error("InklingRealDFlash2Loop has been destroyed");
		if (maxStateBytes !== Number.POSITIVE_INFINITY && (!Number.isFinite(maxStateBytes) || maxStateBytes < 0)) {
			throw new RangeError(`InklingRealDFlash2Loop: invalid export byte budget (${maxStateBytes})`);
		}
		const state = this.stateSnapshots.get(snapshot);
		if (!state) throw new Error("RealDFlash2Loop snapshot was not captured by this loop");
		const { target, drafter } = state;
		if (!state.settled || state.failed || !snapshot.valid || !target.valid || !drafter.valid) {
			throw new Error(`RealDFlash2Loop snapshot at position ${snapshot.position} is not exportable`);
		}
		const targetEst = this.target.exportBytes(target.position);
		if (maxStateBytes !== Number.POSITIVE_INFINITY) {
			const drafterEst = this.drafter.exportBytes(drafter);
			if (targetEst + drafterEst > maxStateBytes) {
				throw new RangeError("InklingRealDFlash2Loop: checkpoint exceeds the export byte budget");
			}
		}
		const targetDelta = await this.target.exportStateDelta(target, startPosition, maxStateBytes);
		if (this.destroyed) throw new Error("InklingRealDFlash2Loop has been destroyed");
		const drafterState = await this.drafter.exportState(drafter);
		if (this.destroyed) throw new Error("InklingRealDFlash2Loop has been destroyed");
		if (maxStateBytes !== Number.POSITIVE_INFINITY && targetEst + exportedStatePartBytes(drafterState) > maxStateBytes) {
			throw new RangeError("InklingRealDFlash2Loop: checkpoint exceeds the export byte budget");
		}
		return {
			engine: "InklingRealDFlash2Loop",
			layout: "target+drafter",
			startPosition,
			position: snapshot.position,
			fullPartLengths: [],
			globalPartStrides: [],
			parts: [],
			children: [targetDelta, drafterState],
		};
	}

	async importState(
		state: InklingExportedState,
		prefixTokens?: readonly number[],
		preserveSnapshotsThrough?: number,
	): Promise<void> {
		this.assertIdle();
		const [target, drafter] = state.children ?? [];
		if (
			state.engine !== "InklingRealDFlash2Loop" ||
			state.layout !== "target+drafter" ||
			!Number.isSafeInteger(state.position) ||
			state.position < 0 ||
			state.parts.length !== 0 ||
			!Array.isArray(state.children) ||
			state.children.length !== 2 ||
			!target ||
			!drafter ||
			target.position !== state.position ||
			drafter.position !== state.position
		) {
			throw new Error("Exported state is not an InklingRealDFlash2Loop state");
		}
		if (prefixTokens !== undefined && prefixTokens.length !== state.position) {
			throw new RangeError("Restored prefix length must match the loop state position");
		}
		const history = prefixTokens?.slice(-this.maxTokenHistory) ?? [];
		if (history.length > 0) this.checkedTokens(history);
		this.drafter.validateImportState(drafter);
		const posBefore = this.target.currentPosition;
		const markBefore = this.target.getPrefixMark();
		let targetImported = false;
		this.busy = true;
		try {
			await this.target.importState(target, prefixTokens, preserveSnapshotsThrough);
			targetImported = true;
			await this.drafter.importState(drafter, preserveSnapshotsThrough);
			this.tokenHistory.length = 0;
			this.appendTokenHistory(history);
			this.dynamicK1Streak = 0;
		} catch (error) {
			if (
				targetImported ||
				!samePrefixMark(markBefore, this.target.getPrefixMark()) ||
				this.target.currentPosition !== posBefore ||
				this.drafter.contextLength !== posBefore
			) {
				this.resetAfterFailure(error);
			}
			throw error;
		} finally {
			this.busy = false;
		}
	}

	async importComposedStateStream(
		header: InklingStateImportHeader,
		run: (ctx: InklingComposedStreamContext) => Promise<void>,
		prefixTokens?: readonly number[],
		preserveSnapshotsThrough?: number,
	): Promise<void> {
		this.assertIdle();
		const [targetHdr, drafterHdr] = header.children ?? [];
		if (
			header.engine !== "InklingRealDFlash2Loop" ||
			header.layout !== "target+drafter" ||
			!Number.isSafeInteger(header.position) ||
			header.position < 0 ||
			header.partLengths.length !== 0 ||
			!targetHdr ||
			!drafterHdr ||
			header.children!.length !== 2 ||
			targetHdr.position !== header.position ||
			drafterHdr.position !== header.position
		) {
			throw new Error("Exported state is not an InklingRealDFlash2Loop state");
		}
		if (prefixTokens !== undefined && prefixTokens.length !== header.position) {
			throw new RangeError("Restored prefix length must match the loop state position");
		}
		const history = prefixTokens?.slice(-this.maxTokenHistory) ?? [];
		if (history.length > 0) this.checkedTokens(history);
		const posBefore = this.target.currentPosition;
		const markBefore = this.target.getPrefixMark();
		let validatedDrafter: InklingExportedState | undefined;
		let streamStarted = false;
		let targetStreamed = false;
		let finishPromise: Promise<void> | undefined;
		let finishedChildren = false;
		this.busy = true;
		try {
			await run({
				validateChildren: (children) => {
					if (validatedDrafter !== undefined || streamStarted || finishedChildren) {
						throw new Error("RealDFlash2Loop drafter children were already validated");
					}
					const child = children[0];
					if (
						children.length !== 1 ||
						!child ||
						child.engine !== drafterHdr.engine ||
						child.layout !== drafterHdr.layout ||
						child.position !== header.position ||
						child.parts.length !== drafterHdr.partLengths.length ||
						child.parts.some((p, i) => p.byteLength !== drafterHdr.partLengths[i])
					) {
						throw new Error("Exported state is not an InklingRealDFlash2Loop state");
					}
					this.drafter.validateImportState(child);
					validatedDrafter = child;
				},
				streamChild0: async (stream) => {
					if (!validatedDrafter) throw new Error("RealDFlash2Loop drafter must be validated before streaming target");
					if (streamStarted || finishedChildren) throw new Error("RealDFlash2Loop target stream was already started");
					streamStarted = true;
					await this.target.importStateStream(targetHdr, stream, prefixTokens, preserveSnapshotsThrough);
					targetStreamed = true;
				},
				finishChildren: async () => {
					if (!targetStreamed || !validatedDrafter) {
						throw new Error("RealDFlash2Loop target stream must finish before importing drafter");
					}
					const drafter = validatedDrafter;
					if (finishPromise) {
						await finishPromise;
						throw new Error("RealDFlash2Loop composed streaming import already started finishing");
					}
					finishPromise = (async () => {
						await this.drafter.importState(drafter, preserveSnapshotsThrough);
						this.tokenHistory.length = 0;
						this.appendTokenHistory(history);
						this.dynamicK1Streak = 0;
						finishedChildren = true;
					})();
					await finishPromise;
				},
			});
			if (!finishedChildren) throw new Error("RealDFlash2Loop composed streaming import did not finish");
		} catch (error) {
			if (
				targetStreamed ||
				!samePrefixMark(markBefore, this.target.getPrefixMark()) ||
				this.target.currentPosition !== posBefore ||
				this.drafter.contextLength !== posBefore
			) {
				this.resetAfterFailure(error);
			}
			throw error;
		} finally {
			this.busy = false;
		}
	}

	// ------------------------------------------------------------------ Internal GPU Tap & Anchor Helpers

	/** Commit `count` (`1..TAP_CHUNK_ROWS`) rows from `this.tapOutputs` into `this.drafter` directly on GPU. */
	private commitTapChunk(count: number): number {
		const t0 = performance.now();
		const device = this.target.device;
		const rowBytes = DFLASH2_HIDDEN * 4;
		for (let off = 0; off < count; off += DRAFTER_COMMIT_CHUNK_ROWS) {
			const n = Math.min(DRAFTER_COMMIT_CHUNK_ROWS, count - off);
			const enc = device.createCommandEncoder({ label: "real_df2_tap_commit" });
			if (off === 0) {
				this.drafter.encodeCommitFromGpu(enc, {
					tapBufs: this.tapOutputs,
					tapIds: DFLASH2_TARGET_LAYER_IDS,
					numRows: n,
					committed: { buffer: this.dummyCommittedBuf, offset: 0 },
				});
			} else {
				for (const id of DFLASH2_TARGET_LAYER_IDS) {
					enc.copyBufferToBuffer(
						this.tapOutputs.get(id)!,
						off * rowBytes,
						this.tapSliceBufs.get(id)!,
						0,
						n * rowBytes,
					);
				}
				this.drafter.encodeCommitFromGpu(enc, {
					tapBufs: this.tapSliceBufs,
					tapIds: DFLASH2_TARGET_LAYER_IDS,
					numRows: n,
					committed: { buffer: this.dummyCommittedBuf, offset: 0 },
				});
			}
			device.queue.submit([enc.finish()]);
			this.drafter.advanceContext(n);
		}
		return performance.now() - t0;
	}

	private async uploadAnchorEmbedIfNeeded(anchorToken: number, signal?: AbortSignal): Promise<void> {
		if (!this.twoRowEmbedBuf || this.lastAnchorRowToken === anchorToken) return;
		await this.target.copyBf16EmbedRowToGpu(anchorToken, this.twoRowEmbedBuf, 0, signal);
		this.lastAnchorRowToken = anchorToken;
	}

	private findPromptCopyIds(anchorToken: number, maxCopyLen: number, copySource?: readonly number[]): Uint32Array | undefined {
		if (this.promptCopyScanWindow <= 0 || maxCopyLen < 1) return undefined;
		const vocab = this.target.config.unpaddedVocabSize;
		const scanWindow = this.promptCopyScanWindow;
		if (this.tokenHistory.length >= 2) {
			this.tokenHistory.push(anchorToken);
			try {
				const matched = matchPromptCopySuffix(this.tokenHistory, { maxCopyLen, scanWindow, vocab });
				if (matched.length > 0) return matched;
			} finally {
				this.tokenHistory.pop();
			}
		}
		if (copySource && copySource.length >= 2 && this.tokenHistory.length >= 1) {
			// Check the caller-provided copySource (e.g. Studio document buffer) using the current suffix.
			const tailLen = Math.min(32, this.tokenHistory.length);
			const suffix = new Array<number>(tailLen + 1);
			for (let i = 0; i < tailLen; i++) suffix[i] = this.tokenHistory[this.tokenHistory.length - tailLen + i]!;
			suffix[tailLen] = anchorToken;
			const joined = new Array<number>(Math.min(copySource.length, scanWindow) + suffix.length);
			const srcStart = Math.max(0, copySource.length - scanWindow);
			let p = 0;
			for (let i = srcStart; i < copySource.length; i++) joined[p++] = copySource[i]!;
			for (let i = 0; i < suffix.length; i++) joined[p++] = suffix[i]!;
			const matched = matchPromptCopySuffix(joined, { maxCopyLen, scanWindow: joined.length, vocab });
			if (matched.length > 0) return matched;
		}
		return undefined;
	}

	private chooseSampledLinearK(opts: SpecLoopStepOptions, capK: number): number {
		// Both observers must be able to record the width before either cache advances.
		capK = Math.min(capK, this.controller.maxK, this.acceptanceTracker.maxDraft + 1);
		const mode = opts.mode ?? this.defaultMode;
		if (mode === "fixed") {
			const req = opts.verifyK ?? this.defaultVerifyK;
			return Math.max(1, Math.min(req, capK));
		}
		if (capK <= 1) return 1;
		if (this.dynamicK1Streak >= DYNAMIC_K1_PROBE_EVERY) {
			return Math.min(2, capK);
		}
		const probs = this.acceptanceTracker.getProbs(capK - 1);
		const decision = this.controller.chooseOptimalK({ probs, maxAllowedK: capK });
		return Math.max(1, Math.min(decision.chosenK, capK));
	}

	// ------------------------------------------------------------------ Prefill & Decode

	async prefill(
		promptTokens: number[],
		opts: { chunkSize?: number; signal?: AbortSignal; interior?: boolean; pacing?: InklingGpuPacing } = {},
	): Promise<SpecLoopPrefillResult> {
		this.assertIdle();
		const tokens = this.checkedTokens(promptTokens);
		const maxPos = this.maxSharedPositions();
		if (this.target.currentPosition + tokens.length > maxPos) {
			throw new RangeError(`Prefill would exceed maxGlobalPositions (${this.target.currentPosition + tokens.length} > ${maxPos})`);
		}
		if (this.target.currentPosition !== this.drafter.contextLength) {
			throw new Error(`Target/drafter position desync before prefill: ${this.target.currentPosition} vs ${this.drafter.contextLength}`);
		}
		opts.signal?.throwIfAborted();
		this.busy = true;
		const wallStart = performance.now();
		let drafterCommitWallMs = 0;
		const basePos = this.target.currentPosition;
		try {
			const endPos = basePos + tokens.length;
			if (endPos > this.drafter.globalPositionCapacity) {
				await this.drafter.ensureContextCapacity(endPos);
			}
			opts.signal?.throwIfAborted();
			const res = await this.target.prefill(tokens, {
				...(opts.signal ? { signal: opts.signal } : {}),
				...(opts.pacing ? { pacing: opts.pacing } : {}),
				gpuChunkTaps: {
					tapOutputs: this.tapOutputs,
					onChunk: (rows) => {
						drafterCommitWallMs += this.commitTapChunk(rows);
					},
				},
			});
			if (this.target.currentPosition !== this.drafter.contextLength) {
				throw new Error(
					`Target/drafter position desync after prefill: ${this.target.currentPosition} vs ${this.drafter.contextLength}`,
				);
			}
			this.appendTokenHistory(tokens);
			return {
				anchorToken: res.nextToken,
				position: this.target.currentPosition,
				drafterContextLength: this.drafter.contextLength,
				prefillWallMs: performance.now() - wallStart,
				targetGpuMs: res.gpuMs,
				drafterCommitWallMs,
			};
		} catch (error) {
			if (this.target.currentPosition !== basePos || this.drafter.contextLength !== basePos) {
				this.resetAfterFailure(error);
			}
			throw error;
		} finally {
			this.busy = false;
		}
	}

	step(anchorToken: number, opts: SpecLoopStepOptions, signal: AbortSignal | undefined): Promise<SpecLoopStepRecord | null>;
	step(anchorToken: number, opts?: SpecLoopStepOptions): Promise<SpecLoopStepRecord>;
	async step(
		anchorToken: number,
		opts: SpecLoopStepOptions = {},
		signal?: AbortSignal,
	): Promise<SpecLoopStepRecord | null> {
		this.assertIdle();
		if (signal?.aborted) return null;
		this.busy = true;
		try {
			return await this.stepInternal(anchorToken, opts, signal);
		} finally {
			this.busy = false;
		}
	}

	private async stepInternal(
		anchorToken: number,
		opts: SpecLoopStepOptions,
		signal?: AbortSignal,
		pacing?: InklingGpuPacing,
		turnEndTokenId = 0,
	): Promise<SpecLoopStepRecord | null> {
		const vocab = this.target.config.unpaddedVocabSize;
		if (!Number.isInteger(anchorToken) || anchorToken < 0 || anchorToken >= vocab) {
			throw new RangeError(`anchorToken (${String(anchorToken)}) outside target vocabulary [0, ${vocab - 1}]`);
		}
		if (this.target.currentPosition !== this.drafter.contextLength) {
			throw new Error(`Target/drafter position desync before step: ${this.target.currentPosition} vs ${this.drafter.contextLength}`);
		}
		const maxPos = this.maxSharedPositions();
		const posCap = maxPos - this.target.currentPosition;
		if (posCap < 1) {
			throw new RangeError(`No remaining context capacity at position ${this.target.currentPosition}/${maxPos}`);
		}
		if (signal?.aborted) return null;

		const requestedMaxK = opts.maxVerifyK !== undefined ? validateSpecWidth(opts.maxVerifyK, "maxVerifyK", this.maxVerifyK) : this.maxVerifyK;
		const effMaxK = Math.min(requestedMaxK, posCap);
		const mode = opts.mode ?? this.defaultMode;
		const fixedK = mode === "fixed" ? Math.min(validateSpecWidth(opts.verifyK ?? this.defaultVerifyK, "verifyK", this.maxVerifyK), effMaxK) : effMaxK;

		const stepIndex = this.stepCounter++;
		const basePos = this.target.currentPosition;
		const stepStart = performance.now();

		// Exact K=1 path (used when maxK === 1, fixed verifyK === 1, or dynamic-K chose K=1 on sampled turns).
		const runK1 = async (observeSampled: boolean): Promise<SpecLoopStepRecord | null> => {
			if (signal?.aborted) return null;
			let commitWallMs = 0;
			const v0 = performance.now();
			try {
				const res = await this.target.prefill([anchorToken], {
					...(signal ? { signal } : {}),
					...(pacing ? { pacing } : {}),
					gpuChunkTaps: {
						tapOutputs: this.tapOutputs,
						onChunk: (rows) => {
							commitWallMs += this.commitTapChunk(rows);
						},
					},
				});
				const verifyWallMs = performance.now() - v0;
				if (this.target.currentPosition !== this.drafter.contextLength) {
					throw new Error(
						`Target/drafter position desync after K=1 step: ${this.target.currentPosition} vs ${this.drafter.contextLength}`,
					);
				}
				this.appendTokenHistory([anchorToken]);
				if (observeSampled) {
					this.acceptanceTracker.observe(0, 0);
					this.controller.observe({ K: 1, accepted: 0, verifyMs: Math.max(0.1, verifyWallMs) });
					this.dynamicK1Streak++;
				}
				return {
					stepIndex,
					basePos,
					chosenK: 1,
					anchorToken,
					draftedTokens: [],
					numDrafted: 0,
					accepted: 0,
					committed: 1,
					emittedTokens: [res.nextToken],
					nextAnchor: res.nextToken,
					targetPosition: this.target.currentPosition,
					drafterContextLength: this.drafter.contextLength,
					draftWallMs: 0,
					draftGpuMs: 0,
					verifyWallMs,
					verifyGpuMs: res.gpuMs,
					commitWallMs,
					stepWallMs: performance.now() - stepStart,
				};
			} catch (error) {
				if (signal?.aborted && this.target.currentPosition === basePos && this.drafter.contextLength === basePos) {
					return null;
				}
				if (this.target.currentPosition !== basePos || this.drafter.contextLength !== basePos) {
					this.resetAfterFailure(error);
				}
				throw error;
			}
		};

		if (effMaxK <= 1 || (mode === "fixed" && fixedK === 1)) {
			return runK1(this.sampling !== null && mode === "dynamic");
		}

		// ---- Branch A: Sampled linear fallback (`sampledTree === false`) -> linear draftBlock + dynamic-K ----
		if (this.sampling !== null && !this.sampledTree) {
			const chosenK = this.chooseSampledLinearK(opts, effMaxK);
			if (chosenK <= 1) return runK1(mode === "dynamic");
			if (this.drafter.contextLength + chosenK > this.drafter.globalPositionCapacity) {
				await this.drafter.ensureContextCapacity(this.drafter.contextLength + chosenK);
				if (signal?.aborted) return null;
			}
			await this.uploadAnchorEmbedIfNeeded(anchorToken, signal);
			if (signal?.aborted) return null;

			const numDraft = chosenK - 1;
			const d0 = performance.now();
			const dRes = await this.drafter.draftBlock(anchorToken, numDraft);
			const draftWallMs = performance.now() - d0;
			if (signal?.aborted) return null;

			const v0 = performance.now();
			try {
				const vRes = await this.target.forwardVerifyTree(
					{
						width: chosenK,
						tokenIds: [anchorToken, ...dRes.draftTokens],
						parents: LINEAR_TREE_PARENTS[chosenK]!,
					},
					{
						readTaps: false,
						gpuTreeTapCommit: this.drafter,
						turnEndTokenId,
						...(signal ? { signal } : {}),
					},
				);
				const verifyWallMs = performance.now() - v0;
				if (!vRes.completed) {
					if (signal?.aborted && this.target.currentPosition === basePos && this.drafter.contextLength === basePos) {
						return null;
					}
					throw new Error(`Sampled forwardVerifyTree did not complete at position ${basePos}`);
				}
				if (this.target.currentPosition !== this.drafter.contextLength) {
					throw new Error(
						`Target/drafter position desync after sampled verify step: ${this.target.currentPosition} vs ${this.drafter.contextLength}`,
					);
				}
				const committedFed = vRes.emittedTokens.length > 0 ? [anchorToken, ...vRes.emittedTokens.slice(0, -1)] : [anchorToken];
				this.appendTokenHistory(committedFed);
				this.dynamicK1Streak = 0;
				this.acceptanceTracker.observe(numDraft, vRes.accepted);
				this.controller.observe({
					K: chosenK,
					accepted: vRes.accepted,
					verifyMs: Math.max(0.1, verifyWallMs),
					draftMs: Math.max(0.1, draftWallMs),
				});
				return {
					stepIndex,
					basePos,
					chosenK,
					anchorToken,
					draftedTokens: dRes.draftTokens,
					numDrafted: numDraft,
					accepted: vRes.accepted,
					committed: vRes.committed,
					emittedTokens: vRes.emittedTokens,
					nextAnchor: vRes.nextAnchor,
					targetPosition: this.target.currentPosition,
					drafterContextLength: this.drafter.contextLength,
					draftWallMs,
					draftGpuMs: dRes.gpuMs,
					verifyWallMs,
					verifyGpuMs: vRes.gpuMs,
					commitWallMs: 0,
					stepWallMs: performance.now() - stepStart,
				};
			} catch (error) {
				if (signal?.aborted && this.target.currentPosition === basePos && this.drafter.contextLength === basePos) {
					return null;
				}
				if (this.target.currentPosition !== basePos || this.drafter.contextLength !== basePos) {
					this.resetAfterFailure(error);
				}
				throw error;
			}
		}

		// ---- Branch B: Greedy (`setSampling(null)`) or Sampled Adaptive Tree (`sampledTree === true`) ----
		const isSampledTree = this.sampling !== null;
		const targetTreeMaxW = mode === "fixed" ? fixedK : effMaxK;
		const useAdaptive = this.adaptiveTree && mode !== "fixed" && targetTreeMaxW >= 2;
		if (this.drafter.contextLength + targetTreeMaxW > this.drafter.globalPositionCapacity) {
			await this.drafter.ensureContextCapacity(this.drafter.contextLength + targetTreeMaxW);
			if (signal?.aborted) return null;
		}
		await this.uploadAnchorEmbedIfNeeded(anchorToken, signal);
		if (signal?.aborted) return null;

		const copyIds = isSampledTree ? undefined : this.findPromptCopyIds(anchorToken, targetTreeMaxW - 1, opts.copySource);
		const adaptiveCostMs = isSampledTree ? this.sampledTreeCostMs : this.treeCostMs;
		const adaptiveProbBeta = isSampledTree ? this.sampledTreeProbBeta : this.treeProbBeta;
		const adaptiveProbAlpha = isSampledTree ? this.sampledTreeProbAlpha : this.treeProbAlpha;
		const adaptiveOpts = useAdaptive
			? {
					minAdaptiveWidth: Math.min(this.minAdaptiveWidth, targetTreeMaxW),
					costMs: adaptiveCostMs.slice(0, targetTreeMaxW),
					probBeta: adaptiveProbBeta,
					probAlpha: adaptiveProbAlpha,
				}
			: undefined;

		let draftWallMs = 0;
		let draftGpuMs: number | null = null;
		const v0 = performance.now();
		try {
			let vRes: Awaited<ReturnType<InklingRealEngine["forwardVerifyTree"]>>;
			if (this.chainedTree) {
				const d0 = performance.now();
				const draftEnc = this.target.device.createCommandEncoder({ label: "real_df2_draft_tree_chained" });
				const buffers = this.drafter.encodeDraftTree(draftEnc, anchorToken, targetTreeMaxW, {
					...(copyIds ? { copyIds } : {}),
					...(adaptiveOpts ? { adaptive: adaptiveOpts } : {}),
				});
				const preCmd = draftEnc.finish();
				draftWallMs = performance.now() - d0;
				vRes = await this.target.forwardVerifyTree(
					{ width: targetTreeMaxW, ...buffers },
					{
						readTaps: false,
						gpuTreeTapCommit: this.drafter,
						turnEndTokenId,
						preCommandBuffers: [preCmd],
						acceptAdaptiveWidth: useAdaptive,
						...(signal ? { signal } : {}),
					},
				);
			} else {
				const d0 = performance.now();
				const dRes = await this.drafter.draftTree(anchorToken, targetTreeMaxW, {
					...(copyIds ? { copyIds } : {}),
					...(adaptiveOpts ? { adaptive: adaptiveOpts } : {}),
				});
				draftWallMs = performance.now() - d0;
				draftGpuMs = dRes.gpuMs;
				if (signal?.aborted) return null;
				const chosenW = dRes.width;
				const hint = Array.from(dRes.tokens.subarray(0, chosenW));
				vRes = await this.target.forwardVerifyTree(
					{ width: chosenW, ...dRes.buffers },
					{
						readTaps: false,
						gpuTreeTapCommit: this.drafter,
						turnEndTokenId,
						tokenIdsHint: hint,
						...(signal ? { signal } : {}),
					},
				);
			}
			const verifyWallMs = performance.now() - v0;
			if (!vRes.completed) {
				if (signal?.aborted && this.target.currentPosition === basePos && this.drafter.contextLength === basePos) {
					return null;
				}
				throw new Error(`forwardVerifyTree did not complete at position ${basePos}`);
			}
			if (this.target.currentPosition !== this.drafter.contextLength) {
				throw new Error(
					`Target/drafter position desync after tree verify step: ${this.target.currentPosition} vs ${this.drafter.contextLength}`,
				);
			}
			const committedFed = vRes.emittedTokens.length > 0 ? [anchorToken, ...vRes.emittedTokens.slice(0, -1)] : [anchorToken];
			this.appendTokenHistory(committedFed);
			if (isSampledTree) {
				this.dynamicK1Streak = 0;
				this.controller.observe({
					K: vRes.width,
					accepted: vRes.accepted,
					verifyMs: Math.max(0.1, verifyWallMs),
					draftMs: Math.max(0.1, draftWallMs),
				});
			}
			return {
				stepIndex,
				basePos,
				chosenK: vRes.width,
				anchorToken,
				draftedTokens: [],
				numDrafted: Math.max(0, vRes.width - 1),
				accepted: vRes.accepted,
				committed: vRes.committed,
				emittedTokens: vRes.emittedTokens,
				nextAnchor: vRes.nextAnchor,
				targetPosition: this.target.currentPosition,
				drafterContextLength: this.drafter.contextLength,
				draftWallMs,
				draftGpuMs,
				verifyWallMs,
				verifyGpuMs: vRes.gpuMs,
				commitWallMs: 0,
				stepWallMs: performance.now() - stepStart,
			};
		} catch (error) {
			if (signal?.aborted && this.target.currentPosition === basePos && this.drafter.contextLength === basePos) {
				return null;
			}
			if (this.target.currentPosition !== basePos || this.drafter.contextLength !== basePos) {
				this.resetAfterFailure(error);
			}
			throw error;
		}
	}

	async streamDecode(
		anchorToken: number,
		maxEmit: number,
		opts: SpecLoopStreamOptions = {},
	): Promise<SpecLoopStreamResult> {
		this.assertIdle();
		if (!Number.isSafeInteger(maxEmit) || maxEmit < 1) {
			throw new RangeError(`maxEmit (${maxEmit}) must be a positive safe integer`);
		}
		const turnEnd = opts.turnEndTokenId ?? 0;
		if (!Number.isInteger(turnEnd) || turnEnd < 0 || turnEnd >= this.target.config.unpaddedVocabSize || turnEnd > 0x7fffff) {
			throw new RangeError("Invalid stream turn-end token");
		}
		const stops = new Set(opts.stopTokenIds ?? []);
		const res: SpecLoopStreamResult = {
			emittedTokens: [],
			fedTokens: [],
			stopReason: "length",
			nextAnchor: anchorToken,
			steps: 0,
			pipelinedSteps: 0,
			drafted: 0,
			accepted: 0,
			gpuMs: 0,
		};
		const addGpu = (ms: number | null) => {
			res.gpuMs = res.gpuMs === null || ms === null ? null : res.gpuMs + ms;
		};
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

		const pacing = opts.pacing;
		const burstTokens =
			pacing &&
			Number.isFinite(pacing.decodeBurstTokens) &&
			pacing.decodeBurstTokens >= 1 &&
			Number.isFinite(pacing.decodeBurstGapMs) &&
			pacing.decodeBurstGapMs > 0
				? Math.floor(pacing.decodeBurstTokens)
				: 0;
		const burstGapMs = burstTokens > 0 ? pacing!.decodeBurstGapMs : 0;
		const paceSleep = pacing?.sleep ?? sleepAbortable;
		let burstCount = 0;

		const stepOpts: SpecLoopStepOptions = {
			mode: opts.mode,
			verifyK: opts.verifyK,
			maxVerifyK: opts.maxVerifyK,
			copySource: opts.copySource,
		};

		this.busy = true;
		let anchor = anchorToken;
		try {
			while (res.emittedTokens.length < maxEmit) {
				if (opts.signal?.aborted) {
					res.stopReason = "aborted";
					return res;
				}
				const remaining = maxEmit - res.emittedTokens.length;
				const requestCap = stepOpts.maxVerifyK ?? this.maxVerifyK;
				const capped: SpecLoopStepOptions = {
					...stepOpts,
					maxVerifyK: Math.min(requestCap, remaining),
				};
				const rec = await this.stepInternal(anchor, capped, opts.signal, pacing, turnEnd);
				if (rec === null) {
					res.stopReason = "aborted";
					return res;
				}
				res.steps++;
				res.drafted += rec.numDrafted;
				res.accepted += rec.accepted;
				addGpu(decodeStepGpuMs(rec.verifyGpuMs, rec.draftGpuMs));
				res.fedTokens.push(anchor, ...rec.emittedTokens.slice(0, -1));
				res.nextAnchor = rec.nextAnchor;
				if (accept(rec.emittedTokens)) return res;
				anchor = rec.nextAnchor;
				if (burstTokens > 0) {
					burstCount += rec.emittedTokens.length;
					if (burstCount >= burstTokens) {
						burstCount = 0;
						try {
							await awaitWithAbort(this.target.device.queue.onSubmittedWorkDone(), opts.signal);
							await paceSleep(burstGapMs, opts.signal);
						} catch (error) {
							if (opts.signal?.aborted) {
								res.stopReason = "aborted";
								return res;
							}
							throw error;
						}
					}
				}
			}
			return res;
		} finally {
			this.busy = false;
		}
	}

	destroy(): void {
		if (this.destroyed) return;
		this.destroyed = true;
		for (const buf of this.ownedBuffers.splice(0)) destroyResourceSafely(buf);
		this.tapOutputs.clear();
		this.tapSliceBufs.clear();
		if (this.ownsTwoRowEmbedBuf) destroyResourceSafely(this.twoRowEmbedBuf);
		if (this.ownsDrafter) destroyResourceSafely(this.drafter);
		if (this.ownsTarget) destroyResourceSafely(this.target);
	}
}

/**
 * Wrap `InklingRealDFlash2Loop` as a drop-in `InklingDecodeBackend` for `InklingChatSession` / Playground Studio /
 * `createInklingOpenAIHandler`, with lockstep KV checkpointing (`rewindTo`), OPFS prefix persistence (`restorePrefix`),
 * and 8-16 GB safe chat-save limits (`maxChatTokens = 65_536`, `deltaSaveTokens = 256`).
 */
export function createRealDFlash2Backend(
	loop: InklingRealDFlash2Loop,
	opts: RealDFlash2BackendOptions = {},
): InklingDecodeBackend {
	// Match createRealEngineBackend: untimed decode avoids per-step Metal timestamp resolve overhead.
	loop.target.timeTokens = false;
	const maxVerifyKCap = validateSpecWidth(opts.maxVerifyK ?? loop.maxVerifyK, "maxVerifyK", loop.maxVerifyK);
	if (opts.verifyK !== undefined) {
		validateSpecWidth(opts.verifyK, "verifyK", maxVerifyKCap);
	}
	const checkpoints = opts.checkpoints ? new InklingKvCheckpoints(loop, opts.checkpoints) : null;
	const maxChatTokens = opts.maxChatTokens ?? REAL_DFLASH2_MAX_CHAT_TOKENS;
	const deltaSaveTokens = opts.deltaSaveTokens ?? REAL_DFLASH2_DELTA_SAVE_TOKENS;
	const persistence =
		checkpoints && opts.prefixStore
			? new InklingKvPersistence(loop, checkpoints, opts.prefixStore, true, maxChatTokens, maxChatTokens, undefined, deltaSaveTokens)
			: null;
	const useStreamDecode = opts.streamDecode ?? true;
	const defaultSpecMode: "fixed" | "dynamic" = opts.mode === "fixed" ? "fixed" : "dynamic";
	const defaultSpecWidth = defaultSpecMode === "fixed" ? (opts.verifyK ?? maxVerifyKCap) : maxVerifyKCap;

	const resolveTurnSpecOpts = (
		specWidth?: number,
	): { mode: "fixed" | "dynamic" | undefined; verifyK: number | undefined; maxVerifyK: number } => {
		if (specWidth === undefined) {
			return { mode: opts.mode, verifyK: opts.verifyK, maxVerifyK: maxVerifyKCap };
		}
		const validated = validateSpecWidth(specWidth, "specWidth", maxVerifyKCap);
		return { mode: "fixed", verifyK: validated, maxVerifyK: validated };
	};

	return {
		mode: "speculative",
		defaultSpecMode,
		defaultSpecWidth,
		maxSpecWidth: maxVerifyKCap,
		defaultPipelined: false,
		canPipelineDecode: () => false,
		currentPosition: () => loop.currentPosition,
		setSampling: (s) => loop.setSampling(s),
		get copiesText() {
			return loop.copiesText && maxVerifyKCap >= loop.minCopyWidth;
		},
		minCopyWidth: loop.minCopyWidth,
		...(useStreamDecode
			? {
					async streamFromAnchor(
						anchorToken: number,
						maxEmit: number,
						o: InklingStreamDecodeOptions,
					): Promise<InklingStreamDecodeResult> {
						const turnSpec = resolveTurnSpecOpts(o.specWidth);
						const r = await loop.streamDecode(anchorToken, maxEmit, {
							mode: turnSpec.mode,
							verifyK: turnSpec.verifyK,
							maxVerifyK: turnSpec.maxVerifyK,
							stopTokenIds: o.stopTokenIds,
							...(o.turnEndTokenId !== undefined ? { turnEndTokenId: o.turnEndTokenId } : {}),
							...(o.copySource ? { copySource: o.copySource } : {}),
							...(o.signal ? { signal: o.signal } : {}),
							...(o.pacing ? { pacing: o.pacing } : {}),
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
							pipelined: false,
						};
					},
				}
			: {}),
		reset() {
			const errors: unknown[] = [];
			try {
				loop.reset();
			} catch (e) {
				errors.push(e);
			}
			try {
				checkpoints?.clear();
			} catch (e) {
				errors.push(e);
			}
			try {
				persistence?.onReset();
			} catch (e) {
				errors.push(e);
			}
			if (errors.length === 1) throw errors[0];
			if (errors.length > 1) {
				throw new AggregateError(errors, "createRealDFlash2Backend.reset encountered multiple cleanup errors");
			}
		},
		async prefillDelta(tokenIds: readonly number[], o?: Parameters<InklingDecodeBackend["prefillDelta"]>[1]) {
			if (tokenIds.length === 0) {
				throw new RangeError("prefillDelta requires at least 1 token");
			}
			o?.signal?.throwIfAborted();
			const signalOpt = o?.signal ? { signal: o.signal } : {};
			const pacingOpt = o?.pacing ? { pacing: o.pacing } : {};
			const end = loop.currentPosition + tokenIds.length;
			const results = await prefillWithCheckpoints(
				checkpoints,
				loop.currentPosition,
				tokenIds,
				o?.checkpointAt,
				(seg) =>
					loop.prefill([...seg], {
						...signalOpt,
						...pacingOpt,
						interior: loop.currentPosition + seg.length < end,
					}),
				o?.checkpoint,
				o?.onProgress,
			);
			persistence?.onPrefill();
			o?.signal?.throwIfAborted();
			const gpu = results.every((r) => r.targetGpuMs !== null)
				? results.reduce((sum, r) => sum + r.targetGpuMs!, 0)
				: null;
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
		saveChatBytes: () => loop.exportCurrentBytes() ?? 0,
		...(opts.checkpoints?.maxBytes !== undefined ? { maxSavedChatBytes: opts.checkpoints.maxBytes } : {}),
		async saveChat() {
			const snapshot = loop.captureState();
			let failed = false;
			try {
				await snapshot.ready;
				return opts.checkpoints?.maxBytes !== undefined
					? await loop.exportState(snapshot, opts.checkpoints.maxBytes)
					: await loop.exportState(snapshot);
			} catch (error) {
				failed = true;
				throw error;
			} finally {
				if (failed) destroyResourceSafely(snapshot);
				else snapshot.destroy();
			}
		},
		async loadChat(state: InklingExportedState, tokens: readonly number[], preservePrefixTokens?: number) {
			const posBefore = loop.currentPosition;
			const keep =
				preservePrefixTokens !== undefined && Number.isSafeInteger(preservePrefixTokens) && preservePrefixTokens > 0
					? Math.min(preservePrefixTokens, posBefore, state.position)
					: 0;
			try {
				await loop.importState(state, tokens, keep);
			} catch (error) {
				if (loop.currentPosition !== posBefore) {
					try {
						checkpoints?.clear();
					} catch {
						// Preserve primary importState error.
					}
					try {
						persistence?.onReset();
					} catch {
						// Preserve primary importState error.
					}
				}
				throw error;
			}
			if (keep > 0) checkpoints?.clearAbove(keep, state.position);
			else checkpoints?.clear();
			checkpoints?.save("turn");
			persistence?.onChatLoaded();
		},
		...(persistence
			? {
					restorePrefix: (
						promptTokens: readonly number[],
						signal?: AbortSignal,
						activeTokens?: readonly number[],
						restoreOpts?: InklingKvRestoreOptions,
					) => persistence.restorePrefix(promptTokens, signal, activeTokens, restoreOpts),
					savedChats: () => persistence.store.chats(),
					sharedStoredPrefix: (promptTokens: readonly number[]) => persistence.sharedStoredPrefix(promptTokens),
					storedPrefixLength: (promptTokens: readonly number[]) => persistence.storedPrefixLength(promptTokens),
					persistPrefixes: (
						tokens: readonly number[],
						retainedCheckpoint?: boolean,
						persistOpts?: InklingKvPersistOptions,
					) => persistence.persist(tokens, retainedCheckpoint, persistOpts),
				}
			: {}),
		async stepFromAnchor(
			anchorToken: number,
			maxEmit: number,
			stepOpts?: Parameters<InklingDecodeBackend["stepFromAnchor"]>[2],
		): Promise<InklingBurstStepResult> {
			if (!Number.isFinite(maxEmit) || maxEmit < 1) {
				throw new RangeError(`maxEmit (${maxEmit}) must be >= 1`);
			}
			const turnSpec = resolveTurnSpecOpts(stepOpts?.specWidth);
			const clampedK = Math.min(turnSpec.maxVerifyK, Math.floor(maxEmit));
			const rec = await loop.step(
				anchorToken,
				{
					mode: turnSpec.mode,
					verifyK: turnSpec.verifyK,
					maxVerifyK: clampedK,
				},
				stepOpts?.signal,
			);
			if (rec === null) {
				if (!stepOpts?.signal?.aborted) throw new Error("Missing speculative step without cancellation");
				return {
					abortedBeforeCommit: true,
					emittedTokens: [],
					nextAnchor: anchorToken,
					drafted: 0,
					accepted: 0,
					gpuMs: null,
				};
			}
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
