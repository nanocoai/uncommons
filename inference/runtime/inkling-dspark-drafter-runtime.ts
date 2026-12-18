// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Runnable 3-Layer DFlare + Recurrent Markov Head DSpark Drafter Runtime for Inkling 2 Mini.
//
// Composes landed `inference/webgpu/inkling-dspark-drafter.ts` (3-layer DFlare block kernels),
// `inference/webgpu/dspark-verify.ts` (4096-candidate screened Markov fold + argmax), and
// `inference/loader/safetensors-stream.ts` (OPFS-backed HTTP 206 multi-bank streaming) into a
// stateful, rollback-safe drafter that plugs directly into `InklingSpecEngine.generateSpeculative`.
//
// Features:
//   - Zero weight repacking of all 54 BF16 tensors in published `mtp.safetensors`
//   - Rollback-safe incremental context KV commit: `commitContextTaps(taps4, committedCount)`
//     advances the 3-layer DFlare KV cache strictly by the target's accepted prefix count
//   - Single-submission GPU execution of 3 DFlare layers + K-step Recurrent Markov Head,
//     reading back ONLY drafted token IDs (<= 28 bytes)
//   - Exact CPU reference (`InklingDFlareCpuReference`) & deterministic 54-tensor fixture builder
//
// Every WGSL shader uses <= 7 storage buffers per stage (within WebGPU's default limit of 8).

import type { OpenPack, PackManifest } from "../loader/inkling-opfs-store.ts";
import {
	PACK_UPLOAD_CHUNK_BYTES,
	PackUploadQueue,
	planPackRawGpuBanks,
	type PreQuantizedPackTensor,
} from "../loader/inkling-pack-loader.ts";
import {
	decodeBf16ToF32,
	encodeF32ToBf16,
	fetchSafetensorsHeader,
	fetchSafetensorsTensor,
	parseSafetensorsBuffer,
	planSafetensorsGpuBanks,
	type GpuBankPlan,
	type GpuBankSlice,
} from "../loader/safetensors.ts";
import {
	streamSafetensorsToGpu,
	type LoadedSafetensorsBanks,
	type SafetensorsStreamProgress,
	type SafetensorsStreamStats,
} from "../loader/safetensors-stream.ts";
import {
	HEAD_DIM,
	LOGIT_SOFTCAP,
	SCREEN_CHUNKS,
	SCREEN_FAST_MAX_CHUNK,
	SCREEN_K,
	SCREEN_TOTAL,
	chunkTopKParams,
	dsparkChunkTopKFastWGSL,
	dsparkChunkTopKWGSL,
	packF16Slot,
	unpackF16Slot,
} from "../webgpu/dspark-verify.ts";
import {
	DFLARE_Q4_KV_WORDS_PER_ROW,
	MTP_ATTN_CHUNK,
	MTP_BLOCK_SIZE,
	MTP_HEADS,
	MTP_HEAD_DIM,
	MTP_HIDDEN,
	MTP_INTER,
	MTP_KV_HEADS,
	MTP_LAYERS,
	MTP_MARKOV_RANK,
	MTP_RMS_EPS,
	MTP_ROPE_THETA,
	MTP_SLIDING_WINDOW,
	MTP_TAPS,
	MTP_VOCAB_PADDED,
	MTP_VOCAB_UNPADDED,
	blockMatmulParams,
	computeFuseAlpha,
	computeRopeCosSin,
	createDFlareContextKvQ4Pipelines,
	createDFlareDrafterPipelines,
	dequantizeDFlareQ4KvCpu,
	dflareAttnParams,
	dflareAttnSpan,
	dflareBlockAttnGroupedPartialWGSL,
	dflareBlockAttnGroupedTiledPartialWGSL,
	dflareGroupedAttnChunks,
	draftEmbedParams,
	mixRmsParams,
	qkRopeBlockParams,
	qkRopeCtxParams,
	quantizeDFlareQ4KvCpu,
	referenceBf16BlockMatmul,
	referenceDFlareBlockAttn,
	referenceHeadNormRope,
	referenceMixRmsNorm,
	referenceRmsNormBlock,
	referenceSwiGlu,
	rmsBlockParams,
	type DFlareContextKvFormat,
	type DFlareContextKvQ4Pipelines,
	type DFlareDrafterPipelines,
} from "../webgpu/inkling-dspark-drafter.ts";
import {
	DENSE_QUANT_DEFAULT_Q4_ROWS_PER_SG,
	QUANTIZE_BF16_TO_Q4_G64_WGSL,
	denseQuantBufferSizes,
	denseQuantMatvecParams,
	denseQuantMatvecWorkgroups,
	denseQuantizeDispatch,
	denseQuantizeParams,
	dequantizeQ4G64Cpu,
	q4MatvecWGSL,
	quantizeBf16ToQ4G64Cpu,
	validateDenseShape,
} from "../webgpu/inkling-dense-quant.ts";
import {
	createQ4DrafterPipelines,
	q4BatchedUnembedParams,
	q4BlockMatmulParams,
	q4DrafterFastWorkgroups,
	q4DrafterWorkgroups,
	q4ScreenedFoldParams,
	q4ScreenedFoldWGSL,
	type Q4DrafterPipelines,
} from "../webgpu/inkling-dspark-q4-drafter.ts";
import { SAMPLE_PARAMS_BYTES, compileSampledPipeline, sampledScreenedFoldWGSL, snapshotSampling, writeSampleParams, type InklingSampling } from "../webgpu/inkling-sampling.ts";
import { encodeSafetensors, type RawTensorInput } from "./inkling-real-reference.ts";
import { InklingStateSnapshots, kvPrefixBytes, type InklingExportedState, type InklingStateSnapshot } from "./inkling-kv-checkpoints.ts";

export interface InklingMtpConfig {
	hiddenSize: number;
	intermediateSize: number;
	numLayers: number;
	numHeads: number;
	numKvHeads: number;
	headDim: number;
	markovRank: number;
	vocabSize: number;
	unpaddedVocabSize: number;
	slidingWindowSize: number;
	localLayerIds: number[];
	numTaps: number;
	blockSize: number;
	rmsEps: number;
	ropeTheta: number;
	logitSoftcap: number;
}

/** Exact published `thinkingmachines/Inkling-2-Mini @ fcd43a4` `mtp.safetensors` config (54 BF16 tensors). */
export const INKLING_MTP_PUBLISHED_CONFIG: InklingMtpConfig = {
	hiddenSize: MTP_HIDDEN,
	intermediateSize: MTP_INTER,
	numLayers: MTP_LAYERS,
	numHeads: MTP_HEADS,
	numKvHeads: MTP_KV_HEADS,
	headDim: MTP_HEAD_DIM,
	markovRank: MTP_MARKOV_RANK,
	vocabSize: MTP_VOCAB_PADDED,
	unpaddedVocabSize: MTP_VOCAB_UNPADDED,
	slidingWindowSize: MTP_SLIDING_WINDOW,
	localLayerIds: [0, 2],
	numTaps: MTP_TAPS,
	blockSize: MTP_BLOCK_SIZE,
	rmsEps: MTP_RMS_EPS,
	ropeTheta: MTP_ROPE_THETA,
	logitSoftcap: LOGIT_SOFTCAP,
};

/** Compact 54-tensor MTP parity config paired directly with `INKLING_PARITY_48_CONFIG` (`H=128, V=256`). */
export const INKLING_MTP_PARITY_CONFIG: InklingMtpConfig = {
	hiddenSize: 128,
	intermediateSize: 256,
	numLayers: 3,
	numHeads: 2,
	numKvHeads: 1,
	headDim: 128,
	markovRank: 32,
	vocabSize: 256,
	unpaddedVocabSize: 250,
	slidingWindowSize: 4,
	localLayerIds: [0, 2],
	numTaps: 4,
	blockSize: 8,
	rmsEps: 1e-6,
	ropeTheta: 1_000_000.0,
	logitSoftcap: 30.0,
};

export type InklingDrafterFormat = "bf16" | "q4";
export type InklingDraftKvFormat = DFlareContextKvFormat;

export interface InklingDFlareDrafterOptions {
	maxGlobalPositions?: number;
	/**
	 * Positions allocated up front in each global-layer context KV cache (default `maxGlobalPositions`). The caches and
	 * the attention partial buffers double on demand up to `maxGlobalPositions`, so a long context window costs memory
	 * only once it is used. Host commits grow automatically; call `ensureContextCapacity` before encoding a GPU commit.
	 */
	initialGlobalPositions?: number;
	maxBankBytes?: number;
	useOpfsCache?: boolean;
	cacheKey?: string;
	signal?: AbortSignal;
	onProgress?: (p: SafetensorsStreamProgress) => void;
	/** Weight format for the 3 DFlare layers + unembed head (default `"bf16"`). */
	drafterFormat?: InklingDrafterFormat;
	/** Context K/V format for global layers only; sliding layers remain F16 (default `"f16"`). */
	draftKvFormat?: InklingDraftKvFormat;
	/** In `fromUrl`, release drafter-owned BF16 source banks after GPU Q4 quantization (default `true` for `"q4"`). */
	releaseQuantizedSources?: boolean;
	/**
	 * Enable specialized zero-shRed per-B Q4 kernels (L32_R2 B=8 + L16_R2 unembed), hoisted 2D subgroup-SRAM
	 * ChunkTopK, and zero-alloc baked uniform/bind-group cache across draftBlock and commit (default `true`).
	 */
	useFastQ4Drafter?: boolean;
	/** Force portable workgroup fallback paths instead of subgroup kernels (default `false`; testing/verification). */
	forceWorkgroupFallback?: boolean;
	/**
	 * Draft attention loads each context K/V row once per block position for all query heads sharing its kv head,
	 * in one workgroup per (kv head, chunk) (default `true`; needs subgroups of exactly 32 lanes, otherwise the
	 * per-head kernels are used).
	 */
	groupedBlockAttention?: boolean;
	/**
	 * With grouped draft attention, copy each chunk's context K/V rows into workgroup memory once and let every block
	 * position read them there (default `true`; same drafts bit for bit, 1.05-1.35x faster attention). `false` keeps
	 * the kernel where each block position loads the rows itself.
	 */
	tiledBlockAttention?: boolean;
	/**
	 * Draft over these vocabulary ids only (for example the most frequent tokens; 4096 to unpaddedVocabSize - 1 unique
	 * ids in any order): the draft's base logits and candidate screening run over a copy of just these
	 * unembed rows (kept in vocabulary order), gathered once at construction, and candidates map back to vocabulary ids
	 * before the Markov fold. The
	 * target verifies with its full vocabulary, so output is unchanged; a target token outside the subset just cannot
	 * be drafted. Fast Q4 screened drafter only, without readFirstLogits. Default: the whole vocabulary.
	 */
	draftVocab?: Uint32Array;
	/**
	 * fromPack only: read verified u32 little-endian IDs from files.draftVocab. Default false.
	 * Pack opening still fetches every declared asset; this controls only the drafter read and enablement.
	 */
	usePackedDraftVocab?: boolean;
}

/** True iff `manifest` bundles pre-quantized Q4_G64 MTP drafter tensors (`placement === "mtp"`). */
export function hasPackedMtpDrafter(manifest: PackManifest): boolean {
	return (
		Array.isArray(manifest.tensors) &&
		manifest.tensors.some((t) => typeof t === "object" && t !== null && (t as { placement?: unknown }).placement === "mtp")
	);
}

/** BF16 matrix bytes to upload, or a binding borrowed from the same device.
 * The caller keeps borrowed buffers alive until the drafter is destroyed; the drafter never destroys them.
 */
export type InklingDrafterWeightSource = Uint8Array | { buffer: GPUBuffer; offset: number; size: number };

/**
 * Borrowed Q4_G64 quantized unembed binding matching landed `QUANTIZE_BF16_TO_Q4_G64_WGSL`
 * (`lo4` + `meta`, each aligned to `minStorageBufferOffsetAlignment`).
 * Both slices must cover the same row count: either valid vocabulary rows (target engine)
 * or padded vocabulary rows (a head quantized directly from the BF16 checkpoint).
 * Owned by the caller (e.g. target engine); the drafter never destroys either buffer.
 */
export interface InklingDrafterQ4Binding {
	format: "q4_g64";
	lo4: { buffer: GPUBuffer; offset: number; size: number };
	meta: { buffer: GPUBuffer; offset: number; size: number };
}

export type InklingDrafterUnembedSource = InklingDrafterWeightSource | InklingDrafterQ4Binding;

function resolveDrafterFormat(format?: InklingDrafterFormat): InklingDrafterFormat {
	if (format === undefined || format === "bf16") return "bf16";
	if (format === "q4") return "q4";
	throw new RangeError(`Unsupported drafterFormat "${String(format)}" (expected "bf16" or "q4")`);
}

function resolveDraftKvFormat(format?: InklingDraftKvFormat): InklingDraftKvFormat {
	if (format === undefined || format === "f16" || format === "q4") return format ?? "f16";
	throw new RangeError(`Unsupported draftKvFormat "${String(format)}" (expected "f16" or "q4")`);
}

function isQ4Binding(source: InklingDrafterUnembedSource): source is InklingDrafterQ4Binding {
	return typeof source === "object" && source !== null && !(source instanceof Uint8Array) && "format" in source;
}

function destroyResourceSafely(resource: { destroy(): void } | null | undefined): void {
	if (!resource) return;
	try {
		resource.destroy();
	} catch {
		// Best-effort GPU resource teardown so remaining buffers are always released.
	}
}

function destroyBuffers(buffers: Iterable<{ destroy(): void }>): void {
	for (const b of buffers) destroyResourceSafely(b);
}

function unmapSafely(buffer: GPUBuffer | null | undefined): void {
	if (!buffer) return;
	try {
		buffer.unmap();
	} catch {
		// Best-effort unmap cleanup on lost/already-unmapped staging buffers.
	}
}

function abortReason(signal: AbortSignal): unknown {
	return signal.reason !== undefined ? signal.reason : new DOMException("The operation was aborted.", "AbortError");
}

function awaitWithAbort<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
	void promise.catch(() => {});
	if (!signal) return promise;
	if (signal.aborted) return Promise.reject(abortReason(signal));
	return new Promise<T>((resolve, reject) => {
		const onAbort = () => {
			signal.removeEventListener("abort", onAbort);
			reject(abortReason(signal));
		};
		signal.addEventListener("abort", onAbort, { once: true });
		promise.then(
			(value) => {
				signal.removeEventListener("abort", onAbort);
				resolve(value);
			},
			(err) => {
				signal.removeEventListener("abort", onAbort);
				reject(err);
			},
		);
	});
}

interface DualErrorScopePair {
	validation: Promise<GPUError | null>;
	oom: Promise<GPUError | null>;
}

function pushDualErrorScopes(device: GPUDevice): void {
	device.pushErrorScope("out-of-memory");
	try {
		device.pushErrorScope("validation");
	} catch (err) {
		try {
			void device.popErrorScope().catch(() => {});
		} catch {
			// Best-effort cleanup of the outer out-of-memory scope.
		}
		throw err;
	}
}

function popDualErrorScopes(device: GPUDevice): DualErrorScopePair {
	let validation!: Promise<GPUError | null>;
	let validationErr: unknown;
	let hasValidationErr = false;
	try {
		validation = device.popErrorScope();
	} catch (err) {
		hasValidationErr = true;
		validationErr = err;
	}
	let oom!: Promise<GPUError | null>;
	let oomErr: unknown;
	let hasOomErr = false;
	try {
		oom = device.popErrorScope();
	} catch (err) {
		hasOomErr = true;
		oomErr = err;
	}
	if (!hasValidationErr) void validation.catch(() => {});
	if (!hasOomErr) void oom.catch(() => {});
	if (hasValidationErr) throw validationErr;
	if (hasOomErr) throw oomErr;
	return { validation, oom };
}

function runScoped<T>(device: GPUDevice, pendingScopes: DualErrorScopePair[], fn: () => T): T {
	pushDualErrorScopes(device);
	let thrown: unknown;
	let failed = false;
	let result!: T;
	try {
		result = fn();
	} catch (err) {
		failed = true;
		thrown = err;
	}
	let popped: DualErrorScopePair | null = null;
	let popErr: unknown;
	let hasPopErr = false;
	try {
		popped = popDualErrorScopes(device);
	} catch (err) {
		hasPopErr = true;
		popErr = err;
	}
	if (popped && !failed) pendingScopes.push(popped);
	if (failed) throw thrown;
	if (hasPopErr) throw popErr;
	return result;
}

async function drainGpu(
	device: GPUDevice,
	pendingScopes: DualErrorScopePair[],
	signal: AbortSignal | undefined,
	context: string,
): Promise<void> {
	const scopes = pendingScopes.splice(0);
	const scopePromises = scopes.map((s) => Promise.all([s.validation, s.oom]));
	for (const p of scopePromises) void p.catch(() => {});
	const workDone = device.queue.onSubmittedWorkDone();
	void workDone.catch(() => {});
	const settled = await awaitWithAbort(Promise.all([workDone, ...scopePromises]), signal);
	for (let i = 1; i < settled.length; i++) {
		const [validationErr, oomErr] = settled[i] as [GPUError | null, GPUError | null];
		if (oomErr) {
			throw new Error(`${context}: WebGPU out of memory: ${oomErr.message}`, { cause: oomErr });
		}
		if (validationErr) {
			throw new Error(`${context}: WebGPU validation error: ${validationErr.message}`, { cause: validationErr });
		}
	}
}

function checkedGpuSlice(
	device: GPUDevice,
	slice: { buffer: GPUBuffer; offset: number; size: number } | undefined,
	expectedBytes: number,
	label: string,
): BufferSlice {
	if (
		!slice ||
		!(slice.buffer instanceof GPUBuffer) ||
		!Number.isSafeInteger(slice.offset) ||
		slice.offset < 0 ||
		slice.offset % device.limits.minStorageBufferOffsetAlignment !== 0 ||
		slice.size !== expectedBytes ||
		expectedBytes > device.limits.maxStorageBufferBindingSize ||
		slice.offset > slice.buffer.size - expectedBytes ||
		(slice.buffer.usage & GPUBufferUsage.STORAGE) === 0 ||
		slice.buffer.mapState !== "unmapped"
	) {
		throw new RangeError(`Invalid borrowed ${label} binding`);
	}
	return { buffer: slice.buffer, offset: slice.offset, size: slice.size };
}

function checkedWeightSource(
	device: GPUDevice,
	source: InklingDrafterWeightSource,
	cfg: InklingMtpConfig,
	name: string,
): InklingDrafterWeightSource {
	const bytes = cfg.vocabSize * cfg.hiddenSize * 2;
	const bindingBytes = Math.ceil(bytes / 4) * 4;
	if (!Number.isSafeInteger(bytes) || bytes <= 0 || bindingBytes > device.limits.maxStorageBufferBindingSize) {
		throw new RangeError(`Invalid ${name} BF16 matrix size`);
	}
	if (source instanceof Uint8Array) {
		if (source.byteLength !== bytes) throw new RangeError(`${name} needs ${bytes} BF16 bytes`);
		return source;
	}
	return checkedGpuSlice(device, source, bindingBytes, `${name} BF16`);
}

function checkedUnembedSource(
	device: GPUDevice,
	source: InklingDrafterUnembedSource,
	cfg: InklingMtpConfig,
	drafterFormat: InklingDrafterFormat,
): InklingDrafterUnembedSource {
	if (isQ4Binding(source)) {
		if (source.format !== "q4_g64") {
			throw new RangeError(`Unsupported borrowed unembed format "${String((source as { format?: unknown }).format)}"`);
		}
		if (drafterFormat !== "q4") {
			throw new RangeError("Borrowed Q4_G64 unembed binding requires drafterFormat: 'q4'");
		}
		const sizes = [cfg.unpaddedVocabSize, cfg.vocabSize]
			.map((rows) => denseQuantBufferSizes("q4", rows, cfg.hiddenSize))
			.find((s) => source.lo4?.size === s.lo4Bytes && source.meta?.size === s.metaBytes);
		if (!sizes) {
			throw new RangeError("Borrowed unembed Q4_G64 slices must match the same valid or padded vocabulary layout");
		}
		const lo4 = checkedGpuSlice(device, source.lo4, sizes.lo4Bytes, "unembed Q4_G64 lo4");
		const meta = checkedGpuSlice(device, source.meta, sizes.metaBytes, "unembed Q4_G64 meta");
		return { format: "q4_g64", lo4, meta };
	}
	return checkedWeightSource(device, source, cfg, "unembed");
}

function isQuantizableLayerTensor(name: string): boolean {
	if (!name.startsWith("layers.")) return false;
	return (
		name.endsWith(".self_attn.q_proj.weight") ||
		name.endsWith(".self_attn.k_proj.weight") ||
		name.endsWith(".self_attn.v_proj.weight") ||
		name.endsWith(".self_attn.o_proj.weight") ||
		name.endsWith(".self_attn.k_proj_ctx.weight") ||
		name.endsWith(".self_attn.v_proj_ctx.weight") ||
		name.endsWith(".mlp.gate_proj.weight") ||
		name.endsWith(".mlp.up_proj.weight") ||
		name.endsWith(".mlp.down_proj.weight")
	);
}

export interface DraftBlockResult {
	anchorToken: number;
	ctxLen: number;
	/** Drafted token ids. Empty with `gpuOnly`: the ids stay on the GPU in `draftTokenIds`. */
	draftTokens: number[];
	gpuMs: number | null;
	wallMs: number;
	draftHidden?: Float32Array;
	firstStepLogits?: Float32Array;
	/**
	 * With `gpuOnly`: the drafter's u32 token-id buffer holding `numDraft` ids at `offset`. Valid for commands
	 * submitted to the same queue before the next `draftBlock` call.
	 */
	draftTokenIds?: { buffer: GPUBuffer; offset: number; size: number };
}

interface BufferSlice {
	buffer: GPUBuffer;
	offset: number;
	size: number;
}

interface Q4MatrixSlice {
	lo4: BufferSlice;
	meta: BufferSlice;
}

interface DFlareLayerQ4Weights {
	qProj: Q4MatrixSlice;
	kProj: Q4MatrixSlice;
	vProj: Q4MatrixSlice;
	oProj: Q4MatrixSlice;
	kProjCtx: Q4MatrixSlice;
	vProjCtx: Q4MatrixSlice;
	gateProj: Q4MatrixSlice;
	upProj: Q4MatrixSlice;
	downProj: Q4MatrixSlice;
}

interface DFlareLayerWeights {
	isSliding: boolean;
	dflareNorm: BufferSlice;
	inputNorm: BufferSlice;
	postNorm: BufferSlice;
	qProj: BufferSlice;
	kProj: BufferSlice;
	vProj: BufferSlice;
	oProj: BufferSlice;
	kProjCtx: BufferSlice;
	vProjCtx: BufferSlice;
	qNorm: BufferSlice;
	kNorm: BufferSlice;
	kNormCtx: BufferSlice;
	gateProj: BufferSlice;
	upProj: BufferSlice;
	downProj: BufferSlice;
	q4?: DFlareLayerQ4Weights;
}

const alignUp4 = (n: number) => Math.ceil(n / 4) * 4;

function toOwnedArrayBuffer(view: ArrayBufferView): ArrayBuffer {
	const ab = new ArrayBuffer(alignUp4(view.byteLength));
	new Uint8Array(ab).set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
	return ab;
}

function bf16BytesToU32(raw: Uint8Array): Uint32Array {
	const ab = toOwnedArrayBuffer(raw);
	return new Uint32Array(ab);
}

/** Expected 54 BF16 tensor shapes for ANY `InklingMtpConfig`. */
export function expectedMtpShapesForConfig(cfg: InklingMtpConfig): Map<string, number[]> {
	const H = cfg.hiddenSize;
	const I = cfg.intermediateSize;
	const R = cfg.markovRank;
	const nQ = cfg.numHeads * cfg.headDim;
	const nKV = cfg.numKvHeads * cfg.headDim;
	const m = new Map<string, number[]>();
	m.set("fuse_weight", [cfg.numLayers + 1, cfg.numTaps]);
	m.set("mask_embed", [H]);
	m.set("norm.weight", [H]);
	m.set("markov_head.dflare_norm.weight", [H]);
	m.set("markov_head.hidden_out.weight", [H, R]);
	m.set("markov_head.hidden_out.bias", [H]);
	m.set("markov_head.markov_w1.weight", [cfg.vocabSize, R]);
	m.set("markov_head.rnn_proj.weight", [3 * R, 2 * R + 2 * H]);
	m.set("markov_head.rnn_proj.bias", [3 * R]);
	for (let l = 0; l < cfg.numLayers; l++) {
		const p = `layers.${l}`;
		m.set(`${p}.dflare_norm.weight`, [H]);
		m.set(`${p}.input_layernorm.weight`, [H]);
		m.set(`${p}.post_attention_layernorm.weight`, [H]);
		m.set(`${p}.self_attn.q_proj.weight`, [nQ, H]);
		m.set(`${p}.self_attn.k_proj.weight`, [nKV, H]);
		m.set(`${p}.self_attn.v_proj.weight`, [nKV, H]);
		m.set(`${p}.self_attn.o_proj.weight`, [H, nQ]);
		m.set(`${p}.self_attn.k_proj_ctx.weight`, [nKV, H]);
		m.set(`${p}.self_attn.v_proj_ctx.weight`, [nKV, H]);
		m.set(`${p}.self_attn.q_norm.weight`, [cfg.headDim]);
		m.set(`${p}.self_attn.k_norm.weight`, [cfg.headDim]);
		m.set(`${p}.self_attn.k_norm_ctx.weight`, [cfg.headDim]);
		m.set(`${p}.mlp.gate_proj.weight`, [I, H]);
		m.set(`${p}.mlp.up_proj.weight`, [I, H]);
		m.set(`${p}.mlp.down_proj.weight`, [H, I]);
	}
	return m;
}

// ---------------------------------------------------------------------------
// Deterministic 54-Tensor Published-Format `mtp.safetensors` Builder
// ---------------------------------------------------------------------------

export interface BuiltSyntheticMtpCheckpoint {
	config: InklingMtpConfig;
	safetensorsBytes: Uint8Array;
	embedWeightBytes: Uint8Array;
	unembedWeightBytes: Uint8Array;
	tensorCount: number;
}

export function buildSyntheticMtpCheckpoint(
	cfg: InklingMtpConfig,
	seed = 20260421,
	sharedEmbedBytes?: Uint8Array,
	sharedUnembedBytes?: Uint8Array,
): BuiltSyntheticMtpCheckpoint {
	let s = seed >>> 0;
	const rand = () => {
		s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
		return (s / 0xffffffff) * 2 - 1;
	};
	const gen = (n: number, scale: number, bias = 0) => {
		const a = new Float32Array(n);
		for (let i = 0; i < n; i++) a[i] = rand() * scale + bias;
		return a;
	};

	const expected = expectedMtpShapesForConfig(cfg);
	const rawTensors: RawTensorInput[] = [];
	for (const [name, shape] of expected) {
		const numel = shape.reduce((a, b) => a * b, 1);
		const isNorm = name.endsWith("norm.weight");
		const isFuse = name === "fuse_weight";
		const scale = isFuse ? 0.8 : isNorm ? 0.08 : 0.35 / Math.sqrt(shape[shape.length - 1] ?? 1);
		const bias = isNorm ? 1.0 : 0.0;
		rawTensors.push({
			name,
			dtype: "BF16",
			shape,
			bytes: encodeF32ToBf16(gen(numel, scale, bias)),
		});
	}

	const H = cfg.hiddenSize;
	const V = cfg.vocabSize;
	const embedWeightBytes = sharedEmbedBytes ?? encodeF32ToBf16(gen(V * H, 0.3));
	const unembedWeightBytes = sharedUnembedBytes ?? encodeF32ToBf16(gen(V * H, 0.25 / Math.sqrt(H)));

	return {
		config: cfg,
		safetensorsBytes: encodeSafetensors(rawTensors),
		embedWeightBytes,
		unembedWeightBytes,
		tensorCount: rawTensors.length,
	};
}

// ---------------------------------------------------------------------------
// Zero-Repack Recurrent Markov Head WGSL Shaders (All <= 7 Storage Buffers)
// ---------------------------------------------------------------------------

const BF16_UNPACK_WGSL = /* wgsl */ `
fn unpack_bf16_lo(w: u32) -> f32 { return bitcast<f32>(w << 16u); }
fn unpack_bf16_hi(w: u32) -> f32 { return bitcast<f32>(w & 0xffff0000u); }
fn read_bf16(arr_val: u32, is_hi: bool) -> f32 {
	return select(bitcast<f32>(arr_val << 16u), bitcast<f32>(arr_val & 0xffff0000u), is_hi);
}
`;

const RUNTIME_WG_SUM_32_WGSL = /* wgsl */ `
fn wgSum32(base: u32, lane: u32, val: f32) -> f32 {
	shRed[base + lane] = val;
	workgroupBarrier();
	if (lane < 16u) { shRed[base + lane] += shRed[base + lane + 16u]; }
	workgroupBarrier();
	if (lane < 8u) { shRed[base + lane] += shRed[base + lane + 8u]; }
	workgroupBarrier();
	if (lane < 4u) { shRed[base + lane] += shRed[base + lane + 4u]; }
	workgroupBarrier();
	if (lane < 2u) { shRed[base + lane] += shRed[base + lane + 2u]; }
	workgroupBarrier();
	if (lane == 0u) { shRed[base] += shRed[base + 1u]; }
	workgroupBarrier();
	let total = shRed[base];
	workgroupBarrier();
	return total;
}`;

/** Fail closed: require WebGPU subgroups, WGSL subgroup_id, and exact 32-lane adapterInfo. */
export function dflareRuntimeSubgroups32Enabled(
	device: GPUDevice,
	forceWorkgroupFallback = false,
): boolean {
	if (forceWorkgroupFallback) return false;
	if (!device.features.has("subgroups")) return false;
	const wgslFeatures = globalThis.navigator?.gpu?.wgslLanguageFeatures;
	if (!wgslFeatures || typeof wgslFeatures.has !== "function" || !wgslFeatures.has("subgroup_id")) {
		return false;
	}
	const info = (
		device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }
	).adapterInfo;
	return info !== undefined && info.subgroupMinSize === 32 && info.subgroupMaxSize === 32;
}

/**
 * 1. Precompute static context contribution of `markov_head.rnn_proj` across all B block steps:
 *      Context[b, r] = bias[r] + dot(RnnProj[r, 2R .. 2R+H), DraftHidden[b+1])
 *                              + dot(RnnProj[r, 2R+H .. 2R+2H), FRnn[0])
 *    Reads `markov_head.rnn_proj.weight` directly in raw [3R, 2R+2H] BF16 layout (ZERO repacking!).
 *    Dispatched (3*R, B, 1), @workgroup_size(128). Storage: 5.
 */
export function markovCtxPrecomputeWGSL(useSubgroups = true): string {
	const header = useSubgroups ? "enable subgroups;\nrequires subgroup_id;\n" : "";
	const sgParams = useSubgroups
		? `,
	@builtin(subgroup_invocation_id) sgLane: u32,
	@builtin(subgroup_id) sgId: u32,
	@builtin(subgroup_size) sgSize: u32,
	@builtin(num_subgroups) sgCount: u32`
		: "";
	const wgReduce = `	shRed[tid] = acc;
	workgroupBarrier();
	if (tid < 64u) { shRed[tid] += shRed[tid + 64u]; }
	workgroupBarrier();
	if (tid < 32u) { shRed[tid] += shRed[tid + 32u]; }
	workgroupBarrier();
	if (tid < 16u) { shRed[tid] += shRed[tid + 16u]; }
	workgroupBarrier();
	if (tid < 8u) { shRed[tid] += shRed[tid + 8u]; }
	workgroupBarrier();
	if (tid < 4u) { shRed[tid] += shRed[tid + 4u]; }
	workgroupBarrier();
	if (tid < 2u) { shRed[tid] += shRed[tid + 2u]; }
	workgroupBarrier();
	if (tid == 0u) {
		let biasW = RnnBias[r >> 1u];
		let bv = read_bf16(biasW, (r & 1u) != 0u);
		Context[b * rows + r] = shRed[0] + shRed[1] + bv;
	}`;
	const reduceBody = useSubgroups
		? `	if (sgSize == 32u && sgCount == 4u) {
		let sgSum = subgroupAdd(acc);
		if (sgLane == 0u) { shRed[sgId] = sgSum; }
		workgroupBarrier();
		if (tid == 0u) {
			let biasW = RnnBias[r >> 1u];
			let bv = read_bf16(biasW, (r & 1u) != 0u);
			Context[b * rows + r] = shRed[0] + shRed[1] + shRed[2] + shRed[3] + bv;
		}
	} else {
${wgReduce.split("\n").map((l) => `\t${l}`).join("\n")}
	}`
		: wgReduce;

	return /* wgsl */ `${header}struct CtxParams { rank: u32, hidden: u32, blockSize: u32, _p0: u32 }
@group(0) @binding(0) var<uniform> p: CtxParams;
@group(0) @binding(1) var<storage, read> RnnProj: array<u32>;
@group(0) @binding(2) var<storage, read> RnnBias: array<u32>;
@group(0) @binding(3) var<storage, read> DraftHidden: array<f32>;
@group(0) @binding(4) var<storage, read> FRnn: array<f32>;
@group(0) @binding(5) var<storage, read_write> Context: array<f32>;
${BF16_UNPACK_WGSL}

var<workgroup> shRed: array<f32, 128>;

@compute @workgroup_size(128)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>${sgParams}
) {
	let r = wg.x;
	let b = wg.y;
	let rows = 3u * p.rank;
	if (r >= rows || b >= p.blockSize) { return; }
	let tid = lid.x;
	let H = p.hidden;
	let R = p.rank;
	let inColsPairs = (2u * R + 2u * H) >> 1u;
	let rowBase = r * inColsPairs;
	let hPairs = H >> 1u;
	let ctxOffPairs = R; // 2*R / 2
	let dhBase = (b + 1u) * H;

	var acc = 0.0;
	for (var i = tid; i < hPairs; i += 128u) {
		let w0 = RnnProj[rowBase + ctxOffPairs + i];
		let w1 = RnnProj[rowBase + ctxOffPairs + hPairs + i];
		let idx = i * 2u;
		acc += unpack_bf16_lo(w0) * DraftHidden[dhBase + idx] + unpack_bf16_hi(w0) * DraftHidden[dhBase + idx + 1u]
		     + unpack_bf16_lo(w1) * FRnn[idx] + unpack_bf16_hi(w1) * FRnn[idx + 1u];
	}
${reduceBody}
}`;
}

/**
 * 2. Rank-parameterized zero-repack Recurrent Markov GRU step:
 *    Reads PrevToken[0], MarkovW1[prevTok, R], RnnProj[0..3R, 0..2R) directly from raw [3R, 2R+2H] BF16,
 *    and Context[stepIdx, 3R]; updates State[R] and writes Latent[R] = tanh(oAcc).
 *    Dispatched (1, 1, 1), @workgroup_size(rank). Storage: 6.
 */
function markovStepZeroRepackWGSL(rank: number): string {
	return /* wgsl */ `
struct StepParams { stepIdx: u32, rank: u32, hidden: u32, _p0: u32 }
@group(0) @binding(0) var<uniform> p: StepParams;
@group(0) @binding(1) var<storage, read> PrevToken: array<u32>;
@group(0) @binding(2) var<storage, read> MarkovW1: array<u32>;
@group(0) @binding(3) var<storage, read> RnnProj: array<u32>;
@group(0) @binding(4) var<storage, read> Context: array<f32>;
@group(0) @binding(5) var<storage, read_write> State: array<f32>;
@group(0) @binding(6) var<storage, read_write> Latent: array<f32>;
${BF16_UNPACK_WGSL}

var<workgroup> shIn: array<f32, ${2 * rank}>;

fn sigmoid1(x: f32) -> f32 {
	let c = clamp(x, -40.0, 40.0);
	return 1.0 / (1.0 + exp(-c));
}

@compute @workgroup_size(${rank})
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
	let i = lid.x;
	let R = p.rank;
	let tok = PrevToken[0];
	let rPairs = R >> 1u;
	shIn[i] = State[i];
	let w1Word = MarkovW1[tok * rPairs + (i >> 1u)];
	shIn[R + i] = read_bf16(w1Word, (i & 1u) != 0u);
	workgroupBarrier();

	let inColsPairs = (2u * R + 2u * p.hidden) >> 1u;
	let ctxBase = p.stepIdx * 3u * R;
	var gAcc = Context[ctxBase + i];
	var cAcc = Context[ctxBase + R + i];
	var oAcc = Context[ctxBase + 2u * R + i];
	let gRow = i * inColsPairs;
	let cRow = (R + i) * inColsPairs;
	let oRow = (2u * R + i) * inColsPairs;

	for (var pr = 0u; pr < R; pr++) {
		let x0 = shIn[pr * 2u];
		let x1 = shIn[pr * 2u + 1u];
		let wg = RnnProj[gRow + pr];
		let wc = RnnProj[cRow + pr];
		let wo = RnnProj[oRow + pr];
		gAcc += unpack_bf16_lo(wg) * x0 + unpack_bf16_hi(wg) * x1;
		cAcc += unpack_bf16_lo(wc) * x0 + unpack_bf16_hi(wc) * x1;
		oAcc += unpack_bf16_lo(wo) * x0 + unpack_bf16_hi(wo) * x1;
	}
	let prevS = State[i];
	let gate = sigmoid1(gAcc);
	let cand = tanh(clamp(cAcc, -20.0, 20.0));
	workgroupBarrier();
	State[i] = gate * prevS + (1.0 - gate) * cand;
	Latent[i] = tanh(clamp(oAcc, -20.0, 20.0));
}`;
}

/**
 * 3. Compute HiddenOut[H] = markov_head.hidden_out.weight @ Latent[R] (+ optional bias).
 *    Dispatched (ceil(H / 64), 1, 1), @workgroup_size(64). Storage: 4.
 */
const MARKOV_HIDDEN_OUT_WGSL = /* wgsl */ `
struct HoParams { hidden: u32, rank: u32, addBias: u32, _p1: u32 }
@group(0) @binding(0) var<uniform> p: HoParams;
@group(0) @binding(1) var<storage, read> W: array<u32>;
@group(0) @binding(2) var<storage, read> Bias: array<u32>;
@group(0) @binding(3) var<storage, read> Latent: array<f32>;
@group(0) @binding(4) var<storage, read_write> Out: array<f32>;
${BF16_UNPACK_WGSL}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let h = gid.x;
	if (h >= p.hidden) { return; }
	let rPairs = p.rank >> 1u;
	let row = h * rPairs;
	var acc = select(0.0, read_bf16(Bias[h >> 1u], (h & 1u) != 0u), p.addBias != 0u);
	for (var pr = 0u; pr < rPairs; pr++) {
		let w = W[row + pr];
		acc += unpack_bf16_lo(w) * Latent[pr * 2u] + unpack_bf16_hi(w) * Latent[pr * 2u + 1u];
	}
	Out[h] = acc;
}`;

/**
 * 3b. Add hidden_out.bias to all B draft hidden vectors in parallel:
 *       BaseHidden[b, h] = DraftHidden[b+1, h] + HiddenOutBias[h]
 *     Dispatched (ceil(H / 64), B, 1). Storage: 3.
 */
const MARKOV_ADD_BIAS_BATCH_WGSL = /* wgsl */ `
struct AddBiasParams { hidden: u32, B: u32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<uniform> p: AddBiasParams;
@group(0) @binding(1) var<storage, read> DraftHidden: array<f32>;
@group(0) @binding(2) var<storage, read> Bias: array<u32>;
@group(0) @binding(3) var<storage, read_write> BaseHidden: array<f32>;
${BF16_UNPACK_WGSL}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let h = gid.x;
	let b = gid.y;
	if (h >= p.hidden || b >= p.B) { return; }
	let bias = read_bf16(Bias[h >> 1u], (h & 1u) != 0u);
	BaseHidden[b * p.hidden + h] = DraftHidden[(b + 1u) * p.hidden + h] + bias;
}`;

/**
 * 3c. Single-read batched BF16 unembed base-logit scan for ALL B <= 8 draft positions:
 *       BaseLogits[b * vocabStride + v] = dot(Unembed[v], BaseHidden[b])
 *     Streams the 926 MB BF16 unembed matrix ONCE per draft block instead of B times.
 *     Dispatched (ceil(validVocab / 4), 1, 1), @workgroup_size(32, 4, 1). Storage: 3.
 */
export function batchedUnembedBaseWGSL(useSubgroups = true): string {
	const wgBody = `	let v = wgX * 4u + sg;
	let valid = v < p.validVocab;
	let vc = min(v, p.validVocab - 1u);
	let cols4 = p.hidden >> 2u;
	let uBase = vc * cols4;
	let redBase = sg * 32u;
	var acc = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
	for (var c = lane; c < cols4; c += 32u) {
		let u4 = unpack4_bf16(Unembed[uBase + c]);
		for (var b = 0u; b < p.B; b++) {
			acc[b] += dot(u4, BaseHidden[b * cols4 + c]);
		}
	}
	for (var b = 0u; b < p.B; b++) {
		let s = wgSum32(redBase, lane, acc[b]);
		if (lane == 0u && valid) {
			BaseLogits[b * p.vocabStride + v] = s;
		}
	}`;

	if (!useSubgroups) {
		return /* wgsl */ `struct BatchUnembedParams { validVocab: u32, vocabStride: u32, hidden: u32, B: u32 }
@group(0) @binding(0) var<uniform> p: BatchUnembedParams;
@group(0) @binding(1) var<storage, read> Unembed: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> BaseHidden: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> BaseLogits: array<f32>;

var<workgroup> shRed: array<f32, 128>;
${RUNTIME_WG_SUM_32_WGSL}

fn unpack4_bf16(w: vec2<u32>) -> vec4<f32> {
	return vec4<f32>(
		bitcast<f32>(w.x << 16u), bitcast<f32>(w.x & 0xffff0000u),
		bitcast<f32>(w.y << 16u), bitcast<f32>(w.y & 0xffff0000u),
	);
}

@compute @workgroup_size(32, 4, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let wgX = wg.x;
	let lane = lid.x;
	let sg = lid.y;
${wgBody}
}`;
	}

	return /* wgsl */ `enable subgroups;
requires subgroup_id;
struct BatchUnembedParams { validVocab: u32, vocabStride: u32, hidden: u32, B: u32 }
@group(0) @binding(0) var<uniform> p: BatchUnembedParams;
@group(0) @binding(1) var<storage, read> Unembed: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> BaseHidden: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> BaseLogits: array<f32>;

var<workgroup> shRed: array<f32, 128>;
${RUNTIME_WG_SUM_32_WGSL}

fn unpack4_bf16(w: vec2<u32>) -> vec4<f32> {
	return vec4<f32>(
		bitcast<f32>(w.x << 16u), bitcast<f32>(w.x & 0xffff0000u),
		bitcast<f32>(w.y << 16u), bitcast<f32>(w.y & 0xffff0000u),
	);
}

fn run_batched_unembed_wg(wgX: u32, lane: u32, sg: u32) {
${wgBody}
}

@compute @workgroup_size(32, 4, 1)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_invocation_id) sgLane: u32,
	@builtin(subgroup_id) sgId: u32,
	@builtin(subgroup_size) sgSize: u32,
	@builtin(num_subgroups) sgCount: u32,
) {
	if (sgSize != 32u || sgCount != 4u) {
		run_batched_unembed_wg(wg.x, lid.x, lid.y);
		return;
	}
	let lane = sgLane;
	let sg = sgId;
	let v = wg.x * 4u + sg;
	let valid = v < p.validVocab;
	let vc = min(v, p.validVocab - 1u);
	let cols4 = p.hidden >> 2u;
	let uBase = vc * cols4;
	var acc = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
	for (var c = lane; c < cols4; c += 32u) {
		let u4 = unpack4_bf16(Unembed[uBase + c]);
		for (var b = 0u; b < p.B; b++) {
			acc[b] += dot(u4, BaseHidden[b * cols4 + c]);
		}
	}
	for (var b = 0u; b < p.B; b++) {
		let s = subgroupAdd(acc[b]);
		if (lane == 0u && valid) {
			BaseLogits[b * p.vocabStride + v] = s;
		}
	}
}`;
}

/**
 * 3d. 4096-candidate screened Markov fold of the hidden_out delta:
 *       logit[c] = softcap(CandBase[c] + dot(Unembed[v], HoDelta))
 *     Reads only 4096 rows (~21 MB) per step instead of 201024 rows (926 MB), reducing per-step
 *     Markov DRAM traffic by 44x. Emits 1 packed (val, id) per 4-candidate workgroup.
 *     Dispatched (ceil(numCand / 4), 1, 1), @workgroup_size(32, 4, 1). Storage: 7.
 */
export function screenedFoldPlusHoWGSL(useSubgroups = true): string {
	const header = useSubgroups ? "enable subgroups;\nrequires subgroup_id;\n" : "";
	const sgParams = useSubgroups
		? `,
	@builtin(subgroup_invocation_id) sgLane: u32,
	@builtin(subgroup_id) sgId: u32,
	@builtin(subgroup_size) sgSize: u32,
	@builtin(num_subgroups) sgCount: u32`
		: "";
	const laneMap = useSubgroups
		? `	let fullSubgroups = sgSize == 32u && sgCount == 4u;
	let lane = select(lid.x, sgLane, fullSubgroups);
	let sg = select(lid.y, sgId, fullSubgroups);`
		: `	let lane = lid.x;
	let sg = lid.y;`;
	const reduceDelta = useSubgroups
		? `	var delta: f32;
	if (fullSubgroups) {
		delta = subgroupAdd(acc);
	} else {
		delta = wgSum32(sg * 32u, lane, acc);
	}`
		: `	let delta = wgSum32(sg * 32u, lane, acc);`;

	return /* wgsl */ `${header}struct FoldHoParams { numCand: u32, hidden: u32, rank: u32, _p0: u32, softcap: f32, _p1: u32, _p2: u32, _p3: u32 }
@group(0) @binding(0) var<uniform> p: FoldHoParams;
@group(0) @binding(1) var<storage, read> Unembed: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> HoDelta: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> CandBase: array<f32>;
@group(0) @binding(6) var<storage, read> CandIdx: array<u32>;
@group(0) @binding(7) var<storage, read_write> BlockBest: array<vec2<u32>>;
${BF16_UNPACK_WGSL}

fn unpack4_bf16(w: vec2<u32>) -> vec4<f32> {
	return vec4<f32>(
		bitcast<f32>(w.x << 16u), bitcast<f32>(w.x & 0xffff0000u),
		bitcast<f32>(w.y << 16u), bitcast<f32>(w.y & 0xffff0000u),
	);
}

var<workgroup> shRed: array<f32, 128>;
var<workgroup> shVal: array<f32, 4>;
var<workgroup> shId: array<u32, 4>;
${RUNTIME_WG_SUM_32_WGSL}

@compute @workgroup_size(32, 4, 1)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>${sgParams}
) {
${laneMap}
	let c = wg.x * 4u + sg;
	let valid = c < p.numCand;
	let cc = min(c, p.numCand - 1u);
	let v = CandIdx[cc];
	let cols4 = p.hidden >> 2u;
	let uBase = v * cols4;
	var acc = 0.0;
	for (var k = lane; k < cols4; k += 32u) {
		acc += dot(unpack4_bf16(Unembed[uBase + k]), HoDelta[k]);
	}
${reduceDelta}
	if (lane == 0u) {
		var logit = -3.4028234e38;
		if (valid) {
			let raw = CandBase[cc] + delta;
			logit = select(raw, p.softcap * tanh(clamp(raw / p.softcap, -20.0, 20.0)), p.softcap > 0.0);
		}
		shVal[sg] = logit;
		shId[sg] = select(0xffffffffu, v, valid);
	}
	workgroupBarrier();
	if (sg == 0u && lane == 0u) {
		var bv = shVal[0];
		var bi = shId[0];
		for (var i = 1u; i < 4u; i++) {
			let tv = shVal[i];
			let ti = shId[i];
			if (tv > bv || (tv == bv && ti < bi)) { bv = tv; bi = ti; }
		}
		BlockBest[wg.x] = vec2<u32>(bitcast<u32>(bv), bi);
	}
}`;
}

/** 3e. Single-WG argmax over packed BlockBest[numBlocks] -> PrevToken[0] & OutTokens[stepIdx]. Storage: 3. */
const FINAL_ARGMAX_PACKED_WGSL = /* wgsl */ `
struct FinPackedParams { stepIdx: u32, numBlocks: u32, restBase: u32, _p1: u32 }
@group(0) @binding(0) var<uniform> p: FinPackedParams;
@group(0) @binding(1) var<storage, read> BlockBest: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> PrevToken: array<u32>;
@group(0) @binding(3) var<storage, read_write> OutTokens: array<u32>;

var<workgroup> shV: array<f32, 128>;
var<workgroup> shI: array<u32, 128>;

fn packedBetter(tv: f32, ti: u32, bv: f32, bi: u32) -> bool {
	let tiInvalid = ti == 0xffffffffu;
	let biInvalid = bi == 0xffffffffu;
	return (!tiInvalid && biInvalid) || (tiInvalid == biInvalid && (tv > bv || (tv == bv && ti < bi)));
}

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
	let tid = lid.x;
	var negativeInfinityBits = 0xff800000u;
	var bv = bitcast<f32>(negativeInfinityBits);
	var bi = 0xffffffffu;
	for (var i = tid; i < p.numBlocks; i += 128u) {
		let entry = BlockBest[i];
		let tv = bitcast<f32>(entry.x);
		let ti = entry.y;
		if (packedBetter(tv, ti, bv, bi)) { bv = tv; bi = ti; }
	}
	shV[tid] = bv;
	shI[tid] = bi;
	workgroupBarrier();
	for (var s = 64u; s > 0u; s >>= 1u) {
		if (tid < s) {
			let v1 = shV[tid + s];
			let i1 = shI[tid + s];
			if (packedBetter(v1, i1, shV[tid], shI[tid])) { shV[tid] = v1; shI[tid] = i1; }
		}
		workgroupBarrier();
	}
	let top = shV[0];
	let id = shI[0];
	workgroupBarrier();
	// Softmax weight of the other blocks' best candidates relative to the pick: near 0 when the drafter is sure.
	var rest = 0.0;
	for (var i = tid; i < p.numBlocks; i += 128u) {
		let entry = BlockBest[i];
		if (entry.y != 0xffffffffu && entry.y != id) { rest += exp(bitcast<f32>(entry.x) - top); }
	}
	shV[tid] = rest;
	workgroupBarrier();
	for (var s = 64u; s > 0u; s >>= 1u) {
		if (tid < s) { shV[tid] += shV[tid + s]; }
		workgroupBarrier();
	}
	if (tid == 0u) {
		// The high bit orders padding after real IDs on equal scores. Keep the unwritten sentinel.
		let token = select(id & 0x7fffffffu, id, id == 0xffffffffu);
		PrevToken[0] = token;
		OutTokens[p.stepIdx] = token;
		OutTokens[p.restBase + p.stepIdx] = bitcast<u32>(shV[0]);
	}
}`;

/**
 * 4. Compute exact unembed + markov_w1 logits for small/parity vocab OR base logits for full vocab:
 *      BaseLogit[v] = dot(Unembed[v], BaseVec[H])
 *      FullLogit[v] = softcap(dot(Unembed[v], BaseVec[H]) + dot(MarkovW1[v], Latent[R]))
 *    Dispatched (ceil(validVocab / 4), 1, 1), @workgroup_size(32, 4, 1). Storage: 5.
 */
export function markovVocabLogitsWGSL(useSubgroups = true): string {
	const wgBody = `	let v = wgX * 4u + sg;
	let valid = v < p.validVocab;
	let vc = min(v, p.validVocab - 1u);
	let cols4 = p.hidden >> 2u;
	let uBase = vc * cols4;
	var acc = 0.0;
	for (var c = lane; c < cols4; c += 32u) {
		acc += dot(unpack4_bf16(Unembed[uBase + c]), BaseVec[c]);
	}
	var sum = wgSum32(sg * 32u, lane, acc);
	if (p.softcap > 0.0) {
		sum = p.softcap * tanh(clamp(sum / p.softcap, -20.0, 20.0));
	}
	if (lane == 0u && valid) {
		Logits[v] = sum;
	}`;

	if (!useSubgroups) {
		return /* wgsl */ `struct VocabParams { validVocab: u32, hidden: u32, rank: u32, flags: u32, softcap: f32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> p: VocabParams;
@group(0) @binding(1) var<storage, read> Unembed: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> BaseVec: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> Logits: array<f32>;
${BF16_UNPACK_WGSL}

var<workgroup> shRed: array<f32, 128>;
${RUNTIME_WG_SUM_32_WGSL}

fn unpack4_bf16(w: vec2<u32>) -> vec4<f32> {
	return vec4<f32>(
		bitcast<f32>(w.x << 16u), bitcast<f32>(w.x & 0xffff0000u),
		bitcast<f32>(w.y << 16u), bitcast<f32>(w.y & 0xffff0000u),
	);
}

@compute @workgroup_size(32, 4, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let wgX = wg.x;
	let lane = lid.x;
	let sg = lid.y;
${wgBody}
}`;
	}

	return /* wgsl */ `enable subgroups;
requires subgroup_id;
struct VocabParams { validVocab: u32, hidden: u32, rank: u32, flags: u32, softcap: f32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> p: VocabParams;
@group(0) @binding(1) var<storage, read> Unembed: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> BaseVec: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> Logits: array<f32>;
${BF16_UNPACK_WGSL}

var<workgroup> shRed: array<f32, 128>;
${RUNTIME_WG_SUM_32_WGSL}

fn unpack4_bf16(w: vec2<u32>) -> vec4<f32> {
	return vec4<f32>(
		bitcast<f32>(w.x << 16u), bitcast<f32>(w.x & 0xffff0000u),
		bitcast<f32>(w.y << 16u), bitcast<f32>(w.y & 0xffff0000u),
	);
}

fn run_markov_vocab_logits_wg(wgX: u32, lane: u32, sg: u32) {
${wgBody}
}

@compute @workgroup_size(32, 4, 1)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_invocation_id) sgLane: u32,
	@builtin(subgroup_id) sgId: u32,
	@builtin(subgroup_size) sgSize: u32,
	@builtin(num_subgroups) sgCount: u32,
) {
	if (sgSize != 32u || sgCount != 4u) {
		run_markov_vocab_logits_wg(wg.x, lid.x, lid.y);
		return;
	}
	let lane = sgLane;
	let sg = sgId;
	let v = wg.x * 4u + sg;
	let valid = v < p.validVocab;
	let vc = min(v, p.validVocab - 1u);
	let cols4 = p.hidden >> 2u;
	let uBase = vc * cols4;
	var acc = 0.0;
	for (var c = lane; c < cols4; c += 32u) {
		acc += dot(unpack4_bf16(Unembed[uBase + c]), BaseVec[c]);
	}
	var sum = subgroupAdd(acc);
	if (p.softcap > 0.0) {
		sum = p.softcap * tanh(clamp(sum / p.softcap, -20.0, 20.0));
	}
	if (lane == 0u && valid) {
		Logits[v] = sum;
	}
}`;
}

/** 5. Single-WG argmax for small vocab (`<= 4096`) writing PrevToken[0] & OutTokens[stepIdx]. Storage: 3. */
const SMALL_VOCAB_ARGMAX_WGSL = /* wgsl */ `
struct ArgParams { validVocab: u32, stepIdx: u32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<uniform> p: ArgParams;
@group(0) @binding(1) var<storage, read> Logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> PrevToken: array<u32>;
@group(0) @binding(3) var<storage, read_write> OutTokens: array<u32>;

var<workgroup> shV: array<f32, 128>;
var<workgroup> shI: array<u32, 128>;

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
	let tid = lid.x;
	var negativeInfinityBits = 0xff800000u;
	var bv = bitcast<f32>(negativeInfinityBits);
	var bi = 0xffffffffu;
	for (var i = tid; i < p.validVocab; i += 128u) {
		let v = Logits[i];
		if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
	}
	shV[tid] = bv;
	shI[tid] = bi;
	workgroupBarrier();
	for (var s = 64u; s > 0u; s >>= 1u) {
		if (tid < s) {
			let v1 = shV[tid + s];
			let i1 = shI[tid + s];
			if (v1 > shV[tid] || (v1 == shV[tid] && i1 < shI[tid])) { shV[tid] = v1; shI[tid] = i1; }
		}
		workgroupBarrier();
	}
	if (tid == 0u) {
		PrevToken[0] = shI[0];
		OutTokens[p.stepIdx] = shI[0];
	}
}`;

/** 6. Combine DraftHidden[stepIdx+1, H] + HiddenOut[H] -> BaseVec[H]. Storage: 3. */
const MARKOV_ADD_HIDDEN_WGSL = /* wgsl */ `
struct AddHParams { hidden: u32, stepIdx: u32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<uniform> p: AddHParams;
@group(0) @binding(1) var<storage, read> DraftHidden: array<f32>;
@group(0) @binding(2) var<storage, read> HiddenOut: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let i = gid.x;
	if (i >= p.hidden) { return; }
	Out[i] = DraftHidden[(p.stepIdx + 1u) * p.hidden + i] + HiddenOut[i];
}`;

// ---------------------------------------------------------------------------
// Exact CPU Reference (`InklingDFlareCpuReference`)
// ---------------------------------------------------------------------------

function referenceF32BlockMatmul(
	wF32: Float32Array,
	x: Float32Array,
	rows: number,
	cols: number,
	B: number,
	addTo?: Float32Array,
): Float32Array {
	const out = addTo ? new Float32Array(addTo) : new Float32Array(B * rows);
	for (let b = 0; b < B; b++) {
		const xBase = b * cols;
		const yBase = b * rows;
		for (let r = 0; r < rows; r++) {
			const wBase = r * cols;
			let acc = 0;
			for (let c = 0; c < cols; c++) acc += wF32[wBase + c]! * x[xBase + c]!;
			out[yBase + r] = (addTo ? out[yBase + r]! : 0) + acc;
		}
	}
	return out;
}

export class InklingDFlareCpuReference {
	readonly config: InklingMtpConfig;
	readonly maxGlobalPositions: number;
	readonly drafterFormat: InklingDrafterFormat;
	readonly draftKvFormat: InklingDraftKvFormat;
	private readonly fuseAlpha: Float32Array;
	private readonly embedF32: Float32Array;
	private readonly unembedF32: Float32Array;
	private readonly maskEmbedF32: Float32Array;
	private readonly finalNormU32: Uint32Array;
	private readonly fRnnNormU32: Uint32Array;
	private readonly hiddenOutF32: Float32Array;
	private readonly hiddenOutBiasF32: Float32Array;
	private readonly markovW1F32: Float32Array;
	private readonly rnnProjF32: Float32Array;
	private readonly rnnBiasF32: Float32Array;
	private readonly layers: {
		isSliding: boolean;
		dflareNorm: Uint32Array;
		inNorm: Uint32Array;
		postNorm: Uint32Array;
		qProj: Uint32Array;
		kProj: Uint32Array;
		vProj: Uint32Array;
		oProj: Uint32Array;
		kProjCtx: Uint32Array;
		vProjCtx: Uint32Array;
		qNorm: Uint32Array;
		kNorm: Uint32Array;
		kNormCtx: Uint32Array;
		gateProj: Uint32Array;
		upProj: Uint32Array;
		downProj: Uint32Array;
		q4F32?: {
			qProj: Float32Array;
			kProj: Float32Array;
			vProj: Float32Array;
			oProj: Float32Array;
			kProjCtx: Float32Array;
			vProjCtx: Float32Array;
			gateProj: Float32Array;
			upProj: Float32Array;
			downProj: Float32Array;
		};
	}[];
	private kCaches: Float32Array[] = [];
	private vCaches: Float32Array[] = [];
	private lastTaps: Float32Array;
	private ctxLen = 0;

	constructor(
		mtpBytes: Uint8Array,
		embedWeightBytes: Uint8Array,
		unembedWeightBytes: Uint8Array,
		cfg: InklingMtpConfig,
		maxGlobalPositions = 64,
		opts: { drafterFormat?: InklingDrafterFormat; draftKvFormat?: InklingDraftKvFormat } = {},
	) {
		this.config = cfg;
		this.maxGlobalPositions = maxGlobalPositions;
		this.drafterFormat = resolveDrafterFormat(opts.drafterFormat);
		this.draftKvFormat = resolveDraftKvFormat(opts.draftKvFormat);
		if (this.draftKvFormat === "q4" && cfg.headDim !== HEAD_DIM) throw new RangeError("Q4 draft KV requires headDim 128");
		const H = cfg.hiddenSize;
		const I = cfg.intermediateSize;
		const qDim = cfg.numHeads * cfg.headDim;
		const kvDim = cfg.numKvHeads * cfg.headDim;
		const header = parseSafetensorsBuffer(mtpBytes);
		const getBytes = (name: string) => {
			const e = header.tensors.get(name);
			if (!e) throw new RangeError(`Missing MTP tensor ${name}`);
			return mtpBytes.subarray(e.fileOffset, e.fileOffset + e.byteLength);
		};
		const toQ4F32 = (u32: Uint32Array, rows: number, cols: number) =>
			dequantizeQ4G64Cpu(quantizeBf16ToQ4G64Cpu(u32, rows, cols));
		this.fuseAlpha = computeFuseAlpha(decodeBf16ToF32(getBytes("fuse_weight")), cfg.numLayers + 1, cfg.numTaps);
		this.embedF32 = decodeBf16ToF32(embedWeightBytes);
		this.unembedF32 =
			this.drafterFormat === "q4"
				? toQ4F32(bf16BytesToU32(unembedWeightBytes), cfg.vocabSize, H)
				: decodeBf16ToF32(unembedWeightBytes);
		this.maskEmbedF32 = decodeBf16ToF32(getBytes("mask_embed"));
		this.finalNormU32 = bf16BytesToU32(getBytes("norm.weight"));
		this.fRnnNormU32 = bf16BytesToU32(getBytes("markov_head.dflare_norm.weight"));
		this.hiddenOutF32 = decodeBf16ToF32(getBytes("markov_head.hidden_out.weight"));
		this.hiddenOutBiasF32 = decodeBf16ToF32(getBytes("markov_head.hidden_out.bias"));
		this.markovW1F32 = decodeBf16ToF32(getBytes("markov_head.markov_w1.weight"));
		this.rnnProjF32 = decodeBf16ToF32(getBytes("markov_head.rnn_proj.weight"));
		this.rnnBiasF32 = decodeBf16ToF32(getBytes("markov_head.rnn_proj.bias"));

		this.layers = [];
		for (let l = 0; l < cfg.numLayers; l++) {
			const p = `layers.${l}`;
			const qProj = bf16BytesToU32(getBytes(`${p}.self_attn.q_proj.weight`));
			const kProj = bf16BytesToU32(getBytes(`${p}.self_attn.k_proj.weight`));
			const vProj = bf16BytesToU32(getBytes(`${p}.self_attn.v_proj.weight`));
			const oProj = bf16BytesToU32(getBytes(`${p}.self_attn.o_proj.weight`));
			const kProjCtx = bf16BytesToU32(getBytes(`${p}.self_attn.k_proj_ctx.weight`));
			const vProjCtx = bf16BytesToU32(getBytes(`${p}.self_attn.v_proj_ctx.weight`));
			const gateProj = bf16BytesToU32(getBytes(`${p}.mlp.gate_proj.weight`));
			const upProj = bf16BytesToU32(getBytes(`${p}.mlp.up_proj.weight`));
			const downProj = bf16BytesToU32(getBytes(`${p}.mlp.down_proj.weight`));
			this.layers.push({
				isSliding: cfg.localLayerIds.includes(l),
				dflareNorm: bf16BytesToU32(getBytes(`${p}.dflare_norm.weight`)),
				inNorm: bf16BytesToU32(getBytes(`${p}.input_layernorm.weight`)),
				postNorm: bf16BytesToU32(getBytes(`${p}.post_attention_layernorm.weight`)),
				qProj,
				kProj,
				vProj,
				oProj,
				kProjCtx,
				vProjCtx,
				qNorm: bf16BytesToU32(getBytes(`${p}.self_attn.q_norm.weight`)),
				kNorm: bf16BytesToU32(getBytes(`${p}.self_attn.k_norm.weight`)),
				kNormCtx: bf16BytesToU32(getBytes(`${p}.self_attn.k_norm_ctx.weight`)),
				gateProj,
				upProj,
				downProj,
				q4F32:
					this.drafterFormat === "q4"
						? {
								qProj: toQ4F32(qProj, qDim, H),
								kProj: toQ4F32(kProj, kvDim, H),
								vProj: toQ4F32(vProj, kvDim, H),
								oProj: toQ4F32(oProj, H, qDim),
								kProjCtx: toQ4F32(kProjCtx, kvDim, H),
								vProjCtx: toQ4F32(vProjCtx, kvDim, H),
								gateProj: toQ4F32(gateProj, I, H),
								upProj: toQ4F32(upProj, I, H),
								downProj: toQ4F32(downProj, H, I),
							}
						: undefined,
			});
		}
		this.lastTaps = new Float32Array(cfg.numTaps * cfg.hiddenSize);
		this.reset();
	}

	reset(): void {
		const cfg = this.config;
		const kvDim = cfg.numKvHeads * cfg.headDim;
		this.ctxLen = 0;
		this.lastTaps.fill(0);
		this.kCaches = this.layers.map((ly) => new Float32Array((ly.isSliding ? cfg.slidingWindowSize : this.maxGlobalPositions) * kvDim));
		this.vCaches = this.layers.map((ly) => new Float32Array((ly.isSliding ? cfg.slidingWindowSize : this.maxGlobalPositions) * kvDim));
	}

	/** Commit `count` accepted target positions' 4-tap stacks (`taps4`: `[count, 4, H]`). */
	commitContextTaps(taps4: Float32Array, count: number): void {
		const cfg = this.config;
		const H = cfg.hiddenSize;
		const kvDim = cfg.numKvHeads * cfg.headDim;
		validateCommitRequest(cfg, this.maxGlobalPositions, this.ctxLen, taps4, count);
		const startPos = this.ctxLen;
		for (let l = 0; l < cfg.numLayers; l++) {
			const ly = this.layers[l]!;
			const feat = referenceMixRmsNorm(taps4, this.fuseAlpha, l, ly.dflareNorm, count, H, cfg.rmsEps);
			const kRaw = ly.q4F32
				? referenceF32BlockMatmul(ly.q4F32.kProjCtx, feat, kvDim, H, count)
				: referenceBf16BlockMatmul(ly.kProjCtx, feat, kvDim, H, count);
			const vRaw = ly.q4F32
				? referenceF32BlockMatmul(ly.q4F32.vProjCtx, feat, kvDim, H, count)
				: referenceBf16BlockMatmul(ly.vProjCtx, feat, kvDim, H, count);
			const kNorm = referenceHeadNormRope(kRaw, ly.kNormCtx, count, cfg.numKvHeads, startPos, cfg.rmsEps, cfg.ropeTheta);
			const q4Kv = !ly.isSliding && this.draftKvFormat === "q4";
			const kQ = q4Kv
				? dequantizeDFlareQ4KvCpu(quantizeDFlareQ4KvCpu(kNorm, count * cfg.numKvHeads), count * cfg.numKvHeads)
				: unpackF16Slot(packF16Slot(kNorm));
			const vQ = q4Kv
				? dequantizeDFlareQ4KvCpu(quantizeDFlareQ4KvCpu(vRaw, count * cfg.numKvHeads), count * cfg.numKvHeads)
				: unpackF16Slot(packF16Slot(vRaw));
			const ring = ly.isSliding ? cfg.slidingWindowSize : 0;
			for (let t = 0; t < count; t++) {
				const slot = ring > 0 ? (startPos + t) % ring : startPos + t;
				this.kCaches[l]!.set(kQ.subarray(t * kvDim, (t + 1) * kvDim), slot * kvDim);
				this.vCaches[l]!.set(vQ.subarray(t * kvDim, (t + 1) * kvDim), slot * kvDim);
			}
		}
		this.lastTaps.set(taps4.subarray((count - 1) * cfg.numTaps * H, count * cfg.numTaps * H));
		this.ctxLen += count;
	}

	/** Run 3-layer DFlare block + Recurrent Markov Head to draft `numDraft` tokens (`1..blockSize-1`). */
	draftBlock(anchorToken: number, numDraft: number): { draftTokens: number[]; draftHidden: Float32Array; firstStepLogits: Float32Array } {
		const cfg = this.config;
		const H = cfg.hiddenSize;
		const I = cfg.intermediateSize;
		const R = cfg.markovRank;
		const B = cfg.blockSize;
		validateDraftRequest(cfg, anchorToken, numDraft);
		const qDim = cfg.numHeads * cfg.headDim;
		const kvDim = cfg.numKvHeads * cfg.headDim;

		// Build initial block embeddings: row 0 = embed[anchorToken], rows 1..B-1 = mask_embed
		let h: Float32Array = new Float32Array(B * H);
		h.set(this.embedF32.subarray(anchorToken * H, (anchorToken + 1) * H), 0);
		for (let b = 1; b < B; b++) h.set(this.maskEmbedF32, b * H);

		for (let l = 0; l < cfg.numLayers; l++) {
			const ly = this.layers[l]!;
			const x1 = referenceRmsNormBlock(h, ly.inNorm, B, H, cfg.rmsEps);
			const q = referenceHeadNormRope(
				ly.q4F32
					? referenceF32BlockMatmul(ly.q4F32.qProj, x1, qDim, H, B)
					: referenceBf16BlockMatmul(ly.qProj, x1, qDim, H, B),
				ly.qNorm,
				B,
				cfg.numHeads,
				this.ctxLen,
				cfg.rmsEps,
				cfg.ropeTheta,
			);
			const k = referenceHeadNormRope(
				ly.q4F32
					? referenceF32BlockMatmul(ly.q4F32.kProj, x1, kvDim, H, B)
					: referenceBf16BlockMatmul(ly.kProj, x1, kvDim, H, B),
				ly.kNorm,
				B,
				cfg.numKvHeads,
				this.ctxLen,
				cfg.rmsEps,
				cfg.ropeTheta,
			);
			const v = ly.q4F32
				? referenceF32BlockMatmul(ly.q4F32.vProj, x1, kvDim, H, B)
				: referenceBf16BlockMatmul(ly.vProj, x1, kvDim, H, B);
			const ring = ly.isSliding ? cfg.slidingWindowSize : 0;
			const win = ly.isSliding ? cfg.slidingWindowSize : 0;
			const attnOut = referenceDFlareBlockAttn(
				q,
				k,
				v,
				this.kCaches[l]!,
				this.vCaches[l]!,
				B,
				cfg.numHeads,
				cfg.numKvHeads,
				this.ctxLen,
				this.ctxLen,
				win,
				ring,
			);
			h = ly.q4F32
				? referenceF32BlockMatmul(ly.q4F32.oProj, attnOut, H, qDim, B, h)
				: referenceBf16BlockMatmul(ly.oProj, attnOut, H, qDim, B, h);
			const x2 = referenceRmsNormBlock(h, ly.postNorm, B, H, cfg.rmsEps);
			const g = ly.q4F32
				? referenceF32BlockMatmul(ly.q4F32.gateProj, x2, I, H, B)
				: referenceBf16BlockMatmul(ly.gateProj, x2, I, H, B);
			const u = ly.q4F32
				? referenceF32BlockMatmul(ly.q4F32.upProj, x2, I, H, B)
				: referenceBf16BlockMatmul(ly.upProj, x2, I, H, B);
			h = ly.q4F32
				? referenceF32BlockMatmul(ly.q4F32.downProj, referenceSwiGlu(g, u), H, I, B, h)
				: referenceBf16BlockMatmul(ly.downProj, referenceSwiGlu(g, u), H, I, B, h);
		}
		// The trained block includes the anchor. Only following rows predict proposals.
		const draftHidden = referenceRmsNormBlock(h, this.finalNormU32, B, H, cfg.rmsEps).slice(H, (numDraft + 1) * H);
		const fRnn = referenceMixRmsNorm(this.lastTaps, this.fuseAlpha, cfg.numLayers, this.fRnnNormU32, 1, H, cfg.rmsEps);

		// Recurrent Markov Head
		const state = new Float32Array(R);
		const inCols = 2 * R + 2 * H;
		let prevTok = anchorToken;
		const draftTokens: number[] = [];
		let firstStepLogits = new Float32Array(cfg.unpaddedVocabSize);

		for (let b = 0; b < numDraft; b++) {
			const inp = new Float64Array(inCols);
			for (let i = 0; i < R; i++) {
				inp[i] = state[i]!;
				inp[R + i] = this.markovW1F32[prevTok * R + i]!;
			}
			for (let i = 0; i < H; i++) {
				inp[2 * R + i] = draftHidden[b * H + i]!;
				inp[2 * R + H + i] = fRnn[i]!;
			}
			const raw = new Float64Array(3 * R);
			for (let r = 0; r < 3 * R; r++) {
				let acc = this.rnnBiasF32[r]!;
				const row = r * inCols;
				for (let c = 0; c < inCols; c++) acc += this.rnnProjF32[row + c]! * inp[c]!;
				raw[r] = acc;
			}
			const latent = new Float32Array(R);
			for (let i = 0; i < R; i++) {
				const g = 1 / (1 + Math.exp(-Math.max(-40, Math.min(40, raw[i]!))));
				const cand = Math.tanh(Math.max(-20, Math.min(20, raw[R + i]!)));
				state[i] = g * state[i]! + (1 - g) * cand;
				latent[i] = Math.tanh(Math.max(-20, Math.min(20, raw[2 * R + i]!)));
			}
			const baseVec = new Float32Array(H);
			for (let i = 0; i < H; i++) {
				let acc = this.hiddenOutBiasF32[i]!;
				for (let r = 0; r < R; r++) acc += this.hiddenOutF32[i * R + r]! * latent[r]!;
				baseVec[i] = draftHidden[b * H + i]! + acc;
			}
			const logits = new Float32Array(cfg.unpaddedVocabSize);
			let bestV = -Infinity;
			let bestI = 0;
			for (let v = 0; v < cfg.unpaddedVocabSize; v++) {
				let acc = 0;
				const uRow = v * H;
				for (let i = 0; i < H; i++) acc += this.unembedF32[uRow + i]! * baseVec[i]!;
				if (cfg.logitSoftcap > 0) acc = cfg.logitSoftcap * Math.tanh(Math.max(-20, Math.min(20, acc / cfg.logitSoftcap)));
				logits[v] = acc;
				if (acc > bestV) {
					bestV = acc;
					bestI = v;
				}
			}
			if (b === 0) firstStepLogits = logits;
			draftTokens.push(bestI);
			prevTok = bestI;
		}
		return { draftTokens, draftHidden, firstStepLogits };
	}
}

/**
 * Where `InklingDFlareDrafter.encodeCommitFromGpu` reads a commit whose taps and committed-row count never leave the GPU.
 */
export interface GpuCommitSource {
	/** Per-tap f32 buffers with row r at byte `r * hiddenSize * 4` (rows `[0, numRows)` valid), keyed by the ids in `tapIds`. */
	tapBufs: ReadonlyMap<number, GPUBuffer>;
	/** Tap ids in the drafter's tap order (the target's `targetLayerIds`). */
	tapIds: readonly number[];
	/** Rows the producer wrote this step (the verify width K); the committed count is clamped to it on the GPU. */
	numRows: number;
	/** A u32 holding the committed row count (1..numRows), read on the GPU. `offset` is a byte offset (multiple of 4). */
	committed: { buffer: GPUBuffer; offset: number };
	/** Optional profiler timestamps around commit compute, excluding tap copies. */
	timestampWrites?: GPUComputePassTimestampWrites;
}

/**
 * Reads the GPU-held committed count `c` (clamped to `numRows`), writes the indirect dispatch args
 * `[kvHeads, c, 1]` for the context-KV write, and copies tap row `c - 1` into `LastTaps`.
 * Dispatched `(ceil(rowWords / 256), 1, 1)`.
 */
// One buffer holds a 16-byte Q4 projection uniform followed by KV dispatch arguments.
const GPU_COMMIT_KV_ARGS_OFFSET = 16;
const GPU_COMMIT_PREP_WGSL = /* wgsl */ `
struct GpuCommitPrepParams {
	numRows: u32, rowWords: u32, kvHeads: u32, committedWord: u32,
	kvDim: u32, hiddenSize: u32, _pad0: u32, _pad1: u32,
}
@group(0) @binding(0) var<uniform> p: GpuCommitPrepParams;
@group(0) @binding(1) var<storage, read> Committed: array<u32>;
@group(0) @binding(2) var<storage, read> Taps: array<f32>;
@group(0) @binding(3) var<storage, read_write> LastTaps: array<f32>;
@group(0) @binding(4) var<storage, read_write> CommitArgs: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let c = min(Committed[p.committedWord], p.numRows);
	let i = gid.x;
	if (i == 0u) {
		CommitArgs[0] = p.kvDim;
		CommitArgs[1] = p.hiddenSize;
		CommitArgs[2] = c;
		CommitArgs[3] = 0u;
		CommitArgs[4] = p.kvHeads;
		CommitArgs[5] = c;
		CommitArgs[6] = 1u;
	}
	if (c > 0u && i < p.rowWords) { LastTaps[i] = Taps[(c - 1u) * p.rowWords + i]; }
}`;

function validateCommitRequest(cfg: InklingMtpConfig, capacity: number, ctx: number, taps: Float32Array, count: number): void {
	if (!Number.isInteger(count) || count < 1 || count > cfg.blockSize) throw new RangeError("Commit count must be an integer in 1..blockSize");
	if (ctx + count > capacity) throw new RangeError("Commit exceeds global context capacity");
	const n = count * cfg.numTaps * cfg.hiddenSize;
	if (taps.length < n) throw new RangeError("Insufficient context taps");
	for (let i = 0; i < n; i++) if (!Number.isFinite(taps[i])) throw new RangeError("Context taps must be finite");
}

/** `draftVocab`: SCREEN_TOTAL..unpaddedVocabSize-1 unique in-range ids. */
function validateDraftVocab(ids: Uint32Array, unpaddedVocab: number): void {
	if (!(ids instanceof Uint32Array)) throw new RangeError("draftVocab must be a Uint32Array");
	if (ids.length < SCREEN_TOTAL || ids.length >= unpaddedVocab) {
		throw new RangeError(`draftVocab must hold ${SCREEN_TOTAL}..${unpaddedVocab - 1} ids`);
	}
	const seen = new Uint8Array(unpaddedVocab);
	for (const id of ids) {
		if (id >= unpaddedVocab) throw new RangeError(`draftVocab id ${id} is outside the vocabulary`);
		if (seen[id]) throw new RangeError(`draftVocab id ${id} is repeated`);
		seen[id] = 1;
	}
}

/**
 * Copy `rows` rows of `words` u32 each: Dst[r] = Src[Ids[r]]. Dispatched (ceil(words / 64), min(rows, 65535),
 * ceil(rows / 65535)); row r = y + 65535 * z. Storage: 3.
 */
const GATHER_ROWS_WGSL = /* wgsl */ `
struct GatherParams { rows: u32, words: u32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<uniform> p: GatherParams;
@group(0) @binding(1) var<storage, read> Src: array<u32>;
@group(0) @binding(2) var<storage, read> Ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> Dst: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let w = gid.x;
	let r = gid.y + 65535u * gid.z;
	if (w >= p.words || r >= p.rows) { return; }
	Dst[r * p.words + w] = Src[Ids[r] * p.words + w];
}`;

/** Map screened candidates from subset rows to vocabulary ids in place: Cand[i] = Ids[Cand[i]] for i < count. */
const MAP_CANDIDATE_IDS_WGSL = /* wgsl */ `
struct MapParams { count: u32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> p: MapParams;
@group(0) @binding(1) var<storage, read> Ids: array<u32>;
@group(0) @binding(2) var<storage, read_write> Cand: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	if (gid.x < p.count) {
		let row = Cand[gid.x];
		// Preserve the padding flag while carrying a safe fallback token for an empty screen.
		let valid = row < arrayLength(&Ids);
		let token = Ids[select(0u, row, valid)];
		Cand[gid.x] = token | select(0x80000000u, 0u, valid);
	}
}`;

function snapshotDraftVocab(opts: InklingDFlareDrafterOptions, cfg: InklingMtpConfig, format: InklingDrafterFormat, allowPacked = false): InklingDFlareDrafterOptions {
	const { usePackedDraftVocab, ...ordinary } = opts;
	if (usePackedDraftVocab !== undefined && typeof usePackedDraftVocab !== "boolean") throw new RangeError("usePackedDraftVocab must be a boolean");
	if (usePackedDraftVocab && !allowPacked) throw new RangeError("usePackedDraftVocab requires fromPack");
	if (usePackedDraftVocab && opts.draftVocab !== undefined) throw new RangeError("Choose draftVocab or usePackedDraftVocab");
	const ids = opts.draftVocab;
	if (ids === undefined && !usePackedDraftVocab) return ordinary;
	if (format !== "q4" || opts.useFastQ4Drafter === false || cfg.markovRank !== MTP_MARKOV_RANK) {
		throw new RangeError("draftVocab needs the fast Q4 screened drafter");
	}
	if (ids === undefined) return ordinary;
	if (!(ids instanceof Uint32Array) || ids.length < SCREEN_TOTAL || ids.length >= cfg.unpaddedVocabSize) {
		validateDraftVocab(ids, cfg.unpaddedVocabSize);
	}
	const draftVocab = Uint32Array.from(ids);
	validateDraftVocab(draftVocab, cfg.unpaddedVocabSize);
	return { ...ordinary, draftVocab };
}

/** The pack's SHA-256 pinned `files.draftVocab` ids, validated against the vocabulary (also used by the DFlash 2 drafter). */
export async function readPackedDraftVocab(pack: { readonly manifest: { readonly files?: PackManifest["files"] }; readObject: OpenPack["readObject"] }, cfg: Pick<InklingMtpConfig, "unpaddedVocabSize">, signal?: AbortSignal): Promise<Uint32Array> {
	signal?.throwIfAborted();
	const entry = pack.manifest.files?.draftVocab;
	if (!entry) throw new RangeError("Pack does not contain files.draftVocab");
	const { bytes: expectedBytes, sha256 } = entry;
	const maxBytes = Math.min((cfg.unpaddedVocabSize - 1) * 4, 4 * 1024 * 1024);
	if (!Number.isSafeInteger(cfg.unpaddedVocabSize) || cfg.unpaddedVocabSize <= SCREEN_TOTAL ||
		!Number.isSafeInteger(expectedBytes) || expectedBytes < SCREEN_TOTAL * 4 || expectedBytes > maxBytes || expectedBytes % 4 !== 0 ||
		typeof sha256 !== "string" || !/^[a-f0-9]{64}$/i.test(sha256)) {
		throw new RangeError("Pack draftVocab must be a bounded SHA-256 pinned u32le asset");
	}
	const raw = await awaitWithAbort(pack.readObject("draftVocab", signal ? { signal } : undefined), signal);
	signal?.throwIfAborted();
	if (!(raw instanceof Uint8Array) || raw.byteLength !== expectedBytes) throw new RangeError("Pack draftVocab byte length mismatch");
	const owned = new Uint8Array(raw.byteLength);
	owned.set(raw);
	const hash = new Uint8Array(await awaitWithAbort(crypto.subtle.digest("SHA-256", owned), signal));
	signal?.throwIfAborted();
	const actual = Array.from(hash, (b) => b.toString(16).padStart(2, "0")).join("");
	if (actual !== sha256.toLowerCase()) throw new RangeError("Pack draftVocab SHA-256 mismatch");
	const ids = new Uint32Array(owned.byteLength / 4), view = new DataView(owned.buffer);
	for (let i = 0; i < ids.length; i++) ids[i] = view.getUint32(i * 4, true);
	validateDraftVocab(ids, cfg.unpaddedVocabSize);
	return ids;
}

function validateDraftRequest(cfg: InklingMtpConfig, anchorToken: number, numDraft: number): void {
	if (!Number.isInteger(numDraft) || numDraft < 1 || numDraft >= cfg.blockSize)
		throw new RangeError(`numDraft must be in 1..${cfg.blockSize - 1}`);
	if (!Number.isInteger(anchorToken) || anchorToken < 0 || anchorToken >= cfg.unpaddedVocabSize)
		throw new RangeError("anchorToken is outside the vocabulary");
}

// ---------------------------------------------------------------------------
// Runnable WebGPU `InklingDFlareDrafter` Class
// ---------------------------------------------------------------------------

interface BakedLayerDraftBgs {
	readonly inNormBg: GPUBindGroup;
	readonly qBg: GPUBindGroup;
	readonly kBg: GPUBindGroup;
	readonly vBg: GPUBindGroup;
	readonly qkRopeBg: GPUBindGroup;
	readonly attn1Bg: GPUBindGroup;
	readonly attnPartialBg: GPUBindGroup;
	readonly attnCombineBg: GPUBindGroup;
	/** Grouped split-K partial (one workgroup per kv head + chunk), or null when unsupported. */
	readonly attnGroupedBg: GPUBindGroup | null;
	readonly oBg: GPUBindGroup;
	readonly postNormBg: GPUBindGroup;
	readonly gateBg: GPUBindGroup;
	readonly upBg: GPUBindGroup;
	readonly swiBg: GPUBindGroup;
	readonly downBg: GPUBindGroup;
}

interface BakedNumDraftBgs {
	readonly ctxBg: GPUBindGroup;
	readonly addBiasBg: GPUBindGroup | null;
	readonly batchUnembedPipe: GPUComputePipeline | null;
	readonly batchUnembedBg: GPUBindGroup | null;
}

interface BakedCommitLayerBgs {
	readonly mixBg: GPUBindGroup;
	readonly kCtxBg: GPUBindGroup;
	readonly vCtxBg: GPUBindGroup;
	readonly wrBg: GPUBindGroup;
}

export class InklingDFlareDrafter {
	readonly device: GPUDevice;
	readonly config: InklingMtpConfig;
	readonly maxGlobalPositions: number;
	readonly drafterFormat: InklingDrafterFormat;
	readonly draftKvFormat: InklingDraftKvFormat;
	readonly streamStats: SafetensorsStreamStats | null;
	/** Mutable toggle for zero-reload 1-engine ABBA comparisons (default `true`). */
	useFastQ4Drafter: boolean;
	/** True when the fixed-B L32_R2 Q4 block matmul uses pure 32-lane `subgroupAdd` (0 B shRed). */
	readonly usesFastQ4Subgroups32: boolean;
	/** True when hoisted 2D ChunkTopK uses 32-lane `subgroupMax`/`subgroupMin` SRAM reduction. */
	readonly usesFastChunkTopKSubgroups: boolean;
	/** Bytes of drafter-owned BF16 source banks freed after GPU Q4 quantization (never counts borrowed buffers). */
	releasedSourceBytes = 0;
	private readonly hasTimestampQuery: boolean;
	private readonly useScreenedVocab: boolean;
	private destroyed = false;
	private busy = false;
	private importInFlight = false;
	private activeExports = 0;
	private retiredPendingExportBuffers: GPUBuffer[] = [];
	/** Per-call uniforms of already-submitted legacy `gpuOnly` drafts/commits, destroyed at the next drafter call. */
	private deferredUniforms: GPUBuffer[] = [];
	/** Per-call uniforms of an unsubmitted legacy `encodeDraftBlock`, kept alive across `encodeCommitFromGpu` in the same batch. */
	private pendingDraftUniforms: GPUBuffer[] = [];
	/** Rows of a GPU-sourced commit encoded by `encodeCommitFromGpu` and awaiting `advanceContext` (0 = none). */
	private pendingGpuCommitRows = 0;
	private readonly gpuCommitPrepPipe: GPUComputePipeline;
	private readonly gpuCommitIndirectBuf: GPUBuffer;
	private ctxLen = 0;
	private stateSnapshots: InklingStateSnapshots | null = null;
	private readonly uAlign: number;
	private readonly ropeInvFreq: Float64Array;
	private readonly prevTokStaging = new Uint32Array(1);
	private readonly draftCosSinStaging: Float32Array;
	private readonly commitCosSinStaging: Float32Array;
	private readonly draftDynUniformBuf: GPUBuffer;
	private readonly draftDynStaging: Uint8Array;
	private readonly commitDynUniformBuf: GPUBuffer;
	private wideCommitUpload?: { data: ArrayBuffer; buffer: GPUBuffer };
	private readonly commitDynStaging: Uint8Array;
	private readonly staticUniformBuf: GPUBuffer;
	private readonly staticCommitMixSlices: BufferSlice[][];
	private readonly staticCommitMatSlices: BufferSlice[];
	private readonly staticCtxSlices: BufferSlice[];
	private readonly staticAddBiasSlices: BufferSlice[];
	private readonly staticBatchUnembedSlices: BufferSlice[];
	private readonly commitDynPrepSlice: BufferSlice;
	private readonly commitDynWrSlices: BufferSlice[];
	private readonly bakedBuildEmbedBg: GPUBindGroup;
	private readonly bakedLayerBgs: BakedLayerDraftBgs[];
	private readonly bakedFinalNormBg: GPUBindGroup;
	private readonly bakedFRnnMixBg: GPUBindGroup;
	private readonly bakedHoBgScreened: GPUBindGroup;
	private readonly bakedHoBgExact: GPUBindGroup;
	private readonly bakedVocabBg: GPUBindGroup;
	private readonly bakedChunkTopK2DBg: GPUBindGroup | null;
	private readonly bakedStepBgs: GPUBindGroup[];
	private readonly bakedFoldBgs: GPUBindGroup[];
	/** Entries of `bakedFoldBgs`, so the sampled fold binds the same buffers. */
	private readonly foldEntries: [number, GPUBuffer | BufferSlice][][] = [];
	/** See `setSampling`. */
	private sampling: InklingSampling | null = null;
	private samplingEpoch = 0;
	/** Sampled fold with one params slice per draft step, built on the first sampled turn. */
	private sampledFold: { pipe: GPUComputePipeline; params: GPUBuffer; stage: ArrayBuffer; bgs: GPUBindGroup[] } | null = null;
	private readonly bakedFinBgs: GPUBindGroup[];
	private readonly bakedAddHBgs: GPUBindGroup[];
	private readonly bakedArgBgs: GPUBindGroup[];
	private readonly bakedNumDraftCache = new Map<number, BakedNumDraftBgs>();
	private readonly bakedCommitCache = new Map<string, BakedCommitLayerBgs[]>();
	private cachedGpuCommitPrep: { cBuf: GPUBuffer; bg: GPUBindGroup } | null = null;
	private readonly q4BlockMatmulFixedBPipe: GPUComputePipeline | null;
	private readonly q4BlockMatmulAddFixedBPipe: GPUComputePipeline | null;
	private readonly chunkTopKFastPipe: GPUComputePipeline | null;
	private readonly commitCosSinBuf: GPUBuffer;

	private readonly bankBuffers: GPUBuffer[];
	private readonly releasableSourceBufs: GPUBuffer[];
	private readonly releasedBankBuffers = new Set<GPUBuffer>();
	private readonly ownedBuffers: GPUBuffer[] = [];
	private readonly fuseAlphaBuf: GPUBuffer;
	private readonly embedWeight: BufferSlice;
	private readonly unembedWeight: BufferSlice | null;
	private readonly unembedQ4: Q4MatrixSlice | null;
	private readonly maskEmbed: BufferSlice;
	private readonly finalNorm: BufferSlice;
	private readonly fRnnNorm: BufferSlice;
	private readonly hiddenOutW: BufferSlice;
	private readonly hiddenOutBias: BufferSlice;
	private readonly markovW1: BufferSlice;
	private readonly rnnProjW: BufferSlice;
	private readonly rnnProjBias: BufferSlice;
	private readonly layers: DFlareLayerWeights[];

	private readonly dflarePipes: DFlareDrafterPipelines;
	private readonly q4KvPipes: DFlareContextKvQ4Pipelines | null;
	/**
	 * Block attention partial with one workgroup per (kv head, chunk) whose block-position subgroups each load a
	 * context K/V row once for all query heads sharing that kv head (subgroups of exactly 32 lanes only), in its
	 * tiled form unless `tiledBlockAttention` is false; null falls back to one workgroup per (head, block position).
	 */
	private readonly blockAttnGroupedPipe: GPUComputePipeline | null;
	private readonly blockAttnGroupedQ4Pipe: GPUComputePipeline | null;
	/** Chunks the partial attention buffers hold per (head, block position). */
	private readonly maxAttnChunks: number;
	/** Positions currently allocated in each global-layer context KV cache (grows up to maxGlobalPositions). */
	private allocatedGlobalPositions: number;
	private globalGrowth: Promise<void> | null = null;
	private resetEpoch = 0;
	/** Use the grouped draft attention when it is available; can be toggled between drafts (see `groupedBlockAttention`). */
	useGroupedBlockAttention: boolean;
	private readonly q4Pipes: Q4DrafterPipelines | null;
	private readonly q4VocabLogitsPipe: GPUComputePipeline | null;
	private readonly markovCtxPipe: GPUComputePipeline;
	private readonly markovStepPipe: GPUComputePipeline;
	private readonly markovHiddenOutPipe: GPUComputePipeline;
	private readonly markovAddHiddenPipe: GPUComputePipeline;
	private readonly markovAddBiasBatchPipe: GPUComputePipeline | null;
	private readonly batchedUnembedBasePipe: GPUComputePipeline | null;
	private readonly vocabLogitsPipe: GPUComputePipeline;
	private readonly smallArgmaxPipe: GPUComputePipeline;
	private readonly chunkTopKPipe: GPUComputePipeline | null;
	private readonly screenedFoldPipe: GPUComputePipeline | null;
	private readonly finalArgmaxPipe: GPUComputePipeline | null;
	private readonly vocabStrideF32: number;

	// Persistent 3-layer DFlare context KV caches + last committed target 4-tap stack
	private readonly kCtxBufs: GPUBuffer[];
	private readonly vCtxBufs: GPUBuffer[];
	private readonly lastTapsBuf: GPUBuffer;
	private readonly tapsUploadBuf: GPUBuffer;

	// Scratch buffers
	private readonly ctxFeatBuf: GPUBuffer;
	private readonly kCtxRawBuf: GPUBuffer;
	private readonly vCtxRawBuf: GPUBuffer;
	private readonly hBuf: GPUBuffer;
	private readonly xNormBuf: GPUBuffer;
	private readonly vBlkBuf: GPUBuffer;
	private readonly qBlkBuf: GPUBuffer;
	private readonly kBlkBuf: GPUBuffer;
	private partOutBuf: GPUBuffer;
	private partLseBuf: GPUBuffer;
	private readonly cosSinBuf: GPUBuffer;
	private readonly attnOutBuf: GPUBuffer;
	private readonly mlpGateBuf: GPUBuffer;
	private readonly mlpUpBuf: GPUBuffer;
	private readonly mlpActBuf: GPUBuffer;
	private readonly draftHiddenBuf: GPUBuffer;
	private readonly fRnnBuf: GPUBuffer;
	private readonly markovCtxBuf: GPUBuffer;
	private readonly markovStateBuf: GPUBuffer;
	private readonly markovLatentBuf: GPUBuffer;
	private readonly markovHoBuf: GPUBuffer;
	private readonly markovBaseVecBuf: GPUBuffer;
	private readonly baseHiddenBatchBuf: GPUBuffer | null;
	private readonly prevTokBuf: GPUBuffer;
	private readonly outTokBuf: GPUBuffer;
	private readonly outTokReadBuf: GPUBuffer;
	private readonly logitsBuf: GPUBuffer;
	private readonly candIdxBuf: GPUBuffer | null;
	/** Rows the draft's base logits and candidate screening cover: `draftVocab.length`, or the whole vocabulary. */
	private readonly baseVocab: number;
	private readonly baseStrideF32: number;
	/** Unembed rows for the draft's base logits: a gathered copy of the `draftVocab` rows, or the full unembed. */
	private readonly baseUnembedQ4: Q4MatrixSlice | null;
	/** `draftVocab` on the GPU (subset row -> vocabulary id), or null for the whole vocabulary. */
	private readonly draftVocabMapBuf: GPUBuffer | null;
	private readonly candMapPipe: GPUComputePipeline | null;
	/** Per numDraft: maps the screened candidates (subset rows) to vocabulary ids in place. */
	private readonly candMapBgs: GPUBindGroup[];
	private readonly candBaseBuf: GPUBuffer | null;
	private readonly blockBestBuf: GPUBuffer | null;
	private readonly tsQuerySet: GPUQuerySet | null = null;
	private readonly tsResolveBuf: GPUBuffer | null;
	private readonly tsReadBuf: GPUBuffer | null;

	private constructor(
		device: GPUDevice,
		cfg: InklingMtpConfig,
		bankBuffers: GPUBuffer[],
		resolveSlice: (name: string) => BufferSlice,
		fuseWeightBytes: Uint8Array,
		embedWeight: BufferSlice,
		unembedWeight: BufferSlice | InklingDrafterQ4Binding,
		opts: InklingDFlareDrafterOptions,
		streamStats: SafetensorsStreamStats | null,
		releasableSourceBufs: GPUBuffer[] = [],
		preQuantizedQ4: { byName: Map<string, Q4MatrixSlice>; ownedBuffers: GPUBuffer[] } | null = null,
	) {
		if (!device.features.has("subgroups")) throw new Error("InklingDFlareDrafter requires WebGPU subgroups");
		this.device = device;
		this.config = cfg;
		this.drafterFormat = resolveDrafterFormat(opts.drafterFormat);
		this.draftKvFormat = resolveDraftKvFormat(opts.draftKvFormat);
		if (this.draftKvFormat === "q4" && cfg.headDim !== HEAD_DIM) throw new RangeError("Q4 draft KV requires headDim 128");
		if (preQuantizedQ4) {
			if (this.drafterFormat !== "q4") {
				throw new RangeError("Pre-quantized MTP pack weights require drafterFormat: 'q4'");
			}
		}
		this.maxGlobalPositions = opts.maxGlobalPositions ?? 256;
		if (!Number.isSafeInteger(this.maxGlobalPositions) || this.maxGlobalPositions < 1) throw new RangeError("maxGlobalPositions must be a positive integer");
		this.allocatedGlobalPositions = opts.initialGlobalPositions ?? this.maxGlobalPositions;
		if (!Number.isSafeInteger(this.allocatedGlobalPositions) || this.allocatedGlobalPositions < 1 || this.allocatedGlobalPositions > this.maxGlobalPositions) {
			throw new RangeError("initialGlobalPositions must be a positive integer no greater than maxGlobalPositions");
		}
		this.streamStats = streamStats;
		this.hasTimestampQuery = device.features.has("timestamp-query");
		this.useScreenedVocab = cfg.unpaddedVocabSize > SCREEN_TOTAL && cfg.markovRank === MTP_MARKOV_RANK;
		this.useFastQ4Drafter = opts.useFastQ4Drafter ?? true;
		this.uAlign = Math.max(256, device.limits.minUniformBufferOffsetAlignment);
		this.ropeInvFreq = new Float64Array(HEAD_DIM / 2);
		for (let i = 0; i < HEAD_DIM / 2; i++) {
			this.ropeInvFreq[i] = 1.0 / Math.pow(cfg.ropeTheta, (2 * i) / HEAD_DIM);
		}
		this.draftCosSinStaging = new Float32Array(cfg.blockSize * HEAD_DIM);
		this.commitCosSinStaging = new Float32Array(cfg.blockSize * HEAD_DIM);
		this.bankBuffers = bankBuffers;
		this.releasableSourceBufs = releasableSourceBufs;

		const H = cfg.hiddenSize;
		const I = cfg.intermediateSize;
		const R = cfg.markovRank;
		const B = cfg.blockSize;
		const qDim = cfg.numHeads * cfg.headDim;
		const kvDim = cfg.numKvHeads * cfg.headDim;

		if (this.drafterFormat === "q4") {
			validateDenseShape(qDim, H);
			validateDenseShape(kvDim, H);
			validateDenseShape(H, qDim);
			validateDenseShape(I, H);
			validateDenseShape(H, I);
			validateDenseShape(cfg.vocabSize, H);
		} else if ("format" in unembedWeight) {
			throw new RangeError("Borrowed Q4_G64 unembed binding requires drafterFormat: 'q4'");
		}

		const mkBuf = (size: number, usage: GPUBufferUsageFlags) => {
			const b = device.createBuffer({ size: Math.max(4, alignUp4(size)), usage });
			this.ownedBuffers.push(b);
			return b;
		};
		const upBuf = (data: ArrayBufferView, usage: GPUBufferUsageFlags) => {
			const ab = toOwnedArrayBuffer(data);
			const b = mkBuf(ab.byteLength, usage | GPUBufferUsage.COPY_DST);
			device.queue.writeBuffer(b, 0, ab);
			return b;
		};

		try {
			this.fuseAlphaBuf = upBuf(
				computeFuseAlpha(decodeBf16ToF32(fuseWeightBytes), cfg.numLayers + 1, cfg.numTaps),
				GPUBufferUsage.STORAGE,
			);
			this.embedWeight = embedWeight;
			this.unembedWeight = "format" in unembedWeight ? null : unembedWeight;
			this.maskEmbed = resolveSlice("mask_embed");
			this.finalNorm = resolveSlice("norm.weight");
			this.fRnnNorm = resolveSlice("markov_head.dflare_norm.weight");
			this.hiddenOutW = resolveSlice("markov_head.hidden_out.weight");
			this.hiddenOutBias = resolveSlice("markov_head.hidden_out.bias");
			this.markovW1 = resolveSlice("markov_head.markov_w1.weight");
			this.rnnProjW = resolveSlice("markov_head.rnn_proj.weight");
			this.rnnProjBias = resolveSlice("markov_head.rnn_proj.bias");

			const placeholderBuf = preQuantizedQ4 ? mkBuf(4, GPUBufferUsage.STORAGE) : null;
			const resolveLayerProj = (name: string): BufferSlice =>
				placeholderBuf ? { buffer: placeholderBuf, offset: 0, size: 4 } : resolveSlice(name);

			this.layers = [];
			for (let l = 0; l < cfg.numLayers; l++) {
				const p = `layers.${l}`;
				this.layers.push({
					isSliding: cfg.localLayerIds.includes(l),
					dflareNorm: resolveSlice(`${p}.dflare_norm.weight`),
					inputNorm: resolveSlice(`${p}.input_layernorm.weight`),
					postNorm: resolveSlice(`${p}.post_attention_layernorm.weight`),
					qProj: resolveLayerProj(`${p}.self_attn.q_proj.weight`),
					kProj: resolveLayerProj(`${p}.self_attn.k_proj.weight`),
					vProj: resolveLayerProj(`${p}.self_attn.v_proj.weight`),
					oProj: resolveLayerProj(`${p}.self_attn.o_proj.weight`),
					kProjCtx: resolveLayerProj(`${p}.self_attn.k_proj_ctx.weight`),
					vProjCtx: resolveLayerProj(`${p}.self_attn.v_proj_ctx.weight`),
					qNorm: resolveSlice(`${p}.self_attn.q_norm.weight`),
					kNorm: resolveSlice(`${p}.self_attn.k_norm.weight`),
					kNormCtx: resolveSlice(`${p}.self_attn.k_norm_ctx.weight`),
					gateProj: resolveLayerProj(`${p}.mlp.gate_proj.weight`),
					upProj: resolveLayerProj(`${p}.mlp.up_proj.weight`),
					downProj: resolveLayerProj(`${p}.mlp.down_proj.weight`),
				});
			}

			const mkPipe = (label: string, code: string) =>
				device.createComputePipeline({
					label,
					layout: "auto",
					compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
				});
			this.dflarePipes = createDFlareDrafterPipelines(device);
			this.q4KvPipes = this.draftKvFormat === "q4" ? createDFlareContextKvQ4Pipelines(device) : null;
			this.gpuCommitPrepPipe = mkPipe("dflare_gpu_commit_prep", GPU_COMMIT_PREP_WGSL);
			this.gpuCommitIndirectBuf = mkBuf(32, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.UNIFORM);
			const usesExactSg32 = dflareRuntimeSubgroups32Enabled(device, opts.forceWorkgroupFallback === true);
			if (this.drafterFormat === "q4") {
				this.q4Pipes = createQ4DrafterPipelines(device, { forceWorkgroupFallback: opts.forceWorkgroupFallback });
				this.usesFastQ4Subgroups32 = this.q4Pipes.usesSubgroups32;
				this.q4BlockMatmulFixedBPipe = this.q4Pipes.getBlockMatmulFixedB(B, false);
				this.q4BlockMatmulAddFixedBPipe = this.q4Pipes.getBlockMatmulFixedB(B, true);
				this.q4VocabLogitsPipe = mkPipe(
					`dflare_q4_vocab_logits_${usesExactSg32 ? "sg32" : "wg"}`,
					q4MatvecWGSL("softcap", usesExactSg32, DENSE_QUANT_DEFAULT_Q4_ROWS_PER_SG),
				);
				if (preQuantizedQ4 && "format" in unembedWeight) {
					const reqQ4 = (name: string): Q4MatrixSlice => {
						const q = preQuantizedQ4.byName.get(name);
						if (!q) throw new RangeError(`Pre-quantized MTP pack missing Q4 tensor ${name}`);
						return q;
					};
					for (let l = 0; l < this.layers.length; l++) {
						const ly = this.layers[l]!;
						const p = `layers.${l}`;
						ly.q4 = {
							qProj: reqQ4(`${p}.self_attn.q_proj.weight`),
							kProj: reqQ4(`${p}.self_attn.k_proj.weight`),
							vProj: reqQ4(`${p}.self_attn.v_proj.weight`),
							oProj: reqQ4(`${p}.self_attn.o_proj.weight`),
							kProjCtx: reqQ4(`${p}.self_attn.k_proj_ctx.weight`),
							vProjCtx: reqQ4(`${p}.self_attn.v_proj_ctx.weight`),
							gateProj: reqQ4(`${p}.mlp.gate_proj.weight`),
							upProj: reqQ4(`${p}.mlp.up_proj.weight`),
							downProj: reqQ4(`${p}.mlp.down_proj.weight`),
						};
					}
					this.unembedQ4 = { lo4: unembedWeight.lo4, meta: unembedWeight.meta };
				} else {
					const quantPipe = mkPipe("dflare_quantize_bf16_to_q4", QUANTIZE_BF16_TO_Q4_G64_WGSL);
					const bufIds = new Map<GPUBuffer, number>();
					const dedup = new Map<string, Q4MatrixSlice>();
					const enc = device.createCommandEncoder({ label: "dspark_load" });
					const pass = enc.beginComputePass();
					pass.setPipeline(quantPipe);
					const quantizeSlice = (src: BufferSlice, rows: number, cols: number): Q4MatrixSlice => {
						let bid = bufIds.get(src.buffer);
						if (bid === undefined) {
							bid = bufIds.size;
							bufIds.set(src.buffer, bid);
						}
						const key = `${bid}:${src.offset}:${src.size}:${rows}x${cols}`;
						const cached = dedup.get(key);
						if (cached) return cached;
						const sizes = denseQuantBufferSizes("q4", rows, cols);
						const lo4Buf = mkBuf(sizes.lo4Bytes, GPUBufferUsage.STORAGE);
						const metaBuf = mkBuf(sizes.metaBytes, GPUBufferUsage.STORAGE);
						const uBuf = upBuf(new Uint32Array(denseQuantizeParams(rows, cols)), GPUBufferUsage.UNIFORM);
						const bg = device.createBindGroup({
							layout: quantPipe.getBindGroupLayout(0),
							entries: [
								{ binding: 0, resource: { buffer: uBuf } },
								{ binding: 1, resource: { buffer: src.buffer, offset: src.offset, size: src.size } },
								{ binding: 2, resource: { buffer: lo4Buf } },
								{ binding: 3, resource: { buffer: metaBuf } },
							],
						});
						const [gx, gy, gz] = denseQuantizeDispatch(rows, cols);
						pass.setBindGroup(0, bg);
						pass.dispatchWorkgroups(gx, gy, gz);
						const res: Q4MatrixSlice = {
							lo4: { buffer: lo4Buf, offset: 0, size: sizes.lo4Bytes },
							meta: { buffer: metaBuf, offset: 0, size: sizes.metaBytes },
						};
						dedup.set(key, res);
						return res;
					};
					if (preQuantizedQ4) {
						const reqQ4 = (name: string): Q4MatrixSlice => {
							const q = preQuantizedQ4.byName.get(name);
							if (!q) throw new RangeError(`Pre-quantized MTP pack missing Q4 tensor ${name}`);
							return q;
						};
						for (let l = 0; l < this.layers.length; l++) {
							const ly = this.layers[l]!;
							const p = `layers.${l}`;
							ly.q4 = {
								qProj: reqQ4(`${p}.self_attn.q_proj.weight`),
								kProj: reqQ4(`${p}.self_attn.k_proj.weight`),
								vProj: reqQ4(`${p}.self_attn.v_proj.weight`),
								oProj: reqQ4(`${p}.self_attn.o_proj.weight`),
								kProjCtx: reqQ4(`${p}.self_attn.k_proj_ctx.weight`),
								vProjCtx: reqQ4(`${p}.self_attn.v_proj_ctx.weight`),
								gateProj: reqQ4(`${p}.mlp.gate_proj.weight`),
								upProj: reqQ4(`${p}.mlp.up_proj.weight`),
								downProj: reqQ4(`${p}.mlp.down_proj.weight`),
							};
						}
					} else {
						for (const ly of this.layers) {
							ly.q4 = {
								qProj: quantizeSlice(ly.qProj, qDim, H),
								kProj: quantizeSlice(ly.kProj, kvDim, H),
								vProj: quantizeSlice(ly.vProj, kvDim, H),
								oProj: quantizeSlice(ly.oProj, H, qDim),
								kProjCtx: quantizeSlice(ly.kProjCtx, kvDim, H),
								vProjCtx: quantizeSlice(ly.vProjCtx, kvDim, H),
								gateProj: quantizeSlice(ly.gateProj, I, H),
								upProj: quantizeSlice(ly.upProj, I, H),
								downProj: quantizeSlice(ly.downProj, H, I),
							};
						}
					}
					this.unembedQ4 =
						"format" in unembedWeight
							? { lo4: unembedWeight.lo4, meta: unembedWeight.meta }
							: quantizeSlice(unembedWeight, cfg.vocabSize, H);
					pass.end();
					device.queue.submit([enc.finish()]);
				}
			} else {
				this.q4Pipes = null;
				this.usesFastQ4Subgroups32 = false;
				this.q4BlockMatmulFixedBPipe = null;
				this.q4BlockMatmulAddFixedBPipe = null;
				this.q4VocabLogitsPipe = null;
				this.unembedQ4 = null;
			}
			this.markovCtxPipe = mkPipe(`dflare_markov_ctx_${usesExactSg32 ? "sg32" : "wg"}`, markovCtxPrecomputeWGSL(usesExactSg32));
			this.markovStepPipe = mkPipe(`dflare_markov_step_r${R}`, markovStepZeroRepackWGSL(R));
			this.markovHiddenOutPipe = mkPipe("dflare_markov_hidden_out", MARKOV_HIDDEN_OUT_WGSL);
			this.markovAddHiddenPipe = mkPipe("dflare_markov_add_hidden", MARKOV_ADD_HIDDEN_WGSL);
			this.markovAddBiasBatchPipe = this.useScreenedVocab ? mkPipe("dflare_add_bias_batch", MARKOV_ADD_BIAS_BATCH_WGSL) : null;
			this.batchedUnembedBasePipe = this.useScreenedVocab
				? mkPipe(`dflare_batched_unembed_base_${usesExactSg32 ? "sg32" : "wg"}`, batchedUnembedBaseWGSL(usesExactSg32))
				: null;
			this.vocabLogitsPipe = mkPipe(`dflare_vocab_logits_${usesExactSg32 ? "sg32" : "wg"}`, markovVocabLogitsWGSL(usesExactSg32));
			this.smallArgmaxPipe = mkPipe("dflare_small_argmax", SMALL_VOCAB_ARGMAX_WGSL);
			this.chunkTopKPipe = this.useScreenedVocab ? mkPipe("dflare_chunk_topk", dsparkChunkTopKWGSL(SCREEN_K, opts.draftVocab !== undefined)) : null;
			this.usesFastChunkTopKSubgroups = usesExactSg32;
			const attnGroup = cfg.numHeads / cfg.numKvHeads;
			const groupedAttnSupported = this.usesFastChunkTopKSubgroups && Number.isInteger(attnGroup) && attnGroup <= 8 && cfg.headDim === HEAD_DIM;
			const tiledAttn = opts.tiledBlockAttention !== false && device.limits.maxComputeWorkgroupStorageSize >= 16384;
			this.blockAttnGroupedPipe = groupedAttnSupported
				? tiledAttn
					? mkPipe(`dflare_block_attn_grouped_tiled_g${attnGroup}`, dflareBlockAttnGroupedTiledPartialWGSL(attnGroup, cfg.blockSize))
					: mkPipe(`dflare_block_attn_grouped_g${attnGroup}`, dflareBlockAttnGroupedPartialWGSL(attnGroup, cfg.blockSize))
				: null;
			this.blockAttnGroupedQ4Pipe = groupedAttnSupported && this.draftKvFormat === "q4"
				? tiledAttn
					? mkPipe(`dflare_block_attn_grouped_tiled_q4_g${attnGroup}`, dflareBlockAttnGroupedTiledPartialWGSL(attnGroup, cfg.blockSize, "q4"))
					: mkPipe(`dflare_block_attn_grouped_q4_g${attnGroup}`, dflareBlockAttnGroupedPartialWGSL(attnGroup, cfg.blockSize, "q4"))
				: null;
			this.useGroupedBlockAttention = this.blockAttnGroupedPipe !== null && opts.groupedBlockAttention !== false;
			const chunkWidth = Math.ceil(cfg.unpaddedVocabSize / SCREEN_CHUNKS);
			this.chunkTopKFastPipe =
				this.useScreenedVocab && chunkWidth <= SCREEN_FAST_MAX_CHUNK
					? mkPipe(
							`dflare_chunk_topk_fast_${this.usesFastChunkTopKSubgroups ? "sg32" : "wg64"}`,
							dsparkChunkTopKFastWGSL(SCREEN_K, this.usesFastChunkTopKSubgroups, opts.draftVocab !== undefined),
						)
					: null;
			this.screenedFoldPipe = this.useScreenedVocab
				? mkPipe(`dflare_screened_fold_ho_${usesExactSg32 ? "sg32" : "wg"}`, screenedFoldPlusHoWGSL(usesExactSg32))
				: null;
			this.finalArgmaxPipe = this.useScreenedVocab ? mkPipe("dflare_final_argmax_packed", FINAL_ARGMAX_PACKED_WGSL) : null;
			// 256-byte aligned vocab stride so per-step BaseLogits slices bind cleanly
			this.vocabStrideF32 = Math.ceil(cfg.unpaddedVocabSize / 64) * 64;
			const draftVocab = opts.draftVocab;
			if (draftVocab) {
				if (!this.useScreenedVocab || this.drafterFormat !== "q4" || !this.useFastQ4Drafter || !this.unembedQ4) {
					throw new RangeError("draftVocab needs the fast Q4 screened drafter");
				}
				validateDraftVocab(draftVocab, cfg.unpaddedVocabSize);
				// Keep the rows in vocabulary order: candidate screening keeps the best SCREEN_K of each chunk of rows, so a
				// frequency-ranked order would crowd the likeliest tokens into the first chunks and drop many of them.
				const ids = Uint32Array.from(draftVocab).sort();
				const S = ids.length;
				const lo4Words = H / 8;
				const metaWords = H / 64;
				this.draftVocabMapBuf = mkBuf(S * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
				device.queue.writeBuffer(this.draftVocabMapBuf, 0, ids);
				const lo4 = mkBuf(S * lo4Words * 4, GPUBufferUsage.STORAGE);
				const meta = mkBuf(S * metaWords * 4, GPUBufferUsage.STORAGE);
				const gatherPipe = mkPipe("dflare_gather_unembed_rows", GATHER_ROWS_WGSL);
				const enc = device.createCommandEncoder({ label: "dspark_load" });
				const pass = enc.beginComputePass();
				pass.setPipeline(gatherPipe);
				for (const [src, dst, words] of [[this.unembedQ4.lo4, lo4, lo4Words], [this.unembedQ4.meta, meta, metaWords]] as const) {
					const params = mkBuf(16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
					device.queue.writeBuffer(params, 0, new Uint32Array([S, words, 0, 0]));
					pass.setBindGroup(0, this.bg(gatherPipe, [[0, params], [1, src], [2, this.draftVocabMapBuf], [3, dst]]));
					pass.dispatchWorkgroups(Math.ceil(words / 64), Math.min(S, 65535), Math.ceil(S / 65535));
				}
				pass.end();
				device.queue.submit([enc.finish()]);
				this.baseVocab = S;
				this.baseUnembedQ4 = { lo4: { buffer: lo4, offset: 0, size: lo4.size }, meta: { buffer: meta, offset: 0, size: meta.size } };
				this.candMapPipe = mkPipe("dflare_map_draft_candidates", MAP_CANDIDATE_IDS_WGSL);
			} else {
				this.baseVocab = cfg.unpaddedVocabSize;
				this.baseUnembedQ4 = this.unembedQ4;
				this.draftVocabMapBuf = null;
				this.candMapPipe = null;
			}
			this.baseStrideF32 = Math.ceil(this.baseVocab / 64) * 64;

			// Sliding caches stay F16; global caches optionally use packed Q4 rows with inline metadata.
			const stateUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
			const ctxWordsPerRow = (ly: DFlareLayerWeights) =>
				ly.isSliding || this.draftKvFormat === "f16" ? HEAD_DIM / 2 : DFLARE_Q4_KV_WORDS_PER_ROW;
			this.kCtxBufs = this.layers.map((ly) => {
				const slots = ly.isSliding ? cfg.slidingWindowSize : this.allocatedGlobalPositions;
				return mkBuf(slots * cfg.numKvHeads * ctxWordsPerRow(ly) * 4, stateUsage);
			});
			this.vCtxBufs = this.layers.map((ly) => {
				const slots = ly.isSliding ? cfg.slidingWindowSize : this.allocatedGlobalPositions;
				return mkBuf(slots * cfg.numKvHeads * ctxWordsPerRow(ly) * 4, stateUsage);
			});

			this.lastTapsBuf = mkBuf(cfg.numTaps * H * 4, stateUsage);
			this.tapsUploadBuf = mkBuf(B * cfg.numTaps * H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
			this.ctxFeatBuf = mkBuf(B * H * 4, GPUBufferUsage.STORAGE);
			this.kCtxRawBuf = mkBuf(B * kvDim * 4, GPUBufferUsage.STORAGE);
			this.vCtxRawBuf = mkBuf(B * kvDim * 4, GPUBufferUsage.STORAGE);

			// The split-K chunk budget depends only on maxGlobalPositions, so a draft splits its context the same way
			// whatever is allocated (bit-identical drafts); the partial buffers hold what the allocation can use.
			this.maxAttnChunks = Math.ceil(Math.max(this.maxGlobalPositions, cfg.slidingWindowSize) / MTP_ATTN_CHUNK) + 1;
			const maxChunks = this.partChunkCapacity(this.allocatedGlobalPositions);
			this.hBuf = mkBuf(B * H * 4, GPUBufferUsage.STORAGE);
			this.xNormBuf = mkBuf(B * H * 4, GPUBufferUsage.STORAGE);
			this.vBlkBuf = mkBuf(B * kvDim * 4, GPUBufferUsage.STORAGE);
			this.qBlkBuf = mkBuf(B * qDim * 4, GPUBufferUsage.STORAGE);
			this.kBlkBuf = mkBuf(B * kvDim * 4, GPUBufferUsage.STORAGE);
			this.partOutBuf = mkBuf(B * cfg.numHeads * maxChunks * HEAD_DIM * 4, GPUBufferUsage.STORAGE);
			this.partLseBuf = mkBuf(B * cfg.numHeads * maxChunks * 2 * 4, GPUBufferUsage.STORAGE);
			this.cosSinBuf = mkBuf(B * HEAD_DIM * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
			this.commitCosSinBuf = mkBuf(B * HEAD_DIM * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
			this.attnOutBuf = mkBuf(B * qDim * 4, GPUBufferUsage.STORAGE);
			this.mlpGateBuf = mkBuf(B * I * 4, GPUBufferUsage.STORAGE);
			this.mlpUpBuf = mkBuf(B * I * 4, GPUBufferUsage.STORAGE);
			this.mlpActBuf = mkBuf(B * I * 4, GPUBufferUsage.STORAGE);
			this.draftHiddenBuf = mkBuf(B * H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
			this.fRnnBuf = mkBuf(H * 4, GPUBufferUsage.STORAGE);
			this.markovCtxBuf = mkBuf(B * 3 * R * 4, GPUBufferUsage.STORAGE);
			this.markovStateBuf = mkBuf(R * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
			this.markovLatentBuf = mkBuf(R * 4, GPUBufferUsage.STORAGE);
			this.markovHoBuf = mkBuf(H * 4, GPUBufferUsage.STORAGE);
			this.markovBaseVecBuf = mkBuf(H * 4, GPUBufferUsage.STORAGE);
			this.baseHiddenBatchBuf = this.useScreenedVocab ? mkBuf(B * H * 4, GPUBufferUsage.STORAGE) : null;
			this.prevTokBuf = mkBuf(4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
			// B drafted ids, then the B confidence words of the screened argmax.
			this.outTokBuf = mkBuf(2 * B * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
			this.outTokReadBuf = mkBuf(2 * B * 4, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
			this.logitsBuf = mkBuf(
				(this.useScreenedVocab ? B * this.baseStrideF32 : cfg.unpaddedVocabSize) * 4,
				GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
			);

			this.candIdxBuf = this.useScreenedVocab ? mkBuf(B * SCREEN_TOTAL * 4, GPUBufferUsage.STORAGE) : null;
			this.candBaseBuf = this.useScreenedVocab ? mkBuf(B * SCREEN_TOTAL * 4, GPUBufferUsage.STORAGE) : null;
			this.blockBestBuf = this.useScreenedVocab ? mkBuf(Math.ceil(SCREEN_TOTAL / 4) * 8, GPUBufferUsage.STORAGE) : null;

			// Pack all static uniforms into one slab and pre-allocate dynamic uniform slabs (0 allocs/step!)
			const uAlign = this.uAlign;
			this.draftDynUniformBuf = mkBuf((2 + cfg.numLayers) * uAlign, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
			this.draftDynStaging = new Uint8Array((2 + cfg.numLayers) * uAlign);
			this.commitDynUniformBuf = mkBuf((1 + cfg.numLayers) * uAlign, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
			this.commitDynStaging = new Uint8Array((1 + cfg.numLayers) * uAlign);
			this.commitDynPrepSlice = { buffer: this.commitDynUniformBuf, offset: 0, size: 32 };
			this.commitDynWrSlices = Array.from({ length: cfg.numLayers }, (_, l) => ({
				buffer: this.commitDynUniformBuf,
				offset: (1 + l) * uAlign,
				size: 32,
			}));

			const isQ4 = this.drafterFormat === "q4";
			const staticEntries: Array<{ offset: number; bytes: Uint8Array; size: number }> = [];
			const addStatic = (data: ArrayBuffer | ArrayBufferView): number => {
				const bytes =
					data instanceof ArrayBuffer
						? new Uint8Array(data)
						: new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
				const idx = staticEntries.length;
				const size = Math.max(16, alignUp4(bytes.byteLength));
				staticEntries.push({ offset: idx * uAlign, bytes, size });
				return idx;
			};

			const rmsIdx = addStatic(rmsBlockParams(B, H, cfg.rmsEps));
			const qMatIdx = addStatic(isQ4 ? q4BlockMatmulParams(qDim, H, B) : blockMatmulParams(qDim, H, B));
			const kvMatIdx = addStatic(isQ4 ? q4BlockMatmulParams(kvDim, H, B) : blockMatmulParams(kvDim, H, B));
			const oMatIdx = addStatic(isQ4 ? q4BlockMatmulParams(H, qDim, B) : blockMatmulParams(H, qDim, B));
			const upMatIdx = addStatic(isQ4 ? q4BlockMatmulParams(I, H, B) : blockMatmulParams(I, H, B));
			const dnMatIdx = addStatic(isQ4 ? q4BlockMatmulParams(H, I, B) : blockMatmulParams(H, I, B));
			const swiIdx = addStatic(new Uint32Array([B * I, 0, 0, 0]));
			const fRnnMixIdx = addStatic(mixRmsParams(1, H, cfg.numLayers, cfg.rmsEps));
			const hoScreenedIdx = addStatic(new Uint32Array([H, R, 0, 0]));
			const hoExactIdx = addStatic(new Uint32Array([H, R, 1, 0]));
			const topK2DIdx = addStatic(chunkTopKParams(this.baseVocab, this.baseStrideF32, SCREEN_CHUNKS, SCREEN_K));
			const foldHoIdx = addStatic(
				isQ4
					? q4ScreenedFoldParams(SCREEN_TOTAL, H, cfg.logitSoftcap)
					: (() => {
							const ab = new ArrayBuffer(32);
							new Uint32Array(ab, 0, 4).set([SCREEN_TOTAL, H, R, 0]);
							new Float32Array(ab, 16, 1)[0] = cfg.logitSoftcap;
							return ab;
						})(),
			);
			const vocabIdx = addStatic(
				isQ4
					? denseQuantMatvecParams(cfg.unpaddedVocabSize, H, { softcap: cfg.logitSoftcap })
					: (() => {
							const ab = new ArrayBuffer(32);
							new Uint32Array(ab, 0, 4).set([cfg.unpaddedVocabSize, H, R, 1]);
							new Float32Array(ab, 16, 1)[0] = cfg.logitSoftcap;
							return ab;
						})(),
			);
			const numFoldBlocks = isQ4 ? q4DrafterWorkgroups(SCREEN_TOTAL) : Math.ceil(SCREEN_TOTAL / 4);
			const stepIdxs: number[] = [];
			const finIdxs: number[] = [];
			const addHIdxs: number[] = [];
			const argIdxs: number[] = [];
			for (let b = 0; b < B; b++) {
				stepIdxs.push(addStatic(new Uint32Array([b, R, H, 0])));
				finIdxs.push(addStatic(new Uint32Array([b, numFoldBlocks, B, 0])));
				addHIdxs.push(addStatic(new Uint32Array([H, b, 0, 0])));
				argIdxs.push(addStatic(new Uint32Array([cfg.unpaddedVocabSize, b, 0, 0])));
			}
			const ctxIdxs: number[] = [-1];
			const addBiasIdxs: number[] = [-1];
			const batchUnembedIdxs: number[] = [-1];
			for (let nd = 1; nd < B; nd++) {
				ctxIdxs.push(addStatic(new Uint32Array([R, H, nd, 0])));
				addBiasIdxs.push(addStatic(new Uint32Array([H, nd, 0, 0])));
				batchUnembedIdxs.push(
					addStatic(
						isQ4
							? q4BatchedUnembedParams(this.baseVocab, this.baseStrideF32, H, nd)
							: new Uint32Array([this.baseVocab, this.baseStrideF32, H, nd]),
					),
				);
			}
			const candMapIdxs: number[] = [-1];
			for (let nd = 1; nd < B; nd++) candMapIdxs.push(this.candMapPipe ? addStatic(new Uint32Array([nd * SCREEN_TOTAL, 0, 0, 0])) : -1);
			const commitMatIdxs: number[] = [-1];
			for (let cnt = 1; cnt <= B; cnt++) {
				commitMatIdxs.push(addStatic(isQ4 ? q4BlockMatmulParams(kvDim, H, cnt) : blockMatmulParams(kvDim, H, cnt)));
			}
			const commitMixIdxs: number[][] = [];
			for (let l = 0; l < cfg.numLayers; l++) {
				const row: number[] = [-1];
				for (let cnt = 1; cnt <= B; cnt++) row.push(addStatic(mixRmsParams(cnt, H, l, cfg.rmsEps)));
				commitMixIdxs.push(row);
			}

			const slab = new Uint8Array(staticEntries.length * uAlign);
			for (const e of staticEntries) slab.set(e.bytes, e.offset);
			this.staticUniformBuf = mkBuf(slab.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
			device.queue.writeBuffer(this.staticUniformBuf, 0, slab);
			const sSlice = (idx: number): BufferSlice => {
				const e = staticEntries[idx]!;
				return { buffer: this.staticUniformBuf, offset: e.offset, size: e.size };
			};
			this.staticCtxSlices = ctxIdxs.map((idx) => (idx >= 0 ? sSlice(idx) : sSlice(0)));
			this.staticAddBiasSlices = addBiasIdxs.map((idx) => (idx >= 0 ? sSlice(idx) : sSlice(0)));
			this.staticBatchUnembedSlices = batchUnembedIdxs.map((idx) => (idx >= 0 ? sSlice(idx) : sSlice(0)));
			this.staticCommitMatSlices = commitMatIdxs.map((idx) => (idx >= 0 ? sSlice(idx) : sSlice(0)));
			this.staticCommitMixSlices = commitMixIdxs.map((row) => row.map((idx) => (idx >= 0 ? sSlice(idx) : sSlice(0))));

			// Bake all static draft bind groups once in constructor (zero createBindGroup calls per step!)
			const draftEmbSlice: BufferSlice = { buffer: this.draftDynUniformBuf, offset: 0, size: 16 };
			const draftQkRopeSlice: BufferSlice = { buffer: this.draftDynUniformBuf, offset: uAlign, size: 32 };
			const rmsSlice = sSlice(rmsIdx);
			const qMatSlice = sSlice(qMatIdx);
			const kvMatSlice = sSlice(kvMatIdx);
			const oMatSlice = sSlice(oMatIdx);
			const upMatSlice = sSlice(upMatIdx);
			const dnMatSlice = sSlice(dnMatIdx);
			const swiSlice = sSlice(swiIdx);

			this.bakedBuildEmbedBg = this.bg(this.dflarePipes.buildEmbed, [
				[0, draftEmbSlice],
				[1, this.embedWeight],
				[2, this.maskEmbed],
				[3, this.hBuf],
			]);
			this.bakedLayerBgs = this.layers.map((ly, l) => {
				const attnSlice: BufferSlice = { buffer: this.draftDynUniformBuf, offset: (2 + l) * uAlign, size: 32 };
				const matPipe = isQ4 ? this.q4BlockMatmulFixedBPipe! : this.dflarePipes.matmul;
				const matAddPipe = isQ4 ? this.q4BlockMatmulAddFixedBPipe! : this.dflarePipes.matmulAdd;
				const qBg = isQ4
					? this.bg(matPipe, [[0, qMatSlice], [1, ly.q4!.qProj.lo4], [2, ly.q4!.qProj.meta], [3, this.xNormBuf], [4, this.qBlkBuf]])
					: this.bg(matPipe, [[0, qMatSlice], [1, ly.qProj], [2, this.xNormBuf], [3, this.qBlkBuf]]);
				const kBg = isQ4
					? this.bg(matPipe, [[0, kvMatSlice], [1, ly.q4!.kProj.lo4], [2, ly.q4!.kProj.meta], [3, this.xNormBuf], [4, this.kBlkBuf]])
					: this.bg(matPipe, [[0, kvMatSlice], [1, ly.kProj], [2, this.xNormBuf], [3, this.kBlkBuf]]);
				const vBg = isQ4
					? this.bg(matPipe, [[0, kvMatSlice], [1, ly.q4!.vProj.lo4], [2, ly.q4!.vProj.meta], [3, this.xNormBuf], [4, this.vBlkBuf]])
					: this.bg(matPipe, [[0, kvMatSlice], [1, ly.vProj], [2, this.xNormBuf], [3, this.vBlkBuf]]);
				const oBg = isQ4
					? this.bg(matAddPipe, [[0, oMatSlice], [1, ly.q4!.oProj.lo4], [2, ly.q4!.oProj.meta], [3, this.attnOutBuf], [4, this.hBuf]])
					: this.bg(matAddPipe, [[0, oMatSlice], [1, ly.oProj], [2, this.attnOutBuf], [3, this.hBuf]]);
				const gateBg = isQ4
					? this.bg(matPipe, [[0, upMatSlice], [1, ly.q4!.gateProj.lo4], [2, ly.q4!.gateProj.meta], [3, this.xNormBuf], [4, this.mlpGateBuf]])
					: this.bg(matPipe, [[0, upMatSlice], [1, ly.gateProj], [2, this.xNormBuf], [3, this.mlpGateBuf]]);
				const upBg = isQ4
					? this.bg(matPipe, [[0, upMatSlice], [1, ly.q4!.upProj.lo4], [2, ly.q4!.upProj.meta], [3, this.xNormBuf], [4, this.mlpUpBuf]])
					: this.bg(matPipe, [[0, upMatSlice], [1, ly.upProj], [2, this.xNormBuf], [3, this.mlpUpBuf]]);
				const downBg = isQ4
					? this.bg(matAddPipe, [[0, dnMatSlice], [1, ly.q4!.downProj.lo4], [2, ly.q4!.downProj.meta], [3, this.mlpActBuf], [4, this.hBuf]])
					: this.bg(matAddPipe, [[0, dnMatSlice], [1, ly.downProj], [2, this.mlpActBuf], [3, this.hBuf]]);
				return {
					inNormBg: this.bg(this.dflarePipes.rmsNormBlock, [[0, rmsSlice], [1, this.hBuf], [2, ly.inputNorm], [3, this.xNormBuf]]),
					qBg,
					kBg,
					vBg,
					qkRopeBg: this.bg(this.dflarePipes.blockQkRope, [
						[0, draftQkRopeSlice],
						[1, this.qBlkBuf],
						[2, this.kBlkBuf],
						[3, ly.qNorm],
						[4, ly.kNorm],
						[5, this.cosSinBuf],
					]),
					...this.layerAttnBgs(l, attnSlice),
					oBg,
					postNormBg: this.bg(this.dflarePipes.rmsNormBlock, [[0, rmsSlice], [1, this.hBuf], [2, ly.postNorm], [3, this.xNormBuf]]),
					gateBg,
					upBg,
					swiBg: this.bg(this.dflarePipes.swiGlu, [[0, swiSlice], [1, this.mlpGateBuf], [2, this.mlpUpBuf], [3, this.mlpActBuf]]),
					downBg,
				};
			});
			this.bakedFinalNormBg = this.bg(this.dflarePipes.rmsNormBlock, [
				[0, rmsSlice],
				[1, this.hBuf],
				[2, this.finalNorm],
				[3, this.draftHiddenBuf],
			]);
			this.bakedFRnnMixBg = this.bg(this.dflarePipes.mixRmsNorm, [
				[0, sSlice(fRnnMixIdx)],
				[1, this.lastTapsBuf],
				[2, this.fuseAlphaBuf],
				[3, this.fRnnNorm],
				[4, this.fRnnBuf],
			]);
			this.bakedHoBgScreened = this.bg(this.markovHiddenOutPipe, [
				[0, sSlice(hoScreenedIdx)],
				[1, this.hiddenOutW],
				[2, this.hiddenOutBias],
				[3, this.markovLatentBuf],
				[4, this.markovHoBuf],
			]);
			this.bakedHoBgExact = this.bg(this.markovHiddenOutPipe, [
				[0, sSlice(hoExactIdx)],
				[1, this.hiddenOutW],
				[2, this.hiddenOutBias],
				[3, this.markovLatentBuf],
				[4, this.markovHoBuf],
			]);
			this.bakedVocabBg = isQ4
				? this.bg(this.q4VocabLogitsPipe!, [
						[0, sSlice(vocabIdx)],
						[1, this.unembedQ4!.lo4],
						[2, this.unembedQ4!.meta],
						[3, this.markovBaseVecBuf],
						[4, this.logitsBuf],
					])
				: this.bg(this.vocabLogitsPipe, [
						[0, sSlice(vocabIdx)],
						[1, this.unembedWeight!],
						[2, this.markovBaseVecBuf],
						[5, this.logitsBuf],
					]);
			const topK2DPipe = this.chunkTopKFastPipe ?? this.chunkTopKPipe;
			this.bakedChunkTopK2DBg =
				this.useScreenedVocab && topK2DPipe
					? this.bg(topK2DPipe, [
							[0, sSlice(topK2DIdx)],
							[1, this.logitsBuf],
							[2, this.candBaseBuf!],
							[3, this.candIdxBuf!],
						])
					: null;
			const candMapPipe = this.candMapPipe;
			const candMapBuf = this.draftVocabMapBuf;
			this.candMapBgs =
				candMapPipe && candMapBuf
					? candMapIdxs.map((idx) => (idx >= 0 ? this.bg(candMapPipe, [[0, sSlice(idx)], [1, candMapBuf], [2, this.candIdxBuf!]]) : (null as unknown as GPUBindGroup)))
					: [];
			const candSliceBytes = SCREEN_TOTAL * 4;
			this.bakedStepBgs = [];
			this.bakedFoldBgs = [];
			this.bakedFinBgs = [];
			this.bakedAddHBgs = [];
			this.bakedArgBgs = [];
			for (let b = 0; b < B; b++) {
				this.bakedStepBgs.push(
					this.bg(this.markovStepPipe, [
						[0, sSlice(stepIdxs[b]!)],
						[1, this.prevTokBuf],
						[2, this.markovW1],
						[3, this.rnnProjW],
						[4, this.markovCtxBuf],
						[5, this.markovStateBuf],
						[6, this.markovLatentBuf],
					]),
				);
				if (this.useScreenedVocab) {
					const candBaseSlice: BufferSlice = { buffer: this.candBaseBuf!, offset: b * candSliceBytes, size: candSliceBytes };
					const candIdxSlice: BufferSlice = { buffer: this.candIdxBuf!, offset: b * candSliceBytes, size: candSliceBytes };
					const foldEntries: [number, GPUBuffer | BufferSlice][] = isQ4
						? [
								[0, sSlice(foldHoIdx)],
								[1, this.unembedQ4!.lo4],
								[2, this.unembedQ4!.meta],
								[3, this.markovHoBuf],
								[4, candBaseSlice],
								[5, candIdxSlice],
								[6, this.blockBestBuf!],
							]
						: [
								[0, sSlice(foldHoIdx)],
								[1, this.unembedWeight!],
								[3, this.markovHoBuf],
								[5, candBaseSlice],
								[6, candIdxSlice],
								[7, this.blockBestBuf!],
							];
					this.foldEntries.push(foldEntries);
					this.bakedFoldBgs.push(this.bg(isQ4 ? this.q4Pipes!.screenedFold : this.screenedFoldPipe!, foldEntries));
					this.bakedFinBgs.push(
						this.bg(this.finalArgmaxPipe!, [
							[0, sSlice(finIdxs[b]!)],
							[1, this.blockBestBuf!],
							[2, this.prevTokBuf],
							[3, this.outTokBuf],
						]),
					);
				}
				this.bakedAddHBgs.push(
					this.bg(this.markovAddHiddenPipe, [
						[0, sSlice(addHIdxs[b]!)],
						[1, this.draftHiddenBuf],
						[2, this.markovHoBuf],
						[3, this.markovBaseVecBuf],
					]),
				);
				this.bakedArgBgs.push(
					this.bg(this.smallArgmaxPipe, [
						[0, sSlice(argIdxs[b]!)],
						[1, this.logitsBuf],
						[2, this.prevTokBuf],
						[3, this.outTokBuf],
					]),
				);
			}

			if (this.hasTimestampQuery) {
				this.tsQuerySet = device.createQuerySet({ type: "timestamp", count: 2 });
				this.tsResolveBuf = mkBuf(16, GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC);
				this.tsReadBuf = mkBuf(16, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
			} else {
				this.tsQuerySet = null;
				this.tsResolveBuf = null;
				this.tsReadBuf = null;
			}
		} catch (err) {
			// Factories own source banks and pre-quantized buffers until construction succeeds;
			// a failed constructor releases only its partial outputs.
			destroyResourceSafely(this.tsQuerySet);
			destroyBuffers(this.ownedBuffers);
			throw err;
		}
		if (preQuantizedQ4) {
			this.ownedBuffers.push(...preQuantizedQ4.ownedBuffers);
		}
	}

	/** Load from an in-memory 54-tensor `mtp.safetensors` buffer + embed/unembed bytes or borrowed bindings. */
	static fromSafetensorsBuffer(
		device: GPUDevice,
		mtpBytes: Uint8Array,
		embedWeight: InklingDrafterWeightSource,
		unembedWeight: InklingDrafterUnembedSource,
		cfg: InklingMtpConfig,
		opts: InklingDFlareDrafterOptions = {},
	): InklingDFlareDrafter {
		const drafterFormat = resolveDrafterFormat(opts.drafterFormat);
		opts = snapshotDraftVocab(opts, cfg, drafterFormat);
		const embedSource = checkedWeightSource(device, embedWeight, cfg, "embed");
		const unembedSource = checkedUnembedSource(device, unembedWeight, cfg, drafterFormat);
		const header = parseSafetensorsBuffer(mtpBytes);
		const expected = expectedMtpShapesForConfig(cfg);
		for (const [name, shape] of expected) {
			const e = header.tensors.get(name);
			if (!e || e.dtype !== "BF16" || e.shape.length !== shape.length || e.shape.some((d, i) => d !== shape[i])) {
				throw new Error(`MTP safetensors mismatch for ${name}`);
			}
		}
		const maxBufferBytes = Math.min(
			opts.maxBankBytes ?? device.limits.maxBufferSize,
			device.limits.maxBufferSize,
			device.limits.maxStorageBufferBindingSize,
		);
		const alignBytes = Math.max(256, device.limits.minStorageBufferOffsetAlignment);
		const splitSources = drafterFormat === "q4" && opts.releaseQuantizedSources !== false;
		const bankBuffers: GPUBuffer[] = [];
		const releasableSourceBufs: GPUBuffer[] = [];
		const sliceMap = new Map<string, BufferSlice>();
		const uploadPlan = (plan: GpuBankPlan, isReleasable: boolean) => {
			for (const bank of plan.banks) {
				const buf = device.createBuffer({
					size: Math.max(4, alignUp4(bank.byteLength)),
					usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
				});
				bankBuffers.push(buf);
				if (isReleasable) releasableSourceBufs.push(buf);
				for (const s of bank.slices) {
					device.queue.writeBuffer(buf, s.bankOffset, toOwnedArrayBuffer(mtpBytes.subarray(s.fileOffset, s.fileOffset + s.byteLength)));
					sliceMap.set(s.name, { buffer: buf, offset: s.bankOffset, size: alignUp4(s.byteLength) });
				}
			}
		};
		try {
			if (splitSources) {
				const retainedTensors = new Map([...header.tensors].filter(([k]) => !isQuantizableLayerTensor(k)));
				const quantTensors = new Map([...header.tensors].filter(([k]) => isQuantizableLayerTensor(k)));
				uploadPlan(planSafetensorsGpuBanks({ ...header, tensors: retainedTensors }, { maxBufferBytes, alignBytes }), false);
				uploadPlan(planSafetensorsGpuBanks({ ...header, tensors: quantTensors }, { maxBufferBytes, alignBytes }), true);
			} else {
				uploadPlan(planSafetensorsGpuBanks(header, { maxBufferBytes, alignBytes }), false);
			}
			const upShared = (source: InklingDrafterWeightSource, isReleasable: boolean): BufferSlice => {
				if (!(source instanceof Uint8Array)) return source;
				const ab = toOwnedArrayBuffer(source);
				const buf = device.createBuffer({ size: ab.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
				bankBuffers.push(buf);
				if (isReleasable) releasableSourceBufs.push(buf);
				device.queue.writeBuffer(buf, 0, ab);
				return { buffer: buf, offset: 0, size: ab.byteLength };
			};
			const embedSlice = upShared(embedSource, false);
			const unembedSlice: BufferSlice | InklingDrafterQ4Binding = isQ4Binding(unembedSource)
				? unembedSource
				: upShared(unembedSource, splitSources);
			const resolveSlice = (name: string): BufferSlice => {
				const s = sliceMap.get(name);
				if (!s) throw new RangeError(`Missing MTP tensor ${name}`);
				return s;
			};
			const fuseEntry = header.tensors.get("fuse_weight")!;
			const fuseBytes = mtpBytes.subarray(fuseEntry.fileOffset, fuseEntry.fileOffset + fuseEntry.byteLength);
			return new InklingDFlareDrafter(
				device,
				cfg,
				bankBuffers,
				resolveSlice,
				fuseBytes,
				embedSlice,
				unembedSlice,
				opts,
				null,
				releasableSourceBufs,
			);
		} catch (err) {
			destroyBuffers(bankBuffers);
			throw err;
		}
	}

	/** Stream MTP weights over HTTP 206; upload or borrow each target matrix independently (BF16 or Q4_G64 unembed). */
	static async fromUrl(
		device: GPUDevice,
		mtpUrl: string,
		embedWeight: InklingDrafterWeightSource,
		unembedWeight: InklingDrafterUnembedSource,
		cfg: InklingMtpConfig = INKLING_MTP_PUBLISHED_CONFIG,
		opts: InklingDFlareDrafterOptions = {},
	): Promise<InklingDFlareDrafter> {
		const drafterFormat = resolveDrafterFormat(opts.drafterFormat);
		// Validate and snapshot borrowed metadata before starting downloads or allocating owned banks.
		opts = snapshotDraftVocab(opts, cfg, drafterFormat);
		const { signal } = opts;
		signal?.throwIfAborted();
		const embedSource = checkedWeightSource(device, embedWeight, cfg, "embed");
		const unembedSource = checkedUnembedSource(device, unembedWeight, cfg, drafterFormat);
		const header = await fetchSafetensorsHeader(mtpUrl, { signal });
		signal?.throwIfAborted();
		const expected = expectedMtpShapesForConfig(cfg);
		for (const [name, shape] of expected) {
			const e = header.tensors.get(name);
			if (!e || e.dtype !== "BF16" || e.shape.length !== shape.length || e.shape.some((d, i) => d !== shape[i])) {
				throw new Error(`Remote MTP safetensors mismatch for ${name}`);
			}
		}
		const maxBufferBytes = Math.min(
			opts.maxBankBytes ?? device.limits.maxBufferSize,
			device.limits.maxBufferSize,
			device.limits.maxStorageBufferBindingSize,
		);
		const alignBytes = Math.max(256, device.limits.minStorageBufferOffsetAlignment);
		const splitSources = drafterFormat === "q4" && opts.releaseQuantizedSources !== false;

		let drafter: InklingDFlareDrafter | undefined;
		let retainedLoaded: LoadedSafetensorsBanks | null = null;
		let quantLoaded: LoadedSafetensorsBanks | null = null;
		const extraBufs: GPUBuffer[] = [];
		const releasableSourceBufs: GPUBuffer[] = [];
		const pendingScopes: DualErrorScopePair[] = [];
		try {
			let stats: SafetensorsStreamStats;
			let resolveSlice: (name: string) => BufferSlice;
			if (splitSources) {
				const retainedHeader = { ...header, tensors: new Map([...header.tensors].filter(([k]) => !isQuantizableLayerTensor(k))) };
				const quantHeader = { ...header, tensors: new Map([...header.tensors].filter(([k]) => isQuantizableLayerTensor(k))) };
				const retPlan = planSafetensorsGpuBanks(retainedHeader, { maxBufferBytes, alignBytes });
				const qPlan = planSafetensorsGpuBanks(quantHeader, { maxBufferBytes, alignBytes });
				retainedLoaded = await streamSafetensorsToGpu(device, mtpUrl, retainedHeader, retPlan, {
					useOpfs: opts.useOpfsCache ?? true,
					cacheKey: opts.cacheKey ? `${opts.cacheKey}:ret` : undefined,
					onProgress: opts.onProgress,
					signal,
				});
				signal?.throwIfAborted();
				quantLoaded = await streamSafetensorsToGpu(device, mtpUrl, quantHeader, qPlan, {
					useOpfs: opts.useOpfsCache ?? true,
					cacheKey: opts.cacheKey ? `${opts.cacheKey}:q4src` : undefined,
					onProgress: opts.onProgress,
					signal,
				});
				releasableSourceBufs.push(...quantLoaded.buffers);
				stats = {
					totalSpans: retainedLoaded.stats.totalSpans + quantLoaded.stats.totalSpans,
					spansCached: retainedLoaded.stats.spansCached + quantLoaded.stats.spansCached,
					spansDownloaded: retainedLoaded.stats.spansDownloaded + quantLoaded.stats.spansDownloaded,
					spansHealed: retainedLoaded.stats.spansHealed + quantLoaded.stats.spansHealed,
					totalBytes: retainedLoaded.stats.totalBytes + quantLoaded.stats.totalBytes,
					downloadedBytes: retainedLoaded.stats.downloadedBytes + quantLoaded.stats.downloadedBytes,
					cachedBytes: retainedLoaded.stats.cachedBytes + quantLoaded.stats.cachedBytes,
					elapsedMs: retainedLoaded.stats.elapsedMs + quantLoaded.stats.elapsedMs,
					cacheKey: JSON.stringify([retainedLoaded.stats.cacheKey, quantLoaded.stats.cacheKey]),
				};
				resolveSlice = (name: string): BufferSlice => {
					const b = isQuantizableLayerTensor(name) ? quantLoaded!.bindingOf(name) : retainedLoaded!.bindingOf(name);
					return { buffer: b.buffer, offset: b.offset, size: alignUp4(b.size) };
				};
			} else {
				const plan = planSafetensorsGpuBanks(header, { maxBufferBytes, alignBytes });
				retainedLoaded = await streamSafetensorsToGpu(device, mtpUrl, header, plan, {
					useOpfs: opts.useOpfsCache ?? true,
					cacheKey: opts.cacheKey,
					onProgress: opts.onProgress,
					signal,
				});
				stats = retainedLoaded.stats;
				resolveSlice = (name: string): BufferSlice => {
					const b = retainedLoaded!.bindingOf(name);
					return { buffer: b.buffer, offset: b.offset, size: alignUp4(b.size) };
				};
			}

			signal?.throwIfAborted();
			const { bytes: fuseBytes } = await fetchSafetensorsTensor(mtpUrl, header, "fuse_weight", { signal });
			signal?.throwIfAborted();
			const upShared = (source: InklingDrafterWeightSource, isReleasable: boolean): BufferSlice => {
				if (!(source instanceof Uint8Array)) return source;
				const ab = toOwnedArrayBuffer(source);
				const buf = device.createBuffer({ size: ab.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
				extraBufs.push(buf);
				if (isReleasable) releasableSourceBufs.push(buf);
				device.queue.writeBuffer(buf, 0, ab);
				return { buffer: buf, offset: 0, size: ab.byteLength };
			};
			drafter = runScoped(device, pendingScopes, () => {
				const embedSlice = upShared(embedSource, false);
				const unembedSlice: BufferSlice | InklingDrafterQ4Binding = isQ4Binding(unembedSource)
					? unembedSource
					: upShared(unembedSource, splitSources);
				const allBanks = [...retainedLoaded!.buffers, ...(quantLoaded?.buffers ?? []), ...extraBufs];
				return new InklingDFlareDrafter(
					device,
					cfg,
					allBanks,
					resolveSlice,
					fuseBytes,
					embedSlice,
					unembedSlice,
					opts,
					stats,
					releasableSourceBufs,
				);
			});
			await drainGpu(device, pendingScopes, signal, "InklingDFlareDrafter.fromUrl");
			if (splitSources) await drafter.releaseQuantizedSourceBanks(signal);
			signal?.throwIfAborted();
			return drafter;
		} catch (err) {
			if (drafter) {
				destroyResourceSafely(drafter);
				throw err;
			}
			destroyBuffers(extraBufs);
			destroyResourceSafely(quantLoaded);
			destroyResourceSafely(retainedLoaded);
			throw err;
		}
	}

	/**
	 * Load pre-quantized Q4_G64 MTP drafter weights directly from an `OpenPack` (e.g. `m5-spec-v1`)
	 * with zero GPU re-quantization when paired with a borrowed Q4_G64 unembed binding.
	 */
	static async fromPack(
		device: GPUDevice,
		pack: OpenPack,
		embedWeight: InklingDrafterWeightSource,
		unembedWeight: InklingDrafterUnembedSource,
		cfg: InklingMtpConfig = INKLING_MTP_PUBLISHED_CONFIG,
		opts: InklingDFlareDrafterOptions = {},
	): Promise<InklingDFlareDrafter> {
		opts.signal?.throwIfAborted();
		const drafterFormat = resolveDrafterFormat(opts.drafterFormat ?? "q4");
		if (drafterFormat !== "q4") {
			throw new RangeError(`InklingDFlareDrafter.fromPack requires drafterFormat "q4" (received "${drafterFormat}")`);
		}
		const packedDraftVocab = opts.usePackedDraftVocab === true;
		opts = snapshotDraftVocab(opts, cfg, drafterFormat, true);

		const embedSource = checkedWeightSource(device, embedWeight, cfg, "embed");
		const unembedSource = checkedUnembedSource(device, unembedWeight, cfg, drafterFormat);
		if (packedDraftVocab) opts = { ...opts, draftVocab: await readPackedDraftVocab(pack, cfg, opts.signal) };
		opts.signal?.throwIfAborted();

		const mtpByName = new Map<string, PreQuantizedPackTensor>();
		for (const raw of pack.manifest.tensors ?? []) {
			if (typeof raw !== "object" || raw === null || (raw as { placement?: unknown }).placement !== "mtp") continue;
			const t = raw as unknown as PreQuantizedPackTensor;
			if (typeof t.name !== "string" || !t.name.startsWith("mtp.")) continue;
			mtpByName.set(t.name.slice(4), t);
		}
		if (mtpByName.size === 0) {
			throw new Error(`Pack "${pack.manifest.profile}" does not contain pre-quantized MTP drafter tensors`);
		}

		const maxBufferBytes = Math.min(
			opts.maxBankBytes ?? device.limits.maxBufferSize,
			device.limits.maxBufferSize,
			device.limits.maxStorageBufferBindingSize,
		);
		const alignBytes = Math.max(256, device.limits.minStorageBufferOffsetAlignment);

		const expected = expectedMtpShapesForConfig(cfg);
		const rawGpuTensors: PreQuantizedPackTensor[] = [];
		let fuseTensor: PreQuantizedPackTensor | null = null;
		const q4Specs: Array<{ name: string; lo4: PreQuantizedPackTensor; meta: PreQuantizedPackTensor; lo4Bytes: number; metaBytes: number }> = [];

		for (const [name, shape] of expected) {
			if (isQuantizableLayerTensor(name)) {
				const [rows, cols] = shape as [number, number];
				const sizes = denseQuantBufferSizes("q4", rows, cols);
				const lo4 = mtpByName.get(`${name}.q4_lo4`);
				const meta = mtpByName.get(`${name}.q4_meta`);
				if (!lo4 || !meta || lo4.encoding !== "q4_g64_lo4" || meta.encoding !== "q4_g64_meta") {
					throw new RangeError(`Pack MTP missing Q4_G64 planes for ${name}`);
				}
				if (lo4.bytes !== sizes.lo4Bytes || meta.bytes !== sizes.metaBytes) {
					throw new RangeError(
						`Pack MTP Q4_G64 byte mismatch for ${name}: got (${lo4.bytes}, ${meta.bytes}), expected (${sizes.lo4Bytes}, ${sizes.metaBytes})`,
					);
				}
				if (!Number.isSafeInteger(lo4.globalOffset) || lo4.globalOffset < 0 || !Number.isSafeInteger(meta.globalOffset) || meta.globalOffset < 0) {
					throw new RangeError(`Pack MTP Q4_G64 invalid globalOffset for ${name}`);
				}
				if (Math.max(4, alignUp4(sizes.lo4Bytes)) > maxBufferBytes || Math.max(4, alignUp4(sizes.metaBytes)) > maxBufferBytes) {
					throw new RangeError(`Pack MTP Q4_G64 tensor ${name} exceeds maxBufferBytes (${maxBufferBytes} B)`);
				}
				q4Specs.push({ name, lo4, meta, lo4Bytes: sizes.lo4Bytes, metaBytes: sizes.metaBytes });
			} else {
				const t = mtpByName.get(name);
				const expectedBytes = shape.reduce((a, b) => a * b, 1) * 2;
				if (
					!t ||
					t.encoding !== "raw_bf16" ||
					!Array.isArray(t.shape) ||
					t.shape.length !== shape.length ||
					t.shape.some((d, i) => d !== shape[i]) ||
					t.bytes !== expectedBytes ||
					!Number.isSafeInteger(t.globalOffset) ||
					t.globalOffset < 0
				) {
					throw new RangeError(`Pack MTP raw tensor mismatch for ${name}`);
				}
				const localTensor: PreQuantizedPackTensor = { ...t, name };
				if (name === "fuse_weight") fuseTensor = localTensor;
				else rawGpuTensors.push(localTensor);
			}
		}
		if (!fuseTensor) throw new RangeError("Pack MTP missing fuse_weight");

		const bankPlan = planPackRawGpuBanks(rawGpuTensors, maxBufferBytes, alignBytes);

		const bankBuffers: GPUBuffer[] = [];
		const q4OwnedBuffers: GPUBuffer[] = [];
		const extraBufs: GPUBuffer[] = [];
		const releasableSourceBufs: GPUBuffer[] = [];
		const pendingScopes: DualErrorScopePair[] = [];
		let drafter: InklingDFlareDrafter | undefined;
		let queuedUploadBytes = 0;
		const uploadAbort = new AbortController();
		const externalSignal = opts.signal;
		const onExternalAbort = () => {
			uploadAbort.abort(externalSignal ? abortReason(externalSignal) : undefined);
		};
		if (externalSignal) {
			if (externalSignal.aborted) onExternalAbort();
			else externalSignal.addEventListener("abort", onExternalAbort, { once: true });
		}
		const uploadSignal = uploadAbort.signal;
		const uploads = new PackUploadQueue((err) => uploadAbort.abort(err));

		let reserveTail: Promise<void> = Promise.resolve();
		const submitUpload = async (alignedBytes: number, write: () => void) => {
			uploadSignal.throwIfAborted();
			let release!: () => void;
			const turn = new Promise<void>((r) => {
				release = r;
			});
			const prev = reserveTail;
			reserveTail = prev.then(() => turn, () => turn);
			try {
				await awaitWithAbort(prev, uploadSignal);
				uploadSignal.throwIfAborted();
				if (queuedUploadBytes > 0 && queuedUploadBytes + alignedBytes > PACK_UPLOAD_CHUNK_BYTES) {
					await awaitWithAbort(device.queue.onSubmittedWorkDone(), uploadSignal);
					queuedUploadBytes = 0;
				}
				uploadSignal.throwIfAborted();
				write();
				queuedUploadBytes += alignedBytes;
			} finally {
				release();
			}
		};
		const readSlice = (offset: number, length: number): Promise<Uint8Array> => {
			uploadSignal.throwIfAborted();
			const p = pack.readTensorSlice
				? pack.readTensorSlice(offset, length, { signal: uploadSignal })
				: pack.readGlobal(offset, length, { signal: uploadSignal });
			return awaitWithAbort(p, uploadSignal);
		};

		try {
			const fuseBytes = await readSlice(fuseTensor.globalOffset, fuseTensor.bytes);
			uploadSignal.throwIfAborted();
			if (fuseBytes.byteLength !== fuseTensor.bytes) {
				throw new RangeError(`Pack MTP fuse_weight short read: got ${fuseBytes.byteLength} B, expected ${fuseTensor.bytes} B`);
			}
			for (const bank of bankPlan.banks) {
				uploadSignal.throwIfAborted();
				const buf = runScoped(device, pendingScopes, () =>
					device.createBuffer({
						size: Math.max(4, bank.byteLength),
						usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
					}),
				);
				bankBuffers.push(buf);
				for (const s of bank.slices) {
					await uploads.stream(
						device,
						pack,
						s.fileOffset,
						s.byteLength,
						buf,
						s.bankOffset,
						PACK_UPLOAD_CHUNK_BYTES,
						undefined,
						{ submit: submitUpload },
						readSlice,
						uploadSignal,
					);
				}
			}

			const q4ByName = new Map<string, Q4MatrixSlice>();
			for (const sp of q4Specs) {
				uploadSignal.throwIfAborted();
				const [lo4Buf, metaBuf] = runScoped(device, pendingScopes, () => {
					const lo4 = device.createBuffer({
						size: Math.max(4, alignUp4(sp.lo4Bytes)),
						usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
					});
					q4OwnedBuffers.push(lo4);
					const meta = device.createBuffer({
						size: Math.max(4, alignUp4(sp.metaBytes)),
						usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
					});
					q4OwnedBuffers.push(meta);
					return [lo4, meta] as const;
				});
				await uploads.stream(
					device,
					pack,
					sp.lo4.globalOffset,
					sp.lo4Bytes,
					lo4Buf,
					0,
					PACK_UPLOAD_CHUNK_BYTES,
					undefined,
					{ submit: submitUpload },
					readSlice,
					uploadSignal,
				);
				await uploads.stream(
					device,
					pack,
					sp.meta.globalOffset,
					sp.metaBytes,
					metaBuf,
					0,
					PACK_UPLOAD_CHUNK_BYTES,
					undefined,
					{ submit: submitUpload },
					readSlice,
					uploadSignal,
				);
				q4ByName.set(sp.name, {
					lo4: { buffer: lo4Buf, offset: 0, size: sp.lo4Bytes },
					meta: { buffer: metaBuf, offset: 0, size: sp.metaBytes },
				});
			}

			const splitUnembed = !isQ4Binding(unembedSource) && opts.releaseQuantizedSources !== false;
			const upShared = (source: InklingDrafterWeightSource, isReleasable: boolean): BufferSlice => {
				if (!(source instanceof Uint8Array)) return source;
				const ab = toOwnedArrayBuffer(source);
				const buf = device.createBuffer({ size: ab.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
				extraBufs.push(buf);
				if (isReleasable) releasableSourceBufs.push(buf);
				device.queue.writeBuffer(buf, 0, ab);
				return { buffer: buf, offset: 0, size: ab.byteLength };
			};
			const [embedSlice, unembedSlice] = runScoped(device, pendingScopes, () => {
				const embed = upShared(embedSource, false);
				const unembed: BufferSlice | InklingDrafterQ4Binding = isQ4Binding(unembedSource)
					? unembedSource
					: upShared(unembedSource, splitUnembed);
				return [embed, unembed] as const;
			});

			await awaitWithAbort(uploads.finish(), uploadSignal);
			await drainGpu(device, pendingScopes, uploadSignal, "InklingDFlareDrafter.fromPack");
			opts.signal?.throwIfAborted();

			const resolveSlice = (name: string): BufferSlice => {
				const loc = bankPlan.byName.get(name);
				if (!loc) throw new RangeError(`Pack MTP missing raw GPU tensor ${name}`);
				return { buffer: bankBuffers[loc.bankIndex]!, offset: loc.bankOffset, size: alignUp4(loc.byteLength) };
			};

			drafter = runScoped(device, pendingScopes, () =>
				new InklingDFlareDrafter(
					device,
					cfg,
					[...bankBuffers, ...extraBufs],
					resolveSlice,
					fuseBytes,
					embedSlice,
					unembedSlice,
					{ ...opts, drafterFormat: "q4" },
					null,
					releasableSourceBufs,
					{ byName: q4ByName, ownedBuffers: q4OwnedBuffers },
				),
			);
			await drainGpu(device, pendingScopes, opts.signal, "InklingDFlareDrafter.fromPack");
			if (releasableSourceBufs.length > 0) {
				await drafter.releaseQuantizedSourceBanks(opts.signal);
			}
			opts.signal?.throwIfAborted();
			return drafter;
		} catch (err) {
			uploadAbort.abort(err);
			await uploads.settle();
			if (drafter) {
				destroyResourceSafely(drafter);
			} else {
				destroyBuffers(q4OwnedBuffers);
				destroyBuffers(extraBufs);
				destroyBuffers(bankBuffers);
			}
			throw err;
		} finally {
			externalSignal?.removeEventListener("abort", onExternalAbort);
		}
	}

	/** Full-dimension (`H=2304, I=9216, R=256, V=201024`) synthetic timing rig (~1.3 GB VRAM). */
	static createFullDimTimingRig(device: GPUDevice, opts: InklingDFlareDrafterOptions = {}): InklingDFlareDrafter {
		const cfg = INKLING_MTP_PUBLISHED_CONFIG;
		if (opts.usePackedDraftVocab !== undefined) opts = snapshotDraftVocab(opts, cfg, resolveDrafterFormat(opts.drafterFormat));
		const H = cfg.hiddenSize;
		const I = cfg.intermediateSize;
		const R = cfg.markovRank;
		const V = cfg.vocabSize;
		const nQ = cfg.numHeads * cfg.headDim;
		const nKV = cfg.numKvHeads * cfg.headDim;

		let s = 20260422;
		const rand = () => {
			s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
			return (s / 0xffffffff) * 2 - 1;
		};
		const mkBf16 = (n: number, scale: number, bias = 0) => {
			const a = new Float32Array(n);
			for (let i = 0; i < n; i++) a[i] = rand() * scale + bias;
			return encodeF32ToBf16(a);
		};

		const bankBuffers: GPUBuffer[] = [];
		const allocBuf = (size: number) => {
			const b = device.createBuffer({ size: Math.max(4, alignUp4(size)), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			bankBuffers.push(b);
			return b;
		};
		const up = (raw: Uint8Array): BufferSlice => {
			const ab = toOwnedArrayBuffer(raw);
			const b = allocBuf(ab.byteLength);
			device.queue.writeBuffer(b, 0, ab);
			return { buffer: b, offset: 0, size: ab.byteLength };
		};
		const tile = (raw: Uint8Array, repeats: number): BufferSlice => {
			const sAb = toOwnedArrayBuffer(raw);
			const sb = device.createBuffer({ size: sAb.byteLength, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
			try {
				device.queue.writeBuffer(sb, 0, sAb);
				const total = raw.byteLength * repeats;
				const dst = allocBuf(total);
				const enc = device.createCommandEncoder({ label: "dspark_timing_rig" });
				for (let r = 0; r < repeats; r++) enc.copyBufferToBuffer(sb, 0, dst, r * raw.byteLength, raw.byteLength);
				device.queue.submit([enc.finish()]);
				return { buffer: dst, offset: 0, size: alignUp4(total) };
			} finally {
				destroyResourceSafely(sb);
			}
		};

		try {
			const fuseBytes = mkBf16((cfg.numLayers + 1) * cfg.numTaps, 0.5);
			const vocabBank = tile(mkBf16(1024 * H, 0.02), Math.ceil(V / 1024));
			const embedSlice: BufferSlice = { buffer: vocabBank.buffer, offset: 0, size: V * H * 2 };
			const unembedSlice: BufferSlice = { buffer: vocabBank.buffer, offset: 0, size: V * H * 2 };
			const normH = up(mkBf16(H, 0.05, 1.0));
			const normHead = up(mkBf16(cfg.headDim, 0.05, 1.0));
			const maskSlice = up(mkBf16(H, 0.1));
			const hoW = up(mkBf16(H * R, 0.03));
			const hoB = up(mkBf16(H, 0.01));
			const mw1 = tile(mkBf16(1024 * R, 0.03), Math.ceil(V / 1024));
			const markovW1Slice: BufferSlice = { buffer: mw1.buffer, offset: 0, size: V * R * 2 };
			const rnnProjW = up(mkBf16(3 * R * (2 * R + 2 * H), 0.02));
			const rnnProjB = up(mkBf16(3 * R, 0.01));
			const qProj = up(mkBf16(nQ * H, 0.02));
			const kvProj = up(mkBf16(nKV * H, 0.02));
			const oProj = up(mkBf16(H * nQ, 0.02));
			const mlpUp = up(mkBf16(I * H, 0.02));
			const mlpDn = up(mkBf16(H * I, 0.02));

			const resolveSlice = (name: string): BufferSlice => {
				if (name === "mask_embed") return maskSlice;
				if (name === "norm.weight" || name.endsWith("norm.weight") || name.endsWith("norm_ctx.weight")) {
					return name.includes("q_norm") || name.includes("k_norm") ? normHead : normH;
				}
				if (name === "markov_head.hidden_out.weight") return hoW;
				if (name === "markov_head.hidden_out.bias") return hoB;
				if (name === "markov_head.markov_w1.weight") return markovW1Slice;
				if (name === "markov_head.rnn_proj.weight") return rnnProjW;
				if (name === "markov_head.rnn_proj.bias") return rnnProjB;
				if (name.endsWith("q_proj.weight")) return qProj;
				if (name.endsWith("o_proj.weight")) return oProj;
				if (name.includes("k_proj") || name.includes("v_proj")) return kvProj;
				if (name.endsWith("gate_proj.weight") || name.endsWith("up_proj.weight")) return mlpUp;
				if (name.endsWith("down_proj.weight")) return mlpDn;
				throw new RangeError(`Unhandled MTP timing rig tensor ${name}`);
			};
			return new InklingDFlareDrafter(
				device,
				cfg,
				bankBuffers,
				resolveSlice,
				fuseBytes,
				embedSlice,
				unembedSlice,
				opts,
				null,
				[qProj.buffer, kvProj.buffer, oProj.buffer, mlpUp.buffer, mlpDn.buffer],
			);
		} catch (err) {
			destroyBuffers(bankBuffers);
			throw err;
		}
	}

	get contextLength(): number {
		return this.ctxLen;
	}

	/**
	 * Split-K chunk count for one draft attention: the grouped kernel spreads the context over ~64-position chunks
	 * (within the partial buffers), so short contexts still use several workgroups per kv head; otherwise
	 * `MTP_ATTN_CHUNK`-sized chunks.
	 */
	private attnChunks(l: number, span: { totalCtx: number; numChunks: number }): number {
		return this.groupedAttnPipe(l) ? dflareGroupedAttnChunks(span.totalCtx, this.maxAttnChunks) : span.numChunks;
	}

	private usesQ4Kv(l: number): boolean {
		return this.draftKvFormat === "q4" && !this.layers[l]!.isSliding;
	}

	private writeCtxKvPipe(l: number): GPUComputePipeline {
		return this.usesQ4Kv(l) ? this.q4KvPipes!.writeCtxKv : this.dflarePipes.writeCtxKv;
	}

	private blockAttnPipe(l: number): GPUComputePipeline {
		return this.usesQ4Kv(l) ? this.q4KvPipes!.blockAttn : this.dflarePipes.blockAttn;
	}

	private blockAttnPartialPipe(l: number): GPUComputePipeline {
		return this.usesQ4Kv(l) ? this.q4KvPipes!.blockAttnPartial : this.dflarePipes.blockAttnPartial;
	}

	/** The layer's grouped draft attention pipeline when it is available and enabled, else null. */
	private groupedAttnPipe(l: number): GPUComputePipeline | null {
		if (!this.useGroupedBlockAttention) return null;
		return this.usesQ4Kv(l) ? this.blockAttnGroupedQ4Pipe : this.blockAttnGroupedPipe;
	}

	/** Accounted drafter-owned live GPU buffer bytes (excludes borrowed target buffers and released BF16 banks). */
	get residentGpuBufferBytes(): number {
		if (this.destroyed) return 0;
		const seen = new Set<GPUBuffer>();
		let total = 0;
		for (const b of this.ownedBuffers) {
			if (!seen.has(b)) {
				seen.add(b);
				total += b.size;
			}
		}
		for (const b of this.retiredPendingExportBuffers) {
			if (!seen.has(b)) {
				seen.add(b);
				total += b.size;
			}
		}
		for (const b of this.bankBuffers) {
			if (!this.releasedBankBuffers.has(b) && !seen.has(b)) {
				seen.add(b);
				total += b.size;
			}
		}
		return total;
	}

	/**
	 * Wait for initial GPU Q4 quantization to complete, then destroy drafter-owned BF16 source banks
	 * that are no longer referenced by any retained tensor. Never destroys borrowed target buffers.
	 */
	async releaseQuantizedSourceBanks(signal?: AbortSignal): Promise<number> {
		this.assertIdle();
		signal?.throwIfAborted();
		if (this.drafterFormat !== "q4" || this.releasableSourceBufs.length === 0) return 0;
		this.busy = true;
		try {
			await awaitWithAbort(this.device.queue.onSubmittedWorkDone(), signal);
			signal?.throwIfAborted();
			if (this.destroyed) throw new Error("InklingDFlareDrafter has been destroyed");
			const retained = new Set<GPUBuffer>([
				this.embedWeight.buffer,
				this.maskEmbed.buffer,
				this.finalNorm.buffer,
				this.fRnnNorm.buffer,
				this.hiddenOutW.buffer,
				this.hiddenOutBias.buffer,
				this.markovW1.buffer,
				this.rnnProjW.buffer,
				this.rnnProjBias.buffer,
			]);
			if (this.unembedQ4) {
				retained.add(this.unembedQ4.lo4.buffer);
				retained.add(this.unembedQ4.meta.buffer);
			}
			for (const ly of this.layers) {
				retained.add(ly.dflareNorm.buffer);
				retained.add(ly.inputNorm.buffer);
				retained.add(ly.postNorm.buffer);
				retained.add(ly.qNorm.buffer);
				retained.add(ly.kNorm.buffer);
				retained.add(ly.kNormCtx.buffer);
			}
			let freed = 0;
			for (const b of this.releasableSourceBufs) {
				if (this.releasedBankBuffers.has(b) || retained.has(b)) continue;
				this.releasedBankBuffers.add(b);
				freed += b.size;
				this.releasedSourceBytes += b.size;
				destroyResourceSafely(b);
			}
			return freed;
		} finally {
			this.busy = false;
		}
	}

	private fillRopeCosSin(dst: Float32Array, startPos: number, count: number): void {
		const invFreq = this.ropeInvFreq;
		const half = HEAD_DIM / 2;
		for (let t = 0; t < count; t++) {
			const pos = startPos + t;
			const base = t * HEAD_DIM;
			for (let i = 0; i < half; i++) {
				const angle = pos * invFreq[i]!;
				dst[base + 2 * i] = Math.cos(angle);
				dst[base + 2 * i + 1] = Math.sin(angle);
			}
		}
	}

	private getBakedNumDraftBgs(numDraft: number): BakedNumDraftBgs {
		let entry = this.bakedNumDraftCache.get(numDraft);
		if (entry) return entry;
		const isQ4 = this.drafterFormat === "q4";
		const ctxBg = this.bg(this.markovCtxPipe, [
			[0, this.staticCtxSlices[numDraft]!],
			[1, this.rnnProjW],
			[2, this.rnnProjBias],
			[3, this.draftHiddenBuf],
			[4, this.fRnnBuf],
			[5, this.markovCtxBuf],
		]);
		let addBiasBg: GPUBindGroup | null = null;
		let batchUnembedPipe: GPUComputePipeline | null = null;
		let batchUnembedBg: GPUBindGroup | null = null;
		if (this.useScreenedVocab) {
			addBiasBg = this.bg(this.markovAddBiasBatchPipe!, [
				[0, this.staticAddBiasSlices[numDraft]!],
				[1, this.draftHiddenBuf],
				[2, this.hiddenOutBias],
				[3, this.baseHiddenBatchBuf!],
			]);
			if (isQ4) {
				batchUnembedPipe = this.q4Pipes!.getBatchedUnembedFixedB(numDraft);
				batchUnembedBg = this.bg(batchUnembedPipe, [
					[0, this.staticBatchUnembedSlices[numDraft]!],
					[1, this.baseUnembedQ4!.lo4],
					[2, this.baseUnembedQ4!.meta],
					[3, this.baseHiddenBatchBuf!],
					[4, this.logitsBuf],
				]);
			} else {
				batchUnembedPipe = this.batchedUnembedBasePipe!;
				batchUnembedBg = this.bg(batchUnembedPipe, [
					[0, this.staticBatchUnembedSlices[numDraft]!],
					[1, this.unembedWeight!],
					[2, this.baseHiddenBatchBuf!],
					[3, this.logitsBuf],
				]);
			}
		}
		entry = { ctxBg, addBiasBg, batchUnembedPipe, batchUnembedBg };
		this.bakedNumDraftCache.set(numDraft, entry);
		return entry;
	}

	private getBakedCommitBgs(count: number, useIndirect: boolean): BakedCommitLayerBgs[] {
		const key = `${count}:${useIndirect ? 1 : 0}`;
		let entry = this.bakedCommitCache.get(key);
		if (entry) return entry;
		const isQ4 = this.drafterFormat === "q4";
		const matSlice: BufferSlice =
			isQ4 && useIndirect
				? { buffer: this.gpuCommitIndirectBuf, offset: 0, size: 16 }
				: this.staticCommitMatSlices[count]!;
		entry = this.layers.map((ly, l) => ({
			mixBg: this.bg(this.dflarePipes.mixRmsNorm, [
				[0, this.staticCommitMixSlices[l]![count]!],
				[1, this.tapsUploadBuf],
				[2, this.fuseAlphaBuf],
				[3, ly.dflareNorm],
				[4, this.ctxFeatBuf],
			]),
			kCtxBg: isQ4
				? this.bg(this.q4Pipes!.blockMatmul, [
						[0, matSlice],
						[1, ly.q4!.kProjCtx.lo4],
						[2, ly.q4!.kProjCtx.meta],
						[3, this.ctxFeatBuf],
						[4, this.kCtxRawBuf],
					])
				: this.bg(this.dflarePipes.matmul, [
						[0, matSlice],
						[1, ly.kProjCtx],
						[2, this.ctxFeatBuf],
						[3, this.kCtxRawBuf],
					]),
			vCtxBg: isQ4
				? this.bg(this.q4Pipes!.blockMatmul, [
						[0, matSlice],
						[1, ly.q4!.vProjCtx.lo4],
						[2, ly.q4!.vProjCtx.meta],
						[3, this.ctxFeatBuf],
						[4, this.vCtxRawBuf],
					])
				: this.bg(this.dflarePipes.matmul, [
						[0, matSlice],
						[1, ly.vProjCtx],
						[2, this.ctxFeatBuf],
						[3, this.vCtxRawBuf],
					]),
			wrBg: this.bg(this.writeCtxKvPipe(l), [
				[0, this.commitDynWrSlices[l]!],
				[1, this.kCtxRawBuf],
				[2, this.vCtxRawBuf],
				[3, ly.kNormCtx],
				[4, this.commitCosSinBuf],
				[5, this.kCtxBufs[l]!],
				[6, this.vCtxBufs[l]!],
			]),
		}));
		this.bakedCommitCache.set(key, entry);
		return entry;
	}

	private getGpuCommitPrepBg(cBuf: GPUBuffer): GPUBindGroup {
		if (this.cachedGpuCommitPrep && this.cachedGpuCommitPrep.cBuf === cBuf) {
			return this.cachedGpuCommitPrep.bg;
		}
		const bg = this.bg(this.gpuCommitPrepPipe, [
			[0, this.commitDynPrepSlice],
			[1, cBuf],
			[2, this.tapsUploadBuf],
			[3, this.lastTapsBuf],
			[4, this.gpuCommitIndirectBuf],
		]);
		this.cachedGpuCommitPrep = { cBuf, bg };
		return bg;
	}

	private fillCommitLayers(dst: Uint8Array, count: number, startPos: number, offset = this.uAlign): void {
		const cfg = this.config;
		for (let l = 0; l < cfg.numLayers; l++) {
			const ring = this.layers[l]!.isSliding ? cfg.slidingWindowSize : 0;
			const ab = qkRopeCtxParams(count, cfg.numKvHeads, startPos, ring, cfg.rmsEps, cfg.ropeTheta);
			dst.set(new Uint8Array(ab), offset + l * this.uAlign);
		}
	}

	private writeCommitDynamicUniforms(count: number, startPos: number, prepWords: Uint32Array | null): void {
		if (prepWords) {
			this.commitDynStaging.set(new Uint8Array(prepWords.buffer, prepWords.byteOffset, prepWords.byteLength), 0);
		}
		this.fillCommitLayers(this.commitDynStaging, count, startPos);
		this.device.queue.writeBuffer(this.commitDynUniformBuf, 0, this.commitDynStaging.buffer as ArrayBuffer, 0, this.commitDynStaging.byteLength);
	}

	private encodeCommitLayersFast(pass: GPUComputePassEncoder, count: number, indirect: GPUBuffer | null): void {
		const cfg = this.config;
		const kvDim = cfg.numKvHeads * cfg.headDim;
		const isQ4 = this.drafterFormat === "q4";
		const kvWg = isQ4 ? q4DrafterWorkgroups(kvDim) : Math.ceil(kvDim / 4);
		const bgs = this.getBakedCommitBgs(count, indirect !== null);
		for (let l = 0; l < cfg.numLayers; l++) {
			const lb = bgs[l]!;
			pass.setPipeline(this.dflarePipes.mixRmsNorm);
			pass.setBindGroup(0, lb.mixBg);
			pass.dispatchWorkgroups(count);

			pass.setPipeline(isQ4 ? this.q4Pipes!.blockMatmul : this.dflarePipes.matmul);
			pass.setBindGroup(0, lb.kCtxBg);
			pass.dispatchWorkgroups(kvWg);
			pass.setBindGroup(0, lb.vCtxBg);
			pass.dispatchWorkgroups(kvWg);

			pass.setPipeline(this.writeCtxKvPipe(l));
			pass.setBindGroup(0, lb.wrBg);
			if (indirect) pass.dispatchWorkgroupsIndirect(indirect, GPU_COMMIT_KV_ARGS_OFFSET);
			else pass.dispatchWorkgroups(cfg.numKvHeads, count);
		}
	}

	/**
	 * Split-K chunks the attention partial buffers must hold while `positions` global positions are allocated: the most
	 * the grouped split (within `maxAttnChunks`) or the legacy MTP_ATTN_CHUNK split can use for any context up to it.
	 */
	private partChunkCapacity(positions: number): number {
		const span = Math.max(positions, this.config.slidingWindowSize);
		return Math.max(dflareGroupedAttnChunks(span, this.maxAttnChunks), Math.ceil(span / MTP_ATTN_CHUNK) + 1);
	}

	/** Layer `l`'s draft attention bind groups (they reference the context KV caches and the partial buffers). */
	private layerAttnBgs(
		l: number,
		attnSlice: BufferSlice,
		kBuf: GPUBuffer = this.kCtxBufs[l]!,
		vBuf: GPUBuffer = this.vCtxBufs[l]!,
		partOut: GPUBuffer = this.partOutBuf,
		partLse: GPUBuffer = this.partLseBuf,
	): Pick<BakedLayerDraftBgs, "attn1Bg" | "attnPartialBg" | "attnCombineBg" | "attnGroupedBg"> {
		const kv: [number, GPUBuffer][] = [[4, kBuf], [5, vBuf]];
		const blk: [number, GPUBuffer][] = [[1, this.qBlkBuf], [2, this.kBlkBuf], [3, this.vBlkBuf]];
		const parts: [number, GPUBuffer][] = [[6, partOut], [7, partLse]];
		const groupedPipe = this.usesQ4Kv(l) ? this.blockAttnGroupedQ4Pipe : this.blockAttnGroupedPipe;
		return {
			attn1Bg: this.bg(this.blockAttnPipe(l), [[0, attnSlice], ...blk, ...kv, [6, this.attnOutBuf]]),
			attnPartialBg: this.bg(this.blockAttnPartialPipe(l), [[0, attnSlice], ...blk, ...kv, ...parts]),
			attnCombineBg: this.bg(this.dflarePipes.blockAttnCombine, [
				[0, attnSlice],
				[1, partOut],
				[2, partLse],
				[3, this.attnOutBuf],
			]),
			attnGroupedBg: groupedPipe
				? this.bg(groupedPipe, [[0, attnSlice], ...blk, ...kv, ...parts])
				: null,
		};
	}

	/** Positions currently allocated in each global-layer context KV cache; grows on demand up to maxGlobalPositions. */
	get globalPositionCapacity(): number {
		return this.allocatedGlobalPositions;
	}

	/**
	 * Grow the global-layer context KV caches (and the attention partial buffers) to hold at least `required`
	 * positions, doubling up to maxGlobalPositions. Existing context is copied across; queued work on the old caches
	 * finishes first. Host commits call this themselves; call it before encoding a GPU commit that would pass the
	 * current capacity.
	 */
	async ensureContextCapacity(required: number): Promise<void> {
		this.assertIdle();
		await this.ensureContextCapacityInternal(required, false);
	}

	private async ensureContextCapacityInternal(required: number, allowLockedCaller: boolean): Promise<void> {
		if (!Number.isSafeInteger(required) || required < 0 || required > this.maxGlobalPositions) {
			throw new RangeError(`Context of ${required} positions is outside 0..${this.maxGlobalPositions}`);
		}
		// Writes that fit must still wait for an in-flight copy before choosing their destination.
		while (this.globalGrowth || required > this.allocatedGlobalPositions) {
			if (this.destroyed) throw new Error("InklingDFlareDrafter has been destroyed");
			if (!this.globalGrowth) {
				if (!allowLockedCaller) this.assertIdle();
				this.assertNoPendingGpuCommit();
				this.globalGrowth = this.growGlobalPositions(required);
			}
			const growth = this.globalGrowth;
			try {
				await growth;
			} finally {
				if (this.globalGrowth === growth) this.globalGrowth = null;
			}
		}
		if (this.destroyed) throw new Error("InklingDFlareDrafter has been destroyed");
	}

	private async growGlobalPositions(required: number): Promise<void> {
		const cfg = this.config;
		const startResetEpoch = this.resetEpoch;
		let next = this.allocatedGlobalPositions;
		while (next < required) next += Math.min(next, this.maxGlobalPositions - next);
		const maxChunks = this.partChunkCapacity(next);
		const wordsPerRow = this.draftKvFormat === "q4" ? DFLARE_Q4_KV_WORDS_PER_ROW : HEAD_DIM / 2;
		const bytesPerPos = cfg.numKvHeads * wordsPerRow * 4;
		const stateUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
		const fresh: GPUBuffer[] = [];
		const replacements: { l: number; k: GPUBuffer; v: GPUBuffer }[] = [];
		const pendingScopes: DualErrorScopePair[] = [];
		const make = (size: number, usage: GPUBufferUsageFlags) => {
			if (size > this.device.limits.maxBufferSize || size > this.device.limits.maxStorageBufferBindingSize) {
				throw new RangeError(`Drafter context buffer of ${size} bytes exceeds this device's storage-buffer limit`);
			}
			const b = this.device.createBuffer({ size: Math.max(4, alignUp4(size)), usage });
			fresh.push(b);
			return b;
		};
		let partOut!: GPUBuffer;
		let partLse!: GPUBuffer;
		let nextLayerBgs: BakedLayerDraftBgs[];
		try {
			runScoped(this.device, pendingScopes, () => {
				partOut = make(cfg.blockSize * cfg.numHeads * maxChunks * HEAD_DIM * 4, GPUBufferUsage.STORAGE);
				partLse = make(cfg.blockSize * cfg.numHeads * maxChunks * 2 * 4, GPUBufferUsage.STORAGE);
				const enc = this.device.createCommandEncoder({ label: "dspark_kv_grow" });
				this.layers.forEach((ly, l) => {
					if (ly.isSliding) return;
					const k = make(next * bytesPerPos, stateUsage);
					const v = make(next * bytesPerPos, stateUsage);
					enc.copyBufferToBuffer(this.kCtxBufs[l]!, 0, k, 0, this.kCtxBufs[l]!.size);
					enc.copyBufferToBuffer(this.vCtxBufs[l]!, 0, v, 0, this.vCtxBufs[l]!.size);
					replacements.push({ l, k, v });
				});
				this.device.queue.submit([enc.finish()]);
			});
			await drainGpu(this.device, pendingScopes, undefined, "InklingDFlareDrafter.growGlobalPositions");
			if (this.destroyed) throw new Error("InklingDFlareDrafter has been destroyed");

			// If reset() ran while the copy was in flight, clear the replacement KV buffers before installing them so
			// pre-reset context data is never resurrected.
			if (this.resetEpoch !== startResetEpoch && replacements.length > 0) {
				const clearEnc = this.device.createCommandEncoder({ label: "dspark_kv_grow" });
				for (const r of replacements) {
					clearEnc.clearBuffer(r.k);
					clearEnc.clearBuffer(r.v);
				}
				this.device.queue.submit([clearEnc.finish()]);
			}

			// Build replacement bind groups before mutating any state so bind-group errors roll back cleanly.
			const replacementByLayer = new Map<number, { k: GPUBuffer; v: GPUBuffer }>();
			for (const r of replacements) replacementByLayer.set(r.l, { k: r.k, v: r.v });
			nextLayerBgs = this.layers.map((_, l) => {
				const rep = replacementByLayer.get(l);
				const attnSlice: BufferSlice = { buffer: this.draftDynUniformBuf, offset: (2 + l) * this.uAlign, size: 32 };
				return {
					...this.bakedLayerBgs[l]!,
					...this.layerAttnBgs(
						l,
						attnSlice,
						rep ? rep.k : this.kCtxBufs[l]!,
						rep ? rep.v : this.vCtxBufs[l]!,
						partOut,
						partLse,
					),
				};
			});
		} catch (error) {
			destroyBuffers(fresh);
			throw error;
		}

		const retired = new Set<GPUBuffer>([this.partOutBuf, this.partLseBuf]);
		for (const r of replacements) {
			retired.add(this.kCtxBufs[r.l]!).add(this.vCtxBufs[r.l]!);
			this.kCtxBufs[r.l] = r.k;
			this.vCtxBufs[r.l] = r.v;
		}
		this.partOutBuf = partOut;
		this.partLseBuf = partLse;
		this.allocatedGlobalPositions = next;
		this.ownedBuffers.push(...fresh);
		for (let i = this.ownedBuffers.length - 1; i >= 0; i--) {
			if (retired.has(this.ownedBuffers[i]!)) this.ownedBuffers.splice(i, 1);
		}
		for (let l = 0; l < nextLayerBgs.length; l++) {
			this.bakedLayerBgs[l] = nextLayerBgs[l]!;
		}
		this.bakedCommitCache.clear();
		if (this.activeExports > 0) {
			// Active exportState() reads may still copy from retired global KV buffers; free once all exports settle.
			this.retiredPendingExportBuffers.push(...retired);
		} else {
			destroyBuffers(retired);
		}
	}

	private bg(pipe: GPUComputePipeline, entries: [number, GPUBuffer | BufferSlice][]): GPUBindGroup {
		return this.device.createBindGroup({
			layout: pipe.getBindGroupLayout(0),
			entries: entries.map(([binding, res]) =>
				"buffer" in res
					? { binding, resource: { buffer: res.buffer, offset: res.offset, size: res.size } }
					: { binding, resource: { buffer: res } },
			),
		});
	}

	private makeUniform(data: ArrayBuffer | ArrayBufferView): GPUBuffer {
		const ab = data instanceof ArrayBuffer ? data : toOwnedArrayBuffer(data);
		const b = this.device.createBuffer({
			size: Math.max(16, alignUp4(ab.byteLength)),
			usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
		});
		this.device.queue.writeBuffer(b, 0, ab);
		return b;
	}

	private assertIdle(): void {
		if (this.destroyed) throw new Error("InklingDFlareDrafter has been destroyed");
		if (this.busy) throw new Error("InklingDFlareDrafter is busy");
		if (this.importInFlight) throw new Error("InklingDFlareDrafter state import is already in progress");
	}

	private assertNoPendingGpuCommit(): void {
		if (this.pendingGpuCommitRows) throw new Error("A GPU-sourced commit is awaiting advanceContext()");
	}

	private assertNoGlobalGrowth(): void {
		if (this.globalGrowth) {
			throw new Error("Drafter context growth is in progress; await ensureContextCapacity() first");
		}
	}

	/** Most rows one commit dispatch may write: distinct dispatches keep two writers off one sliding-window ring slot. */
	private commitWidth(): number {
		const cfg = this.config;
		return cfg.localLayerIds.length ? Math.min(cfg.blockSize, cfg.slidingWindowSize) : cfg.blockSize;
	}

	private destroyDeferredUniforms(includePendingDraft: boolean): void {
		destroyBuffers(this.deferredUniforms.splice(0));
		if (includePendingDraft) {
			destroyBuffers(this.pendingDraftUniforms.splice(0));
		}
	}

	private resetUnlocked(): void {
		this.resetEpoch++;
		this.ctxLen = 0;
		this.pendingGpuCommitRows = 0;
		this.destroyDeferredUniforms(true);
		this.stateSnapshots?.invalidateAll();
		const enc = this.device.createCommandEncoder({ label: "dspark_reset" });
		for (let l = 0; l < this.config.numLayers; l++) {
			enc.clearBuffer(this.kCtxBufs[l]!);
			enc.clearBuffer(this.vCtxBufs[l]!);
		}
		enc.clearBuffer(this.lastTapsBuf);
		this.device.queue.submit([enc.finish()]);
	}

	reset(): void {
		this.assertIdle();
		this.resetUnlocked();
	}

	/**
	 * Copy the context state at `contextLength` (sliding-layer KV rings and the last committed taps) to a new GPU
	 * buffer. Global-layer context KV is position-indexed and stays in place, so the snapshot stays restorable until
	 * reset() or a restore to an earlier position. Await `snapshot.ready` before restoring; `destroy()` frees it.
	 */
	captureState(): InklingStateSnapshot {
		this.assertIdle();
		this.assertNoPendingGpuCommit();
		this.stateSnapshots ??= new InklingStateSnapshots(this.device, "InklingDFlareDrafter");
		return this.stateSnapshots.capture(this.ctxLen, this.stateSources());
	}

	/** Throws where `restoreState(snapshot)` would on the drafter's side, before anything is written. */
	validateRestoreState(snapshot: InklingStateSnapshot): void {
		this.assertIdle();
		this.assertNoPendingGpuCommit();
		if (!this.stateSnapshots) throw new Error("InklingDFlareDrafter: snapshot was not captured by this drafter");
		const snapshots: InklingStateSnapshots = this.stateSnapshots;
		snapshots.validateRestore(snapshot);
	}

	/** Resume at a snapshot taken by `captureState`; later snapshots become invalid. */
	restoreState(snapshot: InklingStateSnapshot): void {
		this.validateRestoreState(snapshot);
		this.ctxLen = this.stateSnapshots!.restore(snapshot);
	}

	/** Copy a valid snapshot's context state to the CPU: global-layer KV prefix plus its sliding rings and taps. */
	async exportState(snapshot: InklingStateSnapshot): Promise<InklingExportedState> {
		if (this.destroyed) throw new Error("InklingDFlareDrafter has been destroyed");
		if (!this.stateSnapshots) throw new Error("InklingDFlareDrafter: snapshot was not captured by this drafter");
		while (this.globalGrowth) {
			const growth = this.globalGrowth;
			await growth.catch(() => {});
			if (this.globalGrowth === growth) break;
		}
		if (this.destroyed) throw new Error("InklingDFlareDrafter has been destroyed");
		this.activeExports++;
		try {
			const exported = await this.stateSnapshots.exportSnapshot(
				snapshot,
				this.stateLayout(),
				this.exportGlobals(snapshot.position),
				() => {
					if (this.destroyed) throw new Error("InklingDFlareDrafter has been destroyed");
				},
			);
			if (this.destroyed) throw new Error("InklingDFlareDrafter has been destroyed");
			return exported;
		} catch (err) {
			if (this.destroyed) throw new Error("InklingDFlareDrafter has been destroyed", { cause: err });
			throw err;
		} finally {
			this.activeExports--;
			if (this.activeExports === 0 && this.retiredPendingExportBuffers.length > 0) {
				destroyBuffers(this.retiredPendingExportBuffers.splice(0));
			}
		}
	}

	/** Lower bound while the global cache is growing; the existing buffers describe a valid snapshot. */
	exportBytes(snapshot?: InklingStateSnapshot): number {
		const bytes = snapshot?.bytes ?? this.stateSources().reduce((sum, buffer) => sum + buffer.size, 0);
		return this.exportGlobals(snapshot?.position ?? this.ctxLen).reduce((sum, range) => sum + range.bytes, bytes);
	}

	exportCurrentBytes(): number {
		return this.exportBytes();
	}

	private exportGlobals(position: number) {
		return this.globalCtxBuffers().map((buffer) => ({
			buffer,
			bytes: kvPrefixBytes(buffer, this.allocatedGlobalPositions, position, false),
		}));
	}

	/**
	 * Throws where `importState(state)` would, before anything is grown or written (so a composed loop can reject an
	 * incompatible drafter state before touching the target).
	 */
	validateImportState(state: InklingExportedState): void {
		this.assertIdle();
		this.assertNoPendingGpuCommit();
		if (!Number.isSafeInteger(state.position) || state.position < 0 || state.position > this.maxGlobalPositions) {
			throw new RangeError(`InklingDFlareDrafter: exported position ${state.position} exceeds maxGlobalPositions`);
		}
		if (state.engine !== "InklingDFlareDrafter" || state.layout !== this.stateLayout()) {
			throw new Error("InklingDFlareDrafter: exported state is for a different engine or layout");
		}
		const globals = this.globalCtxBuffers();
		if (!Array.isArray(state.parts) || state.parts.length !== globals.length + 1) {
			throw new Error(`InklingDFlareDrafter: exported state has ${Array.isArray(state.parts) ? state.parts.length : 0} parts`);
		}
		const expectedSnap = this.stateSources().reduce((sum, buffer) => sum + buffer.size, 0);
		const snapPart = state.parts[globals.length];
		if (!(snapPart instanceof Uint8Array) || snapPart.byteLength !== expectedSnap) {
			throw new Error("InklingDFlareDrafter: exported state bytes do not match the engine");
		}
		const paddedPos = Math.ceil(state.position / 8) * 8;
		for (let i = 0; i < globals.length; i++) {
			const buffer = globals[i]!;
			const part = state.parts[i];
			const partLen = part instanceof Uint8Array ? part.byteLength : -1;
			const slotBytes = buffer.size / this.allocatedGlobalPositions;
			const minimum = state.position * slotBytes;
			const maximum = paddedPos * slotBytes;
			if (
				!Number.isSafeInteger(partLen) ||
				partLen % 4 !== 0 ||
				partLen < minimum ||
				partLen > maximum ||
				partLen % slotBytes !== 0
			) {
				throw new Error("InklingDFlareDrafter: exported KV prefix length does not match the saved position");
			}
		}
	}

	/**
	 * Load a state from `exportState` (same layout, enough positions), growing the context caches first if needed;
	 * snapshots above `preserveSnapshotsThrough` become invalid.
	 */
	async importState(state: InklingExportedState, preserveSnapshotsThrough?: number): Promise<void> {
		this.validateImportState(state);
		this.importInFlight = true;
		try {
			// Exported prefixes cover whole groups of 8 positions.
			await this.ensureContextCapacityInternal(Math.min(this.maxGlobalPositions, Math.ceil(state.position / 8) * 8), true);
			if (this.destroyed) throw new Error("InklingDFlareDrafter has been destroyed");
			this.stateSnapshots ??= new InklingStateSnapshots(this.device, "InklingDFlareDrafter");
			await this.stateSnapshots.importStateChecked(
				state,
				this.stateLayout(),
				this.globalCtxBuffers(),
				this.stateSources(),
				{
					slots: this.allocatedGlobalPositions,
					blockedBy8: false,
				},
				() => {
					if (!this.destroyed) this.resetUnlocked();
				},
				(position) => {
					if (!this.destroyed) this.ctxLen = position;
				},
				preserveSnapshotsThrough,
			);
		} finally {
			this.importInFlight = false;
		}
	}

	/** Buffers `captureState` copies: sliding-layer context KV rings and the last committed taps. */
	private stateSources(): GPUBuffer[] {
		const sources: GPUBuffer[] = [];
		this.layers.forEach((ly, l) => {
			if (ly.isSliding) sources.push(this.kCtxBufs[l]!, this.vCtxBufs[l]!);
		});
		sources.push(this.lastTapsBuf);
		return sources;
	}

	private globalCtxBuffers(): GPUBuffer[] {
		const out: GPUBuffer[] = [];
		this.layers.forEach((ly, l) => {
			if (!ly.isSliding) out.push(this.kCtxBufs[l]!, this.vCtxBufs[l]!);
		});
		return out;
	}

	private stateLayout(): string {
		const layers = this.layers.map((ly, l) =>
			ly.isSliding ? `s${this.kCtxBufs[l]!.size}` : `g${this.kCtxBufs[l]!.size / this.allocatedGlobalPositions}`,
		);
		// F16 keeps the layout string it had before draftKvFormat existed, so saved states and published seeds still import.
		const kv = this.draftKvFormat === "f16" ? "" : `${this.draftKvFormat}:`;
		return `dflare:${kv}${layers.join(",")}:taps${this.lastTapsBuf.size}`;
	}

	/**
	 * Commit `count` accepted target positions' 4-tap stacks (`taps4`: `[count, 4, H]`) into the
	 * 3-layer DFlare context KV cache. Call this strictly with the target's accepted prefix count
	 * (`committed = 1..K`) so the drafter KV cache never drifts on speculative rollback!
	 */
	async commitContextTaps(taps4: Float32Array, count: number, opts: { noWait?: boolean } = {}): Promise<void> {
		this.assertIdle();
		this.assertNoPendingGpuCommit();
		validateCommitRequest(this.config, this.maxGlobalPositions, this.ctxLen, taps4, count);
		const noWait = opts.noWait === true;
		this.busy = true;
		let submitted = false;
		let completedOk = false;
		try {
			if (this.globalGrowth || this.ctxLen + count > this.allocatedGlobalPositions) {
				await this.ensureContextCapacityInternal(this.ctxLen + count, true);
			}
			if (this.destroyed) throw new Error("InklingDFlareDrafter has been destroyed");
			this.assertNoPendingGpuCommit();
			validateCommitRequest(this.config, this.maxGlobalPositions, this.ctxLen, taps4, count);
			// Uniforms from earlier no-wait drafts/commits belong to already-queued work (see draftBlock).
			this.destroyDeferredUniforms(true);
			const width = this.commitWidth();
			const stride = this.config.numTaps * this.config.hiddenSize;
			for (let i = 0; i < count; i += width) {
				const n = Math.min(width, count - i);
				submitted = true;
				await this.commitChunk(taps4.subarray(i * stride, (i + n) * stride), n, noWait);
			}
			completedOk = true;
		} finally {
			// With noWait the commit is only queued: later drafter work on the same queue runs after it.
			if (!noWait && submitted && !completedOk) await this.device.queue.onSubmittedWorkDone().catch(() => {});
			this.busy = false;
		}
	}

	private gpuTapBuffers(tapBufs: ReadonlyMap<number, GPUBuffer>, tapIds: readonly number[], n: number): GPUBuffer[] {
		const cfg = this.config;
		if (tapIds.length !== cfg.numTaps) throw new RangeError(`tapIds must list ${cfg.numTaps} taps`);
		const rowBytes = cfg.hiddenSize * 4;
		return tapIds.map((id) => {
			const b = tapBufs.get(id);
			if (!b) throw new RangeError(`Missing tap buffer for id ${id}`);
			if (b.size < n * rowBytes) throw new RangeError(`Tap buffer ${id} holds fewer than ${n} rows`);
			if (!(b.usage & GPUBufferUsage.COPY_SRC)) throw new RangeError(`Tap buffer ${id} lacks COPY_SRC usage`);
			return b;
		});
	}

	/** Allocate once before target submission. A prompt commits every row, in sliding-ring order. */
	prepareWideTapCommit(tapIds: readonly number[]): ((tapBufs: ReadonlyMap<number, GPUBuffer>, rows: number) => void) | undefined {
		if (!this.useFastQ4Drafter) return;
		this.assertIdle();
		const maxRows = 512; // InklingSpecEngine.MAX_WIDE_PREFILL_TOKENS
		const step = Math.min(8, this.commitWidth());
		const rowBytes = this.config.hiddenSize * 4;
		const ropeBytes = HEAD_DIM * 4;
		const stride = (this.config.numLayers - 1) * this.uAlign + 32;
		if (!this.wideCommitUpload) {
			const data = new ArrayBuffer(maxRows * ropeBytes + Math.ceil(maxRows / step) * stride);
			const buffer = this.device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
			this.ownedBuffers.push(buffer);
			this.wideCommitUpload = { data, buffer };
		}
		const { data, buffer } = this.wideCommitUpload;
		return (tapBufs, rows) => {
			this.assertIdle();
			this.assertNoPendingGpuCommit();
			this.assertNoGlobalGrowth();
			if (!Number.isSafeInteger(rows) || rows < 1 || rows > maxRows || this.ctxLen + rows > this.allocatedGlobalPositions) {
				throw new RangeError("Wide commit must fit the current context and contain 1..512 rows");
			}
			const taps = this.gpuTapBuffers(tapBufs, tapIds, rows);
			this.destroyDeferredUniforms(false);
			// Queue writes to shared uniforms would all precede the first pass. Stage the per-slice
			// positions together and copy each slice into the existing bindings just before use.
			const params = rows * ropeBytes;
			this.fillRopeCosSin(new Float32Array(data, 0, rows * HEAD_DIM), this.ctxLen, rows);
			for (let i = 0; i < rows; i += step) {
				const dst = new Uint8Array(data, params + (i / step) * stride, stride);
				dst.fill(0); // On shorter chunks this range may still contain rotary data between uniforms.
				this.fillCommitLayers(dst, Math.min(step, rows - i), this.ctxLen + i, 0);
			}
			this.device.queue.writeBuffer(buffer, 0, data, 0, params + Math.ceil(rows / step) * stride);
			// Let the GPU start while we encode the rest. A single 512-row submit delayed completion.
			const rowsPerSubmit = 4 * step;
			let enc = this.device.createCommandEncoder({ label: "dspark_prefill_commit" });
			for (let i = 0; i < rows; i += step) {
				if (i > 0 && i % rowsPerSubmit === 0) {
					this.device.queue.submit([enc.finish()]);
					enc = this.device.createCommandEncoder({ label: "dspark_prefill_commit" });
				}
				const count = Math.min(step, rows - i);
				enc.copyBufferToBuffer(buffer, i * ropeBytes, this.commitCosSinBuf, 0, count * ropeBytes);
				enc.copyBufferToBuffer(buffer, params + (i / step) * stride, this.commitDynUniformBuf, this.uAlign, stride);
				for (let r = 0; r < count; r++) {
					for (let t = 0; t < taps.length; t++) {
						enc.copyBufferToBuffer(taps[t]!, (i + r) * rowBytes, this.tapsUploadBuf, (r * taps.length + t) * rowBytes, rowBytes);
					}
				}
				const pass = enc.beginComputePass();
				this.encodeCommitLayersFast(pass, count, null);
				pass.end();
			}
			// Only the next draft consumes lastTaps, after the entire prompt chunk.
			for (let t = 0; t < taps.length; t++) {
				enc.copyBufferToBuffer(taps[t]!, (rows - 1) * rowBytes, this.lastTapsBuf, t * rowBytes, rowBytes);
			}
			this.device.queue.submit([enc.finish()]);
			this.ctxLen += rows;
		};
	}

	/**
	 * Encode a context commit whose taps and committed count stay on the GPU (stage 2 of the GPU-chained step) into
	 * the caller's `enc`, typically the target's verify encoder after its accept state is written. Rows `[0, numRows)`
	 * of each tap are copied into the upload buffer; a prep kernel then reads `committed`, writes the indirect args for
	 * the unchanged context-KV write (so rows `>= committed` never reach the sliding-window ring) and copies row
	 * `committed - 1` into the last-taps buffer. Nothing is submitted here. The context length moves only when the
	 * caller, after submitting `enc` and reading the count back, calls `advanceContext(committed)`; no other drafter
	 * call is allowed in between (`reset()` abandons the pending commit). Unlike `commitContextTaps`, the taps are not
	 * checked for finiteness, because they never reach the CPU.
	 */
	encodeCommitFromGpu(enc: GPUCommandEncoder, src: GpuCommitSource): void {
		this.assertIdle();
		this.assertNoPendingGpuCommit();
		if (this.globalGrowth) throw new Error("Drafter context growth is in progress; await ensureContextCapacity() before encoding a GPU commit");
		const cfg = this.config;
		const H = cfg.hiddenSize;
		const n = src.numRows;
		const width = this.commitWidth();
		if (!Number.isInteger(n) || n < 1 || n > width) throw new RangeError(`numRows (${n}) must be an integer in 1..${width}`);
		if (this.ctxLen + n > this.maxGlobalPositions) throw new RangeError("Commit exceeds global context capacity");
		if (this.ctxLen + n > this.allocatedGlobalPositions) {
			throw new RangeError("Commit exceeds the allocated context; await ensureContextCapacity() before encoding it");
		}
		const taps = this.gpuTapBuffers(src.tapBufs, src.tapIds, n);
		const rowBytes = H * 4;
		const { buffer: cBuf, offset: cOff } = src.committed;
		if (!Number.isInteger(cOff) || cOff < 0 || cOff % 4 !== 0 || cOff + 4 > cBuf.size) {
			throw new RangeError("committed must be a 4-byte-aligned u32 inside its buffer");
		}
		if (!(cBuf.usage & GPUBufferUsage.STORAGE)) throw new RangeError("committed buffer lacks STORAGE usage");
		// Uniforms from earlier submitted legacy drafts/commits belong to already-submitted work;
		// keep `pendingDraftUniforms` alive because `encodeDraftBlock` may share this unsubmitted batch.
		this.destroyDeferredUniforms(false);

		const prep = this.gpuCommitPrepPipe;
		const indirect = this.gpuCommitIndirectBuf;
		for (let r = 0; r < n; r++) {
			for (let t = 0; t < taps.length; t++) {
				enc.copyBufferToBuffer(taps[t]!, r * rowBytes, this.tapsUploadBuf, (r * cfg.numTaps + t) * rowBytes, rowBytes);
			}
		}
		const rowWords = cfg.numTaps * H;
		if (this.useFastQ4Drafter) {
			this.fillRopeCosSin(this.commitCosSinStaging, this.ctxLen, n);
			this.device.queue.writeBuffer(this.commitCosSinBuf, 0, this.commitCosSinStaging.buffer as ArrayBuffer, 0, n * HEAD_DIM * 4);
			this.writeCommitDynamicUniforms(n, this.ctxLen, new Uint32Array([n, rowWords, cfg.numKvHeads, cOff / 4, cfg.numKvHeads * cfg.headDim, H, 0, 0]));
			const pass = enc.beginComputePass(src.timestampWrites ? { timestampWrites: src.timestampWrites } : undefined);
			pass.setPipeline(prep);
			pass.setBindGroup(0, this.getGpuCommitPrepBg(cBuf));
			pass.dispatchWorkgroups(Math.ceil(rowWords / 256));
			this.encodeCommitLayersFast(pass, n, indirect);
			pass.end();
			this.pendingGpuCommitRows = n;
			return;
		}
		const tmpUniforms: GPUBuffer[] = [];
		const u = (ab: ArrayBuffer | ArrayBufferView) => {
			const b = this.makeUniform(ab);
			tmpUniforms.push(b);
			return b;
		};
		try {
			this.device.queue.writeBuffer(this.commitCosSinBuf, 0, toOwnedArrayBuffer(computeRopeCosSin(this.ctxLen, n, cfg.ropeTheta)));
			const pass = enc.beginComputePass(src.timestampWrites ? { timestampWrites: src.timestampWrites } : undefined);
			pass.setPipeline(prep);
			pass.setBindGroup(
				0,
				this.bg(prep, [
					[0, u(new Uint32Array([n, rowWords, cfg.numKvHeads, cOff / 4, cfg.numKvHeads * cfg.headDim, H, 0, 0]))],
					[1, cBuf],
					[2, this.tapsUploadBuf],
					[3, this.lastTapsBuf],
					[4, indirect],
				]),
			);
			pass.dispatchWorkgroups(Math.ceil(rowWords / 256));
			this.encodeCommitLayers(pass, n, this.ctxLen, u, indirect);
			pass.end();
			this.pendingGpuCommitRows = n;
			// Released at the next drafter call, which the contract orders after the caller's submit of `enc`.
			this.deferredUniforms.push(...tmpUniforms);
		} catch (err) {
			destroyBuffers(tmpUniforms);
			throw err;
		}
	}

	/**
	 * Complete a commit encoded by `encodeCommitFromGpu`: advance the context length by the committed count the
	 * caller read back after submitting the encoder. `committed` must be in `1..numRows` of that commit.
	 */
	advanceContext(committed: number): void {
		this.assertIdle();
		const n = this.pendingGpuCommitRows;
		if (!n) throw new Error("advanceContext() needs a pending encodeCommitFromGpu() commit");
		if (!Number.isInteger(committed) || committed < 1 || committed > n) {
			throw new RangeError(`committed (${committed}) must be an integer in 1..${n}`);
		}
		this.ctxLen += committed;
		this.pendingGpuCommitRows = 0;
		if (this.pendingDraftUniforms.length > 0) {
			this.deferredUniforms.push(...this.pendingDraftUniforms.splice(0));
		}
	}

	private async commitChunk(taps4: Float32Array, count: number, noWait = false): Promise<void> {
		const cfg = this.config;
		const H = cfg.hiddenSize;
		const startPos = this.ctxLen;
		this.device.queue.writeBuffer(this.tapsUploadBuf, 0, toOwnedArrayBuffer(taps4.subarray(0, count * cfg.numTaps * H)));
		const lastOff = (count - 1) * cfg.numTaps * H;
		this.device.queue.writeBuffer(
			this.lastTapsBuf,
			0,
			toOwnedArrayBuffer(taps4.subarray(lastOff, lastOff + cfg.numTaps * H)),
		);
		if (this.useFastQ4Drafter) {
			this.fillRopeCosSin(this.commitCosSinStaging, startPos, count);
			this.device.queue.writeBuffer(this.commitCosSinBuf, 0, this.commitCosSinStaging.buffer as ArrayBuffer, 0, count * HEAD_DIM * 4);
			this.writeCommitDynamicUniforms(count, startPos, null);
			const enc = this.device.createCommandEncoder({ label: "dspark_commit" });
			const pass = enc.beginComputePass();
			this.encodeCommitLayersFast(pass, count, null);
			pass.end();
			this.device.queue.submit([enc.finish()]);
			if (!noWait) await this.device.queue.onSubmittedWorkDone();
			if (this.destroyed) throw new Error("InklingDFlareDrafter has been destroyed");
			this.ctxLen += count;
			return;
		}
		this.device.queue.writeBuffer(this.commitCosSinBuf, 0, toOwnedArrayBuffer(computeRopeCosSin(startPos, count, cfg.ropeTheta)));

		const tmpUniforms: GPUBuffer[] = [];
		let submitted = false;
		let waitedOk = false;
		try {
			const u = (ab: ArrayBuffer | ArrayBufferView) => {
				const b = this.makeUniform(ab);
				tmpUniforms.push(b);
				return b;
			};

			const enc = this.device.createCommandEncoder({ label: "dspark_commit" });
			const pass = enc.beginComputePass();
			this.encodeCommitLayers(pass, count, startPos, u, null);
			pass.end();
			this.device.queue.submit([enc.finish()]);
			submitted = true;
			if (!noWait) {
				await this.device.queue.onSubmittedWorkDone();
				waitedOk = true;
			}
			if (this.destroyed) throw new Error("InklingDFlareDrafter has been destroyed");
			this.ctxLen += count;
		} finally {
			if (noWait && submitted && !this.destroyed) {
				this.deferredUniforms.push(...tmpUniforms.splice(0));
			} else {
				if (submitted && !waitedOk) await this.device.queue.onSubmittedWorkDone().catch(() => {});
				destroyBuffers(tmpUniforms);
			}
		}
	}

	/**
	 * Encode the per-layer context-KV commit of `count` rows staged in `tapsUploadBuf` at positions `startPos..`.
	 * With `indirect`, the KV write runs `dispatchWorkgroupsIndirect(indirect, 0)` instead of `(numKvHeads, count)`,
	 * so a GPU-held row count can stop rejected rows from reaching the caches.
	 */
	private encodeCommitLayers(
		pass: GPUComputePassEncoder,
		count: number,
		startPos: number,
		u: (ab: ArrayBuffer | ArrayBufferView) => GPUBuffer,
		indirect: GPUBuffer | null,
	): void {
		const cfg = this.config;
		const H = cfg.hiddenSize;
		const kvDim = cfg.numKvHeads * cfg.headDim;
		// The GPU path must choose the same Q4 arithmetic branch as the host commit.
		const matU = this.drafterFormat === "q4"
			? indirect ?? u(q4BlockMatmulParams(kvDim, H, count))
			: u(blockMatmulParams(kvDim, H, count));

		for (let l = 0; l < cfg.numLayers; l++) {
			const ly = this.layers[l]!;
			const mixU = u(mixRmsParams(count, H, l, cfg.rmsEps));
			pass.setPipeline(this.dflarePipes.mixRmsNorm);
			pass.setBindGroup(
				0,
				this.bg(this.dflarePipes.mixRmsNorm, [
					[0, mixU],
					[1, this.tapsUploadBuf],
					[2, this.fuseAlphaBuf],
					[3, ly.dflareNorm],
					[4, this.ctxFeatBuf],
				]),
			);
			pass.dispatchWorkgroups(count);

			if (this.drafterFormat === "q4") {
				const q4 = ly.q4!;
				const kvWg = q4DrafterWorkgroups(kvDim);
				pass.setPipeline(this.q4Pipes!.blockMatmul);
				pass.setBindGroup(
					0,
					this.bg(this.q4Pipes!.blockMatmul, [
						[0, matU],
						[1, q4.kProjCtx.lo4],
						[2, q4.kProjCtx.meta],
						[3, this.ctxFeatBuf],
						[4, this.kCtxRawBuf],
					]),
				);
				pass.dispatchWorkgroups(kvWg);

				pass.setBindGroup(
					0,
					this.bg(this.q4Pipes!.blockMatmul, [
						[0, matU],
						[1, q4.vProjCtx.lo4],
						[2, q4.vProjCtx.meta],
						[3, this.ctxFeatBuf],
						[4, this.vCtxRawBuf],
					]),
				);
				pass.dispatchWorkgroups(kvWg);
			} else {
				pass.setPipeline(this.dflarePipes.matmul);
				pass.setBindGroup(
					0,
					this.bg(this.dflarePipes.matmul, [
						[0, matU],
						[1, ly.kProjCtx],
						[2, this.ctxFeatBuf],
						[3, this.kCtxRawBuf],
					]),
				);
				pass.dispatchWorkgroups(Math.ceil(kvDim / 4));

				pass.setBindGroup(
					0,
					this.bg(this.dflarePipes.matmul, [
						[0, matU],
						[1, ly.vProjCtx],
						[2, this.ctxFeatBuf],
						[3, this.vCtxRawBuf],
					]),
				);
				pass.dispatchWorkgroups(Math.ceil(kvDim / 4));
			}

			const ring = ly.isSliding ? cfg.slidingWindowSize : 0;
			const wrU = u(qkRopeCtxParams(count, cfg.numKvHeads, startPos, ring, cfg.rmsEps, cfg.ropeTheta));
			pass.setPipeline(this.writeCtxKvPipe(l));
			pass.setBindGroup(
				0,
				this.bg(this.writeCtxKvPipe(l), [
					[0, wrU],
					[1, this.kCtxRawBuf],
					[2, this.vCtxRawBuf],
					[3, ly.kNormCtx],
					[4, this.commitCosSinBuf],
					[5, this.kCtxBufs[l]!],
					[6, this.vCtxBufs[l]!],
				]),
			);
			if (indirect) pass.dispatchWorkgroupsIndirect(indirect, GPU_COMMIT_KV_ARGS_OFFSET);
			else pass.dispatchWorkgroups(cfg.numKvHeads, count);
		}
	}

	/**
	 * Add the target's sampling noise (see `InklingSpecEngine.setSampling`) to each screened candidate before the
	 * fold keeps its block winner, so drafts keep matching the target's sampled picks. Only the default fast screened
	 * path samples; other draft paths stay greedy, which is still exact but accepts fewer drafts. The first sampled call
	 * compiles the sampled fold and rejects if it fails, leaving the drafter greedy.
	 */
	async setSampling(s: InklingSampling | null): Promise<void> {
		if (this.destroyed) throw new Error("InklingDFlareDrafter has been destroyed");
		const next = snapshotSampling(s);
		const epoch = ++this.samplingEpoch;
		this.sampling = null;
		if (next && !this.sampledFold && this.foldEntries.length > 0) {
			const isQ4 = this.drafterFormat === "q4";
			const binding = isQ4 ? 7 : 8;
			// The same subgroup variant as the greedy fold pipeline.
			const code = isQ4
				? sampledScreenedFoldWGSL(q4ScreenedFoldWGSL(this.q4Pipes!.usesSubgroups),
					"@group(0) @binding(6) var<storage, read_write> BlockBest: array<vec2<u32>>;", binding, { logitA: "vA", logitB: "vB" })
				: sampledScreenedFoldWGSL(screenedFoldPlusHoWGSL(this.usesFastChunkTopKSubgroups),
					"@group(0) @binding(7) var<storage, read_write> BlockBest: array<vec2<u32>>;", binding, { logit: "v" });
			const pipe = await compileSampledPipeline(this.device, "dflare_screened_fold_sampled", code);
			if (this.destroyed) throw new Error("InklingDFlareDrafter has been destroyed");
			if (this.sampledFold) {
				if (epoch === this.samplingEpoch) this.sampling = next;
				return;
			}
			const steps = this.foldEntries.length;
			const pendingScopes: DualErrorScopePair[] = [];
			let params: GPUBuffer | null = null;
			let bgs: GPUBindGroup[];
			try {
				bgs = runScoped(this.device, pendingScopes, () => {
					params = this.device.createBuffer({
						size: steps * this.uAlign,
						usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
					});
					return this.foldEntries.map((entries, b) =>
						this.bg(pipe, [...entries, [binding, { buffer: params!, offset: b * this.uAlign, size: SAMPLE_PARAMS_BYTES }]]),
					);
				});
				await drainGpu(this.device, pendingScopes, undefined, "InklingDFlareDrafter.setSampling");
			} catch (err) {
				destroyResourceSafely(params);
				throw err;
			}
			if (this.destroyed) {
				destroyResourceSafely(params);
				throw new Error("InklingDFlareDrafter has been destroyed");
			}
			if (this.sampledFold) {
				destroyResourceSafely(params);
				if (epoch === this.samplingEpoch) this.sampling = next;
				return;
			}
			this.ownedBuffers.push(params!);
			this.sampledFold = { pipe, params: params!, stage: new ArrayBuffer(steps * this.uAlign), bgs };
		}
		if (epoch === this.samplingEpoch) this.sampling = next;
	}

	/**
	 * Encode the complete 3-layer DFlare block + Recurrent Markov Head into a caller-owned `GPUCommandEncoder`
	 * without calling `queue.submit()`, so `InklingSpecLoop` can submit `[draftEnc, verifyEnc+commit]` in one
	 * GPU submission. Writes only `prevTokBuf`, `cosSinBuf`, and `draftDynUniformBuf` (disjoint from
	 * `encodeCommitFromGpu`'s `commitCosSinBuf` and `commitDynUniformBuf`).
	 */
	encodeDraftBlock(
		enc: GPUCommandEncoder,
		anchorToken: number,
		numDraft: number,
		withTimestamps = false,
	): { buffer: GPUBuffer; offset: number; size: number } {
		this.assertIdle();
		this.assertNoPendingGpuCommit();
		this.assertNoGlobalGrowth();
		const cfg = this.config;
		validateDraftRequest(cfg, anchorToken, numDraft);
		if (this.draftVocabMapBuf && !this.useFastQ4Drafter) {
			throw new RangeError("draftVocab needs the fast Q4 screened drafter without readFirstLogits");
		}
		this.destroyDeferredUniforms(true);
		const tmpUniforms: GPUBuffer[] = [];
		try {
			this.encodeDraftBlockInto(enc, anchorToken, numDraft, this.useScreenedVocab, withTimestamps, tmpUniforms);
		} catch (err) {
			destroyBuffers(tmpUniforms);
			throw err;
		}
		if (tmpUniforms.length > 0) this.pendingDraftUniforms.push(...tmpUniforms);
		return { buffer: this.outTokBuf, offset: 0, size: numDraft * 4 };
	}

	/** The confidence curve is fitted to the Q4 drafter's screened candidates. */
	get hasDraftConfidence(): boolean {
		return this.drafterFormat === "q4" && this.useScreenedVocab;
	}

	/** Draft `numDraft` tokens and estimate how likely the target is to accept each one once it accepts those before it.
	 * `readGpuMs` times that draft. Leave it off so ordinary decoding does not pay for timestamp queries. */
	async draftWithConfidence(
		anchorToken: number,
		numDraft: number,
		opts: { readGpuMs?: boolean } = {},
	): Promise<{ draftTokens: number[]; acceptProbs: number[]; gpuMs: number | null }> {
		if (!this.hasDraftConfidence) throw new Error("Draft confidence needs the Q4 drafter with a screened vocabulary");
		this.assertIdle();
		this.assertNoPendingGpuCommit();
		this.assertNoGlobalGrowth();
		const readGpuMs = opts.readGpuMs === true;
		const canTime = readGpuMs && this.tsQuerySet !== null && this.tsResolveBuf !== null && this.tsReadBuf !== null;
		const B = this.config.blockSize;
		const enc = this.device.createCommandEncoder({ label: "dspark_draft" });
		this.encodeDraftBlock(enc, anchorToken, numDraft, canTime);
		let submitted = false;
		let mappedOk = false;
		this.busy = true;
		try {
			enc.copyBufferToBuffer(this.outTokBuf, 0, this.outTokReadBuf, 0, 2 * B * 4);
			if (canTime) {
				enc.resolveQuerySet(this.tsQuerySet!, 0, 2, this.tsResolveBuf!, 0);
				enc.copyBufferToBuffer(this.tsResolveBuf!, 0, this.tsReadBuf!, 0, 16);
			}
			this.device.queue.submit([enc.finish()]);
			submitted = true;
			const tokenRead = this.outTokReadBuf.mapAsync(GPUMapMode.READ);
			void tokenRead.catch(() => {});
			const timestampRead = canTime && this.tsReadBuf ? this.tsReadBuf.mapAsync(GPUMapMode.READ) : null;
			if (timestampRead) void timestampRead.catch(() => {});
			// Both reads get a handler now. Waiting on the token map first left a timestamp
			// rejection unhandled while that map was still pending.
			const settled = await Promise.allSettled(timestampRead ? [tokenRead, timestampRead] : [tokenRead]);
			if (this.destroyed) throw new Error("InklingDFlareDrafter has been destroyed");
			const tokenSettled = settled[0]!;
			const timestampSettled = timestampRead ? settled[1]! : null;
			if (tokenSettled.status === "rejected") throw tokenSettled.reason;
			if (timestampSettled?.status === "rejected") throw timestampSettled.reason;
			mappedOk = true;
			const words = this.outTokReadBuf.getMappedRange().slice(0);
			unmapSafely(this.outTokReadBuf);
			const rest = new Float32Array(words, B * 4, numDraft);
			let gpuMs: number | null = null;
			if (canTime && this.tsReadBuf) {
				const ns = new BigUint64Array(this.tsReadBuf.getMappedRange());
				gpuMs = ns[1]! >= ns[0]! ? Number(ns[1]! - ns[0]!) / 1e6 : null;
				unmapSafely(this.tsReadBuf);
			}
			return {
				draftTokens: Array.from(new Uint32Array(words, 0, numDraft)),
				// Fitted to 27,391 drafted tokens of real code, prose and agent replies.
				acceptProbs: Array.from(rest, (r) => 1 / (1 + 1.9 * r ** 0.54)),
				gpuMs,
			};
		} finally {
			if (submitted && !mappedOk) await this.device.queue.onSubmittedWorkDone().catch(() => {});
			unmapSafely(this.outTokReadBuf);
			if (canTime) unmapSafely(this.tsReadBuf);
			this.destroyDeferredUniforms(true);
			this.busy = false;
		}
	}

	/**
	 * Run the complete 3-layer DFlare block + Recurrent Markov Head in ONE GPU submission,
	 * emitting `numDraft` (`1..blockSize-1`) speculative token IDs (<= 28 B readback).
	 */
	async draftBlock(
		anchorToken: number,
		numDraft: number,
		opts: { readHidden?: boolean; readFirstLogits?: boolean; gpuOnly?: boolean } = {},
	): Promise<DraftBlockResult> {
		this.assertIdle();
		this.assertNoPendingGpuCommit();
		this.assertNoGlobalGrowth();
		const cfg = this.config;
		const H = cfg.hiddenSize;
		validateDraftRequest(cfg, anchorToken, numDraft);
		if (this.draftVocabMapBuf && (!this.useFastQ4Drafter || opts.readFirstLogits)) {
			throw new RangeError("draftVocab needs the fast Q4 screened drafter without readFirstLogits");
		}
		if (opts.readFirstLogits && numDraft !== 1) throw new RangeError("readFirstLogits requires one proposal");
		const gpuOnly = opts.gpuOnly === true;
		if (gpuOnly && (opts.readHidden || opts.readFirstLogits)) {
			throw new RangeError("gpuOnly drafts cannot read back hidden states or logits");
		}
		// Any earlier gpuOnly draft was submitted before this call's commands, so its uniforms are no longer in use
		// once this call's work is queued; destroying them now only releases them after that earlier work completes.
		this.destroyDeferredUniforms(true);
		// Diagnostic logits use an exact full-vocabulary scan, including the recurrent delta.
		const screened = this.useScreenedVocab && !opts.readFirstLogits;

		this.busy = true;
		const tmpUniforms: GPUBuffer[] = [];
		let hiddenReadBuf: GPUBuffer | null = null;
		let logitsReadBuf: GPUBuffer | null = null;
		let submitted = false;
		let mappedOk = false;
		let skipCompletionWait = false;
		try {
			const wallStart = performance.now();
			const enc = this.device.createCommandEncoder({ label: "dspark_draft" });
			this.encodeDraftBlockInto(enc, anchorToken, numDraft, screened, !gpuOnly, tmpUniforms);
			if (!gpuOnly) enc.copyBufferToBuffer(this.outTokBuf, 0, this.outTokReadBuf, 0, numDraft * 4);

			if (opts.readHidden) {
				hiddenReadBuf = this.device.createBuffer({ size: numDraft * H * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
				enc.copyBufferToBuffer(this.draftHiddenBuf, H * 4, hiddenReadBuf, 0, numDraft * H * 4);
			}
			if (opts.readFirstLogits && numDraft === 1) {
				logitsReadBuf = this.device.createBuffer({
					size: cfg.unpaddedVocabSize * 4,
					usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
				});
				enc.copyBufferToBuffer(this.logitsBuf, 0, logitsReadBuf, 0, cfg.unpaddedVocabSize * 4);
			}
			const canTime = !gpuOnly && Boolean(this.tsQuerySet && this.tsResolveBuf && this.tsReadBuf);
			if (canTime) {
				enc.resolveQuerySet(this.tsQuerySet!, 0, 2, this.tsResolveBuf!, 0);
				enc.copyBufferToBuffer(this.tsResolveBuf!, 0, this.tsReadBuf!, 0, 16);
			}

			this.device.queue.submit([enc.finish()]);
			submitted = true;
			if (gpuOnly) {
				// No readback and no completion wait: the caller consumes the ids on the GPU in queue order.
				this.deferredUniforms.push(...tmpUniforms.splice(0));
				skipCompletionWait = true;
				return {
					anchorToken,
					ctxLen: this.ctxLen,
					draftTokens: [],
					gpuMs: null,
					wallMs: performance.now() - wallStart,
					draftTokenIds: { buffer: this.outTokBuf, offset: 0, size: numDraft * 4 },
				};
			}

			// Start all active readbacks together with rejection suppression so no sibling mapAsync failure can escape unhandled.
			const mapOps: Promise<void>[] = [];
			const trackMap = (buf: GPUBuffer): number => {
				const p = Promise.resolve(buf.mapAsync(GPUMapMode.READ));
				void p.catch(() => {});
				mapOps.push(p);
				return mapOps.length - 1;
			};
			const tokIdx = trackMap(this.outTokReadBuf);
			const tsIdx = canTime && this.tsReadBuf ? trackMap(this.tsReadBuf) : -1;
			const hiddenIdx = hiddenReadBuf ? trackMap(hiddenReadBuf) : -1;
			const logitsIdx = logitsReadBuf ? trackMap(logitsReadBuf) : -1;

			const settled = await Promise.allSettled(mapOps);
			if (this.destroyed) throw new Error("InklingDFlareDrafter has been destroyed");
			for (const idx of [tokIdx, tsIdx, hiddenIdx, logitsIdx]) {
				if (idx >= 0 && settled[idx]!.status === "rejected") {
					throw (settled[idx] as PromiseRejectedResult).reason;
				}
			}
			mappedOk = true;

			const draftTokens = Array.from(new Uint32Array(this.outTokReadBuf.getMappedRange(), 0, numDraft));
			unmapSafely(this.outTokReadBuf);

			let gpuMs: number | null = null;
			if (tsIdx >= 0 && this.tsReadBuf) {
				const ns = new BigUint64Array(this.tsReadBuf.getMappedRange());
				gpuMs = ns[1]! >= ns[0]! ? Number(ns[1]! - ns[0]!) / 1e6 : null;
				unmapSafely(this.tsReadBuf);
			}

			let draftHidden: Float32Array | undefined;
			if (hiddenReadBuf) {
				draftHidden = new Float32Array(hiddenReadBuf.getMappedRange()).slice();
				unmapSafely(hiddenReadBuf);
				destroyResourceSafely(hiddenReadBuf);
				hiddenReadBuf = null;
			}
			let firstStepLogits: Float32Array | undefined;
			if (logitsReadBuf) {
				firstStepLogits = new Float32Array(logitsReadBuf.getMappedRange()).slice();
				unmapSafely(logitsReadBuf);
				destroyResourceSafely(logitsReadBuf);
				logitsReadBuf = null;
			}

			return {
				anchorToken,
				ctxLen: this.ctxLen,
				draftTokens,
				gpuMs,
				wallMs: performance.now() - wallStart,
				draftHidden,
				firstStepLogits,
			};
		} finally {
			if (!skipCompletionWait) {
				if (submitted && !mappedOk) await this.device.queue.onSubmittedWorkDone().catch(() => {});
				unmapSafely(this.outTokReadBuf);
				unmapSafely(this.tsReadBuf);
			}
			unmapSafely(hiddenReadBuf);
			destroyResourceSafely(hiddenReadBuf);
			unmapSafely(logitsReadBuf);
			destroyResourceSafely(logitsReadBuf);
			destroyBuffers(tmpUniforms);
			this.busy = false;
		}
	}

	private encodeDraftBlockInto(
		enc: GPUCommandEncoder,
		anchorToken: number,
		numDraft: number,
		screened: boolean,
		withTimestamps: boolean,
		tmpUniforms: GPUBuffer[],
	): void {
		const cfg = this.config;
		const H = cfg.hiddenSize;
		const I = cfg.intermediateSize;
		const R = cfg.markovRank;
		const B = cfg.blockSize;
		const qDim = cfg.numHeads * cfg.headDim;
		const kvDim = cfg.numKvHeads * cfg.headDim;
		const useFast = this.useFastQ4Drafter;
		enc.clearBuffer(this.markovStateBuf);

		const passDesc: GPUComputePassDescriptor = {};
		if (withTimestamps && this.tsQuerySet) {
			passDesc.timestampWrites = {
				querySet: this.tsQuerySet,
				beginningOfPassWriteIndex: 0,
				endOfPassWriteIndex: 1,
			};
		}
		const pass = enc.beginComputePass(passDesc);
		const isQ4 = this.drafterFormat === "q4";

			if (useFast) {
				// Zero-alloc fast path: 1 prevTok write + 1 RoPE write + 1 packed dynamic-uniform write, 0 createBuffer, 0 createBindGroup!
				this.prevTokStaging[0] = anchorToken;
				this.device.queue.writeBuffer(this.prevTokBuf, 0, this.prevTokStaging.buffer as ArrayBuffer, 0, 4);
				this.fillRopeCosSin(this.draftCosSinStaging, this.ctxLen, B);
				this.device.queue.writeBuffer(this.cosSinBuf, 0, this.draftCosSinStaging.buffer as ArrayBuffer, 0, B * HEAD_DIM * 4);

				const uAlign = this.uAlign;
				const embAb = draftEmbedParams(anchorToken, H, B);
				this.draftDynStaging.set(new Uint8Array(embAb), 0);
				const qkAb = qkRopeBlockParams(B, cfg.numHeads, cfg.numKvHeads, this.ctxLen, cfg.rmsEps, cfg.ropeTheta);
				this.draftDynStaging.set(new Uint8Array(qkAb), uAlign);
				const layerChunks: number[] = [];
				for (let l = 0; l < cfg.numLayers; l++) {
					const ly = this.layers[l]!;
					const win = ly.isSliding ? cfg.slidingWindowSize : 0;
					const ring = ly.isSliding ? cfg.slidingWindowSize : 0;
					const span = dflareAttnSpan(this.ctxLen, this.ctxLen, win);
					const nChunks = this.attnChunks(l, span);
					layerChunks.push(nChunks);
					const attnAb = dflareAttnParams(B, cfg.numHeads, cfg.numKvHeads, this.ctxLen, this.ctxLen, win, ring, nChunks);
					this.draftDynStaging.set(new Uint8Array(attnAb), (2 + l) * uAlign);
				}
				this.device.queue.writeBuffer(this.draftDynUniformBuf, 0, this.draftDynStaging.buffer as ArrayBuffer, 0, this.draftDynStaging.byteLength);
				const sampling = this.sampling;
				const sampledFold = screened && sampling ? this.sampledFold : null;
				if (sampledFold) {
					// Draft step b predicts position ctxLen + 1 + b, the same position as target verify row b.
					for (let b = 0; b < numDraft; b++) writeSampleParams(sampledFold.stage, b * uAlign, sampling!, this.ctxLen + 1 + b);
					this.device.queue.writeBuffer(sampledFold.params, 0, sampledFold.stage, 0, numDraft * uAlign);
				}

				// 1. Build initial block embeddings
				pass.setPipeline(this.dflarePipes.buildEmbed);
				pass.setBindGroup(0, this.bakedBuildEmbedBg);
				pass.dispatchWorkgroups(Math.ceil(H / 64), B);

				const matPipe = isQ4 ? this.q4BlockMatmulFixedBPipe! : this.dflarePipes.matmul;
				const matAddPipe = isQ4 ? this.q4BlockMatmulAddFixedBPipe! : this.dflarePipes.matmulAdd;
				const qWg = isQ4 ? q4DrafterFastWorkgroups(qDim) : Math.ceil(qDim / 4);
				const kvWg = isQ4 ? q4DrafterFastWorkgroups(kvDim) : Math.ceil(kvDim / 4);
				const hWg = isQ4 ? q4DrafterFastWorkgroups(H) : Math.ceil(H / 4);
				const iWg = isQ4 ? q4DrafterFastWorkgroups(I) : Math.ceil(I / 4);

				// 2. 3-Layer DFlare Transformer Block
				for (let l = 0; l < cfg.numLayers; l++) {
					const lb = this.bakedLayerBgs[l]!;
					pass.setPipeline(this.dflarePipes.rmsNormBlock);
					pass.setBindGroup(0, lb.inNormBg);
					pass.dispatchWorkgroups(B);

					pass.setPipeline(matPipe);
					pass.setBindGroup(0, lb.qBg);
					pass.dispatchWorkgroups(qWg);
					pass.setBindGroup(0, lb.kBg);
					pass.dispatchWorkgroups(kvWg);
					pass.setBindGroup(0, lb.vBg);
					pass.dispatchWorkgroups(kvWg);

					pass.setPipeline(this.dflarePipes.blockQkRope);
					pass.setBindGroup(0, lb.qkRopeBg);
					pass.dispatchWorkgroups(cfg.numHeads + cfg.numKvHeads, B);

					const nChunks = layerChunks[l]!;
					const groupedPipe = this.groupedAttnPipe(l);
					if (groupedPipe && lb.attnGroupedBg) {
						pass.setPipeline(groupedPipe);
						pass.setBindGroup(0, lb.attnGroupedBg);
						pass.dispatchWorkgroups(cfg.numKvHeads, 1, nChunks);
						pass.setPipeline(this.dflarePipes.blockAttnCombine);
						pass.setBindGroup(0, lb.attnCombineBg);
						pass.dispatchWorkgroups(cfg.numHeads, B);
					} else if (nChunks === 1) {
						pass.setPipeline(this.blockAttnPipe(l));
						pass.setBindGroup(0, lb.attn1Bg);
						pass.dispatchWorkgroups(cfg.numHeads, B);
					} else {
						pass.setPipeline(this.blockAttnPartialPipe(l));
						pass.setBindGroup(0, lb.attnPartialBg);
						pass.dispatchWorkgroups(cfg.numHeads, B, nChunks);
						pass.setPipeline(this.dflarePipes.blockAttnCombine);
						pass.setBindGroup(0, lb.attnCombineBg);
						pass.dispatchWorkgroups(cfg.numHeads, B);
					}

					pass.setPipeline(matAddPipe);
					pass.setBindGroup(0, lb.oBg);
					pass.dispatchWorkgroups(hWg);

					pass.setPipeline(this.dflarePipes.rmsNormBlock);
					pass.setBindGroup(0, lb.postNormBg);
					pass.dispatchWorkgroups(B);

					pass.setPipeline(matPipe);
					pass.setBindGroup(0, lb.gateBg);
					pass.dispatchWorkgroups(iWg);
					pass.setBindGroup(0, lb.upBg);
					pass.dispatchWorkgroups(iWg);

					pass.setPipeline(this.dflarePipes.swiGlu);
					pass.setBindGroup(0, lb.swiBg);
					pass.dispatchWorkgroups(Math.ceil((B * I) / 64));

					pass.setPipeline(matAddPipe);
					pass.setBindGroup(0, lb.downBg);
					pass.dispatchWorkgroups(hWg);
				}

				// 3. Final RMSNorm & 4-tap fuse
				pass.setPipeline(this.dflarePipes.rmsNormBlock);
				pass.setBindGroup(0, this.bakedFinalNormBg);
				pass.dispatchWorkgroups(B);

				pass.setPipeline(this.dflarePipes.mixRmsNorm);
				pass.setBindGroup(0, this.bakedFRnnMixBg);
				pass.dispatchWorkgroups(1);

				// 4. Markov RNN static context + Recurrent Head
				const ndBgs = this.getBakedNumDraftBgs(numDraft);
				pass.setPipeline(this.markovCtxPipe);
				pass.setBindGroup(0, ndBgs.ctxBg);
				pass.dispatchWorkgroups(3 * R, numDraft);

				if (screened) {
					pass.setPipeline(this.markovAddBiasBatchPipe!);
					pass.setBindGroup(0, ndBgs.addBiasBg!);
					pass.dispatchWorkgroups(Math.ceil(H / 64), numDraft);

					pass.setPipeline(ndBgs.batchUnembedPipe!);
					pass.setBindGroup(0, ndBgs.batchUnembedBg!);
					pass.dispatchWorkgroups(isQ4 ? q4DrafterWorkgroups(this.baseVocab) : Math.ceil(this.baseVocab / 4));

					// Hoisted 2D batched ChunkTopK BEFORE the serial Markov loop (5.0x faster, 0-ULP bit-exact!)
					pass.setPipeline(this.chunkTopKFastPipe ?? this.chunkTopKPipe!);
					pass.setBindGroup(0, this.bakedChunkTopK2DBg!);
					pass.dispatchWorkgroups(SCREEN_CHUNKS, numDraft);
					if (this.candMapPipe) {
						// Candidates are subset rows; the fold and argmax index the full unembed by vocabulary id.
						pass.setPipeline(this.candMapPipe);
						pass.setBindGroup(0, this.candMapBgs[numDraft]!);
						pass.dispatchWorkgroups(Math.ceil((numDraft * SCREEN_TOTAL) / 64));
					}

					const foldPipe = isQ4 ? this.q4Pipes!.screenedFold : this.screenedFoldPipe!;
					const numFoldBlocks = isQ4 ? q4DrafterWorkgroups(SCREEN_TOTAL) : Math.ceil(SCREEN_TOTAL / 4);
					for (let b = 0; b < numDraft; b++) {
						pass.setPipeline(this.markovStepPipe);
						pass.setBindGroup(0, this.bakedStepBgs[b]!);
						pass.dispatchWorkgroups(1);

						pass.setPipeline(this.markovHiddenOutPipe);
						pass.setBindGroup(0, this.bakedHoBgScreened);
						pass.dispatchWorkgroups(Math.ceil(H / 64));

						pass.setPipeline(sampledFold ? sampledFold.pipe : foldPipe);
						pass.setBindGroup(0, sampledFold ? sampledFold.bgs[b]! : this.bakedFoldBgs[b]!);
						pass.dispatchWorkgroups(numFoldBlocks);

						pass.setPipeline(this.finalArgmaxPipe!);
						pass.setBindGroup(0, this.bakedFinBgs[b]!);
						pass.dispatchWorkgroups(1);
					}
				} else {
					const vocabPipe = isQ4 ? this.q4VocabLogitsPipe! : this.vocabLogitsPipe;
					const vocabWg = isQ4
						? denseQuantMatvecWorkgroups(cfg.unpaddedVocabSize, DENSE_QUANT_DEFAULT_Q4_ROWS_PER_SG)
						: Math.ceil(cfg.unpaddedVocabSize / 4);
					for (let b = 0; b < numDraft; b++) {
						pass.setPipeline(this.markovStepPipe);
						pass.setBindGroup(0, this.bakedStepBgs[b]!);
						pass.dispatchWorkgroups(1);

						pass.setPipeline(this.markovHiddenOutPipe);
						pass.setBindGroup(0, this.bakedHoBgExact);
						pass.dispatchWorkgroups(Math.ceil(H / 64));

						pass.setPipeline(this.markovAddHiddenPipe);
						pass.setBindGroup(0, this.bakedAddHBgs[b]!);
						pass.dispatchWorkgroups(Math.ceil(H / 64));

						pass.setPipeline(vocabPipe);
						pass.setBindGroup(0, this.bakedVocabBg);
						pass.dispatchWorkgroups(vocabWg);

						pass.setPipeline(this.smallArgmaxPipe);
						pass.setBindGroup(0, this.bakedArgBgs[b]!);
						pass.dispatchWorkgroups(1);
					}
				}
			} else {
			this.device.queue.writeBuffer(this.prevTokBuf, 0, toOwnedArrayBuffer(new Uint32Array([anchorToken])));
			this.device.queue.writeBuffer(this.cosSinBuf, 0, toOwnedArrayBuffer(computeRopeCosSin(this.ctxLen, B, cfg.ropeTheta)));

			const u = (ab: ArrayBuffer | ArrayBufferView) => {
				const b = this.makeUniform(ab);
				tmpUniforms.push(b);
				return b;
			};

			// 1. Build initial block embeddings: row 0 = embed[anchorToken], rows 1..B-1 = mask_embed
			const embU = u(draftEmbedParams(anchorToken, H, B));
			pass.setPipeline(this.dflarePipes.buildEmbed);
			pass.setBindGroup(
				0,
				this.bg(this.dflarePipes.buildEmbed, [
					[0, embU],
					[1, this.embedWeight],
					[2, this.maskEmbed],
					[3, this.hBuf],
				]),
			);
			pass.dispatchWorkgroups(Math.ceil(H / 64), B);

			const rmsU = u(rmsBlockParams(B, H, cfg.rmsEps));
			const qMatU = u(isQ4 ? q4BlockMatmulParams(qDim, H, B) : blockMatmulParams(qDim, H, B));
			const kvMatU = u(isQ4 ? q4BlockMatmulParams(kvDim, H, B) : blockMatmulParams(kvDim, H, B));
			const oMatU = u(isQ4 ? q4BlockMatmulParams(H, qDim, B) : blockMatmulParams(H, qDim, B));
			const upMatU = u(isQ4 ? q4BlockMatmulParams(I, H, B) : blockMatmulParams(I, H, B));
			const dnMatU = u(isQ4 ? q4BlockMatmulParams(H, I, B) : blockMatmulParams(H, I, B));
			const qkRopeU = u(qkRopeBlockParams(B, cfg.numHeads, cfg.numKvHeads, this.ctxLen, cfg.rmsEps, cfg.ropeTheta));
			const swiU = u(new Uint32Array([B * I, 0, 0, 0]));

			// 2. 3-Layer DFlare Transformer Block (layers 0 & 2 sliding window, layer 1 global)
			for (let l = 0; l < cfg.numLayers; l++) {
				const ly = this.layers[l]!;
				pass.setPipeline(this.dflarePipes.rmsNormBlock);
				pass.setBindGroup(
					0,
					this.bg(this.dflarePipes.rmsNormBlock, [
						[0, rmsU],
						[1, this.hBuf],
						[2, ly.inputNorm],
						[3, this.xNormBuf],
					]),
				);
				pass.dispatchWorkgroups(B);

				if (isQ4) {
					const q4 = ly.q4!;
					pass.setPipeline(this.q4Pipes!.blockMatmul);
					pass.setBindGroup(0, this.bg(this.q4Pipes!.blockMatmul, [[0, qMatU], [1, q4.qProj.lo4], [2, q4.qProj.meta], [3, this.xNormBuf], [4, this.qBlkBuf]]));
					pass.dispatchWorkgroups(q4DrafterWorkgroups(qDim));
					pass.setBindGroup(0, this.bg(this.q4Pipes!.blockMatmul, [[0, kvMatU], [1, q4.kProj.lo4], [2, q4.kProj.meta], [3, this.xNormBuf], [4, this.kBlkBuf]]));
					pass.dispatchWorkgroups(q4DrafterWorkgroups(kvDim));
					pass.setBindGroup(0, this.bg(this.q4Pipes!.blockMatmul, [[0, kvMatU], [1, q4.vProj.lo4], [2, q4.vProj.meta], [3, this.xNormBuf], [4, this.vBlkBuf]]));
					pass.dispatchWorkgroups(q4DrafterWorkgroups(kvDim));
				} else {
					pass.setPipeline(this.dflarePipes.matmul);
					pass.setBindGroup(0, this.bg(this.dflarePipes.matmul, [[0, qMatU], [1, ly.qProj], [2, this.xNormBuf], [3, this.qBlkBuf]]));
					pass.dispatchWorkgroups(Math.ceil(qDim / 4));
					pass.setBindGroup(0, this.bg(this.dflarePipes.matmul, [[0, kvMatU], [1, ly.kProj], [2, this.xNormBuf], [3, this.kBlkBuf]]));
					pass.dispatchWorkgroups(Math.ceil(kvDim / 4));
					pass.setBindGroup(0, this.bg(this.dflarePipes.matmul, [[0, kvMatU], [1, ly.vProj], [2, this.xNormBuf], [3, this.vBlkBuf]]));
					pass.dispatchWorkgroups(Math.ceil(kvDim / 4));
				}

				pass.setPipeline(this.dflarePipes.blockQkRope);
				pass.setBindGroup(
					0,
					this.bg(this.dflarePipes.blockQkRope, [
						[0, qkRopeU],
						[1, this.qBlkBuf],
						[2, this.kBlkBuf],
						[3, ly.qNorm],
						[4, ly.kNorm],
						[5, this.cosSinBuf],
					]),
				);
				pass.dispatchWorkgroups(cfg.numHeads + cfg.numKvHeads, B);

				const win = ly.isSliding ? cfg.slidingWindowSize : 0;
				const ring = ly.isSliding ? cfg.slidingWindowSize : 0;
				const span = dflareAttnSpan(this.ctxLen, this.ctxLen, win);
				const nChunks = this.attnChunks(l, span);
				const attnU = u(dflareAttnParams(B, cfg.numHeads, cfg.numKvHeads, this.ctxLen, this.ctxLen, win, ring, nChunks));

				const groupedPipe = this.groupedAttnPipe(l);
				if (groupedPipe) {
					pass.setPipeline(groupedPipe);
					pass.setBindGroup(
						0,
						this.bg(groupedPipe, [
							[0, attnU],
							[1, this.qBlkBuf],
							[2, this.kBlkBuf],
							[3, this.vBlkBuf],
							[4, this.kCtxBufs[l]!],
							[5, this.vCtxBufs[l]!],
							[6, this.partOutBuf],
							[7, this.partLseBuf],
						]),
					);
					pass.dispatchWorkgroups(cfg.numKvHeads, 1, nChunks);
					pass.setPipeline(this.dflarePipes.blockAttnCombine);
					pass.setBindGroup(
						0,
						this.bg(this.dflarePipes.blockAttnCombine, [
							[0, attnU],
							[1, this.partOutBuf],
							[2, this.partLseBuf],
							[3, this.attnOutBuf],
						]),
					);
					pass.dispatchWorkgroups(cfg.numHeads, B);
				} else if (span.numChunks === 1) {
					pass.setPipeline(this.blockAttnPipe(l));
					pass.setBindGroup(
						0,
						this.bg(this.blockAttnPipe(l), [
							[0, attnU],
							[1, this.qBlkBuf],
							[2, this.kBlkBuf],
							[3, this.vBlkBuf],
							[4, this.kCtxBufs[l]!],
							[5, this.vCtxBufs[l]!],
							[6, this.attnOutBuf],
						]),
					);
					pass.dispatchWorkgroups(cfg.numHeads, B);
				} else {
					pass.setPipeline(this.blockAttnPartialPipe(l));
					pass.setBindGroup(
						0,
						this.bg(this.blockAttnPartialPipe(l), [
							[0, attnU],
							[1, this.qBlkBuf],
							[2, this.kBlkBuf],
							[3, this.vBlkBuf],
							[4, this.kCtxBufs[l]!],
							[5, this.vCtxBufs[l]!],
							[6, this.partOutBuf],
							[7, this.partLseBuf],
						]),
					);
					pass.dispatchWorkgroups(cfg.numHeads, B, span.numChunks);

					pass.setPipeline(this.dflarePipes.blockAttnCombine);
					pass.setBindGroup(
						0,
						this.bg(this.dflarePipes.blockAttnCombine, [
							[0, attnU],
							[1, this.partOutBuf],
							[2, this.partLseBuf],
							[3, this.attnOutBuf],
						]),
					);
					pass.dispatchWorkgroups(cfg.numHeads, B);
				}

				if (isQ4) {
					const q4 = ly.q4!;
					pass.setPipeline(this.q4Pipes!.blockMatmulAdd);
					pass.setBindGroup(0, this.bg(this.q4Pipes!.blockMatmulAdd, [[0, oMatU], [1, q4.oProj.lo4], [2, q4.oProj.meta], [3, this.attnOutBuf], [4, this.hBuf]]));
					pass.dispatchWorkgroups(q4DrafterWorkgroups(H));
				} else {
					pass.setPipeline(this.dflarePipes.matmulAdd);
					pass.setBindGroup(0, this.bg(this.dflarePipes.matmulAdd, [[0, oMatU], [1, ly.oProj], [2, this.attnOutBuf], [3, this.hBuf]]));
					pass.dispatchWorkgroups(Math.ceil(H / 4));
				}

				pass.setPipeline(this.dflarePipes.rmsNormBlock);
				pass.setBindGroup(
					0,
					this.bg(this.dflarePipes.rmsNormBlock, [
						[0, rmsU],
						[1, this.hBuf],
						[2, ly.postNorm],
						[3, this.xNormBuf],
					]),
				);
				pass.dispatchWorkgroups(B);

				if (isQ4) {
					const q4 = ly.q4!;
					pass.setPipeline(this.q4Pipes!.blockMatmul);
					pass.setBindGroup(0, this.bg(this.q4Pipes!.blockMatmul, [[0, upMatU], [1, q4.gateProj.lo4], [2, q4.gateProj.meta], [3, this.xNormBuf], [4, this.mlpGateBuf]]));
					pass.dispatchWorkgroups(q4DrafterWorkgroups(I));
					pass.setBindGroup(0, this.bg(this.q4Pipes!.blockMatmul, [[0, upMatU], [1, q4.upProj.lo4], [2, q4.upProj.meta], [3, this.xNormBuf], [4, this.mlpUpBuf]]));
					pass.dispatchWorkgroups(q4DrafterWorkgroups(I));
				} else {
					pass.setPipeline(this.dflarePipes.matmul);
					pass.setBindGroup(0, this.bg(this.dflarePipes.matmul, [[0, upMatU], [1, ly.gateProj], [2, this.xNormBuf], [3, this.mlpGateBuf]]));
					pass.dispatchWorkgroups(Math.ceil(I / 4));
					pass.setBindGroup(0, this.bg(this.dflarePipes.matmul, [[0, upMatU], [1, ly.upProj], [2, this.xNormBuf], [3, this.mlpUpBuf]]));
					pass.dispatchWorkgroups(Math.ceil(I / 4));
				}

				pass.setPipeline(this.dflarePipes.swiGlu);
				pass.setBindGroup(0, this.bg(this.dflarePipes.swiGlu, [[0, swiU], [1, this.mlpGateBuf], [2, this.mlpUpBuf], [3, this.mlpActBuf]]));
				pass.dispatchWorkgroups(Math.ceil((B * I) / 64));

				if (isQ4) {
					const q4 = ly.q4!;
					pass.setPipeline(this.q4Pipes!.blockMatmulAdd);
					pass.setBindGroup(0, this.bg(this.q4Pipes!.blockMatmulAdd, [[0, dnMatU], [1, q4.downProj.lo4], [2, q4.downProj.meta], [3, this.mlpActBuf], [4, this.hBuf]]));
					pass.dispatchWorkgroups(q4DrafterWorkgroups(H));
				} else {
					pass.setPipeline(this.dflarePipes.matmulAdd);
					pass.setBindGroup(0, this.bg(this.dflarePipes.matmulAdd, [[0, dnMatU], [1, ly.downProj], [2, this.mlpActBuf], [3, this.hBuf]]));
					pass.dispatchWorkgroups(Math.ceil(H / 4));
				}
			}

			// 3. Final RMSNorm -> DraftHidden[B, H] & 4-tap fuse -> fRnn[H]
			pass.setPipeline(this.dflarePipes.rmsNormBlock);
			pass.setBindGroup(
				0,
				this.bg(this.dflarePipes.rmsNormBlock, [
					[0, rmsU],
					[1, this.hBuf],
					[2, this.finalNorm],
					[3, this.draftHiddenBuf],
				]),
			);
			pass.dispatchWorkgroups(B);

			const fRnnMixU = u(mixRmsParams(1, H, cfg.numLayers, cfg.rmsEps));
			pass.setPipeline(this.dflarePipes.mixRmsNorm);
			pass.setBindGroup(
				0,
				this.bg(this.dflarePipes.mixRmsNorm, [
					[0, fRnnMixU],
					[1, this.lastTapsBuf],
					[2, this.fuseAlphaBuf],
					[3, this.fRnnNorm],
					[4, this.fRnnBuf],
				]),
			);
			pass.dispatchWorkgroups(1);

			// 4. Precompute Markov RNN static context [B, 3R] + B Recurrent Markov Steps -> OutTokens[0..B-1]
			const ctxU = u(new Uint32Array([R, H, numDraft, 0]));
			pass.setPipeline(this.markovCtxPipe);
			pass.setBindGroup(
				0,
				this.bg(this.markovCtxPipe, [
					[0, ctxU],
					[1, this.rnnProjW],
					[2, this.rnnProjBias],
					[3, this.draftHiddenBuf],
					[4, this.fRnnBuf],
					[5, this.markovCtxBuf],
				]),
			);
			pass.dispatchWorkgroups(3 * R, numDraft);

			const hoU = u(new Uint32Array([H, R, screened ? 0 : 1, 0]));
			if (screened) {
				// Single-read batched base-logit scan: reads the 926 MB BF16 unembed matrix ONCE for all B tokens!
				const addBiasU = u(new Uint32Array([H, numDraft, 0, 0]));
				pass.setPipeline(this.markovAddBiasBatchPipe!);
				pass.setBindGroup(
					0,
					this.bg(this.markovAddBiasBatchPipe!, [
						[0, addBiasU],
						[1, this.draftHiddenBuf],
						[2, this.hiddenOutBias],
						[3, this.baseHiddenBatchBuf!],
					]),
				);
				pass.dispatchWorkgroups(Math.ceil(H / 64), numDraft);

				if (isQ4) {
					const batchUnembedU = u(q4BatchedUnembedParams(cfg.unpaddedVocabSize, this.vocabStrideF32, H, numDraft));
					pass.setPipeline(this.q4Pipes!.batchedUnembedBase);
					pass.setBindGroup(
						0,
						this.bg(this.q4Pipes!.batchedUnembedBase, [
							[0, batchUnembedU],
							[1, this.unembedQ4!.lo4],
							[2, this.unembedQ4!.meta],
							[3, this.baseHiddenBatchBuf!],
							[4, this.logitsBuf],
						]),
					);
					pass.dispatchWorkgroups(q4DrafterWorkgroups(cfg.unpaddedVocabSize));
				} else {
					const batchUnembedU = u(new Uint32Array([cfg.unpaddedVocabSize, this.vocabStrideF32, H, numDraft]));
					pass.setPipeline(this.batchedUnembedBasePipe!);
					pass.setBindGroup(
						0,
						this.bg(this.batchedUnembedBasePipe!, [
							[0, batchUnembedU],
							[1, this.unembedWeight!],
							[2, this.baseHiddenBatchBuf!],
							[3, this.logitsBuf],
						]),
					);
					pass.dispatchWorkgroups(Math.ceil(cfg.unpaddedVocabSize / 4));
				}

				const topKU = u(chunkTopKParams(cfg.unpaddedVocabSize, cfg.unpaddedVocabSize, SCREEN_CHUNKS, SCREEN_K));
				const foldHoU = u(
					isQ4
						? q4ScreenedFoldParams(SCREEN_TOTAL, H, cfg.logitSoftcap)
						: (() => {
								const ab = new ArrayBuffer(32);
								new Uint32Array(ab, 0, 4).set([SCREEN_TOTAL, H, R, 0]);
								new Float32Array(ab, 16, 1)[0] = cfg.logitSoftcap;
								return ab;
							})(),
				);
				const numFoldBlocks = isQ4 ? q4DrafterWorkgroups(SCREEN_TOTAL) : Math.ceil(SCREEN_TOTAL / 4);
				const vocabSliceBytes = this.vocabStrideF32 * 4;

				for (let b = 0; b < numDraft; b++) {
					const stepU = u(new Uint32Array([b, R, H, 0]));
					pass.setPipeline(this.markovStepPipe);
					pass.setBindGroup(
						0,
						this.bg(this.markovStepPipe, [
							[0, stepU],
							[1, this.prevTokBuf],
							[2, this.markovW1],
							[3, this.rnnProjW],
							[4, this.markovCtxBuf],
							[5, this.markovStateBuf],
							[6, this.markovLatentBuf],
						]),
					);
					pass.dispatchWorkgroups(1);

					pass.setPipeline(this.markovHiddenOutPipe);
					pass.setBindGroup(
						0,
						this.bg(this.markovHiddenOutPipe, [
							[0, hoU],
							[1, this.hiddenOutW],
							[2, this.hiddenOutBias],
							[3, this.markovLatentBuf],
							[4, this.markovHoBuf],
						]),
					);
					pass.dispatchWorkgroups(Math.ceil(H / 64));

					const candSliceBytes = SCREEN_TOTAL * 4;
					const candBase0: BufferSlice = { buffer: this.candBaseBuf!, offset: 0, size: candSliceBytes };
					const candIdx0: BufferSlice = { buffer: this.candIdxBuf!, offset: 0, size: candSliceBytes };
					pass.setPipeline(this.chunkTopKPipe!);
					pass.setBindGroup(
						0,
						this.bg(this.chunkTopKPipe!, [
							[0, topKU],
							[1, { buffer: this.logitsBuf, offset: b * vocabSliceBytes, size: vocabSliceBytes }],
							[2, candBase0],
							[3, candIdx0],
						]),
					);
					pass.dispatchWorkgroups(SCREEN_CHUNKS);

					if (isQ4) {
						pass.setPipeline(this.q4Pipes!.screenedFold);
						pass.setBindGroup(
							0,
							this.bg(this.q4Pipes!.screenedFold, [
								[0, foldHoU],
								[1, this.unembedQ4!.lo4],
								[2, this.unembedQ4!.meta],
								[3, this.markovHoBuf],
								[4, candBase0],
								[5, candIdx0],
								[6, this.blockBestBuf!],
							]),
						);
						pass.dispatchWorkgroups(numFoldBlocks);
					} else {
						pass.setPipeline(this.screenedFoldPipe!);
						pass.setBindGroup(
							0,
							this.bg(this.screenedFoldPipe!, [
								[0, foldHoU],
								[1, this.unembedWeight!],
								[3, this.markovHoBuf],
								[5, candBase0],
								[6, candIdx0],
								[7, this.blockBestBuf!],
							]),
						);
						pass.dispatchWorkgroups(numFoldBlocks);
					}

					const finU = u(new Uint32Array([b, numFoldBlocks, B, 0]));
					pass.setPipeline(this.finalArgmaxPipe!);
					pass.setBindGroup(
						0,
						this.bg(this.finalArgmaxPipe!, [
							[0, finU],
							[1, this.blockBestBuf!],
							[2, this.prevTokBuf],
							[3, this.outTokBuf],
						]),
					);
					pass.dispatchWorkgroups(1);
				}
			} else {
				const vocabU = u(
					isQ4
						? denseQuantMatvecParams(cfg.unpaddedVocabSize, H, { softcap: cfg.logitSoftcap })
						: (() => {
								const ab = new ArrayBuffer(32);
								new Uint32Array(ab, 0, 4).set([cfg.unpaddedVocabSize, H, R, 1]);
								new Float32Array(ab, 16, 1)[0] = cfg.logitSoftcap;
								return ab;
							})(),
				);
				for (let b = 0; b < numDraft; b++) {
					const stepU = u(new Uint32Array([b, R, H, 0]));
					pass.setPipeline(this.markovStepPipe);
					pass.setBindGroup(
						0,
						this.bg(this.markovStepPipe, [
							[0, stepU],
							[1, this.prevTokBuf],
							[2, this.markovW1],
							[3, this.rnnProjW],
							[4, this.markovCtxBuf],
							[5, this.markovStateBuf],
							[6, this.markovLatentBuf],
						]),
					);
					pass.dispatchWorkgroups(1);

					pass.setPipeline(this.markovHiddenOutPipe);
					pass.setBindGroup(
						0,
						this.bg(this.markovHiddenOutPipe, [
							[0, hoU],
							[1, this.hiddenOutW],
							[2, this.hiddenOutBias],
							[3, this.markovLatentBuf],
							[4, this.markovHoBuf],
						]),
					);
					pass.dispatchWorkgroups(Math.ceil(H / 64));

					const addHU = u(new Uint32Array([H, b, 0, 0]));
					pass.setPipeline(this.markovAddHiddenPipe);
					pass.setBindGroup(
						0,
						this.bg(this.markovAddHiddenPipe, [
							[0, addHU],
							[1, this.draftHiddenBuf],
							[2, this.markovHoBuf],
							[3, this.markovBaseVecBuf],
						]),
					);
					pass.dispatchWorkgroups(Math.ceil(H / 64));

					if (isQ4) {
						pass.setPipeline(this.q4VocabLogitsPipe!);
						pass.setBindGroup(
							0,
							this.bg(this.q4VocabLogitsPipe!, [
								[0, vocabU],
								[1, this.unembedQ4!.lo4],
								[2, this.unembedQ4!.meta],
								[3, this.markovBaseVecBuf],
								[4, this.logitsBuf],
							]),
						);
						pass.dispatchWorkgroups(denseQuantMatvecWorkgroups(cfg.unpaddedVocabSize, DENSE_QUANT_DEFAULT_Q4_ROWS_PER_SG));
					} else {
						pass.setPipeline(this.vocabLogitsPipe);
						pass.setBindGroup(
							0,
							this.bg(this.vocabLogitsPipe, [
								[0, vocabU],
								[1, this.unembedWeight!],
								[2, this.markovBaseVecBuf],
								[5, this.logitsBuf],
							]),
						);
						pass.dispatchWorkgroups(Math.ceil(cfg.unpaddedVocabSize / 4));
					}

					const argU = u(new Uint32Array([cfg.unpaddedVocabSize, b, 0, 0]));
					pass.setPipeline(this.smallArgmaxPipe);
					pass.setBindGroup(
						0,
						this.bg(this.smallArgmaxPipe, [
							[0, argU],
							[1, this.logitsBuf],
							[2, this.prevTokBuf],
							[3, this.outTokBuf],
						]),
					);
					pass.dispatchWorkgroups(1);
				}
			}
			}

			pass.end();
	}

	destroy(): void {
		if (this.destroyed) return;
		this.assertIdle();
		this.destroyed = true;
		this.cachedGpuCommitPrep = null;
		this.wideCommitUpload = undefined;
		this.bakedNumDraftCache.clear();
		this.bakedCommitCache.clear();
		try {
			this.stateSnapshots?.destroyAll();
		} catch {
			// Best-effort snapshot teardown so remaining GPU buffers are always released.
		}
		this.destroyDeferredUniforms(true);
		destroyBuffers(this.retiredPendingExportBuffers.splice(0));
		destroyResourceSafely(this.tsQuerySet);
		destroyBuffers(this.ownedBuffers);
		for (const b of this.bankBuffers) {
			if (!this.releasedBankBuffers.has(b)) destroyResourceSafely(b);
		}
	}
}
