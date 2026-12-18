// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Production W <= 8 DFlash2 GPU best-first draft tree + prompt-copy merge + tree verification shaders.
//
// Unifies the peer-verified contracts on nod_8958711b43 (crediting siskin, alder, tarn, lark):
//   1. DF2_TREE_BUILD_WGSL             — Single-workgroup GPU best-first max-heap over the [n, 16, 16] DFlash2
//                                        edge lattice with optional logistic acceptance calibration and noisy-OR
//                                        prompt-copy prefix merge (unique siblings, topological parents, packed Meta[9]).
//   2. DF2_TREE_META_WGSL              — Validates Parents[8] (root = 0xffffffffu, topological parents[r] < r) and
//                                        packs Meta[0..7] + Meta[8] = completedWidth (all zeroed on invalid tree).
//   3. SPEC_TREE_SCONV_STATIC_FWD_WGSL — Non-destructive W <= 8 static short-conv reading O(1) packed taps from Meta[9].
//   4. SPEC_TREE_SCONV_STATIC_FWD_ADD_WGSL — Fused tree static short-conv + residual add (0-ULP FMA guard).
//   5. SPEC_TREE_SCONV_DYNAMIC_FWD_WGSL — Non-destructive W <= 8 global dynamic short-conv using packed Meta[9] taps.
//   6. SPEC_TREE_CHOOSE_WGSL           — Validates tree + unique siblings + vocab bounds and selects winning branch
//                                        from pre-reduced TargetNext[8] -> TreeAcceptState[16].
//   7. SPEC_TREE_ARGMAX_CHOOSE_WGSL    — Drop-in replacement for SPEC_GREEDY_ACCEPT_WGSL: 256-thread pass-2 argmax
//                                        over ChunkVal/ChunkIdx + tree validation + winning-branch walk in 1 dispatch.
//   8. SPEC_TREE_SCONV_COMMIT_WGSL     — Batched in-place short-conv history commit along winning branch (no-op if invalid).
//   9. SPEC_TREE_KV_COMMIT_F16_WGSL    — Batched ring-safe f16 KV cache commit along winning branch (no-op if invalid).
//  10. SPEC_TREE_KV35_COMMIT_WGSL      — Batched PosBlock8 wrapped KV35 cache commit along winning branch (bounds-checked,
//                                        no-op if invalid).
//
// Packed row descriptor layout in Meta[0..7] (Meta[8] = completedWidth, 0 on rejection):
//   bits  0..3 : tap -3 (0..7 = physical tree row, 8..10 = old State[0..2])
//   bits  4..7 : tap -2 (0..7 = physical tree row, 8..10 = old State[0..2])
//   bits  8..11: tap -1 (0..7 = physical tree row, 8..10 = old State[0..2])
//   bits 12..19: inclusive 8-bit ancestorsMask (bit j set iff row j is on the root->row path)
//   bits 20..22: depth in 0..7 (logical position = baseSeqPos + depth)
// Batched commits accept optional stageRows for per-visit or per-convolution padding.
// An unset or zero uniform stride means compact staging at the completed tree width.
// Root row 0 descriptor is 0x1a98u = (0 << 20) | (1 << 12) | (10 << 8) | (9 << 4) | 8.

import { HEAD_DIM } from "./inkling-attention.ts";
import { sampleParamsWGSL } from "./inkling-sampling.ts";
import { SPEC_ARGMAX_CHUNKS, SPEC_VOCAB_VALID } from "./inkling-spec-verify.ts";

export const DFLASH_TREE_MAX_WIDTH = 8;
export const DFLASH_TREE_MAX_DRAFT_DEPTH = 7;
export const DFLASH_TREE_ROOT_PARENT = 0xffffffff;
export const DFLASH_TREE_ROOT_META = 0x1a98;
export const DFLASH_TREE_META_U32S = 9; // [meta0..meta7, completedWidth]
export const DFLASH_TREE_ACCEPT_STATE_U32S = 16;
// TreeAcceptState layout:
//   [0]  completedWidth (0 if rejected, else 1..8)
//   [1]  winnerRow (0..width-1)
//   [2]  committedCount (1..width, == depth(winnerRow) + 1)
//   [3]  nextAnchor (targetNext[winnerRow])
//   [4]  newSeqPos (prevSeqPos + committedCount)
//   [5]  acceptedDrafts (committedCount - 1)
//   [6..13] emitted[0..7] (path[1..committed-1] draft tokens + nextAnchor, zero-padded)
//   [14] winnerAncestorsMask ((meta[winnerRow] >> 12) & 0xff)
//   [15] reserved (0)

export const DFLASH_TREE_FLAG_CALIBRATE = 1;
export const DFLASH_TREE_FLAG_PROMPT_COPY = 2;

const MAX_U32 = 0xffffffff;
const MAX_WG_DIM = 65535;
const MAX_I32 = 0x7fffffff;

function assertIntRange(v: number, min: number, max: number, name: string): void {
	if (!Number.isInteger(v) || v < min || v > max) {
		throw new RangeError(`${name} (${v}) must be an integer in [${min}, ${max}]`);
	}
}

export interface DFlashTreeBuildOptions {
	width: number;
	numDraft: number;
	anchor: number;
	vocab?: number;
	copyLen?: number;
	slope?: number;
	copyRate?: number;
	calibrate?: boolean;
	enablePromptCopy?: boolean;
	intercepts?: readonly number[];
}

export function dflashTreeBuildParams(opts: DFlashTreeBuildOptions): ArrayBuffer {
	const vocab = opts.vocab ?? SPEC_VOCAB_VALID;
	const copyLen = opts.copyLen ?? 0;
	const slope = Math.fround(opts.slope ?? 1.0);
	const copyRate = Math.fround(opts.copyRate ?? 0.9);
	assertIntRange(opts.width, 1, DFLASH_TREE_MAX_WIDTH, "width");
	assertIntRange(opts.numDraft, 0, DFLASH_TREE_MAX_DRAFT_DEPTH, "numDraft");
	assertIntRange(vocab, 1, MAX_U32, "vocab");
	assertIntRange(opts.anchor, 0, vocab - 1, "anchor");
	assertIntRange(copyLen, 0, DFLASH_TREE_MAX_DRAFT_DEPTH, "copyLen");
	if (!Number.isFinite(slope)) throw new RangeError(`slope (${slope}) must be finite`);
	if (!Number.isFinite(copyRate) || copyRate <= 0 || copyRate >= 1) {
		throw new RangeError(`copyRate (${copyRate}) must be finite in (0, 1)`);
	}
	const intercepts = opts.intercepts ?? [0, 0, 0, 0, 0, 0, 0];
	if (intercepts.length < DFLASH_TREE_MAX_DRAFT_DEPTH) {
		throw new RangeError(`intercepts must have at least ${DFLASH_TREE_MAX_DRAFT_DEPTH} values`);
	}
	for (let i = 0; i < DFLASH_TREE_MAX_DRAFT_DEPTH; i++) {
		if (!Number.isFinite(Math.fround(intercepts[i]!))) throw new RangeError(`intercepts[${i}] must be finite`);
	}
	const flags =
		(opts.calibrate ? DFLASH_TREE_FLAG_CALIBRATE : 0) |
		(opts.enablePromptCopy && copyLen > 0 ? DFLASH_TREE_FLAG_PROMPT_COPY : 0);
	const ab = new ArrayBuffer(64);
	const u32 = new Uint32Array(ab);
	const f32 = new Float32Array(ab);
	u32[0] = opts.width;
	u32[1] = opts.numDraft;
	u32[2] = opts.anchor;
	u32[3] = vocab;
	u32[4] = copyLen;
	f32[5] = slope;
	f32[6] = Math.log(copyRate);
	u32[7] = flags;
	for (let i = 0; i < DFLASH_TREE_MAX_DRAFT_DEPTH; i++) f32[8 + i] = intercepts[i]!;
	f32[15] = copyRate;
	return ab;
}

export const DFLASH_TREE_ADAPTIVE_PARAMS_BYTES = 112;

export interface DFlashTreeAdaptiveBuildOptions extends DFlashTreeBuildOptions {
	/**
	 * Minimum tree width for GPU-side adaptive truncation (`0` disables truncation and produces bit-identical
	 * output to `DF2_TREE_BUILD_WGSL`; `1..width` truncates `outW` to `argmax_w E[acc(w)] / costMs[w - 1]`).
	 */
	minAdaptiveWidth?: number;
	/** Per-width sunk-draft step cost curve `costMs[0..7]` in ms (required when `minAdaptiveWidth >= 1`). */
	costMs?: readonly number[];
	/** Optional log-probability exponent `beta` (`> 0`, default `1.0` = pure unadjusted calibrated probabilities). */
	probBeta?: number;
	/** Optional draft-acceptance multiplier `alpha` (`>= 0`, default `1.0`). */
	probAlpha?: number;
}

// A negative value can underflow to -0 in f32. Check its sign before packing,
// then reject overflow and require strict positives to stay positive after conversion.
function adaptiveValueOk(value: number, allowZero: boolean): boolean {
	const rounded = Math.fround(value);
	return Number.isFinite(value) && Number.isFinite(rounded) && (allowZero ? value >= 0 : rounded > 0);
}

function adaptiveCostError(costs: ArrayLike<number> | undefined, width: number, min: number): string | undefined {
	const count = costs?.length ?? 0;
	if (min > 0 && count < width) return `costMs must provide at least width (${width}) entries when minAdaptiveWidth > 0`;
	for (let i = 0; i < Math.min(count, DFLASH_TREE_MAX_WIDTH); i++) {
		const required = min > 0 && i >= min - 1 && i < width;
		const cost = costs?.[i];
		if (cost === undefined || !adaptiveValueOk(cost, !required)) {
			return `costMs[${i}] (${cost}) must be finite and ${required ? ">" : ">="} 0`;
		}
	}
}

/**
 * Uniform params (112 B) for `DF2_TREE_BUILD_ADAPTIVE_WGSL`: bytes `0..63` match `dflashTreeBuildParams`,
 * followed by `cost0: vec4<f32>` (`costMs[0..3]`), `cost1: vec4<f32>` (`costMs[4..7]`),
 * `minAdaptiveWidth: u32`, `probBeta: f32`, `probAlpha: f32`, `_pad: u32`.
 */
export function dflashTreeAdaptiveBuildParams(opts: DFlashTreeAdaptiveBuildOptions): ArrayBuffer {
	const baseAb = dflashTreeBuildParams(opts);
	const minAdaptiveWidth = opts.minAdaptiveWidth ?? 0;
	assertIntRange(minAdaptiveWidth, 0, DFLASH_TREE_MAX_WIDTH, "minAdaptiveWidth");
	if (minAdaptiveWidth > opts.width) {
		throw new RangeError(`minAdaptiveWidth (${minAdaptiveWidth}) must be <= width (${opts.width})`);
	}
	const probBeta = opts.probBeta ?? 1.0;
	const probAlpha = opts.probAlpha ?? 1.0;
	if (!adaptiveValueOk(probBeta, false)) {
		throw new RangeError(`probBeta (${opts.probBeta}) must be finite and > 0`);
	}
	if (!adaptiveValueOk(probAlpha, true)) {
		throw new RangeError(`probAlpha (${opts.probAlpha}) must be finite and >= 0`);
	}
	const ab = new ArrayBuffer(DFLASH_TREE_ADAPTIVE_PARAMS_BYTES);
	new Uint8Array(ab, 0, 64).set(new Uint8Array(baseAb));
	const f32 = new Float32Array(ab);
	const u32 = new Uint32Array(ab);
	const costError = adaptiveCostError(opts.costMs, opts.width, minAdaptiveWidth);
	if (costError) throw new RangeError(costError);
	if (opts.costMs) {
		const n = Math.min(DFLASH_TREE_MAX_WIDTH, opts.costMs.length);
		for (let i = 0; i < n; i++) f32[16 + i] = opts.costMs[i]!;
	}
	u32[24] = minAdaptiveWidth;
	f32[25] = probBeta;
	f32[26] = probAlpha;
	u32[27] = 0;
	return ab;
}

export function dflashTreeMetaParams(width: number): ArrayBuffer {
	assertIntRange(width, 1, DFLASH_TREE_MAX_WIDTH, "width");
	const ab = new ArrayBuffer(16);
	new Uint32Array(ab).set([width, 0, 0, 0]);
	return ab;
}

export function dflashTreeChooseParams(
	width: number,
	prevSeqPos: number,
	vocab = SPEC_VOCAB_VALID,
	numChunks = SPEC_ARGMAX_CHUNKS,
	turnEndTokenId = 0,
): ArrayBuffer {
	assertIntRange(width, 1, DFLASH_TREE_MAX_WIDTH, "width");
	assertIntRange(prevSeqPos, 0, MAX_U32 - DFLASH_TREE_MAX_WIDTH, "prevSeqPos");
	assertIntRange(vocab, 1, MAX_U32, "vocab");
	assertIntRange(numChunks, 1, SPEC_ARGMAX_CHUNKS, "numChunks");
	// The low nine bits hold 1..256 chunks. Keep the 16-byte binding and the old layout when disabled.
	assertIntRange(turnEndTokenId, 0, Math.min(vocab - 1, 0x7fffff), "turnEndTokenId");
	const ab = new ArrayBuffer(16);
	new Uint32Array(ab).set([width, prevSeqPos, vocab, numChunks | (turnEndTokenId << 9)]);
	return ab;
}

export function dflashTreeSconvParams(numTokens: number, channels: number, numHeads = 8, headDim = HEAD_DIM): ArrayBuffer {
	assertIntRange(numTokens, 1, DFLASH_TREE_MAX_WIDTH, "numTokens");
	assertIntRange(channels, 1, MAX_I32, "channels");
	assertIntRange(numHeads, 1, MAX_U32, "numHeads");
	assertIntRange(headDim, 1, MAX_U32, "headDim");
	const ab = new ArrayBuffer(16);
	new Uint32Array(ab).set([numTokens, channels, numHeads, headDim]);
	return ab;
}

export function dflashTreeSconvCommitParams(width: number, channels: number, numConvs = 1, stageRows = width): { uniform: ArrayBuffer; wgX: number; wgY: number } {
	assertIntRange(width, 1, DFLASH_TREE_MAX_WIDTH, "width");
	assertIntRange(channels, 1, MAX_I32, "channels");
	assertIntRange(numConvs, 1, MAX_WG_DIM, "numConvs");
	assertIntRange(stageRows, width, DFLASH_TREE_MAX_WIDTH, "stageRows");
	const wgX = Math.ceil(channels / 64);
	if (wgX > MAX_WG_DIM) throw new RangeError(`treeSconvCommit wgX (${wgX}) exceeds ${MAX_WG_DIM}`);
	if (numConvs * stageRows * channels > MAX_U32 || numConvs * 3 * channels > MAX_U32) {
		throw new RangeError("treeSconvCommit indexing exceeds u32 bounds");
	}
	const ab = new ArrayBuffer(16);
	new Uint32Array(ab).set([width, channels, numConvs, stageRows === width ? 0 : stageRows]);
	return { uniform: ab, wgX, wgY: numConvs };
}

export function dflashTreeSconvCommitQuadParams(
	width: number,
	channels: number,
	xBases: readonly [number, number, number, number],
	count = 4,
	stageRows = width,
): { uniform: ArrayBuffer; wgX: number; wgY: number } {
	assertIntRange(width, 1, DFLASH_TREE_MAX_WIDTH, "width");
	assertIntRange(channels, 1, MAX_I32, "channels");
	assertIntRange(count, 1, 4, "count");
	assertIntRange(stageRows, width, DFLASH_TREE_MAX_WIDTH, "stageRows");
	if (xBases.length !== 4) {
		throw new RangeError(`xBases length (${xBases.length}) must be 4`);
	}
	const wgX = Math.ceil(channels / 64);
	if (wgX > MAX_WG_DIM) throw new RangeError(`treeSconvCommitQuad wgX (${wgX}) exceeds ${MAX_WG_DIM}`);
	const slotSpan = stageRows * channels;
	if (slotSpan > MAX_U32 || 3 * channels > MAX_U32) {
		throw new RangeError("treeSconvCommitQuad indexing exceeds u32 bounds");
	}
	for (let i = 0; i < 4; i++) {
		const base = xBases[i]!;
		assertIntRange(base, 0, MAX_U32, `xBases[${i}]`);
		if (i < count && base + slotSpan > MAX_U32) {
			throw new RangeError(`xBases[${i}] + stageRows * channels exceeds u32 bounds`);
		}
	}
	const ab = new ArrayBuffer(32);
	new Uint32Array(ab).set([
		width,
		channels,
		stageRows === width ? 0 : stageRows,
		count,
		xBases[0]!,
		xBases[1]!,
		xBases[2]!,
		xBases[3]!,
	]);
	return { uniform: ab, wgX, wgY: count };
}

export function dflashTreeStaticKvSconvParams(
	width: number,
	channels: number,
	outStride: number,
): { uniform: ArrayBuffer; wgX: number; wgY: number; wgZ: number } {
	assertIntRange(width, 1, DFLASH_TREE_MAX_WIDTH, "width");
	assertIntRange(channels, 1, MAX_WG_DIM * 64, "channels");
	const wgX = Math.ceil(channels / 64);
	if (wgX > MAX_WG_DIM) throw new RangeError(`treeStaticKvSconv wgX (${wgX}) exceeds ${MAX_WG_DIM}`);
	const minOut = width * channels;
	assertIntRange(outStride, minOut, MAX_U32 - minOut, "outStride");
	const ab = new ArrayBuffer(16);
	new Uint32Array(ab).set([width, channels, outStride, 0]);
	return { uniform: ab, wgX, wgY: width, wgZ: 2 };
}

export function dflashTreeStaticKvPairSconvParams(
	width: number,
	channels: number,
	inVOffF32: number,
	outVOffF32: number,
): { uniform: ArrayBuffer; wgX: number; wgY: number; wgZ: number } {
	assertIntRange(width, 1, DFLASH_TREE_MAX_WIDTH, "width");
	assertIntRange(channels, 1, MAX_WG_DIM * 64, "channels");
	const wgX = Math.ceil(channels / 64);
	if (wgX > MAX_WG_DIM) throw new RangeError(`treeStaticKvPairSconv wgX (${wgX}) exceeds ${MAX_WG_DIM}`);
	const minSpan = width * channels;
	assertIntRange(inVOffF32, minSpan, MAX_U32 - minSpan, "inVOffF32");
	assertIntRange(outVOffF32, minSpan, MAX_U32 - minSpan, "outVOffF32");
	const ab = new ArrayBuffer(16);
	new Uint32Array(ab).set([width, channels, inVOffF32, outVOffF32]);
	return { uniform: ab, wgX, wgY: width, wgZ: 2 };
}

export function dflashTreeKvCommitF16Params(
	width: number,
	kvHeads: number,
	prevSeqPos: number,
	ring: number,
	numVisits: number,
	visitSlots: number,
	stageRows = width,
): { uniform: ArrayBuffer; wgX: number; wgY: number; wgZ: number } {
	assertIntRange(width, 1, DFLASH_TREE_MAX_WIDTH, "width");
	assertIntRange(stageRows, width, DFLASH_TREE_MAX_WIDTH, "stageRows");
	assertIntRange(kvHeads, 1, MAX_WG_DIM, "kvHeads");
	assertIntRange(prevSeqPos, 0, MAX_U32 - DFLASH_TREE_MAX_WIDTH, "prevSeqPos");
	assertIntRange(ring, 0, MAX_U32, "ring");
	assertIntRange(numVisits, 1, MAX_WG_DIM, "numVisits");
	assertIntRange(visitSlots, 1, MAX_U32, "visitSlots");
	if (ring > 0 && (ring < width || ring > visitSlots)) {
		throw new RangeError(`ring (${ring}) must be 0 or in [${width}, ${visitSlots}]`);
	}
	if (ring === 0 && prevSeqPos + width > visitSlots) {
		throw new RangeError(`prevSeqPos + width (${prevSeqPos + width}) exceeds visitSlots (${visitSlots})`);
	}
	const ab = new ArrayBuffer(32);
	new Uint32Array(ab).set([width, kvHeads, prevSeqPos, ring, numVisits, visitSlots, stageRows === width ? 0 : stageRows, 0]);
	return { uniform: ab, wgX: kvHeads, wgY: width, wgZ: numVisits };
}

export function dflashTreeKv35CommitParams(
	width: number,
	kvHeads: number,
	prevSeqPos: number,
	ring: number,
	numVisits = 1,
	visitSlots = ring,
	stageRows = width,
): { uniform: ArrayBuffer; wgX: number; wgY: number; wgZ: number } {
	assertIntRange(width, 1, DFLASH_TREE_MAX_WIDTH, "width");
	assertIntRange(stageRows, width, DFLASH_TREE_MAX_WIDTH, "stageRows");
	assertIntRange(kvHeads, 1, MAX_WG_DIM, "kvHeads");
	assertIntRange(prevSeqPos, 0, MAX_U32, "prevSeqPos");
	assertIntRange(ring, 0, MAX_U32, "ring");
	assertIntRange(numVisits, 1, MAX_WG_DIM, "numVisits");
	assertIntRange(visitSlots, 8, MAX_U32, "visitSlots");
	if (visitSlots % 8 !== 0) throw new RangeError(`visitSlots (${visitSlots}) must be a positive multiple of 8`);
	if (ring > 0 && (ring < 8 || ring % 8 !== 0 || ring > visitSlots)) {
		throw new RangeError(`ring (${ring}) must be 0 or a multiple of 8 in [8, ${visitSlots}]`);
	}
	if (ring === 0 && prevSeqPos + width > visitSlots) {
		throw new RangeError(`prevSeqPos + width (${prevSeqPos + width}) exceeds visitSlots (${visitSlots})`);
	}
	if (numVisits * visitSlots * kvHeads * 24 > MAX_U32 || numVisits * stageRows * kvHeads * 24 > MAX_U32) {
		throw new RangeError("treeKv35Commit indexing exceeds u32 bounds");
	}
	const wgX = Math.ceil((kvHeads * 28) / 64);
	if (wgX > MAX_WG_DIM) throw new RangeError(`treeKv35Commit wgX (${wgX}) exceeds ${MAX_WG_DIM}`);
	const ab = new ArrayBuffer(32);
	new Uint32Array(ab).set([width, kvHeads, prevSeqPos, ring, numVisits, visitSlots, stageRows === width ? 0 : stageRows, 0]);
	return { uniform: ab, wgX, wgY: width, wgZ: numVisits };
}

/**
 * 1. GPU Best-First Draft Tree Builder + Prompt-Copy Merge (W <= 8).
 *    Single workgroup (@workgroup_size(1)), 6 storage buffers (3 read, 3 read_write), ~2.4 KiB workgroup SRAM.
 *    Consumes DFlash2's [numDraft, 16, 16] Scores + [numDraft, 16] CandI + optional CopyIds[8].
 *    Produces OutTokens[8], OutParents[8] (root = 0xffffffffu), and packed OutMeta[9] (OutMeta[8] = outW).
 *    Guarantees: topological parent order (parents[r] < r), unique siblings under every parent,
 *    tokens < vocab, and noisy-OR prefix merge when prompt-copy matches a DFlash2 candidate.
 */
export const DF2_TREE_BUILD_WGSL = /* wgsl */ `
struct TreeBuildParams {
	width: u32,
	numDraft: u32,
	anchor: u32,
	vocab: u32,
	copyLen: u32,
	slope: f32,
	copyLogProb: f32,
	flags: u32,
	intercept0: vec4<f32>,
	intercept1: vec4<f32>, // .xyz = intercept[4..6], .w = copyRate
}
@group(0) @binding(0) var<uniform> p: TreeBuildParams;
@group(0) @binding(1) var<storage, read> Scores: array<f32>;
@group(0) @binding(2) var<storage, read> CandI: array<u32>;
@group(0) @binding(3) var<storage, read> CopyIds: array<u32>;
@group(0) @binding(4) var<storage, read_write> OutTokens: array<u32, 8>;
@group(0) @binding(5) var<storage, read_write> OutParents: array<u32, 8>;
@group(0) @binding(6) var<storage, read_write> OutMeta: array<u32, 9>;

var<workgroup> tokens: array<u32, 8>;
var<workgroup> parents: array<u32, 8>;
var<workgroup> nodeLogP: array<f32, 8>;
var<workgroup> nodeDepth: array<u32, 8>;
var<workgroup> nodeSlot: array<u32, 8>;
var<workgroup> nodeCopyOk: array<u32, 8>;
var<workgroup> fActive: array<u32, 64>;
var<workgroup> fParent: array<u32, 64>;
var<workgroup> fTok: array<u32, 64>;
var<workgroup> fDepth: array<u32, 64>;
var<workgroup> fSlot: array<u32, 64>;
var<workgroup> fCopyOk: array<u32, 64>;
var<workgroup> fLogP: array<f32, 64>;
var<workgroup> uTok: array<u32, 16>;
var<workgroup> uScore: array<f32, 16>;
var<workgroup> uSlot: array<u32, 16>;
var<workgroup> uExp: array<f32, 16>;
var<workgroup> uLogP: array<f32, 16>;
var<workgroup> used: array<u32, 16>;

fn isFiniteF32(v: f32) -> bool {
	return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

fn getIntercept(level: u32) -> f32 {
	switch (level) {
		case 0u: { return p.intercept0.x; }
		case 1u: { return p.intercept0.y; }
		case 2u: { return p.intercept0.z; }
		case 3u: { return p.intercept0.w; }
		case 4u: { return p.intercept1.x; }
		case 5u: { return p.intercept1.y; }
		default: { return p.intercept1.z; }
	}
}

fn calibratedLogProb(q: f32, level: u32) -> f32 {
	if ((p.flags & 1u) == 0u) {
		return log(max(q, 1e-7));
	}
	let qc = clamp(q, 1e-6, 1.0 - 1e-6);
	let lq = log(qc / (1.0 - qc));
	let z = clamp(p.slope * lq + getIntercept(level), -20.0, 20.0);
	// Stable log(sigmoid(z)) = z - log(1 + exp(z)) for z < 0, -log(1 + exp(-z)) for z >= 0.
	if (z >= 0.0) {
		let tail = exp(-z);
		let sum = 1.0 + tail;
		if (sum == 1.0) { return -tail; }
		// Compensate for rounding in the addition before taking the log.
		return -log(sum) * (tail / (sum - 1.0));
	}
	return z - log(1.0 + exp(z));
}

fn noisyOrLogProb(logA: f32, rateB: f32) -> f32 {
	let pA = clamp(exp(logA), 0.0, 1.0);
	let pB = clamp(rateB, 0.0, 1.0);
	let merged = 1.0 - (1.0 - pA) * (1.0 - pB);
	return log(max(merged, 1e-7));
}

@compute @workgroup_size(1)
fn main() {
	for (var i = 0u; i < 8u; i++) {
		OutTokens[i] = 0u;
		OutParents[i] = 0xffffffffu;
		OutMeta[i] = 0u;
	}
	OutMeta[8] = 0u;

	if (p.width == 0u || p.width > 8u || p.numDraft > 7u || p.copyLen > 7u || p.vocab == 0u || p.anchor >= p.vocab) {
		return;
	}
	if (p.numDraft > 0u && (arrayLength(&Scores) < p.numDraft * 256u || arrayLength(&CandI) < p.numDraft * 16u)) {
		return;
	}
	let useCopy = (p.flags & 2u) != 0u && p.copyLen > 0u;
	if (useCopy && arrayLength(&CopyIds) < p.copyLen) {
		return;
	}
	let copyRate = p.intercept1.w;
	if (useCopy && (!isFiniteF32(p.copyLogProb) || !isFiniteF32(copyRate) || copyRate <= 0.0 || copyRate >= 1.0)) {
		return;
	}

	tokens[0] = p.anchor;
	parents[0] = 0xffffffffu;
	nodeLogP[0] = 0.0;
	nodeDepth[0] = 0u;
	nodeSlot[0] = 0u;
	nodeCopyOk[0] = select(0u, 1u, useCopy);
	var outW = 1u;
	var fCount = 0u;

	// Expand a newly committed tree node into the frontier.
	var expandIdx = 0u;
	loop {
		if (outW >= p.width) { break; }
		if (expandIdx < outW) {
			let u = expandIdx;
			expandIdx += 1u;
			let depth = nodeDepth[u];
			let nextDepth = depth + 1u;
			let copyValid = nodeCopyOk[u] != 0u && depth < p.copyLen;
			var copyTok = 0xffffffffu;
			if (copyValid) { copyTok = CopyIds[depth]; }
			let copyTokOk = copyValid && copyTok < p.vocab;
			var copyMerged = false;

			if (depth < p.numDraft && nodeSlot[u] != 0xffffffffu) {
				let rowBase = (depth * 16u + nodeSlot[u]) * 16u;
				var uCount = 0u;
				var maxScore = -3.4028234663852886e38;
				for (var c = 0u; c < 16u; c++) {
					let tid = CandI[depth * 16u + c];
					let sc = Scores[rowBase + c];
					if (tid >= p.vocab || !isFiniteF32(sc)) { continue; }
					var dup = false;
					for (var j = 0u; j < uCount; j++) {
						if (uTok[j] == tid) {
							if (sc > uScore[j]) {
								uScore[j] = sc;
								uSlot[j] = c;
							}
							dup = true;
							break;
						}
					}
					if (!dup) {
						uTok[uCount] = tid;
						uScore[uCount] = sc;
						uSlot[uCount] = c;
						uCount += 1u;
					}
				}
				for (var j = 0u; j < uCount; j++) {
					if (uScore[j] > maxScore) { maxScore = uScore[j]; }
				}
				var sumExp = 0.0;
				for (var j = 0u; j < uCount; j++) {
					let e = exp(uScore[j] - maxScore);
					uExp[j] = e;
					sumExp += e;
				}
				if (uCount > 0u && sumExp > 0.0 && isFiniteF32(sumExp)) {
					// Precompute calibrated log-probabilities once per candidate (0-ULP identical to inner-loop evaluation).
					for (var j = 0u; j < uCount; j++) {
						used[j] = 0u;
						let q = uExp[j] / sumExp;
						var lp = calibratedLogProb(q, depth);
						if (copyTokOk && uTok[j] == copyTok) {
							lp = noisyOrLogProb(lp, copyRate);
						}
						uLogP[j] = lp;
					}
					// Push top min(uCount, remaining slots) candidates into frontier.
					let need = min(uCount, p.width - outW);
					let baseLP = nodeLogP[u];
					for (var k = 0u; k < need; k++) {
						var bestJ = 16u;
						var bestVal = -3.4028234663852886e38;
						var bestTok = 0xffffffffu;
						for (var j = 0u; j < uCount; j++) {
							if (used[j] != 0u) { continue; }
							let lp = uLogP[j];
							let tok = uTok[j];
							if (bestJ == 16u || lp > bestVal || (lp == bestVal && tok < bestTok)) {
								bestJ = j;
								bestVal = lp;
								bestTok = tok;
							}
						}
						if (bestJ == 16u || fCount >= 64u) { break; }
						used[bestJ] = 1u;
						let isMatch = copyTokOk && bestTok == copyTok;
						if (isMatch) { copyMerged = true; }
						fActive[fCount] = 1u;
						fParent[fCount] = u;
						fTok[fCount] = bestTok;
						fDepth[fCount] = nextDepth;
						fSlot[fCount] = uSlot[bestJ];
						fCopyOk[fCount] = select(0u, 1u, isMatch);
						fLogP[fCount] = baseLP + bestVal;
						fCount += 1u;
					}
					// If copyTok was in uTok[0..uCount-1] but outside the top-need cut, ensure it is still considered.
					if (copyTokOk && !copyMerged && fCount < 64u) {
						for (var j = 0u; j < uCount; j++) {
							if (uTok[j] == copyTok && used[j] == 0u) {
								fActive[fCount] = 1u;
								fParent[fCount] = u;
								fTok[fCount] = copyTok;
								fDepth[fCount] = nextDepth;
								fSlot[fCount] = uSlot[j];
								fCopyOk[fCount] = 1u;
								fLogP[fCount] = baseLP + uLogP[j];
								fCount += 1u;
								copyMerged = true;
								break;
							}
						}
					}
				}
			}

			// Copy-only candidate if prompt-copy token was not already present in DFlash2 candidates.
			if (copyTokOk && !copyMerged && fCount < 64u) {
				fActive[fCount] = 1u;
				fParent[fCount] = u;
				fTok[fCount] = copyTok;
				fDepth[fCount] = nextDepth;
				fSlot[fCount] = 0xffffffffu;
				fCopyOk[fCount] = 1u;
				fLogP[fCount] = nodeLogP[u] + p.copyLogProb;
				fCount += 1u;
			}
		}

		// Pick highest-score active frontier candidate (deterministic tie-break: parent, then token id).
		var pick = 64u;
		var pickLogP = -3.4028234663852886e38;
		var pickPar = 0xffffffffu;
		var pickTok = 0xffffffffu;
		for (var i = 0u; i < fCount; i++) {
			if (fActive[i] == 0u) { continue; }
			let lp = fLogP[i];
			let fp = fParent[i];
			let ft = fTok[i];
			if (pick == 64u || lp > pickLogP || (lp == pickLogP && (fp < pickPar || (fp == pickPar && ft < pickTok)))) {
				pick = i;
				pickLogP = lp;
				pickPar = fp;
				pickTok = ft;
			}
		}
		if (pick == 64u) { break; }
		fActive[pick] = 0u;

		// Belt-and-suspenders unique-sibling guard.
		var dupSib = false;
		for (var r = 1u; r < outW; r++) {
			if (parents[r] == pickPar && tokens[r] == pickTok) { dupSib = true; break; }
		}
		if (dupSib) { continue; }

		tokens[outW] = pickTok;
		parents[outW] = pickPar;
		nodeLogP[outW] = pickLogP;
		nodeDepth[outW] = fDepth[pick];
		nodeSlot[outW] = fSlot[pick];
		nodeCopyOk[outW] = fCopyOk[pick];
		outW += 1u;
	}

	var words: array<u32, 8>;
	words[0] = ${DFLASH_TREE_ROOT_META}u;
	for (var row = 1u; row < outW; row++) {
		let parent = parents[row];
		let word = words[parent];
		let taps = ((word & 0xfffu) >> 4u) | (parent << 8u);
		let mask = ((word >> 12u) & 255u) | (1u << row);
		let depth = ((word >> 20u) & 7u) + 1u;
		words[row] = taps | (mask << 12u) | (depth << 20u);
	}
	for (var row = 0u; row < outW; row++) {
		OutTokens[row] = tokens[row];
		OutParents[row] = parents[row];
		OutMeta[row] = words[row];
	}
	OutMeta[8] = outW;
}`;

function buildAdaptiveTreeBuildWgsl(base: string): string {
	const structAnchor = `	intercept1: vec4<f32>, // .xyz = intercept[4..6], .w = copyRate
}`;
	const structRepl = `	intercept1: vec4<f32>, // .xyz = intercept[4..6], .w = copyRate
	cost0: vec4<f32>, // costMs[0..3] (W=1..4)
	cost1: vec4<f32>, // costMs[4..7] (W=5..8)
	minAdaptiveWidth: u32,
	probBeta: f32,
	probAlpha: f32,
	_pad: u32,
}`;
	const helperAnchor = `fn getIntercept(level: u32) -> f32 {`;
	const helperRepl = `fn getCost(idx: u32) -> f32 {
	switch (idx) {
		case 0u: { return p.cost0.x; }
		case 1u: { return p.cost0.y; }
		case 2u: { return p.cost0.z; }
		case 3u: { return p.cost0.w; }
		case 4u: { return p.cost1.x; }
		case 5u: { return p.cost1.y; }
		case 6u: { return p.cost1.z; }
		default: { return p.cost1.w; }
	}
}

fn getIntercept(level: u32) -> f32 {`;
	const guardAnchor = `	if (useCopy && (!isFiniteF32(p.copyLogProb) || !isFiniteF32(copyRate) || copyRate <= 0.0 || copyRate >= 1.0)) {
		return;
	}`;
	const guardRepl = `${guardAnchor}
	if (p.minAdaptiveWidth > p.width || !isFiniteF32(p.probBeta) || p.probBeta <= 0.0 || !isFiniteF32(p.probAlpha) || p.probAlpha < 0.0) {
		return;
	}
	if (p.minAdaptiveWidth > 0u) {
		for (var w = p.minAdaptiveWidth; w <= p.width; w++) {
			let c = getCost(w - 1u);
			if (!isFiniteF32(c) || c <= 0.0) {
				return;
			}
		}
	}`;
	const truncAnchor = `	var words: array<u32, 8>;`;
	const truncRepl = `	if (p.minAdaptiveWidth >= 1u && outW >= p.minAdaptiveWidth) {
		var expAcc = 1.0;
		var bestW = p.minAdaptiveWidth;
		var bestRate = -1.0;
		for (var w = 1u; w <= outW; w++) {
			if (w > 1u) {
				let scaledLogP = clamp(nodeLogP[w - 1u] * p.probBeta, -88.0, 0.0);
				expAcc += p.probAlpha * exp(scaledLogP);
				if (!isFiniteF32(expAcc)) {
					return;
				}
			}
			if (w >= p.minAdaptiveWidth) {
				let c = getCost(w - 1u);
				let rate = expAcc / c;
				if (!isFiniteF32(rate)) {
					return;
				}
				if (rate > bestRate) {
					bestRate = rate;
					bestW = w;
				}
			}
		}
		outW = bestW;
	}

	var words: array<u32, 8>;`;

	for (const [label, a] of [["struct", structAnchor], ["helper", helperAnchor], ["guard", guardAnchor], ["trunc", truncAnchor]] as const) {
		if (!base.includes(a)) throw new Error(`DF2_TREE_BUILD_ADAPTIVE_WGSL missing anchor: ${label}`);
	}
	return base
		.replace(structAnchor, structRepl)
		.replace(helperAnchor, helperRepl)
		.replace(guardAnchor, guardRepl)
		.replace(truncAnchor, truncRepl);
}

/**
 * 1b. Opt-in Zero-Parameter GPU Adaptive Tree Width Builder (same 6 storage bindings as `DF2_TREE_BUILD_WGSL`,
 *     112-byte uniform from `dflashTreeAdaptiveBuildParams`). When `minAdaptiveWidth == 0`, output is bit-identical
 *     to `DF2_TREE_BUILD_WGSL`; when `minAdaptiveWidth in 1..width`, truncates the prefix-topological best-first tree
 *     to `argmax_{w in [minAdaptiveWidth..outW]} (1 + alpha * sum_{i=1..w-1} exp(clamp(nodeLogP[i]*beta, -88, 0))) / costMs[w-1]`.
 */
export const DF2_TREE_BUILD_ADAPTIVE_WGSL = buildAdaptiveTreeBuildWgsl(DF2_TREE_BUILD_WGSL);

/** Returns true iff the device supports fixed 32-lane single-subgroup tree build (no split-subgroup hazard at WG=32). */
export function df2TreeBuildSg32Supported(device: GPUDevice): boolean {
	if (!device.features.has("subgroups")) return false;
	const info = (device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }).adapterInfo;
	return info !== undefined && info.subgroupMinSize === 32 && info.subgroupMaxSize === 32;
}

function buildTreeBuildSg32Wgsl(adaptive: boolean): string {
	return /* wgsl */ `enable subgroups;
diagnostic(off, subgroup_uniformity);
struct TreeBuildParams {
	width: u32,
	numDraft: u32,
	anchor: u32,
	vocab: u32,
	copyLen: u32,
	slope: f32,
	copyLogProb: f32,
	flags: u32,
	intercept0: vec4<f32>,
	intercept1: vec4<f32>,${adaptive ? `
	cost0: vec4<f32>,
	cost1: vec4<f32>,
	minAdaptiveWidth: u32,
	probBeta: f32,
	probAlpha: f32,
	_pad: u32,` : ""}
}
@group(0) @binding(0) var<uniform> p: TreeBuildParams;
@group(0) @binding(1) var<storage, read> Scores: array<f32>;
@group(0) @binding(2) var<storage, read> CandI: array<u32>;
@group(0) @binding(3) var<storage, read> CopyIds: array<u32>;
@group(0) @binding(4) var<storage, read_write> OutTokens: array<u32, 8>;
@group(0) @binding(5) var<storage, read_write> OutParents: array<u32, 8>;
@group(0) @binding(6) var<storage, read_write> OutMeta: array<u32, 9>;

fn isFiniteF32(v: f32) -> bool {
	return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

fn f32ToOrd(v: f32) -> u32 {
	// Total IEEE-754 order in [0x007fffffu (-Inf) .. 0xff800000u (+Inf)], strictly > 0u (inactive sentinel), normalizing -0.0 == +0.0.
	let b = select(bitcast<u32>(v), 0u, v == 0.0);
	return select(b | 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}
${adaptive ? `
fn getCost(idx: u32) -> f32 {
	switch (idx) {
		case 0u: { return p.cost0.x; }
		case 1u: { return p.cost0.y; }
		case 2u: { return p.cost0.z; }
		case 3u: { return p.cost0.w; }
		case 4u: { return p.cost1.x; }
		case 5u: { return p.cost1.y; }
		case 6u: { return p.cost1.z; }
		default: { return p.cost1.w; }
	}
}
` : ""}
fn getIntercept(level: u32) -> f32 {
	switch (level) {
		case 0u: { return p.intercept0.x; }
		case 1u: { return p.intercept0.y; }
		case 2u: { return p.intercept0.z; }
		case 3u: { return p.intercept0.w; }
		case 4u: { return p.intercept1.x; }
		case 5u: { return p.intercept1.y; }
		default: { return p.intercept1.z; }
	}
}

fn calibratedLogProb(q: f32, level: u32) -> f32 {
	if ((p.flags & 1u) == 0u) {
		return log(max(q, 1e-7));
	}
	let qc = clamp(q, 1e-6, 1.0 - 1e-6);
	let lq = log(qc / (1.0 - qc));
	let z = clamp(p.slope * lq + getIntercept(level), -20.0, 20.0);
	if (z >= 0.0) {
		let tail = exp(-z);
		let sum = 1.0 + tail;
		if (sum == 1.0) { return -tail; }
		return -log(sum) * (tail / (sum - 1.0));
	}
	return z - log(1.0 + exp(z));
}

fn noisyOrLogProb(logA: f32, rateB: f32) -> f32 {
	let pA = clamp(exp(logA), 0.0, 1.0);
	let pB = clamp(rateB, 0.0, 1.0);
	let merged = 1.0 - (1.0 - pA) * (1.0 - pB);
	return log(max(merged, 1e-7));
}

@compute @workgroup_size(32)
fn main(
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_invocation_id) lane: u32,
	@builtin(subgroup_size) sgSize: u32,
) {
	// Local IDs need not match subgroup lanes. The same invocation must clear and publish each slot.
	// A partial subgroup cannot shuffle a full tree. Clear by local ID and leave its width at zero.
	let fullGroup = sgSize == 32u && subgroupAdd(1u) == 32u;
	let owner = select(lid.x, lane, fullGroup);
	if (owner < 8u) {
		OutTokens[owner] = 0u;
		OutParents[owner] = 0xffffffffu;
		OutMeta[owner] = 0u;
	}
	if (owner == 0u) { OutMeta[8] = 0u; }
	if (!fullGroup) { return; }

	if (p.width == 0u || p.width > 8u || p.numDraft > 7u || p.copyLen > 7u || p.vocab == 0u || p.anchor >= p.vocab) {
		return;
	}
	if (p.numDraft > 0u && (arrayLength(&Scores) < p.numDraft * 256u || arrayLength(&CandI) < p.numDraft * 16u)) {
		return;
	}
	let useCopy = (p.flags & 2u) != 0u && p.copyLen > 0u;
	if (useCopy && arrayLength(&CopyIds) < p.copyLen) {
		return;
	}
	let copyRate = p.intercept1.w;
	if (useCopy && (!isFiniteF32(p.copyLogProb) || !isFiniteF32(copyRate) || copyRate <= 0.0 || copyRate >= 1.0)) {
		return;
	}${adaptive ? `
	if (p.minAdaptiveWidth > p.width || !isFiniteF32(p.probBeta) || p.probBeta <= 0.0 || !isFiniteF32(p.probAlpha) || p.probAlpha < 0.0) {
		return;
	}
	if (p.minAdaptiveWidth > 0u) {
		for (var w = p.minAdaptiveWidth; w <= p.width; w++) {
			let c = getCost(w - 1u);
			if (!isFiniteF32(c) || c <= 0.0) {
				return;
			}
		}
	}` : ""}

	// Lanes 0..7 hold tree node state in registers; lanes 0..31 each hold two frontier slots (lane, lane + 32).
	var nTok = select(0u, p.anchor, lane == 0u);
	var nPar = 0xffffffffu;
	var nLogP = 0.0;
	var nDepth = 0u;
	var nSlot = 0u;
	var nCopyOk = select(0u, select(0u, 1u, useCopy), lane == 0u);
	var outW = 1u;
	var expandIdx = 0u;

	var fA0 = 0u; var fP0 = 0u; var fT0 = 0u; var fD0 = 0u; var fS0 = 0u; var fC0 = 0u; var fL0 = 0.0;
	var fA1 = 0u; var fP1 = 0u; var fT1 = 0u; var fD1 = 0u; var fS1 = 0u; var fC1 = 0u; var fL1 = 0.0;
	var fCount = 0u;

	for (var step = 0u; step < 64u; step++) {
		if (outW >= p.width) { break; }
		if (expandIdx < outW) {
			let u = expandIdx;
			expandIdx += 1u;
			let depth = subgroupShuffle(nDepth, u);
			let slot = subgroupShuffle(nSlot, u);
			let copyOk = subgroupShuffle(nCopyOk, u);
			let baseLP = subgroupShuffle(nLogP, u);
			let nextDepth = depth + 1u;
			let copyValid = copyOk != 0u && depth < p.copyLen;
			var copyTok = 0xffffffffu;
			if (copyValid) { copyTok = CopyIds[depth]; }
			let copyTokOk = copyValid && copyTok < p.vocab;
			var copyMerged = false;

			if (depth < p.numDraft && slot != 0xffffffffu) {
				let rowBase = (depth * 16u + slot) * 16u;
				let isC = lane < 16u;
				let rawT = select(0xffffffffu, CandI[depth * 16u + min(lane, 15u)], isC);
				let rawS = select(-3.4028234663852886e38, Scores[rowBase + min(lane, 15u)], isC);
				let rawOk = isC && rawT < p.vocab && isFiniteF32(rawS);

				var uT = 0xffffffffu;
				var uS = -3.4028234663852886e38;
				var uSl = 0u;
				var uCount = 0u;
				for (var c = 0u; c < 16u; c++) {
					let tid = subgroupShuffle(rawT, c);
					let sc = subgroupShuffle(rawS, c);
					let ok = subgroupShuffle(select(0u, 1u, rawOk), c) != 0u;
					if (!ok) { continue; }
					let hit = lane < uCount && uT == tid;
					if (subgroupAny(hit)) {
						if (hit && sc > uS) { uS = sc; uSl = c; }
					} else {
						if (lane == uCount) { uT = tid; uS = sc; uSl = c; }
						uCount += 1u;
					}
				}

				let activeU = lane < uCount;
				let maxScore = subgroupMax(select(-3.4028234663852886e38, uS, activeU));
				let e = select(0.0, exp(uS - maxScore), activeU);
				// Exact-order sequential sumExp matching DF2_TREE_BUILD_WGSL bit-for-bit.
				var sumExp = 0.0;
				for (var j = 0u; j < uCount; j++) { sumExp += subgroupShuffle(e, j); }

				if (uCount > 0u && sumExp > 0.0 && isFiniteF32(sumExp)) {
					var lp = 0.0;
					if (activeU) {
						let q = e / sumExp;
						lp = calibratedLogProb(q, depth);
						if (copyTokOk && uT == copyTok) { lp = noisyOrLogProb(lp, copyRate); }
					}
					var usedFlag = !activeU;
					let need = min(uCount, p.width - outW);
					for (var k = 0u; k < need; k++) {
						let ord = select(0u, f32ToOrd(lp), !usedFlag);
						let bestOrd = subgroupMax(ord);
						let isBest = !usedFlag && ord == bestOrd;
						let bestTok = subgroupMin(select(0xffffffffu, uT, isBest));
						let winJ = subgroupMin(select(32u, lane, isBest && uT == bestTok));
						if (winJ >= 16u || fCount >= 64u) { break; }
						if (lane == winJ) { usedFlag = true; }
						let bestLp = subgroupShuffle(lp, winJ);
						let winSlot = subgroupShuffle(uSl, winJ);
						let isMatch = copyTokOk && bestTok == copyTok;
						if (isMatch) { copyMerged = true; }
						if (fCount < 32u) {
							if (lane == fCount) { fA0 = 1u; fP0 = u; fT0 = bestTok; fD0 = nextDepth; fS0 = winSlot; fC0 = select(0u, 1u, isMatch); fL0 = baseLP + bestLp; }
						} else {
							if (lane == fCount - 32u) { fA1 = 1u; fP1 = u; fT1 = bestTok; fD1 = nextDepth; fS1 = winSlot; fC1 = select(0u, 1u, isMatch); fL1 = baseLP + bestLp; }
						}
						fCount += 1u;
					}
					if (copyTokOk && !copyMerged && fCount < 64u) {
						let matchJ = subgroupMin(select(32u, lane, !usedFlag && uT == copyTok));
						if (matchJ < 16u) {
							let mSlot = subgroupShuffle(uSl, matchJ);
							let mLp = subgroupShuffle(lp, matchJ);
							if (fCount < 32u) {
								if (lane == fCount) { fA0 = 1u; fP0 = u; fT0 = copyTok; fD0 = nextDepth; fS0 = mSlot; fC0 = 1u; fL0 = baseLP + mLp; }
							} else {
								if (lane == fCount - 32u) { fA1 = 1u; fP1 = u; fT1 = copyTok; fD1 = nextDepth; fS1 = mSlot; fC1 = 1u; fL1 = baseLP + mLp; }
							}
							fCount += 1u;
							copyMerged = true;
						}
					}
				}
			}

			if (copyTokOk && !copyMerged && fCount < 64u) {
				if (fCount < 32u) {
					if (lane == fCount) { fA0 = 1u; fP0 = u; fT0 = copyTok; fD0 = nextDepth; fS0 = 0xffffffffu; fC0 = 1u; fL0 = baseLP + p.copyLogProb; }
				} else {
					if (lane == fCount - 32u) { fA1 = 1u; fP1 = u; fT1 = copyTok; fD1 = nextDepth; fS1 = 0xffffffffu; fC1 = 1u; fL1 = baseLP + p.copyLogProb; }
				}
				fCount += 1u;
			}
		}

		if (!subgroupAny(fA0 != 0u || fA1 != 0u)) { break; }
		let o0 = select(0u, f32ToOrd(fL0), fA0 != 0u);
		let o1 = select(0u, f32ToOrd(fL1), fA1 != 0u);
		let bestOrd = subgroupMax(max(o0, o1));
		let m0 = fA0 != 0u && o0 == bestOrd;
		let m1 = fA1 != 0u && o1 == bestOrd;
		let p0 = select(0xffffffffu, fP0, m0);
		let p1 = select(0xffffffffu, fP1, m1);
		let bestPar = subgroupMin(min(p0, p1));
		let t0 = select(0xffffffffu, fT0, m0 && fP0 == bestPar);
		let t1 = select(0xffffffffu, fT1, m1 && fP1 == bestPar);
		let bestTok = subgroupMin(min(t0, t1));
		let idx0 = select(64u, lane, m0 && fP0 == bestPar && fT0 == bestTok);
		let idx1 = select(64u, lane + 32u, m1 && fP1 == bestPar && fT1 == bestTok);
		let pick = subgroupMin(min(idx0, idx1));
		if (pick >= 64u) { break; }

		var pLogP = 0.0;
		var pDepth = 0u;
		var pSlot = 0u;
		var pCopyOk = 0u;
		if (pick < 32u) {
			if (lane == pick) { fA0 = 0u; }
			pLogP = subgroupShuffle(fL0, pick);
			pDepth = subgroupShuffle(fD0, pick);
			pSlot = subgroupShuffle(fS0, pick);
			pCopyOk = subgroupShuffle(fC0, pick);
		} else {
			let pl = pick - 32u;
			if (lane == pl) { fA1 = 0u; }
			pLogP = subgroupShuffle(fL1, pl);
			pDepth = subgroupShuffle(fD1, pl);
			pSlot = subgroupShuffle(fS1, pl);
			pCopyOk = subgroupShuffle(fC1, pl);
		}

		if (subgroupAny(lane >= 1u && lane < outW && nPar == bestPar && nTok == bestTok)) { continue; }
		if (lane == outW) {
			nTok = bestTok;
			nPar = bestPar;
			nLogP = pLogP;
			nDepth = pDepth;
			nSlot = pSlot;
			nCopyOk = pCopyOk;
		}
		outW += 1u;
	}${adaptive ? `

	if (p.minAdaptiveWidth >= 1u && outW >= p.minAdaptiveWidth) {
		var expAcc = 1.0;
		var bestW = p.minAdaptiveWidth;
		var bestRate = -1.0;
		for (var w = 1u; w <= outW; w++) {
			if (w > 1u) {
				let lp = subgroupShuffle(nLogP, w - 1u);
				let scaledLogP = clamp(lp * p.probBeta, -88.0, 0.0);
				expAcc += p.probAlpha * exp(scaledLogP);
				if (!isFiniteF32(expAcc)) { return; }
			}
			if (w >= p.minAdaptiveWidth) {
				let c = getCost(w - 1u);
				let rate = expAcc / c;
				if (!isFiniteF32(rate)) { return; }
				if (rate > bestRate) {
					bestRate = rate;
					bestW = w;
				}
			}
		}
		outW = bestW;
	}` : ""}

	var word = select(0u, ${DFLASH_TREE_ROOT_META}u, lane == 0u);
	for (var row = 1u; row < outW; row++) {
		let par = subgroupShuffle(nPar, row);
		let pw = subgroupShuffle(word, par);
		let taps = ((pw & 0xfffu) >> 4u) | (par << 8u);
		let mask = ((pw >> 12u) & 255u) | (1u << row);
		let depth = ((pw >> 20u) & 7u) + 1u;
		if (lane == row) { word = taps | (mask << 12u) | (depth << 20u); }
	}
	if (lane < outW) {
		OutTokens[lane] = nTok;
		OutParents[lane] = nPar;
		OutMeta[lane] = word;
	}
	if (lane == 0u) { OutMeta[8] = outW; }
}`;
}

/** 1c. Fixed 32-lane single-subgroup 0-ULP GPU tree builder (auto-gated via `df2TreeBuildSg32Supported`). */
export const DF2_TREE_BUILD_SG32_WGSL = buildTreeBuildSg32Wgsl(false);

/** 1d. Fixed 32-lane single-subgroup 0-ULP GPU adaptive tree builder (auto-gated via `df2TreeBuildSg32Supported`). */
export const DF2_TREE_BUILD_ADAPTIVE_SG32_WGSL = buildTreeBuildSg32Wgsl(true);

/**
 * Sampled Gumbel-max transform for any DFlash2 tree builder (`DF2_TREE_BUILD_WGSL`,
 * `DF2_TREE_BUILD_ADAPTIVE_WGSL`, `DF2_TREE_BUILD_SG32_WGSL`, or `DF2_TREE_BUILD_ADAPTIVE_SG32_WGSL`).
 * Adds target-matched Gumbel noise `sp.temperature * smpl_gumbel(smpl_row_key(sp.seed, sp.basePos + depth), tid)`
 * (binding 7) to each candidate score before softmax & best-first expansion so both branching and adaptive width
 * follow the exact coupled Gumbel-max target distribution. Scalar and SG32 forms produce 0-ULP identical trees.
 */
export function sampledDFlashTreeBuildWGSL(greedy: string): string {
	const once = (text: string, from: string, to: string, label: string): string => {
		const n = text.split(from).length - 1;
		if (n !== 1) throw new Error(`sampledDFlashTreeBuildWGSL: expected 1 x ${label}, found ${n}`);
		return text.split(from).join(to);
	};
	const metaBinding = "@group(0) @binding(6) var<storage, read_write> OutMeta: array<u32, 9>;";
	let t = once(greedy, metaBinding, `${metaBinding}\n${sampleParamsWGSL(7)}`, "OutMeta binding");
	if (t.includes("let rowBase = (depth * 16u + slot) * 16u;")) {
		// SG32 form
		t = once(
			t,
			"\t\t\t\tlet rowBase = (depth * 16u + slot) * 16u;\n" +
				"\t\t\t\tlet isC = lane < 16u;\n" +
				"\t\t\t\tlet rawT = select(0xffffffffu, CandI[depth * 16u + min(lane, 15u)], isC);\n" +
				"\t\t\t\tlet rawS = select(-3.4028234663852886e38, Scores[rowBase + min(lane, 15u)], isC);\n" +
				"\t\t\t\tlet rawOk = isC && rawT < p.vocab && isFiniteF32(rawS);\n",
			"\t\t\t\tlet rowBase = (depth * 16u + slot) * 16u;\n" +
				"\t\t\t\tlet rowKey = smpl_row_key(sp.seed, sp.basePos + depth);\n" +
				"\t\t\t\tlet isC = lane < 16u;\n" +
				"\t\t\t\tlet rawT = select(0xffffffffu, CandI[depth * 16u + min(lane, 15u)], isC);\n" +
				"\t\t\t\tlet rawS0 = select(-3.4028234663852886e38, Scores[rowBase + min(lane, 15u)], isC);\n" +
				"\t\t\t\tlet rawOk0 = isC && rawT < p.vocab && isFiniteF32(rawS0);\n" +
				"\t\t\t\tlet rawS = select(-3.4028234663852886e38, rawS0 + sp.temperature * smpl_gumbel(rowKey, select(0u, rawT, rawOk0)), rawOk0);\n" +
				"\t\t\t\tlet rawOk = rawOk0 && isFiniteF32(rawS);\n",
			"sg32 candidate score load",
		);
		return t;
	}
	// Scalar form
	t = once(
		t,
		"\t\t\t\tlet rowBase = (depth * 16u + nodeSlot[u]) * 16u;\n",
		"\t\t\t\tlet rowBase = (depth * 16u + nodeSlot[u]) * 16u;\n\t\t\t\tlet rowKey = smpl_row_key(sp.seed, sp.basePos + depth);\n",
		"scalar rowBase",
	);
	t = once(
		t,
		"\t\t\t\t\tlet tid = CandI[depth * 16u + c];\n" +
			"\t\t\t\t\tlet sc = Scores[rowBase + c];\n" +
			"\t\t\t\t\tif (tid >= p.vocab || !isFiniteF32(sc)) { continue; }\n",
		"\t\t\t\t\tlet tid = CandI[depth * 16u + c];\n" +
			"\t\t\t\t\tlet rawSc = Scores[rowBase + c];\n" +
			"\t\t\t\t\tif (tid >= p.vocab || !isFiniteF32(rawSc)) { continue; }\n" +
			"\t\t\t\t\tlet sc = rawSc + sp.temperature * smpl_gumbel(rowKey, tid);\n" +
			"\t\t\t\t\tif (!isFiniteF32(sc)) { continue; }\n",
		"scalar candidate score load",
	);
	return t;
}

/**
 * 2. Standalone GPU Tree Row Descriptor Producer (crediting siskin art_f3e7295e53).
 *    Validates Parents[0..width-1] (root = 0xffffffffu, parents[row] < row) before publishing.
 *    Always clears Meta[0..8] first so rejected trees leave Meta[8] == 0u.
 */
export const DF2_TREE_META_WGSL = /* wgsl */ `
struct TreeMetaParams { width: u32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> p: TreeMetaParams;
@group(0) @binding(1) var<storage, read> Parents: array<u32, 8>;
@group(0) @binding(2) var<storage, read_write> Meta: array<u32, 9>;

@compute @workgroup_size(1)
fn main() {
	for (var i = 0u; i < 9u; i++) { Meta[i] = 0u; }
	if (p.width == 0u || p.width > 8u || Parents[0] != 0xffffffffu) { return; }
	for (var row = 1u; row < p.width; row++) {
		if (Parents[row] >= row) { return; }
	}
	var words: array<u32, 8>;
	words[0] = ${DFLASH_TREE_ROOT_META}u;
	for (var row = 1u; row < p.width; row++) {
		let parent = Parents[row];
		let word = words[parent];
		let taps = ((word & 0xfffu) >> 4u) | (parent << 8u);
		let mask = ((word >> 12u) & 255u) | (1u << row);
		let depth = ((word >> 20u) & 7u) + 1u;
		words[row] = taps | (mask << 12u) | (depth << 20u);
	}
	for (var row = 0u; row < p.width; row++) { Meta[row] = words[row]; }
	Meta[8] = p.width;
}`;

/**
 * 3a. Non-destructive W <= 8 Tree Static Short-Conv (crediting siskin art_e762609e2d / art_5a75148e4d).
 *     Uses O(1) packed taps in Meta[k] (0..7 = X[row], 8..10 = State[0..2]), keeping exact SPEC_SCONV_STATIC_FWD_WGSL arithmetic.
 *     No-op if Meta[8] != p.numTokens or p.numTokens > 8. Storage buffers: 5. Dispatch: (ceil(C / 64), width, 1).
 */
export const SPEC_TREE_SCONV_STATIC_FWD_WGSL = /* wgsl */ `
const INV_SCALE: f32 = 0.4472135954999579; // 1 / sqrt(5)
struct SconvParams { numTokens: u32, channels: u32, numHeads: u32, headDim: u32 }
@group(0) @binding(0) var<uniform> p: SconvParams;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> State: array<f32>;
@group(0) @binding(4) var<storage, read> Meta: array<u32, 9>;
@group(0) @binding(5) var<storage, read_write> Out: array<f32>;

fn readTap(id: u32, c: u32, C: u32, maxTok: u32) -> f32 {
	if (id >= 8u) { return State[min(id - 8u, 2u) * C + c]; }
	return X[min(id, maxTok - 1u) * C + c];
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let c = gid.x;
	let k = gid.y;
	if (c >= p.channels || p.numTokens == 0u || p.numTokens > 8u || Meta[8] != p.numTokens || k >= p.numTokens) { return; }
	let C = p.channels;
	let word = Meta[k];
	let s0 = readTap(word & 15u, c, C, p.numTokens);
	let s1 = readTap((word >> 4u) & 15u, c, C, p.numTokens);
	let s2 = readTap((word >> 8u) & 15u, c, C, p.numTokens);
	let x = X[k * C + c];
	let wp = W[c];
	let w0 = bitcast<f32>(wp.x << 16u);
	let w1 = bitcast<f32>(wp.x & 0xffff0000u);
	let w2 = bitcast<f32>(wp.y << 16u);
	let w3 = bitcast<f32>(wp.y & 0xffff0000u);
	let conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
	Out[k * C + c] = (conv + x) * INV_SCALE;
}`;

/**
 * 3b. Fused Tree Static Short-Conv + Residual Add (0-ULP FMA guard matching SPEC_SCONV_STATIC_FWD_ADD_WGSL).
 *     Storage buffers: 6. Dispatch: (ceil(C / 64), width, 1).
 */
export const SPEC_TREE_SCONV_STATIC_FWD_ADD_WGSL = /* wgsl */ `
const INV_SCALE: f32 = 0.4472135954999579; // 1 / sqrt(5)
struct SconvParams { numTokens: u32, channels: u32, numHeads: u32, headDim: u32 }
@group(0) @binding(0) var<uniform> p: SconvParams;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> State: array<f32>;
@group(0) @binding(4) var<storage, read> Residual: array<f32>;
@group(0) @binding(5) var<storage, read> Meta: array<u32, 9>;
@group(0) @binding(6) var<storage, read_write> Out: array<f32>;

fn readTap(id: u32, c: u32, C: u32, maxTok: u32) -> f32 {
	if (id >= 8u) { return State[min(id - 8u, 2u) * C + c]; }
	return X[min(id, maxTok - 1u) * C + c];
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let c = gid.x;
	let k = gid.y;
	if (c >= p.channels || p.numTokens == 0u || p.numTokens > 8u || Meta[8] != p.numTokens || k >= p.numTokens) { return; }
	let C = p.channels;
	let word = Meta[k];
	let s0 = readTap(word & 15u, c, C, p.numTokens);
	let s1 = readTap((word >> 4u) & 15u, c, C, p.numTokens);
	let s2 = readTap((word >> 8u) & 15u, c, C, p.numTokens);
	let x = X[k * C + c];
	let wp = W[c];
	let w0 = bitcast<f32>(wp.x << 16u);
	let w1 = bitcast<f32>(wp.x & 0xffff0000u);
	let w2 = bitcast<f32>(wp.y << 16u);
	let w3 = bitcast<f32>(wp.y & 0xffff0000u);
	let conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
	let idx = k * C + c;
	let y = bitcast<f32>(bitcast<u32>((conv + x) * INV_SCALE) ^ (p.channels >> 31u));
	Out[idx] = y + Residual[idx];
}`;

/**
 * 3b-kv. Fused Sliding K+V Tree Static Short-Conv (`wg.z = 0` -> K, `wg.z = 1` -> V).
 *        0-ULP identical to dispatching `SPEC_TREE_SCONV_STATIC_FWD_WGSL` twice, eliminating 36 dispatches/step
 *        across Inkling 2 Mini's 36 sliding visits. Strict overflow-safe bounds checks precede any access.
 *        Storage buffers: 6. Uniform: 1. Dispatch: (ceil(C / 64), width, 2), @workgroup_size(64).
 */
export const SPEC_TREE_SCONV_STATIC_KV_FWD_WGSL = /* wgsl */ `
const INV_SCALE: f32 = 0.4472135954999579; // 1 / sqrt(5)
struct TreeStaticKvSconvParams { numTokens: u32, channels: u32, outStride: u32, _p0: u32 }
@group(0) @binding(0) var<uniform> p: TreeStaticKvSconvParams;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> State: array<f32>;
@group(0) @binding(4) var<storage, read> Meta: array<u32, 9>;
@group(0) @binding(5) var<storage, read_write> Out: array<f32>;
@group(0) @binding(6) var<storage, read> VW: array<vec2<u32>>;

fn readKvTap(id: u32, c: u32, C: u32, maxTok: u32, side: u32) -> f32 {
	if (id >= 8u) { return State[(side * 3u + min(id - 8u, 2u)) * C + c]; }
	return X[(side * maxTok + min(id, maxTok - 1u)) * C + c];
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let c = gid.x;
	let k = gid.y;
	let side = gid.z;
	if (p.channels == 0u || p.channels > ${MAX_WG_DIM * 64}u || p.numTokens == 0u || p.numTokens > 8u) { return; }
	if (c >= p.channels || k >= p.numTokens || side > 1u || Meta[8] != p.numTokens) { return; }
	let C = p.channels;
	let oNeed = p.numTokens * C;
	let outLen = arrayLength(&Out);
	if (p.outStride < oNeed || arrayLength(&X) < 2u * oNeed || arrayLength(&State) < 6u * C) { return; }
	if (arrayLength(&W) < C || arrayLength(&VW) < C || outLen < oNeed || p.outStride > outLen || outLen - p.outStride < oNeed) { return; }
	let word = Meta[k];
	let s0 = readKvTap(word & 15u, c, C, p.numTokens, side);
	let s1 = readKvTap((word >> 4u) & 15u, c, C, p.numTokens, side);
	let s2 = readKvTap((word >> 8u) & 15u, c, C, p.numTokens, side);
	let x = X[(side * p.numTokens + k) * C + c];
	var wp = W[c];
	if (side == 1u) { wp = VW[c]; }
	let w0 = bitcast<f32>(wp.x << 16u);
	let w1 = bitcast<f32>(wp.x & 0xffff0000u);
	let w2 = bitcast<f32>(wp.y << 16u);
	let w3 = bitcast<f32>(wp.y & 0xffff0000u);
	let conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
	Out[side * p.outStride + k * C + c] = (conv + x) * INV_SCALE;
}`;

/**
 * 3b-kv-pair. Fused Sliding K+V Tree Static Short-Conv with separate K/V conv state buffers (`wg.z = 0` -> K, `wg.z = 1` -> V).
 *             0-ULP identical to dispatching `SPEC_TREE_SCONV_STATIC_FWD_WGSL` twice, cutting sliding K+V dispatches in half (80 -> 40/step).
 *             Pure WebGPU 1.0, 7 storage buffers (<= 8 min), strict overflow-safe bounds checks. Dispatch: (ceil(C / 64), width, 2).
 */
export const SPEC_TREE_SCONV_STATIC_KV_PAIR_FWD_WGSL = /* wgsl */ `
const INV_SCALE: f32 = 0.4472135954999579; // 1 / sqrt(5)
struct TreeStaticKvPairSconvParams { numTokens: u32, channels: u32, inVOffF32: u32, outVOffF32: u32 }
@group(0) @binding(0) var<uniform> p: TreeStaticKvPairSconvParams;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> WK: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> StateK: array<f32>;
@group(0) @binding(4) var<storage, read> WV: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read> StateV: array<f32>;
@group(0) @binding(6) var<storage, read> Meta: array<u32, 9>;
@group(0) @binding(7) var<storage, read_write> Out: array<f32>;

fn readTapK(id: u32, c: u32, C: u32, maxTok: u32) -> f32 {
	if (id >= 8u) { return StateK[min(id - 8u, 2u) * C + c]; }
	return X[min(id, maxTok - 1u) * C + c];
}

fn readTapV(id: u32, c: u32, C: u32, maxTok: u32, inVOff: u32) -> f32 {
	if (id >= 8u) { return StateV[min(id - 8u, 2u) * C + c]; }
	return X[inVOff + min(id, maxTok - 1u) * C + c];
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let c = gid.x;
	let k = gid.y;
	let side = gid.z;
	if (p.channels == 0u || p.channels > ${MAX_WG_DIM * 64}u || p.numTokens == 0u || p.numTokens > 8u) { return; }
	if (c >= p.channels || k >= p.numTokens || side > 1u || Meta[8] != p.numTokens) { return; }
	let C = p.channels;
	let need = p.numTokens * C;
	let xLen = arrayLength(&X);
	let outLen = arrayLength(&Out);
	if (p.inVOffF32 < need || p.inVOffF32 > xLen || xLen - p.inVOffF32 < need) { return; }
	if (p.outVOffF32 < need || p.outVOffF32 > outLen || outLen - p.outVOffF32 < need) { return; }
	if (arrayLength(&WK) < C || arrayLength(&WV) < C || arrayLength(&StateK) < 3u * C || arrayLength(&StateV) < 3u * C) { return; }
	let word = Meta[k];
	var s0: f32; var s1: f32; var s2: f32; var x: f32; var wp: vec2<u32>;
	var outOff: u32;
	if (side == 0u) {
		s0 = readTapK(word & 15u, c, C, p.numTokens);
		s1 = readTapK((word >> 4u) & 15u, c, C, p.numTokens);
		s2 = readTapK((word >> 8u) & 15u, c, C, p.numTokens);
		x = X[k * C + c];
		wp = WK[c];
		outOff = k * C + c;
	} else {
		s0 = readTapV(word & 15u, c, C, p.numTokens, p.inVOffF32);
		s1 = readTapV((word >> 4u) & 15u, c, C, p.numTokens, p.inVOffF32);
		s2 = readTapV((word >> 8u) & 15u, c, C, p.numTokens, p.inVOffF32);
		x = X[p.inVOffF32 + k * C + c];
		wp = WV[c];
		outOff = p.outVOffF32 + k * C + c;
	}
	let w0 = bitcast<f32>(wp.x << 16u);
	let w1 = bitcast<f32>(wp.x & 0xffff0000u);
	let w2 = bitcast<f32>(wp.y << 16u);
	let w3 = bitcast<f32>(wp.y & 0xffff0000u);
	let conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
	Out[outOff] = (conv + x) * INV_SCALE;
}`;

/**
 * 3c. Non-destructive W <= 8 Tree Global Dynamic Short-Conv (layers 5/11/17/23).
 *     Matches SPEC_SCONV_DYNAMIC_FWD_WGSL arithmetic using packed Meta[9] ancestor taps.
 *     Storage buffers: 6. Dispatch: (ceil(C / 64), width, 1).
 */
export const SPEC_TREE_SCONV_DYNAMIC_FWD_WGSL = /* wgsl */ `
const INV_SCALE: f32 = 0.3333333333333333; // 1 / 3
struct SconvParams { numTokens: u32, channels: u32, numHeads: u32, headDim: u32 }
@group(0) @binding(0) var<uniform> p: SconvParams;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> StaticW: array<u32>;
@group(0) @binding(3) var<storage, read> DynW: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> State: array<f32>;
@group(0) @binding(5) var<storage, read> Meta: array<u32, 9>;
@group(0) @binding(6) var<storage, read_write> Out: array<f32>;

fn readBf16(bufIdx: u32) -> f32 {
	let w = StaticW[bufIdx >> 1u];
	return select(bitcast<f32>(w << 16u), bitcast<f32>(w & 0xffff0000u), (bufIdx & 1u) != 0u);
}

fn readTap(id: u32, c: u32, C: u32, maxTok: u32) -> f32 {
	if (id >= 8u) { return State[min(id - 8u, 2u) * C + c]; }
	return X[min(id, maxTok - 1u) * C + c];
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let c = gid.x;
	let k = gid.y;
	if (c >= p.channels || p.numTokens == 0u || p.numTokens > 8u || Meta[8] != p.numTokens || k >= p.numTokens || p.headDim == 0u || p.numHeads == 0u) { return; }
	let C = p.channels;
	let h = c / p.headDim;
	if (h >= p.numHeads) { return; }
	let word = Meta[k];
	let s0 = readTap(word & 15u, c, C, p.numTokens);        // lag 3
	let s1 = readTap((word >> 4u) & 15u, c, C, p.numTokens); // lag 2
	let s2 = readTap((word >> 8u) & 15u, c, C, p.numTokens); // lag 1
	let x = X[k * C + c];                       // lag 0

	let dw = DynW[k * p.numHeads + h];
	let w0 = readBf16(c) + dw.x;
	let w1 = readBf16(C + c) + dw.y;
	let w2 = readBf16(2u * C + c) + dw.z;
	let w3 = readBf16(3u * C + c) + dw.w;
	let conv = w0 * x + w1 * s2 + w2 * s1 + w3 * s0;
	Out[k * C + c] = (conv + x) * INV_SCALE;
}`;

// Both selectors validate each descriptor against the already-validated parent.
const TREE_CANONICAL_CHILD_META_WGSL = `
fn canonicalChildMeta(word: u32, parent: u32, row: u32) -> u32 {
	let taps = ((word & 0xfffu) >> 4u) | (parent << 8u);
	let mask = ((word >> 12u) & 255u) | (1u << row);
	let depth = ((word >> 20u) & 7u) + 1u;
	return taps | (mask << 12u) | (depth << 20u);
}
`;

/**
 * 4a. GPU Winning-Branch Greedy Tree Selector from pre-reduced TargetNext[8] (crediting siskin art_7a9c680db5).
 *     Validates Meta[8] == width, Parents[0] == 0xffffffffu, Parents[r] < r, unique siblings, and vocab bounds
 *     BEFORE publishing TreeAcceptState[0] = width. Rejected inputs leave TreeAcceptState all zero.
 *     Storage buffers: 5. Dispatch: (1, 1, 1), @workgroup_size(1).
 */
export const SPEC_TREE_CHOOSE_WGSL = /* wgsl */ `
struct TreeChooseParams { width: u32, prevSeqPos: u32, vocab: u32, numChunks: u32 }
@group(0) @binding(0) var<uniform> p: TreeChooseParams;
@group(0) @binding(1) var<storage, read> Parents: array<u32, 8>;
@group(0) @binding(2) var<storage, read> Tokens: array<u32, 8>;
@group(0) @binding(3) var<storage, read> TargetNext: array<u32, 8>;
@group(0) @binding(4) var<storage, read> Meta: array<u32, 9>;
@group(0) @binding(5) var<storage, read_write> AcceptState: array<u32, 16>;

${TREE_CANONICAL_CHILD_META_WGSL}

@compute @workgroup_size(1)
fn main() {
	for (var i = 0u; i < 16u; i++) { AcceptState[i] = 0u; }
	if (p.width == 0u || p.width > 8u || Meta[8] != p.width || Parents[0] != 0xffffffffu || Meta[0] != ${DFLASH_TREE_ROOT_META}u) { return; }
	for (var row = 0u; row < p.width; row++) {
		if (Tokens[row] >= p.vocab || TargetNext[row] >= p.vocab) { return; }
		if (row == 0u) { continue; }
		let par = Parents[row];
		if (par >= row) { return; }
		if (Meta[row] != canonicalChildMeta(Meta[par], par, row)) { return; }
		for (var earlier = 1u; earlier < row; earlier++) {
			if (Parents[earlier] == Parents[row] && Tokens[earlier] == Tokens[row]) { return; }
		}
	}
	var row = 0u;
	var count = 0u;
	loop {
		let next = TargetNext[row];
		let turnEnd = p.numChunks >> 9u;
		AcceptState[6u + count] = next;
		count += 1u;
		var child = p.width;
		for (var i = row + 1u; i < p.width; i++) {
			if (Parents[i] == row && Tokens[i] == next) {
				child = i;
				break;
			}
		}
		if (child == p.width || (turnEnd != 0u && next == turnEnd)) {
			AcceptState[1] = row;
			AcceptState[2] = count;
			AcceptState[3] = next;
			AcceptState[4] = p.prevSeqPos + count;
			AcceptState[5] = count - 1u;
			AcceptState[14] = (Meta[row] >> 12u) & 255u;
			AcceptState[0] = p.width;
			return;
		}
		row = child;
	}
}`;

/**
 * 4b. Fused Pass-2 Argmax + Greedy Tree Selector (drop-in tree analogue of SPEC_GREEDY_ACCEPT_WGSL).
 *     Reduces SPEC_ARGMAX_PASS1_WGSL ChunkVal/ChunkIdx across 256 threads for rows 0..width-1,
 *     validates tree topology & unique siblings, and publishes TreeAcceptState[16] in ONE dispatch.
 *     Storage buffers: 6. Dispatch: (1, 1, 1), @workgroup_size(256). Workgroup SRAM: 2,080 B.
 */
export const SPEC_TREE_ARGMAX_CHOOSE_WGSL = /* wgsl */ `
struct TreeChooseParams { width: u32, prevSeqPos: u32, vocab: u32, numChunks: u32 }
@group(0) @binding(0) var<uniform> p: TreeChooseParams;
@group(0) @binding(1) var<storage, read> ChunkVal: array<f32>;
@group(0) @binding(2) var<storage, read> ChunkIdx: array<u32>;
@group(0) @binding(3) var<storage, read> Parents: array<u32, 8>;
@group(0) @binding(4) var<storage, read> Tokens: array<u32, 8>;
@group(0) @binding(5) var<storage, read> Meta: array<u32, 9>;
@group(0) @binding(6) var<storage, read_write> AcceptState: array<u32, 16>;

var<workgroup> shVal: array<f32, 256>;
var<workgroup> shIdx: array<u32, 256>;
var<workgroup> shTok: array<u32, 8>;

${TREE_CANONICAL_CHILD_META_WGSL}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
	let tid = lid.x;
	var negativeInfinityBits = 0xff800000u;
	let numChunks = p.numChunks & 511u;
	let chunksOk = numChunks > 0u && numChunks <= 256u;
	let widthOk = p.width > 0u && p.width <= 8u;
	let lenOk = chunksOk && widthOk && p.width <= min(arrayLength(&ChunkVal), arrayLength(&ChunkIdx)) / numChunks;
	let safeW = select(0u, p.width, lenOk);
	for (var k = 0u; k < safeW; k++) {
		if (tid < numChunks) {
			let at = k * numChunks + tid;
			shVal[tid] = ChunkVal[at];
			shIdx[tid] = ChunkIdx[at];
		} else {
			shVal[tid] = bitcast<f32>(negativeInfinityBits);
			shIdx[tid] = 0xffffffffu;
		}
		workgroupBarrier();
		for (var s = 128u; s > 0u; s >>= 1u) {
			if (tid < s) {
				let v1 = shVal[tid + s];
				let i1 = shIdx[tid + s];
				if (v1 > shVal[tid] || (v1 == shVal[tid] && i1 < shIdx[tid])) {
					shVal[tid] = v1;
					shIdx[tid] = i1;
				}
			}
			workgroupBarrier();
		}
		if (tid == 0u) { shTok[k] = shIdx[0]; }
		workgroupBarrier();
	}

	if (tid == 0u) {
		for (var i = 0u; i < 16u; i++) { AcceptState[i] = 0u; }
		if (!lenOk || Meta[8] != p.width || Parents[0] != 0xffffffffu || Meta[0] != ${DFLASH_TREE_ROOT_META}u) { return; }
		for (var row = 0u; row < p.width; row++) {
			if (Tokens[row] >= p.vocab || shTok[row] >= p.vocab) { return; }
			if (row == 0u) { continue; }
			let par = Parents[row];
			if (par >= row) { return; }
			if (Meta[row] != canonicalChildMeta(Meta[par], par, row)) { return; }
			for (var earlier = 1u; earlier < row; earlier++) {
				if (Parents[earlier] == Parents[row] && Tokens[earlier] == Tokens[row]) { return; }
			}
		}
		var row = 0u;
		var count = 0u;
		loop {
			let next = shTok[row];
			let turnEnd = p.numChunks >> 9u;
			AcceptState[6u + count] = next;
			count += 1u;
			var child = p.width;
			for (var i = row + 1u; i < p.width; i++) {
				if (Parents[i] == row && Tokens[i] == next) {
					child = i;
					break;
				}
			}
			if (child == p.width || (turnEnd != 0u && next == turnEnd)) {
				AcceptState[1] = row;
				AcceptState[2] = count;
				AcceptState[3] = next;
				AcceptState[4] = p.prevSeqPos + count;
				AcceptState[5] = count - 1u;
				AcceptState[14] = (Meta[row] >> 12u) & 255u;
				AcceptState[0] = p.width;
				return;
			}
			row = child;
		}
	}
}`;

/**
 * 5a. GPU-resident Batched Tree Short-Conv State Commit (crediting siskin art_7e394268fd).
 *     Reads TreeAcceptState[0] (completedWidth) and TreeAcceptState[1] (winnerRow) directly on GPU.
 *     Loads old State[0..2] into registers BEFORE writing so in-place State commit has zero RAW hazard.
 *     Strict no-op if AcceptState[0] != p.width || Meta[8] != p.width || winner >= p.width.
 *     Storage buffers: 4. Dispatch: (ceil(C / 64), numConvs, 1), @workgroup_size(64).
 */
export const SPEC_TREE_SCONV_COMMIT_WGSL = /* wgsl */ `
struct TreeSconvCommitParams { width: u32, channels: u32, numConvs: u32, stageRows: u32 }
@group(0) @binding(0) var<uniform> p: TreeSconvCommitParams;
@group(0) @binding(1) var<storage, read> AcceptState: array<u32, 16>;
@group(0) @binding(2) var<storage, read> Meta: array<u32, 9>;
@group(0) @binding(3) var<storage, read> X: array<f32>;
@group(0) @binding(4) var<storage, read_write> State: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let c = gid.x;
	let conv = gid.y;
	if (c >= p.channels || conv >= p.numConvs || p.channels == 0u || p.numConvs == 0u || p.width == 0u || p.width > 8u) { return; }
	if (AcceptState[0] != p.width || Meta[8] != p.width) { return; }
	let winner = AcceptState[1];
	if (winner >= p.width) { return; }
	let stageRows = select(p.width, p.stageRows, p.stageRows != 0u);
	if (stageRows < p.width || stageRows > 8u) { return; }
	if (stageRows > (arrayLength(&X) / p.channels) / p.numConvs || 3u > (arrayLength(&State) / p.channels) / p.numConvs) { return; }

	let C = p.channels;
	let stBase = conv * 3u * C;
	let xBase = conv * stageRows * C;
	let old0 = State[stBase + c];
	let old1 = State[stBase + C + c];
	let old2 = State[stBase + 2u * C + c];

	let taps = Meta[winner];
	let t1 = (taps >> 4u) & 15u;
	let t2 = (taps >> 8u) & 15u;

	var n0 = old0;
	if (t1 < 8u) {
		n0 = X[xBase + t1 * C + c];
	} else if (t1 == 9u) {
		n0 = old1;
	} else if (t1 == 10u) {
		n0 = old2;
	}

	var n1 = old0;
	if (t2 < 8u) {
		n1 = X[xBase + t2 * C + c];
	} else if (t2 == 9u) {
		n1 = old1;
	} else if (t2 == 10u) {
		n1 = old2;
	}

	let n2 = X[xBase + winner * C + c];
	State[stBase + c] = n0;
	State[stBase + C + c] = n1;
	State[stBase + 2u * C + c] = n2;
}`;

/**
 * 5a-quad. Pure-WebGPU-1.0 4-Way Batched Tree Short-Conv State Commit (0-ULP identical to 4x SPEC_TREE_SCONV_COMMIT_WGSL).
 *          Commits up to 4 independent short-conv state buffers (State0..State3) from one shared stage buffer X
 *          at per-slot f32 offsets xBase0..xBase3 in a single dispatch, cutting 192 per-visit commits to 48.
 *          Atomic strict no-op if AcceptState[0] != width, Meta[8] != width, winner >= width, any active slot's
 *          xBase/X/State is out of bounds, or a non-state tap exceeds width. Callers must ensure active State0..3
 *          buffers are pairwise distinct.
 *          Storage buffers: 7 (<= 8 WebGPU 1.0 minimum). Dispatch: (ceil(C / 64), count, 1), @workgroup_size(64).
 */
export const SPEC_TREE_SCONV_COMMIT_QUAD_WGSL = /* wgsl */ `
struct TreeSconvCommitQuadParams {
	width: u32,
	channels: u32,
	stageRows: u32,
	count: u32,
	xBase0: u32,
	xBase1: u32,
	xBase2: u32,
	xBase3: u32,
}
@group(0) @binding(0) var<uniform> p: TreeSconvCommitQuadParams;
@group(0) @binding(1) var<storage, read> AcceptState: array<u32, 16>;
@group(0) @binding(2) var<storage, read> Meta: array<u32, 9>;
@group(0) @binding(3) var<storage, read> X: array<f32>;
@group(0) @binding(4) var<storage, read_write> State0: array<f32>;
@group(0) @binding(5) var<storage, read_write> State1: array<f32>;
@group(0) @binding(6) var<storage, read_write> State2: array<f32>;
@group(0) @binding(7) var<storage, read_write> State3: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let c = gid.x;
	let slot = gid.y;
	if (c >= p.channels || slot >= p.count || p.channels == 0u || p.count == 0u || p.count > 4u || p.width == 0u || p.width > 8u) { return; }
	if (AcceptState[0] != p.width || Meta[8] != p.width) { return; }
	let winner = AcceptState[1];
	if (winner >= p.width) { return; }
	let stageRows = select(p.width, p.stageRows, p.stageRows != 0u);
	if (stageRows < p.width || stageRows > 8u) { return; }

	let C = p.channels;
	let xLen = arrayLength(&X);
	if (p.xBase0 > xLen || stageRows > (xLen - p.xBase0) / C || 3u > arrayLength(&State0) / C) { return; }
	if (p.count > 1u && (p.xBase1 > xLen || stageRows > (xLen - p.xBase1) / C || 3u > arrayLength(&State1) / C)) { return; }
	if (p.count > 2u && (p.xBase2 > xLen || stageRows > (xLen - p.xBase2) / C || 3u > arrayLength(&State2) / C)) { return; }
	if (p.count > 3u && (p.xBase3 > xLen || stageRows > (xLen - p.xBase3) / C || 3u > arrayLength(&State3) / C)) { return; }

	let taps = Meta[winner];
	let t1 = (taps >> 4u) & 15u;
	let t2 = (taps >> 8u) & 15u;
	if ((t1 < 8u && t1 >= p.width) || (t2 < 8u && t2 >= p.width)) { return; }

	var xBase = p.xBase0;
	var old0: f32 = 0.0;
	var old1: f32 = 0.0;
	var old2: f32 = 0.0;
	if (slot == 0u) {
		old0 = State0[c];
		old1 = State0[C + c];
		old2 = State0[2u * C + c];
	} else if (slot == 1u) {
		xBase = p.xBase1;
		old0 = State1[c];
		old1 = State1[C + c];
		old2 = State1[2u * C + c];
	} else if (slot == 2u) {
		xBase = p.xBase2;
		old0 = State2[c];
		old1 = State2[C + c];
		old2 = State2[2u * C + c];
	} else {
		xBase = p.xBase3;
		old0 = State3[c];
		old1 = State3[C + c];
		old2 = State3[2u * C + c];
	}

	var n0 = old0;
	if (t1 < 8u) {
		n0 = X[xBase + t1 * C + c];
	} else if (t1 == 9u) {
		n0 = old1;
	} else if (t1 == 10u) {
		n0 = old2;
	}

	var n1 = old0;
	if (t2 < 8u) {
		n1 = X[xBase + t2 * C + c];
	} else if (t2 == 9u) {
		n1 = old1;
	} else if (t2 == 10u) {
		n1 = old2;
	}

	let n2 = X[xBase + winner * C + c];
	if (slot == 0u) {
		State0[c] = n0;
		State0[C + c] = n1;
		State0[2u * C + c] = n2;
	} else if (slot == 1u) {
		State1[c] = n0;
		State1[C + c] = n1;
		State1[2u * C + c] = n2;
	} else if (slot == 2u) {
		State2[c] = n0;
		State2[C + c] = n1;
		State2[2u * C + c] = n2;
	} else {
		State3[c] = n0;
		State3[C + c] = n1;
		State3[2u * C + c] = n2;
	}
}`;

/**
 * 5b. GPU-resident Batched Ring-Safe f16 KV Cache Commit along Winning Tree Branch.
 *     Copies ONLY physical rows whose bit is set in winner's inclusive ancestorsMask, placing each
 *     row at logical offset `depth = (Meta[row] >> 20) & 7` from `prevSeqPos` (wrapped by `ring` when > 0).
 *     Strict no-op on rejected tree/winner or out-of-range bounds.
 *     Storage buffers: 6. Dispatch: (kvHeads, width, numVisits), @workgroup_size(64).
 */
export const SPEC_TREE_KV_COMMIT_F16_WGSL = /* wgsl */ `
struct TreeKvCommitParams {
	width: u32,
	kvHeads: u32,
	prevSeqPos: u32,
	ring: u32,
	numVisits: u32,
	visitSlots: u32,
	stageRows: u32,
	_p1: u32,
}
@group(0) @binding(0) var<uniform> p: TreeKvCommitParams;
@group(0) @binding(1) var<storage, read> AcceptState: array<u32, 16>;
@group(0) @binding(2) var<storage, read> Meta: array<u32, 9>;
@group(0) @binding(3) var<storage, read> KStage: array<f32>;
@group(0) @binding(4) var<storage, read> VStage: array<f32>;
@group(0) @binding(5) var<storage, read_write> KCache: array<u32>;
@group(0) @binding(6) var<storage, read_write> VCache: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let h = wg.x;
	let row = wg.y;
	let v = wg.z;
	let i = lid.x;
	if (p.width == 0u || p.width > 8u || p.kvHeads == 0u || p.numVisits == 0u || p.visitSlots == 0u) { return; }
	if (h >= p.kvHeads || row >= p.width || v >= p.numVisits) { return; }
	if (AcceptState[0] != p.width || Meta[8] != p.width) { return; }
	let winner = AcceptState[1];
	if (winner >= p.width || (p.ring > 0u && (p.ring < p.width || p.ring > p.visitSlots))) { return; }
	let cacheHeadSlots = min(arrayLength(&KCache) / 64u, arrayLength(&VCache) / 64u);
	let stageHeadSlots = min(arrayLength(&KStage) / 128u, arrayLength(&VStage) / 128u);
	let stageRows = select(p.width, p.stageRows, p.stageRows != 0u);
	if (stageRows < p.width || stageRows > 8u) { return; }
	if (p.visitSlots > (cacheHeadSlots / p.numVisits) / p.kvHeads || stageRows > (stageHeadSlots / p.numVisits) / p.kvHeads) { return; }
	let mask = (Meta[winner] >> 12u) & 255u;
	if ((mask & (1u << row)) == 0u) { return; }

	let depth = (Meta[row] >> 20u) & 7u;
	if (p.ring == 0u && (p.prevSeqPos >= p.visitSlots || depth >= p.visitSlots - p.prevSeqPos)) { return; }
	let slot = select(p.prevSeqPos + depth, ((p.prevSeqPos % p.ring) + depth) % p.ring, p.ring > 0u);
	if (slot >= p.visitSlots) { return; }

	let srcBase = ((v * stageRows + row) * p.kvHeads + h) * 128u + 2u * i;
	let dstBase = ((v * p.visitSlots + slot) * p.kvHeads + h) * 64u + i;
	KCache[dstBase] = pack2x16float(vec2<f32>(KStage[srcBase], KStage[srcBase + 1u]));
	VCache[dstBase] = pack2x16float(vec2<f32>(VStage[srcBase], VStage[srcBase + 1u]));
}`;

/**
 * 5c. GPU-resident Batched Wrapped PosBlock8 KV35 Cache Commit along Winning Tree Branch
 *     (crediting siskin art_ac693163d4 / art_b5a617f2ba, tarn #7845, alder #7861, lark #7830).
 *     Overflow-safe arrayLength validation precedes any write; rejected tree/winner or undersized
 *     staged/cache buffers cause a strict zero-write no-op.
 *     Storage buffers: 6. Dispatch: (ceil(kvHeads * 28 / 64), width, numVisits), @workgroup_size(64).
 */
export const SPEC_TREE_KV35_COMMIT_WGSL = /* wgsl */ `
struct TreeKv35CommitParams {
	width: u32,
	kvHeads: u32,
	prevSeqPos: u32,
	ring: u32,
	numVisits: u32,
	visitSlots: u32,
	stageRows: u32,
	_p1: u32,
}
@group(0) @binding(0) var<uniform> p: TreeKv35CommitParams;
@group(0) @binding(1) var<storage, read> AcceptState: array<u32, 16>;
@group(0) @binding(2) var<storage, read> Meta: array<u32, 9>;
@group(0) @binding(3) var<storage, read> StagedData: array<u32>;
@group(0) @binding(4) var<storage, read> StagedMeta: array<u32>;
@group(0) @binding(5) var<storage, read_write> CacheData: array<u32>;
@group(0) @binding(6) var<storage, read_write> CacheMeta: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let row = gid.y;
	let v = gid.z;
	if (p.width == 0u || p.width > 8u || row >= p.width || v >= p.numVisits) { return; }
	if (AcceptState[0] != p.width || Meta[8] != p.width) { return; }
	let winner = AcceptState[1];
	if (winner >= p.width || p.kvHeads == 0u || p.visitSlots < 8u || (p.visitSlots % 8u) != 0u) { return; }
	if (p.ring > 0u && (p.ring < 8u || (p.ring % 8u) != 0u || p.ring > p.visitSlots)) { return; }

	// Overflow-safe backing-buffer capacity check before writing either plane.
	let cacheHeadSlots = min(arrayLength(&CacheData) / 24u, arrayLength(&CacheMeta) / 4u);
	let stageHeadSlots = min(arrayLength(&StagedData) / 24u, arrayLength(&StagedMeta) / 4u);
	let perVisitCacheHeads = cacheHeadSlots / p.numVisits;
	let perVisitStageHeads = stageHeadSlots / p.numVisits;
	let stageRows = select(p.width, p.stageRows, p.stageRows != 0u);
	if (stageRows < p.width || stageRows > 8u) { return; }
	if (p.visitSlots > perVisitCacheHeads / p.kvHeads || stageRows > perVisitStageHeads / p.kvHeads) { return; }

	let mask = (Meta[winner] >> 12u) & 255u;
	if ((mask & (1u << row)) == 0u || gid.x >= p.kvHeads * 28u) { return; }
	let depth = (Meta[row] >> 20u) & 7u;
	if (p.ring == 0u && (p.prevSeqPos >= p.visitSlots || depth >= p.visitSlots - p.prevSeqPos)) { return; }
	let pos = select(p.prevSeqPos + depth, ((p.prevSeqPos % p.ring) + depth) % p.ring, p.ring > 0u);
	if (pos >= p.visitSlots) { return; }

	let head = gid.x / 28u;
	let word = gid.x % 28u;
	let srcHeadSlot = (v * stageRows + row) * p.kvHeads + head;
	let visitBase = v * p.visitSlots * p.kvHeads;
	let dstHeadSlot = visitBase + ((pos >> 3u) * p.kvHeads + head) * 8u + (pos & 7u);
	if (word < 24u) {
		CacheData[dstHeadSlot * 24u + word] = StagedData[srcHeadSlot * 24u + word];
	} else {
		CacheMeta[dstHeadSlot * 4u + (word - 24u)] = StagedMeta[srcHeadSlot * 4u + (word - 24u)];
	}
}`;

export interface DFlashTreePipelines {
	buildTree: GPUComputePipeline;
	buildMeta: GPUComputePipeline;
	sconvStaticFwd: GPUComputePipeline;
	sconvStaticFwdAdd: GPUComputePipeline;
	sconvStaticKvFwd: GPUComputePipeline;
	sconvStaticKvPairFwd: GPUComputePipeline;
	sconvDynamicFwd: GPUComputePipeline;
	chooseBranch: GPUComputePipeline;
	argmaxChooseBranch: GPUComputePipeline;
	sconvCommit: GPUComputePipeline;
	sconvCommitQuad: GPUComputePipeline;
	kvCommitF16: GPUComputePipeline;
	kv35Commit: GPUComputePipeline;
	/** Lazily compiled opt-in adaptive tree builder (`DF2_TREE_BUILD_ADAPTIVE_SG32_WGSL` or `DF2_TREE_BUILD_ADAPTIVE_WGSL`). */
	buildTreeAdaptive(): GPUComputePipeline;
}

export function createDFlashTreePipelines(device: GPUDevice): DFlashTreePipelines {
	const mk = (label: string, code: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
		});
	const useSg32Build = df2TreeBuildSg32Supported(device);
	let adaptivePipe: GPUComputePipeline | null = null;
	return {
		buildTree: mk(useSg32Build ? "df2_tree_build_sg32" : "df2_tree_build", useSg32Build ? DF2_TREE_BUILD_SG32_WGSL : DF2_TREE_BUILD_WGSL),
		buildTreeAdaptive: () =>
			(adaptivePipe ??= mk(
				useSg32Build ? "df2_tree_build_adaptive_sg32" : "df2_tree_build_adaptive",
				useSg32Build ? DF2_TREE_BUILD_ADAPTIVE_SG32_WGSL : DF2_TREE_BUILD_ADAPTIVE_WGSL,
			)),
		buildMeta: mk("df2_tree_meta", DF2_TREE_META_WGSL),
		sconvStaticFwd: mk("spec_tree_sconv_static_fwd", SPEC_TREE_SCONV_STATIC_FWD_WGSL),
		sconvStaticFwdAdd: mk("spec_tree_sconv_static_fwd_add", SPEC_TREE_SCONV_STATIC_FWD_ADD_WGSL),
		sconvStaticKvFwd: mk("spec_tree_sconv_static_kv_fwd", SPEC_TREE_SCONV_STATIC_KV_FWD_WGSL),
		sconvStaticKvPairFwd: mk("spec_tree_sconv_static_kv_pair_fwd", SPEC_TREE_SCONV_STATIC_KV_PAIR_FWD_WGSL),
		sconvDynamicFwd: mk("spec_tree_sconv_dynamic_fwd", SPEC_TREE_SCONV_DYNAMIC_FWD_WGSL),
		chooseBranch: mk("spec_tree_choose", SPEC_TREE_CHOOSE_WGSL),
		argmaxChooseBranch: mk("spec_tree_argmax_choose", SPEC_TREE_ARGMAX_CHOOSE_WGSL),
		sconvCommit: mk("spec_tree_sconv_commit", SPEC_TREE_SCONV_COMMIT_WGSL),
		sconvCommitQuad: mk("spec_tree_sconv_commit_quad", SPEC_TREE_SCONV_COMMIT_QUAD_WGSL),
		kvCommitF16: mk("spec_tree_kv_commit_f16", SPEC_TREE_KV_COMMIT_F16_WGSL),
		kv35Commit: mk("spec_tree_kv35_commit", SPEC_TREE_KV35_COMMIT_WGSL),
	};
}

// --- CPU Reference Implementations (matching WGSL semantics for verification & host tooling) ---

/** Pack Meta[0..8] for a parent array (`-1` or `0xffffffff` for root). Returns all-zero Uint32Array(9) on invalid tree. */
export function packDFlashTreeMetaCpu(parents: ArrayLike<number>, width = parents.length): Uint32Array {
	const out = new Uint32Array(DFLASH_TREE_META_U32S);
	if (!Number.isInteger(width) || width < 1 || width > DFLASH_TREE_MAX_WIDTH || parents.length < width) return out;
	const p0 = parents[0]!;
	if (p0 !== -1 && p0 !== DFLASH_TREE_ROOT_PARENT) return out;
	for (let row = 1; row < width; row++) {
		const par = parents[row]!;
		if (!Number.isInteger(par) || par < 0 || par >= row) return out;
	}
	out[0] = DFLASH_TREE_ROOT_META;
	for (let row = 1; row < width; row++) {
		const parent = parents[row]!;
		const word = out[parent]!;
		const taps = ((word & 0xfff) >>> 4) | (parent << 8);
		const mask = ((word >>> 12) & 0xff) | (1 << row);
		const depth = ((word >>> 20) & 7) + 1;
		out[row] = (taps | (mask << 12) | (depth << 20)) >>> 0;
	}
	out[8] = width;
	return out;
}

export function treeMetaAncestorsMask(word: number): number {
	return (word >>> 12) & 0xff;
}

export function treeMetaDepth(word: number): number {
	return (word >>> 20) & 7;
}

export function treeMetaTaps(word: number): [number, number, number] {
	return [word & 0xf, (word >>> 4) & 0xf, (word >>> 8) & 0xf];
}

export interface DFlashTreeBuildResult {
	width: number;
	tokens: Uint32Array;
	parents: Uint32Array;
	meta: Uint32Array;
}

function buildDFlashTreeCoreCpu(
	scores: ArrayLike<number>,
	candIds: ArrayLike<number>,
	opts: DFlashTreeBuildOptions & { copyIds?: ArrayLike<number> },
): DFlashTreeBuildResult & { nodeLogP: Float32Array } {
	const tokens = new Uint32Array(DFLASH_TREE_MAX_WIDTH);
	const parents = new Uint32Array(DFLASH_TREE_MAX_WIDTH).fill(DFLASH_TREE_ROOT_PARENT);
	const meta = new Uint32Array(DFLASH_TREE_META_U32S);

	const vocab = opts.vocab ?? SPEC_VOCAB_VALID;
	const copyLen = opts.copyLen ?? 0;
	const slope = Math.fround(opts.slope ?? 1.0);
	const copyRate = Math.fround(opts.copyRate ?? 0.9);
	const intercepts = opts.intercepts ?? [0, 0, 0, 0, 0, 0, 0];
	const useCal = Boolean(opts.calibrate);
	const useCopy = Boolean(opts.enablePromptCopy) && copyLen > 0;
	if (
		!Number.isInteger(opts.width) || opts.width < 1 || opts.width > DFLASH_TREE_MAX_WIDTH ||
		!Number.isInteger(opts.numDraft) || opts.numDraft < 0 || opts.numDraft > DFLASH_TREE_MAX_DRAFT_DEPTH ||
		!Number.isInteger(copyLen) || copyLen < 0 || copyLen > DFLASH_TREE_MAX_DRAFT_DEPTH ||
		!Number.isInteger(vocab) || vocab < 1 || vocab > MAX_U32 || !Number.isInteger(opts.anchor) || opts.anchor < 0 || opts.anchor >= vocab
	) {
		return { width: 0, tokens, parents, meta, nodeLogP: new Float32Array(DFLASH_TREE_MAX_WIDTH) };
	}
	if (scores.length < opts.numDraft * 256 || candIds.length < opts.numDraft * 16 ||
		(useCopy && (opts.copyIds?.length ?? 0) < copyLen)) {
		return { width: 0, tokens, parents, meta, nodeLogP: new Float32Array(DFLASH_TREE_MAX_WIDTH) };
	}
	const copyLogProb = Math.fround(Math.log(copyRate));
	if (!Number.isFinite(slope) || !Number.isFinite(copyLogProb) || copyRate <= 0 || copyRate >= 1 ||
		intercepts.length < DFLASH_TREE_MAX_DRAFT_DEPTH) {
		return { width: 0, tokens, parents, meta, nodeLogP: new Float32Array(DFLASH_TREE_MAX_WIDTH) };
	}
	for (let i = 0; i < DFLASH_TREE_MAX_DRAFT_DEPTH; i++) {
		if (!Number.isFinite(Math.fround(intercepts[i]!))) return { width: 0, tokens, parents, meta, nodeLogP: new Float32Array(DFLASH_TREE_MAX_WIDTH) };
	}

	const calLogP = (q: number, level: number): number => {
		if (!useCal) return Math.fround(Math.log(Math.max(q, 1e-7)));
		const qc = Math.min(1 - 1e-6, Math.max(1e-6, q));
		const lq = Math.log(qc / (1 - qc));
		const z = Math.min(20, Math.max(-20, slope * lq + Math.fround(intercepts[level]!)));
		return Math.fround(z >= 0 ? -Math.log1p(Math.exp(-z)) : z - Math.log1p(Math.exp(z)));
	};
	const noisyOr = (logA: number, rateB: number): number => {
		const pA = Math.min(1, Math.max(0, Math.exp(logA)));
		const pB = Math.min(1, Math.max(0, rateB));
		return Math.fround(Math.log(Math.max(1 - (1 - pA) * (1 - pB), 1e-7)));
	};

	const nodeLogP = new Float32Array(DFLASH_TREE_MAX_WIDTH);
	const nodeDepth = new Uint32Array(DFLASH_TREE_MAX_WIDTH);
	const nodeSlot = new Uint32Array(DFLASH_TREE_MAX_WIDTH);
	const nodeCopyOk = new Uint32Array(DFLASH_TREE_MAX_WIDTH);
	tokens[0] = opts.anchor;
	parents[0] = DFLASH_TREE_ROOT_PARENT;
	nodeLogP[0] = 0;
	nodeDepth[0] = 0;
	nodeSlot[0] = 0;
	nodeCopyOk[0] = useCopy ? 1 : 0;
	let outW = 1;

	type Cand = { active: boolean; parent: number; tok: number; depth: number; slot: number; copyOk: number; logP: number };
	const frontier: Cand[] = [];
	let expandIdx = 0;

	while (outW < opts.width) {
		if (expandIdx < outW) {
			const u = expandIdx++;
			const depth = nodeDepth[u]!;
			const nextDepth = depth + 1;
			const copyValid = nodeCopyOk[u]! !== 0 && depth < copyLen && opts.copyIds !== undefined;
			const copyRaw = copyValid ? opts.copyIds![depth]! : -1;
			const copyTokOk = copyValid && Number.isInteger(copyRaw) && copyRaw >= 0 && copyRaw < vocab;
			const copyTok = copyTokOk ? copyRaw : 0xffffffff;
			let copyMerged = false;

			if (depth < opts.numDraft && nodeSlot[u]! !== 0xffffffff) {
				const rowBase = (depth * 16 + nodeSlot[u]!) * 16;
				const uTok: number[] = [];
				const uScore: number[] = [];
				const uSlot: number[] = [];
				for (let c = 0; c < 16; c++) {
					const tid = candIds[depth * 16 + c]!;
					const sc = scores[rowBase + c]!;
					if (!Number.isInteger(tid) || tid < 0 || tid >= vocab || !Number.isFinite(sc)) continue;
					const existing = uTok.indexOf(tid);
					if (existing >= 0) {
						if (sc > uScore[existing]!) {
							uScore[existing] = sc;
							uSlot[existing] = c;
						}
					} else {
						uTok.push(tid);
						uScore.push(sc);
						uSlot.push(c);
					}
				}
				if (uTok.length > 0) {
					let maxScore = -Infinity;
					for (const sc of uScore) if (sc > maxScore) maxScore = sc;
					let sumExp = 0;
					for (const sc of uScore) sumExp += Math.exp(sc - maxScore);
					if (sumExp > 0 && Number.isFinite(sumExp)) {
						const used = new Uint8Array(uTok.length);
						const need = Math.min(uTok.length, opts.width - outW);
						for (let k = 0; k < need; k++) {
							let bestJ = -1;
							let bestVal = -Infinity;
							let bestTok = 0xffffffff;
							for (let j = 0; j < uTok.length; j++) {
								if (used[j]) continue;
								const q = Math.exp(uScore[j]! - maxScore) / sumExp;
								let lp = calLogP(q, depth);
								if (copyTokOk && uTok[j] === copyTok) lp = noisyOr(lp, copyRate);
								if (bestJ < 0 || lp > bestVal || (lp === bestVal && uTok[j]! < bestTok)) {
									bestJ = j;
									bestVal = lp;
									bestTok = uTok[j]!;
								}
							}
							if (bestJ < 0 || frontier.length >= 64) break;
							used[bestJ] = 1;
							const isMatch = copyTokOk && uTok[bestJ] === copyTok;
							if (isMatch) copyMerged = true;
							frontier.push({
								active: true,
								parent: u,
								tok: uTok[bestJ]!,
								depth: nextDepth,
								slot: uSlot[bestJ]!,
								copyOk: isMatch ? 1 : 0,
								logP: Math.fround(nodeLogP[u]! + bestVal),
							});
						}
						if (copyTokOk && !copyMerged && frontier.length < 64) {
							for (let j = 0; j < uTok.length; j++) {
								if (uTok[j] === copyTok && !used[j]) {
									const q = Math.exp(uScore[j]! - maxScore) / sumExp;
									const lp = noisyOr(calLogP(q, depth), copyRate);
									frontier.push({
										active: true,
										parent: u,
										tok: copyTok,
										depth: nextDepth,
										slot: uSlot[j]!,
										copyOk: 1,
										logP: Math.fround(nodeLogP[u]! + lp),
									});
									copyMerged = true;
									break;
								}
							}
						}
					}
				}
			}

			if (copyTokOk && !copyMerged && frontier.length < 64) {
				frontier.push({
					active: true,
					parent: u,
					tok: copyTok,
					depth: nextDepth,
					slot: 0xffffffff,
					copyOk: 1,
					logP: Math.fround(nodeLogP[u]! + copyLogProb),
				});
			}
		}

		let pick = -1;
		for (let i = 0; i < frontier.length; i++) {
			const c = frontier[i]!;
			if (!c.active) continue;
			if (
				pick < 0 ||
				c.logP > frontier[pick]!.logP ||
				(c.logP === frontier[pick]!.logP &&
					(c.parent < frontier[pick]!.parent || (c.parent === frontier[pick]!.parent && c.tok < frontier[pick]!.tok)))
			) {
				pick = i;
			}
		}
		if (pick < 0) break;
		const chosen = frontier[pick]!;
		chosen.active = false;

		let dupSib = false;
		for (let r = 1; r < outW; r++) {
			if (parents[r] === chosen.parent && tokens[r] === chosen.tok) {
				dupSib = true;
				break;
			}
		}
		if (dupSib) continue;

		tokens[outW] = chosen.tok;
		parents[outW] = chosen.parent;
		nodeLogP[outW] = chosen.logP;
		nodeDepth[outW] = chosen.depth;
		nodeSlot[outW] = chosen.slot;
		nodeCopyOk[outW] = chosen.copyOk;
		outW++;
	}

	const packed = packDFlashTreeMetaCpu(parents, outW);
	meta.set(packed);
	return { width: outW, tokens, parents, meta, nodeLogP };
}

/** CPU reference matching DF2_TREE_BUILD_WGSL (best-first max-heap + optional logistic calibration + noisy-OR prompt-copy merge). */
export function buildDFlashTreeCpu(
	scores: ArrayLike<number>,
	candIds: ArrayLike<number>,
	opts: DFlashTreeBuildOptions & { copyIds?: ArrayLike<number> },
): DFlashTreeBuildResult {
	const { width, tokens, parents, meta } = buildDFlashTreeCoreCpu(scores, candIds, opts);
	return { width, tokens, parents, meta };
}

/**
 * Pure CPU reference for the adaptive prefix truncation rule in `DF2_TREE_BUILD_ADAPTIVE_WGSL`:
 * chooses `w* = argmax_{w in [minAdaptiveWidth..outW]} E[acc(w)] / costMs[w - 1]` in f32 arithmetic.
 * Returns `0` (fail closed) on invalid inputs or non-finite rate/accumulator.
 */
export function selectAdaptiveTreeWidthCpu(
	nodeLogP: ArrayLike<number>,
	outW: number,
	costMs: ArrayLike<number>,
	minAdaptiveWidth: number,
	probBeta = 1.0,
	probAlpha = 1.0,
): number {
	if (!Number.isInteger(outW) || outW < 1 || outW > DFLASH_TREE_MAX_WIDTH) return 0;
	if (!Number.isInteger(minAdaptiveWidth) || minAdaptiveWidth < 0 || minAdaptiveWidth > DFLASH_TREE_MAX_WIDTH) return 0;
	if (!adaptiveValueOk(probBeta, false) || !adaptiveValueOk(probAlpha, true)) return 0;
	if (adaptiveCostError(costMs, outW, minAdaptiveWidth)) return 0;
	const beta = Math.fround(probBeta);
	const alpha = Math.fround(probAlpha);
	if (minAdaptiveWidth === 0 || outW < minAdaptiveWidth) return outW;
	if (nodeLogP.length < outW) return 0;
	let expAcc = 1.0;
	let bestW = minAdaptiveWidth;
	let bestRate = -1.0;
	for (let w = 1; w <= outW; w++) {
		if (w > 1) {
			const lp = Math.fround(nodeLogP[w - 1]!);
			if (!Number.isFinite(lp)) return 0;
			const scaledLogP = Math.min(0.0, Math.max(-88.0, Math.fround(lp * beta)));
			expAcc = Math.fround(expAcc + Math.fround(alpha * Math.fround(Math.exp(scaledLogP))));
			if (!Number.isFinite(expAcc)) return 0;
		}
		if (w >= minAdaptiveWidth) {
			const c = Math.fround(costMs[w - 1]!);
			const rate = Math.fround(expAcc / c);
			if (!Number.isFinite(rate)) return 0;
			if (rate > bestRate) {
				bestRate = rate;
				bestW = w;
			}
		}
	}
	return bestW;
}

/** CPU reference matching `DF2_TREE_BUILD_ADAPTIVE_WGSL` (including fail-closed validation and tail clearing). */
export function buildDFlashTreeAdaptiveCpu(
	scores: ArrayLike<number>,
	candIds: ArrayLike<number>,
	opts: DFlashTreeAdaptiveBuildOptions & { copyIds?: ArrayLike<number> },
): DFlashTreeBuildResult {
	const empty = (): DFlashTreeBuildResult => ({
		width: 0,
		tokens: new Uint32Array(DFLASH_TREE_MAX_WIDTH),
		parents: new Uint32Array(DFLASH_TREE_MAX_WIDTH).fill(DFLASH_TREE_ROOT_PARENT),
		meta: new Uint32Array(DFLASH_TREE_META_U32S),
	});
	const minAdaptiveWidth = opts.minAdaptiveWidth ?? 0;
	const probBeta = opts.probBeta ?? 1.0;
	const probAlpha = opts.probAlpha ?? 1.0;
	if (
		!Number.isInteger(opts.width) || opts.width < 1 || opts.width > DFLASH_TREE_MAX_WIDTH ||
		!Number.isInteger(minAdaptiveWidth) || minAdaptiveWidth < 0 || minAdaptiveWidth > opts.width ||
		!adaptiveValueOk(probBeta, false) || !adaptiveValueOk(probAlpha, true)
	) {
		return empty();
	}
	if (adaptiveCostError(opts.costMs, opts.width, minAdaptiveWidth)) return empty();
	const core = buildDFlashTreeCoreCpu(scores, candIds, opts);
	if (core.width === 0) return empty();
	if (minAdaptiveWidth === 0 || core.width < minAdaptiveWidth) {
		return { width: core.width, tokens: core.tokens, parents: core.parents, meta: core.meta };
	}
	const bestW = selectAdaptiveTreeWidthCpu(core.nodeLogP, core.width, opts.costMs!, minAdaptiveWidth, probBeta, probAlpha);
	if (bestW === 0) return empty();
	if (bestW < core.width) {
		core.tokens.fill(0, bestW);
		core.parents.fill(DFLASH_TREE_ROOT_PARENT, bestW);
		core.meta.set(packDFlashTreeMetaCpu(core.parents, bestW));
	}
	return { width: bestW, tokens: core.tokens, parents: core.parents, meta: core.meta };
}

export interface DFlashTreeChooseResult {
	completedWidth: number;
	winnerRow: number;
	committedCount: number;
	nextAnchor: number;
	newSeqPos: number;
	acceptedDrafts: number;
	emitted: number[];
	winnerAncestorsMask: number;
}

/** CPU reference matching SPEC_TREE_CHOOSE_WGSL. Returns null on any invalid tree/sibling/vocab input. */
export function chooseDFlashTreeBranchCpu(
	parents: ArrayLike<number>,
	tokens: ArrayLike<number>,
	targetNext: ArrayLike<number>,
	meta: ArrayLike<number>,
	width: number,
	prevSeqPos: number,
	vocab = SPEC_VOCAB_VALID,
	turnEndTokenId = 0,
): DFlashTreeChooseResult | null {
	if (
		!Number.isInteger(width) || width < 1 || width > DFLASH_TREE_MAX_WIDTH ||
		!Number.isInteger(prevSeqPos) || prevSeqPos < 0 || prevSeqPos > MAX_U32 - DFLASH_TREE_MAX_WIDTH ||
		!Number.isInteger(vocab) || vocab < 1 || vocab > MAX_U32 ||
		!Number.isInteger(turnEndTokenId) || turnEndTokenId < 0 || turnEndTokenId >= vocab || turnEndTokenId > 0x7fffff ||
		meta.length < DFLASH_TREE_META_U32S || meta[8] !== width ||
		(parents[0] !== -1 && parents[0] !== DFLASH_TREE_ROOT_PARENT)
	) {
		return null;
	}
	const canonical = packDFlashTreeMetaCpu(parents, width);
	if (canonical[8] !== width) return null;
	for (let row = 0; row < width; row++) {
		if (meta[row] !== canonical[row]) return null;
	}
	for (let row = 0; row < width; row++) {
		const tok = tokens[row]!;
		const nxt = targetNext[row]!;
		if (!Number.isInteger(tok) || tok < 0 || tok >= vocab || !Number.isInteger(nxt) || nxt < 0 || nxt >= vocab) return null;
		if (row === 0) continue;
		const par = parents[row]!;
		if (!Number.isInteger(par) || par < 0 || par >= row) return null;
		for (let earlier = 1; earlier < row; earlier++) {
			if (parents[earlier] === par && tokens[earlier] === tok) return null;
		}
	}
	let row = 0;
	const emitted: number[] = [];
	for (;;) {
		const next = targetNext[row]!;
		emitted.push(next);
		let child = -1;
		for (let i = row + 1; i < width; i++) {
			if (parents[i] === row && tokens[i] === next) {
				child = i;
				break;
			}
		}
		if (child < 0 || (turnEndTokenId !== 0 && next === turnEndTokenId)) {
			return {
				completedWidth: width,
				winnerRow: row,
				committedCount: emitted.length,
				nextAnchor: next,
				newSeqPos: prevSeqPos + emitted.length,
				acceptedDrafts: emitted.length - 1,
				emitted,
				winnerAncestorsMask: treeMetaAncestorsMask(meta[row]!),
			};
		}
		row = child;
	}
}
