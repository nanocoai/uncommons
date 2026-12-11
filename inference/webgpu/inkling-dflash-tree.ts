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
): ArrayBuffer {
	assertIntRange(width, 1, DFLASH_TREE_MAX_WIDTH, "width");
	assertIntRange(prevSeqPos, 0, MAX_U32 - DFLASH_TREE_MAX_WIDTH, "prevSeqPos");
	assertIntRange(vocab, 1, MAX_U32, "vocab");
	assertIntRange(numChunks, 1, SPEC_ARGMAX_CHUNKS, "numChunks");
	const ab = new ArrayBuffer(16);
	new Uint32Array(ab).set([width, prevSeqPos, vocab, numChunks]);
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
 *    Single workgroup (@workgroup_size(1)), 6 storage buffers (3 read, 3 read_write), 0 workgroup SRAM.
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

	var tokens: array<u32, 8>;
	var parents: array<u32, 8>;
	var nodeLogP: array<f32, 8>;
	var nodeDepth: array<u32, 8>;
	var nodeSlot: array<u32, 8>;      // 0..15 DFlash candidate slot, or 0xffffffffu for copy-only node
	var nodeCopyOk: array<u32, 8>;    // 1u if node lies on the active prompt-copy prefix

	tokens[0] = p.anchor;
	parents[0] = 0xffffffffu;
	nodeLogP[0] = 0.0;
	nodeDepth[0] = 0u;
	nodeSlot[0] = 0u;
	nodeCopyOk[0] = select(0u, 1u, useCopy);
	var outW = 1u;

	// Frontier pool: each expanded node pushes at most (width - 1) <= 7 unique children -> max 49 entries.
	var fActive: array<u32, 64>;
	var fParent: array<u32, 64>;
	var fTok: array<u32, 64>;
	var fDepth: array<u32, 64>;
	var fSlot: array<u32, 64>;
	var fCopyOk: array<u32, 64>;
	var fLogP: array<f32, 64>;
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
				var uTok: array<u32, 16>;
				var uScore: array<f32, 16>;
				var uSlot: array<u32, 16>;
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
					sumExp += exp(uScore[j] - maxScore);
				}
				if (uCount > 0u && sumExp > 0.0 && isFiniteF32(sumExp)) {
					// Push top min(uCount, remaining slots) candidates into frontier.
					var used: array<u32, 16>;
					for (var j = 0u; j < 16u; j++) { used[j] = 0u; }
					let need = min(uCount, p.width - outW);
					for (var k = 0u; k < need; k++) {
						var bestJ = 16u;
						var bestVal = -3.4028234663852886e38;
						var bestTok = 0xffffffffu;
						for (var j = 0u; j < uCount; j++) {
							if (used[j] != 0u) { continue; }
							let q = exp(uScore[j] - maxScore) / sumExp;
							var lp = calibratedLogProb(q, depth);
							if (copyTokOk && uTok[j] == copyTok) {
								lp = noisyOrLogProb(lp, copyRate);
							}
							if (bestJ == 16u || lp > bestVal || (lp == bestVal && uTok[j] < bestTok)) {
								bestJ = j;
								bestVal = lp;
								bestTok = uTok[j];
							}
						}
						if (bestJ == 16u || fCount >= 64u) { break; }
						used[bestJ] = 1u;
						let isMatch = copyTokOk && uTok[bestJ] == copyTok;
						if (isMatch) { copyMerged = true; }
						fActive[fCount] = 1u;
						fParent[fCount] = u;
						fTok[fCount] = uTok[bestJ];
						fDepth[fCount] = nextDepth;
						fSlot[fCount] = uSlot[bestJ];
						fCopyOk[fCount] = select(0u, 1u, isMatch);
						fLogP[fCount] = nodeLogP[u] + bestVal;
						fCount += 1u;
					}
					// If copyTok was in uTok[0..uCount-1] but outside the top-need cut, ensure it is still considered.
					if (copyTokOk && !copyMerged && fCount < 64u) {
						for (var j = 0u; j < uCount; j++) {
							if (uTok[j] == copyTok && used[j] == 0u) {
								let q = exp(uScore[j] - maxScore) / sumExp;
								let lp = noisyOrLogProb(calibratedLogProb(q, depth), copyRate);
								fActive[fCount] = 1u;
								fParent[fCount] = u;
								fTok[fCount] = copyTok;
								fDepth[fCount] = nextDepth;
								fSlot[fCount] = uSlot[j];
								fCopyOk[fCount] = 1u;
								fLogP[fCount] = nodeLogP[u] + lp;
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
		for (var i = 0u; i < fCount; i++) {
			if (fActive[i] == 0u) { continue; }
			let lp = fLogP[i];
			var better = false;
			if (pick == 64u || lp > pickLogP) {
				better = true;
			} else if (lp == pickLogP) {
				if (fParent[i] < fParent[pick] || (fParent[i] == fParent[pick] && fTok[i] < fTok[pick])) {
					better = true;
				}
			}
			if (better) {
				pick = i;
				pickLogP = lp;
			}
		}
		if (pick == 64u) { break; }
		fActive[pick] = 0u;

		// Belt-and-suspenders unique-sibling guard.
		let par = fParent[pick];
		let tok = fTok[pick];
		var dupSib = false;
		for (var r = 1u; r < outW; r++) {
			if (parents[r] == par && tokens[r] == tok) { dupSib = true; break; }
		}
		if (dupSib) { continue; }

		tokens[outW] = tok;
		parents[outW] = par;
		nodeLogP[outW] = fLogP[pick];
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
		AcceptState[6u + count] = next;
		count += 1u;
		var child = p.width;
		for (var i = row + 1u; i < p.width; i++) {
			if (Parents[i] == row && Tokens[i] == next) {
				child = i;
				break;
			}
		}
		if (child == p.width) {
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
	let chunksOk = p.numChunks > 0u && p.numChunks <= 256u;
	let widthOk = p.width > 0u && p.width <= 8u;
	let lenOk = chunksOk && widthOk && p.width <= min(arrayLength(&ChunkVal), arrayLength(&ChunkIdx)) / p.numChunks;
	let safeW = select(0u, p.width, lenOk);
	for (var k = 0u; k < safeW; k++) {
		if (tid < p.numChunks) {
			let at = k * p.numChunks + tid;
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
			AcceptState[6u + count] = next;
			count += 1u;
			var child = p.width;
			for (var i = row + 1u; i < p.width; i++) {
				if (Parents[i] == row && Tokens[i] == next) {
					child = i;
					break;
				}
			}
			if (child == p.width) {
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
	sconvDynamicFwd: GPUComputePipeline;
	chooseBranch: GPUComputePipeline;
	argmaxChooseBranch: GPUComputePipeline;
	sconvCommit: GPUComputePipeline;
	kvCommitF16: GPUComputePipeline;
	kv35Commit: GPUComputePipeline;
}

export function createDFlashTreePipelines(device: GPUDevice): DFlashTreePipelines {
	const mk = (label: string, code: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
		});
	return {
		buildTree: mk("df2_tree_build", DF2_TREE_BUILD_WGSL),
		buildMeta: mk("df2_tree_meta", DF2_TREE_META_WGSL),
		sconvStaticFwd: mk("spec_tree_sconv_static_fwd", SPEC_TREE_SCONV_STATIC_FWD_WGSL),
		sconvStaticFwdAdd: mk("spec_tree_sconv_static_fwd_add", SPEC_TREE_SCONV_STATIC_FWD_ADD_WGSL),
		sconvStaticKvFwd: mk("spec_tree_sconv_static_kv_fwd", SPEC_TREE_SCONV_STATIC_KV_FWD_WGSL),
		sconvDynamicFwd: mk("spec_tree_sconv_dynamic_fwd", SPEC_TREE_SCONV_DYNAMIC_FWD_WGSL),
		chooseBranch: mk("spec_tree_choose", SPEC_TREE_CHOOSE_WGSL),
		argmaxChooseBranch: mk("spec_tree_argmax_choose", SPEC_TREE_ARGMAX_CHOOSE_WGSL),
		sconvCommit: mk("spec_tree_sconv_commit", SPEC_TREE_SCONV_COMMIT_WGSL),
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

/** CPU reference matching DF2_TREE_BUILD_WGSL (best-first max-heap + optional logistic calibration + noisy-OR prompt-copy merge). */
export function buildDFlashTreeCpu(
	scores: ArrayLike<number>,
	candIds: ArrayLike<number>,
	opts: DFlashTreeBuildOptions & { copyIds?: ArrayLike<number> },
): DFlashTreeBuildResult {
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
		return { width: 0, tokens, parents, meta };
	}
	if (scores.length < opts.numDraft * 256 || candIds.length < opts.numDraft * 16 ||
		(useCopy && (opts.copyIds?.length ?? 0) < copyLen)) {
		return { width: 0, tokens, parents, meta };
	}
	const copyLogProb = Math.fround(Math.log(copyRate));
	if (!Number.isFinite(slope) || !Number.isFinite(copyLogProb) || copyRate <= 0 || copyRate >= 1 ||
		intercepts.length < DFLASH_TREE_MAX_DRAFT_DEPTH) {
		return { width: 0, tokens, parents, meta };
	}
	for (let i = 0; i < DFLASH_TREE_MAX_DRAFT_DEPTH; i++) {
		if (!Number.isFinite(Math.fround(intercepts[i]!))) return { width: 0, tokens, parents, meta };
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
	return { width: outW, tokens, parents, meta };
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
): DFlashTreeChooseResult | null {
	if (
		!Number.isInteger(width) || width < 1 || width > DFLASH_TREE_MAX_WIDTH ||
		!Number.isInteger(prevSeqPos) || prevSeqPos < 0 || prevSeqPos > MAX_U32 - DFLASH_TREE_MAX_WIDTH ||
		!Number.isInteger(vocab) || vocab < 1 || vocab > MAX_U32 ||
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
		if (child < 0) {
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
