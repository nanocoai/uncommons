// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// GPU-resident K = 1..8 Inkling 2 Mini speculative verification acceptance, non-destructive
// short-convolution forward + accepted-prefix history commit (all 48 visits = 192 conv states),
// and ring-safe staged KV cache commit/rollback (preventing 1024-ring overwrite on rejection).
//
// Builds strictly on landed `inference/webgpu/bf16-dense.ts` and `inference/webgpu/dspark-verify.ts`
// contracts (`State[3, C]` = [t-3, t-2, t-1], f16/Q8 KV layouts, 200,058 valid vocab / 201,024 stride).
// Every WGSL shader uses <= 7 storage buffers per stage (within WebGPU's default limit of 8).

import {
	HEAD_DIM,
	MAX_VERIFY_TOKENS,
	Q8_GROUP,
	floatToF16Bits,
	packCombinedKvQ8Cpu,
	packF16Slot,
	unpackBf16,
	unpackF16Slot,
} from "./dspark-verify.ts";
import { referenceDynamicSconv, referenceStaticSconv } from "./bf16-dense.ts";
import { compileSampledPipeline, sampledSpecArgmaxPass1WGSL } from "./inkling-sampling.ts";

export const SPEC_VOCAB_VALID = 200058;
export const SPEC_VOCAB_STRIDE = 201024;
export const SPEC_ARGMAX_CHUNKS = 256;
export const SPEC_ACCEPT_STATE_U32S = 12; // [accepted, committed, nextAnchor, newSeqPos, tok0..tok7]
export const SPEC_VISITS = 48;
export const SPEC_KV_HEADS = 8;

// ------------------------------------------------------------------ Uniform Builders

const isU32 = (n: number) => Number.isSafeInteger(n) && n >= 0 && n <= 0xffffffff;

function assertVerifyTokens(numTokens: number): void {
	if (!Number.isSafeInteger(numTokens) || numTokens < 1 || numTokens > MAX_VERIFY_TOKENS) {
		throw new RangeError(`numTokens (${numTokens}) must be an integer in 1..${MAX_VERIFY_TOKENS}`);
	}
}

export function specArgmaxParams(numTokens: number, validVocab = SPEC_VOCAB_VALID, stride = SPEC_VOCAB_STRIDE): ArrayBuffer {
	assertVerifyTokens(numTokens);
	if (!isU32(validVocab) || validVocab < 1 || !isU32(stride) || stride < validVocab) {
		throw new RangeError(`specArgmaxParams expects 1 <= validVocab (${validVocab}) <= stride (${stride}) <= 0xffffffff`);
	}
	const buf = new ArrayBuffer(16);
	new Uint32Array(buf, 0, 4).set([numTokens, validVocab, stride, SPEC_ARGMAX_CHUNKS]);
	return buf;
}

/** `turnEndToken`: accept no draft after this token (0 = none). */
export function specAcceptParams(numTokens: number, prevSeqPos: number, turnEndToken = 0): ArrayBuffer {
	assertVerifyTokens(numTokens);
	if (!isU32(prevSeqPos) || prevSeqPos + numTokens > 0xffffffff) {
		throw new RangeError(`prevSeqPos (${prevSeqPos}) + numTokens (${numTokens}) must fit u32`);
	}
	if (!isU32(turnEndToken)) {
		throw new RangeError(`turnEndToken (${turnEndToken}) must be a u32`);
	}
	const buf = new ArrayBuffer(16);
	new Uint32Array(buf, 0, 4).set([numTokens, prevSeqPos, SPEC_ARGMAX_CHUNKS, turnEndToken]);
	return buf;
}

export function specSconvParams(numTokens: number, channels: number, numHeads = 8, headDim = HEAD_DIM): ArrayBuffer {
	assertVerifyTokens(numTokens);
	if (!isU32(channels) || channels < 1 || !isU32(numHeads) || !isU32(headDim)) {
		throw new RangeError(
			`specSconvParams invalid args (channels=${channels}, numHeads=${numHeads}, headDim=${headDim})`,
		);
	}
	const buf = new ArrayBuffer(16);
	new Uint32Array(buf, 0, 4).set([numTokens, channels, numHeads, headDim]);
	return buf;
}

export function specSconvCommitParams(numTokens: number, channels: number, numConvs = 1): ArrayBuffer {
	assertVerifyTokens(numTokens);
	if (!isU32(channels) || channels < 1 || !isU32(numConvs) || numConvs < 1) {
		throw new RangeError(`specSconvCommitParams expects positive u32 channels (${channels}) and numConvs (${numConvs})`);
	}
	const buf = new ArrayBuffer(16);
	new Uint32Array(buf, 0, 4).set([numTokens, channels, numConvs, 0]);
	return buf;
}

export function specKvCommitParams(
	numTokens: number,
	kvHeads: number,
	prevSeqPos: number,
	ring: number,
	numVisits = 1,
	visitSlots = 0,
): ArrayBuffer {
	assertVerifyTokens(numTokens);
	if (
		!isU32(kvHeads) ||
		kvHeads < 1 ||
		!isU32(prevSeqPos) ||
		prevSeqPos + numTokens > 0xffffffff ||
		!isU32(ring) ||
		!isU32(numVisits) ||
		numVisits < 1 ||
		!isU32(visitSlots)
	) {
		throw new RangeError(
			`specKvCommitParams invalid args (kvHeads=${kvHeads}, prevSeqPos=${prevSeqPos}, ring=${ring}, numVisits=${numVisits}, visitSlots=${visitSlots})`,
		);
	}
	const slots = visitSlots > 0 ? visitSlots : ring;
	// Each visit owns `slots` KV rows; with no ring and no explicit visitSlots every visit would alias row 0.
	if (numVisits > 1 && slots === 0) {
		throw new RangeError("specKvCommitParams: numVisits > 1 needs visitSlots (or a ring) so visits do not overwrite each other");
	}
	if (ring > 0 && slots < ring) throw new RangeError(`visitSlots (${slots}) must be >= ring (${ring})`);
	if (ring === 0 && slots > 0 && prevSeqPos + numTokens > slots) {
		throw new RangeError(`global KV positions ${prevSeqPos}..${prevSeqPos + numTokens - 1} exceed visitSlots (${slots})`);
	}
	const buf = new ArrayBuffer(32);
	new Uint32Array(buf, 0, 6).set([numTokens, kvHeads, prevSeqPos, ring, numVisits, slots]);
	return buf;
}

// ------------------------------------------------------------------ WGSL Shaders (All <= 7 Storage Buffers)

/**
 * 1a. Pass 1 of zero-logit-readback GPU argmax across [K, validVocab] (stride = 201,024).
 *     Dispatched (256, numTokens, 1), @workgroup_size(128). Storage buffers: 3.
 *     Deterministic lowest-index tie-break (`v > bestVal`, then smaller index).
 *
 *     On fixed 32-lane devices, four full subgroups store winners by `subgroup_id`.
 *     A partial layout scans its chunk on one thread so it still fits the four-slot scratch.
 *     Other devices use {@link SPEC_ARGMAX_PASS1_WG_WGSL}.
 */
export const SPEC_ARGMAX_PASS1_WGSL = /* wgsl */ `enable subgroups;
requires subgroup_id;
struct ArgmaxParams { numTokens: u32, validVocab: u32, stride: u32, numChunks: u32 }
@group(0) @binding(0) var<uniform> p: ArgmaxParams;
@group(0) @binding(1) var<storage, read> Logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> ChunkVal: array<f32>;
@group(0) @binding(3) var<storage, read_write> ChunkIdx: array<u32>;

var<workgroup> sgVal: array<f32, 4>;
var<workgroup> sgIdx: array<u32, 4>;

@compute @workgroup_size(128)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_invocation_id) sg_lane: u32,
	@builtin(subgroup_id) sg_id: u32,
	@builtin(num_subgroups) sg_count: u32,
) {
	let chunk = wg.x;
	let k = wg.y;
	if (chunk >= p.numChunks || k >= p.numTokens) { return; }
	let tid = lid.x;
	let chunkSize = (p.validVocab + p.numChunks - 1u) / p.numChunks;
	let lo = chunk * chunkSize;
	let hi = min(p.validVocab, lo + chunkSize);
	let rowBase = k * p.stride;
	let outAt = k * p.numChunks + chunk;

	var negativeInfinityBits = 0xff800000u;
	var bestVal = bitcast<f32>(negativeInfinityBits);
	var bestIdx = 0xffffffffu;

	// With 128 threads and a fixed subgroup size of 32, four groups must all be full.
	// Partial groups can exceed the four scratch slots, so scan without subgroup operations.
	if (sg_count != 4u) {
		if (tid == 0u) {
			for (var i = lo; i < hi; i++) {
				let v = Logits[rowBase + i];
				if (v > bestVal || (v == bestVal && i < bestIdx)) {
					bestVal = v;
					bestIdx = i;
				}
			}
			ChunkVal[outAt] = bestVal;
			ChunkIdx[outAt] = bestIdx;
		}
		return;
	}

	for (var i = lo + tid; i < hi; i += 128u) {
		let v = Logits[rowBase + i];
		if (v > bestVal || (v == bestVal && i < bestIdx)) {
			bestVal = v;
			bestIdx = i;
		}
	}

	let sgMax = subgroupMax(bestVal);
	let candIdx = select(0xffffffffu, bestIdx, bestVal == sgMax);
	let sgBestIdx = subgroupMin(candIdx);
	if (sg_lane == 0u) {
		sgVal[sg_id] = sgMax;
		sgIdx[sg_id] = sgBestIdx;
	}
	workgroupBarrier();

	if (tid == 0u) {
		var bv = sgVal[0];
		var bi = sgIdx[0];
		for (var s = 1u; s < 4u; s++) {
			let v = sgVal[s];
			let idx = sgIdx[s];
			if (v > bv || (v == bv && idx < bi)) {
				bv = v;
				bi = idx;
			}
		}
		ChunkVal[outAt] = bv;
		ChunkIdx[outAt] = bi;
	}
}`;

/**
 * Same chunk argmax with no subgroup operations. 128 threads keep a private winner, then a
 * workgroup tree (stride 64) applies the same lowest-index tie-break. Selected unless the
 * device has subgroups, `subgroup_id`, and subgroup size exactly 32.
 */
export const SPEC_ARGMAX_PASS1_WG_WGSL = /* wgsl */ `
struct ArgmaxParams { numTokens: u32, validVocab: u32, stride: u32, numChunks: u32 }
@group(0) @binding(0) var<uniform> p: ArgmaxParams;
@group(0) @binding(1) var<storage, read> Logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> ChunkVal: array<f32>;
@group(0) @binding(3) var<storage, read_write> ChunkIdx: array<u32>;

var<workgroup> shVal: array<f32, 128>;
var<workgroup> shIdx: array<u32, 128>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let chunk = wg.x;
	let k = wg.y;
	if (chunk >= p.numChunks || k >= p.numTokens) { return; }
	let tid = lid.x;
	let chunkSize = (p.validVocab + p.numChunks - 1u) / p.numChunks;
	let lo = chunk * chunkSize;
	let hi = min(p.validVocab, lo + chunkSize);
	let rowBase = k * p.stride;

	var negativeInfinityBits = 0xff800000u;
	var bestVal = bitcast<f32>(negativeInfinityBits);
	var bestIdx = 0xffffffffu;
	for (var i = lo + tid; i < hi; i += 128u) {
		let v = Logits[rowBase + i];
		if (v > bestVal || (v == bestVal && i < bestIdx)) {
			bestVal = v;
			bestIdx = i;
		}
	}

	shVal[tid] = bestVal;
	shIdx[tid] = bestIdx;
	workgroupBarrier();
	for (var s = 64u; s > 0u; s >>= 1u) {
		if (tid < s) {
			let rv = shVal[tid + s];
			let ri = shIdx[tid + s];
			if (rv > shVal[tid] || (rv == shVal[tid] && ri < shIdx[tid])) {
				shVal[tid] = rv;
				shIdx[tid] = ri;
			}
		}
		workgroupBarrier();
	}

	if (tid == 0u) {
		let outAt = k * p.numChunks + chunk;
		ChunkVal[outAt] = shVal[0];
		ChunkIdx[outAt] = shIdx[0];
	}
}`;

/**
 * 1b. Pass 2: reduces 256 chunks -> exact targetToken[0..K-1], compares against DraftTokens[1..K-1],
 *     and writes 48-byte AcceptState = [accepted, committed, nextAnchor, newSeqPos, tok0..tok7]
 *     directly in GPU VRAM (ZERO 200K logit readback to CPU!).
 *     Dispatched (1, 1, 1), @workgroup_size(256). Storage buffers: 4.
 */
export const SPEC_GREEDY_ACCEPT_WGSL = /* wgsl */ `
struct AcceptParams { numTokens: u32, prevSeqPos: u32, numChunks: u32, turnEndToken: u32 }
@group(0) @binding(0) var<uniform> p: AcceptParams;
@group(0) @binding(1) var<storage, read> ChunkVal: array<f32>;
@group(0) @binding(2) var<storage, read> ChunkIdx: array<u32>;
@group(0) @binding(3) var<storage, read> DraftTokens: array<u32>;
@group(0) @binding(4) var<storage, read_write> AcceptState: array<u32>;

var<workgroup> shVal: array<f32, 256>;
var<workgroup> shIdx: array<u32, 256>;
var<workgroup> shTok: array<u32, 8>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
	let tid = lid.x;
	var negativeInfinityBits = 0xff800000u;
	for (var k = 0u; k < p.numTokens; k++) {
		let at = k * p.numChunks + tid;
		shVal[tid] = select(bitcast<f32>(negativeInfinityBits), ChunkVal[at], tid < p.numChunks);
		shIdx[tid] = select(0xffffffffu, ChunkIdx[at], tid < p.numChunks);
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
		if (tid == 0u) {
			shTok[k] = shIdx[0];
		}
		workgroupBarrier();
	}

	if (tid == 0u) {
		var accepted = 0u;
		for (var k = 0u; k + 1u < p.numTokens; k++) {
			let turnEnded = p.turnEndToken != 0u && shTok[k] == p.turnEndToken;
			if (shTok[k] == DraftTokens[k + 1u] && !turnEnded) {
				accepted += 1u;
			} else {
				break;
			}
		}
		let committed = accepted + 1u;
		AcceptState[0] = accepted;
		AcceptState[1] = committed;
		AcceptState[2] = shTok[accepted];
		AcceptState[3] = p.prevSeqPos + committed;
		for (var k = 0u; k < 8u; k++) {
			AcceptState[4u + k] = select(0u, shTok[k], k < p.numTokens);
		}
	}
}`;

/**
 * 2a. Non-destructive K = 1..8 Inkling static Short-Conv (K_conv = 4):
 *     Reads committed State[3, C] (slot 0 = t-3, slot 1 = t-2, slot 2 = t-1) + X[K, C]
 *     WITHOUT mutating State, producing Out[K, C] identical to K sequential batch-1 decode steps!
 *     Dispatched (ceil(C / 64), K, 1), @workgroup_size(64). Storage buffers: 4.
 */
export const SPEC_SCONV_STATIC_FWD_WGSL = /* wgsl */ `
const INV_SCALE: f32 = 0.4472135954999579; // 1 / sqrt(5)
struct SconvParams { numTokens: u32, channels: u32, numHeads: u32, headDim: u32 }
@group(0) @binding(0) var<uniform> p: SconvParams;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> State: array<f32>;
@group(0) @binding(4) var<storage, read_write> Out: array<f32>;

fn readStream(idx: u32, c: u32, C: u32) -> f32 {
	if (idx < 3u) { return State[idx * C + c]; }
	return X[(idx - 3u) * C + c];
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let c = gid.x;
	let k = gid.y;
	if (c >= p.channels || k >= p.numTokens) { return; }
	let C = p.channels;
	let s0 = readStream(k, c, C);
	let s1 = readStream(k + 1u, c, C);
	let s2 = readStream(k + 2u, c, C);
	let x  = X[k * C + c];
	let wp = W[c];
	let w0 = bitcast<f32>(wp.x << 16u);
	let w1 = bitcast<f32>(wp.x & 0xffff0000u);
	let w2 = bitcast<f32>(wp.y << 16u);
	let w3 = bitcast<f32>(wp.y & 0xffff0000u);
	let conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
	Out[k * C + c] = (conv + x) * INV_SCALE;
}`;

/**
 * 2a-add. Fused static Short-Conv + residual add: `Out[k, c] = sconv(X, W, State)[k, c] + Residual[k, c]`.
 * Eliminates the separate `spec_add` dispatch and `xTmpBuf` round-trip on non-boundary attn and all MLP exits.
 * Dispatched (ceil(C / 64), K, 1), @workgroup_size(64). Storage buffers: 5.
 */
export const SPEC_SCONV_STATIC_FWD_ADD_WGSL = /* wgsl */ `
const INV_SCALE: f32 = 0.4472135954999579; // 1 / sqrt(5)
struct SconvParams { numTokens: u32, channels: u32, numHeads: u32, headDim: u32 }
@group(0) @binding(0) var<uniform> p: SconvParams;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> State: array<f32>;
@group(0) @binding(4) var<storage, read> Residual: array<f32>;
@group(0) @binding(5) var<storage, read_write> Out: array<f32>;

fn readStream(idx: u32, c: u32, C: u32) -> f32 {
	if (idx < 3u) { return State[idx * C + c]; }
	return X[(idx - 3u) * C + c];
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let c = gid.x;
	let k = gid.y;
	if (c >= p.channels || k >= p.numTokens) { return; }
	let C = p.channels;
	let s0 = readStream(k, c, C);
	let s1 = readStream(k + 1u, c, C);
	let s2 = readStream(k + 2u, c, C);
	let x  = X[k * C + c];
	let wp = W[c];
	let w0 = bitcast<f32>(wp.x << 16u);
	let w1 = bitcast<f32>(wp.x & 0xffff0000u);
	let w2 = bitcast<f32>(wp.y << 16u);
	let w3 = bitcast<f32>(wp.y & 0xffff0000u);
	let conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
	let idx = k * C + c;
	// Force IEEE-754 f32 rounding of (conv + x) * INV_SCALE before adding Residual so
	// Metal/Dawn cannot contract scale + residual add into a single FMA (0-ULP vs spec_add).
	let y = bitcast<f32>(bitcast<u32>((conv + x) * INV_SCALE) ^ (p.channels >> 31u));
	Out[idx] = y + Residual[idx];
}`;

/**
 * 2b. Non-destructive K = 1..8 Inkling global dynamic Short-Conv (layers 5/11/17/23):
 *     Reads committed State[3, C] + X[K, C] + StaticW[4, C] (raw BF16) + DynW[K, numHeads, 4] (f32)
 *     WITHOUT mutating State, producing Out[K, C] identical to K sequential batch-1 calls.
 *     Dispatched (ceil(C / 64), K, 1), @workgroup_size(64). Storage buffers: 5.
 */
export const SPEC_SCONV_DYNAMIC_FWD_WGSL = /* wgsl */ `
const INV_SCALE: f32 = 0.3333333333333333; // 1 / 3
struct SconvParams { numTokens: u32, channels: u32, numHeads: u32, headDim: u32 }
@group(0) @binding(0) var<uniform> p: SconvParams;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> StaticW: array<u32>;
@group(0) @binding(3) var<storage, read> DynW: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> State: array<f32>;
@group(0) @binding(5) var<storage, read_write> Out: array<f32>;

fn readBf16(bufIdx: u32) -> f32 {
	let w = StaticW[bufIdx >> 1u];
	return select(bitcast<f32>(w << 16u), bitcast<f32>(w & 0xffff0000u), (bufIdx & 1u) != 0u);
}

fn readStream(idx: u32, c: u32, C: u32) -> f32 {
	if (idx < 3u) { return State[idx * C + c]; }
	return X[(idx - 3u) * C + c];
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let c = gid.x;
	let k = gid.y;
	if (c >= p.channels || k >= p.numTokens) { return; }
	let C = p.channels;
	let h = c / p.headDim;
	let s0 = readStream(k, c, C);      // lag 3
	let s1 = readStream(k + 1u, c, C); // lag 2
	let s2 = readStream(k + 2u, c, C); // lag 1
	let x  = X[k * C + c];             // lag 0

	let dw = DynW[k * p.numHeads + h];
	let w0 = readBf16(c) + dw.x;
	let w1 = readBf16(C + c) + dw.y;
	let w2 = readBf16(2u * C + c) + dw.z;
	let w3 = readBf16(3u * C + c) + dw.w;
	let conv = w0 * x + w1 * s2 + w2 * s1 + w3 * s0;
	Out[k * C + c] = (conv + x) * INV_SCALE;
}`;

/**
 * 2c. GPU-resident batched Short-Conv accepted-prefix history commit (ZERO CPU readback!):
 *     Reads AcceptState[1] (committed = 1..K) directly on the GPU and advances State[numConvs, 3, C]
 *     in-place using X[numConvs, K, C] so State holds the exact 3-slot history after `committed` tokens:
 *       stream = [old_s0, old_s1, old_s2, X[0], ..., X[committed - 1]]
 *       new_state[0..2] = stream[committed .. committed + 2]
 *     Dispatched (ceil(C / 64), numConvs, 1), @workgroup_size(64). Storage buffers: 3.
 */
export const SPEC_SCONV_COMMIT_WGSL = /* wgsl */ `
struct CommitParams { numTokens: u32, channels: u32, numConvs: u32, _p0: u32 }
@group(0) @binding(0) var<uniform> p: CommitParams;
@group(0) @binding(1) var<storage, read> AcceptState: array<u32>;
@group(0) @binding(2) var<storage, read> X: array<f32>;
@group(0) @binding(3) var<storage, read_write> State: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let c = gid.x;
	let conv = gid.y;
	if (c >= p.channels || conv >= p.numConvs) { return; }
	let C = p.channels;
	let committed = min(AcceptState[1], p.numTokens);
	if (committed == 0u) { return; }

	let stBase = conv * 3u * C;
	let xBase = conv * p.numTokens * C;
	let old0 = State[stBase + c];
	let old1 = State[stBase + C + c];
	let old2 = State[stBase + 2u * C + c];

	// Read all 3 new slots before writing so in-place shifts (committed = 1, 2) never alias!
	var n0 = 0.0;
	var n1 = 0.0;
	var n2 = 0.0;
	if (committed == 1u) {
		n0 = old1;
		n1 = old2;
		n2 = X[xBase + c];
	} else if (committed == 2u) {
		n0 = old2;
		n1 = X[xBase + c];
		n2 = X[xBase + C + c];
	} else {
		n0 = X[xBase + (committed - 3u) * C + c];
		n1 = X[xBase + (committed - 2u) * C + c];
		n2 = X[xBase + (committed - 1u) * C + c];
	}
	State[stBase + c] = n0;
	State[stBase + C + c] = n1;
	State[stBase + 2u * C + c] = n2;
}`;

/**
 * 3a. Ring-safe GPU-resident batched f16 KV cache commit (ZERO CPU readback, ZERO ring overwrite!):
 *     Copies ONLY `k in 0..committed-1` (reading committed = AcceptState[1] on GPU!) from staged
 *     KStage/VStage [numVisits, K, kvHeads, 128] f32 -> KCache/VCache [numVisits, visitSlots, kvHeads, 64] packed f16
 *     at slot = ring > 0 ? (prevSeqPos + k) % ring : (prevSeqPos + k).
 *     Dispatched (kvHeads, numTokens, numVisits), @workgroup_size(64). Storage buffers: 5.
 */
export const SPEC_KV_COMMIT_F16_WGSL = /* wgsl */ `
struct KvCommitParams { numTokens: u32, kvHeads: u32, prevSeqPos: u32, ring: u32, numVisits: u32, visitSlots: u32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<uniform> p: KvCommitParams;
@group(0) @binding(1) var<storage, read> AcceptState: array<u32>;
@group(0) @binding(2) var<storage, read> KStage: array<f32>;
@group(0) @binding(3) var<storage, read> VStage: array<f32>;
@group(0) @binding(4) var<storage, read_write> KCache: array<u32>;
@group(0) @binding(5) var<storage, read_write> VCache: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let h = wg.x;
	let k = wg.y;
	let v = wg.z;
	let i = lid.x;
	let committed = min(AcceptState[1], p.numTokens);
	if (h >= p.kvHeads || k >= committed || v >= p.numVisits) { return; }

	let pos = p.prevSeqPos + k;
	let slot = select(pos, pos % p.ring, p.ring > 0u);
	let srcBase = ((v * p.numTokens + k) * p.kvHeads + h) * 128u + 2u * i;
	let dstBase = ((v * p.visitSlots + slot) * p.kvHeads + h) * 64u + i;
	KCache[dstBase] = pack2x16float(vec2<f32>(KStage[srcBase], KStage[srcBase + 1u]));
	VCache[dstBase] = pack2x16float(vec2<f32>(VStage[srcBase], VStage[srcBase + 1u]));
}`;

/**
 * 3b. Ring-safe GPU-resident batched affine-uint8 Q8 combined KV cache commit matching landed
 *     `dspark-verify.ts` `packCombinedKvQ8Cpu` layout (group_size = 64 -> 2 groups/head,
 *     Data: 64 u32/head = 32 K + 32 V packed uint8x4, Meta: 4 u32/head = pack2x16float(span, min)
 *     for [kGrp0, kGrp1, vGrp0, vGrp1]).
 *     Dispatched (kvHeads, numTokens, numVisits), @workgroup_size(64). Storage buffers: 5.
 */
export const SPEC_KV_COMMIT_Q8_WGSL = /* wgsl */ `
struct KvCommitParams { numTokens: u32, kvHeads: u32, prevSeqPos: u32, ring: u32, numVisits: u32, visitSlots: u32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<uniform> p: KvCommitParams;
@group(0) @binding(1) var<storage, read> AcceptState: array<u32>;
@group(0) @binding(2) var<storage, read> KStage: array<f32>;
@group(0) @binding(3) var<storage, read> VStage: array<f32>;
@group(0) @binding(4) var<storage, read_write> KvData: array<u32>;
@group(0) @binding(5) var<storage, read_write> KvMeta: array<u32>;

var<workgroup> shK: array<f32, 128>;
var<workgroup> shV: array<f32, 128>;
var<workgroup> shMinK0: array<f32, 64>;
var<workgroup> shMaxK0: array<f32, 64>;
var<workgroup> shMinK1: array<f32, 64>;
var<workgroup> shMaxK1: array<f32, 64>;
var<workgroup> shMinV0: array<f32, 64>;
var<workgroup> shMaxV0: array<f32, 64>;
var<workgroup> shMinV1: array<f32, 64>;
var<workgroup> shMaxV1: array<f32, 64>;

fn quantU8(x: f32, minF16: f32, invSpan: f32) -> u32 {
	let n = clamp((x - minF16) * invSpan, 0.0, 1.0);
	return u32(floor(n * 255.0 + 0.5)) & 0xffu;
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let h = wg.x;
	let k = wg.y;
	let v = wg.z;
	let i = lid.x;
	let committed = min(AcceptState[1], p.numTokens);
	if (h >= p.kvHeads || k >= committed || v >= p.numVisits) { return; }

	let srcBase = ((v * p.numTokens + k) * p.kvHeads + h) * 128u;
	let k0 = KStage[srcBase + i];
	let k1 = KStage[srcBase + 64u + i];
	let v0 = VStage[srcBase + i];
	let v1 = VStage[srcBase + 64u + i];
	shK[i] = k0; shK[64u + i] = k1;
	shV[i] = v0; shV[64u + i] = v1;
	shMinK0[i] = k0; shMaxK0[i] = k0;
	shMinK1[i] = k1; shMaxK1[i] = k1;
	shMinV0[i] = v0; shMaxV0[i] = v0;
	shMinV1[i] = v1; shMaxV1[i] = v1;
	workgroupBarrier();

	for (var s = 32u; s > 0u; s >>= 1u) {
		if (i < s) {
			shMinK0[i] = min(shMinK0[i], shMinK0[i + s]);
			shMaxK0[i] = max(shMaxK0[i], shMaxK0[i + s]);
			shMinK1[i] = min(shMinK1[i], shMinK1[i + s]);
			shMaxK1[i] = max(shMaxK1[i], shMaxK1[i + s]);
			shMinV0[i] = min(shMinV0[i], shMinV0[i + s]);
			shMaxV0[i] = max(shMaxV0[i], shMaxV0[i + s]);
			shMinV1[i] = min(shMinV1[i], shMinV1[i + s]);
			shMaxV1[i] = max(shMaxV1[i], shMaxV1[i + s]);
		}
		workgroupBarrier();
	}

	let mk0 = pack2x16float(vec2<f32>(shMaxK0[0] - shMinK0[0], shMinK0[0]));
	let mk1 = pack2x16float(vec2<f32>(shMaxK1[0] - shMinK1[0], shMinK1[0]));
	let mv0 = pack2x16float(vec2<f32>(shMaxV0[0] - shMinV0[0], shMinV0[0]));
	let mv1 = pack2x16float(vec2<f32>(shMaxV1[0] - shMinV1[0], shMinV1[0]));

	let pos = p.prevSeqPos + k;
	let slot = select(pos, pos % p.ring, p.ring > 0u);
	let headSlot = (v * p.visitSlots + slot) * p.kvHeads + h;
	let dataBase = headSlot * 64u;
	let metaBase = headSlot * 4u;

	if (i == 0u) {
		KvMeta[metaBase] = mk0;
		KvMeta[metaBase + 1u] = mk1;
		KvMeta[metaBase + 2u] = mv0;
		KvMeta[metaBase + 3u] = mv1;
	}
	if (i < 32u) {
		let d = i * 4u;
		let pk = unpack2x16float(select(mk1, mk0, i < 16u));
		let pv = unpack2x16float(select(mv1, mv0, i < 16u));
		let invK = select(0.0, 1.0 / pk.x, pk.x > 0.0);
		let invV = select(0.0, 1.0 / pv.x, pv.x > 0.0);
		KvData[dataBase + i] =
			quantU8(shK[d], pk.y, invK) |
			(quantU8(shK[d + 1u], pk.y, invK) << 8u) |
			(quantU8(shK[d + 2u], pk.y, invK) << 16u) |
			(quantU8(shK[d + 3u], pk.y, invK) << 24u);
		KvData[dataBase + 32u + i] =
			quantU8(shV[d], pv.y, invV) |
			(quantU8(shV[d + 1u], pv.y, invV) << 8u) |
			(quantU8(shV[d + 2u], pv.y, invV) << 16u) |
			(quantU8(shV[d + 3u], pv.y, invV) << 24u);
	}
}`;

export interface SpecVerifyPipelines {
	argmaxPass1: GPUComputePipeline;
	greedyAccept: GPUComputePipeline;
	sconvStaticFwd: GPUComputePipeline;
	sconvStaticFwdAdd: GPUComputePipeline;
	sconvDynamicFwd: GPUComputePipeline;
	sconvCommit: GPUComputePipeline;
	kvCommitF16: GPUComputePipeline;
	kvCommitQ8: GPUComputePipeline;
}

/** Subgroup shader only when every subgroup is exactly 32 lanes and `subgroup_id` exists. Missing adapter info fails closed. */
function specArgmaxSubgroup32(device: GPUDevice): boolean {
	if (!device.features.has("subgroups")) return false;
	const wgslFeatures = globalThis.navigator?.gpu?.wgslLanguageFeatures;
	if (typeof wgslFeatures?.has !== "function" || !wgslFeatures.has("subgroup_id")) return false;
	const info = (device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }).adapterInfo;
	return info?.subgroupMinSize === 32 && info.subgroupMaxSize === 32;
}

export function createSpecVerifyPipelines(device: GPUDevice): SpecVerifyPipelines {
	const mk = (label: string, code: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
		});
	const argmaxSubgroup32 = specArgmaxSubgroup32(device);
	return {
		argmaxPass1: mk(
			argmaxSubgroup32 ? "spec_argmax_pass1" : "spec_argmax_pass1_wg",
			argmaxSubgroup32 ? SPEC_ARGMAX_PASS1_WGSL : SPEC_ARGMAX_PASS1_WG_WGSL,
		),
		greedyAccept: mk("spec_greedy_accept", SPEC_GREEDY_ACCEPT_WGSL),
		sconvStaticFwd: mk("spec_sconv_static_fwd", SPEC_SCONV_STATIC_FWD_WGSL),
		sconvStaticFwdAdd: mk("spec_sconv_static_fwd_add", SPEC_SCONV_STATIC_FWD_ADD_WGSL),
		sconvDynamicFwd: mk("spec_sconv_dynamic_fwd", SPEC_SCONV_DYNAMIC_FWD_WGSL),
		sconvCommit: mk("spec_sconv_commit", SPEC_SCONV_COMMIT_WGSL),
		kvCommitF16: mk("spec_kv_commit_f16", SPEC_KV_COMMIT_F16_WGSL),
		kvCommitQ8: mk("spec_kv_commit_q8", SPEC_KV_COMMIT_Q8_WGSL),
	};
}

/**
 * The sampled form of `argmaxPass1` (same subgroup choice), with sample params at binding 4. Built only when sampling;
 * a compile failure rejects instead of leaving an invalid pipeline.
 */
export function createSpecSampledArgmaxPass1(device: GPUDevice): Promise<GPUComputePipeline> {
	const sg32 = specArgmaxSubgroup32(device);
	return compileSampledPipeline(
		device,
		sg32 ? "spec_argmax_pass1_sampled" : "spec_argmax_pass1_wg_sampled",
		sampledSpecArgmaxPass1WGSL(sg32 ? SPEC_ARGMAX_PASS1_WGSL : SPEC_ARGMAX_PASS1_WG_WGSL),
	);
}

// ------------------------------------------------------------------ Exact CPU References

export interface GreedyAcceptResult {
	accepted: number;
	committed: number;
	nextAnchor: number;
	newSeqPos: number;
	targetTokens: number[];
}

export function referenceGreedyAccept(
	logits: Float32Array,
	draftTokens: Uint32Array,
	numTokens: number,
	validVocab: number,
	stride: number,
	prevSeqPos: number,
	turnEndToken = 0,
): GreedyAcceptResult {
	assertVerifyTokens(numTokens);
	if (!Number.isSafeInteger(validVocab) || validVocab < 1 || !Number.isSafeInteger(stride) || stride < validVocab) {
		throw new RangeError(`referenceGreedyAccept expects 1 <= validVocab (${validVocab}) <= stride (${stride})`);
	}
	if (!isU32(prevSeqPos) || prevSeqPos + numTokens > 0xffffffff) {
		throw new RangeError(`referenceGreedyAccept prevSeqPos (${prevSeqPos}) + numTokens (${numTokens}) exceeds u32`);
	}
	const requiredLogits = (numTokens - 1) * stride + validVocab;
	if (logits.length < requiredLogits) {
		throw new RangeError(`referenceGreedyAccept logits length (${logits.length}) < required (${requiredLogits})`);
	}
	if (draftTokens.length < numTokens) {
		throw new RangeError(`referenceGreedyAccept draftTokens length (${draftTokens.length}) < numTokens (${numTokens})`);
	}
	const targetTokens: number[] = [];
	for (let k = 0; k < numTokens; k++) {
		const base = k * stride;
		let bestV = -Infinity;
		let bestI = 0;
		for (let i = 0; i < validVocab; i++) {
			const v = logits[base + i]!;
			if (v > bestV) {
				bestV = v;
				bestI = i;
			}
		}
		targetTokens.push(bestI);
	}
	let accepted = 0;
	for (let k = 0; k + 1 < numTokens; k++) {
		const turnEnded = turnEndToken !== 0 && targetTokens[k] === turnEndToken;
		if (targetTokens[k] === draftTokens[k + 1] && !turnEnded) accepted++;
		else break;
	}
	const committed = accepted + 1;
	return {
		accepted,
		committed,
		nextAnchor: targetTokens[accepted]!,
		newSeqPos: prevSeqPos + committed,
		targetTokens,
	};
}

export function referenceSpecSconvCommit(
	state: Float32Array,
	xBlock: Float32Array,
	numTokens: number,
	channels: number,
	committed: number,
): Float32Array {
	assertVerifyTokens(numTokens);
	if (!Number.isSafeInteger(channels) || channels < 1 || !Number.isSafeInteger(committed) || committed < 0) {
		throw new RangeError(
			`referenceSpecSconvCommit expects positive channels (${channels}) and non-negative integer committed (${committed})`,
		);
	}
	if (state.length < 3 * channels) {
		throw new RangeError(`referenceSpecSconvCommit state length (${state.length}) < ${3 * channels}`);
	}
	const c = Math.min(committed, numTokens);
	if (xBlock.length < c * channels) {
		throw new RangeError(`referenceSpecSconvCommit xBlock length (${xBlock.length}) < ${c * channels}`);
	}
	const out = new Float32Array(state);
	if (c <= 0) return out;
	const stream = (slot: number, ch: number) =>
		slot < 3 ? state[slot * channels + ch]! : xBlock[(slot - 3) * channels + ch]!;
	for (let ch = 0; ch < channels; ch++) {
		out[ch] = stream(c, ch);
		out[channels + ch] = stream(c + 1, ch);
		out[2 * channels + ch] = stream(c + 2, ch);
	}
	return out;
}

export {
	Q8_GROUP,
	floatToF16Bits,
	packCombinedKvQ8Cpu,
	packF16Slot,
	referenceDynamicSconv,
	referenceStaticSconv,
	unpackBf16,
	unpackF16Slot,
};
