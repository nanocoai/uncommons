// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Zero-conversion WebGPU 3-layer DFlare / DSpark block-8 speculative drafter matching published
// thinkingmachines/Inkling-2-Mini @ fcd43a4 mtp.safetensors (635.80 MB, 54 pure BF16 tensors)
// and SGLang's Inkling2ForConditionalGenerationMTP / DFlashDraftModel reference:
//
//   - Context feature fusion: fuse_alpha = softmax(fuse_weight [4, 4], dim=-1);
//     mix_rmsnorm(target_hidden[5,23,41,48], fuse_alpha[row], dflare_norm, eps=1e-6)
//     for layers 0..2 context KV and row 3 -> markov_head f_rnn.
//   - Context KV write (write_target_hidden_kv): k_proj_ctx + k_norm_ctx + NeoX RoPE (theta=1e6),
//     v_proj_ctx -> packed f16 KV cache (1024-sliding window anchored at block start on layers 0, 2;
//     global on layer 1, with opt-in Q4 storage).
//   - 3-layer block-8 parallel draft forward (anchor embed at slot 0 + mask_embed at slots 1..7):
//     BF16 block-8 GEMM (reads 524 MB of weights ONCE across all 8 block positions, ~24 live regs),
//     per-head QK-RMSNorm + NeoX RoPE (theta=1e6), bidirectional block-8 + context-KV FlashAttention
//     (GQA 24:8, head_dim=128), dense BF16 [2304 -> 9216 -> 2304] SwiGLU MLP, final RMSNorm.
//   - Wires directly into landed dspark-verify.ts 7-step GPU-resident screened Markov head
//     and landed safetensors.ts HTTP 206 Range loader.
//
// Every shader fits within WebGPU's default maxStorageBuffersPerShaderStage = 8.

import {
	decodeBf16ToF32,
	planSafetensorsGpuBanks,
	type GpuBankPlan,
	type ParsedSafetensorsHeader,
} from "../loader/safetensors.ts";
import { HEAD_DIM, floatToF16Bits, f16BitsToFloat, packBf16, unpackBf16 } from "./dspark-verify.ts";

export const MTP_HIDDEN = 2304;
export const MTP_INTER = 9216;
export const MTP_LAYERS = 3;
export const MTP_HEADS = 24;
export const MTP_KV_HEADS = 8;
export const MTP_HEAD_DIM = HEAD_DIM; // 128
export const MTP_BLOCK_SIZE = 8;
export const MTP_TAPS = 4;
export const MTP_TARGET_LAYER_IDS = [5, 23, 41, 48] as const;
export const MTP_LOCAL_LAYER_IDS = [0, 2] as const;
export const MTP_SLIDING_WINDOW = 1024;
export const MTP_ROPE_THETA = 1_000_000.0;
export const MTP_RMS_EPS = 1e-6;
export const MTP_ATTN_CHUNK = 256;
export const MTP_VOCAB_PADDED = 201024;
export const MTP_VOCAB_UNPADDED = 200058;
export const MTP_MARKOV_RANK = 256;

export type DFlareContextKvFormat = "f16" | "q4";
export const DFLARE_Q4_KV_WORDS_PER_ROW = 18;
export const DFLARE_Q4_GROUPED_ATTN_TILE = 16;

export interface MtpHeaderValidation {
	valid: boolean;
	tensorCount: number;
	totalBytes: number;
	missing: string[];
	mismatches: string[];
	bankPlan: GpuBankPlan;
}

/** Expected 54 BF16 tensor shapes of published thinkingmachines/Inkling-2-Mini mtp.safetensors. */
export function expectedMtpTensorShapes(): Map<string, number[]> {
	const m = new Map<string, number[]>();
	m.set("fuse_weight", [MTP_LAYERS + 1, MTP_TAPS]);
	m.set("mask_embed", [MTP_HIDDEN]);
	m.set("norm.weight", [MTP_HIDDEN]);
	m.set("markov_head.dflare_norm.weight", [MTP_HIDDEN]);
	m.set("markov_head.hidden_out.weight", [MTP_HIDDEN, MTP_MARKOV_RANK]);
	m.set("markov_head.hidden_out.bias", [MTP_HIDDEN]);
	m.set("markov_head.markov_w1.weight", [MTP_VOCAB_PADDED, MTP_MARKOV_RANK]);
	m.set("markov_head.rnn_proj.weight", [3 * MTP_MARKOV_RANK, 2 * MTP_MARKOV_RANK + 2 * MTP_HIDDEN]);
	m.set("markov_head.rnn_proj.bias", [3 * MTP_MARKOV_RANK]);
	for (let l = 0; l < MTP_LAYERS; l++) {
		const p = `layers.${l}`;
		m.set(`${p}.dflare_norm.weight`, [MTP_HIDDEN]);
		m.set(`${p}.input_layernorm.weight`, [MTP_HIDDEN]);
		m.set(`${p}.post_attention_layernorm.weight`, [MTP_HIDDEN]);
		m.set(`${p}.self_attn.q_proj.weight`, [MTP_HEADS * MTP_HEAD_DIM, MTP_HIDDEN]);
		m.set(`${p}.self_attn.k_proj.weight`, [MTP_KV_HEADS * MTP_HEAD_DIM, MTP_HIDDEN]);
		m.set(`${p}.self_attn.v_proj.weight`, [MTP_KV_HEADS * MTP_HEAD_DIM, MTP_HIDDEN]);
		m.set(`${p}.self_attn.o_proj.weight`, [MTP_HIDDEN, MTP_HEADS * MTP_HEAD_DIM]);
		m.set(`${p}.self_attn.k_proj_ctx.weight`, [MTP_KV_HEADS * MTP_HEAD_DIM, MTP_HIDDEN]);
		m.set(`${p}.self_attn.v_proj_ctx.weight`, [MTP_KV_HEADS * MTP_HEAD_DIM, MTP_HIDDEN]);
		m.set(`${p}.self_attn.q_norm.weight`, [MTP_HEAD_DIM]);
		m.set(`${p}.self_attn.k_norm.weight`, [MTP_HEAD_DIM]);
		m.set(`${p}.self_attn.k_norm_ctx.weight`, [MTP_HEAD_DIM]);
		m.set(`${p}.mlp.gate_proj.weight`, [MTP_INTER, MTP_HIDDEN]);
		m.set(`${p}.mlp.up_proj.weight`, [MTP_INTER, MTP_HIDDEN]);
		m.set(`${p}.mlp.down_proj.weight`, [MTP_HIDDEN, MTP_INTER]);
	}
	return m;
}

/** Validate a parsed mtp.safetensors header against the 54 published BF16 tensors and build its GPU bank plan. */
export function validateMtpSafetensorsHeader(
	header: ParsedSafetensorsHeader,
	maxBufferBytes = 2 * 1024 * 1024 * 1024 - 4,
): MtpHeaderValidation {
	const expected = expectedMtpTensorShapes();
	const missing: string[] = [];
	const mismatches: string[] = [];
	let totalBytes = 0;

	for (const [name, shape] of expected) {
		const entry = header.tensors.get(name);
		if (!entry) {
			missing.push(name);
			continue;
		}
		totalBytes += entry.byteLength;
		if (entry.dtype !== "BF16") {
			mismatches.push(`${name}: dtype ${entry.dtype} != BF16`);
		} else if (entry.shape.length !== shape.length || entry.shape.some((d, i) => d !== shape[i])) {
			mismatches.push(`${name}: shape [${entry.shape.join(",")}] != [${shape.join(",")}]`);
		}
	}
	const bankPlan = planSafetensorsGpuBanks(header, { maxBufferBytes });
	return {
		valid: missing.length === 0 && mismatches.length === 0 && header.tensors.size === expected.size,
		tensorCount: header.tensors.size,
		totalBytes,
		missing,
		mismatches,
		bankPlan,
	};
}

function uint(name: string, value: number, min = 0, max = 0xffffffff): void {
	if (!Number.isSafeInteger(value) || value < min || value > max) throw new RangeError(`${name} must be an integer in ${min}..${max}`);
}

function positive(name: string, value: number): void {
	if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value)) || Math.fround(value) <= 0) throw new RangeError(`${name} must be positive and finite in f32`);
}

/**
 * Generate NeoX RoPE with f64 angle arithmetic and f32 table values (cos, sin) table [count, 64, 2] for positions [startPos .. startPos + count - 1].
 * Avoids f32 phase drift at long contexts up to Inkling's 1,048,576 max_position_embeddings.
 */
export function computeRopeCosSin(startPos: number, count: number, ropeTheta = MTP_ROPE_THETA): Float32Array {
	uint("startPos", startPos); uint("count", count, 1);
	if (startPos + count - 1 > 0xffffffff || !Number.isFinite(ropeTheta) || ropeTheta < 1) throw new RangeError("Invalid RoPE interval or theta");
	const out = new Float32Array(count * 64 * 2);
	const invFreq = new Float64Array(64);
	for (let i = 0; i < 64; i++) invFreq[i] = 1.0 / Math.pow(ropeTheta, (2 * i) / 128);
	for (let t = 0; t < count; t++) {
		const pos = startPos + t;
		const base = t * 128;
		for (let i = 0; i < 64; i++) {
			const angle = pos * invFreq[i]!;
			out[base + 2 * i] = Math.cos(angle);
			out[base + 2 * i + 1] = Math.sin(angle);
		}
	}
	return out;
}

export function quantizeDFlareQ4KvCpu(src: Float32Array, rows: number): Uint32Array {
	uint("rows", rows, 1);
	if (src.length !== rows * HEAD_DIM) throw new RangeError(`Q4 KV source length ${src.length} != ${rows * HEAD_DIM}`);
	const out = new Uint32Array(rows * DFLARE_Q4_KV_WORDS_PER_ROW);
	for (let r = 0; r < rows; r++) {
		for (let g = 0; g < 2; g++) {
			const base = r * HEAD_DIM + g * 64;
			let lo = Infinity;
			let hi = -Infinity;
			for (let i = 0; i < 64; i++) {
				const v = src[base + i]!;
				lo = Math.min(lo, v);
				hi = Math.max(hi, v);
			}
			const spanBits = floatToF16Bits(Math.fround(hi - lo));
			const loBits = floatToF16Bits(lo);
			const span = f16BitsToFloat(spanBits);
			const loF16 = f16BitsToFloat(loBits);
			const rowBase = r * DFLARE_Q4_KV_WORDS_PER_ROW;
			out[rowBase + 16 + g] = (spanBits | (loBits << 16)) >>> 0;
			const codes = new Uint32Array(64);
			for (let i = 0; i < 64; i++) {
				const raw = span > 0 ? Math.fround(Math.fround(src[base + i]! - loF16) / span) : 0;
				codes[i] = Math.floor(Math.fround(Math.fround(Math.max(0, Math.min(1, raw)) * 15) + 0.5));
			}
			for (let w = 0; w < 8; w++) {
				let word = 0;
				for (let b = 0; b < 4; b++) word |= (codes[w * 8 + b]! | (codes[w * 8 + b + 4]! << 4)) << (b * 8);
				out[rowBase + g * 8 + w] = word >>> 0;
			}
		}
	}
	return out;
}

export function dequantizeDFlareQ4KvCpu(packed: Uint32Array, rows: number): Float32Array {
	uint("rows", rows, 1);
	if (packed.length !== rows * DFLARE_Q4_KV_WORDS_PER_ROW) {
		throw new RangeError(`Q4 KV packed length ${packed.length} != ${rows * DFLARE_Q4_KV_WORDS_PER_ROW}`);
	}
	const out = new Float32Array(rows * HEAD_DIM);
	for (let r = 0; r < rows; r++) {
		const rowBase = r * DFLARE_Q4_KV_WORDS_PER_ROW;
		for (let g = 0; g < 2; g++) {
			const meta = packed[rowBase + 16 + g]!;
			const scale = f16BitsToFloat(meta & 0xffff) / 15;
			const lo = f16BitsToFloat(meta >>> 16);
			for (let i = 0; i < 64; i++) {
				const w = i >>> 3;
				const within = i & 7;
				const shift = (within & 3) * 8 + (within >= 4 ? 4 : 0);
				const code = (packed[rowBase + g * 8 + w]! >>> shift) & 15;
				out[r * HEAD_DIM + g * 64 + i] = code * scale + lo;
			}
		}
	}
	return out;
}

export function dflareAttnSpan(ctxLen: number, blockStart: number, window: number): { ctxStart: number; totalCtx: number; numChunks: number } {
	uint("ctxLen", ctxLen); uint("blockStart", blockStart); uint("window", window);
	const ctxStart = window > 0 ? Math.max(0, blockStart - window) : 0;
	const totalCtx = Math.max(0, ctxLen - ctxStart);
	const numChunks = Math.max(1, Math.ceil(totalCtx / MTP_ATTN_CHUNK));
	return { ctxStart, totalCtx, numChunks };
}

/** Compute row-wise softmax of fuse_weight [rows, taps] in FP32, matching SGLang load_weights(). */
export function computeFuseAlpha(fuseWeightF32: Float32Array, rows = MTP_LAYERS + 1, taps = MTP_TAPS): Float32Array {
	uint("rows", rows, 1); uint("taps", taps, 1);
	if (fuseWeightF32.some(v => !Number.isFinite(v))) throw new RangeError("fuse_weight must be finite");
	if (fuseWeightF32.length !== rows * taps) {
		throw new RangeError(`fuse_weight length ${fuseWeightF32.length} != ${rows * taps}`);
	}
	const out = new Float32Array(rows * taps);
	for (let r = 0; r < rows; r++) {
		const off = r * taps;
		let mx = -Infinity;
		for (let t = 0; t < taps; t++) if (fuseWeightF32[off + t]! > mx) mx = fuseWeightF32[off + t]!;
		let sum = 0;
		for (let t = 0; t < taps; t++) {
			const e = Math.exp(fuseWeightF32[off + t]! - mx);
			out[off + t] = e;
			sum += e;
		}
		for (let t = 0; t < taps; t++) out[off + t] = out[off + t]! / sum;
	}
	return out;
}

/** Decode raw BF16 bytes from safetensors into Float32Array (re-exported helper). */
export { decodeBf16ToF32 };

// ------------------------------------------------------------------ Uniform Builders

export function mixRmsParams(rows: number, hidden: number, alphaRow: number, eps = MTP_RMS_EPS): ArrayBuffer {
	uint("rows", rows, 1); uint("hidden", hidden, 1); uint("alphaRow", alphaRow, 0, 3); positive("eps", eps);
	const buf = new ArrayBuffer(16);
	new Uint32Array(buf, 0, 3).set([rows, hidden, alphaRow]);
	new Float32Array(buf, 12, 1)[0] = eps;
	return buf;
}

export function rmsBlockParams(rows: number, hidden: number, eps = MTP_RMS_EPS): ArrayBuffer {
	uint("rows", rows, 1); uint("hidden", hidden, 1); positive("eps", eps);
	const buf = new ArrayBuffer(16);
	new Uint32Array(buf, 0, 2).set([rows, hidden]);
	new Float32Array(buf, 8, 1)[0] = eps;
	return buf;
}

export function blockMatmulParams(outRows: number, inCols: number, batch: number): ArrayBuffer {
	uint("outRows", outRows, 1); uint("inCols", inCols, 8); uint("batch", batch, 1, MTP_BLOCK_SIZE);
	if (inCols % 8 !== 0) throw new RangeError(`bf16BlockMatmul inCols (${inCols}) must be divisible by 8`);
	if (batch < 1 || batch > MTP_BLOCK_SIZE) throw new RangeError(`bf16BlockMatmul batch (${batch}) must be 1..8`);
	const buf = new ArrayBuffer(16);
	new Uint32Array(buf, 0, 4).set([outRows, inCols / 8, inCols / 4, batch]);
	return buf;
}

export function qkRopeCtxParams(
	numTokens: number,
	kvHeads: number,
	startPos: number,
	ring: number,
	eps = MTP_RMS_EPS,
	ropeTheta = MTP_ROPE_THETA,
): ArrayBuffer {
	uint("numTokens", numTokens, 1); uint("kvHeads", kvHeads, 1); uint("startPos", startPos); uint("ring", ring); positive("eps", eps); positive("ropeTheta", ropeTheta);
	const buf = new ArrayBuffer(32);
	new Uint32Array(buf, 0, 4).set([numTokens, kvHeads, startPos, ring]);
	new Float32Array(buf, 16, 2).set([eps, ropeTheta]);
	return buf;
}

export function qkRopeBlockParams(
	batch: number,
	numHeads: number,
	kvHeads: number,
	startPos: number,
	eps = MTP_RMS_EPS,
	ropeTheta = MTP_ROPE_THETA,
): ArrayBuffer {
	uint("batch", batch, 1, MTP_BLOCK_SIZE); uint("numHeads", numHeads, 1); uint("kvHeads", kvHeads, 1); uint("startPos", startPos); positive("eps", eps); positive("ropeTheta", ropeTheta);
	if (numHeads % kvHeads) throw new RangeError("numHeads must be divisible by kvHeads");
	const buf = new ArrayBuffer(32);
	new Uint32Array(buf, 0, 4).set([batch, numHeads, kvHeads, startPos]);
	new Float32Array(buf, 16, 2).set([eps, ropeTheta]);
	return buf;
}

export function dflareAttnParams(
	batch: number,
	numHeads: number,
	kvHeads: number,
	ctxLen: number,
	blockStart: number,
	window: number,
	ring: number,
	numChunks = 1,
): ArrayBuffer {
	uint("batch", batch, 1, MTP_BLOCK_SIZE); uint("numHeads", numHeads, 1); uint("kvHeads", kvHeads, 1); uint("ctxLen", ctxLen); uint("blockStart", blockStart); uint("window", window); uint("ring", ring); uint("numChunks", numChunks, 1);
	if (numHeads % kvHeads) throw new RangeError("numHeads must be divisible by kvHeads");
	const buf = new ArrayBuffer(32);
	new Uint32Array(buf, 0, 8).set([batch, numHeads, kvHeads, ctxLen, blockStart, window, ring, numChunks]);
	return buf;
}

export function draftEmbedParams(anchorToken: number, hidden: number, blockSize = MTP_BLOCK_SIZE): ArrayBuffer {
	uint("anchorToken", anchorToken); uint("hidden", hidden, 1); uint("blockSize", blockSize, 1, MTP_BLOCK_SIZE);
	const buf = new ArrayBuffer(16);
	new Uint32Array(buf, 0, 3).set([anchorToken, hidden, blockSize]);
	return buf;
}

// ------------------------------------------------------------------ WGSL Shaders (All <= 8 Storage Buffers)

const BF16_HELPER_WGSL = /* wgsl */ `
fn readBf16(buf: ptr<storage, array<u32>, read>, idx: u32) -> f32 {
	let w = (*buf)[idx >> 1u];
	return select(bitcast<f32>(w << 16u), bitcast<f32>(w & 0xffff0000u), (idx & 1u) != 0u);
}
`;

/**
 * 1. mix_rmsnorm: fuses 4 target hidden taps using softmax fuse_alpha[row, 0..3] and applies BF16 RMSNorm.
 *    Targets layout: [numRows, 4, hidden] f32. Dispatched (numRows, 1, 1), @workgroup_size(128).
 *    Storage buffers: 4 (Targets, Alpha, GammaBF16, Out).
 */
export const DFLARE_MIX_RMSNORM_WGSL = /* wgsl */ `
struct MixParams { rows: u32, hidden: u32, alphaRow: u32, eps: f32 }
@group(0) @binding(0) var<uniform> p: MixParams;
@group(0) @binding(1) var<storage, read> Targets: array<f32>;
@group(0) @binding(2) var<storage, read> Alpha: array<f32>;
@group(0) @binding(3) var<storage, read> Gamma: array<u32>;
@group(0) @binding(4) var<storage, read_write> Out: array<f32>;

var<workgroup> shSum: array<f32, 128>;
${BF16_HELPER_WGSL}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let row = wg.x;
	if (row >= p.rows) { return; }
	let tid = lid.x;
	let H = p.hidden;
	let ab = p.alphaRow * 4u;
	let a0 = Alpha[ab];
	let a1 = Alpha[ab + 1u];
	let a2 = Alpha[ab + 2u];
	let a3 = Alpha[ab + 3u];
	let rBase = row * 4u * H;

	var ss = 0.0;
	for (var i = tid; i < H; i += 128u) {
		let m = a0 * Targets[rBase + i]
		      + a1 * Targets[rBase + H + i]
		      + a2 * Targets[rBase + 2u * H + i]
		      + a3 * Targets[rBase + 3u * H + i];
		ss += m * m;
	}
	shSum[tid] = ss;
	workgroupBarrier();
	for (var s = 64u; s > 0u; s >>= 1u) {
		if (tid < s) { shSum[tid] += shSum[tid + s]; }
		workgroupBarrier();
	}
	let invRms = inverseSqrt(shSum[0] / f32(H) + p.eps);
	let oBase = row * H;
	for (var i = tid; i < H; i += 128u) {
		let m = a0 * Targets[rBase + i]
		      + a1 * Targets[rBase + H + i]
		      + a2 * Targets[rBase + 2u * H + i]
		      + a3 * Targets[rBase + 3u * H + i];
		Out[oBase + i] = m * invRms * readBf16(&Gamma, i);
	}
}`;

/**
 * 2. Batched raw-BF16 RMSNorm across [rows, hidden]. Dispatched (rows, 1, 1), @workgroup_size(128).
 *    Storage buffers: 3 (X, GammaBF16, Out).
 */
export const DFLARE_RMSNORM_BLOCK_WGSL = /* wgsl */ `
struct RmsParams { rows: u32, hidden: u32, eps: f32, _pad: u32 }
@group(0) @binding(0) var<uniform> p: RmsParams;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> Gamma: array<u32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

var<workgroup> shSum: array<f32, 128>;
${BF16_HELPER_WGSL}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let row = wg.x;
	if (row >= p.rows) { return; }
	let tid = lid.x;
	let H = p.hidden;
	let base = row * H;
	var ss = 0.0;
	for (var i = tid; i < H; i += 128u) {
		let v = X[base + i];
		ss += v * v;
	}
	shSum[tid] = ss;
	workgroupBarrier();
	for (var s = 64u; s > 0u; s >>= 1u) {
		if (tid < s) { shSum[tid] += shSum[tid + s]; }
		workgroupBarrier();
	}
	let invRms = inverseSqrt(shSum[0] / f32(H) + p.eps);
	for (var i = tid; i < H; i += 128u) {
		Out[base + i] = X[base + i] * invRms * readBf16(&Gamma, i);
	}
}`;

/**
 * 3. Build 8-token draft input block: slot 0 = embed_tokens[anchorToken], slots 1..7 = mask_embed (both raw BF16).
 *    Dispatched (ceil(hidden / 64), blockSize, 1). Storage buffers: 3 (EmbedBF16, MaskBF16, Out).
 */
export const DFLARE_BUILD_EMBED_WGSL = /* wgsl */ `
struct EmbedParams { anchorToken: u32, hidden: u32, blockSize: u32, _pad: u32 }
@group(0) @binding(0) var<uniform> p: EmbedParams;
@group(0) @binding(1) var<storage, read> Embed: array<u32>;
@group(0) @binding(2) var<storage, read> MaskEmbed: array<u32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;
${BF16_HELPER_WGSL}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let h = gid.x;
	let b = gid.y;
	if (h >= p.hidden || b >= p.blockSize) { return; }
	if (b == 0u) {
		Out[h] = readBf16(&Embed, p.anchorToken * p.hidden + h);
	} else {
		Out[b * p.hidden + h] = readBf16(&MaskEmbed, h);
	}
}`;

const WG_SUM_32_WGSL = /* wgsl */ `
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

/**
 * 4. High-bandwidth raw-BF16 Block-8 Matmul: Y[b, r] = dot(W[r, :], X[b, :]) (+ Y[b, r] when addResidual=true)
 *    for b in 0..batch-1 (batch <= 8). Reads each raw BF16 weight ONCE from VRAM across all 8 block positions!
 *    Uses 4 full 32-lane subgroups/WG (~24 live regs, zero barriers) with uniform partial-subgroup workgroup
 *    fallback (or pure WebGPU 1.0 workgroup reduction when `useSubgroups === false`). Dispatched (ceil(outRows / 4), 1, 1).
 *    Storage buffers: 3 (W, X, Y).
 */
export function bf16BlockMatmulWGSL(addResidual = false, useSubgroups = true): string {
	const writeExpr = (b: number) =>
		addResidual
			? `Y[${b}u * p.outRows + outRow] = Y[${b}u * p.outRows + outRow] + s${b};`
			: `Y[${b}u * p.outRows + outRow] = s${b};`;
	const storeSg = (b: number) => {
		const guard = b === 0 ? "" : `if (p.batch > ${b}u) { `;
		const close = b === 0 ? "" : " }";
		return `\t${guard}let s${b} = subgroupAdd(a${b}); if (lane == 0u && valid) { ${writeExpr(b)} }${close}`;
	};
	const storeWg = (b: number) => {
		const guard = b === 0 ? "" : `if (p.batch > ${b}u) { `;
		const close = b === 0 ? "" : " }";
		return `\t${guard}let s${b} = wgSum32(redBase, lane, a${b}); if (lane == 0u && valid) { ${writeExpr(b)} }${close}`;
	};
	const acc = (b: number) => {
		const guard = b === 0 ? "" : `if (p.batch > ${b}u) `;
		return `\t\t${guard}{ let xb = ${b}u * p.xRowVec4 + idx * 2u; a${b} += dot(wLo, X[xb]) + dot(wHi, X[xb + 1u]); }`;
	};
	const accLoop = `	var a0 = 0.0; var a1 = 0.0; var a2 = 0.0; var a3 = 0.0;
	var a4 = 0.0; var a5 = 0.0; var a6 = 0.0; var a7 = 0.0;

	for (var idx = lane; idx < p.kVec8; idx += 32u) {
		let w = W[wBase + idx];
		let wLo = vec4<f32>(
			bitcast<f32>(w.x << 16u), bitcast<f32>(w.x & 0xffff0000u),
			bitcast<f32>(w.y << 16u), bitcast<f32>(w.y & 0xffff0000u),
		);
		let wHi = vec4<f32>(
			bitcast<f32>(w.z << 16u), bitcast<f32>(w.z & 0xffff0000u),
			bitcast<f32>(w.w << 16u), bitcast<f32>(w.w & 0xffff0000u),
		);
${[0, 1, 2, 3, 4, 5, 6, 7].map(acc).join("\n")}
	}`;
	const wgBody = `	let outRow = wgX * 4u + block;
	let valid = outRow < p.outRows;
	let r = min(outRow, p.outRows - 1u);
	let wBase = r * p.kVec8;
	let redBase = block * 32u;

${accLoop}

${[0, 1, 2, 3, 4, 5, 6, 7].map(storeWg).join("\n")}`;

	if (!useSubgroups) {
		return /* wgsl */ `struct MatmulParams { outRows: u32, kVec8: u32, xRowVec4: u32, batch: u32 }
@group(0) @binding(0) var<uniform> p: MatmulParams;
@group(0) @binding(1) var<storage, read> W: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;

var<workgroup> shRed: array<f32, 128>;
${WG_SUM_32_WGSL}

@compute @workgroup_size(32, 4, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let wgX = wg.x;
	let lane = lid.x;
	let block = lid.y;
${wgBody}
}`;
	}

	return /* wgsl */ `enable subgroups;
requires subgroup_id;
struct MatmulParams { outRows: u32, kVec8: u32, xRowVec4: u32, batch: u32 }
@group(0) @binding(0) var<uniform> p: MatmulParams;
@group(0) @binding(1) var<storage, read> W: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;

var<workgroup> shRed: array<f32, 128>;
${WG_SUM_32_WGSL}

fn run_bf16_block_matmul_wg(wgX: u32, lane: u32, block: u32) {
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
		run_bf16_block_matmul_wg(wg.x, lid.x, lid.y);
		return;
	}
	let lane = sgLane;
	let block = sgId;
	let outRow = wg.x * 4u + block;
	let valid = outRow < p.outRows;
	let r = min(outRow, p.outRows - 1u);
	let wBase = r * p.kVec8;

${accLoop}

${[0, 1, 2, 3, 4, 5, 6, 7].map(storeSg).join("\n")}
}`;
}

/**
 * 5. Context KV write (write_target_hidden_kv): applies per-head BF16 k_norm_ctx [128] + FP64-exact NeoX RoPE
 *    from CosSin [numTokens, 64] to K_ctx and packs (K_ctx, V_ctx) as f16 into layer KV cache (linear or ring).
 *    Dispatched (kvHeads, numTokens, 1), @workgroup_size(64).
 *    Storage buffers: 6 (KIn, VIn, KNormBF16, CosSin, KCacheF16, VCacheF16).
 */
export const DFLARE_WRITE_CTX_KV_WGSL = /* wgsl */ `
struct CtxKvParams { numTokens: u32, kvHeads: u32, startPos: u32, ring: u32, eps: f32, ropeTheta: f32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<uniform> p: CtxKvParams;
@group(0) @binding(1) var<storage, read> KIn: array<f32>;
@group(0) @binding(2) var<storage, read> VIn: array<f32>;
@group(0) @binding(3) var<storage, read> KNorm: array<u32>;
@group(0) @binding(4) var<storage, read> CosSin: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> KCache: array<u32>;
@group(0) @binding(6) var<storage, read_write> VCache: array<u32>;

var<workgroup> shSum: array<f32, 64>;
var<workgroup> shK: array<f32, 128>;
${BF16_HELPER_WGSL}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let h = wg.x;
	let t = wg.y;
	if (h >= p.kvHeads || t >= p.numTokens) { return; }
	let i = lid.x;
	let inBase = (t * p.kvHeads + h) * 128u;
	let k0 = KIn[inBase + i];
	let k1 = KIn[inBase + 64u + i];
	shSum[i] = k0 * k0 + k1 * k1;
	workgroupBarrier();
	for (var s = 32u; s > 0u; s >>= 1u) {
		if (i < s) { shSum[i] += shSum[i + s]; }
		workgroupBarrier();
	}
	let invRms = inverseSqrt(shSum[0] / 128.0 + p.eps);
	let kn0 = k0 * invRms * readBf16(&KNorm, i);
	let kn1 = k1 * invRms * readBf16(&KNorm, 64u + i);

	let cs = CosSin[t * 64u + i];
	shK[i] = kn0 * cs.x - kn1 * cs.y;
	shK[64u + i] = kn1 * cs.x + kn0 * cs.y;
	workgroupBarrier();

	let pos = p.startPos + t;
	let slot = select(pos, pos % p.ring, p.ring > 0u);
	let outWordBase = (slot * p.kvHeads + h) * 64u;
	KCache[outWordBase + i] = pack2x16float(vec2<f32>(shK[2u * i], shK[2u * i + 1u]));
	VCache[outWordBase + i] = pack2x16float(vec2<f32>(VIn[inBase + 2u * i], VIn[inBase + 2u * i + 1u]));
}`;

export const DFLARE_WRITE_CTX_KV_Q4_WGSL = DFLARE_WRITE_CTX_KV_WGSL
	.replace(
		"var<workgroup> shK: array<f32, 128>;",
		`var<workgroup> shK: array<f32, 128>;
var<workgroup> shV: array<f32, 128>;
var<workgroup> shMin: array<f32, 128>;
var<workgroup> shMax: array<f32, 128>;

fn q4CtxCode(v: f32, lo: f32, span: f32) -> u32 {
	if (span <= 0.0) { return 0u; }
	return u32(round(clamp((v - lo) / span, 0.0, 1.0) * 15.0));
}`,
	)
	.replace(
		`	shK[64u + i] = kn1 * cs.x + kn0 * cs.y;
	workgroupBarrier();

	let pos = p.startPos + t;
	let slot = select(pos, pos % p.ring, p.ring > 0u);
	let outWordBase = (slot * p.kvHeads + h) * 64u;
	KCache[outWordBase + i] = pack2x16float(vec2<f32>(shK[2u * i], shK[2u * i + 1u]));
	VCache[outWordBase + i] = pack2x16float(vec2<f32>(VIn[inBase + 2u * i], VIn[inBase + 2u * i + 1u]));`,
		`	shK[64u + i] = kn1 * cs.x + kn0 * cs.y;
	shV[i] = VIn[inBase + i];
	shV[64u + i] = VIn[inBase + 64u + i];
	workgroupBarrier();

	let pos = p.startPos + t;
	let slot = select(pos, pos % p.ring, p.ring > 0u);
	let outWordBase = (slot * p.kvHeads + h) * 18u;
	shMin[i] = shK[i];
	shMin[64u + i] = shK[64u + i];
	shMax[i] = shK[i];
	shMax[64u + i] = shK[64u + i];
	workgroupBarrier();
	for (var s = 32u; s > 0u; s >>= 1u) {
		if (i < s) {
			shMin[i] = min(shMin[i], shMin[i + s]);
			shMin[64u + i] = min(shMin[64u + i], shMin[64u + i + s]);
			shMax[i] = max(shMax[i], shMax[i + s]);
			shMax[64u + i] = max(shMax[64u + i], shMax[64u + i + s]);
		}
		workgroupBarrier();
	}
	if (i < 16u) {
		let g = i >> 3u;
		let w = i & 7u;
		let lo = shMin[g * 64u];
		let scaleLo = pack2x16float(vec2<f32>(shMax[g * 64u] - lo, lo));
		let ml = unpack2x16float(scaleLo);
		var word = 0u;
		for (var b = 0u; b < 4u; b++) {
			let a = q4CtxCode(shK[g * 64u + w * 8u + b], ml.y, ml.x);
			let c = q4CtxCode(shK[g * 64u + w * 8u + b + 4u], ml.y, ml.x);
			word |= (a | (c << 4u)) << (b * 8u);
		}
		KCache[outWordBase + g * 8u + w] = word;
		if (w == 0u) { KCache[outWordBase + 16u + g] = scaleLo; }
	}
	workgroupBarrier();
	shMin[i] = shV[i];
	shMin[64u + i] = shV[64u + i];
	shMax[i] = shV[i];
	shMax[64u + i] = shV[64u + i];
	workgroupBarrier();
	for (var s = 32u; s > 0u; s >>= 1u) {
		if (i < s) {
			shMin[i] = min(shMin[i], shMin[i + s]);
			shMin[64u + i] = min(shMin[64u + i], shMin[64u + i + s]);
			shMax[i] = max(shMax[i], shMax[i + s]);
			shMax[64u + i] = max(shMax[64u + i], shMax[64u + i + s]);
		}
		workgroupBarrier();
	}
	if (i < 16u) {
		let g = i >> 3u;
		let w = i & 7u;
		let lo = shMin[g * 64u];
		let scaleLo = pack2x16float(vec2<f32>(shMax[g * 64u] - lo, lo));
		let ml = unpack2x16float(scaleLo);
		var word = 0u;
		for (var b = 0u; b < 4u; b++) {
			let a = q4CtxCode(shV[g * 64u + w * 8u + b], ml.y, ml.x);
			let c = q4CtxCode(shV[g * 64u + w * 8u + b + 4u], ml.y, ml.x);
			word |= (a | (c << 4u)) << (b * 8u);
		}
		VCache[outWordBase + g * 8u + w] = word;
		if (w == 0u) { VCache[outWordBase + 16u + g] = scaleLo; }
	}`,
	);

const LOAD_F16X4_WGSL = /* wgsl */ `
fn loadF16x4(w: vec2<u32>) -> vec4<f32> {
	return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y));
}`;

const Q4_KV_READER_WGSL = /* wgsl */ `
fn loadQ4x4(buf: ptr<storage, array<u32>, read>, rowBase: u32, lane: u32) -> vec4<f32> {
	let g = lane >> 4u;
	let local = lane & 15u;
	let word = (*buf)[rowBase + g * 8u + (local >> 1u)];
	let shift = (lane & 1u) * 4u;
	let codes = (vec4<u32>(word) >> vec4<u32>(shift, shift + 8u, shift + 16u, shift + 24u)) & vec4<u32>(15u);
	let ml = unpack2x16float((*buf)[rowBase + 16u + g]);
	return vec4<f32>(codes) * (ml.x / 15.0) + vec4<f32>(ml.y);
}`;

/**
 * 6. In-place per-head QK-RMSNorm + FP64-exact NeoX RoPE from CosSin [batch, 64] for the 8-token draft block.
 *    Dispatched (numHeads + kvHeads, batch, 1), @workgroup_size(64).
 *    Storage buffers: 5 (QBuf, KBuf, QNormBF16, KNormBF16, CosSin).
 */
export const DFLARE_BLOCK_QK_ROPE_WGSL = /* wgsl */ `
struct QkRopeParams { batch: u32, numHeads: u32, kvHeads: u32, startPos: u32, eps: f32, ropeTheta: f32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<uniform> p: QkRopeParams;
@group(0) @binding(1) var<storage, read_write> QBuf: array<f32>;
@group(0) @binding(2) var<storage, read_write> KBuf: array<f32>;
@group(0) @binding(3) var<storage, read> QNorm: array<u32>;
@group(0) @binding(4) var<storage, read> KNorm: array<u32>;
@group(0) @binding(5) var<storage, read> CosSin: array<vec2<f32>>;

var<workgroup> shSum: array<f32, 64>;
${BF16_HELPER_WGSL}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let headIdx = wg.x;
	let b = wg.y;
	if (b >= p.batch || headIdx >= p.numHeads + p.kvHeads) { return; }
	let i = lid.x;
	let isQ = headIdx < p.numHeads;
	let h = select(headIdx - p.numHeads, headIdx, isQ);
	let base = select((b * p.kvHeads + h) * 128u, (b * p.numHeads + h) * 128u, isQ);

	let v0 = select(KBuf[base + i], QBuf[base + i], isQ);
	let v1 = select(KBuf[base + 64u + i], QBuf[base + 64u + i], isQ);
	shSum[i] = v0 * v0 + v1 * v1;
	workgroupBarrier();
	for (var s = 32u; s > 0u; s >>= 1u) {
		if (i < s) { shSum[i] += shSum[i + s]; }
		workgroupBarrier();
	}
	let invRms = inverseSqrt(shSum[0] / 128.0 + p.eps);
	let g0 = select(readBf16(&KNorm, i), readBf16(&QNorm, i), isQ);
	let g1 = select(readBf16(&KNorm, 64u + i), readBf16(&QNorm, 64u + i), isQ);
	let n0 = v0 * invRms * g0;
	let n1 = v1 * invRms * g1;

	let cs = CosSin[b * 64u + i];
	let r0 = n0 * cs.x - n1 * cs.y;
	let r1 = n1 * cs.x + n0 * cs.y;

	if (isQ) {
		QBuf[base + i] = r0;
		QBuf[base + 64u + i] = r1;
	} else {
		KBuf[base + i] = r0;
		KBuf[base + 64u + i] = r1;
	}
}`;

/**
 * 7a. Split-K DFlare bidirectional block-8 + cached context-KV Flash-Decoding partial pass (CHUNK = 256).
 *     Dispatched (numHeads, batch, numChunks), @workgroup_size(32, 1, 1).
 *     Chunk c processes 256 context KV entries; the final chunk (c == numChunks - 1) also attends
 *     bidirectionally over all batch draft block tokens.
 *     Storage buffers: 7 (QBlk, KBlk, VBlk, KCtx, VCtx, PartOut, PartLse) <= 8.
 */
export function dflareBlockAttnPartialWGSL(format: DFlareContextKvFormat = "f16", useSubgroups = true): string {
	const isQ4 = format === "q4";
	const ctxType = isQ4 ? "array<u32>" : "array<vec2<u32>>";
	const ctxReader = isQ4 ? Q4_KV_READER_WGSL.trim() : LOAD_F16X4_WGSL.trim();
	const loadCtx = isQ4
		? `let at = (slot * p.kvHeads + kvH) * ${DFLARE_Q4_KV_WORDS_PER_ROW}u;
		let kv = loadQ4x4(&KCtx, at, lane);
		let vv = loadQ4x4(&VCtx, at, lane);`
		: `let at = (slot * p.kvHeads + kvH) * 32u + lane;
		let kv = loadF16x4(KCtx[at]);
		let vv = loadF16x4(VCtx[at]);`;
	const reduceDot = useSubgroups
		? `var s: f32;
		if (fullSubgroups) {
			s = subgroupAdd(dot(q, kv));
		} else {
			s = wgSum32(0u, lane, dot(q, kv));
		}`
		: `let s = wgSum32(0u, lane, dot(q, kv));`;
	const header = useSubgroups ? "enable subgroups;\nrequires subgroup_id;\n" : "";
	const sgParams = useSubgroups ? ", @builtin(subgroup_size) sgSize: u32, @builtin(num_subgroups) sgCount: u32" : "";
	const fullCheck = useSubgroups ? "\n\tlet fullSubgroups = sgSize == 32u && sgCount == 1u;" : "";

	return /* wgsl */ `${header}const LOG2E: f32 = 1.4426950408889634;
const SCALE: f32 = 0.08838834764831845;
struct AttnParams { batch: u32, numHeads: u32, kvHeads: u32, ctxLen: u32, blockStart: u32, window: u32, ring: u32, numChunks: u32 }
@group(0) @binding(0) var<uniform> p: AttnParams;
@group(0) @binding(1) var<storage, read> QBlk: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> KBlk: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> VBlk: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> KCtx: ${ctxType};
@group(0) @binding(5) var<storage, read> VCtx: ${ctxType};
@group(0) @binding(6) var<storage, read_write> PartOut: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> PartLse: array<vec2<f32>>;

var<workgroup> shRed: array<f32, 32>;
${WG_SUM_32_WGSL}

${ctxReader}

@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${sgParams}) {
	let h = wg.x;
	let b = wg.y;
	let c = wg.z;
	let lane = lid.x;
	if (h >= p.numHeads || b >= p.batch || c >= p.numChunks) { return; }${fullCheck}
	let group = p.numHeads / p.kvHeads;
	let kvH = h / group;

	let qRow = b * p.numHeads + h;
	let q = QBlk[qRow * 32u + lane] * (SCALE * LOG2E);

	var m = -1e30;
	var l = 0.0;
	var o = vec4<f32>(0.0);

	let ctxStart = select(0u, select(0u, p.blockStart - p.window, p.blockStart > p.window), p.window > 0u);
	let posLo = ctxStart + c * ${MTP_ATTN_CHUNK}u;
	let posHi = min(p.ctxLen, posLo + ${MTP_ATTN_CHUNK}u);
	for (var pos = posLo; pos < posHi; pos++) {
		let slot = select(pos, pos % p.ring, p.ring > 0u);
		${loadCtx}
		${reduceDot}
		let mNew = max(m, s);
		let corr = exp2(m - mNew);
		let e = exp2(s - mNew);
		l = l * corr + e;
		o = o * corr + e * vv;
		m = mNew;
	}

	if (c == p.numChunks - 1u) {
		for (var j = 0u; j < p.batch; j++) {
			let at = (j * p.kvHeads + kvH) * 32u + lane;
			let kv = KBlk[at];
			let vv = VBlk[at];
			${reduceDot}
			let mNew = max(m, s);
			let corr = exp2(m - mNew);
			let e = exp2(s - mNew);
			l = l * corr + e;
			o = o * corr + e * vv;
			m = mNew;
		}
	}

	let partIdx = qRow * p.numChunks + c;
	PartOut[partIdx * 32u + lane] = o;
	if (lane == 0u) {
		PartLse[partIdx] = vec2<f32>(m, l);
	}
}`;
}

export const DFLARE_BLOCK_ATTN_PARTIAL_WGSL = dflareBlockAttnPartialWGSL("f16", true);
export const DFLARE_BLOCK_ATTN_PARTIAL_Q4_WGSL = dflareBlockAttnPartialWGSL("q4", true);

/**
 * 7b. Split-K combine pass reducing numChunks partial softmax states into Out[b, h, 128].
 *     Dispatched (numHeads, batch, 1), @workgroup_size(32, 1, 1). Storage buffers: 3.
 */
export const DFLARE_BLOCK_ATTN_COMBINE_WGSL = /* wgsl */ `
struct AttnParams { batch: u32, numHeads: u32, kvHeads: u32, ctxLen: u32, blockStart: u32, window: u32, ring: u32, numChunks: u32 }
@group(0) @binding(0) var<uniform> p: AttnParams;
@group(0) @binding(1) var<storage, read> PartOut: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> PartLse: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> Out: array<vec4<f32>>;

@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let h = wg.x;
	let b = wg.y;
	let lane = lid.x;
	if (h >= p.numHeads || b >= p.batch) { return; }
	let qRow = b * p.numHeads + h;
	let base = qRow * p.numChunks;

	var m = -1e30;
	for (var c = 0u; c < p.numChunks; c++) {
		let ml = PartLse[base + c];
		if (ml.y > 0.0) { m = max(m, ml.x); }
	}
	var l = 0.0;
	var o = vec4<f32>(0.0);
	for (var c = 0u; c < p.numChunks; c++) {
		let ml = PartLse[base + c];
		if (ml.y > 0.0) {
			let w = exp2(ml.x - m);
			l += ml.y * w;
			o += PartOut[(base + c) * 32u + lane] * w;
		}
	}
	Out[qRow * 32u + lane] = o / l;
}`;

/**
 * 7d. Grouped split-K partial for the block attention: one workgroup per (kv head, chunk) holding one subgroup per
 *     block position (`batch` <= 8 subgroups of exactly 32 lanes), each covering the `group` query heads that share
 *     the kv head. Each subgroup loads a context K/V row once and reuses it across its query heads. For a given
 *     (kv head, row), that is `batch` shader loads per lane instead of `group * batch` in 7a. Chunks split the
 *     context evenly: chunk length is
 *     ceil(totalCtx / numChunks), so the host can pick finer chunks than `MTP_ATTN_CHUNK` within the same partial
 *     buffers. Writes the same PartOut/PartLse layout as 7a, so 7b combines it unchanged. The last chunk also folds in
 *     the block's own keys. Dispatched (kvHeads, 1, numChunks), @workgroup_size(32 * batchCap). Needs subgroups of
 *     exactly 32 lanes and the `subgroup_id` language feature. Storage buffers: 7 (as 7a).
 */
export function dflareBlockAttnGroupedPartialWGSL(
	group: number,
	batchCap: number = MTP_BLOCK_SIZE,
	format: DFlareContextKvFormat = "f16",
	useSubgroups = true,
): string {
	uint("group", group, 1, 8);
	uint("batchCap", batchCap, 1, 8);
	const isQ4 = format === "q4";
	const ctxType = isQ4 ? "array<u32>" : "array<vec2<u32>>";
	const ctxReader = isQ4 ? Q4_KV_READER_WGSL.trim() : LOAD_F16X4_WGSL.trim();
	const loadCtx = isQ4
		? `let at = (slot * p.kvHeads + kvH) * ${DFLARE_Q4_KV_WORDS_PER_ROW}u;
		let kv = loadQ4x4(&KCtx, at, lane);
		let vv = loadQ4x4(&VCtx, at, lane);`
		: `let at = (slot * p.kvHeads + kvH) * 32u + lane;
		let kv = loadF16x4(KCtx[at]);
		let vv = loadF16x4(VCtx[at]);`;
	const wgFn = `fn run_grouped_partial_wg(wg: vec3<u32>, li: u32) {
	let kvH = wg.x;
	let c = wg.z;
	let b = li >> 5u;
	let lane = li & 31u;
	let redBase = b * 32u;
	let live = b < p.batch;
	let bq = min(b, p.batch - 1u);

	var q: array<vec4<f32>, GROUP>;
	var m: array<f32, GROUP>;
	var l: array<f32, GROUP>;
	var o: array<vec4<f32>, GROUP>;
	for (var g = 0u; g < GROUP; g++) {
		q[g] = QBlk[(bq * p.numHeads + kvH * GROUP + g) * 32u + lane] * (SCALE * LOG2E);
		m[g] = -1e30;
		l[g] = 0.0;
		o[g] = vec4<f32>(0.0);
	}

	let ctxStart = select(0u, select(0u, p.blockStart - p.window, p.blockStart > p.window), p.window > 0u);
	let total = select(0u, p.ctxLen - ctxStart, p.ctxLen > ctxStart);
	let span = (total + p.numChunks - 1u) / p.numChunks;
	let posLo = ctxStart + c * span;
	let posHi = min(p.ctxLen, posLo + span);
	for (var pos = posLo; pos < posHi; pos++) {
		let slot = select(pos, pos % p.ring, p.ring > 0u);
		${loadCtx}
		for (var g = 0u; g < GROUP; g++) {
			let s = wgSum32(redBase, lane, dot(q[g], kv));
			let mNew = max(m[g], s);
			let corr = exp2(m[g] - mNew);
			let e = exp2(s - mNew);
			l[g] = l[g] * corr + e;
			o[g] = o[g] * corr + e * vv;
			m[g] = mNew;
		}
	}

	if (c == p.numChunks - 1u) {
		for (var j = 0u; j < p.batch; j++) {
			let at = (j * p.kvHeads + kvH) * 32u + lane;
			let kv = KBlk[at];
			let vv = VBlk[at];
			for (var g = 0u; g < GROUP; g++) {
				let s = wgSum32(redBase, lane, dot(q[g], kv));
				let mNew = max(m[g], s);
				let corr = exp2(m[g] - mNew);
				let e = exp2(s - mNew);
				l[g] = l[g] * corr + e;
				o[g] = o[g] * corr + e * vv;
				m[g] = mNew;
			}
		}
	}

	if (live) {
		for (var g = 0u; g < GROUP; g++) {
			let partIdx = (b * p.numHeads + kvH * GROUP + g) * p.numChunks + c;
			PartOut[partIdx * 32u + lane] = o[g];
			if (lane == 0u) {
				PartLse[partIdx] = vec2<f32>(m[g], l[g]);
			}
		}
	}
}`;

	if (!useSubgroups) {
		return /* wgsl */ `const LOG2E: f32 = 1.4426950408889634;
const SCALE: f32 = 0.08838834764831845;
const GROUP: u32 = ${group}u;
struct AttnParams { batch: u32, numHeads: u32, kvHeads: u32, ctxLen: u32, blockStart: u32, window: u32, ring: u32, numChunks: u32 }
@group(0) @binding(0) var<uniform> p: AttnParams;
@group(0) @binding(1) var<storage, read> QBlk: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> KBlk: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> VBlk: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> KCtx: ${ctxType};
@group(0) @binding(5) var<storage, read> VCtx: ${ctxType};
@group(0) @binding(6) var<storage, read_write> PartOut: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> PartLse: array<vec2<f32>>;

var<workgroup> shRed: array<f32, ${32 * batchCap}>;
${WG_SUM_32_WGSL}

${ctxReader}

${wgFn}

@compute @workgroup_size(${32 * batchCap}, 1, 1)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_index) li: u32,
) {
	if (wg.x >= p.kvHeads || wg.z >= p.numChunks || p.batch == 0u || p.numHeads != p.kvHeads * GROUP) { return; }
	run_grouped_partial_wg(wg, li);
}`;
	}

	return /* wgsl */ `enable subgroups;
requires subgroup_id;
const LOG2E: f32 = 1.4426950408889634;
const SCALE: f32 = 0.08838834764831845;
const GROUP: u32 = ${group}u;
struct AttnParams { batch: u32, numHeads: u32, kvHeads: u32, ctxLen: u32, blockStart: u32, window: u32, ring: u32, numChunks: u32 }
@group(0) @binding(0) var<uniform> p: AttnParams;
@group(0) @binding(1) var<storage, read> QBlk: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> KBlk: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> VBlk: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> KCtx: ${ctxType};
@group(0) @binding(5) var<storage, read> VCtx: ${ctxType};
@group(0) @binding(6) var<storage, read_write> PartOut: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> PartLse: array<vec2<f32>>;

var<workgroup> shRed: array<f32, ${32 * batchCap}>;
${WG_SUM_32_WGSL}

${ctxReader}

${wgFn}

@compute @workgroup_size(${32 * batchCap}, 1, 1)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_index) li: u32,
	@builtin(subgroup_id) sg: u32,
	@builtin(subgroup_invocation_id) lane: u32,
	@builtin(subgroup_size) sgSize: u32,
	@builtin(num_subgroups) sgCount: u32,
) {
	let kvH = wg.x;
	let c = wg.z;
	if (kvH >= p.kvHeads || c >= p.numChunks || p.batch == 0u || p.numHeads != p.kvHeads * GROUP) { return; }
	if (sgSize != 32u || sgCount != ${batchCap}u) {
		run_grouped_partial_wg(wg, li);
		return;
	}
	let b = sg;
	// Whole subgroups exit together; no workgroup barriers follow.
	if (b >= p.batch) { return; }

	var q: array<vec4<f32>, GROUP>;
	var m: array<f32, GROUP>;
	var l: array<f32, GROUP>;
	var o: array<vec4<f32>, GROUP>;
	for (var g = 0u; g < GROUP; g++) {
		q[g] = QBlk[(b * p.numHeads + kvH * GROUP + g) * 32u + lane] * (SCALE * LOG2E);
		m[g] = -1e30;
		l[g] = 0.0;
		o[g] = vec4<f32>(0.0);
	}

	let ctxStart = select(0u, select(0u, p.blockStart - p.window, p.blockStart > p.window), p.window > 0u);
	let total = select(0u, p.ctxLen - ctxStart, p.ctxLen > ctxStart);
	let span = (total + p.numChunks - 1u) / p.numChunks;
	let posLo = ctxStart + c * span;
	let posHi = min(p.ctxLen, posLo + span);
	for (var pos = posLo; pos < posHi; pos++) {
		let slot = select(pos, pos % p.ring, p.ring > 0u);
		${loadCtx}
		for (var g = 0u; g < GROUP; g++) {
			let s = subgroupAdd(dot(q[g], kv));
			let mNew = max(m[g], s);
			let corr = exp2(m[g] - mNew);
			let e = exp2(s - mNew);
			l[g] = l[g] * corr + e;
			o[g] = o[g] * corr + e * vv;
			m[g] = mNew;
		}
	}

	if (c == p.numChunks - 1u) {
		for (var j = 0u; j < p.batch; j++) {
			let at = (j * p.kvHeads + kvH) * 32u + lane;
			let kv = KBlk[at];
			let vv = VBlk[at];
			for (var g = 0u; g < GROUP; g++) {
				let s = subgroupAdd(dot(q[g], kv));
				let mNew = max(m[g], s);
				let corr = exp2(m[g] - mNew);
				let e = exp2(s - mNew);
				l[g] = l[g] * corr + e;
				o[g] = o[g] * corr + e * vv;
				m[g] = mNew;
			}
		}
	}

	for (var g = 0u; g < GROUP; g++) {
		let partIdx = (b * p.numHeads + kvH * GROUP + g) * p.numChunks + c;
		PartOut[partIdx * 32u + lane] = o[g];
		if (lane == 0u) {
			PartLse[partIdx] = vec2<f32>(m[g], l[g]);
		}
	}
}`;
}

/** Context positions staged per tile by the tiled grouped partial (7e); K + V tiles fill 16 KiB of workgroup memory. */
export const DFLARE_GROUPED_ATTN_TILE = 32;

/**
 * 7e. Tiled grouped split-K partial: same dispatch, bindings, chunk split and output as 7d, and the same arithmetic in
 *     the same order per (block position, query head), so its partials are bit-identical. The difference: 7d has each
 *     of the `batch` subgroups load every context K/V row on its own, so at long context (rows no longer cached) DRAM
 *     traffic is `batch` times the K/V bytes. Here the whole workgroup first copies one format-selected tile of rows
 *     into workgroup memory (each row read once), then every subgroup reads them from there. Subgroups past `batch`
 *     only help with the copies, so all invocations reach the barriers. Uses 16 KiB of workgroup memory (the WebGPU
 *     default limit) with zero extra var<workgroup>: the partial-subgroup / non-subgroup workgroup fallback stages
 *     half-tiles in the lower half of kTile/vTile and reduces dots in the disjoint upper half of kTile. Storage buffers: 7.
 */
export function dflareBlockAttnGroupedTiledPartialWGSL(
	group: number,
	batchCap: number = MTP_BLOCK_SIZE,
	format: DFlareContextKvFormat = "f16",
	useSubgroups = true,
): string {
	uint("group", group, 1, 8);
	uint("batchCap", batchCap, 1, 8);
	const isQ4 = format === "q4";
	const tile = isQ4 ? DFLARE_Q4_GROUPED_ATTN_TILE : DFLARE_GROUPED_ATTN_TILE;
	const tileFb = tile >> 1;
	const scratchBase = tileFb * 32;
	const ctxType = isQ4 ? "array<u32>" : "array<vec2<u32>>";
	const tileElem = isQ4 ? "vec4<f32>" : "vec2<u32>";
	const ctxReader = isQ4 ? Q4_KV_READER_WGSL.trim() : LOAD_F16X4_WGSL.trim();
	const stageTile = isQ4
		? `let at = (slot * p.kvHeads + kvH) * ${DFLARE_Q4_KV_WORDS_PER_ROW}u;
			kTile[i] = loadQ4x4(&KCtx, at, i % 32u);
			vTile[i] = loadQ4x4(&VCtx, at, i % 32u);`
		: `let at = (slot * p.kvHeads + kvH) * 32u + (i % 32u);
			kTile[i] = KCtx[at];
			vTile[i] = VCtx[at];`;
	const readTile = isQ4
		? `let kv = kTile[j * 32u + lane];
				let vv = vTile[j * 32u + lane];`
		: `let kv = loadF16x4(kTile[j * 32u + lane]);
				let vv = loadF16x4(vTile[j * 32u + lane]);`;
	const wgSumTileFn = isQ4
		? `fn wgSum32Tile(base: u32, lane: u32, val: f32) -> f32 {
	let idx = ${scratchBase}u + base + lane;
	kTile[idx].x = val;
	workgroupBarrier();
	if (lane < 16u) { kTile[idx].x += kTile[idx + 16u].x; }
	workgroupBarrier();
	if (lane < 8u) { kTile[idx].x += kTile[idx + 8u].x; }
	workgroupBarrier();
	if (lane < 4u) { kTile[idx].x += kTile[idx + 4u].x; }
	workgroupBarrier();
	if (lane < 2u) { kTile[idx].x += kTile[idx + 2u].x; }
	workgroupBarrier();
	if (lane == 0u) { kTile[${scratchBase}u + base].x += kTile[${scratchBase}u + base + 1u].x; }
	workgroupBarrier();
	let total = kTile[${scratchBase}u + base].x;
	workgroupBarrier();
	return total;
}`
		: `fn wgSum32Tile(base: u32, lane: u32, val: f32) -> f32 {
	let idx = ${scratchBase}u + base + lane;
	kTile[idx].x = bitcast<u32>(val);
	workgroupBarrier();
	if (lane < 16u) { kTile[idx].x = bitcast<u32>(bitcast<f32>(kTile[idx].x) + bitcast<f32>(kTile[idx + 16u].x)); }
	workgroupBarrier();
	if (lane < 8u) { kTile[idx].x = bitcast<u32>(bitcast<f32>(kTile[idx].x) + bitcast<f32>(kTile[idx + 8u].x)); }
	workgroupBarrier();
	if (lane < 4u) { kTile[idx].x = bitcast<u32>(bitcast<f32>(kTile[idx].x) + bitcast<f32>(kTile[idx + 4u].x)); }
	workgroupBarrier();
	if (lane < 2u) { kTile[idx].x = bitcast<u32>(bitcast<f32>(kTile[idx].x) + bitcast<f32>(kTile[idx + 2u].x)); }
	workgroupBarrier();
	if (lane == 0u) { kTile[${scratchBase}u + base].x = bitcast<u32>(bitcast<f32>(kTile[${scratchBase}u + base].x) + bitcast<f32>(kTile[${scratchBase}u + base + 1u].x)); }
	workgroupBarrier();
	let total = bitcast<f32>(kTile[${scratchBase}u + base].x);
	workgroupBarrier();
	return total;
}`;
	const wgTiledFn = `fn run_grouped_tiled_wg(wg: vec3<u32>, li: u32) {
	let kvH = wg.x;
	let c = wg.z;
	let b = li >> 5u;
	let lane = li & 31u;
	let redBase = b * 32u;
	let live = b < p.batch;
	let bq = min(b, p.batch - 1u);

	var q: array<vec4<f32>, GROUP>;
	var m: array<f32, GROUP>;
	var l: array<f32, GROUP>;
	var o: array<vec4<f32>, GROUP>;
	for (var g = 0u; g < GROUP; g++) {
		q[g] = QBlk[(bq * p.numHeads + kvH * GROUP + g) * 32u + lane] * (SCALE * LOG2E);
		m[g] = -1e30;
		l[g] = 0.0;
		o[g] = vec4<f32>(0.0);
	}

	let ctxStart = select(0u, select(0u, p.blockStart - p.window, p.blockStart > p.window), p.window > 0u);
	let total = select(0u, p.ctxLen - ctxStart, p.ctxLen > ctxStart);
	let span = (total + p.numChunks - 1u) / p.numChunks;
	let posLo = ctxStart + c * span;
	let posHi = min(p.ctxLen, posLo + span);
	for (var t0 = posLo; t0 < posHi; t0 += TILE_FB) {
		let n = min(TILE_FB, posHi - t0);
		for (var i = li; i < n * 32u; i += THREADS) {
			let pos = t0 + i / 32u;
			let slot = select(pos, pos % p.ring, p.ring > 0u);
			${stageTile}
		}
		workgroupBarrier();
		for (var j = 0u; j < n; j++) {
			${readTile}
			for (var g = 0u; g < GROUP; g++) {
				let s = wgSum32Tile(redBase, lane, dot(q[g], kv));
				let mNew = max(m[g], s);
				let corr = exp2(m[g] - mNew);
				let e = exp2(s - mNew);
				l[g] = l[g] * corr + e;
				o[g] = o[g] * corr + e * vv;
				m[g] = mNew;
			}
		}
		workgroupBarrier();
	}

	if (c == p.numChunks - 1u) {
		for (var j = 0u; j < p.batch; j++) {
			let at = (j * p.kvHeads + kvH) * 32u + lane;
			let kv = KBlk[at];
			let vv = VBlk[at];
			for (var g = 0u; g < GROUP; g++) {
				let s = wgSum32Tile(redBase, lane, dot(q[g], kv));
				let mNew = max(m[g], s);
				let corr = exp2(m[g] - mNew);
				let e = exp2(s - mNew);
				l[g] = l[g] * corr + e;
				o[g] = o[g] * corr + e * vv;
				m[g] = mNew;
			}
		}
	}

	if (live) {
		for (var g = 0u; g < GROUP; g++) {
			let partIdx = (b * p.numHeads + kvH * GROUP + g) * p.numChunks + c;
			PartOut[partIdx * 32u + lane] = o[g];
			if (lane == 0u) {
				PartLse[partIdx] = vec2<f32>(m[g], l[g]);
			}
		}
	}
}`;

	if (!useSubgroups) {
		return /* wgsl */ `const LOG2E: f32 = 1.4426950408889634;
const SCALE: f32 = 0.08838834764831845;
const GROUP: u32 = ${group}u;
const TILE_FB: u32 = ${tileFb}u;
const THREADS: u32 = ${32 * batchCap}u;
struct AttnParams { batch: u32, numHeads: u32, kvHeads: u32, ctxLen: u32, blockStart: u32, window: u32, ring: u32, numChunks: u32 }
@group(0) @binding(0) var<uniform> p: AttnParams;
@group(0) @binding(1) var<storage, read> QBlk: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> KBlk: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> VBlk: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> KCtx: ${ctxType};
@group(0) @binding(5) var<storage, read> VCtx: ${ctxType};
@group(0) @binding(6) var<storage, read_write> PartOut: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> PartLse: array<vec2<f32>>;

var<workgroup> kTile: array<${tileElem}, ${tile * 32}>;
var<workgroup> vTile: array<${tileElem}, ${tile * 32}>;

${ctxReader}

${wgSumTileFn}

${wgTiledFn}

@compute @workgroup_size(${32 * batchCap}, 1, 1)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_index) li: u32,
) {
	if (wg.x >= p.kvHeads || wg.z >= p.numChunks || p.batch == 0u || p.numHeads != p.kvHeads * GROUP) { return; }
	run_grouped_tiled_wg(wg, li);
}`;
	}

	return /* wgsl */ `enable subgroups;
requires subgroup_id;
const LOG2E: f32 = 1.4426950408889634;
const SCALE: f32 = 0.08838834764831845;
const GROUP: u32 = ${group}u;
const TILE: u32 = ${tile}u;
const TILE_FB: u32 = ${tileFb}u;
const THREADS: u32 = ${32 * batchCap}u;
struct AttnParams { batch: u32, numHeads: u32, kvHeads: u32, ctxLen: u32, blockStart: u32, window: u32, ring: u32, numChunks: u32 }
@group(0) @binding(0) var<uniform> p: AttnParams;
@group(0) @binding(1) var<storage, read> QBlk: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> KBlk: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> VBlk: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> KCtx: ${ctxType};
@group(0) @binding(5) var<storage, read> VCtx: ${ctxType};
@group(0) @binding(6) var<storage, read_write> PartOut: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> PartLse: array<vec2<f32>>;

var<workgroup> kTile: array<${tileElem}, ${tile * 32}>;
var<workgroup> vTile: array<${tileElem}, ${tile * 32}>;

${ctxReader}

${wgSumTileFn}

${wgTiledFn}

@compute @workgroup_size(${32 * batchCap}, 1, 1)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_index) li: u32,
	@builtin(subgroup_id) sg: u32,
	@builtin(subgroup_invocation_id) lane: u32,
	@builtin(subgroup_size) sgSize: u32,
	@builtin(num_subgroups) sgCount: u32,
) {
	let kvH = wg.x;
	let c = wg.z;
	// Workgroup-uniform exit only: every invocation must reach the tile barriers below.
	if (kvH >= p.kvHeads || c >= p.numChunks || p.batch == 0u || p.numHeads != p.kvHeads * GROUP) { return; }
	if (sgSize != 32u || sgCount != ${batchCap}u) {
		run_grouped_tiled_wg(wg, li);
		return;
	}
	let b = sg;
	let live = b < p.batch;
	let bq = min(b, p.batch - 1u);

	var q: array<vec4<f32>, GROUP>;
	var m: array<f32, GROUP>;
	var l: array<f32, GROUP>;
	var o: array<vec4<f32>, GROUP>;
	for (var g = 0u; g < GROUP; g++) {
		q[g] = QBlk[(bq * p.numHeads + kvH * GROUP + g) * 32u + lane] * (SCALE * LOG2E);
		m[g] = -1e30;
		l[g] = 0.0;
		o[g] = vec4<f32>(0.0);
	}

	let ctxStart = select(0u, select(0u, p.blockStart - p.window, p.blockStart > p.window), p.window > 0u);
	let total = select(0u, p.ctxLen - ctxStart, p.ctxLen > ctxStart);
	let span = (total + p.numChunks - 1u) / p.numChunks;
	let posLo = ctxStart + c * span;
	let posHi = min(p.ctxLen, posLo + span);
	for (var t0 = posLo; t0 < posHi; t0 += TILE) {
		let n = min(TILE, posHi - t0);
		for (var i = li; i < n * 32u; i += THREADS) {
			let pos = t0 + i / 32u;
			let slot = select(pos, pos % p.ring, p.ring > 0u);
			${stageTile}
		}
		workgroupBarrier();
		if (live) {
			for (var j = 0u; j < n; j++) {
				${readTile}
				for (var g = 0u; g < GROUP; g++) {
					let s = subgroupAdd(dot(q[g], kv));
					let mNew = max(m[g], s);
					let corr = exp2(m[g] - mNew);
					let e = exp2(s - mNew);
					l[g] = l[g] * corr + e;
					o[g] = o[g] * corr + e * vv;
					m[g] = mNew;
				}
			}
		}
		workgroupBarrier();
	}
	if (!live) { return; }

	if (c == p.numChunks - 1u) {
		for (var j = 0u; j < p.batch; j++) {
			let at = (j * p.kvHeads + kvH) * 32u + lane;
			let kv = KBlk[at];
			let vv = VBlk[at];
			for (var g = 0u; g < GROUP; g++) {
				let s = subgroupAdd(dot(q[g], kv));
				let mNew = max(m[g], s);
				let corr = exp2(m[g] - mNew);
				let e = exp2(s - mNew);
				l[g] = l[g] * corr + e;
				o[g] = o[g] * corr + e * vv;
				m[g] = mNew;
			}
		}
	}

	for (var g = 0u; g < GROUP; g++) {
		let partIdx = (b * p.numHeads + kvH * GROUP + g) * p.numChunks + c;
		PartOut[partIdx * 32u + lane] = o[g];
		if (lane == 0u) {
			PartLse[partIdx] = vec2<f32>(m[g], l[g]);
		}
	}
}`;
}

/**
 * Chunk count for the grouped partial (7d): about `targetChunkLen` positions per chunk, at least one, and at most
 * `maxChunks` (the partial buffers' capacity), so short contexts still spread over several workgroups.
 */
export function dflareGroupedAttnChunks(totalCtx: number, maxChunks: number, targetChunkLen = 64): number {
	uint("totalCtx", totalCtx); uint("maxChunks", maxChunks, 1); uint("targetChunkLen", targetChunkLen, 1);
	return Math.max(1, Math.min(maxChunks, Math.ceil(totalCtx / targetChunkLen)));
}

/**
 * 7c. Single-pass DFlare bidirectional block-8 + context-KV FlashAttention (fast path when numChunks == 1).
 *     Storage buffers: 6 (QBlk, KBlk, VBlk, KCtx, VCtx, Out).
 */
export function dflareBlockAttnWGSL(format: DFlareContextKvFormat = "f16", useSubgroups = true): string {
	const isQ4 = format === "q4";
	const ctxType = isQ4 ? "array<u32>" : "array<vec2<u32>>";
	const ctxReader = isQ4 ? Q4_KV_READER_WGSL.trim() : LOAD_F16X4_WGSL.trim();
	const loadCtx = isQ4
		? `let at = (slot * p.kvHeads + kvH) * ${DFLARE_Q4_KV_WORDS_PER_ROW}u;
		let kv = loadQ4x4(&KCtx, at, lane);
		let vv = loadQ4x4(&VCtx, at, lane);`
		: `let at = (slot * p.kvHeads + kvH) * 32u + lane;
		let kv = loadF16x4(KCtx[at]);
		let vv = loadF16x4(VCtx[at]);`;
	const reduceDot = useSubgroups
		? `var s: f32;
		if (fullSubgroups) {
			s = subgroupAdd(dot(q, kv));
		} else {
			s = wgSum32(0u, lane, dot(q, kv));
		}`
		: `let s = wgSum32(0u, lane, dot(q, kv));`;
	const header = useSubgroups ? "enable subgroups;\nrequires subgroup_id;\n" : "";
	const sgParams = useSubgroups ? ", @builtin(subgroup_size) sgSize: u32, @builtin(num_subgroups) sgCount: u32" : "";
	const fullCheck = useSubgroups ? "\n\tlet fullSubgroups = sgSize == 32u && sgCount == 1u;" : "";

	return /* wgsl */ `${header}const LOG2E: f32 = 1.4426950408889634;
const SCALE: f32 = 0.08838834764831845;
struct AttnParams { batch: u32, numHeads: u32, kvHeads: u32, ctxLen: u32, blockStart: u32, window: u32, ring: u32, numChunks: u32 }
@group(0) @binding(0) var<uniform> p: AttnParams;
@group(0) @binding(1) var<storage, read> QBlk: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> KBlk: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> VBlk: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> KCtx: ${ctxType};
@group(0) @binding(5) var<storage, read> VCtx: ${ctxType};
@group(0) @binding(6) var<storage, read_write> Out: array<vec4<f32>>;

var<workgroup> shRed: array<f32, 32>;
${WG_SUM_32_WGSL}

${ctxReader}

@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${sgParams}) {
	let h = wg.x;
	let b = wg.y;
	let lane = lid.x;
	if (h >= p.numHeads || b >= p.batch) { return; }${fullCheck}
	let group = p.numHeads / p.kvHeads;
	let kvH = h / group;

	let qRow = b * p.numHeads + h;
	let q = QBlk[qRow * 32u + lane] * (SCALE * LOG2E);

	var m = -1e30;
	var l = 0.0;
	var o = vec4<f32>(0.0);

	let ctxStart = select(0u, select(0u, p.blockStart - p.window, p.blockStart > p.window), p.window > 0u);
	for (var pos = ctxStart; pos < p.ctxLen; pos++) {
		let slot = select(pos, pos % p.ring, p.ring > 0u);
		${loadCtx}
		${reduceDot}
		let mNew = max(m, s);
		let corr = exp2(m - mNew);
		let e = exp2(s - mNew);
		l = l * corr + e;
		o = o * corr + e * vv;
		m = mNew;
	}

	for (var j = 0u; j < p.batch; j++) {
		let at = (j * p.kvHeads + kvH) * 32u + lane;
		let kv = KBlk[at];
		let vv = VBlk[at];
		${reduceDot}
		let mNew = max(m, s);
		let corr = exp2(m - mNew);
		let e = exp2(s - mNew);
		l = l * corr + e;
		o = o * corr + e * vv;
		m = mNew;
	}

	Out[qRow * 32u + lane] = o / l;
}`;
}

export const DFLARE_BLOCK_ATTN_WGSL = dflareBlockAttnWGSL("f16", true);
export const DFLARE_BLOCK_ATTN_Q4_WGSL = dflareBlockAttnWGSL("q4", true);

/**
 * 8. Elementwise SwiGLU activation: Out[i] = silu(Gate[i]) * Up[i] across [batch * inter].
 *    Dispatched (ceil(total / 64), 1, 1). Storage buffers: 3 (Gate, Up, Out).
 */
export const DFLARE_SWIGLU_WGSL = /* wgsl */ `
struct SwiGluParams { total: u32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> p: SwiGluParams;
@group(0) @binding(1) var<storage, read> Gate: array<f32>;
@group(0) @binding(2) var<storage, read> Up: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let i = gid.x;
	if (i >= p.total) { return; }
	let g = Gate[i];
	let sig = select(exp(g) / (1.0 + exp(g)), 1.0 / (1.0 + exp(-g)), g >= 0.0);
	Out[i] = (g * sig) * Up[i];
}`;

export interface DFlarePipelineOptions {
	forceWorkgroupFallback?: boolean;
}

/** Fail closed: require WebGPU subgroups, WGSL subgroup_id, and exact 32-lane adapterInfo. */
export function dflareSubgroups32Enabled(
	device: GPUDevice,
	opts: DFlarePipelineOptions = {},
): boolean {
	if (opts.forceWorkgroupFallback) return false;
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

export interface DFlareDrafterPipelines {
	usesSubgroups: boolean;
	mixRmsNorm: GPUComputePipeline;
	rmsNormBlock: GPUComputePipeline;
	buildEmbed: GPUComputePipeline;
	matmul: GPUComputePipeline;
	matmulAdd: GPUComputePipeline;
	writeCtxKv: GPUComputePipeline;
	blockQkRope: GPUComputePipeline;
	blockAttn: GPUComputePipeline;
	blockAttnPartial: GPUComputePipeline;
	blockAttnCombine: GPUComputePipeline;
	swiGlu: GPUComputePipeline;
}

export function createDFlareDrafterPipelines(
	device: GPUDevice,
	opts: DFlarePipelineOptions = {},
): DFlareDrafterPipelines {
	const useSubgroups = dflareSubgroups32Enabled(device, opts);
	const mk = (label: string, code: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
		});
	return {
		usesSubgroups: useSubgroups,
		mixRmsNorm: mk("dflare_mix_rmsnorm", DFLARE_MIX_RMSNORM_WGSL),
		rmsNormBlock: mk("dflare_rmsnorm_block", DFLARE_RMSNORM_BLOCK_WGSL),
		buildEmbed: mk("dflare_build_embed", DFLARE_BUILD_EMBED_WGSL),
		matmul: mk(`dflare_bf16_matmul_${useSubgroups ? "sg32" : "wg"}`, bf16BlockMatmulWGSL(false, useSubgroups)),
		matmulAdd: mk(`dflare_bf16_matmul_add_${useSubgroups ? "sg32" : "wg"}`, bf16BlockMatmulWGSL(true, useSubgroups)),
		writeCtxKv: mk("dflare_write_ctx_kv", DFLARE_WRITE_CTX_KV_WGSL),
		blockQkRope: mk("dflare_block_qk_rope", DFLARE_BLOCK_QK_ROPE_WGSL),
		blockAttn: mk(`dflare_block_attn_${useSubgroups ? "sg32" : "wg"}`, dflareBlockAttnWGSL("f16", useSubgroups)),
		blockAttnPartial: mk(`dflare_block_attn_partial_${useSubgroups ? "sg32" : "wg"}`, dflareBlockAttnPartialWGSL("f16", useSubgroups)),
		blockAttnCombine: mk("dflare_block_attn_combine", DFLARE_BLOCK_ATTN_COMBINE_WGSL),
		swiGlu: mk("dflare_swiglu", DFLARE_SWIGLU_WGSL),
	};
}

export interface DFlareContextKvQ4Pipelines {
	usesSubgroups: boolean;
	writeCtxKv: GPUComputePipeline;
	blockAttn: GPUComputePipeline;
	blockAttnPartial: GPUComputePipeline;
}

export function createDFlareContextKvQ4Pipelines(
	device: GPUDevice,
	opts: DFlarePipelineOptions = {},
): DFlareContextKvQ4Pipelines {
	const useSubgroups = dflareSubgroups32Enabled(device, opts);
	const mk = (label: string, code: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
		});
	return {
		usesSubgroups: useSubgroups,
		writeCtxKv: mk("dflare_write_ctx_kv_q4", DFLARE_WRITE_CTX_KV_Q4_WGSL),
		blockAttn: mk(`dflare_block_attn_q4_${useSubgroups ? "sg32" : "wg"}`, dflareBlockAttnWGSL("q4", useSubgroups)),
		blockAttnPartial: mk(`dflare_block_attn_partial_q4_${useSubgroups ? "sg32" : "wg"}`, dflareBlockAttnPartialWGSL("q4", useSubgroups)),
	};
}

// ------------------------------------------------------------------ Exact FP64 CPU References

export function referenceMixRmsNorm(
	targets: Float32Array,
	alpha: Float32Array,
	alphaRow: number,
	gammaPackedBf16: Uint32Array,
	rows: number,
	hidden: number,
	eps = MTP_RMS_EPS,
): Float32Array {
	const gamma = unpackBf16(gammaPackedBf16);
	const out = new Float32Array(rows * hidden);
	const ab = alphaRow * 4;
	const a0 = alpha[ab]!, a1 = alpha[ab + 1]!, a2 = alpha[ab + 2]!, a3 = alpha[ab + 3]!;
	for (let r = 0; r < rows; r++) {
		const rb = r * 4 * hidden;
		const mix = new Float64Array(hidden);
		let ss = 0;
		for (let i = 0; i < hidden; i++) {
			const m = a0 * targets[rb + i]! + a1 * targets[rb + hidden + i]! + a2 * targets[rb + 2 * hidden + i]! + a3 * targets[rb + 3 * hidden + i]!;
			mix[i] = m;
			ss += m * m;
		}
		const inv = 1 / Math.sqrt(ss / hidden + eps);
		for (let i = 0; i < hidden; i++) out[r * hidden + i] = mix[i]! * inv * gamma[i]!;
	}
	return out;
}

export function referenceRmsNormBlock(
	x: Float32Array,
	gammaPackedBf16: Uint32Array,
	rows: number,
	hidden: number,
	eps = MTP_RMS_EPS,
): Float32Array {
	const gamma = unpackBf16(gammaPackedBf16);
	const out = new Float32Array(rows * hidden);
	for (let r = 0; r < rows; r++) {
		const off = r * hidden;
		let ss = 0;
		for (let i = 0; i < hidden; i++) ss += x[off + i]! * x[off + i]!;
		const inv = 1 / Math.sqrt(ss / hidden + eps);
		for (let i = 0; i < hidden; i++) out[off + i] = x[off + i]! * inv * gamma[i]!;
	}
	return out;
}

export function referenceBf16BlockMatmul(
	wPackedBf16: Uint32Array,
	x: Float32Array,
	outRows: number,
	inCols: number,
	batch: number,
	residual?: Float32Array,
): Float32Array {
	const w = unpackBf16(wPackedBf16);
	const out = residual ? new Float32Array(residual) : new Float32Array(batch * outRows);
	for (let b = 0; b < batch; b++) {
		const xb = b * inCols;
		const yb = b * outRows;
		for (let r = 0; r < outRows; r++) {
			let acc = 0;
			const wb = r * inCols;
			for (let k = 0; k < inCols; k++) acc += w[wb + k]! * x[xb + k]!;
			out[yb + r] = out[yb + r]! + acc;
		}
	}
	return out;
}

export function referenceHeadNormRope(
	src: Float32Array,
	normPackedBf16: Uint32Array,
	tokens: number,
	heads: number,
	startPos: number,
	eps = MTP_RMS_EPS,
	ropeTheta = MTP_ROPE_THETA,
	quantizeF16 = false,
): Float32Array {
	const gamma = unpackBf16(normPackedBf16);
	const out = new Float32Array(tokens * heads * 128);
	for (let t = 0; t < tokens; t++) {
		const pos = startPos + t;
		for (let h = 0; h < heads; h++) {
			const base = (t * heads + h) * 128;
			let ss = 0;
			for (let i = 0; i < 128; i++) ss += src[base + i]! * src[base + i]!;
			const inv = 1 / Math.sqrt(ss / 128 + eps);
			for (let i = 0; i < 64; i++) {
				const n0 = src[base + i]! * inv * gamma[i]!;
				const n1 = src[base + 64 + i]! * inv * gamma[64 + i]!;
				const freq = 1 / Math.pow(ropeTheta, (2 * i) / 128);
				const angle = pos * freq;
				const c = Math.cos(angle);
				const s = Math.sin(angle);
				const r0 = n0 * c - n1 * s;
				const r1 = n1 * c + n0 * s;
				out[base + i] = quantizeF16 ? f16BitsToFloat(floatToF16Bits(r0)) : r0;
				out[base + 64 + i] = quantizeF16 ? f16BitsToFloat(floatToF16Bits(r1)) : r1;
			}
		}
	}
	return out;
}

export function referenceDFlareBlockAttn(
	qBlk: Float32Array,
	kBlk: Float32Array,
	vBlk: Float32Array,
	kCtx: Float32Array,
	vCtx: Float32Array,
	batch: number,
	numHeads: number,
	kvHeads: number,
	ctxLen: number,
	blockStart: number,
	window: number,
	ring: number,
): Float32Array {
	const out = new Float32Array(batch * numHeads * 128);
	const group = numHeads / kvHeads;
	const scale = 1 / Math.sqrt(128);
	const ctxStart = window > 0 ? Math.max(0, blockStart - window) : 0;

	for (let b = 0; b < batch; b++) {
		for (let h = 0; h < numHeads; h++) {
			const kvH = Math.floor(h / group);
			const qOff = (b * numHeads + h) * 128;
			const scores: number[] = [];
			const vOffsets: { isCtx: boolean; off: number }[] = [];

			for (let pos = ctxStart; pos < ctxLen; pos++) {
				const slot = ring > 0 ? pos % ring : pos;
				const kOff = (slot * kvHeads + kvH) * 128;
				let dot = 0;
				for (let d = 0; d < 128; d++) dot += qBlk[qOff + d]! * kCtx[kOff + d]!;
				scores.push(dot * scale);
				vOffsets.push({ isCtx: true, off: kOff });
			}
			for (let j = 0; j < batch; j++) {
				const kOff = (j * kvHeads + kvH) * 128;
				let dot = 0;
				for (let d = 0; d < 128; d++) dot += qBlk[qOff + d]! * kBlk[kOff + d]!;
				scores.push(dot * scale);
				vOffsets.push({ isCtx: false, off: kOff });
			}
			let mx = -Infinity;
			for (const s of scores) if (s > mx) mx = s;
			let l = 0;
			const exps = scores.map((s) => {
				const e = Math.exp(s - mx);
				l += e;
				return e;
			});
			for (let d = 0; d < 128; d++) {
				let acc = 0;
				for (let idx = 0; idx < exps.length; idx++) {
					const vo = vOffsets[idx]!;
					acc += exps[idx]! * (vo.isCtx ? vCtx[vo.off + d]! : vBlk[vo.off + d]!);
				}
				out[qOff + d] = acc / l;
			}
		}
	}
	return out;
}

export function referenceSwiGlu(gate: Float32Array, up: Float32Array): Float32Array {
	const out = new Float32Array(gate.length);
	for (let i = 0; i < gate.length; i++) {
		const g = gate[i]!;
		const sig = g >= 0 ? 1 / (1 + Math.exp(-g)) : Math.exp(g) / (1 + Math.exp(g));
		out[i] = g * sig * up[i]!;
	}
	return out;
}

export { packBf16, unpackBf16 };
