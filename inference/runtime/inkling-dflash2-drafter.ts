// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Inkling DFlash 2 block-diffusion drafter (incoai/Inkling-2-Mini-DFlash2 @ 4f9088ea, model.safetensors
// 989,975,616 B, 52+ BF16 tensors) for the same Inkling 2 Mini target the bundled DSpark head drafts for.
//
// Reference semantics: mlx-dspark 0.21.4 `dflash_model.py` (DFlashDraftModel / DFlashGroupedConv /
// CandidateSelector) and the head's shipped SGLang patch:
//   - Context rows: hidden_norm(fc(concat target taps at visits [5, 23, 41, 48])) — one [9216 -> 2304] projection,
//     then every layer's own k_proj/k_norm/RoPE and v_proj into a 2047-row sliding window (all 5 layers sliding).
//   - Block of 8: row 0 = the target's full input embedding of the anchor (embed_norm(embed[anchor])), rows 1..7 the
//     same embedding of mask token 200056. Bidirectional block attention over [ctx window || block]; when ctx + 8 >
//     2048 the whole block reads the LAST row's window (mlx-dspark `share_block_window`, on for this head).
//   - Each layer wraps attention and MLP in a grouped dynamic 2-tap convolution across block rows: one projection of
//     the normalized input gives both the input-side and output-side coefficients (base + per-16-channel correction).
//   - Post-norm hidden of the 7 mask rows -> target head logits over the real 200,058 ids -> top-16 per slot.
//   - Selector: scores[s][p][c] = unary[s][c] + <pred_cb[pred(s,p)] * proj(h_s), succ_cb[cand[s][c]]>, softcap 30
//     after the correction, greedy chain walk from the anchor (on sampled turns the walk adds the target's noise).
// Every draft row count is the trained block (8): a bidirectional block depends on all of its rows.

import type { OpenPack } from "../loader/inkling-opfs-store.ts";
import { decodeBf16ToF32, fetchExactRange, fetchSafetensorsHeader, fetchSafetensorsTensor } from "../loader/safetensors.ts";
import { DENSE_QUANT_QUANT_TILE_Y, QUANTIZE_BF16_TO_Q4_G64_WGSL, QUANTIZE_BF16_TO_Q8_G64_WGSL, denseQuantBufferSizes, denseQuantizeDispatch, denseQuantizeParams } from "../webgpu/inkling-dense-quant.ts";
import { InklingHeadPreviewTopK } from "../webgpu/inkling-head-preview.ts";
import {
	createQ4DrafterPipelines,
	q4DrafterF16ShXWorkgroups,
	q4DrafterFastWorkgroups,
	q4DrafterUnembedF16ShXWorkgroups,
	q4DrafterWorkgroups,
} from "../webgpu/inkling-dspark-q4-drafter.ts";
import {
	DFLASH_TREE_ACCEPT_STATE_U32S,
	DFLASH_TREE_ADAPTIVE_PARAMS_BYTES,
	DFLASH_TREE_MAX_DRAFT_DEPTH,
	DFLASH_TREE_MAX_WIDTH,
	DFLASH_TREE_META_U32S,
	DF2_TREE_BUILD_ADAPTIVE_SG32_WGSL,
	DF2_TREE_BUILD_ADAPTIVE_WGSL,
	DF2_TREE_BUILD_SG32_WGSL,
	DF2_TREE_BUILD_WGSL,
	df2TreeBuildSg32Supported,
	dflashTreeAdaptiveBuildParams,
	dflashTreeBuildParams,
	sampledDFlashTreeBuildWGSL,
	type DFlashTreeAdaptiveBuildOptions,
	type DFlashTreeBuildOptions,
} from "../webgpu/inkling-dflash-tree.ts";
import {
	SAMPLE_PARAMS_BYTES,
	compileSampledPipeline,
	sampleParamsWGSL,
	snapshotSampling,
	writeSampleParams,
	type InklingSampling,
} from "../webgpu/inkling-sampling.ts";
import { readPackedDraftVocab } from "./inkling-dspark-drafter-runtime.ts";
import { InklingStateSnapshots, type InklingExportedState, type InklingStateSnapshot } from "./inkling-kv-checkpoints.ts";
import type { InklingSpecDrafter } from "./inkling-spec-loop.ts";

export const DFLASH2_HIDDEN = 2304;
export const DFLASH2_INTER = 6912;
export const DFLASH2_LAYERS = 5;
export const DFLASH2_HEADS = 32;
export const DFLASH2_KV_HEADS = 8;
export const DFLASH2_HEAD_DIM = 128;
export const DFLASH2_BLOCK = 8;
export const DFLASH2_TAPS = 4;
export const DFLASH2_WINDOW = 2048;
export const DFLASH2_CTX_WINDOW_ROWS = DFLASH2_WINDOW - 1; // ctx rows a sliding layer keeps
export const DFLASH2_ROPE_THETA = 10_000;
export const DFLASH2_EPS = 1e-6;
export const DFLASH2_CONV_TAPS = 2;
export const DFLASH2_CONV_GROUP = 16;
export const DFLASH2_CONV_GROUPS = DFLASH2_HIDDEN / DFLASH2_CONV_GROUP; // 144
export const DFLASH2_CONV_COEFFS = 2 * DFLASH2_CONV_TAPS * DFLASH2_CONV_GROUPS; // 576
export const DFLASH2_SELECTOR_RANK = 256;
export const DFLASH2_TOPK = 16;
export const DFLASH2_SOFTCAP = 30;
export const DFLASH2_MASK_TOKEN = 200056;
export const DFLASH2_VOCAB_PADDED = 201024;
export const DFLASH2_VOCAB = 200058;
export const DFLASH2_TARGET_LAYER_IDS = [5, 23, 41, 48] as const;

/** The released head this port targets: `incoai/Inkling-2-Mini-DFlash2` at a pinned revision. */
export const DFLASH2_HF_REPO = "incoai/Inkling-2-Mini-DFlash2";
export const DFLASH2_HF_REVISION = "4f9088ea66c21f2b99ed657d1941c306b03e84d2";
/** `model.safetensors` at that revision (989,975,616 bytes). */
export const DFLASH2_WEIGHTS_SHA256 = "217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee";
export const DFLASH2_HF_URL = `https://huggingface.co/${DFLASH2_HF_REPO}/resolve/${DFLASH2_HF_REVISION}/model.safetensors`;
/** `weightsId` for checkpoints of that revision. */
export const DFLASH2_WEIGHTS_ID = `${DFLASH2_HF_REPO}@${DFLASH2_HF_REVISION}`;

/** Expected tensor shapes of the released head (all BF16). */
export function expectedDFlash2Shapes(): Map<string, number[]> {
	const H = DFLASH2_HIDDEN;
	const m = new Map<string, number[]>();
	m.set("fc.weight", [H, DFLASH2_TAPS * H]);
	m.set("hidden_norm.weight", [H]);
	m.set("norm.weight", [H]);
	m.set("candidate_selector.hidden_projection.weight", [DFLASH2_SELECTOR_RANK, H]);
	m.set("candidate_selector.predecessor_codebook", [DFLASH2_VOCAB_PADDED, DFLASH2_SELECTOR_RANK]);
	m.set("candidate_selector.successor_codebook", [DFLASH2_VOCAB_PADDED, DFLASH2_SELECTOR_RANK]);
	for (let l = 0; l < DFLASH2_LAYERS; l++) {
		const p = `layers.${l}.`;
		m.set(`${p}input_layernorm.weight`, [H]);
		m.set(`${p}post_attention_layernorm.weight`, [H]);
		m.set(`${p}self_attn.q_proj.weight`, [DFLASH2_HEADS * DFLASH2_HEAD_DIM, H]);
		m.set(`${p}self_attn.k_proj.weight`, [DFLASH2_KV_HEADS * DFLASH2_HEAD_DIM, H]);
		m.set(`${p}self_attn.v_proj.weight`, [DFLASH2_KV_HEADS * DFLASH2_HEAD_DIM, H]);
		m.set(`${p}self_attn.o_proj.weight`, [H, DFLASH2_HEADS * DFLASH2_HEAD_DIM]);
		m.set(`${p}self_attn.q_norm.weight`, [DFLASH2_HEAD_DIM]);
		m.set(`${p}self_attn.k_norm.weight`, [DFLASH2_HEAD_DIM]);
		m.set(`${p}mlp.gate_proj.weight`, [DFLASH2_INTER, H]);
		m.set(`${p}mlp.up_proj.weight`, [DFLASH2_INTER, H]);
		m.set(`${p}mlp.down_proj.weight`, [H, DFLASH2_INTER]);
		for (const c of ["attention_conv", "mlp_conv"]) {
			m.set(`${p}${c}.base_kernel`, [2, DFLASH2_CONV_TAPS, H]);
			m.set(`${p}${c}.kernel_projection.weight`, [DFLASH2_CONV_COEFFS, H]);
		}
	}
	return m;
}

/**
 * Dense projections the GPU drafter stores as Q4_G64 (fc + layer Linears, the set mlx-dspark quantizes); everything else
 * stays BF16/f32. The conv kernel projections and the selector's hidden projection are kept in f32 on purpose: on identical neighbouring rows (the mask slots) the two conv taps nearly cancel (|out| ~1/7 of
 * |in|), so Q4 noise in the coefficients (cos 0.993) turned the layer-0 conv output into cos 0.61 against the reference.
 */
export function isDFlash2QuantizedTensor(name: string): boolean {
	return (
		name === "fc.weight" ||
		/^layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)\.weight$/.test(name)
	);
}

// ----------------------------------------------------------------------------------------------------------------
// CPU reference (float32 math over decoded BF16 weights). Slow; for parity checks only.
// ----------------------------------------------------------------------------------------------------------------

const f16Scratch = new Float32Array(1);
const f16U32 = new Uint32Array(f16Scratch.buffer);
const nativeF16Round = (Math as unknown as { f16round?: (x: number) => number }).f16round;
/** Round an f32 value to the nearest f16 (round-to-nearest-even; overflow -> +-Inf), as the GPU's pack2x16float does. */
export function roundToF16(v: number): number {
	v = Math.fround(v);
	if (nativeF16Round) return nativeF16Round(v);
	if (!Number.isFinite(v)) return v;
	const a = Math.abs(v);
	if (a >= 65520) return v > 0 ? Infinity : -Infinity;
	if (a < 2 ** -24 / 2) return Math.sign(v) * 0;
	if (a < 2 ** -14) {
		// subnormal: round to a multiple of 2^-24, ties to even
		const q = a / 2 ** -24;
		let r = Math.round(q);
		if (q - Math.floor(q) === 0.5 && r % 2 === 1) r -= 1;
		return Math.sign(v) * r * 2 ** -24;
	}
	f16Scratch[0] = v;
	const bits = f16U32[0]!;
	const keep = 13; // f32 has 23 mantissa bits, f16 has 10
	const lsb = (bits >>> keep) & 1;
	const rounded = (bits + ((1 << (keep - 1)) - 1) + lsb) & ~((1 << keep) - 1);
	f16U32[0] = rounded >>> 0;
	return f16Scratch[0]!;
}

export interface DFlash2CpuSources {
	/** Drafter tensor by name, decoded to f32 (codebooks are read through `codebookRow`). */
	tensor(name: string): Float32Array;
	/** One predecessor (`pred`) or successor (`succ`) codebook row [rank], f32. */
	codebookRow(which: "pred" | "succ", id: number): Float32Array;
	/** One raw target embedding row [H], f32 (before embed_norm). */
	embedRow(id: number): Float32Array;
	/** Target `model.llm.embed_norm.weight` [H]. */
	embedNorm: Float32Array;
	/** Target head logits [rows, validVocab] for hidden rows [rows, H] (raw, fp32, before any softcap). */
	headLogits(hidden: Float32Array, rows: number): Float32Array;
}

export interface DFlash2CpuDraft {
	draftTokens: number[];
	hidden: Float32Array; // [numSlots, H] post-norm mask-row hidden
	candIds: Int32Array; // [numSlots, 16], descending unary
	unary: Float32Array; // [numSlots, 16]
	scores: Float32Array; // [numSlots, 16, 16] (pred order = previous slot's candidate order), softcapped
}

function rmsNormInto(out: Float32Array, oOff: number, x: Float32Array, xOff: number, w: Float32Array, n: number, eps: number): void {
	let ss = 0;
	for (let i = 0; i < n; i++) ss += x[xOff + i]! * x[xOff + i]!;
	const inv = 1 / Math.sqrt(ss / n + eps);
	for (let i = 0; i < n; i++) out[oOff + i] = x[xOff + i]! * inv * w[i]!;
}

/** y[r, o] = sum_i x[r, i] * W[o, i] for W [outDim, inDim]. */
function matmulRows(x: Float32Array, rows: number, W: Float32Array, outDim: number, inDim: number): Float32Array {
	const y = new Float32Array(rows * outDim);
	for (let o = 0; o < outDim; o++) {
		const wo = o * inDim;
		for (let r = 0; r < rows; r++) {
			const xr = r * inDim;
			let s = 0;
			for (let i = 0; i < inDim; i++) s += x[xr + i]! * W[wo + i]!;
			y[r * outDim + o] = s;
		}
	}
	return y;
}

/** NeoX (rotate-half) RoPE in place on one head vector at absolute position `pos`. */
export function ropeNeoxInPlace(v: Float32Array, off: number, pos: number, headDim: number, theta: number): void {
	const half = headDim / 2;
	for (let i = 0; i < half; i++) {
		const inv = Math.pow(theta, -(2 * i) / headDim);
		const a = pos * inv;
		const c = Math.cos(a);
		const s = Math.sin(a);
		const x1 = v[off + i]!;
		const x2 = v[off + i + half]!;
		v[off + i] = x1 * c - x2 * s;
		v[off + i + half] = x1 * s + x2 * c;
	}
}

/** Grouped dynamic K-tap conv across block rows. coeff [rows, 576] laid out [side, tap, group]. */
function groupedConv(x: Float32Array, rows: number, coeff: Float32Array, base: Float32Array, side: number): Float32Array {
	const H = DFLASH2_HIDDEN;
	const T = DFLASH2_CONV_TAPS;
	const G = DFLASH2_CONV_GROUPS;
	const out = new Float32Array(rows * H);
	for (let r = 0; r < rows; r++) {
		for (let ch = 0; ch < H; ch++) {
			const g = (ch / DFLASH2_CONV_GROUP) | 0;
			let acc = 0;
			for (let t = 0; t < T; t++) {
				if (r - t < 0) continue;
				const c = base[(side * T + t) * H + ch]! + coeff[r * DFLASH2_CONV_COEFFS + side * T * G + t * G + g]!;
				acc += c * x[(r - t) * H + ch]!;
			}
			out[r * H + ch] = acc;
		}
	}
	return out;
}

export class InklingDFlash2CpuReference {
	private readonly src: DFlash2CpuSources;
	/** Per layer: window of ctx keys/values ([rows][kvHeads*hd]), temporal order, plus absolute next position. */
	private readonly ctxK: Float32Array[][] = [];
	private readonly ctxV: Float32Array[][] = [];
	private offset = 0;
	private readonly maskRow: Float32Array;

	/** Round committed context K/V to f16 like the WebGPU ring (default); set false to compare with an f32 reference. */
	private readonly kvF16: boolean;

	constructor(src: DFlash2CpuSources, opts: { kvF16?: boolean } = {}) {
		this.src = src;
		this.kvF16 = opts.kvF16 ?? true;
		for (let l = 0; l < DFLASH2_LAYERS; l++) {
			this.ctxK.push([]);
			this.ctxV.push([]);
		}
		this.maskRow = this.embedNormed(DFLASH2_MASK_TOKEN);
	}

	get contextLength(): number {
		return this.offset;
	}

	reset(): void {
		for (let l = 0; l < DFLASH2_LAYERS; l++) {
			this.ctxK[l] = [];
			this.ctxV[l] = [];
		}
		this.offset = 0;
	}

	private embedNormed(id: number): Float32Array {
		const out = new Float32Array(DFLASH2_HIDDEN);
		rmsNormInto(out, 0, this.src.embedRow(id), 0, this.src.embedNorm, DFLASH2_HIDDEN, DFLASH2_EPS);
		return out;
	}

	/** Append ctx rows from target taps [count, 4, H] (tap-major per row, i.e. the concat order fc expects). */
	commitContextTaps(taps: Float32Array, count: number): void {
		const H = DFLASH2_HIDDEN;
		const KVD = DFLASH2_KV_HEADS * DFLASH2_HEAD_DIM;
		const fc = this.src.tensor("fc.weight");
		const hn = this.src.tensor("hidden_norm.weight");
		// Only rows the window can keep are projected (mlx-dspark `_window_rows` / `update_context`).
		const keep = Math.min(count, DFLASH2_CTX_WINDOW_ROWS);
		const skip = count - keep;
		const raw = matmulRows(taps.subarray(skip * DFLASH2_TAPS * H, count * DFLASH2_TAPS * H), keep, fc, H, DFLASH2_TAPS * H);
		const hctx = new Float32Array(keep * H);
		for (let r = 0; r < keep; r++) rmsNormInto(hctx, r * H, raw, r * H, hn, H, DFLASH2_EPS);
		const base = this.offset + skip;
		for (let l = 0; l < DFLASH2_LAYERS; l++) {
			const p = `layers.${l}.self_attn.`;
			const k = matmulRows(hctx, keep, this.src.tensor(`${p}k_proj.weight`), KVD, H);
			const v = matmulRows(hctx, keep, this.src.tensor(`${p}v_proj.weight`), KVD, H);
			const kn = this.src.tensor(`${p}k_norm.weight`);
			for (let r = 0; r < keep; r++) {
				const kr = new Float32Array(KVD);
				for (let h = 0; h < DFLASH2_KV_HEADS; h++) {
					rmsNormInto(kr, h * DFLASH2_HEAD_DIM, k, r * KVD + h * DFLASH2_HEAD_DIM, kn, DFLASH2_HEAD_DIM, DFLASH2_EPS);
					ropeNeoxInPlace(kr, h * DFLASH2_HEAD_DIM, base + r, DFLASH2_HEAD_DIM, DFLASH2_ROPE_THETA);
				}
				const vr = v.slice(r * KVD, (r + 1) * KVD);
				if (this.kvF16) for (let i = 0; i < KVD; i++) { kr[i] = roundToF16(kr[i]!); vr[i] = roundToF16(vr[i]!); }
				this.ctxK[l]!.push(kr);
				this.ctxV[l]!.push(vr);
			}
			const over = this.ctxK[l]!.length - DFLASH2_CTX_WINDOW_ROWS;
			if (over > 0) {
				this.ctxK[l]!.splice(0, over);
				this.ctxV[l]!.splice(0, over);
			}
		}
		this.offset += count;
	}

	/** Backbone forward of the block [anchor, mask x7] -> post-norm hidden of rows 1..7 [7, H]. */
	forwardHidden(anchor: number, onLayer?: (layer: number, x: Float32Array) => void): Float32Array {
		const H = DFLASH2_HIDDEN;
		const B = DFLASH2_BLOCK;
		const HD = DFLASH2_HEAD_DIM;
		const QD = DFLASH2_HEADS * HD;
		const KVD = DFLASH2_KV_HEADS * HD;
		const GQA = DFLASH2_HEADS / DFLASH2_KV_HEADS;
		const x = new Float32Array(B * H);
		x.set(this.embedNormed(anchor), 0);
		for (let r = 1; r < B; r++) x.set(this.maskRow, r * H);
		const pos0 = this.offset;
		const scale = 1 / Math.sqrt(HD);
		for (let l = 0; l < DFLASH2_LAYERS; l++) {
			const p = `layers.${l}.`;
			const t = (n: string) => this.src.tensor(p + n);
			// attention sublayer
			const a = new Float32Array(B * H);
			for (let r = 0; r < B; r++) rmsNormInto(a, r * H, x, r * H, t("input_layernorm.weight"), H, DFLASH2_EPS);
			const ca = matmulRows(a, B, t("attention_conv.kernel_projection.weight"), DFLASH2_CONV_COEFFS, H);
			const baseA = t("attention_conv.base_kernel");
			const a2 = groupedConv(a, B, ca, baseA, 0);
			const q = matmulRows(a2, B, t("self_attn.q_proj.weight"), QD, H);
			const kb = matmulRows(a2, B, t("self_attn.k_proj.weight"), KVD, H);
			const vb = matmulRows(a2, B, t("self_attn.v_proj.weight"), KVD, H);
			const qn = t("self_attn.q_norm.weight");
			const kn = t("self_attn.k_norm.weight");
			for (let r = 0; r < B; r++) {
				for (let h = 0; h < DFLASH2_HEADS; h++) {
					const o = r * QD + h * HD;
					rmsNormInto(q, o, q, o, qn, HD, DFLASH2_EPS);
					ropeNeoxInPlace(q, o, pos0 + r, HD, DFLASH2_ROPE_THETA);
				}
				for (let h = 0; h < DFLASH2_KV_HEADS; h++) {
					const o = r * KVD + h * HD;
					rmsNormInto(kb, o, kb, o, kn, HD, DFLASH2_EPS);
					ropeNeoxInPlace(kb, o, pos0 + r, HD, DFLASH2_ROPE_THETA);
				}
			}
			// keys: ctx window (shared last-row window) || block rows
			let ctxKeys = this.ctxK[l]!;
			let ctxVals = this.ctxV[l]!;
			if (ctxKeys.length + B > DFLASH2_WINDOW) {
				const drop = ctxKeys.length + B - DFLASH2_WINDOW;
				ctxKeys = ctxKeys.slice(drop);
				ctxVals = ctxVals.slice(drop);
			}
			const nk = ctxKeys.length + B;
			const attn = new Float32Array(B * QD);
			const sc = new Float64Array(nk);
			for (let r = 0; r < B; r++) {
				for (let h = 0; h < DFLASH2_HEADS; h++) {
					const kvh = (h / GQA) | 0;
					const qo = r * QD + h * HD;
					let mx = -Infinity;
					for (let j = 0; j < nk; j++) {
						const kv = j < ctxKeys.length ? ctxKeys[j]! : kb;
						const ko = j < ctxKeys.length ? kvh * HD : (j - ctxKeys.length) * KVD + kvh * HD;
						let s = 0;
						for (let d = 0; d < HD; d++) s += q[qo + d]! * kv[ko + d]!;
						s *= scale;
						sc[j] = s;
						if (s > mx) mx = s;
					}
					let den = 0;
					for (let j = 0; j < nk; j++) {
						sc[j] = Math.exp(sc[j]! - mx);
						den += sc[j]!;
					}
					for (let j = 0; j < nk; j++) {
						const vv = j < ctxVals.length ? ctxVals[j]! : vb;
						const vo = j < ctxVals.length ? kvh * HD : (j - ctxVals.length) * KVD + kvh * HD;
						const w = sc[j]! / den;
						for (let d = 0; d < HD; d++) attn[qo + d] = attn[qo + d]! + w * vv[vo + d]!;
					}
				}
			}
			const o = matmulRows(attn, B, t("self_attn.o_proj.weight"), H, QD);
			const o2 = groupedConv(o, B, ca, baseA, 1);
			for (let i = 0; i < B * H; i++) x[i] = x[i]! + o2[i]!;
			// MLP sublayer
			const m = new Float32Array(B * H);
			for (let r = 0; r < B; r++) rmsNormInto(m, r * H, x, r * H, t("post_attention_layernorm.weight"), H, DFLASH2_EPS);
			const cm = matmulRows(m, B, t("mlp_conv.kernel_projection.weight"), DFLASH2_CONV_COEFFS, H);
			const baseM = t("mlp_conv.base_kernel");
			const m2 = groupedConv(m, B, cm, baseM, 0);
			const g = matmulRows(m2, B, t("mlp.gate_proj.weight"), DFLASH2_INTER, H);
			const u = matmulRows(m2, B, t("mlp.up_proj.weight"), DFLASH2_INTER, H);
			for (let i = 0; i < g.length; i++) {
				const gv = g[i]!;
				g[i] = (gv / (1 + Math.exp(-gv))) * u[i]!;
			}
			const d = matmulRows(g, B, t("mlp.down_proj.weight"), H, DFLASH2_INTER);
			const d2 = groupedConv(d, B, cm, baseM, 1);
			for (let i = 0; i < B * H; i++) x[i] = x[i]! + d2[i]!;
			onLayer?.(l, x.slice());
		}
		const out = new Float32Array((B - 1) * H);
		const nw = this.src.tensor("norm.weight");
		for (let r = 1; r < B; r++) rmsNormInto(out, (r - 1) * H, x, r * H, nw, H, DFLASH2_EPS);
		return out;
	}

	/** Draft `numDraft` (1..7) tokens after `anchor`. Does not change the context (commit taps separately). */
	draftBlock(anchor: number, numDraft: number): DFlash2CpuDraft {
		if (!Number.isInteger(numDraft) || numDraft < 1 || numDraft > DFLASH2_BLOCK - 1) throw new RangeError("numDraft must be 1..7");
		const H = DFLASH2_HIDDEN;
		const K = DFLASH2_TOPK;
		const R = DFLASH2_SELECTOR_RANK;
		const S = numDraft;
		const hidden = this.forwardHidden(anchor).slice(0, S * H);
		const logits = this.src.headLogits(hidden, S);
		const V = logits.length / S;
		const candIds = new Int32Array(S * K);
		const unary = new Float32Array(S * K);
		for (let s = 0; s < S; s++) {
			// top-16 by value, ties to the lower id
			const best: { id: number; v: number }[] = [];
			for (let id = 0; id < V; id++) {
				const v = logits[s * V + id]!;
				if (best.length < K) {
					best.push({ id, v });
					best.sort((a, b) => b.v - a.v || a.id - b.id);
				} else if (v > best[K - 1]!.v) {
					best[K - 1] = { id, v };
					best.sort((a, b) => b.v - a.v || a.id - b.id);
				}
			}
			for (let c = 0; c < K; c++) {
				candIds[s * K + c] = best[c]!.id;
				unary[s * K + c] = best[c]!.v;
			}
		}
		const hp = matmulRows(hidden, S, this.src.tensor("candidate_selector.hidden_projection.weight"), R, H);
		const scores = new Float32Array(S * K * K);
		for (let s = 0; s < S; s++) {
			const succ = Array.from({ length: K }, (_, c) => this.src.codebookRow("succ", candIds[s * K + c]!));
			for (let pi = 0; pi < K; pi++) {
				const predId = s === 0 ? anchor : candIds[(s - 1) * K + pi]!;
				const pred = this.src.codebookRow("pred", predId);
				const pre = new Float32Array(R);
				for (let r = 0; r < R; r++) pre[r] = pred[r]! * hp[s * R + r]!;
				for (let c = 0; c < K; c++) {
					let dot = 0;
					const sv = succ[c]!;
					for (let r = 0; r < R; r++) dot += pre[r]! * sv[r]!;
					const raw = unary[s * K + c]! + dot;
					scores[(s * K + pi) * K + c] = DFLASH2_SOFTCAP * Math.tanh(raw / DFLASH2_SOFTCAP);
				}
			}
		}
		const draftTokens: number[] = [];
		let idx = 0;
		{
			let bv = -Infinity;
			for (let c = 0; c < K; c++) if (scores[c]! > bv) { bv = scores[c]!; idx = c; }
			draftTokens.push(candIds[idx]!);
		}
		for (let s = 1; s < S; s++) {
			let bv = -Infinity;
			let nidx = 0;
			for (let c = 0; c < K; c++) {
				const v = scores[(s * K + idx) * K + c]!;
				if (v > bv) { bv = v; nidx = c; }
			}
			idx = nidx;
			draftTokens.push(candIds[s * K + idx]!);
		}
		return { draftTokens, hidden, candIds, unary, scores };
	}
}

// ----------------------------------------------------------------------------------------------------------------
// WebGPU drafter. Dense projections Q4_G64 (quantized on the GPU at load), norms/conv bases f32, codebooks BF16,
// ctx K/V f32 in a 2048-slot ring per layer (slot = position % 2048). Borrows the target's BF16 embed and Q4 unembed.
// ----------------------------------------------------------------------------------------------------------------

const DF2_RING = DFLASH2_WINDOW; // ring slots per layer (>= used window 2040 + 8 commit rows)
const DF2_CTX_USE = DFLASH2_WINDOW - DFLASH2_BLOCK; // ctx rows the block reads once the window is full (2040)
const DF2_QD = DFLASH2_HEADS * DFLASH2_HEAD_DIM; // 4096
const DF2_KVD = DFLASH2_KV_HEADS * DFLASH2_HEAD_DIM; // 1024
const DF2_STATE_LABEL = "InklingDFlash2Drafter"; // engine label of captured/exported decode state
const DF2_QKV = DF2_QD + 2 * DF2_KVD; // 6144
const DF2_GU = 2 * DFLASH2_INTER; // 13824
const DF2_ATTN_CHUNK = 128;
const DF2_MAX_CHUNKS = Math.ceil((DF2_CTX_USE + DFLASH2_BLOCK) / DF2_ATTN_CHUNK); // 16
const DF2_QUERIES = DFLASH2_BLOCK * DFLASH2_HEADS; // 256
const DF2_TOPK_CHUNK = 2048;
const DF2_BF16_SG_ROWS_PER_WG = 4;
const DF2_Q8_SG_ROWS_PER_WG = 8;
const DF2_SLOTS = DFLASH2_BLOCK - 1; // 7
const DF2_LOAD_SLICE_BYTES = 16 * 1024 * 1024; // 16 MiB streaming chunk & GPU staging cap (eliminates +166 MiB load peak)
/** Packed Q8_G64 KV ring layout: 2048 slots * 8 KV heads * 2 groups/head * 16 u32s = 524,288 u32s (2.0 MiB) followed by 32,768 meta u32s (0.125 MiB). */
export const DF2_Q8_KV_GROUPS_PER_HEAD = DFLASH2_HEAD_DIM / 64; // 2
export const DF2_Q8_KV_DATA_U32S = DF2_RING * DFLASH2_KV_HEADS * DF2_Q8_KV_GROUPS_PER_HEAD * 16; // 524,288 u32s (2,097,152 B)
export const DF2_Q8_KV_META_U32S = DF2_RING * DFLASH2_KV_HEADS * DF2_Q8_KV_GROUPS_PER_HEAD; // 32,768 u32s (131,072 B)
export const DF2_Q8_KV_BANK_BYTES = (DF2_Q8_KV_DATA_U32S + DF2_Q8_KV_META_U32S) * 4; // 2,228,224 B (2.125 MiB per ring; 21.25 MiB total for 5L K+V)
/** Packed Q4_G64 KV ring layout: 2048 slots * 8 KV heads * 2 groups/head * 8 u32s = 262,144 u32s (1.0 MiB) followed by 32,768 meta u32s (0.125 MiB). */
export const DF2_Q4_KV_DATA_U32S = DF2_RING * DFLASH2_KV_HEADS * DF2_Q8_KV_GROUPS_PER_HEAD * 8; // 262,144 u32s (1,048,576 B)
export const DF2_Q4_KV_BANK_BYTES = (DF2_Q4_KV_DATA_U32S + DF2_Q8_KV_META_U32S) * 4; // 1,179,648 B (1.125 MiB per ring; 11.25 MiB total for 5L K+V, -10.00 MiB vs Q8)

export type DFlash2CodebookQuant = "bf16" | "q4" | "q3";
export type DFlash2KvQuant = "f16" | "q8" | "q4";
export type DFlash2ConvProjQuant = "bf16" | "q8";
export interface DFlash2LowMemoryOptions {
	lowMemory?: boolean;
	codebookQuant?: DFlash2CodebookQuant;
	kvQuant?: DFlash2KvQuant;
	convProjQuant?: DFlash2ConvProjQuant;
}

/** Dynamic per-draft / per-commit uniform: [pos0, nCtx, numDraft, anchorFromHost, commitStart, commitRows, anchorPredIdx, 0]. */
const DF2_DYN_WGSL = `struct Dyn { pos0: u32, nCtx: u32, numDraft: u32, anchor: u32, commitStart: u32, commitRows: u32, anchorPredIdx: u32, _b: u32 }`;

const DF2_EMBED_WGSL = /* wgsl */ `${DF2_DYN_WGSL}
@group(0) @binding(0) var<uniform> d: Dyn;
@group(0) @binding(1) var<storage, read> Embed: array<u32>;
@group(0) @binding(2) var<storage, read> NormW: array<f32>;
@group(0) @binding(3) var<storage, read_write> X: array<f32>;
var<workgroup> sh: array<f32, 256>;
fn bf(i: u32) -> f32 { let w = Embed[i >> 1u]; return bitcast<f32>(select(w << 16u, w & 0xffff0000u, (i & 1u) == 1u)); }
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let H = ${DFLASH2_HIDDEN}u;
	let tok = select(d.anchor, ${DFLASH2_MASK_TOKEN}u, wg.x > 0u);
	let base = tok * H;
	var ss = 0.0;
	for (var i = lid.x; i < H; i += 256u) { let v = bf(base + i); ss += v * v; }
	sh[lid.x] = ss;
	workgroupBarrier();
	for (var s = 128u; s > 0u; s >>= 1u) { if (lid.x < s) { sh[lid.x] += sh[lid.x + s]; } workgroupBarrier(); }
	let inv = inverseSqrt(sh[0] / f32(H) + ${DFLASH2_EPS});
	if (wg.x == 0u) {
		for (var i = lid.x; i < H; i += 256u) { X[i] = bf(base + i) * inv * NormW[i]; }
	} else {
		for (var i = lid.x; i < H; i += 256u) {
			let v = bf(base + i) * inv * NormW[i];
			for (var r = 1u; r < ${DFLASH2_BLOCK}u; r++) { X[r * H + i] = v; }
		}
	}
}`;

/**
 * Returns the DFlash 2 anchor + mask embedding WGSL shader.
 * When `twoRowAnchorEmbed` is `false` (default), returns `DF2_EMBED_WGSL` byte-identically.
 * When `true`, reads row 0 (host-updated BF16 anchor, 4,608 B) and row 1 (BF16 mask token 200056,
 * 4,608 B) from a 9,216 B `borrowed.embed` buffer (~883 MiB VRAM saved) while keeping uniform
 * binding 0 (`d`) statically live for `layout: "auto"`.
 */
export function df2EmbedWGSL(twoRowAnchorEmbed = false): string {
	if (typeof twoRowAnchorEmbed !== "boolean") {
		throw new RangeError("df2EmbedWGSL: twoRowAnchorEmbed must be a boolean");
	}
	if (!twoRowAnchorEmbed) return DF2_EMBED_WGSL;
	const needle = `let tok = select(d.anchor, ${DFLASH2_MASK_TOKEN}u, wg.x > 0u);`;
	const out = DF2_EMBED_WGSL.replace(needle, "let tok = select(0u & d.anchor, 1u, wg.x > 0u);");
	if (out === DF2_EMBED_WGSL) throw new Error("df2EmbedWGSL: failed to specialize twoRowAnchorEmbed");
	return out;
}

/** RMSNorm rows: Y[dstRow0 + r] = norm(X[srcRow0 + r]) * W; one workgroup per row. Params: [n, srcRow0, dstRow0, 0]. */
const DF2_RMSNORM_WGSL = /* wgsl */ `struct P { n: u32, src0: u32, dst0: u32, _p: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
var<workgroup> sh: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let xo = (p.src0 + wg.x) * p.n;
	let yo = (p.dst0 + wg.x) * p.n;
	var ss = 0.0;
	for (var i = lid.x; i < p.n; i += 256u) { let v = X[xo + i]; ss += v * v; }
	sh[lid.x] = ss;
	workgroupBarrier();
	for (var s = 128u; s > 0u; s >>= 1u) { if (lid.x < s) { sh[lid.x] += sh[lid.x + s]; } workgroupBarrier(); }
	let inv = inverseSqrt(sh[0] / f32(p.n) + ${DFLASH2_EPS});
	for (var i = lid.x; i < p.n; i += 256u) { Y[yo + i] = X[xo + i] * inv * W[i]; }
}`;

/** Grouped dynamic 2-tap conv across the 8 block rows. mode 0: Y = conv(X, side 0); mode 1: Y += conv(X, side 1). */
function df2ConvWGSL(mode: 0 | 1): string {
	const H = DFLASH2_HIDDEN;
	const G = DFLASH2_CONV_GROUPS;
	const side = mode;
	const store = mode === 0 ? "Y[r * H + ch] = acc;" : "Y[r * H + ch] = Y[r * H + ch] + acc;";
	return /* wgsl */ `@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> C: array<f32>;
@group(0) @binding(2) var<storage, read> Base: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let H = ${H}u;
	let ch = gid.x;
	let r = gid.y;
	if (ch >= H) { return; }
	let g = ch / ${DFLASH2_CONV_GROUP}u;
	let c0 = Base[${side * 2}u * H + ch] + C[r * ${DFLASH2_CONV_COEFFS}u + ${side * 2 * G}u + g];
	var acc = c0 * X[r * H + ch];
	if (r >= 1u) {
		let c1 = Base[${side * 2 + 1}u * H + ch] + C[r * ${DFLASH2_CONV_COEFFS}u + ${side * 2 * G + G}u + g];
		acc += c1 * X[(r - 1u) * H + ch];
	}
	${store}
}`;
}

/** Per-head RMSNorm + NeoX RoPE in place on the block's q (32 heads) and k (8 heads) inside QKV [8, 6144]. */
const DF2_QK_ROPE_WGSL = /* wgsl */ `${DF2_DYN_WGSL}
@group(0) @binding(0) var<uniform> d: Dyn;
@group(0) @binding(1) var<storage, read_write> QKV: array<f32>;
@group(0) @binding(2) var<storage, read> QN: array<f32>;
@group(0) @binding(3) var<storage, read> KN: array<f32>;
var<workgroup> sh: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let r = wg.y;
	let slot = wg.x; // 0..31 q heads, 32..39 k heads
	let isK = slot >= ${DFLASH2_HEADS}u;
	let off = r * ${DF2_QKV}u + select(slot * 128u, ${DF2_QD}u + (slot - ${DFLASH2_HEADS}u) * 128u, isK);
	let i = lid.x;
	let x1 = QKV[off + i];
	let x2 = QKV[off + i + 64u];
	sh[i] = x1 * x1 + x2 * x2;
	workgroupBarrier();
	for (var s = 32u; s > 0u; s >>= 1u) { if (i < s) { sh[i] += sh[i + s]; } workgroupBarrier(); }
	let inv = inverseSqrt(sh[0] / 128.0 + ${DFLASH2_EPS});
	let w1 = select(QN[i], KN[i], isK);
	let w2 = select(QN[i + 64u], KN[i + 64u], isK);
	let y1 = x1 * inv * w1;
	let y2 = x2 * inv * w2;
	let invFreq = pow(${DFLASH2_ROPE_THETA}.0, -f32(2u * i) / 128.0);
	let a = f32(d.pos0 + r) * invFreq;
	let c = cos(a);
	let s = sin(a);
	QKV[off + i] = y1 * c - y2 * s;
	QKV[off + i + 64u] = y1 * s + y2 * c;
}`;

/**
 * Commit: KVRaw [rows, 2048] (k | v) -> k_norm + RoPE(commitStart + r) into KRing, v into VRing (slot = pos % 2048).
 * When `q8` is false (default), stores packed f16 pairs (40.0 MiB for 5L K+V). When `q8` is true, quantizes each
 * 64-dim half-head into packed Q8_G64 (`data` at `[0, DF2_Q8_KV_DATA_U32S)` + `meta` at `[DF2_Q8_KV_DATA_U32S, ...)`, 21.25 MiB).
 */
const df2KvWriteWGSL = (tree: boolean, kvMode: DFlash2KvQuant = "f16") => {
	const quant = kvMode === "q8" || kvMode === "q4";
	const isQ4 = kvMode === "q4";
	const dataWords = isQ4 ? DF2_Q4_KV_DATA_U32S : DF2_Q8_KV_DATA_U32S;
	const quantGroup = (ring: "KRing" | "VRing", grpExpr: string, valExpr: string) => /* wgsl */ `	{
		let qv = clamp(${valExpr}, -32752.0, 32752.0);
		shMin[i] = qv;
		shMax[i] = qv;
		workgroupBarrier();
		for (var st = 32u; st > 0u; st >>= 1u) {
			if (i < st) {
				shMin[i] = min(shMin[i], shMin[i + st]);
				shMax[i] = max(shMax[i], shMax[i + st]);
			}
			workgroupBarrier();
		}
		if (i == 0u) {
			let lo = shMin[0];
			let span = shMax[0] - lo;
			let pk = pack2x16float(vec2<f32>(span, lo));
			shMeta = pk;
			${ring}[${dataWords}u + (${grpExpr})] = pk;
		}
		workgroupBarrier();
		let sb = unpack2x16float(shMeta);
		let norm = clamp(select(0.0, (qv - sb.y) / sb.x, sb.x > 0.0), 0.0, 1.0);
		shQ[i] = u32(floor(norm * ${isQ4 ? "15.0" : "255.0"} + 0.5));
		workgroupBarrier();
		${isQ4 ? `if (i < 8u) {
			let b0 = i * 4u;
			let b1 = 32u + b0;
			${ring}[(${grpExpr}) * 8u + i] =
				(shQ[b0] | (shQ[b1] << 4u)) |
				((shQ[b0 + 1u] | (shQ[b1 + 1u] << 4u)) << 8u) |
				((shQ[b0 + 2u] | (shQ[b1 + 2u] << 4u)) << 16u) |
				((shQ[b0 + 3u] | (shQ[b1 + 3u] << 4u)) << 24u);
		}` : `if (i < 16u) {
			let b0 = i * 4u;
			${ring}[(${grpExpr}) * 16u + i] = shQ[b0] | (shQ[b0 + 1u] << 8u) | (shQ[b0 + 2u] << 16u) | (shQ[b0 + 3u] << 24u);
		}`}
		workgroupBarrier();
	}`;
	return /* wgsl */ `${DF2_DYN_WGSL}
@group(0) @binding(0) var<uniform> d: Dyn;
@group(0) @binding(1) var<storage, read> KVRaw: array<f32>;
@group(0) @binding(2) var<storage, read> KN: array<f32>;
@group(0) @binding(3) var<storage, read_write> KRing: array<u32>;
@group(0) @binding(4) var<storage, read_write> VRing: array<u32>;
${tree ? `@group(0) @binding(5) var<storage, read> TreeAccept: array<u32, 16>;
@group(0) @binding(6) var<storage, read> TreeMeta: array<u32, 9>;` : ""}
var<workgroup> kRot: array<f32, 128>;
var<workgroup> sh: array<f32, 64>;${quant ? `
var<workgroup> shMin: array<f32, 64>;
var<workgroup> shMax: array<f32, 64>;
var<workgroup> shQ: array<u32, 64>;
var<workgroup> shMeta: u32;` : ""}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let r = wg.y;
	${tree ? `let width = d.commitRows;
	let winner = TreeAccept[1];
	let count = TreeAccept[2];
	if (width == 0u || width > 8u || TreeAccept[0] != width || TreeMeta[8] != width ||
		winner >= width || count == 0u || count > width || r >= count) { return; }
	let word = TreeMeta[winner];
	let mask = (word >> 12u) & 255u;
	if (TreeAccept[14] != mask || countOneBits(mask) != count || ((word >> 20u) & 7u) + 1u != count) { return; }` : ""}
	let kh = wg.x;
	let pos = d.commitStart + r;
	let src = r * ${2 * DF2_KVD}u + kh * 128u;${quant ? "" : `
	let dst = (pos % ${DF2_RING}u) * ${DF2_KVD}u + kh * 128u;`}
	let i = lid.x;
	let x1 = KVRaw[src + i];
	let x2 = KVRaw[src + i + 64u];
	sh[i] = x1 * x1 + x2 * x2;
	workgroupBarrier();
	for (var s = 32u; s > 0u; s >>= 1u) { if (i < s) { sh[i] += sh[i + s]; } workgroupBarrier(); }
	let inv = inverseSqrt(sh[0] / 128.0 + ${DFLASH2_EPS});
	let y1 = x1 * inv * KN[i];
	let y2 = x2 * inv * KN[i + 64u];
	let invFreq = pow(${DFLASH2_ROPE_THETA}.0, -f32(2u * i) / 128.0);
	let a = f32(pos) * invFreq;
	let c = cos(a);
	let s = sin(a);
	kRot[i] = y1 * c - y2 * s;
	kRot[i + 64u] = y1 * s + y2 * c;
	workgroupBarrier();
${quant ? `\tlet slotHead = (pos % ${DF2_RING}u) * ${DFLASH2_KV_HEADS}u + kh;
\tlet grp0 = slotHead * 2u;
\tlet grp1 = grp0 + 1u;
${quantGroup("KRing", "grp0", "kRot[i]")}
${quantGroup("KRing", "grp1", "kRot[i + 64u]")}
${quantGroup("VRing", "grp0", `KVRaw[src + ${DF2_KVD}u + i]`)}
${quantGroup("VRing", "grp1", `KVRaw[src + ${DF2_KVD}u + i + 64u]`)}` : `\tlet w = dst / 2u + i;
\tKRing[w] = pack2x16float(vec2<f32>(kRot[2u * i], kRot[2u * i + 1u]));
\tVRing[w] = pack2x16float(vec2<f32>(KVRaw[src + ${DF2_KVD}u + 2u * i], KVRaw[src + ${DF2_KVD}u + 2u * i + 1u]));`}
}`;
};
const DF2_KV_WRITE_WGSL = df2KvWriteWGSL(false, "f16");
export const df2KvWriteQ8WGSL = (tree = false): string => df2KvWriteWGSL(tree, "q8");
export const DF2_KV_WRITE_Q8_WGSL = df2KvWriteQ8WGSL(false);
export const df2KvWriteQ4WGSL = (tree = false): string => df2KvWriteWGSL(tree, "q4");
export const DF2_KV_WRITE_Q4_WGSL = df2KvWriteQ4WGSL(false);

/**
 * Split-K bidirectional block attention. Workgroup (kvHead, chunk): 256 threads = 32 queries (4 heads x 8 rows) x 8
 * lanes of 16 dims. Keys j < nCtx are ctx positions pos0 - nCtx + j in the ring; the rest are the 8 block rows.
 * Tiles 8 keys at a time into 8 KiB workgroup SRAM so all 32 queries share one cooperative K/V load & unpack.
 */
const df2AttnPartialWGSL = (kvMode: DFlash2KvQuant = "f16") => {
	const quant = kvMode === "q8" || kvMode === "q4";
	const isQ4 = kvMode === "q4";
	return /* wgsl */ `enable subgroups;
diagnostic(off, subgroup_uniformity);
${DF2_DYN_WGSL}
@group(0) @binding(0) var<uniform> d: Dyn;
@group(0) @binding(1) var<storage, read> QKV: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> KRing: array<${quant ? "u32" : "vec2<u32>"}>;
@group(0) @binding(3) var<storage, read> VRing: array<${quant ? "u32" : "vec2<u32>"}>;${quant ? "" : `
fn h4(w: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y)); }`}
@group(0) @binding(4) var<storage, read_write> PartAcc: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> PartML: array<vec2<f32>>;
var<workgroup> shK: array<vec4<f32>, 256>;
var<workgroup> shV: array<vec4<f32>, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let kh = wg.x;
	let chunk = wg.y;
	let t = lid.x;
	let qi = t >> 3u;
	let part = t & 7u;
	let head = kh * 4u + (qi >> 3u);
	let row = qi & 7u;
	let qbase = (row * ${DF2_QKV}u + head * 128u) / 4u + part * 4u;
	let scale = ${1 / Math.sqrt(DFLASH2_HEAD_DIM)};
	let q0 = QKV[qbase] * scale; let q1 = QKV[qbase + 1u] * scale; let q2 = QKV[qbase + 2u] * scale; let q3 = QKV[qbase + 3u] * scale;
	let total = d.nCtx + ${DFLASH2_BLOCK}u;
	let j0 = chunk * ${DF2_ATTN_CHUNK}u;
	let j1 = min(total, j0 + ${DF2_ATTN_CHUNK}u);
	var m = -3.0e38;
	var l = 0.0;
	var a0 = vec4<f32>(0.0); var a1 = vec4<f32>(0.0); var a2 = vec4<f32>(0.0); var a3 = vec4<f32>(0.0);
	let ctxFirst = d.pos0 - d.nCtx;
	let loadKeyOff = t >> 5u;
	let loadD4 = t & 31u;${quant ? `
	let halfGrp = loadD4 >> 4u;
	let localD4 = loadD4 & 15u;` : ""}
	let pOff = part * 4u;
	for (var base = j0; base < j1; base += 8u) {
		let tileN = min(8u, j1 - base);
		let j = base + loadKeyOff;
		if (j < j1) {
			if (j < d.nCtx) {
${isQ4 ? `\t\t\t\tlet slotHead = ((ctxFirst + j) % ${DF2_RING}u) * ${DFLASH2_KV_HEADS}u + kh;
\t\t\t\tlet grp = slotHead * 2u + halfGrp;
\t\t\t\tlet wIdx = grp * 8u + (localD4 & 7u);
\t\t\t\tlet nibShift = (localD4 >> 3u) * 4u;
\t\t\t\tlet kSb = unpack2x16float(KRing[${DF2_Q4_KV_DATA_U32S}u + grp]);
\t\t\t\tlet vSb = unpack2x16float(VRing[${DF2_Q4_KV_DATA_U32S}u + grp]);
\t\t\t\tshK[t] = unpack4x8unorm((KRing[wIdx] >> nibShift) & 0x0f0f0f0fu) * (kSb.x * 17.0) + vec4<f32>(kSb.y);
\t\t\t\tshV[t] = unpack4x8unorm((VRing[wIdx] >> nibShift) & 0x0f0f0f0fu) * (vSb.x * 17.0) + vec4<f32>(vSb.y);` : quant ? `\t\t\t\tlet slotHead = ((ctxFirst + j) % ${DF2_RING}u) * ${DFLASH2_KV_HEADS}u + kh;
\t\t\t\tlet grp = slotHead * 2u + halfGrp;
\t\t\t\tlet wIdx = grp * 16u + localD4;
\t\t\t\tlet kSb = unpack2x16float(KRing[${DF2_Q8_KV_DATA_U32S}u + grp]);
\t\t\t\tlet vSb = unpack2x16float(VRing[${DF2_Q8_KV_DATA_U32S}u + grp]);
\t\t\t\tshK[t] = unpack4x8unorm(KRing[wIdx]) * kSb.x + vec4<f32>(kSb.y);
\t\t\t\tshV[t] = unpack4x8unorm(VRing[wIdx]) * vSb.x + vec4<f32>(vSb.y);` : `\t\t\t\tlet o = (((ctxFirst + j) % ${DF2_RING}u) * ${DF2_KVD}u + kh * 128u) / 4u + loadD4;
\t\t\t\tshK[t] = h4(KRing[o]);
\t\t\t\tshV[t] = h4(VRing[o]);`}
			} else {
				let b = j - d.nCtx;
				let ko = (b * ${DF2_QKV}u + ${DF2_QD}u + kh * 128u) / 4u + loadD4;
				shK[t] = QKV[ko];
				shV[t] = QKV[ko + ${DF2_KVD / 4}u];
			}
		}
		workgroupBarrier();
		for (var kt = 0u; kt < tileN; kt++) {
			let so = kt * 32u + pOff;
			var s = dot(q0, shK[so]) + dot(q1, shK[so + 1u]) + dot(q2, shK[so + 2u]) + dot(q3, shK[so + 3u]);
			s += subgroupShuffleXor(s, 1u);
			s += subgroupShuffleXor(s, 2u);
			s += subgroupShuffleXor(s, 4u);
			let mNew = max(m, s);
			let corr = exp(m - mNew);
			let pj = exp(s - mNew);
			l = l * corr + pj;
			a0 = a0 * corr + pj * shV[so];
			a1 = a1 * corr + pj * shV[so + 1u];
			a2 = a2 * corr + pj * shV[so + 2u];
			a3 = a3 * corr + pj * shV[so + 3u];
			m = mNew;
		}
		workgroupBarrier();
	}
	let q = row * ${DFLASH2_HEADS}u + head;
	let po = ((chunk * ${DF2_QUERIES}u + q) * 128u) / 4u + part * 4u;
	PartAcc[po] = a0; PartAcc[po + 1u] = a1; PartAcc[po + 2u] = a2; PartAcc[po + 3u] = a3;
	if (part == 0u) { PartML[chunk * ${DF2_QUERIES}u + q] = vec2<f32>(m, l); }
}`;
};
export const DF2_ATTN_PARTIAL_WGSL = df2AttnPartialWGSL("f16");
/** Q8_G64 KV ring split-K attention partial kernel (FP32 fallback). */
export const DF2_ATTN_PARTIAL_Q8_WGSL = df2AttnPartialWGSL("q8");
/** Q4_G64 KV ring split-K attention partial kernel (FP32 fallback). */
export const DF2_ATTN_PARTIAL_Q4_WGSL = df2AttnPartialWGSL("q4");

/**
 * True when `device` supports `shader-f16` and `subgroups`, enabling the TILE=16 f16 tile-batched `exp2`
 * online-softmax attention partial kernel (`DF2_ATTN_PARTIAL_F16_WGSL`, same 8,192 B workgroup SRAM and
 * `DF2_ATTN_CHUNK = 128` as `DF2_ATTN_PARTIAL_WGSL`, half the barriers and 8x fewer accumulator rescales).
 */
export function df2AttnF16Supported(device: GPUDevice): boolean {
	return device.features.has("shader-f16") && device.features.has("subgroups");
}

/**
 * Auto-gated `shader-f16` TILE=16 tile-batched `exp2` online-softmax attention partial kernel.
 * Stores 16 K/V rows in 8,192 B of `vec4<f16>` workgroup SRAM (from f16 or packed Q8_G64 `KRing`/`VRing`),
 * computes 8-key tile scores + `f16` weighted V sums with a single `exp2` rescale per 8 keys into `vec4<f32>`
 * accumulators, and emits `PartML` in natural-log units so `DF2_ATTN_COMBINE_WGSL` stays unchanged.
 */
const df2AttnPartialF16WGSL = (kvMode: DFlash2KvQuant = "f16") => {
	const quant = kvMode === "q8" || kvMode === "q4";
	const isQ4 = kvMode === "q4";
	const loadRing = (jVar: string, dst: string) =>
		isQ4
			? `\t\t\t\tlet slotHead = ((ctxFirst + ${jVar}) % ${DF2_RING}u) * ${DFLASH2_KV_HEADS}u + kh;
\t\t\t\tlet grp = slotHead * 2u + halfGrp;
\t\t\t\tlet wIdx = grp * 8u + (localD4 & 7u);
\t\t\t\tlet nibShift = (localD4 >> 3u) * 4u;
\t\t\t\tlet kSb = unpack2x16float(KRing[${DF2_Q4_KV_DATA_U32S}u + grp]);
\t\t\t\tlet vSb = unpack2x16float(VRing[${DF2_Q4_KV_DATA_U32S}u + grp]);
\t\t\t\tlet kv = unpack4x8unorm((KRing[wIdx] >> nibShift) & 0x0f0f0f0fu) * (kSb.x * 17.0) + vec4<f32>(kSb.y);
\t\t\t\tlet vv = unpack4x8unorm((VRing[wIdx] >> nibShift) & 0x0f0f0f0fu) * (vSb.x * 17.0) + vec4<f32>(vSb.y);
\t\t\t\tshK[${dst}] = vec4<f16>(kv);
\t\t\t\tshV[${dst}] = vec4<f16>(vv * 0.125);`
			: quant
				? `\t\t\t\tlet slotHead = ((ctxFirst + ${jVar}) % ${DF2_RING}u) * ${DFLASH2_KV_HEADS}u + kh;
\t\t\t\tlet grp = slotHead * 2u + halfGrp;
\t\t\t\tlet wIdx = grp * 16u + localD4;
\t\t\t\tlet kSb = unpack2x16float(KRing[${DF2_Q8_KV_DATA_U32S}u + grp]);
\t\t\t\tlet vSb = unpack2x16float(VRing[${DF2_Q8_KV_DATA_U32S}u + grp]);
\t\t\t\tlet kv = unpack4x8unorm(KRing[wIdx]) * kSb.x + vec4<f32>(kSb.y);
\t\t\t\tlet vv = unpack4x8unorm(VRing[wIdx]) * vSb.x + vec4<f32>(vSb.y);
\t\t\t\tshK[${dst}] = vec4<f16>(kv);
\t\t\t\tshV[${dst}] = vec4<f16>(vv * 0.125);`
				: `\t\t\t\tlet o = (((ctxFirst + ${jVar}) % ${DF2_RING}u) * ${DF2_KVD}u + kh * 128u) / 4u + loadD4;
\t\t\t\tshK[${dst}] = h4f16(KRing[o]);
\t\t\t\tshV[${dst}] = h4f16(VRing[o]) * 0.125h;`;
	return /* wgsl */ `enable f16;
enable subgroups;
diagnostic(off, subgroup_uniformity);
${DF2_DYN_WGSL}
@group(0) @binding(0) var<uniform> d: Dyn;
@group(0) @binding(1) var<storage, read> QKV: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> KRing: array<${quant ? "u32" : "vec2<u32>"}>;
@group(0) @binding(3) var<storage, read> VRing: array<${quant ? "u32" : "vec2<u32>"}>;${quant ? "" : `
fn h4f16(w: vec2<u32>) -> vec4<f16> { return vec4<f16>(bitcast<vec2<f16>>(w.x), bitcast<vec2<f16>>(w.y)); }`}
@group(0) @binding(4) var<storage, read_write> PartAcc: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> PartML: array<vec2<f32>>;
var<workgroup> shK: array<vec4<f16>, 512>;${quant ? "" : `
// Stage V / 8. Eight finite equal values of 8192 would overflow a half sum
// before softmax normalization. Undo the scaling in f32 after both tile paths.`}
var<workgroup> shV: array<vec4<f16>, 512>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let kh = wg.x;
	let chunk = wg.y;
	let t = lid.x;
	let qi = t >> 3u;
	let part = t & 7u;
	let head = kh * 4u + (qi >> 3u);
	let row = qi & 7u;
	let qbase = (row * ${DF2_QKV}u + head * 128u) / 4u + part * 4u;
	let scale2 = ${Math.LOG2E / Math.sqrt(DFLASH2_HEAD_DIM)};
	let q0 = vec4<f16>(QKV[qbase] * scale2);
	let q1 = vec4<f16>(QKV[qbase + 1u] * scale2);
	let q2 = vec4<f16>(QKV[qbase + 2u] * scale2);
	let q3 = vec4<f16>(QKV[qbase + 3u] * scale2);
	let total = d.nCtx + ${DFLASH2_BLOCK}u;
	let j0 = chunk * ${DF2_ATTN_CHUNK}u;
	let j1 = min(total, j0 + ${DF2_ATTN_CHUNK}u);
	var m = -3.0e38;
	var l = 0.0;
	var a0 = vec4<f32>(0.0); var a1 = vec4<f32>(0.0); var a2 = vec4<f32>(0.0); var a3 = vec4<f32>(0.0);
	let ctxFirst = d.pos0 - d.nCtx;
	let loadKeyOff = t >> 5u;
	let loadD4 = t & 31u;${quant ? `
	let halfGrp = loadD4 >> 4u;
	let localD4 = loadD4 & 15u;` : ""}
	let pOff = part * 4u;
	for (var base = j0; base < j1; base += 16u) {
		let tileN = min(16u, j1 - base);
		let jA = base + loadKeyOff;
		if (jA < j1) {
			if (jA < d.nCtx) {
${loadRing("jA", "t")}
			} else {
				let b = jA - d.nCtx;
				let ko = (b * ${DF2_QKV}u + ${DF2_QD}u + kh * 128u) / 4u + loadD4;
				shK[t] = vec4<f16>(QKV[ko]);
				shV[t] = vec4<f16>(QKV[ko + ${DF2_KVD / 4}u] * 0.125);
			}
		}
		let jB = base + 8u + loadKeyOff;
		if (jB < j1) {
			if (jB < d.nCtx) {
${loadRing("jB", "256u + t")}
			} else {
				let b = jB - d.nCtx;
				let ko = (b * ${DF2_QKV}u + ${DF2_QD}u + kh * 128u) / 4u + loadD4;
				shK[256u + t] = vec4<f16>(QKV[ko]);
				shV[256u + t] = vec4<f16>(QKV[ko + ${DF2_KVD / 4}u] * 0.125);
			}
		}
		workgroupBarrier();
		for (var sub = 0u; sub < 2u; sub++) {
			let subStart = sub * 8u;
			if (subStart >= tileN) { break; }
			let subN = min(8u, tileN - subStart);
			let baseSo = subStart * 32u + pOff;
			if (subN == 8u) {
				let so0 = baseSo;
				var s0 = f32(dot(q0, shK[so0]) + dot(q1, shK[so0 + 1u]) + dot(q2, shK[so0 + 2u]) + dot(q3, shK[so0 + 3u]));
				s0 += subgroupShuffleXor(s0, 1u); s0 += subgroupShuffleXor(s0, 2u); s0 += subgroupShuffleXor(s0, 4u);
				let so1 = baseSo + 32u;
				var s1 = f32(dot(q0, shK[so1]) + dot(q1, shK[so1 + 1u]) + dot(q2, shK[so1 + 2u]) + dot(q3, shK[so1 + 3u]));
				s1 += subgroupShuffleXor(s1, 1u); s1 += subgroupShuffleXor(s1, 2u); s1 += subgroupShuffleXor(s1, 4u);
				let so2 = baseSo + 64u;
				var s2 = f32(dot(q0, shK[so2]) + dot(q1, shK[so2 + 1u]) + dot(q2, shK[so2 + 2u]) + dot(q3, shK[so2 + 3u]));
				s2 += subgroupShuffleXor(s2, 1u); s2 += subgroupShuffleXor(s2, 2u); s2 += subgroupShuffleXor(s2, 4u);
				let so3 = baseSo + 96u;
				var s3 = f32(dot(q0, shK[so3]) + dot(q1, shK[so3 + 1u]) + dot(q2, shK[so3 + 2u]) + dot(q3, shK[so3 + 3u]));
				s3 += subgroupShuffleXor(s3, 1u); s3 += subgroupShuffleXor(s3, 2u); s3 += subgroupShuffleXor(s3, 4u);
				let so4 = baseSo + 128u;
				var s4 = f32(dot(q0, shK[so4]) + dot(q1, shK[so4 + 1u]) + dot(q2, shK[so4 + 2u]) + dot(q3, shK[so4 + 3u]));
				s4 += subgroupShuffleXor(s4, 1u); s4 += subgroupShuffleXor(s4, 2u); s4 += subgroupShuffleXor(s4, 4u);
				let so5 = baseSo + 160u;
				var s5 = f32(dot(q0, shK[so5]) + dot(q1, shK[so5 + 1u]) + dot(q2, shK[so5 + 2u]) + dot(q3, shK[so5 + 3u]));
				s5 += subgroupShuffleXor(s5, 1u); s5 += subgroupShuffleXor(s5, 2u); s5 += subgroupShuffleXor(s5, 4u);
				let so6 = baseSo + 192u;
				var s6 = f32(dot(q0, shK[so6]) + dot(q1, shK[so6 + 1u]) + dot(q2, shK[so6 + 2u]) + dot(q3, shK[so6 + 3u]));
				s6 += subgroupShuffleXor(s6, 1u); s6 += subgroupShuffleXor(s6, 2u); s6 += subgroupShuffleXor(s6, 4u);
				let so7 = baseSo + 224u;
				var s7 = f32(dot(q0, shK[so7]) + dot(q1, shK[so7 + 1u]) + dot(q2, shK[so7 + 2u]) + dot(q3, shK[so7 + 3u]));
				s7 += subgroupShuffleXor(s7, 1u); s7 += subgroupShuffleXor(s7, 2u); s7 += subgroupShuffleXor(s7, 4u);
				let mTile = max(max(max(s0, s1), max(s2, s3)), max(max(s4, s5), max(s6, s7)));
				let mNew = max(m, mTile);
				let corr = exp2(m - mNew);
				m = mNew;
				let p0 = exp2(s0 - mNew); let p1 = exp2(s1 - mNew); let p2 = exp2(s2 - mNew); let p3 = exp2(s3 - mNew);
				let p4 = exp2(s4 - mNew); let p5 = exp2(s5 - mNew); let p6 = exp2(s6 - mNew); let p7 = exp2(s7 - mNew);
				l = l * corr + ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
				let h0 = f16(p0); let h1 = f16(p1); let h2 = f16(p2); let h3 = f16(p3);
				let h4p = f16(p4); let h5 = f16(p5); let h6 = f16(p6); let h7 = f16(p7);
				a0 = a0 * corr + vec4<f32>(h0 * shV[so0] + h1 * shV[so1] + h2 * shV[so2] + h3 * shV[so3] + h4p * shV[so4] + h5 * shV[so5] + h6 * shV[so6] + h7 * shV[so7]);
				a1 = a1 * corr + vec4<f32>(h0 * shV[so0 + 1u] + h1 * shV[so1 + 1u] + h2 * shV[so2 + 1u] + h3 * shV[so3 + 1u] + h4p * shV[so4 + 1u] + h5 * shV[so5 + 1u] + h6 * shV[so6 + 1u] + h7 * shV[so7 + 1u]);
				a2 = a2 * corr + vec4<f32>(h0 * shV[so0 + 2u] + h1 * shV[so1 + 2u] + h2 * shV[so2 + 2u] + h3 * shV[so3 + 2u] + h4p * shV[so4 + 2u] + h5 * shV[so5 + 2u] + h6 * shV[so6 + 2u] + h7 * shV[so7 + 2u]);
				a3 = a3 * corr + vec4<f32>(h0 * shV[so0 + 3u] + h1 * shV[so1 + 3u] + h2 * shV[so2 + 3u] + h3 * shV[so3 + 3u] + h4p * shV[so4 + 3u] + h5 * shV[so5 + 3u] + h6 * shV[so6 + 3u] + h7 * shV[so7 + 3u]);
			} else {
				for (var kt = 0u; kt < subN; kt++) {
					let so = baseSo + kt * 32u;
					var s = f32(dot(q0, shK[so]) + dot(q1, shK[so + 1u]) + dot(q2, shK[so + 2u]) + dot(q3, shK[so + 3u]));
					s += subgroupShuffleXor(s, 1u);
					s += subgroupShuffleXor(s, 2u);
					s += subgroupShuffleXor(s, 4u);
					let mNew = max(m, s);
					let corr = exp2(m - mNew);
					let pj = exp2(s - mNew);
					l = l * corr + pj;
					a0 = a0 * corr + pj * vec4<f32>(shV[so]);
					a1 = a1 * corr + pj * vec4<f32>(shV[so + 1u]);
					a2 = a2 * corr + pj * vec4<f32>(shV[so + 2u]);
					a3 = a3 * corr + pj * vec4<f32>(shV[so + 3u]);
					m = mNew;
				}
			}
		}
		workgroupBarrier();
	}
	let q = row * ${DFLASH2_HEADS}u + head;
	let po = ((chunk * ${DF2_QUERIES}u + q) * 128u) / 4u + part * 4u;
	PartAcc[po] = a0 * 8.0; PartAcc[po + 1u] = a1 * 8.0; PartAcc[po + 2u] = a2 * 8.0; PartAcc[po + 3u] = a3 * 8.0;
	if (part == 0u) { PartML[chunk * ${DF2_QUERIES}u + q] = vec2<f32>(select(-3.0e38, m * ${Math.LN2}, l > 0.0), l); }
}`;
};
export const DF2_ATTN_PARTIAL_F16_WGSL = df2AttnPartialF16WGSL("f16");
/** Auto-gated `shader-f16` TILE=16 tile-batched `exp2` attention partial kernel reading packed Q8_G64 `KRing`/`VRing`. */
export const DF2_ATTN_PARTIAL_Q8_F16_WGSL = df2AttnPartialF16WGSL("q8");
/** Auto-gated `shader-f16` TILE=16 tile-batched `exp2` attention partial kernel reading packed Q4_G64 `KRing`/`VRing`. */
export const DF2_ATTN_PARTIAL_Q4_F16_WGSL = df2AttnPartialF16WGSL("q4");

/** Combine split-K partials -> Attn [8, 4096] (row-major, head-major within a row). One workgroup per query. */
export const DF2_ATTN_COMBINE_WGSL = /* wgsl */ `struct P { nChunks: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> PartAcc: array<f32>;
@group(0) @binding(2) var<storage, read> PartML: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> Attn: array<f32>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let q = wg.x;
	var M = -3.0e38;
	for (var c = 0u; c < p.nChunks; c++) { M = max(M, PartML[c * ${DF2_QUERIES}u + q].x); }
	var den = 0.0;
	var num = 0.0;
	for (var c = 0u; c < p.nChunks; c++) {
		let ml = PartML[c * ${DF2_QUERIES}u + q];
		let w = exp(ml.x - M);
		den += w * ml.y;
		num += w * PartAcc[(c * ${DF2_QUERIES}u + q) * 128u + lid.x];
	}
	Attn[q * 128u + lid.x] = num / den;
}`;

/**
 * BF16-weight block matmul Y[b, o] = sum_c W[o, c] X[b, c] for B <= 8 rows; one workgroup per output o. The weights
 * are the checkpoint's own BF16 values (lossless), widened in-kernel. Params [rows, cols, B, 0]; cols must be even.
 */
const DF2_BF16_MATMUL_WGSL = /* wgsl */ `struct P { rows: u32, cols: u32, B: u32, _p: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> W: array<u32>;
@group(0) @binding(2) var<storage, read> X: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
var<workgroup> sh: array<f32, 2048>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let o = wg.x;
	let half = p.cols >> 1u;
	var acc: array<f32, 8>;
	for (var c = lid.x; c < half; c += 256u) {
		let w = W[o * half + c];
		let wv = vec2<f32>(bitcast<f32>(w << 16u), bitcast<f32>(w & 0xffff0000u));
		for (var b = 0u; b < 8u; b++) { if (b < p.B) { acc[b] += dot(wv, X[b * half + c]); } }
	}
	for (var b = 0u; b < 8u; b++) { sh[b * 256u + lid.x] = acc[b]; }
	workgroupBarrier();
	for (var s = 128u; s > 0u; s >>= 1u) {
		if (lid.x < s) { for (var b = 0u; b < 8u; b++) { sh[b * 256u + lid.x] += sh[b * 256u + lid.x + s]; } }
		workgroupBarrier();
	}
	if (lid.x < p.B) { Y[lid.x * p.rows + o] = sh[lid.x * 256u]; }
}`;

/**
 * 0-ULP subgroup-reduced 4-row/WG vec4 BF16 block matmul (WG=64, 128-bit coalesced W+X, register-reusing X[0..7]
 * across 4 consecutive output rows; requires subgroup_id and cols % 4 == 0). Dispatch: ceil(rows / 4) workgroups.
 */
const DF2_BF16_MATMUL_SG_WGSL = /* wgsl */ `enable subgroups;
requires subgroup_id;
diagnostic(off, subgroup_uniformity);
struct P { rows: u32, cols: u32, B: u32, _p: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> W: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
var<workgroup> sh: array<f32, 512>; // up to 16 subgroups * 4 rows * 8 batches
@compute @workgroup_size(64)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_invocation_id) sgLane: u32,
	@builtin(subgroup_id) sgId: u32,
	@builtin(num_subgroups) numSg: u32,
) {
	let o0 = wg.x * 4u;
	let o1 = o0 + 1u;
	let o2 = o0 + 2u;
	let o3 = o0 + 3u;
	let c4 = p.cols >> 2u;
	let B = min(p.B, 8u);
	if (B == 0u || o0 >= p.rows) { return; }
	var a00 = 0.0; var a01 = 0.0; var a02 = 0.0; var a03 = 0.0; var a04 = 0.0; var a05 = 0.0; var a06 = 0.0; var a07 = 0.0;
	var a10 = 0.0; var a11 = 0.0; var a12 = 0.0; var a13 = 0.0; var a14 = 0.0; var a15 = 0.0; var a16 = 0.0; var a17 = 0.0;
	var a20 = 0.0; var a21 = 0.0; var a22 = 0.0; var a23 = 0.0; var a24 = 0.0; var a25 = 0.0; var a26 = 0.0; var a27 = 0.0;
	var a30 = 0.0; var a31 = 0.0; var a32 = 0.0; var a33 = 0.0; var a34 = 0.0; var a35 = 0.0; var a36 = 0.0; var a37 = 0.0;
	if (B == 8u && o3 < p.rows) {
		for (var c = lid.x; c < c4; c += 64u) {
			let x0 = X[c]; let x1 = X[c4 + c]; let x2 = X[2u * c4 + c]; let x3 = X[3u * c4 + c];
			let x4 = X[4u * c4 + c]; let x5 = X[5u * c4 + c]; let x6 = X[6u * c4 + c]; let x7 = X[7u * c4 + c];
			{
				let wp = W[o0 * c4 + c];
				let wv = vec4<f32>(bitcast<f32>(wp.x << 16u), bitcast<f32>(wp.x & 0xffff0000u), bitcast<f32>(wp.y << 16u), bitcast<f32>(wp.y & 0xffff0000u));
				a00 += dot(wv, x0); a01 += dot(wv, x1); a02 += dot(wv, x2); a03 += dot(wv, x3);
				a04 += dot(wv, x4); a05 += dot(wv, x5); a06 += dot(wv, x6); a07 += dot(wv, x7);
			}
			{
				let wp = W[o1 * c4 + c];
				let wv = vec4<f32>(bitcast<f32>(wp.x << 16u), bitcast<f32>(wp.x & 0xffff0000u), bitcast<f32>(wp.y << 16u), bitcast<f32>(wp.y & 0xffff0000u));
				a10 += dot(wv, x0); a11 += dot(wv, x1); a12 += dot(wv, x2); a13 += dot(wv, x3);
				a14 += dot(wv, x4); a15 += dot(wv, x5); a16 += dot(wv, x6); a17 += dot(wv, x7);
			}
			{
				let wp = W[o2 * c4 + c];
				let wv = vec4<f32>(bitcast<f32>(wp.x << 16u), bitcast<f32>(wp.x & 0xffff0000u), bitcast<f32>(wp.y << 16u), bitcast<f32>(wp.y & 0xffff0000u));
				a20 += dot(wv, x0); a21 += dot(wv, x1); a22 += dot(wv, x2); a23 += dot(wv, x3);
				a24 += dot(wv, x4); a25 += dot(wv, x5); a26 += dot(wv, x6); a27 += dot(wv, x7);
			}
			{
				let wp = W[o3 * c4 + c];
				let wv = vec4<f32>(bitcast<f32>(wp.x << 16u), bitcast<f32>(wp.x & 0xffff0000u), bitcast<f32>(wp.y << 16u), bitcast<f32>(wp.y & 0xffff0000u));
				a30 += dot(wv, x0); a31 += dot(wv, x1); a32 += dot(wv, x2); a33 += dot(wv, x3);
				a34 += dot(wv, x4); a35 += dot(wv, x5); a36 += dot(wv, x6); a37 += dot(wv, x7);
			}
		}
	} else {
		for (var c = lid.x; c < c4; c += 64u) {
			var x0 = vec4<f32>(0.0); var x1 = vec4<f32>(0.0); var x2 = vec4<f32>(0.0); var x3 = vec4<f32>(0.0);
			var x4 = vec4<f32>(0.0); var x5 = vec4<f32>(0.0); var x6 = vec4<f32>(0.0); var x7 = vec4<f32>(0.0);
			if (B > 0u) { x0 = X[c]; }
			if (B > 1u) { x1 = X[c4 + c]; }
			if (B > 2u) { x2 = X[2u * c4 + c]; }
			if (B > 3u) { x3 = X[3u * c4 + c]; }
			if (B > 4u) { x4 = X[4u * c4 + c]; }
			if (B > 5u) { x5 = X[5u * c4 + c]; }
			if (B > 6u) { x6 = X[6u * c4 + c]; }
			if (B > 7u) { x7 = X[7u * c4 + c]; }
			{
				let wp = W[o0 * c4 + c];
				let wv = vec4<f32>(bitcast<f32>(wp.x << 16u), bitcast<f32>(wp.x & 0xffff0000u), bitcast<f32>(wp.y << 16u), bitcast<f32>(wp.y & 0xffff0000u));
				if (B > 0u) { a00 += dot(wv, x0); } if (B > 1u) { a01 += dot(wv, x1); }
				if (B > 2u) { a02 += dot(wv, x2); } if (B > 3u) { a03 += dot(wv, x3); }
				if (B > 4u) { a04 += dot(wv, x4); } if (B > 5u) { a05 += dot(wv, x5); }
				if (B > 6u) { a06 += dot(wv, x6); } if (B > 7u) { a07 += dot(wv, x7); }
			}
			if (o1 < p.rows) {
				let wp = W[o1 * c4 + c];
				let wv = vec4<f32>(bitcast<f32>(wp.x << 16u), bitcast<f32>(wp.x & 0xffff0000u), bitcast<f32>(wp.y << 16u), bitcast<f32>(wp.y & 0xffff0000u));
				if (B > 0u) { a10 += dot(wv, x0); } if (B > 1u) { a11 += dot(wv, x1); }
				if (B > 2u) { a12 += dot(wv, x2); } if (B > 3u) { a13 += dot(wv, x3); }
				if (B > 4u) { a14 += dot(wv, x4); } if (B > 5u) { a15 += dot(wv, x5); }
				if (B > 6u) { a16 += dot(wv, x6); } if (B > 7u) { a17 += dot(wv, x7); }
			}
			if (o2 < p.rows) {
				let wp = W[o2 * c4 + c];
				let wv = vec4<f32>(bitcast<f32>(wp.x << 16u), bitcast<f32>(wp.x & 0xffff0000u), bitcast<f32>(wp.y << 16u), bitcast<f32>(wp.y & 0xffff0000u));
				if (B > 0u) { a20 += dot(wv, x0); } if (B > 1u) { a21 += dot(wv, x1); }
				if (B > 2u) { a22 += dot(wv, x2); } if (B > 3u) { a23 += dot(wv, x3); }
				if (B > 4u) { a24 += dot(wv, x4); } if (B > 5u) { a25 += dot(wv, x5); }
				if (B > 6u) { a26 += dot(wv, x6); } if (B > 7u) { a27 += dot(wv, x7); }
			}
			if (o3 < p.rows) {
				let wp = W[o3 * c4 + c];
				let wv = vec4<f32>(bitcast<f32>(wp.x << 16u), bitcast<f32>(wp.x & 0xffff0000u), bitcast<f32>(wp.y << 16u), bitcast<f32>(wp.y & 0xffff0000u));
				if (B > 0u) { a30 += dot(wv, x0); } if (B > 1u) { a31 += dot(wv, x1); }
				if (B > 2u) { a32 += dot(wv, x2); } if (B > 3u) { a33 += dot(wv, x3); }
				if (B > 4u) { a34 += dot(wv, x4); } if (B > 5u) { a35 += dot(wv, x5); }
				if (B > 6u) { a36 += dot(wv, x6); } if (B > 7u) { a37 += dot(wv, x7); }
			}
		}
	}
	let s00 = subgroupAdd(a00); let s01 = subgroupAdd(a01); let s02 = subgroupAdd(a02); let s03 = subgroupAdd(a03);
	let s04 = subgroupAdd(a04); let s05 = subgroupAdd(a05); let s06 = subgroupAdd(a06); let s07 = subgroupAdd(a07);
	let s10 = subgroupAdd(a10); let s11 = subgroupAdd(a11); let s12 = subgroupAdd(a12); let s13 = subgroupAdd(a13);
	let s14 = subgroupAdd(a14); let s15 = subgroupAdd(a15); let s16 = subgroupAdd(a16); let s17 = subgroupAdd(a17);
	let s20 = subgroupAdd(a20); let s21 = subgroupAdd(a21); let s22 = subgroupAdd(a22); let s23 = subgroupAdd(a23);
	let s24 = subgroupAdd(a24); let s25 = subgroupAdd(a25); let s26 = subgroupAdd(a26); let s27 = subgroupAdd(a27);
	let s30 = subgroupAdd(a30); let s31 = subgroupAdd(a31); let s32 = subgroupAdd(a32); let s33 = subgroupAdd(a33);
	let s34 = subgroupAdd(a34); let s35 = subgroupAdd(a35); let s36 = subgroupAdd(a36); let s37 = subgroupAdd(a37);
	if (numSg == 1u) {
		if (sgLane == 0u) {
			if (B > 0u) { Y[o0] = s00; } if (B > 1u) { Y[p.rows + o0] = s01; } if (B > 2u) { Y[2u * p.rows + o0] = s02; } if (B > 3u) { Y[3u * p.rows + o0] = s03; }
			if (B > 4u) { Y[4u * p.rows + o0] = s04; } if (B > 5u) { Y[5u * p.rows + o0] = s05; } if (B > 6u) { Y[6u * p.rows + o0] = s06; } if (B > 7u) { Y[7u * p.rows + o0] = s07; }
			if (o1 < p.rows) {
				if (B > 0u) { Y[o1] = s10; } if (B > 1u) { Y[p.rows + o1] = s11; } if (B > 2u) { Y[2u * p.rows + o1] = s12; } if (B > 3u) { Y[3u * p.rows + o1] = s13; }
				if (B > 4u) { Y[4u * p.rows + o1] = s14; } if (B > 5u) { Y[5u * p.rows + o1] = s15; } if (B > 6u) { Y[6u * p.rows + o1] = s16; } if (B > 7u) { Y[7u * p.rows + o1] = s17; }
			}
			if (o2 < p.rows) {
				if (B > 0u) { Y[o2] = s20; } if (B > 1u) { Y[p.rows + o2] = s21; } if (B > 2u) { Y[2u * p.rows + o2] = s22; } if (B > 3u) { Y[3u * p.rows + o2] = s23; }
				if (B > 4u) { Y[4u * p.rows + o2] = s24; } if (B > 5u) { Y[5u * p.rows + o2] = s25; } if (B > 6u) { Y[6u * p.rows + o2] = s26; } if (B > 7u) { Y[7u * p.rows + o2] = s27; }
			}
			if (o3 < p.rows) {
				if (B > 0u) { Y[o3] = s30; } if (B > 1u) { Y[p.rows + o3] = s31; } if (B > 2u) { Y[2u * p.rows + o3] = s32; } if (B > 3u) { Y[3u * p.rows + o3] = s33; }
				if (B > 4u) { Y[4u * p.rows + o3] = s34; } if (B > 5u) { Y[5u * p.rows + o3] = s35; } if (B > 6u) { Y[6u * p.rows + o3] = s36; } if (B > 7u) { Y[7u * p.rows + o3] = s37; }
			}
		}
		return;
	}
	if (sgLane == 0u && sgId < 16u) {
		let sb0 = sgId * 32u;
		sh[sb0] = s00; sh[sb0 + 1u] = s01; sh[sb0 + 2u] = s02; sh[sb0 + 3u] = s03; sh[sb0 + 4u] = s04; sh[sb0 + 5u] = s05; sh[sb0 + 6u] = s06; sh[sb0 + 7u] = s07;
		sh[sb0 + 8u] = s10; sh[sb0 + 9u] = s11; sh[sb0 + 10u] = s12; sh[sb0 + 11u] = s13; sh[sb0 + 12u] = s14; sh[sb0 + 13u] = s15; sh[sb0 + 14u] = s16; sh[sb0 + 15u] = s17;
		sh[sb0 + 16u] = s20; sh[sb0 + 17u] = s21; sh[sb0 + 18u] = s22; sh[sb0 + 19u] = s23; sh[sb0 + 20u] = s24; sh[sb0 + 21u] = s25; sh[sb0 + 22u] = s26; sh[sb0 + 23u] = s27;
		sh[sb0 + 24u] = s30; sh[sb0 + 25u] = s31; sh[sb0 + 26u] = s32; sh[sb0 + 27u] = s33; sh[sb0 + 28u] = s34; sh[sb0 + 29u] = s35; sh[sb0 + 30u] = s36; sh[sb0 + 31u] = s37;
	}
	workgroupBarrier();
	if (lid.x < 32u) {
		let r = lid.x >> 3u;
		let b = lid.x & 7u;
		let oo = o0 + r;
		if (oo < p.rows && b < B) {
			let nSg = min(numSg, 16u);
			var sum = 0.0;
			for (var s = 0u; s < nSg; s++) { sum += sh[s * 32u + lid.x]; }
			Y[b * p.rows + oo] = sum;
		}
	}
}`;

/** Q8_G64 block matmul (1 row/WG, cols % 64 == 0, cos >= 0.99998 vs BF16, 1.88x smaller) for conv & selector projections. */
export const DF2_Q8_MATMUL_WGSL = /* wgsl */ `struct P { rows: u32, cols: u32, B: u32, _p: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> WData: array<u32>;
@group(0) @binding(2) var<storage, read> WMeta: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
var<workgroup> sh: array<f32, 2048>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let o = wg.x;
	let B = min(p.B, 8u);
	if (B == 0u || o >= p.rows || p.cols < 64u || (p.cols & 63u) != 0u) { return; }
	let c4 = p.cols >> 2u;
	let gpr = p.cols >> 6u;
	var acc: array<f32, 8>;
	for (var c = lid.x; c < c4; c += 256u) {
		let sb = unpack2x16float(WMeta[o * gpr + (c >> 4u)]);
		let wv = unpack4x8unorm(WData[o * c4 + c]) * sb.x + vec4<f32>(sb.y);
		for (var b = 0u; b < 8u; b++) { if (b < B) { acc[b] += dot(wv, X[b * c4 + c]); } }
	}
	for (var b = 0u; b < 8u; b++) { sh[b * 256u + lid.x] = acc[b]; }
	workgroupBarrier();
	for (var s = 128u; s > 0u; s >>= 1u) {
		if (lid.x < s) { for (var b = 0u; b < 8u; b++) { sh[b * 256u + lid.x] += sh[b * 256u + lid.x + s]; } }
		workgroupBarrier();
	}
	if (lid.x < B) { Y[lid.x * p.rows + o] = sh[lid.x * 256u]; }
}`;

/**
 * Subgroup-reduced 8-row/WG Q8_G64 block matmul (WG=256, 32 lanes/row, zero barriers on 32-lane
 * subgroups with WGSL 15.5 runtime fallback to shRed[256] when sgSize != 32 or numSg != 8).
 * Dispatch: ceil(rows / 8) workgroups, requires cols % 64 == 0.
 */
export const DF2_Q8_MATMUL_SG_WGSL = /* wgsl */ `enable subgroups;
requires subgroup_id;
diagnostic(off, subgroup_uniformity);
struct P { rows: u32, cols: u32, B: u32, _p: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> WData: array<u32>;
@group(0) @binding(2) var<storage, read> WMeta: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
var<workgroup> sh: array<f32, 256>;
@compute @workgroup_size(256)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_invocation_id) sgLane: u32,
	@builtin(subgroup_id) sgId: u32,
	@builtin(subgroup_size) sgSize: u32,
	@builtin(num_subgroups) numSg: u32,
) {
	let B = min(p.B, 8u);
	if (B == 0u || p.rows == 0u || p.cols < 64u || (p.cols & 63u) != 0u) { return; }
	let c4 = p.cols >> 2u;
	let gpr = p.cols >> 6u;
	let fullSg = sgSize == 32u && numSg == 8u;
	let rowInWg = select(lid.x >> 5u, sgId, fullSg);
	let lane = select(lid.x & 31u, sgLane, fullSg);
	let o = wg.x * ${DF2_Q8_SG_ROWS_PER_WG}u + rowInWg;
	var a0 = 0.0; var a1 = 0.0; var a2 = 0.0; var a3 = 0.0;
	var a4 = 0.0; var a5 = 0.0; var a6 = 0.0; var a7 = 0.0;
	if (o < p.rows) {
		let wOff = o * c4;
		let mOff = o * gpr;
		if (B == 8u) {
			for (var c = lane; c < c4; c += 32u) {
				let sb = unpack2x16float(WMeta[mOff + (c >> 4u)]);
				let wv = unpack4x8unorm(WData[wOff + c]) * sb.x + vec4<f32>(sb.y);
				a0 += dot(wv, X[c]);
				a1 += dot(wv, X[c4 + c]);
				a2 += dot(wv, X[2u * c4 + c]);
				a3 += dot(wv, X[3u * c4 + c]);
				a4 += dot(wv, X[4u * c4 + c]);
				a5 += dot(wv, X[5u * c4 + c]);
				a6 += dot(wv, X[6u * c4 + c]);
				a7 += dot(wv, X[7u * c4 + c]);
			}
		} else if (B == 7u) {
			for (var c = lane; c < c4; c += 32u) {
				let sb = unpack2x16float(WMeta[mOff + (c >> 4u)]);
				let wv = unpack4x8unorm(WData[wOff + c]) * sb.x + vec4<f32>(sb.y);
				a0 += dot(wv, X[c]);
				a1 += dot(wv, X[c4 + c]);
				a2 += dot(wv, X[2u * c4 + c]);
				a3 += dot(wv, X[3u * c4 + c]);
				a4 += dot(wv, X[4u * c4 + c]);
				a5 += dot(wv, X[5u * c4 + c]);
				a6 += dot(wv, X[6u * c4 + c]);
			}
		} else {
			for (var c = lane; c < c4; c += 32u) {
				let sb = unpack2x16float(WMeta[mOff + (c >> 4u)]);
				let wv = unpack4x8unorm(WData[wOff + c]) * sb.x + vec4<f32>(sb.y);
				if (B > 0u) { a0 += dot(wv, X[c]); }
				if (B > 1u) { a1 += dot(wv, X[c4 + c]); }
				if (B > 2u) { a2 += dot(wv, X[2u * c4 + c]); }
				if (B > 3u) { a3 += dot(wv, X[3u * c4 + c]); }
				if (B > 4u) { a4 += dot(wv, X[4u * c4 + c]); }
				if (B > 5u) { a5 += dot(wv, X[5u * c4 + c]); }
				if (B > 6u) { a6 += dot(wv, X[6u * c4 + c]); }
				if (B > 7u) { a7 += dot(wv, X[7u * c4 + c]); }
			}
		}
	}
	if (fullSg) {
		let s0 = subgroupAdd(a0); let s1 = subgroupAdd(a1); let s2 = subgroupAdd(a2); let s3 = subgroupAdd(a3);
		let s4 = subgroupAdd(a4); let s5 = subgroupAdd(a5); let s6 = subgroupAdd(a6); let s7 = subgroupAdd(a7);
		if (lane == 0u && o < p.rows) {
			if (B > 0u) { Y[o] = s0; }
			if (B > 1u) { Y[p.rows + o] = s1; }
			if (B > 2u) { Y[2u * p.rows + o] = s2; }
			if (B > 3u) { Y[3u * p.rows + o] = s3; }
			if (B > 4u) { Y[4u * p.rows + o] = s4; }
			if (B > 5u) { Y[5u * p.rows + o] = s5; }
			if (B > 6u) { Y[6u * p.rows + o] = s6; }
			if (B > 7u) { Y[7u * p.rows + o] = s7; }
		}
		return;
	}
	var acc = array<f32, 8>(a0, a1, a2, a3, a4, a5, a6, a7);
	for (var b = 0u; b < B; b++) {
		sh[lid.x] = acc[b];
		workgroupBarrier();
		if (lane < 16u) { sh[lid.x] += sh[lid.x + 16u]; }
		workgroupBarrier();
		if (lane < 8u) { sh[lid.x] += sh[lid.x + 8u]; }
		workgroupBarrier();
		if (lane < 4u) { sh[lid.x] += sh[lid.x + 4u]; }
		workgroupBarrier();
		if (lane < 2u) { sh[lid.x] += sh[lid.x + 2u]; }
		workgroupBarrier();
		if (lane == 0u && o < p.rows) { Y[b * p.rows + o] = sh[lid.x] + sh[lid.x + 1u]; }
		workgroupBarrier();
	}
}`;

const DF2_SWIGLU_WGSL = /* wgsl */ `@group(0) @binding(0) var<storage, read> GU: array<f32>;
@group(0) @binding(1) var<storage, read_write> Act: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let i = gid.x;
	let r = gid.y;
	if (i >= ${DFLASH2_INTER}u) { return; }
	let g = GU[r * ${DF2_GU}u + i];
	let u = GU[r * ${DF2_GU}u + ${DFLASH2_INTER}u + i];
	Act[r * ${DFLASH2_INTER}u + i] = g / (1.0 + exp(-g)) * u;
}`;

/** Top-16 selection helper body: each of 256 threads holds up to NPER (value, id) pairs in registers. */
function df2TopKBody(nPer: number): string {
	return /* wgsl */ `
	var bestV: f32; var bestI: u32; var bestS: u32;
	for (var round = 0u; round < 16u; round++) {
		bestV = -3.4028234663852886e38; bestI = 0xffffffffu; bestS = 0u;
		for (var k = 0u; k < ${nPer}u; k++) {
			let v = vals[k]; let id = ids[k];
			if (v > bestV || (v == bestV && id < bestI)) { bestV = v; bestI = id; bestS = k; }
		}
		shV[t] = bestV; shI[t] = bestI;
		workgroupBarrier();
		for (var s = 128u; s > 0u; s >>= 1u) {
			if (t < s) {
				let ov = shV[t + s]; let oi = shI[t + s];
				if (ov > shV[t] || (ov == shV[t] && oi < shI[t])) { shV[t] = ov; shI[t] = oi; }
			}
			workgroupBarrier();
		}
		let winV = shV[0]; let winI = shI[0];
		if (t == 0u) { outV[round] = winV; outI[round] = winI; }
		if (bestI == winI && bestV == winV && winI != 0xffffffffu) { vals[bestS] = -3.4028234663852886e38; ids[bestS] = 0xffffffffu; }
		workgroupBarrier();
	}`;
}

/** Stage 1: per (chunk of 2048 ids, slot) top-16 of Logits [7, stride] -> Cand1 (id, value) [7, nChunk1, 16]. */
const DF2_TOPK1_WGSL = /* wgsl */ `struct P { valid: u32, stride: u32, nChunk: u32, _p: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> C1V: array<f32>;
@group(0) @binding(3) var<storage, read_write> C1I: array<u32>;
var<workgroup> shV: array<f32, 256>;
var<workgroup> shI: array<u32, 256>;
var<workgroup> outV: array<f32, 16>;
var<workgroup> outI: array<u32, 16>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let t = lid.x;
	let chunk = wg.x;
	let slot = wg.y;
	var vals: array<f32, 8>;
	var ids: array<u32, 8>;
	for (var k = 0u; k < 8u; k++) {
		let id = chunk * ${DF2_TOPK_CHUNK}u + k * 256u + t;
		ids[k] = select(0xffffffffu, id, id < p.valid);
		vals[k] = select(-3.4028234663852886e38, Logits[slot * p.stride + min(id, p.valid - 1u)], id < p.valid);
	}
${df2TopKBody(8)}
	if (t < 16u) {
		let o = (slot * p.nChunk + chunk) * 16u + t;
		C1V[o] = outV[t]; C1I[o] = outI[t];
	}
}`;

/** Stage 2: per slot, top-16 of the nChunk1*16 stage-1 candidates -> CandI/CandV [7, 16], descending. */
function df2TopK2WGSL(nChunk: number): string {
	const n = nChunk * 16;
	const nPer = Math.ceil(n / 256);
	return /* wgsl */ `@group(0) @binding(0) var<storage, read> C1V: array<f32>;
@group(0) @binding(1) var<storage, read> C1I: array<u32>;
@group(0) @binding(2) var<storage, read_write> CandV: array<f32>;
@group(0) @binding(3) var<storage, read_write> CandI: array<u32>;
var<workgroup> shV: array<f32, 256>;
var<workgroup> shI: array<u32, 256>;
var<workgroup> outV: array<f32, 16>;
var<workgroup> outI: array<u32, 16>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let t = lid.x;
	let slot = wg.x;
	var vals: array<f32, ${nPer}>;
	var ids: array<u32, ${nPer}>;
	for (var k = 0u; k < ${nPer}u; k++) {
		let i = k * 256u + t;
		let ok = i < ${n}u;
		let src = slot * ${n}u + min(i, ${n - 1}u);
		ids[k] = select(0xffffffffu, C1I[src], ok);
		vals[k] = select(-3.4028234663852886e38, C1V[src], ok);
	}
${df2TopKBody(nPer)}
	if (t < 16u) {
    let absent = outI[t] == 0xffffffffu;
    let fallback = select(outI[0], 0u, outI[0] == 0xffffffffu);
    CandV[slot * 16u + t] = select(outV[t], outV[0], absent);
    CandI[slot * 16u + t] = select(outI[t], fallback, absent);
  }
}`;
}

/** Portable subgroup-0 merge of `numSg` per-subgroup winners in `shV`/`shI`, exact (val desc, id asc) + signed-zero bits. */
const DF2_TOPK_SG0_MERGE_WGSL = /* wgsl */ `		if (sgId == 0u) {
			var sv = -3.4028234663852886e38;
			var si = 0xffffffffu;
			if (numSg <= sgSize) {
				if (sgLane < numSg) { sv = shV[sgLane]; si = shI[sgLane]; }
			} else {
				for (var s = sgLane; s < numSg; s += sgSize) {
					let v = shV[s]; let id = shI[s];
					if (v > sv || (v == sv && id < si)) { sv = v; si = id; }
				}
			}
			let gMax = subgroupMax(sv);
			let gMinI = subgroupMin(select(0xffffffffu, si, sv == gMax));
			let gBits = subgroupOr(select(0u, bitcast<u32>(sv), si == gMinI && sv == gMax));
			if (sgLane == 0u) {
				let bv = bitcast<f32>(gBits);
				winVB = bv; winIB = gMinI;
				outV[round] = bv; outI[round] = gMinI;
			}
		}`;

/** Subgroup-accelerated top-16 selection body: 2 barriers/round, parallel subgroup-0 merge, exact (val desc, id asc) tie-breaking. */
function df2TopKBodySg(nPer: number): string {
	return /* wgsl */ `
	for (var round = 0u; round < 16u; round++) {
		let sgMaxV = subgroupMax(bestV);
		let sgMinI = subgroupMin(select(0xffffffffu, bestI, bestV == sgMaxV));
		// Keep the score bits from the selected ID, including signed zero.
		let winnerBits = subgroupOr(select(0u, bitcast<u32>(bestV), bestI == sgMinI && bestV == sgMaxV));
		if (sgLane == 0u) { shV[sgId] = bitcast<f32>(winnerBits); shI[sgId] = sgMinI; }
		workgroupBarrier();
${DF2_TOPK_SG0_MERGE_WGSL}
		workgroupBarrier();
		let winV = winVB; let winI = winIB;
		if (bestI == winI && bestV == winV && winI != 0xffffffffu) {
			vals[bestS] = -3.4028234663852886e38; ids[bestS] = 0xffffffffu;
			bestV = -3.4028234663852886e38; bestI = 0xffffffffu; bestS = 0u;
			for (var k = 0u; k < ${nPer}u; k++) {
				let v = vals[k]; let id = ids[k];
				if (v > bestV || (v == bestV && id < bestI)) { bestV = v; bestI = id; bestS = k; }
			}
		}
	}`;
}

/** Stage 1 (subgroup_id fast path, register-resident scalars): per (chunk of 2048 ids, slot) top-16 of Logits [7, stride] -> Cand1 [7, nChunk1, 16]. */
const DF2_TOPK1_SG_WGSL = /* wgsl */ `enable subgroups;
requires subgroup_id;
diagnostic(off, subgroup_uniformity);
struct P { valid: u32, stride: u32, nChunk: u32, _p: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> C1V: array<f32>;
@group(0) @binding(3) var<storage, read_write> C1I: array<u32>;
var<workgroup> shV: array<f32, 64>;
var<workgroup> shI: array<u32, 64>;
var<workgroup> winVB: f32;
var<workgroup> winIB: u32;
var<workgroup> outV: array<f32, 16>;
var<workgroup> outI: array<u32, 16>;
@compute @workgroup_size(256)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_invocation_id) sgLane: u32,
	@builtin(subgroup_id) sgId: u32,
	@builtin(subgroup_size) sgSize: u32,
	@builtin(num_subgroups) numSg: u32,
) {
	let t = lid.x;
	let chunk = wg.x;
	let slot = wg.y;
	let base = slot * p.stride;
	let last = p.valid - 1u;
	let cBase = chunk * ${DF2_TOPK_CHUNK}u + t;
	let id0 = cBase; let ok0 = id0 < p.valid;
	let id1 = cBase + 256u; let ok1 = id1 < p.valid;
	let id2 = cBase + 512u; let ok2 = id2 < p.valid;
	let id3 = cBase + 768u; let ok3 = id3 < p.valid;
	let id4 = cBase + 1024u; let ok4 = id4 < p.valid;
	let id5 = cBase + 1280u; let ok5 = id5 < p.valid;
	let id6 = cBase + 1536u; let ok6 = id6 < p.valid;
	let id7 = cBase + 1792u; let ok7 = id7 < p.valid;
	var i0 = select(0xffffffffu, id0, ok0); var v0 = select(-3.4028234663852886e38, Logits[base + min(id0, last)], ok0);
	var i1 = select(0xffffffffu, id1, ok1); var v1 = select(-3.4028234663852886e38, Logits[base + min(id1, last)], ok1);
	var i2 = select(0xffffffffu, id2, ok2); var v2 = select(-3.4028234663852886e38, Logits[base + min(id2, last)], ok2);
	var i3 = select(0xffffffffu, id3, ok3); var v3 = select(-3.4028234663852886e38, Logits[base + min(id3, last)], ok3);
	var i4 = select(0xffffffffu, id4, ok4); var v4 = select(-3.4028234663852886e38, Logits[base + min(id4, last)], ok4);
	var i5 = select(0xffffffffu, id5, ok5); var v5 = select(-3.4028234663852886e38, Logits[base + min(id5, last)], ok5);
	var i6 = select(0xffffffffu, id6, ok6); var v6 = select(-3.4028234663852886e38, Logits[base + min(id6, last)], ok6);
	var i7 = select(0xffffffffu, id7, ok7); var v7 = select(-3.4028234663852886e38, Logits[base + min(id7, last)], ok7);
	var bestV = -3.4028234663852886e38; var bestI = 0xffffffffu;
	if (v0 > bestV || (v0 == bestV && i0 < bestI)) { bestV = v0; bestI = i0; }
	if (v1 > bestV || (v1 == bestV && i1 < bestI)) { bestV = v1; bestI = i1; }
	if (v2 > bestV || (v2 == bestV && i2 < bestI)) { bestV = v2; bestI = i2; }
	if (v3 > bestV || (v3 == bestV && i3 < bestI)) { bestV = v3; bestI = i3; }
	if (v4 > bestV || (v4 == bestV && i4 < bestI)) { bestV = v4; bestI = i4; }
	if (v5 > bestV || (v5 == bestV && i5 < bestI)) { bestV = v5; bestI = i5; }
	if (v6 > bestV || (v6 == bestV && i6 < bestI)) { bestV = v6; bestI = i6; }
	if (v7 > bestV || (v7 == bestV && i7 < bestI)) { bestV = v7; bestI = i7; }
	for (var round = 0u; round < 16u; round++) {
		let sgMaxV = subgroupMax(bestV);
		let sgMinI = subgroupMin(select(0xffffffffu, bestI, bestV == sgMaxV));
		// Keep the score bits from the selected ID, including signed zero.
		let winnerBits = subgroupOr(select(0u, bitcast<u32>(bestV), bestI == sgMinI && bestV == sgMaxV));
		if (sgLane == 0u) { shV[sgId] = bitcast<f32>(winnerBits); shI[sgId] = sgMinI; }
		workgroupBarrier();
${DF2_TOPK_SG0_MERGE_WGSL}
		workgroupBarrier();
		let winV = winVB; let winI = winIB;
		if (bestI == winI && bestV == winV && winI != 0xffffffffu) {
			if (i0 == winI) { v0 = -3.4028234663852886e38; i0 = 0xffffffffu; }
			else if (i1 == winI) { v1 = -3.4028234663852886e38; i1 = 0xffffffffu; }
			else if (i2 == winI) { v2 = -3.4028234663852886e38; i2 = 0xffffffffu; }
			else if (i3 == winI) { v3 = -3.4028234663852886e38; i3 = 0xffffffffu; }
			else if (i4 == winI) { v4 = -3.4028234663852886e38; i4 = 0xffffffffu; }
			else if (i5 == winI) { v5 = -3.4028234663852886e38; i5 = 0xffffffffu; }
			else if (i6 == winI) { v6 = -3.4028234663852886e38; i6 = 0xffffffffu; }
			else { v7 = -3.4028234663852886e38; i7 = 0xffffffffu; }
			bestV = -3.4028234663852886e38; bestI = 0xffffffffu;
			if (v0 > bestV || (v0 == bestV && i0 < bestI)) { bestV = v0; bestI = i0; }
			if (v1 > bestV || (v1 == bestV && i1 < bestI)) { bestV = v1; bestI = i1; }
			if (v2 > bestV || (v2 == bestV && i2 < bestI)) { bestV = v2; bestI = i2; }
			if (v3 > bestV || (v3 == bestV && i3 < bestI)) { bestV = v3; bestI = i3; }
			if (v4 > bestV || (v4 == bestV && i4 < bestI)) { bestV = v4; bestI = i4; }
			if (v5 > bestV || (v5 == bestV && i5 < bestI)) { bestV = v5; bestI = i5; }
			if (v6 > bestV || (v6 == bestV && i6 < bestI)) { bestV = v6; bestI = i6; }
			if (v7 > bestV || (v7 == bestV && i7 < bestI)) { bestV = v7; bestI = i7; }
		}
	}
	if (t < 16u) {
		let o = (slot * p.nChunk + chunk) * 16u + t;
		C1V[o] = outV[t]; C1I[o] = outI[t];
	}
}`;

/** Stage 2 (subgroup_id fast path): per slot, top-16 of the nChunk1*16 stage-1 candidates -> CandI/CandV [7, 16], descending. */
function df2TopK2SgWGSL(nChunk: number): string {
	const n = nChunk * 16;
	const nPer = Math.ceil(n / 256);
	return /* wgsl */ `enable subgroups;
requires subgroup_id;
diagnostic(off, subgroup_uniformity);
@group(0) @binding(0) var<storage, read> C1V: array<f32>;
@group(0) @binding(1) var<storage, read> C1I: array<u32>;
@group(0) @binding(2) var<storage, read_write> CandV: array<f32>;
@group(0) @binding(3) var<storage, read_write> CandI: array<u32>;
var<workgroup> shV: array<f32, 64>;
var<workgroup> shI: array<u32, 64>;
var<workgroup> winVB: f32;
var<workgroup> winIB: u32;
var<workgroup> outV: array<f32, 16>;
var<workgroup> outI: array<u32, 16>;
@compute @workgroup_size(256)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_invocation_id) sgLane: u32,
	@builtin(subgroup_id) sgId: u32,
	@builtin(subgroup_size) sgSize: u32,
	@builtin(num_subgroups) numSg: u32,
) {
	let t = lid.x;
	let slot = wg.x;
	var vals: array<f32, ${nPer}>;
	var ids: array<u32, ${nPer}>;
	var bestV = -3.4028234663852886e38;
	var bestI = 0xffffffffu;
	var bestS = 0u;
	for (var k = 0u; k < ${nPer}u; k++) {
		let i = k * 256u + t;
		let ok = i < ${n}u;
		let src = slot * ${n}u + min(i, ${n - 1}u);
		let idv = select(0xffffffffu, C1I[src], ok);
		let v = select(-3.4028234663852886e38, C1V[src], ok);
		ids[k] = idv;
		vals[k] = v;
		if (v > bestV || (v == bestV && idv < bestI)) { bestV = v; bestI = idv; bestS = k; }
	}
${df2TopKBodySg(nPer)}
	if (t < 16u) {
    let absent = outI[t] == 0xffffffffu;
    let fallback = select(outI[0], 0u, outI[0] == 0xffffffffu);
    CandV[slot * 16u + t] = select(outV[t], outV[0], absent);
    CandI[slot * 16u + t] = select(outI[t], fallback, absent);
  }
}`;
}

/** Map the first n * 16 subset candidate indices back to vocabulary ids in place: CandI[i] = Ids[CandI[i]]. Params [n * 16]. */
const DF2_MAP_CAND_WGSL = /* wgsl */ `struct P { count: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Ids: array<u32>;
@group(0) @binding(2) var<storage, read_write> CandI: array<u32>;
@compute @workgroup_size(${DF2_SLOTS * DFLASH2_TOPK})
fn main(@builtin(local_invocation_id) lid: vec3<u32>) { if (lid.x < p.count) { CandI[lid.x] = Ids[CandI[lid.x]]; } }`;

/** Selector scores: workgroup per slot, thread (p, c). Tiles Pred*HP and Succ into workgroup SRAM (9 KiB) for 16x fewer codebook loads & 0-ULP parity. */
const DF2_SCORES_WGSL = /* wgsl */ `${DF2_DYN_WGSL}
@group(0) @binding(0) var<uniform> d: Dyn;
@group(0) @binding(1) var<storage, read> Pred: array<u32>;
@group(0) @binding(2) var<storage, read> Succ: array<u32>;
@group(0) @binding(3) var<storage, read> HP: array<f32>;
@group(0) @binding(4) var<storage, read> CandI: array<u32>;
@group(0) @binding(5) var<storage, read> CandV: array<f32>;
@group(0) @binding(6) var<storage, read_write> Scores: array<f32>;
var<workgroup> shHp: array<f32, 256>;
var<workgroup> shPredHp: array<f32, 1024>;
var<workgroup> shSucc: array<f32, 1024>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let s = wg.x;
	let pi = lid.x >> 4u;
	let c = lid.x & 15u;
	var predId = d.anchor;
	if (s > 0u) { predId = CandI[(s - 1u) * 16u + pi]; }
	let succLoadId = CandI[s * 16u + pi];
	let pRowBase = predId * 128u;
	let sRowBase = succLoadId * 128u;
	shHp[lid.x] = HP[s * ${DFLASH2_SELECTOR_RANK}u + lid.x];
	workgroupBarrier();
	var acc = 0.0;
	for (var tile = 0u; tile < 4u; tile++) {
		let w0 = tile * 32u + 2u * c;
		let h0 = tile * 64u + 4u * c;
		let shIdx = pi * 64u + 4u * c;
		let pw0 = Pred[pRowBase + w0];
		let pw1 = Pred[pRowBase + w0 + 1u];
		shPredHp[shIdx] = bitcast<f32>(pw0 << 16u) * shHp[h0];
		shPredHp[shIdx + 1u] = bitcast<f32>(pw0 & 0xffff0000u) * shHp[h0 + 1u];
		shPredHp[shIdx + 2u] = bitcast<f32>(pw1 << 16u) * shHp[h0 + 2u];
		shPredHp[shIdx + 3u] = bitcast<f32>(pw1 & 0xffff0000u) * shHp[h0 + 3u];
		let sw0 = Succ[sRowBase + w0];
		let sw1 = Succ[sRowBase + w0 + 1u];
		shSucc[shIdx] = bitcast<f32>(sw0 << 16u);
		shSucc[shIdx + 1u] = bitcast<f32>(sw0 & 0xffff0000u);
		shSucc[shIdx + 2u] = bitcast<f32>(sw1 << 16u);
		shSucc[shIdx + 3u] = bitcast<f32>(sw1 & 0xffff0000u);
		workgroupBarrier();
		let pOff = pi * 64u;
		let sOff = c * 64u;
		for (var k = 0u; k < 64u; k++) {
			acc += shPredHp[pOff + k] * shSucc[sOff + k];
		}
		workgroupBarrier();
	}
	let raw = CandV[s * 16u + c] + acc;
	Scores[(s * 16u + pi) * 16u + c] = ${DFLASH2_SOFTCAP}.0 * tanh(raw / ${DFLASH2_SOFTCAP}.0);
}`;

/**
 * Q4_G64 selector scores: reads packed `[Pred || Succ]` Q4_G64 codebooks (`CbLo4`, `CbMeta`, 6 storage buffers),
 * cutting selector VRAM from 196.3 MiB BF16 to 31.2 MiB (trimmed to `draftVocab`) or 54.9 MiB (full vocab).
 */
export function df2ScoresQ4WGSL(succRowOffset: number, predTrimmed: boolean): string {
	if (!Number.isSafeInteger(succRowOffset) || succRowOffset < 1 || succRowOffset > 0x7fffffff) {
		throw new RangeError(`df2ScoresQ4WGSL: succRowOffset (${succRowOffset}) must be a positive integer`);
	}
	if (typeof predTrimmed !== "boolean") {
		throw new RangeError("df2ScoresQ4WGSL: predTrimmed must be a boolean");
	}
	return /* wgsl */ `${DF2_DYN_WGSL}
@group(0) @binding(0) var<uniform> d: Dyn;
@group(0) @binding(1) var<storage, read> CbLo4: array<u32>;
@group(0) @binding(2) var<storage, read> CbMeta: array<u32>;
@group(0) @binding(3) var<storage, read> HP: array<f32>;
@group(0) @binding(4) var<storage, read> CandI: array<u32>;
@group(0) @binding(5) var<storage, read> CandV: array<f32>;
@group(0) @binding(6) var<storage, read_write> Scores: array<f32>;
var<workgroup> shHp: array<f32, 256>;
var<workgroup> shPredHp: array<f32, 1024>;
var<workgroup> shSucc: array<f32, 1024>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let maxCbRows = min(arrayLength(&CbMeta) / 4u, arrayLength(&CbLo4) / 32u);
	if (maxCbRows == 0u) { return; }
	let s = wg.x;
	let pi = lid.x >> 4u;
	let c = lid.x & 15u;
	var predId = d.anchorPredIdx;
	if (s > 0u) { predId = CandI[(s - 1u) * 16u + pi]; }
	let predMissing = ${predTrimmed ? "(s == 0u && predId == 0xffffffffu)" : "false"};
	let pRow = min(select(predId, 0u, predMissing), maxCbRows - 1u);
	let succLoadId = CandI[s * 16u + pi];
	let sRow = min(${succRowOffset}u + succLoadId, maxCbRows - 1u);
	let wordInGrp = c >> 1u;
	let nibShift = (c & 1u) * 4u;
	shHp[lid.x] = HP[s * ${DFLASH2_SELECTOR_RANK}u + lid.x];
	workgroupBarrier();
	var acc = 0.0;
	for (var tile = 0u; tile < 4u; tile++) {
		let h0 = tile * 64u + 4u * c;
		let shIdx = pi * 64u + 4u * c;
		let pGrp = pRow * 4u + tile;
		let pSb = unpack2x16float(CbMeta[pGrp]);
		let pNibs = (CbLo4[pGrp * 8u + wordInGrp] >> nibShift) & 0x0f0f0f0fu;
		let pV = unpack4x8unorm(pNibs) * (pSb.x * 17.0) + vec4<f32>(pSb.y);
		shPredHp[shIdx] = pV.x * shHp[h0];
		shPredHp[shIdx + 1u] = pV.y * shHp[h0 + 1u];
		shPredHp[shIdx + 2u] = pV.z * shHp[h0 + 2u];
		shPredHp[shIdx + 3u] = pV.w * shHp[h0 + 3u];
		let sGrp = sRow * 4u + tile;
		let sSb = unpack2x16float(CbMeta[sGrp]);
		let sNibs = (CbLo4[sGrp * 8u + wordInGrp] >> nibShift) & 0x0f0f0f0fu;
		let sV = unpack4x8unorm(sNibs) * (sSb.x * 17.0) + vec4<f32>(sSb.y);
		shSucc[shIdx] = sV.x;
		shSucc[shIdx + 1u] = sV.y;
		shSucc[shIdx + 2u] = sV.z;
		shSucc[shIdx + 3u] = sV.w;
		workgroupBarrier();
		let pOff = pi * 64u;
		let sOff = c * 64u;
		for (var k = 0u; k < 64u; k++) {
			acc += shPredHp[pOff + k] * shSucc[sOff + k];
		}
		workgroupBarrier();
	}
	let raw = CandV[s * 16u + c] + select(acc, 0.0, predMissing);
	Scores[(s * 16u + pi) * 16u + c] = ${DFLASH2_SOFTCAP}.0 * tanh(raw / ${DFLASH2_SOFTCAP}.0);
}`;
}

/** BF16 -> Q3_G64 quantizer (4 lo2 + 2 hi1 data u32s + 1 f16 (span, min) meta u32 per 64 weights = 28 B/group) for selector codebooks. */
export const DF2_QUANT_Q3_G64_WGSL = /* wgsl */ `struct QuantParams { rows: u32, cols: u32, srcRowOffset: u32, dstRowOffset: u32 }
@group(0) @binding(0) var<uniform> p: QuantParams;
@group(0) @binding(1) var<storage, read> SrcBf16: array<u32>;
@group(0) @binding(2) var<storage, read_write> Q3Data: array<u32>;
@group(0) @binding(3) var<storage, read_write> Q3Meta: array<u32>;
var<workgroup> sh_min: array<f32, 64>;
var<workgroup> sh_max: array<f32, 64>;
var<workgroup> sh_q: array<u32, 64>;
var<workgroup> sh_meta: u32;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
	let localRow = wg.z * ${DENSE_QUANT_QUANT_TILE_Y}u + wg.y;
	if (localRow >= p.rows) { return; }
	let g = wg.x;
	let groupsPerRow = p.cols >> 6u;
	let srcRow = p.srcRowOffset + localRow;
	let dstRow = p.dstRowOffset + localRow;
	let col = g * 64u + tid;
	let elemIdx = srcRow * p.cols + col;
	let pk = SrcBf16[elemIdx >> 1u];
	let v = clamp(select(bitcast<f32>(pk << 16u), bitcast<f32>(pk & 0xffff0000u), (elemIdx & 1u) != 0u), -32752.0, 32752.0);
	sh_min[tid] = v;
	sh_max[tid] = v;
	workgroupBarrier();
	for (var st = 32u; st > 0u; st >>= 1u) {
		if (tid < st) {
			sh_min[tid] = min(sh_min[tid], sh_min[tid + st]);
			sh_max[tid] = max(sh_max[tid], sh_max[tid + st]);
		}
		workgroupBarrier();
	}
	if (tid == 0u) {
		let lo = sh_min[0];
		let span = sh_max[0] - lo;
		let packed = pack2x16float(vec2<f32>(span, lo));
		sh_meta = packed;
		Q3Meta[dstRow * groupsPerRow + g] = packed;
	}
	workgroupBarrier();
	let sb = unpack2x16float(sh_meta);
	let norm = clamp(select(0.0, (v - sb.y) / sb.x, sb.x > 0.0), 0.0, 1.0);
	sh_q[tid] = u32(floor(norm * 7.0 + 0.5));
	workgroupBarrier();
	let grpBase = (dstRow * groupsPerRow + g) * 6u;
	if (tid < 4u) {
		let base = tid * 16u;
		var word = 0u;
		for (var k = 0u; k < 16u; k++) { word |= (sh_q[base + k] & 3u) << (k * 2u); }
		Q3Data[grpBase + tid] = word;
	}
	if (tid < 2u) {
		let base = tid * 32u;
		var hi = 0u;
		for (var k = 0u; k < 32u; k++) { hi |= ((sh_q[base + k] >> 2u) & 1u) << k; }
		Q3Data[grpBase + 4u + tid] = hi;
	}
}`;

/**
 * Q3_G64 selector scores: reads packed `[Pred || Succ]` Q3_G64 codebooks (`CbData`, `CbMeta`, 6 storage buffers),
 * cutting selector VRAM from 196.3 MiB BF16 to 24.28 MiB (trimmed to `draftVocab`) or 42.7 MiB (full vocab).
 */
export function df2ScoresQ3WGSL(succRowOffset: number, predTrimmed: boolean): string {
	if (!Number.isSafeInteger(succRowOffset) || succRowOffset < 1 || succRowOffset > 0x7fffffff) {
		throw new RangeError(`df2ScoresQ3WGSL: succRowOffset (${succRowOffset}) must be a positive integer`);
	}
	if (typeof predTrimmed !== "boolean") {
		throw new RangeError("df2ScoresQ3WGSL: predTrimmed must be a boolean");
	}
	return /* wgsl */ `${DF2_DYN_WGSL}
@group(0) @binding(0) var<uniform> d: Dyn;
@group(0) @binding(1) var<storage, read> CbData: array<u32>;
@group(0) @binding(2) var<storage, read> CbMeta: array<u32>;
@group(0) @binding(3) var<storage, read> HP: array<f32>;
@group(0) @binding(4) var<storage, read> CandI: array<u32>;
@group(0) @binding(5) var<storage, read> CandV: array<f32>;
@group(0) @binding(6) var<storage, read_write> Scores: array<f32>;
var<workgroup> shHp: array<f32, 256>;
var<workgroup> shPredHp: array<f32, 1024>;
var<workgroup> shSucc: array<f32, 1024>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let maxCbRows = min(arrayLength(&CbMeta) / 4u, arrayLength(&CbData) / 24u);
	if (maxCbRows == 0u) { return; }
	let s = wg.x;
	let pi = lid.x >> 4u;
	let c = lid.x & 15u;
	var predId = d.anchorPredIdx;
	if (s > 0u) { predId = CandI[(s - 1u) * 16u + pi]; }
	let predMissing = ${predTrimmed ? "(s == 0u && predId == 0xffffffffu)" : "false"};
	let pRow = min(select(predId, 0u, predMissing), maxCbRows - 1u);
	let succLoadId = CandI[s * 16u + pi];
	let sRow = min(${succRowOffset}u + succLoadId, maxCbRows - 1u);
	let wordInGrp = c >> 2u;
	let byteShift = (c & 3u) * 8u;
	let hiWordOff = 4u + (c >> 3u);
	let hiShift = (c & 7u) * 4u;
	shHp[lid.x] = HP[s * ${DFLASH2_SELECTOR_RANK}u + lid.x];
	workgroupBarrier();
	var acc = 0.0;
	for (var tile = 0u; tile < 4u; tile++) {
		let h0 = tile * 64u + 4u * c;
		let shIdx = pi * 64u + 4u * c;
		let pGrp = pRow * 4u + tile;
		let pSb = unpack2x16float(CbMeta[pGrp]);
		let pLo = (CbData[pGrp * 6u + wordInGrp] >> byteShift) & 0xffu;
		let pHi = (CbData[pGrp * 6u + hiWordOff] >> hiShift) & 0xfu;
		let pSc = pSb.x * (1.0 / 7.0);
		let pV = vec4<f32>(
			f32((pLo & 3u) | ((pHi & 1u) << 2u)),
			f32(((pLo >> 2u) & 3u) | ((pHi & 2u) << 1u)),
			f32(((pLo >> 4u) & 3u) | (pHi & 4u)),
			f32(((pLo >> 6u) & 3u) | ((pHi & 8u) >> 1u)),
		) * pSc + vec4<f32>(pSb.y);
		shPredHp[shIdx] = pV.x * shHp[h0];
		shPredHp[shIdx + 1u] = pV.y * shHp[h0 + 1u];
		shPredHp[shIdx + 2u] = pV.z * shHp[h0 + 2u];
		shPredHp[shIdx + 3u] = pV.w * shHp[h0 + 3u];
		let sGrp = sRow * 4u + tile;
		let sSb = unpack2x16float(CbMeta[sGrp]);
		let sLo = (CbData[sGrp * 6u + wordInGrp] >> byteShift) & 0xffu;
		let sHi = (CbData[sGrp * 6u + hiWordOff] >> hiShift) & 0xfu;
		let sSc = sSb.x * (1.0 / 7.0);
		let sV = vec4<f32>(
			f32((sLo & 3u) | ((sHi & 1u) << 2u)),
			f32(((sLo >> 2u) & 3u) | ((sHi & 2u) << 1u)),
			f32(((sLo >> 4u) & 3u) | (sHi & 4u)),
			f32(((sLo >> 6u) & 3u) | ((sHi & 8u) >> 1u)),
		) * sSc + vec4<f32>(sSb.y);
		shSucc[shIdx] = sV.x;
		shSucc[shIdx + 1u] = sV.y;
		shSucc[shIdx + 2u] = sV.z;
		shSucc[shIdx + 3u] = sV.w;
		workgroupBarrier();
		let pOff = pi * 64u;
		let sOff = c * 64u;
		for (var k = 0u; k < 64u; k++) {
			acc += shPredHp[pOff + k] * shSucc[sOff + k];
		}
		workgroupBarrier();
	}
	let raw = CandV[s * 16u + c] + select(acc, 0.0, predMissing);
	Scores[(s * 16u + pi) * 16u + c] = ${DFLASH2_SOFTCAP}.0 * tanh(raw / ${DFLASH2_SOFTCAP}.0);
}`;
}

/** Greedy chain walk over the lattice -> OutTok[0..numDraft-1]. */
const DF2_WALK_WGSL = /* wgsl */ `${DF2_DYN_WGSL}
@group(0) @binding(0) var<uniform> d: Dyn;
@group(0) @binding(1) var<storage, read> Scores: array<f32>;
@group(0) @binding(2) var<storage, read> CandI: array<u32>;
@group(0) @binding(3) var<storage, read_write> OutTok: array<u32>;
@compute @workgroup_size(1)
fn main() {
	var idx = 0u;
	for (var s = 0u; s < d.numDraft; s++) {
		let rowBase = (s * 16u + select(idx, 0u, s == 0u)) * 16u;
		var bv = Scores[rowBase];
		// A NaN seed would make every later comparison fail. Match the CPU walk's fallback.
		if ((bitcast<u32>(bv) & 0x7fffffffu) > 0x7f800000u) { bv = -3.4028234663852886e38; }
		var bi = 0u;
		for (var c = 1u; c < 16u; c++) { let v = Scores[rowBase + c]; if (v > bv) { bv = v; bi = c; } }
		idx = bi;
		OutTok[s] = CandI[s * 16u + idx];
	}
}`;

/**
 * The walk for sampled turns: each compared score gets the target's noise (`inkling-sampling.ts`) for that
 * candidate's vocabulary id, so the chain follows the target's sampled picks. Slot s predicts `sp.basePos + s`.
 * Sample params are binding 4. Built from the greedy walk, so the two differ only by the noise.
 */
function df2SampledWalkWGSL(): string {
	const once = (text: string, from: string, to: string): string => {
		const n = text.split(from).length - 1;
		if (n !== 1) throw new Error(`df2SampledWalkWGSL: expected 1 x ${JSON.stringify(from)}, found ${n}`);
		return text.split(from).join(to);
	};
	const binding = "@group(0) @binding(3) var<storage, read_write> OutTok: array<u32>;";
	let t = once(DF2_WALK_WGSL, binding, `${binding}\n${sampleParamsWGSL(4)}`);
	t = once(t, "\t\tvar bv = Scores[rowBase];\n",
		"\t\tlet rowKey = smpl_row_key(sp.seed, sp.basePos + s);\n\t\tvar bv = Scores[rowBase] + sp.temperature * smpl_gumbel(rowKey, CandI[s * 16u]);\n");
	return once(t, "let v = Scores[rowBase + c];", "let v = Scores[rowBase + c] + sp.temperature * smpl_gumbel(rowKey, CandI[s * 16u + c]);");
}

/**
 * Gather ONLY the winning tree branch's rows from one target tap buffer `[width, H]` into contiguous
 * depth-ordered slots of `DstTaps[width, numTaps, H]` (`DstTaps[(depth * numTaps + tapIdx) * H + i]`).
 * Handles all 30,161 / 46,233 non-contiguous tree branches on GPU with zero CPU readback; strict no-op on rejected tree.
 * Storage buffers: 4. Dispatch: (ceil(hiddenSize / 64), width, 1), @workgroup_size(64).
 */
export const DF2_TREE_GATHER_TAPS_WGSL = /* wgsl */ `
struct TreeGatherParams { width: u32, tapIdx: u32, hiddenSize: u32, numTaps: u32 }
@group(0) @binding(0) var<uniform> p: TreeGatherParams;
@group(0) @binding(1) var<storage, read> AcceptState: array<u32, 16>;
@group(0) @binding(2) var<storage, read> Meta: array<u32, 9>;
@group(0) @binding(3) var<storage, read> SrcTap: array<f32>;
@group(0) @binding(4) var<storage, read_write> DstTaps: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let col = gid.x;
	let row = gid.y;
	if (p.width == 0u || p.width > 8u || p.hiddenSize == 0u || p.numTaps == 0u || p.tapIdx >= p.numTaps) { return; }
	if (col >= p.hiddenSize || row >= p.width) { return; }
	if (AcceptState[0] != p.width || Meta[8] != p.width) { return; }
	let winner = AcceptState[1];
	if (winner >= p.width) { return; }
	if (p.width > arrayLength(&SrcTap) / p.hiddenSize || p.width > (arrayLength(&DstTaps) / p.hiddenSize) / p.numTaps) { return; }
	let mask = (Meta[winner] >> 12u) & 255u;
	if ((mask & (1u << row)) == 0u) { return; }
	let depth = (Meta[row] >> 20u) & 7u;
	if (depth >= p.width) { return; }
	DstTaps[(depth * p.numTaps + p.tapIdx) * p.hiddenSize + col] = SrcTap[row * p.hiddenSize + col];
}`;

export function df2TreeGatherTapsParams(
	width: number,
	tapIdx: number,
	hiddenSize = DFLASH2_HIDDEN,
	numTaps = DFLASH2_TAPS,
): ArrayBuffer {
	if (!Number.isInteger(width) || width < 1 || width > DFLASH_TREE_MAX_WIDTH) {
		throw new RangeError(`width (${width}) must be an integer in [1, ${DFLASH_TREE_MAX_WIDTH}]`);
	}
	if (!Number.isInteger(numTaps) || numTaps < 1 || numTaps > 64) {
		throw new RangeError(`numTaps (${numTaps}) must be an integer in [1, 64]`);
	}
	if (!Number.isInteger(tapIdx) || tapIdx < 0 || tapIdx >= numTaps) {
		throw new RangeError(`tapIdx (${tapIdx}) must be an integer in [0, ${numTaps - 1}]`);
	}
	if (!Number.isInteger(hiddenSize) || hiddenSize < 1 || hiddenSize > 0x7fffffff) {
		throw new RangeError(`hiddenSize (${hiddenSize}) must be a positive integer`);
	}
	const ab = new ArrayBuffer(16);
	new Uint32Array(ab).set([width, tapIdx, hiddenSize, numTaps]);
	return ab;
}

/**
 * Host suffix n-gram matcher for prompt-copy draft merging (mirrors mlx-serve's COPY_IDS).
 * Searches backwards across the most recent `scanWindow` tokens for the longest suffix of `history`
 * in `[minMatchLen, maxMatchLen]` that recurs earlier, returning up to `maxCopyLen` continuation tokens (< vocab).
 */
export function matchPromptCopySuffix(
	history: ArrayLike<number>,
	opts: { maxCopyLen?: number; minMatchLen?: number; maxMatchLen?: number; scanWindow?: number; vocab?: number } = {},
): Uint32Array {
	const maxCopyLen = opts.maxCopyLen ?? DFLASH_TREE_MAX_DRAFT_DEPTH;
	const minMatchLen = opts.minMatchLen ?? 2;
	const maxMatchLen = opts.maxMatchLen ?? 4;
	const scanWindow = opts.scanWindow ?? 8192;
	const vocab = opts.vocab ?? DFLASH2_VOCAB;
	if (!Number.isInteger(maxCopyLen) || maxCopyLen < 0 || maxCopyLen > DFLASH_TREE_MAX_DRAFT_DEPTH) {
		throw new RangeError(`maxCopyLen (${maxCopyLen}) must be in 0..${DFLASH_TREE_MAX_DRAFT_DEPTH}`);
	}
	if (!Number.isInteger(minMatchLen) || minMatchLen < 1 || !Number.isInteger(maxMatchLen) || maxMatchLen < minMatchLen) {
		throw new RangeError(`invalid match length range [${minMatchLen}, ${maxMatchLen}]`);
	}
	if (!Number.isInteger(scanWindow) || scanWindow < 1) {
		throw new RangeError(`scanWindow (${scanWindow}) must be >= 1`);
	}
	const len = history.length;
	if (len <= minMatchLen || maxCopyLen < 1) return new Uint32Array(0);
	const lo = Math.max(0, len - scanWindow);
	const topN = Math.min(maxMatchLen, len - 1);
	let best = minMatchLen - 1;
	let continuation = 0;
	const finalToken = history[len - 1];
	// For each possible continuation, compare backwards to find its longest suffix match.
	// A newer continuation wins ties because the scan visits it first.
	for (let end = len - 1; end - lo > best; end--) {
		if (history[end - 1] !== finalToken) continue;
		const limit = Math.min(topN, end - lo);
		let n = 1;
		while (n < limit && history[end - n - 1] === history[len - n - 1]) n++;
		if (n <= best) continue;
		best = n;
		continuation = end;
		if (best === topN) break;
	}
	if (best < minMatchLen) return new Uint32Array(0);
	const take = Math.min(maxCopyLen, len - continuation);
	const out: number[] = [];
	for (let k = 0; k < take; k++) {
		const tok = history[continuation + k]!;
		if (!Number.isInteger(tok) || tok < 0 || tok >= vocab) break;
		out.push(tok);
	}
	return Uint32Array.from(out);
}

/**
 * Validate and copy an opt-in draft vocabulary: unique ids in [0, 200058), at least 16 * 7 + 1 entries, returned sorted
 * ascending (candidate order does not depend on the caller's order). Throws RangeError otherwise.
 */
export function snapshotDFlash2DraftVocab(ids: ArrayLike<number>): Uint32Array {
	const n = ids.length;
	if (!Number.isInteger(n) || n < DF2_SLOTS * DFLASH2_TOPK + 1 || n > DFLASH2_VOCAB) throw new RangeError(`draftVocab must hold ${DF2_SLOTS * DFLASH2_TOPK + 1}..${DFLASH2_VOCAB} ids`);
	const out = new Uint32Array(n);
	for (let i = 0; i < n; i++) {
		const v = ids[i]!;
		if (!Number.isInteger(v) || v < 0 || v >= DFLASH2_VOCAB) throw new RangeError(`draftVocab id ${v} out of range`);
		out[i] = v;
	}
	out.sort();
	for (let i = 1; i < n; i++) if (out[i] === out[i - 1]) throw new RangeError(`draftVocab id ${out[i]} is duplicated`);
	return out;
}

function makeAbortError(signal?: AbortSignal): unknown {
	if (signal && signal.reason !== undefined) return signal.reason;
	return new DOMException("The operation was aborted.", "AbortError");
}

function awaitWithAbort<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
	if (!signal) return promise;
	if (signal.aborted) {
		void promise.catch(() => {});
		return Promise.reject(makeAbortError(signal));
	}
	return new Promise<T>((resolve, reject) => {
		let settled = false;
		const onAbort = () => {
			if (settled) return;
			settled = true;
			void promise.catch(() => {});
			reject(makeAbortError(signal));
		};
		signal.addEventListener("abort", onAbort, { once: true });
		promise.then(
			(value) => {
				if (settled) return;
				settled = true;
				signal.removeEventListener("abort", onAbort);
				resolve(value);
			},
			(err) => {
				if (settled) return;
				settled = true;
				signal.removeEventListener("abort", onAbort);
				reject(err);
			},
		);
	});
}

function validateMaxGlobalPositions(value: number | undefined): number {
	if (value === undefined) return 1 << 20;
	if (!Number.isSafeInteger(value) || value < 1) {
		throw new RangeError(`InklingDFlash2Drafter: maxGlobalPositions (${value}) must be a positive safe integer`);
	}
	return value;
}

function validateBorrowedSlice(name: string, slice: { buffer: GPUBuffer; offset: number; size: number } | null | undefined): void {
	if (!slice || !slice.buffer) throw new RangeError(`InklingDFlash2Drafter: borrowed ${name} slice is missing`);
	if (!Number.isSafeInteger(slice.offset) || slice.offset < 0 || slice.offset % 4 !== 0) {
		throw new RangeError(`InklingDFlash2Drafter: borrowed ${name}.offset (${slice.offset}) must be a non-negative multiple of 4`);
	}
	if (!Number.isSafeInteger(slice.size) || slice.size <= 0 || slice.size % 4 !== 0) {
		throw new RangeError(`InklingDFlash2Drafter: borrowed ${name}.size (${slice.size}) must be a positive multiple of 4`);
	}
	if (typeof slice.buffer.size === "number" && slice.offset + slice.size > slice.buffer.size) {
		throw new RangeError(
			`InklingDFlash2Drafter: borrowed ${name} slice [${slice.offset}, ${slice.offset + slice.size}) exceeds buffer size ${slice.buffer.size}`,
		);
	}
}

function assertOptionalBoolean(name: string, value: unknown): boolean {
	if (value === undefined) return false;
	if (typeof value !== "boolean") {
		throw new RangeError(`InklingDFlash2Drafter: ${name} must be a boolean`);
	}
	return value;
}

function assertOptionalQuant<T extends string>(name: string, value: unknown, allowed: readonly T[]): T | undefined {
	if (value === undefined) return undefined;
	if (typeof value !== "string" || !(allowed as readonly string[]).includes(value)) {
		throw new RangeError(`InklingDFlash2Drafter: ${name} must be one of ${allowed.join(", ")}`);
	}
	return value as T;
}

function resolveQuantOpts(opts: DFlash2LowMemoryOptions) {
	const lowMemory = assertOptionalBoolean("lowMemory", opts.lowMemory);
	return {
		lowMemory,
		codebookQuant: (assertOptionalQuant("codebookQuant", opts.codebookQuant, ["bf16", "q4", "q3"]) ?? (lowMemory ? "q3" : "bf16")) as DFlash2CodebookQuant,
		kvQuant: (assertOptionalQuant("kvQuant", opts.kvQuant, ["f16", "q8", "q4"]) ?? (lowMemory ? "q4" : "f16")) as DFlash2KvQuant,
		convProjQuant: (assertOptionalQuant("convProjQuant", opts.convProjQuant, ["bf16", "q8"]) ?? (lowMemory ? "q8" : "bf16")) as DFlash2ConvProjQuant,
	};
}

export const DFLASH2_TWO_ROW_EMBED_BYTES = 2 * DFLASH2_HIDDEN * 2; // 9,216 B (row 0 = anchor, row 1 = mask 200056)
const DFLASH2_FULL_EMBED_BYTES = DFLASH2_VOCAB * DFLASH2_HIDDEN * 2; // 921,867,264 B full target BF16 embed table

function validateTwoRowEmbedSlice(embed: { buffer: GPUBuffer; offset: number; size: number } | null | undefined): void {
	validateBorrowedSlice("embed", embed);
	const size = embed!.size;
	if (size < DFLASH2_TWO_ROW_EMBED_BYTES || size >= DFLASH2_FULL_EMBED_BYTES) {
		throw new RangeError(
			`InklingDFlash2Drafter: twoRowAnchorEmbed requires a dedicated host-maintained 2-row embed slice (${DFLASH2_TWO_ROW_EMBED_BYTES} <= size < ${DFLASH2_FULL_EMBED_BYTES}), got ${size}`,
		);
	}
}

function validateDFlash2Borrowed(borrowed: InklingDFlash2Borrowed, twoRowAnchorEmbed = false, minLogitsScratchBytes = 0): void {
	if (!borrowed || typeof borrowed !== "object") {
		throw new RangeError("InklingDFlash2Drafter: borrowed target bindings are required");
	}
	if (twoRowAnchorEmbed) {
		validateTwoRowEmbedSlice(borrowed.embed);
	} else {
		validateBorrowedSlice("embed", borrowed.embed);
	}
	if (!(borrowed.embedNorm instanceof Float32Array) || borrowed.embedNorm.length !== DFLASH2_HIDDEN) {
		throw new RangeError(
			`InklingDFlash2Drafter: borrowed.embedNorm must be Float32Array(${DFLASH2_HIDDEN})`,
		);
	}
	if (!borrowed.unembedQ4 || borrowed.unembedQ4.format !== "q4_g64") {
		throw new RangeError(`InklingDFlash2Drafter: borrowed.unembedQ4.format must be "q4_g64"`);
	}
	validateBorrowedSlice("unembedQ4.lo4", borrowed.unembedQ4.lo4);
	validateBorrowedSlice("unembedQ4.meta", borrowed.unembedQ4.meta);
	if (borrowed.headPreviewTable !== undefined) {
		const minTableBytes = InklingHeadPreviewTopK.tableBytes(DFLASH2_VOCAB);
		if (!borrowed.headPreviewTable || typeof borrowed.headPreviewTable.size !== "number" || borrowed.headPreviewTable.size < minTableBytes) {
			throw new RangeError(`InklingDFlash2Drafter: borrowed.headPreviewTable must be a GPUBuffer of at least ${minTableBytes} bytes`);
		}
		if (typeof borrowed.headPreviewTable.usage === "number" && (borrowed.headPreviewTable.usage & GPUBufferUsage.STORAGE) === 0) {
			throw new RangeError("InklingDFlash2Drafter: borrowed.headPreviewTable requires STORAGE usage");
		}
	}
	if (borrowed.logitsScratch !== undefined) {
		if (!borrowed.logitsScratch || typeof borrowed.logitsScratch.size !== "number" || borrowed.logitsScratch.size < minLogitsScratchBytes) {
			throw new RangeError(`InklingDFlash2Drafter: borrowed.logitsScratch must be a GPUBuffer of at least ${minLogitsScratchBytes} bytes`);
		}
		if (typeof borrowed.logitsScratch.usage === "number" && (borrowed.logitsScratch.usage & GPUBufferUsage.STORAGE) === 0) {
			throw new RangeError("InklingDFlash2Drafter: borrowed.logitsScratch requires STORAGE usage");
		}
	}
}

function destroyResourceSafely(resource: { destroy(): void } | null | undefined): void {
	if (!resource) return;
	try {
		resource.destroy();
	} catch {
		// Best-effort GPU resource teardown so remaining resources are always released.
	}
}

function destroyBuffers(buffers: Iterable<GPUBuffer>): void {
	for (const buffer of buffers) destroyResourceSafely(buffer);
}

function unmapSafely(buffer: GPUBuffer): void {
	try {
		buffer.unmap();
	} catch {
		// Best-effort unmap so a failing unmap never masks a primary readback error.
	}
}

function pushDualErrorScopes(device: GPUDevice): void {
	device.pushErrorScope("out-of-memory");
	try {
		device.pushErrorScope("validation");
	} catch (err) {
		try {
			void device.popErrorScope().catch(() => {});
		} catch {
			// Best-effort unwind of the outer out-of-memory scope.
		}
		throw err;
	}
}

function popDualErrorScopes(device: GPUDevice): {
	validation: Promise<GPUError | null>;
	oom: Promise<GPUError | null>;
} {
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

export interface InklingDFlash2DrafterConfig {
	hiddenSize: number;
	numTaps: number;
	targetLayerIds: readonly number[];
	unpaddedVocabSize: number;
	vocabSize: number;
	blockSize: number;
	localLayerIds: number[];
	slidingWindowSize: number;
	numLayers: number;
}

export interface InklingDFlash2Borrowed {
	/** Target-owned BF16 `model.llm.embed.weight` [>=V, H]. */
	embed: { buffer: GPUBuffer; offset: number; size: number };
	/** Target `model.llm.embed_norm.weight` [H] as f32. */
	embedNorm: Float32Array;
	/** Target-owned Q4_G64 unembed over the unpadded vocabulary. */
	unembedQ4: { format: "q4_g64"; lo4: { buffer: GPUBuffer; offset: number; size: number }; meta: { buffer: GPUBuffer; offset: number; size: number } };
	/** Optional borrowed RaBitQ head preview table from `InklingRealEngine.getHeadPreviewTable()` (0 B table duplication). */
	headPreviewTable?: GPUBuffer;
	/** Optional borrowed disjoint-lifetime scratch buffer (e.g. target `verify_logits`) reused for `logitsBuf`/`partAcc` (-5.34 MiB, 0-ULP). */
	logitsScratch?: GPUBuffer;
}

interface Q4Mat {
	lo4: GPUBuffer;
	meta: GPUBuffer;
	rows: number;
	cols: number;
}

interface Q8Mat {
	data: GPUBuffer;
	meta: GPUBuffer;
	rows: number;
	cols: number;
}

interface Df2Layer {
	inNorm: GPUBuffer;
	postNorm: GPUBuffer;
	qNorm: GPUBuffer;
	kNorm: GPUBuffer;
	baseA: GPUBuffer;
	baseM: GPUBuffer;
	kpA: GPUBuffer | Q8Mat; // BF16 or Q8_G64 [576, H]
	kpM: GPUBuffer | Q8Mat;
	qkv: Q4Mat;
	o: Q4Mat;
	gu: Q4Mat;
	down: Q4Mat;
	kRing: GPUBuffer;
	vRing: GPUBuffer;
}

type Step =
	| { pipe: GPUComputePipeline; bg: GPUBindGroup; wg: () => [number, number, number]; custom?: undefined }
	| { pipe?: undefined; bg?: undefined; wg?: undefined; custom: (pass: GPUComputePassEncoder) => void };

export interface DFlash2DraftResult {
	anchorToken: number;
	ctxLen: number;
	draftTokens: number[];
	gpuMs: number | null;
	wallMs: number;
	draftTokenIds?: { buffer: GPUBuffer; offset: number; size: number };
	debug?: { hidden: Float32Array; candIds: Uint32Array; candVals: Float32Array; scores: Float32Array };
}

export type DFlash2DraftTreeAdaptiveOptions = Pick<
	DFlashTreeAdaptiveBuildOptions,
	"minAdaptiveWidth" | "costMs" | "probBeta" | "probAlpha"
>;

export interface DFlash2DraftTreeOptions {
	/** Number of DFlash2 draft levels to score (`0..7`, default `min(7, max(1, width - 1))`). */
	numDraft?: number;
	/** Optional host prompt-copy continuation tokens after `anchorToken` (0..7 valid vocab IDs). */
	copyIds?: ArrayLike<number>;
	copyRate?: number;
	slope?: number;
	calibrate?: boolean;
	intercepts?: readonly number[];
	/**
	 * Optional GPU-side adaptive tree width truncation (`DF2_TREE_BUILD_ADAPTIVE_WGSL`), truncating the
	 * prefix-topological best-first tree to `argmax_w E[acc(w)] / costMs[w - 1]` with zero extra dispatches
	 * or readbacks. When omitted, uses the unchanged fixed-width `DF2_TREE_BUILD_WGSL` path without
	 * compiling or allocating adaptive resources.
	 */
	adaptive?: DFlash2DraftTreeAdaptiveOptions;
	/** Keep tree outputs strictly on GPU (zero CPU readback). */
	gpuOnly?: boolean;
}

export interface DFlash2DraftTreeBuffers {
	tokens: GPUBuffer;
	parents: GPUBuffer;
	meta: GPUBuffer;
}

export interface DFlash2DraftTreeResult {
	anchorToken: number;
	ctxLen: number;
	/** Completed tree width in 0..8 (0 when `gpuOnly: true` since readback is skipped). */
	width: number;
	tokens: Uint32Array;
	parents: Uint32Array;
	meta: Uint32Array;
	gpuMs: number | null;
	wallMs: number;
	/** GPU-resident tree buffers (`meta` is 48 B with `STORAGE | UNIFORM` for zero-copy tree attention). */
	buffers: DFlash2DraftTreeBuffers;
}

export class InklingDFlash2Drafter implements InklingSpecDrafter {
	readonly device: GPUDevice;
	readonly config: InklingDFlash2DrafterConfig;
	readonly maxGlobalPositions: number;
	/**
	 * Identity of the loaded weights (caller-supplied, e.g. "incoai/Inkling-2-Mini-DFlash2@4f9088ea"), or null when none
	 * was given. Exported state carries it in its layout, so `exportState`/`importState` need it; in-memory snapshots don't.
	 */
	readonly weightsId: string | null;
	private ctxLen = 0;
	private destroyed = false;
	private draftReadbackInFlight = false;
	private commitInFlight = false;
	private importInFlight = false;
	private readonly owned: GPUBuffer[];
	private readonly layers: Df2Layer[] = [];
	private readonly q4: ReturnType<typeof createQ4DrafterPipelines>;
	readonly usesTwoRowAnchorEmbed: boolean;
	readonly usesF16ShXQ4: boolean;
	readonly codebookQuant: DFlash2CodebookQuant;
	readonly kvQuant: DFlash2KvQuant;
	readonly convProjQuant: DFlash2ConvProjQuant;
	private readonly dyn: GPUBuffer;
	private readonly dynHost = new Uint32Array(8);
	// activations
	private readonly xBuf: GPUBuffer;
	private readonly aBuf: GPUBuffer;
	private readonly a2Buf: GPUBuffer;
	private readonly coefA: GPUBuffer;
	private readonly coefM: GPUBuffer;
	private readonly qkvBuf: GPUBuffer;
	private readonly attnBuf: GPUBuffer;
	private readonly oBuf: GPUBuffer;
	private readonly guBuf: GPUBuffer;
	private readonly actBuf: GPUBuffer;
	private readonly hidBuf: GPUBuffer;
	private readonly logitsBuf: GPUBuffer;
	private readonly c1v: GPUBuffer | null;
	private readonly c1i: GPUBuffer | null;
	private readonly candV: GPUBuffer;
	private readonly candI: GPUBuffer;
	private readonly hpBuf: GPUBuffer;
	private readonly scoresBuf: GPUBuffer;
	private readonly outTokBuf: GPUBuffer;
	private readonly outTokRead: GPUBuffer;
	private readonly partAcc: GPUBuffer;
	private readonly partML: GPUBuffer;
	private readonly combineParams: GPUBuffer;
	// commit
	private readonly tapsBuf: GPUBuffer;
	private readonly hctxRaw: GPUBuffer;
	private readonly hctx: GPUBuffer;
	private readonly kvRaw: GPUBuffer;
	private readonly fc: Q4Mat;
	private readonly hp: GPUBuffer | Q8Mat; // BF16 or Q8_G64 [256, H]
	private readonly hiddenNorm: GPUBuffer;
	private readonly finalNorm: GPUBuffer;
	private readonly predCb: GPUBuffer | null;
	private readonly succCb: GPUBuffer | null;
	private readonly cbQ4: Q4Mat | null;
	private readonly cbSuccRowOff: number;
	private readonly predTrimmed: boolean;
	private readonly anchorToSub: Uint32Array | null;
	private readonly borrowed: InklingDFlash2Borrowed;
	private readonly vocabStride: number;
	private readonly nChunk1: number;
	/** Candidate vocabulary size: the real vocabulary, or the opt-in `draftVocab` subset. */
	private readonly vocabN: number;
	private readonly subsetIds: GPUBuffer | null;
	private readonly headPreviewTopK: InklingHeadPreviewTopK | null;
	private readonly draftSteps: Step[] = [];
	private readonly tailSteps = new Map<number, Step[]>();
	private readonly commitStaticSteps = new Map<number, { fc: Step; rms: Step; qkv: Step[] }>();
	private readonly commitSteps = new Map<number, Step[]>();
	private readonly bufIds = new WeakMap<GPUBuffer, number>();
	private nextBufId = 1;
	private readonly pipes: Record<string, GPUComputePipeline>;
	private readonly embedBg: GPUBindGroup;
	private readonly ts: { qs: GPUQuerySet; resolve: GPUBuffer; read: GPUBuffer } | null;
	private nChunksCur = 1;
	private lastCombineChunks = 0;
	private readonly combineParamsHost = new Uint32Array(4);
	private readonly copyIdsHost = new Uint32Array(DFLASH_TREE_MAX_WIDTH);
	private readonly bf16RowsPerWg: number;
	/** See `setSampling`. */
	private sampling: InklingSampling | null = null;
	private samplingEpoch = 0;
	/** The sampled walk and its params, built on the first sampled turn. */
	private sampledWalk: { step: Step; params: GPUBuffer } | null = null;
	/** Sampled Gumbel-max tree builders and shared SampleParams uniform, built on the first sampled turn. */
	private sampledTree: { buildPipe: GPUComputePipeline; adaptiveBuildPipe: GPUComputePipeline; params: GPUBuffer } | null = null;
	private readonly sampleStage = new ArrayBuffer(SAMPLE_PARAMS_BYTES);
	private treeRes: {
		buildPipe: GPUComputePipeline;
		gatherPipe: GPUComputePipeline;
		kvWritePipe: GPUComputePipeline;
		paramsBuf: GPUBuffer;
		copyIdsBuf: GPUBuffer;
		tokensBuf: GPUBuffer;
		parentsBuf: GPUBuffer;
		metaBuf: GPUBuffer;
		readBuf: GPUBuffer;
		buildBg: GPUBindGroup;
		sampledBuildBg: GPUBindGroup | null;
		adaptiveBuild: {
			pipe: GPUComputePipeline;
			paramsBuf: GPUBuffer;
			bg: GPUBindGroup;
			sampledBg: GPUBindGroup | null;
		} | null;
		gatherParamsBufs: GPUBuffer[];
		lastGatherWidth: number;
		commitCache: Map<string, { gatherBgs: GPUBindGroup[]; commitSteps: Step[] }>;
	} | null = null;

	private constructor(device: GPUDevice, weights: Map<string, GPUBuffer | Q4Mat | Q8Mat>, borrowed: InklingDFlash2Borrowed, opts: { maxGlobalPositions?: number; timing?: boolean; draftVocab?: Uint32Array; weightsId?: string; twoRowAnchorEmbed?: boolean; useF16ShXQ4?: boolean; headPreviewKTarget?: number } & DFlash2LowMemoryOptions, owned: GPUBuffer[]) {
		this.owned = owned;
		this.device = device;
		const twoRowAnchorEmbed = assertOptionalBoolean("twoRowAnchorEmbed", opts.twoRowAnchorEmbed);
		const wantF16ShXQ4 = assertOptionalBoolean("useF16ShXQ4", opts.useF16ShXQ4);
		const { codebookQuant, kvQuant, convProjQuant } = resolveQuantOpts(opts);
		const dv = opts.draftVocab ? snapshotDFlash2DraftVocab(opts.draftVocab) : null;
		this.vocabN = dv ? dv.length : DFLASH2_VOCAB;
		this.vocabStride = Math.ceil(this.vocabN / 64) * 64;
		const partAccBytes = DF2_MAX_CHUNKS * DF2_QUERIES * 128 * 4;
		const logitsBytes = Math.max(DF2_SLOTS * this.vocabStride * 4, partAccBytes);
		validateDFlash2Borrowed(borrowed, twoRowAnchorEmbed, logitsBytes);
		this.usesTwoRowAnchorEmbed = twoRowAnchorEmbed;
		this.codebookQuant = codebookQuant;
		this.kvQuant = kvQuant;
		this.convProjQuant = convProjQuant;
		this.borrowed = borrowed;
		this.maxGlobalPositions = validateMaxGlobalPositions(opts.maxGlobalPositions);
		this.weightsId = opts.weightsId?.trim() || null;
		this.config = {
			hiddenSize: DFLASH2_HIDDEN,
			numTaps: DFLASH2_TAPS,
			targetLayerIds: DFLASH2_TARGET_LAYER_IDS,
			unpaddedVocabSize: DFLASH2_VOCAB,
			vocabSize: DFLASH2_VOCAB_PADDED,
			blockSize: DFLASH2_BLOCK,
			localLayerIds: [0, 1, 2, 3, 4],
			slidingWindowSize: DFLASH2_WINDOW,
			numLayers: DFLASH2_LAYERS,
		};
		if (!device.features.has("subgroups")) throw new Error("InklingDFlash2Drafter requires the WebGPU 'subgroups' feature");
		this.q4 = createQ4DrafterPipelines(device);
		this.usesF16ShXQ4 = wantF16ShXQ4 && this.q4.supportsF16ShX;
		const H = DFLASH2_HIDDEN;
		const B = DFLASH2_BLOCK;
		const S = GPUBufferUsage.STORAGE;
		const buf = (size: number, usage = S | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, label = "df2") => {
			const b = device.createBuffer({ size: Math.max(16, Math.ceil(size / 16) * 16), usage, label });
			this.owned.push(b);
			return b;
		};
		const W = (name: string) => {
			const w = weights.get(name);
			if (!w) throw new Error(`DFlash 2 weight ${name} missing`);
			return w;
		};
		this.dyn = buf(32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, "df2_dyn");
		this.xBuf = buf(B * H * 4);
		this.aBuf = buf(B * H * 4);
		this.a2Buf = buf(B * H * 4);
		this.coefA = buf(B * DFLASH2_CONV_COEFFS * 4);
		this.coefM = buf(B * DFLASH2_CONV_COEFFS * 4);
		this.qkvBuf = buf(B * DF2_QKV * 4);
		this.attnBuf = buf(B * DF2_QD * 4);
		this.oBuf = buf(B * H * 4);
		this.guBuf = buf(B * DF2_GU * 4);
		this.actBuf = buf(B * DFLASH2_INTER * 4);
		this.hidBuf = buf(B * H * 4);
		// partAcc (layers 0..4 attention) and logitsBuf (post-layer tail unembed/topk1) have disjoint lifetimes: alias to save 2.0 MiB (0-ULP).
		// When a disjoint-lifetime borrowed `logitsScratch` (e.g. target `verify_logits`) is supplied, reuse it directly (-5.34 MiB, 0-ULP).
		this.logitsBuf = borrowed.logitsScratch ?? buf(logitsBytes);
		const usesHeadPreviewTopK = Boolean(borrowed.headPreviewTable && !dv);
		this.nChunk1 = Math.ceil(this.vocabN / DF2_TOPK_CHUNK);
		this.c1v = usesHeadPreviewTopK ? null : buf(DF2_SLOTS * this.nChunk1 * 16 * 4);
		this.c1i = usesHeadPreviewTopK ? null : buf(DF2_SLOTS * this.nChunk1 * 16 * 4);
		this.candV = buf(DF2_SLOTS * 16 * 4);
		this.candI = buf(DF2_SLOTS * 16 * 4);
		this.hpBuf = buf(B * DFLASH2_SELECTOR_RANK * 4);
		this.scoresBuf = buf(DF2_SLOTS * 256 * 4);
		this.outTokBuf = buf(B * 4);
		this.outTokRead = buf(B * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, "df2_out_read");
		this.partAcc = this.logitsBuf;
		this.partML = buf(DF2_MAX_CHUNKS * DF2_QUERIES * 8);
		this.combineParams = buf(16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, "df2_combine_p");
		this.tapsBuf = buf(B * DFLASH2_TAPS * H * 4);
		this.hctxRaw = buf(B * H * 4);
		this.hctx = buf(B * H * 4);
		this.kvRaw = buf(B * 2 * DF2_KVD * 4);
		this.fc = W("fc.weight") as Q4Mat;
		this.hp = W("candidate_selector.hidden_projection.weight") as GPUBuffer | Q8Mat;
		this.hiddenNorm = W("hidden_norm.weight") as GPUBuffer;
		this.finalNorm = W("norm.weight") as GPUBuffer;
		if (codebookQuant === "q4" || codebookQuant === "q3") {
			this.predCb = null;
			this.succCb = null;
			this.cbQ4 = W("candidate_selector.codebooks_q4") as Q4Mat;
			this.predTrimmed = dv !== null;
			this.cbSuccRowOff = dv ? dv.length : DFLASH2_VOCAB;
			if (dv) {
				const map = new Uint32Array(DFLASH2_VOCAB);
				map.fill(0xffffffff);
				for (let i = 0; i < dv.length; i++) map[dv[i]!] = i;
				this.anchorToSub = map;
			} else {
				this.anchorToSub = null;
			}
		} else {
			this.predCb = W("candidate_selector.predecessor_codebook") as GPUBuffer;
			this.succCb = W("candidate_selector.successor_codebook") as GPUBuffer;
			this.cbQ4 = null;
			this.cbSuccRowOff = 0;
			this.predTrimmed = false;
			this.anchorToSub = null;
		}
		const kvBankBytes = kvQuant === "q4" ? DF2_Q4_KV_BANK_BYTES : kvQuant === "q8" ? DF2_Q8_KV_BANK_BYTES : DF2_RING * DF2_KVD * 2;
		for (let l = 0; l < DFLASH2_LAYERS; l++) {
			const p = `layers.${l}.`;
			this.layers.push({
				inNorm: W(`${p}input_layernorm.weight`) as GPUBuffer,
				postNorm: W(`${p}post_attention_layernorm.weight`) as GPUBuffer,
				qNorm: W(`${p}self_attn.q_norm.weight`) as GPUBuffer,
				kNorm: W(`${p}self_attn.k_norm.weight`) as GPUBuffer,
				baseA: W(`${p}attention_conv.base_kernel`) as GPUBuffer,
				baseM: W(`${p}mlp_conv.base_kernel`) as GPUBuffer,
				kpA: W(`${p}attention_conv.kernel_projection.weight`) as GPUBuffer | Q8Mat,
				kpM: W(`${p}mlp_conv.kernel_projection.weight`) as GPUBuffer | Q8Mat,
				qkv: W(`${p}self_attn.qkv`) as Q4Mat,
				o: W(`${p}self_attn.o_proj.weight`) as Q4Mat,
				gu: W(`${p}mlp.gate_up`) as Q4Mat,
				down: W(`${p}mlp.down_proj.weight`) as Q4Mat,
				kRing: buf(kvBankBytes),
				vRing: buf(kvBankBytes),
			});
		}
		const hasSgId =
			device.features.has("subgroups") &&
			(globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("subgroup_id") ?? false);
		this.bf16RowsPerWg = hasSgId ? (convProjQuant === "q8" ? DF2_Q8_SG_ROWS_PER_WG : DF2_BF16_SG_ROWS_PER_WG) : 1;
		const mk = (label: string, code: string) =>
			device.createComputePipeline({ label, layout: "auto", compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" } });
		const useAttnF16 = df2AttnF16Supported(device);
		const attnLabel =
			kvQuant === "q4"
				? (useAttnF16 ? "df2_attn_partial_q4_f16" : "df2_attn_partial_q4")
				: kvQuant === "q8"
					? (useAttnF16 ? "df2_attn_partial_q8_f16" : "df2_attn_partial_q8")
					: (useAttnF16 ? "df2_attn_partial_f16" : "df2_attn_partial");
		const attnCode =
			kvQuant === "q4"
				? (useAttnF16 ? DF2_ATTN_PARTIAL_Q4_F16_WGSL : DF2_ATTN_PARTIAL_Q4_WGSL)
				: kvQuant === "q8"
					? (useAttnF16 ? DF2_ATTN_PARTIAL_Q8_F16_WGSL : DF2_ATTN_PARTIAL_Q8_WGSL)
					: (useAttnF16 ? DF2_ATTN_PARTIAL_F16_WGSL : DF2_ATTN_PARTIAL_WGSL);
		this.pipes = {
			embed: mk(twoRowAnchorEmbed ? "df2_embed_2row" : "df2_embed", df2EmbedWGSL(twoRowAnchorEmbed)),
			rms: mk("df2_rmsnorm", DF2_RMSNORM_WGSL),
			convIn: mk("df2_conv_in", df2ConvWGSL(0)),
			convOut: mk("df2_conv_out_add", df2ConvWGSL(1)),
			qkRope: mk("df2_qk_rope", DF2_QK_ROPE_WGSL),
			kvWrite: mk(
				kvQuant === "q4" ? "df2_kv_write_q4" : kvQuant === "q8" ? "df2_kv_write_q8" : "df2_kv_write",
				kvQuant === "q4" ? DF2_KV_WRITE_Q4_WGSL : kvQuant === "q8" ? DF2_KV_WRITE_Q8_WGSL : DF2_KV_WRITE_WGSL,
			),
			attn: mk(attnLabel, attnCode),
			combine: mk("df2_attn_combine", DF2_ATTN_COMBINE_WGSL),
			swiglu: mk("df2_swiglu", DF2_SWIGLU_WGSL),
			projmm: convProjQuant === "q8" ? mk("df2_q8_matmul", hasSgId ? DF2_Q8_MATMUL_SG_WGSL : DF2_Q8_MATMUL_WGSL) : mk("df2_bf16_matmul", hasSgId ? DF2_BF16_MATMUL_SG_WGSL : DF2_BF16_MATMUL_WGSL),
			topk1: mk("df2_topk1", hasSgId ? DF2_TOPK1_SG_WGSL : DF2_TOPK1_WGSL),
			topk2: mk("df2_topk2", hasSgId ? df2TopK2SgWGSL(this.nChunk1) : df2TopK2WGSL(this.nChunk1)),
			scores:
				codebookQuant === "q3"
					? mk("df2_scores_q3", df2ScoresQ3WGSL(this.cbSuccRowOff, this.predTrimmed))
					: codebookQuant === "q4"
						? mk("df2_scores_q4", df2ScoresQ4WGSL(this.cbSuccRowOff, this.predTrimmed))
						: mk("df2_scores", DF2_SCORES_WGSL),
			walk: mk("df2_walk", DF2_WALK_WGSL),
			mapCand: mk("df2_map_cand", DF2_MAP_CAND_WGSL),
		};
		const embedNormBuf = buf(H * 4);
		device.queue.writeBuffer(embedNormBuf, 0, borrowed.embedNorm as Float32Array<ArrayBuffer>);
		this.embedBg = this.bg(this.pipes.embed!, [this.dyn, { buffer: borrowed.embed.buffer, offset: borrowed.embed.offset, size: borrowed.embed.size }, embedNormBuf, this.xBuf]);
		if (dv) {
			// 0-ULP indirect-vocab trimmed unembed: keep only the sorted subset IDs (0.43 MiB for 113K ids) and
			// index borrowed.unembedQ4.{lo4,meta} directly via VocabIds[row] (-140.5 MiB VRAM, zero copy pass).
			const gpr = H / 64;
			const maxId = dv[dv.length - 1]!;
			const minLo4 = (maxId + 1) * gpr * 32;
			const minMeta = (maxId + 1) * gpr * 4;
			if (borrowed.unembedQ4.lo4.size < minLo4 || borrowed.unembedQ4.meta.size < minMeta) {
				throw new RangeError(
					`InklingDFlash2Drafter: borrowed.unembedQ4 too small for draftVocab max id ${maxId} (need lo4 >= ${minLo4}, meta >= ${minMeta})`,
				);
			}
			const ids = buf(dv.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, "df2_vocab_ids");
			device.queue.writeBuffer(ids, 0, dv as Uint32Array<ArrayBuffer>);
			this.subsetIds = ids;
		} else {
			this.subsetIds = null;
		}
		if (borrowed.headPreviewTable && !this.subsetIds) {
			this.headPreviewTopK = new InklingHeadPreviewTopK(device, {
				rows: this.vocabN,
				stride: this.vocabStride,
				cols: DFLASH2_HIDDEN,
				table: borrowed.headPreviewTable,
				lo4: borrowed.unembedQ4.lo4,
				meta: borrowed.unembedQ4.meta,
				hidden: this.hidBuf,
				logits: this.logitsBuf,
				candV: this.candV,
				candI: this.candI,
				useSubgroups: this.q4.usesF16ShXSubgroups,
				useF16: this.usesF16ShXQ4,
				kTarget: opts.headPreviewKTarget,
			});
		} else {
			this.headPreviewTopK = null;
		}
		this.buildDraftProgram();
		if (opts.timing && device.features.has("timestamp-query")) {
			const resolve = buf(16, GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC, "df2_ts");
			const read = buf(16, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, "df2_ts_read");
			this.ts = { qs: device.createQuerySet({ type: "timestamp", count: 2 }), resolve, read };
		} else this.ts = null;
	}

	private bg(pipe: GPUComputePipeline, res: (GPUBuffer | { buffer: GPUBuffer; offset: number; size: number })[]): GPUBindGroup {
		return this.device.createBindGroup({
			layout: pipe.getBindGroupLayout(0),
			entries: res.map((r, i) => ({ binding: i, resource: r instanceof GPUBuffer ? { buffer: r } : r })),
		});
	}

	private uni(words: number[]): GPUBuffer {
		const b = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "df2_p" });
		this.owned.push(b);
		this.device.queue.writeBuffer(b, 0, new Uint32Array(words));
		return b;
	}

	private matStep(m: Q4Mat, x: GPUBuffer | { buffer: GPUBuffer; offset: number; size: number }, y: GPUBuffer, B: number, add = false, rowOff = 0, rows = m.rows): Step {
		const f16Pipe = this.usesF16ShXQ4 && B >= 2 ? this.q4.getBlockMatmulF16ShXFixedB(B, add) : null;
		const pipe = f16Pipe ?? this.q4.getBlockMatmulFixedB(B, add);
		const gpr = m.cols / 64;
		const lo4 = { buffer: m.lo4, offset: rowOff * gpr * 32, size: rows * gpr * 32 };
		const meta = { buffer: m.meta, offset: rowOff * gpr * 4, size: rows * gpr * 4 };
		const bg = this.bg(pipe, [this.uni([rows, m.cols, B, 0]), lo4, meta, x, y]);
		const wg = f16Pipe ? q4DrafterF16ShXWorkgroups(rows) : q4DrafterFastWorkgroups(rows);
		return { pipe, bg, wg: () => [wg, 1, 1] };
	}

	private projStep(rows: number, cols: number, B: number, w: GPUBuffer | Q8Mat, x: GPUBuffer, y: GPUBuffer, paramsBuf?: GPUBuffer): Step {
		const pipe = this.pipes.projmm!;
		const pBuf = paramsBuf ?? this.uni([rows, cols, B, 0]);
		const bg = w instanceof GPUBuffer ? this.bg(pipe, [pBuf, w, x, y]) : this.bg(pipe, [pBuf, w.data, w.meta, x, y]);
		const wg = Math.ceil(rows / this.bf16RowsPerWg);
		return { pipe, bg, wg: () => [wg, 1, 1] };
	}

	private resolveAnchorPredIdx(anchorToken: number): number {
		if (!this.predTrimmed || !this.anchorToSub) return anchorToken;
		return this.anchorToSub[anchorToken] ?? 0xffffffff;
	}

	private buildDraftProgram(): void {
		const H = DFLASH2_HIDDEN;
		const B = DFLASH2_BLOCK;
		const P = this.pipes;
		const st = this.draftSteps;
		const rmsP = this.uni([H, 0, 0, 0]);
		const kpP = this.uni([DFLASH2_CONV_COEFFS, H, B, 0]);
		const convWg = (): [number, number, number] => [Math.ceil(H / 256), B, 1];
		for (const L of this.layers) {
			st.push({ pipe: P.rms!, bg: this.bg(P.rms!, [rmsP, this.xBuf, L.inNorm, this.aBuf]), wg: () => [B, 1, 1] });
			st.push(this.projStep(DFLASH2_CONV_COEFFS, H, B, L.kpA, this.aBuf, this.coefA, kpP));
			st.push({ pipe: P.convIn!, bg: this.bg(P.convIn!, [this.aBuf, this.coefA, L.baseA, this.a2Buf]), wg: convWg });
			st.push(this.matStep(L.qkv, this.a2Buf, this.qkvBuf, B));
			st.push({ pipe: P.qkRope!, bg: this.bg(P.qkRope!, [this.dyn, this.qkvBuf, L.qNorm, L.kNorm]), wg: () => [DFLASH2_HEADS + DFLASH2_KV_HEADS, B, 1] });
			st.push({ pipe: P.attn!, bg: this.bg(P.attn!, [this.dyn, this.qkvBuf, L.kRing, L.vRing, this.partAcc, this.partML]), wg: () => [DFLASH2_KV_HEADS, this.nChunksCur, 1] });
			st.push({ pipe: P.combine!, bg: this.bg(P.combine!, [this.combineParams, this.partAcc, this.partML, this.attnBuf]), wg: () => [DF2_QUERIES, 1, 1] });
			st.push(this.matStep(L.o, this.attnBuf, this.oBuf, B));
			st.push({ pipe: P.convOut!, bg: this.bg(P.convOut!, [this.oBuf, this.coefA, L.baseA, this.xBuf]), wg: convWg });
			st.push({ pipe: P.rms!, bg: this.bg(P.rms!, [rmsP, this.xBuf, L.postNorm, this.aBuf]), wg: () => [B, 1, 1] });
			st.push(this.projStep(DFLASH2_CONV_COEFFS, H, B, L.kpM, this.aBuf, this.coefM, kpP));
			st.push({ pipe: P.convIn!, bg: this.bg(P.convIn!, [this.aBuf, this.coefM, L.baseM, this.a2Buf]), wg: convWg });
			st.push(this.matStep(L.gu, this.a2Buf, this.guBuf, B));
			st.push({ pipe: P.swiglu!, bg: this.bg(P.swiglu!, [this.guBuf, this.actBuf]), wg: () => [Math.ceil(DFLASH2_INTER / 256), B, 1] });
			st.push(this.matStep(L.down, this.actBuf, this.oBuf, B));
			st.push({ pipe: P.convOut!, bg: this.bg(P.convOut!, [this.oBuf, this.coefM, L.baseM, this.xBuf]), wg: convWg });
		}
	}

	/**
	 * The block tail for `n` drafted slots: final norm, head + top-16, selector and walk run on the first n mask rows
	 * only. The 8-row bidirectional body is always computed in full (every row depends on all rows), so the drafted
	 * tokens equal the first n of a 7-slot draft.
	 */
	private tailProgram(n: number): Step[] {
		let st = this.tailSteps.get(n);
		if (st) return st;
		st = [];
		const H = DFLASH2_HIDDEN;
		const P = this.pipes;
		// final norm of rows 1..n -> hid rows 0..n-1
		st.push({ pipe: P.rms!, bg: this.bg(P.rms!, [this.uni([H, 1, 0, 0]), this.xBuf, this.finalNorm, this.hidBuf]), wg: () => [n, 1, 1] });
		// candidates: shared-table RaBitQ top-16 preview when available, else full Q4 target head + two-stage top-16
		if (this.headPreviewTopK) {
			const preview = this.headPreviewTopK;
			st.push({ custom: (pass) => preview.encode(pass, n) });
		} else {
			{
				const u = this.borrowed.unembedQ4;
				const useIndirect = this.subsetIds !== null;
				const f16Pipe = this.usesF16ShXQ4 && n >= 2
					? (useIndirect ? this.q4.getBatchedUnembedF16ShXIndirectFixedB(n) : this.q4.getBatchedUnembedF16ShXFixedB(n))
					: null;
				const pipe = f16Pipe ?? (useIndirect ? this.q4.getBatchedUnembedIndirectFixedB(n) : this.q4.getBatchedUnembedFixedB(n));
				const res = useIndirect
					? [this.uni([this.vocabN, this.vocabStride, H, n]), u.lo4, u.meta, this.hidBuf, this.logitsBuf, this.subsetIds!]
					: [this.uni([this.vocabN, this.vocabStride, H, n]), u.lo4, u.meta, this.hidBuf, this.logitsBuf];
				const bg = this.bg(pipe, res);
				const wg = f16Pipe ? q4DrafterUnembedF16ShXWorkgroups(this.vocabN) : q4DrafterWorkgroups(this.vocabN);
				st.push({ pipe, bg, wg: () => [wg, 1, 1] });
			}
			st.push({ pipe: P.topk1!, bg: this.bg(P.topk1!, [this.uni([this.vocabN, this.vocabStride, this.nChunk1, 0]), this.logitsBuf, this.c1v!, this.c1i!]), wg: () => [this.nChunk1, n, 1] });
			st.push({ pipe: P.topk2!, bg: this.bg(P.topk2!, [this.c1v!, this.c1i!, this.candV, this.candI]), wg: () => [n, 1, 1] });
		}
		st.push(this.projStep(DFLASH2_SELECTOR_RANK, H, n, this.hp, this.hidBuf, this.hpBuf));
		if (this.cbQ4) {
			// Q4_G64 codebooks trimmed to draftVocab index CandI in subset space first, then map CandI back to full vocab IDs.
			st.push({ pipe: P.scores!, bg: this.bg(P.scores!, [this.dyn, this.cbQ4.lo4, this.cbQ4.meta, this.hpBuf, this.candI, this.candV, this.scoresBuf]), wg: () => [n, 1, 1] });
			if (this.subsetIds) st.push({ pipe: P.mapCand!, bg: this.bg(P.mapCand!, [this.uni([n * DFLASH2_TOPK, 0, 0, 0]), this.subsetIds, this.candI]), wg: () => [1, 1, 1] });
		} else {
			if (this.subsetIds) st.push({ pipe: P.mapCand!, bg: this.bg(P.mapCand!, [this.uni([n * DFLASH2_TOPK, 0, 0, 0]), this.subsetIds, this.candI]), wg: () => [1, 1, 1] });
			st.push({ pipe: P.scores!, bg: this.bg(P.scores!, [this.dyn, this.predCb!, this.succCb!, this.hpBuf, this.candI, this.candV, this.scoresBuf]), wg: () => [n, 1, 1] });
		}
		st.push({ pipe: P.walk!, bg: this.bg(P.walk!, [this.dyn, this.scoresBuf, this.candI, this.outTokBuf]), wg: () => [1, 1, 1] });
		this.tailSteps.set(n, st);
		return st;
	}

	private bufId(b: GPUBuffer): number {
		let id = this.bufIds.get(b);
		if (id === undefined) {
			id = this.nextBufId++;
			this.bufIds.set(b, id);
		}
		return id;
	}

	private commitStatic(rows: number): { fc: Step; rms: Step; qkv: Step[] } {
		let st = this.commitStaticSteps.get(rows);
		if (st) return st;
		const H = DFLASH2_HIDDEN;
		const P = this.pipes;
		st = {
			fc: this.matStep(this.fc, this.tapsBuf, this.hctxRaw, rows),
			rms: { pipe: P.rms!, bg: this.bg(P.rms!, [this.uni([H, 0, 0, 0]), this.hctxRaw, this.hiddenNorm, this.hctx]), wg: () => [rows, 1, 1] },
			qkv: this.layers.map((L) => this.matStep(L.qkv, this.hctx, this.kvRaw, rows, false, DF2_QD, 2 * DF2_KVD)),
		};
		this.commitStaticSteps.set(rows, st);
		return st;
	}

	private commitProgram(rows: number, tree?: { pipe: GPUComputePipeline; acceptState: GPUBuffer; meta: GPUBuffer }): Step[] {
		let s = tree ? undefined : this.commitSteps.get(rows);
		if (s) return s;
		const P = this.pipes;
		const base = this.commitStatic(rows);
		s = [base.fc, base.rms];
		for (let i = 0; i < this.layers.length; i++) {
			const L = this.layers[i]!;
			s.push(base.qkv[i]!);
			const pipe = tree?.pipe ?? P.kvWrite!;
			const buffers = [this.dyn, this.kvRaw, L.kNorm, L.kRing, L.vRing];
			if (tree) buffers.push(tree.acceptState, tree.meta);
			s.push({ pipe, bg: this.bg(pipe, buffers), wg: () => [DFLASH2_KV_HEADS, rows, 1] });
		}
		if (!tree) this.commitSteps.set(rows, s);
		return s;
	}

	private updateCombineChunks(nCtx: number): void {
		this.nChunksCur = Math.max(1, Math.ceil((nCtx + DFLASH2_BLOCK) / DF2_ATTN_CHUNK));
		if (this.nChunksCur !== this.lastCombineChunks) {
			this.combineParamsHost[0] = this.nChunksCur;
			this.device.queue.writeBuffer(this.combineParams, 0, this.combineParamsHost);
			this.lastCombineChunks = this.nChunksCur;
		}
	}

	private writeDyn(v: Partial<{ pos0: number; nCtx: number; numDraft: number; anchor: number; commitStart: number; commitRows: number; anchorPredIdx: number }>): void {
		const d = this.dynHost;
		if (v.pos0 !== undefined) d[0] = v.pos0;
		if (v.nCtx !== undefined) d[1] = v.nCtx;
		if (v.numDraft !== undefined) d[2] = v.numDraft;
		if (v.anchor !== undefined) d[3] = v.anchor;
		if (v.commitStart !== undefined) d[4] = v.commitStart;
		if (v.commitRows !== undefined) d[5] = v.commitRows;
		if (v.anchorPredIdx !== undefined) d[6] = v.anchorPredIdx;
		this.device.queue.writeBuffer(this.dyn, 0, d);
	}

	private encode(pass: GPUComputePassEncoder, steps: Step[], limit = steps.length): void {
		for (let i = 0; i < limit; i++) {
			const s = steps[i]!;
			if (s.custom) {
				s.custom(pass);
				continue;
			}
			pass.setPipeline(s.pipe);
			pass.setBindGroup(0, s.bg);
			const [x, y, z] = s.wg();
			pass.dispatchWorkgroups(x, y, z);
		}
	}

	get contextLength(): number {
		return this.ctxLen;
	}

	get globalPositionCapacity(): number {
		return this.maxGlobalPositions;
	}

	/** Drafter-owned live GPU bytes: Q4 weights, rings and scratch (not the borrowed target buffers or snapshots). */
	get residentGpuBufferBytes(): number {
		if (this.destroyed) return 0;
		const all = new Set(this.owned);
		if (this.headPreviewTopK) {
			for (const b of this.headPreviewTopK.buffers) all.add(b);
		}
		let total = 0;
		for (const b of all) total += b.size;
		return total;
	}

	private async prewarmHeadPreview(): Promise<void> {
		if (this.headPreviewTopK) {
			await this.headPreviewTopK.prewarm([2, 3, 4, 5, 6, DF2_SLOTS]);
		}
	}

	async ensureContextCapacity(n: number): Promise<void> {
		this.assertIdle();
		if (!Number.isSafeInteger(n) || n < 0 || n > this.maxGlobalPositions) {
			throw new RangeError(`InklingDFlash2Drafter: context capacity ${n} is outside 0..${this.maxGlobalPositions}`);
		}
	}

	private assertIdle(): void {
		if (this.destroyed) throw new Error("InklingDFlash2Drafter destroyed");
		if (this.draftReadbackInFlight) throw new Error("DFlash 2 draft readback is already in progress");
		if (this.commitInFlight) throw new Error("DFlash 2 context commit is already in progress");
		if (this.importInFlight) throw new Error("DFlash 2 state import is already in progress");
	}

	private resetUnlocked(): void {
		this.ctxLen = 0;
		this.pendingGpuCommitRows = 0;
		this.pendingTreeCommit = false;
		this.stateSnapshots?.invalidateAll();
	}

	reset(): void {
		this.assertIdle();
		this.resetUnlocked();
	}

	// ---- decode-state snapshots (prompt-prefix reuse). The drafter's whole context is its ten K/V rings (5 layers,
	// 2048 positions each, f16), so a snapshot copies them all and needs no position-indexed global KV. ----
	private stateSnapshots: InklingStateSnapshots | null = null;

	private stateSources(): GPUBuffer[] {
		return this.layers.flatMap((L) => [L.kRing, L.vRing]);
	}

	private stateLayout(): string {
		// Ring K/V depend on the weights and the committed taps only (not on draftVocab), so the weights identity is part
		// of the compatibility signature and the vocabulary is not. Two unidentified drafters could hold different weights
		// behind the same ring geometry, so persisted state requires an identity.
		if (!this.weightsId) throw new Error("InklingDFlash2Drafter: exported state needs a weightsId (pass opts.weightsId when loading)");
		if (this.kvQuant === "q4") {
			return `dflash2-ring:v3:${DFLASH2_LAYERS}x${DF2_RING}x${DF2_KVD}:q4_g64:k-then-v-per-layer:${this.weightsId}`;
		}
		if (this.kvQuant === "q8") {
			return `dflash2-ring:v2:${DFLASH2_LAYERS}x${DF2_RING}x${DF2_KVD}:q8_g64:k-then-v-per-layer:${this.weightsId}`;
		}
		return `dflash2-ring:v1:${DFLASH2_LAYERS}x${DF2_RING}x${DF2_KVD}:f16:k-then-v-per-layer:${this.weightsId}`;
	}

	private assertNoPendingGpuCommit(): void {
		if (this.pendingGpuCommitRows) throw new Error("InklingDFlash2Drafter: a GPU commit is pending; call advanceContext() first");
	}

	/** Capture the drafter state at the current context length (GPU copy; await `ready` before restoring). */
	captureState(): InklingStateSnapshot {
		this.assertIdle();
		this.assertNoPendingGpuCommit();
		this.stateSnapshots ??= new InklingStateSnapshots(this.device, DF2_STATE_LABEL);
		return this.stateSnapshots.capture(this.ctxLen, this.stateSources());
	}

	/** Throws where `restoreState(snapshot)` would on the drafter's side, before anything is written. */
	validateRestoreState(snapshot: InklingStateSnapshot): void {
		this.assertIdle();
		this.assertNoPendingGpuCommit();
		if (!this.stateSnapshots) throw new Error("InklingDFlash2Drafter: snapshot was not captured by this drafter");
		const snapshots: InklingStateSnapshots = this.stateSnapshots;
		snapshots.validateRestore(snapshot);
	}

	/** Restore a settled, valid snapshot taken from this drafter; afterwards `contextLength === snapshot.position`. */
	restoreState(snapshot: InklingStateSnapshot): void {
		this.validateRestoreState(snapshot);
		this.ctxLen = this.stateSnapshots!.restore(snapshot);
	}

	/**
	 * Copy a settled, valid snapshot to the CPU for persistence. Needs `weightsId`. A pending GPU commit does not block
	 * it: the copy reads the snapshot, not the live rings.
	 */
	async exportState(snapshot: InklingStateSnapshot): Promise<InklingExportedState> {
		if (this.destroyed) throw new Error("InklingDFlash2Drafter destroyed");
		if (!this.stateSnapshots) throw new Error("InklingDFlash2Drafter: snapshot was not captured by this drafter");
		const exported = await this.stateSnapshots.exportSnapshot(snapshot, this.stateLayout(), []);
		if (this.destroyed) throw new Error("InklingDFlash2Drafter destroyed");
		return exported;
	}

	exportBytes(snapshot: InklingStateSnapshot): number {
		return snapshot.bytes;
	}

	exportCurrentBytes(): number {
		this.stateLayout(); // Persistence requires the weights identity.
		return this.stateSources().reduce((sum, buffer) => sum + buffer.size, 0);
	}

	/** Throws where `importState(state)` would, before anything is written (a composed loop checks this before the target). */
	validateImportState(state: InklingExportedState): void {
		this.assertIdle();
		this.assertNoPendingGpuCommit();
		if (state.engine !== DF2_STATE_LABEL || state.layout !== this.stateLayout()) {
			throw new Error("InklingDFlash2Drafter: exported state is for a different engine, layout or weightsId");
		}
		const bytes = this.stateSources().reduce((n, b) => n + b.size, 0);
		if (state.parts.length !== 1 || state.parts[0]!.byteLength !== bytes) {
			throw new Error(`InklingDFlash2Drafter: exported state must be one part of ${bytes} bytes`);
		}
		if (!Number.isSafeInteger(state.position) || state.position < 0 || state.position > this.maxGlobalPositions) {
			throw new RangeError(`InklingDFlash2Drafter: exported position ${state.position} is outside 0..${this.maxGlobalPositions}`);
		}
	}

	/** Load a state from `exportState` of a drafter with the same layout and weightsId; snapshots above `preserveSnapshotsThrough` become invalid. */
	async importState(state: InklingExportedState, preserveSnapshotsThrough?: number): Promise<void> {
		this.validateImportState(state);
		this.stateSnapshots ??= new InklingStateSnapshots(this.device, DF2_STATE_LABEL);
		this.importInFlight = true;
		try {
			await this.stateSnapshots.importStateChecked(state, this.stateLayout(), [], this.stateSources(), {
				slots: this.maxGlobalPositions,
				blockedBy8: false,
			}, () => {
				if (!this.destroyed) this.resetUnlocked();
			}, (position) => {
				this.ctxLen = position;
			}, preserveSnapshotsThrough);
		} finally {
			this.importInFlight = false;
		}
	}

	/** Append ctx rows from target taps [count, 4, H] (any count; committed in chunks of <= 8 rows). */
	async commitContextTaps(taps: Float32Array, count: number, opts: { noWait?: boolean } = {}): Promise<void> {
		this.assertIdle();
		this.assertNoPendingGpuCommit();
		if (!Number.isSafeInteger(count) || count < 0) {
			throw new RangeError(`count (${count}) must be a non-negative integer`);
		}
		const stride = DFLASH2_TAPS * DFLASH2_HIDDEN;
		if (taps.length < count * stride) throw new RangeError("taps too short");
		if (count === 0) return;
		const hasOwnedArrayBuffer = taps.buffer instanceof ArrayBuffer;
		// Each ring holds DF2_RING (2048) slots indexed by pos % DF2_RING, so rows before count - DF2_RING would be
		// overwritten before this call finishes. Skipping them preserves bit-exact ring state in O(min(count, 2048)).
		const skip = Math.max(0, count - DF2_RING);
		const basePos = this.ctxLen;
		for (let r0 = skip; r0 < count; r0 += DFLASH2_BLOCK) {
			const rows = Math.min(DFLASH2_BLOCK, count - r0);
			if (hasOwnedArrayBuffer) {
				this.device.queue.writeBuffer(this.tapsBuf, 0, taps as Float32Array<ArrayBuffer>, r0 * stride, rows * stride);
			} else {
				const copy = taps.slice(r0 * stride, (r0 + rows) * stride);
				this.device.queue.writeBuffer(this.tapsBuf, 0, copy as Float32Array<ArrayBuffer>);
			}
			this.writeDyn({ commitStart: basePos + r0, commitRows: rows });
			const enc = this.device.createCommandEncoder({ label: "df2_commit" });
			const pass = enc.beginComputePass({ label: "df2_commit" });
			this.encode(pass, this.commitProgram(rows));
			pass.end();
			this.device.queue.submit([enc.finish()]);
			this.ctxLen = basePos + r0 + rows;
		}
		if (!opts.noWait) {
			this.commitInFlight = true;
			try {
				await this.device.queue.onSubmittedWorkDone();
				if (this.destroyed) throw new Error("InklingDFlash2Drafter destroyed");
			} finally {
				this.commitInFlight = false;
			}
		}
	}

	private pendingGpuCommitRows = 0;
	private pendingTreeCommit = false;

	/**
	 * Chained-loop commit: copy the verify step's tap rows straight from the target's tap buffers and commit all
	 * `numRows` rows at positions ctxLen.. on the GPU. Rows past the accepted count land in ring slots no draft reads
	 * (the next draft's window ends at ctxLen + committed) and the next commit overwrites them, so the committed count
	 * itself is only needed on the host, in `advanceContext`.
	 */
	encodeCommitFromGpu(
		enc: GPUCommandEncoder,
		src: { tapBufs: ReadonlyMap<number, GPUBuffer>; tapIds: readonly number[]; numRows: number; committed: { buffer: GPUBuffer; offset: number }; timestampWrites?: GPUComputePassTimestampWrites },
	): void {
		this.assertIdle();
		if (this.pendingGpuCommitRows) throw new Error("advanceContext() must follow the previous encodeCommitFromGpu()");
		const n = src.numRows;
		if (!Number.isInteger(n) || n < 1 || n > DFLASH2_BLOCK) throw new RangeError(`numRows (${n}) must be 1..${DFLASH2_BLOCK}`);
		if (src.tapIds.length !== DFLASH2_TAPS) throw new RangeError(`tapIds must list ${DFLASH2_TAPS} taps`);
		const rowBytes = DFLASH2_HIDDEN * 4;
		const minTapBytes = n * rowBytes;
		const taps: GPUBuffer[] = [];
		for (let t = 0; t < DFLASH2_TAPS; t++) {
			const b = src.tapBufs.get(src.tapIds[t]!);
			if (!b) throw new RangeError(`Missing tap buffer for id ${src.tapIds[t]}`);
			if (b.size < minTapBytes) throw new RangeError(`Tap buffer ${src.tapIds[t]} (${b.size} B) smaller than ${minTapBytes} B`);
			if (typeof b.usage === "number" && (b.usage & GPUBufferUsage.COPY_SRC) === 0) {
				throw new RangeError(`Tap buffer ${src.tapIds[t]} requires COPY_SRC usage`);
			}
			taps.push(b);
		}
		for (let t = 0; t < DFLASH2_TAPS; t++) {
			const b = taps[t]!;
			for (let r = 0; r < n; r++) enc.copyBufferToBuffer(b, r * rowBytes, this.tapsBuf, (r * DFLASH2_TAPS + t) * rowBytes, rowBytes);
		}
		this.writeDyn({ commitStart: this.ctxLen, commitRows: n });
		const pass = enc.beginComputePass({ label: "df2_gpu_commit", ...(src.timestampWrites ? { timestampWrites: src.timestampWrites } : {}) });
		this.encode(pass, this.commitProgram(n));
		pass.end();
		this.pendingGpuCommitRows = n;
	}

	advanceContext(committed: number): void {
		this.assertIdle();
		const n = this.pendingGpuCommitRows;
		if (!n) throw new Error("advanceContext() needs a pending encodeCommitFromGpu() commit");
		const min = this.pendingTreeCommit ? 0 : 1;
		if (!Number.isInteger(committed) || committed < min || committed > n) throw new RangeError(`committed (${committed}) must be ${min}..${n}`);
		this.ctxLen += committed;
		this.pendingGpuCommitRows = 0;
		this.pendingTreeCommit = false;
	}

	private ensureTreeResources() {
		if (this.treeRes) return this.treeRes;
		const S = GPUBufferUsage.STORAGE;
		const allocated: GPUBuffer[] = [];
		const mk = (size: number, usage: number, label: string) => {
			const b = this.device.createBuffer({ size, usage, label });
			allocated.push(b);
			return b;
		};
		try {
			const useSg32Build = df2TreeBuildSg32Supported(this.device);
			const buildLabel = useSg32Build ? "df2_tree_build_sg32" : "df2_tree_build";
			const buildPipe = this.device.createComputePipeline({
				label: buildLabel,
				layout: "auto",
				compute: {
					module: this.device.createShaderModule({
						label: buildLabel,
						code: useSg32Build ? DF2_TREE_BUILD_SG32_WGSL : DF2_TREE_BUILD_WGSL,
					}),
					entryPoint: "main",
				},
			});
			const gatherPipe = this.device.createComputePipeline({
				label: "df2_tree_gather_taps",
				layout: "auto",
				compute: { module: this.device.createShaderModule({ label: "df2_tree_gather_taps", code: DF2_TREE_GATHER_TAPS_WGSL }), entryPoint: "main" },
			});
			const kvWritePipe = this.device.createComputePipeline({
				label: this.kvQuant === "q4" ? "df2_tree_kv_write_q4" : this.kvQuant === "q8" ? "df2_tree_kv_write_q8" : "df2_tree_kv_write",
				layout: "auto",
				compute: {
					module: this.device.createShaderModule({
						code: this.kvQuant === "q4" ? df2KvWriteQ4WGSL(true) : this.kvQuant === "q8" ? df2KvWriteQ8WGSL(true) : df2KvWriteWGSL(true, "f16"),
					}),
					entryPoint: "main",
				},
			});
			const paramsBuf = mk(64, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, "df2_tree_params");
			const copyIdsBuf = mk(32, S | GPUBufferUsage.COPY_DST, "df2_tree_copy_ids");
			const tokensBuf = mk(32, S | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, "df2_tree_tokens");
			const parentsBuf = mk(32, S | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, "df2_tree_parents");
			// 48-byte STORAGE | UNIFORM buffer so tree attention binds the exact same Meta[0..8] buffer zero-copy.
			const metaBuf = mk(48, S | GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, "df2_tree_meta");
			const readBuf = mk(112, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, "df2_tree_read");
			const buildBg = this.bg(buildPipe, [paramsBuf, this.scoresBuf, this.candI, copyIdsBuf, tokensBuf, parentsBuf, metaBuf]);
			const gatherParamsBufs = Array.from({ length: DFLASH2_TAPS }, (_, t) =>
				mk(16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, `df2_tree_gather_p${t}`),
			);
			this.treeRes = {
				buildPipe,
				gatherPipe,
				kvWritePipe,
				paramsBuf,
				copyIdsBuf,
				tokensBuf,
				parentsBuf,
				metaBuf,
				readBuf,
				buildBg,
				sampledBuildBg: null,
				adaptiveBuild: null,
				gatherParamsBufs,
				lastGatherWidth: 0,
				commitCache: new Map(),
			};
			this.owned.push(...allocated);
			return this.treeRes;
		} catch (error) {
			destroyBuffers(allocated);
			throw error;
		}
	}

	private ensureAdaptiveTreeBuild(tr: NonNullable<InklingDFlash2Drafter["treeRes"]>) {
		if (tr.adaptiveBuild) return tr.adaptiveBuild;
		const paramsBuf = this.device.createBuffer({
			size: DFLASH_TREE_ADAPTIVE_PARAMS_BYTES,
			usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
			label: "df2_tree_adaptive_params",
		});
		try {
			const useSg32Build = df2TreeBuildSg32Supported(this.device);
			const adaptiveLabel = useSg32Build ? "df2_tree_build_adaptive_sg32" : "df2_tree_build_adaptive";
			const pipe = this.device.createComputePipeline({
				label: adaptiveLabel,
				layout: "auto",
				compute: {
					module: this.device.createShaderModule({
						label: adaptiveLabel,
						code: useSg32Build ? DF2_TREE_BUILD_ADAPTIVE_SG32_WGSL : DF2_TREE_BUILD_ADAPTIVE_WGSL,
					}),
					entryPoint: "main",
				},
			});
			const bg = this.bg(pipe, [paramsBuf, this.scoresBuf, this.candI, tr.copyIdsBuf, tr.tokensBuf, tr.parentsBuf, tr.metaBuf]);
			tr.adaptiveBuild = { pipe, paramsBuf, bg, sampledBg: null };
			this.owned.push(paramsBuf);
			return tr.adaptiveBuild;
		} catch (error) {
			paramsBuf.destroy();
			throw error;
		}
	}

	/**
	 * Tree-aware chained-loop commit: gathers ONLY the winning branch's tap rows (handling all 30,161 / 46,233
	 * non-contiguous tree paths via `DF2_TREE_GATHER_TAPS_WGSL`) into contiguous depth-ordered slots of `tapsBuf`,
	 * then runs `commitProgram(width)` in the same compute pass with zero CPU readback.
	 */
	encodeCommitTreeFromGpu(
		enc: GPUCommandEncoder,
		src: {
			tapBufs: ReadonlyMap<number, GPUBuffer>;
			tapIds: readonly number[];
			width: number;
			acceptState: GPUBuffer;
			meta: GPUBuffer;
			timestampWrites?: GPUComputePassTimestampWrites;
		},
	): void {
		this.assertIdle();
		if (this.pendingGpuCommitRows) throw new Error("advanceContext() must follow the previous encodeCommitFromGpu()");
		const w = src.width;
		if (!Number.isInteger(w) || w < 1 || w > DFLASH_TREE_MAX_WIDTH) {
			throw new RangeError(`width (${w}) must be 1..${DFLASH_TREE_MAX_WIDTH}`);
		}
		if (src.tapIds.length !== DFLASH2_TAPS) throw new RangeError(`tapIds must list ${DFLASH2_TAPS} taps`);
		if (src.acceptState.size < DFLASH_TREE_ACCEPT_STATE_U32S * 4) {
			throw new RangeError(`acceptState buffer (${src.acceptState.size} B) too small`);
		}
		if (typeof src.acceptState.usage === "number" && (src.acceptState.usage & GPUBufferUsage.STORAGE) === 0) {
			throw new RangeError("acceptState buffer requires STORAGE usage");
		}
		if (src.meta.size < DFLASH_TREE_META_U32S * 4) {
			throw new RangeError(`meta buffer (${src.meta.size} B) too small`);
		}
		if (typeof src.meta.usage === "number" && (src.meta.usage & GPUBufferUsage.STORAGE) === 0) {
			throw new RangeError("meta buffer requires STORAGE usage");
		}
		const minTapBytes = w * DFLASH2_HIDDEN * 4;
		const taps: GPUBuffer[] = [];
		for (let t = 0; t < DFLASH2_TAPS; t++) {
			const b = src.tapBufs.get(src.tapIds[t]!);
			if (!b) throw new RangeError(`Missing tap buffer for id ${src.tapIds[t]}`);
			if (b.size < minTapBytes) throw new RangeError(`Tap buffer ${src.tapIds[t]} (${b.size} B) smaller than ${minTapBytes} B`);
			if (typeof b.usage === "number" && (b.usage & GPUBufferUsage.STORAGE) === 0) {
				throw new RangeError(`Tap buffer ${src.tapIds[t]} requires STORAGE usage`);
			}
			taps.push(b);
		}
		const tr = this.ensureTreeResources();
		if (tr.lastGatherWidth !== w) {
			for (let t = 0; t < DFLASH2_TAPS; t++) {
				this.device.queue.writeBuffer(tr.gatherParamsBufs[t]!, 0, df2TreeGatherTapsParams(w, t, DFLASH2_HIDDEN, DFLASH2_TAPS));
			}
			tr.lastGatherWidth = w;
		}
		const cacheKey = `${w}:${this.bufId(src.acceptState)}:${this.bufId(src.meta)}:${taps.map((b) => this.bufId(b)).join(",")}`;
		let cached = tr.commitCache.get(cacheKey);
		if (cached) {
			tr.commitCache.delete(cacheKey);
			tr.commitCache.set(cacheKey, cached);
		} else {
			const gatherBgs = taps.map((tap, t) =>
				this.bg(tr.gatherPipe, [tr.gatherParamsBufs[t]!, src.acceptState, src.meta, tap, this.tapsBuf]),
			);
			const commitSteps = this.commitProgram(w, { pipe: tr.kvWritePipe, acceptState: src.acceptState, meta: src.meta });
			cached = { gatherBgs, commitSteps };
			if (tr.commitCache.size >= 24) {
				const oldest = tr.commitCache.keys().next().value;
				if (oldest !== undefined) tr.commitCache.delete(oldest);
			}
			tr.commitCache.set(cacheKey, cached);
		}
		this.writeDyn({ commitStart: this.ctxLen, commitRows: w });
		const pass = enc.beginComputePass({ label: "df2_gpu_tree_commit", ...(src.timestampWrites ? { timestampWrites: src.timestampWrites } : {}) });
		const wgX = Math.ceil(DFLASH2_HIDDEN / 64);
		pass.setPipeline(tr.gatherPipe);
		for (let t = 0; t < DFLASH2_TAPS; t++) {
			pass.setBindGroup(0, cached.gatherBgs[t]!);
			pass.dispatchWorkgroups(wgX, w, 1);
		}
		this.encode(pass, cached.commitSteps);
		pass.end();
		this.pendingGpuCommitRows = w;
		this.pendingTreeCommit = true;
	}

	private prepareDraftTree(
		anchorToken: number,
		width: number,
		opts: Omit<DFlash2DraftTreeOptions, "gpuOnly">,
	): { numDraft: number; copyLen: number; paramsAb: ArrayBuffer; adaptive: boolean } {
		this.assertIdle();
		this.assertNoPendingGpuCommit();
		if (!Number.isInteger(width) || width < 1 || width > DFLASH_TREE_MAX_WIDTH) {
			throw new RangeError(`width (${width}) must be 1..${DFLASH_TREE_MAX_WIDTH}`);
		}
		const numDraft = opts.numDraft ?? Math.min(DF2_SLOTS, Math.max(0, width - 1));
		if (!Number.isInteger(numDraft) || numDraft < 0 || numDraft > DF2_SLOTS) {
			throw new RangeError(`numDraft (${numDraft}) must be 0..${DF2_SLOTS}`);
		}
		const copyLen = opts.copyIds ? Math.min(DFLASH_TREE_MAX_DRAFT_DEPTH, opts.copyIds.length) : 0;
		const buildOpts: DFlashTreeBuildOptions = {
			width,
			numDraft,
			anchor: anchorToken,
			vocab: DFLASH2_VOCAB,
			copyLen,
			enablePromptCopy: copyLen > 0,
			...(opts.copyRate !== undefined ? { copyRate: opts.copyRate } : {}),
			...(opts.slope !== undefined ? { slope: opts.slope } : {}),
			...(opts.calibrate !== undefined ? { calibrate: opts.calibrate } : {}),
			...(opts.intercepts !== undefined ? { intercepts: opts.intercepts } : {}),
		};
		const adaptiveOpts = opts.adaptive;
		const adaptive = adaptiveOpts !== undefined;
		if (adaptive && (typeof adaptiveOpts !== "object" || adaptiveOpts === null || Array.isArray(adaptiveOpts))) {
			throw new RangeError("adaptive must be an options object when provided");
		}
		const paramsAb = adaptive
			? dflashTreeAdaptiveBuildParams({
					...buildOpts,
					...(adaptiveOpts.minAdaptiveWidth !== undefined ? { minAdaptiveWidth: adaptiveOpts.minAdaptiveWidth } : {}),
					...(adaptiveOpts.costMs !== undefined ? { costMs: adaptiveOpts.costMs } : {}),
					...(adaptiveOpts.probBeta !== undefined ? { probBeta: adaptiveOpts.probBeta } : {}),
					...(adaptiveOpts.probAlpha !== undefined ? { probAlpha: adaptiveOpts.probAlpha } : {}),
				})
			: dflashTreeBuildParams(buildOpts);
		if (copyLen > 0) {
			this.copyIdsHost.fill(0);
			for (let i = 0; i < copyLen; i++) {
				const tok = opts.copyIds![i]!;
				if (!Number.isInteger(tok) || tok < 0 || tok >= DFLASH2_VOCAB) {
					throw new RangeError(`copyIds[${i}] (${tok}) must be an integer in [0, ${DFLASH2_VOCAB - 1}]`);
				}
				this.copyIdsHost[i] = tok;
			}
		}
		return { numDraft, copyLen, paramsAb, adaptive };
	}

	private encodeDraftTreePrepared(
		enc: GPUCommandEncoder,
		anchorToken: number,
		prepared: { numDraft: number; copyLen: number; paramsAb: ArrayBuffer; adaptive: boolean },
		timestampWrites?: GPUComputePassTimestampWrites,
	): DFlash2DraftTreeBuffers {
		const { numDraft, copyLen, paramsAb, adaptive } = prepared;
		const tr = this.ensureTreeResources();
		const adaptiveBuild = adaptive ? this.ensureAdaptiveTreeBuild(tr) : null;
		this.device.queue.writeBuffer(adaptiveBuild ? adaptiveBuild.paramsBuf : tr.paramsBuf, 0, paramsAb);
		if (copyLen > 0) {
			this.device.queue.writeBuffer(tr.copyIdsBuf, 0, this.copyIdsHost);
		}
		const sampling = this.sampling;
		const sampledTree = sampling ? this.sampledTree : null;
		if (sampling && sampledTree) {
			// Tree depth d (0..numDraft-1) predicts position ctxLen + 1 + d, matching target verify depth d.
			writeSampleParams(this.sampleStage, 0, sampling, this.ctxLen + 1);
			this.device.queue.writeBuffer(sampledTree.params, 0, this.sampleStage);
		}
		const pass = enc.beginComputePass({
			label: "df2_draft_tree",
			...(timestampWrites ? { timestampWrites } : {}),
		});
		if (numDraft > 0) {
			const nCtx = Math.min(this.ctxLen, DF2_CTX_USE);
			this.updateCombineChunks(nCtx);
			this.writeDyn({ pos0: this.ctxLen, nCtx, numDraft, anchor: anchorToken, anchorPredIdx: this.resolveAnchorPredIdx(anchorToken) });
			pass.setPipeline(this.pipes.embed!);
			pass.setBindGroup(0, this.embedBg);
			pass.dispatchWorkgroups(2);
			this.encode(pass, this.draftSteps);
			// Tree drafting consumes `scoresBuf` + `candI` directly in the tree builder, skipping the unused linear `P.walk` step.
			const tail = this.tailProgram(numDraft === 1 ? DF2_SLOTS : numDraft);
			const tailCount = tail.length > 0 && tail[tail.length - 1]!.pipe === this.pipes.walk ? tail.length - 1 : tail.length;
			this.encode(pass, tail, tailCount);
		}
		if (sampledTree) {
			if (adaptiveBuild) {
				adaptiveBuild.sampledBg ??= this.bg(sampledTree.adaptiveBuildPipe, [
					adaptiveBuild.paramsBuf,
					this.scoresBuf,
					this.candI,
					tr.copyIdsBuf,
					tr.tokensBuf,
					tr.parentsBuf,
					tr.metaBuf,
					sampledTree.params,
				]);
				pass.setPipeline(sampledTree.adaptiveBuildPipe);
				pass.setBindGroup(0, adaptiveBuild.sampledBg);
			} else {
				tr.sampledBuildBg ??= this.bg(sampledTree.buildPipe, [
					tr.paramsBuf,
					this.scoresBuf,
					this.candI,
					tr.copyIdsBuf,
					tr.tokensBuf,
					tr.parentsBuf,
					tr.metaBuf,
					sampledTree.params,
				]);
				pass.setPipeline(sampledTree.buildPipe);
				pass.setBindGroup(0, tr.sampledBuildBg);
			}
		} else {
			pass.setPipeline(adaptiveBuild ? adaptiveBuild.pipe : tr.buildPipe);
			pass.setBindGroup(0, adaptiveBuild ? adaptiveBuild.bg : tr.buildBg);
		}
		pass.dispatchWorkgroups(1);
		pass.end();
		return { tokens: tr.tokensBuf, parents: tr.parentsBuf, meta: tr.metaBuf };
	}

	/**
	 * Encode a calibrated W <= 8 best-first candidate tree (with optional prompt-copy prefix merge) into a
	 * caller-provided `GPUCommandEncoder` without submitting, enabling single-submit `draft -> verify -> commit`
	 * chaining (`device.queue.submit([draftEnc, verifyEnc, commitEnc])`).
	 *
	 * Draft uniforms (`dyn[0..3]`) are disjoint from commit uniforms (`dyn[4..5]`), so `encodeCommitTreeFromGpu()`
	 * may safely follow in the same batch before `queue.submit()`.
	 */
	encodeDraftTree(
		enc: GPUCommandEncoder,
		anchorToken: number,
		width: number,
		opts: Omit<DFlash2DraftTreeOptions, "gpuOnly"> & { timestampWrites?: GPUComputePassTimestampWrites } = {},
	): DFlash2DraftTreeBuffers {
		const prepared = this.prepareDraftTree(anchorToken, width, opts);
		return this.encodeDraftTreePrepared(enc, anchorToken, prepared, opts.timestampWrites);
	}

	/**
	 * Draft a calibrated W <= 8 best-first candidate tree (with optional prompt-copy prefix merge) in ONE compute pass,
	 * writing GPU-resident `tokens[8]`, `parents[8]`, and zero-copy 48-byte `meta[9]` (`STORAGE | UNIFORM`).
	 */
	async draftTree(anchorToken: number, width: number, opts: DFlash2DraftTreeOptions = {}): Promise<DFlash2DraftTreeResult> {
		const prepared = this.prepareDraftTree(anchorToken, width, opts);
		const draftedCtxLen = this.ctxLen;
		const t0 = performance.now();
		const enc = this.device.createCommandEncoder({ label: "df2_draft_tree" });
		const buffers = this.encodeDraftTreePrepared(
			enc,
			anchorToken,
			prepared,
			this.ts ? { querySet: this.ts.qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } : undefined,
		);
		if (opts.gpuOnly) {
			this.device.queue.submit([enc.finish()]);
			return {
				anchorToken,
				ctxLen: draftedCtxLen,
				width: 0,
				tokens: new Uint32Array(0),
				parents: new Uint32Array(0),
				meta: new Uint32Array(0),
				gpuMs: null,
				wallMs: performance.now() - t0,
				buffers,
			};
		}
		const tr = this.treeRes!;
		enc.copyBufferToBuffer(tr.tokensBuf, 0, tr.readBuf, 0, 32);
		enc.copyBufferToBuffer(tr.parentsBuf, 0, tr.readBuf, 32, 32);
		enc.copyBufferToBuffer(tr.metaBuf, 0, tr.readBuf, 64, 36);
		if (this.ts) {
			enc.resolveQuerySet(this.ts.qs, 0, 2, this.ts.resolve, 0);
			enc.copyBufferToBuffer(this.ts.resolve, 0, this.ts.read, 0, 16);
		}
		this.draftReadbackInFlight = true;
		try {
			this.device.queue.submit([enc.finish()]);
			await tr.readBuf.mapAsync(GPUMapMode.READ);
			let rawCopy: ArrayBuffer;
			try {
				if (this.destroyed) throw new Error("InklingDFlash2Drafter destroyed");
				rawCopy = tr.readBuf.getMappedRange().slice(0);
			} finally {
				unmapSafely(tr.readBuf);
			}
			const tokens = new Uint32Array(rawCopy, 0, DFLASH_TREE_MAX_WIDTH);
			const parents = new Uint32Array(rawCopy, 32, DFLASH_TREE_MAX_WIDTH);
			const meta = new Uint32Array(rawCopy, 64, DFLASH_TREE_META_U32S);
			let gpuMs: number | null = null;
			if (this.ts) {
				if (this.destroyed) throw new Error("InklingDFlash2Drafter destroyed");
				await this.ts.read.mapAsync(GPUMapMode.READ);
				try {
					if (this.destroyed) throw new Error("InklingDFlash2Drafter destroyed");
					const t = new BigUint64Array(this.ts.read.getMappedRange().slice(0));
					gpuMs = Number(t[1]! - t[0]!) / 1e6;
				} finally {
					unmapSafely(this.ts.read);
				}
			}
			if (this.destroyed) throw new Error("InklingDFlash2Drafter destroyed");
			return {
				anchorToken,
				ctxLen: draftedCtxLen,
				width: meta[8]!,
				tokens,
				parents,
				meta,
				gpuMs,
				wallMs: performance.now() - t0,
				buffers,
			};
		} finally {
			this.draftReadbackInFlight = false;
		}
	}

	private validateDraftBlockArgs(anchorToken: number, numDraft: number): void {
		this.assertIdle();
		this.assertNoPendingGpuCommit();
		if (!Number.isInteger(numDraft) || numDraft < 1 || numDraft > DF2_SLOTS) throw new RangeError("numDraft must be 1..7");
		if (!Number.isInteger(anchorToken) || anchorToken < 0 || anchorToken >= DFLASH2_VOCAB) {
			throw new RangeError(`anchorToken (${anchorToken}) must be an integer in [0, ${DFLASH2_VOCAB - 1}]`);
		}
	}

	/**
	 * Add the target's sampling noise (see `InklingSpecEngine.setSampling`) to both the linear draft walk and
	 * GPU tree builders (`draftTree` / `encodeDraftTree`), so both linear and branching adaptive drafts follow
	 * the target's sampled picks. The first sampled call compiles the sampled pipelines and rejects if that fails,
	 * leaving the drafter greedy. Greedy calls build and write nothing.
	 */
	async setSampling(s: InklingSampling | null): Promise<void> {
		if (this.destroyed) throw new Error("InklingDFlash2Drafter destroyed");
		const next = snapshotSampling(s);
		const epoch = ++this.samplingEpoch;
		this.sampling = null;
		if (next && !this.sampledWalk) {
			const pipe = await compileSampledPipeline(this.device, "df2_walk_sampled", df2SampledWalkWGSL());
			if (this.destroyed) throw new Error("InklingDFlash2Drafter destroyed");
			if (!this.sampledWalk) {
				const params = this.device.createBuffer({ size: SAMPLE_PARAMS_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "df2_walk_sample_params" });
				this.owned.push(params);
				const bg = this.bg(pipe, [this.dyn, this.scoresBuf, this.candI, this.outTokBuf, params]);
				this.sampledWalk = { params, step: { pipe, bg, wg: () => [1, 1, 1] } };
			}
		}
		if (next && !this.sampledTree) {
			const useSg32Build = df2TreeBuildSg32Supported(this.device);
			const [buildPipe, adaptiveBuildPipe] = await Promise.all([
				compileSampledPipeline(
					this.device,
					useSg32Build ? "df2_tree_build_sg32_sampled" : "df2_tree_build_sampled",
					sampledDFlashTreeBuildWGSL(useSg32Build ? DF2_TREE_BUILD_SG32_WGSL : DF2_TREE_BUILD_WGSL),
				),
				compileSampledPipeline(
					this.device,
					useSg32Build ? "df2_tree_build_adaptive_sg32_sampled" : "df2_tree_build_adaptive_sampled",
					sampledDFlashTreeBuildWGSL(useSg32Build ? DF2_TREE_BUILD_ADAPTIVE_SG32_WGSL : DF2_TREE_BUILD_ADAPTIVE_WGSL),
				),
			]);
			if (this.destroyed) throw new Error("InklingDFlash2Drafter destroyed");
			if (!this.sampledTree) {
				const params = this.device.createBuffer({
					size: SAMPLE_PARAMS_BYTES,
					usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
					label: "df2_tree_sample_params",
				});
				this.owned.push(params);
				this.sampledTree = { buildPipe, adaptiveBuildPipe, params };
			}
		}
		if (epoch === this.samplingEpoch) this.sampling = next;
	}

	/**
	 * Encode a linear `numDraft` (1..7) block draft into a caller-provided `GPUCommandEncoder` without submitting,
	 * returning the GPU slice `{ buffer, offset, size }` for single-submit `[draft, verify]` chaining.
	 *
	 * Draft uniforms (`dyn[0..3]`) are disjoint from commit uniforms (`dyn[4..5]`), so `encodeCommitFromGpu()` may
	 * safely follow in the same step before `queue.submit()`. Submit before encoding another draft or resetting.
	 */
	encodeDraftBlock(
		enc: GPUCommandEncoder,
		anchorToken: number,
		numDraft: number,
		opts: { debug?: boolean; timestampWrites?: GPUComputePassTimestampWrites } = {},
	): { buffer: GPUBuffer; offset: number; size: number } {
		this.validateDraftBlockArgs(anchorToken, numDraft);
		const nCtx = Math.min(this.ctxLen, DF2_CTX_USE);
		this.updateCombineChunks(nCtx);
		this.writeDyn({ pos0: this.ctxLen, nCtx, numDraft, anchor: anchorToken, anchorPredIdx: this.resolveAnchorPredIdx(anchorToken) });
		const sampling = this.sampling;
		const sampledWalk = sampling ? this.sampledWalk : null;
		if (sampling && sampledWalk) {
			// Slot s predicts position ctxLen + 1 + s, the same position as target verify row s.
			writeSampleParams(this.sampleStage, 0, sampling, this.ctxLen + 1);
			this.device.queue.writeBuffer(sampledWalk.params, 0, this.sampleStage);
		}
		const pass = enc.beginComputePass({
			label: "df2_draft",
			...(opts.timestampWrites ? { timestampWrites: opts.timestampWrites } : {}),
		});
		pass.setPipeline(this.pipes.embed!);
		pass.setBindGroup(0, this.embedBg);
		pass.dispatchWorkgroups(2);
		this.encode(pass, this.draftSteps);
		// Debug exposes every slot, and the single-row Q4 head uses a different reduction.
		const tail = this.tailProgram(opts.debug || numDraft === 1 ? DF2_SLOTS : numDraft);
		if (sampledWalk) {
			// The linear tail ends with the greedy walk; the sampled walk takes its place.
			this.encode(pass, tail, tail[tail.length - 1]!.pipe === this.pipes.walk ? tail.length - 1 : tail.length);
			this.encode(pass, [sampledWalk.step]);
		} else {
			this.encode(pass, tail);
		}
		pass.end();
		return { buffer: this.outTokBuf, offset: 0, size: numDraft * 4 };
	}

	/** Draft `numDraft` (1..7) tokens after `anchor` with the full 8-row block. */
	async draftBlock(anchorToken: number, numDraft: number, opts: { gpuOnly?: boolean; debug?: boolean } = {}): Promise<DFlash2DraftResult> {
		this.validateDraftBlockArgs(anchorToken, numDraft);
		const draftedCtxLen = this.ctxLen;
		const t0 = performance.now();
		const H = DFLASH2_HIDDEN;
		const enc = this.device.createCommandEncoder({ label: "df2_draft" });
		const draftTokenIds = this.encodeDraftBlock(enc, anchorToken, numDraft, {
			debug: opts.debug,
			...(this.ts ? { timestampWrites: { querySet: this.ts.qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {}),
		});
		if (opts.gpuOnly) {
			this.device.queue.submit([enc.finish()]);
			return { anchorToken, ctxLen: draftedCtxLen, draftTokens: [], gpuMs: null, wallMs: performance.now() - t0, draftTokenIds };
		}
		enc.copyBufferToBuffer(this.outTokBuf, 0, this.outTokRead, 0, DFLASH2_BLOCK * 4);
		if (this.ts) {
			enc.resolveQuerySet(this.ts.qs, 0, 2, this.ts.resolve, 0);
			enc.copyBufferToBuffer(this.ts.resolve, 0, this.ts.read, 0, 16);
		}
		const debugBuffers: GPUBuffer[] | null = opts.debug ? [] : null;
		this.draftReadbackInFlight = true;
		try {
			let dbg: { hid: GPUBuffer; ci: GPUBuffer; cv: GPUBuffer; sc: GPUBuffer } | null = null;
			if (debugBuffers) {
				const rd = (src: GPUBuffer, size: number) => {
					const b = this.device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
					debugBuffers.push(b);
					enc.copyBufferToBuffer(src, 0, b, 0, size);
					return b;
				};
				dbg = { hid: rd(this.hidBuf, DF2_SLOTS * H * 4), ci: rd(this.candI, DF2_SLOTS * 64), cv: rd(this.candV, DF2_SLOTS * 64), sc: rd(this.scoresBuf, DF2_SLOTS * 1024) };
			}
			this.device.queue.submit([enc.finish()]);
			const read = async (buffer: GPUBuffer): Promise<ArrayBuffer> => {
				if (this.destroyed) throw new Error("InklingDFlash2Drafter destroyed");
				await buffer.mapAsync(GPUMapMode.READ);
				try {
					if (this.destroyed) throw new Error("InklingDFlash2Drafter destroyed");
					return buffer.getMappedRange().slice(0);
				} finally {
					unmapSafely(buffer);
				}
			};
			const toks = Array.from(new Uint32Array(await read(this.outTokRead)).subarray(0, numDraft));
			let gpuMs: number | null = null;
			if (this.ts) {
				const t = new BigUint64Array(await read(this.ts.read));
				gpuMs = Number(t[1]! - t[0]!) / 1e6;
			}
			const res: DFlash2DraftResult = { anchorToken, ctxLen: draftedCtxLen, draftTokens: toks, gpuMs, wallMs: performance.now() - t0 };
			if (dbg) {
				res.debug = { hidden: new Float32Array(await read(dbg.hid)), candIds: new Uint32Array(await read(dbg.ci)), candVals: new Float32Array(await read(dbg.cv)), scores: new Float32Array(await read(dbg.sc)) };
			}
			if (this.destroyed) throw new Error("InklingDFlash2Drafter destroyed");
			return res;
		} finally {
			this.draftReadbackInFlight = false;
			if (debugBuffers) destroyBuffers(debugBuffers);
		}
	}

	destroy(): void {
		if (this.destroyed) return;
		this.destroyed = true;
		this.pendingGpuCommitRows = 0;
		this.pendingTreeCommit = false;
		try {
			this.stateSnapshots?.destroyAll();
		} catch {
			// Best-effort snapshot teardown so owned buffers and query set are always released.
		}
		this.treeRes?.commitCache.clear();
		this.treeRes = null;
		this.sampledTree = null;
		this.commitStaticSteps.clear();
		this.commitSteps.clear();
		this.tailSteps.clear();
		this.headPreviewTopK?.destroy();
		destroyBuffers(this.owned.splice(0));
		destroyResourceSafely(this.ts?.qs);
	}

	/**
	 * Load the released head from a safetensors URL (HTTP range reads). Dense projections are quantized to Q4_G64 on
	 * the GPU (q/k/v fused per layer, gate/up fused); norms and conv bases become f32; codebooks stay BF16.
	 */
	static async fromUrl(
		device: GPUDevice,
		url: string,
		borrowed: InklingDFlash2Borrowed,
		opts: { maxGlobalPositions?: number; timing?: boolean; fetchFn?: typeof fetch; draftVocab?: Uint32Array; weightsId?: string; signal?: AbortSignal; twoRowAnchorEmbed?: boolean; useF16ShXQ4?: boolean; headPreviewKTarget?: number } & DFlash2LowMemoryOptions = {},
	): Promise<InklingDFlash2Drafter> {
		const signal = opts.signal;
		signal?.throwIfAborted();
		assertDFlash2Device(device);
		// Keep the weights identity, borrowed norm, and load options stable across asynchronous weight reads.
		const twoRowAnchorEmbed = assertOptionalBoolean("twoRowAnchorEmbed", opts.twoRowAnchorEmbed);
		const useF16ShXQ4 = assertOptionalBoolean("useF16ShXQ4", opts.useF16ShXQ4);
		const { lowMemory, codebookQuant, kvQuant, convProjQuant } = resolveQuantOpts(opts);
		opts = { ...opts, twoRowAnchorEmbed, useF16ShXQ4, lowMemory, codebookQuant, kvQuant, convProjQuant };
		validateMaxGlobalPositions(opts.maxGlobalPositions);
		if (opts.headPreviewKTarget !== undefined && (!Number.isInteger(opts.headPreviewKTarget) || opts.headPreviewKTarget < 1 || opts.headPreviewKTarget > DFLASH2_VOCAB)) {
			throw new RangeError(`InklingDFlash2Drafter: headPreviewKTarget (${opts.headPreviewKTarget}) must be an integer in 1..${DFLASH2_VOCAB}`);
		}
		// Reject a malformed draft vocabulary before any download or scratch size validation.
		const validatedDraftVocab = opts.draftVocab ? snapshotDFlash2DraftVocab(opts.draftVocab) : undefined;
		if (validatedDraftVocab) opts = { ...opts, draftVocab: validatedDraftVocab };
		const vocabN = validatedDraftVocab ? validatedDraftVocab.length : DFLASH2_VOCAB;
		const vocabStride = Math.ceil(vocabN / 64) * 64;
		const minLogitsScratchBytes = Math.max(DF2_SLOTS * vocabStride * 4, DF2_MAX_CHUNKS * DF2_QUERIES * 128 * 4);
		validateDFlash2Borrowed(borrowed, twoRowAnchorEmbed, minLogitsScratchBytes);
		borrowed = {
			embed: { ...borrowed.embed },
			embedNorm: new Float32Array(borrowed.embedNorm),
			unembedQ4: {
				format: borrowed.unembedQ4.format,
				lo4: { ...borrowed.unembedQ4.lo4 },
				meta: { ...borrowed.unembedQ4.meta },
			},
			...(borrowed.headPreviewTable ? { headPreviewTable: borrowed.headPreviewTable } : {}),
			...(borrowed.logitsScratch ? { logitsScratch: borrowed.logitsScratch } : {}),
		};
		const fetchFn = opts.fetchFn ?? fetch;
		const header = await fetchSafetensorsHeader(url, { fetchFn, signal });
		signal?.throwIfAborted();
		const expected = expectedDFlash2Shapes();
		for (const [name, shape] of expected) {
			const e = header.tensors.get(name);
			if (!e) throw new Error(`DFlash 2 checkpoint is missing ${name}`);
			if (e.dtype !== "BF16" || e.shape.join(",") !== shape.join(",")) throw new Error(`DFlash 2 ${name}: ${e.dtype} [${e.shape}] != BF16 [${shape}]`);
		}
		const pendingScopes: Array<{ validation: Promise<GPUError | null>; oom: Promise<GPUError | null> }> = [];
		const runScoped = <T>(fn: () => T): T => {
			pushDualErrorScopes(device);
			let result!: T;
			let primaryErr: unknown;
			let hasPrimaryErr = false;
			try {
				result = fn();
			} catch (err) {
				hasPrimaryErr = true;
				primaryErr = err;
			}
			try {
				const popped = popDualErrorScopes(device);
				if (!hasPrimaryErr) pendingScopes.push(popped);
			} catch (popErr) {
				if (!hasPrimaryErr) throw popErr;
			}
			if (hasPrimaryErr) throw primaryErr;
			return result;
		};
		const drainGpu = async (waitQueue: boolean): Promise<void> => {
			const scopes = pendingScopes.splice(0);
			const scopeChecks = scopes.map(({ validation, oom }) => Promise.all([validation, oom]));
			for (const p of scopeChecks) void p.catch(() => {});
			const workDone = waitQueue ? device.queue.onSubmittedWorkDone() : null;
			if (workDone) void workDone.catch(() => {});
			if (scopeChecks.length === 0 && !workDone) {
				signal?.throwIfAborted();
				return;
			}
			const scopeAll = Promise.all(scopeChecks);
			void scopeAll.catch(() => {});
			const results = await awaitWithAbort(
				workDone ? Promise.all([scopeAll, workDone]).then(([r]) => r) : scopeAll,
				signal,
			);
			signal?.throwIfAborted();
			for (const [valErr, oomErr] of results) {
				if (oomErr) {
					throw new Error(`InklingDFlash2Drafter: WebGPU out of memory loading weights: ${oomErr.message}`, { cause: oomErr });
				}
				if (valErr) {
					throw new Error(`InklingDFlash2Drafter: WebGPU validation error loading weights: ${valErr.message}`, { cause: valErr });
				}
			}
		};
		const weights = new Map<string, GPUBuffer | Q4Mat | Q8Mat>();
		const temps: GPUBuffer[] = [];
		const maxStagingBytes = DF2_LOAD_SLICE_BYTES;
		let stagingBytes = 0;
		const owned: GPUBuffer[] = [];
		let drafter: InklingDFlash2Drafter | null = null;
		const allocate = (size: number, usage: number, ledger = owned) => {
			const buffer = device.createBuffer({ size, usage });
			ledger.push(buffer);
			return buffer;
		};
		const flushTemps = async () => {
			if (temps.length === 0) return;
			await drainGpu(true);
			destroyBuffers(temps.splice(0));
			stagingBytes = 0;
		};
		let loadReadScratch: Uint8Array | null = new Uint8Array(DF2_LOAD_SLICE_BYTES);
		const read = async (name: string) => {
			signal?.throwIfAborted();
			const { bytes } = await fetchSafetensorsTensor(url, header, name, {
				fetchFn,
				signal,
				scratch: loadReadScratch ?? undefined,
			});
			signal?.throwIfAborted();
			return bytes;
		};
		const readRows = async (name: string, startRow: number, numRows: number): Promise<Uint8Array> => {
			signal?.throwIfAborted();
			const entry = header.tensors.get(name)!;
			const [totalRows, cols] = entry.shape as [number, number];
			if (startRow === 0 && numRows === totalRows) return read(name);
			const rowBytes = cols * 2;
			const start = entry.fileOffset + startRow * rowBytes;
			const end = start + numRows * rowBytes - 1;
			if (
				!Number.isSafeInteger(start) ||
				!Number.isSafeInteger(end) ||
				start < entry.fileOffset ||
				end >= entry.fileOffset + entry.byteLength ||
				(header.totalFileBytes != null && end >= header.totalFileBytes)
			) {
				throw new RangeError(`DFlash 2 ${name}: slice [${startRow}, ${startRow + numRows}) exceeds tensor range`);
			}
			const { bytes } = await fetchExactRange(url, start, end, fetchFn, header.totalFileBytes, signal, loadReadScratch ?? undefined);
			signal?.throwIfAborted();
			return bytes;
		};
		const newQ4 = (rows: number, cols: number): Q4Mat => {
			const sz = denseQuantBufferSizes("q4", rows, cols);
			return runScoped(() => ({
				lo4: allocate(sz.lo4Bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST),
				meta: allocate(sz.metaBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST),
				rows,
				cols,
			}));
		};
		const newQ3 = (rows: number, cols: number): Q4Mat => {
			const gpr = cols / 64;
			return runScoped(() => ({
				lo4: allocate(rows * gpr * 24, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST),
				meta: allocate(rows * gpr * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST),
				rows,
				cols,
			}));
		};
		const newQ8 = (rows: number, cols: number): Q8Mat => {
			const sz = denseQuantBufferSizes("q8", rows, cols);
			return runScoped(() => ({
				data: allocate(sz.dataBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST),
				meta: allocate(sz.metaBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST),
				rows,
				cols,
			}));
		};
		let quant!: GPUComputePipeline;
		let quantQ3: GPUComputePipeline | null = null;
		let quantQ8: GPUComputePipeline | null = null;
		const quantBytesInto = async (
			dstData: GPUBuffer,
			dstMeta: GPUBuffer,
			pipe: GPUComputePipeline,
			bytes: Uint8Array,
			rows: number,
			cols: number,
			dstRowOffset: number,
		) => {
			const srcBytes = Math.ceil(bytes.byteLength / 4) * 4;
			const paramBytes = 16;
			if (temps.length > 0 && stagingBytes + srcBytes + paramBytes > maxStagingBytes) {
				await flushTemps();
			}
			runScoped(() => {
				const src = allocate(srcBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, temps);
				device.queue.writeBuffer(src, 0, bytes as Uint8Array<ArrayBuffer>);
				const params = allocate(paramBytes, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, temps);
				stagingBytes += srcBytes + paramBytes;
				device.queue.writeBuffer(params, 0, denseQuantizeParams(rows, cols, 0, dstRowOffset));
				const enc = device.createCommandEncoder({ label: "df2_load" });
				const pass = enc.beginComputePass();
				pass.setPipeline(pipe);
				pass.setBindGroup(0, device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [
					{ binding: 0, resource: { buffer: params } }, { binding: 1, resource: { buffer: src } },
					{ binding: 2, resource: { buffer: dstData } }, { binding: 3, resource: { buffer: dstMeta } }] }));
				const [x, y, z] = denseQuantizeDispatch(rows, cols);
				pass.dispatchWorkgroups(x, y, z);
				pass.end();
				device.queue.submit([enc.finish()]);
			});
			if (stagingBytes >= maxStagingBytes) {
				await flushTemps();
			}
		};
		const quantInto = async (dst: Q4Mat, name: string, dstRowOffset: number) => {
			const [rows, cols] = header.tensors.get(name)!.shape as [number, number];
			const rowBytes = cols * 2;
			const rowsPerChunk = Math.max(1, Math.min(rows, Math.floor(DF2_LOAD_SLICE_BYTES / rowBytes)));
			for (let r0 = 0; r0 < rows; r0 += rowsPerChunk) {
				const chunkRows = Math.min(rowsPerChunk, rows - r0);
				const bytes = await readRows(name, r0, chunkRows);
				await quantBytesInto(dst.lo4, dst.meta, quant, bytes, chunkRows, cols, dstRowOffset + r0);
			}
		};
		const quantQ8Single = async (name: string): Promise<Q8Mat> => {
			const [rows, cols] = header.tensors.get(name)!.shape as [number, number];
			const m = newQ8(rows, cols);
			const rowBytes = cols * 2;
			const rowsPerChunk = Math.max(1, Math.min(rows, Math.floor(DF2_LOAD_SLICE_BYTES / rowBytes)));
			for (let r0 = 0; r0 < rows; r0 += rowsPerChunk) {
				const chunkRows = Math.min(rowsPerChunk, rows - r0);
				const bytes = await readRows(name, r0, chunkRows);
				await quantBytesInto(m.data, m.meta, quantQ8!, bytes, chunkRows, cols, r0);
			}
			return m;
		};
		const f32Buf = async (name: string) => {
			const f = decodeBf16ToF32(await read(name));
			return runScoped(() => {
				const b = allocate(Math.ceil(f.byteLength / 16) * 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
				device.queue.writeBuffer(b, 0, f as Float32Array<ArrayBuffer>);
				return b;
			});
		};
		const rawBuf = async (name: string) => {
			const entry = header.tensors.get(name)!;
			if (entry.byteLength <= DF2_LOAD_SLICE_BYTES || entry.shape.length !== 2) {
				const bytes = await read(name);
				return runScoped(() => {
					const b = allocate(Math.ceil(bytes.byteLength / 4) * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
					device.queue.writeBuffer(b, 0, bytes as Uint8Array<ArrayBuffer>);
					return b;
				});
			}
			const [rows, cols] = entry.shape as [number, number];
			const rowBytes = cols * 2;
			const rowsPerChunk = Math.max(1, Math.min(rows, Math.floor(DF2_LOAD_SLICE_BYTES / rowBytes)));
			const b = runScoped(() => allocate(Math.ceil(entry.byteLength / 4) * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
			for (let r0 = 0; r0 < rows; r0 += rowsPerChunk) {
				const chunkRows = Math.min(rowsPerChunk, rows - r0);
				const bytes = await readRows(name, r0, chunkRows);
				runScoped(() => {
					device.queue.writeBuffer(b, r0 * rowBytes, bytes as Uint8Array<ArrayBuffer>);
				});
			}
			return b;
		};
		const loadCodebooksQuant = async (dv: Uint32Array | undefined, mode: "q4" | "q3"): Promise<Q4Mat> => {
			const cols = DFLASH2_SELECTOR_RANK;
			const rowBytes = cols * 2;
			const perBookRows = dv ? dv.length : DFLASH2_VOCAB;
			const cb = mode === "q3" ? newQ3(perBookRows * 2, cols) : newQ4(perBookRows * 2, cols);
			const cbPipe = mode === "q3" ? quantQ3! : quant;
			const maxChunkRows = 16384; // 8 MiB BF16 per range read
			const packScratch = dv ? new Uint8Array(maxChunkRows * rowBytes) : null;
			const streamBook = async (name: string, dstBase: number) => {
				let dvCursor = 0;
				for (let r0 = 0; r0 < DFLASH2_VOCAB; r0 += maxChunkRows) {
					const chunkRows = Math.min(maxChunkRows, DFLASH2_VOCAB - r0);
					if (dv) {
						let endCursor = dvCursor;
						while (endCursor < dv.length && dv[endCursor]! < r0 + chunkRows) endCursor++;
						const count = endCursor - dvCursor;
						if (count === 0) continue;
						const firstRow = dv[dvCursor]!;
						const lastRow = dv[endCursor - 1]!;
						const bytes = await readRows(name, firstRow, lastRow - firstRow + 1);
						const packed = packScratch!.subarray(0, count * rowBytes);
						for (let k = 0; k < count; k++) {
							const srcOff = (dv[dvCursor + k]! - firstRow) * rowBytes;
							packed.set(bytes.subarray(srcOff, srcOff + rowBytes), k * rowBytes);
						}
						await quantBytesInto(cb.lo4, cb.meta, cbPipe, packed, count, cols, dstBase + dvCursor);
						dvCursor = endCursor;
					} else {
						const bytes = await readRows(name, r0, chunkRows);
						await quantBytesInto(cb.lo4, cb.meta, cbPipe, bytes, chunkRows, cols, dstBase + r0);
					}
				}
			};
			await streamBook("candidate_selector.predecessor_codebook", 0);
			await streamBook("candidate_selector.successor_codebook", perBookRows);
			return cb;
		};
		const H = DFLASH2_HIDDEN;
		const single = async (name: string, rows: number, cols: number) => {
			const m = newQ4(rows, cols);
			await quantInto(m, name, 0);
			weights.set(name, m);
		};
		try {
			quant = runScoped(() =>
				device.createComputePipeline({ label: "df2_quant_q4", layout: "auto", compute: { module: device.createShaderModule({ code: QUANTIZE_BF16_TO_Q4_G64_WGSL }), entryPoint: "main" } }),
			);
			if (codebookQuant === "q3") {
				quantQ3 = runScoped(() =>
					device.createComputePipeline({ label: "df2_quant_q3", layout: "auto", compute: { module: device.createShaderModule({ code: DF2_QUANT_Q3_G64_WGSL }), entryPoint: "main" } }),
				);
			}
			if (convProjQuant === "q8") {
				quantQ8 = runScoped(() =>
					device.createComputePipeline({ label: "df2_quant_q8", layout: "auto", compute: { module: device.createShaderModule({ code: QUANTIZE_BF16_TO_Q8_G64_WGSL }), entryPoint: "main" } }),
				);
			}
			await single("fc.weight", H, DFLASH2_TAPS * H);
			weights.set(
				"candidate_selector.hidden_projection.weight",
				convProjQuant === "q8"
					? await quantQ8Single("candidate_selector.hidden_projection.weight")
					: await rawBuf("candidate_selector.hidden_projection.weight"),
			);
			for (const n of ["hidden_norm.weight", "norm.weight"]) weights.set(n, await f32Buf(n));
			if (codebookQuant === "q4" || codebookQuant === "q3") {
				weights.set("candidate_selector.codebooks_q4", await loadCodebooksQuant(opts.draftVocab, codebookQuant));
			} else {
				weights.set("candidate_selector.predecessor_codebook", await rawBuf("candidate_selector.predecessor_codebook"));
				weights.set("candidate_selector.successor_codebook", await rawBuf("candidate_selector.successor_codebook"));
			}
			for (let l = 0; l < DFLASH2_LAYERS; l++) {
				const p = `layers.${l}.`;
				for (const n of ["input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight", "attention_conv.base_kernel", "mlp_conv.base_kernel"]) {
					weights.set(p + n, await f32Buf(p + n));
				}
				for (const n of ["attention_conv.kernel_projection.weight", "mlp_conv.kernel_projection.weight"]) {
					weights.set(p + n, convProjQuant === "q8" ? await quantQ8Single(p + n) : await rawBuf(p + n));
				}
				await single(`${p}self_attn.o_proj.weight`, H, DF2_QD);
				await single(`${p}mlp.down_proj.weight`, H, DFLASH2_INTER);
				const qkv = newQ4(DF2_QKV, H);
				await quantInto(qkv, `${p}self_attn.q_proj.weight`, 0);
				await quantInto(qkv, `${p}self_attn.k_proj.weight`, DF2_QD);
				await quantInto(qkv, `${p}self_attn.v_proj.weight`, DF2_QD + DF2_KVD);
				weights.set(`${p}self_attn.qkv`, qkv);
				const gu = newQ4(DF2_GU, H);
				await quantInto(gu, `${p}mlp.gate_proj.weight`, 0);
				await quantInto(gu, `${p}mlp.up_proj.weight`, DFLASH2_INTER);
				weights.set(`${p}mlp.gate_up`, gu);
			}
			await flushTemps();
			drafter = runScoped(() => new InklingDFlash2Drafter(device, weights, borrowed, opts, owned));
			await drafter.prewarmHeadPreview();
			signal?.throwIfAborted();
			await drainGpu(false);
			return drafter;
		} catch (error) {
			if (drafter) {
				drafter.destroy();
			} else {
				destroyBuffers(owned);
			}
			throw error;
		} finally {
			loadReadScratch = null;
			destroyBuffers(temps.splice(0));
		}
	}
}

/** Throws unless `device` has the WebGPU subgroups (>= 8 lanes) the DFlash 2 kernels need. */
export function assertDFlash2Device(device: GPUDevice): void {
	const adapterInfo = (device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number } }).adapterInfo;
	if (!device.features.has("subgroups") || (adapterInfo?.subgroupMinSize ?? 0) < 8) {
		throw new Error("InklingDFlash2Drafter requires WebGPU subgroups with at least 8 lanes");
	}
}

/** What the drafter reads from a pre-quantized pack (`OpenPack`); `files` and `readObject` only for `usePackedDraftVocab`. */
export interface DFlash2PackSource {
	readonly manifest: { readonly tensors?: readonly unknown[]; readonly files?: OpenPack["manifest"]["files"] };
	readObject?: OpenPack["readObject"];
	readTensorSlice?: OpenPack["readTensorSlice"];
	readGlobal(globalOffset: number, length: number, opts?: { signal?: AbortSignal }): Promise<Uint8Array>;
}

/**
 * The target's `model.llm.embed_norm.weight` from a pre-quantized pack (stored raw BF16), checked against the
 * manifest's SHA-256, as f32. DFlash 2 normalizes its block embeddings with it; the target keeps it in a bank that
 * cannot be copied back from the GPU.
 */
export async function readPackEmbedNorm(pack: DFlash2PackSource, signal?: AbortSignal): Promise<Float32Array> {
	signal?.throwIfAborted();
	const name = "model.llm.embed_norm.weight";
	const t = (pack.manifest.tensors ?? []).find((x) => (x as { name?: unknown } | null)?.name === name) as
		| { encoding?: unknown; shape?: unknown; bytes?: unknown; globalOffset?: unknown; sha256?: unknown }
		| undefined;
	if (!t) throw new Error(`Pack manifest has no ${name}`);
	const bytes = DFLASH2_HIDDEN * 2;
	if (t.encoding !== "raw_bf16" || !Array.isArray(t.shape) || t.shape.length !== 1 || t.shape[0] !== DFLASH2_HIDDEN || t.bytes !== bytes) {
		throw new Error(`Pack ${name} must be raw_bf16 [${DFLASH2_HIDDEN}] (${bytes} bytes)`);
	}
	if (typeof t.globalOffset !== "number" || !Number.isSafeInteger(t.globalOffset) || t.globalOffset < 0) throw new RangeError(`Pack ${name} has a bad globalOffset`);
	if (typeof t.sha256 !== "string" || !/^[0-9a-f]{64}$/.test(t.sha256)) throw new Error(`Pack ${name} has no SHA-256`);
	const readPromise = pack.readTensorSlice
		? pack.readTensorSlice(t.globalOffset, bytes, signal ? { signal } : undefined)
		: pack.readGlobal(t.globalOffset, bytes, signal ? { signal } : undefined);
	const data = await awaitWithAbort(readPromise, signal);
	signal?.throwIfAborted();
	if (data.byteLength !== bytes) throw new Error(`Pack ${name}: read ${data.byteLength} of ${bytes} bytes`);
	const digestInput = data.buffer instanceof ArrayBuffer ? (data as Uint8Array<ArrayBuffer>) : new Uint8Array(data);
	const digest = new Uint8Array(await awaitWithAbort(crypto.subtle.digest("SHA-256", digestInput), signal));
	signal?.throwIfAborted();
	const hex = Array.from(digest, (x) => x.toString(16).padStart(2, "0")).join("");
	if (hex !== t.sha256) throw new Error(`Pack ${name} does not match its manifest SHA-256`);
	return decodeBf16ToF32(data);
}

/** What `dflash2DrafterFactory` reads from `InklingSpecLoop.fromPack` (see `SpecDrafterFactoryContext`). */
export interface DFlash2FactoryContext {
	device: GPUDevice;
	pack: DFlash2PackSource;
	target: { readonly maxGlobalPositions: number };
	bindings: { embed: InklingDFlash2Borrowed["embed"]; unembedQ4?: InklingDFlash2Borrowed["unembedQ4"]; headPreviewTable?: GPUBuffer; logitsScratch?: GPUBuffer };
	signal?: AbortSignal;
}

/**
 * A `drafterFactory` for `InklingSpecLoop.fromPack`: loads the DFlash 2 head over the pack's target (borrowing its BF16
 * embed, embed_norm and Q4 unembed). `url` may list sources of the same weights in order (e.g. a mirror, then the pinned
 * Hugging Face revision): each attempt reads one source only, and after a failure the next starts once the GPU queue
 * has drained and the signal is still live. `weightsId` defaults to the pinned release; pass another when the sources
 * serve different weights. `maxGlobalPositions` defaults to the target's. `usePackedDraftVocab` trims the candidates to
 * the pack's `files.draftVocab` ids (as the DSpark drafter's option does) and fails if the pack has none.
 */
export function dflash2DrafterFactory(
	url: string | readonly string[],
	opts: { weightsId?: string; maxGlobalPositions?: number; draftVocab?: Uint32Array; usePackedDraftVocab?: boolean; fetchFn?: typeof fetch; timing?: boolean; twoRowAnchorEmbed?: boolean; useF16ShXQ4?: boolean; headPreviewKTarget?: number; onSourceError?: (url: string, error: unknown) => void } & DFlash2LowMemoryOptions = {},
): (ctx: DFlash2FactoryContext) => Promise<InklingDFlash2Drafter> {
	const urls = typeof url === "string" ? [url] : [...url];
	const usePackedDraftVocab = opts.usePackedDraftVocab ?? false;
	if (typeof usePackedDraftVocab !== "boolean") throw new RangeError("usePackedDraftVocab must be a boolean");
	if (usePackedDraftVocab && opts.draftVocab) throw new RangeError("Choose draftVocab or usePackedDraftVocab");
	if (urls.length === 0 || urls.some((u) => typeof u !== "string" || !u.trim())) {
		throw new RangeError("dflash2DrafterFactory needs at least one non-empty URL");
	}
	if (opts.maxGlobalPositions !== undefined) validateMaxGlobalPositions(opts.maxGlobalPositions);
	const fixedWeightsId = opts.weightsId;
	const fixedMaxGlobalPositions = opts.maxGlobalPositions;
	const fixedDraftVocab: ArrayLike<number> | undefined = opts.draftVocab
		? (opts.draftVocab instanceof Uint32Array ? opts.draftVocab.slice() : Array.from(opts.draftVocab as ArrayLike<number>))
		: undefined;
	const fixedFetchFn = opts.fetchFn;
	const fixedTiming = opts.timing;
	const fixedTwoRowAnchorEmbed = assertOptionalBoolean("twoRowAnchorEmbed", opts.twoRowAnchorEmbed);
	const fixedUseF16ShXQ4 = assertOptionalBoolean("useF16ShXQ4", opts.useF16ShXQ4);
	const fixedHeadPreviewKTarget = opts.headPreviewKTarget;
	if (fixedHeadPreviewKTarget !== undefined && (!Number.isInteger(fixedHeadPreviewKTarget) || fixedHeadPreviewKTarget < 1 || fixedHeadPreviewKTarget > DFLASH2_VOCAB)) {
		throw new RangeError(`headPreviewKTarget (${fixedHeadPreviewKTarget}) must be an integer in 1..${DFLASH2_VOCAB}`);
	}
	const fixedLowMemory = assertOptionalBoolean("lowMemory", opts.lowMemory);
	const fixedCodebookQuant = assertOptionalQuant("codebookQuant", opts.codebookQuant, ["bf16", "q4", "q3"]);
	const fixedKvQuant = assertOptionalQuant("kvQuant", opts.kvQuant, ["f16", "q8", "q4"]);
	const fixedConvProjQuant = assertOptionalQuant("convProjQuant", opts.convProjQuant, ["bf16", "q8"]);
	const fixedOnSourceError = opts.onSourceError;
	return async (ctx) => {
		const { pack, signal } = ctx;
		signal?.throwIfAborted();
		// Checks that no other source could pass come first, so they fail once and before any read.
		assertDFlash2Device(ctx.device);
		const draftVocab = fixedDraftVocab ? snapshotDFlash2DraftVocab(fixedDraftVocab) : undefined;
		const { embed: rawEmbed, unembedQ4, headPreviewTable, logitsScratch } = ctx.bindings;
		if (!unembedQ4) throw new Error("DFlash 2 needs the target's Q4 unembed (a Q4 dense pack)");
		if (fixedTwoRowAnchorEmbed) validateTwoRowEmbedSlice(rawEmbed);
		const embed = fixedTwoRowAnchorEmbed ? { buffer: rawEmbed.buffer, offset: rawEmbed.offset, size: rawEmbed.size } : rawEmbed;
		const loadOpts: NonNullable<Parameters<typeof InklingDFlash2Drafter.fromUrl>[3]> = {
			weightsId: fixedWeightsId ?? DFLASH2_WEIGHTS_ID,
			maxGlobalPositions: fixedMaxGlobalPositions ?? ctx.target.maxGlobalPositions,
			...(draftVocab ? { draftVocab } : {}),
			...(fixedFetchFn ? { fetchFn: fixedFetchFn } : {}),
			...(fixedTiming ? { timing: true } : {}),
			...(fixedTwoRowAnchorEmbed ? { twoRowAnchorEmbed: true } : {}),
			...(fixedUseF16ShXQ4 ? { useF16ShXQ4: true } : {}),
			...(fixedHeadPreviewKTarget !== undefined ? { headPreviewKTarget: fixedHeadPreviewKTarget } : {}),
			...(fixedLowMemory ? { lowMemory: true } : {}),
			...(fixedCodebookQuant ? { codebookQuant: fixedCodebookQuant } : {}),
			...(fixedKvQuant ? { kvQuant: fixedKvQuant } : {}),
			...(fixedConvProjQuant ? { convProjQuant: fixedConvProjQuant } : {}),
			...(signal ? { signal } : {}),
		};
		// Snapshot the selected weights, limits and vocabulary before the pack read yields.
		let embedNorm: Float32Array;
		try {
			embedNorm = await readPackEmbedNorm(pack, signal);
			if (usePackedDraftVocab) {
				const readObject: OpenPack["readObject"] = async (which, readOpts) => {
					const readSignal = readOpts?.signal ?? signal;
					readSignal?.throwIfAborted();
					if (!pack.readObject) throw new Error("This pack cannot read its draftVocab");
					return awaitWithAbort(pack.readObject(which, readSignal ? { signal: readSignal } : undefined), readSignal);
				};
				loadOpts.draftVocab = await readPackedDraftVocab({ manifest: pack.manifest, readObject }, { unpaddedVocabSize: DFLASH2_VOCAB }, signal);
			}
		} catch (error) {
			signal?.throwIfAborted();
			throw error;
		}
		for (let i = 0; ; i++) {
			signal?.throwIfAborted();
			try {
				return await InklingDFlash2Drafter.fromUrl(
					ctx.device,
					urls[i]!,
					{ embed, embedNorm, unembedQ4, ...(headPreviewTable ? { headPreviewTable } : {}), ...(logitsScratch ? { logitsScratch } : {}) },
					loadOpts,
				);
			} catch (error) {
				if (signal?.aborted || i === urls.length - 1) throw error;
				fixedOnSourceError?.(urls[i]!, error);
				signal?.throwIfAborted();
				// The failed attempt may still have quantization work queued on buffers it just released.
				await awaitWithAbort(ctx.device.queue.onSubmittedWorkDone(), signal);
			}
		}
	};
}
