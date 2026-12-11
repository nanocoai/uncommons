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
//     after the correction, greedy chain walk from the anchor.
// Every draft row count is the trained block (8): a bidirectional block depends on all of its rows.

import type { OpenPack } from "../loader/inkling-opfs-store.ts";
import { decodeBf16ToF32, fetchSafetensorsHeader, fetchSafetensorsTensor } from "../loader/safetensors.ts";
import { QUANTIZE_BF16_TO_Q4_G64_WGSL, denseQuantBufferSizes, denseQuantizeDispatch, denseQuantizeParams } from "../webgpu/inkling-dense-quant.ts";
import { createQ4DrafterPipelines, q4DrafterFastWorkgroups, q4DrafterWorkgroups } from "../webgpu/inkling-dspark-q4-drafter.ts";
import {
	DFLASH_TREE_ACCEPT_STATE_U32S,
	DFLASH_TREE_MAX_DRAFT_DEPTH,
	DFLASH_TREE_MAX_WIDTH,
	DFLASH_TREE_META_U32S,
	DF2_TREE_BUILD_WGSL,
	dflashTreeBuildParams,
	type DFlashTreeBuildOptions,
} from "../webgpu/inkling-dflash-tree.ts";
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
const DF2_TOPK_CHUNK = 1024;
const DF2_SLOTS = DFLASH2_BLOCK - 1; // 7

/** Dynamic per-draft / per-commit uniform: [pos0, nCtx, numDraft, anchorFromHost, commitStart, commitRows, 0, 0]. */
const DF2_DYN_WGSL = `struct Dyn { pos0: u32, nCtx: u32, numDraft: u32, anchor: u32, commitStart: u32, commitRows: u32, _a: u32, _b: u32 }`;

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
 * The rings hold packed f16 pairs (one u32 per two dims), like the DSpark drafter's context cache.
 */
const df2KvWriteWGSL = (tree: boolean) => /* wgsl */ `${DF2_DYN_WGSL}
@group(0) @binding(0) var<uniform> d: Dyn;
@group(0) @binding(1) var<storage, read> KVRaw: array<f32>;
@group(0) @binding(2) var<storage, read> KN: array<f32>;
@group(0) @binding(3) var<storage, read_write> KRing: array<u32>;
@group(0) @binding(4) var<storage, read_write> VRing: array<u32>;
${tree ? `@group(0) @binding(5) var<storage, read> TreeAccept: array<u32, 16>;
@group(0) @binding(6) var<storage, read> TreeMeta: array<u32, 9>;` : ""}
var<workgroup> kRot: array<f32, 128>;
var<workgroup> sh: array<f32, 64>;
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
	let src = r * ${2 * DF2_KVD}u + kh * 128u;
	let dst = (pos % ${DF2_RING}u) * ${DF2_KVD}u + kh * 128u;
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
	let w = dst / 2u + i;
	KRing[w] = pack2x16float(vec2<f32>(kRot[2u * i], kRot[2u * i + 1u]));
	VRing[w] = pack2x16float(vec2<f32>(KVRaw[src + ${DF2_KVD}u + 2u * i], KVRaw[src + ${DF2_KVD}u + 2u * i + 1u]));
}`;
const DF2_KV_WRITE_WGSL = df2KvWriteWGSL(false);

/**
 * Split-K bidirectional block attention. Workgroup (kvHead, chunk): 256 threads = 32 queries (4 heads x 8 rows) x 8
 * lanes of 16 dims. Keys j < nCtx are ctx positions pos0 - nCtx + j in the ring; the rest are the 8 block rows.
 * Tiles 8 keys at a time into 8 KiB workgroup SRAM so all 32 queries share one cooperative K/V load & f16 unpack.
 */
const DF2_ATTN_PARTIAL_WGSL = /* wgsl */ `enable subgroups;
diagnostic(off, subgroup_uniformity);
${DF2_DYN_WGSL}
@group(0) @binding(0) var<uniform> d: Dyn;
@group(0) @binding(1) var<storage, read> QKV: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> KRing: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> VRing: array<vec2<u32>>;
fn h4(w: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y)); }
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
	let loadD4 = t & 31u;
	let pOff = part * 4u;
	for (var base = j0; base < j1; base += 8u) {
		let tileN = min(8u, j1 - base);
		let j = base + loadKeyOff;
		if (j < j1) {
			if (j < d.nCtx) {
				let o = (((ctxFirst + j) % ${DF2_RING}u) * ${DF2_KVD}u + kh * 128u) / 4u + loadD4;
				shK[t] = h4(KRing[o]);
				shV[t] = h4(VRing[o]);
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

/** Combine split-K partials -> Attn [8, 4096] (row-major, head-major within a row). One workgroup per query. */
const DF2_ATTN_COMBINE_WGSL = /* wgsl */ `struct P { nChunks: u32, _a: u32, _b: u32, _c: u32 }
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

/** Subgroup-reduced vec4 BF16 block matmul (WG=64, 128-bit coalesced W+X, branch-free B=8 fast path; requires subgroup_id and cols % 4 == 0). */
const DF2_BF16_MATMUL_SG_WGSL = /* wgsl */ `enable subgroups;
requires subgroup_id;
diagnostic(off, subgroup_uniformity);
struct P { rows: u32, cols: u32, B: u32, _p: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> W: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
var<workgroup> sh: array<f32, 128>;
@compute @workgroup_size(64)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_invocation_id) sgLane: u32,
	@builtin(subgroup_id) sgId: u32,
	@builtin(num_subgroups) numSg: u32,
) {
	let o = wg.x;
	let c4 = p.cols >> 2u;
	let B = min(p.B, 8u);
	let wBase = o * c4;
	var a0 = 0.0; var a1 = 0.0; var a2 = 0.0; var a3 = 0.0;
	var a4 = 0.0; var a5 = 0.0; var a6 = 0.0; var a7 = 0.0;
	if (B == 8u) {
		for (var c = lid.x; c < c4; c += 64u) {
			let wp = W[wBase + c];
			let wv = vec4<f32>(
				bitcast<f32>(wp.x << 16u),
				bitcast<f32>(wp.x & 0xffff0000u),
				bitcast<f32>(wp.y << 16u),
				bitcast<f32>(wp.y & 0xffff0000u),
			);
			a0 += dot(wv, X[c]);
			a1 += dot(wv, X[c4 + c]);
			a2 += dot(wv, X[2u * c4 + c]);
			a3 += dot(wv, X[3u * c4 + c]);
			a4 += dot(wv, X[4u * c4 + c]);
			a5 += dot(wv, X[5u * c4 + c]);
			a6 += dot(wv, X[6u * c4 + c]);
			a7 += dot(wv, X[7u * c4 + c]);
		}
	} else {
		for (var c = lid.x; c < c4; c += 64u) {
			let wp = W[wBase + c];
			let wv = vec4<f32>(
				bitcast<f32>(wp.x << 16u),
				bitcast<f32>(wp.x & 0xffff0000u),
				bitcast<f32>(wp.y << 16u),
				bitcast<f32>(wp.y & 0xffff0000u),
			);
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
	let s0 = subgroupAdd(a0); let s1 = subgroupAdd(a1); let s2 = subgroupAdd(a2); let s3 = subgroupAdd(a3);
	let s4 = subgroupAdd(a4); let s5 = subgroupAdd(a5); let s6 = subgroupAdd(a6); let s7 = subgroupAdd(a7);
	if (numSg == 1u) {
		if (sgLane == 0u) {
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
	if (sgLane == 0u) {
		let sb = sgId * 8u;
		sh[sb] = s0; sh[sb + 1u] = s1; sh[sb + 2u] = s2; sh[sb + 3u] = s3;
		sh[sb + 4u] = s4; sh[sb + 5u] = s5; sh[sb + 6u] = s6; sh[sb + 7u] = s7;
	}
	workgroupBarrier();
	if (lid.x < B) {
		var sum = 0.0;
		for (var s = 0u; s < numSg; s++) { sum += sh[s * 8u + lid.x]; }
		Y[lid.x * p.rows + o] = sum;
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

/** Stage 1: per (chunk of 1024 ids, slot) top-16 of Logits [7, stride] -> Cand1 (id, value) [7, nChunk1, 16]. */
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
	var vals: array<f32, 4>;
	var ids: array<u32, 4>;
	for (var k = 0u; k < 4u; k++) {
		let id = chunk * ${DF2_TOPK_CHUNK}u + k * 256u + t;
		ids[k] = select(0xffffffffu, id, id < p.valid);
		vals[k] = select(-3.4028234663852886e38, Logits[slot * p.stride + min(id, p.valid - 1u)], id < p.valid);
	}
${df2TopKBody(4)}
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

/** Stage 1 (subgroup_id fast path, register-resident scalars): per (chunk of 1024 ids, slot) top-16 of Logits [7, stride] -> Cand1 [7, nChunk1, 16]. */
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
	var i0 = select(0xffffffffu, id0, ok0); var v0 = select(-3.4028234663852886e38, Logits[base + min(id0, last)], ok0);
	var i1 = select(0xffffffffu, id1, ok1); var v1 = select(-3.4028234663852886e38, Logits[base + min(id1, last)], ok1);
	var i2 = select(0xffffffffu, id2, ok2); var v2 = select(-3.4028234663852886e38, Logits[base + min(id2, last)], ok2);
	var i3 = select(0xffffffffu, id3, ok3); var v3 = select(-3.4028234663852886e38, Logits[base + min(id3, last)], ok3);
	var bestV = -3.4028234663852886e38; var bestI = 0xffffffffu;
	if (v0 > bestV || (v0 == bestV && i0 < bestI)) { bestV = v0; bestI = i0; }
	if (v1 > bestV || (v1 == bestV && i1 < bestI)) { bestV = v1; bestI = i1; }
	if (v2 > bestV || (v2 == bestV && i2 < bestI)) { bestV = v2; bestI = i2; }
	if (v3 > bestV || (v3 == bestV && i3 < bestI)) { bestV = v3; bestI = i3; }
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
			else { v3 = -3.4028234663852886e38; i3 = 0xffffffffu; }
			bestV = -3.4028234663852886e38; bestI = 0xffffffffu;
			if (v0 > bestV || (v0 == bestV && i0 < bestI)) { bestV = v0; bestI = i0; }
			if (v1 > bestV || (v1 == bestV && i1 < bestI)) { bestV = v1; bestI = i1; }
			if (v2 > bestV || (v2 == bestV && i2 < bestI)) { bestV = v2; bestI = i2; }
			if (v3 > bestV || (v3 == bestV && i3 < bestI)) { bestV = v3; bestI = i3; }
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

/** Gather Q4_G64 rows Ids[r] of a [V, H] matrix into a dense [N, H] matrix (lo4: 8 words/group, meta: 1 word/group). */
const DF2_GATHER_Q4_ROWS_WGSL = /* wgsl */ `struct P { n: u32, gpr: u32, _a: u32, _b: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Ids: array<u32>;
@group(0) @binding(2) var<storage, read> SrcLo4: array<u32>;
@group(0) @binding(3) var<storage, read> SrcMeta: array<u32>;
@group(0) @binding(4) var<storage, read_write> DstLo4: array<u32>;
@group(0) @binding(5) var<storage, read_write> DstMeta: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let r = gid.y + gid.z * 65535u;
	if (r >= p.n) { return; }
	let src = Ids[r];
	let wpr = p.gpr * 8u;
	for (var w = gid.x; w < wpr; w += 64u) { DstLo4[r * wpr + w] = SrcLo4[src * wpr + w]; }
	if (gid.x < p.gpr) { DstMeta[r * p.gpr + gid.x] = SrcMeta[src * p.gpr + gid.x]; }
}`;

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
}

interface Q4Mat {
	lo4: GPUBuffer;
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
	kpA: GPUBuffer; // BF16 [576, H] (checkpoint values)
	kpM: GPUBuffer;
	qkv: Q4Mat;
	o: Q4Mat;
	gu: Q4Mat;
	down: Q4Mat;
	kRing: GPUBuffer;
	vRing: GPUBuffer;
}

type Step = { pipe: GPUComputePipeline; bg: GPUBindGroup; wg: () => [number, number, number] };

export interface DFlash2DraftResult {
	anchorToken: number;
	ctxLen: number;
	draftTokens: number[];
	gpuMs: number | null;
	wallMs: number;
	draftTokenIds?: { buffer: GPUBuffer; offset: number; size: number };
	debug?: { hidden: Float32Array; candIds: Uint32Array; candVals: Float32Array; scores: Float32Array };
}

export interface DFlash2DraftTreeOptions {
	/** Number of DFlash2 draft levels to score (`0..7`, default `min(7, max(1, width - 1))`). */
	numDraft?: number;
	/** Optional host prompt-copy continuation tokens after `anchorToken` (0..7 valid vocab IDs). */
	copyIds?: ArrayLike<number>;
	copyRate?: number;
	slope?: number;
	calibrate?: boolean;
	intercepts?: readonly number[];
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
	private readonly owned: GPUBuffer[];
	private readonly layers: Df2Layer[] = [];
	private readonly q4: ReturnType<typeof createQ4DrafterPipelines>;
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
	private readonly c1v: GPUBuffer;
	private readonly c1i: GPUBuffer;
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
	private readonly hp: GPUBuffer; // BF16 [256, H] (checkpoint values)
	private readonly hiddenNorm: GPUBuffer;
	private readonly finalNorm: GPUBuffer;
	private readonly predCb: GPUBuffer;
	private readonly succCb: GPUBuffer;
	private readonly borrowed: InklingDFlash2Borrowed;
	private readonly vocabStride: number;
	private readonly nChunk1: number;
	/** Candidate vocabulary size: the real vocabulary, or the opt-in `draftVocab` subset. */
	private readonly vocabN: number;
	private subset: { ids: GPUBuffer; lo4: GPUBuffer; meta: GPUBuffer } | null = null;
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
		gatherParamsBufs: GPUBuffer[];
		lastGatherWidth: number;
		commitCache: Map<string, { gatherBgs: GPUBindGroup[]; commitSteps: Step[] }>;
	} | null = null;

	private constructor(device: GPUDevice, weights: Map<string, GPUBuffer | Q4Mat>, borrowed: InklingDFlash2Borrowed, opts: { maxGlobalPositions?: number; timing?: boolean; draftVocab?: Uint32Array; weightsId?: string }, owned: GPUBuffer[]) {
		this.owned = owned;
		this.device = device;
		this.borrowed = borrowed;
		this.maxGlobalPositions = opts.maxGlobalPositions ?? 1 << 20;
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
		const dv = opts.draftVocab ? snapshotDFlash2DraftVocab(opts.draftVocab) : null;
		this.vocabN = dv ? dv.length : DFLASH2_VOCAB;
		this.vocabStride = Math.ceil(this.vocabN / 64) * 64;
		this.logitsBuf = buf(DF2_SLOTS * this.vocabStride * 4);
		this.nChunk1 = Math.ceil(this.vocabN / DF2_TOPK_CHUNK);
		this.c1v = buf(DF2_SLOTS * this.nChunk1 * 16 * 4);
		this.c1i = buf(DF2_SLOTS * this.nChunk1 * 16 * 4);
		this.candV = buf(DF2_SLOTS * 16 * 4);
		this.candI = buf(DF2_SLOTS * 16 * 4);
		this.hpBuf = buf(B * DFLASH2_SELECTOR_RANK * 4);
		this.scoresBuf = buf(DF2_SLOTS * 256 * 4);
		this.outTokBuf = buf(B * 4);
		this.outTokRead = buf(B * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, "df2_out_read");
		this.partAcc = buf(DF2_MAX_CHUNKS * DF2_QUERIES * 128 * 4);
		this.partML = buf(DF2_MAX_CHUNKS * DF2_QUERIES * 8);
		this.combineParams = buf(16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, "df2_combine_p");
		this.tapsBuf = buf(B * DFLASH2_TAPS * H * 4);
		this.hctxRaw = buf(B * H * 4);
		this.hctx = buf(B * H * 4);
		this.kvRaw = buf(B * 2 * DF2_KVD * 4);
		this.fc = W("fc.weight") as Q4Mat;
		this.hp = W("candidate_selector.hidden_projection.weight") as GPUBuffer;
		this.hiddenNorm = W("hidden_norm.weight") as GPUBuffer;
		this.finalNorm = W("norm.weight") as GPUBuffer;
		this.predCb = W("candidate_selector.predecessor_codebook") as GPUBuffer;
		this.succCb = W("candidate_selector.successor_codebook") as GPUBuffer;
		for (let l = 0; l < DFLASH2_LAYERS; l++) {
			const p = `layers.${l}.`;
			this.layers.push({
				inNorm: W(`${p}input_layernorm.weight`) as GPUBuffer,
				postNorm: W(`${p}post_attention_layernorm.weight`) as GPUBuffer,
				qNorm: W(`${p}self_attn.q_norm.weight`) as GPUBuffer,
				kNorm: W(`${p}self_attn.k_norm.weight`) as GPUBuffer,
				baseA: W(`${p}attention_conv.base_kernel`) as GPUBuffer,
				baseM: W(`${p}mlp_conv.base_kernel`) as GPUBuffer,
				kpA: W(`${p}attention_conv.kernel_projection.weight`) as GPUBuffer,
				kpM: W(`${p}mlp_conv.kernel_projection.weight`) as GPUBuffer,
				qkv: W(`${p}self_attn.qkv`) as Q4Mat,
				o: W(`${p}self_attn.o_proj.weight`) as Q4Mat,
				gu: W(`${p}mlp.gate_up`) as Q4Mat,
				down: W(`${p}mlp.down_proj.weight`) as Q4Mat,
				kRing: buf(DF2_RING * DF2_KVD * 2),
				vRing: buf(DF2_RING * DF2_KVD * 2),
			});
		}
		const hasSgId =
			device.features.has("subgroups") &&
			(globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("subgroup_id") ?? false);
		const mk = (label: string, code: string) =>
			device.createComputePipeline({ label, layout: "auto", compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" } });
		this.pipes = {
			embed: mk("df2_embed", DF2_EMBED_WGSL),
			rms: mk("df2_rmsnorm", DF2_RMSNORM_WGSL),
			convIn: mk("df2_conv_in", df2ConvWGSL(0)),
			convOut: mk("df2_conv_out_add", df2ConvWGSL(1)),
			qkRope: mk("df2_qk_rope", DF2_QK_ROPE_WGSL),
			kvWrite: mk("df2_kv_write", DF2_KV_WRITE_WGSL),
			attn: mk("df2_attn_partial", DF2_ATTN_PARTIAL_WGSL),
			combine: mk("df2_attn_combine", DF2_ATTN_COMBINE_WGSL),
			swiglu: mk("df2_swiglu", DF2_SWIGLU_WGSL),
			bf16mm: mk("df2_bf16_matmul", hasSgId ? DF2_BF16_MATMUL_SG_WGSL : DF2_BF16_MATMUL_WGSL),
			topk1: mk("df2_topk1", hasSgId ? DF2_TOPK1_SG_WGSL : DF2_TOPK1_WGSL),
			topk2: mk("df2_topk2", hasSgId ? df2TopK2SgWGSL(this.nChunk1) : df2TopK2WGSL(this.nChunk1)),
			scores: mk("df2_scores", DF2_SCORES_WGSL),
			walk: mk("df2_walk", DF2_WALK_WGSL),
			gather: mk("df2_gather_q4_rows", DF2_GATHER_Q4_ROWS_WGSL),
			mapCand: mk("df2_map_cand", DF2_MAP_CAND_WGSL),
		};
		const embedNormBuf = buf(H * 4);
		device.queue.writeBuffer(embedNormBuf, 0, borrowed.embedNorm as Float32Array<ArrayBuffer>);
		this.embedBg = this.bg(this.pipes.embed!, [this.dyn, { buffer: borrowed.embed.buffer, offset: borrowed.embed.offset, size: borrowed.embed.size }, embedNormBuf, this.xBuf]);
		if (dv) {
			// Opt-in trimmed candidate vocabulary: gather the subset's Q4 head rows once; candidates are mapped back to
			// vocabulary ids before the selector (codebooks are indexed by id), and verification stays full-vocabulary.
			const gpr = H / 64;
			const ids = buf(dv.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, "df2_vocab_ids");
			device.queue.writeBuffer(ids, 0, dv as Uint32Array<ArrayBuffer>);
			const lo4 = buf(dv.length * gpr * 32, GPUBufferUsage.STORAGE, "df2_vocab_lo4");
			const meta = buf(dv.length * gpr * 4, GPUBufferUsage.STORAGE, "df2_vocab_meta");
			const u = borrowed.unembedQ4;
			const enc = device.createCommandEncoder({ label: "df2_vocab_gather" });
			const pass = enc.beginComputePass();
			pass.setPipeline(this.pipes.gather!);
			pass.setBindGroup(0, this.bg(this.pipes.gather!, [this.uni([dv.length, gpr, 0, 0]), ids, u.lo4, u.meta, lo4, meta]));
			pass.dispatchWorkgroups(1, Math.min(dv.length, 65535), Math.ceil(dv.length / 65535));
			pass.end();
			device.queue.submit([enc.finish()]);
			this.subset = { ids, lo4, meta };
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
		const pipe = this.q4.getBlockMatmulFixedB(B, add);
		const gpr = m.cols / 64;
		const lo4 = { buffer: m.lo4, offset: rowOff * gpr * 32, size: rows * gpr * 32 };
		const meta = { buffer: m.meta, offset: rowOff * gpr * 4, size: rows * gpr * 4 };
		const bg = this.bg(pipe, [this.uni([rows, m.cols, B, 0]), lo4, meta, x, y]);
		const wg = q4DrafterFastWorkgroups(rows);
		return { pipe, bg, wg: () => [wg, 1, 1] };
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
			st.push({ pipe: P.bf16mm!, bg: this.bg(P.bf16mm!, [kpP, L.kpA, this.aBuf, this.coefA]), wg: () => [DFLASH2_CONV_COEFFS, 1, 1] });
			st.push({ pipe: P.convIn!, bg: this.bg(P.convIn!, [this.aBuf, this.coefA, L.baseA, this.a2Buf]), wg: convWg });
			st.push(this.matStep(L.qkv, this.a2Buf, this.qkvBuf, B));
			st.push({ pipe: P.qkRope!, bg: this.bg(P.qkRope!, [this.dyn, this.qkvBuf, L.qNorm, L.kNorm]), wg: () => [DFLASH2_HEADS + DFLASH2_KV_HEADS, B, 1] });
			st.push({ pipe: P.attn!, bg: this.bg(P.attn!, [this.dyn, this.qkvBuf, L.kRing, L.vRing, this.partAcc, this.partML]), wg: () => [DFLASH2_KV_HEADS, this.nChunksCur, 1] });
			st.push({ pipe: P.combine!, bg: this.bg(P.combine!, [this.combineParams, this.partAcc, this.partML, this.attnBuf]), wg: () => [DF2_QUERIES, 1, 1] });
			st.push(this.matStep(L.o, this.attnBuf, this.oBuf, B));
			st.push({ pipe: P.convOut!, bg: this.bg(P.convOut!, [this.oBuf, this.coefA, L.baseA, this.xBuf]), wg: convWg });
			st.push({ pipe: P.rms!, bg: this.bg(P.rms!, [rmsP, this.xBuf, L.postNorm, this.aBuf]), wg: () => [B, 1, 1] });
			st.push({ pipe: P.bf16mm!, bg: this.bg(P.bf16mm!, [kpP, L.kpM, this.aBuf, this.coefM]), wg: () => [DFLASH2_CONV_COEFFS, 1, 1] });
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
		// candidates: Q4 target head over the real vocabulary, two-stage top-16
		{
			const pipe = this.q4.getBatchedUnembedFixedB(n);
			const u = this.borrowed.unembedQ4;
			const lo4 = this.subset ? this.subset.lo4 : u.lo4;
			const meta = this.subset ? this.subset.meta : u.meta;
			const bg = this.bg(pipe, [this.uni([this.vocabN, this.vocabStride, H, n]), lo4, meta, this.hidBuf, this.logitsBuf]);
			const wg = q4DrafterWorkgroups(this.vocabN);
			st.push({ pipe, bg, wg: () => [wg, 1, 1] });
		}
		st.push({ pipe: P.topk1!, bg: this.bg(P.topk1!, [this.uni([this.vocabN, this.vocabStride, this.nChunk1, 0]), this.logitsBuf, this.c1v, this.c1i]), wg: () => [this.nChunk1, n, 1] });
		st.push({ pipe: P.topk2!, bg: this.bg(P.topk2!, [this.c1v, this.c1i, this.candV, this.candI]), wg: () => [n, 1, 1] });
		if (this.subset) st.push({ pipe: P.mapCand!, bg: this.bg(P.mapCand!, [this.uni([n * DFLASH2_TOPK, 0, 0, 0]), this.subset.ids, this.candI]), wg: () => [1, 1, 1] });
		st.push({ pipe: P.bf16mm!, bg: this.bg(P.bf16mm!, [this.uni([DFLASH2_SELECTOR_RANK, H, n, 0]), this.hp, this.hidBuf, this.hpBuf]), wg: () => [DFLASH2_SELECTOR_RANK, 1, 1] });
		st.push({ pipe: P.scores!, bg: this.bg(P.scores!, [this.dyn, this.predCb, this.succCb, this.hpBuf, this.candI, this.candV, this.scoresBuf]), wg: () => [n, 1, 1] });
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

	private writeDyn(v: Partial<{ pos0: number; nCtx: number; numDraft: number; anchor: number; commitStart: number; commitRows: number }>): void {
		const d = this.dynHost;
		if (v.pos0 !== undefined) d[0] = v.pos0;
		if (v.nCtx !== undefined) d[1] = v.nCtx;
		if (v.numDraft !== undefined) d[2] = v.numDraft;
		if (v.anchor !== undefined) d[3] = v.anchor;
		if (v.commitStart !== undefined) d[4] = v.commitStart;
		if (v.commitRows !== undefined) d[5] = v.commitRows;
		this.device.queue.writeBuffer(this.dyn, 0, d);
	}

	private encode(pass: GPUComputePassEncoder, steps: Step[], limit = steps.length): void {
		for (let i = 0; i < limit; i++) {
			const s = steps[i]!;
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
		let total = 0;
		for (const b of new Set(this.owned)) total += b.size;
		return total;
	}

	async ensureContextCapacity(_n: number): Promise<void> {}

	reset(): void {
		this.ctxLen = 0;
		this.pendingGpuCommitRows = 0;
		this.pendingTreeCommit = false;
		this.stateSnapshots?.invalidateAll();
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
		return `dflash2-ring:v1:${DFLASH2_LAYERS}x${DF2_RING}x${DF2_KVD}:f16:k-then-v-per-layer:${this.weightsId}`;
	}

	private assertNoPendingGpuCommit(): void {
		if (this.pendingGpuCommitRows) throw new Error("InklingDFlash2Drafter: a GPU commit is pending; call advanceContext() first");
	}

	/** Capture the drafter state at the current context length (GPU copy; await `ready` before restoring). */
	captureState(): InklingStateSnapshot {
		if (this.destroyed) throw new Error("InklingDFlash2Drafter destroyed");
		this.assertNoPendingGpuCommit();
		this.stateSnapshots ??= new InklingStateSnapshots(this.device, DF2_STATE_LABEL);
		return this.stateSnapshots.capture(this.ctxLen, this.stateSources());
	}

	/** Throws where `restoreState(snapshot)` would on the drafter's side, before anything is written. */
	validateRestoreState(snapshot: InklingStateSnapshot): void {
		if (this.destroyed) throw new Error("InklingDFlash2Drafter destroyed");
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
		return this.stateSnapshots.exportSnapshot(snapshot, this.stateLayout(), []);
	}

	/** Throws where `importState(state)` would, before anything is written (a composed loop checks this before the target). */
	validateImportState(state: InklingExportedState): void {
		if (this.destroyed) throw new Error("InklingDFlash2Drafter destroyed");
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
		await this.stateSnapshots.importStateChecked(state, this.stateLayout(), [], this.stateSources(), {
			slots: this.maxGlobalPositions,
			blockedBy8: false,
		}, () => this.reset(), (position) => {
			this.ctxLen = position;
		}, preserveSnapshotsThrough);
	}

	/** Append ctx rows from target taps [count, 4, H] (any count; committed in chunks of <= 8 rows). */
	async commitContextTaps(taps: Float32Array, count: number, opts: { noWait?: boolean } = {}): Promise<void> {
		if (this.destroyed) throw new Error("InklingDFlash2Drafter destroyed");
		const stride = DFLASH2_TAPS * DFLASH2_HIDDEN;
		if (taps.length < count * stride) throw new RangeError("taps too short");
		for (let r0 = 0; r0 < count; r0 += DFLASH2_BLOCK) {
			const rows = Math.min(DFLASH2_BLOCK, count - r0);
			this.device.queue.writeBuffer(this.tapsBuf, 0, taps as Float32Array<ArrayBuffer>, r0 * stride, rows * stride);
			this.writeDyn({ commitStart: this.ctxLen, commitRows: rows });
			const enc = this.device.createCommandEncoder({ label: "df2_commit" });
			const pass = enc.beginComputePass({ label: "df2_commit" });
			this.encode(pass, this.commitProgram(rows));
			pass.end();
			this.device.queue.submit([enc.finish()]);
			this.ctxLen += rows;
		}
		if (!opts.noWait) await this.device.queue.onSubmittedWorkDone();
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
		if (this.destroyed) throw new Error("InklingDFlash2Drafter destroyed");
		if (this.pendingGpuCommitRows) throw new Error("advanceContext() must follow the previous encodeCommitFromGpu()");
		const n = src.numRows;
		if (!Number.isInteger(n) || n < 1 || n > DFLASH2_BLOCK) throw new RangeError(`numRows (${n}) must be 1..${DFLASH2_BLOCK}`);
		if (src.tapIds.length !== DFLASH2_TAPS) throw new RangeError(`tapIds must list ${DFLASH2_TAPS} taps`);
		const rowBytes = DFLASH2_HIDDEN * 4;
		for (let t = 0; t < DFLASH2_TAPS; t++) {
			const b = src.tapBufs.get(src.tapIds[t]!);
			if (!b) throw new RangeError(`Missing tap buffer for id ${src.tapIds[t]}`);
			for (let r = 0; r < n; r++) enc.copyBufferToBuffer(b, r * rowBytes, this.tapsBuf, (r * DFLASH2_TAPS + t) * rowBytes, rowBytes);
		}
		this.writeDyn({ commitStart: this.ctxLen, commitRows: n });
		const pass = enc.beginComputePass({ label: "df2_gpu_commit", ...(src.timestampWrites ? { timestampWrites: src.timestampWrites } : {}) });
		this.encode(pass, this.commitProgram(n));
		pass.end();
		this.pendingGpuCommitRows = n;
	}

	advanceContext(committed: number): void {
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
			const buildPipe = this.device.createComputePipeline({
				label: "df2_tree_build",
				layout: "auto",
				compute: { module: this.device.createShaderModule({ label: "df2_tree_build", code: DF2_TREE_BUILD_WGSL }), entryPoint: "main" },
			});
			const gatherPipe = this.device.createComputePipeline({
				label: "df2_tree_gather_taps",
				layout: "auto",
				compute: { module: this.device.createShaderModule({ label: "df2_tree_gather_taps", code: DF2_TREE_GATHER_TAPS_WGSL }), entryPoint: "main" },
			});
			const kvWritePipe = this.device.createComputePipeline({
				label: "df2_tree_kv_write",
				layout: "auto",
				compute: { module: this.device.createShaderModule({ code: df2KvWriteWGSL(true) }), entryPoint: "main" },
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
				gatherParamsBufs,
				lastGatherWidth: 0,
				commitCache: new Map(),
			};
			this.owned.push(...allocated);
			return this.treeRes;
		} catch (error) {
			for (const buffer of allocated) buffer.destroy();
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
		if (this.destroyed) throw new Error("InklingDFlash2Drafter destroyed");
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
	): { numDraft: number; copyLen: number; paramsAb: ArrayBuffer } {
		if (this.destroyed) throw new Error("InklingDFlash2Drafter destroyed");
		if (this.draftReadbackInFlight) throw new Error("DFlash 2 draft readback is already in progress");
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
		const paramsAb = dflashTreeBuildParams(buildOpts);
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
		return { numDraft, copyLen, paramsAb };
	}

	private encodeDraftTreePrepared(
		enc: GPUCommandEncoder,
		anchorToken: number,
		prepared: { numDraft: number; copyLen: number; paramsAb: ArrayBuffer },
		timestampWrites?: GPUComputePassTimestampWrites,
	): DFlash2DraftTreeBuffers {
		const { numDraft, copyLen, paramsAb } = prepared;
		const tr = this.ensureTreeResources();
		this.device.queue.writeBuffer(tr.paramsBuf, 0, paramsAb);
		if (copyLen > 0) {
			this.device.queue.writeBuffer(tr.copyIdsBuf, 0, this.copyIdsHost);
		}
		const pass = enc.beginComputePass({
			label: "df2_draft_tree",
			...(timestampWrites ? { timestampWrites } : {}),
		});
		if (numDraft > 0) {
			const nCtx = Math.min(this.ctxLen, DF2_CTX_USE);
			this.updateCombineChunks(nCtx);
			this.writeDyn({ pos0: this.ctxLen, nCtx, numDraft, anchor: anchorToken });
			pass.setPipeline(this.pipes.embed!);
			pass.setBindGroup(0, this.embedBg);
			pass.dispatchWorkgroups(2);
			this.encode(pass, this.draftSteps);
			// Tree drafting consumes `scoresBuf` + `candI` directly in `tr.buildPipe`, skipping the unused linear `P.walk` step.
			const tail = this.tailProgram(numDraft === 1 ? DF2_SLOTS : numDraft);
			const tailCount = tail.length > 0 && tail[tail.length - 1]!.pipe === this.pipes.walk ? tail.length - 1 : tail.length;
			this.encode(pass, tail, tailCount);
		}
		pass.setPipeline(tr.buildPipe);
		pass.setBindGroup(0, tr.buildBg);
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
				ctxLen: this.ctxLen,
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
				rawCopy = tr.readBuf.getMappedRange().slice(0);
			} finally {
				tr.readBuf.unmap();
			}
			const tokens = new Uint32Array(rawCopy, 0, DFLASH_TREE_MAX_WIDTH);
			const parents = new Uint32Array(rawCopy, 32, DFLASH_TREE_MAX_WIDTH);
			const meta = new Uint32Array(rawCopy, 64, DFLASH_TREE_META_U32S);
			let gpuMs: number | null = null;
			if (this.ts) {
				await this.ts.read.mapAsync(GPUMapMode.READ);
				try {
					const t = new BigUint64Array(this.ts.read.getMappedRange().slice(0));
					gpuMs = Number(t[1]! - t[0]!) / 1e6;
				} finally {
					this.ts.read.unmap();
				}
			}
			return {
				anchorToken,
				ctxLen: this.ctxLen,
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
		if (this.destroyed) throw new Error("InklingDFlash2Drafter destroyed");
		if (this.draftReadbackInFlight) throw new Error("DFlash 2 draft readback is already in progress");
		if (!Number.isInteger(numDraft) || numDraft < 1 || numDraft > DF2_SLOTS) throw new RangeError("numDraft must be 1..7");
		if (!Number.isInteger(anchorToken) || anchorToken < 0 || anchorToken >= DFLASH2_VOCAB) {
			throw new RangeError(`anchorToken (${anchorToken}) must be an integer in [0, ${DFLASH2_VOCAB - 1}]`);
		}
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
		this.writeDyn({ pos0: this.ctxLen, nCtx, numDraft, anchor: anchorToken });
		const pass = enc.beginComputePass({
			label: "df2_draft",
			...(opts.timestampWrites ? { timestampWrites: opts.timestampWrites } : {}),
		});
		pass.setPipeline(this.pipes.embed!);
		pass.setBindGroup(0, this.embedBg);
		pass.dispatchWorkgroups(2);
		this.encode(pass, this.draftSteps);
		// Debug exposes every slot, and the single-row Q4 head uses a different reduction.
		this.encode(pass, this.tailProgram(opts.debug || numDraft === 1 ? DF2_SLOTS : numDraft));
		pass.end();
		return { buffer: this.outTokBuf, offset: 0, size: numDraft * 4 };
	}

	/** Draft `numDraft` (1..7) tokens after `anchor` with the full 8-row block. */
	async draftBlock(anchorToken: number, numDraft: number, opts: { gpuOnly?: boolean; debug?: boolean } = {}): Promise<DFlash2DraftResult> {
		this.validateDraftBlockArgs(anchorToken, numDraft);
		const t0 = performance.now();
		const H = DFLASH2_HIDDEN;
		const enc = this.device.createCommandEncoder({ label: "df2_draft" });
		const draftTokenIds = this.encodeDraftBlock(enc, anchorToken, numDraft, {
			debug: opts.debug,
			...(this.ts ? { timestampWrites: { querySet: this.ts.qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {}),
		});
		if (opts.gpuOnly) {
			this.device.queue.submit([enc.finish()]);
			return { anchorToken, ctxLen: this.ctxLen, draftTokens: [], gpuMs: null, wallMs: performance.now() - t0, draftTokenIds };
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
				await buffer.mapAsync(GPUMapMode.READ);
				try {
					return buffer.getMappedRange().slice(0);
				} finally {
					buffer.unmap();
				}
			};
			const toks = Array.from(new Uint32Array(await read(this.outTokRead)).subarray(0, numDraft));
			let gpuMs: number | null = null;
			if (this.ts) {
				const t = new BigUint64Array(await read(this.ts.read));
				gpuMs = Number(t[1]! - t[0]!) / 1e6;
			}
			const res: DFlash2DraftResult = { anchorToken, ctxLen: this.ctxLen, draftTokens: toks, gpuMs, wallMs: performance.now() - t0 };
			if (dbg) {
				res.debug = { hidden: new Float32Array(await read(dbg.hid)), candIds: new Uint32Array(await read(dbg.ci)), candVals: new Float32Array(await read(dbg.cv)), scores: new Float32Array(await read(dbg.sc)) };
			}
			return res;
		} finally {
			this.draftReadbackInFlight = false;
			if (debugBuffers) for (const buffer of debugBuffers) buffer.destroy();
		}
	}

	destroy(): void {
		if (this.destroyed) return;
		this.destroyed = true;
		this.stateSnapshots?.destroyAll();
		this.treeRes?.commitCache.clear();
		this.treeRes = null;
		this.commitStaticSteps.clear();
		this.commitSteps.clear();
		this.tailSteps.clear();
		for (const b of this.owned) b.destroy();
		this.ts?.qs.destroy();
	}

	/**
	 * Load the released head from a safetensors URL (HTTP range reads). Dense projections are quantized to Q4_G64 on
	 * the GPU (q/k/v fused per layer, gate/up fused); norms and conv bases become f32; codebooks stay BF16.
	 */
	static async fromUrl(
		device: GPUDevice,
		url: string,
		borrowed: InklingDFlash2Borrowed,
		opts: { maxGlobalPositions?: number; timing?: boolean; fetchFn?: typeof fetch; draftVocab?: Uint32Array; weightsId?: string; signal?: AbortSignal } = {},
	): Promise<InklingDFlash2Drafter> {
		const signal = opts.signal;
		signal?.throwIfAborted();
		assertDFlash2Device(device);
		// Keep the weights identity and load options stable across asynchronous weight reads.
		opts = { ...opts };
		// Reject a malformed draft vocabulary before any download.
		if (opts.draftVocab) opts = { ...opts, draftVocab: snapshotDFlash2DraftVocab(opts.draftVocab) };
		const baseFetch = opts.fetchFn ?? fetch;
		const fetchFn = (signal ? (input: RequestInfo | URL, init?: RequestInit) => baseFetch(input, { ...init, signal }) : baseFetch) as typeof fetch;
		const header = await fetchSafetensorsHeader(url, { fetchFn });
		const expected = expectedDFlash2Shapes();
		for (const [name, shape] of expected) {
			const e = header.tensors.get(name);
			if (!e) throw new Error(`DFlash 2 checkpoint is missing ${name}`);
			if (e.dtype !== "BF16" || e.shape.join(",") !== shape.join(",")) throw new Error(`DFlash 2 ${name}: ${e.dtype} [${e.shape}] != BF16 [${shape}]`);
		}
		const quant = device.createComputePipeline({ label: "df2_quant_q4", layout: "auto", compute: { module: device.createShaderModule({ code: QUANTIZE_BF16_TO_Q4_G64_WGSL }), entryPoint: "main" } });
		const weights = new Map<string, GPUBuffer | Q4Mat>();
		const temps: GPUBuffer[] = [];
		const maxStagingBytes = 250 * 1024 * 1024;
		let stagingBytes = 0;
		const owned: GPUBuffer[] = [];
		const allocate = (size: number, usage: number, ledger = owned) => {
			const buffer = device.createBuffer({ size, usage });
			ledger.push(buffer);
			return buffer;
		};
		const read = async (name: string) => {
			signal?.throwIfAborted();
			return (await fetchSafetensorsTensor(url, header, name, { fetchFn })).bytes;
		};
		const newQ4 = (rows: number, cols: number): Q4Mat => {
			const sz = denseQuantBufferSizes("q4", rows, cols);
			return {
				lo4: allocate(sz.lo4Bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST),
				meta: allocate(sz.metaBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST),
				rows,
				cols,
			};
		};
		const quantInto = async (dst: Q4Mat, name: string, dstRowOffset: number) => {
			const bytes = await read(name);
			const [rows, cols] = header.tensors.get(name)!.shape as [number, number];
			const srcBytes = Math.ceil(bytes.byteLength / 4) * 4;
			const paramBytes = 16;
			if (temps.length > 0 && stagingBytes + srcBytes + paramBytes > maxStagingBytes) {
				await device.queue.onSubmittedWorkDone();
				signal?.throwIfAborted();
				for (const t of temps.splice(0)) t.destroy();
				stagingBytes = 0;
			}
			const src = allocate(srcBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, temps);
			device.queue.writeBuffer(src, 0, bytes as Uint8Array<ArrayBuffer>);
			const params = allocate(paramBytes, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, temps);
			stagingBytes += srcBytes + paramBytes;
			device.queue.writeBuffer(params, 0, denseQuantizeParams(rows, cols, 0, dstRowOffset));
			const enc = device.createCommandEncoder();
			const pass = enc.beginComputePass();
			pass.setPipeline(quant);
			pass.setBindGroup(0, device.createBindGroup({ layout: quant.getBindGroupLayout(0), entries: [
				{ binding: 0, resource: { buffer: params } }, { binding: 1, resource: { buffer: src } },
				{ binding: 2, resource: { buffer: dst.lo4 } }, { binding: 3, resource: { buffer: dst.meta } }] }));
			const [x, y, z] = denseQuantizeDispatch(rows, cols);
			pass.dispatchWorkgroups(x, y, z);
			pass.end();
			device.queue.submit([enc.finish()]);
		};
		const f32Buf = async (name: string) => {
			const f = decodeBf16ToF32(await read(name));
			const b = allocate(Math.ceil(f.byteLength / 16) * 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
			device.queue.writeBuffer(b, 0, f as Float32Array<ArrayBuffer>);
			return b;
		};
		const rawBuf = async (name: string) => {
			const bytes = await read(name);
			const b = allocate(Math.ceil(bytes.byteLength / 4) * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
			device.queue.writeBuffer(b, 0, bytes as Uint8Array<ArrayBuffer>);
			return b;
		};
		const H = DFLASH2_HIDDEN;
		const single = async (name: string, rows: number, cols: number) => {
			const m = newQ4(rows, cols);
			await quantInto(m, name, 0);
			weights.set(name, m);
		};
		try {
			await single("fc.weight", H, DFLASH2_TAPS * H);
			weights.set("candidate_selector.hidden_projection.weight", await rawBuf("candidate_selector.hidden_projection.weight"));
			for (const n of ["hidden_norm.weight", "norm.weight"]) weights.set(n, await f32Buf(n));
			weights.set("candidate_selector.predecessor_codebook", await rawBuf("candidate_selector.predecessor_codebook"));
			weights.set("candidate_selector.successor_codebook", await rawBuf("candidate_selector.successor_codebook"));
			for (let l = 0; l < DFLASH2_LAYERS; l++) {
				const p = `layers.${l}.`;
				for (const n of ["input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight", "attention_conv.base_kernel", "mlp_conv.base_kernel"]) {
					weights.set(p + n, await f32Buf(p + n));
				}
				for (const n of ["attention_conv.kernel_projection.weight", "mlp_conv.kernel_projection.weight"]) weights.set(p + n, await rawBuf(p + n));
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
			await device.queue.onSubmittedWorkDone();
			signal?.throwIfAborted();
			for (const t of temps.splice(0)) t.destroy();
			return new InklingDFlash2Drafter(device, weights, borrowed, opts, owned);
		} catch (error) {
			for (const buffer of owned) buffer.destroy();
			throw error;
		} finally {
			for (const buffer of temps) buffer.destroy();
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
	readGlobal(globalOffset: number, length: number): Promise<Uint8Array>;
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
	const data = await pack.readGlobal(t.globalOffset, bytes);
	signal?.throwIfAborted();
	if (data.byteLength !== bytes) throw new Error(`Pack ${name}: read ${data.byteLength} of ${bytes} bytes`);
	const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", data as Uint8Array<ArrayBuffer>));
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
	bindings: { embed: InklingDFlash2Borrowed["embed"]; unembedQ4?: InklingDFlash2Borrowed["unembedQ4"] };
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
	opts: { weightsId?: string; maxGlobalPositions?: number; draftVocab?: Uint32Array; usePackedDraftVocab?: boolean; fetchFn?: typeof fetch; timing?: boolean; onSourceError?: (url: string, error: unknown) => void } = {},
): (ctx: DFlash2FactoryContext) => Promise<InklingDFlash2Drafter> {
	const urls = typeof url === "string" ? [url] : [...url];
	const usePackedDraftVocab = opts.usePackedDraftVocab ?? false;
	if (typeof usePackedDraftVocab !== "boolean") throw new RangeError("usePackedDraftVocab must be a boolean");
	if (usePackedDraftVocab && opts.draftVocab) throw new RangeError("Choose draftVocab or usePackedDraftVocab");
	if (urls.length === 0) throw new RangeError("dflash2DrafterFactory needs at least one URL");
	return async (ctx) => {
		const { pack, signal } = ctx;
		signal?.throwIfAborted();
		// Checks that no other source could pass come first, so they fail once and before any read.
		assertDFlash2Device(ctx.device);
		const draftVocab = opts.draftVocab ? snapshotDFlash2DraftVocab(opts.draftVocab) : undefined;
		const { embed, unembedQ4 } = ctx.bindings;
		if (!unembedQ4) throw new Error("DFlash 2 needs the target's Q4 unembed (a Q4 dense pack)");
		const loadOpts: NonNullable<Parameters<typeof InklingDFlash2Drafter.fromUrl>[3]> = {
			weightsId: opts.weightsId ?? DFLASH2_WEIGHTS_ID,
			maxGlobalPositions: opts.maxGlobalPositions ?? ctx.target.maxGlobalPositions,
			...(draftVocab ? { draftVocab } : {}),
			...(opts.fetchFn ? { fetchFn: opts.fetchFn } : {}),
			...(opts.timing ? { timing: true } : {}),
			...(signal ? { signal } : {}),
		};
		// Snapshot the selected weights, limits and vocabulary before the pack read yields.
		let embedNorm: Float32Array;
		try {
			embedNorm = await readPackEmbedNorm(pack, signal);
			if (usePackedDraftVocab) {
				const readObject: OpenPack["readObject"] = async (which) => {
					if (!pack.readObject) throw new Error("This pack cannot read its draftVocab");
					return pack.readObject(which);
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
				return await InklingDFlash2Drafter.fromUrl(ctx.device, urls[i]!, { embed, embedNorm, unembedQ4 }, loadOpts);
			} catch (error) {
				if (signal?.aborted || i === urls.length - 1) throw error;
				opts.onSourceError?.(urls[i]!, error);
				// The failed attempt may still have quantization work queued on buffers it just released.
				await ctx.device.queue.onSubmittedWorkDone();
			}
		}
	};
}
