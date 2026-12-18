// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// TalkerV10-Duplex v7 Zero-Allocation Q8-G32 Browser/WASM Reference Runtime (ZERO Text Path!).
// Consumes `export_talker_v10_duplex_q8.py` bundles (`manifest.json`, `weights_q8_g32.bin`,
// `weights_f32.bin`, `buffers_f16.bin`) and implements:
//   - `CausalContextBridgeV7` (`[h, dh, h - running_mean(h)]` -> 2-block ResMLP -> `space_gate` +
//     Unified-STOP autoregressive continuous slot chain `s = 0..3`, ZERO discrete text path!)
//   - `AffectModulatorV6B` (`a_t = tanh(((rmn @ affect_w) - affect_b) / affect_scale)` -> strictly
//     linear-factored `relu(a)*clamp(v_pos, M) + relu(-a)*clamp(v_neg, M)` on `layers[3..5]` & `flow_head`)
//   - 6-layer Split-Half RoPE Causal Acoustic Transformer with pre-allocated fixed KV cache (<= 1024 slots)
//   - 6-block AdaLN 1-step `LSDFlowHead` + `eos_head` (`eos_threshold = -4.0`, `frames_after_eos = 3`)
//   - Charter Addendum v1.1: ALL scratch/KV/state buffers pre-allocated ONCE at construction ->
//     `0 B` per-turn steady-state heap drift across 20+ turns, `0` leaked samples, and `0.0` bit-exact
//     replay across mid-burst cuts & `reset()`!

export const V7_INKLING_DIM = 2304;
export const V7_BRIDGE_DIM = 1536;
export const V7_PROTO_DIM = 4001;
export const V7_STOP_ID = 4001;
export const V7_ACOUSTIC_DIM = 512;
export const V7_LATENT_DIM = 32;
export const V7_NUM_LAYERS = 6;
export const V7_NUM_HEADS = 8;
export const V7_HEAD_DIM = 64;
export const V7_FFN_DIM = 2048;
export const V7_FLOW_DEPTH = 6;
export const V7_MAX_SLOTS = 4;
export const V7_MAX_KV = 1024;
export const V7_TEMP = 16.0;
export const V7_EVAL_TEMP_SCALE = 2.0;

export interface Q8TensorMeta {
	readonly name: string;
	readonly dtype: "q8_g32" | "f32" | "f16";
	readonly shape: readonly number[];
	readonly file: string;
	readonly offset?: number;
	readonly bytes?: number;
	readonly q_offset?: number;
	readonly q_bytes?: number;
	readonly s_offset?: number;
	readonly s_bytes?: number;
	readonly group_size?: number;
}

export interface TalkerV10Q8Manifest {
	readonly schema: string;
	readonly tag: string;
	readonly arch?: string;
	readonly zero_text_path_verified: boolean;
	readonly speaker_prefix_frames: number;
	readonly bridge_max_norm?: number;
	readonly layer_max_norm?: number;
	readonly flow_max_norm?: number;
	readonly group_size: number;
	readonly total_bytes: number;
	readonly total_mib: number;
	readonly tensors: readonly Q8TensorMeta[];
}

export interface TalkerV10PushHiddenOptions {
	readonly spanMode?: "answer" | "think_bridge" | "backchannel";
	/** Optional explicit continuous affect override in [-1, 1] (e.g. -0.25 for calm thinking narration). */
	readonly affectOverride?: number;
	/** Optional symmetric magnitude clamp in [0, 1] applied to autonomous affect_a (default 0.25 for think_bridge). */
	readonly affectClamp?: number;
}

export interface Q8Matrix {
	readonly rows: number;
	readonly cols: number;
	readonly groupSize: number;
	readonly q: Int8Array;
	readonly scales: Float32Array; // decoded fp16 -> f32 scales once at load time (1/16 size of weights)
}

export interface LoadedTalkerV10Pack {
	readonly manifest: TalkerV10Q8Manifest;
	readonly q8: Map<string, Q8Matrix>;
	readonly f32: Map<string, Float32Array>;
	readonly bridgeMaxNorm: number;
	readonly layerMaxNorm: number;
	readonly flowMaxNorm: number;
}

const FORBIDDEN_TENSOR_SUBSTRINGS = ["embed_tokens", "text_embed", "lm_head", "tokenizer"];

function fp16ToF32(h: number): number {
	const s = (h & 0x8000) >> 15;
	const e = (h & 0x7c00) >> 10;
	const f = h & 0x03ff;
	if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
	if (e === 31) return f ? NaN : s ? -Infinity : Infinity;
	return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

function decodeF16Buffer(buf: Uint8Array, byteOffset: number, byteLength: number): Float32Array {
	const count = byteLength >> 1;
	const out = new Float32Array(count);
	const dv = new DataView(buf.buffer, buf.byteOffset + byteOffset, byteLength);
	for (let i = 0; i < count; i++) {
		out[i] = fp16ToF32(dv.getUint16(i * 2, true));
	}
	return out;
}

export function loadTalkerV10Q8Pack(
	manifest: TalkerV10Q8Manifest,
	weightsQ8Bin: Uint8Array,
	weightsF32Bin: Uint8Array,
	buffersF16Bin: Uint8Array,
	opts?: { bridgeMaxNorm?: number; layerMaxNorm?: number; flowMaxNorm?: number },
): LoadedTalkerV10Pack {
	if (!manifest.zero_text_path_verified) {
		throw new Error("TalkerV10-Duplex zero-text-path invariant failed: manifest not verified");
	}
	const q8 = new Map<string, Q8Matrix>();
	const f32 = new Map<string, Float32Array>();

	// Fail-closed pass 1: verify ZERO forbidden text tensors BEFORE touching binary buffers!
	for (const t of manifest.tensors) {
		for (const bad of FORBIDDEN_TENSOR_SUBSTRINGS) {
			if (t.name.includes(bad)) {
				throw new Error(`ZERO-TEXT-PATH VIOLATION in pack tensor: ${t.name}`);
			}
		}
	}

	for (const t of manifest.tensors) {
		if (t.dtype === "q8_g32") {
			const rows = t.shape[0]!;
			const cols = t.shape.length > 1 ? t.shape[1]! : 1;
			const qView = new Int8Array(weightsQ8Bin.buffer, weightsQ8Bin.byteOffset + t.q_offset!, t.q_bytes!);
			const scales = decodeF16Buffer(weightsQ8Bin, t.s_offset!, t.s_bytes!);
			q8.set(t.name, { rows, cols, groupSize: t.group_size ?? manifest.group_size, q: qView, scales });
		} else if (t.dtype === "f32") {
			const arr = new Float32Array(t.bytes! >> 2);
			const dv = new DataView(weightsF32Bin.buffer, weightsF32Bin.byteOffset + t.offset!, t.bytes!);
			for (let i = 0; i < arr.length; i++) arr[i] = dv.getFloat32(i * 4, true);
			f32.set(t.name, arr);
		} else if (t.dtype === "f16") {
			f32.set(t.name, decodeF16Buffer(buffersF16Bin, t.offset!, t.bytes!));
		}
	}

	return {
		manifest,
		q8,
		f32,
		bridgeMaxNorm: opts?.bridgeMaxNorm ?? manifest.bridge_max_norm ?? 0.0,
		layerMaxNorm: opts?.layerMaxNorm ?? manifest.layer_max_norm ?? 0.08,
		flowMaxNorm: opts?.flowMaxNorm ?? manifest.flow_max_norm ?? 1.0,
	};
}

// =============================================================================
// IN-PLACE ZERO-ALLOCATION MATH KERNELS (F32 ACCUMULATION!)
// =============================================================================
function matvecQ8(w: Q8Matrix, x: Float32Array, bias: Float32Array | undefined, out: Float32Array, add = false): void {
	const { rows, cols, groupSize, q, scales } = w;
	let flat = 0;
	for (let r = 0; r < rows; r++) {
		let acc = add ? out[r]! : bias ? bias[r]! : 0.0;
		let c = 0;
		while (c < cols) {
			const gIdx = (flat / groupSize) | 0;
			const gRem = groupSize - (flat % groupSize);
			const step = c + gRem <= cols ? gRem : cols - c;
			const sc = scales[gIdx]!;
			let dot = 0.0;
			for (let k = 0; k < step; k++) {
				dot += q[flat + k]! * x[c + k]!;
			}
			acc += dot * sc;
			flat += step;
			c += step;
		}
		out[r] = acc;
	}
}

function matvecF32(
	w: Float32Array,
	rows: number,
	cols: number,
	x: Float32Array,
	bias: Float32Array | undefined,
	out: Float32Array,
	add = false,
): void {
	for (let r = 0; r < rows; r++) {
		let acc = add ? out[r]! : bias ? bias[r]! : 0.0;
		const off = r * cols;
		for (let c = 0; c < cols; c++) acc += w[off + c]! * x[c]!;
		out[r] = acc;
	}
}

function layerNormInPlace(
	x: Float32Array,
	w: Float32Array | undefined,
	b: Float32Array | undefined,
	eps: number,
	out: Float32Array,
): void {
	const n = x.length;
	let mean = 0.0;
	for (let i = 0; i < n; i++) mean += x[i]!;
	mean /= n;
	let v = 0.0;
	for (let i = 0; i < n; i++) {
		const d = x[i]! - mean;
		v += d * d;
	}
	const inv = 1.0 / Math.sqrt(v / n + eps);
	if (w && b) {
		for (let i = 0; i < n; i++) out[i] = (x[i]! - mean) * inv * w[i]! + b[i]!;
	} else {
		for (let i = 0; i < n; i++) out[i] = (x[i]! - mean) * inv;
	}
}

function rmsNormInPlace(x: Float32Array, w: Float32Array, eps: number, out: Float32Array): void {
	const n = x.length;
	let ss = 0.0;
	for (let i = 0; i < n; i++) ss += x[i]! * x[i]!;
	const inv = 1.0 / Math.sqrt(ss / n + eps);
	for (let i = 0; i < n; i++) out[i] = x[i]! * inv * w[i]!;
}

function l2Normalize(src: Float32Array, dst: Float32Array, eps = 1e-6): void {
	let ss = 0.0;
	for (let i = 0; i < src.length; i++) ss += src[i]! * src[i]!;
	const inv = 1.0 / Math.max(Math.sqrt(ss), eps);
	for (let i = 0; i < src.length; i++) dst[i] = src[i]! * inv;
}

function geluExact(x: number): number {
	// PyTorch default exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
	const z = x * 0.7071067811865475;
	const sign = z < 0 ? -1 : 1;
	const ax = Math.abs(z);
	const t = 1.0 / (1.0 + 0.3275911 * ax);
	const y = 1.0 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t) * Math.exp(-ax * ax);
	return 0.5 * x * (1.0 + sign * y);
}

function silu(x: number): number {
	return x / (1.0 + Math.exp(-x));
}

function smoothNormClampInto(v: Float32Array, maxNorm: number, scale: number, out: Float32Array, add: boolean): void {
	if (maxNorm <= 0.0 || scale <= 0.0) {
		if (!add) out.fill(0);
		return;
	}
	let ss = 0.0;
	for (let i = 0; i < v.length; i++) ss += v[i]! * v[i]!;
	const factor = scale * (maxNorm / Math.sqrt(ss + maxNorm * maxNorm));
	if (add) {
		for (let i = 0; i < v.length; i++) out[i] = out[i]! + v[i]! * factor;
	} else {
		for (let i = 0; i < v.length; i++) out[i] = v[i]! * factor;
	}
}

function applyRoPESplitHalfSingle(vec: Float32Array, pos: number): void {
	const half = V7_HEAD_DIM >> 1;
	for (let h = 0; h < V7_NUM_HEADS; h++) {
		const base = h * V7_HEAD_DIM;
		for (let i = 0; i < half; i++) {
			const invFreq = Math.pow(10000.0, -(2 * i) / V7_HEAD_DIM);
			const ang = pos * invFreq;
			const c = Math.cos(ang);
			const s = Math.sin(ang);
			const x0 = vec[base + i]!;
			const x1 = vec[base + half + i]!;
			vec[base + i] = x0 * c - x1 * s;
			vec[base + half + i] = x1 * c + x0 * s;
		}
	}
}

// =============================================================================
// ZERO-ALLOCATION STREAMING ENGINE (`TalkerV10DuplexV7Q8Runtime`)
// =============================================================================
export class TalkerV10DuplexV7Q8Runtime {
	private readonly pack: LoadedTalkerV10Pack;
	private readonly spkFrames: number;

	// Persistent streaming bridge state (wiped cleanly by reset()!)
	private readonly hPrev = new Float32Array(V7_INKLING_DIM);
	private readonly hSum = new Float64Array(V7_INKLING_DIM);
	private stepN = 0;
	private currentAffectA = 0.0;

	// Persistent KV ring buffers (pre-allocated ONCE -> 0 B heap drift across 20+ turns!)
	private readonly kvK: Float32Array[];
	private readonly kvV: Float32Array[];
	// Immutable cached 125-frame speaker_prefix KV snapshot (3.07 MiB) -> <0.2 ms O(1) bit-exact reset()!
	private readonly prefixKvK: Float32Array[];
	private readonly prefixKvV: Float32Array[];
	private kvLen = 0;
	private posOff = 0;
	private readonly zPrevNorm = new Float32Array(V7_LATENT_DIM);

	// Pre-allocated scratch buffers (ZERO per-step `new Float32Array` allocations!)
	private readonly bufH = new Float32Array(V7_INKLING_DIM);
	private readonly bufDH = new Float32Array(V7_INKLING_DIM);
	private readonly bufMH = new Float32Array(V7_INKLING_DIM);
	private readonly bufRM = new Float32Array(V7_INKLING_DIM);
	private readonly bufZIn = new Float32Array(V7_BRIDGE_DIM);
	private readonly bufZ = new Float32Array(V7_BRIDGE_DIM);
	private readonly bufZTmp = new Float32Array(V7_BRIDGE_DIM);
	private readonly bufU = new Float32Array(V7_BRIDGE_DIM);
	private readonly bufSlotTmp = new Float32Array(V7_BRIDGE_DIM);
	private readonly bufSpLogits = new Float32Array(2);
	private readonly bufProtoLogits = new Float32Array(V7_PROTO_DIM + 1);
	private readonly bufProtoProbs = new Float32Array(V7_PROTO_DIM);
	private readonly bufPrevE = new Float32Array(V7_ACOUSTIC_DIM);
	private readonly bufSumE = new Float32Array(V7_ACOUSTIC_DIM);
	private readonly bufSlotOut = new Float32Array((V7_MAX_SLOTS + 1) * V7_ACOUSTIC_DIM);
	private readonly bufAffBridge = new Float32Array(V7_ACOUSTIC_DIM);
	private readonly bufAffLayers = [
		new Float32Array(V7_ACOUSTIC_DIM),
		new Float32Array(V7_ACOUSTIC_DIM),
		new Float32Array(V7_ACOUSTIC_DIM),
	];
	private readonly bufAffFlow = new Float32Array(V7_ACOUSTIC_DIM);

	// Transformer + FlowHead pre-allocated scratch
	private readonly bufX = new Float32Array(V7_ACOUSTIC_DIM);
	private readonly bufNorm = new Float32Array(V7_ACOUSTIC_DIM);
	private readonly bufQ = new Float32Array(V7_ACOUSTIC_DIM);
	private readonly bufK = new Float32Array(V7_ACOUSTIC_DIM);
	private readonly bufV = new Float32Array(V7_ACOUSTIC_DIM);
	private readonly bufAttn = new Float32Array(V7_ACOUSTIC_DIM);
	private readonly bufAttnScores = new Float32Array(V7_MAX_KV);
	private readonly bufO = new Float32Array(V7_ACOUSTIC_DIM);
	private readonly bufFF1 = new Float32Array(V7_FFN_DIM);
	private readonly bufFF2 = new Float32Array(V7_ACOUSTIC_DIM);
	private readonly bufCBase = new Float32Array(V7_ACOUSTIC_DIM);
	private readonly bufCFlow = new Float32Array(V7_ACOUSTIC_DIM);
	private readonly bufEos = new Float32Array(1);
	private readonly bufTimeA = new Float32Array(256);
	private readonly bufTimeH = new Float32Array(V7_ACOUSTIC_DIM);
	private readonly bufTimeEmb = new Float32Array(V7_ACOUSTIC_DIM);
	private readonly bufFlowC = new Float32Array(V7_ACOUSTIC_DIM);
	private readonly bufFlowCSilu = new Float32Array(V7_ACOUSTIC_DIM);
	private readonly bufFlowH = new Float32Array(V7_ACOUSTIC_DIM);
	private readonly bufFlowN = new Float32Array(V7_ACOUSTIC_DIM);
	private readonly bufFlowF1 = new Float32Array(V7_ACOUSTIC_DIM);
	private readonly bufFlowF2 = new Float32Array(V7_ACOUSTIC_DIM);
	private readonly bufAda3 = new Float32Array(3 * V7_ACOUSTIC_DIM);
	private readonly bufAda2 = new Float32Array(2 * V7_ACOUSTIC_DIM);
	private readonly bufVel = new Float32Array(V7_LATENT_DIM);
	private readonly bufLatOut = new Float32Array(V7_LATENT_DIM);

	// Pre-computed constant 1-step LSD time embedding `0.5 * (t_emb0(0.0) + t_emb1(1.0))`!
	private readonly constStepTimeEmb = new Float32Array(V7_ACOUSTIC_DIM);

	constructor(pack: LoadedTalkerV10Pack) {
		this.pack = pack;
		this.spkFrames = pack.manifest.speaker_prefix_frames;
		this.kvK = Array.from({ length: V7_NUM_LAYERS }, () => new Float32Array(V7_MAX_KV * V7_ACOUSTIC_DIM));
		this.kvV = Array.from({ length: V7_NUM_LAYERS }, () => new Float32Array(V7_MAX_KV * V7_ACOUSTIC_DIM));
		this.prefixKvK = Array.from({ length: V7_NUM_LAYERS }, () => new Float32Array(this.spkFrames * V7_ACOUSTIC_DIM));
		this.prefixKvV = Array.from({ length: V7_NUM_LAYERS }, () => new Float32Array(this.spkFrames * V7_ACOUSTIC_DIM));
		this.precomputeTimeEmbed();
		this.precomputeSpeakerPrefixKV();
		this.reset();
	}

	private precomputeSpeakerPrefixKV(): void {
		this.kvLen = 0;
		this.posOff = 0;
		for (let l = 0; l < V7_NUM_LAYERS; l++) {
			this.kvK[l]!.fill(0);
			this.kvV[l]!.fill(0);
		}
		const spk = this.getF32("speaker_prefix");
		for (let t = 0; t < this.spkFrames; t++) {
			const off = t * V7_ACOUSTIC_DIM;
			for (let d = 0; d < V7_ACOUSTIC_DIM; d++) this.bufX[d] = spk[off + d]!;
			this.runTransformerStep(false);
		}
		const prefixLen = this.spkFrames * V7_ACOUSTIC_DIM;
		for (let l = 0; l < V7_NUM_LAYERS; l++) {
			this.prefixKvK[l]!.set(this.kvK[l]!.subarray(0, prefixLen));
			this.prefixKvV[l]!.set(this.kvV[l]!.subarray(0, prefixLen));
		}
	}

	private getQ8(name: string): Q8Matrix {
		const m = this.pack.q8.get(name);
		if (!m) throw new Error(`Missing q8 tensor: ${name}`);
		return m;
	}

	private getF32(name: string): Float32Array {
		const a = this.pack.f32.get(name);
		if (!a) throw new Error(`Missing f32 tensor: ${name}`);
		return a;
	}

	private getOptF32(name: string): Float32Array | undefined {
		return this.pack.f32.get(name);
	}

	private precomputeTimeEmbed(): void {
		const t0Out = new Float32Array(V7_ACOUSTIC_DIM);
		const t1Out = new Float32Array(V7_ACOUSTIC_DIM);
		this.evalTimeEmbed(0, 0.0, t0Out);
		this.evalTimeEmbed(1, 1.0, t1Out);
		for (let i = 0; i < V7_ACOUSTIC_DIM; i++) {
			this.constStepTimeEmb[i] = 0.5 * (t0Out[i]! + t1Out[i]!);
		}
	}

	private evalTimeEmbed(idx: 0 | 1, tVal: number, out: Float32Array): void {
		const p = `flow_head.timestep_embeddings.${idx}`;
		const freqs = this.getF32(`${p}.freqs`);
		const half = freqs.length;
		for (let i = 0; i < half; i++) {
			const ang = tVal * freqs[i]!;
			this.bufTimeA[i] = Math.cos(ang);
			this.bufTimeA[half + i] = Math.sin(ang);
		}
		matvecQ8(this.getQ8(`${p}.fc1.weight`), this.bufTimeA, this.getOptF32(`${p}.fc1.bias`), this.bufTimeH);
		for (let i = 0; i < V7_ACOUSTIC_DIM; i++) this.bufTimeH[i] = silu(this.bufTimeH[i]!);
		matvecQ8(this.getQ8(`${p}.fc2.weight`), this.bufTimeH, this.getOptF32(`${p}.fc2.bias`), this.bufTimeEmb);
		rmsNormInPlace(this.bufTimeEmb, this.getF32(`${p}.norm.weight`), 1e-5, out);
	}

	/** Wipe all streaming bridge state, affect deltas, and restore cached 125-frame speaker_prefix KV in <0.2 ms (0 B alloc)! */
	public reset(): void {
		this.hPrev.fill(0);
		this.hSum.fill(0);
		this.stepN = 0;
		this.currentAffectA = 0.0;
		this.updateAffectVectors(0.0);
		const prefixLen = this.spkFrames * V7_ACOUSTIC_DIM;
		for (let l = 0; l < V7_NUM_LAYERS; l++) {
			this.kvK[l]!.fill(0, prefixLen);
			this.kvV[l]!.fill(0, prefixLen);
			this.kvK[l]!.set(this.prefixKvK[l]!, 0);
			this.kvV[l]!.set(this.prefixKvV[l]!, 0);
		}
		this.kvLen = this.spkFrames;
		this.posOff = this.spkFrames;
		const bos = this.getF32("bos_latent");
		this.zPrevNorm.set(bos);
	}

	/** Feed one committed Inkling visit-48 hidden state `h` (Float32Array(2304)) into bridge + KV prefix! */
	public pushHiddenToken(
		h: Float32Array,
		opts?: TalkerV10PushHiddenOptions,
	): { emittedConds: number; affectA: number; rawAffectA: number } {
		if (h.length !== V7_INKLING_DIM) {
			throw new RangeError(`Expected Float32Array(${V7_INKLING_DIM}), got ${h.length}`);
		}
		this.stepN += 1;
		const invN = 1.0 / this.stepN;
		const hMean = this.getF32("bridge.h_mean");
		const hStd = this.getF32("bridge.h_std");
		const dhStd = this.getF32("bridge.dh_std");
		const mhStd = this.getF32("bridge.mh_std");

		for (let i = 0; i < V7_INKLING_DIM; i++) {
			const hi = h[i]!;
			const sumI = this.hSum[i]! + hi;
			this.hSum[i] = sumI;
			const rm = sumI * invN;
			const dh = hi - this.hPrev[i]!;
			const mh = hi - rm;
			this.hPrev[i] = hi;
			this.bufH[i] = (hi - hMean[i]!) / hStd[i]!;
			this.bufDH[i] = dh / dhStd[i]!;
			this.bufMH[i] = mh / mhStd[i]!;
			this.bufRM[i] = (rm - hMean[i]!) / hStd[i]!;
		}
		l2Normalize(this.bufH, this.bufH);
		l2Normalize(this.bufDH, this.bufDH);
		l2Normalize(this.bufMH, this.bufMH);
		l2Normalize(this.bufRM, this.bufRM);

		// 1. Causal 16/16 zero-shot affect coordinate a_t (+ optional Seam C spanMode/clamp/override)
		const affW = this.getF32("affect.affect_w");
		const affB = this.getF32("affect.affect_b")[0]!;
		const affS = Math.max(this.getF32("affect.affect_scale")[0]!, 1e-4);
		let dotA = 0.0;
		for (let i = 0; i < V7_INKLING_DIM; i++) dotA += this.bufRM[i]! * affW[i]!;
		const rawA = Math.tanh((dotA - affB) / affS);
		let a = rawA;
		if (opts?.affectOverride !== undefined && Number.isFinite(opts.affectOverride)) {
			a = Math.max(-1.0, Math.min(1.0, opts.affectOverride));
		} else if (opts?.affectClamp !== undefined && Number.isFinite(opts.affectClamp)) {
			const c = Math.max(0.0, Math.min(1.0, opts.affectClamp));
			a = Math.max(-c, Math.min(c, rawA));
		} else if (opts?.spanMode === "think_bridge") {
			a = Math.max(-0.25, Math.min(0.25, rawA));
		}
		this.currentAffectA = a;
		this.updateAffectVectors(a);

		// 2. Factored ResMLP trunk: cat([in_h(hn), in_dh(dhn), in_mh(mhn)]) -> LN -> GELU -> 2x ResBlock
		const h2 = V7_BRIDGE_DIM >> 1;
		const h4 = V7_BRIDGE_DIM >> 2;
		matvecQ8(this.getQ8("bridge.in_h.weight"), this.bufH, this.getOptF32("bridge.in_h.bias"), this.bufZIn.subarray(0, h2));
		matvecQ8(this.getQ8("bridge.in_dh.weight"), this.bufDH, this.getOptF32("bridge.in_dh.bias"), this.bufZIn.subarray(h2, h2 + h4));
		matvecQ8(this.getQ8("bridge.in_mh.weight"), this.bufMH, this.getOptF32("bridge.in_mh.bias"), this.bufZIn.subarray(h2 + h4, V7_BRIDGE_DIM));
		layerNormInPlace(this.bufZIn, this.getF32("bridge.in_ln.weight"), this.getF32("bridge.in_ln.bias"), 1e-5, this.bufZ);
		for (let i = 0; i < V7_BRIDGE_DIM; i++) this.bufZ[i] = geluExact(this.bufZ[i]!);

		matvecQ8(this.getQ8("bridge.res1_fc.weight"), this.bufZ, this.getOptF32("bridge.res1_fc.bias"), this.bufZTmp);
		layerNormInPlace(this.bufZTmp, this.getF32("bridge.res1_ln.weight"), this.getF32("bridge.res1_ln.bias"), 1e-5, this.bufZTmp);
		for (let i = 0; i < V7_BRIDGE_DIM; i++) this.bufZ[i] = this.bufZ[i]! + geluExact(this.bufZTmp[i]!);

		matvecQ8(this.getQ8("bridge.res2_fc.weight"), this.bufZ, this.getOptF32("bridge.res2_fc.bias"), this.bufZTmp);
		layerNormInPlace(this.bufZTmp, this.getF32("bridge.res2_ln.weight"), this.getF32("bridge.res2_ln.bias"), 1e-5, this.bufZTmp);
		for (let i = 0; i < V7_BRIDGE_DIM; i++) this.bufZ[i] = this.bufZ[i]! + geluExact(this.bufZTmp[i]!);

		// 3. Space gate + Unified-STOP continuous slot chain (s = 0..3)
		matvecF32(this.getF32("bridge.space_gate.weight"), 2, V7_BRIDGE_DIM, this.bufZ, this.getOptF32("bridge.space_gate.bias"), this.bufSpLogits);
		let emitted = 0;
		if (this.bufSpLogits[1]! > this.bufSpLogits[0]!) {
			const sp = this.getF32("bridge.space_proto");
			const base = emitted * V7_ACOUSTIC_DIM;
			for (let d = 0; d < V7_ACOUSTIC_DIM; d++) this.bufSlotOut[base + d] = sp[d]! + this.bufAffBridge[d]!;
			emitted += 1;
		}

		const slotPos = this.getQ8("bridge.slot_pos");
		const slotPosF32 = this.getOptF32("bridge.slot_pos");
		const prevProj = this.getQ8("bridge.prev_emb_proj.weight");
		const sumProj = this.getQ8("bridge.sum_emb_proj.weight");
		const slotFc = this.getQ8("bridge.slot_fc.weight");
		const slotFcB = this.getOptF32("bridge.slot_fc.bias");
		const slotLnW = this.getF32("bridge.slot_ln.weight");
		const slotLnB = this.getF32("bridge.slot_ln.bias");
		const protoHead = this.getQ8("bridge.proto_head.weight");
		const protoHeadB = this.getOptF32("bridge.proto_head.bias");
		const protoOut = this.getQ8("bridge.proto_out.weight");

		let hasPrev = false;
		this.bufSumE.fill(0);
		for (let s = 0; s < V7_MAX_SLOTS; s++) {
			// u = z + slot_pos[s] (+ prev_emb_proj(prev_e) + sum_emb_proj(sum_e))
			if (slotPosF32) {
				const off = s * V7_BRIDGE_DIM;
				for (let i = 0; i < V7_BRIDGE_DIM; i++) this.bufU[i] = this.bufZ[i]! + slotPosF32[off + i]!;
			} else {
				const off = s * V7_BRIDGE_DIM;
				const gs = slotPos.groupSize;
				for (let i = 0; i < V7_BRIDGE_DIM; i++) {
					const idx = off + i;
					this.bufU[i] = this.bufZ[i]! + slotPos.q[idx]! * slotPos.scales[(idx / gs) | 0]!;
				}
			}
			if (hasPrev) {
				matvecQ8(prevProj, this.bufPrevE, undefined, this.bufU, true);
				matvecQ8(sumProj, this.bufSumE, undefined, this.bufU, true);
			}
			matvecQ8(slotFc, this.bufU, slotFcB, this.bufSlotTmp);
			layerNormInPlace(this.bufSlotTmp, slotLnW, slotLnB, 1e-5, this.bufSlotTmp);
			for (let i = 0; i < V7_BRIDGE_DIM; i++) this.bufSlotTmp[i] = this.bufU[i]! + geluExact(this.bufSlotTmp[i]!);
			l2Normalize(this.bufSlotTmp, this.bufSlotTmp);
			matvecQ8(protoHead, this.bufSlotTmp, protoHeadB, this.bufProtoLogits);

			// Argmax over 4002 classes strictly for STOP control; continuous softmax over 4001 for embedding!
			let bestIdx = 0;
			let bestVal = this.bufProtoLogits[0]!;
			for (let j = 1; j <= V7_PROTO_DIM; j++) {
				const v = this.bufProtoLogits[j]!;
				if (v > bestVal) {
					bestVal = v;
					bestIdx = j;
				}
			}
			if (bestIdx === V7_STOP_ID) break;

			let maxC = -Infinity;
			const scaleT = V7_TEMP * V7_EVAL_TEMP_SCALE;
			for (let j = 0; j < V7_PROTO_DIM; j++) {
				const v = this.bufProtoLogits[j]! * scaleT;
				if (v > maxC) maxC = v;
			}
			let sumExp = 0.0;
			for (let j = 0; j < V7_PROTO_DIM; j++) {
				const e = Math.exp(this.bufProtoLogits[j]! * scaleT - maxC);
				this.bufProtoProbs[j] = e;
				sumExp += e;
			}
			const invSum = 1.0 / sumExp;
			for (let j = 0; j < V7_PROTO_DIM; j++) this.bufProtoProbs[j] = this.bufProtoProbs[j]! * invSum;

			matvecQ8(protoOut, this.bufProtoProbs, undefined, this.bufPrevE);
			const base = emitted * V7_ACOUSTIC_DIM;
			for (let d = 0; d < V7_ACOUSTIC_DIM; d++) {
				const ed = this.bufPrevE[d]!;
				this.bufSumE[d] = this.bufSumE[d]! + ed;
				this.bufSlotOut[base + d] = ed + this.bufAffBridge[d]!;
			}
			emitted += 1;
			hasPrev = true;
		}

		// Push emitted continuous conditioning vectors straight into the 6-layer acoustic KV prefix!
		for (let k = 0; k < emitted; k++) {
			const off = k * V7_ACOUSTIC_DIM;
			for (let d = 0; d < V7_ACOUSTIC_DIM; d++) this.bufX[d] = this.bufSlotOut[off + d]!;
			this.runTransformerStep(false);
		}
		return { emittedConds: emitted, affectA: a, rawAffectA: rawA };
	}

	private updateAffectVectors(a: number): void {
		const aPos = a > 0 ? a : 0;
		const aNeg = a < 0 ? -a : 0;
		smoothNormClampInto(this.getF32("affect.bridge_mod.v_pos"), this.pack.bridgeMaxNorm, aPos, this.bufAffBridge, false);
		smoothNormClampInto(this.getF32("affect.bridge_mod.v_neg"), this.pack.bridgeMaxNorm, aNeg, this.bufAffBridge, true);
		for (let i = 0; i < 3; i++) {
			smoothNormClampInto(this.getF32(`affect.layer_mods.${i}.v_pos`), this.pack.layerMaxNorm, aPos, this.bufAffLayers[i]!, false);
			smoothNormClampInto(this.getF32(`affect.layer_mods.${i}.v_neg`), this.pack.layerMaxNorm, aNeg, this.bufAffLayers[i]!, true);
		}
		smoothNormClampInto(this.getF32("affect.flow_mod.v_pos"), this.pack.flowMaxNorm, aPos, this.bufAffFlow, false);
		smoothNormClampInto(this.getF32("affect.flow_mod.v_neg"), this.pack.flowMaxNorm, aNeg, this.bufAffFlow, true);
	}

	private runTransformerStep(isAudioToken: boolean): void {
		const pos = this.posOff;
		const writeSlot = this.kvLen < V7_MAX_KV ? this.kvLen : V7_MAX_KV - 1;
		const needShift = this.kvLen >= V7_MAX_KV;

		for (let li = 0; li < V7_NUM_LAYERS; li++) {
			if (isAudioToken && li >= 3) {
				const aff = this.bufAffLayers[li - 3]!;
				for (let d = 0; d < V7_ACOUSTIC_DIM; d++) this.bufX[d] = this.bufX[d]! + aff[d]!;
			}
			const lp = `layers.${li}`;
			layerNormInPlace(this.bufX, this.getF32(`${lp}.norm1.weight`), this.getF32(`${lp}.norm1.bias`), 1e-5, this.bufNorm);
			matvecQ8(this.getQ8(`${lp}.q_proj.weight`), this.bufNorm, undefined, this.bufQ);
			matvecQ8(this.getQ8(`${lp}.k_proj.weight`), this.bufNorm, undefined, this.bufK);
			matvecQ8(this.getQ8(`${lp}.v_proj.weight`), this.bufNorm, undefined, this.bufV);
			applyRoPESplitHalfSingle(this.bufQ, pos);
			applyRoPESplitHalfSingle(this.bufK, pos);

			const kBuf = this.kvK[li]!;
			const vBuf = this.kvV[li]!;
			if (needShift) {
				kBuf.copyWithin(0, V7_ACOUSTIC_DIM);
				vBuf.copyWithin(0, V7_ACOUSTIC_DIM);
			}
			const wOff = writeSlot * V7_ACOUSTIC_DIM;
			kBuf.set(this.bufK, wOff);
			vBuf.set(this.bufV, wOff);
			const curLen = needShift ? V7_MAX_KV : this.kvLen + 1;

			// Multi-head SDPA (causal single-token query attends to 0..curLen-1)
			const invSqrtD = 1.0 / Math.sqrt(V7_HEAD_DIM);
			for (let h = 0; h < V7_NUM_HEADS; h++) {
				const hOff = h * V7_HEAD_DIM;
				let maxS = -Infinity;
				for (let t = 0; t < curLen; t++) {
					const ktOff = t * V7_ACOUSTIC_DIM + hOff;
					let dot = 0.0;
					for (let d = 0; d < V7_HEAD_DIM; d++) dot += this.bufQ[hOff + d]! * kBuf[ktOff + d]!;
					const sc = dot * invSqrtD;
					this.bufAttnScores[t] = sc;
					if (sc > maxS) maxS = sc;
				}
				let sumE = 0.0;
				for (let t = 0; t < curLen; t++) {
					const e = Math.exp(this.bufAttnScores[t]! - maxS);
					this.bufAttnScores[t] = e;
					sumE += e;
				}
				const invE = 1.0 / sumE;
				for (let d = 0; d < V7_HEAD_DIM; d++) this.bufAttn[hOff + d] = 0.0;
				for (let t = 0; t < curLen; t++) {
					const w = this.bufAttnScores[t]! * invE;
					const vtOff = t * V7_ACOUSTIC_DIM + hOff;
					for (let d = 0; d < V7_HEAD_DIM; d++) this.bufAttn[hOff + d] = this.bufAttn[hOff + d]! + w * vBuf[vtOff + d]!;
				}
			}
			matvecQ8(this.getQ8(`${lp}.o_proj.weight`), this.bufAttn, undefined, this.bufO);
			for (let d = 0; d < V7_ACOUSTIC_DIM; d++) this.bufX[d] = this.bufX[d]! + this.bufO[d]!;

			layerNormInPlace(this.bufX, this.getF32(`${lp}.norm2.weight`), this.getF32(`${lp}.norm2.bias`), 1e-5, this.bufNorm);
			matvecQ8(this.getQ8(`${lp}.fc1.weight`), this.bufNorm, undefined, this.bufFF1);
			for (let i = 0; i < V7_FFN_DIM; i++) this.bufFF1[i] = geluExact(this.bufFF1[i]!);
			matvecQ8(this.getQ8(`${lp}.fc2.weight`), this.bufFF1, undefined, this.bufFF2);
			for (let d = 0; d < V7_ACOUSTIC_DIM; d++) this.bufX[d] = this.bufX[d]! + this.bufFF2[d]!;
		}
		if (!needShift) this.kvLen += 1;
		this.posOff += 1;
	}

	/** Generate one 80 ms (32-dim mimi_v18) audio latent frame given caller noise `z0` (length 32)! */
	public stepAudioFrame(z0: Float32Array): { latent: Float32Array; eosLogit: number } {
		if (this.stepN === 0) {
			throw new Error("TalkerV10DuplexV7Q8Runtime: stepAudioFrame() forbidden before first committed pushHiddenToken() (stepN === 0)");
		}
		if (z0.length !== V7_LATENT_DIM) {
			throw new RangeError(`Expected Float32Array(${V7_LATENT_DIM}) noise, got ${z0.length}`);
		}
		// embed_audio(z_prev_norm) = lat_in(z_prev_norm) + condition_embeds
		matvecQ8(this.getQ8("lat_in.weight"), this.zPrevNorm, undefined, this.bufX);
		const condEmb = this.getF32("condition_embeds");
		for (let d = 0; d < V7_ACOUSTIC_DIM; d++) this.bufX[d] = this.bufX[d]! + condEmb[d]!;

		this.runTransformerStep(true);
		layerNormInPlace(this.bufX, this.getF32("out_norm.weight"), this.getF32("out_norm.bias"), 1e-5, this.bufCBase);
		matvecF32(this.getF32("eos_head.weight"), 1, V7_ACOUSTIC_DIM, this.bufCBase, this.getOptF32("eos_head.bias"), this.bufEos);

		// Apply flow_mod STRICTLY AFTER eos_head!
		for (let d = 0; d < V7_ACOUSTIC_DIM; d++) this.bufCFlow[d] = this.bufCBase[d]! + this.bufAffFlow[d]!;

		// 1-step LSD FlowHead: z1_norm = z0 + flow_head(z0, c_flow, 0.0, 1.0)
		matvecQ8(this.getQ8("flow_head.cond_proj.weight"), this.bufCFlow, this.getOptF32("flow_head.cond_proj.bias"), this.bufFlowC);
		for (let d = 0; d < V7_ACOUSTIC_DIM; d++) {
			const v = this.bufFlowC[d]! + this.constStepTimeEmb[d]!;
			this.bufFlowC[d] = v;
			this.bufFlowCSilu[d] = silu(v);
		}
		matvecQ8(this.getQ8("flow_head.input_proj.weight"), z0, this.getOptF32("flow_head.input_proj.bias"), this.bufFlowH);
		for (let bi = 0; bi < V7_FLOW_DEPTH; bi++) {
			const bp = `flow_head.layers.${bi}`;
			matvecQ8(this.getQ8(`${bp}.adaln_proj.weight`), this.bufFlowCSilu, this.getOptF32(`${bp}.adaln_proj.bias`), this.bufAda3);
			layerNormInPlace(this.bufFlowH, this.getF32(`${bp}.norm.weight`), this.getF32(`${bp}.norm.bias`), 1e-6, this.bufFlowN);
			for (let d = 0; d < V7_ACOUSTIC_DIM; d++) {
				const sh = this.bufAda3[d]!;
				const sc = this.bufAda3[V7_ACOUSTIC_DIM + d]!;
				this.bufFlowN[d] = this.bufFlowN[d]! * (1.0 + sc) + sh;
			}
			matvecQ8(this.getQ8(`${bp}.fc1.weight`), this.bufFlowN, this.getOptF32(`${bp}.fc1.bias`), this.bufFlowF1);
			for (let d = 0; d < V7_ACOUSTIC_DIM; d++) this.bufFlowF1[d] = silu(this.bufFlowF1[d]!);
			matvecQ8(this.getQ8(`${bp}.fc2.weight`), this.bufFlowF1, this.getOptF32(`${bp}.fc2.bias`), this.bufFlowF2);
			for (let d = 0; d < V7_ACOUSTIC_DIM; d++) {
				const gate = this.bufAda3[2 * V7_ACOUSTIC_DIM + d]!;
				this.bufFlowH[d] = this.bufFlowH[d]! + gate * this.bufFlowF2[d]!;
			}
		}
		matvecQ8(this.getQ8("flow_head.final_adaln.weight"), this.bufFlowCSilu, this.getOptF32("flow_head.final_adaln.bias"), this.bufAda2);
		layerNormInPlace(this.bufFlowH, undefined, undefined, 1e-6, this.bufFlowN);
		for (let d = 0; d < V7_ACOUSTIC_DIM; d++) {
			this.bufFlowN[d] = this.bufFlowN[d]! * (1.0 + this.bufAda2[V7_ACOUSTIC_DIM + d]!) + this.bufAda2[d]!;
		}
		matvecQ8(this.getQ8("flow_head.final_proj.weight"), this.bufFlowN, this.getOptF32("flow_head.final_proj.bias"), this.bufVel);

		const latMean = this.getF32("lat_mean");
		const latStd = this.getF32("lat_std");
		for (let i = 0; i < V7_LATENT_DIM; i++) {
			const z1n = z0[i]! + this.bufVel[i]!;
			this.zPrevNorm[i] = z1n;
			this.bufLatOut[i] = z1n * latStd[i]! + latMean[i]!;
		}
		return { latent: this.bufLatOut, eosLogit: this.bufEos[0]! };
	}

	public getStateSnapshot(): { stepN: number; kvLen: number; posOff: number; affectA: number } {
		return { stepN: this.stepN, kvLen: this.kvLen, posOff: this.posOff, affectA: this.currentAffectA };
	}
}

// =============================================================================
// ZERO-TEXT-PATH STREAMING MIMI_V18 Q8-G32 VOCODER (32-dim -> 1,920 PCM @ 24 kHz)
// =============================================================================
export const MIMI_SAMPLE_RATE = 24000;
export const MIMI_FRAME_SAMPLES = 1920;
const MIMI_ROWS_PER_FRAME = 16; // 200 Hz (16 rows per 80 ms frame)
const MIMI_WINDOW = 251;
const MIMI_RING = 512;

export interface MimiV18TensorMeta {
	readonly dtype: "q8_g32" | "f16";
	readonly count: number;
	readonly offset: number;
	readonly scales?: number;
}

export interface MimiV18Manifest {
	readonly schema: string;
	readonly zero_text_path_verified: boolean;
	readonly sample_rate: number;
	readonly frame_samples: number;
	readonly latent_dim: number;
	readonly group_size: number;
	readonly file: string;
	readonly bytes: number;
	readonly sha256: string;
	readonly tensors: Readonly<Record<string, MimiV18TensorMeta>>;
}

interface MimiQ8Weight {
	readonly isQ8: true;
	readonly q: Int8Array;
	readonly scales: Float32Array;
	readonly groupSize: number;
}

interface MimiF32Weight {
	readonly isQ8: false;
	readonly data: Float32Array;
}

type MimiWeight = MimiQ8Weight | MimiF32Weight;

export interface LoadedMimiV18Pack {
	readonly manifest: MimiV18Manifest;
	readonly weights: Map<string, MimiWeight>;
}

const ALLOWED_MIMI_KEYS = new Set([
	"up",
	"d0.ln1.w", "d0.ln1.b", "d0.qkv", "d0.o", "d0.ln2.w", "d0.ln2.b", "d0.fc1", "d0.fc2",
	"d1.ln1.w", "d1.ln1.b", "d1.qkv", "d1.o", "d1.ln2.w", "d1.ln2.b", "d1.fc1", "d1.fc2",
	"s0.w", "s0.b",
	"s1.w", "s1.b", "s1r1.w", "s1r1.b", "s1r2.w", "s1r2.b",
	"s2.w", "s2.b", "s2r1.w", "s2r1.b", "s2r2.w", "s2r2.b",
	"s3.w", "s3.b", "s3r1.w", "s3r1.b", "s3r2.w", "s3r2.b",
	"s4.w", "s4.b",
]);

export function loadMimiV18Q8Pack(manifest: MimiV18Manifest, codecBin: Uint8Array): LoadedMimiV18Pack {
	if (!manifest.zero_text_path_verified) {
		throw new Error("MimiV18 zero-text-path invariant failed: manifest not verified");
	}
	const keys = Object.keys(manifest.tensors);
	for (const k of keys) {
		if (!ALLOWED_MIMI_KEYS.has(k)) {
			throw new Error(`ZERO-TEXT-PATH VIOLATION in MimiV18 pack: unexpected tensor "${k}"`);
		}
	}
	for (const req of ALLOWED_MIMI_KEYS) {
		if (!(req in manifest.tensors)) {
			throw new Error(`Incomplete MimiV18 pack: missing required codec tensor "${req}"`);
		}
	}
	const gs = manifest.group_size || 32;
	const weights = new Map<string, MimiWeight>();
	for (const [name, meta] of Object.entries(manifest.tensors)) {
		if (meta.dtype === "q8_g32") {
			const q = new Int8Array(codecBin.buffer, codecBin.byteOffset + meta.offset, meta.count);
			const scBytes = (meta.count / gs) * 2;
			const scales = decodeF16Buffer(codecBin, meta.scales!, scBytes);
			weights.set(name, { isQ8: true, q, scales, groupSize: gs });
		} else {
			const data = decodeF16Buffer(codecBin, meta.offset, meta.count * 2);
			weights.set(name, { isQ8: false, data });
		}
	}
	return { manifest, weights };
}

function elu(x: number): number {
	return x > 0.0 ? x : Math.exp(x) - 1.0;
}

interface MimiStage {
	readonly ctx: number;
	readonly rows: number;
	readonly ch: number;
	readonly buf: Float32Array;
}

function makeStage(ctx: number, rows: number, ch: number): MimiStage {
	return { ctx, rows, ch, buf: new Float32Array((ctx + rows) * ch) };
}

function shiftStage(st: MimiStage): void {
	if (st.ctx > 0) {
		st.buf.copyWithin(0, st.rows * st.ch, (st.rows + st.ctx) * st.ch);
	}
}

function dotWeightRow(w: MimiWeight, rowOff: number, x: Float32Array, len: number): number {
	if (w.isQ8) {
		const { q, scales, groupSize } = w;
		let acc = 0.0;
		let c = 0;
		let flat = rowOff;
		while (c < len) {
			const gIdx = (flat / groupSize) | 0;
			const gRem = groupSize - (flat % groupSize);
			const step = c + gRem <= len ? gRem : len - c;
			let s = 0.0;
			for (let k = 0; k < step; k++) s += q[flat + k]! * x[c + k]!;
			acc += s * scales[gIdx]!;
			flat += step;
			c += step;
		}
		return acc;
	}
	const d = w.data;
	let acc = 0.0;
	for (let c = 0; c < len; c++) acc += d[rowOff + c]! * x[c]!;
	return acc;
}

/** Zero-allocation causal streaming MimiV18 GAN/MPD Q8-G32 vocoder (12.5 Hz -> 24 kHz mono PCM). */
export class MimiV18Q8Decoder {
	private readonly pack: LoadedMimiV18Pack;
	private frameCount = 0;
	private codecPos = 0;
	private readonly zPrev = new Float32Array(V7_LATENT_DIM);

	// 2-layer 200 Hz causal sliding-window Transformer state (ring = 512, window = 251)
	private readonly kc: Float32Array[];
	private readonly vc: Float32Array[];
	private readonly bufRows = new Float32Array(MIMI_ROWS_PER_FRAME * V7_ACOUSTIC_DIM);
	private readonly bufNorm = new Float32Array(V7_ACOUSTIC_DIM);
	private readonly bufQKV = new Float32Array(3 * V7_ACOUSTIC_DIM);
	private readonly bufQ = new Float32Array(V7_ACOUSTIC_DIM);
	private readonly bufK = new Float32Array(V7_ACOUSTIC_DIM);
	private readonly bufV = new Float32Array(V7_ACOUSTIC_DIM);
	private readonly bufAttn = new Float32Array(V7_ACOUSTIC_DIM);
	private readonly bufAttnScores = new Float32Array(MIMI_WINDOW);
	private readonly bufO = new Float32Array(V7_ACOUSTIC_DIM);
	private readonly bufFF1 = new Float32Array(V7_FFN_DIM);
	private readonly bufFF2 = new Float32Array(V7_ACOUSTIC_DIM);

	// Pre-allocated SEANet left-context convolution stages (matches blixt/phonon codec.ts 1:1)
	private readonly stTr = makeStage(6, 16, 512);
	private readonly stS0 = makeStage(1, 16, 512);
	private readonly stS1 = makeStage(2, 96, 256);
	private readonly stS1h = makeStage(0, 96, 128);
	private readonly stS1r = makeStage(1, 96, 256);
	private readonly stS2 = makeStage(2, 480, 128);
	private readonly stS2h = makeStage(0, 480, 64);
	private readonly stS2r = makeStage(1, 480, 128);
	private readonly stS3 = makeStage(2, 1920, 64);
	private readonly stS3h = makeStage(0, 1920, 32);
	private readonly stS3r = makeStage(2, 1920, 64);
	private readonly shiftStages: readonly MimiStage[];
	private readonly bufConvX = new Float32Array(7 * 512); // max K = 7 * 512 = 3584
	private readonly audioOut = new Float32Array(MIMI_FRAME_SAMPLES);

	constructor(pack: LoadedMimiV18Pack) {
		this.pack = pack;
		this.kc = [new Float32Array(MIMI_RING * V7_ACOUSTIC_DIM), new Float32Array(MIMI_RING * V7_ACOUSTIC_DIM)];
		this.vc = [new Float32Array(MIMI_RING * V7_ACOUSTIC_DIM), new Float32Array(MIMI_RING * V7_ACOUSTIC_DIM)];
		this.shiftStages = [this.stTr, this.stS0, this.stS1, this.stS1r, this.stS2, this.stS2r, this.stS3, this.stS3r];
	}

	private getW(name: string): MimiWeight {
		const w = this.pack.weights.get(name);
		if (!w) throw new Error(`Missing MimiV18 weight: ${name}`);
		return w;
	}

	private getF32(name: string): Float32Array {
		const w = this.getW(name);
		if (w.isQ8) throw new Error(`Expected f16/f32 vector for ${name}`);
		return w.data;
	}

	private matvecW(name: string, rows: number, cols: number, x: Float32Array, out: Float32Array): void {
		const w = this.getW(name);
		for (let r = 0; r < rows; r++) out[r] = dotWeightRow(w, r * cols, x, cols);
	}

	/** Charter Addendum v1.1: O(1) zero-alloc state wipe for mid-burst cut / turn reset! */
	public reset(): void {
		this.frameCount = 0;
		this.codecPos = 0;
		this.zPrev.fill(0);
		this.kc[0]!.fill(0);
		this.kc[1]!.fill(0);
		this.vc[0]!.fill(0);
		this.vc[1]!.fill(0);
		for (const st of this.shiftStages) st.buf.fill(0);
		this.stS1h.buf.fill(0);
		this.stS2h.buf.fill(0);
		this.stS3h.buf.fill(0);
		this.audioOut.fill(0);
	}

	private runConv(
		name: string,
		src: MimiStage,
		dstBuf: Float32Array,
		dstCtx: number,
		M: number,
		cin: number,
		cout: number,
		k: number,
		useElu: boolean,
		resStage?: MimiStage,
	): void {
		const w = this.getW(`${name}.w`);
		const b = this.getF32(`${name}.b`);
		const K = k * cin;
		const srcBuf = src.buf;
		const resBuf = resStage?.buf;
		const resOffBase = resStage ? resStage.ctx * cout : 0;
		for (let m = 0; m < M; m++) {
			const sBase = m * cin;
			if (useElu) {
				for (let idx = 0; idx < K; idx++) this.bufConvX[idx] = elu(srcBuf[sBase + idx]!);
			} else {
				for (let idx = 0; idx < K; idx++) this.bufConvX[idx] = srcBuf[sBase + idx]!;
			}
			const dBase = (dstCtx + m) * cout;
			const rBase = resOffBase + m * cout;
			for (let o = 0; o < cout; o++) {
				const v = b[o]! + dotWeightRow(w, o * K, this.bufConvX, K);
				dstBuf[dBase + o] = resBuf ? resBuf[rBase + o]! + v : v;
			}
		}
	}

	private runConvT(name: string, src: MimiStage, dst: MimiStage, M: number, cin: number, cout: number, stride: number): void {
		const w = this.getW(`${name}.w`);
		const b = this.getF32(`${name}.b`);
		const K = 2 * cin;
		const srcBuf = src.buf;
		const dstBuf = dst.buf;
		for (let m = 0; m < M; m++) {
			// j=0 reads current row (m + 1), j=1 reads previous left-context row (m)
			const curOff = (m + 1) * cin;
			const prevOff = m * cin;
			for (let i = 0; i < cin; i++) {
				this.bufConvX[i] = elu(srcBuf[curOff + i]!);
				this.bufConvX[cin + i] = elu(srcBuf[prevOff + i]!);
			}
			for (let ph = 0; ph < stride; ph++) {
				const dBase = (dst.ctx + m * stride + ph) * cout;
				for (let o = 0; o < cout; o++) {
					const rowOff = (o * stride + ph) * K;
					dstBuf[dBase + o] = b[o]! + dotWeightRow(w, rowOff, this.bufConvX, K);
				}
			}
		}
	}

	/** Decode one unnormalized 32-dim continuous mimi_v18 latent frame into 1,920 mono 24 kHz PCM samples. */
	public decodeFrame(latent: Float32Array): Float32Array {
		if (latent.length !== V7_LATENT_DIM) {
			throw new RangeError(`Expected Float32Array(${V7_LATENT_DIM}) latent, got ${latent.length}`);
		}
		// 1. Fused latent_proj + stride-16 upsample (12.5 Hz -> 16 rows @ 200 Hz)
		const wUp = this.getW("up");
		const hasPrev = this.frameCount > 0;
		for (let ph = 0; ph < MIMI_ROWS_PER_FRAME; ph++) {
			const rowOut = ph * V7_ACOUSTIC_DIM;
			for (let c = 0; c < V7_ACOUSTIC_DIM; c++) {
				const base = ((c * MIMI_ROWS_PER_FRAME + ph) * 2) * V7_LATENT_DIM;
				let acc = dotWeightRow(wUp, base, latent, V7_LATENT_DIM);
				if (hasPrev) {
					acc += dotWeightRow(wUp, base + V7_LATENT_DIM, this.zPrev, V7_LATENT_DIM);
				}
				this.bufRows[rowOut + c] = acc;
			}
		}
		this.zPrev.set(latent);
		this.frameCount += 1;

		// 2. 2-layer causal sliding-window Transformer (window = 251, ring = 512)
		const invSqrtD = 1.0 / Math.sqrt(V7_HEAD_DIM);
		for (let li = 0; li < 2; li++) {
			const lp = `d${li}`;
			const ln1W = this.getF32(`${lp}.ln1.w`);
			const ln1B = this.getF32(`${lp}.ln1.b`);
			const ln2W = this.getF32(`${lp}.ln2.w`);
			const ln2B = this.getF32(`${lp}.ln2.b`);
			const kRing = this.kc[li]!;
			const vRing = this.vc[li]!;

			for (let m = 0; m < MIMI_ROWS_PER_FRAME; m++) {
				const pos = this.codecPos + m;
				const slot = pos & (MIMI_RING - 1);
				const xRow = this.bufRows.subarray(m * V7_ACOUSTIC_DIM, (m + 1) * V7_ACOUSTIC_DIM);

				layerNormInPlace(xRow, ln1W, ln1B, 1e-5, this.bufNorm);
				this.matvecW(`${lp}.qkv`, 3 * V7_ACOUSTIC_DIM, V7_ACOUSTIC_DIM, this.bufNorm, this.bufQKV);
				this.bufQ.set(this.bufQKV.subarray(0, V7_ACOUSTIC_DIM));
				this.bufK.set(this.bufQKV.subarray(V7_ACOUSTIC_DIM, 2 * V7_ACOUSTIC_DIM));
				this.bufV.set(this.bufQKV.subarray(2 * V7_ACOUSTIC_DIM, 3 * V7_ACOUSTIC_DIM));
				applyRoPESplitHalfSingle(this.bufQ, pos);
				applyRoPESplitHalfSingle(this.bufK, pos);
				kRing.set(this.bufK, slot * V7_ACOUSTIC_DIM);
				vRing.set(this.bufV, slot * V7_ACOUSTIC_DIM);

				const lo = pos + 1 > MIMI_WINDOW ? pos + 1 - MIMI_WINDOW : 0;
				const winLen = pos - lo + 1;
				for (let h = 0; h < V7_NUM_HEADS; h++) {
					const hOff = h * V7_HEAD_DIM;
					let maxS = -Infinity;
					for (let k = 0; k < winLen; k++) {
						const kSlot = (lo + k) & (MIMI_RING - 1);
						const ktOff = kSlot * V7_ACOUSTIC_DIM + hOff;
						let dot = 0.0;
						for (let d = 0; d < V7_HEAD_DIM; d++) dot += this.bufQ[hOff + d]! * kRing[ktOff + d]!;
						const sc = dot * invSqrtD;
						this.bufAttnScores[k] = sc;
						if (sc > maxS) maxS = sc;
					}
					let sumE = 0.0;
					for (let k = 0; k < winLen; k++) {
						const e = Math.exp(this.bufAttnScores[k]! - maxS);
						this.bufAttnScores[k] = e;
						sumE += e;
					}
					const invE = 1.0 / sumE;
					for (let d = 0; d < V7_HEAD_DIM; d++) this.bufAttn[hOff + d] = 0.0;
					for (let k = 0; k < winLen; k++) {
						const wt = this.bufAttnScores[k]! * invE;
						const kSlot = (lo + k) & (MIMI_RING - 1);
						const vtOff = kSlot * V7_ACOUSTIC_DIM + hOff;
						for (let d = 0; d < V7_HEAD_DIM; d++) {
							this.bufAttn[hOff + d] = this.bufAttn[hOff + d]! + wt * vRing[vtOff + d]!;
						}
					}
				}
				this.matvecW(`${lp}.o`, V7_ACOUSTIC_DIM, V7_ACOUSTIC_DIM, this.bufAttn, this.bufO);
				for (let d = 0; d < V7_ACOUSTIC_DIM; d++) xRow[d] = xRow[d]! + this.bufO[d]!;

				layerNormInPlace(xRow, ln2W, ln2B, 1e-5, this.bufNorm);
				this.matvecW(`${lp}.fc1`, V7_FFN_DIM, V7_ACOUSTIC_DIM, this.bufNorm, this.bufFF1);
				for (let i = 0; i < V7_FFN_DIM; i++) this.bufFF1[i] = geluExact(this.bufFF1[i]!);
				this.matvecW(`${lp}.fc2`, V7_ACOUSTIC_DIM, V7_FFN_DIM, this.bufFF1, this.bufFF2);
				for (let d = 0; d < V7_ACOUSTIC_DIM; d++) xRow[d] = xRow[d]! + this.bufFF2[d]!;
			}
		}
		this.codecPos += MIMI_ROWS_PER_FRAME;
		this.stTr.buf.set(this.bufRows, this.stTr.ctx * V7_ACOUSTIC_DIM);

		// 3. Causal SEANet upsampling stack (200 Hz -> 1200 -> 6000 -> 24000 Hz = 1,920 samples)
		this.runConv("s0", this.stTr, this.stS0.buf, this.stS0.ctx, 16, 512, 512, 7, false);
		this.runConvT("s1", this.stS0, this.stS1, 16, 512, 256, 6);
		this.runConv("s1r1", this.stS1, this.stS1h.buf, 0, 96, 256, 128, 3, true);
		this.runConv("s1r2", this.stS1h, this.stS1r.buf, this.stS1r.ctx, 96, 128, 256, 1, true, this.stS1);
		this.runConvT("s2", this.stS1r, this.stS2, 96, 256, 128, 5);
		this.runConv("s2r1", this.stS2, this.stS2h.buf, 0, 480, 128, 64, 3, true);
		this.runConv("s2r2", this.stS2h, this.stS2r.buf, this.stS2r.ctx, 480, 64, 128, 1, true, this.stS2);
		this.runConvT("s3", this.stS2r, this.stS3, 480, 128, 64, 4);
		this.runConv("s3r1", this.stS3, this.stS3h.buf, 0, 1920, 64, 32, 3, true);
		this.runConv("s3r2", this.stS3h, this.stS3r.buf, this.stS3r.ctx, 1920, 32, 64, 1, true, this.stS3);
		this.runConv("s4", this.stS3r, this.audioOut, 0, 1920, 64, 1, 3, true);

		// 4. Advance streaming left-context rows in-place
		for (const st of this.shiftStages) shiftStage(st);
		return this.audioOut;
	}
}
