// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Native zero-conversion WebGPU kernels for Inkling 2 Mini's BF16 dense projections,
// static & global dynamic short convolutions, and depth-wise block attention residuals:
//   1. bf16Matvec (subgroup & workgroup): reads raw HuggingFace BF16 weight bytes directly
//      (vec4<u32> = 8 BF16 weights/lane, 4 rows/subgroup), with optional fused residual add
//      or logit softcapping (30 * tanh(clamp(x / 30, -20, 20)) for lm_head).
//   2. bf16EmbedLookup: direct raw BF16 token row gather from embed_tokens into f32 hidden state.
//   3. inklingStaticSconv / inklingDynamicSconv: single-token causal 4-tap short convolutions
//      with in-place 3-slot shift-state update, exact residual scaling (1/sqrt(5) static,
//      1/sqrt(9) = 1/3 dynamic), and per-KV-head dynamic tap weights on global layers 5/11/17/23.
//   4. inklingAttnRes: depth-wise block attention residual over S block states with unweighted
//      RMSNorm keys & values (attn_res_normalize_values=true), batched Q=1..4 learned queries,
//      and optional fused weighted RMSNorm output.
//
// All kernels fit within WebGPU's default maxStorageBuffersPerShaderStage = 8.
// Matches thinkingmachines/Inkling-2-Mini @ fcd43a4 (modeling_inkling2_loop.py) and
// Quorafind/inkling2-mlx @ 495e4a9 (model.py, kernels.py).

export const HIDDEN_SIZE = 2304;
export const CONV_KERNEL_SIZE = 4;
export const CONV_STATE_SLOTS = CONV_KERNEL_SIZE - 1; // 3
export const STATIC_SCONV_INV_SCALE = 1 / Math.sqrt(CONV_KERNEL_SIZE + 1); // 1 / sqrt(5)
export const DYNAMIC_SCONV_INV_SCALE = 1 / Math.sqrt(2 * CONV_KERNEL_SIZE + 1); // 1 / 3
export const LOGIT_SOFTCAP = 30.0;
export const RMS_NORM_EPS = 1e-6;

// ------------------------------------------------------------------ BF16 Codec Helpers

const f32Tmp = new Float32Array(1);
const u32Tmp = new Uint32Array(f32Tmp.buffer);

/** Convert JS number to IEEE-754 bfloat16 (round-to-nearest-even) as uint16. */
export function floatToBf16Bits(val: number): number {
	f32Tmp[0] = val;
	let x = u32Tmp[0]!;
	if ((x & 0x7fffffff) > 0x7f800000) return ((x >>> 16) | 0x0040) & 0xffff; // quiet NaN
	const lsb = (x >>> 16) & 1;
	x = (x + 0x7fff + lsb) >>> 0;
	return (x >>> 16) & 0xffff;
}

/** Decode bfloat16 uint16 bits to exact JS float32 value. */
export function bf16BitsToFloat(bits: number): number {
	u32Tmp[0] = (bits & 0xffff) << 16;
	return f32Tmp[0]!;
}

/** Pack Float32Array [N] (even length) into raw HuggingFace BF16 byte layout (2 BF16s per u32, LSB-first). */
export function packBf16(src: Float32Array): Uint32Array {
	if (src.length % 2 !== 0) throw new RangeError("BF16 packed length must be even");
	const out = new Uint32Array(src.length / 2);
	for (let i = 0; i < out.length; i++) {
		out[i] = (floatToBf16Bits(src[i * 2]!) | (floatToBf16Bits(src[i * 2 + 1]!) << 16)) >>> 0;
	}
	return out;
}

/** Unpack raw BF16 Uint32Array [N/2] into exact Float32Array [N]. */
export function unpackBf16(packed: Uint32Array): Float32Array {
	const out = new Float32Array(packed.length * 2);
	for (let i = 0; i < packed.length; i++) {
		const w = packed[i]!;
		out[i * 2] = bf16BitsToFloat(w & 0xffff);
		out[i * 2 + 1] = bf16BitsToFloat(w >>> 16);
	}
	return out;
}

// ------------------------------------------------------------------ 1. Native BF16 MatVec

export type Bf16Epilogue = "none" | "add" | "softcap";

/** Uniform buffer (16 bytes) for bf16Matvec: rows, cols, flags, softcap. */
export function bf16MatvecParams(rows: number, cols: number, softcap = 0.0): ArrayBuffer {
	if (!Number.isSafeInteger(rows) || rows < 1 || rows > 0xffffffff) {
		throw new RangeError(`bf16Matvec rows (${rows}) must be a positive u32 integer`);
	}
	if (!Number.isSafeInteger(cols) || cols < 8 || cols > 0xffffffff || cols % 8 !== 0) {
		throw new RangeError("bf16Matvec cols must be a positive multiple of 8");
	}
	if (rows * (cols / 8) > 0x100000000) throw new RangeError("bf16Matvec weight indexing exceeds u32 bounds");
	const sc = Math.fround(softcap);
	if (!Number.isFinite(sc) || sc < 0 || (softcap > 0 && sc === 0)) {
		throw new RangeError(`bf16Matvec softcap (${softcap}) must be representable as nonnegative f32`);
	}
	const buf = new ArrayBuffer(16);
	new Uint32Array(buf, 0, 3).set([rows, cols, 0]);
	new Float32Array(buf, 12, 1)[0] = sc;
	return buf;
}

/**
 * Native raw-BF16 matrix-vector multiply: y[r] = dot(W[r, :], x[:])
 *   - 4 subgroups x 32 lanes = 128 threads/workgroup; each subgroup computes 4 output rows
 *     simultaneously (16 rows/workgroup) so x is read once across 4 rows.
 *   - Each lane reads vec4<u32> = 8 BF16 weights (16 bytes) per step (cols must be a multiple of 8).
 *   - Bindings (3 storage buffers): 0 params, 1 W (raw BF16 u32s as vec4<u32>), 2 x (vec4<f32>), 3 y (f32).
 */
export function bf16MatvecWGSL(epilogue: Bf16Epilogue = "none", useSubgroups = true): string {
	const sgHeader = useSubgroups ? "enable subgroups;\nrequires subgroup_id;\ndiagnostic(off, subgroup_uniformity);\n" : "";
	const SUBGROUPS = 4;
	const ROWS_PER_SG = 4;
	const ROWS_PER_WG = SUBGROUPS * ROWS_PER_SG; // 16

	const writeRow = (rIdx: number, valExpr: string) => {
		if (epilogue === "add") return `if (r${rIdx} < p.rows) { Y[r${rIdx}] = Y[r${rIdx}] + ${valExpr}; }`;
		if (epilogue === "softcap") {
			return `if (r${rIdx} < p.rows) {
			let v = ${valExpr};
			Y[r${rIdx}] = select(v, p.softcap * tanh(clamp(v / p.softcap, -20.0, 20.0)), p.softcap > 0.0);
		}`;
		}
		return `if (r${rIdx} < p.rows) { Y[r${rIdx}] = ${valExpr}; }`;
	};

	const subgroupReduce = [0, 1, 2, 3]
		.map(
			(i) => `	let s${i} = subgroupAdd(acc${i});
	if (lane == 0u) { ${writeRow(i, `s${i}`)} }`,
		)
		.join("\n");
	const workgroupReduce = `	let sb = sg * 32u;
${[0, 1, 2, 3]
	.map(
		(i) => `	wgRed[sb + lane] = acc${i};
	workgroupBarrier();
	if (lane < 16u) { wgRed[sb + lane] += wgRed[sb + lane + 16u]; } workgroupBarrier();
	if (lane < 8u) { wgRed[sb + lane] += wgRed[sb + lane + 8u]; } workgroupBarrier();
	if (lane < 4u) { wgRed[sb + lane] += wgRed[sb + lane + 4u]; } workgroupBarrier();
	if (lane < 2u) { wgRed[sb + lane] += wgRed[sb + lane + 2u]; } workgroupBarrier();
	if (lane == 0u) { ${writeRow(i, "wgRed[sb] + wgRed[sb + 1u]")} }
	workgroupBarrier();`,
	)
	.join("\n")}`;

	const subgroupInputs = useSubgroups
		? ", @builtin(subgroup_id) sgId: u32, @builtin(subgroup_invocation_id) sgLane: u32, @builtin(subgroup_size) sgSize: u32, @builtin(num_subgroups) sgCount: u32"
		: "";
	const rowMapping = useSubgroups
		? `	// Reported size is a maximum. Four groups covering 128 invocations must all be full.
	let fullSubgroups = sgSize == 32u && sgCount == ${SUBGROUPS}u;
	let lane = select(lid.x, sgLane, fullSubgroups);
	let sg = select(lid.y, sgId, fullSubgroups);`
		: `	let lane = lid.x;
	let sg = lid.y;`;
	const reduceBlock = useSubgroups
		? `	if (fullSubgroups) {
${subgroupReduce}
		return;
	}
${workgroupReduce}`
		: workgroupReduce;

	return /* wgsl */ `${sgHeader}struct MatvecParams { rows: u32, cols: u32, _pad: u32, softcap: f32 }
@group(0) @binding(0) var<uniform> p: MatvecParams;
@group(0) @binding(1) var<storage, read> W: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
var<workgroup> wgRed: array<f32, ${SUBGROUPS * 32}>;

fn bf16Dot8(w: vec4<u32>, xLo: vec4<f32>, xHi: vec4<f32>) -> f32 {
	let wLo = vec4<f32>(
		bitcast<f32>(w.x << 16u), bitcast<f32>(w.x & 0xffff0000u),
		bitcast<f32>(w.y << 16u), bitcast<f32>(w.y & 0xffff0000u),
	);
	let wHi = vec4<f32>(
		bitcast<f32>(w.z << 16u), bitcast<f32>(w.z & 0xffff0000u),
		bitcast<f32>(w.w << 16u), bitcast<f32>(w.w & 0xffff0000u),
	);
	return dot(wLo, xLo) + dot(wHi, xHi);
}

@compute @workgroup_size(32, ${SUBGROUPS}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${subgroupInputs}) {
${rowMapping}
	let rowBase = wg.x * ${ROWS_PER_WG}u + sg * ${ROWS_PER_SG}u;
	let r0 = rowBase;
	let r1 = rowBase + 1u;
	let r2 = rowBase + 2u;
	let r3 = rowBase + 3u;
	let rowStride = p.cols >> 3u; // vec4<u32> per row (8 BF16s each)
	let maxRow = p.rows - 1u;
	let b0 = min(r0, maxRow) * rowStride;
	let b1 = min(r1, maxRow) * rowStride;
	let b2 = min(r2, maxRow) * rowStride;
	let b3 = min(r3, maxRow) * rowStride;

	var acc0 = 0.0;
	var acc1 = 0.0;
	var acc2 = 0.0;
	var acc3 = 0.0;
	for (var k = lane; k < rowStride; k += 32u) {
		let xLo = X[k * 2u];
		let xHi = X[k * 2u + 1u];
		acc0 += bf16Dot8(W[b0 + k], xLo, xHi);
		acc1 += bf16Dot8(W[b1 + k], xLo, xHi);
		acc2 += bf16Dot8(W[b2 + k], xLo, xHi);
		acc3 += bf16Dot8(W[b3 + k], xLo, xHi);
	}
${reduceBlock}
}`;
}

export const bf16MatvecWorkgroups = (rows: number) => Math.ceil(rows / 16);

// ------------------------------------------------------------------ 2. BF16 Embedding Gather

/** Uniform buffer (16 bytes) for bf16EmbedLookup: tokenId, hiddenSize. */
export function bf16EmbedParams(tokenId: number, hiddenSize = HIDDEN_SIZE): ArrayBuffer {
	if (!Number.isSafeInteger(tokenId) || tokenId < 0 || tokenId > 0xffffffff) {
		throw new RangeError(`bf16Embed tokenId (${tokenId}) must be a u32 integer`);
	}
	if (!Number.isSafeInteger(hiddenSize) || hiddenSize < 2 || hiddenSize > 0xffffffff || hiddenSize % 2 !== 0) {
		throw new RangeError(`bf16Embed hiddenSize (${hiddenSize}) must be a positive even u32 integer`);
	}
	if ((tokenId + 1) * (hiddenSize / 2) > 0x100000000) {
		throw new RangeError("bf16Embed indexing exceeds u32 bounds");
	}
	const buf = new ArrayBuffer(16);
	new Uint32Array(buf, 0, 2).set([tokenId, hiddenSize]);
	return buf;
}

/** Direct raw-BF16 embedding row gather. Bindings: 0 params, 1 Embed (u32), 2 Out (vec2<f32>). */
export const BF16_EMBED_LOOKUP_WGSL = /* wgsl */ `
struct EmbedParams { tokenId: u32, hiddenSize: u32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<uniform> p: EmbedParams;
@group(0) @binding(1) var<storage, read> Embed: array<u32>;
@group(0) @binding(2) var<storage, read_write> Out: array<vec2<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let halfH = p.hiddenSize >> 1u;
	let i = gid.x;
	if (i >= halfH) { return; }
	let w = Embed[p.tokenId * halfH + i];
	Out[i] = vec2<f32>(bitcast<f32>(w << 16u), bitcast<f32>(w & 0xffff0000u));
}`;

// ------------------------------------------------------------------ 3. Static & Dynamic Short Convolutions

/** Uniform buffer (16 bytes) for static/dynamic short conv: channels, numHeads, headDim. */
export function sconvParams(channels: number, numHeads = 8, headDim = 128): ArrayBuffer {
	if (!Number.isSafeInteger(channels) || channels < 1 || channels > 0xffffffff) {
		throw new RangeError(`sconv channels (${channels}) must be a positive u32 integer`);
	}
	if (!Number.isSafeInteger(numHeads) || numHeads < 1 || numHeads > 0xffffffff) {
		throw new RangeError(`sconv numHeads (${numHeads}) must be a positive u32 integer`);
	}
	if (!Number.isSafeInteger(headDim) || headDim < 1 || headDim > 0xffffffff) {
		throw new RangeError(`sconv headDim (${headDim}) must be a positive u32 integer`);
	}
	const buf = new ArrayBuffer(16);
	new Uint32Array(buf, 0, 3).set([channels, numHeads, headDim]);
	return buf;
}

/**
 * Single-token Inkling2LoopShortConvolution (K = 4):
 *   - ConvState layout: [3, channels] where slot 0 = t-3, slot 1 = t-2, slot 2 = t-1.
 *   - Weight layout: raw HF BF16 [channels, 4] packed as 2 u32s/channel:
 *       w0 (t-3), w1 (t-2), w2 (t-1), w3 (t, current token) — matching PyTorch Conv1d [C, 1, 4].
 *   - Updates ConvState in-place: slot0 <- slot1, slot1 <- slot2, slot2 <- x[c].
 *   - Output: (w0*s0 + w1*s1 + w2*s2 + w3*x + x) / sqrt(5).
 *   - Bindings (4 storage buffers): 0 params, 1 X, 2 Weight (BF16 vec2<u32>), 3 State (rw), 4 Out.
 */
export const INKLING_STATIC_SCONV_WGSL = /* wgsl */ `
const INV_SCALE: f32 = 0.4472135954999579; // 1 / sqrt(5)
struct ConvParams { channels: u32, numHeads: u32, headDim: u32, _p0: u32 }
@group(0) @binding(0) var<uniform> p: ConvParams;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> State: array<f32>;
@group(0) @binding(4) var<storage, read_write> Out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let c = gid.x;
	if (c >= p.channels) { return; }
	let C = p.channels;
	let s0 = State[c];
	let s1 = State[C + c];
	let s2 = State[2u * C + c];
	let x = X[c];
	let wp = W[c];
	let w0 = bitcast<f32>(wp.x << 16u);
	let w1 = bitcast<f32>(wp.x & 0xffff0000u);
	let w2 = bitcast<f32>(wp.y << 16u);
	let w3 = bitcast<f32>(wp.y & 0xffff0000u);

	State[c] = s1;
	State[C + c] = s2;
	State[2u * C + c] = x;

	let conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
	Out[c] = (conv + x) * INV_SCALE;
}`;

/**
 * Single-token Inkling2LoopDynamicShortConvolution (K = 4, global layers 5/11/17/23):
 *   - StaticW layout: raw HF BF16 [4, channels] where row lag=0 weights current token t,
 *     lag=1 weights t-1, lag=2 weights t-2, lag=3 weights t-3.
 *   - DynW layout: f32 [numHeads, 4] produced by weight_proj @ dynamic_input (lag 0..3 per KV head).
 *   - ConvState layout: [3, channels] where slot 0 = t-3, slot 1 = t-2, slot 2 = t-1.
 *   - Output: (sum_{lag=0..3} (StaticW[lag, c] + DynW[h, lag]) * hist[lag] + x) / 3.0.
 *   - Bindings (5 storage buffers): 0 params, 1 X, 2 StaticW (BF16 u32), 3 DynW (vec4<f32>), 4 State (rw), 5 Out.
 */
export const INKLING_DYNAMIC_SCONV_WGSL = /* wgsl */ `
const INV_SCALE: f32 = 0.3333333333333333; // 1 / sqrt(2 * 4 + 1) = 1 / 3
struct ConvParams { channels: u32, numHeads: u32, headDim: u32, _p0: u32 }
@group(0) @binding(0) var<uniform> p: ConvParams;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> StaticW: array<u32>;
@group(0) @binding(3) var<storage, read> DynW: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> State: array<f32>;
@group(0) @binding(5) var<storage, read_write> Out: array<f32>;

fn readBf16(bufIdx: u32) -> f32 {
	let w = StaticW[bufIdx >> 1u];
	return select(bitcast<f32>(w << 16u), bitcast<f32>(w & 0xffff0000u), (bufIdx & 1u) != 0u);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let c = gid.x;
	if (c >= p.channels) { return; }
	let C = p.channels;
	let h = c / p.headDim;
	let s0 = State[c];          // t - 3 (lag 3)
	let s1 = State[C + c];      // t - 2 (lag 2)
	let s2 = State[2u * C + c]; // t - 1 (lag 1)
	let x = X[c];               // t     (lag 0)

	let dw = DynW[h]; // (lag 0, lag 1, lag 2, lag 3)
	let w0 = readBf16(c) + dw.x;
	let w1 = readBf16(C + c) + dw.y;
	let w2 = readBf16(2u * C + c) + dw.z;
	let w3 = readBf16(3u * C + c) + dw.w;

	State[c] = s1;
	State[C + c] = s2;
	State[2u * C + c] = x;

	let conv = w0 * x + w1 * s2 + w2 * s1 + w3 * s0;
	Out[c] = (conv + x) * INV_SCALE;
}`;

// ------------------------------------------------------------------ 4. Block Attention Residual (attnres)

/** Uniform buffer (16 bytes) for inklingAttnRes: numStates, numQueries, hiddenSize, flags (bit0=applyOutNorm). */
export function attnResParams(numStates: number, numQueries: number, hiddenSize = HIDDEN_SIZE, applyOutNorm = false): ArrayBuffer {
	if (!Number.isInteger(numStates) || numStates < 1 || numStates > 16) throw new RangeError("numStates must be an integer in 1..16");
	if (!Number.isInteger(numQueries) || numQueries < 1 || numQueries > 4) throw new RangeError("numQueries must be an integer in 1..4");
	if (!Number.isSafeInteger(hiddenSize) || hiddenSize < 4 || hiddenSize > 0xffffffff || hiddenSize % 4 !== 0) {
		throw new RangeError("hiddenSize must be a positive multiple of 4");
	}
	const buf = new ArrayBuffer(16);
	new Uint32Array(buf, 0, 4).set([numStates, numQueries, hiddenSize, applyOutNorm ? 1 : 0]);
	return buf;
}

/**
 * Fused depth-wise Block Attention Residual (Inkling2LoopMessageAttentionResidual / _attnres):
 *   - 1 workgroup of 128 threads per query q in [0, numQueries).
 *   - Computes unweighted RMSNorm of each block state s in [0, numStates), scores against
 *     Query[q] * hiddenSize^-0.5, softmax over states in f32, mixes the normalized keys
 *     (matching attn_res_normalize_values=true), and optionally applies weighted RMSNorm
 *     with OutNormW[q]. Repeat a shared norm row for each query when batching.
 *   - Bindings (4 storage buffers): 0 params, 1 States ([S, H]), 2 Query ([Q, H]), 3 OutNormW ([Q, H]), 4 Out ([Q, H]).
 */
export function inklingAttnResWGSL(useSubgroups = true): string {
	const sgHeader = useSubgroups ? "enable subgroups;\nrequires subgroup_id;\ndiagnostic(off, subgroup_uniformity);\n" : "";
	const WG = 128;

	const reducePair128 = (aExpr: string, bExpr: string, aOut: string, bOut: string) =>
		useSubgroups
			? `let _sga = subgroupAdd(${aExpr});
	let _sgb = subgroupAdd(${bExpr});
	if (subgroupElect()) { wgRed[sgIdx] = _sga; wgRedB[sgIdx] = _sgb; }
	workgroupBarrier();
	var ${aOut} = 0.0;
	var ${bOut} = 0.0;
	for (var i = 0u; i < sgCount; i++) {
		${aOut} += wgRed[i];
		${bOut} += wgRedB[i];
	}`
			: `wgRed[tid] = ${aExpr};
	wgRedB[tid] = ${bExpr};
	workgroupBarrier();
	if (tid < 64u) { wgRed[tid] += wgRed[tid + 64u]; wgRedB[tid] += wgRedB[tid + 64u]; } workgroupBarrier();
	if (tid < 32u) { wgRed[tid] += wgRed[tid + 32u]; wgRedB[tid] += wgRedB[tid + 32u]; } workgroupBarrier();
	if (tid < 16u) { wgRed[tid] += wgRed[tid + 16u]; wgRedB[tid] += wgRedB[tid + 16u]; } workgroupBarrier();
	if (tid < 8u) { wgRed[tid] += wgRed[tid + 8u]; wgRedB[tid] += wgRedB[tid + 8u]; } workgroupBarrier();
	if (tid < 4u) { wgRed[tid] += wgRed[tid + 4u]; wgRedB[tid] += wgRedB[tid + 4u]; } workgroupBarrier();
	if (tid < 2u) { wgRed[tid] += wgRed[tid + 2u]; wgRedB[tid] += wgRedB[tid + 2u]; } workgroupBarrier();
	let ${aOut} = wgRed[0] + wgRed[1];
	let ${bOut} = wgRedB[0] + wgRedB[1];
	workgroupBarrier();`;

	const reduce128 = (valExpr: string, outVar: string) =>
		useSubgroups
			? `let _sg_${outVar} = subgroupAdd(${valExpr});
	if (subgroupElect()) { wgRed[sgIdx] = _sg_${outVar}; }
	workgroupBarrier();
	var ${outVar} = 0.0;
	for (var i = 0u; i < sgCount; i++) {
		${outVar} += wgRed[i];
	}`
			: `wgRed[tid] = ${valExpr};
	workgroupBarrier();
	if (tid < 64u) { wgRed[tid] += wgRed[tid + 64u]; } workgroupBarrier();
	if (tid < 32u) { wgRed[tid] += wgRed[tid + 32u]; } workgroupBarrier();
	if (tid < 16u) { wgRed[tid] += wgRed[tid + 16u]; } workgroupBarrier();
	if (tid < 8u) { wgRed[tid] += wgRed[tid + 8u]; } workgroupBarrier();
	if (tid < 4u) { wgRed[tid] += wgRed[tid + 4u]; } workgroupBarrier();
	if (tid < 2u) { wgRed[tid] += wgRed[tid + 2u]; } workgroupBarrier();
	let ${outVar} = wgRed[0] + wgRed[1];
	workgroupBarrier();`;

	return /* wgsl */ `${sgHeader}const EPS: f32 = 1e-6;
struct AttnResParams { numStates: u32, numQueries: u32, hiddenSize: u32, flags: u32 }
@group(0) @binding(0) var<uniform> p: AttnResParams;
@group(0) @binding(1) var<storage, read> States: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> Query: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> OutNormW: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Out: array<vec4<f32>>;

var<workgroup> wgRed: array<f32, ${WG}>;
var<workgroup> wgRedB: array<f32, ${WG}>;
var<workgroup> stateInvRms: array<f32, 16>;
var<workgroup> stateWeights: array<f32, 16>;

@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${useSubgroups ? ", @builtin(subgroup_id) sgIdx: u32, @builtin(num_subgroups) sgCount: u32" : ""}) {
	let tid = lid.x;
	let q = wg.x;
	if (q >= p.numQueries) { return; }
	let vecH = p.hiddenSize >> 2u;
	let qBase = q * vecH;
	let scale = inverseSqrt(f32(p.hiddenSize));

	// Pass 1: compute invRms and score for each depth state s with fused pair reduction
	for (var s = 0u; s < p.numStates; s++) {
		let sBase = s * vecH;
		var ss = 0.0;
		var qd = 0.0;
		for (var i = tid; i < vecH; i += ${WG}u) {
			let v = States[sBase + i];
			ss += dot(v, v);
			qd += dot(v, Query[qBase + i]);
		}
		${reducePair128("ss", "qd", "totSS", "totQD")}
		if (tid == 0u) {
			let invRms = inverseSqrt(totSS / f32(p.hiddenSize) + EPS);
			stateInvRms[s] = invRms;
			stateWeights[s] = (totQD * invRms) * scale;
		}
		workgroupBarrier();
	}

	// Softmax over states in thread 0 (S <= 16)
	if (tid == 0u) {
		var mx = stateWeights[0];
		for (var s = 1u; s < p.numStates; s++) { mx = max(mx, stateWeights[s]); }
		var denom = 0.0;
		for (var s = 0u; s < p.numStates; s++) {
			let e = exp(stateWeights[s] - mx);
			stateWeights[s] = e;
			denom += e;
		}
		let invD = 1.0 / denom;
		for (var s = 0u; s < p.numStates; s++) {
			// Fold stateInvRms into weight so Pass 2 computes sum_s (w_s * invRms_s) * States[s]
			stateWeights[s] = stateWeights[s] * invD * stateInvRms[s];
		}
	}
	workgroupBarrier();

	let applyNorm = (p.flags & 1u) != 0u;
	if (!applyNorm) {
		for (var i = tid; i < vecH; i += ${WG}u) {
			var acc = vec4<f32>(0.0);
			for (var s = 0u; s < p.numStates; s++) {
				acc += stateWeights[s] * States[s * vecH + i];
			}
			Out[qBase + i] = acc;
		}
		return;
	}

	// Pass 2a: accumulate mixed and compute its RMS
	var mixSS = 0.0;
	for (var i = tid; i < vecH; i += ${WG}u) {
		var acc = vec4<f32>(0.0);
		for (var s = 0u; s < p.numStates; s++) {
			acc += stateWeights[s] * States[s * vecH + i];
		}
		Out[qBase + i] = acc;
		mixSS += dot(acc, acc);
	}
	${reduce128("mixSS", "totMixSS")}
	let outInvRms = inverseSqrt(totMixSS / f32(p.hiddenSize) + EPS);
	for (var i = tid; i < vecH; i += ${WG}u) {
		Out[qBase + i] = (Out[qBase + i] * outInvRms) * OutNormW[qBase + i];
	}
}`;
}

export interface Bf16DensePipelines {
	matvec: GPUComputePipeline;
	matvecAdd: GPUComputePipeline;
	matvecSoftcap: GPUComputePipeline;
	embed: GPUComputePipeline;
	staticSconv: GPUComputePipeline;
	dynamicSconv: GPUComputePipeline;
	attnRes: GPUComputePipeline;
}

export function createBf16DensePipelines(
	device: GPUDevice,
	useSubgroups = true,
	opts: { lazy?: boolean } = {},
): Bf16DensePipelines {
	const make = (code: string) =>
		device.createComputePipeline({
			layout: "auto",
			compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
		});
	// Keep the subgroup path on devices with a fixed width of 32 and real subgroup IDs.
	// The matvec shader also checks that its particular workgroup fills all four subgroups.
	const sgInfo = (
		device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }
	).adapterInfo;
	const subgroup32 =
		useSubgroups &&
		device.features.has("subgroups") &&
		(globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("subgroup_id") ?? false) &&
		sgInfo?.subgroupMinSize === 32 &&
		sgInfo?.subgroupMaxSize === 32;
	const out = {} as Bf16DensePipelines;
	const lazy = opts.lazy === true;
	const bind = (key: keyof Bf16DensePipelines, create: () => GPUComputePipeline) => {
		if (!lazy) {
			(out as unknown as Record<string, unknown>)[key] = create();
			return;
		}
		Object.defineProperty(out, key, {
			enumerable: true,
			configurable: true,
			get() {
				const value = create();
				Object.defineProperty(out, key, { value, enumerable: true, writable: false, configurable: false });
				return value;
			},
		});
	};
	bind("matvec", () => make(bf16MatvecWGSL("none", subgroup32)));
	bind("matvecAdd", () => make(bf16MatvecWGSL("add", subgroup32)));
	bind("matvecSoftcap", () => make(bf16MatvecWGSL("softcap", subgroup32)));
	bind("embed", () => make(BF16_EMBED_LOOKUP_WGSL));
	bind("staticSconv", () => make(INKLING_STATIC_SCONV_WGSL));
	bind("dynamicSconv", () => make(INKLING_DYNAMIC_SCONV_WGSL));
	bind("attnRes", () => make(inklingAttnResWGSL(subgroup32)));
	return out;
}

// ------------------------------------------------------------------ CPU FP64 Reference Implementations

/** FP64-accumulated exact CPU reference for raw BF16 matvec (with optional residual add or softcap). */
export function referenceBf16Matvec(
	wPacked: Uint32Array,
	x: Float32Array,
	rows: number,
	cols: number,
	opts?: { addTo?: Float32Array; softcap?: number },
): Float32Array {
	const w = unpackBf16(wPacked);
	const out = new Float32Array(rows);
	const softcap = opts?.softcap ?? 0;
	for (let r = 0; r < rows; r++) {
		let acc = 0;
		const off = r * cols;
		for (let c = 0; c < cols; c++) acc += w[off + c]! * x[c]!;
		if (opts?.addTo) acc += opts.addTo[r]!;
		if (softcap > 0) {
			const scaled = Math.max(-20, Math.min(20, acc / softcap));
			acc = softcap * Math.tanh(scaled);
		}
		out[r] = acc;
	}
	return out;
}

/** Exact CPU reference for single-token Inkling2LoopShortConvolution (updates state copy). */
export function referenceStaticSconv(
	x: Float32Array,
	wPacked: Uint32Array,
	state: Float32Array,
): { out: Float32Array; nextState: Float32Array } {
	const C = x.length;
	const w = unpackBf16(wPacked);
	const out = new Float32Array(C);
	const nextState = new Float32Array(3 * C);
	for (let c = 0; c < C; c++) {
		const s0 = state[c]!;
		const s1 = state[C + c]!;
		const s2 = state[2 * C + c]!;
		const xc = x[c]!;
		const conv = w[c * 4]! * s0 + w[c * 4 + 1]! * s1 + w[c * 4 + 2]! * s2 + w[c * 4 + 3]! * xc;
		out[c] = (conv + xc) * STATIC_SCONV_INV_SCALE;
		nextState[c] = s1;
		nextState[C + c] = s2;
		nextState[2 * C + c] = xc;
	}
	return { out, nextState };
}

/** Exact CPU reference for single-token Inkling2LoopDynamicShortConvolution (global layers). */
export function referenceDynamicSconv(
	x: Float32Array,
	staticWPacked: Uint32Array,
	dynW: Float32Array,
	state: Float32Array,
	numHeads = 8,
	headDim = 128,
): { out: Float32Array; nextState: Float32Array } {
	const C = x.length;
	const sw = unpackBf16(staticWPacked);
	const out = new Float32Array(C);
	const nextState = new Float32Array(3 * C);
	for (let c = 0; c < C; c++) {
		const h = Math.floor(c / headDim);
		const s0 = state[c]!;
		const s1 = state[C + c]!;
		const s2 = state[2 * C + c]!;
		const xc = x[c]!;
		const w0 = sw[c]! + dynW[h * 4]!;
		const w1 = sw[C + c]! + dynW[h * 4 + 1]!;
		const w2 = sw[2 * C + c]! + dynW[h * 4 + 2]!;
		const w3 = sw[3 * C + c]! + dynW[h * 4 + 3]!;
		const conv = w0 * xc + w1 * s2 + w2 * s1 + w3 * s0;
		out[c] = (conv + xc) * DYNAMIC_SCONV_INV_SCALE;
		nextState[c] = s1;
		nextState[C + c] = s2;
		nextState[2 * C + c] = xc;
	}
	return { out, nextState };
}

/** Exact FP64 CPU reference for Inkling2LoopMessageAttentionResidual (_attnres). */
export function referenceAttnRes(
	states: Float32Array,
	queries: Float32Array,
	numStates: number,
	numQueries: number,
	hiddenSize: number,
	outNormW?: Float32Array,
): Float32Array {
	const keys = new Float64Array(numStates * hiddenSize);
	for (let s = 0; s < numStates; s++) {
		let ss = 0;
		const off = s * hiddenSize;
		for (let d = 0; d < hiddenSize; d++) ss += states[off + d]! * states[off + d]!;
		const invRms = 1 / Math.sqrt(ss / hiddenSize + RMS_NORM_EPS);
		for (let d = 0; d < hiddenSize; d++) keys[off + d] = states[off + d]! * invRms;
	}
	const out = new Float32Array(numQueries * hiddenSize);
	const scale = 1 / Math.sqrt(hiddenSize);
	for (let q = 0; q < numQueries; q++) {
		const qOff = q * hiddenSize;
		const scores = new Float64Array(numStates);
		let mx = -Infinity;
		for (let s = 0; s < numStates; s++) {
			let dot = 0;
			const sOff = s * hiddenSize;
			for (let d = 0; d < hiddenSize; d++) dot += keys[sOff + d]! * queries[qOff + d]!;
			scores[s] = dot * scale;
			if (scores[s]! > mx) mx = scores[s]!;
		}
		let denom = 0;
		const w = new Float64Array(numStates);
		for (let s = 0; s < numStates; s++) {
			w[s] = Math.exp(scores[s]! - mx);
			denom += w[s]!;
		}
		const mixed = new Float64Array(hiddenSize);
		for (let s = 0; s < numStates; s++) {
			const ws = w[s]! / denom;
			const sOff = s * hiddenSize;
			for (let d = 0; d < hiddenSize; d++) mixed[d]! += ws * keys[sOff + d]!;
		}
		if (outNormW) {
			let ss = 0;
			for (let d = 0; d < hiddenSize; d++) ss += mixed[d]! * mixed[d]!;
			const invRms = 1 / Math.sqrt(ss / hiddenSize + RMS_NORM_EPS);
			for (let d = 0; d < hiddenSize; d++) out[qOff + d] = mixed[d]! * invRms * outNormW[qOff + d]!;
		} else {
			for (let d = 0; d < hiddenSize; d++) out[qOff + d] = mixed[d]!;
		}
	}
	return out;
}

