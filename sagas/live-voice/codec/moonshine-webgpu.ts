// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Zero-dependency WebGPU continuous-latent speech listener for Live Voice v7-iq:
//   1. Frozen MIT moonshine-ai/moonshine-streaming-small encoder (pack_25c39e4de85e, 10 layers,
//      d=620, exact 50 Hz with sliding windows [16,4]/[16,0], unit-offset LayerNorm).
//   2. Causal 80 ms ManifoldLatentProjector (pack_48e9bc03dffd, 3x Conv1d+SwiGLU blocks,
//      continuous softmax mixture over the configured frozen Inkling subword rows + e_blank
//      + continuous prosody residual z_prosody -> raw unnormalized Float32Array(2304) rows).
//
// 100% continuous latent space: zero STT, zero argmax, zero text transcript.

import { parseSafetensorsHeader, type SafetensorsTensorEntry } from "../../../inference/loader/safetensors.ts";

const WGSL_PRE = "enable f16;\nenable subgroups;\n";

// All five reductions use a 32-thread workgroup. Subgroup lanes can repeat
// inside it unless the adapter guarantees one 32-lane subgroup.
const WORKGROUP_REDUCTIONS = `enable f16;
var<workgroup> partial: array<vec4f, 32>;

fn reduce32(lane: u32, x: vec4f, takeMax: bool) -> vec4f {
  partial[lane] = x;
  workgroupBarrier();
  for (var stride = 16u; stride > 0u; stride >>= 1u) {
    if (lane < stride) {
      let a = partial[lane];
      let b = partial[lane + stride];
      partial[lane] = select(a + b, max(a, b), takeMax);
    }
    workgroupBarrier();
  }
  let result = partial[0];
  workgroupBarrier(); // All lanes must finish reading before the next reduction.
  return result;
}
`;

function listenerReductions(device: GPUDevice) {
	const info = device.adapterInfo;
	const sg = info?.subgroupMinSize === 32 && info.subgroupMaxSize === 32;
	return {
		pre: sg ? WGSL_PRE : WORKGROUP_REDUCTIONS,
		lane: sg ? "subgroup_invocation_id" : "local_invocation_index",
		sum: (x: string) => sg ? `subgroupAdd(${x})` : `reduce32(lane, vec4f(${x}), false).x`,
		max: (x: string) => sg ? `subgroupMax(${x})` : `reduce32(lane, vec4f(${x}), true).x`,
		// Share barriers across all four GEMM rows.
		sums: sg ? `let s0 = subgroupAdd(a0);
  let s1 = subgroupAdd(a1);
  let s2 = subgroupAdd(a2);
  let s3 = subgroupAdd(a3);` : `let s = reduce32(lane, vec4f(a0, a1, a2, a3), false);
  let s0 = s.x;
  let s1 = s.y;
  let s2 = s.z;
  let s3 = s.w;`,
	};
}

type ListenerReductions = ReturnType<typeof listenerReductions>;

const MOONSHINE_SLIDING_WINDOWS: readonly (readonly [number, number])[] = [
	[16, 4],
	[16, 4],
	[16, 0],
	[16, 0],
	[16, 0],
	[16, 0],
	[16, 0],
	[16, 0],
	[16, 4],
	[16, 4],
];

const ENC_DIM = 620;
const ENC_HEADS = 8;
const ENC_HEAD_DIM = 64;
const ENC_QKV_DIM = ENC_HEADS * ENC_HEAD_DIM; // 512
const ENC_MLP_DIM = 2480;
const ENC_LAYERS = 10;

const MANIFOLD_IN = ENC_DIM * 4; // 2480
const MANIFOLD_D = 1024;
const MANIFOLD_HIDDEN = 2304;
const FLAG_BIAS = 1;
const FLAG_SILU = 2;
const FLAG_GELU = 4;
const FLAG_RESIDUAL = 8;

const gemmF16WGSL = (r: ListenerReductions) => `${r.pre}
struct Params {
  T: u32,
  inVec4: u32,
  outDim: u32,
  flags: u32,
};
@group(0) @binding(0) var<storage, read> X: array<vec4f>;
@group(0) @binding(1) var<storage, read> W: array<vec4h>;
@group(0) @binding(2) var<storage, read> Bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<uniform> P: Params;

fn gelu_exact(s: f32) -> f32 {
  let z = abs(s) * 0.7071067811865475;
  let r = 1.0 / (1.0 + 0.3275911 * z);
  let p = ((((1.061405429 * r - 1.453152027) * r + 1.421413741) * r - 0.284496736) * r + 0.254829592) * r;
  return 0.5 * s * (1.0 + sign(s) * (1.0 - p * exp(-z * z)));
}

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(${r.lane}) lane: u32) {
  let o = wid.x;
  let t0 = wid.y * 4u;
  if (o >= P.outDim || t0 >= P.T) { return; }
  let has1 = (t0 + 1u) < P.T;
  let has2 = (t0 + 2u) < P.T;
  let has3 = (t0 + 3u) < P.T;
  let wBase = o * P.inVec4;
  let xBase0 = t0 * P.inVec4;
  let xBase1 = select(xBase0, (t0 + 1u) * P.inVec4, has1);
  let xBase2 = select(xBase0, (t0 + 2u) * P.inVec4, has2);
  let xBase3 = select(xBase0, (t0 + 3u) * P.inVec4, has3);

  var a0 = 0.0;
  var a1 = 0.0;
  var a2 = 0.0;
  var a3 = 0.0;
  for (var k = lane; k < P.inVec4; k += 32u) {
    let wv = vec4f(W[wBase + k]);
    a0 += dot(wv, X[xBase0 + k]);
    if (has1) { a1 += dot(wv, X[xBase1 + k]); }
    if (has2) { a2 += dot(wv, X[xBase2 + k]); }
    if (has3) { a3 += dot(wv, X[xBase3 + k]); }
  }
  ${r.sums}

  if (lane == 0u) {
    let b = select(0.0, Bias[o], (P.flags & 1u) != 0u);
    let doSilu = (P.flags & 2u) != 0u;
    let doGelu = (P.flags & 4u) != 0u;
    let doRes = (P.flags & 8u) != 0u;

    var vals = array<f32, 4>(s0 + b, s1 + b, s2 + b, s3 + b);
    let count = min(4u, P.T - t0);
    for (var r = 0u; r < count; r++) {
      var v = vals[r];
      if (doSilu) { v = v / (1.0 + exp(-v)); }
      else if (doGelu) { v = gelu_exact(v); }
      let idx = (t0 + r) * P.outDim + o;
      if (doRes) { Y[idx] = Y[idx] + v; }
      else { Y[idx] = v; }
    }
  }
}
`;

const cmvnAsinhWGSL = (r: ListenerReductions) => `${r.pre}
struct Params {
  T: u32,
  frameLen: u32,
  kScale: f32,
  _pad: u32,
};
@group(0) @binding(0) var<storage, read> Wav: array<f32>;
@group(0) @binding(1) var<storage, read_write> Out: array<f32>;
@group(0) @binding(2) var<uniform> P: Params;

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(${r.lane}) lane: u32) {
  let t = wid.x;
  if (t >= P.T) { return; }
  let base = t * P.frameLen;
  var sum = 0.0;
  for (var i = lane; i < P.frameLen; i += 32u) {
    sum += Wav[base + i];
  }
  let mean = ${r.sum("sum")} / f32(P.frameLen);
  var sq = 0.0;
  for (var i = lane; i < P.frameLen; i += 32u) {
    let c = Wav[base + i] - mean;
    sq += c * c;
  }
  let invRms = inverseSqrt(${r.sum("sq")} / f32(P.frameLen) + 1e-6);
  for (var i = lane; i < P.frameLen; i += 32u) {
    let v = (Wav[base + i] - mean) * invRms * P.kScale;
    Out[base + i] = asinh(v);
  }
}
`;

const SHADER_IM2COL_CAUSAL_S2 = `${WGSL_PRE}
struct Params {
  T_in: u32,
  T_out: u32,
  Cin: u32,
  K: u32,
};
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read_write> Cols: array<f32>;
@group(0) @binding(2) var<uniform> P: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = gid.x;
  let tOut = gid.y;
  if (c >= P.Cin || tOut >= P.T_out) { return; }
  let leftPad = P.K - 1u;
  let outBase = (tOut * P.Cin + c) * P.K;
  let srcStart = tOut * 2u;
  for (var k = 0u; k < P.K; k++) {
    let pos = srcStart + k;
    var v = 0.0;
    if (pos >= leftPad) {
      let idx = pos - leftPad;
      if (idx < P.T_in) {
        v = X[idx * P.Cin + c];
      }
    }
    Cols[outBase + k] = v;
  }
}
`;

const layerNormWGSL = (r: ListenerReductions) => `${r.pre}
struct Params {
  T: u32,
  dim: u32,
  unitOffset: f32,
  hasBias: u32,
};
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> Gamma: array<f32>;
@group(0) @binding(2) var<storage, read> Beta: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<uniform> P: Params;

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(${r.lane}) lane: u32) {
  let t = wid.x;
  if (t >= P.T) { return; }
  let base = t * P.dim;
  var sum = 0.0;
  for (var i = lane; i < P.dim; i += 32u) {
    sum += X[base + i];
  }
  let mean = ${r.sum("sum")} / f32(P.dim);
  var sq = 0.0;
  for (var i = lane; i < P.dim; i += 32u) {
    let d = X[base + i] - mean;
    sq += d * d;
  }
  let inv = inverseSqrt(${r.sum("sq")} / f32(P.dim) + 1e-5);
  let useBias = P.hasBias != 0u;
  for (var i = lane; i < P.dim; i += 32u) {
    let n = (X[base + i] - mean) * inv;
    let b = select(0.0, Beta[i], useBias);
    Y[base + i] = n * (Gamma[i] + P.unitOffset) + b;
  }
}
`;

const slidingAttnWGSL = (r: ListenerReductions) => `${r.pre}
struct Params {
  T: u32,
  leftW: u32,
  rightW: u32,
  _pad: u32,
};
@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> K: array<f32>;
@group(0) @binding(2) var<storage, read> V: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;
@group(0) @binding(4) var<uniform> P: Params;

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(${r.lane}) lane: u32) {
  let head = wid.x;
  let qIdx = wid.y;
  if (head >= 8u || qIdx >= P.T) { return; }
  let qBase = qIdx * 512u + head * 64u;
  let q0 = Q[qBase + lane];
  let q1 = Q[qBase + lane + 32u];

  let kvStart = select(0u, qIdx + 1u - P.leftW, qIdx + 1u > P.leftW);
  let rSpan = select(0u, P.rightW - 1u, P.rightW > 0u);
  let kvEnd = min(P.T - 1u, qIdx + rSpan);

  var m = -1e30;
  var lSum = 0.0;
  var acc0 = 0.0;
  var acc1 = 0.0;
  for (var kv = kvStart; kv <= kvEnd; kv++) {
    let kvBase = kv * 512u + head * 64u;
    let score = ${r.sum("q0 * K[kvBase + lane] + q1 * K[kvBase + lane + 32u]")} * 0.125;
    let newM = max(m, score);
    let alpha = exp(m - newM);
    let p = exp(score - newM);
    lSum = lSum * alpha + p;
    acc0 = acc0 * alpha + p * V[kvBase + lane];
    acc1 = acc1 * alpha + p * V[kvBase + lane + 32u];
    m = newM;
  }
  let invL = 1.0 / max(lSum, 1e-20);
  Out[qBase + lane] = acc0 * invL;
  Out[qBase + lane + 32u] = acc1 * invL;
}
`;

const SHADER_DW_CONV5_CAUSAL = `${WGSL_PRE}
struct Params {
  T: u32,
  dim: u32,
  _p0: u32,
  _p1: u32,
};
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, read> Bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<uniform> P: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = gid.x;
  let t = gid.y;
  if (c >= P.dim || t >= P.T) { return; }
  let wBase = c * 5u;
  var acc = Bias[c];
  for (var j = 0u; j < 5u; j++) {
    // j=0 -> t-4 (oldest), j=4 -> t (newest)
    let lag = 4u - j;
    if (t >= lag) {
      acc += X[(t - lag) * P.dim + c] * W[wBase + j];
    }
  }
  Y[t * P.dim + c] = acc;
}
`;

const SHADER_SWIGLU_SPLIT = `${WGSL_PRE}
struct Params {
  T: u32,
  dim: u32,
  _p0: u32,
  _p1: u32,
};
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read_write> Y: array<f32>;
@group(0) @binding(2) var<uniform> P: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = gid.x;
  let t = gid.y;
  if (c >= P.dim || t >= P.T) { return; }
  let base = t * P.dim * 2u;
  let a = X[base + c];
  let b = X[base + P.dim + c];
  Y[t * P.dim + c] = a * (b / (1.0 + exp(-b)));
}
`;

const softmaxPadWGSL = (r: ListenerReductions) => `${r.pre}
struct Params {
  T: u32,
  vocab: u32,
  vocabPad: u32,
  invTau: f32,
};
@group(0) @binding(0) var<storage, read> Logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> Probs: array<f32>;
@group(0) @binding(2) var<uniform> P: Params;

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(${r.lane}) lane: u32) {
  let t = wid.x;
  if (t >= P.T) { return; }
  let inBase = t * P.vocab;
  let outBase = t * P.vocabPad;
  var mx = -1e30;
  for (var i = lane; i < P.vocab; i += 32u) {
    mx = max(mx, Logits[inBase + i] * P.invTau);
  }
  let rowMax = ${r.max("mx")};
  var sum = 0.0;
  for (var i = lane; i < P.vocab; i += 32u) {
    sum += exp(Logits[inBase + i] * P.invTau - rowMax);
  }
  let invSum = 1.0 / max(${r.sum("sum")}, 1e-20);
  for (var i = lane; i < P.vocab; i += 32u) {
    Probs[outBase + i] = exp(Logits[inBase + i] * P.invTau - rowMax) * invSum;
  }
  for (var i = P.vocab + lane; i < P.vocabPad; i += 32u) {
    Probs[outBase + i] = 0.0;
  }
}
`;

function f16ToF32Bits(h: number): number {
	const s = (h >>> 15) & 1;
	const e = (h >>> 10) & 0x1f;
	const f = h & 0x3ff;
	if (e === 0) {
		if (f === 0) return s ? -0 : 0;
		return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
	}
	if (e === 31) return f ? Number.NaN : s ? -Infinity : Infinity;
	return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

const _f32Buf = new ArrayBuffer(4);
const _f32View = new Float32Array(_f32Buf);
const _u32View = new Uint32Array(_f32Buf);

function f32ToF16Bits(val: number): number {
	_f32View[0] = val;
	const x = _u32View[0]!;
	const sign = (x >>> 16) & 0x8000;
	const exp = ((x >>> 23) & 0xff) - 127 + 15;
	let mant = x & 0x7fffff;
	if (exp <= 0) {
		if (exp < -10) return sign;
		mant = (mant | 0x800000) >>> (1 - exp);
		return sign | ((mant + 0x1000) >>> 13);
	}
	if (exp >= 31) return sign | 0x7c00;
	return sign | (exp << 10) | ((mant + 0x1000) >>> 13);
}

function readTensorAsF32(bytes: Uint8Array, entry: SafetensorsTensorEntry): Float32Array {
	const slice = bytes.subarray(entry.fileOffset, entry.fileOffset + entry.byteLength);
	if (entry.dtype === "F32") {
		const out = new Float32Array(entry.numel);
		new Uint8Array(out.buffer).set(slice);
		return out;
	}
	if (entry.dtype === "F16") {
		const u16 = new Uint16Array(slice.buffer, slice.byteOffset, entry.numel);
		const out = new Float32Array(entry.numel);
		for (let i = 0; i < entry.numel; i++) out[i] = f16ToF32Bits(u16[i]!);
		return out;
	}
	throw new Error(`Unsupported safetensors dtype ${entry.dtype} for ${entry.name}`);
}

function readTensorRawF16(bytes: Uint8Array, entry: SafetensorsTensorEntry): Uint8Array {
	if (entry.dtype === "F16") {
		return bytes.subarray(entry.fileOffset, entry.fileOffset + entry.byteLength);
	}
	if (entry.dtype === "F32") {
		const f32 = readTensorAsF32(bytes, entry);
		const u16 = new Uint16Array(f32.length);
		for (let i = 0; i < f32.length; i++) u16[i] = f32ToF16Bits(f32[i]!);
		return new Uint8Array(u16.buffer);
	}
	throw new Error(`Expected F16 or F32 tensor for ${entry.name}, got ${entry.dtype}`);
}

function align256(n: number): number {
	return (n + 255) & ~255;
}

class WeightBankBuilder {
	private chunks: Array<{ offset: number; data: Uint8Array }> = [];
	private cursor = 0;
	readonly slices = new Map<string, { offset: number; size: number }>();

	add(name: string, data: Uint8Array): { offset: number; size: number } {
		const offset = align256(this.cursor);
		// WebGPU storage buffer binding size must be a multiple of 4 (and >= 16 bytes for vec4 safety)
		const paddedSize = Math.max(16, (data.byteLength + 15) & ~15);
		this.chunks.push({ offset, data });
		this.cursor = offset + paddedSize;
		const info = { offset, size: paddedSize };
		this.slices.set(name, info);
		return info;
	}

	validateSize(device: GPUDevice) {
		if (align256(this.cursor) > device.limits.maxBufferSize) throw new RangeError("Weight bank exceeds device limits");
	}

	build(device: GPUDevice, label: string): GPUBuffer {
		const total = align256(this.cursor);
		const packed = new Uint8Array(total);
		for (const c of this.chunks) packed.set(c.data, c.offset);
		const buf = device.createBuffer({
			label,
			size: total,
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
		});
		device.queue.writeBuffer(buf, 0, packed);
		return buf;
	}
}

export interface MoonshineManifoldWebGpu {
	/** Run MoonshineStreamingEncoder on 16 kHz mono PCM (length multiple of 1280). Returns flat [T50 * 620] F32. */
	encodeMoonshine(wav16k: Float32Array): Promise<{ frames50hz: Float32Array; t50: number; ms: number }>;
	/** Run ManifoldLatentProjector on stacked 80 ms rows [T80 * 2480] F32. Returns flat [T80 * 2304] raw unnormalized F32. */
	projectManifold(stacked2480: Float32Array, t80: number): Promise<{ latents: Float32Array; t80: number; ms: number }>;
	/** End-to-end 16 kHz mono PCM (length multiple of 1280) -> [T80 * 2304] continuous raw unnormalized Inkling latents. */
	encodeAudioToLatents(wav16k: Float32Array): Promise<{ latents: Float32Array; t80: number; encMs: number; totalMs: number }>;
	/**
	 * Optional end-of-question input. Supply the complete observed prefix of 16 kHz
	 * PCM in 80 ms packets. The returned features have 3,506 values per packet,
	 * then two zeros. Latents match encodeAudioToLatents. Both arrays are owned
	 * by the caller. Call reset between callers or after cancelling an update.
	 */
	readonly endpoint?: {
		/** Compute the entire input independently, leaving the update cache unchanged. */
		observe(input: Float32Array): Promise<{ features: Float32Array; latents: Float32Array }>;
		/** Recompute the changed suffix including lookahead. Counts are 80 ms packets. */
		update(input: Float32Array): Promise<{
			features: Float32Array; latents: Float32Array; processed: number; reused: number;
		}>;
		reset(): void;
	};
	/** Destroy all owned GPU buffers. */
	dispose(): void;
}

/**
 * Resample 24 kHz mono PCM to 16 kHz mono PCM (exact 3:2 ratio) with gentle 5-tap anti-alias filtering
 * + optional 160 ms lead / 100 ms tail zero padding and 1280-sample (80 ms) alignment for v7-iq.
 */
export function prepare16kWaveformFrom24k(
	pcm24k: Float32Array,
	opts?: { leadMs?: number; tailMs?: number },
): Float32Array {
	const leadSamples = Math.round(16000 * ((opts?.leadMs ?? 160) / 1000));
	const tailSamples = Math.round(16000 * ((opts?.tailMs ?? 100) / 1000));
	const n24 = pcm24k.length;
	const n16 = Math.floor((n24 * 2) / 3);
	const rawTotal = leadSamples + n16 + tailSamples;
	const rem = rawTotal % 1280;
	const paddedTotal = rem === 0 ? rawTotal : rawTotal + (1280 - rem);
	const out = new Float32Array(paddedTotal);
	// Polyphase linear interpolation with light 3-tap pre-smoothing (0.25, 0.5, 0.25) to prevent >8 kHz aliasing
	for (let i = 0; i < n16; i++) {
		const pos = i * 1.5;
		const i0 = Math.floor(pos);
		const frac = pos - i0;
		const sA =
			0.25 * (pcm24k[Math.max(0, i0 - 1)] ?? 0) +
			0.5 * (pcm24k[i0] ?? 0) +
			0.25 * (pcm24k[Math.min(n24 - 1, i0 + 1)] ?? 0);
		const i1 = Math.min(n24 - 1, i0 + 1);
		const sB =
			0.25 * (pcm24k[Math.max(0, i1 - 1)] ?? 0) +
			0.5 * (pcm24k[i1] ?? 0) +
			0.25 * (pcm24k[Math.min(n24 - 1, i1 + 1)] ?? 0);
		out[leadSamples + i] = sA + (sB - sA) * frac;
	}
	return out;
}

export async function createMoonshineManifoldWebGpu(opts: {
	device: GPUDevice;
	encoderWeights: Uint8Array;
	manifoldWeights: Uint8Array;
	/** Raw unnormalized K × 2304 Float32 Inkling token embeddings (in config.sub_inkling_ids order, no blank row). */
	subEmbeddings: Float32Array;
	/** Maximum 80 ms packets supported per single-shot pass (default 140 = 11.2 s). */
	maxPackets80ms?: number;
	/** Also expose score features and incremental projections. Off by default. */
	endpoint?: boolean;
}): Promise<MoonshineManifoldWebGpu> {
	const { device, encoderWeights, manifoldWeights, subEmbeddings } = opts;
	if (!device.features.has("shader-f16") || !device.features.has("subgroups")) {
		throw new Error("MoonshineManifoldWebGpu requires WebGPU shader-f16 and subgroups");
	}
	const maxT80 = opts.maxPackets80ms ?? 140;
	const maxT50 = maxT80 * 4;
	const maxT100 = maxT80 * 8;
	const maxT200 = maxT80 * 16;

	// Parse both safetensors headers
	function parseSafetensorsBuffer(bytes: Uint8Array) {
		if (bytes.byteLength < 10) throw new RangeError("Truncated safetensors buffer");
		const dv = new DataView(bytes.buffer, bytes.byteOffset, 8);
		const lo = dv.getUint32(0, true);
		const hi = dv.getUint32(4, true);
		const hLen = hi * 0x100000000 + lo;
		if (8 + hLen > bytes.byteLength) throw new RangeError(`Safetensors header length ${hLen} exceeds file size ${bytes.byteLength}`);
		const jsonText = new TextDecoder("utf-8").decode(bytes.subarray(8, 8 + hLen));
		return parseSafetensorsHeader(jsonText, hLen, bytes.byteLength);
	}
	const encHdr = parseSafetensorsBuffer(encoderWeights);
	const manHdr = parseSafetensorsBuffer(manifoldWeights);

	const getEnc = (name: string): SafetensorsTensorEntry => {
		const t = encHdr.tensors.get(name) ?? encHdr.tensors.get(`model.encoder.${name}`);
		if (!t) throw new Error(`Missing Moonshine encoder tensor: ${name}`);
		return t;
	};
	const getMan = (name: string): SafetensorsTensorEntry => {
		const t = manHdr.tensors.get(name);
		if (!t) throw new Error(`Missing ManifoldLatentProjector tensor: ${name}`);
		return t;
	};

	// The first class is blank. The remaining classes follow sub_inkling_ids in config order.
	const lex = getMan("lex_head.weight").shape;
	const bias = getMan("lex_head.bias").shape;
	const blank = getMan("e_blank").shape;
	const vocab = lex[0] ?? 0;
	const pieces = vocab - 1;
	const stride = Math.ceil(vocab / 4) * 4;
	if (lex.length !== 2 || lex[1] !== MANIFOLD_D || pieces < 1 ||
		bias.length !== 1 || bias[0] !== vocab ||
		!(blank.length === 1 && blank[0] === MANIFOLD_HIDDEN ||
			blank.length === 2 && blank[0] === 1 && blank[1] === MANIFOLD_HIDDEN) ||
		subEmbeddings.length !== pieces * MANIFOLD_HIDDEN) {
		throw new RangeError("Inconsistent lexical head, bias and embedding rows");
	}
	const { maxStorageBufferBindingSize, maxComputeWorkgroupsPerDimension } = device.limits;
	if (!Number.isSafeInteger(maxT80) || maxT80 < 1 || Math.max(vocab, maxT200) > maxComputeWorkgroupsPerDimension ||
		2 * MANIFOLD_HIDDEN * stride > maxStorageBufferBindingSize ||
		Math.ceil(maxT80 * stride * 4 / 256) * 256 > maxStorageBufferBindingSize) {
		throw new RangeError("Lexical bank exceeds device limits");
	}

	const logK = readTensorAsF32(encoderWeights, getEnc("embedder.comp.log_k"))[0]!;
	const kScale = Math.exp(logK);
	const logTau = readTensorAsF32(manifoldWeights, getMan("log_tau"))[0]!;
	const tau = Math.min(4.0, Math.max(0.25, Math.exp(logTau)));
	const invTau = 1.0 / tau;

	// Pack encoder weights into Bank 0 and manifold + E_full_T weights into Bank 1
	const encBankBuilder = new WeightBankBuilder();
	const dummyZero = new Uint8Array(256);
	encBankBuilder.add("zero", dummyZero);
	encBankBuilder.add("embedder.linear.w", readTensorRawF16(encoderWeights, getEnc("embedder.linear.weight")));
	encBankBuilder.add("embedder.conv1.w", readTensorRawF16(encoderWeights, getEnc("embedder.conv1.weight")));
	encBankBuilder.add("embedder.conv1.b", new Uint8Array(readTensorAsF32(encoderWeights, getEnc("embedder.conv1.bias")).buffer));
	encBankBuilder.add("embedder.conv2.w", readTensorRawF16(encoderWeights, getEnc("embedder.conv2.weight")));
	encBankBuilder.add("embedder.conv2.b", new Uint8Array(readTensorAsF32(encoderWeights, getEnc("embedder.conv2.bias")).buffer));
	encBankBuilder.add("final_norm.g", new Uint8Array(readTensorAsF32(encoderWeights, getEnc("final_norm.gamma")).buffer));

	for (let l = 0; l < ENC_LAYERS; l++) {
		const p = `layers.${l}`;
		encBankBuilder.add(`${p}.in_ln`, new Uint8Array(readTensorAsF32(encoderWeights, getEnc(`${p}.input_layernorm.gamma`)).buffer));
		encBankBuilder.add(`${p}.q`, readTensorRawF16(encoderWeights, getEnc(`${p}.self_attn.q_proj.weight`)));
		encBankBuilder.add(`${p}.k`, readTensorRawF16(encoderWeights, getEnc(`${p}.self_attn.k_proj.weight`)));
		encBankBuilder.add(`${p}.v`, readTensorRawF16(encoderWeights, getEnc(`${p}.self_attn.v_proj.weight`)));
		encBankBuilder.add(`${p}.o`, readTensorRawF16(encoderWeights, getEnc(`${p}.self_attn.o_proj.weight`)));
		encBankBuilder.add(`${p}.post_ln`, new Uint8Array(readTensorAsF32(encoderWeights, getEnc(`${p}.post_attention_layernorm.gamma`)).buffer));
		encBankBuilder.add(`${p}.fc1.w`, readTensorRawF16(encoderWeights, getEnc(`${p}.mlp.fc1.weight`)));
		encBankBuilder.add(`${p}.fc1.b`, new Uint8Array(readTensorAsF32(encoderWeights, getEnc(`${p}.mlp.fc1.bias`)).buffer));
		encBankBuilder.add(`${p}.fc2.w`, readTensorRawF16(encoderWeights, getEnc(`${p}.mlp.fc2.weight`)));
		encBankBuilder.add(`${p}.fc2.b`, new Uint8Array(readTensorAsF32(encoderWeights, getEnc(`${p}.mlp.fc2.bias`)).buffer));
	}

	const manBankBuilder = new WeightBankBuilder();
	manBankBuilder.add("zero", dummyZero);
	const addManF32 = (key: string, name: string) =>
		manBankBuilder.add(key, new Uint8Array(readTensorAsF32(manifoldWeights, getMan(name)).buffer));
	const addManF16 = (key: string, name: string) =>
		manBankBuilder.add(key, readTensorRawF16(manifoldWeights, getMan(name)));

	addManF32("in_norm.w", "in_norm.weight");
	addManF32("in_norm.b", "in_norm.bias");
	addManF16("in_proj.w", "in_proj.weight");
	addManF32("in_proj.b", "in_proj.bias");
	for (let b = 0; b < 3; b++) {
		addManF32(`b${b}.norm.w`, `blocks.${b}.norm.weight`);
		addManF32(`b${b}.norm.b`, `blocks.${b}.norm.bias`);
		addManF32(`b${b}.dw.w`, `blocks.${b}.dw.weight`);
		addManF32(`b${b}.dw.b`, `blocks.${b}.dw.bias`);
		addManF16(`b${b}.pw1.w`, `blocks.${b}.pw1.weight`);
		addManF32(`b${b}.pw1.b`, `blocks.${b}.pw1.bias`);
		addManF16(`b${b}.pw2.w`, `blocks.${b}.pw2.weight`);
		addManF32(`b${b}.pw2.b`, `blocks.${b}.pw2.bias`);
	}
	addManF32("out_norm.w", "out_norm.weight");
	addManF32("out_norm.b", "out_norm.bias");
	addManF16("lex.w", "lex_head.weight");
	addManF32("lex.b", "lex_head.bias");
	addManF16("pro.w", "prosody_head.weight");
	addManF32("pro.b", "prosody_head.bias");

	// Transpose blank and token rows for a single F16 GEMM, zero padding to vec4 alignment.
	const eBlankF32 = readTensorAsF32(manifoldWeights, getMan("e_blank"));
	const eFullT = new Uint16Array(MANIFOLD_HIDDEN * stride);
	for (let j = 0; j < MANIFOLD_HIDDEN; j++) {
		const rowOff = j * stride;
		eFullT[rowOff] = f32ToF16Bits(eBlankF32[j]!);
		for (let k = 0; k < pieces; k++) {
			eFullT[rowOff + 1 + k] = f32ToF16Bits(subEmbeddings[k * MANIFOLD_HIDDEN + j]!);
		}
	}
	manBankBuilder.add("e_full_T", new Uint8Array(eFullT.buffer));

	const ownedBuffers: GPUBuffer[] = [];
	const mkBuf = (label: string, size: number, usage: GPUBufferUsageFlags) => {
		const b = device.createBuffer({ label, size: align256(Math.max(256, size)), usage });
		ownedBuffers.push(b);
		return b;
	};

	encBankBuilder.validateSize(device);
	manBankBuilder.validateSize(device);
	const encBank = encBankBuilder.build(device, "moonshine-enc-weights");
	ownedBuffers.push(encBank);
	const manBank = manBankBuilder.build(device, "manifold-proj-weights");
	ownedBuffers.push(manBank);

	const S = GPUBufferUsage.STORAGE;
	const CD = GPUBufferUsage.COPY_DST;
	const CS = GPUBufferUsage.COPY_SRC;
	const U = GPUBufferUsage.UNIFORM;

	// Reusable scratch buffers
	const bufWav = mkBuf("ms-wav", maxT200 * 80 * 4, S | CD);
	const bufCmvn = mkBuf("ms-cmvn", maxT200 * 80 * 4, S);
	const bufA = mkBuf("ms-bufA", maxT200 * ENC_DIM * 4, S | CD | CS); // up to 2240*620*4 = 5.5 MB
	const bufB = mkBuf("ms-bufB", maxT100 * (ENC_DIM * 2) * 4, S | CD | CS); // up to 1120*1240*4 = 5.5 MB
	const bufIm2Col = mkBuf("ms-im2col", Math.max(maxT100 * ENC_DIM * 5, maxT50 * ENC_DIM * 2 * 5) * 4, S); // ~13.9 MB
	const bufNorm = mkBuf("ms-norm", Math.max(maxT50 * ENC_DIM, maxT80 * MANIFOLD_IN) * 4, S);
	const bufQ = mkBuf("ms-q", maxT50 * ENC_QKV_DIM * 4, S);
	const bufK = mkBuf("ms-k", maxT50 * ENC_QKV_DIM * 4, S);
	const bufV = mkBuf("ms-v", maxT50 * ENC_QKV_DIM * 4, S);
	const bufAttn = mkBuf("ms-attn", maxT50 * ENC_QKV_DIM * 4, S);
	const bufMlp = mkBuf("ms-mlp", Math.max(maxT50 * ENC_MLP_DIM, maxT80 * MANIFOLD_D * 2) * 4, S);
	const bufManH = mkBuf("man-h", maxT80 * MANIFOLD_D * 4, opts.endpoint ? S | CS | CD : S);
	const bufManTmp = mkBuf("man-tmp", maxT80 * MANIFOLD_D * 4, S);
	const bufManLogits = mkBuf("man-logits", maxT80 * vocab * 4, S);
	const bufManProbs = mkBuf("man-probs", maxT80 * stride * 4, S);
	const bufManOut = mkBuf("man-out", maxT80 * MANIFOLD_HIDDEN * 4, S | CS);
	const bufReadEnc = mkBuf("ms-read-enc", maxT50 * ENC_DIM * 4, GPUBufferUsage.MAP_READ | CD);
	const bufReadLat = mkBuf("man-read-lat", maxT80 * MANIFOLD_HIDDEN * 4, GPUBufferUsage.MAP_READ | CD);

	// Uniform pool: each dispatch in one command encoder gets its own 256-byte uniform slot!
	const MAX_UNIFORMS = 160;
	const uniPool = mkBuf("ms-uniform-pool", MAX_UNIFORMS * 256, U | CD);
	const uniStaging = new ArrayBuffer(MAX_UNIFORMS * 256);
	const uniU32 = new Uint32Array(uniStaging);
	const uniF32 = new Float32Array(uniStaging);

	// Compile pipelines
	const reductions = listenerReductions(device);
	async function compilePipe(label: string, code: string): Promise<GPUComputePipeline> {
		const mod = device.createShaderModule({ label, code });
		const info = await mod.getCompilationInfo();
		const errs = info.messages.filter((m) => m.type === "error");
		if (errs.length) throw new Error(`${label} WGSL error: ${errs.map((e) => `L${e.lineNum}: ${e.message}`).join("; ")}`);
		return device.createComputePipelineAsync({ label, layout: "auto", compute: { module: mod, entryPoint: "main" } });
	}

	const [pGemm, pCmvn, pIm2Col, pLn, pAttn, pDw5, pSwiglu, pSoftmax] = await Promise.all([
		compilePipe("ms-gemm-f16", gemmF16WGSL(reductions)),
		compilePipe("ms-cmvn-asinh", cmvnAsinhWGSL(reductions)),
		compilePipe("ms-im2col-s2", SHADER_IM2COL_CAUSAL_S2),
		compilePipe("ms-layernorm", layerNormWGSL(reductions)),
		compilePipe("ms-sliding-attn", slidingAttnWGSL(reductions)),
		compilePipe("man-dwconv5", SHADER_DW_CONV5_CAUSAL),
		compilePipe("man-swiglu", SHADER_SWIGLU_SPLIT),
		compilePipe("man-softmax-pad", softmaxPadWGSL(reductions)),
	]);

	let disposed = false;
	let busy = false;

	// 2,480 stacked frames, 1,024 manifold values, blank probability, entropy, two zeros.
	const pEndpoint = opts.endpoint ? await compilePipe("ms-endpoint-input", reductions.pre + `
@group(0) @binding(0) var<storage, read> Stack: array<f32>;
@group(0) @binding(1) var<storage, read> H: array<f32>;
@group(0) @binding(2) var<storage, read> Probs: array<f32>;
@group(0) @binding(3) var<storage, read_write> Rows: array<f32>;
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) gid: vec3u, @builtin(${reductions.lane}) lane: u32) {
  let dest = gid.x * 3508u;
  let lex = gid.x * ${stride}u;
  for (var i = lane; i < 2480u; i += 32u) {
    Rows[dest + i] = Stack[gid.x * 2480u + i];
  }
  for (var i = lane; i < 1024u; i += 32u) {
    Rows[dest + 2480u + i] = H[gid.x * 1024u + i];
  }
  var e = 0.0;
  for (var i = lane; i < ${vocab}u; i += 32u) {
    let p = Probs[lex + i];
    e -= p * log(max(p, 1e-12));
  }
  let entropy = ${reductions.sum("e")};
  if (lane == 0u) {
    Rows[dest + 3504u] = Probs[lex];
    Rows[dest + 3505u] = entropy;
    Rows[dest + 3506u] = 0.0;
    Rows[dest + 3507u] = 0.0;
  }
}
`) : undefined;
	const endpointBG = pEndpoint && device.createBindGroup({
		layout: pEndpoint.getBindGroupLayout(0),
		entries: [bufB, bufNorm, bufManProbs, bufA].map((buffer, binding) => ({ binding, resource: { buffer } })),
	});
	const readEndpoint = pEndpoint && mkBuf("ms-read-endpoint", maxT80 * 3508 * 4, GPUBufferUsage.MAP_READ | CD);

	// 15 preceding 20 ms frames per attention layer. The causal manifold
	// kernels need four 80 ms packets. Input convolution fits in one.
	const left = 4;
	// The four noncausal layers can each read three future 20 ms frames.
	const right = 3;
	// Keep one more packet in case the resampler revises the last sample.
	const keep = left + right + 1;
	const bankBytes = keep * (ENC_LAYERS * MANIFOLD_IN + 3 * MANIFOLD_D) * 4;
	let bank: GPUBuffer | undefined;
	type HistoryWindow = {
		bank: GPUBuffer;
		// Packet coordinates. start is absolute, prefix and count are local.
		start: number;
		prefix: number;
		count: number;
		previousStart: number;
	};
	let history: {
		samples: Uint32Array;
		bankStart: number;
		features: Float32Array;
		latents: Float32Array;
	} | undefined;

	let epoch = 0;
	function resetEndpoint() {
		epoch++;
		history = undefined;
	}
	async function updateEndpoint(input: Float32Array) {
		if (disposed || busy) throw new Error("MoonshineManifoldWebGpu busy or disposed");
		if (!(input instanceof Float32Array) || !input.length || input.length % 1280 || input.length > maxT80 * 1280)
			throw new RangeError("Expected complete 80 ms packets");
		const wave = input.slice();
		if (!wave.every(Number.isFinite)) throw new RangeError("Nonfinite audio");
		const samples = new Uint32Array(wave.buffer);
		const end = samples.length / 1280;
		const ticket = ++epoch;
		const prev = history;
		let common = 0;
		if (prev) {
			const before = prev.samples;
			const limit = Math.min(before.length, samples.length);
			while (common < limit && samples[common] === before[common]) common++;
			if (common === before.length && common === samples.length)
				return { features: prev.features.slice(), latents: prev.latents.slice(), processed: 0, reused: end };
		}
		let stable = Math.max(0, Math.floor(common / 1280) - right);
		let start = Math.max(0, stable - left);
		if (!prev || start < prev.bankStart || start === 0) start = stable = 0;
		bank ??= mkBuf("ms-history", bankBytes, CS | CD);
		const count = end - start;
		const window = { bank, start, count, prefix: stable - start, previousStart: prev?.bankStart ?? 0 };
		// The next GPU submission replaces the old bank. On error no old
		// waveform may be associated with partially updated layer states.
		history = undefined;
		const fresh = await observe(wave.subarray(start * 1280), window);
		if (disposed || ticket !== epoch) throw new DOMException("Endpoint update cancelled", "AbortError");
		function assemble(before: Float32Array | undefined, after: Float32Array, width: number) {
			const out = new Float32Array(end * width);
			if (stable) out.set(before!.subarray(0, stable * width));
			out.set(after.subarray((stable - start) * width), stable * width);
			return out;
		}
		const latents = assemble(prev?.latents, fresh.latents, MANIFOLD_HIDDEN);
		const features = assemble(prev?.features, fresh.features, 3508);
		history = { samples, bankStart: Math.max(start, end - keep), features, latents };
		return { features: features.slice(), latents: latents.slice(), processed: count, reused: stable };
	}

	function makeDispatcher(historyWindow?: HistoryWindow) {
		let uIdx = 0;
		const ops: Array<{ pipe: GPUComputePipeline; bg: GPUBindGroup; gx: number; gy: number }> = [];

		// An earlier block's boundary rows may be wrong after cropping. Restore
		// the exact input to this block before any of its reads, then save its
		// most recent packets before in-place updates. One shared GPU bank.
		const borders = historyWindow && new Map<number, (enc: GPUCommandEncoder) => void>();
		let bankOffset = 0;
		function layerInput(src: GPUBuffer, width: number) {
			if (!historyWindow || !borders) return;
			const { bank, start, prefix, previousStart, count } = historyWindow;
			const offset = bankOffset;
			const bytes = width * 4;
			bankOffset += bytes * keep;
			const save = Math.min(keep, count);
			borders.set(ops.length, enc => {
				if (prefix) {
					enc.copyBufferToBuffer(bank, offset + (start - previousStart) * bytes, src, 0, prefix * bytes);
				}
				enc.copyBufferToBuffer(src, (count - save) * bytes, bank, offset, save * bytes);
			});
		}

		function allocUni(a: number, b: number, c: number, d: number, fMask = 0): { buffer: GPUBuffer; offset: number; size: number } {
			if (uIdx >= MAX_UNIFORMS) throw new Error("Uniform pool overflow");
			const base = uIdx * 64;
			if (fMask & 1) uniF32[base] = a; else uniU32[base] = a >>> 0;
			if (fMask & 2) uniF32[base + 1] = b; else uniU32[base + 1] = b >>> 0;
			if (fMask & 4) uniF32[base + 2] = c; else uniU32[base + 2] = c >>> 0;
			if (fMask & 8) uniF32[base + 3] = d; else uniU32[base + 3] = d >>> 0;
			const offset = uIdx * 256;
			uIdx++;
			return { buffer: uniPool, offset, size: 16 };
		}

		function sliceRes(bank: GPUBuffer, builder: WeightBankBuilder, key: string): GPUBufferBinding {
			const sl = builder.slices.get(key);
			if (!sl) throw new Error(`Missing weight slice ${key}`);
			return { buffer: bank, offset: sl.offset, size: sl.size };
		}

		function gemm(
			bank: GPUBuffer,
			builder: WeightBankBuilder,
			xBuf: GPUBuffer,
			wKey: string,
			bKey: string | null,
			yBuf: GPUBuffer,
			T: number,
			inDim: number,
			outDim: number,
			flags: number,
		) {
			const f = bKey ? flags | FLAG_BIAS : flags & ~FLAG_BIAS;
			const u = allocUni(T, inDim / 4, outDim, f);
			const bg = device.createBindGroup({
				layout: pGemm.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: xBuf } },
					{ binding: 1, resource: sliceRes(bank, builder, wKey) },
					{ binding: 2, resource: sliceRes(bank, builder, bKey ?? "zero") },
					{ binding: 3, resource: { buffer: yBuf } },
					{ binding: 4, resource: u },
				],
			});
			ops.push({ pipe: pGemm, bg, gx: outDim, gy: Math.ceil(T / 4) });
		}

		function ln(
			bank: GPUBuffer,
			builder: WeightBankBuilder,
			xBuf: GPUBuffer,
			gKey: string,
			bKey: string | null,
			yBuf: GPUBuffer,
			T: number,
			dim: number,
			unitOffset: number,
		) {
			const u = allocUni(T, dim, unitOffset, bKey ? 1 : 0, 4);
			const bg = device.createBindGroup({
				layout: pLn.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: xBuf } },
					{ binding: 1, resource: sliceRes(bank, builder, gKey) },
					{ binding: 2, resource: sliceRes(bank, builder, bKey ?? "zero") },
					{ binding: 3, resource: { buffer: yBuf } },
					{ binding: 4, resource: u },
				],
			});
			ops.push({ pipe: pLn, bg, gx: T, gy: 1 });
		}

		function recordMoonshine(t200: number) {
			const t100 = Math.floor((t200 - 1) / 2) + 1;
			const t50 = Math.floor((t100 - 1) / 2) + 1;

			// 1. FrameCMVN + Asinh
			{
				const u = allocUni(t200, 80, kScale, 0, 4);
				const bg = device.createBindGroup({
					layout: pCmvn.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: bufWav } },
						{ binding: 1, resource: { buffer: bufCmvn } },
						{ binding: 2, resource: u },
					],
				});
				ops.push({ pipe: pCmvn, bg, gx: t200, gy: 1 });
			}
			// 2. Linear(80 -> 620) + SiLU -> bufA [t200, 620]
			gemm(encBank, encBankBuilder, bufCmvn, "embedder.linear.w", null, bufA, t200, 80, ENC_DIM, FLAG_SILU);
			// 3. CausalConv1d(620 -> 1240, k=5, s=2) + SiLU -> bufB [t100, 1240]
			{
				const u = allocUni(t200, t100, ENC_DIM, 5);
				const bg = device.createBindGroup({
					layout: pIm2Col.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: bufA } },
						{ binding: 1, resource: { buffer: bufIm2Col } },
						{ binding: 2, resource: u },
					],
				});
				ops.push({ pipe: pIm2Col, bg, gx: Math.ceil(ENC_DIM / 64), gy: t100 });
			}
			gemm(encBank, encBankBuilder, bufIm2Col, "embedder.conv1.w", "embedder.conv1.b", bufB, t100, ENC_DIM * 5, ENC_DIM * 2, FLAG_SILU);
			// 4. CausalConv1d(1240 -> 620, k=5, s=2) -> bufA [t50, 620]
			{
				const u = allocUni(t100, t50, ENC_DIM * 2, 5);
				const bg = device.createBindGroup({
					layout: pIm2Col.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: bufB } },
						{ binding: 1, resource: { buffer: bufIm2Col } },
						{ binding: 2, resource: u },
					],
				});
				ops.push({ pipe: pIm2Col, bg, gx: Math.ceil((ENC_DIM * 2) / 64), gy: t50 });
			}
			gemm(encBank, encBankBuilder, bufIm2Col, "embedder.conv2.w", "embedder.conv2.b", bufA, t50, ENC_DIM * 2 * 5, ENC_DIM, 0);

			// 5. 10 Sliding-Window Transformer layers (state in bufA [t50, 620])
			for (let l = 0; l < ENC_LAYERS; l++) {
				const p = `layers.${l}`;
				layerInput(bufA, MANIFOLD_IN);
				const [lw, rw] = MOONSHINE_SLIDING_WINDOWS[l]!;
				ln(encBank, encBankBuilder, bufA, `${p}.in_ln`, null, bufNorm, t50, ENC_DIM, 1.0);
				gemm(encBank, encBankBuilder, bufNorm, `${p}.q`, null, bufQ, t50, ENC_DIM, ENC_QKV_DIM, 0);
				gemm(encBank, encBankBuilder, bufNorm, `${p}.k`, null, bufK, t50, ENC_DIM, ENC_QKV_DIM, 0);
				gemm(encBank, encBankBuilder, bufNorm, `${p}.v`, null, bufV, t50, ENC_DIM, ENC_QKV_DIM, 0);
				{
					const u = allocUni(t50, lw, rw, 0);
					const bg = device.createBindGroup({
						layout: pAttn.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: bufQ } },
							{ binding: 1, resource: { buffer: bufK } },
							{ binding: 2, resource: { buffer: bufV } },
							{ binding: 3, resource: { buffer: bufAttn } },
							{ binding: 4, resource: u },
						],
					});
					ops.push({ pipe: pAttn, bg, gx: ENC_HEADS, gy: t50 });
				}
				gemm(encBank, encBankBuilder, bufAttn, `${p}.o`, null, bufA, t50, ENC_QKV_DIM, ENC_DIM, FLAG_RESIDUAL);
				ln(encBank, encBankBuilder, bufA, `${p}.post_ln`, null, bufNorm, t50, ENC_DIM, 1.0);
				gemm(encBank, encBankBuilder, bufNorm, `${p}.fc1.w`, `${p}.fc1.b`, bufMlp, t50, ENC_DIM, ENC_MLP_DIM, FLAG_GELU);
				gemm(encBank, encBankBuilder, bufMlp, `${p}.fc2.w`, `${p}.fc2.b`, bufA, t50, ENC_MLP_DIM, ENC_DIM, FLAG_RESIDUAL);
			}
			// 6. final_norm -> bufB [t50, 620] (which is identical byte layout to [t80, 2480]!)
			ln(encBank, encBankBuilder, bufA, "final_norm.g", null, bufB, t50, ENC_DIM, 1.0);
			return t50;
		}

		function recordManifold(inBuf: GPUBuffer, t80: number) {
			// 1. in_norm (2480) -> in_proj (2480->1024) + GELU -> bufManH [t80, 1024]
			ln(manBank, manBankBuilder, inBuf, "in_norm.w", "in_norm.b", bufNorm, t80, MANIFOLD_IN, 0.0);
			gemm(manBank, manBankBuilder, bufNorm, "in_proj.w", "in_proj.b", bufManH, t80, MANIFOLD_IN, MANIFOLD_D, FLAG_GELU);

			// 2. 3x CausalResBlock
			for (let b = 0; b < 3; b++) {
				layerInput(bufManH, MANIFOLD_D);
				ln(manBank, manBankBuilder, bufManH, `b${b}.norm.w`, `b${b}.norm.b`, bufNorm, t80, MANIFOLD_D, 0.0);
				{
					const u = allocUni(t80, MANIFOLD_D, 0, 0);
					const bg = device.createBindGroup({
						layout: pDw5.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: bufNorm } },
							{ binding: 1, resource: sliceRes(manBank, manBankBuilder, `b${b}.dw.w`) },
							{ binding: 2, resource: sliceRes(manBank, manBankBuilder, `b${b}.dw.b`) },
							{ binding: 3, resource: { buffer: bufManTmp } },
							{ binding: 4, resource: u },
						],
					});
					ops.push({ pipe: pDw5, bg, gx: Math.ceil(MANIFOLD_D / 64), gy: t80 });
				}
				gemm(manBank, manBankBuilder, bufManTmp, `b${b}.pw1.w`, `b${b}.pw1.b`, bufMlp, t80, MANIFOLD_D, MANIFOLD_D * 2, 0);
				{
					const u = allocUni(t80, MANIFOLD_D, 0, 0);
					const bg = device.createBindGroup({
						layout: pSwiglu.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: bufMlp } },
							{ binding: 1, resource: { buffer: bufManTmp } },
							{ binding: 2, resource: u },
						],
					});
					ops.push({ pipe: pSwiglu, bg, gx: Math.ceil(MANIFOLD_D / 64), gy: t80 });
				}
				gemm(manBank, manBankBuilder, bufManTmp, `b${b}.pw2.w`, `b${b}.pw2.b`, bufManH, t80, MANIFOLD_D, MANIFOLD_D, FLAG_RESIDUAL);
			}

			// 3. out_norm -> lex_head -> softmax/tau -> prosody_head -> z_lex + z_pro -> bufManOut [t80, 2304]
			ln(manBank, manBankBuilder, bufManH, "out_norm.w", "out_norm.b", bufNorm, t80, MANIFOLD_D, 0.0);
			gemm(manBank, manBankBuilder, bufNorm, "lex.w", "lex.b", bufManLogits, t80, MANIFOLD_D, vocab, 0);
			{
				const u = allocUni(t80, vocab, stride, invTau, 8);
				const bg = device.createBindGroup({
					layout: pSoftmax.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: bufManLogits } },
						{ binding: 1, resource: { buffer: bufManProbs } },
						{ binding: 2, resource: u },
					],
				});
				ops.push({ pipe: pSoftmax, bg, gx: t80, gy: 1 });
			}
			// First write prosody_head(h) into bufManOut, then residual-add probs @ E_full!
			gemm(manBank, manBankBuilder, bufNorm, "pro.w", "pro.b", bufManOut, t80, MANIFOLD_D, MANIFOLD_HIDDEN, 0);
			gemm(manBank, manBankBuilder, bufManProbs, "e_full_T", null, bufManOut, t80, stride, MANIFOLD_HIDDEN, FLAG_RESIDUAL);
		}

		function recordEndpoint(n: number) {
			if (!pEndpoint || !endpointBG) throw new Error("Endpoint features disabled");
			ops.push({ pipe: pEndpoint, bg: endpointBG, gx: n, gy: 1 });
		}
		function dispatch() {
			device.queue.writeBuffer(uniPool, 0, uniStaging, 0, uIdx * 256);
			const enc = device.createCommandEncoder({ label: "moonshine-manifold" });
			if (historyWindow && (bankOffset !== bankBytes || borders?.size !== ENC_LAYERS + 3))
				throw new Error("Unexpected layer history size");
			let pass = enc.beginComputePass({ label: "moonshine-manifold-pass" });
			let index = 0;
			for (const op of ops) {
				const restore = borders?.get(index++);
				if (restore) {
					pass.end();
					restore(enc);
					pass = enc.beginComputePass({ label: "moonshine-continued" });
				}
				pass.setPipeline(op.pipe);
				pass.setBindGroup(0, op.bg);
				pass.dispatchWorkgroups(op.gx, op.gy, 1);
			}
			pass.end();
			return enc;
		}
		async function flushAndRead(srcBuf: GPUBuffer, dstRead: GPUBuffer, byteLen: number): Promise<Float32Array> {
			const enc = dispatch();
			enc.copyBufferToBuffer(srcBuf, 0, dstRead, 0, byteLen);
			device.queue.submit([enc.finish()]);
			await dstRead.mapAsync(GPUMapMode.READ, 0, byteLen);
			const out = new Float32Array(dstRead.getMappedRange(0, byteLen)).slice();
			dstRead.unmap();
			return out;
		}

		return { recordMoonshine, recordManifold, flushAndRead, recordEndpoint, dispatch };
	}

	async function encodeMoonshine(wav16k: Float32Array) {
		if (disposed || busy) throw new Error("MoonshineManifoldWebGpu busy or disposed");
		if (wav16k.length === 0 || wav16k.length % 1280 !== 0) {
			throw new RangeError(`Expected wav16k length to be a positive multiple of 1280, got ${wav16k.length}`);
		}
		const t80 = wav16k.length / 1280;
		if (t80 > maxT80) throw new RangeError(`Clip length ${t80} packets exceeds maxPackets80ms=${maxT80}`);
		busy = true;
		const tStart = performance.now();
		try {
			device.queue.writeBuffer(bufWav, 0, wav16k.buffer, wav16k.byteOffset, wav16k.byteLength);
			const d = makeDispatcher();
			const t50 = d.recordMoonshine(t80 * 16);
			const frames50hz = await d.flushAndRead(bufB, bufReadEnc, t50 * ENC_DIM * 4);
			return { frames50hz, t50, ms: Number((performance.now() - tStart).toFixed(2)) };
		} finally {
			busy = false;
		}
	}

	async function projectManifold(stacked2480: Float32Array, t80: number) {
		if (disposed || busy) throw new Error("MoonshineManifoldWebGpu busy or disposed");
		if (t80 < 1 || t80 > maxT80 || stacked2480.length !== t80 * MANIFOLD_IN) {
			throw new RangeError(`Invalid stacked2480 shape for t80=${t80}`);
		}
		busy = true;
		const tStart = performance.now();
		try {
			device.queue.writeBuffer(bufB, 0, stacked2480.buffer, stacked2480.byteOffset, stacked2480.byteLength);
			const d = makeDispatcher();
			d.recordManifold(bufB, t80);
			const latents = await d.flushAndRead(bufManOut, bufReadLat, t80 * MANIFOLD_HIDDEN * 4);
			return { latents, t80, ms: Number((performance.now() - tStart).toFixed(2)) };
		} finally {
			busy = false;
		}
	}

	async function encodeAudioToLatents(wav16k: Float32Array) {
		if (disposed || busy) throw new Error("MoonshineManifoldWebGpu busy or disposed");
		if (wav16k.length === 0 || wav16k.length % 1280 !== 0) {
			throw new RangeError(`Expected wav16k length to be a positive multiple of 1280, got ${wav16k.length}`);
		}
		const t80 = wav16k.length / 1280;
		if (t80 > maxT80) throw new RangeError(`Clip length ${t80} packets exceeds maxPackets80ms=${maxT80}`);
		busy = true;
		const tStart = performance.now();
		try {
			device.queue.writeBuffer(bufWav, 0, wav16k.buffer, wav16k.byteOffset, wav16k.byteLength);
			const d = makeDispatcher();
			d.recordMoonshine(t80 * 16);
			d.recordManifold(bufB, t80);
			const latents = await d.flushAndRead(bufManOut, bufReadLat, t80 * MANIFOLD_HIDDEN * 4);
			const totalMs = Number((performance.now() - tStart).toFixed(2));
			return { latents, t80, encMs: totalMs, totalMs };
		} finally {
			busy = false;
		}
	}

	async function observe(wav: Float32Array, historyWindow?: HistoryWindow) {
		if (!readEndpoint) throw new Error("Endpoint features disabled");
		if (!(wav instanceof Float32Array)) throw new TypeError("Expected Float32Array audio");
		if (disposed || busy) throw new Error("MoonshineManifoldWebGpu busy or disposed");
		const n = wav.length / 1280;
		if (!Number.isInteger(n) || n < 1 || n > maxT80 || !wav.every(Number.isFinite)) {
			throw new RangeError("Expected complete finite 80 ms packets");
		}
		busy = true;
		try {
			device.queue.writeBuffer(bufWav, 0, wav.buffer, wav.byteOffset, wav.byteLength);
			const d = makeDispatcher(historyWindow);
			d.recordMoonshine(n * 16);
			d.recordManifold(bufB, n);
			d.recordEndpoint(n);
			const enc = d.dispatch();
			const nZ = n * MANIFOLD_HIDDEN * 4, nF = n * 3508 * 4;
			enc.copyBufferToBuffer(bufManOut, 0, bufReadLat, 0, nZ);
			enc.copyBufferToBuffer(bufA, 0, readEndpoint, 0, nF);
			device.queue.submit([enc.finish()]);
			async function copy(buf: GPUBuffer, bytes: number) {
				await buf.mapAsync(GPUMapMode.READ, 0, bytes);
				try { return new Float32Array(buf.getMappedRange(0, bytes)).slice(); }
				finally { buf.unmap(); }
			}
			const latents = await copy(bufReadLat, nZ);
			const features = await copy(readEndpoint, nF);
			return { latents, features };
		} finally {
			busy = false;
		}
	}

	function dispose() {
		if (disposed) return;
		resetEndpoint();
		disposed = true;
		for (const b of ownedBuffers) b.destroy();
		ownedBuffers.length = 0;
	}

	const listener = { encodeMoonshine, projectManifold, encodeAudioToLatents, dispose };
	if (!opts.endpoint) return listener;
	return { ...listener, endpoint: { observe: input => observe(input), update: updateEndpoint, reset: resetEndpoint } };
}
