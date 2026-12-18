// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// TalkerV10-Duplex v7 WebGPU WGSL Streaming Runtime (ZERO Text Path, Arch v2 Seam C!).
// Consumes the exact same `pack_f2d5f84ca644` / `VH-107B` Q8-G32 bundles (`loadTalkerV10Q8Pack`)
// as `talker_v10_duplex_v7_q8_runtime.ts` (`art_13acee93e7`) with:
//   - Hard fail-closed zero-text-path verification BEFORE allocating or uploading a single GPU byte
//   - Pure WGSL 1.0 (ZERO optional WebGPU extensions: no `shader-f16`, no `subgroups` required!)
//   - Hybrid CPU/GPU split optimized for 8–16 GB Apple Silicon running 26B Inkling simultaneously:
//       * `CausalContextBridgeV7` stays in JS RAM (saves ~22 MiB VRAM; runs only ~3–5×/sec per Inkling token)
//       * ALL of 6L Split-Half RoPE Transformer + `eos_head` + 6-block AdaLN 1-step `LSDFlowHead` run
//         100% on WebGPU in ONE single compute pass + ONE `device.queue.submit()` (~1–2.5 ms / 80 ms row!)
//   - GPU-cached `125`-frame `speaker_prefix` KV snapshot -> `< 0.05 ms` O(1) FIFO-ordered `reset()`
//     with `updateAffectVectors(0.0)` and `0.0` `Object.is` bit-exact turn replay
//   - Zero steady-state GPU buffer / bind group / JS heap allocations after `create()`
//   - Zero-copy on-GPU handoff: exposes `readonly latentGpuBuffer` (`128 B`) + `encodeStepAudioFrame(encoder, z0)`
//     so `@sorrel`'s `K1040` `MimiV18WebGPU` decoder can append directly into the SAME `GPUCommandEncoder`!
//   - v1.2: Opt-in contiguous-prefix GPU acoustic replay (`maxAudioReplayFrames > 0`, `refreshAudio()`,
//     `refreshAudioBatch()`) per `@sorrel` `#31732` / `art_837d9eabd4` — zero extra bytes when disabled!

import {
	type LoadedTalkerV10Pack,
	type Q8Matrix,
	type TalkerV10PushHiddenOptions,
	V7_ACOUSTIC_DIM,
	V7_BRIDGE_DIM,
	V7_EVAL_TEMP_SCALE,
	V7_FFN_DIM,
	V7_FLOW_DEPTH,
	V7_HEAD_DIM,
	V7_INKLING_DIM,
	V7_LATENT_DIM,
	V7_MAX_KV,
	V7_MAX_SLOTS,
	V7_NUM_HEADS,
	V7_NUM_LAYERS,
	V7_PROTO_DIM,
	V7_STOP_ID,
	V7_TEMP,
} from "./talker_v10_duplex_v7_q8_runtime.ts";

// =============================================================================
// STRUCTURAL WEBGPU INTERFACES (ZERO EXTERNAL `@webgpu/types` DEP; 100% COMPATIBLE WITH DOM `GPUDevice`)
// =============================================================================
export interface V7GPUBuffer {
	readonly size: number;
	mapAsync(mode: number, offset?: number, size?: number): Promise<void>;
	getMappedRange(offset?: number, size?: number): ArrayBuffer;
	unmap(): void;
	destroy(): void;
}

export interface V7GPUShaderModule {}
export interface V7GPUBindGroupLayout {}
export interface V7GPUPipelineLayout {}
export interface V7GPUBindGroup {}
export interface V7GPUComputePipeline {}
export interface V7GPUCommandBuffer {}

export interface V7GPUComputePassEncoder {
	setPipeline(pipeline: V7GPUComputePipeline): void;
	setBindGroup(index: number, bindGroup: V7GPUBindGroup, dynamicOffsets?: Iterable<number>): void;
	dispatchWorkgroups(workgroupCountX: number, workgroupCountY?: number, workgroupCountZ?: number): void;
	end(): void;
}

export interface V7GPUCommandEncoder {
	beginComputePass(descriptor?: { label?: string }): V7GPUComputePassEncoder;
	copyBufferToBuffer(
		source: V7GPUBuffer,
		sourceOffset: number,
		destination: V7GPUBuffer,
		destinationOffset: number,
		size: number,
	): void;
	clearBuffer(buffer: V7GPUBuffer, offset?: number, size?: number): void;
	finish(descriptor?: { label?: string }): V7GPUCommandBuffer;
}

export interface V7GPUQueue {
	writeBuffer(
		buffer: V7GPUBuffer,
		bufferOffset: number,
		data: ArrayBufferView | ArrayBuffer,
		dataOffset?: number,
		size?: number,
	): void;
	submit(commandBuffers: Iterable<V7GPUCommandBuffer>): void;
	onSubmittedWorkDone?(): Promise<void>;
}

export interface V7GPUDevice {
	readonly queue: V7GPUQueue;
	readonly limits?: {
		readonly minUniformBufferOffsetAlignment?: number;
		readonly maxStorageBufferBindingSize?: number;
		readonly maxComputeWorkgroupStorageSize?: number;
	};
	createBuffer(descriptor: { label?: string; size: number; usage: number; mappedAtCreation?: boolean }): V7GPUBuffer;
	createShaderModule(descriptor: { label?: string; code: string }): V7GPUShaderModule;
	createBindGroupLayout(descriptor: {
		label?: string;
		entries: Iterable<{
			binding: number;
			visibility: number;
			buffer?: { type?: "uniform" | "storage" | "read-only-storage"; hasDynamicOffset?: boolean; minBindingSize?: number };
		}>;
	}): V7GPUBindGroupLayout;
	createPipelineLayout(descriptor: { label?: string; bindGroupLayouts: Iterable<V7GPUBindGroupLayout> }): V7GPUPipelineLayout;
	createBindGroup(descriptor: {
		label?: string;
		layout: V7GPUBindGroupLayout;
		entries: Iterable<{
			binding: number;
			resource: { buffer: V7GPUBuffer; offset?: number; size?: number };
		}>;
	}): V7GPUBindGroup;
	createComputePipeline(descriptor: {
		label?: string;
		layout: V7GPUPipelineLayout | "auto";
		compute: { module: V7GPUShaderModule; entryPoint?: string };
	}): V7GPUComputePipeline;
	createCommandEncoder(descriptor?: { label?: string }): V7GPUCommandEncoder;
}

// W3C WebGPU spec bitmasks (bit-exact with global `GPUBufferUsage`, `GPUShaderStage`, `GPUMapMode`)
export const GPU_USAGE_MAP_READ = 0x0001;
export const GPU_USAGE_COPY_SRC = 0x0004;
export const GPU_USAGE_COPY_DST = 0x0008;
export const GPU_USAGE_UNIFORM = 0x0040;
export const GPU_USAGE_STORAGE = 0x0080;
export const GPU_STAGE_COMPUTE = 0x0004;
export const GPU_MAP_READ = 0x0001;

const FORBIDDEN_TENSOR_SUBSTRINGS = ["embed_tokens", "text_embed", "lm_head", "tokenizer"];
const NONE_U32 = 0xffffffff;

// Unified activation buffer layout (in f32 elements, strictly disjoint per-dispatch input/output regions)
export const V7_ACT_LAYOUT = {
	X: 0, // 512
	NORM: 512, // 512
	Q: 1024, // 512  \
	K: 1536, // 512   } contiguous 1536-float QKV output!
	V: 2048, // 512  /
	ATTN: 2560, // 512
	FF1: 3072, // 2048
	CBASE: 5120, // 512
	CFLOW: 5632, // 512
	FLOW_CSILU: 6144, // 512
	FLOW_H: 6656, // 512
	FLOW_N: 7168, // 512
	FLOW_F1: 7680, // 512
	ADA3: 8192, // 1536 (shift[512], scale[512], gate[512]; reused as ADA2[1024] for final_adaln)
	VEL: 9728, // 32
	ZPREV: 9760, // 32
	Z0: 9792, // 32
	AFF_L0: 9824, // 512
	AFF_L1: 10336, // 512
	AFF_L2: 10848, // 512
	AFF_FLOW: 11360, // 512
	COND_STAGE: 11872, // 16 * 512 = 8192 (batch up to 16 cond/prefix vectors per submit)
	OUT_LAT_EOS: 20064, // 33 floats (latent[0..31] + eosLogit[32]), padded to 36
	TOTAL_FLOATS: 20100,
} as const;

export const V7_COND_STAGE_CAP = 16;
export const V7_MAX_AUDIO_REPLAY = 256;

// GEMV epilogue flags
export const GEMV_FLAG_GELU = 1;
export const GEMV_FLAG_SILU = 2;
export const GEMV_FLAG_ADD_RESIDUAL = 4;
export const GEMV_FLAG_GATED_RESIDUAL = 8;

// =============================================================================
// PURE WGSL 1.0 COMPUTE SHADERS (ZERO OPTIONAL EXTENSIONS)
// =============================================================================
export const V7_WGSL_SHADERS = {
	gemvQ8: /* wgsl */ `
struct GemvParams {
  rows: u32,
  cols: u32,
  qBase: u32,
  sBase: u32,
  xOff: u32,
  biasOff: u32,
  outOff: u32,
  gateOff: u32,
  flags: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
}

@group(0) @binding(0) var<uniform> p: GemvParams;
@group(0) @binding(1) var<storage, read> wQ8: array<u32>;
@group(0) @binding(2) var<storage, read> wScale: array<f32>;
@group(0) @binding(3) var<storage, read> wF32: array<f32>;
@group(0) @binding(4) var<storage, read_write> act: array<f32>;

var<workgroup> gemvRed: array<f32, 32>;

fn geluExact(x: f32) -> f32 {
  let z = x * 0.7071067811865475;
  let s = select(1.0, -1.0, z < 0.0);
  let ax = abs(z);
  let t = 1.0 / (1.0 + 0.3275911 * ax);
  let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  let y = 1.0 - poly * exp(-ax * ax);
  return 0.5 * x * (1.0 + s * y);
}

@compute @workgroup_size(32)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let row = wid.x;
  let tid = lid.x;
  if (row >= p.rows) { return; }

  let wordsPerRow = p.cols >> 2u;
  let groupsPerRow = p.cols >> 5u;
  let qRowBase = p.qBase + row * wordsPerRow;
  let sRowBase = p.sBase + row * groupsPerRow;

  var acc: f32 = 0.0;
  for (var wIdx = tid; wIdx < wordsPerRow; wIdx += 32u) {
    let g = wIdx >> 3u;
    let sc = wScale[sRowBase + g];
    let packed = wQ8[qRowBase + wIdx];
    let b0 = f32(bitcast<i32>(packed << 24u) >> 24u);
    let b1 = f32(bitcast<i32>(packed << 16u) >> 24u);
    let b2 = f32(bitcast<i32>(packed << 8u) >> 24u);
    let b3 = f32(bitcast<i32>(packed) >> 24u);
    let cBase = p.xOff + (wIdx << 2u);
    let dot4 = b0 * act[cBase] + b1 * act[cBase + 1u] + b2 * act[cBase + 2u] + b3 * act[cBase + 3u];
    acc += dot4 * sc;
  }

  gemvRed[tid] = acc;
  workgroupBarrier();
  if (tid < 16u) { gemvRed[tid] += gemvRed[tid + 16u]; } workgroupBarrier();
  if (tid < 8u)  { gemvRed[tid] += gemvRed[tid + 8u];  } workgroupBarrier();
  if (tid < 4u)  { gemvRed[tid] += gemvRed[tid + 4u];  } workgroupBarrier();
  if (tid < 2u)  { gemvRed[tid] += gemvRed[tid + 2u];  } workgroupBarrier();

  if (tid == 0u) {
    var val = gemvRed[0] + gemvRed[1];
    if (p.biasOff != 0xFFFFFFFFu) {
      val += wF32[p.biasOff + row];
    }
    if ((p.flags & 1u) != 0u) {
      val = geluExact(val);
    } else if ((p.flags & 2u) != 0u) {
      val = val / (1.0 + exp(-val));
    }
    let outIdx = p.outOff + row;
    if ((p.flags & 4u) != 0u) {
      act[outIdx] = act[outIdx] + val;
    } else if ((p.flags & 8u) != 0u) {
      act[outIdx] = act[outIdx] + act[p.gateOff + row] * val;
    } else {
      act[outIdx] = val;
    }
  }
}
`,

	layerNorm: /* wgsl */ `
struct LayerNormParams {
  inOff: u32,
  outOff: u32,
  wOff: u32,
  bOff: u32,
  preAddOff: u32,
  adaOff: u32,
  eps: f32,
  _p0: u32,
}

struct StepParams {
  pos: u32,
  curLen: u32,
  writeSlot: u32,
  kvHead: u32,
  isAudio: u32,
  stageIdx: u32,
  _p0: u32,
  _p1: u32,
}

@group(0) @binding(0) var<uniform> p: LayerNormParams;
@group(0) @binding(1) var<uniform> step: StepParams;
@group(0) @binding(2) var<storage, read> wF32: array<f32>;
@group(0) @binding(3) var<storage, read_write> act: array<f32>;

var<workgroup> lnRed: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  var localSum: f32 = 0.0;
  let doPreAdd = (p.preAddOff != 0xFFFFFFFFu) && (step.isAudio != 0u);
  for (var k = 0u; k < 8u; k++) {
    let idx = tid + k * 64u;
    var v = act[p.inOff + idx];
    if (doPreAdd) {
      v += act[p.preAddOff + idx];
      act[p.inOff + idx] = v;
    }
    localSum += v;
  }
  lnRed[tid] = localSum;
  workgroupBarrier();
  if (tid < 32u) { lnRed[tid] += lnRed[tid + 32u]; } workgroupBarrier();
  if (tid < 16u) { lnRed[tid] += lnRed[tid + 16u]; } workgroupBarrier();
  if (tid < 8u)  { lnRed[tid] += lnRed[tid + 8u];  } workgroupBarrier();
  if (tid < 4u)  { lnRed[tid] += lnRed[tid + 4u];  } workgroupBarrier();
  if (tid < 2u)  { lnRed[tid] += lnRed[tid + 2u];  } workgroupBarrier();
  let mean = (lnRed[0] + lnRed[1]) * (1.0 / 512.0);
  workgroupBarrier();

  var localVar: f32 = 0.0;
  for (var k = 0u; k < 8u; k++) {
    let idx = tid + k * 64u;
    let d = act[p.inOff + idx] - mean;
    localVar += d * d;
  }
  lnRed[tid] = localVar;
  workgroupBarrier();
  if (tid < 32u) { lnRed[tid] += lnRed[tid + 32u]; } workgroupBarrier();
  if (tid < 16u) { lnRed[tid] += lnRed[tid + 16u]; } workgroupBarrier();
  if (tid < 8u)  { lnRed[tid] += lnRed[tid + 8u];  } workgroupBarrier();
  if (tid < 4u)  { lnRed[tid] += lnRed[tid + 4u];  } workgroupBarrier();
  if (tid < 2u)  { lnRed[tid] += lnRed[tid + 2u];  } workgroupBarrier();
  let inv = inverseSqrt((lnRed[0] + lnRed[1]) * (1.0 / 512.0) + p.eps);

  let hasAffine = (p.wOff != 0xFFFFFFFFu);
  let hasAda = (p.adaOff != 0xFFFFFFFFu);
  for (var k = 0u; k < 8u; k++) {
    let idx = tid + k * 64u;
    var y = (act[p.inOff + idx] - mean) * inv;
    if (hasAffine) {
      y = y * wF32[p.wOff + idx] + wF32[p.bOff + idx];
    }
    if (hasAda) {
      let sh = act[p.adaOff + idx];
      let sc = act[p.adaOff + 512u + idx];
      y = y * (1.0 + sc) + sh;
    }
    act[p.outOff + idx] = y;
  }
}
`,

	ropeKvWrite: /* wgsl */ `
struct AttnParams {
  layerIdx: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
}

struct StepParams {
  pos: u32,
  curLen: u32,
  writeSlot: u32,
  kvHead: u32,
  isAudio: u32,
  stageIdx: u32,
  _p0: u32,
  _p1: u32,
}

@group(0) @binding(0) var<uniform> ap: AttnParams;
@group(0) @binding(1) var<uniform> step: StepParams;
@group(0) @binding(2) var<storage, read_write> act: array<f32>;
@group(0) @binding(3) var<storage, read_write> kvK: array<f32>;
@group(0) @binding(4) var<storage, read_write> kvV: array<f32>;

@compute @workgroup_size(32)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let h = wid.x;
  let i = lid.x;
  let hOff = h * 64u;
  let invFreq = pow(10000.0, -f32(2u * i) / 64.0);
  let ang = f32(step.pos) * invFreq;
  let c = cos(ang);
  let s = sin(ang);

  let qBase = ${V7_ACT_LAYOUT.Q}u + hOff;
  let q0 = act[qBase + i];
  let q1 = act[qBase + 32u + i];
  act[qBase + i] = q0 * c - q1 * s;
  act[qBase + 32u + i] = q1 * c + q0 * s;

  let kBase = ${V7_ACT_LAYOUT.K}u + hOff;
  let k0 = act[kBase + i];
  let k1 = act[kBase + 32u + i];
  let kvOff = (ap.layerIdx * ${V7_MAX_KV}u + step.writeSlot) * ${V7_ACOUSTIC_DIM}u + hOff;
  kvK[kvOff + i] = k0 * c - k1 * s;
  kvK[kvOff + 32u + i] = k1 * c + k0 * s;

  let vBase = ${V7_ACT_LAYOUT.V}u + hOff;
  kvV[kvOff + i] = act[vBase + i];
  kvV[kvOff + 32u + i] = act[vBase + 32u + i];
}
`,

	causalSdpa: /* wgsl */ `
struct AttnParams {
  layerIdx: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
}

struct StepParams {
  pos: u32,
  curLen: u32,
  writeSlot: u32,
  kvHead: u32,
  isAudio: u32,
  stageIdx: u32,
  _p0: u32,
  _p1: u32,
}

@group(0) @binding(0) var<uniform> ap: AttnParams;
@group(0) @binding(1) var<uniform> step: StepParams;
@group(0) @binding(2) var<storage, read_write> act: array<f32>;
@group(0) @binding(3) var<storage, read_write> kvK: array<f32>;
@group(0) @binding(4) var<storage, read_write> kvV: array<f32>;

var<workgroup> qSh: array<f32, 64>;
var<workgroup> scoreSh: array<f32, ${V7_MAX_KV}>;
var<workgroup> redSh: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let h = wid.x;
  let tid = lid.x;
  let hOff = h * 64u;
  let layerBase = ap.layerIdx * ${V7_MAX_KV * V7_ACOUSTIC_DIM}u;
  let curLen = step.curLen;
  let kvHead = step.kvHead;

  qSh[tid] = act[${V7_ACT_LAYOUT.Q}u + hOff + tid];
  workgroupBarrier();

  var localMax: f32 = -3.4028234e38;
  for (var t = tid; t < curLen; t += 64u) {
    let slot = (kvHead + t) & ${V7_MAX_KV - 1}u;
    let kBase = layerBase + slot * ${V7_ACOUSTIC_DIM}u + hOff;
    var dot: f32 = 0.0;
    for (var d = 0u; d < 64u; d++) {
      dot += qSh[d] * kvK[kBase + d];
    }
    let sc = dot * 0.125;
    scoreSh[t] = sc;
    localMax = max(localMax, sc);
  }

  redSh[tid] = localMax;
  workgroupBarrier();
  if (tid < 32u) { redSh[tid] = max(redSh[tid], redSh[tid + 32u]); } workgroupBarrier();
  if (tid < 16u) { redSh[tid] = max(redSh[tid], redSh[tid + 16u]); } workgroupBarrier();
  if (tid < 8u)  { redSh[tid] = max(redSh[tid], redSh[tid + 8u]);  } workgroupBarrier();
  if (tid < 4u)  { redSh[tid] = max(redSh[tid], redSh[tid + 4u]);  } workgroupBarrier();
  if (tid < 2u)  { redSh[tid] = max(redSh[tid], redSh[tid + 2u]);  } workgroupBarrier();
  let maxS = max(redSh[0], redSh[1]);
  workgroupBarrier();

  var localSum: f32 = 0.0;
  for (var t = tid; t < curLen; t += 64u) {
    let e = exp(scoreSh[t] - maxS);
    scoreSh[t] = e;
    localSum += e;
  }

  redSh[tid] = localSum;
  workgroupBarrier();
  if (tid < 32u) { redSh[tid] += redSh[tid + 32u]; } workgroupBarrier();
  if (tid < 16u) { redSh[tid] += redSh[tid + 16u]; } workgroupBarrier();
  if (tid < 8u)  { redSh[tid] += redSh[tid + 8u];  } workgroupBarrier();
  if (tid < 4u)  { redSh[tid] += redSh[tid + 4u];  } workgroupBarrier();
  if (tid < 2u)  { redSh[tid] += redSh[tid + 2u];  } workgroupBarrier();
  let invSum = 1.0 / (redSh[0] + redSh[1]);
  workgroupBarrier();

  var acc: f32 = 0.0;
  for (var tt = 0u; tt < curLen; tt++) {
    let slot = (kvHead + tt) & ${V7_MAX_KV - 1}u;
    let w = scoreSh[tt] * invSum;
    acc += w * kvV[layerBase + slot * ${V7_ACOUSTIC_DIM}u + hOff + tid];
  }
  act[${V7_ACT_LAYOUT.ATTN}u + hOff + tid] = acc;
}
`,

	copyCondToX: /* wgsl */ `
struct MiscParams {
  eosWOff: u32,
  eosBOff: u32,
  latMeanOff: u32,
  latStdOff: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
  _p3: u32,
}

struct StepParams {
  pos: u32,
  curLen: u32,
  writeSlot: u32,
  kvHead: u32,
  isAudio: u32,
  stageIdx: u32,
  _p0: u32,
  _p1: u32,
}

@group(0) @binding(0) var<uniform> mp: MiscParams;
@group(0) @binding(1) var<uniform> step: StepParams;
@group(0) @binding(2) var<storage, read> wF32: array<f32>;
@group(0) @binding(3) var<storage, read_write> act: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let srcBase = ${V7_ACT_LAYOUT.COND_STAGE}u + step.stageIdx * ${V7_ACOUSTIC_DIM}u;
  for (var k = 0u; k < 8u; k++) {
    let idx = tid + k * 64u;
    act[${V7_ACT_LAYOUT.X}u + idx] = act[srcBase + idx];
  }
}
`,

	eosAndFlowCond: /* wgsl */ `
struct MiscParams {
  eosWOff: u32,
  eosBOff: u32,
  latMeanOff: u32,
  latStdOff: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
  _p3: u32,
}

struct StepParams {
  pos: u32,
  curLen: u32,
  writeSlot: u32,
  kvHead: u32,
  isAudio: u32,
  stageIdx: u32,
  _p0: u32,
  _p1: u32,
}

@group(0) @binding(0) var<uniform> mp: MiscParams;
@group(0) @binding(1) var<uniform> step: StepParams;
@group(0) @binding(2) var<storage, read> wF32: array<f32>;
@group(0) @binding(3) var<storage, read_write> act: array<f32>;

var<workgroup> eosRed: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  var dot: f32 = 0.0;
  for (var k = 0u; k < 8u; k++) {
    let idx = tid + k * 64u;
    let cb = act[${V7_ACT_LAYOUT.CBASE}u + idx];
    dot += wF32[mp.eosWOff + idx] * cb;
    act[${V7_ACT_LAYOUT.CFLOW}u + idx] = cb + act[${V7_ACT_LAYOUT.AFF_FLOW}u + idx];
  }
  eosRed[tid] = dot;
  workgroupBarrier();
  if (tid < 32u) { eosRed[tid] += eosRed[tid + 32u]; } workgroupBarrier();
  if (tid < 16u) { eosRed[tid] += eosRed[tid + 16u]; } workgroupBarrier();
  if (tid < 8u)  { eosRed[tid] += eosRed[tid + 8u];  } workgroupBarrier();
  if (tid < 4u)  { eosRed[tid] += eosRed[tid + 4u];  } workgroupBarrier();
  if (tid < 2u)  { eosRed[tid] += eosRed[tid + 2u];  } workgroupBarrier();
  if (tid == 0u) {
    act[${V7_ACT_LAYOUT.OUT_LAT_EOS + V7_LATENT_DIM}u] = (eosRed[0] + eosRed[1]) + wF32[mp.eosBOff];
  }
}
`,

	finalizeLatent: /* wgsl */ `
struct MiscParams {
  eosWOff: u32,
  eosBOff: u32,
  latMeanOff: u32,
  latStdOff: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
  _p3: u32,
}

struct StepParams {
  pos: u32,
  curLen: u32,
  writeSlot: u32,
  kvHead: u32,
  isAudio: u32,
  stageIdx: u32,
  _p0: u32,
  _p1: u32,
}

@group(0) @binding(0) var<uniform> mp: MiscParams;
@group(0) @binding(1) var<uniform> step: StepParams;
@group(0) @binding(2) var<storage, read> wF32: array<f32>;
@group(0) @binding(3) var<storage, read_write> act: array<f32>;

@compute @workgroup_size(32)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let i = lid.x;
  let z1n = act[${V7_ACT_LAYOUT.Z0}u + i] + act[${V7_ACT_LAYOUT.VEL}u + i];
  act[${V7_ACT_LAYOUT.ZPREV}u + i] = z1n;
  act[${V7_ACT_LAYOUT.OUT_LAT_EOS}u + i] = z1n * wF32[mp.latStdOff + i] + wF32[mp.latMeanOff + i];
}
`,
} as const;

// =============================================================================
// CPU BRIDGE HELPER KERNELS (ZERO-ALLOC, BIT-IDENTICAL TO `art_13acee93e7`)
// =============================================================================
export type V7BridgeMatvecQ8 = (
	w: Q8Matrix,
	x: Float32Array,
	bias: Float32Array | undefined,
	out: Float32Array,
	add?: boolean,
) => void;

export interface TalkerV10WebGpuOptions {
	/** Optional exact-order Q8-G32 bridge accelerator (e.g. `@sorrel` K1046 `art_db94dcc258` 4-row SIMD WASM `multiply`). */
	readonly bridgeMatvecQ8?: V7BridgeMatvecQ8;
	/**
	 * Opt-in contiguous-prefix GPU acoustic replay horizon (e.g. `80` -> allocates `(80 + 1) * 32 * 4 = 10,368 B`
	 * on GPU and captures pre-step `ZPREV` inside `encodeStepAudioFrame()` with zero host copy).
	 * Defaults to `0` (disabled -> 0 extra GPU bytes, zero change for existing consumers).
	 */
	readonly maxAudioReplayFrames?: number;
}

/** Return the exact list of 10 Q8 bridge weight matrices consumed by `pushHiddenToken()` (for WASM SIMD pre-packing). */
export function getTalkerV10BridgeQ8Weights(pack: LoadedTalkerV10Pack): Q8Matrix[] {
	const names = [
		"bridge.in_h.weight",
		"bridge.in_dh.weight",
		"bridge.in_mh.weight",
		"bridge.res1_fc.weight",
		"bridge.res2_fc.weight",
		"bridge.prev_emb_proj.weight",
		"bridge.sum_emb_proj.weight",
		"bridge.slot_fc.weight",
		"bridge.proto_head.weight",
		"bridge.proto_out.weight",
	];
	return names.map((n) => {
		const m = pack.q8.get(n);
		if (!m) throw new Error(`Missing bridge q8 tensor: ${n}`);
		return m;
	});
}

export function matvecQ8Cpu(w: Q8Matrix, x: Float32Array, bias: Float32Array | undefined, out: Float32Array, add = false): void {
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
			for (let k = 0; k < step; k++) dot += q[flat + k]! * x[c + k]!;
			acc += dot * sc;
			flat += step;
			c += step;
		}
		out[r] = acc;
	}
}

function matvecF32Cpu(
	w: Float32Array,
	rows: number,
	cols: number,
	x: Float32Array,
	bias: Float32Array | undefined,
	out: Float32Array,
): void {
	for (let r = 0; r < rows; r++) {
		let acc = bias ? bias[r]! : 0.0;
		const off = r * cols;
		for (let c = 0; c < cols; c++) acc += w[off + c]! * x[c]!;
		out[r] = acc;
	}
}

function layerNormCpu(
	x: Float32Array,
	w: Float32Array,
	b: Float32Array,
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
	for (let i = 0; i < n; i++) out[i] = (x[i]! - mean) * inv * w[i]! + b[i]!;
}

function rmsNormCpu(x: Float32Array, w: Float32Array, eps: number, out: Float32Array): void {
	const n = x.length;
	let ss = 0.0;
	for (let i = 0; i < n; i++) ss += x[i]! * x[i]!;
	const inv = 1.0 / Math.sqrt(ss / n + eps);
	for (let i = 0; i < n; i++) out[i] = x[i]! * inv * w[i]!;
}

function l2NormCpu(src: Float32Array, dst: Float32Array, eps = 1e-6): void {
	let ss = 0.0;
	for (let i = 0; i < src.length; i++) ss += src[i]! * src[i]!;
	const inv = 1.0 / Math.max(Math.sqrt(ss), eps);
	for (let i = 0; i < src.length; i++) dst[i] = src[i]! * inv;
}

function geluCpu(x: number): number {
	const z = x * 0.7071067811865475;
	const sign = z < 0 ? -1 : 1;
	const ax = Math.abs(z);
	const t = 1.0 / (1.0 + 0.3275911 * ax);
	const y =
		1.0 -
		(((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t) *
			Math.exp(-ax * ax);
	return 0.5 * x * (1.0 + sign * y);
}

function siluCpu(x: number): number {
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

// =============================================================================
// PACKING & DESCRIPTOR TABLES
// =============================================================================
interface GemvDispatchSlot {
	readonly offset: number;
	readonly rows: number;
}

interface LayerGpuSlots {
	readonly norm1Offset: number;
	readonly qkv: GemvDispatchSlot;
	readonly attnOffset: number;
	readonly oProj: GemvDispatchSlot;
	readonly norm2Offset: number;
	readonly fc1: GemvDispatchSlot;
	readonly fc2: GemvDispatchSlot;
}

interface FlowBlockGpuSlots {
	readonly adalnProj: GemvDispatchSlot;
	readonly normAdaOffset: number;
	readonly fc1: GemvDispatchSlot;
	readonly fc2: GemvDispatchSlot;
}

export interface TalkerV10WebGpuMemoryStats {
	readonly wQ8Bytes: number;
	readonly wScaleBytes: number;
	readonly wF32Bytes: number;
	readonly kvCacheBytes: number;
	readonly prefixKvBytes: number;
	readonly scratchAndUniformBytes: number;
	readonly totalGpuBytes: number;
	readonly totalGpuMiB: number;
}

export class TalkerV10DuplexV7WebGPU {
	private readonly device: V7GPUDevice;
	private readonly pack: LoadedTalkerV10Pack;
	private readonly bridgeMatvecQ8: V7BridgeMatvecQ8;
	private readonly maxAudioReplayFrames: number;
	private readonly spkFrames: number;
	private readonly uAlign: number;
	private destroyed = false;

	/** Zero-copy output latent buffer (`128 B`, `Float32Array(32)`, `STORAGE | COPY_SRC`) for direct MimiV18WebGPU handoff! */
	public readonly latentGpuBuffer: V7GPUBuffer;
	/** Zero-copy output EOS logit buffer (`4 B`, `Float32Array(1)`, `STORAGE | COPY_SRC`). */
	public readonly eosGpuBuffer: V7GPUBuffer;
	public readonly memoryStats: TalkerV10WebGpuMemoryStats;

	// GPU weight / KV / scratch buffers (ALL pre-allocated ONCE at construction -> 0 dynamic allocs!)
	private readonly wQ8Buf: V7GPUBuffer;
	private readonly wScaleBuf: V7GPUBuffer;
	private readonly wF32Buf: V7GPUBuffer;
	private readonly actBuf: V7GPUBuffer;
	private readonly kvKBuf: V7GPUBuffer;
	private readonly kvVBuf: V7GPUBuffer;
	private readonly prefixKvKBuf: V7GPUBuffer;
	private readonly prefixKvVBuf: V7GPUBuffer;
	private readonly gemvParamsBuf: V7GPUBuffer;
	private readonly lnParamsBuf: V7GPUBuffer;
	private readonly attnParamsBuf: V7GPUBuffer;
	private readonly miscParamsBuf: V7GPUBuffer;
	private readonly stepUniformBuf: V7GPUBuffer;
	private readonly audioInputHistBuf: V7GPUBuffer | null;
	private readonly readbackBuf: V7GPUBuffer;
	private readonly eosReadbackBuf: V7GPUBuffer;

	// Pipelines & static bind groups (ZERO per-step bind group allocations!)
	private readonly pipeGemv: V7GPUComputePipeline;
	private readonly pipeLn: V7GPUComputePipeline;
	private readonly pipeRopeKv: V7GPUComputePipeline;
	private readonly pipeSdpa: V7GPUComputePipeline;
	private readonly pipeCopyCond: V7GPUComputePipeline;
	private readonly pipeEosFlow: V7GPUComputePipeline;
	private readonly pipeFinalize: V7GPUComputePipeline;
	private readonly bgGemv: V7GPUBindGroup;
	private readonly bgLn: V7GPUBindGroup;
	private readonly bgAttn: V7GPUBindGroup;
	private readonly bgMisc: V7GPUBindGroup;

	// Pre-baked uniform slot byte offsets
	private readonly slotLatIn: GemvDispatchSlot;
	private readonly layerSlots: readonly LayerGpuSlots[];
	private readonly slotOutNormOffset: number;
	private readonly slotCondProj: GemvDispatchSlot;
	private readonly slotInputProj: GemvDispatchSlot;
	private readonly flowSlots: readonly FlowBlockGpuSlots[];
	private readonly slotFinalAdaln: GemvDispatchSlot;
	private readonly slotFinalNormOffset: number;
	private readonly slotFinalProj: GemvDispatchSlot;

	// Persistent streaming state (matches `TalkerV10DuplexV7Q8Runtime` v1.1!)
	private readonly hPrev = new Float32Array(V7_INKLING_DIM);
	private readonly hSum = new Float64Array(V7_INKLING_DIM);
	private stepN = 0;
	private currentAffectA = 0.0;
	private lastRawAffectA = 0.0;
	private kvLen = 0;
	private kvHead = 0;
	private posOff = 0;
	private capturedAudioFrames = 0;
	private prefixOrderBroken = false;

	// Pre-allocated CPU bridge & upload scratch (0 B steady-state heap drift!)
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
	// Contiguous 4 x 512 = 2048 floats uploaded straight into `ACT_AFF_L0 .. ACT_AFF_FLOW`
	private readonly bufAffGpuUpload = new Float32Array(4 * V7_ACOUSTIC_DIM);
	private readonly bufAffLayers: readonly [Float32Array, Float32Array, Float32Array];
	private readonly bufAffFlow: Float32Array;
	private readonly bufStepUniformHost: Uint32Array;
	private readonly bufLatOut = new Float32Array(V7_LATENT_DIM);

	private constructor(device: V7GPUDevice, pack: LoadedTalkerV10Pack, opts?: TalkerV10WebGpuOptions) {
		// Fail-closed zero-text-path verification BEFORE allocating a single GPU byte!
		if (!pack.manifest.zero_text_path_verified) {
			throw new Error("TalkerV10DuplexV7WebGPU zero-text-path invariant failed: manifest not verified");
		}
		for (const t of pack.manifest.tensors) {
			for (const bad of FORBIDDEN_TENSOR_SUBSTRINGS) {
				if (t.name.includes(bad)) {
					throw new Error(`ZERO-TEXT-PATH VIOLATION in GPU pack tensor: ${t.name}`);
				}
			}
		}

		this.device = device;
		this.pack = pack;
		this.bridgeMatvecQ8 = opts?.bridgeMatvecQ8 ?? matvecQ8Cpu;
		this.spkFrames = pack.manifest.speaker_prefix_frames;
		const reqReplay = opts?.maxAudioReplayFrames ?? 0;
		if (
			!Number.isInteger(reqReplay) ||
			reqReplay < 0 ||
			reqReplay > V7_MAX_AUDIO_REPLAY ||
			this.spkFrames + reqReplay >= V7_MAX_KV
		) {
			throw new RangeError(
				`TalkerV10DuplexV7WebGPU: invalid maxAudioReplayFrames=${reqReplay} (must be integer in 0..${Math.min(V7_MAX_AUDIO_REPLAY, V7_MAX_KV - this.spkFrames - 1)})`,
			);
		}
		this.maxAudioReplayFrames = reqReplay;
		this.uAlign = Math.max(256, device.limits?.minUniformBufferOffsetAlignment ?? 256);

		this.bufAffLayers = [
			this.bufAffGpuUpload.subarray(0, V7_ACOUSTIC_DIM),
			this.bufAffGpuUpload.subarray(V7_ACOUSTIC_DIM, 2 * V7_ACOUSTIC_DIM),
			this.bufAffGpuUpload.subarray(2 * V7_ACOUSTIC_DIM, 3 * V7_ACOUSTIC_DIM),
		];
		this.bufAffFlow = this.bufAffGpuUpload.subarray(3 * V7_ACOUSTIC_DIM, 4 * V7_ACOUSTIC_DIM);
		this.bufStepUniformHost = new Uint32Array((V7_COND_STAGE_CAP * this.uAlign) >> 2);

		// 1. Pre-compute constant 1-step LSD time embedding `0.5 * (t_emb0(0.0) + t_emb1(1.0))` on CPU
		//    and fold it directly into `flow_head.cond_proj.bias`!
		const constStepTimeEmb = this.computeConstStepTimeEmbed();

		// 2. Pack ONLY the needed non-bridge Q8 matrices (fused QKV per layer!) + F32 vectors into contiguous GPU buffers
		const q8WordChunks: Uint32Array[] = [];
		const scaleChunks: Float32Array[] = [];
		let qWordCursor = 0;
		let sFloatCursor = 0;

		const packQ8Matrix = (mats: readonly Q8Matrix[]): { rows: number; cols: number; qBase: number; sBase: number } => {
			const cols = mats[0]!.cols;
			if (cols % 32 !== 0) {
				throw new Error(`TalkerV10DuplexV7WebGPU requires cols % 32 === 0, got cols=${cols}`);
			}
			const qBase = qWordCursor;
			const sBase = sFloatCursor;
			let totalRows = 0;
			for (const m of mats) {
				if (m.cols !== cols) throw new Error(`Stacked Q8 cols mismatch: ${m.cols} vs ${cols}`);
				if (m.groupSize !== 32) throw new Error(`Expected groupSize=32, got ${m.groupSize}`);
				const expectedBytes = m.rows * m.cols;
				const u8 = new Uint8Array(m.q.buffer, m.q.byteOffset, expectedBytes);
				const words = new Uint32Array(expectedBytes >> 2);
				for (let i = 0; i < words.length; i++) {
					const b = i << 2;
					words[i] = (u8[b]! | (u8[b + 1]! << 8) | (u8[b + 2]! << 16) | (u8[b + 3]! << 24)) >>> 0;
				}
				q8WordChunks.push(words);
				qWordCursor += words.length;
				scaleChunks.push(m.scales);
				sFloatCursor += m.scales.length;
				totalRows += m.rows;
			}
			return { rows: totalRows, cols, qBase, sBase };
		};

		const f32Chunks: Float32Array[] = [];
		let f32Cursor = 0;
		const packF32 = (arr: Float32Array): number => {
			const off = f32Cursor;
			f32Chunks.push(arr);
			f32Cursor += arr.length;
			return off;
		};
		const packOptF32 = (name: string): number => {
			const a = pack.f32.get(name);
			return a ? packF32(a) : NONE_U32;
		};

		const gemvDescriptors: number[][] = [];
		const addGemv = (
			mat: { rows: number; cols: number; qBase: number; sBase: number },
			xOff: number,
			biasOff: number,
			outOff: number,
			flags: number,
			gateOff = 0,
		): GemvDispatchSlot => {
			const idx = gemvDescriptors.length;
			gemvDescriptors.push([
				mat.rows,
				mat.cols,
				mat.qBase,
				mat.sBase,
				xOff,
				biasOff,
				outOff,
				gateOff,
				flags,
				0,
				0,
				0,
			]);
			return { offset: idx * this.uAlign, rows: mat.rows };
		};

		const lnDescriptors: { u32: number[]; eps: number }[] = [];
		const addLn = (
			inOff: number,
			outOff: number,
			wOff: number,
			bOff: number,
			preAddOff: number,
			adaOff: number,
			eps: number,
		): number => {
			const idx = lnDescriptors.length;
			lnDescriptors.push({ u32: [inOff, outOff, wOff, bOff, preAddOff, adaOff], eps });
			return idx * this.uAlign;
		};

		// Embed audio (`lat_in` + `condition_embeds`)
		const offCondEmb = packF32(this.getF32("condition_embeds"));
		this.slotLatIn = addGemv(
			packQ8Matrix([this.getQ8("lat_in.weight")]),
			V7_ACT_LAYOUT.ZPREV,
			offCondEmb,
			V7_ACT_LAYOUT.X,
			0,
		);

		// 6-layer Transformer
		const layerSlots: LayerGpuSlots[] = [];
		for (let li = 0; li < V7_NUM_LAYERS; li++) {
			const lp = `layers.${li}`;
			const preAdd =
				li === 3
					? V7_ACT_LAYOUT.AFF_L0
					: li === 4
						? V7_ACT_LAYOUT.AFF_L1
						: li === 5
							? V7_ACT_LAYOUT.AFF_L2
							: NONE_U32;
			const norm1Offset = addLn(
				V7_ACT_LAYOUT.X,
				V7_ACT_LAYOUT.NORM,
				packF32(this.getF32(`${lp}.norm1.weight`)),
				packF32(this.getF32(`${lp}.norm1.bias`)),
				preAdd,
				NONE_U32,
				1e-5,
			);
			const qkv = addGemv(
				packQ8Matrix([
					this.getQ8(`${lp}.q_proj.weight`),
					this.getQ8(`${lp}.k_proj.weight`),
					this.getQ8(`${lp}.v_proj.weight`),
				]),
				V7_ACT_LAYOUT.NORM,
				NONE_U32,
				V7_ACT_LAYOUT.Q,
				0,
			);
			const oProj = addGemv(
				packQ8Matrix([this.getQ8(`${lp}.o_proj.weight`)]),
				V7_ACT_LAYOUT.ATTN,
				NONE_U32,
				V7_ACT_LAYOUT.X,
				GEMV_FLAG_ADD_RESIDUAL,
			);
			const norm2Offset = addLn(
				V7_ACT_LAYOUT.X,
				V7_ACT_LAYOUT.NORM,
				packF32(this.getF32(`${lp}.norm2.weight`)),
				packF32(this.getF32(`${lp}.norm2.bias`)),
				NONE_U32,
				NONE_U32,
				1e-5,
			);
			const fc1 = addGemv(
				packQ8Matrix([this.getQ8(`${lp}.fc1.weight`)]),
				V7_ACT_LAYOUT.NORM,
				NONE_U32,
				V7_ACT_LAYOUT.FF1,
				GEMV_FLAG_GELU,
			);
			const fc2 = addGemv(
				packQ8Matrix([this.getQ8(`${lp}.fc2.weight`)]),
				V7_ACT_LAYOUT.FF1,
				NONE_U32,
				V7_ACT_LAYOUT.X,
				GEMV_FLAG_ADD_RESIDUAL,
			);
			layerSlots.push({
				norm1Offset,
				qkv,
				attnOffset: li * this.uAlign,
				oProj,
				norm2Offset,
				fc1,
				fc2,
			});
		}
		this.layerSlots = layerSlots;

		// out_norm + eos_head + lat_mean/lat_std
		this.slotOutNormOffset = addLn(
			V7_ACT_LAYOUT.X,
			V7_ACT_LAYOUT.CBASE,
			packF32(this.getF32("out_norm.weight")),
			packF32(this.getF32("out_norm.bias")),
			NONE_U32,
			NONE_U32,
			1e-5,
		);
		const offEosW = packF32(this.getF32("eos_head.weight"));
		const offEosB = packF32(this.getF32("eos_head.bias"));
		const offLatMean = packF32(this.getF32("lat_mean"));
		const offLatStd = packF32(this.getF32("lat_std"));

		// 1-step LSD FlowHead (pre-summed `cond_proj.bias + constStepTimeEmb`!)
		const condBiasPlusTime = new Float32Array(V7_ACOUSTIC_DIM);
		const origCondB = pack.f32.get("flow_head.cond_proj.bias");
		for (let i = 0; i < V7_ACOUSTIC_DIM; i++) {
			condBiasPlusTime[i] = (origCondB ? origCondB[i]! : 0.0) + constStepTimeEmb[i]!;
		}
		this.slotCondProj = addGemv(
			packQ8Matrix([this.getQ8("flow_head.cond_proj.weight")]),
			V7_ACT_LAYOUT.CFLOW,
			packF32(condBiasPlusTime),
			V7_ACT_LAYOUT.FLOW_CSILU,
			GEMV_FLAG_SILU,
		);
		this.slotInputProj = addGemv(
			packQ8Matrix([this.getQ8("flow_head.input_proj.weight")]),
			V7_ACT_LAYOUT.Z0,
			packOptF32("flow_head.input_proj.bias"),
			V7_ACT_LAYOUT.FLOW_H,
			0,
		);

		const flowSlots: FlowBlockGpuSlots[] = [];
		for (let bi = 0; bi < V7_FLOW_DEPTH; bi++) {
			const bp = `flow_head.layers.${bi}`;
			const adalnProj = addGemv(
				packQ8Matrix([this.getQ8(`${bp}.adaln_proj.weight`)]),
				V7_ACT_LAYOUT.FLOW_CSILU,
				packOptF32(`${bp}.adaln_proj.bias`),
				V7_ACT_LAYOUT.ADA3,
				0,
			);
			const normAdaOffset = addLn(
				V7_ACT_LAYOUT.FLOW_H,
				V7_ACT_LAYOUT.FLOW_N,
				packF32(this.getF32(`${bp}.norm.weight`)),
				packF32(this.getF32(`${bp}.norm.bias`)),
				NONE_U32,
				V7_ACT_LAYOUT.ADA3,
				1e-6,
			);
			const fc1 = addGemv(
				packQ8Matrix([this.getQ8(`${bp}.fc1.weight`)]),
				V7_ACT_LAYOUT.FLOW_N,
				packOptF32(`${bp}.fc1.bias`),
				V7_ACT_LAYOUT.FLOW_F1,
				GEMV_FLAG_SILU,
			);
			const fc2 = addGemv(
				packQ8Matrix([this.getQ8(`${bp}.fc2.weight`)]),
				V7_ACT_LAYOUT.FLOW_F1,
				packOptF32(`${bp}.fc2.bias`),
				V7_ACT_LAYOUT.FLOW_H,
				GEMV_FLAG_GATED_RESIDUAL,
				V7_ACT_LAYOUT.ADA3 + 2 * V7_ACOUSTIC_DIM,
			);
			flowSlots.push({ adalnProj, normAdaOffset, fc1, fc2 });
		}
		this.flowSlots = flowSlots;

		this.slotFinalAdaln = addGemv(
			packQ8Matrix([this.getQ8("flow_head.final_adaln.weight")]),
			V7_ACT_LAYOUT.FLOW_CSILU,
			packOptF32("flow_head.final_adaln.bias"),
			V7_ACT_LAYOUT.ADA3,
			0,
		);
		this.slotFinalNormOffset = addLn(
			V7_ACT_LAYOUT.FLOW_H,
			V7_ACT_LAYOUT.FLOW_N,
			NONE_U32,
			NONE_U32,
			NONE_U32,
			V7_ACT_LAYOUT.ADA3,
			1e-6,
		);
		this.slotFinalProj = addGemv(
			packQ8Matrix([this.getQ8("flow_head.final_proj.weight")]),
			V7_ACT_LAYOUT.FLOW_N,
			packOptF32("flow_head.final_proj.bias"),
			V7_ACT_LAYOUT.VEL,
			0,
		);

		// 3. Allocate & upload contiguous GPU weight, KV, scratch, and uniform buffers
		const wQ8Host = new Uint32Array(qWordCursor);
		let posQ = 0;
		for (const c of q8WordChunks) {
			wQ8Host.set(c, posQ);
			posQ += c.length;
		}
		const wScaleHost = new Float32Array(sFloatCursor);
		let posS = 0;
		for (const c of scaleChunks) {
			wScaleHost.set(c, posS);
			posS += c.length;
		}
		const wF32Host = new Float32Array(f32Cursor);
		let posF = 0;
		for (const c of f32Chunks) {
			wF32Host.set(c, posF);
			posF += c.length;
		}

		const wQ8Bytes = wQ8Host.byteLength;
		const wScaleBytes = wScaleHost.byteLength;
		const wF32Bytes = wF32Host.byteLength;
		this.wQ8Buf = device.createBuffer({ label: "v7_wQ8", size: wQ8Bytes, usage: GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST });
		this.wScaleBuf = device.createBuffer({ label: "v7_wScale", size: wScaleBytes, usage: GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST });
		this.wF32Buf = device.createBuffer({ label: "v7_wF32", size: wF32Bytes, usage: GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST });
		device.queue.writeBuffer(this.wQ8Buf, 0, wQ8Host);
		device.queue.writeBuffer(this.wScaleBuf, 0, wScaleHost);
		device.queue.writeBuffer(this.wF32Buf, 0, wF32Host);

		const actBytes = V7_ACT_LAYOUT.TOTAL_FLOATS * 4;
		this.actBuf = device.createBuffer({
			label: "v7_act",
			size: actBytes,
			usage: GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST | GPU_USAGE_COPY_SRC,
		});

		const kvLayerBytes = V7_MAX_KV * V7_ACOUSTIC_DIM * 4;
		const kvTotalBytes = V7_NUM_LAYERS * kvLayerBytes;
		const prefixTotalBytes = V7_NUM_LAYERS * this.spkFrames * V7_ACOUSTIC_DIM * 4;
		this.kvKBuf = device.createBuffer({
			label: "v7_kvK",
			size: kvTotalBytes,
			usage: GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST | GPU_USAGE_COPY_SRC,
		});
		this.kvVBuf = device.createBuffer({
			label: "v7_kvV",
			size: kvTotalBytes,
			usage: GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST | GPU_USAGE_COPY_SRC,
		});
		this.prefixKvKBuf = device.createBuffer({
			label: "v7_prefixKvK",
			size: prefixTotalBytes,
			usage: GPU_USAGE_COPY_DST | GPU_USAGE_COPY_SRC,
		});
		this.prefixKvVBuf = device.createBuffer({
			label: "v7_prefixKvV",
			size: prefixTotalBytes,
			usage: GPU_USAGE_COPY_DST | GPU_USAGE_COPY_SRC,
		});

		// Static dynamic-offset uniform tables
		const gemvParamsBytes = gemvDescriptors.length * this.uAlign;
		const gemvParamsHost = new Uint32Array(gemvParamsBytes >> 2);
		for (let i = 0; i < gemvDescriptors.length; i++) {
			const base = (i * this.uAlign) >> 2;
			const d = gemvDescriptors[i]!;
			for (let j = 0; j < 12; j++) gemvParamsHost[base + j] = d[j]! >>> 0;
		}
		this.gemvParamsBuf = device.createBuffer({
			label: "v7_gemvParams",
			size: gemvParamsBytes,
			usage: GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST,
		});
		device.queue.writeBuffer(this.gemvParamsBuf, 0, gemvParamsHost);

		const lnParamsBytes = lnDescriptors.length * this.uAlign;
		const lnParamsHost = new ArrayBuffer(lnParamsBytes);
		const lnDv = new DataView(lnParamsHost);
		for (let i = 0; i < lnDescriptors.length; i++) {
			const base = i * this.uAlign;
			const d = lnDescriptors[i]!;
			for (let j = 0; j < 6; j++) lnDv.setUint32(base + j * 4, d.u32[j]! >>> 0, true);
			lnDv.setFloat32(base + 24, d.eps, true);
			lnDv.setUint32(base + 28, 0, true);
		}
		this.lnParamsBuf = device.createBuffer({
			label: "v7_lnParams",
			size: lnParamsBytes,
			usage: GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST,
		});
		device.queue.writeBuffer(this.lnParamsBuf, 0, lnParamsHost);

		const attnParamsBytes = V7_NUM_LAYERS * this.uAlign;
		const attnParamsHost = new Uint32Array(attnParamsBytes >> 2);
		for (let li = 0; li < V7_NUM_LAYERS; li++) {
			attnParamsHost[(li * this.uAlign) >> 2] = li;
		}
		this.attnParamsBuf = device.createBuffer({
			label: "v7_attnParams",
			size: attnParamsBytes,
			usage: GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST,
		});
		device.queue.writeBuffer(this.attnParamsBuf, 0, attnParamsHost);

		const miscParamsHost = new Uint32Array([offEosW, offEosB, offLatMean, offLatStd, 0, 0, 0, 0]);
		this.miscParamsBuf = device.createBuffer({
			label: "v7_miscParams",
			size: 32,
			usage: GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST,
		});
		device.queue.writeBuffer(this.miscParamsBuf, 0, miscParamsHost);

		const stepUniformBytes = V7_COND_STAGE_CAP * this.uAlign;
		this.stepUniformBuf = device.createBuffer({
			label: "v7_stepUniforms",
			size: stepUniformBytes,
			usage: GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST,
		});

		const audioInputHistBytes = this.maxAudioReplayFrames > 0 ? (this.maxAudioReplayFrames + 1) * V7_LATENT_DIM * 4 : 0;
		this.audioInputHistBuf =
			audioInputHistBytes > 0
				? device.createBuffer({
						label: "v7_audioInputHist",
						size: audioInputHistBytes,
						usage: GPU_USAGE_COPY_DST | GPU_USAGE_COPY_SRC,
					})
				: null;

		this.latentGpuBuffer = device.createBuffer({
			label: "v7_latentOut",
			size: V7_LATENT_DIM * 4,
			usage: GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST | GPU_USAGE_COPY_SRC,
		});
		this.eosGpuBuffer = device.createBuffer({
			label: "v7_eosOut",
			size: 16,
			usage: GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST | GPU_USAGE_COPY_SRC,
		});
		this.readbackBuf = device.createBuffer({
			label: "v7_readbackLatEos",
			size: (V7_LATENT_DIM + 1) * 4,
			usage: GPU_USAGE_COPY_DST | GPU_USAGE_MAP_READ,
		});
		this.eosReadbackBuf = device.createBuffer({
			label: "v7_readbackEos",
			size: 4,
			usage: GPU_USAGE_COPY_DST | GPU_USAGE_MAP_READ,
		});

		const scratchAndUniformBytes =
			actBytes +
			gemvParamsBytes +
			lnParamsBytes +
			attnParamsBytes +
			32 +
			stepUniformBytes +
			audioInputHistBytes +
			128 +
			16 +
			132 +
			4;
		const totalGpuBytes =
			wQ8Bytes + wScaleBytes + wF32Bytes + 2 * kvTotalBytes + 2 * prefixTotalBytes + scratchAndUniformBytes;
		this.memoryStats = {
			wQ8Bytes,
			wScaleBytes,
			wF32Bytes,
			kvCacheBytes: 2 * kvTotalBytes,
			prefixKvBytes: 2 * prefixTotalBytes,
			scratchAndUniformBytes,
			totalGpuBytes,
			totalGpuMiB: totalGpuBytes / (1024 * 1024),
		};

		// 4. Create bind group layouts, bind groups, and compute pipelines ONCE
		const bglGemv = device.createBindGroupLayout({
			label: "v7_bgl_gemv",
			entries: [
				{ binding: 0, visibility: GPU_STAGE_COMPUTE, buffer: { type: "uniform", hasDynamicOffset: true, minBindingSize: 48 } },
				{ binding: 1, visibility: GPU_STAGE_COMPUTE, buffer: { type: "read-only-storage" } },
				{ binding: 2, visibility: GPU_STAGE_COMPUTE, buffer: { type: "read-only-storage" } },
				{ binding: 3, visibility: GPU_STAGE_COMPUTE, buffer: { type: "read-only-storage" } },
				{ binding: 4, visibility: GPU_STAGE_COMPUTE, buffer: { type: "storage" } },
			],
		});
		const bglLn = device.createBindGroupLayout({
			label: "v7_bgl_ln",
			entries: [
				{ binding: 0, visibility: GPU_STAGE_COMPUTE, buffer: { type: "uniform", hasDynamicOffset: true, minBindingSize: 32 } },
				{ binding: 1, visibility: GPU_STAGE_COMPUTE, buffer: { type: "uniform", hasDynamicOffset: true, minBindingSize: 32 } },
				{ binding: 2, visibility: GPU_STAGE_COMPUTE, buffer: { type: "read-only-storage" } },
				{ binding: 3, visibility: GPU_STAGE_COMPUTE, buffer: { type: "storage" } },
			],
		});
		const bglAttn = device.createBindGroupLayout({
			label: "v7_bgl_attn",
			entries: [
				{ binding: 0, visibility: GPU_STAGE_COMPUTE, buffer: { type: "uniform", hasDynamicOffset: true, minBindingSize: 16 } },
				{ binding: 1, visibility: GPU_STAGE_COMPUTE, buffer: { type: "uniform", hasDynamicOffset: true, minBindingSize: 32 } },
				{ binding: 2, visibility: GPU_STAGE_COMPUTE, buffer: { type: "storage" } },
				{ binding: 3, visibility: GPU_STAGE_COMPUTE, buffer: { type: "storage" } },
				{ binding: 4, visibility: GPU_STAGE_COMPUTE, buffer: { type: "storage" } },
			],
		});
		const bglMisc = device.createBindGroupLayout({
			label: "v7_bgl_misc",
			entries: [
				{ binding: 0, visibility: GPU_STAGE_COMPUTE, buffer: { type: "uniform", minBindingSize: 32 } },
				{ binding: 1, visibility: GPU_STAGE_COMPUTE, buffer: { type: "uniform", hasDynamicOffset: true, minBindingSize: 32 } },
				{ binding: 2, visibility: GPU_STAGE_COMPUTE, buffer: { type: "read-only-storage" } },
				{ binding: 3, visibility: GPU_STAGE_COMPUTE, buffer: { type: "storage" } },
			],
		});

		this.bgGemv = device.createBindGroup({
			label: "v7_bg_gemv",
			layout: bglGemv,
			entries: [
				{ binding: 0, resource: { buffer: this.gemvParamsBuf, offset: 0, size: 48 } },
				{ binding: 1, resource: { buffer: this.wQ8Buf } },
				{ binding: 2, resource: { buffer: this.wScaleBuf } },
				{ binding: 3, resource: { buffer: this.wF32Buf } },
				{ binding: 4, resource: { buffer: this.actBuf } },
			],
		});
		this.bgLn = device.createBindGroup({
			label: "v7_bg_ln",
			layout: bglLn,
			entries: [
				{ binding: 0, resource: { buffer: this.lnParamsBuf, offset: 0, size: 32 } },
				{ binding: 1, resource: { buffer: this.stepUniformBuf, offset: 0, size: 32 } },
				{ binding: 2, resource: { buffer: this.wF32Buf } },
				{ binding: 3, resource: { buffer: this.actBuf } },
			],
		});
		this.bgAttn = device.createBindGroup({
			label: "v7_bg_attn",
			layout: bglAttn,
			entries: [
				{ binding: 0, resource: { buffer: this.attnParamsBuf, offset: 0, size: 16 } },
				{ binding: 1, resource: { buffer: this.stepUniformBuf, offset: 0, size: 32 } },
				{ binding: 2, resource: { buffer: this.actBuf } },
				{ binding: 3, resource: { buffer: this.kvKBuf } },
				{ binding: 4, resource: { buffer: this.kvVBuf } },
			],
		});
		this.bgMisc = device.createBindGroup({
			label: "v7_bg_misc",
			layout: bglMisc,
			entries: [
				{ binding: 0, resource: { buffer: this.miscParamsBuf, offset: 0, size: 32 } },
				{ binding: 1, resource: { buffer: this.stepUniformBuf, offset: 0, size: 32 } },
				{ binding: 2, resource: { buffer: this.wF32Buf } },
				{ binding: 3, resource: { buffer: this.actBuf } },
			],
		});

		const plGemv = device.createPipelineLayout({ label: "v7_pl_gemv", bindGroupLayouts: [bglGemv] });
		const plLn = device.createPipelineLayout({ label: "v7_pl_ln", bindGroupLayouts: [bglLn] });
		const plAttn = device.createPipelineLayout({ label: "v7_pl_attn", bindGroupLayouts: [bglAttn] });
		const plMisc = device.createPipelineLayout({ label: "v7_pl_misc", bindGroupLayouts: [bglMisc] });

		this.pipeGemv = device.createComputePipeline({
			label: "v7_gemvQ8",
			layout: plGemv,
			compute: { module: device.createShaderModule({ label: "v7_sm_gemvQ8", code: V7_WGSL_SHADERS.gemvQ8 }), entryPoint: "main" },
		});
		this.pipeLn = device.createComputePipeline({
			label: "v7_layerNorm",
			layout: plLn,
			compute: { module: device.createShaderModule({ label: "v7_sm_layerNorm", code: V7_WGSL_SHADERS.layerNorm }), entryPoint: "main" },
		});
		this.pipeRopeKv = device.createComputePipeline({
			label: "v7_ropeKvWrite",
			layout: plAttn,
			compute: { module: device.createShaderModule({ label: "v7_sm_ropeKvWrite", code: V7_WGSL_SHADERS.ropeKvWrite }), entryPoint: "main" },
		});
		this.pipeSdpa = device.createComputePipeline({
			label: "v7_causalSdpa",
			layout: plAttn,
			compute: { module: device.createShaderModule({ label: "v7_sm_causalSdpa", code: V7_WGSL_SHADERS.causalSdpa }), entryPoint: "main" },
		});
		this.pipeCopyCond = device.createComputePipeline({
			label: "v7_copyCondToX",
			layout: plMisc,
			compute: { module: device.createShaderModule({ label: "v7_sm_copyCondToX", code: V7_WGSL_SHADERS.copyCondToX }), entryPoint: "main" },
		});
		this.pipeEosFlow = device.createComputePipeline({
			label: "v7_eosAndFlowCond",
			layout: plMisc,
			compute: { module: device.createShaderModule({ label: "v7_sm_eosAndFlowCond", code: V7_WGSL_SHADERS.eosAndFlowCond }), entryPoint: "main" },
		});
		this.pipeFinalize = device.createComputePipeline({
			label: "v7_finalizeLatent",
			layout: plMisc,
			compute: { module: device.createShaderModule({ label: "v7_sm_finalizeLatent", code: V7_WGSL_SHADERS.finalizeLatent }), entryPoint: "main" },
		});

		// 5. Precompute & snapshot the immutable 125-frame `speaker_prefix` KV on GPU ONCE, then reset!
		this.precomputeSpeakerPrefixKV();
		this.reset();
	}

	public static create(device: V7GPUDevice, pack: LoadedTalkerV10Pack, opts?: TalkerV10WebGpuOptions): TalkerV10DuplexV7WebGPU {
		return new TalkerV10DuplexV7WebGPU(device, pack, opts);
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

	private computeConstStepTimeEmbed(): Float32Array {
		const t0 = new Float32Array(V7_ACOUSTIC_DIM);
		const t1 = new Float32Array(V7_ACOUSTIC_DIM);
		const bufA = new Float32Array(256);
		const bufH = new Float32Array(V7_ACOUSTIC_DIM);
		const bufE = new Float32Array(V7_ACOUSTIC_DIM);
		const evalOne = (idx: 0 | 1, tVal: number, out: Float32Array) => {
			const p = `flow_head.timestep_embeddings.${idx}`;
			const freqs = this.getF32(`${p}.freqs`);
			const half = freqs.length;
			for (let i = 0; i < half; i++) {
				const ang = tVal * freqs[i]!;
				bufA[i] = Math.cos(ang);
				bufA[half + i] = Math.sin(ang);
			}
			matvecQ8Cpu(this.getQ8(`${p}.fc1.weight`), bufA, this.getOptF32(`${p}.fc1.bias`), bufH);
			for (let i = 0; i < V7_ACOUSTIC_DIM; i++) bufH[i] = siluCpu(bufH[i]!);
			matvecQ8Cpu(this.getQ8(`${p}.fc2.weight`), bufH, this.getOptF32(`${p}.fc2.bias`), bufE);
			rmsNormCpu(bufE, this.getF32(`${p}.norm.weight`), 1e-5, out);
		};
		evalOne(0, 0.0, t0);
		evalOne(1, 1.0, t1);
		const out = new Float32Array(V7_ACOUSTIC_DIM);
		for (let i = 0; i < V7_ACOUSTIC_DIM; i++) out[i] = 0.5 * (t0[i]! + t1[i]!);
		return out;
	}

	private writeStepSlot(
		slotIdx: number,
		pos: number,
		curLen: number,
		writeSlot: number,
		kvHead: number,
		isAudio: boolean,
		stageIdx: number,
	): void {
		const base = (slotIdx * this.uAlign) >> 2;
		this.bufStepUniformHost[base] = pos >>> 0;
		this.bufStepUniformHost[base + 1] = curLen >>> 0;
		this.bufStepUniformHost[base + 2] = writeSlot >>> 0;
		this.bufStepUniformHost[base + 3] = kvHead >>> 0;
		this.bufStepUniformHost[base + 4] = isAudio ? 1 : 0;
		this.bufStepUniformHost[base + 5] = stageIdx >>> 0;
		this.bufStepUniformHost[base + 6] = 0;
		this.bufStepUniformHost[base + 7] = 0;
	}

	private advanceKvCounters(): { pos: number; curLen: number; writeSlot: number; kvHead: number } {
		const pos = this.posOff;
		let writeSlot: number;
		let curLen: number;
		if (this.kvLen < V7_MAX_KV) {
			writeSlot = this.kvLen;
			this.kvLen += 1;
			curLen = this.kvLen;
		} else {
			// Circular ring-buffer overwrite of oldest slot -> O(1) exact chronological order `(kvHead + t) % 1024`!
			writeSlot = this.kvHead;
			this.kvHead = (this.kvHead + 1) & (V7_MAX_KV - 1);
			curLen = V7_MAX_KV;
		}
		this.posOff += 1;
		return { pos, curLen, writeSlot, kvHead: this.kvHead };
	}

	private encodeTransformerLayers(pass: V7GPUComputePassEncoder, stepOffset: number): void {
		for (let li = 0; li < V7_NUM_LAYERS; li++) {
			const ls = this.layerSlots[li]!;
			pass.setPipeline(this.pipeLn);
			pass.setBindGroup(0, this.bgLn, [ls.norm1Offset, stepOffset]);
			pass.dispatchWorkgroups(1);

			pass.setPipeline(this.pipeGemv);
			pass.setBindGroup(0, this.bgGemv, [ls.qkv.offset]);
			pass.dispatchWorkgroups(ls.qkv.rows);

			pass.setPipeline(this.pipeRopeKv);
			pass.setBindGroup(0, this.bgAttn, [ls.attnOffset, stepOffset]);
			pass.dispatchWorkgroups(V7_NUM_HEADS);

			pass.setPipeline(this.pipeSdpa);
			pass.setBindGroup(0, this.bgAttn, [ls.attnOffset, stepOffset]);
			pass.dispatchWorkgroups(V7_NUM_HEADS);

			pass.setPipeline(this.pipeGemv);
			pass.setBindGroup(0, this.bgGemv, [ls.oProj.offset]);
			pass.dispatchWorkgroups(ls.oProj.rows);

			pass.setPipeline(this.pipeLn);
			pass.setBindGroup(0, this.bgLn, [ls.norm2Offset, stepOffset]);
			pass.dispatchWorkgroups(1);

			pass.setPipeline(this.pipeGemv);
			pass.setBindGroup(0, this.bgGemv, [ls.fc1.offset]);
			pass.dispatchWorkgroups(ls.fc1.rows);

			pass.setPipeline(this.pipeGemv);
			pass.setBindGroup(0, this.bgGemv, [ls.fc2.offset]);
			pass.dispatchWorkgroups(ls.fc2.rows);
		}
	}

	private precomputeSpeakerPrefixKV(): void {
		this.kvLen = 0;
		this.kvHead = 0;
		this.posOff = 0;
		const spk = this.getF32("speaker_prefix");

		for (let start = 0; start < this.spkFrames; start += V7_COND_STAGE_CAP) {
			const count = Math.min(V7_COND_STAGE_CAP, this.spkFrames - start);
			this.device.queue.writeBuffer(
				this.actBuf,
				V7_ACT_LAYOUT.COND_STAGE * 4,
				spk,
				start * V7_ACOUSTIC_DIM,
				count * V7_ACOUSTIC_DIM,
			);
			for (let k = 0; k < count; k++) {
				const st = this.advanceKvCounters();
				this.writeStepSlot(k, st.pos, st.curLen, st.writeSlot, st.kvHead, false, k);
			}
			this.device.queue.writeBuffer(this.stepUniformBuf, 0, this.bufStepUniformHost, 0, (count * this.uAlign) >> 2);

			const enc = this.device.createCommandEncoder({ label: "v7_prefix_batch" });
			const pass = enc.beginComputePass({ label: "v7_prefix_pass" });
			for (let k = 0; k < count; k++) {
				const stepOff = k * this.uAlign;
				pass.setPipeline(this.pipeCopyCond);
				pass.setBindGroup(0, this.bgMisc, [stepOff]);
				pass.dispatchWorkgroups(1);
				this.encodeTransformerLayers(pass, stepOff);
			}
			pass.end();
			this.device.queue.submit([enc.finish()]);
		}

		// Snapshot immutable 125-frame prefix KV into `prefixKvKBuf` / `prefixKvVBuf`!
		const encSnap = this.device.createCommandEncoder({ label: "v7_prefix_snapshot" });
		const layerKvStride = V7_MAX_KV * V7_ACOUSTIC_DIM * 4;
		const layerPrefixBytes = this.spkFrames * V7_ACOUSTIC_DIM * 4;
		for (let li = 0; li < V7_NUM_LAYERS; li++) {
			encSnap.copyBufferToBuffer(this.kvKBuf, li * layerKvStride, this.prefixKvKBuf, li * layerPrefixBytes, layerPrefixBytes);
			encSnap.copyBufferToBuffer(this.kvVBuf, li * layerKvStride, this.prefixKvVBuf, li * layerPrefixBytes, layerPrefixBytes);
		}
		this.device.queue.submit([encSnap.finish()]);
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
		// Upload all 4 x 512 affect vectors (`8 KiB`) straight into GPU `ACT_AFF_L0..ACT_AFF_FLOW`!
		this.device.queue.writeBuffer(this.actBuf, V7_ACT_LAYOUT.AFF_L0 * 4, this.bufAffGpuUpload);
	}

	/** Wipe all streaming bridge state, affect deltas, and restore cached 125-frame GPU prefix KV in `< 0.05 ms` (0 allocs)! */
	public reset(): void {
		this.assertAlive();
		const prevKvLen = this.kvLen;
		const prevWrapped = this.kvHead !== 0;

		this.hPrev.fill(0);
		this.hSum.fill(0);
		this.stepN = 0;
		this.currentAffectA = 0.0;
		this.lastRawAffectA = 0.0;
		this.capturedAudioFrames = 0;
		this.prefixOrderBroken = false;
		this.updateAffectVectors(0.0);

		const bos = this.getF32("bos_latent");
		this.device.queue.writeBuffer(this.actBuf, V7_ACT_LAYOUT.ZPREV * 4, bos, 0, V7_LATENT_DIM);

		const enc = this.device.createCommandEncoder({ label: "v7_reset" });
		const layerKvStride = V7_MAX_KV * V7_ACOUSTIC_DIM * 4;
		const layerPrefixBytes = this.spkFrames * V7_ACOUSTIC_DIM * 4;
		const clearEndSlots = prevWrapped ? V7_MAX_KV : Math.max(prevKvLen, this.spkFrames);
		const clearTailBytes = (clearEndSlots - this.spkFrames) * V7_ACOUSTIC_DIM * 4;

		for (let li = 0; li < V7_NUM_LAYERS; li++) {
			enc.copyBufferToBuffer(this.prefixKvKBuf, li * layerPrefixBytes, this.kvKBuf, li * layerKvStride, layerPrefixBytes);
			enc.copyBufferToBuffer(this.prefixKvVBuf, li * layerPrefixBytes, this.kvVBuf, li * layerKvStride, layerPrefixBytes);
			if (clearTailBytes > 0) {
				enc.clearBuffer(this.kvKBuf, li * layerKvStride + layerPrefixBytes, clearTailBytes);
				enc.clearBuffer(this.kvVBuf, li * layerKvStride + layerPrefixBytes, clearTailBytes);
			}
		}
		if (this.audioInputHistBuf !== null) {
			enc.clearBuffer(this.audioInputHistBuf);
		}
		this.device.queue.submit([enc.finish()]);

		this.kvLen = this.spkFrames;
		this.kvHead = 0;
		this.posOff = this.spkFrames;
	}

	/** Feed one committed Inkling visit-48 hidden state `h` (Float32Array(2304)) into CPU bridge + batched GPU KV prefix! */
	public pushHiddenToken(
		h: Float32Array,
		opts?: TalkerV10PushHiddenOptions,
	): { emittedConds: number; affectA: number; rawAffectA: number } {
		this.assertAlive();
		if (this.audioInputHistBuf !== null && this.capturedAudioFrames > 0) {
			this.prefixOrderBroken = true;
		}
		return this.pushHiddenTokenInternal(h, opts);
	}

	/**
	 * Opt-in contiguous-prefix GPU replay after >= 1 committed acoustic frame (`maxAudioReplayFrames > 0`).
	 * Inserts `next` (when provided) at the contiguous end of the conditioning prefix and replays ONLY stored
	 * on-GPU pre-step `ZPREV` acoustic inputs through `lat_in` + the 6-layer transformer (never resampling
	 * flow noise or rewinding Mimi; zero host-copied latents). Calling with no `next` is an exact identity
	 * control that recomputes all prior acoustic transformer KV slots with zero prefix changes.
	 */
	public refreshAudio(
		next?: Float32Array,
		opts?: TalkerV10PushHiddenOptions,
	): { emittedConds: number; replayedFrames: number; affectA: number; rawAffectA: number } {
		const res = this.refreshAudioBatch(next === undefined ? [] : [next], opts);
		return {
			emittedConds: res.emittedConds,
			replayedFrames: res.replayedFrames,
			affectA: res.affectA,
			rawAffectA: res.rawAffectA,
		};
	}

	/**
	 * Batch variant of `refreshAudio()`: inserts ALL newly available committed Inkling hidden states into
	 * the contiguous conditioning prefix BEFORE performing ONE single GPU replay pass over prior acoustic frames.
	 * Refuses wrapped KV state, interleaved raw pushes, non-finite inputs, or overflow before mutating state.
	 */
	public refreshAudioBatch(
		states: readonly Float32Array[],
		opts?: TalkerV10PushHiddenOptions,
	): { tokensAdded: number; emittedConds: number; replayedFrames: number; affectA: number; rawAffectA: number } {
		this.assertAlive();
		if (this.audioInputHistBuf === null) {
			throw new Error("TalkerV10DuplexV7WebGPU: refreshAudio requires opt-in maxAudioReplayFrames > 0");
		}
		const n = this.capturedAudioFrames;
		if (n <= 0) {
			throw new Error("TalkerV10DuplexV7WebGPU: refreshAudio requires >= 1 committed audio frame");
		}
		if (this.prefixOrderBroken) {
			throw new Error(
				"TalkerV10DuplexV7WebGPU: cannot refreshAudio after raw pushHiddenToken() interleaved with audio; call reset()",
			);
		}
		const maxNewConds = states.length * (V7_MAX_SLOTS + 1);
		if (
			this.kvHead !== 0 ||
			this.posOff !== this.kvLen ||
			this.kvLen < this.spkFrames + n ||
			this.kvLen + maxNewConds > V7_MAX_KV
		) {
			throw new RangeError(
				`TalkerV10DuplexV7WebGPU: refreshAudio refused (kvLen=${this.kvLen}, kvHead=${this.kvHead}, posOff=${this.posOff}, n=${n}, maxNewConds=${maxNewConds})`,
			);
		}
		for (let s = 0; s < states.length; s++) {
			const h = states[s]!;
			if (h.length !== V7_INKLING_DIM) {
				throw new RangeError(`Expected Float32Array(${V7_INKLING_DIM}), got ${h.length}`);
			}
			for (let i = 0; i < V7_INKLING_DIM; i++) {
				if (!Number.isFinite(h[i]!)) {
					throw new RangeError(`TalkerV10DuplexV7WebGPU: non-finite value in refreshAudio state[${s}][${i}]`);
				}
			}
		}

		const priorKvLen = this.kvLen;
		const zprevByteOff = V7_ACT_LAYOUT.ZPREV * 4;
		const frameBytes = V7_LATENT_DIM * 4;

		// 1. Rewind ONLY the acoustic tail; speaker_prefix + prior conditioning KV stays untouched on GPU!
		this.kvLen -= n;
		this.posOff -= n;

		// 2. Insert all newly available committed hidden states at the contiguous end of the conditioning prefix.
		//    (`pushHiddenTokenInternal` never touches `actBuf[ZPREV]`, so upcoming `ZPREV` stays intact on GPU!)
		let totalAddedConds = 0;
		for (let s = 0; s < states.length; s++) {
			const r = this.pushHiddenTokenInternal(states[s]!, opts);
			totalAddedConds += r.emittedConds;
		}

		// 3. Replay all `n` stored pre-step acoustic inputs through `lat_in` + 6-layer transformer ONLY
		//    (chunked by `V7_COND_STAGE_CAP` = 16 so `stepUniformBuf` needs 0 extra bytes!).
		for (let base = 0; base < n; base += V7_COND_STAGE_CAP) {
			const size = Math.min(n - base, V7_COND_STAGE_CAP);
			const enc = this.device.createCommandEncoder({ label: "v7_refresh_audio_kv" });
			if (base === 0) {
				// Snapshot upcoming ZPREV into slot `n` strictly before overwriting `actBuf[ZPREV]`.
				enc.copyBufferToBuffer(this.actBuf, zprevByteOff, this.audioInputHistBuf, n * frameBytes, frameBytes);
			}
			for (let j = 0; j < size; j++) {
				const st = this.advanceKvCounters();
				this.writeStepSlot(j, st.pos, st.curLen, st.writeSlot, st.kvHead, true, 0);
				enc.copyBufferToBuffer(this.audioInputHistBuf, (base + j) * frameBytes, this.actBuf, zprevByteOff, frameBytes);
				const pass = enc.beginComputePass({ label: "v7_replay_audio_frame" });
				pass.setPipeline(this.pipeGemv);
				pass.setBindGroup(0, this.bgGemv, [this.slotLatIn.offset]);
				pass.dispatchWorkgroups(this.slotLatIn.rows);
				this.encodeTransformerLayers(pass, j * this.uAlign);
				pass.end();
			}
			if (base + size === n) {
				// Restore upcoming ZPREV after the final replayed acoustic frame.
				enc.copyBufferToBuffer(this.audioInputHistBuf, n * frameBytes, this.actBuf, zprevByteOff, frameBytes);
			}
			this.device.queue.writeBuffer(this.stepUniformBuf, 0, this.bufStepUniformHost, 0, (size * this.uAlign) >> 2);
			this.device.queue.submit([enc.finish()]);
		}

		if (this.kvLen !== priorKvLen + totalAddedConds || this.kvHead !== 0) {
			throw new Error(
				`TalkerV10DuplexV7WebGPU: internal refreshAudio length invariant violated (${this.kvLen} vs ${priorKvLen + totalAddedConds})`,
			);
		}
		return {
			tokensAdded: states.length,
			emittedConds: totalAddedConds,
			replayedFrames: n,
			affectA: this.currentAffectA,
			rawAffectA: this.lastRawAffectA,
		};
	}

	private pushHiddenTokenInternal(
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
		l2NormCpu(this.bufH, this.bufH);
		l2NormCpu(this.bufDH, this.bufDH);
		l2NormCpu(this.bufMH, this.bufMH);
		l2NormCpu(this.bufRM, this.bufRM);

		// 1. Causal affect coordinate a_t (+ optional Seam C spanMode/clamp/override)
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
		this.lastRawAffectA = rawA;
		this.updateAffectVectors(a);

		// 2. Factored ResMLP trunk (CPU or optional SIMD WASM bridgeMatvecQ8, zero alloc)
		const mv = this.bridgeMatvecQ8;
		const h2 = V7_BRIDGE_DIM >> 1;
		const h4 = V7_BRIDGE_DIM >> 2;
		mv(this.getQ8("bridge.in_h.weight"), this.bufH, this.getOptF32("bridge.in_h.bias"), this.bufZIn.subarray(0, h2));
		mv(this.getQ8("bridge.in_dh.weight"), this.bufDH, this.getOptF32("bridge.in_dh.bias"), this.bufZIn.subarray(h2, h2 + h4));
		mv(this.getQ8("bridge.in_mh.weight"), this.bufMH, this.getOptF32("bridge.in_mh.bias"), this.bufZIn.subarray(h2 + h4, V7_BRIDGE_DIM));
		layerNormCpu(this.bufZIn, this.getF32("bridge.in_ln.weight"), this.getF32("bridge.in_ln.bias"), 1e-5, this.bufZ);
		for (let i = 0; i < V7_BRIDGE_DIM; i++) this.bufZ[i] = geluCpu(this.bufZ[i]!);

		mv(this.getQ8("bridge.res1_fc.weight"), this.bufZ, this.getOptF32("bridge.res1_fc.bias"), this.bufZTmp);
		layerNormCpu(this.bufZTmp, this.getF32("bridge.res1_ln.weight"), this.getF32("bridge.res1_ln.bias"), 1e-5, this.bufZTmp);
		for (let i = 0; i < V7_BRIDGE_DIM; i++) this.bufZ[i] = this.bufZ[i]! + geluCpu(this.bufZTmp[i]!);

		mv(this.getQ8("bridge.res2_fc.weight"), this.bufZ, this.getOptF32("bridge.res2_fc.bias"), this.bufZTmp);
		layerNormCpu(this.bufZTmp, this.getF32("bridge.res2_ln.weight"), this.getF32("bridge.res2_ln.bias"), 1e-5, this.bufZTmp);
		for (let i = 0; i < V7_BRIDGE_DIM; i++) this.bufZ[i] = this.bufZ[i]! + geluCpu(this.bufZTmp[i]!);

		// 3. Space gate + Unified-STOP continuous slot chain (s = 0..3)
		matvecF32Cpu(this.getF32("bridge.space_gate.weight"), 2, V7_BRIDGE_DIM, this.bufZ, this.getOptF32("bridge.space_gate.bias"), this.bufSpLogits);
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
			const off = s * V7_BRIDGE_DIM;
			if (slotPosF32) {
				for (let i = 0; i < V7_BRIDGE_DIM; i++) this.bufU[i] = this.bufZ[i]! + slotPosF32[off + i]!;
			} else {
				const gs = slotPos.groupSize;
				for (let i = 0; i < V7_BRIDGE_DIM; i++) {
					const idx = off + i;
					this.bufU[i] = this.bufZ[i]! + slotPos.q[idx]! * slotPos.scales[(idx / gs) | 0]!;
				}
			}
			if (hasPrev) {
				mv(prevProj, this.bufPrevE, undefined, this.bufU, true);
				mv(sumProj, this.bufSumE, undefined, this.bufU, true);
			}
			mv(slotFc, this.bufU, slotFcB, this.bufSlotTmp);
			layerNormCpu(this.bufSlotTmp, slotLnW, slotLnB, 1e-5, this.bufSlotTmp);
			for (let i = 0; i < V7_BRIDGE_DIM; i++) this.bufSlotTmp[i] = this.bufU[i]! + geluCpu(this.bufSlotTmp[i]!);
			l2NormCpu(this.bufSlotTmp, this.bufSlotTmp);
			mv(protoHead, this.bufSlotTmp, protoHeadB, this.bufProtoLogits);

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

			mv(protoOut, this.bufProtoProbs, undefined, this.bufPrevE);
			const base = emitted * V7_ACOUSTIC_DIM;
			for (let d = 0; d < V7_ACOUSTIC_DIM; d++) {
				const ed = this.bufPrevE[d]!;
				this.bufSumE[d] = this.bufSumE[d]! + ed;
				this.bufSlotOut[base + d] = ed + this.bufAffBridge[d]!;
			}
			emitted += 1;
			hasPrev = true;
		}

		// 4. Push ALL emitted cond vectors into the GPU 6-layer KV prefix in ONE single submit!
		if (emitted > 0) {
			this.device.queue.writeBuffer(
				this.actBuf,
				V7_ACT_LAYOUT.COND_STAGE * 4,
				this.bufSlotOut,
				0,
				emitted * V7_ACOUSTIC_DIM,
			);
			for (let k = 0; k < emitted; k++) {
				const st = this.advanceKvCounters();
				this.writeStepSlot(k, st.pos, st.curLen, st.writeSlot, st.kvHead, false, k);
			}
			this.device.queue.writeBuffer(this.stepUniformBuf, 0, this.bufStepUniformHost, 0, (emitted * this.uAlign) >> 2);

			const enc = this.device.createCommandEncoder({ label: "v7_push_conds" });
			const pass = enc.beginComputePass({ label: "v7_push_conds_pass" });
			for (let k = 0; k < emitted; k++) {
				const stepOff = k * this.uAlign;
				pass.setPipeline(this.pipeCopyCond);
				pass.setBindGroup(0, this.bgMisc, [stepOff]);
				pass.dispatchWorkgroups(1);
				this.encodeTransformerLayers(pass, stepOff);
			}
			pass.end();
			this.device.queue.submit([enc.finish()]);
		}

		return { emittedConds: emitted, affectA: a, rawAffectA: rawA };
	}

	/**
	 * Encode ONE 80 ms audio frame into a caller-supplied `GPUCommandEncoder` (zero-copy handoff!).
	 * Populates `this.latentGpuBuffer` (`128 B`, `Float32Array(32)`) and `this.eosGpuBuffer` (`4 B`),
	 * allowing `@sorrel`'s `K1040` `MimiV18WebGPU` decoder to append into the EXACT SAME encoder!
	 * Note: call at most ONCE per `encoder` before `device.queue.submit([encoder.finish()])`.
	 */
	public encodeStepAudioFrame(encoder: V7GPUCommandEncoder, z0: Float32Array): void {
		this.assertAlive();
		if (this.stepN === 0) {
			throw new Error(
				"TalkerV10DuplexV7WebGPU: stepAudioFrame() forbidden before first committed pushHiddenToken() (stepN === 0)",
			);
		}
		if (z0.length !== V7_LATENT_DIM) {
			throw new RangeError(`Expected Float32Array(${V7_LATENT_DIM}) noise, got ${z0.length}`);
		}

		// When opt-in contiguous-prefix replay is enabled, capture pre-step `ZPREV` on GPU inside this SAME encoder!
		if (this.audioInputHistBuf !== null) {
			if (this.capturedAudioFrames >= this.maxAudioReplayFrames) {
				throw new RangeError(
					`TalkerV10DuplexV7WebGPU: audio replay horizon exceeded (${this.capturedAudioFrames} >= ${this.maxAudioReplayFrames})`,
				);
			}
			const frameBytes = V7_LATENT_DIM * 4;
			encoder.copyBufferToBuffer(
				this.actBuf,
				V7_ACT_LAYOUT.ZPREV * 4,
				this.audioInputHistBuf,
				this.capturedAudioFrames * frameBytes,
				frameBytes,
			);
			this.capturedAudioFrames += 1;
		}

		const st = this.advanceKvCounters();
		this.writeStepSlot(0, st.pos, st.curLen, st.writeSlot, st.kvHead, true, 0);
		this.device.queue.writeBuffer(this.actBuf, V7_ACT_LAYOUT.Z0 * 4, z0, 0, V7_LATENT_DIM);
		this.device.queue.writeBuffer(this.stepUniformBuf, 0, this.bufStepUniformHost, 0, 8);

		const pass = encoder.beginComputePass({ label: "v7_step_audio_frame" });

		// 1. embed_audio(z_prev_norm) = lat_in(z_prev_norm) + condition_embeds -> ACT_X
		pass.setPipeline(this.pipeGemv);
		pass.setBindGroup(0, this.bgGemv, [this.slotLatIn.offset]);
		pass.dispatchWorkgroups(this.slotLatIn.rows);

		// 2. 6-layer Split-Half RoPE Causal Transformer (affect applied on layers 3..5!)
		this.encodeTransformerLayers(pass, 0);

		// 3. out_norm -> ACT_CBASE
		pass.setPipeline(this.pipeLn);
		pass.setBindGroup(0, this.bgLn, [this.slotOutNormOffset, 0]);
		pass.dispatchWorkgroups(1);

		// 4. eos_head (STRICTLY BEFORE flow_mod!) + c_flow = c_base + aff_flow
		pass.setPipeline(this.pipeEosFlow);
		pass.setBindGroup(0, this.bgMisc, [0]);
		pass.dispatchWorkgroups(1);

		// 5. 1-step LSD FlowHead: cond_proj (+ constStepTimeEmb + SiLU) & input_proj(z0)
		pass.setPipeline(this.pipeGemv);
		pass.setBindGroup(0, this.bgGemv, [this.slotCondProj.offset]);
		pass.dispatchWorkgroups(this.slotCondProj.rows);

		pass.setBindGroup(0, this.bgGemv, [this.slotInputProj.offset]);
		pass.dispatchWorkgroups(this.slotInputProj.rows);

		// 6. 6 AdaLN Flow blocks
		for (let bi = 0; bi < V7_FLOW_DEPTH; bi++) {
			const fs = this.flowSlots[bi]!;
			pass.setPipeline(this.pipeGemv);
			pass.setBindGroup(0, this.bgGemv, [fs.adalnProj.offset]);
			pass.dispatchWorkgroups(fs.adalnProj.rows);

			pass.setPipeline(this.pipeLn);
			pass.setBindGroup(0, this.bgLn, [fs.normAdaOffset, 0]);
			pass.dispatchWorkgroups(1);

			pass.setPipeline(this.pipeGemv);
			pass.setBindGroup(0, this.bgGemv, [fs.fc1.offset]);
			pass.dispatchWorkgroups(fs.fc1.rows);

			pass.setBindGroup(0, this.bgGemv, [fs.fc2.offset]);
			pass.dispatchWorkgroups(fs.fc2.rows);
		}

		// 7. Final AdaLN + final_proj + z1n/latentOut update
		pass.setPipeline(this.pipeGemv);
		pass.setBindGroup(0, this.bgGemv, [this.slotFinalAdaln.offset]);
		pass.dispatchWorkgroups(this.slotFinalAdaln.rows);

		pass.setPipeline(this.pipeLn);
		pass.setBindGroup(0, this.bgLn, [this.slotFinalNormOffset, 0]);
		pass.dispatchWorkgroups(1);

		pass.setPipeline(this.pipeGemv);
		pass.setBindGroup(0, this.bgGemv, [this.slotFinalProj.offset]);
		pass.dispatchWorkgroups(this.slotFinalProj.rows);

		pass.setPipeline(this.pipeFinalize);
		pass.setBindGroup(0, this.bgMisc, [0]);
		pass.dispatchWorkgroups(1);

		pass.end();

		// Zero-copy publication into dedicated `latentGpuBuffer` (128 B) & `eosGpuBuffer` (4 B)
		encoder.copyBufferToBuffer(this.actBuf, V7_ACT_LAYOUT.OUT_LAT_EOS * 4, this.latentGpuBuffer, 0, V7_LATENT_DIM * 4);
		encoder.copyBufferToBuffer(this.actBuf, (V7_ACT_LAYOUT.OUT_LAT_EOS + V7_LATENT_DIM) * 4, this.eosGpuBuffer, 0, 4);
	}

	/** Generate one 80 ms audio latent frame on WebGPU and read back `latent` (`Float32Array(32)`) + `eosLogit`! */
	public async stepAudioFrame(z0: Float32Array): Promise<{ latent: Float32Array; eosLogit: number }> {
		const enc = this.device.createCommandEncoder({ label: "v7_step_audio_submit" });
		this.encodeStepAudioFrame(enc, z0);
		enc.copyBufferToBuffer(this.actBuf, V7_ACT_LAYOUT.OUT_LAT_EOS * 4, this.readbackBuf, 0, (V7_LATENT_DIM + 1) * 4);
		this.device.queue.submit([enc.finish()]);

		await this.readbackBuf.mapAsync(GPU_MAP_READ);
		const mapped = new Float32Array(this.readbackBuf.getMappedRange());
		this.bufLatOut.set(mapped.subarray(0, V7_LATENT_DIM));
		const eosLogit = mapped[V7_LATENT_DIM]!;
		this.readbackBuf.unmap();
		return { latent: this.bufLatOut, eosLogit };
	}

	/** Read ONLY the `4 B` EOS logit after an external `encodeStepAudioFrame` + Mimi submit (zero latent readback!). */
	public async readLastEosLogit(): Promise<number> {
		this.assertAlive();
		const enc = this.device.createCommandEncoder({ label: "v7_read_eos" });
		enc.copyBufferToBuffer(this.eosGpuBuffer, 0, this.eosReadbackBuf, 0, 4);
		this.device.queue.submit([enc.finish()]);
		await this.eosReadbackBuf.mapAsync(GPU_MAP_READ);
		const val = new Float32Array(this.eosReadbackBuf.getMappedRange())[0]!;
		this.eosReadbackBuf.unmap();
		return val;
	}

	public getStateSnapshot(): {
		stepN: number;
		kvLen: number;
		kvHead: number;
		posOff: number;
		affectA: number;
		capturedAudioFrames: number;
	} {
		return {
			stepN: this.stepN,
			kvLen: this.kvLen,
			kvHead: this.kvHead,
			posOff: this.posOff,
			affectA: this.currentAffectA,
			capturedAudioFrames: this.capturedAudioFrames,
		};
	}

	public destroy(): void {
		if (this.destroyed) return;
		this.destroyed = true;
		this.wQ8Buf.destroy();
		this.wScaleBuf.destroy();
		this.wF32Buf.destroy();
		this.actBuf.destroy();
		this.kvKBuf.destroy();
		this.kvVBuf.destroy();
		this.prefixKvKBuf.destroy();
		this.prefixKvVBuf.destroy();
		this.gemvParamsBuf.destroy();
		this.lnParamsBuf.destroy();
		this.attnParamsBuf.destroy();
		this.miscParamsBuf.destroy();
		this.stepUniformBuf.destroy();
		this.audioInputHistBuf?.destroy();
		this.latentGpuBuffer.destroy();
		this.eosGpuBuffer.destroy();
		this.readbackBuf.destroy();
		this.eosReadbackBuf.destroy();
	}

	private assertAlive(): void {
		if (this.destroyed) throw new Error("TalkerV10DuplexV7WebGPU: instance already destroyed");
	}
}
