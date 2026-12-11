// SPDX-License-Identifier: MIT
// Unified 2.2 WebGPU Q4G64 Looped-MoE Engine:
// - Uses the shared Q4G64 decode and split-K attention kernels with sharded weight uploads.
// - Implements Inkling 48-visit schedule (6 prelude + 3x12 middle with prelude-restart & bank-mix + 6 postlude),
//   48 isolated KV + causal conv4 slots, on-GPU top-k routing (zero CPU readbacks),
//   and DSpark 4-tap feature capture (visits 5, 23, 41, 48).

import { uploadWeightShard, type WeightBuffer } from "../loader/gpu-buffers.ts";
import type { WeightLoadOptions, WeightShard } from "../loader/weights.ts";
import {
  attentionParams,
  attentionSpan,
  CHUNK,
  createAttentionPipelines,
  createAttentionScratch,
  type AttentionPipelines,
} from "../webgpu/attention.ts";
import { fromF16Bits } from "../webgpu/q4.ts";
import {
  createDecodePipeline,
  createXSumPipeline,
  dims,
  subgroupsUsable,
  workgroupsFor,
  type MatVecVariant,
} from "../webgpu/kernels.ts";
import {
  buildInklingVisitSchedule,
  CONV_KERNEL,
  DSPARK_TAP_VISITS,
  q4AttentionWindow,
  resolveWeightSlice,
  usesPackedQ4Kv,
  validateQ4AttentionMatrices,
  validateQ4Config,
  validateQ4Position,
  type Q4CheckpointManifest,
  type Q4LoopedMoeConfig,
  type Q4MatrixSlice,
  type SlotGroupChecksum,
} from "./q4-layout.ts";

const WGSL_EMBED = /* wgsl */ `
struct P { hidden: u32, vocab: u32, _0: u32, _1: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> step_buf: array<u32>;
@group(0) @binding(2) var<storage, read> embed: array<f32>;
@group(0) @binding(3) var<storage, read_write> hidden: array<f32>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let d = gid.x;
  if (d >= p.hidden) { return; }
  let tok = step_buf[0] % p.vocab;
  hidden[d] = embed[tok * p.hidden + d];
}
`;

const WGSL_RMSNORM = /* wgsl */ `
struct P { gain_off: u32, hidden: u32, eps: f32, _0: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> gain: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;
var<workgroup> smem: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  var ss = 0.0;
  var d = tid;
  while (d < p.hidden) { let v = x_in[d]; ss += v * v; d += 128u; }
  smem[tid] = ss;
  workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) {
    if (tid < s) { smem[tid] += smem[tid + s]; }
    workgroupBarrier();
  }
  let inv = 1.0 / sqrt(smem[0] / f32(p.hidden) + p.eps);
  d = tid;
  while (d < p.hidden) { y_out[d] = x_in[d] * inv * gain[p.gain_off + d]; d += 128u; }
}
`;

const WGSL_COPY_VEC = /* wgsl */ `
struct P { len: u32, dst_off: u32, _0: u32, _1: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x < p.len) { dst[p.dst_off + gid.x] = src[gid.x]; }
}
`;

const WGSL_BANK_MIX = /* wgsl */ `
struct P { hidden: u32, gain_off: u32, _0: u32, _1: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> prelude_out: array<f32>;
@group(0) @binding(2) var<storage, read> prev_pass: array<f32>;
@group(0) @binding(3) var<storage, read> bank_gain: array<f32>;
@group(0) @binding(4) var<storage, read_write> hidden: array<f32>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let d = gid.x;
  if (d >= p.hidden) { return; }
  hidden[d] = prelude_out[d] + bank_gain[p.gain_off + d] * prev_pass[d];
}
`;

const WGSL_CAUSAL_CONV4 = /* wgsl */ `
struct P { hidden: u32, w_off: u32, state_off: u32, _0: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> conv_w: array<f32>;
@group(0) @binding(3) var<storage, read_write> conv_state: array<f32>;
@group(0) @binding(4) var<storage, read_write> y_out: array<f32>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let d = gid.x;
  if (d >= p.hidden) { return; }
  let h = p.hidden;
  let sb = p.state_off;
  let wb = p.w_off;
  let x0 = x_in[d];
  let s1 = conv_state[sb + d];
  let s2 = conv_state[sb + h + d];
  let s3 = conv_state[sb + 2u * h + d];
  y_out[d] = conv_w[wb + d] * x0 + conv_w[wb + h + d] * s1 + conv_w[wb + 2u * h + d] * s2 + conv_w[wb + 3u * h + d] * s3;
  conv_state[sb + 2u * h + d] = s2;
  conv_state[sb + h + d] = s1;
  conv_state[sb + d] = x0;
}
`;

const ropeWGSL = (packed: boolean) => /* wgsl */ `
struct P { num_heads: u32, num_kv_heads: u32, head_dim: u32, kv_slot_off: u32, kv_dim: u32, q_dim: u32, rope_theta: f32, _0: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> step_buf: array<u32>;
@group(0) @binding(2) var<storage, read_write> qkv_buf: array<f32>;
${packed ? "" : `@group(0) @binding(3) var<storage, read_write> kv_k: array<f32>;
@group(0) @binding(4) var<storage, read_write> kv_v: array<f32>;`}
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let tid = gid.x;
  let half = p.head_dim / 2u;
  let pos = step_buf[1];
  let q_pairs = p.num_heads * half;
  if (tid < q_pairs) {
    let hd = tid / half;
    let i = tid % half;
    let angle = f32(pos) / pow(p.rope_theta, f32(2u * i) / f32(p.head_dim));
    let c = cos(angle); let s = sin(angle);
    let idx = hd * p.head_dim + 2u * i;
    let x0 = qkv_buf[idx]; let x1 = qkv_buf[idx + 1u];
    qkv_buf[idx] = x0 * c - x1 * s;
    qkv_buf[idx + 1u] = x0 * s + x1 * c;
  }
  let kv_pairs = p.num_kv_heads * half;
  if (tid < kv_pairs) {
    let hd = tid / half;
    let i = tid % half;
    let angle = f32(pos) / pow(p.rope_theta, f32(2u * i) / f32(p.head_dim));
    let c = cos(angle); let s = sin(angle);
    let local = hd * p.head_dim + 2u * i;
    let k_src = p.q_dim + local;
    let k0 = qkv_buf[k_src]; let k1 = qkv_buf[k_src + 1u];
    ${packed ? `
    qkv_buf[k_src] = k0 * c - k1 * s;
    qkv_buf[k_src + 1u] = k0 * s + k1 * c;` : `
    let v_src = p.q_dim + p.kv_dim + local;
    let dst = p.kv_slot_off + pos * p.kv_dim + local;
    kv_k[dst] = k0 * c - k1 * s;
    kv_k[dst + 1u] = k0 * s + k1 * c;
    kv_v[dst] = qkv_buf[v_src];
    kv_v[dst + 1u] = qkv_buf[v_src + 1u];`}
  }
}
`;

const WGSL_GQA_ATTN = /* wgsl */ `
struct P { num_heads: u32, num_kv_heads: u32, head_dim: u32, kv_slot_off: u32, kv_dim: u32, inv_sqrt_d: f32, _0: u32, _1: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> step_buf: array<u32>;
@group(0) @binding(2) var<storage, read> qkv_buf: array<f32>;
@group(0) @binding(3) var<storage, read> kv_k: array<f32>;
@group(0) @binding(4) var<storage, read> kv_v: array<f32>;
@group(0) @binding(5) var<storage, read_write> attn_out: array<f32>;
var<workgroup> scores: array<f32, 512>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
  let tid = lid.x;
  let qh = wid.x;
  if (qh >= p.num_heads) { return; }
  let seq_len = step_buf[1] + 1u;
  let kvh = qh / (p.num_heads / p.num_kv_heads);
  let q_off = qh * p.head_dim;
  let kv_head_off = kvh * p.head_dim;
  var t = tid;
  while (t < seq_len) {
    let k_off = p.kv_slot_off + t * p.kv_dim + kv_head_off;
    var dot = 0.0;
    for (var d = 0u; d < p.head_dim; d++) { dot += qkv_buf[q_off + d] * kv_k[k_off + d]; }
    scores[t] = dot * p.inv_sqrt_d;
    t += 64u;
  }
  workgroupBarrier();
  if (tid == 0u) {
    var mx = -1e30;
    for (var i = 0u; i < seq_len; i++) { if (scores[i] > mx) { mx = scores[i]; } }
    var sum_e = 0.0;
    for (var i = 0u; i < seq_len; i++) { let ex = exp(scores[i] - mx); scores[i] = ex; sum_e += ex; }
    let inv = 1.0 / max(sum_e, 1e-12);
    for (var i = 0u; i < seq_len; i++) { scores[i] *= inv; }
  }
  workgroupBarrier();
  var d = tid;
  while (d < p.head_dim) {
    var acc = 0.0;
    for (var i = 0u; i < seq_len; i++) {
      acc += scores[i] * kv_v[p.kv_slot_off + i * p.kv_dim + kv_head_off + d];
    }
    attn_out[q_off + d] = acc;
    d += 64u;
  }
}
`;

const WGSL_ROUTER_SCORES = /* wgsl */ `
enable subgroups;
requires subgroup_id;
diagnostic(off, subgroup_uniformity);
struct P { hidden: u32, num_experts: u32, _0: u32, _1: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> router_w: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> norm_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> scores: array<f32>;
var<workgroup> partial: array<f32, 128>;
@compute @workgroup_size(32, 4)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(subgroup_invocation_id) sgLane: u32, @builtin(subgroup_id) sgId: u32, @builtin(subgroup_size) sgSize: u32, @builtin(num_subgroups) sgCount: u32) {
  // Subgroup ids name the expert only for four full 32-lane groups. Every other layout keeps local ids.
  let fullGroups = sgSize == 32u && sgCount == 4u;
  let lane = select(lid.x, sgLane, fullGroups);
  let row = select(lid.y, sgId, fullGroups);
  let expert = wid.x * 4u + row;
  let width = p.hidden / 4u;
  var sum = 0.0;
  if (expert < p.num_experts) {
    for (var col = lane; col < width; col += 32u) {
      sum += dot(router_w[expert * width + col], norm_in[col]);
    }
  }
  if (fullGroups) {
    let score = subgroupAdd(sum);
    if (lane == 0u && expert < p.num_experts) { scores[expert] = score; }
  } else {
    partial[row * 32u + lane] = sum;
    workgroupBarrier();
    for (var stride = 16u; stride > 0u; stride >>= 1u) {
      if (lane < stride) { partial[row * 32u + lane] = partial[row * 32u + lane] + partial[row * 32u + lane + stride]; }
      workgroupBarrier();
    }
    if (lane == 0u && expert < p.num_experts) { scores[expert] = partial[row * 32u]; }
  }
}
`;

const routerWGSL = (precomputed: boolean) => /* wgsl */ `
struct P { hidden: u32, num_experts: u32, top_k: u32, _0: u32 };
@group(0) @binding(0) var<uniform> p: P;
${precomputed ? `@group(0) @binding(1) var<storage, read> input_scores: array<f32>;` :
    `@group(0) @binding(1) var<storage, read> router_w: array<f32>;
@group(0) @binding(2) var<storage, read> norm_in: array<f32>;`}
@group(0) @binding(3) var<storage, read_write> slot_ids: array<u32>;
@group(0) @binding(4) var<storage, read_write> gates: array<f32>;
var<workgroup> scores: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) lane: u32) {
  if (lane < p.num_experts) {
    ${precomputed ? "scores[lane] = input_scores[lane];" : `let base = lane * p.hidden;
    var score = 0.0;
    for (var d = 0u; d < p.hidden; d++) { score += router_w[base + d] * norm_in[d]; }
    scores[lane] = score;`}
  }
  workgroupBarrier();
  if (lane != 0u) { return; }

  var used: array<bool, 128>;
  var picked: array<f32, 8>;
  for (var k = 0u; k < p.top_k; k++) {
    var best_e = 0xffffffffu;
    var best_s = 0.0;
    for (var e = 0u; e < p.num_experts; e++) {
      if (!used[e] && (best_e == 0xffffffffu || scores[e] > best_s)) {
        best_s = scores[e];
        best_e = e;
      }
    }
    used[best_e] = true;
    slot_ids[k] = best_e;
    picked[k] = best_s;
  }
  var sum_exp = 0.0;
  let max_score = picked[0];
  for (var k = 0u; k < p.top_k; k++) {
    picked[k] = exp(picked[k] - max_score);
    sum_exp += picked[k];
  }
  for (var k = 0u; k < p.top_k; k++) { gates[k] = picked[k] / sum_exp; }
}
`;

const WGSL_SOFTCAP_ARGMAX = /* wgsl */ `
struct P { vocab: u32, cap: f32, advance: u32, _0: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> step_buf: array<u32>;
@group(0) @binding(3) var<storage, read_write> argmax_out: array<u32>;
var<workgroup> best_values: array<f32, 128>;
var<workgroup> best_ids: array<u32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) lane: u32) {
  var best_id = 0xffffffffu;
  var best_val = -3.402823e38;
  for (var v = lane; v < p.vocab; v += 128u) {
    var val = logits[v];
    if (p.cap > 0.0) { val = p.cap * tanh(clamp(val / p.cap, -10.0, 10.0)); logits[v] = val; }
    if (val > best_val) { best_val = val; best_id = v; }
  }
  best_values[lane] = best_val;
  best_ids[lane] = best_id;
  workgroupBarrier();
  for (var stride = 64u; stride > 0u; stride >>= 1u) {
    if (lane < stride) {
      let other = lane + stride;
      let val = best_values[other];
      let id = best_ids[other];
      if (val > best_values[lane] || (val == best_values[lane] && id < best_ids[lane])) {
        best_values[lane] = val;
        best_ids[lane] = id;
      }
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    let next = select(best_ids[0], 0u, best_ids[0] == 0xffffffffu);
    argmax_out[0] = next;
    if (p.advance == 1u) { step_buf[0] = next; step_buf[1] = step_buf[1] + 1u; }
  }
}
`;

async function compileHelper(device: GPUDevice, label: string, code: string): Promise<GPUComputePipeline> {
  const module = device.createShaderModule({ label, code });
  const info = await module.getCompilationInfo();
  const errs = info.messages.filter((m) => m.type === "error");
  if (errs.length > 0) {
    throw new Error(`WGSL [${label}]: ` + errs.map((e) => `L${e.lineNum}:${e.linePos} ${e.message}`).join(" | "));
  }
  return device.createComputePipelineAsync({ label, layout: "auto", compute: { module, entryPoint: "main" } });
}

interface KvBuffers {
  k: GPUBuffer;
  v: GPUBuffer;
}

interface BakedPackedAttention {
  window: number;
  kvWrite: GPUBindGroup;
  partial: GPUBindGroup;
  combine: GPUBindGroup;
  kv: KvBuffers;
}

interface BakedQ4Visit {
  visitIdx: number;
  dsparkTapBG?: GPUBindGroup;
  bankMixBG?: GPUBindGroup;
  attnNormBG: GPUBindGroup;
  conv4BG: GPUBindGroup;
  qkvBG: GPUBindGroup;
  ropeKvBG: GPUBindGroup;
  attnBG?: GPUBindGroup;
  packedAttention?: BakedPackedAttention;
  woBG: GPUBindGroup;
  ffnNormBG: GPUBindGroup;
  routerBG: GPUBindGroup;
  routerScoresBG?: GPUBindGroup;
  expertGateUpBG: GPUBindGroup;
  expertDownBG: GPUBindGroup;
  savePrelude?: boolean;
  savePrevPass?: boolean;
}

export interface Q4VramStats {
  weightBuffersCount: number;
  weightBytes: number;
  kvCacheBytes: number;
  convStateBytes: number;
  activationBytes: number;
  totalBytes: number;
}

export class WebGpuQ4LoopedMoeEngine {
  readonly device: GPUDevice;
  readonly manifest: Q4CheckpointManifest;
  readonly cfg: Q4LoopedMoeConfig;
  readonly variant: MatVecVariant;
  readonly weightBuffers: WeightBuffer[];

  private readonly legacyKv?: KvBuffers;
  private readonly packedParams?: { local: GPUBuffer; global: GPUBuffer };
  private readonly convStateBuf: GPUBuffer;
  private readonly stepBuf: GPUBuffer;
  private readonly hiddenBuf: GPUBuffer;
  private readonly preludeOutBuf: GPUBuffer;
  private readonly prevPassOutBuf: GPUBuffer;
  private readonly dsparkTapsBuf: GPUBuffer;
  private readonly normBuf: GPUBuffer;
  private readonly convOutBuf: GPUBuffer;
  private readonly xSumHBuf: GPUBuffer;
  private readonly xSumInterBuf: GPUBuffer;
  private readonly qkvBuf: GPUBuffer;
  private readonly attnOutBuf: GPUBuffer;
  private readonly swigluBuf: GPUBuffer;
  private readonly slotIdsBuf: GPUBuffer;
  private readonly slotGatesBuf: GPUBuffer;
  private readonly logitsBuf: GPUBuffer;
  private readonly argmaxBuf: GPUBuffer;
  private readonly readbackLogitsBuf: GPUBuffer;
  private readonly readbackTapsBuf: GPUBuffer;
  private readonly readbackArgmaxBuf: GPUBuffer;

  private readonly pipes: {
    xsum: GPUComputePipeline;
    q4MatVec: GPUComputePipeline;
    q4ExpertGateUp: GPUComputePipeline;
    q4MatVecAdd: GPUComputePipeline;
    q4ExpertDown: GPUComputePipeline;
    embed: GPUComputePipeline;
    norm: GPUComputePipeline;
    copyVec: GPUComputePipeline;
    bankMix: GPUComputePipeline;
    conv4: GPUComputePipeline;
    ropeKv: GPUComputePipeline;
    attn?: GPUComputePipeline;
    packedAttention?: AttentionPipelines;
    router: GPUComputePipeline;
    routerScores?: GPUComputePipeline;
    softcapArgmax: GPUComputePipeline;
  };

  private readonly embedBG: GPUBindGroup;
  private readonly xsumConvOutBG: GPUBindGroup;
  private readonly xsumAttnOutBG: GPUBindGroup;
  private readonly xsumNormBG: GPUBindGroup;
  private readonly xsumSwigluBG: GPUBindGroup;
  private readonly savePreludeBG: GPUBindGroup;
  private readonly savePrevPassBG: GPUBindGroup;
  private readonly finalNormBG: GPUBindGroup;
  private readonly finalTapBG: GPUBindGroup;
  private readonly lmHeadBG: GPUBindGroup;
  private readonly softcapStayBG: GPUBindGroup;
  private readonly softcapAdvanceBG: GPUBindGroup;
  private readonly visits: BakedQ4Visit[];

  private readonly kvBytesTotal: number;
  private readonly convBytesTotal: number;
  private readonly activationBytesTotal: number;

  private constructor(
    device: GPUDevice,
    manifest: Q4CheckpointManifest,
    weightBuffers: WeightBuffer[],
    variant: MatVecVariant,
    pipes: WebGpuQ4LoopedMoeEngine["pipes"],
    private readonly ownedBuffers: GPUBuffer[],
  ) {
    this.device = device;
    this.manifest = manifest;
    this.cfg = manifest.config;
    this.weightBuffers = weightBuffers;
    this.variant = variant;
    this.pipes = pipes;

    const cfg = this.cfg;
    const h = cfg.hiddenSize;
    const kvDim = cfg.numKvHeads * cfg.headDim;
    const qDim = cfg.numHeads * cfg.headDim;
    const qkvRows = qDim + 2 * kvDim;
    const eInter = cfg.expertIntermediateSize;
    const schedule = buildInklingVisitSchedule(cfg);
    const totalSlots = schedule.length;

    const mkBuf = (label: string, bytes: number, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC) => {
      const aligned = Math.max(16, Math.ceil(bytes / 4) * 4);
      const b = device.createBuffer({ label, size: aligned, usage });
      this.ownedBuffers.push(b);
      return b;
    };
    const mkExact = (label: string, bytes: number) => {
      const b = device.createBuffer({ label, size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
      this.ownedBuffers.push(b);
      return b;
    };
    const uBuf = (view: ArrayBufferView) => {
      const b = device.createBuffer({
        size: Math.max(16, Math.ceil(view.byteLength / 4) * 4),
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(b, 0, view.buffer, view.byteOffset, view.byteLength);
      this.ownedBuffers.push(b);
      return b;
    };

    const makeKv = (label: string, bytes: number): KvBuffers => {
      if (bytes > Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize)) {
        throw new RangeError(`Q4 KV buffer needs ${bytes} bytes, above the device storage limit`);
      }
      return { k: mkBuf(`kv_k_${label}`, bytes), v: mkBuf(`kv_v_${label}`, bytes) };
    };
    const packed = pipes.packedAttention;
    if (packed) {
      this.packedParams = {
        local: uBuf(new Uint8Array(32)),
        global: uBuf(new Uint8Array(32)),
      };
    } else {
      this.legacyKv = makeKv("legacy", totalSlots * cfg.maxSeqLen * kvDim * 4);
    }

    this.convBytesTotal = totalSlots * 3 * h * 4;
    this.convStateBuf = mkBuf("conv4_state_48slots", this.convBytesTotal);

    const beforeAct = this.ownedBuffers.length;
    this.stepBuf = mkBuf("step", 16);
    this.hiddenBuf = mkBuf("hidden", h * 4);
    this.preludeOutBuf = mkBuf("prelude_out", h * 4);
    this.prevPassOutBuf = mkBuf("prev_pass_out", h * 4);
    this.dsparkTapsBuf = mkBuf("dspark_taps", 4 * h * 4);
    this.normBuf = mkBuf("norm", h * 4);
    this.convOutBuf = mkBuf("conv_out", h * 4);
    // Exact byteLength required by 2.2a XSUM_WGSL arrayLength(&XSum)
    this.xSumHBuf = mkExact("xsum_h", (h / 32) * 4);
    const xSumAttnBuf = qDim === h ? this.xSumHBuf : mkExact("xsum_attn", (qDim / 32) * 4);
    const routerScoresBuf = pipes.routerScores ? mkBuf("router_scores", cfg.numExperts * 4) : undefined;
    this.xSumInterBuf = mkExact("xsum_inter", (eInter * cfg.topK / 32) * 4);
    this.qkvBuf = mkBuf("qkv", qkvRows * 4);
    this.attnOutBuf = mkBuf("attn_out", qDim * 4);
    this.swigluBuf = mkBuf("swiglu", cfg.topK * eInter * 4);
    this.slotIdsBuf = mkBuf("slot_ids", cfg.topK * 4);
    this.slotGatesBuf = mkBuf("slot_gates", cfg.topK * 4);
    this.logitsBuf = mkBuf("logits", cfg.vocabSize * 4);
    this.argmaxBuf = mkBuf("argmax", 16);

    this.readbackLogitsBuf = mkBuf("rb_logits", cfg.vocabSize * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    this.readbackTapsBuf = mkBuf("rb_taps", 4 * h * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    this.readbackArgmaxBuf = mkBuf("rb_argmax", 16, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);

    let actBytes = 0;
    for (let i = beforeAct; i < this.ownedBuffers.length; i++) actBytes += this.ownedBuffers[i]!.size;
    const scratch = packed ? createAttentionScratch(device, cfg.numHeads, Math.ceil(cfg.maxSeqLen / CHUNK)) : undefined;
    if (scratch) {
      this.ownedBuffers.push(scratch.m, scratch.l, scratch.o);
      actBytes += scratch.m.size + scratch.l.size + scratch.o.size;
    }
    this.activationBytesTotal = actBytes;

    const mkXSumBG = (xBuf: GPUBuffer, xSumBuf: GPUBuffer) =>
      device.createBindGroup({
        layout: pipes.xsum.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: xBuf } },
          { binding: 1, resource: { buffer: xSumBuf } },
        ],
      });

    this.xsumConvOutBG = mkXSumBG(this.convOutBuf, this.xSumHBuf);
    this.xsumAttnOutBG = mkXSumBG(this.attnOutBuf, xSumAttnBuf);
    this.xsumNormBG = mkXSumBG(this.normBuf, this.xSumHBuf);
    this.xsumSwigluBG = mkXSumBG(this.swigluBuf, this.xSumInterBuf);

    this.embedBG = device.createBindGroup({
      layout: pipes.embed.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uBuf(new Uint32Array([h, cfg.vocabSize, 0, 0])) } },
        { binding: 1, resource: { buffer: this.stepBuf } },
        { binding: 2, resource: resolveWeightSlice(weightBuffers, manifest.embed) },
        { binding: 3, resource: { buffer: this.hiddenBuf } },
      ],
    });

    const mkCopyBG = (src: GPUBuffer, dst: GPUBuffer, dstOff: number) =>
      device.createBindGroup({
        layout: pipes.copyVec.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uBuf(new Uint32Array([h, dstOff, 0, 0])) } },
          { binding: 1, resource: { buffer: src } },
          { binding: 2, resource: { buffer: dst } },
        ],
      });

    this.savePreludeBG = mkCopyBG(this.hiddenBuf, this.preludeOutBuf, 0);
    this.savePrevPassBG = mkCopyBG(this.hiddenBuf, this.prevPassOutBuf, 0);
    this.finalTapBG = mkCopyBG(this.normBuf, this.dsparkTapsBuf, 3 * h);

    const mkNormBG = (slice: { offset: number; byteLength: number }, gainOff: number) => {
      const ab = new ArrayBuffer(16);
      const dv = new DataView(ab);
      dv.setUint32(0, gainOff, true);
      dv.setUint32(4, h, true);
      dv.setFloat32(8, cfg.rmsNormEps, true);
      return device.createBindGroup({
        layout: pipes.norm.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uBuf(new Uint8Array(ab)) } },
          { binding: 1, resource: { buffer: this.hiddenBuf } },
          { binding: 2, resource: resolveWeightSlice(weightBuffers, slice) },
          { binding: 3, resource: { buffer: this.normBuf } },
        ],
      });
    };

    const bind = (pipeline: GPUComputePipeline, resources: (GPUBufferBinding | undefined)[]) =>
      device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: resources.flatMap((resource, binding) => resource ? [{ binding, resource }] : []),
      });

    const mkDecodeBG = (
      pipeline: GPUComputePipeline, mat: Q4MatrixSlice,
      x: GPUBuffer, xsum: GPUBuffer, y: GPUBuffer,
      rows = mat.rows, topK = 0, experts: (GPUBufferBinding | undefined)[] = [],
    ) => bind(pipeline, [
      resolveWeightSlice(weightBuffers, mat.qweight),
      resolveWeightSlice(weightBuffers, mat.scaleBias),
      { buffer: x }, { buffer: xsum }, { buffer: y },
      { buffer: uBuf(dims(rows, mat.cols, topK)) }, ...experts,
    ]);

    this.finalNormBG = mkNormBG(manifest.finalNorm, 0);
    this.lmHeadBG = mkDecodeBG(pipes.q4MatVec, manifest.lmHead, this.normBuf, this.xSumHBuf, this.logitsBuf);

    const mkSoftcapBG = (advance: number) => {
      const ab = new ArrayBuffer(16);
      const dv = new DataView(ab);
      dv.setUint32(0, cfg.vocabSize, true);
      dv.setFloat32(4, cfg.logitSoftcap, true);
      dv.setUint32(8, advance, true);
      return device.createBindGroup({
        layout: pipes.softcapArgmax.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uBuf(new Uint8Array(ab)) } },
          { binding: 1, resource: { buffer: this.logitsBuf } },
          { binding: 2, resource: { buffer: this.stepBuf } },
          { binding: 3, resource: { buffer: this.argmaxBuf } },
        ],
      });
    };
    this.softcapStayBG = mkSoftcapBG(0);
    this.softcapAdvanceBG = mkSoftcapBG(1);

    const preludeCount = cfg.physicalLayers / 4;
    const middleCount = cfg.physicalLayers / 2;
    const bankGainBinding = resolveWeightSlice(weightBuffers, manifest.bankGain);

    // Pre-bake all 48 visits ONCE so decode allocates zero buffers/bindGroups
    this.visits = schedule.map((slot, visitIdx) => {
      const ls = manifest.layers[slot.physicalLayer]!;
      const kvSlotOff = packed ? 0 : visitIdx * cfg.maxSeqLen * kvDim;

      let dsparkTapBG: GPUBindGroup | undefined;
      const tapPos = DSPARK_TAP_VISITS.indexOf(visitIdx as (typeof DSPARK_TAP_VISITS)[number]);
      if (tapPos >= 0) {
        dsparkTapBG = mkCopyBG(this.hiddenBuf, this.dsparkTapsBuf, tapPos * h);
      }

      let bankMixBG: GPUBindGroup | undefined;
      if (slot.loopIdx > 0 && visitIdx === preludeCount + slot.loopIdx * middleCount) {
        bankMixBG = device.createBindGroup({
          layout: pipes.bankMix.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uBuf(new Uint32Array([h, (slot.loopIdx - 1) * h, 0, 0])) } },
            { binding: 1, resource: { buffer: this.preludeOutBuf } },
            { binding: 2, resource: { buffer: this.prevPassOutBuf } },
            { binding: 3, resource: bankGainBinding },
            { binding: 4, resource: { buffer: this.hiddenBuf } },
          ],
        });
      }

      const conv4BG = device.createBindGroup({
        layout: pipes.conv4.getBindGroupLayout(0),
        entries: [
          {
            binding: 0,
            resource: { buffer: uBuf(new Uint32Array([h, slot.loopIdx * CONV_KERNEL * h, visitIdx * 3 * h, 0])) },
          },
          { binding: 1, resource: { buffer: this.normBuf } },
          { binding: 2, resource: resolveWeightSlice(weightBuffers, ls.convW) },
          { binding: 3, resource: { buffer: this.convStateBuf } },
          { binding: 4, resource: { buffer: this.convOutBuf } },
        ],
      });

      const ropeAb = new ArrayBuffer(32);
      const rdv = new DataView(ropeAb);
      rdv.setUint32(0, cfg.numHeads, true);
      rdv.setUint32(4, cfg.numKvHeads, true);
      rdv.setUint32(8, cfg.headDim, true);
      rdv.setUint32(12, kvSlotOff, true);
      rdv.setUint32(16, kvDim, true);
      rdv.setUint32(20, qDim, true);
      rdv.setFloat32(24, cfg.ropeTheta, true);
      const ropeBindings = [
        { buffer: uBuf(new Uint8Array(ropeAb)) },
        { buffer: this.stepBuf },
        { buffer: this.qkvBuf },
      ];
      let attnBG: GPUBindGroup | undefined;
      let packedAttention: BakedPackedAttention | undefined;
      if (packed && scratch && this.packedParams) {
        const window = q4AttentionWindow(cfg, slot.physicalLayer);
        const kv = makeKv(`visit_${visitIdx}`, (window || cfg.maxSeqLen) * kvDim * 2);
        const params = { buffer: window ? this.packedParams.local : this.packedParams.global };
        const q = { buffer: this.qkvBuf, size: qDim * 4 };
        const k = { buffer: this.qkvBuf, offset: qDim * 4, size: kvDim * 4 };
        const v = { buffer: this.qkvBuf, offset: (qDim + kvDim) * 4, size: kvDim * 4 };
        const stores = [{ buffer: kv.k }, { buffer: kv.v }];
        const partials = [{ buffer: scratch.m }, { buffer: scratch.l }, { buffer: scratch.o }];
        packedAttention = {
          window,
          kv,
          kvWrite: bind(packed.kvWrite, [params, k, v, ...stores]),
          partial: bind(packed.partial, [params, q, ...stores, ...partials]),
          combine: device.createBindGroup({
            layout: packed.combine.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: params },
              ...partials.map((resource, i) => ({ binding: 4 + i, resource })),
              { binding: 7, resource: { buffer: this.attnOutBuf } },
            ],
          }),
        };
      } else if (pipes.attn && this.legacyKv) {
        const stores = [{ buffer: this.legacyKv.k }, { buffer: this.legacyKv.v }];
        ropeBindings.push(...stores);
        const attnAb = new ArrayBuffer(32);
        const adv = new DataView(attnAb);
        adv.setUint32(0, cfg.numHeads, true);
        adv.setUint32(4, cfg.numKvHeads, true);
        adv.setUint32(8, cfg.headDim, true);
        adv.setUint32(12, kvSlotOff, true);
        adv.setUint32(16, kvDim, true);
        adv.setFloat32(20, 1.0 / Math.sqrt(cfg.headDim), true);
        attnBG = bind(pipes.attn, [
          { buffer: uBuf(new Uint8Array(attnAb)) }, { buffer: this.stepBuf },
          { buffer: this.qkvBuf }, ...stores, { buffer: this.attnOutBuf },
        ]);
      }
      const ropeKvBG = bind(pipes.ropeKv, ropeBindings);

      const routerParams = { buffer: uBuf(new Uint32Array([h, cfg.numExperts, cfg.topK, 0])) };
      const routerWeights = resolveWeightSlice(weightBuffers, ls.router);
      const norm = { buffer: this.normBuf };
      const routerScoresBG = pipes.routerScores && routerScoresBuf
        ? bind(pipes.routerScores, [routerParams, routerWeights, norm, { buffer: routerScoresBuf }])
        : undefined;
      const routerBG = bind(pipes.router, [
        routerParams,
        routerScoresBuf ? { buffer: routerScoresBuf } : routerWeights,
        routerScoresBuf ? undefined : norm,
        { buffer: this.slotIdsBuf },
        { buffer: this.slotGatesBuf },
      ]);

      const gateUpWeights = resolveWeightSlice(weightBuffers, ls.expertGateUp.qweight);
      const gateUpScaleBias = resolveWeightSlice(weightBuffers, ls.expertGateUp.scaleBias);
      // The exporter stores both streams in a single interleaved matrix.
      const expertGateUpBG = bind(pipes.q4ExpertGateUp, [
        gateUpWeights, gateUpScaleBias,
        { buffer: this.normBuf }, { buffer: this.xSumHBuf }, { buffer: this.swigluBuf },
        { buffer: uBuf(dims(eInter, h, cfg.topK)) },
        { buffer: this.slotIdsBuf }, undefined, gateUpWeights, gateUpScaleBias,
      ]);
      const expertDownBG = mkDecodeBG(
        pipes.q4ExpertDown, ls.expertDown, this.swigluBuf, this.xSumInterBuf, this.hiddenBuf, h, cfg.topK,
        [{ buffer: this.slotIdsBuf }, { buffer: this.slotGatesBuf }],
      );

      return {
        visitIdx,
        dsparkTapBG,
        bankMixBG,
        attnNormBG: mkNormBG(ls.attnNorm, slot.loopIdx * h),
        conv4BG,
        qkvBG: mkDecodeBG(pipes.q4MatVec, ls.qkv, this.convOutBuf, this.xSumHBuf, this.qkvBuf),
        ropeKvBG,
        attnBG,
        packedAttention,
        woBG: mkDecodeBG(pipes.q4MatVecAdd, ls.wo, this.attnOutBuf, xSumAttnBuf, this.hiddenBuf),
        ffnNormBG: mkNormBG(ls.ffnNorm, slot.loopIdx * h),
        routerBG,
        routerScoresBG,
        expertGateUpBG,
        expertDownBG,
        savePrelude: visitIdx === preludeCount - 1,
        savePrevPass:
          visitIdx === preludeCount + middleCount - 1 || visitIdx === preludeCount + 2 * middleCount - 1,
      };
    });
    this.kvBytesTotal = this.legacyKv
      ? this.legacyKv.k.size + this.legacyKv.v.size
      : this.visits.reduce((bytes, visit) => bytes + 2 * visit.packedAttention!.kv.k.size, 0);
  }

  /** Stream Q4G64 checkpoint through 2.2b uploadWeightShard into multi-GPUBuffer shards and build engine. */
  static async fromWeightShard(
    device: GPUDevice,
    manifest: Q4CheckpointManifest,
    shard: WeightShard,
    options: WeightLoadOptions & { adapterInfo?: GPUAdapterInfo } = {},
  ): Promise<WebGpuQ4LoopedMoeEngine> {
    validateQ4Config(manifest.config);
    validateQ4AttentionMatrices(manifest);
    const packed = usesPackedQ4Kv(manifest.config);
    const reduce = subgroupsUsable(device, options.adapterInfo ?? device.adapterInfo) ? "subgroup" : "workgroup";
    if (packed && reduce !== "subgroup") {
      throw new Error("Long-context Q4 attention requires WebGPU with 32-lane subgroups");
    }
    const ownedBuffers: GPUBuffer[] = [];
    const weightBuffers = await uploadWeightShard(device, shard, {
      ...options,
      maxBufferBytes: manifest.bufferSegmentBytes,
    });
    try {
      const variant: MatVecVariant = { load: "vec4", rowsPerLane: 2, reduce };
      const routerSubgroups = reduce === "subgroup" && (globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("subgroup_id") ?? false);
      const splitRouter = routerSubgroups && manifest.config.numExperts > 32;
      const [embed, norm, copyVec, bankMix, conv4, ropeKv, attn, router, routerScores, softcapArgmax] =
        await Promise.all([
          compileHelper(device, "q4_embed", WGSL_EMBED),
          compileHelper(device, "q4_rmsnorm", WGSL_RMSNORM),
          compileHelper(device, "q4_copy_vec", WGSL_COPY_VEC),
          compileHelper(device, "q4_bank_mix", WGSL_BANK_MIX),
          compileHelper(device, "q4_causal_conv4", WGSL_CAUSAL_CONV4),
          compileHelper(device, "q4_rope_kv", ropeWGSL(packed)),
          packed ? undefined : compileHelper(device, "q4_gqa_attn", WGSL_GQA_ATTN),
          compileHelper(device, "q4_router", routerWGSL(splitRouter)),
          splitRouter ? compileHelper(device, "q4_router_scores", WGSL_ROUTER_SCORES) : undefined,
          compileHelper(device, "q4_softcap_argmax", WGSL_SOFTCAP_ARGMAX),
        ]);
      const pipes = {
        xsum: createXSumPipeline(device),
        q4MatVec: createDecodePipeline(device, variant, "matvec"),
        q4ExpertGateUp: createDecodePipeline(device, variant, "expertGateUp", {
          layout: "interleaved",
          gateCap: manifest.config.gateSoftcap,
          upCap: manifest.config.upSoftcap,
        }),
        q4MatVecAdd: createDecodePipeline(device, variant, "matvecAdd"),
        q4ExpertDown: createDecodePipeline(device, variant, "expertDown"),
        packedAttention: packed ? createAttentionPipelines(device, manifest.config.numHeads / manifest.config.numKvHeads) : undefined,
        embed,
        norm,
        copyVec,
        bankMix,
        conv4,
        ropeKv,
        attn,
        router,
        routerScores,
        softcapArgmax,
      };
      return new WebGpuQ4LoopedMoeEngine(device, manifest, weightBuffers, variant, pipes, ownedBuffers);
    } catch (err) {
      for (const buf of ownedBuffers) buf.destroy();
      for (const wb of weightBuffers) wb.buffer.destroy();
      throw err;
    }
  }

  vramStats(): Q4VramStats {
    const weightBytes = this.weightBuffers.reduce((s, wb) => s + wb.buffer.size, 0);
    return {
      weightBuffersCount: this.weightBuffers.length,
      weightBytes,
      kvCacheBytes: this.kvBytesTotal,
      convStateBytes: this.convBytesTotal,
      activationBytes: this.activationBytesTotal,
      totalBytes: weightBytes + this.kvBytesTotal + this.convBytesTotal + this.activationBytesTotal,
    };
  }

  resetState(): void {
    const enc = this.device.createCommandEncoder();
    const kvBanks = this.legacyKv ? [this.legacyKv] : this.visits.map((visit) => visit.packedAttention!.kv);
    for (const kv of kvBanks) {
      enc.clearBuffer(kv.k);
      enc.clearBuffer(kv.v);
    }
    enc.clearBuffer(this.convStateBuf);
    enc.clearBuffer(this.preludeOutBuf);
    enc.clearBuffer(this.prevPassOutBuf);
    enc.clearBuffer(this.dsparkTapsBuf);
    this.device.queue.submit([enc.finish()]);
  }

  /** Encode all visits into one compute pass. */
  private encodeSingleTokenForward(pass: GPUComputePassEncoder, advanceStep: boolean, pos: number): void {
    const { cfg, variant } = this;
    const h = cfg.hiddenSize;
    const kvDim = cfg.numKvHeads * cfg.headDim;
    const qDim = cfg.numHeads * cfg.headDim;
    const qkvRows = qDim + 2 * kvDim;
    const eInter = cfg.expertIntermediateSize;

    const wgH128 = Math.ceil(h / 128);
    const wgXSumH = Math.ceil(h / 32 / 64);
    const wgXSumAttn = Math.ceil(qDim / 32 / 64);
    const wgRouterScores = Math.ceil(cfg.numExperts / 4);
    const wgXSumInter = Math.ceil(cfg.topK * eInter / 32 / 64);
    let localChunks = 0;
    let globalChunks = 0;
    if (this.packedParams) {
      const window = q4AttentionWindow(cfg, 0);
      const local = { seqLen: pos + 1, window, ring: window };
      const global = { seqLen: pos + 1, window: 0, ring: 0 };
      this.device.queue.writeBuffer(this.packedParams.local, 0, attentionParams(local, cfg.numKvHeads));
      this.device.queue.writeBuffer(this.packedParams.global, 0, attentionParams(global, cfg.numKvHeads));
      localChunks = attentionSpan(local).chunks;
      globalChunks = attentionSpan(global).chunks;
    }
    const wgPairs = Math.ceil((cfg.numHeads * (cfg.headDim / 2)) / 128);
    const wgQkv = workgroupsFor(qkvRows, variant);
    const wgWo = workgroupsFor(h, variant);
    const wgGateUp = workgroupsFor(cfg.topK * eInter, variant);
    const wgDown = workgroupsFor(h, variant);
    const wgLmHead = workgroupsFor(cfg.vocabSize, variant);

    pass.setPipeline(this.pipes.embed);
    pass.setBindGroup(0, this.embedBG);
    pass.dispatchWorkgroups(wgH128);

    for (const v of this.visits) {
      if (v.dsparkTapBG) {
        pass.setPipeline(this.pipes.copyVec);
        pass.setBindGroup(0, v.dsparkTapBG);
        pass.dispatchWorkgroups(wgH128);
      }
      if (v.bankMixBG) {
        pass.setPipeline(this.pipes.bankMix);
        pass.setBindGroup(0, v.bankMixBG);
        pass.dispatchWorkgroups(wgH128);
      }

      // 1. Loop-conditioned RMSNorm + per-slot causal short conv4
      pass.setPipeline(this.pipes.norm);
      pass.setBindGroup(0, v.attnNormBG);
      pass.dispatchWorkgroups(1);

      pass.setPipeline(this.pipes.conv4);
      pass.setBindGroup(0, v.conv4BG);
      pass.dispatchWorkgroups(wgH128);

      // 2. XSum(convOut) + fused QKV projection
      pass.setPipeline(this.pipes.xsum);
      pass.setBindGroup(0, this.xsumConvOutBG);
      pass.dispatchWorkgroups(wgXSumH);

      pass.setPipeline(this.pipes.q4MatVec);
      pass.setBindGroup(0, v.qkvBG);
      pass.dispatchWorkgroups(wgQkv);

      // 3. RoPE + write K/V to this visit's dedicated KV slot + Causal GQA
      pass.setPipeline(this.pipes.ropeKv);
      pass.setBindGroup(0, v.ropeKvBG);
      pass.dispatchWorkgroups(wgPairs);

      if (v.packedAttention) {
        const packed = this.pipes.packedAttention!;
        const { kvWrite, partial, combine, window } = v.packedAttention;
        pass.setPipeline(packed.kvWrite);
        pass.setBindGroup(0, kvWrite);
        pass.dispatchWorkgroups(cfg.numKvHeads);

        pass.setPipeline(packed.partial);
        pass.setBindGroup(0, partial);
        pass.dispatchWorkgroups(cfg.numKvHeads, window ? localChunks : globalChunks);

        pass.setPipeline(packed.combine);
        pass.setBindGroup(0, combine);
        pass.dispatchWorkgroups(cfg.numHeads);
      } else {
        pass.setPipeline(this.pipes.attn!);
        pass.setBindGroup(0, v.attnBG!);
        pass.dispatchWorkgroups(cfg.numHeads);
      }

      // 4. XSum(attnOut) + Q4G64 Wo + residual
      pass.setPipeline(this.pipes.xsum);
      pass.setBindGroup(0, this.xsumAttnOutBG);
      pass.dispatchWorkgroups(wgXSumAttn);

      pass.setPipeline(this.pipes.q4MatVecAdd);
      pass.setBindGroup(0, v.woBG);
      pass.dispatchWorkgroups(wgWo);

      // 5. Loop-conditioned FFN RMSNorm + XSum(norm) + On-GPU Top-K Router
      pass.setPipeline(this.pipes.norm);
      pass.setBindGroup(0, v.ffnNormBG);
      pass.dispatchWorkgroups(1);

      pass.setPipeline(this.pipes.xsum);
      pass.setBindGroup(0, this.xsumNormBG);
      pass.dispatchWorkgroups(wgXSumH);

      if (this.pipes.routerScores && v.routerScoresBG) {
        pass.setPipeline(this.pipes.routerScores);
        pass.setBindGroup(0, v.routerScoresBG);
        pass.dispatchWorkgroups(wgRouterScores);
      }
      pass.setPipeline(this.pipes.router);
      pass.setBindGroup(0, v.routerBG);
      pass.dispatchWorkgroups(1);

      // 6. Fused capped gate/up and SwiGLU, then weighted down projection into the residual.
      pass.setPipeline(this.pipes.q4ExpertGateUp);
      pass.setBindGroup(0, v.expertGateUpBG);
      pass.dispatchWorkgroups(wgGateUp);

      pass.setPipeline(this.pipes.xsum);
      pass.setBindGroup(0, this.xsumSwigluBG);
      pass.dispatchWorkgroups(wgXSumInter);

      pass.setPipeline(this.pipes.q4ExpertDown);
      pass.setBindGroup(0, v.expertDownBG);
      pass.dispatchWorkgroups(wgDown);

      if (v.savePrelude) {
        pass.setPipeline(this.pipes.copyVec);
        pass.setBindGroup(0, this.savePreludeBG);
        pass.dispatchWorkgroups(wgH128);
      }
      if (v.savePrevPass) {
        pass.setPipeline(this.pipes.copyVec);
        pass.setBindGroup(0, this.savePrevPassBG);
        pass.dispatchWorkgroups(wgH128);
      }
    }

    // Final RMSNorm + Tap 48 + XSum(norm) + Q4G64 LM Head + softcap & argmax
    pass.setPipeline(this.pipes.norm);
    pass.setBindGroup(0, this.finalNormBG);
    pass.dispatchWorkgroups(1);

    pass.setPipeline(this.pipes.copyVec);
    pass.setBindGroup(0, this.finalTapBG);
    pass.dispatchWorkgroups(wgH128);

    pass.setPipeline(this.pipes.xsum);
    pass.setBindGroup(0, this.xsumNormBG);
    pass.dispatchWorkgroups(wgXSumH);

    pass.setPipeline(this.pipes.q4MatVec);
    pass.setBindGroup(0, this.lmHeadBG);
    pass.dispatchWorkgroups(wgLmHead);

    pass.setPipeline(this.pipes.softcapArgmax);
    pass.setBindGroup(0, advanceStep ? this.softcapAdvanceBG : this.softcapStayBG);
    pass.dispatchWorkgroups(1);
  }

  /** Run 1 token in a single GPU submission, returning logits, nextToken, and DSpark 4-tap features. */
  async forwardLogitsWithTaps(
    tokenId: number,
    pos: number,
  ): Promise<{ logits: Float32Array; nextToken: number; dsparkTaps: Float32Array }> {
    validateQ4Position(this.cfg, pos);
    this.device.queue.writeBuffer(this.stepBuf, 0, new Uint32Array([tokenId >>> 0, pos >>> 0, 0, 0]));
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    this.encodeSingleTokenForward(pass, false, pos);
    pass.end();
    enc.copyBufferToBuffer(this.logitsBuf, 0, this.readbackLogitsBuf, 0, this.cfg.vocabSize * 4);
    enc.copyBufferToBuffer(this.dsparkTapsBuf, 0, this.readbackTapsBuf, 0, 4 * this.cfg.hiddenSize * 4);
    enc.copyBufferToBuffer(this.argmaxBuf, 0, this.readbackArgmaxBuf, 0, 4);
    this.device.queue.submit([enc.finish()]);

    await Promise.all([
      this.readbackLogitsBuf.mapAsync(GPUMapMode.READ),
      this.readbackTapsBuf.mapAsync(GPUMapMode.READ),
      this.readbackArgmaxBuf.mapAsync(GPUMapMode.READ),
    ]);
    const logits = new Float32Array(this.readbackLogitsBuf.getMappedRange()).slice();
    const dsparkTaps = new Float32Array(this.readbackTapsBuf.getMappedRange()).slice();
    const nextToken = new Uint32Array(this.readbackArgmaxBuf.getMappedRange())[0]!;
    this.readbackLogitsBuf.unmap();
    this.readbackTapsBuf.unmap();
    this.readbackArgmaxBuf.unmap();
    return { logits, nextToken, dsparkTaps };
  }

  /** Single-submission autonomous greedy decode benchmark (1 GPU submission + 4-byte argmax readback/tok). */
  async decodeGreedyBenchmark(
    seedToken: number,
    steps: number,
    startPos = 0,
  ): Promise<{ tokens: number[]; ttftMs: number; totalMs: number; tokPerSec: number; medianMsPerTok: number }> {
    if (!Number.isInteger(steps) || steps < 0) throw new RangeError("steps must be a nonnegative integer");
    validateQ4Position(this.cfg, startPos);
    if (steps > 0) validateQ4Position(this.cfg, startPos + steps - 1);
    this.device.queue.writeBuffer(this.stepBuf, 0, new Uint32Array([seedToken >>> 0, startPos >>> 0, 0, 0]));
    await this.device.queue.onSubmittedWorkDone();

    const tokens: number[] = [];
    const perTokMs: number[] = [];
    const t0 = performance.now();
    let ttftMs = 0;

    for (let s = 0; s < steps; s++) {
      const ts = performance.now();
      const enc = this.device.createCommandEncoder();
      const pass = enc.beginComputePass();
      this.encodeSingleTokenForward(pass, true, startPos + s);
      pass.end();
      enc.copyBufferToBuffer(this.argmaxBuf, 0, this.readbackArgmaxBuf, 0, 4);
      this.device.queue.submit([enc.finish()]);

      await this.readbackArgmaxBuf.mapAsync(GPUMapMode.READ);
      const tok = new Uint32Array(this.readbackArgmaxBuf.getMappedRange())[0]!;
      this.readbackArgmaxBuf.unmap();
      const dt = performance.now() - ts;
      if (s === 0) ttftMs = dt;
      perTokMs.push(dt);
      tokens.push(tok);
    }

    const totalMs = performance.now() - t0;
    const sorted = [...perTokMs].sort((a, b) => a - b);
    const medianMsPerTok = sorted[Math.floor(sorted.length / 2)] ?? 0;
    return {
      tokens,
      ttftMs: Number(ttftMs.toFixed(2)),
      totalMs: Number(totalMs.toFixed(2)),
      tokPerSec: Number(((steps / totalMs) * 1000).toFixed(1)),
      medianMsPerTok: Number(medianMsPerTok.toFixed(2)),
    };
  }

  /** Read back 48-slot KV & conv4 checksums grouped by prelude, middle pass 0/1/2, and postlude. */
  async readSlotGroupChecksums(filledTokens: number): Promise<SlotGroupChecksum[]> {
    const readBuf = async (src: GPUBuffer, byteLength: number) => {
      const staging = this.device.createBuffer({
        size: byteLength,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      try {
        const enc = this.device.createCommandEncoder();
        enc.copyBufferToBuffer(src, 0, staging, 0, byteLength);
        this.device.queue.submit([enc.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        const arr = staging.getMappedRange().slice(0);
        staging.unmap();
        return arr;
      } finally {
        staging.destroy();
      }
    };

    const kvDim = this.cfg.numKvHeads * this.cfg.headDim;
    const totalSlots = this.visits.length;
    const perSlotKvFloats = this.cfg.maxSeqLen * kvDim;
    const perSlotConvFloats = 3 * this.cfg.hiddenSize;

    const kvK = this.legacyKv && new Float32Array(await readBuf(this.legacyKv.k, this.legacyKv.k.size));
    const kvV = this.legacyKv && new Float32Array(await readBuf(this.legacyKv.v, this.legacyKv.v.size));
    const conv = new Float32Array(await readBuf(this.convStateBuf, totalSlots * perSlotConvFloats * 4));

    const p = this.cfg.physicalLayers / 4;
    const m = this.cfg.physicalLayers / 2;
    const groups: [string, number, number][] = [
      ["Prelude", 0, p],
      ["Middle Pass 0", p, p + m],
      ["Middle Pass 1", p + m, p + 2 * m],
      ["Middle Pass 2", p + 2 * m, p + 3 * m],
      ["Postlude", p + 3 * m, totalSlots],
    ];
    const len = Math.min(filledTokens, this.cfg.maxSeqLen) * kvDim;
    const sumPacked = async (buf: GPUBuffer, count: number) => {
      if (count === 0) return 0;
      const values = new Uint16Array(await readBuf(buf, count * 2));
      return values.reduce((sum, bits) => sum + Math.abs(fromF16Bits(bits)), 0);
    };
    const checksums: SlotGroupChecksum[] = [];
    for (const [group, start, end] of groups) {
      let kSumAbs = 0;
      let vSumAbs = 0;
      let convSumAbs = 0;
      for (let s = start; s < end; s++) {
        if (kvK && kvV) {
          const kb = s * perSlotKvFloats;
          for (let i = 0; i < len; i++) {
            kSumAbs += Math.abs(kvK[kb + i]!);
            vSumAbs += Math.abs(kvV[kb + i]!);
          }
        } else {
          const { kv } = this.visits[s]!.packedAttention!;
          const count = Math.min(len, kv.k.size / 2);
          kSumAbs += await sumPacked(kv.k, count);
          vSumAbs += await sumPacked(kv.v, count);
        }
        const cb = s * perSlotConvFloats;
        for (let i = 0; i < perSlotConvFloats; i++) convSumAbs += Math.abs(conv[cb + i]!);
      }
      checksums.push({
        group,
        slotRange: `${start}..${end - 1}`,
        kSumAbs: Number(kSumAbs.toFixed(4)),
        vSumAbs: Number(vSumAbs.toFixed(4)),
        convSumAbs: Number(convSumAbs.toFixed(4)),
      });
    }
    return checksums;
  }

  destroy(): void {
    for (const wb of this.weightBuffers) wb.buffer.destroy();
    for (const b of this.ownedBuffers) b.destroy();
  }
}
