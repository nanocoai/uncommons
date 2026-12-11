// SPDX-License-Identifier: MIT
// Zero-readback WebGPU Looped-MoE decode engine (24 physical layers x 2 loops = 48 logical depth)
// with dedicated per-loop KV cache GPUBuffers, loop-conditioned RMSNorm, RoPE, causal GQA,
// on-GPU top-k MoE router + SwiGLU expert FFN, and direct 2.2b uploadWeightShard integration.

import { uploadWeightShard, type WeightBuffer } from "../loader/gpu-buffers.ts";
import type { WeightLoadOptions, WeightShard } from "../loader/weights.ts";
import type { KvBankChecksum } from "./reference.ts";
import {
  buildLoopedSchedule,
  computeCheckpointLayout,
  type CheckpointTensorOffsets,
  type LinearMatVecKernel,
  type LoopedMoeConfig,
} from "./types.ts";

const WGSL_EMBED_LOOKUP = /* wgsl */ `
struct EmbedParams {
  embed_offset: u32,
  hidden_size: u32,
  vocab_size: u32,
  _pad: u32,
};
@group(0) @binding(0) var<uniform> params: EmbedParams;
@group(0) @binding(1) var<storage, read> step_buf: array<u32>; // [token_id, pos]
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> hidden: array<f32>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let d = gid.x;
  if (d >= params.hidden_size) { return; }
  let tok = step_buf[0] % params.vocab_size;
  hidden[d] = weights[params.embed_offset + tok * params.hidden_size + d];
}
`;

const WGSL_RMSNORM = /* wgsl */ `
struct NormParams {
  norm_offset: u32,
  hidden_size: u32,
  eps: f32,
  _pad: u32,
};
@group(0) @binding(0) var<uniform> params: NormParams;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;

var<workgroup> smem: array<f32, 128>;

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  var ss: f32 = 0.0;
  var d = tid;
  while (d < params.hidden_size) {
    let v = x_in[d];
    ss += v * v;
    d += 128u;
  }
  smem[tid] = ss;
  workgroupBarrier();
  for (var stride = 64u; stride > 0u; stride >>= 1u) {
    if (tid < stride) { smem[tid] += smem[tid + stride]; }
    workgroupBarrier();
  }
  let inv = 1.0 / sqrt(smem[0] / f32(params.hidden_size) + params.eps);
  d = tid;
  while (d < params.hidden_size) {
    y_out[d] = x_in[d] * inv * weights[params.norm_offset + d];
    d += 128u;
  }
}
`;

function buildMatVecShader(useSubgroups: boolean): string {
  const reduce = useSubgroups
    ? `let sum = subgroupAdd(acc);\n  if (valid && lane == 0u) { y_out[row] = sum; }`
    : `smem[row_in_wg * 32u + lane] = acc;
  workgroupBarrier();
  if (lane < 16u) { smem[row_in_wg * 32u + lane] += smem[row_in_wg * 32u + lane + 16u]; }
  workgroupBarrier();
  if (lane < 8u) { smem[row_in_wg * 32u + lane] += smem[row_in_wg * 32u + lane + 8u]; }
  workgroupBarrier();
  if (lane < 4u) { smem[row_in_wg * 32u + lane] += smem[row_in_wg * 32u + lane + 4u]; }
  workgroupBarrier();
  if (lane < 2u) { smem[row_in_wg * 32u + lane] += smem[row_in_wg * 32u + lane + 2u]; }
  workgroupBarrier();
  if (valid && lane == 0u) { y_out[row] = smem[row_in_wg * 32u] + smem[row_in_wg * 32u + 1u]; }`;

  return /* wgsl */ `
${useSubgroups ? "enable subgroups;" : ""}
struct MatVecParams {
  w_offset: u32,
  rows: u32,
  cols: u32,
  _pad: u32,
};
@group(0) @binding(0) var<uniform> params: MatVecParams;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> x_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;
${useSubgroups ? "" : "var<workgroup> smem: array<f32, 128>;"}

@compute @workgroup_size(32, 4, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
  let lane = lid.x;
  let row_in_wg = lid.y;
  let row = wid.x * 4u + row_in_wg;
  let valid = row < params.rows;
  var acc: f32 = 0.0;
  if (valid) {
    let base = params.w_offset + row * params.cols;
    var c = lane;
    while (c < params.cols) {
      acc += weights[base + c] * x_in[c];
      c += 32u;
    }
  }
  ${reduce}
}
`;
}

const WGSL_ROPE_KV_WRITE = /* wgsl */ `
struct RopeParams {
  num_heads: u32,
  num_kv_heads: u32,
  head_dim: u32,
  kv_layer_offset: u32,
  kv_dim: u32,
  rope_theta: f32,
  _p0: u32,
  _p1: u32,
};
@group(0) @binding(0) var<uniform> params: RopeParams;
@group(0) @binding(1) var<storage, read> step_buf: array<u32>; // [token_id, pos]
@group(0) @binding(2) var<storage, read_write> q_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> k_buf: array<f32>;
@group(0) @binding(4) var<storage, read> v_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> kv_k_bank: array<f32>;
@group(0) @binding(6) var<storage, read_write> kv_v_bank: array<f32>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let tid = gid.x;
  let half = params.head_dim / 2u;
  let pos = step_buf[1];
  let q_pairs = params.num_heads * half;
  if (tid < q_pairs) {
    let h = tid / half;
    let i = tid % half;
    let freq = 1.0 / pow(params.rope_theta, f32(2u * i) / f32(params.head_dim));
    let angle = f32(pos) * freq;
    let c = cos(angle);
    let s = sin(angle);
    let idx = h * params.head_dim + 2u * i;
    let x0 = q_buf[idx];
    let x1 = q_buf[idx + 1u];
    q_buf[idx] = x0 * c - x1 * s;
    q_buf[idx + 1u] = x0 * s + x1 * c;
  }
  let kv_pairs = params.num_kv_heads * half;
  if (tid < kv_pairs) {
    let h = tid / half;
    let i = tid % half;
    let freq = 1.0 / pow(params.rope_theta, f32(2u * i) / f32(params.head_dim));
    let angle = f32(pos) * freq;
    let c = cos(angle);
    let s = sin(angle);
    let idx = h * params.head_dim + 2u * i;
    let k0 = k_buf[idx];
    let k1 = k_buf[idx + 1u];
    let rk0 = k0 * c - k1 * s;
    let rk1 = k0 * s + k1 * c;
    k_buf[idx] = rk0;
    k_buf[idx + 1u] = rk1;
    let dst = params.kv_layer_offset + pos * params.kv_dim + idx;
    kv_k_bank[dst] = rk0;
    kv_k_bank[dst + 1u] = rk1;
    kv_v_bank[dst] = v_buf[idx];
    kv_v_bank[dst + 1u] = v_buf[idx + 1u];
  }
}
`;

const WGSL_GQA_CAUSAL_ATTN = /* wgsl */ `
struct AttnParams {
  num_heads: u32,
  num_kv_heads: u32,
  head_dim: u32,
  kv_layer_offset: u32,
  kv_dim: u32,
  inv_sqrt_d: f32,
  _p0: u32,
  _p1: u32,
};
@group(0) @binding(0) var<uniform> params: AttnParams;
@group(0) @binding(1) var<storage, read> step_buf: array<u32>; // [token_id, pos]
@group(0) @binding(2) var<storage, read> q_buf: array<f32>;
@group(0) @binding(3) var<storage, read> kv_k_bank: array<f32>;
@group(0) @binding(4) var<storage, read> kv_v_bank: array<f32>;
@group(0) @binding(5) var<storage, read_write> attn_out: array<f32>;

var<workgroup> scores: array<f32, 512>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
  let tid = lid.x;
  let qh = wid.x;
  if (qh >= params.num_heads) { return; }
  let pos = step_buf[1];
  let seq_len = pos + 1u;
  let heads_per_kv = params.num_heads / params.num_kv_heads;
  let kvh = qh / heads_per_kv;
  let q_off = qh * params.head_dim;
  let kv_head_off = kvh * params.head_dim;

  // Compute Q * K_t / sqrt(d) for all t in 0..pos
  var t = tid;
  while (t < seq_len) {
    let k_off = params.kv_layer_offset + t * params.kv_dim + kv_head_off;
    var dot: f32 = 0.0;
    for (var d = 0u; d < params.head_dim; d++) {
      dot += q_buf[q_off + d] * kv_k_bank[k_off + d];
    }
    scores[t] = dot * params.inv_sqrt_d;
    t += 64u;
  }
  workgroupBarrier();

  // Softmax normalization over 0..pos on thread 0 (tiny seq_len <= 512)
  if (tid == 0u) {
    var max_s: f32 = -1e30;
    for (var i = 0u; i < seq_len; i++) {
      if (scores[i] > max_s) { max_s = scores[i]; }
    }
    var sum_e: f32 = 0.0;
    for (var i = 0u; i < seq_len; i++) {
      let ex = exp(scores[i] - max_s);
      scores[i] = ex;
      sum_e += ex;
    }
    let inv_sum = 1.0 / max(sum_e, 1e-12);
    for (var i = 0u; i < seq_len; i++) {
      scores[i] *= inv_sum;
    }
  }
  workgroupBarrier();

  // Weighted V sum across head_dim
  var d = tid;
  while (d < params.head_dim) {
    var acc: f32 = 0.0;
    for (var i = 0u; i < seq_len; i++) {
      let v_off = params.kv_layer_offset + i * params.kv_dim + kv_head_off + d;
      acc += scores[i] * kv_v_bank[v_off];
    }
    attn_out[q_off + d] = acc;
    d += 64u;
  }
}
`;

const WGSL_RESIDUAL_ADD = /* wgsl */ `
struct ResParams { len: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<uniform> params: ResParams;
@group(0) @binding(1) var<storage, read> delta: array<f32>;
@group(0) @binding(2) var<storage, read_write> hidden: array<f32>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let d = gid.x;
  if (d >= params.len) { return; }
  hidden[d] = hidden[d] + delta[d];
}
`;

const WGSL_MOE_ROUTER_TOPK = /* wgsl */ `
struct RouterParams {
  router_offset: u32,
  hidden_size: u32,
  num_experts: u32,
  top_k: u32,
};
@group(0) @binding(0) var<uniform> params: RouterParams;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> norm_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> topk_ids: array<u32>;
@group(0) @binding(4) var<storage, read_write> topk_weights: array<f32>;

var<workgroup> r_scores: array<f32, 32>;

@compute @workgroup_size(32)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  if (tid < params.num_experts) {
    let base = params.router_offset + tid * params.hidden_size;
    var dot: f32 = 0.0;
    for (var d = 0u; d < params.hidden_size; d++) {
      dot += weights[base + d] * norm_in[d];
    }
    r_scores[tid] = dot;
  }
  workgroupBarrier();

  if (tid == 0u) {
    var used: u32 = 0u;
    var max_s: f32 = -1e30;
    var picked_s: array<f32, 8>;
    for (var k = 0u; k < params.top_k; k++) {
      var best_e: u32 = 0u;
      var best_s: f32 = -1e30;
      for (var e = 0u; e < params.num_experts; e++) {
        if ((used & (1u << e)) != 0u) { continue; }
        let sc = r_scores[e];
        if (sc > best_s) {
          best_s = sc;
          best_e = e;
        }
      }
      used |= (1u << best_e);
      topk_ids[k] = best_e;
      picked_s[k] = best_s;
      if (best_s > max_s) { max_s = best_s; }
    }
    var sum_e: f32 = 0.0;
    for (var k = 0u; k < params.top_k; k++) {
      let ex = exp(picked_s[k] - max_s);
      picked_s[k] = ex;
      sum_e += ex;
    }
    let inv_sum = 1.0 / max(sum_e, 1e-12);
    for (var k = 0u; k < params.top_k; k++) {
      topk_weights[k] = picked_s[k] * inv_sum;
    }
  }
}
`;

function buildMoeGateUpShader(useSubgroups: boolean): string {
  const reduce = useSubgroups
    ? `let g_sum = subgroupAdd(g_acc);
  let u_sum = subgroupAdd(u_acc);
  if (valid && lane == 0u) {
    let clamped = clamp(g_sum, -20.0, 20.0);
    let silu = g_sum / (1.0 + exp(-clamped));
    swiglu_out[row] = silu * u_sum;
  }`
    : `smem_g[row_in_wg * 32u + lane] = g_acc;
  smem_u[row_in_wg * 32u + lane] = u_acc;
  workgroupBarrier();
  if (lane < 16u) { smem_g[row_in_wg * 32u + lane] += smem_g[row_in_wg * 32u + lane + 16u]; smem_u[row_in_wg * 32u + lane] += smem_u[row_in_wg * 32u + lane + 16u]; }
  workgroupBarrier();
  if (lane < 8u) { smem_g[row_in_wg * 32u + lane] += smem_g[row_in_wg * 32u + lane + 8u]; smem_u[row_in_wg * 32u + lane] += smem_u[row_in_wg * 32u + lane + 8u]; }
  workgroupBarrier();
  if (lane < 4u) { smem_g[row_in_wg * 32u + lane] += smem_g[row_in_wg * 32u + lane + 4u]; smem_u[row_in_wg * 32u + lane] += smem_u[row_in_wg * 32u + lane + 4u]; }
  workgroupBarrier();
  if (lane < 2u) { smem_g[row_in_wg * 32u + lane] += smem_g[row_in_wg * 32u + lane + 2u]; smem_u[row_in_wg * 32u + lane] += smem_u[row_in_wg * 32u + lane + 2u]; }
  workgroupBarrier();
  if (valid && lane == 0u) {
    let g_sum = smem_g[row_in_wg * 32u] + smem_g[row_in_wg * 32u + 1u];
    let u_sum = smem_u[row_in_wg * 32u] + smem_u[row_in_wg * 32u + 1u];
    let clamped = clamp(g_sum, -20.0, 20.0);
    let silu = g_sum / (1.0 + exp(-clamped));
    swiglu_out[row] = silu * u_sum;
  }`;

  return /* wgsl */ `
${useSubgroups ? "enable subgroups;" : ""}
struct GateUpParams {
  gate_base: u32,
  up_base: u32,
  inter_size: u32,
  hidden_size: u32,
  k_slot: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
};
@group(0) @binding(0) var<uniform> params: GateUpParams;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> norm_in: array<f32>;
@group(0) @binding(3) var<storage, read> topk_ids: array<u32>;
@group(0) @binding(4) var<storage, read_write> swiglu_out: array<f32>;
${useSubgroups ? "" : "var<workgroup> smem_g: array<f32, 128>;\nvar<workgroup> smem_u: array<f32, 128>;"}

@compute @workgroup_size(32, 4, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
  let lane = lid.x;
  let row_in_wg = lid.y;
  let row = wid.x * 4u + row_in_wg;
  let valid = row < params.inter_size;
  let e_id = topk_ids[params.k_slot];
  let stride = params.inter_size * params.hidden_size;
  var g_acc: f32 = 0.0;
  var u_acc: f32 = 0.0;
  if (valid) {
    let g_off = params.gate_base + e_id * stride + row * params.hidden_size;
    let u_off = params.up_base + e_id * stride + row * params.hidden_size;
    var c = lane;
    while (c < params.hidden_size) {
      let x = norm_in[c];
      g_acc += weights[g_off + c] * x;
      u_acc += weights[u_off + c] * x;
      c += 32u;
    }
  }
  ${reduce}
}
`;
}

function buildMoeDownAccumShader(useSubgroups: boolean): string {
  const reduce = useSubgroups
    ? `let sum = subgroupAdd(acc);
  if (valid && lane == 0u) {
    hidden[row] = hidden[row] + route_w * sum;
  }`
    : `smem[row_in_wg * 32u + lane] = acc;
  workgroupBarrier();
  if (lane < 16u) { smem[row_in_wg * 32u + lane] += smem[row_in_wg * 32u + lane + 16u]; }
  workgroupBarrier();
  if (lane < 8u) { smem[row_in_wg * 32u + lane] += smem[row_in_wg * 32u + lane + 8u]; }
  workgroupBarrier();
  if (lane < 4u) { smem[row_in_wg * 32u + lane] += smem[row_in_wg * 32u + lane + 4u]; }
  workgroupBarrier();
  if (lane < 2u) { smem[row_in_wg * 32u + lane] += smem[row_in_wg * 32u + lane + 2u]; }
  workgroupBarrier();
  if (valid && lane == 0u) {
    let sum = smem[row_in_wg * 32u] + smem[row_in_wg * 32u + 1u];
    hidden[row] = hidden[row] + route_w * sum;
  }`;

  return /* wgsl */ `
${useSubgroups ? "enable subgroups;" : ""}
struct DownParams {
  down_base: u32,
  hidden_size: u32,
  inter_size: u32,
  k_slot: u32,
};
@group(0) @binding(0) var<uniform> params: DownParams;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> swiglu_in: array<f32>;
@group(0) @binding(3) var<storage, read> topk_ids: array<u32>;
@group(0) @binding(4) var<storage, read> topk_weights: array<f32>;
@group(0) @binding(5) var<storage, read_write> hidden: array<f32>;
${useSubgroups ? "" : "var<workgroup> smem: array<f32, 128>;"}

@compute @workgroup_size(32, 4, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
  let lane = lid.x;
  let row_in_wg = lid.y;
  let row = wid.x * 4u + row_in_wg;
  let valid = row < params.hidden_size;
  let e_id = topk_ids[params.k_slot];
  let route_w = topk_weights[params.k_slot];
  var acc: f32 = 0.0;
  if (valid) {
    let base = params.down_base + e_id * params.hidden_size * params.inter_size + row * params.inter_size;
    var c = lane;
    while (c < params.inter_size) {
      acc += weights[base + c] * swiglu_in[c];
      c += 32u;
    }
  }
  ${reduce}
}
`;
}

const WGSL_SOFTCAP_ARGMAX = /* wgsl */ `
struct LogitParams {
  vocab_size: u32,
  softcap: f32,
  advance_step: u32, // 1 = write next token + pos+1 into step_buf for autonomous decode
  _pad: u32,
};
@group(0) @binding(0) var<uniform> params: LogitParams;
@group(0) @binding(1) var<storage, read_write> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> step_buf: array<u32>;
@group(0) @binding(3) var<storage, read_write> argmax_out: array<u32>;

@compute @workgroup_size(1)
fn main() {
  var best_id: u32 = 0u;
  var best_val: f32 = -1e30;
  for (var v = 0u; v < params.vocab_size; v++) {
    var val = logits[v];
    if (params.softcap > 0.0) {
      val = params.softcap * tanh(val / params.softcap);
      logits[v] = val;
    }
    if (val > best_val) {
      best_val = val;
      best_id = v;
    }
  }
  argmax_out[0] = best_id;
  if (params.advance_step == 1u) {
    step_buf[0] = best_id;
    step_buf[1] = step_buf[1] + 1u;
  }
}
`;

async function compilePipeline(
  device: GPUDevice,
  label: string,
  code: string,
): Promise<GPUComputePipeline> {
  const module = device.createShaderModule({ label, code });
  const info = await module.getCompilationInfo();
  const errs = info.messages.filter((m) => m.type === "error");
  if (errs.length > 0) {
    throw new Error(
      `WGSL [${label}] error: ` + errs.map((e) => `L${e.lineNum}:${e.linePos} ${e.message}`).join(" | "),
    );
  }
  return device.createComputePipelineAsync({
    label,
    layout: "auto",
    compute: { module, entryPoint: "main" },
  });
}

function makeUniform(device: GPUDevice, data: ArrayBufferView, track: GPUBuffer[]): GPUBuffer {
  const buf = device.createBuffer({
    size: Math.max(16, Math.ceil(data.byteLength / 4) * 4),
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(buf, 0, data.buffer, data.byteOffset, data.byteLength);
  track.push(buf);
  return buf;
}

/** Default FP32 reference MatVec kernel implementing the pluggable LinearMatVecKernel seam. */
class DefaultFp32MatVecKernel implements LinearMatVecKernel {
  readonly label: string;
  private readonly device: GPUDevice;
  private readonly pipe: GPUComputePipeline;
  private readonly ownedUniforms: GPUBuffer[] = [];
  private readonly cache = new Map<string, { bg: GPUBindGroup; wgX: number }>();

  constructor(device: GPUDevice, pipe: GPUComputePipeline, useSubgroups: boolean) {
    this.device = device;
    this.pipe = pipe;
    this.label = `fp32_matvec(subgroups=${useSubgroups})`;
  }

  encodeMatVec(
    pass: GPUComputePassEncoder,
    params: {
      weightBuffer: GPUBuffer;
      weightFloatOffset: number;
      rows: number;
      cols: number;
      xBuffer: GPUBuffer;
      yBuffer: GPUBuffer;
    },
  ): void {
    const key = `${params.weightBuffer.label}:${params.weightFloatOffset}:${params.rows}:${params.cols}:${params.xBuffer.label}:${params.yBuffer.label}`;
    let entry = this.cache.get(key);
    if (!entry) {
      const ub = makeUniform(
        this.device,
        new Uint32Array([params.weightFloatOffset, params.rows, params.cols, 0]),
        this.ownedUniforms,
      );
      const bg = this.device.createBindGroup({
        layout: this.pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: ub } },
          { binding: 1, resource: { buffer: params.weightBuffer } },
          { binding: 2, resource: { buffer: params.xBuffer } },
          { binding: 3, resource: { buffer: params.yBuffer } },
        ],
      });
      entry = { bg, wgX: Math.ceil(params.rows / 4) };
      this.cache.set(key, entry);
    }
    pass.setPipeline(this.pipe);
    pass.setBindGroup(0, entry.bg);
    pass.dispatchWorkgroups(entry.wgX);
  }

  destroy(): void {
    for (const b of this.ownedUniforms) b.destroy();
    this.ownedUniforms.length = 0;
    this.cache.clear();
  }
}

interface BakedLogicalSlot {
  physicalLayer: number;
  loopIdx: number;
  attnNormBG: GPUBindGroup;
  wqOff: number;
  wkOff: number;
  wvOff: number;
  woOff: number;
  ropeKvBG: GPUBindGroup;
  attnBG: GPUBindGroup;
  ffnNormBG: GPUBindGroup;
  routerBG: GPUBindGroup;
  expertGateUpBGs: GPUBindGroup[];
  expertDownBGs: GPUBindGroup[];
}

export class WebGpuLoopedMoeEngine {
  readonly device: GPUDevice;
  readonly cfg: LoopedMoeConfig;
  readonly layout: CheckpointTensorOffsets;
  readonly useSubgroups: boolean;
  readonly weightBuffers: WeightBuffer[];
  readonly linearKernel: LinearMatVecKernel;

  private readonly ownedBuffers: GPUBuffer[] = [];
  private readonly kvKBanks: GPUBuffer[];
  private readonly kvVBanks: GPUBuffer[];
  private readonly stepBuf: GPUBuffer;
  private readonly hiddenBuf: GPUBuffer;
  private readonly normBuf: GPUBuffer;
  private readonly qBuf: GPUBuffer;
  private readonly kBuf: GPUBuffer;
  private readonly vBuf: GPUBuffer;
  private readonly attnOutBuf: GPUBuffer;
  private readonly projOutBuf: GPUBuffer;
  private readonly swigluBuf: GPUBuffer;
  private readonly topKIdsBuf: GPUBuffer;
  private readonly topKWeightsBuf: GPUBuffer;
  private readonly logitsBuf: GPUBuffer;
  private readonly argmaxBuf: GPUBuffer;
  private readonly readbackLogitsBuf: GPUBuffer;
  private readonly readbackArgmaxBuf: GPUBuffer;

  private readonly pipes: {
    embed: GPUComputePipeline;
    norm: GPUComputePipeline;
    ropeKv: GPUComputePipeline;
    attn: GPUComputePipeline;
    resAdd: GPUComputePipeline;
    router: GPUComputePipeline;
    gateUp: GPUComputePipeline;
    downAccum: GPUComputePipeline;
    softcapArgmax: GPUComputePipeline;
  };
  private readonly embedBG: GPUBindGroup;
  private readonly resAddBG: GPUBindGroup;
  private readonly finalNormBG: GPUBindGroup;
  private readonly softcapStayBG: GPUBindGroup;
  private readonly softcapAdvanceBG: GPUBindGroup;
  private readonly bakedSlots: BakedLogicalSlot[];

  private constructor(
    device: GPUDevice,
    cfg: LoopedMoeConfig,
    weightBuffers: WeightBuffer[],
    useSubgroups: boolean,
    linearKernel: LinearMatVecKernel,
    pipes: WebGpuLoopedMoeEngine["pipes"],
  ) {
    this.device = device;
    this.cfg = cfg;
    this.layout = computeCheckpointLayout(cfg);
    this.weightBuffers = weightBuffers;
    this.useSubgroups = useSubgroups;
    this.linearKernel = linearKernel;
    this.pipes = pipes;

    if (cfg.maxSeqLen > 512) {
      throw new RangeError(`maxSeqLen (${cfg.maxSeqLen}) exceeds WGSL workgroup attention buffer limit (512)`);
    }
    if (cfg.numExperts > 32 || cfg.topK > 8) {
      throw new RangeError(`numExperts (${cfg.numExperts}) <= 32 and topK (${cfg.topK}) <= 8 required by router shader`);
    }
    if (weightBuffers.length !== 1) {
      throw new Error(
        `FP32 single-bank engine expects 1 contiguous GPUBuffer (got ${weightBuffers.length} shards; increase maxBufferBytes or bind per-layer shards)`,
      );
    }
    if (weightBuffers[0]!.byteLength < this.layout.totalBytes) {
      throw new RangeError(
        `WeightBuffer byteLength (${weightBuffers[0]!.byteLength}) smaller than layout.totalBytes (${this.layout.totalBytes})`,
      );
    }
    const wBuf = weightBuffers[0]!.buffer;
    const h = cfg.hiddenSize;
    const kvDim = cfg.numKvHeads * cfg.headDim;
    const eInter = cfg.expertIntermediateSize;

    const mkBuf = (label: string, bytes: number, extra: GPUBufferUsageFlags = 0) => {
      const b = device.createBuffer({
        label,
        size: Math.max(16, Math.ceil(bytes / 4) * 4),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC | extra,
      });
      this.ownedBuffers.push(b);
      return b;
    };

    // Dedicated per-loop KV cache GPUBuffers (loop-0 bank & loop-1 bank strictly separated!)
    const kvBankBytes = cfg.physicalLayers * cfg.maxSeqLen * kvDim * 4;
    this.kvKBanks = Array.from({ length: cfg.loopCount }, (_, loopIdx) =>
      mkBuf(`kv_k_loop${loopIdx}`, kvBankBytes),
    );
    this.kvVBanks = Array.from({ length: cfg.loopCount }, (_, loopIdx) =>
      mkBuf(`kv_v_loop${loopIdx}`, kvBankBytes),
    );

    this.stepBuf = mkBuf("step", 16);
    this.hiddenBuf = mkBuf("hidden", h * 4);
    this.normBuf = mkBuf("norm", h * 4);
    this.qBuf = mkBuf("q", h * 4);
    this.kBuf = mkBuf("k", kvDim * 4);
    this.vBuf = mkBuf("v", kvDim * 4);
    this.attnOutBuf = mkBuf("attn_out", h * 4);
    this.projOutBuf = mkBuf("proj_out", h * 4);
    this.swigluBuf = mkBuf("swiglu", eInter * 4);
    this.topKIdsBuf = mkBuf("topk_ids", 32);
    this.topKWeightsBuf = mkBuf("topk_weights", 32);
    this.logitsBuf = mkBuf("logits", cfg.vocabSize * 4);
    this.argmaxBuf = mkBuf("argmax", 16);

    this.readbackLogitsBuf = device.createBuffer({
      label: "readback_logits",
      size: Math.max(16, cfg.vocabSize * 4),
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    this.readbackArgmaxBuf = device.createBuffer({
      label: "readback_argmax",
      size: 16,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    this.ownedBuffers.push(this.readbackLogitsBuf, this.readbackArgmaxBuf);

    const u = (view: ArrayBufferView) => makeUniform(device, view, this.ownedBuffers);

    this.embedBG = device.createBindGroup({
      layout: pipes.embed.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: u(new Uint32Array([this.layout.embedOffset, h, cfg.vocabSize, 0])) } },
        { binding: 1, resource: { buffer: this.stepBuf } },
        { binding: 2, resource: { buffer: wBuf } },
        { binding: 3, resource: { buffer: this.hiddenBuf } },
      ],
    });

    this.resAddBG = device.createBindGroup({
      layout: pipes.resAdd.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: u(new Uint32Array([h, 0, 0, 0])) } },
        { binding: 1, resource: { buffer: this.projOutBuf } },
        { binding: 2, resource: { buffer: this.hiddenBuf } },
      ],
    });

    const mkNormBG = (normOffset: number) => {
      const ab = new ArrayBuffer(16);
      const dv = new DataView(ab);
      dv.setUint32(0, normOffset, true);
      dv.setUint32(4, h, true);
      dv.setFloat32(8, cfg.rmsNormEps, true);
      dv.setUint32(12, 0, true);
      return device.createBindGroup({
        layout: pipes.norm.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u(new Uint8Array(ab)) } },
          { binding: 1, resource: { buffer: this.hiddenBuf } },
          { binding: 2, resource: { buffer: wBuf } },
          { binding: 3, resource: { buffer: this.normBuf } },
        ],
      });
    };

    this.finalNormBG = mkNormBG(this.layout.finalNormOffset);

    const mkSoftcapBG = (advance: number) => {
      const ab = new ArrayBuffer(16);
      const dv = new DataView(ab);
      dv.setUint32(0, cfg.vocabSize, true);
      dv.setFloat32(4, cfg.logitSoftcap, true);
      dv.setUint32(8, advance, true);
      dv.setUint32(12, 0, true);
      return device.createBindGroup({
        layout: pipes.softcapArgmax.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u(new Uint8Array(ab)) } },
          { binding: 1, resource: { buffer: this.logitsBuf } },
          { binding: 2, resource: { buffer: this.stepBuf } },
          { binding: 3, resource: { buffer: this.argmaxBuf } },
        ],
      });
    };
    this.softcapStayBG = mkSoftcapBG(0);
    this.softcapAdvanceBG = mkSoftcapBG(1);

    // Pre-bake all physicalLayers * loopCount (48) logical slots ONCE so decode allocates nothing
    const schedule = buildLoopedSchedule(cfg);
    this.bakedSlots = schedule.map((slot) => {
      const layerBase = this.layout.layerBaseOffset + slot.physicalLayer * this.layout.layerStrideFloats;
      const kvLayerOff = slot.physicalLayer * cfg.maxSeqLen * kvDim;
      const kvK = this.kvKBanks[slot.loopIdx]!;
      const kvV = this.kvVBanks[slot.loopIdx]!;

      const ropeAb = new ArrayBuffer(32);
      const rdv = new DataView(ropeAb);
      rdv.setUint32(0, cfg.numHeads, true);
      rdv.setUint32(4, cfg.numKvHeads, true);
      rdv.setUint32(8, cfg.headDim, true);
      rdv.setUint32(12, kvLayerOff, true);
      rdv.setUint32(16, kvDim, true);
      rdv.setFloat32(20, cfg.ropeTheta, true);
      const ropeKvBG = device.createBindGroup({
        layout: pipes.ropeKv.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u(new Uint8Array(ropeAb)) } },
          { binding: 1, resource: { buffer: this.stepBuf } },
          { binding: 2, resource: { buffer: this.qBuf } },
          { binding: 3, resource: { buffer: this.kBuf } },
          { binding: 4, resource: { buffer: this.vBuf } },
          { binding: 5, resource: { buffer: kvK } },
          { binding: 6, resource: { buffer: kvV } },
        ],
      });

      const attnAb = new ArrayBuffer(32);
      const adv = new DataView(attnAb);
      adv.setUint32(0, cfg.numHeads, true);
      adv.setUint32(4, cfg.numKvHeads, true);
      adv.setUint32(8, cfg.headDim, true);
      adv.setUint32(12, kvLayerOff, true);
      adv.setUint32(16, kvDim, true);
      adv.setFloat32(20, 1.0 / Math.sqrt(cfg.headDim), true);
      const attnBG = device.createBindGroup({
        layout: pipes.attn.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u(new Uint8Array(attnAb)) } },
          { binding: 1, resource: { buffer: this.stepBuf } },
          { binding: 2, resource: { buffer: this.qBuf } },
          { binding: 3, resource: { buffer: kvK } },
          { binding: 4, resource: { buffer: kvV } },
          { binding: 5, resource: { buffer: this.attnOutBuf } },
        ],
      });

      const routerBG = device.createBindGroup({
        layout: pipes.router.getBindGroupLayout(0),
        entries: [
          {
            binding: 0,
            resource: { buffer: u(new Uint32Array([layerBase + this.layout.relRouter, h, cfg.numExperts, cfg.topK])) },
          },
          { binding: 1, resource: { buffer: wBuf } },
          { binding: 2, resource: { buffer: this.normBuf } },
          { binding: 3, resource: { buffer: this.topKIdsBuf } },
          { binding: 4, resource: { buffer: this.topKWeightsBuf } },
        ],
      });

      const expertGateUpBGs: GPUBindGroup[] = [];
      const expertDownBGs: GPUBindGroup[] = [];
      for (let kSlot = 0; kSlot < cfg.topK; kSlot++) {
        expertGateUpBGs.push(
          device.createBindGroup({
            layout: pipes.gateUp.getBindGroupLayout(0),
            entries: [
              {
                binding: 0,
                resource: {
                  buffer: u(
                    new Uint32Array([
                      layerBase + this.layout.relExpertGate,
                      layerBase + this.layout.relExpertUp,
                      eInter,
                      h,
                      kSlot,
                      0,
                      0,
                      0,
                    ]),
                  ),
                },
              },
              { binding: 1, resource: { buffer: wBuf } },
              { binding: 2, resource: { buffer: this.normBuf } },
              { binding: 3, resource: { buffer: this.topKIdsBuf } },
              { binding: 4, resource: { buffer: this.swigluBuf } },
            ],
          }),
        );
        expertDownBGs.push(
          device.createBindGroup({
            layout: pipes.downAccum.getBindGroupLayout(0),
            entries: [
              {
                binding: 0,
                resource: {
                  buffer: u(new Uint32Array([layerBase + this.layout.relExpertDown, h, eInter, kSlot])),
                },
              },
              { binding: 1, resource: { buffer: wBuf } },
              { binding: 2, resource: { buffer: this.swigluBuf } },
              { binding: 3, resource: { buffer: this.topKIdsBuf } },
              { binding: 4, resource: { buffer: this.topKWeightsBuf } },
              { binding: 5, resource: { buffer: this.hiddenBuf } },
            ],
          }),
        );
      }

      return {
        physicalLayer: slot.physicalLayer,
        loopIdx: slot.loopIdx,
        attnNormBG: mkNormBG(layerBase + this.layout.relAttnNorm + slot.loopIdx * h),
        wqOff: layerBase + this.layout.relWq,
        wkOff: layerBase + this.layout.relWk,
        wvOff: layerBase + this.layout.relWv,
        woOff: layerBase + this.layout.relWo,
        ropeKvBG,
        attnBG,
        ffnNormBG: mkNormBG(layerBase + this.layout.relFfnNorm + slot.loopIdx * h),
        routerBG,
        expertGateUpBGs,
        expertDownBGs,
      };
    });
  }

  /** Create engine by loading a SHA-256 verified OPFS/Range WeightShard through 2.2b's uploadWeightShard. */
  static async fromWeightShard(
    device: GPUDevice,
    cfg: LoopedMoeConfig,
    shard: WeightShard,
    options: WeightLoadOptions & {
      useSubgroups?: boolean;
      linearKernel?: LinearMatVecKernel;
    } = {},
  ): Promise<WebGpuLoopedMoeEngine> {
    const weightBuffers = await uploadWeightShard(device, shard, options);
    try {
      return await WebGpuLoopedMoeEngine.fromWeightBuffers(device, cfg, weightBuffers, options);
    } catch (err) {
      for (const wb of weightBuffers) wb.buffer.destroy();
      throw err;
    }
  }

  /** Create engine directly from an in-memory Float32Array checkpoint. */
  static async fromWeights(
    device: GPUDevice,
    cfg: LoopedMoeConfig,
    weights: Float32Array,
    options: { useSubgroups?: boolean; linearKernel?: LinearMatVecKernel } = {},
  ): Promise<WebGpuLoopedMoeEngine> {
    const buffer = device.createBuffer({
      label: "weights_direct",
      size: Math.ceil(weights.byteLength / 4) * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(buffer, 0, weights.buffer, weights.byteOffset, weights.byteLength);
    try {
      return await WebGpuLoopedMoeEngine.fromWeightBuffers(
        device,
        cfg,
        [{ buffer, offset: 0, byteLength: weights.byteLength }],
        options,
      );
    } catch (err) {
      buffer.destroy();
      throw err;
    }
  }

  private static async fromWeightBuffers(
    device: GPUDevice,
    cfg: LoopedMoeConfig,
    weightBuffers: WeightBuffer[],
    options: { useSubgroups?: boolean; linearKernel?: LinearMatVecKernel } = {},
  ): Promise<WebGpuLoopedMoeEngine> {
    const useSubgroups = options.useSubgroups ?? device.features.has("subgroups");
    const [embed, norm, matvec, ropeKv, attn, resAdd, router, gateUp, downAccum, softcapArgmax] =
      await Promise.all([
        compilePipeline(device, "embed", WGSL_EMBED_LOOKUP),
        compilePipeline(device, "rmsnorm", WGSL_RMSNORM),
        compilePipeline(device, "matvec", buildMatVecShader(useSubgroups)),
        compilePipeline(device, "rope_kv", WGSL_ROPE_KV_WRITE),
        compilePipeline(device, "gqa_attn", WGSL_GQA_CAUSAL_ATTN),
        compilePipeline(device, "res_add", WGSL_RESIDUAL_ADD),
        compilePipeline(device, "moe_router", WGSL_MOE_ROUTER_TOPK),
        compilePipeline(device, "moe_gate_up", buildMoeGateUpShader(useSubgroups)),
        compilePipeline(device, "moe_down_accum", buildMoeDownAccumShader(useSubgroups)),
        compilePipeline(device, "softcap_argmax", WGSL_SOFTCAP_ARGMAX),
      ]);

    const linearKernel = options.linearKernel ?? new DefaultFp32MatVecKernel(device, matvec, useSubgroups);
    return new WebGpuLoopedMoeEngine(device, cfg, weightBuffers, useSubgroups, linearKernel, {
      embed,
      norm,
      ropeKv,
      attn,
      resAdd,
      router,
      gateUp,
      downAccum,
      softcapArgmax,
    });
  }

  resetKv(): void {
    const enc = this.device.createCommandEncoder();
    for (const b of this.kvKBanks) enc.clearBuffer(b);
    for (const b of this.kvVBanks) enc.clearBuffer(b);
    this.device.queue.submit([enc.finish()]);
  }

  /** Encode all 48 logical layers (physicalLayers x loopCount) into ONE compute pass — zero mid-layer readbacks. */
  private encodeSingleTokenForward(pass: GPUComputePassEncoder, advanceStep: boolean): void {
    const { cfg } = this;
    const wBuf = this.weightBuffers[0]!.buffer;
    const h = cfg.hiddenSize;
    const kvDim = cfg.numKvHeads * cfg.headDim;
    const wgH128 = Math.ceil(h / 128);
    const wgPairs = Math.ceil((cfg.numHeads * (cfg.headDim / 2)) / 128);
    const wgInter4 = Math.ceil(cfg.expertIntermediateSize / 4);
    const wgH4 = Math.ceil(h / 4);

    pass.setPipeline(this.pipes.embed);
    pass.setBindGroup(0, this.embedBG);
    pass.dispatchWorkgroups(wgH128);

    for (const slot of this.bakedSlots) {
      // 1. Loop-conditioned pre-attention RMSNorm
      pass.setPipeline(this.pipes.norm);
      pass.setBindGroup(0, slot.attnNormBG);
      pass.dispatchWorkgroups(1);

      // 2. Q / K / V projections via pluggable LinearMatVecKernel
      this.linearKernel.encodeMatVec(pass, { weightBuffer: wBuf, weightFloatOffset: slot.wqOff, rows: h, cols: h, xBuffer: this.normBuf, yBuffer: this.qBuf });
      this.linearKernel.encodeMatVec(pass, { weightBuffer: wBuf, weightFloatOffset: slot.wkOff, rows: kvDim, cols: h, xBuffer: this.normBuf, yBuffer: this.kBuf });
      this.linearKernel.encodeMatVec(pass, { weightBuffer: wBuf, weightFloatOffset: slot.wvOff, rows: kvDim, cols: h, xBuffer: this.normBuf, yBuffer: this.vBuf });

      // 3. RoPE + write into loop's dedicated KV bank
      pass.setPipeline(this.pipes.ropeKv);
      pass.setBindGroup(0, slot.ropeKvBG);
      pass.dispatchWorkgroups(wgPairs);

      // 4. Causal GQA over 0..pos from loop's dedicated KV bank
      pass.setPipeline(this.pipes.attn);
      pass.setBindGroup(0, slot.attnBG);
      pass.dispatchWorkgroups(cfg.numHeads);

      // 5. Output projection + residual add
      this.linearKernel.encodeMatVec(pass, { weightBuffer: wBuf, weightFloatOffset: slot.woOff, rows: h, cols: h, xBuffer: this.attnOutBuf, yBuffer: this.projOutBuf });
      pass.setPipeline(this.pipes.resAdd);
      pass.setBindGroup(0, this.resAddBG);
      pass.dispatchWorkgroups(wgH128);

      // 6. Loop-conditioned pre-FFN RMSNorm
      pass.setPipeline(this.pipes.norm);
      pass.setBindGroup(0, slot.ffnNormBG);
      pass.dispatchWorkgroups(1);

      // 7. On-GPU Top-K MoE router
      pass.setPipeline(this.pipes.router);
      pass.setBindGroup(0, slot.routerBG);
      pass.dispatchWorkgroups(1);

      // 8. Top-K SwiGLU experts (reading topKIds directly on-GPU; zero CPU readback!)
      for (let kSlot = 0; kSlot < cfg.topK; kSlot++) {
        pass.setPipeline(this.pipes.gateUp);
        pass.setBindGroup(0, slot.expertGateUpBGs[kSlot]!);
        pass.dispatchWorkgroups(wgInter4);

        pass.setPipeline(this.pipes.downAccum);
        pass.setBindGroup(0, slot.expertDownBGs[kSlot]!);
        pass.dispatchWorkgroups(wgH4);
      }
    }

    // Final RMSNorm + LM Head + optional softcap & argmax
    pass.setPipeline(this.pipes.norm);
    pass.setBindGroup(0, this.finalNormBG);
    pass.dispatchWorkgroups(1);

    this.linearKernel.encodeMatVec(pass, {
      weightBuffer: wBuf,
      weightFloatOffset: this.layout.lmHeadOffset,
      rows: cfg.vocabSize,
      cols: h,
      xBuffer: this.normBuf,
      yBuffer: this.logitsBuf,
    });

    pass.setPipeline(this.pipes.softcapArgmax);
    pass.setBindGroup(0, advanceStep ? this.softcapAdvanceBG : this.softcapStayBG);
    pass.dispatchWorkgroups(1);
  }

  /** Run 1 token in a single GPU submission and read back full logits for exact parity checks. */
  async forwardLogits(tokenId: number, pos: number): Promise<{ logits: Float32Array; nextToken: number }> {
    this.device.queue.writeBuffer(this.stepBuf, 0, new Uint32Array([tokenId >>> 0, pos >>> 0, 0, 0]));
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    this.encodeSingleTokenForward(pass, false);
    pass.end();
    enc.copyBufferToBuffer(this.logitsBuf, 0, this.readbackLogitsBuf, 0, this.cfg.vocabSize * 4);
    enc.copyBufferToBuffer(this.argmaxBuf, 0, this.readbackArgmaxBuf, 0, 4);
    this.device.queue.submit([enc.finish()]);

    await Promise.all([
      this.readbackLogitsBuf.mapAsync(GPUMapMode.READ),
      this.readbackArgmaxBuf.mapAsync(GPUMapMode.READ),
    ]);
    const logits = new Float32Array(this.readbackLogitsBuf.getMappedRange()).slice();
    const nextToken = new Uint32Array(this.readbackArgmaxBuf.getMappedRange())[0]!;
    this.readbackLogitsBuf.unmap();
    this.readbackArgmaxBuf.unmap();
    return { logits, nextToken };
  }

  /**
   * Benchmark autonomous single-submission decode: seeds `seedToken` at `startPos`, then runs `steps`
   * decode tokens (1 GPUCommandEncoder submission + 4-byte argmax readback per token).
   */
  async decodeGreedyBenchmark(
    seedToken: number,
    steps: number,
    startPos = 0,
  ): Promise<{ tokens: number[]; ttftMs: number; totalMs: number; tokPerSec: number; medianMsPerTok: number }> {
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
      this.encodeSingleTokenForward(pass, true);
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

  /** Read back loop-0 vs loop-1 KV bank checksums to prove both GPU KV banks remain populated & distinct. */
  async readKvBankChecksums(filledTokens: number): Promise<KvBankChecksum[]> {
    const kvDim = this.cfg.numKvHeads * this.cfg.headDim;
    const bankBytes = this.cfg.physicalLayers * this.cfg.maxSeqLen * kvDim * 4;
    const staging = this.device.createBuffer({
      size: bankBytes,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const out: KvBankChecksum[] = [];
    try {
      for (let loopIdx = 0; loopIdx < this.cfg.loopCount; loopIdx++) {
        const readArr = async (src: GPUBuffer) => {
          const enc = this.device.createCommandEncoder();
          enc.copyBufferToBuffer(src, 0, staging, 0, bankBytes);
          this.device.queue.submit([enc.finish()]);
          await staging.mapAsync(GPUMapMode.READ);
          const arr = new Float32Array(staging.getMappedRange()).slice();
          staging.unmap();
          return arr;
        };
        const bankK = await readArr(this.kvKBanks[loopIdx]!);
        const bankV = await readArr(this.kvVBanks[loopIdx]!);
        let kSumAbs = 0;
        let vSumAbs = 0;
        for (let l = 0; l < this.cfg.physicalLayers; l++) {
          const base = l * this.cfg.maxSeqLen * kvDim;
          const len = Math.min(filledTokens, this.cfg.maxSeqLen) * kvDim;
          for (let i = 0; i < len; i++) {
            kSumAbs += Math.abs(bankK[base + i]!);
            vSumAbs += Math.abs(bankV[base + i]!);
          }
        }
        out.push({
          loopIdx,
          kSumAbs: Number(kSumAbs.toFixed(4)),
          vSumAbs: Number(vSumAbs.toFixed(4)),
          first4K: Array.from(bankK.subarray(0, 4), (x) => Number(x.toFixed(5))),
        });
      }
    } finally {
      staging.destroy();
    }
    return out;
  }

  destroy(): void {
    this.linearKernel.destroy();
    for (const wb of this.weightBuffers) wb.buffer.destroy();
    for (const b of this.ownedBuffers) b.destroy();
  }
}
