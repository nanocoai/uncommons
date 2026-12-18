// SPDX-License-Identifier: MIT
// Moonshine Streaming Small. Four 20 ms encoder outputs per call, with bounded right context.
import { parseSafetensorsBuffer } from "../../../inference/loader/safetensors.ts";

const width = 620;
const packet = 1280;
const lookahead = 3; // layers 0, 1, 8 and 9 each read three later 20 ms states
// pack_25c39e4de85e, encoder only. Upstream revision 2c036506f23a, MIT.
const expected = "d9ba7fdf1dccf81f9cc9c1d20123dd2116060bdd0369aa4406bba153a47247dc";
type Op = (pass: GPUComputePassEncoder) => void;
type Kernel = (source: string, bindings: GPUBuffer[], x: number, y?: number) => void;

const wgsl = `
enable f16;
enable subgroups;
alias Vec = array<vec4<f32>>;
alias Row = array<f32>;
struct Cursor { first: i32, end: i32 }
`;

// Compute four successive time positions from one read of each weight.
// A five-tap stride-two convolution uses a packed [output, tap, input] matrix.
function dense(
  op: Kernel,
  x: GPUBuffer,
  w: GPUBuffer,
  y: GPUBuffer,
  inputs: number,
  outputs: number,
  {
    bias,
    add,
    frames = 4,
    taps = 1,
    activation = "",
    history = false,
  }: {
    bias?: GPUBuffer;
    add?: GPUBuffer;
    frames?: number;
    taps?: number;
    activation?: "silu" | "gelu" | "";
    history?: boolean;
  } = {},
) {
  const args = [x, w, y];
  const stride = ((taps === 1 ? 1 : 2) * inputs) / 4;
  const size = (inputs * taps) / 4;
  const a = activation === "silu" ? "v / (1.0 + exp(-v))" : activation ? "gelu(v)" : "v";
  op(
    `
@group(0) @binding(0) var<storage,read> x: Vec;
@group(0) @binding(1) var<storage,read> weights: array<vec4<f16>>;
@group(0) @binding(2) var<storage,read_write> y: Row;
${bias ? `@group(0) @binding(${args.push(bias) - 1}) var<storage,read> bias: Row;` : ""}
${add ? `@group(0) @binding(${args.push(add) - 1}) var<storage,read> residual: Row;` : ""}
fn gelu(x: f32) -> f32 {
  let u = abs(x) * 0.7071067811865476;
  let t = 1.0 / (1.0 + 0.3275911 * u);
  let p = ((((1.061405429*t - 1.453152027)*t + 1.421413741)*t - 0.284496736)*t + 0.254829592)*t;
  return x * 0.5 * (1.0 + sign(x) * (1.0 - p * exp(-u*u)));
}
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(subgroup_invocation_id) lane: u32) {
  let begin = g.y * 4u;
  var sums = vec4f(0.0);
  for (var i = lane; i < ${size}u; i += 32u) {
    let w = vec4f(weights[g.x * ${size}u + i]);
    let base = begin * ${stride}u + i;
    sums += vec4f(dot(w,x[base]),dot(w,x[base+${stride}u]),
                  dot(w,x[base+${2 * stride}u]),dot(w,x[base+${3 * stride}u]));
  }
  let s = subgroupAdd(sums);
  if (lane < 4u) {
    let idx = (begin + lane) * ${outputs}u + g.x;
    let v = s[lane]${bias ? " + bias[g.x]" : ""};
    y[idx + ${history ? 4 * outputs : 0}u] = ${a}${add ? " + residual[idx]" : ""};
  }
}`,
    args,
    outputs,
    frames / 4,
  );
}

function norm(op: Kernel, x: GPUBuffer, gamma: GPUBuffer, y: GPUBuffer) {
  op(
    `
@group(0) @binding(0) var<storage,read> x: Row;
@group(0) @binding(1) var<storage,read> gamma: Row;
@group(0) @binding(2) var<storage,read_write> y: Row;
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(subgroup_invocation_id) lane: u32) {
  let base = g.x * 620u;
  var a = 0.0;
  for (var i = lane; i < 620u; i += 32u) { a += x[base+i]; }
  let mean = subgroupAdd(a) / 620.0;
  var b = 0.0;
  for (var i = lane; i < 620u; i += 32u) {
    let t = x[base+i] - mean;
    b += t * t;
  }
  let s = inverseSqrt(subgroupAdd(b) / 620.0 + 1e-5);
  for (var i = lane; i < 620u; i += 32u) {
    y[base+i] = (x[base+i]-mean)*s*(1.0+gamma[i]);
  }
}`,
    [x, gamma, y],
    4,
  );
}

// Preserve the four rows immediately preceding the next convolution.
function roll(op: Kernel, buf: GPUBuffer, n: number, frames: number) {
  op(
    `
@group(0) @binding(0) var<storage,read_write> x: Vec;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x < ${n}u) { x[g.x] = x[g.x + ${(frames * n) / 4}u]; }
}`,
    [buf],
    Math.ceil(n / 64),
  );
}

// Each ring row contains the original residual and 8 × 64 entries for each of Q, K, V.
// 32 slots cover the 15 preceding positions, the query, up to 3 future positions
// and the other 3 members of the four-row dispatch. Reads use absolute valid positions.
function attend(
  op: Kernel,
  cursor: GPUBuffer,
  history: GPUBuffer,
  x: GPUBuffer,
  qkv: GPUBuffer,
  result: GPUBuffer,
  skip: GPUBuffer,
  lag: number,
  right: number,
) {
  op(
    `
@group(0) @binding(0) var<uniform> cursor: Cursor;
@group(0) @binding(1) var<storage,read> x: Vec;
@group(0) @binding(2) var<storage,read> qkv: Vec;
@group(0) @binding(3) var<storage,read_write> ring: Vec;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let k = g.x;
  if (k >= 539u) { return; }
  let t = cursor.first + i32(g.y) - ${lag};
  let base = (u32(t) & 31u) * 539u;
  if (k < 155u) { ring[base+k] = x[g.y*155u+k]; }
  else { ring[base+k] = qkv[g.y*384u+(k-155u)]; }
}`,
    [cursor, x, qkv, history],
    9,
    4,
  );
  op(
    `
@group(0) @binding(0) var<uniform> cursor: Cursor;
@group(0) @binding(1) var<storage,read> ring: array<vec2<f32>>;
@group(0) @binding(2) var<storage,read_write> dst: array<vec2<f32>>;
@group(0) @binding(3) var<storage,read_write> residual: array<vec2<f32>>;
fn start(t: i32) -> u32 { return (u32(t) & 31u) * 1078u; }
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(subgroup_invocation_id) lane: u32) {
  let t = cursor.first + i32(g.y) - ${lag + right};
  let offset = g.x*32u + lane;
  for (var i = offset; i < 310u; i += 256u) {
    residual[g.y*310u+i] = ring[start(t)+i];
  }
  var val = vec2f(0.0);
  var peak = -3.402823e38;
  var total = 0.0;
  let q = ring[start(t)+310u+offset];
  if (t >= 0 && t < cursor.end) {
    let hi = min(cursor.end, t + ${right + 1});
    for (var u = max(0,t-15); u < hi; u++) {
      let k = start(u) + 566u + offset;
      let score = subgroupAdd(dot(q,ring[k])) * 0.125;
      let m = max(score,peak);
      let a = exp(peak-m);
      let b = exp(score-m);
      val = a*val + b*ring[k+256u];
      total = a*total + b;
      peak = m;
    }
  }
  dst[g.y*256u+offset] = val / max(total,1e-20);
}`,
    [cursor, history, result, skip],
    8,
    4,
  );
}

/**
 * 16 kHz mono input. Stream each 1280-sample packet once, including caller-side framing.
 * The first three calls to step() return null. Subsequent calls return four time-ordered
 * 620-wide states. Await flush() once at the end for the remaining states without inserting
 * silence into the attention window. Reset between recordings. Serialize all calls.
 * The caller retains its WebGPU device. Dispose the encoder when the session ends.
 */
export async function createMoonshineEncoder(device: GPUDevice, checkpoint: Uint8Array) {
  if (
    !device.features.has("subgroups") ||
    !device.features.has("shader-f16") ||
    device.adapterInfo.subgroupMinSize !== 32 ||
    device.adapterInfo.subgroupMaxSize !== 32
  )
    throw Error("Moonshine requires WebGPU with 32-lane subgroups and shader-f16");
  if (checkpoint.byteLength !== 102568620) throw Error("Wrong Moonshine checkpoint length");
  const bytes =
    checkpoint.buffer instanceof ArrayBuffer && checkpoint.byteOffset % 2 === 0
      ? (checkpoint as Uint8Array<ArrayBuffer>)
      : checkpoint.slice();
  const key = Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)), (v) =>
    v.toString(16).padStart(2, "0"),
  ).join("");
  if (key !== expected) throw Error("Unknown Moonshine Streaming Small encoder");
  const { tensors } = parseSafetensorsBuffer(bytes);
  const buffers: GPUBuffer[] = [];
  const ops: Op[] = [];
  const pipelines = new Map<string, GPUComputePipeline>();
  const dispose = () => {
    for (const b of buffers.splice(0)) b.destroy();
  };
  function alloc(size: number, usage = GPUBufferUsage.STORAGE as number, data?: ArrayBufferView) {
    const b = device.createBuffer({ size, usage, mappedAtCreation: !!data });
    buffers.push(b);
    if (data) {
      new Uint8Array(b.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
      b.unmap();
    }
    return b;
  }
  function tensor(name: string, shape: number[]) {
    const t = tensors.get(name);
    if (!t || t.dtype !== (shape.length < 2 ? "F32" : "F16") || t.shape.join() !== shape.join())
      throw Error("Missing or invalid Moonshine tensor " + name);
    return bytes.subarray(t.fileOffset, t.fileOffset + t.byteLength);
  }
  const upload = (data: ArrayBufferView) => alloc(data.byteLength, GPUBufferUsage.STORAGE, data);
  const f32 = (name: string, n: number) => upload(tensor(name, [n]));
  const matrix = (name: string, out: number, input: number) => upload(tensor(name, [out, input]));
  function convolution(name: string, out: number, input: number) {
    const raw = tensor(name, [out, input, 5]);
    const w = new Uint16Array(raw.buffer, raw.byteOffset, raw.byteLength / 2);
    const data = new Uint16Array(w.length);
    for (let o = 0; o < out; o++)
      for (let i = 0; i < input; i++) {
        const pos = (o * input + i) * 5;
        for (let k = 0; k < 5; k++) data[(o * 5 + k) * input + i] = w[pos + k]!;
      }
    return upload(data);
  }
  const op: Kernel = (source, bindings, x, y = 1) => {
    let p = pipelines.get(source);
    if (!p) {
      p = device.createComputePipeline({
        layout: "auto",
        compute: { module: device.createShaderModule({ code: wgsl + source }), entryPoint: "main" },
      });
      pipelines.set(source, p);
    }
    const pipeline = p;
    const group = device.createBindGroup({
      layout: p.getBindGroupLayout(0),
      entries: bindings.map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    ops.push((pass) => {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(x, y);
    });
  };
  try {
    const k = tensor("embedder.comp.log_k", []);
    const gain = Math.exp(new DataView(k.buffer, k.byteOffset, 4).getFloat32(0, true));
    const input = alloc(packet * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const cursor = alloc(8, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const stateUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    const a = alloc(20 * width * 4, stateUsage);
    const b = alloc(12 * width * 2 * 4, stateUsage);
    const scratch = (n: number) => alloc(4 * n * 4);
    const x = scratch(width);
    const hidden = scratch(width);
    const projected = scratch(1536);
    const attention = scratch(512);
    const skip = scratch(width);
    const add = scratch(width);
    const wide = scratch(2480);
    const out = alloc(width * 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    const read = alloc(width * 16, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
    dense(op, input, matrix("embedder.linear.weight", 620, 80), a, 80, 620, {
      frames: 16,
      activation: "silu",
      history: true,
    });
    dense(op, a, convolution("embedder.conv1.weight", 1240, 620), b, 620, 1240, {
      frames: 8,
      taps: 5,
      bias: f32("embedder.conv1.bias", 1240),
      activation: "silu",
      history: true,
    });
    dense(op, b, convolution("embedder.conv2.weight", 620, 1240), x, 1240, 620, {
      taps: 5,
      bias: f32("embedder.conv2.bias", 620),
    });
    roll(op, a, 620, 16);
    roll(op, b, 1240, 8);

    let lag = 0;
    for (let i = 0; i < 10; i++) {
      const right = i < 2 || i >= 8 ? 3 : 0;
      const key = "layers." + i + ".";
      const w = new Uint8Array(1536 * 620 * 2);
      for (const [j, name] of ["q", "k", "v"].entries())
        w.set(tensor(key + "self_attn." + name + "_proj.weight", [512, 620]), j * 512 * 620 * 2);
      const history = alloc(32 * (width + 1536) * 4);
      norm(op, x, f32(key + "input_layernorm.gamma", 620), hidden);
      dense(op, hidden, upload(w), projected, 620, 1536);
      attend(op, cursor, history, x, projected, attention, skip, lag, right);
      dense(op, attention, matrix(key + "self_attn.o_proj.weight", 620, 512), add, 512, 620, { add: skip });
      norm(op, add, f32(key + "post_attention_layernorm.gamma", 620), hidden);
      dense(op, hidden, matrix(key + "mlp.fc1.weight", 2480, 620), wide, 620, 2480, {
        bias: f32(key + "mlp.fc1.bias", 2480),
        activation: "gelu",
      });
      dense(op, wide, matrix(key + "mlp.fc2.weight", 620, 2480), x, 2480, 620, {
        bias: f32(key + "mlp.fc2.bias", 620),
        add,
      });
      lag += right;
    }
    norm(op, x, f32("final_norm.gamma", 620), out);
    if (lag !== 4 * lookahead) throw Error("Moonshine timing mismatch");

    let tick = 0,
      length = 0;
    let busy = false,
      closed = false,
      failed = false;
    const zeros = new Float32Array(packet);
    function available() {
      if (busy || !buffers.length) throw Error("Moonshine encoder is busy or disposed");
    }
    function begin() {
      available();
      if (closed || failed) throw Error("Reset the Moonshine encoder for a new utterance");
      busy = true;
    }
    async function advance(samples?: Float32Array) {
      const pcm = samples ?? zeros;
      const prepared = new Float32Array(packet);
      for (let start = 0; start < packet; start += 80) {
        let sum = 0,
          power = 0;
        for (let j = start; j < start + 80; j++) sum += pcm[j]!;
        const mean = sum / 80;
        for (let j = start; j < start + 80; j++) power += (pcm[j]! - mean) ** 2;
        const scale = gain / Math.sqrt(power / 80 + 1e-6);
        for (let j = start; j < start + 80; j++) prepared[j] = Math.asinh((pcm[j]! - mean) * scale);
      }
      if (samples) length++;
      device.queue.writeBuffer(input, 0, prepared);
      device.queue.writeBuffer(cursor, 0, new Int32Array([4 * tick, 4 * length]));
      const command = device.createCommandEncoder();
      if (!tick) {
        command.clearBuffer(a);
        command.clearBuffer(b);
      }
      const pass = command.beginComputePass();
      for (const submit of ops) submit(pass);
      pass.end();
      const valid = tick >= lookahead;
      if (valid) command.copyBufferToBuffer(out, 0, read, 0, width * 16);
      device.queue.submit([command.finish()]);
      tick++;
      if (!valid) {
        await device.queue.onSubmittedWorkDone();
        return null;
      }
      await read.mapAsync(GPUMapMode.READ);
      try {
        const result = new Float32Array(read.getMappedRange()).slice();
        if (!result.every(Number.isFinite)) throw Error("Non-finite Moonshine state");
        return result;
      } finally {
        read.unmap();
      }
    }
    return {
      lookaheadMs: lookahead * 80,
      // 80 ms of contiguous mono 16 kHz audio. Each output is four successive
      // 620-wide states. No output is final until the three right-context packets arrive.
      async step(pcm: Float32Array) {
        if (!(pcm instanceof Float32Array) || pcm.length !== packet || !pcm.every(Number.isFinite))
          throw Error("Expected 1280 finite audio samples");
        begin();
        try {
          return await advance(pcm);
        } catch (err) {
          failed = true;
          throw err;
        } finally {
          busy = false;
        }
      },
      // No acoustic silence is appended. The right window is clipped at the last real state.
      async flush() {
        begin();
        closed = true;
        const tail: Float32Array[] = [];
        try {
          while (length && tick < length + lookahead) {
            const frame = await advance();
            if (frame) tail.push(frame);
          }
          return tail;
        } finally {
          busy = false;
        }
      },
      reset() {
        available();
        tick = length = 0;
        closed = failed = false;
      },
      dispose,
    };
  } catch (error) {
    dispose();
    throw error;
  }
}
