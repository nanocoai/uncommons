// SPDX-License-Identifier: Apache-2.0
// Adapted from blixt/phonon (Copyright 2026 Blixt, rev 36e7e5ef).
// Uncommons changes: codec kernels only, one unnormalized Mimi v18 frame at a time.
// The WebGPU backend (graph.ts): each op is a pipeline, its bindings and a dispatch over one
// weight buffer. Buffers and bind groups are allocated once per decoder. Pipelines compile in the background (`ready`), each with a layout read from its
// shader's own declarations, so bind groups exist before the compile ends.
import { Codec, FRAME } from "./codec.ts";
import * as K from "./mimi-wgsl.ts";
import type { Tensor } from "./checkpoint.ts";
import type * as G from "./graph.ts";

// WebGPU's flag values: TypeScript's DOM types lack the constants' globals.
const STORAGE = 0x80;
const UNIFORM = 0x40;
const COPY_DST = 0x08;
const COPY_SRC = 0x04;
const MAP_READ = 0x01;
const COMPUTE = 0x4;

// Peak for a single 16-row chunk, including split-K.
const SCRATCH = 1024 * 1024;

interface Pipe {
  layout: GPUBindGroupLayout;
  pipeline: GPUComputePipeline | null;
}
interface Op {
  pipe: Pipe;
  bindGroup: GPUBindGroup;
  groups: [number, number, number];
}
type Binding = GPUBuffer | GPUBufferBinding;

function encode(enc: GPUCommandEncoder, ops: Op[]) {
  const pass = enc.beginComputePass();
  for (const o of ops) {
    pass.setPipeline(o.pipe.pipeline!);
    pass.setBindGroup(0, o.bindGroup);
    pass.dispatchWorkgroups(...o.groups);
  }
  pass.end();
}

/** A shader's bind group layout, from its `@binding(i) var<storage|uniform, ...>` lines. */
function layoutOf(device: GPUDevice, code: string): GPUBindGroupLayout {
  const entries = [
    ...code.matchAll(/@binding\((\d+)\) var<(storage|uniform)(?:, (read_write|read))?>/g),
  ].map(([, b, kind, access]): GPUBindGroupLayoutEntry => ({
    binding: Number(b),
    visibility: COMPUTE,
    buffer: {
      type:
        kind === "uniform" ? "uniform" : access === "read_write" ? "storage" : "read-only-storage",
    },
  }));
  return device.createBindGroupLayout({ entries });
}

/** A residual into the output itself reads the output (one buffer cannot be bound twice). */
function residual(res: G.Residual, rbuf: GPUBuffer | undefined, ybuf: GPUBuffer) {
  return rbuf === ybuf ? { res: `${res}_y` as G.Residual, rbuf: undefined } : { res, rbuf };
}

class Staging implements G.Staging {
  readonly buf: GPUBuffer;
  constructor(device: GPUDevice, bytes: number) {
    this.buf = device.createBuffer({ size: bytes, usage: COPY_DST | MAP_READ });
  }
  map() {
    return this.buf.mapAsync(MAP_READ);
  }
  range() {
    return this.buf.getMappedRange();
  }
  unmap() {
    this.buf.unmap();
  }
}

class Encoder implements G.Encoder<GPUBuffer, Op> {
  private readonly device: GPUDevice;
  readonly raw: GPUCommandEncoder;
  constructor(device: GPUDevice) {
    this.device = device;
    this.raw = device.createCommandEncoder();
  }
  run(ops: Op[]) {
    if (ops.length) encode(this.raw, ops);
  }
  copy(src: GPUBuffer, so: number, dst: GPUBuffer, dO: number, bytes: number) {
    this.raw.copyBufferToBuffer(src, so, dst, dO, bytes);
  }
  clear(buf: GPUBuffer, offset: number, bytes: number) {
    this.raw.clearBuffer(buf, offset, bytes);
  }
  read(src: GPUBuffer, so: number, dst: G.Staging, dO: number, bytes: number) {
    this.raw.copyBufferToBuffer(src, so, (dst as Staging).buf, dO, bytes);
  }
  submit() {
    this.device.queue.submit([this.raw.finish()]);
  }
}

class GpuGraph implements G.CodecGraph<GPUBuffer, Op> {
  readonly device: GPUDevice;
  readonly weights: GPUBuffer;
  readonly state: GPUBuffer;
  /** Bound where a kernel's binding goes unused. */
  readonly zero: GPUBuffer;
  private readonly tensors: Record<string, Tensor>;
  private readonly pipes = new Map<string, Pipe>();
  private readonly compiling: Promise<void>[] = [];
  private scratchBuf: GPUBuffer | null = null;

  constructor(
    device: GPUDevice,
    model: { blob: Uint8Array<ArrayBuffer>; tensors: Record<string, Tensor> },
    private readonly owned: GPUBuffer[],
  ) {
    this.device = device;
    this.tensors = model.tensors;
    this.weights = this.buffer(model.blob.byteLength, model.blob);
    this.state = this.buffer(32);
    this.zero = this.buffer(256);
  }

  buffer(size: number, data?: ArrayBufferView<ArrayBuffer>) {
    const b = this.device.createBuffer({
      size: Math.max(256, Math.ceil(size / 256) * 256),
      usage: STORAGE | COPY_DST | COPY_SRC,
    });
    this.owned.push(b);
    if (data) this.write(b, 0, data);
    return b;
  }
  write(buf: GPUBuffer, offset: number, data: ArrayBufferView<ArrayBuffer>) {
    this.device.queue.writeBuffer(buf, offset, data.buffer, data.byteOffset, data.byteLength);
  }
  encoder() {
    return new Encoder(this.device);
  }
  staging(bytes: number) {
    const dst = new Staging(this.device, bytes);
    this.owned.push(dst.buf);
    return dst;
  }
  /** A uniform of a kernel's `fields` (mimi-wgsl.ts UNIFORMS), 0 where `values` has none. */
  u<F extends K.Fields>(fields: F, values: Partial<Record<F[number], number>>) {
    const given: Partial<Record<string, number>> = values;
    const words = new Uint32Array(Math.max(4, Math.ceil(fields.length / 4) * 4));
    fields.forEach((f, i) => (words[i] = given[f] ?? 0));
    const b = this.device.createBuffer({ size: words.byteLength, usage: UNIFORM | COPY_DST });
    this.owned.push(b);
    this.device.queue.writeBuffer(b, 0, words);
    return b;
  }
  private tensor(name: string): Tensor {
    const t = this.tensors[name];
    if (!t) throw new Error(`No tensor ${name}`);
    return t;
  }
  /** An f16 tensor's offset in halves. */
  half(name: string) {
    const t = this.tensor(name);
    if (t.scales !== undefined) throw new Error(`${name} is int8`);
    return t.offset / 2;
  }
  /** A tensor's offset in u32 words, and its scales' offset in halves (int8 only). */
  words(name: string) {
    const t = this.tensor(name);
    return {
      wo: t.offset / 4,
      wso: t.scales === undefined ? 0 : t.scales / 2,
      q8: t.scales !== undefined,
    };
  }
  /** An int8 tensor's offsets, for the kernels that only read int8. */
  q8(name: string) {
    const w = this.words(name);
    if (!w.q8) throw new Error(`${name} is not int8`);
    return w;
  }
  /** Resolves when all pipelines have compiled. */
  async ready() {
    while (this.compiling.length) await Promise.all(this.compiling.splice(0));
  }
  op(code: string, bindings: Binding[], groups: [number, number, number]): Op {
    let pipe = this.pipes.get(code);
    if (!pipe) {
      const layout = layoutOf(this.device, code);
      const p: Pipe = { layout, pipeline: null };
      this.compiling.push(
        this.device
          .createComputePipelineAsync({
            layout: this.device.createPipelineLayout({ bindGroupLayouts: [layout] }),
            compute: { module: this.device.createShaderModule({ code }), entryPoint: "main" },
          })
          .then((pipeline) => {
            p.pipeline = pipeline;
          }),
      );
      this.pipes.set(code, p);
      pipe = p;
    }
    const bindGroup = this.device.createBindGroup({
      layout: pipe.layout,
      entries: bindings.map((b, i) => ({
        binding: i,
        resource: b instanceof GPUBuffer ? { buffer: b } : b,
      })),
    });
    return { pipe, bindGroup, groups };
  }
  /** Split-K partials. Dispatches run in order, so every GEMM's partials share one buffer. */
  private scratch(bytes: number): GPUBufferBinding {
    if (bytes > SCRATCH) throw new Error(`Split-K partials of ${bytes} bytes`);
    this.scratchBuf ??= this.buffer(SCRATCH);
    return { buffer: this.scratchBuf, offset: 0, size: Math.ceil(bytes / 256) * 256 };
  }

  gemm(xbuf: GPUBuffer, wname: string, ybuf: GPUBuffer, o: G.Gemm<GPUBuffer>): Op[] {
    const { M, K: k, N: n, load = "linear", conv, yo = 0, ro = 0, gate } = o;
    const { res, rbuf } = residual(o.res ?? "none", o.rbuf, ybuf);
    const w = this.words(wname);
    const phases = load === "convT" ? conv!.stride! : 1;
    // Row tiles are capped at 4, so long inputs share the split counts of shorter ones.
    const tiles = Math.ceil(n / 64) * Math.min(4, Math.ceil(M / 64)) * phases;
    const splits = Math.max(1, Math.min(Math.floor(160 / tiles), Math.floor(k / 128)));
    const groups: [number, number, number] = [
      Math.ceil(n / 64),
      Math.ceil(M / 64),
      phases * splits,
    ];
    const bo = o.bias ? this.half(o.bias) : 0;
    const shape = { K: k, N: n, load, conv, q8: w.q8, gate };
    const P = K.UNIFORMS.gemm;
    if (splits === 1) {
      const code = K.gemm({ ...shape, act: o.act, bias: !!o.bias, res });
      return [
        this.op(
          code,
          [
            xbuf,
            this.weights,
            ybuf,
            rbuf ?? this.zero,
            this.u(P, { M, yo, ro, wo: w.wo, bo, wso: w.wso }),
            this.state,
          ],
          groups,
        ),
      ];
    }
    const rowsOut = M * phases;
    const part = this.scratch(splits * rowsOut * n * 4);
    return [
      this.op(
        K.gemm({ ...shape, splits }),
        [
          xbuf,
          this.weights,
          part,
          this.zero,
          this.u(P, { M, rows: rowsOut, wo: w.wo, wso: w.wso }),
          this.state,
        ],
        groups,
      ),
      this.op(
        K.gemmReduce({ N: n, splits, act: o.act, bias: !!o.bias, res, gate }),
        [
          part,
          ybuf,
          this.weights,
          rbuf ?? this.zero,
          this.u(K.UNIFORMS.gemmReduce, { rows: rowsOut, yo, ro, stride: rowsOut, bo }),
          this.state,
        ],
        [Math.ceil((rowsOut * n) / 256), 1, 1],
      ),
    ];
  }

  layernorm(x: GPUBuffer, y: GPUBuffer, rows: number, w: string, b: string, eps: string, gate: G.Gate): Op {
    return this.op(
      K.layernorm({ eps, gate }),
      [x, y, this.weights, this.u(K.UNIFORMS.layernorm, { go: this.half(w), bo: this.half(b) }), this.state],
      [rows, 1, 1],
    );
  }

  ropeKV(qkv: GPUBuffer, q: GPUBuffer, kc: GPUBuffer, vc: GPUBuffer, at: G.Rows, o: { theta: string; cache: G.Cache }): Op {
    return this.op(K.ropeKV({ theta: o.theta, cache: o.cache }), [qkv, q, kc, vc, this.state, this.u(K.UNIFORMS.rows, at)], [at.rows, 1, 1]);
  }

  attention(q: GPUBuffer, kc: GPUBuffer, vc: GPUBuffer, out: GPUBuffer, at: G.Rows, o: { cache: G.Cache }): Op {
    return this.op(
      K.attention({ cache: o.cache }),
      [q, kc, vc, out, this.state, this.u(K.UNIFORMS.rows, at)],
      [Math.ceil(at.rows / 16), 8, 1],
    );
  }

  upsample(lats: GPUBuffer, y: GPUBuffer, T: number): Op {
    const up = this.q8("up");
    if (T !== 16) throw new RangeError("Mimi v18 expects one frame");
    return this.op(
      K.upsample(),
      [
        lats,
        this.weights,
        y,
        this.u(K.UNIFORMS.upsample, { T, wo: up.wo, wso: up.wso }),
        this.state,
      ],
      [(T * 512) / 256, 1, 1],
    );
  }

  shiftRows(stages: G.Stage<GPUBuffer>[], T: number): Op {
    return this.op(
      K.shiftRows(stages),
      [...stages.map((st) => st.buf), this.u(K.UNIFORMS.shiftRows, { T })],
      [Math.ceil(stages.reduce((n, st) => n + st.ctx * st.ch, 0) / 256), 1, 1],
    );
  }
}

// The v18 preview ships one immutable manifest and a codec-only Q8 binary.
// Check the original bytes before parsing offsets or allocating on a shared device.
const ASSETS = {
  manifest: "ae909b42e2f33bc468e0e255325e59e27f467c400c613baad88584466b8f43c9",
  binary: "24dff50bb88c7929aadf515a7a74b724f593c4d0625a44c961ab1531d5941ca1",
};

async function verify(data: Uint8Array<ArrayBuffer>, hash: string) {
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", data));
  const hex = Array.from(digest, (v) => v.toString(16).padStart(2, "0")).join("");
  if (hex !== hash) throw new Error("Mimi v18 checkpoint mismatch");
}

/**
 * Open a single mono 24 kHz stream from the codec bytes of pack_f2d5f84ca644.
 * Input is one unnormalized V10 latent. Each call resolves to 1,920 owned samples.
 * Await one frame at a time. Reset invalidates an outstanding frame immediately.
 * Close releases only the decoder's buffers. The caller owns the device.
 */
export async function openMimiV18Gpu(
  device: GPUDevice, manifestBytes: Uint8Array, binary: Uint8Array,
) {
  if (manifestBytes.byteLength !== 4480 || binary.byteLength !== 11491328) {
    throw new RangeError("Mimi v18 checkpoint size mismatch");
  }
  const meta = new Uint8Array(manifestBytes);
  const blob = new Uint8Array(binary);
  await Promise.all([verify(meta, ASSETS.manifest), verify(blob, ASSETS.binary)]);
  const { tensors } = JSON.parse(new TextDecoder().decode(meta)) as { tensors: Record<string, Tensor> };

  const owned: GPUBuffer[] = [];
  let closed = false, busy = false, fault = false, turn = 0, frame = 0;
  function close() {
    if (closed) return;
    closed = true;
    turn++;
    for (const b of owned) b.destroy();
    owned.length = 0;
  }

  // Pop before any yield. Other users may submit on this device while pipelines compile.
  function build() {
    const g = new GpuGraph(device, { blob, tensors }, owned);
    const latents = g.buffer(2 * 32 * 4);
    // 1920 f32 PCM samples + 1 optional f32 EOS logit for single-submit GPU handoff.
    const pcm = g.staging((FRAME + 1) * 4);
    const net = new Codec<GPUBuffer, Op>(g, latents, 1);
    return { g, latents, pcm, net };
  }
  try {
    device.pushErrorScope("out-of-memory");
    device.pushErrorScope("validation");
    let built: ReturnType<typeof build>;
    let validation: Promise<GPUError | null>, memory: Promise<GPUError | null>;
    try {
      built = build();
    } finally {
      validation = device.popErrorScope();
      memory = device.popErrorScope();
    }
    const { g, latents, pcm, net } = built;
    const [error, oom] = await Promise.all([validation, memory, g.ready()]);
    if (error || oom) throw new Error((error ?? oom)!.message);
    const bytes = owned.reduce((n, b) => n + b.size, 0);
    function reset() {
      if (closed) throw new Error("Closed Mimi v18 stream");
      turn++;
      frame = 0;
      fault = true;
      const cmd = g.encoder();
      net.reset(cmd);
      cmd.clear(latents, 0, latents.size);
      cmd.submit();
      fault = false;
    }
    async function decodeFrame(z: Float32Array): Promise<Float32Array> {
      if (closed || busy || fault) throw new Error("Mimi v18 stream unavailable");
      if (!(z instanceof Float32Array) || z.length !== 32 || !z.every(Number.isFinite)) {
        throw new RangeError("Expected 32 finite Mimi v18 latent values");
      }
      if (frame >= 0x10000000) throw new RangeError("Mimi v18 position overflow");
      const epoch = turn;
      busy = true;
      let mapped = false;
      try {
        // Only the just-arrived latent and its predecessor enter the upsampler.
        const cmd = g.encoder();
        g.write(latents, (frame & 1) * 128, z as Float32Array<ArrayBuffer>);
        net.encodeChunk(cmd, frame, 1);
        cmd.read(net.audio, 0, pcm, 0, FRAME * 4);
        cmd.submit();
        await pcm.map();
        mapped = true;
        if (turn !== epoch) throw new DOMException("Discarded Mimi v18 frame", "AbortError");
        const audio = new Float32Array(pcm.range(), 0, FRAME).slice();
        if (!audio.every(Number.isFinite)) throw new Error("Nonfinite Mimi v18 audio");
        frame++;
        return audio;
      } catch (e) {
        if (turn === epoch) fault = true;
        throw e;
      } finally {
        if (mapped && !closed) pcm.unmap();
        busy = false;
      }
    }
    /**
     * Zero-copy single-submit GPU handoff: lets a caller (e.g. TalkerV10DuplexV7WebGPU)
     * encode its latent + EOS production into the SAME GPUCommandEncoder, copies the
     * 128-byte latent directly on GPU into Mimi's 2-slot ring, decodes 1,920 samples,
     * and reads back PCM + EOS in one submit and one mapAsync().
     */
    async function decodeGpuFrame(
      encodeProducer: (cmd: GPUCommandEncoder) => { latent: GPUBuffer; eos: GPUBuffer },
    ): Promise<{ audio: Float32Array; eosLogit: number }> {
      if (closed || busy || fault) throw new Error("Mimi v18 stream unavailable");
      if (frame >= 0x10000000) throw new RangeError("Mimi v18 position overflow");
      const epoch = turn;
      busy = true;
      let mapped = false;
      try {
        const cmd = g.encoder();
        const { latent, eos } = encodeProducer(cmd.raw);
        cmd.copy(latent, 0, latents, (frame & 1) * 128, 128);
        net.encodeChunk(cmd, frame, 1);
        cmd.read(net.audio, 0, pcm, 0, FRAME * 4);
        cmd.read(eos, 0, pcm, FRAME * 4, 4);
        cmd.submit();
        await pcm.map();
        mapped = true;
        if (turn !== epoch) throw new DOMException("Discarded Mimi v18 frame", "AbortError");
        const range = pcm.range();
        const audio = new Float32Array(range, 0, FRAME).slice();
        const eosLogit = new Float32Array(range, FRAME * 4, 1)[0]!;
        if (!Number.isFinite(eosLogit) || !audio.every(Number.isFinite)) {
          throw new Error("Nonfinite Mimi v18 GPU frame output");
        }
        frame++;
        return { audio, eosLogit };
      } catch (e) {
        if (turn === epoch) fault = true;
        throw e;
      } finally {
        if (mapped && !closed) pcm.unmap();
        busy = false;
      }
    }
    // Force driver compilation and the first map before a reply can start.
    // No samples from this disposable stream leave the decoder.
    reset();
    await decodeFrame(new Float32Array(32));
    reset();
    return { decodeFrame, decodeGpuFrame, reset, close, bytes };
  } catch (e) {
    close();
    throw e;
  }
}

export type MimiV18GpuDecoder = Awaited<ReturnType<typeof openMimiV18Gpu>>;
