// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//   1. Synthetic edge-case exactness (subgroup + workgroup, R2 + R4, tail rows, fused offsets, add, softcap)
//   2. Live published `thinkingmachines/Inkling-2-Mini @ fcd43a4` BF16 weights (HTTP 206 Range via owned server):
//   3. Full-shape 200,058-row 2D (y,z) quantizer check (rows > 65535) + GPU quantization throughput
//   4. Same-page streaming-read ceiling + sustained interleaved 48-visit real-shape dense A/B
import {
 bf16MatvecParams,
 bf16MatvecWorkgroups,
 createBf16DensePipelines,
 HIDDEN_SIZE,
 LOGIT_SOFTCAP,
 packBf16,
 referenceBf16Matvec,
 unpackBf16,
} from "./bf16-dense.ts";
import {
 createInklingDenseQuantPipelines,
 denseQuantBufferSizes,
 denseQuantizeDispatch,
 denseQuantizeParams,
 denseQuantMatvecParams,
 denseQuantMatvecWorkgroups,
 dequantizeQ6G64Cpu,
 dequantizeQ8G64Cpu,
 INKLING_FUSED_QKV_SLICES,
 quantizeBf16ToQ6G64Cpu,
 quantizeBf16ToQ4G64Cpu,
 quantizeBf16ToQ8G64Cpu,
 referenceQ6G64Matvec,
 referenceQ4G64Matvec,
 referenceQ8G64Matvec,
 type DenseQuantFormat,
 type DenseQuantRowsPerSubgroup,
} from "./inkling-dense-quant.ts";
export interface ParityCheckResult {
 name: string;
 passed: boolean;
 maxAbsErr: number;
 tolerance: number;
 detail: string;
}
export interface RealWeightEvalResult {
 key: string;
 tensorName: string;
 rows: number;
 fullRows: number;
 cols: number;
 fileOffset: number;
 q8MetaDiffs: number;
 q8MaxCodeDiff: number;
 q8GpuMatvecErr: number;
 q8WeightRelRms: number;
 q8OutRelRms: number;
 q8OutCosine: number;
 q6MetaDiffs: number;
 q6MaxCodeDiff: number;
 q6GpuMatvecErr: number;
 q6WeightRelRms: number;
 q6OutRelRms: number;
 q6OutCosine: number;
 argmaxMatchQ8: boolean;
 argmaxMatchQ6: boolean;
 passed: boolean;
}
export interface QuantThroughputResult {
 format: DenseQuantFormat;
 srcBytes: number;
 dstBytes: number;
 compressionRatio: number;
 gpuMs: number;
 srcGBs: number;
 estFull212GBMs: number;
 boundaryRowErr: number;
 passed: boolean;
}
export interface BenchVariantResult {
 label: string;
 format: "bf16" | DenseQuantFormat | "hybrid";
 rowsPerSubgroup: number;
 dispatches: number;
 attnReadGB: number;
 lmHeadReadGB: number;
 totalReadGB: number;
 attnP10Ms: number;
 attnMedianMs: number;
 lmHeadP10Ms: number;
 lmHeadMedianMs: number;
 totalP10Ms: number;
 totalMedianMs: number;
 totalGBs: number;
 pctOfCeiling: number;
 speedupVsBf16: number;
 attnSpeedupVsBf16: number;
 lmHeadSpeedupVsBf16: number;
 logitCosineVsBf16: number;
 allFiniteNonZero: boolean;
}
export interface DenseQuantBenchReport {
 ok: boolean;
 timestamp: string;
 adapter: { vendor: string; architecture: string; device: string; description: string };
 features: { subgroups: boolean; timestampQuery: boolean };
 limits: { maxBufferSizeMB: number; maxStorageBindingMB: number };
 devicesCreated: number;
 devicesDestroyed: number;
 gpuErrors: string[];
 streamingCeilingGBs: number;
 streamingBytesMB: number;
 parityChecks: ParityCheckResult[];
 realWeights: RealWeightEvalResult[];
 quantThroughput: QuantThroughputResult[];
 abBench: BenchVariantResult[];
 abRounds: number;
 abWarmup: number;
 abPairParity: { q8R4vsR2MaxDiff: number; q6R4vsR2MaxDiff: number };
 error?: string;
}
const STREAM_READ_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> Data: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> Out: array<u32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
 let n = arrayLength(&Data);
 let stride = nwg.x * 256u;
 var a0 = vec4<u32>(0u);
 var a1 = vec4<u32>(0u);
 var i = gid.x;
 let step2 = stride * 2u;
 for (; i + stride < n; i += step2) {
  a0 ^= Data[i];
  a1 ^= Data[i + stride];
 }
 if (i < n) { a0 ^= Data[i]; }
 let acc = a0 ^ a1;
 let v = acc.x ^ acc.y ^ acc.z ^ acc.w;
 if (gid.x < arrayLength(&Out)) { Out[gid.x] = v; }
}`;
const FILL_BF16_WGSL = /* wgsl */ `
struct FillParams { count: u32, seed: u32, scale: f32, _p: u32 }
@group(0) @binding(0) var<uniform> p: FillParams;
@group(0) @binding(1) var<storage, read_write> Dst: array<u32>;
fn hash(x: u32) -> u32 {
 var h = x;
 h ^= h >> 16u;
 h *= 0x7feb352du;
 h ^= h >> 15u;
 h *= 0x846ca68bu;
 h ^= h >> 16u;
 return h;
}
fn toBf16Bits(v: f32) -> u32 {
 let u = bitcast<u32>(v);
 return (u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u;
}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
 let stride = nwg.x * 256u;
 for (var i = gid.x; i < p.count; i += stride) {
  let h0 = hash((i * 2u) ^ p.seed);
  let h1 = hash((i * 2u + 1u) ^ p.seed);
  let a = (f32(h0 & 0xffffu) * (1.0 / 32768.0) - 1.0) * p.scale;
  let b = (f32(h1 & 0xffffu) * (1.0 / 32768.0) - 1.0) * p.scale;
  Dst[i] = toBf16Bits(a) | (toBf16Bits(b) << 16u);
 }
}`;
interface ScheduleVisit {
 layer: number;
 isMessagePass: boolean;
}
function build48VisitSchedule(): ScheduleVisit[] {
 const visits: ScheduleVisit[] = [];
 for (let l = 0; l < 6; l++) visits.push({ layer: l, isMessagePass: false });
 for (let pass = 0; pass < 3; pass++) {
  for (let l = 6; l < 18; l++) visits.push({ layer: l, isMessagePass: pass >= 1 });
 }
 for (let l = 18; l < 24; l++) visits.push({ layer: l, isMessagePass: false });
 return visits;
}
function makeRng(seed0: number): () => number {
 let s = seed0 >>> 0;
 return () => {
  s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
  return (s / 4294967296) * 2 - 1;
 };
}
const entry = (binding: number, buffer: GPUBuffer, range: Omit<GPUBufferBinding, "buffer"> = {}): GPUBindGroupEntry => ({ binding, resource: { buffer, ...range } });
const bind = (device: GPUDevice, pipeline: GPUComputePipeline, entries: GPUBindGroupEntry[]) => device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
const bindBuffers = (device: GPUDevice, pipeline: GPUComputePipeline, buffers: GPUBuffer[]) => bind(device, pipeline, buffers.map((buffer, binding) => entry(binding, buffer)));
function toArrayBuffer(view: ArrayBufferView): ArrayBuffer {
 const copy = new Uint8Array(view.byteLength);
 copy.set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
 return copy.buffer;
}
function maxAbsDiff(a: Float32Array, b: Float32Array): number {
 let m = 0;
 for (let i = 0; i < a.length; i++) {
  const d = Math.abs(a[i]! - b[i]!);
  if (!Number.isFinite(d)) return Infinity;
  if (d > m) m = d;
 }
 return m;
}
function cosineAndRelRms(a: Float32Array, b: Float32Array): { cosine: number; relRms: number } {
 let dot = 0;
 let na = 0;
 let nb = 0;
 let diff2 = 0;
 for (let i = 0; i < a.length; i++) {
  const va = a[i]!;
  const vb = b[i]!;
  dot += va * vb;
  na += va * va;
  nb += vb * vb;
  const d = va - vb;
  diff2 += d * d;
 }
 const cosine = na > 0 && nb > 0 ? dot / Math.sqrt(na * nb) : 0;
 const relRms = nb > 0 ? Math.sqrt(diff2 / nb) : 0;
 return { cosine, relRms };
}
function argmax(a: Float32Array): number {
 let best = 0;
 let bestV = -Infinity;
 for (let i = 0; i < a.length; i++) {
  if (a[i]! > bestV) {
   bestV = a[i]!;
   best = i;
  }
 }
 return best;
}
function isAllFiniteNonZero(a: Float32Array): boolean {
 let anyNonZero = false;
 for (let i = 0; i < a.length; i++) {
  const v = a[i]!;
  if (!Number.isFinite(v)) return false;
  if (v !== 0) anyNonZero = true;
 }
 return anyNonZero;
}
function percentile(sorted: number[], p: number): number {
 if (sorted.length === 0) return 0;
 const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor((sorted.length - 1) * p)));
 return sorted[idx]!;
}
async function readBackU32(device: GPUDevice, buf: GPUBuffer, byteOffset = 0, byteLength = buf.size - byteOffset): Promise<Uint32Array> {
 const stage = device.createBuffer({ size: byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
 const enc = device.createCommandEncoder();
 enc.copyBufferToBuffer(buf, byteOffset, stage, 0, byteLength);
 device.queue.submit([enc.finish()]);
 await stage.mapAsync(GPUMapMode.READ);
 const out = new Uint32Array(stage.getMappedRange().slice(0));
 stage.unmap();
 stage.destroy();
 return out;
}
async function readBackF32(device: GPUDevice, buf: GPUBuffer, byteOffset = 0, byteLength = buf.size - byteOffset): Promise<Float32Array> {
 const u32 = await readBackU32(device, buf, byteOffset, byteLength);
 return new Float32Array(u32.buffer);
}
async function readTimestampsMs(device: GPUDevice, qs: GPUQuerySet, count: number): Promise<number[]> {
 const resolve = device.createBuffer({ size: count * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
 const stage = device.createBuffer({ size: count * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
 const enc = device.createCommandEncoder();
 enc.resolveQuerySet(qs, 0, count, resolve, 0);
 enc.copyBufferToBuffer(resolve, 0, stage, 0, count * 8);
 device.queue.submit([enc.finish()]);
 await stage.mapAsync(GPUMapMode.READ);
 const ns = new BigUint64Array(stage.getMappedRange().slice(0));
 stage.unmap();
 stage.destroy();
 resolve.destroy();
 const out: number[] = [];
 for (let i = 0; i + 1 < count; i += 2) {
  const dt = Number(ns[i + 1]! - ns[i]!) / 1e6;
  out.push(dt);
 }
 return out;
}
function makeBuf(device: GPUDevice, size: number, usage: GPUBufferUsageFlags, label: string, tracked: GPUBuffer[]): GPUBuffer {
 const b = device.createBuffer({ label, size: Math.max(4, size), usage });
 tracked.push(b);
 return b;
}
function uploadU32(device: GPUDevice, data: Uint32Array | Float32Array | ArrayBuffer, usage: GPUBufferUsageFlags, label: string, tracked: GPUBuffer[]): GPUBuffer {
 const ab = data instanceof ArrayBuffer ? data : toArrayBuffer(data);
 const b = makeBuf(device, ab.byteLength, usage | GPUBufferUsage.COPY_DST, label, tracked);
 device.queue.writeBuffer(b, 0, ab);
 return b;
}
function compareQ8Codes(gpuData: Uint32Array, cpuData: Uint32Array): { maxCodeDiff: number; exactBytes: number; totalBytes: number } {
 const g = new Uint8Array(gpuData.buffer);
 const c = new Uint8Array(cpuData.buffer);
 let maxCodeDiff = 0;
 let exactBytes = 0;
 for (let i = 0; i < g.length; i++) {
  const d = Math.abs(g[i]! - c[i]!);
  if (d === 0) exactBytes++;
  if (d > maxCodeDiff) maxCodeDiff = d;
 }
 return { maxCodeDiff, exactBytes, totalBytes: g.length };
}
function unpackQ6Codes(lo4: Uint32Array, hi2: Uint32Array, rows: number, cols: number): Uint8Array {
 const groupsPerRow = cols / 64;
 const out = new Uint8Array(rows * cols);
 for (let r = 0; r < rows; r++) {
  for (let g = 0; g < groupsPerRow; g++) {
   const grpIdx = r * groupsPerRow + g;
   const rowCol = r * cols + g * 64;
   for (let ch = 0; ch < 4; ch++) {
    const lo0 = lo4[grpIdx * 8 + ch * 2]!;
    const lo1 = lo4[grpIdx * 8 + ch * 2 + 1]!;
    const hiW = hi2[grpIdx * 4 + ch]!;
    const b0 = ((lo0 & 0x0f0f0f0f) | (hiW & 0x30303030)) >>> 0;
    const b1 = (((lo0 >>> 4) & 0x0f0f0f0f) | ((hiW >>> 2) & 0x30303030)) >>> 0;
    const b2 = ((lo1 & 0x0f0f0f0f) | ((hiW << 4) & 0x30303030)) >>> 0;
    const b3 = (((lo1 >>> 4) & 0x0f0f0f0f) | ((hiW << 2) & 0x30303030)) >>> 0;
    const base = rowCol + ch * 16;
    for (let b = 0; b < 4; b++) {
     const sh = b * 8;
     out[base + b] = (b0 >>> sh) & 63;
     out[base + b + 4] = (b1 >>> sh) & 63;
     out[base + b + 8] = (b2 >>> sh) & 63;
     out[base + b + 12] = (b3 >>> sh) & 63;
    }
   }
  }
 }
 return out;
}
function compareQ6Codes(
 gpuLo: Uint32Array,
 gpuHi: Uint32Array,
 cpuLo: Uint32Array,
 cpuHi: Uint32Array,
 rows: number,
 cols: number,
): { maxCodeDiff: number; exactCodes: number; totalCodes: number } {
 const g = unpackQ6Codes(gpuLo, gpuHi, rows, cols);
 const c = unpackQ6Codes(cpuLo, cpuHi, rows, cols);
 let maxCodeDiff = 0;
 let exactCodes = 0;
 for (let i = 0; i < g.length; i++) {
  const d = Math.abs(g[i]! - c[i]!);
  if (d === 0) exactCodes++;
  if (d > maxCodeDiff) maxCodeDiff = d;
 }
 return { maxCodeDiff, exactCodes, totalCodes: g.length };
}
function setStatus(text: string): void {
 const el = document.getElementById("status");
 if (el) el.textContent = text;
}
async function runBenchmark(): Promise<DenseQuantBenchReport> {
 const gpuErrors: string[] = [];
 let devicesCreated = 0;
 let devicesDestroyed = 0;
 let scopesOpen = false;
 const closeScopes = async () => { if (!device || !scopesOpen) return; scopesOpen = false; for (const error of await Promise.all([device.popErrorScope(), device.popErrorScope()])) if (error) gpuErrors.push(error.message); };
 let device: GPUDevice | null = null;
 const tracked: GPUBuffer[] = [];
 try {
  if (!navigator.gpu) throw new Error("navigator.gpu unavailable");
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("No WebGPU adapter");
  const info = adapter.info;
  const hasSubgroups = adapter.features.has("subgroups");
  const hasTimestamp = adapter.features.has("timestamp-query");
  if (!hasTimestamp) throw new Error("Timestamp queries are required for separate attention and head measurements");
  const reqFeatures: GPUFeatureName[] = [];
  if (hasSubgroups) reqFeatures.push("subgroups");
  if (hasTimestamp) reqFeatures.push("timestamp-query");
  const maxBufferSize = Math.min(adapter.limits.maxBufferSize, 2 * 1024 * 1024 * 1024);
  const maxStorageBinding = Math.min(adapter.limits.maxStorageBufferBindingSize, 2 * 1024 * 1024 * 1024);
  device = await adapter.requestDevice({
   requiredFeatures: reqFeatures,
   requiredLimits: {
    maxBufferSize,
    maxStorageBufferBindingSize: maxStorageBinding,
   },
  });
  devicesCreated = 1;
  device.pushErrorScope("out-of-memory"); device.pushErrorScope("validation"); scopesOpen = true;
  device.addEventListener("uncapturederror", (ev) => {
   ev.preventDefault(); gpuErrors.push(ev.error.message);
  });
  const bf16Pipes = createBf16DensePipelines(device, hasSubgroups);
  const dqDefault = createInklingDenseQuantPipelines(device); // Q8 vec2/R2 + Q6 R4 (empirical winners)
  const dqSgR4Vec2 = createInklingDenseQuantPipelines(device, { rowsPerSubgroup: 4, q8Load: "vec2" });
  const dqSgR2Vec4 = createInklingDenseQuantPipelines(device, { rowsPerSubgroup: 2, q8Load: "vec4" });
  const dqWgDef = createInklingDenseQuantPipelines(device, { forceWorkgroup: true });
  const streamPipe = device.createComputePipeline({
   label: "stream_read_ceiling",
   layout: "auto",
   compute: { module: device.createShaderModule({ code: STREAM_READ_WGSL }), entryPoint: "main" },
  });
  const fillPipe = device.createComputePipeline({
   label: "fill_bf16",
   layout: "auto",
   compute: { module: device.createShaderModule({ code: FILL_BF16_WGSL }), entryPoint: "main" },
  });
  // 1. Same-Page Streaming-Read Ceiling (512 MiB cold vec4<u32> read-reduce)
  setStatus("Measuring same-page streaming-read ceiling (512 MiB)...");
  const streamBytes = 512 * 1024 * 1024;
  let streamingCeilingGBs = 0;
  {
   const sBuf = makeBuf(device, streamBytes, GPUBufferUsage.STORAGE, "stream_src", tracked);
   const sOut = makeBuf(device, 4096 * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "stream_out", tracked);
   const sBg = bindBuffers(device!, streamPipe, [sBuf, sOut]);
   const timesMs: number[] = [];
   const qs = hasTimestamp ? device.createQuerySet({ type: "timestamp", count: 2 }) : null;
   for (let it = 0; it < 8; it++) {
    const t0 = performance.now();
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass(
     qs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {},
    );
    pass.setPipeline(streamPipe);
    pass.setBindGroup(0, sBg);
    pass.dispatchWorkgroups(2048);
    pass.end();
    device.queue.submit([enc.finish()]);
    let ms: number;
    if (qs) {
     ms = (await readTimestampsMs(device, qs, 2))[0]!;
    } else {
     await device.queue.onSubmittedWorkDone();
     ms = performance.now() - t0;
    }
    if (it >= 2) timesMs.push(ms);
   }
   qs?.destroy();
   timesMs.sort((a, b) => a - b);
   const bestMs = percentile(timesMs, 0.1);
   streamingCeilingGBs = bestMs > 0 ? streamBytes / 1e9 / (bestMs / 1e3) : 0;
   sBuf.destroy();
   sOut.destroy();
  }
  // 2. Suite 1: Synthetic Edge-Case Exactness (subgroup + workgroup, R2 + R4)
  setStatus("Running synthetic edge-case parity checks (subgroup + workgroup, R2 + R4)...");
  const parityChecks: ParityCheckResult[] = [];
  {
   const rows = 53; // non-multiple of 16 tail test
   const cols = HIDDEN_SIZE; // 2304
   const rng = makeRng(0x5eed1234);
   const wF32 = new Float32Array(rows * cols);
   for (let i = 0; i < wF32.length; i++) wF32[i] = rng() * 0.08;
   for (let c = 0; c < cols; c++) {
    wF32[1 * cols + c] = 0;
    wF32[2 * cols + c] = -0.375;
    wF32[3 * cols + c] = c === 0 ? 1e-8 : 0;
    wF32[4 * cols + c] = 0.75; // dot with x exercises nonlinear tanh softcap (> 30)
   }
   const bf16 = packBf16(wF32);
   const x = new Float32Array(cols);
   for (let i = 0; i < cols; i++) x[i] = rng() * 0.7 + 0.04; // positive mean drives row 4 past softcap=30
   const residualInit = new Float32Array(rows + 8);
   for (let i = 0; i < residualInit.length; i++) residualInit[i] = (i + 1) * 0.125;
   const cpuQ8 = quantizeBf16ToQ8G64Cpu(bf16, rows, cols);
   const cpuQ6 = quantizeBf16ToQ6G64Cpu(bf16, rows, cols);
   const srcBuf = uploadU32(device, bf16, GPUBufferUsage.STORAGE, "syn_bf16", tracked);
   const xBuf = uploadU32(device, x, GPUBufferUsage.STORAGE, "syn_x", tracked);
   const q8Sz = denseQuantBufferSizes("q8", rows, cols);
   const q6Sz = denseQuantBufferSizes("q6", rows, cols);
   const q8DataBuf = makeBuf(device, q8Sz.dataBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "syn_q8_d", tracked);
   const q8MetaBuf = makeBuf(device, q8Sz.metaBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "syn_q8_m", tracked);
   const q6LoBuf = makeBuf(device, q6Sz.lo4Bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "syn_q6_lo", tracked);
   const q6HiBuf = makeBuf(device, q6Sz.hi2Bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "syn_q6_hi", tracked);
   const q6MetaBuf = makeBuf(device, q6Sz.metaBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "syn_q6_m", tracked);
   const qParams = uploadU32(device, denseQuantizeParams(rows, cols, 0, 0), GPUBufferUsage.UNIFORM, "syn_qp", tracked);
   const enc = device.createCommandEncoder();
   {
    const p = enc.beginComputePass();
    p.setPipeline(dqDefault.quantizeQ8);
    p.setBindGroup(
     0,
     bindBuffers(device!, dqDefault.quantizeQ8, [qParams, srcBuf, q8DataBuf, q8MetaBuf]),
    );
    const [dx, dy, dz] = denseQuantizeDispatch(rows, cols);
    p.dispatchWorkgroups(dx, dy, dz);
    p.setPipeline(dqDefault.quantizeQ6);
    p.setBindGroup(
     0,
     bindBuffers(device!, dqDefault.quantizeQ6, [qParams, srcBuf, q6LoBuf, q6HiBuf, q6MetaBuf]),
    );
    p.dispatchWorkgroups(dx, dy, dz);
    p.end();
   }
   device.queue.submit([enc.finish()]);
   const gpuQ8Data = await readBackU32(device, q8DataBuf);
   const gpuQ8Meta = await readBackU32(device, q8MetaBuf);
   const gpuQ6Lo = await readBackU32(device, q6LoBuf);
   const gpuQ6Hi = await readBackU32(device, q6HiBuf);
   const gpuQ6Meta = await readBackU32(device, q6MetaBuf);
   let q8MetaDiffs = 0;
   for (let i = 0; i < cpuQ8.meta.length; i++) if (gpuQ8Meta[i] !== cpuQ8.meta[i]) q8MetaDiffs++;
   let q6MetaDiffs = 0;
   for (let i = 0; i < cpuQ6.meta.length; i++) if (gpuQ6Meta[i] !== cpuQ6.meta[i]) q6MetaDiffs++;
   const q8Cmp = compareQ8Codes(gpuQ8Data, cpuQ8.data);
   const q6Cmp = compareQ6Codes(gpuQ6Lo, gpuQ6Hi, cpuQ6.lo4, cpuQ6.hi2, rows, cols);
   parityChecks.push({
    name: "gpu_quantize_q8_vs_cpu",
    passed: q8MetaDiffs === 0 && q8Cmp.maxCodeDiff <= 1,
    maxAbsErr: q8Cmp.maxCodeDiff,
    tolerance: 1,
    detail: `metaDiffs=${q8MetaDiffs}, exact=${((100 * q8Cmp.exactBytes) / q8Cmp.totalBytes).toFixed(3)}% (${rows}x${cols})`,
   });
   parityChecks.push({
    name: "gpu_quantize_q6_vs_cpu",
    passed: q6MetaDiffs === 0 && q6Cmp.maxCodeDiff <= 1,
    maxAbsErr: q6Cmp.maxCodeDiff,
    tolerance: 1,
    detail: `metaDiffs=${q6MetaDiffs}, exact=${((100 * q6Cmp.exactCodes) / q6Cmp.totalCodes).toFixed(3)}% (${rows}x${cols})`,
   });
   {
    const dstTotal = 32;
    const sliceSrc = 11;
    const sliceDst = 7;
    const sliceRows = 17;
    const dSz = denseQuantBufferSizes("q8", dstTotal, cols);
    const fusedD = makeBuf(device, dSz.dataBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, "syn_fd", tracked);
    const fusedM = makeBuf(device, dSz.metaBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, "syn_fm", tracked);
    const sentinelM = new Uint32Array(dSz.metaBytes / 4).fill(0xdeadbeef);
    device.queue.writeBuffer(fusedM, 0, toArrayBuffer(sentinelM));
    const offP = uploadU32(device, denseQuantizeParams(sliceRows, cols, sliceSrc, sliceDst), GPUBufferUsage.UNIFORM, "syn_offp", tracked);
    const e2 = device.createCommandEncoder();
    const p2 = e2.beginComputePass();
    p2.setPipeline(dqDefault.quantizeQ8);
    p2.setBindGroup(
     0,
     bindBuffers(device!, dqDefault.quantizeQ8, [offP, srcBuf, fusedD, fusedM]),
    );
    const [dx, dy, dz] = denseQuantizeDispatch(sliceRows, cols);
    p2.dispatchWorkgroups(dx, dy, dz);
    p2.end();
    device.queue.submit([e2.finish()]);
    const gotM = await readBackU32(device, fusedM);
    const gpr = cols / 64;
    let bad = 0;
    for (let r = 0; r < dstTotal; r++) {
     for (let g = 0; g < gpr; g++) {
      const v = gotM[r * gpr + g]!;
      if (r >= sliceDst && r < sliceDst + sliceRows) {
       if (v !== gpuQ8Meta[(sliceSrc + (r - sliceDst)) * gpr + g]!) bad++;
      } else if (v !== 0xdeadbeef) {
       bad++;
      }
     }
    }
    parityChecks.push({
     name: "gpu_quantize_fused_offsets",
     passed: bad === 0,
     maxAbsErr: bad,
     tolerance: 0,
     detail: `srcOff=${sliceSrc} -> dstOff=${sliceDst} rows=${sliceRows}, sentinel/copy diffs=${bad}`,
    });
   }
   // Q4_G64: GPU quantizer vs CPU (meta exact, codes within 1), then matvec on the GPU codes vs the CPU reference:
   // full, row-sliced add with untouched sentinels, softcap, and a three-input split, on subgroup + workgroup paths.
   {
    const cpuQ4 = quantizeBf16ToQ4G64Cpu(bf16, rows, cols);
    const q4Sz = denseQuantBufferSizes("q4", rows, cols);
    const q4LoBuf = makeBuf(device, q4Sz.lo4Bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "syn_q4_lo", tracked);
    const q4MetaBuf = makeBuf(device, q4Sz.metaBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "syn_q4_m", tracked);
    const eQ = device.createCommandEncoder();
    const qp = eQ.beginComputePass();
    qp.setPipeline(dqDefault.quantizeQ4);
    qp.setBindGroup(0, bindBuffers(device!, dqDefault.quantizeQ4, [qParams, srcBuf, q4LoBuf, q4MetaBuf]));
    const [qx, qy, qz] = denseQuantizeDispatch(rows, cols);
    qp.dispatchWorkgroups(qx, qy, qz);
    qp.end();
    device.queue.submit([eQ.finish()]);
    const gpuQ4Lo = await readBackU32(device, q4LoBuf);
    const gpuQ4Meta = await readBackU32(device, q4MetaBuf);
    let q4MetaDiffs = 0;
    for (let i = 0; i < cpuQ4.meta.length; i++) if (gpuQ4Meta[i] !== cpuQ4.meta[i]) q4MetaDiffs++;
    let q4MaxCodeDiff = 0;
    let q4Exact = 0;
    for (let i = 0; i < cpuQ4.lo4.length; i++) {
     for (let n = 0; n < 8; n++) {
      const d = Math.abs(((gpuQ4Lo[i]! >>> (4 * n)) & 15) - ((cpuQ4.lo4[i]! >>> (4 * n)) & 15));
      q4MaxCodeDiff = Math.max(q4MaxCodeDiff, d);
      if (d === 0) q4Exact++;
     }
    }
    parityChecks.push({
     name: "gpu_quantize_q4_vs_cpu",
     passed: q4MetaDiffs === 0 && q4MaxCodeDiff <= 1,
     maxAbsErr: q4MaxCodeDiff,
     tolerance: 1,
     detail: `metaDiffs=${q4MetaDiffs}, exact=${((100 * q4Exact) / (cpuQ4.lo4.length * 8)).toFixed(3)}% (${rows}x${cols})`,
    });
    const gpuQ4Cpu = { rows, cols, lo4: gpuQ4Lo, meta: gpuQ4Meta };
    const sRowOff = 13;
    const sRows = 19;
    const sOutOff = 5;
    const refFull = referenceQ4G64Matvec(gpuQ4Cpu, x);
    const refSlice = referenceQ4G64Matvec(gpuQ4Cpu, x, {
     rowOffset: sRowOff,
     rows: sRows,
     epilogue: "add",
     residual: residualInit.subarray(sOutOff, sOutOff + sRows),
    });
    const refCap = referenceQ4G64Matvec(gpuQ4Cpu, x, { epilogue: "softcap", softcap: LOGIT_SOFTCAP });
    const x3 = new Float32Array(3 * cols);
    for (let i = 0; i < 3 * cols; i++) x3[i] = i < cols ? x[i]! : Math.sin(i * 0.173) * 0.5;
    const refSplit = new Float32Array(rows);
    for (const [from, to, slot] of [[0, 16, 1], [16, 32, 2], [32, rows, 0]] as const) {
     const part = referenceQ4G64Matvec(gpuQ4Cpu, x3.subarray(slot * cols, (slot + 1) * cols), { rowOffset: from, rows: to - from });
     refSplit.set(part, from);
    }
    for (const { tag, pipes } of [{ tag: "sg_default", pipes: dqDefault }, { tag: "wg_default", pipes: dqWgDef }]) {
     const yFull = makeBuf(device, rows * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, `y4f_${tag}`, tracked);
     const ySlice = uploadU32(device, residualInit, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, `y4s_${tag}`, tracked);
     const yCap = makeBuf(device, rows * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, `y4c_${tag}`, tracked);
     const ySplit = makeBuf(device, rows * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, `y4x_${tag}`, tracked);
     const x3Buf = uploadU32(device, x3, GPUBufferUsage.STORAGE, `x4_3_${tag}`, tracked);
     const pFull = uploadU32(device, denseQuantMatvecParams(rows, cols), GPUBufferUsage.UNIFORM, `p4f_${tag}`, tracked);
     const pSlice = uploadU32(device, denseQuantMatvecParams(sRows, cols, { rowOffset: sRowOff, outOffset: sOutOff }), GPUBufferUsage.UNIFORM, `p4s_${tag}`, tracked);
     const pCap = uploadU32(device, denseQuantMatvecParams(rows, cols, { softcap: LOGIT_SOFTCAP }), GPUBufferUsage.UNIFORM, `p4c_${tag}`, tracked);
     const pSplit = uploadU32(device, denseQuantMatvecParams(rows, cols, { inputSplit: { split0: 16, split1: 32, slots: [1, 2, 0] } }), GPUBufferUsage.UNIFORM, `p4x_${tag}`, tracked);
     const e4 = device.createCommandEncoder();
     const c4 = e4.beginComputePass();
     const run = (pipe: GPUComputePipeline, pb: GPUBuffer, xb: GPUBuffer, yb: GPUBuffer, n: number) => {
      c4.setPipeline(pipe);
      c4.setBindGroup(0, bindBuffers(device!, pipe, [pb, q4LoBuf, q4MetaBuf, xb, yb]));
      c4.dispatchWorkgroups(denseQuantMatvecWorkgroups(n, pipes.q4RowsPerSubgroup));
     };
     run(pipes.q4Matvec, pFull, xBuf, yFull, rows);
     run(pipes.q4MatvecAdd, pSlice, xBuf, ySlice, sRows);
     run(pipes.q4MatvecSoftcap, pCap, xBuf, yCap, rows);
     run(pipes.q4Matvec, pSplit, x3Buf, ySplit, rows);
     c4.end();
     device.queue.submit([e4.finish()]);
     const gFull = await readBackF32(device, yFull);
     const gSlice = await readBackF32(device, ySlice);
     const gCap = await readBackF32(device, yCap);
     const gSplit = await readBackF32(device, ySplit);
     let sentinel = 0;
     for (let i = 0; i < residualInit.length; i++) {
      if (i < sOutOff || i >= sOutOff + sRows) sentinel = Math.max(sentinel, Math.abs(gSlice[i]! - residualInit[i]!));
     }
     const eFull = maxAbsDiff(gFull, refFull);
     const eSlice = maxAbsDiff(gSlice.subarray(sOutOff, sOutOff + sRows), refSlice);
     const eCap = maxAbsDiff(gCap, refCap);
     const eSplit = maxAbsDiff(gSplit, refSplit);
     parityChecks.push({
      name: `q4_matvec_${tag}`,
      passed: eFull <= 1e-5 && eSlice <= 5e-6 && eCap <= 5e-6 && eSplit <= 1e-5 && isAllFiniteNonZero(gFull) && sentinel === 0,
      maxAbsErr: Math.max(eFull, eSlice, eCap, eSplit, sentinel),
      tolerance: 1e-5,
      detail: `full=${eFull.toExponential(2)} slice+add=${eSlice.toExponential(2)} softcap=${eCap.toExponential(2)} split3=${eSplit.toExponential(2)} sentinel=${sentinel}`,
     });
    }
   }
   const gpuQ8Cpu = { rows, cols, data: gpuQ8Data, meta: gpuQ8Meta };
   const gpuQ6Cpu = { rows, cols, lo4: gpuQ6Lo, hi2: gpuQ6Hi, meta: gpuQ6Meta };
   const sliceRowOff = 13;
   const sliceRows = 19;
   const sliceOutOff = 5;
   const refQ8Full = referenceQ8G64Matvec(gpuQ8Cpu, x);
   const refQ8SliceAdd = referenceQ8G64Matvec(gpuQ8Cpu, x, {
    rowOffset: sliceRowOff,
    rows: sliceRows,
    epilogue: "add",
    residual: residualInit.subarray(sliceOutOff, sliceOutOff + sliceRows),
   });
   const refQ8Cap = referenceQ8G64Matvec(gpuQ8Cpu, x, { epilogue: "softcap", softcap: LOGIT_SOFTCAP });
   const refQ6Full = referenceQ6G64Matvec(gpuQ6Cpu, x);
   const refQ6SliceAdd = referenceQ6G64Matvec(gpuQ6Cpu, x, {
    rowOffset: sliceRowOff,
    rows: sliceRows,
    epilogue: "add",
    residual: residualInit.subarray(sliceOutOff, sliceOutOff + sliceRows),
   });
   const refQ6Cap = referenceQ6G64Matvec(gpuQ6Cpu, x, { epilogue: "softcap", softcap: LOGIT_SOFTCAP });
   const variants = [
    { tag: "sg_default", pipes: dqDefault },
    { tag: "sg_r4_vec2", pipes: dqSgR4Vec2 },
    { tag: "sg_r2_vec4", pipes: dqSgR2Vec4 },
    { tag: "wg_default", pipes: dqWgDef },
   ];
   for (const { tag, pipes } of variants) {
    const yFull = makeBuf(device, rows * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, `y8f_${tag}`, tracked);
    const ySlice = uploadU32(device, residualInit, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, `y8s_${tag}`, tracked);
    const yCap = makeBuf(device, rows * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, `y8c_${tag}`, tracked);
    const pFull = uploadU32(device, denseQuantMatvecParams(rows, cols), GPUBufferUsage.UNIFORM, `p8f_${tag}`, tracked);
    const pSlice = uploadU32(
     device,
     denseQuantMatvecParams(sliceRows, cols, { rowOffset: sliceRowOff, outOffset: sliceOutOff }),
     GPUBufferUsage.UNIFORM,
     `p8s_${tag}`,
     tracked,
    );
    const pCap = uploadU32(
     device,
     denseQuantMatvecParams(rows, cols, { softcap: LOGIT_SOFTCAP }),
     GPUBufferUsage.UNIFORM,
     `p8c_${tag}`,
     tracked,
    );
    const eQ8 = device.createCommandEncoder();
    const cp = eQ8.beginComputePass();
    const bindQ8 = (pipe: GPUComputePipeline, pb: GPUBuffer, yb: GPUBuffer) =>
     bindBuffers(device!, pipe, [pb, q8DataBuf, q8MetaBuf, xBuf, yb]);
    cp.setPipeline(pipes.q8Matvec);
    cp.setBindGroup(0, bindQ8(pipes.q8Matvec, pFull, yFull));
    cp.dispatchWorkgroups(denseQuantMatvecWorkgroups(rows, pipes.q8RowsPerSubgroup));
    cp.setPipeline(pipes.q8MatvecAdd);
    cp.setBindGroup(0, bindQ8(pipes.q8MatvecAdd, pSlice, ySlice));
    cp.dispatchWorkgroups(denseQuantMatvecWorkgroups(sliceRows, pipes.q8RowsPerSubgroup));
    cp.setPipeline(pipes.q8MatvecSoftcap);
    cp.setBindGroup(0, bindQ8(pipes.q8MatvecSoftcap, pCap, yCap));
    cp.dispatchWorkgroups(denseQuantMatvecWorkgroups(rows, pipes.q8RowsPerSubgroup));
    cp.end();
    device.queue.submit([eQ8.finish()]);
    const gotFull = await readBackF32(device, yFull);
    const gotSlice = await readBackF32(device, ySlice);
    const gotCap = await readBackF32(device, yCap);
    let sentinelErr = 0;
    for (let i = 0; i < residualInit.length; i++) {
     if (i < sliceOutOff || i >= sliceOutOff + sliceRows) {
      sentinelErr = Math.max(sentinelErr, Math.abs(gotSlice[i]! - residualInit[i]!));
     }
    }
    const errFull = maxAbsDiff(gotFull, refQ8Full);
    const errSlice = maxAbsDiff(gotSlice.subarray(sliceOutOff, sliceOutOff + sliceRows), refQ8SliceAdd);
    const errCap = maxAbsDiff(gotCap, refQ8Cap);
    const worst = Math.max(errFull, errSlice, errCap, sentinelErr);
    parityChecks.push({
     name: `q8_matvec_${tag}`,
     passed: errFull <= 1e-5 && errSlice <= 5e-6 && errCap <= 5e-6 && isAllFiniteNonZero(gotFull) && sentinelErr === 0,
     maxAbsErr: worst,
     tolerance: 1e-5,
     detail: `full=${errFull.toExponential(2)} slice+add=${errSlice.toExponential(2)} softcap=${errCap.toExponential(2)} sentinel=${sentinelErr}`,
    });
    const y6Full = makeBuf(device, rows * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, `y6f_${tag}`, tracked);
    const y6Slice = uploadU32(device, residualInit, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, `y6s_${tag}`, tracked);
    const y6Cap = makeBuf(device, rows * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, `y6c_${tag}`, tracked);
    const eQ6 = device.createCommandEncoder();
    const cp6 = eQ6.beginComputePass();
    const bindQ6 = (pipe: GPUComputePipeline, pb: GPUBuffer, yb: GPUBuffer) =>
     bindBuffers(device!, pipe, [pb, q6LoBuf, q6HiBuf, q6MetaBuf, xBuf, yb]);
    cp6.setPipeline(pipes.q6Matvec);
    cp6.setBindGroup(0, bindQ6(pipes.q6Matvec, pFull, y6Full));
    cp6.dispatchWorkgroups(denseQuantMatvecWorkgroups(rows, pipes.q6RowsPerSubgroup));
    cp6.setPipeline(pipes.q6MatvecAdd);
    cp6.setBindGroup(0, bindQ6(pipes.q6MatvecAdd, pSlice, y6Slice));
    cp6.dispatchWorkgroups(denseQuantMatvecWorkgroups(sliceRows, pipes.q6RowsPerSubgroup));
    cp6.setPipeline(pipes.q6MatvecSoftcap);
    cp6.setBindGroup(0, bindQ6(pipes.q6MatvecSoftcap, pCap, y6Cap));
    cp6.dispatchWorkgroups(denseQuantMatvecWorkgroups(rows, pipes.q6RowsPerSubgroup));
    cp6.end();
    device.queue.submit([eQ6.finish()]);
    const got6Full = await readBackF32(device, y6Full);
    const got6Slice = await readBackF32(device, y6Slice);
    const got6Cap = await readBackF32(device, y6Cap);
    let sentinel6Err = 0;
    for (let i = 0; i < residualInit.length; i++) {
     if (i < sliceOutOff || i >= sliceOutOff + sliceRows) {
      sentinel6Err = Math.max(sentinel6Err, Math.abs(got6Slice[i]! - residualInit[i]!));
     }
    }
    const err6Full = maxAbsDiff(got6Full, refQ6Full);
    const err6Slice = maxAbsDiff(got6Slice.subarray(sliceOutOff, sliceOutOff + sliceRows), refQ6SliceAdd);
    const err6Cap = maxAbsDiff(got6Cap, refQ6Cap);
    const worst6 = Math.max(err6Full, err6Slice, err6Cap, sentinel6Err);
    parityChecks.push({
     name: `q6_matvec_${tag}`,
     passed: err6Full <= 1e-5 && err6Slice <= 5e-6 && err6Cap <= 5e-6 && isAllFiniteNonZero(got6Full) && sentinel6Err === 0,
     maxAbsErr: worst6,
     tolerance: 1e-5,
     detail: `full=${err6Full.toExponential(2)} slice+add=${err6Slice.toExponential(2)} softcap=${err6Cap.toExponential(2)} sentinel=${sentinel6Err}`,
    });
    // Fused multi-input projections (one dispatch, rows choose their input): rows [0,16) read input 1,
    // [16,32) input 2, [32,rows) input 0, each checked against the CPU reference on that input.
    {
     const x3 = new Float32Array(3 * cols);
     for (let i = 0; i < 3 * cols; i++) x3[i] = i < cols ? x[i]! : Math.sin(i * 0.173) * 0.5;
     const x3Buf = uploadU32(device, x3, GPUBufferUsage.STORAGE, `x3_${tag}`, tracked);
     const pSplit = uploadU32(
      device,
      denseQuantMatvecParams(rows, cols, { inputSplit: { split0: 16, split1: 32, slots: [1, 2, 0] } }),
      GPUBufferUsage.UNIFORM,
      `psplit_${tag}`,
      tracked,
     );
     const ySplit8 = makeBuf(device, rows * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, `ysp8_${tag}`, tracked);
     const ySplit6 = makeBuf(device, rows * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, `ysp6_${tag}`, tracked);
     const eSp = device.createCommandEncoder();
     const sp = eSp.beginComputePass();
     sp.setPipeline(pipes.q8Matvec);
     sp.setBindGroup(0, bindBuffers(device!, pipes.q8Matvec, [pSplit, q8DataBuf, q8MetaBuf, x3Buf, ySplit8]));
     sp.dispatchWorkgroups(denseQuantMatvecWorkgroups(rows, pipes.q8RowsPerSubgroup));
     sp.setPipeline(pipes.q6Matvec);
     sp.setBindGroup(0, bindBuffers(device!, pipes.q6Matvec, [pSplit, q6LoBuf, q6HiBuf, q6MetaBuf, x3Buf, ySplit6]));
     sp.dispatchWorkgroups(denseQuantMatvecWorkgroups(rows, pipes.q6RowsPerSubgroup));
     sp.end();
     device.queue.submit([eSp.finish()]);
     const gotSp8 = await readBackF32(device, ySplit8);
     const gotSp6 = await readBackF32(device, ySplit6);
     let errSp8 = 0;
     let errSp6 = 0;
     for (const g of [{ r0: 0, r1: 16, slot: 1 }, { r0: 16, r1: 32, slot: 2 }, { r0: 32, r1: rows, slot: 0 }]) {
      const xs = x3.subarray(g.slot * cols, (g.slot + 1) * cols);
      const ref8 = referenceQ8G64Matvec(gpuQ8Cpu, xs, { rowOffset: g.r0, rows: g.r1 - g.r0 });
      const ref6 = referenceQ6G64Matvec(gpuQ6Cpu, xs, { rowOffset: g.r0, rows: g.r1 - g.r0 });
      errSp8 = Math.max(errSp8, maxAbsDiff(gotSp8.subarray(g.r0, g.r1), ref8));
      errSp6 = Math.max(errSp6, maxAbsDiff(gotSp6.subarray(g.r0, g.r1), ref6));
     }
     parityChecks.push({
      name: `input_split_${tag}`,
      passed: errSp8 <= 1e-5 && errSp6 <= 1e-5 && isAllFiniteNonZero(gotSp8) && isAllFiniteNonZero(gotSp6),
      maxAbsErr: Math.max(errSp8, errSp6),
      tolerance: 1e-5,
      detail: `rows [0,16)->x1, [16,32)->x2, [32,${rows})->x0: q8=${errSp8.toExponential(2)} q6=${errSp6.toExponential(2)}`,
     });
    }
   }
  }
  // 3. Suite 2: Live Published Inkling-2-Mini @ fcd43a4 Real BF16 Weights
  setStatus("Fetching live published Inkling-2-Mini @ fcd43a4 BF16 weights via HTTP 206...");
  const realWeights: RealWeightEvalResult[] = [];
  for (const key of ["wq", "unembed"] as const) {
   const resp = await fetch(`./api/real-weight?name=${key}&maxRows=512`);
   if (!resp.ok) throw new Error(`real-weight ${key} HTTP ${resp.status}`);
   const tensorName = resp.headers.get("X-Tensor-Name") ?? key;
   const rows = Number(resp.headers.get("X-Tensor-Rows") ?? "0");
   const fullRows = Number(resp.headers.get("X-Tensor-Full-Rows") ?? "0");
   const cols = Number(resp.headers.get("X-Tensor-Cols") ?? "0");
   const fileOffset = Number(resp.headers.get("X-Tensor-File-Offset") ?? "0");
   const ab = await resp.arrayBuffer();
   if (ab.byteLength !== rows * cols * 2) throw new Error(`real-weight ${key} byteLength mismatch`);
   const bf16U32 = new Uint32Array(ab);
   const bf16F32 = unpackBf16(bf16U32);
   const rng = makeRng(key === "wq" ? 0x11112222 : 0x33334444);
   const x = new Float32Array(cols);
   for (let i = 0; i < cols; i++) x[i] = rng() * 0.6;
   const cpuQ8 = quantizeBf16ToQ8G64Cpu(bf16U32, rows, cols);
   const cpuQ6 = quantizeBf16ToQ6G64Cpu(bf16U32, rows, cols);
   const yBf16 = referenceBf16Matvec(
    bf16U32,
    x,
    rows,
    cols,
    key === "unembed" ? { softcap: LOGIT_SOFTCAP } : undefined,
   );
   const srcBuf = uploadU32(device, bf16U32, GPUBufferUsage.STORAGE, `rw_src_${key}`, tracked);
   const xBuf = uploadU32(device, x, GPUBufferUsage.STORAGE, `rw_x_${key}`, tracked);
   const q8Sz = denseQuantBufferSizes("q8", rows, cols);
   const q6Sz = denseQuantBufferSizes("q6", rows, cols);
   const q8D = makeBuf(device, q8Sz.dataBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, `rw_q8d_${key}`, tracked);
   const q8M = makeBuf(device, q8Sz.metaBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, `rw_q8m_${key}`, tracked);
   const q6Lo = makeBuf(device, q6Sz.lo4Bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, `rw_q6lo_${key}`, tracked);
   const q6Hi = makeBuf(device, q6Sz.hi2Bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, `rw_q6hi_${key}`, tracked);
   const q6M = makeBuf(device, q6Sz.metaBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, `rw_q6m_${key}`, tracked);
   const yQ8Buf = makeBuf(device, rows * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, `rw_yq8_${key}`, tracked);
   const yQ6Buf = makeBuf(device, rows * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, `rw_yq6_${key}`, tracked);
   const qP = uploadU32(device, denseQuantizeParams(rows, cols, 0, 0), GPUBufferUsage.UNIFORM, `rw_qp_${key}`, tracked);
   const mvP = uploadU32(
    device,
    denseQuantMatvecParams(rows, cols, { softcap: key === "unembed" ? LOGIT_SOFTCAP : 0 }),
    GPUBufferUsage.UNIFORM,
    `rw_mvp_${key}`,
    tracked,
   );
   const enc = device.createCommandEncoder();
   const pass = enc.beginComputePass();
   const [dx, dy, dz] = denseQuantizeDispatch(rows, cols);
   pass.setPipeline(dqDefault.quantizeQ8);
   pass.setBindGroup(
    0,
    bindBuffers(device!, dqDefault.quantizeQ8, [qP, srcBuf, q8D, q8M]),
   );
   pass.dispatchWorkgroups(dx, dy, dz);
   pass.setPipeline(dqDefault.quantizeQ6);
   pass.setBindGroup(
    0,
    bindBuffers(device!, dqDefault.quantizeQ6, [qP, srcBuf, q6Lo, q6Hi, q6M]),
   );
   pass.dispatchWorkgroups(dx, dy, dz);
   const q8Pipe = key === "unembed" ? dqDefault.q8MatvecSoftcap : dqDefault.q8Matvec;
   const q6Pipe = key === "unembed" ? dqDefault.q6MatvecSoftcap : dqDefault.q6Matvec;
   pass.setPipeline(q8Pipe);
   pass.setBindGroup(
    0,
    bindBuffers(device!, q8Pipe, [mvP, q8D, q8M, xBuf, yQ8Buf]),
   );
   pass.dispatchWorkgroups(denseQuantMatvecWorkgroups(rows, dqDefault.q8RowsPerSubgroup));
   pass.setPipeline(q6Pipe);
   pass.setBindGroup(
    0,
    bindBuffers(device!, q6Pipe, [mvP, q6Lo, q6Hi, q6M, xBuf, yQ6Buf]),
   );
   pass.dispatchWorkgroups(denseQuantMatvecWorkgroups(rows, dqDefault.q6RowsPerSubgroup));
   pass.end();
   device.queue.submit([enc.finish()]);
   const gpuQ8D = await readBackU32(device, q8D);
   const gpuQ8M = await readBackU32(device, q8M);
   const gpuQ6Lo = await readBackU32(device, q6Lo);
   const gpuQ6Hi = await readBackU32(device, q6Hi);
   const gpuQ6M = await readBackU32(device, q6M);
   const yQ8Gpu = await readBackF32(device, yQ8Buf);
   const yQ6Gpu = await readBackF32(device, yQ6Buf);
   let q8MetaDiffs = 0;
   for (let i = 0; i < cpuQ8.meta.length; i++) if (gpuQ8M[i] !== cpuQ8.meta[i]) q8MetaDiffs++;
   let q6MetaDiffs = 0;
   for (let i = 0; i < cpuQ6.meta.length; i++) if (gpuQ6M[i] !== cpuQ6.meta[i]) q6MetaDiffs++;
   const q8Cmp = compareQ8Codes(gpuQ8D, cpuQ8.data);
   const q6Cmp = compareQ6Codes(gpuQ6Lo, gpuQ6Hi, cpuQ6.lo4, cpuQ6.hi2, rows, cols);
   const gpuQ8Tensor = { rows, cols, data: gpuQ8D, meta: gpuQ8M };
   const gpuQ6Tensor = { rows, cols, lo4: gpuQ6Lo, hi2: gpuQ6Hi, meta: gpuQ6M };
   const yQ8Ref = referenceQ8G64Matvec(gpuQ8Tensor, x, {
    epilogue: key === "unembed" ? "softcap" : "none",
    softcap: key === "unembed" ? LOGIT_SOFTCAP : 0,
   });
   const yQ6Ref = referenceQ6G64Matvec(gpuQ6Tensor, x, {
    epilogue: key === "unembed" ? "softcap" : "none",
    softcap: key === "unembed" ? LOGIT_SOFTCAP : 0,
   });
   const q8GpuMatvecErr = maxAbsDiff(yQ8Gpu, yQ8Ref);
   const q6GpuMatvecErr = maxAbsDiff(yQ6Gpu, yQ6Ref);
   const wQ8 = dequantizeQ8G64Cpu(gpuQ8Tensor);
   const wQ6 = dequantizeQ6G64Cpu(gpuQ6Tensor);
   const q8WStat = cosineAndRelRms(wQ8, bf16F32);
   const q6WStat = cosineAndRelRms(wQ6, bf16F32);
   const q8OStat = cosineAndRelRms(yQ8Gpu, yBf16);
   const q6OStat = cosineAndRelRms(yQ6Gpu, yBf16);
   const bfArg = argmax(yBf16);
   const argmaxMatchQ8 = argmax(yQ8Gpu) === bfArg;
   const argmaxMatchQ6 = argmax(yQ6Gpu) === bfArg;
   const passed =
    q8MetaDiffs === 0 &&
    q6MetaDiffs === 0 &&
    q8Cmp.maxCodeDiff <= 1 &&
    q6Cmp.maxCodeDiff <= 1 &&
    q8GpuMatvecErr <= 5e-6 &&
    q6GpuMatvecErr <= 5e-6 &&
    q8OStat.cosine > 0.9999 &&
    q6OStat.cosine > 0.999;
   realWeights.push({
    key,
    tensorName,
    rows,
    fullRows,
    cols,
    fileOffset,
    q8MetaDiffs,
    q8MaxCodeDiff: q8Cmp.maxCodeDiff,
    q8GpuMatvecErr,
    q8WeightRelRms: q8WStat.relRms,
    q8OutRelRms: q8OStat.relRms,
    q8OutCosine: q8OStat.cosine,
    q6MetaDiffs,
    q6MaxCodeDiff: q6Cmp.maxCodeDiff,
    q6GpuMatvecErr,
    q6WeightRelRms: q6WStat.relRms,
    q6OutRelRms: q6OStat.relRms,
    q6OutCosine: q6OStat.cosine,
    argmaxMatchQ8,
    argmaxMatchQ6,
    passed,
   });
  }
  // 4. Full-Residency 24-Layer + 200,058-Row lm_head Allocation + On-the-Fly GPU Quantization
  setStatus("Allocating all 24 physical layers + 200,058-row lm_head & running on-the-fly GPU quantizers...");
  const NUM_LAYERS = 24;
  const QKV_ROWS = INKLING_FUSED_QKV_SLICES.all.rows; // 8600
  const WO_ROWS = HIDDEN_SIZE; // 2304
  const WO_COLS = 3072; // 24 heads * 128 head_dim (exact model.llm.layers.0.attn.wo_ud.weight shape [2304, 3072])
  const LM_ROWS = 200058;
  const COLS = HIDDEN_SIZE; // 2304
  const fillBufferOnGpu = (dst: GPUBuffer, seed: number, scale: number) => {
   const u32Count = dst.size / 4;
   const fp = new ArrayBuffer(16);
   new Uint32Array(fp, 0, 2).set([u32Count, seed >>> 0]);
   new Float32Array(fp, 8, 1)[0] = scale;
   const fpBuf = uploadU32(device!, fp, GPUBufferUsage.UNIFORM, "fill_p", tracked);
   const enc = device!.createCommandEncoder();
   const pass = enc.beginComputePass();
   pass.setPipeline(fillPipe);
   pass.setBindGroup(
    0,
    bindBuffers(device!, fillPipe, [fpBuf, dst]),
   );
   pass.dispatchWorkgroups(Math.min(65535, Math.ceil(u32Count / 256)));
   pass.end();
   device!.queue.submit([enc.finish()]);
  };
  interface LayerBuffers {
   bf16Qkv: GPUBuffer;
   bf16Wo: GPUBuffer;
   q8QkvD: GPUBuffer;
   q8QkvM: GPUBuffer;
   q8WoD: GPUBuffer;
   q8WoM: GPUBuffer;
   q6QkvLo: GPUBuffer;
   q6QkvHi: GPUBuffer;
   q6QkvM: GPUBuffer;
   q6WoLo: GPUBuffer;
   q6WoHi: GPUBuffer;
   q6WoM: GPUBuffer;
  }
  const q8QkvSz = denseQuantBufferSizes("q8", QKV_ROWS, COLS);
  const q8WoSz = denseQuantBufferSizes("q8", WO_ROWS, WO_COLS);
  const q6QkvSz = denseQuantBufferSizes("q6", QKV_ROWS, COLS);
  const q6WoSz = denseQuantBufferSizes("q6", WO_ROWS, WO_COLS);
  const q8LmSz = denseQuantBufferSizes("q8", LM_ROWS, COLS);
  const q6LmSz = denseQuantBufferSizes("q6", LM_ROWS, COLS);
  const layers: LayerBuffers[] = [];
  const qpQkv = uploadU32(device, denseQuantizeParams(QKV_ROWS, COLS), GPUBufferUsage.UNIFORM, "qp_qkv", tracked);
  const qpWo = uploadU32(device, denseQuantizeParams(WO_ROWS, WO_COLS), GPUBufferUsage.UNIFORM, "qp_wo", tracked);
  const qpLm = uploadU32(device, denseQuantizeParams(LM_ROWS, COLS), GPUBufferUsage.UNIFORM, "qp_lm", tracked);
  for (let l = 0; l < NUM_LAYERS; l++) {
   const bf16Qkv = makeBuf(device, QKV_ROWS * COLS * 2, GPUBufferUsage.STORAGE, `l${l}_bf16_qkv`, tracked);
   const bf16Wo = makeBuf(device, WO_ROWS * WO_COLS * 2, GPUBufferUsage.STORAGE, `l${l}_bf16_wo`, tracked);
   fillBufferOnGpu(bf16Qkv, 0x1000 + l * 17, 0.04);
   fillBufferOnGpu(bf16Wo, 0x2000 + l * 31, 0.04);
   const q8QkvD = makeBuf(device, q8QkvSz.dataBytes, GPUBufferUsage.STORAGE, `l${l}_q8_qkvd`, tracked);
   const q8QkvM = makeBuf(device, q8QkvSz.metaBytes, GPUBufferUsage.STORAGE, `l${l}_q8_qkvm`, tracked);
   const q8WoD = makeBuf(device, q8WoSz.dataBytes, GPUBufferUsage.STORAGE, `l${l}_q8_wod`, tracked);
   const q8WoM = makeBuf(device, q8WoSz.metaBytes, GPUBufferUsage.STORAGE, `l${l}_q8_wom`, tracked);
   const q6QkvLo = makeBuf(device, q6QkvSz.lo4Bytes, GPUBufferUsage.STORAGE, `l${l}_q6_qkvlo`, tracked);
   const q6QkvHi = makeBuf(device, q6QkvSz.hi2Bytes, GPUBufferUsage.STORAGE, `l${l}_q6_qkvhi`, tracked);
   const q6QkvM = makeBuf(device, q6QkvSz.metaBytes, GPUBufferUsage.STORAGE, `l${l}_q6_qkvm`, tracked);
   const q6WoLo = makeBuf(device, q6WoSz.lo4Bytes, GPUBufferUsage.STORAGE, `l${l}_q6_wolo`, tracked);
   const q6WoHi = makeBuf(device, q6WoSz.hi2Bytes, GPUBufferUsage.STORAGE, `l${l}_q6_wohi`, tracked);
   const q6WoM = makeBuf(device, q6WoSz.metaBytes, GPUBufferUsage.STORAGE, `l${l}_q6_wom`, tracked);
   const enc = device.createCommandEncoder();
   const pass = enc.beginComputePass();
   const [qdx, qdy, qdz] = denseQuantizeDispatch(QKV_ROWS, COLS);
   const [wdx, wdy, wdz] = denseQuantizeDispatch(WO_ROWS, WO_COLS);
   pass.setPipeline(dqDefault.quantizeQ8);
   pass.setBindGroup(
    0,
    bindBuffers(device!, dqDefault.quantizeQ8, [qpQkv, bf16Qkv, q8QkvD, q8QkvM]),
   );
   pass.dispatchWorkgroups(qdx, qdy, qdz);
   pass.setBindGroup(
    0,
    bindBuffers(device!, dqDefault.quantizeQ8, [qpWo, bf16Wo, q8WoD, q8WoM]),
   );
   pass.dispatchWorkgroups(wdx, wdy, wdz);
   pass.setPipeline(dqDefault.quantizeQ6);
   pass.setBindGroup(
    0,
    bindBuffers(device!, dqDefault.quantizeQ6, [qpQkv, bf16Qkv, q6QkvLo, q6QkvHi, q6QkvM]),
   );
   pass.dispatchWorkgroups(qdx, qdy, qdz);
   pass.setBindGroup(
    0,
    bindBuffers(device!, dqDefault.quantizeQ6, [qpWo, bf16Wo, q6WoLo, q6WoHi, q6WoM]),
   );
   pass.dispatchWorkgroups(wdx, wdy, wdz);
   pass.end();
   device.queue.submit([enc.finish()]);
   layers.push({ bf16Qkv, bf16Wo, q8QkvD, q8QkvM, q8WoD, q8WoM, q6QkvLo, q6QkvHi, q6QkvM, q6WoLo, q6WoHi, q6WoM });
  }
  const bf16Lm = makeBuf(device, LM_ROWS * COLS * 2, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "lm_bf16", tracked);
  fillBufferOnGpu(bf16Lm, 0x99997777, 0.035);
  const q8LmD = makeBuf(device, q8LmSz.dataBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "lm_q8d", tracked);
  const q8LmM = makeBuf(device, q8LmSz.metaBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "lm_q8m", tracked);
  const q6LmLo = makeBuf(device, q6LmSz.lo4Bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "lm_q6lo", tracked);
  const q6LmHi = makeBuf(device, q6LmSz.hi2Bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "lm_q6hi", tracked);
  const q6LmM = makeBuf(device, q6LmSz.metaBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "lm_q6m", tracked);
  await device.queue.onSubmittedWorkDone();
  const quantThroughput: QuantThroughputResult[] = [];
  const [lmDx, lmDy, lmDz] = denseQuantizeDispatch(LM_ROWS, COLS);
  const uniqueDenseBf16Bytes = NUM_LAYERS * (QKV_ROWS * COLS + WO_ROWS * WO_COLS) * 2 + LM_ROWS * COLS * 2;
  const lmSrcBytes = LM_ROWS * COLS * 2;
  {
   const q8Bg = bindBuffers(device!, dqDefault.quantizeQ8, [qpLm, bf16Lm, q8LmD, q8LmM]);
   const q6Bg = bindBuffers(device!, dqDefault.quantizeQ6, [qpLm, bf16Lm, q6LmLo, q6LmHi, q6LmM]);
   const qs = hasTimestamp ? device.createQuerySet({ type: "timestamp", count: 4 }) : null;
   const q8Times: number[] = [];
   const q6Times: number[] = [];
   for (let it = 0; it < 5; it++) {
    const t0 = performance.now();
    const enc = device.createCommandEncoder();
    const p1 = enc.beginComputePass(
     qs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {},
    );
    p1.setPipeline(dqDefault.quantizeQ8);
    p1.setBindGroup(0, q8Bg);
    p1.dispatchWorkgroups(lmDx, lmDy, lmDz);
    p1.end();
    const p2 = enc.beginComputePass(
     qs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 2, endOfPassWriteIndex: 3 } } : {},
    );
    p2.setPipeline(dqDefault.quantizeQ6);
    p2.setBindGroup(0, q6Bg);
    p2.dispatchWorkgroups(lmDx, lmDy, lmDz);
    p2.end();
    device.queue.submit([enc.finish()]);
    if (qs) {
     const [m8, m6] = await readTimestampsMs(device, qs, 4);
     if (it >= 1) {
      q8Times.push(m8!);
      q6Times.push(m6!);
     }
    } else {
     await device.queue.onSubmittedWorkDone();
     const half = (performance.now() - t0) / 2;
     if (it >= 1) {
      q8Times.push(half);
      q6Times.push(half);
     }
    }
   }
   qs?.destroy();
   q8Times.sort((a, b) => a - b);
   q6Times.sort((a, b) => a - b);
   const q8Ms = percentile(q8Times, 0.5);
   const q6Ms = percentile(q6Times, 0.5);
   const checkRows = [0, 32767, 32768, 65536, LM_ROWS - 1];
   let maxQ8RowDiff = 0;
   let maxQ6RowDiff = 0;
   const gpr = COLS / 64;
   for (const r of checkRows) {
    const bfRow = await readBackU32(device, bf16Lm, r * COLS * 2, COLS * 2);
    const c8 = quantizeBf16ToQ8G64Cpu(bfRow, 1, COLS);
    const c6 = quantizeBf16ToQ6G64Cpu(bfRow, 1, COLS);
    const g8M = await readBackU32(device, q8LmM, r * gpr * 4, gpr * 4);
    const g6M = await readBackU32(device, q6LmM, r * gpr * 4, gpr * 4);
    for (let g = 0; g < gpr; g++) {
     if (g8M[g] !== c8.meta[g]) maxQ8RowDiff++;
     if (g6M[g] !== c6.meta[g]) maxQ6RowDiff++;
    }
    const g8D = await readBackU32(device, q8LmD, r * COLS, COLS);
    const g6Lo = await readBackU32(device, q6LmLo, (r * COLS) / 2, COLS / 2);
    const g6Hi = await readBackU32(device, q6LmHi, (r * COLS) / 4, COLS / 4);
    maxQ8RowDiff = Math.max(maxQ8RowDiff, compareQ8Codes(g8D, c8.data).maxCodeDiff);
    maxQ6RowDiff = Math.max(maxQ6RowDiff, compareQ6Codes(g6Lo, g6Hi, c6.lo4, c6.hi2, 1, COLS).maxCodeDiff);
   }
   quantThroughput.push({
    format: "q8",
    srcBytes: lmSrcBytes,
    dstBytes: q8LmSz.totalBytes,
    compressionRatio: lmSrcBytes / q8LmSz.totalBytes,
    gpuMs: q8Ms,
    srcGBs: q8Ms > 0 ? lmSrcBytes / 1e9 / (q8Ms / 1e3) : 0,
    estFull212GBMs: q8Ms * (uniqueDenseBf16Bytes / lmSrcBytes),
    boundaryRowErr: maxQ8RowDiff,
    passed: maxQ8RowDiff <= 1 && q8Ms > 0,
   });
   quantThroughput.push({
    format: "q6",
    srcBytes: lmSrcBytes,
    dstBytes: q6LmSz.totalBytes,
    compressionRatio: lmSrcBytes / q6LmSz.totalBytes,
    gpuMs: q6Ms,
    srcGBs: q6Ms > 0 ? lmSrcBytes / 1e9 / (q6Ms / 1e3) : 0,
    estFull212GBMs: q6Ms * (uniqueDenseBf16Bytes / lmSrcBytes),
    boundaryRowErr: maxQ6RowDiff,
    passed: maxQ6RowDiff <= 1 && q6Ms > 0,
   });
   parityChecks.push({
    name: "lm_head_200058_2d_grid_boundary",
    passed: maxQ8RowDiff <= 1 && maxQ6RowDiff <= 1,
    maxAbsErr: Math.max(maxQ8RowDiff, maxQ6RowDiff),
    tolerance: 1,
    detail: `checked rows [0,32767,32768,65536,200057]: q8MaxDiff=${maxQ8RowDiff} q6MaxDiff=${maxQ6RowDiff}`,
   });
  }
  // 5. Sustained Interleaved 48-Visit Full-Shape Dense A/B (BF16 vs Q8 vs Q6)
  setStatus("Running sustained interleaved 48-visit real-shape dense A/B (BF16 vs Q8_G64 vs Q6_G64)...");
  const schedule = build48VisitSchedule();
  const rngX = makeRng(0xcafe4242);
  const xInit = new Float32Array(COLS);
  for (let i = 0; i < COLS; i++) xInit[i] = rngX() * 0.5;
  const xAttnInit = new Float32Array(WO_COLS);
  for (let i = 0; i < WO_COLS; i++) xAttnInit[i] = rngX() * 0.5;
  const xInBuf = uploadU32(device, xInit, GPUBufferUsage.STORAGE, "ab_x", tracked);
  const xAttnBuf = uploadU32(device, xAttnInit, GPUBufferUsage.STORAGE, "ab_x_attn", tracked);
  const qkvOutBuf = makeBuf(device, QKV_ROWS * 4, GPUBufferUsage.STORAGE, "ab_qkv_out", tracked);
  const residBuf = makeBuf(device, COLS * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, "ab_resid", tracked);
  const bfSliceDefs = [
   { name: "q", offset: INKLING_FUSED_QKV_SLICES.q.offset, rows: INKLING_FUSED_QKV_SLICES.q.rows },
   { name: "gate", offset: INKLING_FUSED_QKV_SLICES.gate.offset, rows: INKLING_FUSED_QKV_SLICES.gate.rows },
   { name: "r", offset: INKLING_FUSED_QKV_SLICES.r.offset, rows: INKLING_FUSED_QKV_SLICES.r.rows },
   { name: "sink", offset: INKLING_FUSED_QKV_SLICES.sink.offset, rows: INKLING_FUSED_QKV_SLICES.sink.rows },
   { name: "k", offset: INKLING_FUSED_QKV_SLICES.k.offset, rows: INKLING_FUSED_QKV_SLICES.k.rows },
   { name: "v", offset: INKLING_FUSED_QKV_SLICES.v.offset, rows: INKLING_FUSED_QKV_SLICES.v.rows },
  ];
  const bfSliceParams = bfSliceDefs.map((s) =>
   uploadU32(device!, bf16MatvecParams(s.rows, COLS), GPUBufferUsage.UNIFORM, `bf_p_${s.name}`, tracked),
  );
  const bfSliceOuts = bfSliceDefs.map((s) =>
   makeBuf(device!, s.rows * 4, GPUBufferUsage.STORAGE, `bf_out_${s.name}`, tracked),
  );
  const bfWoParam = uploadU32(device, bf16MatvecParams(WO_ROWS, WO_COLS), GPUBufferUsage.UNIFORM, "bf_p_wo", tracked);
  const bfLmParam = uploadU32(device, bf16MatvecParams(LM_ROWS, COLS, LOGIT_SOFTCAP), GPUBufferUsage.UNIFORM, "bf_p_lm", tracked);
  const dqAllParam = uploadU32(device, denseQuantMatvecParams(QKV_ROWS, COLS), GPUBufferUsage.UNIFORM, "dq_p_all", tracked);
  const dqQGrpParam = uploadU32(
   device,
   denseQuantMatvecParams(INKLING_FUSED_QKV_SLICES.qGroup.rows, COLS, { rowOffset: 0, outOffset: 0 }),
   GPUBufferUsage.UNIFORM,
   "dq_p_qg",
   tracked,
  );
  const dqKvParam = uploadU32(
   device,
   denseQuantMatvecParams(INKLING_FUSED_QKV_SLICES.kv.rows, COLS, {
    rowOffset: INKLING_FUSED_QKV_SLICES.kv.offset,
    outOffset: INKLING_FUSED_QKV_SLICES.kv.offset,
   }),
   GPUBufferUsage.UNIFORM,
   "dq_p_kv",
   tracked,
  );
  const dqWoParam = uploadU32(device, denseQuantMatvecParams(WO_ROWS, WO_COLS), GPUBufferUsage.UNIFORM, "dq_p_wo", tracked);
  const dqLmParam = uploadU32(
   device,
   denseQuantMatvecParams(LM_ROWS, COLS, { softcap: LOGIT_SOFTCAP }),
   GPUBufferUsage.UNIFORM,
   "dq_p_lm",
   tracked,
  );
  const bfLayerBgs = layers.map((lb) => ({
   slices: bfSliceDefs.map((s, si) =>
    bind(device!, bf16Pipes.matvec, [
      entry(0, bfSliceParams[si]!),
      entry(1, lb.bf16Qkv, { offset: s.offset * COLS * 2, size: s.rows * COLS * 2 }),
      entry(2, xInBuf),
      entry(3, bfSliceOuts[si]!),
     ]),
   ),
   wo: bindBuffers(device!, bf16Pipes.matvecAdd, [bfWoParam, lb.bf16Wo, xAttnBuf, residBuf]),
  }));
  interface RunnerSpec {
   label: string;
   format: "bf16" | DenseQuantFormat | "hybrid";
   rowsPerSubgroup: number;
   dispatches: number;
   attnReadGB: number;
   lmHeadReadGB: number;
   logitsOut: GPUBuffer;
   encode: (enc: GPUCommandEncoder, qs: GPUQuerySet | null) => void;
  }
  const attnReadBf16 = (48 * (QKV_ROWS * COLS + WO_ROWS * WO_COLS) * 2) / 1e9;
  const lmReadBf16 = (LM_ROWS * COLS * 2) / 1e9;
  const attnReadQ8 = (48 * (q8QkvSz.totalBytes + q8WoSz.totalBytes)) / 1e9;
  const lmReadQ8 = q8LmSz.totalBytes / 1e9;
  const attnReadQ6 = (48 * (q6QkvSz.totalBytes + q6WoSz.totalBytes)) / 1e9;
  const lmReadQ6 = q6LmSz.totalBytes / 1e9;
  const runners: RunnerSpec[] = [];
  // 1) Deployed BF16 unfused baseline
  {
   const logitsOut = makeBuf(device, LM_ROWS * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "out_bf16", tracked);
   const lmBg = bindBuffers(device!, bf16Pipes.matvecSoftcap, [bfLmParam, bf16Lm, xInBuf, logitsOut]);
   runners.push({
    label: "BF16 unfused (deployed bf16-dense.ts)",
    format: "bf16",
    rowsPerSubgroup: 4,
    dispatches: 337,
    attnReadGB: attnReadBf16,
    lmHeadReadGB: lmReadBf16,
    logitsOut,
    encode: (enc, qs) => {
     const p1 = enc.beginComputePass(
      qs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {},
     );
     for (const v of schedule) {
      const lbg = bfLayerBgs[v.layer]!;
      p1.setPipeline(bf16Pipes.matvec);
      for (let si = 0; si < bfSliceDefs.length; si++) {
       p1.setBindGroup(0, lbg.slices[si]!);
       p1.dispatchWorkgroups(bf16MatvecWorkgroups(bfSliceDefs[si]!.rows));
      }
      p1.setPipeline(bf16Pipes.matvecAdd);
      p1.setBindGroup(0, lbg.wo);
      p1.dispatchWorkgroups(bf16MatvecWorkgroups(WO_ROWS));
     }
     p1.end();
     const p2 = enc.beginComputePass(
      qs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 2, endOfPassWriteIndex: 3 } } : {},
     );
     p2.setPipeline(bf16Pipes.matvecSoftcap);
     p2.setBindGroup(0, lmBg);
     p2.dispatchWorkgroups(bf16MatvecWorkgroups(LM_ROWS));
     p2.end();
    },
   });
  }
  // 2) Q8_G64 fused (default vec2/R2, plus vec4/R2)
  const q8Configs = [
   { tag: "vec2_r2", label: "Q8_G64 fused (default vec2/R2)", rps: 2 as DenseQuantRowsPerSubgroup, pipes: dqDefault },
   { tag: "vec4_r2", label: "Q8_G64 fused (vec4/R2)", rps: 2 as DenseQuantRowsPerSubgroup, pipes: dqSgR2Vec4 },
  ];
  const defaultQ8WgLm = denseQuantMatvecWorkgroups(LM_ROWS, dqDefault.q8RowsPerSubgroup);
  for (const { tag, label, rps, pipes } of q8Configs) {
   const logitsOut = makeBuf(device, LM_ROWS * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, `out_q8_${tag}`, tracked);
   const lBgs = layers.map((lb) => ({
    all: bindBuffers(device!, pipes.q8Matvec, [dqAllParam, lb.q8QkvD, lb.q8QkvM, xInBuf, qkvOutBuf]),
    qGrp: bindBuffers(device!, pipes.q8Matvec, [dqQGrpParam, lb.q8QkvD, lb.q8QkvM, xInBuf, qkvOutBuf]),
    kv: bindBuffers(device!, pipes.q8Matvec, [dqKvParam, lb.q8QkvD, lb.q8QkvM, xInBuf, qkvOutBuf]),
    wo: bindBuffers(device!, pipes.q8MatvecAdd, [dqWoParam, lb.q8WoD, lb.q8WoM, xAttnBuf, residBuf]),
   }));
   const lmBg = bindBuffers(device!, pipes.q8MatvecSoftcap, [dqLmParam, q8LmD, q8LmM, xInBuf, logitsOut]);
   const wgAll = denseQuantMatvecWorkgroups(QKV_ROWS, rps);
   const wgQGrp = denseQuantMatvecWorkgroups(INKLING_FUSED_QKV_SLICES.qGroup.rows, rps);
   const wgKv = denseQuantMatvecWorkgroups(INKLING_FUSED_QKV_SLICES.kv.rows, rps);
   const wgWo = denseQuantMatvecWorkgroups(WO_ROWS, rps);
   const wgLm = denseQuantMatvecWorkgroups(LM_ROWS, rps);
   runners.push({
    label,
    format: "q8",
    rowsPerSubgroup: rps,
    dispatches: 121,
    attnReadGB: attnReadQ8,
    lmHeadReadGB: lmReadQ8,
    logitsOut,
    encode: (enc, qs) => {
     const p1 = enc.beginComputePass(
      qs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {},
     );
     for (const v of schedule) {
      const lbg = lBgs[v.layer]!;
      p1.setPipeline(pipes.q8Matvec);
      if (v.isMessagePass) {
       p1.setBindGroup(0, lbg.qGrp);
       p1.dispatchWorkgroups(wgQGrp);
       p1.setBindGroup(0, lbg.kv);
       p1.dispatchWorkgroups(wgKv);
      } else {
       p1.setBindGroup(0, lbg.all);
       p1.dispatchWorkgroups(wgAll);
      }
      p1.setPipeline(pipes.q8MatvecAdd);
      p1.setBindGroup(0, lbg.wo);
      p1.dispatchWorkgroups(wgWo);
     }
     p1.end();
     const p2 = enc.beginComputePass(
      qs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 2, endOfPassWriteIndex: 3 } } : {},
     );
     p2.setPipeline(pipes.q8MatvecSoftcap);
     p2.setBindGroup(0, lmBg);
     p2.dispatchWorkgroups(wgLm);
     p2.end();
    },
   });
  }
  // 3) Q6_G64 fused (default R4 & R2) + Hybrid (Q6_G64 attn + Q8_G64 lm_head)
  let defaultQ6LayerBgs: Array<{ all: GPUBindGroup; qGrp: GPUBindGroup; kv: GPUBindGroup; wo: GPUBindGroup }> | null = null;
  for (const rps of [4, 2] as DenseQuantRowsPerSubgroup[]) {
   const pipes = rps === 4 ? dqDefault : dqSgR2Vec4;
   const logitsOut = makeBuf(device, LM_ROWS * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, `out_q6_r${rps}`, tracked);
   const lBgs = layers.map((lb) => ({
    all: bindBuffers(device!, pipes.q6Matvec, [dqAllParam, lb.q6QkvLo, lb.q6QkvHi, lb.q6QkvM, xInBuf, qkvOutBuf]),
    qGrp: bindBuffers(device!, pipes.q6Matvec, [dqQGrpParam, lb.q6QkvLo, lb.q6QkvHi, lb.q6QkvM, xInBuf, qkvOutBuf]),
    kv: bindBuffers(device!, pipes.q6Matvec, [dqKvParam, lb.q6QkvLo, lb.q6QkvHi, lb.q6QkvM, xInBuf, qkvOutBuf]),
    wo: bindBuffers(device!, pipes.q6MatvecAdd, [dqWoParam, lb.q6WoLo, lb.q6WoHi, lb.q6WoM, xAttnBuf, residBuf]),
   }));
   if (rps === 4) defaultQ6LayerBgs = lBgs;
   const lmBg = bindBuffers(device!, pipes.q6MatvecSoftcap, [dqLmParam, q6LmLo, q6LmHi, q6LmM, xInBuf, logitsOut]);
   const wgAll = denseQuantMatvecWorkgroups(QKV_ROWS, rps);
   const wgQGrp = denseQuantMatvecWorkgroups(INKLING_FUSED_QKV_SLICES.qGroup.rows, rps);
   const wgKv = denseQuantMatvecWorkgroups(INKLING_FUSED_QKV_SLICES.kv.rows, rps);
   const wgWo = denseQuantMatvecWorkgroups(WO_ROWS, rps);
   const wgLm = denseQuantMatvecWorkgroups(LM_ROWS, rps);
   runners.push({
    label: rps === 4 ? "Q6_G64 fused (default R4)" : "Q6_G64 fused (R2)",
    format: "q6",
    rowsPerSubgroup: rps,
    dispatches: 121,
    attnReadGB: attnReadQ6,
    lmHeadReadGB: lmReadQ6,
    logitsOut,
    encode: (enc, qs) => {
     const p1 = enc.beginComputePass(
      qs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {},
     );
     for (const v of schedule) {
      const lbg = lBgs[v.layer]!;
      p1.setPipeline(pipes.q6Matvec);
      if (v.isMessagePass) {
       p1.setBindGroup(0, lbg.qGrp);
       p1.dispatchWorkgroups(wgQGrp);
       p1.setBindGroup(0, lbg.kv);
       p1.dispatchWorkgroups(wgKv);
      } else {
       p1.setBindGroup(0, lbg.all);
       p1.dispatchWorkgroups(wgAll);
      }
      p1.setPipeline(pipes.q6MatvecAdd);
      p1.setBindGroup(0, lbg.wo);
      p1.dispatchWorkgroups(wgWo);
     }
     p1.end();
     const p2 = enc.beginComputePass(
      qs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 2, endOfPassWriteIndex: 3 } } : {},
     );
     p2.setPipeline(pipes.q6MatvecSoftcap);
     p2.setBindGroup(0, lmBg);
     p2.dispatchWorkgroups(wgLm);
     p2.end();
    },
   });
  }
  // 4) Hybrid: Q6_G64 R4 attention + Q8_G64 vec4/R2 lm_head (high logit fidelity + low attn DRAM)
  if (defaultQ6LayerBgs) {
   const logitsOut = makeBuf(device, LM_ROWS * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "out_hybrid", tracked);
   const hybridLmBg = bindBuffers(device!, dqDefault.q8MatvecSoftcap, [dqLmParam, q8LmD, q8LmM, xInBuf, logitsOut]);
   const lBgs = defaultQ6LayerBgs;
   const wgAll = denseQuantMatvecWorkgroups(QKV_ROWS, 4);
   const wgQGrp = denseQuantMatvecWorkgroups(INKLING_FUSED_QKV_SLICES.qGroup.rows, 4);
   const wgKv = denseQuantMatvecWorkgroups(INKLING_FUSED_QKV_SLICES.kv.rows, 4);
   const wgWo = denseQuantMatvecWorkgroups(WO_ROWS, 4);
   runners.push({
    label: "Hybrid fused (Q6 attn + Q8 lm_head)",
    format: "hybrid",
    rowsPerSubgroup: 4,
    dispatches: 121,
    attnReadGB: attnReadQ6,
    lmHeadReadGB: lmReadQ8,
    logitsOut,
    encode: (enc, qs) => {
     const p1 = enc.beginComputePass(
      qs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {},
     );
     for (const v of schedule) {
      const lbg = lBgs[v.layer]!;
      p1.setPipeline(dqDefault.q6Matvec);
      if (v.isMessagePass) {
       p1.setBindGroup(0, lbg.qGrp);
       p1.dispatchWorkgroups(wgQGrp);
       p1.setBindGroup(0, lbg.kv);
       p1.dispatchWorkgroups(wgKv);
      } else {
       p1.setBindGroup(0, lbg.all);
       p1.dispatchWorkgroups(wgAll);
      }
      p1.setPipeline(dqDefault.q6MatvecAdd);
      p1.setBindGroup(0, lbg.wo);
      p1.dispatchWorkgroups(wgWo);
     }
     p1.end();
     const p2 = enc.beginComputePass(
      qs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 2, endOfPassWriteIndex: 3 } } : {},
     );
     p2.setPipeline(dqDefault.q8MatvecSoftcap);
     p2.setBindGroup(0, hybridLmBg);
     p2.dispatchWorkgroups(defaultQ8WgLm);
     p2.end();
    },
   });
  }
  const AB_WARMUP = 2;
  const AB_MEASURED = 10;
  const attnSamples: number[][] = runners.map(() => []);
  const lmSamples: number[][] = runners.map(() => []);
  const totSamples: number[][] = runners.map(() => []);
  const qs = hasTimestamp ? device.createQuerySet({ type: "timestamp", count: 4 }) : null;
  for (let round = 0; round < AB_WARMUP + AB_MEASURED; round++) {
   for (let k = 0; k < runners.length; k++) {
    const ri = (k + round) % runners.length;
    const r = runners[ri]!;
    const t0 = performance.now();
    const enc = device.createCommandEncoder();
    r.encode(enc, qs);
    device.queue.submit([enc.finish()]);
    let attnMs: number;
    let lmMs: number;
    if (qs) {
     const [a, b] = await readTimestampsMs(device, qs, 4);
     attnMs = a!;
     lmMs = b!;
    } else {
     await device.queue.onSubmittedWorkDone();
     const dt = performance.now() - t0;
     throw new Error("Separate component timestamps unavailable");
    }
    if (round >= AB_WARMUP) {
     attnSamples[ri]!.push(attnMs);
     lmSamples[ri]!.push(lmMs);
     totSamples[ri]!.push(attnMs + lmMs);
    }
   }
  }
  qs?.destroy();
  const logitsAll: Float32Array[] = [];
  for (const r of runners) logitsAll.push(await readBackF32(device, r.logitsOut));
  const bfLogits = logitsAll[0]!;
  const q8R4vsR2MaxDiff = Math.max(maxAbsDiff(logitsAll[1]!, logitsAll[2]!), maxAbsDiff(logitsAll[1]!, logitsAll[5]!));
  const q6R4vsR2MaxDiff = maxAbsDiff(logitsAll[3]!, logitsAll[4]!);
  parityChecks.push({
   name: "ab_200058_logits_r4_vs_r2_parity",
   passed: q8R4vsR2MaxDiff <= 1e-5 && q6R4vsR2MaxDiff <= 1e-5,
   maxAbsErr: Math.max(q8R4vsR2MaxDiff, q6R4vsR2MaxDiff),
   tolerance: 1e-5,
   detail: `Q8 R4-vs-R2=${q8R4vsR2MaxDiff.toExponential(2)}, Q6 R4-vs-R2=${q6R4vsR2MaxDiff.toExponential(2)}`,
  });
  const abBench: BenchVariantResult[] = [];
  let bfAttnP10 = 1;
  let bfLmP10 = 1;
  let bfTotP10 = 1;
  for (let i = 0; i < runners.length; i++) {
   const r = runners[i]!;
   const aS = attnSamples[i]!.slice().sort((a, b) => a - b);
   const lS = lmSamples[i]!.slice().sort((a, b) => a - b);
   const tS = totSamples[i]!.slice().sort((a, b) => a - b);
   const attnP10Ms = percentile(aS, 0.1);
   const attnMedianMs = percentile(aS, 0.5);
   const lmHeadP10Ms = percentile(lS, 0.1);
   const lmHeadMedianMs = percentile(lS, 0.5);
   const totalP10Ms = percentile(tS, 0.1);
   const totalMedianMs = percentile(tS, 0.5);
   if (i === 0) {
    bfAttnP10 = attnP10Ms;
    bfLmP10 = lmHeadP10Ms;
    bfTotP10 = totalP10Ms;
   }
   const totalReadGB = r.attnReadGB + r.lmHeadReadGB;
   const totalGBs = totalP10Ms > 0 ? totalReadGB / (totalP10Ms / 1e3) : 0;
   const cos = i === 0 ? 1.0 : cosineAndRelRms(logitsAll[i]!, bfLogits).cosine;
   abBench.push({
    label: r.label,
    format: r.format,
    rowsPerSubgroup: r.rowsPerSubgroup,
    dispatches: r.dispatches,
    attnReadGB: r.attnReadGB,
    lmHeadReadGB: r.lmHeadReadGB,
    totalReadGB,
    attnP10Ms,
    attnMedianMs,
    lmHeadP10Ms,
    lmHeadMedianMs,
    totalP10Ms,
    totalMedianMs,
    totalGBs,
    pctOfCeiling: streamingCeilingGBs > 0 ? (100 * totalGBs) / streamingCeilingGBs : 0,
    speedupVsBf16: totalP10Ms > 0 ? bfTotP10 / totalP10Ms : 0,
    attnSpeedupVsBf16: attnP10Ms > 0 ? bfAttnP10 / attnP10Ms : 0,
    lmHeadSpeedupVsBf16: lmHeadP10Ms > 0 ? bfLmP10 / lmHeadP10Ms : 0,
    logitCosineVsBf16: cos,
    allFiniteNonZero: isAllFiniteNonZero(logitsAll[i]!),
   });
  }
  for (const b of tracked) {
   try {
    b.destroy();
   } catch {
   }
  }
  await closeScopes();
  device.destroy();
  devicesDestroyed = 1;
  device = null;
  const allParityPass = parityChecks.every((c) => c.passed);
  const allRealPass = realWeights.every((r) => r.passed);
  const allQuantPass = quantThroughput.every((q) => q.passed);
  const allBenchFinite = abBench.every((b) => b.allFiniteNonZero && b.totalP10Ms > 0);
  const ok = allParityPass && allRealPass && allQuantPass && allBenchFinite && gpuErrors.length === 0;
  if (!ok) throw new Error("Dense numeric, timing or GPU verification failed");
  return {
   ok,
   timestamp: new Date().toISOString(),
   adapter: {
    vendor: info.vendor || "unknown",
    architecture: info.architecture || "unknown",
    device: info.device || "unknown",
    description: info.description || "unknown",
   },
   features: { subgroups: hasSubgroups, timestampQuery: hasTimestamp },
   limits: {
    maxBufferSizeMB: Math.round(maxBufferSize / (1024 * 1024)),
    maxStorageBindingMB: Math.round(maxStorageBinding / (1024 * 1024)),
   },
   devicesCreated,
   devicesDestroyed,
   gpuErrors,
   streamingCeilingGBs,
   streamingBytesMB: streamBytes / (1024 * 1024),
   parityChecks,
   realWeights,
   quantThroughput,
   abBench,
   abRounds: AB_MEASURED,
   abWarmup: AB_WARMUP,
   abPairParity: { q8R4vsR2MaxDiff, q6R4vsR2MaxDiff },
  };
 } catch (err) {
  for (const b of tracked) {
   try {
    b.destroy();
   } catch {
   }
  }
  if (device) {
   await closeScopes();
   device.destroy();
   devicesDestroyed = 1;
  }
  return {
   ok: false,
   timestamp: new Date().toISOString(),
   adapter: { vendor: "unknown", architecture: "unknown", device: "unknown", description: "unknown" },
   features: { subgroups: false, timestampQuery: false },
   limits: { maxBufferSizeMB: 0, maxStorageBindingMB: 0 },
   devicesCreated,
   devicesDestroyed,
   gpuErrors,
   streamingCeilingGBs: 0,
   streamingBytesMB: 0,
   parityChecks: [],
   realWeights: [],
   quantThroughput: [],
   abBench: [],
   abRounds: 0,
   abWarmup: 0,
   abPairParity: { q8R4vsR2MaxDiff: 0, q6R4vsR2MaxDiff: 0 },
   error: err instanceof Error ? err.message : String(err),
  };
 }
}
async function main(): Promise<void> {
 const report = await runBenchmark();
 setStatus(report.ok ? "ALL PASSED" : `RUN FAILED: ${report.error ?? "check details"}`);
 try {
  await fetch("./done", {
   method: "POST",
   headers: { "content-type": "application/json" },
   body: JSON.stringify(report),
  });
 } catch (e) {
  console.error("Failed to post /done:", e);
 }
 window.location.replace("./report");
}
void main();
