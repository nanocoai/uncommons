// SPDX-License-Identifier: MIT
// Unified 2.2 Q4G64 sharded checkpoint layout, 256-byte aligned multi-GPUBuffer packer,
// and exact CPU Q4G64 reference for the 48-visit Inkling Looped-MoE scaffold
// (6 prelude + 3x12 middle with prelude-restart & bank-mix + 6 postlude, 48 KV+conv4 slots,
// and DSpark 4-tap feature capture at visits 5, 23, 41, 48).

import type { WeightBuffer } from "../loader/gpu-buffers.ts";
import { HEAD_DIM } from "../webgpu/attention.ts";
import { dequantizeQ4, fromF16Bits, Q4_GROUP, quantizeQ4, referenceMatVec, toF16Bits, type Q4Matrix } from "../webgpu/q4.ts";
import { createPrng } from "./reference.ts";
import { buildLoopedSchedule, type LogicalLayerSlot } from "./types.ts";

export const BUFFER_ALIGN = 256; // WebGPU minStorageBufferOffsetAlignment (matches 2.2a #406 contract)
export const CONV_KERNEL = 4; // Causal short conv kernel size (3-token recurrent state per slot)
export const DSPARK_TAP_VISITS = [5, 23, 41] as const; // Inputs to global layers of passes 1, 2, 3 (+48 = final)

const LEGACY_CONTEXT_LIMIT = 512;
const LOCAL_ATTENTION_WINDOW = 1024;

export function usesPackedQ4Kv(cfg: Q4LoopedMoeConfig): boolean {
  return cfg.maxSeqLen > LEGACY_CONTEXT_LIMIT;
}

/** Zero means full context. Every sixth physical layer is global across all its loop visits. */
export function q4AttentionWindow(cfg: Q4LoopedMoeConfig, physicalLayer: number): number {
  return usesPackedQ4Kv(cfg) && physicalLayer % 6 !== 5
    ? Math.min(cfg.maxSeqLen, LOCAL_ATTENTION_WINDOW)
    : 0;
}

export function validateQ4Position(cfg: Q4LoopedMoeConfig, pos: number): void {
  if (!Number.isInteger(pos) || pos < 0 || pos >= cfg.maxSeqLen) {
    throw new RangeError(`Token position must be within 0..${cfg.maxSeqLen - 1}`);
  }
}

export interface Q4LoopedMoeConfig {
  vocabSize: number;
  hiddenSize: number;
  numHeads: number;
  numKvHeads: number;
  headDim: number;
  physicalLayers: number;
  loopCount: number;
  numExperts: number;
  topK: number;
  expertIntermediateSize: number;
  maxSeqLen: number;
  ropeTheta: number;
  rmsNormEps: number;
  gateSoftcap: number;
  upSoftcap: number;
  logitSoftcap: number;
  /** Max bytes per WeightBuffer shard segment (multiple of 256). Ensures zero tensors straddle GPUBuffers. */
  bufferSegmentBytes: number;
}

/** Synthetic Q4G64 Inkling-topology parity model (~24 MiB Q4G64 across 4 x 8 MiB GPUBuffers). */
export const DEFAULT_Q4_INKLING_CONFIG: Q4LoopedMoeConfig = {
  vocabSize: 256,
  hiddenSize: 256,
  numHeads: 8,
  numKvHeads: 4,
  headDim: 32,
  physicalLayers: 24,
  loopCount: 3,
  numExperts: 8,
  topK: 2,
  expertIntermediateSize: 256,
  maxSeqLen: 128,
  ropeTheta: 10_000,
  rmsNormEps: 1e-5,
  gateSoftcap: 4.0,
  upSoftcap: 25.0,
  logitSoftcap: 30.0,
  bufferSegmentBytes: 8 * 1024 * 1024,
};

export interface TensorSlice {
  offset: number;
  byteLength: number;
}

export interface Q4MatrixSlice {
  rows: number;
  cols: number;
  qweight: TensorSlice;
  scaleBias: TensorSlice;
}

export interface Q4LayerSlices {
  /** Per-pass pre-attention RMSNorm gains: [loopCount, hiddenSize] f32. */
  attnNorm: TensorSlice;
  /** Per-pass pre-FFN RMSNorm gains: [loopCount, hiddenSize] f32. */
  ffnNorm: TensorSlice;
  /** Per-pass causal depthwise conv4 weights: [loopCount, CONV_KERNEL, hiddenSize] f32. */
  convW: TensorSlice;
  /** Fused QKV projection: (queryWidth + 2 * kvDim) x hiddenSize in Q4G64. */
  qkv: Q4MatrixSlice;
  /** Attention output projection: hiddenSize x queryWidth in Q4G64. */
  wo: Q4MatrixSlice;
  /** MoE router weights: [numExperts, hiddenSize] f32. */
  router: TensorSlice;
  /** Stacked per-expert fused Gate+Up: (numExperts * 2 * expertIntermediateSize) x hiddenSize in Q4G64. */
  expertGateUp: Q4MatrixSlice;
  /** Stacked per-expert Down: (numExperts * hiddenSize) x expertIntermediateSize in Q4G64. */
  expertDown: Q4MatrixSlice;
}

export interface Q4CheckpointManifest {
  version: 1;
  format: "q4g64_inkling_scaffold";
  config: Q4LoopedMoeConfig;
  totalBytes: number;
  bufferSegmentBytes: number;
  shardCount: number;
  q4WeightBytes: number;
  equivalentFp32Bytes: number;
  embed: TensorSlice;
  /** Bank-mix residual gains for middle passes 1..loopCount-1: [loopCount - 1, hiddenSize] f32. */
  bankGain: TensorSlice;
  layers: Q4LayerSlices[];
  finalNorm: TensorSlice;
  lmHead: Q4MatrixSlice;
}

export function validateQ4Config(cfg: Q4LoopedMoeConfig): void {
  if (cfg.hiddenSize % Q4_GROUP !== 0 || cfg.expertIntermediateSize % Q4_GROUP !== 0) {
    throw new RangeError(`hiddenSize and expertIntermediateSize must be multiples of ${Q4_GROUP}`);
  }
  if (![cfg.numHeads, cfg.numKvHeads, cfg.headDim].every((n) => Number.isSafeInteger(n) && n > 0) ||
      cfg.numHeads % cfg.numKvHeads !== 0 || cfg.headDim % 2 !== 0) {
    throw new RangeError("Invalid GQA/headDim dimensions");
  }
  const qDim = cfg.numHeads * cfg.headDim;
  if (!Number.isSafeInteger(qDim) || qDim % Q4_GROUP !== 0) {
    throw new RangeError(`Query width must be a multiple of ${Q4_GROUP}`);
  }
  if (cfg.physicalLayers < 4 || cfg.physicalLayers % 4 !== 0 || cfg.loopCount < 2) {
    throw new RangeError("Inkling 6+3x12+6 topology requires physicalLayers divisible by 4 and loopCount >= 2");
  }
  if (!Number.isInteger(cfg.topK) || !Number.isInteger(cfg.numExperts) ||
      cfg.topK < 1 || cfg.topK > cfg.numExperts || cfg.numExperts > 128 || cfg.topK > 8) {
    throw new RangeError("Expected 1 <= topK <= min(8, numExperts) and numExperts <= 128");
  }
  if (!Number.isInteger(cfg.maxSeqLen) || cfg.maxSeqLen < 1 || cfg.maxSeqLen > 32768) {
    throw new RangeError("maxSeqLen must be within 1..32768");
  }
  if (usesPackedQ4Kv(cfg) && (cfg.headDim !== HEAD_DIM || cfg.numHeads / cfg.numKvHeads > 8)) {
    throw new RangeError(`Long-context Q4 attention requires ${HEAD_DIM}-wide heads and at most 8 query heads per KV head`);
  }
  if (cfg.bufferSegmentBytes % BUFFER_ALIGN !== 0 || cfg.bufferSegmentBytes < 65536) {
    throw new RangeError("bufferSegmentBytes must be a multiple of 256 and >= 65536");
  }
}

export function validateQ4AttentionMatrices(manifest: Q4CheckpointManifest): void {
  const { config: cfg } = manifest;
  const qDim = cfg.numHeads * cfg.headDim;
  const qkvRows = qDim + 2 * cfg.numKvHeads * cfg.headDim;
  for (const [layer, { qkv, wo }] of manifest.layers.entries()) {
    if (qkv.rows !== qkvRows || qkv.cols !== cfg.hiddenSize ||
        wo.rows !== cfg.hiddenSize || wo.cols !== qDim) {
      throw new RangeError(`Layer ${layer} Q4 attention projections do not match the query and hidden widths`);
    }
  }
}

export function buildInklingVisitSchedule(cfg: Q4LoopedMoeConfig): LogicalLayerSlot[] {
  return buildLoopedSchedule({
    ...cfg,
    scheduleMode: "inkling_6_3x12_6",
  });
}

class ShardedPacker {
  private cursor = 0;
  private readonly chunks: { offset: number; data: Uint8Array }[] = [];
  readonly segmentBytes: number;

  constructor(segmentBytes: number) {
    this.segmentBytes = segmentBytes;
  }

  private align256(n: number): number {
    return Math.ceil(n / BUFFER_ALIGN) * BUFFER_ALIGN;
  }

  alloc(view: ArrayBufferView): TensorSlice {
    const byteLength = view.byteLength;
    if (byteLength > this.segmentBytes) {
      throw new RangeError(`Tensor (${byteLength} B) exceeds bufferSegmentBytes (${this.segmentBytes} B)`);
    }
    let off = this.align256(this.cursor);
    const segStart = Math.floor(off / this.segmentBytes) * this.segmentBytes;
    if (off + byteLength > segStart + this.segmentBytes) {
      off = segStart + this.segmentBytes;
    }
    const copy = new Uint8Array(byteLength);
    copy.set(new Uint8Array(view.buffer, view.byteOffset, byteLength));
    this.chunks.push({ offset: off, data: copy });
    this.cursor = off + byteLength;
    return { offset: off, byteLength };
  }

  allocQ4(m: Q4Matrix): Q4MatrixSlice {
    const qweight = this.alloc(m.qweight);
    const scaleBias = this.alloc(m.scaleBias);
    return { rows: m.rows, cols: m.cols, qweight, scaleBias };
  }

  finish(): Uint8Array<ArrayBuffer> {
    const total = this.align256(this.cursor);
    const out = new Uint8Array(total);
    for (const c of this.chunks) out.set(c.data, c.offset);
    return out;
  }
}

/** Resolve a 256-byte aligned TensorSlice to its owning WeightBuffer without copying. */
export function resolveWeightSlice(
  weightBuffers: readonly WeightBuffer[],
  slice: TensorSlice,
): { buffer: GPUBuffer; offset: number; size: number } {
  if (slice.offset % BUFFER_ALIGN !== 0) {
    throw new RangeError(`Slice offset ${slice.offset} is not ${BUFFER_ALIGN}-byte aligned`);
  }
  const end = slice.offset + slice.byteLength;
  for (const wb of weightBuffers) {
    if (slice.offset >= wb.offset && end <= wb.offset + wb.byteLength) {
      const localOffset = slice.offset - wb.offset;
      if (localOffset % BUFFER_ALIGN !== 0) {
        throw new RangeError(`Local buffer offset ${localOffset} is not ${BUFFER_ALIGN}-byte aligned`);
      }
      return { buffer: wb.buffer, offset: localOffset, size: Math.ceil(slice.byteLength / 4) * 4 };
    }
  }
  throw new RangeError(
    `TensorSlice [${slice.offset}, ${end}) straddles or falls outside WeightBuffer segments`,
  );
}

/** Build a deterministic, 256-byte-aligned, multi-buffer-safe Q4G64 Inkling-topology synthetic checkpoint. */
export function packSyntheticQ4Checkpoint(
  cfg: Q4LoopedMoeConfig,
  seed = 0x2200_2026,
): { bytes: Uint8Array<ArrayBuffer>; manifest: Q4CheckpointManifest } {
  validateQ4Config(cfg);
  const rng = createPrng(seed);
  const packer = new ShardedPacker(cfg.bufferSegmentBytes);

  const randF32 = (n: number, scale: number): Float32Array => {
    const arr = new Float32Array(n);
    for (let i = 0; i < n; i++) arr[i] = (rng() * 2 - 1) * scale;
    return arr;
  };

  const h = cfg.hiddenSize;
  const kvDim = cfg.numKvHeads * cfg.headDim;
  const qDim = cfg.numHeads * cfg.headDim;
  const qkvRows = qDim + 2 * kvDim;
  const eInter = cfg.expertIntermediateSize;
  const nExp = cfg.numExperts;

  let q4WeightBytes = 0;
  let equivalentFp32Bytes = 0;
  const trackQ4 = (rows: number, cols: number, slice: Q4MatrixSlice) => {
    q4WeightBytes += slice.qweight.byteLength + slice.scaleBias.byteLength;
    equivalentFp32Bytes += rows * cols * 4;
    return slice;
  };

  const embed = packer.alloc(randF32(cfg.vocabSize * h, 0.7));

  // Learned per-pass bank-mix residual gains (middle passes 1..loopCount-1)
  const bankGainArr = new Float32Array((cfg.loopCount - 1) * h);
  for (let p = 0; p < cfg.loopCount - 1; p++) {
    const baseGain = 0.25 + p * 0.12;
    for (let d = 0; d < h; d++) bankGainArr[p * h + d] = baseGain + (rng() * 2 - 1) * 0.05;
  }
  const bankGain = packer.alloc(bankGainArr);

  const attnScale = 0.30 / Math.sqrt(h);
  const expertScale = 0.26 / Math.sqrt(h);
  const downScale = 0.22 / Math.sqrt(eInter);

  const layers: Q4LayerSlices[] = [];
  for (let l = 0; l < cfg.physicalLayers; l++) {
    const attnNormArr = new Float32Array(cfg.loopCount * h);
    const ffnNormArr = new Float32Array(cfg.loopCount * h);
    const convWArr = new Float32Array(cfg.loopCount * CONV_KERNEL * h);

    for (let loop = 0; loop < cfg.loopCount; loop++) {
      const aBias = Math.max(0.55, 1.0 - loop * 0.12);
      const fBias = 1.0 + loop * 0.12;
      for (let d = 0; d < h; d++) {
        attnNormArr[loop * h + d] = aBias + (rng() * 2 - 1) * 0.06;
        ffnNormArr[loop * h + d] = fBias + (rng() * 2 - 1) * 0.06;
        // Causal short conv4 taps: strong current tap + small decaying history taps
        const cBase = loop * CONV_KERNEL * h + d;
        convWArr[cBase] = 0.82 + (rng() * 2 - 1) * 0.08;
        convWArr[cBase + h] = 0.12 + (rng() * 2 - 1) * 0.04;
        convWArr[cBase + 2 * h] = 0.05 + (rng() * 2 - 1) * 0.03;
        convWArr[cBase + 3 * h] = 0.02 + (rng() * 2 - 1) * 0.02;
      }
    }

    const attnNorm = packer.alloc(attnNormArr);
    const ffnNorm = packer.alloc(ffnNormArr);
    const convW = packer.alloc(convWArr);
    const qkv = trackQ4(qkvRows, h, packer.allocQ4(quantizeQ4(randF32(qkvRows * h, attnScale), qkvRows, h)));
    const wo = trackQ4(h, qDim, packer.allocQ4(quantizeQ4(randF32(h * qDim, attnScale), h, qDim)));
    const router = packer.alloc(randF32(nExp * h, 1.0 / Math.sqrt(h)));
    const expertGateUp = trackQ4(
      nExp * 2 * eInter,
      h,
      packer.allocQ4(quantizeQ4(randF32(nExp * 2 * eInter * h, expertScale), nExp * 2 * eInter, h)),
    );
    const expertDown = trackQ4(
      nExp * h,
      eInter,
      packer.allocQ4(quantizeQ4(randF32(nExp * h * eInter, downScale), nExp * h, eInter)),
    );

    layers.push({ attnNorm, ffnNorm, convW, qkv, wo, router, expertGateUp, expertDown });
  }

  const finalNormArr = new Float32Array(h);
  for (let d = 0; d < h; d++) finalNormArr[d] = 1.0 + (rng() * 2 - 1) * 0.05;
  const finalNorm = packer.alloc(finalNormArr);
  const lmHead = trackQ4(
    cfg.vocabSize,
    h,
    packer.allocQ4(quantizeQ4(randF32(cfg.vocabSize * h, 1.0 / Math.sqrt(h)), cfg.vocabSize, h)),
  );

  const bytes = packer.finish();
  const manifest: Q4CheckpointManifest = {
    version: 1,
    format: "q4g64_inkling_scaffold",
    config: cfg,
    totalBytes: bytes.byteLength,
    bufferSegmentBytes: cfg.bufferSegmentBytes,
    shardCount: Math.ceil(bytes.byteLength / cfg.bufferSegmentBytes),
    q4WeightBytes,
    equivalentFp32Bytes,
    embed,
    bankGain,
    layers,
    finalNorm,
    lmHead,
  };
  return { bytes, manifest };
}

export interface SlotGroupChecksum {
  group: string;
  slotRange: string;
  kSumAbs: number;
  vSumAbs: number;
  convSumAbs: number;
}

function softcap(x: number, cap: number): number {
  return cap > 0 ? cap * Math.tanh(x / cap) : x;
}

function rmsNormSlice(x: Float32Array, gain: Float32Array, gainOff: number, eps: number, out: Float32Array): void {
  const n = x.length;
  let ss = 0;
  for (let i = 0; i < n; i++) ss += x[i]! * x[i]!;
  const inv = 1.0 / Math.sqrt(ss / n + eps);
  for (let i = 0; i < n; i++) out[i] = x[i]! * inv * gain[gainOff + i]!;
}

function applyRopeInPlace(vec: Float32Array, numHeads: number, headDim: number, pos: number, theta: number): void {
  const half = headDim / 2;
  for (let hd = 0; hd < numHeads; hd++) {
    const base = hd * headDim;
    for (let i = 0; i < half; i++) {
      const freq = 1.0 / Math.pow(theta, (2 * i) / headDim);
      const angle = pos * freq;
      const c = Math.cos(angle);
      const s = Math.sin(angle);
      const x0 = vec[base + 2 * i]!;
      const x1 = vec[base + 2 * i + 1]!;
      vec[base + 2 * i] = x0 * c - x1 * s;
      vec[base + 2 * i + 1] = x0 * s + x1 * c;
    }
  }
}

/** Exact CPU reference over the packed Q4G64 shard bytes (dequantized via 2.2a dequantizeQ4). */
export class CpuQ4LoopedMoeReference {
  readonly cfg: Q4LoopedMoeConfig;
  readonly manifest: Q4CheckpointManifest;
  readonly schedule: LogicalLayerSlot[];

  private readonly embed: Float32Array;
  private readonly bankGain: Float32Array;
  private readonly finalNorm: Float32Array;
  private readonly lmHeadW: Float32Array;
  private readonly layers: {
    attnNorm: Float32Array;
    ffnNorm: Float32Array;
    convW: Float32Array;
    qkvW: Float32Array;
    woW: Float32Array;
    router: Float32Array;
    gateUpW: Float32Array;
    downW: Float32Array;
  }[];

  /** 48 dedicated KV slots [48, maxSeqLen * kvDim] + 48 dedicated conv4 recurrent states [48, 3 * hiddenSize]. */
  readonly kvK: Float32Array[];
  readonly kvV: Float32Array[];
  readonly convState: Float32Array[];

  constructor(bytes: Uint8Array, manifest: Q4CheckpointManifest,
    readMatrix?: (slice: Q4MatrixSlice) => Float32Array | undefined) {
    this.cfg = manifest.config;
    this.manifest = manifest;
    validateQ4AttentionMatrices(manifest);
    this.schedule = buildInklingVisitSchedule(this.cfg);

    const viewF32 = (s: TensorSlice) =>
      new Float32Array(bytes.buffer, bytes.byteOffset + s.offset, s.byteLength / 4);
    const deqSlice = (m: Q4MatrixSlice) => {
      // Optional pre-quantization CPU baseline; the forward graph stays identical.
      const original = readMatrix?.(m);
      if (original !== undefined) {
        if (original.length !== m.rows * m.cols || !original.every(Number.isFinite)) {
          throw new RangeError("CPU reference matrix must have the expected shape and finite values");
        }
        return original;
      }
      return dequantizeQ4({
        rows: m.rows,
        cols: m.cols,
        qweight: new Uint32Array(bytes.buffer, bytes.byteOffset + m.qweight.offset, m.qweight.byteLength / 4),
        scaleBias: new Uint32Array(bytes.buffer, bytes.byteOffset + m.scaleBias.offset, m.scaleBias.byteLength / 4),
      });
    };

    this.embed = viewF32(manifest.embed);
    this.bankGain = viewF32(manifest.bankGain);
    this.finalNorm = viewF32(manifest.finalNorm);
    this.lmHeadW = deqSlice(manifest.lmHead);
    this.layers = manifest.layers.map((ls) => ({
      attnNorm: viewF32(ls.attnNorm),
      ffnNorm: viewF32(ls.ffnNorm),
      convW: viewF32(ls.convW),
      qkvW: deqSlice(ls.qkv),
      woW: deqSlice(ls.wo),
      router: viewF32(ls.router),
      gateUpW: deqSlice(ls.expertGateUp),
      downW: deqSlice(ls.expertDown),
    }));

    const kvDim = this.cfg.numKvHeads * this.cfg.headDim;
    const totalSlots = this.schedule.length;
    const makeKvBank = () => this.schedule.map(({ physicalLayer }) =>
      new Float32Array((q4AttentionWindow(this.cfg, physicalLayer) || this.cfg.maxSeqLen) * kvDim));
    this.kvK = makeKvBank();
    this.kvV = makeKvBank();
    this.convState = Array.from({ length: totalSlots }, () => new Float32Array(3 * this.cfg.hiddenSize));
  }

  resetState(): void {
    for (const b of this.kvK) b.fill(0);
    for (const b of this.kvV) b.fill(0);
    for (const b of this.convState) b.fill(0);
  }

  forwardToken(tokenId: number, pos: number): { logits: Float32Array; dsparkTaps: Float32Array } {
    const { cfg } = this;
    validateQ4Position(cfg, pos);
    const packed = usesPackedQ4Kv(cfg);
    const h = cfg.hiddenSize;
    const kvDim = cfg.numKvHeads * cfg.headDim;
    const qDim = cfg.numHeads * cfg.headDim;
    const qkvRows = qDim + 2 * kvDim;
    const eInter = cfg.expertIntermediateSize;
    const headsPerKv = cfg.numHeads / cfg.numKvHeads;
    const invSqrtD = 1.0 / Math.sqrt(cfg.headDim);
    const preludeCount = cfg.physicalLayers / 4; // 6
    const middleCount = cfg.physicalLayers / 2; // 12

    const tok = (tokenId >>> 0) % cfg.vocabSize;
    const hidden = new Float32Array(h);
    hidden.set(this.embed.subarray(tok * h, (tok + 1) * h));
    const preludeOut = new Float32Array(h);
    const prevPassOut = new Float32Array(h);
    const dsparkTaps = new Float32Array(4 * h);

    const norm = new Float32Array(h);
    const convOut = new Float32Array(h);
    const attnOut = new Float32Array(qDim);
    const routerLogits = new Float32Array(cfg.numExperts);
    const swiglu = new Float32Array(eInter);
    const scores = new Float32Array(pos + 1);

    for (let visitIdx = 0; visitIdx < this.schedule.length; visitIdx++) {
      const slot = this.schedule[visitIdx]!;
      const layer = this.layers[slot.physicalLayer]!;

      // Capture DSpark input taps at visits 5, 23, 41
      if (visitIdx === DSPARK_TAP_VISITS[0]) dsparkTaps.set(hidden, 0);
      else if (visitIdx === DSPARK_TAP_VISITS[1]) dsparkTaps.set(hidden, h);
      else if (visitIdx === DSPARK_TAP_VISITS[2]) dsparkTaps.set(hidden, 2 * h);

      // Prelude-restart + bank-mix at start of middle passes 1 & 2 (visits 18 & 30 for 24 physical layers)
      const isMiddlePassStart =
        slot.loopIdx > 0 && visitIdx === preludeCount + slot.loopIdx * middleCount;
      if (isMiddlePassStart) {
        const gOff = (slot.loopIdx - 1) * h;
        for (let d = 0; d < h; d++) {
          hidden[d] = preludeOut[d]! + this.bankGain[gOff + d]! * prevPassOut[d]!;
        }
      }

      // 1. Loop-conditioned RMSNorm + per-slot causal short conv4 (3-token recurrent state)
      rmsNormSlice(hidden, layer.attnNorm, slot.loopIdx * h, cfg.rmsNormEps, norm);
      const cs = this.convState[visitIdx]!;
      const cOff = slot.loopIdx * CONV_KERNEL * h;
      for (let d = 0; d < h; d++) {
        const x0 = norm[d]!;
        const s1 = cs[d]!;
        const s2 = cs[h + d]!;
        const s3 = cs[2 * h + d]!;
        convOut[d] =
          layer.convW[cOff + d]! * x0 +
          layer.convW[cOff + h + d]! * s1 +
          layer.convW[cOff + 2 * h + d]! * s2 +
          layer.convW[cOff + 3 * h + d]! * s3;
        cs[2 * h + d] = s2;
        cs[h + d] = s1;
        cs[d] = x0;
      }

      // 2. Fused QKV Q4G64 MatVec + RoPE + dedicated per-slot KV write
      const qkv = referenceMatVec(layer.qkvW, qkvRows, h, convOut);
      const q = qkv.subarray(0, qDim);
      const k = qkv.subarray(qDim, qDim + kvDim);
      const v = qkv.subarray(qDim + kvDim, qkvRows);
      applyRopeInPlace(q, cfg.numHeads, cfg.headDim, pos, cfg.ropeTheta);
      applyRopeInPlace(k, cfg.numKvHeads, cfg.headDim, pos, cfg.ropeTheta);

      const bankK = this.kvK[visitIdx]!;
      const bankV = this.kvV[visitIdx]!;
      const window = q4AttentionWindow(cfg, slot.physicalLayer);
      const capacity = window || cfg.maxSeqLen;
      const kvOffset = (pos % capacity) * kvDim;
      if (packed) {
        for (let d = 0; d < kvDim; d++) {
          bankK[kvOffset + d] = fromF16Bits(toF16Bits(k[d]!));
          bankV[kvOffset + d] = fromF16Bits(toF16Bits(v[d]!));
        }
      } else {
        bankK.set(k, kvOffset);
        bankV.set(v, kvOffset);
      }

      // 3. Causal GQA over this visit's retained context
      const first = window ? Math.max(0, pos + 1 - window) : 0;
      attnOut.fill(0);
      for (let qh = 0; qh < cfg.numHeads; qh++) {
        const kvh = Math.floor(qh / headsPerKv);
        const qOff = qh * cfg.headDim;
        const kvHeadOff = kvh * cfg.headDim;
        let maxS = -Infinity;
        for (let t = first; t <= pos; t++) {
          const kOff = (t % capacity) * kvDim + kvHeadOff;
          let dot = 0;
          for (let d = 0; d < cfg.headDim; d++) dot += q[qOff + d]! * bankK[kOff + d]!;
          const sc = dot * invSqrtD;
          scores[t] = sc;
          if (sc > maxS) maxS = sc;
        }
        let sumExp = 0;
        for (let t = first; t <= pos; t++) {
          const ex = Math.exp(scores[t]! - maxS);
          scores[t] = ex;
          sumExp += ex;
        }
        const invSum = 1.0 / (sumExp || 1.0);
        for (let t = first; t <= pos; t++) {
          const prob = scores[t]! * invSum;
          const vOff = (t % capacity) * kvDim + kvHeadOff;
          for (let d = 0; d < cfg.headDim; d++) {
            attnOut[qOff + d] = attnOut[qOff + d]! + prob * bankV[vOff + d]!;
          }
        }
      }

      // 4. Q4G64 Wo + residual
      const woOut = referenceMatVec(layer.woW, h, qDim, attnOut);
      for (let d = 0; d < h; d++) hidden[d] = hidden[d]! + woOut[d]!;

      // 5. Loop-conditioned FFN RMSNorm + Top-K MoE Router
      rmsNormSlice(hidden, layer.ffnNorm, slot.loopIdx * h, cfg.rmsNormEps, norm);
      for (let e = 0; e < cfg.numExperts; e++) {
        let dot = 0;
        const rOff = e * h;
        for (let d = 0; d < h; d++) dot += layer.router[rOff + d]! * norm[d]!;
        routerLogits[e] = dot;
      }
      const pickedIds: number[] = [];
      const pickedScores: number[] = [];
      for (let ki = 0; ki < cfg.topK; ki++) {
        let bestE = 0;
        let bestS = -Infinity;
        for (let e = 0; e < cfg.numExperts; e++) {
          if (pickedIds.includes(e)) continue;
          if (routerLogits[e]! > bestS) {
            bestS = routerLogits[e]!;
            bestE = e;
          }
        }
        pickedIds.push(bestE);
        pickedScores.push(bestS);
      }
      const maxR = Math.max(...pickedScores);
      let sumR = 0;
      const routeW = pickedScores.map((s) => {
        const ex = Math.exp(s - maxR);
        sumR += ex;
        return ex;
      });
      const invR = 1.0 / (sumR || 1.0);

      // 6. Sparse Q4G64 SwiGLU experts (fused Gate+Up with softcaps 4/25 -> weighted Down)
      const gateUpStride = 2 * eInter * h;
      const downStride = h * eInter;
      for (let ki = 0; ki < cfg.topK; ki++) {
        const eId = pickedIds[ki]!;
        const wRoute = routeW[ki]! * invR;
        const gu = referenceMatVec(
          layer.gateUpW.subarray(eId * gateUpStride, (eId + 1) * gateUpStride),
          2 * eInter,
          h,
          norm,
        );
        for (let j = 0; j < eInter; j++) {
          const g = softcap(gu[j]!, cfg.gateSoftcap);
          const u = softcap(gu[eInter + j]!, cfg.upSoftcap);
          const silu = g / (1.0 + Math.exp(-g));
          swiglu[j] = silu * u;
        }
        const downOut = referenceMatVec(
          layer.downW.subarray(eId * downStride, (eId + 1) * downStride),
          h,
          eInter,
          swiglu,
        );
        for (let d = 0; d < h; d++) hidden[d] = hidden[d]! + wRoute * downOut[d]!;
      }

      // Save prelude output after visit 5; save middle pass output after visits 17 & 29
      if (visitIdx === preludeCount - 1) preludeOut.set(hidden);
      if (visitIdx === preludeCount + middleCount - 1 || visitIdx === preludeCount + 2 * middleCount - 1) {
        prevPassOut.set(hidden);
      }
    }

    // Final RMSNorm (tap 48) + Q4G64 LM Head + softcap 30
    rmsNormSlice(hidden, this.finalNorm, 0, cfg.rmsNormEps, norm);
    dsparkTaps.set(norm, 3 * h);
    const logits = referenceMatVec(this.lmHeadW, cfg.vocabSize, h, norm);
    for (let v = 0; v < cfg.vocabSize; v++) {
      logits[v] = softcap(logits[v]!, cfg.logitSoftcap);
    }
    return { logits, dsparkTaps };
  }

  getSlotGroupChecksums(filledTokens: number): SlotGroupChecksum[] {
    const kvDim = this.cfg.numKvHeads * this.cfg.headDim;
    const p = this.cfg.physicalLayers / 4; // 6
    const m = this.cfg.physicalLayers / 2; // 12
    const groups: [string, number, number][] = [
      ["Prelude", 0, p],
      ["Middle Pass 0", p, p + m],
      ["Middle Pass 1", p + m, p + 2 * m],
      ["Middle Pass 2", p + 2 * m, p + 3 * m],
      ["Postlude", p + 3 * m, this.schedule.length],
    ];
    const len = Math.min(filledTokens, this.cfg.maxSeqLen) * kvDim;
    return groups.map(([group, start, end]) => {
      let kSumAbs = 0;
      let vSumAbs = 0;
      let convSumAbs = 0;
      for (let s = start; s < end; s++) {
        const bk = this.kvK[s]!;
        const bv = this.kvV[s]!;
        const cs = this.convState[s]!;
        for (let i = 0; i < Math.min(len, bk.length); i++) {
          kSumAbs += Math.abs(bk[i]!);
          vSumAbs += Math.abs(bv[i]!);
        }
        for (let i = 0; i < cs.length; i++) convSumAbs += Math.abs(cs[i]!);
      }
      return {
        group,
        slotRange: `${start}..${end - 1}`,
        kSumAbs: Number(kSumAbs.toFixed(4)),
        vSumAbs: Number(vSumAbs.toFixed(4)),
        convSumAbs: Number(convSumAbs.toFixed(4)),
      };
    });
  }
}
