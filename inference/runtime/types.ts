// SPDX-License-Identifier: MIT
// Core types, 24->48 looped layer schedule, flat binary shard layout (compatible with
// inference/loader/ WeightShard + uploadWeightShard), and pluggable kernel interfaces
// so 2.2a Q4/MoE WGSL kernels plug directly into inference/runtime/.

import type { WeightShard } from "../loader/weights.ts";

export type LoopedScheduleMode = "generic_24x2" | "inkling_6_3x12_6";

export interface LoopedMoeConfig {
  vocabSize: number;
  hiddenSize: number;
  numHeads: number;
  numKvHeads: number;
  headDim: number;
  /** Number of physical MoE transformer layers (default 24). */
  physicalLayers: number;
  /** Number of loop passes (2 for generic_24x2 -> 48 visits; 3 for inkling_6_3x12_6 -> 6+3x12+6=48 visits). */
  loopCount: number;
  /** Looped depth schedule topology (default "generic_24x2"; also supports Inkling "inkling_6_3x12_6"). */
  scheduleMode?: LoopedScheduleMode;
  numExperts: number;
  topK: number;
  expertIntermediateSize: number;
  maxSeqLen: number;
  ropeTheta: number;
  rmsNormEps: number;
  /** Optional logit softcap (0 = disabled). */
  logitSoftcap: number;
}

export const DEFAULT_CHROME_CONFIG: LoopedMoeConfig = {
  vocabSize: 128,
  hiddenSize: 128,
  numHeads: 4,
  numKvHeads: 2,
  headDim: 32,
  physicalLayers: 24,
  loopCount: 2,
  scheduleMode: "generic_24x2",
  numExperts: 8,
  topK: 2,
  expertIntermediateSize: 128,
  maxSeqLen: 128,
  ropeTheta: 10_000,
  rmsNormEps: 1e-5,
  logitSoftcap: 30.0,
};

/** Compact synthetic config using Inkling's real 48-visit topology: 6 prelude + 3x12 middle + 6 postlude. */
export const INKLING_TOPOLOGY_CONFIG: LoopedMoeConfig = {
  vocabSize: 64,
  hiddenSize: 64,
  numHeads: 4,
  numKvHeads: 2,
  headDim: 16,
  physicalLayers: 24,
  loopCount: 3,
  scheduleMode: "inkling_6_3x12_6",
  numExperts: 4,
  topK: 2,
  expertIntermediateSize: 64,
  maxSeqLen: 64,
  ropeTheta: 10_000,
  rmsNormEps: 1e-5,
  logitSoftcap: 30.0,
};

export interface LogicalLayerSlot {
  logicalIdx: number;
  physicalLayer: number;
  loopIdx: number;
}

/**
 * Build the ordered logical depth schedule:
 * - "generic_24x2": loop 0 runs layers 0..L-1, loop 1 runs 0..L-1, etc. (24 x 2 = 48 visits).
 * - "inkling_6_3x12_6": prelude [0..L/4-1] (loop 0), middle [L/4..3L/4-1] x loopCount (loops 0..loopCount-1),
 *   postlude [3L/4..L-1] (loop 0). For L=24, loopCount=3 -> 6 + 3x12 + 6 = 48 visits.
 */
export function buildLoopedSchedule(cfg: LoopedMoeConfig): LogicalLayerSlot[] {
  const out: LogicalLayerSlot[] = [];
  let logicalIdx = 0;
  if (cfg.scheduleMode === "inkling_6_3x12_6") {
    if (cfg.physicalLayers < 4 || cfg.physicalLayers % 4 !== 0) {
      throw new RangeError(`inkling_6_3x12_6 requires physicalLayers divisible by 4 (got ${cfg.physicalLayers})`);
    }
    const prelude = cfg.physicalLayers / 4;
    const middleEnd = prelude * 3;
    for (let l = 0; l < prelude; l++) {
      out.push({ logicalIdx: logicalIdx++, physicalLayer: l, loopIdx: 0 });
    }
    for (let loopIdx = 0; loopIdx < cfg.loopCount; loopIdx++) {
      for (let l = prelude; l < middleEnd; l++) {
        out.push({ logicalIdx: logicalIdx++, physicalLayer: l, loopIdx });
      }
    }
    for (let l = middleEnd; l < cfg.physicalLayers; l++) {
      out.push({ logicalIdx: logicalIdx++, physicalLayer: l, loopIdx: 0 });
    }
    return out;
  }
  for (let loopIdx = 0; loopIdx < cfg.loopCount; loopIdx++) {
    for (let physicalLayer = 0; physicalLayer < cfg.physicalLayers; physicalLayer++) {
      out.push({ logicalIdx: logicalIdx++, physicalLayer, loopIdx });
    }
  }
  return out;
}

export function validateConfig(cfg: LoopedMoeConfig): void {
  if (cfg.numHeads * cfg.headDim !== cfg.hiddenSize) {
    throw new RangeError(`numHeads (${cfg.numHeads}) * headDim (${cfg.headDim}) must equal hiddenSize (${cfg.hiddenSize})`);
  }
  if (cfg.numHeads % cfg.numKvHeads !== 0) {
    throw new RangeError(`numHeads (${cfg.numHeads}) must be divisible by numKvHeads (${cfg.numKvHeads})`);
  }
  if (cfg.headDim % 2 !== 0) {
    throw new RangeError(`headDim (${cfg.headDim}) must be even for RoPE`);
  }
  if (cfg.topK < 1 || cfg.topK > cfg.numExperts) {
    throw new RangeError(`topK (${cfg.topK}) must be in [1, numExperts=${cfg.numExperts}]`);
  }
  if (cfg.physicalLayers < 1 || cfg.loopCount < 1) {
    throw new RangeError("physicalLayers and loopCount must be >= 1");
  }
}

/** Byte offsets (all 4-byte aligned, float32 counts) within a flat checkpoint shard. */
export interface CheckpointTensorOffsets {
  embedOffset: number;
  embedFloats: number;
  /** Per-layer stride in floats. */
  layerBaseOffset: number;
  layerStrideFloats: number;
  /** Offsets relative to a physical layer's start (in floats). */
  relAttnNorm: number; // [loopCount, hiddenSize]
  relFfnNorm: number; // [loopCount, hiddenSize]
  relWq: number; // [hiddenSize, hiddenSize]
  relWk: number; // [kvDim, hiddenSize]
  relWv: number; // [kvDim, hiddenSize]
  relWo: number; // [hiddenSize, hiddenSize]
  relRouter: number; // [numExperts, hiddenSize]
  relExpertGate: number; // [numExperts, expertIntermediateSize, hiddenSize]
  relExpertUp: number; // [numExperts, expertIntermediateSize, hiddenSize]
  relExpertDown: number; // [numExperts, hiddenSize, expertIntermediateSize]
  finalNormOffset: number;
  lmHeadOffset: number;
  totalFloats: number;
  totalBytes: number;
}

export function computeCheckpointLayout(cfg: LoopedMoeConfig): CheckpointTensorOffsets {
  validateConfig(cfg);
  const h = cfg.hiddenSize;
  const kvDim = cfg.numKvHeads * cfg.headDim;
  const eInter = cfg.expertIntermediateSize;
  const nExp = cfg.numExperts;

  let cursor = 0;
  const embedOffset = cursor;
  const embedFloats = cfg.vocabSize * h;
  cursor += embedFloats;

  const layerBaseOffset = cursor;
  let rel = 0;
  const relAttnNorm = rel;
  rel += cfg.loopCount * h;
  const relFfnNorm = rel;
  rel += cfg.loopCount * h;
  const relWq = rel;
  rel += h * h;
  const relWk = rel;
  rel += kvDim * h;
  const relWv = rel;
  rel += kvDim * h;
  const relWo = rel;
  rel += h * h;
  const relRouter = rel;
  rel += nExp * h;
  const relExpertGate = rel;
  rel += nExp * eInter * h;
  const relExpertUp = rel;
  rel += nExp * eInter * h;
  const relExpertDown = rel;
  rel += nExp * h * eInter;
  const layerStrideFloats = rel;

  cursor += cfg.physicalLayers * layerStrideFloats;
  const finalNormOffset = cursor;
  cursor += h;
  const lmHeadOffset = cursor;
  cursor += cfg.vocabSize * h;

  return {
    embedOffset,
    embedFloats,
    layerBaseOffset,
    layerStrideFloats,
    relAttnNorm,
    relFfnNorm,
    relWq,
    relWk,
    relWv,
    relWo,
    relRouter,
    relExpertGate,
    relExpertUp,
    relExpertDown,
    finalNormOffset,
    lmHeadOffset,
    totalFloats: cursor,
    totalBytes: cursor * 4,
  };
}

/**
 * Pluggable kernel seam so 2.2a WGSL Q4_0/Q4_K MatVec & Sparse MoE kernels can swap
 * in directly behind the Looped-MoE runtime without changing the 24->48 decode loop.
 */
export interface LinearMatVecKernel {
  readonly label: string;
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
  ): void;
  destroy(): void;
}

/** Build a 2.2b-compatible WeightShard manifest (SHA-256 per 4-byte-aligned chunk) for a flat checkpoint buffer. */
export async function buildWeightShardManifest(
  bytes: Uint8Array,
  url: string,
  chunkBytes = 4 * 1024 * 1024,
): Promise<WeightShard> {
  if (chunkBytes % 4 !== 0 || chunkBytes < 4) {
    throw new RangeError("chunkBytes must be a positive multiple of 4");
  }
  const digests: string[] = [];
  for (let off = 0; off < bytes.byteLength; off += chunkBytes) {
    const end = Math.min(bytes.byteLength, off + chunkBytes);
    const slice = bytes.slice(off, end);
    const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", slice));
    digests.push(Array.from(hash, (b) => b.toString(16).padStart(2, "0")).join(""));
  }
  return {
    url,
    byteLength: bytes.byteLength,
    chunkBytes,
    sha256: digests,
  };
}
