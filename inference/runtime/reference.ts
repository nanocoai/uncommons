// SPDX-License-Identifier: MIT
// Exact FP32 CPU reference implementation of the 24->48 Looped-MoE transformer
// with distinct per-loop KV caches (loop-0 & loop-1 banks), loop-conditioned RMSNorm,
// RoPE, causal Grouped-Query Attention (GQA), top-k router, and SwiGLU expert FFN.

import {
  buildLoopedSchedule,
  computeCheckpointLayout,
  type CheckpointTensorOffsets,
  type LoopedMoeConfig,
} from "./types.ts";

/** Deterministic Mulberry32 PRNG for reproducible synthetic checkpoints. */
export function createPrng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Generate a deterministic, well-conditioned flat Float32Array Looped-MoE checkpoint. */
export function createSyntheticLoopedMoeCheckpoint(
  cfg: LoopedMoeConfig,
  seed = 0x22c0_2026,
): { weights: Float32Array; layout: CheckpointTensorOffsets } {
  const layout = computeCheckpointLayout(cfg);
  const weights = new Float32Array(layout.totalFloats);
  const rng = createPrng(seed);

  const fillScaled = (offset: number, count: number, scale: number) => {
    for (let i = 0; i < count; i++) {
      weights[offset + i] = (rng() * 2 - 1) * scale;
    }
  };

  const h = cfg.hiddenSize;
  const kvDim = cfg.numKvHeads * cfg.headDim;
  const eInter = cfg.expertIntermediateSize;
  const nExp = cfg.numExperts;

  // Token embeddings
  fillScaled(layout.embedOffset, layout.embedFloats, 0.75);

  // Per-physical-layer weights (shared weights across loops, distinct loop-conditioned norms!)
  const attnScale = 0.35 / Math.sqrt(h);
  const expertScale = 0.30 / Math.sqrt(h);
  const downScale = 0.25 / Math.sqrt(eInter);

  for (let l = 0; l < cfg.physicalLayers; l++) {
    const base = layout.layerBaseOffset + l * layout.layerStrideFloats;

    // Distinct loop-conditioned RMSNorm gains per loop pass (loop 0, 1, 2, ...)
    for (let loop = 0; loop < cfg.loopCount; loop++) {
      const attnBias = Math.max(0.5, 1.0 - loop * 0.12);
      const ffnBias = 1.0 + loop * 0.12;
      for (let d = 0; d < h; d++) {
        weights[base + layout.relAttnNorm + loop * h + d] = attnBias + (rng() * 2 - 1) * 0.08;
        weights[base + layout.relFfnNorm + loop * h + d] = ffnBias + (rng() * 2 - 1) * 0.08;
      }
    }

    fillScaled(base + layout.relWq, h * h, attnScale);
    fillScaled(base + layout.relWk, kvDim * h, attnScale);
    fillScaled(base + layout.relWv, kvDim * h, attnScale);
    fillScaled(base + layout.relWo, h * h, attnScale);
    fillScaled(base + layout.relRouter, nExp * h, 1.0 / Math.sqrt(h));
    fillScaled(base + layout.relExpertGate, nExp * eInter * h, expertScale);
    fillScaled(base + layout.relExpertUp, nExp * eInter * h, expertScale);
    fillScaled(base + layout.relExpertDown, nExp * h * eInter, downScale);
  }

  // Final norm + LM head
  for (let d = 0; d < h; d++) {
    weights[layout.finalNormOffset + d] = 1.0 + (rng() * 2 - 1) * 0.05;
  }
  fillScaled(layout.lmHeadOffset, cfg.vocabSize * h, 1.1 / Math.sqrt(h));

  return { weights, layout };
}

function rmsNorm(
  x: Float32Array,
  gain: Float32Array,
  gainOffset: number,
  eps: number,
  out: Float32Array,
): void {
  const n = x.length;
  let ss = 0;
  for (let i = 0; i < n; i++) ss += x[i]! * x[i]!;
  const inv = 1.0 / Math.sqrt(ss / n + eps);
  for (let i = 0; i < n; i++) out[i] = x[i]! * inv * gain[gainOffset + i]!;
}

function matVec(
  w: Float32Array,
  wOffset: number,
  rows: number,
  cols: number,
  x: Float32Array,
  out: Float32Array,
): void {
  for (let r = 0; r < rows; r++) {
    const rowOff = wOffset + r * cols;
    let sum = 0;
    for (let c = 0; c < cols; c++) sum += w[rowOff + c]! * x[c]!;
    out[r] = sum;
  }
}

function applyRopeInPlace(
  vec: Float32Array,
  numHeads: number,
  headDim: number,
  pos: number,
  theta: number,
): void {
  const half = headDim / 2;
  for (let hd = 0; hd < numHeads; hd++) {
    const base = hd * headDim;
    for (let i = 0; i < half; i++) {
      const freq = 1.0 / Math.pow(theta, (2 * i) / headDim);
      const angle = pos * freq;
      const cosA = Math.cos(angle);
      const sinA = Math.sin(angle);
      const x0 = vec[base + 2 * i]!;
      const x1 = vec[base + 2 * i + 1]!;
      vec[base + 2 * i] = x0 * cosA - x1 * sinA;
      vec[base + 2 * i + 1] = x0 * sinA + x1 * cosA;
    }
  }
}

export interface KvBankChecksum {
  loopIdx: number;
  kSumAbs: number;
  vSumAbs: number;
  first4K: number[];
}

/** Exact CPU FP32 Looped-MoE decoder with distinct per-loop KV cache banks (loop 0, loop 1, ...). */
export class CpuLoopedMoeReference {
  readonly cfg: LoopedMoeConfig;
  readonly layout: CheckpointTensorOffsets;
  readonly weights: Float32Array;
  readonly schedule;
  /** Separate KV banks per loop: kvK[loopIdx] has shape [physicalLayers, maxSeqLen, numKvHeads * headDim]. */
  readonly kvK: Float32Array[];
  readonly kvV: Float32Array[];

  constructor(cfg: LoopedMoeConfig, weights: Float32Array) {
    this.cfg = cfg;
    this.layout = computeCheckpointLayout(cfg);
    if (weights.length !== this.layout.totalFloats) {
      throw new RangeError(`Expected ${this.layout.totalFloats} floats, got ${weights.length}`);
    }
    this.weights = weights;
    this.schedule = buildLoopedSchedule(cfg);
    const kvDim = cfg.numKvHeads * cfg.headDim;
    const bankSize = cfg.physicalLayers * cfg.maxSeqLen * kvDim;
    this.kvK = Array.from({ length: cfg.loopCount }, () => new Float32Array(bankSize));
    this.kvV = Array.from({ length: cfg.loopCount }, () => new Float32Array(bankSize));
  }

  resetKv(): void {
    for (const b of this.kvK) b.fill(0);
    for (const b of this.kvV) b.fill(0);
  }

  /** Execute one decode token across all physicalLayers * loopCount logical layers, updating per-loop KV banks. */
  forwardToken(tokenId: number, pos: number): Float32Array {
    const { cfg, layout, weights } = this;
    if (pos < 0 || pos >= cfg.maxSeqLen) {
      throw new RangeError(`pos ${pos} out of range [0, ${cfg.maxSeqLen - 1}]`);
    }
    const h = cfg.hiddenSize;
    const kvDim = cfg.numKvHeads * cfg.headDim;
    const eInter = cfg.expertIntermediateSize;
    const headsPerKv = cfg.numHeads / cfg.numKvHeads;
    const invSqrtD = 1.0 / Math.sqrt(cfg.headDim);

    const tok = ((tokenId >>> 0) % cfg.vocabSize);
    const hidden = new Float32Array(h);
    hidden.set(weights.subarray(layout.embedOffset + tok * h, layout.embedOffset + (tok + 1) * h));

    const norm = new Float32Array(h);
    const q = new Float32Array(h);
    const k = new Float32Array(kvDim);
    const v = new Float32Array(kvDim);
    const attnOut = new Float32Array(h);
    const projOut = new Float32Array(h);
    const routerLogits = new Float32Array(cfg.numExperts);
    const gateBuf = new Float32Array(eInter);
    const upBuf = new Float32Array(eInter);
    const swigluBuf = new Float32Array(eInter);
    const expOut = new Float32Array(h);
    const scores = new Float32Array(pos + 1);

    for (const slot of this.schedule) {
      const layerBase = layout.layerBaseOffset + slot.physicalLayer * layout.layerStrideFloats;
      const bankK = this.kvK[slot.loopIdx]!;
      const bankV = this.kvV[slot.loopIdx]!;
      const kvLayerOff = slot.physicalLayer * cfg.maxSeqLen * kvDim;

      // 1. Loop-conditioned pre-attention RMSNorm
      rmsNorm(hidden, weights, layerBase + layout.relAttnNorm + slot.loopIdx * h, cfg.rmsNormEps, norm);

      // 2. Q / K / V projections + RoPE
      matVec(weights, layerBase + layout.relWq, h, h, norm, q);
      matVec(weights, layerBase + layout.relWk, kvDim, h, norm, k);
      matVec(weights, layerBase + layout.relWv, kvDim, h, norm, v);
      applyRopeInPlace(q, cfg.numHeads, cfg.headDim, pos, cfg.ropeTheta);
      applyRopeInPlace(k, cfg.numKvHeads, cfg.headDim, pos, cfg.ropeTheta);

      // 3. Write K/V into this loop's dedicated KV bank at (physicalLayer, pos)
      const kvPosOff = kvLayerOff + pos * kvDim;
      bankK.set(k, kvPosOff);
      bankV.set(v, kvPosOff);

      // 4. Causal Grouped-Query Attention over 0..pos in this loop's KV bank
      attnOut.fill(0);
      for (let qh = 0; qh < cfg.numHeads; qh++) {
        const kvh = Math.floor(qh / headsPerKv);
        const qOff = qh * cfg.headDim;
        const kvHeadOff = kvh * cfg.headDim;
        let maxS = -Infinity;
        for (let t = 0; t <= pos; t++) {
          const kOff = kvLayerOff + t * kvDim + kvHeadOff;
          let dot = 0;
          for (let d = 0; d < cfg.headDim; d++) dot += q[qOff + d]! * bankK[kOff + d]!;
          const s = dot * invSqrtD;
          scores[t] = s;
          if (s > maxS) maxS = s;
        }
        let sumExp = 0;
        for (let t = 0; t <= pos; t++) {
          const ex = Math.exp(scores[t]! - maxS);
          scores[t] = ex;
          sumExp += ex;
        }
        const invSum = 1.0 / (sumExp || 1.0);
        for (let t = 0; t <= pos; t++) {
          const prob = scores[t]! * invSum;
          const vOff = kvLayerOff + t * kvDim + kvHeadOff;
          for (let d = 0; d < cfg.headDim; d++) {
            attnOut[qOff + d] = attnOut[qOff + d]! + prob * bankV[vOff + d]!;
          }
        }
      }

      // 5. Output projection + residual
      matVec(weights, layerBase + layout.relWo, h, h, attnOut, projOut);
      for (let d = 0; d < h; d++) hidden[d] = hidden[d]! + projOut[d]!;

      // 6. Loop-conditioned pre-FFN RMSNorm
      rmsNorm(hidden, weights, layerBase + layout.relFfnNorm + slot.loopIdx * h, cfg.rmsNormEps, norm);

      // 7. Top-K MoE Router (deterministic tie-break by lowest expert id)
      matVec(weights, layerBase + layout.relRouter, cfg.numExperts, h, norm, routerLogits);
      const pickedIds: number[] = [];
      const pickedScores: number[] = [];
      for (let ki = 0; ki < cfg.topK; ki++) {
        let bestE = -1;
        let bestS = -Infinity;
        for (let e = 0; e < cfg.numExperts; e++) {
          if (pickedIds.includes(e)) continue;
          const s = routerLogits[e]!;
          if (s > bestS) {
            bestS = s;
            bestE = e;
          }
        }
        pickedIds.push(bestE);
        pickedScores.push(bestS);
      }
      let maxR = -Infinity;
      for (const s of pickedScores) if (s > maxR) maxR = s;
      let sumR = 0;
      const routeW = pickedScores.map((s) => {
        const ex = Math.exp(s - maxR);
        sumR += ex;
        return ex;
      });
      const invR = 1.0 / (sumR || 1.0);

      // 8. Sparse SwiGLU Expert FFN + residual
      const gateBase = layerBase + layout.relExpertGate;
      const upBase = layerBase + layout.relExpertUp;
      const downBase = layerBase + layout.relExpertDown;
      for (let ki = 0; ki < cfg.topK; ki++) {
        const eId = pickedIds[ki]!;
        const wRoute = routeW[ki]! * invR;
        matVec(weights, gateBase + eId * eInter * h, eInter, h, norm, gateBuf);
        matVec(weights, upBase + eId * eInter * h, eInter, h, norm, upBuf);
        for (let j = 0; j < eInter; j++) {
          const g = gateBuf[j]!;
          const silu = g / (1.0 + Math.exp(-Math.max(-20, Math.min(20, g))));
          swigluBuf[j] = silu * upBuf[j]!;
        }
        matVec(weights, downBase + eId * h * eInter, h, eInter, swigluBuf, expOut);
        for (let d = 0; d < h; d++) {
          hidden[d] = hidden[d]! + wRoute * expOut[d]!;
        }
      }
    }

    // Final RMSNorm + LM Head + optional softcap
    rmsNorm(hidden, weights, layout.finalNormOffset, cfg.rmsNormEps, norm);
    const logits = new Float32Array(cfg.vocabSize);
    matVec(weights, layout.lmHeadOffset, cfg.vocabSize, h, norm, logits);
    if (cfg.logitSoftcap > 0) {
      const cap = cfg.logitSoftcap;
      for (let v = 0; v < cfg.vocabSize; v++) {
        logits[v] = cap * Math.tanh(logits[v]! / cap);
      }
    }
    return logits;
  }

  /** Summarize each loop's KV bank (proves loop-0 and loop-1 caches stay distinct & populated). */
  getKvBankChecksums(filledTokens: number): KvBankChecksum[] {
    const kvDim = this.cfg.numKvHeads * this.cfg.headDim;
    return this.kvK.map((bankK, loopIdx) => {
      const bankV = this.kvV[loopIdx]!;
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
      return {
        loopIdx,
        kSumAbs: Number(kSumAbs.toFixed(4)),
        vSumAbs: Number(vSumAbs.toFixed(4)),
        first4K: Array.from(bankK.subarray(0, 4), (x) => Number(x.toFixed(5))),
      };
    });
  }
}

export function argmax(logits: Float32Array): number {
  let best = 0;
  let bestVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i]! > bestVal) {
      bestVal = logits[i]!;
      best = i;
    }
  }
  return best;
}

export function cosineSimilarity(a: Float32Array, b: Float32Array): number {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i]! * b[i]!;
    na += a[i]! * a[i]!;
    nb += b[i]! * b[i]!;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 0 ? dot / denom : 0;
}

export function maxAbsDiff(a: Float32Array, b: Float32Array): number {
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i]! - b[i]!);
    if (d > m) m = d;
  }
  return m;
}
