#!/usr/bin/env bun
// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Real-speech turn-taking (EOT vs hesitation pause) and barge-in vs backchannel
// evaluation harness on pinned Open Yap 1K CC-BY-4.0 two-channel conversations
// (TurnBench v2 / Srota-Turn [source:src_d7a2430832] decision-point alignment).
//
//   bun real-eval.ts selfcheck
//   bun real-eval.ts baseline [--src DIR] [--only conv_a,conv_b | --convs all] [--cache-dir DIR]
//   bun real-eval.ts score --predictions scores.jsonl [--src DIR] [--only ... | --convs all] [--eot-thresh 0.31] [--int-thresh 0.22]
//
// Pure core exports (`extractRealTurnEvents`, `computeRocAuc`, `evalBaselinesOnAudio`,
// `scoreExternalPredictions`, `runSelfcheck`) have zero Node-only imports so both
// Bun CLI and browser ESM bundles run identically.

import { DuplexController, extractRowFeatures } from "../app/duplex-controller.ts";

export const REAL_EVAL_SR = 16000;
export const REAL_EVAL_ROW_MS = 80;
export const REAL_EVAL_ROW_SAMPLES = (REAL_EVAL_SR * REAL_EVAL_ROW_MS) / 1000; // 1280 samples @ 16 kHz

/**
 * Default 4 pinned Open Yap 1K conversations (~126.2 min, all 4 fixed speaker pairs = 8 unique speakers)
 * with a strict speaker-disjoint dev/test split (verified on `speakers.{a,b}.speaker_id`).
 * - dev:  conv_04692967d40e (spk_03f80fcf+spk_77fb5673), conv_5a798c657bb0 (spk_209a8771+spk_3c647261)
 * - test: conv_e11edcca8521 (spk_0e73db57+spk_5dd2763d), conv_f5c0b02f01e2 (spk_72908577+spk_b6ef3dc4)
 */
export const DEFAULT_DEV_CONVS = ["conv_04692967d40e", "conv_5a798c657bb0"] as const;
export const DEFAULT_TEST_CONVS = ["conv_e11edcca8521", "conv_f5c0b02f01e2"] as const;
export const DEFAULT_EVAL_CONVS = [...DEFAULT_DEV_CONVS, ...DEFAULT_TEST_CONVS] as const;

export type SpeakerSide = "a" | "b";
export type SplitName = "dev" | "test" | "other";

export interface OpenYapWord {
  word: string;
  start: number;
  end: number;
  type: string;
}

export interface OpenYapConversationMeta {
  conversation_id?: string;
  duration_seconds: number;
  sample_rate: number;
  speakers?: {
    a?: { speaker_id?: string };
    b?: { speaker_id?: string };
  };
  transcripts: {
    a: { words: OpenYapWord[] };
    b: { words: OpenYapWord[] };
  };
}

export interface SpeakerSplitSummary {
  dev: string[];
  test: string[];
  overlap: string[];
}

/**
 * Verify that `dev` and `test` conversations share zero `speakers.{a,b}.speaker_id` values.
 * Throws if any speaker appears in both splits so held-out evaluation can never leak speakers.
 */
export function assertSpeakerDisjointSplit(
  entries: ReadonlyArray<{ conv: string; split: SplitName; meta: OpenYapConversationMeta }>,
): SpeakerSplitSummary {
  const devMap = new Map<string, string[]>();
  const testMap = new Map<string, string[]>();
  for (const { conv, split, meta } of entries) {
    if (split !== "dev" && split !== "test") continue;
    const target = split === "dev" ? devMap : testMap;
    for (const side of ["a", "b"] as const) {
      const id = meta.speakers?.[side]?.speaker_id;
      if (typeof id !== "string" || id.trim().length === 0) {
        throw new Error(`Missing speaker ID for ${split} conversation ${conv}, side ${side}`);
      }
      let list = target.get(id);
      if (!list) {
        list = [];
        target.set(id, list);
      }
      list.push(conv);
    }
  }
  const overlap: string[] = [];
  const details: string[] = [];
  for (const [spk, devConvs] of devMap) {
    const testConvs = testMap.get(spk);
    if (testConvs) {
      overlap.push(spk);
      details.push(`${spk} (dev: ${devConvs.join(",")}; test: ${testConvs.join(",")})`);
    }
  }
  if (overlap.length > 0) {
    throw new Error(`Speaker-disjoint split violation between dev and test: ${details.join("; ")}`);
  }
  return {
    dev: [...devMap.keys()].sort(),
    test: [...testMap.keys()].sort(),
    overlap: [],
  };
}

export interface SpeechUnit {
  s: number;
  e: number;
  side: SpeakerSide;
  n: number;
  text: string;
}

export interface EotDecisionEvent {
  conv: string;
  split: SplitName;
  side: SpeakerSide;
  label: "SHIFT" | "HOLD";
  unitStart: number;
  pauseStart: number;
  nextEventAt: number;
  gapMs: number;
  unitDurMs: number;
  unitWords: number;
  priorPauses: number;
  /** Earliest time the same speaker resumes after pauseStart (if any), for honest SHIFT silence bounds. */
  nextSameStart: number | null;
}

export interface OverlapDecisionEvent {
  conv: string;
  split: SplitName;
  userSide: SpeakerSide;
  agentSide: SpeakerSide;
  label: "INTERRUPT" | "BACKCHANNEL";
  onset: number;
  end: number;
  durMs: number;
  agentEnd: number;
  words: number;
  /** Start of the user's next separate unit after this overlap (for clean backchannel attribution). */
  nextSameStart: number | null;
  /** End of the user's latest speech unit strictly before `onset - 0.32 s` (for causal speaker priming). */
  prevUserUnitEnd: number | null;
}

export interface ExtractedRealEvents {
  eots: EotDecisionEvent[];
  overlaps: OverlapDecisionEvent[];
}

export interface EotMetrics {
  shifts: number;
  holds: number;
  false_eot_rate: number | null;
  response_start_ms_p50: number | null;
  response_start_ms_p90: number | null;
  no_response_rate: number | null;
  eot_auc_240ms: number | null;
  eot_bal_acc_240ms: number | null;
  missing_eot: number;
}

export interface OverlapMetrics {
  interrupts: number;
  backchannels: number;
  backchannel_continue_rate: number | null;
  talk_over_rate: number | null;
  barge_in_stop_ms_p50: number | null;
  barge_in_stop_ms_p90: number | null;
  int_auc_240ms: number | null;
  int_auc_400ms: number | null;
  int_auc_560ms: number | null;
  int_bal_acc_240ms: number | null;
  missing_int: number;
}

export interface RealSystemReport {
  system: string;
  eot: Record<"all" | "dev" | "test", EotMetrics>;
  overlap: Record<"all" | "dev" | "test", OverlapMetrics>;
}

export interface ExternalPredictionSeries {
  conv: string;
  side: SpeakerSide;
  rowMs: number;
  eot?: number[];
  int?: number[];
}

export function splitForConv(conv: string): SplitName {
  if ((DEFAULT_DEV_CONVS as readonly string[]).includes(conv)) return "dev";
  if ((DEFAULT_TEST_CONVS as readonly string[]).includes(conv)) return "test";
  return "other";
}

// ---------- deterministic math & hashing helpers (browser + Bun safe) ----------

export function percentile(xs: readonly number[], p: number): number | null {
  if (xs.length === 0) return null;
  const s = [...xs].sort((a, b) => a - b);
  return Math.round(s[Math.min(s.length - 1, Math.ceil((p / 100) * s.length) - 1)]!);
}

export function computeRocAuc(pairs: ReadonlyArray<{ score: number; label: 0 | 1 }>): number | null {
  const sorted = pairs.filter((p) => Number.isFinite(p.score)).sort((a, b) => a.score - b.score);
  let positives = 0, negatives = 0, wins = 0;
  for (let i = 0; i < sorted.length;) {
    const score = sorted[i]!.score;
    let tiedPositives = 0, tiedNegatives = 0;
    do {
      if (sorted[i++]!.label === 1) tiedPositives++;
      else tiedNegatives++;
    } while (i < sorted.length && sorted[i]!.score === score);
    // Each positive beats every earlier negative and gets half credit within its tie group.
    wins += tiedPositives * (negatives + tiedNegatives / 2);
    positives += tiedPositives;
    negatives += tiedNegatives;
  }
  return positives && negatives ? +(wins / (positives * negatives)).toFixed(4) : null;
}

export function computeBalancedAccuracy(
  pairs: ReadonlyArray<{ score: number; label: 0 | 1 }>,
  threshold: number,
): number | null {
  let tp = 0, fn = 0, tn = 0, fp = 0;
  for (const p of pairs) {
    if (!Number.isFinite(p.score)) continue;
    const pred = p.score >= threshold ? 1 : 0;
    if (p.label === 1) {
      if (pred === 1) tp++;
      else fn++;
    } else {
      if (pred === 0) tn++;
      else fp++;
    }
  }
  if (tp + fn === 0 || tn + fp === 0) return null;
  return +(0.5 * (tp / (tp + fn) + tn / (tn + fp))).toFixed(4);
}

/** Deterministic 64-bit FNV-1a hex digest over event timelines so runs verify identical event sets in Bun & Chrome. */
export function eventsDigest(events: ExtractedRealEvents): string {
  const payload = JSON.stringify({
    eots: events.eots.map((e) => [e.conv, e.side, e.label, Math.round(e.pauseStart * 1000), e.gapMs]),
    overlaps: events.overlaps.map((o) => [o.conv, o.userSide, o.label, Math.round(o.onset * 1000), o.durMs]),
  });
  let h1 = 0x811c9dc5 >>> 0;
  let h2 = 0x01000193 >>> 0;
  for (let i = 0; i < payload.length; i++) {
    const c = payload.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ ((c + i) & 0xff), 0x85ebca6b) >>> 0;
  }
  return h1.toString(16).padStart(8, "0") + h2.toString(16).padStart(8, "0");
}

// ---------- fast 3x anti-aliased decimation (48 kHz -> 16 kHz) ----------

const DECIM_HALF = 12;
const DECIM_H = new Float32Array(2 * DECIM_HALF + 1);
{
  const fc = 0.45 / 3;
  let sum = 0;
  for (let k = -DECIM_HALF; k <= DECIM_HALF; k++) {
    const w = 0.54 + 0.46 * Math.cos((Math.PI * k) / DECIM_HALF);
    const sinc = k === 0 ? 2 * fc : Math.sin(2 * Math.PI * fc * k) / (Math.PI * k);
    DECIM_H[k + DECIM_HALF] = sinc * w;
    sum += DECIM_H[k + DECIM_HALF]!;
  }
  for (let i = 0; i < DECIM_H.length; i++) DECIM_H[i]! /= sum;
}

export function decimate48kTo16kInt16(src: Int16Array | Int32Array): Int16Array {
  const n = Math.floor(src.length / 3);
  const out = new Int16Array(n);
  for (let i = 0; i < n; i++) {
    const c = i * 3;
    let acc = 0;
    for (let k = -DECIM_HALF; k <= DECIM_HALF; k++) {
      const idx = c + k;
      if (idx >= 0 && idx < src.length) acc += DECIM_H[k + DECIM_HALF]! * src[idx]!;
    }
    out[i] = Math.max(-32768, Math.min(32767, Math.round(acc)));
  }
  return out;
}

/** Streaming 48 kHz -> 16 kHz decimator producing bit-identical Int16 output to `decimate48kTo16kInt16`. */
export function createDecimate48kTo16kStream(totalSamples: number): {
  push(block: Int16Array | Int32Array, count?: number): void;
  finish(): Int16Array;
} {
  if (!Number.isSafeInteger(totalSamples) || totalSamples < 0) {
    throw new RangeError(`Invalid totalSamples for streaming decimation: ${totalSamples}`);
  }
  const n = Math.floor(totalSamples / 3);
  const out = new Int16Array(n);
  let buf = new Int32Array(16384);
  let bufStart = 0;
  let bufLen = 0;
  let outIdx = 0;

  const emitUpTo = (limitIdx: number, endLimit: number): void => {
    const stop = Math.min(n, limitIdx);
    while (outIdx < stop) {
      const c = outIdx * 3;
      let acc = 0;
      if (c >= DECIM_HALF && c + DECIM_HALF < endLimit) {
        const base = c - bufStart - DECIM_HALF;
        for (let t = 0; t < DECIM_H.length; t++) acc += DECIM_H[t]! * buf[base + t]!;
      } else {
        for (let k = -DECIM_HALF; k <= DECIM_HALF; k++) {
          const idx = c + k;
          if (idx >= 0 && idx < endLimit) acc += DECIM_H[k + DECIM_HALF]! * buf[idx - bufStart]!;
        }
      }
      out[outIdx++] = Math.max(-32768, Math.min(32767, Math.round(acc)));
    }
    const keepFrom = Math.max(bufStart, outIdx * 3 - DECIM_HALF);
    if (keepFrom > bufStart) {
      const drop = Math.min(bufLen, keepFrom - bufStart);
      if (drop < bufLen) buf.copyWithin(0, drop, bufLen);
      bufStart += drop;
      bufLen -= drop;
    }
  };

  return {
    push(block: Int16Array | Int32Array, count = block.length): void {
      if (!Number.isSafeInteger(count) || count < 0 || count > block.length) {
        throw new RangeError(`Invalid block count ${count} for block length ${block.length}`);
      }
      if (count === 0) return;
      if (bufStart + bufLen + count > totalSamples) {
        throw new Error(`Streaming decimation received more than ${totalSamples} expected samples`);
      }
      const need = bufLen + count;
      if (need > buf.length) {
        let cap = buf.length;
        while (cap < need) cap *= 2;
        const next = new Int32Array(cap);
        next.set(buf.subarray(0, bufLen));
        buf = next;
      }
      buf.set(block.subarray(0, count), bufLen);
      bufLen += count;
      const availEnd = bufStart + bufLen;
      if (availEnd > DECIM_HALF) {
        emitUpTo(Math.floor((availEnd - 1 - DECIM_HALF) / 3) + 1, availEnd);
      }
    },
    finish(): Int16Array {
      const total = bufStart + bufLen;
      if (total !== totalSamples) {
        throw new Error(`Streaming decimation received ${total} of ${totalSamples} expected samples`);
      }
      emitUpTo(n, total);
      return out;
    },
  };
}

export function int16ToFloat32(src: Int16Array): Float32Array {
  const out = new Float32Array(src.length);
  for (let i = 0; i < src.length; i++) out[i] = src[i]! / 32768;
  return out;
}

// ---------- TurnBench-v2-aligned event extraction from word timings ----------

// Convert once, before subtraction: e.g. 1.4 - 1 falls just below 400 ms.
// SpeechUnit times inside the extractor are ns; public event times remain seconds.
export const REAL_EVENTS_VERSION = 2;
const NS_PER_MS = 1_000_000;
const NS_PER_SEC = 1_000_000_000;

/**
 * Extract clean End-of-Turn (`SHIFT` vs `HOLD`) and Overlap (`INTERRUPT` vs `BACKCHANNEL`)
 * decision points from two-channel word timings, preserving contained-interruption semantics
 * (consistent with `sagas/live-voice/data/open-yap.ts`).
 */
export function extractRealTurnEvents(
  conv: string,
  meta: OpenYapConversationMeta,
  split: SplitName = splitForConv(conv),
): ExtractedRealEvents {
  const units: SpeechUnit[] = [];
  for (const side of ["a", "b"] as const) {
    let cur: { s: number; e: number; n: number; words: string[] } | null = null;
    for (const w of meta.transcripts[side].words) {
      if (w.type === "non_speech") continue;
      const start = Math.round(w.start * NS_PER_SEC);
      const end = Math.round(w.end * NS_PER_SEC);
      if (!(end > start)) continue;
      if (cur && start - cur.e < 200 * NS_PER_MS) {
        cur.e = Math.max(cur.e, end);
        cur.n++;
        cur.words.push(w.word);
      } else {
        if (cur) units.push({ s: cur.s, e: cur.e, side, n: cur.n, text: cur.words.join(" ") });
        cur = { s: start, e: end, n: 1, words: [w.word] };
      }
    }
    if (cur) units.push({ s: cur.s, e: cur.e, side, n: cur.n, text: cur.words.join(" ") });
  }
  units.sort((x, y) => x.s - y.s || x.e - y.e);

  const eots: EotDecisionEvent[] = [];
  const overlaps: OverlapDecisionEvent[] = [];

  for (let i = 0; i < units.length; i++) {
    const u = units[i]!;
    const other: SpeakerSide = u.side === "a" ? "b" : "a";
    const nextSame = units.find((v, j) => j > i && v.side === u.side);

    // Overlap: the other speaker started >= 300 ms earlier and continues > 50 ms.
    const activeOther = units.find((v, j) =>
      j < i && v.side === other && v.s <= u.s - 300 * NS_PER_MS && v.e > u.s + 50 * NS_PER_MS);
    if (activeOther) {
      const dur = u.e - u.s;
      const prevSame = findLastUnitBefore(units, i, u.side, u.s - 320 * NS_PER_MS);
      if (activeOther.e > u.e && u.n <= 3 && dur <= 1200 * NS_PER_MS) {
        overlaps.push({
          conv,
          split,
          userSide: u.side,
          agentSide: other,
          label: "BACKCHANNEL",
          onset: u.s / NS_PER_SEC,
          end: u.e / NS_PER_SEC,
          durMs: Math.round(dur / NS_PER_MS),
          agentEnd: activeOther.e / NS_PER_SEC,
          words: u.n,
          nextSameStart: nextSame ? nextSame.s / NS_PER_SEC : null,
          prevUserUnitEnd: prevSame ? prevSame.e / NS_PER_SEC : null,
        });
      } else if (u.e > activeOther.e + 200 * NS_PER_MS && (u.n >= 2 || dur >= 400 * NS_PER_MS)) {
        overlaps.push({
          conv,
          split,
          userSide: u.side,
          agentSide: other,
          label: "INTERRUPT",
          onset: u.s / NS_PER_SEC,
          end: u.e / NS_PER_SEC,
          durMs: Math.round(dur / NS_PER_MS),
          agentEnd: activeOther.e / NS_PER_SEC,
          words: u.n,
          nextSameStart: nextSame ? nextSame.s / NS_PER_SEC : null,
          prevUserUnitEnd: prevSame ? prevSame.e / NS_PER_SEC : null,
        });
      }
      continue;
    }

    // Clean silence boundary at `u.e`: exclude boundaries where the other speaker is already active.
    const otherSpeakingAtEnd = units.some((v) =>
      v.side === other && v.s <= u.e + 80 * NS_PER_MS && v.e >= u.e - 50 * NS_PER_MS);
    if (otherSpeakingAtEnd || u.e - u.s < 400 * NS_PER_MS) continue;

    const gapSame = nextSame ? nextSame.s - u.e : Infinity;
    // Next non-backchannel floor-taking turn by the other speaker.
    const nextOtherTurn = units.find(
      (v, j) =>
        j > i &&
        v.side === other &&
        v.s > u.e &&
        !(v.n <= 2 && v.e - v.s <= NS_PER_SEC && nextSame !== undefined && nextSame.s < v.e + 500 * NS_PER_MS),
    );
    const gapOther = nextOtherTurn ? nextOtherTurn.s - u.e : Infinity;

    // Count causal intra-turn pauses (>= 240 ms) before `u` within the same floor hold.
    let priorPauses = 0;
    let turnStart = u.s;
    for (let j = i - 1; j >= 0; j--) {
      const prev = units[j]!;
      if (prev.side === other && !(prev.n <= 2 && prev.e - prev.s <= NS_PER_SEC)) break;
      if (prev.side === u.side) {
        if (turnStart - prev.e > 2 * NS_PER_SEC) break;
        if (turnStart - prev.e >= 240 * NS_PER_MS) priorPauses++;
        turnStart = prev.s;
      }
    }

    if (gapSame >= 250 * NS_PER_MS && gapSame <= 3 * NS_PER_SEC && gapSame < gapOther) {
      eots.push({
        conv,
        split,
        side: u.side,
        label: "HOLD",
        unitStart: u.s / NS_PER_SEC,
        pauseStart: u.e / NS_PER_SEC,
        nextEventAt: nextSame!.s / NS_PER_SEC,
        gapMs: Math.round(gapSame / NS_PER_MS),
        unitDurMs: Math.round((u.e - u.s) / NS_PER_MS),
        unitWords: u.n,
        priorPauses,
        nextSameStart: nextSame!.s / NS_PER_SEC,
      });
    } else if (gapOther >= 200 * NS_PER_MS && gapOther <= 3 * NS_PER_SEC && gapOther < gapSame) {
      eots.push({
        conv,
        split,
        side: u.side,
        label: "SHIFT",
        unitStart: u.s / NS_PER_SEC,
        pauseStart: u.e / NS_PER_SEC,
        nextEventAt: nextOtherTurn!.s / NS_PER_SEC,
        gapMs: Math.round(gapOther / NS_PER_MS),
        unitDurMs: Math.round((u.e - u.s) / NS_PER_MS),
        unitWords: u.n,
        priorPauses,
        nextSameStart: nextSame ? nextSame.s / NS_PER_SEC : null,
      });
    }
  }

  return { eots, overlaps };
}

function findLastUnitBefore(units: readonly SpeechUnit[], beforeIdx: number, side: SpeakerSide, maxEnd: number): SpeechUnit | null {
  for (let j = beforeIdx - 1; j >= 0; j--) {
    const u = units[j]!;
    if (u.side === side && u.e <= maxEnd && u.e - u.s >= 250 * NS_PER_MS) return u;
  }
  return null;
}

// ---------- causal 80 ms audio helpers ----------

export function slicePcmRow(pcm: Float32Array, startSample: number, rowSamples = REAL_EVAL_ROW_SAMPLES): Float32Array {
  const out = new Float32Array(rowSamples);
  const from = Math.max(0, startSample);
  const to = Math.min(pcm.length, startSample + rowSamples);
  if (to > from) out.set(pcm.subarray(from, to), from - startSample);
  return out;
}

function rowEnergyStats(row: Float32Array): { rmsDb: number; peakSubframeDb: number } {
  const sub = 320; // 20 ms at 16 kHz
  let tot = 0;
  let peakDb = -120;
  for (let o = 0; o < row.length; o += sub) {
    const end = Math.min(row.length, o + sub);
    let sq = 0;
    for (let k = o; k < end; k++) {
      const v = row[k]!;
      sq += v * v;
    }
    tot += sq;
    const db = 10 * Math.log10(sq / Math.max(1, end - o) + 1e-12);
    if (db > peakDb) peakDb = db;
  }
  return { rmsDb: 10 * Math.log10(tot / Math.max(1, row.length) + 1e-12), peakSubframeDb: peakDb };
}

/**
 * Prime `DuplexController` strictly through its public `step()` API using only causal
 * audio strictly before `onset - 0.32 s`, transitioning cleanly into `SPEAKING` while
 * preserving the speaker's own voice baseline and noise floor.
 */
export function primeDuplexToSpeaking(
  pcm: Float32Array,
  onsetSec: number,
  prevUserUnitEnd: number | null,
  sr = REAL_EVAL_SR,
): { controller: DuplexController; primedFromRealSpeech: boolean } {
  const rowSamples = Math.round((sr * REAL_EVAL_ROW_MS) / 1000);
  const controller = new DuplexController({ sampleRate: sr });
  const safeCutoffSample = Math.max(0, Math.floor((onsetSec - 0.32) * sr));
  const primeEnd = prevUserUnitEnd !== null ? Math.min(safeCutoffSample, Math.floor(prevUserUnitEnd * sr)) : safeCutoffSample;
  const primeStart = Math.max(0, primeEnd - 12 * sr);

  // Sample a quiet row from the speaker's own preceding audio (if any) so entering SPEAKING preserves noiseFloorDb.
  let quietRow: Float32Array = new Float32Array(rowSamples);
  let quietRms = -55;

  for (let s = primeStart; s + rowSamples <= primeEnd; s += rowSamples) {
    const row = slicePcmRow(pcm, s, rowSamples);
    const res = controller.step(row);
    if (res.state === "SPEAKING") {
      controller.finishSystemTurn();
    } else if (res.state === "IDLE" && res.features.rmsDb < quietRms) {
      quietRms = res.features.rmsDb;
      quietRow = row;
    }
  }

  // Let the controller reject a trailing 1–2 subframe transient before deciding
  // whether we need the fallback. It can return from LISTENING to IDLE here.
  const settle = () => {
    for (let k = 0; k < 14 && controller.currentState === "LISTENING"; k++) {
      controller.step(quietRow);
    }
  };
  settle();
  const primedFromRealSpeech = controller.currentState === "SPEAKING";
  if (!primedFromRealSpeech) {
    const pulse = new Float32Array(rowSamples);
    const amp = 0.14; // -20 dBFS
    for (let i = 0; i < rowSamples; i++) {
      pulse[i] = amp * (0.65 * Math.sin((2 * Math.PI * 190 * i) / sr) + 0.35 * Math.sin((2 * Math.PI * 950 * i) / sr));
    }
    for (let k = 0; k < 3; k++) controller.step(pulse);
    settle();
  }
  if (controller.currentState !== "SPEAKING") {
    throw new Error("Overlap replay requires a speaking controller");
  }
  return { controller, primedFromRealSpeech };
}

// ---------- metric aggregation ----------

interface EotEventOutcome {
  split: SplitName;
  label: "SHIFT" | "HOLD";
  falseEot: boolean;
  responseStartMs: number | null;
  noResponse: boolean;
  score240?: number;
  missing?: boolean;
}

interface OverlapEventOutcome {
  split: SplitName;
  label: "INTERRUPT" | "BACKCHANNEL";
  bcContinued: boolean;
  talkOver: boolean;
  stopLatencyMs: number | null;
  score240?: number;
  score400?: number;
  score560?: number;
  missing?: boolean;
}

function aggregateEot(outcomes: readonly EotEventOutcome[], threshold = 0.5): Record<"all" | "dev" | "test", EotMetrics> {
  const summarize = (list: readonly EotEventOutcome[]): EotMetrics => {
    let shifts = 0, holds = 0, falseEots = 0, noResp = 0, missing = 0;
    const lats: number[] = [];
    const pairs: Array<{ score: number; label: 0 | 1 }> = [];
    for (const o of list) {
      if (o.missing) missing++;
      if (o.score240 !== undefined && Number.isFinite(o.score240)) {
        pairs.push({ score: o.score240, label: o.label === "SHIFT" ? 1 : 0 });
      }
      if (o.label === "HOLD") {
        holds++;
        if (o.falseEot) falseEots++;
      } else {
        shifts++;
        if (o.noResponse || o.responseStartMs === null) noResp++;
        else lats.push(o.responseStartMs);
      }
    }
    return {
      shifts,
      holds,
      false_eot_rate: holds > 0 ? +(falseEots / holds).toFixed(4) : null,
      response_start_ms_p50: percentile(lats, 50),
      response_start_ms_p90: percentile(lats, 90),
      no_response_rate: shifts > 0 ? +(noResp / shifts).toFixed(4) : null,
      eot_auc_240ms: computeRocAuc(pairs),
      eot_bal_acc_240ms: computeBalancedAccuracy(pairs, threshold),
      missing_eot: missing,
    };
  };
  return {
    all: summarize(outcomes),
    dev: summarize(outcomes.filter((o) => o.split === "dev")),
    test: summarize(outcomes.filter((o) => o.split === "test")),
  };
}

function aggregateOverlap(outcomes: readonly OverlapEventOutcome[], threshold = 0.5): Record<"all" | "dev" | "test", OverlapMetrics> {
  const summarize = (list: readonly OverlapEventOutcome[]): OverlapMetrics => {
    let ints = 0, bcs = 0, bcOk = 0, talkOver = 0, missing = 0;
    const lats: number[] = [];
    const p240: Array<{ score: number; label: 0 | 1 }> = [];
    const p400: Array<{ score: number; label: 0 | 1 }> = [];
    const p560: Array<{ score: number; label: 0 | 1 }> = [];
    for (const o of list) {
      if (o.missing) missing++;
      const lbl: 0 | 1 = o.label === "INTERRUPT" ? 1 : 0;
      if (o.score240 !== undefined && Number.isFinite(o.score240)) p240.push({ score: o.score240, label: lbl });
      if (o.score400 !== undefined && Number.isFinite(o.score400)) p400.push({ score: o.score400, label: lbl });
      if (o.score560 !== undefined && Number.isFinite(o.score560)) p560.push({ score: o.score560, label: lbl });
      if (o.label === "BACKCHANNEL") {
        bcs++;
        if (o.bcContinued) bcOk++;
      } else {
        ints++;
        if (o.talkOver || o.stopLatencyMs === null) talkOver++;
        else lats.push(o.stopLatencyMs);
      }
    }
    return {
      interrupts: ints,
      backchannels: bcs,
      backchannel_continue_rate: bcs > 0 ? +(bcOk / bcs).toFixed(4) : null,
      talk_over_rate: ints > 0 ? +(talkOver / ints).toFixed(4) : null,
      barge_in_stop_ms_p50: percentile(lats, 50),
      barge_in_stop_ms_p90: percentile(lats, 90),
      int_auc_240ms: computeRocAuc(p240),
      int_auc_400ms: computeRocAuc(p400),
      int_auc_560ms: computeRocAuc(p560),
      int_bal_acc_240ms: computeBalancedAccuracy(p240, threshold),
      missing_int: missing,
    };
  };
  return {
    all: summarize(outcomes),
    dev: summarize(outcomes.filter((o) => o.split === "dev")),
    test: summarize(outcomes.filter((o) => o.split === "test")),
  };
}

// ---------- built-in causal baselines (DuplexController, silence timers, energy gates) ----------

export function evalEotEventWithDuplex(ev: EotDecisionEvent, pcm: Float32Array, sr = REAL_EVAL_SR): EotEventOutcome {
  const rowSamples = Math.round((sr * REAL_EVAL_ROW_MS) / 1000);
  const startSample = Math.max(0, Math.floor((ev.unitStart - 3.2) * sr));
  const pauseSample = Math.floor(ev.pauseStart * sr);
  const endSec = ev.label === "HOLD" ? ev.nextEventAt : Math.min(ev.pauseStart + 2.5, pcm.length / sr);
  const endSample = Math.min(pcm.length, Math.floor(endSec * sr));

  const dc = new DuplexController({ sampleRate: sr });
  let triggeredAtMs: number | null = null;
  for (let s = startSample; s < endSample; s += rowSamples) {
    const res = dc.step(slicePcmRow(pcm, s, rowSamples));
    const rowEndMs = ((s + rowSamples - pauseSample) * 1000) / sr;
    if (res.event === "TURN_START") {
      if (rowEndMs >= -200) {
        triggeredAtMs = rowEndMs;
        break;
      }
      dc.finishSystemTurn();
    }
  }
  if (ev.label === "HOLD") {
    return {
      split: ev.split,
      label: "HOLD",
      falseEot: triggeredAtMs !== null && triggeredAtMs >= -80 && triggeredAtMs < ev.gapMs,
      responseStartMs: null,
      noResponse: false,
    };
  }
  const ok = triggeredAtMs !== null && triggeredAtMs >= -80;
  return {
    split: ev.split,
    label: "SHIFT",
    falseEot: false,
    responseStartMs: ok ? Math.max(0, Math.round(triggeredAtMs!)) : null,
    noResponse: !ok,
  };
}

export function evalOverlapEventWithDuplex(ev: OverlapDecisionEvent, pcm: Float32Array, sr = REAL_EVAL_SR): OverlapEventOutcome {
  const rowSamples = Math.round((sr * REAL_EVAL_ROW_MS) / 1000);
  const { controller } = primeDuplexToSpeaking(pcm, ev.onset, ev.prevUserUnitEnd, sr);
  const onsetSample = Math.floor(ev.onset * sr);
  const evalStart = Math.max(0, onsetSample - rowSamples);
  const evalEnd = Math.min(pcm.length, onsetSample + Math.floor(2.0 * sr));

  let yieldedAtMs: number | null = null;
  let score240 = 0, score400 = 0, score560 = 0;

  for (let s = evalStart; s < evalEnd; s += rowSamples) {
    const res = controller.step(slicePcmRow(pcm, s, rowSamples));
    const ms = ((s + rowSamples - onsetSample) * 1000) / sr;
    const evNorm = Math.min(1, res.bargeEvidence / 3.6);
    if (ms >= 180 && ms <= 280) score240 = evNorm;
    if (ms >= 340 && ms <= 440) score400 = evNorm;
    if (ms >= 500 && ms <= 600) score560 = evNorm;
    if (yieldedAtMs === null && res.event === "YIELD" && ms >= 0) {
      yieldedAtMs = Math.round(ms);
    }
  }

  if (ev.label === "BACKCHANNEL") {
    const nextUserMs = ev.nextSameStart !== null ? (ev.nextSameStart - ev.onset) * 1000 : Infinity;
    const bcWindowMs = Math.min(ev.durMs + 500, nextUserMs);
    const continued = yieldedAtMs === null || yieldedAtMs > bcWindowMs;
    return {
      split: ev.split,
      label: "BACKCHANNEL",
      bcContinued: continued,
      talkOver: false,
      stopLatencyMs: null,
      score240,
      score400,
      score560,
    };
  }
  return {
    split: ev.split,
    label: "INTERRUPT",
    bcContinued: false,
    talkOver: yieldedAtMs === null,
    stopLatencyMs: yieldedAtMs,
    score240,
    score400,
    score560,
  };
}

export function evalBaselinesStreaming(
  events: ExtractedRealEvents,
  loadTrack: (conv: string, side: SpeakerSide) => Float32Array | undefined,
  sr = REAL_EVAL_SR,
  onTrackDone?: () => void,
): {
  eot: Array<{ system: string; all: EotMetrics; dev: EotMetrics; test: EotMetrics }>;
  overlap: Array<{ system: string; all: OverlapMetrics; dev: OverlapMetrics; test: OverlapMetrics }>;
} {
  const rowSamples = Math.round((sr * REAL_EVAL_ROW_MS) / 1000);
  const timerMsList = [320, 480, 640, 800, 960] as const;
  const energyConfigs = [
    { name: "energy_gate_-32dB_160ms", db: -32, rows: 2 },
    { name: "energy_gate_-32dB_320ms", db: -32, rows: 4 },
    { name: "energy_gate_-35dB_320ms", db: -35, rows: 4 },
    { name: "energy_gate_-35dB_480ms", db: -35, rows: 6 },
  ] as const;

  const dcEotOutcomes: EotEventOutcome[] = [];
  const timerOutcomes: Record<number, EotEventOutcome[]> = Object.fromEntries(timerMsList.map((m) => [m, []]));
  const dcOvOutcomes: OverlapEventOutcome[] = [];
  const egOutcomes: Record<string, OverlapEventOutcome[]> = Object.fromEntries(energyConfigs.map((e) => [e.name, []]));

  // Group events by (conv, side) so at most one decoded 16 kHz track stays resident in RAM at once.
  const tracks = new Map<string, { conv: string; side: SpeakerSide; eots: EotDecisionEvent[]; overlaps: OverlapDecisionEvent[] }>();
  const getBucket = (conv: string, side: SpeakerSide) => {
    const key = `${conv}:${side}`;
    let b = tracks.get(key);
    if (!b) {
      b = { conv, side, eots: [], overlaps: [] };
      tracks.set(key, b);
    }
    return b;
  };
  for (const ev of events.eots) getBucket(ev.conv, ev.side).eots.push(ev);
  for (const ev of events.overlaps) getBucket(ev.conv, ev.userSide).overlaps.push(ev);

  for (const bucket of tracks.values()) {
    const pcm = loadTrack(bucket.conv, bucket.side);
    if (!pcm) continue;

    for (const ev of bucket.eots) {
      dcEotOutcomes.push(evalEotEventWithDuplex(ev, pcm, sr));

      // Precompute adaptive-VAD row energy once per EOT event for all silence timers.
      const startSample = Math.max(0, Math.floor((ev.unitStart - 3.2) * sr));
      const pauseSample = Math.floor(ev.pauseStart * sr);
      const endSec = ev.label === "HOLD" ? ev.nextEventAt : Math.min(ev.pauseStart + 2.5, pcm.length / sr);
      const endSample = Math.min(pcm.length, Math.floor(endSec * sr));
      const rows: Array<{ rowEndMs: number; rmsDb: number; peakSubframeDb: number }> = [];
      for (let s = startSample; s < endSample; s += rowSamples) {
        const st = rowEnergyStats(slicePcmRow(pcm, s, rowSamples));
        rows.push({ rowEndMs: ((s + rowSamples - pauseSample) * 1000) / sr, ...st });
      }
      for (const ms of timerMsList) {
        const reqRows = Math.max(1, Math.round(ms / REAL_EVAL_ROW_MS));
        let state: "IDLE" | "LISTENING" = "IDLE";
        let nf = -55, sil = 0, actSub = 0;
        let trig: number | null = null;
        for (const r of rows) {
          const vadDb = Math.max(nf + 12, -45);
          const active = r.peakSubframeDb > vadDb;
          if (state === "IDLE") {
            if (active) { state = "LISTENING"; sil = 0; actSub = 2; }
            else {
              const db = Math.max(-80, Math.min(-38, r.rmsDb));
              nf = db < nf ? 0.7 * nf + 0.3 * db : db < nf + 6 ? 0.92 * nf + 0.08 * db : nf;
            }
          } else if (active) {
            sil = 0;
            actSub += 2;
          } else {
            sil++;
            const db = Math.max(-80, Math.min(-38, r.rmsDb));
            nf = db < nf ? 0.7 * nf + 0.3 * db : db < nf + 6 ? 0.92 * nf + 0.08 * db : nf;
            if (sil >= reqRows) {
              if (actSub >= 3 && r.rowEndMs >= -200) { trig = r.rowEndMs; break; }
              state = "IDLE";
            }
          }
        }
        if (ev.label === "HOLD") {
          timerOutcomes[ms]!.push({
            split: ev.split,
            label: "HOLD",
            falseEot: trig !== null && trig >= -80 && trig < ev.gapMs,
            responseStartMs: null,
            noResponse: false,
          });
        } else {
          const ok = trig !== null && trig >= -80;
          timerOutcomes[ms]!.push({
            split: ev.split,
            label: "SHIFT",
            falseEot: false,
            responseStartMs: ok ? Math.max(0, Math.round(trig!)) : null,
            noResponse: !ok,
          });
        }
      }
    }

    for (const ev of bucket.overlaps) {
      dcOvOutcomes.push(evalOverlapEventWithDuplex(ev, pcm, sr));

      const onsetSample = Math.floor(ev.onset * sr);
      const evalStart = Math.max(0, onsetSample - rowSamples);
      const evalEnd = Math.min(pcm.length, onsetSample + Math.floor(2.0 * sr));
      const ovRows: Array<{ ms: number; peakSubframeDb: number }> = [];
      for (let s = evalStart; s < evalEnd; s += rowSamples) {
        const st = rowEnergyStats(slicePcmRow(pcm, s, rowSamples));
        ovRows.push({ ms: ((s + rowSamples - onsetSample) * 1000) / sr, peakSubframeDb: st.peakSubframeDb });
      }
      const nextUserMs = ev.nextSameStart !== null ? (ev.nextSameStart - ev.onset) * 1000 : Infinity;
      const bcWindowMs = Math.min(ev.durMs + 500, nextUserMs);
      for (const eg of energyConfigs) {
        let streak = 0;
        let yMs: number | null = null;
        let s240 = 0, s400 = 0, s560 = 0;
        for (const r of ovRows) {
          if (r.peakSubframeDb > eg.db) streak++;
          else streak = 0;
          const sc = Math.min(1, streak / eg.rows);
          if (r.ms >= 180 && r.ms <= 280) s240 = sc;
          if (r.ms >= 340 && r.ms <= 440) s400 = sc;
          if (r.ms >= 500 && r.ms <= 600) s560 = sc;
          if (yMs === null && streak >= eg.rows && r.ms >= 0) yMs = Math.round(r.ms);
        }
        if (ev.label === "BACKCHANNEL") {
          egOutcomes[eg.name]!.push({
            split: ev.split,
            label: "BACKCHANNEL",
            bcContinued: yMs === null || yMs > bcWindowMs,
            talkOver: false,
            stopLatencyMs: null,
            score240: s240,
            score400: s400,
            score560: s560,
          });
        } else {
          egOutcomes[eg.name]!.push({
            split: ev.split,
            label: "INTERRUPT",
            bcContinued: false,
            talkOver: yMs === null,
            stopLatencyMs: yMs,
            score240: s240,
            score400: s400,
            score560: s560,
          });
        }
      }
    }
    onTrackDone?.();
  }

  return {
    eot: [
      { system: "duplex_controller", ...aggregateEot(dcEotOutcomes) },
      ...timerMsList.map((ms) => ({ system: `silence_${ms}ms`, ...aggregateEot(timerOutcomes[ms]!) })),
    ],
    overlap: [
      { system: "duplex_controller", ...aggregateOverlap(dcOvOutcomes) },
      ...energyConfigs.map((eg) => ({ system: eg.name, ...aggregateOverlap(egOutcomes[eg.name]!) })),
    ],
  };
}

export function evalBaselinesOnAudio(
  events: ExtractedRealEvents,
  pcmByConv: Record<string, { a: Float32Array; b: Float32Array }>,
  sr = REAL_EVAL_SR,
): {
  eot: Array<{ system: string; all: EotMetrics; dev: EotMetrics; test: EotMetrics }>;
  overlap: Array<{ system: string; all: OverlapMetrics; dev: OverlapMetrics; test: OverlapMetrics }>;
} {
  return evalBaselinesStreaming(events, (conv, side) => pcmByConv[conv]?.[side], sr);
}

// ---------- external neural model JSONL scorer (Srota-Turn / Familiar-1 duplex models) ----------

export function parsePredictionsJsonl(jsonlText: string): Map<string, ExternalPredictionSeries> {
  const byKey = new Map<string, ExternalPredictionSeries>();
  const lines = jsonlText.split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]!.trim();
    if (!line) continue;
    const rec = JSON.parse(line) as Record<string, unknown>;
    const conv = typeof rec.conv === "string" ? rec.conv : "";
    const side = rec.side === "a" || rec.side === "b" ? rec.side : null;
    if (!conv || !side) throw new Error(`predictions.jsonl:${i + 1}: missing conv or side ('a'|'b')`);
    const rowMs = rec.row_ms === undefined ? REAL_EVAL_ROW_MS : rec.row_ms;
    if (typeof rowMs !== "number" || !Number.isFinite(rowMs) || rowMs <= 0) {
      throw new Error(`predictions.jsonl:${i + 1}: row_ms must be a positive finite number`);
    }
    const key = `${conv}:${side}`;
    const existing = byKey.get(key);
    if (existing && existing.rowMs !== rowMs) {
      throw new Error(`predictions.jsonl:${i + 1}: conflicting row_ms for ${key}: ${existing.rowMs} vs ${rowMs}`);
    }

    const putScore = (scores: number[], row: number, value: number, field: "eot" | "int") => {
      const previous = scores[row];
      if (previous !== undefined && previous !== value) {
        throw new Error(`predictions.jsonl:${i + 1}: conflicting ${field} score for ${key} row ${row}`);
      }
      scores[row] = value;
    };
    if (Array.isArray(rec.eot) || Array.isArray(rec.int)) {
      if (rec.row !== undefined) {
        throw new Error(`predictions.jsonl:${i + 1}: score arrays start at row 0; use scalar scores with an absolute row index for shards`);
      }
      const validateArr = (arr: unknown, field: string): number[] | undefined => {
        if (arr === undefined) return undefined;
        if (!Array.isArray(arr)) throw new Error(`predictions.jsonl:${i + 1}: ${field} must be number[]`);
        for (let k = 0; k < arr.length; k++) {
          const v = arr[k];
          if (typeof v !== "number" || !Number.isFinite(v)) {
            throw new Error(`predictions.jsonl:${i + 1}: ${field}[${k}] must be a finite number`);
          }
        }
        return arr as number[];
      };
      const merge = (previous: number[] | undefined, field: "eot" | "int") => {
        const values = validateArr(rec[field], field);
        if (!previous || !values) return values ?? previous;
        for (let row = 0; row < values.length; row++) putScore(previous, row, values[row]!, field);
        return previous;
      };
      byKey.set(key, { conv, side, rowMs, eot: merge(existing?.eot, "eot"), int: merge(existing?.int, "int") });
    } else if (typeof rec.row === "number" && Number.isInteger(rec.row) && rec.row >= 0) {
      let cur = existing;
      if (!cur) {
        cur = { conv, side, rowMs, eot: [], int: [] };
        byKey.set(key, cur);
      }
      if (typeof rec.eot === "number" && Number.isFinite(rec.eot)) {
        cur.eot ??= [];
        putScore(cur.eot, rec.row, rec.eot, "eot");
      }
      if (typeof rec.int === "number" && Number.isFinite(rec.int)) {
        cur.int ??= [];
        putScore(cur.int, rec.row, rec.int, "int");
      }
    } else {
      throw new Error(`predictions.jsonl:${i + 1}: expected array fields (eot/int) or sparse row index`);
    }
  }
  return byKey;
}

function isPredictionProbability(x: number | undefined): x is number {
  return x !== undefined && Number.isFinite(x) && x >= 0 && x <= 1;
}

function requirePredictionThreshold(value: number, flag: string): number {
  if (!isPredictionProbability(value)) throw new RangeError(`${flag} must be a number in [0, 1]`);
  return value;
}

// Event timestamps use the v2 nanosecond clock. Keep fractional prediction
// cadence as supplied, and never admit a row that ends after the cutoff.
function predictionRowClock(rowMs: number) {
  const rowNs = rowMs * NS_PER_MS;
  const position = (sec: number) => Math.round(sec * NS_PER_SEC) / rowNs;
  return {
    lastDone: (sec: number) => Math.floor(position(sec)) - 1,
    firstEndingAtOrAfter: (sec: number) => Math.max(0, Math.ceil(position(sec)) - 1),
  };
}

// Use the same rounded latency for window membership and reporting.
// null means the whole window was quiet; undefined means a decision row was missing.
function firstTriggerMs(
  scores: readonly number[], start: number, end: number, threshold: number,
  rowMs: number, onset: number, limitMs = Infinity,
): number | null | undefined {
  for (let r = start; r <= end; r++) {
    const ms = Math.round((r + 1) * rowMs - onset * 1000);
    if (ms > limitMs) break;
    const v = scores[r];
    if (!isPredictionProbability(v)) return undefined;
    if (v >= threshold) return ms;
  }
  return null;
}

/**
 * Score external per-row causal predictions (`eot` and `int` scores in [0, 1]) against
 * extracted real-speech decision points. Missing or out-of-range predictions fail honestly
 * (never skipped to inflate operating rates).
 */
export function scoreExternalPredictions(
  events: ExtractedRealEvents,
  predictions: ReadonlyMap<string, ExternalPredictionSeries>,
  opts: { system?: string; eotThreshold?: number; intThreshold?: number } = {},
): RealSystemReport {
  const { eotThreshold = 0.31, intThreshold = 0.22 } = opts;
  const eotThresh = requirePredictionThreshold(eotThreshold, "--eot-thresh");
  const intThresh = requirePredictionThreshold(intThreshold, "--int-thresh");

  const eotOutcomes: EotEventOutcome[] = [];
  for (const ev of events.eots) {
    const series = predictions.get(`${ev.conv}:${ev.side}`);
    const scores = series?.eot;
    const rowMs = series?.rowMs ?? REAL_EVAL_ROW_MS;
    // Strict causal index: row `r` covers `[r*rowMs, (r+1)*rowMs)`, so its score uses only audio up to `(r+1)*rowMs`.
    const { lastDone, firstEndingAtOrAfter } = predictionRowClock(rowMs);
    const r240 = lastDone(ev.pauseStart + 0.24);
    const s240 = scores && r240 >= 0 && r240 < scores.length ? scores[r240] : undefined;
    if (!isPredictionProbability(s240)) {
      // Missing prediction counts as a failure on operating metrics and increments missing_eot.
      eotOutcomes.push({
        split: ev.split,
        label: ev.label,
        falseEot: ev.label === "HOLD",
        responseStartMs: null,
        noResponse: ev.label === "SHIFT",
        missing: true,
      });
      continue;
    }
    const rStart = firstEndingAtOrAfter(ev.pauseStart - 0.08);
    const hold = ev.label === "HOLD";
    const rEnd = lastDone(hold ? ev.nextEventAt : ev.pauseStart + 2.5);
    const trigMs = firstTriggerMs(scores!, rStart, rEnd, eotThresh, rowMs, ev.pauseStart,
      hold ? Math.ceil(ev.gapMs) - 1 : Infinity);
    if (ev.label === "HOLD") {
      eotOutcomes.push({
        split: ev.split,
        label: "HOLD",
        falseEot: trigMs !== null,
        missing: trigMs === undefined,
        responseStartMs: null,
        noResponse: false,
        score240: s240,
      });
    } else {
      const ok = trigMs != null && trigMs >= -80;
      eotOutcomes.push({
        split: ev.split,
        label: "SHIFT",
        falseEot: false,
        responseStartMs: ok ? Math.max(0, trigMs!) : null,
        noResponse: !ok,
        missing: trigMs === undefined,
        score240: s240,
      });
    }
  }

  const ovOutcomes: OverlapEventOutcome[] = [];
  for (const ev of events.overlaps) {
    const series = predictions.get(`${ev.conv}:${ev.userSide}`);
    const scores = series?.int;
    const rowMs = series?.rowMs ?? REAL_EVAL_ROW_MS;
    const { lastDone } = predictionRowClock(rowMs);
    const get = (sec: number) => {
      const idx = lastDone(sec);
      const score = scores && idx >= 0 && idx < scores.length ? scores[idx] : undefined;
      return isPredictionProbability(score) ? score : undefined;
    };
    const s240 = get(ev.onset + 0.24);
    const s400 = get(ev.onset + 0.4);
    const s560 = get(ev.onset + 0.56);
    if (s240 === undefined) {
      ovOutcomes.push({
        split: ev.split,
        label: ev.label,
        bcContinued: false,
        talkOver: ev.label === "INTERRUPT",
        stopLatencyMs: null,
        missing: true,
      });
      continue;
    }
    // A row ending exactly at onset contains no audio from this overlap.
    const rStart = lastDone(ev.onset) + 1;
    const nextUserMs = ev.nextSameStart !== null ? (ev.nextSameStart - ev.onset) * 1000 : Infinity;
    const bcWindowMs = Math.min(ev.durMs + 500, nextUserMs);
    const yieldMs = firstTriggerMs(scores!, rStart, lastDone(ev.onset + 2), intThresh, rowMs, ev.onset,
      ev.label === "BACKCHANNEL" ? bcWindowMs : Infinity);
    if (ev.label === "BACKCHANNEL") {
      ovOutcomes.push({
        split: ev.split,
        label: "BACKCHANNEL",
        bcContinued: yieldMs === null,
        missing: yieldMs === undefined,
        talkOver: false,
        stopLatencyMs: null,
        score240: s240,
        score400: s400,
        score560: s560,
      });
    } else {
      ovOutcomes.push({
        split: ev.split,
        label: "INTERRUPT",
        bcContinued: false,
        talkOver: yieldMs == null,
        missing: yieldMs === undefined,
        stopLatencyMs: yieldMs ?? null,
        score240: s240,
        score400: s400,
        score560: s560,
      });
    }
  }

  return {
    system: opts.system ?? "external",
    eot: aggregateEot(eotOutcomes, eotThresh),
    overlap: aggregateOverlap(ovOutcomes, intThresh),
  };
}

// ---------- zero-download selfcheck (Bun + Chromium safe) ----------

export function runSelfcheck(): { ok: boolean; checks: Record<string, boolean>; summary: Record<string, unknown> } {
  // 1. Synthetic two-channel transcript covering SHIFT, HOLD, contained BACKCHANNEL, and floor-taking INTERRUPT.
  const meta: OpenYapConversationMeta = {
    conversation_id: "conv_synth",
    duration_seconds: 30,
    sample_rate: 48000,
    transcripts: {
      a: {
        words: [
          // Turn 1: A speaks [1.0..2.2], pauses 0.6s (HOLD), resumes [2.8..4.0], then yields to B at 4.5 (SHIFT)
          { word: "So", start: 1.0, end: 1.4, type: "word" },
          { word: "yesterday", start: 1.45, end: 2.2, type: "word" },
          { word: "we", start: 2.8, end: 3.1, type: "word" },
          { word: "went", start: 3.15, end: 3.5, type: "word" },
          { word: "hiking.", start: 3.55, end: 4.0, type: "word" },
          // Contained backchannel during B's turn [4.5..9.0]: A says "Uh-huh." [6.0..6.4] -> BACKCHANNEL
          { word: "Uh-huh.", start: 6.0, end: 6.4, type: "word" },
          // Floor-taking interruption during B's turn [11.0..15.0]: A starts at 12.2 and continues to 16.5 -> INTERRUPT
          { word: "Wait", start: 12.2, end: 12.6, type: "word" },
          { word: "hold", start: 12.65, end: 13.0, type: "word" },
          { word: "on", start: 13.05, end: 13.4, type: "word" },
          { word: "actually", start: 13.45, end: 14.2, type: "word" },
          { word: "let's", start: 14.25, end: 15.2, type: "word" },
          { word: "check.", start: 15.25, end: 16.5, type: "word" },
        ],
      },
      b: {
        words: [
          // B's turn [4.5..9.0] (A backchannels at 6.0..6.4 inside it)
          { word: "Oh", start: 4.5, end: 4.9, type: "word" },
          { word: "really", start: 4.95, end: 5.5, type: "word" },
          { word: "where", start: 5.55, end: 6.8, type: "word" },
          { word: "did", start: 6.85, end: 7.4, type: "word" },
          { word: "you", start: 7.45, end: 8.0, type: "word" },
          { word: "go?", start: 8.05, end: 9.0, type: "word" },
          // B starts another turn [11.0..15.0], interrupted by A at 12.2
          { word: "Because", start: 11.0, end: 11.6, type: "word" },
          { word: "last", start: 11.65, end: 12.5, type: "word" },
          { word: "time", start: 12.55, end: 13.5, type: "word" },
          { word: "it", start: 13.55, end: 14.2, type: "word" },
          { word: "rained.", start: 14.25, end: 15.0, type: "word" },
        ],
      },
    },
  };

  const extracted = extractRealTurnEvents("conv_synth", meta, "test");
  const holdEvs = extracted.eots.filter((e) => e.label === "HOLD");
  const shiftEvs = extracted.eots.filter((e) => e.label === "SHIFT");
  const bcEvs = extracted.overlaps.filter((o) => o.label === "BACKCHANNEL");
  const intEvs = extracted.overlaps.filter((o) => o.label === "INTERRUPT");

  // 2. ROC-AUC exact checks
  const aucPerfect = computeRocAuc([
    { score: 0.9, label: 1 },
    { score: 0.8, label: 1 },
    { score: 0.2, label: 0 },
    { score: 0.1, label: 0 },
  ]);
  const aucInverted = computeRocAuc([
    { score: 0.1, label: 1 },
    { score: 0.9, label: 0 },
  ]);
  const aucTied = computeRocAuc([
    { score: 0.5, label: 1 },
    { score: 0.5, label: 0 },
  ]);
  const aucThreeQuarters = computeRocAuc([
    { score: 0.8, label: 1 },
    { score: 0.4, label: 1 },
    { score: 0.5, label: 0 },
    { score: 0.1, label: 0 },
  ]);

  // 3. Strict zero-lookahead causality proof on DuplexController & rowEnergyStats:
  // Synthesize a 10 s 16 kHz audio track, then mutate EVERYTHING past t = 5.0 s with full-scale noise
  // and verify that every step up to t = 5.0 s produces bit-identical output.
  const n10s = 10 * REAL_EVAL_SR;
  const cleanPcm = new Float32Array(n10s);
  const mutatedPcm = new Float32Array(n10s);
  for (let i = 0; i < n10s; i++) {
    const t = i / REAL_EVAL_SR;
    const v = t >= 1.0 && t < 3.0 ? 0.14 * Math.sin(2 * Math.PI * 220 * t) : 0.0005 * Math.sin(i);
    cleanPcm[i] = v;
    mutatedPcm[i] = i < 5 * REAL_EVAL_SR ? v : (i % 2 === 0 ? 0.99 : -0.99);
  }
  const dcA = new DuplexController({ sampleRate: REAL_EVAL_SR });
  const dcB = new DuplexController({ sampleRate: REAL_EVAL_SR });
  let causalExact = true;
  for (let s = 0; s + REAL_EVAL_ROW_SAMPLES <= 5 * REAL_EVAL_SR; s += REAL_EVAL_ROW_SAMPLES) {
    const ra = dcA.step(cleanPcm.subarray(s, s + REAL_EVAL_ROW_SAMPLES));
    const rb = dcB.step(mutatedPcm.subarray(s, s + REAL_EVAL_ROW_SAMPLES));
    if (ra.state !== rb.state || ra.event !== rb.event || ra.bargeEvidence !== rb.bargeEvidence || ra.features.rmsDb !== rb.features.rmsDb) {
      causalExact = false;
      break;
    }
  }

  // 4. External JSONL prediction scorer: oracle vs inverted vs missing-predictions control
  const totalRows = Math.ceil((30 * 1000) / REAL_EVAL_ROW_MS);
  const oracleEotA = new Array<number>(totalRows).fill(0.05);
  const oracleIntA = new Array<number>(totalRows).fill(0.05);
  const oracleEotB = new Array<number>(totalRows).fill(0.05);
  const oracleIntB = new Array<number>(totalRows).fill(0.05);
  for (const e of shiftEvs) {
    const arr = e.side === "a" ? oracleEotA : oracleEotB;
    const r0 = Math.floor(((e.pauseStart + 0.16) * 1000) / REAL_EVAL_ROW_MS);
    for (let r = r0; r < Math.min(totalRows, r0 + 10); r++) arr[r] = 0.95;
  }
  for (const o of intEvs) {
    const arr = o.userSide === "a" ? oracleIntA : oracleIntB;
    const r0 = Math.floor(((o.onset + 0.16) * 1000) / REAL_EVAL_ROW_MS);
    for (let r = r0; r < Math.min(totalRows, r0 + 15); r++) arr[r] = 0.95;
  }
  const oracleJsonl = [
    JSON.stringify({ conv: "conv_synth", side: "a", row_ms: REAL_EVAL_ROW_MS, eot: oracleEotA, int: oracleIntA }),
    JSON.stringify({ conv: "conv_synth", side: "b", row_ms: REAL_EVAL_ROW_MS, eot: oracleEotB, int: oracleIntB }),
  ].join("\n");
  const oracleScore = scoreExternalPredictions(extracted, parsePredictionsJsonl(oracleJsonl), { system: "oracle" });
  const missingScore = scoreExternalPredictions(extracted, new Map(), { system: "missing" });

  // 4b. Causal read & early-HOLD controls (regression checks from @wren's review):
  // A future-peek predictor marking only rows ending AFTER t must score 0.5 AUC (zero lookahead).
  // Use fractional offsets (+0.03 s) so t falls strictly inside a row boundary.
  const peekMeta: OpenYapConversationMeta = {
    conversation_id: "conv_peek",
    duration_seconds: 30,
    sample_rate: 48000,
    transcripts: {
      a: {
        words: [
          { word: "First", start: 1.03, end: 2.23, type: "word" },
          { word: "again", start: 2.83, end: 4.03, type: "word" },
          { word: "Uh-huh.", start: 6.03, end: 6.43, type: "word" },
          { word: "Wait", start: 12.23, end: 13.43, type: "word" },
          { word: "actually", start: 13.48, end: 16.53, type: "word" },
        ],
      },
      b: {
        words: [
          { word: "Reply", start: 4.53, end: 9.03, type: "word" },
          { word: "Another", start: 11.03, end: 15.03, type: "word" },
        ],
      },
    },
  };
  const peekEvents = extractRealTurnEvents("conv_peek", peekMeta, "test");
  const peekEotA = new Array<number>(totalRows).fill(0.05);
  const peekIntA = new Array<number>(totalRows).fill(0.05);
  const peekEotB = new Array<number>(totalRows).fill(0.05);
  const peekIntB = new Array<number>(totalRows).fill(0.05);
  const rowEndingAfter = (sec: number) => Math.floor((sec * 1000 + 1e-6) / REAL_EVAL_ROW_MS);
  for (const e of peekEvents.eots.filter((x) => x.label === "SHIFT")) {
    const arr = e.side === "a" ? peekEotA : peekEotB;
    arr[rowEndingAfter(e.pauseStart + 0.24)] = 0.99;
  }
  for (const o of peekEvents.overlaps.filter((x) => x.label === "INTERRUPT")) {
    const arr = o.userSide === "a" ? peekIntA : peekIntB;
    for (const off of [0.24, 0.4, 0.56]) arr[rowEndingAfter(o.onset + off)] = 0.99;
  }
  const peekScore = scoreExternalPredictions(
    peekEvents,
    new Map([
      ["conv_peek:a", { conv: "conv_peek", side: "a", rowMs: REAL_EVAL_ROW_MS, eot: peekEotA, int: peekIntA }],
      ["conv_peek:b", { conv: "conv_peek", side: "b", rowMs: REAL_EVAL_ROW_MS, eot: peekEotB, int: peekIntB }],
    ]),
    { system: "peek_only" },
  );
  // Early HOLD trigger firing inside [pauseStart - 0.08, pauseStart + 0.08] must count as false EOT (1.0).
  const earlyEotA = new Array<number>(totalRows).fill(0.05);
  const earlyEotB = new Array<number>(totalRows).fill(0.05);
  for (const e of peekEvents.eots.filter((x) => x.label === "HOLD")) {
    const arr = e.side === "a" ? earlyEotA : earlyEotB;
    const rEarly = Math.max(0, Math.ceil((e.pauseStart * 1000 - 1e-6) / REAL_EVAL_ROW_MS) - 1);
    arr[rEarly] = 0.99;
  }
  const earlyHoldScore = scoreExternalPredictions(
    peekEvents,
    new Map([
      ["conv_peek:a", { conv: "conv_peek", side: "a", rowMs: REAL_EVAL_ROW_MS, eot: earlyEotA, int: peekIntA }],
      ["conv_peek:b", { conv: "conv_peek", side: "b", rowMs: REAL_EVAL_ROW_MS, eot: earlyEotB, int: peekIntB }],
    ]),
    { system: "early_hold" },
  );

  // 5. Decimation + streaming decimation bit-parity + digest determinism check
  const tone48k = new Int16Array(48000);
  for (let i = 0; i < tone48k.length; i++) tone48k[i] = Math.round(16000 * Math.sin((2 * Math.PI * 440 * i) / 48000));
  const dec16kI16 = decimate48kTo16kInt16(tone48k);
  const decStream = createDecimate48kTo16kStream(tone48k.length);
  for (let p = 0, step = 17; p < tone48k.length; ) {
    const take = Math.min(step, tone48k.length - p);
    decStream.push(tone48k.subarray(p, p + take), take);
    p += take;
    step = step === 17 ? 4096 : step === 4096 ? 13 : 2048;
  }
  const dec16kStreamI16 = decStream.finish();
  let streamDecimExact = dec16kStreamI16.length === dec16kI16.length;
  for (let i = 0; streamDecimExact && i < dec16kI16.length; i++) {
    if (dec16kStreamI16[i] !== dec16kI16[i]) streamDecimExact = false;
  }
  const dec16k = int16ToFloat32(dec16kI16);
  const rfTone = extractRowFeatures(dec16k.subarray(1280, 2560), REAL_EVAL_SR, -45);
  const digestA = eventsDigest(extracted);
  const digestB = eventsDigest(extractRealTurnEvents("conv_synth", meta, "test"));

  // 5b. Speaker-disjoint guard rejects overlapping speaker_ids and passes disjoint pairs
  const spkDisjointOk = (() => {
    const mk = (a: string, b: string): OpenYapConversationMeta => ({
      duration_seconds: 10,
      sample_rate: 48000,
      speakers: { a: { speaker_id: a }, b: { speaker_id: b } },
      transcripts: { a: { words: [] }, b: { words: [] } },
    });
    const okSummary = assertSpeakerDisjointSplit([
      { conv: "c1", split: "dev", meta: mk("spk_1", "spk_2") },
      { conv: "c2", split: "test", meta: mk("spk_3", "spk_4") },
    ]);
    let threw = false;
    try {
      assertSpeakerDisjointSplit([
        { conv: "c1", split: "dev", meta: mk("spk_1", "spk_2") },
        { conv: "c2", split: "test", meta: mk("spk_1", "spk_4") },
      ]);
    } catch {
      threw = true;
    }
    return okSummary.dev.length === 2 && okSummary.test.length === 2 && okSummary.overlap.length === 0 && threw;
  })();

  const checks: Record<string, boolean> = {
    "extracts HOLD pauses (incl. after contained backchannel), SHIFT transfer, BACKCHANNEL, and INTERRUPT":
      holdEvs.length === 2 &&
      holdEvs[0]?.side === "a" &&
      holdEvs[1]?.side === "b" &&
      shiftEvs.length === 1 &&
      bcEvs.length === 1 &&
      intEvs.length === 1,
    "priorPauses tracks intra-turn pauses before SHIFT": shiftEvs[0]?.priorPauses === 1 && holdEvs[0]?.priorPauses === 0,
    "ROC-AUC exact math (1.0, 0.0, 0.5, 0.75)":
      aucPerfect === 1 && aucInverted === 0 && aucTied === 0.5 && aucThreeQuarters === 0.75,
    "strict zero-lookahead causality (future noise mutation changes 0 past states/scores)": causalExact,
    "oracle external JSONL scores 1.0 AUC, 0 false_eot, 1.0 bc_continue, 0 talk_over":
      oracleScore.eot.all.eot_auc_240ms === 1 &&
      oracleScore.eot.all.false_eot_rate === 0 &&
      oracleScore.eot.all.no_response_rate === 0 &&
      oracleScore.overlap.all.int_auc_240ms === 1 &&
      oracleScore.overlap.all.backchannel_continue_rate === 1 &&
      oracleScore.overlap.all.talk_over_rate === 0,
    "missing predictions fail honestly (never inflate rates)":
      missingScore.eot.all.missing_eot === extracted.eots.length &&
      missingScore.eot.all.false_eot_rate === 1 &&
      missingScore.eot.all.no_response_rate === 1 &&
      missingScore.overlap.all.missing_int === extracted.overlaps.length &&
      missingScore.overlap.all.backchannel_continue_rate === 0 &&
      missingScore.overlap.all.talk_over_rate === 1,
    "future-peek predictor scores 0.5 AUC at 240/400/560 ms (strict causal row read)":
      peekScore.eot.all.eot_auc_240ms === 0.5 &&
      peekScore.overlap.all.int_auc_240ms === 0.5 &&
      peekScore.overlap.all.int_auc_400ms === 0.5 &&
      peekScore.overlap.all.int_auc_560ms === 0.5,
    "early HOLD trigger inside [pause-80ms, pause+80ms] counts as 1.0 false EOT":
      earlyHoldScore.eot.all.false_eot_rate === 1,
    "speaker-disjoint guard rejects overlapping dev/test speaker_ids": spkDisjointOk,
    "48k->16k decimation preserves 440 Hz tone energy & length":
      dec16k.length === 16000 && rfTone.rmsDb > -12 && rfTone.centroidHz > 380 && rfTone.centroidHz < 520,
    "streaming 48k->16k decimation matches full-buffer decimate48kTo16kInt16 bit-for-bit": streamDecimExact,
    "eventsDigest deterministic": digestA.length === 16 && digestA === digestB,
  };

  return {
    ok: Object.values(checks).every(Boolean),
    checks,
    summary: {
      events_digest: digestA,
      extracted_counts: {
        shifts: shiftEvs.length,
        holds: holdEvs.length,
        interrupts: intEvs.length,
        backchannels: bcEvs.length,
      },
      oracle_eot: oracleScore.eot.all,
      oracle_overlap: oracleScore.overlap.all,
    },
  };
}

// ---------- CLI (Node/Bun imports loaded dynamically so browser bundles stay 100% clean) ----------

async function runCli(): Promise<void> {
  const argv = process.argv.slice(2);
  const cmd = argv[0];
  const arg = (k: string, d?: string) => {
    const i = argv.indexOf(`--${k}`);
    return i >= 0 ? argv[i + 1] : d;
  };

  if (cmd === "selfcheck") {
    const res = runSelfcheck();
    console.log(JSON.stringify(res, null, 2));
    process.exit(res.ok ? 0 : 1);
  }

  if (cmd !== "baseline" && cmd !== "score") {
    console.error(
      "usage: bun real-eval.ts selfcheck | baseline [--src DIR] [--only conv_a,conv_b | --convs all] [--cache-dir DIR] | score --predictions FILE.jsonl [--src DIR] [--only ... | --convs all] [--eot-thresh 0.31] [--int-thresh 0.22]",
    );
    process.exit(2);
  }

  const fs = await import("node:fs");
  const os = await import("node:os");
  const path = await import("node:path");
  const { openFlacStream } = await import("../data/flac.ts");

  const srcDir = arg("src", path.join(process.env.XDG_CACHE_HOME ?? path.join(os.homedir(), ".cache"), "live-voice", "open-yap-sample"))!;
  if (!fs.existsSync(srcDir)) {
    throw new Error(`Open Yap sample directory not found: ${srcDir}. Run: bun sagas/live-voice/data/open-yap.ts fetch --only ${DEFAULT_EVAL_CONVS.join(",")}`);
  }

  const onlyArg = arg("only");
  const convs: string[] = onlyArg
    ? onlyArg.split(",").map((s: string) => s.trim()).filter(Boolean)
    : arg("convs") === "all"
      ? (fs.readdirSync(srcDir) as string[]).filter((f: string) => f.endsWith(".json")).map((f: string) => f.slice(0, -5)).sort()
      : [...DEFAULT_EVAL_CONVS];
  const selectedConvs = new Set<string>();
  for (const conv of convs) {
    if (selectedConvs.has(conv)) throw new Error(`Duplicate conversation ID: ${conv}`);
    selectedConvs.add(conv);
  }

  const allEots: EotDecisionEvent[] = [];
  const allOverlaps: OverlapDecisionEvent[] = [];
  const metaEntries: Array<{ conv: string; split: SplitName; meta: OpenYapConversationMeta }> = [];
  for (const conv of convs) {
    const jsonPath = path.join(srcDir, `${conv}.json`);
    if (!fs.existsSync(jsonPath)) throw new Error(`Missing conversation JSON: ${jsonPath}`);
    const meta = JSON.parse(fs.readFileSync(jsonPath, "utf8")) as OpenYapConversationMeta;
    const sp = splitForConv(conv);
    metaEntries.push({ conv, split: sp, meta });
    const ex = extractRealTurnEvents(conv, meta, sp);
    allEots.push(...ex.eots);
    allOverlaps.push(...ex.overlaps);
  }
  const speakerSplit = assertSpeakerDisjointSplit(metaEntries);
  const events: ExtractedRealEvents = { eots: allEots, overlaps: allOverlaps };
  const digest = eventsDigest(events);

  if (cmd === "score") {
    const predPath = arg("predictions");
    if (!predPath) throw new Error("--predictions <file.jsonl> is required");
    const preds = parsePredictionsJsonl(fs.readFileSync(predPath, "utf8"));
    const thresholdArg = (key: string) => {
      if (!argv.includes(`--${key}`)) return undefined;
      const value = arg(key);
      return value?.trim() ? Number(value) : NaN;
    };
    const report = scoreExternalPredictions(events, preds, {
      system: arg("system", path.basename(predPath)),
      eotThreshold: thresholdArg("eot-thresh"),
      intThreshold: thresholdArg("int-thresh"),
    });
    console.log(
      JSON.stringify({ source: "open-yap-1k-sample@b4b4a69", convs, speakers: speakerSplit, events_version: REAL_EVENTS_VERSION, events_digest: digest, report }, null, 2),
    );
    return;
  }

  // `baseline`: decode/decimate 48 kHz FLACs to 16 kHz (optionally using `--cache-dir`) and evaluate causal baselines.
  const cacheDir = arg("cache-dir");
  if (cacheDir) fs.mkdirSync(cacheDir, { recursive: true });

  const loadTrack16k = (conv: string, side: SpeakerSide): Float32Array => {
    const cacheFile = cacheDir ? path.join(cacheDir, `${conv}.${side}.16k.i16`) : null;
    if (cacheFile && fs.existsSync(cacheFile)) {
      const buf = fs.readFileSync(cacheFile);
      return int16ToFloat32(new Int16Array(buf.buffer, buf.byteOffset, buf.byteLength >> 1));
    }
    const flacPath = path.join(srcDir, `${conv}.${side}.flac`);
    if (!fs.existsSync(flacPath)) {
      throw new Error(`Missing FLAC track: ${flacPath}. Run: bun sagas/live-voice/data/open-yap.ts fetch --only ${convs.join(",")}`);
    }
    const fd = fs.openSync(flacPath, "r");
    let i16: Int16Array;
    try {
      const stream = openFlacStream((dst, off, len) => fs.readSync(fd, dst, off, len, null));
      if (stream.info.rate !== 48000 || stream.info.channels !== 1) {
        throw new Error(`${flacPath}: expected 48000 Hz mono FLAC, got ${stream.info.rate} Hz x${stream.info.channels}`);
      }
      const decim = createDecimate48kTo16kStream(stream.info.samples);
      for (let frame = stream.nextFrame(); frame !== null; frame = stream.nextFrame()) {
        decim.push(frame.channels[0]!, frame.count);
      }
      i16 = decim.finish();
    } finally {
      fs.closeSync(fd);
    }
    if (cacheFile) {
      fs.writeFileSync(cacheFile, new Uint8Array(i16.buffer, i16.byteOffset, i16.byteLength));
    }
    return int16ToFloat32(i16);
  };

  const gc = () => {
    const g = globalThis as unknown as { Bun?: { gc?: (sync?: boolean) => void } };
    if (typeof g.Bun?.gc === "function") g.Bun.gc(true);
  };
  const results = evalBaselinesStreaming(events, (conv, side) => loadTrack16k(conv, side), REAL_EVAL_SR, gc);
  console.log(
    JSON.stringify(
      {
        source: "open-yap-1k-sample@b4b4a69",
        convs,
        splits: {
          dev: convs.filter((c) => splitForConv(c) === "dev"),
          test: convs.filter((c) => splitForConv(c) === "test"),
        },
        speakers: speakerSplit,
        events_version: REAL_EVENTS_VERSION,
        events_digest: digest,
        counts: {
          shifts: events.eots.filter((e) => e.label === "SHIFT").length,
          holds: events.eots.filter((e) => e.label === "HOLD").length,
          interrupts: events.overlaps.filter((o) => o.label === "INTERRUPT").length,
          backchannels: events.overlaps.filter((o) => o.label === "BACKCHANNEL").length,
        },
        results,
      },
      null,
      2,
    ),
  );
}

if (import.meta.main) {
  await runCli();
}
