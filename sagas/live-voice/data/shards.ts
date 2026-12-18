#!/usr/bin/env bun
// Two-channel 24 kHz training shards aligned to the 12.5 Hz (80 ms) codec frame grid, from the
// Open Yap sample. Channel 0 = speaker a, channel 1 = speaker b. Every shard starts on a frame
// boundary counted from the start of the conversation and holds a whole number of frames
// (1,920 samples each), so codec frames and labels line up exactly.
//
//   bun shards.ts [--src DIR] [--out DIR] [--seconds 120] [--only conv_x,conv_y]
//
// Writes DIR/<conv>_<first frame>.wav (stereo, 16-bit) and a matching .json:
//   { conv, first_frame, frames, rate, frame_hz, vad: { a, b }, words: { a, b } }
// vad.<side> is one character per frame: "1" if word timings cover at least half of that frame.
// words.<side> lists [first_frame, last_frame, text, type] with frames relative to the shard.

import { closeSync, mkdirSync, openSync, readSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { openFlacStream, type FlacStream } from "./flac.ts";
import { merge, wav, type Span } from "./sep-bench.ts";

const args = process.argv.slice(2);
const opt = (k: string, d?: string) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const CACHE = join(process.env.XDG_CACHE_HOME ?? join(homedir(), ".cache"), "live-voice");
const SRC = opt("--src", join(CACHE, "open-yap-sample"))!;
const OUT = opt("--out", join(CACHE, "shards-24k"))!;
const RATE = 24000, FRAME = 1920, HZ = RATE / FRAME; // 12.5 Hz
const DECIM_F = 2, DECIM_HALF = 16 * DECIM_F;
const DECIM_H = new Float32Array(2 * DECIM_HALF + 1);
{
  const fc = 0.45 / DECIM_F;
  for (let k = -DECIM_HALF; k <= DECIM_HALF; k++) {
    const w = 0.42 + 0.5 * Math.cos((Math.PI * k) / DECIM_HALF) + 0.08 * Math.cos((2 * Math.PI * k) / DECIM_HALF);
    DECIM_H[k + DECIM_HALF] = (k ? Math.sin(2 * Math.PI * fc * k) / (Math.PI * k) : 2 * fc) * w;
  }
}

// Streaming 2:1 Blackman-sinc decimator producing bit-identical output to sep-bench.ts:decimate(..., 2).
class StreamingChannel24k {
  private buf = new Int32Array(16384);
  private bufStart = 0;
  private bufLen = 0;
  private outIdx = 0;
  private eof = false;
  private totalSamples = 0;

  constructor(private readonly stream: FlacStream) {}

  private append(src: Int32Array, count: number): void {
    const need = this.bufLen + count;
    if (need > this.buf.length) {
      let cap = this.buf.length;
      while (cap < need) cap *= 2;
      const next = new Int32Array(cap);
      next.set(this.buf.subarray(0, this.bufLen));
      this.buf = next;
    }
    this.buf.set(src.subarray(0, count), this.bufLen);
    this.bufLen += count;
  }

  readDecimated(outLen: number): Float32Array {
    const out = new Float32Array(outLen);
    let written = 0;
    while (written < outLen) {
      const needEnd = this.outIdx * DECIM_F + DECIM_HALF + 1;
      while (!this.eof && this.bufStart + this.bufLen < needEnd) {
        const frame = this.stream.nextFrame();
        if (frame === null) {
          this.eof = true;
          this.totalSamples = this.bufStart + this.bufLen;
          break;
        }
        this.append(frame.channels[0]!, frame.count);
      }
      const availEnd = this.bufStart + this.bufLen;
      const maxOutIdx = this.eof
        ? this.outIdx + (outLen - written)
        : Math.min(this.outIdx + (outLen - written), Math.floor((availEnd - 1 - DECIM_HALF) / DECIM_F) + 1);
      while (this.outIdx < maxOutIdx) {
        const c = this.outIdx * DECIM_F;
        let s = 0;
        const buf = this.buf;
        if (c >= DECIM_HALF && c + DECIM_HALF < availEnd) {
          const base = c - this.bufStart - DECIM_HALF;
          for (let t = 0; t < DECIM_H.length; t++) s += DECIM_H[t]! * buf[base + t]!;
        } else {
          for (let k = -DECIM_HALF; k <= DECIM_HALF; k++) {
            const j = c + k;
            if (j >= 0 && (!this.eof || j < this.totalSamples) && j < availEnd) {
              s += DECIM_H[k + DECIM_HALF]! * buf[j - this.bufStart]!;
            }
          }
        }
        out[written++] = s / 32768;
        this.outIdx++;
      }
      const keepFrom = Math.max(this.bufStart, this.outIdx * DECIM_F - DECIM_HALF);
      if (keepFrom > this.bufStart) {
        const drop = Math.min(this.bufLen, keepFrom - this.bufStart);
        if (drop < this.bufLen) this.buf.copyWithin(0, drop, this.bufLen);
        this.bufStart += drop;
        this.bufLen -= drop;
      }
    }
    return out;
  }
}

const seconds = Number(opt("--seconds", "120"));
const PER_SHARD = Math.round(seconds * HZ);
if (seconds < FRAME / RATE || !Number.isSafeInteger(PER_SHARD)) throw new Error(`--seconds must be at least one 80 ms frame (got ${opt("--seconds")})`);

type Word = { word: string; start: number; end: number; type: string };

mkdirSync(OUT, { recursive: true });
const only = opt("--only")?.split(",");
const convs = [...new Bun.Glob("*.json").scanSync(SRC)].map((x) => x.slice(0, -5)).filter((c) => !only || only.includes(c)).sort();
if (!convs.length) { console.error(`no conversations in ${SRC}/; run: bun open-yap.ts fetch`); process.exit(1); }
let total = 0;
for (const conv of convs) {
  const meta = await Bun.file(join(SRC, conv + ".json")).json();
  if (meta.sample_rate !== 48000) throw new Error(`${conv}: ${meta.sample_rate} Hz, expected 48000`);
  const fdA = openSync(join(SRC, conv + ".a.flac"), "r");
  let fdB = -1;
  try {
    fdB = openSync(join(SRC, conv + ".b.flac"), "r");
    const streamA = openFlacStream((dst, off, len) => readSync(fdA, dst, off, len, null));
    const streamB = openFlacStream((dst, off, len) => readSync(fdB, dst, off, len, null));
    for (const [side, { rate, channels, bits }] of [["a", streamA.info], ["b", streamB.info]] as const) {
      if (rate !== 48000 || channels !== 1 || bits !== 16) {
        throw new Error(`${conv}: ${side} is ${rate} Hz, ${channels} channel(s), ${bits}-bit; expected 48000 Hz mono 16-bit FLAC`);
      }
    }
    if (streamA.info.samples !== streamB.info.samples) {
      throw new Error(`${conv}: a has ${streamA.info.samples} samples, b has ${streamB.info.samples}; expected equal lengths`);
    }
    const chA = new StreamingChannel24k(streamA);
    const chB = new StreamingChannel24k(streamB);
    const words: Record<"a" | "b", Word[]> = { a: meta.transcripts.a.words, b: meta.transcripts.b.words };
    const frames = Math.floor(streamA.info.samples / 2 / FRAME); // drop the trailing partial frame
    const vad: Record<"a" | "b", Uint8Array> = { a: new Uint8Array(frames), b: new Uint8Array(frames) };
    for (const s of ["a", "b"] as const) {
      const cover = new Float32Array(frames);
      for (const [p, q] of merge(words[s].map((w) => [w.start, w.end] as Span))) {
        for (let f = Math.max(0, Math.floor(p * HZ)); f < Math.min(frames, Math.ceil(q * HZ)); f++)
          cover[f] += Math.min(q, (f + 1) / HZ) - Math.max(p, f / HZ);
      }
      for (let f = 0; f < frames; f++) vad[s][f] = cover[f] * HZ >= 0.5 ? 1 : 0;
    }
    for (let f0 = 0; f0 < frames; f0 += PER_SHARD) {
      const n = Math.min(PER_SHARD, frames - f0);
      const ch = [chA.readDecimated(n * FRAME), chB.readDecimated(n * FRAME)];
      const id = `${conv}_${String(f0).padStart(6, "0")}`;
      const lab = (s: "a" | "b") => words[s]
        .filter((w) => w.end * HZ > f0 && w.start * HZ < f0 + n)
        .map((w) => [Math.max(0, Math.floor(w.start * HZ) - f0), Math.min(n - 1, Math.floor(w.end * HZ) - f0), w.word, w.type]);
      await Bun.write(join(OUT, id + ".wav"), wav(ch, RATE));
      await Bun.write(join(OUT, id + ".json"), JSON.stringify({
        conv, first_frame: f0, frames: n, rate: RATE, frame_hz: HZ,
        vad: { a: [...vad.a.subarray(f0, f0 + n)].join(""), b: [...vad.b.subarray(f0, f0 + n)].join("") },
        words: { a: lab("a"), b: lab("b") },
      }));
      total++;
    }
    console.error(`${conv}: ${frames} frames (${(frames / HZ / 60).toFixed(1)} min) -> ${Math.ceil(frames / PER_SHARD)} shards`);
  } finally {
    closeSync(fdA);
    if (fdB >= 0) closeSync(fdB);
  }
}
console.log(JSON.stringify({ conversations: convs.length, shards: total, out: OUT }));
