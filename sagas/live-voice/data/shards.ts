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

import { mkdirSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { decodeFlac } from "./flac.ts";
import { decimate, merge, wav, type Span } from "./sep-bench.ts";

const args = process.argv.slice(2);
const opt = (k: string, d?: string) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const CACHE = join(process.env.XDG_CACHE_HOME ?? join(homedir(), ".cache"), "live-voice");
const SRC = opt("--src", join(CACHE, "open-yap-sample"))!;
const OUT = opt("--out", join(CACHE, "shards-24k"))!;
const RATE = 24000, FRAME = 1920, HZ = RATE / FRAME; // 12.5 Hz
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
  const a = decodeFlac(new Uint8Array(await Bun.file(join(SRC, conv + ".a.flac")).arrayBuffer())).data[0];
  const b = decodeFlac(new Uint8Array(await Bun.file(join(SRC, conv + ".b.flac")).arrayBuffer())).data[0];
  const words: Record<"a" | "b", Word[]> = { a: meta.transcripts.a.words, b: meta.transcripts.b.words };
  const frames = Math.floor(a.length / 2 / FRAME); // drop the trailing partial frame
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
    const i0 = f0 * FRAME * 2, i1 = (f0 + n) * FRAME * 2; // 48 kHz sample indices
    const ch = [decimate(a, i0, i1, 2), decimate(b, i0, i1, 2)];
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
}
console.log(JSON.stringify({ conversations: convs.length, shards: total, out: OUT }));
