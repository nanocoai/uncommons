#!/usr/bin/env bun
// Speech-separation benchmark on real conversational overlap (Open Yap sample, CC-BY-4.0).
// Each conversation has one clean track per speaker, so a+b is a natural two-speaker mixture with
// exact references. Clips are cut around word-timed overlap and labelled backchannel or overlap.
//
//   bun sep-bench.ts build  [--src DIR] [--out DIR] [--rate 16000] [--per-conv 30|all] [--only conv_x,conv_y]
//   bun sep-bench.ts score  --est DIR [--out DIR]     # DIR holds <clip>.s1.wav and <clip>.s2.wav
//   bun sep-bench.ts baseline mixture|oracle-irm [--out DIR]
//
// --src defaults to the open-yap.ts fetch dir. Output: DIR/clips/<id>.{mix,a,b}.wav + DIR/clips.json.
// Scores are permutation-invariant SI-SDR and SI-SDRi (vs. the unprocessed mixture), on the whole
// clip and on the overlap regions alone, aggregated by kind.

import { closeSync, existsSync, mkdirSync, openSync, readSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { openFlacStream, type FlacStream } from "./flac.ts";

const args = process.argv.slice(2);
const opt = (k: string, d?: string) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const CACHE = join(process.env.XDG_CACHE_HOME ?? join(homedir(), ".cache"), "live-voice");
const SRC = opt("--src", join(CACHE, "open-yap-sample"))!;
const OUT = opt("--out", join(CACHE, "sep-bench"))!;

export type Span = [number, number];
type Clip = { id: string; conv: string; start: number; end: number; kind: "backchannel" | "overlap"; overlaps: Span[]; mix_level_db: number };

// ---- spans ----
export function merge(spans: Span[], gap = 0): Span[] {
  const out: Span[] = [];
  for (const [a, b] of spans.slice().sort((x, y) => x[0] - y[0])) {
    const last = out[out.length - 1];
    if (last && a <= last[1] + gap) last[1] = Math.max(last[1], b); else out.push([a, b]);
  }
  return out;
}
export function intersect(x: Span[], y: Span[]): Span[] {
  const out: Span[] = [];
  for (let i = 0, j = 0; i < x.length && j < y.length; ) {
    const a = Math.max(x[i][0], y[j][0]), b = Math.min(x[i][1], y[j][1]);
    if (a < b) out.push([a, b]);
    if (x[i][1] < y[j][1]) i++; else j++;
  }
  return out;
}
const subtract = (x: Span[], y: Span[]): Span[] => x.flatMap(([a, b]) => {
  let segs: Span[] = [[a, b]];
  for (const [c, d] of y) segs = segs.flatMap(([s, e]) => (d <= s || c >= e ? [[s, e]] : [...(c > s ? [[s, c]] : []), ...(d < e ? [[d, e]] : [])]) as Span[]);
  return segs;
});

// ---- wav ----
export function wav(chs: Float32Array | Float32Array[], rate: number): Uint8Array {
  const c = Array.isArray(chs) ? chs : [chs], n = c[0].length, nc = c.length, bytes = n * nc * 2;
  const b = new ArrayBuffer(44 + bytes), v = new DataView(b);
  const s = (o: number, t: string) => [...t].forEach((ch, i) => v.setUint8(o + i, ch.charCodeAt(0)));
  s(0, "RIFF"); v.setUint32(4, 36 + bytes, true); s(8, "WAVEfmt "); v.setUint32(16, 16, true);
  v.setUint16(20, 1, true); v.setUint16(22, nc, true); v.setUint32(24, rate, true); v.setUint32(28, rate * nc * 2, true);
  v.setUint16(32, nc * 2, true); v.setUint16(34, 16, true); s(36, "data"); v.setUint32(40, bytes, true);
  for (let i = 0, o = 44; i < n; i++) for (let k = 0; k < nc; k++, o += 2) v.setInt16(o, Math.max(-32768, Math.min(32767, Math.round(c[k][i] * 32768))), true);
  return new Uint8Array(b);
}
async function readWav(path: string): Promise<{ x: Float32Array; rate: number }> {
  const buf = new Uint8Array(await Bun.file(path).arrayBuffer()), v = new DataView(buf.buffer);
  let p = 12, fmt = 0, ch = 0, rate = 0, bits = 0;
  while (p + 8 <= buf.length) {
    const id = new TextDecoder().decode(buf.subarray(p, p + 4)), len = v.getUint32(p + 4, true);
    if (id === "fmt ") {
      fmt = v.getUint16(p + 8, true); ch = v.getUint16(p + 10, true); rate = v.getUint32(p + 12, true); bits = v.getUint16(p + 22, true);
      if (fmt === 0xfffe) { // WAVE_FORMAT_EXTENSIBLE: SubFormat must be {Data1}-0000-0010-8000-00AA00389B71
        const tail = len >= 40 ? Array.from(buf.subarray(p + 36, p + 48), (b) => b.toString(16).padStart(2, "0")).join("") : "";
        fmt = tail === "00001000800000aa00389b71" ? v.getUint32(p + 32, true) : -1;
      }
    }
    if (id === "data") {
      const B = bits / 8, d = p + 8;
      const read: ((o: number) => number) | undefined =
        fmt === 3 && bits === 32 ? (o) => v.getFloat32(o, true)
        : fmt === 3 && bits === 64 ? (o) => v.getFloat64(o, true)
        : fmt !== 1 ? undefined
        : bits === 8 ? (o) => (v.getUint8(o) - 128) / 128
        : bits === 16 ? (o) => v.getInt16(o, true) / 32768
        : bits === 24 ? (o) => ((v.getUint8(o) | (v.getUint8(o + 1) << 8) | (v.getInt8(o + 2) << 16))) / 2 ** 23
        : bits === 32 ? (o) => v.getInt32(o, true) / 2 ** 31
        : undefined;
      if (!read || ch < 1) throw new Error(`${path}: unsupported WAV (format ${fmt}, ${bits}-bit, ${ch} ch)`);
      const n = Math.floor(Math.min(len, buf.length - d) / B / ch), x = new Float32Array(n); // clamp: streamed WAVs may write len = 0xFFFFFFFF
      if (n === 0) throw new Error(`${path}: empty WAV data chunk`);
      for (let i = 0; i < n; i++) x[i] = read(d + i * ch * B); // first channel only
      return { x, rate };
    }
    p += 8 + len + (len & 1);
  }
  throw new Error(`${path}: no data chunk`);
}

// ---- resampling: integer-factor decimation with a windowed-sinc lowpass ----
function blackmanSincKernel(f: number): Float32Array {
  const half = 16 * f, fc = 0.45 / f, h = new Float32Array(2 * half + 1);
  for (let k = -half; k <= half; k++) {
    const w = 0.42 + 0.5 * Math.cos((Math.PI * k) / half) + 0.08 * Math.cos((2 * Math.PI * k) / half); // Blackman
    h[k + half] = (k ? Math.sin(2 * Math.PI * fc * k) / (Math.PI * k) : 2 * fc) * w;
  }
  return h;
}

export function decimate(src: Int16Array | Int32Array, from: number, to: number, f: number): Float32Array {
  const n = Math.floor((to - from) / f), out = new Float32Array(n);
  if (f === 1) { for (let i = 0; i < n; i++) out[i] = (src[from + i] ?? 0) / 32768; return out; }
  const half = 16 * f, h = blackmanSincKernel(f);
  for (let i = 0; i < n; i++) {
    const c = from + i * f;
    let s = 0;
    for (let k = -half; k <= half; k++) { const j = c + k; if (j >= 0 && j < src.length) s += h[k + half] * src[j]; }
    out[i] = s / 32768;
  }
  return out;
}

// Streaming 20 ms (960-sample) frame-level collector matching medDb() bit-for-bit over sorted spans.
class SpanLevelCursor {
  private spanIdx = 0;
  nextFrame = -1;
  private spanLimit = 0;
  readonly levels: number[] = [];

  constructor(private readonly spans: Span[], private readonly trackSamples: number) {
    this.advanceSpan();
  }

  private advanceSpan(): void {
    this.nextFrame = -1;
    while (this.spanIdx < this.spans.length) {
      const [a, b] = this.spans[this.spanIdx++]!;
      const start = Math.ceil(a * 50) * 960;
      const limit = Math.min(this.trackSamples, b * 48000);
      if (start + 960 <= limit) {
        this.nextFrame = start;
        this.spanLimit = limit;
        return;
      }
    }
  }

  drain(buf: Int32Array, bufStart: number, bufEnd: number): void {
    while (this.nextFrame >= 0 && this.nextFrame + 960 <= bufEnd) {
      const off = this.nextFrame - bufStart;
      let e = 0;
      for (let j = 0; j < 960; j++) {
        const v = buf[off + j]!;
        e += v * v;
      }
      this.levels.push(10 * Math.log10(e / 960 + 1e-3));
      this.nextFrame += 960;
      if (this.nextFrame + 960 > this.spanLimit) this.advanceSpan();
    }
  }

  median(): number {
    return this.levels.sort((p, q) => p - q)[this.levels.length >> 1] ?? NaN;
  }
}

// Single-pass streaming FLAC track reader for sep-bench build: computes exact 20 ms crosstalk medians
// and decimated clips in ascending order with bounded ~16-32 KiB sample buffering (bit-exact vs decodeFlac).
export class StreamingSepTrack {
  private buf = new Int32Array(16384);
  private bufStart = 0;
  private bufLen = 0;
  private eof = false;
  private readonly half: number;
  private readonly h: Float32Array | null;
  private readonly cursorA: SpanLevelCursor;
  private readonly cursorB: SpanLevelCursor;

  constructor(private readonly stream: FlacStream, private readonly f: number, spansA: Span[], spansB: Span[]) {
    this.half = f === 1 ? 0 : 16 * f;
    this.h = f === 1 ? null : blackmanSincKernel(f);
    this.cursorA = new SpanLevelCursor(spansA, stream.info.samples);
    this.cursorB = new SpanLevelCursor(spansB, stream.info.samples);
  }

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

  private prune(clipFloor: number): void {
    const availEnd = this.bufStart + this.bufLen;
    this.cursorA.drain(this.buf, this.bufStart, availEnd);
    this.cursorB.drain(this.buf, this.bufStart, availEnd);
    let keep = clipFloor;
    if (this.cursorA.nextFrame >= 0 && this.cursorA.nextFrame < keep) keep = this.cursorA.nextFrame;
    if (this.cursorB.nextFrame >= 0 && this.cursorB.nextFrame < keep) keep = this.cursorB.nextFrame;
    if (keep > this.bufStart) {
      const drop = Math.min(this.bufLen, keep - this.bufStart);
      if (drop < this.bufLen) this.buf.copyWithin(0, drop, this.bufLen);
      this.bufStart += drop;
      this.bufLen -= drop;
    }
  }

  private pumpTo(needEnd: number, clipFloor: number): void {
    while (!this.eof && this.bufStart + this.bufLen < needEnd) {
      const frame = this.stream.nextFrame();
      if (frame === null) {
        this.eof = true;
        break;
      }
      this.append(frame.channels[0]!, frame.count);
      this.prune(clipFloor);
    }
  }

  readClip(from: number, to: number): Float32Array {
    const f = this.f, half = this.half, h = this.h;
    const n = Math.floor((to - from) / f), out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const c = from + i * f;
      const clipFloor = Math.max(0, c - half);
      this.pumpTo(c + half + 1, clipFloor);
      const availEnd = this.bufStart + this.bufLen;
      if (h === null) {
        out[i] = c >= 0 && c < availEnd ? this.buf[c - this.bufStart]! / 32768 : 0;
        continue;
      }
      let s = 0;
      const buf = this.buf;
      if (c >= half && c + half < availEnd) {
        const base = c - this.bufStart - half;
        for (let t = 0; t < h.length; t++) s += h[t]! * buf[base + t]!;
      } else {
        for (let k = -half; k <= half; k++) {
          const j = c + k;
          if (j >= 0 && j < availEnd) s += h[k + half]! * buf[j - this.bufStart]!;
        }
      }
      out[i] = s / 32768;
    }
    this.prune(Math.max(0, to - half));
    return out;
  }

  finish(): [number, number] {
    while (!this.eof) {
      const frame = this.stream.nextFrame();
      if (frame === null) {
        this.eof = true;
        break;
      }
      this.append(frame.channels[0]!, frame.count);
      this.prune(this.bufStart + this.bufLen);
    }
    this.prune(this.bufStart + this.bufLen);
    return [this.cursorA.median(), this.cursorB.median()];
  }
}

// ---- build ----
async function cmdBuild() {
  const rate = +opt("--rate", "16000")!, perConv = opt("--per-conv", "30")!;
  if (!Number.isSafeInteger(rate) || rate <= 0 || 48000 % rate) throw new Error("--rate must divide 48000 (e.g. 8000, 16000, 24000, 48000)");
  const f = 48000 / rate;
  if (!existsSync(SRC)) throw new Error(`no ${SRC}; run: bun open-yap.ts fetch`);
  mkdirSync(join(OUT, "clips"), { recursive: true });
  const only = opt("--only")?.split(",").map((s: string) => s.trim()).filter(Boolean);
  const convs = [...new Bun.Glob("*.json").scanSync(SRC)].map((x) => x.slice(0, -5)).filter((c) => !only || only.includes(c)).sort();
  const clips: Clip[] = [], crosstalk: Record<string, { a_in_b_db: number; b_in_a_db: number }> = {};
  for (const conv of convs) {
    const meta = await Bun.file(join(SRC, conv + ".json")).json();
    const words: Record<string, { start: number; end: number; type: string }[]> = { a: meta.transcripts.a.words, b: meta.transcripts.b.words };
    const sp = { a: merge(words.a.map((w) => [w.start, w.end] as Span)), b: merge(words.b.map((w) => [w.start, w.end] as Span)) };
    const ov = merge(intersect(sp.a, sp.b), 0.3).filter(([a, b]) => b - a >= 0.25);
    // windows: overlap +-1 s context, at most 6 s, non-overlapping
    const wins: { s: number; e: number; regions: Span[] }[] = [];
    for (const [a, b] of ov) {
      let s = Math.max(0, a - 1), e = Math.min(meta.duration_seconds, b + 1);
      if (e - s > 6) { const c = (a + b) / 2; s = Math.max(0, c - 3); e = s + 6; }
      if (wins.length && s < wins[wins.length - 1].e) continue;
      wins.push({ s, e, regions: intersect(ov, [[s, e]]) });
    }
    const pick = perConv === "all" || wins.length <= +perConv ? wins
      : Array.from({ length: +perConv }, (_, i) => wins[Math.floor(((i + 0.5) * wins.length) / +perConv)]);
    // crosstalk: median 20 ms frame level of each track while only the OTHER speaker talks, minus its
    // median while its own speaker talks. Medians, because untranscribed laughter dominates a mean.
    const onlyA = subtract(sp.a, sp.b), onlyB = subtract(sp.b, sp.a);
    const db = (x: number, y: number) => +(x - y).toFixed(1);
    const fdA = openSync(join(SRC, conv + ".a.flac"), "r");
    let fdB = -1;
    try {
      fdB = openSync(join(SRC, conv + ".b.flac"), "r");
      const streamA = openFlacStream((dst, off, len) => readSync(fdA, dst, off, len, null));
      const streamB = openFlacStream((dst, off, len) => readSync(fdB, dst, off, len, null));
      if (streamA.info.rate !== 48000 || streamB.info.rate !== 48000) {
        throw new Error(`${conv}: FLAC rates ${streamA.info.rate}/${streamB.info.rate} Hz, expected 48000`);
      }
      const trackA = new StreamingSepTrack(streamA, f, onlyA, onlyB);
      const trackB = new StreamingSepTrack(streamB, f, onlyA, onlyB);
      for (const w of pick) {
        const i0 = Math.floor(w.s * 48000), i1 = Math.floor(w.e * 48000);
        const a = trackA.readClip(i0, i1), b = trackB.readClip(i0, i1), mix = a.map((v, i) => v + b[i]);
        const id = `${conv}_${Math.round(w.s * 1000).toString().padStart(7, "0")}`;
        // backchannel: in every overlap region, one side says <=2 words inside a speech run of <=1 s
        const isBc = w.regions.every(([s, e]) => (["a", "b"] as const).some((k) => {
          const inside = words[k].filter((x) => x.end > s && x.start < e).length;
          const run = sp[k].find(([p, q]) => q > s && p < e);
          return inside <= 2 && run !== undefined && run[1] - run[0] <= 1.0;
        }));
        const energy = (x: Float32Array) => x.reduce((t, v) => t + v * v, 0);
        clips.push({ id, conv, start: +w.s.toFixed(3), end: +w.e.toFixed(3), kind: isBc ? "backchannel" : "overlap",
          overlaps: w.regions.map(([s, e]) => [+(s - w.s).toFixed(3), +(e - w.s).toFixed(3)] as Span),
          mix_level_db: +(10 * Math.log10(energy(a) / energy(b))).toFixed(1) });
        for (const [k, x] of [["mix", mix], ["a", a], ["b", b]] as const) await Bun.write(join(OUT, "clips", `${id}.${k}.wav`), wav(x, rate));
      }
      const [aOnlyA, aOnlyB] = trackA.finish();
      const [bOnlyA, bOnlyB] = trackB.finish();
      crosstalk[conv] = { a_in_b_db: db(bOnlyA, bOnlyB), b_in_a_db: db(aOnlyB, aOnlyA) };
      console.error(`${conv}: ${ov.length} overlap regions, ${wins.length} windows, kept ${pick.length}; crosstalk a->b ${crosstalk[conv].a_in_b_db} dB, b->a ${crosstalk[conv].b_in_a_db} dB`);
    } finally {
      closeSync(fdA);
      if (fdB >= 0) closeSync(fdB);
    }
  }
  await Bun.write(join(OUT, "clips.json"), JSON.stringify({ source: "open-yap-1k sample @ b4b4a69", rate, clips, crosstalk }, null, 1));
  const kinds = clips.reduce((m, c) => ((m[c.kind] = (m[c.kind] ?? 0) + 1), m), {} as Record<string, number>);
  console.log(JSON.stringify({ clips: clips.length, kinds, seconds: Math.round(clips.reduce((s, c) => s + c.end - c.start, 0)), rate }));
}

// ---- scoring ----
export function siSdr(est: Float32Array, ref: Float32Array, idx?: number[]): number {
  const take = (x: Float32Array) => (idx ? Float64Array.from(idx, (i) => x[i] ?? 0) : Float64Array.from(x));
  const e = take(est), s = take(ref);
  const me = e.reduce((t, v) => t + v, 0) / e.length, ms = s.reduce((t, v) => t + v, 0) / s.length;
  let es = 0, ss = 0;
  for (let i = 0; i < e.length; i++) { e[i] -= me; s[i] -= ms; es += e[i] * s[i]; ss += s[i] * s[i]; }
  // Keep failed or exact estimates finite for aggregation. An absolute energy
  // epsilon would reward silence and change the score when gain changes.
  const limitDb = 120;
  if (es === 0) return -limitDb;
  const alpha = es / ss;
  let t = 0, n = 0;
  for (let i = 0; i < e.length; i++) { const tv = alpha * s[i]; t += tv * tv; n += (e[i] - tv) ** 2; }
  return Math.max(-limitDb, Math.min(limitDb, 10 * Math.log10(t / n)));
}

type Row = { id: string; kind: string; clip: number; clip_i: number; ovl: number; ovl_i: number };
async function scoreAll(estimate: (c: Clip, mix: Float32Array, a: Float32Array, b: Float32Array, rate: number) => Promise<[Float32Array, Float32Array]>) {
  const { clips, rate } = (await Bun.file(join(OUT, "clips.json")).json()) as { clips: Clip[]; rate: number };
  const rows: Row[] = [];
  for (const c of clips) {
    const ld = async (k: string) => (await readWav(join(OUT, "clips", `${c.id}.${k}.wav`))).x;
    const [mix, a, b] = [await ld("mix"), await ld("a"), await ld("b")];
    const [s1, s2] = await estimate(c, mix, a, b, rate);
    const idx = c.overlaps.flatMap(([s, e]) => Array.from({ length: Math.round((e - s) * rate) }, (_, i) => Math.round(s * rate) + i)).filter((i) => i < a.length);
    const perm = (p: Float32Array, q: Float32Array, ix?: number[]) => (siSdr(p, a, ix) + siSdr(q, b, ix)) / 2;
    const swap = perm(s2, s1) > perm(s1, s2); // permutation chosen on the whole clip
    const [ea, eb] = swap ? [s2, s1] : [s1, s2];
    const clip = perm(ea, eb), ovl = perm(ea, eb, idx);
    const mClip = (siSdr(mix, a) + siSdr(mix, b)) / 2, mOvl = (siSdr(mix, a, idx) + siSdr(mix, b, idx)) / 2;
    rows.push({ id: c.id, kind: c.kind, clip, clip_i: clip - mClip, ovl, ovl_i: ovl - mOvl });
  }
  const agg = (rs: Row[]) => {
    const m = (k: keyof Row) => +(rs.reduce((t, r) => t + (r[k] as number), 0) / rs.length).toFixed(2);
    return { n: rs.length, si_sdr: m("clip"), si_sdri: m("clip_i"), overlap_si_sdr: m("ovl"), overlap_si_sdri: m("ovl_i") };
  };
  const summary = { all: agg(rows), backchannel: agg(rows.filter((r) => r.kind === "backchannel")), overlap: agg(rows.filter((r) => r.kind === "overlap")) };
  console.table(summary);
  return { summary, rows };
}

// oracle ideal ratio mask on the mixture STFT: an upper bound for mask-based separators
function fft(re: Float64Array, im: Float64Array, inv = false) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = ((inv ? 2 : -2) * Math.PI) / len, wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k, b = a + len / 2, tr = re[b] * cr - im[b] * ci, ti = re[b] * ci + im[b] * cr;
        re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
        const nr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = nr;
      }
    }
  }
}
export function irm(mix: Float32Array, a: Float32Array, b: Float32Array, rate: number): [Float32Array, Float32Array] {
  const N = 1 << Math.round(Math.log2(rate * 0.032)), H = N / 4, w = Float64Array.from({ length: N }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N));
  const oa = new Float64Array(mix.length + N), ob = new Float64Array(mix.length + N), norm = new Float64Array(mix.length + N);
  for (let t = -N + H; t < mix.length; t += H) {
    const spec = (x: Float32Array) => { const re = new Float64Array(N), im = new Float64Array(N); for (let i = 0; i < N; i++) re[i] = (x[t + i] ?? 0) * w[i]; fft(re, im); return [re, im]; };
    const [mr, mi] = spec(mix), [ar, ai] = spec(a), [br, bi] = spec(b);
    for (const [out, m] of [[oa, (k: number) => Math.hypot(ar[k], ai[k])], [ob, (k: number) => Math.hypot(br[k], bi[k])]] as const) {
      const re = new Float64Array(N), im = new Float64Array(N);
      for (let k = 0; k < N; k++) { const g = m(k) / (Math.hypot(ar[k], ai[k]) + Math.hypot(br[k], bi[k]) + 1e-9); re[k] = mr[k] * g; im[k] = mi[k] * g; }
      fft(re, im, true);
      for (let i = 0; i < N; i++) if (t + i >= 0) out[t + i] += (re[i] / N) * w[i];
    }
    for (let i = 0; i < N; i++) if (t + i >= 0) norm[t + i] += w[i] * w[i];
  }
  const fin = (o: Float64Array) => Float32Array.from({ length: mix.length }, (_, i) => o[i] / (norm[i] || 1));
  return [fin(oa), fin(ob)];
}

const cmd = args[0];
if (!import.meta.main) {}
else if (cmd === "build") await cmdBuild();
else if (cmd === "score") {
  const est = opt("--est");
  if (!est) throw new Error("--est DIR required");
  const r = await scoreAll(async (c, mix, _a, _b, rate) => {
    const ld = async (k: string) => { const w = await readWav(join(est, `${c.id}.${k}.wav`)); if (w.rate !== rate) throw new Error(`${c.id}.${k}: ${w.rate} Hz, expected ${rate}`); return Float32Array.from({ length: mix.length }, (_, i) => w.x[i] ?? 0); };
    return [await ld("s1"), await ld("s2")];
  });
  await Bun.write(join(est, "scores.json"), JSON.stringify(r, null, 1));
} else if (cmd === "baseline") {
  const which = args[1];
  if (which !== "mixture" && which !== "oracle-irm") throw new Error("baseline mixture|oracle-irm");
  const r = await scoreAll(async (_c, mix, a, b, rate) => (which === "mixture" ? [mix, mix] : irm(mix, a, b, rate)));
  await Bun.write(join(OUT, `baseline-${which}.json`), JSON.stringify(r.summary, null, 1));
} else { console.error("usage: bun sep-bench.ts build|score --est DIR|baseline mixture|oracle-irm"); process.exit(2); }
