#!/usr/bin/env bun
// Open Yap 1K sample loader (CC-BY-4.0, 16 conversations, ~8.9 h, 48 kHz, one speaker per FLAC).
//
//   bun open-yap.ts fetch [--out DIR, default ~/.cache/live-voice/open-yap-sample] [--only conv_x,conv_y] [--with-preview] [--json-only]
//   bun open-yap.ts check [--out DIR]
//   bun open-yap.ts gaps [--out DIR]   (needs only the JSON: fetch --json-only)
//
// fetch: uses the pinned tar layout to download only the members it needs
//        (a.flac, b.flac, json; previews are skipped by default). Resumable: partial files
//        continue from their size, finished files of the right size are skipped.
// check: verifies each conversation from local files (FLAC headers: 48 kHz, mono, a and b the
//        same length, length matches the metadata; word timings in range and sorted) and reports
//        speech and two-speaker overlap from the word timings. Exits 1 on any failure.

import { createWriteStream, existsSync, mkdirSync, renameSync, statSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { pipeline } from "node:stream/promises";

const REV = "b4b4a69af6ede56b387487bfc1404216e21a1748"; // dataset commit, so bytes never change under us
const TAR = `https://huggingface.co/datasets/TheAgenticDataCompany/open-yap-1k/resolve/${REV}/open-yap-1k-sample.tar`;
const TAR_BYTES = 1917085184;

const args = process.argv.slice(2);
const opt = (k: string) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : undefined; };
const OUT = opt("--out") ?? join(process.env.XDG_CACHE_HOME ?? join(homedir(), ".cache"), "live-voice", "open-yap-sample");

type Member = { name: string; offset: number; size: number };

async function range(start: number, end: number): Promise<Response> {
  for (let attempt = 0; ; attempt++) {
    try {
      const r = await fetch(TAR, { headers: { Range: `bytes=${start}-${end}` } });
      const expected = `bytes ${start}-${end}/${TAR_BYTES}`;
      const received = r.headers.get("Content-Range");
      if (r.status !== 206 || received !== expected || !r.body) {
        await r.body?.cancel();
        throw new Error(`range ${start}-${end}: HTTP ${r.status}, Content-Range ${received}`);
      }
      return r;
    } catch (e) {
      if (attempt >= 4) throw e;
      await Bun.sleep(500 * 2 ** attempt);
    }
  }
}

// Member sizes in archive order for REV, read from the 64 tar headers.
// Each conversation has a preview, speaker A, speaker B and metadata.
// Update alongside REV and TAR_BYTES when changing the pinned sample.
const SIZES: [string, number, number, number, number][] = [
  ["conv_bcff0c2a0be7", 34610349, 58510280, 43209043, 957126],
  ["conv_756ee444d825", 70715949, 120701480, 91087896, 1937410],
  ["conv_d4005da6db98", 27467181, 34155437, 27268780, 594979],
  ["conv_31bedfc99b53", 22147245, 24209988, 21767472, 445594],
  ["conv_cb37687ec915", 40927149, 75776645, 43887047, 960061],
  ["conv_0c917fc63b3b", 18934701, 13386691, 25722873, 355478],
  ["conv_10cf7f6ff081", 22031277, 15191972, 29755499, 398623],
  ["conv_e11edcca8521", 25210029, 47074390, 27011655, 583631],
  ["conv_04692967d40e", 16245549, 23190185, 10497644, 321481],
  ["conv_5a798c657bb0", 20370093, 33667724, 26672113, 545331],
  ["conv_2e4aec4666d8", 16040109, 21094901, 10699842, 339442],
  ["conv_aa4777220a1e", 57672621, 102193419, 72228704, 1505998],
  ["conv_b98b64206aee", 16246701, 21776533, 11756233, 342391],
  ["conv_31982da49c73", 43595949, 84445664, 44908352, 1128646],
  ["conv_14f897f75018", 22434093, 20800343, 26055706, 451996],
  ["conv_f5c0b02f01e2", 59291565, 98973868, 83419992, 1128396],
];

function indexTar(): Member[] {
  const out: Member[] = [];
  let offset = 0;
  for (const [id, ...sizes] of SIZES) {
    for (const [i, ext] of ["preview.mp3", "a.flac", "b.flac", "json"].entries()) {
      const size = sizes[i];
      out.push({ name: id + "." + ext, offset: offset + 512, size });
      offset += 512 + Math.ceil(size / 512) * 512;
    }
  }
  if (offset + 1024 !== TAR_BYTES) throw new Error("Open Yap member sizes do not match the pinned tar");
  return out;
}

async function download(m: Member, dir: string) {
  const dest = join(dir, m.name);
  if (existsSync(dest) && statSync(dest).size === m.size) return "kept";
  const part = dest + ".part";
  for (let attempt = 0; ; attempt++) {
    const have = existsSync(part) ? statSync(part).size : 0;
    if (have > m.size) throw new Error(`${part} is larger than ${m.size} bytes; delete it`);
    try {
      if (have < m.size) {
        const r = await range(m.offset + have, m.offset + m.size - 1);
        await pipeline(r.body!, createWriteStream(part, { flags: "a" }));
      }
      if (statSync(part).size !== m.size) throw new Error(`short read on ${m.name}`);
      renameSync(part, dest);
      return have ? "resumed" : "fetched";
    } catch (e) {
      if (attempt >= 4) throw e;
      console.error(`retry ${attempt + 1} ${m.name}: ${(e as Error).message}`);
    }
  }
}

async function cmdFetch() {
  mkdirSync(OUT, { recursive: true });
  const only = opt("--only")?.split(",");
  const members = indexTar().filter((m) =>
    (args.includes("--with-preview") || !m.name.endsWith(".preview.mp3")) &&
    (!args.includes("--json-only") || m.name.endsWith(".json")) &&
    (!only || only.some((k) => m.name.startsWith(k + "."))));
  const total = members.reduce((s, m) => s + m.size, 0);
  console.error(`${members.length} files, ${(total / 2 ** 30).toFixed(2)} GiB -> ${OUT}/`);
  const t0 = performance.now();
  const queue = [...members];
  const counts: Record<string, number> = {};
  await Promise.all(Array.from({ length: 4 }, async () => {
    for (let m; (m = queue.shift()); ) {
      const how = await download(m, OUT);
      counts[how] = (counts[how] ?? 0) + 1;
      console.error(`${how.padEnd(7)} ${m.name}`);
    }
  }));
  console.error(`done in ${((performance.now() - t0) / 1000).toFixed(0)} s`, counts);
}

// FLAC STREAMINFO is always the first metadata block: fixed offsets from the start of the file.
async function flacInfo(path: string) {
  const b = new Uint8Array(await Bun.file(path).slice(0, 42).arrayBuffer());
  if (new TextDecoder().decode(b.subarray(0, 4)) !== "fLaC" || (b[4] & 0x7f) !== 0) throw new Error(`${path}: no STREAMINFO`);
  const rate = (b[18] << 12) | (b[19] << 4) | (b[20] >> 4);
  const channels = ((b[20] >> 1) & 7) + 1;
  const bits = (((b[20] & 1) << 4) | (b[21] >> 4)) + 1;
  const samples = (b[21] & 0xf) * 2 ** 32 + new DataView(b.buffer).getUint32(22);
  return { rate, channels, bits, samples };
}

type Span = [number, number];
function merge(spans: Span[]): Span[] {
  const s = spans.slice().sort((x, y) => x[0] - y[0]);
  const out: Span[] = [];
  for (const [a, b] of s) {
    const last = out[out.length - 1];
    if (last && a <= last[1]) last[1] = Math.max(last[1], b);
    else out.push([a, b]);
  }
  return out;
}
const length = (s: Span[]) => s.reduce((t, [a, b]) => t + b - a, 0);
function intersect(x: Span[], y: Span[]): Span[] {
  const out: Span[] = [];
  for (let i = 0, j = 0; i < x.length && j < y.length; ) {
    const a = Math.max(x[i][0], y[j][0]), b = Math.min(x[i][1], y[j][1]);
    if (a < b) out.push([a, b]);
    if (x[i][1] < y[j][1]) i++; else j++;
  }
  return out;
}

async function cmdCheck() {
  const keys = !existsSync(OUT) ? [] : [...new Bun.Glob("*.json").scanSync(OUT)].map((f) => f.slice(0, -5)).sort();
  if (!keys.length) { console.error(`no conversations in ${OUT}/; run fetch first`); process.exit(1); }
  const rows: any[] = [];
  const fails: string[] = [];
  for (const key of keys) {
    const fail = (why: string) => fails.push(`${key}: ${why}`);
    const meta = await Bun.file(join(OUT, key + ".json")).json();
    const dur: number = meta.duration_seconds;
    const info: Record<string, Awaited<ReturnType<typeof flacInfo>>> = {};
    for (const side of ["a", "b"]) {
      const f = join(OUT, `${key}.${side}.flac`);
      if (!existsSync(f)) { fail(`missing ${side}.flac`); continue; }
      const i = (info[side] = await flacInfo(f));
      if (i.rate !== meta.sample_rate || i.channels !== 1) fail(`${side}: ${i.rate} Hz x${i.channels}, metadata says ${meta.sample_rate} Hz mono`);
      if (i.bits !== 16) fail(`${side}: ${i.bits}-bit FLAC, expected 16-bit`);
      if (Math.abs(i.samples / i.rate - dur) > 0.01) fail(`${side}: ${(i.samples / i.rate).toFixed(3)} s vs metadata ${dur.toFixed(3)} s`);
    }
    if (info.a && info.b && info.a.samples !== info.b.samples) fail(`a has ${info.a.samples} samples, b has ${info.b.samples}`);
    const speech: Record<string, Span[]> = {};
    let words = 0, fillers = 0;
    for (const side of ["a", "b"]) {
      const ws: { start: number; end: number; type: string }[] = meta.transcripts?.[side]?.words ?? [];
      if (!ws.length) fail(`${side}: no word timings`);
      for (let k = 0; k < ws.length; k++) {
        const w = ws[k];
        if (!(w.start >= 0 && w.end >= w.start && w.end <= dur + 0.5)) { fail(`${side}: word ${k} at ${w.start}-${w.end} outside 0-${dur.toFixed(1)} s`); break; }
        if (k && w.start < ws[k - 1].start) { fail(`${side}: words out of order at ${k}`); break; }
      }
      words += ws.length;
      fillers += ws.filter((w) => w.type === "filler").length;
      speech[side] = merge(ws.map((w) => [w.start, w.end] as Span));
    }
    const both = intersect(speech.a, speech.b);
    rows.push({
      key, minutes: +(dur / 60).toFixed(1), words, fillers,
      speech_a_s: Math.round(length(speech.a)), speech_b_s: Math.round(length(speech.b)),
      overlap_s: Math.round(length(both)),
      overlap_pct_of_speech: +((100 * length(both)) / length(merge([...speech.a, ...speech.b]))).toFixed(1),
    });
  }
  console.table(rows);
  const hours = rows.reduce((s, r) => s + r.minutes, 0) / 60;
  const ov = rows.reduce((s, r) => s + r.overlap_s, 0);
  console.log(JSON.stringify({ conversations: rows.length, hours: +hours.toFixed(2), overlap_s: ov, failures: fails }, null, 1));
  if (fails.length) process.exit(1);
}

// Floor-transfer offset: the next speaker's start minus the previous speaker's end (negative = overlap).
// Words closer than 200 ms join one unit; a unit of <= 2 words within <= 1 s is a backchannel and never takes the floor.
async function cmdGaps() {
  const keys = !existsSync(OUT) ? [] : [...new Bun.Glob("*.json").scanSync(OUT)].map((f) => f.slice(0, -5)).sort();
  if (!keys.length) { console.error(`no conversations in ${OUT}/; run fetch --json-only first`); process.exit(1); }
  const all: number[] = [], convMedians: number[] = [];
  const median = (xs: number[]) => { const s = xs.slice().sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
  for (const key of keys) {
    const meta = await Bun.file(join(OUT, key + ".json")).json();
    const units: { s: number; e: number; side: string }[] = [];
    for (const side of ["a", "b"]) {
      let u: { s: number; e: number; n: number } | undefined;
      const flush = () => { if (u && !(u.n <= 2 && u.e - u.s <= 1)) units.push({ s: u.s, e: u.e, side }); };
      for (const w of meta.transcripts[side].words as { start: number; end: number }[]) {
        if (u && w.start - u.e < 0.2) { u.e = Math.max(u.e, w.end); u.n++; }
        else { flush(); u = { s: w.start, e: w.end, n: 1 }; }
      }
      flush();
    }
    units.sort((x, y) => x.s - y.s);
    const last: Record<string, { e: number }> = {}, offs: number[] = [];
    let prev = "";
    for (const u of units) {
      const other = u.side === "a" ? "b" : "a";
      // A unit wholly inside the other side's speech is not a floor transfer.
      if (prev === other && last[other]) {
        if (last[other].e > u.e) continue;
        offs.push(u.s - last[other].e);
      }
      last[u.side] = u; prev = u.side;
    }
    all.push(...offs);
    if (offs.length) convMedians.push(median(offs));
  }
  const ms = (x: number) => Math.round(1000 * x);
  const pct = (f: (x: number) => boolean) => +((100 * all.filter(f).length) / all.length).toFixed(1);
  console.log(JSON.stringify({
    conversations: keys.length, transitions: all.length,
    median_ms: ms(median(all)), gaps_only_median_ms: ms(median(all.filter((x) => x > 0))),
    median_of_conversation_medians_ms: ms(median(convMedians)),
    overlapped_pct: pct((x) => x < 0), over_940ms_pct: pct((x) => x > 0.94),
  }, null, 1));
}

const cmd = args[0];
if (cmd === "fetch") await cmdFetch();
else if (cmd === "check") await cmdCheck();
else if (cmd === "gaps") await cmdGaps();
else { console.error("usage: bun open-yap.ts fetch|check|gaps [--out DIR] [--only conv_x,...] [--with-preview] [--json-only]"); process.exit(2); }
