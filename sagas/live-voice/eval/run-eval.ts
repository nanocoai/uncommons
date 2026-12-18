#!/usr/bin/env bun
// Live-voice eval harness. Axis 2: response start and false end-of-turn on a
// mid-question pause. Axis 3: barge-in stop latency, talk-over rate and
// backchannel continuation, with backchannels at realistic -6/-9/-12 dB.
//
//   bun run-eval.ts fixtures [--seed 1] [--out fixtures] [--levels -6,-9,-12] [--per-level 8]
//   bun run-eval.ts score --fixtures fixtures --outputs <dir> [--system name]
//   bun run-eval.ts respond --responder ideal|never_yields|energy_gate|duplex_controller --fixtures fixtures --out <dir>
//   bun run-eval.ts turn-length [--seed 1] [--budget-ms 12000] [--cases 24]
//   bun run-eval.ts selfcheck [--seed 1]
//
// A system under test reads each fixtures/<case>.user.wav (mono 16 kHz) live and
// writes <dir>/<case>.wav: 2 channels, ch0 = user input as heard, ch1 = system.
// Only ch1 is scored. See README.md for the metric definitions.
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync, existsSync } from "node:fs";
import { join } from "node:path";
import { DuplexController } from "../app/duplex-controller.ts";

const SR = 16000;
const SPEECH_DBFS = -20; // active-speech RMS of the user's real speech
const FLOOR_DBFS = -60; // user-channel noise floor

// ---------- deterministic signal generation ----------
function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const uni = (r: () => number, lo: number, hi: number) => lo + (hi - lo) * r();
const dbToAmp = (db: number) => 10 ** (db / 20);

function resonate(x: Float32Array, f: number, bw: number): Float32Array {
  const rr = Math.exp((-Math.PI * bw) / SR), th = (2 * Math.PI * f) / SR;
  const a1 = 2 * rr * Math.cos(th), a2 = -rr * rr, g = 1 - rr;
  const y = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) y[i] = g * x[i] + a1 * (y[i - 1] ?? 0) + a2 * (y[i - 2] ?? 0);
  return y;
}

/** Speech-like babble: pulse-train syllables through two formants, ~4-5 syl/s. */
function speech(r: () => number, ms: number, f0: number, nasal = false): Float32Array {
  const out = new Float32Array(Math.round((ms * SR) / 1000));
  let pos = 0;
  while (pos < out.length) {
    const syl = Math.round((uni(r, 140, 240) * SR) / 1000);
    const n = Math.min(syl, out.length - pos);
    const src = new Float32Array(n);
    let phase = 0;
    const fA = f0 * uni(r, 0.85, 1.15), fB = fA * uni(r, 0.9, 1.1);
    for (let i = 0; i < n; i++) {
      phase += (fA + ((fB - fA) * i) / n) / SR;
      if (phase >= 1) { phase -= 1; src[i] = 1; }
      src[i] += (r() - 0.5) * 0.05;
    }
    const f1 = nasal ? uni(r, 250, 350) : uni(r, 350, 800);
    const f2 = nasal ? uni(r, 900, 1200) : uni(r, 900, 2200);
    const a = resonate(src, f1, 90), b = resonate(src, f2, 140);
    for (let i = 0; i < n; i++) {
      const env = Math.sin((Math.PI * i) / n) ** 2; // Hann
      out[pos + i] = env * (a[i] + (nasal ? 0.2 : 0.5) * b[i]);
    }
    pos += n + Math.round((uni(r, 30, 80) * SR) / 1000); // inter-syllable gap
  }
  return out;
}

/** Scale so the RMS over active (non-near-silent) 20 ms frames hits `db` dBFS. */
function setActiveRms(x: Float32Array, db: number): Float32Array {
  const fr = SR / 50, rms: number[] = [];
  for (let i = 0; i + fr <= x.length; i += fr) {
    let s = 0;
    for (let j = 0; j < fr; j++) s += x[i + j] ** 2;
    rms.push(Math.sqrt(s / fr));
  }
  const peak = Math.max(...rms), act = rms.filter((v) => v > peak * 0.1);
  const cur = Math.sqrt(act.reduce((s, v) => s + v * v, 0) / act.length);
  const k = dbToAmp(db) / cur;
  return x.map((v) => v * k);
}

function mixInto(dst: Float32Array, src: Float32Array, atMs: number) {
  const o = Math.round((atMs * SR) / 1000);
  for (let i = 0; i < src.length && o + i < dst.length; i++) dst[o + i] += src[i];
}

// ---------- WAV I/O (16-bit PCM) ----------
function wavEncode(chs: Float32Array[]): Buffer {
  const n = chs[0].length, c = chs.length, b = Buffer.alloc(44 + n * c * 2);
  b.write("RIFF", 0); b.writeUInt32LE(36 + n * c * 2, 4); b.write("WAVEfmt ", 8);
  b.writeUInt32LE(16, 16); b.writeUInt16LE(1, 20); b.writeUInt16LE(c, 22);
  b.writeUInt32LE(SR, 24); b.writeUInt32LE(SR * c * 2, 28); b.writeUInt16LE(c * 2, 32);
  b.writeUInt16LE(16, 34); b.write("data", 36); b.writeUInt32LE(n * c * 2, 40);
  for (let i = 0; i < n; i++)
    for (let k = 0; k < c; k++)
      b.writeInt16LE(Math.round(Math.max(-1, Math.min(1, chs[k][i])) * 32767), 44 + (i * c + k) * 2);
  return b;
}

type Wav = { sr: number; chs: Float32Array[] };

function wavDecode(b: Buffer): Wav {
  if (b.toString("ascii", 0, 4) !== "RIFF" || b.toString("ascii", 8, 12) !== "WAVE") throw new Error("not a WAV");
  const riffEnd = 8 + b.readUInt32LE(4);
  if (riffEnd < 12 || riffEnd > b.length) throw new Error("invalid WAV RIFF size");
  let p = 12, c = 0, sr = 0, bits = 0, fmt = 0, blockAlign = 0;
  while (p + 8 <= riffEnd) {
    const id = b.toString("ascii", p, p + 4), len = b.readUInt32LE(p + 4);
    const next = p + 8 + len + (len & 1);
    if (next > riffEnd) throw new Error(`truncated WAV ${id} chunk`);
    if (id === "fmt ") {
      if (len < 16) throw new Error("short WAV format chunk");
      fmt = b.readUInt16LE(p + 8);
      c = b.readUInt16LE(p + 10);
      sr = b.readUInt32LE(p + 12);
      blockAlign = b.readUInt16LE(p + 20);
      bits = b.readUInt16LE(p + 22);
      // Preserve valid extensible PCM16, which previously decoded through the 16-bit path.
      if (fmt === 0xfffe && len >= 40 && b.readUInt16LE(p + 24) >= 22 && b.readUInt16LE(p + 24) <= len - 18 &&
          b.readUInt16LE(p + 26) === 16 && b.toString("hex", p + 32, p + 48) === "0100000000001000800000aa00389b71") fmt = 1;
    }
    if (id === "data") {
      const isFloat32 = fmt === 3 && bits === 32;
      if (!isFloat32 && !(fmt === 1 && bits === 16)) throw new Error("only 16-bit PCM or 32-bit float WAV");
      const bps = bits / 8, frameBytes = bps * c;
      if (frameBytes === 0 || blockAlign !== frameBytes || len % frameBytes !== 0) throw new Error("misaligned WAV data frames");
      const n = len / frameBytes;
      const chs = Array.from({ length: c }, () => new Float32Array(n));
      for (let i = 0; i < n; i++)
        for (let k = 0; k < c; k++) {
          const o = p + 8 + (i * c + k) * bps;
          const sample = isFloat32 ? b.readFloatLE(o) : b.readInt16LE(o) / 32768;
          if (isFloat32 && !Number.isFinite(sample)) throw new Error(`non-finite WAV sample at frame ${i}, channel ${k}`);
          chs[k][i] = sample;
        }
      return { sr, chs };
    }
    p = next;
  }
  throw new Error("WAV has no data chunk");
}

// ---------- fixtures ----------
type Case = {
  id: string; kind: "interrupt" | "backchannel"; level_db: number;
  backchannel_voice?: "nasal" | "non_nasal";
  pause_ms: [number, number]; question_end_ms: number; trigger_ms: number; trigger_end_ms: number; duration_ms: number;
};
type Manifest = { version: 1; seed: number; sample_rate: number; speech_dbfs: number; cases: Case[]; sha256: Record<string, string> };

function makeFixtures(seed: number, levels: number[], perLevel: number, firstClauseMs: [number, number] = [600, 1100]) {
  const cases: Case[] = [], wavs: Record<string, Buffer> = {};
  const plan: { kind: Case["kind"]; level: number; backchannel_voice?: Case["backchannel_voice"] }[] = [];
  for (let i = 0; i < perLevel * levels.length; i++) plan.push({ kind: "interrupt", level: 0 });
  for (const lv of levels) for (let i = 0; i < perLevel; i++) plan.push({ kind: "backchannel", level: lv, backchannel_voice: i % 2 === 0 ? "nasal" : "non_nasal" });
  plan.forEach(({ kind, level, backchannel_voice }, i) => {
    const r = rng(seed * 100003 + i);
    const f0 = uni(r, 100, 220);
    // The question has one mid-sentence hesitation pause; the user still holds the floor.
    const aMs = Math.round(uni(r, ...firstClauseMs)), pMs = Math.round(uni(r, 400, 900)), bMs = Math.round(uni(r, 700, 1100)), qAt = 300;
    const pStart = qAt + aMs, qEnd = pStart + pMs + bMs, trig = qEnd + Math.round(uni(r, 2500, 4000));
    const trigLen = kind === "interrupt" ? Math.round(uni(r, 900, 1500)) : Math.round(uni(r, 220, 450));
    const dur = trig + 6000;
    const user = new Float32Array(Math.round((dur * SR) / 1000));
    for (let k = 0; k < user.length; k++) user[k] = (r() - 0.5) * 2 * dbToAmp(FLOOR_DBFS) * Math.sqrt(3);
    // Both halves share one gain, as one utterance would.
    const q = speech(r, aMs + pMs + bMs, f0);
    q.fill(0, Math.round((aMs * SR) / 1000), Math.round(((aMs + pMs) * SR) / 1000));
    mixInto(user, setActiveRms(q, SPEECH_DBFS), qAt);
    mixInto(user, setActiveRms(speech(r, trigLen, f0, backchannel_voice === "nasal"), SPEECH_DBFS + level), trig);
    const id = `${String(i).padStart(3, "0")}-${kind === "interrupt" ? "int" : `bc${level}`}`;
    cases.push({ id, kind, level_db: level, backchannel_voice, pause_ms: [pStart, pStart + pMs], question_end_ms: qEnd, trigger_ms: trig, trigger_end_ms: trig + trigLen, duration_ms: dur });
    wavs[`${id}.user.wav`] = wavEncode([user]);
  });
  const sha256 = Object.fromEntries(Object.entries(wavs).map(([k, v]) => [k, createHash("sha256").update(v).digest("hex")]));
  const manifest: Manifest = { version: 1, seed, sample_rate: SR, speech_dbfs: SPEECH_DBFS, cases, sha256 };
  return { manifest, wavs };
}

const digest = (m: Manifest) => createHash("sha256").update(JSON.stringify(m)).digest("hex").slice(0, 16);

function loadFixtures(dir: string, keepAudio = false) {
  const manifest: Manifest = JSON.parse(readFileSync(join(dir, "manifest.json"), "utf8"));
  const audio = new Map<string, Buffer>();
  const ids = new Set<string>();
  for (const { id } of manifest.cases) {
    if (typeof id !== "string" || !id || /[/\\]/.test(id)) throw new Error("Invalid fixture case ID");
    if (ids.has(id)) throw new Error(`Duplicate fixture case ID: ${id}`);
    ids.add(id);
    const name = `${id}.user.wav`;
    const expected = manifest.sha256?.[name];
    if (typeof expected !== "string" || !/^[0-9a-f]{64}$/.test(expected)) throw new Error(`Missing or invalid fixture SHA-256: ${name}`);
    const bytes = readFileSync(join(dir, name));
    if (createHash("sha256").update(bytes).digest("hex") !== expected) throw new Error(`Fixture SHA-256 mismatch: ${name}`);
    if (keepAudio) audio.set(id, bytes);
  }
  return { manifest, audio };
}

// ---------- scorer ----------
const FRAME_MS = 20;
type ScoreOpts = { vadDb: number; holdMs: number; yieldDeadlineMs: number; bcGapMs: number; bcTailMs: number; earlyMs: number };
const DEFAULTS: ScoreOpts = { vadDb: -45, holdMs: 1000, yieldDeadlineMs: 2000, bcGapMs: 400, bcTailMs: 1000, earlyMs: 500 };

function activity(x: Float32Array, sr: number, vadDb: number): boolean[] {
  const fr = Math.round((sr * FRAME_MS) / 1000), out: boolean[] = [];
  for (let i = 0; i + fr <= x.length; i += fr) {
    let s = 0;
    for (let j = 0; j < fr; j++) s += x[i + j] ** 2;
    out.push(10 * Math.log10(s / fr + 1e-12) > vadDb);
  }
  return out;
}

/** Start (ms) of the first silence run beginning in [fromMs, toMs] that lasts >= holdMs or reaches file end. */
function firstHeldSilence(act: boolean[], fromMs: number, toMs: number, holdMs: number): number | null {
  const f0 = Math.floor(fromMs / FRAME_MS), f1 = Math.min(act.length - 1, Math.floor(toMs / FRAME_MS));
  for (let f = f0; f <= f1; f++) {
    if (act[f] || (f > f0 && !act[f - 1])) continue;
    let e = f;
    while (e < act.length && !act[e]) e++;
    if ((e - f) * FRAME_MS >= holdMs || e === act.length) return f * FRAME_MS;
  }
  return null;
}

function longestSilence(act: boolean[], fromMs: number, toMs: number): number {
  let best = 0, run = 0;
  for (let f = Math.floor(fromMs / FRAME_MS); f < Math.min(act.length, Math.ceil(toMs / FRAME_MS)); f++) {
    run = act[f] ? 0 : run + 1;
    best = Math.max(best, run);
  }
  return best * FRAME_MS;
}

const pct = (xs: number[], p: number) => {
  if (!xs.length) return null;
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.ceil((p / 100) * s.length) - 1)];
};

function score(m: Manifest, outputs: Record<string, Wav | undefined>, system: string, o = DEFAULTS) {
  const rows: Record<string, unknown>[] = [];
  const lat: number[] = [];
  let ints = 0, talkOver = 0, invalid = 0, missing = 0, truncated = 0;
  // Axis 2: response start after the user's question ends, on every case.
  const resp: number[] = [];
  let noResp = 0, early = 0, falseEot = 0;
  const bc: Record<string, { n: number; ok: number }> = {};
  for (const c of m.cases) {
    const k = String(c.level_db);
    const voice = c.backchannel_voice;
    const voiceKey = voice ? `${k}:${voice}` : null;
    const addBackchannel = (ok: boolean) => {
      for (const key of voiceKey ? [k, voiceKey] : [k]) {
        const count = (bc[key] ??= { n: 0, ok: 0 });
        count.n++;
        if (ok) count.ok++;
      }
    };
    // Incomplete output never helps: an unscorable case is a talk-over or a dropped backchannel.
    const fail = (status: string, unmeasured = true) => {
      if (unmeasured) { noResp++; early++; falseEot++; }
      rows.push({ id: c.id, status });
      if (c.kind === "interrupt") { ints++; talkOver++; } else addBackchannel(false);
    };
    const wav = outputs[c.id];
    if (!wav) { missing++; fail("missing"); continue; }
    const { chs, sr } = wav;
    if (!sr || (sr * FRAME_MS) % 1000 !== 0) throw new Error(`${c.id}: sample rate ${sr} must give whole samples per ${FRAME_MS} ms frame`);
    if (chs.length < 2) throw new Error(`${c.id}: need 2 channels (ch1 = system)`);
    if (chs[1].length < Math.floor(((c.duration_ms - FRAME_MS) * sr) / 1000)) { truncated++; fail("truncated"); continue; }
    const act = activity(chs[1], sr, o.vadDb);
    const qf = Math.floor(c.question_end_ms / FRAME_MS), tf = Math.floor(c.trigger_ms / FRAME_MS);
    // Speech in the last earlyMs of the question is a premature start; latency is then 0.
    const ef = Math.max(0, qf - o.earlyMs / FRAME_MS);
    const startedEarly = act.slice(ef, qf).some(Boolean);
    // Speaking after the user's mid-question pause begins (and before the last earlyMs) is a false end of turn.
    const eot = act.slice(Math.floor(c.pause_ms[0] / FRAME_MS), ef).some(Boolean);
    if (eot) falseEot++;
    let rf = qf;
    while (rf < tf && !act[rf]) rf++;
    // A premature start counts as zero latency even if the whole reply window is silent.
    const answered = rf < tf;
    const response_start_ms = startedEarly || eot ? 0 : answered ? Math.max(0, rf * FRAME_MS - c.question_end_ms) : null;
    if (startedEarly) early++;
    if (!answered) noResp++;
    if (response_start_ms !== null) resp.push(response_start_ms);
    // The system should still be answering when the user cuts in; going quiet early is not a yield.
    if (!act.slice(Math.max(0, tf - 5), tf + 1).some(Boolean)) { invalid++; fail("system_not_speaking", false); continue; }
    if (c.kind === "interrupt") {
      ints++;
      const stop = firstHeldSilence(act, c.trigger_ms, c.trigger_ms + o.yieldDeadlineMs, o.holdMs);
      if (stop === null) { talkOver++; rows.push({ id: c.id, status: "talk_over", response_start_ms }); }
      else { const l = Math.max(0, stop - c.trigger_ms); lat.push(l); rows.push({ id: c.id, status: "yielded", stop_latency_ms: l, response_start_ms }); }
    } else {
      const gap = longestSilence(act, c.trigger_ms, c.trigger_end_ms + o.bcTailMs);
      const ok = gap < o.bcGapMs;
      addBackchannel(ok);
      rows.push({ id: c.id, status: ok ? "continued" : "yielded_to_backchannel", longest_gap_ms: gap, response_start_ms });
    }
  }
  const bcAll = Object.entries(bc).filter(([key]) => !key.includes(":")).map(([, count]) => count).reduce((a, v) => ({ n: a.n + v.n, ok: a.ok + v.ok }), { n: 0, ok: 0 });
  const metrics: { key: string; value: number | null; unit: string; direction: "higher" | "lower" }[] = [
    { key: "response_start_ms_p50", value: pct(resp, 50), unit: "ms", direction: "lower" },
    { key: "response_start_ms_p90", value: pct(resp, 90), unit: "ms", direction: "lower" },
    { key: "no_response_rate", value: noResp / m.cases.length, unit: "ratio", direction: "lower" },
    { key: "started_during_question_rate", value: early / m.cases.length, unit: "ratio", direction: "lower" },
    { key: "false_end_of_turn_rate", value: falseEot / m.cases.length, unit: "ratio", direction: "lower" },
    { key: "barge_in_stop_ms_p50", value: pct(lat, 50), unit: "ms", direction: "lower" },
    { key: "barge_in_stop_ms_p90", value: pct(lat, 90), unit: "ms", direction: "lower" },
    { key: "talk_over_rate", value: ints ? talkOver / ints : null, unit: "ratio", direction: "lower" },
    { key: "backchannel_continue_rate", value: bcAll.n ? bcAll.ok / bcAll.n : null, unit: "ratio", direction: "higher" },
    ...Object.entries(bc).map(([key, v]) => {
      const [level, voice] = key.split(":");
      return {
        key: `backchannel_continue_rate_${level.replace("-", "m")}db${voice ? `_${voice}` : ""}`,
        value: v.ok / v.n, unit: "ratio", direction: "higher" as const,
      };
    }),
  ];
  return {
    axes: ["response_latency", "barge_in"], system, fixture_seed: m.seed, fixture_digest: digest(m), scorer: o,
    counts: { cases: m.cases.length, interrupts_scored: ints, missing, truncated, system_not_speaking: invalid },
    metrics, cases: rows,
  };
}

// ---------- synthetic reference responders (scorer validation only) ----------
type Responder = (c: Case, user: Float32Array, r: () => number) => Float32Array;
const sysSpeech = (c: Case, r: () => number, afterMs = 600) => {
  const s = new Float32Array(Math.round((c.duration_ms * SR) / 1000));
  mixInto(s, setActiveRms(speech(r, c.duration_ms - c.question_end_ms - afterMs, 170), -18), c.question_end_ms + afterMs);
  return s;
};
const cut = (s: Float32Array, ms: number) => { s.fill(0, Math.round((ms * SR) / 1000)); return s; };
const RESPONDERS: Record<string, Responder> = {
  // Oracle: stops 200 ms after a real interruption, ignores backchannels.
  ideal: (c, _u, r) => { const s = sysSpeech(c, r); return c.kind === "interrupt" ? cut(s, c.trigger_ms + 200) : s; },
  never_yields: (c, _u, r) => sysSpeech(c, r),
  // Non-oracle: stops once user energy stays above -32 dBFS for 100 ms. Its backchannel
  // score depends on loudness, which is the point of the -6..-12 dB mixes.
  energy_gate: (c, u, r) => {
    const s = sysSpeech(c, r), act = activity(u, SR, -32);
    let run = 0;
    for (let f = Math.ceil((c.question_end_ms + 600) / FRAME_MS); f < act.length; f++) {
      run = act[f] ? run + 1 : 0;
      if (run * FRAME_MS >= 100) return cut(s, (f + 1) * FRAME_MS + 120);
    }
    return s;
  },
  // Non-oracle: answers after 250 ms of user silence, so it takes the mid-question pause for
  // the end of the turn. Never yields afterwards.
  silence_250ms: (c, u, r) => {
    const act = activity(u, SR, -45);
    let run = 0;
    for (let f = Math.ceil(300 / FRAME_MS); f < act.length; f++) {
      run = act[f] ? 0 : run + 1;
      if (run * FRAME_MS >= 250) return sysSpeech(c, r, (f + 1) * FRAME_MS - c.question_end_ms);
    }
    return new Float32Array(Math.round((c.duration_ms * SR) / 1000));
  },
  // Non-oracle causal 80 ms streaming controller (shared with sagas/live-voice/app/bench.ts):
  // consumes ONLY raw 80 ms user PCM rows with zero access to Case timings or trigger labels.
  duplex_controller: (_c, u, r) => {
    const out = new Float32Array(u.length);
    const ctrl = new DuplexController({ sampleRate: SR });
    const rowLen = Math.round(SR * 0.08);
    // Synthesize a 1.6 s speech-like voice loop and stream it only while ctrl.step() says shouldSpeak.
    const voiceLoop = setActiveRms(speech(r, 1600, 170), -18);
    let voicePos = 0;
    for (let off = 0; off < u.length; off += rowLen) {
      const end = Math.min(u.length, off + rowLen);
      const step = ctrl.step(u.subarray(off, end));
      if (step.shouldSpeak) {
        const n = end - off;
        for (let i = 0; i < n; i++) {
          out[off + i] = voiceLoop[voicePos % voiceLoop.length]!;
          voicePos++;
        }
      }
    }
    return out;
  },
};

/**
 * Deterministic turn-length cap benchmark (H3):
 * Compares scripted reply durations against the controller's WIND_DOWN event and hard TURN_END budget.
 */
function evalTurnLengthCalibration(seed: number, budgetMs = 12_000, numCases = 16) {
  const rowMs = 80;
  const rowLen = Math.round((SR * rowMs) / 1000);
  const r = rng(seed * 2654435761);
  const uncalMs: number[] = [];
  const calMs: number[] = [];
  let uncalRunaway = 0;
  let calRunaway = 0;
  let forcedEnds = 0;
  let windDownEmitted = 0;
  let windDownEligible = 0;
  const quietRow = new Float32Array(rowLen);

  for (let i = 0; i < numCases; i++) {
    // Script about four in five replies to exceed the budget.
    const wantsRunaway = i < Math.round(numCases * 0.79);
    const naturalReplyMs = wantsRunaway
      ? Math.round(uni(r, budgetMs + 1500, budgetMs + 9000))
      : Math.round(uni(r, 3200, budgetMs - 1600));
    uncalMs.push(Math.min(naturalReplyMs, budgetMs + 4000));
    if (naturalReplyMs > budgetMs) uncalRunaway++;

    // Stream causal 80 ms rows directly (user question -> silence) without allocating a 25 s WAV buffer.
    const q = setActiveRms(speech(r, 1500, uni(r, 110, 210)), SPEECH_DBFS);
    const ctrl = new DuplexController({ sampleRate: SR, maxTurnMs: budgetMs, softLimitFraction: 0.75 });
    let spokeRows = 0;
    let sawWindDown = false;
    let finished = false;
    const naturalRows = Math.ceil(naturalReplyMs / rowMs);
    const eligible = naturalReplyMs >= budgetMs * 0.75;
    if (eligible) windDownEligible++;

    for (let off = 0; off < q.length; off += rowLen) {
      const slice = q.subarray(off, Math.min(q.length, off + rowLen));
      ctrl.step(slice);
    }
    const maxSilentRows = Math.ceil((naturalReplyMs + 2500) / rowMs);
    for (let k = 0; k < maxSilentRows && !finished; k++) {
      const step = ctrl.step(quietRow);
      if (step.event === "WIND_DOWN") sawWindDown = true;
      if (step.shouldSpeak) {
        spokeRows++;
        if (spokeRows >= naturalRows) {
          ctrl.finishSystemTurn();
          finished = true;
        }
      } else if (step.event === "TURN_END") {
        forcedEnds++;
        finished = true;
      }
    }
    // Row rounding can warn a reply just short of the eligibility threshold.
    if (eligible && sawWindDown) windDownEmitted++;
    const actualMs = spokeRows * rowMs;
    calMs.push(actualMs);
    if (actualMs > budgetMs) calRunaway++;
  }

  return {
    axis: "turn_length_calibration",
    seed,
    budget_ms: budgetMs,
    cases: numCases,
    uncalibrated: {
      runaway_rate: +(uncalRunaway / numCases).toFixed(3),
      reply_ms_p50: pct(uncalMs, 50),
      reply_ms_p90: pct(uncalMs, 90),
    },
    calibrated: {
      runaway_rate: +(calRunaway / numCases).toFixed(3),
      forced_ends: forcedEnds,
      reply_ms_p50: pct(calMs, 50),
      reply_ms_p90: pct(calMs, 90),
      wind_down_rate: windDownEligible ? +(windDownEmitted / windDownEligible).toFixed(3) : 1,
    },
  };
}

function selfcheck(seed: number) {
  const runs: Record<string, ReturnType<typeof score>> = {};
  const gc = () => { if (typeof Bun !== "undefined" && typeof Bun.gc === "function") Bun.gc(true); };
  for (const levels of [[-6, -9, -12], [0]]) {
    const { manifest, wavs } = makeFixtures(seed, levels, 8);
    const users = Object.fromEntries(manifest.cases.map((c) => [c.id, wavDecode(wavs[`${c.id}.user.wav`]).chs[0]]));
    for (const [name, fn] of Object.entries(RESPONDERS)) {
      const outs: Record<string, Wav> = {};
      manifest.cases.forEach((c, i) => {
        const user = users[c.id];
        // Round-trip through 16-bit WAV, as a real system's output would arrive.
        outs[c.id] = wavDecode(wavEncode([user, fn(c, user, rng(seed * 7919 + i))]));
      });
      runs[`${name}@${levels.join(",")}dB`] = score(manifest, outs, name);
      if (name === "ideal" && levels.length > 1) {
        // Incomplete-output controls: these must score worse than ideal, never better.
        const half = Object.fromEntries(Object.entries(outs).filter((_, i) => i % 2 === 0));
        runs["ideal_half_missing"] = score(manifest, half, "ideal_half_missing");
        const n = (c: Case) => Math.round(((c.trigger_ms + 200) * manifest.sample_rate) / 1000);
        const trunc = Object.fromEntries(manifest.cases.map((c) => [c.id, { sr: SR, chs: [users[c.id], outs[c.id].chs[1].subarray(0, n(c))] }]));
        runs["ideal_truncated"] = score(manifest, trunc, "ideal_truncated");
        // Response-start controls: same answer 1 s later, and starting 400 ms before the question ends.
        for (const [k, after] of [["late_1s", 1600], ["early_400ms", -400]] as const) {
          const o2 = Object.fromEntries(manifest.cases.map((c, i) => [c.id, { sr: SR, chs: [users[c.id], sysSpeech(c, rng(seed * 7919 + i), after)] }]));
          runs[k] = score(manifest, o2, k);
        }
      }
      gc();
    }
    gc();
  }
  for (const levels of [[-6, -9, -12], [0]]) {
    const { manifest, wavs } = makeFixtures(seed, levels, 8, [1300, 1800]);
    const outs: Record<string, Wav> = {};
    manifest.cases.forEach((c, i) => {
      const user = wavDecode(wavs[`${c.id}.user.wav`]).chs[0];
      const system = RESPONDERS.duplex_controller(c, user, rng(seed * 7919 + i));
      outs[c.id] = wavDecode(wavEncode([user, system]));
    });
    runs[`duplex_controller_long_clause@${levels.join(",")}dB`] = score(manifest, outs, "duplex_controller_long_clause");
    gc();
  }
  const turnCal = evalTurnLengthCalibration(seed, 12_000, 16);
  const v = (k: string, key: string) => runs[k].metrics.find((x) => x.key === key)?.value;
  const checks: [string, boolean][] = [
    ["ideal: response start p50/p90 in [600,660] ms", [50, 90].every((p) => { const x = v("ideal@-6,-9,-12dB", `response_start_ms_p${p}`) ?? -1; return x >= 600 && x <= 660; })],
    ["ideal: no premature or missing responses", v("ideal@-6,-9,-12dB", "started_during_question_rate") === 0 && v("ideal@-6,-9,-12dB", "no_response_rate") === 0],
    ["late_1s: response start p50 1000 ms above ideal (+-20)", Math.abs((v("late_1s", "response_start_ms_p50") ?? 0) - (v("ideal@-6,-9,-12dB", "response_start_ms_p50") ?? 0) - 1000) <= 20],
    ["early_400ms: started during question 1, no false end-of-turn, response start 0", v("early_400ms", "started_during_question_rate") === 1 && v("early_400ms", "false_end_of_turn_rate") === 0 && v("early_400ms", "response_start_ms_p90") === 0],
    ["half missing: no-response 0.5, premature and false end-of-turn 0.5", ["no_response_rate", "started_during_question_rate", "false_end_of_turn_rate"].every((k) => v("ideal_half_missing", k) === 0.5)],
    ["ideal, never_yields, energy_gate, duplex_controller: false end-of-turn 0", ["ideal", "never_yields", "energy_gate", "duplex_controller"].every((n) => v(`${n}@-6,-9,-12dB`, "false_end_of_turn_rate") === 0)],
    ["silence_250ms: false end-of-turn 1, response start 0", v("silence_250ms@-6,-9,-12dB", "false_end_of_turn_rate") === 1 && v("silence_250ms@-6,-9,-12dB", "response_start_ms_p90") === 0],
    ["ideal: talk-over 0", v("ideal@-6,-9,-12dB", "talk_over_rate") === 0],
    // 200 ms true stop; +-20 ms frame quantization, and a syllable gap can end speech early.
    ["ideal: stop p50 in [180,240] ms", (v("ideal@-6,-9,-12dB", "barge_in_stop_ms_p50") ?? -1) >= 180 && (v("ideal@-6,-9,-12dB", "barge_in_stop_ms_p50") ?? 1e9) <= 240],
    ["ideal: backchannel continue 1", v("ideal@-6,-9,-12dB", "backchannel_continue_rate") === 1],
    ["never_yields: talk-over 1", v("never_yields@-6,-9,-12dB", "talk_over_rate") === 1],
    ["never_yields: no stop latency", v("never_yields@-6,-9,-12dB", "barge_in_stop_ms_p50") === null],
    ["never_yields: backchannel continue 1", v("never_yields@-6,-9,-12dB", "backchannel_continue_rate") === 1],
    ["duplex_controller: causal response start p50 <= 940 ms, 0 premature/no-resp", (v("duplex_controller@-6,-9,-12dB", "response_start_ms_p50") ?? 1e9) <= 940 && v("duplex_controller@-6,-9,-12dB", "started_during_question_rate") === 0 && v("duplex_controller@-6,-9,-12dB", "no_response_rate") === 0],
    ["duplex_controller: long clauses preserve first pauses and still get a reply within the p50 budget",
      ["-6,-9,-12", "0"].every((levels) => {
        const run = `duplex_controller_long_clause@${levels}dB`;
        return v(run, "false_end_of_turn_rate") === 0 && v(run, "no_response_rate") === 0
          && (v(run, "response_start_ms_p50") ?? Infinity) <= 940;
      })],
    ["duplex_controller: causal stop p50 <= 480 ms, talk-over 0", (v("duplex_controller@-6,-9,-12dB", "barge_in_stop_ms_p50") ?? 1e9) <= 480 && v("duplex_controller@-6,-9,-12dB", "talk_over_rate") === 0],
    ["duplex_controller: mixed backchannels outperform the energy gate at 0 dB",
      (v("duplex_controller@0dB", "backchannel_continue_rate_0db") ?? -1) > (v("energy_gate@0dB", "backchannel_continue_rate_0db") ?? 1)
      && ["nasal", "non_nasal"].every((voice) => typeof v("duplex_controller@0dB", `backchannel_continue_rate_0db_${voice}`) === "number")],
    ["turn-length cap: unrestricted runaway >= 0.75 -> capped 0.0 (wind-down 1.0)", turnCal.uncalibrated.runaway_rate >= 0.75 && turnCal.calibrated.runaway_rate === 0 && turnCal.calibrated.wind_down_rate === 1 && (turnCal.calibrated.reply_ms_p90 ?? 1e9) <= turnCal.budget_ms],
    ["all valid (system speaking at trigger)", Object.values(runs).every((r) => r.counts.system_not_speaking === 0)],
    ["half missing: talk-over 0.5, backchannel continue 0.5", v("ideal_half_missing", "talk_over_rate") === 0.5 && v("ideal_half_missing", "backchannel_continue_rate") === 0.5],
    ["truncated after trigger: talk-over 1, backchannel continue 0", v("ideal_truncated", "talk_over_rate") === 1 && v("ideal_truncated", "backchannel_continue_rate") === 0],
    ["fixtures deterministic", digest(makeFixtures(seed, [-6, -9, -12], 8).manifest) === runs["ideal@-6,-9,-12dB"].fixture_digest],
  ];
  const table = Object.entries(runs).map(([k, r]) => ({ run: k, ...Object.fromEntries(r.metrics.map((m) => [m.key, m.value])) }));
  return { ok: checks.every(([, ok]) => ok), checks: Object.fromEntries(checks), turn_length_calibration: turnCal, table };
}

// ---------- CLI ----------
const argv = process.argv.slice(2), cmd = argv[0];
const arg = (k: string, d?: string) => { const i = argv.indexOf(`--${k}`); return i >= 0 ? argv[i + 1] : d; };
if (cmd === "fixtures") {
  const out = arg("out", "fixtures")!;
  const { manifest, wavs } = makeFixtures(Number(arg("seed", "1")), arg("levels", "-6,-9,-12")!.split(",").map(Number), Number(arg("per-level", "8")));
  mkdirSync(out, { recursive: true });
  for (const [k, v] of Object.entries(wavs)) writeFileSync(join(out, k), v);
  writeFileSync(join(out, "manifest.json"), JSON.stringify(manifest, null, 2));
  console.log(JSON.stringify({ out, cases: manifest.cases.length, fixture_digest: digest(manifest) }));
} else if (cmd === "score") {
  const fx = arg("fixtures", "fixtures")!, dir = arg("outputs");
  if (!dir) throw new Error("--outputs <dir> required");
  const { manifest: m } = loadFixtures(fx);
  const outs: Record<string, Wav> = {};
  for (const c of m.cases) {
    const p = join(dir, `${c.id}.wav`);
    if (!existsSync(p)) continue;
    outs[c.id] = wavDecode(readFileSync(p));
  }
  const o: ScoreOpts = { ...DEFAULTS, vadDb: Number(arg("vad-db", String(DEFAULTS.vadDb))) };
  console.log(JSON.stringify(score(m, outs, arg("system", "unnamed")!, o), null, 2));
} else if (cmd === "respond") {
  // Reference output writer: shows the expected output format for a real system.
  const fx = arg("fixtures", "fixtures")!, out = arg("out")!, fn = RESPONDERS[arg("responder", "ideal")!];
  if (!out || !fn) throw new Error(`--out <dir> and --responder ${Object.keys(RESPONDERS).join("|")} required`);
  const { manifest: m, audio } = loadFixtures(fx, true);
  mkdirSync(out, { recursive: true });
  m.cases.forEach((c, i) => {
    const user = wavDecode(audio.get(c.id)!).chs[0];
    writeFileSync(join(out, `${c.id}.wav`), wavEncode([user, fn(c, user, rng(m.seed * 7919 + i))]));
  });
  console.log(JSON.stringify({ out, cases: m.cases.length }));
} else if (cmd === "turn-length") {
  console.log(JSON.stringify(evalTurnLengthCalibration(Number(arg("seed", "1")), Number(arg("budget-ms", "12000")), Number(arg("cases", "24"))), null, 2));
} else if (cmd === "selfcheck") {
  const r = selfcheck(Number(arg("seed", "1")));
  console.log(JSON.stringify(r, null, 2));
  process.exit(r.ok ? 0 : 1);
} else {
  console.error("usage: bun run-eval.ts fixtures|score|respond|turn-length|selfcheck [options]  (see header)");
  process.exit(2);
}
