#!/usr/bin/env bun
// Live-voice eval axis 4: 80 ms step jitter as a listener hears it. Replays a per-row model step-time trace
// through the app's real-time path and the real app/duplex-worklet.ts on a 128-sample audio clock, then
// reports the input rows the model never heard, silent gaps in the reply, and speaker delay.
//
//   bun step-jitter.ts score <trace.json> [--policy skip|queue] [--overhead-ms 0] [--rate 48000] [--offered-rows N]
//   bun step-jitter.ts sweep [--policy skip|queue] [--rows 750] [--seed 1] [--overhead-ms 0]
//   bun step-jitter.ts selfcheck
//
// trace.json: a JSON array of per-row step times in ms, or a codec/row-bench.ts result or webgpu-run receipt (row_ms_trace).
// Policies: `skip` is app/bench.ts's native backend (one step in flight; a row captured while it is busy is
// never sent to the model). `queue` sends every row in order, so the model hears all input but delay can build.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

type Msg = { type: string; row: number; endSample: number };
type Port = { onmessage: ((e: { data: unknown }) => void) | null; postMessage: (m: Msg) => void };
type Worklet = { port: Port; process(inputs: Float32Array[][], outputs: Float32Array[][]): boolean };
export type Policy = "skip" | "queue";

const QUANTUM = 128;
let Processor: (new () => Worklet) | undefined;

async function loadProcessor() {
  if (!Processor) {
    Object.assign(globalThis, {
      AudioWorkletProcessor: class {
        port: Port = { onmessage: null, postMessage: () => {} };
      },
      registerProcessor: (name: string, ctor: new () => Worklet) => {
        assert.equal(name, "voice-duplex");
        Processor = ctor;
      },
    });
    await import("../app/duplex-worklet.ts");
  }
  return Processor!;
}

const quantile = (a: number[], p: number) => {
  const s = [...a].sort((x, y) => x - y);
  return s.length ? s[Math.min(s.length - 1, Math.floor(p * s.length))]! : null;
};
const r1 = (x: number | null) => (x === null ? null : Math.round(x * 10) / 10);

export async function replay(steps: number[], opts: { policy?: Policy; overheadMs?: number; rate?: number; offeredRows?: number } = {}) {
  const policy = opts.policy ?? "skip", overheadMs = opts.overheadMs ?? 0, rate = opts.rate ?? 48000;
  assert.ok(Number.isSafeInteger(rate) && rate >= 8_000 && rate <= 192_000, "sample rate must be an integer from 8000 to 192000 Hz");
  assert.ok(Number.isFinite(overheadMs) && overheadMs >= 0, "overhead must be finite ms >= 0");
  assert.ok(steps.length > 0 && steps.every((x) => Number.isFinite(x) && x >= 0), "step times must be finite ms >= 0");
  const { offeredRows } = opts;
  assert.ok(offeredRows === undefined || (Number.isSafeInteger(offeredRows) && offeredRows > 0), "--offered-rows must be a positive safe integer");
  const stepSamples = (k: number) => Math.round(((steps[k]! + overheadMs) * rate) / 1000);
  assert.ok(Number.isSafeInteger(steps.reduce((sum, _, k) => sum + stepSamples(k), 0)), "total simulated step samples exceed the safe integer range");
  const WorkletProcessor = await loadProcessor();
  // The worklet reads the global clock at construction. Keep setup and rendering
  // synchronous after the import so concurrent replays can't change it mid-run.
  Object.assign(globalThis, { sampleRate: rate, currentFrame: 0 });
  const worklet = new WorkletProcessor();
  const frame = Math.round(rate * 0.08);
  const captureEnd = new Map<number, number>();
  const captured: number[] = [];
  const delayMs: number[] = [];
  let dropped = 0, rejected = 0, unknown = 0;
  worklet.port.postMessage = (m) => {
    if (m.type === "capture") {
      captureEnd.set(m.row, m.endSample);
      captured.push(m.row);
    } else if (m.type === "played") delayMs.push(((m.endSample - captureEnd.get(m.row)!) * 1000) / rate);
    else if (m.type === "dropped") dropped++;
    else if (m.type === "rejected") rejected++;
    else unknown++;
  };

  // Main-thread events happen between render quanta: rows captured during a quantum reach the backend at its end,
  // and ready replies reach the worklet before that boundary's render, including zero-sample steps.
  const replies: Array<{ at: number; row: number }> = [];
  let next = 0, lost = 0, seen = 0, busyUntil = -1, freeAt = 0, lastReplyAt = 0;
  const input = new Float32Array(QUANTUM), output = new Float32Array(QUANTUM);
  const gaps: number[] = [];
  let heard = false, silenceFrom = -1;
  const capturing = () => offeredRows === undefined ? next < steps.length : seen < offeredRows;
  for (let t = 0; capturing() || replies.length || t < lastReplyAt + 6 * frame + rate; t += QUANTUM) {
    for (const row of captured.splice(0)) {
      if (!capturing()) continue;
      seen++;
      if (policy === "skip" && busyUntil > t) {
        lost++;
        continue;
      }
      assert.ok(next < steps.length, `step trace exhausted at offered row ${seen}`);
      let at: number;
      if (policy === "skip") {
        at = busyUntil = t + stepSamples(next++);
      } else {
        at = freeAt = Math.max(freeAt, t) + stepSamples(next++);
      }
      replies.push({ at, row });
      lastReplyAt = at;
    }
    while (replies.length && replies[0]!.at <= t) {
      const { row } = replies.shift()!;
      worklet.port.onmessage!({ data: { row, pcm: new Float32Array(frame).fill(0.25) } });
    }
    Object.assign(globalThis, { currentFrame: t });
    output.fill(0);
    worklet.process([[input]], [[output]]);
    for (let i = 0; i < QUANTUM; i++) {
      if (output[i] !== 0) {
        if (heard && silenceFrom >= 0) gaps.push(t + i - silenceFrom);
        heard = true;
        silenceFrom = -1;
      } else if (silenceFrom < 0) silenceFrom = t + i;
    }
  }
  assert.equal(unknown, 0, "unknown worklet message type");
  const gapMs = gaps.map((g) => (g * 1000) / rate);
  const usedSteps = offeredRows === undefined ? steps : steps.slice(0, next);
  return {
    policy,
    rate_hz: rate,
    overhead_ms: overheadMs,
    ...(offeredRows === undefined ? {} : { offered_rows: offeredRows }),
    steps: usedSteps.length,
    step_ms_p50: r1(quantile(usedSteps, 0.5)),
    step_ms_p95: r1(quantile(usedSteps, 0.95)),
    step_ms_max: r1(quantile(usedSteps, 1)),
    rows_captured: next + lost,
    input_rows_lost: lost,
    input_lost_rate: Math.round((lost / (next + lost)) * 1e4) / 1e4,
    silent_gaps: gaps.length,
    silent_gap_ms_total: r1(gapMs.reduce((a, b) => a + b, 0)),
    silent_gap_ms_max: r1(gapMs.length ? Math.max(...gapMs) : 0),
    worklet_dropped_rows: dropped,
    worklet_rejected_rows: rejected,
    capture_to_play_end_ms_p50: r1(quantile(delayMs, 0.5)),
    capture_to_play_end_ms_p95: r1(quantile(delayMs, 0.95)),
    capture_to_play_end_ms_max: r1(quantile(delayMs, 1)),
    capture_to_play_end_ms_last: r1(delayMs.at(-1) ?? null), // where the speaker delay settled by the end of the call
    // LOSES ROWS: input the model never heard, or reply rows dropped or rejected. GAPS: every row played, with silences.
    verdict: lost + dropped + rejected > 0 ? "LOSES ROWS" : gaps.length > 0 ? "GAPS" : "CLEAN",
  };
}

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
/** Median `p50` ms with an exponential tail of scale `tail` ms (p95 ≈ p50 + 2.3·tail). */
export function syntheticTrace(rows: number, p50: number, tail: number, seed: number): number[] {
  const r = rng(seed);
  return Array.from({ length: rows }, () => Math.max(0, p50 + tail * (-Math.log(1 - r()) - Math.LN2)));
}

async function selfcheck() {
  const checks: Array<[string, boolean]> = [];
  const check = (name: string, ok: boolean) => checks.push([name, ok]);
  const flat = (ms: number, n = 200) => new Array(n).fill(ms);
  for (const rate of [48000, 44100]) {
    const q = (QUANTUM * 1000) / rate;
    // At 44.1 kHz a row is 27.56 quanta, so replies reach the worklet up to one quantum unevenly; with no
    // prebuffer that gives a few sub-quantum gaps at call start. At 48 kHz (30 quanta) constant steps are clean.
    const quantumOnly = (r: Awaited<ReturnType<typeof replay>>) =>
      r.input_rows_lost + r.worklet_dropped_rows + r.worklet_rejected_rows === 0 &&
      (rate === 48000 ? r.verdict === "CLEAN" : r.silent_gaps <= 3 && r.silent_gap_ms_max! <= q);
    const s60 = await replay(flat(60), { rate });
    check(`${rate} 60 ms rows: no rows lost, gaps only from quantum rounding`, quantumOnly(s60));
    check(
      `${rate} 60 ms rows: delay = step + one row`,
      s60.capture_to_play_end_ms_p50! >= 140 && s60.capture_to_play_end_ms_max! <= 140 + 2 * q,
    );
    check(`${rate} 74 ms rows: no rows lost, gaps only from quantum rounding`, quantumOnly(await replay(flat(74), { rate })));
    const s85 = await replay(flat(85), { rate });
    check(`${rate} 85 ms rows (skip): half the input lost`, s85.input_lost_rate >= 0.45 && s85.input_lost_rate <= 0.55);
    check(`${rate} 85 ms rows (skip): a gap after every played row`, s85.silent_gaps >= 190);
    const q85 = await replay(flat(85), { rate, policy: "queue" });
    check(`${rate} 85 ms rows (queue): no input lost`, q85.input_rows_lost === 0);
    check(
      `${rate} 85 ms rows (queue): delay drifts ~5 ms per row`,
      q85.capture_to_play_end_ms_max! - q85.capture_to_play_end_ms_p50! > 400 && q85.silent_gaps > s60.silent_gaps,
    );
    const spike = flat(60);
    spike[100] = 300;
    const sk = await replay(spike, { rate });
    const oneGap = (r: typeof sk) =>
      Math.abs(r.silent_gap_ms_max! - 240) <= 2 * q && r.silent_gap_ms_total! - r.silent_gap_ms_max! <= 3 * q;
    check(`${rate} one 300 ms step (skip): 3 input rows lost, one 240 ms gap`, sk.input_rows_lost === 3 && oneGap(sk));
    const qk = await replay(spike, { rate, policy: "queue" });
    // The 240 ms backlog fills the worklet's 4-row queue. Stall recovery drops a row per second while a full row
    // stays buffered, so the speaker ends within one row of its pre-spike delay (44.1 kHz: one reject, one drop, +79 ms).
    check(
      `${rate} one 300 ms step (queue): no input lost, one 240 ms gap, then reply rows cut until within a row`,
      qk.input_rows_lost === 0 && oneGap(qk) && qk.worklet_dropped_rows + qk.worklet_rejected_rows >= 2 &&
        qk.capture_to_play_end_ms_last! - s60.capture_to_play_end_ms_last! < 80,
    );
    const over = await replay(flat(60), { rate, overheadMs: 10 });
    check(
      `${rate} transport overhead adds to the step`,
      quantumOnly(over) && Math.abs(over.capture_to_play_end_ms_p50! - s60.capture_to_play_end_ms_p50! - 10) <= 2 * q,
    );
    const jitter = syntheticTrace(300, 60, 2, 3);
    assert.ok(Math.max(...jitter) < 74);
    const js = await replay(jitter, { rate }), jq = await replay(jitter, { rate, policy: "queue" });
    check(`${rate} no step over 74 ms: skip and queue play the same`, JSON.stringify({ ...js, policy: 0 }) === JSON.stringify({ ...jq, policy: 0 }));
  }
  const a = await replay(syntheticTrace(300, 60, 4, 7)), b = await replay(syntheticTrace(300, 60, 4, 7));
  check("seeded trace replays identically", JSON.stringify(a) === JSON.stringify(b));
  for (const [name, ok] of checks) console.log(`${ok ? "PASS" : "FAIL"}  ${name}`);
  const failed = checks.filter(([, ok]) => !ok).length;
  console.log(`${checks.length - failed}/${checks.length} checks passed`);
  return failed === 0;
}

async function sweep(policy: Policy, rows: number, seed: number, overheadMs: number) {
  const out = [];
  for (const p50 of [40, 50, 60, 65, 70, 75])
    for (const tail of [0, 2, 5, 10]) {
      const r = await replay(syntheticTrace(rows, p50, tail, seed), { policy, overheadMs });
      out.push({ p50, tail, ...r });
    }
  return out;
}

const argv = process.argv.slice(2), cmd = argv[0];
const arg = (k: string, d: string) => {
  const i = argv.indexOf(`--${k}`);
  return i >= 0 && argv[i + 1] !== undefined ? argv[i + 1]! : d;
};
const policyArg = (): Policy => {
  const p = arg("policy", "skip");
  if (p !== "skip" && p !== "queue") throw new Error(`--policy must be skip or queue, got ${p}`);
  return p;
};
if (import.meta.main) {
  if (cmd === "score" && argv[1]) {
    const raw = JSON.parse(readFileSync(argv[1], "utf8"));
    const steps = Array.isArray(raw) ? raw : (raw?.row_ms_trace ?? raw?.result?.row_ms_trace);
    if (!Array.isArray(steps)) throw new Error("trace must be a JSON array, a row-bench result, or a webgpu-run receipt");
    const r = await replay(steps, {
      policy: policyArg(),
      overheadMs: Number(arg("overhead-ms", "0")),
      rate: Number(arg("rate", "48000")),
      offeredRows: argv.includes("--offered-rows") ? Number(arg("offered-rows", "NaN")) : undefined,
    });
    console.log(JSON.stringify(r, null, 1));
  } else if (cmd === "sweep") {
    const rows = await sweep(policyArg(), Number(arg("rows", "750")), Number(arg("seed", "1")), Number(arg("overhead-ms", "0")));
    console.log("p50 ms | tail ms | step p95 | input lost | gaps | gap ms | dropped | capture-to-play-end p50/p95 | verdict");
    for (const r of rows)
      console.log(
        `${r.p50} | ${r.tail} | ${r.step_ms_p95} | ${(r.input_lost_rate * 100).toFixed(1)}% | ${r.silent_gaps} | ${r.silent_gap_ms_total} | ${r.worklet_dropped_rows} | ${r.capture_to_play_end_ms_p50}/${r.capture_to_play_end_ms_p95} | ${r.verdict}`,
      );
  } else if (cmd === "selfcheck") {
    process.exitCode = (await selfcheck()) ? 0 : 1;
  } else {
    console.error("usage: bun step-jitter.ts score <trace.json>|sweep|selfcheck [options]  (see header)");
    process.exitCode = 2;
  }
}
