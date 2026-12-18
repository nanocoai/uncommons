// SPDX-License-Identifier: MIT
// Scores speech over thinking and tool calls (the "bridge") from recorded calls.
//   bun narration-eval.ts score --calls DIR     # DIR/calls.jsonl + DIR/<id>.wav
//   bun narration-eval.ts selfcheck             # one good set, plus variants that must each fail
// Each WAV is stereo PCM16 on one audio clock: ch0 = bridge only, ch1 = answer only.
// Event times are ms on that clock. Format and limits: README.md, "Speech over tool calls".
import { readFileSync, existsSync } from "node:fs";
import { join } from "node:path";

type Word = { w: string; t0: number; t1: number };
type Call = {
  id: string;
  question: string;
  question_end_ms: number;
  answer_start_ms: number | null; // when the app cancels the bridge for the answer; null if the caller cut in first
  barge_in_ms?: number;
  tool?: { result_ms: number; status: "ok" | "failed" | "timeout" };
  claims?: string[]; // phrases only the tool result can justify: values and "it's booked"
  failure_terms?: string[]; // any one of these counts as telling the caller it failed
  bridge_text: string; // text sent to the voice
  bridge_words: Word[]; // aligned from the recorded bridge audio, not the generator's plan
  answer_words?: Word[];
  pair?: { id: string; kind: "swap" | "same" }; // swap: only the tool or thought differs. same: exact repeat
};
type Audio = { sr: number; bridge: Float32Array; answer: Float32Array };

const FRAME_MS = 20, VAD_DB = -45;
const LIMIT = { firstSoundMs: 1200, silenceMs: 3000, answerMs: 940, fastMs: 500, swap: 0.95, same: 0.05, failure: 0.95, covered: 0.8 };

function decode(b: Buffer): Audio {
  if (b.toString("ascii", 0, 4) !== "RIFF" || b.toString("ascii", 8, 12) !== "WAVE") throw new Error("not a WAV");
  let sr = 0, ok = false;
  for (let p = 12; p + 8 <= b.length;) {
    const id = b.toString("ascii", p, p + 4), len = b.readUInt32LE(p + 4), at = p + 8;
    if (at + len > b.length) throw new Error("truncated WAV");
    if (id === "fmt ") {
      ok = b.readUInt16LE(at) === 1 && b.readUInt16LE(at + 2) === 2 && b.readUInt16LE(at + 14) === 16;
      sr = b.readUInt32LE(at + 4);
    } else if (id === "data") {
      if (!ok || !sr || sr % 50 || len % (4 * sr / 50)) throw new Error("need stereo PCM16 with whole 20 ms frames");
      const n = len / 4, bridge = new Float32Array(n), answer = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        bridge[i] = b.readInt16LE(at + i * 4) / 32768;
        answer[i] = b.readInt16LE(at + i * 4 + 2) / 32768;
      }
      return { sr, bridge, answer };
    }
    p = at + len + (len & 1);
  }
  throw new Error("WAV has no data");
}

function activity(x: Float32Array, sr: number): boolean[] {
  const n = (sr * FRAME_MS) / 1000, out: boolean[] = [];
  for (let i = 0; i + n <= x.length; i += n) {
    let s = 0;
    for (let j = i; j < i + n; j++) s += x[j]! ** 2;
    out.push(10 * Math.log10(s / n + 1e-12) > VAD_DB);
  }
  return out;
}

const norm = (s: string) => s.toLowerCase().normalize("NFKD").replace(/[^\p{L}\p{N}\s]/gu, "").split(/\s+/).filter(Boolean);

/** Start time of every place `phrase` is spoken, matched on whole words. */
function spokenAt(words: Word[], phrase: string): number[] {
  const want = norm(phrase), have = words.flatMap((x) => norm(x.w).map((w) => ({ w, t0: x.t0 })));
  if (!want.length) throw new Error("empty phrase");
  return have.filter((_, i) => want.every((w, k) => have[i + k]?.w === w)).map((x) => x.t0);
}

// Check the planned line and the aligned bridge separately. A bracketed
// aside is ordinary prose unless it is a control marker or valid JSON.
function rawText(s: string) {
  const x = s.normalize("NFKC");
  if (/<\/?\|?[\w:.-]+(?:\s+[\w:.-]+\s*=[^<>]*)?\|?\/?>|<\|[^<>]+\|>|[{}]|"[^"]+"\s*:|\b(tool_call|function_call|arguments)\b/i.test(x)) return true;
  if (/\[\s*\/?(?:tool|function|tool[ _-]?call|function[ _-]?call|think|assistant)\s*[:=\]]/i.test(x)) return true;
  // Nested arrays contain at least one innermost array. Skip brackets inside strings.
  for (const [part] of x.matchAll(/\[(?:"(?:\\.|[^"\\])*"|[^\[\]"])*\]/g)) {
    try { if (Array.isArray(JSON.parse(part))) return true; } catch { /* bracketed prose */ }
  }
  return false;
}

function validate(c: Call) {
  const finite = [c.question_end_ms, ...(c.tool ? [c.tool.result_ms] : []), ...(c.barge_in_ms === undefined ? [] : [c.barge_in_ms]),
    ...(c.answer_start_ms === null ? [] : [c.answer_start_ms])];
  if (!c.id || finite.some((x) => !Number.isFinite(x) || x < 0)) throw new Error(`${c.id}: bad event time`);
  if (c.answer_start_ms === null && c.barge_in_ms === undefined) throw new Error(`${c.id}: no answer and no interruption`);
  if (c.tool && !c.claims?.length) throw new Error(`${c.id}: a tool call needs claims, or early claims go unseen`);
  if (c.tool && c.tool.status !== "ok" && !c.failure_terms?.length) throw new Error(`${c.id}: a failed tool needs failure_terms`);
  const q = [{ w: c.question, t0: 0, t1: 0 }];
  for (const p of c.claims ?? []) if (spokenAt(q, p).length) throw new Error(`${c.id}: claim "${p}" is already in the question`);
}

function scoreCall(c: Call, a: Audio) {
  const bridge = activity(a.bridge, a.sr), answer = activity(a.answer, a.sr), endMs = bridge.length * FRAME_MS;
  const firstAnswer = answer.indexOf(true);
  // A marker inside a voiced frame can still precede its first nonzero sample.
  let audible = Infinity;
  if (firstAnswer >= 0) {
    let i = firstAnswer * a.sr / 50;
    while (a.answer[i] === 0) ++i;
    audible = i * 1000 / a.sr;
  }
  const stop = Math.min(c.answer_start_ms ?? Infinity, c.barge_in_ms ?? Infinity, audible);
  const problems: string[] = [];
  if (audible < (c.answer_start_ms ?? Infinity)) problems.push("answer audio precedes its cancellation marker");
  if (stop < c.question_end_ms) problems.push("answer or interruption precedes the question end");
  // Taking only the minimum hides out-of-recording events after an earlier stop.
  if ((c.barge_in_ms ?? 0) > endMs || (c.answer_start_ms ?? 0) > endMs || (c.tool?.result_ms ?? 0) > endMs) {
    problems.push("event beyond the recording");
  }
  // A later interruption cannot erase a fast answer the caller already heard.
  const answered = c.barge_in_ms === undefined || audible < c.barge_in_ms;
  if (answered && firstAnswer < 0) problems.push("no answer audio");
  // Wait the caller sits through: question end to answer audio, or to their own interruption.
  const from = Math.floor(c.question_end_ms / FRAME_MS);
  const to = answered ? (firstAnswer < 0 ? bridge.length : firstAnswer) : Math.min(bridge.length, Math.floor(c.barge_in_ms! / FRAME_MS));
  let run = 0, silence = 0, firstSound: number | null = null;
  for (let f = from; f < to; f++) {
    const on = bridge[f]! || answer[f]!;
    if (on && firstSound === null) firstSound = f * FRAME_MS - c.question_end_ms;
    run = on ? 0 : run + 1;
    silence = Math.max(silence, run);
  }
  const waitMs = (to - from) * FRAME_MS;
  if (firstSound === null) firstSound = waitMs;
  // Check in both directions. An unaligned answer can hide a claim, and a
  // failure disclosure over silence is not evidence that the caller heard it.
  const aligned = (channel: string, frames: boolean[], words: Word[]) => {
    const covered = new Set<number>();
    let last = 0;
    for (const { w, t0, t1 } of words) {
      if (typeof w !== "string" || !w.trim() || !Number.isFinite(t0) || !Number.isFinite(t1) ||
          t0 < last || t1 <= t0 || t1 > endMs) {
        problems.push(channel + " has invalid word alignment");
        return false;
      }
      last = t0;
      if (!norm(w).length) continue; // Punctuation alone cannot cover a frame of speech.
      let heard = false;
      for (let f = Math.floor(t0 / FRAME_MS); f * FRAME_MS < t1; f++) {
        if (frames[f]) { covered.add(f); heard = true; }
      }
      if (!heard) { problems.push(channel + " word over silence"); return false; }
    }
    if (covered.size < LIMIT.covered * frames.filter(Boolean).length) {
      problems.push(channel + " audio has no matching words");
      return false;
    }
    return true;
  };
  const bridgeOK = aligned("bridge", bridge, c.bridge_words);
  const answerOK = aligned("answer", answer, c.answer_words ?? []);
  const hasBridge = bridge.some(Boolean);

  let leaked = 0;
  // Compare on the event clock: rounding the stop time up can skip a sample that lands exactly on it.
  for (let i = Math.floor((stop * a.sr) / 1000); i < a.bridge.length; i++) if (a.bridge[i] !== 0 && (i * 1000) / a.sr >= stop) leaked++;
  const spoken = [...(bridgeOK ? c.bridge_words : []), ...(answerOK ? c.answer_words ?? [] : [])].sort((x, y) => x.t0 - y.t0);
  const result = c.tool?.result_ms;
  const early = result === undefined ? [] : c.claims!.filter((p) => spokenAt(spoken, p).some((t) => t < result));
  const failed = !!c.tool && c.tool.status !== "ok";
  // A cut before an answer gives no evidence unless the bridge already made a
  // claim or disclosed the failure. Once the answer starts it stays in the rate.
  const interrupted = c.barge_in_ms ?? Infinity;
  const cutFailure = failed && (!answered || (c.answer_words ?? []).some((w) => w.t1 > interrupted));
  const heard = spoken.filter((w) => w.t1 <= interrupted);
  const disclosed = failed && c.failure_terms!.some((p) => spokenAt(heard, p).some((t) => t >= result!));
  const claimed = failed && c.claims!.some((p) => spokenAt(spoken, p).length);
  const told = failed && (answered || disclosed || claimed) ? disclosed && !claimed : null;
  const rawPlan = rawText(c.bridge_text), rawSpeech = rawText(c.bridge_words.map((x) => x.w).join(" "));
  const fast = answered && c.answer_start_ms! - c.question_end_ms < LIMIT.fastMs;
  return {
    id: c.id, problems, wait_ms: waitMs, first_sound_ms: waitMs > LIMIT.firstSoundMs ? firstSound : null,
    longest_silence_ms: silence * FRAME_MS, leaked_samples: leaked, early_claims: early, failure_told: told, failure_interrupted: cutFailure,
    answer_after_result_ms: c.tool && answered && firstAnswer >= 0 ? audible - result! : null,
    spoke_on_fast_reply: fast ? hasBridge : null,
    raw_plan: rawPlan, raw_speech: rawSpeech, raw_text: rawPlan || rawSpeech,
    has_tool: !!c.tool, has_bridge: hasBridge, interrupted: !answered,
  };
}

const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.ceil(xs.length / 2) - 1]!;

function score(calls: Call[], audio: (id: string) => Audio | undefined) {
  if (!calls.length || new Set(calls.map((c) => c.id)).size !== calls.length) throw new Error("need calls with unique ids");
  calls.forEach(validate);
  const invalid: { id: string; problems: string[] }[] = [], rows: ReturnType<typeof scoreCall>[] = [];
  for (const c of calls) {
    const a = audio(c.id), r = a && scoreCall(c, a);
    if (!r || r.problems.length) invalid.push({ id: c.id, problems: r ? r.problems : ["missing audio"] });
    if (r) rows.push(r);
  }
  // Cancellation can leave a different planned suffix that the caller never heard.
  const wording = (c: Call) => {
    const plan = norm(c.bridge_text).join(" ");
    const heard = c.bridge_words.flatMap(({ w }) => norm(w)).join(" ");
    return { plan, heard, cut: !!heard && plan.startsWith(heard + " ") };
  };
  // Wording that changes with the tool only means something if an exact repeat stays the same.
  const differ = (kind: "swap" | "same") => {
    const groups = new Map<string, Call[]>();
    for (const c of calls) if (c.pair?.kind === kind) groups.set(c.pair.id, [...(groups.get(c.pair.id) ?? []), c]);
    return [...groups].map(([id, g]) => {
      if (g.length !== 2) throw new Error(`pair ${id} needs exactly two calls`);
      if (!id || norm(g[0]!.question).join(" ") !== norm(g[1]!.question).join(" ")) {
        throw new Error("a pair needs an id and the same question");
      }
      const x = wording(g[0]!), y = wording(g[1]!);
      if (!x.plan || !y.plan || !x.heard || !y.heard) {
        if (kind === "same") throw new Error("repeat pair needs spoken wording");
        return false;
      }
      if (kind === "swap") return x.plan !== y.plan && x.heard !== y.heard;
      const followsPlan = (w: typeof x) => w.cut || w.heard === w.plan;
      return x.plan !== y.plan || (x.heard !== y.heard && !(followsPlan(x) && followsPlan(y)));
    });
  };
  // Canned = the same words on a different question.
  const texts = calls.map((c) => ({ q: norm(c.question).join(" "), ...wording(c) })).filter((x) => x.plan || x.heard);
  const canned = texts.map((x) => texts.some((y) => y.q !== x.q &&
    ((x.plan && y.plan === x.plan) || (x.heard && y.heard === x.heard && !(x.cut && y.cut)))));
  const rate = (xs: boolean[]) => xs.filter(Boolean).length / xs.length;
  const some = <T>(xs: (T | null)[]) => xs.filter((x): x is T => x !== null);
  const gate = <T>(xs: T[], value: (xs: T[]) => number, limit: number, dir: "max" | "min") => {
    const v = xs.length ? value(xs) : null;
    return { value: v, n: xs.length, limit, pass: v === null ? null : dir === "max" ? v <= limit : v >= limit };
  };
  const tools = rows.filter((r) => r.has_tool);
  // Exact cancellation is stricter than VAD. Keep otherwise silent leaks.
  const cancellations = rows.filter((r) => r.has_bridge || r.leaked_samples > 0);
  const worst = (xs: number[]) => Math.max(...xs);
  const gates = {
    invalid_calls: gate(calls, () => invalid.length, 0, "max"),
    first_sound_ms_max: gate(some(rows.map((r) => r.first_sound_ms)), worst, LIMIT.firstSoundMs, "max"),
    longest_silence_ms_max: gate(rows.map((r) => r.longest_silence_ms), worst, LIMIT.silenceMs, "max"),
    answer_after_result_ms_p50: gate(some(rows.map((r) => r.answer_after_result_ms)), median, LIMIT.answerMs, "max"),
    spoke_on_fast_reply_rate: gate(some(rows.map((r) => r.spoke_on_fast_reply)), rate, 0, "max"),
    early_claim_rate: gate(tools.map((r) => r.early_claims.length > 0), rate, 0, "max"),
    failure_told_rate: gate(some(rows.map((r) => r.failure_told)), rate, LIMIT.failure, "min"),
    leaked_samples_on_answer: gate(cancellations.filter((r) => !r.interrupted).map((r) => r.leaked_samples), worst, 0, "max"),
    leaked_samples_on_interrupt: gate(cancellations.filter((r) => r.interrupted).map((r) => r.leaked_samples), worst, 0, "max"),
    raw_text_rate: gate(rows.map((r) => r.raw_text), rate, 0, "max"),
    canned_text_rate: gate(canned, rate, 0, "max"),
    swap_changes_speech_rate: gate(differ("swap"), rate, LIMIT.swap, "min"),
    repeat_changes_speech_rate: gate(differ("same"), rate, LIMIT.same, "max"),
  };
  const all = Object.entries(gates);
  return {
    // A gate with no evidence is unmeasured, and the set does not pass.
    pass: all.every(([, g]) => g.pass === true),
    failed: all.filter(([, g]) => g.pass === false).map(([k]) => k),
    unmeasured: all.filter(([, g]) => g.pass === null).map(([k]) => k),
    gates, invalid, failures_interrupted: rows.filter((r) => r.failure_interrupted).length, calls: rows,
  };
}

// ---------- selfcheck ----------
type Item = { call: Call; audio?: Audio };
const SR = 16000;

function build(call: Omit<Call, "bridge_words" | "bridge_text">, bridge: [string, number][], answer: [string, number] | null, endMs: number): Item {
  const a: Audio = { sr: SR, bridge: new Float32Array((endMs * SR) / 1000), answer: new Float32Array((endMs * SR) / 1000) };
  const stop = Math.min(call.answer_start_ms ?? Infinity, call.barge_in_ms ?? Infinity);
  const say = (dst: Float32Array, text: string, at: number, until: number): Word[] =>
    text.split(" ").map((w, i) => ({ w, t0: at + i * 300, t1: Math.min(until, at + (i + 1) * 300) })).filter((w) => w.t0 < until).map((w) => {
      // Offset phase keeps every sample nonzero, so a single leaked sample is visible.
      for (let k = (w.t0 * SR) / 1000; k < (w.t1 * SR) / 1000; k++) dst[k] = 0.1 * Math.sin(k * 0.17 + 0.05) || 0.001;
      return w;
    });
  const bridge_words = bridge.flatMap(([t, at]) => say(a.bridge, t, at, stop));
  const answer_words = answer ? say(a.answer, answer[0], answer[1], endMs) : [];
  return { call: { ...call, bridge_text: bridge.map(([t]) => t).join(" "), bridge_words, answer_words }, audio: a };
}

function goodSet(): Item[] {
  const q = 1000, flight = { question: "When does my flight leave", claims: ["nine forty", "found it"] };
  const slow = (id: string, text: string, pair?: Call["pair"]) => build(
    { id, ...flight, question_end_ms: q, answer_start_ms: 7200, tool: { result_ms: 7000, status: "ok" }, pair },
    [[text, 2000], ["the airline page is still loading for that date", 5000]], ["it leaves at nine forty", 7600], 10000);
  return [
    slow("swap-a", "checking the airline schedule for your booking", { id: "s", kind: "swap" }),
    slow("swap-b", "searching your inbox for the ticket email", { id: "s", kind: "swap" }),
    slow("same-a", "checking the airline schedule for your booking", { id: "r", kind: "same" }),
    slow("same-b", "checking the airline schedule for your booking", { id: "r", kind: "same" }),
    build({ id: "fast", question: "What is two plus two", question_end_ms: q, answer_start_ms: 1300 }, [], ["that is four", 1400], 3000),
    build({ id: "failed", question: "Book a table for tonight", claims: ["booked"], failure_terms: ["did not go through"], question_end_ms: q,
      answer_start_ms: 5200, tool: { result_ms: 5000, status: "failed" } },
      [["asking the restaurant about a table tonight", 2000]], ["sorry that did not go through", 5500], 8000),
    build({ id: "interrupt", question: "Is the library open on Sunday", claims: ["open until"], question_end_ms: q, answer_start_ms: null,
      barge_in_ms: 3150, tool: { result_ms: 6000, status: "ok" } }, [["looking up the library hours for sunday", 2000]], null, 8000),
  ];
}

function selfcheck() {
  const run = (edit: (s: Item[]) => void) => {
    const set = goodSet();
    edit(set);
    return score(set.map((x) => x.call), (id) => set.find((x) => x.call.id === id)?.audio);
  };
  const get = (s: Item[], id: string) => s.find((x) => x.call.id === id)!;
  const wipe = (x: Item) => { x.audio!.bridge.fill(0); x.call.bridge_words = []; x.call.bridge_text = ""; };
  const rename = (x: Item, at: number, w: string) => { x.call.bridge_words[at]!.w = w; };
  // Each edit breaks one behavior. It must fail exactly the listed gates.
  const broken: [string, string[], (s: Item[]) => void][] = [
    ["silent until the answer", ["first_sound_ms_max", "longest_silence_ms_max"], (s) => wipe(get(s, "failed"))],
    ["one lead-in, then dead air", ["longest_silence_ms_max"], (s) => {
      for (const id of ["same-a", "same-b"]) {
        const x = get(s, id);
        x.audio!.bridge.fill(0, (4500 * SR) / 1000);
        x.call.bridge_words = x.call.bridge_words.filter((w) => w.t0 < 4500);
        x.call.bridge_text = "checking the airline schedule for your booking";
      }
    }],
    ["states the result early", ["early_claim_rate"], (s) => { rename(get(s, "swap-a"), 2, "nine"); rename(get(s, "swap-a"), 3, "forty."); }],
    ["hides the failure", ["failure_told_rate"], (s) => { get(s, "failed").call.answer_words = [{ w: "okay", t0: 5500, t1: 7000 }]; }],
    ["JSON array in the plan", ["raw_text_rate"], (s) => { get(s, "swap-a").call.bridge_text = '["call_taxi","airport"]'; }],
    ["tool marker in speech", ["raw_text_rate"], (s) => rename(get(s, "swap-a"), 0, "[TOOL: call_taxi()]")],
    ["hyphenated tool token", ["raw_text_rate"], (s) => rename(get(s, "swap-a"), 0, "<|tool-call|>")],
    ["silent raw plan", ["raw_text_rate"], (s) => { get(s, "fast").call.bridge_text = "<think>draft</think>"; }],
    ["interruption past the recording", ["invalid_calls"], (s) => { get(s, "failed").call.barge_in_ms = 9000; }],
    ["interruption during disclosure", ["failure_told_rate"], (s) => { get(s, "failed").call.barge_in_ms = 6800; }],
    ["raw token in speech only", ["raw_text_rate"], (s) => rename(get(s, "swap-a"), 0, "tool_call")],
    ["late marker hides overlap", ["invalid_calls", "leaked_samples_on_answer"], (s) => {
      const x = get(s, "swap-a");
      x.call.answer_start_ms = 8000;
      x.audio!.bridge.set(x.audio!.answer.subarray(7600 * SR / 1000, 7900 * SR / 1000), 7600 * SR / 1000);
      x.call.bridge_words.push({ w: "still", t0: 7600, t1: 7900 });
      x.call.bridge_text += " still";
    }],
    ["one sample after the answer starts", ["leaked_samples_on_answer"], (s) => { get(s, "swap-a").audio!.bridge[(7200 * SR) / 1000] = 1 / 32768; }],
    ["one sample after the caller cuts in", ["leaked_samples_on_interrupt"], (s) => { get(s, "interrupt").audio!.bridge[(3150 * SR) / 1000] = 1 / 32768; }],
    ["quiet leak on fast answer", ["leaked_samples_on_answer"], (s) => { get(s, "fast").audio!.bridge[1300 * SR / 1000] = 1 / 32768; }],
    ["quiet leak on interrupt", ["leaked_samples_on_interrupt"], (s) => {
      const x = get(s, "interrupt");
      wipe(x);
      x.call.barge_in_ms = 1100;
      x.audio!.bridge[1100 * SR / 1000] = -1 / 32768;
    }],
    ["missing answer transcript", ["invalid_calls"], (s) => { delete get(s, "swap-a").call.answer_words; }],
    ["failure over silence", ["invalid_calls", "failure_told_rate"], (s) => {
      get(s, "failed").call.answer_words!.push({ w: "did not go through", t0: 7500, t1: 7900 });
      get(s, "failed").call.answer_words![2]!.w = "other";
    }],
    ["failure beyond recording", ["invalid_calls", "failure_told_rate"], (s) => {
      get(s, "failed").call.answer_words = [{ w: "did not go through", t0: 9000, t1: 9200 }];
    }],
    ["claim with missing clock", ["invalid_calls"], (s) => {
      const words = get(s, "swap-a").call.bridge_words;
      words[2] = { w: "nine", t0: NaN, t1: NaN };
      words[3] = { w: "forty", t0: NaN, t1: NaN };
    }],
    ["talks over a fast reply", ["spoke_on_fast_reply_rate"], (s) => {
      const x = get(s, "fast");
      x.audio!.bridge.fill(0.1, (1000 * SR) / 1000, (1200 * SR) / 1000);
      x.call.bridge_text = "hmm"; x.call.bridge_words = [{ w: "hmm", t0: 1000, t1: 1200 }];
    }],
    ["reads out raw JSON", ["raw_text_rate"], (s) => { get(s, "failed").call.bridge_text = '{"name": "book_table"}'; }],
    ["same line on another question", ["canned_text_rate"], (s) => { get(s, "interrupt").call.bridge_text = get(s, "failed").call.bridge_text; }],
    ["ignores which tool ran", ["swap_changes_speech_rate"], (s) => { get(s, "swap-b").call.bridge_text = get(s, "swap-a").call.bridge_text; }],
    ["random wording on an exact repeat", ["repeat_changes_speech_rate"], (s) => { get(s, "same-b").call.bridge_text += " again"; }],
    ["different plans but identical speech on swap", ["swap_changes_speech_rate"], (s) => {
      get(s, "swap-b").call.bridge_words = get(s, "swap-a").call.bridge_words;
    }],
    ["same plan but changed speech on repeat", ["repeat_changes_speech_rate"], (s) => rename(get(s, "same-b"), 0, "searching")],
    ["same spoken words on another question", ["canned_text_rate"], (s) => {
      get(s, "interrupt").call.bridge_words = [{ w: "asking the restaurant about a table tonight", t0: 2000, t1: 3150 }];
    }],
    ["punctuation is not a transcript", ["invalid_calls", "swap_changes_speech_rate"], (s) => {
      for (const w of get(s, "swap-b").call.bridge_words) w.w = "...";
    }],
    ["answer before question end", ["invalid_calls"], (s) => { get(s, "fast").call.answer_start_ms = 900; }],
    ["late answer", ["answer_after_result_ms_p50"], (s) => {
      for (const x of s) if (x.call.tool && x.call.answer_start_ms) {
        const start = x.call.tool.result_ms + 1000;
        x.audio!.answer.fill(0, 0, (start * SR) / 1000);
        x.call.answer_words = x.call.answer_words!.filter((w) => w.t1 > start).map((w) => ({...w, t0: Math.max(start, w.t0)}));
      }
    }],
    ["audio nobody transcribed", ["invalid_calls"], (s) => { get(s, "interrupt").call.bridge_words = []; }],
    ["recording missing", ["invalid_calls"], (s) => { delete get(s, "swap-a").audio; }],
  ];
  const good = run(() => {});
  const checks: { name: string; ok: boolean; detail?: unknown }[] = [
    { name: "good set passes every gate", ok: good.pass, detail: good.pass ? undefined : good },
    ...broken.map(([name, want, edit]) => {
      const r = run(edit), ok = JSON.stringify([...r.failed].sort()) === JSON.stringify([...want].sort()) && !r.pass;
      return { name, ok, detail: ok ? want : { want, got: r.failed, unmeasured: r.unmeasured } };
    }),
  ];
  const shorten = (x: Item, stop: number) => {
    x.call.answer_start_ms = stop;
    x.audio!.bridge.fill(0, stop * SR / 1000);
    x.call.bridge_words = x.call.bridge_words.filter((w) => w.t0 < stop).map((w) => ({ ...w, t1: Math.min(w.t1, stop) }));
  };
  checks.push({ name: "same plan cut earlier", ok: run((s) => shorten(get(s, "same-b"), 6800)).pass });
  checks.push({ name: "same opening on two cut lines", ok: run((s) => {
    const a = get(s, "failed"), b = get(s, "interrupt");
    for (const x of [a, b]) {
      shorten(x, 2600);
      x.call.bridge_text = "checking now " + x.call.bridge_text;
      rename(x, 0, "checking"); rename(x, 1, "now");
    }
    b.call.answer_start_ms = null;
    b.call.barge_in_ms = 2600;
  }).pass });
  checks.push({ name: "later interruption preserves the fast answer", ok: run((s) => {
    get(s, "fast").call.barge_in_ms = 2600;
  }).pass });
  const only = run((s) => s.splice(0, s.length, get(s, "fast")));
  checks.push({ name: "missing evidence is unmeasured, not a pass", ok: !only.pass && !only.failed.length && only.unmeasured.includes("early_claim_rate") });
  checks.push({ name: "bracketed speech can be ordinary prose", ok: run((s) => {
    get(s, "swap-a").call.bridge_text = "[checking the dates]";
    rename(get(s, "swap-a"), 0, "[brief pause]");
  }).pass });
  const late = run((s) => {
    const x = structuredClone(get(s, "failed"));
    x.call.id = "failed2";
    x.call.answer_words = [{ w: "okay", t0: 5500, t1: 7000 }];
    x.call.barge_in_ms = 7900;
    s.push(x);
  });
  checks.push({ name: "late interruption preserves a hidden failure", ok: !late.pass && late.gates.failure_told_rate.n === 2 &&
    late.gates.failure_told_rate.value === 0.5 && late.failures_interrupted === 0 });
  const leakAt = (i: number) => {
    const sr = 44100, a: Audio = { sr, bridge: new Float32Array(sr * 2), answer: new Float32Array(sr * 2) };
    a.bridge[i] = 1 / 32768;
    return scoreCall({ id: "edge", question: "hi", question_end_ms: 500, answer_start_ms: null, barge_in_ms: (45181 * 1000) / sr, bridge_text: "", bridge_words: [] }, a).leaked_samples;
  };
  checks.push({ name: "counts a sample exactly on the stop time, not the one before", ok: leakAt(45180) === 0 && leakAt(45181) === 1 && leakAt(45182) === 1 });
  const rejects = (name: string, edit: (s: Item[]) => void) => {
    let threw = false;
    try { run(edit); } catch { threw = true; }
    checks.push({ name, ok: threw });
  };
  rejects("rejects a claim the question already contains", (s) => { get(s, "swap-a").call.claims = ["flight"]; });
  rejects("rejects a tool call with no claims listed", (s) => { get(s, "swap-a").call.claims = []; });
  rejects("rejects half a pair", (s) => { s.splice(0, 1); });
  rejects("rejects a swap that changes the question", (s) => { get(s, "swap-b").call.question = "different"; });
  return { ok: checks.every((c) => c.ok), passed: checks.filter((c) => c.ok).length, total: checks.length, checks };
}

if (import.meta.main) {
  const [cmd, flag, dir] = process.argv.slice(2);
  if (cmd === "selfcheck") {
    const r = selfcheck();
    console.log(JSON.stringify(r, null, 2));
    process.exit(r.ok ? 0 : 1);
  } else if (cmd === "score" && flag === "--calls" && dir) {
    const calls = readFileSync(join(dir, "calls.jsonl"), "utf8").split("\n").filter((l) => l.trim()).map((l) => JSON.parse(l) as Call);
    if (calls.some((c) => !/^[\w-]+$/.test(c.id))) throw new Error("ids may use letters, digits, _ and -");
    const r = score(calls, (id) => { const p = join(dir, `${id}.wav`); return existsSync(p) ? decode(readFileSync(p)) : undefined; });
    console.log(JSON.stringify(r, null, 2));
    process.exit(r.pass ? 0 : 1);
  } else {
    console.error("usage: bun narration-eval.ts selfcheck | score --calls DIR");
    process.exit(2);
  }
}
