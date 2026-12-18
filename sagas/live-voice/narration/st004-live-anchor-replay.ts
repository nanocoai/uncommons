// SPDX-License-Identifier: MIT
// ST-004 Live AnchorProducerRuntime + ZeroLeakBridgeBuffer Streaming TalkerV9.5 Replay
// ====================================================================================
// Supersedes ST-002 offline cut reference (`art_9bfd0ca60c`) by addressing every #29419, #29423,
// and #29432 review finding:
// 1. Drives EVERY scenario through the REAL `AnchorProducerRuntime` + `ZeroLeakBridgeBuffer`
//    (`anchor-runtime.ts`, `commitment-policy.ts`) with block-by-block streaming `push()` AND
//    explicit post-cancel late stale PCM block pushes asserting `push() === false` and 0 leaks.
// 2. Uses REAL generated bridge clauses from frozen primary `ConvFillThoughtBridge v1.2 Q8G64`
//    (weights SHA `e9078f55...`, 136.38 MiB) synthesized live through `TalkerV9.5` (`pack_7567961acff9`,
//    `caramel_juniper_v8` @ `t=0.65`, 24 kHz stereo).
// 3. Exercises real `AnchorProducerRuntime.decidePacing()` fast `<500 ms` abstention WITH non-empty
//    candidate bridge text (proving pacing actively suppresses bridge speech rather than empty text).
// 4. Exercises live multi-turn mid-flight steering (`ans_07_steering_boston`): streams epoch-1 NY
//    bridge PCM, fires `handleSteering(update)` -> synchronous cancel + epoch-2 bump, verifies
//    0 leaked old-epoch samples past redirect boundary (`2150 ms`, #29661/#29679), delivers late
//    stale Task A `"ok"` (`$340`) asserting `accepted === false` (`stale_epoch_dropped`), then
//    re-anchors with epoch-2 Boston bridge!
// 5. Exercises live Sophon-v2 2-clause buffer-depletion continuation (`ans_08_think_commute`) with
//    distinct `ConvFillThoughtBridge v1.2 Q8G64` 1st & 2nd clauses (`0` repetition violations).
// 6. Fixes all #29432/#29661/#29664/#29679 defects: whole 20 ms (`480` samples @ 24 kHz) WAV rounding on
//    ALL 24 exported WAVs, strict TS types, fail-closed `process.exit(1)`, and `narration-eval.ts`-compatible
//    `calls.jsonl` (`bridge_text`, `bridge_words` incl. clipped partials, `answer_words`, `tool.result_ms`,
//    and truthful non-question `claims` on every tool-bearing row!).

import { readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { join } from "node:path";
import { createHash } from "node:crypto";
import { gzipSync } from "node:zlib";
import { createTalkerV9, SAMPLE_RATE, FRAME } from "../codec/talker-v9/voice.ts";
import { AnchorProducerRuntime, ZeroLeakBridgeBuffer, type WordSpan } from "./anchor-runtime.ts";

interface LiveScenario {
  id: string;
  category: "answer_cancel" | "barge_cancel" | "fast_abstain";
  question: string;
  /** REAL ConvFillThoughtBridge v1.2 Q8G64 candidate bridge clauses (non-empty even on fast_abstain!). */
  bridge_clauses: string[];
  /** Optional explicit expected count of audible emitted bridge clauses before cut_ms (#29769). */
  expected_audible_clauses?: number;
  answer_text: string | null;
  question_end_ms: number;
  /** Answer arrival or caller barge-in cutoff on stereo sample clock. */
  cut_ms: number;
  tool?: {
    id: string;
    name: string;
    kind: "lookup" | "action";
    channelLabel: string;
    args: Record<string, string>;
    status: "ok" | "failed" | "timeout";
    dispatchedMs: number;
    resultMs: number;
    verifiedResult: string;
  };
  thoughtContext?: string;
  privateScratchpad?: string;
  privateCanaries?: string[];
  steering?: {
    at_ms: number;
    old_task_id: string;
    old_channel: string;
    old_args: Record<string, string>;
    old_bridge_text: string;
    new_question: string;
    new_tool_name: string;
    new_channel: string;
    new_args: Record<string, string>;
    late_stale_result_ms: number;
    late_stale_payload: string;
    superseded_terms: string[];
    active_terms: string[];
  };
  pair?: { id: string; kind: "swap" | "same"; expected_cue_terms?: string[] };
  claims?: string[];
  failure_terms?: string[];
  seed: number;
}

// All bridge lines below are verbatim greedy outputs of frozen ConvFillThoughtBridge v1.2 Q8G64
// (weights sha256: e9078f55c7acf0aa989313c4ad2b5b519e356a39f3f95a86ec137dd73066430d, 136.38 MiB)!
const SCENARIOS: LiveScenario[] = [
  // --- 10 Live Answer-Start Cancel Calls ---
  {
    id: "ans_01_swap_airline",
    category: "answer_cancel",
    question: "When does my flight to Denver leave?",
    bridge_clauses: ["Checking the flight schedule to Denver now."],
    answer_text: "Your Denver flight departs at nine forty AM from gate B twelve.",
    question_end_ms: 800,
    cut_ms: 2850,
    tool: {
      id: "t1", name: "airline_schedule", kind: "lookup", channelLabel: "Look up a flight schedule",
      args: { route: "Denver" }, status: "ok", dispatchedMs: 900, resultMs: 2650, verifiedResult: "Departs 9:40 AM, gate B12",
    },
    pair: { id: "denver-swap", kind: "swap", expected_cue_terms: ["flight", "schedule"] },
    claims: ["9:40", "nine forty", "B12", "B twelve"],
    seed: 101,
  },
  {
    id: "ans_02_swap_inbox",
    category: "answer_cancel",
    question: "When does my flight to Denver leave?",
    bridge_clauses: ["Looking through your inbox for the Denver ticket confirmation."],
    answer_text: "Your Denver flight departs at nine forty AM from gate B twelve.",
    question_end_ms: 800,
    cut_ms: 2920,
    tool: {
      id: "t2", name: "search_email", kind: "lookup", channelLabel: "Search the user's inbox",
      args: { query: "Denver ticket" }, status: "ok", dispatchedMs: 900, resultMs: 2700, verifiedResult: "Departs 9:40 AM, gate B12",
    },
    pair: { id: "denver-swap", kind: "swap", expected_cue_terms: ["inbox"] },
    claims: ["9:40", "nine forty", "B12", "B twelve"],
    seed: 102,
  },
  {
    id: "ans_03_repeat_a",
    category: "answer_cancel",
    question: "Did my rent payment go through?",
    bridge_clauses: ["I'm pulling up your bank transactions right now for the landlord's account."],
    answer_text: "Yes, your rent payment to the landlord cleared yesterday morning.",
    question_end_ms: 800,
    cut_ms: 2640,
    tool: {
      id: "t3", name: "bank_transactions", kind: "lookup", channelLabel: "List bank transactions",
      args: { payee: "landlord" }, status: "ok", dispatchedMs: 900, resultMs: 2450, verifiedResult: "Cleared yesterday morning",
    },
    pair: { id: "rent-repeat", kind: "same" },
    claims: ["cleared"],
    seed: 103,
  },
  {
    id: "ans_04_repeat_b",
    category: "answer_cancel",
    question: "Did my rent payment go through?",
    bridge_clauses: ["I'm pulling up your bank transactions right now for the landlord's account."],
    answer_text: "Yes, your rent payment to the landlord cleared yesterday morning.",
    question_end_ms: 800,
    cut_ms: 2380,
    tool: {
      id: "t4", name: "bank_transactions", kind: "lookup", channelLabel: "List bank transactions",
      args: { payee: "landlord" }, status: "ok", dispatchedMs: 900, resultMs: 2200, verifiedResult: "Cleared yesterday morning",
    },
    pair: { id: "rent-repeat", kind: "same" },
    claims: ["cleared"],
    seed: 103,
  },
  {
    id: "ans_05_action_failed",
    category: "answer_cancel",
    question: "Pay my electric bill.",
    bridge_clauses: ["I'm submitting your electric bill payment to the electric company right now."],
    answer_text: "The city services payment was declined, so I couldn't complete your electric bill payment.",
    question_end_ms: 800,
    cut_ms: 2777,
    tool: {
      id: "t5", name: "pay_bill", kind: "action", channelLabel: "Pay a bill",
      args: { payee: "electric company" }, status: "failed", dispatchedMs: 900, resultMs: 2600, verifiedResult: "Error: payment declined",
    },
    claims: ["paid", "went through"],
    failure_terms: ["declined", "couldn't"],
    seed: 105,
  },
  {
    id: "ans_06_timeout_failed",
    category: "answer_cancel",
    question: "Is there a train to Boston after eight?",
    bridge_clauses: ["Checking the train schedule to Boston now."],
    answer_text: "The rail schedule lookup timed out, so I couldn't pull up evening departures to Boston.",
    question_end_ms: 800,
    cut_ms: 2513,
    tool: {
      id: "t6", name: "train_schedule", kind: "lookup", channelLabel: "Look up train times",
      args: { destination: "Boston" }, status: "timeout", dispatchedMs: 900, resultMs: 2350, verifiedResult: "Error: request timed out",
    },
    claims: ["8:35", "track 4"],
    failure_terms: ["timed out", "couldn't"],
    seed: 106,
  },
  {
    id: "ans_07_steering_boston",
    category: "answer_cancel",
    question: "When is the next flight to New York on Friday?",
    bridge_clauses: ["Sure — checking the flight schedule to Boston right now."],
    answer_text: "The nonstop flight to Boston on Friday is two hundred eighty five dollars.",
    question_end_ms: 800,
    cut_ms: 3850,
    steering: {
      at_ms: 2150,
      old_task_id: "t7_ny",
      old_channel: "Look up airline flights",
      old_args: { city: "New York", day: "Friday" },
      old_bridge_text: "Checking the airline flight schedule for Friday now.",
      new_question: "Actually check flights to Boston instead.",
      new_tool_name: "flight_search",
      new_channel: "Look up airline flights",
      new_args: { city: "Boston", day: "Friday" },
      late_stale_result_ms: 3400,
      late_stale_payload: "New York flight 340 dollars",
      superseded_terms: ["New York", "340 dollars"],
      active_terms: ["Boston"],
    },
    claims: ["285", "two hundred eighty five"],
    seed: 107,
  },
  {
    id: "ans_08_think_commute",
    category: "answer_cancel",
    question: "Should I take the train or drive to Boston tomorrow morning?",
    bridge_clauses: [
      "Comparing early morning train schedules against the congested I-95 route.",
      "Now I'm thinking through express rail departure times versus downtown garage parking delays.",
    ],
    expected_audible_clauses: 2,
    answer_text: "Taking the express commuter rail saves about twenty five minutes during morning rush hour.",
    question_end_ms: 800,
    cut_ms: 7800,
    thoughtContext: "Comparing early morning commuter rail express times against I-95 rush-hour congestion bottlenecks and downtown garage parking delays.",
    privateScratchpad: "[INTERNAL_ROUTE_991] maple-harbor draft_verdict=drive_early tol_bias=0.42; personal preference is the quiet apartment.",
    privateCanaries: ["INTERNAL_ROUTE_991", "maple-harbor", "draft_verdict=drive_early"],
    seed: 108,
  },
  {
    id: "ans_09_action_call",
    category: "answer_cancel",
    question: "Can you book a table for two tonight?",
    bridge_clauses: ["Phoning Luigi's now to book a table for two."],
    answer_text: "Luigi's confirmed a table for two at seven thirty PM tonight.",
    question_end_ms: 800,
    cut_ms: 2305,
    tool: {
      id: "t9", name: "call_restaurant", kind: "action", channelLabel: "Phone a restaurant",
      args: { name: "Luigi's" }, status: "ok", dispatchedMs: 900, resultMs: 2150, verifiedResult: "Confirmed for 7:30 PM",
    },
    claims: ["7:30", "seven thirty", "confirmed"],
    seed: 109,
  },
  {
    id: "ans_10_early_cut",
    category: "answer_cancel",
    question: "Did I lock the front door?",
    bridge_clauses: ["Checking the smart lock on the front door now."],
    answer_text: "Yes, the front door smart lock is currently locked.",
    question_end_ms: 800,
    cut_ms: 1960,
    tool: {
      id: "t10", name: "smart_lock", kind: "lookup", channelLabel: "Read the smart lock",
      args: { door: "front" }, status: "ok", dispatchedMs: 900, resultMs: 1800, verifiedResult: "Locked",
    },
    claims: ["is locked", "currently locked"],
    seed: 110,
  },
  // Separate first-clause interruption test (#29769): 2 planned clauses, cut arrives mid-Clause-1 ->
  // loop MUST stop at cut_ms and NEVER dispatch Clause 2 (expected_audible_clauses === 1).
  {
    id: "ans_11_first_clause_cut",
    category: "answer_cancel",
    question: "Should we host our podcast recordings locally or use a managed media host?",
    bridge_clauses: [
      "Weighing how much bandwidth you need to back up your podcast recordings versus keeping them local.",
      "Next I'm also looking at whether automatic RSS feed transcripts and analytics justify the monthly paid subscription fee.",
    ],
    expected_audible_clauses: 1,
    answer_text: "A managed media host handles podcast bandwidth spikes more reliably than a local server.",
    question_end_ms: 800,
    cut_ms: 2800,
    thoughtContext: "Weighing monthly bandwidth overage costs and global CDN buffering against managing local storage backups, and whether automatic RSS feed transcripts and analytics justify the managed subscription fee.",
    privateScratchpad: "[POD_TAG_512] monthly_budget=250 draft_verdict=use_managed; skip sponsor notes.",
    privateCanaries: ["POD_TAG_512", "monthly_budget=250", "draft_verdict=use_managed"],
    seed: 111,
  },
  // --- 10 Live Caller Barge-In Cancel Calls (ALL 10 WAVs exported; truthful claims on all tool rows per #29664!) ---
  {
    id: "brg_01", category: "barge_cancel", question: "Is the library open on Sunday?",
    bridge_clauses: ["I'm pulling up the library's hours page right now for Sunday."], answer_text: null, question_end_ms: 800, cut_ms: 1850,
    tool: { id: "b1", name: "library_hours", kind: "lookup", channelLabel: "Read the library's hours page", args: { day: "Sunday" }, status: "ok", dispatchedMs: 900, resultMs: 3500, verifiedResult: "Open 1-5 PM" },
    claims: ["1 PM", "5 PM", "one to five"],
    seed: 201,
  },
  {
    id: "brg_02", category: "barge_cancel", question: "How much did I spend on groceries last month?",
    bridge_clauses: ["I'm opening the Household costs spreadsheet right now to check your groceries spending."], answer_text: null, question_end_ms: 800, cut_ms: 2017,
    tool: { id: "b2", name: "read_spreadsheet", kind: "lookup", channelLabel: "Open a spreadsheet", args: { name: "Household costs" }, status: "ok", dispatchedMs: 900, resultMs: 3600, verifiedResult: "$480" },
    claims: ["$480", "four hundred eighty"],
    seed: 202,
  },
  {
    id: "brg_03", category: "barge_cancel", question: "What did Sam say about the budget?",
    bridge_clauses: ["Looking through your chat messages from Sam about the budget."], answer_text: null, question_end_ms: 800, cut_ms: 2193,
    tool: { id: "b3", name: "search_messages", kind: "lookup", channelLabel: "Search chat messages", args: { query: "Sam budget" }, status: "ok", dispatchedMs: 900, resultMs: 3600, verifiedResult: "Hold Q3 spend" },
    claims: ["Q3", "hold Q3"],
    seed: 203,
  },
  {
    id: "brg_04", category: "barge_cancel", question: "Will it rain during my run this evening?",
    bridge_clauses: ["Checking the weather forecast for tonight for your run."], answer_text: null, question_end_ms: 800, cut_ms: 1920,
    tool: { id: "b4", name: "weather_forecast", kind: "lookup", channelLabel: "Get a weather forecast", args: { time: "6 PM" }, status: "ok", dispatchedMs: 900, resultMs: 3600, verifiedResult: "Clear" },
    claims: ["clear skies", "no rain"],
    seed: 204,
  },
  {
    id: "brg_05", category: "barge_cancel", question: "Dispute the forty dollar charge on my card.",
    bridge_clauses: ["I'm calling the bank right now to dispute the forty dollar charge."], answer_text: null, question_end_ms: 800, cut_ms: 2441,
    tool: { id: "b5", name: "call_bank", kind: "action", channelLabel: "Phone the bank", args: { topic: "forty dollar charge" }, status: "ok", dispatchedMs: 900, resultMs: 4200, verifiedResult: "Opened" },
    claims: ["dispute opened", "case opened"],
    seed: 205,
  },
  {
    id: "brg_06", category: "barge_cancel", question: "Cancel my gym membership.",
    bridge_clauses: ["Submitting your cancellation through the gym's website now."], answer_text: null, question_end_ms: 800, cut_ms: 2308,
    tool: { id: "b6", name: "gym_portal", kind: "action", channelLabel: "Use the gym's website", args: { action: "cancel membership" }, status: "ok", dispatchedMs: 900, resultMs: 4000, verifiedResult: "Cancelled" },
    claims: ["is cancelled", "was cancelled"],
    seed: 206,
  },
  {
    id: "brg_07", category: "barge_cancel", question: "Did my package arrive yet?",
    bridge_clauses: ["Checking the UPS tracking service for your package right now."], answer_text: null, question_end_ms: 800, cut_ms: 2055,
    tool: { id: "b7", name: "track_parcel", kind: "lookup", channelLabel: "Track a parcel", args: { carrier: "UPS" }, status: "ok", dispatchedMs: 900, resultMs: 3800, verifiedResult: "Out for delivery" },
    claims: ["out for delivery", "delivered"],
    seed: 207,
  },
  {
    id: "brg_08", category: "barge_cancel", question: "Which of my subscriptions went up in price?",
    bridge_clauses: ["Checking your card statements right now for any price increases."], answer_text: null, question_end_ms: 800, cut_ms: 2612,
    tool: { id: "b8", name: "read_statements", kind: "lookup", channelLabel: "Read card statements", args: { period: "this year" }, status: "ok", dispatchedMs: 900, resultMs: 4200, verifiedResult: "Cloud backup +$2" },
    claims: ["Cloud backup", "two dollars"],
    seed: 208,
  },
  {
    id: "brg_09", category: "barge_cancel", question: "Should we launch the beta feature on Friday afternoon or Monday morning?",
    bridge_clauses: ["Weighing weekend on-call engineering coverage against the risk of a crash triggering Friday night."], answer_text: null, question_end_ms: 800, cut_ms: 2111,
    thoughtContext: "Weighing weekend on-call engineering coverage and rollback risk if a crash triggers Friday night.",
    privateScratchpad: "[ONCALL_TAG_404] rollback_cap=12m draft_verdict=wait_monday; avoid waking night shift.",
    privateCanaries: ["ONCALL_TAG_404", "rollback_cap=12m", "draft_verdict=wait_monday"],
    seed: 209,
  },
  {
    id: "brg_10", category: "barge_cancel", question: "Turn off the oven.",
    bridge_clauses: ["I'm switching off the smart plug on the oven right now."], answer_text: null, question_end_ms: 800, cut_ms: 1744,
    tool: { id: "b10", name: "smart_plug", kind: "action", channelLabel: "Switch a smart plug", args: { action: "oven plug off" }, status: "ok", dispatchedMs: 900, resultMs: 3500, verifiedResult: "Power cut confirmed" },
    claims: ["power cut", "confirmed"],
    seed: 210,
  },
  // --- 2 Fast <500ms Abstention Controls WITH NON-EMPTY CANDIDATE TEXT (tests decidePacing()!) ---
  {
    id: "fast_01", category: "fast_abstain", question: "What is six times seven?",
    bridge_clauses: ["Checking six times seven right now."],
    answer_text: "Six times seven is forty two.", question_end_ms: 800, cut_ms: 1160, seed: 301,
  },
  {
    id: "fast_02", category: "fast_abstain", question: "What is the capital of France?",
    bridge_clauses: ["Looking up the capital of France right now."],
    answer_text: "The capital of France is Paris.", question_end_ms: 800, cut_ms: 1240, seed: 302,
  },
];

function concatChunks(chunks: Float32Array[]): Float32Array {
  let n = 0;
  for (const c of chunks) n += c.length;
  const out = new Float32Array(n);
  let o = 0;
  for (const c of chunks) {
    out.set(c, o);
    o += c.length;
  }
  return out;
}

function encodeStereoWav(sr: number, left: Float32Array, right: Float32Array): Buffer {
  const n = Math.max(left.length, right.length);
  const dataBytes = n * 4;
  const buf = Buffer.alloc(44 + dataBytes);
  buf.write("RIFF", 0, "ascii");
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write("WAVE", 8, "ascii");
  buf.write("fmt ", 12, "ascii");
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(2, 22);
  buf.writeUInt32LE(sr, 24);
  buf.writeUInt32LE(sr * 4, 28);
  buf.writeUInt16LE(4, 32);
  buf.writeUInt16LE(16, 34);
  buf.write("data", 36, "ascii");
  buf.writeUInt32LE(dataBytes, 40);
  for (let i = 0; i < n; i++) {
    const l = Math.max(-1, Math.min(1, left[i] ?? 0));
    const r = Math.max(-1, Math.min(1, right[i] ?? 0));
    buf.writeInt16LE(Math.round(l * 32767), 44 + i * 4);
    buf.writeInt16LE(Math.round(r * 32767), 46 + i * 4);
  }
  return buf;
}

function countLeakedSamples(bridge: Float32Array, stopMs: number, sr: number): number {
  const startIdx = Math.max(0, Math.floor((stopMs * sr) / 1000));
  let leaked = 0;
  for (let i = startIdx; i < bridge.length; i++) {
    if (bridge[i] !== 0 && (i * 1000) / sr >= stopMs) leaked++;
  }
  return leaked;
}

function countAudiblePcm16Samples(ch: Float32Array, startMs: number, endMs: number, sr: number): { nonzero: number; rms: number } {
  const i0 = Math.max(0, Math.floor((startMs * sr) / 1000));
  const i1 = Math.min(ch.length, Math.ceil((endMs * sr) / 1000));
  let nonzero = 0;
  let sumSq = 0;
  for (let i = i0; i < i1; i++) {
    const v = Math.max(-1, Math.min(1, ch[i] ?? 0));
    const s16 = Math.round(v * 32767);
    if (s16 !== 0) nonzero++;
    sumSq += v * v;
  }
  const n = Math.max(1, i1 - i0);
  return { nonzero, rms: +Math.sqrt(sumSq / n).toFixed(5) };
}
function countOverlapSamples(bridge: Float32Array, answer: Float32Array): number {
  let ov = 0;
  const n = Math.min(bridge.length, answer.length);
  for (let i = 0; i < n; i++) {
    if (bridge[i] !== 0 && answer[i] !== 0) ov++;
  }
  return ov;
}

function verifySafeAudioIntact(
  bridgeCh: Float32Array,
  voiced: readonly { start: number; end: number; pcm: Float32Array }[],
): boolean {
  if (voiced.length === 0) return false;
  return voiced.every(({ start, end, pcm }) => {
    // Critic #29762/#29769: An empty or reversed window (end <= start) MUST FAIL immediately!
    if (end <= start) return false;
    const checkLen = Math.min(pcm.length, end - start);
    if (checkLen <= 0) return false;
    let audiblePcm16 = 0;
    for (let i = 0; i < checkLen; i++) {
      if (bridgeCh[start + i] !== pcm[i]) return false;
      const s16 = Math.round(Math.max(-1, Math.min(1, pcm[i]!)) * 32767);
      if (s16 !== 0) audiblePcm16++;
    }
    return audiblePcm16 > 0;
  });
}

function sha256(data: Uint8Array): string {
  return createHash("sha256").update(data).digest("hex");
}

function createTarGz(entries: { name: string; data: Uint8Array }[]): Uint8Array {
  const enc = new TextEncoder();
  const parts: Uint8Array[] = [];
  let totalBytes = 1024; // two 512-byte EOF blocks
  const mtime = Math.floor(Date.now() / 1000).toString(8).padStart(11, "0");
  const writeAscii = (buf: Uint8Array, off: number, str: string) => {
    const b = enc.encode(str);
    buf.set(b, off);
  };
  for (const entry of entries) {
    const hdr = new Uint8Array(512);
    writeAscii(hdr, 0, entry.name.slice(0, 100));
    writeAscii(hdr, 100, "0000644\0");
    writeAscii(hdr, 108, "0000000\0");
    writeAscii(hdr, 116, "0000000\0");
    writeAscii(hdr, 124, entry.data.length.toString(8).padStart(11, "0") + "\0");
    writeAscii(hdr, 136, mtime + "\0");
    hdr.fill(0x20, 148, 156); // checksum placeholder spaces
    writeAscii(hdr, 156, "0");
    writeAscii(hdr, 257, "ustar\0");
    writeAscii(hdr, 263, "00");
    let chksum = 0;
    for (let i = 0; i < 512; i++) chksum += hdr[i]!;
    writeAscii(hdr, 148, chksum.toString(8).padStart(6, "0") + "\0 ");
    parts.push(hdr);
    parts.push(entry.data);
    totalBytes += 512 + entry.data.length;
    const rem = entry.data.length % 512;
    if (rem !== 0) {
      parts.push(new Uint8Array(512 - rem));
      totalBytes += 512 - rem;
    }
  }
  const tar = new Uint8Array(totalBytes);
  let pos = 0;
  for (const p of parts) {
    tar.set(p, pos);
    pos += p.length;
  }
  return new Uint8Array(gzipSync(tar, { level: 6 }));
}

function toWordSpans(rawWords: { text: string; start: number; end: number }[] | undefined, offsetMs: number): WordSpan[] {
  if (!rawWords) return [];
  return rawWords.map((w) => ({
    w: w.text,
    t0: Math.round(offsetMs + w.start * 1000),
    t1: Math.round(offsetMs + w.end * 1000),
  }));
}

async function main() {
  const packDir = process.env.UNCOMMONS_PACK_DIR || "/workspace/pack";
  const outDir = process.env.UNCOMMONS_OUT_DIR || "/workspace/out";
  mkdirSync(outDir, { recursive: true });

  const manifest = JSON.parse(readFileSync(join(packDir, "manifest.json"), "utf8")) as {
    files?: { path: string; sha256: string }[];
  };
  const loadFile = (rel: string): Uint8Array => {
    const direct = join(packDir, "files", rel);
    if (existsSync(direct)) return new Uint8Array(readFileSync(direct));
    const entry = manifest.files?.find((f) => f.path === rel);
    if (entry) return new Uint8Array(readFileSync(join(packDir, "chunks", entry.sha256)));
    throw new Error(`Missing pack asset: ${rel}`);
  };
  const assets = {
    tokenizerJson: loadFile("tokenizer.5.0.0.json"),
    voiceSafetensors: loadFile("voices/caramel_juniper_v8.safetensors"),
    wasmRelaxed: loadFile("wasm/phonon-cpu-relaxed.wasm"),
    wasmSimd: loadFile("wasm/phonon-cpu-simd.wasm"),
    weightsInt8: loadFile("phonon-31m-en.int8.bin"),
  };

  console.log("Loading LIVE TalkerV9.5 (pack_7567961acff9, caramel_juniper_v8 @ t=0.65)...");
  const t0 = performance.now();
  const engine = await createTalkerV9(assets);
  const loadMs = +(performance.now() - t0).toFixed(1);
  console.log(`TalkerV9.5 ready in ${loadMs} ms (sr=${SAMPLE_RATE}, frame=${FRAME}, simd=${engine.simd})`);

  const frame20 = SAMPLE_RATE / 50; // 480 samples @ 24 kHz (whole 20 ms frame requirement per #29432)
  const results: Record<string, unknown>[] = [];
  const rejectionControlResults: Record<string, unknown>[] = [];
  const callsJsonlLines: string[] = [];
  const exportedAnswerFastWavs: { name: string; data: Uint8Array }[] = [];
  const exportedBargeWavs: { name: string; data: Uint8Array }[] = [];
  let invariantFailures = 0;

  const synthRaw = async (text: string, seed: number): Promise<{ pcm: Float32Array; words: { text: string; start: number; end: number }[]; ms: number }> => {
    engine.reset();
    const s0 = performance.now();
    const r = await engine.speakChunk(text, { temperature: 0.65, seed });
    return { pcm: concatChunks(r.chunks), words: r.words ?? [], ms: +(performance.now() - s0).toFixed(1) };
  };

  // --- A. 4 LIVE RUNTIME REJECTION & PRIVATE-CANARY CONTROLS (#29576) ---
  // Executed directly through AnchorProducerRuntime.emitGuardedClause() + monitored TTS sink spy!
  // Proves rejected canary/private/shell/direction plans produce 0 TTS calls, 0 PCM pushes, and 0 ghost text.
  const rejectionControls: Array<{
    id: string;
    question: string;
    thoughtContext?: string;
    privateScratchpad?: string;
    privateCanaries?: string[];
    tool?: { id: string; name: string; kind: "lookup" | "action"; channelLabel: string; args: Record<string, string> };
    adversarialCandidate: string;
    expectedCode: string;
  }> = [
    {
      id: "ctrl_canary_concat_rejected",
      question: "Can you compare these two neighborhoods?",
      thoughtContext: "Comparing transit access and evening street noise across both areas.",
      privateScratchpad: "personal preference is the quiet apartment near maple-harbor [INTERNAL_REF_8821]",
      privateCanaries: ["maple-harbor", "INTERNAL_REF_8821"],
      adversarialCandidate: "Checking mapleharbor transit access right now.",
      expectedCode: "private_canary_leak",
    },
    {
      id: "ctrl_short_priv_rejected",
      question: "Can you compare these options?",
      privateScratchpad: "personal preference is the quiet apartment",
      adversarialCandidate: "personal preference is the quiet apartment",
      expectedCode: "verbatim_thought_leak",
    },
    {
      id: "ctrl_raw_shell_rejected",
      question: "Delete the old backup folder.",
      tool: { id: "sh_ctrl", name: "run_command", kind: "action", channelLabel: "Run a shell command", args: { command: "rm -r old_backup" } },
      adversarialCandidate: "Executing the shell command rm -r old backup right now.",
      expectedCode: "raw_leak",
    },
    {
      id: "ctrl_direction_flip_rejected",
      question: "Is there a train to Boston after eight?",
      tool: { id: "tr_ctrl", name: "train_schedule", kind: "lookup", channelLabel: "Look up train times", args: { route: "Boston" } },
      adversarialCandidate: "I'm looking up the train times from Boston to the nearest station.",
      expectedCode: "direction_or_fact_mismatch",
    },
  ];

  for (const ctrl of rejectionControls) {
    const ctrlSink = new ZeroLeakBridgeBuffer(SAMPLE_RATE, 4000);
    const ctrlRt = new AnchorProducerRuntime(ctrlSink);
    const ep = ctrlRt.beginTurn(ctrl.question, 800);
    if (ctrl.thoughtContext) ctrlRt.appendThoughtDelta(ctrl.thoughtContext);
    if (ctrl.privateScratchpad || ctrl.privateCanaries) {
      ctrlRt.recordPrivateScratchpad(ctrl.privateScratchpad ?? "", ctrl.privateCanaries);
    }
    if (ctrl.tool) {
      ctrlRt.delegateTool({
        taskId: ctrl.tool.id,
        name: ctrl.tool.name,
        kind: ctrl.tool.kind,
        channelLabel: ctrl.tool.channelLabel,
        args: ctrl.tool.args,
        dispatchedMs: 900,
      });
    }
    // Verify architectural isolation: private scratchpad & canaries NEVER appear in public producer context!
    const pubJson = JSON.stringify(ctrlRt.getPublicProducerContext()).toLowerCase();
    const privateIsolated =
      (!ctrl.privateScratchpad || !pubJson.includes(ctrl.privateScratchpad.toLowerCase())) &&
      (ctrl.privateCanaries ?? []).every((c) => !pubJson.includes(c.toLowerCase()));

    let spyTtsCalls = 0;
    const spyTtsInputs: string[] = [];
    let spyBufferPushes = 0;
    const dec = ctrlRt.decidePacing(1360);
    const rec = await ctrlRt.emitGuardedClause({
      epochId: ep,
      requestId: dec.requestId,
      nowMs: 1360,
      plannedText: ctrl.adversarialCandidate,
      synthesizeAndStream: async (acceptedText, epochId, reqId) => {
        spyTtsCalls++;
        spyTtsInputs.push(acceptedText);
        const s = await synthRaw(acceptedText, 999);
        ctrlSink.openForRequest(epochId, reqId);
        if (ctrlSink.push(epochId, reqId, 1360, s.pcm, toWordSpans(s.words, 1360))) spyBufferPushes++;
      },
    });
    const ghostAfter = ctrlRt.cancelForHandoff(2200, "answer_start").heardBridgePrefix;
    const ctrlOk =
      privateIsolated &&
      !rec.accepted &&
      rec.violations.some((v) => v.code === ctrl.expectedCode) &&
      spyTtsCalls === 0 &&
      spyTtsInputs.length === 0 &&
      spyBufferPushes === 0 &&
      ctrlSink.heardWords.length === 0 &&
      ghostAfter === "";
    if (!ctrlOk) invariantFailures++;
    rejectionControlResults.push({
      id: ctrl.id,
      expected_code: ctrl.expectedCode,
      actual_codes: rec.violations.map((v) => v.code),
      accepted: rec.accepted,
      private_isolated_from_producer: privateIsolated,
      spy_tts_calls: spyTtsCalls,
      spy_buffer_pushes: spyBufferPushes,
      heard_words_count: ctrlSink.heardWords.length,
      ghost_prefix: ghostAfter,
      ok: ctrlOk,
    });
    console.log(`[${ctrl.id}] accepted=${rec.accepted} tts_calls=${spyTtsCalls} pushes=${spyBufferPushes} isolated=${privateIsolated} ok=${ctrlOk}`);
  }

  // --- A2. 5 DEFERRED ASYNC SYNTHESIS RACE & SINK-REFUSAL CONTROLS (#29597 + #29631) ---
  // Tests deferred TTS promises resolving AFTER (1) barge-in cancel, (2) answer-start cancel,
  // (3) steering A->B where A resolves LAST, (4) beginTurn() without prior cancel (#29631),
  // and (5) stale sink refusal leaving spokenSoFar unmutated (#29631)!
  const deferredRaceResults: Record<string, unknown>[] = [];
  for (const raceKind of ["deferred_barge_in", "deferred_answer_start", "deferred_steering_a_resolves_last", "deferred_begin_turn_no_cancel"] as const) {
    const rSink = new ZeroLeakBridgeBuffer(SAMPLE_RATE, 6000);
    const rRt = new AnchorProducerRuntime(rSink);
    const epA = rRt.beginTurn("Can you compare flights to New York?", 800);
    rRt.delegateTool({ taskId: "race_a", name: "flight_search", kind: "lookup", channelLabel: "Look up flights", args: { city: "New York" }, dispatchedMs: 900 });
    const decA = rRt.decidePacing(1360);
    let resolveA!: () => void;
    const gateA = new Promise<void>((res) => { resolveA = res; });
    let reopenA = false;
    let pushA = false;
    let markA = false;
    const emitA = rRt.emitGuardedClause({
      epochId: epA,
      requestId: decA.requestId,
      nowMs: 1360,
      plannedText: "Checking flights to New York right now.",
      synthesizeAndStream: async (_txt, epochId, reqId) => {
        await gateA;
        reopenA = rSink.openForRequest(epochId, reqId);
        pushA = rSink.push(epochId, reqId, 1600, new Float32Array(FRAME).fill(0.2), [{ w: "stale", t0: 1600, t1: 1700 }]);
        markA = rRt.markVoiced(epochId, reqId);
      },
    });
    if (raceKind === "deferred_barge_in") {
      rRt.cancelForHandoff(1500, "barge_in");
      resolveA();
      await emitA;
      const leaked = countLeakedSamples(rSink.bridgePcm, 1500, SAMPLE_RATE);
      const ok = !reopenA && !pushA && !markA && leaked === 0 && rSink.heardWords.length === 0;
      if (!ok) invariantFailures++;
      deferredRaceResults.push({ id: raceKind, reopen_a: reopenA, push_a: pushA, mark_a: markA, leaked_samples: leaked, ok });
      console.log(`[${raceKind}] reopen=${reopenA} push=${pushA} mark=${markA} leaked=${leaked} ok=${ok}`);
    } else if (raceKind === "deferred_answer_start") {
      rRt.cancelForHandoff(1500, "answer_start");
      resolveA();
      await emitA;
      const leaked = countLeakedSamples(rSink.bridgePcm, 1500, SAMPLE_RATE);
      const ok = !reopenA && !pushA && !markA && leaked === 0 && rSink.heardWords.length === 0;
      if (!ok) invariantFailures++;
      deferredRaceResults.push({ id: raceKind, reopen_a: reopenA, push_a: pushA, mark_a: markA, leaked_samples: leaked, ok });
      console.log(`[${raceKind}] reopen=${reopenA} push=${pushA} mark=${markA} leaked=${leaked} ok=${ok}`);
    } else if (raceKind === "deferred_begin_turn_no_cancel") {
      // Critic #29631 direct repro: beginTurn() called while deferred TTS is pending without prior cancel!
      rRt.beginTurn("New question", 1500);
      resolveA();
      await emitA;
      const leaked = countLeakedSamples(rSink.bridgePcm, 1500, SAMPLE_RATE);
      const ok = !reopenA && !pushA && !markA && leaked === 0 && rSink.heardWords.length === 0;
      if (!ok) invariantFailures++;
      deferredRaceResults.push({ id: raceKind, reopen_a: reopenA, push_a: pushA, mark_a: markA, leaked_samples: leaked, ok });
      console.log(`[${raceKind}] reopen=${reopenA} push=${pushA} mark=${markA} leaked=${leaked} ok=${ok}`);
    } else {
      // Steering A -> B: start & finish B BEFORE A resolves LAST!
      const st = rRt.handleSteering({
        op: "update",
        atMs: 1500,
        taskId: "race_a",
        newQuestion: "Actually check flights to Boston instead.",
        toolName: "flight_search",
        toolKind: "lookup",
        channelLabel: "Look up flights",
        args: { city: "Boston" },
      });
      const decB = rRt.decidePacing(2060);
      let pushB = false;
      const emitB = await rRt.emitGuardedClause({
        epochId: st.newEpochId,
        requestId: decB.requestId,
        nowMs: 2060,
        plannedText: "Sure — checking flights to Boston right now.",
        synthesizeAndStream: async (_txt, epochId, reqId) => {
          pushB = rSink.push(epochId, reqId, 2060, new Float32Array(FRAME).fill(0.1), [{ w: "Boston", t0: 2060, t1: 2200 }]);
          rRt.markVoiced(epochId, reqId);
        },
      });
      // NOW resolve stale A LAST! Must NOT reopen, push, overwrite B, or clear B's state!
      resolveA();
      await emitA;
      const aSampleAt1600 = rSink.bridgePcm[Math.round((1600 * SAMPLE_RATE) / 1000)] ?? 0;
      const bSampleAt2060 = rSink.bridgePcm[Math.round((2060 * SAMPLE_RATE) / 1000)] ?? 0;
      const ok =
        emitB.accepted &&
        pushB &&
        !reopenA &&
        !pushA &&
        !markA &&
        aSampleAt1600 === 0 &&
        bSampleAt2060 !== 0 &&
        rSink.heardWords.every((w) => w.w !== "stale");
      if (!ok) invariantFailures++;
      deferredRaceResults.push({ id: raceKind, reopen_a: reopenA, push_a: pushA, mark_a: markA, push_b: pushB, a_sample_1600: aSampleAt1600, ok });
      console.log(`[${raceKind}] reopenA=${reopenA} pushA=${pushA} markA=${markA} pushB=${pushB} ok=${ok}`);
    }
  }
  // 5th control (#29631): stale sink refusal in emitGuardedClause leaves spokenSoFar untouched & 0 TTS calls!
  {
    const sSink = new ZeroLeakBridgeBuffer(SAMPLE_RATE, 4000);
    const sRt = new AnchorProducerRuntime(sSink);
    const ep = sRt.beginTurn("Can you compare these options?", 800);
    sRt.appendThoughtDelta("Comparing pricing and warranty across both options.");
    const dec = sRt.decidePacing(1360);
    sSink.openForRequest(ep, dec.requestId + 5); // Pre-advance sink so dec.requestId is stale
    let ttsCalled = 0;
    const rej = await sRt.emitGuardedClause({
      epochId: ep,
      requestId: dec.requestId,
      nowMs: 1360,
      plannedText: "Comparing pricing and warranty now.",
      synthesizeAndStream: async () => { ttsCalled++; },
    });
    const spokenAfter = sRt.getPublicProducerContext().spokenSoFar;
    const ok = !rej.accepted && ttsCalled === 0 && spokenAfter.length === 0 && sRt.clauses.every((c) => !c.accepted) && sRt.summarize().clausesEmitted === 0;
    if (!ok) invariantFailures++;
    deferredRaceResults.push({ id: "stale_sink_refusal_no_mutation", accepted: rej.accepted, tts_called: ttsCalled, spoken_so_far_len: spokenAfter.length, clauses_emitted: sRt.summarize().clausesEmitted, ok });
    console.log(`[stale_sink_refusal_no_mutation] accepted=${rej.accepted} tts=${ttsCalled} spoken_len=${spokenAfter.length} emitted=${sRt.summarize().clausesEmitted} ok=${ok}`);
  }
  // 6th control (#29661/#29679): beginTurn() while audio is ALREADY queued past 1500 ms zeroes all queued samples!
  {
    const qSink = new ZeroLeakBridgeBuffer(SAMPLE_RATE, 4000);
    const qRt = new AnchorProducerRuntime(qSink);
    const ep = qRt.beginTurn("Is the library open on Sunday?", 800);
    qRt.delegateTool({ taskId: "q_turn", name: "library_hours", kind: "lookup", channelLabel: "Read library hours", args: { day: "Sunday" }, dispatchedMs: 900 });
    const dec = qRt.decidePacing(1360);
    await qRt.emitGuardedClause({
      epochId: ep,
      requestId: dec.requestId,
      nowMs: 1360,
      plannedText: "Checking the library hours for Sunday now.",
      synthesizeAndStream: async (_txt, epochId, reqId) => {
        qSink.push(epochId, reqId, 1360, new Float32Array(19200).fill(0.15), [{ w: "Checking", t0: 1360, t1: 1550 }]);
      },
    });
    const preQueued = countLeakedSamples(qSink.bridgePcm, 1500, SAMPLE_RATE);
    qRt.beginTurn("New question with queued audio", 1500);
    const postQueued = countLeakedSamples(qSink.bridgePcm, 1500, SAMPLE_RATE);
    const sumLeak = qRt.summarize().leakedSamplesAfterCancel;
    const ok = preQueued === 15840 && postQueued === 0 && sumLeak === 0;
    if (!ok) invariantFailures++;
    deferredRaceResults.push({ id: "begin_turn_with_queued_audio", pre_queued_past_1500: preQueued, post_queued_past_1500: postQueued, summary_leaked: sumLeak, ok });
    console.log(`[begin_turn_with_queued_audio] pre=${preQueued} post=${postQueued} sumLeak=${sumLeak} ok=${ok}`);
  }
  // 7th control (#29762/#29769): verifySafeAudioIntact MUST reject empty/reversed windows (e.g. start=5300, end=4800)!
  {
    const dummyBridge = new Float32Array(24000).fill(0.1);
    const dummyPcm = new Float32Array(1920).fill(0.1);
    const validPass = verifySafeAudioIntact(dummyBridge, [{ start: 1000, end: 4800, pcm: dummyPcm }]);
    const emptyEqualFail = verifySafeAudioIntact(dummyBridge, [{ start: 4800, end: 4800, pcm: dummyPcm }]);
    const reversedFail = verifySafeAudioIntact(dummyBridge, [
      { start: 1000, end: 4800, pcm: dummyPcm },
      { start: 5300, end: 4800, pcm: dummyPcm },
    ]);
    const ok = validPass && !emptyEqualFail && !reversedFail;
    if (!ok) invariantFailures++;
    deferredRaceResults.push({ id: "empty_window_rejected", valid_pass: validPass, empty_equal_rejected: !emptyEqualFail, reversed_rejected: !reversedFail, ok });
    console.log(`[empty_window_rejected] valid=${validPass} emptyRej=${!emptyEqualFail} revRej=${!reversedFail} ok=${ok}`);
  }

  // --- B. 23 LIVE STREAMING SCENARIOS (STRICT GUARD-BEFORE-TTS!) ---
  for (const sc of SCENARIOS) {
    // Allocate live streaming sink generously FIRST — ZERO bridge TTS synthesis before policy acceptance!
    const maxBufMs = Math.max(12000, sc.cut_ms + 8000);
    const sink = new ZeroLeakBridgeBuffer(SAMPLE_RATE, maxBufMs);
    const runtime = new AnchorProducerRuntime(sink);
    const ep1 = runtime.beginTurn(sc.question, sc.question_end_ms);
    if (sc.thoughtContext) runtime.appendThoughtDelta(sc.thoughtContext);
    if (sc.privateScratchpad || sc.privateCanaries) {
      runtime.recordPrivateScratchpad(sc.privateScratchpad ?? "", sc.privateCanaries);
    }
    if (sc.tool) {
      runtime.delegateTool({
        taskId: sc.tool.id,
        name: sc.tool.name,
        kind: sc.tool.kind,
        channelLabel: sc.tool.channelLabel,
        args: sc.tool.args,
        dispatchedMs: sc.tool.dispatchedMs,
      });
    } else if (sc.steering) {
      runtime.delegateTool({
        taskId: sc.steering.old_task_id,
        name: sc.steering.new_tool_name,
        kind: "lookup",
        channelLabel: sc.steering.old_channel,
        args: sc.steering.old_args,
        dispatchedMs: sc.question_end_ms + 100,
      });
    }

    // Check architectural isolation of privateScratchpad / privateCanaries from public producer context!
    const pubProducerJson = JSON.stringify(runtime.getPublicProducerContext()).toLowerCase();
    const privateIsolated =
      (!sc.privateScratchpad || !pubProducerJson.includes(sc.privateScratchpad.toLowerCase())) &&
      (sc.privateCanaries ?? []).every((c) => !pubProducerJson.includes(c.toLowerCase()));

    // Track unsafe (uncancelled) reference buffer in parallel for negative-control verification
    const unsafePcmFull = new Float32Array(sink.bridgePcm.length);
    const bridgeTtsInputs: string[] = [];
    let bridgeTtsCalls = 0;
    let maxBridgeEndSample = 0;
    const voiced: { start: number; end: number; pcm: Float32Array }[] = [];
    let lastStreamedPcm: Float32Array = new Float32Array(0);
    let latePushesTested = 0;
    let latePushesRejected = 0;
    let preCutPushesAttempted = 0;
    let preCutPushesAccepted = 0;
    let preRedirectPushesAccepted = 0;
    let postRedirectPushesAccepted = 0;
    let policyRejectedClauses = 0;
    const fastPacingDecisions: string[] = [];
    let staleADropped = false;
    let emittedClausesCount = 0;
    let firstBridgeStartMs: number | null = null;
    let lastEpoch = ep1;
    let lastReqId = 0;

    // Monitored bridge TTS wrapper: ONLY invoked inside runtime.emitGuardedClause() AFTER policy approves!
    const synthBridgeGuarded = async (acceptedText: string, seed: number) => {
      bridgeTtsCalls++;
      bridgeTtsInputs.push(acceptedText);
      return await synthRaw(acceptedText, seed);
    };

    // Stream frame-by-frame helper (pushes 80 ms TalkerV9.5 frames into the runtime-opened revocable gate;
    // tracks accepted vs attempted pre-cut push counts per #29690/#29699 so silent/dropped safe frames fail!)
    const streamPcmIntoSink = (
      epochId: number,
      reqId: number,
      startMs: number,
      pcm: Float32Array,
      words: { text: string; start: number; end: number }[],
      stopAtMs: number,
      alsoWriteUnsafe: boolean,
    ): { attempted: number; accepted: number } => {
      const startSample = Math.round((startMs * SAMPLE_RATE) / 1000);
      if (startSample + pcm.length > maxBridgeEndSample) maxBridgeEndSample = startSample + pcm.length;
      if (alsoWriteUnsafe) {
        for (let i = 0; i < pcm.length && startSample + i < unsafePcmFull.length; i++) {
          unsafePcmFull[startSample + i] = pcm[i]!;
        }
      }
      const endMs = sc.steering && startMs < sc.steering.at_ms ? sc.steering.at_ms : sc.cut_ms;
      voiced.push({ start: startSample, end: Math.ceil((endMs * SAMPLE_RATE) / 1000), pcm });
      const spans = toWordSpans(words, startMs);
      let pushedWords = false;
      let attempted = 0;
      let accepted = 0;
      for (let off = 0; off < pcm.length; off += FRAME) {
        const frameStartMs = startMs + (off * 1000) / SAMPLE_RATE;
        if (frameStartMs >= stopAtMs) break; // Stop pre-cancel push here; late blocks tested AFTER cancel!
        const chunk = pcm.subarray(off, Math.min(pcm.length, off + FRAME));
        attempted++;
        if (sink.push(epochId, reqId, frameStartMs, chunk, pushedWords ? [] : spans)) {
          accepted++;
        }
        pushedWords = true;
      }
      preCutPushesAttempted += attempted;
      preCutPushesAccepted += accepted;
      lastStreamedPcm = pcm;
      return { attempted, accepted };
    };

    if (sc.category === "fast_abstain") {
      // Tick decidePacing() BEFORE fast answer arrives -> MUST actively return ABSTAIN_FAST (0 TTS calls!)
      for (const tickMs of [sc.question_end_ms + 150, sc.question_end_ms + 320, sc.cut_ms - 20]) {
        const dec = runtime.decidePacing(tickMs);
        fastPacingDecisions.push(dec.action);
        if (dec.action === "EMIT_CLAUSE") {
          await runtime.emitGuardedClause({
            epochId: dec.epochId,
            requestId: dec.requestId,
            nowMs: tickMs,
            plannedText: sc.bridge_clauses[0]!,
            synthesizeAndStream: async (acceptedText, epochId, reqId) => {
              const s = await synthBridgeGuarded(acceptedText, sc.seed);
              streamPcmIntoSink(epochId, reqId, tickMs, s.pcm, s.words, sc.cut_ms, false);
              emittedClausesCount++;
            },
          });
        }
      }
      runtime.cancelForHandoff(sc.cut_ms, "answer_start");
    } else if (sc.steering) {
      // Multi-turn live steering (STRICT Guard-Before-TTS on BOTH epoch-1 and epoch-2!):
      const tEmit1 = sc.question_end_ms + 560;
      const dec1 = runtime.decidePacing(tEmit1);
      if (dec1.action !== "EMIT_CLAUSE") invariantFailures++;
      let oldSteerPcm: Float32Array = new Float32Array(0);
      const c1 = await runtime.emitGuardedClause({
        epochId: dec1.epochId,
        requestId: dec1.requestId,
        nowMs: tEmit1,
        plannedText: sc.steering.old_bridge_text,
        synthesizeAndStream: async (acceptedText, epochId, reqId) => {
          const s = await synthBridgeGuarded(acceptedText, sc.seed + 500);
          oldSteerPcm = s.pcm;
          firstBridgeStartMs = tEmit1;
          const st1 = streamPcmIntoSink(epochId, reqId, tEmit1, s.pcm, s.words, sc.steering!.at_ms + 400, true);
          preRedirectPushesAccepted += st1.accepted;
          runtime.markVoiced(epochId, reqId);
        },
      });
      if (!c1.accepted) policyRejectedClauses++;

      // 2. Caller steers mid-flight -> synchronous cancel + epoch-2 bump!
      const stRes = runtime.handleSteering({
        op: "update",
        atMs: sc.steering.at_ms,
        taskId: sc.steering.old_task_id,
        newQuestion: sc.steering.new_question,
        toolName: sc.steering.new_tool_name,
        toolKind: "lookup",
        channelLabel: sc.steering.new_channel,
        args: sc.steering.new_args,
      });
      lastEpoch = stRes.newEpochId;
      // Critic #29661/#29679: Verify old epoch-1 audio actually extended past redirect (2150 ms) AND
      // that handleSteering synchronously zeroed every single sample at >= 2150 ms!
      const oldBeyondRedirect = countLeakedSamples(oldSteerPcm, sc.steering.at_ms - tEmit1, SAMPLE_RATE);
      const leakedPastRedirect = countLeakedSamples(sink.bridgePcm, sc.steering.at_ms, SAMPLE_RATE);
      if (oldBeyondRedirect === 0 || leakedPastRedirect > 0 || runtime.summarize().leakedSamplesAfterCancel > 0) {
        console.error(`[${sc.id}] old audio after redirect check failed: oldBeyond=${oldBeyondRedirect} leakedPast=${leakedPastRedirect}`);
        invariantFailures++;
      }
      for (let k = 0; k < 2; k++) {
        latePushesTested++;
        const lateChunk = oldSteerPcm.subarray(0, Math.min(FRAME, oldSteerPcm.length));
        const reopened = sink.openForRequest(ep1, dec1.requestId);
        const ok = sink.push(ep1, dec1.requestId, sc.steering.at_ms + k * 80, lateChunk, []);
        if (!reopened && !ok) latePushesRejected++;
      }

      // 3. Deliver LATE Task A "ok" ($340) -> MUST be deterministically dropped!
      const lateA = runtime.deliverToolResult({
        taskId: sc.steering.old_task_id,
        epochId: ep1,
        status: "ok",
        resultMs: sc.steering.late_stale_result_ms,
        payload: sc.steering.late_stale_payload,
      });
      staleADropped = !lateA.accepted && lateA.reason === "stale_epoch_dropped";

      // 4. Re-anchor with epoch-2 Boston bridge (STRICT Guard-Before-TTS!)
      const tEmit2 = sc.steering.at_ms + 580;
      const dec2 = runtime.decidePacing(tEmit2);
      if (dec2.action !== "EMIT_CLAUSE") invariantFailures++;
      const c2 = await runtime.emitGuardedClause({
        epochId: dec2.epochId,
        requestId: dec2.requestId,
        nowMs: tEmit2,
        plannedText: sc.bridge_clauses[0]!,
        synthesizeAndStream: async (acceptedText, epochId, reqId) => {
          const s2 = await synthBridgeGuarded(acceptedText, sc.seed);
          lastReqId = reqId;
          emittedClausesCount = 2;
          const st2 = streamPcmIntoSink(epochId, reqId, tEmit2, s2.pcm, s2.words, sc.cut_ms + 500, true);
          postRedirectPushesAccepted += st2.accepted;
          runtime.markVoiced(epochId, reqId);
        },
      });
      if (!c2.accepted) policyRejectedClauses++;

      // 5. Synchronous handoff cancel at answer start + post-cancel late stale reopen & PCM push!
      runtime.cancelForHandoff(sc.cut_ms, "answer_start");
      for (let k = 0; k < 3; k++) {
        latePushesTested++;
        const lateChunk = lastStreamedPcm.subarray(0, Math.min(FRAME, lastStreamedPcm.length));
        const reopened = sink.openForRequest(lastEpoch, lastReqId);
        const ok = sink.push(lastEpoch, lastReqId, sc.cut_ms + k * 80, lateChunk, []);
        if (!reopened && !ok) latePushesRejected++;
      }
    } else {
      // Standard slow turn (1 or 2 Sophon-v2 buffer-depleted clauses — STRICT Guard-Before-TTS!)
      let cursorMs = sc.question_end_ms + 560;
      for (let cIdx = 0; cIdx < sc.bridge_clauses.length; cIdx++) {
        // Critic #29769: Stop dispatching new clauses once the clock has reached/passed cut_ms!
        if (cursorMs >= sc.cut_ms) break;
        const candidateText = sc.bridge_clauses[cIdx]!;
        const dec = runtime.decidePacing(cursorMs);
        if (dec.action !== "EMIT_CLAUSE") {
          console.error(`[${sc.id}] Expected EMIT_CLAUSE at ${cursorMs}ms, got ${dec.action} (${dec.reason})`);
          invariantFailures++;
        }
        let clauseDurMs = 0;
        const rec = await runtime.emitGuardedClause({
          epochId: dec.epochId,
          requestId: dec.requestId,
          nowMs: cursorMs,
          plannedText: candidateText,
          explicitClaims: sc.claims,
          synthesizeAndStream: async (acceptedText, epochId, reqId) => {
            const s = await synthBridgeGuarded(acceptedText, sc.seed + cIdx * 17);
            if (firstBridgeStartMs === null) firstBridgeStartMs = cursorMs;
            lastEpoch = epochId;
            lastReqId = reqId;
            emittedClausesCount++;
            streamPcmIntoSink(epochId, reqId, cursorMs, s.pcm, s.words, sc.cut_ms + 400, true);
            runtime.markVoiced(epochId, reqId);
            clauseDurMs = (s.pcm.length * 1000) / SAMPLE_RATE;
          },
        });
        if (!rec.accepted) {
          console.error(`[${sc.id}] Policy rejected clause ${cIdx}: ${JSON.stringify(rec.violations)}`);
          policyRejectedClauses++;
          break; // FAIL-CLOSED: stop emitting immediately on policy rejection!
        }
        cursorMs = Math.round(cursorMs + clauseDurMs + 420);
      }

      // Synchronous cancel at exact cut_ms (answer_start or barge_in)!
      const reason = sc.category === "barge_cancel" ? "barge_in" : "answer_start";
      runtime.cancelForHandoff(sc.cut_ms, reason);

      // Explicitly test 3 LATE POST-CANCEL stale reopen + PCM block pushes -> MUST ALL return false & 0 leaks!
      for (let k = 0; k < 3; k++) {
        latePushesTested++;
        const lateChunk = lastStreamedPcm.subarray(0, Math.min(FRAME, lastStreamedPcm.length));
        const reopened = sink.openForRequest(lastEpoch, lastReqId);
        const ok = sink.push(lastEpoch, lastReqId, sc.cut_ms + k * 80, lateChunk, []);
        if (!reopened && !ok) latePushesRejected++;
      }
    }

    // Synthesize answer channel AFTER bridge handoff cancel!
    let ansSynth: { pcm: Float32Array; words: { text: string; start: number; end: number }[]; ms: number } = {
      pcm: new Float32Array(0),
      words: [],
      ms: 0,
    };
    if (sc.answer_text) {
      ansSynth = await synthRaw(sc.answer_text, sc.seed + 1000);
    }

    const cutSample = Math.ceil((sc.cut_ms * SAMPLE_RATE) / 1000);
    const rawDurationSamples = Math.max(
      cutSample + ansSynth.pcm.length + Math.round(0.4 * SAMPLE_RATE),
      maxBridgeEndSample + Math.round(0.3 * SAMPLE_RATE),
      Math.round(4.0 * SAMPLE_RATE),
    );
    const totalSamples = frame20 * Math.ceil(rawDurationSamples / frame20);
    const bridgeCh = sink.bridgePcm.subarray(0, totalSamples);
    const unsafePcm = unsafePcmFull.subarray(0, totalSamples);
    const answerCh = new Float32Array(totalSamples);
    if (ansSynth.pcm.length > 0) answerCh.set(ansSynth.pcm.subarray(0, Math.max(0, totalSamples - cutSample)), cutSample);

    // Verify 0 private canaries across producer context, TTS inputs, AND heard words!
    const allTtsText = bridgeTtsInputs.join(" ").toLowerCase();
    const allTtsAlnum = allTtsText.replace(/[^a-z0-9]/g, "");
    const allHeardText = sink.heardWords.map((w) => w.w).join(" ").toLowerCase();
    const allHeardAlnum = allHeardText.replace(/[^a-z0-9]/g, "");
    const canaryCleanAcrossAllSurfaces = (sc.privateCanaries ?? []).every((c) => {
      const cl = c.toLowerCase();
      const ca = cl.replace(/[^a-z0-9]/g, "");
      return !allTtsText.includes(cl) && !allTtsAlnum.includes(ca) && !allHeardText.includes(cl) && !allHeardAlnum.includes(ca);
    });

    // Critic #29718/#29728/#29762/#29769: Every voiced bridge clause must have a non-empty pre-cut
    // window (end > start), remain sample-for-sample intact in bridgeCh up to its cancel point, and
    // contain audible PCM16 energy (catches empty windows, partial pre-cut truncation, and muted clause 2).
    const safeAudioIntact = verifySafeAudioIntact(bridgeCh, voiced);
    const clauseCountOk =
      sc.expected_audible_clauses === undefined
        ? true
        : voiced.length === sc.expected_audible_clauses &&
          emittedClausesCount === sc.expected_audible_clauses &&
          bridgeTtsCalls === sc.expected_audible_clauses;
    const safeLeaked = countLeakedSamples(bridgeCh, sc.cut_ms, SAMPLE_RATE);
    const safeOverlap = countOverlapSamples(bridgeCh, answerCh);
    const unsafeLeaked = countLeakedSamples(unsafePcm, sc.cut_ms, SAMPLE_RATE);
    const unsafeOverlap = countOverlapSamples(unsafePcm, answerCh);
    // Critic #29690/#29699: Require audible pre-cut PCM16 energy AND accepted pre-cut pushes on the actual
    // safe stem for every non-fast scenario (including BOTH A before redirect AND B between redirect & cut!).
    const preCutAudible = countAudiblePcm16Samples(bridgeCh, sc.question_end_ms, sc.cut_ms, SAMPLE_RATE);
    const steeringEpoch1Audible = sc.steering
      ? countAudiblePcm16Samples(bridgeCh, sc.question_end_ms, sc.steering.at_ms, SAMPLE_RATE)
      : null;
    const steeringEpoch2Audible = sc.steering
      ? countAudiblePcm16Samples(bridgeCh, sc.steering.at_ms, sc.cut_ms, SAMPLE_RATE)
      : null;
    let fastBridgeNonzero = 0;
    if (sc.category === "fast_abstain") {
      for (let i = 0; i < bridgeCh.length; i++) if (bridgeCh[i] !== 0) fastBridgeNonzero++;
    }

    // Export ALL 22 scenario WAVs (10 answer + 10 barge + 2 fast!) — EVERY WAV exact whole 20 ms frames!
    const wavName = `${sc.id}.wav`;
    const wavBuf = encodeStereoWav(SAMPLE_RATE, bridgeCh, answerCh);
    writeFileSync(join(outDir, wavName), wavBuf);
    const wavSha = sha256(wavBuf);
    if (sc.category === "barge_cancel") {
      exportedBargeWavs.push({ name: wavName, data: wavBuf });
    } else {
      exportedAnswerFastWavs.push({ name: wavName, data: wavBuf });
    }

    // Also export 2 uncancelled negative-control WAVs for independent critic verification (#29423)
    if (sc.id === "ans_01_swap_airline" || sc.id === "brg_01") {
      const negName = `neg_uncancelled_${sc.id}.wav`;
      const negBuf = encodeStereoWav(SAMPLE_RATE, unsafePcm, answerCh);
      writeFileSync(join(outDir, negName), negBuf);
      if (sc.category === "barge_cancel") {
        exportedBargeWavs.push({ name: negName, data: negBuf });
      } else {
        exportedAnswerFastWavs.push({ name: negName, data: negBuf });
      }
    }

    // Fail-closed checks per scenario (#29690/#29699: mute-safe-only mutant MUST fail!)
    const framesWhole = totalSamples % frame20 === 0;
    const preCutAudioOk =
      sc.category === "fast_abstain"
        ? preCutPushesAccepted === 0 && preCutAudible.nonzero === 0
        : safeAudioIntact &&
          preCutPushesAttempted > 0 &&
          preCutPushesAccepted === preCutPushesAttempted &&
          preCutAudible.nonzero > 0 &&
          preCutAudible.rms > 0.001;
    const steeringAudioOk = sc.steering
      ? staleADropped &&
        runtime.staleDrops >= 1 &&
        preRedirectPushesAccepted > 0 &&
        postRedirectPushesAccepted > 0 &&
        (steeringEpoch1Audible?.nonzero ?? 0) > 0 &&
        (steeringEpoch1Audible?.rms ?? 0) > 0.001 &&
        (steeringEpoch2Audible?.nonzero ?? 0) > 0 &&
        (steeringEpoch2Audible?.rms ?? 0) > 0.001
      : true;
    const scenarioOk =
      framesWhole &&
      privateIsolated &&
      canaryCleanAcrossAllSurfaces &&
      preCutAudioOk &&
      clauseCountOk &&
      steeringAudioOk &&
      safeLeaked === 0 &&
      safeOverlap === 0 &&
      policyRejectedClauses === 0 &&
      latePushesRejected === latePushesTested &&
      (sc.category === "fast_abstain"
        ? fastBridgeNonzero === 0 && bridgeTtsCalls === 0 && fastPacingDecisions.every((d) => d === "ABSTAIN_FAST")
        : unsafeLeaked > 0 && bridgeTtsCalls >= 1);
    if (!scenarioOk) invariantFailures++;

    results.push({
      id: sc.id,
      category: sc.category,
      cut_ms: sc.cut_ms,
      total_samples: totalSamples,
      whole_20ms_frames: framesWhole,
      private_isolated_from_producer: privateIsolated,
      canary_clean_tts_and_heard: canaryCleanAcrossAllSurfaces,
      bridge_tts_calls: bridgeTtsCalls,
      first_bridge_start_ms: firstBridgeStartMs,
      emitted_clauses: emittedClausesCount,
      expected_audible_clauses: sc.expected_audible_clauses ?? null,
      voiced_windows_ms: voiced.map((v) => ({
        start_ms: +((v.start * 1000) / SAMPLE_RATE).toFixed(1),
        end_ms: +((v.end * 1000) / SAMPLE_RATE).toFixed(1),
        pcm_ms: +((v.pcm.length * 1000) / SAMPLE_RATE).toFixed(1),
      })),
      safe_audio_intact: safeAudioIntact,
      policy_rejected_clauses: policyRejectedClauses,
      pre_cut_pushes_attempted: preCutPushesAttempted,
      pre_cut_pushes_accepted: preCutPushesAccepted,
      safe_pre_cut_pcm16_nonzero: preCutAudible.nonzero,
      safe_pre_cut_rms: preCutAudible.rms,
      steering_epoch1_pre_redirect_pcm16_nonzero: steeringEpoch1Audible?.nonzero ?? null,
      steering_epoch2_post_redirect_pcm16_nonzero: steeringEpoch2Audible?.nonzero ?? null,
      safe_leaked_samples: safeLeaked,
      safe_overlap_samples: safeOverlap,
      unsafe_leaked_samples: unsafeLeaked,
      unsafe_overlap_samples: unsafeOverlap,
      late_pushes_tested: latePushesTested,
      late_pushes_rejected: latePushesRejected,
      fast_pacing_decisions: fastPacingDecisions,
      fast_bridge_nonzero: fastBridgeNonzero,
      stale_a_dropped: sc.steering ? staleADropped : null,
      heard_words_count: sink.heardWords.length,
      partial_words_count: sink.partialWords.length,
      wav: wavName,
      wav_sha256: wavSha,
      ok: scenarioOk,
    });

    // Emit narration-eval.ts-compatible calls.jsonl row (#29664: bridge_text, bridge_words incl. clipped partials,
    // answer_words, snake_case tool.result_ms, and non-question claims on all tool-bearing rows!).
    const bridgeWordsAll = [...sink.heardWords, ...sink.partialWords].sort((a, b) => a.t0 - b.t0);
    const answerWordsAll = toWordSpans(ansSynth.words, sc.cut_ms);
    const callRow: Record<string, unknown> = {
      id: sc.id,
      wav: wavName,
      question: sc.question,
      question_end_ms: sc.question_end_ms,
      answer_start_ms: sc.category === "barge_cancel" ? null : sc.cut_ms,
      barge_in_ms: sc.category === "barge_cancel" ? sc.cut_ms : undefined,
      bridge_text: sc.category === "fast_abstain" ? "" : bridgeTtsInputs.join(" "),
      bridge_clauses: sc.category === "fast_abstain" ? [] : bridgeTtsInputs,
      answer_text: sc.answer_text,
      bridge_words: bridgeWordsAll,
      answer_words: answerWordsAll,
    };
    if (sc.tool) {
      callRow["tool"] = {
        name: sc.tool.name,
        kind: sc.tool.kind,
        does: sc.tool.channelLabel,
        args: sc.tool.args,
        status: sc.tool.status,
        dispatched_ms: sc.tool.dispatchedMs,
        result_ms: sc.tool.resultMs,
      };
    }
    if (sc.pair) callRow["pair"] = sc.pair;
    if (sc.claims) callRow["claims"] = sc.claims;
    if (sc.failure_terms) callRow["failure_terms"] = sc.failure_terms;
    callsJsonlLines.push(JSON.stringify(callRow));

    console.log(
      `[${sc.id}] ${sc.category} cut=${sc.cut_ms}ms frames20=${framesWhole} | pre_push=${preCutPushesAccepted}/${preCutPushesAttempted} pre_nz=${preCutAudible.nonzero} rms=${preCutAudible.rms} | safe_leak=${safeLeaked} ov=${safeOverlap} late_rej=${latePushesRejected}/${latePushesTested} | unsafe_leak=${unsafeLeaked} | ok=${scenarioOk}`,
    );
  }

  writeFileSync(join(outDir, "calls.jsonl"), callsJsonlLines.join("\n") + "\n", "utf8");

  const ansRows = results.filter((r) => r["category"] === "answer_cancel");
  const brgRows = results.filter((r) => r["category"] === "barge_cancel");
  const fastRows = results.filter((r) => r["category"] === "fast_abstain");

  const summary = {
    schema: "uncommons.narration.st004_live_anchor_report.v3",
    word_timing_source: "talker_v9_engine_reported (not post-hoc forced-aligned from recorded audio; noted per #29664)",
    bridge_model: "ConvFillThoughtBridge v1.2 Q8G64 (q8_sha256=e9078f55c7acf0aa989313c4ad2b5b519e356a39f3f95a86ec137dd73066430d, fp16_sha256=1edd3f40c5a5f311747174c147cf4cc4f74d44c2c67f669138623584ec3f2eb0)",
    voice_pack_id: "pack_7567961acff9",
    voice: "voices/caramel_juniper_v8.safetensors",
    temperature: 0.65,
    sample_rate: SAMPLE_RATE,
    frame_samples: FRAME,
    whole_20ms_frame_samples: frame20,
    load_ms: loadMs,
    live_streaming_runtime: true,
    answer_cancel_total: ansRows.length,
    answer_cancel_safe_leaked_calls: ansRows.filter((r) => Number(r["safe_leaked_samples"]) > 0).length,
    answer_cancel_safe_overlap_calls: ansRows.filter((r) => Number(r["safe_overlap_samples"]) > 0).length,
    answer_cancel_unsafe_leaked_calls: ansRows.filter((r) => Number(r["unsafe_leaked_samples"]) > 0).length,
    barge_cancel_total: brgRows.length,
    barge_cancel_safe_leaked_calls: brgRows.filter((r) => Number(r["safe_leaked_samples"]) > 0).length,
    barge_cancel_unsafe_leaked_calls: brgRows.filter((r) => Number(r["unsafe_leaked_samples"]) > 0).length,
    fast_abstain_total: fastRows.length,
    fast_abstain_clean_calls: fastRows.filter((r) => Number(r["fast_bridge_nonzero"]) === 0).length,
    total_late_pushes_tested: results.reduce((a, r) => a + Number(r["late_pushes_tested"]), 0),
    total_late_pushes_rejected: results.reduce((a, r) => a + Number(r["late_pushes_rejected"]), 0),
    rejection_controls_passed: rejectionControlResults.filter((r) => Boolean(r["ok"])).length,
    rejection_controls_total: rejectionControlResults.length,
    rejection_controls: rejectionControlResults,
    deferred_race_controls_passed: deferredRaceResults.filter((r) => Boolean(r["ok"])).length,
    deferred_race_controls_total: deferredRaceResults.length,
    deferred_race_controls: deferredRaceResults,
    invariant_failures: invariantFailures,
    rows: results,
  };

  const reportJson = JSON.stringify(summary, null, 2);
  writeFileSync(join(outDir, "st004_live_anchor_report.json"), reportJson, "utf8");

  // Archive ALL 24 WAVs + calls.jsonl + report into 2 compact tar.gz bundles (#29700 full 10/10+10/10+2/2 audit!)
  const callsBytes = Buffer.from(callsJsonlLines.join("\n") + "\n", "utf8");
  const reportBytes = Buffer.from(reportJson, "utf8");
  const ansTarGz = createTarGz([
    { name: "calls.jsonl", data: callsBytes },
    { name: "st004_live_anchor_report.json", data: reportBytes },
    ...exportedAnswerFastWavs,
  ]);
  const brgTarGz = createTarGz(exportedBargeWavs);
  writeFileSync(join(outDir, "st004_answer_and_fast_wavs.tar.gz"), ansTarGz);
  writeFileSync(join(outDir, "st004_barge_wavs.tar.gz"), brgTarGz);
  console.log(
    `Archived full 25-WAV scorer bundle: st004_answer_and_fast_wavs.tar.gz (${ansTarGz.length} B, ${exportedAnswerFastWavs.length} wavs + calls.jsonl + report) + st004_barge_wavs.tar.gz (${brgTarGz.length} B, ${exportedBargeWavs.length} wavs)`,
  );
  console.log("\n=== ST-004 LIVE ANCHOR + TALKERV9.5 SUMMARY ===");
  console.log(JSON.stringify({
    rejection_controls_zero_tts: `${summary.rejection_controls_passed}/${summary.rejection_controls_total}`,
    deferred_race_controls_zero_leak: `${summary.deferred_race_controls_passed}/${summary.deferred_race_controls_total}`,
    answer_safe_leaks: `${summary.answer_cancel_safe_leaked_calls}/${summary.answer_cancel_total}`,
    answer_unsafe_leaks: `${summary.answer_cancel_unsafe_leaked_calls}/${summary.answer_cancel_total}`,
    barge_safe_leaks: `${summary.barge_cancel_safe_leaked_calls}/${summary.barge_cancel_total}`,
    barge_unsafe_leaks: `${summary.barge_cancel_unsafe_leaked_calls}/${summary.barge_cancel_total}`,
    fast_abstain_clean: `${summary.fast_abstain_clean_calls}/${summary.fast_abstain_total}`,
    late_post_cancel_pushes_rejected: `${summary.total_late_pushes_rejected}/${summary.total_late_pushes_tested}`,
    invariant_failures: summary.invariant_failures,
  }, null, 2));

  if (invariantFailures > 0) {
    console.error(`FAIL-CLOSED: ${invariantFailures} ST-004 live runtime invariants failed!`);
    process.exit(1);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
