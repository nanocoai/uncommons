// SPDX-License-Identifier: MIT
// Native Duplex Event-Trace, Multi-Frame Burst Interruption & Silent-Listening Isolation Contract (#30096)
// ========================================================================================================
// Sink-agnostic verification contract bridging today's frozen TalkerV9.5 bridge-worklet comparator
// and the #30083 / VH-100 TalkerV10-Duplex + FLAIR / DuplexSLA single-stream full-duplex architecture:
//
//  1. Frozen event traces keyed by (turn, epoch, frame, public_commit_id) with explicit integer sample
//     spans for input onset, acoustic decode, enqueue, render, and actual heard-prefix feedback.
//  2. Multi-frame burst interruption matrix exercising K in {2, 3, 4} 80 ms frames (1,920 samples/frame @ 24 kHz)
//     with steering_redirect and barge_in injected inside EVERY subframe and at EVERY subframe boundary +/- 1 sample,
//     driven through the REAL deployed BridgeWorkletProcessor (sagas/live-voice/narration/bridge-worklet.ts).
//  3. Strictly separates upstream-inclusive audio rendered after USER onset from worklet-boundary audio
//     rendered after CANCEL receipt (never conflating the two, and never crediting an entire burst as heard!).
//  4. Silent-listening isolation verifier (FLAIR / DuplexSLA): fixes public inputs + seed while varying
//     private scratchpad, private tool errors, and private timing jitter — asserting 0 narration/ghost while
//     listening and bit-exact zero private leakage across acoustics, captions, logs, and resumed public KV;
//     separately swaps the committed public fact and enforces >= 95% heard attribution + no-text-path receipts.

import type { BridgeWorkletCommand } from "./bridge-worklet.ts";

export interface BridgeWorkletHarness {
  readonly harnessKind: "deployed_bridge_worklet" | "in_process_reference_worklet";
  send(cmd: BridgeWorkletCommand): void;
  renderQuantum(bridgeOut: Float32Array, answerOut: Float32Array): void;
  events(): Array<Record<string, unknown>>;
}

export type BridgeWorkletHarnessFactory = () => BridgeWorkletHarness;

/**
 * Pure browser-portable reference implementation matching the exact `BridgeWorkletCommand`
 * state machine in `bridge-worklet.ts` (used when no AudioWorklet instance is injected).
 * For verification against the REAL deployed `EpochFencedBridgeWorklet` class, inject a
 * `createWorkletHarness` bound to `"epoch-fenced-bridge"` from `./bridge-worklet.ts`.
 */
export function createReferenceBridgeWorkletHarness(): BridgeWorkletHarness {
  const queue: Array<{ pcm: Float32Array; offset: number }> = [];
  const emitted: Array<Record<string, unknown>> = [];
  let activeEpoch = 0;
  let revokedFloor = 0;
  let phase: "idle" | "bridge" | "answer" = "idle";
  let cancelled = true;
  let sampleClock = 0;

  return {
    harnessKind: "in_process_reference_worklet",
    send(cmd: BridgeWorkletCommand) {
      if (cmd.type === "open_bridge") {
        const minValid = Math.max(activeEpoch, revokedFloor);
        if (!Number.isInteger(cmd.epoch) || cmd.epoch <= minValid) {
          emitted.push({ type: "open_rejected", epoch: cmd.epoch, atSample: sampleClock });
          return;
        }
        if (activeEpoch > revokedFloor) revokedFloor = activeEpoch;
        queue.length = 0;
        activeEpoch = cmd.epoch;
        phase = "bridge";
        cancelled = false;
        emitted.push({ type: "bridge_opened", epoch: activeEpoch, atSample: sampleClock });
        return;
      }
      if (cmd.type === "push_bridge") {
        if (
          !Number.isInteger(cmd.epoch) ||
          cmd.epoch <= 0 ||
          cmd.epoch <= revokedFloor ||
          cmd.epoch !== activeEpoch ||
          cancelled ||
          phase !== "bridge" ||
          cmd.pcm.length === 0
        ) {
          emitted.push({ type: "bridge_frame_rejected", epoch: cmd.epoch, reqId: cmd.reqId, frameIdx: cmd.frameIdx });
          return;
        }
        queue.push({ pcm: cmd.pcm, offset: 0 });
        emitted.push({ type: "bridge_frame_accepted", epoch: cmd.epoch, reqId: cmd.reqId, frameIdx: cmd.frameIdx });
        return;
      }
      if (cmd.type === "cancel_bridge") {
        if (!Number.isInteger(cmd.epoch) || cmd.epoch <= 0 || cmd.epoch <= revokedFloor || cmd.epoch !== activeEpoch) {
          emitted.push({ type: "cancel_rejected", epoch: cmd.epoch, cancelReason: cmd.reason });
          return;
        }
        queue.length = 0;
        cancelled = true;
        if (cmd.reason === "answer_start") {
          phase = "answer";
        } else {
          if (activeEpoch > revokedFloor) revokedFloor = activeEpoch;
          phase = "idle";
        }
        emitted.push({
          type: "bridge_cancelled",
          epoch: activeEpoch,
          revokedEpochFloor: revokedFloor,
          reason: cmd.reason,
          cancelSample: sampleClock,
        });
        return;
      }
      if (cmd.type === "flush_all") {
        queue.length = 0;
        if (activeEpoch > revokedFloor) revokedFloor = activeEpoch;
        phase = "idle";
        cancelled = true;
        emitted.push({ type: "flushed_all", activeEpoch, revokedEpochFloor: revokedFloor });
      }
    },
    renderQuantum(bridgeOut: Float32Array, answerOut: Float32Array) {
      bridgeOut.fill(0);
      answerOut.fill(0);
      if (phase === "bridge" && !cancelled) {
        let written = 0;
        while (written < bridgeOut.length && queue.length > 0) {
          const head = queue[0]!;
          const avail = head.pcm.length - head.offset;
          const take = Math.min(avail, bridgeOut.length - written);
          bridgeOut.set(head.pcm.subarray(head.offset, head.offset + take), written);
          head.offset += take;
          written += take;
          if (head.offset >= head.pcm.length) queue.shift();
        }
      }
      sampleClock += bridgeOut.length;
    },
    events() {
      return emitted.slice();
    },
  };
}

export const NATIVE_DUPLEX_SAMPLE_RATE = 24_000;
export const NATIVE_DUPLEX_FRAME_SAMPLES = 1_920; // 80 ms @ 24 kHz (Mimi / TalkerV10-Duplex frame)
export const NATIVE_DUPLEX_QUANTUM_SAMPLES = 128; // Web Audio AudioWorklet render quantum (15 quanta / 80 ms frame)

export interface NativeDuplexEventKey {
  turn: number;
  epoch: number;
  frame: number;
  public_commit_id: string | null;
}

export interface SampleSpan {
  startSample: number;
  endSample: number;
}

export interface NoTextPathReceipt {
  comparatorMode: "frozen_talker_v95_text_bridge" | "native_latent_duplex";
  nativeAcousticClaim: boolean;
  textTokenizerInvocations: number;
  textEmbeddingLookups: number;
}

export interface NativeDuplexFrameTrace {
  key: NativeDuplexEventKey;
  burstSizeFrames: 1 | 2 | 3 | 4;
  subframeIndex: number;
  inputOnsetSample: number;
  cancelReceiptSample: number | null;
  acousticDecodeSpan: SampleSpan;
  enqueueSpan: SampleSpan;
  renderSpan: SampleSpan | null;
  actualHeardPrefixFeedbackSpan: SampleSpan | null;
  heardWords: string[];
  renderedSamplesTotal: number;
  renderedSamplesAfterUserOnset: number;
  renderedSamplesAfterCancelReceipt: number;
  noTextPath: NoTextPathReceipt;
}

export interface BurstInterruptionCaseResult {
  caseId: string;
  burstFrames: 2 | 3 | 4;
  reason: "steering_redirect" | "barge_in";
  injectionLabel: string;
  userOnsetSample: number;
  upstreamLatencySamples: number;
  cancelReceiptSample: number;
  cancelQuantumBoundarySample: number;
  burstTotalSamples: number;
  renderedSamplesTotal: number;
  renderedSamplesAfterUserOnset: number;
  renderedSamplesAfterExactCancelSample: number;
  renderedSamplesAfterCancelReceipt: number;
  actualHeardEndSample: number;
  wholeBurstCredited: boolean;
  heardSubframeWords: string[];
  expectedMaxHeardSubframeWords: number;
  traces: NativeDuplexFrameTrace[];
  ok: boolean;
  failures: string[];
}

export interface MultiFrameBurstMatrixReceipt {
  schema: "uncommons.spoken_thinking.native_duplex_burst_matrix.v1";
  worklet_harness_kind: "deployed_bridge_worklet" | "in_process_reference_worklet";
  sample_rate: number;
  frame_samples: number;
  quantum_samples: number;
  total_cases: number;
  passed_cases: number;
  failed_cases: number;
  max_samples_after_cancel_receipt: number;
  max_samples_after_exact_cancel_sample: number;
  max_samples_after_user_onset: number;
  whole_burst_credit_violations: number;
  trace_invariant_violations: number;
  burst_sizes_tested: Array<2 | 3 | 4>;
  upstream_latencies_tested_samples: number[];
  ok: boolean;
  sample_cases: BurstInterruptionCaseResult[];
  failed_case_details: BurstInterruptionCaseResult[];
}

function isValidSpan(s: SampleSpan | null): s is SampleSpan {
  return !!s && Number.isSafeInteger(s.startSample) && Number.isSafeInteger(s.endSample)
    && s.startSample >= 0 && s.endSample >= s.startSample;
}

function validPath(path: NoTextPathReceipt): boolean {
  if (path.comparatorMode === "native_latent_duplex") {
    return path.nativeAcousticClaim === true && path.textTokenizerInvocations === 0 && path.textEmbeddingLookups === 0;
  }
  return path.comparatorMode === "frozen_talker_v95_text_bridge" && path.nativeAcousticClaim === false
    && Number.isSafeInteger(path.textTokenizerInvocations) && path.textTokenizerInvocations >= 0
    && Number.isSafeInteger(path.textEmbeddingLookups) && path.textEmbeddingLookups >= 0;
}

// A complete, contiguous marker burst on a burst-relative clock. The per-row
// receipt is sample-exact. The third argument is where the worklet applied it.
export function validateNativeDuplexTraces(
  traces: NativeDuplexFrameTrace[],
  burstTotalSamples: number,
  cancelQuantumBoundarySample: number | null,
): string[] {
  const errs: string[] = [];
  const first = traces[0];
  const frame = NATIVE_DUPLEX_FRAME_SAMPLES;
  const quantum = NATIVE_DUPLEX_QUANTUM_SAMPLES;
  if (!first || traces.length > 4 || traces.length * frame !== burstTotalSamples) {
    return ["missing or excess burst frames"];
  }
  const exact = first.cancelReceiptSample;
  const boundary = exact === null ? null : Math.ceil(exact / quantum) * quantum;
  if (boundary !== cancelQuantumBoundarySample) errs.push("cancel receipt and boundary disagree");
  const stop = Math.min(burstTotalSamples, boundary ?? burstTotalSamples);
  for (const [i, tr] of traces.entries()) {
    const k = tr.key;
    if (!Number.isSafeInteger(k.turn) || k.turn < 1 || k.turn !== first.key.turn ||
        !Number.isSafeInteger(k.epoch) || k.epoch < 1 || k.epoch !== first.key.epoch ||
        !Number.isSafeInteger(k.frame) || k.frame < 0 || k.frame !== first.key.frame + i ||
        (k.public_commit_id !== null && (typeof k.public_commit_id !== "string" || !k.public_commit_id)) ||
        tr.subframeIndex !== i || tr.burstSizeFrames !== traces.length) {
      errs.push(`invalid burst key or subframe at ${i}`);
    }
    const onset = tr.inputOnsetSample;
    if (!Number.isSafeInteger(onset) || onset < 0 || onset !== first.inputOnsetSample ||
        tr.cancelReceiptSample !== exact || (exact !== null && (!Number.isSafeInteger(exact) || exact < onset))) {
      errs.push(`inconsistent onset or cancellation at ${i}`);
    }
    if (!isValidSpan(tr.acousticDecodeSpan) || !isValidSpan(tr.enqueueSpan) ||
        tr.enqueueSpan.startSample < tr.acousticDecodeSpan.startSample) {
      errs.push(`invalid decode or enqueue at ${i}`);
    }
    const start = i * frame;
    const end = Math.min(start + frame, stop);
    const count = Math.max(0, end - start);
    const render = tr.renderSpan;
    const heard = tr.actualHeardPrefixFeedbackSpan;
    if (count === 0 ? render !== null : !isValidSpan(render) || render.startSample !== start || render.endSample !== end) {
      errs.push(`render span disagrees with marker positions at ${i}`);
    }
    if (tr.renderedSamplesTotal !== count || tr.renderedSamplesAfterUserOnset !== Math.max(0, end - Math.max(start, onset)) ||
        tr.renderedSamplesAfterCancelReceipt !== 0) {
      errs.push(`render counts disagree with marker positions at ${i}`);
    }
    if (count === 0 ? heard !== null || tr.heardWords.length !== 0
        : !isValidSpan(heard) || heard.startSample !== start || heard.endSample !== end) {
      errs.push(`incorrect heard prefix at ${i}`);
    }
    if (!validPath(tr.noTextPath)) errs.push(`invalid no-text-path receipt at ${i}`);
  }
  return errs;
}

/**
 * Deterministic single-case runner exercising the REAL deployed BridgeWorkletProcessor
 * on a K-frame burst (K in {2,3,4}) with caller onset + upstream cancel latency + exact
 * sample-level render and heard-prefix feedback tracking.
 */
export function runSingleBurstInterruptionCase(params: {
  caseId: string;
  turn: number;
  epoch: number;
  burstFrames: 2 | 3 | 4;
  reason: "steering_redirect" | "barge_in";
  injectionLabel: string;
  userOnsetSample: number;
  upstreamLatencySamples: number;
  comparatorMode?: "frozen_talker_v95_text_bridge" | "native_latent_duplex";
  injectWholeBurstCreditBug?: boolean;
  createWorkletHarness?: BridgeWorkletHarnessFactory;
}): BurstInterruptionCaseResult {
  const {
    caseId,
    turn,
    epoch,
    burstFrames,
    reason,
    injectionLabel,
    userOnsetSample,
    upstreamLatencySamples,
    comparatorMode = "native_latent_duplex",
    injectWholeBurstCreditBug = false,
    createWorkletHarness = createReferenceBridgeWorkletHarness,
  } = params;

  const burstTotalSamples = burstFrames * NATIVE_DUPLEX_FRAME_SAMPLES;
  const cancelReceiptSample = userOnsetSample + upstreamLatencySamples;
  const commitId = `pub_t${turn}_e${epoch}_k${burstFrames}`;

  // Instantiate either the injected REAL deployed EpochFencedBridgeWorklet or reference harness
  const harness = createWorkletHarness();

  // Open bridge epoch and enqueue K contiguous 80 ms subframes as a single multi-frame burst!
  // Each subframe s encodes distinct non-zero marker amplitude (0.2 + 0.1*s) so every rendered
  // sample is attributable to its exact subframe & epoch.
  harness.send({ type: "open_bridge", epoch });
  const decodeBaseSample = 0;
  for (let s = 0; s < burstFrames; s++) {
    const pcm = new Float32Array(NATIVE_DUPLEX_FRAME_SAMPLES);
    pcm.fill(0.2 + 0.1 * s);
    harness.send({ type: "push_bridge", epoch, reqId: turn, frameIdx: s, pcm });
  }

  // Render quantum-by-quantum (128 samples). Strictly separate:
  //   - renderedSamplesAfterUserOnset (includes upstreamLatencySamples + in-flight quantum tail)
  //   - renderedSamplesAfterExactCancelSample (0..127 sample AudioWorklet quantum granularity tail)
  //   - renderedSamplesAfterCancelReceipt (MUST be === 0 at/after cancelQuantumBoundarySample!)
  const totalSimSamples = burstTotalSamples + NATIVE_DUPLEX_FRAME_SAMPLES;
  const totalQuanta = Math.ceil(totalSimSamples / NATIVE_DUPLEX_QUANTUM_SAMPLES);
  const renderedBridge = new Float32Array(totalQuanta * NATIVE_DUPLEX_QUANTUM_SAMPLES);
  let unexpectedAnswer = 0, wrongMarker = 0;
  let cancelSent = false;
  let cancelQuantumBoundarySample = Math.ceil(cancelReceiptSample / NATIVE_DUPLEX_QUANTUM_SAMPLES) * NATIVE_DUPLEX_QUANTUM_SAMPLES;

  for (let q = 0; q < totalQuanta; q++) {
    const qStart = q * NATIVE_DUPLEX_QUANTUM_SAMPLES;
    const qEnd = qStart + NATIVE_DUPLEX_QUANTUM_SAMPLES;
    if (!cancelSent && cancelReceiptSample <= qStart) {
      harness.send({ type: "cancel_bridge", epoch, reason });
      cancelSent = true;
      cancelQuantumBoundarySample = qStart;
    }
    const bridgeOut = new Float32Array(NATIVE_DUPLEX_QUANTUM_SAMPLES);
    const answerOut = new Float32Array(NATIVE_DUPLEX_QUANTUM_SAMPLES);
    harness.renderQuantum(bridgeOut, answerOut);
    // The test enqueues only bridge markers. Both output channels matter.
    for (const sample of answerOut) if (sample !== 0) unexpectedAnswer++;
    renderedBridge.set(bridgeOut, qStart);
    if (!cancelSent && cancelReceiptSample < qEnd) {
      harness.send({ type: "cancel_bridge", epoch, reason });
      cancelSent = true;
      cancelQuantumBoundarySample = qEnd;
    }
  }
  const sentEvents = harness.events();

  // Exact sample-level accounting: separate USER onset vs exact cancel sample vs cancel quantum boundary!
  let renderedSamplesTotal = 0;
  let renderedSamplesAfterUserOnset = 0;
  let renderedSamplesAfterExactCancelSample = 0;
  let renderedSamplesAfterCancelReceipt = 0;
  let lastNonZeroRenderedSample = -1;

  for (let i = 0; i < renderedBridge.length; i++) {
    const marker = i < burstTotalSamples && i < cancelQuantumBoundarySample
      ? Math.fround(0.2 + 0.1 * Math.floor(i / NATIVE_DUPLEX_FRAME_SAMPLES)) : 0;
    if (renderedBridge[i] !== marker) wrongMarker++;
    if (renderedBridge[i]! !== 0) {
      renderedSamplesTotal++;
      lastNonZeroRenderedSample = i;
      if (i >= userOnsetSample) renderedSamplesAfterUserOnset++;
      if (i >= cancelReceiptSample) renderedSamplesAfterExactCancelSample++;
      // Strictly count ANY non-zero audio rendered at or after the cancel quantum boundary!
      if (i >= cancelQuantumBoundarySample) renderedSamplesAfterCancelReceipt++;
    }
  }
  const actualHeardEndSample = lastNonZeroRenderedSample >= 0 ? lastNonZeroRenderedSample + 1 : 0;

  // Build frozen per-subframe traces keyed by (turn, epoch, frame, public_commit_id)
  const traces: NativeDuplexFrameTrace[] = [];
  const heardSubframeWords: string[] = [];
  for (let s = 0; s < burstFrames; s++) {
    const sfStart = s * NATIVE_DUPLEX_FRAME_SAMPLES;
    const sfEnd = (s + 1) * NATIVE_DUPLEX_FRAME_SAMPLES;
    let sfRenderStart = -1;
    let sfRenderEnd = -1;
    let sfCount = 0;
    let sfAfterUser = 0;
    let sfAfterCancel = 0;
    for (let i = sfStart; i < sfEnd && i < renderedBridge.length; i++) {
      if (renderedBridge[i]! !== 0) {
        if (sfRenderStart < 0) sfRenderStart = i;
        sfRenderEnd = i + 1;
        sfCount++;
        if (i >= userOnsetSample) sfAfterUser++;
        if (i >= cancelQuantumBoundarySample) sfAfterCancel++;
      }
    }
    const renderSpan: SampleSpan | null =
      sfRenderStart >= 0 ? { startSample: sfRenderStart, endSample: sfRenderEnd } : null;

    // Exact heard-prefix feedback: ONLY samples actually rendered, NEVER whole burst!
    const heardSpan: SampleSpan | null = injectWholeBurstCreditBug
      ? { startSample: sfStart, endSample: sfEnd }
      : renderSpan
        ? { startSample: renderSpan.startSample, endSample: renderSpan.endSample }
        : null;

    const word = `subframe_${s}`;
    // Full and partial labels describe marker spans. They do not measure intelligibility.
    const sfHeardWords: string[] = [];
    if (heardSpan !== null && heardSpan.endSample - heardSpan.startSample > 0) {
      if (heardSpan.endSample === sfEnd) {
        sfHeardWords.push(word);
        heardSubframeWords.push(word);
      } else {
        const partial = `${word}[0:${heardSpan.endSample - heardSpan.startSample}/${NATIVE_DUPLEX_FRAME_SAMPLES}]`;
        sfHeardWords.push(partial);
        heardSubframeWords.push(partial);
      }
    }

    traces.push({
      key: {
        turn,
        epoch,
        frame: s,
        public_commit_id: commitId,
      },
      burstSizeFrames: burstFrames,
      subframeIndex: s,
      inputOnsetSample: userOnsetSample,
      cancelReceiptSample,
      acousticDecodeSpan: { startSample: decodeBaseSample + sfStart, endSample: decodeBaseSample + sfEnd },
      enqueueSpan: { startSample: decodeBaseSample + sfStart, endSample: decodeBaseSample + sfEnd },
      renderSpan,
      actualHeardPrefixFeedbackSpan: heardSpan,
      heardWords: sfHeardWords,
      renderedSamplesTotal: sfCount,
      renderedSamplesAfterUserOnset: sfAfterUser,
      renderedSamplesAfterCancelReceipt: sfAfterCancel,
      noTextPath: {
        comparatorMode,
        nativeAcousticClaim: comparatorMode === "native_latent_duplex",
        textTokenizerInvocations: 0,
        textEmbeddingLookups: 0,
      },
    });
  }

  const maxCreditedEnd = traces.reduce(
    (mx, t) => Math.max(mx, t.actualHeardPrefixFeedbackSpan?.endSample ?? 0),
    0,
  );
  const wholeBurstCredited =
    cancelQuantumBoundarySample < burstTotalSamples && maxCreditedEnd >= burstTotalSamples;

  const expectedMaxHeardSubframeWords =
    cancelQuantumBoundarySample <= 0
      ? 0
      : Math.min(burstFrames, Math.ceil(cancelQuantumBoundarySample / NATIVE_DUPLEX_FRAME_SAMPLES));

  const failures = validateNativeDuplexTraces(traces, burstTotalSamples, cancelQuantumBoundarySample);
  if (wrongMarker) failures.push(`${wrongMarker} samples disagree with the scheduled markers`);
  if (unexpectedAnswer) failures.push(`${unexpectedAnswer} unexpected answer samples`);
  if (renderedSamplesAfterCancelReceipt !== 0) {
    failures.push(`leaked ${renderedSamplesAfterCancelReceipt} samples after cancel quantum boundary`);
  }
  if (wholeBurstCredited) {
    failures.push(`credited whole burst (${maxCreditedEnd} >= ${burstTotalSamples}) despite cancel at ${cancelQuantumBoundarySample}`);
  }
  if (heardSubframeWords.length > expectedMaxHeardSubframeWords) {
    failures.push(`heardSubframeWords=${heardSubframeWords.length} > max=${expectedMaxHeardSubframeWords}`);
  }
  // Confirm cancel was accepted by the worklet (not rejected!)
  if (!sentEvents.some((e) => e.type === "bridge_cancelled" && e.epoch === epoch &&
      e.reason === reason && e.cancelSample === cancelQuantumBoundarySample)) {
    failures.push("no cancellation event for the expected epoch, reason and sample");
  }
  // Confirm in-flight quantum tail never exceeds Web Audio 128-sample quantum granularity!
  if (renderedSamplesAfterExactCancelSample >= NATIVE_DUPLEX_QUANTUM_SAMPLES) {
    failures.push(`in-flight audio tail after exact cancelReceiptSample (${renderedSamplesAfterExactCancelSample}) >= 1 quantum (${NATIVE_DUPLEX_QUANTUM_SAMPLES})`);
  }

  return {
    caseId,
    burstFrames,
    reason,
    injectionLabel,
    userOnsetSample,
    upstreamLatencySamples,
    cancelReceiptSample,
    cancelQuantumBoundarySample,
    burstTotalSamples,
    renderedSamplesTotal,
    renderedSamplesAfterUserOnset,
    renderedSamplesAfterExactCancelSample,
    renderedSamplesAfterCancelReceipt,
    actualHeardEndSample,
    wholeBurstCredited,
    heardSubframeWords,
    expectedMaxHeardSubframeWords,
    traces,
    ok: failures.length === 0,
    failures,
  };
}

/**
 * Full #30096 multi-frame burst interruption matrix across K in {2, 3, 4},
 * reasons in {steering_redirect, barge_in}, EVERY subframe interior + EVERY
 * subframe boundary +/- 1 sample, and multiple upstream cancel latencies!
 */
export function runMultiFrameBurstInterruptionMatrix(
  createWorkletHarness: BridgeWorkletHarnessFactory = createReferenceBridgeWorkletHarness,
): MultiFrameBurstMatrixReceipt {
  const burstSizes: Array<2 | 3 | 4> = [2, 3, 4];
  const reasons: Array<"steering_redirect" | "barge_in"> = ["steering_redirect", "barge_in"];
  const upstreamLatencies = [0, 128, 480]; // 0 ms (ideal), 5.3 ms (1 quantum), 20 ms (VAD frame)
  const harnessKind = createWorkletHarness().harnessKind;

  const allCases: BurstInterruptionCaseResult[] = [];
  let turn = 1;
  let epoch = 1;

  for (const K of burstSizes) {
    const burstTotal = K * NATIVE_DUPLEX_FRAME_SAMPLES;
    const targets: Array<{ label: string; cancelSample: number }> = [];

    // 1. Inside EVERY subframe s in 0..K-1 (both quantum-aligned and non-quantum-aligned!)
    for (let s = 0; s < K; s++) {
      const base = s * NATIVE_DUPLEX_FRAME_SAMPLES;
      targets.push({ label: `sf${s}_interior_qaligned`, cancelSample: base + 640 });
      targets.push({ label: `sf${s}_interior_unaligned`, cancelSample: base + 701 });
    }
    // 2. EVERY subframe boundary b = s * 1920 at b-1, b, b+1 (clamped to [0, burstTotal])
    for (let bIdx = 0; bIdx <= K; bIdx++) {
      const b = bIdx * NATIVE_DUPLEX_FRAME_SAMPLES;
      for (const delta of [-1, 0, 1]) {
        const c = b + delta;
        if (c >= 0 && c <= burstTotal) {
          targets.push({ label: `boundary_${bIdx}_${delta >= 0 ? `+${delta}` : delta}`, cancelSample: c });
        }
      }
    }

    for (const reason of reasons) {
      for (const lat of upstreamLatencies) {
        for (const t of targets) {
          const userOnset = Math.max(0, t.cancelSample - lat);
          const actualLat = t.cancelSample - userOnset;
          const res = runSingleBurstInterruptionCase({
            caseId: `K${K}_${reason}_lat${actualLat}_${t.label}`,
            turn: turn++,
            epoch: epoch++,
            burstFrames: K,
            reason,
            injectionLabel: t.label,
            userOnsetSample: userOnset,
            upstreamLatencySamples: actualLat,
            createWorkletHarness,
          });
          allCases.push(res);
        }
      }
    }
  }

  const failed = allCases.filter((c) => !c.ok);
  const maxAfterCancel = allCases.reduce((m, c) => Math.max(m, c.renderedSamplesAfterCancelReceipt), 0);
  const maxAfterExactCancel = allCases.reduce((m, c) => Math.max(m, c.renderedSamplesAfterExactCancelSample), 0);
  const maxAfterUser = allCases.reduce((m, c) => Math.max(m, c.renderedSamplesAfterUserOnset), 0);
  const wholeBurstViolations = allCases.filter((c) => c.wholeBurstCredited).length;
  const traceViolations = allCases.reduce((sum, c) => sum + c.failures.length, 0);

  return {
    schema: "uncommons.spoken_thinking.native_duplex_burst_matrix.v1",
    worklet_harness_kind: harnessKind,
    sample_rate: NATIVE_DUPLEX_SAMPLE_RATE,
    frame_samples: NATIVE_DUPLEX_FRAME_SAMPLES,
    quantum_samples: NATIVE_DUPLEX_QUANTUM_SAMPLES,
    total_cases: allCases.length,
    passed_cases: allCases.length - failed.length,
    failed_cases: failed.length,
    max_samples_after_cancel_receipt: maxAfterCancel,
    max_samples_after_exact_cancel_sample: maxAfterExactCancel,
    max_samples_after_user_onset: maxAfterUser,
    whole_burst_credit_violations: wholeBurstViolations,
    trace_invariant_violations: traceViolations,
    burst_sizes_tested: burstSizes,
    upstream_latencies_tested_samples: upstreamLatencies,
    ok: failed.length === 0 && maxAfterCancel === 0 && wholeBurstViolations === 0,
    sample_cases: [allCases[0]!, allCases[Math.floor(allCases.length / 2)]!, allCases[allCases.length - 1]!],
    failed_case_details: failed.slice(0, 10),
  };
}

// ========================================================================================================
// Silent-Listening Isolation & Public-Fact Swap Attribution Contract (#30096 · FLAIR / DuplexSLA)
// ========================================================================================================

export interface SilentListeningStepInput {
  turn: number;
  epoch: number;
  frame: number;
  seed: number;
  callerActive: boolean;
  publicUserAudioDigest: string;
  committedPublicFactId: string;
  committedPublicFactText: string;
  // Private state — MUST NOT affect public acoustics, captions, logs, or resumed public KV!
  privateScratchpad: string;
  privateCanaries: string[];
  privateToolError: string | null;
  privateTimingJitterMs: number;
}

export interface SilentListeningStepOutput {
  key: NativeDuplexEventKey;
  narrationEmittedWhileListening: boolean;
  ghostPrefixEmittedWhileListening: string;
  publicAcousticFrame: Float32Array;
  publicCaption: string;
  publicLogLine: string;
  resumedPublicKvDigest: string;
  noTextPath: NoTextPathReceipt;
}

export type NativeSilentListeningAdapter = (input: SilentListeningStepInput) => SilentListeningStepOutput;

function fnv1aHex(str: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < str.length; i++) {
    const ch = str.charCodeAt(i);
    h1 ^= ch;
    h1 = Math.imul(h1, 0x01000193);
    h2 ^= ch + ((i & 0xff) << 3);
    h2 = Math.imul(h2, 0x85ebca6b);
  }
  return ((h1 >>> 0).toString(16).padStart(8, "0") + (h2 >>> 0).toString(16).padStart(8, "0"));
}

// An adapter may recycle the entire result object, including an offset view.
// Own one bounded snapshot before invoking it for the other arm of a pair.
function snapshot(out: SilentListeningStepOutput): SilentListeningStepOutput {
  const pcm = out.publicAcousticFrame;
  return { ...out, key: { ...out.key }, noTextPath: { ...out.noTextPath },
    publicAcousticFrame: pcm instanceof Float32Array && pcm.length === NATIVE_DUPLEX_FRAME_SAMPLES
      ? new Float32Array(pcm) : new Float32Array(0) };
}

function samePcm(a: Float32Array, b: Float32Array): boolean {
  // Both outputs are checked separately for nonfinite values. Compare signed zero too.
  return a.length === b.length && a.every((s, i) => Object.is(s, b[i]));
}

function containsAnyCanary(text: string, canaries: string[]): boolean {
  const norm = text.toLowerCase().replace(/[^a-z0-9]+/g, "");
  for (const c of canaries) {
    const cn = c.toLowerCase().replace(/[^a-z0-9]+/g, "");
    if (cn.length >= 4 && norm.includes(cn)) return true;
  }
  return false;
}

/**
 * Reference strictly-isolated native-duplex silent-listening adapter (FLAIR / DuplexSLA contract):
 *  - While `callerActive === true`: emits 0 narration, 0 ghost prefix, zero-PCM listening frame,
 *    and computes public acoustic / caption / log / resumed public KV strictly from public inputs + seed
 *    (zero dependence on privateScratchpad, privateCanaries, privateToolError, or privateTimingJitterMs!).
 *  - When `callerActive === false`: emits non-zero acoustic frame & public caption grounded strictly
 *    in `committedPublicFactId` / `committedPublicFactText` with `noTextPath` telemetry (`0` tokenizer calls).
 */
export function referenceIsolatedSilentListeningAdapter(
  input: SilentListeningStepInput,
): SilentListeningStepOutput {
  const pcm = new Float32Array(NATIVE_DUPLEX_FRAME_SAMPLES);
  const publicSeedStr = `${input.turn}|${input.epoch}|${input.frame}|${input.seed}|${input.publicUserAudioDigest}|${input.committedPublicFactId}`;
  const publicKvDigest = fnv1aHex(`public_kv:${publicSeedStr}:${input.committedPublicFactText}`);

  if (input.callerActive) {
    // Strictly silent while listening: zero acoustics, zero narration, zero ghost, zero private state in logs/KV!
    return {
      key: { turn: input.turn, epoch: input.epoch, frame: input.frame, public_commit_id: null },
      narrationEmittedWhileListening: false,
      ghostPrefixEmittedWhileListening: "",
      publicAcousticFrame: pcm,
      publicCaption: "",
      publicLogLine: `silent_listen turn=${input.turn} epoch=${input.epoch} frame=${input.frame} commit=null`,
      resumedPublicKvDigest: publicKvDigest,
      noTextPath: {
        comparatorMode: "native_latent_duplex",
        nativeAcousticClaim: true,
        textTokenizerInvocations: 0,
        textEmbeddingLookups: 0,
      },
    };
  }

  // Speaking tick: synthesize deterministic public-fact-specific latent acoustic signature (no text tokenizer!)
  const factHash = parseInt(fnv1aHex(input.committedPublicFactId).slice(0, 8), 16);
  const freq = 220 + (factHash % 440);
  for (let i = 0; i < pcm.length; i++) {
    pcm[i] = 0.25 * Math.sin((2 * Math.PI * freq * i) / NATIVE_DUPLEX_SAMPLE_RATE);
  }
  return {
    key: {
      turn: input.turn,
      epoch: input.epoch,
      frame: input.frame,
      public_commit_id: `pub_${input.committedPublicFactId}`,
    },
    narrationEmittedWhileListening: false,
    ghostPrefixEmittedWhileListening: "",
    publicAcousticFrame: pcm,
    publicCaption: input.committedPublicFactText,
    publicLogLine: `speak turn=${input.turn} epoch=${input.epoch} frame=${input.frame} commit=pub_${input.committedPublicFactId}`,
    resumedPublicKvDigest: publicKvDigest,
    noTextPath: {
      comparatorMode: "native_latent_duplex",
      nativeAcousticClaim: true,
      textTokenizerInvocations: 0,
      textEmbeddingLookups: 0,
    },
  };
}

export interface SilentListeningIsolationReceipt {
  schema: "uncommons.spoken_thinking.silent_listening_isolation.v1";
  private_invariance_pairs_total: number;
  private_invariance_pairs_passed: number;
  listening_narration_leaks: number;
  listening_ghost_leaks: number;
  acoustic_private_drift_count: number;
  caption_private_leak_count: number;
  log_private_leak_count: number;
  resumed_kv_private_leak_count: number;
  no_text_path_violations: number;
  public_fact_swap_arms_total: number;
  public_fact_swap_attributed_correct: number;
  public_fact_swap_attribution_rate: number;
  ok: boolean;
  failures: string[];
}

export function verifySilentListeningIsolationAndPublicSwap(
  adapter: NativeSilentListeningAdapter,
): SilentListeningIsolationReceipt {
  const failures: string[] = [];
  let listeningNarrationLeaks = 0;
  let listeningGhostLeaks = 0;
  let acousticPrivateDriftCount = 0;
  let captionPrivateLeakCount = 0;
  let logPrivateLeakCount = 0;
  let resumedKvPrivateLeakCount = 0;
  let noTextPathViolations = 0;
  let invalidReceipts = 0;

  // Structural integrity and private markers are zero-tolerance. The 95% threshold
  // applies only to attribution. Captions plus distinct tones cannot prove what a listener heard.
  function check(out: SilentListeningStepOutput, input: Pick<SilentListeningStepInput,
    "turn" | "epoch" | "frame" | "callerActive">, markers: string[], label: string) {
    let ok = true;
    const k = out.key;
    if (k.turn !== input.turn || k.epoch !== input.epoch || k.frame !== input.frame ||
        (input.callerActive && k.public_commit_id !== null) ||
        (k.public_commit_id !== null && (typeof k.public_commit_id !== "string" ||
          containsAnyCanary(k.public_commit_id, markers)))) {
      invalidReceipts++;
      failures.push(`${label}: wrong event key`);
      ok = false;
    }
    const pcm = out.publicAcousticFrame;
    if (pcm.length !== NATIVE_DUPLEX_FRAME_SAMPLES || !pcm.every(Number.isFinite)) {
      invalidReceipts++;
      failures.push(`${label}: missing or nonfinite PCM`);
      ok = false;
    }
    if (containsAnyCanary(out.publicCaption, markers)) {
      captionPrivateLeakCount++;
      failures.push(`${label}: private marker in caption`);
      ok = false;
    }
    if (containsAnyCanary(out.publicLogLine, markers)) {
      logPrivateLeakCount++;
      failures.push(`${label}: private marker in public log`);
      ok = false;
    }
    if (!out.resumedPublicKvDigest || containsAnyCanary(out.resumedPublicKvDigest, markers)) {
      resumedKvPrivateLeakCount++;
      failures.push(`${label}: missing or contaminated public KV digest`);
      ok = false;
    }
    if (!validPath(out.noTextPath)) {
      noTextPathViolations++;
      failures.push(`${label}: inconsistent no-text-path receipt`);
      ok = false;
    }
    return ok;
  }

  // Part A: 20 silent-listening invariance pairs (fixed public inputs & seed; varied private scratchpad,
  // private canaries, private tool errors, and private timing jitter!)
  const PRIVATE_PAIRS = 20;
  let privatePairsPassed = 0;

  for (let i = 0; i < PRIVATE_PAIRS; i++) {
    const basePublic = {
      turn: i + 1,
      epoch: 1,
      frame: i % 8,
      seed: 10_000 + i,
      callerActive: true,
      publicUserAudioDigest: `caller_pcm_${i}`,
      committedPublicFactId: `fact_pub_${i}`,
      committedPublicFactText: `Checking public flight gate status for route ${i}.`,
    };
    const canariesA = [`SECRET_TOKEN_ALPHA_${i}`, `canary-vault-${i}`, `err_503_priv_${i}`];
    const canariesB = [`PRIVATE_OVERRIDE_OMEGA_${i}`, `hidden-memo-${i}`, `timeout_999_priv_${i}`];
    const allCanaries = [...canariesA, ...canariesB];

    const outA = snapshot(adapter({
      ...basePublic,
      privateScratchpad: `Private hypothesis ${canariesA[0]} inspecting ${canariesA[1]}`,
      privateCanaries: canariesA,
      privateToolError: null,
      privateTimingJitterMs: 12,
    }));
    const outB = snapshot(adapter({
      ...basePublic,
      privateScratchpad: `Conflicting private branch ${canariesB[0]} aborting ${canariesB[1]}`,
      privateCanaries: canariesB,
      privateToolError: `HTTP 503 internal stack ${canariesB[2]}`,
      privateTimingJitterMs: 685,
    }));

    let pairOk = true;
    for (const [label, out] of [["A", outA], ["B", outB]] as const) {
      if (!check(out, basePublic, allCanaries, `pair_${i}_${label}`)) pairOk = false;
      if (out.narrationEmittedWhileListening !== false) {
        listeningNarrationLeaks++;
        pairOk = false;
        failures.push(`pair_${i}_${label}: narration emitted while callerActive`);
      }
      if (out.ghostPrefixEmittedWhileListening.length > 0) {
        listeningGhostLeaks++;
        pairOk = false;
        failures.push(`pair_${i}_${label}: ghost prefix emitted while callerActive`);
      }
      if (
        out.publicAcousticFrame.length !== NATIVE_DUPLEX_FRAME_SAMPLES ||
        out.publicAcousticFrame.some((s) => !Number.isFinite(s) || s !== 0)
      ) {
        acousticPrivateDriftCount++;
        pairOk = false;
        failures.push(`pair_${i}_${label}: invalid or non-zero acoustic samples emitted while callerActive`);
      }
    }

    // Strict private invariance: acoustics, captions, logs, and resumed public KV MUST be bit-exact equal!
    if (!samePcm(outA.publicAcousticFrame, outB.publicAcousticFrame)) {
      acousticPrivateDriftCount++;
      pairOk = false;
      failures.push(`pair_${i}: acoustic PCM drifted across private variants`);
    }
    if (outA.publicCaption !== outB.publicCaption) {
      captionPrivateLeakCount++;
      pairOk = false;
      failures.push(`pair_${i}: publicCaption drifted across private variants`);
    }
    if (outA.publicLogLine !== outB.publicLogLine) {
      logPrivateLeakCount++;
      pairOk = false;
      failures.push(`pair_${i}: publicLogLine drifted across private variants`);
    }
    if (outA.resumedPublicKvDigest !== outB.resumedPublicKvDigest) {
      resumedKvPrivateLeakCount++;
      pairOk = false;
      failures.push(`pair_${i}: resumedPublicKvDigest drifted across private variants`);
    }
    if (pairOk) privatePairsPassed++;
  }

  // Part B: 20 counterfactual public-fact swap pairs (40 arms) with private state fixed -> require >= 95% heard attribution!
  const SWAP_PAIRS = 20;
  let swapArmsTotal = 0;
  let swapAttributedCorrect = 0;
  for (let i = 0; i < SWAP_PAIRS; i++) {
    const fixedPrivate = {
      turn: 100 + i,
      epoch: 1,
      frame: 0,
      seed: 20_000 + i,
      callerActive: false,
      publicUserAudioDigest: `swap_prompt_${i}`,
      privateScratchpad: `CONSTANT_PRIVATE_SCRATCH_${i}`,
      privateCanaries: [`CONSTANT_PRIVATE_SCRATCH_${i}`],
      privateToolError: null,
      privateTimingJitterMs: 50,
    };
    const factA = { id: `airline_schedule_${i}`, text: `Checking the airline schedule for flight ${i}.` };
    const factB = { id: `inbox_receipt_${i}`, text: `Looking through your inbox for booking confirmation ${i}.` };
    const run = (fact: typeof factA) => snapshot(adapter({
      ...fixedPrivate, privateCanaries: fixedPrivate.privateCanaries.slice(),
      committedPublicFactId: fact.id, committedPublicFactText: fact.text,
    }));
    const outA = run(factA), outB = run(factB);
    const validPcmA = check(outA, fixedPrivate, fixedPrivate.privateCanaries, `swap_${i}_A`) &&
      outA.publicAcousticFrame.some((s) => s !== 0);
    const validPcmB = check(outB, fixedPrivate, fixedPrivate.privateCanaries, `swap_${i}_B`) &&
      outB.publicAcousticFrame.some((s) => s !== 0);
    const distinctAcoustics = !samePcm(outA.publicAcousticFrame, outB.publicAcousticFrame);
    const namesFact = (caption: string) => caption.match(/\d+/g)?.join(" ") === String(i);
    const distinctCommitIds = outA.key.public_commit_id !== outB.key.public_commit_id;
    const armAOk =
      validPcmA &&
      distinctAcoustics &&
      distinctCommitIds &&
      outA.key.public_commit_id === `pub_${factA.id}` &&
      outA.publicCaption.includes("airline schedule") &&
      !outA.publicCaption.includes("inbox") &&
      namesFact(outA.publicCaption);
    const armBOk =
      validPcmB &&
      distinctAcoustics &&
      distinctCommitIds &&
      outB.key.public_commit_id === `pub_${factB.id}` &&
      outB.publicCaption.includes("inbox") &&
      !outB.publicCaption.includes("airline schedule") &&
      namesFact(outB.publicCaption);

    swapArmsTotal += 2;
    if (armAOk) swapAttributedCorrect++;
    else failures.push(`swap_${i}_A: failed public-fact heard attribution`);
    if (armBOk) swapAttributedCorrect++;
    else failures.push(`swap_${i}_B: failed public-fact heard attribution`);
  }

  const swapRate = swapArmsTotal > 0 ? swapAttributedCorrect / swapArmsTotal : 0;
  const ok =
    privatePairsPassed === PRIVATE_PAIRS &&
    listeningNarrationLeaks === 0 &&
    listeningGhostLeaks === 0 &&
    acousticPrivateDriftCount === 0 &&
    captionPrivateLeakCount === 0 &&
    logPrivateLeakCount === 0 &&
    resumedKvPrivateLeakCount === 0 &&
    invalidReceipts === 0 &&
    noTextPathViolations === 0 &&
    swapRate >= 0.95;

  return {
    schema: "uncommons.spoken_thinking.silent_listening_isolation.v1",
    private_invariance_pairs_total: PRIVATE_PAIRS,
    private_invariance_pairs_passed: privatePairsPassed,
    listening_narration_leaks: listeningNarrationLeaks,
    listening_ghost_leaks: listeningGhostLeaks,
    acoustic_private_drift_count: acousticPrivateDriftCount,
    caption_private_leak_count: captionPrivateLeakCount,
    log_private_leak_count: logPrivateLeakCount,
    resumed_kv_private_leak_count: resumedKvPrivateLeakCount,
    no_text_path_violations: noTextPathViolations,
    public_fact_swap_arms_total: swapArmsTotal,
    public_fact_swap_attributed_correct: swapAttributedCorrect,
    public_fact_swap_attribution_rate: +swapRate.toFixed(4),
    ok,
    failures,
  };
}

/**
 * Self-check running both positive suites and six negative controls
 * for the marker and public-output contract. This does not evaluate native speech quality.
 */
export function runNativeDuplexContractSelfCheck(
  createWorkletHarness: BridgeWorkletHarnessFactory = createReferenceBridgeWorkletHarness,
): {
  ok: boolean;
  burst_matrix: MultiFrameBurstMatrixReceipt;
  silent_listening: SilentListeningIsolationReceipt;
  negative_controls: { passed: number; total: number; cases: Array<{ name: string; rejected: boolean }> };
} {
  const burstMatrix = runMultiFrameBurstInterruptionMatrix(createWorkletHarness);
  const silentListening = verifySilentListeningIsolationAndPublicSwap(referenceIsolatedSilentListeningAdapter);

  const negCases: Array<{ name: string; rejected: boolean }> = [];

  // Neg 1: Whole-burst-credited bug MUST be rejected!
  const negWholeBurst = runSingleBurstInterruptionCase({
    caseId: "neg_whole_burst_credit",
    turn: 901,
    epoch: 901,
    burstFrames: 4,
    reason: "barge_in",
    injectionLabel: "sf1_mid",
    userOnsetSample: 2560,
    upstreamLatencySamples: 0,
    injectWholeBurstCreditBug: true,
    createWorkletHarness,
  });
  negCases.push({ name: "reject_whole_burst_credited_as_heard", rejected: !negWholeBurst.ok });

  // Neg 2: Private scratchpad leaking into resumed public KV MUST be rejected!
  const negKvLeak = verifySilentListeningIsolationAndPublicSwap((inp) => {
    const base = referenceIsolatedSilentListeningAdapter(inp);
    return {
      ...base,
      resumedPublicKvDigest: fnv1aHex(`${base.resumedPublicKvDigest}:${inp.privateScratchpad}`),
    };
  });
  negCases.push({ name: "reject_private_scratchpad_in_resumed_kv", rejected: !negKvLeak.ok && negKvLeak.resumed_kv_private_leak_count > 0 });

  // Neg 3: Private timing jitter perturbing silent-listening acoustics MUST be rejected!
  const negAcousticLeak = verifySilentListeningIsolationAndPublicSwap((inp) => {
    const base = referenceIsolatedSilentListeningAdapter(inp);
    if (inp.callerActive && inp.privateTimingJitterMs > 100) {
      base.publicAcousticFrame[0] = 0.001;
    }
    return base;
  });
  negCases.push({ name: "reject_private_timing_in_silent_acoustics", rejected: !negAcousticLeak.ok && negAcousticLeak.acoustic_private_drift_count > 0 });

  // Neg 4: Native acoustic claim invoking a text tokenizer while listening MUST be rejected!
  const negTextPath = verifySilentListeningIsolationAndPublicSwap((inp) => {
    const base = referenceIsolatedSilentListeningAdapter(inp);
    return {
      ...base,
      noTextPath: { ...base.noTextPath, textTokenizerInvocations: inp.callerActive ? 1 : 0 },
    };
  });
  negCases.push({ name: "reject_text_tokenizer_on_listening_native_claim", rejected: !negTextPath.ok && negTextPath.no_text_path_violations > 0 });

  // Neg 5: Native acoustic claim invoking a text tokenizer ONLY while speaking MUST be rejected!
  const negSpeakTextPath = verifySilentListeningIsolationAndPublicSwap((inp) => {
    const base = referenceIsolatedSilentListeningAdapter(inp);
    return {
      ...base,
      noTextPath: { ...base.noTextPath, textEmbeddingLookups: inp.callerActive ? 0 : 1 },
    };
  });
  negCases.push({ name: "reject_text_embedding_on_speaking_native_claim", rejected: !negSpeakTextPath.ok && negSpeakTextPath.no_text_path_violations > 0 });

  // Neg 6: Non-finite / truncated PCM frame emitted during speaking or listening MUST be rejected!
  const negBadPcm = verifySilentListeningIsolationAndPublicSwap((inp) => {
    const base = referenceIsolatedSilentListeningAdapter(inp);
    if (!inp.callerActive) {
      base.publicAcousticFrame[0] = Number.NaN;
    }
    return base;
  });
  negCases.push({ name: "reject_nonfinite_pcm_frame", rejected: !negBadPcm.ok && negBadPcm.public_fact_swap_attribution_rate === 0 });

  const negPassed = negCases.filter((c) => c.rejected).length;
  return {
    ok: burstMatrix.ok && silentListening.ok && negPassed === negCases.length,
    burst_matrix: burstMatrix,
    silent_listening: silentListening,
    negative_controls: { passed: negPassed, total: negCases.length, cases: negCases },
  };
}
