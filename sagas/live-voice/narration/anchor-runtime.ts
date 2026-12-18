// SPDX-License-Identifier: MIT
// Anchor-Producer Narration Runtime: Buffer-Depletion Pacing, Epoch-Isolated Steering & Zero-Leak Cancel
// ======================================================================================================
// Shared orchestration layer for Track `frt_78f66d15cd` (`spoken-thinking-and-tool-narration`).
// Runs identically over Arm A (Inkling Self-Anchor KV Snapshot-Restore) and Arm B (ConvFillThoughtBridge).
//
// Core architectural invariants:
// 1. Fast-turn abstention: zero bridge speech if answer commits within `fastAbstainMs` (500 ms).
// 2. Buffer-depletion pacing (Sophon-v2 §4, Table 3): counts BOTH queued PCM audio AND unvoiced text;
//    requests the next clause only when remaining speech < `leadThresholdMs` (1,200 ms), and signals
//    `closeSynthesisSegment` before deliberate waits so streaming TalkerV9.5 never winds down early.
// 3. Epoch-isolated AsyncVoiceBench steering (Delegate / Update / Inspect / Cancel): any caller override
//    synchronously cancels active bridge playback, increments `epochId`, marks prior tasks superseded,
//    and deterministically drops late results from superseded epochs (including late A "ok"!).
// 4. Synchronous zero-leak cancellation (openBridge semantics, art_9b2c7ef216): at `answer_start_ms` or
//    `barge_in_ms`, every bridge sample with `(i * 1000) / sr >= stopMs` is provably 0.0.
// 5. Ghost-text continuation: preserves the exact heard bridge prefix (truncated to `t0 < stopMs`)
//    so the final answer continues cleanly without repeating already-spoken words or barge-in amnesia.

import {
  checkCommitmentPolicy,
  normalizeWords,
  stripRedundantBridgeOpener,
  type PolicyContext,
  type PolicyViolation,
  type ToolContext,
  type ToolKind,
} from "./commitment-policy";

export type SteeringOp = "delegate" | "update" | "narrow" | "inspect" | "cancel";

export interface PacingConfig {
  /** Abstain completely when answer arrives faster than this (default 500 ms). */
  fastAbstainMs: number;
  /** Earliest wait before emitting first grounded clause (default 520 ms). */
  firstClauseDelayMs: number;
  /** Request next clause only when remaining speech lead drops below this (default 1200 ms). */
  leadThresholdMs: number;
  /** Hard upper bound on audible silence before forcing a progress check (default 2400 ms < 3000 ms gate). */
  maxSilenceMs: number;
  /** Estimated speaking duration per word for unvoiced text pacing (default 380 ms/word ~ 158 wpm). */
  msPerWord: number;
  /** Maximum bridge clauses per single wait epoch (default 4). */
  maxClausesPerEpoch: number;
}

export const DEFAULT_PACING_CONFIG: PacingConfig = {
  fastAbstainMs: 500,
  firstClauseDelayMs: 520,
  leadThresholdMs: 1200,
  maxSilenceMs: 2400,
  msPerWord: 380,
  maxClausesPerEpoch: 4,
};

export interface WordSpan {
  w: string;
  t0: number;
  t1: number;
}

export interface BridgeAudioSink {
  /** Synchronously cancels all queued/future bridge audio at `stopMs`. Returns dropped sample count. */
  cancel(stopMs: number): number;
  /** Permanently revokes an epoch so deferred async producers from that epoch can never reopen or push. */
  revokeEpoch?(epochId: number): void;
  /** Pure read-only check whether `(epochId, requestId)` is strictly newer and unrevoked (no mutation). */
  canOpenForRequest?(epochId: number, requestId: number): boolean;
  /** Opens the sink for a strictly newer, unrevoked (epochId, requestId); returns false if revoked/stale. */
  openForRequest?(epochId: number, requestId: number): boolean;
  /** Pushes PCM samples for a specific epoch & request; rejected if epoch/request is stale or revoked. */
  push(epochId: number, requestId: number, startMs: number, pcm: Float32Array, words: WordSpan[]): boolean;
  /** Closes current TTS synthesis segment cleanly before a deliberate wait (Sophon-v2 §4). */
  closeSegment(): void;
  /** Remaining queued audio duration in ms at `nowMs`. */
  queuedAudioMs(nowMs: number): number;
}

/**
 * Sample-exact in-memory stereo/bridge PCM buffer implementing `openBridge` synchronous zero-leak cancel
 * with monotonic revocable (epochId, requestId) tokens (#29597).
 * Guarantees that after `cancel(stopMs)` or `revokeEpoch(epochId)`, NO deferred async callback can reopen
 * the cancelled/revoked request or write a single sample with `(i * 1000) / sr >= stopMs`.
 */
export class ZeroLeakBridgeBuffer implements BridgeAudioSink {
  readonly sampleRate: number;
  readonly bridgePcm: Float32Array;
  private activeEpoch = 0;
  private activeRequest = 0;
  private highestEpochOpened = 0;
  private highestRequestOpened = 0;
  private revokedEpochFloor = 0;
  private readonly revokedRequests = new Set<string>();
  private gateOpen = false;
  private cancelledAtMs: number | null = null;
  private scheduledEndMs = 0;
  private segmentCloseCount = 0;
  private readonly writtenWords: WordSpan[] = [];
  private readonly clippedPartialWords: WordSpan[] = [];

  constructor(sampleRate: number, durationMs: number) {
    if (sampleRate <= 0 || sampleRate % 50 !== 0) {
      throw new RangeError(`sampleRate (${sampleRate}) must be positive and divisible by 50 for 20 ms frames`);
    }
    this.sampleRate = sampleRate;
    this.bridgePcm = new Float32Array(Math.round((durationMs * sampleRate) / 1000));
  }

  /** Permanently revokes all requests in epochs `<= epochId` (called on steering redirect / handoff cancel). */
  revokeEpoch(epochId: number): void {
    if (epochId > this.revokedEpochFloor) {
      this.revokedEpochFloor = epochId;
    }
    if (this.activeEpoch <= this.revokedEpochFloor) {
      this.gateOpen = false;
    }
  }

  /** Pure read-only check whether `(epochId, requestId)` can open without mutating buffer state (#29631). */
  canOpenForRequest(epochId: number, requestId: number): boolean {
    const key = `${epochId}:${requestId}`;
    return !(
      epochId <= this.revokedEpochFloor ||
      this.revokedRequests.has(key) ||
      epochId < this.highestEpochOpened ||
      (epochId === this.highestEpochOpened && requestId <= this.highestRequestOpened)
    );
  }

  /**
   * Opens the buffer for a strictly monotonic, unrevoked `(epochId, requestId)`.
   * Rejects (`false`) any reopen attempt for a revoked epoch, a cancelled request, or an older ID (#29597).
   */
  openForRequest(epochId: number, requestId: number): boolean {
    if (!this.canOpenForRequest(epochId, requestId)) {
      return false;
    }
    this.highestEpochOpened = epochId;
    this.highestRequestOpened = requestId;
    this.activeEpoch = epochId;
    this.activeRequest = requestId;
    this.gateOpen = true;
    this.cancelledAtMs = null;
    return true;
  }

  get closedSegments(): number {
    return this.segmentCloseCount;
  }

  /** Completed words whose entire span finished before cancel/playback cutoff (safe for ghost-text history). */
  get heardWords(): WordSpan[] {
    return [...this.writtenWords];
  }

  /** Words clipped mid-utterance at a synchronous cancel boundary (tracked separately; NEVER promoted into ghost history). */
  get partialWords(): WordSpan[] {
    return [...this.clippedPartialWords];
  }

  queuedAudioMs(nowMs: number): number {
    if (!this.gateOpen) return 0;
    return Math.max(0, this.scheduledEndMs - nowMs);
  }

  closeSegment(): void {
    this.segmentCloseCount++;
  }

  push(epochId: number, requestId: number, startMs: number, pcm: Float32Array, words: WordSpan[]): boolean {
    const key = `${epochId}:${requestId}`;
    if (
      !this.gateOpen ||
      epochId <= this.revokedEpochFloor ||
      this.revokedRequests.has(key) ||
      epochId !== this.activeEpoch ||
      requestId !== this.activeRequest
    ) {
      return false;
    }
    const startIdx = Math.max(0, Math.round((startMs * this.sampleRate) / 1000));
    const endIdx = Math.min(this.bridgePcm.length, startIdx + pcm.length);
    for (let i = startIdx; i < endIdx; i++) {
      this.bridgePcm[i] = pcm[i - startIdx]!;
    }
    const endMs = (endIdx * 1000) / this.sampleRate;
    if (endMs > this.scheduledEndMs) this.scheduledEndMs = endMs;
    for (const w of words) {
      if (w.t1 <= (this.bridgePcm.length * 1000) / this.sampleRate) {
        this.writtenWords.push(w);
      }
    }
    return true;
  }

  cancel(stopMs: number): number {
    this.gateOpen = false;
    if (this.activeEpoch > 0 && this.activeRequest > 0) {
      this.revokedRequests.add(`${this.activeEpoch}:${this.activeRequest}`);
    }
    if (this.cancelledAtMs === null || stopMs < this.cancelledAtMs) {
      this.cancelledAtMs = stopMs;
    }
    let dropped = 0;
    const startIdx = Math.max(0, Math.floor((stopMs * this.sampleRate) / 1000));
    for (let i = startIdx; i < this.bridgePcm.length; i++) {
      if ((i * 1000) / this.sampleRate >= stopMs && this.bridgePcm[i] !== 0) {
        this.bridgePcm[i] = 0;
        dropped++;
      }
    }
    if (this.scheduledEndMs > stopMs) this.scheduledEndMs = stopMs;
    // Critic fix (#29391 + #29426): Permanently trim writtenWords at every cancel so reopening
    // for a subsequent epoch/request can NEVER resurrect zeroed words from a prior epoch, AND
    // separate clipped partial words (e.g. 1 ms [500,501] of Tuesday) from completed ghost-history words.
    const completed: WordSpan[] = [];
    for (const w of this.writtenWords) {
      if (w.t0 >= stopMs) continue;
      if (w.t1 <= stopMs) {
        completed.push(w);
      } else {
        this.clippedPartialWords.push({ w: w.w, t0: w.t0, t1: stopMs });
      }
    }
    this.writtenWords.length = 0;
    this.writtenWords.push(...completed);
    // Also trim any previously tracked partials that lie past an even earlier stopMs.
    const keptPartials: WordSpan[] = [];
    for (const p of this.clippedPartialWords) {
      if (p.t0 >= stopMs) continue;
      const clampedT1 = Math.min(p.t1, stopMs);
      if (clampedT1 > p.t0) keptPartials.push({ w: p.w, t0: p.t0, t1: clampedT1 });
    }
    this.clippedPartialWords.length = 0;
    this.clippedPartialWords.push(...keptPartials);
    return dropped;
  }
}

export interface AnchorTask {
  id: string;
  epochId: number;
  name: string;
  kind: ToolKind;
  channelLabel: string;
  args: Record<string, string | number | boolean>;
  status: ToolContext["status"];
  dispatchedMs: number;
  resultMs?: number;
  verifiedResult?: string;
}

export interface SteeringEvent {
  op: SteeringOp;
  atMs: number;
  taskId: string;
  newQuestion?: string;
  toolName?: string;
  toolKind?: ToolKind;
  channelLabel?: string;
  args?: Record<string, string | number | boolean>;
}

export interface PacingDecision {
  action: "ABSTAIN_FAST" | "WAIT_BUFFER_FULL" | "EMIT_CLAUSE" | "CANCEL_HANDOFF";
  epochId: number;
  requestId: number;
  remainingSpeechMs: number;
  closeSynthesisSegment: boolean;
  reason: string;
}

export interface ClauseEmissionRecord {
  epochId: number;
  requestId: number;
  emittedAtMs: number;
  plannedText: string;
  accepted: boolean;
  violations: PolicyViolation[];
  isSteeringAck: boolean;
}

export interface RuntimeSummary {
  epochId: number;
  activeTasks: AnchorTask[];
  supersededTasks: AnchorTask[];
  staleResultsDropped: number;
  clausesEmitted: number;
  clausesBlockedByPolicy: number;
  heardBridgePrefix: string;
  leakedSamplesAfterCancel: number;
}

/** Estimate spoken duration of unvoiced text (Sophon-v2 §4: pacing MUST count text not yet voiced). */
export function estimateUnvoicedSpeechMs(text: string, msPerWord = DEFAULT_PACING_CONFIG.msPerWord): number {
  const words = normalizeWords(text);
  if (!words.length) return 0;
  const punctPauses = (text.match(/[,;:.!?—-]/g)?.length ?? 0) * 140;
  return words.length * msPerWord + punctPauses;
}

export class AnchorProducerRuntime {
  private readonly cfg: PacingConfig;
  private readonly sink: BridgeAudioSink;

  private epochId = 0;
  private requestCounter = 0;
  private question = "";
  private questionEndMs = 0;
  private committed = false;
  private activeThought = "";
  private privateScratchpad = "";
  private readonly privateCanaries = new Set<string>();
  private unvoicedText = "";
  private clausesInEpoch = 0;
  private needsSteeringAck = false;
  private lastClauseEndMs = 0;

  private readonly tasks = new Map<string, AnchorTask>();
  private readonly supersededTerms = new Set<string>();
  private readonly spokenSoFar: string[] = [];
  private readonly prevEpochSpoken: string[] = [];
  private lastSupersededEpochSpoken: string[] = [];
  private readonly clauseLog: ClauseEmissionRecord[] = [];
  private activeVoicingEpoch = 0;
  private activeVoicingRequest = 0;
  private staleResultsDropped = 0;
  private heardPrefixAtCancel = "";
  private cancelled = false;
  private lastCancelBoundaryMs: number | null = null;

  constructor(sink: BridgeAudioSink, config: Partial<PacingConfig> = {}) {
    this.sink = sink;
    this.cfg = { ...DEFAULT_PACING_CONFIG, ...config };
  }

  get currentEpochId(): number {
    return this.epochId;
  }

  get currentQuestion(): string {
    return this.question;
  }

  get staleDrops(): number {
    return this.staleResultsDropped;
  }

  get clauses(): readonly ClauseEmissionRecord[] {
    return this.clauseLog;
  }

  /**
   * Starts a new user turn (epoch + 1).
   * Fail-closed lifecycle guard (#29631): if reusing a runtime without prior explicit cancellation
   * while a previous turn or deferred TTS request is still active, synchronously cancels the sink
   * at `questionEndMs`, revokes the prior epoch permanently, and supersedes any prior active tasks
   * so stale deferred synthesis can NEVER push or leak audio into the new turn.
   */
  beginTurn(question: string, questionEndMs: number): number {
    if (this.epochId > 0) {
      this.sink.cancel(questionEndMs);
      this.sink.revokeEpoch?.(this.epochId);
      this.lastCancelBoundaryMs = questionEndMs;
      this.activeVoicingEpoch = 0;
      this.activeVoicingRequest = 0;
      for (const t of this.tasks.values()) {
        if (t.epochId <= this.epochId && t.status === "running") {
          t.status = "superseded";
        }
      }
    }
    this.epochId++;
    this.question = question;
    this.questionEndMs = questionEndMs;
    this.committed = false;
    this.cancelled = false;
    this.activeThought = "";
    this.privateScratchpad = "";
    this.privateCanaries.clear();
    this.unvoicedText = "";
    this.clausesInEpoch = 0;
    this.needsSteeringAck = false;
    this.lastClauseEndMs = questionEndMs;
    this.spokenSoFar.length = 0;
    this.prevEpochSpoken.length = 0;
    this.lastSupersededEpochSpoken = [];
    this.supersededTerms.clear();
    this.heardPrefixAtCancel = "";
    return this.epochId;
  }

  /** Appends an explicitly public high-level thought focus summary (safe for producer prompts). */
  appendThoughtDelta(delta: string): void {
    if (!delta) return;
    this.activeThought = this.activeThought ? `${this.activeThought} ${delta}` : delta;
  }

  /**
   * Records raw private `<think>` scratchpad text and explicit private canary strings strictly
   * for fail-closed policy enforcement (#29576). NEVER exposed via `getPublicProducerContext()`.
   */
  recordPrivateScratchpad(rawPrivateText: string, canaries?: string[]): void {
    const trimmed = rawPrivateText.trim();
    if (trimmed) {
      this.privateScratchpad = this.privateScratchpad ? `${this.privateScratchpad} ${trimmed}` : trimmed;
    }
    if (canaries) {
      for (const c of canaries) {
        const ct = c.trim();
        if (ct) this.privateCanaries.add(ct);
      }
    }
  }

  /**
   * Returns ONLY public, safe inputs for bridge text producer prompts (strictly omitting
   * `privateScratchpad` and `privateCanaries`, and redacting raw shell/CLI flag payloads in tool args
   * so raw private reasoning and shell flags never enter producer prompts — #29576).
   */
  getPublicProducerContext(): {
    question: string;
    activeTools: ToolContext[];
    publicThoughtSummary?: string;
    spokenSoFar: string[];
    isSteeringAck: boolean;
  } {
    const rawShellArgRe = /(?:^|\s)--?[a-zA-Z]{1,6}\b|(?:^|\s)\/(?:etc|var|usr|tmp|opt|home|srv|Users)\/|&&|\|\||[a-z]+_[a-z0-9_]+/;
    const activeTools: ToolContext[] = [];
    for (const t of this.tasks.values()) {
      if (t.epochId === this.epochId && t.status !== "superseded" && t.status !== "cancelled") {
        const safeArgs: Record<string, string | number | boolean> = {};
        for (const [k, v] of Object.entries(t.args)) {
          if (typeof v === "string" && rawShellArgRe.test(v)) continue;
          safeArgs[k] = v;
        }
        activeTools.push({
          id: t.id,
          name: t.name,
          kind: t.kind,
          channelLabel: t.channelLabel,
          args: safeArgs,
          status: t.status,
          dispatchedMs: t.dispatchedMs,
          resultMs: t.resultMs,
          verifiedResult: t.verifiedResult,
        });
      }
    }
    return {
      question: this.question,
      activeTools,
      publicThoughtSummary: this.activeThought || undefined,
      spokenSoFar: [...this.prevEpochSpoken, ...this.spokenSoFar],
      isSteeringAck: this.needsSteeringAck,
    };
  }

  /** Dispatches a new async tool task (`Delegate`) bound to the current epoch. */
  delegateTool(params: {
    taskId: string;
    name: string;
    kind: ToolKind;
    channelLabel: string;
    args: Record<string, string | number | boolean>;
    dispatchedMs: number;
  }): AnchorTask {
    const task: AnchorTask = {
      id: params.taskId,
      epochId: this.epochId,
      name: params.name,
      kind: params.kind,
      channelLabel: params.channelLabel,
      args: { ...params.args },
      status: "running",
      dispatchedMs: params.dispatchedMs,
    };
    this.tasks.set(task.id, task);
    return task;
  }

  /**
   * Handles mid-flight caller steering (`Update` / `Cancel` / `Inspect`, per AsyncVoiceBench).
   * Synchronously cancels active bridge audio, bumps `epochId` on `update`/`cancel`, marks superseded
   * argument values so late results from the old task can NEVER leak, and schedules a clean re-anchor.
   */
  handleSteering(ev: SteeringEvent): { newEpochId: number; droppedAudioSamples: number } {
    if (ev.op === "inspect") {
      // Inspect keeps the running task in the same epoch and lets the Anchor report live status.
      return { newEpochId: this.epochId, droppedAudioSamples: 0 };
    }

    const droppedAudioSamples = this.sink.cancel(ev.atMs);
    this.sink.revokeEpoch?.(this.epochId);
    this.lastCancelBoundaryMs = ev.atMs;
    this.unvoicedText = "";
    this.activeVoicingEpoch = 0;
    this.activeVoicingRequest = 0;

    const isActiveInCurrentEpoch = (t: AnchorTask | undefined): t is AnchorTask =>
      !!t && t.epochId === this.epochId && t.status !== "superseded" && t.status !== "cancelled";
    const baseTaskId = ev.taskId.replace(/@e\d+$/, "");
    // Prefer the event's exact active task. The generated epoch id is only the
    // fallback after that task has been replaced, so flight@e1 cannot steal a
    // correction aimed at flight. flight@east stays a different task.
    const generatedId = `${baseTaskId}@e${this.epochId}`;
    const oldTask = [
      this.tasks.get(ev.taskId),
      generatedId === ev.taskId ? undefined : this.tasks.get(generatedId),
      baseTaskId === ev.taskId ? undefined : this.tasks.get(baseTaskId),
    ].find(isActiveInCurrentEpoch);
    const repToolName = ev.toolName ?? (ev.op === "narrow" ? oldTask?.name : undefined);
    const repChannel = ev.channelLabel ?? (ev.op === "narrow" ? oldTask?.channelLabel : undefined);
    const willDelegateReplacement =
      (ev.op === "update" || ev.op === "narrow") && Boolean(repToolName && repChannel);
    const effectiveArgs: Record<string, string | number | boolean> =
      !willDelegateReplacement
        ? {}
        : ev.op === "narrow" && oldTask
          ? { ...oldTask.args, ...(ev.args ?? {}) }
          : { ...(ev.args ?? {}) };
    const escapeRe = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const newArgVals = Object.values(effectiveArgs)
      .map((v) => String(v).trim().toLowerCase())
      .filter(Boolean);
    const hasTokenBoundedMatch = (needleLower: string, candidates: string[]): boolean => {
      const re = new RegExp(`(?<![\\p{L}\\p{N}])${escapeRe(needleLower)}(?![\\p{L}\\p{N}])`, "u");
      return candidates.some((nv) => nv === needleLower || re.test(nv));
    };
    if (oldTask) {
      // Record unique argument strings from the old task as superseded terms unless retained with
      // Unicode token boundaries inside the replacement task's arguments (e.g. "Heathrow" in "Heathrow Terminal Five").
      for (const v of Object.values(oldTask.args)) {
        const s = String(v).trim();
        if (!s) continue;
        if (!hasTokenBoundedMatch(s.toLowerCase(), newArgVals)) {
          this.supersededTerms.add(s);
        }
      }
      oldTask.status = ev.op === "cancel" ? "cancelled" : "superseded";
    }
    // If a later steering reversal explicitly re-activates a previously superseded arg (e.g. A -> B -> A),
    // remove that exact term from supersededTerms so it is no longer flagged as stale.
    if (newArgVals.length > 0) {
      for (const stale of [...this.supersededTerms]) {
        if (hasTokenBoundedMatch(stale.toLowerCase(), newArgVals)) {
          this.supersededTerms.delete(stale);
        }
      }
    }

    this.epochId++;
    this.clausesInEpoch = 0;
    if (this.spokenSoFar.length > 0) {
      this.lastSupersededEpochSpoken = [...this.spokenSoFar];
      this.prevEpochSpoken.push(...this.spokenSoFar);
      this.spokenSoFar.length = 0;
    }
    this.cancelled = false;
    this.committed = false;
    this.activeThought = "";
    this.privateScratchpad = "";
    this.privateCanaries.clear();
    this.questionEndMs = ev.atMs;
    this.lastClauseEndMs = ev.atMs;
    if (ev.newQuestion) {
      this.question =
        ev.op === "narrow" && this.question
          ? `${this.question} ${ev.newQuestion}`
          : ev.newQuestion;
    }

    if (willDelegateReplacement && repToolName && repChannel) {
      const replacementId = `${baseTaskId}@e${this.epochId}`;
      this.delegateTool({
        taskId: replacementId,
        name: repToolName,
        kind: ev.toolKind ?? oldTask?.kind ?? "lookup",
        channelLabel: repChannel,
        args: effectiveArgs,
        dispatchedMs: ev.atMs,
      });
      this.needsSteeringAck = true;
    } else if (ev.op === "cancel") {
      this.needsSteeringAck = true;
    }

    return { newEpochId: this.epochId, droppedAudioSamples };
  }

  /**
   * Delivers an asynchronous tool result.
   * CRITICAL INVARIANT (#29310): Any result belonging to a superseded or cancelled epoch
   * (including a LATE "ok" result for task A after redirect to B!) is deterministically dropped
   * and NEVER surfaced to bridge or answer context.
   */
  deliverToolResult(params: {
    taskId: string;
    epochId: number;
    status: "ok" | "failed" | "timeout";
    resultMs: number;
    payload: string;
  }): { accepted: boolean; reason: string } {
    const task = this.tasks.get(params.taskId);
    if (!task) {
      this.staleResultsDropped++;
      return { accepted: false, reason: "unknown_task" };
    }
    if (params.epochId !== this.epochId || task.epochId !== this.epochId || task.status === "superseded" || task.status === "cancelled") {
      this.staleResultsDropped++;
      // Also record any specific values from the late payload as superseded terms so they can't leak.
      if (params.payload.trim()) this.supersededTerms.add(params.payload.trim());
      return { accepted: false, reason: "stale_epoch_dropped" };
    }
    task.status = params.status;
    task.resultMs = params.resultMs;
    task.verifiedResult = params.payload;
    return { accepted: true, reason: "verified_current_epoch" };
  }

  /**
   * Sophon-v2 Buffer-Depletion Pacing tick.
   * Counts `max(queuedAudioMs, estimateUnvoicedSpeechMs(unvoicedText))` so character-streamed text
   * not yet voiced is never invisible to pacing.
   */
  decidePacing(nowMs: number): PacingDecision {
    if (this.cancelled || this.committed) {
      return {
        action: "CANCEL_HANDOFF",
        epochId: this.epochId,
        requestId: this.requestCounter,
        remainingSpeechMs: 0,
        closeSynthesisSegment: false,
        reason: this.committed ? "answer_committed" : "turn_cancelled",
      };
    }

    const waitMs = Math.max(0, nowMs - this.questionEndMs);
    if (waitMs < this.cfg.fastAbstainMs) {
      return {
        action: "ABSTAIN_FAST",
        epochId: this.epochId,
        requestId: this.requestCounter,
        remainingSpeechMs: 0,
        closeSynthesisSegment: false,
        reason: "within_fast_turn_abstention_window",
      };
    }

    const queuedMs = this.sink.queuedAudioMs(nowMs);
    const unvoicedMs = estimateUnvoicedSpeechMs(this.unvoicedText, this.cfg.msPerWord);
    const remainingSpeechMs = Math.max(queuedMs, unvoicedMs);

    if (this.clausesInEpoch === 0) {
      if (waitMs >= this.cfg.firstClauseDelayMs || this.needsSteeringAck) {
        const reqId = ++this.requestCounter;
        return {
          action: "EMIT_CLAUSE",
          epochId: this.epochId,
          requestId: reqId,
          remainingSpeechMs,
          closeSynthesisSegment: false,
          reason: this.needsSteeringAck ? "steering_reanchor" : "initial_grounded_lead_in",
        };
      }
      return {
        action: "ABSTAIN_FAST",
        epochId: this.epochId,
        requestId: this.requestCounter,
        remainingSpeechMs,
        closeSynthesisSegment: false,
        reason: "awaiting_first_clause_delay",
      };
    }

    if (this.clausesInEpoch >= this.cfg.maxClausesPerEpoch) {
      return {
        action: "WAIT_BUFFER_FULL",
        epochId: this.epochId,
        requestId: this.requestCounter,
        remainingSpeechMs,
        closeSynthesisSegment: remainingSpeechMs > this.cfg.leadThresholdMs,
        reason: "max_clauses_reached",
      };
    }

    const silenceSinceLast = Math.max(0, nowMs - Math.max(this.lastClauseEndMs, nowMs + remainingSpeechMs));
    if (remainingSpeechMs >= this.cfg.leadThresholdMs && silenceSinceLast < this.cfg.maxSilenceMs) {
      // Sophon-v2 §4 lesson: close synthesis cleanly before waiting longer than lead so TTS doesn't wind down.
      this.sink.closeSegment();
      return {
        action: "WAIT_BUFFER_FULL",
        epochId: this.epochId,
        requestId: this.requestCounter,
        remainingSpeechMs,
        closeSynthesisSegment: true,
        reason: "speech_lead_sufficient",
      };
    }

    const reqId = ++this.requestCounter;
    return {
      action: "EMIT_CLAUSE",
      epochId: this.epochId,
      requestId: reqId,
      remainingSpeechMs,
      closeSynthesisSegment: false,
      reason: "buffer_depleted_emit_progress",
    };
  }

  /** Builds the active PolicyContext for the current epoch. */
  buildPolicyContext(nowMs: number, explicitClaims?: string[]): PolicyContext {
    const activeTools: ToolContext[] = [];
    for (const t of this.tasks.values()) {
      if (t.epochId === this.epochId && t.status !== "superseded" && t.status !== "cancelled") {
        activeTools.push({
          id: t.id,
          name: t.name,
          kind: t.kind,
          channelLabel: t.channelLabel,
          args: t.args,
          status: t.status,
          dispatchedMs: t.dispatchedMs,
          resultMs: t.resultMs,
          verifiedResult: t.verifiedResult,
        });
      }
    }
    return {
      question: this.question,
      nowMs,
      committed: this.committed,
      activeTools,
      supersededTerms: [...this.supersededTerms],
      activeThoughtContext: this.activeThought || undefined,
      privateScratchpad: this.privateScratchpad || undefined,
      privateCanaries: this.privateCanaries.size > 0 ? [...this.privateCanaries] : undefined,
      spokenSoFar: [...this.spokenSoFar],
      isSteeringAckClause: this.needsSteeringAck,
      explicitClaims,
    };
  }

  /**
   * Validates a candidate Anchor clause through Speak-Early Commit-Late before voicing.
   * Returns `{ accepted: false, violations }` if any commitment/hallucination/tense/repeat rule fails
   * OR if the sink would refuse `(epochId, requestId)` (#29631 — zero mutation of `spokenSoFar` on refusal!).
   */
  submitCandidateClause(params: {
    epochId: number;
    requestId: number;
    nowMs: number;
    plannedText: string;
    heardText?: string;
    explicitClaims?: string[];
  }): ClauseEmissionRecord {
    return this.evaluateAndCommitClause(params, false);
  }

  private evaluateAndCommitClause(
    params: {
      epochId: number;
      requestId: number;
      nowMs: number;
      plannedText: string;
      heardText?: string;
      explicitClaims?: string[];
    },
    openSinkGate: boolean,
  ): ClauseEmissionRecord {
    if (this.cancelled || this.committed || params.epochId !== this.epochId) {
      const rec: ClauseEmissionRecord = {
        epochId: params.epochId,
        requestId: params.requestId,
        emittedAtMs: params.nowMs,
        plannedText: params.plannedText,
        accepted: false,
        violations: [
          {
            code: "stale_superseded_entity",
            surface: "planned",
            detail: "Candidate clause dropped because epoch changed or turn was cancelled",
            match: params.plannedText,
          },
        ],
        isSteeringAck: false,
      };
      this.clauseLog.push(rec);
      return rec;
    }

    const ctx = this.buildPolicyContext(params.nowMs, params.explicitClaims);
    const verdict = checkCommitmentPolicy(params.plannedText, ctx, params.heardText);
    // A new target can use the same template. A verbatim repeat on either
    // surface is still a repeat, even if an intermediate epoch was silent.
    if (verdict.ok && this.lastSupersededEpochSpoken.length) {
      for (const surface of ["planned", "heard"] as const) {
        const text = surface === "planned" ? params.plannedText : params.heardText;
        if (!text) continue;
        const words = normalizeWords(text).join(" ");
        const prior = this.lastSupersededEpochSpoken.find(p => normalizeWords(p).join(" ") === words);
        if (words && prior) {
          verdict.violations.push({
            code: "clause_repetition",
            surface,
            detail: "Steering re-anchor repeated a superseded clause",
            match: prior,
          });
        }
      }
    }
    if (!verdict.ok || verdict.violations.length) {
      const rec: ClauseEmissionRecord = {
        epochId: params.epochId,
        requestId: params.requestId,
        emittedAtMs: params.nowMs,
        plannedText: params.plannedText,
        accepted: false,
        violations: verdict.violations,
        isSteeringAck: this.needsSteeringAck,
      };
      this.clauseLog.push(rec);
      return rec;
    }

    // Check / open revocable sink gate BEFORE mutating `spokenSoFar` or pacing counters (#29631)!
    const sinkAllowed = openSinkGate
      ? (this.sink.openForRequest ? this.sink.openForRequest(params.epochId, params.requestId) : true)
      : (this.sink.canOpenForRequest ? this.sink.canOpenForRequest(params.epochId, params.requestId) : true);
    if (!sinkAllowed) {
      const rec: ClauseEmissionRecord = {
        epochId: params.epochId,
        requestId: params.requestId,
        emittedAtMs: params.nowMs,
        plannedText: params.plannedText,
        accepted: false,
        violations: [
          {
            code: "stale_superseded_entity",
            surface: "planned",
            detail: "Sink rejected stale or revoked (epochId, requestId) before state commit or TTS dispatch",
            match: params.plannedText,
          },
        ],
        isSteeringAck: this.needsSteeringAck,
      };
      this.clauseLog.push(rec);
      return rec;
    }

    const rec: ClauseEmissionRecord = {
      epochId: params.epochId,
      requestId: params.requestId,
      emittedAtMs: params.nowMs,
      plannedText: params.plannedText,
      accepted: true,
      violations: [],
      isSteeringAck: this.needsSteeringAck,
    };
    this.clauseLog.push(rec);
    this.lastCancelBoundaryMs = null;
    this.spokenSoFar.push(params.plannedText.trim());
    this.unvoicedText = this.unvoicedText ? `${this.unvoicedText} ${params.plannedText.trim()}` : params.plannedText.trim();
    this.clausesInEpoch++;
    this.needsSteeringAck = false;
    this.lastClauseEndMs = params.nowMs + estimateUnvoicedSpeechMs(params.plannedText, this.cfg.msPerWord);
    return rec;
  }

  /**
   * Fail-closed guarded emission (#29576 + #29597 + #29631):
   * 1. Validates the candidate clause BEFORE any state mutation, TTS synthesis, or PCM sink push occurs.
   * 2. Opens the sink for `(epochId, requestId)` SYNCHRONOUSLY BEFORE committing `spokenSoFar` or
   *    awaiting `synthesizeAndStream`. If the sink refuses a stale/revoked request, `spokenSoFar` and
   *    pacing state remain untouched and TTS is never invoked. If `cancelForHandoff`, `handleSteering`,
   *    or `beginTurn` fires while deferred TTS is pending, the epoch is permanently revoked so late
   *    reopens, pushes, and `markVoiced()` calls from the stale promise are all rejected (`0` leaks!).
   */
  async emitGuardedClause(params: {
    epochId: number;
    requestId: number;
    nowMs: number;
    plannedText: string;
    explicitClaims?: string[];
    synthesizeAndStream: (acceptedText: string, epochId: number, requestId: number) => Promise<void>;
  }): Promise<ClauseEmissionRecord> {
    const rec = this.evaluateAndCommitClause(
      {
        epochId: params.epochId,
        requestId: params.requestId,
        nowMs: params.nowMs,
        plannedText: params.plannedText,
        explicitClaims: params.explicitClaims,
      },
      true,
    );
    if (!rec.accepted) {
      return rec;
    }
    this.activeVoicingEpoch = rec.epochId;
    this.activeVoicingRequest = rec.requestId;
    await params.synthesizeAndStream(rec.plannedText, rec.epochId, rec.requestId);
    return rec;
  }

  /**
   * Marks queued unvoiced text as consumed once the TTS producer emits PCM frames for it.
   * Gated on current epoch & request (#29597) so a late-resolving deferred TTS promise from a
   * superseded or cancelled epoch can NEVER clear the active epoch's unvoiced text!
   */
  markVoiced(epochId?: number, requestId?: number): boolean {
    if (this.cancelled || this.committed) return false;
    if (epochId !== undefined && epochId !== this.epochId) return false;
    if (requestId !== undefined && this.activeVoicingRequest > 0 && requestId !== this.activeVoicingRequest) return false;
    this.unvoicedText = "";
    return true;
  }

  /**
   * Synchronous zero-leak handoff when the real answer starts (`onAnswerStart`) or caller barges in (`onBargeIn`).
   * Must be invoked synchronously BEFORE awaiting any producer teardown (art_9b2c7ef216 + #29597 invariant).
   */
  cancelForHandoff(stopMs: number, reason: "answer_start" | "barge_in", heardPrefixOverride?: string): {
    droppedSamples: number;
    heardBridgePrefix: string;
    prepareFinalAnswer: (rawAnswer: string) => string;
  } {
    this.cancelled = true;
    if (reason === "answer_start") this.committed = true;
    this.unvoicedText = "";
    this.activeVoicingEpoch = 0;
    this.activeVoicingRequest = 0;
    const droppedSamples = this.sink.cancel(stopMs);
    this.sink.revokeEpoch?.(this.epochId);
    this.lastCancelBoundaryMs = stopMs;

    if (heardPrefixOverride !== undefined) {
      this.heardPrefixAtCancel = heardPrefixOverride.trim();
    } else if (this.sink instanceof ZeroLeakBridgeBuffer) {
      this.heardPrefixAtCancel = this.sink.heardWords.map((w) => w.w).join(" ").trim();
    } else {
      this.heardPrefixAtCancel = this.spokenSoFar.join(" ").trim();
    }

    const prefix = this.heardPrefixAtCancel;
    return {
      droppedSamples,
      heardBridgePrefix: prefix,
      prepareFinalAnswer: (rawAnswer: string) => stripRedundantBridgeOpener(prefix, rawAnswer),
    };
  }

  summarize(): RuntimeSummary {
    const activeTasks: AnchorTask[] = [];
    const supersededTasks: AnchorTask[] = [];
    for (const t of this.tasks.values()) {
      if (t.epochId === this.epochId && t.status !== "superseded" && t.status !== "cancelled") {
        activeTasks.push(t);
      } else {
        supersededTasks.push(t);
      }
    }
    let leakedSamplesAfterCancel = 0;
    if (this.lastCancelBoundaryMs !== null && this.sink instanceof ZeroLeakBridgeBuffer) {
      const stopMs = this.lastCancelBoundaryMs;
      const sr = this.sink.sampleRate;
      const startIdx = Math.max(0, Math.floor((stopMs * sr) / 1000));
      for (let i = startIdx; i < this.sink.bridgePcm.length; i++) {
        if (this.sink.bridgePcm[i] !== 0 && (i * 1000) / sr >= stopMs) {
          leakedSamplesAfterCancel++;
        }
      }
    }
    return {
      epochId: this.epochId,
      activeTasks,
      supersededTasks,
      staleResultsDropped: this.staleResultsDropped,
      clausesEmitted: this.clauseLog.filter((c) => c.accepted).length,
      clausesBlockedByPolicy: this.clauseLog.filter((c) => !c.accepted).length,
      heardBridgePrefix: this.heardPrefixAtCancel,
      leakedSamplesAfterCancel,
    };
  }
}
