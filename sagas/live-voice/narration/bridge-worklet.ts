// SPDX-License-Identifier: MIT
// Unified Turn/Epoch-Fenced Queued Bridge AudioWorkletProcessor + Downstream Tap Verifier (#29818 / #29862 / #29957)
// ===================================================================================================================
// Modeled directly on `sagas/live-voice/app/duplex-worklet.ts` with a fail-closed unified monotonic
// turn/generation state machine fencing BOTH the bridge queue (ch 0) and the answer queue (ch 1):
//
// Structural Invariants:
//   1. Strict Mutual Exclusion (`phase: "idle" | "bridge" | "answer"`):
//      - Bridge and answer queues can NEVER simultaneously hold or emit audio (`overlap === 0` unconditionally).
//   2. Monotonic Generation & Permanent Revocation (`activeEpoch`, `revokedEpochFloor`):
//      - `open_bridge({ epoch })` requires strictly monotonic `epoch > max(activeEpoch, revokedEpochFloor)`.
//        When superseding a prior turn (including an active or partially drained answer), it atomically
//        revokes the prior epoch (`revokedEpochFloor = activeEpoch`) and flushes BOTH queues before opening.
//      - `open_answer({ epoch })` opens a strictly newer turn directly in `"answer"` phase (e.g. fast
//        abstention without a bridge), atomically revoking prior epochs and flushing BOTH queues.
//      - `push_bridge` requires `!bridgeCancelled && phase === "bridge" && epoch === activeEpoch && epoch > revokedEpochFloor`;
//        otherwise fails closed BEFORE any state mutation with `bridge_frame_rejected`.
//      - `push_answer` validates `epoch > revokedEpochFloor && epoch === activeEpoch` FIRST, BEFORE ANY
//        SIDE EFFECTS (so a stale/revoked answer frame can NEVER cancel or disrupt an active newer bridge!).
//        Only after passing the epoch fence does it atomically flush any remaining bridge frames for that
//        same epoch, set `bridgeCancelled = true`, transition `phase = "answer"`, and enqueue the frame.
//      - `cancel_bridge({ reason })`:
//          * `"answer_start"`: flushes bridge queue and sets `bridgeCancelled = true` while keeping
//            `activeEpoch` open exclusively for that same epoch's answer frames.
//          * `"barge_in" | "steering_redirect" | "turn_end"`: revokes `activeEpoch` permanently
//            (`revokedEpochFloor = Math.max(revokedEpochFloor, activeEpoch)`), flushes BOTH queues,
//            sets `phase = "idle"`, and sets `bridgeCancelled = true`.
//      - `flush_all`: permanently revokes `activeEpoch` (`revokedEpochFloor = Math.max(revokedEpochFloor, activeEpoch)`),
//        flushes BOTH queues, sets `phase = "idle"`, and sets `bridgeCancelled = true` so NO late bridge
//        or late answer frame from any flushed epoch can ever play afterward.
//   3. Separate downstream `BridgeTapVerifierWorklet` (`"bridge-tap-verifier"`) independently inspects
//      every rendered quantum passing through the live Web Audio graph (ch 0 = bridge, ch 1 = answer).

export {};

declare const sampleRate: number;
declare const currentFrame: number;
declare abstract class AudioWorkletProcessor {
  readonly port: MessagePort;
  abstract process(inputs: Float32Array[][], outputs: Float32Array[][]): boolean;
}
declare function registerProcessor(
  name: string,
  processor: new (options?: { processorOptions?: Record<string, unknown> }) => AudioWorkletProcessor,
): void;

export type BridgeCancelReason =
  | "answer_start"
  | "barge_in"
  | "steering_redirect"
  | "turn_end"
  | "auto_cancel_on_answer";

export type WorkletPhase = "idle" | "bridge" | "answer";

export type BridgeWorkletCommand =
  | { type: "open_bridge"; epoch: number }
  | { type: "open_answer"; epoch: number }
  | { type: "push_bridge"; epoch: number; reqId: number; frameIdx: number; pcm: Float32Array }
  | { type: "cancel_bridge"; epoch: number; reason: BridgeCancelReason }
  | { type: "push_answer"; epoch: number; turnId?: number; frameIdx: number; pcm: Float32Array }
  | { type: "flush_all" }
  | { type: "snapshot"; tag?: string };

interface QueuedBridgeFrame {
  epoch: number;
  reqId: number;
  frameIdx: number;
  pcm: Float32Array;
}

interface QueuedAnswerFrame {
  epoch: number;
  turnId: number;
  frameIdx: number;
  pcm: Float32Array;
}

class EpochFencedBridgeWorklet extends AudioWorkletProcessor {
  private readonly bridgeQueueCapacity = 128;
  private readonly answerQueueCapacity = 256;

  private bridgeQueue: Array<QueuedBridgeFrame | undefined> = new Array(this.bridgeQueueCapacity);
  private bridgeHead = 0;
  private bridgeQueued = 0;
  private bridgeOffset = 0;

  private answerQueue: Array<QueuedAnswerFrame | undefined> = new Array(this.answerQueueCapacity);
  private answerHead = 0;
  private answerQueued = 0;
  private answerOffset = 0;

  private activeEpoch = 0;
  private revokedEpochFloor = 0;
  private phase: WorkletPhase = "idle";
  private bridgeCancelled = true;
  private lastCancelSample = -1;

  // Counters observed inside the processor
  private totalSamplesRendered = 0;
  private bridgeNonzeroSamples = 0;
  private bridgePostCancelNonzeroSamples = 0;
  private answerNonzeroSamples = 0;
  private overlapSamples = 0;
  private bridgeFramesAccepted = 0;
  private bridgeFramesPlayed = 0;
  private bridgeFramesRejected = 0;
  private answerFramesAccepted = 0;
  private answerFramesPlayed = 0;
  private answerFramesRejected = 0;

  constructor() {
    super();
    this.port.onmessage = ({ data }: MessageEvent<BridgeWorkletCommand>) => {
      if (!data || typeof data !== "object" || !("type" in data)) return;

      if (data.type === "open_bridge") {
        const minValid = Math.max(this.activeEpoch, this.revokedEpochFloor);
        if (!Number.isInteger(data.epoch) || data.epoch <= minValid) {
          this.port.postMessage({
            type: "open_rejected",
            reason: "non_monotonic_epoch",
            epoch: data.epoch,
            activeEpoch: this.activeEpoch,
            revokedEpochFloor: this.revokedEpochFloor,
            phase: this.phase,
            atSample: currentFrame,
          });
          return;
        }
        // Atomically supersede any prior turn (including active or partially drained answer) and revoke it!
        if (this.activeEpoch > this.revokedEpochFloor) {
          this.revokedEpochFloor = this.activeEpoch;
        }
        const droppedB = this.flushBridgeQueue();
        const droppedA = this.flushAnswerQueue();
        this.activeEpoch = data.epoch;
        this.phase = "bridge";
        this.bridgeCancelled = false;
        this.port.postMessage({
          type: "bridge_opened",
          epoch: this.activeEpoch,
          revokedEpochFloor: this.revokedEpochFloor,
          droppedPrevFrames: droppedB.droppedFrames,
          droppedPrevSamples: droppedB.droppedSamples,
          droppedPrevAnswerFrames: droppedA.droppedFrames,
          droppedPrevAnswerSamples: droppedA.droppedSamples,
          atSample: currentFrame,
        });
        return;
      }

      if (data.type === "open_answer") {
        const minValid = Math.max(this.activeEpoch, this.revokedEpochFloor);
        if (!Number.isInteger(data.epoch) || data.epoch <= minValid) {
          this.port.postMessage({
            type: "open_rejected",
            reason: "non_monotonic_epoch",
            epoch: data.epoch,
            activeEpoch: this.activeEpoch,
            revokedEpochFloor: this.revokedEpochFloor,
            phase: this.phase,
            atSample: currentFrame,
          });
          return;
        }
        if (this.activeEpoch > this.revokedEpochFloor) {
          this.revokedEpochFloor = this.activeEpoch;
        }
        const droppedB = this.flushBridgeQueue();
        const droppedA = this.flushAnswerQueue();
        this.activeEpoch = data.epoch;
        this.phase = "answer";
        this.bridgeCancelled = true;
        this.lastCancelSample = currentFrame;
        this.port.postMessage({
          type: "answer_opened",
          epoch: this.activeEpoch,
          revokedEpochFloor: this.revokedEpochFloor,
          droppedPrevBridgeFrames: droppedB.droppedFrames,
          droppedPrevBridgeSamples: droppedB.droppedSamples,
          droppedPrevAnswerFrames: droppedA.droppedFrames,
          droppedPrevAnswerSamples: droppedA.droppedSamples,
          atSample: currentFrame,
        });
        return;
      }

      if (data.type === "push_bridge") {
        const pcm = data.pcm instanceof Float32Array ? data.pcm : new Float32Array(0);
        if (!Number.isInteger(data.epoch) || data.epoch <= 0) {
          this.bridgeFramesRejected++;
          this.port.postMessage({
            type: "bridge_frame_rejected",
            reason: "invalid_epoch",
            epoch: data.epoch,
            activeEpoch: this.activeEpoch,
            revokedEpochFloor: this.revokedEpochFloor,
            cancelled: this.bridgeCancelled,
            reqId: data.reqId,
            frameIdx: data.frameIdx,
            droppedSamples: pcm.length,
            atSample: currentFrame,
          });
          return;
        }
        if (data.epoch <= this.revokedEpochFloor || data.epoch !== this.activeEpoch) {
          this.bridgeFramesRejected++;
          this.port.postMessage({
            type: "bridge_frame_rejected",
            reason:
              data.epoch === this.activeEpoch && this.bridgeCancelled
                ? "bridge_cancelled"
                : data.epoch <= this.revokedEpochFloor && data.epoch === this.activeEpoch
                  ? "revoked_epoch"
                  : "stale_epoch",
            epoch: data.epoch,
            activeEpoch: this.activeEpoch,
            revokedEpochFloor: this.revokedEpochFloor,
            cancelled: this.bridgeCancelled,
            reqId: data.reqId,
            frameIdx: data.frameIdx,
            droppedSamples: pcm.length,
            atSample: currentFrame,
          });
          return;
        }
        if (this.bridgeCancelled || this.phase !== "bridge") {
          this.bridgeFramesRejected++;
          this.port.postMessage({
            type: "bridge_frame_rejected",
            reason: "bridge_cancelled",
            epoch: data.epoch,
            activeEpoch: this.activeEpoch,
            revokedEpochFloor: this.revokedEpochFloor,
            cancelled: this.bridgeCancelled,
            reqId: data.reqId,
            frameIdx: data.frameIdx,
            droppedSamples: pcm.length,
            atSample: currentFrame,
          });
          return;
        }
        if (pcm.length === 0) {
          this.bridgeFramesRejected++;
          this.port.postMessage({
            type: "bridge_frame_rejected",
            reason: "empty_pcm",
            epoch: data.epoch,
            activeEpoch: this.activeEpoch,
            revokedEpochFloor: this.revokedEpochFloor,
            cancelled: this.bridgeCancelled,
            reqId: data.reqId,
            frameIdx: data.frameIdx,
            droppedSamples: 0,
            atSample: currentFrame,
          });
          return;
        }
        if (this.bridgeQueued >= this.bridgeQueueCapacity) {
          this.bridgeFramesRejected++;
          this.port.postMessage({
            type: "bridge_frame_rejected",
            reason: "queue_full",
            epoch: data.epoch,
            activeEpoch: this.activeEpoch,
            revokedEpochFloor: this.revokedEpochFloor,
            cancelled: this.bridgeCancelled,
            reqId: data.reqId,
            frameIdx: data.frameIdx,
            droppedSamples: pcm.length,
            atSample: currentFrame,
          });
          return;
        }
        const slot = (this.bridgeHead + this.bridgeQueued) % this.bridgeQueueCapacity;
        this.bridgeQueue[slot] = { epoch: data.epoch, reqId: data.reqId, frameIdx: data.frameIdx, pcm };
        this.bridgeQueued++;
        this.bridgeFramesAccepted++;
        this.port.postMessage({
          type: "bridge_frame_accepted",
          epoch: data.epoch,
          reqId: data.reqId,
          frameIdx: data.frameIdx,
          samples: pcm.length,
          queueDepth: this.bridgeQueued,
          atSample: currentFrame,
        });
        return;
      }

      if (data.type === "cancel_bridge") {
        // FAIL-CLOSED EPOCH FENCE ON ALL TURN-LOCAL CANCELS (#29984):
        // Delayed cancel callbacks (answer_start, turn_end, steering_redirect, barge_in) from a
        // prior/invalid epoch are rejected BEFORE ANY MUTATION so they can never flush or revoke
        // a newer active bridge or active answer. Use `flush_all` for explicit global stop.
        if (!Number.isInteger(data.epoch) || data.epoch <= 0) {
          this.port.postMessage({
            type: "cancel_rejected",
            reason: "invalid_epoch",
            cancelReason: data.reason,
            epoch: data.epoch,
            activeEpoch: this.activeEpoch,
            revokedEpochFloor: this.revokedEpochFloor,
            phase: this.phase,
            atSample: currentFrame,
          });
          return;
        }
        if (data.epoch <= this.revokedEpochFloor) {
          this.port.postMessage({
            type: "cancel_rejected",
            reason: data.epoch < this.activeEpoch ? "stale_epoch" : "revoked_epoch",
            cancelReason: data.reason,
            epoch: data.epoch,
            activeEpoch: this.activeEpoch,
            revokedEpochFloor: this.revokedEpochFloor,
            phase: this.phase,
            atSample: currentFrame,
          });
          return;
        }
        if (data.epoch !== this.activeEpoch) {
          this.port.postMessage({
            type: "cancel_rejected",
            reason: data.epoch < this.activeEpoch ? "stale_epoch" : "epoch_not_opened",
            cancelReason: data.reason,
            epoch: data.epoch,
            activeEpoch: this.activeEpoch,
            revokedEpochFloor: this.revokedEpochFloor,
            phase: this.phase,
            atSample: currentFrame,
          });
          return;
        }
        const droppedB = this.flushBridgeQueue();
        this.bridgeCancelled = true;
        this.lastCancelSample = currentFrame;
        let droppedA = { droppedFrames: 0, droppedSamples: 0 };
        if (data.reason === "answer_start") {
          // Only bridge is closed; keep activeEpoch open for this epoch's answer frames.
          if (this.activeEpoch > this.revokedEpochFloor) {
            this.phase = "answer";
          }
        } else {
          // Barge-in / redirect / turn_end invalidates this active epoch (both bridge & answer)!
          droppedA = this.flushAnswerQueue();
          if (this.activeEpoch > this.revokedEpochFloor) {
            this.revokedEpochFloor = this.activeEpoch;
          }
          this.phase = "idle";
        }
        this.port.postMessage({
          type: "bridge_cancelled",
          epoch: this.activeEpoch,
          revokedEpochFloor: this.revokedEpochFloor,
          reason: data.reason,
          cancelSample: currentFrame,
          droppedFrames: droppedB.droppedFrames,
          droppedSamples: droppedB.droppedSamples,
          droppedAnswerFrames: droppedA.droppedFrames,
          droppedAnswerSamples: droppedA.droppedSamples,
        });
        return;
      }

      if (data.type === "push_answer") {
        const pcm = data.pcm instanceof Float32Array ? data.pcm : new Float32Array(0);
        // Require explicit valid integer `epoch` — NEVER fall back to `turnId` (#29984)!
        const ansEpoch = data.epoch;

        // FAIL-CLOSED FENCE BEFORE ANY SIDE EFFECTS (#29957 / #29984):
        // Never cancel or touch an active newer bridge on an invalid, revoked, or stale answer push!
        if (typeof ansEpoch !== "number" || !Number.isInteger(ansEpoch) || ansEpoch <= 0) {
          this.answerFramesRejected++;
          this.port.postMessage({
            type: "answer_frame_rejected",
            reason: "invalid_epoch",
            epoch: ansEpoch,
            activeEpoch: this.activeEpoch,
            revokedEpochFloor: this.revokedEpochFloor,
            turnId: data.turnId ?? null,
            frameIdx: data.frameIdx,
            droppedSamples: pcm.length,
            atSample: currentFrame,
          });
          return;
        }
        if (ansEpoch <= this.revokedEpochFloor) {
          this.answerFramesRejected++;
          this.port.postMessage({
            type: "answer_frame_rejected",
            reason: ansEpoch < this.activeEpoch ? "stale_epoch" : "revoked_epoch",
            epoch: ansEpoch,
            activeEpoch: this.activeEpoch,
            revokedEpochFloor: this.revokedEpochFloor,
            turnId: data.turnId,
            frameIdx: data.frameIdx,
            droppedSamples: pcm.length,
            atSample: currentFrame,
          });
          return;
        }
        if (ansEpoch !== this.activeEpoch) {
          this.answerFramesRejected++;
          this.port.postMessage({
            type: "answer_frame_rejected",
            reason: ansEpoch < this.activeEpoch ? "stale_epoch" : "epoch_not_opened",
            epoch: ansEpoch,
            activeEpoch: this.activeEpoch,
            revokedEpochFloor: this.revokedEpochFloor,
            turnId: data.turnId,
            frameIdx: data.frameIdx,
            droppedSamples: pcm.length,
            atSample: currentFrame,
          });
          return;
        }
        if (pcm.length === 0 || this.answerQueued >= this.answerQueueCapacity) {
          this.answerFramesRejected++;
          this.port.postMessage({
            type: "answer_frame_rejected",
            reason: pcm.length === 0 ? "empty_pcm" : "queue_full",
            epoch: ansEpoch,
            activeEpoch: this.activeEpoch,
            revokedEpochFloor: this.revokedEpochFloor,
            turnId: data.turnId,
            frameIdx: data.frameIdx,
            droppedSamples: pcm.length,
            atSample: currentFrame,
          });
          return;
        }

        // Valid current-epoch answer frame: atomically close bridge for this epoch before enqueuing answer!
        if (!this.bridgeCancelled || this.bridgeQueued > 0 || this.phase === "bridge") {
          const dropped = this.flushBridgeQueue();
          this.bridgeCancelled = true;
          this.lastCancelSample = currentFrame;
          this.port.postMessage({
            type: "bridge_cancelled",
            epoch: this.activeEpoch,
            revokedEpochFloor: this.revokedEpochFloor,
            reason: "auto_cancel_on_answer",
            cancelSample: currentFrame,
            droppedFrames: dropped.droppedFrames,
            droppedSamples: dropped.droppedSamples,
            droppedAnswerFrames: 0,
            droppedAnswerSamples: 0,
          });
        }
        this.phase = "answer";
        const slot = (this.answerHead + this.answerQueued) % this.answerQueueCapacity;
        this.answerQueue[slot] = { epoch: ansEpoch, turnId: data.turnId ?? ansEpoch, frameIdx: data.frameIdx, pcm };
        this.answerQueued++;
        this.answerFramesAccepted++;
        this.port.postMessage({
          type: "answer_frame_accepted",
          epoch: ansEpoch,
          turnId: data.turnId ?? ansEpoch,
          frameIdx: data.frameIdx,
          samples: pcm.length,
          queueDepth: this.answerQueued,
          atSample: currentFrame,
        });
        return;
      }

      if (data.type === "flush_all") {
        const b = this.flushBridgeQueue();
        const a = this.flushAnswerQueue();
        if (this.activeEpoch > this.revokedEpochFloor) {
          this.revokedEpochFloor = this.activeEpoch;
        }
        this.phase = "idle";
        this.bridgeCancelled = true;
        this.lastCancelSample = currentFrame;
        this.port.postMessage({
          type: "flushed_all",
          activeEpoch: this.activeEpoch,
          revokedEpochFloor: this.revokedEpochFloor,
          droppedBridgeFrames: b.droppedFrames,
          droppedBridgeSamples: b.droppedSamples,
          droppedAnswerFrames: a.droppedFrames,
          droppedAnswerSamples: a.droppedSamples,
          atSample: currentFrame,
        });
        return;
      }

      if (data.type === "snapshot") {
        this.port.postMessage({
          type: "snapshot",
          tag: data.tag ?? "",
          sampleRate,
          currentFrame,
          activeEpoch: this.activeEpoch,
          revokedEpochFloor: this.revokedEpochFloor,
          phase: this.phase,
          cancelled: this.bridgeCancelled,
          lastCancelSample: this.lastCancelSample,
          bridgeQueued: this.bridgeQueued,
          answerQueued: this.answerQueued,
          totalSamplesRendered: this.totalSamplesRendered,
          bridgeNonzeroSamples: this.bridgeNonzeroSamples,
          bridgePostCancelNonzeroSamples: this.bridgePostCancelNonzeroSamples,
          answerNonzeroSamples: this.answerNonzeroSamples,
          overlapSamples: this.overlapSamples,
          bridgeFramesAccepted: this.bridgeFramesAccepted,
          bridgeFramesPlayed: this.bridgeFramesPlayed,
          bridgeFramesRejected: this.bridgeFramesRejected,
          answerFramesAccepted: this.answerFramesAccepted,
          answerFramesPlayed: this.answerFramesPlayed,
          answerFramesRejected: this.answerFramesRejected,
        });
      }
    };
  }

  private flushBridgeQueue(): { droppedFrames: number; droppedSamples: number } {
    let droppedFrames = 0;
    let droppedSamples = 0;
    for (let k = 0; k < this.bridgeQueued; k++) {
      const idx = (this.bridgeHead + k) % this.bridgeQueueCapacity;
      const item = this.bridgeQueue[idx];
      if (item) {
        droppedFrames++;
        droppedSamples += k === 0 ? Math.max(0, item.pcm.length - this.bridgeOffset) : item.pcm.length;
        this.bridgeQueue[idx] = undefined;
      }
    }
    this.bridgeHead = 0;
    this.bridgeQueued = 0;
    this.bridgeOffset = 0;
    return { droppedFrames, droppedSamples };
  }

  private flushAnswerQueue(): { droppedFrames: number; droppedSamples: number } {
    let droppedFrames = 0;
    let droppedSamples = 0;
    for (let k = 0; k < this.answerQueued; k++) {
      const idx = (this.answerHead + k) % this.answerQueueCapacity;
      const item = this.answerQueue[idx];
      if (item) {
        droppedFrames++;
        droppedSamples += k === 0 ? Math.max(0, item.pcm.length - this.answerOffset) : item.pcm.length;
        this.answerQueue[idx] = undefined;
      }
    }
    this.answerHead = 0;
    this.answerQueued = 0;
    this.answerOffset = 0;
    return { droppedFrames, droppedSamples };
  }

  process(_inputs: Float32Array[][], outputs: Float32Array[][]): boolean {
    const out = outputs[0];
    if (!out || !out[0]) return true;
    const bridgeCh = out[0];
    const answerCh = out[1];
    const n = bridgeCh.length;

    for (let i = 0; i < n; i++) {
      let bSample = 0.0;
      let aSample = 0.0;

      // Mutual-exclusion phase dispatch: bridge and answer can NEVER emit in the same sample!
      if (this.phase === "bridge" && !this.bridgeCancelled && this.bridgeQueued > 0) {
        const head = this.bridgeQueue[this.bridgeHead];
        if (head && head.epoch === this.activeEpoch && head.epoch > this.revokedEpochFloor) {
          bSample = head.pcm[this.bridgeOffset++] ?? 0.0;
          if (this.bridgeOffset >= head.pcm.length) {
            this.bridgeFramesPlayed++;
            this.port.postMessage({
              type: "bridge_frame_played",
              epoch: head.epoch,
              reqId: head.reqId,
              frameIdx: head.frameIdx,
              endSample: currentFrame + i + 1,
            });
            this.bridgeQueue[this.bridgeHead] = undefined;
            this.bridgeHead = (this.bridgeHead + 1) % this.bridgeQueueCapacity;
            this.bridgeQueued--;
            this.bridgeOffset = 0;
          }
        }
      } else if (this.phase === "answer" && this.answerQueued > 0) {
        const head = this.answerQueue[this.answerHead];
        if (head && head.epoch === this.activeEpoch && head.epoch > this.revokedEpochFloor) {
          aSample = head.pcm[this.answerOffset++] ?? 0.0;
          if (this.answerOffset >= head.pcm.length) {
            this.answerFramesPlayed++;
            this.port.postMessage({
              type: "answer_frame_played",
              epoch: head.epoch,
              turnId: head.turnId,
              frameIdx: head.frameIdx,
              endSample: currentFrame + i + 1,
            });
            this.answerQueue[this.answerHead] = undefined;
            this.answerHead = (this.answerHead + 1) % this.answerQueueCapacity;
            this.answerQueued--;
            this.answerOffset = 0;
          }
        }
      }

      bridgeCh[i] = bSample;
      if (answerCh) answerCh[i] = aSample;

      if (bSample !== 0) {
        this.bridgeNonzeroSamples++;
        if (this.bridgeCancelled) this.bridgePostCancelNonzeroSamples++;
      }
      if (aSample !== 0) this.answerNonzeroSamples++;
      if (bSample !== 0 && aSample !== 0) this.overlapSamples++;
    }

    this.totalSamplesRendered += n;
    return true;
  }
}

interface QuantumStat {
  startSample: number;
  length: number;
  bridgeNz: number;
  answerNz: number;
  overlapNz: number;
  bridgeSumSq: number;
  answerSumSq: number;
  bridgePeak: number;
  answerPeak: number;
}

class BridgeTapVerifierWorklet extends AudioWorkletProcessor {
  private quanta: QuantumStat[] = [];
  private totalSamples = 0;

  constructor() {
    super();
    this.port.onmessage = ({ data }: MessageEvent<{ type: string; tag?: string }>) => {
      if (!data || typeof data !== "object") return;
      if (data.type === "reset") {
        this.quanta = [];
        this.totalSamples = 0;
        this.port.postMessage({ type: "tap_reset", atSample: currentFrame });
      } else if (data.type === "dump") {
        this.port.postMessage({
          type: "tap_dump",
          tag: data.tag ?? "",
          sampleRate,
          currentFrame,
          totalSamples: this.totalSamples,
          quantaCount: this.quanta.length,
          quanta: this.quanta,
        });
      }
    };
  }

  process(inputs: Float32Array[][], outputs: Float32Array[][]): boolean {
    const inp = inputs[0];
    const out = outputs[0];
    const inB = inp?.[0];
    const inA = inp?.[1];
    const n = out?.[0]?.length ?? inB?.length ?? 128;

    let bridgeNz = 0;
    let answerNz = 0;
    let overlapNz = 0;
    let bridgeSumSq = 0;
    let answerSumSq = 0;
    let bridgePeak = 0;
    let answerPeak = 0;

    for (let i = 0; i < n; i++) {
      const b = inB?.[i] ?? 0.0;
      const a = inA?.[i] ?? 0.0;
      if (out?.[0]) out[0][i] = b;
      if (out?.[1]) out[1][i] = a;
      if (b !== 0) {
        bridgeNz++;
        bridgeSumSq += b * b;
        const ab = Math.abs(b);
        if (ab > bridgePeak) bridgePeak = ab;
      }
      if (a !== 0) {
        answerNz++;
        answerSumSq += a * a;
        const aa = Math.abs(a);
        if (aa > answerPeak) answerPeak = aa;
      }
      if (b !== 0 && a !== 0) overlapNz++;
    }

    if (bridgeNz > 0 || answerNz > 0 || overlapNz > 0) {
      this.quanta.push({
        startSample: currentFrame,
        length: n,
        bridgeNz,
        answerNz,
        overlapNz,
        bridgeSumSq,
        answerSumSq,
        bridgePeak,
        answerPeak,
      });
    }
    this.totalSamples += n;
    return true;
  }
}

registerProcessor("epoch-fenced-bridge", EpochFencedBridgeWorklet);
registerProcessor("bridge-tap-verifier", BridgeTapVerifierWorklet);
