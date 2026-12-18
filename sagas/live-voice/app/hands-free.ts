// SPDX-License-Identifier: MIT
import { frameCaller, maxRecordingSamples, type beginQuestion, type Reply } from "./spoken-turn.ts";

type Turn = ReturnType<typeof beginQuestion>;
type Voice = { begin(emit: (frames: Float32Array[]) => void): Turn };
type Events = {
  /** Stop any queued playback immediately. Also called when ending the session. */
  stopPlayback(): void;
  play(frames: Float32Array[]): void;
  /** Opt in only between sending a question and starting its answer. */
  waitingForReply?(): boolean;
  start?(): void;
  submitted?(atLimit: boolean): void;
  complete?(reply: Reply): void;
  error(cause: unknown): void;
};

const packet = 480; // 20 ms at 24 kHz
const arm = 3, pause = 24, history = 12;

type Boundary = {
  waitingForReply?(): boolean;
  start(): void;
  send(frame: Float32Array): void;
  end(atLimit: boolean): void;
};

function power(x: Float32Array) {
  let energy = 0;
  for (const v of x) energy += v * v;
  return energy;
}

// A brief decaying burst or a small rise over recent background can discard
// a complete question. Require a second run in these two cases only.
function uncertain(recent: Float32Array[], last: number) {
  const background = recent.slice(0, -arm).map(power).sort((a, b) => a - b);
  const floor = background[Math.floor(background.length / 2)] ?? 0;
  const peak = Math.max(...recent.slice(-arm, -1).map(power));
  return last <= 4 * floor || 8 * last < peak;
}

/** Independent short questions. The host supplies 20 ms bins, including silence. */
export function createTurnDetector(out: Boundary) {
  let waitForQuiet = false, voiced = 0, quiet = 0, samples = 0;
  let capture: ReturnType<typeof frameCaller> | undefined;
  const recent: Float32Array[] = [];
  let confirming = false;
  function finish(atLimit = false) {
    if (!capture) return;
    capture.end();
    capture = undefined;
    waitForQuiet = atLimit;
    voiced = quiet = samples = 0;
    out.end(atLimit);
  }
  function add(x: Float32Array) {
    if (!(x instanceof Float32Array) || x.length !== packet || !x.every(Number.isFinite))
      throw Error("Expected 20 ms of finite mono PCM");
    const energy = power(x);
    const active = energy > packet * 10 ** -4.5;
    quiet = active ? 0 : quiet + 1;
    if (waitForQuiet) {
      // One long sound can reach the recording limit only once.
      if (quiet >= pause) waitForQuiet = false;
    } else if (!capture) {
      voiced = active ? voiced + 1 : 0;
      recent.push(x.slice());
      if (confirming && active) {
        if (voiced < 2 * arm) return;
        confirming = false;
      } else {
        confirming = false;
        if (recent.length > history + arm) recent.splice(0, recent.length - history - arm);
        if (voiced < arm) return;
        if (out.waitingForReply?.() && uncertain(recent, energy)) {
          // Keep the original pre-roll while waiting up to 60 ms.
          confirming = true;
          return;
        }
      }
      out.start();
      capture = frameCaller(out.send);
      for (const part of recent) capture.add(part);
      samples = recent.length * packet;
      recent.length = 0;
    } else {
      capture.add(x);
      samples += packet;
      if (quiet >= pause || samples >= maxRecordingSamples) finish(samples >= maxRecordingSamples);
    }
  }
  return {
    add,
    submit: () => finish(),
    get recording() { return !!capture; },
    get waitingForQuiet() { return waitForQuiet; },
  };
}

type Question = { turn?: Turn; pending: Float32Array[]; submitted: boolean };

/**
 * A microphone and a speaker may overlap. Only one model question may run.
 * While cancellation drains, keep the newest question with its original onset.
 * No microphone is opened here. Stop capture and await close before disposing the voice.
 */
export function createHandsFree(voice: Voice, out: Events) {
  let current: Question | undefined, closed = false;
  let drained = Promise.resolve();

  function retire() {
    const old = current;
    current = undefined;
    if (old) old.pending.length = 0;
    if (old?.turn) {
      drained = old.turn.cancel();
      void drained.catch(fail);
    }
    out.stopPlayback();
  }
  function close() {
    if (!closed) {
      closed = true;
      retire();
    }
    return drained;
  }
  function fail(cause: unknown) {
    if (closed) return;
    void close();
    out.error(cause);
  }
  async function submit(q: Question) {
    const result = await q.turn!.submit();
    if (current !== q) return;
    current = undefined;
    out.complete?.(result);
  }
  const detector = createTurnDetector({
    waitingForReply: () => out.waitingForReply?.() ?? false,
    start() {
      retire();
      if (closed) return;
      const q: Question = { pending: [], submitted: false };
      current = q;
      void drained.then(async () => {
        if (current !== q) return;
        q.turn = voice.begin(frames => {
          if (current === q) out.play(frames);
        });
        for (const frame of q.pending) q.turn.push(frame);
        q.pending.length = 0;
        if (q.submitted) await submit(q);
      }).catch(fail);
    },
    send(frame) {
      if (current?.turn) current.turn.push(frame);
      else current?.pending.push(frame);
    },
    end(atLimit) {
      const q = current;
      if (!q) return;
      q.submitted = true;
      out.submitted?.(atLimit);
      if (current === q && q.turn) void submit(q).catch(fail);
    },
  });
  return {
    add(x: Float32Array) {
      if (closed) return;
      const before = detector.recording;
      detector.add(x);
      // A host can submit synchronously from the onset callback.
      if (!closed && !before && detector.recording) out.start?.();
    },
    submit() { if (!closed) detector.submit(); },
    close,
    get recording() { return !closed && detector.recording; },
    get waitingForQuiet() { return !closed && detector.waitingForQuiet; },
  };
}
