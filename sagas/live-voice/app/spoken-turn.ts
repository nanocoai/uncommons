// SPDX-License-Identifier: MIT
export interface SpokenTurnVoice {
  reset(): Promise<void> | void;
  step(input: Float32Array): Promise<{
    row: number;
    audio: Float32Array;
    previous?: Float32Array | null;
    hasContent: boolean;
    canFinish: boolean;
  }>;
  continueReply(): Promise<{ row: number; audio: Float32Array }>;
}

export const sampleRate = 24000,
  frameSamples = 1920,
  maxRecordingSamples = 180 * frameSamples;
export const maxAnswerFrames = 120;
const bin = 480,
  lead = 12,
  afterSend = 96;
type Voice = SpokenTurnVoice;
type Stop = "cancelled" | "silence" | "early" | "unfinished" | "inaudible";
export type Reply = { kind: Stop } | { kind: "answer"; frames: number; limited: boolean };

function active(a: Float32Array, start: number) {
  let square = 0;
  for (let i = start; i < start + bin; i++) square += a[i]! ** 2;
  return square > bin * 10 ** -4.5;
}

/**
 * Keep 240 ms of real room tone before speech (pad if the caller starts immediately).
 * Once started, retain every sample, including pauses. Finish pads the last packet once.
 */
export function frameCaller(push: (packet: Float32Array) => void) {
  let packet = new Float32Array(frameSamples),
    used = 0,
    partial = new Float32Array(bin),
    count = 0;
  let recorded = 0,
    ended = false,
    started = false;
  const history: Float32Array[] = [];
  function append(samples: Float32Array) {
    packet.set(samples, used);
    used += samples.length;
    if (used === frameSamples) {
      push(packet);
      packet = new Float32Array(frameSamples);
      used = 0;
    }
  }
  function consume() {
    if (!started && active(partial, 0)) {
      for (let i = history.length; i < lead; i++) append(new Float32Array(bin));
      for (const part of history) append(part);
      history.length = 0;
      started = true;
    }
    if (started) append(partial);
    else {
      history.push(partial);
      if (history.length > lead) history.shift();
    }
    partial = new Float32Array(bin);
    count = 0;
  }
  return {
    add(input: Float32Array) {
      if (
        ended ||
        !(input instanceof Float32Array) ||
        !input.every(Number.isFinite) ||
        recorded + input.length > maxRecordingSamples
      )
        throw Error("Invalid or overlong recording");
      for (let offset = 0; offset < input.length; ) {
        const take = Math.min(bin - count, input.length - offset);
        partial.set(input.subarray(offset, offset + take), count);
        offset += take;
        count += take;
        recorded += take;
        if (count === bin) consume();
      }
    },
    end() {
      if (ended) throw Error("Already submitted");
      ended = true;
      if (count) consume();
      if (used) push(packet);
      history.length = 0;
      return { began: started, recorded };
    },
  };
}

/**
 * One submitted question per reset. Accept whole caller packets from frameCaller.
 * Listen during capture. Keep the draft private until submit AND a content-bearing close.
 * At most one model operation is in flight. Await submit or cancel before reusing the voice.
 */
export function beginQuestion(voice: Voice, emit: (frames: Float32Array[]) => void) {
  let received = 0,
    lastActive = -1,
    position = 0,
    closed = false,
    submitted = false,
    cancelled = false;
  let audible = false,
    quiet = 0,
    delivered = 0;
  let draft: Float32Array[] = [];
  const silent = new Float32Array(frameSamples);
  // Serialize WebGPU work without blocking the capture clock. Bound the queue by the recording limit.
  let queue = Promise.resolve().then(() => {
    if (!cancelled) return voice.reset();
  });
  // Wait until submit/cancel to propagate a rejection while the caller is still recording.
  const observe = () => {
    void queue.catch(() => {});
  };
  observe();

  function keep(audio: Float32Array, pastEnd: boolean) {
    if (!(audio instanceof Float32Array) || audio.length !== frameSamples || !audio.every(Number.isFinite))
      throw Error("Invalid reply packet");
    draft.push(audio.slice());
    let stop = false;
    for (let j = 0; j < frameSamples; j += bin) {
      if (active(audio, j)) {
        audible = true;
        quiet = 0;
      } else if (audible && pastEnd && ++quiet >= 24) {
        stop = true;
        break;
      }
    }
    return stop;
  }

  async function listen(input: Float32Array) {
    if (cancelled || closed || draft.length >= maxAnswerFrames - 1) return;
    const part = await voice.step(input);
    if (cancelled) return;
    if (part.row !== position++) throw Error("Listener clock mismatch");
    if (!part.hasContent) {
      draft.length = 0;
      audible = false;
    } else {
      if (part.previous) {
        // A held first packet is resolved before the terminal decision or any playback.
        if (draft.length !== 1 || audible) throw Error("Missing deferred packet");
        draft.length = 0;
        keep(part.previous, false);
      }
      keep(part.audio, false);
    }
    closed = part.canFinish && part.hasContent;
  }

  function push(packet: Float32Array) {
    if (
      submitted ||
      cancelled ||
      !(packet instanceof Float32Array) ||
      packet.length !== frameSamples ||
      !packet.every(Number.isFinite) ||
      received >= maxRecordingSamples / frameSamples + lead / 4
    )
      throw Error("Invalid or excess caller packet");
    for (let i = 0; i < frameSamples; i += bin) if (active(packet, i)) lastActive = received;
    received++;
    if (!closed) {
      const owned = packet.slice();
      queue = queue.then(() => listen(owned));
      observe();
    }
  }

  async function finish(): Promise<Reply> {
    if (cancelled) return { kind: "cancelled" };
    if (lastActive < 0) return { kind: "silence" };
    for (let i = 0; !closed && i < afterSend && draft.length < maxAnswerFrames - 1; i++) {
      await listen(silent);
      if (cancelled) return { kind: "cancelled" };
    }
    if (!closed) return { kind: "unfinished" };
    if (lastActive >= position) return { kind: "early" };

    // The first continuation consumes the closing key. Count quiet only after that.
    let done = false,
      pastEnd = false;
    while (!done && delivered + draft.length < maxAnswerFrames) {
      const part = await voice.continueReply();
      if (cancelled) return { kind: "cancelled" };
      if (part.row !== position++) throw Error("Speaker clock mismatch");
      done = keep(part.audio, pastEnd);
      pastEnd = true;
      if (audible) {
        delivered += draft.length;
        emit(draft);
        draft = [];
        if (cancelled) return { kind: "cancelled" };
      }
    }
    if (!delivered) return { kind: "inaudible" };
    return { kind: "answer", frames: delivered, limited: !done };
  }

  return {
    push,
    submit() {
      if (submitted || cancelled) throw Error("Question already closed");
      submitted = true;
      const result = queue.then(finish);
      queue = result.then(() => {});
      observe();
      return result;
    },
    async cancel() {
      cancelled = true;
      draft.length = 0;
      await queue;
    },
  };
}
