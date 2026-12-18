// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors

/** One local, stateful model. A yield resets reply history inside step(). */
export interface NativeAudioStream {
  reset(): void | Promise<void>;
  step(pcm: Float32Array, yieldThreshold?: number): Promise<{
    row: number;
    audio: Float32Array;
    yielded: boolean;
  }>;
}

const active = new WeakSet<NativeAudioStream>();
const valid = (pcm: Float32Array) =>
  pcm instanceof Float32Array && pcm.length === 1920 && pcm.every(Number.isFinite);

/**
 * One call per 24 kHz context. Connect a mono source to node, then node to the
 * output. The caller owns the source and context. Await close() before reusing
 * the model, including after onError. No microphone or speaker opens here.
 */
export async function connectNativeAudio(
  context: BaseAudioContext,
  stream: NativeAudioStream,
  options: {
    workletUrl?: string | URL;
    /** Extra captures allowed behind the running step. A gap ends the replay. */
    maxQueuedRows: 0 | 1 | 2;
    /** Start playback one row after capture ends to absorb jitter within the 80 ms budget. */
    alignPlayback?: boolean;
    yieldThreshold?: number;
    onError: (error: Error) => void;
  },
) {
  const { maxQueuedRows, alignPlayback, yieldThreshold, onError } = options;
  if (context.sampleRate !== 24000) throw new RangeError("Native audio needs a 24 kHz context");
  if (![0, 1, 2].includes(maxQueuedRows)) throw new RangeError("Expected 0, 1 or 2 waiting rows");
  if (yieldThreshold !== undefined && !(yieldThreshold >= 0 && yieldThreshold <= 1))
    throw new RangeError("Expected a yield threshold in [0, 1]");
  if (active.has(stream)) throw new Error("Native stream already in use");
  active.add(stream);
  let node: AudioWorkletNode;
  try {
    await context.audioWorklet.addModule(options.workletUrl ?? "./duplex-worklet.js");
    await stream.reset();
    node = new AudioWorkletNode(context, "voice-duplex", {
      channelCount: 1, channelCountMode: "explicit", outputChannelCount: [1],
    });
  } catch (error) {
    active.delete(stream);
    throw error;
  }

  let closed = false, ended = false, pending = 0, next = 0;
  let tail = Promise.resolve();
  function close() {
    if (!closed) {
      closed = true;
      node.port.onmessage = node.onprocessorerror = null;
      node.port.postMessage({ type: "flush" });
      node.disconnect();
      node.port.close();
      tail = tail.finally(() => active.delete(stream));
    }
    return tail;
  }
  function fail(error: unknown) {
    if (closed) return;
    void close();
    onError(error instanceof Error ? error : new Error(String(error)));
  }
  node.onprocessorerror = () => fail(new Error("Native audio worklet failed"));
  node.port.onmessage = ({ data }) => {
    const { type, row, pcm } = data;
    if (type === "rejected") return fail(new Error(`Playback rejected row ${row}`));
    if (type !== "capture" || closed || ended) return;
    if (row !== next++ || !valid(pcm)) return fail(new Error(`Invalid capture at row ${row}`));
    if (pending > maxQueuedRows) return fail(new Error(`Native audio overrun at row ${row}`));
    const startSample = alignPlayback ? data.endSample + pcm.length : undefined;
    if (alignPlayback && (!Number.isSafeInteger(data.endSample) || data.endSample < pcm.length || !Number.isSafeInteger(startSample)))
      return fail(new Error(`Invalid capture clock at row ${row}`));
    pending++;
    // Keep the recurrent state in capture order. Closing cancels queued steps
    // and discards any result still on its way back from the GPU.
    tail = tail.then(async () => {
      if (closed) return;
      const reply = await stream.step(pcm, yieldThreshold);
      if (closed) return;
      const { audio, yielded } = reply;
      if (reply.row !== row || !valid(audio) || typeof yielded !== "boolean" || (yielded && audio.some(x => x !== 0)))
        throw new Error(`Invalid native reply at row ${row}`);
      const playback = { type: yielded ? "flush" : undefined, row, pcm: audio };
      node.port.postMessage(alignPlayback ? { ...playback, startSample } : playback);
      pending--;
    }).catch(fail);
  };
  // Stop admitting model work while previous replies drain. The caller still
  // owns the source and must close the graph after the last playback event.
  function endInput() { ended = true; }
  return { node, close, endInput };
}
