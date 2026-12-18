export {};

declare const sampleRate: number;
declare const currentFrame: number;
declare abstract class AudioWorkletProcessor {
  readonly port: MessagePort;
  abstract process(inputs: Float32Array[][], outputs: Float32Array[][]): boolean;
}
declare function registerProcessor(name: string, processor: typeof DuplexWorklet): void;

type Playback = {
  row: number;
  pcm: Float32Array;
  startSample?: number;
  // Opt in per row. "keep" plays intact, "skip" may be omitted before its first
  // sample if already late. The skip receipt includes the decision atSample.
  // Omit this field for periodic backlog recovery.
  late?: "keep" | "skip";
};
type WorkletCommand = (Playback & { type?: "flush" }) | { type: "flush"; row?: number; pcm?: undefined };

class DuplexWorklet extends AudioWorkletProcessor {
  private readonly frameSamples = Math.round(sampleRate * 0.08);
  private capture = new Float32Array(this.frameSamples);
  private captureOffset = 0;
  private row = 0;

  private readonly queue: Array<Playback | undefined> = new Array(4);
  private head = 0;
  private queued = 0;
  private playbackOffset = 0;
  // Stall recovery: if at least one full row stayed buffered for a whole second, that extra delay is left over
  // from a main-thread stall rather than reply jitter, so drop the oldest unstarted row to bring the speaker back.
  private readonly windowSamples = Math.round(sampleRate);
  private windowLeft = this.windowSamples;
  private minBuffered = Infinity;
  // A dropped row is spliced out with a 5 ms crossfade: the next row fades in over the dropped row's opening samples (the
  // audio that would have followed), so the jump doesn't click. fadeFrom holds the dropped row until its successor arrives.
  private readonly fadeSamples = Math.round(sampleRate * 0.005);
  private fadeFrom: Float32Array | null = null;

  constructor() {
    super();
    this.port.onmessage = ({ data }: MessageEvent<WorkletCommand>) => {
      if ("type" in data && data.type === "flush") {
        // Barge-in / turn-end flush: drop queued playback rows immediately so the speaker yields on the next quantum.
        const dropped = this.queued;
        // Only the head can have reached the output. Its row need not be adjacent to the flush.
        const partial = this.playbackOffset > 0
          ? { row: this.queue[this.head]!.row, samples: this.playbackOffset }
          : undefined;
        this.queue.fill(undefined);
        this.head = 0;
        this.queued = 0;
        this.playbackOffset = 0;
        // The queue is empty now, so any backlog seen earlier in this window is gone: start a fresh window.
        this.windowLeft = this.windowSamples;
        this.minBuffered = Infinity;
        this.fadeFrom = null;
        this.port.postMessage({ type: "flushed", row: data.row ?? this.row, dropped, ...(partial && { partial }) });
        // A model yield includes its silent row. Queue it in this same callback
        // so the audio clock cannot advance between flushing and replacing it.
        if (!data.pcm) return;
      }
      if (data.pcm.length !== this.frameSamples || this.queued === this.queue.length) {
        this.port.postMessage({ type: "rejected", row: data.row });
        return;
      }
      if (this.fadeFrom) {
        if (data.late === undefined) this.crossfade(this.fadeFrom, data.pcm);
        this.fadeFrom = null;
      }
      this.queue[(this.head + this.queued) % this.queue.length] = data;
      this.queued++;
    };
  }

  private dropOldestUnstarted() {
    const n = this.queue.length;
    const at = this.playbackOffset > 0 ? 1 : 0;
    const stale = this.queue[(this.head + at) % n]!;
    if (stale.late !== undefined) return;
    for (let k = at; k < this.queued - 1; k++) this.queue[(this.head + k) % n] = this.queue[(this.head + k + 1) % n];
    this.queue[(this.head + this.queued - 1) % n] = undefined;
    this.queued--;
    const next = this.queue[(this.head + at) % n];
    if (!next) this.fadeFrom = stale.pcm;
    else if (next.late === undefined) this.crossfade(stale.pcm, next.pcm);
    this.port.postMessage({ type: "dropped", row: stale.row });
  }

  // At most one queue's worth of skips. Keep the exact deadline sample,
  // never discard a partial row, and leave later rows on their own clocks.
  private skipLate(now: number) {
    while (this.playbackOffset === 0 && this.queued) {
      const head = this.queue[this.head]!;
      if (head.late !== "skip" || head.startSample === undefined || !(head.startSample < now)) break;
      this.removeHead();
      this.port.postMessage({ type: "dropped", row: head.row, atSample: now });
    }
  }

  private removeHead() {
    this.queue[this.head] = undefined;
    this.head = (this.head + 1) % this.queue.length;
    this.queued--;
    this.playbackOffset = 0;
  }

  private crossfade(from: Float32Array, into: Float32Array) {
    for (let i = 0; i < this.fadeSamples; i++) into[i] = from[i] + (into[i] - from[i]) * (i / this.fadeSamples);
  }

  process(inputs: Float32Array[][], outputs: Float32Array[][]) {
    const input = inputs[0]?.[0];
    const output = outputs[0][0];
    for (let i = 0; i < output.length; i++) {
      this.capture[this.captureOffset++] = input?.[i] ?? 0;
      if (this.captureOffset === this.frameSamples) {
        this.port.postMessage(
          { type: "capture", row: this.row++, endSample: currentFrame + i + 1, pcm: this.capture },
          [this.capture.buffer],
        );
        this.capture = new Float32Array(this.frameSamples);
        this.captureOffset = 0;
      }

      this.skipLate(currentFrame + i);
      const buffered = this.queued * this.frameSamples - this.playbackOffset;
      if (buffered < this.minBuffered) this.minBuffered = buffered;
      if (--this.windowLeft === 0) {
        const unstarted = this.queued - (this.playbackOffset > 0 ? 1 : 0);
        // The deliberate wait is not excess delay. A partial row of lag cannot absorb a full drop.
        const target = this.queue[this.head]?.startSample;
        const canSkip = target === undefined || currentFrame + i - this.playbackOffset - target >= this.frameSamples;
        if (this.minBuffered >= this.frameSamples && unstarted > 0 && canSkip) {
          this.dropOldestUnstarted();
          this.skipLate(currentFrame + i); // the drop can make a late "skip" row the head on this sample
        }
        this.windowLeft = this.windowSamples;
        this.minBuffered = Infinity;
      }

      const playback = this.queue[this.head];
      if (playback && (playback.startSample === undefined || currentFrame + i >= playback.startSample)) {
        output[i] = playback.pcm[this.playbackOffset++];
        if (this.playbackOffset === this.frameSamples) {
          this.port.postMessage({ type: "played", row: playback.row, endSample: currentFrame + i + 1 });
          this.removeHead();
        }
      } else {
        this.fadeFrom = null; // underrun: the successor will start after silence, so there is nothing to splice
      }
    }
    return true;
  }
}

registerProcessor("voice-duplex", DuplexWorklet);
