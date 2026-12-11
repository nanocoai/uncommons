export {};

declare const sampleRate: number;
declare const currentFrame: number;
declare abstract class AudioWorkletProcessor {
  readonly port: MessagePort;
  abstract process(inputs: Float32Array[][], outputs: Float32Array[][]): boolean;
}
declare function registerProcessor(name: string, processor: typeof DuplexWorklet): void;

type Playback = { row: number; pcm: Float32Array };
type WorkletCommand = Playback | { type: "flush"; row?: number };

class DuplexWorklet extends AudioWorkletProcessor {
  private readonly frameSamples = Math.round(sampleRate * 0.08);
  private capture = new Float32Array(this.frameSamples);
  private captureOffset = 0;
  private row = 0;

  private readonly queue: Array<Playback | undefined> = new Array(4);
  private head = 0;
  private queued = 0;
  private playbackOffset = 0;

  constructor() {
    super();
    this.port.onmessage = ({ data }: MessageEvent<WorkletCommand>) => {
      if ("type" in data && data.type === "flush") {
        // Barge-in / turn-end flush: drop queued playback rows immediately so the speaker yields on the next quantum.
        const dropped = this.queued;
        this.queue.fill(undefined);
        this.head = 0;
        this.queued = 0;
        this.playbackOffset = 0;
        this.port.postMessage({ type: "flushed", row: data.row ?? this.row, dropped });
        return;
      }
      if (data.pcm.length !== this.frameSamples || this.queued === this.queue.length) {
        this.port.postMessage({ type: "rejected", row: data.row });
        return;
      }
      this.queue[(this.head + this.queued) % this.queue.length] = data;
      this.queued++;
    };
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

      const playback = this.queue[this.head];
      if (playback) {
        output[i] = playback.pcm[this.playbackOffset++];
        if (this.playbackOffset === this.frameSamples) {
          this.port.postMessage({ type: "played", row: playback.row, endSample: currentFrame + i + 1 });
          this.queue[this.head] = undefined;
          this.head = (this.head + 1) % this.queue.length;
          this.queued--;
          this.playbackOffset = 0;
        }
      }
    }
    return true;
  }
}

registerProcessor("voice-duplex", DuplexWorklet);
