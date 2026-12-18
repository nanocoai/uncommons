// SPDX-License-Identifier: MIT
// Bundle this module for AudioWorklet. It has no input outside the supplied media graph.
export {};
declare const sampleRate: number;
declare abstract class AudioWorkletProcessor {
  readonly port: MessagePort;
}
declare function registerProcessor(name: string, node: typeof SubmittedInput): void;

class SubmittedInput extends AudioWorkletProcessor {
  private packet = new Float32Array(480);
  private used = 0;
  private done = false;
  constructor() {
    super();
    if (sampleRate !== 24000) throw Error("Expected 24 kHz audio");
    this.port.onmessage = ({ data }) => {
      if (this.done || data !== "end") return;
      this.done = true;
      if (this.used) this.port.postMessage(this.packet.slice(0, this.used));
      this.port.postMessage("ended");
    };
  }
  process(inputs: Float32Array[][], outputs: Float32Array[][]) {
    for (const channel of outputs[0] ?? []) channel.fill(0);
    if (this.done) return false;
    const x = inputs[0]?.[0];
    if (!x) return true;
    for (const value of x) {
      this.packet[this.used++] = value;
      if (this.used === this.packet.length) {
        this.port.postMessage(this.packet, [this.packet.buffer]);
        this.packet = new Float32Array(480);
        this.used = 0;
      }
    }
    return true;
  }
}
registerProcessor("submitted-input", SubmittedInput);
