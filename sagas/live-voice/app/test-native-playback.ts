// SPDX-License-Identifier: MIT
// bun sagas/live-voice/app/test-native-playback.ts
// Exercise the actual bridge and worklet. Only the model and the Web Audio ports are fake.
import assert from "node:assert/strict";
import { connectNativeAudio, type NativeAudioStream } from "./native-audio.ts";

type Packet = { type: string; row: number; endSample?: number; pcm?: Float32Array };
type Processor = {
  port: { postMessage(data: Packet): void; onmessage(event: { data: Packet }): void };
  process(input: Float32Array[][], output: Float32Array[][]): boolean;
};
let Worklet: new () => Processor;
const rate = 24000, frame = 1920, quantum = 128, rows = 48, origin = 2391;
Object.assign(globalThis, {
  sampleRate: rate, currentFrame: origin,
  AudioWorkletProcessor: class { port = {} },
  registerProcessor(name: string, ctor: typeof Worklet) {
    assert.equal(name, "voice-duplex");
    Worklet = ctor;
  },
});
await import("./duplex-worklet.ts");

const tick = () => new Promise<void>(resolve => setImmediate(resolve));
async function replay(first: number, next: number, alignPlayback?: boolean, yieldAt = -1, endAt = rows) {
  const processor = new Worklet();
  const dropped: number[] = [], played: number[] = [], errors: string[] = [];
  const out = new Float32Array((rows + 6) * frame);
  let time = 0, due = Infinity, calls = 0;
  let finish: () => void;
  const stream: NativeAudioStream = {
    reset() {},
    step() {
      const row = calls++, yielded = row === yieldAt;
      due = time + (row ? next : first) * quantum;
      return new Promise(resolve => {
        finish = () => {
          due = Infinity;
          resolve({ row, yielded, audio: new Float32Array(frame).fill(yielded ? 0 : (row + 1) / 64) });
        };
      });
    },
  };
  class Node {
    port = {
      onmessage: null as null | ((event: { data: Packet }) => void),
      postMessage(data: Packet) { processor.port.onmessage({ data }); },
      close() {},
    };
    disconnect() {}
  }
  Object.assign(globalThis, { AudioWorkletNode: Node });
  const ctx = { sampleRate: rate, audioWorklet: { async addModule() {} } } as unknown as BaseAudioContext;
  const graph = await connectNativeAudio(ctx, stream, {
    alignPlayback, maxQueuedRows: 2, onError: e => errors.push(e.message),
  });
  processor.port.postMessage = data => {
    if (data.type === "dropped") dropped.push(data.row);
    if (data.type === "played") played.push(data.endSample! - origin - frame);
    if (data.type === "capture") {
      assert.equal(data.endSample, origin + (data.row + 1) * frame);
      graph.node.port.onmessage?.(new MessageEvent("message", { data }));
      if (data.row + 1 === endAt) graph.endInput();
    }
  };
  while (time < out.length) {
    Object.assign(globalThis, { currentFrame: origin + time });
    const block = out.subarray(time, time + quantum);
    time += quantum;
    assert(processor.process([], [[block]]));
    if (time % frame === 0) await tick();
    while (due === time) {
      finish!();
      await tick();
    }
  }
  await graph.close();
  return { out, dropped, played, errors, calls };
}

// Default playback remains immediate. An explicit clock holds early replies for one row.
assert.equal((await replay(10, 10)).played[0], frame + 10 * quantum);
for (const first of [0, 10, 15, 16, 25, 29]) {
  const result = await replay(first, first === 0 ? 0 : 10, true);
  const start = frame + Math.max(frame, first * quantum);
  assert.deepEqual(result.errors, []);
  assert.deepEqual(result.dropped, []);
  assert.equal(result.calls, rows);
  assert.equal(result.played.length, rows);
  assert(result.out.subarray(0, start).every(v => v === 0));
  for (let row = 0; row < rows; row++) {
    const at = start + row * frame;
    assert.equal(result.played[row], at);
    assert(result.out.subarray(at, at + frame).every(v => v === (row + 1) / 64));
  }
}
// A full extra row can be removed without a hole. The input backlog limit stays in force.
const late = await replay(30, 10, true);
assert.deepEqual(late.errors, []);
assert.deepEqual(late.dropped, [22]);
assert.deepEqual(late.played, Array.from({ length: rows - 1 }, (_, i) => (i + 3) * frame));
assert.deepEqual((await replay(46, 10, true)).errors, ["Native audio overrun at row 3"]);

// End input with a step running and another waiting. Keep both replies even
// though new captures continue until playback ends.
const draining = await replay(22, 10, true, -1, 2);
assert.deepEqual(draining.errors, []);
assert.deepEqual(draining.dropped, []);
assert.equal(draining.calls, 2);
const from = frame + 22 * quantum;
assert.deepEqual(draining.played, [from, from + frame]);
assert(draining.out.subarray(from, from + frame).every(v => v === 1 / 64));
assert(draining.out.subarray(from + frame, from + 2 * frame).every(v => v === 2 / 64));
assert(draining.out.subarray(from + 2 * frame).every(v => v === 0));

// A yield arriving during playback silences the very next sample, including the held audio.
const stopped = await replay(10, 10, true, 1);
assert.deepEqual(stopped.errors, []);
const stop = 2 * frame + 10 * quantum;
assert.equal(stopped.out[stop - 1], 1 / 64);
assert(stopped.out.subarray(stop, 4 * frame).every(v => v === 0));
assert.equal(stopped.out[4 * frame], 3 / 64);
console.log("Native playback clock, jitter, recovery, input limit and yield passed.");
