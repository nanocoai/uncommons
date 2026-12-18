// SPDX-License-Identifier: MIT
// bun sagas/live-voice/app/test-duplex-late.ts
// Exercise the actual processor on sample boundaries, with a fake Web Audio port.
import assert from "node:assert/strict";

type Late = "keep" | "skip";
type Row = { row: number; pcm: Float32Array; late?: Late; startSample?: number; type?: "flush" };
type Receipt = { type: string; row: number; endSample?: number; atSample?: number; partial?: { row: number; samples: number } };
type Processor = {
  port: { onmessage(event: { data: Row | { type: "flush" } }): void; postMessage(data: Receipt): void };
  process(input: Float32Array[][], output: Float32Array[][]): boolean;
};
let Worklet: new () => Processor;
const N = 1920, start = 28000;
Object.assign(globalThis, {
  sampleRate: 24000,
  AudioWorkletProcessor: class { port = {} },
  registerProcessor(name: string, ctor: typeof Worklet) {
    assert.equal(name, "voice-duplex");
    Worklet = ctor;
  },
});
await import("./duplex-worklet.ts");

function session() {
  const w = new Worklet();
  const events: Receipt[] = [];
  w.port.postMessage = data => { if (data.type !== "capture") events.push(data) };
  let now = start;
  function send(row: number, late?: Late, startSample?: number, type?: "flush") {
    const pcm = new Float32Array(N).fill((row + 1) / 64);
    w.port.onmessage({ data: { row, late, startSample, pcm, type } });
  }
  function play(n: number) {
    const all = new Float32Array(n);
    for (let i = 0; i < n; i += 128) {
      Object.assign(globalThis, { currentFrame: now + i });
      assert(w.process([], [[all.subarray(i, i + 128)]]));
    }
    now += n;
    return all;
  }
  return { send, play, events };
}

{
  const { send, play, events } = session();
  send(0, "skip", start - 1);
  send(1, "skip", start - 1);
  send(2, "skip", start);
  send(3, "keep", start + 2 * N);
  assert(play(N).every(v => v === 3 / 64));
  assert(play(N).every(v => v === 0));
  assert(play(N).every(v => v === 4 / 64));
  assert.deepEqual(events, [
    { type: "dropped", row: 0, atSample: start }, { type: "dropped", row: 1, atSample: start },
    { type: "played", row: 2, endSample: start + N },
    { type: "played", row: 3, endSample: start + 3 * N },
  ]);
}
{
  const { send, play, events } = session();
  send(0, "skip");
  send(1, "skip", start + N - 1);
  send(2, "keep", start + N);
  assert(play(N + 128).every((v, i) => v === (i < N ? 1 : 3) / 64));
  send(4, "keep", start + N + 128, "flush");
  assert(play(N).every(v => v === 5 / 64));
  assert.deepEqual(events[2], {
    type: "flushed", row: 4, dropped: 1, partial: { row: 2, samples: 128 },
  });
  assert.deepEqual(events.map(e => [e.type, e.row]), [
    ["played", 0], ["dropped", 1], ["flushed", 4], ["played", 4],
  ]);
}
{
  const { send, play, events } = session();
  // Started on time. A late clock must not convert a partial row to a drop.
  send(0, "skip", start);
  assert(play(128).every(v => v === 1 / 64));
  send(1, "skip", start + 127);
  send(2, "skip", start + N);
  assert(play(2 * N - 128).every((v, i) => v === (i < N - 128 ? 1 : 3) / 64));
  assert.deepEqual(events.map(e => [e.type, e.row]), [["played", 0], ["dropped", 1], ["played", 2]]);
}

// The decision is made at the actual sample, including inside a render quantum.
{
  const { send, play, events } = session();
  send(0, "keep", start + 17);
  send(1, "skip", start + N + 16);
  send(2, "keep", start + N + 17);
  const v = play(2 * N + 128);
  assert(v.every((x, i) => x === (i < 17 || i >= 2 * N + 17 ? 0 : i < N + 17 ? 1 / 64 : 3 / 64)));
  assert.deepEqual(events, [
    { type: "played", row: 0, endSample: start + 17 + N },
    { type: "dropped", row: 1, atSample: start + 17 + N },
    { type: "played", row: 2, endSample: start + 17 + 2 * N },
  ]);
}

// Keep one full row queued past the one-second backlog check. A legacy drop
// may splice its successor only if that successor is also unmarked.
for (const queued of [false, true]) for (const marked of [false, true]) {
  for (const protect of [false, true]) {
    const { send, play, events } = session();
    const add = (i: number) => send(i, (i === 13 ? marked : i === 14 && protect) ? "keep" : undefined, start + (i - 2) * N);
    add(0);
    add(1);
    add(2);
    for (let i = 0; i < 12; i++) {
      assert(play(N).every(v => v === (i + 1) / 64));
      if (i < 11) add(i + 3);
    }
    if (queued) add(14);
    assert(play(N).every(v => v === 13 / 64));
    if (marked) assert(play(N).every(v => v === 14 / 64));
    if (!queued) add(14);
    const next = play(N);
    assert.equal(next[0], (protect || marked ? 15 : 14) / 64);
    if (protect || marked) assert(next.every(v => v === 15 / 64));
    assert.deepEqual(events.filter(e => e.type === "dropped").map(e => e.row), marked ? [] : [13]);
    if (!marked) assert.deepEqual(events.find(e => e.type === "dropped"), { type: "dropped", row: 13 });
    assert.equal(events.at(-1)?.row, 14);
  }
}
// A backlog drop on the one-second check can make a late "skip" row the head.
// It must be skipped on that sample, not played late.
{
  const { send, play, events } = session();
  const check = start + 23999; // the 24,000th sample runs the backlog check
  const add = (i: number) => send(i, i === 13 ? "skip" : undefined, i === 0 ? start + 959 : i === 13 ? check - 1 : undefined);
  for (let i = 0; i < 3; i++) add(i);
  // Rows play back to back from start + 959, so row 11 ends just before the check and row 12 starts the backlog.
  for (let i = 3; i <= 15; i++) { play(N); add(i); }
  play(2 * N);
  assert.deepEqual(events.filter(e => e.row >= 11 && e.row <= 14), [
    { type: "played", row: 11, endSample: check },
    { type: "dropped", row: 12 },
    { type: "dropped", row: 13, atSample: check },
    { type: "played", row: 14, endSample: check + N },
  ]);
}
console.log("Late deadlines, intact speech, mixed queues, legacy drops and partial flush passed.");
