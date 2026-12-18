// SPDX-License-Identifier: MIT
// bun sagas/live-voice/app/test-hands-free.ts
import assert from "node:assert/strict";
import { createHandsFree, createTurnDetector } from "./hands-free.ts";
import { maxRecordingSamples, type Reply } from "./spoken-turn.ts";

const bin = (x: number) => new Float32Array(480).fill(x);
function feed(d: { add(x: Float32Array): void }, n: number, v = 0) {
  for (let i = 0; i < n; i++) d.add(bin(v));
}
function capture(check: boolean) {
  const packets: Float32Array[] = [], events: string[] = [];
  const d = createTurnDetector({
    waitingForReply: () => check,
    start() { events.push("start"); },
    send(x) { packets.push(x); },
    end(limit) { events.push(limit ? "limit" : "end"); },
  });
  feed(d, 15);
  return { d, packets, events };
}

const a = capture(false), b = capture(true);
for (const { d } of [a, b]) {
  feed(d, 2, 0.25);
  feed(d, 1, 0.01);
}
assert(a.d.recording && !b.d.recording);
for (const { d, events } of [a, b]) {
  feed(d, 3, 0.01);
  assert(d.recording);
  feed(d, 23);
  assert(d.recording);
  feed(d, 1);
  assert.deepEqual(events, ["start", "end"]);
}
assert.deepEqual(a.packets, b.packets);
assert.equal(b.packets[3]![0], 0.25);

const { d, events } = capture(true);
feed(d, 2, 0.25);
feed(d, 2, 0.01);
feed(d, 1);
assert.deepEqual(events, []);
feed(d, 3, 0.1);
assert(d.recording);
d.submit();
d.submit();
assert.deepEqual(events, ["start", "end"]);
feed(d, maxRecordingSamples / 480 + 50, 0.1);
assert(d.waitingForQuiet);
feed(d, 23);
assert(d.waitingForQuiet);
feed(d, 1);
assert(!d.waitingForQuiet);
assert.deepEqual(events, ["start", "end", "start", "limit"]);
assert.throws(() => d.add(bin(NaN)));
assert.throws(() => d.add(new Float32Array(128)));

function deferred<T>() {
  let resolve!: (x: T) => void;
  const promise = new Promise<T>(r => { resolve = r; });
  return { promise, resolve };
}
const started = deferred<void>(), drained = deferred<void>(), next = deferred<void>();
const answers: ReturnType<typeof deferred<Reply>>[] = [];
const played: number[] = [], completed: string[] = [], cancelled: number[] = [], sent: number[][] = [];
const emitters: ((frames: Float32Array[]) => void)[] = [];
const call = createHandsFree({
  begin(emit) {
    const i = sent.length, result = deferred<Reply>();
    sent.push([]);
    answers.push(result);
    emitters.push(emit);
    return {
      push(x) { sent[i]!.push(x[0]!); },
      submit() {
        (i === 0 ? started : next).resolve();
        return result.promise;
      },
      async cancel() {
        cancelled.push(i);
        if (i === 0) await drained.promise;
      },
    };
  },
}, {
  stopPlayback() { played.push(-1); },
  play() { played.push(sent.length); },
  complete(r) { completed.push(r.kind); },
  error: assert.fail,
});
function question(v: number) {
  feed(call, 4, v);
  call.submit();
}
question(0.25);
await started.promise;
question(0.5);
question(0.75);
assert.deepEqual(cancelled, [0]);
emitters[0]!([new Float32Array(1920)]);
answers[0]!.resolve({ kind: "cancelled" });
await Promise.resolve();
assert.equal(sent.length, 1);
assert.deepEqual(completed, []);
drained.resolve();
await next.promise;
assert.deepEqual(sent, [[0, 0, 0, 0.25], [0, 0, 0, 0.75]]);
emitters[1]!([new Float32Array(1920)]);
assert.deepEqual(played, [-1, -1, -1, 2]);
await call.close();
answers[1]!.resolve({ kind: "cancelled" });
emitters[1]!([new Float32Array(1920)]);
question(1);
await call.close();
assert.deepEqual(played, [-1, -1, -1, 2, -1]);
assert.deepEqual(completed, []);
assert.deepEqual(cancelled, [0, 1]);
console.log("Capture, interruption, replacement and close passed.");
