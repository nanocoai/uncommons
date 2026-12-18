// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors

import { strict as assert } from "node:assert";
import { nativeRequestClock } from "./native-requests.ts";

const silent = new Float32Array(1920);
const voice = new Float32Array(1920).fill(0.1);
const weak = new Float32Array(1920).fill(0.002);
const faint = new Float32Array(1920).fill(0.0005);
const first = voice.slice().fill(0, 480);
const last = voice.slice().fill(0, 0, 1440);

function call() {
  const clock = nativeRequestClock();
  let count = 0;
  return (caller = silent, reply = silent, yielded = false) => {
    const start = clock.begin(caller);
    assert.equal(start.row, count++);
    const result = clock.end(reply, yielded);
    if (result.muted) assert.deepEqual(result.audio, silent);
    else assert.equal(result.audio, reply);
    return { ...start, ...result };
  };
}

// Neither silence before an answer nor one isolated click closes a request.
{
  const step = call();
  for (let i = 0; i < 10; i++) assert(!step().waiting);
  assert(!step(voice, first).resetTurn);
  for (let i = 0; i < 6; i++) assert(!step().waiting);
  assert(!step(silent, last).resetTurn);
  const onset = step(silent, first);
  assert(!onset.eligible && onset.resetTurn);
  assert(step(silent, voice).eligible);
  assert(!step(silent, voice).resetTurn);
  // The caller is still active. Only speaker eligibility expires.
  for (let i = 0; i < 5; i++) assert(step(voice).eligible);
  const again = step(voice, voice);
  assert(!again.eligible && !again.waiting && again.resetTurn);
  for (let i = 0; i < 4; i++) assert(!step().waiting);
  assert(!step(last).restart);
  for (let i = 0; i < 5; i++) assert(!step().muted);
  const hidden = step(faint, voice);
  assert(hidden.waiting && hidden.muted && !hidden.resetTurn && !hidden.eligible);
  assert(!step(silent, voice).eligible);
  const next = step(weak, first);
  assert(next.restart && !next.eligible && !next.muted && !next.waiting);
  assert(!step(voice).restart);
}

// The stopping packet and later decoder leakage are silent. An early caller
// delays the reset. The very first packet after joint quiet enters intact.
{
  const step = call();
  step(voice);
  step(silent, voice);
  const cut = step(voice, voice, true);
  assert(cut.eligible && cut.muted && !cut.resetTurn);
  for (let i = 0; i < 4; i++) assert(step(silent, voice).muted);
  const early = step(last, voice);
  assert(!early.eligible && early.muted && !early.restart);
  for (let i = 0; i < 5; i++) assert(step(silent, voice).muted);
  const next = step(last, voice);
  assert(next.restart && !next.muted && next.resetTurn);
  assert(step().eligible);
  assert(voice.every(x => x > 0));
}

{
  const clock = nativeRequestClock();
  assert.throws(() => clock.end(silent, false));
  for (const bad of [new Float32Array(1919), voice.slice().fill(NaN), voice.slice().fill(Infinity)]) {
    assert.throws(() => clock.begin(bad));
  }
  clock.begin(silent);
  assert.throws(() => clock.begin(voice));
  assert.throws(() => clock.end(silent, true));
  assert.throws(() => clock.end(voice.subarray(1), false));
  assert.throws(() => clock.end(silent.slice().fill(-Infinity), false));
}

console.log("Independent native request clock passed");
