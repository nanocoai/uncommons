// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors

const hot = 10 ** -4.5; // mean square at -45 dBFS
const entry = 1e-6; // -60 dBFS, preserve quieter onsets on re-entry

function energy(pcm: Float32Array) {
  if (!(pcm instanceof Float32Array) || pcm.length !== 1920)
    throw new RangeError("Expected an 80 ms mono packet at 24 kHz");
  const bins: number[] = [];
  for (let i = 0; i < pcm.length; i += 480) {
    let sum = 0;
    for (let j = i; j < i + 480; j++) sum += pcm[j]! * pcm[j]!;
    if (!Number.isFinite(sum)) throw new RangeError("Invalid voice samples");
    bins.push(sum / 480);
  }
  return bins;
}

/**
 * Experimental, for short independent requests on a quiet line. Forgets
 * history. A long pause can cut an answer off, noise can trigger a reset
 * and a caller who resumes too soon can be missed. No echo protection.
 *
 * Own one clock per call in the worker. Replace it on call reset or error.
 * Advance the model even while muted. Keep the normal yield flush in the
 * audio graph. For a stream made with createNativeStream and its rows:
 *
 *   const { row, restart, eligible } = clock.begin(pcm);
 *   if (restart) stream.reset();
 *   const r = await stream.step(pcm, eligible ? threshold : undefined);
 *   const { audio, resetTurn } = clock.end(r.audio, r.yielded);
 *   if (resetTurn) rows.reset();
 *   return { row, audio, yielded: r.yielded };
 *
 * Omitting the threshold disables interruption. Independent resets and
 * muting still apply. Use the plain stream for continuous conversation.
 */
export function nativeRequestClock() {
  let row = 0, pending: number[] | undefined;
  let speaking = false, previous = false, speakerQuiet = 0;
  let answered = false, held = false, quiet = 0, waiting = false;

  return {
    begin(pcm: Float32Array) {
      if (pending) throw new Error("Previous packet still in flight");
      pending = energy(pcm);
      const restart = waiting && pending.some(x => x > entry);
      if (restart) {
        waiting = held = answered = speaking = previous = false;
        quiet = speakerQuiet = 0;
      }
      return { row, restart, eligible: speaking && !waiting, waiting };
    },
    end(reply: Float32Array, yielded: boolean) {
      if (!pending) throw new Error("Missing caller packet");
      if (yielded && (!speaking || waiting)) throw new Error("Unexpected yield");
      const output = energy(reply);
      const caller = pending;
      pending = undefined;
      row++;
      if (yielded) held = answered = true;
      let resetTurn = false;
      // Once both sides rest, ignore model output until the next caller.
      for (let i = 0; !waiting && i < output.length; i++) {
        const active = !held && output[i]! > hot;
        if (active && previous && !speaking) resetTurn = speaking = answered = true;
        previous = active;
        speakerQuiet = active ? 0 : speakerQuiet + 20;
        if (held || speakerQuiet >= 400) speaking = false;
        quiet = answered && !active && caller[i]! <= hot ? quiet + 20 : 0;
      }
      const muted = held || waiting;
      if (quiet >= 400) waiting = true;
      return { audio: muted ? new Float32Array(1920) : reply, muted, resetTurn };
    }
  };
}
