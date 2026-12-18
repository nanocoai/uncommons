// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
// Run with bun test-caller-moments.ts
import assert from "node:assert/strict";
import { createCallerMomentStream } from "./caller-moments.ts";

const pcm = new Float32Array(1920);
const logits = new Float32Array(200058);
function setup(early: boolean, width = 3328) {
	const seen: Float32Array[] = [];
	const previous: number[] = [];
	let pos = 0, resets = 0, decoded = 0;
	let caller: Float32Array, state: Float32Array;
	const stream = createCallerMomentStream({
		project(frame, text, codes) {
			assert.equal(frame, caller);
			assert.equal(text, null);
			previous.push(codes[0]!);
			return new Float32Array(2304).fill(3);
		},
		turn(frame, hidden) {
			assert.equal(frame, caller);
			assert.equal(hidden, state);
			return { blank: 1, yield: 0 };
		},
		reset() { resets++; },
	}, {
		async encode(x) {
			caller = new Float32Array(1024).fill(1e5);
			caller.set(x.subarray(0, 512));
			return caller;
		},
		async decode() { decoded++; return pcm; },
		reset() {}, resetDecoder() {},
	}, {
		reset() { pos = 0; },
		get currentPosition() { return pos; },
		async forwardToken(input, options) {
			assert.equal(input.length, 2304);
			assert.ok(input.every(x => x === 3));
			state = new Float32Array(2304).fill(++pos);
			if (early) options.onFinalTap!(state);
			return { tokenId: -1, logits, taps: new Map([[48, state]]) };
		},
	}, {
		hidden: width,
		decodeRow(x, scores) {
			seen.push(x.slice());
			if (scores) scores[0] = 7;
			return new Uint32Array(8).fill(pos);
		},
	}, async () => { throw new Error("Unexpected embedding"); });
	return { stream, seen, previous, counts: () => [resets, decoded] };
}

assert.throws(() => setup(true, 2304), /3328/);
for (const early of [false, true]) {
	const { stream, seen, previous, counts } = setup(early);
	// Two calls. Trigger a yield halfway through each first window and
	// check that the next step still has its caller history but no audio feedback.
	for (let pass = 0; pass < 2; pass++) {
		if (pass) stream.reset();
		for (let t = 0; t < 29; t++) {
			const x = new Float32Array(1920);
			for (let i = 0; i < 512; i++) x[i] = t + 1 + (i - 255) * 2;
			const scores = new Float32Array(8 * 2048);
			const reply = await stream.step(x, t === 6 ? 0.5 : undefined, scores);
			assert.equal(reply.yielded, t === 6);
			assert.equal(reply.row, t);
			assert.equal(scores[0], 7);
			assert.equal(previous.at(-1), t === 7 ? 0 : t);
			const a = seen.at(-1)!;
			assert.equal(a.length, 3328);
			assert.ok(a.subarray(0, 2304).every(v => v === t + 1));
			for (let i = 0; i < 512; i++) {
				const w = Array.from({ length: 13 }, (_, k) => t < k ? 0 : x[i]! - k);
				const mean = w.reduce((n, v) => n + v, 0) / 13;
				const dev = Math.sqrt(w.reduce((n, v) => n + (v - mean) ** 2, 0) / 13);
				assert.equal(a[2304 + i], Math.fround(mean));
				assert.equal(a[2816 + i], Math.fround(dev));
			}
			if (pass) assert.deepEqual(a, seen[t]);
		}
	}
	assert.equal(seen.length, 58);
	assert.deepEqual(counts(), [2, 56]);
}
console.log("Caller moments matched every channel across reset, yield, early and normal depth.");
