// SPDX-License-Identifier: MIT
// Run with bun. Exercise the public turn loop with a real checkpoint cursor.
import assert from "node:assert/strict";
import { createV7IqVoice, V7_CHAT_SWITCH } from "./v7-iq-stream.ts";

const pcm24k = new Float32Array(1920);
const start = [21, 22, 23];
const answer = [...V7_CHAT_SWITCH, 52];
const tail = [200010, 200006, 200000, 200004];
const rows = (n: number) => Array.from({ length: n }, (_, i) => i + 1);
const sink = { maxNewTokens: 1, onAudioBlock() {} };

function fixture(size = 16, maxGlobalPositions = 2048) {
	const trace: number[] = [], checkpoints = new Set<number>();
	const batches: number[] = [], singles: number[] = [];
	const backing = new Float32Array(1 + 64 * 2304);
	let count = 1, edit = false, opens = 0;
	let effect = (_signal?: AbortSignal) => {};
	const voice = createV7IqVoice({
		retainCallHistory: true, openingTokens: start,
		async restoreOpening() {
			trace.splice(0, trace.length, ...start);
			opens++;
		},
		engine: {
			get currentPosition() { return trace.length; },
			maxGlobalPositions,
			reset() { assert.fail("shared opening"); },
			audioBatch: {
				rows: size,
				async forward(x, signal) {
					assert.equal(x.length, size * 2304);
					assert.equal(x.byteOffset, 4 + (x[0]! - 1) * 2304 * 4);
					batches.push(x[0]!);
					for (let i = 0; i < size; i++) trace.push(x[i * 2304]!);
					effect(signal);
				},
			},
			async forwardToken(x) {
				if (typeof x !== "number") singles.push(x[0]!);
				trace.push(typeof x === "number" ? x : x[0]!);
				return { nextToken: x === 52 ? 200010 : 52 };
			},
			captureState() {
				const position = trace.length;
				checkpoints.add(position);
				return { position, valid: true, ready: Promise.resolve(), destroy() { checkpoints.delete(position); } };
			},
			restoreState(s) {
				assert.ok(checkpoints.has(s.position) && s.position <= trace.length);
				trace.length = s.position;
			},
		},
		listener: {
			async encodeMoonshine() { throw Error("unused"); },
			async projectManifold() { throw Error("unused"); },
			async encodeAudioToLatents() {
				const latents = backing.subarray(1, 1 + count * 2304);
				latents.fill(0);
				for (let i = 0; i < count; i++) latents[i * 2304] = i + 1;
				if (edit) latents[2303] = -0;
				return { t80: count, latents, encMs: 1, totalMs: 1 };
			},
			dispose() {},
		},
		speakerCore: {
			reset() {},
			async advance() { return { row: 0, words: 0, gpu: 1, prediction: new Uint32Array(8) }; },
		},
		codec: { resetDecoder() {}, async decode() { return new Float32Array(1920); } },
		tokenizer: { vocabSize: 200058, decode() { return "yes"; } },
	});
	return {
		voice, trace, batches, singles, checkpoints,
		get opens() { return opens; },
		set(n: number, revised = false) { count = n; edit = revised; },
		onBatch(f: typeof effect) { effect = f; },
	};
}

for (const size of [0, NaN, -1, 1.5, Infinity]) assert.throws(() => fixture(size), /batch size/);

for (const n of [1, 15, 16, 17, 31, 32, 33, 63, 64]) {
	const c = fixture();
	c.set(n);
	await c.voice.runTurn(pcm24k, sink);
	assert.deepEqual(c.trace, [...start, ...rows(n), ...answer]);
	assert.deepEqual(c.singles, rows(n).slice(n - n % 16));
	assert.equal(c.batches.length, Math.floor(n / 16));
	c.voice.dispose();
}

for (const mode of ["extend", "edit", "shorten", "cursor"]) {
	const c = fixture();
	const earlier = await c.voice.runTurn(pcm24k, sink);
	assert.ok(await c.voice.confirmPlayback(earlier.playbackId!));
	const heard = [...start, 1, ...answer, ...tail];
	const n = mode === "shorten" ? 13 : 35;
	let read = 0;
	await c.voice.runTurn(async () => {
		read++;
		if (read === 1) c.set(18);
		if (read === 2) {
			assert.deepEqual(c.trace, heard);
			c.set(34);
		}
		if (read === 3) {
			assert.deepEqual(c.trace, [...heard, ...rows(16)]);
			if (mode === "cursor") c.trace.pop();
			c.set(n, mode === "edit");
		}
		return { pcm24k, final: read === 3 };
	}, sink);
	assert.equal(c.opens, 1);
	assert.deepEqual(c.batches, mode === "extend" ? [1, 17] : n < 16 ? [1] : [1, 1, 17]);
	assert.deepEqual(c.trace, [...heard, ...rows(n), ...answer]);
	c.voice.dispose();
	assert.equal(c.checkpoints.size, 0);
}

for (const mode of ["abort", "dispose", "reject", "short"]) {
	const c = fixture(), ac = new AbortController();
	c.set(40);
	c.onBatch(signal => {
		assert.equal(signal, ac.signal);
		if (mode === "abort") ac.abort();
		if (mode === "dispose") c.voice.dispose();
		if (mode === "reject") throw Error("GPU failed");
		if (mode === "short") c.trace.pop();
	});
	await assert.rejects(c.voice.runTurn(pcm24k, { ...sink, signal: ac.signal }),
		mode === "reject" ? /GPU failed/ : mode === "short" ? /Incomplete voice batch/ : { name: "AbortError" });
	assert.deepEqual(c.batches, [1]);
	assert.equal(c.singles.length, 0);
	assert.equal(c.trace.length, start.length + (mode === "short" ? 15 : 16));
	if (mode !== "dispose") {
		c.onBatch(() => {});
		c.set(17);
		await c.voice.runTurn(pcm24k, sink);
		assert.deepEqual(c.trace, [...start, ...rows(17), ...answer]);
	}
	c.voice.dispose();
}

{
	const c = fixture(16, 32);
	c.set(35);
	await assert.rejects(c.voice.runTurn(pcm24k, sink), /memory is full/);
	assert.equal(c.batches.length, 0);
	c.voice.dispose();
}
console.log("test-v7-audio-batch: ALL ASSERTIONS PASSED");
