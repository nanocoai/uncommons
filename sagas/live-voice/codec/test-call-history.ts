// SPDX-License-Identifier: MIT
// Run with bun. The ordinary V7 turn loop drives a checkpointable token trace.
import assert from "node:assert/strict";
import { createV7IqVoice, V7_CHAT_SWITCH } from "./v7-iq-stream.ts";

const sink = { maxNewTokens: 1, onAudioBlock() {} };
const pcm = new Float32Array(1920);
const start = [21, 22, 23];
const marker = [200010, 200006, 200000, 200004];
const turn = [1, 1, 1, 1, ...V7_CHAT_SWITCH, 52];
const heard = [...start, ...turn, ...marker];

async function boot(maxGlobalPositions = 2048, retainCallHistory = true, shared = false) {
	const trace: number[] = [];
	const live = new Set<{ valid: boolean; position: number }>();
	let fail = false;
	let hook = () => {};
	let sample = 1;
	const v = createV7IqVoice({
		retainCallHistory,
		...(shared ? { restoreOpening: async () => { trace.splice(0, trace.length, ...start); } } : {}),
		openingTokens: start,
		engine: {
			get currentPosition() { return trace.length; },
			maxGlobalPositions,
			reset() { trace.length = 0; },
			async forwardToken(x) {
				trace.push(typeof x === "number" ? x : x[0]!);
				hook();
				return { nextToken: x === 52 ? 200010 : 52 };
			},
			captureState() {
				const s = {
					position: trace.length, valid: true,
					ready: fail ? Promise.reject(Error("capture failed")) : Promise.resolve(),
					destroy() {
						assert.ok(live.delete(s), "released twice");
						s.valid = false;
					},
				};
				live.add(s);
				return s;
			},
			restoreState(s) {
				assert.ok(s.valid && live.has(s) && s.position <= trace.length);
				for (const held of live) if (held.position > s.position) held.valid = false;
				trace.length = s.position;
			},
		},
		listener: {
			async encodeMoonshine() { throw Error("unused"); },
			async projectManifold() { throw Error("unused"); },
			async encodeAudioToLatents() {
				return { t80: 4, latents: new Float32Array(4 * 2304).fill(sample), encMs: 1, totalMs: 1 };
			},
			dispose() {},
		},
		speakerCore: {
			reset() {},
			async advance() { return { row: 0, words: 0, gpu: 1, prediction: new Uint32Array(8) }; },
		},
		codec: {
			resetDecoder() {},
			async decode() { return new Float32Array(1920); },
		},
		tokenizer: { vocabSize: 200058, decode() { return "test"; } },
	});
	await v.reset();
	return { v, live, trace, fail: () => { fail = true; }, sample: (n: number) => { sample = n; },
		onStep: (f: () => void) => { hook = f; } };
}

for (const shared of [false, true]) {
	const { v, trace, live, sample } = await boot(2048, false, shared);
	const base = shared ? 0 : 1;
	assert.equal((await v.runTurn(pcm, sink)).playbackId, undefined);
	v.setCallHistoryEnabled(true);
	assert.equal((await v.runTurn(pcm)).playbackId, undefined); // no output
	const a = await v.runTurn(pcm, sink);
	assert.ok(a.answerComplete && a.playbackId);
	assert.deepEqual(trace, [...start, ...turn]);
	assert.equal(await v.confirmPlayback("wrong"), false);
	const b = await v.runTurn(pcm, sink);
	assert.deepEqual(trace, [...start, ...turn]); // a never played
	assert.equal(await v.confirmPlayback(a.playbackId), false);
	assert.equal(await v.confirmPlayback(b.playbackId!), true);
	assert.equal(await v.confirmPlayback(b.playbackId!), false);
	assert.equal(live.size, base + 1);
	let n = 0;
	const c = await v.runTurn(async () => {
		sample(++n);
		return { pcm24k: pcm, final: n === 2 };
	}, sink);
	assert.deepEqual(trace, [...heard, 2, 2, 2, 2, ...turn.slice(4)]);
	await v.reset(); // Stop during c. Retain b only.
	assert.equal(await v.confirmPlayback(c.playbackId!), false);
	assert.equal(live.size, base + 1);
	sample(1);
	const d = await v.runTurn(pcm, { ...sink, maxNewTokens: 0 });
	assert.equal(d.playbackId, undefined);
	const e = await v.runTurn(pcm, sink);
	assert.deepEqual(trace, [...heard, ...turn]);
	assert.ok(await v.confirmPlayback(e.playbackId!));
	const f = await v.runTurn(pcm, sink);
	assert.deepEqual(trace, [...heard, ...turn, ...marker, ...turn]);
	assert.equal(live.size, base + 1);
	await v.clearCall();
	assert.equal(await v.confirmPlayback(f.playbackId!), false);
	assert.deepEqual(trace, start);
	assert.equal(live.size, base);
	const g = await v.runTurn(pcm, sink);
	assert.ok(await v.confirmPlayback(g.playbackId!));
	v.setCallHistoryEnabled(false);
	assert.equal(live.size, base);
	assert.equal((await v.runTurn(pcm, sink)).playbackId, undefined);
	assert.deepEqual(trace, [...start, ...turn]);
	const h = await v.runTurn(pcm, { ...sink, retainCallHistory: true });
	const disabled = await v.runTurn(pcm, { ...sink, retainCallHistory: false });
	assert.equal(disabled.playbackId, undefined);
	assert.equal(await v.confirmPlayback(h.playbackId!), false);
	v.dispose();
	v.dispose();
	assert.equal(live.size, 0);
}

{
	const { v, trace, live, onStep } = await boot(heard.length + turn.length);
	assert.ok(await v.confirmPlayback((await v.runTurn(pcm, sink)).playbackId!));
	const abort = new AbortController();
	onStep(() => abort.abort());
	await assert.rejects(v.runTurn(pcm, { ...sink, signal: abort.signal }), { name: "AbortError" });
	const last = await v.runTurn(pcm, sink);
	assert.deepEqual(trace, [...heard, ...turn]);
	assert.ok(await v.confirmPlayback(last.playbackId!));
	await assert.rejects(v.runTurn(pcm, sink), RangeError);
	await v.clearCall();
	await v.runTurn(pcm, sink);
	assert.deepEqual(trace, [...start, ...turn]);
	v.dispose();
	assert.equal(live.size, 0);
}

{
	const { v, live, trace, fail } = await boot();
	assert.ok(await v.confirmPlayback((await v.runTurn(pcm, sink)).playbackId!));
	const a = await v.runTurn(pcm, sink);
	fail();
	await assert.rejects(v.confirmPlayback(a.playbackId!), /capture failed/);
	assert.equal(live.size, 2);
	assert.equal(await v.confirmPlayback(a.playbackId!), false);
	await v.runTurn(pcm, sink);
	assert.deepEqual(trace, [...heard, ...turn]);
	v.dispose();
	assert.equal(live.size, 0);
}

{
	const { v, live } = await boot();
	const a = await v.runTurn(pcm, sink);
	const confirm = v.confirmPlayback(a.playbackId!);
	assert.equal(await v.confirmPlayback(a.playbackId!), false);
	assert.ok(await confirm);
	const b = await v.runTurn(pcm, sink);
	const pending = v.confirmPlayback(b.playbackId!);
	v.dispose();
	assert.equal(await pending, false);
	assert.equal(live.size, 0);
}

{
	const { v, trace, live } = await boot();
	const { v: other } = await boot();
	const a = await v.runTurn(pcm, sink);
	const b = await other.runTurn(pcm, sink);
	assert.notEqual(a.playbackId, b.playbackId);
	assert.equal(await v.confirmPlayback(b.playbackId!), false);
	trace.push(0); // A different user of the engine moved the cursor.
	assert.equal(await v.confirmPlayback(a.playbackId!), false);
	assert.equal(live.size, 1);
	v.dispose();
	other.dispose();
}

{
	const { v, trace, live } = await boot();
	const replay = { ...sink, evaluationMode: "independent" as const, retainCallHistory: false };
	assert.equal((await v.runTurn(pcm, replay)).playbackId, undefined);
	assert.deepEqual(trace, [...start, ...turn]);
	const answer = await v.runTurn(pcm, sink);
	await assert.rejects(v.runTurn(pcm, replay), /independent replay/);
	assert.ok(await v.confirmPlayback(answer.playbackId!));
	await v.reset();
	await assert.rejects(v.runTurn(pcm, replay), /independent replay/);
	await v.runTurn(pcm, sink);
	assert.deepEqual(trace, [...heard, ...turn]);
	await v.clearCall();
	assert.equal((await v.runTurn(pcm, { ...replay, retainCallHistory: true })).playbackId, undefined);
	assert.ok((await v.runTurn(pcm, sink)).playbackId);
	assert.deepEqual(trace, [...start, ...turn]);
	v.dispose();
	assert.equal(live.size, 0);
}

console.log("test-call-history: ALL ASSERTIONS PASSED");
