// SPDX-License-Identifier: MIT
// bun test-latent-reply.ts
import assert from "node:assert/strict";
import { createLatentReply } from "./latent-reply.ts";
import { createV7IqVoice, V7_CHAT_SWITCH, type V7AudioBlockEvent } from "./v7-iq-stream.ts";

const packet = () => new Float32Array(1920).fill(0.25);
const state = (x: number) => new Float32Array(2304).fill(x);
const stop = 200010;

// The switch consumes 200004 and predicts 12. Only the taps *after* consuming
// 12 and 34 belong to the answer, even when the storage is reused immediately.
for (const combined of [false, true]) {
	let pos = 0, first = 12, opens = 0, fault = false;
	const scratch = new Float32Array(2306);
	const rows: Float32Array[] = [];
	const blocks: V7AudioBlockEvent[] = [];
	const taps: number[] = [];
	function tap(id: number, cb?: (x: Float32Array) => void) {
		if (cb) {
			taps.push(id);
			scratch.fill(id);
			cb(scratch.subarray(1, 2305));
			scratch.fill(-1);
		}
	}
	const v8 = createLatentReply((emit, signal) => {
		opens++;
		return {
			async commit(h) {
				assert.equal(arguments.length, 1);
				assert.equal(signal.aborted, false);
				rows.push(h);
				if (h[0] === 12) await emit(packet(), 2);
			},
			async finish(budget) {
				assert.equal(budget, 5);
				await emit(packet(), 3);
			},
		};
	});
	const voice = createV7IqVoice({
		v8, openingTokens: [],
		listener: {
			async encodeAudioToLatents() { return { t80: 7, latents: new Float32Array(7 * 2304), totalMs: 0, encMs: 0 }; },
			async encodeMoonshine() { throw Error("unexpected encoder"); },
			async projectManifold() { throw Error("unexpected projector"); },
			dispose() {},
		},
		engine: {
			get currentPosition() { return pos; },
			reset() { pos = 0; },
			...(combined && { audioBatch: {
				rows: 16, minTailRows: 8,
				async forward() { throw Error("unexpected batch"); },
				async finish(x, suffix, opts) {
					assert.deepEqual(suffix, V7_CHAT_SWITCH);
					pos += x.length / 2304 + suffix.length;
					tap(200004, opts.onFinalTap);
					return { nextToken: first };
				},
			} }),
			async forwardToken(id, opts) {
				pos++;
				if (typeof id === "number") {
					tap(id, opts?.onFinalTap);
					if (fault && id === 12) throw Error("failed after readback");
				}
				return { nextToken: id === 12 ? 34 : id === 34 ? stop : first };
			},
		},
		tokenizer: {
			vocabSize: 200058,
			decode() { throw Error("single token text path"); },
			createStreamDecoder() {
				return { push(id) { return id === 12 ? "" : "123"; }, flush() { return "4"; } };
			},
		},
	});
	const run = () => voice.runTurn(packet(), {
		maxDrainRows: 5, onAudioBlock(ev) { blocks.push(ev); },
	}).catch(e => { v8.reset(); throw e; });
	first = stop;
	assert.equal((await run()).audioBlocks, 0);
	assert.equal(opens, 0);
	first = 12;
	fault = true;
	await assert.rejects(run(), /failed after readback/);
	assert.equal(rows.length + blocks.length, 0);
	fault = false;
	const turn = await run();
	assert.equal(turn.replyText, "1234");
	assert.equal(turn.answerComplete, true);
	assert.deepEqual(taps, [200004, 200004, 12, 200004, 12, 34]);
	assert.deepEqual(rows, [state(12), state(34)]);
	assert.notEqual(rows[0]!.buffer, rows[1]!.buffer);
	assert.deepEqual(blocks.map(x => [x.phase, x.spokenDelta, x.stepMs, x.answerComplete]), [
		["generating", "", 2, undefined], ["draining", "", 3, true],
	]);
	voice.dispose();
}

const decoder = { push: (n: number) => String(n), flush: () => "" };
let closed = false, sent = 0;
let deliver!: (x: Float32Array, ms: number) => Promise<void>;
let signal!: AbortSignal;
let release: (() => void) | undefined;
const reply = createLatentReply((emit, s) => {
	deliver = emit;
	signal = s;
	return {
		commit() {},
		async finish() { await emit(packet(), 1); },
	};
});
const open = () => reply.open(decoder, () => { throw Error("spelling"); }, () => {
	if (closed) throw Error("cancelled");
}, async () => {
	sent++;
	await new Promise<void>(resolve => { release = resolve; });
});
async function start() {
	const x = open();
	x.onFinalTap!(state(99));
	x.requireState!(0);
	await x.start();
	return x;
}

assert.throws(() => open().requireState!(0));
for (const bad of [new Float32Array(0), new Float32Array(2303), state(NaN), state(Infinity)]) {
	assert.throws(() => open().onFinalTap!(bad));
}
const missed = await start();
await assert.rejects(missed.push(12, 1));
const twice = await start();
twice.onFinalTap!(state(12));
assert.throws(() => twice.onFinalTap!(state(13)));
await assert.rejects(twice.push(12, 1));
const skipped = await start();
skipped.onFinalTap!(state(12));
await assert.rejects(skipped.push(12, 2));
const old = await start();
const stale = deliver, oldSignal = signal;
old.onFinalTap!(state(12));
await old.push(12, 1);
const next = await start();
assert.ok(oldSignal.aborted);
await assert.rejects(stale(packet(), 1));
assert.equal(signal.aborted, false);
next.onFinalTap!(state(1));
await next.push(1, 1);
await assert.rejects(deliver(state(NaN), 1));
assert.ok(signal.aborted);
const aborted = await start();
aborted.onFinalTap!(state(2));
closed = true;
await assert.rejects(aborted.push(2, 1), /cancelled/);
closed = false;
assert.equal(sent, 0);

const late = await start();
late.onFinalTap!(state(3));
await late.push(3, 1);
const draining = late.finish(1, 10);
assert.equal(sent, 1);
reply.reset();
assert.ok(signal.aborted);
release!();
await assert.rejects(draining);
await assert.rejects(deliver(packet(), 1));
assert.equal(sent, 1);
console.log("latent reply passed both switch paths, owned states, UI separation, cancellation and stale delivery");
