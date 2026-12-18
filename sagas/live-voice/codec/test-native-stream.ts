// SPDX-License-Identifier: MIT
// bun sagas/live-voice/codec/test-native-stream.ts
import { createNativeStream } from "./native-rows.ts";

function check(ok: unknown, message: string) {
	if (!ok) throw new Error(message);
}
async function fails(run: () => unknown, part: string) {
	try { await run(); } catch (e) {
		check(e instanceof Error && e.message.includes(part), "Unexpected error " + String(e));
		return;
	}
	throw new Error("Expected " + part);
}
function pending<T>() {
	let resolve!: (value: T) => void, reject!: (error: Error) => void;
	const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
	return { promise, resolve, reject };
}
const pcm = new Float32Array(1920), hidden = new Float32Array(2304);
const word = hidden.slice(), sound = pcm.slice(), codes = new Uint32Array(8).fill(9);
const logits = Float32Array.from({ length: 200058 }, (_, i) => Math.sin(i));
logits[13] = logits[23] = 5;
let mass = 0;
for (const v of logits) mass += Math.exp(v - 5);
const expected = Math.log(mass) + 5;

function fixture(syncError = false,
	before?: (tap: (x: Float32Array) => void) => Promise<void>,
	decodeRow: (x: Float32Array, logits?: Float32Array) => Uint32Array = () => codes,
) {
	let blank = 2, reads = 0, decodes = 0, cleared = 0, position = 0;
	const inputs: [Float32Array | null, Uint32Array][] = [];
	const lookup = pending<Float32Array>(), audio = pending<Float32Array>();
	const stream = createNativeStream({
		project(_frame, token, prev) { inputs.push([token, prev.slice()]); return hidden; },
		turn: () => ({ blank, yield: 0 }), reset() {},
	}, {
		encode: async () => new Float32Array(1024),
		decode() { decodes++; return audio.promise; },
		reset() {}, resetDecoder() { cleared++; },
	}, {
		reset() { position = 0; }, get currentPosition() { return position; },
		async forwardToken(_input, opts) {
			if (before) await before(opts.onFinalTap!);
			position++;
			return { tokenId: -1, logits, taps: new Map([[48, hidden]]) };
		},
	}, { decodeRow }, id => {
		check(id === 13, "Top token must be the first maximum");
		reads++;
		if (syncError) throw new Error("sync embed");
		return lookup.promise;
	});
	return { stream, lookup, audio, inputs, blank: () => { blank = 6; }, counts: () => [reads, decodes, cleared].join() };
}

// Run pending microtasks without relying on the relative speed of audio and lookup.
const flush = () => new Promise<void>(done => setTimeout(done, 0));

for (const first of ["decode", "embed"]) {
	const { stream, lookup, audio, counts } = fixture();
	const work = stream.step(pcm);
	await flush();
	check(counts() === "1,1,0", "The lookup should start before decoding finishes");
	if (first === "decode") audio.reject(new Error("decode"));
	else lookup.reject(new Error("embed"));
	await flush();
	await fails(() => stream.reset(), "during a frame");
	await fails(() => stream.step(pcm), "busy");
	if (first === "decode") lookup.resolve(word);
	else audio.resolve(sound);
	await fails(() => work, first);
	await fails(() => stream.step(pcm), "needs a reset");
	stream.reset();
	const next = await stream.step(pcm, 0);
	check(next.row === 0 && next.yielded && counts() === "1,1,1", "Reset after rejection");
}
{
	const { stream, audio } = fixture(true);
	const work = stream.step(pcm);
	await flush();
	await fails(() => stream.reset(), "during a frame");
	audio.reject(new Error("decoder failed too"));
	await fails(() => work, "decoder failed too");
	stream.reset();
}
{
	const { stream, lookup, audio, inputs, blank, counts } = fixture();
	const work = stream.step(pcm);
	await flush();
	lookup.resolve(word);
	await flush();
	await fails(() => stream.reset(), "during a frame");
	audio.resolve(sound);
	const first = await work;
	check(first.audio === sound && first.token === 13 && first.trace.lse === expected, "Scores or audio changed");
	blank();
	check((await stream.step(pcm)).token === -1, "Expected blank");
	check(inputs[1]![0] === word && inputs[1]![1].every(x => x === 9), "Missing feedback");
	const yielded = await stream.step(pcm, 0.5);
	check(inputs[2]![0] === null && yielded.yielded && yielded.audio.every(x => x === 0), "Yield after blank");
	await stream.step(pcm);
	check(inputs[3]![0] === null && inputs[3]![1].every(x => x === 0), "Yield retained feedback");
	check(counts() === "1,3,1", "Unexpected blank or yield I/O");
	stream.reset();
	const original = logits[1]!;
	logits[1] = NaN;
	await fails(() => stream.step(pcm), "vocabulary");
	check(counts() === "1,3,1", "Invalid scores started I/O");
	logits[1] = original;
}
// The callback may run before the vocabulary is ready. Until then neither
// audio, lookup nor optional parity scores can escape. Older engines omit it.
for (const mode of ["success", "reject", "different", "twice", "depth", "invalid"]) {
	const release = pending<void>();
	let calls = 0, stepped = false;
	const scores = new Float32Array(8 * 2048);
	const { stream, audio, lookup, counts } = fixture(false, async tap => {
		tap(mode === "different" ? hidden.slice().fill(-0) : hidden.slice());
		if (mode === "twice") tap(hidden.slice());
		await release.promise;
		if (mode === "reject") throw new Error("projection failed");
	}, (state, out) => {
		calls++;
		check(!stepped && state !== hidden, "Expected early depth");
		if (mode === "depth") throw new Error("depth failed");
		out?.fill(3);
		return codes;
	});
	const work = stream.step(pcm, undefined, scores);
	const failure = mode === "success" ? null : fails(() => work, {
		reject: "projection", different: "Inconsistent", twice: "Duplicate", depth: "depth failed", invalid: "vocabulary",
	}[mode]!);
	await flush();
	check(calls === 1 && counts() === "0,0,0" && scores[0] === 0, "Early result leaked");
	stepped = true;
	if (mode === "invalid") logits[0] = NaN;
	release.resolve();
	if (failure) {
		await failure;
		check(counts() === "0,0,0" && scores[0] === 0, "Failed frame started I/O");
		await fails(() => stream.step(pcm), "needs a reset");
		stream.reset();
		logits[0] = 0;
	} else {
		audio.resolve(sound); lookup.resolve(word);
		const result = await work;
		check(calls === 1 && result.codes === codes && result.audio === sound, "Depth ran twice");
		check(result.trace.lse === expected && scores.every(x => x === 3), "Lost parity scores");
	}
}
console.log("Native stream checks passed");
