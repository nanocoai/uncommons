// SPDX-License-Identifier: MIT
// bun sagas/live-voice/codec/test-grouped-stream.ts
import { createGroupedStream } from "./grouped-stream.ts";

function check(ok: unknown, what: string) {
	if (!ok) throw new Error(what);
}
async function fails(run: () => unknown, part: string) {
	try { await run(); } catch (error) {
		check(error instanceof Error && error.message.includes(part), "Unexpected " + String(error));
		return;
	}
	throw new Error("Expected " + part);
}

const H = 2304, T = 1920;
function frame(row: number, delay?: number) {
	const endSample = (row + 1) * T, pcm = new Float32Array(T);
	if (!row) pcm.fill(0.01, 960, 1440);
	return { row, pcm, endSample, played: delay === undefined ? undefined : { row: row - 11, endSample: endSample + delay } };
}
function fixture() {
	let position = 0, encoded = 0, generated = 0, decoded = 0, turns = 0;
	let fault = "";
	const heard: number[] = [], sent: number[] = [];
	const emit = (row: number, pcm: Float32Array) => {
		check(row === sent.length && row === decoded - 1 && pcm.length === T, "output order");
		if (fault === "sink" && row === 2) throw new Error("sink");
		sent.push(row);
		pcm.fill(0); // The caller owns the packet now.
	};
	const stream = createGroupedStream({
		reset() { turns = heard.length = 0; },
		project(frame, text, codes, include) {
			check(frame[0] === heard.length, "feature row");
			check(frame[0]! < 4 ? text === null : text?.[0] === 3, "previous text");
			heard.push(include ? codes[0]! : -1);
			return new Float32Array(H).fill(frame[0]!);
		},
		turn(f, h) {
			check(f[0] === turns && h[0] === (turns >> 2) + 1, "turn state");
			turns++;
			return { blank: 0, yield: -1 };
		},
	}, {
		reset() { encoded = decoded = sent.length = 0; },
		async encode() {
			if (fault === "encode") throw new Error("encode");
			return new Float32Array(1024).fill(encoded++);
		},
		async decode(codes) {
			if (fault === "decode" && decoded === 1) throw new Error("decode");
			check(codes[0] === ++decoded, "code order");
			return new Float32Array(T).fill(decoded === 2 ? 0 : 0.1);
		},
	}, {
		reset() {
			if (fault === "reset") throw new Error("reset");
			position = generated = 0;
		},
		get currentPosition() { return position; },
		async forwardToken(x, opts) {
			check(x.every(v => v === 4 * position + 1.5), "mean input");
			const h = new Float32Array(H).fill(++position);
			const logits = new Float32Array(200058).fill(-Infinity);
			logits[3] = 1;
			if (fault === "score") logits[8] = NaN;
			if (fault !== "absent") opts.onFinalTap(h);
			if (fault === "duplicate") opts.onFinalTap(h);
			await Promise.resolve();
			check(!decoded || decoded === (position - 1) * 4, "published a preview");
			if (fault === "tap") h[0] = 999;
			if (fault === "forward") throw new Error("forward");
			return { tokenId: -1, nextToken: 3, taps: new Map([[48, h]]), logits };
		},
	}, {
		hidden: 4692,
		decodeRow(x) {
			const phase = generated % 4;
			check(x[H + phase] === 64 && x.slice(H, H + 4).filter(Boolean).length === 1, "phase");
			check(x[H + 4] === position - Math.min(position - 1, 3) / 2, "rolling mean");
			const loud = x.slice(2 * H + 4, 2 * H + 20);
			check(generated < 16 ? loud[15 - generated] === 64 : !loud.some(Boolean), "activity");
			check(x[2 * H + 20] === generated * 8, "generated acoustic history");
			return new Uint32Array(8).fill(++generated);
		},
		copyBookEmbedding(k, x) { x.fill(k); },
	}, async id => {
		if (fault === "embed") throw new Error("embed");
		return new Float32Array(H).fill(id);
	});
	return { stream, emit, heard, sent, fail(reason: string) { fault = reason; } };
}

const f = fixture();
const run = (row: number, delay?: number) => f.stream.step(frame(row, delay), f.emit);
await fails(() => run(1), "Discontinuous");
await fails(() => run(0, -2), "receipt");
await fails(() => f.stream.step({ ...frame(0), pcm: new Float32Array(T).fill(NaN) }, f.emit), "finite");
const first = run(0);
await fails(() => run(0), "busy");
check(!(await first).group && !f.sent.length, "premature advance");
await fails(() => f.stream.step({ ...frame(1), endSample: 9999 }, f.emit), "Discontinuous");
for (let i = 1; i < 24; i++) {
	if (i === 11) {
		await fails(() => f.stream.step({ ...frame(i), played: { row: 1, endSample: 9 * T } }, f.emit), "receipt");
		await fails(() => run(i, -9 * T), "receipt");
	}
	// First output eligible. Then quiet, simultaneous, late, missing and timely.
	const { group, feedback } = await run(i, i === 11 || i === 12 || i === 16 ? -1 : i === 13 ? 0 : i === 14 ? 1 : undefined);
	check(feedback === (i === 11 ? 0 : i === 16 ? 5 : -1), "heard row");
	check(f.heard[i] === (feedback < 0 ? -1 : feedback + 1), "heard code");
	if (i % 4 === 3) check(group?.token === 3 && group.lse === 1 && group.turns.length === 4, "group");
	else check(!group, "early group");
	check(f.sent.length === (i + 1) - (i + 1) % 4, "publish count");
}
f.stream.reset();
await run(0); await run(1);
f.stream.reset();
for (let i = 0; i < 4; i++) await run(i);
check(f.sent.length === 4, "reset partial group");

for (const [fault, part, count] of [
	["encode", "encode", 0], ["duplicate", "Duplicate", 0], ["absent", "Incomplete", 0], ["score", "vocabulary", 0],
	["tap", "Inconsistent", 0], ["forward", "forward", 0], ["decode", "decode", 1], ["sink", "sink", 2], ["embed", "embed", 4],
] as const) {
	const g = fixture();
	for (let i = 0; i < 3; i++) await g.stream.step(frame(i), g.emit);
	g.fail(fault);
	await fails(() => g.stream.step(frame(3), g.emit), part);
	check(g.sent.length === count, "unexpected output for " + fault);
	await fails(() => g.stream.step(frame(4), g.emit), "needs a reset");
	g.fail("reset");
	await fails(g.stream.reset, "reset");
	await fails(() => g.stream.step(frame(0), g.emit), "needs a reset");
	g.fail("");
	g.stream.reset();
	for (let i = 0; i < 4; i++) await g.stream.step(frame(i), g.emit);
	check(g.sent.length === 4, "recovery");
}
console.log("Grouped stream checks passed");
