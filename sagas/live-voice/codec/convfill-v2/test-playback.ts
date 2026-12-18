// SPDX-License-Identifier: MIT
// Worker half uses a dedicated V8 reply object with a fixed seed. Pass the
// resulting PCM to the page half, which tests the actual Web Audio graph.
import { createBridgeTurn, type ConvFillRead, type createConvFillBridgeV2 } from "./index.ts";
import { readPart } from "./weights.ts";
import { speakBridge } from "./speak.ts";
import { spellIntegerForTalker, type V7ReplySpeakerLike } from "../v7-iq-stream.ts";

function check(v: unknown, name: string): asserts v {
	if (!v) throw new Error(name);
}

export async function testBridgeSpeech(
	model: Awaited<ReturnType<typeof createConvFillBridgeV2>>,
	read: ConvFillRead,
	voice: V7ReplySpeakerLike,
) {
	const trace = await readPart(read, "convfill_v2_parity_trace.json");
	const ref = JSON.parse(new TextDecoder().decode(trace)).cases[0];
	const h = new Float32Array((await readPart(read, "convfill_v2_val0_h_f32le.bin")).buffer);
	let previous: Float32Array | undefined;
	const trials = [];
	for (const cut of ["none", "token", "block", "inflight", "none"]) {
		const queue: Float32Array[] = [];
		let stops = 0, tokens = 0, blocks = 0, firstBlockMs = 0;
		const turn = createBridgeTurn(() => {
			stops++;
			queue.length = 0;
		});
		const start = performance.now();
		const pending = turn.start(signal => speakBridge(model, voice, h, {
			signal, spell: spellIntegerForTalker, drainBudget: 96,
			onToken() {
				check(!signal.aborted, "stale token");
				tokens++;
				if (cut === "token" && tokens === 2) turn.onAnswerStart();
			},
			onBlock(pcm) {
				check(!signal.aborted, "stale audio");
				check(pcm.length === 1920 && pcm.every(Number.isFinite), "bad block");
				queue.push(pcm.slice());
				blocks++;
				if (blocks === 1) {
					firstBlockMs = performance.now() - start;
					if (cut === "block") turn.onAnswerStart();
				}
			},
		}));
		if (cut === "inflight") turn.onAnswerStart();
		if (cut === "none") {
			const result = await pending;
			check(result?.ended && result.text === ref.fp16_bridge && !stops && queue.length > 1, "bad speech");
			const pcm = new Float32Array(1920 * queue.length);
			queue.forEach((chunk, i) => pcm.set(chunk, i * 1920));
			if (previous) {
				const prior = previous;
				check(prior.length === pcm.length && pcm.every((v, i) => v === prior[i]), "V8 reset failed");
			}
			previous = pcm;
		} else {
			const aborted = await pending.then(() => false, e => e?.name === "AbortError");
			check(aborted && stops === 1 && !queue.length && blocks === Number(cut === "block"), "missed cut");
		}
		turn.cancel();
		check(stops === 1 && queue.length === 0, "live queue after answer");
		trials.push({ cut, tokens, blocks, firstBlockMs, totalMs: performance.now() - start });
	}
	check(previous, "no render");
	return { pcm: previous, trials };
}

async function render(pcm: Float32Array, at: number, stop: boolean) {
	const sampleRate = 24000;
	const ctx = new OfflineAudioContext(1, pcm.length + 1920, sampleRate);
	const live: AudioBufferSourceNode[] = [];
	const turn = createBridgeTurn(() => {
		if (stop) for (const source of live) source.stop(ctx.currentTime);
		live.length = 0;
	});
	function enqueue(i: number) {
		if (turn.signal.aborted) return;
		const buffer = ctx.createBuffer(1, 1920, sampleRate);
		buffer.getChannelData(0).set(pcm.subarray(i, i + 1920));
		const source = ctx.createBufferSource();
		source.buffer = buffer;
		source.connect(ctx.destination);
		live.push(source);
		source.start(i / sampleRate);
	}
	await turn.start(async () => {
		for (let i = 0; i < pcm.length; i += 1920) enqueue(i);
	});
	let sample = at;
	if (at === 0) turn.onAnswerStart();
	const suspended = at > 0 ? ctx.suspend(at / sampleRate) : undefined;
	const result = ctx.startRendering();
	if (suspended) {
		await suspended;
		sample = Math.round(ctx.currentTime * sampleRate);
		turn.onAnswerStart();
		enqueue(0);
		check(!live.length && turn.signal.aborted, "accepted late block");
		await ctx.resume();
	}
	const channel = (await result).getChannelData(0);
	let stale = 0;
	for (let i = 0; i < channel.length; i++) {
		const x = channel[i]!;
		check(Number.isFinite(x), "nonfinite playback");
		if (sample >= 0 && i >= sample) {
			if (x !== 0) stale++;
		} else check(x === (pcm[i] ?? 0), "bad audio before cut");
	}
	check(stop ? !stale : stale > 0, "unexpected stop result");
	return { stop, sample, stale };
}

export async function testBridgePlayback(pcm: Float32Array) {
	check(pcm.length > 1920 && pcm.length % 1920 === 0, "expected complete V8 blocks");
	const peak = pcm.reduce((m, x, i) => Math.abs(x) > Math.abs(pcm[m]!) ? i : m, 0);
	const cut = Math.floor(peak / 128) * 128;
	check(cut > 0 && pcm[peak] !== 0, "no speech peak");
	const runs = [];
	for (const at of [-1, 0, 1920, cut, cut + 128]) runs.push(await render(pcm, at, true));
	runs.push(await render(pcm, cut, false));
	return runs;
}
