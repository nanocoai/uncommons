// SPDX-License-Identifier: MIT
// Unit tests for Live Voice v7-iq continuous-latent stream, 24k->16k framing, and multi-token number spelling.

import assert from "node:assert/strict";
import { prepare16kWaveformFrom24k } from "./moonshine-webgpu.ts";
import { createTalkerTextNormalizer, createV7IqVoice, spellIntegerForTalker, V7_CHAT_SWITCH } from "./v7-iq-stream.ts";

// 1. Empirically verified number spelling for CharMimiTalker v6c (@sorrel #22756)
assert.equal(spellIntegerForTalker("7"), "7");
assert.equal(spellIntegerForTalker("0"), "0");
assert.equal(spellIntegerForTalker("10"), "ten");
assert.equal(spellIntegerForTalker("28"), "twenty eight");
assert.equal(spellIntegerForTalker("29"), "twenty nine");
assert.equal(spellIntegerForTalker("68"), "sixty eight");
assert.equal(spellIntegerForTalker("100"), "one hundred");
assert.equal(spellIntegerForTalker("144"), "one hundred forty four");
assert.equal(spellIntegerForTalker("1984"), "nineteen eighty four");
assert.equal(spellIntegerForTalker("2000"), "two thousand");
assert.equal(spellIntegerForTalker("2005"), "two thousand five");
assert.equal(spellIntegerForTalker("2026"), "twenty twenty six");

// 2. Multi-token incremental digit buffering ("2" + "8" + " days", "3.14", trailing "68")
{
	const norm = createTalkerTextNormalizer();
	let out = "";
	for (const piece of ["February", " has ", "2", "8", " days", " and ", "2", "9", " in leap years."]) {
		out += norm.push(piece);
	}
	out += norm.flush();
	assert.equal(out, "February has twenty eight days and twenty nine in leap years.");
}
{
	const norm = createTalkerTextNormalizer();
	let out = "";
	for (const piece of ["Pi is ", "3", ".", "1", "4", " and 17 times 4 is ", "6", "8"]) {
		out += norm.push(piece);
	}
	out += norm.flush();
	assert.equal(out, "Pi is 3.14 and seventeen times 4 is sixty eight");
}

// 3. 24 kHz -> 16 kHz framing with 160 ms lead, 100 ms tail, and exact 1280-sample (80 ms) alignment
{
	const pcm24k = new Float32Array(24000); // 1.0s
	for (let i = 0; i < pcm24k.length; i++) pcm24k[i] = Math.sin((2 * Math.PI * 440 * i) / 24000) * 0.3;
	const wav16k = prepare16kWaveformFrom24k(pcm24k, { leadMs: 160, tailMs: 100 });
	assert.equal(wav16k.length % 1280, 0);
	assert.ok(wav16k.length >= 2560 + 16000 + 1600);
	// Leading 160 ms must be clean zeros
	for (let i = 0; i < 2560; i++) assert.equal(wav16k[i], 0);
	// Active speech energy present in the middle
	let energy = 0;
	for (let i = 3000; i < 18000; i++) energy += wav16k[i]! * wav16k[i]!;
	assert.ok(energy > 50, `Expected preserved speech energy, got ${energy}`);
}

// 4. End-to-end mock v7-iq continuous-latent turn + progressive audio streaming + EOT drain
{
	const fedInputs: Array<number | string> = [];
	const speakerKeysSeen: string[] = [];
	const opening = [10, 11, 12];
	const replyToks = [101, 102, 103, 104, 200010]; // "Albany", " is ", "2", "8", <|im_end|>
	const vocab: Record<number, string> = { 101: "Albany", 102: " is ", 103: "2", 104: "8" };
	let genCursor = 0;
	let pos = 0;
	let snapPos = -1;

	const opts: Parameters<typeof createV7IqVoice>[0] = {
		openingTokens: opening,
		listener: {
			async encodeMoonshine() { throw new Error("unused"); },
			async projectManifold() { throw new Error("unused"); },
			async encodeAudioToLatents(wav16k) {
				const t80 = wav16k.length / 1280;
				const latents = new Float32Array(t80 * 2304);
				latents.fill(0.25);
				return { latents, t80, encMs: 11.1, totalMs: 11.1 };
			},
			dispose() {},
		},
		engine: {
			get currentPosition() { return pos; },
			reset() { pos = 0; },
			captureState() {
				const p = pos;
				return { position: p, valid: true, ready: Promise.resolve(), destroy() {} };
			},
			restoreState(s) { pos = s.position; snapPos = s.position; },
			async forwardToken(input) {
				pos++;
				if (typeof input === "number") {
					fedInputs.push(input);
					if (input === V7_CHAT_SWITCH[2] || (input >= 100 && input < 200000)) {
						const nxt = replyToks[genCursor++] ?? 200010;
						return { nextToken: nxt };
					}
					return { nextToken: 0 };
				}
				assert.equal(input.length, 2304);
				fedInputs.push("latent");
				return { nextToken: 0 };
			},
		},
		speakerCore: {
			reset() {},
			async advance(_h, keys) {
				if (keys.length === 1 && keys[0] === 256) speakerKeysSeen.push("<EOT>");
				else if (keys.length > 0) speakerKeysSeen.push(new TextDecoder().decode(Uint8Array.from(keys)));
				else speakerKeysSeen.push("");
				return { row: speakerKeysSeen.length - 1, words: 0, gpu: 1.2, prediction: new Uint32Array(8) };
			},
		},
		codec: {
			resetDecoder() {},
			async decode() {
				// Emit audible audio on first 5 blocks, then silence to trigger quiet stop
				const pcm = new Float32Array(1920);
				if (speakerKeysSeen.length <= 6) pcm.fill(0.05);
				return pcm;
			},
		},
		tokenizer: {
			vocabSize: 200058,
			decode(ids) { return ids.map((id) => vocab[id] ?? "").join(""); },
		},
	};
	const voice = createV7IqVoice(opts);

	const emittedRows: number[] = [];
	const res = await voice.runTurn(new Float32Array(1920 * 5), {
		quietStopRows: 3,
		onAudioBlock(ev) {
			emittedRows.push(ev.row);
		},
	});
	assert.equal(res.replyText, "Albany is 28");
	assert.equal(res.generatedTokens, 4);
	assert.ok(emittedRows.length >= 5, `Expected progressive audio blocks, got ${emittedRows.length}`);
	// Verify CHAT_PREFIX -> continuous latents -> CHAT_SWITCH -> reply tokens
	assert.deepEqual(fedInputs.slice(0, 3), [10, 11, 12]);
	assert.ok(fedInputs.includes("latent"));
	assert.ok(speakerKeysSeen.includes("twenty eight"), `Expected spelled digits in speaker feed: ${JSON.stringify(speakerKeysSeen)}`);
	assert.ok(speakerKeysSeen.includes("<EOT>"));

	// Second turn must restore cached opening snapshot cleanly
	genCursor = 0;
	await voice.reset();
	assert.equal(snapPos, 3);
	voice.dispose();

	// A second listener can own the same opening. Never reset it or replay its tokens here.
	const ac = new AbortController();
	const shared = createV7IqVoice({
		...opts,
		async restoreOpening(signal) {
			if (signal === ac.signal) ac.abort();
			pos = opening.length;
		},
	});
	pos = 0;
	const before = fedInputs.length;
	await shared.reset();
	assert.equal(pos, opening.length);
	await assert.rejects(shared.runTurn(new Float32Array(1920), { signal: ac.signal }), { name: "AbortError" });
	assert.equal(fedInputs.length, before);
	genCursor = 0;
	const retry = await shared.runTurn(new Float32Array(1920));
	assert.equal(fedInputs[before], "latent");
	assert.equal(retry.replyText, "Albany is 28");
	// Acoustic drain alone cannot prove the model stopped. In particular, identical
	// token counts at the generation limit can have opposite outcomes.
	for (const [limit, next, complete] of [
		[4, 105, false], [4, 200010, true], [3, 200010, false], [4, 200006, true], [0, 200010, false],
	] as const) {
		genCursor = 0;
		replyToks[4] = next;
		let draining = 0;
		const out = await shared.runTurn(new Float32Array(1920), {
			maxNewTokens: limit, maxDrainRows: 1,
			onAudioBlock(ev) {
				if (ev.phase === "draining") draining++;
				assert.equal(ev.answerComplete, ev.phase === "draining" ? complete : undefined);
			},
		});
		assert.equal(out.generatedTokens, limit);
		assert.equal(out.answerComplete, complete);
		assert.equal(draining > 0, limit > 0);
	}
	replyToks[4] = 200010;
	let last: number | undefined;
	const invalid = createV7IqVoice({
		...opts,
		engine: {
			...opts.engine,
			get currentPosition() { return pos; },
			async forwardToken(x, o) {
				const step = await opts.engine.forwardToken(x, o);
				if (x !== 104) return step;
				return last === undefined ? {} : { nextToken: last };
			},
		},
	});
	for (last of [undefined, -1, 3.5, NaN, Infinity, opts.tokenizer.vocabSize]) {
		genCursor = 0;
		await assert.rejects(invalid.runTurn(new Float32Array(1920), { maxNewTokens: 4 }), /Invalid reply token/);
	}
	last = 200010;
	genCursor = 0;
	assert.equal((await invalid.runTurn(new Float32Array(1920), { maxNewTokens: 4 })).answerComplete, true);
	invalid.dispose();

	shared.dispose();

	const incomplete = createV7IqVoice({ ...opts, async restoreOpening() { pos = 0; } });
	await assert.rejects(incomplete.reset(), /Incomplete v7-iq opening/);
	incomplete.dispose();

	// Growing input remains private to the listener until the caller commits.
	// Include a reused buffer with nonzero byte offset and a one-bit correction.
	for (const scenario of ["extend", "revise", "shorten", "cursor", "firstCursor", "shortCursor"]) {
		let final = false, starts = 0, reads = 0;
		let restores = 0;
		const backing = new Float32Array(24 * 2304 + 1);
		const active: number[] = [];
		const voice = createV7IqVoice({
			...opts,
			async restoreOpening() {
				restores++;
				pos = opening.length;
				active.length = 0;
			},
			listener: {
				...opts.listener,
				async encodeAudioToLatents(wav) {
					const t80 = wav.length / 1280;
					backing[0] = final ? 1 : 2; // Must stay outside the compared view.
					const latents = backing.subarray(1, 1 + t80 * 2304);
					latents.fill(0);
					for (let i = 0; i < t80; i++) latents[i * 2304] = !final && i >= t80 - 3 ? -1 : i;
					if (!final && scenario === "revise") latents[2303] = -0;
					return { t80, latents, encMs: 1, totalMs: 1 };
				},
			},
			engine: {
				get currentPosition() { return pos; },
				reset() { assert.fail("shared opening"); },
				async forwardToken(x) {
					if (typeof x === "number") assert.ok(final);
					else {
						assert.equal(pos, opening.length + active.length);
						active.push(x[0]!);
					}
					return opts.engine.forwardToken(x);
				},
			},
		});
		genCursor = 0;
		const result = await voice.runTurn(async () => {
			const short = scenario === "shortCursor";
			if (++reads === 1) {
				if (scenario === "firstCursor") pos++;
				return { pcm24k: new Float32Array((short ? 1 : 10) * 1920), final: false };
			}
			assert.deepEqual(active, Array.from({ length: short ? 0 : 9 }, (_, i) => i));
			if (scenario === "cursor" || short) pos--;
			final = true;
			return { pcm24k: new Float32Array((scenario === "shorten" ? 3 : 11) * 1920), final };
		}, {
			onAnswerStart() { assert.ok(final); starts++; },
			onAudioBlock(ev) {
				assert.ok(final);
				assert.equal(starts, 1);
				assert.equal(ev.answerComplete, ev.phase === "draining" ? true : undefined);
			},
		});
		assert.equal(starts, 1);
		assert.equal(result.answerComplete, true);
		assert.equal(result.replyText, "Albany is 28");
		assert.equal(result.t80, scenario === "shorten" ? 7 : 15);
		assert.equal(result.encodeMs, 2);
		assert.deepEqual(active, Array.from({ length: result.t80 }, (_, i) => i));
		assert.equal(restores, scenario === "extend" ? 1 : 2);
		voice.dispose();
	}

	const uncommitted = createV7IqVoice(opts);
	await assert.rejects(uncommitted.runTurn(async () => ({
		pcm24k: new Float32Array(1920), final: "false" as unknown as boolean,
	})), /boolean final marker/);
	uncommitted.dispose();

	// Neither Stop nor disposal can depend on the next microphone callback.
	for (const dispose of [false, true]) {
		const c = new AbortController();
		let started!: (signal: AbortSignal) => void;
		const waiting = new Promise<AbortSignal>(r => { started = r; });
		const voice = createV7IqVoice(opts);
		const pending = voice.runTurn(async signal => {
			started(signal);
			return new Promise<never>(() => {});
		}, { signal: c.signal });
		const signal = await waiting;
		await assert.rejects(voice.reset(), /busy/);
		if (dispose) voice.dispose();
		else c.abort();
		await assert.rejects(pending, { name: "AbortError" });
		assert.ok(signal.aborted);
		if (!dispose) await voice.reset();
		voice.dispose();
	}
}

console.log("test-v7-iq: ALL ASSERTIONS PASSED");
