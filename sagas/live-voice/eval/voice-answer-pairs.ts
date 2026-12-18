// SPDX-License-Identifier: Apache-2.0
// Worker-only diagnostic. Public HeySQuAD Human questions (Wu et al., CC BY 4.0).
// The matching fixture, attribution and preparation are in voice-replay-hey.ts.
// No options in the prompt, no free generation, speaker, playback or timing.
import { sha256Hex } from "../../../inference/loader/inkling-opfs-store.ts";
import { prepare16kWaveformFrom24k } from "../codec/moonshine-webgpu.ts";
import { opening, V7_CHAT_SWITCH } from "../codec/v7-iq-stream.ts";
import { acquireVoiceReplay, type VoiceReplaySuiteInput } from "./voice-replay.ts";
import { replayListener } from "./voice-replay-assets.ts";
import { HEY_BYTES, HEY_SHA256, heyRange } from "./voice-replay-hey.ts";

export const VOICE_ANSWER_PAIR_SUITE = "v71-answer-pair-v1";
const model = "9b0a2c6ac9240dbe2605d5dcd2c3d938ae4dc914d13c929b3807a0350228e9c4";
const vocab = 200058;
// HEY ID, transcript, fixed answer including punctuation. Plan #29779.
type Question = readonly [id: number, prompt: string, answer: string];
const pairs: readonly (readonly [Question, Question])[] = [
	[
		[7, "When was the Upper Rhine sold to Burgundy?", "1469."],
		[17, "When was the Rhine crisis?", "1840."],
	],
	[
		[8, "What's Thomas Piketty's job?", "Economist."],
		[15, "What profession was Nathan Alterman?", "Poet."],
	],
	[
		[18, "What modern city did Khanbaliq become?", "Beijing."],
		[19, "What was the capital of the Ottoman empire?", "Constantinople."],
	],
	[
		[5, "What is the force between nucleons?", "The strong nuclear force."],
		[12, "What does the W and Z boson exchange create?", "The weak nuclear force."],
	],
];

export type AnswerPairInput = VoiceReplaySuiteInput & { pairIndex: number; reverseOrder: boolean };
type Token = number | Float32Array;

export function checkedScores(logits: Float32Array | null) {
	if (!(logits instanceof Float32Array) || logits.length !== vocab) throw new Error("Missing model scores");
	let top = 0;
	for (let i = 0; i < logits.length; i++) {
		const x = logits[i]!;
		if (!Number.isFinite(x)) throw new Error("Invalid model scores");
		if (x > logits[top]!) top = i;
	}
	return { logits, top };
}

/** Normalize once per read. Consume before the engine reuses its logits buffer. */
export function nextTokenScores(input: Float32Array | null) {
	const { logits, top } = checkedScores(input);
	const peak = logits[top]!;
	let sum = 0;
	for (const x of logits) sum += Math.exp(x - peak);
	const logSum = Math.log(sum);
	return {
		top,
		logProbability(id: number) {
			const value = logits[id]! - peak - logSum;
			if (!Number.isFinite(value)) throw new Error("Invalid model scores");
			return value;
		},
	};
}

/** Read the first score from the assistant marker, then consume only the
 * previous target token. The last token is scored but never fed back. */
export async function scoreAnswer(input: Pick<AnswerPairInput, "engine" | "signal">, question: Token[], target: number[]) {
	const { engine, signal } = input;
	const prefix = [...opening, ...question, ...V7_CHAT_SWITCH];
	const steps = prefix.length + target.length - 1;
	if (steps > engine.maxGlobalPositions) throw new Error("Answer exceeds context");
	engine.reset();
	if (engine.currentPosition !== 0) throw new Error("Incomplete reset");
	let total = 0;
	for (let i = 0; i < steps; i++) {
		signal?.throwIfAborted();
		const j = i + 1 - prefix.length;
		const token = j < 1 ? prefix[i]! : target[j - 1]!;
		const step = await engine.forwardToken(token, { signal, readLogits: j >= 0, captureTaps: false });
		signal?.throwIfAborted();
		if (engine.currentPosition !== i + 1) throw new Error("Unexpected model position");
		if (j >= 0) total += nextTokenScores(step.logits).logProbability(target[j]!);
	}
	return total;
}

type PairRun = Pick<AnswerPairInput, "engine" | "signal" | "reverseOrder"> & {
	pair: { id: number; text: string; prompt: number[]; target: number[]; pcm: Float32Array }[];
	order: number[];
	recording(id: number): Float32Array;
	encode(text: string, limit?: number): number[];
	listener: Awaited<ReturnType<typeof replayListener>>;
};

/** Fixed comparisons own the same verified inputs and exclusive reset boundary. */
export async function withAnswerPair<T extends Record<string, number>>(
	input: AnswerPairInput, endpoint: boolean,
	run: (state: PairRun) => Promise<{ rows: Record<string, number>[]; counts: T }>,
) {
	const { pairIndex, reverseOrder, device, engine, pack, packStorage, tokenizer, signal, fixtureBytes } = input;
	if (!Number.isInteger(pairIndex) || !pairs[pairIndex] || typeof reverseOrder !== "boolean" ||
		input.turns !== 2 || input.carryState !== false) throw new RangeError("Expected one fixed question pair");
	if (!pack || pack.manifestSha256 !== model || (input.modelManifestSha256 ?? model) !== model ||
		input.speaker || input.listener || tokenizer.vocabSize !== vocab ||
		!(fixtureBytes instanceof Uint8Array) || fixtureBytes.byteLength !== HEY_BYTES || input.fixtureSha256 !== HEY_SHA256) {
		throw new Error("Expected the public Q25 model and recorded questions");
	}
	const encode = (text: string, limit = 32) => {
		const tokens = tokenizer.encode(text);
		if (!tokens.length || tokens.length > limit || tokens.some(t => !Number.isInteger(t) || t < 0 || t >= 199998) ||
			tokenizer.decode(tokens) !== text) throw new Error("Unexpected tokenization");
		return tokens;
	};
	const order = reverseOrder ? [1, 0] : [0, 1];
	const release = acquireVoiceReplay(device, engine);
	let listener: PairRun["listener"] | undefined;
	try {
		signal?.throwIfAborted();
		const bytes = new Uint8Array(fixtureBytes);
		if (await sha256Hex(bytes) !== HEY_SHA256) throw new Error("Wrong fixture");
		const recording = (id: number) => heyRange(id, 1).questions(bytes)[0]!;
		const pair = pairs[pairIndex]!.map(([id, text, answer]) => ({
			id, text, prompt: encode(text), target: encode(answer), pcm: recording(id),
		}));
		signal?.throwIfAborted();
		listener = await replayListener({ packStorage, signal }, device, pack, endpoint);
		signal?.throwIfAborted();
		const { rows, counts } = await run({ engine, signal, reverseOrder, pair, order, encode, recording, listener });
		const samples = pair[0]!.pcm.length + pair[1]!.pcm.length;
		return {
			pair_index: pairIndex, reverse_order: reverseOrder,
			fixture_sha256: HEY_SHA256, model_manifest_sha256: model, turns_requested: 2, turns_completed: 2,
			carry_state: false, playback_completed: false, per_turn: rows,
			totals: { ...counts, input_samples: samples, output_samples: 0, audio_io: false },
		};
	} catch {
		if (signal?.aborted) throw new DOMException("Replay cancelled", "AbortError");
		throw new Error("Answer comparison failed");
	} finally {
		let failed = false;
		try { listener?.dispose(); } catch { failed = true; }
		try {
			engine.reset();
			if (engine.currentPosition !== 0) failed = true;
		} catch { failed = true; }
		release();
		if (failed) throw new Error("Answer comparison cleanup failed");
	}
}

export async function runVoiceAnswerPairSuite(input: AnswerPairInput) {
	const result = await withAnswerPair(input, false, async ({ engine, signal, reverseOrder, pair, order, listener }) => {
		const modes = ["speech", "silent", "written"];
		if (reverseOrder) modes.reverse();
		const rows: Record<string, number>[] = [];
		for (const i of order) {
			const { id, prompt, target, pcm } = pair[i]!;
			const count = pcm.length / 1920 + 4;
			const row: Record<string, number> = {
				turn: rows.length + 1, question_id: id, input_samples: pcm.length, input_rows: count,
				written_tokens: prompt.length, answer_tokens: target.length, other_tokens: pair[1 - i]!.target.length,
			};
			for (const mode of modes) {
				signal?.throwIfAborted();
				let question: Token[] = prompt;
				if (mode !== "written") {
					const source = mode === "speech" ? pcm : new Float32Array(pcm.length);
					const { t80, latents } = await listener.encodeAudioToLatents(prepare16kWaveformFrom24k(source));
					if (t80 !== count || latents.length !== count * 2304 || !latents.every(Number.isFinite)) {
						throw new Error("Invalid speech rows");
					}
					question = Array.from({ length: count }, (_, n) => latents.subarray(n * 2304, (n + 1) * 2304));
				}
				for (const j of order) {
					const key = mode + (i === j ? "_answer_logp" : "_other_logp");
					row[key] = await scoreAnswer({ engine, signal }, question, pair[j]!.target);
				}
			}
			rows.push(row);
		}
		return { rows, counts: {} };
	});
	return { suite: VOICE_ANSWER_PAIR_SUITE, ...result };
}
