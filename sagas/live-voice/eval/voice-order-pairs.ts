// SPDX-License-Identifier: Apache-2.0
// Worker-only order recall on public HeySQuAD Human (Wu et al., CC BY 4.0).
// See voice-replay-hey.ts for recording provenance. Fixed probes, no generation.
import { prepare16kWaveformFrom24k } from "../codec/moonshine-webgpu.ts";
import { opening, V7_CHAT_SWITCH } from "../codec/v7-iq-stream.ts";
import { nextTokenScores, withAnswerPair, type AnswerPairInput } from "./voice-answer-pairs.ts";
import { retainOrderRows } from "./voice-order-memory.ts";
import { selectPrefixRows } from "./voice-prefix-pairs.ts";

export const VOICE_ORDER_PAIR_SUITE = "v71-order-pair-v1";
const modes = ["written", "full", "peak2", "quiet", "active", "full_active", "active_full", "post_active"] as const;
type Mode = (typeof modes)[number];

// In the two mixed controls, switch rules only after the two questions being probed.
function frameMode(mode: Exclude<Mode, "written">, initial: boolean) {
	if (mode === "post_active") return "active";
	if (mode === "full_active") return initial ? "full" : "active";
	if (mode === "active_full") return initial ? "active" : "full";
	return mode === "quiet" ? "full" : mode;
}

// First 17 fixture IDs outside all four pairs, independent of order and scores.
const later: readonly (readonly [number, string])[] = [
	[0, "How old was Chopin when he moved to Warsaw with his family?"],
	[1, "What can the non-elected members from the Scottish Government not do?"],
	[2, "What is the highest point of the Rhine basin called?"],
	[3, "Who funds the IPCC's Deputy Secretary?"],
	[4, "What was Ban Ki-Moon the Secretary General of?"],
	[6, "What is QED short for?"],
	[9, "What river does Warsaw straddle?"],
	[10, "What institution does Robert Barro hail from?"],
	[11, "What causes Pauli repulsion?"],
	[13, "How many scalar equations were formed into a set by James Maxwell?"],
	[14, "What car is licensed by the FSO Car Factory and built in Egypt?"],
	[16, "What list was Warsaw's Old Town inscribed onto in 1980?"],
	[20, "What is another word for centripetal force?"],
	[21, "Who challenges the notion of the Kuznets curve hypothesis?"],
	[22, "When was the Masovian Duchy reincorporated into the Polish Crown?"],
	[23, "Who does the statue of Little Insurgent commemorate?"],
	[24, "Who ordered Loudoun to attack Louisbourg?"],
];

function probe(a: string, b: string) {
	return `Which question did I ask first? Reply with only A or B.\nA. ${a}\nB. ${b}`;
}

/** One continuous history. Only the two measured probe turns leave the worker. */
export async function runVoiceOrderPairSuite(input: AnswerPairInput & { historyMode: Mode }) {
	const { historyMode } = input;
	if (!modes.includes(historyMode)) throw new RangeError("Invalid history mode");
	const result = await withAnswerPair(input, true, async state => {
		const { engine, signal, pair, order, listener, encode, recording } = state;
		if (!listener.endpoint || !Number.isSafeInteger(engine.maxGlobalPositions)) throw new Error("Missing replay assets");
		const a = encode("A"), b = encode("B"), ok = encode("OK.");
		if (a.length !== 1 || a[0] !== 32 || b.length !== 1 || b[0] !== 33 ||
			ok.length !== 2 || ok[0] !== 146056 || ok[1] !== 13) throw new Error("Unknown choice or acknowledgement");
		const choices = {
			ab: encode(probe(pair[0]!.text, pair[1]!.text), 125),
			ba: encode(probe(pair[1]!.text, pair[0]!.text), 125),
		};
		const first = order.map(i => pair[i]!);
		const questions = [...first, ...later.map(([id, text]) => ({ id, prompt: encode(text), pcm: recording(id) }))];
		// Same four next-user markers as v7-iq-stream.ts after a completed reply.
		const reply = [...V7_CHAT_SWITCH, ...ok, 200010, 200006, 200000, 200004];
		const rows: Record<string, number>[] = [];
		let position = 0, samples = 0, raw = 0, kept = 0;
		async function feed(tokens: readonly (number | Float32Array)[], readLast = false) {
			if (position + tokens.length > Math.min(engine.maxGlobalPositions, 2048)) throw new Error("Context full");
			let logits: Float32Array | null = null;
			for (const [i, token] of tokens.entries()) {
				signal?.throwIfAborted();
				const readLogits = readLast && i === tokens.length - 1;
				const step = await engine.forwardToken(token, { signal, readLogits, captureTaps: false });
				signal?.throwIfAborted();
				if (engine.currentPosition !== ++position) throw new Error("Unexpected model position");
				if (readLogits) logits = step.logits;
			}
			return logits;
		}

		engine.reset();
		if (engine.currentPosition !== 0) throw new Error("Incomplete reset");
		await feed(opening);
		for (const [i, { pcm, prompt }] of questions.entries()) {
			signal?.throwIfAborted();
			if (historyMode === "written") {
				await feed(prompt);
			} else {
				const source = historyMode === "quiet" && i < 2 ? new Float32Array(pcm.length) : pcm;
				const { latents, features } = await listener.endpoint.observe(prepare16kWaveformFrom24k(source));
				signal?.throwIfAborted();
				const count = pcm.length / 1920 + 4;
				// Start selection afresh for each recording. Quiet changes the waveform only.
				const mode = frameMode(historyMode, i < 2);
				const { rows: use } = selectPrefixRows(latents, features, count, mode);
				samples += pcm.length;
				raw += count;
				kept += use.length;
				if (historyMode === "post_active") {
					const start = position;
					const width = use[0]!.length;
					const keep = use.map(r => (r.byteOffset - latents.byteOffset) / r.byteLength);
					const full = Array.from({ length: count }, (_, j) => latents.subarray(j * width, (j + 1) * width));
					await feed([...full, ...reply]);
					position = await retainOrderRows(engine, start, count, keep, signal);
				} else await feed(use);
			}
			if (historyMode !== "post_active") await feed(reply);
			if (i !== 1 && i !== 18) continue;

			const prefix = position;
			const row: Record<string, number> = {
				turn: rows.length + 1, after_questions: i + 1, first_id: first[0]!.id, second_id: first[1]!.id,
				input_samples: samples, input_rows: raw, kept_rows: kept, prefix_positions: prefix,
			};
			const snapshot = engine.captureState();
			try {
				await snapshot.ready;
				signal?.throwIfAborted();
				if (!snapshot.valid || snapshot.position !== prefix || engine.currentPosition !== prefix) {
					throw new Error("Incomplete history capture");
				}
				for (const key of ["ab", "ba"] as const) {
					const tokens = choices[key];
					const { logProbability, top } = nextTokenScores(await feed([...tokens, ...V7_CHAT_SWITCH], true));
					// Finish reading borrowed logits before restoring. Never feed an answer back.
					row[key + "_tokens"] = tokens.length;
					row[key + "_logp_a"] = logProbability(32);
					row[key + "_logp_b"] = logProbability(33);
					row[key + "_top"] = top === 32 ? 1 : top === 33 ? 2 : 0;
					if (!snapshot.valid) throw new Error("Lost history");
					engine.restoreState(snapshot);
					signal?.throwIfAborted();
					if (!snapshot.valid || engine.currentPosition !== prefix) throw new Error("Incomplete restore");
					position = prefix;
				}
			} finally {
				snapshot.destroy();
			}
			signal?.throwIfAborted();
			rows.push(row);
		}
		return { rows, counts: {} };
	});
	return {
		suite: VOICE_ORDER_PAIR_SUITE, history_mode: historyMode, ...result,
		totals: { ...result.totals, input_samples: result.per_turn[1]!.input_samples! },
	};
}
