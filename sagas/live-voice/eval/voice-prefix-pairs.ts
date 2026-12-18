// SPDX-License-Identifier: Apache-2.0
// Worker-only. Compare the frozen written model on the reply prefixes actually
// chosen from speech. Same fixed public questions and answers as voice-answer-pairs.
import { prepare16kWaveformFrom24k } from "../codec/moonshine-webgpu.ts";
import { opening, V7_CHAT_SWITCH, V7_STOP_IDS } from "../codec/v7-iq-stream.ts";
import { checkedScores, scoreAnswer, withAnswerPair, type AnswerPairInput } from "./voice-answer-pairs.ts";
import { selectRows } from "./voice-fold-pairs.ts";

export const VOICE_PREFIX_PAIR_SUITE = "v71-prefix-pair-v1";
type Mode = "full" | "peak2" | "active";
type Scores = ReturnType<typeof checkedScores>;

function checkMode(mode: Mode) {
	if (!["full", "peak2", "active"].includes(mode)) throw new RangeError("Expected full, peak2 or active");
}

export function selectPrefixRows(latents: Float32Array, features: Float32Array, count: number, mode: Mode) {
	checkMode(mode);
	const { full, peak } = selectRows(latents, features, count, 2);
	let last = -1;
	const rows = mode === "full" ? full : mode === "peak2" ? peak : full.filter((_, i) => {
		// Keep likely nonblank rows, bound the gap to four ticks and retain the endpoint.
		if (features[i * 3508 + 3504]! > 0.5 && i - last < 4 && i !== count - 1) return false;
		last = i;
		return true;
	});
	// Each row is a view into latents. Hash its zero-based index (0..139).
	let tag = 2166136261;
	for (const row of rows) {
		const i = (row.byteOffset - latents.byteOffset) / row.byteLength;
		tag = Math.imul(tag ^ i, 16777619) >>> 0;
	}
	return { rows, tag };
}

// D(speech || written), in nats. Center each vector independently and keep
// the log ratio in log space even when a written probability underflows.
function divergence(speech: Scores, written: Scores) {
	const q = speech.logits, p = written.logits;
	const highQ = q[speech.top]!, highP = p[written.top]!;
	let a = 0, b = 0, diff = 0;
	for (let i = 0; i < q.length; i++) {
		const x = q[i]! - highQ, y = p[i]! - highP;
		const w = Math.exp(x);
		a += w;
		b += Math.exp(y);
		diff += w * (x - y);
	}
	const value = diff / a + Math.log(b / a);
	if (!Number.isFinite(value) || value < -1e-9) throw new Error("Invalid divergence");
	return Math.max(0, value);
}

async function compare({ engine, signal }: Pick<AnswerPairInput, "engine" | "signal">, rows: Float32Array[], prompt: number[]) {
	const speech: Scores[] = [];
	let end = 0, first = 0, matches = 0, klFirst = 0, klSum = 0;
	for (const written of [false, true]) {
		const prefix = [...opening, ...(written ? prompt : rows), ...V7_CHAT_SWITCH];
		const decisions = written ? speech.length : 4;
		engine.reset();
		if (engine.currentPosition !== 0) throw new Error("Incomplete reset");
		for (let i = 0; i < prefix.length + decisions - 1; i++) {
			signal?.throwIfAborted();
			if (i >= engine.maxGlobalPositions) throw new Error("Prefix exceeds context");
			const j = i + 1 - prefix.length;
			// Both runs feed the previous speech decision, never the written model's own choice.
			const token = j < 1 ? prefix[i]! : speech[j - 1]!.top;
			const step = await engine.forwardToken(token, { signal, readLogits: j >= 0, captureTaps: false });
			signal?.throwIfAborted();
			if (engine.currentPosition !== i + 1) throw new Error("Unexpected model position");
			if (j < 0) continue;
			const scores = checkedScores(step.logits);
			if (!written) {
				// Own at most four vectors across further engine reads and reset.
				speech.push({ top: scores.top, logits: scores.logits.slice() });
				end = V7_STOP_IDS.has(scores.top) ? 1 : scores.top >= 199998 ? 2 : 0;
				if (end) break;
			} else {
				const match = Number(speech[j]!.top === scores.top);
				const kl = divergence(speech[j]!, scores);
				if (j === 0) {
					first = match;
					klFirst = kl;
				}
				matches += match;
				klSum += kl;
			}
		}
	}
	return { roll_steps: speech.length, roll_end: end, first_match: first, top_matches: matches, kl_first: klFirst, kl_sum: klSum };
}

export async function runVoicePrefixPairSuite(input: AnswerPairInput & { prefixMode: Mode }) {
	const { prefixMode } = input;
	checkMode(prefixMode);
	const result = await withAnswerPair(input, true, async state => {
		const { engine, signal, order, pair, listener } = state;
		if (!listener.endpoint || !Number.isSafeInteger(engine.maxGlobalPositions) || engine.maxGlobalPositions < 1) {
			throw new Error("Expected endpoint and bounded engine");
		}
		const rows: Record<string, number>[] = [];
		for (const i of order) {
			signal?.throwIfAborted();
			const { id, pcm, prompt, target } = pair[i]!;
			const count = pcm.length / 1920 + 4;
			const { features, latents } = await listener.endpoint.observe(prepare16kWaveformFrom24k(pcm));
			signal?.throwIfAborted();
			const selected = selectPrefixRows(latents, features, count, prefixMode);
			const row: Record<string, number> = {
				turn: rows.length + 1, question_id: id, input_samples: pcm.length, input_rows: count,
				kept_rows: selected.rows.length, selection_tag: selected.tag,
				answer_tokens: target.length, other_tokens: pair[1 - i]!.target.length,
				...await compare(state, selected.rows, prompt),
			};
			for (const j of order) {
				row[i === j ? "answer_logp" : "other_logp"] = await scoreAnswer(state, selected.rows, pair[j]!.target);
			}
			rows.push(row);
		}
		return { rows, counts: {} };
	});
	return { suite: VOICE_PREFIX_PAIR_SUITE, prefix_mode: prefixMode, ...result };
}
