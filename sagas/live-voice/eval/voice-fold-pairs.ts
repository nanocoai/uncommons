// SPDX-License-Identifier: Apache-2.0
// Worker-only comparison on the same recorded questions as voice-answer-pairs.ts.
// Reduces positions before the engine sees the rows. No edits to existing KV.
import { prepare16kWaveformFrom24k } from "../codec/moonshine-webgpu.ts";
import { checkedScores, scoreAnswer, withAnswerPair, type AnswerPairInput } from "./voice-answer-pairs.ts";

export const VOICE_FOLD_PAIR_SUITE = "v71-fold-pair-v1";

export function selectRows(latents: Float32Array, features: Float32Array, count: number, size: number) {
	if (!Number.isSafeInteger(count) || count < 1 || count > 140 || ![2, 3, 4].includes(size) ||
		!(latents instanceof Float32Array) || latents.length !== count * 2304 || !latents.every(Number.isFinite) ||
		!(features instanceof Float32Array) || features.length !== count * 3508 || !features.every(Number.isFinite)) {
		throw new Error("Invalid endpoint rows");
	}
	const full = Array.from({ length: count }, (_, i) => latents.subarray(i * 2304, (i + 1) * 2304));
	const last: Float32Array[] = [], peak: Float32Array[] = [];
	let different = 0;
	for (let begin = 0; begin < count; begin += size) {
		const end = Math.min(begin + size, count);
		let best = begin, minimum = 1;
		for (let i = begin; i < end; i++) {
			// Endpoint row contains 2480 inputs, 1024 hidden values, blank probability and entropy.
			const blank = features[i * 3508 + 3504]!;
			if (blank < 0 || blank > 1) throw new Error("Invalid blank probability");
			if (blank <= minimum) {
				minimum = blank;
				best = i; // Latest on exact ties, including all-blank groups.
			}
		}
		last.push(full[end - 1]!);
		peak.push(full[best]!);
		if (best !== end - 1) different++;
	}
	return { full, last, peak, different };
}

export async function runVoiceFoldPairSuite(input: AnswerPairInput & { groupSize: 2 | 3 | 4 }) {
	const { groupSize } = input;
	if (![2, 3, 4].includes(groupSize)) throw new RangeError("Expected group size 2, 3 or 4");
	const result = await withAnswerPair(input, true, async state => {
		const { engine, signal, order, pair, listener, reverseOrder } = state;
		if (!listener.endpoint) throw new Error("Endpoint features required");
		const code = state.encode("function add(a, b) { return a + b; }");
		if (code.length > engine.maxGlobalPositions) throw new Error("Code exceeds context");
		const before: { bits: Uint32Array; top: number }[] = [];
		let changed = 0, changedTop = 0;
		async function checkCode(after: boolean) {
			engine.reset();
			if (engine.currentPosition !== 0) throw new Error("Incomplete reset");
			for (const [i, token] of code.entries()) {
				signal?.throwIfAborted();
				const step = await engine.forwardToken(token, { signal, readLogits: true, captureTaps: false });
				signal?.throwIfAborted();
				if (engine.currentPosition !== i + 1) throw new Error("Unexpected model position");
				const { logits, top } = checkedScores(step.logits);
				const bits = new Uint32Array(logits.buffer, logits.byteOffset, logits.length);
				if (!after) {
					// Own the reference across further steps and resets, including signed zeros.
					before.push({ bits: bits.slice(), top });
				} else {
					const ref = before[i]!;
					if (top !== ref.top) changedTop++;
					for (let j = 0; j < bits.length; j++) if (bits[j] !== ref.bits[j]) changed++;
				}
			}
		}

		await checkCode(false);
		const rows: Record<string, number>[] = [];
		const modes: ("full" | "last" | "peak")[] = ["full", "last", "peak"];
		if (reverseOrder) modes.reverse();
		for (const i of order) {
			signal?.throwIfAborted();
			const { id, pcm, target } = pair[i]!;
			const count = pcm.length / 1920 + 4;
			const { features, latents } = await listener.endpoint.observe(prepare16kWaveformFrom24k(pcm));
			signal?.throwIfAborted();
			const selected = selectRows(latents, features, count, groupSize);
			const row: Record<string, number> = {
				turn: rows.length + 1, question_id: id, input_samples: pcm.length, input_rows: count,
				folded_rows: selected.last.length, different_rows: selected.different,
				answer_tokens: target.length, other_tokens: pair[1 - i]!.target.length,
			};
			for (const mode of modes) {
				for (const j of order) {
					const key = mode + (i === j ? "_answer_logp" : "_other_logp");
					row[key] = await scoreAnswer(state, selected[mode], pair[j]!.target);
				}
			}
			rows.push(row);
		}
		await checkCode(true);
		return { rows, counts: {
			code_tokens: code.length, code_values: code.length * before[0]!.bits.length,
			code_changed: changed, code_argmax_changed: changedTop,
		} };
	});
	return { suite: VOICE_FOLD_PAIR_SUITE, group_size: groupSize, ...result };
}
