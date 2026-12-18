// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
import { createNativeStream } from "./native-rows.ts";

const H = 2304, channels = 512, steps = 13;
type Args = Parameters<typeof createNativeStream>;

/**
 * Opt in only with a depth head trained on [Inkling, caller mean, caller population deviation].
 * Keep the regular stream for other heads, including those trained on one raw Mimi frame.
 * At 12.5 Hz this uses the most recent 1.04 s including the current frame. Before
 * the call starts, missing frames are zeros. Yield keeps listening. Reset clears history.
 * See recipe/caller_moments.py for the matching training calculation.
 */
export function createCallerMomentStream(
	rows: Args[0], codec: Args[1], engine: Args[2],
	depth: Args[3] & { readonly hidden: number }, embed: Args[4],
) {
	if (depth.hidden !== H + 2 * channels) throw new RangeError("Expected a 3328-wide caller moment head");
	const history = new Float32Array(steps * channels);
	const input = new Float32Array(depth.hidden);
	return createNativeStream({
		turn: (frame, state) => rows.turn(frame, state),
		reset() {
			history.fill(0);
			rows.reset();
		},
		project(frame, text, codes) {
			const row = rows.project(frame, text, codes);
			// Only the first half is the caller representation. The second half is its difference.
			history.copyWithin(0, channels);
			history.set(frame.subarray(0, channels), history.length - channels);
			for (let i = 0; i < channels; i++) {
				let sum = 0;
				for (let k = i; k < history.length; k += channels) sum += history[k]!;
				const mean = sum / steps;
				let variance = 0;
				for (let k = i; k < history.length; k += channels) {
					const v = history[k]! - mean;
					variance += v * v;
				}
				input[H + i] = mean;
				input[H + channels + i] = Math.sqrt(variance / steps);
			}
			return row;
		},
	}, codec, engine, {
		decodeRow(state, scores) {
			if (state.length !== H) throw new RangeError("Expected a 2304-wide Inkling state");
			input.set(state);
			return depth.decodeRow(input, scores);
		},
	}, embed);
}
