// SPDX-License-Identifier: MIT
// S1 from the EoQ v1 trainer, art_8077cd2f50. Coordinates are counts of
// observed 80 ms packets. A span [first, end) and the send time are distinct.
export type EoqEvent =
	| { type: "cancel"; observed: number }
	| { type: "draft" | "send"; first: number; end: number; observed: number };

export function createEoqDetector({ draft = 0.47, send = 0.72 } = {}) {
	if (!(Number.isFinite(draft) && Number.isFinite(send) && 0 <= draft && draft < send && send <= 1))
		throw new RangeError("Invalid EoQ operating point");
	let ticks = 0, active = 0, quiet = 0, first = -1, end = 0;
	let pending = false;

	function clear() {
		active = quiet = end = 0;
		first = -1;
		pending = false;
	}
	function reset() {
		clear();
		ticks = 0;
	}

	/** Feed only the newest observation for each packet. Never advance on a model rewind. */
	function step(observed: number, speechProbability: number, endProbability: number): EoqEvent | undefined {
		if (observed !== ticks + 1 || !Number.isSafeInteger(observed))
			throw new RangeError("Expected the next 80 ms observation");
		if (![speechProbability, endProbability].every(p => Number.isFinite(p) && p >= 0 && p <= 1))
			throw new RangeError("Invalid EoQ probability");
		ticks = observed;
		if (speechProbability >= 0.45) {
			quiet = 0;
			active++;
			if (active >= 2 || speechProbability >= 0.75) {
				if (first < 0) first = ticks - active;
				end = ticks;
				if (pending) {
					pending = false;
					return { type: "cancel", observed };
				}
			}
			return;
		}
		active = 0;
		if (first < 0) return;
		quiet = endProbability >= send ? quiet + 1 : 0;
		if (quiet === 2) {
			const result: EoqEvent = { type: "send", first, end, observed };
			clear();
			return result;
		}
		if (!pending && endProbability >= draft) {
			pending = true;
			return { type: "draft", first, end, observed };
		}
	}
	function read(logits: Float32Array) {
		if (!(logits instanceof Float32Array) || logits.length !== 3 * (ticks + 1))
			throw new RangeError("Expected one additional 80 ms packet");
		const i = 3 * ticks;
		if (!Number.isFinite(logits[i]) || !Number.isFinite(logits[i + 1]) || !Number.isFinite(logits[i + 2]))
			throw new RangeError("Nonfinite EoQ logits");
		return step(ticks + 1, 1 / (1 + Math.exp(-logits[i]!)), 1 / (1 + Math.exp(-logits[i + 2]!)));
	}
	return { step, read, reset };
}
