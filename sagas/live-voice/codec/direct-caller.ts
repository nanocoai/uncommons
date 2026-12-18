// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors

const channels = 1024;
const hidden = 2304;

/**
 * Map one observed caller summary to a continuous Inkling 2 Mini input.
 * Fit the packed array with recipe/direct_caller.py against the same model.
 * Supply 512 means then 512 population deviations as in caller_moments.py.
 * Pass the returned row to engine.forwardToken in place of one input token.
 * The caller chooses the position and must handle silence and turn taking.
 * This is a single-word experiment. No recognition or confidence score.
 *
 * The packed parameters stay with the caller and must remain unmodified.
 */
export function createCallerProjection(packed: Float64Array) {
	if (!(packed instanceof Float64Array) || packed.length !== 1 + channels + hidden + channels * hidden)
		throw new RangeError("Incorrect caller projection dimensions");
	const scale = packed[0]!;
	if (!(scale > 0) || !packed.every(Number.isFinite))
		throw new RangeError("Expected finite caller parameters with positive scale");
	const mean = packed.subarray(1, 1 + channels);
	const bias = packed.subarray(1 + channels, 1 + channels + hidden);
	const weights = packed.subarray(1 + channels + hidden);
	const sum = new Float64Array(hidden);
	return (summary: Float32Array): Float32Array => {
		if (!(summary instanceof Float32Array) || summary.length !== channels || !summary.every(Number.isFinite))
			throw new RangeError("Expected 1024 finite caller features");
		sum.fill(0);
		for (let i = 0; i < channels; i++) {
			const x = (summary[i]! - mean[i]!) / scale;
			const start = i * hidden;
			for (let j = 0; j < hidden; j++) sum[j] = sum[j]! + x * weights[start + j]!;
		}
		const row = new Float32Array(hidden);
		for (let j = 0; j < hidden; j++) row[j] = sum[j]! + bias[j]!;
		if (!row.every(Number.isFinite)) throw new RangeError("Caller projection overflow");
		return row;
	};
}
