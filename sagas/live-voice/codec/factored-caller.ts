// SPDX-License-Identifier: MIT
const channels = 1024, hidden = 2304, rank = 3;

// Caller-specific rank-three format from factor_caller_projection. Use the
// dense reader for a dense fit. Keep the weights unmodified during inference.
export function createFactoredCallerProjection(packed: Float64Array) {
	if (!(packed instanceof Float64Array) || packed.length !== 1 + (1 + rank) * (channels + hidden))
		throw new RangeError("Incorrect factored caller dimensions");
	const scale = packed[0]!;
	if (!(scale > 0) || !packed.every(Number.isFinite))
		throw new RangeError("Expected finite caller parameters with positive scale");
	const mean = packed.subarray(1, 1 + channels);
	const bias = packed.subarray(1 + channels, 1 + channels + hidden);
	const start = 1 + channels + hidden;
	const left = packed.subarray(start, start + rank * channels);
	const right = packed.subarray(start + rank * channels);
	const sum = new Float64Array(rank);
	return (summary: Float32Array): Float32Array => {
		if (!(summary instanceof Float32Array) || summary.length !== channels || !summary.every(Number.isFinite))
			throw new RangeError("Expected 1024 finite caller features");
		sum.fill(0);
		for (let i = 0; i < channels; i++) {
			const x = (summary[i]! - mean[i]!) / scale;
			for (let k = 0; k < rank; k++) sum[k] = sum[k]! + x * left[k * channels + i]!;
		}
		const row = new Float32Array(hidden);
		for (let j = 0; j < hidden; j++) {
			let y = bias[j]!;
			for (let k = 0; k < rank; k++) y += sum[k]! * right[k * hidden + j]!;
			row[j] = y;
		}
		if (!row.every(Number.isFinite)) throw new RangeError("Caller projection overflow");
		return row;
	};
}
