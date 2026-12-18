// SPDX-License-Identifier: MIT
import assert from "node:assert/strict";
import { createCallerProjection } from "./direct-caller.ts";
import { createFactoredCallerProjection } from "./factored-caller.ts";

const f = 1024, h = 2304, base = 1 + f + h;
const size = base + 3 * (f + h);
const storage = new Float64Array(size + 2);
storage[0] = storage[size + 1] = NaN;
const params = storage.subarray(1, size + 1);
assert.throws(() => createFactoredCallerProjection(params.subarray(1)), RangeError);
assert.throws(() => createFactoredCallerProjection(params), RangeError);
params[0] = 2;
params[size - 1] = Infinity;
assert.throws(() => createFactoredCallerProjection(params), RangeError);

// Three independent directions. Both reductions have exactly
// representable sums, including the last input and output.
const x = new Float32Array(f);
for (let i = 0; i < f; i++) {
	x[i] = i % 7;
	params[1 + i] = i % 5;
}
for (let j = 0; j < h; j++) params[1 + f + j] = j % 3;
const dense = new Float64Array(base + f * h);
dense.set(params.subarray(0, base));
for (let k = 0; k < 3; k++) {
	const i = [0, 25, f - 1][k]!;
	params[base + k * f + i] = 1;
	for (let j = 0; j < h; j++) {
		const w = (j + k) % (4 + k) - 1;
		params[base + 3 * f + k * h + j] = w;
		dense[base + i * h + j] = w;
	}
}
const fast = createFactoredCallerProjection(params);
const original = createCallerProjection(dense);
const before = params.slice();
for (const row of [x, new Float32Array(f), x.slice().reverse(), x]) {
	const saved = row.slice();
	const y = fast(row);
	assert.deepEqual(y, original(row));
	assert.deepEqual(row, saved);
	y.fill(NaN);
}
assert.deepEqual(params, before);
assert.throws(() => fast(x.subarray(1)), RangeError);
assert.throws(() => fast(new Float32Array(f + 1)), RangeError);
assert.throws(() => fast(x.slice().fill(NaN)), RangeError);
const large = params.slice();
large[h + f] = Number.MAX_VALUE;
assert.throws(() => createFactoredCallerProjection(large)(x), RangeError);
console.log("Factored and dense caller projections agree on three independent directions");
