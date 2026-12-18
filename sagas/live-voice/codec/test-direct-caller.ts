// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
import assert from "node:assert/strict";
import { createCallerProjection } from "./direct-caller.ts";

const n = 1024, h = 2304, size = 1 + n + h + n * h;
const buf = new Float64Array(size + 2);
buf[0] = buf[size + 1] = NaN;
const params = buf.subarray(1, size + 1);
assert.throws(() => createCallerProjection(params.subarray(1)), RangeError);
assert.throws(() => createCallerProjection(params), RangeError);
params[0] = 2;
params[size - 1] = Infinity;
assert.throws(() => createCallerProjection(params), RangeError);

// Feature 0 was 6 and 2 in training, target 0 was 8 and 2.
// With scale 2, unit ridge shrinks the displacement from 3 to 2.
params[1] = 4;
params[1 + n] = 5;
params[1 + n + h] = 2;
params[size - 1] = -4;
const project = createCallerProjection(params);
const summary = new Float32Array(n);
summary[0] = 6;
const a = project(summary);
assert.equal(a.length, h);
assert.equal(a[0], 7);
assert.equal(a[h - 1], 0);
summary[0] = 2;
summary[n - 1] = 0.5;
const b = project(summary);
assert.equal(b[0], 3);
assert.equal(b[h - 1], -1);
assert(b.subarray(1, h - 1).every(v => v === 0));
assert.equal(a[0], 7);
assert.throws(() => project(summary.subarray(1)), RangeError);
summary[0] = NaN;
assert.throws(() => project(summary), RangeError);
summary[0] = 4;
summary[n - 1] = 3e38;
assert.throws(() => project(summary), RangeError);
summary[n - 1] = 0;
assert.equal(project(summary)[0], 5);
