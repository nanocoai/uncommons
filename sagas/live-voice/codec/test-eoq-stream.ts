// SPDX-License-Identifier: MIT
import { createEoqDetector } from "./eoq-detector.ts";
import { createEoqStream } from "./eoq-stream.ts";
import {readFileSync} from "node:fs";
import assert from "node:assert/strict";

const output = (detector: ReturnType<typeof createEoqDetector>, pairs: number[][]) =>
	pairs.map(([p,e],i)=>detector.step(i+1,p!,e!)).filter(Boolean);
const strong = [0.75,1], weak = [0.45,0.9], end = [0.01,0.72];
const d = createEoqDetector();
assert.throws(()=>createEoqDetector({draft:0.8,send:0.7}),RangeError);
assert.throws(()=>d.step(0,1,1),RangeError);
assert.throws(()=>d.step(2,1,1),RangeError);
for (const x of [NaN, Infinity, -1, 1.01]) {
	assert.throws(()=>d.step(1,x,0),RangeError);
	assert.throws(()=>d.step(1,0,x),RangeError);
}
assert.deepEqual(output(d,[end,end,weak,end,end]),[]);
d.reset();
assert.deepEqual(output(d,[strong,end,weak,end,end]),[
	{type:"draft",first:0,end:1,observed:2},
	{type:"send",first:0,end:1,observed:5},
]);
d.reset();
const expected = [
	{type:"draft",first:1,end:3,observed:4},
	{type:"cancel",observed:6},
	{type:"draft",first:1,end:6,observed:7},
	{type:"send",first:1,end:6,observed:9},
	{type:"draft",first:11,end:12,observed:13},
	{type:"send",first:11,end:12,observed:14},
];
const sample=[end,weak,weak,[0,0.47],weak,weak,[0,0.47],end,end,end,end,strong,end,end];
assert.deepEqual(output(d,sample),expected);
d.reset();assert.deepEqual(output(d,sample),expected);
d.reset();
assert.throws(()=>d.read(new Float32Array(6)),RangeError);
assert.throws(()=>d.read(Float32Array.of(1,NaN,1)),RangeError);
d.read(Float32Array.of(20,0,-20));
assert.throws(()=>d.read(new Float32Array(3)),RangeError);
assert.deepEqual(d.read(Float32Array.of(-20,0,-20,-20,0,20)),{type:"draft",first:0,end:1,observed:2});
assert.deepEqual(d.read(Float32Array.of(-20,0,-20,20,0,-20,-20,0,20)),{type:"send",first:0,end:1,observed:3});
d.reset();
// Optional path to pack_4ecd2a238744/eoq_stream_v1_fp16.safetensors.
async function run(weights?: string) {
	await assert.rejects(createEoqStream(new Uint8Array(6)), RangeError);
	if (!weights) return;
	const bytes = new Uint8Array(readFileSync(weights));
	const head = await createEoqStream(bytes);
	bytes[bytes.length - 1] = bytes[bytes.length - 1]! ^ 1;
	await assert.rejects(createEoqStream(bytes), /digest/);
	const data = Float32Array.from({ length: 12 * 3506 }, (_, i) => Math.sin(i * 0.37));
	const now = head.read(data);
	assert.equal(now.reused, 0);
	assert.equal(now.logits.length, 36);
	assert.ok(now.logits.every(Number.isFinite));
	const expected = now.logits.slice();
	now.logits.fill(NaN);
	const padded = new Float32Array(12 * 3508);
	for (let i = 0; i < 12; i++) padded.set(data.subarray(3506 * i, 3506 * (i + 1)), 3508 * i);
	assert.deepEqual(head.read(padded, 3508), { reused: 12, logits: expected });
	padded[3506] = 1;
	assert.throws(() => head.read(padded, 3508), RangeError);
	assert.throws(() => head.read(data.subarray(1)), RangeError);
	data[3506 * 6] = NaN;
	assert.throws(() => head.read(data), /Invalid/);
	data[3506 * 6] = 0.375;
	const edited = head.read(data);
	assert.equal(edited.reused, 6);
	head.reset();
	const fresh = head.read(data);
	assert.equal(fresh.reused, 0);
	assert.deepEqual(fresh.logits, edited.logits);
	assert.equal(head.read(data.subarray(0, 3 * 3506)).reused, 3);
	assert.deepEqual(head.read(data), { reused: 3, logits: fresh.logits });
	head.reset();
}
await run(process.argv[2]);
