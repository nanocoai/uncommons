// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Browser benchmark for the Q4G64 kernels (served by bench-server.ts; open it in Chrome with WebGPU).
// 1) Correctness: GPU matvec / MoE vs FP32 references on deterministic tensors.
// 2) Bandwidth: one compute pass over a pool of distinct weight matrices (bigger than the GPU caches),
//    timed with GPU timestamps, reported as weight GB/s and a bandwidth-bound decode tok/s estimate.
// 3) Token: every Q4 matmul of one Inkling 2 Mini decode token in one pass (benchTokenMatmuls).
// Query: ?poolMiB=768&reps=5 (add &checkOnly for correctness only, &tokenOnly to skip the matvec/MoE sweeps,
// &expertSets=N for the number of distinct 128-expert stacks in the token benchmark, 573 MB each). Results go to <pre id="out"> and window.benchResult.

import {
	createDecodePipeline, createMatVecPipeline, createMoEPipeline, createXSumPipeline, dims, outputRows, subgroupsUsable, workgroupsFor,
	type DecodeOp, type GateUpOptions, type MatVecVariant, type Reduction,
} from "./kernels.ts";
import { dequantizeQ4, q4ByteLength, quantizeQ4, referenceMatVec, seededRandom, toF16Bits } from "./q4.ts";

const out = document.getElementById("out")!;
const log = (line: string) => { out.textContent += line + "\n"; };
const params = new URLSearchParams(location.search);
const POOL_MIB = Number(params.get("poolMiB") ?? 512);
const REPS = Number(params.get("reps") ?? 7);
const CHECK_ONLY = params.has("checkOnly");
const TOKEN_ONLY = params.has("tokenOnly");
const EXPERT_SETS = Math.max(1, Number(params.get("expertSets") ?? 2));
// Inkling 2 Mini decode reads ~3.4B (unique) to ~5.4B (looped re-reads) weights per token; at 4.5 bits/weight:
const GB_PER_TOKEN = { low: (3.4e9 * 4.5) / 8 / 1e9, high: (5.4e9 * 4.5) / 8 / 1e9 };

type Dev = { device: GPUDevice; info: GPUAdapterInfo; timestamps: boolean; subgroups: boolean; xsum: GPUComputePipeline };

async function setup(): Promise<Dev> {
	if (!navigator.gpu) throw new Error("WebGPU is not available in this browser");
	const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
	if (!adapter) throw new Error("No WebGPU adapter");
	const features = (["subgroups", "timestamp-query"] as GPUFeatureName[]).filter((f) => adapter.features.has(f));
	const device = await adapter.requestDevice({
		requiredFeatures: features,
		requiredLimits: { maxBufferSize: adapter.limits.maxBufferSize, maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize },
	});
	device.addEventListener("uncapturederror", (e) => log(`GPU ERROR: ${(e as GPUUncapturedErrorEvent).error.message}`));
	return { device, info: adapter.info, timestamps: device.features.has("timestamp-query"), subgroups: subgroupsUsable(device, adapter.info), xsum: createXSumPipeline(device) };
}

function storage(device: GPUDevice, data: ArrayBufferView | number): GPUBuffer {
	const size = typeof data === "number" ? data : data.byteLength;
	const buffer = device.createBuffer({ size: Math.max(16, Math.ceil(size / 4) * 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
	if (typeof data !== "number") device.queue.writeBuffer(buffer, 0, data.buffer, data.byteOffset, data.byteLength);
	return buffer;
}

function uniform(device: GPUDevice, values: Uint32Array): GPUBuffer {
	const buffer = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
	device.queue.writeBuffer(buffer, 0, values);
	return buffer;
}

async function readFloats(device: GPUDevice, src: GPUBuffer, count: number): Promise<Float32Array> {
	const staging = device.createBuffer({ size: count * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(src, 0, staging, 0, count * 4);
	device.queue.submit([enc.finish()]);
	await staging.mapAsync(GPUMapMode.READ);
	const result = new Float32Array(staging.getMappedRange().slice(0));
	staging.destroy();
	return result;
}

function maxAbsDiff(a: Float32Array, b: Float32Array): number {
	let m = 0;
	for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i]! - b[i]!));
	return m;
}
const rms = (a: Float32Array) => Math.sqrt(a.reduce((s, v) => s + v * v, 0) / a.length);

function randomTensor(rand: () => number, n: number, scale: number): Float32Array {
	const t = new Float32Array(n);
	for (let i = 0; i < n; i++) t[i] = (rand() * 2 - 1) * scale;
	return t;
}

/** x buffer plus its per-32 sums, computed on the GPU the way a decode step would. */
function inputVector(dev: Dev, x: Float32Array, enc: GPUCommandEncoder) {
	const xBuf = storage(dev.device, x);
	return { xBuf, xsum: xsumPass(dev, enc, xBuf, x.length) };
}

function allVariants(dev: Dev): MatVecVariant[] {
	const reductions: Reduction[] = dev.subgroups ? ["subgroup", "workgroup"] : ["workgroup"];
	return reductions.flatMap((reduce) => (["vec4", "u32"] as const).flatMap((load) => ([1, 2, 4] as const).map((rowsPerLane) => ({ load, rowsPerLane, reduce }))));
}
const label = (v: MatVecVariant) => `${v.load}/R${v.rowsPerLane}/${v.reduce}`;

async function checkMatVec(dev: Dev, rows: number, cols: number, v: MatVecVariant) {
	const { device } = dev;
	const rand = seededRandom(rows * 7919 + cols);
	const w = randomTensor(rand, rows * cols, 0.05);
	const x = randomTensor(rand, cols, 1);
	const q = quantizeQ4(w, rows, cols);
	const y = storage(device, rows * 4);
	const pipeline = createMatVecPipeline(device, v);
	const enc = device.createCommandEncoder();
	const { xBuf, xsum } = inputVector(dev, x, enc);
	const pass = enc.beginComputePass();
	pass.setPipeline(pipeline);
	pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
		{ binding: 0, resource: { buffer: storage(device, q.qweight) } }, { binding: 1, resource: { buffer: storage(device, q.scaleBias) } },
		{ binding: 2, resource: { buffer: xBuf } }, { binding: 3, resource: { buffer: xsum } }, { binding: 4, resource: { buffer: y } },
		{ binding: 5, resource: { buffer: uniform(device, dims(rows, cols)) } },
	] }));
	pass.dispatchWorkgroups(workgroupsFor(rows, v));
	pass.end();
	device.queue.submit([enc.finish()]);
	const gpu = await readFloats(device, y, rows);
	const refQ = referenceMatVec(dequantizeQ4(q), rows, cols, x);
	const ref32 = referenceMatVec(w, rows, cols, x);
	return {
		kind: "matvec", shape: `${rows}x${cols}`, variant: label(v),
		maxAbsErr: maxAbsDiff(gpu, refQ), quantizationRmsErr: rms(refQ.map((r, i) => r - ref32[i]!)), outputRms: rms(ref32),
	};
}

async function checkMoE(dev: Dev, experts: number, rows: number, cols: number, topk: number, v: MatVecVariant) {
	const { device } = dev;
	const rand = seededRandom(experts * 31 + topk);
	const w = randomTensor(rand, experts * rows * cols, 0.05);
	const x = randomTensor(rand, cols, 1);
	const q = quantizeQ4(w, experts * rows, cols);
	const ids = new Uint32Array(topk).map((_, j) => (j * 7 + 3) % experts);
	const raw = Array.from({ length: topk }, () => rand() + 0.1);
	const total = raw.reduce((a, b) => a + b, 0);
	const gates = new Float32Array(raw.map((r) => r / total));
	const y = storage(device, rows * 4);
	const pipeline = createMoEPipeline(device, v);
	const enc = device.createCommandEncoder();
	const { xBuf, xsum } = inputVector(dev, x, enc);
	const pass = enc.beginComputePass();
	pass.setPipeline(pipeline);
	pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
		{ binding: 0, resource: { buffer: storage(device, q.qweight) } }, { binding: 1, resource: { buffer: storage(device, q.scaleBias) } },
		{ binding: 2, resource: { buffer: xBuf } }, { binding: 3, resource: { buffer: xsum } }, { binding: 4, resource: { buffer: y } },
		{ binding: 5, resource: { buffer: uniform(device, dims(rows, cols, topk)) } },
		{ binding: 6, resource: { buffer: storage(device, ids) } }, { binding: 7, resource: { buffer: storage(device, gates) } },
	] }));
	pass.dispatchWorkgroups(workgroupsFor(rows, v));
	pass.end();
	device.queue.submit([enc.finish()]);
	const gpu = await readFloats(device, y, rows);
	const deq = dequantizeQ4(q);
	const refQ = new Float32Array(rows);
	const ref32 = new Float32Array(rows);
	for (let j = 0; j < topk; j++) {
		const off = ids[j]! * rows * cols;
		const a = referenceMatVec(deq.subarray(off, off + rows * cols), rows, cols, x);
		const b = referenceMatVec(w.subarray(off, off + rows * cols), rows, cols, x);
		for (let n = 0; n < rows; n++) { refQ[n]! += gates[j]! * a[n]!; ref32[n]! += gates[j]! * b[n]!; }
	}
	return {
		kind: "moe", shape: `E${experts} top${topk} ${rows}x${cols}`, variant: label(v),
		maxAbsErr: maxAbsDiff(gpu, refQ), quantizationRmsErr: rms(refQ.map((r, i) => r - ref32[i]!)), outputRms: rms(ref32),
	};
}

/** Records one dispatch of `op`; `b` maps binding numbers to buffers (see decodeWGSL). */
function encodeOp(dev: Dev, pass: GPUComputePassEncoder, pipeline: GPUComputePipeline, op: DecodeOp, v: MatVecVariant, rows: number, topk: number, b: { [binding: number]: GPUBuffer }) {
	pass.setPipeline(pipeline);
	pass.setBindGroup(0, dev.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: Object.entries(b).map(([k, buffer]) => ({ binding: Number(k), resource: { buffer } })) }));
	pass.dispatchWorkgroups(workgroupsFor(outputRows(op, rows, topk), v));
}

function xsumPass(dev: Dev, enc: GPUCommandEncoder, xBuf: GPUBuffer, length: number): GPUBuffer {
	const xsum = storage(dev.device, (length / 32) * 4);
	const pass = enc.beginComputePass();
	pass.setPipeline(dev.xsum);
	pass.setBindGroup(0, dev.device.createBindGroup({ layout: dev.xsum.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: xBuf } }, { binding: 1, resource: { buffer: xsum } }] }));
	pass.dispatchWorkgroups(Math.ceil(length / 32 / 64));
	pass.end();
	return xsum;
}

const silu = (g: number) => g / (1 + Math.exp(-g));
const sigmoid = (g: number) => 1 / (1 + Math.exp(-g));

/** y0 + W·x through matvecAdd (the residual add folded into the projection). */
async function checkMatVecAdd(dev: Dev, rows: number, cols: number, v: MatVecVariant) {
	const { device } = dev;
	const rand = seededRandom(rows * 104729 + cols);
	const w = randomTensor(rand, rows * cols, 0.05);
	const x = randomTensor(rand, cols, 1);
	const y0 = randomTensor(rand, rows, 1);
	const q = quantizeQ4(w, rows, cols);
	const y = storage(device, y0);
	const enc = device.createCommandEncoder();
	const { xBuf, xsum } = inputVector(dev, x, enc);
	const pass = enc.beginComputePass();
	encodeOp(dev, pass, createDecodePipeline(device, v, "matvecAdd"), "matvecAdd", v, rows, 0, {
		0: storage(device, q.qweight), 1: storage(device, q.scaleBias), 2: xBuf, 3: xsum, 4: y, 5: uniform(device, dims(rows, cols)),
	});
	pass.end();
	device.queue.submit([enc.finish()]);
	const gpu = await readFloats(device, y, rows);
	const ref = referenceMatVec(dequantizeQ4(q), rows, cols, x).map((r, i) => r + y0[i]!);
	return { kind: "matvecAdd", shape: `${rows}x${cols}`, variant: label(v), maxAbsErr: maxAbsDiff(gpu, ref), outputRms: rms(ref) };
}

const softcap = (x: number, c = 0) => (c > 0 ? c * Math.tanh(x / c) : x);

/**
 * One routed SwiGLU FFN step: h_j = silu(Wg[e_j]·x) ⊙ (Wu[e_j]·x), then y = y0 + Σ_j g_j·Wd[e_j]·h_j,
 * with the down projection only when inter is a multiple of 64 (it is that matrix's input width).
 * `opts` selects the interleaved gate/up stack (bound as both weight streams) and the gate/up softcaps;
 * capped cases use larger weights so the caps actually bend the values.
 */
async function checkExperts(dev: Dev, experts: number, inter: number, hidden: number, topk: number, v: MatVecVariant, opts: GateUpOptions = {}) {
	const { device } = dev;
	const rand = seededRandom(experts * 131 + inter * 7 + topk);
	const scale = opts.gateCap || opts.upCap ? 0.5 : 0.05;
	const wg = randomTensor(rand, experts * inter * hidden, scale);
	const wu = randomTensor(rand, experts * inter * hidden, scale);
	const interleaved = opts.layout === "interleaved";
	const x = randomTensor(rand, hidden, 1);
	const ids = new Uint32Array(topk).map((_, j) => (j * 5 + 2) % experts);
	const raw = Array.from({ length: topk }, () => rand() + 0.1);
	const gates = new Float32Array(raw.map((r) => r / raw.reduce((a, b) => a + b, 0)));
	// Interleaved: one [E·2·inter, hidden] stack, each expert's gate rows then its up rows.
	const stacked = new Float32Array(interleaved ? 2 * experts * inter * hidden : 0);
	for (let e = 0; interleaved && e < experts; e++) {
		stacked.set(wg.subarray(e * inter * hidden, (e + 1) * inter * hidden), e * 2 * inter * hidden);
		stacked.set(wu.subarray(e * inter * hidden, (e + 1) * inter * hidden), (e * 2 + 1) * inter * hidden);
	}
	const qs = interleaved ? quantizeQ4(stacked, 2 * experts * inter, hidden) : undefined;
	const qg = qs ?? quantizeQ4(wg, experts * inter, hidden);
	const qu = qs ?? quantizeQ4(wu, experts * inter, hidden);
	const h = storage(device, topk * inter * 4);
	const idsBuf = storage(device, ids);
	const enc = device.createCommandEncoder();
	const { xBuf, xsum } = inputVector(dev, x, enc);
	let pass = enc.beginComputePass();
	const gW = storage(device, qg.qweight);
	const gSB = storage(device, qg.scaleBias);
	encodeOp(dev, pass, createDecodePipeline(device, v, "expertGateUp", opts), "expertGateUp", v, inter, topk, {
		0: gW, 1: gSB, 2: xBuf, 3: xsum, 4: h, 5: uniform(device, dims(inter, hidden, topk)),
		6: idsBuf, 8: qs ? gW : storage(device, qu.qweight), 9: qs ? gSB : storage(device, qu.scaleBias),
	});
	pass.end();
	const withDown = inter % 64 === 0;
	const wd = withDown ? randomTensor(rand, experts * hidden * inter, 0.05) : new Float32Array(0);
	const qd = withDown ? quantizeQ4(wd, experts * hidden, inter) : undefined;
	const y0 = randomTensor(rand, hidden, 1);
	const y = storage(device, y0);
	if (qd) {
		const hsum = xsumPass(dev, enc, h, topk * inter);
		pass = enc.beginComputePass();
		encodeOp(dev, pass, createDecodePipeline(device, v, "expertDown"), "expertDown", v, hidden, topk, {
			0: storage(device, qd.qweight), 1: storage(device, qd.scaleBias), 2: h, 3: hsum, 4: y, 5: uniform(device, dims(hidden, inter, topk)),
			6: idsBuf, 7: storage(device, gates),
		});
		pass.end();
	}
	device.queue.submit([enc.finish()]);
	const gpuH = await readFloats(device, h, topk * inter);
	const dg = dequantizeQ4(qg);
	const du = qs ? dg : dequantizeQ4(qu);
	const refH = new Float32Array(topk * inter);
	for (let j = 0; j < topk; j++) {
		const gOff = (interleaved ? 2 * ids[j]! : ids[j]!) * inter * hidden;
		const uOff = interleaved ? gOff + inter * hidden : gOff;
		const g = referenceMatVec(dg.subarray(gOff, gOff + inter * hidden), inter, hidden, x);
		const u = referenceMatVec(du.subarray(uOff, uOff + inter * hidden), inter, hidden, x);
		for (let n = 0; n < inter; n++) {
			refH[j * inter + n] = opts.activation === "situ"
				? softcap(g[n]!, opts.gateCap) * sigmoid(g[n]!) * softcap(u[n]!, opts.upCap)
				: silu(softcap(g[n]!, opts.gateCap)) * softcap(u[n]!, opts.upCap);
		}
	}
	let maxAbsErr = maxAbsDiff(gpuH, refH);
	if (qd) {
		const gpuY = await readFloats(device, y, hidden);
		const dd = dequantizeQ4(qd);
		const refY = Float32Array.from(y0);
		for (let j = 0; j < topk; j++) {
			const off = ids[j]! * hidden * inter;
			const o = referenceMatVec(dd.subarray(off, off + hidden * inter), hidden, inter, refH.subarray(j * inter, (j + 1) * inter));
			for (let n = 0; n < hidden; n++) refY[n]! += gates[j]! * o[n]!;
		}
		maxAbsErr = Math.max(maxAbsErr, maxAbsDiff(gpuY, refY));
	}
	const tag = `${interleaved ? " interleaved" : ""}${opts.gateCap || opts.upCap ? ` caps ${opts.gateCap ?? 0}/${opts.upCap ?? 0}` : ""}${opts.activation === "situ" ? " situ" : ""}`;
	return { kind: withDown ? "expertFFN" : "expertGateUp", shape: `E${experts} top${topk} ${inter}x${hidden}${tag}`, variant: label(v), maxAbsErr, outputRms: rms(refH) };
}

type Record = (pass: GPUComputePassEncoder) => void;

/**
 * GPU time of one call of each `record`, in ms. Chrome rounds GPU timestamps (~0.1 ms), so a timed pass
 * repeats a record until it runs ~60 ms. The GPU is first kept busy ~250 ms so Apple GPUs reach full
 * clocks, and the records are timed round-robin so all variants see the same machine conditions.
 * Returns the best and median of REPS passes each (other work on the machine can only slow a pass down).
 */
async function timeInterleaved(dev: Dev, records: Record[]): Promise<{ best: number; median: number }[]> {
	const { device, timestamps } = dev;
	const run = async (record: Record, repeat: number, timed: boolean): Promise<number> => {
		const enc = device.createCommandEncoder();
		const qs = timed && timestamps ? device.createQuerySet({ type: "timestamp", count: 2 }) : undefined;
		const pass = enc.beginComputePass(qs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {});
		for (let i = 0; i < repeat; i++) record(pass);
		pass.end();
		let read: GPUBuffer | undefined;
		if (qs) {
			const resolve = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
			read = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
			enc.resolveQuerySet(qs, 0, 2, resolve, 0);
			enc.copyBufferToBuffer(resolve, 0, read, 0, 16);
		}
		const t0 = performance.now();
		device.queue.submit([enc.finish()]);
		await device.queue.onSubmittedWorkDone();
		let ms = performance.now() - t0;
		if (read) {
			await read.mapAsync(GPUMapMode.READ);
			const ts = new BigUint64Array(read.getMappedRange());
			const gpuMs = Number(ts[1]! - ts[0]!) / 1e6;
			read.destroy();
			if (gpuMs > 0) ms = gpuMs;
		}
		return ms;
	};
	const single = records.map(() => Infinity);
	const warmUntil = performance.now() + 250;
	while (performance.now() < warmUntil) {
		for (let i = 0; i < records.length; i++) single[i] = Math.min(single[i]!, await run(records[i]!, 1, false));
	}
	const repeats = single.map((ms) => Math.max(1, Math.ceil(60 / Math.max(ms, 0.01))));
	const times: number[][] = records.map(() => []);
	for (let r = 0; r < REPS; r++) {
		for (let i = 0; i < records.length; i++) times[i]!.push((await run(records[i]!, repeats[i]!, true)) / repeats[i]!);
	}
	return times.map((t) => {
		const sorted = [...t].sort((a, b) => a - b);
		return { best: sorted[0]!, median: sorted[Math.floor(sorted.length / 2)]! };
	});
}

const timePasses = async (dev: Dev, record: Record) => (await timeInterleaved(dev, [record]))[0]!;

function randomWeights(rows: number, cols: number, seed: number) {
	const rand = seededRandom(seed);
	const words = new Uint32Array((rows * cols) / 8);
	for (let i = 0; i < words.length; i++) words[i] = (rand() * 0x100000000) >>> 0;
	const sb = toF16Bits(0.004) | (toF16Bits(-0.03) << 16);
	return { words, scaleBias: new Uint32Array((rows * cols) / 64).fill(sb) };
}

async function benchMatVec(dev: Dev, rows: number, cols: number, variants: MatVecVariant[]) {
	const { device } = dev;
	const bytesEach = q4ByteLength(rows, cols);
	const count = Math.max(2, Math.floor((POOL_MIB * 1024 * 1024) / bytesEach));
	const { words, scaleBias } = randomWeights(rows, cols, rows + cols);
	const mats = Array.from({ length: count }, () => ({ q: storage(device, words), s: storage(device, scaleBias) }));
	const enc = device.createCommandEncoder();
	const { xBuf, xsum } = inputVector(dev, randomTensor(seededRandom(5), cols, 1), enc);
	device.queue.submit([enc.finish()]);
	// Separate outputs so consecutive dispatches have no false write-after-write dependency.
	const ys = mats.map(() => storage(device, rows * 4));
	const u = uniform(device, dims(rows, cols));
	const records: Record[] = variants.map((v) => {
		const pipeline = createMatVecPipeline(device, v);
		const binds = mats.map((m, i) => device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
			{ binding: 0, resource: { buffer: m.q } }, { binding: 1, resource: { buffer: m.s } }, { binding: 2, resource: { buffer: xBuf } },
			{ binding: 3, resource: { buffer: xsum } }, { binding: 4, resource: { buffer: ys[i]! } }, { binding: 5, resource: { buffer: u } },
		] }));
		return (pass) => {
			pass.setPipeline(pipeline);
			for (const b of binds) { pass.setBindGroup(0, b); pass.dispatchWorkgroups(workgroupsFor(rows, v)); }
		};
	});
	const timings = await timeInterleaved(dev, records);
	const results = variants.map((v, i) => {
		const t = timings[i]!;
		const gbps = (bytesEach * count) / (t.best / 1e3) / 1e9;
		return {
			shape: `${rows}x${cols}`, variant: label(v), matrices: count, poolGB: +((bytesEach * count) / 1e9).toFixed(3),
			usPerMatVec: +((t.best * 1e3) / count).toFixed(2), weightGBps: +gbps.toFixed(1),
			medianWeightGBps: +((bytesEach * count) / (t.median / 1e3) / 1e9).toFixed(1),
			decodeTokPerSecBound: { at3_4B: +(gbps / GB_PER_TOKEN.low).toFixed(1), at5_4B: +(gbps / GB_PER_TOKEN.high).toFixed(1) },
		};
	});
	for (const m of mats) { m.q.destroy(); m.s.destroy(); }
	for (const y of ys) y.destroy();
	return results;
}

async function benchMoE(dev: Dev, experts: number, rows: number, cols: number, topk: number, v: MatVecVariant) {
	const { device } = dev;
	const { words, scaleBias } = randomWeights(experts * rows, cols, 99);
	const qBuf = storage(device, words);
	const sBuf = storage(device, scaleBias);
	const enc = device.createCommandEncoder();
	const { xBuf, xsum } = inputVector(dev, randomTensor(seededRandom(7), cols, 1), enc);
	device.queue.submit([enc.finish()]);
	const y = storage(device, rows * 4);
	const pipeline = createMoEPipeline(device, v);
	const u = uniform(device, dims(rows, cols, topk));
	const gates = storage(device, new Float32Array(topk).fill(1 / topk));
	// Each call routes to different experts so repeated calls stream fresh weights.
	const calls = Math.max(1, Math.floor(experts / topk));
	const binds = Array.from({ length: calls }, (_, c) => device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
		{ binding: 0, resource: { buffer: qBuf } }, { binding: 1, resource: { buffer: sBuf } }, { binding: 2, resource: { buffer: xBuf } },
		{ binding: 3, resource: { buffer: xsum } }, { binding: 4, resource: { buffer: y } }, { binding: 5, resource: { buffer: u } },
		{ binding: 6, resource: { buffer: storage(device, new Uint32Array(topk).map((_, j) => (c * topk + j) % experts)) } },
		{ binding: 7, resource: { buffer: gates } },
	] }));
	const t = await timePasses(dev, (pass) => {
		pass.setPipeline(pipeline);
		for (const b of binds) { pass.setBindGroup(0, b); pass.dispatchWorkgroups(workgroupsFor(rows, v)); }
	});
	qBuf.destroy();
	sBuf.destroy();
	const touched = q4ByteLength(rows, cols) * topk * calls;
	return { experts, expertShape: `${rows}x${cols}`, topk, variant: label(v), calls, usPerMoECall: +((t.best * 1e3) / calls).toFixed(2), touchedWeightGBps: +(touched / (t.best / 1e3) / 1e9).toFixed(1), medianTouchedWeightGBps: +(touched / (t.median / 1e3) / 1e9).toFixed(1) };
}

/** Inkling 2 Mini text decoder shapes (thinkingmachines/Inkling-2-Mini config.json). */
const INKLING = { hidden: 2304, qDim: 24 * 128, kvDim: 8 * 128, experts: 128, topk: 8, inter: 1152, vocab: 201024, physicalLayers: 24 };
/** 6 prelude visits, layers 6–17 three times, 6 postlude visits. */
const INKLING_VISITS = [...range(0, 6), ...range(6, 18), ...range(6, 18), ...range(6, 18), ...range(18, 24)];
function range(from: number, to: number) { return Array.from({ length: to - from }, (_, i) => from + i); }

/**
 * Every Q4 matmul of one Inkling 2 Mini decode token, in one compute pass with the real data dependencies:
 * per visit QKV → Wo (+= hidden) → routed gate/up/SwiGLU → down (+= hidden), then the LM head; 48 visits.
 * Norms, RoPE, attention, the router and short convolutions are not included, so this is the matmul floor
 * of a token, not a decode rate. Attention weights are distinct per physical layer; the experts come from
 * `expertSets` stacks of 128 that the visits rotate through (all 24 stacks would need 13.8 GB).
 */
async function benchTokenMatmuls(dev: Dev, variants: MatVecVariant[], expertSets: number) {
	const { device } = dev;
	const I = INKLING;
	const qkvRows = I.qDim + 2 * I.kvDim;
	const weights = (rows: number, cols: number, seed: number) => { const w = randomWeights(rows, cols, seed); return { q: storage(device, w.words), s: storage(device, w.scaleBias) }; };
	const attn = range(0, I.physicalLayers).map((l) => ({ qkv: weights(qkvRows, I.hidden, 10 + l), o: weights(I.hidden, I.qDim, 50 + l) }));
	const sets = range(0, expertSets).map((e) => ({ gate: weights(I.experts * I.inter, I.hidden, 100 + e), up: weights(I.experts * I.inter, I.hidden, 200 + e), down: weights(I.experts * I.hidden, I.inter, 300 + e) }));
	const lmHead = weights(I.vocab, I.hidden, 7);
	const hidden = storage(device, randomTensor(seededRandom(3), I.hidden, 0.1));
	const qkv = storage(device, qkvRows * 4);
	const logits = storage(device, I.vocab * 4);
	const h = storage(device, I.topk * I.inter * 4);
	const sums = { hidden: storage(device, (I.hidden / 32) * 4), attn: storage(device, (I.qDim / 32) * 4), h: storage(device, ((I.topk * I.inter) / 32) * 4) };
	const gates = storage(device, new Float32Array(I.topk).fill(1 / I.topk));
	let dispatches = 0;
	const u = { qkv: uniform(device, dims(qkvRows, I.hidden)), o: uniform(device, dims(I.hidden, I.qDim)), gateUp: uniform(device, dims(I.inter, I.hidden, I.topk)), down: uniform(device, dims(I.hidden, I.inter, I.topk)), lm: uniform(device, dims(I.vocab, I.hidden)) };
	const bind = (p: GPUComputePipeline, entries: [number, GPUBufferBinding][]) => device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: entries.map(([binding, resource]) => ({ binding, resource })) });
	const attnOut: GPUBufferBinding = { buffer: qkv, offset: 0, size: I.qDim * 4 };
	// Each visit routes to 8 experts that no recent visit has read.
	const ids = INKLING_VISITS.map((_, visit) => storage(device, new Uint32Array(I.topk).map((_, j) => (visit * I.topk + j) % I.experts)));
	const records: Record[] = variants.map((v) => {
		const pipes = { matvec: createDecodePipeline(device, v, "matvec"), add: createDecodePipeline(device, v, "matvecAdd"), gateUp: createDecodePipeline(device, v, "expertGateUp"), down: createDecodePipeline(device, v, "expertDown") };
		const steps: { p: GPUComputePipeline; b: GPUBindGroup; groups: number }[] = [];
		const xsumStep = (x: GPUBufferBinding, out: GPUBuffer, n: number) => steps.push({ p: dev.xsum, b: bind(dev.xsum, [[0, x], [1, { buffer: out }]]), groups: Math.ceil(n / 32 / 64) });
		INKLING_VISITS.forEach((layer, visit) => {
			const a = attn[layer]!;
			const e = sets[visit % expertSets]!;
			xsumStep({ buffer: hidden }, sums.hidden, I.hidden);
			steps.push({ p: pipes.matvec, b: bind(pipes.matvec, [[0, { buffer: a.qkv.q }], [1, { buffer: a.qkv.s }], [2, { buffer: hidden }], [3, { buffer: sums.hidden }], [4, { buffer: qkv }], [5, { buffer: u.qkv }]]), groups: workgroupsFor(qkvRows, v) });
			xsumStep(attnOut, sums.attn, I.qDim);
			steps.push({ p: pipes.add, b: bind(pipes.add, [[0, { buffer: a.o.q }], [1, { buffer: a.o.s }], [2, attnOut], [3, { buffer: sums.attn }], [4, { buffer: hidden }], [5, { buffer: u.o }]]), groups: workgroupsFor(I.hidden, v) });
			xsumStep({ buffer: hidden }, sums.hidden, I.hidden);
			steps.push({ p: pipes.gateUp, b: bind(pipes.gateUp, [[0, { buffer: e.gate.q }], [1, { buffer: e.gate.s }], [2, { buffer: hidden }], [3, { buffer: sums.hidden }], [4, { buffer: h }], [5, { buffer: u.gateUp }], [6, { buffer: ids[visit]! }], [8, { buffer: e.up.q }], [9, { buffer: e.up.s }]]), groups: workgroupsFor(outputRows("expertGateUp", I.inter, I.topk), v) });
			xsumStep({ buffer: h }, sums.h, I.topk * I.inter);
			steps.push({ p: pipes.down, b: bind(pipes.down, [[0, { buffer: e.down.q }], [1, { buffer: e.down.s }], [2, { buffer: h }], [3, { buffer: sums.h }], [4, { buffer: hidden }], [5, { buffer: u.down }], [6, { buffer: ids[visit]! }], [7, { buffer: gates }]]), groups: workgroupsFor(I.hidden, v) });
		});
		xsumStep({ buffer: hidden }, sums.hidden, I.hidden);
		steps.push({ p: pipes.matvec, b: bind(pipes.matvec, [[0, { buffer: lmHead.q }], [1, { buffer: lmHead.s }], [2, { buffer: hidden }], [3, { buffer: sums.hidden }], [4, { buffer: logits }], [5, { buffer: u.lm }]]), groups: workgroupsFor(I.vocab, v) });
		dispatches = steps.length;
		return (pass) => { for (const s of steps) { pass.setPipeline(s.p); pass.setBindGroup(0, s.b); pass.dispatchWorkgroups(s.groups); } };
	});
	const timings = await timeInterleaved(dev, records);
	const perVisit = q4ByteLength(qkvRows, I.hidden) + q4ByteLength(I.hidden, I.qDim) + I.topk * (2 * q4ByteLength(I.inter, I.hidden) + q4ByteLength(I.hidden, I.inter));
	const bytes = INKLING_VISITS.length * perVisit + q4ByteLength(I.vocab, I.hidden);
	for (const a of attn) for (const m of [a.qkv, a.o]) { m.q.destroy(); m.s.destroy(); }
	for (const e of sets) for (const m of [e.gate, e.up, e.down]) { m.q.destroy(); m.s.destroy(); }
	lmHead.q.destroy(); lmHead.s.destroy();
	return variants.map((v, i) => {
		const t = timings[i]!;
		return {
			variant: label(v), visits: INKLING_VISITS.length, dispatches, expertSets, gbPerToken: +(bytes / 1e9).toFixed(3),
			msPerToken: +t.best.toFixed(3), medianMsPerToken: +t.median.toFixed(3), weightGBps: +(bytes / (t.best / 1e3) / 1e9).toFixed(1),
			matmulTokPerSecCeiling: +(1e3 / t.best).toFixed(1), medianMatmulTokPerSecCeiling: +(1e3 / t.median).toFixed(1),
		};
	});
}

async function runBenchmark(dev: Dev) {
	const env = { vendor: dev.info.vendor, architecture: dev.info.architecture, userAgent: navigator.userAgent, subgroups: dev.subgroups, gpuTimestamps: dev.timestamps, poolMiB: POOL_MIB, reps: REPS };
	log(`adapter: ${env.vendor} ${env.architecture} · subgroups=${env.subgroups} · timestamps=${env.gpuTimestamps}`);
	const variants = allVariants(dev);
	const correctness = [];
	for (const [rows, cols] of [[64, 256], [2050, 2048], [3072, 3072]] as const) {
		for (const v of variants) {
			const r = await checkMatVec(dev, rows, cols, v);
			correctness.push(r);
			log(`check ${r.kind} ${r.shape} ${r.variant}: max|gpu-ref|=${r.maxAbsErr.toExponential(2)} (q4 rms err ${r.quantizationRmsErr.toExponential(2)} of rms ${r.outputRms.toFixed(3)})`);
		}
	}
	for (const v of variants.filter((x) => x.load === "vec4")) {
		const r = await checkMoE(dev, 16, 514, 2048, 8, v);
		correctness.push(r);
		log(`check ${r.kind} ${r.shape} ${r.variant}: max|gpu-ref|=${r.maxAbsErr.toExponential(2)}`);
	}
	for (const v of variants) {
		for (const r of [
			await checkMatVecAdd(dev, 2050, 2048, v), await checkExperts(dev, 16, 192, 512, 4, v), await checkExperts(dev, 8, 66, 256, 3, v),
			await checkExperts(dev, 16, 192, 512, 4, v, { layout: "interleaved", gateCap: 4, upCap: 25 }),
			await checkExperts(dev, 16, 192, 512, 4, v, { layout: "interleaved", gateCap: 4, upCap: 25, activation: "situ" }),
			await checkExperts(dev, 8, 66, 256, 3, v, { layout: "interleaved" }),
		]) {
			correctness.push(r);
			log(`check ${r.kind} ${r.shape} ${r.variant}: max|gpu-ref|=${r.maxAbsErr.toExponential(2)}`);
		}
	}
	const best = dev.subgroups ? "subgroup" : "workgroup";
	if (CHECK_ONLY) {
		const passed = correctness.every((c) => c.maxAbsErr < 1e-2);
		log(`correctness ${passed ? "PASSED" : "FAILED"}`);
		(window as unknown as { benchResult: unknown }).benchResult = { env, correctness, passed };
		return;
	}
	const benchVariants = variants.filter((v) => v.reduce === best || (v.load === "vec4" && v.rowsPerLane === 2));
	const bandwidth = [];
	for (const [rows, cols] of TOKEN_ONLY ? [] : [[2048, 2048], [3072, 3072], [8192, 3072], [3072, 8192], [16384, 4096]] as const) {
		for (const r of await benchMatVec(dev, rows, cols, benchVariants)) {
			bandwidth.push(r);
			log(`bench matvec ${r.shape} ${r.variant}: best ${r.weightGBps} GB/s (median ${r.medianWeightGBps}) · ${r.usPerMatVec} µs · bound ${r.decodeTokPerSecBound.at5_4B}–${r.decodeTokPerSecBound.at3_4B} tok/s`);
		}
	}
	const moeVariant: MatVecVariant = { load: "vec4", rowsPerLane: 2, reduce: best };
	const moe = [];
	for (const topk of TOKEN_ONLY ? [] : [2, 4, 8]) {
		const r = await benchMoE(dev, 64, 1024, 3072, topk, moeVariant);
		moe.push(r);
		log(`bench moe E64 ${r.expertShape} top${topk} ${r.variant}: ${r.usPerMoECall} µs/call · best ${r.touchedWeightGBps} GB/s (median ${r.medianTouchedWeightGBps})`);
	}
	const token = await benchTokenMatmuls(dev, ([1, 2] as const).map((rowsPerLane) => ({ load: "vec4", rowsPerLane, reduce: best })), EXPERT_SETS);
	for (const r of token) {
		log(`bench Inkling 2 Mini token matmuls ${r.variant}: ${r.msPerToken} ms (median ${r.medianMsPerToken}) for ${r.gbPerToken} GB in ${r.dispatches} dispatches · ${r.weightGBps} GB/s · matmul ceiling ${r.matmulTokPerSecCeiling} tok/s (median ${r.medianMatmulTokPerSecCeiling})`);
	}
	const passed = correctness.every((c) => c.maxAbsErr < 1e-2);
	const result = { env, correctness, bandwidth, moe, token, passed };
	log(`correctness ${passed ? "PASSED" : "FAILED"} (GPU vs FP32 reference on the dequantized weights, max abs err < 1e-2)`);
	(window as unknown as { benchResult: unknown }).benchResult = result;
	log(JSON.stringify(result));
}

async function main() {
	if (!Number.isFinite(POOL_MIB) || POOL_MIB <= 0 || !Number.isSafeInteger(REPS) || REPS < 1) {
		throw new RangeError("poolMiB must be positive and reps must be a positive integer");
	}
	const dev = await setup();
	try {
		await runBenchmark(dev);
	} finally {
		dev.device.destroy();
	}
}

main().catch((error) => {
	log(`ERROR: ${error instanceof Error ? error.message : String(error)}`);
	(window as unknown as { benchResult: unknown }).benchResult = { error: String(error) };
});
