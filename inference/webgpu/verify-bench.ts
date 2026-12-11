// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Browser benchmark for the multi-token verify kernels in verify.ts (served by verify-server.ts).
// 1) Correctness: batched dense matvec and a routed SwiGLU MoE FFN vs FP32 references on dequantized weights.
// 2) Cost of one target verify step over T = K+1 tokens at the real Inkling 2 Mini text shapes: every Q4
//    matmul of 48 visits (QKV, Wo, expert gate/up/down over the union of the T tokens' experts, combine)
//    plus the LM head, in one compute pass. Routing is either "same" (all T tokens pick the same 8 experts,
//    the best case) or "random" (independent top-8 of 128 per token, close to the worst case).
// Excluded: attention over the KV cache, norms, RoPE, router, convolutions, the drafter and the argmax.
// Query: ?reps=7&expertSets=4&rows=2&act=f32&checkOnly (rows = rows per 32-lane row-block: 1, 2 or 4;
// act=q8 times the int8-input variant, which changes numerics). Both input paths are always checked. Results go to <pre id="out">, window.benchResult, and POST /result.

import { createMatVecPipeline, createXSumPipeline, dims, subgroupsUsable, workgroupsFor } from "./kernels.ts";
import { dequantizeQ4, fromF16Bits, q4ByteLength, quantizeQ4, referenceMatVec, seededRandom, toF16Bits, type Q4Matrix } from "./q4.ts";
import {
	batchDims, batchWorkgroupsFor, buildRouting, createBatchMatVecPipeline, createCombinePipeline, createQuantizeX8Pipeline, denseSlots,
	type BatchVariant,
} from "./verify.ts";

const out = document.getElementById("out")!;
const log = (line: string) => { out.textContent += line + "\n"; };
const params = new URLSearchParams(location.search);
const REPS = Number(params.get("reps") ?? 7);
const EXPERT_SETS = Number(params.get("expertSets") ?? 4);
const CHECK_ONLY = params.has("checkOnly");
const ROWS = Number(params.get("rows") ?? 2) as 1 | 2 | 4;
const INT8 = params.get("act") === "q8";

// Inkling 2 Mini text model (same shapes as the ?tokenOnly benchmark in bench.ts).
const H = 2304, QKV = 5120, ATTN = 3072, E = 128, TOPK = 8, INTER = 1152, VOCAB = 201024;
const PHYSICAL = 24;
const VISITS = [...Array(6).keys(), ...[0, 1, 2].flatMap(() => Array.from({ length: 12 }, (_, i) => 6 + i)), ...Array.from({ length: 6 }, (_, i) => 18 + i)];
const MAX_T = 9;

type Dev = { device: GPUDevice; info: GPUAdapterInfo; xsum: GPUComputePipeline; q8: GPUComputePipeline; combine: GPUComputePipeline; errors: string[] };

async function setup(): Promise<Dev> {
	if (!navigator.gpu) throw new Error("WebGPU is not available in this browser");
	const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
	if (!adapter) throw new Error("No WebGPU adapter");
	for (const f of ["subgroups", "timestamp-query"] as GPUFeatureName[]) if (!adapter.features.has(f)) throw new Error(`Adapter lacks ${f}`);
	const device = await adapter.requestDevice({
		requiredFeatures: ["subgroups", "timestamp-query"] as GPUFeatureName[],
		requiredLimits: { maxBufferSize: adapter.limits.maxBufferSize, maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxStorageBuffersPerShaderStage: Math.min(10, adapter.limits.maxStorageBuffersPerShaderStage) },
	});
	if (!subgroupsUsable(device, adapter.info)) throw new Error("verify kernels need 32-lane subgroups");
	const errors: string[] = [];
	device.addEventListener("uncapturederror", (e) => { const m = (e as GPUUncapturedErrorEvent).error.message; errors.push(m); log(`GPU ERROR: ${m}`); });
	return { device, info: adapter.info, xsum: createXSumPipeline(device), q8: createQuantizeX8Pipeline(device), combine: createCombinePipeline(device), errors };
}

function storage(device: GPUDevice, data: ArrayBufferView | number): GPUBuffer {
	const size = typeof data === "number" ? data : data.byteLength;
	const buffer = device.createBuffer({ size: Math.max(16, Math.ceil(size / 4) * 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
	if (typeof data !== "number") device.queue.writeBuffer(buffer, 0, data.buffer, data.byteOffset, data.byteLength);
	return buffer;
}

function uniform(device: GPUDevice, values: Uint32Array): GPUBuffer {
	const buffer = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
	device.queue.writeBuffer(buffer, 0, values.buffer, values.byteOffset, values.byteLength);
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

const randomTensor = (rand: () => number, n: number, scale: number) => Float32Array.from({ length: n }, () => (rand() * 2 - 1) * scale);
const silu = (v: number) => v / (1 + Math.exp(-v));
const bind = (device: GPUDevice, p: GPUComputePipeline, buffers: GPUBuffer[]) =>
	device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })) });

type Step = (pass: GPUComputePassEncoder) => void;

/** Kernel inputs for `rows` rows of width `cols` in x: f32 X + XSum, or int8 Xq + XD (scale, sum) per 32 inputs. */
type Input = { a: GPUBuffer; b: GPUBuffer; prep: Step };
function prepInput(dev: Dev, x: GPUBuffer, rows: number, cols: number, int8: boolean): Input {
	const groups = (rows * cols) / 32;
	const [a, b, p] = int8 ? [storage(dev.device, groups * 32), storage(dev.device, groups * 8), dev.q8] : [x, storage(dev.device, groups * 4), dev.xsum];
	const group = bind(dev.device, p, int8 ? [x, a, b] : [x, b]);
	return { a, b, prep: (pass) => { pass.setPipeline(p); pass.setBindGroup(0, group); pass.dispatchWorkgroups(Math.ceil(groups / 64)); } };
}

function matStep(dev: Dev, v: BatchVariant, weights: GPUBuffer[], inp: Input, y: GPUBuffer, rows: number, cols: number, slots: GPUBuffer, slotCount: number, perSlotInput: boolean): Step {
	const p = pipelines(dev, v);
	const [w, sb, w2, sb2] = weights;
	const group = bind(dev.device, p, [w!, sb!, inp.a, inp.b, y, uniform(dev.device, batchDims(rows, cols, perSlotInput)), slots, ...(v.swiglu ? [w2!, sb2!] : [])]);
	return (pass) => { pass.setPipeline(p); pass.setBindGroup(0, group); pass.dispatchWorkgroups(batchWorkgroupsFor(rows, v), slotCount); };
}

function combineStep(dev: Dev, partial: GPUBuffer, outBuf: GPUBuffer, src: GPUBuffer, gates: GPUBuffer, rows: number, tokens: number, topk: number): Step {
	const group = bind(dev.device, dev.combine, [partial, outBuf, src, gates, uniform(dev.device, new Uint32Array([rows, tokens, topk, 0]))]);
	return (pass) => { pass.setPipeline(dev.combine); pass.setBindGroup(0, group); pass.dispatchWorkgroups(Math.ceil((rows * tokens) / 64)); };
}

const pipelineCache = new Map<string, GPUComputePipeline>();
function pipelines(dev: Dev, v: BatchVariant): GPUComputePipeline {
	const key = `${v.tokens}/${v.rowsPerLane}/${v.swiglu}/${!!v.int8Input}`;
	if (!pipelineCache.has(key)) pipelineCache.set(key, createBatchMatVecPipeline(dev.device, v));
	return pipelineCache.get(key)!;
}

function run(dev: Dev, steps: Step[]): void {
	const enc = dev.device.createCommandEncoder();
	const pass = enc.beginComputePass();
	for (const s of steps) s(pass);
	pass.end();
	dev.device.queue.submit([enc.finish()]);
}

const maxErr = (a: Float32Array, b: Float32Array) => a.reduce((m, v, i) => Math.max(m, Math.abs(v - b[i]!)), 0);
const maxAbs = (a: Float32Array) => a.reduce((m, v) => Math.max(m, Math.abs(v)), 0);

/** CPU model of the int8-input path: same per-32 quantization (f32, ties-to-even) and integer dot products. */
function int8Reference(q: Q4Matrix, x: Float32Array): Float32Array {
	const f = Math.fround;
	const even = (v: number) => (Math.abs(v % 1) === 0.5 ? 2 * Math.round(v / 2) : Math.round(v));
	const y = new Float32Array(q.rows);
	const groups = q.cols / 32;
	const qx = new Int32Array(q.cols), dq = new Float32Array(groups), sums = new Float32Array(groups);
	for (let g = 0; g < groups; g++) {
		let amax = 0, sum = 0;
		for (let i = 0; i < 32; i++) { amax = Math.max(amax, Math.abs(x[g * 32 + i]!)); sum = f(sum + x[g * 32 + i]!); }
		dq[g] = f(amax / 127); sums[g] = sum;
		const inv = dq[g]! > 0 ? f(1 / dq[g]!) : 0;
		for (let i = 0; i < 32; i++) qx[g * 32 + i] = even(f(x[g * 32 + i]! * inv));
	}
	for (let n = 0; n < q.rows; n++) {
		let acc = 0;
		for (let g = 0; g < groups; g++) {
			const sb = q.scaleBias[n * (q.cols / 64) + (g >> 1)]!;
			let dot = 0;
			for (let i = 0; i < 32; i++) { const k = n * q.cols + g * 32 + i; dot += ((q.qweight[k >> 3]! >>> ((k & 7) * 4)) & 15) * qx[g * 32 + i]!; }
			acc += fromF16Bits(sb & 0xffff) * dq[g]! * dot + fromF16Bits(sb >>> 16) * sums[g]!;
		}
		y[n] = acc;
	}
	return y;
}

async function checkDense(dev: Dev, rows: number, cols: number, T: number, R: 1 | 2 | 4, int8: boolean) {
	const { device } = dev;
	const rand = seededRandom(rows * 31 + cols + T * 7 + R + (int8 ? 1000 : 0));
	const w = randomTensor(rand, rows * cols, 0.05);
	const xs = Array.from({ length: T }, () => randomTensor(rand, cols, 1));
	const q = quantizeQ4(w, rows, cols);
	const x = storage(device, Float32Array.from(xs.flat().flatMap((a) => [...a])));
	const inp = prepInput(dev, x, T, cols, int8);
	const y = storage(device, T * rows * 4);
	run(dev, [inp.prep, matStep(dev, { tokens: T, rowsPerLane: R, swiglu: false, int8Input: int8 }, [storage(device, q.qweight), storage(device, q.scaleBias)], inp, y, rows, cols, storage(device, denseSlots(T)), 1, false)]);
	const gpu = await readFloats(device, y, T * rows);
	const deq = dequantizeQ4(q);
	const ref = Float32Array.from(xs.flatMap((xi) => [...(int8 ? int8Reference(q, xi) : referenceMatVec(deq, rows, cols, xi))]));
	return { kind: "dense", input: int8 ? "int8" : "f32", shape: `${rows}x${cols}`, tokens: T, rowsPerLane: R, maxAbsErr: maxErr(gpu, ref), relErr: maxErr(gpu, ref) / maxAbs(ref) };
}

/** Routed SwiGLU FFN: out[t] = Σ_i g_ti · Down[e_ti] · (silu(Gate[e_ti]·x_t) ⊙ Up[e_ti]·x_t). */
async function checkMoE(dev: Dev, experts: number, h: number, inter: number, topk: number, T: number, R: 1 | 2 | 4, int8: boolean) {
	const { device } = dev;
	const rand = seededRandom(experts * 131 + T * 17 + R);
	const [wg, wu, wd] = [randomTensor(rand, experts * inter * h, 0.08), randomTensor(rand, experts * inter * h, 0.08), randomTensor(rand, experts * h * inter, 0.08)];
	const [qg, qu, qd] = [quantizeQ4(wg, experts * inter, h), quantizeQ4(wu, experts * inter, h), quantizeQ4(wd, experts * h, inter)];
	const xs = Array.from({ length: T }, () => randomTensor(rand, h, 1));
	const routes = xs.map(() => {
		const ids = new Set<number>();
		while (ids.size < topk) ids.add(Math.floor(rand() * experts));
		return [...ids];
	});
	const gates = routes.map((r) => { const g = r.map(() => rand() + 0.1); const s = g.reduce((a, b) => a + b, 0); return g.map((v) => v / s); });
	const rt = buildRouting(T, routes, gates);
	const U = rt.experts.length;
	const x = storage(device, Float32Array.from(xs.flatMap((a) => [...a])));
	const hs = storage(device, U * T * inter * 4);
	const xin = prepInput(dev, x, T, h, int8);
	const hin = prepInput(dev, hs, U * T, inter, int8);
	const partial = storage(device, U * T * h * 4);
	const result = storage(device, T * h * 4);
	const slots = storage(device, rt.table);
	run(dev, [
		xin.prep,
		matStep(dev, { tokens: T, rowsPerLane: R, swiglu: true, int8Input: int8 }, [qg, qu].flatMap((q) => [storage(device, q.qweight), storage(device, q.scaleBias)]), xin, hs, inter, h, slots, U, false),
		hin.prep,
		matStep(dev, { tokens: T, rowsPerLane: R, swiglu: false, int8Input: int8 }, [storage(device, qd.qweight), storage(device, qd.scaleBias)], hin, partial, h, inter, slots, U, true),
		combineStep(dev, partial, result, storage(device, rt.src), storage(device, rt.gates), h, T, topk),
	]);
	const gpu = await readFloats(device, result, T * h);
	const [dg, du, dd] = [dequantizeQ4(qg), dequantizeQ4(qu), dequantizeQ4(qd)];
	const expert = (q: Q4Matrix, e: number, rows: number, cols: number): Q4Matrix => ({ rows, cols,
		qweight: q.qweight.subarray((e * rows * cols) / 8, ((e + 1) * rows * cols) / 8), scaleBias: q.scaleBias.subarray((e * rows * cols) / 64, ((e + 1) * rows * cols) / 64) });
	// exact: same input path as the GPU (FP32 matvec, or the int8 CPU model); fp32: FP32 on dequantized weights.
	const ffn = (int8Model: boolean) => {
		const out = new Float32Array(T * h);
		routes.forEach((r, t) => r.forEach((e, i) => {
			const mv = (q: Q4Matrix, deq: Float32Array, rows: number, cols: number, x: Float32Array) =>
				int8Model ? int8Reference(expert(q, e, rows, cols), x) : referenceMatVec(deq.subarray(e * rows * cols, (e + 1) * rows * cols), rows, cols, x);
			const g = mv(qg, dg, inter, h, xs[t]!), u = mv(qu, du, inter, h, xs[t]!);
			const dn = mv(qd, dd, h, inter, Float32Array.from(g, (gv, n) => Math.fround(silu(gv) * u[n]!)));
			for (let n = 0; n < h; n++) out[t * h + n]! += gates[t]![i]! * dn[n]!;
		}));
		return out;
	};
	const ref = ffn(int8), fp32 = int8 ? ffn(false) : ref;
	return { kind: "moe", input: int8 ? "int8" : "f32", shape: `E${experts} top${topk} h${h} inter${inter}`, tokens: T, rowsPerLane: R, unionExperts: U, maxAbsErr: maxErr(gpu, ref), relErr: maxErr(gpu, ref) / maxAbs(ref), fp32RelDrift: maxErr(gpu, fp32) / maxAbs(fp32) };
}

function randomWeights(rows: number, cols: number, seed: number) {
	const rand = seededRandom(seed);
	const words = new Uint32Array((rows * cols) / 8);
	for (let i = 0; i < words.length; i++) words[i] = (rand() * 0x100000000) >>> 0;
	const sb = toF16Bits(0.004) | (toF16Bits(-0.03) << 16);
	return [words, new Uint32Array((rows * cols) / 64).fill(sb)] as const;
}

function routesFor(mode: "same" | "random", T: number, rand: () => number): number[][] {
	const pick = () => { const s = new Set<number>(); while (s.size < TOPK) s.add(Math.floor(rand() * E)); return [...s]; };
	const first = pick();
	return Array.from({ length: T }, (_, t) => (mode === "same" || t === 0 ? first : pick()));
}

async function gpuMs(dev: Dev, steps: Step[], timed: boolean): Promise<number> {
	const { device } = dev;
	const enc = device.createCommandEncoder();
	const qs = timed ? device.createQuerySet({ type: "timestamp", count: 2 }) : undefined;
	const pass = enc.beginComputePass(qs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {});
	for (const s of steps) s(pass);
	pass.end();
	if (!qs) { device.queue.submit([enc.finish()]); await device.queue.onSubmittedWorkDone(); return NaN; }
	const resolve = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
	const read = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	enc.resolveQuerySet(qs, 0, 2, resolve, 0);
	enc.copyBufferToBuffer(resolve, 0, read, 0, 16);
	device.queue.submit([enc.finish()]);
	await read.mapAsync(GPUMapMode.READ);
	const ts = new BigUint64Array(read.getMappedRange());
	const ms = Number(ts[1]! - ts[0]!) / 1e6;
	read.destroy(); resolve.destroy(); qs.destroy();
	return ms;
}

/** Best and median GPU ms of each step list over REPS round-robin passes, after a ~300 ms warm-up. */
async function timeInterleaved(dev: Dev, lists: Step[][]): Promise<{ best: number; median: number }[]> {
	for (const l of lists) await gpuMs(dev, l, false);
	const warmUntil = performance.now() + 300;
	while (performance.now() < warmUntil) await gpuMs(dev, lists[0]!, false);
	const t: number[][] = lists.map(() => []);
	for (let r = 0; r < REPS; r++) for (const [i, l] of lists.entries()) t[i]!.push(await gpuMs(dev, l, true));
	return t.map((x) => {
		if (x.some((v) => !(v > 0))) throw new Error("GPU timestamps unavailable or zero");
		x.sort((p, q) => p - q);
		return { best: x[0]!, median: x[Math.floor(x.length / 2)]! };
	});
}

async function benchVerify(dev: Dev) {
	const { device } = dev;
	log(`allocating ${PHYSICAL} attention layers, ${EXPERT_SETS} expert stacks (${(EXPERT_SETS * 3 * q4ByteLength(E * INTER, H) / 1e9).toFixed(2)} GB) and the LM head…`);
	const upload = ([w, s]: readonly [Uint32Array, Uint32Array]) => [storage(device, w), storage(device, s)];
	const qkvData = randomWeights(QKV, H, 1), woData = randomWeights(H, ATTN, 2);
	const attn = Array.from({ length: PHYSICAL }, () => ({ qkv: upload(qkvData), wo: upload(woData) }));
	const gateData = randomWeights(E * INTER, H, 3), downData = randomWeights(E * H, INTER, 4);
	const stacks = Array.from({ length: EXPERT_SETS }, () => ({ gate: upload(gateData), up: upload(gateData), down: upload(downData) }));
	const lm = upload(randomWeights(VOCAB, H, 5));
	await device.queue.onSubmittedWorkDone();

	const maxU = Math.min(E, TOPK * MAX_T);
	const hidden = storage(device, randomTensor(seededRandom(9), MAX_T * H, 1));
	const attnOut = storage(device, randomTensor(seededRandom(10), MAX_T * ATTN, 1));
	const qkvOut = storage(device, MAX_T * QKV * 4);
	const hs = storage(device, maxU * MAX_T * INTER * 4);
	const partial = storage(device, maxU * MAX_T * H * 4);
	const logits = storage(device, MAX_T * VOCAB * 4);
	const results = [];
	const expertBytes = 3 * q4ByteLength(INTER, H);
	const denseBytes = q4ByteLength(QKV, H) + q4ByteLength(H, ATTN);
	const configs: { mode: "same" | "random"; T: number; unionSum: number; steps: Step[] }[] = [];
	for (const mode of ["same", "random"] as const) {
		for (let T = 1; T <= MAX_T; T++) {
			const v = { tokens: T, rowsPerLane: ROWS, int8Input: INT8 };
			const hiddenIn = prepInput(dev, hidden, T, H, INT8);
			const attnIn = prepInput(dev, attnOut, T, ATTN, INT8);
			const dense = storage(device, denseSlots(T));
			const rand = seededRandom(1000 + T);
			const steps: Step[] = [];
			let unionSum = 0;
			for (const layer of VISITS) {
				const stack = stacks[layer % EXPERT_SETS]!;
				const routes = routesFor(mode, T, rand);
				const rt = buildRouting(T, routes, routes.map((r) => r.map(() => 1 / TOPK)));
				const U = rt.experts.length;
				unionSum += U;
				const slots = storage(device, rt.table);
				const hsIn = prepInput(dev, hs, U * T, INTER, INT8);
				steps.push(
					hiddenIn.prep,
					matStep(dev, { ...v, swiglu: false }, attn[layer]!.qkv, hiddenIn, qkvOut, QKV, H, dense, 1, false),
					attnIn.prep,
					matStep(dev, { ...v, swiglu: false }, attn[layer]!.wo, attnIn, hidden, H, ATTN, dense, 1, false),
					hiddenIn.prep,
					matStep(dev, { ...v, swiglu: true }, [...stack.gate, ...stack.up], hiddenIn, hs, INTER, H, slots, U, false),
					hsIn.prep,
					matStep(dev, { ...v, swiglu: false }, stack.down, hsIn, partial, H, INTER, slots, U, true),
					combineStep(dev, partial, hidden, storage(device, rt.src), storage(device, rt.gates), H, T, TOPK),
				);
			}
			steps.push(hiddenIn.prep, matStep(dev, { ...v, swiglu: false }, lm, hiddenIn, logits, VOCAB, H, dense, 1, false));
			configs.push({ mode, T, unionSum, steps });
		}
	}
	// Reference: the LM head alone through the single-token 2.2a kernel (vec4/R2/subgroup) and through T=1 here.
	const mv = createMatVecPipeline(device, { load: "vec4", rowsPerLane: 2, reduce: "subgroup" });
	const f32In = prepInput(dev, hidden, 1, H, false);
	const oneIn = prepInput(dev, hidden, 1, H, INT8);
	const mvGroup = bind(device, mv, [lm[0]!, lm[1]!, hidden, f32In.b, logits, uniform(device, dims(VOCAB, H))]);
	const lmRefs: Step[][] = [
		[f32In.prep, (pass) => { pass.setPipeline(mv); pass.setBindGroup(0, mvGroup); pass.dispatchWorkgroups(workgroupsFor(VOCAB, { rowsPerLane: 2 })); }],
		[oneIn.prep, matStep(dev, { tokens: 1, rowsPerLane: ROWS, swiglu: false, int8Input: INT8 }, lm, oneIn, logits, VOCAB, H, storage(device, denseSlots(1)), 1, false)],
	];
	// Round-robin so load from other GPU users hits every configuration alike; best pass is the estimate.
	const all = await timeInterleaved(dev, [...lmRefs, ...configs.map((c) => c.steps)]);
	const lmGB = q4ByteLength(VOCAB, H) / 1e9;
	const lmHead = { gb: +lmGB.toFixed(3), kernels2_2aMs: +all[0]!.best.toFixed(3), verifyT1Ms: +all[1]!.best.toFixed(3), kernels2_2aGBps: +(lmGB / (all[0]!.best / 1e3)).toFixed(1), verifyT1GBps: +(lmGB / (all[1]!.best / 1e3)).toFixed(1) };
	log(`LM head reference (${lmHead.gb} GB): 2.2a matvec ${lmHead.kernels2_2aMs} ms (${lmHead.kernels2_2aGBps} GB/s) · verify T=1 ${lmHead.verifyT1Ms} ms (${lmHead.verifyT1GBps} GB/s)`);
	const times = all.slice(2);
	for (const [i, { mode, T, unionSum }] of configs.entries()) {
		const t = times[i]!;
		const gb = (VISITS.length * denseBytes + unionSum * expertBytes + q4ByteLength(VOCAB, H)) / 1e9;
		const r = {
			mode, tokens: T, drafts: T - 1, meanUnionExperts: +(unionSum / VISITS.length).toFixed(2), weightGB: +gb.toFixed(3),
			bestMs: +t.best.toFixed(3), medianMs: +t.median.toFixed(3), bestGBps: +(gb / (t.best / 1e3)).toFixed(1),
		};
		results.push(r);
		log(`verify ${mode} T=${T}: experts/visit ${r.meanUnionExperts} · ${r.weightGB} GB · best ${r.bestMs} ms (median ${r.medianMs}) · ${r.bestGBps} GB/s`);
	}
	for (const b of [...attn.flatMap((a) => [...a.qkv, ...a.wo]), ...stacks.flatMap((s) => [...s.gate, ...s.up, ...s.down]), ...lm]) b.destroy();
	return { lmHead, steps: results };
}

/** browser_costs for training/dspark/benchmark.py: verify K drafts = one T = K+1 step. Matmul-only. */
function calibration(env: Record<string, unknown>, rows: Awaited<ReturnType<typeof benchVerify>>["steps"], mode: "same" | "random") {
	const ms = (T: number) => rows.find((r) => r.mode === mode && r.tokens === T)!.bestMs;
	return {
		source: {
			kind: "chrome_webgpu",
			description: `Inkling 2 Mini real-shape Q4G64 matmuls only (48 visits + LM head; attention, norms, router, drafter, argmax excluded), synthetic weights, ${mode} expert routing, best of ${REPS} round-robin GPU-timestamped passes, R${ROWS}, ${INT8 ? "int8" : "f32"} inputs; ${env.vendor} ${env.architecture}; ${env.userAgent}; inference/webgpu/verify-bench.ts`,
		},
		baseline_token_ms: ms(1),
		by_k: Object.fromEntries(Array.from({ length: 7 }, (_, i) => i + 2).map((K) => [String(K), { draft_ms: 0, verify_ms: ms(K + 1), commit_ms: 0 }])),
	};
}

async function main() {
	if (!Number.isSafeInteger(REPS) || REPS < 1 || !Number.isSafeInteger(EXPERT_SETS) || EXPERT_SETS < 1) throw new RangeError("reps and expertSets must be positive integers");
	if (![1, 2, 4].includes(ROWS)) throw new RangeError("rows must be 1, 2 or 4");
	const dev = await setup();
	const env = { vendor: dev.info.vendor, architecture: dev.info.architecture, userAgent: navigator.userAgent, reps: REPS, expertSets: EXPERT_SETS, rowsPerLane: ROWS, input: INT8 ? "int8" : "f32" };
	log(`adapter: ${env.vendor} ${env.architecture}`);
	const correctness: Awaited<ReturnType<typeof checkDense | typeof checkMoE>>[] = [];
	for (const T of [1, 2, 5, 9]) {
		for (const R of [1, 2, 4] as const) {
			for (const int8 of [false, true]) {
				for (const [rows, cols] of [[64, 256], [515, 2048]] as const) correctness.push(await checkDense(dev, rows, cols, T, R, int8));
				correctness.push(await checkMoE(dev, 16, 256, 192, 4, T, R, int8));
			}
		}
	}
	for (const c of correctness) log(`check ${c.kind} ${c.input} ${c.shape} T=${c.tokens} R${c.rowsPerLane}: max|gpu-ref|=${c.maxAbsErr.toExponential(2)} (rel ${c.relErr.toExponential(2)})`);
	// Every case is compared with an exact CPU model of its own input path (FP32, or the int8 model).
	const passed = correctness.every((c) => c.maxAbsErr < 1e-3) && dev.errors.length === 0;
	const drift = Math.max(...correctness.map((c) => ("fp32RelDrift" in c && c.input === "int8" ? c.fp32RelDrift : 0)));
	log(`int8 inputs vs FP32 through the routed SwiGLU FFN: max relative drift ${drift.toExponential(2)}`);
	log(`correctness ${passed ? "PASSED" : "FAILED"} (max abs err < 1e-3 vs an exact CPU model of each input path)`);
	const result: Record<string, unknown> = { env, correctness, passed, int8Fp32RelDrift: drift };
	if (passed && !CHECK_ONLY) {
		const verify = await benchVerify(dev);
		result.verify = verify;
		result.calibration = { same: calibration(env, verify.steps, "same"), random: calibration(env, verify.steps, "random") };
		result.gpuErrors = dev.errors;
	}
	(window as unknown as { benchResult: unknown }).benchResult = result;
	await fetch("result", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(result) });
	log("done");
	dev.device.destroy();
}

main().catch((error) => {
	log(`ERROR: ${error instanceof Error ? error.message : String(error)}`);
	(window as unknown as { benchResult: unknown }).benchResult = { error: String(error) };
	void fetch("result", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ error: String(error) }) });
});
