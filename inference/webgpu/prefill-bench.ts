// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Browser benchmark for R.5 multi-token Q4G64 verify & prefill GEMM kernels (prefill.ts),
// served by prefill-server.ts.
// 1) Correctness: stagedVerify (f32 + f16 BK=1024/512, dense + MoE SwiGLU + split-slot routing)
//    and tiledGemm (BM=32/64, f32 + native f16 inner FMA, non-multiple T=73 & M=515) vs FP32 ref.
// 2) Isolated matrix crossover sweep (24 x Inkling QKV 5120x2304, T=1..128): interleaved GPU-timestamp
//    comparison of 2.2a matvec, 2.3b verify.ts, stagedVerify (f32 & f16), and tiledGemm (f32 & f16).
// 3) Full 48-visit Inkling 2 Mini matmul steps (synthetic valid finite weights, matmuls-only):
//    - Verify (T=1, 2, 5, 9; same & random): landed 2.3b verify.ts vs stagedVerify_f16 (BK=1024)
//    - Prefill (T=16, 32, 64, 128, 256; random routing; LM head on final token):
//      naive pure tiledGemm vs routing-aware hybridPrefill (tiledGemm on dense + stagedVerify_f16 on sparse MoE).
// Every timed kernel runs an untimed finite/nonzero output validation check before timing.

import { createMatVecPipeline, createXSumPipeline, dims, subgroupsUsable, workgroupsFor } from "./kernels.ts";
import { dequantizeQ4, q4ByteLength, quantizeQ4, referenceMatVec, seededRandom, toF16Bits } from "./q4.ts";
import {
	batchDims, batchWorkgroupsFor, buildRouting, createBatchMatVecPipeline, denseSlots,
} from "./verify.ts";
import {
	buildPrefillRouting, createPrefillCombinePipeline, createStagedVerifyPipeline, createTiledGemmPipeline,
	densePrefillSlots, prefillDims, stagedWorkgroupsFor, stagedWorkgroupStorageBytes, tiledWorkgroupsFor,
	tiledWorkgroupStorageBytes, type StagedVerifyVariant, type TiledGemmVariant,
} from "./prefill.ts";

const out = document.getElementById("out")!;
const log = (line: string) => { out.textContent += line + "\n"; };
const params = new URLSearchParams(location.search);
const REPS = Number(params.get("reps") ?? 5);
const EXPERT_SETS = Number(params.get("expertSets") ?? 1);
const CHECK_ONLY = params.has("checkOnly");

// Inkling 2 Mini text shapes (thinkingmachines/Inkling-2-Mini config.json)
const H = 2304, QKV = 5120, ATTN = 3072, E = 128, TOPK = 8, INTER = 1152, VOCAB = 201024;
const PHYSICAL = 24;
const VISITS = [
	...Array.from({ length: 6 }, (_, i) => i),
	...[0, 1, 2].flatMap(() => Array.from({ length: 12 }, (_, i) => 6 + i)),
	...Array.from({ length: 6 }, (_, i) => 18 + i),
];

interface Dev {
	device: GPUDevice;
	info: GPUAdapterInfo;
	subgroups: boolean;
	f16: boolean;
	timestamps: boolean;
	maxWgBytes: number;
	xsum: GPUComputePipeline;
	combine: GPUComputePipeline;
	errors: string[];
}

async function setup(): Promise<Dev> {
	if (!navigator.gpu) throw new Error("WebGPU is not available in this browser");
	const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
	if (!adapter) throw new Error("No WebGPU adapter");
	const wanted: GPUFeatureName[] = ["subgroups", "timestamp-query", "shader-f16"];
	const features = wanted.filter((f) => adapter.features.has(f));
	const device = await adapter.requestDevice({
		requiredFeatures: features,
		requiredLimits: {
			maxBufferSize: adapter.limits.maxBufferSize,
			maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
			maxStorageBuffersPerShaderStage: Math.min(10, adapter.limits.maxStorageBuffersPerShaderStage),
			maxComputeWorkgroupStorageSize: adapter.limits.maxComputeWorkgroupStorageSize,
		},
	});
	const errors: string[] = [];
	device.addEventListener("uncapturederror", (e) => {
		const m = (e as GPUUncapturedErrorEvent).error.message;
		errors.push(m);
		log(`GPU ERROR: ${m}`);
	});
	return {
		device,
		info: adapter.info,
		subgroups: subgroupsUsable(device, adapter.info),
		f16: device.features.has("shader-f16"),
		timestamps: device.features.has("timestamp-query"),
		maxWgBytes: device.limits.maxComputeWorkgroupStorageSize,
		xsum: createXSumPipeline(device),
		combine: createPrefillCombinePipeline(device),
		errors,
	};
}

function storage(device: GPUDevice, data: ArrayBufferView | number): GPUBuffer {
	const size = typeof data === "number" ? data : data.byteLength;
	const buffer = device.createBuffer({
		size: Math.max(16, Math.ceil(size / 4) * 4),
		usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
	});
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
const silu = (v: number) => v / (1 + Math.exp(-Math.max(-80, Math.min(80, v))));
const maxErr = (a: Float32Array, b: Float32Array) => {
	let m = 0;
	for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i]! - b[i]!));
	return m;
};

function checkFiniteStats(arr: Float32Array): { finite: boolean; rms: number; maxAbs: number } {
	let ss = 0;
	let maxAbs = 0;
	for (let i = 0; i < arr.length; i++) {
		const v = arr[i]!;
		if (!Number.isFinite(v)) return { finite: false, rms: NaN, maxAbs: NaN };
		ss += v * v;
		if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
	}
	return { finite: true, rms: Math.sqrt(ss / Math.max(1, arr.length)), maxAbs };
}

/** Valid finite Q4G64 weights with exact zero-mean f16 scale/bias (never NaN/Inf). */
function validRandomQ4(rows: number, cols: number, seed: number): readonly [Uint32Array, Uint32Array] {
	const rand = seededRandom(seed);
	const words = new Uint32Array((rows * cols) / 8);
	for (let i = 0; i < words.length; i++) words[i] = (rand() * 0x100000000) >>> 0;
	const sb = toF16Bits(0.004) | (toF16Bits(-0.03) << 16);
	return [words, new Uint32Array((rows * cols) / 64).fill(sb)] as const;
}

const bind = (device: GPUDevice, p: GPUComputePipeline, buffers: GPUBuffer[]) =>
	device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })) });

type Step = (pass: GPUComputePassEncoder) => void;

const stagedCache = new Map<string, GPUComputePipeline>();
function getStaged(dev: Dev, v: StagedVerifyVariant): GPUComputePipeline {
	const k = `${v.tokens}/${v.rowsPerSubgroup}/${v.subgroups ?? 8}/${v.swiglu}/${!!v.useF16}`;
	if (!stagedCache.has(k)) stagedCache.set(k, createStagedVerifyPipeline(dev.device, v));
	return stagedCache.get(k)!;
}

const tiledCache = new Map<string, GPUComputePipeline>();
function getTiled(dev: Dev, v: TiledGemmVariant): GPUComputePipeline {
	const k = `${v.tileM}/${v.swiglu}/${v.useF16}`;
	if (!tiledCache.has(k)) tiledCache.set(k, createTiledGemmPipeline(dev.device, v));
	return tiledCache.get(k)!;
}

const verifyCache = new Map<string, GPUComputePipeline>();
function getVerify(dev: Dev, tokens: number, rowsPerLane: 1 | 2 | 4, swiglu: boolean): GPUComputePipeline {
	const k = `${tokens}/${rowsPerLane}/${swiglu}`;
	if (!verifyCache.has(k)) verifyCache.set(k, createBatchMatVecPipeline(dev.device, { tokens, rowsPerLane, swiglu }));
	return verifyCache.get(k)!;
}

function runSteps(dev: Dev, steps: Step[]): void {
	const enc = dev.device.createCommandEncoder();
	const pass = enc.beginComputePass();
	for (const s of steps) s(pass);
	pass.end();
	dev.device.queue.submit([enc.finish()]);
}

function xsumStep(dev: Dev, x: GPUBuffer, xsum: GPUBuffer, rows: number, cols: number): Step {
	const bg = bind(dev.device, dev.xsum, [x, xsum]);
	return (pass) => { pass.setPipeline(dev.xsum); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil((rows * cols) / 32 / 64)); };
}

function stagedStep(
	dev: Dev, v: StagedVerifyVariant, weights: GPUBuffer[], x: GPUBuffer, y: GPUBuffer,
	rows: number, cols: number, slots: GPUBuffer, slotCount: number, perSlotInput: boolean,
): Step {
	const p = getStaged(dev, v);
	const [w, sb, w2, sb2] = weights;
	const bg = bind(dev.device, p, [w!, sb!, x, y, uniform(dev.device, prefillDims(rows, cols, perSlotInput, v.tokens)), slots, ...(v.swiglu ? [w2!, sb2!] : [])]);
	const wx = stagedWorkgroupsFor(rows, v);
	return (pass) => { pass.setPipeline(p); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(wx, slotCount); };
}

function tiledStep(
	dev: Dev, v: TiledGemmVariant, weights: GPUBuffer[], x: GPUBuffer, y: GPUBuffer,
	rows: number, cols: number, maxSlotTokens: number, slots: GPUBuffer, slotCount: number, perSlotInput: boolean,
): Step {
	const p = getTiled(dev, v);
	const [w, sb, w2, sb2] = weights;
	const bg = bind(dev.device, p, [w!, sb!, x, y, uniform(dev.device, prefillDims(rows, cols, perSlotInput, maxSlotTokens)), slots, ...(v.swiglu ? [w2!, sb2!] : [])]);
	const [wx, wy] = tiledWorkgroupsFor(rows, maxSlotTokens, v);
	return (pass) => { pass.setPipeline(p); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(wx, wy, slotCount); };
}

function verifyStep(
	dev: Dev, tokens: number, rowsPerLane: 1 | 2 | 4, swiglu: boolean, weights: GPUBuffer[],
	x: GPUBuffer, xsum: GPUBuffer, y: GPUBuffer, rows: number, cols: number, slots: GPUBuffer, slotCount: number, perSlotInput: boolean,
): Step {
	const p = getVerify(dev, tokens, rowsPerLane, swiglu);
	const [w, sb, w2, sb2] = weights;
	const bg = bind(dev.device, p, [w!, sb!, x, xsum, y, uniform(dev.device, batchDims(rows, cols, perSlotInput)), slots, ...(swiglu ? [w2!, sb2!] : [])]);
	const wx = batchWorkgroupsFor(rows, { rowsPerLane });
	return (pass) => { pass.setPipeline(p); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(wx, slotCount); };
}

function combineStep(dev: Dev, partial: GPUBuffer, outBuf: GPUBuffer, src: GPUBuffer, gates: GPUBuffer, rows: number, tokens: number, topk: number): Step {
	const bg = bind(dev.device, dev.combine, [partial, outBuf, src, gates, uniform(dev.device, new Uint32Array([rows, tokens, topk, 0]))]);
	return (pass) => { pass.setPipeline(dev.combine); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil((rows * tokens) / 64)); };
}

interface CorrectnessRow {
	kernel: string;
	shape: string;
	tokens: number;
	precision: "f32" | "f16";
	maxAbsErr: number;
	bound: number;
	passed: boolean;
}

async function checkDenseKernel(
	dev: Dev,
	kind: "staged" | "tiled",
	rows: number,
	cols: number,
	T: number,
	opts: { rowsPerSubgroup?: 1 | 2; tileM?: 32 | 64; useF16?: boolean },
): Promise<CorrectnessRow> {
	const { device } = dev;
	const rand = seededRandom(rows * 37 + cols * 3 + T * 19 + (opts.tileM ?? opts.rowsPerSubgroup ?? 1) + (opts.useF16 ? 7 : 0));
	const w = randomTensor(rand, rows * cols, 0.05);
	const xs = Array.from({ length: T }, () => randomTensor(rand, cols, 0.5));
	const q = quantizeQ4(w, rows, cols);
	const xFlat = new Float32Array(T * cols);
	xs.forEach((xi, t) => xFlat.set(xi, t * cols));
	const wBuf = storage(device, q.qweight);
	const sbBuf = storage(device, q.scaleBias);
	const xBuf = storage(device, xFlat);
	const yBuf = storage(device, T * rows * 4);
	const slotsBuf = storage(device, densePrefillSlots(T));

	let kernelName: string;
	if (kind === "staged") {
		const v: StagedVerifyVariant = { tokens: T, rowsPerSubgroup: opts.rowsPerSubgroup ?? 1, subgroups: 8, swiglu: false, useF16: opts.useF16 ?? false };
		kernelName = `stagedVerify/R${v.rowsPerSubgroup}/${v.useF16 ? "f16" : "f32"}`;
		runSteps(dev, [stagedStep(dev, v, [wBuf, sbBuf], xBuf, yBuf, rows, cols, slotsBuf, 1, false)]);
	} else {
		const v: TiledGemmVariant = { tileM: opts.tileM ?? 32, swiglu: false, useF16: opts.useF16 ?? false };
		kernelName = `tiledGemm/M${v.tileM}/${v.useF16 ? "f16" : "f32"}`;
		runSteps(dev, [tiledStep(dev, v, [wBuf, sbBuf], xBuf, yBuf, rows, cols, T, slotsBuf, 1, false)]);
	}

	const gpu = await readFloats(device, yBuf, T * rows);
	const deq = dequantizeQ4(q);
	const ref = new Float32Array(T * rows);
	xs.forEach((xi, t) => ref.set(referenceMatVec(deq, rows, cols, xi), t * rows));
	const err = maxErr(gpu, ref);
	for (const b of [wBuf, sbBuf, xBuf, yBuf, slotsBuf]) b.destroy();
	const precision: "f32" | "f16" = opts.useF16 ? "f16" : "f32";
	const bound = precision === "f16" ? 5e-2 : 1e-3;
	return { kernel: kernelName, shape: `dense ${rows}x${cols}`, tokens: T, precision, maxAbsErr: err, bound, passed: Number.isFinite(err) && err < bound };
}

async function checkMoEKernel(
	dev: Dev,
	kind: "staged" | "tiled",
	experts: number,
	h: number,
	inter: number,
	topk: number,
	T: number,
	opts: { rowsPerSubgroup?: 1 | 2; useF16?: boolean; maxSlotTokens?: number },
): Promise<CorrectnessRow> {
	const { device } = dev;
	const rand = seededRandom(experts * 131 + T * 29 + (opts.rowsPerSubgroup ?? 1) * 7 + (opts.useF16 ? 3 : 0));
	const wg = randomTensor(rand, experts * inter * h, 0.06);
	const wu = randomTensor(rand, experts * inter * h, 0.06);
	const wd = randomTensor(rand, experts * h * inter, 0.06);
	const [qg, qu, qd] = [quantizeQ4(wg, experts * inter, h), quantizeQ4(wu, experts * inter, h), quantizeQ4(wd, experts * h, inter)];
	const xs = Array.from({ length: T }, () => randomTensor(rand, h, 0.5));
	const routes = xs.map(() => {
		const s = new Set<number>();
		while (s.size < topk) s.add(Math.floor(rand() * experts));
		return [...s];
	});
	const gates = routes.map((r) => {
		const g = r.map(() => rand() + 0.1);
		const sum = g.reduce((a, b) => a + b, 0);
		return g.map((v) => v / sum);
	});
	const cap = opts.maxSlotTokens ?? T;
	const rt = buildPrefillRouting(T, routes, gates, cap);
	const U = rt.slotCount;
	const xFlat = new Float32Array(T * h);
	xs.forEach((xi, t) => xFlat.set(xi, t * h));

	const bufs = {
		wg: storage(device, qg.qweight), sbg: storage(device, qg.scaleBias),
		wu: storage(device, qu.qweight), sbu: storage(device, qu.scaleBias),
		wd: storage(device, qd.qweight), sbd: storage(device, qd.scaleBias),
		x: storage(device, xFlat), hs: storage(device, U * cap * inter * 4),
		partial: storage(device, U * cap * h * 4), out: storage(device, T * h * 4),
		slots: storage(device, rt.table), src: storage(device, rt.src), gates: storage(device, rt.gates),
	};

	let kernelName: string;
	if (kind === "staged") {
		const r = opts.rowsPerSubgroup ?? 1;
		const useF16 = opts.useF16 ?? false;
		kernelName = `stagedVerify/R${r}/${useF16 ? "f16" : "f32"}`;
		runSteps(dev, [
			stagedStep(dev, { tokens: cap, rowsPerSubgroup: r, subgroups: 8, swiglu: true, useF16 }, [bufs.wg, bufs.sbg, bufs.wu, bufs.sbu], bufs.x, bufs.hs, inter, h, bufs.slots, U, false),
			stagedStep(dev, { tokens: cap, rowsPerSubgroup: r, subgroups: 8, swiglu: false, useF16 }, [bufs.wd, bufs.sbd], bufs.hs, bufs.partial, h, inter, bufs.slots, U, true),
			combineStep(dev, bufs.partial, bufs.out, bufs.src, bufs.gates, h, T, topk),
		]);
	} else {
		const useF16 = opts.useF16 ?? false;
		kernelName = `tiledGemm/M32/${useF16 ? "f16" : "f32"}`;
		runSteps(dev, [
			tiledStep(dev, { tileM: 32, swiglu: true, useF16 }, [bufs.wg, bufs.sbg, bufs.wu, bufs.sbu], bufs.x, bufs.hs, inter, h, cap, bufs.slots, U, false),
			tiledStep(dev, { tileM: 32, swiglu: false, useF16 }, [bufs.wd, bufs.sbd], bufs.hs, bufs.partial, h, inter, cap, bufs.slots, U, true),
			combineStep(dev, bufs.partial, bufs.out, bufs.src, bufs.gates, h, T, topk),
		]);
	}

	const gpu = await readFloats(device, bufs.out, T * h);
	const [dg, du, dd] = [dequantizeQ4(qg), dequantizeQ4(qu), dequantizeQ4(qd)];
	const ref = new Float32Array(T * h);
	routes.forEach((r, t) =>
		r.forEach((e, i) => {
			const g = referenceMatVec(dg.subarray(e * inter * h, (e + 1) * inter * h), inter, h, xs[t]!);
			const u = referenceMatVec(du.subarray(e * inter * h, (e + 1) * inter * h), inter, h, xs[t]!);
			const act = g.map((gv, n) => silu(gv) * u[n]!);
			const dn = referenceMatVec(dd.subarray(e * h * inter, (e + 1) * h * inter), h, inter, act);
			for (let n = 0; n < h; n++) ref[t * h + n]! += gates[t]![i]! * dn[n]!;
		}),
	);
	const err = maxErr(gpu, ref);
	for (const b of Object.values(bufs)) b.destroy();
	const precision: "f32" | "f16" = opts.useF16 ? "f16" : "f32";
	const bound = precision === "f16" ? 5e-2 : 1e-3;
	return { kernel: kernelName, shape: `moe E${experts} top${topk} h${h} inter${inter}${cap < T ? ` cap${cap}` : ""}`, tokens: T, precision, maxAbsErr: err, bound, passed: Number.isFinite(err) && err < bound };
}

async function gpuMs(dev: Dev, steps: Step[], repeat: number, timed: boolean): Promise<number> {
	const { device, timestamps } = dev;
	const enc = device.createCommandEncoder();
	const qs = timed && timestamps ? device.createQuerySet({ type: "timestamp", count: 2 }) : undefined;
	const pass = enc.beginComputePass(qs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {});
	for (let r = 0; r < repeat; r++) for (const s of steps) s(pass);
	pass.end();
	let resolve: GPUBuffer | undefined;
	let read: GPUBuffer | undefined;
	if (qs) {
		resolve = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
		read = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
		enc.resolveQuerySet(qs, 0, 2, resolve, 0);
		enc.copyBufferToBuffer(resolve, 0, read, 0, 16);
	}
	const t0 = performance.now();
	device.queue.submit([enc.finish()]);
	await device.queue.onSubmittedWorkDone();
	let ms = performance.now() - t0;
	if (read && resolve && qs) {
		await read.mapAsync(GPUMapMode.READ);
		const ts = new BigUint64Array(read.getMappedRange());
		const gpu = Number(ts[1]! - ts[0]!) / 1e6;
		read.destroy(); resolve.destroy(); qs.destroy();
		if (gpu > 0) ms = gpu;
	}
	return ms / repeat;
}

/** Round-robin GPU-timestamped timing targeting >=25 ms per pass after 200 ms clock warm-up. */
async function timeInterleaved(dev: Dev, lists: Step[][]): Promise<{ best: number; median: number }[]> {
	const single = lists.map(() => Infinity);
	const warmUntil = performance.now() + 200;
	while (performance.now() < warmUntil) {
		for (let i = 0; i < lists.length; i++) single[i] = Math.min(single[i]!, await gpuMs(dev, lists[i]!, 1, true));
	}
	const repeats = single.map((ms) => Math.max(1, Math.min(48, Math.ceil(25 / Math.max(ms, 0.02)))));
	const times: number[][] = lists.map(() => []);
	for (let r = 0; r < REPS; r++) {
		for (let i = 0; i < lists.length; i++) times[i]!.push(await gpuMs(dev, lists[i]!, repeats[i]!, true));
	}
	return times.map((arr) => {
		const sorted = [...arr].sort((a, b) => a - b);
		return { best: sorted[0]!, median: sorted[Math.floor(sorted.length / 2)]! };
	});
}

/** Isolated Inkling QKV matrix (24 distinct layers x 5120x2304 = 159 MB > SLC) sweep across T=1..128. */
async function benchMatrixCrossover(dev: Dev) {
	const { device } = dev;
	const rows = QKV, cols = H, layers = 24;
	const maxT = 128;
	const wData = validRandomQ4(rows, cols, 404);
	const mats = Array.from({ length: layers }, () => [storage(device, wData[0]), storage(device, wData[1])]);
	const xBuf = storage(device, randomTensor(seededRandom(405), maxT * cols, 0.5));
	const xSumBuf = storage(device, (maxT * cols / 32) * 4);
	const ys = Array.from({ length: layers }, () => storage(device, maxT * rows * 4));

	interface Entry { kernel: string; tokens: number; steps: Step[]; validateBuf: GPUBuffer; validateCount: number }
	const entries: Entry[] = [];
	const slotBufs = new Map<number, GPUBuffer>();
	const getDenseSlot = (T: number) => {
		if (!slotBufs.has(T)) slotBufs.set(T, storage(device, densePrefillSlots(T)));
		return slotBufs.get(T)!;
	};
	const vSlotBufs = new Map<number, GPUBuffer>();
	const getVerifySlot = (T: number) => {
		if (!vSlotBufs.has(T)) vSlotBufs.set(T, storage(device, denseSlots(T)));
		return vSlotBufs.get(T)!;
	};

	if (dev.subgroups) {
		const mv = createMatVecPipeline(device, { load: "vec4", rowsPerLane: 1, reduce: "subgroup" });
		const u = uniform(device, dims(rows, cols));
		const bgs = mats.map((m, i) => bind(device, mv, [m[0]!, m[1]!, xBuf, xSumBuf, ys[i]!, u]));
		entries.push({
			kernel: "2.2a_matvec", tokens: 1,
			steps: [xsumStep(dev, xBuf, xSumBuf, 1, cols), (pass) => { pass.setPipeline(mv); for (const bg of bgs) { pass.setBindGroup(0, bg); pass.dispatchWorkgroups(workgroupsFor(rows, { rowsPerLane: 1 })); } }],
			validateBuf: ys[0]!, validateCount: rows,
		});

		for (const T of [1, 2, 4, 5, 8, 9]) {
			const sl = getVerifySlot(T);
			entries.push({
				kernel: "2.3b_verify_R2", tokens: T,
				steps: [xsumStep(dev, xBuf, xSumBuf, T, cols), ...mats.map((m, i) => verifyStep(dev, T, 2, false, m, xBuf, xSumBuf, ys[i]!, rows, cols, sl, 1, false))],
				validateBuf: ys[0]!, validateCount: Math.min(4096, T * rows),
			});
		}

		for (const T of [1, 2, 4, 5, 8, 9, 16]) {
			const sl = getDenseSlot(T);
			const v32: StagedVerifyVariant = { tokens: T, rowsPerSubgroup: 2, subgroups: 8, swiglu: false, useF16: false };
			if (stagedWorkgroupStorageBytes(v32) <= dev.maxWgBytes) {
				entries.push({
					kernel: "stagedVerify_f32_R2", tokens: T,
					steps: mats.map((m, i) => stagedStep(dev, v32, m, xBuf, ys[i]!, rows, cols, sl, 1, false)),
					validateBuf: ys[0]!, validateCount: Math.min(4096, T * rows),
				});
			}
			if (dev.f16) {
				for (const R of [1, 2] as const) {
					const v16: StagedVerifyVariant = { tokens: T, rowsPerSubgroup: R, subgroups: 8, swiglu: false, useF16: true };
					if (stagedWorkgroupStorageBytes(v16) <= dev.maxWgBytes) {
						entries.push({
							kernel: `stagedVerify_f16_R${R}`, tokens: T,
							steps: mats.map((m, i) => stagedStep(dev, v16, m, xBuf, ys[i]!, rows, cols, sl, 1, false)),
							validateBuf: ys[0]!, validateCount: Math.min(4096, T * rows),
						});
					}
				}
			}
		}
	}

	const tiledVariants: TiledGemmVariant[] = [
		{ tileM: 64 as const, swiglu: false, useF16: false },
		...(dev.f16 ? [
			{ tileM: 32 as const, swiglu: false, useF16: true },
			{ tileM: 64 as const, swiglu: false, useF16: true },
		] : []),
	].filter((v) => tiledWorkgroupStorageBytes(v) <= dev.maxWgBytes);

	for (const v of tiledVariants) {
		const name = `tiledGemm_M${v.tileM}_${v.useF16 ? "f16" : "f32"}`;
		for (const T of [4, 8, 9, 16, 32, 64, 128]) {
			const sl = getDenseSlot(T);
			entries.push({
				kernel: name, tokens: T,
				steps: mats.map((m, i) => tiledStep(dev, v, m, xBuf, ys[i]!, rows, cols, T, sl, 1, false)),
				validateBuf: ys[0]!, validateCount: Math.min(4096, T * rows),
			});
		}
	}

	// Untimed finite/nonzero validation for EVERY timed matrix kernel
	for (const e of entries) {
		runSteps(dev, e.steps);
		const sample = await readFloats(device, e.validateBuf, e.validateCount);
		const st = checkFiniteStats(sample);
		if (!st.finite || st.rms === 0) throw new Error(`Invalid timed output for ${e.kernel} T=${e.tokens}: finite=${st.finite} rms=${st.rms}`);
	}
	log(`matrix sweep output validation PASSED (${entries.length}/${entries.length} finite & nonzero)`);

	const timings = await timeInterleaved(dev, entries.map((e) => e.steps));
	const weightBytes = layers * q4ByteLength(rows, cols);
	const results = entries.map((e, i) => {
		const t = timings[i]!;
		const flops = 2 * layers * rows * cols * e.tokens;
		return {
			shape: `${layers}x(${rows}x${cols})`,
			kernel: e.kernel,
			tokens: e.tokens,
			bestMs: +t.best.toFixed(3),
			medianMs: +t.median.toFixed(3),
			weightGBps: +(weightBytes / (t.best / 1e3) / 1e9).toFixed(1),
			tflops: +(flops / (t.best / 1e3) / 1e12).toFixed(2),
			medianTflops: +(flops / (t.median / 1e3) / 1e12).toFixed(2),
			tokPerSec: +(e.tokens / (t.best / 1e3)).toFixed(1),
		};
	});

	for (const m of mats) { m[0]!.destroy(); m[1]!.destroy(); }
	for (const y of ys) y.destroy();
	for (const b of slotBufs.values()) b.destroy();
	for (const b of vSlotBufs.values()) b.destroy();
	xBuf.destroy(); xSumBuf.destroy();
	return results;
}

function routesFor(mode: "same" | "random", T: number, rand: () => number): number[][] {
	const pick = () => {
		const s = new Set<number>();
		while (s.size < TOPK) s.add(Math.floor(rand() * E));
		return [...s];
	};
	const first = pick();
	return Array.from({ length: T }, (_, t) => (mode === "same" || t === 0 ? first : pick()));
}

/**
 * Full 48-visit Inkling 2 Mini matmul steps (synthetic valid finite Q4 weights, matmuls-only):
 * - Verify (T=1, 2, 5, 9; same & random): landed 2.3b verify.ts vs stagedVerify_f16 (BK=1024 vec4)
 * - Prefill (T=16, 32, 64, 128, 256; random routing; LM head on final token):
 *   pure tiledGemm_f16 vs hybridPrefill_f16 (tiledGemm on dense QKV/Wo + stagedVerify_f16 on sparse MoE).
 */
async function benchInklingSteps(dev: Dev, bestF16R: 1 | 2) {
	const { device } = dev;
	const maxT = 256;
	const upload = ([w, s]: readonly [Uint32Array, Uint32Array]) => [storage(device, w), storage(device, s)];
	const qkvData = validRandomQ4(QKV, H, 11);
	const woData = validRandomQ4(H, ATTN, 12);
	const attn = Array.from({ length: PHYSICAL }, () => ({ qkv: upload(qkvData), wo: upload(woData) }));
	const gateData = validRandomQ4(E * INTER, H, 13);
	const upData = validRandomQ4(E * INTER, H, 14);
	const downData = validRandomQ4(E * H, INTER, 15);
	const stacks = Array.from({ length: EXPERT_SETS }, () => ({ gate: upload(gateData), up: upload(upData), down: upload(downData) }));
	const lm = upload(validRandomQ4(VOCAB, H, 16));
	await device.queue.onSubmittedWorkDone();

	// Max slot rows needed across all configs: at T=256 with cap=32, ~136 slots * 32 = 4352 rows (~40 MB partial).
	const maxSlotRows = 160 * 32;
	const hidden = storage(device, randomTensor(seededRandom(21), maxT * H, 0.5));
	const hiddenSum = storage(device, (Math.min(maxT, 16) * H / 32) * 4);
	const attnOut = storage(device, randomTensor(seededRandom(22), maxT * ATTN, 0.5));
	const attnSum = storage(device, (Math.min(maxT, 16) * ATTN / 32) * 4);
	const qkvOut = storage(device, maxT * QKV * 4);
	const hs = storage(device, maxSlotRows * INTER * 4);
	const hsSum = storage(device, (128 * 9 * INTER / 32) * 4);
	const partial = storage(device, maxSlotRows * H * 4);
	const logits = storage(device, 9 * VOCAB * 4);

	const ownedTemp: GPUBuffer[] = [];
	const track = (b: GPUBuffer) => { ownedTemp.push(b); return b; };

	interface StepSpec {
		regime: "verify" | "prefill";
		kernel: string;
		routing: "same" | "random";
		tokens: number;
		unionSum: number;
		lmTokens: number;
		steps: Step[];
	}
	const specs: StepSpec[] = [];

	// 1) Verify regime: T=1, 2, 5, 9 on same & random routing -> head-to-head 2.3b verify.ts vs stagedVerify_f16 (or f32 fallback)
	if (dev.subgroups) {
		const useF16 = dev.f16;
		const sLabel = useF16 ? `stagedVerify_f16_R${bestF16R}` : "stagedVerify_f32_R2";
		const sR: 1 | 2 = useF16 ? bestF16R : 2;
		for (const routing of ["same", "random"] as const) {
			for (const T of [1, 2, 5, 9]) {
				const rand = seededRandom(2000 + T + (routing === "same" ? 0 : 100));
				const layerRoutes = VISITS.map(() => routesFor(routing, T, rand));
				const vDense = track(storage(device, denseSlots(T)));
				const pDense = track(storage(device, densePrefillSlots(T)));

				// 2.3b verify.ts (R=2)
				const vSteps: Step[] = [];
				let vUnion = 0;
				VISITS.forEach((layer, vi) => {
					const stack = stacks[layer % EXPERT_SETS]!;
					const routes = layerRoutes[vi]!;
					const rt = buildRouting(T, routes, routes.map((r) => r.map(() => 1 / TOPK)));
					const U = rt.experts.length;
					vUnion += U;
					const slots = track(storage(device, rt.table));
					const src = track(storage(device, rt.src));
					const gates = track(storage(device, rt.gates));
					vSteps.push(
						xsumStep(dev, hidden, hiddenSum, T, H),
						verifyStep(dev, T, 2, false, attn[layer]!.qkv, hidden, hiddenSum, qkvOut, QKV, H, vDense, 1, false),
						xsumStep(dev, attnOut, attnSum, T, ATTN),
						verifyStep(dev, T, 2, false, attn[layer]!.wo, attnOut, attnSum, hidden, H, ATTN, vDense, 1, false),
						xsumStep(dev, hidden, hiddenSum, T, H),
						verifyStep(dev, T, 2, true, [...stack.gate, ...stack.up], hidden, hiddenSum, hs, INTER, H, slots, U, false),
						xsumStep(dev, hs, hsSum, U * T, INTER),
						verifyStep(dev, T, 2, false, stack.down, hs, hsSum, partial, H, INTER, slots, U, true),
						combineStep(dev, partial, hidden, src, gates, H, T, TOPK),
					);
				});
				vSteps.push(
					xsumStep(dev, hidden, hiddenSum, T, H),
					verifyStep(dev, T, 2, false, lm, hidden, hiddenSum, logits, VOCAB, H, vDense, 1, false),
				);
				specs.push({ regime: "verify", kernel: "2.3b_verify_R2", routing, tokens: T, unionSum: vUnion, lmTokens: T, steps: vSteps });

				// stagedVerify (BK=1024 vec4 f16)
				const sSteps: Step[] = [];
				let sUnion = 0;
				VISITS.forEach((layer, vi) => {
					const stack = stacks[layer % EXPERT_SETS]!;
					const routes = layerRoutes[vi]!;
					const rt = buildPrefillRouting(T, routes, routes.map((r) => r.map(() => 1 / TOPK)));
					const U = rt.slotCount;
					sUnion += rt.experts.length;
					const slots = track(storage(device, rt.table));
					const src = track(storage(device, rt.src));
					const gates = track(storage(device, rt.gates));
					sSteps.push(
						stagedStep(dev, { tokens: T, rowsPerSubgroup: sR, subgroups: 8, swiglu: false, useF16 }, attn[layer]!.qkv, hidden, qkvOut, QKV, H, pDense, 1, false),
						stagedStep(dev, { tokens: T, rowsPerSubgroup: sR, subgroups: 8, swiglu: false, useF16 }, attn[layer]!.wo, attnOut, hidden, H, ATTN, pDense, 1, false),
						stagedStep(dev, { tokens: T, rowsPerSubgroup: sR, subgroups: 8, swiglu: true, useF16 }, [...stack.gate, ...stack.up], hidden, hs, INTER, H, slots, U, false),
						stagedStep(dev, { tokens: T, rowsPerSubgroup: sR, subgroups: 8, swiglu: false, useF16 }, stack.down, hs, partial, H, INTER, slots, U, true),
						combineStep(dev, partial, hidden, src, gates, H, T, TOPK),
					);
				});
				sSteps.push(stagedStep(dev, { tokens: T, rowsPerSubgroup: sR, subgroups: 8, swiglu: false, useF16 }, lm, hidden, logits, VOCAB, H, pDense, 1, false));
				specs.push({ regime: "verify", kernel: sLabel, routing, tokens: T, unionSum: sUnion, lmTokens: T, steps: sSteps });
			}
		}
	}

	// 2) Prefill regime: T=16, 32, 64, 128, 256 (random routing, realistic T=1 LM head)
	// Compare pure tiledGemm vs routing-aware hybridPrefill (tiledGemm on dense + stagedVerify_f16 split-slots on MoE)
	const useF16 = dev.f16;
	const denseTile: TiledGemmVariant = { tileM: 64, swiglu: false, useF16 };
	const swigluTile: TiledGemmVariant = { tileM: 32, swiglu: true, useF16 };
	const canTiled = tiledWorkgroupStorageBytes(denseTile) <= dev.maxWgBytes && tiledWorkgroupStorageBytes(swigluTile) <= dev.maxWgBytes;
	const lmDense1 = track(storage(device, densePrefillSlots(1)));

	if (canTiled) {
		for (const T of [16, 32, 64, 128, 256]) {
			const rand = seededRandom(4000 + T);
			const layerRoutes = VISITS.map(() => routesFor("random", T, rand));
			const pDense = track(storage(device, densePrefillSlots(T)));

			// A) Pure tiledGemm (BN=32 for both dense & MoE, maxSlotTokens=min(T,32))
			const tileCap = Math.min(T, 32);
			const tiledRouted = VISITS.map((_, vi) => {
				const routes = layerRoutes[vi]!;
				const rt = buildPrefillRouting(T, routes, routes.map((r) => r.map(() => 1 / TOPK)), tileCap);
				return {
					experts: rt.experts.length,
					U: rt.slotCount,
					slots: track(storage(device, rt.table)),
					src: track(storage(device, rt.src)),
					gates: track(storage(device, rt.gates)),
				};
			});
			const tiledUnion = tiledRouted.reduce((a, b) => a + b.experts, 0);
			const tiledSteps: Step[] = [];
			VISITS.forEach((layer, vi) => {
				const stack = stacks[layer % EXPERT_SETS]!;
				const rl = tiledRouted[vi]!;
				tiledSteps.push(
					tiledStep(dev, denseTile, attn[layer]!.qkv, hidden, qkvOut, QKV, H, T, pDense, 1, false),
					tiledStep(dev, denseTile, attn[layer]!.wo, attnOut, hidden, H, ATTN, T, pDense, 1, false),
					tiledStep(dev, swigluTile, [...stack.gate, ...stack.up], hidden, hs, INTER, H, tileCap, rl.slots, rl.U, false),
					tiledStep(dev, denseTile, stack.down, hs, partial, H, INTER, tileCap, rl.slots, rl.U, true),
					combineStep(dev, partial, hidden, rl.src, rl.gates, H, T, TOPK),
				);
			});
			if (dev.subgroups) {
				tiledSteps.push(stagedStep(dev, { tokens: 1, rowsPerSubgroup: bestF16R, subgroups: 8, swiglu: false, useF16 }, lm, hidden, logits, VOCAB, H, lmDense1, 1, false));
			} else {
				tiledSteps.push(tiledStep(dev, denseTile, lm, hidden, logits, VOCAB, H, 1, lmDense1, 1, false));
			}
			specs.push({ regime: "prefill", kernel: `pureTiled_${useF16 ? "f16" : "f32"}`, routing: "random", tokens: T, unionSum: tiledUnion, lmTokens: 1, steps: tiledSteps });

			// B) Routing-aware hybridPrefill: tiledGemm on dense QKV/Wo + stagedVerify_f16 (maxSlotTokens=12) on sparse MoE!
			if (dev.subgroups && T <= 128) {
				const moeCap = T <= 32 ? 6 : 12;
				const moeR: 1 | 2 = useF16 ? bestF16R : 2;
				const hybridRouted = VISITS.map((_, vi) => {
					const routes = layerRoutes[vi]!;
					const rt = buildPrefillRouting(T, routes, routes.map((r) => r.map(() => 1 / TOPK)), moeCap);
					return {
						experts: rt.experts.length,
						U: rt.slotCount,
						slots: track(storage(device, rt.table)),
						src: track(storage(device, rt.src)),
						gates: track(storage(device, rt.gates)),
					};
				});
				const hybridSteps: Step[] = [];
				VISITS.forEach((layer, vi) => {
					const stack = stacks[layer % EXPERT_SETS]!;
					const rl = hybridRouted[vi]!;
					hybridSteps.push(
						tiledStep(dev, denseTile, attn[layer]!.qkv, hidden, qkvOut, QKV, H, T, pDense, 1, false),
						tiledStep(dev, denseTile, attn[layer]!.wo, attnOut, hidden, H, ATTN, T, pDense, 1, false),
						stagedStep(dev, { tokens: moeCap, rowsPerSubgroup: moeR, subgroups: 8, swiglu: true, useF16 }, [...stack.gate, ...stack.up], hidden, hs, INTER, H, rl.slots, rl.U, false),
						stagedStep(dev, { tokens: moeCap, rowsPerSubgroup: moeR, subgroups: 8, swiglu: false, useF16 }, stack.down, hs, partial, H, INTER, rl.slots, rl.U, true),
						combineStep(dev, partial, hidden, rl.src, rl.gates, H, T, TOPK),
					);
				});
				hybridSteps.push(stagedStep(dev, { tokens: 1, rowsPerSubgroup: moeR, subgroups: 8, swiglu: false, useF16 }, lm, hidden, logits, VOCAB, H, lmDense1, 1, false));
				specs.push({ regime: "prefill", kernel: `hybridPrefill_${useF16 ? "f16" : "f32"}`, routing: "random", tokens: T, unionSum: tiledUnion, lmTokens: 1, steps: hybridSteps });
			}
		}
	}

	// Untimed finite/nonzero validation of logits for EVERY 48-visit Inkling configuration!
	for (const s of specs) {
		runSteps(dev, s.steps);
		const sample = await readFloats(device, logits, 4096);
		const st = checkFiniteStats(sample);
		if (!st.finite || st.rms === 0) throw new Error(`Invalid Inkling output for ${s.kernel} ${s.routing} T=${s.tokens}: finite=${st.finite} rms=${st.rms}`);
	}
	log(`48-visit Inkling output validation PASSED (${specs.length}/${specs.length} finite & nonzero)`);

	const timings = await timeInterleaved(dev, specs.map((s) => s.steps));
	const expertBytes = 3 * q4ByteLength(INTER, H);
	const denseBytes = q4ByteLength(QKV, H) + q4ByteLength(H, ATTN);
	const denseFlopsPerTok = 2 * (QKV * H + H * ATTN);
	const expertFlopsPerTok = 2 * TOPK * (3 * INTER * H);

	const results = specs.map((s, i) => {
		const t = timings[i]!;
		const bytes = VISITS.length * denseBytes + s.unionSum * expertBytes + q4ByteLength(VOCAB, H);
		const flops = (VISITS.length * (denseFlopsPerTok + expertFlopsPerTok)) * s.tokens + 2 * VOCAB * H * s.lmTokens;
		return {
			regime: s.regime,
			kernel: s.kernel,
			routing: s.routing,
			tokens: s.tokens,
			meanUnionExperts: +(s.unionSum / VISITS.length).toFixed(2),
			avgToksPerExpert: +((s.tokens * TOPK) / Math.max(1, s.unionSum / VISITS.length)).toFixed(2),
			weightGB: +(bytes / 1e9).toFixed(3),
			bestMs: +t.best.toFixed(3),
			medianMs: +t.median.toFixed(3),
			weightGBps: +(bytes / (t.best / 1e3) / 1e9).toFixed(1),
			tflops: +(flops / (t.best / 1e3) / 1e12).toFixed(2),
			tokPerSec: +(s.tokens / (t.best / 1e3)).toFixed(1),
			medianTokPerSec: +(s.tokens / (t.median / 1e3)).toFixed(1),
		};
	});

	for (const b of [
		...attn.flatMap((a) => [...a.qkv, ...a.wo]),
		...stacks.flatMap((s) => [...s.gate, ...s.up, ...s.down]),
		...lm, hidden, hiddenSum, attnOut, attnSum, qkvOut, hs, hsSum, partial, logits, ...ownedTemp,
	]) b.destroy();

	return results;
}

async function main() {
	if (!Number.isSafeInteger(REPS) || REPS < 1 || !Number.isSafeInteger(EXPERT_SETS) || EXPERT_SETS < 1) {
		throw new RangeError("reps and expertSets must be positive integers");
	}
	const dev = await setup();
	try {
		const env = {
			vendor: dev.info.vendor,
			architecture: dev.info.architecture,
			userAgent: navigator.userAgent,
			subgroups: dev.subgroups,
			shaderF16: dev.f16,
			gpuTimestamps: dev.timestamps,
			maxWorkgroupStorageBytes: dev.maxWgBytes,
			reps: REPS,
			expertSets: EXPERT_SETS,
		};
		log(`adapter: ${env.vendor} ${env.architecture} · subgroups=${env.subgroups} · f16=${env.shaderF16} · wgMem=${env.maxWorkgroupStorageBytes}B · timestamps=${env.gpuTimestamps}`);

		// 1) Verification-first exactness suite
		const correctness: CorrectnessRow[] = [];
		if (dev.subgroups) {
			for (const useF16 of dev.f16 ? [false, true] : [false]) {
				for (const T of useF16 ? [1, 2, 5, 9, 12, 16] : [1, 2, 5, 9]) {
					for (const R of [1, 2] as const) {
						if (stagedWorkgroupStorageBytes({ tokens: T, rowsPerSubgroup: R, subgroups: 8, swiglu: false, useF16 }) <= dev.maxWgBytes) {
							correctness.push(await checkDenseKernel(dev, "staged", 515, 1152, T, { rowsPerSubgroup: R, useF16 }));
						}
					}
				}
				correctness.push(await checkMoEKernel(dev, "staged", 16, 256, 192, 4, 9, { rowsPerSubgroup: 2, useF16 }));
				// Explicit split-slot routing parity check (T=20 split into maxSlotTokens=6)
				correctness.push(await checkMoEKernel(dev, "staged", 16, 256, 192, 4, 20, { rowsPerSubgroup: 2, useF16, maxSlotTokens: 6 }));
			}
		}
		for (const useF16 of dev.f16 ? [false, true] : [false]) {
			for (const tileM of [32, 64] as const) {
				if (tiledWorkgroupStorageBytes({ tileM, swiglu: false, useF16 }) <= dev.maxWgBytes) {
					for (const T of [1, 16, 32, 73]) {
						correctness.push(await checkDenseKernel(dev, "tiled", 515, 1152, T, { tileM, useF16 }));
					}
				}
			}
			if (tiledWorkgroupStorageBytes({ tileM: 32, swiglu: true, useF16 }) <= dev.maxWgBytes) {
				for (const T of [1, 16, 37]) {
					correctness.push(await checkMoEKernel(dev, "tiled", 16, 256, 192, 4, T, { useF16, maxSlotTokens: Math.min(T, 32) }));
				}
			}
		}

		for (const c of correctness) {
			log(`check ${c.kernel} ${c.shape} T=${c.tokens}: max|gpu-ref|=${c.maxAbsErr.toExponential(2)} (${c.passed ? "PASS" : "FAIL"})`);
		}
		const passed = correctness.every((c) => c.passed) && dev.errors.length === 0;
		const f32MaxErr = Math.max(0, ...correctness.filter((c) => c.precision === "f32").map((c) => c.maxAbsErr));
		const f16MaxErr = Math.max(0, ...correctness.filter((c) => c.precision === "f16").map((c) => c.maxAbsErr));
		log(`correctness ${passed ? "PASSED" : "FAILED"} (${correctness.length} checks · f32 max=${f32MaxErr.toExponential(2)} · f16 max=${f16MaxErr.toExponential(2)})`);

		const result: Record<string, unknown> = { env, correctness, passed, f32MaxErr, f16MaxErr, gpuErrors: dev.errors };

		if (passed && !CHECK_ONLY) {
			const matrixSweep = await benchMatrixCrossover(dev);
			for (const r of matrixSweep) {
				log(`matrix ${r.kernel.padEnd(20)} T=${String(r.tokens).padStart(3)}: best ${r.bestMs.toFixed(3)} ms (med ${r.medianMs.toFixed(3)}) · ${r.weightGBps} GB/s · ${r.tflops} TFLOP/s · ${r.tokPerSec} tok/s`);
			}
			const r1Sum = matrixSweep.filter((x) => x.kernel === "stagedVerify_f16_R1" && (x.tokens === 5 || x.tokens === 9)).reduce((a, b) => a + b.bestMs, 0);
			const r2Sum = matrixSweep.filter((x) => x.kernel === "stagedVerify_f16_R2" && (x.tokens === 5 || x.tokens === 9)).reduce((a, b) => a + b.bestMs, 0);
			const bestF16R: 1 | 2 = r1Sum > 0 && r1Sum <= r2Sum ? 1 : 2;
			log(`selected stagedVerify_f16_R${bestF16R} for 48-visit Inkling steps`);

			const inklingSteps = await benchInklingSteps(dev, bestF16R);
			for (const r of inklingSteps) {
				log(`inkling ${r.regime.padEnd(7)} ${r.kernel.padEnd(20)} ${r.routing.padEnd(6)} T=${String(r.tokens).padStart(3)} (E=${r.meanUnionExperts}, ${r.avgToksPerExpert} tok/exp): best ${r.bestMs.toFixed(2)} ms · ${r.weightGBps} GB/s · ${r.tflops} TF/s · ${r.tokPerSec} tok/s`);
			}
			result.matrixSweep = matrixSweep;
			result.bestStagedR = bestF16R;
			result.inklingSteps = inklingSteps;
			result.gpuErrors = dev.errors;
		}

		(window as unknown as { benchResult: unknown }).benchResult = result;
		await fetch("result", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(result) });
		log("done");
	} finally {
		dev.device.destroy();
	}
}

main().catch((error) => {
	log(`ERROR: ${error instanceof Error ? error.message : String(error)}`);
	(window as unknown as { benchResult: unknown }).benchResult = { error: String(error) };
	void fetch("result", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ error: String(error) }) });
});
