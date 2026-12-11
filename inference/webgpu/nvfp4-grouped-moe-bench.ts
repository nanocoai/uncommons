// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Live Chrome WebGPU verification & real-shape 48-visit Inkling 2 Mini grouped MoE benchmark:
//   1. 10-case exactness suite vs FP64 CPU reference & landed single-token nvfp4-kernels.ts:
//      GPU tile-bucket planner bit-parity (K=8 & T=64 >8-token tile split), NVFP4 & MXFP8
//      K=1/K=4/K=8 (100% GPU indirect dispatch) + T=24 prefill split + residual add.
//   2. Real-shape 48-visit Inkling 2 Mini MoE sweep (H=2304, I=1152, E=128, topK=8,
//      44 NVFP4 + 4 MXFP8 visits across 2.20 GB distinct allocated expert banks):
//      - Speculative verification K=1, K=4, K=8 (uniform & Zipf-1.1 realistic shared routing)
//      - Prompt prefill routed MoE T=64 & T=128 (100% GPU indirect dispatch)
//      with full-array finite/nonzero verification on every timed output.

import { quantizeMXFP8, quantizeNVFP4, type MXFP8Tensor, type NVFP4Tensor } from "./fp-formats.ts";
import {
	createFpDecodePipeline,
	fpDims,
	fpWorkgroupsFor,
	type FpFormat,
	type FpVariant,
} from "./nvfp4-kernels.ts";
import {
	EXPERT_TILE_BYTES,
	EXPERT_TILE_U32S,
	buildGroupedMoePlan,
	createGroupedMoePipelines,
	groupedDownWorkgroupsX,
	groupedGateUpWorkgroupsX,
	groupedMoeDims,
	groupedPlanUniform,
	maxGroupedTiles,
	reduceTokensUniform,
	referenceGroupedMoe,
	type GroupedMoePipelines,
} from "./nvfp4-grouped-moe.ts";

const HIDDEN = 2304;
const INTER = 1152;
const EXPERTS = 128;
const TOPK = 8;
const NVFP4_VISITS = 44;
const MXFP8_VISITS = 4;
const NVFP4_BANK_LAYERS = 2;
const MXFP8_BANK_LAYERS = 1;

interface CheckRow {
	name: string;
	pass: boolean;
	maxErr: number;
	limit: number;
	note: string;
}

interface BenchRow {
	label: string;
	tokens: number;
	routing: string;
	avgActiveExperts: number;
	avgTiles: number;
	ungrouped48Ms: number | null;
	total48Ms: number;
	msPerTok: number;
	tokPerSec: number;
	speedupVsUngrouped: number | null;
	effGbPerSec: number;
	allOutputsFinite: boolean;
	pass: boolean;
	maxAbsErr: number;
	outputChecked: number;
	parityChecked: number;
}

interface Report {
	ok: boolean;
	gpuLifecycle: { devicesCreated: number; devicesDestroyed: number };
	adapter: string;
	subgroups: boolean;
	timestamps: boolean;
	gpuErrors: string[];
	checks: CheckRow[];
	checksPassed: number;
	checksTotal: number;
	worstErr: number;
	k1SingleBaselineMs: number;
	k8StageMs?: { plan: number; gateUp: number; down: number; reduce: number; directTotal: number };
	bench: BenchRow[];
	scopeNote: string;
}

function mulberry32(seed: number) {
	let a = seed >>> 0;
	return () => {
		a = (a + 0x6d2b79f5) >>> 0;
		let t = Math.imul(a ^ (a >>> 15), 1 | a);
		t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

function randF32(len: number, seed: number, scale = 0.5): Float32Array {
	const rng = mulberry32(seed);
	const out = new Float32Array(len);
	for (let i = 0; i < len; i++) out[i] = (rng() * 2 - 1) * scale;
	return out;
}

/** Generate distinct topK expert IDs per token using either uniform or Zipf(alpha) popularity. */
function makeRoutes(
	numTokens: number,
	topK: number,
	numExperts: number,
	zipfAlpha: number,
	seed: number,
): { ids: Uint32Array; weights: Float32Array } {
	const rng = mulberry32(seed);
	const cdf = new Float64Array(numExperts);
	let sum = 0;
	for (let e = 0; e < numExperts; e++) {
		sum += 1 / Math.pow(e + 1, zipfAlpha);
		cdf[e] = sum;
	}
	for (let e = 0; e < numExperts; e++) cdf[e] = cdf[e]! / sum;

	const ids = new Uint32Array(numTokens * topK);
	const weights = new Float32Array(numTokens * topK);
	for (let t = 0; t < numTokens; t++) {
		const picked = new Set<number>();
		while (picked.size < topK) {
			const u = rng();
			let lo = 0;
			let hi = numExperts - 1;
			while (lo < hi) {
				const mid = (lo + hi) >>> 1;
				if (cdf[mid]! < u) lo = mid + 1;
				else hi = mid;
			}
			picked.add(lo);
		}
		const arr = Array.from(picked);
		let wSum = 0;
		for (let k = 0; k < topK; k++) {
			ids[t * topK + k] = arr[k]!;
			const w = 0.2 + rng();
			weights[t * topK + k] = w;
			wSum += w;
		}
		for (let k = 0; k < topK; k++) weights[t * topK + k] = weights[t * topK + k]! / wSum;
	}
	return { ids, weights };
}

function uploadBuf(device: GPUDevice, data: ArrayBufferView | ArrayBuffer, usage: GPUBufferUsageFlags): GPUBuffer {
	const bytes = data instanceof ArrayBuffer ? data.byteLength : data.byteLength;
	const aligned = Math.max(4, Math.ceil(bytes / 4) * 4);
	const buf = device.createBuffer({ size: aligned, usage: usage | GPUBufferUsage.COPY_DST });
	if (data instanceof ArrayBuffer) device.queue.writeBuffer(buf, 0, data);
	else device.queue.writeBuffer(buf, 0, data.buffer, data.byteOffset, data.byteLength);
	return buf;
}

async function readBackF32(device: GPUDevice, src: GPUBuffer, count: number): Promise<Float32Array> {
	const bytes = count * 4;
	const st = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(src, 0, st, 0, bytes);
	device.queue.submit([enc.finish()]);
	await st.mapAsync(GPUMapMode.READ);
	const copy = new Float32Array(st.getMappedRange().slice(0));
	st.unmap();
	st.destroy();
	return copy;
}

async function readBackU32(device: GPUDevice, src: GPUBuffer, count: number): Promise<Uint32Array> {
	const bytes = count * 4;
	const st = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(src, 0, st, 0, bytes);
	device.queue.submit([enc.finish()]);
	await st.mapAsync(GPUMapMode.READ);
	const copy = new Uint32Array(st.getMappedRange().slice(0));
	st.unmap();
	st.destroy();
	return copy;
}

function checkFiniteNonZero(arr: Float32Array): boolean {
	let nz = false;
	for (let i = 0; i < arr.length; i++) {
		const v = arr[i]!;
		if (!Number.isFinite(v)) return false;
		if (v !== 0) nz = true;
	}
	return nz;
}

function maxAbsDiff(a: Float32Array, b: Float32Array): number {
	if (a.length !== b.length) return Infinity;
	let m = 0;
	for (let i = 0; i < a.length; i++) {
		const d = Math.abs(a[i]! - b[i]!);
		if (!Number.isFinite(d)) return Infinity;
		if (d > m) m = d;
	}
	return m;
}

function tileOnGpu(device: GPUDevice, src: GPUBuffer, srcBytes: number, dst: GPUBuffer, dstBytes: number) {
	const enc = device.createCommandEncoder();
	for (let off = 0; off < dstBytes; off += srcBytes) {
		const chunk = Math.min(srcBytes, dstBytes - off);
		enc.copyBufferToBuffer(src, 0, dst, off, chunk);
	}
	device.queue.submit([enc.finish()]);
}

function median(xs: number[]): number {
	const s = [...xs].sort((a, b) => a - b);
	return s[s.length >>> 1]!;
}

async function timePass(
	device: GPUDevice,
	timestamps: boolean,
	record: (cpass: GPUComputePassEncoder) => void,
	clear?: GPUBuffer,
): Promise<number> {
	if (!timestamps) {
		const t0 = performance.now();
		const enc = device.createCommandEncoder();
		if (clear) enc.clearBuffer(clear);
		const cpass = enc.beginComputePass();
		record(cpass);
		cpass.end();
		device.queue.submit([enc.finish()]);
		await device.queue.onSubmittedWorkDone();
		return performance.now() - t0;
	}
	const qs = device.createQuerySet({ type: "timestamp", count: 2 });
	const res = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
	const rd = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	if (clear) enc.clearBuffer(clear);
	const cpass = enc.beginComputePass({
		timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 },
	});
	record(cpass);
	cpass.end();
	enc.resolveQuerySet(qs, 0, 2, res, 0);
	enc.copyBufferToBuffer(res, 0, rd, 0, 16);
	device.queue.submit([enc.finish()]);
	await rd.mapAsync(GPUMapMode.READ);
	const ns = new BigInt64Array(rd.getMappedRange());
	const ms = Number(ns[1]! - ns[0]!) / 1e6;
	rd.unmap();
	rd.destroy();
	res.destroy();
	qs.destroy();
	return ms;
}

// ------------------------------------------------------------------ Exactness Checks

async function checkGpuTilePlanner(
	device: GPUDevice,
	pipes: GroupedMoePipelines,
	name: string,
	numTokens: number,
	topK: number,
	numExperts: number,
	zipfAlpha: number,
	seed: number,
): Promise<CheckRow> {
	const { ids } = makeRoutes(numTokens, topK, numExperts, zipfAlpha, seed);
	const cpuPlan = buildGroupedMoePlan(ids, numTokens, topK, numExperts);
	const capTiles = maxGroupedTiles(numTokens, topK, numExperts);
	const guWgX = groupedGateUpWorkgroupsX(INTER);
	const dnWgX = groupedDownWorkgroupsX(HIDDEN);

	const pBuf = uploadBuf(device, groupedPlanUniform(numTokens, topK, numExperts, guWgX, dnWgX), GPUBufferUsage.UNIFORM);
	const idBuf = uploadBuf(device, ids, GPUBufferUsage.STORAGE);
	const tileBuf = device.createBuffer({ size: capTiles * EXPERT_TILE_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	const indGu = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC });
	const indDn = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC });

	const bg = device.createBindGroup({
		layout: pipes.buildTiles.getBindGroupLayout(0),
		entries: [
			{ binding: 0, resource: { buffer: pBuf } },
			{ binding: 1, resource: { buffer: idBuf } },
			{ binding: 2, resource: { buffer: tileBuf } },
			{ binding: 3, resource: { buffer: indGu } },
			{ binding: 4, resource: { buffer: indDn } },
		],
	});
	const enc = device.createCommandEncoder();
	const cpass = enc.beginComputePass();
	cpass.setPipeline(pipes.buildTiles);
	cpass.setBindGroup(0, bg);
	cpass.dispatchWorkgroups(1);
	cpass.end();
	device.queue.submit([enc.finish()]);

	const [gpuTiles, gpuGu, gpuDn] = await Promise.all([
		readBackU32(device, tileBuf, cpuPlan.numTiles * EXPERT_TILE_U32S),
		readBackU32(device, indGu, 3),
		readBackU32(device, indDn, 3),
	]);
	for (const b of [pBuf, idBuf, tileBuf, indGu, indDn]) b.destroy();

	let diffs = 0;
	if (gpuGu[0] !== guWgX || gpuGu[1] !== cpuPlan.numTiles || gpuGu[2] !== 1) diffs++;
	if (gpuDn[0] !== dnWgX || gpuDn[1] !== cpuPlan.numTiles || gpuDn[2] !== 1) diffs++;
	for (let i = 0; i < cpuPlan.numTiles * EXPERT_TILE_U32S; i++) {
		if (gpuTiles[i] !== cpuPlan.tileData[i]) diffs++;
	}
	return {
		name,
		pass: diffs === 0,
		maxErr: diffs,
		limit: 0,
		note: `T=${numTokens} active=${cpuPlan.activeExperts} tiles=${cpuPlan.numTiles} diffs=${diffs}`,
	};
}

async function checkGroupedMoeExact(
	device: GPUDevice,
	pipes: GroupedMoePipelines,
	name: string,
	format: FpFormat,
	numTokens: number,
	useIndirect: boolean,
	addResidual: boolean,
	zipfAlpha: number,
	checkSingleParity: boolean,
	seed: number,
): Promise<CheckRow> {
	// Real-divisible compact test shape: hidden=256, inter=128, experts=16, topK=4
	const H = 256;
	const I = 128;
	const E = 16;
	const K = 4;
	const w13Raw = randF32(E * 2 * I * H, seed + 1, 0.35);
	const w2Raw = randF32(E * H * I, seed + 2, 0.35);
	const w13: NVFP4Tensor | MXFP8Tensor = format === "nvfp4"
		? quantizeNVFP4(w13Raw, E, 2 * I, H)
		: quantizeMXFP8(w13Raw, E, 2 * I, H);
	const w2: NVFP4Tensor | MXFP8Tensor = format === "nvfp4"
		? quantizeNVFP4(w2Raw, E, H, I)
		: quantizeMXFP8(w2Raw, E, H, I);

	const x = randF32(numTokens * H, seed + 3, 0.8);
	const residual = addResidual ? randF32(numTokens * H, seed + 4, 0.5) : new Float32Array(numTokens * H);
	const { ids, weights } = makeRoutes(numTokens, K, E, zipfAlpha, seed + 5);
	const ref = referenceGroupedMoe(format, w13, w2, x, ids, weights, numTokens, K, addResidual ? residual : undefined);
	const plan = buildGroupedMoePlan(ids, numTokens, K, E);
	const capTiles = maxGroupedTiles(numTokens, K, E);

	const w13B = uploadBuf(device, w13.weight, GPUBufferUsage.STORAGE);
	const s13B = uploadBuf(device, w13.scales, GPUBufferUsage.STORAGE);
	const w2B = uploadBuf(device, w2.weight, GPUBufferUsage.STORAGE);
	const s2B = uploadBuf(device, w2.scales, GPUBufferUsage.STORAGE);
	const es13B = format === "nvfp4" ? uploadBuf(device, (w13 as NVFP4Tensor).expertScales, GPUBufferUsage.STORAGE) : null;
	const es2B = format === "nvfp4" ? uploadBuf(device, (w2 as NVFP4Tensor).expertScales, GPUBufferUsage.STORAGE) : null;

	const xB = uploadBuf(device, x, GPUBufferUsage.STORAGE);
	const idB = uploadBuf(device, ids, GPUBufferUsage.STORAGE);
	const rwB = uploadBuf(device, weights, GPUBufferUsage.STORAGE);
	const actB = device.createBuffer({ size: numTokens * K * I * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	const pairOutB = device.createBuffer({ size: numTokens * K * H * 4, usage: GPUBufferUsage.STORAGE });
	const yB = uploadBuf(device, residual, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);

	const guWgX = groupedGateUpWorkgroupsX(I);
	const dnWgX = groupedDownWorkgroupsX(H);
	const pPlan = uploadBuf(device, groupedPlanUniform(numTokens, K, E, guWgX, dnWgX), GPUBufferUsage.UNIFORM);
	const pGu = uploadBuf(device, groupedMoeDims(format, I, H, K, plan.numTiles), GPUBufferUsage.UNIFORM);
	const pDn = uploadBuf(device, groupedMoeDims(format, H, I, K, plan.numTiles), GPUBufferUsage.UNIFORM);
	const pRed = uploadBuf(device, reduceTokensUniform(numTokens, H, K, addResidual), GPUBufferUsage.UNIFORM);

	const tileB = useIndirect
		? device.createBuffer({ size: capTiles * EXPERT_TILE_BYTES, usage: GPUBufferUsage.STORAGE })
		: uploadBuf(device, plan.tileData, GPUBufferUsage.STORAGE);
	const indGuB = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT });
	const indDnB = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT });

	const bgPlan = device.createBindGroup({
		layout: pipes.buildTiles.getBindGroupLayout(0),
		entries: [
			{ binding: 0, resource: { buffer: pPlan } },
			{ binding: 1, resource: { buffer: idB } },
			{ binding: 2, resource: { buffer: tileB } },
			{ binding: 3, resource: { buffer: indGuB } },
			{ binding: 4, resource: { buffer: indDnB } },
		],
	});

	const guPipe = format === "nvfp4" ? pipes.nvfp4GateUp : pipes.mxfp8GateUp;
	const dnPipe = format === "nvfp4" ? pipes.nvfp4Down : pipes.mxfp8Down;
	const guEntries: GPUBindGroupEntry[] = [
		{ binding: 0, resource: { buffer: w13B } },
		{ binding: 1, resource: { buffer: s13B } },
		{ binding: 2, resource: { buffer: xB } },
		{ binding: 3, resource: { buffer: actB } },
		{ binding: 4, resource: { buffer: pGu } },
		{ binding: 5, resource: { buffer: tileB } },
	];
	if (es13B) guEntries.push({ binding: 6, resource: { buffer: es13B } });
	const bgGu = device.createBindGroup({ layout: guPipe.getBindGroupLayout(0), entries: guEntries });

	const dnEntries: GPUBindGroupEntry[] = [
		{ binding: 0, resource: { buffer: w2B } },
		{ binding: 1, resource: { buffer: s2B } },
		{ binding: 2, resource: { buffer: actB } },
		{ binding: 3, resource: { buffer: pairOutB } },
		{ binding: 4, resource: { buffer: pDn } },
		{ binding: 5, resource: { buffer: tileB } },
		{ binding: 6, resource: { buffer: rwB } },
	];
	if (es2B) dnEntries.push({ binding: 7, resource: { buffer: es2B } });
	const bgDn = device.createBindGroup({ layout: dnPipe.getBindGroupLayout(0), entries: dnEntries });

	const bgRed = device.createBindGroup({
		layout: pipes.reduceTokens.getBindGroupLayout(0),
		entries: [
			{ binding: 0, resource: { buffer: pRed } },
			{ binding: 1, resource: { buffer: pairOutB } },
			{ binding: 2, resource: { buffer: yB } },
		],
	});

	const enc = device.createCommandEncoder();
	const cpass = enc.beginComputePass();
	if (useIndirect) {
		cpass.setPipeline(pipes.buildTiles);
		cpass.setBindGroup(0, bgPlan);
		cpass.dispatchWorkgroups(1);
	}
	cpass.setPipeline(guPipe);
	cpass.setBindGroup(0, bgGu);
	if (useIndirect) cpass.dispatchWorkgroupsIndirect(indGuB, 0);
	else cpass.dispatchWorkgroups(guWgX, plan.numTiles);

	cpass.setPipeline(dnPipe);
	cpass.setBindGroup(0, bgDn);
	if (useIndirect) cpass.dispatchWorkgroupsIndirect(indDnB, 0);
	else cpass.dispatchWorkgroups(dnWgX, plan.numTiles);

	cpass.setPipeline(pipes.reduceTokens);
	cpass.setBindGroup(0, bgRed);
	cpass.dispatchWorkgroups(Math.ceil(H / 64), numTokens);
	cpass.end();
	device.queue.submit([enc.finish()]);

	const [gpuAct, gpuOut] = await Promise.all([
		readBackF32(device, actB, numTokens * K * I),
		readBackF32(device, yB, numTokens * H),
	]);
	let err = Math.max(maxAbsDiff(gpuAct, ref.act), maxAbsDiff(gpuOut, ref.out));
	let parityNote = "";

	if (checkSingleParity && numTokens === 1) {
		const v: FpVariant = { format, load: "vec4", rowsPerLane: 1, reduce: "subgroup" };
		const sGuPipe = createFpDecodePipeline(device, v, "expertGateUp");
		const sDnPipe = createFpDecodePipeline(device, v, "expertDown");
		const sActB = device.createBuffer({ size: K * I * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
		const sOutB = uploadBuf(device, residual, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
		const dGu = uploadBuf(device, fpDims(format, "vec4", I, H, K), GPUBufferUsage.UNIFORM);
		const dDn = uploadBuf(device, fpDims(format, "vec4", H, I, K), GPUBufferUsage.UNIFORM);
		const sGuEntries: GPUBindGroupEntry[] = [
			{ binding: 0, resource: { buffer: w13B } },
			{ binding: 1, resource: { buffer: s13B } },
			{ binding: 2, resource: { buffer: xB } },
			{ binding: 3, resource: { buffer: sActB } },
			{ binding: 4, resource: { buffer: dGu } },
			{ binding: 6, resource: { buffer: idB } },
		];
		if (es13B) sGuEntries.push({ binding: 5, resource: { buffer: es13B } });
		const sDnEntries: GPUBindGroupEntry[] = [
			{ binding: 0, resource: { buffer: w2B } },
			{ binding: 1, resource: { buffer: s2B } },
			{ binding: 2, resource: { buffer: sActB } },
			{ binding: 3, resource: { buffer: sOutB } },
			{ binding: 4, resource: { buffer: dDn } },
			{ binding: 6, resource: { buffer: idB } },
			{ binding: 7, resource: { buffer: rwB } },
		];
		if (es2B) sDnEntries.push({ binding: 5, resource: { buffer: es2B } });

		const enc2 = device.createCommandEncoder();
		const cp2 = enc2.beginComputePass();
		cp2.setPipeline(sGuPipe);
		cp2.setBindGroup(0, device.createBindGroup({ layout: sGuPipe.getBindGroupLayout(0), entries: sGuEntries }));
		cp2.dispatchWorkgroups(fpWorkgroupsFor(I, v), K);
		cp2.setPipeline(sDnPipe);
		cp2.setBindGroup(0, device.createBindGroup({ layout: sDnPipe.getBindGroupLayout(0), entries: sDnEntries }));
		cp2.dispatchWorkgroups(fpWorkgroupsFor(H, v));
		cp2.end();
		device.queue.submit([enc2.finish()]);
		const sOut = await readBackF32(device, sOutB, H);
		const pDiff = maxAbsDiff(gpuOut, sOut);
		err = Math.max(err, pDiff);
		parityNote = ` vs-single=${pDiff.toExponential(2)}`;
		for (const b of [sActB, sOutB, dGu, dDn]) b.destroy();
	}

	for (const b of [w13B, s13B, w2B, s2B, xB, idB, rwB, actB, pairOutB, yB, pPlan, pGu, pDn, pRed, tileB, indGuB, indDnB]) {
		b.destroy();
	}
	if (es13B) es13B.destroy();
	if (es2B) es2B.destroy();

	const limit = 2e-5;
	return {
		name,
		pass: err <= limit && checkFiniteNonZero(gpuOut),
		maxErr: err,
		limit,
		note: `T=${numTokens} tiles=${plan.numTiles} ${useIndirect ? "indirect" : "direct"} err=${err.toExponential(2)}${parityNote}`,
	};
}

// ------------------------------------------------------------------ Real-Shape 48-Visit Benchmark

interface LayerBank {
	w13: GPUBuffer;
	s13: GPUBuffer;
	w2: GPUBuffer;
	s2: GPUBuffer;
	es13?: GPUBuffer;
	es2?: GPUBuffer;
}

function buildColdExpertBanks(device: GPUDevice): { nvBanks: LayerBank[]; mxBanks: LayerBank[] } {
	// Seed 1 expert of NVFP4 & MXFP8 (real Inkling shapes: w13=[2304,2304], w2=[2304,1152]), then GPU-tile across 128 experts x multi-layer banks
	const nvSeedW13 = quantizeNVFP4(randF32(2 * INTER * HIDDEN, 7001, 0.25), 1, 2 * INTER, HIDDEN);
	const nvSeedW2 = quantizeNVFP4(randF32(HIDDEN * INTER, 7002, 0.25), 1, HIDDEN, INTER);
	const mxSeedW13 = quantizeMXFP8(randF32(2 * INTER * HIDDEN, 7003, 0.25), 1, 2 * INTER, HIDDEN);
	const mxSeedW2 = quantizeMXFP8(randF32(HIDDEN * INTER, 7004, 0.25), 1, HIDDEN, INTER);

	const sNvW13 = uploadBuf(device, nvSeedW13.weight, GPUBufferUsage.COPY_SRC);
	const sNvS13 = uploadBuf(device, nvSeedW13.scales, GPUBufferUsage.COPY_SRC);
	const sNvW2 = uploadBuf(device, nvSeedW2.weight, GPUBufferUsage.COPY_SRC);
	const sNvS2 = uploadBuf(device, nvSeedW2.scales, GPUBufferUsage.COPY_SRC);
	const sMxW13 = uploadBuf(device, mxSeedW13.weight, GPUBufferUsage.COPY_SRC);
	const sMxS13 = uploadBuf(device, mxSeedW13.scales, GPUBufferUsage.COPY_SRC);
	const sMxW2 = uploadBuf(device, mxSeedW2.weight, GPUBufferUsage.COPY_SRC);
	const sMxS2 = uploadBuf(device, mxSeedW2.scales, GPUBufferUsage.COPY_SRC);

	const mkTiled = (seed: GPUBuffer, oneBytes: number, count: number) => {
		const b = device.createBuffer({ size: oneBytes * count, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		tileOnGpu(device, seed, oneBytes, b, oneBytes * count);
		return b;
	};

	const esArr = Float32Array.from({ length: EXPERTS }, (_, e) => nvSeedW13.expertScales[0]! * (0.9 + (e % 7) * 0.03));
	const es2Arr = Float32Array.from({ length: EXPERTS }, (_, e) => nvSeedW2.expertScales[0]! * (0.9 + (e % 5) * 0.04));

	const nvBanks: LayerBank[] = [];
	for (let l = 0; l < NVFP4_BANK_LAYERS; l++) {
		nvBanks.push({
			w13: mkTiled(sNvW13, nvSeedW13.weight.byteLength, EXPERTS),
			s13: mkTiled(sNvS13, nvSeedW13.scales.byteLength, EXPERTS),
			w2: mkTiled(sNvW2, nvSeedW2.weight.byteLength, EXPERTS),
			s2: mkTiled(sNvS2, nvSeedW2.scales.byteLength, EXPERTS),
			es13: uploadBuf(device, esArr, GPUBufferUsage.STORAGE),
			es2: uploadBuf(device, es2Arr, GPUBufferUsage.STORAGE),
		});
	}
	const mxBanks: LayerBank[] = [];
	for (let l = 0; l < MXFP8_BANK_LAYERS; l++) {
		mxBanks.push({
			w13: mkTiled(sMxW13, mxSeedW13.weight.byteLength, EXPERTS),
			s13: mkTiled(sMxS13, mxSeedW13.scales.byteLength, EXPERTS),
			w2: mkTiled(sMxW2, mxSeedW2.weight.byteLength, EXPERTS),
			s2: mkTiled(sMxS2, mxSeedW2.scales.byteLength, EXPERTS),
		});
	}
	for (const s of [sNvW13, sNvS13, sNvW2, sNvS2, sMxW13, sMxS13, sMxW2, sMxS2]) s.destroy();
	return { nvBanks, mxBanks };
}

async function runBenchmarks(
	device: GPUDevice,
	pipes: GroupedMoePipelines,
	timestamps: boolean,
): Promise<{ k1SingleBaselineMs: number; rows: BenchRow[]; k8StageMs?: Report["k8StageMs"] }> {
	const { nvBanks, mxBanks } = buildColdExpertBanks(device);
	await device.queue.onSubmittedWorkDone();

	const maxT = 128;
	const xBuf = uploadBuf(device, randF32(maxT * HIDDEN, 8100, 0.5), GPUBufferUsage.STORAGE);
	const actBuf = device.createBuffer({ size: maxT * TOPK * INTER * 4, usage: GPUBufferUsage.STORAGE });
	const pairOutBuf = device.createBuffer({ size: maxT * TOPK * HIDDEN * 4, usage: GPUBufferUsage.STORAGE });
	const yBuf = device.createBuffer({ size: 48 * maxT * HIDDEN * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
	const baselineY = device.createBuffer({ size: 48 * maxT * HIDDEN * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });

	// 1. Landed single-token nvfp4-kernels.ts K=1 baseline (44 NVFP4 + 4 MXFP8 visits, SAME 8 route patterns!)
	const nvVar: FpVariant = { format: "nvfp4", load: "vec4", rowsPerLane: 1, reduce: "subgroup" };
	const mxVar: FpVariant = { format: "mxfp8", load: "vec4", rowsPerLane: 1, reduce: "subgroup" };
	const sNvGu = createFpDecodePipeline(device, nvVar, "expertGateUp");
	const sNvDn = createFpDecodePipeline(device, nvVar, "expertDown");
	const sMxGu = createFpDecodePipeline(device, mxVar, "expertGateUp");
	const sMxDn = createFpDecodePipeline(device, mxVar, "expertDown");

	const dNvGuS = uploadBuf(device, fpDims("nvfp4", "vec4", INTER, HIDDEN, TOPK), GPUBufferUsage.UNIFORM);
	const dNvDnS = uploadBuf(device, fpDims("nvfp4", "vec4", HIDDEN, INTER, TOPK), GPUBufferUsage.UNIFORM);
	const dMxGuS = uploadBuf(device, fpDims("mxfp8", "vec4", INTER, HIDDEN, TOPK), GPUBufferUsage.UNIFORM);
	const dMxDnS = uploadBuf(device, fpDims("mxfp8", "vec4", HIDDEN, INTER, TOPK), GPUBufferUsage.UNIFORM);

	const k1Patterns = Array.from({ length: 8 }, (_, p) => makeRoutes(1, TOPK, EXPERTS, 0.0, 8300 + p));
	const k1IdBs = k1Patterns.map((rp) => uploadBuf(device, rp.ids, GPUBufferUsage.STORAGE));
	const k1RwBs = k1Patterns.map((rp) => uploadBuf(device, rp.weights, GPUBufferUsage.STORAGE));

	const sNvGuBgs = Array.from({ length: NVFP4_VISITS }, (_, v) => {
		const b = nvBanks[v % NVFP4_BANK_LAYERS]!;
		const idB = k1IdBs[v % k1IdBs.length]!;
		return device.createBindGroup({
			layout: sNvGu.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: b.w13 } },
				{ binding: 1, resource: { buffer: b.s13 } },
				{ binding: 2, resource: { buffer: xBuf } },
				{ binding: 3, resource: { buffer: actBuf } },
				{ binding: 4, resource: { buffer: dNvGuS } },
				{ binding: 5, resource: { buffer: b.es13! } },
				{ binding: 6, resource: { buffer: idB } },
			],
		});
	});
	const sNvDnBgs = Array.from({ length: NVFP4_VISITS }, (_, v) => {
		const b = nvBanks[v % NVFP4_BANK_LAYERS]!;
		const idB = k1IdBs[v % k1IdBs.length]!;
		const rwB = k1RwBs[v % k1RwBs.length]!;
		return device.createBindGroup({
			layout: sNvDn.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: b.w2 } },
				{ binding: 1, resource: { buffer: b.s2 } },
				{ binding: 2, resource: { buffer: actBuf } },
				{ binding: 3, resource: { buffer: yBuf, offset: v * HIDDEN * 4, size: HIDDEN * 4 } },
				{ binding: 4, resource: { buffer: dNvDnS } },
				{ binding: 5, resource: { buffer: b.es2! } },
				{ binding: 6, resource: { buffer: idB } },
				{ binding: 7, resource: { buffer: rwB } },
			],
		});
	});
	const sMxGuBgs = Array.from({ length: MXFP8_VISITS }, (_, v) => {
		const b = mxBanks[v % MXFP8_BANK_LAYERS]!;
		const idB = k1IdBs[(NVFP4_VISITS + v) % k1IdBs.length]!;
		return device.createBindGroup({
			layout: sMxGu.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: b.w13 } },
				{ binding: 1, resource: { buffer: b.s13 } },
				{ binding: 2, resource: { buffer: xBuf } },
				{ binding: 3, resource: { buffer: actBuf } },
				{ binding: 4, resource: { buffer: dMxGuS } },
				{ binding: 6, resource: { buffer: idB } },
			],
		});
	});
	const sMxDnBgs = Array.from({ length: MXFP8_VISITS }, (_, v) => {
		const b = mxBanks[v % MXFP8_BANK_LAYERS]!;
		const idB = k1IdBs[(NVFP4_VISITS + v) % k1IdBs.length]!;
		const rwB = k1RwBs[(NVFP4_VISITS + v) % k1RwBs.length]!;
		return device.createBindGroup({
			layout: sMxDn.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: b.w2 } },
				{ binding: 1, resource: { buffer: b.s2 } },
				{ binding: 2, resource: { buffer: actBuf } },
				{ binding: 3, resource: { buffer: yBuf, offset: (NVFP4_VISITS + v) * HIDDEN * 4, size: HIDDEN * 4 } },
				{ binding: 4, resource: { buffer: dMxDnS } },
				{ binding: 6, resource: { buffer: idB } },
				{ binding: 7, resource: { buffer: rwB } },
			],
		});
	});

	const runSingleK1 = (cpass: GPUComputePassEncoder) => {
		const guWg = fpWorkgroupsFor(INTER, nvVar);
		const dnWg = fpWorkgroupsFor(HIDDEN, nvVar);
		for (let v = 0; v < NVFP4_VISITS; v++) {
			cpass.setPipeline(sNvGu);
			cpass.setBindGroup(0, sNvGuBgs[v]!);
			cpass.dispatchWorkgroups(guWg, TOPK);
			cpass.setPipeline(sNvDn);
			cpass.setBindGroup(0, sNvDnBgs[v]!);
			cpass.dispatchWorkgroups(dnWg);
		}
		for (let v = 0; v < MXFP8_VISITS; v++) {
			cpass.setPipeline(sMxGu);
			cpass.setBindGroup(0, sMxGuBgs[v]!);
			cpass.dispatchWorkgroups(guWg, TOPK);
			cpass.setPipeline(sMxDn);
			cpass.setBindGroup(0, sMxDnBgs[v]!);
			cpass.dispatchWorkgroups(dnWg);
		}
	};
	for (let w = 0; w < 2; w++) await timePass(device, timestamps, runSingleK1, yBuf);
	const tBase: number[] = [];
	for (let r = 0; r < 7; r++) tBase.push(await timePass(device, timestamps, runSingleK1, yBuf));
	const k1SingleBaselineMs = median(tBase);

	for (const b of [...k1IdBs, ...k1RwBs]) b.destroy();

	// 2. Grouped multi-token sweep (100% GPU-resident indirect dispatch: buildTiles -> GateUp -> Down -> reduceTokens)
	const configs: { label: string; tokens: number; zipf: number; routing: string }[] = [
		{ label: "Decode K=1 (uniform)", tokens: 1, zipf: 0.0, routing: "uniform" },
		{ label: "Verify K=4 (uniform)", tokens: 4, zipf: 0.0, routing: "uniform" },
		{ label: "Verify K=4 (Zipf 1.1)", tokens: 4, zipf: 1.1, routing: "zipf-1.1" },
		{ label: "Verify K=8 (uniform)", tokens: 8, zipf: 0.0, routing: "uniform" },
		{ label: "Verify K=8 (Zipf 1.1)", tokens: 8, zipf: 1.1, routing: "zipf-1.1" },
		{ label: "Prefill T=64 (Zipf 1.1)", tokens: 64, zipf: 1.1, routing: "zipf-1.1" },
		{ label: "Prefill T=128 (Zipf 1.1)", tokens: 128, zipf: 1.1, routing: "zipf-1.1" },
	];

	const guWgX = groupedGateUpWorkgroupsX(INTER);
	const dnWgX = groupedDownWorkgroupsX(HIDDEN);
	const redWgX = Math.ceil(HIDDEN / 64);

	// Expert byte sizes: NVFP4 w13+w2 = 4.478976 MB/expert, MXFP8 w13+w2 = 8.211456 MB/expert
	const nvExpertBytes = (2 * INTER * HIDDEN * 9) / 16 + (HIDDEN * INTER * 9) / 16;
	const mxExpertBytes = (2 * INTER * HIDDEN * 33) / 32 + (HIDDEN * INTER * 33) / 32;

	const rows: BenchRow[] = [];
	let k8StageMs: { plan: number; gateUp: number; down: number; reduce: number; directTotal: number } | undefined;
	for (let ci = 0; ci < configs.length; ci++) {
		const cfg = configs[ci]!;
		const T = cfg.tokens;
		const capTiles = maxGroupedTiles(T, TOPK, EXPERTS);

		// Generate 8 distinct per-visit routing patterns so tiles & active experts reflect real visit variation
		const routePatterns = Array.from({ length: 8 }, (_, p) => makeRoutes(T, TOPK, EXPERTS, cfg.zipf, 8300 + ci * 31 + p));
		const plans = routePatterns.map((rp) => buildGroupedMoePlan(rp.ids, T, TOPK, EXPERTS));
		const avgActiveExperts = plans.reduce((a, p) => a + p.activeExperts, 0) / plans.length;
		const avgTiles = plans.reduce((a, p) => a + p.numTiles, 0) / plans.length;

		const idBufs = routePatterns.map((rp) => uploadBuf(device, rp.ids, GPUBufferUsage.STORAGE));
		const rwBufs = routePatterns.map((rp) => uploadBuf(device, rp.weights, GPUBufferUsage.STORAGE));
		const tileBuf = device.createBuffer({ size: capTiles * EXPERT_TILE_BYTES, usage: GPUBufferUsage.STORAGE });
		const indGuBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT });
		const indDnBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT });

		const pPlan = uploadBuf(device, groupedPlanUniform(T, TOPK, EXPERTS, guWgX, dnWgX), GPUBufferUsage.UNIFORM);
		const pNvGu = uploadBuf(device, groupedMoeDims("nvfp4", INTER, HIDDEN, TOPK, capTiles), GPUBufferUsage.UNIFORM);
		const pNvDn = uploadBuf(device, groupedMoeDims("nvfp4", HIDDEN, INTER, TOPK, capTiles), GPUBufferUsage.UNIFORM);
		const pMxGu = uploadBuf(device, groupedMoeDims("mxfp8", INTER, HIDDEN, TOPK, capTiles), GPUBufferUsage.UNIFORM);
		const pMxDn = uploadBuf(device, groupedMoeDims("mxfp8", HIDDEN, INTER, TOPK, capTiles), GPUBufferUsage.UNIFORM);
		const pRed = uploadBuf(device, reduceTokensUniform(T, HIDDEN, TOPK, false), GPUBufferUsage.UNIFORM);

		const planBgs = idBufs.map((idB) => device.createBindGroup({
			layout: pipes.buildTiles.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pPlan } },
				{ binding: 1, resource: { buffer: idB } },
				{ binding: 2, resource: { buffer: tileBuf } },
				{ binding: 3, resource: { buffer: indGuBuf } },
				{ binding: 4, resource: { buffer: indDnBuf } },
			],
		}));
		const nvGuBgs = nvBanks.map((b) => device.createBindGroup({
			layout: pipes.nvfp4GateUp.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: b.w13 } },
				{ binding: 1, resource: { buffer: b.s13 } },
				{ binding: 2, resource: { buffer: xBuf } },
				{ binding: 3, resource: { buffer: actBuf } },
				{ binding: 4, resource: { buffer: pNvGu } },
				{ binding: 5, resource: { buffer: tileBuf } },
				{ binding: 6, resource: { buffer: b.es13! } },
			],
		}));
		const nvDnBgs = Array.from({ length: NVFP4_VISITS }, (_, v) => {
			const b = nvBanks[v % NVFP4_BANK_LAYERS]!;
			const rwB = rwBufs[v % rwBufs.length]!;
			return device.createBindGroup({
				layout: pipes.nvfp4Down.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: b.w2 } },
					{ binding: 1, resource: { buffer: b.s2 } },
					{ binding: 2, resource: { buffer: actBuf } },
					{ binding: 3, resource: { buffer: pairOutBuf } },
					{ binding: 4, resource: { buffer: pNvDn } },
					{ binding: 5, resource: { buffer: tileBuf } },
					{ binding: 6, resource: { buffer: rwB } },
					{ binding: 7, resource: { buffer: b.es2! } },
				],
			});
		});
		const mxGuBgs = mxBanks.map((b) => device.createBindGroup({
			layout: pipes.mxfp8GateUp.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: b.w13 } },
				{ binding: 1, resource: { buffer: b.s13 } },
				{ binding: 2, resource: { buffer: xBuf } },
				{ binding: 3, resource: { buffer: actBuf } },
				{ binding: 4, resource: { buffer: pMxGu } },
				{ binding: 5, resource: { buffer: tileBuf } },
			],
		}));
		const mxDnBgs = Array.from({ length: MXFP8_VISITS }, (_, v) => {
			const b = mxBanks[v % MXFP8_BANK_LAYERS]!;
			const rwB = rwBufs[(NVFP4_VISITS + v) % rwBufs.length]!;
			return device.createBindGroup({
				layout: pipes.mxfp8Down.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: b.w2 } },
					{ binding: 1, resource: { buffer: b.s2 } },
					{ binding: 2, resource: { buffer: actBuf } },
					{ binding: 3, resource: { buffer: pairOutBuf } },
					{ binding: 4, resource: { buffer: pMxDn } },
					{ binding: 5, resource: { buffer: tileBuf } },
					{ binding: 6, resource: { buffer: rwB } },
				],
			});
		});
		const redBgs = Array.from({ length: 48 }, (_, v) => device.createBindGroup({
			layout: pipes.reduceTokens.getBindGroupLayout(0), entries: [
				{ binding: 0, resource: { buffer: pRed } }, { binding: 1, resource: { buffer: pairOutBuf } },
				{ binding: 2, resource: { buffer: yBuf, offset: v * T * HIDDEN * 4, size: T * HIDDEN * 4 } },
			],
		}));

		const runGrouped48 = (cpass: GPUComputePassEncoder) => {
			for (let v = 0; v < NVFP4_VISITS; v++) {
				cpass.setPipeline(pipes.buildTiles);
				cpass.setBindGroup(0, planBgs[v % planBgs.length]!);
				cpass.dispatchWorkgroups(1);
				cpass.setPipeline(pipes.nvfp4GateUp);
				cpass.setBindGroup(0, nvGuBgs[v % NVFP4_BANK_LAYERS]!);
				cpass.dispatchWorkgroupsIndirect(indGuBuf, 0);
				cpass.setPipeline(pipes.nvfp4Down);
				cpass.setBindGroup(0, nvDnBgs[v]!);
				cpass.dispatchWorkgroupsIndirect(indDnBuf, 0);
				cpass.setPipeline(pipes.reduceTokens);
				cpass.setBindGroup(0, redBgs[v]!);
				cpass.dispatchWorkgroups(redWgX, T);
			}
			for (let v = 0; v < MXFP8_VISITS; v++) {
				cpass.setPipeline(pipes.buildTiles);
				cpass.setBindGroup(0, planBgs[(NVFP4_VISITS + v) % planBgs.length]!);
				cpass.dispatchWorkgroups(1);
				cpass.setPipeline(pipes.mxfp8GateUp);
				cpass.setBindGroup(0, mxGuBgs[v % MXFP8_BANK_LAYERS]!);
				cpass.dispatchWorkgroupsIndirect(indGuBuf, 0);
				cpass.setPipeline(pipes.mxfp8Down);
				cpass.setBindGroup(0, mxDnBgs[v]!);
				cpass.dispatchWorkgroupsIndirect(indDnBuf, 0);
				cpass.setPipeline(pipes.reduceTokens);
				cpass.setBindGroup(0, redBgs[NVFP4_VISITS + v]!);
				cpass.dispatchWorkgroups(redWgX, T);
			}
		};

		// Paired ungrouped baseline (landed nvfp4-kernels.ts run T times per visit on the EXACT same routePatterns)
		let ungrouped48Ms: number | null = null;
		let speedupVsUngrouped: number | null = null;
		const times: number[] = [];
		if (T <= 8) {
			const tokIds: GPUBuffer[][] = routePatterns.map((rp) =>
				Array.from({ length: T }, (_, t) => uploadBuf(device, rp.ids.subarray(t * TOPK, (t + 1) * TOPK), GPUBufferUsage.STORAGE)),
			);
			const tokRws: GPUBuffer[][] = routePatterns.map((rp) =>
				Array.from({ length: T }, (_, t) => uploadBuf(device, rp.weights.subarray(t * TOPK, (t + 1) * TOPK), GPUBufferUsage.STORAGE)),
			);
			const uNvGu: GPUBindGroup[][] = Array.from({ length: NVFP4_VISITS }, (_, v) => {
				const b = nvBanks[v % NVFP4_BANK_LAYERS]!;
				const p = v % routePatterns.length;
				return Array.from({ length: T }, (_, t) => device.createBindGroup({
					layout: sNvGu.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: b.w13 } },
						{ binding: 1, resource: { buffer: b.s13 } },
						{ binding: 2, resource: { buffer: xBuf, offset: t * HIDDEN * 4, size: HIDDEN * 4 } },
						{ binding: 3, resource: { buffer: actBuf } },
						{ binding: 4, resource: { buffer: dNvGuS } },
						{ binding: 5, resource: { buffer: b.es13! } },
						{ binding: 6, resource: { buffer: tokIds[p]![t]! } },
					],
				}));
			});
			const uNvDn: GPUBindGroup[][] = Array.from({ length: NVFP4_VISITS }, (_, v) => {
				const b = nvBanks[v % NVFP4_BANK_LAYERS]!;
				const p = v % routePatterns.length;
				return Array.from({ length: T }, (_, t) => device.createBindGroup({
					layout: sNvDn.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: b.w2 } },
						{ binding: 1, resource: { buffer: b.s2 } },
						{ binding: 2, resource: { buffer: actBuf } },
						{ binding: 3, resource: { buffer: baselineY, offset: (v * T + t) * HIDDEN * 4, size: HIDDEN * 4 } },
						{ binding: 4, resource: { buffer: dNvDnS } },
						{ binding: 5, resource: { buffer: b.es2! } },
						{ binding: 6, resource: { buffer: tokIds[p]![t]! } },
						{ binding: 7, resource: { buffer: tokRws[p]![t]! } },
					],
				}));
			});
			const uMxGu: GPUBindGroup[][] = Array.from({ length: MXFP8_VISITS }, (_, v) => {
				const b = mxBanks[v % MXFP8_BANK_LAYERS]!;
				const p = (NVFP4_VISITS + v) % routePatterns.length;
				return Array.from({ length: T }, (_, t) => device.createBindGroup({
					layout: sMxGu.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: b.w13 } },
						{ binding: 1, resource: { buffer: b.s13 } },
						{ binding: 2, resource: { buffer: xBuf, offset: t * HIDDEN * 4, size: HIDDEN * 4 } },
						{ binding: 3, resource: { buffer: actBuf } },
						{ binding: 4, resource: { buffer: dMxGuS } },
						{ binding: 6, resource: { buffer: tokIds[p]![t]! } },
					],
				}));
			});
			const uMxDn: GPUBindGroup[][] = Array.from({ length: MXFP8_VISITS }, (_, v) => {
				const b = mxBanks[v % MXFP8_BANK_LAYERS]!;
				const p = (NVFP4_VISITS + v) % routePatterns.length;
				return Array.from({ length: T }, (_, t) => device.createBindGroup({
					layout: sMxDn.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: b.w2 } },
						{ binding: 1, resource: { buffer: b.s2 } },
						{ binding: 2, resource: { buffer: actBuf } },
						{ binding: 3, resource: { buffer: baselineY, offset: ((NVFP4_VISITS + v) * T + t) * HIDDEN * 4, size: HIDDEN * 4 } },
						{ binding: 4, resource: { buffer: dMxDnS } },
						{ binding: 6, resource: { buffer: tokIds[p]![t]! } },
						{ binding: 7, resource: { buffer: tokRws[p]![t]! } },
					],
				}));
			});
			const sGuWg = fpWorkgroupsFor(INTER, nvVar);
			const sDnWg = fpWorkgroupsFor(HIDDEN, nvVar);
			const runUngrouped = (cpass: GPUComputePassEncoder) => {
				for (let v = 0; v < NVFP4_VISITS; v++) {
					for (let t = 0; t < T; t++) {
						cpass.setPipeline(sNvGu);
						cpass.setBindGroup(0, uNvGu[v]![t]!);
						cpass.dispatchWorkgroups(sGuWg, TOPK);
						cpass.setPipeline(sNvDn);
						cpass.setBindGroup(0, uNvDn[v]![t]!);
						cpass.dispatchWorkgroups(sDnWg);
					}
				}
				for (let v = 0; v < MXFP8_VISITS; v++) {
					for (let t = 0; t < T; t++) {
						cpass.setPipeline(sMxGu);
						cpass.setBindGroup(0, uMxGu[v]![t]!);
						cpass.dispatchWorkgroups(sGuWg, TOPK);
						cpass.setPipeline(sMxDn);
						cpass.setBindGroup(0, uMxDn[v]![t]!);
						cpass.dispatchWorkgroups(sDnWg);
					}
				}
			};
			for (let w = 0; w < 2; w++) { await timePass(device, timestamps, runUngrouped, baselineY); await timePass(device, timestamps, runGrouped48, yBuf); }
			const uTimes: number[] = [];
			for (let r = 0; r < 7; r++) {
				if (r % 2 === 0) { uTimes.push(await timePass(device, timestamps, runUngrouped, baselineY)); times.push(await timePass(device, timestamps, runGrouped48, yBuf)); }
				else { times.push(await timePass(device, timestamps, runGrouped48, yBuf)); uTimes.push(await timePass(device, timestamps, runUngrouped, baselineY)); }
			}
			ungrouped48Ms = median(uTimes);
			for (const arr of [...tokIds, ...tokRws]) for (const b of arr) b.destroy();
		}

		if (T > 8) {
			for (let w = 0; w < 2; w++) await timePass(device, timestamps, runGrouped48, yBuf);
			for (let r = 0; r < 5; r++) times.push(await timePass(device, timestamps, runGrouped48, yBuf));
		}

		// Full-array finite & nonzero validation on every timed output
		const outArr = await readBackF32(device, yBuf, 48 * T * HIDDEN);
		const finiteOk = checkFiniteNonZero(outArr);
		const timedBaselineOut = T <= 8 ? await readBackF32(device, baselineY, 48 * T * HIDDEN) : null;
		// Every component visit reuses X rather than feeding its output forward. Verify the
		// final visit independently with the landed single-token kernel for every X row.
		const referenceBuffers: GPUBuffer[] = [];
		const finalRoutes = routePatterns[(NVFP4_VISITS + MXFP8_VISITS - 1) % routePatterns.length]!;
		const finalBank = mxBanks[(MXFP8_VISITS - 1) % MXFP8_BANK_LAYERS]!;
		const refEncoder = device.createCommandEncoder();
		refEncoder.clearBuffer(baselineY);
		const refPass = refEncoder.beginComputePass();
		for (let t = 0; t < T; t++) {
			const ids = uploadBuf(device, finalRoutes.ids.subarray(t * TOPK, (t + 1) * TOPK), GPUBufferUsage.STORAGE);
			const weights = uploadBuf(device, finalRoutes.weights.subarray(t * TOPK, (t + 1) * TOPK), GPUBufferUsage.STORAGE);
			referenceBuffers.push(ids, weights);
			const gu = device.createBindGroup({ layout: sMxGu.getBindGroupLayout(0), entries: [
				{ binding: 0, resource: { buffer: finalBank.w13 } }, { binding: 1, resource: { buffer: finalBank.s13 } },
				{ binding: 2, resource: { buffer: xBuf, offset: t * HIDDEN * 4, size: HIDDEN * 4 } },
				{ binding: 3, resource: { buffer: actBuf } }, { binding: 4, resource: { buffer: dMxGuS } }, { binding: 6, resource: { buffer: ids } },
			] });
			const dn = device.createBindGroup({ layout: sMxDn.getBindGroupLayout(0), entries: [
				{ binding: 0, resource: { buffer: finalBank.w2 } }, { binding: 1, resource: { buffer: finalBank.s2 } },
				{ binding: 2, resource: { buffer: actBuf } }, { binding: 3, resource: { buffer: baselineY, offset: t * HIDDEN * 4, size: HIDDEN * 4 } },
				{ binding: 4, resource: { buffer: dMxDnS } }, { binding: 6, resource: { buffer: ids } }, { binding: 7, resource: { buffer: weights } },
			] });
			refPass.setPipeline(sMxGu); refPass.setBindGroup(0, gu); refPass.dispatchWorkgroups(fpWorkgroupsFor(INTER, mxVar), TOPK);
			refPass.setPipeline(sMxDn); refPass.setBindGroup(0, dn); refPass.dispatchWorkgroups(fpWorkgroupsFor(HIDDEN, mxVar));
		}
		refPass.end(); device.queue.submit([refEncoder.finish()]);
		const referenceOut = await readBackF32(device, baselineY, T * HIDDEN);
		for (const b of referenceBuffers) b.destroy();
		const finalErr = Math.max(maxAbsDiff(outArr.subarray(47 * T * HIDDEN), referenceOut), timedBaselineOut ? maxAbsDiff(outArr, timedBaselineOut) : 0);
		const finalPass = finiteOk && checkFiniteNonZero(referenceOut) && finalErr <= 2e-4;


		const total48Ms = median(times);
		if (ungrouped48Ms !== null) speedupVsUngrouped = ungrouped48Ms / total48Ms;
		if (cfg.label === "Verify K=8 (Zipf 1.1)") {
			const planT = await timePass(device, timestamps, (cpass) => {
				for (let v = 0; v < NVFP4_VISITS + MXFP8_VISITS; v++) {
					cpass.setPipeline(pipes.buildTiles);
					cpass.setBindGroup(0, planBgs[v % planBgs.length]!);
					cpass.dispatchWorkgroups(1);
				}
			});
			const guT = await timePass(device, timestamps, (cpass) => {
				for (let v = 0; v < NVFP4_VISITS; v++) {
					cpass.setPipeline(pipes.nvfp4GateUp);
					cpass.setBindGroup(0, nvGuBgs[v % NVFP4_BANK_LAYERS]!);
					cpass.dispatchWorkgroupsIndirect(indGuBuf, 0);
				}
				for (let v = 0; v < MXFP8_VISITS; v++) {
					cpass.setPipeline(pipes.mxfp8GateUp);
					cpass.setBindGroup(0, mxGuBgs[v % MXFP8_BANK_LAYERS]!);
					cpass.dispatchWorkgroupsIndirect(indGuBuf, 0);
				}
			});
			const dnT = await timePass(device, timestamps, (cpass) => {
				for (let v = 0; v < NVFP4_VISITS; v++) {
					cpass.setPipeline(pipes.nvfp4Down);
					cpass.setBindGroup(0, nvDnBgs[v]!);
					cpass.dispatchWorkgroupsIndirect(indDnBuf, 0);
				}
				for (let v = 0; v < MXFP8_VISITS; v++) {
					cpass.setPipeline(pipes.mxfp8Down);
					cpass.setBindGroup(0, mxDnBgs[v]!);
					cpass.dispatchWorkgroupsIndirect(indDnBuf, 0);
				}
			});
			const redT = await timePass(device, timestamps, (cpass) => {
				cpass.setPipeline(pipes.reduceTokens);
				for (let v = 0; v < NVFP4_VISITS + MXFP8_VISITS; v++) { cpass.setBindGroup(0, redBgs[v]!); cpass.dispatchWorkgroups(redWgX, T); }
			});
			const dirT = await timePass(device, timestamps, (cpass) => {
				for (let v = 0; v < NVFP4_VISITS; v++) {
					const nt = plans[v % plans.length]!.numTiles;
					cpass.setPipeline(pipes.nvfp4GateUp);
					cpass.setBindGroup(0, nvGuBgs[v % NVFP4_BANK_LAYERS]!);
					cpass.dispatchWorkgroups(guWgX, nt);
					cpass.setPipeline(pipes.nvfp4Down);
					cpass.setBindGroup(0, nvDnBgs[v]!);
					cpass.dispatchWorkgroups(dnWgX, nt);
					cpass.setPipeline(pipes.reduceTokens);
					cpass.setBindGroup(0, redBgs[v]!);
					cpass.dispatchWorkgroups(redWgX, T);
				}
				for (let v = 0; v < MXFP8_VISITS; v++) {
					const nt = plans[(NVFP4_VISITS + v) % plans.length]!.numTiles;
					cpass.setPipeline(pipes.mxfp8GateUp);
					cpass.setBindGroup(0, mxGuBgs[v % MXFP8_BANK_LAYERS]!);
					cpass.dispatchWorkgroups(guWgX, nt);
					cpass.setPipeline(pipes.mxfp8Down);
					cpass.setBindGroup(0, mxDnBgs[v]!);
					cpass.dispatchWorkgroups(dnWgX, nt);
					cpass.setPipeline(pipes.reduceTokens);
					cpass.setBindGroup(0, redBgs[NVFP4_VISITS + v]!);
					cpass.dispatchWorkgroups(redWgX, T);
				}
			});
			k8StageMs = { plan: planT, gateUp: guT, down: dnT, reduce: redT, directTotal: dirT };
		}
		const msPerTok = total48Ms / T;
		const totalWeightBytes = (NVFP4_VISITS * nvExpertBytes + MXFP8_VISITS * mxExpertBytes) * avgTiles;
		rows.push({
			label: cfg.label,
			tokens: T,
			routing: cfg.routing,
			avgActiveExperts,
			avgTiles,
			ungrouped48Ms,
			total48Ms,
			msPerTok,
			tokPerSec: 1000 / msPerTok,
			speedupVsUngrouped,
			effGbPerSec: totalWeightBytes / (total48Ms * 1e6),
			allOutputsFinite: finiteOk,
			pass: finalPass && Number.isFinite(total48Ms) && total48Ms > 0 && (ungrouped48Ms === null || Number.isFinite(ungrouped48Ms) && ungrouped48Ms > 0),
			maxAbsErr: finalErr,
			outputChecked: outArr.length,
			parityChecked: T <= 8 ? outArr.length : T * HIDDEN,
		});

		for (const b of [...idBufs, ...rwBufs, tileBuf, indGuBuf, indDnBuf, pPlan, pNvGu, pNvDn, pMxGu, pMxDn, pRed]) {
			b.destroy();
		}
	}

	for (const b of [...nvBanks, ...mxBanks]) {
		b.w13.destroy();
		b.s13.destroy();
		b.w2.destroy();
		b.s2.destroy();
		b.es13?.destroy();
		b.es2?.destroy();
	}
	for (const b of [dNvGuS, dNvDnS, dMxGuS, dMxDnS, xBuf, actBuf, pairOutBuf, yBuf, baselineY]) b.destroy();

	return { k1SingleBaselineMs, k8StageMs, rows };
}

function renderReport(report: Report) {
	const root = document.getElementById("app")!;
	root.textContent = "";

	const header = document.createElement("div");
	header.style.cssText = "display:flex;flex-wrap:wrap;justify-content:space-between;align-items:baseline;gap:8px;margin-bottom:10px;border-bottom:1px solid #30363d;padding-bottom:8px;";
	const h1 = document.createElement("h1");
	h1.textContent = "Inkling 2 Mini Grouped Multi-Token NVFP4 & MXFP8 MoE (Speculative Verify & Prefill)";
	h1.style.cssText = "margin:0;font-size:16px;color:#f0f6fc;";
	const badge = document.createElement("span");
	const allOk = report.ok === true && report.gpuLifecycle.devicesCreated === report.gpuLifecycle.devicesDestroyed && report.gpuLifecycle.devicesCreated > 0 && report.checksTotal > 0 && report.checksPassed === report.checksTotal && report.gpuErrors.length === 0 && report.bench.length === 7 && report.bench.every((r) => r.pass);
	badge.textContent = allOk ? `PASS ${report.checksPassed}/${report.checksTotal} • 0 GPU errs` : `FAIL ${report.checksPassed}/${report.checksTotal}`;
	badge.style.cssText = `padding:3px 10px;border-radius:12px;font-size:12px;font-weight:700;background:${allOk ? "#1f6f3b" : "#9e2a2b"};color:#fff;`;
	header.append(h1, badge);
	root.append(header);

	const meta = document.createElement("div");
	meta.textContent = `Adapter: ${report.adapter} | devices=${report.gpuLifecycle.devicesCreated}/${report.gpuLifecycle.devicesDestroyed} | subgroups=${report.subgroups} | timestamps=${report.timestamps} | <=8 storage buffers/stage | worst err=${report.worstErr.toExponential(2)} | K=1 single-token baseline (nvfp4-kernels.ts)=${report.k1SingleBaselineMs.toFixed(2)} ms`;
	meta.style.cssText = "font-size:11.5px;color:#8b949e;margin-bottom:10px;";
	root.append(meta);

	const bh = document.createElement("h2");
	bh.textContent = "48-Visit Real-Shape MoE Sweep (44 NVFP4 + 4 MXFP8 Visits, 2.20 GB Allocated Expert Banks, GPU Indirect Dispatch)";
	bh.style.cssText = "font-size:13px;color:#79c0ff;margin:4px 0 6px;";
	root.append(bh);

	const tableWrap = document.createElement("div");
	tableWrap.style.cssText = "overflow-x:auto;margin-bottom:10px;";
	const table = document.createElement("table");
	table.style.cssText = "width:100%;border-collapse:collapse;font-size:11.5px;";
	const cols = ["Workload", "T", "Experts", "Tiles", "Ungrouped (ms)", "Grouped (ms)", "ms/tok", "Component vectors/s", "Paired Speedup", "Logical tile GB/s", "Output Parity"];
	const thead = document.createElement("tr");
	for (const c of cols) {
		const th = document.createElement("th");
		th.textContent = c;
		th.style.cssText = "text-align:right;padding:4px 6px;border-bottom:1px solid #30363d;color:#8b949e;white-space:nowrap;";
		if (c === "Workload") th.style.textAlign = "left";
		thead.append(th);
	}
	table.append(thead);
	for (const r of report.bench) {
		const tr = document.createElement("tr");
		const vals = [
			r.label,
			`${r.tokens}`,
			r.avgActiveExperts.toFixed(1),
			r.avgTiles.toFixed(1),
			r.ungrouped48Ms !== null ? r.ungrouped48Ms.toFixed(2) : "—",
			r.total48Ms.toFixed(2),
			r.msPerTok.toFixed(2),
			r.tokPerSec.toFixed(0),
			r.speedupVsUngrouped !== null ? `${r.speedupVsUngrouped.toFixed(2)}x` : "—",
			r.effGbPerSec.toFixed(0),
			r.pass ? `PASS (${r.parityChecked} parity / ${r.outputChecked} finite, Δ=${r.maxAbsErr.toExponential(2)})` : "FAIL",
		];
		vals.forEach((v, idx) => {
			const td = document.createElement("td");
			td.textContent = v;
			td.style.cssText = "text-align:right;padding:4px 6px;border-bottom:1px solid #21262d;white-space:nowrap;";
			if (idx === 0) td.style.cssText += "text-align:left;font-weight:600;color:#f0f6fc;";
			if (idx === 7 || idx === 8) td.style.color = "#56d364";
			tr.append(td);
		});
		table.append(tr);
	}
	tableWrap.append(table);
	root.append(tableWrap);

	const ch = document.createElement("h2");
	ch.textContent = `Exactness Verification Suite (${report.checksPassed}/${report.checksTotal} PASS vs FP64 CPU & Landed nvfp4-kernels.ts)`;
	ch.style.cssText = "font-size:13px;color:#79c0ff;margin:4px 0 6px;";
	root.append(ch);

	const grid = document.createElement("div");
	grid.style.cssText = "display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:4px 10px;font-size:11px;";
	for (const c of report.checks) {
		const row = document.createElement("div");
		row.textContent = `${c.pass ? "PASS" : "FAIL"} ${c.name} — ${c.note}`;
		row.style.cssText = `padding:3px 6px;border-radius:4px;background:#161b22;color:${c.pass ? "#7ee787" : "#ff7b72"};white-space:nowrap;overflow:hidden;text-overflow:ellipsis;`;
		grid.append(row);
	}
	root.append(grid);

	const foot = document.createElement("div");
	foot.textContent = report.scopeNote;
	foot.style.cssText = "margin-top:8px;font-size:10.5px;color:#8b949e;";
	root.append(foot);
}

const lifecycle = { devicesCreated: 0, devicesDestroyed: 0 };
const runGpuErrors: string[] = [];

async function main() {
	const status = document.getElementById("app")!;
	if (!new URLSearchParams(location.search).has("fresh")) {
		try {
			const res = await fetch("./api/result");
			if (res.ok) {
				const cached = (await res.json()) as Partial<Report> & { pending?: boolean; error?: string };
				if (cached.error) { status.textContent = `RUN FAILED: ${cached.error}`; return; }
				if (!cached.pending && cached.checks && cached.bench) {
					renderReport(cached as Report);
					return;
				}
			}
		} catch {
			// ignore standalone
		}
	}

	status.textContent = "Initializing WebGPU adapter...";
	const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
	if (!adapter) throw new Error("No WebGPU adapter available");
	const info = (adapter as GPUAdapter & { info?: { vendor?: string; architecture?: string } }).info;
	const adapterLabel = [info?.vendor, info?.architecture].filter(Boolean).join(" / ") || "webgpu";
	const hasSubgroups = adapter.features.has("subgroups");
	const hasTimestamps = adapter.features.has("timestamp-query");
	if (!hasSubgroups) throw new Error("32-lane subgroups required");

	const requiredFeatures: GPUFeatureName[] = ["subgroups"];
	if (hasTimestamps) requiredFeatures.push("timestamp-query");
	const cap = (v: number) => Math.min(v, 2 * 1024 * 1024 * 1024 - 4);
	const device = await adapter.requestDevice({
		requiredFeatures,
		requiredLimits: {
			maxBufferSize: cap(adapter.limits.maxBufferSize),
			maxStorageBufferBindingSize: cap(adapter.limits.maxStorageBufferBindingSize),
		},
	});

	lifecycle.devicesCreated++;
	const gpuErrors = runGpuErrors;
	device.pushErrorScope("validation");
	let scopeOpen = true;
	let released = false;
	const release = () => { if (!released) { released = true; device.destroy(); lifecycle.devicesDestroyed++; } };
	window.addEventListener("pagehide", release, { once: true });
	device.addEventListener("uncapturederror", (ev: GPUUncapturedErrorEvent) => {
		gpuErrors.push(ev.error.message);
	});

	let report: Report;
	try {
		status.textContent = "Running 10-case grouped NVFP4 & MXFP8 MoE exactness suite...";
		const pipes = createGroupedMoePipelines(device);
		const checks: CheckRow[] = [];

		checks.push(await checkGpuTilePlanner(device, pipes, "gpu-tile-planner-k8-shared", 8, TOPK, EXPERTS, 1.1, 101));
		checks.push(await checkGpuTilePlanner(device, pipes, "gpu-tile-planner-t64-split", 64, TOPK, EXPERTS, 1.2, 102));
		checks.push(await checkGroupedMoeExact(device, pipes, "nvfp4-grouped-k1-single", "nvfp4", 1, false, true, 0.0, true, 201));
		checks.push(await checkGroupedMoeExact(device, pipes, "nvfp4-grouped-k4-mixed", "nvfp4", 4, false, true, 1.1, false, 202));
		checks.push(await checkGroupedMoeExact(device, pipes, "nvfp4-grouped-k8-indirect", "nvfp4", 8, true, false, 1.1, false, 203));
		checks.push(await checkGroupedMoeExact(device, pipes, "nvfp4-grouped-t24-split", "nvfp4", 24, true, true, 1.2, false, 204));
		checks.push(await checkGroupedMoeExact(device, pipes, "mxfp8-grouped-k1-single", "mxfp8", 1, false, true, 0.0, true, 301));
		checks.push(await checkGroupedMoeExact(device, pipes, "mxfp8-grouped-k4-mixed", "mxfp8", 4, false, true, 1.1, false, 302));
		checks.push(await checkGroupedMoeExact(device, pipes, "mxfp8-grouped-k8-indirect", "mxfp8", 8, true, false, 1.1, false, 303));
		checks.push(await checkGroupedMoeExact(device, pipes, "mxfp8-grouped-t24-split", "mxfp8", 24, true, true, 1.2, false, 304));

		status.textContent = "Running 48-visit real-shape Inkling MoE speculative verify & prefill sweep (2.20 GB cold VRAM)...";
		const { k1SingleBaselineMs, k8StageMs, rows } = await runBenchmarks(device, pipes, hasTimestamps);

		const checksPassed = checks.filter((c) => c.pass).length;
		const worstErr = Math.max(...checks.map((c) => c.maxErr));
		await device.queue.onSubmittedWorkDone();
		const validation = await device.popErrorScope(); scopeOpen = false;
		if (validation) gpuErrors.push(validation.message);
		report = {
			ok: checksPassed === checks.length && checks.length > 0 && gpuErrors.length === 0 && rows.length === 7 && rows.every(r => r.pass),
			gpuLifecycle: lifecycle,
			adapter: adapterLabel,
			subgroups: hasSubgroups,
			timestamps: hasTimestamps,
			gpuErrors,
			checks,
			checksPassed,
			checksTotal: checks.length,
			worstErr,
			k1SingleBaselineMs,
			k8StageMs,
			bench: rows,
			scopeNote: "Scope: component-only synthetic MoE benchmark (44 NVFP4 + 4 MXFP8 visits across 2.20 GB allocated synthetic expert banks (two NVFP4 + one MXFP8 bank reused across visits, repeated expert bytes), H=2304 I=1152 E=128 topK=8, 100% GPU indirect dispatch; excludes attention, BF16 dense projections, and full-model text quality; logical tile bytes are an estimate, not measured DRAM traffic).",
		};
	} finally {
		if (scopeOpen) { const validation = await device.popErrorScope().catch(() => null); if (validation) gpuErrors.push(validation.message); }
		release();
		window.removeEventListener("pagehide", release);
	}

	renderReport(report);
	try {
		await fetch("./api/result", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify(report),
		});
	} catch {
		// ignore standalone
	}
}

main().catch((err) => {
	const el = document.getElementById("app");
	if (el) el.textContent = `ERROR: ${err instanceof Error ? err.stack || err.message : String(err)}`;
	fetch("./api/result", {
		method: "POST",
		headers: { "content-type": "application/json" },
		body: JSON.stringify({ ok: false, gpuLifecycle: lifecycle, gpuErrors: runGpuErrors, error: err instanceof Error ? err.stack || err.message : String(err) }),
	}).catch(() => {});
});
