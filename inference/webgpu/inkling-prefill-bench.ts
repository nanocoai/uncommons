// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Live Chrome WebGPU verification & real-shape 48-visit Inkling 2 Mini prompt prefill (TTFT) benchmark:
//   1. 10-case exactness suite vs FP64 CPU reference: tiled banded+sink+gated Flash-Prefill attention
//      (causal, non-mult4, chunked ring wraparound, global rel_extent=1024 boundary), 2D register-tiled
//      BF16 GEMM (standard, non-mult64 boundary, fused residual add), batched static & dynamic short-conv
//      (with exact 3-slot decode-state handoff), and one-shot vs chunked prefill parity.
//   2. Real-shape 48-visit Inkling 2 Mini prompt prefill sweep at T = 64, 128, and 256 tokens across
//      all three component groups, with full-array finite/nonzero verification on every timed workload.

import {
	D_REL,
	GEMM_BM,
	GEMM_BN,
	HEAD_DIM,
	PREFILL_BQ,
	REL_EXTENT,
	SCONV_TILE_T,
	SLIDING_WINDOW,
	bf16GemmParams,
	createInklingPrefillPipelines,
	packBf16,
	packF16Slot,
	prefillAttentionParams,
	prefillSconvParams,
	referenceBf16Gemm,
	referencePrefillAttention,
	referencePrefillDynamicSconv,
	referencePrefillStaticSconv,
	transposeRelProj,
	unpackF16Slot,
	type PrefillAttentionConfig,
} from "./inkling-prefill";

const H = 24;
const KV = 8;
const HIDDEN = 2304;
const Q_DIM = 3072;
const KV_DIM = 1024;
const QKV_FUSED_ROWS = 8576;
const SLIDING_VISITS = 40;
const GLOBAL_VISITS = 8;
const PHYSICAL_LAYERS = 24;

interface CheckRow {
	name: string;
	pass: boolean;
	maxErr: number;
	limit: number;
	note: string;
}

interface PrefillBenchRow {
	tokens: number;
	attn48Ms: number;
	gemm48Ms: number;
	gemmTflops: number;
	sconv48Ms: number;
	totalComponentMs: number;
	componentTokS: number;
	allOutputsFinite: boolean;
}

interface Report {
	adapter: string;
	subgroups: boolean;
	timestamps: boolean;
	gpuErrors: string[];
	checks: CheckRow[];
	checksPassed: number;
	checksTotal: number;
	worstErr: number;
	bench: PrefillBenchRow[];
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

function randF32(n: number, seed: number, scale = 1.0, offset = 0.0): Float32Array {
	const rng = mulberry32(seed);
	const out = new Float32Array(n);
	for (let i = 0; i < n; i++) out[i] = (rng() * 2 - 1) * scale + offset;
	return out;
}

function maxAbsDiff(a: Float32Array, b: Float32Array): number {
	let worst = 0;
	for (let i = 0; i < a.length; i++) {
		const va = a[i]!;
		const vb = b[i]!;
		if (!Number.isFinite(va) || !Number.isFinite(vb)) return Infinity;
		const d = Math.abs(va - vb);
		if (d > worst) worst = d;
	}
	return worst;
}

function checkFiniteNonZero(arr: Float32Array): boolean {
	let nz = 0;
	for (let i = 0; i < arr.length; i++) {
		const v = arr[i]!;
		if (!Number.isFinite(v)) return false;
		if (Math.abs(v) > 1e-12) nz++;
	}
	return nz > 0;
}

function uploadBuf(device: GPUDevice, data: ArrayBufferView | ArrayBuffer, usage: GPUBufferUsageFlags): GPUBuffer {
	const bytes = data instanceof ArrayBuffer ? data.byteLength : data.byteLength;
	const buf = device.createBuffer({ size: Math.max(16, Math.ceil(bytes / 4) * 4), usage: usage | GPUBufferUsage.COPY_DST });
	if (data instanceof ArrayBuffer) {
		device.queue.writeBuffer(buf, 0, data);
	} else {
		device.queue.writeBuffer(buf, 0, data.buffer, data.byteOffset, data.byteLength);
	}
	return buf;
}

async function readBackF32(device: GPUDevice, buf: GPUBuffer, count: number): Promise<Float32Array> {
	const bytes = count * 4;
	const staging = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(buf, 0, staging, 0, bytes);
	device.queue.submit([enc.finish()]);
	await staging.mapAsync(GPUMapMode.READ);
	const out = new Float32Array(staging.getMappedRange().slice(0));
	staging.unmap();
	staging.destroy();
	return out;
}

function tileOnGpu(device: GPUDevice, src: GPUBuffer, srcBytes: number, dst: GPUBuffer, dstBytes: number) {
	const enc = device.createCommandEncoder();
	for (let off = 0; off < dstBytes; off += srcBytes) {
		enc.copyBufferToBuffer(src, 0, dst, off, Math.min(srcBytes, dstBytes - off));
	}
	device.queue.submit([enc.finish()]);
}

function median(xs: number[]): number {
	const s = [...xs].sort((a, b) => a - b);
	return s[Math.floor(s.length / 2)]!;
}

async function timePass(device: GPUDevice, timestamps: boolean, record: (pass: GPUComputePassEncoder) => void): Promise<number> {
	if (timestamps) {
		const qs = device.createQuerySet({ type: "timestamp", count: 2 });
		const resolve = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
		const read = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
		const enc = device.createCommandEncoder();
		const cpass = enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } });
		record(cpass);
		cpass.end();
		enc.resolveQuerySet(qs, 0, 2, resolve, 0);
		enc.copyBufferToBuffer(resolve, 0, read, 0, 16);
		device.queue.submit([enc.finish()]);
		await read.mapAsync(GPUMapMode.READ);
		const t = new BigUint64Array(read.getMappedRange().slice(0));
		read.unmap();
		read.destroy();
		resolve.destroy();
		qs.destroy();
		return Number(t[1]! - t[0]!) / 1e6;
	}
	const t0 = performance.now();
	const enc = device.createCommandEncoder();
	const cpass = enc.beginComputePass();
	record(cpass);
	cpass.end();
	device.queue.submit([enc.finish()]);
	await device.queue.onSubmittedWorkDone();
	return performance.now() - t0;
}

async function runPrefillAttnCheck(
	device: GPUDevice,
	pipes: ReturnType<typeof createInklingPrefillPipelines>,
	name: string,
	cfg: PrefillAttentionConfig,
	seed: number,
): Promise<CheckRow> {
	const totalSlots = cfg.ring > 0 ? cfg.ring : cfg.offset + cfg.qLen;
	const qAll = randF32(cfg.qLen * cfg.numHeads * HEAD_DIM, seed + 1, 0.8);
	const rAll = randF32(cfg.qLen * cfg.numHeads * D_REL, seed + 2, 0.9);
	const relTable = transposeRelProj(randF32(D_REL * REL_EXTENT, seed + 3, 0.35), D_REL, REL_EXTENT);
	const sinksAll = randF32(cfg.qLen * cfg.numHeads, seed + 4, 2.0, -0.5);
	const gateAll = randF32(cfg.qLen * cfg.numHeads * HEAD_DIM, seed + 5, 2.0);
	const rawK = randF32(totalSlots * cfg.kvHeads * HEAD_DIM, seed + 6, 0.8);
	const rawV = randF32(totalSlots * cfg.kvHeads * HEAD_DIM, seed + 7, 0.8);
	const pk = packF16Slot(rawK);
	const pv = packF16Slot(rawV);
	const refK = unpackF16Slot(pk);
	const refV = unpackF16Slot(pv);

	const ref = referencePrefillAttention(qAll, refK, refV, rAll, relTable, sinksAll, gateAll, cfg);

	const pBuf = uploadBuf(device, prefillAttentionParams(cfg), GPUBufferUsage.UNIFORM);
	const qBuf = uploadBuf(device, qAll, GPUBufferUsage.STORAGE);
	const kBuf = uploadBuf(device, pk, GPUBufferUsage.STORAGE);
	const vBuf = uploadBuf(device, pv, GPUBufferUsage.STORAGE);
	const rBuf = uploadBuf(device, rAll, GPUBufferUsage.STORAGE);
	const relBuf = uploadBuf(device, relTable, GPUBufferUsage.STORAGE);
	const sinkBuf = uploadBuf(device, sinksAll, GPUBufferUsage.STORAGE);
	const gateBuf = uploadBuf(device, gateAll, GPUBufferUsage.STORAGE);
	const outBuf = device.createBuffer({ size: cfg.qLen * cfg.numHeads * HEAD_DIM * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

	const bg = device.createBindGroup({
		layout: pipes.attention.getBindGroupLayout(0),
		entries: [
			{ binding: 0, resource: { buffer: pBuf } },
			{ binding: 1, resource: { buffer: qBuf } },
			{ binding: 2, resource: { buffer: kBuf } },
			{ binding: 3, resource: { buffer: vBuf } },
			{ binding: 4, resource: { buffer: rBuf } },
			{ binding: 5, resource: { buffer: relBuf } },
			{ binding: 6, resource: { buffer: sinkBuf } },
			{ binding: 7, resource: { buffer: gateBuf } },
			{ binding: 8, resource: { buffer: outBuf } },
		],
	});
	const enc = device.createCommandEncoder();
	const cpass = enc.beginComputePass();
	cpass.setPipeline(pipes.attention);
	cpass.setBindGroup(0, bg);
	cpass.dispatchWorkgroups(cfg.numHeads, Math.ceil(cfg.qLen / PREFILL_BQ));
	cpass.end();
	device.queue.submit([enc.finish()]);

	const gpu = await readBackF32(device, outBuf, cfg.qLen * cfg.numHeads * HEAD_DIM);
	const err = maxAbsDiff(gpu, ref);
	for (const b of [pBuf, qBuf, kBuf, vBuf, rBuf, relBuf, sinkBuf, gateBuf, outBuf]) b.destroy();

	const limit = 2e-5;
	return { name, pass: err <= limit && checkFiniteNonZero(gpu), maxErr: err, limit, note: `T=${cfg.qLen} off=${cfg.offset} err=${err.toExponential(2)}` };
}

async function runGemmCheck(
	device: GPUDevice,
	pipes: ReturnType<typeof createInklingPrefillPipelines>,
	name: string,
	M: number,
	N: number,
	K: number,
	addResidual: boolean,
	seed: number,
): Promise<CheckRow> {
	const wPacked = packBf16(randF32(M * K, seed + 1, 0.05));
	const x = randF32(N * K, seed + 2, 1.0);
	const yInit = addResidual ? randF32(N * M, seed + 3, 1.0) : new Float32Array(N * M);
	const ref = referenceBf16Gemm(wPacked, x, M, N, K, addResidual ? yInit : undefined);

	const pBuf = uploadBuf(device, bf16GemmParams(M, N, K), GPUBufferUsage.UNIFORM);
	const wBuf = uploadBuf(device, wPacked, GPUBufferUsage.STORAGE);
	const xBuf = uploadBuf(device, x, GPUBufferUsage.STORAGE);
	const yBuf = uploadBuf(device, yInit, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
	const pipe = addResidual ? pipes.gemmAdd : pipes.gemm;
	const bg = device.createBindGroup({
		layout: pipe.getBindGroupLayout(0),
		entries: [
			{ binding: 0, resource: { buffer: pBuf } },
			{ binding: 1, resource: { buffer: wBuf } },
			{ binding: 2, resource: { buffer: xBuf } },
			{ binding: 3, resource: { buffer: yBuf } },
		],
	});
	const enc = device.createCommandEncoder();
	const cpass = enc.beginComputePass();
	cpass.setPipeline(pipe);
	cpass.setBindGroup(0, bg);
	cpass.dispatchWorkgroups(Math.ceil(M / GEMM_BM), Math.ceil(N / GEMM_BN));
	cpass.end();
	device.queue.submit([enc.finish()]);

	const gpu = await readBackF32(device, yBuf, N * M);
	const err = maxAbsDiff(gpu, ref);
	for (const b of [pBuf, wBuf, xBuf, yBuf]) b.destroy();

	const limit = 2e-5;
	return { name, pass: err <= limit && checkFiniteNonZero(gpu), maxErr: err, limit, note: `M=${M} N=${N} K=${K} err=${err.toExponential(2)}` };
}

async function runPrefillSconvChecks(device: GPUDevice, pipes: ReturnType<typeof createInklingPrefillPipelines>): Promise<CheckRow[]> {
	const T = 64;
	// 1. Static short-conv prefill (C = 2304)
	const wStat = packBf16(randF32(HIDDEN * 4, 401, 1.0));
	const xStat = randF32(T * HIDDEN, 402, 1.0);
	const stInStat = randF32(3 * HIDDEN, 403, 0.6);
	const refStat = referencePrefillStaticSconv(xStat, wStat, stInStat, T, HIDDEN);

	const pStat = uploadBuf(device, prefillSconvParams(T, HIDDEN), GPUBufferUsage.UNIFORM);
	const xStatB = uploadBuf(device, xStat, GPUBufferUsage.STORAGE);
	const wStatB = uploadBuf(device, wStat, GPUBufferUsage.STORAGE);
	const stInB = uploadBuf(device, stInStat, GPUBufferUsage.STORAGE);
	const stOutB = device.createBuffer({ size: 3 * HIDDEN * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	const outStatB = device.createBuffer({ size: T * HIDDEN * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	const bgStat = device.createBindGroup({
		layout: pipes.staticSconv.getBindGroupLayout(0),
		entries: [
			{ binding: 0, resource: { buffer: pStat } },
			{ binding: 1, resource: { buffer: xStatB } },
			{ binding: 2, resource: { buffer: wStatB } },
			{ binding: 3, resource: { buffer: stInB } },
			{ binding: 4, resource: { buffer: stOutB } },
			{ binding: 5, resource: { buffer: outStatB } },
		],
	});
	let enc = device.createCommandEncoder();
	let cpass = enc.beginComputePass();
	cpass.setPipeline(pipes.staticSconv);
	cpass.setBindGroup(0, bgStat);
	cpass.dispatchWorkgroups(Math.ceil(HIDDEN / 64), Math.ceil(T / SCONV_TILE_T));
	cpass.end();
	device.queue.submit([enc.finish()]);
	const gpuStatOut = await readBackF32(device, outStatB, T * HIDDEN);
	const gpuStatSt = await readBackF32(device, stOutB, 3 * HIDDEN);
	const statOutErr = maxAbsDiff(gpuStatOut, refStat.out);
	const statStErr = maxAbsDiff(gpuStatSt, refStat.stateOut);
	for (const b of [pStat, xStatB, wStatB, stInB, stOutB, outStatB]) b.destroy();

	// 2. Global dynamic short-conv prefill chained with bf16Gemm(weight_proj [32, 2304])
	const swDyn = packBf16(randF32(4 * KV_DIM, 501, 2.5));
	const wpDyn = packBf16(randF32(32 * HIDDEN, 502, 0.03));
	const xDyn = randF32(T * KV_DIM, 503, 1.0);
	const dynIn = randF32(T * HIDDEN, 504, 1.0);
	const stInDyn = randF32(3 * KV_DIM, 505, 0.6);
	const refDynW = referenceBf16Gemm(wpDyn, dynIn, 32, T, HIDDEN);
	const refDyn = referencePrefillDynamicSconv(xDyn, swDyn, refDynW, stInDyn, T, KV_DIM, KV, HEAD_DIM);

	const pGemm = uploadBuf(device, bf16GemmParams(32, T, HIDDEN), GPUBufferUsage.UNIFORM);
	const pDyn = uploadBuf(device, prefillSconvParams(T, KV_DIM, KV, HEAD_DIM), GPUBufferUsage.UNIFORM);
	const wpB = uploadBuf(device, wpDyn, GPUBufferUsage.STORAGE);
	const dynInB = uploadBuf(device, dynIn, GPUBufferUsage.STORAGE);
	const dynWB = device.createBuffer({ size: T * 32 * 4, usage: GPUBufferUsage.STORAGE });
	const xDynB = uploadBuf(device, xDyn, GPUBufferUsage.STORAGE);
	const swDynB = uploadBuf(device, swDyn, GPUBufferUsage.STORAGE);
	const stInDynB = uploadBuf(device, stInDyn, GPUBufferUsage.STORAGE);
	const stOutDynB = device.createBuffer({ size: 3 * KV_DIM * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	const outDynB = device.createBuffer({ size: T * KV_DIM * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

	const bgProj = device.createBindGroup({
		layout: pipes.gemm.getBindGroupLayout(0),
		entries: [
			{ binding: 0, resource: { buffer: pGemm } },
			{ binding: 1, resource: { buffer: wpB } },
			{ binding: 2, resource: { buffer: dynInB } },
			{ binding: 3, resource: { buffer: dynWB } },
		],
	});
	const bgDyn = device.createBindGroup({
		layout: pipes.dynamicSconv.getBindGroupLayout(0),
		entries: [
			{ binding: 0, resource: { buffer: pDyn } },
			{ binding: 1, resource: { buffer: xDynB } },
			{ binding: 2, resource: { buffer: swDynB } },
			{ binding: 3, resource: { buffer: dynWB } },
			{ binding: 4, resource: { buffer: stInDynB } },
			{ binding: 5, resource: { buffer: stOutDynB } },
			{ binding: 6, resource: { buffer: outDynB } },
		],
	});
	enc = device.createCommandEncoder();
	cpass = enc.beginComputePass();
	cpass.setPipeline(pipes.gemm);
	cpass.setBindGroup(0, bgProj);
	cpass.dispatchWorkgroups(Math.ceil(32 / GEMM_BM), Math.ceil(T / GEMM_BN));
	cpass.setPipeline(pipes.dynamicSconv);
	cpass.setBindGroup(0, bgDyn);
	cpass.dispatchWorkgroups(Math.ceil(KV_DIM / 64), Math.ceil(T / SCONV_TILE_T));
	cpass.end();
	device.queue.submit([enc.finish()]);
	const gpuDynOut = await readBackF32(device, outDynB, T * KV_DIM);
	const gpuDynSt = await readBackF32(device, stOutDynB, 3 * KV_DIM);
	const dynOutErr = maxAbsDiff(gpuDynOut, refDyn.out);
	const dynStErr = maxAbsDiff(gpuDynSt, refDyn.stateOut);
	for (const b of [pGemm, pDyn, wpB, dynInB, dynWB, xDynB, swDynB, stInDynB, stOutDynB, outDynB]) b.destroy();

	// 3. GPU one-shot T=33 (non-multiple of SCONV_TILE_T) vs two-chunk 17+16 GPU state handoff parity
	const tFull = 33;
	const tC1 = 17;
	const tC2 = 16;
	const xFull = xStat.subarray(0, tFull * HIDDEN);
	const pF = uploadBuf(device, prefillSconvParams(tFull, HIDDEN), GPUBufferUsage.UNIFORM);
	const p1 = uploadBuf(device, prefillSconvParams(tC1, HIDDEN), GPUBufferUsage.UNIFORM);
	const p2 = uploadBuf(device, prefillSconvParams(tC2, HIDDEN), GPUBufferUsage.UNIFORM);
	const wB = uploadBuf(device, wStat, GPUBufferUsage.STORAGE);
	const xFB = uploadBuf(device, xFull, GPUBufferUsage.STORAGE);
	const x1B = uploadBuf(device, xStat.subarray(0, tC1 * HIDDEN), GPUBufferUsage.STORAGE);
	const x2B = uploadBuf(device, xStat.subarray(tC1 * HIDDEN, tFull * HIDDEN), GPUBufferUsage.STORAGE);
	const st0B = uploadBuf(device, stInStat, GPUBufferUsage.STORAGE);
	const stFB = device.createBuffer({ size: 3 * HIDDEN * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	const st1B = device.createBuffer({ size: 3 * HIDDEN * 4, usage: GPUBufferUsage.STORAGE });
	const st2B = device.createBuffer({ size: 3 * HIDDEN * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	const outFB = device.createBuffer({ size: tFull * HIDDEN * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	const out1B = device.createBuffer({ size: tC1 * HIDDEN * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	const out2B = device.createBuffer({ size: tC2 * HIDDEN * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	const mkBg = (pBuf: GPUBuffer, xB: GPUBuffer, sIn: GPUBuffer, sOut: GPUBuffer, oB: GPUBuffer) =>
		device.createBindGroup({
			layout: pipes.staticSconv.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pBuf } },
				{ binding: 1, resource: { buffer: xB } },
				{ binding: 2, resource: { buffer: wB } },
				{ binding: 3, resource: { buffer: sIn } },
				{ binding: 4, resource: { buffer: sOut } },
				{ binding: 5, resource: { buffer: oB } },
			],
		});
	enc = device.createCommandEncoder();
	cpass = enc.beginComputePass();
	cpass.setPipeline(pipes.staticSconv);
	cpass.setBindGroup(0, mkBg(pF, xFB, st0B, stFB, outFB));
	cpass.dispatchWorkgroups(Math.ceil(HIDDEN / 64), Math.ceil(tFull / SCONV_TILE_T));
	cpass.setBindGroup(0, mkBg(p1, x1B, st0B, st1B, out1B));
	cpass.dispatchWorkgroups(Math.ceil(HIDDEN / 64), Math.ceil(tC1 / SCONV_TILE_T));
	cpass.setBindGroup(0, mkBg(p2, x2B, st1B, st2B, out2B));
	cpass.dispatchWorkgroups(Math.ceil(HIDDEN / 64), Math.ceil(tC2 / SCONV_TILE_T));
	cpass.end();
	device.queue.submit([enc.finish()]);
	const [gFullOut, gFullSt, g1Out, g2Out, g2St] = await Promise.all([
		readBackF32(device, outFB, tFull * HIDDEN),
		readBackF32(device, stFB, 3 * HIDDEN),
		readBackF32(device, out1B, tC1 * HIDDEN),
		readBackF32(device, out2B, tC2 * HIDDEN),
		readBackF32(device, st2B, 3 * HIDDEN),
	]);
	const combined = new Float32Array(tFull * HIDDEN);
	combined.set(g1Out, 0);
	combined.set(g2Out, tC1 * HIDDEN);
	const chunkParityErr = Math.max(maxAbsDiff(combined, gFullOut), maxAbsDiff(g2St, gFullSt));
	for (const b of [pF, p1, p2, wB, xFB, x1B, x2B, st0B, stFB, st1B, st2B, outFB, out1B, out2B]) b.destroy();

	return [
		{ name: "prefill-static-sconv-t64", pass: Math.max(statOutErr, statStErr) <= 2e-5, maxErr: Math.max(statOutErr, statStErr), limit: 2e-5, note: `out=${statOutErr.toExponential(2)} state=${statStErr.toExponential(2)}` },
		{ name: "prefill-dynamic-sconv-t64", pass: Math.max(dynOutErr, dynStErr) <= 2e-5, maxErr: Math.max(dynOutErr, dynStErr), limit: 2e-5, note: `out=${dynOutErr.toExponential(2)} state=${dynStErr.toExponential(2)}` },
		{ name: "prefill-gpu-chunked-17+16-parity", pass: chunkParityErr === 0, maxErr: chunkParityErr, limit: 0, note: `GPU one-shot 33 vs 17+16 err=${chunkParityErr.toExponential(2)}` },
	];
}

async function runPrefillBenchmarks(
	device: GPUDevice,
	pipes: ReturnType<typeof createInklingPrefillPipelines>,
	timestamps: boolean,
): Promise<PrefillBenchRow[]> {
	const tokenCounts = [64, 128, 256] as const;
	const maxT = 256;

	// 24 distinct physical layer BF16 QKV [8576, 2304] (948 MB) + Wo [2304, 3072] (340 MB)
	const qkvBytes = QKV_FUSED_ROWS * HIDDEN * 2;
	const woBytes = HIDDEN * Q_DIM * 2;
	const seedQkv = uploadBuf(device, packBf16(randF32(QKV_FUSED_ROWS * HIDDEN, 9100, 0.03)), GPUBufferUsage.COPY_SRC);
	const seedWo = uploadBuf(device, packBf16(randF32(HIDDEN * Q_DIM, 9101, 0.03)), GPUBufferUsage.COPY_SRC);
	const qkvBufs: GPUBuffer[] = [];
	const woBufs: GPUBuffer[] = [];
	for (let l = 0; l < PHYSICAL_LAYERS; l++) {
		const qb = device.createBuffer({ size: qkvBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		const wb = device.createBuffer({ size: woBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		tileOnGpu(device, seedQkv, qkvBytes, qb, qkvBytes);
		tileOnGpu(device, seedWo, woBytes, wb, woBytes);
		qkvBufs.push(qb);
		woBufs.push(wb);
	}

	// 48 distinct KV slots sized for 256-token prefill (48 x 2 x 256 x 8 x 128 x 2B = 48 MB total)
	const kvSlotBytes = maxT * KV * HEAD_DIM * 2;
	const seedKv = uploadBuf(device, packF16Slot(randF32(maxT * KV * HEAD_DIM, 9102, 0.7)), GPUBufferUsage.COPY_SRC);
	const kSlots: GPUBuffer[] = [];
	const vSlots: GPUBuffer[] = [];
	for (let v = 0; v < SLIDING_VISITS + GLOBAL_VISITS; v++) {
		const kb = device.createBuffer({ size: kvSlotBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		const vb = device.createBuffer({ size: kvSlotBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		tileOnGpu(device, seedKv, kvSlotBytes, kb, kvSlotBytes);
		tileOnGpu(device, seedKv, kvSlotBytes, vb, kvSlotBytes);
		kSlots.push(kb);
		vSlots.push(vb);
	}
	await device.queue.onSubmittedWorkDone();
	for (const s of [seedQkv, seedWo, seedKv]) s.destroy();

	const relTables: GPUBuffer[] = [];
	for (let l = 0; l < PHYSICAL_LAYERS; l++) {
		relTables.push(uploadBuf(device, transposeRelProj(randF32(D_REL * REL_EXTENT, 9200 + l, 0.3)), GPUBufferUsage.STORAGE));
	}

	const xHidden = uploadBuf(device, randF32(maxT * HIDDEN, 9300, 0.8), GPUBufferUsage.STORAGE);
	const xQDim = uploadBuf(device, randF32(maxT * Q_DIM, 9301, 0.8), GPUBufferUsage.STORAGE);
	const yQkv = device.createBuffer({ size: maxT * QKV_FUSED_ROWS * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	const yWo = uploadBuf(device, randF32(maxT * HIDDEN, 9302, 0.5), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
	const qBuf = uploadBuf(device, randF32(maxT * H * HEAD_DIM, 9303, 0.8), GPUBufferUsage.STORAGE);
	const rBuf = uploadBuf(device, randF32(maxT * H * D_REL, 9304, 0.8), GPUBufferUsage.STORAGE);
	const sinkBuf = uploadBuf(device, randF32(maxT * H, 9305, 1.5, -0.4), GPUBufferUsage.STORAGE);
	const gateBuf = uploadBuf(device, randF32(maxT * H * HEAD_DIM, 9306, 1.8), GPUBufferUsage.STORAGE);
	const attnOut = device.createBuffer({ size: maxT * H * HEAD_DIM * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

	const sconvW2304 = uploadBuf(device, packBf16(randF32(HIDDEN * 4, 9400, 0.8)), GPUBufferUsage.STORAGE);
	const sconvW1024 = uploadBuf(device, packBf16(randF32(KV_DIM * 4, 9401, 0.8)), GPUBufferUsage.STORAGE);
	const dynStaticW = uploadBuf(device, packBf16(randF32(4 * KV_DIM, 9402, 1.8)), GPUBufferUsage.STORAGE);
	const dynWp = uploadBuf(device, packBf16(randF32(32 * HIDDEN, 9403, 0.02)), GPUBufferUsage.STORAGE);
	const dynWScratch = device.createBuffer({ size: maxT * 32 * 4, usage: GPUBufferUsage.STORAGE });
	const stIn2304 = uploadBuf(device, randF32(3 * HIDDEN, 9404, 0.5), GPUBufferUsage.STORAGE);
	const stOut2304 = device.createBuffer({ size: 3 * HIDDEN * 4, usage: GPUBufferUsage.STORAGE });
	const stIn1024 = uploadBuf(device, randF32(3 * KV_DIM, 9405, 0.5), GPUBufferUsage.STORAGE);
	const stOut1024 = device.createBuffer({ size: 3 * KV_DIM * 4, usage: GPUBufferUsage.STORAGE });
	const xKv = uploadBuf(device, randF32(maxT * KV_DIM, 9406, 0.7), GPUBufferUsage.STORAGE);
	const out2304 = device.createBuffer({ size: maxT * HIDDEN * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	const out1024 = device.createBuffer({ size: maxT * KV_DIM * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

	const schedule: number[] = [];
	for (let l = 0; l < 6; l++) schedule.push(l);
	for (let p = 0; p < 3; p++) for (let l = 6; l < 18; l++) schedule.push(l);
	for (let l = 18; l < 24; l++) schedule.push(l);

	const rows: PrefillBenchRow[] = [];
	for (const T of tokenCounts) {
		const pSlide = uploadBuf(device, prefillAttentionParams({ qLen: T, offset: 0, numHeads: H, kvHeads: KV, window: SLIDING_WINDOW, ring: 0 }), GPUBufferUsage.UNIFORM);
		const pGlob = uploadBuf(device, prefillAttentionParams({ qLen: T, offset: 0, numHeads: H, kvHeads: KV, window: 0, ring: 0 }), GPUBufferUsage.UNIFORM);
		const pQkv = uploadBuf(device, bf16GemmParams(QKV_FUSED_ROWS, T, HIDDEN), GPUBufferUsage.UNIFORM);
		const pWo = uploadBuf(device, bf16GemmParams(HIDDEN, T, Q_DIM), GPUBufferUsage.UNIFORM);
		const pDynP = uploadBuf(device, bf16GemmParams(32, T, HIDDEN), GPUBufferUsage.UNIFORM);
		const pConv2304 = uploadBuf(device, prefillSconvParams(T, HIDDEN), GPUBufferUsage.UNIFORM);
		const pConv1024 = uploadBuf(device, prefillSconvParams(T, KV_DIM, KV, HEAD_DIM), GPUBufferUsage.UNIFORM);

		const attnBgs = schedule.map((l, v) =>
			device.createBindGroup({
				layout: pipes.attention.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: l % 6 === 5 ? pGlob : pSlide } },
					{ binding: 1, resource: { buffer: qBuf } },
					{ binding: 2, resource: { buffer: kSlots[v]! } },
					{ binding: 3, resource: { buffer: vSlots[v]! } },
					{ binding: 4, resource: { buffer: rBuf } },
					{ binding: 5, resource: { buffer: relTables[l]! } },
					{ binding: 6, resource: { buffer: sinkBuf } },
					{ binding: 7, resource: { buffer: gateBuf } },
					{ binding: 8, resource: { buffer: attnOut } },
				],
			}),
		);
		const qkvBgs = schedule.map((l) =>
			device.createBindGroup({
				layout: pipes.gemm.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: pQkv } },
					{ binding: 1, resource: { buffer: qkvBufs[l]! } },
					{ binding: 2, resource: { buffer: xHidden } },
					{ binding: 3, resource: { buffer: yQkv } },
				],
			}),
		);
		const woBgs = schedule.map((l) =>
			device.createBindGroup({
				layout: pipes.gemmAdd.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: pWo } },
					{ binding: 1, resource: { buffer: woBufs[l]! } },
					{ binding: 2, resource: { buffer: xQDim } },
					{ binding: 3, resource: { buffer: yWo } },
				],
			}),
		);
		const bgStat2304 = device.createBindGroup({
			layout: pipes.staticSconv.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pConv2304 } },
				{ binding: 1, resource: { buffer: xHidden } },
				{ binding: 2, resource: { buffer: sconvW2304 } },
				{ binding: 3, resource: { buffer: stIn2304 } },
				{ binding: 4, resource: { buffer: stOut2304 } },
				{ binding: 5, resource: { buffer: out2304 } },
			],
		});
		const bgStat1024 = device.createBindGroup({
			layout: pipes.staticSconv.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pConv1024 } },
				{ binding: 1, resource: { buffer: xKv } },
				{ binding: 2, resource: { buffer: sconvW1024 } },
				{ binding: 3, resource: { buffer: stIn1024 } },
				{ binding: 4, resource: { buffer: stOut1024 } },
				{ binding: 5, resource: { buffer: out1024 } },
			],
		});
		const bgDynP = device.createBindGroup({
			layout: pipes.gemm.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pDynP } },
				{ binding: 1, resource: { buffer: dynWp } },
				{ binding: 2, resource: { buffer: xHidden } },
				{ binding: 3, resource: { buffer: dynWScratch } },
			],
		});
		const bgDynConv = device.createBindGroup({
			layout: pipes.dynamicSconv.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pConv1024 } },
				{ binding: 1, resource: { buffer: xKv } },
				{ binding: 2, resource: { buffer: dynStaticW } },
				{ binding: 3, resource: { buffer: dynWScratch } },
				{ binding: 4, resource: { buffer: stIn1024 } },
				{ binding: 5, resource: { buffer: stOut1024 } },
				{ binding: 6, resource: { buffer: out1024 } },
			],
		});

		const runAttn = (cpass: GPUComputePassEncoder) => {
			cpass.setPipeline(pipes.attention);
			const qTiles = Math.ceil(T / PREFILL_BQ);
			for (let v = 0; v < 48; v++) {
				cpass.setBindGroup(0, attnBgs[v]!);
				cpass.dispatchWorkgroups(H, qTiles);
			}
		};
		const runGemm = (cpass: GPUComputePassEncoder) => {
			const gQkvX = Math.ceil(QKV_FUSED_ROWS / GEMM_BM);
			const gWoX = Math.ceil(HIDDEN / GEMM_BM);
			const gY = Math.ceil(T / GEMM_BN);
			for (let v = 0; v < 48; v++) {
				cpass.setPipeline(pipes.gemm);
				cpass.setBindGroup(0, qkvBgs[v]!);
				cpass.dispatchWorkgroups(gQkvX, gY);
				cpass.setPipeline(pipes.gemmAdd);
				cpass.setBindGroup(0, woBgs[v]!);
				cpass.dispatchWorkgroups(gWoX, gY);
			}
		};
		const runSconv = (cpass: GPUComputePassEncoder) => {
			const tTiles = Math.ceil(T / SCONV_TILE_T);
			cpass.setPipeline(pipes.staticSconv);
			for (let i = 0; i < 96; i++) {
				cpass.setBindGroup(0, bgStat2304);
				cpass.dispatchWorkgroups(Math.ceil(HIDDEN / 64), tTiles);
			}
			for (let i = 0; i < 80; i++) {
				cpass.setBindGroup(0, bgStat1024);
				cpass.dispatchWorkgroups(Math.ceil(KV_DIM / 64), tTiles);
			}
			for (let i = 0; i < 16; i++) {
				cpass.setPipeline(pipes.gemm);
				cpass.setBindGroup(0, bgDynP);
				cpass.dispatchWorkgroups(Math.ceil(32 / GEMM_BM), Math.ceil(T / GEMM_BN));
				cpass.setPipeline(pipes.dynamicSconv);
				cpass.setBindGroup(0, bgDynConv);
				cpass.dispatchWorkgroups(Math.ceil(KV_DIM / 64), tTiles);
			}
		};

		for (let w = 0; w < 2; w++) {
			await timePass(device, timestamps, runAttn);
			await timePass(device, timestamps, runGemm);
			await timePass(device, timestamps, runSconv);
		}
		const ta: number[] = [];
		const tg: number[] = [];
		const ts: number[] = [];
		for (let r = 0; r < 7; r++) {
			ta.push(await timePass(device, timestamps, runAttn));
			tg.push(await timePass(device, timestamps, runGemm));
			ts.push(await timePass(device, timestamps, runSconv));
		}

		// Full-array finite & nonzero verification on every timed workload
		const okAttn = checkFiniteNonZero(await readBackF32(device, attnOut, T * H * HEAD_DIM));
		const okQkv = checkFiniteNonZero(await readBackF32(device, yQkv, T * QKV_FUSED_ROWS));
		const okWo = checkFiniteNonZero(await readBackF32(device, yWo, T * HIDDEN));
		const okS2304 = checkFiniteNonZero(await readBackF32(device, out2304, T * HIDDEN));
		const okS1024 = checkFiniteNonZero(await readBackF32(device, out1024, T * KV_DIM));

		const aMs = median(ta);
		const gMs = median(tg);
		const sMs = median(ts);
		const gemmFlops = 48 * 2 * T * (QKV_FUSED_ROWS * HIDDEN + HIDDEN * Q_DIM);
		const totalMs = aMs + gMs + sMs;
		rows.push({
			tokens: T,
			attn48Ms: aMs,
			gemm48Ms: gMs,
			gemmTflops: gemmFlops / (gMs * 1e9),
			sconv48Ms: sMs,
			totalComponentMs: totalMs,
			componentTokS: (T * 1000) / totalMs,
			allOutputsFinite: okAttn && okQkv && okWo && okS2304 && okS1024,
		});

		for (const u of [pSlide, pGlob, pQkv, pWo, pDynP, pConv2304, pConv1024]) u.destroy();
	}

	for (const b of [
		...qkvBufs, ...woBufs, ...kSlots, ...vSlots, ...relTables,
		xHidden, xQDim, yQkv, yWo, qBuf, rBuf, sinkBuf, gateBuf, attnOut,
		sconvW2304, sconvW1024, dynStaticW, dynWp, dynWScratch, stIn2304, stOut2304,
		stIn1024, stOut1024, xKv, out2304, out1024,
	]) {
		b.destroy();
	}
	return rows;
}

function renderReport(report: Report) {
	const root = document.getElementById("app")!;
	root.textContent = "";

	const header = document.createElement("div");
	header.style.cssText = "display:flex;flex-wrap:wrap;justify-content:space-between;align-items:baseline;gap:8px;margin-bottom:10px;border-bottom:1px solid #30363d;padding-bottom:8px;";
	const h1 = document.createElement("h1");
	h1.textContent = "Inkling 2 Mini Prompt Prefill: Banded Flash-Prefill, BF16 GEMM & Batched SConv (WebGPU)";
	h1.style.cssText = "margin:0;font-size:16.5px;color:#f0f6fc;";
	const badge = document.createElement("span");
	const allOk = report.checksPassed === report.checksTotal && report.gpuErrors.length === 0 && report.bench.every((r) => r.allOutputsFinite);
	badge.textContent = allOk ? `PASS ${report.checksPassed}/${report.checksTotal} • 0 GPU errs` : `FAIL ${report.checksPassed}/${report.checksTotal}`;
	badge.style.cssText = `padding:3px 10px;border-radius:12px;font-size:12px;font-weight:700;background:${allOk ? "#1f6f3b" : "#9e2a2b"};color:#fff;`;
	header.append(h1, badge);
	root.append(header);

	const meta = document.createElement("div");
	meta.textContent = `Adapter: ${report.adapter} | subgroups=${report.subgroups} | timestamps=${report.timestamps} | <=8 storage buffers/stage | worst max|gpu-ref|=${report.worstErr.toExponential(2)} | 48-visit real shapes (H=24 KV=8 D=128 d_rel=16)`;
	meta.style.cssText = "font-size:11.5px;color:#8b949e;margin-bottom:12px;";
	root.append(meta);

	const bh = document.createElement("h2");
	bh.textContent = "48-Visit Real-Shape Prompt Prefill Components (24 Distinct BF16 Physical Layers)";
	bh.style.cssText = "font-size:13.5px;color:#79c0ff;margin:6px 0 6px;";
	root.append(bh);

	const tableWrap = document.createElement("div");
	tableWrap.style.cssText = "overflow-x:auto;margin-bottom:12px;";
	const table = document.createElement("table");
	table.style.cssText = "width:100%;border-collapse:collapse;font-size:12px;";
	const cols = ["Prompt T", "48v Banded Attn (ms)", "48v BF16 GEMM (ms)", "GEMM TFLOP/s", "48v Batched SConv (ms)", "Component Sum (ms)", "Component tok/s"];
	const thead = document.createElement("tr");
	for (const c of cols) {
		const th = document.createElement("th");
		th.textContent = c;
		th.style.cssText = "text-align:right;padding:5px 7px;border-bottom:1px solid #30363d;color:#8b949e;";
		if (c === "Prompt T") th.style.textAlign = "left";
		thead.append(th);
	}
	table.append(thead);
	for (const r of report.bench) {
		const tr = document.createElement("tr");
		const vals = [
			`${r.tokens}`,
			r.attn48Ms.toFixed(3),
			r.gemm48Ms.toFixed(3),
			r.gemmTflops.toFixed(2),
			r.sconv48Ms.toFixed(3),
			r.totalComponentMs.toFixed(3),
			`${r.componentTokS.toFixed(0)}`,
		];
		vals.forEach((v, idx) => {
			const td = document.createElement("td");
			td.textContent = v;
			td.style.cssText = "text-align:right;padding:5px 7px;border-bottom:1px solid #21262d;";
			if (idx === 0) td.style.cssText += "text-align:left;font-weight:700;color:#f0f6fc;";
			if (idx === 3 || idx === 6) td.style.color = "#56d364";
			tr.append(td);
		});
		table.append(tr);
	}
	tableWrap.append(table);
	root.append(tableWrap);

	const ch = document.createElement("h2");
	ch.textContent = `Exactness Verification Suite (${report.checksPassed}/${report.checksTotal} PASS vs FP64 CPU Reference)`;
	ch.style.cssText = "font-size:13.5px;color:#79c0ff;margin:6px 0 6px;";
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
	foot.style.cssText = "margin-top:8px;font-size:11px;color:#8b949e;";
	root.append(foot);
}

async function main() {
	const status = document.getElementById("app")!;
	const fresh = new URLSearchParams(location.search).has("fresh");
	if (!fresh) {
		try {
			const res = await fetch("./api/result");
			if (res.ok) {
				const cached = (await res.json()) as Partial<Report> & { pending?: boolean };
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

	const gpuErrors: string[] = [];
	device.addEventListener("uncapturederror", (ev: GPUUncapturedErrorEvent) => {
		gpuErrors.push(ev.error.message);
	});

	let report: Report;
	try {
		status.textContent = "Running Inkling prompt prefill correctness suite...";
		const pipes = createInklingPrefillPipelines(device);
		const checks: CheckRow[] = [];

		checks.push(await runPrefillAttnCheck(device, pipes, "prefill-attn-causal-64", { qLen: 64, offset: 0, numHeads: H, kvHeads: KV, window: SLIDING_WINDOW, ring: 0 }, 101));
		checks.push(await runPrefillAttnCheck(device, pipes, "prefill-attn-nonmult4-37", { qLen: 37, offset: 0, numHeads: H, kvHeads: KV, window: SLIDING_WINDOW, ring: 0 }, 102));
		checks.push(await runPrefillAttnCheck(device, pipes, "prefill-attn-chunked-ring-wrap", { qLen: 48, offset: 1400, numHeads: H, kvHeads: KV, window: SLIDING_WINDOW, ring: SLIDING_WINDOW }, 103));
		checks.push(await runPrefillAttnCheck(device, pipes, "prefill-attn-global-rel-boundary", { qLen: 48, offset: 1200, numHeads: H, kvHeads: KV, window: 0, ring: 0 }, 104));

		checks.push(await runGemmCheck(device, pipes, "bf16-gemm-qkv-t64", 256, 64, HIDDEN, false, 201));
		checks.push(await runGemmCheck(device, pipes, "bf16-gemm-nonmult-m137-t73", 137, 73, HIDDEN, false, 202));
		checks.push(await runGemmCheck(device, pipes, "bf16-gemm-wo-add-t64", 256, 64, Q_DIM, true, 203));

		const sconvChecks = await runPrefillSconvChecks(device, pipes);
		checks.push(...sconvChecks);

		status.textContent = "Running 48-visit real-shape prompt prefill benchmark...";
		const bench = await runPrefillBenchmarks(device, pipes, hasTimestamps);

		const checksPassed = checks.filter((c) => c.pass).length;
		const worstErr = Math.max(...checks.map((c) => c.maxErr));

		report = {
			adapter: adapterLabel,
			subgroups: hasSubgroups,
			timestamps: hasTimestamps,
			gpuErrors,
			checks,
			checksPassed,
			checksTotal: checks.length,
			worstErr,
			bench,
			scopeNote: "Scope: component-only synthetic prefill benchmark (48 visits of banded+sink+gated Flash-Prefill attention, 24 distinct BF16 QKV+Wo GEMM layers = 1.29 GB, and 48 visits of static+dynamic batched SConv; excludes routed MoE prefill GEMM and full-model quality).",
		};
	} finally {
		device.destroy();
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
		body: JSON.stringify({ error: err instanceof Error ? err.stack || err.message : String(err) }),
	}).catch(() => {});
});
