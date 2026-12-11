// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Live Chrome WebGPU verification & real-shape 48-visit benchmark for Inkling 2 Mini's
// zero-conversion BF16 dense projections, static & global dynamic short convolutions,
// and depth-wise block attention residuals (attnres).

import {
	HIDDEN_SIZE,
	LOGIT_SOFTCAP,
	attnResParams,
	bf16EmbedParams,
	bf16MatvecParams,
	bf16MatvecWorkgroups,
	createBf16DensePipelines,
	packBf16,
	referenceAttnRes,
	referenceBf16Matvec,
	referenceDynamicSconv,
	referenceStaticSconv,
	sconvParams,
	unpackBf16,
} from "./bf16-dense";

const H = HIDDEN_SIZE; // 2304
const Q_DIM = 3072;
const KV_DIM = 1024;
const QKV_FUSED_ROWS = 8576; // 3072(Q) + 3072(gate) + 1024(K) + 1024(V) + 384(R) + 24(sink)
const VOCAB_UNPADDED = 200058;
const PHYSICAL_LAYERS = 24;
const VISITS = 48;

interface CheckRow {
	name: string;
	pass: boolean;
	maxErr: number;
	limit: number;
	note: string;
}

interface BenchRow {
	name: string;
	dispatches: number;
	activeMB: number;
	medianMs: number;
	minMs: number;
	bwGBs: number;
	finiteNonZero: boolean;
	validatedValues: number;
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
	bench: BenchRow[];
	totalDensePlusLmHeadMs: number;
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

function randF32(n: number, seed: number, scale = 1.0): Float32Array {
	const rng = mulberry32(seed);
	const out = new Float32Array(n);
	for (let i = 0; i < n; i++) out[i] = (rng() * 2 - 1) * scale;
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

async function runMatvecCheck(
	device: GPUDevice,
	name: string,
	rows: number,
	cols: number,
	epilogue: "none" | "add" | "softcap",
	useSubgroups: boolean,
	seed: number,
	extreme = false,
): Promise<CheckRow> {
	const pipes = createBf16DensePipelines(device, useSubgroups);
	const wF32 = randF32(rows * cols, seed + 1, extreme ? 2.5 : 0.04);
	const wPacked = packBf16(wF32);
	const x = randF32(cols, seed + 2, extreme ? 4.0 : 1.0);
	const yInit = epilogue === "add" ? randF32(rows, seed + 3, 1.5) : new Float32Array(rows);
	const softcap = epilogue === "softcap" ? LOGIT_SOFTCAP : 0.0;
	const ref = referenceBf16Matvec(wPacked, x, rows, cols, {
		addTo: epilogue === "add" ? yInit : undefined,
		softcap,
	});

	const pBuf = uploadBuf(device, bf16MatvecParams(rows, cols, softcap), GPUBufferUsage.UNIFORM);
	const wBuf = uploadBuf(device, wPacked, GPUBufferUsage.STORAGE);
	const xBuf = uploadBuf(device, x, GPUBufferUsage.STORAGE);
	const yBuf = uploadBuf(device, yInit, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
	const pipe = epilogue === "add" ? pipes.matvecAdd : epilogue === "softcap" ? pipes.matvecSoftcap : pipes.matvec;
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
	cpass.dispatchWorkgroups(bf16MatvecWorkgroups(rows));
	cpass.end();
	device.queue.submit([enc.finish()]);

	const gpu = await readBackF32(device, yBuf, rows);
	const err = maxAbsDiff(gpu, ref);
	for (const b of [pBuf, wBuf, xBuf, yBuf]) b.destroy();

	const limit = epilogue === "softcap" ? 1e-4 : 2e-5;
	return { name, pass: err <= limit && checkFiniteNonZero(gpu), maxErr: err, limit, note: `${rows}x${cols} err=${err.toExponential(2)}` };
}

async function runEmbedCheck(device: GPUDevice, pipes: ReturnType<typeof createBf16DensePipelines>): Promise<CheckRow> {
	const vocab = 512;
	const tokenId = 347;
	const table = packBf16(randF32(vocab * H, 401, 0.5));
	const expected = unpackBf16(table.subarray((tokenId * H) / 2, ((tokenId + 1) * H) / 2));

	const pBuf = uploadBuf(device, bf16EmbedParams(tokenId, H), GPUBufferUsage.UNIFORM);
	const eBuf = uploadBuf(device, table, GPUBufferUsage.STORAGE);
	const oBuf = device.createBuffer({ size: H * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	const bg = device.createBindGroup({
		layout: pipes.embed.getBindGroupLayout(0),
		entries: [
			{ binding: 0, resource: { buffer: pBuf } },
			{ binding: 1, resource: { buffer: eBuf } },
			{ binding: 2, resource: { buffer: oBuf } },
		],
	});
	const enc = device.createCommandEncoder();
	const cpass = enc.beginComputePass();
	cpass.setPipeline(pipes.embed);
	cpass.setBindGroup(0, bg);
	cpass.dispatchWorkgroups(Math.ceil(H / 2 / 64));
	cpass.end();
	device.queue.submit([enc.finish()]);

	const gpu = await readBackF32(device, oBuf, H);
	const err = maxAbsDiff(gpu, expected);
	for (const b of [pBuf, eBuf, oBuf]) b.destroy();
	return { name: "bf16-embed-lookup", pass: err === 0 && checkFiniteNonZero(gpu), maxErr: err, limit: 0, note: `bit-exact err=${err.toExponential(2)}` };
}

async function runStaticSconvCheck(device: GPUDevice, pipes: ReturnType<typeof createBf16DensePipelines>): Promise<CheckRow> {
	const C = H;
	const wPacked = packBf16(randF32(C * 4, 501, 1.1));
	let cpuState = randF32(3 * C, 502, 0.7);
	const stateBuf = uploadBuf(device, cpuState, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
	const pBuf = uploadBuf(device, sconvParams(C), GPUBufferUsage.UNIFORM);
	const wBuf = uploadBuf(device, wPacked, GPUBufferUsage.STORAGE);
	const outBuf = device.createBuffer({ size: C * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

	let worstOut = 0;
	for (let step = 0; step < 3; step++) {
		const x = randF32(C, 510 + step, 1.2);
		const ref = referenceStaticSconv(x, wPacked, cpuState);
		cpuState = ref.nextState;

		const xBuf = uploadBuf(device, x, GPUBufferUsage.STORAGE);
		const bg = device.createBindGroup({
			layout: pipes.staticSconv.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pBuf } },
				{ binding: 1, resource: { buffer: xBuf } },
				{ binding: 2, resource: { buffer: wBuf } },
				{ binding: 3, resource: { buffer: stateBuf } },
				{ binding: 4, resource: { buffer: outBuf } },
			],
		});
		const enc = device.createCommandEncoder();
		const cpass = enc.beginComputePass();
		cpass.setPipeline(pipes.staticSconv);
		cpass.setBindGroup(0, bg);
		cpass.dispatchWorkgroups(Math.ceil(C / 64));
		cpass.end();
		device.queue.submit([enc.finish()]);

		const gpuOut = await readBackF32(device, outBuf, C);
		worstOut = Math.max(worstOut, maxAbsDiff(gpuOut, ref.out));
		xBuf.destroy();
	}
	const gpuState = await readBackF32(device, stateBuf, 3 * C);
	const stateErr = maxAbsDiff(gpuState, cpuState);
	for (const b of [stateBuf, pBuf, wBuf, outBuf]) b.destroy();

	const err = Math.max(worstOut, stateErr);
	const limit = 2e-5;
	return { name: "static-sconv-3step-chain", pass: err <= limit, maxErr: err, limit, note: `out=${worstOut.toExponential(2)} state=${stateErr.toExponential(2)}` };
}

async function runDynamicSconvCheck(device: GPUDevice, pipes: ReturnType<typeof createBf16DensePipelines>): Promise<CheckRow> {
	const C = KV_DIM; // 1024 = 8 heads x 128
	const numHeads = 8;
	const headDim = 128;
	// Match real HF Layer 5 stats: static_w rms ~1.82, weight_proj rms ~0.02
	const staticW = packBf16(randF32(4 * C, 601, 3.0));
	const weightProj = packBf16(randF32(32 * H, 602, 0.035));
	let cpuState = randF32(3 * C, 603, 0.7);

	const stateBuf = uploadBuf(device, cpuState, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
	const pConvBuf = uploadBuf(device, sconvParams(C, numHeads, headDim), GPUBufferUsage.UNIFORM);
	const pProjBuf = uploadBuf(device, bf16MatvecParams(32, H), GPUBufferUsage.UNIFORM);
	const swBuf = uploadBuf(device, staticW, GPUBufferUsage.STORAGE);
	const wpBuf = uploadBuf(device, weightProj, GPUBufferUsage.STORAGE);
	const dynWBuf = device.createBuffer({ size: 32 * 4, usage: GPUBufferUsage.STORAGE });
	const outBuf = device.createBuffer({ size: C * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

	let worstOut = 0;
	for (let step = 0; step < 3; step++) {
		const x = randF32(C, 610 + step, 1.0);
		const dynIn = randF32(H, 620 + step, 1.0);
		const refDynW = referenceBf16Matvec(weightProj, dynIn, 32, H);
		const ref = referenceDynamicSconv(x, staticW, refDynW, cpuState, numHeads, headDim);
		cpuState = ref.nextState;

		const xBuf = uploadBuf(device, x, GPUBufferUsage.STORAGE);
		const dynInBuf = uploadBuf(device, dynIn, GPUBufferUsage.STORAGE);
		const bgProj = device.createBindGroup({
			layout: pipes.matvec.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pProjBuf } },
				{ binding: 1, resource: { buffer: wpBuf } },
				{ binding: 2, resource: { buffer: dynInBuf } },
				{ binding: 3, resource: { buffer: dynWBuf } },
			],
		});
		const bgConv = device.createBindGroup({
			layout: pipes.dynamicSconv.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pConvBuf } },
				{ binding: 1, resource: { buffer: xBuf } },
				{ binding: 2, resource: { buffer: swBuf } },
				{ binding: 3, resource: { buffer: dynWBuf } },
				{ binding: 4, resource: { buffer: stateBuf } },
				{ binding: 5, resource: { buffer: outBuf } },
			],
		});
		const enc = device.createCommandEncoder();
		const cpass = enc.beginComputePass();
		cpass.setPipeline(pipes.matvec);
		cpass.setBindGroup(0, bgProj);
		cpass.dispatchWorkgroups(bf16MatvecWorkgroups(32));
		cpass.setPipeline(pipes.dynamicSconv);
		cpass.setBindGroup(0, bgConv);
		cpass.dispatchWorkgroups(Math.ceil(C / 64));
		cpass.end();
		device.queue.submit([enc.finish()]);

		const gpuOut = await readBackF32(device, outBuf, C);
		worstOut = Math.max(worstOut, maxAbsDiff(gpuOut, ref.out));
		xBuf.destroy();
		dynInBuf.destroy();
	}
	const gpuState = await readBackF32(device, stateBuf, 3 * C);
	const stateErr = maxAbsDiff(gpuState, cpuState);
	for (const b of [stateBuf, pConvBuf, pProjBuf, swBuf, wpBuf, dynWBuf, outBuf]) b.destroy();

	const err = Math.max(worstOut, stateErr);
	const limit = 2e-5;
	return { name: "dynamic-sconv-3step-chain", pass: err <= limit, maxErr: err, limit, note: `out=${worstOut.toExponential(2)} state=${stateErr.toExponential(2)}` };
}

async function runAttnResCheck(
	device: GPUDevice,
	name: string,
	numStates: number,
	numQueries: number,
	applyOutNorm: boolean,
	useSubgroups: boolean,
	seed: number,
): Promise<CheckRow> {
	const pipes = createBf16DensePipelines(device, useSubgroups);
	const states = randF32(numStates * H, seed + 1, 1.5);
	const queries = randF32(numQueries * H, seed + 2, 1.2);
	const normW = randF32(numQueries * H, seed + 3, 1.5);
	const ref = referenceAttnRes(states, queries, numStates, numQueries, H, applyOutNorm ? normW : undefined);

	const pBuf = uploadBuf(device, attnResParams(numStates, numQueries, H, applyOutNorm), GPUBufferUsage.UNIFORM);
	const sBuf = uploadBuf(device, states, GPUBufferUsage.STORAGE);
	const qBuf = uploadBuf(device, queries, GPUBufferUsage.STORAGE);
	const nBuf = uploadBuf(device, normW, GPUBufferUsage.STORAGE);
	const oBuf = device.createBuffer({ size: numQueries * H * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

	const bg = device.createBindGroup({
		layout: pipes.attnRes.getBindGroupLayout(0),
		entries: [
			{ binding: 0, resource: { buffer: pBuf } },
			{ binding: 1, resource: { buffer: sBuf } },
			{ binding: 2, resource: { buffer: qBuf } },
			{ binding: 3, resource: { buffer: nBuf } },
			{ binding: 4, resource: { buffer: oBuf } },
		],
	});
	const enc = device.createCommandEncoder();
	const cpass = enc.beginComputePass();
	cpass.setPipeline(pipes.attnRes);
	cpass.setBindGroup(0, bg);
	cpass.dispatchWorkgroups(numQueries);
	cpass.end();
	device.queue.submit([enc.finish()]);

	const gpu = await readBackF32(device, oBuf, numQueries * H);
	const err = maxAbsDiff(gpu, ref);
	for (const b of [pBuf, sBuf, qBuf, nBuf, oBuf]) b.destroy();

	const limit = 2e-5;
	return { name, pass: err <= limit && checkFiniteNonZero(gpu), maxErr: err, limit, note: `S=${numStates} Q=${numQueries} norm=${applyOutNorm} err=${err.toExponential(2)}` };
}

async function runBenchmarks(device: GPUDevice, timestamps: boolean): Promise<{ rows: BenchRow[]; totalMs: number }> {
	const pipes = createBf16DensePipelines(device, true);

	// 24 distinct physical layer BF16 QKV+Gate+Rel+Sink [8576, 2304] (948 MB) + Wo [2304, 3072] (340 MB)
	const seedQkvBytes = QKV_FUSED_ROWS * H * 2; // 39.52 MB
	const seedWoBytes = H * Q_DIM * 2; // 14.16 MB
	const seedQkv = uploadBuf(device, packBf16(randF32(QKV_FUSED_ROWS * H, 9001, 0.03)), GPUBufferUsage.COPY_SRC);
	const seedWo = uploadBuf(device, packBf16(randF32(H * Q_DIM, 9002, 0.03)), GPUBufferUsage.COPY_SRC);

	const qkvBufs: GPUBuffer[] = [];
	const woBufs: GPUBuffer[] = [];
	for (let l = 0; l < PHYSICAL_LAYERS; l++) {
		const qb = device.createBuffer({ size: seedQkvBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		const wb = device.createBuffer({ size: seedWoBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		tileOnGpu(device, seedQkv, seedQkvBytes, qb, seedQkvBytes);
		tileOnGpu(device, seedWo, seedWoBytes, wb, seedWoBytes);
		qkvBufs.push(qb);
		woBufs.push(wb);
	}

	// Real lm_head [200058, 2304] BF16 (921.87 MB) tiled from 16K-row seed
	const lmBytes = VOCAB_UNPADDED * H * 2;
	const lmSeedRows = 16384;
	const lmSeedBytes = lmSeedRows * H * 2;
	const lmSeed = uploadBuf(device, packBf16(randF32(lmSeedRows * H, 9003, 0.03)), GPUBufferUsage.COPY_SRC);
	const lmBuf = device.createBuffer({ size: lmBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
	tileOnGpu(device, lmSeed, lmSeedBytes, lmBuf, lmBytes);

	await device.queue.onSubmittedWorkDone();
	for (const s of [seedQkv, seedWo, lmSeed]) s.destroy();

	const xH = uploadBuf(device, randF32(H, 9010, 0.8), GPUBufferUsage.STORAGE);
	const xQ = uploadBuf(device, randF32(Q_DIM, 9011, 0.8), GPUBufferUsage.STORAGE);
	const yQkv = device.createBuffer({ size: QKV_FUSED_ROWS * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	const yWo = uploadBuf(device, randF32(H, 9012, 0.5), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
	const yLm = device.createBuffer({ size: VOCAB_UNPADDED * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

	const pQkv = uploadBuf(device, bf16MatvecParams(QKV_FUSED_ROWS, H), GPUBufferUsage.UNIFORM);
	const pWo = uploadBuf(device, bf16MatvecParams(H, Q_DIM), GPUBufferUsage.UNIFORM);
	const pLm = uploadBuf(device, bf16MatvecParams(VOCAB_UNPADDED, H, LOGIT_SOFTCAP), GPUBufferUsage.UNIFORM);

	// 48-visit physical schedule: 0..5, [6..17] x 3, 18..23
	const schedule: number[] = [];
	for (let l = 0; l < 6; l++) schedule.push(l);
	for (let p = 0; p < 3; p++) for (let l = 6; l < 18; l++) schedule.push(l);
	for (let l = 18; l < 24; l++) schedule.push(l);

	const qkvBgs = schedule.map((l) =>
		device.createBindGroup({
			layout: pipes.matvec.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pQkv } },
				{ binding: 1, resource: { buffer: qkvBufs[l]! } },
				{ binding: 2, resource: { buffer: xH } },
				{ binding: 3, resource: { buffer: yQkv } },
			],
		}),
	);
	const woBgs = schedule.map((l) =>
		device.createBindGroup({
			layout: pipes.matvecAdd.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pWo } },
				{ binding: 1, resource: { buffer: woBufs[l]! } },
				{ binding: 2, resource: { buffer: xQ } },
				{ binding: 3, resource: { buffer: yWo } },
			],
		}),
	);
	const lmBg = device.createBindGroup({
		layout: pipes.matvecSoftcap.getBindGroupLayout(0),
		entries: [
			{ binding: 0, resource: { buffer: pLm } },
			{ binding: 1, resource: { buffer: lmBuf } },
			{ binding: 2, resource: { buffer: xH } },
			{ binding: 3, resource: { buffer: yLm } },
		],
	});

	// Short-conv (96 static [2304] + 80 sliding [1024] + 16 global dynamic [1024]) + 96 attnres
	const sconvW2304 = uploadBuf(device, packBf16(randF32(H * 4, 9020, 0.8)), GPUBufferUsage.STORAGE);
	const sconvW1024 = uploadBuf(device, packBf16(randF32(KV_DIM * 4, 9021, 0.8)), GPUBufferUsage.STORAGE);
	const dynStaticW = uploadBuf(device, packBf16(randF32(4 * KV_DIM, 9022, 1.8)), GPUBufferUsage.STORAGE);
	const dynWeightProj = uploadBuf(device, packBf16(randF32(32 * H, 9023, 0.02)), GPUBufferUsage.STORAGE);
	const dynWScratch = device.createBuffer({ size: 32 * 4, usage: GPUBufferUsage.STORAGE });
	const state2304 = uploadBuf(device, randF32(3 * H, 9024, 0.5), GPUBufferUsage.STORAGE);
	const state1024 = uploadBuf(device, randF32(3 * KV_DIM, 9025, 0.5), GPUBufferUsage.STORAGE);
	const xKV = uploadBuf(device, randF32(KV_DIM, 9026, 0.7), GPUBufferUsage.STORAGE);
	const out2304 = device.createBuffer({ size: H * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	const out1024 = device.createBuffer({ size: KV_DIM * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	const pConv2304 = uploadBuf(device, sconvParams(H), GPUBufferUsage.UNIFORM);
	const pConv1024 = uploadBuf(device, sconvParams(KV_DIM, 8, 128), GPUBufferUsage.UNIFORM);
	const pDynProj = uploadBuf(device, bf16MatvecParams(32, H), GPUBufferUsage.UNIFORM);

	const bgConv2304 = device.createBindGroup({
		layout: pipes.staticSconv.getBindGroupLayout(0),
		entries: [
			{ binding: 0, resource: { buffer: pConv2304 } },
			{ binding: 1, resource: { buffer: xH } },
			{ binding: 2, resource: { buffer: sconvW2304 } },
			{ binding: 3, resource: { buffer: state2304 } },
			{ binding: 4, resource: { buffer: out2304 } },
		],
	});
	const bgConv1024 = device.createBindGroup({
		layout: pipes.staticSconv.getBindGroupLayout(0),
		entries: [
			{ binding: 0, resource: { buffer: pConv1024 } },
			{ binding: 1, resource: { buffer: xKV } },
			{ binding: 2, resource: { buffer: sconvW1024 } },
			{ binding: 3, resource: { buffer: state1024 } },
			{ binding: 4, resource: { buffer: out1024 } },
		],
	});
	const bgDynProj = device.createBindGroup({
		layout: pipes.matvec.getBindGroupLayout(0),
		entries: [
			{ binding: 0, resource: { buffer: pDynProj } },
			{ binding: 1, resource: { buffer: dynWeightProj } },
			{ binding: 2, resource: { buffer: xH } },
			{ binding: 3, resource: { buffer: dynWScratch } },
		],
	});
	const bgDynConv = device.createBindGroup({
		layout: pipes.dynamicSconv.getBindGroupLayout(0),
		entries: [
			{ binding: 0, resource: { buffer: pConv1024 } },
			{ binding: 1, resource: { buffer: xKV } },
			{ binding: 2, resource: { buffer: dynStaticW } },
			{ binding: 3, resource: { buffer: dynWScratch } },
			{ binding: 4, resource: { buffer: state1024 } },
			{ binding: 5, resource: { buffer: out1024 } },
		],
	});

	const arStates = uploadBuf(device, randF32(8 * H, 9030, 1.0), GPUBufferUsage.STORAGE);
	const arQuery = uploadBuf(device, randF32(4 * H, 9031, 1.0), GPUBufferUsage.STORAGE);
	const arNormW = uploadBuf(device, randF32(4 * H, 9032, 1.0), GPUBufferUsage.STORAGE);
	const arOut = device.createBuffer({ size: 4 * H * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	const pAr1 = uploadBuf(device, attnResParams(8, 1, H, true), GPUBufferUsage.UNIFORM);
	const pAr4 = uploadBuf(device, attnResParams(8, 4, H, false), GPUBufferUsage.UNIFORM);
	const bgAr1 = device.createBindGroup({
		layout: pipes.attnRes.getBindGroupLayout(0),
		entries: [
			{ binding: 0, resource: { buffer: pAr1 } },
			{ binding: 1, resource: { buffer: arStates } },
			{ binding: 2, resource: { buffer: arQuery } },
			{ binding: 3, resource: { buffer: arNormW } },
			{ binding: 4, resource: { buffer: arOut } },
		],
	});
	const bgAr4 = device.createBindGroup({
		layout: pipes.attnRes.getBindGroupLayout(0),
		entries: [
			{ binding: 0, resource: { buffer: pAr4 } },
			{ binding: 1, resource: { buffer: arStates } },
			{ binding: 2, resource: { buffer: arQuery } },
			{ binding: 3, resource: { buffer: arNormW } },
			{ binding: 4, resource: { buffer: arOut } },
		],
	});

	const runAttnProj = (cpass: GPUComputePassEncoder) => {
		const wQkv = bf16MatvecWorkgroups(QKV_FUSED_ROWS);
		const wWo = bf16MatvecWorkgroups(H);
		for (let v = 0; v < VISITS; v++) {
			cpass.setPipeline(pipes.matvec);
			cpass.setBindGroup(0, qkvBgs[v]!);
			cpass.dispatchWorkgroups(wQkv);
			cpass.setPipeline(pipes.matvecAdd);
			cpass.setBindGroup(0, woBgs[v]!);
			cpass.dispatchWorkgroups(wWo);
		}
	};
	const runLmHead = (cpass: GPUComputePassEncoder) => {
		cpass.setPipeline(pipes.matvecSoftcap);
		cpass.setBindGroup(0, lmBg);
		cpass.dispatchWorkgroups(bf16MatvecWorkgroups(VOCAB_UNPADDED));
	};
	const runSconvAll = (cpass: GPUComputePassEncoder) => {
		// 48 visits: attn_sconv + mlp_sconv (2304), plus 40 sliding k/v_sconv (1024) + 8 global dynamic k/v_sconv (1024)
		for (let i = 0; i < 96; i++) {
			cpass.setPipeline(pipes.staticSconv);
			cpass.setBindGroup(0, bgConv2304);
			cpass.dispatchWorkgroups(Math.ceil(H / 64));
		}
		for (let i = 0; i < 80; i++) {
			cpass.setPipeline(pipes.staticSconv);
			cpass.setBindGroup(0, bgConv1024);
			cpass.dispatchWorkgroups(Math.ceil(KV_DIM / 64));
		}
		for (let i = 0; i < 16; i++) {
			cpass.setPipeline(pipes.matvec);
			cpass.setBindGroup(0, bgDynProj);
			cpass.dispatchWorkgroups(bf16MatvecWorkgroups(32));
			cpass.setPipeline(pipes.dynamicSconv);
			cpass.setBindGroup(0, bgDynConv);
			cpass.dispatchWorkgroups(Math.ceil(KV_DIM / 64));
		}
	};
	const runAttnResAll = (cpass: GPUComputePassEncoder) => {
		// 48 visits x 2 (pre-attn + pre-mlp) + 24 looped 4-message retrievals
		cpass.setPipeline(pipes.attnRes);
		for (let i = 0; i < 96; i++) {
			cpass.setBindGroup(0, bgAr1);
			cpass.dispatchWorkgroups(1);
		}
		for (let i = 0; i < 24; i++) {
			cpass.setBindGroup(0, bgAr4);
			cpass.dispatchWorkgroups(4);
		}
	};

	const benchSpec: { name: string; fn: (p: GPUComputePassEncoder) => void; dispatches: number; activeMB: number; outputs: [GPUBuffer, number][] }[] = [
		{ name: "48-visit BF16 Attn Projections (QKV+Gate+R+Sink+Wo)", fn: runAttnProj, dispatches: 96, activeMB: (VISITS * (seedQkvBytes + seedWoBytes)) / 1e6, outputs: [[yQkv, QKV_FUSED_ROWS], [yWo, H]] },
		{ name: "BF16 lm_head [200,058 x 2,304] + softcap=30", fn: runLmHead, dispatches: 1, activeMB: lmBytes / 1e6, outputs: [[yLm, VOCAB_UNPADDED]] },
		{ name: "48-visit Static (176) + Global Dynamic (16) SConv", fn: runSconvAll, dispatches: 208, activeMB: (96 * H * 20 + 80 * KV_DIM * 20 + 16 * (32 * H * 2 + KV_DIM * 24)) / 1e6, outputs: [[out2304, H], [out1024, KV_DIM]] },
		{ name: "48-visit Block AttnRes (96 x Q1 + 24 x Q4, S=8)", fn: runAttnResAll, dispatches: 120, activeMB: ((96 + 24) * 8 * H * 4) / 1e6, outputs: [[arOut, 4 * H]] },
	];

	// Warmup
	for (let w = 0; w < 2; w++) {
		for (const s of benchSpec) await timePass(device, timestamps, s.fn);
	}

	const times: number[][] = benchSpec.map(() => []);
	for (let r = 0; r < 9; r++) {
		for (let i = 0; i < benchSpec.length; i++) {
			times[i]!.push(await timePass(device, timestamps, benchSpec[i]!.fn));
		}
	}

	const rows: BenchRow[] = [];
	for (let i = 0; i < benchSpec.length; i++) {
		const s = benchSpec[i]!;
		const med = median(times[i]!);
		const mn = Math.min(...times[i]!);
		let finiteNonZero = true;
		for (const [buffer, count] of s.outputs) {
			if (!checkFiniteNonZero(await readBackF32(device, buffer, count))) finiteNonZero = false;
		}
		rows.push({
			name: s.name,
			dispatches: s.dispatches,
			activeMB: s.activeMB,
			medianMs: med,
			minMs: mn,
			bwGBs: s.activeMB / med,
			finiteNonZero,
			validatedValues: s.outputs.reduce((total, [, count]) => total + count, 0),
		});
	}

	const totalMs = rows.reduce((a, b) => a + b.medianMs, 0);

	for (const b of [
		...qkvBufs, ...woBufs, lmBuf, xH, xQ, yQkv, yWo, yLm, pQkv, pWo, pLm,
		sconvW2304, sconvW1024, dynStaticW, dynWeightProj, dynWScratch, state2304, state1024,
		xKV, out2304, out1024, pConv2304, pConv1024, pDynProj, arStates, arQuery, arNormW, arOut, pAr1, pAr4,
	]) {
		b.destroy();
	}

	return { rows, totalMs };
}

function renderReport(report: Report) {
	const root = document.getElementById("app")!;
	root.textContent = "";

	const header = document.createElement("div");
	header.style.cssText = "display:flex;flex-wrap:wrap;justify-content:space-between;align-items:baseline;gap:8px;margin-bottom:10px;border-bottom:1px solid #30363d;padding-bottom:8px;";
	const h1 = document.createElement("h1");
	h1.textContent = "Inkling 2 Mini Native BF16 Dense, Dynamic SConv & Block AttnRes (WebGPU)";
	h1.style.cssText = "margin:0;font-size:17px;color:#f0f6fc;";
	const badge = document.createElement("span");
	const allOk = report.checksPassed === report.checksTotal && report.gpuErrors.length === 0 && report.bench.every((r) => r.finiteNonZero);
	badge.textContent = allOk ? `PASS ${report.checksPassed}/${report.checksTotal} • 0 GPU errs` : `FAIL ${report.checksPassed}/${report.checksTotal}`;
	badge.style.cssText = `padding:3px 10px;border-radius:12px;font-size:12px;font-weight:700;background:${allOk ? "#1f6f3b" : "#9e2a2b"};color:#fff;`;
	header.append(h1, badge);
	root.append(header);
	if (report.gpuErrors.length) {
		const error = document.createElement("pre");
		error.textContent = report.gpuErrors.join("\n");
		error.style.cssText = "white-space:pre-wrap;overflow-wrap:anywhere;color:#ff7b72;";
		root.append(error);
	}

	const meta = document.createElement("div");
	meta.textContent = `Adapter: ${report.adapter} | subgroups=${report.subgroups} | timestamps=${report.timestamps} | worst max|gpu-ref|=${report.worstErr.toExponential(2)} | total non-MoE BF16+sconv+attnres=${report.totalDensePlusLmHeadMs.toFixed(2)} ms`;
	meta.style.cssText = "font-size:11.5px;color:#8b949e;margin-bottom:12px;";
	root.append(meta);

	const bh = document.createElement("h2");
	bh.textContent = "Real-Shape 48-Visit Zero-Conversion BF16 Dense + SConv + AttnRes Timing (24 Distinct Physical Layers)";
	bh.style.cssText = "font-size:13.5px;color:#79c0ff;margin:6px 0 6px;";
	root.append(bh);

	const tableWrap = document.createElement("div");
	tableWrap.style.cssText = "overflow-x:auto;margin-bottom:12px;";
	const table = document.createElement("table");
	table.style.cssText = "width:100%;border-collapse:collapse;font-size:12px;";
	const cols = ["Workload", "Dispatches", "Logical MB", "Median (ms)", "Min (ms)", "Logical GB/s", "Full outputs"];
	const thead = document.createElement("tr");
	for (const c of cols) {
		const th = document.createElement("th");
		th.textContent = c;
		th.style.cssText = "text-align:right;padding:5px 7px;border-bottom:1px solid #30363d;color:#8b949e;";
		if (c === "Workload") th.style.textAlign = "left";
		thead.append(th);
	}
	table.append(thead);
	for (const r of report.bench) {
		const tr = document.createElement("tr");
		const vals = [r.name, String(r.dispatches), r.activeMB.toFixed(1), r.medianMs.toFixed(3), r.minMs.toFixed(3), r.bwGBs.toFixed(1), `${r.finiteNonZero ? "PASS" : "FAIL"} (${r.validatedValues} values)`];
		vals.forEach((v, idx) => {
			const td = document.createElement("td");
			td.textContent = v;
			td.style.cssText = "text-align:right;padding:5px 7px;border-bottom:1px solid #21262d;";
			if (idx === 0) td.style.cssText += "text-align:left;color:#f0f6fc;";
			if (idx === 3 || idx === 5) td.style.color = "#56d364";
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
		device.pushErrorScope("validation");
		status.textContent = "Running BF16 dense, sconv, and attnres correctness suite...";
		const pipes = createBf16DensePipelines(device, true);
		const checks: CheckRow[] = [];

		checks.push(await runMatvecCheck(device, "bf16-matvec-qkv-sg", QKV_FUSED_ROWS, H, "none", true, 101));
		checks.push(await runMatvecCheck(device, "bf16-matvec-qkv-wg", 256, H, "none", false, 102));
		checks.push(await runMatvecCheck(device, "bf16-matvec-wo-add-sg", H, Q_DIM, "add", true, 103));
		checks.push(await runMatvecCheck(device, "bf16-matvec-wo-add-wg", 256, Q_DIM, "add", false, 104));
		checks.push(await runMatvecCheck(device, "bf16-matvec-lmhead-softcap", 2048, H, "softcap", true, 105, true));
		checks.push(await runMatvecCheck(device, "bf16-matvec-sink-nonmult16", 24, H, "none", true, 106));
		checks.push(await runEmbedCheck(device, pipes));
		checks.push(await runStaticSconvCheck(device, pipes));
		checks.push(await runDynamicSconvCheck(device, pipes));
		checks.push(await runAttnResCheck(device, "attnres-q1-raw-sg", 8, 1, false, true, 701));
		checks.push(await runAttnResCheck(device, "attnres-q1-normed-sg", 8, 1, true, true, 702));
		checks.push(await runAttnResCheck(device, "attnres-q4-batched-sg", 9, 4, false, true, 703));
		checks.push(await runAttnResCheck(device, "attnres-q4-batched-wg", 9, 4, true, false, 704));
		checks.push(await runAttnResCheck(device, "attnres-single-state-s1", 1, 1, false, true, 705));

		status.textContent = "Running 48-visit real-shape BF16 dense, sconv, and attnres benchmark...";
		const { rows: bench, totalMs } = await runBenchmarks(device, hasTimestamps);
		const validationError = await device.popErrorScope();
		if (validationError) gpuErrors.push(validationError.message);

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
			totalDensePlusLmHeadMs: totalMs,
			scopeNote: "Scope: synthetic finite BF16 banks at thinkingmachines/Inkling-2-Mini @ fcd43a4 dimensions: 24 separately allocated physical attention banks (1.29 GB) plus tiled lm_head (0.92 GB). This is an isolated component sweep with reused inputs and convolution/residual scratch, without the connected model graph, expert weights, growing KV, token feedback or streaming. Logical bytes include cache/reuse; their ratio to compute time is not measured DRAM bandwidth. Summed component medians do not establish full-model latency, 40 tok/s or quality.",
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

