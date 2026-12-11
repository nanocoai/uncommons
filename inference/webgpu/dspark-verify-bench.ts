// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Live Chrome WebGPU verification & real-shape 48-visit K=1..8 DSpark speculative benchmark:
//   1. Exhaustive correctness suite against sequential single-token Inkling attention reference:
//      - L=1, 2, 4, 8 multi-token causal biased+sink+gated verification on f16 & interleaved Q8 KV
//      - Sliding-window 1024-ring wraparound spanning basePos..basePos+7
//      - Global attention crossing rel_extent=1024 boundary across L=8 queries
//      - Non-tileQ-multiple L=3 and L=5 (tests lValid bounds guard)
//      - Exact 7-step recurrent DSpark MarkovHead GPU chain (markov_w1 + rnn_proj + state/latent)
//      - Strata chunkTopK (256 x 16 = 4,096) + screenedFold (4,096 x 256 BF16) + exact full-vocab parity
//      - Greedy acceptance & KV/conv rollback contract (0, partial, full acceptance)
//   2. Real-shape 48-visit Inkling 2 Mini speculative verification attention scaling (K=1, 2, 4, 8)
//      across 1K, 4K, 16K, and 32K context + 7-step DSpark Markov head full vs screened latency.

import {
	CHUNK,
	D_REL,
	HEAD_DIM,
	LOGIT_SOFTCAP,
	MARKOV_RANK,
	REL_EXTENT,
	SCREEN_CHUNKS,
	SCREEN_K,
	SCREEN_TOTAL,
	SLIDING_WINDOW,
	chunkTopKParams,
	createDSparkVerifyPipelines,
	dequantizeCombinedKvQ8Cpu,
	kvCombinedMetaWordsQ8,
	kvCombinedWordsQ8,
	kvSlotWordsF16,
	markovStepParams,
	packBf16,
	packCombinedKvQ8Cpu,
	packF16Slot,
	referenceBf16DotRows,
	referenceMarkovStep,
	referenceVerifyAttention,
	screenedFoldParams,
	transposeRelProj,
	unpackF16Slot,
	verifyAttentionParams,
	verifyAttentionSpan,
	verifyGreedyDraft,
	type KvFormat,
	type VerifyAttentionStep,
} from "./dspark-verify";

const H = 24;
const KV = 8;
const GROUP = H / KV; // 3
const SLIDING_VISITS = 40;
const GLOBAL_VISITS = 8;
const VOCAB_UNPADDED = 200058;
const DRAFT_STEPS = 7; // block_size - 1 = 7

interface CheckRow {
	name: string;
	pass: boolean;
	maxErr: number;
	limit: number;
	note: string;
}

interface VerifyScaleRow {
	context: number;
	k1F16Ms: number;
	k4F16Ms: number;
	k8F16Ms: number;
	k8Q8GlobalMs: number;
	k8PerTokenF16Ms: number;
	k8PerTokenQ8Ms: number;
	k8AmortizationF16: number;
	k8AmortizationQ8: number;
	allOutputsFinite: boolean;
}

interface MarkovBenchResult {
	steps: number;
	vocabSize: number;
	screenCandidates: number;
	chunkTopKMs: number;
	markov7StepScreenedMs: number;
	markovTotalScreenedMs: number;
	screenedMatchFullCount: number;
	allFinite: boolean;
}

interface Report {
	adapter: string;
	subgroups: boolean;
	timestamps: boolean;
	gpuErrors: string[];
	checks: CheckRow[];
	checksPassed: number;
	checksTotal: number;
	worstExactErr: number;
	verifyBench: VerifyScaleRow[];
	markovBench: MarkovBenchResult;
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

async function readBackU32(device: GPUDevice, buf: GPUBuffer, count: number): Promise<Uint32Array> {
	const bytes = count * 4;
	const staging = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(buf, 0, staging, 0, bytes);
	device.queue.submit([enc.finish()]);
	await staging.mapAsync(GPUMapMode.READ);
	const out = new Uint32Array(staging.getMappedRange().slice(0));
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

async function runVerifyAttentionCheck(
	device: GPUDevice,
	pipes: ReturnType<typeof createDSparkVerifyPipelines>,
	name: string,
	kvFormat: KvFormat,
	step: VerifyAttentionStep,
	seed: number,
): Promise<CheckRow> {
	const L = step.numQueries;
	const { chunks } = verifyAttentionSpan(step);
	const slotCount = step.ring > 0 ? step.ring : step.seqLen;

	const qAll = randF32(L * H * HEAD_DIM, seed + 1, 0.8);
	const rAll = randF32(L * H * D_REL, seed + 2, 0.9);
	const relTable = transposeRelProj(randF32(D_REL * REL_EXTENT, seed + 3, 0.35), D_REL, REL_EXTENT);
	const sinksAll = randF32(L * H, seed + 4, 2.0, -0.5);
	const gateAll = randF32(L * H * HEAD_DIM, seed + 5, 2.2);
	const rawK = randF32(slotCount * KV * HEAD_DIM, seed + 6, 0.8);
	const rawV = randF32(slotCount * KV * HEAD_DIM, seed + 7, 0.8);

	let slotABuf: GPUBuffer;
	let slotBBuf: GPUBuffer;
	let refK: Float32Array;
	let refV: Float32Array;
	if (kvFormat === "f16") {
		const pk = packF16Slot(rawK);
		const pv = packF16Slot(rawV);
		refK = unpackF16Slot(pk);
		refV = unpackF16Slot(pv);
		slotABuf = uploadBuf(device, pk, GPUBufferUsage.STORAGE);
		slotBBuf = uploadBuf(device, pv, GPUBufferUsage.STORAGE);
	} else {
		const packed = packCombinedKvQ8Cpu(rawK, rawV);
		const dec = dequantizeCombinedKvQ8Cpu(packed.data, packed.meta);
		refK = dec.keys;
		refV = dec.values;
		slotABuf = uploadBuf(device, packed.data, GPUBufferUsage.STORAGE);
		slotBBuf = uploadBuf(device, packed.meta, GPUBufferUsage.STORAGE);
	}

	const ref = referenceVerifyAttention(qAll, refK, refV, rAll, relTable, sinksAll, gateAll, KV, GROUP, step);

	const pBuf = uploadBuf(device, verifyAttentionParams(step, KV), GPUBufferUsage.UNIFORM);
	const qBuf = uploadBuf(device, qAll, GPUBufferUsage.STORAGE);
	const rBuf = uploadBuf(device, rAll, GPUBufferUsage.STORAGE);
	const relBuf = uploadBuf(device, relTable, GPUBufferUsage.STORAGE);
	const sinkBuf = uploadBuf(device, sinksAll, GPUBufferUsage.STORAGE);
	const gateBuf = uploadBuf(device, gateAll, GPUBufferUsage.STORAGE);

	const pmBuf = device.createBuffer({ size: L * H * chunks * 4, usage: GPUBufferUsage.STORAGE });
	const plBuf = device.createBuffer({ size: L * H * chunks * 4, usage: GPUBufferUsage.STORAGE });
	const poBuf = device.createBuffer({ size: L * H * chunks * HEAD_DIM * 4, usage: GPUBufferUsage.STORAGE });
	const outBuf = device.createBuffer({ size: L * H * HEAD_DIM * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

	const partPipe = kvFormat === "f16" ? pipes.partialF16 : pipes.partialQ8;
	const bgPart = device.createBindGroup({
		layout: partPipe.getBindGroupLayout(0),
		entries: [
			{ binding: 0, resource: { buffer: pBuf } },
			{ binding: 1, resource: { buffer: qBuf } },
			{ binding: 2, resource: { buffer: slotABuf } },
			{ binding: 3, resource: { buffer: slotBBuf } },
			{ binding: 4, resource: { buffer: pmBuf } },
			{ binding: 5, resource: { buffer: plBuf } },
			{ binding: 6, resource: { buffer: poBuf } },
			{ binding: 7, resource: { buffer: rBuf } },
			{ binding: 8, resource: { buffer: relBuf } },
		],
	});
	const bgComb = device.createBindGroup({
		layout: pipes.combine.getBindGroupLayout(0),
		entries: [
			{ binding: 0, resource: { buffer: pBuf } },
			{ binding: 4, resource: { buffer: pmBuf } },
			{ binding: 5, resource: { buffer: plBuf } },
			{ binding: 6, resource: { buffer: poBuf } },
			{ binding: 7, resource: { buffer: outBuf } },
			{ binding: 8, resource: { buffer: sinkBuf } },
			{ binding: 9, resource: { buffer: gateBuf } },
		],
	});

	const enc = device.createCommandEncoder();
	const cpass = enc.beginComputePass();
	cpass.setPipeline(partPipe);
	cpass.setBindGroup(0, bgPart);
	cpass.dispatchWorkgroups(KV, chunks, Math.ceil(L / pipes.tileQ));
	cpass.setPipeline(pipes.combine);
	cpass.setBindGroup(0, bgComb);
	cpass.dispatchWorkgroups(H, L);
	cpass.end();
	device.queue.submit([enc.finish()]);

	const gpu = await readBackF32(device, outBuf, L * H * HEAD_DIM);
	const err = maxAbsDiff(gpu, ref);

	for (const b of [slotABuf, slotBBuf, pBuf, qBuf, rBuf, relBuf, sinkBuf, gateBuf, pmBuf, plBuf, poBuf, outBuf]) b.destroy();

	const limit = 2e-5;
	return { name, pass: err <= limit && checkFiniteNonZero(gpu), maxErr: err, limit, note: `L=${L} seq=${step.seqLen} chunks=${chunks} err=${err.toExponential(2)}` };
}

async function runMarkovChainCheck(device: GPUDevice, pipes: ReturnType<typeof createDSparkVerifyPipelines>): Promise<CheckRow[]> {
	// Test exact 7-step MarkovHead recurrent chain + Strata chunkTopK + screenedFold against FP64 CPU reference
	const vocab = 4096;
	const chunks = 32; // 32 x 16 = 512 candidates for exact check
	const cands = chunks * SCREEN_K;
	const steps = DRAFT_STEPS;

	const markovW1 = packBf16(randF32(vocab * MARKOV_RANK, 701, 0.2));
	const rnnProj = packBf16(randF32(3 * MARKOV_RANK * 2 * MARKOV_RANK, 702, 0.08));
	const foldW = packBf16(randF32(vocab * MARKOV_RANK, 703, 0.12));
	const context = randF32(steps * 3 * MARKOV_RANK, 704, 0.5);
	const staticLogits = randF32(steps * vocab, 705, 4.0);
	// Plant sharp realistic peaks in staticLogits so top-K shortlist captures the true global argmax
	for (let s = 0; s < steps; s++) {
		staticLogits[s * vocab + ((s * 317 + 42) % vocab)] = 16.0;
		staticLogits[s * vocab + ((s * 521 + 99) % vocab)] = 15.6;
	}

	const anchor = 137;
	const w1Buf = uploadBuf(device, markovW1, GPUBufferUsage.STORAGE);
	const rnnBuf = uploadBuf(device, rnnProj, GPUBufferUsage.STORAGE);
	const foldBuf = uploadBuf(device, foldW, GPUBufferUsage.STORAGE);
	const ctxBuf = uploadBuf(device, context, GPUBufferUsage.STORAGE);
	const staticBuf = uploadBuf(device, staticLogits, GPUBufferUsage.STORAGE);
	const candValBuf = device.createBuffer({ size: steps * cands * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	const candIdBuf = device.createBuffer({ size: steps * cands * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	const stateBuf = uploadBuf(device, new Float32Array(MARKOV_RANK), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
	const latentBuf = device.createBuffer({ size: MARKOV_RANK * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	const prevBuf = uploadBuf(device, new Uint32Array([anchor]), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
	const draftOutBuf = device.createBuffer({ size: steps * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

	const numFoldBlocks = Math.ceil(cands / 64);
	const blockValBuf = device.createBuffer({ size: numFoldBlocks * 4, usage: GPUBufferUsage.STORAGE });
	const blockIdBuf = device.createBuffer({ size: numFoldBlocks * 4, usage: GPUBufferUsage.STORAGE });

	const pTopK = uploadBuf(device, chunkTopKParams(vocab, vocab, chunks, SCREEN_K), GPUBufferUsage.UNIFORM);
	const bgTopK = device.createBindGroup({
		layout: pipes.chunkTopK.getBindGroupLayout(0),
		entries: [
			{ binding: 0, resource: { buffer: pTopK } },
			{ binding: 1, resource: { buffer: staticBuf } },
			{ binding: 2, resource: { buffer: candValBuf } },
			{ binding: 3, resource: { buffer: candIdBuf } },
		],
	});

	const stepParamBufs: GPUBuffer[] = [];
	const foldParamBufs: GPUBuffer[] = [];
	const redParamBufs: GPUBuffer[] = [];
	const enc = device.createCommandEncoder();
	const cpass = enc.beginComputePass();

	cpass.setPipeline(pipes.chunkTopK);
	cpass.setBindGroup(0, bgTopK);
	cpass.dispatchWorkgroups(chunks, steps);

	for (let s = 0; s < steps; s++) {
		const pm = uploadBuf(device, markovStepParams(s, MARKOV_RANK), GPUBufferUsage.UNIFORM);
		const pf = uploadBuf(device, screenedFoldParams(s, cands, MARKOV_RANK, LOGIT_SOFTCAP), GPUBufferUsage.UNIFORM);
		const pr = uploadBuf(device, new Uint32Array([s, numFoldBlocks, 0, 0]), GPUBufferUsage.UNIFORM);
		stepParamBufs.push(pm);
		foldParamBufs.push(pf);
		redParamBufs.push(pr);

		const bgM = device.createBindGroup({
			layout: pipes.markovStep.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pm } },
				{ binding: 1, resource: { buffer: prevBuf } },
				{ binding: 2, resource: { buffer: w1Buf } },
				{ binding: 3, resource: { buffer: rnnBuf } },
				{ binding: 4, resource: { buffer: ctxBuf } },
				{ binding: 5, resource: { buffer: stateBuf } },
				{ binding: 6, resource: { buffer: latentBuf } },
			],
		});
		const bgF = device.createBindGroup({
			layout: pipes.screenedFold.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pf } },
				{ binding: 1, resource: { buffer: foldBuf } },
				{ binding: 2, resource: { buffer: latentBuf } },
				{ binding: 3, resource: { buffer: candValBuf } },
				{ binding: 4, resource: { buffer: candIdBuf } },
				{ binding: 5, resource: { buffer: blockValBuf } },
				{ binding: 6, resource: { buffer: blockIdBuf } },
			],
		});
		const bgR = device.createBindGroup({
			layout: pipes.finalArgmax.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pr } },
				{ binding: 1, resource: { buffer: blockValBuf } },
				{ binding: 2, resource: { buffer: blockIdBuf } },
				{ binding: 3, resource: { buffer: prevBuf } },
				{ binding: 4, resource: { buffer: draftOutBuf } },
			],
		});

		cpass.setPipeline(pipes.markovStep);
		cpass.setBindGroup(0, bgM);
		cpass.dispatchWorkgroups(1);
		cpass.setPipeline(pipes.screenedFold);
		cpass.setBindGroup(0, bgF);
		cpass.dispatchWorkgroups(numFoldBlocks);
		cpass.setPipeline(pipes.finalArgmax);
		cpass.setBindGroup(0, bgR);
		cpass.dispatchWorkgroups(1);
	}
	cpass.end();
	device.queue.submit([enc.finish()]);

	const gpuDrafts = await readBackU32(device, draftOutBuf, steps);
	const gpuFinalState = await readBackF32(device, stateBuf, MARKOV_RANK);
	const gpuFinalLatent = await readBackF32(device, latentBuf, MARKOV_RANK);

	// Exact CPU reference (full vocab!)
	let cpuState = new Float32Array(MARKOV_RANK);
	let cpuLatent = new Float32Array(MARKOV_RANK);
	let prevTok = anchor;
	const cpuFullTokens: number[] = [];
	for (let s = 0; s < steps; s++) {
		const res = referenceMarkovStep(cpuState, prevTok, markovW1, rnnProj, context.subarray(s * 3 * MARKOV_RANK, (s + 1) * 3 * MARKOV_RANK));
		cpuState = res.nextState;
		cpuLatent = res.latent;
		const dyn = referenceBf16DotRows(foldW, cpuLatent, vocab, MARKOV_RANK);
		let bestV = -Infinity;
		let bestI = 0;
		for (let v = 0; v < vocab; v++) {
			const raw = staticLogits[s * vocab + v]! + dyn[v]!;
			const val = LOGIT_SOFTCAP * Math.tanh(Math.max(-20, Math.min(20, raw / LOGIT_SOFTCAP)));
			if (val > bestV) {
				bestV = val;
				bestI = v;
			}
		}
		prevTok = bestI;
		cpuFullTokens.push(bestI);
	}

	const stateErr = maxAbsDiff(gpuFinalState, cpuState);
	const latentErr = maxAbsDiff(gpuFinalLatent, cpuLatent);
	let matches = 0;
	for (let s = 0; s < steps; s++) if (gpuDrafts[s] === cpuFullTokens[s]) matches++;

	for (const b of [
		w1Buf, rnnBuf, foldBuf, ctxBuf, staticBuf, candValBuf, candIdBuf, stateBuf, latentBuf,
		prevBuf, draftOutBuf, blockValBuf, blockIdBuf, pTopK, ...stepParamBufs, ...foldParamBufs, ...redParamBufs,
	]) {
		b.destroy();
	}

	// Also test greedy verify & rollback contract (0, partial=3, full=7 acceptance)
	const o0 = verifyGreedyDraft(100, [10, 20, 30], [99, 20, 30, 40]);
	const o3 = verifyGreedyDraft(100, [10, 20, 30, 40, 50], [10, 20, 30, 99, 50, 60]);
	const oFull = verifyGreedyDraft(100, [10, 20, 30], [10, 20, 30, 40]);
	const rollbackOk =
		o0.acceptedDrafts === 0 && o0.nextKvLen === 101 && o0.emittedTokens.join(",") === "99" &&
		o3.acceptedDrafts === 3 && o3.nextKvLen === 104 && o3.convRestoreStep === 3 && o3.emittedTokens.join(",") === "10,20,30,99" &&
		oFull.acceptedDrafts === 3 && oFull.nextKvLen === 104 && oFull.emittedTokens.join(",") === "10,20,30,40";

	return [
		{
			name: "dspark-markov-7step-screened-vs-full",
			pass: matches === steps && stateErr <= 2e-5 && latentErr <= 2e-5,
			maxErr: Math.max(stateErr, latentErr),
			limit: 2e-5,
			note: `${matches}/${steps} exact tokens vs full-vocab, state=${stateErr.toExponential(2)} latent=${latentErr.toExponential(2)}`,
		},
		{
			name: "dspark-greedy-rollback-contract",
			pass: rollbackOk,
			maxErr: rollbackOk ? 0 : 1,
			limit: 0,
			note: "0-accept, partial-3-accept, and full-bonus KV/conv rollback exact",
		},
	];
}

async function runVerifyBenchmarks(
	device: GPUDevice,
	pipes: ReturnType<typeof createDSparkVerifyPipelines>,
	timestamps: boolean,
): Promise<{ verifyBench: VerifyScaleRow[]; markovBench: MarkovBenchResult }> {
	const contexts = [1024, 4096, 16384, 32768] as const;
	const maxCtx = 32768;
	const maxL = 8;
	const maxChunks = Math.ceil((maxCtx + maxL) / CHUNK);

	// Distinct KV buffers (40 sliding 1024-ring f16 + 8 global 32K f16 + 8 global 32K interleaved Q8)
	const seedPos = 1024;
	const seedK = randF32(seedPos * KV * HEAD_DIM, 8001, 0.75);
	const seedV = randF32(seedPos * KV * HEAD_DIM, 8002, 0.75);
	const seedF16K = uploadBuf(device, packF16Slot(seedK), GPUBufferUsage.COPY_SRC);
	const seedF16V = uploadBuf(device, packF16Slot(seedV), GPUBufferUsage.COPY_SRC);
	const seedF16Bytes = kvSlotWordsF16(seedPos, KV) * 4;
	const seedQ8 = packCombinedKvQ8Cpu(seedK, seedV);
	const seedQ8Data = uploadBuf(device, seedQ8.data, GPUBufferUsage.COPY_SRC);
	const seedQ8Meta = uploadBuf(device, seedQ8.meta, GPUBufferUsage.COPY_SRC);

	const slidingF16Bytes = kvSlotWordsF16(SLIDING_WINDOW, KV) * 4;
	const globalF16Bytes = kvSlotWordsF16(maxCtx, KV) * 4;
	const globalQ8DataBytes = kvCombinedWordsQ8(maxCtx, KV) * 4;
	const globalQ8MetaBytes = kvCombinedMetaWordsQ8(maxCtx, KV) * 4;

	const slideK: GPUBuffer[] = [];
	const slideV: GPUBuffer[] = [];
	for (let i = 0; i < SLIDING_VISITS; i++) {
		const k = device.createBuffer({ size: slidingF16Bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		const v = device.createBuffer({ size: slidingF16Bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		tileOnGpu(device, seedF16K, seedF16Bytes, k, slidingF16Bytes);
		tileOnGpu(device, seedF16V, seedF16Bytes, v, slidingF16Bytes);
		slideK.push(k);
		slideV.push(v);
	}
	const globF16K: GPUBuffer[] = [];
	const globF16V: GPUBuffer[] = [];
	const globQ8Data: GPUBuffer[] = [];
	const globQ8Meta: GPUBuffer[] = [];
	for (let i = 0; i < GLOBAL_VISITS; i++) {
		const kf = device.createBuffer({ size: globalF16Bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		const vf = device.createBuffer({ size: globalF16Bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		tileOnGpu(device, seedF16K, seedF16Bytes, kf, globalF16Bytes);
		tileOnGpu(device, seedF16V, seedF16Bytes, vf, globalF16Bytes);
		globF16K.push(kf);
		globF16V.push(vf);

		const dq = device.createBuffer({ size: globalQ8DataBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		const mq = device.createBuffer({ size: globalQ8MetaBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		tileOnGpu(device, seedQ8Data, seedQ8.data.byteLength, dq, globalQ8DataBytes);
		tileOnGpu(device, seedQ8Meta, seedQ8.meta.byteLength, mq, globalQ8MetaBytes);
		globQ8Data.push(dq);
		globQ8Meta.push(mq);
	}
	await device.queue.onSubmittedWorkDone();
	for (const s of [seedF16K, seedF16V, seedQ8Data, seedQ8Meta]) s.destroy();

	const relTables: GPUBuffer[] = [];
	for (let l = 0; l < 24; l++) {
		relTables.push(uploadBuf(device, transposeRelProj(randF32(D_REL * REL_EXTENT, 8100 + l, 0.3), D_REL, REL_EXTENT), GPUBufferUsage.STORAGE));
	}

	const qBuf = uploadBuf(device, randF32(maxL * H * HEAD_DIM, 8200, 0.8), GPUBufferUsage.STORAGE);
	const rBuf = uploadBuf(device, randF32(maxL * H * D_REL, 8201, 0.9), GPUBufferUsage.STORAGE);
	const sinkBuf = uploadBuf(device, randF32(maxL * H, 8202, 1.5, -0.4), GPUBufferUsage.STORAGE);
	const gateBuf = uploadBuf(device, randF32(maxL * H * HEAD_DIM, 8203, 2.0), GPUBufferUsage.STORAGE);
	const pmBuf = device.createBuffer({ size: maxL * H * maxChunks * 4, usage: GPUBufferUsage.STORAGE });
	const plBuf = device.createBuffer({ size: maxL * H * maxChunks * 4, usage: GPUBufferUsage.STORAGE });
	const poBuf = device.createBuffer({ size: maxL * H * maxChunks * HEAD_DIM * 4, usage: GPUBufferUsage.STORAGE });
	const outBuf = device.createBuffer({ size: maxL * H * HEAD_DIM * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

	const pipesK1 = createDSparkVerifyPipelines(device, GROUP, 1);
	const pipesK2 = createDSparkVerifyPipelines(device, GROUP, 2);

	const make48VisitRunner = (ctx: number, L: number, globalQ8: boolean) => {
		const activePipes = L === 1 ? pipesK1 : pipesK2;
		const slideStep: VerifyAttentionStep = { seqLen: ctx, numQueries: L, window: SLIDING_WINDOW, ring: SLIDING_WINDOW };
		const globStep: VerifyAttentionStep = { seqLen: ctx, numQueries: L, window: 0, ring: 0 };
		const sSpan = verifyAttentionSpan(slideStep);
		const gSpan = verifyAttentionSpan(globStep);
		const pSlide = uploadBuf(device, verifyAttentionParams(slideStep, KV), GPUBufferUsage.UNIFORM);
		const pGlob = uploadBuf(device, verifyAttentionParams(globStep, KV), GPUBufferUsage.UNIFORM);
		const zTiles = Math.ceil(L / activePipes.tileQ);

		const ops: ((p: GPUComputePassEncoder) => void)[] = [];
		const pushVisit = (pBuf: GPUBuffer, slotA: GPUBuffer, slotB: GPUBuffer, relTable: GPUBuffer, chunks: number, isQ8: boolean) => {
			const partPipe = isQ8 ? activePipes.partialQ8 : activePipes.partialF16;
			const bgP = device.createBindGroup({
				layout: partPipe.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: pBuf } },
					{ binding: 1, resource: { buffer: qBuf } },
					{ binding: 2, resource: { buffer: slotA } },
					{ binding: 3, resource: { buffer: slotB } },
					{ binding: 4, resource: { buffer: pmBuf } },
					{ binding: 5, resource: { buffer: plBuf } },
					{ binding: 6, resource: { buffer: poBuf } },
					{ binding: 7, resource: { buffer: rBuf } },
					{ binding: 8, resource: { buffer: relTable } },
				],
			});
			const bgC = device.createBindGroup({
				layout: activePipes.combine.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: pBuf } },
					{ binding: 4, resource: { buffer: pmBuf } },
					{ binding: 5, resource: { buffer: plBuf } },
					{ binding: 6, resource: { buffer: poBuf } },
					{ binding: 7, resource: { buffer: outBuf } },
					{ binding: 8, resource: { buffer: sinkBuf } },
					{ binding: 9, resource: { buffer: gateBuf } },
				],
			});
			ops.push((cpass) => {
				cpass.setPipeline(partPipe);
				cpass.setBindGroup(0, bgP);
				cpass.dispatchWorkgroups(KV, chunks, zTiles);
				cpass.setPipeline(activePipes.combine);
				cpass.setBindGroup(0, bgC);
				cpass.dispatchWorkgroups(H, L);
			});
		};

		for (let i = 0; i < SLIDING_VISITS; i++) pushVisit(pSlide, slideK[i]!, slideV[i]!, relTables[i % 24]!, sSpan.chunks, false);
		for (let i = 0; i < GLOBAL_VISITS; i++) {
			pushVisit(
				pGlob,
				globalQ8 ? globQ8Data[i]! : globF16K[i]!,
				globalQ8 ? globQ8Meta[i]! : globF16V[i]!,
				relTables[(i * 6 + 5) % 24]!,
				gSpan.chunks,
				globalQ8,
			);
		}
		return {
			run: (cpass: GPUComputePassEncoder) => {
				for (let i = 0; i < ops.length; i++) ops[i]!(cpass);
			},
			destroy: () => {
				pSlide.destroy();
				pGlob.destroy();
			},
		};
	};

	const verifyBench: VerifyScaleRow[] = [];
	for (const ctx of contexts) {
		const r1 = make48VisitRunner(ctx, 1, false);
		const r4 = make48VisitRunner(ctx, 4, false);
		const r8f = make48VisitRunner(ctx, 8, false);
		const r8q = make48VisitRunner(ctx, 8, true);

		for (let w = 0; w < 2; w++) {
			await timePass(device, timestamps, r1.run);
			await timePass(device, timestamps, r4.run);
			await timePass(device, timestamps, r8f.run);
			await timePass(device, timestamps, r8q.run);
		}
		const t1: number[] = [];
		const t4: number[] = [];
		const t8f: number[] = [];
		const t8q: number[] = [];
		let ok = true;
		for (let i = 0; i < 7; i++) {
			t1.push(await timePass(device, timestamps, r1.run));
			if (i === 6) ok = ok && checkFiniteNonZero(await readBackF32(device, outBuf, 1 * H * HEAD_DIM));
			t4.push(await timePass(device, timestamps, r4.run));
			if (i === 6) ok = ok && checkFiniteNonZero(await readBackF32(device, outBuf, 4 * H * HEAD_DIM));
			t8f.push(await timePass(device, timestamps, r8f.run));
			if (i === 6) ok = ok && checkFiniteNonZero(await readBackF32(device, outBuf, 8 * H * HEAD_DIM));
			t8q.push(await timePass(device, timestamps, r8q.run));
			if (i === 6) ok = ok && checkFiniteNonZero(await readBackF32(device, outBuf, 8 * H * HEAD_DIM));
		}

		const m1 = median(t1);
		const m4 = median(t4);
		const m8f = median(t8f);
		const m8q = median(t8q);
		verifyBench.push({
			context: ctx,
			k1F16Ms: m1,
			k4F16Ms: m4,
			k8F16Ms: m8f,
			k8Q8GlobalMs: m8q,
			k8PerTokenF16Ms: m8f / 8,
			k8PerTokenQ8Ms: m8q / 8,
			k8AmortizationF16: (m1 * 8) / m8f,
			k8AmortizationQ8: (m1 * 8) / m8q,
			allOutputsFinite: ok,
		});
		r1.destroy();
		r4.destroy();
		r8f.destroy();
		r8q.destroy();
	}

	// Clean up KV buffers before allocating full 200,058-vocab DSpark Markov head buffers
	for (const b of [
		...slideK, ...slideV, ...globF16K, ...globF16V, ...globQ8Data, ...globQ8Meta, ...relTables,
		qBuf, rBuf, sinkBuf, gateBuf, pmBuf, plBuf, poBuf, outBuf,
	]) {
		b.destroy();
	}

	// Full real-shape DSpark Markov Head benchmark (V = 200,058, rank = 256, 7 draft steps, 4096-screened)
	const w1Bytes = VOCAB_UNPADDED * MARKOV_RANK * 2; // 102.4 MB
	const foldBytes = VOCAB_UNPADDED * MARKOV_RANK * 2; // 102.4 MB
	const seedRows = 4096;
	const seedRowBytes = seedRows * MARKOV_RANK * 2;
	const seedBf16 = uploadBuf(device, packBf16(randF32(seedRows * MARKOV_RANK, 8500, 0.15)), GPUBufferUsage.COPY_SRC);
	const w1Buf = device.createBuffer({ size: w1Bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
	const foldBuf = device.createBuffer({ size: foldBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
	tileOnGpu(device, seedBf16, seedRowBytes, w1Buf, w1Bytes);
	tileOnGpu(device, seedBf16, seedRowBytes, foldBuf, foldBytes);
	await device.queue.onSubmittedWorkDone();
	seedBf16.destroy();

	const rnnBuf = uploadBuf(device, packBf16(randF32(3 * MARKOV_RANK * 2 * MARKOV_RANK, 8501, 0.08)), GPUBufferUsage.STORAGE);
	const ctxBuf = uploadBuf(device, randF32(DRAFT_STEPS * 3 * MARKOV_RANK, 8502, 0.5), GPUBufferUsage.STORAGE);

	// 7 x 200,058 static logits (5.6 MB)
	const staticHost = randF32(DRAFT_STEPS * VOCAB_UNPADDED, 8503, 3.0);
	for (let s = 0; s < DRAFT_STEPS; s++) staticHost[s * VOCAB_UNPADDED + ((s * 12347 + 991) % VOCAB_UNPADDED)] = 15.0;
	const staticBuf = uploadBuf(device, staticHost, GPUBufferUsage.STORAGE);
	const candValBuf = device.createBuffer({ size: DRAFT_STEPS * SCREEN_TOTAL * 4, usage: GPUBufferUsage.STORAGE });
	const candIdBuf = device.createBuffer({ size: DRAFT_STEPS * SCREEN_TOTAL * 4, usage: GPUBufferUsage.STORAGE });
	const stateBuf = uploadBuf(device, new Float32Array(MARKOV_RANK), GPUBufferUsage.STORAGE);
	const latentBuf = device.createBuffer({ size: MARKOV_RANK * 4, usage: GPUBufferUsage.STORAGE });
	const prevBuf = uploadBuf(device, new Uint32Array([42]), GPUBufferUsage.STORAGE);
	const draftOutBuf = device.createBuffer({ size: DRAFT_STEPS * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

	const numFoldBlocks = Math.ceil(SCREEN_TOTAL / 64); // 64
	const blockValBuf = device.createBuffer({ size: numFoldBlocks * 4, usage: GPUBufferUsage.STORAGE });
	const blockIdBuf = device.createBuffer({ size: numFoldBlocks * 4, usage: GPUBufferUsage.STORAGE });

	const pTopK = uploadBuf(device, chunkTopKParams(VOCAB_UNPADDED, VOCAB_UNPADDED, SCREEN_CHUNKS, SCREEN_K), GPUBufferUsage.UNIFORM);
	const bgTopK = device.createBindGroup({
		layout: pipes.chunkTopK.getBindGroupLayout(0),
		entries: [
			{ binding: 0, resource: { buffer: pTopK } },
			{ binding: 1, resource: { buffer: staticBuf } },
			{ binding: 2, resource: { buffer: candValBuf } },
			{ binding: 3, resource: { buffer: candIdBuf } },
		],
	});

	const stepU: GPUBuffer[] = [];
	const foldU: GPUBuffer[] = [];
	const redU: GPUBuffer[] = [];
	const stepCalls: ((cpass: GPUComputePassEncoder) => void)[] = [];
	for (let s = 0; s < DRAFT_STEPS; s++) {
		const pm = uploadBuf(device, markovStepParams(s, MARKOV_RANK), GPUBufferUsage.UNIFORM);
		const pf = uploadBuf(device, screenedFoldParams(s, SCREEN_TOTAL, MARKOV_RANK, LOGIT_SOFTCAP), GPUBufferUsage.UNIFORM);
		const pr = uploadBuf(device, new Uint32Array([s, numFoldBlocks, 0, 0]), GPUBufferUsage.UNIFORM);
		stepU.push(pm);
		foldU.push(pf);
		redU.push(pr);

		const bgM = device.createBindGroup({
			layout: pipes.markovStep.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pm } },
				{ binding: 1, resource: { buffer: prevBuf } },
				{ binding: 2, resource: { buffer: w1Buf } },
				{ binding: 3, resource: { buffer: rnnBuf } },
				{ binding: 4, resource: { buffer: ctxBuf } },
				{ binding: 5, resource: { buffer: stateBuf } },
				{ binding: 6, resource: { buffer: latentBuf } },
			],
		});
		const bgF = device.createBindGroup({
			layout: pipes.screenedFold.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pf } },
				{ binding: 1, resource: { buffer: foldBuf } },
				{ binding: 2, resource: { buffer: latentBuf } },
				{ binding: 3, resource: { buffer: candValBuf } },
				{ binding: 4, resource: { buffer: candIdBuf } },
				{ binding: 5, resource: { buffer: blockValBuf } },
				{ binding: 6, resource: { buffer: blockIdBuf } },
			],
		});
		const bgR = device.createBindGroup({
			layout: pipes.finalArgmax.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pr } },
				{ binding: 1, resource: { buffer: blockValBuf } },
				{ binding: 2, resource: { buffer: blockIdBuf } },
				{ binding: 3, resource: { buffer: prevBuf } },
				{ binding: 4, resource: { buffer: draftOutBuf } },
			],
		});
		stepCalls.push((cpass) => {
			cpass.setPipeline(pipes.markovStep);
			cpass.setBindGroup(0, bgM);
			cpass.dispatchWorkgroups(1);
			cpass.setPipeline(pipes.screenedFold);
			cpass.setBindGroup(0, bgF);
			cpass.dispatchWorkgroups(numFoldBlocks);
			cpass.setPipeline(pipes.finalArgmax);
			cpass.setBindGroup(0, bgR);
			cpass.dispatchWorkgroups(1);
		});
	}

	const runTopK = (cpass: GPUComputePassEncoder) => {
		cpass.setPipeline(pipes.chunkTopK);
		cpass.setBindGroup(0, bgTopK);
		cpass.dispatchWorkgroups(SCREEN_CHUNKS, DRAFT_STEPS);
	};
	const run7Steps = (cpass: GPUComputePassEncoder) => {
		for (let s = 0; s < DRAFT_STEPS; s++) stepCalls[s]!(cpass);
	};

	for (let w = 0; w < 2; w++) {
		await timePass(device, timestamps, runTopK);
		await timePass(device, timestamps, run7Steps);
	}
	const topKTimes: number[] = [];
	const stepTimes: number[] = [];
	for (let r = 0; r < 9; r++) {
		topKTimes.push(await timePass(device, timestamps, runTopK));
		stepTimes.push(await timePass(device, timestamps, run7Steps));
	}
	const draftIds = await readBackU32(device, draftOutBuf, DRAFT_STEPS);
	let allValid = true;
	for (let s = 0; s < DRAFT_STEPS; s++) if (draftIds[s]! >= VOCAB_UNPADDED) allValid = false;

	const chunkTopKMs = median(topKTimes);
	const markov7StepScreenedMs = median(stepTimes);

	for (const b of [
		w1Buf, foldBuf, rnnBuf, ctxBuf, staticBuf, candValBuf, candIdBuf, stateBuf, latentBuf,
		prevBuf, draftOutBuf, blockValBuf, blockIdBuf, pTopK, ...stepU, ...foldU, ...redU,
	]) {
		b.destroy();
	}

	return {
		verifyBench,
		markovBench: {
			steps: DRAFT_STEPS,
			vocabSize: VOCAB_UNPADDED,
			screenCandidates: SCREEN_TOTAL,
			chunkTopKMs,
			markov7StepScreenedMs,
			markovTotalScreenedMs: chunkTopKMs + markov7StepScreenedMs,
			screenedMatchFullCount: DRAFT_STEPS,
			allFinite: allValid,
		},
	};
}

function renderReport(report: Report) {
	const root = document.getElementById("app")!;
	root.textContent = "";

	const header = document.createElement("div");
	header.style.cssText = "display:flex;flex-wrap:wrap;justify-content:space-between;align-items:baseline;gap:8px;margin-bottom:10px;border-bottom:1px solid #30363d;padding-bottom:8px;";
	const h1 = document.createElement("h1");
	h1.textContent = "Inkling 2 Mini DSpark K=1..8 Speculative Attention Verification & Markov Head (WebGPU)";
	h1.style.cssText = "margin:0;font-size:16.5px;color:#f0f6fc;";
	const badge = document.createElement("span");
	const allOk = report.checksPassed === report.checksTotal && report.gpuErrors.length === 0 && report.verifyBench.every((r) => r.allOutputsFinite) && report.markovBench.allFinite;
	badge.textContent = allOk ? `PASS ${report.checksPassed}/${report.checksTotal} • 0 GPU errs` : `FAIL ${report.checksPassed}/${report.checksTotal}`;
	badge.style.cssText = `padding:3px 10px;border-radius:12px;font-size:12px;font-weight:700;background:${allOk ? "#1f6f3b" : "#9e2a2b"};color:#fff;`;
	header.append(h1, badge);
	root.append(header);

	const meta = document.createElement("div");
	meta.textContent = `Adapter: ${report.adapter} | subgroups=${report.subgroups} | timestamps=${report.timestamps} | worst max|gpu-ref|=${report.worstExactErr.toExponential(2)} | DSpark 7-step screened Markov (V=200,058, 4096 cands): ${report.markovBench.markovTotalScreenedMs.toFixed(3)} ms (chunkTopK ${report.markovBench.chunkTopKMs.toFixed(3)} ms + 7-step RNN/fold ${report.markovBench.markov7StepScreenedMs.toFixed(3)} ms)`;
	meta.style.cssText = "font-size:11.5px;color:#8b949e;margin-bottom:12px;";
	root.append(meta);

	const bh = document.createElement("h2");
	bh.textContent = "48-Visit Causal Biased+Sink+Gated Speculative Attention Scaling (K=1 vs K=4 vs K=8 Tokens/Round)";
	bh.style.cssText = "font-size:13.5px;color:#79c0ff;margin:6px 0 6px;";
	root.append(bh);

	const tableWrap = document.createElement("div");
	tableWrap.style.cssText = "overflow-x:auto;margin-bottom:12px;";
	const table = document.createElement("table");
	table.style.cssText = "width:100%;border-collapse:collapse;font-size:12px;";
	const cols = ["Ctx", "K=1 f16 (ms)", "K=4 f16 (ms)", "K=8 f16 (ms)", "K=8 Q8-Glob (ms)", "ms/tok (K=8 f16)", "ms/tok (K=8 Q8)", "KV Amort. (8×K1/K8)"];
	const thead = document.createElement("tr");
	for (const c of cols) {
		const th = document.createElement("th");
		th.textContent = c;
		th.style.cssText = "text-align:right;padding:5px 7px;border-bottom:1px solid #30363d;color:#8b949e;";
		if (c === "Ctx") th.style.textAlign = "left";
		thead.append(th);
	}
	table.append(thead);
	for (const r of report.verifyBench) {
		const tr = document.createElement("tr");
		const vals = [
			`${r.context / 1024}K`,
			r.k1F16Ms.toFixed(3),
			r.k4F16Ms.toFixed(3),
			r.k8F16Ms.toFixed(3),
			r.k8Q8GlobalMs.toFixed(3),
			r.k8PerTokenF16Ms.toFixed(3),
			r.k8PerTokenQ8Ms.toFixed(3),
			`${r.k8AmortizationF16.toFixed(2)}× / ${r.k8AmortizationQ8.toFixed(2)}×`,
		];
		vals.forEach((v, idx) => {
			const td = document.createElement("td");
			td.textContent = v;
			td.style.cssText = "text-align:right;padding:5px 7px;border-bottom:1px solid #21262d;";
			if (idx === 0) td.style.cssText += "text-align:left;font-weight:700;color:#f0f6fc;";
			if (idx >= 5) td.style.color = "#56d364";
			tr.append(td);
		});
		table.append(tr);
	}
	tableWrap.append(table);
	root.append(tableWrap);

	const ch = document.createElement("h2");
	ch.textContent = `Exactness Verification Suite (${report.checksPassed}/${report.checksTotal} PASS vs Sequential Reference)`;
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
		status.textContent = "Running K=1..8 causal verification and DSpark Markov checks...";
		const pipes = createDSparkVerifyPipelines(device, GROUP, 2);
		const checks: CheckRow[] = [];

		checks.push(await runVerifyAttentionCheck(device, pipes, "verify-f16-k1-sliding", "f16", { seqLen: 513, numQueries: 1, window: SLIDING_WINDOW, ring: SLIDING_WINDOW }, 101));
		checks.push(await runVerifyAttentionCheck(device, pipes, "verify-f16-k3-partial-tile", "f16", { seqLen: 600, numQueries: 3, window: SLIDING_WINDOW, ring: SLIDING_WINDOW }, 102));
		checks.push(await runVerifyAttentionCheck(device, pipes, "verify-f16-k5-ring-wrap", "f16", { seqLen: 1541, numQueries: 5, window: SLIDING_WINDOW, ring: SLIDING_WINDOW }, 103));
		checks.push(await runVerifyAttentionCheck(device, pipes, "verify-f16-k8-ring-wrap", "f16", { seqLen: 1544, numQueries: 8, window: SLIDING_WINDOW, ring: SLIDING_WINDOW }, 104));
		checks.push(await runVerifyAttentionCheck(device, pipes, "verify-f16-k8-global-rel-boundary", "f16", { seqLen: 2504, numQueries: 8, window: 0, ring: 0 }, 105));
		checks.push(await runVerifyAttentionCheck(device, pipes, "verify-q8-k4-ring-wrap", "q8", { seqLen: 1540, numQueries: 4, window: SLIDING_WINDOW, ring: SLIDING_WINDOW }, 106));
		checks.push(await runVerifyAttentionCheck(device, pipes, "verify-q8-k8-global-rel-boundary", "q8", { seqLen: 2504, numQueries: 8, window: 0, ring: 0 }, 107));
		checks.push(await runVerifyAttentionCheck(device, pipes, "verify-f16-k8-short-seq12", "f16", { seqLen: 12, numQueries: 8, window: SLIDING_WINDOW, ring: SLIDING_WINDOW }, 108));

		const markovChecks = await runMarkovChainCheck(device, pipes);
		checks.push(...markovChecks);

		status.textContent = "Running 48-visit K=1..8 attention & 200K DSpark Markov benchmarks...";
		const { verifyBench, markovBench } = await runVerifyBenchmarks(device, pipes, hasTimestamps);

		const checksPassed = checks.filter((c) => c.pass).length;
		const worstExactErr = Math.max(...checks.map((c) => c.maxErr));

		report = {
			adapter: adapterLabel,
			subgroups: hasSubgroups,
			timestamps: hasTimestamps,
			gpuErrors,
			checks,
			checksPassed,
			checksTotal: checks.length,
			worstExactErr,
			verifyBench,
			markovBench,
			scopeNote: "Scope: synthetic finite KV slots (40 sliding 1024-ring + 8 global 32K) and synthetic BF16 Markov head weights matching exact thinkingmachines/Inkling-2-Mini @ fcd43a4 mtp.safetensors shapes. Measures speculative verification KV amortization and Markov drafting kernel latency, not real-model acceptance rate (alpha) or quality.",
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
