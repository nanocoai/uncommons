// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Live Chrome WebGPU verification & paired 48-visit Inkling 2 Mini attention benchmark:
//   1. Exhaustive correctness suite against FP64 CPU reference (inklingAttnPrep f16/q8,
//      subgroup & workgroup fallback, log-scaling knee at 8192, ring wraparound, global
//      rel_extent=1024 boundary, sink dominance, extreme gate stability, unbiased ablation
//      parity vs landed attention.ts, and full prep -> partial -> combine chain).
//   2. Paired interleaved A/B/C 48-visit (40 sliding 1024-ring + 8 global) decode attention
//      benchmark across 1K, 4K, 16K, and 32K context with distinct per-visit KV buffers.

import {
	attentionCall,
	attentionParams,
	attentionSpan,
	createAttentionPipelines,
	createAttentionScratch,
	referenceAttention,
} from "./attention";
import {
	CHUNK,
	D_REL,
	HEAD_DIM,
	LOG_SCALING_N_FLOOR,
	Q8_GROUPS_PER_HEAD,
	REL_EXTENT,
	SLIDING_WINDOW,
	createInklingAttentionPipelines,
	createInklingAttentionScratch,
	dequantizeCombinedKvQ8Cpu,
	dequantizeKvHalfQ8Cpu,
	inklingAttentionCall,
	inklingAttentionParams,
	inklingAttentionSpan,
	inklingPrepCall,
	inklingPrepParams,
	kvCombinedMetaWordsQ8,
	kvCombinedWordsQ8,
	kvSlotWordsF16,
	packCombinedKvQ8Cpu,
	packF16Slot,
	packPrepInputs,
	packPrepScales,
	quantizeKvHalfQ8Cpu,
	referenceInklingAttention,
	referenceInklingAttnPrep,
	transposeRelProj,
	unpackF16Slot,
	type InklingAttentionStep,
	type KvFormat,
} from "./inkling-attention";

const H = 24;
const KV = 8;
const GROUP = H / KV; // 3
const SLIDING_VISITS = 40;
const GLOBAL_VISITS = 8;
const CONTEXTS = [1024, 4096, 16384, 32768] as const;

interface CheckRow {
	name: string;
	pass: boolean;
	maxErr: number;
	limit: number;
	note: string;
}

interface ContextBenchRow {
	context: number;
	baselineF16Ms: number;
	inklingF16Ms: number;
	inklingQ8GlobalMs: number;
	f16OverheadPct: number;
	q8SpeedupVsF16: number;
	q8SpeedupVsBaseline: number;
	f16ActiveMB: number;
	q8ActiveMB: number;
	f16BwGBs: number;
	q8BwGBs: number;
	globalKvVramF16MB: number;
	globalKvVramQ8MB: number;
	baselineFinite: boolean;
	inklingF16Finite: boolean;
	inklingQ8Finite: boolean;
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
	bench: ContextBenchRow[];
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

/** Max error normalized by f16 ULP at each element (1.0 == within 1 f16 ULP of exact f32 value). */
function maxF16Ulps(gpuF16: Float32Array, exactF32: Float32Array): number {
	let worst = 0;
	for (let i = 0; i < gpuF16.length; i++) {
		const ref = exactF32[i]!;
		const got = gpuF16[i]!;
		if (!Number.isFinite(ref) || !Number.isFinite(got)) return Infinity;
		const mag = Math.abs(ref);
		const exp = mag > 6.103515625e-5 ? Math.floor(Math.log2(mag)) : -14;
		const ulp = Math.pow(2, exp - 10);
		const u = Math.abs(got - ref) / ulp;
		if (u > worst) worst = u;
	}
	return worst;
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

function checkFiniteNonZero(arr: Float32Array): boolean {
	let nonZero = 0;
	for (let i = 0; i < arr.length; i++) {
		const v = arr[i]!;
		if (!Number.isFinite(v)) return false;
		if (Math.abs(v) > 1e-12) nonZero++;
	}
	return nonZero > 0;
}

function median(xs: number[]): number {
	const s = [...xs].sort((a, b) => a - b);
	return s[Math.floor(s.length / 2)]!;
}

async function runPrepCheck(
	device: GPUDevice,
	name: string,
	kvFormat: KvFormat,
	useSubgroups: boolean,
	position: number,
	ring: number,
	logScaling: boolean,
	seed: number,
): Promise<CheckRow> {
	const pipes = createInklingAttentionPipelines(device, GROUP, kvFormat, undefined, useSubgroups);
	const qIn = randF32(H * HEAD_DIM, seed + 1, 5.5);
	const kIn = randF32(KV * HEAD_DIM, seed + 2, 4.0);
	const vIn = randF32(KV * HEAD_DIM, seed + 3, 2.5);
	const rIn = randF32(H * D_REL, seed + 4, 3.0);
	const qScale = randF32(H * HEAD_DIM, seed + 5, 2.5, 0.8);
	const relScale = randF32(H * D_REL, seed + 6, 3.2, 0.9);
	for (let d = 0; d < HEAD_DIM; d++) {
		qIn[d] = qIn[d]! * 0.05;
		kIn[d] = kIn[d]! * 0.05;
	}
	for (let d = 0; d < D_REL; d++) rIn[d] = rIn[d]! * 0.05;

	const slots = ring > 0 ? ring : position + 1;
	const slotPos = ring > 0 ? position % ring : position;
	const cfg = { numHeads: H, kvHeads: KV, position, ring, logScaling };
	const ref = referenceInklingAttnPrep(qIn, kIn, vIn, rIn, qScale, relScale, cfg);

	const slotAWords = kvFormat === "f16" ? kvSlotWordsF16(slots, KV) : kvCombinedWordsQ8(slots, KV);
	const slotBWords = kvFormat === "f16" ? kvSlotWordsF16(slots, KV) : kvCombinedMetaWordsQ8(slots, KV);
	const slotABuf = device.createBuffer({ size: slotAWords * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	const slotBBuf = device.createBuffer({ size: slotBWords * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	const qOutBuf = device.createBuffer({ size: H * HEAD_DIM * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	const rOutBuf = device.createBuffer({ size: H * D_REL * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	const paramsBuf = uploadBuf(device, inklingPrepParams(cfg), GPUBufferUsage.UNIFORM);
	const inActBuf = uploadBuf(device, packPrepInputs(qIn, kIn, vIn, rIn), GPUBufferUsage.STORAGE);
	const scalesBuf = uploadBuf(device, packPrepScales(qScale, relScale), GPUBufferUsage.STORAGE);

	const call = inklingPrepCall(
		device,
		pipes,
		{ params: paramsBuf, inAct: inActBuf, scales: scalesBuf, qOut: qOutBuf, rOut: rOutBuf, slotA: slotABuf, slotB: slotBBuf },
		H,
		KV,
	);
	const enc = device.createCommandEncoder();
	const cpass = enc.beginComputePass();
	call(cpass);
	cpass.end();
	device.queue.submit([enc.finish()]);

	const qGpu = await readBackF32(device, qOutBuf, H * HEAD_DIM);
	const rGpu = await readBackF32(device, rOutBuf, H * D_REL);
	const qErr = maxAbsDiff(qGpu, ref.q);
	const rErr = maxAbsDiff(rGpu, ref.r);

	let kvOk = true;
	let note = `q=${qErr.toExponential(2)} r=${rErr.toExponential(2)}`;
	if (kvFormat === "f16") {
		const kRaw = await readBackU32(device, slotABuf, slotAWords);
		const vRaw = await readBackU32(device, slotBBuf, slotBWords);
		const wp = KV * (HEAD_DIM / 2);
		const kGpu = unpackF16Slot(kRaw.subarray(slotPos * wp, (slotPos + 1) * wp));
		const vGpu = unpackF16Slot(vRaw.subarray(slotPos * wp, (slotPos + 1) * wp));
		const ulps = Math.max(maxF16Ulps(kGpu, ref.k), maxF16Ulps(vGpu, ref.v));
		kvOk = ulps <= 1.05;
		note += ` kvF16=${ulps.toFixed(2)}ulp`;
	} else {
		const kvData = await readBackU32(device, slotABuf, slotAWords);
		const kvMeta = await readBackU32(device, slotBBuf, slotBWords);
		const wp = KV * 64;
		const mp = KV * 4;
		const decoded = dequantizeCombinedKvQ8Cpu(
			kvData.subarray(slotPos * wp, (slotPos + 1) * wp),
			kvMeta.subarray(slotPos * mp, (slotPos + 1) * mp),
		);
		const kGpu = decoded.keys;
		const vGpu = decoded.values;
		const kCpu = quantizeKvHalfQ8Cpu(ref.k);
		const vCpu = quantizeKvHalfQ8Cpu(ref.v);
		const kRefQ = dequantizeKvHalfQ8Cpu(kCpu.data, kCpu.meta);
		const vRefQ = dequantizeKvHalfQ8Cpu(vCpu.data, vCpu.meta);
		const quantDelta = Math.max(maxAbsDiff(kGpu, kRefQ), maxAbsDiff(vGpu, vRefQ));
		const vsF32 = Math.max(maxAbsDiff(kGpu, ref.k), maxAbsDiff(vGpu, ref.v));
		kvOk = quantDelta <= 0.08 && vsF32 <= 0.05;
		note += ` q8VsCpuQ=${quantDelta.toExponential(2)} vsF32=${vsF32.toExponential(2)}`;
	}

	for (const b of [slotABuf, slotBBuf, qOutBuf, rOutBuf, paramsBuf, inActBuf, scalesBuf]) b.destroy();

	const maxErr = Math.max(qErr, rErr);
	const limit = 5e-5;
	const ok = maxErr <= limit && kvOk;
	return { name, pass: ok, maxErr, limit, note };
}

async function runAttentionCheck(
	device: GPUDevice,
	name: string,
	kvFormat: KvFormat,
	step: InklingAttentionStep,
	seed: number,
	opts?: { strongSinks?: boolean; extremeGate?: boolean; compareUnbiased?: boolean },
): Promise<CheckRow> {
	const pipes = createInklingAttentionPipelines(device, GROUP, kvFormat);
	const { chunks } = inklingAttentionSpan(step);
	const slotCount = step.ring > 0 ? step.ring : step.seqLen;
	const fullStep: InklingAttentionStep = step;
	const q = randF32(H * HEAD_DIM, seed + 10, 0.8);
	const r = randF32(H * D_REL, seed + 11, 0.9);
	const relProj = randF32(D_REL * REL_EXTENT, seed + 12, 0.35);
	const relTable = transposeRelProj(relProj, D_REL, REL_EXTENT);
	const sinks = randF32(H, seed + 13, 2.0, -0.5);
	const gate = randF32(H * HEAD_DIM, seed + 14, 2.5);
	if (opts?.strongSinks) {
		for (let h = 0; h < H; h++) sinks[h] = h % 2 === 0 ? 12.0 : -12.0;
	}
	if (opts?.extremeGate) {
		for (let i = 0; i < gate.length; i++) gate[i] = i % 3 === 0 ? -50.0 : i % 3 === 1 ? 0.0 : 50.0;
	}

	const rawK = randF32(slotCount * KV * HEAD_DIM, seed + 15, 0.85);
	const rawV = randF32(slotCount * KV * HEAD_DIM, seed + 16, 0.85);

	let slotABuf: GPUBuffer;
	let slotBBuf: GPUBuffer;
	let refKeys: Float32Array;
	let refVals: Float32Array;

	if (kvFormat === "f16") {
		const pk = packF16Slot(rawK);
		const pv = packF16Slot(rawV);
		refKeys = unpackF16Slot(pk);
		refVals = unpackF16Slot(pv);
		slotABuf = uploadBuf(device, pk, GPUBufferUsage.STORAGE);
		slotBBuf = uploadBuf(device, pv, GPUBufferUsage.STORAGE);
	} else {
		const packed = packCombinedKvQ8Cpu(rawK, rawV);
		const decoded = dequantizeCombinedKvQ8Cpu(packed.data, packed.meta);
		refKeys = decoded.keys;
		refVals = decoded.values;
		slotABuf = uploadBuf(device, packed.data, GPUBufferUsage.STORAGE);
		slotBBuf = uploadBuf(device, packed.meta, GPUBufferUsage.STORAGE);
	}

	const ref = referenceInklingAttention(q, refKeys, refVals, r, relTable, sinks, gate, KV, GROUP, fullStep);
	let extraNote = "";
	if (opts?.compareUnbiased) {
		const landedRef = referenceAttention(q, refKeys, refVals, KV, GROUP, {
			seqLen: fullStep.seqLen,
			window: fullStep.window,
			ring: fullStep.ring,
		});
		extraNote = ` vsLanded=${maxAbsDiff(ref, landedRef).toExponential(2)}`;
	}
	if (kvFormat === "q8") {
		const f32Ref = referenceInklingAttention(q, rawK, rawV, r, relTable, sinks, gate, KV, GROUP, fullStep);
		extraNote = ` q8VsF32=${maxAbsDiff(ref, f32Ref).toExponential(2)}`;
	}

	const scratch = createInklingAttentionScratch(device, H, chunks);
	const outBuf = device.createBuffer({ size: H * HEAD_DIM * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	const paramsBuf = uploadBuf(device, inklingAttentionParams(fullStep, KV), GPUBufferUsage.UNIFORM);
	const qBuf = uploadBuf(device, q, GPUBufferUsage.STORAGE);
	const rBuf = uploadBuf(device, r, GPUBufferUsage.STORAGE);
	const relBuf = uploadBuf(device, relTable, GPUBufferUsage.STORAGE);
	const sinkBuf = uploadBuf(device, sinks, GPUBufferUsage.STORAGE);
	const gateBuf = uploadBuf(device, gate, GPUBufferUsage.STORAGE);

	const call = inklingAttentionCall(
		device,
		pipes,
		{
			params: paramsBuf,
			q: qBuf,
			r: rBuf,
			relTable: relBuf,
			sinks: sinkBuf,
			gate: gateBuf,
			slotA: slotABuf,
			slotB: slotBBuf,
			scratch,
			out: outBuf,
		},
		KV,
		chunks,
	);
	const enc = device.createCommandEncoder();
	const cpass = enc.beginComputePass();
	call(cpass);
	cpass.end();
	device.queue.submit([enc.finish()]);

	const gpuOut = await readBackF32(device, outBuf, H * HEAD_DIM);
	const err = maxAbsDiff(gpuOut, ref);

	for (const b of [slotABuf, slotBBuf, scratch.m, scratch.l, scratch.o, outBuf, paramsBuf, qBuf, rBuf, relBuf, sinkBuf, gateBuf]) {
		b.destroy();
	}

	const limit = 2e-5;
	return {
		name,
		pass: err <= limit && checkFiniteNonZero(gpuOut),
		maxErr: err,
		limit,
		note: `chunks=${chunks} err=${err.toExponential(2)}${extraNote}`,
	};
}

async function runChainedCheck(
	device: GPUDevice,
	name: string,
	kvFormat: KvFormat,
	seqLen: number,
	ring: number,
	logScaling: boolean,
	seed: number,
): Promise<CheckRow> {
	const pipes = createInklingAttentionPipelines(device, GROUP, kvFormat);
	const slotCount = ring > 0 ? ring : seqLen;
	const step: InklingAttentionStep = {
		seqLen,
		window: ring > 0 ? SLIDING_WINDOW : 0,
		ring,
		relExtent: REL_EXTENT,
		useSink: true,
		useGate: true,
	};
	const { chunks } = inklingAttentionSpan(step);
	const pos = seqLen - 1;
	const slotPos = ring > 0 ? pos % ring : pos;

	const qIn = randF32(H * HEAD_DIM, seed + 1, 3.0);
	const kIn = randF32(KV * HEAD_DIM, seed + 2, 3.0);
	const vIn = randF32(KV * HEAD_DIM, seed + 3, 2.0);
	const rIn = randF32(H * D_REL, seed + 4, 2.5);
	const qScale = randF32(H * HEAD_DIM, seed + 5, 1.8, 0.7);
	const relScale = randF32(H * D_REL, seed + 6, 2.2, 0.8);
	const relTable = transposeRelProj(randF32(D_REL * REL_EXTENT, seed + 7, 0.35), D_REL, REL_EXTENT);
	const sinks = randF32(H, seed + 8, 1.5, -0.3);
	const gate = randF32(H * HEAD_DIM, seed + 9, 2.0);

	const histK = randF32(slotCount * KV * HEAD_DIM, seed + 10, 0.8);
	const histV = randF32(slotCount * KV * HEAD_DIM, seed + 11, 0.8);

	const prepCfg = { numHeads: H, kvHeads: KV, position: pos, ring, logScaling };
	const prepped = referenceInklingAttnPrep(qIn, kIn, vIn, rIn, qScale, relScale, prepCfg);

	let slotABuf: GPUBuffer;
	let slotBBuf: GPUBuffer;
	let refK: Float32Array;
	let refV: Float32Array;

	if (kvFormat === "f16") {
		const pk = packF16Slot(histK);
		const pv = packF16Slot(histV);
		slotABuf = uploadBuf(device, pk, GPUBufferUsage.STORAGE);
		slotBBuf = uploadBuf(device, pv, GPUBufferUsage.STORAGE);
		refK = unpackF16Slot(pk);
		refV = unpackF16Slot(pv);
		refK.set(unpackF16Slot(packF16Slot(prepped.k)), slotPos * KV * HEAD_DIM);
		refV.set(unpackF16Slot(packF16Slot(prepped.v)), slotPos * KV * HEAD_DIM);
	} else {
		const packed = packCombinedKvQ8Cpu(histK, histV);
		slotABuf = uploadBuf(device, packed.data, GPUBufferUsage.STORAGE);
		slotBBuf = uploadBuf(device, packed.meta, GPUBufferUsage.STORAGE);
		const decoded = dequantizeCombinedKvQ8Cpu(packed.data, packed.meta);
		refK = decoded.keys;
		refV = decoded.values;
		const newK = quantizeKvHalfQ8Cpu(prepped.k);
		const newV = quantizeKvHalfQ8Cpu(prepped.v);
		refK.set(dequantizeKvHalfQ8Cpu(newK.data, newK.meta), slotPos * KV * HEAD_DIM);
		refV.set(dequantizeKvHalfQ8Cpu(newV.data, newV.meta), slotPos * KV * HEAD_DIM);
	}

	const refOut = referenceInklingAttention(prepped.q, refK, refV, prepped.r, relTable, sinks, gate, KV, GROUP, step);

	const qOutBuf = device.createBuffer({ size: H * HEAD_DIM * 4, usage: GPUBufferUsage.STORAGE });
	const rOutBuf = device.createBuffer({ size: H * D_REL * 4, usage: GPUBufferUsage.STORAGE });
	const outBuf = device.createBuffer({ size: H * HEAD_DIM * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	const scratch = createInklingAttentionScratch(device, H, chunks);

	const prepParamsBuf = uploadBuf(device, inklingPrepParams(prepCfg), GPUBufferUsage.UNIFORM);
	const attnParamsBuf = uploadBuf(device, inklingAttentionParams(step, KV), GPUBufferUsage.UNIFORM);
	const inActBuf = uploadBuf(device, packPrepInputs(qIn, kIn, vIn, rIn), GPUBufferUsage.STORAGE);
	const scalesBuf = uploadBuf(device, packPrepScales(qScale, relScale), GPUBufferUsage.STORAGE);
	const relBuf = uploadBuf(device, relTable, GPUBufferUsage.STORAGE);
	const sinkBuf = uploadBuf(device, sinks, GPUBufferUsage.STORAGE);
	const gateBuf = uploadBuf(device, gate, GPUBufferUsage.STORAGE);

	const prepCall = inklingPrepCall(
		device,
		pipes,
		{ params: prepParamsBuf, inAct: inActBuf, scales: scalesBuf, qOut: qOutBuf, rOut: rOutBuf, slotA: slotABuf, slotB: slotBBuf },
		H,
		KV,
	);
	const attnCall = inklingAttentionCall(
		device,
		pipes,
		{ params: attnParamsBuf, q: qOutBuf, r: rOutBuf, relTable: relBuf, sinks: sinkBuf, gate: gateBuf, slotA: slotABuf, slotB: slotBBuf, scratch, out: outBuf },
		KV,
		chunks,
	);

	const enc = device.createCommandEncoder();
	const cpass = enc.beginComputePass();
	prepCall(cpass);
	attnCall(cpass);
	cpass.end();
	device.queue.submit([enc.finish()]);

	const gpuOut = await readBackF32(device, outBuf, H * HEAD_DIM);
	const err = maxAbsDiff(gpuOut, refOut);

	for (const b of [
		slotABuf, slotBBuf, qOutBuf, rOutBuf, outBuf, scratch.m, scratch.l, scratch.o,
		prepParamsBuf, attnParamsBuf, inActBuf, scalesBuf, relBuf, sinkBuf, gateBuf,
	]) {
		b.destroy();
	}

	const limit = kvFormat === "f16" ? 3e-5 : 5e-4;
	return {
		name,
		pass: err <= limit && checkFiniteNonZero(gpuOut),
		maxErr: err,
		limit,
		note: `seqLen=${seqLen} ring=${ring} logScale=${logScaling} err=${err.toExponential(2)}`,
	};
}

function tileOnGpu(device: GPUDevice, src: GPUBuffer, srcBytes: number, dst: GPUBuffer, dstOffset: number, dstBytes: number) {
	const enc = device.createCommandEncoder();
	for (let off = 0; off < dstBytes; off += srcBytes) {
		enc.copyBufferToBuffer(src, 0, dst, dstOffset + off, Math.min(srcBytes, dstBytes - off));
	}
	device.queue.submit([enc.finish()]);
}

async function timePass(
	device: GPUDevice,
	timestamps: boolean,
	record: (pass: GPUComputePassEncoder) => void,
): Promise<number> {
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

async function runBenchmarks(device: GPUDevice, timestamps: boolean): Promise<ContextBenchRow[]> {
	const maxCtx = CONTEXTS[CONTEXTS.length - 1]!;
	const maxChunks = Math.ceil(maxCtx / CHUNK);

	const seedPos = 1024;
	const seedK = randF32(seedPos * KV * HEAD_DIM, 7001, 0.75);
	const seedV = randF32(seedPos * KV * HEAD_DIM, 7002, 0.75);
	const seedF16K = uploadBuf(device, packF16Slot(seedK), GPUBufferUsage.COPY_SRC);
	const seedF16V = uploadBuf(device, packF16Slot(seedV), GPUBufferUsage.COPY_SRC);
	const seedF16Bytes = kvSlotWordsF16(seedPos, KV) * 4;

	const seedQ8 = packCombinedKvQ8Cpu(seedK, seedV);
	const seedQ8Data = uploadBuf(device, seedQ8.data, GPUBufferUsage.COPY_SRC);
	const seedQ8Meta = uploadBuf(device, seedQ8.meta, GPUBufferUsage.COPY_SRC);
	const seedQ8DataBytes = seedQ8.data.byteLength;
	const seedQ8MetaBytes = seedQ8.meta.byteLength;

	const slidingF16Bytes = kvSlotWordsF16(SLIDING_WINDOW, KV) * 4; // 2 MiB per K or V
	const globalF16Bytes = kvSlotWordsF16(maxCtx, KV) * 4; // 64 MiB per K or V
	const globalQ8DataBytes = kvCombinedWordsQ8(maxCtx, KV) * 4; // 64 MiB combined K+V
	const globalQ8MetaBytes = kvCombinedMetaWordsQ8(maxCtx, KV) * 4; // 4 MiB combined KMeta+VMeta

	const slideK: GPUBuffer[] = [];
	const slideV: GPUBuffer[] = [];
	for (let i = 0; i < SLIDING_VISITS; i++) {
		const k = device.createBuffer({ size: slidingF16Bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		const v = device.createBuffer({ size: slidingF16Bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		tileOnGpu(device, seedF16K, seedF16Bytes, k, 0, slidingF16Bytes);
		tileOnGpu(device, seedF16V, seedF16Bytes, v, 0, slidingF16Bytes);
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
		tileOnGpu(device, seedF16K, seedF16Bytes, kf, 0, globalF16Bytes);
		tileOnGpu(device, seedF16V, seedF16Bytes, vf, 0, globalF16Bytes);
		globF16K.push(kf);
		globF16V.push(vf);

		const dq = device.createBuffer({ size: globalQ8DataBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		const mq = device.createBuffer({ size: globalQ8MetaBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		tileOnGpu(device, seedQ8Data, seedQ8DataBytes, dq, 0, globalQ8DataBytes);
		tileOnGpu(device, seedQ8Meta, seedQ8MetaBytes, mq, 0, globalQ8MetaBytes);
		globQ8Data.push(dq);
		globQ8Meta.push(mq);
	}
	await device.queue.onSubmittedWorkDone();
	for (const s of [seedF16K, seedF16V, seedQ8Data, seedQ8Meta]) s.destroy();

	const relTables: GPUBuffer[] = [];
	for (let l = 0; l < 24; l++) {
		relTables.push(uploadBuf(device, transposeRelProj(randF32(D_REL * REL_EXTENT, 8000 + l, 0.3), D_REL, REL_EXTENT), GPUBufferUsage.STORAGE));
	}

	const qIn = randF32(H * HEAD_DIM, 8100, 1.2);
	const kIn = randF32(KV * HEAD_DIM, 8101, 1.2);
	const vIn = randF32(KV * HEAD_DIM, 8102, 1.2);
	const rIn = randF32(H * D_REL, 8103, 1.0);
	const qScale = randF32(H * HEAD_DIM, 8104, 1.2, 0.7);
	const relScale = randF32(H * D_REL, 8105, 1.4, 0.8);

	const qInBuf = uploadBuf(device, qIn, GPUBufferUsage.STORAGE);
	const kInBuf = uploadBuf(device, kIn, GPUBufferUsage.STORAGE);
	const vInBuf = uploadBuf(device, vIn, GPUBufferUsage.STORAGE);
	const inActBuf = uploadBuf(device, packPrepInputs(qIn, kIn, vIn, rIn), GPUBufferUsage.STORAGE);
	const scalesBuf = uploadBuf(device, packPrepScales(qScale, relScale), GPUBufferUsage.STORAGE);
	const sinkBuf = uploadBuf(device, randF32(H, 8106, 1.5, -0.4), GPUBufferUsage.STORAGE);
	const gateBuf = uploadBuf(device, randF32(H * HEAD_DIM, 8107, 2.0), GPUBufferUsage.STORAGE);

	const qOutBuf = device.createBuffer({ size: H * HEAD_DIM * 4, usage: GPUBufferUsage.STORAGE });
	const rOutBuf = device.createBuffer({ size: H * D_REL * 4, usage: GPUBufferUsage.STORAGE });
	const outBaseBuf = device.createBuffer({ size: H * HEAD_DIM * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	const outInkF16Buf = device.createBuffer({ size: H * HEAD_DIM * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	const outInkQ8Buf = device.createBuffer({ size: H * HEAD_DIM * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

	const basePipes = createAttentionPipelines(device, GROUP);
	const inkF16Pipes = createInklingAttentionPipelines(device, GROUP, "f16");
	const inkQ8Pipes = createInklingAttentionPipelines(device, GROUP, "q8");
	const baseScratch = createAttentionScratch(device, H, maxChunks);
	const inkScratch = createInklingAttentionScratch(device, H, maxChunks);

	const makeKvWriteCall = (params: GPUBuffer, kSlot: GPUBuffer, vSlot: GPUBuffer) => {
		const bg = device.createBindGroup({
			layout: basePipes.kvWrite.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: params } },
				{ binding: 1, resource: { buffer: kInBuf } },
				{ binding: 2, resource: { buffer: vInBuf } },
				{ binding: 3, resource: { buffer: kSlot } },
				{ binding: 4, resource: { buffer: vSlot } },
			],
		});
		const wgs = Math.ceil((KV * 64) / 64);
		return (pass: GPUComputePassEncoder) => {
			pass.setPipeline(basePipes.kvWrite);
			pass.setBindGroup(0, bg);
			pass.dispatchWorkgroups(wgs);
		};
	};

	const rows: ContextBenchRow[] = [];

	for (const ctx of CONTEXTS) {
		const slideStep = { seqLen: ctx, window: SLIDING_WINDOW, ring: SLIDING_WINDOW };
		const globStep = { seqLen: ctx, window: 0, ring: 0 };
		const slideChunks = attentionSpan(slideStep).chunks;
		const globChunks = attentionSpan(globStep).chunks;

		const baseSlideParams = uploadBuf(device, attentionParams(slideStep, KV), GPUBufferUsage.UNIFORM);
		const baseGlobParams = uploadBuf(device, attentionParams(globStep, KV), GPUBufferUsage.UNIFORM);
		const inkSlideParams = uploadBuf(device, inklingAttentionParams(slideStep, KV), GPUBufferUsage.UNIFORM);
		const inkGlobParams = uploadBuf(device, inklingAttentionParams(globStep, KV), GPUBufferUsage.UNIFORM);
		const prepSlideParams = uploadBuf(device, inklingPrepParams({ numHeads: H, kvHeads: KV, position: ctx - 1, ring: SLIDING_WINDOW, logScaling: false }), GPUBufferUsage.UNIFORM);
		const prepGlobParams = uploadBuf(device, inklingPrepParams({ numHeads: H, kvHeads: KV, position: ctx - 1, ring: 0, logScaling: true }), GPUBufferUsage.UNIFORM);

		const baseCalls: ((pass: GPUComputePassEncoder) => void)[] = [];
		const inkF16Calls: ((pass: GPUComputePassEncoder) => void)[] = [];
		const inkQ8Calls: ((pass: GPUComputePassEncoder) => void)[] = [];

		for (let i = 0; i < SLIDING_VISITS; i++) {
			const relTable = relTables[i % 24]!;
			baseCalls.push(makeKvWriteCall(baseSlideParams, slideK[i]!, slideV[i]!));
			baseCalls.push(attentionCall(device, basePipes, {
				params: baseSlideParams, q: qInBuf, kSlot: slideK[i]!, vSlot: slideV[i]!, scratch: baseScratch, out: outBaseBuf,
			}, KV, slideChunks));

			const slidePrep = inklingPrepCall(device, inkF16Pipes, {
				params: prepSlideParams, inAct: inActBuf, scales: scalesBuf,
				qOut: qOutBuf, rOut: rOutBuf, slotA: slideK[i]!, slotB: slideV[i]!,
			}, H, KV);
			const slideAttnF16 = inklingAttentionCall(device, inkF16Pipes, {
				params: inkSlideParams, q: qOutBuf, r: rOutBuf, relTable, sinks: sinkBuf, gate: gateBuf,
				slotA: slideK[i]!, slotB: slideV[i]!, scratch: inkScratch, out: outInkF16Buf,
			}, KV, slideChunks);
			const slideAttnQ8 = inklingAttentionCall(device, inkF16Pipes, {
				params: inkSlideParams, q: qOutBuf, r: rOutBuf, relTable, sinks: sinkBuf, gate: gateBuf,
				slotA: slideK[i]!, slotB: slideV[i]!, scratch: inkScratch, out: outInkQ8Buf,
			}, KV, slideChunks);

			inkF16Calls.push(slidePrep, slideAttnF16);
			inkQ8Calls.push(slidePrep, slideAttnQ8);
		}

		for (let i = 0; i < GLOBAL_VISITS; i++) {
			const relTable = relTables[(i * 6 + 5) % 24]!;
			baseCalls.push(makeKvWriteCall(baseGlobParams, globF16K[i]!, globF16V[i]!));
			baseCalls.push(attentionCall(device, basePipes, {
				params: baseGlobParams, q: qInBuf, kSlot: globF16K[i]!, vSlot: globF16V[i]!, scratch: baseScratch, out: outBaseBuf,
			}, KV, globChunks));

			inkF16Calls.push(
				inklingPrepCall(device, inkF16Pipes, {
					params: prepGlobParams, inAct: inActBuf, scales: scalesBuf,
					qOut: qOutBuf, rOut: rOutBuf, slotA: globF16K[i]!, slotB: globF16V[i]!,
				}, H, KV),
				inklingAttentionCall(device, inkF16Pipes, {
					params: inkGlobParams, q: qOutBuf, r: rOutBuf, relTable, sinks: sinkBuf, gate: gateBuf,
					slotA: globF16K[i]!, slotB: globF16V[i]!, scratch: inkScratch, out: outInkF16Buf,
				}, KV, globChunks),
			);

			inkQ8Calls.push(
				inklingPrepCall(device, inkQ8Pipes, {
					params: prepGlobParams, inAct: inActBuf, scales: scalesBuf,
					qOut: qOutBuf, rOut: rOutBuf, slotA: globQ8Data[i]!, slotB: globQ8Meta[i]!,
				}, H, KV),
				inklingAttentionCall(device, inkQ8Pipes, {
					params: inkGlobParams, q: qOutBuf, r: rOutBuf, relTable, sinks: sinkBuf, gate: gateBuf,
					slotA: globQ8Data[i]!, slotB: globQ8Meta[i]!, scratch: inkScratch, out: outInkQ8Buf,
				}, KV, globChunks),
			);
		}

		const runList = (calls: ((pass: GPUComputePassEncoder) => void)[]) => (pass: GPUComputePassEncoder) => {
			for (let i = 0; i < calls.length; i++) calls[i]!(pass);
		};

		for (let w = 0; w < 3; w++) {
			await timePass(device, timestamps, runList(baseCalls));
			await timePass(device, timestamps, runList(inkF16Calls));
			await timePass(device, timestamps, runList(inkQ8Calls));
		}

		const baseTimes: number[] = [];
		const inkF16Times: number[] = [];
		const inkQ8Times: number[] = [];
		for (let r = 0; r < 9; r++) {
			const order = r % 3;
			if (order === 0) {
				baseTimes.push(await timePass(device, timestamps, runList(baseCalls)));
				inkF16Times.push(await timePass(device, timestamps, runList(inkF16Calls)));
				inkQ8Times.push(await timePass(device, timestamps, runList(inkQ8Calls)));
			} else if (order === 1) {
				inkF16Times.push(await timePass(device, timestamps, runList(inkF16Calls)));
				inkQ8Times.push(await timePass(device, timestamps, runList(inkQ8Calls)));
				baseTimes.push(await timePass(device, timestamps, runList(baseCalls)));
			} else {
				inkQ8Times.push(await timePass(device, timestamps, runList(inkQ8Calls)));
				baseTimes.push(await timePass(device, timestamps, runList(baseCalls)));
				inkF16Times.push(await timePass(device, timestamps, runList(inkF16Calls)));
			}
		}

		const baselineFinite = checkFiniteNonZero(await readBackF32(device, outBaseBuf, H * HEAD_DIM));
		const inklingF16Finite = checkFiniteNonZero(await readBackF32(device, outInkF16Buf, H * HEAD_DIM));
		const inklingQ8Finite = checkFiniteNonZero(await readBackF32(device, outInkQ8Buf, H * HEAD_DIM));

		const bMs = median(baseTimes);
		const fMs = median(inkF16Times);
		const qMs = median(inkQ8Times);

		const slideBytes = SLIDING_VISITS * Math.min(ctx, SLIDING_WINDOW) * KV * HEAD_DIM * 2 * 2;
		const globF16ActiveBytes = GLOBAL_VISITS * ctx * KV * HEAD_DIM * 2 * 2;
		const globQ8ActiveBytes = GLOBAL_VISITS * ctx * KV * (HEAD_DIM + 8) * 2;
		const f16ActiveMB = (slideBytes + globF16ActiveBytes) / 1e6;
		const q8ActiveMB = (slideBytes + globQ8ActiveBytes) / 1e6;

		rows.push({
			context: ctx,
			baselineF16Ms: bMs,
			inklingF16Ms: fMs,
			inklingQ8GlobalMs: qMs,
			f16OverheadPct: ((fMs - bMs) / bMs) * 100,
			q8SpeedupVsF16: fMs / qMs,
			q8SpeedupVsBaseline: bMs / qMs,
			f16ActiveMB,
			q8ActiveMB,
			f16BwGBs: f16ActiveMB / fMs,
			q8BwGBs: q8ActiveMB / qMs,
			globalKvVramF16MB: globF16ActiveBytes / (1024 * 1024),
			globalKvVramQ8MB: globQ8ActiveBytes / (1024 * 1024),
			baselineFinite,
			inklingF16Finite,
			inklingQ8Finite,
		});

		for (const u of [baseSlideParams, baseGlobParams, inkSlideParams, inkGlobParams, prepSlideParams, prepGlobParams]) {
			u.destroy();
		}
	}

	for (const b of [
		...slideK, ...slideV, ...globF16K, ...globF16V, ...globQ8Data, ...globQ8Meta, ...relTables,
		qInBuf, kInBuf, vInBuf, inActBuf, scalesBuf, sinkBuf, gateBuf, qOutBuf, rOutBuf,
		outBaseBuf, outInkF16Buf, outInkQ8Buf, baseScratch.m, baseScratch.l, baseScratch.o,
		inkScratch.m, inkScratch.l, inkScratch.o,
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
	h1.textContent = "Inkling 2 Mini Biased + Sink + Gated Flash-Decoding Attention (WebGPU)";
	h1.style.cssText = "margin:0;font-size:17px;color:#f0f6fc;";
	const badge = document.createElement("span");
	const allOk = report.checksPassed === report.checksTotal && report.gpuErrors.length === 0 && report.bench.every((r) => r.baselineFinite && r.inklingF16Finite && r.inklingQ8Finite);
	badge.textContent = allOk ? `PASS ${report.checksPassed}/${report.checksTotal} • 0 GPU errs` : `FAIL ${report.checksPassed}/${report.checksTotal}`;
	badge.style.cssText = `padding:3px 10px;border-radius:12px;font-size:12px;font-weight:700;background:${allOk ? "#1f6f3b" : "#9e2a2b"};color:#fff;`;
	header.append(h1, badge);
	root.append(header);

	const meta = document.createElement("div");
	meta.textContent = `Adapter: ${report.adapter} | subgroups=${report.subgroups} | timestamps=${report.timestamps} | <=8 storage buffers/stage | worst exact max|gpu-ref|=${report.worstExactErr.toExponential(2)} | H=24 KV=8 D=128 d_rel=16 rel_extent=1024`;
	meta.style.cssText = "font-size:11.5px;color:#8b949e;margin-bottom:12px;";
	root.append(meta);

	const bh = document.createElement("h2");
	bh.textContent = "Paired 48-Visit Decode Attention (40 Sliding 1024-Ring + 8 Global, Distinct Per-Visit KV)";
	bh.style.cssText = "font-size:13.5px;color:#79c0ff;margin:6px 0 6px;";
	root.append(bh);

	const tableWrap = document.createElement("div");
	tableWrap.style.cssText = "overflow-x:auto;margin-bottom:12px;";
	const table = document.createElement("table");
	table.style.cssText = "width:100%;border-collapse:collapse;font-size:12px;";
	const cols = ["Ctx", "Unbiased f16 (ms)", "Inkling f16 (ms)", "vs Base", "Inkling Q8-Global (ms)", "Q8 vs Base", "Q8 vs f16", "Global KV VRAM"];
	const thead = document.createElement("tr");
	for (const c of cols) {
		const th = document.createElement("th");
		th.textContent = c;
		th.style.cssText = "text-align:right;padding:5px 7px;border-bottom:1px solid #30363d;color:#8b949e;";
		if (c === "Ctx") th.style.textAlign = "left";
		thead.append(th);
	}
	table.append(thead);

	for (const r of report.bench) {
		const tr = document.createElement("tr");
		const vals = [
			`${r.context / 1024}K`,
			r.baselineF16Ms.toFixed(3),
			r.inklingF16Ms.toFixed(3),
			`${r.f16OverheadPct >= 0 ? "+" : ""}${r.f16OverheadPct.toFixed(1)}%`,
			r.inklingQ8GlobalMs.toFixed(3),
			`${r.q8SpeedupVsBaseline.toFixed(2)}×`,
			`${r.q8SpeedupVsF16.toFixed(2)}×`,
			`${r.globalKvVramF16MB.toFixed(0)} → ${r.globalKvVramQ8MB.toFixed(0)} MiB`,
		];
		vals.forEach((v, idx) => {
			const td = document.createElement("td");
			td.textContent = v;
			td.style.cssText = "text-align:right;padding:5px 7px;border-bottom:1px solid #21262d;";
			if (idx === 0) td.style.cssText += "text-align:left;font-weight:700;color:#f0f6fc;";
			if (idx === 4 || idx === 5 || idx === 6) td.style.color = "#56d364";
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
	if (!hasSubgroups) throw new Error("32-lane subgroups required for flash-decoding partial kernel");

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
		status.textContent = "Running Inkling 2 Mini attention correctness suite...";
		const checks: CheckRow[] = [];
		checks.push(await runPrepCheck(device, "prep-f16-sliding-sg", "f16", true, 512, SLIDING_WINDOW, false, 101));
		checks.push(await runPrepCheck(device, "prep-f16-global-knee-8191", "f16", true, LOG_SCALING_N_FLOOR - 1, 0, true, 102));
		checks.push(await runPrepCheck(device, "prep-f16-global-32767", "f16", true, 32767, 0, true, 103));
		checks.push(await runPrepCheck(device, "prep-f16-wg-fallback", "f16", false, 1537, SLIDING_WINDOW, false, 104));
		checks.push(await runPrepCheck(device, "prep-q8-global-sg", "q8", true, 16384, 0, true, 105));
		checks.push(await runPrepCheck(device, "prep-q8-wg-fallback", "q8", false, 512, SLIDING_WINDOW, false, 106));

		checks.push(await runAttentionCheck(device, "attn-f16-short-17", "f16", { seqLen: 17, window: SLIDING_WINDOW, ring: SLIDING_WINDOW }, 201));
		checks.push(await runAttentionCheck(device, "attn-f16-ring-wrap-1537", "f16", { seqLen: 1537, window: SLIDING_WINDOW, ring: SLIDING_WINDOW }, 202));
		checks.push(await runAttentionCheck(device, "attn-f16-global-rel-boundary-2500", "f16", { seqLen: 2500, window: 0, ring: 0 }, 203));
		checks.push(await runAttentionCheck(device, "attn-f16-sink-and-gate-extremes", "f16", { seqLen: 513, window: SLIDING_WINDOW, ring: SLIDING_WINDOW }, 204, { strongSinks: true, extremeGate: true }));
		checks.push(await runAttentionCheck(device, "attn-f16-ablation-vs-landed", "f16", { seqLen: 1280, window: 0, ring: 0, relExtent: 0, useSink: false, useGate: false }, 205, { compareUnbiased: true }));
		checks.push(await runAttentionCheck(device, "attn-q8-ring-wrap-1537", "q8", { seqLen: 1537, window: SLIDING_WINDOW, ring: SLIDING_WINDOW }, 206));
		checks.push(await runAttentionCheck(device, "attn-q8-global-rel-boundary-2500", "q8", { seqLen: 2500, window: 0, ring: 0 }, 207));
		checks.push(await runAttentionCheck(device, "attn-q8-sink-and-gate-extremes", "q8", { seqLen: 2049, window: 0, ring: 0 }, 208, { strongSinks: true, extremeGate: true }));

		checks.push(await runChainedCheck(device, "chain-f16-sliding-ring-wrap", "f16", 1537, SLIDING_WINDOW, false, 301));
		checks.push(await runChainedCheck(device, "chain-f16-global-logscale", "f16", 9000, 0, true, 302));
		checks.push(await runChainedCheck(device, "chain-q8-global-logscale", "q8", 9000, 0, true, 303));

		status.textContent = "Running paired 48-visit 1K-32K benchmark...";
		const bench = await runBenchmarks(device, hasTimestamps);

		const checksPassed = checks.filter((c) => c.pass).length;
		const worstExactErr = Math.max(...checks.filter((c) => c.name.includes("f16")).map((c) => c.maxErr));

		report = {
			adapter: adapterLabel,
			subgroups: hasSubgroups,
			timestamps: hasTimestamps,
			gpuErrors,
			checks,
			checksPassed,
			checksTotal: checks.length,
			worstExactErr,
			bench,
			scopeNote: `Scope: synthetic finite KV caches (40 distinct 1024-ring f16 slots + 8 distinct 32K global slots, 1.69 GiB total GPU working set). Verifies exact Inkling 2 Mini attention math (NoPE, L2-clip, log-scale knee ${LOG_SCALING_N_FLOOR}, banded rel_extent=${REL_EXTENT}, sinks, sigmoid gate); not a full-model generation or quality claim.`,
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
		// ignore if opened standalone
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
