// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Browser WebGPU verification & 3-way paired interleaved cold-DRAM benchmark (f16 vs Q8 vs Q4)
// for 1-cacheline (128 B) interleaved Q4_G64 Inkling 2 Mini decode attention.
//
// 10 verification checks (exact CPU FP64 oracle, subgroup & portable workgroup fallback,
// ring wrap, global log-scaling, banded relative bias + hoisted zero-bias fast loop,
// sink/gate flags, 4K realistic-distribution fidelity, bounds guards, and independent
// fresh-cleared 32K real-shape probes) + 3-way paired benchmark at 4K, 16K, and 32K
// across all 8 distinct global visits of the published model (GQA 24:8, HEAD_DIM=128).

import {
	CHUNK,
	D_REL,
	HEAD_DIM,
	LOG_SCALING_N_FLOOR,
	REL_EXTENT,
	createInklingAttentionPipelines,
	createInklingAttentionScratch,
	inklingAttentionCall,
	inklingAttentionParams,
	inklingAttentionSpan,
	inklingPrepParams,
	kvCombinedMetaWordsQ8,
	kvCombinedWordsQ8,
	kvSlotWordsF16,
	packCombinedKvQ8Cpu,
	packF16Slot,
	packPrepInputs,
	packPrepScales,
	referenceInklingAttention,
	referenceInklingAttnPrep,
	transposeRelProj,
} from "./inkling-attention.ts";
import {
	Q4_KV_BYTES_PER_HEAD_SLOT,
	createInklingQ4KvAttentionPipelines,
	dequantizeCombinedKvQ4Cpu,
	inklingAttentionPartialQ4WGSL,
	inklingAttentionQ4Call,
	inklingPrepQ4Call,
	kvBytesQ4,
	kvCombinedMetaWordsQ4,
	kvCombinedWordsQ4,
	kvHeadSlotQ4,
	packCombinedKvQ4Cpu,
} from "./inkling-q4-kv-attention.ts";

const NUM_HEADS = 24;
const KV_HEADS = 8;
const GQA_GROUP = NUM_HEADS / KV_HEADS; // 3
// The published config lists 20 of 24 layers as local: global layers 5, 11, 17, 23 -> 1 + 3 + 3 + 1 = 8 visits.
const GLOBAL_VISITS = 8;
const MAX_BENCH_SEQ = 32768;
const BENCH_CONTEXTS = [
	{ label: "4K", seqLen: 4096, reps: 8 },
	{ label: "16K", seqLen: 16384, reps: 4 },
	{ label: "32K", seqLen: 32768, reps: 2 },
] as const;
const ROUNDS = 5;

function mulberry32(seed: number): () => number {
	let a = seed >>> 0;
	return () => {
		a = (a + 0x6d2b79f5) >>> 0;
		let t = Math.imul(a ^ (a >>> 15), 1 | a);
		t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

function randn(rng: () => number): number {
	const u1 = Math.max(1e-7, rng());
	const u2 = rng();
	return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function makeNormal(len: number, seed: number, scale = 1.0): Float32Array {
	const rng = mulberry32(seed);
	const out = new Float32Array(len);
	for (let i = 0; i < len; i++) out[i] = randn(rng) * scale;
	return out;
}

function compareArrays(a: Float32Array, b: Float32Array): { maxAbs: number; relL2: number; cosSim: number; finite: boolean } {
	let maxAbs = 0;
	let diffSq = 0;
	let refSq = 0;
	let aSq = 0;
	let dot = 0;
	for (let i = 0; i < a.length; i++) {
		const av = a[i]!;
		const bv = b[i]!;
		if (!Number.isFinite(av) || !Number.isFinite(bv)) {
			return { maxAbs: Infinity, relL2: Infinity, cosSim: NaN, finite: false };
		}
		const d = Math.abs(av - bv);
		if (d > maxAbs) maxAbs = d;
		diffSq += d * d;
		refSq += bv * bv;
		aSq += av * av;
		dot += av * bv;
	}
	const relL2 = refSq > 0 ? Math.sqrt(diffSq / refSq) : Math.sqrt(diffSq);
	const cosSim = aSq > 0 && refSq > 0 ? dot / Math.sqrt(aSq * refSq) : 1;
	return { maxAbs, relL2, cosSim, finite: true };
}

function median(xs: number[]): number {
	const s = [...xs].sort((a, b) => a - b);
	const mid = s.length >> 1;
	return s.length % 2 === 1 ? s[mid]! : 0.5 * (s[mid - 1]! + s[mid]!);
}

function uploadU32(device: GPUDevice, data: Uint32Array, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC): GPUBuffer {
	const buf = device.createBuffer({ size: Math.max(4, data.byteLength), usage: usage | GPUBufferUsage.COPY_DST });
	device.queue.writeBuffer(buf, 0, data.buffer, data.byteOffset, data.byteLength);
	return buf;
}

function uploadF32(device: GPUDevice, data: Float32Array, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC): GPUBuffer {
	const buf = device.createBuffer({ size: Math.max(4, data.byteLength), usage: usage | GPUBufferUsage.COPY_DST });
	device.queue.writeBuffer(buf, 0, data.buffer, data.byteOffset, data.byteLength);
	return buf;
}

function uploadUniform(device: GPUDevice, ab: ArrayBuffer): GPUBuffer {
	const buf = device.createBuffer({ size: ab.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
	device.queue.writeBuffer(buf, 0, ab);
	return buf;
}

async function readbackF32(device: GPUDevice, buf: GPUBuffer, count: number): Promise<Float32Array> {
	const bytes = count * 4;
	const staging = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(buf, 0, staging, 0, bytes);
	device.queue.submit([enc.finish()]);
	await staging.mapAsync(GPUMapMode.READ);
	const out = new Float32Array(staging.getMappedRange().slice(0));
	staging.unmap();
	staging.destroy();
	return out;
}

async function readbackU32(device: GPUDevice, buf: GPUBuffer, count: number): Promise<Uint32Array> {
	const bytes = count * 4;
	const staging = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(buf, 0, staging, 0, bytes);
	device.queue.submit([enc.finish()]);
	await staging.mapAsync(GPUMapMode.READ);
	const out = new Uint32Array(staging.getMappedRange().slice(0));
	staging.unmap();
	staging.destroy();
	return out;
}

/**
 * Deterministic GPU fixture generator (6 storage buffers, portable workgroup reduction):
 * Generates identical clipped K and RMSNorm'd V vectors for (visit, pos, h) and writes
 * f16, Q8_G64, and Q4_G64 representations simultaneously so all 3 benchmark arms share
 * the exact same underlying KV content with zero host-RAM spike.
 */
const FILL_BENCH_KV_WGSL = /* wgsl */ `
struct FillParams {
	visit: u32,
	positions: u32,
	kvHeads: u32,
	_pad: u32,
}
@group(0) @binding(0) var<uniform> fp: FillParams;
@group(0) @binding(1) var<storage, read_write> KSlotF16: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> VSlotF16: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> KVDataQ8: array<u32>;
@group(0) @binding(4) var<storage, read_write> KVMetaQ8: array<u32>;
@group(0) @binding(5) var<storage, read_write> KVDataQ4: array<u32>;
@group(0) @binding(6) var<storage, read_write> KVMetaQ4: array<u32>;

var<workgroup> wgMin: array<f32, 32>;
var<workgroup> wgMax: array<f32, 32>;
var<workgroup> wgSum: array<f32, 32>;

fn hashF(x: u32) -> f32 {
	var v = x * 747796405u + 2891336453u;
	v = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
	v = (v >> 22u) ^ v;
	return f32(v & 0xffffu) * (2.0 / 65535.0) - 1.0;
}

@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let pos = wg.x;
	let h = wg.y;
	if (pos >= fp.positions || h >= fp.kvHeads) { return; }
	let lane = lid.x;
	let grp = lane >> 4u;
	let gBase = grp * 16u;
	let headSlot = pos * fp.kvHeads + h;
	let seedBase = (fp.visit * 131071u + pos * 31u + h * 1009u) * 128u + lane * 4u;

	// Bounded Inkling-like K (L2 <= ~16 < QK_L2_CLIP) with structured periodic peaks for non-flat softmax
	let peakBoost = select(1.0, 2.2, (pos & 127u) == ((fp.visit + h * 7u) & 127u));
	let kRaw = vec4<f32>(
		hashF(seedBase + 0u) + 0.35 * sin(f32(pos) * 0.013 + f32(lane)),
		hashF(seedBase + 1u) + 0.35 * cos(f32(pos) * 0.017 + f32(lane)),
		hashF(seedBase + 2u) + 0.35 * sin(f32(pos) * 0.023 - f32(lane)),
		hashF(seedBase + 3u) + 0.35 * cos(f32(pos) * 0.029 - f32(lane)),
	) * peakBoost;

	// V normalized via unweighted RMSNorm (RMS = 1.0 per head, matching Inkling 2 Mini)
	let vRaw = vec4<f32>(
		hashF(seedBase + 1000003u),
		hashF(seedBase + 1000004u),
		hashF(seedBase + 1000005u),
		hashF(seedBase + 1000006u),
	);
	wgSum[lane] = dot(vRaw, vRaw);
	workgroupBarrier();
	if (lane < 16u) { wgSum[lane] += wgSum[lane + 16u]; } workgroupBarrier();
	if (lane < 8u) { wgSum[lane] += wgSum[lane + 8u]; } workgroupBarrier();
	if (lane < 4u) { wgSum[lane] += wgSum[lane + 4u]; } workgroupBarrier();
	if (lane < 2u) { wgSum[lane] += wgSum[lane + 2u]; } workgroupBarrier();
	if (lane == 0u) { wgSum[0] += wgSum[1]; } workgroupBarrier();
	let v = vRaw * inverseSqrt(wgSum[0] / 128.0 + 1e-6);

	// 1) Write f16
	let f16Idx = headSlot * 32u + lane;
	KSlotF16[f16Idx] = vec2<u32>(pack2x16float(kRaw.xy), pack2x16float(kRaw.zw));
	VSlotF16[f16Idx] = vec2<u32>(pack2x16float(v.xy), pack2x16float(v.zw));

	// 2) K group-64 min/max
	wgMin[lane] = min(min(kRaw.x, kRaw.y), min(kRaw.z, kRaw.w));
	wgMax[lane] = max(max(kRaw.x, kRaw.y), max(kRaw.z, kRaw.w));
	workgroupBarrier();
	if ((lane & 15u) < 8u) { wgMin[lane] = min(wgMin[lane], wgMin[lane + 8u]); wgMax[lane] = max(wgMax[lane], wgMax[lane + 8u]); } workgroupBarrier();
	if ((lane & 15u) < 4u) { wgMin[lane] = min(wgMin[lane], wgMin[lane + 4u]); wgMax[lane] = max(wgMax[lane], wgMax[lane + 4u]); } workgroupBarrier();
	if ((lane & 15u) < 2u) { wgMin[lane] = min(wgMin[lane], wgMin[lane + 2u]); wgMax[lane] = max(wgMax[lane], wgMax[lane + 2u]); } workgroupBarrier();
	if ((lane & 15u) == 0u) { wgMin[gBase] = min(wgMin[gBase], wgMin[gBase + 1u]); wgMax[gBase] = max(wgMax[gBase], wgMax[gBase + 1u]); } workgroupBarrier();
	let kMeta = pack2x16float(vec2<f32>(wgMax[gBase] - wgMin[gBase], wgMin[gBase]));
	let kSb = unpack2x16float(kMeta);
	let kInv = select(0.0, 1.0 / kSb.x, kSb.x > 0.0);
	let kNorm = clamp((kRaw - vec4<f32>(kSb.y)) * kInv, vec4<f32>(0.0), vec4<f32>(1.0));
	let kQ4 = vec4<u32>(floor(kNorm * 15.0 + 0.5));

	// 3) V group-64 min/max
	wgMin[lane] = min(min(v.x, v.y), min(v.z, v.w));
	wgMax[lane] = max(max(v.x, v.y), max(v.z, v.w));
	workgroupBarrier();
	if ((lane & 15u) < 8u) { wgMin[lane] = min(wgMin[lane], wgMin[lane + 8u]); wgMax[lane] = max(wgMax[lane], wgMax[lane + 8u]); } workgroupBarrier();
	if ((lane & 15u) < 4u) { wgMin[lane] = min(wgMin[lane], wgMin[lane + 4u]); wgMax[lane] = max(wgMax[lane], wgMax[lane + 4u]); } workgroupBarrier();
	if ((lane & 15u) < 2u) { wgMin[lane] = min(wgMin[lane], wgMin[lane + 2u]); wgMax[lane] = max(wgMax[lane], wgMax[lane + 2u]); } workgroupBarrier();
	if ((lane & 15u) == 0u) { wgMin[gBase] = min(wgMin[gBase], wgMin[gBase + 1u]); wgMax[gBase] = max(wgMax[gBase], wgMax[gBase + 1u]); } workgroupBarrier();
	let vMeta = pack2x16float(vec2<f32>(wgMax[gBase] - wgMin[gBase], wgMin[gBase]));
	let vSb = unpack2x16float(vMeta);
	let vInv = select(0.0, 1.0 / vSb.x, vSb.x > 0.0);
	let vNorm = clamp((v - vec4<f32>(vSb.y)) * vInv, vec4<f32>(0.0), vec4<f32>(1.0));
	let vQ4 = vec4<u32>(floor(vNorm * 15.0 + 0.5));

	// 4) Write Q8
	KVDataQ8[headSlot * 64u + lane] = pack4x8unorm(kNorm);
	KVDataQ8[headSlot * 64u + 32u + lane] = pack4x8unorm(vNorm);
	if ((lane & 15u) == 0u) {
		KVMetaQ8[headSlot * 4u + grp] = kMeta;
		KVMetaQ8[headSlot * 4u + 2u + grp] = vMeta;
	}

	// 5) Write PosBlock8 1-cacheline interleaved Q4
	let q4Slot = ((pos >> 3u) * fp.kvHeads + h) * 8u + (pos & 7u);
	let b = kQ4 | (vQ4 << vec4<u32>(4u));
	KVDataQ4[q4Slot * 32u + lane] = b.x | (b.y << 8u) | (b.z << 16u) | (b.w << 24u);
	if ((lane & 15u) == 0u) {
		KVMetaQ4[q4Slot * 4u + grp] = kMeta;
		KVMetaQ4[q4Slot * 4u + 2u + grp] = vMeta;
	}
}`;

interface CheckResult {
	name: string;
	pass: boolean;
	detail: string;
}

interface ContextBenchRow {
	label: string;
	seqLen: number;
	chunks: number;
	reps: number;
	f16MsPerTok: number;
	q8MsPerTok: number;
	q4MsPerTok: number;
	f16GbPerS: number;
	q8GbPerS: number;
	q4GbPerS: number;
	speedupVsF16: number;
	speedupVsQ8: number;
	f16KvMb: number;
	q8KvMb: number;
	q4KvMb: number;
	f16Rounds: number[];
	q8Rounds: number[];
	q4Rounds: number[];
}

interface BenchReport {
	ok: boolean;
	timestamp: string;
	adapter: Record<string, unknown>;
	hasSubgroups: boolean;
	gpuDevicesCreated: number;
	gpuDevicesDestroyed: number;
	gpuErrors: string[];
	checks: CheckResult[];
	fidelity4k: {
		q8VsF16Cos: number;
		q8VsF16RelL2: number;
		q4VsF16Cos: number;
		q4VsF16RelL2: number;
		q4VsF16MaxAbs: number;
	};
	probe32k: {
		f16L2: number;
		q8L2: number;
		q4L2: number;
		q8VsF16Cos: number;
		q4VsF16Cos: number;
	};
	residentBytesTotal: number;
	benchmarks: ContextBenchRow[];
}

async function runAttentionCaseQ4(
	device: GPUDevice,
	pipes: ReturnType<typeof createInklingQ4KvAttentionPipelines>,
	q: Float32Array,
	keys: Float32Array,
	values: Float32Array,
	r: Float32Array,
	relTable: Float32Array,
	sinks: Float32Array,
	gate: Float32Array,
	kvHeads: number,
	step: Parameters<typeof inklingAttentionParams>[0],
): Promise<{ gpuOut: Float32Array; refOut: Float32Array }> {
	const positions = keys.length / (kvHeads * HEAD_DIM);
	const packed = packCombinedKvQ4Cpu(keys, values, kvHeads);
	const deq = dequantizeCombinedKvQ4Cpu(packed.data, packed.meta, kvHeads, positions);
	const refOut = referenceInklingAttention(
		q,
		deq.keys,
		deq.values,
		r,
		relTable,
		sinks,
		gate,
		kvHeads,
		pipes.group,
		step,
	);

	const { chunks } = inklingAttentionSpan(step, CHUNK);
	const heads = kvHeads * pipes.group;
	const bufs: GPUBuffer[] = [];
	const track = (b: GPUBuffer) => {
		bufs.push(b);
		return b;
	};

	const paramsBuf = track(uploadUniform(device, inklingAttentionParams(step, kvHeads, CHUNK)));
	const qBuf = track(uploadF32(device, q));
	const slotA = track(uploadU32(device, packed.data));
	const slotB = track(uploadU32(device, packed.meta));
	const rBuf = track(uploadF32(device, r));
	const relBuf = track(uploadF32(device, relTable));
	const sinkBuf = track(uploadF32(device, sinks));
	const gateBuf = track(uploadF32(device, gate));
	const scratch = createInklingAttentionScratch(device, heads, chunks);
	bufs.push(scratch.m, scratch.l, scratch.o);
	const outBuf = track(
		device.createBuffer({
			size: heads * HEAD_DIM * 4,
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
		}),
	);

	const call = inklingAttentionQ4Call(
		device,
		pipes,
		{
			params: paramsBuf,
			q: qBuf,
			r: rBuf,
			relTable: relBuf,
			sinks: sinkBuf,
			gate: gateBuf,
			slotA,
			slotB,
			scratch,
			out: outBuf,
		},
		kvHeads,
		chunks,
	);
	const enc = device.createCommandEncoder();
	const pass = enc.beginComputePass();
	call(pass);
	pass.end();
	device.queue.submit([enc.finish()]);
	const gpuOut = await readbackF32(device, outBuf, heads * HEAD_DIM);
	for (const b of bufs) b.destroy();
	return { gpuOut, refOut };
}

async function runPrepCaseQ4(
	device: GPUDevice,
	pipes: ReturnType<typeof createInklingQ4KvAttentionPipelines>,
	numHeads: number,
	kvHeads: number,
	positions: number,
	position: number,
	ring: number,
	logScaling: boolean,
	seed: number,
) {
	const qIn = makeNormal(numHeads * HEAD_DIM, seed + 1, 2.5);
	const kIn = makeNormal(kvHeads * HEAD_DIM, seed + 2, 2.5);
	const vIn = makeNormal(kvHeads * HEAD_DIM, seed + 3, 1.5);
	const rIn = makeNormal(numHeads * D_REL, seed + 4, 2.2);
	const qScale = makeNormal(numHeads * HEAD_DIM, seed + 5, 0.4).map((x) => 1.0 + x * 0.2);
	const relScale = makeNormal(numHeads * D_REL, seed + 6, 0.4).map((x) => 1.0 + x * 0.2);
	const cfg = { numHeads, kvHeads, position, ring, logScaling };

	const ref = referenceInklingAttnPrep(qIn, kIn, vIn, rIn, qScale, relScale, cfg);
	const refPacked = packCombinedKvQ4Cpu(ref.k, ref.v, kvHeads);
	const refDeq = dequantizeCombinedKvQ4Cpu(refPacked.data, refPacked.meta, kvHeads, 1);

	const bufs: GPUBuffer[] = [];
	const track = (b: GPUBuffer) => {
		bufs.push(b);
		return b;
	};
	const paramsBuf = track(uploadUniform(device, inklingPrepParams(cfg)));
	const inActBuf = track(uploadF32(device, packPrepInputs(qIn, kIn, vIn, rIn)));
	const scalesBuf = track(uploadF32(device, packPrepScales(qScale, relScale)));
	const qOutBuf = track(device.createBuffer({ size: numHeads * HEAD_DIM * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }));
	const rOutBuf = track(device.createBuffer({ size: numHeads * D_REL * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }));
	const slotWords = kvCombinedWordsQ4(positions, kvHeads);
	const metaWords = kvCombinedMetaWordsQ4(positions, kvHeads);
	const slotA = track(uploadU32(device, new Uint32Array(slotWords)));
	const slotB = track(uploadU32(device, new Uint32Array(metaWords)));

	const call = inklingPrepQ4Call(
		device,
		pipes,
		{ params: paramsBuf, inAct: inActBuf, scales: scalesBuf, qOut: qOutBuf, rOut: rOutBuf, slotA, slotB },
		numHeads,
		kvHeads,
	);
	const enc = device.createCommandEncoder();
	const pass = enc.beginComputePass();
	call(pass);
	pass.end();
	device.queue.submit([enc.finish()]);

	const gpuQ = await readbackF32(device, qOutBuf, numHeads * HEAD_DIM);
	const gpuR = await readbackF32(device, rOutBuf, numHeads * D_REL);
	const gpuData = await readbackU32(device, slotA, slotWords);
	const gpuMeta = await readbackU32(device, slotB, metaWords);
	for (const b of bufs) b.destroy();

	const slotPos = ring > 0 ? position % ring : position;
	const gpuDeqFull = dequantizeCombinedKvQ4Cpu(gpuData, gpuMeta, kvHeads, positions);
	const headOff = slotPos * kvHeads * HEAD_DIM;
	const gpuDeq = {
		keys: gpuDeqFull.keys.subarray(headOff, headOff + kvHeads * HEAD_DIM),
		values: gpuDeqFull.values.subarray(headOff, headOff + kvHeads * HEAD_DIM),
	};

	// Check untouched neighbor positions remain zero across all kvHeads
	let neighborNonZero = 0;
	for (const np of [slotPos - 1, slotPos + 1]) {
		if (np >= 0 && np < positions) {
			for (let h = 0; h < kvHeads; h++) {
				const off = kvHeadSlotQ4(np, h, kvHeads) * 32;
				for (let i = 0; i < 32; i++) {
					if (gpuData[off + i] !== 0) neighborNonZero++;
				}
			}
		}
	}

	let exactWords = 0;
	let maxNibbleDiff = 0;
	for (let h = 0; h < kvHeads; h++) {
		const gOff = kvHeadSlotQ4(slotPos, h, kvHeads) * 32;
		const cOff = kvHeadSlotQ4(0, h, kvHeads) * 32;
		for (let i = 0; i < 32; i++) {
			const gw = gpuData[gOff + i]!;
			const cw = refPacked.data[cOff + i]!;
			if (gw === cw) exactWords++;
			for (let b = 0; b < 4; b++) {
				const gb = (gw >>> (b * 8)) & 0xff;
				const cb = (cw >>> (b * 8)) & 0xff;
				maxNibbleDiff = Math.max(maxNibbleDiff, Math.abs((gb & 0xf) - (cb & 0xf)), Math.abs((gb >>> 4) - (cb >>> 4)));
			}
		}
	}

	return {
		qCmp: compareArrays(gpuQ, ref.q),
		rCmp: compareArrays(gpuR, ref.r),
		kCmp: compareArrays(gpuDeq.keys, refDeq.keys),
		vCmp: compareArrays(gpuDeq.values, refDeq.values),
		exactWordRatio: exactWords / (kvHeads * 32),
		maxNibbleDiff,
		neighborNonZero,
	};
}

function renderReport(el: HTMLElement, report: BenchReport) {
	el.textContent = "";
	const h1 = document.createElement("h1");
	h1.textContent = "Inkling 2 Mini — 1-Cacheline (128 B) Interleaved Q4_G64 KV Attention";
	el.appendChild(h1);

	const summary = document.createElement("p");
	summary.textContent =
		`Status: ${report.ok ? "PASS" : "FAIL"} | Subgroups: ${report.hasSubgroups} | ` +
		`Devices: ${report.gpuDevicesDestroyed}/${report.gpuDevicesCreated} destroyed | ` +
		`GPU errors: ${report.gpuErrors.length} | Resident bench KV: ${(report.residentBytesTotal / 1e9).toFixed(2)} GB`;
	summary.style.fontWeight = "600";
	summary.style.color = report.ok ? "#166534" : "#991b1b";
	el.appendChild(summary);

	const h2Bench = document.createElement("h2");
	h2Bench.textContent = `3-Way Paired Interleaved Decode Attention (${GLOBAL_VISITS} Global Visits, GQA 24:8, 5 Rounds)`;
	el.appendChild(h2Bench);

	const table = document.createElement("table");
	table.style.borderCollapse = "collapse";
	table.style.width = "100%";
	const headerRow = document.createElement("tr");
	for (const col of [
		"Context",
		"f16 ms/tok",
		"Q8 ms/tok",
		"Q4 ms/tok",
		"Q4 vs f16",
		"Q4 vs Q8",
		"Q4 BW (GB/s)",
		"KV Footprint (f16 -> Q8 -> Q4)",
	]) {
		const th = document.createElement("th");
		th.textContent = col;
		th.style.border = "1px solid #cbd5e1";
		th.style.padding = "6px 8px";
		th.style.background = "#f1f5f9";
		th.style.textAlign = "left";
		headerRow.appendChild(th);
	}
	table.appendChild(headerRow);
	for (const b of report.benchmarks) {
		const tr = document.createElement("tr");
		const cells = [
			`${b.label} (${b.seqLen})`,
			`${b.f16MsPerTok.toFixed(2)} ms`,
			`${b.q8MsPerTok.toFixed(2)} ms`,
			`${b.q4MsPerTok.toFixed(2)} ms`,
			`${b.speedupVsF16.toFixed(2)}x`,
			`${b.speedupVsQ8.toFixed(2)}x`,
			`${b.q4GbPerS.toFixed(1)} GB/s`,
			`${b.f16KvMb.toFixed(0)} -> ${b.q8KvMb.toFixed(0)} -> ${b.q4KvMb.toFixed(0)} MB`,
		];
		for (const c of cells) {
			const td = document.createElement("td");
			td.textContent = c;
			td.style.border = "1px solid #cbd5e1";
			td.style.padding = "6px 8px";
			tr.appendChild(td);
		}
		table.appendChild(tr);
	}
	el.appendChild(table);

	const fid = document.createElement("p");
	fid.textContent =
		`4K Realistic Fidelity vs f16: Q4 cosSim=${report.fidelity4k.q4VsF16Cos.toFixed(5)} ` +
		`(relL2=${report.fidelity4k.q4VsF16RelL2.toFixed(4)}, maxAbs=${report.fidelity4k.q4VsF16MaxAbs.toFixed(4)}) | ` +
		`Q8 cosSim=${report.fidelity4k.q8VsF16Cos.toFixed(5)} | ` +
		`32K Real-Shape Probe: Q4 vs f16 cosSim=${report.probe32k.q4VsF16Cos.toFixed(5)}, Q8 vs f16 cosSim=${report.probe32k.q8VsF16Cos.toFixed(5)}`;
	fid.style.marginTop = "12px";
	el.appendChild(fid);

	const h2Checks = document.createElement("h2");
	h2Checks.textContent = `Verification Suite (${report.checks.filter((c) => c.pass).length}/${report.checks.length} PASS)`;
	el.appendChild(h2Checks);

	const ul = document.createElement("ul");
	for (const chk of report.checks) {
		const li = document.createElement("li");
		li.textContent = `[${chk.pass ? "PASS" : "FAIL"}] ${chk.name}: ${chk.detail}`;
		li.style.color = chk.pass ? "#166534" : "#991b1b";
		ul.appendChild(li);
	}
	el.appendChild(ul);
}

async function main() {
	const root = document.getElementById("app") ?? document.body;
	const status = document.createElement("p");
	status.textContent = "Running 1-cacheline Q4_G64 KV attention verification & 4K/16K/32K 3-way benchmark...";
	root.appendChild(status);

	const gpuErrors: string[] = [];
	let gpuDevicesCreated = 0;
	let gpuDevicesDestroyed = 0;

	if (!navigator.gpu) {
		status.textContent = "WebGPU unavailable";
		return;
	}
	const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
	if (!adapter) {
		status.textContent = "No WebGPU adapter";
		return;
	}
	const hasSubgroups = adapter.features.has("subgroups");
	const requiredFeatures: GPUFeatureName[] = hasSubgroups ? ["subgroups"] : [];
	const device = await adapter.requestDevice({ requiredFeatures });
	gpuDevicesCreated = 1;
	device.addEventListener("uncapturederror", (e) => {
		gpuErrors.push(e.error.message);
	});

	const checks: CheckResult[] = [];
	let fidelity4k = { q8VsF16Cos: 0, q8VsF16RelL2: 0, q4VsF16Cos: 0, q4VsF16RelL2: 0, q4VsF16MaxAbs: 0 };
	let probe32k = { f16L2: 0, q8L2: 0, q4L2: 0, q8VsF16Cos: 0, q4VsF16Cos: 0 };
	const benchmarks: ContextBenchRow[] = [];
	let residentBytesTotal = 0;

	try {
		const q4PipesSg = createInklingQ4KvAttentionPipelines(device, GQA_GROUP, 8, hasSubgroups);
		const q4PipesWg = createInklingQ4KvAttentionPipelines(device, GQA_GROUP, 8, false);
		const f16Pipes = createInklingAttentionPipelines(device, GQA_GROUP, "f16", 8, hasSubgroups);
		const q8Pipes = createInklingAttentionPipelines(device, GQA_GROUP, "q8", 8, hasSubgroups);

		// 1) Prep subgroup exactness
		{
			const r = await runPrepCaseQ4(device, q4PipesSg, NUM_HEADS, KV_HEADS, 16, 5, 0, false, 101);
			const pass =
				r.qCmp.finite &&
				r.qCmp.maxAbs <= 1e-5 &&
				r.rCmp.maxAbs <= 1e-5 &&
				r.maxNibbleDiff <= 1 &&
				r.exactWordRatio >= 0.99 &&
				r.neighborNonZero === 0;
			checks.push({
				name: "q4_prep_sg_exact",
				pass,
				detail: `qMax=${r.qCmp.maxAbs.toExponential(2)} rMax=${r.rCmp.maxAbs.toExponential(2)} exactWords=${(r.exactWordRatio * 100).toFixed(2)}% maxNibbleDiff=${r.maxNibbleDiff} neighborNZ=${r.neighborNonZero}`,
			});
		}

		// 2) Prep portable WG fallback + ring wrap + global log scaling (pos >= 8192)
		{
			const pos = LOG_SCALING_N_FLOOR + 4153; // 12345 -> slot 57 in ring 1024
			const r = await runPrepCaseQ4(device, q4PipesWg, NUM_HEADS, KV_HEADS, 1024, pos, 1024, true, 202);
			const pass =
				r.qCmp.finite &&
				r.qCmp.maxAbs <= 1e-5 &&
				r.rCmp.maxAbs <= 1e-5 &&
				r.maxNibbleDiff <= 1 &&
				r.exactWordRatio >= 0.99 &&
				r.neighborNonZero === 0;
			checks.push({
				name: "q4_prep_wg_ring_logscale",
				pass,
				detail: `pos=${pos} slot=${pos % 1024} qMax=${r.qCmp.maxAbs.toExponential(2)} rMax=${r.rCmp.maxAbs.toExponential(2)} exactWords=${(r.exactWordRatio * 100).toFixed(2)}% neighborNZ=${r.neighborNonZero}`,
			});
		}

		// Shared fixtures for attention checks 3..7
		const relTable = transposeRelProj(makeNormal(D_REL * REL_EXTENT, 303, 0.25));
		const qSmall = makeNormal(NUM_HEADS * HEAD_DIM, 304, 1.0);
		const rSmall = makeNormal(NUM_HEADS * D_REL, 305, 0.8);
		const sinksSmall = makeNormal(NUM_HEADS, 306, 1.5);
		const gateSmall = makeNormal(NUM_HEADS * HEAD_DIM, 307, 1.2);

		// 3 & 4) Odd seqLen=197 biased + sinks + gate: subgroup fast path AND portable workgroup fallback
		{
			const seqLen = 197;
			const keys = makeNormal(seqLen * KV_HEADS * HEAD_DIM, 401, 1.0);
			const values = makeNormal(seqLen * KV_HEADS * HEAD_DIM, 402, 1.0);
			const step = { seqLen, window: 0, ring: 0, relExtent: REL_EXTENT, useSink: true, useGate: true };
			const sg = await runAttentionCaseQ4(device, q4PipesSg, qSmall, keys, values, rSmall, relTable, sinksSmall, gateSmall, KV_HEADS, step);
			const wg = await runAttentionCaseQ4(device, q4PipesWg, qSmall, keys, values, rSmall, relTable, sinksSmall, gateSmall, KV_HEADS, step);
			const sgCmp = compareArrays(sg.gpuOut, sg.refOut);
			const wgCmp = compareArrays(wg.gpuOut, wg.refOut);
			const sgVsWg = compareArrays(sg.gpuOut, wg.gpuOut);
			checks.push({
				name: "q4_partial_sg_short_biased",
				pass: sgCmp.finite && sgCmp.maxAbs <= 1e-5,
				detail: `seq=${seqLen} maxAbs=${sgCmp.maxAbs.toExponential(2)} relL2=${sgCmp.relL2.toExponential(2)}`,
			});
			checks.push({
				name: "q4_partial_wg_fallback",
				pass: wgCmp.finite && wgCmp.maxAbs <= 1e-5 && sgVsWg.maxAbs <= 1e-5,
				detail: `seq=${seqLen} vsOracle=${wgCmp.maxAbs.toExponential(2)} vsSg=${sgVsWg.maxAbs.toExponential(2)}`,
			});
		}

		// 5) Sliding-window ring wraparound (seqLen=1500, window=1024, ring=1024)
		{
			const ring = 1024;
			const keys = makeNormal(ring * KV_HEADS * HEAD_DIM, 501, 1.0);
			const values = makeNormal(ring * KV_HEADS * HEAD_DIM, 502, 1.0);
			const step = { seqLen: 1500, window: 1024, ring, relExtent: REL_EXTENT, useSink: true, useGate: true };
			const res = await runAttentionCaseQ4(device, q4PipesSg, qSmall, keys, values, rSmall, relTable, sinksSmall, gateSmall, KV_HEADS, step);
			const cmp = compareArrays(res.gpuOut, res.refOut);
			checks.push({
				name: "q4_sliding_ring_wrap",
				pass: cmp.finite && cmp.maxAbs <= 1e-5,
				detail: `seq=1500 ring=1024 maxAbs=${cmp.maxAbs.toExponential(2)} relL2=${cmp.relL2.toExponential(2)}`,
			});
		}

		// 6) Long-context spanning both hoisted zero-bias fast loop (t<1024) and biased loop (t>=1024)
		{
			const seqLen = 2048;
			const keys = makeNormal(seqLen * KV_HEADS * HEAD_DIM, 601, 1.0);
			const values = makeNormal(seqLen * KV_HEADS * HEAD_DIM, 602, 1.0);
			const step = { seqLen, window: 0, ring: 0, relExtent: REL_EXTENT, useSink: true, useGate: true };
			const res = await runAttentionCaseQ4(device, q4PipesSg, qSmall, keys, values, rSmall, relTable, sinksSmall, gateSmall, KV_HEADS, step);
			const cmp = compareArrays(res.gpuOut, res.refOut);
			checks.push({
				name: "q4_long_hoisted_fast_loop",
				pass: cmp.finite && cmp.maxAbs <= 1e-5,
				detail: `seq=2048 relExtent=1024 maxAbs=${cmp.maxAbs.toExponential(2)} relL2=${cmp.relL2.toExponential(2)}`,
			});
		}

		// 7) Flag toggles: useSink=false, useGate=false, relExtent=0
		{
			const seqLen = 131;
			const keys = makeNormal(seqLen * KV_HEADS * HEAD_DIM, 701, 1.0);
			const values = makeNormal(seqLen * KV_HEADS * HEAD_DIM, 702, 1.0);
			const step = { seqLen, window: 0, ring: 0, relExtent: 0, useSink: false, useGate: false };
			const res = await runAttentionCaseQ4(device, q4PipesSg, qSmall, keys, values, rSmall, relTable, sinksSmall, gateSmall, KV_HEADS, step);
			const cmp = compareArrays(res.gpuOut, res.refOut);
			checks.push({
				name: "q4_flags_nosink_nogate",
				pass: cmp.finite && cmp.maxAbs <= 1e-5,
				detail: `seq=131 noSink/noGate/noRel maxAbs=${cmp.maxAbs.toExponential(2)}`,
			});
		}

		// 8) 4K realistic Inkling-2-Mini-distributed fidelity: Q4 & Q8 vs f16
		{
			const seqLen = 4096;
			const keys = makeNormal(seqLen * KV_HEADS * HEAD_DIM, 801, 1.0);
			const values = makeNormal(seqLen * KV_HEADS * HEAD_DIM, 802, 1.0);
			// Inject realistic spiky attention keys (aligned with qSmall) + RMSNorm V
			for (let pos = 0; pos < seqLen; pos++) {
				for (let kh = 0; kh < KV_HEADS; kh++) {
					const off = (pos * KV_HEADS + kh) * HEAD_DIM;
					if (pos % 257 === (kh * 13) % 257) {
						const qhOff = kh * GQA_GROUP * HEAD_DIM;
						for (let d = 0; d < HEAD_DIM; d++) {
							keys[off + d] = keys[off + d]! * 0.5 + qSmall[qhOff + d]! * 0.9;
						}
					}
					let ssV = 0;
					for (let d = 0; d < HEAD_DIM; d++) ssV += values[off + d]! * values[off + d]!;
					const invRms = 1 / Math.sqrt(ssV / HEAD_DIM + 1e-6);
					for (let d = 0; d < HEAD_DIM; d++) values[off + d] = values[off + d]! * invRms;
				}
			}
			const step = { seqLen, window: 0, ring: 0, relExtent: REL_EXTENT, useSink: true, useGate: true };
			const { chunks } = inklingAttentionSpan(step, CHUNK);
			const f16K = packF16Slot(keys);
			const f16V = packF16Slot(values);
			const q8Packed = packCombinedKvQ8Cpu(keys, values);
			const q4Packed = packCombinedKvQ4Cpu(keys, values, KV_HEADS);

			const bufs: GPUBuffer[] = [];
			const track = (b: GPUBuffer) => {
				bufs.push(b);
				return b;
			};
			const paramsBuf = track(uploadUniform(device, inklingAttentionParams(step, KV_HEADS, CHUNK)));
			const qBuf = track(uploadF32(device, qSmall));
			const rBuf = track(uploadF32(device, rSmall));
			const relBuf = track(uploadF32(device, relTable));
			const sinkBuf = track(uploadF32(device, sinksSmall));
			const gateBuf = track(uploadF32(device, gateSmall));
			const scratch = createInklingAttentionScratch(device, NUM_HEADS, chunks);
			bufs.push(scratch.m, scratch.l, scratch.o);
			const outF16 = track(device.createBuffer({ size: NUM_HEADS * HEAD_DIM * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }));
			const outQ8 = track(device.createBuffer({ size: NUM_HEADS * HEAD_DIM * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }));
			const outQ4 = track(device.createBuffer({ size: NUM_HEADS * HEAD_DIM * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }));

			const f16A = track(uploadU32(device, f16K));
			const f16B = track(uploadU32(device, f16V));
			const q8A = track(uploadU32(device, q8Packed.data));
			const q8B = track(uploadU32(device, q8Packed.meta));
			const q4A = track(uploadU32(device, q4Packed.data));
			const q4B = track(uploadU32(device, q4Packed.meta));

			const enc = device.createCommandEncoder();
			const pass = enc.beginComputePass();
			inklingAttentionCall(
				device,
				f16Pipes,
				{ params: paramsBuf, q: qBuf, r: rBuf, relTable: relBuf, sinks: sinkBuf, gate: gateBuf, slotA: f16A, slotB: f16B, scratch, out: outF16 },
				KV_HEADS,
				chunks,
			)(pass);
			inklingAttentionCall(
				device,
				q8Pipes,
				{ params: paramsBuf, q: qBuf, r: rBuf, relTable: relBuf, sinks: sinkBuf, gate: gateBuf, slotA: q8A, slotB: q8B, scratch, out: outQ8 },
				KV_HEADS,
				chunks,
			)(pass);
			inklingAttentionQ4Call(
				device,
				q4PipesSg,
				{ params: paramsBuf, q: qBuf, r: rBuf, relTable: relBuf, sinks: sinkBuf, gate: gateBuf, slotA: q4A, slotB: q4B, scratch, out: outQ4 },
				KV_HEADS,
				chunks,
			)(pass);
			pass.end();
			device.queue.submit([enc.finish()]);

			const yF16 = await readbackF32(device, outF16, NUM_HEADS * HEAD_DIM);
			const yQ8 = await readbackF32(device, outQ8, NUM_HEADS * HEAD_DIM);
			const yQ4 = await readbackF32(device, outQ4, NUM_HEADS * HEAD_DIM);
			for (const b of bufs) b.destroy();

			const cQ8 = compareArrays(yQ8, yF16);
			const cQ4 = compareArrays(yQ4, yF16);
			fidelity4k = {
				q8VsF16Cos: cQ8.cosSim,
				q8VsF16RelL2: cQ8.relL2,
				q4VsF16Cos: cQ4.cosSim,
				q4VsF16RelL2: cQ4.relL2,
				q4VsF16MaxAbs: cQ4.maxAbs,
			};
			checks.push({
				name: "q4_vs_f16_fidelity_4k",
				pass: cQ4.finite && cQ4.cosSim >= 0.99 && cQ8.cosSim >= 0.999,
				detail: `Q4 cos=${cQ4.cosSim.toFixed(5)} relL2=${cQ4.relL2.toFixed(4)} maxAbs=${cQ4.maxAbs.toFixed(4)} | Q8 cos=${cQ8.cosSim.toFixed(5)}`,
			});
		}

		// 9) Bounds & validation guards
		{
			const expectThrows = (fn: () => unknown) => {
				try {
					fn();
					return false;
				} catch {
					return true;
				}
			};
			const okGuards =
				expectThrows(() => kvCombinedWordsQ4(0, 8)) &&
				expectThrows(() => kvCombinedWordsQ4(16, 0)) &&
				expectThrows(() => kvCombinedMetaWordsQ4(-1, 8)) &&
				expectThrows(() => inklingAttentionPartialQ4WGSL(0)) &&
				expectThrows(() => inklingAttentionPartialQ4WGSL(9)) &&
				expectThrows(() => inklingAttentionPartialQ4WGSL(3, 0)) &&
				expectThrows(() => inklingAttentionPartialQ4WGSL(3, 9)) &&
				expectThrows(() => packCombinedKvQ4Cpu(new Float32Array(128), new Float32Array(256))) &&
				expectThrows(() => dequantizeCombinedKvQ4Cpu(new Uint32Array(31), new Uint32Array(4)));
			checks.push({
				name: "q4_bounds_guards",
				pass: okGuards,
				detail: okGuards ? "9/9 RangeError guards triggered" : "guard missed",
			});
		}

		// ------------------------------------------------------------------ 3-Way 8-Visit Cold-DRAM Benchmark (4K, 16K, 32K)
		const fillPipe = device.createComputePipeline({
			layout: "auto",
			compute: { module: device.createShaderModule({ code: FILL_BENCH_KV_WGSL }), entryPoint: "main" },
		});

		const benchBufs: GPUBuffer[] = [];
		const trackBench = (b: GPUBuffer) => {
			benchBufs.push(b);
			return b;
		};

		const f16SlotBytes = kvSlotWordsF16(MAX_BENCH_SEQ, KV_HEADS) * 4;
		const q8DataBytes = kvCombinedWordsQ8(MAX_BENCH_SEQ, KV_HEADS) * 4;
		const q8MetaBytes = kvCombinedMetaWordsQ8(MAX_BENCH_SEQ, KV_HEADS) * 4;
		const q4DataBytes = kvCombinedWordsQ4(MAX_BENCH_SEQ, KV_HEADS) * 4;
		const q4MetaBytes = kvCombinedMetaWordsQ4(MAX_BENCH_SEQ, KV_HEADS) * 4;
		residentBytesTotal = GLOBAL_VISITS * (f16SlotBytes * 2 + q8DataBytes + q8MetaBytes + q4DataBytes + q4MetaBytes);

		const visits: {
			f16K: GPUBuffer;
			f16V: GPUBuffer;
			q8Data: GPUBuffer;
			q8Meta: GPUBuffer;
			q4Data: GPUBuffer;
			q4Meta: GPUBuffer;
		}[] = [];

		const fillParamBuf = trackBench(
			device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
		);

		for (let v = 0; v < GLOBAL_VISITS; v++) {
			const f16K = trackBench(device.createBuffer({ size: f16SlotBytes, usage: GPUBufferUsage.STORAGE }));
			const f16V = trackBench(device.createBuffer({ size: f16SlotBytes, usage: GPUBufferUsage.STORAGE }));
			const q8Data = trackBench(device.createBuffer({ size: q8DataBytes, usage: GPUBufferUsage.STORAGE }));
			const q8Meta = trackBench(device.createBuffer({ size: q8MetaBytes, usage: GPUBufferUsage.STORAGE }));
			const q4Data = trackBench(device.createBuffer({ size: q4DataBytes, usage: GPUBufferUsage.STORAGE }));
			const q4Meta = trackBench(device.createBuffer({ size: q4MetaBytes, usage: GPUBufferUsage.STORAGE }));
			visits.push({ f16K, f16V, q8Data, q8Meta, q4Data, q4Meta });

			const fp = new Uint32Array([v, MAX_BENCH_SEQ, KV_HEADS, 0]);
			device.queue.writeBuffer(fillParamBuf, 0, fp);
			const bg = device.createBindGroup({
				layout: fillPipe.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: fillParamBuf } },
					{ binding: 1, resource: { buffer: f16K } },
					{ binding: 2, resource: { buffer: f16V } },
					{ binding: 3, resource: { buffer: q8Data } },
					{ binding: 4, resource: { buffer: q8Meta } },
					{ binding: 5, resource: { buffer: q4Data } },
					{ binding: 6, resource: { buffer: q4Meta } },
				],
			});
			const enc = device.createCommandEncoder();
			const pass = enc.beginComputePass();
			pass.setPipeline(fillPipe);
			pass.setBindGroup(0, bg);
			pass.dispatchWorkgroups(MAX_BENCH_SEQ, KV_HEADS);
			pass.end();
			device.queue.submit([enc.finish()]);
		}
		await device.queue.onSubmittedWorkDone();

		const maxChunks = Math.ceil(MAX_BENCH_SEQ / CHUNK);
		const scratch = createInklingAttentionScratch(device, NUM_HEADS, maxChunks);
		benchBufs.push(scratch.m, scratch.l, scratch.o);
		const qBenchBuf = trackBench(uploadF32(device, qSmall));
		const rBenchBuf = trackBench(uploadF32(device, rSmall));
		const relBenchBuf = trackBench(uploadF32(device, relTable));
		const sinkBenchBuf = trackBench(uploadF32(device, sinksSmall));
		const gateBenchBuf = trackBench(uploadF32(device, gateSmall));
		const outBenchF16 = trackBench(
			device.createBuffer({
				size: NUM_HEADS * HEAD_DIM * 4,
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
			}),
		);
		const outBenchQ8 = trackBench(
			device.createBuffer({
				size: NUM_HEADS * HEAD_DIM * 4,
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
			}),
		);
		const outBenchQ4 = trackBench(
			device.createBuffer({
				size: NUM_HEADS * HEAD_DIM * 4,
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
			}),
		);

		// 10) Independent fresh-cleared real-shape 32K probes on all 3 arms (visit 0)
		{
			const step32k = { seqLen: MAX_BENCH_SEQ, window: 0, ring: 0, relExtent: REL_EXTENT, useSink: true, useGate: true };
			const { chunks } = inklingAttentionSpan(step32k, CHUNK);
			const paramsBuf = trackBench(uploadUniform(device, inklingAttentionParams(step32k, KV_HEADS, CHUNK)));
			const zeros = new Float32Array(NUM_HEADS * HEAD_DIM);
			device.queue.writeBuffer(outBenchF16, 0, zeros);
			device.queue.writeBuffer(outBenchQ8, 0, zeros);
			device.queue.writeBuffer(outBenchQ4, 0, zeros);

			const v0 = visits[0]!;
			const enc = device.createCommandEncoder();
			const pass = enc.beginComputePass();
			inklingAttentionCall(
				device,
				f16Pipes,
				{ params: paramsBuf, q: qBenchBuf, r: rBenchBuf, relTable: relBenchBuf, sinks: sinkBenchBuf, gate: gateBenchBuf, slotA: v0.f16K, slotB: v0.f16V, scratch, out: outBenchF16 },
				KV_HEADS,
				chunks,
			)(pass);
			inklingAttentionCall(
				device,
				q8Pipes,
				{ params: paramsBuf, q: qBenchBuf, r: rBenchBuf, relTable: relBenchBuf, sinks: sinkBenchBuf, gate: gateBenchBuf, slotA: v0.q8Data, slotB: v0.q8Meta, scratch, out: outBenchQ8 },
				KV_HEADS,
				chunks,
			)(pass);
			inklingAttentionQ4Call(
				device,
				q4PipesSg,
				{ params: paramsBuf, q: qBenchBuf, r: rBenchBuf, relTable: relBenchBuf, sinks: sinkBenchBuf, gate: gateBenchBuf, slotA: v0.q4Data, slotB: v0.q4Meta, scratch, out: outBenchQ4 },
				KV_HEADS,
				chunks,
			)(pass);
			pass.end();
			device.queue.submit([enc.finish()]);

			const yF16 = await readbackF32(device, outBenchF16, NUM_HEADS * HEAD_DIM);
			const yQ8 = await readbackF32(device, outBenchQ8, NUM_HEADS * HEAD_DIM);
			const yQ4 = await readbackF32(device, outBenchQ4, NUM_HEADS * HEAD_DIM);
			const l2 = (a: Float32Array) => Math.sqrt(a.reduce((s, x) => s + x * x, 0));
			const cQ8 = compareArrays(yQ8, yF16);
			const cQ4 = compareArrays(yQ4, yF16);
			probe32k = {
				f16L2: l2(yF16),
				q8L2: l2(yQ8),
				q4L2: l2(yQ4),
				q8VsF16Cos: cQ8.cosSim,
				q4VsF16Cos: cQ4.cosSim,
			};
			checks.push({
				name: "bench_real_shape_probes",
				pass:
					cQ4.finite &&
					cQ8.finite &&
					probe32k.f16L2 > 0.1 &&
					probe32k.q8L2 > 0.1 &&
					probe32k.q4L2 > 0.1 &&
					cQ4.cosSim >= 0.99,
				detail: `32K L2(f16=${probe32k.f16L2.toFixed(3)}, q8=${probe32k.q8L2.toFixed(3)}, q4=${probe32k.q4L2.toFixed(3)}) Q4cos=${cQ4.cosSim.toFixed(5)} Q8cos=${cQ8.cosSim.toFixed(5)}`,
			});
		}

		// Paired interleaved 4K / 16K / 32K timing sweep across all 8 distinct global visits
		for (const ctx of BENCH_CONTEXTS) {
			const step = { seqLen: ctx.seqLen, window: 0, ring: 0, relExtent: REL_EXTENT, useSink: true, useGate: true };
			const { chunks } = inklingAttentionSpan(step, CHUNK);
			const paramsBuf = trackBench(uploadUniform(device, inklingAttentionParams(step, KV_HEADS, CHUNK)));

			const f16Calls = visits.map((v) =>
				inklingAttentionCall(
					device,
					f16Pipes,
					{ params: paramsBuf, q: qBenchBuf, r: rBenchBuf, relTable: relBenchBuf, sinks: sinkBenchBuf, gate: gateBenchBuf, slotA: v.f16K, slotB: v.f16V, scratch, out: outBenchF16 },
					KV_HEADS,
					chunks,
				),
			);
			const q8Calls = visits.map((v) =>
				inklingAttentionCall(
					device,
					q8Pipes,
					{ params: paramsBuf, q: qBenchBuf, r: rBenchBuf, relTable: relBenchBuf, sinks: sinkBenchBuf, gate: gateBenchBuf, slotA: v.q8Data, slotB: v.q8Meta, scratch, out: outBenchQ8 },
					KV_HEADS,
					chunks,
				),
			);
			const q4Calls = visits.map((v) =>
				inklingAttentionQ4Call(
					device,
					q4PipesSg,
					{ params: paramsBuf, q: qBenchBuf, r: rBenchBuf, relTable: relBenchBuf, sinks: sinkBenchBuf, gate: gateBenchBuf, slotA: v.q4Data, slotB: v.q4Meta, scratch, out: outBenchQ4 },
					KV_HEADS,
					chunks,
				),
			);

			const runArm = async (calls: ((pass: GPUComputePassEncoder) => void)[], reps: number): Promise<number> => {
				const t0 = performance.now();
				const enc = device.createCommandEncoder();
				const pass = enc.beginComputePass();
				for (let r = 0; r < reps; r++) {
					for (let v = 0; v < calls.length; v++) {
						calls[v]!(pass);
					}
				}
				pass.end();
				device.queue.submit([enc.finish()]);
				await device.queue.onSubmittedWorkDone();
				return (performance.now() - t0) / reps;
			};

			// Warmup each arm once
			await runArm(f16Calls, 1);
			await runArm(q8Calls, 1);
			await runArm(q4Calls, 1);

			const f16Rounds: number[] = [];
			const q8Rounds: number[] = [];
			const q4Rounds: number[] = [];
			const orders: ("f16" | "q8" | "q4")[][] = [
				["f16", "q8", "q4"],
				["q8", "q4", "f16"],
				["q4", "f16", "q8"],
				["f16", "q4", "q8"],
				["q4", "q8", "f16"],
			];
			for (let r = 0; r < ROUNDS; r++) {
				for (const arm of orders[r % orders.length]!) {
					if (arm === "f16") f16Rounds.push(await runArm(f16Calls, ctx.reps));
					else if (arm === "q8") q8Rounds.push(await runArm(q8Calls, ctx.reps));
					else q4Rounds.push(await runArm(q4Calls, ctx.reps));
				}
			}

			const f16Ms = median(f16Rounds);
			const q8Ms = median(q8Rounds);
			const q4Ms = median(q4Rounds);
			const f16Bytes = GLOBAL_VISITS * ctx.seqLen * KV_HEADS * 512;
			const q8Bytes = GLOBAL_VISITS * ctx.seqLen * KV_HEADS * 272;
			const q4Bytes = GLOBAL_VISITS * kvBytesQ4(ctx.seqLen, KV_HEADS);
			if (q4Bytes !== GLOBAL_VISITS * ctx.seqLen * KV_HEADS * Q4_KV_BYTES_PER_HEAD_SLOT) {
				throw new Error("Q4 KV byte accounting mismatch");
			}

			benchmarks.push({
				label: ctx.label,
				seqLen: ctx.seqLen,
				chunks,
				reps: ctx.reps,
				f16MsPerTok: f16Ms,
				q8MsPerTok: q8Ms,
				q4MsPerTok: q4Ms,
				f16GbPerS: f16Bytes / (f16Ms * 1e6),
				q8GbPerS: q8Bytes / (q8Ms * 1e6),
				q4GbPerS: q4Bytes / (q4Ms * 1e6),
				speedupVsF16: f16Ms / q4Ms,
				speedupVsQ8: q8Ms / q4Ms,
				f16KvMb: f16Bytes / 1e6,
				q8KvMb: q8Bytes / 1e6,
				q4KvMb: q4Bytes / 1e6,
				f16Rounds,
				q8Rounds,
				q4Rounds,
			});
		}

		for (const b of benchBufs) b.destroy();
	} finally {
		device.destroy();
		gpuDevicesDestroyed = 1;
	}

	const info = adapter.info;
	const report: BenchReport = {
		ok: checks.length === 10 && checks.every((c) => c.pass) && gpuErrors.length === 0,
		timestamp: new Date().toISOString(),
		adapter: {
			vendor: info?.vendor ?? "unknown",
			architecture: info?.architecture ?? "unknown",
			device: info?.device ?? "unknown",
			description: info?.description ?? "unknown",
		},
		hasSubgroups,
		gpuDevicesCreated,
		gpuDevicesDestroyed,
		gpuErrors,
		checks,
		fidelity4k,
		probe32k,
		residentBytesTotal,
		benchmarks,
	};

	renderReport(root, report);
	try {
		await fetch("./api/result", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify(report),
		});
	} catch {
		// Standalone page open without server result sink is fine
	}
}

void main();
