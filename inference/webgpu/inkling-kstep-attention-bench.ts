// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Live Chrome WebGPU exactness + paired interleaved 48-visit A/B benchmark for
// `inkling-kstep-attention.ts` (Batched K=1..8 Dual-Source Causal Staged-KV Flash-Decoding).
//
// Verifies:
//   - 10 strict FP64 parity & closed-loop ring-safe commit tests (f16 & Q8, sliding 1024-ring
//     eviction, global 4K Split-K, partial K=3/5 workgroup fallback, baseSeqLen=0, window<K,
//     and 3-step closed-loop speculative commit with 0-word-diff vs serial `inkling-attention.ts`).
//   - Same-page paired interleaved 48-visit Inkling 2 Mini benchmark (36 sliding 1024 + 12 global
//     at ctx=1024, 4096, 16384; f16 & Q8; tileK=4 vs tileK=8 vs serial 8x b=1 `inkling-attention.ts`)
//     plus same-page streaming memory ceiling reference.

import {
	CHUNK,
	D_REL,
	HEAD_DIM,
	REL_EXTENT,
	SLIDING_WINDOW,
	createInklingAttentionPipelines,
	createInklingAttentionScratch,
	inklingAttentionCall,
	inklingAttentionParams,
	inklingAttentionSpan,
	kvCombinedMetaWordsQ8,
	kvCombinedWordsQ8,
	kvSlotWordsF16,
	packCombinedKvQ8Cpu,
	packF16Slot,
	type KvFormat,
} from "./inkling-attention.ts";
import {
	createInklingKStepAttentionPipelines,
	createInklingKStepAttentionScratch,
	inklingKStepAttentionCall,
	inklingKStepAttentionParams,
	inklingKStepAttentionSpan,
	inklingKStepStageCommitCall,
	inklingKStepStageCommitParams,
	referenceInklingKStepAttention,
	type InklingKStepAttentionStep,
	type KStepAttnTile,
} from "./inkling-kstep-attention.ts";

interface ParityCaseResult {
	name: string;
	pass: boolean;
	maxAbsErr: number;
	extraDiffs: number;
	detail: string;
}

interface BenchRowResult {
	label: string;
	kvFormat: KvFormat;
	ctx: number;
	k: number;
	serialP10Ms: number;
	serialMedMs: number;
	batchedTile4P10Ms: number;
	batchedTile4MedMs: number;
	batchedTile8P10Ms: number;
	batchedTile8MedMs: number;
	bestP10Ms: number;
	bestTile: KStepAttnTile;
	speedupP10: number;
	msPerTokP10: number;
	uniqueKvMB: number;
	effGBs: number;
	pairedMaxAbsErr: number;
	pairedValues: number;
}

interface BenchSummary {
	ok: boolean;
	adapter: { vendor: string; architecture: string; subgroups: boolean; timestampQuery: boolean };
	streamingCeilingGBs: number;
	parity: ParityCaseResult[];
	parityPassed: number;
	parityTotal: number;
	benchmarks: BenchRowResult[];
	stageCommit48Ms: { f16P10Ms: number; q8P10Ms: number };
	gpuLifecycle: { devicesCreated: number; devicesDestroyed: number };
	gpuErrors: string[];
	note: string;
}

const STREAM_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> src: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let stride = nwg.x * 256u;
	let n = arrayLength(&src);
	var acc = vec4<u32>(0u);
	var i = gid.x;
	while (i + stride < n) {
		acc ^= src[i];
		acc ^= src[i + stride];
		i += stride * 2u;
	}
	if (i < n) { acc ^= src[i]; }
	if (gid.x < arrayLength(&dst)) { dst[gid.x] = acc.x ^ acc.y ^ acc.z ^ acc.w; }
}`;

const FILL_ENTROPY_WGSL = /* wgsl */ `
struct FillParams { mode: u32, seed: u32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<uniform> p: FillParams;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
fn hash(x: u32) -> u32 {
	var h = x ^ p.seed;
	h = (h ^ (h >> 16u)) * 0x7feb352du;
	h = (h ^ (h >> 15u)) * 0x846ca68bu;
	return h ^ (h >> 16u);
}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let stride = nwg.x * 256u;
	let n = arrayLength(&dst);
	var i = gid.x;
	while (i < n) {
		let h = hash(i);
		if (p.mode == 0u) {
			dst[i] = h;
		} else if (p.mode == 1u) {
			let a = (f32(h & 0xffffu) * (1.0 / 65535.0) - 0.5) * 0.8;
			let b = (f32(h >> 16u) * (1.0 / 65535.0) - 0.5) * 0.8;
			dst[i] = pack2x16float(vec2<f32>(a, b));
		} else {
			let span = 0.25 + f32(h & 0xffffu) * (0.75 / 65535.0);
			let mn = -0.5 * (f32(h >> 16u) * (1.0 / 65535.0));
			dst[i] = pack2x16float(vec2<f32>(span, mn));
		}
		i += stride;
	}
}`;

function toArrayBuffer(view: ArrayBufferView): ArrayBuffer {
	const ab = new ArrayBuffer(view.byteLength);
	new Uint8Array(ab).set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
	return ab;
}

function makeRng(seed: number): () => number {
	let a = seed >>> 0;
	return () => {
		a = (a + 0x6d2b79f5) >>> 0;
		let t = Math.imul(a ^ (a >>> 15), 1 | a);
		t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
		return (((t ^ (t >>> 14)) >>> 0) / 0xffffffff) * 2 - 1;
	};
}

function makeStorage(device: GPUDevice, data: ArrayBufferView, extraUsage = 0): GPUBuffer {
	const size = Math.max(4, (data.byteLength + 3) & ~3);
	const buf = device.createBuffer({
		size,
		usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | extraUsage,
	});
	device.queue.writeBuffer(buf, 0, toArrayBuffer(data));
	return buf;
}

function makeUniform(device: GPUDevice, ab: ArrayBuffer): GPUBuffer {
	const buf = device.createBuffer({
		size: Math.max(16, ab.byteLength),
		usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
	});
	device.queue.writeBuffer(buf, 0, ab);
	return buf;
}

async function readF32(device: GPUDevice, src: GPUBuffer, count: number): Promise<Float32Array> {
	const bytes = count * 4;
	const st = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(src, 0, st, 0, bytes);
	device.queue.submit([enc.finish()]);
	try {
		await st.mapAsync(GPUMapMode.READ);
		return new Float32Array(st.getMappedRange().slice(0));
	} finally {
		st.destroy();
	}
}

async function readU32(device: GPUDevice, src: GPUBuffer, count: number): Promise<Uint32Array> {
	const bytes = count * 4;
	const st = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(src, 0, st, 0, bytes);
	device.queue.submit([enc.finish()]);
	try {
		await st.mapAsync(GPUMapMode.READ);
		return new Uint32Array(st.getMappedRange().slice(0));
	} finally {
		st.destroy();
	}
}

async function timePassMs(device: GPUDevice, record: (pass: GPUComputePassEncoder) => void): Promise<number> {
	const qs = device.createQuerySet({ type: "timestamp", count: 2 });
	const resBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
	const rdBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	try {
		const enc = device.createCommandEncoder();
		const pass = enc.beginComputePass({
			timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 },
		});
		record(pass);
		pass.end();
		enc.resolveQuerySet(qs, 0, 2, resBuf, 0);
		enc.copyBufferToBuffer(resBuf, 0, rdBuf, 0, 16);
		device.queue.submit([enc.finish()]);
		await rdBuf.mapAsync(GPUMapMode.READ);
		const ts = new BigUint64Array(rdBuf.getMappedRange());
		return ts[1]! >= ts[0]! ? Number(ts[1]! - ts[0]!) / 1e6 : 0;
	} finally {
		rdBuf.destroy();
		resBuf.destroy();
		qs.destroy();
	}
}

function p10(vals: number[]): number {
	const s = [...vals].sort((a, b) => a - b);
	return s[Math.max(0, Math.floor((s.length - 1) * 0.1))]!;
}

function median(vals: number[]): number {
	const s = [...vals].sort((a, b) => a - b);
	return s[Math.floor(s.length / 2)]!;
}

function fillBufferEntropy(
	device: GPUDevice,
	fillPipe: GPUComputePipeline,
	enc: GPUCommandEncoder,
	buf: GPUBuffer,
	mode: 0 | 1 | 2,
	seed: number,
	owned: GPUBuffer[],
): void {
	const ab = new ArrayBuffer(16);
	new Uint32Array(ab).set([mode, seed >>> 0, 0, 0]);
	const u = makeUniform(device, ab);
	owned.push(u);
	const bg = device.createBindGroup({
		layout: fillPipe.getBindGroupLayout(0),
		entries: [
			{ binding: 0, resource: { buffer: u } },
			{ binding: 1, resource: { buffer: buf } },
		],
	});
	const pass = enc.beginComputePass();
	pass.setPipeline(fillPipe);
	pass.setBindGroup(0, bg);
	pass.dispatchWorkgroups(Math.min(2048, Math.max(1, Math.ceil(buf.size / (4 * 256)))));
	pass.end();
}

async function measureStreamingCeilingGBs(device: GPUDevice, fillPipe: GPUComputePipeline): Promise<number> {
	const bytes = 256 * 1024 * 1024;
	const src = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
	const dst = device.createBuffer({ size: 2048 * 256 * 4, usage: GPUBufferUsage.STORAGE });
	const tmpOwned: GPUBuffer[] = [];
	const pipe = device.createComputePipeline({
		layout: "auto",
		compute: { module: device.createShaderModule({ code: STREAM_WGSL }), entryPoint: "main" },
	});
	const bg = device.createBindGroup({
		layout: pipe.getBindGroupLayout(0),
		entries: [
			{ binding: 0, resource: { buffer: src } },
			{ binding: 1, resource: { buffer: dst } },
		],
	});
	try {
		const initEnc = device.createCommandEncoder();
		fillBufferEntropy(device, fillPipe, initEnc, src, 0, 0x9e3779b9, tmpOwned);
		device.queue.submit([initEnc.finish()]);
		await device.queue.onSubmittedWorkDone();

		const samples: number[] = [];
		for (let i = 0; i < 6; i++) {
			const ms = await timePassMs(device, (pass) => {
				pass.setPipeline(pipe);
				pass.setBindGroup(0, bg);
				pass.dispatchWorkgroups(2048);
			});
			if (i >= 2 && ms > 0) samples.push((bytes / 1e9) / (ms / 1e3));
		}
		return samples.length ? Math.max(...samples) : 0;
	} finally {
		for (const b of tmpOwned) b.destroy();
		src.destroy();
		dst.destroy();
	}
}

function packKvPositions(
	kvFormat: KvFormat,
	kAll: Float32Array,
	vAll: Float32Array,
	positions: number,
	kvHeads: number,
	ring: number,
): { slotA: Uint32Array; slotB: Uint32Array } {
	const cap = ring > 0 ? ring : Math.max(1, positions);
	if (kvFormat === "f16") {
		const slotA = new Uint32Array(kvSlotWordsF16(cap, kvHeads));
		const slotB = new Uint32Array(kvSlotWordsF16(cap, kvHeads));
		for (let t = 0; t < positions; t++) {
			const s = ring > 0 ? t % ring : t;
			const off = t * kvHeads * HEAD_DIM;
			slotA.set(packF16Slot(kAll.subarray(off, off + kvHeads * HEAD_DIM)), s * kvHeads * 64);
			slotB.set(packF16Slot(vAll.subarray(off, off + kvHeads * HEAD_DIM)), s * kvHeads * 64);
		}
		return { slotA, slotB };
	}
	const slotA = new Uint32Array(kvCombinedWordsQ8(cap, kvHeads));
	const slotB = new Uint32Array(kvCombinedMetaWordsQ8(cap, kvHeads));
	for (let t = 0; t < positions; t++) {
		const s = ring > 0 ? t % ring : t;
		const off = t * kvHeads * HEAD_DIM;
		const packed = packCombinedKvQ8Cpu(
			kAll.subarray(off, off + kvHeads * HEAD_DIM),
			vAll.subarray(off, off + kvHeads * HEAD_DIM),
		);
		slotA.set(packed.data, s * kvHeads * 64);
		slotB.set(packed.meta, s * kvHeads * 4);
	}
	return { slotA, slotB };
}

async function runSingleParityCase(
	device: GPUDevice,
	opts: {
		name: string;
		kvFormat: KvFormat;
		step: InklingKStepAttentionStep;
		tileK: KStepAttnTile;
		useSubgroups: boolean;
		seed: number;
		tol: number;
	},
): Promise<ParityCaseResult> {
	const { name, kvFormat, step, tileK, useSubgroups, seed, tol } = opts;
	const rand = makeRng(seed);
	const { baseSeqLen, numTokens, numHeads, kvHeads, ring } = step;
	const relExtent = step.relExtent ?? REL_EXTENT;
	const totalLen = baseSeqLen + numTokens;
	const kAll = Float32Array.from({ length: totalLen * kvHeads * HEAD_DIM }, () => rand() * 0.45);
	const vAll = Float32Array.from({ length: totalLen * kvHeads * HEAD_DIM }, () => rand() * 0.45);
	const qCand = Float32Array.from({ length: numTokens * numHeads * HEAD_DIM }, () => rand() * 0.45);
	const rCand = Float32Array.from({ length: numTokens * numHeads * D_REL }, () => rand() * 0.2);
	const relTable = Float32Array.from({ length: Math.max(1, relExtent) * D_REL }, () => rand() * 0.15);
	const sinks = Float32Array.from({ length: numTokens * numHeads }, () => rand() * 0.4);
	const gate = Float32Array.from({ length: numTokens * numHeads * HEAD_DIM }, () => rand());

	const commit = step.stagedInCommit
		? packKvPositions(kvFormat, kAll, vAll, totalLen, kvHeads, ring)
		: packKvPositions(kvFormat, kAll, vAll, baseSeqLen, kvHeads, ring);
	const staged = step.stagedInCommit
		? commit
		: packKvPositions(
				kvFormat,
				kAll.subarray(baseSeqLen * kvHeads * HEAD_DIM),
				vAll.subarray(baseSeqLen * kvHeads * HEAD_DIM),
				numTokens,
				kvHeads,
				0,
			);

	const expected = referenceInklingKStepAttention({
		kvFormat,
		step,
		q: qCand,
		r: rCand,
		relTable,
		sinks,
		gate,
		commitSlotA: commit.slotA,
		commitSlotB: commit.slotB,
		stagedSlotA: staged.slotA,
		stagedSlotB: staged.slotB,
	});

	const pipes = createInklingKStepAttentionPipelines(device, kvFormat, useSubgroups);
	const { totalChunks } = inklingKStepAttentionSpan(step, CHUNK);
	const scratch = createInklingKStepAttentionScratch(device, numHeads, totalChunks, numTokens);
	const owned: GPUBuffer[] = [];
	const track = (b: GPUBuffer) => {
		owned.push(b);
		return b;
	};
	try {
		const paramsBuf = track(makeUniform(device, inklingKStepAttentionParams(step, CHUNK)));
		const qBuf = track(makeStorage(device, qCand));
		const rBuf = track(makeStorage(device, rCand));
		const relBuf = track(makeStorage(device, relTable));
		const sinksBuf = track(makeStorage(device, sinks));
		const gateBuf = track(makeStorage(device, gate));
		const cA = track(makeStorage(device, commit.slotA));
		const cB = track(makeStorage(device, commit.slotB));
		const sA = track(makeStorage(device, staged.slotA));
		const sB = track(makeStorage(device, staged.slotB));
		const outBuf = track(
			device.createBuffer({
				size: numTokens * numHeads * HEAD_DIM * 4,
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
			}),
		);
		const call = inklingKStepAttentionCall(
			device,
			pipes,
			{
				params: paramsBuf,
				q: qBuf,
				r: rBuf,
				relTable: relBuf,
				sinks: sinksBuf,
				gate: gateBuf,
				commitSlotA: cA,
				commitSlotB: cB,
				stagedSlotA: sA,
				stagedSlotB: sB,
				scratch,
				out: outBuf,
			},
			step,
			{ tileK, chunk: CHUNK },
		);
		const enc = device.createCommandEncoder();
		const pass = enc.beginComputePass();
		call(pass);
		pass.end();
		device.queue.submit([enc.finish()]);

		const got = await readF32(device, outBuf, expected.length);
		let maxErr = 0;
		let nonFinite = 0;
		for (let i = 0; i < expected.length; i++) {
			const g = got[i]!;
			if (!Number.isFinite(g)) {
				nonFinite++;
				continue;
			}
			const d = Math.abs(g - expected[i]!);
			if (d > maxErr) maxErr = d;
		}
		const passOk = nonFinite === 0 && maxErr <= tol;
		return {
			name,
			pass: passOk,
			maxAbsErr: maxErr,
			extraDiffs: nonFinite,
			detail: `${kvFormat} K=${numTokens} base=${baseSeqLen} win=${step.window} tileK=${tileK} ${useSubgroups ? "sg" : "wg"} maxΔ=${maxErr.toExponential(2)}`,
		};
	} finally {
		scratch.destroy();
		for (const b of owned) b.destroy();
	}
}

/**
 * 3-step closed-loop speculative verify + ring-safe GPU stageCommit vs serial autoregressive `inkling-attention.ts`
 * across the 1024-token ring wrap boundary (base=1020 -> +3 -> +5 -> +2).
 */
async function runClosedLoopSpecTest(device: GPUDevice, kvFormat: KvFormat, seed: number): Promise<ParityCaseResult> {
	const rand = makeRng(seed);
	const numHeads = 6;
	const kvHeads = 2;
	const window = SLIDING_WINDOW;
	const ring = SLIDING_WINDOW;
	const relExtent = REL_EXTENT;
	const initLen = 1020;
	const accepts = [3, 5, 2]; // crosses 1024 wrap on step 1!
	const K = 8;
	const totalAccepted = accepts.reduce((a, b) => a + b, 0);
	const totalLen = initLen + totalAccepted;

	// Generate true committed sequence [0 .. totalLen-1] + rejected tail tokens per step
	const kTrue = Float32Array.from({ length: totalLen * kvHeads * HEAD_DIM }, () => rand() * 0.45);
	const vTrue = Float32Array.from({ length: totalLen * kvHeads * HEAD_DIM }, () => rand() * 0.45);
	const qTrue = Float32Array.from({ length: totalAccepted * numHeads * HEAD_DIM }, () => rand() * 0.45);
	const rTrue = Float32Array.from({ length: totalAccepted * numHeads * D_REL }, () => rand() * 0.2);
	const sTrue = Float32Array.from({ length: totalAccepted * numHeads }, () => rand() * 0.4);
	const gTrue = Float32Array.from({ length: totalAccepted * numHeads * HEAD_DIM }, () => rand());
	const relTable = Float32Array.from({ length: relExtent * D_REL }, () => rand() * 0.15);

	const initPacked = packKvPositions(kvFormat, kTrue, vTrue, initLen, kvHeads, ring);
	const kstepPipes = createInklingKStepAttentionPipelines(device, kvFormat, true);
	const serialPipes = createInklingAttentionPipelines(device, numHeads / kvHeads, kvFormat);
	const kstepScratch = createInklingKStepAttentionScratch(device, numHeads, 10, K);
	const serialScratch = createInklingAttentionScratch(device, numHeads, 10);

	const owned: GPUBuffer[] = [];
	const track = (b: GPUBuffer) => {
		owned.push(b);
		return b;
	};

	try {
		// Speculative ring buffers + Serial ring buffers initialized identically at base=1020
		const specA = track(makeStorage(device, initPacked.slotA, GPUBufferUsage.COPY_SRC));
		const specB = track(makeStorage(device, initPacked.slotB, GPUBufferUsage.COPY_SRC));
		const serA = track(makeStorage(device, initPacked.slotA, GPUBufferUsage.COPY_SRC));
		const serB = track(makeStorage(device, initPacked.slotB, GPUBufferUsage.COPY_SRC));
		const relBuf = track(makeStorage(device, relTable));

		const specOutBuf = track(device.createBuffer({ size: K * numHeads * HEAD_DIM * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }));
		const serOutBuf = track(device.createBuffer({ size: numHeads * HEAD_DIM * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }));

		let curPos = initLen;
		let accOff = 0;
		let maxErr = 0;

		for (let stIdx = 0; stIdx < accepts.length; stIdx++) {
			const acc = accepts[stIdx]!;
			// Build K=8 candidate batch: first `acc` match true tokens, remaining `K - acc` are rejected random drafts!
			const kCand = new Float32Array(K * kvHeads * HEAD_DIM);
			const vCand = new Float32Array(K * kvHeads * HEAD_DIM);
			const qCand = new Float32Array(K * numHeads * HEAD_DIM);
			const rCand = new Float32Array(K * numHeads * D_REL);
			const sCand = new Float32Array(K * numHeads);
			const gCand = new Float32Array(K * numHeads * HEAD_DIM);
			for (let j = 0; j < K; j++) {
				if (j < acc) {
					const t = curPos + j;
					kCand.set(kTrue.subarray(t * kvHeads * HEAD_DIM, (t + 1) * kvHeads * HEAD_DIM), j * kvHeads * HEAD_DIM);
					vCand.set(vTrue.subarray(t * kvHeads * HEAD_DIM, (t + 1) * kvHeads * HEAD_DIM), j * kvHeads * HEAD_DIM);
					const a = accOff + j;
					qCand.set(qTrue.subarray(a * numHeads * HEAD_DIM, (a + 1) * numHeads * HEAD_DIM), j * numHeads * HEAD_DIM);
					rCand.set(rTrue.subarray(a * numHeads * D_REL, (a + 1) * numHeads * D_REL), j * numHeads * D_REL);
					sCand.set(sTrue.subarray(a * numHeads, (a + 1) * numHeads), j * numHeads);
					gCand.set(gTrue.subarray(a * numHeads * HEAD_DIM, (a + 1) * numHeads * HEAD_DIM), j * numHeads * HEAD_DIM);
				} else {
					for (let i = 0; i < kvHeads * HEAD_DIM; i++) {
						kCand[j * kvHeads * HEAD_DIM + i] = rand() * 0.9;
						vCand[j * kvHeads * HEAD_DIM + i] = rand() * 0.9;
					}
					for (let i = 0; i < numHeads * HEAD_DIM; i++) {
						qCand[j * numHeads * HEAD_DIM + i] = rand() * 0.9;
						gCand[j * numHeads * HEAD_DIM + i] = rand();
					}
				}
			}

			const staged = packKvPositions(kvFormat, kCand, vCand, K, kvHeads, 0);
			const sA = track(makeStorage(device, staged.slotA));
			const sB = track(makeStorage(device, staged.slotB));
			const qB = track(makeStorage(device, qCand));
			const rB = track(makeStorage(device, rCand));
			const skB = track(makeStorage(device, sCand));
			const gB = track(makeStorage(device, gCand));

			const step: InklingKStepAttentionStep = {
				baseSeqLen: curPos,
				numTokens: K,
				window,
				ring,
				numHeads,
				kvHeads,
				relExtent,
			};
			const pBuf = track(makeUniform(device, inklingKStepAttentionParams(step, CHUNK)));
			const acceptState = new Uint32Array(12);
			acceptState[1] = acc; // GPU AcceptState[1] = committed count
			const accBuf = track(makeStorage(device, acceptState));
			const cParams = track(makeUniform(device, inklingKStepStageCommitParams(K, kvHeads, curPos, ring)));

			const attnCall = inklingKStepAttentionCall(
				device,
				kstepPipes,
				{
					params: pBuf,
					q: qB,
					r: rB,
					relTable: relBuf,
					sinks: skB,
					gate: gB,
					commitSlotA: specA,
					commitSlotB: specB,
					stagedSlotA: sA,
					stagedSlotB: sB,
					scratch: kstepScratch,
					out: specOutBuf,
				},
				step,
			);
			const commitCall = inklingKStepStageCommitCall(
				device,
				kstepPipes,
				{
					params: cParams,
					acceptState: accBuf,
					stagedSlotA: sA,
					stagedSlotB: sB,
					commitSlotA: specA,
					commitSlotB: specB,
				},
				kvHeads,
				K,
			);

			const enc = device.createCommandEncoder();
			const pass = enc.beginComputePass();
			attnCall(pass);
			commitCall(pass);
			pass.end();
			device.queue.submit([enc.finish()]);

			const specOut = await readF32(device, specOutBuf, K * numHeads * HEAD_DIM);

			// Now advance serial baseline token-by-token for the `acc` accepted tokens
			for (let j = 0; j < acc; j++) {
				const pos = curPos + j;
				const slot = pos % ring;
				// Copy single accepted token's packed KV into serial ring buffer
				const aWordsPerPos = kvFormat === "f16" ? kvHeads * 64 : kvHeads * 64;
				const bWordsPerPos = kvFormat === "f16" ? kvHeads * 64 : kvHeads * 4;
				device.queue.writeBuffer(serA, slot * aWordsPerPos * 4, toArrayBuffer(staged.slotA.subarray(j * aWordsPerPos, (j + 1) * aWordsPerPos)));
				device.queue.writeBuffer(serB, slot * bWordsPerPos * 4, toArrayBuffer(staged.slotB.subarray(j * bWordsPerPos, (j + 1) * bWordsPerPos)));

				const sStep = { seqLen: pos + 1, window, ring, relExtent };
				const { chunks } = inklingAttentionSpan(sStep, CHUNK);
				const spBuf = track(makeUniform(device, inklingAttentionParams(sStep, kvHeads, CHUNK)));
				const sqBuf = track(makeStorage(device, qCand.subarray(j * numHeads * HEAD_DIM, (j + 1) * numHeads * HEAD_DIM)));
				const srBuf = track(makeStorage(device, rCand.subarray(j * numHeads * D_REL, (j + 1) * numHeads * D_REL)));
				const sskBuf = track(makeStorage(device, sCand.subarray(j * numHeads, (j + 1) * numHeads)));
				const sgBuf = track(makeStorage(device, gCand.subarray(j * numHeads * HEAD_DIM, (j + 1) * numHeads * HEAD_DIM)));

				const sCall = inklingAttentionCall(
					device,
					serialPipes,
					{
						params: spBuf,
						q: sqBuf,
						r: srBuf,
						relTable: relBuf,
						sinks: sskBuf,
						gate: sgBuf,
						slotA: serA,
						slotB: serB,
						scratch: serialScratch,
						out: serOutBuf,
					},
					kvHeads,
					chunks,
				);
				const encS = device.createCommandEncoder();
				const passS = encS.beginComputePass();
				sCall(passS);
				passS.end();
				device.queue.submit([encS.finish()]);

				const serOut = await readF32(device, serOutBuf, numHeads * HEAD_DIM);
				for (let d = 0; d < serOut.length; d++) {
					const diff = Math.abs(specOut[j * numHeads * HEAD_DIM + d]! - serOut[d]!);
					if (!Number.isFinite(diff) || diff > maxErr) maxErr = diff;
				}
			}

			curPos += acc;
			accOff += acc;
		}

		// Compare entire committed ring KV buffers word-for-word (must be 0 diffs!)
		const gotSpecA = await readU32(device, specA, initPacked.slotA.length);
		const gotSerA = await readU32(device, serA, initPacked.slotA.length);
		const gotSpecB = await readU32(device, specB, initPacked.slotB.length);
		const gotSerB = await readU32(device, serB, initPacked.slotB.length);
		let wordDiffs = 0;
		for (let i = 0; i < gotSpecA.length; i++) if (gotSpecA[i] !== gotSerA[i]) wordDiffs++;
		for (let i = 0; i < gotSpecB.length; i++) if (gotSpecB[i] !== gotSerB[i]) wordDiffs++;

		const pass = Number.isFinite(maxErr) && maxErr <= 1e-4 && wordDiffs === 0;
		return {
			name: `closed_loop_3step_spec_commit_${kvFormat}`,
			pass,
			maxAbsErr: maxErr,
			extraDiffs: wordDiffs,
			detail: `3 steps across 1024-ring wrap (acc=3,5,2): attn maxΔ=${maxErr.toExponential(2)}, KV ring wordDiffs=${wordDiffs}`,
		};
	} finally {
		kstepScratch.destroy();
		serialScratch.m.destroy();
		serialScratch.l.destroy();
		serialScratch.o.destroy();
		for (const b of owned) b.destroy();
	}
}

async function run48VisitContextBench(
	device: GPUDevice,
	fillPipe: GPUComputePipeline,
	kvFormat: KvFormat,
	ctx: number,
	kValues: number[],
): Promise<{ rows: BenchRowResult[]; stageCommitP10Ms: number }> {
	const numHeads = 24;
	const kvHeads = 8;
	const slidingVisits = 36;
	const globalVisits = 12;
	const totalVisits = slidingVisits + globalVisits;
	const maxK = 8;
	const baseSeqLen = ctx;

	const kstepPipes = createInklingKStepAttentionPipelines(device, kvFormat, true);
	const serialPipes = createInklingAttentionPipelines(device, numHeads / kvHeads, kvFormat);

	const maxGlobalChunks = Math.ceil((ctx + maxK) / CHUNK) + 1;
	const slidingRing = SLIDING_WINDOW + maxK;
	const kstepScratch = createInklingKStepAttentionScratch(device, numHeads, maxGlobalChunks, maxK);
	const serialScratch = createInklingAttentionScratch(device, numHeads, maxGlobalChunks);
	const owned: GPUBuffer[] = [];
	const track = (b: GPUBuffer) => {
		owned.push(b);
		return b;
	};

	try {
		// Allocate ALL 48 resident visit KV caches (distinct buffers — realistic residency, zero artificial L2 reuse!)
		const makeVisitBufs = (slots: number) => {
			if (kvFormat === "f16") {
				const w = kvSlotWordsF16(slots, kvHeads) * 4;
				return {
					a: track(device.createBuffer({ size: w, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })),
					b: track(device.createBuffer({ size: w, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })),
				};
			}
			return {
				a: track(device.createBuffer({ size: kvCombinedWordsQ8(slots, kvHeads) * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })),
				b: track(device.createBuffer({ size: kvCombinedMetaWordsQ8(slots, kvHeads) * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })),
			};
		};

		const visits: Array<{ isSliding: boolean; a: GPUBuffer; b: GPUBuffer }> = [];
		const initEnc = device.createCommandEncoder();
		for (let v = 0; v < totalVisits; v++) {
			const isSliding = v < slidingVisits;
			const slots = isSliding ? slidingRing : ctx + maxK;
			const bufs = makeVisitBufs(slots);
			fillBufferEntropy(device, fillPipe, initEnc, bufs.a, kvFormat === "f16" ? 1 : 0, 1000 + v * 7, owned);
			fillBufferEntropy(device, fillPipe, initEnc, bufs.b, kvFormat === "f16" ? 1 : 2, 2000 + v * 11, owned);
			visits.push({ isSliding, ...bufs });
		}
		const staged = makeVisitBufs(maxK);
		fillBufferEntropy(device, fillPipe, initEnc, staged.a, kvFormat === "f16" ? 1 : 0, 9991, owned);
		fillBufferEntropy(device, fillPipe, initEnc, staged.b, kvFormat === "f16" ? 1 : 2, 9992, owned);
		device.queue.submit([initEnc.finish()]);
		await device.queue.onSubmittedWorkDone();

		// Shared query / relTable / sinks / gate / out scratch
		const rand = makeRng(ctx * 31 + (kvFormat === "f16" ? 1 : 2));
		const qData = Float32Array.from({ length: maxK * numHeads * HEAD_DIM }, () => rand() * 0.25);
		const rData = Float32Array.from({ length: maxK * numHeads * D_REL }, () => rand() * 0.15);
		const sinkData = Float32Array.from({ length: maxK * numHeads }, () => rand() * 0.2);
		const gateData = Float32Array.from({ length: maxK * numHeads * HEAD_DIM }, () => rand());
		const qBuf = track(makeStorage(device, qData));
		const rBuf = track(makeStorage(device, rData));
		const relBuf = track(makeStorage(device, Float32Array.from({ length: REL_EXTENT * D_REL }, () => rand() * 0.1)));
		const sinksBuf = track(makeStorage(device, sinkData));
		const gateBuf = track(makeStorage(device, gateData));

		// Also measure 48-visit GPU-resident stageCommit latency
		const accState = new Uint32Array(12);
		accState[1] = 6;
		const accBuf = track(makeStorage(device, accState));
		const scSlidingParams = track(makeUniform(device, inklingKStepStageCommitParams(maxK, kvHeads, baseSeqLen, slidingRing)));
		const scGlobalParams = track(makeUniform(device, inklingKStepStageCommitParams(maxK, kvHeads, baseSeqLen, 0)));
		const stageCommitCalls = visits.map((v) =>
			inklingKStepStageCommitCall(
				device,
				kstepPipes,
				{
					params: v.isSliding ? scSlidingParams : scGlobalParams,
					acceptState: accBuf,
					stagedSlotA: staged.a,
					stagedSlotB: staged.b,
					commitSlotA: v.a,
					commitSlotB: v.b,
				},
				kvHeads,
				maxK,
			),
		);
		const scSamples: number[] = [];
		for (let r = 0; r < 6; r++) {
			const ms = await timePassMs(device, (pass) => {
				for (const c of stageCommitCalls) c(pass);
			});
			if (r >= 2) scSamples.push(ms);
		}
		const stageCommitP10Ms = p10(scSamples);
		// Preserve committed history and populate every candidate for both attention paths.
		accState[1] = maxK;
		device.queue.writeBuffer(accBuf, 0, accState);
		await timePassMs(device, (pass) => { for (const c of stageCommitCalls) c(pass); });

		const uniqueKvBytes = visits.reduce((bytes, v) => bytes + v.a.size + v.b.size, 0) + staged.a.size + staged.b.size;
		const uniqueKvMB = uniqueKvBytes / 1e6;

		const rows: BenchRowResult[] = [];
		for (const K of kValues) {
			const width = numHeads * HEAD_DIM;
			const output = (values: number) => track(device.createBuffer({ size: values * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST }));
			const serialOutputs = visits.map(() => Array.from({ length: K }, () => output(width)));
			const batchedOutputs = visits.map(() => output(K * width));
			// Pre-build bind groups for: (1) K x serial b=1, (2) Batched tileK=4, (3) Batched tileK=8
			const serCalls: Array<(pass: GPUComputePassEncoder) => void> = [];
			for (let k = 0; k < K; k++) {
				const q = track(makeStorage(device, qData.subarray(k * width, (k + 1) * width)));
				const r = track(makeStorage(device, rData.subarray(k * numHeads * D_REL, (k + 1) * numHeads * D_REL)));
				const sinks = track(makeStorage(device, sinkData.subarray(k * numHeads, (k + 1) * numHeads)));
				const gate = track(makeStorage(device, gateData.subarray(k * width, (k + 1) * width)));
				const seqLen = baseSeqLen + k + 1;
				const pSl = track(makeUniform(device, inklingAttentionParams({ seqLen, window: SLIDING_WINDOW, ring: slidingRing }, kvHeads, CHUNK)));
				const pGl = track(makeUniform(device, inklingAttentionParams({ seqLen, window: 0, ring: 0 }, kvHeads, CHUNK)));
				const cSl = inklingAttentionSpan({ seqLen, window: SLIDING_WINDOW, ring: slidingRing }, CHUNK).chunks;
				const cGl = inklingAttentionSpan({ seqLen, window: 0, ring: 0 }, CHUNK).chunks;
				for (const [visit, v] of visits.entries()) {
					serCalls.push(
						inklingAttentionCall(
							device,
							serialPipes,
							{
								params: v.isSliding ? pSl : pGl,
								q,
								r,
								relTable: relBuf,
								sinks,
								gate,
								slotA: v.a,
								slotB: v.b,
								scratch: serialScratch,
								out: serialOutputs[visit]![k]!,
							},
							kvHeads,
							v.isSliding ? cSl : cGl,
						),
					);
				}
			}

			const buildBatched = (tileK: KStepAttnTile) => {
				const slStep: InklingKStepAttentionStep = {
					baseSeqLen,
					numTokens: K,
					window: SLIDING_WINDOW,
					ring: slidingRing,
					numHeads,
					kvHeads,
					relExtent: REL_EXTENT,
				};
				const glStep: InklingKStepAttentionStep = {
					baseSeqLen,
					numTokens: K,
					window: 0,
					ring: 0,
					numHeads,
					kvHeads,
					relExtent: REL_EXTENT,
				};
				const pSl = track(makeUniform(device, inklingKStepAttentionParams(slStep, CHUNK)));
				const pGl = track(makeUniform(device, inklingKStepAttentionParams(glStep, CHUNK)));
				return visits.map((v, visit) =>
					inklingKStepAttentionCall(
						device,
						kstepPipes,
						{
							params: v.isSliding ? pSl : pGl,
							q: qBuf,
							r: rBuf,
							relTable: relBuf,
							sinks: sinksBuf,
							gate: gateBuf,
							commitSlotA: v.a,
							commitSlotB: v.b,
							stagedSlotA: staged.a,
							stagedSlotB: staged.b,
							scratch: kstepScratch,
							out: batchedOutputs[visit]!,
						},
						v.isSliding ? slStep : glStep,
						{ tileK, chunk: CHUNK },
					),
				);
			};

			const bat4Calls = buildBatched(4);
			const bat8Calls = buildBatched(8);
			// Untimed readback verifies the exact full-size fixtures used below.
			await timePassMs(device, (pass) => { for (const c of serCalls) c(pass); });
			const reference = await Promise.all(serialOutputs.map((tokens) => Promise.all(tokens.map((b) => readF32(device, b, width)))));
			let pairedMaxAbsErr = 0;
			let pairedValues = 0;
			for (const calls of [bat4Calls, bat8Calls]) {
				const enc = device.createCommandEncoder();
				for (const b of batchedOutputs) enc.clearBuffer(b);
				const pass = enc.beginComputePass();
				for (const c of calls) c(pass);
				pass.end();
				device.queue.submit([enc.finish()]);
				for (let visit = 0; visit < visits.length; visit++) {
					const actual = await readF32(device, batchedOutputs[visit]!, K * width);
					for (let k = 0; k < K; k++) for (let d = 0; d < width; d++) {
						const expected = reference[visit]![k]![d]!;
						const value = actual[k * width + d]!;
						if (!Number.isFinite(value) || !Number.isFinite(expected)) throw new Error("Non-finite paired benchmark output");
						pairedMaxAbsErr = Math.max(pairedMaxAbsErr, Math.abs(value - expected));
						pairedValues++;
					}
				}
			}
			if (pairedMaxAbsErr > 1e-4) throw new Error(`Paired benchmark output mismatch: ${pairedMaxAbsErr}`);

			// One warmup and four interleaved rounds using the validated identical inputs.
			const serMs: number[] = [];
			const b4Ms: number[] = [];
			const b8Ms: number[] = [];
			for (let r = 0; r < 5; r++) {
				const tSer = await timePassMs(device, (pass) => {
					for (const c of serCalls) c(pass);
				});
				const tB4 = await timePassMs(device, (pass) => {
					for (const c of bat4Calls) c(pass);
				});
				const tB8 = await timePassMs(device, (pass) => {
					for (const c of bat8Calls) c(pass);
				});
				if (r >= 1) {
					serMs.push(tSer);
					b4Ms.push(tB4);
					b8Ms.push(tB8);
				}
			}

			const serialP10Ms = p10(serMs);
			const serialMedMs = median(serMs);
			const batchedTile4P10Ms = p10(b4Ms);
			const batchedTile4MedMs = median(b4Ms);
			const batchedTile8P10Ms = p10(b8Ms);
			const batchedTile8MedMs = median(b8Ms);
			const bestTile: KStepAttnTile = batchedTile8P10Ms <= batchedTile4P10Ms ? 8 : 4;
			const bestP10Ms = Math.min(batchedTile4P10Ms, batchedTile8P10Ms);

			rows.push({
				label: `${kvFormat.toUpperCase()} ctx=${ctx} K=${K}`,
				kvFormat,
				ctx,
				k: K,
				serialP10Ms,
				serialMedMs,
				batchedTile4P10Ms,
				batchedTile4MedMs,
				batchedTile8P10Ms,
				batchedTile8MedMs,
				bestP10Ms,
				bestTile,
				speedupP10: serialP10Ms / Math.max(bestP10Ms, 1e-6),
				msPerTokP10: bestP10Ms / K,
				uniqueKvMB,
				effGBs: (uniqueKvBytes / 1e9) / (bestP10Ms / 1e3),
				pairedMaxAbsErr,
				pairedValues,
			});
		}

		return { rows, stageCommitP10Ms };
	} finally {
		kstepScratch.destroy();
		serialScratch.m.destroy();
		serialScratch.l.destroy();
		serialScratch.o.destroy();
		for (const b of owned) b.destroy();
	}
}

function el<K extends keyof HTMLElementTagNameMap>(
	tag: K,
	attrs: Record<string, string> = {},
	text?: string,
): HTMLElementTagNameMap[K] {
	const node = document.createElement(tag);
	for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
	if (text !== undefined) node.textContent = text;
	return node;
}

function renderSummary(root: HTMLElement, status: HTMLElement, summary: BenchSummary): void {
	const { adapter, streamingCeilingGBs, parity, parityPassed, benchmarks, stageCommit48Ms, gpuLifecycle, gpuErrors, ok } = summary;
	const f16_4k_k8 = benchmarks.find((r) => r.kvFormat === "f16" && r.ctx === 4096 && r.k === 8);
	const q8_4k_k8 = benchmarks.find((r) => r.kvFormat === "q8" && r.ctx === 4096 && r.k === 8);
	const f16_16k_k8 = benchmarks.find((r) => r.kvFormat === "f16" && r.ctx === 16384 && r.k === 8);

	status.className = ok ? "sub" : "sub fail";
	status.textContent = `${adapter.vendor} / ${adapter.architecture} · ${parityPassed}/${parity.length} Parity ${ok ? "PASS" : "FAIL"} · Stream ${streamingCeilingGBs.toFixed(0)} GB/s · Devices ${gpuLifecycle.devicesCreated}/${gpuLifecycle.devicesDestroyed} · GPU errs=${gpuErrors.length}`;

	const cards = el("div", { class: "cards" });
	const addCard = (label: string, val: string, detail: string, cls: string) => {
		const c = el("div", { class: "card" });
		c.append(el("div", { class: "label" }, label), el("div", { class: `val ${cls}` }, val), el("div", { class: "detail" }, detail));
		cards.append(c);
	};
	addCard("Exactness & Ring Commit", `${parityPassed}/${parity.length} ${ok ? "PASS" : "FAIL"}`, "FP64 ref + 3-step 0-word-diff", ok ? "ok" : "fail");
	if (f16_4k_k8) {
		addCard("48v f16 ctx=4K (K=8)", `${f16_4k_k8.bestP10Ms.toFixed(2)} ms`, `${f16_4k_k8.serialP10Ms.toFixed(2)} ms → ${f16_4k_k8.speedupP10.toFixed(2)}x (${f16_4k_k8.msPerTokP10.toFixed(2)} ms/tok)`, "ok");
	}
	if (q8_4k_k8) {
		addCard("48v Q8 ctx=4K (K=8)", `${q8_4k_k8.bestP10Ms.toFixed(2)} ms`, `${q8_4k_k8.serialP10Ms.toFixed(2)} ms → ${q8_4k_k8.speedupP10.toFixed(2)}x (${q8_4k_k8.msPerTokP10.toFixed(2)} ms/tok)`, "ok");
	}
	if (f16_16k_k8) {
		addCard("48v f16 ctx=16K (K=8)", `${f16_16k_k8.bestP10Ms.toFixed(2)} ms`, `${f16_16k_k8.serialP10Ms.toFixed(2)} ms → ${f16_16k_k8.speedupP10.toFixed(2)}x · ${f16_16k_k8.effGBs.toFixed(0)} GB/s`, "ok");
	}
	root.append(cards);

	const bTable = el("table");
	const bHead = el("thead");
	const bHr = el("tr");
	for (const h of ["48-Visit Workload", "Serial K×b1 (p10)", "Batched t4 (p10)", "Batched t8 (p10)", "Best speedup", "ms/tok", "Eff GB/s", "Paired maxΔ"]) {
		bHr.append(el("th", {}, h));
	}
	bHead.append(bHr);
	const bBody = el("tbody");
	for (const r of benchmarks) {
		const tr = el("tr");
		tr.append(
			el("td", {}, r.label),
			el("td", {}, `${r.serialP10Ms.toFixed(2)} ms`),
			el("td", {}, `${r.batchedTile4P10Ms.toFixed(2)} ms`),
			el("td", {}, `${r.batchedTile8P10Ms.toFixed(2)} ms`),
			el("td", { class: "ok" }, `${r.speedupP10.toFixed(2)}x`),
			el("td", {}, `${r.msPerTokP10.toFixed(2)} ms`),
			el("td", {}, `${r.effGBs.toFixed(0)} GB/s`),
			el("td", {}, r.pairedMaxAbsErr === undefined ? "n/a" : r.pairedMaxAbsErr.toExponential(2)),
		);
		bBody.append(tr);
	}
	bTable.append(bHead, bBody);

	const wrap1 = el("div", { class: "table-wrap" });
	wrap1.append(bTable);

	const pGrid = el("div", { class: "parity-grid" });
	for (const p of parity) {
		const item = el("div", { class: "parity-item" });
		item.append(
			el("span", { class: "parity-name" }, p.name),
			el("span", { class: "parity-detail" }, p.detail),
			el("span", { class: p.pass ? "ok" : "fail" }, p.pass ? "PASS" : "FAIL"),
		);
		pGrid.append(item);
	}

	root.append(
		wrap1,
		pGrid,
		el("div", { class: "foot" }, `${benchmarks.reduce((n, r) => n + (r.pairedValues ?? 0), 0).toLocaleString()} untimed paired values checked across all 48 visits. StageCommit p10: f16=${stageCommit48Ms.f16P10Ms.toFixed(3)} ms, Q8=${stageCommit48Ms.q8P10Ms.toFixed(3)} ms · ${summary.note}`),
	);
}

async function main(): Promise<void> {
	const root = document.getElementById("app")!;
	const status = el("div", { class: "sub" }, "Initializing Chrome WebGPU adapter...");
	root.replaceChildren(
		el("h1", {}, "Inkling 2 Mini — Batched K=1..8 Dual-Source Staged-KV Flash-Decoding"),
		status,
	);

	if (new URLSearchParams(window.location.search).get("view") === "result") {
		try {
			const res = await fetch("./result", { cache: "no-store" });
			const saved = (await res.json()) as BenchSummary | null;
			if (!saved || !Array.isArray(saved.benchmarks) || !Array.isArray(saved.parity)) {
				status.textContent = "No completed WebGPU run cached yet — open / to execute live verification.";
				return;
			}
			renderSummary(root, status, saved);
		} catch (err: unknown) {
			status.className = "sub fail";
			status.textContent = `Failed to load saved result: ${err instanceof Error ? err.message : String(err)}`;
		}
		return;
	}

	let devicesCreated = 0;
	let devicesDestroyed = 0;
	const gpuErrors: string[] = [];

	const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
	if (!adapter) {
		status.className = "sub fail";
		status.textContent = "FAIL: No WebGPU adapter available.";
		return;
	}
	const info = adapter.info;
	const hasSubgroups = adapter.features.has("subgroups");
	const hasTimestamp = adapter.features.has("timestamp-query");
	if (!hasTimestamp) {
		status.className = "sub fail";
		status.textContent = "FAIL: WebGPU timestamp-query feature required for real GPU timing.";
		return;
	}

	const requiredFeatures: GPUFeatureName[] = ["timestamp-query"];
	if (hasSubgroups) requiredFeatures.push("subgroups");
	const device = await adapter.requestDevice({
		requiredFeatures,
		requiredLimits: {
			maxBufferSize: adapter.limits.maxBufferSize,
			maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
		},
	});
	devicesCreated++;
	device.addEventListener("uncapturederror", (ev: Event) => {
		const e = ev as GPUUncapturedErrorEvent;
		gpuErrors.push(e.error?.message || String(e.error));
	});

	const releaseDevice = () => {
		if (devicesDestroyed < devicesCreated) {
			device.destroy();
			devicesDestroyed++;
		}
	};

	try {
		status.textContent = "Step 1/3: Measuring same-page streaming memory ceiling & running 10 strict FP64 parity tests...";
		const fillPipe = device.createComputePipeline({
			layout: "auto",
			compute: { module: device.createShaderModule({ code: FILL_ENTROPY_WGSL }), entryPoint: "main" },
		});
		const streamingCeilingGBs = await measureStreamingCeilingGBs(device, fillPipe);

		const parity: ParityCaseResult[] = [];
		const cases: Array<Parameters<typeof runSingleParityCase>[1]> = [
			{
				name: "1_f16_sliding_1024_ring_evict_K8_sg",
				kvFormat: "f16",
				step: { baseSeqLen: 1024, numTokens: 8, window: 1024, ring: 1024, numHeads: 24, kvHeads: 8, relExtent: 1024 },
				tileK: 8,
				useSubgroups: true,
				seed: 101,
				tol: 5e-5,
			},
			{
				name: "2_q8_sliding_2xwrap_evict_K8_sg",
				kvFormat: "q8",
				step: { baseSeqLen: 2050, numTokens: 8, window: 1024, ring: 1024, numHeads: 24, kvHeads: 8, relExtent: 1024 },
				tileK: 8,
				useSubgroups: true,
				seed: 102,
				tol: 5e-5,
			},
			{
				name: "3_f16_global_4k_splitk_K8_tile8_sg",
				kvFormat: "f16",
				step: { baseSeqLen: 4096, numTokens: 8, window: 0, ring: 0, numHeads: 24, kvHeads: 8, relExtent: 1024 },
				tileK: 8,
				useSubgroups: true,
				seed: 103,
				tol: 5e-5,
			},
			{
				name: "4_q8_global_4k_splitk_K8_tile4_sg",
				kvFormat: "q8",
				step: { baseSeqLen: 4096, numTokens: 8, window: 0, ring: 0, numHeads: 24, kvHeads: 8, relExtent: 1024 },
				tileK: 4,
				useSubgroups: true,
				seed: 104,
				tol: 5e-5,
			},
			{
				name: "5_f16_partial_K5_workgroup_fallback",
				kvFormat: "f16",
				step: { baseSeqLen: 311, numTokens: 5, window: 256, ring: 256, numHeads: 6, kvHeads: 2, relExtent: 128 },
				tileK: 8,
				useSubgroups: false,
				seed: 105,
				tol: 5e-5,
			},
			{
				name: "6_q8_partial_K3_workgroup_fallback",
				kvFormat: "q8",
				step: { baseSeqLen: 311, numTokens: 3, window: 0, ring: 0, numHeads: 6, kvHeads: 2, relExtent: 128 },
				tileK: 4,
				useSubgroups: false,
				seed: 106,
				tol: 5e-5,
			},
			{
				name: "7_f16_cold_start_baseSeqLen0_K6",
				kvFormat: "f16",
				step: { baseSeqLen: 0, numTokens: 6, window: 0, ring: 0, numHeads: 24, kvHeads: 8, relExtent: 1024 },
				tileK: 8,
				useSubgroups: true,
				seed: 107,
				tol: 5e-5,
			},
			{
				name: "8_f16_tiny_window_lt_K",
				kvFormat: "f16",
				step: { baseSeqLen: 10, numTokens: 8, window: 4, ring: 4, numHeads: 6, kvHeads: 2, relExtent: 4 },
				tileK: 8,
				useSubgroups: true,
				seed: 108,
				tol: 5e-5,
			},
			{
				name: "9_f16_zerocopy_ring1032_stagedInCommit_K8",
				kvFormat: "f16",
				step: { baseSeqLen: 2050, numTokens: 8, window: 1024, ring: 1032, numHeads: 24, kvHeads: 8, relExtent: 1024, stagedInCommit: true },
				tileK: 8,
				useSubgroups: true,
				seed: 109,
				tol: 5e-5,
			},
			{
				name: "10_q8_zerocopy_ring1032_stagedInCommit_K8",
				kvFormat: "q8",
				step: { baseSeqLen: 2050, numTokens: 8, window: 1024, ring: 1032, numHeads: 24, kvHeads: 8, relExtent: 1024, stagedInCommit: true },
				tileK: 4,
				useSubgroups: true,
				seed: 110,
				tol: 5e-5,
			},
		];
		for (const c of cases) parity.push(await runSingleParityCase(device, c));
		parity.push(await runClosedLoopSpecTest(device, "f16", 201));
		parity.push(await runClosedLoopSpecTest(device, "q8", 202));

		status.textContent = "Step 2/3: Running paired interleaved 48-visit f16 KV benchmark (ctx=1024, 4096, 16384)...";
		const benchmarks: BenchRowResult[] = [];
		const f16_1k = await run48VisitContextBench(device, fillPipe, "f16", 1024, [4, 8]);
		const f16_4k = await run48VisitContextBench(device, fillPipe, "f16", 4096, [4, 8]);
		const f16_16k = await run48VisitContextBench(device, fillPipe, "f16", 16384, [8]);
		benchmarks.push(...f16_1k.rows, ...f16_4k.rows, ...f16_16k.rows);

		status.textContent = "Step 3/3: Running paired interleaved 48-visit Q8 KV benchmark (ctx=1024, 4096, 16384)...";
		const q8_1k = await run48VisitContextBench(device, fillPipe, "q8", 1024, [4, 8]);
		const q8_4k = await run48VisitContextBench(device, fillPipe, "q8", 4096, [4, 8]);
		const q8_16k = await run48VisitContextBench(device, fillPipe, "q8", 16384, [8]);
		benchmarks.push(...q8_1k.rows, ...q8_4k.rows, ...q8_16k.rows);

		releaseDevice();

		const parityPassed = parity.filter((p) => p.pass).length;
		const ok = parityPassed === parity.length && gpuErrors.length === 0 && devicesCreated === devicesDestroyed;
		const summary: BenchSummary = {
			ok,
			adapter: { vendor: info.vendor, architecture: info.architecture, subgroups: hasSubgroups, timestampQuery: hasTimestamp },
			streamingCeilingGBs,
			parity,
			parityPassed,
			parityTotal: parity.length,
			benchmarks,
			stageCommit48Ms: { f16P10Ms: f16_4k.stageCommitP10Ms, q8P10Ms: q8_4k.stageCommitP10Ms },
			gpuLifecycle: { devicesCreated, devicesDestroyed },
			gpuErrors,
			note: "Synthetic-KV 48-visit attention timing (36 sliding window1024/ring1032 + 12 global, 24Q/8KV). All visits/tokens validated before timing; best of tile4/8. Eff GB/s divides resident KV bytes by elapsed time, not measured DRAM traffic. Not full-model throughput or perplexity.",
		};

		renderSummary(root, status, summary);

		await fetch("./done", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify(summary),
		});
	} catch (err: unknown) {
		releaseDevice();
		const msg = err instanceof Error ? err.stack || err.message : String(err);
		status.className = "sub fail";
		status.textContent = `RUN FAILED: ${err instanceof Error ? err.message : String(err)}`;
		await fetch("./done", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify({ ok: false, error: msg, gpuLifecycle: { devicesCreated, devicesDestroyed }, gpuErrors }),
		});
	}
}

main();
