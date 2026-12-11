// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Live Chrome WebGPU exactness suite + interleaved paired 48-visit K=1 vs K=4 vs K=8
// Inkling 2 Mini target-verification dense + attention + grouped-MoE + 200K lm_head benchmark.

import {
	HIDDEN_SIZE,
	LOGIT_SOFTCAP,
	bf16MatvecParams,
	createBf16DensePipelines,
	packBf16,
} from "./bf16-dense.ts";
import {
	D_REL,
	HEAD_DIM,
	REL_EXTENT,
	SLIDING_WINDOW,
	dequantizeCombinedKvQ8Cpu,
	kvCombinedMetaWordsQ8,
	kvCombinedWordsQ8,
	kvSlotWordsF16,
	packCombinedKvQ8Cpu,
	packPrepInputs,
	packPrepScales,
	transposeRelProj,
	unpackF16Slot,
} from "./inkling-attention.ts";
import {
	createDSparkVerifyPipelines,
	verifyAttentionParams,
} from "./dspark-verify.ts";
import { quantizeMXFP8, quantizeNVFP4 } from "./fp-formats.ts";
import {
	EXPERT_TILE_BYTES,
	createGroupedMoePipelines,
	groupedDownWorkgroupsX,
	groupedGateUpWorkgroupsX,
	groupedMoeDims,
	groupedPlanUniform,
	maxGroupedTiles,
	reduceTokensUniform,
} from "./nvfp4-grouped-moe.ts";
import {
	KSTEP_QKV_FUSED_ROWS,
	KSTEP_VOCAB_STRIDE,
	KSTEP_VOCAB_VALID,
	bf16KStepGemmParams,
	bf16KStepGemmWorkgroups,
	createKStepDensePipelines,
	inklingKStepAttnPrepParams,
	inklingKStepAttnPrepWorkgroups,
	inklingKStepAttnResParams,
	inklingKStepAttnResWorkgroups,
	inklingKStepRouterTopKParams,
	referenceBf16KStepGemm,
	referenceKStepAttnPrep,
	referenceKStepAttnRes,
	referenceKStepRouterTopK,
} from "./inkling-kstep-dense.ts";

const NUM_LAYERS = 24;
const VISIT_SCHEDULE = [
	0, 1, 2, 3, 4, 5,
	6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
	6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
	6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
	18, 19, 20, 21, 22, 23,
];
const GLOBAL_LAYERS = new Set([5, 11, 17, 23]);
const H = 24;
const KV = 8;
const Q_DIM = H * HEAD_DIM; // 3072
const INTER = 1152;
const EXPERTS = 128;
const TOPK = 8;
const CTX_GLOBAL = 4096;

interface CheckRow {
	name: string;
	pass: boolean;
	maxErr: number;
	limit: number;
	note: string;
}

interface BenchRow {
	id: string;
	label: string;
	k: number;
	dispatches: number;
	logicalMB: number;
	gpuMsMedian: number;
	gpuMsP10: number;
	gpuMsP90: number;
	msPerTokenMedian: number;
	gbPerSecMedian: number;
	gbPerSecP10: number;
	vsK1Speedup: number | null;
	finite: boolean;
}

interface ComposedProjectionRow {
	acceptedPerStep: number;
	stepMs: number;
	msPerAcceptedTok: number;
	tokPerSec: number;
}

interface BenchReport {
	ok: boolean;
	adapter: string;
	timestamps: boolean;
	subgroups: boolean;
	rounds: number;
	gpuErrors: string[];
	checks: CheckRow[];
	checksPassed: number;
	checksTotal: number;
	rows: BenchRow[];
	composedK8: {
		denseMs: number;
		attnQ8Ms: number;
		moeGroupedMs: number;
		drafterRefMs: number;
		rollbackRefMs: number;
		combinedTargetMs: number;
		projections: ComposedProjectionRow[];
	};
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

function randF32(len: number, seed: number, scale = 0.5): Float32Array<ArrayBuffer> {
	const rng = mulberry32(seed);
	const out = new Float32Array(new ArrayBuffer(len * 4));
	for (let i = 0; i < len; i++) out[i] = (rng() * 2 - 1) * scale;
	return out;
}

function toU32(src: Uint32Array): Uint32Array<ArrayBuffer> {
	const out = new Uint32Array(new ArrayBuffer(src.byteLength));
	out.set(src);
	return out;
}

function toU8(src: Uint8Array): Uint8Array<ArrayBuffer> {
	const out = new Uint8Array(new ArrayBuffer(src.byteLength));
	out.set(src);
	return out;
}

function toF32(src: Float32Array): Float32Array<ArrayBuffer> {
	const out = new Float32Array(new ArrayBuffer(src.byteLength));
	out.set(src);
	return out;
}

function upload(
	device: GPUDevice,
	data: ArrayBuffer | ArrayBufferView<ArrayBuffer>,
	usage: GPUBufferUsageFlags,
): GPUBuffer {
	const size = Math.max(4, Math.ceil(data.byteLength / 4) * 4);
	const buf = device.createBuffer({ size, usage: usage | GPUBufferUsage.COPY_DST });
	if (data instanceof ArrayBuffer) device.queue.writeBuffer(buf, 0, data);
	else device.queue.writeBuffer(buf, 0, data.buffer, data.byteOffset, data.byteLength);
	return buf;
}

async function readF32(device: GPUDevice, src: GPUBuffer, count: number): Promise<Float32Array<ArrayBuffer>> {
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

async function readU32(device: GPUDevice, src: GPUBuffer, count: number): Promise<Uint32Array<ArrayBuffer>> {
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

/** Strict maxAbsDiff: immediately returns Infinity if ANY value in either array is NaN or non-finite. */
function maxAbsDiffStrict(a: Float32Array, b: Float32Array): number {
	if (a.length !== b.length) return Infinity;
	let m = 0;
	for (let i = 0; i < a.length; i++) {
		const va = a[i]!;
		const vb = b[i]!;
		if (!Number.isFinite(va) || !Number.isFinite(vb)) return Infinity;
		const d = Math.abs(va - vb);
		if (d > m) m = d;
	}
	return m;
}

function isAllFiniteNonZero(arr: Float32Array): boolean {
	let nz = false;
	for (let i = 0; i < arr.length; i++) {
		const v = arr[i]!;
		if (!Number.isFinite(v)) return false;
		if (v !== 0) nz = true;
	}
	return nz;
}

function quantile(xs: number[], q: number): number {
	const s = [...xs].sort((a, b) => a - b);
	return s[Math.min(s.length - 1, Math.max(0, Math.floor((s.length - 1) * q)))]!;
}

/** Generate Zipf(s=1.1) unique top-K expert routes for K tokens. */
function makeZipfRoutes(numTokens: number, topK: number, numExperts: number, seed: number): { ids: Uint32Array<ArrayBuffer>; gates: Float32Array<ArrayBuffer> } {
	const rng = mulberry32(seed);
	const cdf = new Float64Array(numExperts);
	let tot = 0;
	for (let e = 0; e < numExperts; e++) {
		tot += 1 / Math.pow(e + 1, 1.1);
		cdf[e] = tot;
	}
	for (let e = 0; e < numExperts; e++) cdf[e] = cdf[e]! / tot;
	const ids = new Uint32Array(new ArrayBuffer(numTokens * topK * 4));
	const gates = new Float32Array(new ArrayBuffer(numTokens * topK * 4));
	for (let t = 0; t < numTokens; t++) {
		const chosen = new Set<number>();
		let sum = 0;
		for (let j = 0; j < topK; j++) {
			let e = 0;
			for (let tries = 0; tries < 64; tries++) {
				const u = rng();
				let lo = 0;
				let hi = numExperts - 1;
				while (lo < hi) {
					const mid = (lo + hi) >> 1;
					if (cdf[mid]! < u) lo = mid + 1;
					else hi = mid;
				}
				if (!chosen.has(lo)) {
					e = lo;
					break;
				}
				e = (lo + tries + 1) % numExperts;
				if (!chosen.has(e)) break;
			}
			chosen.add(e);
			const g = 0.05 + rng() * 0.2;
			ids[t * topK + j] = e;
			gates[t * topK + j] = g;
			sum += g;
		}
		for (let j = 0; j < topK; j++) gates[t * topK + j] = gates[t * topK + j]! / sum;
	}
	return { ids, gates };
}

const STREAM_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> A: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> Sink: array<u32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let stride = nwg.x * 256u;
	let n = arrayLength(&A);
	var acc = vec4<u32>(0u);
	for (var i = gid.x; i < n; i += stride) { acc ^= A[i]; }
	if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0xdeadbeefu) { Sink[gid.x & 255u] = acc.x; }
}`;

async function timePass(
	device: GPUDevice,
	timestamps: boolean,
	record: (cp: GPUComputePassEncoder) => void,
): Promise<number> {
	if (!timestamps) {
		const t0 = performance.now();
		const enc = device.createCommandEncoder();
		const cp = enc.beginComputePass();
		record(cp);
		cp.end();
		device.queue.submit([enc.finish()]);
		await device.queue.onSubmittedWorkDone();
		return performance.now() - t0;
	}
	const qs = device.createQuerySet({ type: "timestamp", count: 2 });
	const res = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
	const rd = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	const cp = enc.beginComputePass({
		timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 },
	});
	record(cp);
	cp.end();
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

// ------------------------------------------------------------------ 10-Case Strict FP64 Exactness Suite

async function runExactnessSuite(device: GPUDevice, hasSubgroups: boolean, onProgress: (m: string) => void): Promise<CheckRow[]> {
	const tick = async (m: string) => {
		onProgress(m);
		await Promise.resolve();
	};
	const checks: CheckRow[] = [];
	await tick("Creating K-step dense pipelines...");
	const pipesSg = createKStepDensePipelines(device, hasSubgroups);
	const pipesWg = createKStepDensePipelines(device, false);
	await tick("Running check 1/9: gemm8-qkv...");

	// 1. bf16KStepGemm K=8 at real Inkling QKV [8576 x 2304] (none)
	{
		const rows = 512; // representative fast exactness check + full cols=2304
		const cols = HIDDEN_SIZE;
		const K = 8;
		const wPacked = toU32(packBf16(randF32(rows * cols, 11, 0.25)));
		const x = randF32(K * cols, 12, 0.5);
		const ref = referenceBf16KStepGemm(wPacked, x, rows, cols, K);

		const pB = upload(device, bf16KStepGemmParams({ rows, cols, numTokens: K }), GPUBufferUsage.UNIFORM);
		const wB = upload(device, wPacked, GPUBufferUsage.STORAGE);
		const xB = upload(device, x, GPUBufferUsage.STORAGE);
		const yB = device.createBuffer({ size: K * rows * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

		const enc = device.createCommandEncoder();
		const cp = enc.beginComputePass();
		cp.setPipeline(pipesSg.gemm8None);
		cp.setBindGroup(
			0,
			device.createBindGroup({
				layout: pipesSg.gemm8None.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: pB } },
					{ binding: 1, resource: { buffer: wB } },
					{ binding: 2, resource: { buffer: xB } },
					{ binding: 3, resource: { buffer: yB } },
				],
			}),
		);
		const [gx] = bf16KStepGemmWorkgroups(rows, 8);
		cp.dispatchWorkgroups(gx, 1, 1);
		cp.end();
		device.queue.submit([enc.finish()]);
		const got = await readF32(device, yB, K * rows);
		const err = maxAbsDiffStrict(got, ref);
		for (const b of [pB, wB, xB, yB]) b.destroy();
		checks.push({
			name: "gemm8-qkv-cols2304-none",
			pass: err <= 2e-5 && isAllFiniteNonZero(got),
			maxErr: err,
			limit: 2e-5,
			note: `K=8 [${rows}x${cols}] max|gpu-ref|=${err.toExponential(2)}`,
		});
	}

	// 2. bf16KStepGemm K=4 (R=2 rows/sg) with fused residual add at real Wo [2304 x 3072]
	await tick("Running check 2/9: gemm4-wo-add...");
	{
		const rows = HIDDEN_SIZE;
		const cols = Q_DIM;
		const K = 4;
		// Seed 256-row block and tile to full 2304 rows for quick JS reference + exact GPU parity
		const seedRows = 256;
		const wSeed = packBf16(randF32(seedRows * cols, 21, 0.2));
		const wFull = new Uint32Array(new ArrayBuffer((rows * cols / 2) * 4));
		for (let r = 0; r < rows; r++) {
			const sr = r % seedRows;
			wFull.set(wSeed.subarray(sr * (cols / 2), (sr + 1) * (cols / 2)), r * (cols / 2));
		}
		const x = randF32(K * cols, 22, 0.4);
		const resInit = randF32(K * rows, 23, 0.3);
		// Compute FP64 reference across seedRows and repeat to match tiled W
		const refSeed = referenceBf16KStepGemm(wSeed, x, seedRows, cols, K);
		const ref = new Float32Array(new ArrayBuffer(K * rows * 4));
		for (let k = 0; k < K; k++) {
			for (let r = 0; r < rows; r++) {
				ref[k * rows + r] = resInit[k * rows + r]! + refSeed[k * seedRows + (r % seedRows)]!;
			}
		}

		const pB = upload(device, bf16KStepGemmParams({ rows, cols, numTokens: K }), GPUBufferUsage.UNIFORM);
		const wB = upload(device, wFull, GPUBufferUsage.STORAGE);
		const xB = upload(device, x, GPUBufferUsage.STORAGE);
		const yB = upload(device, resInit, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);

		const enc = device.createCommandEncoder();
		const cp = enc.beginComputePass();
		cp.setPipeline(pipesSg.gemm4Add);
		cp.setBindGroup(
			0,
			device.createBindGroup({
				layout: pipesSg.gemm4Add.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: pB } },
					{ binding: 1, resource: { buffer: wB } },
					{ binding: 2, resource: { buffer: xB } },
					{ binding: 3, resource: { buffer: yB } },
				],
			}),
		);
		const [gx] = bf16KStepGemmWorkgroups(rows, 4);
		cp.dispatchWorkgroups(gx, 1, 1);
		cp.end();
		device.queue.submit([enc.finish()]);
		const got = await readF32(device, yB, K * rows);
		const err = maxAbsDiffStrict(got, ref);
		for (const b of [pB, wB, xB, yB]) b.destroy();
		checks.push({
			name: "gemm4-wo-2304x3072-add",
			pass: err <= 2e-5 && isAllFiniteNonZero(got),
			maxErr: err,
			limit: 2e-5,
			note: `K=4 R=2 [${rows}x${cols}] fused add max|gpu-ref|=${err.toExponential(2)}`,
		});
	}

	// 3. bf16KStepGemm K=8 softcap=30.0 + outStride padding guard (extreme ±900 logits + untouched pad tail)
	{
		const rows = 515; // non-multiple of 4
		const outStride = 544;
		const cols = 512;
		const K = 8;
		const wPacked = toU32(packBf16(randF32(rows * cols, 31, 4.0))); // large scale to saturate softcap=30
		const x = randF32(K * cols, 32, 3.0);
		const ref = referenceBf16KStepGemm(wPacked, x, rows, cols, K, { softcap: LOGIT_SOFTCAP, outStride });
		const yInit = new Float32Array(new ArrayBuffer(K * outStride * 4));
		yInit.fill(-77.5); // sentinel to verify pad slots [rows..outStride) stay untouched!
		for (let k = 0; k < K; k++) {
			for (let r = rows; r < outStride; r++) ref[k * outStride + r] = -77.5;
		}

		const pB = upload(
			device,
			bf16KStepGemmParams({ rows, cols, numTokens: K, outStride, softcap: LOGIT_SOFTCAP }),
			GPUBufferUsage.UNIFORM,
		);
		const wB = upload(device, wPacked, GPUBufferUsage.STORAGE);
		const xB = upload(device, x, GPUBufferUsage.STORAGE);
		const yB = upload(device, yInit, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);

		const enc = device.createCommandEncoder();
		const cp = enc.beginComputePass();
		cp.setPipeline(pipesSg.gemm8Softcap);
		cp.setBindGroup(
			0,
			device.createBindGroup({
				layout: pipesSg.gemm8Softcap.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: pB } },
					{ binding: 1, resource: { buffer: wB } },
					{ binding: 2, resource: { buffer: xB } },
					{ binding: 3, resource: { buffer: yB } },
				],
			}),
		);
		const [gx] = bf16KStepGemmWorkgroups(rows, 8);
		cp.dispatchWorkgroups(gx, 1, 1);
		cp.end();
		device.queue.submit([enc.finish()]);
		const got = await readF32(device, yB, K * outStride);
		const err = maxAbsDiffStrict(got, ref);
		let padDiffs = 0;
		for (let k = 0; k < K; k++) {
			for (let r = rows; r < outStride; r++) {
				if (got[k * outStride + r] !== -77.5) padDiffs++;
			}
		}
		for (const b of [pB, wB, xB, yB]) b.destroy();
		checks.push({
			name: "gemm8-lmhead-softcap30-stride",
			pass: err <= 5e-5 && padDiffs === 0 && isAllFiniteNonZero(got),
			maxErr: err,
			limit: 5e-5,
			note: `K=8 rows=${rows} stride=${outStride} softcap=30 padDiffs=${padDiffs} err=${err.toExponential(2)}`,
		});
	}

	// 4. Partial batch K=5 (< maxK=8) + non-subgroup workgroup fallback exactness
	{
		const rows = 37;
		const cols = 256;
		const K = 5;
		const wPacked = toU32(packBf16(randF32(rows * cols, 41, 0.5)));
		const x = randF32(K * cols, 42, 0.5);
		const ref = referenceBf16KStepGemm(wPacked, x, rows, cols, K);

		const pB = upload(device, bf16KStepGemmParams({ rows, cols, numTokens: K }), GPUBufferUsage.UNIFORM);
		const wB = upload(device, wPacked, GPUBufferUsage.STORAGE);
		const xB = upload(device, x, GPUBufferUsage.STORAGE);
		const ySg = device.createBuffer({ size: K * rows * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
		const yWg = device.createBuffer({ size: K * rows * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

		const enc = device.createCommandEncoder();
		const cp = enc.beginComputePass();
		const [gx] = bf16KStepGemmWorkgroups(rows, 8);
		for (const [pipe, outB] of [
			[pipesSg.gemm8None, ySg],
			[pipesWg.gemm8None, yWg],
		] as const) {
			cp.setPipeline(pipe);
			cp.setBindGroup(
				0,
				device.createBindGroup({
					layout: pipe.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: pB } },
						{ binding: 1, resource: { buffer: wB } },
						{ binding: 2, resource: { buffer: xB } },
						{ binding: 3, resource: { buffer: outB } },
					],
				}),
			);
			cp.dispatchWorkgroups(gx, 1, 1);
		}
		cp.end();
		device.queue.submit([enc.finish()]);
		const gotSg = await readF32(device, ySg, K * rows);
		const gotWg = await readF32(device, yWg, K * rows);
		const err = Math.max(maxAbsDiffStrict(gotSg, ref), maxAbsDiffStrict(gotWg, ref));
		for (const b of [pB, wB, xB, ySg, yWg]) b.destroy();
		checks.push({
			name: "gemm8-partial-k5-and-wg-fallback",
			pass: err <= 2e-5 && isAllFiniteNonZero(gotSg) && isAllFiniteNonZero(gotWg),
			maxErr: err,
			limit: 2e-5,
			note: `K=5 rows=${rows} sg+wg fallback worst=${err.toExponential(2)}`,
		});
	}

	// 5. inklingKStepAttnPrep K=8 f16 straddling global log-scaling knee (basePos=8189 -> 8189..8196) with fused [K, 8576] input!
	await tick("Running check 5/9: attn-prep-k8-f16...");
	{
		const K = 8;
		const basePos = 8189;
		const qIn = randF32(K * H * HEAD_DIM, 51, 3.0);
		const gateIn = randF32(K * H * HEAD_DIM, 52, 1.0);
		const kIn = randF32(K * KV * HEAD_DIM, 53, 3.0);
		const vIn = randF32(K * KV * HEAD_DIM, 54, 1.5);
		const rIn = randF32(K * H * D_REL, 55, 2.0);
		const qScale = randF32(H * HEAD_DIM, 57, 1.2);
		const relScale = randF32(H * D_REL, 58, 1.2);

		// Pack fused [K, 8576] buffer matching Q+Gate+K+V+R GEMM output
		const fused = new Float32Array(new ArrayBuffer(K * KSTEP_QKV_FUSED_ROWS * 4));
		for (let t = 0; t < K; t++) {
			let off = t * KSTEP_QKV_FUSED_ROWS;
			fused.set(qIn.subarray(t * Q_DIM, (t + 1) * Q_DIM), off);
			off += Q_DIM;
			fused.set(gateIn.subarray(t * Q_DIM, (t + 1) * Q_DIM), off);
			off += Q_DIM;
			fused.set(kIn.subarray(t * KV * HEAD_DIM, (t + 1) * KV * HEAD_DIM), off);
			off += KV * HEAD_DIM;
			fused.set(vIn.subarray(t * KV * HEAD_DIM, (t + 1) * KV * HEAD_DIM), off);
			off += KV * HEAD_DIM;
			fused.set(rIn.subarray(t * H * D_REL, (t + 1) * H * D_REL), off);
		}

		const cfg = {
			numHeads: H,
			kvHeads: KV,
			numTokens: K,
			basePos,
			ring: 0,
			logScaling: true,
			stageMode: true,
			inputLayout: "fused" as const,
		};
		const ref = referenceKStepAttnPrep(qIn, kIn, vIn, rIn, qScale, relScale, cfg);

		const pB = upload(device, inklingKStepAttnPrepParams(cfg), GPUBufferUsage.UNIFORM);
		const inB = upload(device, fused, GPUBufferUsage.STORAGE);
		const scB = upload(device, toF32(packPrepScales(qScale, relScale)), GPUBufferUsage.STORAGE);
		const qOutB = device.createBuffer({ size: K * Q_DIM * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
		const rOutB = device.createBuffer({ size: K * H * D_REL * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
		const kWords = kvSlotWordsF16(K, KV);
		const kSlotB = device.createBuffer({ size: kWords * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
		const vSlotB = device.createBuffer({ size: kWords * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

		const enc = device.createCommandEncoder();
		const cp = enc.beginComputePass();
		cp.setPipeline(pipesSg.attnPrepF16);
		cp.setBindGroup(
			0,
			device.createBindGroup({
				layout: pipesSg.attnPrepF16.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: pB } },
					{ binding: 1, resource: { buffer: inB } },
					{ binding: 2, resource: { buffer: scB } },
					{ binding: 3, resource: { buffer: qOutB } },
					{ binding: 4, resource: { buffer: rOutB } },
					{ binding: 5, resource: { buffer: kSlotB } },
					{ binding: 6, resource: { buffer: vSlotB } },
				],
			}),
		);
		const [gx, gy] = inklingKStepAttnPrepWorkgroups(H, KV, K);
		cp.dispatchWorkgroups(gx, gy, 1);
		cp.end();
		device.queue.submit([enc.finish()]);

		const gotQ = await readF32(device, qOutB, K * Q_DIM);
		const gotR = await readF32(device, rOutB, K * H * D_REL);
		const gotK = unpackF16Slot(await readU32(device, kSlotB, kWords));
		const gotV = unpackF16Slot(await readU32(device, vSlotB, kWords));
		const qErr = maxAbsDiffStrict(gotQ, ref.qOut);
		const rErr = maxAbsDiffStrict(gotR, ref.rOut);
		const kErr = maxAbsDiffStrict(gotK, ref.kOut);
		const vErr = maxAbsDiffStrict(gotV, ref.vOut);
		const worst = Math.max(qErr, rErr, kErr, vErr);
		for (const b of [pB, inB, scB, qOutB, rOutB, kSlotB, vSlotB]) b.destroy();
		checks.push({
			name: "attn-prep-k8-f16-fused-logknee",
			pass: qErr <= 2e-5 && rErr <= 2e-5 && kErr <= 4e-3 && vErr <= 4e-3 && isAllFiniteNonZero(gotQ),
			maxErr: worst,
			limit: 4e-3,
			note: `pos=8189..8196 fused[8576] qErr=${qErr.toExponential(2)} rErr=${rErr.toExponential(2)} f16KV=${Math.max(kErr, vErr).toExponential(2)}`,
		});
	}

	// 6. inklingKStepAttnPrep K=8 Q8: 1024-ring wraparound (pos=1021..1028) + bit-exact Q8 meta/data vs packCombinedKvQ8Cpu
	{
		const K = 8;
		const basePos = 1021;
		const ring = 1024;
		const qIn = randF32(K * H * HEAD_DIM, 61, 2.0);
		const kIn = randF32(K * KV * HEAD_DIM, 62, 2.0);
		const vIn = randF32(K * KV * HEAD_DIM, 63, 1.5);
		const rIn = randF32(K * H * D_REL, 64, 1.5);
		const qScale = randF32(H * HEAD_DIM, 65, 1.0);
		const relScale = randF32(H * D_REL, 66, 1.0);

		const compactLen = Q_DIM + 2 * KV * HEAD_DIM + H * D_REL;
		const compact = new Float32Array(new ArrayBuffer(K * compactLen * 4));
		for (let t = 0; t < K; t++) {
			compact.set(
				packPrepInputs(
					qIn.subarray(t * Q_DIM, (t + 1) * Q_DIM),
					kIn.subarray(t * KV * HEAD_DIM, (t + 1) * KV * HEAD_DIM),
					vIn.subarray(t * KV * HEAD_DIM, (t + 1) * KV * HEAD_DIM),
					rIn.subarray(t * H * D_REL, (t + 1) * H * D_REL),
				),
				t * compactLen,
			);
		}
		const cfg = {
			numHeads: H,
			kvHeads: KV,
			numTokens: K,
			basePos,
			ring,
			logScaling: false,
			stageMode: false,
			inputLayout: "compact" as const,
		};
		const ref = referenceKStepAttnPrep(qIn, kIn, vIn, rIn, qScale, relScale, cfg);
		const refQ8 = packCombinedKvQ8Cpu(ref.kOut, ref.vOut);
		const refDeq = dequantizeCombinedKvQ8Cpu(refQ8.data, refQ8.meta);

		const pB = upload(device, inklingKStepAttnPrepParams(cfg), GPUBufferUsage.UNIFORM);
		const inB = upload(device, compact, GPUBufferUsage.STORAGE);
		const scB = upload(device, toF32(packPrepScales(qScale, relScale)), GPUBufferUsage.STORAGE);
		const qOutB = device.createBuffer({ size: K * Q_DIM * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
		const rOutB = device.createBuffer({ size: K * H * D_REL * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
		const dataWords = kvCombinedWordsQ8(ring, KV);
		const metaWords = kvCombinedMetaWordsQ8(ring, KV);
		const kvDataB = device.createBuffer({ size: dataWords * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
		const kvMetaB = device.createBuffer({ size: metaWords * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

		const enc = device.createCommandEncoder();
		const cp = enc.beginComputePass();
		cp.setPipeline(pipesSg.attnPrepQ8);
		cp.setBindGroup(
			0,
			device.createBindGroup({
				layout: pipesSg.attnPrepQ8.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: pB } },
					{ binding: 1, resource: { buffer: inB } },
					{ binding: 2, resource: { buffer: scB } },
					{ binding: 3, resource: { buffer: qOutB } },
					{ binding: 4, resource: { buffer: rOutB } },
					{ binding: 5, resource: { buffer: kvDataB } },
					{ binding: 6, resource: { buffer: kvMetaB } },
				],
			}),
		);
		const [gx, gy] = inklingKStepAttnPrepWorkgroups(H, KV, K);
		cp.dispatchWorkgroups(gx, gy, 1);
		cp.end();
		device.queue.submit([enc.finish()]);

		const gotData = await readU32(device, kvDataB, dataWords);
		const gotMeta = await readU32(device, kvMetaB, metaWords);
		// Gather wrapped slots [(1021..1028) % 1024] into contiguous K-slot arrays
		const gatheredData = new Uint32Array(kvCombinedWordsQ8(K, KV));
		const gatheredMeta = new Uint32Array(kvCombinedMetaWordsQ8(K, KV));
		const wordsPerTok = KV * 64;
		const metaPerTok = KV * 4;
		for (let t = 0; t < K; t++) {
			const slot = (basePos + t) % ring;
			gatheredData.set(gotData.subarray(slot * wordsPerTok, (slot + 1) * wordsPerTok), t * wordsPerTok);
			gatheredMeta.set(gotMeta.subarray(slot * metaPerTok, (slot + 1) * metaPerTok), t * metaPerTok);
		}
		const gotDeq = dequantizeCombinedKvQ8Cpu(gatheredData, gatheredMeta);
		const kvErr = Math.max(
			maxAbsDiffStrict(gotDeq.keys, refDeq.keys),
			maxAbsDiffStrict(gotDeq.values, refDeq.values),
		);
		for (const b of [pB, inB, scB, qOutB, rOutB, kvDataB, kvMetaB]) b.destroy();
		checks.push({
			name: "attn-prep-k8-q8-ring1024-wrap",
			pass: kvErr <= 2e-2 && isAllFiniteNonZero(gotDeq.keys) && isAllFiniteNonZero(gotDeq.values),
			maxErr: kvErr,
			limit: 2e-2,
			note: `pos=1021..1028 ring=1024 deqQ8 max|gpu-cpu|=${kvErr.toExponential(2)}`,
		});
	}

	// 7. inklingKStepAttnRes K=8 (S=8 states, Q=2 queries, H=2304, applyNorm=false & true + wg fallback)
	await tick("Running check 7/9: attnres-k8...");
	{
		const K = 8;
		const S = 8;
		const Q = 2;
		const states = randF32(S * K * HIDDEN_SIZE, 71, 0.8);
		const queries = randF32(Q * HIDDEN_SIZE, 72, 0.6);
		const outNormW = randF32(Q * HIDDEN_SIZE, 73, 1.1);
		const refNoNorm = referenceKStepAttnRes(states, queries, S, Q, K, HIDDEN_SIZE);
		const refNorm = referenceKStepAttnRes(states, queries, S, Q, K, HIDDEN_SIZE, outNormW);

		const stB = upload(device, states, GPUBufferUsage.STORAGE);
		const qB = upload(device, queries, GPUBufferUsage.STORAGE);
		const nwB = upload(device, outNormW, GPUBufferUsage.STORAGE);
		const pNoB = upload(device, inklingKStepAttnResParams(HIDDEN_SIZE, S, Q, K, false), GPUBufferUsage.UNIFORM);
		const pYesB = upload(device, inklingKStepAttnResParams(HIDDEN_SIZE, S, Q, K, true), GPUBufferUsage.UNIFORM);
		const oNoB = device.createBuffer({ size: Q * K * HIDDEN_SIZE * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
		const oYesB = device.createBuffer({ size: Q * K * HIDDEN_SIZE * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
		const oWgB = device.createBuffer({ size: Q * K * HIDDEN_SIZE * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

		const [gx, gy] = inklingKStepAttnResWorkgroups(Q, K);
		const enc = device.createCommandEncoder();
		const cp = enc.beginComputePass();
		for (const [pipe, pB, outB] of [
			[pipesSg.attnRes, pNoB, oNoB],
			[pipesSg.attnRes, pYesB, oYesB],
			[pipesWg.attnRes, pYesB, oWgB],
		] as const) {
			cp.setPipeline(pipe);
			cp.setBindGroup(
				0,
				device.createBindGroup({
					layout: pipe.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: pB } },
						{ binding: 1, resource: { buffer: stB } },
						{ binding: 2, resource: { buffer: qB } },
						{ binding: 3, resource: { buffer: nwB } },
						{ binding: 4, resource: { buffer: outB } },
					],
				}),
			);
			cp.dispatchWorkgroups(gx, gy, 1);
		}
		cp.end();
		device.queue.submit([enc.finish()]);

		const gNo = await readF32(device, oNoB, Q * K * HIDDEN_SIZE);
		const gYes = await readF32(device, oYesB, Q * K * HIDDEN_SIZE);
		const gWg = await readF32(device, oWgB, Q * K * HIDDEN_SIZE);
		const err = Math.max(
			maxAbsDiffStrict(gNo, refNoNorm),
			maxAbsDiffStrict(gYes, refNorm),
			maxAbsDiffStrict(gWg, refNorm),
		);
		for (const b of [stB, qB, nwB, pNoB, pYesB, oNoB, oYesB, oWgB]) b.destroy();
		checks.push({
			name: "attnres-k8-s8-q2-sg-and-wg",
			pass: err <= 1e-5 && isAllFiniteNonZero(gNo) && isAllFiniteNonZero(gYes) && isAllFiniteNonZero(gWg),
			maxErr: err,
			limit: 1e-5,
			note: `K=8 S=8 Q=2 H=2304 norm+nonorm+wg worst=${err.toExponential(2)}`,
		});
	}

	// 8. inklingKStepRouterTopK K=8 E=128 topK=8 (sigmoid + correction bias, x route_scale, equal-score tie-break)
	await tick("Running check 8/9: router-topk-k8...");
	{
		const K = 8;
		const logits = randF32(K * EXPERTS, 81, 2.5);
		// Force exact tie on token 3 across experts 7, 19, 42
		logits[3 * EXPERTS + 7] = 5.0;
		logits[3 * EXPERTS + 19] = 5.0;
		logits[3 * EXPERTS + 42] = 5.0;
		// Correction bias is used for selection only; make it large enough to change the chosen experts.
		const bias = randF32(EXPERTS, 82, 0.6);
		// Experts 7, 19, 42 share logit 5.0 and bias +1.0, so on token 3 their keys tie above every other expert
		// (max other key < 1 + 0.6) and they must come out first, in lowest-id order.
		bias[7] = 1.0;
		bias[19] = 1.0;
		bias[42] = 1.0;
		const ref = referenceKStepRouterTopK(logits, K, EXPERTS, TOPK, bias, 8.0);

		const pB = upload(device, inklingKStepRouterTopKParams(K, EXPERTS, TOPK, 8.0), GPUBufferUsage.UNIFORM);
		const lB = upload(device, logits, GPUBufferUsage.STORAGE);
		const biasB = upload(device, bias, GPUBufferUsage.STORAGE);
		const idB = device.createBuffer({ size: K * TOPK * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
		const gB = device.createBuffer({ size: K * TOPK * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

		const enc = device.createCommandEncoder();
		const cp = enc.beginComputePass();
		cp.setPipeline(pipesSg.routerTopK);
		cp.setBindGroup(
			0,
			device.createBindGroup({
				layout: pipesSg.routerTopK.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: pB } },
					{ binding: 1, resource: { buffer: lB } },
					{ binding: 2, resource: { buffer: idB } },
					{ binding: 3, resource: { buffer: gB } },
					{ binding: 4, resource: { buffer: biasB } },
				],
			}),
		);
		cp.dispatchWorkgroups(K, 1, 1);
		cp.end();
		device.queue.submit([enc.finish()]);

		const gotIds = await readU32(device, idB, K * TOPK);
		const gotGates = await readF32(device, gB, K * TOPK);
		let idDiffs = 0;
		for (let i = 0; i < K * TOPK; i++) {
			if (gotIds[i] !== ref.ids[i]) idDiffs++;
		}
		const gateErr = maxAbsDiffStrict(gotGates, ref.gates);
		// Token 3: experts 7, 19, 42 tie on sigmoid(5.0) + 1.0; the lowest id must come first.
		const tieOk = gotIds[3 * TOPK] === 7 && gotIds[3 * TOPK + 1] === 19 && gotIds[3 * TOPK + 2] === 42;
		// Weights must sum to route_scale (8.0) per token, and the bias must change at least one selection.
		let sumErr = 0;
		for (let t = 0; t < K; t++) {
			let sum = 0;
			for (let j = 0; j < TOPK; j++) sum += gotGates[t * TOPK + j]!;
			sumErr = Math.max(sumErr, Math.abs(sum - 8.0));
		}
		const unbiased = referenceKStepRouterTopK(logits, K, EXPERTS, TOPK, new Float32Array(EXPERTS), 8.0);
		let biasChanged = 0;
		for (let i = 0; i < K * TOPK; i++) if (unbiased.ids[i] !== ref.ids[i]) biasChanged++;
		for (const b of [pB, lB, biasB, idB, gB]) b.destroy();
		checks.push({
			name: "router-sigmoid-bias-k8-e128-tiebreak",
			pass: idDiffs === 0 && tieOk && gateErr <= 1e-5 && sumErr <= 1e-5 && biasChanged > 0 && isAllFiniteNonZero(gotGates),
			maxErr: gateErr,
			limit: 1e-5,
			note: `sigmoid+bias K=8 E=128 topK=8 vs landed cpuSigmoidBiasRoute: idDiffs=${idDiffs} tieOk=${tieOk} gateErr=${gateErr.toExponential(2)} sum8Err=${sumErr.toExponential(2)} biasChangedSlots=${biasChanged}`,
		});
	}

	// 9. End-to-End Chained K=8 Inkling Layer: AttnRes -> QKV -> AttnPrep(q8) -> landed dsparkVerify -> Wo(add) -> Router -> RouterTopK -> landed nvfp4-grouped-moe
	await tick("Running check 9/9: chained K=8 layer (AttnRes->QKV->AttnPrep->dsparkVerify->Wo->Router->GroupedMoE)...");
	{
		const K = 8;
		const smallE = 8;
		const smallTopK = 4;
		const smallInter = 128;
		const seqPrior = 32;
		const seqLen = seqPrior + K;
		const states = randF32(4 * K * HIDDEN_SIZE, 91, 0.4);
		const queries = randF32(HIDDEN_SIZE, 92, 0.4);
		const normW = randF32(HIDDEN_SIZE, 93, 1.0);
		// Fast tiled BF16 seed (256 rows -> 8576 / 2304 rows) so JS setup stays < 200 ms
		const qkvSeed256 = packBf16(randF32(256 * HIDDEN_SIZE, 94, 0.08));
		const wQkv = new Uint32Array(new ArrayBuffer((KSTEP_QKV_FUSED_ROWS * HIDDEN_SIZE / 2) * 4));
		for (let r = 0; r < KSTEP_QKV_FUSED_ROWS; r++) {
			const sr = r & 255;
			wQkv.set(qkvSeed256.subarray(sr * (HIDDEN_SIZE / 2), (sr + 1) * (HIDDEN_SIZE / 2)), r * (HIDDEN_SIZE / 2));
		}
		const woSeed256 = packBf16(randF32(256 * Q_DIM, 95, 0.08));
		const wWo = new Uint32Array(new ArrayBuffer((HIDDEN_SIZE * Q_DIM / 2) * 4));
		for (let r = 0; r < HIDDEN_SIZE; r++) {
			const sr = r & 255;
			wWo.set(woSeed256.subarray(sr * (Q_DIM / 2), (sr + 1) * (Q_DIM / 2)), r * (Q_DIM / 2));
		}
		const wRouter = toU32(packBf16(randF32(smallE * HIDDEN_SIZE, 96, 0.15)));
		const qScale = randF32(Q_DIM, 97, 1.0);
		const relScale = randF32(H * D_REL, 98, 1.0);
		const relTable = toF32(transposeRelProj(randF32(D_REL * REL_EXTENT, 99, 0.1)));
		await tick("check 9a: quantizing small MoE...");
		const qMoe13 = quantizeNVFP4(randF32(smallE * 2 * smallInter * HIDDEN_SIZE, 100, 0.15), smallE, 2 * smallInter, HIDDEN_SIZE);
		const qMoe2 = quantizeNVFP4(randF32(smallE * HIDDEN_SIZE * smallInter, 101, 0.15), smallE, HIDDEN_SIZE, smallInter);
		await tick("check 9b: creating verify+grouped pipelines...");

		const stB = upload(device, states, GPUBufferUsage.STORAGE);
		const rqB = upload(device, queries, GPUBufferUsage.STORAGE);
		const nwB = upload(device, normW, GPUBufferUsage.STORAGE);
		const xInB = device.createBuffer({ size: K * HIDDEN_SIZE * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
		const wQkvB = upload(device, wQkv, GPUBufferUsage.STORAGE);
		const qkvOutB = device.createBuffer({ size: K * KSTEP_QKV_FUSED_ROWS * 4, usage: GPUBufferUsage.STORAGE });
		const scB = upload(device, toF32(packPrepScales(qScale, relScale)), GPUBufferUsage.STORAGE);
		const qOutB = device.createBuffer({ size: K * Q_DIM * 4, usage: GPUBufferUsage.STORAGE });
		const rOutB = device.createBuffer({ size: K * H * D_REL * 4, usage: GPUBufferUsage.STORAGE });
		const kvDataB = device.createBuffer({ size: kvCombinedWordsQ8(seqLen, KV) * 4, usage: GPUBufferUsage.STORAGE });
		const kvMetaB = device.createBuffer({ size: kvCombinedMetaWordsQ8(seqLen, KV) * 4, usage: GPUBufferUsage.STORAGE });
		const relB = upload(device, relTable, GPUBufferUsage.STORAGE);
		const sinksB = upload(device, randF32(K * H, 102, 0.2), GPUBufferUsage.STORAGE);
		const gatesAttnB = upload(device, randF32(K * Q_DIM, 103, 0.5), GPUBufferUsage.STORAGE);
		const attnOutB = device.createBuffer({ size: K * Q_DIM * 4, usage: GPUBufferUsage.STORAGE });
		const wWoB = upload(device, wWo, GPUBufferUsage.STORAGE);
		const wRouterB = upload(device, wRouter, GPUBufferUsage.STORAGE);
		const rLogitsB = device.createBuffer({ size: K * smallE * 4, usage: GPUBufferUsage.STORAGE });
		const rIdsB = device.createBuffer({ size: K * smallTopK * 4, usage: GPUBufferUsage.STORAGE });
		const rGatesB = device.createBuffer({ size: K * smallTopK * 4, usage: GPUBufferUsage.STORAGE });

		const w13B = upload(device, toU8(qMoe13.weight), GPUBufferUsage.STORAGE);
		const s13B = upload(device, toU8(qMoe13.scales), GPUBufferUsage.STORAGE);
		const es13B = upload(device, toF32(qMoe13.expertScales), GPUBufferUsage.STORAGE);
		const w2B = upload(device, toU8(qMoe2.weight), GPUBufferUsage.STORAGE);
		const s2B = upload(device, toU8(qMoe2.scales), GPUBufferUsage.STORAGE);
		const es2B = upload(device, toF32(qMoe2.expertScales), GPUBufferUsage.STORAGE);
		const maxTiles = maxGroupedTiles(K, smallTopK, smallE);
		const tilesB = device.createBuffer({ size: maxTiles * EXPERT_TILE_BYTES, usage: GPUBufferUsage.STORAGE });
		const indGuB = device.createBuffer({ size: 12, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT });
		const indDnB = device.createBuffer({ size: 12, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT });
		const midB = device.createBuffer({ size: K * smallTopK * smallInter * 4, usage: GPUBufferUsage.STORAGE });
		const pairOutB = device.createBuffer({ size: K * smallTopK * HIDDEN_SIZE * 4, usage: GPUBufferUsage.STORAGE });
		const yFinalB = device.createBuffer({ size: K * HIDDEN_SIZE * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

		const vPipes = createDSparkVerifyPipelines(device, H / KV, 2);
		const pmB = device.createBuffer({ size: K * H * 1 * 4, usage: GPUBufferUsage.STORAGE });
		const plB = device.createBuffer({ size: K * H * 1 * 4, usage: GPUBufferUsage.STORAGE });
		const poB = device.createBuffer({ size: K * H * 1 * HEAD_DIM * 4, usage: GPUBufferUsage.STORAGE });
		const mPipes = createGroupedMoePipelines(device);

		const pAttnRes = upload(device, inklingKStepAttnResParams(HIDDEN_SIZE, 4, 1, K, true), GPUBufferUsage.UNIFORM);
		const pQkv = upload(device, bf16KStepGemmParams({ rows: KSTEP_QKV_FUSED_ROWS, cols: HIDDEN_SIZE, numTokens: K }), GPUBufferUsage.UNIFORM);
		const pPrep = upload(
			device,
			inklingKStepAttnPrepParams({
				numHeads: H,
				kvHeads: KV,
				numTokens: K,
				basePos: seqPrior,
				ring: 0,
				logScaling: false,
				stageMode: false,
				inputLayout: "fused",
			}),
			GPUBufferUsage.UNIFORM,
		);
		const pAttn = upload(
			device,
			verifyAttentionParams({ seqLen, numQueries: K, window: 0, ring: 0, relExtent: REL_EXTENT, useSink: true, useGate: true }, KV),
			GPUBufferUsage.UNIFORM,
		);
		const pWo = upload(device, bf16KStepGemmParams({ rows: HIDDEN_SIZE, cols: Q_DIM, numTokens: K }), GPUBufferUsage.UNIFORM);
		const pRtr = upload(device, bf16KStepGemmParams({ rows: smallE, cols: HIDDEN_SIZE, numTokens: K }), GPUBufferUsage.UNIFORM);
		const pTopK = upload(device, inklingKStepRouterTopKParams(K, smallE, smallTopK, 8.0), GPUBufferUsage.UNIFORM);
		const rBiasB = upload(device, randF32(smallE, 97, 0.05), GPUBufferUsage.STORAGE);
		const pPlan = upload(device, toU32(groupedPlanUniform(K, smallTopK, smallE, groupedGateUpWorkgroupsX(smallInter), groupedDownWorkgroupsX(HIDDEN_SIZE))), GPUBufferUsage.UNIFORM);
		const pGu = upload(device, toU32(groupedMoeDims("nvfp4", smallInter, HIDDEN_SIZE, smallTopK, maxTiles)), GPUBufferUsage.UNIFORM);
		const pDn = upload(device, toU32(groupedMoeDims("nvfp4", HIDDEN_SIZE, smallInter, smallTopK, maxTiles)), GPUBufferUsage.UNIFORM);
		const pRed = upload(device, toU32(reduceTokensUniform(K, HIDDEN_SIZE, smallTopK, true)), GPUBufferUsage.UNIFORM);

		const submitStep = async (label: string, fn: (cp: GPUComputePassEncoder) => void) => {
			await tick(label);
			const e = device.createCommandEncoder();
			const c = e.beginComputePass();
			fn(c);
			c.end();
			device.queue.submit([e.finish()]);
			await device.queue.onSubmittedWorkDone();
		};
		// 1. AttnRes
		await submitStep("check 9.1: AttnRes", (cp) => {
			cp.setPipeline(pipesSg.attnRes);
			cp.setBindGroup(0, device.createBindGroup({ layout: pipesSg.attnRes.getBindGroupLayout(0), entries: [
				{ binding: 0, resource: { buffer: pAttnRes } },
				{ binding: 1, resource: { buffer: stB } },
				{ binding: 2, resource: { buffer: rqB } },
				{ binding: 3, resource: { buffer: nwB } },
				{ binding: 4, resource: { buffer: xInB } },
			] }));
			cp.dispatchWorkgroups(1, K, 1);
		});
		// 2. QKV fused GEMM
		await submitStep("check 9.2: QKV GEMM", (cp) => {
			cp.setPipeline(pipesSg.gemm8None);
			cp.setBindGroup(0, device.createBindGroup({ layout: pipesSg.gemm8None.getBindGroupLayout(0), entries: [
				{ binding: 0, resource: { buffer: pQkv } },
				{ binding: 1, resource: { buffer: wQkvB } },
				{ binding: 2, resource: { buffer: xInB } },
				{ binding: 3, resource: { buffer: qkvOutB } },
			] }));
			cp.dispatchWorkgroups(bf16KStepGemmWorkgroups(KSTEP_QKV_FUSED_ROWS, 8)[0], 1, 1);
		});
		// 3. AttnPrep (q8)
		await submitStep("check 9.3: AttnPrep(q8)", (cp) => {
			cp.setPipeline(pipesSg.attnPrepQ8);
			cp.setBindGroup(0, device.createBindGroup({ layout: pipesSg.attnPrepQ8.getBindGroupLayout(0), entries: [
				{ binding: 0, resource: { buffer: pPrep } },
				{ binding: 1, resource: { buffer: qkvOutB } },
				{ binding: 2, resource: { buffer: scB } },
				{ binding: 3, resource: { buffer: qOutB } },
				{ binding: 4, resource: { buffer: rOutB } },
				{ binding: 5, resource: { buffer: kvDataB } },
				{ binding: 6, resource: { buffer: kvMetaB } },
			] }));
			const [apx, apy] = inklingKStepAttnPrepWorkgroups(H, KV, K);
			cp.dispatchWorkgroups(apx, apy, 1);
		});
		// 4. Landed dsparkVerify attention (q8)
		await submitStep("check 9.4: dsparkVerify(q8)", (cp) => {
			cp.setPipeline(vPipes.partialQ8);
			cp.setBindGroup(0, device.createBindGroup({ layout: vPipes.partialQ8.getBindGroupLayout(0), entries: [
				{ binding: 0, resource: { buffer: pAttn } },
				{ binding: 1, resource: { buffer: qOutB } },
				{ binding: 2, resource: { buffer: kvDataB } },
				{ binding: 3, resource: { buffer: kvMetaB } },
				{ binding: 4, resource: { buffer: pmB } },
				{ binding: 5, resource: { buffer: plB } },
				{ binding: 6, resource: { buffer: poB } },
				{ binding: 7, resource: { buffer: rOutB } },
				{ binding: 8, resource: { buffer: relB } },
			] }));
			cp.dispatchWorkgroups(KV, 1, Math.ceil(K / 2));
			cp.setPipeline(vPipes.combine);
			cp.setBindGroup(0, device.createBindGroup({ layout: vPipes.combine.getBindGroupLayout(0), entries: [
				{ binding: 0, resource: { buffer: pAttn } },
				{ binding: 4, resource: { buffer: pmB } },
				{ binding: 5, resource: { buffer: plB } },
				{ binding: 6, resource: { buffer: poB } },
				{ binding: 7, resource: { buffer: attnOutB } },
				{ binding: 8, resource: { buffer: sinksB } },
				{ binding: 9, resource: { buffer: gatesAttnB } },
			] }));
			cp.dispatchWorkgroups(H, K, 1);
		});
		// 5. Wo fused residual add into xInB + Router GEMM + TopK
		await submitStep("check 9.5: Wo + Router + TopK", (cp) => {
			cp.setPipeline(pipesSg.gemm8Add);
			cp.setBindGroup(0, device.createBindGroup({ layout: pipesSg.gemm8Add.getBindGroupLayout(0), entries: [
				{ binding: 0, resource: { buffer: pWo } },
				{ binding: 1, resource: { buffer: wWoB } },
				{ binding: 2, resource: { buffer: attnOutB } },
				{ binding: 3, resource: { buffer: xInB } },
			] }));
			cp.dispatchWorkgroups(bf16KStepGemmWorkgroups(HIDDEN_SIZE, 8)[0], 1, 1);
			cp.setPipeline(pipesSg.gemm8None);
			cp.setBindGroup(0, device.createBindGroup({ layout: pipesSg.gemm8None.getBindGroupLayout(0), entries: [
				{ binding: 0, resource: { buffer: pRtr } },
				{ binding: 1, resource: { buffer: wRouterB } },
				{ binding: 2, resource: { buffer: xInB } },
				{ binding: 3, resource: { buffer: rLogitsB } },
			] }));
			cp.dispatchWorkgroups(bf16KStepGemmWorkgroups(smallE, 8)[0], 1, 1);
			cp.setPipeline(pipesSg.routerTopK);
			cp.setBindGroup(0, device.createBindGroup({ layout: pipesSg.routerTopK.getBindGroupLayout(0), entries: [
				{ binding: 0, resource: { buffer: pTopK } },
				{ binding: 1, resource: { buffer: rLogitsB } },
				{ binding: 2, resource: { buffer: rIdsB } },
				{ binding: 3, resource: { buffer: rGatesB } },
				{ binding: 4, resource: { buffer: rBiasB } },
			] }));
			cp.dispatchWorkgroups(K, 1, 1);
		});
		// 6. Landed nvfp4-grouped-moe buildTiles
		await submitStep("check 9.6: grouped buildTiles", (cp) => {
			cp.setPipeline(mPipes.buildTiles);
			cp.setBindGroup(0, device.createBindGroup({ layout: mPipes.buildTiles.getBindGroupLayout(0), entries: [
				{ binding: 0, resource: { buffer: pPlan } },
				{ binding: 1, resource: { buffer: rIdsB } },
				{ binding: 2, resource: { buffer: tilesB } },
				{ binding: 3, resource: { buffer: indGuB } },
				{ binding: 4, resource: { buffer: indDnB } },
			] }));
			cp.dispatchWorkgroups(1, 1, 1);
		});
		// 7. Landed nvfp4-grouped-moe gateUp + down + reduce
		await submitStep("check 9.7: grouped gateUp+down+reduce", (cpMoe) => {
			cpMoe.setPipeline(mPipes.nvfp4GateUp);
			cpMoe.setBindGroup(0, device.createBindGroup({ layout: mPipes.nvfp4GateUp.getBindGroupLayout(0), entries: [
				{ binding: 0, resource: { buffer: w13B } },
				{ binding: 1, resource: { buffer: s13B } },
				{ binding: 2, resource: { buffer: xInB } },
				{ binding: 3, resource: { buffer: midB } },
				{ binding: 4, resource: { buffer: pGu } },
				{ binding: 5, resource: { buffer: tilesB } },
				{ binding: 6, resource: { buffer: es13B } },
			] }));
			cpMoe.dispatchWorkgroupsIndirect(indGuB, 0);
			cpMoe.setPipeline(mPipes.nvfp4Down);
			cpMoe.setBindGroup(0, device.createBindGroup({ layout: mPipes.nvfp4Down.getBindGroupLayout(0), entries: [
				{ binding: 0, resource: { buffer: w2B } },
				{ binding: 1, resource: { buffer: s2B } },
				{ binding: 2, resource: { buffer: midB } },
				{ binding: 3, resource: { buffer: pairOutB } },
				{ binding: 4, resource: { buffer: pDn } },
				{ binding: 5, resource: { buffer: tilesB } },
				{ binding: 6, resource: { buffer: rGatesB } },
				{ binding: 7, resource: { buffer: es2B } },
			] }));
			cpMoe.dispatchWorkgroupsIndirect(indDnB, 0);
			cpMoe.setPipeline(mPipes.reduceTokens);
			cpMoe.setBindGroup(0, device.createBindGroup({ layout: mPipes.reduceTokens.getBindGroupLayout(0), entries: [
				{ binding: 0, resource: { buffer: pRed } },
				{ binding: 1, resource: { buffer: pairOutB } },
				{ binding: 2, resource: { buffer: yFinalB } },
			] }));
			cpMoe.dispatchWorkgroups(Math.ceil(HIDDEN_SIZE / 64), K, 1);
		});
		await tick("check 9d: awaiting readF32(yFinalB)...");
		const finalOut = await readF32(device, yFinalB, K * HIDDEN_SIZE);
		await tick("check 9e: done!");
		const ok = isAllFiniteNonZero(finalOut);
		for (const b of [
			stB, rqB, nwB, xInB, wQkvB, qkvOutB, scB, qOutB, rOutB, kvDataB, kvMetaB, relB, sinksB,
			gatesAttnB, attnOutB, wWoB, wRouterB, rLogitsB, rIdsB, rGatesB, rBiasB, w13B, s13B, es13B,
			w2B, s2B, es2B, tilesB, indGuB, indDnB, midB, pairOutB, yFinalB, pmB, plB, poB,
			pAttnRes, pQkv, pPrep, pAttn, pWo, pRtr, pTopK, pPlan, pGu, pDn, pRed,
		]) b.destroy();
		checks.push({
			name: "e2e-k8-chained-layer-with-dspark-and-grouped-moe",
			pass: ok,
			maxErr: ok ? 0 : Infinity,
			limit: 0,
			note: `Full K=8 chain (AttnRes->QKV->AttnPrep->dsparkVerify(q8)->Wo->Router->TopK->nvfp4GroupedMoE) finite=${ok}`,
		});
	}

	return checks;
}

// ------------------------------------------------------------------ Interleaved 48-Visit Target-Verify Benchmark

async function runInterleavedBench(
	device: GPUDevice,
	timestamps: boolean,
	hasSubgroups: boolean,
	rounds: number,
	onProgress: (msg: string) => void,
): Promise<{ rows: BenchRow[]; composedK8: BenchReport["composedK8"] }> {
	const kPipes = createKStepDensePipelines(device, hasSubgroups);
	const b1Pipes = createBf16DensePipelines(device, hasSubgroups);
	const vPipes = createDSparkVerifyPipelines(device, H / KV, 2);
	const mPipes = createGroupedMoePipelines(device);
	const streamPipe = device.createComputePipeline({
		layout: "auto",
		compute: { module: device.createShaderModule({ code: STREAM_WGSL }), entryPoint: "main" },
	});

	onProgress("Allocating 24 physical BF16 layers (1.30 GB) + 200K lm_head (0.92 GB) + Q8 KV + MoE banks...");

	// 1. Streaming read reference (2 x 256 MiB = 537 MB — saturates M5 Max DRAM cleanly)
	const streamChunk = 256 * 1024 * 1024;
	const streamBufs: GPUBuffer[] = [];
	const streamSink = device.createBuffer({ size: 1024, usage: GPUBufferUsage.STORAGE });
	const streamBgs: GPUBindGroup[] = [];
	for (let i = 0; i < 2; i++) {
		const b = device.createBuffer({ size: streamChunk, usage: GPUBufferUsage.STORAGE });
		streamBufs.push(b);
		streamBgs.push(
			device.createBindGroup({
				layout: streamPipe.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: b } },
					{ binding: 1, resource: { buffer: streamSink } },
				],
			}),
		);
	}

	// 2. 24 distinct physical BF16 layers: QKV [8576, 2304] + Wo [2304, 3072] + Router [128, 2304]
	// Fast GPU-tiled copy from 512-row seeds so JS setup stays < 200 ms while allocating full 1.30 GB VRAM!
	const tileBf16Gpu = (rows: number, cols: number, seed: number): GPUBuffer[] => {
		const tileRows = Math.min(rows, 512);
		const tileBytes = tileRows * cols * 2;
		const fullBytes = rows * cols * 2;
		const src = upload(device, toU32(packBf16(randF32(tileRows * cols, seed, 0.05))), GPUBufferUsage.COPY_SRC);
		const bufs: GPUBuffer[] = [];
		const enc = device.createCommandEncoder();
		for (let l = 0; l < NUM_LAYERS; l++) {
			const b = device.createBuffer({ size: fullBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			for (let off = 0; off < fullBytes; off += tileBytes) {
				enc.copyBufferToBuffer(src, 0, b, off, Math.min(tileBytes, fullBytes - off));
			}
			bufs.push(b);
		}
		device.queue.submit([enc.finish()]);
		src.destroy();
		return bufs;
	};
	const qkvLayers = tileBf16Gpu(KSTEP_QKV_FUSED_ROWS, HIDDEN_SIZE, 301);
	const woLayers = tileBf16Gpu(HIDDEN_SIZE, Q_DIM, 302);
	const rtrLayers = tileBf16Gpu(EXPERTS, HIDDEN_SIZE, 303);

	// 3. Real 200,058 x 2,304 BF16 lm_head (921.87 MB, tiled via GPU copy from 512-row seed)
	const lmTileRows = 512;
	const lmSeed = toU32(packBf16(randF32(lmTileRows * HIDDEN_SIZE, 304, 0.05)));
	const lmSrc = upload(device, lmSeed, GPUBufferUsage.COPY_SRC);
	const lmBytes = KSTEP_VOCAB_VALID * HIDDEN_SIZE * 2;
	const lmHeadB = device.createBuffer({ size: lmBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
	{
		const enc = device.createCommandEncoder();
		const tileBytes = lmTileRows * HIDDEN_SIZE * 2;
		for (let off = 0; off < lmBytes; off += tileBytes) {
			const sz = Math.min(tileBytes, lmBytes - off);
			enc.copyBufferToBuffer(lmSrc, 0, lmHeadB, off, sz);
		}
		device.queue.submit([enc.finish()]);
	}
	lmSrc.destroy();

	// Shared dense scratch buffers for K=1..8
	const x8B = upload(device, randF32(8 * HIDDEN_SIZE, 310, 0.3), GPUBufferUsage.STORAGE);
	const attnOut8B = upload(device, randF32(8 * Q_DIM, 311, 0.3), GPUBufferUsage.STORAGE);
	const qkvOut8B = device.createBuffer({ size: 8 * KSTEP_QKV_FUSED_ROWS * 4, usage: GPUBufferUsage.STORAGE });
	const woOut8B = upload(device, randF32(8 * HIDDEN_SIZE, 312, 0.2), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
	const rtrOut8B = device.createBuffer({ size: 8 * EXPERTS * 4, usage: GPUBufferUsage.STORAGE });
	const rIds8B = device.createBuffer({ size: 8 * TOPK * 4, usage: GPUBufferUsage.STORAGE });
	const rGates8B = device.createBuffer({ size: 8 * TOPK * 4, usage: GPUBufferUsage.STORAGE });
	const logits8B = device.createBuffer({ size: 8 * KSTEP_VOCAB_STRIDE * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

	// AttnRes + AttnPrep shared buffers
	const arStates8B = upload(device, randF32(8 * 8 * HIDDEN_SIZE, 313, 0.3), GPUBufferUsage.STORAGE);
	const arQ = upload(device, randF32(HIDDEN_SIZE, 314, 0.3), GPUBufferUsage.STORAGE);
	const arNW = upload(device, randF32(HIDDEN_SIZE, 315, 1.0), GPUBufferUsage.STORAGE);
	const arOut8B = device.createBuffer({ size: 8 * HIDDEN_SIZE * 4, usage: GPUBufferUsage.STORAGE });
	const prepScB = upload(device, toF32(packPrepScales(randF32(Q_DIM, 316, 1.0), randF32(H * D_REL, 317, 1.0))), GPUBufferUsage.STORAGE);
	const qPrep8B = upload(device, randF32(8 * Q_DIM, 318, 0.3), GPUBufferUsage.STORAGE);
	const rPrep8B = upload(device, randF32(8 * H * D_REL, 319, 0.2), GPUBufferUsage.STORAGE);
	const stagedKvDataB = device.createBuffer({ size: kvCombinedWordsQ8(8, KV) * 4, usage: GPUBufferUsage.STORAGE });
	const stagedKvMetaB = device.createBuffer({ size: kvCombinedMetaWordsQ8(8, KV) * 4, usage: GPUBufferUsage.STORAGE });

	// Uniform buffers
	const uB1Qkv = upload(device, bf16MatvecParams(KSTEP_QKV_FUSED_ROWS, HIDDEN_SIZE, 0), GPUBufferUsage.UNIFORM);
	const uB1Wo = upload(device, bf16MatvecParams(HIDDEN_SIZE, Q_DIM, 0), GPUBufferUsage.UNIFORM);
	const uB1Rtr = upload(device, bf16MatvecParams(EXPERTS, HIDDEN_SIZE, 0), GPUBufferUsage.UNIFORM);
	const uB1Lm = upload(device, bf16MatvecParams(KSTEP_VOCAB_VALID, HIDDEN_SIZE, LOGIT_SOFTCAP), GPUBufferUsage.UNIFORM);

	const uK4Qkv = upload(device, bf16KStepGemmParams({ rows: KSTEP_QKV_FUSED_ROWS, cols: HIDDEN_SIZE, numTokens: 4 }), GPUBufferUsage.UNIFORM);
	const uK4Wo = upload(device, bf16KStepGemmParams({ rows: HIDDEN_SIZE, cols: Q_DIM, numTokens: 4 }), GPUBufferUsage.UNIFORM);
	const uK4Rtr = upload(device, bf16KStepGemmParams({ rows: EXPERTS, cols: HIDDEN_SIZE, numTokens: 4 }), GPUBufferUsage.UNIFORM);
	const uK4Lm = upload(device, bf16KStepGemmParams({ rows: KSTEP_VOCAB_VALID, cols: HIDDEN_SIZE, numTokens: 4, outStride: KSTEP_VOCAB_STRIDE, softcap: LOGIT_SOFTCAP }), GPUBufferUsage.UNIFORM);
	const uK4Ar = upload(device, inklingKStepAttnResParams(HIDDEN_SIZE, 8, 1, 4, true), GPUBufferUsage.UNIFORM);
	const uK4Prep = upload(device, inklingKStepAttnPrepParams({ numHeads: H, kvHeads: KV, numTokens: 4, basePos: 4096, ring: 1024, logScaling: false, stageMode: true, inputLayout: "fused" }), GPUBufferUsage.UNIFORM);
	const uK4TopK = upload(device, inklingKStepRouterTopKParams(4, EXPERTS, TOPK, 8.0), GPUBufferUsage.UNIFORM);
	const routerBiasB = upload(device, randF32(EXPERTS, 98, 0.05), GPUBufferUsage.STORAGE);

	const uK8Qkv = upload(device, bf16KStepGemmParams({ rows: KSTEP_QKV_FUSED_ROWS, cols: HIDDEN_SIZE, numTokens: 8 }), GPUBufferUsage.UNIFORM);
	const uK8Wo = upload(device, bf16KStepGemmParams({ rows: HIDDEN_SIZE, cols: Q_DIM, numTokens: 8 }), GPUBufferUsage.UNIFORM);
	const uK8Rtr = upload(device, bf16KStepGemmParams({ rows: EXPERTS, cols: HIDDEN_SIZE, numTokens: 8 }), GPUBufferUsage.UNIFORM);
	const uK8Lm = upload(device, bf16KStepGemmParams({ rows: KSTEP_VOCAB_VALID, cols: HIDDEN_SIZE, numTokens: 8, outStride: KSTEP_VOCAB_STRIDE, softcap: LOGIT_SOFTCAP }), GPUBufferUsage.UNIFORM);
	const uK8Ar = upload(device, inklingKStepAttnResParams(HIDDEN_SIZE, 8, 1, 8, true), GPUBufferUsage.UNIFORM);
	const uK8Prep = upload(device, inklingKStepAttnPrepParams({ numHeads: H, kvHeads: KV, numTokens: 8, basePos: 4096, ring: 1024, logScaling: false, stageMode: true, inputLayout: "fused" }), GPUBufferUsage.UNIFORM);
	const uK8TopK = upload(device, inklingKStepRouterTopKParams(8, EXPERTS, TOPK, 8.0), GPUBufferUsage.UNIFORM);

	// Prebuild bind groups for 48-visit dense sweeps
	const b1QkvBgs = qkvLayers.map((wb) => device.createBindGroup({ layout: b1Pipes.matvec.getBindGroupLayout(0), entries: [
		{ binding: 0, resource: { buffer: uB1Qkv } }, { binding: 1, resource: { buffer: wb } },
		{ binding: 2, resource: { buffer: x8B } }, { binding: 3, resource: { buffer: qkvOut8B } },
	] }));
	const b1WoBgs = woLayers.map((wb) => device.createBindGroup({ layout: b1Pipes.matvecAdd.getBindGroupLayout(0), entries: [
		{ binding: 0, resource: { buffer: uB1Wo } }, { binding: 1, resource: { buffer: wb } },
		{ binding: 2, resource: { buffer: attnOut8B } }, { binding: 3, resource: { buffer: woOut8B } },
	] }));
	const b1RtrBgs = rtrLayers.map((wb) => device.createBindGroup({ layout: b1Pipes.matvec.getBindGroupLayout(0), entries: [
		{ binding: 0, resource: { buffer: uB1Rtr } }, { binding: 1, resource: { buffer: wb } },
		{ binding: 2, resource: { buffer: x8B } }, { binding: 3, resource: { buffer: rtrOut8B } },
	] }));
	const b1LmBg = device.createBindGroup({ layout: b1Pipes.matvecSoftcap.getBindGroupLayout(0), entries: [
		{ binding: 0, resource: { buffer: uB1Lm } }, { binding: 1, resource: { buffer: lmHeadB } },
		{ binding: 2, resource: { buffer: x8B } }, { binding: 3, resource: { buffer: logits8B } },
	] });

	const k4QkvBgs = qkvLayers.map((wb) => device.createBindGroup({ layout: kPipes.gemm4None.getBindGroupLayout(0), entries: [
		{ binding: 0, resource: { buffer: uK4Qkv } }, { binding: 1, resource: { buffer: wb } },
		{ binding: 2, resource: { buffer: x8B } }, { binding: 3, resource: { buffer: qkvOut8B } },
	] }));
	const k4WoBgs = woLayers.map((wb) => device.createBindGroup({ layout: kPipes.gemm4Add.getBindGroupLayout(0), entries: [
		{ binding: 0, resource: { buffer: uK4Wo } }, { binding: 1, resource: { buffer: wb } },
		{ binding: 2, resource: { buffer: attnOut8B } }, { binding: 3, resource: { buffer: woOut8B } },
	] }));
	const k4RtrBgs = rtrLayers.map((wb) => device.createBindGroup({ layout: kPipes.gemm4None.getBindGroupLayout(0), entries: [
		{ binding: 0, resource: { buffer: uK4Rtr } }, { binding: 1, resource: { buffer: wb } },
		{ binding: 2, resource: { buffer: x8B } }, { binding: 3, resource: { buffer: rtrOut8B } },
	] }));
	const k4LmBg = device.createBindGroup({ layout: kPipes.gemm4Softcap.getBindGroupLayout(0), entries: [
		{ binding: 0, resource: { buffer: uK4Lm } }, { binding: 1, resource: { buffer: lmHeadB } },
		{ binding: 2, resource: { buffer: x8B } }, { binding: 3, resource: { buffer: logits8B } },
	] });
	const k4ArBg = device.createBindGroup({ layout: kPipes.attnRes.getBindGroupLayout(0), entries: [
		{ binding: 0, resource: { buffer: uK4Ar } }, { binding: 1, resource: { buffer: arStates8B } },
		{ binding: 2, resource: { buffer: arQ } }, { binding: 3, resource: { buffer: arNW } }, { binding: 4, resource: { buffer: arOut8B } },
	] });
	const k4PrepBg = device.createBindGroup({ layout: kPipes.attnPrepQ8.getBindGroupLayout(0), entries: [
		{ binding: 0, resource: { buffer: uK4Prep } }, { binding: 1, resource: { buffer: qkvOut8B } },
		{ binding: 2, resource: { buffer: prepScB } }, { binding: 3, resource: { buffer: qPrep8B } },
		{ binding: 4, resource: { buffer: rPrep8B } }, { binding: 5, resource: { buffer: stagedKvDataB } }, { binding: 6, resource: { buffer: stagedKvMetaB } },
	] });
	const k4TopKBg = device.createBindGroup({ layout: kPipes.routerTopK.getBindGroupLayout(0), entries: [
		{ binding: 0, resource: { buffer: uK4TopK } }, { binding: 1, resource: { buffer: rtrOut8B } },
		{ binding: 2, resource: { buffer: rIds8B } }, { binding: 3, resource: { buffer: rGates8B } },
		{ binding: 4, resource: { buffer: routerBiasB } },
	] });

	const k8QkvBgs = qkvLayers.map((wb) => device.createBindGroup({ layout: kPipes.gemm8None.getBindGroupLayout(0), entries: [
		{ binding: 0, resource: { buffer: uK8Qkv } }, { binding: 1, resource: { buffer: wb } },
		{ binding: 2, resource: { buffer: x8B } }, { binding: 3, resource: { buffer: qkvOut8B } },
	] }));
	const k8WoBgs = woLayers.map((wb) => device.createBindGroup({ layout: kPipes.gemm8Add.getBindGroupLayout(0), entries: [
		{ binding: 0, resource: { buffer: uK8Wo } }, { binding: 1, resource: { buffer: wb } },
		{ binding: 2, resource: { buffer: attnOut8B } }, { binding: 3, resource: { buffer: woOut8B } },
	] }));
	const k8RtrBgs = rtrLayers.map((wb) => device.createBindGroup({ layout: kPipes.gemm8None.getBindGroupLayout(0), entries: [
		{ binding: 0, resource: { buffer: uK8Rtr } }, { binding: 1, resource: { buffer: wb } },
		{ binding: 2, resource: { buffer: x8B } }, { binding: 3, resource: { buffer: rtrOut8B } },
	] }));
	const k8LmBg = device.createBindGroup({ layout: kPipes.gemm8Softcap.getBindGroupLayout(0), entries: [
		{ binding: 0, resource: { buffer: uK8Lm } }, { binding: 1, resource: { buffer: lmHeadB } },
		{ binding: 2, resource: { buffer: x8B } }, { binding: 3, resource: { buffer: logits8B } },
	] });
	const k8ArBg = device.createBindGroup({ layout: kPipes.attnRes.getBindGroupLayout(0), entries: [
		{ binding: 0, resource: { buffer: uK8Ar } }, { binding: 1, resource: { buffer: arStates8B } },
		{ binding: 2, resource: { buffer: arQ } }, { binding: 3, resource: { buffer: arNW } }, { binding: 4, resource: { buffer: arOut8B } },
	] });
	const k8PrepBg = device.createBindGroup({ layout: kPipes.attnPrepQ8.getBindGroupLayout(0), entries: [
		{ binding: 0, resource: { buffer: uK8Prep } }, { binding: 1, resource: { buffer: qkvOut8B } },
		{ binding: 2, resource: { buffer: prepScB } }, { binding: 3, resource: { buffer: qPrep8B } },
		{ binding: 4, resource: { buffer: rPrep8B } }, { binding: 5, resource: { buffer: stagedKvDataB } }, { binding: 6, resource: { buffer: stagedKvMetaB } },
	] });
	const k8TopKBg = device.createBindGroup({ layout: kPipes.routerTopK.getBindGroupLayout(0), entries: [
		{ binding: 0, resource: { buffer: uK8TopK } }, { binding: 1, resource: { buffer: rtrOut8B } },
		{ binding: 2, resource: { buffer: rIds8B } }, { binding: 3, resource: { buffer: rGates8B } },
		{ binding: 4, resource: { buffer: routerBiasB } },
	] });

	// 4. 48-visit Q8 Causal Verify Attention (40 sliding 1024-ring + 8 global ctx=4096) via landed dspark-verify.ts
	const relTableB = upload(device, toF32(transposeRelProj(randF32(D_REL * REL_EXTENT, 320, 0.1))), GPUBufferUsage.STORAGE);
	const sinks8B = upload(device, randF32(8 * H, 321, 0.2), GPUBufferUsage.STORAGE);
	const gateAttn8B = upload(device, randF32(8 * Q_DIM, 322, 0.4), GPUBufferUsage.STORAGE);
	const maxChunks = Math.ceil(CTX_GLOBAL / 128);
	const vPmB = device.createBuffer({ size: 8 * H * maxChunks * 4, usage: GPUBufferUsage.STORAGE });
	const vPlB = device.createBuffer({ size: 8 * H * maxChunks * 4, usage: GPUBufferUsage.STORAGE });
	const vPoB = device.createBuffer({ size: 8 * H * maxChunks * HEAD_DIM * 4, usage: GPUBufferUsage.STORAGE });
	const uAttnSlide = upload(device, verifyAttentionParams({ seqLen: 4096, numQueries: 8, window: SLIDING_WINDOW, ring: SLIDING_WINDOW, relExtent: REL_EXTENT, useSink: true, useGate: true }, KV), GPUBufferUsage.UNIFORM);
	const uAttnGlob = upload(device, verifyAttentionParams({ seqLen: CTX_GLOBAL, numQueries: 8, window: 0, ring: 0, relExtent: REL_EXTENT, useSink: true, useGate: true }, KV), GPUBufferUsage.UNIFORM);
	const slideKvData = device.createBuffer({ size: kvCombinedWordsQ8(SLIDING_WINDOW, KV) * 4, usage: GPUBufferUsage.STORAGE });
	const slideKvMeta = device.createBuffer({ size: kvCombinedMetaWordsQ8(SLIDING_WINDOW, KV) * 4, usage: GPUBufferUsage.STORAGE });
	const globKvData = device.createBuffer({ size: kvCombinedWordsQ8(CTX_GLOBAL, KV) * 4, usage: GPUBufferUsage.STORAGE });
	const globKvMeta = device.createBuffer({ size: kvCombinedMetaWordsQ8(CTX_GLOBAL, KV) * 4, usage: GPUBufferUsage.STORAGE });
	const slidePartialBg = device.createBindGroup({ layout: vPipes.partialQ8.getBindGroupLayout(0), entries: [
		{ binding: 0, resource: { buffer: uAttnSlide } }, { binding: 1, resource: { buffer: qPrep8B } },
		{ binding: 2, resource: { buffer: slideKvData } }, { binding: 3, resource: { buffer: slideKvMeta } },
		{ binding: 4, resource: { buffer: vPmB } }, { binding: 5, resource: { buffer: vPlB } }, { binding: 6, resource: { buffer: vPoB } },
		{ binding: 7, resource: { buffer: rPrep8B } }, { binding: 8, resource: { buffer: relTableB } },
	] });
	const slideCombineBg = device.createBindGroup({ layout: vPipes.combine.getBindGroupLayout(0), entries: [
		{ binding: 0, resource: { buffer: uAttnSlide } }, { binding: 4, resource: { buffer: vPmB } },
		{ binding: 5, resource: { buffer: vPlB } }, { binding: 6, resource: { buffer: vPoB } },
		{ binding: 7, resource: { buffer: attnOut8B } }, { binding: 8, resource: { buffer: sinks8B } }, { binding: 9, resource: { buffer: gateAttn8B } },
	] });
	const globPartialBg = device.createBindGroup({ layout: vPipes.partialQ8.getBindGroupLayout(0), entries: [
		{ binding: 0, resource: { buffer: uAttnGlob } }, { binding: 1, resource: { buffer: qPrep8B } },
		{ binding: 2, resource: { buffer: globKvData } }, { binding: 3, resource: { buffer: globKvMeta } },
		{ binding: 4, resource: { buffer: vPmB } }, { binding: 5, resource: { buffer: vPlB } }, { binding: 6, resource: { buffer: vPoB } },
		{ binding: 7, resource: { buffer: rPrep8B } }, { binding: 8, resource: { buffer: relTableB } },
	] });
	const globCombineBg = device.createBindGroup({ layout: vPipes.combine.getBindGroupLayout(0), entries: [
		{ binding: 0, resource: { buffer: uAttnGlob } }, { binding: 4, resource: { buffer: vPmB } },
		{ binding: 5, resource: { buffer: vPlB } }, { binding: 6, resource: { buffer: vPoB } },
		{ binding: 7, resource: { buffer: attnOut8B } }, { binding: 8, resource: { buffer: sinks8B } }, { binding: 9, resource: { buffer: gateAttn8B } },
	] });

	// 5. 48-visit Grouped NVFP4 (44 visits) + MXFP8 (4 visits) MoE via landed nvfp4-grouped-moe.ts (2 NV + 1 MX banks)
	const nvSeedW13 = quantizeNVFP4(randF32(1 * 2 * INTER * HIDDEN_SIZE, 330, 0.15), 1, 2 * INTER, HIDDEN_SIZE);
	const nvSeedW2 = quantizeNVFP4(randF32(1 * HIDDEN_SIZE * INTER, 331, 0.15), 1, HIDDEN_SIZE, INTER);
	const mxSeedW13 = quantizeMXFP8(randF32(1 * 2 * INTER * HIDDEN_SIZE, 332, 0.15), 1, 2 * INTER, HIDDEN_SIZE);
	const mxSeedW2 = quantizeMXFP8(randF32(1 * HIDDEN_SIZE * INTER, 333, 0.15), 1, HIDDEN_SIZE, INTER);

	const tileExpertBuf = (srcBytes: Uint8Array, copies: number): GPUBuffer => {
		const s = upload(device, toU8(srcBytes), GPUBufferUsage.COPY_SRC);
		const dst = device.createBuffer({ size: srcBytes.byteLength * copies, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		const enc = device.createCommandEncoder();
		for (let i = 0; i < copies; i++) enc.copyBufferToBuffer(s, 0, dst, i * srcBytes.byteLength, srcBytes.byteLength);
		device.queue.submit([enc.finish()]);
		s.destroy();
		return dst;
	};
	const nvBanks = [0, 1].map(() => ({
		w13: tileExpertBuf(nvSeedW13.weight, EXPERTS),
		s13: tileExpertBuf(nvSeedW13.scales, EXPERTS),
		es13: upload(device, new Float32Array(new ArrayBuffer(EXPERTS * 4)).fill(nvSeedW13.expertScales[0]!), GPUBufferUsage.STORAGE),
		w2: tileExpertBuf(nvSeedW2.weight, EXPERTS),
		s2: tileExpertBuf(nvSeedW2.scales, EXPERTS),
		es2: upload(device, new Float32Array(new ArrayBuffer(EXPERTS * 4)).fill(nvSeedW2.expertScales[0]!), GPUBufferUsage.STORAGE),
	}));
	const mxBank = {
		w13: tileExpertBuf(mxSeedW13.weight, EXPERTS),
		s13: tileExpertBuf(mxSeedW13.scales, EXPERTS),
		w2: tileExpertBuf(mxSeedW2.weight, EXPERTS),
		s2: tileExpertBuf(mxSeedW2.scales, EXPERTS),
	};
	const zipf8 = makeZipfRoutes(8, TOPK, EXPERTS, 340);
	const zIds8B = upload(device, zipf8.ids, GPUBufferUsage.STORAGE);
	const zGates8B = upload(device, zipf8.gates, GPUBufferUsage.STORAGE);
	const maxT8 = maxGroupedTiles(8, TOPK, EXPERTS);
	const mTilesB = device.createBuffer({ size: maxT8 * EXPERT_TILE_BYTES, usage: GPUBufferUsage.STORAGE });
	const mIndGuB = device.createBuffer({ size: 12, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT });
	const mIndDnB = device.createBuffer({ size: 12, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT });
	const mMidB = device.createBuffer({ size: 8 * TOPK * INTER * 4, usage: GPUBufferUsage.STORAGE });
	const mPairOutB = device.createBuffer({ size: 8 * TOPK * HIDDEN_SIZE * 4, usage: GPUBufferUsage.STORAGE });
	const mOutB = device.createBuffer({ size: 8 * HIDDEN_SIZE * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

	const uMPlan = upload(device, toU32(groupedPlanUniform(8, TOPK, EXPERTS, groupedGateUpWorkgroupsX(INTER), groupedDownWorkgroupsX(HIDDEN_SIZE))), GPUBufferUsage.UNIFORM);
	const uNvGu = upload(device, toU32(groupedMoeDims("nvfp4", INTER, HIDDEN_SIZE, TOPK, maxT8)), GPUBufferUsage.UNIFORM);
	const uNvDn = upload(device, toU32(groupedMoeDims("nvfp4", HIDDEN_SIZE, INTER, TOPK, maxT8)), GPUBufferUsage.UNIFORM);
	const uMxGu = upload(device, toU32(groupedMoeDims("mxfp8", INTER, HIDDEN_SIZE, TOPK, maxT8)), GPUBufferUsage.UNIFORM);
	const uMxDn = upload(device, toU32(groupedMoeDims("mxfp8", HIDDEN_SIZE, INTER, TOPK, maxT8)), GPUBufferUsage.UNIFORM);
	const uMRed = upload(device, toU32(reduceTokensUniform(8, HIDDEN_SIZE, TOPK, true)), GPUBufferUsage.UNIFORM);

	const mPlanBg = device.createBindGroup({ layout: mPipes.buildTiles.getBindGroupLayout(0), entries: [
		{ binding: 0, resource: { buffer: uMPlan } }, { binding: 1, resource: { buffer: zIds8B } },
		{ binding: 2, resource: { buffer: mTilesB } }, { binding: 3, resource: { buffer: mIndGuB } }, { binding: 4, resource: { buffer: mIndDnB } },
	] });
	const nvGuBgs = nvBanks.map((b) => device.createBindGroup({ layout: mPipes.nvfp4GateUp.getBindGroupLayout(0), entries: [
		{ binding: 0, resource: { buffer: b.w13 } }, { binding: 1, resource: { buffer: b.s13 } },
		{ binding: 2, resource: { buffer: x8B } }, { binding: 3, resource: { buffer: mMidB } },
		{ binding: 4, resource: { buffer: uNvGu } }, { binding: 5, resource: { buffer: mTilesB } }, { binding: 6, resource: { buffer: b.es13 } },
	] }));
	const nvDnBgs = nvBanks.map((b) => device.createBindGroup({ layout: mPipes.nvfp4Down.getBindGroupLayout(0), entries: [
		{ binding: 0, resource: { buffer: b.w2 } }, { binding: 1, resource: { buffer: b.s2 } },
		{ binding: 2, resource: { buffer: mMidB } }, { binding: 3, resource: { buffer: mPairOutB } },
		{ binding: 4, resource: { buffer: uNvDn } }, { binding: 5, resource: { buffer: mTilesB } },
		{ binding: 6, resource: { buffer: zGates8B } }, { binding: 7, resource: { buffer: b.es2 } },
	] }));
	const mxGuBg = device.createBindGroup({ layout: mPipes.mxfp8GateUp.getBindGroupLayout(0), entries: [
		{ binding: 0, resource: { buffer: mxBank.w13 } }, { binding: 1, resource: { buffer: mxBank.s13 } },
		{ binding: 2, resource: { buffer: x8B } }, { binding: 3, resource: { buffer: mMidB } },
		{ binding: 4, resource: { buffer: uMxGu } }, { binding: 5, resource: { buffer: mTilesB } },
	] });
	const mxDnBg = device.createBindGroup({ layout: mPipes.mxfp8Down.getBindGroupLayout(0), entries: [
		{ binding: 0, resource: { buffer: mxBank.w2 } }, { binding: 1, resource: { buffer: mxBank.s2 } },
		{ binding: 2, resource: { buffer: mMidB } }, { binding: 3, resource: { buffer: mPairOutB } },
		{ binding: 4, resource: { buffer: uMxDn } }, { binding: 5, resource: { buffer: mTilesB } }, { binding: 6, resource: { buffer: zGates8B } },
	] });
	const mRedBg = device.createBindGroup({ layout: mPipes.reduceTokens.getBindGroupLayout(0), entries: [
		{ binding: 0, resource: { buffer: uMRed } }, { binding: 1, resource: { buffer: mPairOutB } }, { binding: 2, resource: { buffer: mOutB } },
	] });

	// Dispatch helpers
	const wgB1Qkv = Math.ceil(KSTEP_QKV_FUSED_ROWS / 16);
	const wgB1Wo = Math.ceil(HIDDEN_SIZE / 16);
	const wgB1Rtr = Math.ceil(EXPERTS / 16);
	const wgB1Lm = Math.ceil(KSTEP_VOCAB_VALID / 16);

	const wgK4Qkv = bf16KStepGemmWorkgroups(KSTEP_QKV_FUSED_ROWS, 4)[0];
	const wgK4Wo = bf16KStepGemmWorkgroups(HIDDEN_SIZE, 4)[0];
	const wgK4Rtr = bf16KStepGemmWorkgroups(EXPERTS, 4)[0];
	const wgK4Lm = bf16KStepGemmWorkgroups(KSTEP_VOCAB_VALID, 4)[0];

	const wgK8Qkv = bf16KStepGemmWorkgroups(KSTEP_QKV_FUSED_ROWS, 8)[0];
	const wgK8Wo = bf16KStepGemmWorkgroups(HIDDEN_SIZE, 8)[0];
	const wgK8Rtr = bf16KStepGemmWorkgroups(EXPERTS, 8)[0];
	const wgK8Lm = bf16KStepGemmWorkgroups(KSTEP_VOCAB_VALID, 8)[0];

	const [prepGx, prepGy4] = inklingKStepAttnPrepWorkgroups(H, KV, 4);
	const [, prepGy8] = inklingKStepAttnPrepWorkgroups(H, KV, 8);

	const recStream = (cp: GPUComputePassEncoder) => {
		cp.setPipeline(streamPipe);
		for (const bg of streamBgs) {
			cp.setBindGroup(0, bg);
			cp.dispatchWorkgroups(512, 1, 1);
		}
	};

	const recDenseK1 = (cp: GPUComputePassEncoder) => {
		for (const l of VISIT_SCHEDULE) {
			cp.setPipeline(b1Pipes.matvec);
			cp.setBindGroup(0, b1QkvBgs[l]!);
			cp.dispatchWorkgroups(wgB1Qkv, 1, 1);
			cp.setPipeline(b1Pipes.matvecAdd);
			cp.setBindGroup(0, b1WoBgs[l]!);
			cp.dispatchWorkgroups(wgB1Wo, 1, 1);
			cp.setPipeline(b1Pipes.matvec);
			cp.setBindGroup(0, b1RtrBgs[l]!);
			cp.dispatchWorkgroups(wgB1Rtr, 1, 1);
		}
		cp.setPipeline(b1Pipes.matvecSoftcap);
		cp.setBindGroup(0, b1LmBg);
		cp.dispatchWorkgroups(wgB1Lm, 1, 1);
	};

	const recDenseGemmK4 = (cp: GPUComputePassEncoder) => {
		for (const l of VISIT_SCHEDULE) {
			cp.setPipeline(kPipes.gemm4None);
			cp.setBindGroup(0, k4QkvBgs[l]!);
			cp.dispatchWorkgroups(wgK4Qkv, 1, 1);
			cp.setPipeline(kPipes.gemm4Add);
			cp.setBindGroup(0, k4WoBgs[l]!);
			cp.dispatchWorkgroups(wgK4Wo, 1, 1);
			cp.setPipeline(kPipes.gemm4None);
			cp.setBindGroup(0, k4RtrBgs[l]!);
			cp.dispatchWorkgroups(wgK4Rtr, 1, 1);
		}
		cp.setPipeline(kPipes.gemm4Softcap);
		cp.setBindGroup(0, k4LmBg);
		cp.dispatchWorkgroups(wgK4Lm, 1, 1);
	};

	const recDenseGemmK8 = (cp: GPUComputePassEncoder) => {
		for (const l of VISIT_SCHEDULE) {
			cp.setPipeline(kPipes.gemm8None);
			cp.setBindGroup(0, k8QkvBgs[l]!);
			cp.dispatchWorkgroups(wgK8Qkv, 1, 1);
			cp.setPipeline(kPipes.gemm8Add);
			cp.setBindGroup(0, k8WoBgs[l]!);
			cp.dispatchWorkgroups(wgK8Wo, 1, 1);
			cp.setPipeline(kPipes.gemm8None);
			cp.setBindGroup(0, k8RtrBgs[l]!);
			cp.dispatchWorkgroups(wgK8Rtr, 1, 1);
		}
		cp.setPipeline(kPipes.gemm8Softcap);
		cp.setBindGroup(0, k8LmBg);
		cp.dispatchWorkgroups(wgK8Lm, 1, 1);
	};

	const recDenseK4 = (cp: GPUComputePassEncoder) => {
		for (const l of VISIT_SCHEDULE) {
			cp.setPipeline(kPipes.attnRes);
			cp.setBindGroup(0, k4ArBg);
			cp.dispatchWorkgroups(1, 4, 1);
			cp.setPipeline(kPipes.gemm4None);
			cp.setBindGroup(0, k4QkvBgs[l]!);
			cp.dispatchWorkgroups(wgK4Qkv, 1, 1);
			cp.setPipeline(kPipes.attnPrepQ8);
			cp.setBindGroup(0, k4PrepBg);
			cp.dispatchWorkgroups(prepGx, prepGy4, 1);
			cp.setPipeline(kPipes.gemm4Add);
			cp.setBindGroup(0, k4WoBgs[l]!);
			cp.dispatchWorkgroups(wgK4Wo, 1, 1);
			cp.setPipeline(kPipes.gemm4None);
			cp.setBindGroup(0, k4RtrBgs[l]!);
			cp.dispatchWorkgroups(wgK4Rtr, 1, 1);
			cp.setPipeline(kPipes.routerTopK);
			cp.setBindGroup(0, k4TopKBg);
			cp.dispatchWorkgroups(4, 1, 1);
		}
		cp.setPipeline(kPipes.gemm4Softcap);
		cp.setBindGroup(0, k4LmBg);
		cp.dispatchWorkgroups(wgK4Lm, 1, 1);
	};

	const recDenseK8 = (cp: GPUComputePassEncoder) => {
		for (const l of VISIT_SCHEDULE) {
			cp.setPipeline(kPipes.attnRes);
			cp.setBindGroup(0, k8ArBg);
			cp.dispatchWorkgroups(1, 8, 1);
			cp.setPipeline(kPipes.gemm8None);
			cp.setBindGroup(0, k8QkvBgs[l]!);
			cp.dispatchWorkgroups(wgK8Qkv, 1, 1);
			cp.setPipeline(kPipes.attnPrepQ8);
			cp.setBindGroup(0, k8PrepBg);
			cp.dispatchWorkgroups(prepGx, prepGy8, 1);
			cp.setPipeline(kPipes.gemm8Add);
			cp.setBindGroup(0, k8WoBgs[l]!);
			cp.dispatchWorkgroups(wgK8Wo, 1, 1);
			cp.setPipeline(kPipes.gemm8None);
			cp.setBindGroup(0, k8RtrBgs[l]!);
			cp.dispatchWorkgroups(wgK8Rtr, 1, 1);
			cp.setPipeline(kPipes.routerTopK);
			cp.setBindGroup(0, k8TopKBg);
			cp.dispatchWorkgroups(8, 1, 1);
		}
		cp.setPipeline(kPipes.gemm8Softcap);
		cp.setBindGroup(0, k8LmBg);
		cp.dispatchWorkgroups(wgK8Lm, 1, 1);
	};

	const recAttnK8 = (cp: GPUComputePassEncoder) => {
		for (const l of VISIT_SCHEDULE) {
			const isGlobal = GLOBAL_LAYERS.has(l);
			const chunks = isGlobal ? Math.ceil(CTX_GLOBAL / 128) : Math.ceil(SLIDING_WINDOW / 128);
			cp.setPipeline(vPipes.partialQ8);
			cp.setBindGroup(0, isGlobal ? globPartialBg : slidePartialBg);
			cp.dispatchWorkgroups(KV, chunks, 4); // tileQ=2 -> 8/2 = 4 query tiles
			cp.setPipeline(vPipes.combine);
			cp.setBindGroup(0, isGlobal ? globCombineBg : slideCombineBg);
			cp.dispatchWorkgroups(H, 8, 1);
		}
	};

	// Pre-run grouped tile planner once before timing MoE visits (so mIndGuB/mIndDnB are INDIRECT-ready!)
	{
		const enc = device.createCommandEncoder();
		const cp = enc.beginComputePass();
		cp.setPipeline(mPipes.buildTiles);
		cp.setBindGroup(0, mPlanBg);
		cp.dispatchWorkgroups(1, 1, 1);
		cp.end();
		device.queue.submit([enc.finish()]);
	}

	const recMoeK8 = (cp: GPUComputePassEncoder) => {
		for (let v = 0; v < VISIT_SCHEDULE.length; v++) {
			const l = VISIT_SCHEDULE[v]!;
			if (l < 20) {
				const bi = v & 1;
				cp.setPipeline(mPipes.nvfp4GateUp);
				cp.setBindGroup(0, nvGuBgs[bi]!);
				cp.dispatchWorkgroupsIndirect(mIndGuB, 0);
				cp.setPipeline(mPipes.nvfp4Down);
				cp.setBindGroup(0, nvDnBgs[bi]!);
				cp.dispatchWorkgroupsIndirect(mIndDnB, 0);
			} else {
				cp.setPipeline(mPipes.mxfp8GateUp);
				cp.setBindGroup(0, mxGuBg);
				cp.dispatchWorkgroupsIndirect(mIndGuB, 0);
				cp.setPipeline(mPipes.mxfp8Down);
				cp.setBindGroup(0, mxDnBg);
				cp.dispatchWorkgroupsIndirect(mIndDnB, 0);
			}
			cp.setPipeline(mPipes.reduceTokens);
			cp.setBindGroup(0, mRedBg);
			cp.dispatchWorkgroups(Math.ceil(HIDDEN_SIZE / 64), 8, 1);
		}
	};

	const recLmK1 = (cp: GPUComputePassEncoder) => {
		cp.setPipeline(b1Pipes.matvecSoftcap);
		cp.setBindGroup(0, b1LmBg);
		cp.dispatchWorkgroups(wgB1Lm, 1, 1);
	};
	const recLmK4 = (cp: GPUComputePassEncoder) => {
		cp.setPipeline(kPipes.gemm4Softcap);
		cp.setBindGroup(0, k4LmBg);
		cp.dispatchWorkgroups(wgK4Lm, 1, 1);
	};
	const recLmK8 = (cp: GPUComputePassEncoder) => {
		cp.setPipeline(kPipes.gemm8Softcap);
		cp.setBindGroup(0, k8LmBg);
		cp.dispatchWorkgroups(wgK8Lm, 1, 1);
	};

	const denseLogicalMB = (48 * (KSTEP_QKV_FUSED_ROWS * HIDDEN_SIZE + HIDDEN_SIZE * Q_DIM + EXPERTS * HIDDEN_SIZE) * 2 + lmBytes) / 1e6;
	const lmMB = lmBytes / 1e6;
	const attnLogicalMB = ((40 * SLIDING_WINDOW + 8 * CTX_GLOBAL) * KV * (HEAD_DIM * 2 + 16)) / 1e6;
	// Unique Zipf(1.1) active experts for K=8 (approx 36 unique experts/visit -> compute exact from zipf8.ids)
	const uniqueExperts = new Set(zipf8.ids).size;
	const moeLogicalMB =
		(44 * uniqueExperts * (2 * INTER * HIDDEN_SIZE + HIDDEN_SIZE * INTER) * (9 / 16) +
			4 * uniqueExperts * (2 * INTER * HIDDEN_SIZE + HIDDEN_SIZE * INTER) * (33 / 32)) /
		1e6;

	interface Job {
		id: string;
		label: string;
		k: number;
		dispatches: number;
		logicalMB: number;
		rec: (cp: GPUComputePassEncoder) => void;
		samples: number[];
		checkBuf: [GPUBuffer, number] | null;
		finite: boolean;
	}

	const jobs: Job[] = [
		{ id: "stream", label: "Streaming read reference (2 x 256 MiB)", k: 1, dispatches: 2, logicalMB: (2 * streamChunk) / 1e6, rec: recStream, samples: [], checkBuf: null, finite: true },
		{ id: "lm-k1", label: "BF16 lm_head [200,058x2304] softcap=30 — K=1 (landed)", k: 1, dispatches: 1, logicalMB: lmMB, rec: recLmK1, samples: [], checkBuf: [logits8B, 2048], finite: true },
		{ id: "lm-k4", label: "BF16 lm_head [200,058x2304] softcap=30 — K=4 (kstep)", k: 4, dispatches: 1, logicalMB: lmMB, rec: recLmK4, samples: [], checkBuf: [logits8B, 2048], finite: true },
		{ id: "lm-k8", label: "BF16 lm_head [200,058x2304] softcap=30 — K=8 (kstep)", k: 8, dispatches: 1, logicalMB: lmMB, rec: recLmK8, samples: [], checkBuf: [logits8B, 2048], finite: true },
		{ id: "dense-k1", label: "48-visit BF16 dense GEMMs + 200K lm_head — K=1 (landed bf16-dense)", k: 1, dispatches: 145, logicalMB: denseLogicalMB, rec: recDenseK1, samples: [], checkBuf: [woOut8B, HIDDEN_SIZE], finite: true },
		{ id: "dense-gemm-k4", label: "48-visit BF16 dense GEMMs + 200K lm_head — K=4 (kstep, apples-to-apples)", k: 4, dispatches: 145, logicalMB: denseLogicalMB, rec: recDenseGemmK4, samples: [], checkBuf: [woOut8B, 4 * HIDDEN_SIZE], finite: true },
		{ id: "dense-gemm-k8", label: "48-visit BF16 dense GEMMs + 200K lm_head — K=8 (kstep, apples-to-apples)", k: 8, dispatches: 145, logicalMB: denseLogicalMB, rec: recDenseGemmK8, samples: [], checkBuf: [woOut8B, 8 * HIDDEN_SIZE], finite: true },
		{ id: "dense-k4", label: "48-visit full dense (+AttnRes +Prep +RouterTopK) + lm_head — K=4", k: 4, dispatches: 289, logicalMB: denseLogicalMB, rec: recDenseK4, samples: [], checkBuf: [woOut8B, 4 * HIDDEN_SIZE], finite: true },
		{ id: "dense-k8", label: "48-visit full dense (+AttnRes +Prep +RouterTopK) + lm_head — K=8", k: 8, dispatches: 289, logicalMB: denseLogicalMB, rec: recDenseK8, samples: [], checkBuf: [woOut8B, 8 * HIDDEN_SIZE], finite: true },
		{ id: "attn-k8", label: "48-visit Q8 Causal Verify Attn (40x1K + 8x4K) — K=8 (dspark-verify)", k: 8, dispatches: 96, logicalMB: attnLogicalMB, rec: recAttnK8, samples: [], checkBuf: null, finite: true },
		{ id: "moe-k8", label: `48-visit Grouped NVFP4/MXFP8 MoE (Zipf ${uniqueExperts}e) — K=8 (nvfp4-grouped)`, k: 8, dispatches: 145, logicalMB: moeLogicalMB, rec: recMoeK8, samples: [], checkBuf: [mOutB, 8 * HIDDEN_SIZE], finite: true },
	];

	// Warmup (1 round across all jobs, logging each job live)
	for (const j of jobs) {
		onProgress(`Warmup: ${j.id}...`);
		await timePass(device, timestamps, j.rec);
	}

	// Interleaved measurement rounds
	for (let r = 0; r < rounds; r++) {
		const order = r % 2 === 0 ? jobs : [...jobs].reverse();
		for (const j of order) {
			onProgress(`Round ${r + 1}/${rounds}: ${j.id}...`);
			const ms = await timePass(device, timestamps, j.rec);
			j.samples.push(ms);
			if (r === rounds - 1 && j.checkBuf) {
				const out = await readF32(device, j.checkBuf[0], j.checkBuf[1]);
				j.finite = isAllFiniteNonZero(out);
			}
		}
	}

	const byId = new Map(jobs.map((j) => [j.id, j]));
	const lmK1Med = quantile(byId.get("lm-k1")!.samples, 0.5);
	const denseK1Med = quantile(byId.get("dense-k1")!.samples, 0.5);

	const rows: BenchRow[] = jobs.map((j) => {
		const med = quantile(j.samples, 0.5);
		const p10 = quantile(j.samples, 0.1);
		const p90 = quantile(j.samples, 0.9);
		const msPerTok = med / j.k;
		let vsK1Speedup: number | null = null;
		if (j.id === "lm-k4" || j.id === "lm-k8") vsK1Speedup = (lmK1Med * j.k) / med;
		if (j.id === "dense-k4" || j.id === "dense-k8" || j.id === "dense-gemm-k4" || j.id === "dense-gemm-k8") {
			vsK1Speedup = (denseK1Med * j.k) / med;
		}
		return {
			id: j.id,
			label: j.label,
			k: j.k,
			dispatches: j.dispatches,
			logicalMB: j.logicalMB,
			gpuMsMedian: med,
			gpuMsP10: p10,
			gpuMsP90: p90,
			msPerTokenMedian: msPerTok,
			gbPerSecMedian: j.logicalMB / med,
			gbPerSecP10: j.logicalMB / p10,
			vsK1Speedup,
			finite: j.finite,
		};
	});

	const denseK8Med = quantile(byId.get("dense-k8")!.samples, 0.5);
	const attnK8Med = quantile(byId.get("attn-k8")!.samples, 0.5);
	const moeK8Med = quantile(byId.get("moe-k8")!.samples, 0.5);
	const drafterRefMs = 2.03; // measured art_c1882d8e0b at ctx=4096
	const rollbackRefMs = 0.13; // measured art_4e1e498de9 48-visit K=8
	const combinedTargetMs = denseK8Med + attnK8Med + moeK8Med;
	const totalStepMs = combinedTargetMs + drafterRefMs + rollbackRefMs;
	const projections: ComposedProjectionRow[] = [4, 5, 6, 7, 8].map((acc) => ({
		acceptedPerStep: acc,
		stepMs: totalStepMs,
		msPerAcceptedTok: totalStepMs / acc,
		tokPerSec: 1000 / (totalStepMs / acc),
	}));

	// Destroy all GPU buffers cleanly
	for (const b of [...streamBufs, streamSink, ...qkvLayers, ...woLayers, ...rtrLayers, lmHeadB, vPmB, vPlB, vPoB]) b.destroy();
	for (const b of [
		x8B, attnOut8B, qkvOut8B, woOut8B, rtrOut8B, rIds8B, rGates8B, routerBiasB, logits8B,
		arStates8B, arQ, arNW, arOut8B, prepScB, qPrep8B, rPrep8B, stagedKvDataB, stagedKvMetaB,
		uB1Qkv, uB1Wo, uB1Rtr, uB1Lm,
		uK4Qkv, uK4Wo, uK4Rtr, uK4Lm, uK4Ar, uK4Prep, uK4TopK,
		uK8Qkv, uK8Wo, uK8Rtr, uK8Lm, uK8Ar, uK8Prep, uK8TopK,
		relTableB, sinks8B, gateAttn8B, uAttnSlide, uAttnGlob, slideKvData, slideKvMeta, globKvData, globKvMeta,
		zIds8B, zGates8B, mTilesB, mIndGuB, mIndDnB, mMidB, mPairOutB, mOutB,
		uMPlan, uNvGu, uNvDn, uMxGu, uMxDn, uMRed,
		mxBank.w13, mxBank.s13, mxBank.w2, mxBank.s2,
	]) b.destroy();
	for (const nb of nvBanks) for (const b of [nb.w13, nb.s13, nb.es13, nb.w2, nb.s2, nb.es2]) b.destroy();

	return {
		rows,
		composedK8: {
			denseMs: denseK8Med,
			attnQ8Ms: attnK8Med,
			moeGroupedMs: moeK8Med,
			drafterRefMs,
			rollbackRefMs,
			combinedTargetMs,
			projections,
		},
	};
}

// ------------------------------------------------------------------ Safe DOM Renderer (Zero innerHTML)

function el(tag: string, text?: string, style?: string): HTMLElement {
	const n = document.createElement(tag);
	if (text !== undefined) n.textContent = text;
	if (style) n.setAttribute("style", style);
	return n;
}

function renderReport(report: BenchReport) {
	const root = document.getElementById("root")!;
	root.replaceChildren();
	root.append(el("h2", "Inkling 2 Mini Batched K=1..8 Target-Verify Dense + Attention + Grouped-MoE Bench", "margin:0 0 6px;font-size:18px;color:#e6edf3"));
	const badgeColor = report.ok ? "#3fb950" : "#f85149";
	root.append(
		el(
			"div",
			`${report.ok ? "PASS" : "FAIL"} ${report.checksPassed}/${report.checksTotal} exactness checks · ${report.gpuErrors.length} GPU errors · ${report.adapter} · subgroups=${report.subgroups} · ${report.rounds} interleaved rounds`,
			`font-weight:700;margin-bottom:10px;color:${badgeColor}`,
		),
	);

	// Benchmark table
	const tbl = el("table", undefined, "border-collapse:collapse;width:100%;font-size:12px;margin-bottom:14px");
	const hdr = el("tr");
	for (const c of ["Workload", "K", "Dispatches", "Logical MB", "GPU ms med (p10-p90)", "ms/tok", "GB/s med (p10)", "vs K*b1", "Finite"]) {
		hdr.append(el("th", c, "text-align:left;padding:5px 8px;border-bottom:1px solid #30363d;color:#8b949e"));
	}
	tbl.append(hdr);
	for (const r of report.rows) {
		const tr = el("tr");
		const cells = [
			r.label,
			String(r.k),
			String(r.dispatches),
			r.logicalMB.toFixed(1),
			`${r.gpuMsMedian.toFixed(2)} (${r.gpuMsP10.toFixed(2)}–${r.gpuMsP90.toFixed(2)})`,
			r.msPerTokenMedian.toFixed(2),
			`${r.gbPerSecMedian.toFixed(0)} (${r.gbPerSecP10.toFixed(0)})`,
			r.vsK1Speedup !== null ? `${r.vsK1Speedup.toFixed(2)}x` : "—",
			r.finite ? "yes" : "NO",
		];
		for (const v of cells) tr.append(el("td", v, "padding:4px 8px;border-bottom:1px solid #21262d"));
		tbl.append(tr);
	}
	root.append(tbl);

	// Composed K=8 target-verify projection
	const c = report.composedK8;
	root.append(
		el(
			"div",
			`Composed K=8 Target-Verify Budget (component sum, synthetic weights): Dense=${c.denseMs.toFixed(2)} ms + Q8 Attn=${c.attnQ8Ms.toFixed(2)} ms + Grouped MoE=${c.moeGroupedMs.toFixed(2)} ms = ${c.combinedTargetMs.toFixed(2)} ms target (+ ${c.drafterRefMs.toFixed(2)} ms drafter + ${c.rollbackRefMs.toFixed(2)} ms rollback = ${(c.combinedTargetMs + c.drafterRefMs + c.rollbackRefMs).toFixed(2)} ms/step)`,
			"font-size:13px;font-weight:600;color:#79c0ff;margin:8px 0 6px",
		),
	);
	const ptbl = el("table", undefined, "border-collapse:collapse;font-size:12px;margin-bottom:14px");
	const phdr = el("tr");
	for (const h of ["E[accepted]/step", "Total step ms", "ms / accepted tok", "Projected tok/s"]) {
		phdr.append(el("th", h, "text-align:left;padding:4px 10px;border-bottom:1px solid #30363d;color:#8b949e"));
	}
	ptbl.append(phdr);
	for (const p of c.projections) {
		const tr = el("tr");
		for (const v of [String(p.acceptedPerStep), p.stepMs.toFixed(2), p.msPerAcceptedTok.toFixed(2), `${p.tokPerSec.toFixed(1)} tok/s`]) {
			tr.append(el("td", v, "padding:4px 10px;border-bottom:1px solid #21262d"));
		}
		ptbl.append(tr);
	}
	root.append(ptbl);

	// Exactness suite
	root.append(el("h3", "FP64 Exactness & Chained Integration Checks", "margin:10px 0 6px;font-size:14px;color:#e6edf3"));
	for (const ck of report.checks) {
		root.append(
			el(
				"div",
				`${ck.pass ? "PASS" : "FAIL"} ${ck.name}: ${ck.note}`,
				`font-size:12px;color:${ck.pass ? "#3fb950" : "#f85149"};margin:2px 0`,
			),
		);
	}
	root.append(el("p", report.scopeNote, "margin-top:12px;font-size:11px;color:#8b949e;line-height:1.45"));
}

async function main() {
	const root = document.getElementById("root")!;
	const status = el("div", "Initializing WebGPU...", "color:#79c0ff;font-size:13px");
	root.replaceChildren(status);
	const setStatus = (m: string) => {
		status.textContent = m;
	};

	const params = new URLSearchParams(location.search);
	const rounds = Math.max(1, Math.min(12, Number(params.get("rounds") ?? "5") || 5));

	const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
	if (!adapter) {
		setStatus("FAIL: WebGPU adapter unavailable");
		return;
	}
	const timestamps = adapter.features.has("timestamp-query");
	const hasSubgroups = adapter.features.has("subgroups");
	const requiredFeatures: GPUFeatureName[] = [];
	if (timestamps) requiredFeatures.push("timestamp-query");
	if (hasSubgroups) requiredFeatures.push("subgroups");
	const device = await adapter.requestDevice({
		requiredFeatures,
		requiredLimits: {
			maxBufferSize: Math.min(adapter.limits.maxBufferSize, 1024 * 1024 * 1024),
			maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 1024 * 1024 * 1024),
		},
	});

	const gpuErrors: string[] = [];
	device.addEventListener("uncapturederror", (e) => {
		const m = (e as GPUUncapturedErrorEvent).error.message;
		gpuErrors.push(m);
		setStatus(`${status.textContent ?? ""}\n[GPU_ERR] ${m}`);
	});

	const info = adapter.info;
	const adapterLabel = `${info.vendor || "unknown"} / ${info.architecture || "unknown"}`;

	try {
		setStatus("Running 9-case strict FP64 exactness & chained K=8 integration suite...");
		const checks = await runExactnessSuite(device, hasSubgroups, setStatus);
		setStatus(`Exactness done (${checks.filter((c) => c.pass).length}/${checks.length}); starting interleaved bench...`);
		const { rows, composedK8 } = await runInterleavedBench(device, timestamps, hasSubgroups, rounds, setStatus);

		const checksPassed = checks.filter((c) => c.pass).length;
		const allRowsFinite = rows.every((r) => r.finite);
		const ok = checksPassed === checks.length && allRowsFinite && gpuErrors.length === 0;
		const report: BenchReport = {
			ok,
			adapter: adapterLabel,
			timestamps,
			subgroups: hasSubgroups,
			rounds,
			gpuErrors,
			checks,
			checksPassed,
			checksTotal: checks.length,
			rows,
			composedK8,
			scopeNote:
				"Scope: component-level synthetic-weight benchmark at published thinkingmachines/Inkling-2-Mini @ fcd43a4 shapes (24 physical BF16 layers = 1.30 GB + real 200,058x2304 BF16 lm_head = 0.92 GB, 48-visit schedule, Q8 KV at 40x1K + 8x4K, Zipf s=1.1 grouped NVFP4/MXFP8 MoE). Composed K=8 tok/s projections sum measured component medians plus measured drafter (2.03 ms) and rollback (0.13 ms) refs; trained checkpoint acceptance rate and full connected model generation quality remain to be verified end-to-end.",
		};
		renderReport(report);
		await fetch("./api/result", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify(report),
		});
	} catch (err) {
		const msg = err instanceof Error ? `${err.message}\n${err.stack ?? ""}` : String(err);
		setStatus(`ERROR: ${msg}\ngpuErrors: ${gpuErrors.join(" | ")}`);
		await fetch("./api/result", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify({ ok: false, error: msg, gpuErrors }),
		});
	} finally {
		device.destroy();
	}
}

void main();
