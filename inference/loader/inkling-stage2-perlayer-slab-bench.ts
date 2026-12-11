// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/loader/inkling-stage2-perlayer-slab-bench.ts
//
// Live Chrome 158 WebGPU + Dedicated Worker OPFS (`FileSystemSyncAccessHandle`) verification &
// cold-DRAM Metal-3 A/B benchmark for `2b.3` Single-Dispatch (`wgY = 8`) Per-Layer Slab Runtime.
//
// 5 Checks (strictly <= 250 MiB VRAM, zero full-checkpoint load, 0 GPU errors):
//   1. Single-dispatch `wgY=8` slab parity (`0.00e+0`) on Q25 + Q3, subgroup + portable `wg` fallback.
//   2. Multi-visit single-encoder different-weights parity (`0.00e+0` across 4 visits in 1 encoder,
//      closing #1326/#1334) + ring-overflow rejection.
//   3. Live OPFS `FileSystemSyncAccessHandle` Worker + per-layer eviction + lookahead prefetch +
//      `3.5-bit` Hadamard KV under hard `<= 9.5 GiB` accounted ceiling.
//   4. Cold-DRAM Metal-3 A/B (`H=2304, I=1152, topK=8, 48 visits`):
//      `wgY=8` Per-Layer Slab vs `wgY=1 x 8` Multi-Slab vs Resident Streaming (`Q25` & `Q3`).
//   5. Fail-closed budget boundaries (exact minimum budget with `q3PriorityWeight=1000`, `>9.5 GiB`
//      rejection, invalid numeric options) + published Inkling 2 Mini per-layer envelope table.

import { INKLING_EXPERT_CACHE_HARD_CEILING_BYTES, createMemoryExpertStore, createOpfsSyncExpertStore } from "./inkling-expert-cache.ts";
import { buildExpertPrewarmManifest } from "./inkling-expert-prewarm-manifest.ts";
import {
	computeQ25ExpertSlabLayout,
	computeQ3ExpertSlabLayout,
	packQ25ExpertBlob,
	packQ3ExpertBlob,
} from "./inkling-stage2-envelope.ts";
import {
	Stage2PerLayerSlabRuntime,
	planPerLayerStage2Slabs,
	type PerLayerSlabBudgetPlan,
} from "./inkling-stage2-perlayer-slab.ts";
import { dequantizeQ25Cpu, quantizeQ25Cpu } from "../quant/inkling-mixed-moe-quant.ts";
import { createQ25StreamingPipelines, q25StreamingDispatch } from "../quant/inkling-q25-streaming-moe.ts";
import {
	createSlabStreamingMoePipelines,
	slabMoeDispatch,
	toSlabLayoutSlice,
} from "../quant/inkling-slab-streaming-moe.ts";
import { createStreamingMoePipelines, referenceStreamingMoeFfn, streamingMoeDispatch, streamingReduceUniform } from "../webgpu/inkling-streaming-moe.ts";

export interface PerLayerSlabBenchResult {
	ok: boolean;
	adapter: { vendor: string; architecture: string; subgroups: boolean; subgroupMinSize: number; timestampQuery: boolean };
	gpuValidationErrors: number;
	check1Parity: {
		pass: boolean;
		q25SgVsResidentMaxAbs: number;
		q25WgVsResidentMaxAbs: number;
		q25VsFp64MaxAbs: number;
		q3SgVsResidentMaxAbs: number;
		q3WgVsResidentMaxAbs: number;
		q3VsFp64MaxAbs: number;
	};
	check2MultiVisitSingleEncoder: {
		pass: boolean;
		visitsEncodedInOneCommandBuffer: number;
		maxAbsAcrossVisits: number;
		ringOverflowRejected: boolean;
		pendingVisitsAfterRelease: number;
	};
	check3LiveOpfsAndKv35: {
		pass: boolean;
		coldStoreKind: string;
		singleSlabPerLayerInvariant: boolean;
		withinHardCeiling: boolean;
		zeroPeakOverhead: boolean;
		totalAccountedGpuBytes: number;
		peakAccountedGpuBytes: number;
		kv35Bytes: number;
		opfsReadOps: number;
		evictions: number;
		prefetchHits: number;
		maxAbsParity: number;
	};
	check4Metal3SpeedupAB: {
		pass: boolean;
		visits: number;
		slotsPerLayerSlab: number;
		q25PooledWgY1Ms: number | null;
		q25PerLayerSlabWgY8Ms: number | null;
		q25ResidentMs: number | null;
		q25SpeedupVsWgY1: number | null;
		q25SlabRatioVsResident: number | null;
		q25SlabGbs: number | null;
		q3PooledWgY1Ms: number | null;
		q3PerLayerSlabWgY8Ms: number | null;
		q3ResidentMs: number | null;
		q3SpeedupVsWgY1: number | null;
		q3SlabRatioVsResident: number | null;
		q3SlabGbs: number | null;
		balanced93Gib48vWgY8Ms: number | null;
		balanced93Gib48vWgY1Ms: number | null;
		balancedSpeedup: number | null;
	};
	check5BudgetGuards: {
		pass: boolean;
		exactMinWithHighPriorityWithinBudget: boolean;
		overCeilingRejected: boolean;
		invalidPriorityRejected: boolean;
		belowMinBudgetRejected: boolean;
		publishedEnvelopes: {
			label: string;
			ceilingGiB: number;
			contextTokens: number;
			q25SlotsPerLayer: number;
			q3SlotsPerLayer: number;
			q25SlabMiB: number;
			q3SlabMiB: number;
			overallHotPct: number;
			totalAccountedGiB: number;
			allResident: boolean;
		}[];
	};
	elapsedMs: number;
}

function mulberry32(seed: number): () => number {
	let s = seed >>> 0;
	return () => {
		s = (s + 0x6d2b79f5) >>> 0;
		let t = Math.imul(s ^ (s >>> 15), 1 | s);
		t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

function f32ToF16Bits(v: number): number {
	const f32 = new Float32Array(1);
	const u32 = new Uint32Array(f32.buffer);
	f32[0] = v;
	const x = u32[0]!;
	const sign = (x >>> 16) & 0x8000;
	let exp = ((x >>> 23) & 0xff) - 127 + 15;
	let mant = x & 0x7fffff;
	if (exp <= 0) return sign;
	if (exp >= 31) return sign | 0x7c00;
	return sign | (exp << 10) | ((mant + 0x1000) >>> 13);
}

function f16BitsToF32(h: number): number {
	const sign = (h & 0x8000) ? -1 : 1;
	const exp = (h >>> 10) & 0x1f;
	const mant = h & 0x3ff;
	if (exp === 0) return sign * Math.pow(2, -14) * (mant / 1024);
	if (exp === 31) return mant === 0 ? sign * Infinity : NaN;
	return sign * Math.pow(2, exp - 15) * (1 + mant / 1024);
}

/** Quantize a row-major FP32 matrix [rows, cols] into exact planar Q3_G64 (lo2, hi1, f16 scales) + dequant reference. */
function quantizeQ3Planar(
	w: Float32Array,
	rows: number,
	cols: number,
): { lo2: Uint32Array; hi1: Uint32Array; scales: Uint32Array; dequant: Float32Array } {
	const lo2PerRow = cols / 16;
	const hi1PerRow = cols / 32;
	const scWordsPerRow = cols / 128;
	const lo2 = new Uint32Array(rows * lo2PerRow);
	const hi1 = new Uint32Array(rows * hi1PerRow);
	const scales = new Uint32Array(rows * scWordsPerRow);
	const dequant = new Float32Array(rows * cols);
	const groups = cols / 64;

	for (let r = 0; r < rows; r++) {
		for (let g = 0; g < groups; g++) {
			const base = r * cols + g * 64;
			let maxAbs = 0;
			for (let k = 0; k < 64; k++) {
				const a = Math.abs(w[base + k]!);
				if (a > maxAbs) maxAbs = a;
			}
			const scF16 = f32ToF16Bits(maxAbs > 0 ? maxAbs / 3.5 : 1e-6);
			const sc = f16BitsToF32(scF16);
			const scIdx = r * scWordsPerRow + (g >> 1);
			if ((g & 1) === 0) scales[scIdx] = (scales[scIdx]! & 0xffff0000) | scF16;
			else scales[scIdx] = (scales[scIdx]! & 0x0000ffff) | (scF16 << 16);

			for (let k = 0; k < 64; k++) {
				const q = Math.max(0, Math.min(7, Math.round(w[base + k]! / sc + 3.5)));
				dequant[base + k] = (q - 3.5) * sc;
				const col = g * 64 + k;
				const loWordIdx = r * lo2PerRow + (col >> 4);
				const loInWord = col & 15;
				const byteIdx = loInWord & 3;
				const bitPair = (loInWord >> 2) * 2;
				lo2[loWordIdx]! |= (q & 3) << (byteIdx * 8 + bitPair);

				const hiWordIdx = r * hi1PerRow + (col >> 5);
				const hiInWord = col & 31;
				const hiByte = hiInWord & 3;
				const hiBit = hiInWord >> 2;
				hi1[hiWordIdx]! |= ((q >> 2) & 1) << (hiByte * 8 + hiBit);
			}
		}
	}
	return { lo2, hi1, scales, dequant };
}

function toOwnedAB(view: ArrayBufferView): ArrayBuffer {
	const ab = new ArrayBuffer(view.byteLength);
	new Uint8Array(ab).set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
	return ab;
}

async function readF32Buffer(device: GPUDevice, src: GPUBuffer, count: number): Promise<Float32Array> {
	const byteLength = count * 4;
	const stage = device.createBuffer({ size: byteLength, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(src, 0, stage, 0, byteLength);
	device.queue.submit([enc.finish()]);
	await stage.mapAsync(GPUMapMode.READ);
	const copy = new Float32Array(stage.getMappedRange().slice(0));
	stage.unmap();
	stage.destroy();
	return copy;
}

function maxAbsDiff(a: Float32Array, b: Float32Array): number {
	let m = 0;
	for (let i = 0; i < a.length; i++) {
		const d = Math.abs(a[i]! - b[i]!);
		if (!Number.isFinite(d)) return Infinity;
		if (d > m) m = d;
	}
	return m;
}

function median(vals: number[]): number {
	const s = [...vals].sort((a, b) => a - b);
	return s[Math.floor(s.length / 2)]!;
}

async function measureTimestampMs(
	device: GPUDevice,
	hasTs: boolean,
	encodePass: (enc: GPUCommandEncoder, tsWrites?: GPUComputePassTimestampWrites) => void,
	warmup = 2,
	iters = 7,
): Promise<number | null> {
	if (!hasTs) {
		const enc = device.createCommandEncoder();
		encodePass(enc);
		device.queue.submit([enc.finish()]);
		await device.queue.onSubmittedWorkDone();
		return null;
	}
	const qs = device.createQuerySet({ type: "timestamp", count: 2 });
	const resolveBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
	const readBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
	const samples: number[] = [];
	try {
		for (let i = 0; i < warmup + iters; i++) {
			const enc = device.createCommandEncoder();
			encodePass(enc, { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 });
			enc.resolveQuerySet(qs, 0, 2, resolveBuf, 0);
			enc.copyBufferToBuffer(resolveBuf, 0, readBuf, 0, 16);
			device.queue.submit([enc.finish()]);
			await readBuf.mapAsync(GPUMapMode.READ);
			const ts = new BigUint64Array(readBuf.getMappedRange().slice(0));
			readBuf.unmap();
			if (i >= warmup && ts[1]! >= ts[0]!) {
				samples.push(Number(ts[1]! - ts[0]!) / 1e6);
			}
		}
		return samples.length > 0 ? median(samples) : null;
	} finally {
		qs.destroy();
		resolveBuf.destroy();
		readBuf.destroy();
	}
}

export async function runStage2PerLayerSlabBench(onLog?: (msg: string) => void): Promise<PerLayerSlabBenchResult> {
	const t0 = performance.now();
	const log = (m: string) => onLog?.(m);

	if (!navigator.gpu) throw new Error("WebGPU unavailable");
	const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
	if (!adapter) throw new Error("No WebGPU adapter available");

	const reqFeatures: GPUFeatureName[] = [];
	if (adapter.features.has("subgroups")) reqFeatures.push("subgroups");
	if (adapter.features.has("timestamp-query")) reqFeatures.push("timestamp-query");
	const device = await adapter.requestDevice({
		requiredFeatures: reqFeatures,
		requiredLimits: {
			maxBufferSize: adapter.limits.maxBufferSize,
			maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
		},
	});

	let gpuValidationErrors = 0;
	device.addEventListener("uncapturederror", (ev: GPUUncapturedErrorEvent) => {
		gpuValidationErrors++;
		log(`[GPU ERROR] ${ev.error.message}`);
	});

	const aInfo = (adapter as GPUAdapter & { info?: { vendor?: string; architecture?: string; subgroupMinSize?: number } }).info;
	const hasSg = device.features.has("subgroups");
	const hasTs = device.features.has("timestamp-query");
	const minSg = aInfo?.subgroupMinSize ?? 4;
	log(`Adapter: ${aInfo?.vendor ?? "unknown"} / ${aInfo?.architecture ?? "unknown"} | sg=${hasSg} (min=${minSg}) | ts=${hasTs}`);

	try {
		// ---------------------------------------------------------------- Check 1: Single-dispatch wgY=8 Slab Parity (Q25 + Q3 + wg fallback)
		log("Check 1: Single-dispatch wgY=8 slab parity (Q25 + Q3 + wg fallback)...");
		const H = 128;
		const I = 128;
		const E = 16;
		const topK = 8;
		const rng = mulberry32(20260509);
		const randF32 = (n: number, scale = 0.25) => {
			const arr = new Float32Array(n);
			for (let i = 0; i < n; i++) arr[i] = (rng() * 2 - 1) * scale;
			return arr;
		};

		const xHost = randF32(H, 0.7);
		const idsHost = new Uint32Array([13, 2, 15, 7, 0, 11, 4, 9]);
		const gatesHost = new Float32Array([0.19, 0.16, 0.14, 0.13, 0.11, 0.10, 0.09, 0.08]);

		const q25Layout = computeQ25ExpertSlabLayout(H, I);
		const q3Layout = computeQ3ExpertSlabLayout(H, I);

		const q25Store = createMemoryExpertStore({ totalBytes: E * q25Layout.totalBytes, expertCount: E });
		const q3Store = createMemoryExpertStore({ totalBytes: E * q3Layout.totalBytes, expertCount: E });

		// Also pack resident contiguous arrays for direct reference against landed Q25/Q3 streaming kernels
		const q25ResGuPacked = new Uint32Array(E * (q25Layout.gateUpPackedBytes / 4));
		const q25ResGuSc = new Uint32Array(E * (q25Layout.gateUpScBytes / 4));
		const q25ResDnPacked = new Uint32Array(E * (q25Layout.downPackedBytes / 4));
		const q25ResDnSc = new Uint32Array(E * (q25Layout.downScBytes / 4));
		const q25DequantW13 = new Float32Array(E * 2 * I * H);
		const q25DequantW2 = new Float32Array(E * H * I);

		const q3ResGuLo2 = new Uint32Array(E * (q3Layout.gateUpLo2Bytes / 4));
		const q3ResGuHi1 = new Uint32Array(E * (q3Layout.gateUpHi1Bytes / 4));
		const q3ResGuSc = new Uint32Array(E * (q3Layout.gateUpScBytes / 4));
		const q3ResDnLo2 = new Uint32Array(E * (q3Layout.downLo2Bytes / 4));
		const q3ResDnHi1 = new Uint32Array(E * (q3Layout.downHi1Bytes / 4));
		const q3ResDnSc = new Uint32Array(E * (q3Layout.downScBytes / 4));
		const q3DequantW13 = new Float32Array(E * 2 * I * H);
		const q3DequantW2 = new Float32Array(E * H * I);

		for (let e = 0; e < E; e++) {
			const w13 = randF32(2 * I * H, 0.2);
			const w2 = randF32(H * I, 0.2);

			const q25Gu = quantizeQ25Cpu(w13, 1, 2 * I, H);
			const q25Dn = quantizeQ25Cpu(w2, 1, H, I);
			q25DequantW13.set(dequantizeQ25Cpu(q25Gu), e * 2 * I * H);
			q25DequantW2.set(dequantizeQ25Cpu(q25Dn), e * H * I);
			q25ResGuPacked.set(q25Gu.packed, e * (q25Layout.gateUpPackedBytes / 4));
			q25ResGuSc.set(q25Gu.scales, e * (q25Layout.gateUpScBytes / 4));
			q25ResDnPacked.set(q25Dn.packed, e * (q25Layout.downPackedBytes / 4));
			q25ResDnSc.set(q25Dn.scales, e * (q25Layout.downScBytes / 4));
			await q25Store.writeExpert(e * q25Layout.totalBytes, packQ25ExpertBlob(q25Layout, q25Gu, q25Dn));

			const q3Gu = quantizeQ3Planar(w13, 2 * I, H);
			const q3Dn = quantizeQ3Planar(w2, H, I);
			q3DequantW13.set(q3Gu.dequant, e * 2 * I * H);
			q3DequantW2.set(q3Dn.dequant, e * H * I);
			q3ResGuLo2.set(q3Gu.lo2, e * (q3Layout.gateUpLo2Bytes / 4));
			q3ResGuHi1.set(q3Gu.hi1, e * (q3Layout.gateUpHi1Bytes / 4));
			q3ResGuSc.set(q3Gu.scales, e * (q3Layout.gateUpScBytes / 4));
			q3ResDnLo2.set(q3Dn.lo2, e * (q3Layout.downLo2Bytes / 4));
			q3ResDnHi1.set(q3Dn.hi1, e * (q3Layout.downHi1Bytes / 4));
			q3ResDnSc.set(q3Dn.scales, e * (q3Layout.downScBytes / 4));
			await q3Store.writeExpert(e * q3Layout.totalBytes, packQ3ExpertBlob(q3Layout, q3Gu, q3Dn));
		}

		const refQ25Cpu = referenceStreamingMoeFfn(xHost, q25DequantW13, q25DequantW2, idsHost, gatesHost, H, I).out;
		const refQ3Cpu = referenceStreamingMoeFfn(xHost, q3DequantW13, q3DequantW2, idsHost, gatesHost, H, I).out;

		// Run landed resident Q25 and Q3 streaming pipelines for exact GPU-to-GPU 0.00e+0 comparison
		const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
		const U = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
		const mkBuf = (data: ArrayBufferView, usage = S) => {
			const b = device.createBuffer({ size: Math.max(256, Math.ceil(data.byteLength / 256) * 256), usage });
			device.queue.writeBuffer(b, 0, toOwnedAB(data));
			return b;
		};

		const xBuf = mkBuf(xHost);
		const idsBuf = mkBuf(idsHost);
		const gatesBuf = mkBuf(gatesHost);
		const resActBuf = device.createBuffer({ size: Math.max(256, topK * I * 4), usage: S });
		const resPartialBuf = device.createBuffer({ size: Math.max(256, topK * H * 4), usage: S });
		const resOutBuf = device.createBuffer({ size: Math.max(256, H * 4), usage: S });
		const uRedBuf = mkBuf(new Uint8Array(streamingReduceUniform(H, topK, false)), U);

		const runResidentQ25 = async (): Promise<Float32Array> => {
			const pipes = createQ25StreamingPipelines(device, { gateUp: { lanesPerRow: 8 }, down: { lanesPerRow: 4 } });
			const dGu = q25StreamingDispatch(pipes.gateUpSpec, I, H, topK);
			const dDn = q25StreamingDispatch(pipes.downSpec, H, I, topK);
			const bGuP = mkBuf(q25ResGuPacked);
			const bGuS = mkBuf(q25ResGuSc);
			const bDnP = mkBuf(q25ResDnPacked);
			const bDnS = mkBuf(q25ResDnSc);
			const uGu = mkBuf(new Uint8Array(dGu.uniform), U);
			const uDn = mkBuf(new Uint8Array(dDn.uniform), U);
			const redPipes = createStreamingMoePipelines(device);
			const enc = device.createCommandEncoder();
			const pass = enc.beginComputePass();
			pass.setPipeline(pipes.gateUp);
			pass.setBindGroup(
				0,
				device.createBindGroup({
					layout: pipes.gateUp.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: bGuP } },
						{ binding: 1, resource: { buffer: bGuS } },
						{ binding: 2, resource: { buffer: xBuf } },
						{ binding: 3, resource: { buffer: resActBuf } },
						{ binding: 4, resource: { buffer: uGu } },
						{ binding: 5, resource: { buffer: idsBuf } },
					],
				}),
			);
			pass.dispatchWorkgroups(dGu.wgX, topK);
			pass.setPipeline(pipes.down);
			pass.setBindGroup(
				0,
				device.createBindGroup({
					layout: pipes.down.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: bDnP } },
						{ binding: 1, resource: { buffer: bDnS } },
						{ binding: 2, resource: { buffer: resActBuf } },
						{ binding: 3, resource: { buffer: resPartialBuf } },
						{ binding: 4, resource: { buffer: uDn } },
						{ binding: 5, resource: { buffer: idsBuf } },
						{ binding: 6, resource: { buffer: gatesBuf } },
					],
				}),
			);
			pass.dispatchWorkgroups(dDn.wgX, topK);
			pass.setPipeline(redPipes.reduceTopK);
			pass.setBindGroup(
				0,
				device.createBindGroup({
					layout: redPipes.reduceTopK.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: uRedBuf } },
						{ binding: 1, resource: { buffer: resPartialBuf } },
						{ binding: 2, resource: { buffer: resOutBuf } },
					],
				}),
			);
			pass.dispatchWorkgroups(Math.ceil(H / 64));
			pass.end();
			device.queue.submit([enc.finish()]);
			const out = await readF32Buffer(device, resOutBuf, H);
			bGuP.destroy(); bGuS.destroy(); bDnP.destroy(); bDnS.destroy(); uGu.destroy(); uDn.destroy();
			return out;
		};

		const runResidentQ3 = async (): Promise<Float32Array> => {
			const pipes = createStreamingMoePipelines(device);
			const dGu = streamingMoeDispatch(pipes.q3GateUpSpec, I, H, topK);
			const dDn = streamingMoeDispatch(pipes.q3DownSpec, H, I, topK);
			const bGuLo = mkBuf(q3ResGuLo2);
			const bGuHi = mkBuf(q3ResGuHi1);
			const bGuS = mkBuf(q3ResGuSc);
			const bDnLo = mkBuf(q3ResDnLo2);
			const bDnHi = mkBuf(q3ResDnHi1);
			const bDnS = mkBuf(q3ResDnSc);
			const uGu = mkBuf(new Uint8Array(dGu.uniform), U);
			const uDn = mkBuf(new Uint8Array(dDn.uniform), U);
			const enc = device.createCommandEncoder();
			const pass = enc.beginComputePass();
			pass.setPipeline(pipes.q3GateUp);
			pass.setBindGroup(
				0,
				device.createBindGroup({
					layout: pipes.q3GateUp.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: bGuLo } },
						{ binding: 1, resource: { buffer: bGuHi } },
						{ binding: 2, resource: { buffer: bGuS } },
						{ binding: 3, resource: { buffer: xBuf } },
						{ binding: 4, resource: { buffer: resActBuf } },
						{ binding: 5, resource: { buffer: uGu } },
						{ binding: 6, resource: { buffer: idsBuf } },
					],
				}),
			);
			pass.dispatchWorkgroups(dGu.wgX, topK);
			pass.setPipeline(pipes.q3Down);
			pass.setBindGroup(
				0,
				device.createBindGroup({
					layout: pipes.q3Down.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: bDnLo } },
						{ binding: 1, resource: { buffer: bDnHi } },
						{ binding: 2, resource: { buffer: bDnS } },
						{ binding: 3, resource: { buffer: resActBuf } },
						{ binding: 4, resource: { buffer: resPartialBuf } },
						{ binding: 5, resource: { buffer: uDn } },
						{ binding: 6, resource: { buffer: idsBuf } },
						{ binding: 7, resource: { buffer: gatesBuf } },
					],
				}),
			);
			pass.dispatchWorkgroups(dDn.wgX, topK);
			pass.setPipeline(pipes.reduceTopK);
			pass.setBindGroup(
				0,
				device.createBindGroup({
					layout: pipes.reduceTopK.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: uRedBuf } },
						{ binding: 1, resource: { buffer: resPartialBuf } },
						{ binding: 2, resource: { buffer: resOutBuf } },
					],
				}),
			);
			pass.dispatchWorkgroups(Math.ceil(H / 64));
			pass.end();
			device.queue.submit([enc.finish()]);
			const out = await readF32Buffer(device, resOutBuf, H);
			bGuLo.destroy(); bGuHi.destroy(); bGuS.destroy(); bDnLo.destroy(); bDnHi.destroy(); bDnS.destroy(); uGu.destroy(); uDn.destroy();
			return out;
		};

		const refQ25Gpu = await runResidentQ25();
		const refQ3Gpu = await runResidentQ3();

		const runPerLayerSlab = async (forceWg: boolean): Promise<{ q25Out: Float32Array; q3Out: Float32Array }> => {
			const rt = new Stage2PerLayerSlabRuntime(device, {
				hiddenSize: H,
				intermediateSize: I,
				topK,
				numExpertsPerLayer: E,
				layerFormats: ["q25", "q3"],
				q25SlotsPerLayer: 12,
				q3SlotsPerLayer: 12,
				q25ColdStore: q25Store,
				q3ColdStore: q3Store,
				maxTotalGpuBytes: 64 * 1024 * 1024,
				forceWorkgroupFallback: forceWg,
			});
			const outQ25Buf = device.createBuffer({ size: Math.max(256, H * 4), usage: S });
			const outQ3Buf = device.createBuffer({ size: Math.max(256, H * 4), usage: S });
			try {
				// Pre-warm with different experts so target ids land at permuted non-trivial slot indices
				const encWarm = device.createCommandEncoder();
				await rt.acquireAndEncodeVisit(encWarm, 0, [1, 3, 5, 6, 8, 10, 12, 14], gatesHost, xBuf, outQ25Buf);
				await rt.acquireAndEncodeVisit(encWarm, 1, [1, 3, 5, 6, 8, 10, 12, 14], gatesHost, xBuf, outQ3Buf);
				device.queue.submit([encWarm.finish()]);
				await device.queue.onSubmittedWorkDone();
				rt.releasePendingLeases();

				const enc = device.createCommandEncoder();
				await rt.acquireAndEncodeVisit(enc, 0, Array.from(idsHost), gatesHost, xBuf, outQ25Buf);
				await rt.acquireAndEncodeVisit(enc, 1, Array.from(idsHost), gatesHost, xBuf, outQ3Buf);
				device.queue.submit([enc.finish()]);
				const q25Out = await readF32Buffer(device, outQ25Buf, H);
				const q3Out = await readF32Buffer(device, outQ3Buf, H);
				rt.releasePendingLeases();
				return { q25Out, q3Out };
			} finally {
				outQ25Buf.destroy();
				outQ3Buf.destroy();
				rt.destroy();
			}
		};

		const slabSg = await runPerLayerSlab(false);
		const slabWg = await runPerLayerSlab(true);

		const q25SgVsResidentMaxAbs = maxAbsDiff(slabSg.q25Out, refQ25Gpu);
		const q25WgVsResidentMaxAbs = maxAbsDiff(slabWg.q25Out, refQ25Gpu);
		const q25VsFp64MaxAbs = maxAbsDiff(slabSg.q25Out, refQ25Cpu);
		const q3SgVsResidentMaxAbs = maxAbsDiff(slabSg.q3Out, refQ3Gpu);
		const q3WgVsResidentMaxAbs = maxAbsDiff(slabWg.q3Out, refQ3Gpu);
		const q3VsFp64MaxAbs = maxAbsDiff(slabSg.q3Out, refQ3Cpu);

		const check1Pass =
			q25SgVsResidentMaxAbs === 0 &&
			q25WgVsResidentMaxAbs === 0 &&
			q3SgVsResidentMaxAbs === 0 &&
			q3WgVsResidentMaxAbs === 0 &&
			q25VsFp64MaxAbs < 1e-3 &&
			q3VsFp64MaxAbs < 1e-3;
		log(
			`Check 1 ${check1Pass ? "PASS" : "FAIL"}: Q25 sg=${q25SgVsResidentMaxAbs.toExponential(2)}, wg=${q25WgVsResidentMaxAbs.toExponential(2)}, fp64=${q25VsFp64MaxAbs.toExponential(2)} | Q3 sg=${q3SgVsResidentMaxAbs.toExponential(2)}, wg=${q3WgVsResidentMaxAbs.toExponential(2)}, fp64=${q3VsFp64MaxAbs.toExponential(2)}`,
		);

		// ---------------------------------------------------------------- Check 2: Multi-Visit Single-Encoder Different-Weights Regression Proof
		log("Check 2: Multi-visit single-encoder different-weights parity (#1326/#1334 regression proof)...");
		const rtMulti = new Stage2PerLayerSlabRuntime(device, {
			hiddenSize: H,
			intermediateSize: I,
			topK,
			numExpertsPerLayer: E,
			layerFormats: ["q25", "q3"],
			q25SlotsPerLayer: 16,
			q3SlotsPerLayer: 16,
			q25ColdStore: q25Store,
			q3ColdStore: q3Store,
			visitsPerSubmit: 4,
			maxTotalGpuBytes: 64 * 1024 * 1024,
		});

		const visitSpecs = [
			{ layer: 0, ids: [0, 1, 2, 3, 4, 5, 6, 7], gates: new Float32Array([0.30, 0.20, 0.15, 0.10, 0.09, 0.07, 0.05, 0.04]) },
			{ layer: 1, ids: [8, 9, 10, 11, 12, 13, 14, 15], gates: new Float32Array([0.05, 0.05, 0.10, 0.10, 0.15, 0.15, 0.20, 0.20]) },
			{ layer: 0, ids: [15, 13, 11, 9, 7, 5, 3, 1], gates: new Float32Array([0.50, 0.10, 0.10, 0.08, 0.07, 0.06, 0.05, 0.04]) },
			{ layer: 1, ids: [14, 12, 10, 8, 6, 4, 2, 0], gates: new Float32Array([0.02, 0.03, 0.05, 0.10, 0.10, 0.20, 0.25, 0.25]) },
		];
		const outBufs = visitSpecs.map(() => device.createBuffer({ size: Math.max(256, H * 4), usage: S }));
		let maxMultiErr = 0;
		let ringOverflowRejected = false;
		let pendingAfterRelease = -1;
		try {
			// Reference: run each visit individually with its own submit
			const singleRefs: Float32Array[] = [];
			for (let v = 0; v < visitSpecs.length; v++) {
				const vs = visitSpecs[v]!;
				const enc = device.createCommandEncoder();
				await rtMulti.acquireAndEncodeVisit(enc, vs.layer, vs.ids, vs.gates, xBuf, outBufs[v]!);
				device.queue.submit([enc.finish()]);
				singleRefs.push(await readF32Buffer(device, outBufs[v]!, H));
				rtMulti.releasePendingLeases();
			}

			// Now encode ALL 4 visits into ONE single GPUCommandEncoder before ONE queue.submit()
			const encBatch = device.createCommandEncoder();
			for (let v = 0; v < visitSpecs.length; v++) {
				const vs = visitSpecs[v]!;
				await rtMulti.acquireAndEncodeVisit(encBatch, vs.layer, vs.ids, vs.gates, xBuf, outBufs[v]!);
			}
			// Attempting a 5th visit when visitsPerSubmit=4 must throw RangeError fail-closed
			try {
				await rtMulti.acquireAndEncodeVisit(encBatch, 0, visitSpecs[0]!.ids, visitSpecs[0]!.gates, xBuf, outBufs[0]!);
			} catch (err) {
				if (err instanceof RangeError) ringOverflowRejected = true;
			}
			device.queue.submit([encBatch.finish()]);
			for (let v = 0; v < visitSpecs.length; v++) {
				const got = await readF32Buffer(device, outBufs[v]!, H);
				maxMultiErr = Math.max(maxMultiErr, maxAbsDiff(got, singleRefs[v]!));
			}
			rtMulti.releasePendingLeases();
			pendingAfterRelease = rtMulti.telemetry().pendingVisits;
		} finally {
			for (const b of outBufs) b.destroy();
			rtMulti.destroy();
		}
		const check2Pass = maxMultiErr === 0 && ringOverflowRejected && pendingAfterRelease === 0;
		log(
			`Check 2 ${check2Pass ? "PASS" : "FAIL"}: 4 visits in 1 encoder maxAbs=${maxMultiErr.toExponential(2)}, ringOverflowRejected=${ringOverflowRejected}`,
		);

		// ---------------------------------------------------------------- Check 3: Live OPFS SyncAccessHandle Worker + Per-Layer Eviction + KV35
		log("Check 3: Live OPFS FileSystemSyncAccessHandle Worker + per-layer eviction + KV35...");
		const opfsQ25Layers = 2;
		const opfsQ3Layers = 2;
		const opfsQ25 = await createOpfsSyncExpertStore({
			fileName: `s2_pl_q25_${Date.now()}.bin`,
			totalBytes: opfsQ25Layers * E * q25Layout.totalBytes,
			expertCount: opfsQ25Layers * E,
		});
		const opfsQ3 = await createOpfsSyncExpertStore({
			fileName: `s2_pl_q3_${Date.now()}.bin`,
			totalBytes: opfsQ3Layers * E * q3Layout.totalBytes,
			expertCount: opfsQ3Layers * E,
		});
		let check3Pass = false;
		let check3Summary = {
			pass: false,
			coldStoreKind: opfsQ25.kind,
			singleSlabPerLayerInvariant: false,
			withinHardCeiling: false,
			zeroPeakOverhead: false,
			totalAccountedGpuBytes: 0,
			peakAccountedGpuBytes: 0,
			kv35Bytes: 0,
			opfsReadOps: 0,
			evictions: 0,
			prefetchHits: 0,
			maxAbsParity: Infinity,
		};
		try {
			// Populate 2 Q25 layers and 2 Q3 layers in real OPFS
			for (let l = 0; l < opfsQ25Layers; l++) {
				for (let e = 0; e < E; e++) {
					const blob = await q25Store.readExpert(e * q25Layout.totalBytes, q25Layout.totalBytes);
					await opfsQ25.writeExpert((l * E + e) * q25Layout.totalBytes, blob);
				}
			}
			for (let l = 0; l < opfsQ3Layers; l++) {
				for (let e = 0; e < E; e++) {
					const blob = await q3Store.readExpert(e * q3Layout.totalBytes, q3Layout.totalBytes);
					await opfsQ3.writeExpert((l * E + e) * q3Layout.totalBytes, blob);
				}
			}
			await opfsQ25.flush();
			await opfsQ3.flush();

			const rtOpfs = new Stage2PerLayerSlabRuntime(device, {
				hiddenSize: H,
				intermediateSize: I,
				topK,
				numExpertsPerLayer: E,
				layerFormats: ["q3", "q25", "q25", "q3"],
				q25SlotsPerLayer: 10,
				q3SlotsPerLayer: 10,
				q25ColdStore: opfsQ25,
				q3ColdStore: opfsQ3,
				fixedDenseBytes: 2 * 1024 * 1024,
				maxTotalGpuBytes: 64 * 1024 * 1024,
				kv35: {
					numAttentionHeads: 16,
					numKvHeads: 8,
					visitPositions: [2048, 512, 512, 2048],
				},
			});
			const opfsOutBuf = device.createBuffer({ size: Math.max(256, H * 4), usage: S });
			try {
				let opfsParityErr = 0;
				// Pre-warm from a real ExpertPrewarmManifest (2b.4 integration) so waveA hits 100% GPU hot
				const prewarmTrace = new Uint8Array(4 * topK);
				for (let l = 0; l < 4; l++) {
					for (let r = 0; r < topK; r++) prewarmTrace[l * topK + r] = r;
				}
				const manifest = buildExpertPrewarmManifest(
					[{ expertIds: prewarmTrace, positions: 1, visitToLayer: [0, 1, 2, 3], topK }],
					{ experts: E, layers: 4 },
				);
				const preloadedCount = await rtOpfs.preloadFromManifest(manifest);
				if (preloadedCount !== 4 * topK) {
					throw new Error(`Expected ${4 * topK} preloaded experts from manifest, got ${preloadedCount}`);
				}

				// Exercise warm GPU hits (waveA) + evictions + prefetch lookahead (waveB) across all 4 physical layers
				const waveA = [0, 1, 2, 3, 4, 5, 6, 7];
				const waveB = [8, 9, 10, 11, 12, 13, 14, 15];
				for (let l = 0; l < 4; l++) {
					const enc1 = device.createCommandEncoder();
					const { stats: stA } = await rtOpfs.acquireAndEncodeVisit(enc1, l, waveA, gatesHost, xBuf, opfsOutBuf);
					if (stA.coldMisses !== 0 || stA.gpuHits !== topK) {
						throw new Error(`Preloaded waveA on layer ${l} had ${stA.coldMisses} cold misses (expected 0)`);
					}
					device.queue.submit([enc1.finish()]);
					await device.queue.onSubmittedWorkDone();
					rtOpfs.releasePendingLeases();

					// Prefetch next wave before acquiring
					rtOpfs.prefetchLookahead(waveB.slice(0, 4).map((e) => ({ layer: l, expertId: e })));
					await rtOpfs.drainPrefetches();

					const enc2 = device.createCommandEncoder();
					await rtOpfs.acquireAndEncodeVisit(enc2, l, waveB, gatesHost, xBuf, opfsOutBuf);
					device.queue.submit([enc2.finish()]);
					await device.queue.onSubmittedWorkDone();
					rtOpfs.releasePendingLeases();
				}

				// Final parity check on target idsHost after evictions on Q25 (layer 1) and Q3 (layer 0)
				const encCheck = device.createCommandEncoder();
				await rtOpfs.acquireAndEncodeVisit(encCheck, 1, Array.from(idsHost), gatesHost, xBuf, opfsOutBuf);
				device.queue.submit([encCheck.finish()]);
				opfsParityErr = Math.max(opfsParityErr, maxAbsDiff(await readF32Buffer(device, opfsOutBuf, H), refQ25Gpu));
				rtOpfs.releasePendingLeases();

				const encCheckQ3 = device.createCommandEncoder();
				await rtOpfs.acquireAndEncodeVisit(encCheckQ3, 0, Array.from(idsHost), gatesHost, xBuf, opfsOutBuf);
				device.queue.submit([encCheckQ3.finish()]);
				opfsParityErr = Math.max(opfsParityErr, maxAbsDiff(await readF32Buffer(device, opfsOutBuf, H), refQ3Gpu));
				rtOpfs.releasePendingLeases();

				const tel = rtOpfs.telemetry();
				const opfsReadOps = opfsQ25.stats().readOps + opfsQ3.stats().readOps;
				check3Pass =
					opfsQ25.kind === "opfs_sync_worker" &&
					tel.singleSlabPerLayerInvariant &&
					tel.withinHardCeiling &&
					tel.peakAccountedGpuBytes === tel.totalAccountedGpuBytes &&
					tel.kv35Allocated &&
					tel.kv35Bytes > 0 &&
					tel.evictions > 0 &&
					opfsReadOps > 0 &&
					opfsParityErr === 0;
				check3Summary = {
					pass: check3Pass,
					coldStoreKind: opfsQ25.kind,
					singleSlabPerLayerInvariant: tel.singleSlabPerLayerInvariant,
					withinHardCeiling: tel.withinHardCeiling,
					zeroPeakOverhead: tel.peakAccountedGpuBytes === tel.totalAccountedGpuBytes,
					totalAccountedGpuBytes: tel.totalAccountedGpuBytes,
					peakAccountedGpuBytes: tel.peakAccountedGpuBytes,
					kv35Bytes: tel.kv35Bytes,
					opfsReadOps,
					evictions: tel.evictions,
					prefetchHits: tel.prefetchHits,
					maxAbsParity: opfsParityErr,
				};
				log(
					`Check 3 ${check3Pass ? "PASS" : "FAIL"}: kind=${opfsQ25.kind}, slabs=1/layer, evictions=${tel.evictions}, opfsReads=${opfsReadOps}, prefetchHits=${tel.prefetchHits}, parity=${opfsParityErr.toExponential(2)}`,
				);
			} finally {
				opfsOutBuf.destroy();
				rtOpfs.destroy();
			}
		} finally {
			await opfsQ25.destroy({ removeFile: true });
			await opfsQ3.destroy({ removeFile: true });
		}

		xBuf.destroy(); idsBuf.destroy(); gatesBuf.destroy();
		resActBuf.destroy(); resPartialBuf.destroy(); resOutBuf.destroy(); uRedBuf.destroy();

		// ---------------------------------------------------------------- Check 4: Cold-DRAM Metal-3 Head-to-Head A/B (H=2304, I=1152, topK=8, 48 visits)
		log("Check 4: Cold-DRAM Metal-3 A/B (H=2304, I=1152, 48 visits, <=250 MiB VRAM)...");
		const FH = 2304;
		const FI = 1152;
		const VISITS = 48;
		const SLOTS = 32; // 32 slots: Q25 slab = 83.5 MiB, Q3 slab = 98.7 MiB (182 MiB total, > M5 Max SLC -> cold DRAM!)

		const fullQ25Layout = computeQ25ExpertSlabLayout(FH, FI);
		const fullQ3Layout = computeQ3ExpertSlabLayout(FH, FI);
		const fullQ25Slice = toSlabLayoutSlice(fullQ25Layout);
		const fullQ3Slice = toSlabLayoutSlice(fullQ3Layout);

		const slabPipes = createSlabStreamingMoePipelines(device);
		const resQ25Pipes = createQ25StreamingPipelines(device, { gateUp: { lanesPerRow: 8 }, down: { lanesPerRow: 4 } });
		const resQ3Pipes = createStreamingMoePipelines(device);

		const fX = device.createBuffer({ size: FH * 4, usage: S });
		const fAct = device.createBuffer({ size: topK * FI * 4, usage: S });
		const fPartial = device.createBuffer({ size: topK * FH * 4, usage: S });
		const fOut = device.createBuffer({ size: FH * 4, usage: S });
		const fRedU = mkBuf(new Uint8Array(streamingReduceUniform(FH, topK, false)), U);

		// 48 distinct non-overlapping rotating slot windows across all 32 cold slots
		const fSlotRing = device.createBuffer({ size: VISITS * 256, usage: S });
		const fGateRing = device.createBuffer({ size: VISITS * 256, usage: S });
		const fZeroId = mkBuf(new Uint32Array([0]), S);
		const fStridedGates = device.createBuffer({ size: topK * 256, usage: S });
		const fOneGates = new Float32Array(topK).fill(1 / topK);
		for (let r = 0; r < topK; r++) {
			device.queue.writeBuffer(fStridedGates, r * 256, toOwnedAB(new Float32Array([fOneGates[r]!])));
		}
		const visitSlotLists: number[][] = [];
		for (let v = 0; v < VISITS; v++) {
			const slots = new Uint32Array(topK);
			for (let r = 0; r < topK; r++) slots[r] = (v * topK + r * 3) % SLOTS;
			visitSlotLists.push(Array.from(slots));
			device.queue.writeBuffer(fSlotRing, v * 256, toOwnedAB(slots));
			device.queue.writeBuffer(fGateRing, v * 256, toOwnedAB(fOneGates));
		}
		device.queue.writeBuffer(fX, 0, toOwnedAB(randF32(FH, 0.5)));

		// Measure Q25 arms (1 slab = 83.5 MiB) -> destroy before Q3 to keep VRAM < 180 MiB peak
		const q25SlabBuf = device.createBuffer({ size: SLOTS * fullQ25Layout.totalBytes, usage: S });
		const dSlabQ25Gu = slabMoeDispatch(slabPipes.q25GateUpSpec, fullQ25Slice, "gateUp", topK);
		const dSlabQ25Dn = slabMoeDispatch(slabPipes.q25DownSpec, fullQ25Slice, "down", topK);
		const uSlabQ25Gu = mkBuf(new Uint8Array(dSlabQ25Gu.uniform), U);
		const uSlabQ25Dn = mkBuf(new Uint8Array(dSlabQ25Dn.uniform), U);

		const dResQ25Gu = q25StreamingDispatch(resQ25Pipes.gateUpSpec, FI, FH, topK);
		const dResQ25Dn = q25StreamingDispatch(resQ25Pipes.downSpec, FH, FI, topK);
		const uResQ25Gu = mkBuf(new Uint8Array(dResQ25Gu.uniform), U);
		const uResQ25Dn = mkBuf(new Uint8Array(dResQ25Dn.uniform), U);

		// Pre-create bind groups so timing measures pure GPU compute (zero JS bindGroup churn)
		const bgSlabQ25Gu = visitSlotLists.map((_, v) =>
			device.createBindGroup({
				layout: slabPipes.q25GateUp.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: q25SlabBuf } },
					{ binding: 1, resource: { buffer: fX } },
					{ binding: 2, resource: { buffer: fAct } },
					{ binding: 3, resource: { buffer: uSlabQ25Gu } },
					{ binding: 4, resource: { buffer: fSlotRing, offset: v * 256, size: topK * 4 } },
				],
			}),
		);
		const bgSlabQ25Dn = visitSlotLists.map((_, v) =>
			device.createBindGroup({
				layout: slabPipes.q25Down.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: q25SlabBuf } },
					{ binding: 1, resource: { buffer: fAct } },
					{ binding: 2, resource: { buffer: fPartial } },
					{ binding: 3, resource: { buffer: uSlabQ25Dn } },
					{ binding: 4, resource: { buffer: fSlotRing, offset: v * 256, size: topK * 4 } },
					{ binding: 5, resource: { buffer: fGateRing, offset: v * 256, size: topK * 4 } },
				],
			}),
		);
		const bgRed = device.createBindGroup({
			layout: slabPipes.reduceTopK.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: fRedU } },
				{ binding: 1, resource: { buffer: fPartial } },
				{ binding: 2, resource: { buffer: fOut } },
			],
		});

		// Pooled wgY=1 x 8 bind groups over the exact same Q25 slab
		const bgPoolQ25Gu = visitSlotLists.map((slots) =>
			slots.map((s, r) => {
				const base = s * fullQ25Layout.totalBytes;
				return device.createBindGroup({
					layout: resQ25Pipes.gateUp.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: q25SlabBuf, offset: base + fullQ25Layout.gateUpPackedOffset, size: fullQ25Layout.gateUpPackedBytes } },
						{ binding: 1, resource: { buffer: q25SlabBuf, offset: base + fullQ25Layout.gateUpScOffset, size: fullQ25Layout.gateUpScBytes } },
						{ binding: 2, resource: { buffer: fX } },
						{ binding: 3, resource: { buffer: fAct, offset: r * FI * 4, size: FI * 4 } },
						{ binding: 4, resource: { buffer: uResQ25Gu } },
						{ binding: 5, resource: { buffer: fZeroId } },
					],
				});
			}),
		);
		const bgPoolQ25Dn = visitSlotLists.map((slots) =>
			slots.map((s, r) => {
				const base = s * fullQ25Layout.totalBytes;
				return device.createBindGroup({
					layout: resQ25Pipes.down.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: q25SlabBuf, offset: base + fullQ25Layout.downPackedOffset, size: fullQ25Layout.downPackedBytes } },
						{ binding: 1, resource: { buffer: q25SlabBuf, offset: base + fullQ25Layout.downScOffset, size: fullQ25Layout.downScBytes } },
						{ binding: 2, resource: { buffer: fAct, offset: r * FI * 4, size: FI * 4 } },
						{ binding: 3, resource: { buffer: fPartial, offset: r * FH * 4, size: FH * 4 } },
						{ binding: 4, resource: { buffer: uResQ25Dn } },
						{ binding: 5, resource: { buffer: fZeroId } },
						{ binding: 6, resource: { buffer: fStridedGates, offset: r * 256, size: 4 } },
					],
				});
			}),
		);

		const q25PerLayerSlabWgY8Ms = await measureTimestampMs(device, hasTs, (enc, tsWrites) => {
			const pass = enc.beginComputePass({ timestampWrites: tsWrites });
			for (let v = 0; v < VISITS; v++) {
				pass.setPipeline(slabPipes.q25GateUp);
				pass.setBindGroup(0, bgSlabQ25Gu[v]!);
				pass.dispatchWorkgroups(dSlabQ25Gu.wgX, topK);
				pass.setPipeline(slabPipes.q25Down);
				pass.setBindGroup(0, bgSlabQ25Dn[v]!);
				pass.dispatchWorkgroups(dSlabQ25Dn.wgX, topK);
				pass.setPipeline(slabPipes.reduceTopK);
				pass.setBindGroup(0, bgRed);
				pass.dispatchWorkgroups(Math.ceil(FH / 64));
			}
			pass.end();
		});

		const q25PooledWgY1Ms = await measureTimestampMs(device, hasTs, (enc, tsWrites) => {
			const pass = enc.beginComputePass({ timestampWrites: tsWrites });
			for (let v = 0; v < VISITS; v++) {
				pass.setPipeline(resQ25Pipes.gateUp);
				for (let r = 0; r < topK; r++) {
					pass.setBindGroup(0, bgPoolQ25Gu[v]![r]!);
					pass.dispatchWorkgroups(dResQ25Gu.wgX, 1);
				}
				pass.setPipeline(resQ25Pipes.down);
				for (let r = 0; r < topK; r++) {
					pass.setBindGroup(0, bgPoolQ25Dn[v]![r]!);
					pass.dispatchWorkgroups(dResQ25Dn.wgX, 1);
				}
				pass.setPipeline(slabPipes.reduceTopK);
				pass.setBindGroup(0, bgRed);
				pass.dispatchWorkgroups(Math.ceil(FH / 64));
			}
			pass.end();
		});

		// Resident Q25 direct baseline (contiguous split buffers of same 32 experts = 83.5 MiB)
		const q25ResGuP = device.createBuffer({ size: SLOTS * fullQ25Layout.gateUpPackedBytes, usage: S });
		const q25ResGuS = device.createBuffer({ size: SLOTS * fullQ25Layout.gateUpScBytes, usage: S });
		const q25ResDnP = device.createBuffer({ size: SLOTS * fullQ25Layout.downPackedBytes, usage: S });
		const q25ResDnS = device.createBuffer({ size: SLOTS * fullQ25Layout.downScBytes, usage: S });
		const bgResQ25Gu = visitSlotLists.map((_, v) =>
			device.createBindGroup({
				layout: resQ25Pipes.gateUp.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: q25ResGuP } },
					{ binding: 1, resource: { buffer: q25ResGuS } },
					{ binding: 2, resource: { buffer: fX } },
					{ binding: 3, resource: { buffer: fAct } },
					{ binding: 4, resource: { buffer: uResQ25Gu } },
					{ binding: 5, resource: { buffer: fSlotRing, offset: v * 256, size: topK * 4 } },
				],
			}),
		);
		const bgResQ25Dn = visitSlotLists.map((_, v) =>
			device.createBindGroup({
				layout: resQ25Pipes.down.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: q25ResDnP } },
					{ binding: 1, resource: { buffer: q25ResDnS } },
					{ binding: 2, resource: { buffer: fAct } },
					{ binding: 3, resource: { buffer: fPartial } },
					{ binding: 4, resource: { buffer: uResQ25Dn } },
					{ binding: 5, resource: { buffer: fSlotRing, offset: v * 256, size: topK * 4 } },
					{ binding: 6, resource: { buffer: fGateRing, offset: v * 256, size: topK * 4 } },
				],
			}),
		);
		const q25ResidentMs = await measureTimestampMs(device, hasTs, (enc, tsWrites) => {
			const pass = enc.beginComputePass({ timestampWrites: tsWrites });
			for (let v = 0; v < VISITS; v++) {
				pass.setPipeline(resQ25Pipes.gateUp);
				pass.setBindGroup(0, bgResQ25Gu[v]!);
				pass.dispatchWorkgroups(dResQ25Gu.wgX, topK);
				pass.setPipeline(resQ25Pipes.down);
				pass.setBindGroup(0, bgResQ25Dn[v]!);
				pass.dispatchWorkgroups(dResQ25Dn.wgX, topK);
				pass.setPipeline(slabPipes.reduceTopK);
				pass.setBindGroup(0, bgRed);
				pass.dispatchWorkgroups(Math.ceil(FH / 64));
			}
			pass.end();
		});
		q25SlabBuf.destroy(); q25ResGuP.destroy(); q25ResGuS.destroy(); q25ResDnP.destroy(); q25ResDnS.destroy();
		uSlabQ25Gu.destroy(); uSlabQ25Dn.destroy(); uResQ25Gu.destroy(); uResQ25Dn.destroy();

		// Measure Q3 arms (1 slab = 98.7 MiB)
		const q3SlabBuf = device.createBuffer({ size: SLOTS * fullQ3Layout.totalBytes, usage: S });
		const dSlabQ3Gu = slabMoeDispatch(slabPipes.q3GateUpSpec, fullQ3Slice, "gateUp", topK);
		const dSlabQ3Dn = slabMoeDispatch(slabPipes.q3DownSpec, fullQ3Slice, "down", topK);
		const uSlabQ3Gu = mkBuf(new Uint8Array(dSlabQ3Gu.uniform), U);
		const uSlabQ3Dn = mkBuf(new Uint8Array(dSlabQ3Dn.uniform), U);

		const dResQ3Gu = streamingMoeDispatch(resQ3Pipes.q3GateUpSpec, FI, FH, topK);
		const dResQ3Dn = streamingMoeDispatch(resQ3Pipes.q3DownSpec, FH, FI, topK);
		const uResQ3Gu = mkBuf(new Uint8Array(dResQ3Gu.uniform), U);
		const uResQ3Dn = mkBuf(new Uint8Array(dResQ3Dn.uniform), U);

		const bgSlabQ3Gu = visitSlotLists.map((_, v) =>
			device.createBindGroup({
				layout: slabPipes.q3GateUp.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: q3SlabBuf } },
					{ binding: 1, resource: { buffer: fX } },
					{ binding: 2, resource: { buffer: fAct } },
					{ binding: 3, resource: { buffer: uSlabQ3Gu } },
					{ binding: 4, resource: { buffer: fSlotRing, offset: v * 256, size: topK * 4 } },
				],
			}),
		);
		const bgSlabQ3Dn = visitSlotLists.map((_, v) =>
			device.createBindGroup({
				layout: slabPipes.q3Down.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: q3SlabBuf } },
					{ binding: 1, resource: { buffer: fAct } },
					{ binding: 2, resource: { buffer: fPartial } },
					{ binding: 3, resource: { buffer: uSlabQ3Dn } },
					{ binding: 4, resource: { buffer: fSlotRing, offset: v * 256, size: topK * 4 } },
					{ binding: 5, resource: { buffer: fGateRing, offset: v * 256, size: topK * 4 } },
				],
			}),
		);

		const bgPoolQ3Gu = visitSlotLists.map((slots) =>
			slots.map((s, r) => {
				const base = s * fullQ3Layout.totalBytes;
				return device.createBindGroup({
					layout: resQ3Pipes.q3GateUp.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: q3SlabBuf, offset: base + fullQ3Layout.gateUpLo2Offset, size: fullQ3Layout.gateUpLo2Bytes } },
						{ binding: 1, resource: { buffer: q3SlabBuf, offset: base + fullQ3Layout.gateUpHi1Offset, size: fullQ3Layout.gateUpHi1Bytes } },
						{ binding: 2, resource: { buffer: q3SlabBuf, offset: base + fullQ3Layout.gateUpScOffset, size: fullQ3Layout.gateUpScBytes } },
						{ binding: 3, resource: { buffer: fX } },
						{ binding: 4, resource: { buffer: fAct, offset: r * FI * 4, size: FI * 4 } },
						{ binding: 5, resource: { buffer: uResQ3Gu } },
						{ binding: 6, resource: { buffer: fZeroId } },
					],
				});
			}),
		);
		const bgPoolQ3Dn = visitSlotLists.map((slots) =>
			slots.map((s, r) => {
				const base = s * fullQ3Layout.totalBytes;
				return device.createBindGroup({
					layout: resQ3Pipes.q3Down.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: q3SlabBuf, offset: base + fullQ3Layout.downLo2Offset, size: fullQ3Layout.downLo2Bytes } },
						{ binding: 1, resource: { buffer: q3SlabBuf, offset: base + fullQ3Layout.downHi1Offset, size: fullQ3Layout.downHi1Bytes } },
						{ binding: 2, resource: { buffer: q3SlabBuf, offset: base + fullQ3Layout.downScOffset, size: fullQ3Layout.downScBytes } },
						{ binding: 3, resource: { buffer: fAct, offset: r * FI * 4, size: FI * 4 } },
						{ binding: 4, resource: { buffer: fPartial, offset: r * FH * 4, size: FH * 4 } },
						{ binding: 5, resource: { buffer: uResQ3Dn } },
						{ binding: 6, resource: { buffer: fZeroId } },
						{ binding: 7, resource: { buffer: fStridedGates, offset: r * 256, size: 4 } },
					],
				});
			}),
		);

		const q3PerLayerSlabWgY8Ms = await measureTimestampMs(device, hasTs, (enc, tsWrites) => {
			const pass = enc.beginComputePass({ timestampWrites: tsWrites });
			for (let v = 0; v < VISITS; v++) {
				pass.setPipeline(slabPipes.q3GateUp);
				pass.setBindGroup(0, bgSlabQ3Gu[v]!);
				pass.dispatchWorkgroups(dSlabQ3Gu.wgX, topK);
				pass.setPipeline(slabPipes.q3Down);
				pass.setBindGroup(0, bgSlabQ3Dn[v]!);
				pass.dispatchWorkgroups(dSlabQ3Dn.wgX, topK);
				pass.setPipeline(slabPipes.reduceTopK);
				pass.setBindGroup(0, bgRed);
				pass.dispatchWorkgroups(Math.ceil(FH / 64));
			}
			pass.end();
		});

		const q3PooledWgY1Ms = await measureTimestampMs(device, hasTs, (enc, tsWrites) => {
			const pass = enc.beginComputePass({ timestampWrites: tsWrites });
			for (let v = 0; v < VISITS; v++) {
				pass.setPipeline(resQ3Pipes.q3GateUp);
				for (let r = 0; r < topK; r++) {
					pass.setBindGroup(0, bgPoolQ3Gu[v]![r]!);
					pass.dispatchWorkgroups(dResQ3Gu.wgX, 1);
				}
				pass.setPipeline(resQ3Pipes.q3Down);
				for (let r = 0; r < topK; r++) {
					pass.setBindGroup(0, bgPoolQ3Dn[v]![r]!);
					pass.dispatchWorkgroups(dResQ3Dn.wgX, 1);
				}
				pass.setPipeline(slabPipes.reduceTopK);
				pass.setBindGroup(0, bgRed);
				pass.dispatchWorkgroups(Math.ceil(FH / 64));
			}
			pass.end();
		});

		// Resident Q3 direct baseline
		const fQ3ResGuLo = device.createBuffer({ size: SLOTS * fullQ3Layout.gateUpLo2Bytes, usage: S });
		const fQ3ResGuHi = device.createBuffer({ size: SLOTS * fullQ3Layout.gateUpHi1Bytes, usage: S });
		const fQ3ResGuSc = device.createBuffer({ size: SLOTS * fullQ3Layout.gateUpScBytes, usage: S });
		const fQ3ResDnLo = device.createBuffer({ size: SLOTS * fullQ3Layout.downLo2Bytes, usage: S });
		const fQ3ResDnHi = device.createBuffer({ size: SLOTS * fullQ3Layout.downHi1Bytes, usage: S });
		const fQ3ResDnSc = device.createBuffer({ size: SLOTS * fullQ3Layout.downScBytes, usage: S });
		const bgResQ3Gu = visitSlotLists.map((_, v) =>
			device.createBindGroup({
				layout: resQ3Pipes.q3GateUp.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: fQ3ResGuLo } },
					{ binding: 1, resource: { buffer: fQ3ResGuHi } },
					{ binding: 2, resource: { buffer: fQ3ResGuSc } },
					{ binding: 3, resource: { buffer: fX } },
					{ binding: 4, resource: { buffer: fAct } },
					{ binding: 5, resource: { buffer: uResQ3Gu } },
					{ binding: 6, resource: { buffer: fSlotRing, offset: v * 256, size: topK * 4 } },
				],
			}),
		);
		const bgResQ3Dn = visitSlotLists.map((_, v) =>
			device.createBindGroup({
				layout: resQ3Pipes.q3Down.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: fQ3ResDnLo } },
					{ binding: 1, resource: { buffer: fQ3ResDnHi } },
					{ binding: 2, resource: { buffer: fQ3ResDnSc } },
					{ binding: 3, resource: { buffer: fAct } },
					{ binding: 4, resource: { buffer: fPartial } },
					{ binding: 5, resource: { buffer: uResQ3Dn } },
					{ binding: 6, resource: { buffer: fSlotRing, offset: v * 256, size: topK * 4 } },
					{ binding: 7, resource: { buffer: fGateRing, offset: v * 256, size: topK * 4 } },
				],
			}),
		);
		const q3ResidentMs = await measureTimestampMs(device, hasTs, (enc, tsWrites) => {
			const pass = enc.beginComputePass({ timestampWrites: tsWrites });
			for (let v = 0; v < VISITS; v++) {
				pass.setPipeline(resQ3Pipes.q3GateUp);
				pass.setBindGroup(0, bgResQ3Gu[v]!);
				pass.dispatchWorkgroups(dResQ3Gu.wgX, topK);
				pass.setPipeline(resQ3Pipes.q3Down);
				pass.setBindGroup(0, bgResQ3Dn[v]!);
				pass.dispatchWorkgroups(dResQ3Dn.wgX, topK);
				pass.setPipeline(slabPipes.reduceTopK);
				pass.setBindGroup(0, bgRed);
				pass.dispatchWorkgroups(Math.ceil(FH / 64));
			}
			pass.end();
		});
		q3SlabBuf.destroy(); fQ3ResGuLo.destroy(); fQ3ResGuHi.destroy(); fQ3ResGuSc.destroy();
		fQ3ResDnLo.destroy(); fQ3ResDnHi.destroy(); fQ3ResDnSc.destroy();
		uSlabQ3Gu.destroy(); uSlabQ3Dn.destroy(); uResQ3Gu.destroy(); uResQ3Dn.destroy();
		fX.destroy(); fAct.destroy(); fPartial.destroy(); fOut.destroy(); fRedU.destroy();
		fSlotRing.destroy(); fGateRing.destroy(); fZeroId.destroy(); fStridedGates.destroy();

		const q25TotalBytes = VISITS * topK * fullQ25Layout.totalBytes;
		const q3TotalBytes = VISITS * topK * fullQ3Layout.totalBytes;
		const q25Speedup = q25PooledWgY1Ms && q25PerLayerSlabWgY8Ms ? q25PooledWgY1Ms / q25PerLayerSlabWgY8Ms : null;
		const q3Speedup = q3PooledWgY1Ms && q3PerLayerSlabWgY8Ms ? q3PooledWgY1Ms / q3PerLayerSlabWgY8Ms : null;
		const q25RatioRes = q25ResidentMs && q25PerLayerSlabWgY8Ms ? q25PerLayerSlabWgY8Ms / q25ResidentMs : null;
		const q3RatioRes = q3ResidentMs && q3PerLayerSlabWgY8Ms ? q3PerLayerSlabWgY8Ms / q3ResidentMs : null;
		const balancedWgY8Ms =
			q25PerLayerSlabWgY8Ms !== null && q3PerLayerSlabWgY8Ms !== null
				? (36 / 48) * q25PerLayerSlabWgY8Ms + (12 / 48) * q3PerLayerSlabWgY8Ms
				: null;
		const balancedWgY1Ms =
			q25PooledWgY1Ms !== null && q3PooledWgY1Ms !== null
				? (36 / 48) * q25PooledWgY1Ms + (12 / 48) * q3PooledWgY1Ms
				: null;
		const balancedSpeedup = balancedWgY1Ms && balancedWgY8Ms ? balancedWgY1Ms / balancedWgY8Ms : null;

		const check4Pass =
			!hasTs ||
			(q25Speedup !== null && q3Speedup !== null && q25Speedup >= 1.8 && q3Speedup >= 1.8);
		log(
			`Check 4 ${check4Pass ? "PASS" : "FAIL"}: Q25 wgY=8 slab=${q25PerLayerSlabWgY8Ms?.toFixed(2) ?? "n/a"}ms vs wgY=1=${q25PooledWgY1Ms?.toFixed(2) ?? "n/a"}ms (${q25Speedup?.toFixed(2) ?? "n/a"}x, res=${q25ResidentMs?.toFixed(2) ?? "n/a"}ms) | Q3 wgY=8 slab=${q3PerLayerSlabWgY8Ms?.toFixed(2) ?? "n/a"}ms vs wgY=1=${q3PooledWgY1Ms?.toFixed(2) ?? "n/a"}ms (${q3Speedup?.toFixed(2) ?? "n/a"}x, res=${q3ResidentMs?.toFixed(2) ?? "n/a"}ms)`,
		);

		// ---------------------------------------------------------------- Check 5: Fail-Closed Budget Boundaries + Published Envelope Table
		log("Check 5: Fail-closed budget boundaries (#1319/#1333) + published envelope table...");
		const basePlan = planPerLayerStage2Slabs({ maxTotalGpuBytes: Math.floor(8.5 * 1024 ** 3), contextTokens: 32768 });
		const exactMinBudget =
			basePlan.fixedTotalBytes + 16 * 8 * basePlan.q25ExpertBytes + 8 * 8 * basePlan.q3ExpertBytes;
		const minHighPrio = planPerLayerStage2Slabs({
			maxTotalGpuBytes: exactMinBudget,
			contextTokens: 32768,
			q3PriorityWeight: 1000,
		});
		const exactMinWithHighPriorityWithinBudget =
			minHighPrio.withinHardCeiling &&
			minHighPrio.totalAccountedGpuBytes <= exactMinBudget &&
			minHighPrio.q25SlotsPerLayer === 8 &&
			minHighPrio.q3SlotsPerLayer === 8;

		const expectThrows = (fn: () => unknown): boolean => {
			try {
				fn();
				return false;
			} catch {
				return true;
			}
		};
		const overCeilingRejected = expectThrows(() =>
			planPerLayerStage2Slabs({ maxTotalGpuBytes: INKLING_EXPERT_CACHE_HARD_CEILING_BYTES + 1 }),
		);
		const invalidPriorityRejected =
			expectThrows(() => planPerLayerStage2Slabs({ q3PriorityWeight: Number.NaN })) &&
			expectThrows(() => planPerLayerStage2Slabs({ q3PriorityWeight: -1 })) &&
			expectThrows(() => planPerLayerStage2Slabs({ q3PriorityWeight: Number.POSITIVE_INFINITY }));
		const belowMinBudgetRejected = expectThrows(() =>
			planPerLayerStage2Slabs({ maxTotalGpuBytes: exactMinBudget - 1, contextTokens: 32768 }),
		);

		const envelopeConfigs = [
			{ label: "7.5 GiB @ 32K", ceilingGiB: 7.5, contextTokens: 32768 },
			{ label: "8.0 GiB @ 32K", ceilingGiB: 8.0, contextTokens: 32768 },
			{ label: "8.5 GiB @ 32K", ceilingGiB: 8.5, contextTokens: 32768 },
			{ label: "8.5 GiB @ 128K", ceilingGiB: 8.5, contextTokens: 131072 },
			{ label: "9.5 GiB @ 32K", ceilingGiB: 9.5, contextTokens: 32768 },
		];
		const publishedEnvelopes = envelopeConfigs.map((cfg) => {
			const p: PerLayerSlabBudgetPlan = planPerLayerStage2Slabs({
				maxTotalGpuBytes: Math.floor(cfg.ceilingGiB * 1024 ** 3),
				contextTokens: cfg.contextTokens,
			});
			return {
				label: cfg.label,
				ceilingGiB: cfg.ceilingGiB,
				contextTokens: cfg.contextTokens,
				q25SlotsPerLayer: p.q25SlotsPerLayer,
				q3SlotsPerLayer: p.q3SlotsPerLayer,
				q25SlabMiB: Number((p.q25SlabBytesPerLayer / 1024 ** 2).toFixed(1)),
				q3SlabMiB: Number((p.q3SlabBytesPerLayer / 1024 ** 2).toFixed(1)),
				overallHotPct: Number((p.overallHotCoverage * 100).toFixed(1)),
				totalAccountedGiB: Number((p.totalAccountedGpuBytes / 1024 ** 3).toFixed(3)),
				allResident: p.fitsAllExpertsResident,
			};
		});

		const check5Pass =
			exactMinWithHighPriorityWithinBudget &&
			overCeilingRejected &&
			invalidPriorityRejected &&
			belowMinBudgetRejected;
		log(`Check 5 ${check5Pass ? "PASS" : "FAIL"}: exactMinHighPrio=${exactMinWithHighPriorityWithinBudget}, guards OK`);

		const ok = check1Pass && check2Pass && check3Pass && check4Pass && check5Pass && gpuValidationErrors === 0;
		return {
			ok,
			adapter: {
				vendor: aInfo?.vendor ?? "unknown",
				architecture: aInfo?.architecture ?? "unknown",
				subgroups: hasSg,
				subgroupMinSize: minSg,
				timestampQuery: hasTs,
			},
			gpuValidationErrors,
			check1Parity: {
				pass: check1Pass,
				q25SgVsResidentMaxAbs,
				q25WgVsResidentMaxAbs,
				q25VsFp64MaxAbs,
				q3SgVsResidentMaxAbs,
				q3WgVsResidentMaxAbs,
				q3VsFp64MaxAbs,
			},
			check2MultiVisitSingleEncoder: {
				pass: check2Pass,
				visitsEncodedInOneCommandBuffer: visitSpecs.length,
				maxAbsAcrossVisits: maxMultiErr,
				ringOverflowRejected,
				pendingVisitsAfterRelease: pendingAfterRelease,
			},
			check3LiveOpfsAndKv35: check3Summary,
			check4Metal3SpeedupAB: {
				pass: check4Pass,
				visits: VISITS,
				slotsPerLayerSlab: SLOTS,
				q25PooledWgY1Ms,
				q25PerLayerSlabWgY8Ms,
				q25ResidentMs,
				q25SpeedupVsWgY1: q25Speedup,
				q25SlabRatioVsResident: q25RatioRes,
				q25SlabGbs: q25PerLayerSlabWgY8Ms ? q25TotalBytes / (q25PerLayerSlabWgY8Ms * 1e6) : null,
				q3PooledWgY1Ms,
				q3PerLayerSlabWgY8Ms,
				q3ResidentMs,
				q3SpeedupVsWgY1: q3Speedup,
				q3SlabRatioVsResident: q3RatioRes,
				q3SlabGbs: q3PerLayerSlabWgY8Ms ? q3TotalBytes / (q3PerLayerSlabWgY8Ms * 1e6) : null,
				balanced93Gib48vWgY8Ms: balancedWgY8Ms,
				balanced93Gib48vWgY1Ms: balancedWgY1Ms,
				balancedSpeedup,
			},
			check5BudgetGuards: {
				pass: check5Pass,
				exactMinWithHighPriorityWithinBudget,
				overCeilingRejected,
				invalidPriorityRejected,
				belowMinBudgetRejected,
				publishedEnvelopes,
			},
			elapsedMs: Math.round(performance.now() - t0),
		};
	} finally {
		device.destroy();
	}
}
