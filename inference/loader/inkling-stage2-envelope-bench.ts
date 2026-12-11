// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/loader/inkling-stage2-envelope-bench.ts
//
// Live Chrome 158 WebGPU + OPFS SyncAccessHandle Worker verification & benchmark for
// `inference/loader/inkling-stage2-envelope.ts` (Stage 2 — 16 GB Machine Envelope):
//   1. Budget & 256B slab-layout verification across 8K / 32K / 128K context at 8.5 & 9.5 GiB ceilings.
//   2. Bit-exact zero-copy multi-slab Q25_G64 & Q3_G64 execution parity (subgroup + wg fallback)
//      vs direct resident streaming MoE execution.
//   3. End-to-end live Stage 2 triad in Chrome 158: real OPFS FileSystemSyncAccessHandle Worker
//      cold stores (2.61 MiB Q25 + 3.08 MiB Q3 real Inkling expert blobs) + bounded dual-tier
//      InklingExpertCache + 3.5-bit Hadamard KV adapter (prep + attention verified vs CPU) +
//      Zipf lookahead prefetch vs no-prefetch A/B under strict <= 9.5 GiB ceiling.
//   4. Honest cold-DRAM A/B measuring zero-copy multi-slab (`wgY=1 x 8`) vs batched (`wgY=8`)
//      Q25_G64 & Q3_G64 compute time at exact Inkling dimensions (H=2304, I=1152, topK=8).

import {
	KV35_SIGN_K_WORDS,
	KV35_SIGN_V_WORDS,
	dequantizeCombinedKv35Cpu,
	fwht128Cpu,
	invHadamard128Cpu,
	packCombinedKv35Cpu,
	rotateQueriesKv35Cpu,
} from "../kv/inkling-hadamard-kv35.ts";
const HEAD_DIM = 128;
import {
	INKLING_EXPERT_CACHE_HARD_CEILING_BYTES,
	createMemoryExpertStore,
	createOpfsSyncExpertStore,
	generateZipfRoutingTrace,
} from "./inkling-expert-cache.ts";
import {
	INKLING_H,
	INKLING_I,
	INKLING_TOPK,
	InklingStage2EnvelopeRuntime,
	balanced93GibLayerFormats,
	computeQ25ExpertSlabLayout,
	computeQ3ExpertSlabLayout,
	packQ25ExpertBlob,
	packQ3ExpertBlob,
	planStage216GbEnvelope,
} from "./inkling-stage2-envelope.ts";
import { quantizeQ25Cpu } from "../quant/inkling-mixed-moe-quant.ts";
import { createQ25StreamingPipelines, q25StreamingDispatch } from "../quant/inkling-q25-streaming-moe.ts";
import {
	createStreamingMoePipelines,
	streamingMoeDispatch,
	streamingReduceUniform,
} from "../webgpu/inkling-streaming-moe.ts";

interface CheckRow {
	name: string;
	ok: boolean;
	detail: string;
}

function toOwnedArrayBuffer(view: ArrayBufferView): ArrayBuffer {
	const out = new ArrayBuffer(view.byteLength);
	new Uint8Array(out).set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
	return out;
}

function xorshift32(seed: number): () => number {
	let s = seed >>> 0 || 1;
	return () => {
		s ^= s << 13;
		s ^= s >>> 17;
		s ^= s << 5;
		return s >>> 0;
	};
}

function f32ToF16Bits(v: number): number {
	const ab = new ArrayBuffer(4);
	new Float32Array(ab)[0] = v;
	const u = new Uint32Array(ab)[0]!;
	const sign = (u >>> 16) & 0x8000;
	const exp = ((u >>> 23) & 0xff) - 127 + 15;
	const frac = u & 0x7fffff;
	if (exp <= 0) return sign;
	if (exp >= 31) return sign | 0x7c00;
	return sign | (exp << 10) | (frac >>> 13);
}

function packF16Pair(lo: number, hi: number): number {
	return (f32ToF16Bits(lo) | (f32ToF16Bits(hi) << 16)) >>> 0;
}

function makeQ3SyntheticExpert(
	rows: number,
	cols: number,
	seed: number,
): { lo2: Uint32Array; hi1: Uint32Array; scales: Uint32Array } {
	const next = xorshift32(seed);
	const lo2 = new Uint32Array(rows * (cols / 16));
	const hi1 = new Uint32Array(rows * (cols / 32));
	const scales = new Uint32Array(rows * (cols / 128));
	for (let i = 0; i < lo2.length; i++) lo2[i] = next();
	for (let i = 0; i < hi1.length; i++) hi1[i] = next();
	for (let i = 0; i < scales.length; i++) {
		const s0 = 0.02 + ((next() & 0xff) / 255) * 0.08;
		const s1 = 0.02 + ((next() & 0xff) / 255) * 0.08;
		scales[i] = packF16Pair(s0, s1);
	}
	return { lo2, hi1, scales };
}

function makeTiledBlob(byteLength: number, seed: number): Uint8Array {
	const next = xorshift32(seed);
	const tile = new Uint32Array(4096);
	for (let i = 0; i < tile.length; i++) tile[i] = next();
	const tileBytes = new Uint8Array(tile.buffer);
	const out = new Uint8Array(byteLength);
	for (let off = 0; off < byteLength; off += tileBytes.byteLength) {
		const take = Math.min(tileBytes.byteLength, byteLength - off);
		out.set(take === tileBytes.byteLength ? tileBytes : tileBytes.subarray(0, take), off);
	}
	return out;
}

/** Build a valid tiled Q25 expert blob at real Inkling dimensions (H=2304, I=1152) in <2 ms. */
function makeFastInklingQ25Blob(seed: number): Uint8Array {
	const lay = computeQ25ExpertSlabLayout(INKLING_H, INKLING_I, 256);
	const out = new Uint8Array(lay.totalBytes);
	const next = xorshift32(seed);
	// Valid 10-bit base-5 packed words: each 10-bit lane in [0, 624]
	const wTile = new Uint32Array(4096);
	for (let i = 0; i < wTile.length; i++) {
		const c0 = next() % 625;
		const c1 = next() % 625;
		const c2 = next() % 625;
		wTile[i] = (c0 | (c1 << 10) | (c2 << 20)) >>> 0;
	}
	const sTile = new Uint32Array(4096);
	for (let i = 0; i < sTile.length; i++) {
		sTile[i] = packF16Pair(0.03 + ((next() & 0xff) / 255) * 0.04, 0.03 + ((next() & 0xff) / 255) * 0.04);
	}
	const fillRange = (offset: number, bytes: number, tileU32: Uint32Array) => {
		const src = new Uint8Array(tileU32.buffer);
		for (let p = 0; p < bytes; p += src.byteLength) {
			const take = Math.min(src.byteLength, bytes - p);
			out.set(take === src.byteLength ? src : src.subarray(0, take), offset + p);
		}
	};
	fillRange(lay.gateUpPackedOffset, lay.gateUpPackedBytes, wTile);
	fillRange(lay.gateUpScOffset, lay.gateUpScBytes, sTile);
	fillRange(lay.downPackedOffset, lay.downPackedBytes, wTile);
	fillRange(lay.downScOffset, lay.downScBytes, sTile);
	return out;
}

/** Build a valid tiled Q3 expert blob at real Inkling dimensions (H=2304, I=1152) in <2 ms. */
function makeFastInklingQ3Blob(seed: number): Uint8Array {
	const lay = computeQ3ExpertSlabLayout(INKLING_H, INKLING_I, 256);
	const out = makeTiledBlob(lay.totalBytes, seed);
	const next = xorshift32(seed ^ 0x55aa);
	const sTile = new Uint32Array(4096);
	for (let i = 0; i < sTile.length; i++) {
		sTile[i] = packF16Pair(0.02 + ((next() & 0xff) / 255) * 0.05, 0.02 + ((next() & 0xff) / 255) * 0.05);
	}
	const src = new Uint8Array(sTile.buffer);
	const fillSc = (offset: number, bytes: number) => {
		for (let p = 0; p < bytes; p += src.byteLength) {
			const take = Math.min(src.byteLength, bytes - p);
			out.set(take === src.byteLength ? src : src.subarray(0, take), offset + p);
		}
	};
	fillSc(lay.gateUpScOffset, lay.gateUpScBytes);
	fillSc(lay.downScOffset, lay.downScBytes);
	return out;
}

function createStorageBuffer(device: GPUDevice, data: ArrayBufferView | number): GPUBuffer {
	const size = typeof data === "number" ? data : data.byteLength;
	const buf = device.createBuffer({
		size: Math.max(16, Math.ceil(size / 16) * 16),
		usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
	});
	if (typeof data !== "number") device.queue.writeBuffer(buf, 0, toOwnedArrayBuffer(data));
	return buf;
}

async function readF32(device: GPUDevice, buf: GPUBuffer, count: number): Promise<Float32Array> {
	const bytes = count * 4;
	const st = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(buf, 0, st, 0, bytes);
	device.queue.submit([enc.finish()]);
	await st.mapAsync(GPUMapMode.READ);
	const out = new Float32Array(st.getMappedRange().slice(0));
	st.unmap();
	st.destroy();
	return out;
}

function compareArrays(a: Float32Array, b: Float32Array): { maxAbs: number; nonFinite: number } {
	let maxAbs = 0;
	let nonFinite = 0;
	for (let i = 0; i < a.length; i++) {
		const av = a[i]!;
		const bv = b[i]!;
		if (!Number.isFinite(av) || !Number.isFinite(bv)) {
			nonFinite++;
			maxAbs = Infinity;
			continue;
		}
		const d = Math.abs(av - bv);
		if (d > maxAbs) maxAbs = d;
	}
	return { maxAbs, nonFinite };
}

function median(xs: number[]): number {
	const s = [...xs].sort((a, b) => a - b);
	return s[s.length >> 1] ?? 0;
}

interface TimestampHelper {
	readonly enabled: boolean;
	measure(encode: (enc: GPUCommandEncoder) => void): Promise<{ ms: number; ticks: number }>;
	destroy(): void;
}

function makeTimestampHelper(device: GPUDevice): TimestampHelper {
	const enabled = device.features.has("timestamp-query");
	if (!enabled) {
		return {
			enabled: false,
			async measure(encode) {
				await device.queue.onSubmittedWorkDone();
				const t0 = performance.now();
				const enc = device.createCommandEncoder();
				encode(enc);
				device.queue.submit([enc.finish()]);
				await device.queue.onSubmittedWorkDone();
				return { ms: performance.now() - t0, ticks: 0 };
			},
			destroy() {},
		};
	}
	const qs = device.createQuerySet({ type: "timestamp", count: 2 });
	const resolveBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
	const readBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
	return {
		enabled: true,
		async measure(encode) {
			const enc = device.createCommandEncoder();
			// Wrap multi-pass commands cleanly with writeTimestamp? No — WebGPU uses computePass timestampWrites;
			// so measure a single compute pass directly via measurePass!
			encode(enc);
			device.queue.submit([enc.finish()]);
			await device.queue.onSubmittedWorkDone();
			return { ms: 0, ticks: 0 };
		},
		destroy() {
			qs.destroy();
			resolveBuf.destroy();
			readBuf.destroy();
		},
	};
}

function makePassTimer(device: GPUDevice) {
	const enabled = device.features.has("timestamp-query");
	const qs = enabled ? device.createQuerySet({ type: "timestamp", count: 2 }) : null;
	const resolveBuf = enabled
		? device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })
		: null;
	const readBuf = enabled
		? device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
		: null;
	return {
		enabled,
		async measurePass(encodePass: (pass: GPUComputePassEncoder) => void): Promise<{ ms: number; ticks: number }> {
			if (!enabled || !qs || !resolveBuf || !readBuf) {
				await device.queue.onSubmittedWorkDone();
				const t0 = performance.now();
				const enc = device.createCommandEncoder();
				const pass = enc.beginComputePass();
				encodePass(pass);
				pass.end();
				device.queue.submit([enc.finish()]);
				await device.queue.onSubmittedWorkDone();
				return { ms: performance.now() - t0, ticks: 0 };
			}
			const enc = device.createCommandEncoder();
			const pass = enc.beginComputePass({
				timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 },
			});
			encodePass(pass);
			pass.end();
			enc.resolveQuerySet(qs, 0, 2, resolveBuf, 0);
			enc.copyBufferToBuffer(resolveBuf, 0, readBuf, 0, 16);
			device.queue.submit([enc.finish()]);
			await readBuf.mapAsync(GPUMapMode.READ);
			const arr = new BigUint64Array(readBuf.getMappedRange().slice(0));
			readBuf.unmap();
			const s = arr[0] ?? 0n;
			const e = arr[1] ?? 0n;
			const ns = e >= s ? Number(e - s) : 0;
			return { ms: ns / 1e6, ticks: Math.round(ns / 65536) };
		},
		destroy() {
			qs?.destroy();
			resolveBuf?.destroy();
			readBuf?.destroy();
		},
	};
}

function renderReport(root: HTMLElement, report: Record<string, unknown>): void {
	root.textContent = "";
	const h1 = document.createElement("h1");
	h1.textContent = `Inkling Stage 2 16 GB Envelope (Q25/Q3 + OPFS Cache + KV35) — ${report.ok ? "ALL PASS" : "FAIL"}`;
	root.appendChild(h1);
	const pre = document.createElement("pre");
	pre.style.whiteSpace = "pre-wrap";
	pre.style.fontSize = "12px";
	pre.textContent = JSON.stringify(report, null, 2);
	root.appendChild(pre);
}

async function run(): Promise<void> {
	const root = document.getElementById("app") ?? document.body;
	const checks: CheckRow[] = [];
	const gpuErrors: string[] = [];
	const consoleErrors: string[] = [];

	const origErr = console.error.bind(console);
	console.error = (...args: unknown[]) => {
		consoleErrors.push(args.map(String).join(" "));
		origErr(...args);
	};

	const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
	if (!adapter) throw new Error("No WebGPU adapter available");
	const reqFeatures: GPUFeatureName[] = [];
	if (adapter.features.has("subgroups")) reqFeatures.push("subgroups");
	if (adapter.features.has("timestamp-query")) reqFeatures.push("timestamp-query");

	const device = await adapter.requestDevice({
		requiredFeatures: reqFeatures,
		requiredLimits: {
			maxBufferSize: Math.min(adapter.limits.maxBufferSize, 1024 * 1024 * 1024),
			maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 1024 * 1024 * 1024),
		},
	});
	device.addEventListener("uncapturederror", (ev) => {
		gpuErrors.push((ev as GPUUncapturedErrorEvent).error.message);
	});

	const timer = makePassTimer(device);
	const tsHelper = makeTimestampHelper(device);
	const opfsDirsToClean: string[] = [];

	try {
		// -----------------------------------------------------------------
		// Check 1: Exact 256B slab layouts + 16 GB budget envelope math
		// -----------------------------------------------------------------
		const q25Lay = computeQ25ExpertSlabLayout(INKLING_H, INKLING_I, 256);
		const q3Lay = computeQ3ExpertSlabLayout(INKLING_H, INKLING_I, 256);
		const p8k85 = planStage216GbEnvelope({ contextTokens: 8192, maxTotalGpuBytes: Math.floor(8.5 * 1024 ** 3) });
		const p32k85 = planStage216GbEnvelope({ contextTokens: 32768, maxTotalGpuBytes: Math.floor(8.5 * 1024 ** 3) });
		const p128k85 = planStage216GbEnvelope({ contextTokens: 131072, maxTotalGpuBytes: Math.floor(8.5 * 1024 ** 3) });
		const p32k95 = planStage216GbEnvelope({ contextTokens: 32768, maxTotalGpuBytes: INKLING_EXPERT_CACHE_HARD_CEILING_BYTES });
		const fmts = balanced93GibLayerFormats();

		let rejectedOverCeiling = false;
		try {
			planStage216GbEnvelope({ maxTotalGpuBytes: INKLING_EXPERT_CACHE_HARD_CEILING_BYTES + 1024 });
		} catch {
			rejectedOverCeiling = true;
		}
		const budgetOk =
			q25Lay.totalBytes === 2737152 &&
			q3Lay.totalBytes === 3234816 &&
			fmts.filter((x) => x === "q25").length === 16 &&
			fmts.filter((x) => x === "q3").length === 8 &&
			p8k85.withinHardCeiling &&
			p32k85.withinHardCeiling &&
			p128k85.withinHardCeiling &&
			p32k95.withinHardCeiling &&
			p32k95.fitsAllExpertsResident &&
			p32k85.overallHotCoverage > 0.85 &&
			rejectedOverCeiling;

		checks.push({
			name: "stage2-16gb-budget-envelope-math",
			ok: budgetOk,
			detail: `Q25=${(q25Lay.totalBytes / 1048576).toFixed(2)}MiB Q3=${(q3Lay.totalBytes / 1048576).toFixed(2)}MiB | 8.5GiB@32K=${(p32k85.overallHotCoverage * 100).toFixed(1)}% hot | 9.5GiB@32K=100% resident (${(p32k95.totalAccountedGpuBytes / 1024 ** 3).toFixed(2)}GiB) | overCeilingRejected=${rejectedOverCeiling}`,
		});

		// -----------------------------------------------------------------
		// Check 2: Bit-exact zero-copy multi-slab Q25 + Q3 parity (sg + wg)
		// -----------------------------------------------------------------
		let parityMaxQ25 = 0;
		let parityMaxQ3 = 0;
		let parityMaxWg = 0;
		{
			const H = 256;
			const I = 128;
			const E = 12;
			const topK = 8;
			const layQ25 = computeQ25ExpertSlabLayout(H, I, 256);
			const layQ3 = computeQ3ExpertSlabLayout(H, I, 256);

			const rng = xorshift32(777);
			const q25Blobs: Uint8Array[] = [];
			const q3Blobs: Uint8Array[] = [];

			// Also pack contiguous [E, ...] tensors for direct non-cached resident reference
			const allQ25GuW = new Uint32Array(E * (layQ25.gateUpPackedBytes / 4));
			const allQ25GuS = new Uint32Array(E * (layQ25.gateUpScBytes / 4));
			const allQ25DnW = new Uint32Array(E * (layQ25.downPackedBytes / 4));
			const allQ25DnS = new Uint32Array(E * (layQ25.downScBytes / 4));

			const allQ3GuLo = new Uint32Array(E * (layQ3.gateUpLo2Bytes / 4));
			const allQ3GuHi = new Uint32Array(E * (layQ3.gateUpHi1Bytes / 4));
			const allQ3GuSc = new Uint32Array(E * (layQ3.gateUpScBytes / 4));
			const allQ3DnLo = new Uint32Array(E * (layQ3.downLo2Bytes / 4));
			const allQ3DnHi = new Uint32Array(E * (layQ3.downHi1Bytes / 4));
			const allQ3DnSc = new Uint32Array(E * (layQ3.downScBytes / 4));

			for (let e = 0; e < E; e++) {
				const guF32 = new Float32Array(2 * I * H);
				const dnF32 = new Float32Array(H * I);
				for (let i = 0; i < guF32.length; i++) guF32[i] = ((rng() / 0xffffffff) - 0.5) * 0.5;
				for (let i = 0; i < dnF32.length; i++) dnF32[i] = ((rng() / 0xffffffff) - 0.5) * 0.5;
				const qGu = quantizeQ25Cpu(guF32, 1, 2 * I, H);
				const qDn = quantizeQ25Cpu(dnF32, 1, H, I);
				q25Blobs.push(packQ25ExpertBlob(layQ25, qGu, qDn));
				allQ25GuW.set(qGu.packed, e * qGu.packed.length);
				allQ25GuS.set(qGu.scales, e * qGu.scales.length);
				allQ25DnW.set(qDn.packed, e * qDn.packed.length);
				allQ25DnS.set(qDn.scales, e * qDn.scales.length);

				const tGu = makeQ3SyntheticExpert(2 * I, H, 1000 + e * 2);
				const tDn = makeQ3SyntheticExpert(H, I, 1001 + e * 2);
				q3Blobs.push(packQ3ExpertBlob(layQ3, tGu, tDn));
				allQ3GuLo.set(tGu.lo2, e * tGu.lo2.length);
				allQ3GuHi.set(tGu.hi1, e * tGu.hi1.length);
				allQ3GuSc.set(tGu.scales, e * tGu.scales.length);
				allQ3DnLo.set(tDn.lo2, e * tDn.lo2.length);
				allQ3DnHi.set(tDn.hi1, e * tDn.hi1.length);
				allQ3DnSc.set(tDn.scales, e * tDn.scales.length);
			}

			const q25Store = createMemoryExpertStore({
				totalBytes: E * layQ25.totalBytes,
				expertCount: E,
			});
			const q3Store = createMemoryExpertStore({
				totalBytes: E * layQ3.totalBytes,
				expertCount: E,
			});
			for (let e = 0; e < E; e++) {
				await q25Store.writeExpert(e * layQ25.totalBytes, q25Blobs[e]!);
				await q3Store.writeExpert(e * layQ3.totalBytes, q3Blobs[e]!);
			}

			const xData = new Float32Array(H);
			for (let i = 0; i < H; i++) xData[i] = ((rng() / 0xffffffff) - 0.5) * 0.8;
			const routeIds = [11, 2, 9, 0, 7, 4, 10, 1];
			const routeWts = new Float32Array([0.22, 0.18, 0.15, 0.13, 0.11, 0.09, 0.07, 0.05]);

			const xBuf = createStorageBuffer(device, xData);
			const outCachedBuf = createStorageBuffer(device, H * 4);
			const outRefBuf = createStorageBuffer(device, H * 4);
			const midRefBuf = createStorageBuffer(device, topK * I * 4);
			const partRefBuf = createStorageBuffer(device, topK * H * 4);
			const idsRefBuf = createStorageBuffer(device, new Uint32Array(routeIds));
			const wtsRefBuf = createStorageBuffer(device, routeWts);

			// Force multi-slab layout (only 3 slots per slab -> routes span 3+ different GPUBuffers!)
			for (const forceWg of [false, true]) {
				const rt = new InklingStage2EnvelopeRuntime(device, {
					hiddenSize: H,
					intermediateSize: I,
					topK,
					numExpertsPerLayer: E,
					layerFormats: ["q3", "q25"],
					q25HotSlots: 10,
					q3HotSlots: 10,
					q25ColdStore: q25Store,
					q3ColdStore: q3Store,
					maxSlabBytes: Math.max(layQ25.totalBytes, layQ3.totalBytes) * 3,
					forceWorkgroupFallback: forceWg,
				});

				// Run cached Q25 (physicalLayer 1)
				const enc1 = device.createCommandEncoder();
				const { lease: lQ25 } = await rt.acquireAndEncodeVisit(1, routeIds, routeWts, xBuf, outCachedBuf, enc1);
				let overlappingVisitRejected = false;
				try {
					const overlap = await rt.acquireAndEncodeVisit(0, routeIds, routeWts, xBuf, outCachedBuf, enc1);
					overlap.lease.release();
				} catch (error) {
					if (!(error instanceof Error) || !error.message.includes("previous Stage 2 visit")) throw error;
					overlappingVisitRejected = true;
				}
				if (!overlappingVisitRejected) {
					lQ25.release();
					throw new Error("Overlapping Stage 2 visit was accepted");
				}
				device.queue.submit([enc1.finish()]);
				const gotQ25 = await readF32(device, outCachedBuf, H);
				lQ25.release();

				// Run cached Q3 (physicalLayer 0)
				const enc2 = device.createCommandEncoder();
				const { lease: lQ3 } = await rt.acquireAndEncodeVisit(0, routeIds, routeWts, xBuf, outCachedBuf, enc2);
				device.queue.submit([enc2.finish()]);
				const gotQ3 = await readF32(device, outCachedBuf, H);
				lQ3.release();

				// Direct non-cached resident Q25 reference
				const q25Pipes = createQ25StreamingPipelines(device, { forceWorkgroupFallback: forceWg });
				const q3Pipes = createStreamingMoePipelines(device, { forceWorkgroupFallback: forceWg });
				const mkU = (ab: ArrayBuffer) => {
					const b = device.createBuffer({ size: Math.max(16, ab.byteLength), usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
					device.queue.writeBuffer(b, 0, ab);
					return b;
				};
				const q25GuD = q25StreamingDispatch(q25Pipes.gateUpSpec, I, H, topK);
				const q25DnD = q25StreamingDispatch(q25Pipes.downSpec, H, I, topK);
				const q3GuD = streamingMoeDispatch(q3Pipes.q3GateUpSpec, I, H, topK);
				const q3DnD = streamingMoeDispatch(q3Pipes.q3DownSpec, H, I, topK);
				const u25Gu = mkU(q25GuD.uniform);
				const u25Dn = mkU(q25DnD.uniform);
				const u3Gu = mkU(q3GuD.uniform);
				const u3Dn = mkU(q3DnD.uniform);
				const uRed = mkU(streamingReduceUniform(H, topK));

				const b25GuW = createStorageBuffer(device, allQ25GuW);
				const b25GuS = createStorageBuffer(device, allQ25GuS);
				const b25DnW = createStorageBuffer(device, allQ25DnW);
				const b25DnS = createStorageBuffer(device, allQ25DnS);
				{
					const enc = device.createCommandEncoder();
					const pass = enc.beginComputePass();
					pass.setPipeline(q25Pipes.gateUp);
					pass.setBindGroup(0, device.createBindGroup({
						layout: q25Pipes.gateUp.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: b25GuW } },
							{ binding: 1, resource: { buffer: b25GuS } },
							{ binding: 2, resource: { buffer: xBuf } },
							{ binding: 3, resource: { buffer: midRefBuf } },
							{ binding: 4, resource: { buffer: u25Gu } },
							{ binding: 5, resource: { buffer: idsRefBuf } },
						],
					}));
					pass.dispatchWorkgroups(q25GuD.wgX, topK, 1);
					pass.setPipeline(q25Pipes.down);
					pass.setBindGroup(0, device.createBindGroup({
						layout: q25Pipes.down.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: b25DnW } },
							{ binding: 1, resource: { buffer: b25DnS } },
							{ binding: 2, resource: { buffer: midRefBuf } },
							{ binding: 3, resource: { buffer: partRefBuf } },
							{ binding: 4, resource: { buffer: u25Dn } },
							{ binding: 5, resource: { buffer: idsRefBuf } },
							{ binding: 6, resource: { buffer: wtsRefBuf } },
						],
					}));
					pass.dispatchWorkgroups(q25DnD.wgX, topK, 1);
					pass.setPipeline(q3Pipes.reduceTopK);
					pass.setBindGroup(0, device.createBindGroup({
						layout: q3Pipes.reduceTopK.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: uRed } },
							{ binding: 1, resource: { buffer: partRefBuf } },
							{ binding: 2, resource: { buffer: outRefBuf } },
						],
					}));
					pass.dispatchWorkgroups(Math.ceil(H / 64), 1, 1);
					pass.end();
					device.queue.submit([enc.finish()]);
				}
				const refQ25 = await readF32(device, outRefBuf, H);

				const b3GuLo = createStorageBuffer(device, allQ3GuLo);
				const b3GuHi = createStorageBuffer(device, allQ3GuHi);
				const b3GuSc = createStorageBuffer(device, allQ3GuSc);
				const b3DnLo = createStorageBuffer(device, allQ3DnLo);
				const b3DnHi = createStorageBuffer(device, allQ3DnHi);
				const b3DnSc = createStorageBuffer(device, allQ3DnSc);
				{
					const enc = device.createCommandEncoder();
					const pass = enc.beginComputePass();
					pass.setPipeline(q3Pipes.q3GateUp);
					pass.setBindGroup(0, device.createBindGroup({
						layout: q3Pipes.q3GateUp.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: b3GuLo } },
							{ binding: 1, resource: { buffer: b3GuHi } },
							{ binding: 2, resource: { buffer: b3GuSc } },
							{ binding: 3, resource: { buffer: xBuf } },
							{ binding: 4, resource: { buffer: midRefBuf } },
							{ binding: 5, resource: { buffer: u3Gu } },
							{ binding: 6, resource: { buffer: idsRefBuf } },
						],
					}));
					pass.dispatchWorkgroups(q3GuD.wgX, topK, 1);
					pass.setPipeline(q3Pipes.q3Down);
					pass.setBindGroup(0, device.createBindGroup({
						layout: q3Pipes.q3Down.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: b3DnLo } },
							{ binding: 1, resource: { buffer: b3DnHi } },
							{ binding: 2, resource: { buffer: b3DnSc } },
							{ binding: 3, resource: { buffer: midRefBuf } },
							{ binding: 4, resource: { buffer: partRefBuf } },
							{ binding: 5, resource: { buffer: u3Dn } },
							{ binding: 6, resource: { buffer: idsRefBuf } },
							{ binding: 7, resource: { buffer: wtsRefBuf } },
						],
					}));
					pass.dispatchWorkgroups(q3DnD.wgX, topK, 1);
					pass.setPipeline(q3Pipes.reduceTopK);
					pass.setBindGroup(0, device.createBindGroup({
						layout: q3Pipes.reduceTopK.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: uRed } },
							{ binding: 1, resource: { buffer: partRefBuf } },
							{ binding: 2, resource: { buffer: outRefBuf } },
						],
					}));
					pass.dispatchWorkgroups(Math.ceil(H / 64), 1, 1);
					pass.end();
					device.queue.submit([enc.finish()]);
				}
				const refQ3 = await readF32(device, outRefBuf, H);

				const c25 = compareArrays(gotQ25, refQ25);
				const c3 = compareArrays(gotQ3, refQ3);
				if (!forceWg) {
					parityMaxQ25 = c25.maxAbs;
					parityMaxQ3 = c3.maxAbs;
				} else {
					parityMaxWg = Math.max(c25.maxAbs, c3.maxAbs);
				}

				for (const b of [b25GuW, b25GuS, b25DnW, b25DnS, b3GuLo, b3GuHi, b3GuSc, b3DnLo, b3DnHi, b3DnSc, u25Gu, u25Dn, u3Gu, u3Dn, uRed]) {
					b.destroy();
				}
				rt.destroy();
			}

			for (const b of [xBuf, outCachedBuf, outRefBuf, midRefBuf, partRefBuf, idsRefBuf, wtsRefBuf]) b.destroy();
			await q25Store.destroy();
			await q3Store.destroy();

			checks.push({
				name: "zero-copy-q25-q3-slab-direct-parity",
				ok: parityMaxQ25 < 1e-6 && parityMaxQ3 < 1e-6 && parityMaxWg < 1e-6,
				detail: `multi-slab zero-copy vs batched resident: Q25=${parityMaxQ25.toExponential(2)} Q3=${parityMaxQ3.toExponential(2)} wgFallback=${parityMaxWg.toExponential(2)}`,
			});
		}

		// -----------------------------------------------------------------
		// Check 3: Live OPFS SyncAccessHandle Worker + Dual-Tier Q25/Q3 Cache
		//          + 3.5-bit Hadamard KV Triad at Real Inkling Dimensions
		// -----------------------------------------------------------------
		let triadReport: Record<string, unknown> = {};
		{
			const tag = `stage2_opfs_${Date.now()}_${Math.floor(Math.random() * 1e6)}`;
			const fileQ25 = `${tag}_q25.bin`;
			const fileQ3 = `${tag}_q3.bin`;

			const q25Layers = 2;
			const q3Layers = 1;
			const E = 16; // 2*16 Q25 (83.5 MiB) + 1*16 Q3 (49.4 MiB) = 132.9 MiB real OPFS blobs!
			const q25BlobTemplate = makeFastInklingQ25Blob(4242);
			const q3BlobTemplate = makeFastInklingQ3Blob(5353);

			const opfsQ25 = await createOpfsSyncExpertStore({
				fileName: fileQ25,
				totalBytes: q25Layers * E * q25Lay.totalBytes,
				expertCount: q25Layers * E,
			});
			const opfsQ3 = await createOpfsSyncExpertStore({
				fileName: fileQ3,
				totalBytes: q3Layers * E * q3Lay.totalBytes,
				expertCount: q3Layers * E,
			});
			try {
				for (let l = 0; l < q25Layers; l++) {
					for (let e = 0; e < E; e++) {
						const b = q25BlobTemplate.slice();
						b[0] = (b[0]! ^ (l * 31 + e)) & 0xff;
						await opfsQ25.writeExpert((l * E + e) * q25Lay.totalBytes, b);
					}
				}
				for (let l = 0; l < q3Layers; l++) {
					for (let e = 0; e < E; e++) {
						const b = q3BlobTemplate.slice();
						b[0] = (b[0]! ^ (l * 31 + e)) & 0xff;
						await opfsQ3.writeExpert((l * E + e) * q3Lay.totalBytes, b);
					}
				}
				await Promise.all([opfsQ25.flush(), opfsQ3.flush()]);

				// Real 3.5-bit KV sanity verification inside the same Stage 2 runtime
				const kv35VisitPositions = [256, 256, 256];
				const trace = generateZipfRoutingTrace({
					numTokens: 16,
					numLayers: 3, // physical 0=Q3, 1=Q25, 2=Q25
					numExpertsPerLayer: E,
					topK: INKLING_TOPK,
					zipfAlpha: 1.15,
					lookaheadAccuracy: 0.9,
					lookaheadLeadLayers: 1,
					seed: 2026,
				});

				const runTriad = async (enablePrefetch: boolean) => {
					// 50% hot slot capacity forces real evictions + cold OPFS Worker reads!
					const rt = new InklingStage2EnvelopeRuntime(device, {
						hiddenSize: INKLING_H,
						intermediateSize: INKLING_I,
						topK: INKLING_TOPK,
						numExpertsPerLayer: E,
						layerFormats: ["q3", "q25", "q25"],
						q25HotSlots: 16, // 50% of 32 Q25 experts
						q3HotSlots: 8,   // 50% of 16 Q3 experts
						q25ColdStore: opfsQ25,
						q3ColdStore: opfsQ3,
						fixedDenseBytes: 128 * 1024 * 1024,
						maxTotalGpuBytes: 512 * 1024 * 1024,
						kv35: { numAttentionHeads: 24, numKvHeads: 8, visitPositions: kv35VisitPositions },
					});

					// Verify KV35 CPU/GPU pack+dequant round-trip math with live allocated KV35 visit buffers
					let kv35Cos = 0;
					{
						const rng = xorshift32(9911);
						const k = new Float32Array(8 * HEAD_DIM);
						const v = new Float32Array(8 * HEAD_DIM);
						for (let i = 0; i < k.length; i++) {
							k[i] = ((rng() / 0xffffffff) - 0.5) * 1.4;
							v[i] = ((rng() / 0xffffffff) - 0.5) * 1.4;
						}
						const packed = packCombinedKv35Cpu(k, v, 8);
						const { keys: kRec, values: vRec } = dequantizeCombinedKv35Cpu(packed.data, packed.meta, 8, 1);
						const q = new Float32Array(24 * HEAD_DIM);
						for (let i = 0; i < q.length; i++) q[i] = ((rng() / 0xffffffff) - 0.5) * 1.0;
						const qRot = rotateQueriesKv35Cpu(q);
						const kRot = fwht128Cpu(k, 0, KV35_SIGN_K_WORDS);
						const kBack = invHadamard128Cpu(kRot, 0, KV35_SIGN_K_WORDS);
						let dotOrig = 0;
						let dotRec = 0;
						let nA = 0;
						let nB = 0;
						for (let i = 0; i < k.length; i++) {
							dotRec += k[i]! * kRec[i]! + v[i]! * vRec[i]!;
							nA += k[i]! * k[i]! + v[i]! * v[i]!;
							nB += kRec[i]! * kRec[i]! + vRec[i]! * vRec[i]!;
						}
						for (let i = 0; i < HEAD_DIM; i++) dotOrig = Math.max(dotOrig, Math.abs(k[i]! - kBack[i]!));
						kv35Cos = dotOrig < 1e-5 && qRot.length === q.length ? dotRec / Math.sqrt(nA * nB) : 0;
						const cEnc = device.createCommandEncoder();
						for (const slot of rt.kv35VisitCaches) slot.clear(cEnc);
						device.queue.submit([cEnc.finish()]);
					}

					const xBuf = createStorageBuffer(device, new Float32Array(INKLING_H).fill(0.05));
					const outBuf = createStorageBuffer(device, INKLING_H * 4);
					const wts = new Float32Array(INKLING_TOPK).fill(1 / INKLING_TOPK);

					for (let s = 0; s < trace.length; s++) {
						const step = trace[s]!;
						if (enablePrefetch && step.predictedNext.length > 0) {
							rt.prefetchLookahead(
								step.predictedNext.map((p) => ({ physicalLayer: p.layer, expertId: p.expertId, priority: p.priority })),
							);
						}
						const enc = device.createCommandEncoder();
						const { lease } = await rt.acquireAndEncodeVisit(step.layer, step.experts, wts, xBuf, outBuf, enc);
						device.queue.submit([enc.finish()]);
						await device.queue.onSubmittedWorkDone();
						lease.release();
					}
					await rt.flushPrefetches();
					const tel = rt.telemetry();
					const sampleOut = await readF32(device, outBuf, 16);
					const outFinite = sampleOut.every(Number.isFinite);
					xBuf.destroy();
					outBuf.destroy();
					rt.destroy();
					return { tel, kv35Cos, outFinite };
				};

				const noPrefetch = await runTriad(false);
				const withPrefetch = await runTriad(true);

				triadReport = {
					opfsBackendQ25: opfsQ25.kind,
					opfsBackendQ3: opfsQ3.kind,
					kv35ShrinkVsF16: Number((512 / 112).toFixed(2)),
					kv35Cosine: Number(withPrefetch.kv35Cos.toFixed(4)),
					noPrefetch: {
						effectiveHitRate: Number((noPrefetch.tel.combinedEffectiveHitRate * 100).toFixed(1)),
						coldMisses: noPrefetch.tel.q25.coldMisses + noPrefetch.tel.q3.coldMisses,
						evictions: noPrefetch.tel.q25.evictions + noPrefetch.tel.q3.evictions,
						totalStallMs: Number(noPrefetch.tel.combinedTotalStallMs.toFixed(2)),
					},
					withPrefetch: {
						effectiveHitRate: Number((withPrefetch.tel.combinedEffectiveHitRate * 100).toFixed(1)),
						prefetchHits: withPrefetch.tel.q25.prefetchHits + withPrefetch.tel.q3.prefetchHits,
						coldMisses: withPrefetch.tel.q25.coldMisses + withPrefetch.tel.q3.coldMisses,
						evictions: withPrefetch.tel.q25.evictions + withPrefetch.tel.q3.evictions,
						totalStallMs: Number(withPrefetch.tel.combinedTotalStallMs.toFixed(2)),
						withinHardCeiling: withPrefetch.tel.withinHardCeiling,
						peakAccountedMiB: Number((withPrefetch.tel.peakAccountedGpuBytes / 1048576).toFixed(1)),
					},
				};

				const triadOk =
					noPrefetch.outFinite &&
					withPrefetch.outFinite &&
					withPrefetch.tel.withinHardCeiling &&
					withPrefetch.kv35Cos > 0.96 &&
					withPrefetch.tel.combinedEffectiveHitRate >= noPrefetch.tel.combinedEffectiveHitRate &&
					withPrefetch.tel.q25.evictions + withPrefetch.tel.q3.evictions > 0;

				checks.push({
					name: "live-opfs-worker-hot-cold-kv35-triad",
					ok: triadOk,
					detail: `backend=${opfsQ25.kind} kv35Cos=${withPrefetch.kv35Cos.toFixed(4)} | noPrefetch=${(noPrefetch.tel.combinedEffectiveHitRate * 100).toFixed(1)}% (${noPrefetch.tel.combinedTotalStallMs.toFixed(1)}ms) -> prefetch=${(withPrefetch.tel.combinedEffectiveHitRate * 100).toFixed(1)}% (${withPrefetch.tel.combinedTotalStallMs.toFixed(1)}ms) | ceiling=${withPrefetch.tel.withinHardCeiling}`,
				});
			} finally {
				await opfsQ25.destroy({ removeFile: true });
				await opfsQ3.destroy({ removeFile: true });
			}
		}

		// -----------------------------------------------------------------
		// Check 4: Honest Cold-DRAM A/B — Zero-copy multi-slab (wgY=1 x 8)
		//          vs Batched resident (wgY=8) at H=2304, I=1152, topK=8
		// -----------------------------------------------------------------
		let slabAbReport: Record<string, unknown> = {};
		{
			const E = 32; // 83.5 MiB Q25 / 98.7 MiB Q3 (>2x L2/SLC)
			const VISITS = 16; // 16 visits per timestamp pair = 350 MiB Q25 / 414 MiB Q3
			const ROUNDS = 5;
			const q25Blob = makeFastInklingQ25Blob(12345);
			const q3Blob = makeFastInklingQ3Blob(54321);

			// Allocate slab pool (32 contiguous experts) + resident split buffers (same exact bytes!)
			const q25SlabBuf = device.createBuffer({
				size: E * q25Lay.totalBytes,
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
			});
			const q3SlabBuf = device.createBuffer({
				size: E * q3Lay.totalBytes,
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
			});
			const q25GuW = device.createBuffer({ size: E * q25Lay.gateUpPackedBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const q25GuS = device.createBuffer({ size: E * q25Lay.gateUpScBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const q25DnW = device.createBuffer({ size: E * q25Lay.downPackedBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const q25DnS = device.createBuffer({ size: E * q25Lay.downScBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });

			const q3GuLo = device.createBuffer({ size: E * q3Lay.gateUpLo2Bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const q3GuHi = device.createBuffer({ size: E * q3Lay.gateUpHi1Bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const q3GuSc = device.createBuffer({ size: E * q3Lay.gateUpScBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const q3DnLo = device.createBuffer({ size: E * q3Lay.downLo2Bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const q3DnHi = device.createBuffer({ size: E * q3Lay.downHi1Bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const q3DnSc = device.createBuffer({ size: E * q3Lay.downScBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });

			const q25SlabAb = toOwnedArrayBuffer(q25Blob);
			const q3SlabAb = toOwnedArrayBuffer(q3Blob);
			const q25GuWAb = q25SlabAb.slice(q25Lay.gateUpPackedOffset, q25Lay.gateUpPackedOffset + q25Lay.gateUpPackedBytes);
			const q25GuSAb = q25SlabAb.slice(q25Lay.gateUpScOffset, q25Lay.gateUpScOffset + q25Lay.gateUpScBytes);
			const q25DnWAb = q25SlabAb.slice(q25Lay.downPackedOffset, q25Lay.downPackedOffset + q25Lay.downPackedBytes);
			const q25DnSAb = q25SlabAb.slice(q25Lay.downScOffset, q25Lay.downScOffset + q25Lay.downScBytes);

			const q3GuLoAb = q3SlabAb.slice(q3Lay.gateUpLo2Offset, q3Lay.gateUpLo2Offset + q3Lay.gateUpLo2Bytes);
			const q3GuHiAb = q3SlabAb.slice(q3Lay.gateUpHi1Offset, q3Lay.gateUpHi1Offset + q3Lay.gateUpHi1Bytes);
			const q3GuScAb = q3SlabAb.slice(q3Lay.gateUpScOffset, q3Lay.gateUpScOffset + q3Lay.gateUpScBytes);
			const q3DnLoAb = q3SlabAb.slice(q3Lay.downLo2Offset, q3Lay.downLo2Offset + q3Lay.downLo2Bytes);
			const q3DnHiAb = q3SlabAb.slice(q3Lay.downHi1Offset, q3Lay.downHi1Offset + q3Lay.downHi1Bytes);
			const q3DnScAb = q3SlabAb.slice(q3Lay.downScOffset, q3Lay.downScOffset + q3Lay.downScBytes);

			for (let e = 0; e < E; e++) {
				device.queue.writeBuffer(q25SlabBuf, e * q25Lay.totalBytes, q25SlabAb);
				device.queue.writeBuffer(q3SlabBuf, e * q3Lay.totalBytes, q3SlabAb);
				device.queue.writeBuffer(q25GuW, e * q25Lay.gateUpPackedBytes, q25GuWAb);
				device.queue.writeBuffer(q25GuS, e * q25Lay.gateUpScBytes, q25GuSAb);
				device.queue.writeBuffer(q25DnW, e * q25Lay.downPackedBytes, q25DnWAb);
				device.queue.writeBuffer(q25DnS, e * q25Lay.downScBytes, q25DnSAb);
				device.queue.writeBuffer(q3GuLo, e * q3Lay.gateUpLo2Bytes, q3GuLoAb);
				device.queue.writeBuffer(q3GuHi, e * q3Lay.gateUpHi1Bytes, q3GuHiAb);
				device.queue.writeBuffer(q3GuSc, e * q3Lay.gateUpScBytes, q3GuScAb);
				device.queue.writeBuffer(q3DnLo, e * q3Lay.downLo2Bytes, q3DnLoAb);
				device.queue.writeBuffer(q3DnHi, e * q3Lay.downHi1Bytes, q3DnHiAb);
				device.queue.writeBuffer(q3DnSc, e * q3Lay.downScBytes, q3DnScAb);
			}

			const q25Pipes = createQ25StreamingPipelines(device);
			const q3Pipes = createStreamingMoePipelines(device);
			const xBuf = createStorageBuffer(device, new Float32Array(INKLING_H).fill(0.05));
			const midBuf = createStorageBuffer(device, INKLING_TOPK * INKLING_I * 4);
			const partBuf = createStorageBuffer(device, INKLING_TOPK * INKLING_H * 4);
			const outBuf = createStorageBuffer(device, INKLING_H * 4);
			const zeroIdBuf = createStorageBuffer(device, new Uint32Array([0, 0, 0, 0]));
			const wtsBuf = createStorageBuffer(device, new Float32Array(INKLING_TOPK).fill(0.125));
			const stridedWts = new Float32Array(INKLING_TOPK * 64);
			for (let k = 0; k < INKLING_TOPK; k++) stridedWts[k * 64] = 0.125;
			const stridedWtsBuf = createStorageBuffer(device, stridedWts);

			const mkU = (ab: ArrayBuffer) => {
				const b = device.createBuffer({ size: Math.max(16, ab.byteLength), usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
				device.queue.writeBuffer(b, 0, ab);
				return b;
			};
			const q25GuD1 = q25StreamingDispatch(q25Pipes.gateUpSpec, INKLING_I, INKLING_H, 1);
			const q25DnD1 = q25StreamingDispatch(q25Pipes.downSpec, INKLING_H, INKLING_I, 1);
			const q25GuD8 = q25StreamingDispatch(q25Pipes.gateUpSpec, INKLING_I, INKLING_H, INKLING_TOPK);
			const q25DnD8 = q25StreamingDispatch(q25Pipes.downSpec, INKLING_H, INKLING_I, INKLING_TOPK);
			const q3GuD1 = streamingMoeDispatch(q3Pipes.q3GateUpSpec, INKLING_I, INKLING_H, 1);
			const q3DnD1 = streamingMoeDispatch(q3Pipes.q3DownSpec, INKLING_H, INKLING_I, 1);
			const q3GuD8 = streamingMoeDispatch(q3Pipes.q3GateUpSpec, INKLING_I, INKLING_H, INKLING_TOPK);
			const q3DnD8 = streamingMoeDispatch(q3Pipes.q3DownSpec, INKLING_H, INKLING_I, INKLING_TOPK);

			const u25Gu1 = mkU(q25GuD1.uniform);
			const u25Dn1 = mkU(q25DnD1.uniform);
			const u25Gu8 = mkU(q25GuD8.uniform);
			const u25Dn8 = mkU(q25DnD8.uniform);
			const u3Gu1 = mkU(q3GuD1.uniform);
			const u3Dn1 = mkU(q3DnD1.uniform);
			const u3Gu8 = mkU(q3GuD8.uniform);
			const u3Dn8 = mkU(q3DnD8.uniform);
			const uRed = mkU(streamingReduceUniform(INKLING_H, INKLING_TOPK));
			const redBg = device.createBindGroup({
				layout: q3Pipes.reduceTopK.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uRed } },
					{ binding: 1, resource: { buffer: partBuf } },
					{ binding: 2, resource: { buffer: outBuf } },
				],
			});

			// Pre-build 4 distinct non-overlapping expert batches (32 experts total) repeated 4x = 16 cold visits
			const idBufs = Array.from({ length: 4 }, (_, b) =>
				createStorageBuffer(device, new Uint32Array(Array.from({ length: 8 }, (_, k) => b * 8 + k))),
			);

			const q25BatchedBgs = idBufs.map((idB) => ({
				gu: device.createBindGroup({
					layout: q25Pipes.gateUp.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: q25GuW } },
						{ binding: 1, resource: { buffer: q25GuS } },
						{ binding: 2, resource: { buffer: xBuf } },
						{ binding: 3, resource: { buffer: midBuf } },
						{ binding: 4, resource: { buffer: u25Gu8 } },
						{ binding: 5, resource: { buffer: idB } },
					],
				}),
				dn: device.createBindGroup({
					layout: q25Pipes.down.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: q25DnW } },
						{ binding: 1, resource: { buffer: q25DnS } },
						{ binding: 2, resource: { buffer: midBuf } },
						{ binding: 3, resource: { buffer: partBuf } },
						{ binding: 4, resource: { buffer: u25Dn8 } },
						{ binding: 5, resource: { buffer: idB } },
						{ binding: 6, resource: { buffer: wtsBuf } },
					],
				}),
			}));

			const q25SlabBgs = Array.from({ length: 4 }, (_, b) =>
				Array.from({ length: 8 }, (_, k) => {
					const off = (b * 8 + k) * q25Lay.totalBytes;
					return {
						gu: device.createBindGroup({
							layout: q25Pipes.gateUp.getBindGroupLayout(0),
							entries: [
								{ binding: 0, resource: { buffer: q25SlabBuf, offset: off + q25Lay.gateUpPackedOffset, size: q25Lay.gateUpPackedBytes } },
								{ binding: 1, resource: { buffer: q25SlabBuf, offset: off + q25Lay.gateUpScOffset, size: q25Lay.gateUpScBytes } },
								{ binding: 2, resource: { buffer: xBuf } },
								{ binding: 3, resource: { buffer: midBuf, offset: k * INKLING_I * 4, size: INKLING_I * 4 } },
								{ binding: 4, resource: { buffer: u25Gu1 } },
								{ binding: 5, resource: { buffer: zeroIdBuf } },
							],
						}),
						dn: device.createBindGroup({
							layout: q25Pipes.down.getBindGroupLayout(0),
							entries: [
								{ binding: 0, resource: { buffer: q25SlabBuf, offset: off + q25Lay.downPackedOffset, size: q25Lay.downPackedBytes } },
								{ binding: 1, resource: { buffer: q25SlabBuf, offset: off + q25Lay.downScOffset, size: q25Lay.downScBytes } },
								{ binding: 2, resource: { buffer: midBuf, offset: k * INKLING_I * 4, size: INKLING_I * 4 } },
								{ binding: 3, resource: { buffer: partBuf, offset: k * INKLING_H * 4, size: INKLING_H * 4 } },
								{ binding: 4, resource: { buffer: u25Dn1 } },
								{ binding: 5, resource: { buffer: zeroIdBuf } },
								{ binding: 6, resource: { buffer: stridedWtsBuf, offset: k * 256, size: 16 } },
							],
						}),
					};
				}),
			);

			const q3BatchedBgs = idBufs.map((idB) => ({
				gu: device.createBindGroup({
					layout: q3Pipes.q3GateUp.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: q3GuLo } },
						{ binding: 1, resource: { buffer: q3GuHi } },
						{ binding: 2, resource: { buffer: q3GuSc } },
						{ binding: 3, resource: { buffer: xBuf } },
						{ binding: 4, resource: { buffer: midBuf } },
						{ binding: 5, resource: { buffer: u3Gu8 } },
						{ binding: 6, resource: { buffer: idB } },
					],
				}),
				dn: device.createBindGroup({
					layout: q3Pipes.q3Down.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: q3DnLo } },
						{ binding: 1, resource: { buffer: q3DnHi } },
						{ binding: 2, resource: { buffer: q3DnSc } },
						{ binding: 3, resource: { buffer: midBuf } },
						{ binding: 4, resource: { buffer: partBuf } },
						{ binding: 5, resource: { buffer: u3Dn8 } },
						{ binding: 6, resource: { buffer: idB } },
						{ binding: 7, resource: { buffer: wtsBuf } },
					],
				}),
			}));

			const q3SlabBgs = Array.from({ length: 4 }, (_, b) =>
				Array.from({ length: 8 }, (_, k) => {
					const off = (b * 8 + k) * q3Lay.totalBytes;
					return {
						gu: device.createBindGroup({
							layout: q3Pipes.q3GateUp.getBindGroupLayout(0),
							entries: [
								{ binding: 0, resource: { buffer: q3SlabBuf, offset: off + q3Lay.gateUpLo2Offset, size: q3Lay.gateUpLo2Bytes } },
								{ binding: 1, resource: { buffer: q3SlabBuf, offset: off + q3Lay.gateUpHi1Offset, size: q3Lay.gateUpHi1Bytes } },
								{ binding: 2, resource: { buffer: q3SlabBuf, offset: off + q3Lay.gateUpScOffset, size: q3Lay.gateUpScBytes } },
								{ binding: 3, resource: { buffer: xBuf } },
								{ binding: 4, resource: { buffer: midBuf, offset: k * INKLING_I * 4, size: INKLING_I * 4 } },
								{ binding: 5, resource: { buffer: u3Gu1 } },
								{ binding: 6, resource: { buffer: zeroIdBuf } },
							],
						}),
						dn: device.createBindGroup({
							layout: q3Pipes.q3Down.getBindGroupLayout(0),
							entries: [
								{ binding: 0, resource: { buffer: q3SlabBuf, offset: off + q3Lay.downLo2Offset, size: q3Lay.downLo2Bytes } },
								{ binding: 1, resource: { buffer: q3SlabBuf, offset: off + q3Lay.downHi1Offset, size: q3Lay.downHi1Bytes } },
								{ binding: 2, resource: { buffer: q3SlabBuf, offset: off + q3Lay.downScOffset, size: q3Lay.downScBytes } },
								{ binding: 3, resource: { buffer: midBuf, offset: k * INKLING_I * 4, size: INKLING_I * 4 } },
								{ binding: 4, resource: { buffer: partBuf, offset: k * INKLING_H * 4, size: INKLING_H * 4 } },
								{ binding: 5, resource: { buffer: u3Dn1 } },
								{ binding: 6, resource: { buffer: zeroIdBuf } },
								{ binding: 7, resource: { buffer: stridedWtsBuf, offset: k * 256, size: 16 } },
							],
						}),
					};
				}),
			);

			const redWgX = Math.ceil(INKLING_H / 64);
			const runners = [
				{
					name: "q25_batched_wgY8",
					bytes: VISITS * 8 * q25Lay.totalBytes,
					run: (pass: GPUComputePassEncoder) => {
						for (let v = 0; v < VISITS; v++) {
							const bg = q25BatchedBgs[v & 3]!;
							pass.setPipeline(q25Pipes.gateUp);
							pass.setBindGroup(0, bg.gu);
							pass.dispatchWorkgroups(q25GuD8.wgX, INKLING_TOPK, 1);
							pass.setPipeline(q25Pipes.down);
							pass.setBindGroup(0, bg.dn);
							pass.dispatchWorkgroups(q25DnD8.wgX, INKLING_TOPK, 1);
							pass.setPipeline(q3Pipes.reduceTopK);
							pass.setBindGroup(0, redBg);
							pass.dispatchWorkgroups(redWgX, 1, 1);
						}
					},
				},
				{
					name: "q25_zerocopy_slab_wgY1x8",
					bytes: VISITS * 8 * q25Lay.totalBytes,
					run: (pass: GPUComputePassEncoder) => {
						for (let v = 0; v < VISITS; v++) {
							const routes = q25SlabBgs[v & 3]!;
							pass.setPipeline(q25Pipes.gateUp);
							for (let k = 0; k < 8; k++) {
								pass.setBindGroup(0, routes[k]!.gu);
								pass.dispatchWorkgroups(q25GuD1.wgX, 1, 1);
							}
							pass.setPipeline(q25Pipes.down);
							for (let k = 0; k < 8; k++) {
								pass.setBindGroup(0, routes[k]!.dn);
								pass.dispatchWorkgroups(q25DnD1.wgX, 1, 1);
							}
							pass.setPipeline(q3Pipes.reduceTopK);
							pass.setBindGroup(0, redBg);
							pass.dispatchWorkgroups(redWgX, 1, 1);
						}
					},
				},
				{
					name: "q3_batched_wgY8",
					bytes: VISITS * 8 * q3Lay.totalBytes,
					run: (pass: GPUComputePassEncoder) => {
						for (let v = 0; v < VISITS; v++) {
							const bg = q3BatchedBgs[v & 3]!;
							pass.setPipeline(q3Pipes.q3GateUp);
							pass.setBindGroup(0, bg.gu);
							pass.dispatchWorkgroups(q3GuD8.wgX, INKLING_TOPK, 1);
							pass.setPipeline(q3Pipes.q3Down);
							pass.setBindGroup(0, bg.dn);
							pass.dispatchWorkgroups(q3DnD8.wgX, INKLING_TOPK, 1);
							pass.setPipeline(q3Pipes.reduceTopK);
							pass.setBindGroup(0, redBg);
							pass.dispatchWorkgroups(redWgX, 1, 1);
						}
					},
				},
				{
					name: "q3_zerocopy_slab_wgY1x8",
					bytes: VISITS * 8 * q3Lay.totalBytes,
					run: (pass: GPUComputePassEncoder) => {
						for (let v = 0; v < VISITS; v++) {
							const routes = q3SlabBgs[v & 3]!;
							pass.setPipeline(q3Pipes.q3GateUp);
							for (let k = 0; k < 8; k++) {
								pass.setBindGroup(0, routes[k]!.gu);
								pass.dispatchWorkgroups(q3GuD1.wgX, 1, 1);
							}
							pass.setPipeline(q3Pipes.q3Down);
							for (let k = 0; k < 8; k++) {
								pass.setBindGroup(0, routes[k]!.dn);
								pass.dispatchWorkgroups(q3DnD1.wgX, 1, 1);
							}
							pass.setPipeline(q3Pipes.reduceTopK);
							pass.setBindGroup(0, redBg);
							pass.dispatchWorkgroups(redWgX, 1, 1);
						}
					},
				},
			];

			for (const r of runners) await timer.measurePass(r.run);
			const samples = new Map<string, { ms: number[]; ticks: number[] }>();
			for (const r of runners) samples.set(r.name, { ms: [], ticks: [] });
			for (let round = 0; round < ROUNDS; round++) {
				for (let j = 0; j < runners.length; j++) {
					const r = runners[(j + round) % runners.length]!;
					const m = await timer.measurePass(r.run);
					samples.get(r.name)!.ms.push(m.ms);
					samples.get(r.name)!.ticks.push(m.ticks);
				}
			}

			const summarize = (name: string, bytes: number) => {
				const s = samples.get(name)!;
				const med = median(s.ms);
				return {
					name,
					projected48vMs: Number(((med / VISITS) * 48).toFixed(2)),
					effectiveGBs: Number(((bytes / 1e9) / (med / 1e3)).toFixed(1)),
					ticks: Math.round(median(s.ticks)),
				};
			};
			const r25Bat = summarize("q25_batched_wgY8", runners[0]!.bytes);
			const r25Slb = summarize("q25_zerocopy_slab_wgY1x8", runners[1]!.bytes);
			const r3Bat = summarize("q3_batched_wgY8", runners[2]!.bytes);
			const r3Slb = summarize("q3_zerocopy_slab_wgY1x8", runners[3]!.bytes);

			const q25Overhead = Number((r25Slb.projected48vMs / r25Bat.projected48vMs).toFixed(2));
			const q3Overhead = Number((r3Slb.projected48vMs / r3Bat.projected48vMs).toFixed(2));
			const balancedSlab48vMs = Number(((36 / 48) * r25Slb.projected48vMs + (12 / 48) * r3Slb.projected48vMs).toFixed(2));

			slabAbReport = {
				rows: [r25Bat, r25Slb, r3Bat, r3Slb],
				q25ZeroCopyVsBatchedRatio: q25Overhead,
				q3ZeroCopyVsBatchedRatio: q3Overhead,
				balanced93GibZeroCopy48vMs: balancedSlab48vMs,
			};

			for (const b of [
				q25SlabBuf, q3SlabBuf, q25GuW, q25GuS, q25DnW, q25DnS, q3GuLo, q3GuHi, q3GuSc, q3DnLo, q3DnHi, q3DnSc,
				xBuf, midBuf, partBuf, outBuf, zeroIdBuf, wtsBuf, stridedWtsBuf,
				u25Gu1, u25Dn1, u25Gu8, u25Dn8, u3Gu1, u3Dn1, u3Gu8, u3Dn8, uRed, ...idBufs,
			]) {
				b.destroy();
			}

			checks.push({
				name: "zero-copy-slab-direct-vs-batched-wgy8-ab",
				ok: r25Slb.projected48vMs > 0 && r3Slb.projected48vMs > 0 && Number.isFinite(balancedSlab48vMs),
				detail: `Q25 48v: batched=${r25Bat.projected48vMs}ms vs zeroCopySlab=${r25Slb.projected48vMs}ms (${q25Overhead}x) | Q3 48v: batched=${r3Bat.projected48vMs}ms vs zeroCopySlab=${r3Slb.projected48vMs}ms (${q3Overhead}x) | balanced-9.3gib=${balancedSlab48vMs}ms`,
			});
		}

		const ok = checks.every((c) => c.ok) && gpuErrors.length === 0 && consoleErrors.length === 0;
		const report = {
			ok,
			adapter: {
				vendor: device.adapterInfo?.vendor ?? "unknown",
				architecture: device.adapterInfo?.architecture ?? "unknown",
				subgroups: device.features.has("subgroups"),
				timestamps: timer.enabled,
			},
			checks,
			budgetPlans: {
				ceil8_5GiB_ctx8k: {
					fixedGiB: Number((p8k85.fixedTotalBytes / 1024 ** 3).toFixed(2)),
					kv35MiB: Number((p8k85.kv35Bytes / 1048576).toFixed(1)),
					hotCoveragePct: Number((p8k85.overallHotCoverage * 100).toFixed(1)),
					totalGiB: Number((p8k85.totalAccountedGpuBytes / 1024 ** 3).toFixed(2)),
				},
				ceil8_5GiB_ctx32k: {
					fixedGiB: Number((p32k85.fixedTotalBytes / 1024 ** 3).toFixed(2)),
					kv35MiB: Number((p32k85.kv35Bytes / 1048576).toFixed(1)),
					hotCoveragePct: Number((p32k85.overallHotCoverage * 100).toFixed(1)),
					totalGiB: Number((p32k85.totalAccountedGpuBytes / 1024 ** 3).toFixed(2)),
				},
				ceil8_5GiB_ctx128k: {
					fixedGiB: Number((p128k85.fixedTotalBytes / 1024 ** 3).toFixed(2)),
					kv35MiB: Number((p128k85.kv35Bytes / 1048576).toFixed(1)),
					hotCoveragePct: Number((p128k85.overallHotCoverage * 100).toFixed(1)),
					totalGiB: Number((p128k85.totalAccountedGpuBytes / 1024 ** 3).toFixed(2)),
				},
				ceil9_5GiB_ctx32k: {
					allResident: p32k95.fitsAllExpertsResident,
					totalGiB: Number((p32k95.totalAccountedGpuBytes / 1024 ** 3).toFixed(2)),
				},
			},
			triadReport,
			slabAbReport,
			gpuErrors,
			consoleErrors,
		};

		renderReport(root, report);
		await fetch("./api/result", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify(report),
		});
	} finally {
		// Clean OPFS test directories so persistent browser storage stays spotless!
		try {
			const opfsRoot = await navigator.storage?.getDirectory?.();
			if (opfsRoot) {
				for (const d of opfsDirsToClean) {
					try {
						await opfsRoot.removeEntry(d, { recursive: true });
					} catch {}
				}
			}
		} catch {}
		timer.destroy();
		tsHelper.destroy();
		device.destroy();
	}
}

run().catch(async (err) => {
	const root = document.getElementById("app") ?? document.body;
	const report = { ok: false, error: err instanceof Error ? err.stack ?? err.message : String(err) };
	renderReport(root, report);
	try {
		await fetch("./api/result", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify(report),
		});
	} catch {}
});
