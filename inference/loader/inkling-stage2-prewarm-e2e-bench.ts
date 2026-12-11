// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/loader/inkling-stage2-prewarm-e2e-bench.ts
//
// Live Chrome 158 WebGPU + Dedicated Worker OPFS (`FileSystemSyncAccessHandle`) verification
// for `2b.5` — End-to-End 16 GB Pre-Warmed OPFS Streaming Decode & Memory-Envelope Receipt.
//
// Strictly <= 200 MiB VRAM, zero full-checkpoint load, 0 GPU/console errors:
//   Exp 1: Real OPFS SyncAccessHandle cold-expert read latency & bandwidth at EXACT published
//          Inkling expert sizes (2.61 MiB Q25 & 3.08 MiB Q3, single + batch-4 bursts).
//   Exp 2: Paired Cold vs Manifest-Prewarmed 24-token streaming decode A/B on
//          `Stage2PerLayerSlabRuntime` + live `opfs_sync_worker` + `3.5-bit` Hadamard KV
//          (0.00e+0 bit-exact output parity, miss/stall reduction, <= 9.5 GiB ceiling, JS heap).
//   Exp 3: Published 16 GB laptop end-to-end throughput & P95/P99 burst stall projection combining
//          Exp 1 live OPFS timings + 2b.3 live Metal-3 wgY=8 timings + 8-trace real miss counts.

import { createOpfsSyncExpertStore } from "./inkling-expert-cache.ts";
import { buildExpertPrewarmManifest } from "./inkling-expert-prewarm-manifest.ts";
import {
	computeQ25ExpertSlabLayout,
	computeQ3ExpertSlabLayout,
	packQ25ExpertBlob,
	packQ3ExpertBlob,
} from "./inkling-stage2-envelope.ts";
import { Stage2PerLayerSlabRuntime } from "./inkling-stage2-perlayer-slab.ts";
import {
	buildPostPrefillPrewarmManifest,
	projectStage2EndToEndThroughput,
	summarizeLatencies,
	type LatencySummary,
	type Stage2EndToEndProjection,
} from "./inkling-stage2-prewarm-e2e.ts";
import { quantizeQ25Cpu } from "../quant/inkling-mixed-moe-quant.ts";

export interface Stage2PrewarmE2EBenchResult {
	ok: boolean;
	adapter: { vendor: string; architecture: string; subgroups: boolean; subgroupMinSize: number };
	gpuValidationErrors: number;
	exp1RealOpfsTiming: {
		pass: boolean;
		coldStoreKind: string;
		q25ExpertBytes: number;
		q3ExpertBytes: number;
		q25SingleRead: LatencySummary;
		q3SingleRead: LatencySummary;
		q25Batch4Read: LatencySummary;
		q3Batch4Read: LatencySummary;
		q25SingleMBps: number;
		q3SingleMBps: number;
		q25Batch4MBps: number;
		q3Batch4MBps: number;
		checksumMismatches: number;
	};
	exp2ColdVsPrewarmedAB: {
		pass: boolean;
		tokens: number;
		visitsPerToken: number;
		totalPicks: number;
		slotsPerLayer: number;
		expertsPerLayer: number;
		coldMisses: number;
		prewarmedMisses: number;
		missReductionFactor: number;
		coldEffectiveHitPct: number;
		prewarmedEffectiveHitPct: number;
		coldOpfsReads: number;
		prewarmedDecodeOpfsReads: number;
		preloadTimeMs: number;
		preloadedExperts: number;
		coldTokenStall: LatencySummary;
		prewarmedTokenStall: LatencySummary;
		coldTotalDecodeMs: number;
		prewarmedTotalDecodeMs: number;
		maxAbsParityColdVsPrewarmed: number;
		withinHardCeiling: boolean;
		singleSlabPerLayerInvariant: boolean;
		zeroPeakOverhead: boolean;
		totalAccountedGpuBytes: number;
		peakAccountedGpuBytes: number;
		kv35Bytes: number;
		jsHeapUsedMiB: number | null;
		postPrefillManifestValid: boolean;
	};
	exp3Published16GbProjections: Stage2EndToEndProjection[];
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
	const exp = ((x >>> 23) & 0xff) - 127 + 15;
	const mant = x & 0x7fffff;
	if (exp <= 0) return sign;
	if (exp >= 31) return sign | 0x7c00;
	return sign | (exp << 10) | ((mant + 0x1000) >>> 13);
}

function f16BitsToF32(h: number): number {
	const sign = h & 0x8000 ? -1 : 1;
	const exp = (h >>> 10) & 0x1f;
	const mant = h & 0x3ff;
	if (exp === 0) return sign * Math.pow(2, -14) * (mant / 1024);
	if (exp === 31) return mant === 0 ? sign * Infinity : NaN;
	return sign * Math.pow(2, exp - 15) * (1 + mant / 1024);
}

function quantizeQ3Planar(w: Float32Array, rows: number, cols: number): { lo2: Uint32Array; hi1: Uint32Array; scales: Uint32Array } {
	const lo2PerRow = cols / 16;
	const hi1PerRow = cols / 32;
	const scWordsPerRow = cols / 128;
	const lo2 = new Uint32Array(rows * lo2PerRow);
	const hi1 = new Uint32Array(rows * hi1PerRow);
	const scales = new Uint32Array(rows * scWordsPerRow);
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
				const col = g * 64 + k;
				const loWordIdx = r * lo2PerRow + (col >> 4);
				const loInWord = col & 15;
				lo2[loWordIdx]! |= (q & 3) << ((loInWord & 3) * 8 + (loInWord >> 2) * 2);
				const hiWordIdx = r * hi1PerRow + (col >> 5);
				const hiInWord = col & 31;
				hi1[hiWordIdx]! |= ((q >> 2) & 1) << ((hiInWord & 3) * 8 + (hiInWord >> 2));
			}
		}
	}
	return { lo2, hi1, scales };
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

function sampleSkewedTopK(rng: () => number, experts: number, topK: number, hotCount: number): number[] {
	// 88% weight on hot experts [0..hotCount-1], 12% weight on cold tail [hotCount..experts-1]
	const chosen = new Set<number>();
	while (chosen.size < topK) {
		const pickHot = rng() < 0.88;
		const id = pickHot
			? Math.floor(Math.pow(rng(), 1.6) * hotCount)
			: hotCount + Math.floor(rng() * (experts - hotCount));
		chosen.add(Math.min(experts - 1, Math.max(0, id)));
	}
	return Array.from(chosen);
}

export async function runStage2PrewarmE2EBench(onLog?: (msg: string) => void): Promise<Stage2PrewarmE2EBenchResult> {
	const t0 = performance.now();
	const log = (m: string) => onLog?.(m);

	if (!navigator.gpu) throw new Error("WebGPU unavailable");
	const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
	if (!adapter) throw new Error("No WebGPU adapter available");
	const reqFeatures: GPUFeatureName[] = [];
	if (adapter.features.has("subgroups")) reqFeatures.push("subgroups");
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
	log(`Adapter: ${aInfo?.vendor ?? "unknown"} / ${aInfo?.architecture ?? "unknown"} | sg=${device.features.has("subgroups")}`);

	try {
		// ---------------------------------------------------------------- Exp 1: Real OPFS Read Timing at Exact Inkling Expert Sizes (2.61 MiB Q25 & 3.08 MiB Q3)
		log("Exp 1: Measuring real OPFS SyncAccessHandle cold-expert read latency (2.61 MiB Q25 & 3.08 MiB Q3)...");
		const fullQ25Layout = computeQ25ExpertSlabLayout(2304, 1152);
		const fullQ3Layout = computeQ3ExpertSlabLayout(2304, 1152);
		const q25Count = 32; // 83.5 MiB real OPFS file
		const q3Count = 16; // 49.4 MiB real OPFS file
		const tag = Date.now();

		const realOpfsQ25 = await createOpfsSyncExpertStore({
			fileName: `s2_e2e_real_q25_${tag}.bin`,
			totalBytes: q25Count * fullQ25Layout.totalBytes,
			expertCount: q25Count,
		});
		const realOpfsQ3 = await createOpfsSyncExpertStore({
			fileName: `s2_e2e_real_q3_${tag}.bin`,
			totalBytes: q3Count * fullQ3Layout.totalBytes,
			expertCount: q3Count,
		});

		let checksumMismatches = 0;
		const q25SingleSamples: number[] = [];
		const q3SingleSamples: number[] = [];
		const q25Batch4Samples: number[] = [];
		const q3Batch4Samples: number[] = [];

		try {
			const q25Scratch = new Uint8Array(fullQ25Layout.totalBytes);
			for (let i = 0; i < q25Count; i++) {
				const mark = (i * 17 + 3) & 0xff;
				q25Scratch[0] = mark;
				q25Scratch[q25Scratch.length - 1] = mark ^ 0x5a;
				await realOpfsQ25.writeExpert(i * fullQ25Layout.totalBytes, q25Scratch);
			}
			await realOpfsQ25.flush();

			const q3Scratch = new Uint8Array(fullQ3Layout.totalBytes);
			for (let i = 0; i < q3Count; i++) {
				const mark = (i * 23 + 7) & 0xff;
				q3Scratch[0] = mark;
				q3Scratch[q3Scratch.length - 1] = mark ^ 0xa5;
				await realOpfsQ3.writeExpert(i * fullQ3Layout.totalBytes, q3Scratch);
			}
			await realOpfsQ3.flush();

			// Single-expert pseudo-random reads (skip warmup read 0)
			for (let step = 0; step < 33; step++) {
				const idx = (step * 11 + 5) % q25Count;
				const mark = (idx * 17 + 3) & 0xff;
				const s0 = performance.now();
				const got = await realOpfsQ25.readExpert(idx * fullQ25Layout.totalBytes, fullQ25Layout.totalBytes);
				const dt = performance.now() - s0;
				if (got[0] !== mark || got[got.length - 1] !== (mark ^ 0x5a)) checksumMismatches++;
				if (step > 0) q25SingleSamples.push(dt);
			}
			for (let step = 0; step < 17; step++) {
				const idx = (step * 7 + 3) % q3Count;
				const mark = (idx * 23 + 7) & 0xff;
				const s0 = performance.now();
				const got = await realOpfsQ3.readExpert(idx * fullQ3Layout.totalBytes, fullQ3Layout.totalBytes);
				const dt = performance.now() - s0;
				if (got[0] !== mark || got[got.length - 1] !== (mark ^ 0xa5)) checksumMismatches++;
				if (step > 0) q3SingleSamples.push(dt);
			}

			// Batch-4 reads (simulating 10.4-12.3 MiB cold burst)
			for (let b = 0; b < 8; b++) {
				const reqs = [0, 1, 2, 3].map((k) => {
					const idx = (b * 4 + k * 5) % q25Count;
					return { key: String(idx), offset: idx * fullQ25Layout.totalBytes, byteLength: fullQ25Layout.totalBytes };
				});
				const s0 = performance.now();
				const res = await realOpfsQ25.readExpertsBatch(reqs);
				q25Batch4Samples.push(performance.now() - s0);
				if (res.size !== 4) checksumMismatches++;
			}
			for (let b = 0; b < 6; b++) {
				const reqs = [0, 1, 2, 3].map((k) => {
					const idx = (b * 3 + k * 5) % q3Count;
					return { key: String(idx), offset: idx * fullQ3Layout.totalBytes, byteLength: fullQ3Layout.totalBytes };
				});
				const s0 = performance.now();
				const res = await realOpfsQ3.readExpertsBatch(reqs);
				q3Batch4Samples.push(performance.now() - s0);
				if (res.size !== 4) checksumMismatches++;
			}
		} finally {
			await realOpfsQ25.destroy({ removeFile: true });
			await realOpfsQ3.destroy({ removeFile: true });
		}

		const q25SingleRead = summarizeLatencies(q25SingleSamples);
		const q3SingleRead = summarizeLatencies(q3SingleSamples);
		const q25Batch4Read = summarizeLatencies(q25Batch4Samples);
		const q3Batch4Read = summarizeLatencies(q3Batch4Samples);
		const q25MiB = fullQ25Layout.totalBytes / (1024 * 1024);
		const q3MiB = fullQ3Layout.totalBytes / (1024 * 1024);
		const q25SingleMBps = q25SingleRead.meanMs > 0 ? (q25MiB / q25SingleRead.meanMs) * 1000 : 0;
		const q3SingleMBps = q3SingleRead.meanMs > 0 ? (q3MiB / q3SingleRead.meanMs) * 1000 : 0;
		const q25Batch4MBps = q25Batch4Read.meanMs > 0 ? ((4 * q25MiB) / q25Batch4Read.meanMs) * 1000 : 0;
		const q3Batch4MBps = q3Batch4Read.meanMs > 0 ? ((4 * q3MiB) / q3Batch4Read.meanMs) * 1000 : 0;
		const exp1Pass =
			realOpfsQ25.kind === "opfs_sync_worker" &&
			checksumMismatches === 0 &&
			q25SingleRead.meanMs > 0 &&
			q3SingleRead.meanMs > 0;
		log(
			`Exp 1 ${exp1Pass ? "PASS" : "FAIL"}: Q25 (2.61 MiB) mean=${q25SingleRead.meanMs.toFixed(2)}ms p95=${q25SingleRead.p95Ms.toFixed(2)}ms (${q25SingleMBps.toFixed(0)} MiB/s) | Q3 (3.08 MiB) mean=${q3SingleRead.meanMs.toFixed(2)}ms p95=${q3SingleRead.p95Ms.toFixed(2)}ms (${q3SingleMBps.toFixed(0)} MiB/s) | batch4 Q25=${q25Batch4Read.meanMs.toFixed(2)}ms (${q25Batch4MBps.toFixed(0)} MiB/s)`,
		);

		// ---------------------------------------------------------------- Exp 2: Paired Cold vs Manifest-Prewarmed Streaming Decode A/B
		log("Exp 2: Paired Cold vs Manifest-Prewarmed 24-token streaming decode A/B on live OPFS + KV35...");
		const H = 128;
		const I = 128;
		const E = 16;
		const topK = 8;
		const slotsPerLayer = 10;
		const layerFormats = ["q3", "q25", "q25", "q3"] as const;
		const numLayers = layerFormats.length;
		const rng = mulberry32(20260512);
		const randF32 = (n: number, scale = 0.22) => {
			const arr = new Float32Array(n);
			for (let i = 0; i < n; i++) arr[i] = (rng() * 2 - 1) * scale;
			return arr;
		};

		const q25L = computeQ25ExpertSlabLayout(H, I);
		const q3L = computeQ3ExpertSlabLayout(H, I);
		const opfsQ25 = await createOpfsSyncExpertStore({
			fileName: `s2_e2e_ab_q25_${tag}.bin`,
			totalBytes: 2 * E * q25L.totalBytes,
			expertCount: 2 * E,
		});
		const opfsQ3 = await createOpfsSyncExpertStore({
			fileName: `s2_e2e_ab_q3_${tag}.bin`,
			totalBytes: 2 * E * q3L.totalBytes,
			expertCount: 2 * E,
		});

		let exp2Summary: Stage2PrewarmE2EBenchResult["exp2ColdVsPrewarmedAB"];
		try {
			// Populate 2 Q25 + 2 Q3 layers in real OPFS
			for (let e = 0; e < E; e++) {
				const w13 = randF32(2 * I * H, 0.2);
				const w2 = randF32(H * I, 0.2);
				const q25Blob = packQ25ExpertBlob(q25L, quantizeQ25Cpu(w13, 1, 2 * I, H), quantizeQ25Cpu(w2, 1, H, I));
				const q3Blob = packQ3ExpertBlob(q3L, quantizeQ3Planar(w13, 2 * I, H), quantizeQ3Planar(w2, H, I));
				for (let tl = 0; tl < 2; tl++) {
					await opfsQ25.writeExpert((tl * E + e) * q25L.totalBytes, q25Blob);
					await opfsQ3.writeExpert((tl * E + e) * q3L.totalBytes, q3Blob);
				}
			}
			await opfsQ25.flush();
			await opfsQ3.flush();

			// Build training trace (16 tokens: 4 prefill + 12 decode) -> ExpertPrewarmManifest
			const trainPositions = 16;
			const trainBytes = new Uint8Array(trainPositions * numLayers * topK);
			for (let p = 0; p < trainPositions; p++) {
				for (let l = 0; l < numLayers; l++) {
					const ids = sampleSkewedTopK(rng, E, topK, slotsPerLayer);
					for (let r = 0; r < topK; r++) trainBytes[(p * numLayers + l) * topK + r] = ids[r]!;
				}
			}
			const visitToLayer = [0, 1, 2, 3];
			const manifest = buildExpertPrewarmManifest(
				[{ expertIds: trainBytes, positions: trainPositions, visitToLayer, topK }],
				{ experts: E, layers: numLayers },
			);
			const postPrefillManifest = buildPostPrefillPrewarmManifest(
				[{ expertIds: trainBytes, positions: trainPositions, visitToLayer, topK, firstGeneratedPosition: 4 }],
				{ experts: E, layers: numLayers },
			);
			const postPrefillManifestValid =
				postPrefillManifest.totalPicks === 12 * numLayers * topK && postPrefillManifest.ranked.length === numLayers;

			// Build held-out 24-token evaluation stream
			const evalTokens = 24;
			const evalRoutes: number[][][] = [];
			const evalGates: Float32Array[][] = [];
			for (let t = 0; t < evalTokens; t++) {
				const tokRoutes: number[][] = [];
				const tokGates: Float32Array[] = [];
				for (let l = 0; l < numLayers; l++) {
					tokRoutes.push(sampleSkewedTopK(rng, E, topK, slotsPerLayer));
					const g = new Float32Array(topK);
					let sum = 0;
					for (let r = 0; r < topK; r++) {
						g[r] = 0.05 + rng() * 0.25;
						sum += g[r]!;
					}
					for (let r = 0; r < topK; r++) g[r]! /= sum;
					tokGates.push(g);
				}
				evalRoutes.push(tokRoutes);
				evalGates.push(tokGates);
			}

			const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
			const xBuf = device.createBuffer({ size: Math.max(256, H * 4), usage: S });
			device.queue.writeBuffer(xBuf, 0, toOwnedAB(randF32(H, 0.7)));
			const outBufs = Array.from({ length: numLayers }, () =>
				device.createBuffer({ size: Math.max(256, H * 4), usage: S }),
			);

			const runArm = async (doPrewarm: boolean) => {
				const rt = new Stage2PerLayerSlabRuntime(device, {
					hiddenSize: H,
					intermediateSize: I,
					topK,
					numExpertsPerLayer: E,
					layerFormats,
					q25SlotsPerLayer: slotsPerLayer,
					q3SlotsPerLayer: slotsPerLayer,
					q25ColdStore: opfsQ25,
					q3ColdStore: opfsQ3,
					visitsPerSubmit: numLayers,
					fixedDenseBytes: 2 * 1024 * 1024,
					maxTotalGpuBytes: 64 * 1024 * 1024,
					policy: "lru",
					kv35: { numAttentionHeads: 16, numKvHeads: 8, visitPositions: [2048, 512, 512, 2048] },
				});
				try {
					let preloadTimeMs = 0;
					let preloadedExperts = 0;
					if (doPrewarm) {
						const p0 = performance.now();
						preloadedExperts = await rt.preloadFromManifest(manifest);
						preloadTimeMs = performance.now() - p0;
					}
					const readsBeforeDecode = opfsQ25.stats().readOps + opfsQ3.stats().readOps;
					const tokenStallMs: number[] = [];
					const tokenOutputs: Float32Array[] = [];
					let decodeMisses = 0;
					let decodeHits = 0;

					const d0 = performance.now();
					for (let t = 0; t < evalTokens; t++) {
						const enc = device.createCommandEncoder();
						let tokStall = 0;
						for (let l = 0; l < numLayers; l++) {
							const { stats } = await rt.acquireAndEncodeVisit(
								enc,
								l,
								evalRoutes[t]![l]!,
								evalGates[t]![l]!,
								xBuf,
								outBufs[l]!,
							);
							tokStall += stats.acquireStallMs;
							decodeMisses += stats.coldMisses;
							decodeHits += stats.gpuHits + stats.prefetchHits;
						}
						device.queue.submit([enc.finish()]);
						tokenOutputs.push(await readF32Buffer(device, outBufs[numLayers - 1]!, H));
						rt.releasePendingLeases();
						tokenStallMs.push(tokStall);
					}
					const totalDecodeMs = performance.now() - d0;
					const decodeOpfsReads = opfsQ25.stats().readOps + opfsQ3.stats().readOps - readsBeforeDecode;
					const tel = rt.telemetry();
					return {
						preloadTimeMs,
						preloadedExperts,
						decodeMisses,
						decodeHits,
						decodeOpfsReads,
						tokenStall: summarizeLatencies(tokenStallMs),
						totalDecodeMs,
						tokenOutputs,
						tel,
					};
				} finally {
					rt.destroy();
				}
			};

			// Warm the shared device and OPFS backing before the fixed-order pair. Each arm still uses fresh slabs.
			await runArm(false);
			const coldArm = await runArm(false);
			const prewarmArm = await runArm(true);

			xBuf.destroy();
			for (const b of outBufs) b.destroy();

			let maxParity = 0;
			for (let t = 0; t < evalTokens; t++) {
				maxParity = Math.max(maxParity, maxAbsDiff(coldArm.tokenOutputs[t]!, prewarmArm.tokenOutputs[t]!));
			}

			const perfMem = (performance as Performance & { memory?: { usedJSHeapSize?: number } }).memory;
			const jsHeapUsedMiB = perfMem?.usedJSHeapSize ? Number((perfMem.usedJSHeapSize / (1024 * 1024)).toFixed(2)) : null;

			const totalPicks = evalTokens * numLayers * topK;
			const missReductionFactor =
				prewarmArm.decodeMisses > 0 ? coldArm.decodeMisses / prewarmArm.decodeMisses : coldArm.decodeMisses;
			const exp2Pass =
				maxParity === 0 &&
				prewarmArm.decodeMisses < coldArm.decodeMisses &&
				prewarmArm.decodeOpfsReads < coldArm.decodeOpfsReads &&
				prewarmArm.tel.withinHardCeiling &&
				prewarmArm.tel.singleSlabPerLayerInvariant &&
				prewarmArm.tel.peakAccountedGpuBytes === prewarmArm.tel.totalAccountedGpuBytes &&
				prewarmArm.tel.kv35Allocated &&
				postPrefillManifestValid;

			exp2Summary = {
				pass: exp2Pass,
				tokens: evalTokens,
				visitsPerToken: numLayers,
				totalPicks,
				slotsPerLayer,
				expertsPerLayer: E,
				coldMisses: coldArm.decodeMisses,
				prewarmedMisses: prewarmArm.decodeMisses,
				missReductionFactor,
				coldEffectiveHitPct: ((totalPicks - coldArm.decodeMisses) / totalPicks) * 100,
				prewarmedEffectiveHitPct: ((totalPicks - prewarmArm.decodeMisses) / totalPicks) * 100,
				coldOpfsReads: coldArm.decodeOpfsReads,
				prewarmedDecodeOpfsReads: prewarmArm.decodeOpfsReads,
				preloadTimeMs: prewarmArm.preloadTimeMs,
				preloadedExperts: prewarmArm.preloadedExperts,
				coldTokenStall: coldArm.tokenStall,
				prewarmedTokenStall: prewarmArm.tokenStall,
				coldTotalDecodeMs: coldArm.totalDecodeMs,
				prewarmedTotalDecodeMs: prewarmArm.totalDecodeMs,
				maxAbsParityColdVsPrewarmed: maxParity,
				withinHardCeiling: prewarmArm.tel.withinHardCeiling,
				singleSlabPerLayerInvariant: prewarmArm.tel.singleSlabPerLayerInvariant,
				zeroPeakOverhead: prewarmArm.tel.peakAccountedGpuBytes === prewarmArm.tel.totalAccountedGpuBytes,
				totalAccountedGpuBytes: prewarmArm.tel.totalAccountedGpuBytes,
				peakAccountedGpuBytes: prewarmArm.tel.peakAccountedGpuBytes,
				kv35Bytes: prewarmArm.tel.kv35Bytes,
				jsHeapUsedMiB,
				postPrefillManifestValid,
			};
			log(
				`Exp 2 ${exp2Pass ? "PASS" : "FAIL"}: misses ${coldArm.decodeMisses} -> ${prewarmArm.decodeMisses} (${missReductionFactor.toFixed(2)}x), hit ${exp2Summary.coldEffectiveHitPct.toFixed(1)}% -> ${exp2Summary.prewarmedEffectiveHitPct.toFixed(1)}%, stall mean ${coldArm.tokenStall.meanMs.toFixed(2)} -> ${prewarmArm.tokenStall.meanMs.toFixed(2)}ms, parity=${maxParity.toExponential(2)}`,
			);
		} finally {
			await opfsQ25.destroy({ removeFile: true });
			await opfsQ3.destroy({ removeFile: true });
		}

		// ---------------------------------------------------------------- Exp 3: Published 16 GB Envelope Projections (Real OPFS + Real Metal-3 wgY=8 + 8-Trace Miss Counts)
		// Combines:
		//   - Live Exp 1 OPFS SyncAccessHandle read ms (2.61 MiB Q25 & 3.08 MiB Q3)
		//   - Measured in-engine compute: the fully resident InklingRealEngine with balanced-9.3gib experts and Q4 dense
		//     decodes at 20.59 ms/token on the full fcd43a4 checkpoint (#1448, docs/benchmarks/2.4d-*). This is a resident-engine
		//     reference, not a 32K slab/KV measurement.
		//   - Real 8-trace art_102f66bada miss counts (2b.3) + lark #1373 P95/P99 burst demand
		const currentNonExpertMs = 11.1; // Current real-engine Q4 dense + SDPA + LM head + glue (#1313/#1402)
		const expertComputeMs = 20.59 - currentNonExpertMs; // residual allocated to experts for the projection, not isolated expert timing
		const exp3Published16GbProjections: Stage2EndToEndProjection[] = [
			projectStage2EndToEndThroughput({
				label: "8.5 GiB @ 32K — Cold Reset (Uniform 111/112)",
				ceilingGiB: 8.5,
				contextTokens: 32768,
				mode: "cold_reset",
				steadyMissesPerToken: 4.78,
				wholeRunMissesPerToken: 12.18,
				p95ColdMiBPerToken: 34.17,
				p99ColdMiBPerToken: 52.92,
				expertComputeMsPerToken: expertComputeMs,
				nonExpertComputeMsPerToken: currentNonExpertMs,
				opfsQ25ReadMs: q25SingleRead.meanMs,
				opfsQ3ReadMs: q3SingleRead.meanMs,
				prewarmExpertCount: 0,
			}),
			projectStage2EndToEndThroughput({
				label: "8.5 GiB @ 32K — Uniform Pre-Warm (111/112)",
				ceilingGiB: 8.5,
				contextTokens: 32768,
				mode: "uniform_prewarm",
				steadyMissesPerToken: 2.32,
				wholeRunMissesPerToken: 2.71,
				p95ColdMiBPerToken: 17.5,
				p99ColdMiBPerToken: 28.0,
				expertComputeMsPerToken: expertComputeMs,
				nonExpertComputeMsPerToken: currentNonExpertMs,
				opfsQ25ReadMs: q25SingleRead.meanMs,
				opfsQ3ReadMs: q3SingleRead.meanMs,
				prewarmExpertCount: 16 * 111 + 8 * 112,
			}),
			projectStage2EndToEndThroughput({
				label: "8.5 GiB @ 32K — Demand-Sized Pre-Warm (#1372)",
				ceilingGiB: 8.5,
				contextTokens: 32768,
				mode: "demand_prewarm",
				steadyMissesPerToken: 1.95,
				wholeRunMissesPerToken: 2.30,
				p95ColdMiBPerToken: 14.8,
				p99ColdMiBPerToken: 24.0,
				expertComputeMsPerToken: expertComputeMs,
				nonExpertComputeMsPerToken: currentNonExpertMs,
				opfsQ25ReadMs: q25SingleRead.meanMs,
				opfsQ3ReadMs: q3SingleRead.meanMs,
				prewarmExpertCount: 16 * 111 + 8 * 112,
			}),
			projectStage2EndToEndThroughput({
				label: "9.5 GiB @ 32K — Pre-Warmed (127/126, 99.99% hit)",
				ceilingGiB: 9.5,
				contextTokens: 32768,
				mode: "uniform_prewarm",
				steadyMissesPerToken: 0.05,
				wholeRunMissesPerToken: 0.05,
				p95ColdMiBPerToken: 0.0,
				p99ColdMiBPerToken: 2.61,
				expertComputeMsPerToken: expertComputeMs,
				nonExpertComputeMsPerToken: currentNonExpertMs,
				opfsQ25ReadMs: q25SingleRead.meanMs,
				opfsQ3ReadMs: q3SingleRead.meanMs,
				prewarmExpertCount: 16 * 127 + 8 * 126,
			}),
		];

		for (const pr of exp3Published16GbProjections) {
			log(
				`Proj [${pr.label}]: OPFS steady=${pr.steadyOpfsStallMs.toFixed(2)}ms / whole=${pr.wholeRunOpfsStallMs.toFixed(2)}ms | total steady=${pr.steadyTotalMsPerToken.toFixed(2)}ms (${pr.steadyTokPerSec.toFixed(1)} tok/s) | whole=${pr.wholeRunTokPerSec.toFixed(1)} tok/s | preload=${(pr.estimatedPrewarmLoadMs / 1000).toFixed(2)}s`,
			);
		}

		const ok = exp1Pass && exp2Summary.pass && gpuValidationErrors === 0;
		return {
			ok,
			adapter: {
				vendor: aInfo?.vendor ?? "unknown",
				architecture: aInfo?.architecture ?? "unknown",
				subgroups: device.features.has("subgroups"),
				subgroupMinSize: aInfo?.subgroupMinSize ?? 4,
			},
			gpuValidationErrors,
			exp1RealOpfsTiming: {
				pass: exp1Pass,
				coldStoreKind: realOpfsQ25.kind,
				q25ExpertBytes: fullQ25Layout.totalBytes,
				q3ExpertBytes: fullQ3Layout.totalBytes,
				q25SingleRead,
				q3SingleRead,
				q25Batch4Read,
				q3Batch4Read,
				q25SingleMBps,
				q3SingleMBps,
				q25Batch4MBps,
				q3Batch4MBps,
				checksumMismatches,
			},
			exp2ColdVsPrewarmedAB: exp2Summary,
			exp3Published16GbProjections,
			elapsedMs: Math.round(performance.now() - t0),
		};
	} finally {
		device.destroy();
	}
}
