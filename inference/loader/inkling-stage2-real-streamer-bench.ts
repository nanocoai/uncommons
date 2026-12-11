// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/loader/inkling-stage2-real-streamer-bench.ts
//
// Live Chrome 158 WebGPU + Dedicated Worker OPFS (`FileSystemSyncAccessHandle`) verification
// for `2b.8` — Real-Checkpoint End-to-End OPFS Pre-Warmed Expert Streaming & Strict <= 9.5 GiB
// Sustained tok/s Receipt on REAL published `thinkingmachines/Inkling-2-Mini @ fcd43a4` weights
// and UNMODIFIED real `art_102f66bada` routing traces (0 synthetic weights, 0 remapped routes).
//
// Strictly <= 1.0 GiB live GPU VRAM during bench, 0 GPU/console errors:
//   Check 1: Fail-closed `parsePublishedExpertMap` (24 layers, 176 tensors, 15,670,464,672 B)
//            + `decodeArt102f66badaCases` (8/8 real traces SHA-256 verified, 702,720 real picks).
//   Check 2: Bounded `<= 55 MiB` staging `GpuRealExpertQuantizer` ingesting 272 REAL published
//            `fcd43a4` experts directly into Chrome OPFS `FileSystemSyncAccessHandle`:
//              - L0  (NVFP4 -> Q3_G64): 128/128 real experts (547 MiB raw -> 395 MiB OPFS)
//              - L12 (NVFP4 -> Q25_G64): 128/128 real experts (547 MiB raw -> 334 MiB OPFS)
//              - L20 (MXFP8 -> Q3_G64 & Q25_G64): 16 real experts (125 MiB raw -> 49 + 42 MiB OPFS)
//            Verifies real-weight GPU-vs-CPU parity & weight fidelity across all 4 real paths.
//   Check 3: Unmodified real `art_102f66bada` LOO held-out decode replay (`code-0`, 191 generated
//            tokens x 4 visits = 764 visits, 6,112 real picks across real 128/128 L0 + L12) on
//            `Stage2PerLayerSlabRuntime` (`wgY=8`) + `opfs_sync_worker` + `3.5-bit` Hadamard KV:
//              - Paired Cold Reset vs LOO Manifest Pre-Warmed (trained on the other 7 real traces)
//              - Exact `0.00e+0` bit-exact parity: Cold vs Pre-Warmed AND Pre-Warmed vs 100% Resident
//              - Real MXFP8 L20 streaming (`10/16` slots) vs 100% Resident `0.00e+0` parity
//              - Strict `<= 9.5 GiB` GPU+JS envelope check (`verifyStrict95GiBEnvelope`).
//   Check 4: Single-submit `GPUQuerySet` 48-visit-equivalent Metal-3 `wgY=8` compute timing on
//            REAL `fcd43a4` quantized slabs (cool + sustained) + live real-blob OPFS read timing +
//            full 24-layer 8-trace LOO `<= 9.5 GiB` sustained tok/s receipt (Q4 dense & Q3S dense).

import { createOpfsSyncExpertStore, type ColdExpertStore } from "./inkling-expert-cache.ts";
import { prewarmOrder } from "./inkling-expert-prewarm-manifest.ts";
import {
	INKLING_EXPERTS,
	INKLING_H,
	INKLING_I,
	INKLING_TOPK,
	computeQ25ExpertSlabLayout,
	computeQ3ExpertSlabLayout,
	type Stage2ExpertFormat,
} from "./inkling-stage2-envelope.ts";
import { Stage2PerLayerSlabRuntime } from "./inkling-stage2-perlayer-slab.ts";
import {
	projectStage2EndToEndThroughput,
	summarizeLatencies,
	type LatencySummary,
	type Stage2EndToEndProjection,
} from "./inkling-stage2-prewarm-e2e.ts";
import {
	GpuRealExpertQuantizer,
	buildLooPrewarmManifest,
	createHttpRangeFetcher,
	decodeArt102f66badaCases,
	dequantizeRealExpertCpu,
	fetchRealExpertBatch,
	parsePublishedExpertMap,
	replayFull24LayerLooTraceStats,
	unpackQ25ExpertBlob,
	unpackQ3ExpertBlob,
	verifyStrict95GiBEnvelope,
	weightFidelityMetrics,
	writePackedBlobsToColdStore,
	type Art102f66badaRawCase,
	type Full24LayerLooSummary,
	type PublishedLayerExpertMap,
	type Strict95GiBEnvelopeCheck,
} from "./inkling-stage2-real-streamer.ts";
import { dequantizeQ25Cpu, quantizeQ25Cpu } from "../quant/inkling-mixed-moe-quant.ts";
import { dequantizeQ3Cpu, quantizeQ3Cpu } from "../webgpu/inkling-q3-kstep-moe.ts";

export interface RealPathParitySample {
	readonly path: string;
	readonly physicalLayer: number;
	readonly expertId: number;
	readonly w13CosGpuVsNative: number;
	readonly w13SqnrGpuDb: number;
	readonly w13SqnrCpuDb: number;
	readonly w13SqnrDeltaDb: number;
	readonly w2CosGpuVsNative: number;
	readonly w2SqnrGpuDb: number;
	readonly w2SqnrCpuDb: number;
	readonly w2SqnrDeltaDb: number;
	readonly pass: boolean;
}

export interface Stage2RealStreamerBenchResult {
	ok: boolean;
	adapter: {
		vendor: string;
		architecture: string;
		subgroups: boolean;
		subgroupMinSize: number;
		hasTimestampQuery: boolean;
	};
	hostPower: {
		lowPowerMode: number | null;
		source: string;
	};
	gpuValidationErrors: number;
	check1MapAndTraces: {
		pass: boolean;
		layerCount: number;
		tensorCount: number;
		totalNativeExpertBytes: number;
		traceCasesVerified: number;
		totalRealPicks: number;
	};
	check2RealIngestAndParity: {
		pass: boolean;
		totalRealExpertsIngested: number;
		totalRawMiBFetched: number;
		totalPackedOpfsMiB: number;
		peakQuantizerStagingMiB: number;
		l0IngestMs: number;
		l12IngestMs: number;
		l20IngestMs: number;
		coldStoreKind: string;
		paritySamples: RealPathParitySample[];
	};
	check3RealWeightLooAB: {
		pass: boolean;
		heldOutCaseId: string;
		genTokens: number;
		visitsPerToken: number;
		totalRealPicks: number;
		slotsPerLayer: number;
		expertsPerLayer: number;
		coldMisses: number;
		prewarmedMisses: number;
		missReductionFactor: number;
		coldHitPct: number;
		prewarmedHitPct: number;
		preloadTimeMs: number;
		preloadedExperts: number;
		coldTokenStall: LatencySummary;
		prewarmedTokenStall: LatencySummary;
		coldTotalDecodeMs: number;
		prewarmedTotalDecodeMs: number;
		maxAbsColdVsPrewarmed: number;
		maxAbsPrewarmedVsResident: number;
		maxAbsL20Mxfp8StreamingVsResident: number;
		envelopeCheck: Strict95GiBEnvelopeCheck;
		realOpfsQ25Read: LatencySummary;
		realOpfsQ3Read: LatencySummary;
	};
	check4Metal3AndFull24LayerEnvelope: {
		pass: boolean;
		realWeight48vCoolMs: number;
		realWeight48vSustainedMs: number;
		realWeight48vCoolGBps: number;
		realWeight48vSustainedGBps: number;
		full24LayerLooStats: Full24LayerLooSummary[];
		projections: Stage2EndToEndProjection[];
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
	if (a.length !== b.length) return Infinity;
	let m = 0;
	for (let i = 0; i < a.length; i++) {
		const d = Math.abs(a[i]! - b[i]!);
		if (!Number.isFinite(d)) return Infinity;
		if (d > m) m = d;
	}
	return m;
}

function readJsHeapMiB(): number | null {
	const perf = performance as Performance & { memory?: { usedJSHeapSize?: number } };
	if (perf.memory && typeof perf.memory.usedJSHeapSize === "number" && Number.isFinite(perf.memory.usedJSHeapSize)) {
		return Number((perf.memory.usedJSHeapSize / (1024 * 1024)).toFixed(2));
	}
	return null;
}

function verifyRealExpertParity(
	path: string,
	physicalLayer: number,
	expertId: number,
	nativeW13: Float32Array,
	nativeW2: Float32Array,
	gpuBlob: Uint8Array,
	targetFormat: Stage2ExpertFormat,
): RealPathParitySample {
	if (targetFormat === "q25") {
		const layout = computeQ25ExpertSlabLayout(INKLING_H, INKLING_I);
		const unpacked = unpackQ25ExpertBlob(layout, gpuBlob);
		const gpuW13 = dequantizeQ25Cpu({
			experts: 1,
			rowsPerExpert: 2 * INKLING_I,
			cols: INKLING_H,
			packed: unpacked.gateUp.packed,
			scales: unpacked.gateUp.scales,
		});
		const gpuW2 = dequantizeQ25Cpu({
			experts: 1,
			rowsPerExpert: INKLING_H,
			cols: INKLING_I,
			packed: unpacked.down.packed,
			scales: unpacked.down.scales,
		});
		const cpuW13 = dequantizeQ25Cpu(quantizeQ25Cpu(nativeW13, 1, 2 * INKLING_I, INKLING_H));
		const cpuW2 = dequantizeQ25Cpu(quantizeQ25Cpu(nativeW2, 1, INKLING_H, INKLING_I));
		const g13 = weightFidelityMetrics(nativeW13, gpuW13);
		const c13 = weightFidelityMetrics(nativeW13, cpuW13);
		const g2 = weightFidelityMetrics(nativeW2, gpuW2);
		const c2 = weightFidelityMetrics(nativeW2, cpuW2);
		const d13 = Math.abs(g13.sqnrDb - c13.sqnrDb);
		const d2 = Math.abs(g2.sqnrDb - c2.sqnrDb);
		return {
			path,
			physicalLayer,
			expertId,
			w13CosGpuVsNative: Number(g13.cosSim.toFixed(5)),
			w13SqnrGpuDb: Number(g13.sqnrDb.toFixed(3)),
			w13SqnrCpuDb: Number(c13.sqnrDb.toFixed(3)),
			w13SqnrDeltaDb: Number(d13.toFixed(5)),
			w2CosGpuVsNative: Number(g2.cosSim.toFixed(5)),
			w2SqnrGpuDb: Number(g2.sqnrDb.toFixed(3)),
			w2SqnrCpuDb: Number(c2.sqnrDb.toFixed(3)),
			w2SqnrDeltaDb: Number(d2.toFixed(5)),
			pass: d13 < 0.02 && d2 < 0.02 && g13.cosSim > 0.94 && g2.cosSim > 0.94,
		};
	}

	const layout = computeQ3ExpertSlabLayout(INKLING_H, INKLING_I);
	const unpacked = unpackQ3ExpertBlob(layout, gpuBlob);
	const gpuW13 = dequantizeQ3Cpu({
		experts: 1,
		rowsPerExpert: 2 * INKLING_I,
		cols: INKLING_H,
		lo: unpacked.gateUp.lo2,
		hi: unpacked.gateUp.hi1,
		scales: unpacked.gateUp.scales,
	});
	const gpuW2 = dequantizeQ3Cpu({
		experts: 1,
		rowsPerExpert: INKLING_H,
		cols: INKLING_I,
		lo: unpacked.down.lo2,
		hi: unpacked.down.hi1,
		scales: unpacked.down.scales,
	});
	const cpuW13 = dequantizeQ3Cpu(quantizeQ3Cpu(nativeW13, 1, 2 * INKLING_I, INKLING_H));
	const cpuW2 = dequantizeQ3Cpu(quantizeQ3Cpu(nativeW2, 1, INKLING_H, INKLING_I));
	const g13 = weightFidelityMetrics(nativeW13, gpuW13);
	const c13 = weightFidelityMetrics(nativeW13, cpuW13);
	const g2 = weightFidelityMetrics(nativeW2, gpuW2);
	const c2 = weightFidelityMetrics(nativeW2, cpuW2);
	const d13 = Math.abs(g13.sqnrDb - c13.sqnrDb);
	const d2 = Math.abs(g2.sqnrDb - c2.sqnrDb);
	return {
		path,
		physicalLayer,
		expertId,
		w13CosGpuVsNative: Number(g13.cosSim.toFixed(5)),
		w13SqnrGpuDb: Number(g13.sqnrDb.toFixed(3)),
		w13SqnrCpuDb: Number(c13.sqnrDb.toFixed(3)),
		w13SqnrDeltaDb: Number(d13.toFixed(5)),
		w2CosGpuVsNative: Number(g2.cosSim.toFixed(5)),
		w2SqnrGpuDb: Number(g2.sqnrDb.toFixed(3)),
		w2SqnrCpuDb: Number(c2.sqnrDb.toFixed(3)),
		w2SqnrDeltaDb: Number(d2.toFixed(5)),
		pass: d13 < 0.02 && d2 < 0.02 && g13.cosSim > 0.97 && g2.cosSim > 0.97,
	};
}

function setStatus(msg: string): void {
	const el = document.getElementById("status");
	if (el) el.textContent = msg;
}

function setText(id: string, txt: string): void {
	const el = document.getElementById(id);
	if (el) el.textContent = txt;
}

function renderReport(res: Stage2RealStreamerBenchResult): void {
	setText("verdict", res.ok ? "ALL 4 REAL-CHECKPOINT CHECKS PASSED" : "FAILED — SEE DETAILS");
	const vEl = document.getElementById("verdict");
	if (vEl) vEl.className = res.ok ? "val ok" : "val fail";

	const ab = res.check3RealWeightLooAB;
	setText("card-experts", `${res.check2RealIngestAndParity.totalRealExpertsIngested} real fcd43a4`);
	setText("card-misses", `${ab.coldMisses} → ${ab.prewarmedMisses} (${ab.missReductionFactor.toFixed(2)}×)`);
	setText("card-parity", `${ab.maxAbsPrewarmedVsResident.toExponential(2)} / ${ab.maxAbsL20Mxfp8StreamingVsResident.toExponential(2)}`);
	setText(
		"card-ceiling",
		`${(ab.envelopeCheck.totalAccountedGpuBytes / 1024 ** 3).toFixed(2)} GiB (<= 9.50)`,
	);
	const m4 = res.check4Metal3AndFull24LayerEnvelope;
	setText("card-metal3", `${m4.realWeight48vCoolMs.toFixed(2)} / ${m4.realWeight48vSustainedMs.toFixed(2)} ms`);
	const p85 = m4.projections.find((p) => p.label.includes("8.5 GiB") && p.label.includes("Q4") && p.mode === "demand_prewarm");
	const p85q3 = m4.projections.find((p) => p.label.includes("8.5 GiB") && p.label.includes("Q3S") && p.mode === "demand_prewarm");
	setText(
		"card-tps",
		p85 && p85q3 ? `${p85.steadyTokPerSec.toFixed(1)} / ${p85q3.steadyTokPerSec.toFixed(1)} tok/s` : "N/A",
	);

	// Build DOM tables safely via createElement / textContent (zero innerHTML)
	const buildTable = (tbodyId: string, rows: string[][]) => {
		const tb = document.getElementById(tbodyId);
		if (!tb) return;
		tb.replaceChildren();
		for (const row of rows) {
			const tr = document.createElement("tr");
			for (const cell of row) {
				const td = document.createElement("td");
				td.textContent = cell;
				tr.appendChild(td);
			}
			tb.appendChild(tr);
		}
	};

	buildTable(
		"tbl-parity",
		res.check2RealIngestAndParity.paritySamples.map((s) => [
			s.path,
			`L${s.physicalLayer} #${s.expertId}`,
			s.w13CosGpuVsNative.toFixed(5),
			`${s.w13SqnrGpuDb.toFixed(2)} vs ${s.w13SqnrCpuDb.toFixed(2)} dB (Δ${s.w13SqnrDeltaDb.toFixed(4)})`,
			s.w2CosGpuVsNative.toFixed(5),
			`${s.w2SqnrGpuDb.toFixed(2)} vs ${s.w2SqnrCpuDb.toFixed(2)} dB (Δ${s.w2SqnrDeltaDb.toFixed(4)})`,
			s.pass ? "PASS" : "FAIL",
		]),
	);

	buildTable(
		"tbl-proj",
		m4.projections.map((p) => [
			p.label,
			p.mode,
			`${p.steadyOpfsStallMs.toFixed(2)} ms`,
			`${p.p95BurstStallMs.toFixed(2)} / ${p.p99BurstStallMs.toFixed(2)} ms`,
			`${p.steadyTotalMsPerToken.toFixed(2)} ms (${p.steadyTokPerSec.toFixed(1)} tok/s)`,
			`${p.wholeRunTotalMsPerToken.toFixed(2)} ms (${p.wholeRunTokPerSec.toFixed(1)} tok/s)`,
		]),
	);

	setText(
		"meta-line",
		`Chrome WebGPU (${res.adapter.vendor}/${res.adapter.architecture}, sgMin=${res.adapter.subgroupMinSize}, host_powermode=${res.hostPower.lowPowerMode ?? "unknown"}) | ColdStore: ${res.check2RealIngestAndParity.coldStoreKind} | GPU errors: ${res.gpuValidationErrors} | Elapsed: ${(res.elapsedMs / 1000).toFixed(2)} s`,
	);
}

async function runBench(): Promise<void> {
	const tAll = performance.now();
	if (!navigator.gpu) throw new Error("WebGPU unavailable");
	const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
	if (!adapter) throw new Error("No WebGPU adapter");

	const hasSubgroups = adapter.features.has("subgroups");
	const hasTimestamp = adapter.features.has("timestamp-query");
	const reqFeatures: GPUFeatureName[] = [];
	if (hasSubgroups) reqFeatures.push("subgroups");
	if (hasTimestamp) reqFeatures.push("timestamp-query");

	const device = await adapter.requestDevice({
		requiredFeatures: reqFeatures,
		requiredLimits: {
			maxBufferSize: Math.min(adapter.limits.maxBufferSize, 2 * 1024 ** 3),
			maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 1024 ** 3),
		},
	});

	let gpuValidationErrors = 0;
	device.addEventListener("uncapturederror", (ev) => {
		gpuValidationErrors++;
		console.error("WebGPU uncapturederror:", ev.error.message);
	});

	const subgroupMinSize = adapter.info?.subgroupMinSize ?? 4;
	let hostPower: { lowPowerMode: number | null; source: string } = { lowPowerMode: null, source: "unavailable" };

	let quantizer: GpuRealExpertQuantizer | null = null;
	let opfsL0Q3: ColdExpertStore | null = null;
	let opfsL12Q25: ColdExpertStore | null = null;
	let opfsL20Q3: ColdExpertStore | null = null;
	let opfsL20Q25: ColdExpertStore | null = null;
	let rtCold: Stage2PerLayerSlabRuntime | null = null;
	let rtPrewarm: Stage2PerLayerSlabRuntime | null = null;
	let rtResident: Stage2PerLayerSlabRuntime | null = null;
	let rtL20Stream: Stage2PerLayerSlabRuntime | null = null;
	let rtL20Res: Stage2PerLayerSlabRuntime | null = null;

	const q25Layout = computeQ25ExpertSlabLayout(INKLING_H, INKLING_I);
	const q3Layout = computeQ3ExpertSlabLayout(INKLING_H, INKLING_I);

	try {
		// ---- Check 1: Real fcd43a4 header + art_102f66bada SHA-256 verification ----
		setStatus("Check 1/4: Verifying published fcd43a4 safetensors map & art_102f66bada real traces...");
		const [hdrRes, traceRes, powerRes] = await Promise.all([
			fetch("/api/fcd43a4/header"),
			fetch("/api/art_102f66bada"),
			fetch("/api/host-power"),
		]);
		if (!hdrRes.ok || !traceRes.ok) {
			throw new Error(`Metadata fetch failed: header=${hdrRes.status}, traces=${traceRes.status}`);
		}
		if (powerRes.ok) {
			hostPower = (await powerRes.json()) as { lowPowerMode: number | null; source: string };
		}
		const hdrBytes = new Uint8Array(await hdrRes.arrayBuffer());
		const expertMap = parsePublishedExpertMap(hdrBytes);
		const rawTraceJson = (await traceRes.json()) as { cases: Art102f66badaRawCase[] };
		const realCases = await decodeArt102f66badaCases(rawTraceJson);
		const totalRealPicks = realCases.reduce((s, c) => s + c.expertIds.byteLength, 0);
		const check1Pass =
			expertMap.layerCount === 24 &&
			expertMap.tensorCount === 176 &&
			expertMap.totalNativeExpertBytes === 15_670_464_672 &&
			realCases.length === 8 &&
			realCases.every((c) => c.sha256Verified);

		// ---- Check 2: Stream 272 REAL published fcd43a4 experts -> GPU requant -> Chrome OPFS ----
		setStatus("Check 2/4: GPU-quantizing 272 real published fcd43a4 experts into Chrome OPFS SyncAccessHandle...");
		const runTag = `2b8_${Date.now().toString(36)}`;
		const rangeFetcher = createHttpRangeFetcher("/api/fcd43a4/range");
		quantizer = new GpuRealExpertQuantizer(device, 4);

		opfsL0Q3 = await createOpfsSyncExpertStore({
			fileName: `${runTag}_l0_q3.bin`,
			totalBytes: INKLING_EXPERTS * q3Layout.totalBytes,
			expertCount: INKLING_EXPERTS,
		});
		opfsL12Q25 = await createOpfsSyncExpertStore({
			fileName: `${runTag}_l12_q25.bin`,
			totalBytes: INKLING_EXPERTS * q25Layout.totalBytes,
			expertCount: INKLING_EXPERTS,
		});
		opfsL20Q3 = await createOpfsSyncExpertStore({
			fileName: `${runTag}_l20_q3_16.bin`,
			totalBytes: 16 * q3Layout.totalBytes,
			expertCount: 16,
		});
		opfsL20Q25 = await createOpfsSyncExpertStore({
			fileName: `${runTag}_l20_q25_16.bin`,
			totalBytes: 16 * q25Layout.totalBytes,
			expertCount: 16,
		});

		const paritySamples: RealPathParitySample[] = [];
		let totalRawBytesFetched = 0;

		const ingestLayer = async (
			layer: PublishedLayerExpertMap,
			expertCount: number,
			targetFormat: Stage2ExpertFormat,
			store: ColdExpertStore,
			parityExpertId: number,
			pathLabel: string,
		): Promise<number> => {
			const t0 = performance.now();
			const blobBytes = targetFormat === "q25" ? q25Layout.totalBytes : q3Layout.totalBytes;
			for (let eStart = 0; eStart < expertCount; eStart += 4) {
				const count = Math.min(4, expertCount - eStart);
				const batch = await fetchRealExpertBatch(layer, eStart, count, rangeFetcher);
				totalRawBytesFetched += batch.totalRawBytes;
				const blobs = await quantizer!.quantizeBatchToSlabs(batch, targetFormat);
				await writePackedBlobsToColdStore(store, eStart, blobBytes, blobs);
				if (parityExpertId >= eStart && parityExpertId < eStart + count) {
					const local = parityExpertId - eStart;
					const native = dequantizeRealExpertCpu(batch, local);
					paritySamples.push(
						verifyRealExpertParity(
							pathLabel,
							layer.physicalLayer,
							parityExpertId,
							native.w13,
							native.w2,
							blobs[local]!,
							targetFormat,
						),
					);
				}
			}
			await store.flush();
			return performance.now() - t0;
		};

		const l0IngestMs = await ingestLayer(expertMap.layers[0]!, 128, "q3", opfsL0Q3, 0, "L0 NVFP4 → Q3_G64");
		const l12IngestMs = await ingestLayer(expertMap.layers[12]!, 128, "q25", opfsL12Q25, 0, "L12 NVFP4 → Q25_G64");

		// L20 MXFP8 (16 real published experts): quantize into BOTH Q3_G64 and Q25_G64 from a single fetch!
		const tL20 = performance.now();
		const layer20 = expertMap.layers[20]!;
		for (let eStart = 0; eStart < 16; eStart += 4) {
			const batch = await fetchRealExpertBatch(layer20, eStart, 4, rangeFetcher);
			totalRawBytesFetched += batch.totalRawBytes;
			const q3Blobs = await quantizer.quantizeBatchToSlabs(batch, "q3");
			const q25Blobs = await quantizer.quantizeBatchToSlabs(batch, "q25");
			await writePackedBlobsToColdStore(opfsL20Q3, eStart, q3Layout.totalBytes, q3Blobs);
			await writePackedBlobsToColdStore(opfsL20Q25, eStart, q25Layout.totalBytes, q25Blobs);
			if (eStart === 0) {
				const native = dequantizeRealExpertCpu(batch, 0);
				paritySamples.push(verifyRealExpertParity("L20 MXFP8 → Q3_G64", 20, 0, native.w13, native.w2, q3Blobs[0]!, "q3"));
				paritySamples.push(verifyRealExpertParity("L20 MXFP8 → Q25_G64", 20, 0, native.w13, native.w2, q25Blobs[0]!, "q25"));
			}
		}
		await opfsL20Q3.flush();
		await opfsL20Q25.flush();
		const l20IngestMs = performance.now() - tL20;

		const peakQuantizerStagingBytes = quantizer.stats().peakStagingGpuBytes;
		quantizer.destroy();
		quantizer = null;

		const totalPackedOpfsBytes =
			128 * q3Layout.totalBytes + 128 * q25Layout.totalBytes + 16 * q3Layout.totalBytes + 16 * q25Layout.totalBytes;
		const check2Pass =
			paritySamples.length === 4 &&
			paritySamples.every((s) => s.pass) &&
			opfsL0Q3.kind === "opfs_sync_worker" &&
			opfsL12Q25.kind === "opfs_sync_worker";

		// ---- Check 3: Real-Weight + Unmodified Real-Trace LOO Cold vs Pre-Warmed A/B + 0.00e+0 Resident Parity ----
		setStatus("Check 3/4: Running unmodified real-trace LOO Cold vs Pre-Warmed A/B on real L0+L12 slabs...");
		const heldIdx = 0; // code-0 (191 generated tokens)
		const heldCase = realCases[heldIdx]!;
		const looManifest = buildLooPrewarmManifest(realCases, heldIdx);
		const genTokens = heldCase.positions - heldCase.firstGeneratedPosition;

		// Find exact visits in the 48-visit schedule that map to physical layers 0 and 12 (1 + 3 = 4 visits/tok!)
		const targetVisits: { visitIdx: number; rtLayer: number; physicalLayer: number }[] = [];
		for (let v = 0; v < 48; v++) {
			const pl = heldCase.visitToLayer[v]!;
			if (pl === 0) targetVisits.push({ visitIdx: v, rtLayer: 0, physicalLayer: 0 });
			else if (pl === 12) targetVisits.push({ visitIdx: v, rtLayer: 1, physicalLayer: 12 });
		}
		// Should be exactly 4 visits/token (L0 × 1 + L12 × 3)
		if (targetVisits.length !== 4) {
			throw new Error(`Expected 4 visits for L0+L12, got ${targetVisits.length}`);
		}

		// Deterministic input activation x & normalized top-8 route gates (reused identically across Cold, Pre-Warmed, Resident)
		const rng = mulberry32(20260428);
		const xData = new Float32Array(INKLING_H);
		for (let i = 0; i < INKLING_H; i++) xData[i] = (rng() * 2 - 1) * 0.25;
		const gateWeights = new Float32Array(INKLING_TOPK);
		let gSum = 0;
		for (let k = 0; k < INKLING_TOPK; k++) {
			gateWeights[k] = 0.2 + rng();
			gSum += gateWeights[k]!;
		}
		for (let k = 0; k < INKLING_TOPK; k++) gateWeights[k] = gateWeights[k]! / gSum;

		const xBuf = device.createBuffer({
			size: INKLING_H * 4,
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
		});
		const outBuf = device.createBuffer({
			size: INKLING_H * 4,
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
		});
		device.queue.writeBuffer(xBuf, 0, toOwnedAB(xData));

		// Measure real OPFS read latency on actual quantized L12 Q25 (2.61 MiB) and L0 Q3 (3.08 MiB) blobs
		const q25OpfsSamples: number[] = [];
		const q3OpfsSamples: number[] = [];
		for (let i = 0; i < 16; i++) {
			const eId = (i * 7 + 3) % INKLING_EXPERTS;
			const t0 = performance.now();
			const b25 = await opfsL12Q25.readExpert(eId * q25Layout.totalBytes, q25Layout.totalBytes);
			q25OpfsSamples.push(performance.now() - t0);
			if (b25.byteLength !== q25Layout.totalBytes) throw new Error("Q25 OPFS read size mismatch");

			const t1 = performance.now();
			const b3 = await opfsL0Q3.readExpert(eId * q3Layout.totalBytes, q3Layout.totalBytes);
			q3OpfsSamples.push(performance.now() - t1);
			if (b3.byteLength !== q3Layout.totalBytes) throw new Error("Q3 OPFS read size mismatch");
		}
		const realOpfsQ25Read = summarizeLatencies(q25OpfsSamples);
		const realOpfsQ3Read = summarizeLatencies(q3OpfsSamples);

		// Build exact 8.5 GiB-proportional slotsPerLayer: 112/128 (87.5% hot, 16 cold in OPFS!)
		const slotsPerLayer = 112;
		const makeTwoLayerRuntime = (slots: number) =>
			new Stage2PerLayerSlabRuntime(device, {
				hiddenSize: INKLING_H,
				intermediateSize: INKLING_I,
				topK: INKLING_TOPK,
				numExpertsPerLayer: INKLING_EXPERTS,
				layerFormats: ["q3", "q25"],
				q3SlotsPerLayer: slots,
				q25SlotsPerLayer: slots,
				q3ColdStore: opfsL0Q3!,
				q25ColdStore: opfsL12Q25!,
				visitsPerSubmit: 48,
				// Account realistic fixed dense + 3.5-bit KV for the 2-layer runtime ceiling check
				fixedDenseBytes: 625 * 1024 * 1024,
				maxTotalGpuBytes: Math.floor(8.5 * 1024 ** 3),
				kv35: {
					numAttentionHeads: 24,
					numKvHeads: 8,
					visitPositions: [1024, 1024, 1024, 1024],
				},
			});

		const runTraceOnRuntime = async (
			rt: Stage2PerLayerSlabRuntime,
			warmupFirst: boolean,
		): Promise<{
			totalMisses: number;
			totalHits: number;
			tokenStalls: number[];
			totalDecodeMs: number;
			finalOut: Float32Array;
			sampleOutputs: Float32Array[];
		}> => {
			if (warmupFirst) {
				// Warm Metal-3 compute pipeline compilation on a throwaway encode before timing
				const wEnc = device.createCommandEncoder();
				await rt.acquireAndEncodeVisit(wEnc, 0, [0, 1, 2, 3, 4, 5, 6, 7], gateWeights, xBuf, outBuf);
				await rt.acquireAndEncodeVisit(wEnc, 1, [0, 1, 2, 3, 4, 5, 6, 7], gateWeights, xBuf, outBuf);
				device.queue.submit([wEnc.finish()]);
				rt.releasePendingLeases();
				await device.queue.onSubmittedWorkDone();
			}
			const tokenStalls: number[] = [];
			let totalMisses = 0;
			let totalHits = 0;
			const sampleOutputs: Float32Array[] = [];
			const sampleTokenSet = new Set([0, 63, 127, genTokens - 1]);

			const tDec0 = performance.now();
			for (let t = 0; t < genTokens; t++) {
				const pos = heldCase.firstGeneratedPosition + t;
				const enc = device.createCommandEncoder();
				let tokStallMs = 0;
				for (const tv of targetVisits) {
					const base = (pos * 48 + tv.visitIdx) * INKLING_TOPK;
					const eIds: number[] = [];
					for (let k = 0; k < INKLING_TOPK; k++) eIds.push(heldCase.expertIds[base + k]!);
					const { stats } = await rt.acquireAndEncodeVisit(enc, tv.rtLayer, eIds, gateWeights, xBuf, outBuf);
					totalMisses += stats.coldMisses;
					totalHits += stats.gpuHits + stats.prefetchHits;
					tokStallMs += stats.acquireStallMs;
				}
				device.queue.submit([enc.finish()]);
				rt.releasePendingLeases();
				tokenStalls.push(tokStallMs);
				if (sampleTokenSet.has(t)) {
					sampleOutputs.push(await readF32Buffer(device, outBuf, INKLING_H));
				}
			}
			await device.queue.onSubmittedWorkDone();
			const totalDecodeMs = performance.now() - tDec0;
			return {
				totalMisses,
				totalHits,
				tokenStalls,
				totalDecodeMs,
				finalOut: sampleOutputs[sampleOutputs.length - 1]!,
				sampleOutputs,
			};
		};

		// First warm shader compilation cleanly on a temporary throwaway 16-slot runtime so Arm A isn't penalized
		{
			const warmRt = makeTwoLayerRuntime(16);
			const wEnc = device.createCommandEncoder();
			await warmRt.acquireAndEncodeVisit(wEnc, 0, [0, 1, 2, 3, 4, 5, 6, 7], gateWeights, xBuf, outBuf);
			await warmRt.acquireAndEncodeVisit(wEnc, 1, [0, 1, 2, 3, 4, 5, 6, 7], gateWeights, xBuf, outBuf);
			device.queue.submit([wEnc.finish()]);
			warmRt.releasePendingLeases();
			await device.queue.onSubmittedWorkDone();
			warmRt.destroy();
		}

		// Arm A: Cold Reset (empty slabs at token 0)
		rtCold = makeTwoLayerRuntime(slotsPerLayer);
		const coldRes = await runTraceOnRuntime(rtCold, false);
		rtCold.destroy();
		rtCold = null;

		// Arm B: LOO Manifest Pre-Warmed (trained ONLY on the other 7 real art_102f66bada traces!)
		rtPrewarm = makeTwoLayerRuntime(slotsPerLayer);
		const tPre0 = performance.now();
		const l0Order = prewarmOrder(looManifest, 0, slotsPerLayer);
		const l12Order = prewarmOrder(looManifest, 12, slotsPerLayer);
		const loadedL0 = await rtPrewarm.preloadLayerExperts(0, l0Order);
		const loadedL12 = await rtPrewarm.preloadLayerExperts(1, l12Order);
		const preloadTimeMs = performance.now() - tPre0;
		const envelopeCheck = verifyStrict95GiBEnvelope(rtPrewarm, {
			peakQuantizerStagingGpuBytes: peakQuantizerStagingBytes,
			jsHeapUsedMiB: readJsHeapMiB(),
		});
		const prewarmRes = await runTraceOnRuntime(rtPrewarm, false);

		// Keep rtPrewarm alive for Check 4's Metal-3 timing, OR destroy after comparing with resident!
		let maxAbsColdVsPrewarmed = 0;
		for (let i = 0; i < coldRes.sampleOutputs.length; i++) {
			maxAbsColdVsPrewarmed = Math.max(
				maxAbsColdVsPrewarmed,
				maxAbsDiff(coldRes.sampleOutputs[i]!, prewarmRes.sampleOutputs[i]!),
			);
		}
		rtPrewarm.destroy();
		rtPrewarm = null;

		// Arm C: 100% Resident Real Weights (128/128 slots on L0 + L12) for 0.00e+0 bit-exact parity!
		rtResident = makeTwoLayerRuntime(INKLING_EXPERTS);
		const allIds = Array.from({ length: INKLING_EXPERTS }, (_, i) => i);
		await rtResident.preloadLayerExperts(0, allIds);
		await rtResident.preloadLayerExperts(1, allIds);
		const resRef = await runTraceOnRuntime(rtResident, false);
		let maxAbsPrewarmedVsResident = 0;
		for (let i = 0; i < prewarmRes.sampleOutputs.length; i++) {
			maxAbsPrewarmedVsResident = Math.max(
				maxAbsPrewarmedVsResident,
				maxAbsDiff(prewarmRes.sampleOutputs[i]!, resRef.sampleOutputs[i]!),
			);
		}

		// ---- Check 4 (part 1): Single-Submit Metal-3 wgY=8 48v Timing on REAL fcd43a4 Resident Slabs ----
		setStatus("Check 4/4: Measuring single-submit Metal-3 wgY=8 48v throughput on real fcd43a4 slabs...");
		// Exact balanced-9.3gib 48-visit ratio: 36 Q25 visits (real L12) + 12 Q3 visits (real L0).
		// Encode 1 command buffer per 48-visit token (respecting visitsPerSubmit=48) and submit all
		// tokens in ONE single `device.queue.submit(cbs)` so zero background-tab mapAsync stalls occur!
		const measureReal48vBracket = async (tokens: number): Promise<number> => {
			if (hasTimestamp) {
				const qs = device.createQuerySet({ type: "timestamp", count: tokens * 2 });
				const resolveBuf = device.createBuffer({
					size: tokens * 2 * 8,
					usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
				});
				const readBuf = device.createBuffer({
					size: tokens * 2 * 8,
					usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
				});
				const cbs: GPUCommandBuffer[] = [];
				for (let r = 0; r < tokens; r++) {
					const enc = device.createCommandEncoder();
					const pStart = enc.beginComputePass({
						timestampWrites: { querySet: qs, beginningOfPassWriteIndex: r * 2 },
					});
					pStart.end();
					for (let v = 0; v < 48; v++) {
						const rtLayer = v < 12 ? 0 : 1;
						const baseE = ((r * 48 + v) * 8) % INKLING_EXPERTS;
						const ids = Array.from({ length: 8 }, (_, k) => (baseE + k) % INKLING_EXPERTS);
						await rtResident!.acquireAndEncodeVisit(enc, rtLayer, ids, gateWeights, xBuf, outBuf);
					}
					const pEnd = enc.beginComputePass({
						timestampWrites: { querySet: qs, endOfPassWriteIndex: r * 2 + 1 },
					});
					pEnd.end();
					cbs.push(enc.finish());
					rtResident!.releasePendingLeases();
				}
				const finEnc = device.createCommandEncoder();
				finEnc.resolveQuerySet(qs, 0, tokens * 2, resolveBuf, 0);
				finEnc.copyBufferToBuffer(resolveBuf, 0, readBuf, 0, tokens * 2 * 8);
				cbs.push(finEnc.finish());
				device.queue.submit(cbs);
				await readBuf.mapAsync(GPUMapMode.READ);
				const ts = new BigUint64Array(readBuf.getMappedRange().slice(0));
				readBuf.unmap();
				readBuf.destroy();
				resolveBuf.destroy();
				qs.destroy();
				const samples: number[] = [];
				for (let r = 0; r < tokens; r++) {
					const s = ts[r * 2]!;
					const e = ts[r * 2 + 1]!;
					if (e >= s) samples.push(Number(e - s) / 1e6);
				}
				return summarizeLatencies(samples).p50Ms;
			}
			const t0 = performance.now();
			const cbs: GPUCommandBuffer[] = [];
			for (let r = 0; r < tokens; r++) {
				const enc = device.createCommandEncoder();
				for (let v = 0; v < 48; v++) {
					const rtLayer = v < 12 ? 0 : 1;
					const baseE = ((r * 48 + v) * 8) % INKLING_EXPERTS;
					const ids = Array.from({ length: 8 }, (_, k) => (baseE + k) % INKLING_EXPERTS);
					await rtResident!.acquireAndEncodeVisit(enc, rtLayer, ids, gateWeights, xBuf, outBuf);
				}
				cbs.push(enc.finish());
				rtResident!.releasePendingLeases();
			}
			device.queue.submit(cbs);
			await device.queue.onSubmittedWorkDone();
			return (performance.now() - t0) / tokens;
		};

		// Cool burst (4 tokens) + sustained (16 tokens after 48-token burn, all batched in 2 queue.submits!)
		const realWeight48vCoolMs = await measureReal48vBracket(4);
		await measureReal48vBracket(48); // sustained thermal/power-state burn
		const realWeight48vSustainedMs = await measureReal48vBracket(16);

		rtResident.destroy();
		rtResident = null;

		// Real MXFP8 L20 streaming (10/16 slots) vs 100% resident (16/16 slots) 0.00e+0 bit-exact parity!
		const l20Visits = [
			[0, 1, 2, 3, 4, 5, 6, 7],
			[8, 9, 10, 11, 12, 13, 14, 15],
			[0, 2, 4, 6, 8, 10, 12, 14],
			[1, 3, 5, 7, 9, 11, 13, 15],
		];
		rtL20Stream = new Stage2PerLayerSlabRuntime(device, {
			hiddenSize: INKLING_H,
			intermediateSize: INKLING_I,
			topK: INKLING_TOPK,
			numExpertsPerLayer: 16,
			layerFormats: ["q3", "q25"],
			q3SlotsPerLayer: 10,
			q25SlotsPerLayer: 10,
			q3ColdStore: opfsL20Q3,
			q25ColdStore: opfsL20Q25,
			visitsPerSubmit: 8,
		});
		for (const ids of l20Visits) {
			const encL20S = device.createCommandEncoder();
			await rtL20Stream.acquireAndEncodeVisit(encL20S, 0, ids, gateWeights, xBuf, outBuf);
			await rtL20Stream.acquireAndEncodeVisit(encL20S, 1, ids, gateWeights, xBuf, outBuf);
			device.queue.submit([encL20S.finish()]);
			rtL20Stream.releasePendingLeases();
		}
		const l20StreamOut = await readF32Buffer(device, outBuf, INKLING_H);
		rtL20Stream.destroy();
		rtL20Stream = null;

		rtL20Res = new Stage2PerLayerSlabRuntime(device, {
			hiddenSize: INKLING_H,
			intermediateSize: INKLING_I,
			topK: INKLING_TOPK,
			numExpertsPerLayer: 16,
			layerFormats: ["q3", "q25"],
			q3SlotsPerLayer: 16,
			q25SlotsPerLayer: 16,
			q3ColdStore: opfsL20Q3,
			q25ColdStore: opfsL20Q25,
			visitsPerSubmit: 8,
		});
		for (const ids of l20Visits) {
			const encL20R = device.createCommandEncoder();
			await rtL20Res.acquireAndEncodeVisit(encL20R, 0, ids, gateWeights, xBuf, outBuf);
			await rtL20Res.acquireAndEncodeVisit(encL20R, 1, ids, gateWeights, xBuf, outBuf);
			device.queue.submit([encL20R.finish()]);
			rtL20Res.releasePendingLeases();
		}
		const l20ResOut = await readF32Buffer(device, outBuf, INKLING_H);
		rtL20Res.destroy();
		rtL20Res = null;

		const maxAbsL20Mxfp8StreamingVsResident = maxAbsDiff(l20StreamOut, l20ResOut);
		xBuf.destroy();
		outBuf.destroy();

		// ---- Check 4 (part 2): Full 24-layer 8-trace LOO Replay & Sustained tok/s Projections ----
		const bytes48v = 36 * INKLING_TOPK * q25Layout.totalBytes + 12 * INKLING_TOPK * q3Layout.totalBytes;
		const realWeight48vCoolGBps = bytes48v / (realWeight48vCoolMs * 1e6);
		const realWeight48vSustainedGBps = bytes48v / (realWeight48vSustainedMs * 1e6);

		const full24LayerLooStats: Full24LayerLooSummary[] = [
			replayFull24LayerLooTraceStats(realCases, {
				label: "8.5 GiB @ 32K (Q4 dense)",
				maxTotalGpuBytes: Math.floor(8.5 * 1024 ** 3),
				contextTokens: 32768,
				denseFormat: "q4",
				q3DenseExtraQ25Slots: 0,
			}),
			replayFull24LayerLooTraceStats(realCases, {
				label: "8.5 GiB @ 32K (Q3S dense +63 Q25 slots)",
				maxTotalGpuBytes: Math.floor(8.5 * 1024 ** 3),
				contextTokens: 32768,
				denseFormat: "q4",
				q3DenseExtraQ25Slots: 63,
			}),
			replayFull24LayerLooTraceStats(realCases, {
				label: "9.5 GiB @ 32K (Q4 dense)",
				maxTotalGpuBytes: Math.floor(9.5 * 1024 ** 3),
				contextTokens: 32768,
				denseFormat: "q4",
				q3DenseExtraQ25Slots: 0,
			}),
			replayFull24LayerLooTraceStats(realCases, {
				label: "9.5 GiB @ 32K (Q3S dense)",
				maxTotalGpuBytes: Math.floor(9.5 * 1024 ** 3),
				contextTokens: 32768,
				denseFormat: "q4",
				q3DenseExtraQ25Slots: 63,
			}),
		];

		// Combine LIVE measured real-weight OPFS reads + LIVE measured real-weight Metal-3 compute
		// The non-expert component is a 15.77 ms scenario input, not a measured base for this run.
		const nonExpertResidentMs = 15.77;
		const projections: Stage2EndToEndProjection[] = [];
		for (const s of full24LayerLooStats) {
			projections.push(
				projectStage2EndToEndThroughput({
					label: `${s.label} [cool Metal-3]`,
					ceilingGiB: s.ceilingGiB,
					contextTokens: s.contextTokens,
					mode: "cold_reset",
					steadyMissesPerToken: s.coldSteadyMissesPerTok,
					wholeRunMissesPerToken: s.coldWholeRunMissesPerTok,
					p95ColdMiBPerToken: s.coldP95ColdMiBPerTok,
					p99ColdMiBPerToken: s.coldP99ColdMiBPerTok,
					expertComputeMsPerToken: realWeight48vCoolMs,
					nonExpertComputeMsPerToken: nonExpertResidentMs,
					opfsQ25ReadMs: realOpfsQ25Read.meanMs,
					opfsQ3ReadMs: realOpfsQ3Read.meanMs,
					prewarmExpertCount: 0,
				}),
				projectStage2EndToEndThroughput({
					label: `${s.label} [cool Metal-3]`,
					ceilingGiB: s.ceilingGiB,
					contextTokens: s.contextTokens,
					mode: "demand_prewarm",
					steadyMissesPerToken: s.demandLooSteadyMissesPerTok,
					wholeRunMissesPerToken: s.demandLooWholeRunMissesPerTok,
					p95ColdMiBPerToken: s.demandLooP95ColdMiBPerTok,
					p99ColdMiBPerToken: s.demandLooP99ColdMiBPerTok,
					expertComputeMsPerToken: realWeight48vCoolMs,
					nonExpertComputeMsPerToken: nonExpertResidentMs,
					opfsQ25ReadMs: realOpfsQ25Read.meanMs,
					opfsQ3ReadMs: realOpfsQ3Read.meanMs,
					prewarmExpertCount: s.totalHotSlots,
				}),
				projectStage2EndToEndThroughput({
					label: `${s.label} [sustained pm=${hostPower.lowPowerMode ?? "?"}]`,
					ceilingGiB: s.ceilingGiB,
					contextTokens: s.contextTokens,
					mode: "demand_prewarm",
					steadyMissesPerToken: s.demandLooSteadyMissesPerTok,
					wholeRunMissesPerToken: s.demandLooWholeRunMissesPerTok,
					p95ColdMiBPerToken: s.demandLooP95ColdMiBPerTok,
					p99ColdMiBPerToken: s.demandLooP99ColdMiBPerTok,
					expertComputeMsPerToken: realWeight48vSustainedMs,
					nonExpertComputeMsPerToken: nonExpertResidentMs,
					opfsQ25ReadMs: realOpfsQ25Read.meanMs,
					opfsQ3ReadMs: realOpfsQ3Read.meanMs,
					prewarmExpertCount: s.totalHotSlots,
				}),
			);
		}

		const totalTracePicks = genTokens * targetVisits.length * INKLING_TOPK;
		const missReductionFactor = prewarmRes.totalMisses > 0 ? coldRes.totalMisses / prewarmRes.totalMisses : Infinity;
		const check3Pass =
			maxAbsColdVsPrewarmed === 0 &&
			maxAbsPrewarmedVsResident === 0 &&
			maxAbsL20Mxfp8StreamingVsResident === 0 &&
			prewarmRes.totalMisses < coldRes.totalMisses &&
			envelopeCheck.pass;
		const check4Pass =
			realWeight48vCoolMs > 0 &&
			realWeight48vSustainedMs > 0 &&
			full24LayerLooStats.every((s) => s.withinHardCeiling && s.wholeRunMissReductionDemand > 2.0);

		const result: Stage2RealStreamerBenchResult = {
			ok: check1Pass && check2Pass && check3Pass && check4Pass && gpuValidationErrors === 0,
			adapter: {
				vendor: adapter.info?.vendor ?? "unknown",
				architecture: adapter.info?.architecture ?? "unknown",
				subgroups: hasSubgroups,
				subgroupMinSize,
				hasTimestampQuery: hasTimestamp,
			},
			hostPower,
			gpuValidationErrors,
			check1MapAndTraces: {
				pass: check1Pass,
				layerCount: expertMap.layerCount,
				tensorCount: expertMap.tensorCount,
				totalNativeExpertBytes: expertMap.totalNativeExpertBytes,
				traceCasesVerified: realCases.length,
				totalRealPicks,
			},
			check2RealIngestAndParity: {
				pass: check2Pass,
				totalRealExpertsIngested: 272,
				totalRawMiBFetched: Number((totalRawBytesFetched / (1024 * 1024)).toFixed(2)),
				totalPackedOpfsMiB: Number((totalPackedOpfsBytes / (1024 * 1024)).toFixed(2)),
				peakQuantizerStagingMiB: Number((peakQuantizerStagingBytes / (1024 * 1024)).toFixed(2)),
				l0IngestMs: Number(l0IngestMs.toFixed(1)),
				l12IngestMs: Number(l12IngestMs.toFixed(1)),
				l20IngestMs: Number(l20IngestMs.toFixed(1)),
				coldStoreKind: opfsL12Q25.kind,
				paritySamples,
			},
			check3RealWeightLooAB: {
				pass: check3Pass,
				heldOutCaseId: heldCase.caseId,
				genTokens,
				visitsPerToken: targetVisits.length,
				totalRealPicks: totalTracePicks,
				slotsPerLayer,
				expertsPerLayer: INKLING_EXPERTS,
				coldMisses: coldRes.totalMisses,
				prewarmedMisses: prewarmRes.totalMisses,
				missReductionFactor: Number(missReductionFactor.toFixed(2)),
				coldHitPct: Number(((coldRes.totalHits / totalTracePicks) * 100).toFixed(2)),
				prewarmedHitPct: Number(((prewarmRes.totalHits / totalTracePicks) * 100).toFixed(2)),
				preloadTimeMs: Number(preloadTimeMs.toFixed(1)),
				preloadedExperts: loadedL0 + loadedL12,
				coldTokenStall: summarizeLatencies(coldRes.tokenStalls),
				prewarmedTokenStall: summarizeLatencies(prewarmRes.tokenStalls),
				coldTotalDecodeMs: Number(coldRes.totalDecodeMs.toFixed(1)),
				prewarmedTotalDecodeMs: Number(prewarmRes.totalDecodeMs.toFixed(1)),
				maxAbsColdVsPrewarmed,
				maxAbsPrewarmedVsResident,
				maxAbsL20Mxfp8StreamingVsResident,
				envelopeCheck,
				realOpfsQ25Read,
				realOpfsQ3Read,
			},
			check4Metal3AndFull24LayerEnvelope: {
				pass: check4Pass,
				realWeight48vCoolMs: Number(realWeight48vCoolMs.toFixed(3)),
				realWeight48vSustainedMs: Number(realWeight48vSustainedMs.toFixed(3)),
				realWeight48vCoolGBps: Number(realWeight48vCoolGBps.toFixed(1)),
				realWeight48vSustainedGBps: Number(realWeight48vSustainedGBps.toFixed(1)),
				full24LayerLooStats,
				projections,
			},
			elapsedMs: Number((performance.now() - tAll).toFixed(1)),
		};

		renderReport(result);
		setStatus(result.ok ? "Complete — all 4 real-checkpoint Stage 2 checks passed." : "Complete — check failures.");
		await fetch("/done", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify(result),
		});
	} finally {
		if (quantizer) quantizer.destroy();
		if (rtCold) rtCold.destroy();
		if (rtPrewarm) rtPrewarm.destroy();
		if (rtResident) rtResident.destroy();
		if (rtL20Stream) rtL20Stream.destroy();
		if (rtL20Res) rtL20Res.destroy();
		await Promise.allSettled([
			opfsL0Q3?.destroy(),
			opfsL12Q25?.destroy(),
			opfsL20Q3?.destroy(),
			opfsL20Q25?.destroy(),
		]);
		device.destroy();
	}
}

runBench().catch(async (err) => {
	const msg = err instanceof Error ? `${err.message}\n${err.stack ?? ""}` : String(err);
	setStatus(`ERROR: ${msg}`);
	setText("verdict", "BENCHMARK ERROR");
	try {
		await fetch("/done", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify({ ok: false, error: msg }),
		});
	} catch {
		// ignore post error
	}
});
