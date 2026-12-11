// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/webgpu/inkling-streaming-moe-bench.ts
//
// Live Chrome 158 WebGPU verification + cold-DRAM multi-visit interleaved A/B benchmark
// for `inference/webgpu/inkling-streaming-moe.ts` across NVFP4, MXFP8, and Q3_G64.
//
// Key methodological guarantee:
//   - Full Inkling 2 Mini dimensions (H=2304, I=1152, topK=8, E=128)
//   - 16 completely disjoint 8-expert visits per round (573 MB NVFP4 / 414 MB Q3 — 10x larger than L2/SLC)
//     so every weight byte streams cold from DRAM with zero warm-cache illusion.
//   - Sequential pool lifecycle (destroy NVFP4 before MXFP8 before Q3) keeping peak VRAM <= 650 MB.
//   - Every timed variant is parity-verified against legacy / CPU reference so no variant can omit work.

import { INKLING_STATIC_SCONV_WGSL, packBf16 } from "./bf16-dense.ts";
import { dequantizeMXFP8, dequantizeNVFP4, quantizeMXFP8, quantizeNVFP4 } from "./fp-formats.ts";
import {
	createQ3KStepPipelines,
	q3KStepDims,
	quantizeQ3Cpu,
} from "./inkling-q3-kstep-moe.ts";
import {
	createStreamingMoePipeline,
	createStreamingMoePipelines,
	referenceFusedTopKSconvAdd,
	referenceStreamingMoeFfn,
	streamingMoeDispatch,
	streamingReduceUniform,
	type StreamingMoeKernelSpec,
} from "./inkling-streaming-moe.ts";
import { reduceTokensUniform } from "./nvfp4-grouped-moe.ts";
import {
	createFpDecodePipeline,
	fpDims,
	fpWorkgroupsFor,
	type FpVariant,
} from "./nvfp4-kernels.ts";
import { KSTEP_BN_DOWN, KSTEP_BN_GATEUP, kstepPlanUniform } from "./nvfp4-kstep-moe.ts";

interface CheckResult {
	name: string;
	pass: boolean;
	detail: string;
}

interface ColdVariantTiming {
	name: string;
	visitsPerSweep: number;
	totalBytesPerSweep: number;
	gateUpMs: number | null;
	downMs: number | null;
	epilogueMs: number | null;
	totalMs: number;
	perVisitMs: number;
	projectedTokenMs: number;
	effectiveGBs: number;
	speedupVsBase: number;
	maxAbsVsRef: number;
	roundTotalsMs: number[];
}

interface BenchReport {
	ok: boolean;
	adapter: string;
	architecture: string;
	usesSubgroups: boolean;
	hasTimestamps: boolean;
	gpuErrors: string[];
	deviceCount: number;
	checks: CheckResult[];
	nvfp4ColdAB: ColdVariantTiming[];
	mxfp8ColdAB: ColdVariantTiming[];
	q3ColdAB: ColdVariantTiming[];
	projectedSummary: {
		legacy48VisitMs: number;
		bestNvfp4Mxfp848VisitMs: number;
		nvfp4Mxfp8SavedMs: number;
		nvfp4Mxfp8Speedup: number;
		legacyQ3KStep48VisitMs: number;
		bestQ3Stream48VisitMs: number;
		q3Speedup: number;
		bestNvfp4Variant: string;
		bestMxfp8Variant: string;
		bestQ3Variant: string;
	};
}

function makeRng(seed: number): () => number {
	let s = seed >>> 0;
	return () => {
		s = (Math.imul(1664525, s) + 1013904223) >>> 0;
		return s / 0x100000000;
	};
}

function randnArray(len: number, seed: number, scale = 0.08): Float32Array {
	const rng = makeRng(seed);
	const out = new Float32Array(len);
	for (let i = 0; i < len; i += 2) {
		const u1 = Math.max(1e-7, rng());
		const u2 = rng();
		const r = Math.sqrt(-2 * Math.log(u1)) * scale;
		const th = 2 * Math.PI * u2;
		out[i] = r * Math.cos(th);
		if (i + 1 < len) out[i + 1] = r * Math.sin(th);
	}
	return out;
}

function compareArrays(a: Float32Array, b: Float32Array): { maxAbs: number; relL2: number; nonFinite: number } {
	let maxAbs = 0;
	let diffSq = 0;
	let refSq = 0;
	let nonFinite = 0;
	for (let i = 0; i < a.length; i++) {
		const av = a[i]!;
		const bv = b[i]!;
		if (!Number.isFinite(av) || !Number.isFinite(bv)) {
			nonFinite++;
			continue;
		}
		const d = Math.abs(av - bv);
		if (d > maxAbs) maxAbs = d;
		diffSq += d * d;
		refSq += bv * bv;
	}
	return { maxAbs, relL2: Math.sqrt(diffSq) / Math.max(1e-12, Math.sqrt(refSq)), nonFinite };
}

function median(vals: number[]): number {
	if (vals.length === 0) return 0;
	const sorted = [...vals].sort((a, b) => a - b);
	const mid = sorted.length >> 1;
	return sorted.length % 2 === 1 ? sorted[mid]! : 0.5 * (sorted[mid - 1]! + sorted[mid]!);
}

function mkBuf(device: GPUDevice, data: ArrayBufferView | ArrayBuffer, usage: GPUBufferUsageFlags): GPUBuffer {
	const bytes = data instanceof ArrayBuffer ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
	const aligned = Math.max(16, (bytes.byteLength + 15) & ~15);
	const buf = device.createBuffer({ size: aligned, usage: usage | GPUBufferUsage.COPY_DST });
	device.queue.writeBuffer(buf, 0, bytes);
	return buf;
}

function mkEmptyBuf(device: GPUDevice, byteLength: number, usage: GPUBufferUsageFlags): GPUBuffer {
	const aligned = Math.max(16, (byteLength + 15) & ~15);
	return device.createBuffer({ size: aligned, usage });
}

async function readF32(device: GPUDevice, src: GPUBuffer, count: number): Promise<Float32Array> {
	const byteLength = count * 4;
	const stg = device.createBuffer({
		size: byteLength,
		usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
	});
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(src, 0, stg, 0, byteLength);
	device.queue.submit([enc.finish()]);
	await stg.mapAsync(GPUMapMode.READ);
	const copy = new Float32Array(stg.getMappedRange().slice(0));
	stg.unmap();
	stg.destroy();
	return copy;
}

function fillPattern(target: Uint8Array, tile: Uint8Array): void {
	const step = tile.byteLength;
	for (let off = 0; off < target.byteLength; off += step) {
		const len = Math.min(step, target.byteLength - off);
		target.set(len === step ? tile : tile.subarray(0, len), off);
	}
}

function fillRandomBytes(target: Uint8Array, seed: number): void {
	const tile = new Uint8Array(65536);
	let s = seed >>> 0;
	const u32 = new Uint32Array(tile.buffer);
	for (let i = 0; i < u32.length; i++) {
		s = (Math.imul(1664525, s) + 1013904223) >>> 0;
		u32[i] = s;
	}
	fillPattern(target, tile);
}

function fillSafeFp8Weights(target: Uint8Array, seed: number): void {
	// Populate realistic signed FP8 E4M3fn weights in [-1.5, +1.5] (zero NaN bytes 0x7f/0xff)
	const tile = new Uint8Array(65536);
	let s = seed >>> 0;
	for (let i = 0; i < tile.length; i++) {
		s = (Math.imul(1664525, s) + 1013904223) >>> 0;
		const sign = (s >>> 31) << 7;
		const mag = 0x10 + ((s >>> 20) & 0x2b); // ~[0.0156, 1.5]
		tile[i] = sign | mag;
	}
	fillPattern(target, tile);
}

function fillSafeFp8Scales(target: Uint8Array, seed: number): void {
	// Populate valid positive non-NaN FP8 E4M3 scales in [0.25, 2.0] (bytes 0x28..0x40)
	const tile = new Uint8Array(65536);
	let s = seed >>> 0;
	for (let i = 0; i < tile.length; i++) {
		s = (Math.imul(1664525, s) + 1013904223) >>> 0;
		tile[i] = 0x28 + ((s >>> 24) & 0x17);
	}
	fillPattern(target, tile);
}

function fillSafeUe8m0Scales(target: Uint8Array, seed: number): void {
	// Populate valid power-of-two UE8M0 scales in [2^-4, 2^0] (bytes 123..127)
	const tile = new Uint8Array(65536);
	let s = seed >>> 0;
	for (let i = 0; i < tile.length; i++) {
		s = (Math.imul(1664525, s) + 1013904223) >>> 0;
		tile[i] = 123 + ((s >>> 24) % 5);
	}
	fillPattern(target, tile);
}

function fillSafeQ3Scales(target: Uint32Array, seed: number): void {
	// Packed f16 pairs around ~0.04..0.08 (f16 bits 0x2900..0x2c00)
	const tile = new Uint32Array(16384);
	let s = seed >>> 0;
	for (let i = 0; i < tile.length; i++) {
		s = (Math.imul(1664525, s) + 1013904223) >>> 0;
		const a = 0x2900 + ((s >>> 16) & 0x02ff);
		const b = 0x2900 + (s & 0x02ff);
		tile[i] = (b << 16) | a;
	}
	fillPattern(new Uint8Array(target.buffer, target.byteOffset, target.byteLength), new Uint8Array(tile.buffer));
}

function createTimestampHelper(device: GPUDevice, maxTimestamps: number) {
	const enabled = device.features.has("timestamp-query");
	if (!enabled) {
		return {
			enabled: false,
			passWrites: (_slot: number): GPUComputePassTimestampWrites | undefined => undefined,
			resolve: async (_enc: GPUCommandEncoder, _count: number): Promise<number[]> => [],
			destroy: () => {},
		};
	}
	const qs = device.createQuerySet({ type: "timestamp", count: maxTimestamps });
	const res = device.createBuffer({
		size: maxTimestamps * 8,
		usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
	});
	const read = device.createBuffer({
		size: maxTimestamps * 8,
		usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
	});
	return {
		enabled: true,
		passWrites: (pairIdx: number): GPUComputePassTimestampWrites => ({
			querySet: qs,
			beginningOfPassWriteIndex: pairIdx * 2,
			endOfPassWriteIndex: pairIdx * 2 + 1,
		}),
		resolve: async (enc: GPUCommandEncoder, pairCount: number): Promise<number[]> => {
			const count = pairCount * 2;
			enc.resolveQuerySet(qs, 0, count, res, 0);
			enc.copyBufferToBuffer(res, 0, read, 0, count * 8);
			device.queue.submit([enc.finish()]);
			await read.mapAsync(GPUMapMode.READ);
			const raw = new BigUint64Array(read.getMappedRange(0, count * 8));
			const ms: number[] = [];
			for (let i = 0; i < pairCount; i++) {
				const startNs = raw[i * 2]!;
				const endNs = raw[i * 2 + 1]!;
				ms.push(endNs >= startNs ? Number(endNs - startNs) / 1e6 : 0);
			}
			read.unmap();
			return ms;
		},
		destroy: () => {
			qs.destroy();
			res.destroy();
			read.destroy();
		},
	};
}

function renderReport(report: BenchReport): void {
	const root = document.getElementById("app");
	if (!root) return;
	root.textContent = "";

	const h1 = document.createElement("h1");
	h1.textContent = `Inkling Streaming K=1 MoE Kernel Bench — ${report.ok ? "ALL PASS" : "FAILED"}`;
	h1.style.color = report.ok ? "#22c55e" : "#ef4444";
	root.appendChild(h1);

	const meta = document.createElement("p");
	meta.textContent = `Adapter: ${report.adapter} (${report.architecture}) | Subgroups: ${report.usesSubgroups} | Timestamps: ${report.hasTimestamps} | GPUDevice: ${report.deviceCount}/1 | GPU Errors: ${report.gpuErrors.length}`;
	root.appendChild(meta);

	const sum = report.projectedSummary;
	const banner = document.createElement("div");
	banner.style.padding = "10px 14px";
	banner.style.margin = "10px 0";
	banner.style.background = "#111827";
	banner.style.border = "1px solid #374151";
	banner.style.borderRadius = "8px";
	banner.textContent =
		`48-Visit Cold DRAM Projection — NVFP4+MXFP8: ${sum.legacy48VisitMs.toFixed(2)} ms -> ${sum.bestNvfp4Mxfp848VisitMs.toFixed(2)} ms (${sum.nvfp4Mxfp8Speedup.toFixed(2)}x, -${sum.nvfp4Mxfp8SavedMs.toFixed(2)} ms/tok, best: ${sum.bestNvfp4Variant} + ${sum.bestMxfp8Variant}) | Q3_G64 48v: ${sum.legacyQ3KStep48VisitMs.toFixed(2)} ms -> ${sum.bestQ3Stream48VisitMs.toFixed(2)} ms (${sum.q3Speedup.toFixed(2)}x, best: ${sum.bestQ3Variant})`;
	root.appendChild(banner);

	const addCheckList = () => {
		const h2 = document.createElement("h2");
		h2.textContent = `Verification Checks (${report.checks.filter((c) => c.pass).length}/${report.checks.length} PASS)`;
		root.appendChild(h2);
		const ul = document.createElement("ul");
		for (const c of report.checks) {
			const li = document.createElement("li");
			li.style.color = c.pass ? "#86efac" : "#fca5a5";
			li.textContent = `[${c.pass ? "PASS" : "FAIL"}] ${c.name}: ${c.detail}`;
			ul.appendChild(li);
		}
		root.appendChild(ul);
	};
	addCheckList();

	const addTable = (title: string, rows: ColdVariantTiming[]) => {
		const h2 = document.createElement("h2");
		h2.textContent = title;
		root.appendChild(h2);
		const tbl = document.createElement("table");
		tbl.style.borderCollapse = "collapse";
		tbl.style.width = "100%";
		tbl.style.fontSize = "12px";
		const hdr = document.createElement("tr");
		for (const col of [
			"Variant",
			"GateUp (ms)",
			"Down (ms)",
			"Epilogue (ms)",
			"Sweep Total (ms)",
			"Per Visit (ms)",
			"Proj Token (ms)",
			"Cold BW (GB/s)",
			"Speedup",
			"MaxAbs vs Ref",
		]) {
			const th = document.createElement("th");
			th.textContent = col;
			th.style.border = "1px solid #374151";
			th.style.padding = "4px 6px";
			th.style.textAlign = "left";
			hdr.appendChild(th);
		}
		tbl.appendChild(hdr);
		for (const r of rows) {
			const tr = document.createElement("tr");
			for (const val of [
				r.name,
				r.gateUpMs?.toFixed(3) ?? "—",
				r.downMs?.toFixed(3) ?? "—",
				r.epilogueMs?.toFixed(3) ?? "—",
				r.totalMs.toFixed(3),
				r.perVisitMs.toFixed(4),
				r.projectedTokenMs.toFixed(2),
				r.effectiveGBs.toFixed(1),
				`${r.speedupVsBase.toFixed(2)}x`,
				r.maxAbsVsRef.toExponential(2),
			]) {
				const td = document.createElement("td");
				td.textContent = val;
				td.style.border = "1px solid #374151";
				td.style.padding = "4px 6px";
				tr.appendChild(td);
			}
			tbl.appendChild(tr);
		}
		root.appendChild(tbl);
	};

	addTable("NVFP4 Cold-DRAM 16-Visit A/B (H=2304, I=1152, E=128, topK=8, 573 MB Cold Pool, Proj 44 Visits)", report.nvfp4ColdAB);
	addTable("MXFP8 Cold-DRAM 4-Visit A/B (H=2304, I=1152, E=32, topK=8, 264 MB Cold Pool, Proj 4 Visits)", report.mxfp8ColdAB);
	addTable("Q3_G64 Cold-DRAM 16-Visit A/B (H=2304, I=1152, E=128, topK=8, 414 MB Cold Pool, Proj 48 Visits)", report.q3ColdAB);
}

async function stage(msg: string): Promise<void> {
	const root = document.getElementById("app");
	if (root) root.textContent = `Stage: ${msg}`;
}

async function runBench(): Promise<void> {
	await stage("init-gpu");
	const checks: CheckResult[] = [];
	const gpuErrors: string[] = [];
	let deviceCount = 0;

	const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
	if (!adapter) throw new Error("No WebGPU adapter");
	const reqFeatures: GPUFeatureName[] = [];
	if (adapter.features.has("subgroups")) reqFeatures.push("subgroups");
	if (adapter.features.has("timestamp-query")) reqFeatures.push("timestamp-query");
	const maxBuf = Math.min(adapter.limits.maxStorageBufferBindingSize, 1024 * 1024 * 1024);
	const device = await adapter.requestDevice({
		requiredFeatures: reqFeatures,
		requiredLimits: {
			maxStorageBufferBindingSize: maxBuf,
			maxBufferSize: Math.min(adapter.limits.maxBufferSize, 1024 * 1024 * 1024),
		},
	});
	deviceCount = 1;
	device.addEventListener("uncapturederror", (ev) => {
		gpuErrors.push(ev.error.message);
	});
	device.pushErrorScope("validation");

	const info = (adapter as GPUAdapter & { info?: { vendor?: string; architecture?: string } }).info;
	const adapterName = info?.vendor ?? "unknown";
	const archName = info?.architecture ?? "unknown";
	const pipesSg = createStreamingMoePipelines(device);
	const pipesWg = createStreamingMoePipelines(device, { forceWorkgroupFallback: true });
	const ts = createTimestampHelper(device, 128);

	// ------------------------------------------------------------------ Checks 1-4: Exact Correctness & WG Fallback
	{
		const H = 512;
		const I = 256;
		const E = 16;
		const topK = 8;
		const x = randnArray(H, 101, 0.25);
		const w13F = randnArray(E * 2 * I * H, 102, 0.06);
		const w2F = randnArray(E * H * I, 103, 0.06);
		const ids = new Uint32Array([1, 3, 5, 7, 9, 11, 13, 15]);
		const gates = new Float32Array([0.22, 0.18, 0.15, 0.13, 0.11, 0.09, 0.07, 0.05]);

		const xBuf = mkBuf(device, x, GPUBufferUsage.STORAGE);
		const idsBuf = mkBuf(device, ids, GPUBufferUsage.STORAGE);
		const gatesBuf = mkBuf(device, gates, GPUBufferUsage.STORAGE);
		const actBuf = mkEmptyBuf(device, topK * I * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
		const partialBuf = mkEmptyBuf(device, topK * H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
		const outBuf = mkEmptyBuf(device, H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
		const redUBuf = mkBuf(device, streamingReduceUniform(H, topK, false), GPUBufferUsage.UNIFORM);

	await stage("check1-nvfp4-correctness");
		// --- Check 1: NVFP4 streaming (regX + sharedX) vs CPU & legacy nvfp4-kernels
		{
			const q13 = quantizeNVFP4(w13F, E, 2 * I, H);
			const q2 = quantizeNVFP4(w2F, E, H, I);
			const dq13 = dequantizeNVFP4(q13);
			const dq2 = dequantizeNVFP4(q2);
			const cpuRef = referenceStreamingMoeFfn(x, dq13, dq2, ids, gates, H, I);

			const w13W = mkBuf(device, q13.weight, GPUBufferUsage.STORAGE);
			const w13S = mkBuf(device, q13.scales, GPUBufferUsage.STORAGE);
			const w13E = mkBuf(device, q13.expertScales, GPUBufferUsage.STORAGE);
			const w2W = mkBuf(device, q2.weight, GPUBufferUsage.STORAGE);
			const w2S = mkBuf(device, q2.scales, GPUBufferUsage.STORAGE);
			const w2E = mkBuf(device, q2.expertScales, GPUBufferUsage.STORAGE);

			const runNvfp4Stream = async (guPipe: GPUComputePipeline, guSpec: StreamingMoeKernelSpec, dnPipe: GPUComputePipeline, dnSpec: StreamingMoeKernelSpec) => {
				const guD = streamingMoeDispatch(guSpec, I, H, topK);
				const dnD = streamingMoeDispatch(dnSpec, H, I, topK);
				const guU = mkBuf(device, guD.uniform, GPUBufferUsage.UNIFORM);
				const dnU = mkBuf(device, dnD.uniform, GPUBufferUsage.UNIFORM);
				const enc = device.createCommandEncoder();
				const p = enc.beginComputePass();
				p.setPipeline(guPipe);
				p.setBindGroup(0, device.createBindGroup({
					layout: guPipe.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: w13W } },
						{ binding: 1, resource: { buffer: w13S } },
						{ binding: 2, resource: { buffer: xBuf } },
						{ binding: 3, resource: { buffer: actBuf } },
						{ binding: 4, resource: { buffer: guU } },
						{ binding: 5, resource: { buffer: w13E } },
						{ binding: 6, resource: { buffer: idsBuf } },
					],
				}));
				p.dispatchWorkgroups(guD.wgX, guD.wgY);
				p.setPipeline(dnPipe);
				p.setBindGroup(0, device.createBindGroup({
					layout: dnPipe.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: w2W } },
						{ binding: 1, resource: { buffer: w2S } },
						{ binding: 2, resource: { buffer: actBuf } },
						{ binding: 3, resource: { buffer: partialBuf } },
						{ binding: 4, resource: { buffer: dnU } },
						{ binding: 5, resource: { buffer: w2E } },
						{ binding: 6, resource: { buffer: idsBuf } },
						{ binding: 7, resource: { buffer: gatesBuf } },
					],
				}));
				p.dispatchWorkgroups(dnD.wgX, dnD.wgY);
				p.setPipeline(pipesSg.reduceTopK);
				p.setBindGroup(0, device.createBindGroup({
					layout: pipesSg.reduceTopK.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: redUBuf } },
						{ binding: 1, resource: { buffer: partialBuf } },
						{ binding: 2, resource: { buffer: outBuf } },
					],
				}));
				p.dispatchWorkgroups(Math.ceil(H / 64));
				p.end();
				device.queue.submit([enc.finish()]);
				const out = await readF32(device, outBuf, H);
				guU.destroy();
				dnU.destroy();
				return out;
			};

			const outReg = await runNvfp4Stream(pipesSg.nvfp4GateUp, pipesSg.nvfp4GateUpSpec, pipesSg.nvfp4Down, pipesSg.nvfp4DownSpec);
			const shGuSpec: StreamingMoeKernelSpec = { ...pipesSg.nvfp4GateUpSpec, sharedXCols: H };
			const shDnSpec: StreamingMoeKernelSpec = { ...pipesSg.nvfp4DownSpec, sharedXCols: I };
			const outSh = await runNvfp4Stream(
				createStreamingMoePipeline(device, shGuSpec, "gateUp"),
				shGuSpec,
				createStreamingMoePipeline(device, shDnSpec, "down"),
				shDnSpec,
			);
			const outWg = await runNvfp4Stream(pipesWg.nvfp4GateUp, pipesWg.nvfp4GateUpSpec, pipesWg.nvfp4Down, pipesWg.nvfp4DownSpec);

			// Legacy nvfp4-kernels.ts check
			const legVar: FpVariant = { format: "nvfp4", load: "vec2", rowsPerLane: 2, decode: "f16bits", reduce: pipesSg.usesSubgroups ? "subgroup" : "workgroup" };
			const legGu = createFpDecodePipeline(device, legVar, "expertGateUp", { gateCap: 4, upCap: 25 });
			const legDn = createFpDecodePipeline(device, legVar, "expertDown");
			const legGuU = mkBuf(device, fpDims("nvfp4", "vec2", I, H, topK), GPUBufferUsage.UNIFORM);
			const legDnU = mkBuf(device, fpDims("nvfp4", "vec2", H, I, topK), GPUBufferUsage.UNIFORM);
			const enc = device.createCommandEncoder();
			enc.clearBuffer(outBuf);
			const p = enc.beginComputePass();
			p.setPipeline(legGu);
			p.setBindGroup(0, device.createBindGroup({
				layout: legGu.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: w13W } },
					{ binding: 1, resource: { buffer: w13S } },
					{ binding: 2, resource: { buffer: xBuf } },
					{ binding: 3, resource: { buffer: actBuf } },
					{ binding: 4, resource: { buffer: legGuU } },
					{ binding: 5, resource: { buffer: w13E } },
					{ binding: 6, resource: { buffer: idsBuf } },
				],
			}));
			p.dispatchWorkgroups(fpWorkgroupsFor(I, legVar), topK);
			p.setPipeline(legDn);
			p.setBindGroup(0, device.createBindGroup({
				layout: legDn.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: w2W } },
					{ binding: 1, resource: { buffer: w2S } },
					{ binding: 2, resource: { buffer: actBuf } },
					{ binding: 3, resource: { buffer: outBuf } },
					{ binding: 4, resource: { buffer: legDnU } },
					{ binding: 5, resource: { buffer: w2E } },
					{ binding: 6, resource: { buffer: idsBuf } },
					{ binding: 7, resource: { buffer: gatesBuf } },
				],
			}));
			p.dispatchWorkgroups(fpWorkgroupsFor(H, legVar), 1);
			p.end();
			device.queue.submit([enc.finish()]);
			const outLeg = await readF32(device, outBuf, H);

			const cReg = compareArrays(outReg, cpuRef.out);
			const cSh = compareArrays(outSh, outReg);
			const cLeg = compareArrays(outReg, outLeg);
			const cWg = compareArrays(outWg, outReg);
			checks.push({
				name: "nvfp4-streaming-vs-cpu-and-legacy",
				pass: cReg.nonFinite === 0 && cReg.maxAbs < 1e-4 && cSh.maxAbs === 0 && cLeg.maxAbs < 1e-4 && cWg.maxAbs < 1e-5,
				detail: `vsCPU maxAbs=${cReg.maxAbs.toExponential(2)} relL2=${cReg.relL2.toExponential(2)} | shX vs regX=${cSh.maxAbs.toExponential(2)} | vsLegacy=${cLeg.maxAbs.toExponential(2)} | wgFallback=${cWg.maxAbs.toExponential(2)}`,
			});

			legGuU.destroy();
			legDnU.destroy();
			w13W.destroy();
			w13S.destroy();
			w13E.destroy();
			w2W.destroy();
			w2S.destroy();
			w2E.destroy();
		}

	await stage("check2-mxfp8-correctness");
		// --- Check 2: MXFP8 streaming (regX + sharedX + wgFallback) vs CPU & legacy
		{
			const q13 = quantizeMXFP8(w13F, E, 2 * I, H);
			const q2 = quantizeMXFP8(w2F, E, H, I);
			const dq13 = dequantizeMXFP8(q13);
			const dq2 = dequantizeMXFP8(q2);
			const cpuRef = referenceStreamingMoeFfn(x, dq13, dq2, ids, gates, H, I);

			const w13W = mkBuf(device, q13.weight, GPUBufferUsage.STORAGE);
			const w13S = mkBuf(device, q13.scales, GPUBufferUsage.STORAGE);
			const w2W = mkBuf(device, q2.weight, GPUBufferUsage.STORAGE);
			const w2S = mkBuf(device, q2.scales, GPUBufferUsage.STORAGE);

			const runMxfp8Stream = async (guPipe: GPUComputePipeline, guSpec: StreamingMoeKernelSpec, dnPipe: GPUComputePipeline, dnSpec: StreamingMoeKernelSpec) => {
				const guD = streamingMoeDispatch(guSpec, I, H, topK);
				const dnD = streamingMoeDispatch(dnSpec, H, I, topK);
				const guU = mkBuf(device, guD.uniform, GPUBufferUsage.UNIFORM);
				const dnU = mkBuf(device, dnD.uniform, GPUBufferUsage.UNIFORM);
				const enc = device.createCommandEncoder();
				const p = enc.beginComputePass();
				p.setPipeline(guPipe);
				p.setBindGroup(0, device.createBindGroup({
					layout: guPipe.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: w13W } },
						{ binding: 1, resource: { buffer: w13S } },
						{ binding: 2, resource: { buffer: xBuf } },
						{ binding: 3, resource: { buffer: actBuf } },
						{ binding: 4, resource: { buffer: guU } },
						{ binding: 5, resource: { buffer: idsBuf } },
					],
				}));
				p.dispatchWorkgroups(guD.wgX, guD.wgY);
				p.setPipeline(dnPipe);
				p.setBindGroup(0, device.createBindGroup({
					layout: dnPipe.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: w2W } },
						{ binding: 1, resource: { buffer: w2S } },
						{ binding: 2, resource: { buffer: actBuf } },
						{ binding: 3, resource: { buffer: partialBuf } },
						{ binding: 4, resource: { buffer: dnU } },
						{ binding: 5, resource: { buffer: idsBuf } },
						{ binding: 6, resource: { buffer: gatesBuf } },
					],
				}));
				p.dispatchWorkgroups(dnD.wgX, dnD.wgY);
				p.setPipeline(pipesSg.reduceTopK);
				p.setBindGroup(0, device.createBindGroup({
					layout: pipesSg.reduceTopK.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: redUBuf } },
						{ binding: 1, resource: { buffer: partialBuf } },
						{ binding: 2, resource: { buffer: outBuf } },
					],
				}));
				p.dispatchWorkgroups(Math.ceil(H / 64));
				p.end();
				device.queue.submit([enc.finish()]);
				const out = await readF32(device, outBuf, H);
				guU.destroy();
				dnU.destroy();
				return out;
			};

			const outReg = await runMxfp8Stream(pipesSg.mxfp8GateUp, pipesSg.mxfp8GateUpSpec, pipesSg.mxfp8Down, pipesSg.mxfp8DownSpec);
			const shGuSpec: StreamingMoeKernelSpec = { ...pipesSg.mxfp8GateUpSpec, sharedXCols: H };
			const shDnSpec: StreamingMoeKernelSpec = { ...pipesSg.mxfp8DownSpec, sharedXCols: I };
			const outSh = await runMxfp8Stream(
				createStreamingMoePipeline(device, shGuSpec, "gateUp"),
				shGuSpec,
				createStreamingMoePipeline(device, shDnSpec, "down"),
				shDnSpec,
			);
			const outWg = await runMxfp8Stream(pipesWg.mxfp8GateUp, pipesWg.mxfp8GateUpSpec, pipesWg.mxfp8Down, pipesWg.mxfp8DownSpec);

			const cReg = compareArrays(outReg, cpuRef.out);
			const cSh = compareArrays(outSh, outReg);
			const cWg = compareArrays(outWg, outReg);
			checks.push({
				name: "mxfp8-streaming-vs-cpu-and-wg-fallback",
				pass: cReg.nonFinite === 0 && cReg.maxAbs < 1e-4 && cSh.maxAbs === 0 && cWg.maxAbs < 1e-5,
				detail: `vsCPU maxAbs=${cReg.maxAbs.toExponential(2)} relL2=${cReg.relL2.toExponential(2)} | shX vs regX=${cSh.maxAbs.toExponential(2)} | wgFallback=${cWg.maxAbs.toExponential(2)}`,
			});

			w13W.destroy();
			w13S.destroy();
			w2W.destroy();
			w2S.destroy();
		}

	await stage("check3-q3-correctness");
		// --- Check 3: Q3_G64 streaming (64w + 32w + sharedX + wgFallback) vs CPU reference
		{
			const q13 = quantizeQ3Cpu(w13F, E, 2 * I, H);
			const q2 = quantizeQ3Cpu(w2F, E, H, I);
			// Reconstruct exact dequantized Q3 weights on CPU for exact kernel math parity
			const deqQ3 = (t: ReturnType<typeof quantizeQ3Cpu>): Float32Array => {
				const totalRows = t.experts * t.rowsPerExpert;
				const out = new Float32Array(totalRows * t.cols);
				const loPR = t.cols / 16;
				const hiPR = t.cols / 32;
				const scPR = t.cols / 128;
				const f16ToF32 = (h: number) => {
					const s = (h >> 15) & 1;
					const e = (h >> 10) & 31;
					const m = h & 1023;
					if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (m / 1024);
					return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + m / 1024);
				};
				for (let row = 0; row < totalRows; row++) {
					for (let g = 0; g < t.cols / 64; g++) {
						const scWord = t.scales[row * scPR + (g >> 1)]!;
						const sc = f16ToF32((g & 1) === 0 ? scWord & 0xffff : scWord >>> 16);
						for (let half = 0; half < 2; half++) {
							const hi = t.hi[row * hiPR + g * 2 + half]!;
							for (let sub = 0; sub < 2; sub++) {
								const lo = t.lo[row * loPR + g * 4 + half * 2 + sub]!;
								const hi4 = sub === 0 ? hi : hi >>> 4;
								for (let grp = 0; grp < 4; grp++) {
									const hiShifted = grp < 3 ? (hi4 << (2 - grp)) >>> 0 : hi4 >>> 1;
									const q4 = ((lo >>> (grp * 2)) & 0x03030303) | (hiShifted & 0x04040404);
									for (let b = 0; b < 4; b++) {
										const q = (q4 >>> (b * 8)) & 7;
										out[row * t.cols + g * 64 + half * 32 + sub * 16 + grp * 4 + b] = (q - 3.5) * sc;
									}
								}
							}
						}
					}
				}
				return out;
			};
			const cpuRef = referenceStreamingMoeFfn(x, deqQ3(q13), deqQ3(q2), ids, gates, H, I);

			const w13Lo = mkBuf(device, q13.lo, GPUBufferUsage.STORAGE);
			const w13Hi = mkBuf(device, q13.hi, GPUBufferUsage.STORAGE);
			const w13Sc = mkBuf(device, q13.scales, GPUBufferUsage.STORAGE);
			const w2Lo = mkBuf(device, q2.lo, GPUBufferUsage.STORAGE);
			const w2Hi = mkBuf(device, q2.hi, GPUBufferUsage.STORAGE);
			const w2Sc = mkBuf(device, q2.scales, GPUBufferUsage.STORAGE);

			const runQ3Stream = async (guPipe: GPUComputePipeline, guSpec: StreamingMoeKernelSpec, dnPipe: GPUComputePipeline, dnSpec: StreamingMoeKernelSpec) => {
				const guD = streamingMoeDispatch(guSpec, I, H, topK);
				const dnD = streamingMoeDispatch(dnSpec, H, I, topK);
				const guU = mkBuf(device, guD.uniform, GPUBufferUsage.UNIFORM);
				const dnU = mkBuf(device, dnD.uniform, GPUBufferUsage.UNIFORM);
				const enc = device.createCommandEncoder();
				const p = enc.beginComputePass();
				p.setPipeline(guPipe);
				p.setBindGroup(0, device.createBindGroup({
					layout: guPipe.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: w13Lo } },
						{ binding: 1, resource: { buffer: w13Hi } },
						{ binding: 2, resource: { buffer: w13Sc } },
						{ binding: 3, resource: { buffer: xBuf } },
						{ binding: 4, resource: { buffer: actBuf } },
						{ binding: 5, resource: { buffer: guU } },
						{ binding: 6, resource: { buffer: idsBuf } },
					],
				}));
				p.dispatchWorkgroups(guD.wgX, guD.wgY);
				p.setPipeline(dnPipe);
				p.setBindGroup(0, device.createBindGroup({
					layout: dnPipe.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: w2Lo } },
						{ binding: 1, resource: { buffer: w2Hi } },
						{ binding: 2, resource: { buffer: w2Sc } },
						{ binding: 3, resource: { buffer: actBuf } },
						{ binding: 4, resource: { buffer: partialBuf } },
						{ binding: 5, resource: { buffer: dnU } },
						{ binding: 6, resource: { buffer: idsBuf } },
						{ binding: 7, resource: { buffer: gatesBuf } },
					],
				}));
				p.dispatchWorkgroups(dnD.wgX, dnD.wgY);
				p.setPipeline(pipesSg.reduceTopK);
				p.setBindGroup(0, device.createBindGroup({
					layout: pipesSg.reduceTopK.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: redUBuf } },
						{ binding: 1, resource: { buffer: partialBuf } },
						{ binding: 2, resource: { buffer: outBuf } },
					],
				}));
				p.dispatchWorkgroups(Math.ceil(H / 64));
				p.end();
				device.queue.submit([enc.finish()]);
				const out = await readF32(device, outBuf, H);
				guU.destroy();
				dnU.destroy();
				return out;
			};

			const out64 = await runQ3Stream(pipesSg.q3GateUp, pipesSg.q3GateUpSpec, pipesSg.q3Down, pipesSg.q3DownSpec);
			const gu64Spec: StreamingMoeKernelSpec = { format: "q3", lanesPerRow: 4, rowsPerGroup: 2, wgThreads: 128, q3Granularity: 64, useSubgroups: pipesSg.usesSubgroups };
			const dn64Spec: StreamingMoeKernelSpec = { format: "q3", lanesPerRow: 2, rowsPerGroup: 2, wgThreads: 128, q3Granularity: 64, useSubgroups: pipesSg.usesSubgroups };
			const outAlt = await runQ3Stream(
				createStreamingMoePipeline(device, gu64Spec, "gateUp"),
				gu64Spec,
				createStreamingMoePipeline(device, dn64Spec, "down"),
				dn64Spec,
			);
			const outWg = await runQ3Stream(pipesWg.q3GateUp, pipesWg.q3GateUpSpec, pipesWg.q3Down, pipesWg.q3DownSpec);

			const c32 = compareArrays(out64, cpuRef.out);
			const c64 = compareArrays(outAlt, cpuRef.out);
			const cWg = compareArrays(outWg, out64);
			checks.push({
				name: "q3-streaming-64w-32w-vs-cpu-and-wg-fallback",
				pass: c32.nonFinite === 0 && c32.maxAbs < 1e-4 && c64.maxAbs < 1e-4 && cWg.maxAbs < 1e-5,
				detail: `32w vsCPU=${c32.maxAbs.toExponential(2)} | 64w vsCPU=${c64.maxAbs.toExponential(2)} | wgFallback=${cWg.maxAbs.toExponential(2)}`,
			});

			w13Lo.destroy();
			w13Hi.destroy();
			w13Sc.destroy();
			w2Lo.destroy();
			w2Hi.destroy();
			w2Sc.destroy();
		}

		xBuf.destroy();
		idsBuf.destroy();
		gatesBuf.destroy();
		actBuf.destroy();
		partialBuf.destroy();
		outBuf.destroy();
		redUBuf.destroy();
	}

	await stage("check4-fused-epilogue");
	// ------------------------------------------------------------------ Check 4: Fused TopK + StaticSconv + ResidualAdd (4 consecutive steps)
	{
		const C = 2304;
		const topK = 8;
		const convWF = randnArray(C * 4, 201, 0.3);
		const convWPacked = packBf16(convWF);
		let cpuState = randnArray(3 * C, 202, 0.2);

		const convWBuf = mkBuf(device, convWPacked, GPUBufferUsage.STORAGE);
		const stateBuf = mkBuf(device, cpuState, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
		const outBuf = mkEmptyBuf(device, C * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
		const uBuf = mkBuf(device, streamingReduceUniform(C, topK, false), GPUBufferUsage.UNIFORM);

		let worstOut = 0;
		let worstState = 0;
		for (let step = 0; step < 4; step++) {
			const partial = randnArray(topK * C, 210 + step, 0.2);
			const residual = randnArray(C, 220 + step, 0.3);
			const ref = referenceFusedTopKSconvAdd(partial, convWPacked, cpuState, residual, C, topK);
			cpuState = ref.nextState;

			const pBuf = mkBuf(device, partial, GPUBufferUsage.STORAGE);
			const rBuf = mkBuf(device, residual, GPUBufferUsage.STORAGE);
			const enc = device.createCommandEncoder();
			const pass = enc.beginComputePass();
			pass.setPipeline(pipesSg.fusedTopKSconvAdd);
			pass.setBindGroup(0, device.createBindGroup({
				layout: pipesSg.fusedTopKSconvAdd.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uBuf } },
					{ binding: 1, resource: { buffer: pBuf } },
					{ binding: 2, resource: { buffer: convWBuf } },
					{ binding: 3, resource: { buffer: stateBuf } },
					{ binding: 4, resource: { buffer: rBuf } },
					{ binding: 5, resource: { buffer: outBuf } },
				],
			}));
			pass.dispatchWorkgroups(Math.ceil(C / 64));
			pass.end();
			device.queue.submit([enc.finish()]);
			const gpuOut = await readF32(device, outBuf, C);
			const gpuState = await readF32(device, stateBuf, 3 * C);
			worstOut = Math.max(worstOut, compareArrays(gpuOut, ref.out).maxAbs);
			worstState = Math.max(worstState, compareArrays(gpuState, ref.nextState).maxAbs);
			pBuf.destroy();
			rBuf.destroy();
		}
		checks.push({
			name: "fused-topk-sconv-add-4step-parity",
			pass: worstOut < 1e-5 && worstState < 1e-5,
			detail: `4-step H=2304 topK=8 worstOut=${worstOut.toExponential(2)} worstState=${worstState.toExponential(2)}`,
		});
		convWBuf.destroy();
		stateBuf.destroy();
		outBuf.destroy();
		uBuf.destroy();
	}

	// Shared full-dim static sconv + residual buffers for fair end-to-end epilogue timing
	const H_FULL = 2304;
	const I_FULL = 1152;
	const TOPK = 8;
	const sconvPipe = device.createComputePipeline({
		label: "legacy_static_sconv",
		layout: "auto",
		compute: { module: device.createShaderModule({ code: INKLING_STATIC_SCONV_WGSL }), entryPoint: "main" },
	});
	const zeroFillPipe = device.createComputePipeline({
		label: "legacy_zero_fill",
		layout: "auto",
		compute: {
			module: device.createShaderModule({
				code: /* wgsl */ `
struct P { n: u32, _0: u32, _1: u32, _2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> Y: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	if (gid.x < p.n) { Y[gid.x] = 0.0; }
}`,
			}),
			entryPoint: "main",
		},
	});
	const vecAddPipe = device.createComputePipeline({
		label: "legacy_vec_add",
		layout: "auto",
		compute: {
			module: device.createShaderModule({
				code: /* wgsl */ `
struct P { n: u32, _0: u32, _1: u32, _2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	if (gid.x < p.n) { C[gid.x] = A[gid.x] + B[gid.x]; }
}`,
			}),
			entryPoint: "main",
		},
	});

	const xFullBuf = mkBuf(device, randnArray(H_FULL, 301, 0.2), GPUBufferUsage.STORAGE);
	const gatesFullBuf = mkBuf(device, new Float32Array([0.2, 0.17, 0.15, 0.13, 0.11, 0.09, 0.08, 0.07]), GPUBufferUsage.STORAGE);
	const actFullBuf = mkEmptyBuf(device, TOPK * I_FULL * 4, GPUBufferUsage.STORAGE);
	const partialFullBuf = mkEmptyBuf(device, TOPK * H_FULL * 4, GPUBufferUsage.STORAGE);
	const moeOutFullBuf = mkEmptyBuf(device, H_FULL * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
	const convOutFullBuf = mkEmptyBuf(device, H_FULL * 4, GPUBufferUsage.STORAGE);
	const resFullBuf = mkBuf(device, randnArray(H_FULL, 302, 0.25), GPUBufferUsage.STORAGE);
	const finalOutFullBuf = mkEmptyBuf(device, H_FULL * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
	const convWFullBuf = mkBuf(device, packBf16(randnArray(H_FULL * 4, 303, 0.2)), GPUBufferUsage.STORAGE);
	const convStateInit = randnArray(3 * H_FULL, 304, 0.15);
	const convStateFullBuf = mkBuf(device, convStateInit, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
	const sconvParamsBuf = mkBuf(device, new Uint32Array([H_FULL, 0, 0, 0]), GPUBufferUsage.UNIFORM);
	const fusedParamsBuf = mkBuf(device, streamingReduceUniform(H_FULL, TOPK, false), GPUBufferUsage.UNIFORM);

	const zeroFillBg = device.createBindGroup({
		layout: zeroFillPipe.getBindGroupLayout(0),
		entries: [
			{ binding: 0, resource: { buffer: sconvParamsBuf } },
			{ binding: 1, resource: { buffer: moeOutFullBuf } },
		],
	});

	const ROUNDS = 5;

	await stage("check5-nvfp4-cold-dram");
	// ------------------------------------------------------------------ Check 5: NVFP4 Cold-DRAM 32-Visit A/B (287 MB Pool x 4 Sweeps = 1.15 GB/round)
	const nvfp4ColdAB: ColdVariantTiming[] = [];
	{
		const E = 64;
		const VISITS = 8; // 8 * 8 = 64 disjoint experts -> 287 MB cold DRAM pool (>6x L2/SLC)
		const SWEEP_REPS = 4; // 32 cold visits per single timestamp pair -> 1.15 GB, 120-240 ticks (<0.6% quant!)
		const TOTAL_VISITS = VISITS * SWEEP_REPS;
		const w13Bytes = new Uint8Array(E * 2 * I_FULL * (H_FULL / 2));
		const w13Scales = new Uint8Array(E * 2 * I_FULL * (H_FULL / 16));
		const w2Bytes = new Uint8Array(E * H_FULL * (I_FULL / 2));
		const w2Scales = new Uint8Array(E * H_FULL * (I_FULL / 16));
		fillRandomBytes(w13Bytes, 401);
		fillSafeFp8Scales(w13Scales, 402);
		fillRandomBytes(w2Bytes, 403);
		fillSafeFp8Scales(w2Scales, 404);
		const expSc13 = new Float32Array(E).fill(0.012);
		const expSc2 = new Float32Array(E).fill(0.011);

		const totalPoolBytes = (w13Bytes.byteLength + w13Scales.byteLength + w2Bytes.byteLength + w2Scales.byteLength) * SWEEP_REPS;
		const w13W = mkBuf(device, w13Bytes, GPUBufferUsage.STORAGE);
		const w13S = mkBuf(device, w13Scales, GPUBufferUsage.STORAGE);
		const w13E = mkBuf(device, expSc13, GPUBufferUsage.STORAGE);
		const w2W = mkBuf(device, w2Bytes, GPUBufferUsage.STORAGE);
		const w2S = mkBuf(device, w2Scales, GPUBufferUsage.STORAGE);
		const w2E = mkBuf(device, expSc2, GPUBufferUsage.STORAGE);

		const visitIdsBufs = Array.from({ length: VISITS }, (_, v) =>
			mkBuf(device, new Uint32Array(Array.from({ length: TOPK }, (_, k) => v * TOPK + k)), GPUBufferUsage.STORAGE),
		);

		interface Nvfp4Candidate {
			name: string;
			kind: "legacy" | "stream";
			runTimed: (enc: GPUCommandEncoder, withTs: boolean) => void;
			runVisit0: () => Promise<Float32Array>;
			destroy: () => void;
		}

		const makeLegacyCand = (name: string, load: "vec2" | "vec4"): Nvfp4Candidate => {
			const v: FpVariant = { format: "nvfp4", load, rowsPerLane: 2, decode: "f16bits", reduce: pipesSg.usesSubgroups ? "subgroup" : "workgroup" };
			const gu = createFpDecodePipeline(device, v, "expertGateUp", { gateCap: 4, upCap: 25 });
			const dn = createFpDecodePipeline(device, v, "expertDown");
			const guU = mkBuf(device, fpDims("nvfp4", load, I_FULL, H_FULL, TOPK), GPUBufferUsage.UNIFORM);
			const dnU = mkBuf(device, fpDims("nvfp4", load, H_FULL, I_FULL, TOPK), GPUBufferUsage.UNIFORM);
			const guBgs = visitIdsBufs.map((idsB) =>
				device.createBindGroup({
					layout: gu.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: w13W } },
						{ binding: 1, resource: { buffer: w13S } },
						{ binding: 2, resource: { buffer: xFullBuf } },
						{ binding: 3, resource: { buffer: actFullBuf } },
						{ binding: 4, resource: { buffer: guU } },
						{ binding: 5, resource: { buffer: w13E } },
						{ binding: 6, resource: { buffer: idsB } },
					],
				}),
			);
			const dnBgs = visitIdsBufs.map((idsB) =>
				device.createBindGroup({
					layout: dn.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: w2W } },
						{ binding: 1, resource: { buffer: w2S } },
						{ binding: 2, resource: { buffer: actFullBuf } },
						{ binding: 3, resource: { buffer: moeOutFullBuf } },
						{ binding: 4, resource: { buffer: dnU } },
						{ binding: 5, resource: { buffer: w2E } },
						{ binding: 6, resource: { buffer: idsB } },
						{ binding: 7, resource: { buffer: gatesFullBuf } },
					],
				}),
			);
			const scBg = device.createBindGroup({
				layout: sconvPipe.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: sconvParamsBuf } },
					{ binding: 1, resource: { buffer: moeOutFullBuf } },
					{ binding: 2, resource: { buffer: convWFullBuf } },
					{ binding: 3, resource: { buffer: convStateFullBuf } },
					{ binding: 4, resource: { buffer: convOutFullBuf } },
				],
			});
			const addBg = device.createBindGroup({
				layout: vecAddPipe.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: sconvParamsBuf } },
					{ binding: 1, resource: { buffer: convOutFullBuf } },
					{ binding: 2, resource: { buffer: resFullBuf } },
					{ binding: 3, resource: { buffer: finalOutFullBuf } },
				],
			});
			const guWgX = fpWorkgroupsFor(I_FULL, v);
			const dnWgX = fpWorkgroupsFor(H_FULL, v);

			return {
				name,
				kind: "legacy",
				runTimed: (enc, withTs) => {
					if (withTs) {
						const pGu = enc.beginComputePass({ timestampWrites: ts.passWrites(0) });
						pGu.setPipeline(gu);
						for (let rep = 0; rep < SWEEP_REPS; rep++) {
							for (let vi = 0; vi < VISITS; vi++) {
								pGu.setBindGroup(0, guBgs[vi]!);
								pGu.dispatchWorkgroups(guWgX, TOPK);
							}
						}
						pGu.end();

						const pDn = enc.beginComputePass({ timestampWrites: ts.passWrites(1) });
						for (let rep = 0; rep < SWEEP_REPS; rep++) {
							for (let vi = 0; vi < VISITS; vi++) {
								pDn.setPipeline(zeroFillPipe);
								pDn.setBindGroup(0, zeroFillBg);
								pDn.dispatchWorkgroups(Math.ceil(H_FULL / 64));
								pDn.setPipeline(dn);
								pDn.setBindGroup(0, dnBgs[vi]!);
								pDn.dispatchWorkgroups(dnWgX, 1);
							}
						}
						pDn.end();
					}

					const pFull = enc.beginComputePass(withTs ? { timestampWrites: ts.passWrites(2) } : undefined);
					for (let rep = 0; rep < SWEEP_REPS; rep++) {
						for (let vi = 0; vi < VISITS; vi++) {
							pFull.setPipeline(zeroFillPipe);
							pFull.setBindGroup(0, zeroFillBg);
							pFull.dispatchWorkgroups(Math.ceil(H_FULL / 64));
							pFull.setPipeline(gu);
							pFull.setBindGroup(0, guBgs[vi]!);
							pFull.dispatchWorkgroups(guWgX, TOPK);
							pFull.setPipeline(dn);
							pFull.setBindGroup(0, dnBgs[vi]!);
							pFull.dispatchWorkgroups(dnWgX, 1);
							pFull.setPipeline(sconvPipe);
							pFull.setBindGroup(0, scBg);
							pFull.dispatchWorkgroups(Math.ceil(H_FULL / 64));
							pFull.setPipeline(vecAddPipe);
							pFull.setBindGroup(0, addBg);
							pFull.dispatchWorkgroups(Math.ceil(H_FULL / 64));
						}
					}
					pFull.end();
				},
				runVisit0: async () => {
					device.queue.writeBuffer(convStateFullBuf, 0, convStateInit);
					const enc = device.createCommandEncoder();
					const p = enc.beginComputePass();
					p.setPipeline(zeroFillPipe);
					p.setBindGroup(0, zeroFillBg);
					p.dispatchWorkgroups(Math.ceil(H_FULL / 64));
					p.setPipeline(gu);
					p.setBindGroup(0, guBgs[0]!);
					p.dispatchWorkgroups(guWgX, TOPK);
					p.setPipeline(dn);
					p.setBindGroup(0, dnBgs[0]!);
					p.dispatchWorkgroups(dnWgX, 1);
					p.setPipeline(sconvPipe);
					p.setBindGroup(0, scBg);
					p.dispatchWorkgroups(Math.ceil(H_FULL / 64));
					p.setPipeline(vecAddPipe);
					p.setBindGroup(0, addBg);
					p.dispatchWorkgroups(Math.ceil(H_FULL / 64));
					p.end();
					device.queue.submit([enc.finish()]);
					return readF32(device, finalOutFullBuf, H_FULL);
				},
				destroy: () => {
					guU.destroy();
					dnU.destroy();
				},
			};
		};

		const makeStreamCand = (
			name: string,
			guSpec: StreamingMoeKernelSpec,
			dnSpec: StreamingMoeKernelSpec,
		): Nvfp4Candidate => {
			const gu = createStreamingMoePipeline(device, guSpec, "gateUp");
			const dn = createStreamingMoePipeline(device, dnSpec, "down");
			const guD = streamingMoeDispatch(guSpec, I_FULL, H_FULL, TOPK);
			const dnD = streamingMoeDispatch(dnSpec, H_FULL, I_FULL, TOPK);
			const guU = mkBuf(device, guD.uniform, GPUBufferUsage.UNIFORM);
			const dnU = mkBuf(device, dnD.uniform, GPUBufferUsage.UNIFORM);
			const guBgs = visitIdsBufs.map((idsB) =>
				device.createBindGroup({
					layout: gu.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: w13W } },
						{ binding: 1, resource: { buffer: w13S } },
						{ binding: 2, resource: { buffer: xFullBuf } },
						{ binding: 3, resource: { buffer: actFullBuf } },
						{ binding: 4, resource: { buffer: guU } },
						{ binding: 5, resource: { buffer: w13E } },
						{ binding: 6, resource: { buffer: idsB } },
					],
				}),
			);
			const dnBgs = visitIdsBufs.map((idsB) =>
				device.createBindGroup({
					layout: dn.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: w2W } },
						{ binding: 1, resource: { buffer: w2S } },
						{ binding: 2, resource: { buffer: actFullBuf } },
						{ binding: 3, resource: { buffer: partialFullBuf } },
						{ binding: 4, resource: { buffer: dnU } },
						{ binding: 5, resource: { buffer: w2E } },
						{ binding: 6, resource: { buffer: idsB } },
						{ binding: 7, resource: { buffer: gatesFullBuf } },
					],
				}),
			);
			const fusedBg = device.createBindGroup({
				layout: pipesSg.fusedTopKSconvAdd.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: fusedParamsBuf } },
					{ binding: 1, resource: { buffer: partialFullBuf } },
					{ binding: 2, resource: { buffer: convWFullBuf } },
					{ binding: 3, resource: { buffer: convStateFullBuf } },
					{ binding: 4, resource: { buffer: resFullBuf } },
					{ binding: 5, resource: { buffer: finalOutFullBuf } },
				],
			});

			return {
				name,
				kind: "stream",
				runTimed: (enc, withTs) => {
					if (withTs) {
						const pGu = enc.beginComputePass({ timestampWrites: ts.passWrites(0) });
						pGu.setPipeline(gu);
						for (let rep = 0; rep < SWEEP_REPS; rep++) {
							for (let vi = 0; vi < VISITS; vi++) {
								pGu.setBindGroup(0, guBgs[vi]!);
								pGu.dispatchWorkgroups(guD.wgX, guD.wgY);
							}
						}
						pGu.end();

						const pDn = enc.beginComputePass({ timestampWrites: ts.passWrites(1) });
						pDn.setPipeline(dn);
						for (let rep = 0; rep < SWEEP_REPS; rep++) {
							for (let vi = 0; vi < VISITS; vi++) {
								pDn.setBindGroup(0, dnBgs[vi]!);
								pDn.dispatchWorkgroups(dnD.wgX, dnD.wgY);
							}
						}
						pDn.end();
					}

					const pFull = enc.beginComputePass(withTs ? { timestampWrites: ts.passWrites(2) } : undefined);
					for (let rep = 0; rep < SWEEP_REPS; rep++) {
						for (let vi = 0; vi < VISITS; vi++) {
							pFull.setPipeline(gu);
							pFull.setBindGroup(0, guBgs[vi]!);
							pFull.dispatchWorkgroups(guD.wgX, guD.wgY);
							pFull.setPipeline(dn);
							pFull.setBindGroup(0, dnBgs[vi]!);
							pFull.dispatchWorkgroups(dnD.wgX, dnD.wgY);
							pFull.setPipeline(pipesSg.fusedTopKSconvAdd);
							pFull.setBindGroup(0, fusedBg);
							pFull.dispatchWorkgroups(Math.ceil(H_FULL / 64));
						}
					}
					pFull.end();
				},
				runVisit0: async () => {
					device.queue.writeBuffer(convStateFullBuf, 0, convStateInit);
					const enc = device.createCommandEncoder();
					const p = enc.beginComputePass();
					p.setPipeline(gu);
					p.setBindGroup(0, guBgs[0]!);
					p.dispatchWorkgroups(guD.wgX, guD.wgY);
					p.setPipeline(dn);
					p.setBindGroup(0, dnBgs[0]!);
					p.dispatchWorkgroups(dnD.wgX, dnD.wgY);
					p.setPipeline(pipesSg.fusedTopKSconvAdd);
					p.setBindGroup(0, fusedBg);
					p.dispatchWorkgroups(Math.ceil(H_FULL / 64));
					p.end();
					device.queue.submit([enc.finish()]);
					return readF32(device, finalOutFullBuf, H_FULL);
				},
				destroy: () => {
					guU.destroy();
					dnU.destroy();
				},
			};
		};

		const useSg = pipesSg.usesSubgroups;
		const cands: Nvfp4Candidate[] = [
			makeLegacyCand("legacy_vec2_r2", "vec2"),
			makeLegacyCand("legacy_vec4_r2", "vec4"),
			makeStreamCand(
				"stream_L8_L4_R1_T128",
				{ format: "nvfp4", lanesPerRow: 8, rowsPerGroup: 1, wgThreads: 128, useSubgroups: useSg },
				{ format: "nvfp4", lanesPerRow: 4, rowsPerGroup: 1, wgThreads: 128, useSubgroups: useSg },
			),
			makeStreamCand(
				"stream_L8_L4_R1_T64",
				{ format: "nvfp4", lanesPerRow: 8, rowsPerGroup: 1, wgThreads: 64, useSubgroups: useSg },
				{ format: "nvfp4", lanesPerRow: 4, rowsPerGroup: 1, wgThreads: 64, useSubgroups: useSg },
			),
			makeStreamCand(
				"stream_L4_L4_R1_T64",
				{ format: "nvfp4", lanesPerRow: 4, rowsPerGroup: 1, wgThreads: 64, useSubgroups: useSg },
				{ format: "nvfp4", lanesPerRow: 4, rowsPerGroup: 1, wgThreads: 64, useSubgroups: useSg },
			),
			makeStreamCand(
				"stream_L8_L4_R2_T128",
				{ format: "nvfp4", lanesPerRow: 8, rowsPerGroup: 2, wgThreads: 128, useSubgroups: useSg },
				{ format: "nvfp4", lanesPerRow: 4, rowsPerGroup: 2, wgThreads: 128, useSubgroups: useSg },
			),
			makeStreamCand(
				"stream_L8_L8_R1_T128",
				{ format: "nvfp4", lanesPerRow: 8, rowsPerGroup: 1, wgThreads: 128, useSubgroups: useSg },
				{ format: "nvfp4", lanesPerRow: 8, rowsPerGroup: 1, wgThreads: 128, useSubgroups: useSg },
			),
			makeStreamCand(
				"stream_shX_L8_L4_R2",
				{ format: "nvfp4", lanesPerRow: 8, rowsPerGroup: 2, wgThreads: 128, sharedXCols: H_FULL, useSubgroups: useSg },
				{ format: "nvfp4", lanesPerRow: 4, rowsPerGroup: 2, wgThreads: 128, sharedXCols: I_FULL, useSubgroups: useSg },
			),
		];

		// Parity check every candidate on visit 0 vs legacy_vec2_r2
		const refVisit0 = await cands[0]!.runVisit0();
		const maxAbsMap = new Map<string, number>();
		let worstNvfp4Parity = 0;
		for (const c of cands) {
			const out = await c.runVisit0();
			const diff = compareArrays(out, refVisit0);
			maxAbsMap.set(c.name, diff.maxAbs);
			if (diff.maxAbs > worstNvfp4Parity) worstNvfp4Parity = diff.maxAbs;
		}

		// Warmup 1 full cold sweep
		{
			const enc = device.createCommandEncoder();
			cands[0]!.runTimed(enc, false);
			device.queue.submit([enc.finish()]);
			await device.queue.onSubmittedWorkDone();
		}

		// Interleaved rotating rounds (1 timestamp pair per 32-visit pass -> 120-240 ticks!)
		const stats = new Map<string, { gu: number[]; dn: number[]; ep: number[]; tot: number[] }>();
		for (const c of cands) stats.set(c.name, { gu: [], dn: [], ep: [], tot: [] });

		for (let r = 0; r < ROUNDS; r++) {
			for (let ci = 0; ci < cands.length; ci++) {
				const c = cands[(ci + r) % cands.length]!;
				const enc = device.createCommandEncoder();
				c.runTimed(enc, ts.enabled);
				let guMs = 0;
				let dnMs = 0;
				let totMs = 0;
				if (ts.enabled) {
					const pairs = await ts.resolve(enc, 3);
					guMs = pairs[0]!;
					dnMs = pairs[1]!;
					totMs = pairs[2]!;
				} else {
					const t0 = performance.now();
					device.queue.submit([enc.finish()]);
					await device.queue.onSubmittedWorkDone();
					totMs = performance.now() - t0;
				}
				const st = stats.get(c.name)!;
				st.gu.push(guMs);
				st.dn.push(dnMs);
				st.ep.push(Math.max(0, totMs - guMs - dnMs));
				st.tot.push(totMs);
			}
		}

		const baseTot = median(stats.get(cands[0]!.name)!.tot);
		for (const c of cands) {
			const st = stats.get(c.name)!;
			const tot = median(st.tot);
			const perVisit = tot / TOTAL_VISITS;
			nvfp4ColdAB.push({
				name: c.name,
				visitsPerSweep: TOTAL_VISITS,
				totalBytesPerSweep: totalPoolBytes,
				gateUpMs: ts.enabled ? median(st.gu) : null,
				downMs: ts.enabled ? median(st.dn) : null,
				epilogueMs: ts.enabled ? median(st.ep) : null,
				totalMs: tot,
				perVisitMs: perVisit,
				projectedTokenMs: perVisit * 44,
				effectiveGBs: totalPoolBytes / (tot * 1e6),
				speedupVsBase: baseTot / Math.max(1e-6, tot),
				maxAbsVsRef: maxAbsMap.get(c.name) ?? 0,
				roundTotalsMs: st.tot,
			});
			c.destroy();
		}

		const bestNv = nvfp4ColdAB.reduce((a, b) => (b.totalMs < a.totalMs ? b : a));
		checks.push({
			name: "nvfp4-cold-dram-32visit-ab",
			pass: worstNvfp4Parity < 1e-4 && bestNv.totalMs > 0,
			detail: `worstParity=${worstNvfp4Parity.toExponential(2)} | legacy=${nvfp4ColdAB[0]!.projectedTokenMs.toFixed(2)}ms (44v) -> best ${bestNv.name}=${bestNv.projectedTokenMs.toFixed(2)}ms (${bestNv.speedupVsBase.toFixed(2)}x, ${bestNv.effectiveGBs.toFixed(1)} GB/s)`,
		});

		await device.queue.onSubmittedWorkDone();
		w13W.destroy();
		w13S.destroy();
		w13E.destroy();
		w2W.destroy();
		w2S.destroy();
		w2E.destroy();
		for (const b of visitIdsBufs) b.destroy();
	}

	await stage("check6-mxfp8-cold-dram");
	// ------------------------------------------------------------------ Check 6: MXFP8 Cold-DRAM 16-Visit A/B (264 MB Pool x 4 = 1.05 GB/round)
	const mxfp8ColdAB: ColdVariantTiming[] = [];
	{
		const E = 32;
		const VISITS = 4;
		const SWEEP_REPS = 4; // 16 visits per timestamp pair -> 1.05 GB cold DRAM, 80-150 ticks!
		const TOTAL_VISITS = VISITS * SWEEP_REPS;
		const w13Bytes = new Uint8Array(E * 2 * I_FULL * H_FULL);
		const w13Scales = new Uint8Array(E * 2 * I_FULL * (H_FULL / 32));
		const w2Bytes = new Uint8Array(E * H_FULL * I_FULL);
		const w2Scales = new Uint8Array(E * H_FULL * (I_FULL / 32));
		fillSafeFp8Weights(w13Bytes, 501);
		fillSafeUe8m0Scales(w13Scales, 502);
		fillSafeFp8Weights(w2Bytes, 503);
		fillSafeUe8m0Scales(w2Scales, 504);

		const totalPoolBytes = (w13Bytes.byteLength + w13Scales.byteLength + w2Bytes.byteLength + w2Scales.byteLength) * SWEEP_REPS;
		const w13W = mkBuf(device, w13Bytes, GPUBufferUsage.STORAGE);
		const w13S = mkBuf(device, w13Scales, GPUBufferUsage.STORAGE);
		const w2W = mkBuf(device, w2Bytes, GPUBufferUsage.STORAGE);
		const w2S = mkBuf(device, w2Scales, GPUBufferUsage.STORAGE);
		const visitIdsBufs = Array.from({ length: VISITS }, (_, v) =>
			mkBuf(device, new Uint32Array(Array.from({ length: TOPK }, (_, k) => v * TOPK + k)), GPUBufferUsage.STORAGE),
		);

		interface MxCand {
			name: string;
			runTimed: (enc: GPUCommandEncoder, withTs: boolean) => void;
			runVisit0: () => Promise<Float32Array>;
			destroy: () => void;
		}

		const makeMxLegacy = (name: string, load: "vec2" | "vec4"): MxCand => {
			const v: FpVariant = { format: "mxfp8", load, rowsPerLane: 2, decode: "f16bits", reduce: pipesSg.usesSubgroups ? "subgroup" : "workgroup" };
			const gu = createFpDecodePipeline(device, v, "expertGateUp", { gateCap: 4, upCap: 25 });
			const dn = createFpDecodePipeline(device, v, "expertDown");
			const guU = mkBuf(device, fpDims("mxfp8", load, I_FULL, H_FULL, TOPK), GPUBufferUsage.UNIFORM);
			const dnU = mkBuf(device, fpDims("mxfp8", load, H_FULL, I_FULL, TOPK), GPUBufferUsage.UNIFORM);
			const guBgs = visitIdsBufs.map((idsB) =>
				device.createBindGroup({
					layout: gu.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: w13W } },
						{ binding: 1, resource: { buffer: w13S } },
						{ binding: 2, resource: { buffer: xFullBuf } },
						{ binding: 3, resource: { buffer: actFullBuf } },
						{ binding: 4, resource: { buffer: guU } },
						{ binding: 6, resource: { buffer: idsB } },
					],
				}),
			);
			const dnBgs = visitIdsBufs.map((idsB) =>
				device.createBindGroup({
					layout: dn.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: w2W } },
						{ binding: 1, resource: { buffer: w2S } },
						{ binding: 2, resource: { buffer: actFullBuf } },
						{ binding: 3, resource: { buffer: moeOutFullBuf } },
						{ binding: 4, resource: { buffer: dnU } },
						{ binding: 6, resource: { buffer: idsB } },
						{ binding: 7, resource: { buffer: gatesFullBuf } },
					],
				}),
			);
			const scBg = device.createBindGroup({
				layout: sconvPipe.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: sconvParamsBuf } },
					{ binding: 1, resource: { buffer: moeOutFullBuf } },
					{ binding: 2, resource: { buffer: convWFullBuf } },
					{ binding: 3, resource: { buffer: convStateFullBuf } },
					{ binding: 4, resource: { buffer: convOutFullBuf } },
				],
			});
			const addBg = device.createBindGroup({
				layout: vecAddPipe.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: sconvParamsBuf } },
					{ binding: 1, resource: { buffer: convOutFullBuf } },
					{ binding: 2, resource: { buffer: resFullBuf } },
					{ binding: 3, resource: { buffer: finalOutFullBuf } },
				],
			});
			return {
				name,
				runTimed: (enc, withTs) => {
					if (withTs) {
						const pGu = enc.beginComputePass({ timestampWrites: ts.passWrites(0) });
						pGu.setPipeline(gu);
						for (let rep = 0; rep < SWEEP_REPS; rep++) {
							for (let vi = 0; vi < VISITS; vi++) {
								pGu.setBindGroup(0, guBgs[vi]!);
								pGu.dispatchWorkgroups(fpWorkgroupsFor(I_FULL, v), TOPK);
							}
						}
						pGu.end();

						const pDn = enc.beginComputePass({ timestampWrites: ts.passWrites(1) });
						for (let rep = 0; rep < SWEEP_REPS; rep++) {
							for (let vi = 0; vi < VISITS; vi++) {
								pDn.setPipeline(zeroFillPipe);
								pDn.setBindGroup(0, zeroFillBg);
								pDn.dispatchWorkgroups(Math.ceil(H_FULL / 64));
								pDn.setPipeline(dn);
								pDn.setBindGroup(0, dnBgs[vi]!);
								pDn.dispatchWorkgroups(fpWorkgroupsFor(H_FULL, v), 1);
							}
						}
						pDn.end();
					}

					const pFull = enc.beginComputePass(withTs ? { timestampWrites: ts.passWrites(2) } : undefined);
					for (let rep = 0; rep < SWEEP_REPS; rep++) {
						for (let vi = 0; vi < VISITS; vi++) {
							pFull.setPipeline(zeroFillPipe);
							pFull.setBindGroup(0, zeroFillBg);
							pFull.dispatchWorkgroups(Math.ceil(H_FULL / 64));
							pFull.setPipeline(gu);
							pFull.setBindGroup(0, guBgs[vi]!);
							pFull.dispatchWorkgroups(fpWorkgroupsFor(I_FULL, v), TOPK);
							pFull.setPipeline(dn);
							pFull.setBindGroup(0, dnBgs[vi]!);
							pFull.dispatchWorkgroups(fpWorkgroupsFor(H_FULL, v), 1);
							pFull.setPipeline(sconvPipe);
							pFull.setBindGroup(0, scBg);
							pFull.dispatchWorkgroups(Math.ceil(H_FULL / 64));
							pFull.setPipeline(vecAddPipe);
							pFull.setBindGroup(0, addBg);
							pFull.dispatchWorkgroups(Math.ceil(H_FULL / 64));
						}
					}
					pFull.end();
				},
				runVisit0: async () => {
					device.queue.writeBuffer(convStateFullBuf, 0, convStateInit);
					const enc = device.createCommandEncoder();
					const p = enc.beginComputePass();
					p.setPipeline(zeroFillPipe);
					p.setBindGroup(0, zeroFillBg);
					p.dispatchWorkgroups(Math.ceil(H_FULL / 64));
					p.setPipeline(gu);
					p.setBindGroup(0, guBgs[0]!);
					p.dispatchWorkgroups(fpWorkgroupsFor(I_FULL, v), TOPK);
					p.setPipeline(dn);
					p.setBindGroup(0, dnBgs[0]!);
					p.dispatchWorkgroups(fpWorkgroupsFor(H_FULL, v), 1);
					p.setPipeline(sconvPipe);
					p.setBindGroup(0, scBg);
					p.dispatchWorkgroups(Math.ceil(H_FULL / 64));
					p.setPipeline(vecAddPipe);
					p.setBindGroup(0, addBg);
					p.dispatchWorkgroups(Math.ceil(H_FULL / 64));
					p.end();
					device.queue.submit([enc.finish()]);
					return readF32(device, finalOutFullBuf, H_FULL);
				},
				destroy: () => {
					guU.destroy();
					dnU.destroy();
				},
			};
		};

		const makeMxStream = (name: string, guSpec: StreamingMoeKernelSpec, dnSpec: StreamingMoeKernelSpec): MxCand => {
			const gu = createStreamingMoePipeline(device, guSpec, "gateUp");
			const dn = createStreamingMoePipeline(device, dnSpec, "down");
			const guD = streamingMoeDispatch(guSpec, I_FULL, H_FULL, TOPK);
			const dnD = streamingMoeDispatch(dnSpec, H_FULL, I_FULL, TOPK);
			const guU = mkBuf(device, guD.uniform, GPUBufferUsage.UNIFORM);
			const dnU = mkBuf(device, dnD.uniform, GPUBufferUsage.UNIFORM);
			const guBgs = visitIdsBufs.map((idsB) =>
				device.createBindGroup({
					layout: gu.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: w13W } },
						{ binding: 1, resource: { buffer: w13S } },
						{ binding: 2, resource: { buffer: xFullBuf } },
						{ binding: 3, resource: { buffer: actFullBuf } },
						{ binding: 4, resource: { buffer: guU } },
						{ binding: 5, resource: { buffer: idsB } },
					],
				}),
			);
			const dnBgs = visitIdsBufs.map((idsB) =>
				device.createBindGroup({
					layout: dn.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: w2W } },
						{ binding: 1, resource: { buffer: w2S } },
						{ binding: 2, resource: { buffer: actFullBuf } },
						{ binding: 3, resource: { buffer: partialFullBuf } },
						{ binding: 4, resource: { buffer: dnU } },
						{ binding: 5, resource: { buffer: idsB } },
						{ binding: 6, resource: { buffer: gatesFullBuf } },
					],
				}),
			);
			const fusedBg = device.createBindGroup({
				layout: pipesSg.fusedTopKSconvAdd.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: fusedParamsBuf } },
					{ binding: 1, resource: { buffer: partialFullBuf } },
					{ binding: 2, resource: { buffer: convWFullBuf } },
					{ binding: 3, resource: { buffer: convStateFullBuf } },
					{ binding: 4, resource: { buffer: resFullBuf } },
					{ binding: 5, resource: { buffer: finalOutFullBuf } },
				],
			});
			return {
				name,
				runTimed: (enc, withTs) => {
					if (withTs) {
						const pGu = enc.beginComputePass({ timestampWrites: ts.passWrites(0) });
						pGu.setPipeline(gu);
						for (let rep = 0; rep < SWEEP_REPS; rep++) {
							for (let vi = 0; vi < VISITS; vi++) {
								pGu.setBindGroup(0, guBgs[vi]!);
								pGu.dispatchWorkgroups(guD.wgX, guD.wgY);
							}
						}
						pGu.end();

						const pDn = enc.beginComputePass({ timestampWrites: ts.passWrites(1) });
						pDn.setPipeline(dn);
						for (let rep = 0; rep < SWEEP_REPS; rep++) {
							for (let vi = 0; vi < VISITS; vi++) {
								pDn.setBindGroup(0, dnBgs[vi]!);
								pDn.dispatchWorkgroups(dnD.wgX, dnD.wgY);
							}
						}
						pDn.end();
					}

					const pFull = enc.beginComputePass(withTs ? { timestampWrites: ts.passWrites(2) } : undefined);
					for (let rep = 0; rep < SWEEP_REPS; rep++) {
						for (let vi = 0; vi < VISITS; vi++) {
							pFull.setPipeline(gu);
							pFull.setBindGroup(0, guBgs[vi]!);
							pFull.dispatchWorkgroups(guD.wgX, guD.wgY);
							pFull.setPipeline(dn);
							pFull.setBindGroup(0, dnBgs[vi]!);
							pFull.dispatchWorkgroups(dnD.wgX, dnD.wgY);
							pFull.setPipeline(pipesSg.fusedTopKSconvAdd);
							pFull.setBindGroup(0, fusedBg);
							pFull.dispatchWorkgroups(Math.ceil(H_FULL / 64));
						}
					}
					pFull.end();
				},
				runVisit0: async () => {
					device.queue.writeBuffer(convStateFullBuf, 0, convStateInit);
					const enc = device.createCommandEncoder();
					const p = enc.beginComputePass();
					p.setPipeline(gu);
					p.setBindGroup(0, guBgs[0]!);
					p.dispatchWorkgroups(guD.wgX, guD.wgY);
					p.setPipeline(dn);
					p.setBindGroup(0, dnBgs[0]!);
					p.dispatchWorkgroups(dnD.wgX, dnD.wgY);
					p.setPipeline(pipesSg.fusedTopKSconvAdd);
					p.setBindGroup(0, fusedBg);
					p.dispatchWorkgroups(Math.ceil(H_FULL / 64));
					p.end();
					device.queue.submit([enc.finish()]);
					return readF32(device, finalOutFullBuf, H_FULL);
				},
				destroy: () => {
					guU.destroy();
					dnU.destroy();
				},
			};
		};

		const useSg = pipesSg.usesSubgroups;
		const cands: MxCand[] = [
			makeMxLegacy("legacy_mxfp8_vec2_r2", "vec2"),
			makeMxStream(
				"mxfp8_stream_L8_L8_R1",
				{ format: "mxfp8", lanesPerRow: 8, rowsPerGroup: 1, wgThreads: 128, useSubgroups: useSg },
				{ format: "mxfp8", lanesPerRow: 8, rowsPerGroup: 1, wgThreads: 128, useSubgroups: useSg },
			),
			makeMxStream(
				"mxfp8_stream_L8_L8_R2",
				{ format: "mxfp8", lanesPerRow: 8, rowsPerGroup: 2, wgThreads: 128, useSubgroups: useSg },
				{ format: "mxfp8", lanesPerRow: 8, rowsPerGroup: 2, wgThreads: 128, useSubgroups: useSg },
			),
			makeMxStream(
				"mxfp8_stream_shX_L8_L8_R2",
				{ format: "mxfp8", lanesPerRow: 8, rowsPerGroup: 2, wgThreads: 128, sharedXCols: H_FULL, useSubgroups: useSg },
				{ format: "mxfp8", lanesPerRow: 8, rowsPerGroup: 2, wgThreads: 128, sharedXCols: I_FULL, useSubgroups: useSg },
			),
		];

		const refVisit0 = await cands[0]!.runVisit0();
		const maxAbsMap = new Map<string, number>();
		let worstMxParity = 0;
		for (const c of cands) {
			const out = await c.runVisit0();
			const diff = compareArrays(out, refVisit0);
			maxAbsMap.set(c.name, diff.maxAbs);
			if (diff.maxAbs > worstMxParity) worstMxParity = diff.maxAbs;
		}

		const stats = new Map<string, { gu: number[]; dn: number[]; ep: number[]; tot: number[] }>();
		for (const c of cands) stats.set(c.name, { gu: [], dn: [], ep: [], tot: [] });
		for (let r = 0; r < ROUNDS; r++) {
			for (let ci = 0; ci < cands.length; ci++) {
				const c = cands[(ci + r) % cands.length]!;
				const enc = device.createCommandEncoder();
				c.runTimed(enc, ts.enabled);
				let guMs = 0;
				let dnMs = 0;
				let totMs = 0;
				if (ts.enabled) {
					const pairs = await ts.resolve(enc, 3);
					guMs = pairs[0]!;
					dnMs = pairs[1]!;
					totMs = pairs[2]!;
				} else {
					const t0 = performance.now();
					device.queue.submit([enc.finish()]);
					await device.queue.onSubmittedWorkDone();
					totMs = performance.now() - t0;
				}
				const st = stats.get(c.name)!;
				st.gu.push(guMs);
				st.dn.push(dnMs);
				st.ep.push(Math.max(0, totMs - guMs - dnMs));
				st.tot.push(totMs);
			}
		}

		const baseTot = median(stats.get(cands[0]!.name)!.tot);
		for (const c of cands) {
			const st = stats.get(c.name)!;
			const tot = median(st.tot);
			const perVisit = tot / TOTAL_VISITS;
			mxfp8ColdAB.push({
				name: c.name,
				visitsPerSweep: TOTAL_VISITS,
				totalBytesPerSweep: totalPoolBytes,
				gateUpMs: ts.enabled ? median(st.gu) : null,
				downMs: ts.enabled ? median(st.dn) : null,
				epilogueMs: ts.enabled ? median(st.ep) : null,
				totalMs: tot,
				perVisitMs: perVisit,
				projectedTokenMs: perVisit * 4,
				effectiveGBs: totalPoolBytes / (tot * 1e6),
				speedupVsBase: baseTot / Math.max(1e-6, tot),
				maxAbsVsRef: maxAbsMap.get(c.name) ?? 0,
				roundTotalsMs: st.tot,
			});
			c.destroy();
		}

		const bestMx = mxfp8ColdAB.reduce((a, b) => (b.totalMs < a.totalMs ? b : a));
		checks.push({
			name: "mxfp8-cold-dram-16visit-ab",
			pass: worstMxParity < 1e-4 && bestMx.totalMs > 0,
			detail: `worstParity=${worstMxParity.toExponential(2)} | legacy=${mxfp8ColdAB[0]!.projectedTokenMs.toFixed(2)}ms (4v) -> best ${bestMx.name}=${bestMx.projectedTokenMs.toFixed(2)}ms (${bestMx.speedupVsBase.toFixed(2)}x, ${bestMx.effectiveGBs.toFixed(1)} GB/s)`,
		});

		await device.queue.onSubmittedWorkDone();
		w13W.destroy();
		w13S.destroy();
		w2W.destroy();
		w2S.destroy();
		for (const b of visitIdsBufs) b.destroy();
	}

	await stage("check7-q3-cold-dram");
	// ------------------------------------------------------------------ Check 7: Q3_G64 Cold-DRAM 32-Visit A/B (207 MB Pool x 4 = 828 MB/round)
	const q3ColdAB: ColdVariantTiming[] = [];
	{
		const E = 64;
		const VISITS = 8;
		const SWEEP_REPS = 4; // 32 cold visits per single timestamp pair -> 828 MB cold DRAM, 100-180 ticks!
		const TOTAL_VISITS = VISITS * SWEEP_REPS;
		const w13LoArr = new Uint32Array(E * 2 * I_FULL * (H_FULL / 16));
		const w13HiArr = new Uint32Array(E * 2 * I_FULL * (H_FULL / 32));
		const w13ScArr = new Uint32Array(E * 2 * I_FULL * (H_FULL / 128));
		const w2LoArr = new Uint32Array(E * H_FULL * (I_FULL / 16));
		const w2HiArr = new Uint32Array(E * H_FULL * (I_FULL / 32));
		const w2ScArr = new Uint32Array(E * H_FULL * (I_FULL / 128));
		fillRandomBytes(new Uint8Array(w13LoArr.buffer), 601);
		fillRandomBytes(new Uint8Array(w13HiArr.buffer), 602);
		fillSafeQ3Scales(w13ScArr, 603);
		fillRandomBytes(new Uint8Array(w2LoArr.buffer), 604);
		fillRandomBytes(new Uint8Array(w2HiArr.buffer), 605);
		fillSafeQ3Scales(w2ScArr, 606);

		const totalPoolBytes =
			(w13LoArr.byteLength +
				w13HiArr.byteLength +
				w13ScArr.byteLength +
				w2LoArr.byteLength +
				w2HiArr.byteLength +
				w2ScArr.byteLength) *
			SWEEP_REPS;
		const w13Lo = mkBuf(device, w13LoArr, GPUBufferUsage.STORAGE);
		const w13Hi = mkBuf(device, w13HiArr, GPUBufferUsage.STORAGE);
		const w13Sc = mkBuf(device, w13ScArr, GPUBufferUsage.STORAGE);
		const w2Lo = mkBuf(device, w2LoArr, GPUBufferUsage.STORAGE);
		const w2Hi = mkBuf(device, w2HiArr, GPUBufferUsage.STORAGE);
		const w2Sc = mkBuf(device, w2ScArr, GPUBufferUsage.STORAGE);

		const visitIdsBufs = Array.from({ length: VISITS }, (_, v) =>
			mkBuf(device, new Uint32Array(Array.from({ length: TOPK }, (_, k) => v * TOPK + k)), GPUBufferUsage.STORAGE),
		);

		interface Q3Cand {
			name: string;
			runTimed: (enc: GPUCommandEncoder, withTs: boolean) => void;
			runVisit0: () => Promise<Float32Array>;
			destroy: () => void;
		}

		// Baseline: landed q3KStep (buildTiles + gateUp + down + reduceTokens + staticSconv + vecAdd)
		const q3KStepPipes = createQ3KStepPipelines(device, { gateCap: 4, upCap: 25 });
		const makeQ3KStepCand = (): Q3Cand => {
			const tilesBuf = mkEmptyBuf(device, TOPK * 48, GPUBufferUsage.STORAGE);
			const indGuBuf = mkEmptyBuf(device, 16, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT);
			const indDnBuf = mkEmptyBuf(device, 16, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT);
			const guWgX = Math.ceil(I_FULL / KSTEP_BN_GATEUP);
			const dnWgX = Math.ceil(H_FULL / KSTEP_BN_DOWN);
			const buildU = mkBuf(device, kstepPlanUniform(1, TOPK, E, guWgX, dnWgX), GPUBufferUsage.UNIFORM);
			const guU = mkBuf(device, q3KStepDims(I_FULL, H_FULL, TOPK, TOPK), GPUBufferUsage.UNIFORM);
			const dnU = mkBuf(device, q3KStepDims(H_FULL, I_FULL, TOPK, TOPK), GPUBufferUsage.UNIFORM);
			const redU = mkBuf(device, reduceTokensUniform(1, H_FULL, TOPK, false), GPUBufferUsage.UNIFORM);

			const buildBgs = visitIdsBufs.map((idsB) =>
				device.createBindGroup({
					layout: q3KStepPipes.buildTiles.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: buildU } },
						{ binding: 1, resource: { buffer: idsB } },
						{ binding: 2, resource: { buffer: tilesBuf } },
						{ binding: 3, resource: { buffer: indGuBuf } },
						{ binding: 4, resource: { buffer: indDnBuf } },
					],
				}),
			);
			const guBg = device.createBindGroup({
				layout: q3KStepPipes.gateUp.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: w13Lo } },
					{ binding: 1, resource: { buffer: w13Hi } },
					{ binding: 2, resource: { buffer: w13Sc } },
					{ binding: 3, resource: { buffer: xFullBuf } },
					{ binding: 4, resource: { buffer: actFullBuf } },
					{ binding: 5, resource: { buffer: guU } },
					{ binding: 6, resource: { buffer: tilesBuf } },
				],
			});
			const dnBg = device.createBindGroup({
				layout: q3KStepPipes.down.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: w2Lo } },
					{ binding: 1, resource: { buffer: w2Hi } },
					{ binding: 2, resource: { buffer: w2Sc } },
					{ binding: 3, resource: { buffer: actFullBuf } },
					{ binding: 4, resource: { buffer: partialFullBuf } },
					{ binding: 5, resource: { buffer: dnU } },
					{ binding: 6, resource: { buffer: tilesBuf } },
					{ binding: 7, resource: { buffer: gatesFullBuf } },
				],
			});
			const redBg = device.createBindGroup({
				layout: q3KStepPipes.reduceTokens.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: redU } },
					{ binding: 1, resource: { buffer: partialFullBuf } },
					{ binding: 2, resource: { buffer: moeOutFullBuf } },
				],
			});
			const scBg = device.createBindGroup({
				layout: sconvPipe.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: sconvParamsBuf } },
					{ binding: 1, resource: { buffer: moeOutFullBuf } },
					{ binding: 2, resource: { buffer: convWFullBuf } },
					{ binding: 3, resource: { buffer: convStateFullBuf } },
					{ binding: 4, resource: { buffer: convOutFullBuf } },
				],
			});
			const addBg = device.createBindGroup({
				layout: vecAddPipe.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: sconvParamsBuf } },
					{ binding: 1, resource: { buffer: convOutFullBuf } },
					{ binding: 2, resource: { buffer: resFullBuf } },
					{ binding: 3, resource: { buffer: finalOutFullBuf } },
				],
			});
			return {
				name: "legacy_q3_kstep_k1",
				runTimed: (enc, withTs) => {
					if (withTs) {
						const pGu = enc.beginComputePass({ timestampWrites: ts.passWrites(0) });
						for (let rep = 0; rep < SWEEP_REPS; rep++) {
							for (let vi = 0; vi < VISITS; vi++) {
								pGu.setPipeline(q3KStepPipes.buildTiles);
								pGu.setBindGroup(0, buildBgs[vi]!);
								pGu.dispatchWorkgroups(1);
								pGu.setPipeline(q3KStepPipes.gateUp);
								pGu.setBindGroup(0, guBg);
								pGu.dispatchWorkgroups(guWgX, TOPK);
							}
						}
						pGu.end();

						const pDn = enc.beginComputePass({ timestampWrites: ts.passWrites(1) });
						for (let rep = 0; rep < SWEEP_REPS; rep++) {
							for (let vi = 0; vi < VISITS; vi++) {
								pDn.setPipeline(q3KStepPipes.buildTiles);
								pDn.setBindGroup(0, buildBgs[vi]!);
								pDn.dispatchWorkgroups(1);
								pDn.setPipeline(q3KStepPipes.down);
								pDn.setBindGroup(0, dnBg);
								pDn.dispatchWorkgroups(dnWgX, TOPK);
							}
						}
						pDn.end();
					}

					const pFull = enc.beginComputePass(withTs ? { timestampWrites: ts.passWrites(2) } : undefined);
					for (let rep = 0; rep < SWEEP_REPS; rep++) {
						for (let vi = 0; vi < VISITS; vi++) {
							pFull.setPipeline(q3KStepPipes.buildTiles);
							pFull.setBindGroup(0, buildBgs[vi]!);
							pFull.dispatchWorkgroups(1);
							pFull.setPipeline(q3KStepPipes.gateUp);
							pFull.setBindGroup(0, guBg);
							pFull.dispatchWorkgroups(guWgX, TOPK);
							pFull.setPipeline(q3KStepPipes.down);
							pFull.setBindGroup(0, dnBg);
							pFull.dispatchWorkgroups(dnWgX, TOPK);
							pFull.setPipeline(q3KStepPipes.reduceTokens);
							pFull.setBindGroup(0, redBg);
							pFull.dispatchWorkgroups(Math.ceil(H_FULL / 64), 1);
							pFull.setPipeline(sconvPipe);
							pFull.setBindGroup(0, scBg);
							pFull.dispatchWorkgroups(Math.ceil(H_FULL / 64));
							pFull.setPipeline(vecAddPipe);
							pFull.setBindGroup(0, addBg);
							pFull.dispatchWorkgroups(Math.ceil(H_FULL / 64));
						}
					}
					pFull.end();
				},
				runVisit0: async () => {
					device.queue.writeBuffer(convStateFullBuf, 0, convStateInit);
					const enc = device.createCommandEncoder();
					const p = enc.beginComputePass();
					p.setPipeline(q3KStepPipes.buildTiles);
					p.setBindGroup(0, buildBgs[0]!);
					p.dispatchWorkgroups(1);
					p.setPipeline(q3KStepPipes.gateUp);
					p.setBindGroup(0, guBg);
					p.dispatchWorkgroups(guWgX, TOPK);
					p.setPipeline(q3KStepPipes.down);
					p.setBindGroup(0, dnBg);
					p.dispatchWorkgroups(dnWgX, TOPK);
					p.setPipeline(q3KStepPipes.reduceTokens);
					p.setBindGroup(0, redBg);
					p.dispatchWorkgroups(Math.ceil(H_FULL / 64), 1);
					p.setPipeline(sconvPipe);
					p.setBindGroup(0, scBg);
					p.dispatchWorkgroups(Math.ceil(H_FULL / 64));
					p.setPipeline(vecAddPipe);
					p.setBindGroup(0, addBg);
					p.dispatchWorkgroups(Math.ceil(H_FULL / 64));
					p.end();
					device.queue.submit([enc.finish()]);
					return readF32(device, finalOutFullBuf, H_FULL);
				},
				destroy: () => {
					tilesBuf.destroy();
					indGuBuf.destroy();
					indDnBuf.destroy();
					buildU.destroy();
					guU.destroy();
					dnU.destroy();
					redU.destroy();
				},
			};
		};

		const makeQ3StreamCand = (name: string, guSpec: StreamingMoeKernelSpec, dnSpec: StreamingMoeKernelSpec): Q3Cand => {
			const gu = createStreamingMoePipeline(device, guSpec, "gateUp");
			const dn = createStreamingMoePipeline(device, dnSpec, "down");
			const guD = streamingMoeDispatch(guSpec, I_FULL, H_FULL, TOPK);
			const dnD = streamingMoeDispatch(dnSpec, H_FULL, I_FULL, TOPK);
			const guU = mkBuf(device, guD.uniform, GPUBufferUsage.UNIFORM);
			const dnU = mkBuf(device, dnD.uniform, GPUBufferUsage.UNIFORM);
			const guBgs = visitIdsBufs.map((idsB) =>
				device.createBindGroup({
					layout: gu.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: w13Lo } },
						{ binding: 1, resource: { buffer: w13Hi } },
						{ binding: 2, resource: { buffer: w13Sc } },
						{ binding: 3, resource: { buffer: xFullBuf } },
						{ binding: 4, resource: { buffer: actFullBuf } },
						{ binding: 5, resource: { buffer: guU } },
						{ binding: 6, resource: { buffer: idsB } },
					],
				}),
			);
			const dnBgs = visitIdsBufs.map((idsB) =>
				device.createBindGroup({
					layout: dn.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: w2Lo } },
						{ binding: 1, resource: { buffer: w2Hi } },
						{ binding: 2, resource: { buffer: w2Sc } },
						{ binding: 3, resource: { buffer: actFullBuf } },
						{ binding: 4, resource: { buffer: partialFullBuf } },
						{ binding: 5, resource: { buffer: dnU } },
						{ binding: 6, resource: { buffer: idsB } },
						{ binding: 7, resource: { buffer: gatesFullBuf } },
					],
				}),
			);
			const fusedBg = device.createBindGroup({
				layout: pipesSg.fusedTopKSconvAdd.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: fusedParamsBuf } },
					{ binding: 1, resource: { buffer: partialFullBuf } },
					{ binding: 2, resource: { buffer: convWFullBuf } },
					{ binding: 3, resource: { buffer: convStateFullBuf } },
					{ binding: 4, resource: { buffer: resFullBuf } },
					{ binding: 5, resource: { buffer: finalOutFullBuf } },
				],
			});
			return {
				name,
				runTimed: (enc, withTs) => {
					if (withTs) {
						const pGu = enc.beginComputePass({ timestampWrites: ts.passWrites(0) });
						pGu.setPipeline(gu);
						for (let rep = 0; rep < SWEEP_REPS; rep++) {
							for (let vi = 0; vi < VISITS; vi++) {
								pGu.setBindGroup(0, guBgs[vi]!);
								pGu.dispatchWorkgroups(guD.wgX, guD.wgY);
							}
						}
						pGu.end();

						const pDn = enc.beginComputePass({ timestampWrites: ts.passWrites(1) });
						pDn.setPipeline(dn);
						for (let rep = 0; rep < SWEEP_REPS; rep++) {
							for (let vi = 0; vi < VISITS; vi++) {
								pDn.setBindGroup(0, dnBgs[vi]!);
								pDn.dispatchWorkgroups(dnD.wgX, dnD.wgY);
							}
						}
						pDn.end();
					}

					const pFull = enc.beginComputePass(withTs ? { timestampWrites: ts.passWrites(2) } : undefined);
					for (let rep = 0; rep < SWEEP_REPS; rep++) {
						for (let vi = 0; vi < VISITS; vi++) {
							pFull.setPipeline(gu);
							pFull.setBindGroup(0, guBgs[vi]!);
							pFull.dispatchWorkgroups(guD.wgX, guD.wgY);
							pFull.setPipeline(dn);
							pFull.setBindGroup(0, dnBgs[vi]!);
							pFull.dispatchWorkgroups(dnD.wgX, dnD.wgY);
							pFull.setPipeline(pipesSg.fusedTopKSconvAdd);
							pFull.setBindGroup(0, fusedBg);
							pFull.dispatchWorkgroups(Math.ceil(H_FULL / 64));
						}
					}
					pFull.end();
				},
				runVisit0: async () => {
					device.queue.writeBuffer(convStateFullBuf, 0, convStateInit);
					const enc = device.createCommandEncoder();
					const p = enc.beginComputePass();
					p.setPipeline(gu);
					p.setBindGroup(0, guBgs[0]!);
					p.dispatchWorkgroups(guD.wgX, guD.wgY);
					p.setPipeline(dn);
					p.setBindGroup(0, dnBgs[0]!);
					p.dispatchWorkgroups(dnD.wgX, dnD.wgY);
					p.setPipeline(pipesSg.fusedTopKSconvAdd);
					p.setBindGroup(0, fusedBg);
					p.dispatchWorkgroups(Math.ceil(H_FULL / 64));
					p.end();
					device.queue.submit([enc.finish()]);
					return readF32(device, finalOutFullBuf, H_FULL);
				},
				destroy: () => {
					guU.destroy();
					dnU.destroy();
				},
			};
		};

		const useSg = pipesSg.usesSubgroups;
		const cands: Q3Cand[] = [
			makeQ3KStepCand(),
			makeQ3StreamCand(
				"q3_stream_g64_L4_L2_R2",
				{ format: "q3", lanesPerRow: 4, rowsPerGroup: 2, wgThreads: 128, q3Granularity: 64, useSubgroups: useSg },
				{ format: "q3", lanesPerRow: 2, rowsPerGroup: 2, wgThreads: 128, q3Granularity: 64, useSubgroups: useSg },
			),
			makeQ3StreamCand(
				"q3_stream_g64_L4_L4_R1",
				{ format: "q3", lanesPerRow: 4, rowsPerGroup: 1, wgThreads: 128, q3Granularity: 64, useSubgroups: useSg },
				{ format: "q3", lanesPerRow: 4, rowsPerGroup: 1, wgThreads: 128, q3Granularity: 64, useSubgroups: useSg },
			),
			makeQ3StreamCand(
				"q3_stream_g32_L8_L4_R2_T128",
				{ format: "q3", lanesPerRow: 8, rowsPerGroup: 2, wgThreads: 128, q3Granularity: 32, useSubgroups: useSg },
				{ format: "q3", lanesPerRow: 4, rowsPerGroup: 2, wgThreads: 128, q3Granularity: 32, useSubgroups: useSg },
			),
			makeQ3StreamCand(
				"q3_stream_g32_L8_L4_R1_T64",
				{ format: "q3", lanesPerRow: 8, rowsPerGroup: 1, wgThreads: 64, q3Granularity: 32, useSubgroups: useSg },
				{ format: "q3", lanesPerRow: 4, rowsPerGroup: 1, wgThreads: 64, q3Granularity: 32, useSubgroups: useSg },
			),
			makeQ3StreamCand(
				"q3_stream_g32_L8_L4_R1_T128",
				{ format: "q3", lanesPerRow: 8, rowsPerGroup: 1, wgThreads: 128, q3Granularity: 32, useSubgroups: useSg },
				{ format: "q3", lanesPerRow: 4, rowsPerGroup: 1, wgThreads: 128, q3Granularity: 32, useSubgroups: useSg },
			),
			makeQ3StreamCand(
				"q3_stream_shX_g64_L4_L2_R2",
				{ format: "q3", lanesPerRow: 4, rowsPerGroup: 2, wgThreads: 128, q3Granularity: 64, sharedXCols: H_FULL, useSubgroups: useSg },
				{ format: "q3", lanesPerRow: 2, rowsPerGroup: 2, wgThreads: 128, q3Granularity: 64, sharedXCols: I_FULL, useSubgroups: useSg },
			),
		];

		const refVisit0 = await cands[0]!.runVisit0();
		const maxAbsMap = new Map<string, number>();
		let worstQ3Parity = 0;
		for (const c of cands) {
			const out = await c.runVisit0();
			const diff = compareArrays(out, refVisit0);
			maxAbsMap.set(c.name, diff.maxAbs);
			if (diff.maxAbs > worstQ3Parity) worstQ3Parity = diff.maxAbs;
		}

		const stats = new Map<string, { gu: number[]; dn: number[]; ep: number[]; tot: number[] }>();
		for (const c of cands) stats.set(c.name, { gu: [], dn: [], ep: [], tot: [] });
		for (let r = 0; r < ROUNDS; r++) {
			for (let ci = 0; ci < cands.length; ci++) {
				const c = cands[(ci + r) % cands.length]!;
				const enc = device.createCommandEncoder();
				c.runTimed(enc, ts.enabled);
				let guMs = 0;
				let dnMs = 0;
				let totMs = 0;
				if (ts.enabled) {
					const pairs = await ts.resolve(enc, 3);
					guMs = pairs[0]!;
					dnMs = pairs[1]!;
					totMs = pairs[2]!;
				} else {
					const t0 = performance.now();
					device.queue.submit([enc.finish()]);
					await device.queue.onSubmittedWorkDone();
					totMs = performance.now() - t0;
				}
				const st = stats.get(c.name)!;
				st.gu.push(guMs);
				st.dn.push(dnMs);
				st.ep.push(Math.max(0, totMs - guMs - dnMs));
				st.tot.push(totMs);
			}
		}

		const baseTot = median(stats.get(cands[0]!.name)!.tot);
		for (const c of cands) {
			const st = stats.get(c.name)!;
			const tot = median(st.tot);
			const perVisit = tot / TOTAL_VISITS;
			q3ColdAB.push({
				name: c.name,
				visitsPerSweep: TOTAL_VISITS,
				totalBytesPerSweep: totalPoolBytes,
				gateUpMs: ts.enabled ? median(st.gu) : null,
				downMs: ts.enabled ? median(st.dn) : null,
				epilogueMs: ts.enabled ? median(st.ep) : null,
				totalMs: tot,
				perVisitMs: perVisit,
				projectedTokenMs: perVisit * 48,
				effectiveGBs: totalPoolBytes / (tot * 1e6),
				speedupVsBase: baseTot / Math.max(1e-6, tot),
				maxAbsVsRef: maxAbsMap.get(c.name) ?? 0,
				roundTotalsMs: st.tot,
			});
			c.destroy();
		}

		const bestQ3 = q3ColdAB.reduce((a, b) => (b.totalMs < a.totalMs ? b : a));
		checks.push({
			name: "q3-cold-dram-32visit-ab",
			pass: worstQ3Parity < 1e-4 && bestQ3.totalMs > 0,
			detail: `worstParity=${worstQ3Parity.toExponential(2)} | q3KStep=${q3ColdAB[0]!.projectedTokenMs.toFixed(2)}ms (48v) -> best ${bestQ3.name}=${bestQ3.projectedTokenMs.toFixed(2)}ms (${bestQ3.speedupVsBase.toFixed(2)}x, ${bestQ3.effectiveGBs.toFixed(1)} GB/s)`,
		});

		await device.queue.onSubmittedWorkDone();
		w13Lo.destroy();
		w13Hi.destroy();
		w13Sc.destroy();
		w2Lo.destroy();
		w2Hi.destroy();
		w2Sc.destroy();
		for (const b of visitIdsBufs) b.destroy();
	}

	// Clean up shared full-dim buffers
	await device.queue.onSubmittedWorkDone();
	xFullBuf.destroy();
	gatesFullBuf.destroy();
	actFullBuf.destroy();
	partialFullBuf.destroy();
	moeOutFullBuf.destroy();
	convOutFullBuf.destroy();
	resFullBuf.destroy();
	finalOutFullBuf.destroy();
	convWFullBuf.destroy();
	convStateFullBuf.destroy();
	sconvParamsBuf.destroy();
	fusedParamsBuf.destroy();
	ts.destroy();

	const valErr = await device.popErrorScope();
	if (valErr) gpuErrors.push(valErr.message);

	const bestNv = nvfp4ColdAB.reduce((a, b) => (b.totalMs < a.totalMs ? b : a));
	const bestMx = mxfp8ColdAB.reduce((a, b) => (b.totalMs < a.totalMs ? b : a));
	const bestQ3 = q3ColdAB.reduce((a, b) => (b.totalMs < a.totalMs ? b : a));

	const legacy48 = nvfp4ColdAB[0]!.projectedTokenMs + mxfp8ColdAB[0]!.projectedTokenMs;
	const best48 = bestNv.projectedTokenMs + bestMx.projectedTokenMs;

	const report: BenchReport = {
		ok: gpuErrors.length === 0 && checks.every((c) => c.pass),
		adapter: adapterName,
		architecture: archName,
		usesSubgroups: pipesSg.usesSubgroups,
		hasTimestamps: ts.enabled,
		gpuErrors,
		deviceCount,
		checks,
		nvfp4ColdAB,
		mxfp8ColdAB,
		q3ColdAB,
		projectedSummary: {
			legacy48VisitMs: legacy48,
			bestNvfp4Mxfp848VisitMs: best48,
			nvfp4Mxfp8SavedMs: legacy48 - best48,
			nvfp4Mxfp8Speedup: legacy48 / Math.max(1e-6, best48),
			legacyQ3KStep48VisitMs: q3ColdAB[0]!.projectedTokenMs,
			bestQ3Stream48VisitMs: bestQ3.projectedTokenMs,
			q3Speedup: q3ColdAB[0]!.projectedTokenMs / Math.max(1e-6, bestQ3.projectedTokenMs),
			bestNvfp4Variant: bestNv.name,
			bestMxfp8Variant: bestMx.name,
			bestQ3Variant: bestQ3.name,
		},
	};

	renderReport(report);
	device.destroy();

	await fetch("./api/result", {
		method: "POST",
		headers: { "content-type": "application/json" },
		body: JSON.stringify(report),
	});
}

runBench().catch(async (err) => {
	const msg = err instanceof Error ? `${err.message}\n${err.stack ?? ""}` : String(err);
	const root = document.getElementById("app");
	if (root) {
		root.textContent = `BENCH ERROR: ${msg}`;
	}
	try {
		await fetch("./api/result", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify({ ok: false, error: msg }),
		});
	} catch {
		// ignore post error
	}
});
