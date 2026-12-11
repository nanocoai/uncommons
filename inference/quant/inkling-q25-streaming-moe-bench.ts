// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/quant/inkling-q25-streaming-moe-bench.ts
//
// Live Chrome 158 WebGPU verification + cold-DRAM 32-visit interleaved A/B benchmark
// for `inference/quant/inkling-q25-streaming-moe.ts` vs landed `q25KStep` AND `Q3_G64` streaming.

import { INKLING_STATIC_SCONV_WGSL, packBf16 } from "../webgpu/bf16-dense.ts";
import {
	createStreamingMoePipelines,
	referenceStreamingMoeFfn,
	streamingMoeDispatch,
	streamingReduceUniform,
} from "../webgpu/inkling-streaming-moe.ts";
import { reduceTokensUniform } from "../webgpu/nvfp4-grouped-moe.ts";
import { KSTEP_BN_DOWN, KSTEP_BN_GATEUP, kstepPlanUniform } from "../webgpu/nvfp4-kstep-moe.ts";
import {
	createQ25KStepPipelines,
	dequantizeQ25Cpu,
	q25KStepDims,
	quantizeQ25Cpu,
	Q25_WORDS_PER_GROUP,
} from "./inkling-mixed-moe-quant.ts";
import {
	createQ25StreamingPipeline,
	createQ25StreamingPipelines,
	q25StreamingDispatch,
	type Q25DecodeMode,
	type Q25StreamingSpec,
} from "./inkling-q25-streaming-moe.ts";

interface CheckResult {
	name: string;
	pass: boolean;
	detail: string;
}

interface ColdTimingRow {
	name: string;
	format: "q25" | "q3";
	visitsPerSweep: number;
	totalBytesPerSweep: number;
	gateUpMs: number | null;
	downMs: number | null;
	totalMs: number;
	perVisitMs: number;
	projected48vMs: number;
	effectiveGBs: number;
	speedupVsQ25KStep: number;
	maxAbsVsRef: number | null;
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
	q25ColdAB: ColdTimingRow[];
	q3Anchor: ColdTimingRow;
	summary: {
		legacyQ25KStep48vMs: number;
		bestQ25Stream48vMs: number;
		bestQ25Variant: string;
		q25SpeedupVsKStep: number;
		q3Stream48vMs: number;
		balanced93Gib48vMs: number; // 36 visits Q25 + 12 visits Q3
		q25VsQ3Ratio: number;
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
			maxAbs = Infinity;
			diffSq = Infinity;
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
	const s = [...vals].sort((a, b) => a - b);
	const m = s.length >> 1;
	return s.length % 2 === 1 ? s[m]! : 0.5 * (s[m - 1]! + s[m]!);
}

function toOwnedArrayBuffer(data: ArrayBufferView | ArrayBuffer): ArrayBuffer {
	if (data instanceof ArrayBuffer) return data;
	const ab = new ArrayBuffer(data.byteLength);
	new Uint8Array(ab).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
	return ab;
}

function mkBuf(device: GPUDevice, data: ArrayBufferView | ArrayBuffer, usage: GPUBufferUsageFlags): GPUBuffer {
	const ab = toOwnedArrayBuffer(data);
	const aligned = Math.max(16, (ab.byteLength + 15) & ~15);
	const buf = device.createBuffer({ size: aligned, usage: usage | GPUBufferUsage.COPY_DST });
	device.queue.writeBuffer(buf, 0, ab);
	return buf;
}

function mkEmptyBuf(device: GPUDevice, byteLength: number, usage: GPUBufferUsageFlags): GPUBuffer {
	const aligned = Math.max(16, (byteLength + 15) & ~15);
	return device.createBuffer({ size: aligned, usage });
}

async function readF32(device: GPUDevice, src: GPUBuffer, count: number): Promise<Float32Array> {
	const byteLength = count * 4;
	const stg = device.createBuffer({ size: byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(src, 0, stg, 0, byteLength);
	device.queue.submit([enc.finish()]);
	await stg.mapAsync(GPUMapMode.READ);
	const copy = new Float32Array(stg.getMappedRange().slice(0));
	stg.unmap();
	stg.destroy();
	return copy;
}

function fillPatternU32(target: Uint32Array, tile: Uint32Array): void {
	const step = tile.length;
	for (let off = 0; off < target.length; off += step) {
		const len = Math.min(step, target.length - off);
		target.set(len === step ? tile : tile.subarray(0, len), off);
	}
}

function fillValidQ25Packed(target: Uint32Array, seed: number): void {
	// Every 10-bit quad strictly in [0, 624] so LUT indices are 100% in-bounds!
	// Remember word 0..4 hold 3 quads + 2 bits of q15. Keep q15 in [0, 624] by clamping top 2 bits of word 4 to 0..2 (< 768) -> actually compute q15 % 625 per 5-word group!
	const tileGroups = 2048;
	const tile = new Uint32Array(tileGroups * Q25_WORDS_PER_GROUP);
	let s = seed >>> 0;
	const nextQuad = () => {
		s = (Math.imul(1664525, s) + 1013904223) >>> 0;
		return (s >>> 16) % 625;
	};
	for (let g = 0; g < tileGroups; g++) {
		const q15 = nextQuad();
		for (let w = 0; w < 5; w++) {
			const a = nextQuad();
			const b = nextQuad();
			const c = nextQuad();
			const top2 = (q15 >>> (w * 2)) & 3;
			tile[g * 5 + w] = (a | (b << 10) | (c << 20) | (top2 << 30)) >>> 0;
		}
	}
	fillPatternU32(target, tile);
}

function fillSafeF16Scales(target: Uint32Array, seed: number): void {
	const tile = new Uint32Array(16384);
	let s = seed >>> 0;
	for (let i = 0; i < tile.length; i++) {
		s = (Math.imul(1664525, s) + 1013904223) >>> 0;
		const a = 0x2900 + ((s >>> 16) & 0x02ff);
		const b = 0x2900 + (s & 0x02ff);
		tile[i] = ((b << 16) | a) >>> 0;
	}
	fillPatternU32(target, tile);
}

function fillRandomU32(target: Uint32Array, seed: number): void {
	const tile = new Uint32Array(16384);
	let s = seed >>> 0;
	for (let i = 0; i < tile.length; i++) {
		s = (Math.imul(1664525, s) + 1013904223) >>> 0;
		tile[i] = s;
	}
	fillPatternU32(target, tile);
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
	const res = device.createBuffer({ size: maxTimestamps * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
	const read = device.createBuffer({ size: maxTimestamps * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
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
	h1.textContent = `Inkling Q25_G64 Streaming K=1 MoE Bench — ${report.ok ? "ALL PASS" : "FAILED"}`;
	h1.style.color = report.ok ? "#22c55e" : "#ef4444";
	root.appendChild(h1);

	const meta = document.createElement("p");
	meta.textContent = `Adapter: ${report.adapter} (${report.architecture}) | Subgroups: ${report.usesSubgroups} | Timestamps: ${report.hasTimestamps} | GPUDevice: ${report.deviceCount}/1 | GPU Errors: ${report.gpuErrors.length}`;
	root.appendChild(meta);

	const s = report.summary;
	const banner = document.createElement("div");
	banner.style.padding = "10px 14px";
	banner.style.margin = "10px 0";
	banner.style.background = "#111827";
	banner.style.border = "1px solid #374151";
	banner.style.borderRadius = "8px";
	banner.textContent =
		`48-Visit Cold DRAM — Q25 KStep: ${s.legacyQ25KStep48vMs.toFixed(2)} ms -> Best Q25 Stream (${s.bestQ25Variant}): ${s.bestQ25Stream48vMs.toFixed(2)} ms (${s.q25SpeedupVsKStep.toFixed(2)}x) | Q3 Stream Anchor: ${s.q3Stream48vMs.toFixed(2)} ms | balanced-9.3gib (36v Q25 + 12v Q3): ${s.balanced93Gib48vMs.toFixed(2)} ms (Q25/Q3 = ${s.q25VsQ3Ratio.toFixed(2)}x)`;
	root.appendChild(banner);

	const h2c = document.createElement("h2");
	h2c.textContent = `Verification Checks (${report.checks.filter((c) => c.pass).length}/${report.checks.length} PASS)`;
	root.appendChild(h2c);
	const ul = document.createElement("ul");
	for (const c of report.checks) {
		const li = document.createElement("li");
		li.style.color = c.pass ? "#86efac" : "#fca5a5";
		li.textContent = `[${c.pass ? "PASS" : "FAIL"}] ${c.name}: ${c.detail}`;
		ul.appendChild(li);
	}
	root.appendChild(ul);

	const h2t = document.createElement("h2");
	h2t.textContent = "Q25_G64 Cold-DRAM 32-Visit A/B vs Landed q25KStep & Q3_G64 Stream (H=2304, I=1152, topK=8, 700 MB Q25 / 828 MB Q3)";
	root.appendChild(h2t);
	const tbl = document.createElement("table");
	tbl.style.borderCollapse = "collapse";
	tbl.style.width = "100%";
	tbl.style.fontSize = "12px";
	const hdr = document.createElement("tr");
	for (const col of ["Variant", "Fmt", "GateUp (ms)", "Down (ms)", "Total 32v (ms)", "Proj 48v (ms)", "Cold BW (GB/s)", "vs q25KStep", "MaxAbs vs Ref"]) {
		const th = document.createElement("th");
		th.textContent = col;
		th.style.border = "1px solid #374151";
		th.style.padding = "4px 6px";
		th.style.textAlign = "left";
		hdr.appendChild(th);
	}
	tbl.appendChild(hdr);
	for (const r of [...report.q25ColdAB, report.q3Anchor]) {
		const tr = document.createElement("tr");
		for (const val of [
			r.name,
			r.format.toUpperCase(),
			r.gateUpMs?.toFixed(3) ?? "—",
			r.downMs?.toFixed(3) ?? "—",
			r.totalMs.toFixed(3),
			r.projected48vMs.toFixed(2),
			r.effectiveGBs.toFixed(1),
			`${r.speedupVsQ25KStep.toFixed(2)}x`,
			r.maxAbsVsRef?.toExponential(2) ?? "—",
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
}

async function runBench(): Promise<void> {
	const checks: CheckResult[] = [];
	const gpuErrors: string[] = [];

	const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
	if (!adapter) throw new Error("No WebGPU adapter");
	const reqFeatures: GPUFeatureName[] = [];
	if (adapter.features.has("subgroups")) reqFeatures.push("subgroups");
	if (adapter.features.has("timestamp-query")) reqFeatures.push("timestamp-query");
	const device = await adapter.requestDevice({
		requiredFeatures: reqFeatures,
		requiredLimits: {
			maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 1024 * 1024 * 1024),
			maxBufferSize: Math.min(adapter.limits.maxBufferSize, 1024 * 1024 * 1024),
		},
	});
	device.addEventListener("uncapturederror", (ev) => {
		gpuErrors.push(ev.error.message);
	});
	device.pushErrorScope("validation");

	const info = (adapter as GPUAdapter & { info?: { vendor?: string; architecture?: string } }).info;
	const adapterName = info?.vendor ?? "unknown";
	const archName = info?.architecture ?? "unknown";
	const streamPipes = createStreamingMoePipelines(device);
	const q25DefaultSg = createQ25StreamingPipelines(device);
	const q25DefaultWg = createQ25StreamingPipelines(device, { forceWorkgroupFallback: true });
	const ts = createTimestampHelper(device, 32);

	// ------------------------------------------------------------------ Check 1 & 2: Exact Parity across ALL 4 Decode Modes + WG Fallback + Landed q25KStep
	{
		const H = 512;
		const I = 256;
		const E = 16;
		const topK = 8;
		const x = randnArray(H, 701, 0.25);
		const w13F = randnArray(E * 2 * I * H, 702, 0.06);
		const w2F = randnArray(E * H * I, 703, 0.06);
		const ids = new Uint32Array([0, 2, 4, 6, 8, 10, 12, 14]);
		const gates = new Float32Array([0.22, 0.18, 0.15, 0.13, 0.11, 0.09, 0.07, 0.05]);

		const q13 = quantizeQ25Cpu(w13F, E, 2 * I, H);
		const q2 = quantizeQ25Cpu(w2F, E, H, I);
		const cpuRef = referenceStreamingMoeFfn(x, dequantizeQ25Cpu(q13), dequantizeQ25Cpu(q2), ids, gates, H, I);

		const w13P = mkBuf(device, q13.packed, GPUBufferUsage.STORAGE);
		const w13S = mkBuf(device, q13.scales, GPUBufferUsage.STORAGE);
		const w2P = mkBuf(device, q2.packed, GPUBufferUsage.STORAGE);
		const w2S = mkBuf(device, q2.scales, GPUBufferUsage.STORAGE);
		const xBuf = mkBuf(device, x, GPUBufferUsage.STORAGE);
		const idsBuf = mkBuf(device, ids, GPUBufferUsage.STORAGE);
		const gatesBuf = mkBuf(device, gates, GPUBufferUsage.STORAGE);
		const actBuf = mkEmptyBuf(device, topK * I * 4, GPUBufferUsage.STORAGE);
		const partialBuf = mkEmptyBuf(device, topK * H * 4, GPUBufferUsage.STORAGE);
		const outBuf = mkEmptyBuf(device, H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
		const redU = mkBuf(device, streamingReduceUniform(H, topK, false), GPUBufferUsage.UNIFORM);

		const runMode = async (mode: Q25DecodeMode, useSg: boolean, rowsPerGroup: 1 | 2 = 1): Promise<Float32Array> => {
			const guSpec: Q25StreamingSpec = { decodeMode: mode, lanesPerRow: 4, rowsPerGroup, wgThreads: 64, useSubgroups: useSg };
			const dnSpec: Q25StreamingSpec = { decodeMode: mode, lanesPerRow: 2, rowsPerGroup, wgThreads: 64, useSubgroups: useSg };
			const gu = createQ25StreamingPipeline(device, guSpec, "gateUp");
			const dn = createQ25StreamingPipeline(device, dnSpec, "down");
			const guD = q25StreamingDispatch(guSpec, I, H, topK);
			const dnD = q25StreamingDispatch(dnSpec, H, I, topK);
			const guU = mkBuf(device, guD.uniform, GPUBufferUsage.UNIFORM);
			const dnU = mkBuf(device, dnD.uniform, GPUBufferUsage.UNIFORM);
			const enc = device.createCommandEncoder();
			const p = enc.beginComputePass();
			p.setPipeline(gu);
			p.setBindGroup(0, device.createBindGroup({
				layout: gu.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: w13P } },
					{ binding: 1, resource: { buffer: w13S } },
					{ binding: 2, resource: { buffer: xBuf } },
					{ binding: 3, resource: { buffer: actBuf } },
					{ binding: 4, resource: { buffer: guU } },
					{ binding: 5, resource: { buffer: idsBuf } },
				],
			}));
			p.dispatchWorkgroups(guD.wgX, guD.wgY);
			p.setPipeline(dn);
			p.setBindGroup(0, device.createBindGroup({
				layout: dn.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: w2P } },
					{ binding: 1, resource: { buffer: w2S } },
					{ binding: 2, resource: { buffer: actBuf } },
					{ binding: 3, resource: { buffer: partialBuf } },
					{ binding: 4, resource: { buffer: dnU } },
					{ binding: 5, resource: { buffer: idsBuf } },
					{ binding: 6, resource: { buffer: gatesBuf } },
				],
			}));
			p.dispatchWorkgroups(dnD.wgX, dnD.wgY);
			p.setPipeline(streamPipes.reduceTopK);
			p.setBindGroup(0, device.createBindGroup({
				layout: streamPipes.reduceTopK.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: redU } },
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

		const useSg = q25DefaultSg.usesSubgroups;
		const outConst = await runMode("pair_const", useSg, 1);
		const outWgLut = await runMode("pair_wg", useSg, 2);
		const outQuad = await runMode("quad_f16", useSg, 1);
		const outPoly = await runMode("poly", useSg, 1);
		const outPortableWg = await runMode("pair_wg", false, 2);
		const outQuadWg = await runMode("quad_f16", false, 2);

		const cConst = compareArrays(outConst, cpuRef.out);
		const cWgLut = compareArrays(outWgLut, cpuRef.out);
		const cQuad = compareArrays(outQuad, cpuRef.out);
		const cPoly = compareArrays(outPoly, cpuRef.out);
		const cPortPair = compareArrays(outPortableWg, outWgLut);
		const cPortQuad = compareArrays(outQuadWg, outQuad);

		// Also check quad_f16 against exact IEEE f16-rounded LM5 levels on CPU (verifies zero LUT indexing bug!)
		const roundF16 = (v: number) => {
			const f32 = new Float32Array([v]);
			const u32 = new Uint32Array(f32.buffer)[0]!;
			const sign = (u32 >>> 16) & 0x8000;
			const exp = ((u32 >>> 23) & 0xff) - 127 + 15;
			const mant = (u32 >>> 13) & 0x03ff;
			const roundBit = (u32 >>> 12) & 1;
			const h = sign | (exp << 10) | (mant + roundBit);
			const s = (h >>> 15) & 1;
			const e = (h >>> 10) & 31;
			const m = h & 1023;
			return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + m / 1024);
		};
		const deqF16Lm5 = (t: ReturnType<typeof quantizeQ25Cpu>) => {
			const exact = dequantizeQ25Cpu(t);
			const r1724 = roundF16(1.724148) / 1.724148;
			const r0764 = roundF16(0.764595) / 0.764595;
			const out = new Float32Array(exact.length);
			// Recompute exact f16-LM5 dequant cleanly via scale-independent ratio on the 2 non-zero magnitudes
			const totalRows = t.experts * t.rowsPerExpert;
			const groupsPerRow = t.cols / 64;
			const scPR = t.cols / 128;
			const f16Lvls = [-roundF16(1.724148), -roundF16(0.764595), 0, roundF16(0.764595), roundF16(1.724148)];
			void r1724;
			void r0764;
			const fromF16 = (h: number) => {
				const s = (h >>> 15) & 1;
				const e = (h >>> 10) & 31;
				const m = h & 1023;
				return e === 0 ? (s ? -1 : 1) * Math.pow(2, -14) * (m / 1024) : (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + m / 1024);
			};
			const decQ = (code: number, sc: number, off: number) => {
				const q0 = (code * 52429) >>> 18;
				const d0 = code - q0 * 5;
				const q1 = (q0 * 52429) >>> 18;
				const d1 = q0 - q1 * 5;
				const q2 = (q1 * 52429) >>> 18;
				const d2 = q1 - q2 * 5;
				out[off] = f16Lvls[d0]! * sc;
				out[off + 1] = f16Lvls[d1]! * sc;
				out[off + 2] = f16Lvls[d2]! * sc;
				out[off + 3] = f16Lvls[q2]! * sc;
			};
			for (let r = 0; r < totalRows; r++) {
				for (let g = 0; g < groupsPerRow; g++) {
					const sw = t.scales[r * scPR + (g >>> 1)]!;
					const sc = fromF16((g & 1) === 0 ? sw & 0xffff : (sw >>> 16) & 0xffff);
					const wb = (r * groupsPerRow + g) * Q25_WORDS_PER_GROUP;
					const go = r * t.cols + g * 64;
					let q15 = 0;
					for (let w = 0; w < 5; w++) {
						const word = t.packed[wb + w]!;
						decQ(word & 0x3ff, sc, go + w * 12);
						decQ((word >>> 10) & 0x3ff, sc, go + w * 12 + 4);
						decQ((word >>> 20) & 0x3ff, sc, go + w * 12 + 8);
						q15 |= ((word >>> 30) & 3) << (w * 2);
					}
					decQ(q15, sc, go + 60);
				}
			}
			return out;
		};
		const cpuRefF16 = referenceStreamingMoeFfn(x, deqF16Lm5(q13), deqF16Lm5(q2), ids, gates, H, I);
		const cQuadExactF16 = compareArrays(outQuad, cpuRefF16.out);

		checks.push({
			name: "q25-all-4-decode-modes-vs-cpu",
			pass:
				cConst.nonFinite === 0 &&
				cConst.maxAbs < 1e-5 &&
				cWgLut.maxAbs < 1e-5 &&
				cPoly.maxAbs < 1e-5 &&
				cQuadExactF16.maxAbs < 1e-5 &&
				cQuad.maxAbs < 5e-4 &&
				cQuad.relL2 < 1e-3 &&
				cPortPair.maxAbs < 1e-6 &&
				cPortQuad.maxAbs < 1e-6,
			detail: `pair_const=${cConst.maxAbs.toExponential(2)} | pair_wg=${cWgLut.maxAbs.toExponential(2)} | poly=${cPoly.maxAbs.toExponential(2)} | quad_f16 vsF16CPU=${cQuadExactF16.maxAbs.toExponential(2)} vsF32CPU=${cQuad.maxAbs.toExponential(2)} (relL2=${cQuad.relL2.toExponential(2)}) | wgFallback pair=${cPortPair.maxAbs.toExponential(2)} quad=${cPortQuad.maxAbs.toExponential(2)}`,
		});

		// Verify default pipeline bundle (sg vs wg)
		const runDefaultBundle = async (bundle: typeof q25DefaultSg) => {
			const guD = q25StreamingDispatch(bundle.gateUpSpec, I, H, topK);
			const dnD = q25StreamingDispatch(bundle.downSpec, H, I, topK);
			const guU = mkBuf(device, guD.uniform, GPUBufferUsage.UNIFORM);
			const dnU = mkBuf(device, dnD.uniform, GPUBufferUsage.UNIFORM);
			const enc = device.createCommandEncoder();
			const p = enc.beginComputePass();
			p.setPipeline(bundle.gateUp);
			p.setBindGroup(0, device.createBindGroup({
				layout: bundle.gateUp.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: w13P } },
					{ binding: 1, resource: { buffer: w13S } },
					{ binding: 2, resource: { buffer: xBuf } },
					{ binding: 3, resource: { buffer: actBuf } },
					{ binding: 4, resource: { buffer: guU } },
					{ binding: 5, resource: { buffer: idsBuf } },
				],
			}));
			p.dispatchWorkgroups(guD.wgX, guD.wgY);
			p.setPipeline(bundle.down);
			p.setBindGroup(0, device.createBindGroup({
				layout: bundle.down.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: w2P } },
					{ binding: 1, resource: { buffer: w2S } },
					{ binding: 2, resource: { buffer: actBuf } },
					{ binding: 3, resource: { buffer: partialBuf } },
					{ binding: 4, resource: { buffer: dnU } },
					{ binding: 5, resource: { buffer: idsBuf } },
					{ binding: 6, resource: { buffer: gatesBuf } },
				],
			}));
			p.dispatchWorkgroups(dnD.wgX, dnD.wgY);
			p.setPipeline(streamPipes.reduceTopK);
			p.setBindGroup(0, device.createBindGroup({
				layout: streamPipes.reduceTopK.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: redU } },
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
		const defSgOut = await runDefaultBundle(q25DefaultSg);
		const defWgOut = await runDefaultBundle(q25DefaultWg);
		const cDef = compareArrays(defSgOut, defWgOut);
		checks.push({
			name: "q25-default-bundle-sg-vs-wg",
			pass: cDef.nonFinite === 0 && cDef.maxAbs < 1e-6,
			detail: `default bundle (${q25DefaultSg.gateUpSpec.decodeMode}) sg vs wg maxAbs=${cDef.maxAbs.toExponential(2)}`,
		});

		w13P.destroy();
		w13S.destroy();
		w2P.destroy();
		w2S.destroy();
		xBuf.destroy();
		idsBuf.destroy();
		gatesBuf.destroy();
		actBuf.destroy();
		partialBuf.destroy();
		outBuf.destroy();
		redU.destroy();
	}

	// ------------------------------------------------------------------ Cold-DRAM 32-Visit A/B Setup (H=2304, I=1152, E=64, topK=8)
	const H_FULL = 2304;
	const I_FULL = 1152;
	const E_FULL = 64;
	const TOPK = 8;
	const VISITS = 8; // 8 * 8 = 64 disjoint experts
	const SWEEP_REPS = 4; // 32 cold visits per single timestamp pair -> 700 MB Q25 / 828 MB Q3!
	const TOTAL_VISITS = VISITS * SWEEP_REPS;
	const ROUNDS = 5;

	const sconvPipe = device.createComputePipeline({
		label: "q25_bench_sconv",
		layout: "auto",
		compute: { module: device.createShaderModule({ code: INKLING_STATIC_SCONV_WGSL }), entryPoint: "main" },
	});
	const vecAddPipe = device.createComputePipeline({
		label: "q25_bench_vec_add",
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

	const xFullBuf = mkBuf(device, randnArray(H_FULL, 801, 0.2), GPUBufferUsage.STORAGE);
	const gatesFullBuf = mkBuf(device, new Float32Array([0.2, 0.17, 0.15, 0.13, 0.11, 0.09, 0.08, 0.07]), GPUBufferUsage.STORAGE);
	const actFullBuf = mkEmptyBuf(device, TOPK * I_FULL * 4, GPUBufferUsage.STORAGE);
	const partialFullBuf = mkEmptyBuf(device, TOPK * H_FULL * 4, GPUBufferUsage.STORAGE);
	const moeOutFullBuf = mkEmptyBuf(device, H_FULL * 4, GPUBufferUsage.STORAGE);
	const convOutFullBuf = mkEmptyBuf(device, H_FULL * 4, GPUBufferUsage.STORAGE);
	const resFullBuf = mkBuf(device, randnArray(H_FULL, 802, 0.25), GPUBufferUsage.STORAGE);
	const finalOutFullBuf = mkEmptyBuf(device, H_FULL * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
	const convWFullBuf = mkBuf(device, packBf16(randnArray(H_FULL * 4, 803, 0.2)), GPUBufferUsage.STORAGE);
	const convStateInit = randnArray(3 * H_FULL, 804, 0.15);
	const convStateFullBuf = mkBuf(device, convStateInit, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
	const sconvParamsBuf = mkBuf(device, new Uint32Array([H_FULL, 0, 0, 0]), GPUBufferUsage.UNIFORM);
	const fusedParamsBuf = mkBuf(device, streamingReduceUniform(H_FULL, TOPK, false), GPUBufferUsage.UNIFORM);
	const visitIdsBufs = Array.from({ length: VISITS }, (_, v) =>
		mkBuf(device, new Uint32Array(Array.from({ length: TOPK }, (_, k) => v * TOPK + k)), GPUBufferUsage.STORAGE),
	);

	// ------------------------------------------------------------------ Check 3: Q25 Cold-DRAM 32-Visit A/B (700 MB/sweep)
	const q25ColdAB: ColdTimingRow[] = [];
	let baseQ25TotMs = 1;
	{
		const w13PackArr = new Uint32Array(E_FULL * 2 * I_FULL * (H_FULL / 64) * Q25_WORDS_PER_GROUP);
		const w13ScArr = new Uint32Array(E_FULL * 2 * I_FULL * (H_FULL / 128));
		const w2PackArr = new Uint32Array(E_FULL * H_FULL * (I_FULL / 64) * Q25_WORDS_PER_GROUP);
		const w2ScArr = new Uint32Array(E_FULL * H_FULL * (I_FULL / 128));
		fillValidQ25Packed(w13PackArr, 901);
		fillSafeF16Scales(w13ScArr, 902);
		fillValidQ25Packed(w2PackArr, 903);
		fillSafeF16Scales(w2ScArr, 904);

		const totalBytes = (w13PackArr.byteLength + w13ScArr.byteLength + w2PackArr.byteLength + w2ScArr.byteLength) * SWEEP_REPS;
		const w13P = mkBuf(device, w13PackArr, GPUBufferUsage.STORAGE);
		const w13S = mkBuf(device, w13ScArr, GPUBufferUsage.STORAGE);
		const w2P = mkBuf(device, w2PackArr, GPUBufferUsage.STORAGE);
		const w2S = mkBuf(device, w2ScArr, GPUBufferUsage.STORAGE);

		interface Q25Cand {
			name: string;
			runTimed: (enc: GPUCommandEncoder, withTs: boolean) => void;
			runVisit0: () => Promise<Float32Array>;
			destroy: () => void;
		}

		// Landed q25KStep baseline
		const kstepPipes = createQ25KStepPipelines(device, { gateCap: 4, upCap: 25 });
		const makeKStepBase = (): Q25Cand => {
			const tilesBuf = mkEmptyBuf(device, TOPK * 48, GPUBufferUsage.STORAGE);
			const indGuBuf = mkEmptyBuf(device, 16, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT);
			const indDnBuf = mkEmptyBuf(device, 16, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT);
			const guWgX = Math.ceil(I_FULL / KSTEP_BN_GATEUP);
			const dnWgX = Math.ceil(H_FULL / KSTEP_BN_DOWN);
			const buildU = mkBuf(device, kstepPlanUniform(1, TOPK, E_FULL, guWgX, dnWgX), GPUBufferUsage.UNIFORM);
			const guU = mkBuf(device, q25KStepDims(I_FULL, H_FULL, TOPK, TOPK), GPUBufferUsage.UNIFORM);
			const dnU = mkBuf(device, q25KStepDims(H_FULL, I_FULL, TOPK, TOPK), GPUBufferUsage.UNIFORM);
			const redU = mkBuf(device, reduceTokensUniform(1, H_FULL, TOPK, false), GPUBufferUsage.UNIFORM);

			const buildBgs = visitIdsBufs.map((idsB) =>
				device.createBindGroup({
					layout: kstepPipes.buildTiles.getBindGroupLayout(0),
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
				layout: kstepPipes.gateUp.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: w13P } },
					{ binding: 1, resource: { buffer: w13S } },
					{ binding: 2, resource: { buffer: xFullBuf } },
					{ binding: 3, resource: { buffer: actFullBuf } },
					{ binding: 4, resource: { buffer: guU } },
					{ binding: 5, resource: { buffer: tilesBuf } },
				],
			});
			const dnBg = device.createBindGroup({
				layout: kstepPipes.down.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: w2P } },
					{ binding: 1, resource: { buffer: w2S } },
					{ binding: 2, resource: { buffer: actFullBuf } },
					{ binding: 3, resource: { buffer: partialFullBuf } },
					{ binding: 4, resource: { buffer: dnU } },
					{ binding: 5, resource: { buffer: tilesBuf } },
					{ binding: 6, resource: { buffer: gatesFullBuf } },
				],
			});
			const redBg = device.createBindGroup({
				layout: kstepPipes.reduceTokens.getBindGroupLayout(0),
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
				name: "legacy_q25_kstep_k1",
				runTimed: (enc, withTs) => {
					if (withTs) {
						const pGu = enc.beginComputePass({ timestampWrites: ts.passWrites(0) });
						for (let rep = 0; rep < SWEEP_REPS; rep++) {
							for (let vi = 0; vi < VISITS; vi++) {
								pGu.setPipeline(kstepPipes.buildTiles);
								pGu.setBindGroup(0, buildBgs[vi]!);
								pGu.dispatchWorkgroups(1);
								pGu.setPipeline(kstepPipes.gateUp);
								pGu.setBindGroup(0, guBg);
								pGu.dispatchWorkgroups(guWgX, TOPK);
							}
						}
						pGu.end();

						const pDn = enc.beginComputePass({ timestampWrites: ts.passWrites(1) });
						for (let rep = 0; rep < SWEEP_REPS; rep++) {
							for (let vi = 0; vi < VISITS; vi++) {
								pDn.setPipeline(kstepPipes.buildTiles);
								pDn.setBindGroup(0, buildBgs[vi]!);
								pDn.dispatchWorkgroups(1);
								pDn.setPipeline(kstepPipes.down);
								pDn.setBindGroup(0, dnBg);
								pDn.dispatchWorkgroups(dnWgX, TOPK);
							}
						}
						pDn.end();
					}

					const pFull = enc.beginComputePass(withTs ? { timestampWrites: ts.passWrites(2) } : undefined);
					for (let rep = 0; rep < SWEEP_REPS; rep++) {
						for (let vi = 0; vi < VISITS; vi++) {
							pFull.setPipeline(kstepPipes.buildTiles);
							pFull.setBindGroup(0, buildBgs[vi]!);
							pFull.dispatchWorkgroups(1);
							pFull.setPipeline(kstepPipes.gateUp);
							pFull.setBindGroup(0, guBg);
							pFull.dispatchWorkgroups(guWgX, TOPK);
							pFull.setPipeline(kstepPipes.down);
							pFull.setBindGroup(0, dnBg);
							pFull.dispatchWorkgroups(dnWgX, TOPK);
							pFull.setPipeline(kstepPipes.reduceTokens);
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
					device.queue.writeBuffer(convStateFullBuf, 0, toOwnedArrayBuffer(convStateInit));
					const enc = device.createCommandEncoder();
					const p = enc.beginComputePass();
					p.setPipeline(kstepPipes.buildTiles);
					p.setBindGroup(0, buildBgs[0]!);
					p.dispatchWorkgroups(1);
					p.setPipeline(kstepPipes.gateUp);
					p.setBindGroup(0, guBg);
					p.dispatchWorkgroups(guWgX, TOPK);
					p.setPipeline(kstepPipes.down);
					p.setBindGroup(0, dnBg);
					p.dispatchWorkgroups(dnWgX, TOPK);
					p.setPipeline(kstepPipes.reduceTokens);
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

		const makeStreamCand = (name: string, guSpec: Q25StreamingSpec, dnSpec: Q25StreamingSpec): Q25Cand => {
			const gu = createQ25StreamingPipeline(device, guSpec, "gateUp");
			const dn = createQ25StreamingPipeline(device, dnSpec, "down");
			const guD = q25StreamingDispatch(guSpec, I_FULL, H_FULL, TOPK);
			const dnD = q25StreamingDispatch(dnSpec, H_FULL, I_FULL, TOPK);
			const guU = mkBuf(device, guD.uniform, GPUBufferUsage.UNIFORM);
			const dnU = mkBuf(device, dnD.uniform, GPUBufferUsage.UNIFORM);
			const guBgs = visitIdsBufs.map((idsB) =>
				device.createBindGroup({
					layout: gu.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: w13P } },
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
						{ binding: 0, resource: { buffer: w2P } },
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
				layout: streamPipes.fusedTopKSconvAdd.getBindGroupLayout(0),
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
							pFull.setPipeline(streamPipes.fusedTopKSconvAdd);
							pFull.setBindGroup(0, fusedBg);
							pFull.dispatchWorkgroups(Math.ceil(H_FULL / 64));
						}
					}
					pFull.end();
				},
				runVisit0: async () => {
					device.queue.writeBuffer(convStateFullBuf, 0, toOwnedArrayBuffer(convStateInit));
					const enc = device.createCommandEncoder();
					const p = enc.beginComputePass();
					p.setPipeline(gu);
					p.setBindGroup(0, guBgs[0]!);
					p.dispatchWorkgroups(guD.wgX, guD.wgY);
					p.setPipeline(dn);
					p.setBindGroup(0, dnBgs[0]!);
					p.dispatchWorkgroups(dnD.wgX, dnD.wgY);
					p.setPipeline(streamPipes.fusedTopKSconvAdd);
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

		const useSg = q25DefaultSg.usesSubgroups;
		const cands: Q25Cand[] = [
			makeKStepBase(),
			makeStreamCand(
				"q25_poly_L4_L2_R1_T64",
				{ decodeMode: "poly", lanesPerRow: 4, rowsPerGroup: 1, wgThreads: 64, useSubgroups: useSg },
				{ decodeMode: "poly", lanesPerRow: 2, rowsPerGroup: 1, wgThreads: 64, useSubgroups: useSg },
			),
			makeStreamCand(
				"q25_pair_const_L4_L2_R1_T64",
				{ decodeMode: "pair_const", lanesPerRow: 4, rowsPerGroup: 1, wgThreads: 64, useSubgroups: useSg },
				{ decodeMode: "pair_const", lanesPerRow: 2, rowsPerGroup: 1, wgThreads: 64, useSubgroups: useSg },
			),
			makeStreamCand(
				"q25_pair_wg_L4_L2_R1_T64",
				{ decodeMode: "pair_wg", lanesPerRow: 4, rowsPerGroup: 1, wgThreads: 64, useSubgroups: useSg },
				{ decodeMode: "pair_wg", lanesPerRow: 2, rowsPerGroup: 1, wgThreads: 64, useSubgroups: useSg },
			),
			makeStreamCand(
				"q25_pair_wg_L4_L4_R1_T64",
				{ decodeMode: "pair_wg", lanesPerRow: 4, rowsPerGroup: 1, wgThreads: 64, useSubgroups: useSg },
				{ decodeMode: "pair_wg", lanesPerRow: 4, rowsPerGroup: 1, wgThreads: 64, useSubgroups: useSg },
			),
			makeStreamCand(
				"q25_quad_f16_L4_L2_R1_T64",
				{ decodeMode: "quad_f16", lanesPerRow: 4, rowsPerGroup: 1, wgThreads: 64, useSubgroups: useSg },
				{ decodeMode: "quad_f16", lanesPerRow: 2, rowsPerGroup: 1, wgThreads: 64, useSubgroups: useSg },
			),
			makeStreamCand(
				"q25_quad_f16_L4_L4_R1_T128",
				{ decodeMode: "quad_f16", lanesPerRow: 4, rowsPerGroup: 1, wgThreads: 128, useSubgroups: useSg },
				{ decodeMode: "quad_f16", lanesPerRow: 4, rowsPerGroup: 1, wgThreads: 128, useSubgroups: useSg },
			),
			makeStreamCand(
				"q25_quad_f16_L8_L4_R1_T128",
				{ decodeMode: "quad_f16", lanesPerRow: 8, rowsPerGroup: 1, wgThreads: 128, useSubgroups: useSg },
				{ decodeMode: "quad_f16", lanesPerRow: 4, rowsPerGroup: 1, wgThreads: 128, useSubgroups: useSg },
			),
			makeStreamCand(
				"q25_quad_f16_L4_L2_R2_T128",
				{ decodeMode: "quad_f16", lanesPerRow: 4, rowsPerGroup: 2, wgThreads: 128, useSubgroups: useSg },
				{ decodeMode: "quad_f16", lanesPerRow: 2, rowsPerGroup: 2, wgThreads: 128, useSubgroups: useSg },
			),
		];

		// Parity check every candidate on visit 0 vs landed q25KStep
		const refVisit0 = await cands[0]!.runVisit0();
		const maxAbsMap = new Map<string, number>();
		let worstExactParity = 0;
		let worstF16Parity = 0;
		for (const c of cands) {
			const out = await c.runVisit0();
			const diff = compareArrays(out, refVisit0);
			maxAbsMap.set(c.name, diff.maxAbs);
			if (c.name.includes("quad_f16")) {
				worstF16Parity = Math.max(worstF16Parity, diff.maxAbs);
			} else {
				worstExactParity = Math.max(worstExactParity, diff.maxAbs);
			}
		}

		// Warmup
		{
			const enc = device.createCommandEncoder();
			cands[0]!.runTimed(enc, false);
			device.queue.submit([enc.finish()]);
			await device.queue.onSubmittedWorkDone();
		}

		const stats = new Map<string, { gu: number[]; dn: number[]; tot: number[] }>();
		for (const c of cands) stats.set(c.name, { gu: [], dn: [], tot: [] });
		for (let r = 0; r < ROUNDS; r++) {
			for (let ci = 0; ci < cands.length; ci++) {
				const c = cands[(ci + r) % cands.length]!;
				const enc = device.createCommandEncoder();
				const t0 = performance.now();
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
					device.queue.submit([enc.finish()]);
					await device.queue.onSubmittedWorkDone();
					totMs = performance.now() - t0;
				}
				const st = stats.get(c.name)!;
				st.gu.push(guMs);
				st.dn.push(dnMs);
				st.tot.push(totMs);
			}
		}

		baseQ25TotMs = median(stats.get(cands[0]!.name)!.tot);
		for (const c of cands) {
			const st = stats.get(c.name)!;
			const tot = median(st.tot);
			const perVisit = tot / TOTAL_VISITS;
			q25ColdAB.push({
				name: c.name,
				format: "q25",
				visitsPerSweep: TOTAL_VISITS,
				totalBytesPerSweep: totalBytes,
				gateUpMs: ts.enabled ? median(st.gu) : null,
				downMs: ts.enabled ? median(st.dn) : null,
				totalMs: tot,
				perVisitMs: perVisit,
				projected48vMs: perVisit * 48,
				effectiveGBs: totalBytes / (tot * 1e6),
				speedupVsQ25KStep: baseQ25TotMs / Math.max(1e-6, tot),
				maxAbsVsRef: maxAbsMap.get(c.name) ?? 0,
				roundTotalsMs: st.tot,
			});
			c.destroy();
		}

		const bestQ25 = q25ColdAB.reduce((a, b) => (b.totalMs < a.totalMs ? b : a));
		checks.push({
			name: "q25-cold-dram-32visit-ab",
			pass: worstExactParity < 1e-4 && worstF16Parity < 2e-3 && bestQ25.totalMs > 0,
			detail: `exactParity=${worstExactParity.toExponential(2)} f16Parity=${worstF16Parity.toExponential(2)} | kstep=${q25ColdAB[0]!.projected48vMs.toFixed(2)}ms -> best ${bestQ25.name}=${bestQ25.projected48vMs.toFixed(2)}ms (${bestQ25.speedupVsQ25KStep.toFixed(2)}x, ${bestQ25.effectiveGBs.toFixed(1)} GB/s)`,
		});

		await device.queue.onSubmittedWorkDone();
		w13P.destroy();
		w13S.destroy();
		w2P.destroy();
		w2S.destroy();
	}

	// ------------------------------------------------------------------ Check 4: Same-Session Q3_G64 Stream Anchor (828 MB/sweep)
	let q3Anchor!: ColdTimingRow;
	{
		const w13LoArr = new Uint32Array(E_FULL * 2 * I_FULL * (H_FULL / 16));
		const w13HiArr = new Uint32Array(E_FULL * 2 * I_FULL * (H_FULL / 32));
		const w13ScArr = new Uint32Array(E_FULL * 2 * I_FULL * (H_FULL / 128));
		const w2LoArr = new Uint32Array(E_FULL * H_FULL * (I_FULL / 16));
		const w2HiArr = new Uint32Array(E_FULL * H_FULL * (I_FULL / 32));
		const w2ScArr = new Uint32Array(E_FULL * H_FULL * (I_FULL / 128));
		fillRandomU32(w13LoArr, 1001);
		fillRandomU32(w13HiArr, 1002);
		fillSafeF16Scales(w13ScArr, 1003);
		fillRandomU32(w2LoArr, 1004);
		fillRandomU32(w2HiArr, 1005);
		fillSafeF16Scales(w2ScArr, 1006);

		const totalBytes =
			(w13LoArr.byteLength + w13HiArr.byteLength + w13ScArr.byteLength + w2LoArr.byteLength + w2HiArr.byteLength + w2ScArr.byteLength) *
			SWEEP_REPS;
		const w13Lo = mkBuf(device, w13LoArr, GPUBufferUsage.STORAGE);
		const w13Hi = mkBuf(device, w13HiArr, GPUBufferUsage.STORAGE);
		const w13Sc = mkBuf(device, w13ScArr, GPUBufferUsage.STORAGE);
		const w2Lo = mkBuf(device, w2LoArr, GPUBufferUsage.STORAGE);
		const w2Hi = mkBuf(device, w2HiArr, GPUBufferUsage.STORAGE);
		const w2Sc = mkBuf(device, w2ScArr, GPUBufferUsage.STORAGE);

		const guD = streamingMoeDispatch(streamPipes.q3GateUpSpec, I_FULL, H_FULL, TOPK);
		const dnD = streamingMoeDispatch(streamPipes.q3DownSpec, H_FULL, I_FULL, TOPK);
		const guU = mkBuf(device, guD.uniform, GPUBufferUsage.UNIFORM);
		const dnU = mkBuf(device, dnD.uniform, GPUBufferUsage.UNIFORM);
		const guBgs = visitIdsBufs.map((idsB) =>
			device.createBindGroup({
				layout: streamPipes.q3GateUp.getBindGroupLayout(0),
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
				layout: streamPipes.q3Down.getBindGroupLayout(0),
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
			layout: streamPipes.fusedTopKSconvAdd.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: fusedParamsBuf } },
				{ binding: 1, resource: { buffer: partialFullBuf } },
				{ binding: 2, resource: { buffer: convWFullBuf } },
				{ binding: 3, resource: { buffer: convStateFullBuf } },
				{ binding: 4, resource: { buffer: resFullBuf } },
				{ binding: 5, resource: { buffer: finalOutFullBuf } },
			],
		});

		const guArr: number[] = [];
		const dnArr: number[] = [];
		const totArr: number[] = [];
		for (let r = 0; r < ROUNDS; r++) {
			const enc = device.createCommandEncoder();
			const t0 = performance.now();
			if (ts.enabled) {
				const pGu = enc.beginComputePass({ timestampWrites: ts.passWrites(0) });
				pGu.setPipeline(streamPipes.q3GateUp);
				for (let rep = 0; rep < SWEEP_REPS; rep++) {
					for (let vi = 0; vi < VISITS; vi++) {
						pGu.setBindGroup(0, guBgs[vi]!);
						pGu.dispatchWorkgroups(guD.wgX, guD.wgY);
					}
				}
				pGu.end();
				const pDn = enc.beginComputePass({ timestampWrites: ts.passWrites(1) });
				pDn.setPipeline(streamPipes.q3Down);
				for (let rep = 0; rep < SWEEP_REPS; rep++) {
					for (let vi = 0; vi < VISITS; vi++) {
						pDn.setBindGroup(0, dnBgs[vi]!);
						pDn.dispatchWorkgroups(dnD.wgX, dnD.wgY);
					}
				}
				pDn.end();
			}
			const pFull = enc.beginComputePass(ts.enabled ? { timestampWrites: ts.passWrites(2) } : undefined);
			for (let rep = 0; rep < SWEEP_REPS; rep++) {
				for (let vi = 0; vi < VISITS; vi++) {
					pFull.setPipeline(streamPipes.q3GateUp);
					pFull.setBindGroup(0, guBgs[vi]!);
					pFull.dispatchWorkgroups(guD.wgX, guD.wgY);
					pFull.setPipeline(streamPipes.q3Down);
					pFull.setBindGroup(0, dnBgs[vi]!);
					pFull.dispatchWorkgroups(dnD.wgX, dnD.wgY);
					pFull.setPipeline(streamPipes.fusedTopKSconvAdd);
					pFull.setBindGroup(0, fusedBg);
					pFull.dispatchWorkgroups(Math.ceil(H_FULL / 64));
				}
			}
			pFull.end();
			if (ts.enabled) {
				const pairs = await ts.resolve(enc, 3);
				guArr.push(pairs[0]!);
				dnArr.push(pairs[1]!);
				totArr.push(pairs[2]!);
			} else {
				device.queue.submit([enc.finish()]);
				await device.queue.onSubmittedWorkDone();
				guArr.push(0);
				dnArr.push(0);
				totArr.push(performance.now() - t0);
			}
		}
		const tot = median(totArr);
		const perVisit = tot / TOTAL_VISITS;
		q3Anchor = {
			name: "anchor_q3_stream_g32_L8_L4_R2",
			format: "q3",
			visitsPerSweep: TOTAL_VISITS,
			totalBytesPerSweep: totalBytes,
			gateUpMs: ts.enabled ? median(guArr) : null,
			downMs: ts.enabled ? median(dnArr) : null,
			totalMs: tot,
			perVisitMs: perVisit,
			projected48vMs: perVisit * 48,
			effectiveGBs: totalBytes / (tot * 1e6),
			speedupVsQ25KStep: baseQ25TotMs / Math.max(1e-6, tot),
			maxAbsVsRef: null,
			roundTotalsMs: totArr,
		};
		checks.push({
			name: "same-session-q3-stream-anchor",
			pass: tot > 0,
			detail: `Q3 stream 48v=${q3Anchor.projected48vMs.toFixed(2)}ms (${q3Anchor.effectiveGBs.toFixed(1)} GB/s)`,
		});

		await device.queue.onSubmittedWorkDone();
		guU.destroy();
		dnU.destroy();
		w13Lo.destroy();
		w13Hi.destroy();
		w13Sc.destroy();
		w2Lo.destroy();
		w2Hi.destroy();
		w2Sc.destroy();
	}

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
	for (const b of visitIdsBufs) b.destroy();
	ts.destroy();

	const valErr = await device.popErrorScope();
	if (valErr) gpuErrors.push(valErr.message);

	const bestQ25 = q25ColdAB.reduce((a, b) => (b.totalMs < a.totalMs ? b : a));
	const balancedMs = bestQ25.perVisitMs * 36 + q3Anchor.perVisitMs * 12;

	const report: BenchReport = {
		ok: gpuErrors.length === 0 && checks.every((c) => c.pass),
		adapter: adapterName,
		architecture: archName,
		usesSubgroups: q25DefaultSg.usesSubgroups,
		hasTimestamps: ts.enabled,
		gpuErrors,
		deviceCount: 1,
		checks,
		q25ColdAB,
		q3Anchor,
		summary: {
			legacyQ25KStep48vMs: q25ColdAB[0]!.projected48vMs,
			bestQ25Stream48vMs: bestQ25.projected48vMs,
			bestQ25Variant: bestQ25.name,
			q25SpeedupVsKStep: q25ColdAB[0]!.projected48vMs / Math.max(1e-6, bestQ25.projected48vMs),
			q3Stream48vMs: q3Anchor.projected48vMs,
			balanced93Gib48vMs: balancedMs,
			q25VsQ3Ratio: bestQ25.projected48vMs / Math.max(1e-6, q3Anchor.projected48vMs),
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
	if (root) root.textContent = `BENCH ERROR: ${msg}`;
	try {
		await fetch("./api/result", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify({ ok: false, error: msg }),
		});
	} catch {
		// ignore
	}
});
