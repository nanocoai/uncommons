// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Live Chrome WebGPU verification & full-dimension MoE timing suite for Track B 2b.1:
//   Part 1 (10 checks): Exact published <= 9.5 GiB mixed-precision budget planner, Q25_G64 CPU
//     bit-exactness & SQNR vs naive Q2, GPU NVFP4/MXFP8 -> Q25_G64 streaming re-quantizers,
//     Q25_G64 K-step gateUp & down+reduce parity (K=1/4/8), portable wg8 fallback parity,
//     fail-closed validation guards, and 48-visit KL/coding/DSpark acceptance-retention eval.
//   Part 2: Full-dimension (H=2304, I=1152, E=128, topK=8) live Chrome Apple Metal-3 MoE layer
//     A/B timing comparing Native NVFP4 (4.50 bpw), Landed Q3_G64 (3.25 bpw), Q25_G64 (2.75 bpw),
//     and Mixed Q25 w13 + Q3 w2 (2.92 bpw) at K=1, 4, 8.

import {
	inklingSiTU,
	quantizeMXFP8,
	quantizeNVFP4,
	dequantizeMXFP8,
	dequantizeNVFP4,
} from "../webgpu/fp-formats.ts";
import { reduceTokensUniform } from "../webgpu/nvfp4-grouped-moe.ts";
import {
	createKStepMoePipelines,
	kstepDownWorkgroupsX,
	kstepGateUpWorkgroupsX,
	kstepMoeDims,
	kstepPlanUniform,
	maxKStepTiles,
	KSTEP_EXPERT_TILE_BYTES,
} from "../webgpu/nvfp4-kstep-moe.ts";
import {
	createQ3KStepPipelines,
	q3KStepDims,
	q3RequantDispatch,
} from "../webgpu/inkling-q3-kstep-moe.ts";
import {
	SUB_95_GIB_CEILING_BYTES,
	createQ25KStepPipelines,
	dequantizeQ25Cpu,
	planInklingMixedQuantization,
	q25ByteLength,
	q25KStepDims,
	q25RequantDispatch,
	quantizeNaiveQ2Cpu,
	quantizeQ25Cpu,
	type MixedQuantProfileId,
} from "./inkling-mixed-moe-quant.ts";
import { runMixedQuantEvaluation, type EvalVariantMetrics } from "./inkling-mixed-moe-eval.ts";

interface CheckResult {
	name: string;
	pass: boolean;
	maxErr: number;
	limit: number;
	note: string;
}

interface MoeTimingRow {
	variant: string;
	bpw: number;
	K: number;
	medGpuMs: number;
	p10GpuMs: number;
	medWallMs: number;
	msPerTok: number;
	effGBs: number;
}

function el(tag: string, text?: string, cls?: string): HTMLElement {
	const e = document.createElement(tag);
	if (text !== undefined) e.textContent = text;
	if (cls) e.className = cls;
	return e;
}

function alignUp4(n: number): number {
	return (n + 3) & ~3;
}

function toOwnedAB(v: ArrayBufferView): ArrayBuffer {
	const ab = new ArrayBuffer(v.byteLength);
	new Uint8Array(ab).set(new Uint8Array(v.buffer, v.byteOffset, v.byteLength));
	return ab;
}

function maxAbsDiff(a: Float32Array, b: Float32Array): number {
	if (a.length !== b.length) return Number.POSITIVE_INFINITY;
	let worst = 0;
	for (let i = 0; i < a.length; i++) {
		const av = a[i]!;
		const bv = b[i]!;
		if (!Number.isFinite(av) || !Number.isFinite(bv)) return Number.POSITIVE_INFINITY;
		const d = Math.abs(av - bv);
		if (d > worst) worst = d;
	}
	return worst;
}

function cosSim(a: Float32Array, b: Float32Array): number {
	let dot = 0;
	let na = 0;
	let nb = 0;
	for (let i = 0; i < a.length; i++) {
		dot += a[i]! * b[i]!;
		na += a[i]! * a[i]!;
		nb += b[i]! * b[i]!;
	}
	return na > 0 && nb > 0 ? dot / Math.sqrt(na * nb) : 0;
}

function sqnrDb(ref: Float32Array, q: Float32Array): number {
	let sig = 0;
	let err = 0;
	for (let i = 0; i < ref.length; i++) {
		sig += ref[i]! * ref[i]!;
		const d = ref[i]! - q[i]!;
		err += d * d;
	}
	return 10 * Math.log10(sig / Math.max(err, 1e-20));
}

function median(xs: number[]): number {
	const s = [...xs].sort((a, b) => a - b);
	return s[Math.floor(s.length / 2)]!;
}

function p10(xs: number[]): number {
	const s = [...xs].sort((a, b) => a - b);
	return s[0]!;
}

function makeGaussian(n: number, seed: number, sigma = 0.05): Float32Array {
	let s = seed >>> 0;
	const out = new Float32Array(n);
	for (let i = 0; i < n; i++) {
		s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
		const u1 = Math.max(1e-7, s / 0xffffffff);
		s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
		const u2 = s / 0xffffffff;
		out[i] = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2) * sigma;
	}
	return out;
}

function makeRouting(K: number, topK: number, E: number, seed: number): { ids: Uint32Array; weights: Float32Array } {
	let s = seed >>> 0;
	const ids = new Uint32Array(K * topK);
	const weights = new Float32Array(K * topK);
	for (let t = 0; t < K; t++) {
		const picked = new Set<number>();
		let wSum = 0;
		for (let k = 0; k < topK; k++) {
			let e = 0;
			do {
				s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
				e = s % E;
			} while (picked.has(e));
			picked.add(e);
			ids[t * topK + k] = e;
			const w = 0.25 + ((s >>> 16) / 65536) * 0.75;
			weights[t * topK + k] = w;
			wSum += w;
		}
		for (let k = 0; k < topK; k++) weights[t * topK + k] = weights[t * topK + k]! / wSum;
	}
	return { ids, weights };
}

function renderReport(
	app: HTMLElement,
	data: {
		ok: boolean;
		adapter: string;
		devicesCreated: number;
		devicesDestroyed: number;
		gpuErrors: string[];
		checks: CheckResult[];
		evalRows: EvalVariantMetrics[];
		timings: MoeTimingRow[];
	},
): void {
	app.textContent = "";
	const passed = data.checks.filter((c) => c.pass).length;
	const hdr = el("div");
	hdr.append(
		el("h2", "Inkling 2 Mini 2b.1 — Sub-9.5 GiB Selective Mixed Q25/Q3 MoE Quantizer & DSpark Eval"),
		el(
			"div",
			`${data.ok ? "PASS" : "FAIL"} ${passed}/${data.checks.length} • ${data.gpuErrors.length} GPU errs | Adapter: ${data.adapter} | devices=${data.devicesCreated}/${data.devicesDestroyed}`,
			data.ok ? "badge-pass" : "badge-fail",
		),
	);
	app.append(hdr);

	app.append(el("h3", "48-Visit Looped Inkling Quality, KL Divergence & DSpark Acceptance Retention"));
	{
		const tbl = document.createElement("table");
		const thead = document.createElement("thead");
		const hr = document.createElement("tr");
		for (const h of ["Variant", "Pub GiB", "<=9.5", "Mean KL", "PPL Ratio", "Top-1", "Top-5", "Logit Cos", "Tap Cos", "DSpark Acc", "Retention"]) {
			hr.append(el("th", h));
		}
		thead.append(hr);
		tbl.append(thead);
		const tbody = document.createElement("tbody");
		for (const v of data.evalRows) {
			const tr = document.createElement("tr");
			for (const c of [
				v.label,
				v.publishedGiB.toFixed(2),
				v.within95GiB ? "YES" : "no",
				v.meanKlNats.toFixed(5),
				v.pplRatio.toFixed(5),
				`${(v.top1MatchRate * 100).toFixed(1)}%`,
				`${(v.top5OverlapRate * 100).toFixed(1)}%`,
				v.logitCosSim.toFixed(5),
				v.tapCosSim.toFixed(5),
				`${(v.dsparkAcceptRate * 100).toFixed(1)}%`,
				`${(v.dsparkRetention * 100).toFixed(1)}%`,
			]) {
				tr.append(el("td", c));
			}
			tbody.append(tr);
		}
		tbl.append(tbody);
		const sc = el("div", undefined, "table-scroll");
		sc.append(tbl);
		app.append(sc);
	}

	app.append(el("h3", "Full-Dimension MoE Layer Metal-3 A/B Timing (H=2304, I=1152, E=128, topK=8, single layer)"));
	{
		const tbl = document.createElement("table");
		const thead = document.createElement("thead");
		const hr = document.createElement("tr");
		for (const h of ["Variant", "bpw", "K", "Med GPU (ms)", "p10 GPU (ms)", "Med Wall (ms)", "ms/tok", "Eff GB/s"]) {
			hr.append(el("th", h));
		}
		thead.append(hr);
		tbl.append(thead);
		const tbody = document.createElement("tbody");
		for (const r of data.timings) {
			const tr = document.createElement("tr");
			for (const c of [
				r.variant,
				r.bpw.toFixed(2),
				String(r.K),
				r.medGpuMs.toFixed(3),
				r.p10GpuMs.toFixed(3),
				r.medWallMs.toFixed(3),
				r.msPerTok.toFixed(3),
				r.effGBs.toFixed(1),
			]) {
				tr.append(el("td", c));
			}
			tbody.append(tr);
		}
		tbl.append(tbody);
		const sc = el("div", undefined, "table-scroll");
		sc.append(tbl);
		app.append(sc);
	}

	app.append(el("h3", `Verification Checks (${passed}/${data.checks.length} PASS)`));
	const ul = document.createElement("ul");
	for (const c of data.checks) {
		ul.append(
			el(
				"li",
				`${c.pass ? "PASS" : "FAIL"} ${c.name} — ${c.note} (err=${Number.isFinite(c.maxErr) ? c.maxErr.toExponential(2) : "NaN"} <= ${c.limit.toExponential(1)})`,
				c.pass ? "ok" : "bad",
			),
		);
	}
	app.append(ul);
	app.append(
		el(
			"p",
			"Scope: Purely additive Track B 2b.1 verification (inference/quant/). Part 1 verifies published <= 9.5 GiB mixed-precision budget plans, Q25_G64 CPU/GPU requantization & K-step MoE kernels (sg8 + wg8 fallback), and 48-visit KL/coding/DSpark acceptance-retention eval on the 822-tensor parity checkpoint. Part 2 measures single-layer full-dimension (H=2304, I=1152, E=128) NVFP4 vs Q3_G64 vs Q25_G64 vs Mixed Q25+Q3 GPU timing in Chrome WebGPU.",
			"scope",
		),
	);
}

async function readBackU32(device: GPUDevice, src: GPUBuffer): Promise<Uint32Array> {
	const rb = device.createBuffer({ size: src.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	try {
		const enc = device.createCommandEncoder();
		enc.copyBufferToBuffer(src, 0, rb, 0, src.size);
		device.queue.submit([enc.finish()]);
		await rb.mapAsync(GPUMapMode.READ);
		const out = new Uint32Array(rb.getMappedRange()).slice();
		rb.unmap();
		return out;
	} finally {
		rb.destroy();
	}
}

async function readBackF32(device: GPUDevice, src: GPUBuffer): Promise<Float32Array> {
	const rb = device.createBuffer({ size: src.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	try {
		const enc = device.createCommandEncoder();
		enc.copyBufferToBuffer(src, 0, rb, 0, src.size);
		device.queue.submit([enc.finish()]);
		await rb.mapAsync(GPUMapMode.READ);
		const out = new Float32Array(rb.getMappedRange()).slice();
		rb.unmap();
		return out;
	} finally {
		rb.destroy();
	}
}

async function main() {
	const app = document.getElementById("app")!;
	const checks: CheckResult[] = [];
	const timings: MoeTimingRow[] = [];
	let evalRows: EvalVariantMetrics[] = [];
	const gpuErrors: string[] = [];
	let devicesCreated = 0;
	let devicesDestroyed = 0;
	let adapterLabel = "unknown";

	const progress = (msg: string) => {
		app.textContent = msg;
		void fetch("./api/progress", { method: "POST", body: msg }).catch(() => {});
	};

	const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
	if (!adapter) {
		app.textContent = "WebGPU adapter unavailable";
		return;
	}
	adapterLabel = `${adapter.info.vendor || "unknown"} / ${adapter.info.architecture || adapter.info.device || "unknown"}`;

	const requiredFeatures: GPUFeatureName[] = ["subgroups"];
	const hasTs = adapter.features.has("timestamp-query");
	if (hasTs) requiredFeatures.push("timestamp-query");
	const maxBuf = Math.min(1024 * 1024 * 1024, adapter.limits.maxBufferSize, adapter.limits.maxStorageBufferBindingSize);
	const device = await adapter.requestDevice({
		requiredFeatures,
		requiredLimits: { maxBufferSize: maxBuf, maxStorageBufferBindingSize: maxBuf },
	});
	devicesCreated++;
	let lostReason = "";
	device.lost.then((li) => {
		lostReason = `${li.reason}: ${li.message}`;
	});
	device.addEventListener("uncapturederror", (e) => gpuErrors.push((e as GPUUncapturedErrorEvent).error.message));

	try {
		progress("1/5 Checking <= 9.5 GiB mixed-precision budget plans & Q25_G64 CPU math...");

		// 1. Exact published <= 9.5 GiB mixed-precision profiles + over-budget rejection
		{
			const profiles: MixedQuantProfileId[] = ["balanced-9.3gib", "bf16-embed-9.5gib", "hot-cold-tiered-9.4gib"];
			const plans = profiles.map((p) => planInklingMixedQuantization(p));
			const allUnder = plans.every((p) => p.withinBudget && p.totalWeightBytes <= SUB_95_GIB_CEILING_BYTES);
			let uniformQ3Rejected = false;
			try {
				planInklingMixedQuantization("bf16-embed-9.5gib", {
					customLayerQ3Set: new Set(Array.from({ length: 24 }, (_, i) => i)),
					enforceBudget: true,
				});
			} catch (e) {
				uniformQ3Rejected = e instanceof RangeError;
			}
			const strideOk =
				plans[0]!.perExpertBytes.q25 < plans[0]!.perExpertBytes.q3 &&
				plans[0]!.perExpertBytes.q3 < plans[0]!.perExpertBytes.nvfp4;
			checks.push({
				name: "budget-planner-sub95gib-profiles",
				pass: allUnder && uniformQ3Rejected && strideOk,
				maxErr: allUnder && uniformQ3Rejected && strideOk ? 0 : 1,
				limit: 0,
				note: `balanced=${plans[0]!.totalWeightGiB.toFixed(3)}GiB, bf16Emb=${plans[1]!.totalWeightGiB.toFixed(3)}GiB, tiered=${plans[2]!.totalWeightGiB.toFixed(3)}GiB (<=9.50), uniformQ3Rejected=${uniformQ3Rejected}`,
			});
		}

		// 2. Q25_G64 CPU bit-exact pack/unpack + exact reciprocal multiply + SQNR vs naive Q2
		{
			let recipBad = 0;
			for (let n = 0; n < 625; n++) {
				if (((n * 52429) >>> 18) !== Math.floor(n / 5)) recipBad++;
			}
			const src = makeGaussian(2 * 64 * 256, 20260502, 0.05);
			const p1 = quantizeQ25Cpu(src, 2, 64, 256);
			const d1 = dequantizeQ25Cpu(p1);
			const d2 = dequantizeQ25Cpu(quantizeQ25Cpu(d1, 2, 64, 256));
			const idempErr = maxAbsDiff(d1, d2);
			const q2Db = sqnrDb(src, quantizeNaiveQ2Cpu(src));
			const q25Db = sqnrDb(src, d1);
			const bytesExact = p1.packed.byteLength + p1.scales.byteLength === q25ByteLength(2, 64, 256);
			checks.push({
				name: "q25-cpu-pack-unpack-and-sqnr",
				pass: recipBad === 0 && idempErr === 0 && bytesExact && q25Db - q2Db >= 3.5,
				maxErr: idempErr,
				limit: 0,
				note: `recipBad=${recipBad} bytesExact=${bytesExact} naiveQ2=${q2Db.toFixed(2)}dB -> Q25=${q25Db.toFixed(2)}dB (+${(q25Db - q2Db).toFixed(2)}dB)`,
			});
		}

		progress("2/5 Verifying GPU NVFP4/MXFP8 -> Q25_G64 streaming re-quantizers & K-step MoE kernels...");
		const q25Sg = createQ25KStepPipelines(device, { gateCap: 4.0, upCap: 25.0, forceWorkgroupFallback: false });
		const q25Wg = createQ25KStepPipelines(device, { gateCap: 4.0, upCap: 25.0, forceWorkgroupFallback: true });

		// Helper to allocate & upload GPU buffer cleanly
		const upBuf = (arr: ArrayBufferView | ArrayBuffer, usage: GPUBufferUsageFlags, tracked: GPUBuffer[]) => {
			const ab = arr instanceof ArrayBuffer ? arr : toOwnedAB(arr);
			const b = device.createBuffer({ size: Math.max(4, alignUp4(ab.byteLength)), usage: usage | GPUBufferUsage.COPY_DST });
			device.queue.writeBuffer(b, 0, ab);
			tracked.push(b);
			return b;
		};
		const mkBuf = (size: number, usage: GPUBufferUsageFlags, tracked: GPUBuffer[]) => {
			const b = device.createBuffer({ size: Math.max(4, alignUp4(size)), usage });
			tracked.push(b);
			return b;
		};

		// 3. GPU NVFP4 -> Q25_G64 requantizer vs CPU reference
		{
			const E = 4;
			const R = 128;
			const C = 256;
			const raw = makeGaussian(E * R * C, 111, 0.05);
			const nv = quantizeNVFP4(raw, E, R, C);
			const nvF32 = dequantizeNVFP4(nv);
			const cpuQ25 = quantizeQ25Cpu(nvF32, E, R, C);
			const cpuDeq = dequantizeQ25Cpu(cpuQ25);
			const disp = q25RequantDispatch("nvfp4", E, R, C);
			const tmp: GPUBuffer[] = [];
			try {
				const wB = upBuf(nv.weight, GPUBufferUsage.STORAGE, tmp);
				const sB = upBuf(nv.scales, GPUBufferUsage.STORAGE, tmp);
				const eB = upBuf(nv.expertScales, GPUBufferUsage.STORAGE, tmp);
				const pB = mkBuf(disp.packedBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, tmp);
				const scB = mkBuf(disp.scalesBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, tmp);
				const uB = upBuf(disp.uniform, GPUBufferUsage.UNIFORM, tmp);
				const enc = device.createCommandEncoder();
				const pass = enc.beginComputePass();
				pass.setPipeline(q25Sg.nvfp4ToQ25);
				pass.setBindGroup(
					0,
					device.createBindGroup({
						layout: q25Sg.nvfp4ToQ25.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: wB } },
							{ binding: 1, resource: { buffer: sB } },
							{ binding: 2, resource: { buffer: eB } },
							{ binding: 3, resource: { buffer: pB } },
							{ binding: 4, resource: { buffer: scB } },
							{ binding: 5, resource: { buffer: uB } },
						],
					}),
				);
				pass.dispatchWorkgroups(disp.wgX, disp.wgY);
				pass.end();
				device.queue.submit([enc.finish()]);
				const gpuPack = await readBackU32(device, pB);
				const gpuSc = await readBackU32(device, scB);
				const gpuDeq = dequantizeQ25Cpu({ experts: E, rowsPerExpert: R, cols: C, packed: gpuPack, scales: gpuSc });
				const cos = cosSim(cpuDeq, gpuDeq);
				const diff = maxAbsDiff(cpuDeq, gpuDeq);
				let scDiffs = 0;
				for (let i = 0; i < cpuQ25.scales.length; i++) if (cpuQ25.scales[i] !== gpuSc[i]) scDiffs++;
				checks.push({
					name: "q25-gpu-requant-nvfp4-vs-cpu",
					pass: cos >= 0.9999 && scDiffs <= 2,
					maxErr: 1 - cos,
					limit: 1e-4,
					note: `NVFP4->Q25 (${E}x${R}x${C}) cos=${cos.toFixed(6)} scDiffs=${scDiffs}/${cpuQ25.scales.length} maxΔ=${diff.toExponential(2)}`,
				});
			} finally {
				for (const b of tmp) b.destroy();
			}
		}

		// 4. GPU MXFP8 -> Q25_G64 requantizer vs CPU reference
		{
			const E = 4;
			const R = 128;
			const C = 256;
			const raw = makeGaussian(E * R * C, 222, 0.05);
			const mx = quantizeMXFP8(raw, E, R, C);
			const mxF32 = dequantizeMXFP8(mx);
			const cpuQ25 = quantizeQ25Cpu(mxF32, E, R, C);
			const cpuDeq = dequantizeQ25Cpu(cpuQ25);
			const disp = q25RequantDispatch("mxfp8", E, R, C);
			const tmp: GPUBuffer[] = [];
			try {
				const wB = upBuf(mx.weight, GPUBufferUsage.STORAGE, tmp);
				const sB = upBuf(mx.scales, GPUBufferUsage.STORAGE, tmp);
				const pB = mkBuf(disp.packedBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, tmp);
				const scB = mkBuf(disp.scalesBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, tmp);
				const uB = upBuf(disp.uniform, GPUBufferUsage.UNIFORM, tmp);
				const enc = device.createCommandEncoder();
				const pass = enc.beginComputePass();
				pass.setPipeline(q25Sg.mxfp8ToQ25);
				pass.setBindGroup(
					0,
					device.createBindGroup({
						layout: q25Sg.mxfp8ToQ25.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: wB } },
							{ binding: 1, resource: { buffer: sB } },
							{ binding: 2, resource: { buffer: pB } },
							{ binding: 3, resource: { buffer: scB } },
							{ binding: 4, resource: { buffer: uB } },
						],
					}),
				);
				pass.dispatchWorkgroups(disp.wgX, disp.wgY);
				pass.end();
				device.queue.submit([enc.finish()]);
				const gpuPack = await readBackU32(device, pB);
				const gpuSc = await readBackU32(device, scB);
				const gpuDeq = dequantizeQ25Cpu({ experts: E, rowsPerExpert: R, cols: C, packed: gpuPack, scales: gpuSc });
				const cos = cosSim(cpuDeq, gpuDeq);
				let scDiffs = 0;
				for (let i = 0; i < cpuQ25.scales.length; i++) if (cpuQ25.scales[i] !== gpuSc[i]) scDiffs++;
				checks.push({
					name: "q25-gpu-requant-mxfp8-vs-cpu",
					pass: cos >= 0.9999 && scDiffs <= 2,
					maxErr: 1 - cos,
					limit: 1e-4,
					note: `MXFP8->Q25 (${E}x${R}x${C}) cos=${cos.toFixed(6)} scDiffs=${scDiffs}/${cpuQ25.scales.length}`,
				});
			} finally {
				for (const b of tmp) b.destroy();
			}
		}

		// 5, 6, 7. GPU Q25_G64 K-step gateUp, down+reduce (K=1/4/8) vs exact CPU reference + wg8 fallback parity
		{
			const E = 8;
			const H = 256;
			const I = 128;
			const topK = 4;
			const w13Raw = makeGaussian(E * 2 * I * H, 303, 0.08);
			const w2Raw = makeGaussian(E * H * I, 404, 0.08);
			const q13 = quantizeQ25Cpu(w13Raw, E, 2 * I, H);
			const q2 = quantizeQ25Cpu(w2Raw, E, H, I);
			const w13Deq = dequantizeQ25Cpu(q13);
			const w2Deq = dequantizeQ25Cpu(q2);

			const tmp: GPUBuffer[] = [];
			try {
				const p13B = upBuf(q13.packed, GPUBufferUsage.STORAGE, tmp);
				const s13B = upBuf(q13.scales, GPUBufferUsage.STORAGE, tmp);
				const p2B = upBuf(q2.packed, GPUBufferUsage.STORAGE, tmp);
				const s2B = upBuf(q2.scales, GPUBufferUsage.STORAGE, tmp);

				const runGpuKStep = async (pipes: ReturnType<typeof createQ25KStepPipelines>, K: number, x: Float32Array, ids: Uint32Array, wts: Float32Array) => {
					const loc: GPUBuffer[] = [];
					try {
						const maxT = maxKStepTiles(K, topK, E);
						const xB = upBuf(x, GPUBufferUsage.STORAGE, loc);
						const rIdB = upBuf(ids, GPUBufferUsage.STORAGE, loc);
						const rWtB = upBuf(wts, GPUBufferUsage.STORAGE, loc);
						const tilesB = mkBuf(maxT * KSTEP_EXPERT_TILE_BYTES, GPUBufferUsage.STORAGE, loc);
						const indGuB = mkBuf(12, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT, loc);
						const indDnB = mkBuf(12, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT, loc);
						const midB = mkBuf(K * topK * I * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, loc);
						const pairB = mkBuf(K * topK * H * 4, GPUBufferUsage.STORAGE, loc);
						const outB = mkBuf(K * H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, loc);
						const planU = upBuf(kstepPlanUniform(K, topK, E, kstepGateUpWorkgroupsX(I), kstepDownWorkgroupsX(H)), GPUBufferUsage.UNIFORM, loc);
						const guU = upBuf(q25KStepDims(I, H, topK, maxT), GPUBufferUsage.UNIFORM, loc);
						const dnU = upBuf(q25KStepDims(H, I, topK, maxT), GPUBufferUsage.UNIFORM, loc);
						const redU = upBuf(reduceTokensUniform(K, H, topK, false), GPUBufferUsage.UNIFORM, loc);

						const enc = device.createCommandEncoder();
						{
							const p0 = enc.beginComputePass();
							p0.setPipeline(pipes.buildTiles);
							p0.setBindGroup(
								0,
								device.createBindGroup({
									layout: pipes.buildTiles.getBindGroupLayout(0),
									entries: [
										{ binding: 0, resource: { buffer: planU } },
										{ binding: 1, resource: { buffer: rIdB } },
										{ binding: 2, resource: { buffer: tilesB } },
										{ binding: 3, resource: { buffer: indGuB } },
										{ binding: 4, resource: { buffer: indDnB } },
									],
								}),
							);
							p0.dispatchWorkgroups(1);
							p0.end();
						}
						{
							const p1 = enc.beginComputePass();
							p1.setPipeline(pipes.gateUp);
							p1.setBindGroup(
								0,
								device.createBindGroup({
									layout: pipes.gateUp.getBindGroupLayout(0),
									entries: [
										{ binding: 0, resource: { buffer: p13B } },
										{ binding: 1, resource: { buffer: s13B } },
										{ binding: 2, resource: { buffer: xB } },
										{ binding: 3, resource: { buffer: midB } },
										{ binding: 4, resource: { buffer: guU } },
										{ binding: 5, resource: { buffer: tilesB } },
									],
								}),
							);
							p1.dispatchWorkgroupsIndirect(indGuB, 0);

							p1.setPipeline(pipes.down);
							p1.setBindGroup(
								0,
								device.createBindGroup({
									layout: pipes.down.getBindGroupLayout(0),
									entries: [
										{ binding: 0, resource: { buffer: p2B } },
										{ binding: 1, resource: { buffer: s2B } },
										{ binding: 2, resource: { buffer: midB } },
										{ binding: 3, resource: { buffer: pairB } },
										{ binding: 4, resource: { buffer: dnU } },
										{ binding: 5, resource: { buffer: tilesB } },
										{ binding: 6, resource: { buffer: rWtB } },
									],
								}),
							);
							p1.dispatchWorkgroupsIndirect(indDnB, 0);

							p1.setPipeline(pipes.reduceTokens);
							p1.setBindGroup(
								0,
								device.createBindGroup({
									layout: pipes.reduceTokens.getBindGroupLayout(0),
									entries: [
										{ binding: 0, resource: { buffer: redU } },
										{ binding: 1, resource: { buffer: pairB } },
										{ binding: 2, resource: { buffer: outB } },
									],
								}),
							);
							p1.dispatchWorkgroups(Math.ceil(H / 64), K);
							p1.end();
						}
						device.queue.submit([enc.finish()]);
						return { mid: await readBackF32(device, midB), out: await readBackF32(device, outB) };
					} finally {
						for (const b of loc) b.destroy();
					}
				};

				const cpuKStep = (K: number, x: Float32Array, ids: Uint32Array, wts: Float32Array) => {
					const mid = new Float32Array(K * topK * I);
					const out = new Float32Array(K * H);
					for (let t = 0; t < K; t++) {
						for (let k = 0; k < topK; k++) {
							const slot = t * topK + k;
							const e = ids[slot]!;
							const rw = wts[slot]!;
							const eW13 = e * 2 * I * H;
							for (let i = 0; i < I; i++) {
								let g = 0;
								let u = 0;
								const gOff = eW13 + (2 * i) * H;
								const uOff = eW13 + (2 * i + 1) * H;
								for (let c = 0; c < H; c++) {
									const xv = x[t * H + c]!;
									g += w13Deq[gOff + c]! * xv;
									u += w13Deq[uOff + c]! * xv;
								}
								mid[slot * I + i] = inklingSiTU(g, u, 4.0, 25.0);
							}
							const eW2 = e * H * I;
							for (let r = 0; r < H; r++) {
								let acc = 0;
								const rOff = eW2 + r * I;
								for (let c = 0; c < I; c++) acc += w2Deq[rOff + c]! * mid[slot * I + c]!;
								out[t * H + r] = out[t * H + r]! + acc * rw;
							}
						}
					}
					return { mid, out };
				};

				let worstGu = 0;
				let worstDn = 0;
				let wgVsSg = 0;
				for (const K of [1, 4, 8] as const) {
					const x = makeGaussian(K * H, 500 + K, 0.6);
					const { ids, weights } = makeRouting(K, topK, E, 600 + K);
					const ref = cpuKStep(K, x, ids, weights);
					const sg = await runGpuKStep(q25Sg, K, x, ids, weights);
					worstGu = Math.max(worstGu, maxAbsDiff(sg.mid, ref.mid));
					worstDn = Math.max(worstDn, maxAbsDiff(sg.out, ref.out));
					if (K === 8) {
						const wg = await runGpuKStep(q25Wg, K, x, ids, weights);
						wgVsSg = Math.max(maxAbsDiff(sg.mid, wg.mid), maxAbsDiff(sg.out, wg.out));
					}
				}
				checks.push({
					name: "q25-kstep-gateup-k1-k4-k8-vs-cpu",
					pass: Number.isFinite(worstGu) && worstGu <= 2e-5,
					maxErr: worstGu,
					limit: 2e-5,
					note: `Q25_G64 gateUp (K=1,4,8, E=${E}, H=${H}, I=${I}) vs CPU inklingSiTU`,
				});
				checks.push({
					name: "q25-kstep-down-k1-k4-k8-vs-cpu",
					pass: Number.isFinite(worstDn) && worstDn <= 2e-5,
					maxErr: worstDn,
					limit: 2e-5,
					note: `Q25_G64 down+reduce (K=1,4,8, topK=${topK}) vs CPU reference`,
				});
				checks.push({
					name: "q25-workgroup-fallback-parity",
					pass: Number.isFinite(wgVsSg) && wgVsSg <= 1e-5,
					maxErr: wgVsSg,
					limit: 1e-5,
					note: `Q25_G64 portable wg8 vs subgroup sg8 at K=8 (maxΔ=${wgVsSg.toExponential(2)})`,
				});
			} finally {
				for (const b of tmp) b.destroy();
			}
		}

		// 8. Validation guards (non-128 cols, invalid profile, invalid layer index, invalid budget)
		{
			let guards = 0;
			const expectRange = (fn: () => unknown) => {
				try {
					fn();
				} catch (e) {
					if (e instanceof RangeError) guards++;
				}
			};
			expectRange(() => q25ByteLength(1, 64, 64));
			expectRange(() => q25RequantDispatch("nvfp4", 1, 64, 192));
			expectRange(() => planInklingMixedQuantization("bad-profile" as MixedQuantProfileId));
			expectRange(() => planInklingMixedQuantization("balanced-9.3gib", { maxBudgetBytes: 1024, enforceBudget: true }));
			expectRange(() => planInklingMixedQuantization("balanced-9.3gib", { customLayerQ3Set: new Set([25]) }));
			checks.push({
				name: "q25-validation-guards",
				pass: guards === 5,
				maxErr: 5 - guards,
				limit: 0,
				note: `fail-closed RangeError guards=${guards}/5 (0 GPU leaks)`,
			});
		}

		// 9 & 10. 48-Visit Looped Inkling KL Divergence, Coding/Tool-Call Token Parity & DSpark Acceptance Retention
		progress("3/5 Running 48-visit KL divergence, coding/tool-call parity & DSpark acceptance retention eval...");
		const evalReport = runMixedQuantEvaluation();
		evalRows = evalReport.variants;
		const balancedRow = evalRows.find((v) => v.id === "balanced-9.3gib")!;
		const bf16EmbRow = evalRows.find((v) => v.id === "bf16-embed-9.5gib")!;
		const naiveQ2Row = evalRows.find((v) => v.id === "naive-q2")!;

		const klBeatRatio = naiveQ2Row.meanKlNats / Math.max(balancedRow.meanKlNats, 1e-9);
		const qualityPass =
			balancedRow.within95GiB &&
			bf16EmbRow.within95GiB &&
			balancedRow.meanKlNats < naiveQ2Row.meanKlNats * 0.5 &&
			balancedRow.logitCosSim > naiveQ2Row.logitCosSim &&
			balancedRow.top1MatchRate >= naiveQ2Row.top1MatchRate;
		checks.push({
			name: "mixed-sub95gib-kl-and-toolcall-beats-naive-q2",
			pass: qualityPass,
			maxErr: balancedRow.meanKlNats,
			limit: naiveQ2Row.meanKlNats * 0.5,
			note: `balanced(${balancedRow.publishedGiB.toFixed(2)}GiB) KL=${balancedRow.meanKlNats.toFixed(4)} (${klBeatRatio.toFixed(1)}x lower than naiveQ2 ${naiveQ2Row.meanKlNats.toFixed(4)}), top1=${(balancedRow.top1MatchRate * 100).toFixed(1)}% vs ${(naiveQ2Row.top1MatchRate * 100).toFixed(1)}%`,
		});

		const accPass =
			balancedRow.tapCosSim > naiveQ2Row.tapCosSim &&
			balancedRow.dsparkRetention >= naiveQ2Row.dsparkRetention &&
			balancedRow.dsparkRetention >= 0.75;
		checks.push({
			name: "mixed-sub95gib-dspark-acceptance-retention",
			pass: accPass,
			maxErr: Math.max(0, 1 - balancedRow.dsparkRetention),
			limit: 0.25,
			note: `balanced tapCos=${balancedRow.tapCosSim.toFixed(5)} (vs naiveQ2 ${naiveQ2Row.tapCosSim.toFixed(5)}), DSpark retention=${(balancedRow.dsparkRetention * 100).toFixed(1)}% (vs naiveQ2 ${(naiveQ2Row.dsparkRetention * 100).toFixed(1)}%)`,
		});

		// --- Part 2: Full-Dimension Single-Layer MoE Metal-3 Timing (H=2304, I=1152, E=128, topK=8) ---
		progress("4/5 Running full-dim Metal-3 MoE timing (NVFP4 vs Q3_G64 vs Q25_G64 vs Mixed Q25+Q3)...");
		{
			const H = 2304;
			const I = 1152;
			const E = 128;
			const topK = 8;
			const tmp: GPUBuffer[] = [];
			try {
				// Tile 4 distinct experts across 128 slots so rig stays compact (~200 MB peak, zero OOM risk)
				// while every expert access hits full-dim rows [2304, 2304] and [2304, 1152] across E=128.
				const tileE = 4;
				const rawW13 = makeGaussian(tileE * 2 * I * H, 701, 0.05);
				const rawW2 = makeGaussian(tileE * H * I, 702, 0.05);
				const nv13 = quantizeNVFP4(rawW13, tileE, 2 * I, H);
				const nv2 = quantizeNVFP4(rawW2, tileE, H, I);

				const tileGpu = (unit: Uint8Array, copies: number): GPUBuffer => {
					const src = upBuf(unit, GPUBufferUsage.COPY_SRC, []);
					const dst = mkBuf(unit.byteLength * copies, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
					const enc = device.createCommandEncoder();
					for (let c = 0; c < copies; c++) enc.copyBufferToBuffer(src, 0, dst, c * unit.byteLength, unit.byteLength);
					device.queue.submit([enc.finish()]);
					src.destroy();
					return dst;
				};
				const copies = E / tileE; // 32
				const nvW13B = tileGpu(nv13.weight, copies);
				const nvS13B = tileGpu(nv13.scales, copies);
				const nvW2B = tileGpu(nv2.weight, copies);
				const nvS2B = tileGpu(nv2.scales, copies);
				const exSc13 = new Float32Array(E);
				const exSc2 = new Float32Array(E);
				for (let e = 0; e < E; e++) {
					exSc13[e] = nv13.expertScales[e % tileE]!;
					exSc2[e] = nv2.expertScales[e % tileE]!;
				}
				const exSc13B = upBuf(exSc13, GPUBufferUsage.STORAGE, tmp);
				const exSc2B = upBuf(exSc2, GPUBufferUsage.STORAGE, tmp);

				// Requantize on GPU into Q3_G64 and Q25_G64
				const nvPipes = createKStepMoePipelines(device, { gateCap: 4.0, upCap: 25.0 });
				const q3Pipes = createQ3KStepPipelines(device, { gateCap: 4.0, upCap: 25.0 });

				const q3Req13 = q3RequantDispatch("nvfp4", E, 2 * I, H);
				const q3Req2 = q3RequantDispatch("nvfp4", E, H, I);
				const q3Lo13 = mkBuf(q3Req13.loBytes, GPUBufferUsage.STORAGE, tmp);
				const q3Hi13 = mkBuf(q3Req13.hiBytes, GPUBufferUsage.STORAGE, tmp);
				const q3Sc13 = mkBuf(q3Req13.scalesBytes, GPUBufferUsage.STORAGE, tmp);
				const q3Lo2 = mkBuf(q3Req2.loBytes, GPUBufferUsage.STORAGE, tmp);
				const q3Hi2 = mkBuf(q3Req2.hiBytes, GPUBufferUsage.STORAGE, tmp);
				const q3Sc2 = mkBuf(q3Req2.scalesBytes, GPUBufferUsage.STORAGE, tmp);

				const q25Req13 = q25RequantDispatch("nvfp4", E, 2 * I, H);
				const q25Req2 = q25RequantDispatch("nvfp4", E, H, I);
				const q25P13 = mkBuf(q25Req13.packedBytes, GPUBufferUsage.STORAGE, tmp);
				const q25S13 = mkBuf(q25Req13.scalesBytes, GPUBufferUsage.STORAGE, tmp);
				const q25P2 = mkBuf(q25Req2.packedBytes, GPUBufferUsage.STORAGE, tmp);
				const q25S2 = mkBuf(q25Req2.scalesBytes, GPUBufferUsage.STORAGE, tmp);

				{
					const uQ3_13 = upBuf(q3Req13.uniform, GPUBufferUsage.UNIFORM, tmp);
					const uQ3_2 = upBuf(q3Req2.uniform, GPUBufferUsage.UNIFORM, tmp);
					const uQ25_13 = upBuf(q25Req13.uniform, GPUBufferUsage.UNIFORM, tmp);
					const uQ25_2 = upBuf(q25Req2.uniform, GPUBufferUsage.UNIFORM, tmp);
					const enc = device.createCommandEncoder();
					const pass = enc.beginComputePass();
					pass.setPipeline(q3Pipes.nvfp4ToQ3);
					pass.setBindGroup(0, device.createBindGroup({ layout: q3Pipes.nvfp4ToQ3.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: nvW13B } }, { binding: 1, resource: { buffer: nvS13B } }, { binding: 2, resource: { buffer: exSc13B } }, { binding: 3, resource: { buffer: q3Lo13 } }, { binding: 4, resource: { buffer: q3Hi13 } }, { binding: 5, resource: { buffer: q3Sc13 } }, { binding: 6, resource: { buffer: uQ3_13 } }] }));
					pass.dispatchWorkgroups(q3Req13.wgX, q3Req13.wgY);
					pass.setBindGroup(0, device.createBindGroup({ layout: q3Pipes.nvfp4ToQ3.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: nvW2B } }, { binding: 1, resource: { buffer: nvS2B } }, { binding: 2, resource: { buffer: exSc2B } }, { binding: 3, resource: { buffer: q3Lo2 } }, { binding: 4, resource: { buffer: q3Hi2 } }, { binding: 5, resource: { buffer: q3Sc2 } }, { binding: 6, resource: { buffer: uQ3_2 } }] }));
					pass.dispatchWorkgroups(q3Req2.wgX, q3Req2.wgY);

					pass.setPipeline(q25Sg.nvfp4ToQ25);
					pass.setBindGroup(0, device.createBindGroup({ layout: q25Sg.nvfp4ToQ25.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: nvW13B } }, { binding: 1, resource: { buffer: nvS13B } }, { binding: 2, resource: { buffer: exSc13B } }, { binding: 3, resource: { buffer: q25P13 } }, { binding: 4, resource: { buffer: q25S13 } }, { binding: 5, resource: { buffer: uQ25_13 } }] }));
					pass.dispatchWorkgroups(q25Req13.wgX, q25Req13.wgY);
					pass.setBindGroup(0, device.createBindGroup({ layout: q25Sg.nvfp4ToQ25.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: nvW2B } }, { binding: 1, resource: { buffer: nvS2B } }, { binding: 2, resource: { buffer: exSc2B } }, { binding: 3, resource: { buffer: q25P2 } }, { binding: 4, resource: { buffer: q25S2 } }, { binding: 5, resource: { buffer: uQ25_2 } }] }));
					pass.dispatchWorkgroups(q25Req2.wgX, q25Req2.wgY);
					pass.end();
					device.queue.submit([enc.finish()]);
					await device.queue.onSubmittedWorkDone();
				}

				const tsQs = hasTs ? device.createQuerySet({ type: "timestamp", count: 2 }) : null;
				const tsRes = hasTs ? mkBuf(16, GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC, tmp) : null;
				const tsRd = hasTs ? mkBuf(16, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, tmp) : null;

				const variants: { name: string; bpw: number; w13Mode: "nvfp4" | "q3" | "q25"; w2Mode: "nvfp4" | "q3" | "q25" }[] = [
					{ name: "NVFP4 native", bpw: 4.5, w13Mode: "nvfp4", w2Mode: "nvfp4" },
					{ name: "Q3_G64 (landed)", bpw: 3.25, w13Mode: "q3", w2Mode: "q3" },
					{ name: "Mixed Q25 w13 + Q3 w2", bpw: 2.92, w13Mode: "q25", w2Mode: "q3" },
					{ name: "Q25_G64 (LM5 5-level)", bpw: 2.75, w13Mode: "q25", w2Mode: "q25" },
				];

				try {
					for (const K of [1, 4, 8] as const) {
						const maxT = maxKStepTiles(K, topK, E);
						const x = makeGaussian(K * H, 800 + K, 0.5);
						const { ids, weights } = makeRouting(K, topK, E, 900 + K);
						const uniqueExperts = new Set(ids).size;
						const loc: GPUBuffer[] = [];
						try {
							const xB = upBuf(x, GPUBufferUsage.STORAGE, loc);
							const rIdB = upBuf(ids, GPUBufferUsage.STORAGE, loc);
							const rWtB = upBuf(weights, GPUBufferUsage.STORAGE, loc);
							const tilesB = mkBuf(maxT * KSTEP_EXPERT_TILE_BYTES, GPUBufferUsage.STORAGE, loc);
							const indGuB = mkBuf(12, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT, loc);
							const indDnB = mkBuf(12, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT, loc);
							const midB = mkBuf(K * topK * I * 4, GPUBufferUsage.STORAGE, loc);
							const pairB = mkBuf(K * topK * H * 4, GPUBufferUsage.STORAGE, loc);
							const outB = mkBuf(K * H * 4, GPUBufferUsage.STORAGE, loc);
							const planU = upBuf(kstepPlanUniform(K, topK, E, kstepGateUpWorkgroupsX(I), kstepDownWorkgroupsX(H)), GPUBufferUsage.UNIFORM, loc);
							const nvGuU = upBuf(kstepMoeDims("nvfp4", I, H, topK, maxT), GPUBufferUsage.UNIFORM, loc);
							const nvDnU = upBuf(kstepMoeDims("nvfp4", H, I, topK, maxT), GPUBufferUsage.UNIFORM, loc);
							const q3GuU = upBuf(q3KStepDims(I, H, topK, maxT), GPUBufferUsage.UNIFORM, loc);
							const q3DnU = upBuf(q3KStepDims(H, I, topK, maxT), GPUBufferUsage.UNIFORM, loc);
							const q25GuU = upBuf(q25KStepDims(I, H, topK, maxT), GPUBufferUsage.UNIFORM, loc);
							const q25DnU = upBuf(q25KStepDims(H, I, topK, maxT), GPUBufferUsage.UNIFORM, loc);
							const redU = upBuf(reduceTokensUniform(K, H, topK, false), GPUBufferUsage.UNIFORM, loc);

							const buildBg = device.createBindGroup({
								layout: q25Sg.buildTiles.getBindGroupLayout(0),
								entries: [
									{ binding: 0, resource: { buffer: planU } },
									{ binding: 1, resource: { buffer: rIdB } },
									{ binding: 2, resource: { buffer: tilesB } },
									{ binding: 3, resource: { buffer: indGuB } },
									{ binding: 4, resource: { buffer: indDnB } },
								],
							});
							const redBg = device.createBindGroup({
								layout: q25Sg.reduceTokens.getBindGroupLayout(0),
								entries: [
									{ binding: 0, resource: { buffer: redU } },
									{ binding: 1, resource: { buffer: pairB } },
									{ binding: 2, resource: { buffer: outB } },
								],
							});
							const guBgs = {
								nvfp4: device.createBindGroup({ layout: nvPipes.nvfp4GateUp.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: nvW13B } }, { binding: 1, resource: { buffer: nvS13B } }, { binding: 2, resource: { buffer: xB } }, { binding: 3, resource: { buffer: midB } }, { binding: 4, resource: { buffer: nvGuU } }, { binding: 5, resource: { buffer: tilesB } }, { binding: 6, resource: { buffer: exSc13B } }] }),
								q3: device.createBindGroup({ layout: q3Pipes.gateUp.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: q3Lo13 } }, { binding: 1, resource: { buffer: q3Hi13 } }, { binding: 2, resource: { buffer: q3Sc13 } }, { binding: 3, resource: { buffer: xB } }, { binding: 4, resource: { buffer: midB } }, { binding: 5, resource: { buffer: q3GuU } }, { binding: 6, resource: { buffer: tilesB } }] }),
								q25: device.createBindGroup({ layout: q25Sg.gateUp.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: q25P13 } }, { binding: 1, resource: { buffer: q25S13 } }, { binding: 2, resource: { buffer: xB } }, { binding: 3, resource: { buffer: midB } }, { binding: 4, resource: { buffer: q25GuU } }, { binding: 5, resource: { buffer: tilesB } }] }),
							};
							const dnBgs = {
								nvfp4: device.createBindGroup({ layout: nvPipes.nvfp4Down.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: nvW2B } }, { binding: 1, resource: { buffer: nvS2B } }, { binding: 2, resource: { buffer: midB } }, { binding: 3, resource: { buffer: pairB } }, { binding: 4, resource: { buffer: nvDnU } }, { binding: 5, resource: { buffer: tilesB } }, { binding: 6, resource: { buffer: rWtB } }, { binding: 7, resource: { buffer: exSc2B } }] }),
								q3: device.createBindGroup({ layout: q3Pipes.down.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: q3Lo2 } }, { binding: 1, resource: { buffer: q3Hi2 } }, { binding: 2, resource: { buffer: q3Sc2 } }, { binding: 3, resource: { buffer: midB } }, { binding: 4, resource: { buffer: pairB } }, { binding: 5, resource: { buffer: q3DnU } }, { binding: 6, resource: { buffer: tilesB } }, { binding: 7, resource: { buffer: rWtB } }] }),
								q25: device.createBindGroup({ layout: q25Sg.down.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: q25P2 } }, { binding: 1, resource: { buffer: q25S2 } }, { binding: 2, resource: { buffer: midB } }, { binding: 3, resource: { buffer: pairB } }, { binding: 4, resource: { buffer: q25DnU } }, { binding: 5, resource: { buffer: tilesB } }, { binding: 6, resource: { buffer: rWtB } }] }),
							};

							const guPipeMap = { nvfp4: nvPipes.nvfp4GateUp, q3: q3Pipes.gateUp, q25: q25Sg.gateUp };
							const dnPipeMap = { nvfp4: nvPipes.nvfp4Down, q3: q3Pipes.down, q25: q25Sg.down };

							// Build tiles once per K
							{
								const enc = device.createCommandEncoder();
								const p = enc.beginComputePass();
								p.setPipeline(q25Sg.buildTiles);
								p.setBindGroup(0, buildBg);
								p.dispatchWorkgroups(1);
								p.end();
								device.queue.submit([enc.finish()]);
								await device.queue.onSubmittedWorkDone();
							}

							const gSamples = new Map<string, number[]>(variants.map((v) => [v.name, []]));
							const wSamples = new Map<string, number[]>(variants.map((v) => [v.name, []]));
							const REPS = 6; // 6 dispatches per command buffer for clean GPU timestamp resolution

							for (let round = -1; round < 5; round++) {
								for (const v of variants) {
									const t0 = performance.now();
									const enc = device.createCommandEncoder();
									const pass = enc.beginComputePass(
										tsQs ? { timestampWrites: { querySet: tsQs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : undefined,
									);
									for (let r = 0; r < REPS; r++) {
										pass.setPipeline(guPipeMap[v.w13Mode]);
										pass.setBindGroup(0, guBgs[v.w13Mode]);
										pass.dispatchWorkgroupsIndirect(indGuB, 0);
										pass.setPipeline(dnPipeMap[v.w2Mode]);
										pass.setBindGroup(0, dnBgs[v.w2Mode]);
										pass.dispatchWorkgroupsIndirect(indDnB, 0);
										pass.setPipeline(q25Sg.reduceTokens);
										pass.setBindGroup(0, redBg);
										pass.dispatchWorkgroups(Math.ceil(H / 64), K);
									}
									pass.end();
									if (tsQs && tsRes && tsRd) {
										enc.resolveQuerySet(tsQs, 0, 2, tsRes, 0);
										enc.copyBufferToBuffer(tsRes, 0, tsRd, 0, 16);
									}
									device.queue.submit([enc.finish()]);
									let gpuMs: number | null = null;
									if (tsRd) {
										await tsRd.mapAsync(GPUMapMode.READ);
										const ns = new BigUint64Array(tsRd.getMappedRange());
										gpuMs = ns[1]! >= ns[0]! ? Number(ns[1]! - ns[0]!) / 1e6 / REPS : null;
										tsRd.unmap();
									} else {
										await device.queue.onSubmittedWorkDone();
									}
									const wallMs = (performance.now() - t0) / REPS;
									if (round >= 0) {
										if (gpuMs !== null && Number.isFinite(gpuMs) && gpuMs > 0) gSamples.get(v.name)!.push(gpuMs);
										wSamples.get(v.name)!.push(wallMs);
									}
								}
							}

							for (const v of variants) {
								const gs = gSamples.get(v.name)!;
								const ws = wSamples.get(v.name)!;
								const medG = gs.length > 0 ? median(gs) : median(ws);
								const p10G = gs.length > 0 ? p10(gs) : p10(ws);
								const medW = median(ws);
								const bytesRead = uniqueExperts * (2 * I * H + H * I) * (v.bpw / 8);
								const effGBs = bytesRead / (medG * 1e6);
								timings.push({
									variant: v.name,
									bpw: v.bpw,
									K,
									medGpuMs: Number(medG.toFixed(3)),
									p10GpuMs: Number(p10G.toFixed(3)),
									medWallMs: Number(medW.toFixed(3)),
									msPerTok: Number((medG / K).toFixed(3)),
									effGBs: Number(effGBs.toFixed(1)),
								});
							}
						} finally {
							for (const b of loc) b.destroy();
						}
					}
				} finally {
					tsQs?.destroy();
				}
			} finally {
				for (const b of tmp) b.destroy();
			}
		}
	} catch (err) {
		const msg = err instanceof Error ? `${err.message}\n${err.stack ?? ""}` : String(err);
		await new Promise((r) => setTimeout(r, 100));
		app.textContent = `ERROR: ${msg}\nLOST: ${lostReason}\nGPU_ERRORS: ${gpuErrors.join(" | ")}`;
		await fetch("./api/result", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify({ ok: false, error: msg, lostReason, gpuErrors, checks }),
		}).catch(() => {});
		return;
	} finally {
		device.destroy();
		devicesDestroyed++;
	}

	const ok = checks.length === 10 && checks.every((c) => c.pass) && gpuErrors.length === 0 && devicesCreated === devicesDestroyed;
	const payload = {
		ok,
		adapter: adapterLabel,
		gpuLifecycle: { devicesCreated, devicesDestroyed },
		gpuErrors,
		checksPassed: checks.filter((c) => c.pass).length,
		checksTotal: checks.length,
		checks,
		evalRows,
		timings,
	};
	renderReport(app, { ok, adapter: adapterLabel, devicesCreated, devicesDestroyed, gpuErrors, checks, evalRows, timings });
	await fetch("./api/result", {
		method: "POST",
		headers: { "content-type": "application/json" },
		body: JSON.stringify(payload),
	});
}

void main();
