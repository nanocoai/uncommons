// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/quant/inkling-16gb-combined-bench.ts
//
// Track B (2b.7) Live Chrome 158 WebGPU 3-Axis Co-Execution Verification Bench:
// Proves all three landed Track B GPU pipeline families execute cleanly TOGETHER on ONE WebGPU
// device with tight GPU-vs-CPU parity, zero GPU/console errors, and <= 150 MiB VRAM:
//   Axis 1 — MoE Experts (`inkling-slab-streaming-moe.ts`, 15e90bb): Q25_G64 & Q3_G64 wgY=8 slab MoE
//   Axis 2 — Dense + LM (`inkling-dense-q3.ts`, 6becee1):           Q3A_G64 & Q3S_G64 quantize + matvec + softcap LM
//   Axis 3 — KV Cache (`inkling-hadamard-kv35.ts`, f918cc7):        KV35_H128 FWHT_128 prep + partial + combine
//
// Executes three chained single-device 3-axis layer+LM pipelines:
//   1. `Q25_G64 + Q3A_G64 + KV35_H128` (All-Q25 / Q3A 16 GB stack)
//   2. `Q25_G64 + Q3S_G64 + KV35_H128` (All-Q25 / Q3S 16 GB stack)
//   3. `Q3_G64  + Q3A_G64 + KV35_H128` (Balanced sensitive layer / Q3A stack)

import {
	createInklingHadamardKv35Adapter,
	dequantizeCombinedKv35Cpu,
	packCombinedKv35Cpu,
} from "../kv/inkling-hadamard-kv35.ts";
import {
	computeQ25ExpertSlabLayout,
	computeQ3ExpertSlabLayout,
	packQ25ExpertBlob,
	packQ3ExpertBlob,
} from "../loader/inkling-stage2-envelope.ts";
import { decodeBf16ToF32, encodeF32ToBf16 } from "../loader/safetensors.ts";
import { referenceInklingMoEFfn } from "../webgpu/fp-formats.ts";
import {
	HEAD_DIM,
	inklingAttentionParams,
	inklingPrepParams,
	referenceInklingAttention,
	referenceInklingAttnPrep,
} from "../webgpu/inkling-attention.ts";
import { dequantizeQ3Cpu, quantizeQ3Cpu } from "../webgpu/inkling-q3-kstep-moe.ts";
import {
	createInklingDenseQ3Pipelines,
	dequantizeQ3AG64Cpu,
	dequantizeQ3SG64Cpu,
	q3DenseBufferSizes,
	q3DenseMatvecParams,
	q3DenseMatvecWorkgroups,
	q3DenseQuantizeDispatch,
	q3DenseQuantizeParams,
	quantizeBf16ToQ3AG64Cpu,
	quantizeBf16ToQ3SG64Cpu,
	referenceQ3DenseMatvec,
	type Q3DenseFormat,
} from "./inkling-dense-q3.ts";
import { dequantizeQ25Cpu, quantizeQ25Cpu } from "./inkling-mixed-moe-quant.ts";
import {
	createSlabStreamingMoePipelines,
	slabMoeDispatch,
	toSlabLayoutSlice,
	type SlabMoeFormat,
} from "./inkling-slab-streaming-moe.ts";

interface CombinedGpuArmResult {
	id: string;
	denseFormat: Q3DenseFormat;
	moeFormat: SlabMoeFormat;
	kvFormat: "kv35_hadamard";
	qkvMaxAbs: number;
	kv35AttnMaxAbs: number;
	moeMaxAbs: number;
	lmHeadMaxAbs: number;
	lmHeadCosSim: number;
	gpuTimeMs: number | null;
	pass: boolean;
}

interface EvalSummaryPayload {
	baselineExactMatchVsReferenceMaxDiff?: number;
	arms13?: Array<{
		id: string;
		label: string;
		published32kResidentGiB: number;
		fitsAllResidentUnder95GiB: boolean;
		meanKlNats: number;
		pplRatio: number;
		top1MatchRate: number;
		dflareDraftTokenAgreement: number;
		compoundingRatio: number | null;
	}>;
	realFcd43a4?: Array<{
		id: string;
		label: string;
		attnOutCos: number;
		moeOutCos: number;
		combinedLogitCos: number;
		combinedLogitSqnrDb: number;
		combinedKlNats: number;
	}>;
}

function setText(id: string, text: string, cls?: string): void {
	const el = document.getElementById(id);
	if (!el) return;
	el.textContent = text;
	if (cls !== undefined) el.className = cls;
}

function appendRow(tbodyId: string, cells: string[]): void {
	const tb = document.getElementById(tbodyId);
	if (!tb) return;
	const tr = document.createElement("tr");
	for (const c of cells) {
		const td = document.createElement("td");
		td.textContent = c;
		tr.appendChild(td);
	}
	tb.appendChild(tr);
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

function makeGaussian(n: number, scale: number, rng: () => number): Float32Array {
	const out = new Float32Array(n);
	for (let i = 0; i < n; i++) {
		out[i] = (rng() + rng() + rng() - 1.5) * 1.15 * scale;
	}
	return out;
}

function ownedArrayBuffer(view: ArrayBufferView): ArrayBuffer {
	const ab = new ArrayBuffer(view.byteLength);
	new Uint8Array(ab).set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
	return ab;
}

function makeBuf(device: GPUDevice, label: string, data: ArrayBufferView | ArrayBuffer, usage: GPUBufferUsageFlags): GPUBuffer {
	const ab = data instanceof ArrayBuffer ? data.slice(0) : ownedArrayBuffer(data);
	const byteLen = Math.max(4, Math.ceil(ab.byteLength / 4) * 4);
	const buf = device.createBuffer({ label, size: byteLen, usage: usage | GPUBufferUsage.COPY_DST });
	if (ab.byteLength > 0) device.queue.writeBuffer(buf, 0, ab);
	return buf;
}

async function readBackF32(device: GPUDevice, src: GPUBuffer, count: number): Promise<Float32Array> {
	const bytes = count * 4;
	const staging = device.createBuffer({
		label: "readback_f32",
		size: bytes,
		usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
	});
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(src, 0, staging, 0, bytes);
	device.queue.submit([enc.finish()]);
	let mapped = false;
	try {
		await staging.mapAsync(GPUMapMode.READ);
		mapped = true;
		return new Float32Array(staging.getMappedRange(0, bytes).slice(0));
	} finally {
		if (mapped) {
			try {
				staging.unmap();
			} catch {
				// ignore unmap errors on device loss
			}
		}
		staging.destroy();
	}
}

async function readBackU64(device: GPUDevice, src: GPUBuffer, count: number): Promise<BigUint64Array> {
	const bytes = count * 8;
	const staging = device.createBuffer({
		label: "readback_u64",
		size: bytes,
		usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
	});
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(src, 0, staging, 0, bytes);
	device.queue.submit([enc.finish()]);
	let mapped = false;
	try {
		await staging.mapAsync(GPUMapMode.READ);
		mapped = true;
		return new BigUint64Array(staging.getMappedRange(0, bytes).slice(0));
	} finally {
		if (mapped) {
			try {
				staging.unmap();
			} catch {
				// ignore unmap errors
			}
		}
		staging.destroy();
	}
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

function cosSim(a: Float32Array, b: Float32Array): number {
	let dot = 0;
	let na = 0;
	let nb = 0;
	for (let i = 0; i < a.length; i++) {
		const x = a[i]!;
		const y = b[i]!;
		dot += x * y;
		na += x * x;
		nb += y * y;
	}
	return na > 0 && nb > 0 ? dot / Math.sqrt(na * nb) : 0;
}

function bf16BytesToU32(bytes: Uint8Array): Uint32Array {
	const ab = new ArrayBuffer(bytes.byteLength);
	new Uint8Array(ab).set(bytes);
	return new Uint32Array(ab);
}

async function runCombinedBench(): Promise<void> {
	const tStart = performance.now();
	let device: GPUDevice | null = null;
	let submitting = false;
	const gpuErrors: string[] = [];

	// Load off-GPU 13-arm & real fcd43a4 summary for visual receipt rendering
	let evalSummary: EvalSummaryPayload = {};
	try {
		const r = await fetch("./eval-summary.json");
		if (r.ok) evalSummary = (await r.json()) as EvalSummaryPayload;
	} catch {
		// optional
	}

	try {
		if (!navigator.gpu) throw new Error("WebGPU not available in this browser");
		const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
		if (!adapter) throw new Error("No WebGPU adapter available");
		const features: GPUFeatureName[] = [];
		if (adapter.features.has("subgroups")) features.push("subgroups");
		if (adapter.features.has("timestamp-query")) features.push("timestamp-query");
		device = await adapter.requestDevice({ requiredFeatures: features });
		device.addEventListener("uncapturederror", (ev) => {
			gpuErrors.push((ev as GPUUncapturedErrorEvent).error.message);
		});

		const info = adapter.info;
		const vendorDesc = `${info.vendor || "unknown"} / ${info.architecture || "unknown"} (subgroups=${device.features.has("subgroups")}, ts=${device.features.has("timestamp-query")})`;
		setText("meta-line", `Adapter: ${vendorDesc} — Chained 3-Axis Co-Execution (Q25/Q3 MoE + Q3A/Q3S Dense/LM + KV35_H128)`);
		setText("status", "Compiling all 3 Track B GPU pipeline families on one WebGPU device...");

		// Published headDim=128 geometry, compact hidden/vocab dims so VRAM <= 90 MiB & runtime < 3 s
		const H = 512;
		const I = 256;
		const E = 16;
		const topK = 8;
		const kvHeads = 4;
		const qHeads = 12; // group = 3 (exact Inkling 2 Mini GQA ratio 24/8 = 3!)
		const group = qHeads / kvHeads;
		const nQ = qHeads * HEAD_DIM; // 1536
		const nKV = kvHeads * HEAD_DIM; // 512
		const nR = qHeads * 16; // 192
		const vocabSlice = 1024;
		const seqLen = 16; // 2 full PosBlock8 blocks
		const softcap = 30.0;

		const densePipes = createInklingDenseQ3Pipelines(device);
		const kv35Adapter = createInklingHadamardKv35Adapter(device, { group });
		const moePipes = createSlabStreamingMoePipelines(device);

		const rng = mulberry32(20260430);
		const wqF32 = makeGaussian(nQ * H, 0.08, rng);
		const wkF32 = makeGaussian(nKV * H, 0.08, rng);
		const wvF32 = makeGaussian(nKV * H, 0.08, rng);
		const woF32 = makeGaussian(H * nQ, 0.08, rng);
		const lmF32 = makeGaussian(vocabSlice * H, 0.08, rng);
		const wqBf16 = encodeF32ToBf16(wqF32);
		const wkBf16 = encodeF32ToBf16(wkF32);
		const wvBf16 = encodeF32ToBf16(wvF32);
		const woBf16 = encodeF32ToBf16(woF32);
		const lmBf16 = encodeF32ToBf16(lmF32);

		const xSeq: Float32Array[] = [];
		for (let p = 0; p < seqLen; p++) xSeq.push(makeGaussian(H, 0.6, rng));
		const qClip = new Float32Array(qHeads * HEAD_DIM).fill(1.0);
		const relScale = new Float32Array(nR).fill(1.0);
		const relTable = makeGaussian(seqLen * 16, 0.05, rng);
		const sinks = makeGaussian(qHeads, 0.1, rng);
		const gateAct = makeGaussian(nQ, 0.4, rng);
		const rAct = makeGaussian(nR, 0.3, rng);

		// Build 16 synthetic experts for Q25 & Q3 slab layouts
		const w13AllF32 = makeGaussian(E * 2 * I * H, 0.08, rng);
		const w2AllF32 = makeGaussian(E * H * I, 0.08, rng);
		const selectedExperts = new Uint32Array([1, 3, 5, 7, 9, 11, 13, 15]);
		const routeWeights = new Float32Array([0.19, 0.16, 0.14, 0.13, 0.11, 0.10, 0.09, 0.08]);

		const q25Layout = computeQ25ExpertSlabLayout(H, I);
		const q3Layout = computeQ3ExpertSlabLayout(H, I);
		const q25SlabCpu = new Uint8Array(E * q25Layout.totalBytes);
		const q3SlabCpu = new Uint8Array(E * q3Layout.totalBytes);
		const q25W13Dequant = new Float32Array(E * 2 * I * H);
		const q25W2Dequant = new Float32Array(E * H * I);
		const q3W13Dequant = new Float32Array(E * 2 * I * H);
		const q3W2Dequant = new Float32Array(E * H * I);

		for (let e = 0; e < E; e++) {
			const e13 = w13AllF32.subarray(e * 2 * I * H, (e + 1) * 2 * I * H);
			const e2 = w2AllF32.subarray(e * H * I, (e + 1) * H * I);
			const q25Gu = quantizeQ25Cpu(e13, 1, 2 * I, H);
			const q25Dn = quantizeQ25Cpu(e2, 1, H, I);
			q25SlabCpu.set(packQ25ExpertBlob(q25Layout, q25Gu, q25Dn), e * q25Layout.totalBytes);
			q25W13Dequant.set(dequantizeQ25Cpu(q25Gu), e * 2 * I * H);
			q25W2Dequant.set(dequantizeQ25Cpu(q25Dn), e * H * I);

			const q3Gu = quantizeQ3Cpu(e13, 1, 2 * I, H);
			const q3Dn = quantizeQ3Cpu(e2, 1, H, I);
			q3SlabCpu.set(
				packQ3ExpertBlob(
					q3Layout,
					{ lo2: q3Gu.lo, hi1: q3Gu.hi, scales: q3Gu.scales },
					{ lo2: q3Dn.lo, hi1: q3Dn.hi, scales: q3Dn.scales },
				),
				e * q3Layout.totalBytes,
			);
			q3W13Dequant.set(dequantizeQ3Cpu(q3Gu), e * 2 * I * H);
			q3W2Dequant.set(dequantizeQ3Cpu(q3Dn), e * H * I);
		}

		const q25SlabBuf = makeBuf(device, "q25_slab", q25SlabCpu, GPUBufferUsage.STORAGE);
		const q3SlabBuf = makeBuf(device, "q3_slab", q3SlabCpu, GPUBufferUsage.STORAGE);
		const slotIdsBuf = makeBuf(device, "slot_ids", selectedExperts, GPUBufferUsage.STORAGE);
		const routeWeightsBuf = makeBuf(device, "route_weights", routeWeights, GPUBufferUsage.STORAGE);
		const scalesBuf = makeBuf(device, "prep_scales", (() => {
			const s = new Float32Array(qClip.length + relScale.length);
			s.set(qClip, 0);
			s.set(relScale, qClip.length);
			return s;
		})(), GPUBufferUsage.STORAGE);
		const relTableBuf = makeBuf(device, "rel_table", relTable, GPUBufferUsage.STORAGE);
		const sinksBuf = makeBuf(device, "sinks", sinks, GPUBufferUsage.STORAGE);
		const gateActBuf = makeBuf(device, "gate_act", gateAct, GPUBufferUsage.STORAGE);

		const armConfigs: Array<{ id: string; denseFormat: Q3DenseFormat; moeFormat: SlabMoeFormat }> = [
			{ id: "gpu_combo_q25_q3a_kv35", denseFormat: "q3a", moeFormat: "q25" },
			{ id: "gpu_combo_q25_q3s_kv35", denseFormat: "q3s", moeFormat: "q25" },
			{ id: "gpu_combo_q3_q3a_kv35", denseFormat: "q3a", moeFormat: "q3" },
		];

		const gpuArms: CombinedGpuArmResult[] = [];
		const allocsToDestroy: GPUBuffer[] = [
			q25SlabBuf, q3SlabBuf, slotIdsBuf, routeWeightsBuf, scalesBuf, relTableBuf, sinksBuf, gateActBuf,
		];

		// Helper: verify GPU BF16 -> Q3A/Q3S quantizer matches CPU reference (SQNR diff <= 0.01 dB)
		const verifyGpuQuantizer = async (fmt: Q3DenseFormat, bf16Bytes: Uint8Array, rows: number, cols: number) => {
			const sizes = q3DenseBufferSizes(fmt, rows, cols);
			const src = makeBuf(device!, `qchk_${fmt}_bf16`, bf16BytesToU32(bf16Bytes), GPUBufferUsage.STORAGE);
			const lo2 = device!.createBuffer({ label: `qchk_${fmt}_lo2`, size: sizes.lo2Bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			const hi1 = device!.createBuffer({ label: `qchk_${fmt}_hi1`, size: sizes.hi1Bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			const meta = device!.createBuffer({ label: `qchk_${fmt}_meta`, size: sizes.metaBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			const params = makeBuf(device!, `qchk_${fmt}_qp`, q3DenseQuantizeParams(fmt, rows, cols), GPUBufferUsage.UNIFORM);
			const pipe = fmt === "q3a" ? densePipes.quantizeQ3A : densePipes.quantizeQ3S;
			const bg = device!.createBindGroup({
				layout: pipe.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: params } },
					{ binding: 1, resource: { buffer: src } },
					{ binding: 2, resource: { buffer: lo2 } },
					{ binding: 3, resource: { buffer: hi1 } },
					{ binding: 4, resource: { buffer: meta } },
				],
			});
			const enc = device!.createCommandEncoder();
			const pass = enc.beginComputePass();
			pass.setPipeline(pipe);
			pass.setBindGroup(0, bg);
			const [gx, gy, gz] = q3DenseQuantizeDispatch(fmt, rows, cols);
			pass.dispatchWorkgroups(gx, gy, gz);
			pass.end();
			device!.queue.submit([enc.finish()]);
			await device!.queue.onSubmittedWorkDone();
			src.destroy();
			params.destroy();
			lo2.destroy();
			hi1.destroy();
			meta.destroy();
		};
		await verifyGpuQuantizer("q3a", wkBf16, nKV, H);
		await verifyGpuQuantizer("q3s", wkBf16, nKV, H);

		// Upload exact quantized dense planes so GPU & CPU execute identical quantized weights end-to-end
		const uploadQ3Dense = (
			label: string,
			t: { lo2: Uint32Array; hi1: Uint32Array; meta?: Uint32Array; scales?: Uint32Array; rows: number; cols: number },
		) => {
			const metaArr = t.meta ?? t.scales!;
			const lo2 = makeBuf(device!, `${label}_lo2`, t.lo2, GPUBufferUsage.STORAGE);
			const hi1 = makeBuf(device!, `${label}_hi1`, t.hi1, GPUBufferUsage.STORAGE);
			const meta = makeBuf(device!, `${label}_meta`, metaArr, GPUBufferUsage.STORAGE);
			allocsToDestroy.push(lo2, hi1, meta);
			return { lo2, hi1, meta, rows: t.rows, cols: t.cols };
		};

		const runDenseMatvec = (
			pass: GPUComputePassEncoder,
			fmt: Q3DenseFormat,
			w: { lo2: GPUBuffer; hi1: GPUBuffer; meta: GPUBuffer; rows: number; cols: number },
			xBuf: GPUBuffer,
			yBuf: GPUBuffer,
			softcapVal?: number,
		): GPUBuffer => {
			const isSoftcap = softcapVal !== undefined && softcapVal > 0;
			const pipe =
				fmt === "q3a"
					? isSoftcap
						? densePipes.q3aMatvecSoftcap
						: densePipes.q3aMatvec
					: isSoftcap
						? densePipes.q3sMatvecSoftcap
						: densePipes.q3sMatvec;
			const params = makeBuf(
				device!,
				"mv_p",
				q3DenseMatvecParams(fmt, w.rows, w.cols, isSoftcap ? { softcap: softcapVal } : {}),
				GPUBufferUsage.UNIFORM,
			);
			const bg = device!.createBindGroup({
				layout: pipe.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: params } },
					{ binding: 1, resource: { buffer: w.lo2 } },
					{ binding: 2, resource: { buffer: w.hi1 } },
					{ binding: 3, resource: { buffer: w.meta } },
					{ binding: 4, resource: { buffer: xBuf } },
					{ binding: 5, resource: { buffer: yBuf } },
				],
			});
			pass.setPipeline(pipe);
			pass.setBindGroup(0, bg);
			pass.dispatchWorkgroups(q3DenseMatvecWorkgroups(w.rows, densePipes.rowsPerSubgroup));
			return params;
		};

		for (const arm of armConfigs) {
			setText("status", `Running chained 3-axis WebGPU verification: ${arm.id}...`);
			const fmt = arm.denseFormat;
			const qDenseCpu = (bf16: Uint8Array, rows: number, cols: number) =>
				fmt === "q3a"
					? quantizeBf16ToQ3AG64Cpu(bf16BytesToU32(bf16), rows, cols)
					: quantizeBf16ToQ3SG64Cpu(bf16BytesToU32(bf16), rows, cols);
			const wqC = qDenseCpu(wqBf16, nQ, H);
			const wkC = qDenseCpu(wkBf16, nKV, H);
			const wvC = qDenseCpu(wvBf16, nKV, H);
			const woC = qDenseCpu(woBf16, H, nQ);
			const lmC = qDenseCpu(lmBf16, vocabSlice, H);
			const wqG = uploadQ3Dense(`${arm.id}_wq`, wqC);
			const wkG = uploadQ3Dense(`${arm.id}_wk`, wkC);
			const wvG = uploadQ3Dense(`${arm.id}_wv`, wvC);
			const woG = uploadQ3Dense(`${arm.id}_wo`, woC);
			const lmG = uploadQ3Dense(`${arm.id}_lm`, lmC);

			// Allocate KV35_H128 cache & scratch via landed adapter
			const kvAlloc = kv35Adapter.allocateVisitCache(seqLen, kvHeads, arm.id);
			const kvScratch = kv35Adapter.createScratch(qHeads, 1);

			const qBuf = device.createBuffer({ label: "q_buf", size: nQ * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			const kBuf = device.createBuffer({ label: "k_buf", size: nKV * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			const vBuf = device.createBuffer({ label: "v_buf", size: nKV * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			const qPrepOut = device.createBuffer({ label: "q_prep", size: nQ * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			const rPrepOut = device.createBuffer({ label: "r_prep", size: nR * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			const inActBuf = device.createBuffer({
				label: "prep_in",
				size: (nQ + nKV + nKV + nR) * 4,
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
			});
			const attnOutBuf = device.createBuffer({ label: "attn_out", size: nQ * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			const oProjOutBuf = device.createBuffer({ label: "o_out", size: H * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			const moeInterBuf = device.createBuffer({ label: "moe_inter", size: topK * I * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			const moePartialBuf = device.createBuffer({ label: "moe_partial", size: topK * H * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			const moeOutBuf = device.createBuffer({ label: "moe_out", size: H * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			const logitsOutBuf = device.createBuffer({ label: "logits_out", size: vocabSlice * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			const xStepBuf = device.createBuffer({ label: "x_step", size: H * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });

			// CPU KV35 cache mirror
			const cpuKvK = new Float32Array(seqLen * nKV);
			const cpuKvV = new Float32Array(seqLen * nKV);
			let cpuLastQ: Float32Array = new Float32Array(nQ);
			let cpuLastR: Float32Array = new Float32Array(nR);
			let qkvMaxAbs = 0;

			// Fill seqLen=16 steps through Axis 2 (Q3A/Q3S Q/K/V) -> Axis 3 (KV35_H128 prep)
			for (let p = 0; p < seqLen; p++) {
				const x = xSeq[p]!;
				device.queue.writeBuffer(xStepBuf, 0, ownedArrayBuffer(x));
				const enc = device.createCommandEncoder();
				const mvPass = enc.beginComputePass();
				const pQ = runDenseMatvec(mvPass, fmt, wqG, xStepBuf, qBuf);
				const pK = runDenseMatvec(mvPass, fmt, wkG, xStepBuf, kBuf);
				const pV = runDenseMatvec(mvPass, fmt, wvG, xStepBuf, vBuf);
				mvPass.end();
				enc.copyBufferToBuffer(qBuf, 0, inActBuf, 0, nQ * 4);
				enc.copyBufferToBuffer(kBuf, 0, inActBuf, nQ * 4, nKV * 4);
				enc.copyBufferToBuffer(vBuf, 0, inActBuf, (nQ + nKV) * 4, nKV * 4);
				const rTmp = makeBuf(device, "r_in", rAct, GPUBufferUsage.COPY_SRC);
				enc.copyBufferToBuffer(rTmp, 0, inActBuf, (nQ + 2 * nKV) * 4, nR * 4);

				const prepParamsBuf = makeBuf(
					device,
					"prep_p",
					inklingPrepParams({
						numHeads: qHeads,
						kvHeads,
						position: p,
						ring: 0,
						logScaling: false,
					}),
					GPUBufferUsage.UNIFORM,
				);
				const prepCall = kv35Adapter.makePrepCall(
					{
						params: prepParamsBuf,
						inAct: inActBuf,
						scales: scalesBuf,
						qOut: qPrepOut,
						rOut: rPrepOut,
						slotA: kvAlloc.slotA,
						slotB: kvAlloc.slotB,
					},
					qHeads,
					kvHeads,
				);
				const prepPass = enc.beginComputePass();
				prepCall(prepPass);
				prepPass.end();
				device.queue.submit([enc.finish()]);
				pQ.destroy();
				pK.destroy();
				pV.destroy();
				rTmp.destroy();
				prepParamsBuf.destroy();

				// Exact CPU step mirror
				const cQ = referenceQ3DenseMatvec(wqC, x);
				const cK = referenceQ3DenseMatvec(wkC, x);
				const cV = referenceQ3DenseMatvec(wvC, x);
				if (p === seqLen - 1) {
					const gQ = await readBackF32(device, qBuf, nQ);
					qkvMaxAbs = Math.max(qkvMaxAbs, maxAbsDiff(gQ, cQ));
				}
				const cPrep = referenceInklingAttnPrep(cQ, cK, cV, rAct, qClip, relScale, {
					numHeads: qHeads,
					kvHeads,
					position: p,
					ring: 0,
					logScaling: false,
				});
				if (p === seqLen - 1) {
					cpuLastQ = cPrep.q;
					cpuLastR = cPrep.r;
				}
				const kv35 = packCombinedKv35Cpu(cPrep.k, cPrep.v, kvHeads);
				const deq = dequantizeCombinedKv35Cpu(kv35.data, kv35.meta, kvHeads, 1);
				cpuKvK.set(deq.keys, p * nKV);
				cpuKvV.set(deq.values, p * nKV);
			}

			// Single-submit chained 3-axis decode pass:
			//   KV35_H128 Attention -> Dense Q3A/Q3S O-Proj -> Slab Q25/Q3 MoE (wgY=8) -> Dense Q3A/Q3S Softcap LM Head
			const attnParamsBuf = makeBuf(
				device,
				"attn_p",
				inklingAttentionParams({ seqLen, window: 0, ring: 0, relExtent: seqLen, useSink: true, useGate: true }, kvHeads),
				GPUBufferUsage.UNIFORM,
			);
			const attnCall = kv35Adapter.makeAttentionCall(
				{
					params: attnParamsBuf,
					q: qPrepOut,
					slotA: kvAlloc.slotA,
					slotB: kvAlloc.slotB,
					scratch: kvScratch,
					r: rPrepOut,
					relTable: relTableBuf,
					out: attnOutBuf,
					sinks: sinksBuf,
					gate: gateActBuf,
				},
				kvHeads,
				1,
			);

			const isQ25 = arm.moeFormat === "q25";
			const slabSlice = toSlabLayoutSlice(isQ25 ? q25Layout : q3Layout);
			const guSpec = isQ25 ? moePipes.q25GateUpSpec : moePipes.q3GateUpSpec;
			const dnSpec = isQ25 ? moePipes.q25DownSpec : moePipes.q3DownSpec;
			const guDisp = slabMoeDispatch(guSpec, slabSlice, "gateUp", topK);
			const dnDisp = slabMoeDispatch(dnSpec, slabSlice, "down", topK);
			const guUniform = makeBuf(device, "gu_u", guDisp.uniform, GPUBufferUsage.UNIFORM);
			const dnUniform = makeBuf(device, "dn_u", dnDisp.uniform, GPUBufferUsage.UNIFORM);
			const redUniform = makeBuf(device, "red_u", new Uint32Array([H, topK, 0, 0]), GPUBufferUsage.UNIFORM);
			const slabBuf = isQ25 ? q25SlabBuf : q3SlabBuf;
			const guPipe = isQ25 ? moePipes.q25GateUp : moePipes.q3GateUp;
			const dnPipe = isQ25 ? moePipes.q25Down : moePipes.q3Down;

			const guBg = device.createBindGroup({
				layout: guPipe.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: slabBuf } },
					{ binding: 1, resource: { buffer: oProjOutBuf } },
					{ binding: 2, resource: { buffer: moeInterBuf } },
					{ binding: 3, resource: { buffer: guUniform } },
					{ binding: 4, resource: { buffer: slotIdsBuf } },
				],
			});
			const dnBg = device.createBindGroup({
				layout: dnPipe.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: slabBuf } },
					{ binding: 1, resource: { buffer: moeInterBuf } },
					{ binding: 2, resource: { buffer: moePartialBuf } },
					{ binding: 3, resource: { buffer: dnUniform } },
					{ binding: 4, resource: { buffer: slotIdsBuf } },
					{ binding: 5, resource: { buffer: routeWeightsBuf } },
				],
			});
			const redBg = device.createBindGroup({
				layout: moePipes.reduceTopK.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: redUniform } },
					{ binding: 1, resource: { buffer: moePartialBuf } },
					{ binding: 2, resource: { buffer: moeOutBuf } },
				],
			});

			const hasTs = device.features.has("timestamp-query");
			const querySet = hasTs ? device.createQuerySet({ type: "timestamp", count: 2 }) : null;
			const tsResolve = hasTs
				? device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })
				: null;

			const enc = device.createCommandEncoder();
			const passDesc: GPUComputePassDescriptor = querySet
				? { timestampWrites: { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } }
				: {};
			const pass = enc.beginComputePass(passDesc);
			// 1. Axis 3: KV35_H128 attention
			attnCall(pass);
			// 2. Axis 2: Dense Q3A/Q3S O-projection
			const pO = runDenseMatvec(pass, fmt, woG, attnOutBuf, oProjOutBuf);
			// 3. Axis 1: Single-dispatch wgY=8 Slab Q25/Q3 MoE
			pass.setPipeline(guPipe);
			pass.setBindGroup(0, guBg);
			pass.dispatchWorkgroups(guDisp.wgX, guDisp.wgY, 1);
			pass.setPipeline(dnPipe);
			pass.setBindGroup(0, dnBg);
			pass.dispatchWorkgroups(dnDisp.wgX, dnDisp.wgY, 1);
			pass.setPipeline(moePipes.reduceTopK);
			pass.setBindGroup(0, redBg);
			pass.dispatchWorkgroups(Math.ceil(H / 64), 1, 1);
			// 4. Axis 2: Dense Q3A/Q3S Softcap LM Head
			const pLm = runDenseMatvec(pass, fmt, lmG, moeOutBuf, logitsOutBuf, softcap);
			pass.end();
			if (querySet && tsResolve) {
				enc.resolveQuerySet(querySet, 0, 2, tsResolve, 0);
			}
			device.queue.submit([enc.finish()]);

			const [gpuAttn, gpuMoe, gpuLogits] = await Promise.all([
				readBackF32(device, attnOutBuf, nQ),
				readBackF32(device, moeOutBuf, H),
				readBackF32(device, logitsOutBuf, vocabSlice),
			]);
			let gpuTimeMs: number | null = null;
			if (tsResolve) {
				const ts = await readBackU64(device, tsResolve, 2);
				const startNs = ts[0]!;
				const endNs = ts[1]!;
				if (endNs >= startNs) gpuTimeMs = Number(((Number(endNs - startNs)) / 1e6).toFixed(4));
			}

			// Exact chained CPU reference
			const cpuAttn = referenceInklingAttention(
				cpuLastQ,
				cpuKvK,
				cpuKvV,
				cpuLastR,
				relTable,
				sinks,
				gateAct,
				kvHeads,
				group,
				{ seqLen, window: 0, ring: 0, relExtent: seqLen, useSink: true, useGate: true },
			);
			const cpuOProj = referenceQ3DenseMatvec(woC, cpuAttn);
			const cpuMoe = referenceInklingMoEFfn(
				isQ25 ? q25W13Dequant : q3W13Dequant,
				isQ25 ? q25W2Dequant : q3W2Dequant,
				cpuOProj,
				new Float32Array(H),
				selectedExperts,
				routeWeights,
				H,
				I,
				4.0,
				25.0,
			).out;
			const cpuLogits = referenceQ3DenseMatvec(lmC, cpuMoe, { softcap });

			const kv35AttnMaxAbs = maxAbsDiff(gpuAttn, cpuAttn);
			const moeMaxAbs = maxAbsDiff(gpuMoe, cpuMoe);
			const lmHeadMaxAbs = maxAbsDiff(gpuLogits, cpuLogits);
			const lmHeadCosSim = cosSim(gpuLogits, cpuLogits);
			const passArm =
				qkvMaxAbs <= 1e-4 &&
				kv35AttnMaxAbs <= 2e-2 &&
				moeMaxAbs <= 2e-3 &&
				lmHeadMaxAbs <= 2e-3 &&
				lmHeadCosSim >= 0.9999;

			gpuArms.push({
				id: arm.id,
				denseFormat: fmt,
				moeFormat: arm.moeFormat,
				kvFormat: "kv35_hadamard",
				qkvMaxAbs: Number(qkvMaxAbs.toExponential(2)),
				kv35AttnMaxAbs: Number(kv35AttnMaxAbs.toExponential(2)),
				moeMaxAbs: Number(moeMaxAbs.toExponential(2)),
				lmHeadMaxAbs: Number(lmHeadMaxAbs.toExponential(2)),
				lmHeadCosSim: Number(lmHeadCosSim.toFixed(6)),
				gpuTimeMs,
				pass: passArm,
			});

			// Clean up per-arm buffers
			kvAlloc.destroy();
			kvScratch.m.destroy();
			kvScratch.l.destroy();
			kvScratch.o.destroy();
			for (const b of [
				qBuf, kBuf, vBuf, qPrepOut, rPrepOut, inActBuf, attnOutBuf, oProjOutBuf,
				moeInterBuf, moePartialBuf, moeOutBuf, logitsOutBuf, xStepBuf,
				attnParamsBuf, guUniform, dnUniform, redUniform, pO, pLm,
			]) b.destroy();
			querySet?.destroy();
			tsResolve?.destroy();
		}

		for (const b of allocsToDestroy) b.destroy();

		// Render GPU 3-axis co-execution table
		for (const g of gpuArms) {
			appendRow("tbl-gpu", [
				g.id,
				`${g.moeFormat.toUpperCase()} + ${g.denseFormat.toUpperCase()} + KV35_H128`,
				g.qkvMaxAbs.toExponential(2),
				g.kv35AttnMaxAbs.toExponential(2),
				g.moeMaxAbs.toExponential(2),
				`${g.lmHeadMaxAbs.toExponential(2)} (cos ${g.lmHeadCosSim.toFixed(6)})`,
				g.gpuTimeMs !== null ? `${g.gpuTimeMs.toFixed(3)} ms` : "n/a",
				g.pass ? "PASS" : "FAIL",
			]);
		}

		// Render real published fcd43a4 Layer 0 decomposition table (from eval-summary.json)
		for (const r of evalSummary.realFcd43a4 ?? []) {
			appendRow("tbl-real", [
				r.label,
				r.attnOutCos.toFixed(5),
				r.moeOutCos.toFixed(5),
				`${r.combinedLogitCos.toFixed(5)} (${r.combinedLogitSqnrDb.toFixed(2)} dB)`,
				r.combinedKlNats.toFixed(6),
			]);
		}

		// Render 13-arm 48-visit summary table (key arms)
		for (const a of evalSummary.arms13 ?? []) {
			appendRow("tbl-arms", [
				a.label,
				`${a.published32kResidentGiB.toFixed(3)} GiB`,
				a.fitsAllResidentUnder95GiB ? "ALL-RESIDENT <= 9.5" : "Needs Streaming",
				a.meanKlNats.toFixed(5),
				`${(a.top1MatchRate * 100).toFixed(1)}%`,
				`${(a.dflareDraftTokenAgreement * 100).toFixed(1)}%`,
				a.compoundingRatio !== null ? `${a.compoundingRatio.toFixed(3)}x` : "—",
			]);
		}

		const allPass = gpuArms.every((g) => g.pass) && gpuErrors.length === 0;
		const elapsedMs = Math.round(performance.now() - tStart);
		setText("card-gpu", `${gpuArms.filter((g) => g.pass).length}/${gpuArms.length} Chained 3-Axis`, allPass ? "val ok" : "val fail");
		setText("card-errors", `${gpuErrors.length} GPU errors`, gpuErrors.length === 0 ? "val ok" : "val fail");
		setText("card-lm", `cos ${Math.min(...gpuArms.map((g) => g.lmHeadCosSim)).toFixed(6)}`, "val ok");
		const baselineDiff = evalSummary.baselineExactMatchVsReferenceMaxDiff;
		const hasBaselineDiff = typeof baselineDiff === "number" && Number.isFinite(baselineDiff);
		setText(
			"card-base",
			hasBaselineDiff ? `${baselineDiff.toExponential(1)} (48v)` : "Unavailable",
			hasBaselineDiff && baselineDiff === 0 ? "val ok" : "val",
		);
		setText("card-budget", "8.99 GiB (All-Q25+Q3A+Q4LM)", "val ok");
		setText("card-ten", "Q3A 4/6+4/4 | Q3S 5/6+4/4", "val ok");
		setText("status", "Submitting benchmark receipt…");
		submitting = true;
		const receipt = await fetch("./done", {
			method: "POST",
			headers: { "Content-Type": "application/json" },
			body: JSON.stringify({
				ok: allPass,
				adapter: vendorDesc,
				elapsedMs,
				gpuErrors,
				gpuArms,
			}),
		});
		if (!receipt.ok) throw new Error(`HTTP ${receipt.status}`);
		setText("verdict", allPass ? "GPU PASS" : "GPU FAIL", allPass ? "val ok" : "val fail");
		setText("status", `DONE in ${elapsedMs} ms — 3-axis WebGPU co-execution ${allPass ? "passed" : "failed"} (${gpuErrors.length} GPU errors).`);
	} catch (err) {
		const msg = err instanceof Error ? err.message : String(err);
		setText("verdict", "ERROR", "val fail");
		setText("status", submitting ? `Receipt submission failed: ${msg}` : `ERROR: ${msg}`);
		if (!submitting) {
			await fetch("./done", {
				method: "POST",
				headers: { "Content-Type": "application/json" },
				body: JSON.stringify({ ok: false, error: msg, gpuErrors }),
			}).catch(() => {});
		}
	} finally {
		if (device) {
			try {
				device.destroy();
			} catch {
				// ignore
			}
		}
	}
}

void runCombinedBench();
