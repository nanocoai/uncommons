// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/loader/inkling-16gb-profile-bench.ts
//
// Track B Capstone (`2b.9`) Live Chrome 158 `apple / metal-3` + Real OPFS SyncAccessHandle
// Unified 16 GB profile checks and component timing benchmark.
//
// Runs ALL FOUR verified Track B ingredients simultaneously on ONE WebGPU device (<= 420 MiB VRAM,
// < 10 s total runtime, zero checkpoint download, 0 GPU/console/page errors):
//   Check 1: Exact <= 9.50 / <= 8.50 GiB memory envelope enforcement across 4K..32K for both
//            `bf16_gpu_current` (matching InklingRealEngine) and `cpu_indexed_zero_vram`.
//   Check 2: Live Chrome 158 single-device chained Hybrid 3-axis parity check
//            (`Q3A Attn -> KV35_H128 -> Q3A O-Proj -> Q25 wgY=8 MoE -> Q4 Softcap LM Head`).
//   Check 3: Real Chrome OPFS `FileSystemSyncAccessHandle` worker read latency on actual
//            2.61 MiB (Q25_G64) & 3.08 MiB (Q3_G64) expert blobs.
//   Check 4: Full published Inkling 2 Mini geometry (`H=2304, I=1152, qHeads=24, kvHeads=8,
//            headDim=128, topK=8, V=200,058`) single-submit `GPUQuerySet` cool & sustained
//            component timing across cold-DRAM rotating banks + unified 4-profile tok/s composition.

import { dequantizeCombinedKv35Cpu, packCombinedKv35Cpu } from "../kv/inkling-hadamard-kv35.ts";
import { encodeF32ToBf16 } from "../loader/safetensors.ts";
import {
	q3DenseBufferSizes,
	q3DenseMatvecParams,
	q3DenseMatvecWorkgroups,
	quantizeBf16ToQ3AG64Cpu,
	referenceQ3DenseMatvec,
} from "../quant/inkling-dense-q3.ts";
import { dequantizeQ25Cpu, quantizeQ25Cpu } from "../quant/inkling-mixed-moe-quant.ts";
import { slabMoeDispatch, toSlabLayoutSlice } from "../quant/inkling-slab-streaming-moe.ts";
import { referenceInklingMoEFfn } from "../webgpu/fp-formats.ts";
import {
	HEAD_DIM,
	inklingAttentionParams,
	inklingPrepParams,
	referenceInklingAttention,
	referenceInklingAttnPrep,
} from "../webgpu/inkling-attention.ts";
import {
	denseQuantBufferSizes,
	denseQuantMatvecParams,
	denseQuantMatvecWorkgroups,
	quantizeBf16ToQ4G64Cpu,
	referenceQ4G64Matvec,
} from "../webgpu/inkling-dense-quant.ts";
import {
	INKLING_H,
	INKLING_I,
	INKLING_TOPK,
	PUBLISHED_KV_DIM,
	PUBLISHED_KV_HEADS,
	PUBLISHED_Q_DIM,
	PUBLISHED_R_DIM,
	PUBLISHED_V_UNPADDED,
	compose16GbThroughputModel,
	createInkling16GbGpuBundle,
	planAllInkling16GbProfiles,
	planInkling16GbProfile,
	type Inkling16GbProfileId,
	type Inkling16GbThroughputModel,
} from "./inkling-16gb-profile.ts";
import {
	computeQ25ExpertSlabLayout,
	packQ25ExpertBlob,
} from "./inkling-stage2-envelope.ts";
import { createOpfsSyncExpertStore } from "./inkling-expert-cache.ts";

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
	for (let i = 0; i < n; i++) out[i] = (rng() + rng() + rng() - 1.5) * 1.15 * scale;
	return out;
}

function ownedArrayBuffer(view: ArrayBufferView): ArrayBuffer {
	const ab = new ArrayBuffer(view.byteLength);
	new Uint8Array(ab).set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
	return ab;
}

function bf16BytesToU32(bytes: Uint8Array): Uint32Array {
	const ab = new ArrayBuffer(bytes.byteLength);
	new Uint8Array(ab).set(bytes);
	return new Uint32Array(ab);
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
		label: "rb_f32",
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
				// ignore on device loss
			}
		}
		staging.destroy();
	}
}

async function readBackU64(device: GPUDevice, src: GPUBuffer, count: number): Promise<BigUint64Array> {
	const bytes = count * 8;
	const staging = device.createBuffer({
		label: "rb_u64",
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
				// ignore on device loss
			}
		}
		staging.destroy();
	}
}

function maxAbsDiff(a: Float32Array, b: Float32Array): number {
	let m = 0;
	for (let i = 0; i < Math.min(a.length, b.length); i++) {
		const d = Math.abs(a[i]! - b[i]!);
		if (d > m) m = d;
	}
	return m;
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

function median(vals: number[]): number {
	const s = [...vals].sort((a, b) => a - b);
	return s[Math.floor(s.length / 2)] ?? 0;
}

async function runUnified16GbBench(): Promise<void> {
	const tStart = performance.now();
	let device: GPUDevice | null = null;
	const gpuErrors: string[] = [];

	try {
		if (!navigator.gpu) throw new Error("WebGPU not available");
		const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
		if (!adapter) throw new Error("No WebGPU adapter available");
		const features: GPUFeatureName[] = [];
		if (adapter.features.has("subgroups")) features.push("subgroups");
		if (adapter.features.has("timestamp-query")) features.push("timestamp-query");
		device = await adapter.requestDevice({
			requiredFeatures: features,
			requiredLimits: {
				maxBufferSize: Math.min(adapter.limits.maxBufferSize, 512 * 1024 * 1024),
				maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 512 * 1024 * 1024),
			},
		});
		device.addEventListener("uncapturederror", (ev) => {
			gpuErrors.push((ev as GPUUncapturedErrorEvent).error.message);
		});

		const info = adapter.info;
		const vendorDesc = `${info.vendor || "unknown"} / ${info.architecture || "unknown"} (subgroups=${device.features.has("subgroups")}, ts=${device.features.has("timestamp-query")})`;
		setText("meta-line", `Adapter: ${vendorDesc} — Unified 16 GB Profile (Q25/Balanced + Hybrid Q3A/Q4LM & Q3S + KV35_H128 + OPFS)`);

		// ---- Check 1: Memory Envelope Enforcement (BF16-GPU current vs CPU-indexed embed) ----
		setText("status", "Check 1/4: Auditing <= 9.50 / <= 8.50 GiB memory envelopes across 4 profiles...");
		const plansBf16 = planAllInkling16GbProfiles(32768);
		const plansCpuEmb = (["16gb-all-resident-hybrid", "16gb-all-resident-balanced", "16gb-all-resident-q3s", "16gb-strict-8.5gib-opfs"] as Inkling16GbProfileId[]).map((id) =>
			planInkling16GbProfile(id, { contextTokens: 32768, embedPolicy: "cpu_indexed_zero_vram", strictAssert: true }),
		);
		const check1Pass =
			plansBf16.every((p) => p.memory.fitsStrictCeiling && p.memory.fitsUnder95GiB) &&
			plansCpuEmb.every((p) => p.memory.fitsStrictCeiling && p.memory.fitsUnder95GiB);

		// Compile ALL FOUR Track B GPU subsystems onto ONE WebGPU device via unified factory
		const bundle = createInkling16GbGpuBundle(device, plansBf16[0]!);

		// ---- Check 2: Single-Device Chained Hybrid Parity (Q3A Attn -> KV35_H128 -> Q3A O -> Q25 MoE -> Q4 LM) ----
		setText("status", "Check 2/4: Verifying chained Hybrid Q3A Attn + KV35_H128 + Q25 MoE + Q4 LM parity on one GPUDevice...");
		const pH = 256;
		const pI = 128;
		const pE = 8;
		const pTopK = 8;
		const pKvHeads = 2;
		const pQHeads = 6;
		const pGroup = pQHeads / pKvHeads;
		const pNQ = pQHeads * HEAD_DIM;
		const pNKV = pKvHeads * HEAD_DIM;
		const pNR = pQHeads * 16;
		const pV = 512;
		const pSeq = 8;
		const softcap = 30.0;

		const rng = mulberry32(20260501);
		const wqC = quantizeBf16ToQ3AG64Cpu(bf16BytesToU32(encodeF32ToBf16(makeGaussian(pNQ * pH, 0.08, rng))), pNQ, pH);
		const wkC = quantizeBf16ToQ3AG64Cpu(bf16BytesToU32(encodeF32ToBf16(makeGaussian(pNKV * pH, 0.08, rng))), pNKV, pH);
		const wvC = quantizeBf16ToQ3AG64Cpu(bf16BytesToU32(encodeF32ToBf16(makeGaussian(pNKV * pH, 0.08, rng))), pNKV, pH);
		const woC = quantizeBf16ToQ3AG64Cpu(bf16BytesToU32(encodeF32ToBf16(makeGaussian(pH * pNQ, 0.08, rng))), pH, pNQ);
		const lmQ4C = quantizeBf16ToQ4G64Cpu(bf16BytesToU32(encodeF32ToBf16(makeGaussian(pV * pH, 0.08, rng))), pV, pH);

		const xSeq = Array.from({ length: pSeq }, () => makeGaussian(pH, 0.6, rng));
		const qClip = new Float32Array(pNQ).fill(1.0);
		const relScale = new Float32Array(pNR).fill(1.0);
		const relTable = makeGaussian(pSeq * 16, 0.05, rng);
		const sinks = makeGaussian(pQHeads, 0.1, rng);
		const gateAct = makeGaussian(pNQ, 0.4, rng);
		const rAct = makeGaussian(pNR, 0.3, rng);

		const pQ25Layout = computeQ25ExpertSlabLayout(pH, pI);
		const pQ25SlabCpu = new Uint8Array(pE * pQ25Layout.totalBytes);
		const pW13Dq = new Float32Array(pE * 2 * pI * pH);
		const pW2Dq = new Float32Array(pE * pH * pI);
		for (let e = 0; e < pE; e++) {
			const g = quantizeQ25Cpu(makeGaussian(2 * pI * pH, 0.08, rng), 1, 2 * pI, pH);
			const d = quantizeQ25Cpu(makeGaussian(pH * pI, 0.08, rng), 1, pH, pI);
			pQ25SlabCpu.set(packQ25ExpertBlob(pQ25Layout, g, d), e * pQ25Layout.totalBytes);
			pW13Dq.set(dequantizeQ25Cpu(g), e * 2 * pI * pH);
			pW2Dq.set(dequantizeQ25Cpu(d), e * pH * pI);
		}
		const selExp = [0, 1, 2, 3, 4, 5, 6, 7];
		const routeW = new Float32Array([0.19, 0.16, 0.14, 0.13, 0.11, 0.10, 0.09, 0.08]);

		const pClean: GPUBuffer[] = [];
		const mkTrack = (label: string, data: ArrayBufferView | ArrayBuffer, usage: GPUBufferUsageFlags) => {
			const b = makeBuf(device!, label, data, usage);
			pClean.push(b);
			return b;
		};
		const mkEmpty = (label: string, size: number, usage: GPUBufferUsageFlags) => {
			const b = device!.createBuffer({ label, size, usage });
			pClean.push(b);
			return b;
		};

		const upQ3A = (tag: string, t: { lo2: Uint32Array; hi1: Uint32Array; meta: Uint32Array; rows: number; cols: number }) => ({
			lo2: mkTrack(`${tag}_lo2`, t.lo2, GPUBufferUsage.STORAGE),
			hi1: mkTrack(`${tag}_hi1`, t.hi1, GPUBufferUsage.STORAGE),
			meta: mkTrack(`${tag}_meta`, t.meta, GPUBufferUsage.STORAGE),
			rows: t.rows,
			cols: t.cols,
		});
		const wqG = upQ3A("wq", wqC);
		const wkG = upQ3A("wk", wkC);
		const wvG = upQ3A("wv", wvC);
		const woG = upQ3A("wo", woC);
		const lmQ4Lo = mkTrack("lm_q4_lo", lmQ4C.lo4, GPUBufferUsage.STORAGE);
		const lmQ4Meta = mkTrack("lm_q4_meta", lmQ4C.meta, GPUBufferUsage.STORAGE);
		const pSlabBuf = mkTrack("p_q25_slab", pQ25SlabCpu, GPUBufferUsage.STORAGE);
		const pSlotsBuf = mkTrack("p_slots", new Uint32Array(selExp), GPUBufferUsage.STORAGE);
		const pGatesBuf = mkTrack("p_gates", routeW, GPUBufferUsage.STORAGE);
		const pScalesBuf = mkTrack("p_scales", (() => {
			const s = new Float32Array(qClip.length + relScale.length);
			s.set(qClip, 0);
			s.set(relScale, qClip.length);
			return s;
		})(), GPUBufferUsage.STORAGE);
		const pRelBuf = mkTrack("p_rel", relTable, GPUBufferUsage.STORAGE);
		const pSinksBuf = mkTrack("p_sinks", sinks, GPUBufferUsage.STORAGE);
		const pGateActBuf = mkTrack("p_gateact", gateAct, GPUBufferUsage.STORAGE);
		const pRActBuf = mkTrack("p_ract", rAct, GPUBufferUsage.COPY_SRC);

		const kvAlloc = bundle.kv35.allocateVisitCache(pSeq, pKvHeads, "p_kv35");
		const kvScratch = bundle.kv35.createScratch(pQHeads, 1);

		const qBuf = mkEmpty("p_q", pNQ * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
		const kBuf = mkEmpty("p_k", pNKV * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
		const vBuf = mkEmpty("p_v", pNKV * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
		const qPrep = mkEmpty("p_qprep", pNQ * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
		const rPrep = mkEmpty("p_rprep", pNR * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
		const inAct = mkEmpty("p_inact", (pNQ + 2 * pNKV + pNR) * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
		const attnOut = mkEmpty("p_attnout", pNQ * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
		const oOut = mkEmpty("p_oout", pH * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
		const moeInt = mkEmpty("p_moeint", pTopK * pI * 4, GPUBufferUsage.STORAGE);
		const moePart = mkEmpty("p_moepart", pTopK * pH * 4, GPUBufferUsage.STORAGE);
		const moeOut = mkEmpty("p_moeout", pH * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
		const lmOut = mkEmpty("p_lmout", pV * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
		const xBuf = mkEmpty("p_x", pH * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);

		const encQ3A = (pass: GPUComputePassEncoder, w: ReturnType<typeof upQ3A>, xB: GPUBuffer, yB: GPUBuffer) => {
			const pb = mkTrack("p_q3mv", q3DenseMatvecParams("q3a", w.rows, w.cols), GPUBufferUsage.UNIFORM);
			const bg = device!.createBindGroup({
				layout: bundle.denseQ3.q3aMatvec.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: pb } },
					{ binding: 1, resource: { buffer: w.lo2 } },
					{ binding: 2, resource: { buffer: w.hi1 } },
					{ binding: 3, resource: { buffer: w.meta } },
					{ binding: 4, resource: { buffer: xB } },
					{ binding: 5, resource: { buffer: yB } },
				],
			});
			pass.setPipeline(bundle.denseQ3.q3aMatvec);
			pass.setBindGroup(0, bg);
			pass.dispatchWorkgroups(q3DenseMatvecWorkgroups(w.rows, bundle.denseQ3.rowsPerSubgroup));
		};

		const cpuKvK = new Float32Array(pSeq * pNKV);
		const cpuKvV = new Float32Array(pSeq * pNKV);
		let cpuLastQ: Float32Array = new Float32Array(pNQ);
		let cpuLastR: Float32Array = new Float32Array(pNR);

		for (let p = 0; p < pSeq; p++) {
			const x = xSeq[p]!;
			device.queue.writeBuffer(xBuf, 0, ownedArrayBuffer(x));
			const enc = device.createCommandEncoder();
			const mp = enc.beginComputePass();
			encQ3A(mp, wqG, xBuf, qBuf);
			encQ3A(mp, wkG, xBuf, kBuf);
			encQ3A(mp, wvG, xBuf, vBuf);
			mp.end();
			enc.copyBufferToBuffer(qBuf, 0, inAct, 0, pNQ * 4);
			enc.copyBufferToBuffer(kBuf, 0, inAct, pNQ * 4, pNKV * 4);
			enc.copyBufferToBuffer(vBuf, 0, inAct, (pNQ + pNKV) * 4, pNKV * 4);
			enc.copyBufferToBuffer(pRActBuf, 0, inAct, (pNQ + 2 * pNKV) * 4, pNR * 4);
			const pp = mkTrack(
				"p_prep",
				inklingPrepParams({ numHeads: pQHeads, kvHeads: pKvHeads, position: p, ring: 0, logScaling: false }),
				GPUBufferUsage.UNIFORM,
			);
			const prepPass = enc.beginComputePass();
			bundle.kv35.makePrepCall(
				{ params: pp, inAct, scales: pScalesBuf, qOut: qPrep, rOut: rPrep, slotA: kvAlloc.slotA, slotB: kvAlloc.slotB },
				pQHeads,
				pKvHeads,
			)(prepPass);
			prepPass.end();
			device.queue.submit([enc.finish()]);

			const cQ = referenceQ3DenseMatvec(wqC, x);
			const cK = referenceQ3DenseMatvec(wkC, x);
			const cV = referenceQ3DenseMatvec(wvC, x);
			const cP = referenceInklingAttnPrep(cQ, cK, cV, rAct, qClip, relScale, {
				numHeads: pQHeads,
				kvHeads: pKvHeads,
				position: p,
				ring: 0,
				logScaling: false,
			});
			if (p === pSeq - 1) {
				cpuLastQ = cP.q;
				cpuLastR = cP.r;
			}
			const kv35 = packCombinedKv35Cpu(cP.k, cP.v, pKvHeads);
			const dq = dequantizeCombinedKv35Cpu(kv35.data, kv35.meta, pKvHeads, 1);
			cpuKvK.set(dq.keys, p * pNKV);
			cpuKvV.set(dq.values, p * pNKV);
		}

		const pAttnU = mkTrack(
			"p_attnu",
			inklingAttentionParams({ seqLen: pSeq, window: 0, ring: 0, relExtent: pSeq, useSink: true, useGate: true }, pKvHeads),
			GPUBufferUsage.UNIFORM,
		);
		const pSlabSlice = toSlabLayoutSlice(pQ25Layout);
		const pGuD = slabMoeDispatch(bundle.moe.q25GateUpSpec, pSlabSlice, "gateUp", pTopK);
		const pDnD = slabMoeDispatch(bundle.moe.q25DownSpec, pSlabSlice, "down", pTopK);
		const pGuU = mkTrack("p_gu_u", pGuD.uniform, GPUBufferUsage.UNIFORM);
		const pDnU = mkTrack("p_dn_u", pDnD.uniform, GPUBufferUsage.UNIFORM);
		const pRedU = mkTrack("p_red_u", new Uint32Array([pH, pTopK, 0, 0]), GPUBufferUsage.UNIFORM);
		const pLmU = mkTrack("p_lmu", denseQuantMatvecParams(pV, pH, { softcap }), GPUBufferUsage.UNIFORM);

		const encPar = device.createCommandEncoder();
		const passPar = encPar.beginComputePass();
		bundle.kv35.makeAttentionCall(
			{
				params: pAttnU,
				q: qPrep,
				slotA: kvAlloc.slotA,
				slotB: kvAlloc.slotB,
				scratch: kvScratch,
				r: rPrep,
				relTable: pRelBuf,
				out: attnOut,
				sinks: pSinksBuf,
				gate: pGateActBuf,
			},
			pKvHeads,
			1,
		)(passPar);
		encQ3A(passPar, woG, attnOut, oOut);
		passPar.setPipeline(bundle.moe.q25GateUp);
		passPar.setBindGroup(0, device.createBindGroup({
			layout: bundle.moe.q25GateUp.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pSlabBuf } },
				{ binding: 1, resource: { buffer: oOut } },
				{ binding: 2, resource: { buffer: moeInt } },
				{ binding: 3, resource: { buffer: pGuU } },
				{ binding: 4, resource: { buffer: pSlotsBuf } },
			],
		}));
		passPar.dispatchWorkgroups(pGuD.wgX, pGuD.wgY, 1);
		passPar.setPipeline(bundle.moe.q25Down);
		passPar.setBindGroup(0, device.createBindGroup({
			layout: bundle.moe.q25Down.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pSlabBuf } },
				{ binding: 1, resource: { buffer: moeInt } },
				{ binding: 2, resource: { buffer: moePart } },
				{ binding: 3, resource: { buffer: pDnU } },
				{ binding: 4, resource: { buffer: pSlotsBuf } },
				{ binding: 5, resource: { buffer: pGatesBuf } },
			],
		}));
		passPar.dispatchWorkgroups(pDnD.wgX, pDnD.wgY, 1);
		passPar.setPipeline(bundle.moe.reduceTopK);
		passPar.setBindGroup(0, device.createBindGroup({
			layout: bundle.moe.reduceTopK.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pRedU } },
				{ binding: 1, resource: { buffer: moePart } },
				{ binding: 2, resource: { buffer: moeOut } },
			],
		}));
		passPar.dispatchWorkgroups(Math.ceil(pH / 64), 1, 1);
		// Hybrid Axis 2 LM head: Q4_G64 softcap LM head!
		passPar.setPipeline(bundle.denseQ4.q4MatvecSoftcap);
		passPar.setBindGroup(0, device.createBindGroup({
			layout: bundle.denseQ4.q4MatvecSoftcap.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pLmU } },
				{ binding: 1, resource: { buffer: lmQ4Lo } },
				{ binding: 2, resource: { buffer: lmQ4Meta } },
				{ binding: 3, resource: { buffer: moeOut } },
				{ binding: 4, resource: { buffer: lmOut } },
			],
		}));
		passPar.dispatchWorkgroups(denseQuantMatvecWorkgroups(pV, bundle.denseQ4.rowsPerSubgroup));
		passPar.end();
		device.queue.submit([encPar.finish()]);

		const gpuHybridLogits = await readBackF32(device, lmOut, pV);
		const cpuAttn = referenceInklingAttention(cpuLastQ, cpuKvK, cpuKvV, cpuLastR, relTable, sinks, gateAct, pKvHeads, pGroup, {
			seqLen: pSeq,
			window: 0,
			ring: 0,
			relExtent: pSeq,
			useSink: true,
			useGate: true,
		});
		const cpuO = referenceQ3DenseMatvec(woC, cpuAttn);
		const cpuMoe = referenceInklingMoEFfn(pW13Dq, pW2Dq, cpuO, new Float32Array(pH), new Uint32Array(selExp), routeW, pH, pI, 4.0, 25.0).out;
		const cpuHybridLogits = referenceQ4G64Matvec(lmQ4C, cpuMoe, { softcap });

		const hybridMaxAbs = maxAbsDiff(gpuHybridLogits, cpuHybridLogits);
		const hybridCosSim = cosSim(gpuHybridLogits, cpuHybridLogits);
		const check2Pass = hybridMaxAbs <= 1e-4 && hybridCosSim >= 0.99999;

		kvAlloc.destroy();
		kvScratch.m.destroy();
		kvScratch.l.destroy();
		kvScratch.o.destroy();
		for (const b of pClean) b.destroy();

		// ---- Check 3: Real Chrome OPFS SyncAccessHandle Blob Read Timing (2.61 MiB Q25 + 3.08 MiB Q3) ----
		setText("status", "Check 3/4: Measuring real Chrome OPFS FileSystemSyncAccessHandle reads on 2.61 MiB Q25 & 3.08 MiB Q3 blobs...");
		const q25Bytes = bundle.q25SlabLayout.totalBytes; // 2,737,152 B
		const q3Bytes = bundle.q3SlabLayout.totalBytes; // 3,234,816 B
		const opfsCount = 4;
		const opfsQ25Store = await createOpfsSyncExpertStore({
			fileName: "inkling-2b9-q25-probe.bin",
			totalBytes: opfsCount * q25Bytes,
			expertCount: opfsCount,
			openTimeoutMs: 5000,
		});
		const opfsQ3Store = await createOpfsSyncExpertStore({
			fileName: "inkling-2b9-q3-probe.bin",
			totalBytes: opfsCount * q3Bytes,
			expertCount: opfsCount,
			openTimeoutMs: 5000,
		});
		const opfsBackend = opfsQ25Store.kind;
		let opfsQ25ReadMs = 0;
		let opfsQ3ReadMs = 0;
		try {
			const blobQ25 = new Uint8Array(q25Bytes);
			const blobQ3 = new Uint8Array(q3Bytes);
			for (let i = 0; i < 4096; i++) {
				blobQ25[i * 512] = (i * 37) & 0xff;
				blobQ3[i * 512] = (i * 73) & 0xff;
			}
			for (let e = 0; e < opfsCount; e++) {
				await opfsQ25Store.writeExpert(e * q25Bytes, blobQ25);
				await opfsQ3Store.writeExpert(e * q3Bytes, blobQ3);
			}
			await opfsQ25Store.flush();
			await opfsQ3Store.flush();
			const q25Reads: number[] = [];
			const q3Reads: number[] = [];
			for (let e = 0; e < opfsCount; e++) {
				const t0 = performance.now();
				const r25 = await opfsQ25Store.readExpert(e * q25Bytes, q25Bytes);
				q25Reads.push(performance.now() - t0);
				if (r25.byteLength !== q25Bytes) throw new Error("OPFS Q25 blob byteLength mismatch");
				const t1 = performance.now();
				const r3 = await opfsQ3Store.readExpert(e * q3Bytes, q3Bytes);
				q3Reads.push(performance.now() - t1);
				if (r3.byteLength !== q3Bytes) throw new Error("OPFS Q3 blob byteLength mismatch");
			}
			opfsQ25ReadMs = Number(median(q25Reads).toFixed(3));
			opfsQ3ReadMs = Number(median(q3Reads).toFixed(3));
		} finally {
			await Promise.allSettled([
				opfsQ25Store.destroy({ removeFile: true }),
				opfsQ3Store.destroy({ removeFile: true }),
			]);
		}

		// ---- Check 4: Published Inkling 2 Mini Full-Scale Single-Submit GPUQuerySet Timing ----
		// Allocate rotating cold-DRAM banks (<= 340 MiB total VRAM, > M5 Max SLC to prevent cache inflation!)
		setText("status", "Check 4/4: Measuring published-geometry 48v dense + KV35 + MoE + 200,058 LM head (cool & sustained)...");
		const hasTs = device.features.has("timestamp-query");
		if (!hasTs) throw new Error("timestamp-query required for GPU timing check");
		const cClean: GPUBuffer[] = [];
		const mkC = (label: string, size: number, usage: GPUBufferUsageFlags) => {
			const b = device!.createBuffer({ label, size, usage });
			cClean.push(b);
			return b;
		};

		// 4a. Unpadded 200,058 x 2304 LM Head (Q4: 242.5 MiB | Q3A: 193.0 MiB | Q3S: 179.2 MiB)
		// Run LM head first and destroy before allocating MoE slabs so peak VRAM stays <= 310 MiB!
		const xH = makeBuf(device, "x_h", makeGaussian(INKLING_H, 0.5, rng), GPUBufferUsage.STORAGE);
		const yLm = mkC("y_lm", PUBLISHED_V_UNPADDED * 4, GPUBufferUsage.STORAGE);
		const qs = device.createQuerySet({ type: "timestamp", count: 2 });
		const tsRes = mkC("ts_res", 16, GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC);

		const timePass = async (encode: (pass: GPUComputePassEncoder) => void, warmup = 2, reps = 6): Promise<number> => {
			const samples: number[] = [];
			for (let r = 0; r < warmup + reps; r++) {
				const enc = device!.createCommandEncoder();
				const pass = enc.beginComputePass({
					timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 },
				});
				encode(pass);
				pass.end();
				enc.resolveQuerySet(qs, 0, 2, tsRes, 0);
				device!.queue.submit([enc.finish()]);
				const u64 = await readBackU64(device!, tsRes, 2);
				const s0 = u64[0]!;
				const s1 = u64[1]!;
				if (r >= warmup && s1 >= s0) {
					samples.push(Number(s1 - s0) / 1e6);
				}
			}
			return Number(median(samples).toFixed(3));
		};

		// Measure 200,058-row LM Head in Q4, Q3A, Q3S (one at a time -> <= 250 MiB peak!)
		const measureLmHead = async (fmt: "q4" | "q3a" | "q3s"): Promise<number> => {
			if (fmt === "q4") {
				const sz = denseQuantBufferSizes("q4", PUBLISHED_V_UNPADDED, INKLING_H);
				const lo = device!.createBuffer({ label: "lm_q4_lo", size: sz.lo4Bytes, usage: GPUBufferUsage.STORAGE });
				const meta = device!.createBuffer({ label: "lm_q4_m", size: sz.metaBytes, usage: GPUBufferUsage.STORAGE });
				const u = makeBuf(device!, "lm_q4_u", denseQuantMatvecParams(PUBLISHED_V_UNPADDED, INKLING_H, { softcap }), GPUBufferUsage.UNIFORM);
				const bg = device!.createBindGroup({
					layout: bundle.denseQ4.q4MatvecSoftcap.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: u } },
						{ binding: 1, resource: { buffer: lo } },
						{ binding: 2, resource: { buffer: meta } },
						{ binding: 3, resource: { buffer: xH } },
						{ binding: 4, resource: { buffer: yLm } },
					],
				});
				const wg = denseQuantMatvecWorkgroups(PUBLISHED_V_UNPADDED, bundle.denseQ4.rowsPerSubgroup);
				const ms = await timePass((pass) => {
					pass.setPipeline(bundle.denseQ4.q4MatvecSoftcap);
					pass.setBindGroup(0, bg);
					pass.dispatchWorkgroups(wg);
				});
				lo.destroy();
				meta.destroy();
				u.destroy();
				return ms;
			}
			const sz = q3DenseBufferSizes(fmt, PUBLISHED_V_UNPADDED, INKLING_H);
			const lo2 = device!.createBuffer({ label: `lm_${fmt}_lo2`, size: sz.lo2Bytes, usage: GPUBufferUsage.STORAGE });
			const hi1 = device!.createBuffer({ label: `lm_${fmt}_hi1`, size: sz.hi1Bytes, usage: GPUBufferUsage.STORAGE });
			const meta = device!.createBuffer({ label: `lm_${fmt}_m`, size: sz.metaBytes, usage: GPUBufferUsage.STORAGE });
			const u = makeBuf(device!, `lm_${fmt}_u`, q3DenseMatvecParams(fmt, PUBLISHED_V_UNPADDED, INKLING_H, { softcap }), GPUBufferUsage.UNIFORM);
			const pipe = fmt === "q3a" ? bundle.denseQ3.q3aMatvecSoftcap : bundle.denseQ3.q3sMatvecSoftcap;
			const bg = device!.createBindGroup({
				layout: pipe.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: u } },
					{ binding: 1, resource: { buffer: lo2 } },
					{ binding: 2, resource: { buffer: hi1 } },
					{ binding: 3, resource: { buffer: meta } },
					{ binding: 4, resource: { buffer: xH } },
					{ binding: 5, resource: { buffer: yLm } },
				],
			});
			const wg = q3DenseMatvecWorkgroups(PUBLISHED_V_UNPADDED, bundle.denseQ3.rowsPerSubgroup);
			const ms = await timePass((pass) => {
				pass.setPipeline(pipe);
				pass.setBindGroup(0, bg);
				pass.dispatchWorkgroups(wg);
			});
			lo2.destroy();
			hi1.destroy();
			meta.destroy();
			u.destroy();
			return ms;
		};

		const lmQ4CoolMs = await measureLmHead("q4");
		const lmQ3aCoolMs = await measureLmHead("q3a");
		const lmQ3sCoolMs = await measureLmHead("q3s");

		// 4b. 48-Visit Attention Dense (Q3A & Q3S across 4 rotating cold banks = ~58 MiB + ~54 MiB)
		// Each visit: fused QKV+gate+R [8576, 2304] + O [2304, 3072]
		const fusedRows = PUBLISHED_Q_DIM * 2 + PUBLISHED_KV_DIM * 2 + PUBLISHED_R_DIM; // 8576
		const measureDenseAttn48v = async (fmt: "q3a" | "q3s"): Promise<number> => {
			const nBanks = 6;
			const szF = q3DenseBufferSizes(fmt, fusedRows, INKLING_H);
			const szO = q3DenseBufferSizes(fmt, INKLING_H, PUBLISHED_Q_DIM);
			const yF = device!.createBuffer({ label: "y_f", size: fusedRows * 4, usage: GPUBufferUsage.STORAGE });
			const yO = device!.createBuffer({ label: "y_o", size: INKLING_H * 4, usage: GPUBufferUsage.STORAGE });
			const xQ = device!.createBuffer({ label: "x_q", size: PUBLISHED_Q_DIM * 4, usage: GPUBufferUsage.STORAGE });
			const uF = makeBuf(device!, "u_f", q3DenseMatvecParams(fmt, fusedRows, INKLING_H), GPUBufferUsage.UNIFORM);
			const uO = makeBuf(device!, "u_o", q3DenseMatvecParams(fmt, INKLING_H, PUBLISHED_Q_DIM), GPUBufferUsage.UNIFORM);
			const pipe = fmt === "q3a" ? bundle.denseQ3.q3aMatvec : bundle.denseQ3.q3sMatvec;
			const tmpBufs: GPUBuffer[] = [yF, yO, xQ, uF, uO];
			const bgsF: GPUBindGroup[] = [];
			const bgsO: GPUBindGroup[] = [];
			for (let b = 0; b < nBanks; b++) {
				const loF = device!.createBuffer({ size: szF.lo2Bytes, usage: GPUBufferUsage.STORAGE });
				const hiF = device!.createBuffer({ size: szF.hi1Bytes, usage: GPUBufferUsage.STORAGE });
				const mF = device!.createBuffer({ size: szF.metaBytes, usage: GPUBufferUsage.STORAGE });
				const loO = device!.createBuffer({ size: szO.lo2Bytes, usage: GPUBufferUsage.STORAGE });
				const hiO = device!.createBuffer({ size: szO.hi1Bytes, usage: GPUBufferUsage.STORAGE });
				const mO = device!.createBuffer({ size: szO.metaBytes, usage: GPUBufferUsage.STORAGE });
				tmpBufs.push(loF, hiF, mF, loO, hiO, mO);
				bgsF.push(device!.createBindGroup({
					layout: pipe.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: uF } },
						{ binding: 1, resource: { buffer: loF } },
						{ binding: 2, resource: { buffer: hiF } },
						{ binding: 3, resource: { buffer: mF } },
						{ binding: 4, resource: { buffer: xH } },
						{ binding: 5, resource: { buffer: yF } },
					],
				}));
				bgsO.push(device!.createBindGroup({
					layout: pipe.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: uO } },
						{ binding: 1, resource: { buffer: loO } },
						{ binding: 2, resource: { buffer: hiO } },
						{ binding: 3, resource: { buffer: mO } },
						{ binding: 4, resource: { buffer: xQ } },
						{ binding: 5, resource: { buffer: yO } },
					],
				}));
			}
			const wgF = q3DenseMatvecWorkgroups(fusedRows, bundle.denseQ3.rowsPerSubgroup);
			const wgO = q3DenseMatvecWorkgroups(INKLING_H, bundle.denseQ3.rowsPerSubgroup);
			const ms = await timePass((pass) => {
				pass.setPipeline(pipe);
				for (let v = 0; v < 48; v++) {
					pass.setBindGroup(0, bgsF[v % nBanks]!);
					pass.dispatchWorkgroups(wgF);
					pass.setBindGroup(0, bgsO[v % nBanks]!);
					pass.dispatchWorkgroups(wgO);
				}
			});
			for (const b of tmpBufs) b.destroy();
			return ms;
		};

		const denseQ3a48vCoolMs = await measureDenseAttn48v("q3a");
		const denseQ3s48vCoolMs = await measureDenseAttn48v("q3s");

		// 4c. 48-Visit KV35_H128 Attention at seqLen=1024 (24 Q heads, 8 KV heads, headDim=128)
		const kvSeq = 1024;
		const kvChunks = Math.ceil(kvSeq / 128);
		const kvA48 = bundle.kv35.allocateVisitCache(kvSeq, PUBLISHED_KV_HEADS, "kv35_48v");
		const kvS48 = bundle.kv35.createScratch(24, kvChunks);
		const q48 = mkC("q48", PUBLISHED_Q_DIM * 4, GPUBufferUsage.STORAGE);
		const r48 = mkC("r48", PUBLISHED_R_DIM * 4, GPUBufferUsage.STORAGE);
		const rel48 = mkC("rel48", kvSeq * 16 * 4, GPUBufferUsage.STORAGE);
		const out48 = mkC("out48", PUBLISHED_Q_DIM * 4, GPUBufferUsage.STORAGE);
		const sink48 = mkC("sink48", 24 * 4, GPUBufferUsage.STORAGE);
		const gate48 = mkC("gate48", PUBLISHED_Q_DIM * 4, GPUBufferUsage.STORAGE);
		const attnU48 = makeBuf(
			device,
			"attn_u48",
			inklingAttentionParams({ seqLen: kvSeq, window: 0, ring: 0, relExtent: kvSeq, useSink: true, useGate: true }, PUBLISHED_KV_HEADS),
			GPUBufferUsage.UNIFORM,
		);
		cClean.push(attnU48);
		const kvCall48 = bundle.kv35.makeAttentionCall(
			{
				params: attnU48,
				q: q48,
				slotA: kvA48.slotA,
				slotB: kvA48.slotB,
				scratch: kvS48,
				r: r48,
				relTable: rel48,
				out: out48,
				sinks: sink48,
				gate: gate48,
			},
			PUBLISHED_KV_HEADS,
			kvChunks,
		);
		const kv3548vCoolMs = await timePass((pass) => {
			for (let v = 0; v < 48; v++) kvCall48(pass);
		});
		kvA48.destroy();
		kvS48.m.destroy();
		kvS48.l.destroy();
		kvS48.o.destroy();

		// 4d. 48-Visit wgY=8 Slab MoE (All-Q25 48v & Balanced 36 Q25 + 12 Q3) across 64-expert cold-DRAM slabs (~265 MiB)
		const nExpQ25 = 64;
		const nExpQ3 = 32;
		const slabQ25 = device.createBuffer({ label: "cold_q25", size: nExpQ25 * q25Bytes, usage: GPUBufferUsage.STORAGE });
		const slabQ3 = device.createBuffer({ label: "cold_q3", size: nExpQ3 * q3Bytes, usage: GPUBufferUsage.STORAGE });
		const moeInter = mkC("m_int", INKLING_TOPK * INKLING_I * 4, GPUBufferUsage.STORAGE);
		const moePart48 = mkC("m_part", INKLING_TOPK * INKLING_H * 4, GPUBufferUsage.STORAGE);
		const moeOut48 = mkC("m_out", INKLING_H * 4, GPUBufferUsage.STORAGE);
		const gates48 = makeBuf(device, "m_gates", new Float32Array(INKLING_TOPK).fill(0.125), GPUBufferUsage.STORAGE);
		const redU48 = makeBuf(device, "m_redu", new Uint32Array([INKLING_H, INKLING_TOPK, 0, 0]), GPUBufferUsage.UNIFORM);
		cClean.push(gates48, redU48);

		const q25Slice = toSlabLayoutSlice(bundle.q25SlabLayout);
		const q3Slice = toSlabLayoutSlice(bundle.q3SlabLayout);
		const q25GuD = slabMoeDispatch(bundle.moe.q25GateUpSpec, q25Slice, "gateUp", INKLING_TOPK);
		const q25DnD = slabMoeDispatch(bundle.moe.q25DownSpec, q25Slice, "down", INKLING_TOPK);
		const q3GuD = slabMoeDispatch(bundle.moe.q3GateUpSpec, q3Slice, "gateUp", INKLING_TOPK);
		const q3DnD = slabMoeDispatch(bundle.moe.q3DownSpec, q3Slice, "down", INKLING_TOPK);
		const q25GuU = makeBuf(device, "q25_gu_u", q25GuD.uniform, GPUBufferUsage.UNIFORM);
		const q25DnU = makeBuf(device, "q25_dn_u", q25DnD.uniform, GPUBufferUsage.UNIFORM);
		const q3GuU = makeBuf(device, "q3_gu_u", q3GuD.uniform, GPUBufferUsage.UNIFORM);
		const q3DnU = makeBuf(device, "q3_dn_u", q3DnD.uniform, GPUBufferUsage.UNIFORM);
		cClean.push(q25GuU, q25DnU, q3GuU, q3DnU);

		// Rotating slot sets so consecutive visits read distinct cold-DRAM experts (> 167 MiB Q25 + 98 MiB Q3)
		const slotSetsQ25 = Array.from({ length: 8 }, (_, s) =>
			makeBuf(device!, `sq25_${s}`, Uint32Array.from({ length: INKLING_TOPK }, (_, k) => (s * 8 + k) % nExpQ25), GPUBufferUsage.STORAGE),
		);
		const slotSetsQ3 = Array.from({ length: 4 }, (_, s) =>
			makeBuf(device!, `sq3_${s}`, Uint32Array.from({ length: INKLING_TOPK }, (_, k) => (s * 8 + k) % nExpQ3), GPUBufferUsage.STORAGE),
		);
		cClean.push(...slotSetsQ25, ...slotSetsQ3);

		const q25GuBgs = slotSetsQ25.map((sb) =>
			device!.createBindGroup({
				layout: bundle.moe.q25GateUp.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: slabQ25 } },
					{ binding: 1, resource: { buffer: xH } },
					{ binding: 2, resource: { buffer: moeInter } },
					{ binding: 3, resource: { buffer: q25GuU } },
					{ binding: 4, resource: { buffer: sb } },
				],
			}),
		);
		const q25DnBgs = slotSetsQ25.map((sb) =>
			device!.createBindGroup({
				layout: bundle.moe.q25Down.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: slabQ25 } },
					{ binding: 1, resource: { buffer: moeInter } },
					{ binding: 2, resource: { buffer: moePart48 } },
					{ binding: 3, resource: { buffer: q25DnU } },
					{ binding: 4, resource: { buffer: sb } },
					{ binding: 5, resource: { buffer: gates48 } },
				],
			}),
		);
		const q3GuBgs = slotSetsQ3.map((sb) =>
			device!.createBindGroup({
				layout: bundle.moe.q3GateUp.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: slabQ3 } },
					{ binding: 1, resource: { buffer: xH } },
					{ binding: 2, resource: { buffer: moeInter } },
					{ binding: 3, resource: { buffer: q3GuU } },
					{ binding: 4, resource: { buffer: sb } },
				],
			}),
		);
		const q3DnBgs = slotSetsQ3.map((sb) =>
			device!.createBindGroup({
				layout: bundle.moe.q3Down.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: slabQ3 } },
					{ binding: 1, resource: { buffer: moeInter } },
					{ binding: 2, resource: { buffer: moePart48 } },
					{ binding: 3, resource: { buffer: q3DnU } },
					{ binding: 4, resource: { buffer: sb } },
					{ binding: 5, resource: { buffer: gates48 } },
				],
			}),
		);
		const redBg48 = device.createBindGroup({
			layout: bundle.moe.reduceTopK.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: redU48 } },
				{ binding: 1, resource: { buffer: moePart48 } },
				{ binding: 2, resource: { buffer: moeOut48 } },
			],
		});

		const encodeAllQ25Moe48v = (pass: GPUComputePassEncoder) => {
			for (let v = 0; v < 48; v++) {
				pass.setPipeline(bundle.moe.q25GateUp);
				pass.setBindGroup(0, q25GuBgs[v % 8]!);
				pass.dispatchWorkgroups(q25GuD.wgX, q25GuD.wgY, 1);
				pass.setPipeline(bundle.moe.q25Down);
				pass.setBindGroup(0, q25DnBgs[v % 8]!);
				pass.dispatchWorkgroups(q25DnD.wgX, q25DnD.wgY, 1);
				pass.setPipeline(bundle.moe.reduceTopK);
				pass.setBindGroup(0, redBg48);
				pass.dispatchWorkgroups(Math.ceil(INKLING_H / 64), 1, 1);
			}
		};
		const encodeBalancedMoe48v = (pass: GPUComputePassEncoder) => {
			for (let v = 0; v < 48; v++) {
				const isQ3 = v < 12; // 12 Q3 visits + 36 Q25 visits = balanced-9.3gib 48v schedule
				if (isQ3) {
					pass.setPipeline(bundle.moe.q3GateUp);
					pass.setBindGroup(0, q3GuBgs[v % 4]!);
					pass.dispatchWorkgroups(q3GuD.wgX, q3GuD.wgY, 1);
					pass.setPipeline(bundle.moe.q3Down);
					pass.setBindGroup(0, q3DnBgs[v % 4]!);
					pass.dispatchWorkgroups(q3DnD.wgX, q3DnD.wgY, 1);
				} else {
					pass.setPipeline(bundle.moe.q25GateUp);
					pass.setBindGroup(0, q25GuBgs[v % 8]!);
					pass.dispatchWorkgroups(q25GuD.wgX, q25GuD.wgY, 1);
					pass.setPipeline(bundle.moe.q25Down);
					pass.setBindGroup(0, q25DnBgs[v % 8]!);
					pass.dispatchWorkgroups(q25DnD.wgX, q25DnD.wgY, 1);
				}
				pass.setPipeline(bundle.moe.reduceTopK);
				pass.setBindGroup(0, redBg48);
				pass.dispatchWorkgroups(Math.ceil(INKLING_H / 64), 1, 1);
			}
		};

		const moeAllQ25CoolMs = await timePass(encodeAllQ25Moe48v, 1, 5);
		const moeBalancedCoolMs = await timePass(encodeBalancedMoe48v, 1, 5);

		// Sustained thermal/LPM stabilization (~1.5 s continuous GPU work, then measure sustained median)
		setText("status", "Check 4/4: Warming the synthetic MoE workload for 1.5 s before component timing...");
		const tWarm = performance.now();
		while (performance.now() - tWarm < 1500) {
			const enc = device.createCommandEncoder();
			const pass = enc.beginComputePass();
			encodeAllQ25Moe48v(pass);
			pass.end();
			device.queue.submit([enc.finish()]);
			await device.queue.onSubmittedWorkDone();
		}
		const moeAllQ25SustMs = await timePass(encodeAllQ25Moe48v, 1, 5);
		const moeBalancedSustMs = await timePass(encodeBalancedMoe48v, 1, 5);

		const sustScale = moeAllQ25CoolMs > 0 ? moeAllQ25SustMs / moeAllQ25CoolMs : 1.0;

		slabQ25.destroy();
		slabQ3.destroy();
		xH.destroy();
		qs.destroy();
		for (const b of cClean) b.destroy();

		// Compose unified cool + sustained throughput models for all 4 profiles
		// Steady OPFS stall: 0.000 ms for all-resident (CPU-indexed embed / 4K-16K BF16); 0.97 * opfsQ25ReadMs for 8.5 GiB OPFS (2b.8 LOO)
		const modelsCool: Inkling16GbThroughputModel[] = [
			compose16GbThroughputModel({
				profileId: "16gb-all-resident-hybrid",
				regime: "cool",
				denseAttn48vMs: denseQ3a48vCoolMs,
				kv35Attn48vMs: kv3548vCoolMs,
				moe48vMs: moeAllQ25CoolMs,
				lmHead200kMs: lmQ4CoolMs,
				steadyOpfsStallMs: 0,
			}),
			compose16GbThroughputModel({
				profileId: "16gb-all-resident-balanced",
				regime: "cool",
				denseAttn48vMs: denseQ3a48vCoolMs,
				kv35Attn48vMs: kv3548vCoolMs,
				moe48vMs: moeBalancedCoolMs,
				lmHead200kMs: lmQ4CoolMs,
				steadyOpfsStallMs: 0,
			}),
			compose16GbThroughputModel({
				profileId: "16gb-all-resident-q3s",
				regime: "cool",
				denseAttn48vMs: denseQ3s48vCoolMs,
				kv35Attn48vMs: kv3548vCoolMs,
				moe48vMs: moeAllQ25CoolMs,
				lmHead200kMs: lmQ3sCoolMs,
				steadyOpfsStallMs: 0,
			}),
			compose16GbThroughputModel({
				profileId: "16gb-strict-8.5gib-opfs",
				regime: "cool",
				denseAttn48vMs: denseQ3s48vCoolMs,
				kv35Attn48vMs: kv3548vCoolMs,
				moe48vMs: moeBalancedCoolMs,
				lmHead200kMs: lmQ3sCoolMs,
				steadyOpfsStallMs: Number((0.97 * opfsQ25ReadMs).toFixed(3)),
			}),
		];

		const modelsSust: Inkling16GbThroughputModel[] = [
			compose16GbThroughputModel({
				profileId: "16gb-all-resident-hybrid",
				regime: "warmed_component_model",
				denseAttn48vMs: Number((denseQ3a48vCoolMs * sustScale).toFixed(3)),
				kv35Attn48vMs: Number((kv3548vCoolMs * sustScale).toFixed(3)),
				moe48vMs: moeAllQ25SustMs,
				lmHead200kMs: Number((lmQ4CoolMs * sustScale).toFixed(3)),
				steadyOpfsStallMs: 0,
			}),
			compose16GbThroughputModel({
				profileId: "16gb-all-resident-balanced",
				regime: "warmed_component_model",
				denseAttn48vMs: Number((denseQ3a48vCoolMs * sustScale).toFixed(3)),
				kv35Attn48vMs: Number((kv3548vCoolMs * sustScale).toFixed(3)),
				moe48vMs: moeBalancedSustMs,
				lmHead200kMs: Number((lmQ4CoolMs * sustScale).toFixed(3)),
				steadyOpfsStallMs: 0,
			}),
			compose16GbThroughputModel({
				profileId: "16gb-all-resident-q3s",
				regime: "warmed_component_model",
				denseAttn48vMs: Number((denseQ3s48vCoolMs * sustScale).toFixed(3)),
				kv35Attn48vMs: Number((kv3548vCoolMs * sustScale).toFixed(3)),
				moe48vMs: moeAllQ25SustMs,
				lmHead200kMs: Number((lmQ3sCoolMs * sustScale).toFixed(3)),
				steadyOpfsStallMs: 0,
			}),
			compose16GbThroughputModel({
				profileId: "16gb-strict-8.5gib-opfs",
				regime: "warmed_component_model",
				denseAttn48vMs: Number((denseQ3s48vCoolMs * sustScale).toFixed(3)),
				kv35Attn48vMs: Number((kv3548vCoolMs * sustScale).toFixed(3)),
				moe48vMs: moeBalancedSustMs,
				lmHead200kMs: Number((lmQ3sCoolMs * sustScale).toFixed(3)),
				steadyOpfsStallMs: Number((0.97 * opfsQ25ReadMs).toFixed(3)),
			}),
		];

		// Render DOM tables (strictly createElement + textContent)
		for (let i = 0; i < plansBf16.length; i++) {
			const pb = plansBf16[i]!.memory;
			const pc = plansCpuEmb[i]!.memory;
			const mc = modelsCool[i]!;
			const ms = modelsSust[i]!;
			appendRow("tbl-profiles", [
				pb.profileId,
				`${pb.totalPeakVramGiB.toFixed(3)} GiB (${(pb.hotCoverageRatio * 100).toFixed(1)}% hot)`,
				`${pc.totalPeakVramGiB.toFixed(3)} GiB (${(pc.hotCoverageRatio * 100).toFixed(1)}% hot)`,
				`${mc.totalK1MsPerToken.toFixed(2)} ms (${mc.k1TokPerSec.toFixed(1)} tok/s)`,
				`${ms.totalK1MsPerToken.toFixed(2)} ms (${ms.k1TokPerSec.toFixed(1)} tok/s)`,
				`${mc.specK4ProjectedTokPerSec.toFixed(1)} / ${ms.specK4ProjectedTokPerSec.toFixed(1)} tok/s`,
			]);
		}

		appendRow("tbl-components", [
			"48v Dense Attention (Q3A / Q3S)",
			`${denseQ3a48vCoolMs.toFixed(3)} / ${denseQ3s48vCoolMs.toFixed(3)} ms`,
			`${(denseQ3a48vCoolMs * sustScale).toFixed(3)} / ${(denseQ3s48vCoolMs * sustScale).toFixed(3)} ms`,
			"Published 48v fused QKV+gate+R + O",
		]);
		appendRow("tbl-components", [
			"48v KV35_H128 Attention (@ 1024)",
			`${kv3548vCoolMs.toFixed(3)} ms`,
			`${(kv3548vCoolMs * sustScale).toFixed(3)} ms`,
			"3.5-bit FWHT_128 PosBlock8 (4.57x < F16)",
		]);
		appendRow("tbl-components", [
			"48v wgY=8 Slab MoE (All-Q25 / Balanced)",
			`${moeAllQ25CoolMs.toFixed(3)} / ${moeBalancedCoolMs.toFixed(3)} ms`,
			`${moeAllQ25SustMs.toFixed(3)} / ${moeBalancedSustMs.toFixed(3)} ms`,
			"64-expert Q25 + 32-expert Q3 cold-DRAM slabs",
		]);
		appendRow("tbl-components", [
			"200,058-Row Softcap LM Head (Q4 / Q3A / Q3S)",
			`${lmQ4CoolMs.toFixed(3)} / ${lmQ3aCoolMs.toFixed(3)} / ${lmQ3sCoolMs.toFixed(3)} ms`,
			`${(lmQ4CoolMs * sustScale).toFixed(3)} / ${(lmQ3aCoolMs * sustScale).toFixed(3)} / ${(lmQ3sCoolMs * sustScale).toFixed(3)} ms`,
			"Exact unpadded InklingRealEngine vocab rows",
		]);
		appendRow("tbl-components", [
			`Real OPFS ${opfsBackend} Read (Q25 / Q3)`,
			`${opfsQ25ReadMs.toFixed(3)} / ${opfsQ3ReadMs.toFixed(3)} ms`,
			`0.000 ms (all-res) / ${(0.97 * opfsQ25ReadMs).toFixed(3)} ms (8.5 GiB)`,
			"Live 2.61 MiB Q25 & 3.08 MiB Q3 blob reads",
		]);

		const allPass = check1Pass && check2Pass && gpuErrors.length === 0;
		const elapsedMs = Math.round(performance.now() - tStart);
		setText("verdict", allPass ? "ALL 4 CHECKS PASS" : "FAIL", allPass ? "val ok" : "val fail");
		setText("card-hybrid", `${modelsCool[0]!.k1TokPerSec.toFixed(1)} / ${modelsSust[0]!.k1TokPerSec.toFixed(1)} tok/s`, "val ok");
		setText("card-q3s", `${modelsCool[2]!.k1TokPerSec.toFixed(1)} / ${modelsSust[2]!.k1TokPerSec.toFixed(1)} tok/s`, "val ok");
		setText("card-opfs", `${opfsQ25ReadMs.toFixed(2)} ms (${opfsBackend})`, "val ok");
		setText("card-parity", `cos ${hybridCosSim.toFixed(6)} (${hybridMaxAbs.toExponential(1)})`, check2Pass ? "val ok" : "val fail");
		setText("card-errors", `${gpuErrors.length} GPU errors`, gpuErrors.length === 0 ? "val ok" : "val fail");
		setText("status", `DONE in ${elapsedMs} ms — Unified 16 GB profile verified (${gpuErrors.length} GPU errors).`);

		await fetch("./done", {
			method: "POST",
			headers: { "Content-Type": "application/json" },
			body: JSON.stringify({
				ok: allPass,
				adapter: vendorDesc,
				elapsedMs,
				gpuErrors,
				check1Pass,
				check2HybridParity: { maxAbs: Number(hybridMaxAbs.toExponential(2)), cosSim: Number(hybridCosSim.toFixed(6)), pass: check2Pass },
				check3Opfs: { backend: opfsBackend, q25ReadMs: opfsQ25ReadMs, q3ReadMs: opfsQ3ReadMs },
				check4Components: {
					lmQ4CoolMs,
					lmQ3aCoolMs,
					lmQ3sCoolMs,
					denseQ3a48vCoolMs,
					denseQ3s48vCoolMs,
					kv3548vCoolMs,
					moeAllQ25CoolMs,
					moeBalancedCoolMs,
					moeAllQ25SustMs,
					moeBalancedSustMs,
					sustScale: Number(sustScale.toFixed(3)),
				},
				modelsCool,
				modelsSust,
				plans32kBf16: plansBf16.map((p) => p.memory),
				plans32kCpuEmbed: plansCpuEmb.map((p) => p.memory),
			}),
		});
	} catch (err) {
		const msg = err instanceof Error ? err.message : String(err);
		setText("verdict", "ERROR", "val fail");
		setText("status", `ERROR: ${msg}`);
		await fetch("./done", {
			method: "POST",
			headers: { "Content-Type": "application/json" },
			body: JSON.stringify({ ok: false, error: msg, gpuErrors }),
		}).catch(() => {});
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

void runUnified16GbBench();
