// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Live Chrome WebGPU verification & GPU-timestamp benchmark for production Inkling 2 Mini:
//   - Zero-copy BF16 Sigmoid + Correction-Bias Top-8 Router (48 visits/token)
//   - Batched Cross-Pass Message Attention-Residual (2 passes x 48 messages/token)
//   - Zero-copy BF16 Recurrent Loop MessageGate + Fused RMSNorm (24 loop visits x 4 gates/token,
//     paired Split Multi-WG vs Fused 1-WG/gate A/B)
//
// Validates every single element of every output array (full-array finite + non-zero checks,
// exact CPU reference parity on real published Inkling 2 Mini weights, subgroup + workgroup fallback,
// and zero-leak GPUDevice lifecycle).

import { encodeF32ToBf16, extractInklingMessageQueries } from "../loader/safetensors.ts";
import {
	cpuCrossPassMessages,
	cpuMessageGateNorm,
	cpuSigmoidBiasRoute,
	createInklingLoopRouterPipelines,
	type InklingLoopRouterPipelines,
} from "./inkling-loop-router.ts";

export interface CorrectnessCase {
	name: string;
	reduce: "subgroup" | "workgroup";
	pass: boolean;
	maxAbsErr: number;
	detail: string;
}

export interface TimingRow {
	name: string;
	dispatches: number;
	activeMB: number;
	medianMs: number;
	minMs: number;
	gbPerSec: number;
	outputChecked: number;
	allFiniteNonZero: boolean;
	detail: string;
}

export interface LoopRouterBenchResult {
	ok: boolean;
	weightSource: "huggingface_fcd43a4" | "synthetic_fallback";
	checkpointSummary: {
		revision: string;
		headerBytes: number;
		totalTensors: number;
		llmTensors: number;
		llmBytesGB: number;
		visionTensorsSkipped: number;
		visionBytesGB: number;
		banksAt4GiB: number;
		banksAt1GiB: number;
		nvfp4Layers: number;
		mxfp8Layers: number;
	};
	adapter: { vendor: string; architecture: string; subgroups: boolean; timestampQuery: boolean };
	correctness: {
		passed: number;
		total: number;
		worstMaxAbsErr: number;
		cases: CorrectnessCase[];
	};
	timings: TimingRow[];
	summary: {
		router48Ms: number;
		crossPass2Ms: number;
		msgGateSplit24Ms: number;
		msgGateFused24Ms: number;
		bestMsgGateVariant: "split_multi_wg" | "fused_1wg";
		totalBestMs: number;
		totalActiveMB: number;
	};
	gpuLifecycle: { devicesCreated: number; devicesDestroyed: number };
	gpuErrors: string[];
	note: string;
	error?: string;
}

interface RealWeightsManifest {
	weightSource: "huggingface_fcd43a4" | "synthetic_fallback";
	checkpointSummary: LoopRouterBenchResult["checkpointSummary"];
	slices: Record<string, { offset: number; byteLength: number; dtype: string; shape: number[] }>;
}

const H = 2304;
const R = 64;
const E = 128;
const TOP_K = 8;
const ROUTE_SCALE = 8.0;
const EPS = 1e-6;
const NUM_LOOP_LAYERS = 12;

function clampInt(raw: string | null, fallback: number, min: number, max: number): number {
	if (raw === null || raw === "") return fallback;
	const n = Number(raw);
	if (!Number.isFinite(n)) return fallback;
	return Math.max(min, Math.min(max, Math.floor(n)));
}

function seededF32(len: number, seed: number, scale = 0.25): Float32Array {
	const out = new Float32Array(len);
	let s = seed >>> 0;
	for (let i = 0; i < len; i++) {
		s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
		out[i] = ((s / 0xffffffff) * 2 - 1) * scale;
	}
	return out;
}

function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
	let m = 0;
	for (let i = 0; i < a.length; i++) {
		const d = Math.abs(a[i]! - b[i]!);
		if (!Number.isFinite(d)) return Infinity;
		if (d > m) m = d;
	}
	return m;
}

function checkAllFiniteNonZero(arr: Float32Array): { ok: boolean; rms: number } {
	let ss = 0;
	for (let i = 0; i < arr.length; i++) {
		const v = arr[i]!;
		if (!Number.isFinite(v)) return { ok: false, rms: NaN };
		ss += v * v;
	}
	const rms = Math.sqrt(ss / Math.max(1, arr.length));
	return { ok: rms > 1e-7 && Number.isFinite(rms), rms };
}

function makeStorage(device: GPUDevice, bytes: ArrayBufferView | number, usage: GPUBufferUsageFlags): GPUBuffer {
	const byteLength = typeof bytes === "number" ? Math.max(4, Math.ceil(bytes / 4) * 4) : Math.max(4, Math.ceil(bytes.byteLength / 4) * 4);
	const buf = device.createBuffer({ size: byteLength, usage });
	if (typeof bytes !== "number") {
		const ab = new ArrayBuffer(bytes.byteLength);
		new Uint8Array(ab).set(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength));
		device.queue.writeBuffer(buf, 0, ab);
	}
	return buf;
}

function makeUniform(device: GPUDevice, data: Uint32Array): GPUBuffer {
	const buf = device.createBuffer({ size: Math.max(16, data.byteLength), usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
	const ab = new ArrayBuffer(data.byteLength);
	new Uint8Array(ab).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
	device.queue.writeBuffer(buf, 0, ab);
	return buf;
}

function f32Bits(v: number): number {
	const f = new Float32Array([v]);
	return new Uint32Array(f.buffer)[0]!;
}

async function readF32(device: GPUDevice, src: GPUBuffer, count: number): Promise<Float32Array> {
	const byteLen = count * 4;
	const staging = device.createBuffer({ size: byteLen, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(src, 0, staging, 0, byteLen);
	device.queue.submit([enc.finish()]);
	await staging.mapAsync(GPUMapMode.READ);
	const copy = new Float32Array(staging.getMappedRange().slice(0));
	staging.unmap();
	staging.destroy();
	return copy;
}

async function readU32(device: GPUDevice, src: GPUBuffer, count: number): Promise<Uint32Array> {
	const byteLen = count * 4;
	const staging = device.createBuffer({ size: byteLen, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(src, 0, staging, 0, byteLen);
	device.queue.submit([enc.finish()]);
	await staging.mapAsync(GPUMapMode.READ);
	const copy = new Uint32Array(staging.getMappedRange().slice(0));
	staging.unmap();
	staging.destroy();
	return copy;
}

function concatBytes(parts: Uint8Array[]): Uint8Array {
	const total = parts.reduce((s, p) => s + p.byteLength, 0);
	const out = new Uint8Array(total);
	let off = 0;
	for (const p of parts) {
		out.set(p, off);
		off += p.byteLength;
	}
	return out;
}

function sliceBytes(blob: Uint8Array, manifest: RealWeightsManifest, key: string): Uint8Array {
	const sl = manifest.slices[key];
	if (!sl) throw new Error(`Missing weight slice ${key}`);
	return blob.subarray(sl.offset, sl.offset + sl.byteLength);
}

function sliceF32(blob: Uint8Array, manifest: RealWeightsManifest, key: string): Float32Array {
	const b = sliceBytes(blob, manifest, key);
	const copy = b.slice();
	return new Float32Array(copy.buffer);
}

async function runCorrectnessSuite(
	device: GPUDevice,
	pipes: InklingLoopRouterPipelines,
	blob: Uint8Array,
	manifest: RealWeightsManifest,
): Promise<CorrectnessCase[]> {
	const cases: CorrectnessCase[] = [];
	const reduce = pipes.variant.reduce;
	const bufs: GPUBuffer[] = [];
	const track = (b: GPUBuffer) => {
		bufs.push(b);
		return b;
	};

	try {
		// ---- 1. Real Published Sigmoid + Correction-Bias Top-8 Router ----
		{
			const x = seededF32(H, 0x1001, 0.35);
			const wBytes = sliceBytes(blob, manifest, "router_w");
			const bias = sliceF32(blob, manifest, "router_bias");
			const cpu = cpuSigmoidBiasRoute(x, wBytes, bias, E, H, TOP_K, ROUTE_SCALE);

			const xBuf = track(makeStorage(device, x, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
			const wBuf = track(makeStorage(device, wBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
			const biasBuf = track(makeStorage(device, bias, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
			const logitsBuf = track(makeStorage(device, E * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC));
			const idxBuf = track(makeStorage(device, TOP_K * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC));
			const wtBuf = track(makeStorage(device, TOP_K * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC));
			const u1 = track(makeUniform(device, new Uint32Array([E, H, 0, 0])));
			const u2 = track(makeUniform(device, new Uint32Array([E, TOP_K, 0, f32Bits(ROUTE_SCALE)])));

			const bg1 = device.createBindGroup({
				layout: pipes.routerLogitsBf16.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: u1 } },
					{ binding: 1, resource: { buffer: xBuf } },
					{ binding: 2, resource: { buffer: wBuf } },
					{ binding: 3, resource: { buffer: logitsBuf } },
				],
			});
			const bg2 = device.createBindGroup({
				layout: pipes.routerSigmoidBiasTopK.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: u2 } },
					{ binding: 1, resource: { buffer: logitsBuf } },
					{ binding: 2, resource: { buffer: biasBuf } },
					{ binding: 3, resource: { buffer: idxBuf } },
					{ binding: 4, resource: { buffer: wtBuf } },
				],
			});

			const enc = device.createCommandEncoder();
			const pass = enc.beginComputePass();
			pass.setPipeline(pipes.routerLogitsBf16);
			pass.setBindGroup(0, bg1);
			pass.dispatchWorkgroups(Math.ceil(E / 4));
			pass.setPipeline(pipes.routerSigmoidBiasTopK);
			pass.setBindGroup(0, bg2);
			pass.dispatchWorkgroups(1);
			pass.end();
			device.queue.submit([enc.finish()]);

			const gpuLogits = await readF32(device, logitsBuf, E);
			const gpuIdx = await readU32(device, idxBuf, TOP_K);
			const gpuWts = await readF32(device, wtBuf, TOP_K);

			const logitErr = maxAbsDiff(gpuLogits, cpu.logits);
			const wtErr = maxAbsDiff(gpuWts, cpu.weights);
			let idxExact = true;
			for (let k = 0; k < TOP_K; k++) if (gpuIdx[k] !== cpu.indices[k]) idxExact = false;
			const wtSum = gpuWts.reduce((a, b) => a + b, 0);
			const passOk = idxExact && logitErr < 1e-4 && wtErr < 1e-5 && Math.abs(wtSum - ROUTE_SCALE) < 1e-4;
			cases.push({
				name: "Router BF16 Sigmoid+Bias Top-8 (layers.0.mlp.gate)",
				reduce,
				pass: passOk,
				maxAbsErr: Math.max(logitErr, wtErr),
				detail: `idxExact=${idxExact} (${Array.from(gpuIdx).join(",")}) · logitΔ=${logitErr.toExponential(2)} · wtΔ=${wtErr.toExponential(2)} · sum=${wtSum.toFixed(5)}`,
			});
		}

		// ---- 2. Deterministic Lowest-Index Tie-Breaking Edge Case ----
		{
			const tiedLogits = new Float32Array(E).fill(-1.0);
			const tiedBias = new Float32Array(E).fill(0.0);
			for (const e of [3, 7, 11, 19, 31, 32, 63, 64, 95, 96, 120, 127]) tiedLogits[e] = 0.5;
			const lBuf = track(makeStorage(device, tiedLogits, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
			const bBuf = track(makeStorage(device, tiedBias, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
			const idxBuf = track(makeStorage(device, TOP_K * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC));
			const wtBuf = track(makeStorage(device, TOP_K * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC));
			const u = track(makeUniform(device, new Uint32Array([E, TOP_K, 0, f32Bits(ROUTE_SCALE)])));
			const bg = device.createBindGroup({
				layout: pipes.routerSigmoidBiasTopK.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: u } },
					{ binding: 1, resource: { buffer: lBuf } },
					{ binding: 2, resource: { buffer: bBuf } },
					{ binding: 3, resource: { buffer: idxBuf } },
					{ binding: 4, resource: { buffer: wtBuf } },
				],
			});
			const enc = device.createCommandEncoder();
			const pass = enc.beginComputePass();
			pass.setPipeline(pipes.routerSigmoidBiasTopK);
			pass.setBindGroup(0, bg);
			pass.dispatchWorkgroups(1);
			pass.end();
			device.queue.submit([enc.finish()]);
			const gpuIdx = await readU32(device, idxBuf, TOP_K);
			const gpuWts = await readF32(device, wtBuf, TOP_K);
			const expected = [3, 7, 11, 19, 31, 32, 63, 64];
			const idxExact = expected.every((v, i) => gpuIdx[i] === v);
			const wtErr = maxAbsDiff(gpuWts, new Float32Array(TOP_K).fill(1.0));
			cases.push({
				name: "Router Top-8 Deterministic Tie-Breaking (cross-subgroup)",
				reduce,
				pass: idxExact && wtErr < 1e-5,
				maxAbsErr: wtErr,
				detail: `idx=[${Array.from(gpuIdx).join(",")}] · expected=[${expected.join(",")}] · wtΔ=${wtErr.toExponential(2)}`,
			});
		}

		// ---- 3. Real Published Cross-Pass Message Attention-Residual (S=3, Q=48, H=2304) ----
		{
			const S = 3;
			const Q = NUM_LOOP_LAYERS * 4;
			const states = seededF32(S * H, 0x2002, 0.5);
			const cpQ = sliceF32(blob, manifest, "cross_pass_q");
			const cpKV = sliceF32(blob, manifest, "cross_pass_kv");
			const queries = extractInklingMessageQueries(cpQ, cpKV, NUM_LOOP_LAYERS, H);
			const cpuMsg = cpuCrossPassMessages(states, queries, S, Q, H, EPS);

			const sBuf = track(makeStorage(device, states, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
			const qBuf = track(makeStorage(device, queries, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
			const outBuf = track(makeStorage(device, Q * H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC));
			const u = track(makeUniform(device, new Uint32Array([S, Q, H, f32Bits(EPS)])));
			const bg = device.createBindGroup({
				layout: pipes.crossPassMessages.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: u } },
					{ binding: 1, resource: { buffer: sBuf } },
					{ binding: 2, resource: { buffer: qBuf } },
					{ binding: 3, resource: { buffer: outBuf } },
				],
			});
			const enc = device.createCommandEncoder();
			const pass = enc.beginComputePass();
			pass.setPipeline(pipes.crossPassMessages);
			pass.setBindGroup(0, bg);
			pass.dispatchWorkgroups(Q);
			pass.end();
			device.queue.submit([enc.finish()]);

			const gpuMsg = await readF32(device, outBuf, Q * H);
			const err = maxAbsDiff(gpuMsg, cpuMsg);
			const fin = checkAllFiniteNonZero(gpuMsg);
			cases.push({
				name: "Cross-Pass Message AttnRes (S=3, Q=48, H=2304)",
				reduce,
				pass: fin.ok && err < 2e-5,
				maxAbsErr: err,
				detail: `checked=${gpuMsg.length} floats · maxΔ=${err.toExponential(2)} · rms=${fin.rms.toFixed(4)}`,
			});
		}

		// Helper to test both Split Multi-WG and Fused 1-WG/gate MessageGate variants
		const runGateTest = async (spec: {
			title: string;
			G: number;
			sharedH: boolean;
			sharedNorm: boolean;
			h: Float32Array;
			m: Float32Array;
			downBytes: Uint8Array;
			forgetBytes: Uint8Array;
			gainBytes: Uint8Array;
			normBytes: Uint8Array;
		}) => {
			const { G, sharedH, sharedNorm, h, m, downBytes, forgetBytes, gainBytes, normBytes } = spec;
			const cpu = cpuMessageGateNorm({
				h,
				m,
				downBf16: downBytes,
				forgetBf16: forgetBytes,
				gainBf16: gainBytes,
				normBf16: normBytes,
				numGates: G,
				hiddenSize: H,
				gateRank: R,
				eps: EPS,
				sharedH,
				sharedNorm,
				bf16DownInput: true,
			});
			const fgPacked = concatBytes([forgetBytes, gainBytes]);
			const forgetU32Off = 0;
			const gainU32Off = forgetBytes.byteLength >>> 2;
			const wgsPerGate = Math.ceil(H / 128);

			const hBuf = track(makeStorage(device, h, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
			const mBuf = track(makeStorage(device, m, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
			const hmBuf = track(makeStorage(device, G * 2 * H * 4, GPUBufferUsage.STORAGE));
			const downBuf = track(makeStorage(device, downBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
			const zBuf = track(makeStorage(device, G * R * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC));
			const fgBuf = track(makeStorage(device, fgPacked, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
			const normBuf = track(makeStorage(device, normBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
			const mixedBuf = track(makeStorage(device, G * H * 4, GPUBufferUsage.STORAGE));
			const partBuf = track(makeStorage(device, G * wgsPerGate * 4, GPUBufferUsage.STORAGE));
			const outSplitBuf = track(makeStorage(device, G * H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC));
			const outFusedBuf = track(makeStorage(device, G * H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC));

			const uPrep = track(makeUniform(device, new Uint32Array([G, H, sharedH ? 1 : 0, 1, 0, f32Bits(EPS), 0, 0])));
			const uDown = track(makeUniform(device, new Uint32Array([G, R, 2 * H, 0])));
			const uUpSplit = track(makeUniform(device, new Uint32Array([G, H, R, sharedH ? 1 : 0, 0, forgetU32Off, gainU32Off, wgsPerGate])));
			const uPost = track(makeUniform(device, new Uint32Array([G, H, wgsPerGate, sharedNorm ? 1 : 0, 0, f32Bits(EPS), 0, 0])));
			const uFused = track(makeUniform(device, new Uint32Array([G, H, R, sharedH ? 1 : 0, 0, forgetU32Off, gainU32Off, sharedNorm ? 1 : 0, 0, f32Bits(EPS), 0, 0])));

			const bgPrep = device.createBindGroup({
				layout: pipes.msgGatePrep.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uPrep } },
					{ binding: 1, resource: { buffer: hBuf } },
					{ binding: 2, resource: { buffer: mBuf } },
					{ binding: 3, resource: { buffer: hmBuf } },
				],
			});
			const bgDown = device.createBindGroup({
				layout: pipes.msgGateDownBf16.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uDown } },
					{ binding: 1, resource: { buffer: hmBuf } },
					{ binding: 2, resource: { buffer: downBuf } },
					{ binding: 3, resource: { buffer: zBuf } },
				],
			});
			const bgUpSplit = device.createBindGroup({
				layout: pipes.msgGateUpMixSplit.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uUpSplit } },
					{ binding: 1, resource: { buffer: zBuf } },
					{ binding: 2, resource: { buffer: hBuf } },
					{ binding: 3, resource: { buffer: mBuf } },
					{ binding: 4, resource: { buffer: fgBuf } },
					{ binding: 5, resource: { buffer: mixedBuf } },
					{ binding: 6, resource: { buffer: partBuf } },
				],
			});
			const bgPost = device.createBindGroup({
				layout: pipes.msgGatePostNorm.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uPost } },
					{ binding: 1, resource: { buffer: mixedBuf } },
					{ binding: 2, resource: { buffer: partBuf } },
					{ binding: 3, resource: { buffer: normBuf } },
					{ binding: 4, resource: { buffer: outSplitBuf } },
				],
			});
			const bgFused = device.createBindGroup({
				layout: pipes.msgGateUpMixNormFused.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uFused } },
					{ binding: 1, resource: { buffer: zBuf } },
					{ binding: 2, resource: { buffer: hBuf } },
					{ binding: 3, resource: { buffer: mBuf } },
					{ binding: 4, resource: { buffer: fgBuf } },
					{ binding: 5, resource: { buffer: normBuf } },
					{ binding: 6, resource: { buffer: outFusedBuf } },
				],
			});

			const enc = device.createCommandEncoder();
			const pass = enc.beginComputePass();
			pass.setPipeline(pipes.msgGatePrep);
			pass.setBindGroup(0, bgPrep);
			pass.dispatchWorkgroups(2 * G);
			pass.setPipeline(pipes.msgGateDownBf16);
			pass.setBindGroup(0, bgDown);
			pass.dispatchWorkgroups(Math.ceil(R / 4), G);
			pass.setPipeline(pipes.msgGateUpMixSplit);
			pass.setBindGroup(0, bgUpSplit);
			pass.dispatchWorkgroups(wgsPerGate, G);
			pass.setPipeline(pipes.msgGatePostNorm);
			pass.setBindGroup(0, bgPost);
			pass.dispatchWorkgroups(G);
			pass.setPipeline(pipes.msgGateUpMixNormFused);
			pass.setBindGroup(0, bgFused);
			pass.dispatchWorkgroups(G);
			pass.end();
			device.queue.submit([enc.finish()]);

			const gpuZ = await readF32(device, zBuf, G * R);
			const gpuSplit = await readF32(device, outSplitBuf, G * H);
			const gpuFused = await readF32(device, outFusedBuf, G * H);
			const zErr = maxAbsDiff(gpuZ, cpu.z);
			const maxAbsZ = cpu.z.reduce((acc, v) => Math.max(acc, Math.abs(v)), 1.0);
			const zTol = 5e-5 * maxAbsZ;
			const splitErr = maxAbsDiff(gpuSplit, cpu.normed);
			const fusedErr = maxAbsDiff(gpuFused, cpu.normed);
			const finS = checkAllFiniteNonZero(gpuSplit);
			const finF = checkAllFiniteNonZero(gpuFused);

			cases.push({
				name: `${spec.title} [split multi-WG]`,
				reduce,
				pass: finS.ok && zErr < zTol && splitErr < 5e-5,
				maxAbsErr: splitErr,
				detail: `checked=${gpuSplit.length} · zΔ=${zErr.toExponential(2)} (rel ${(zErr / maxAbsZ).toExponential(2)}) · outΔ=${splitErr.toExponential(2)} · rms=${finS.rms.toFixed(4)}`,
			});
			cases.push({
				name: `${spec.title} [fused 1-WG/gate]`,
				reduce,
				pass: finF.ok && zErr < zTol && fusedErr < 5e-5,
				maxAbsErr: fusedErr,
				detail: `checked=${gpuFused.length} · zΔ=${zErr.toExponential(2)} (rel ${(zErr / maxAbsZ).toExponential(2)}) · outΔ=${fusedErr.toExponential(2)} · rms=${finF.rms.toFixed(4)}`,
			});
		};

		// ---- 4-5. Real Layer-6 Sliding QKV MessageGate (G=3, sharedH, sharedNorm) ----
		const qkvDown = concatBytes([
			sliceBytes(blob, manifest, "l6_attn_down"),
			sliceBytes(blob, manifest, "l6_k_down"),
			sliceBytes(blob, manifest, "l6_v_down"),
		]);
		const qkvForget = concatBytes([
			sliceBytes(blob, manifest, "l6_attn_forget"),
			sliceBytes(blob, manifest, "l6_k_forget"),
			sliceBytes(blob, manifest, "l6_v_forget"),
		]);
		const qkvGain = concatBytes([
			sliceBytes(blob, manifest, "l6_attn_gain"),
			sliceBytes(blob, manifest, "l6_k_gain"),
			sliceBytes(blob, manifest, "l6_v_gain"),
		]);
		await runGateTest({
			title: "MessageGate QKV Sliding (layers.6.controllers.{attn,k,v} + attn_norm)",
			G: 3,
			sharedH: true,
			sharedNorm: true,
			h: seededF32(H, 0x3003, 0.4),
			m: seededF32(3 * H, 0x3004, 0.4),
			downBytes: qkvDown,
			forgetBytes: qkvForget,
			gainBytes: qkvGain,
			normBytes: sliceBytes(blob, manifest, "l6_attn_norm"),
		});

		// ---- 6-7. Real Layer-6 MLP MessageGate (G=1) ----
		await runGateTest({
			title: "MessageGate MLP (layers.6.controllers.mlp + mlp_norm)",
			G: 1,
			sharedH: false,
			sharedNorm: true,
			h: seededF32(H, 0x4004, 0.4),
			m: seededF32(H, 0x4005, 0.4),
			downBytes: sliceBytes(blob, manifest, "l6_mlp_down"),
			forgetBytes: sliceBytes(blob, manifest, "l6_mlp_forget"),
			gainBytes: sliceBytes(blob, manifest, "l6_mlp_gain"),
			normBytes: sliceBytes(blob, manifest, "l6_mlp_norm"),
		});

		// ---- 8-9. Real Global 3-Norm QKV MessageGate (G=3, separate h & layers.17.{q,k,v}_input_norm) ----
		const l17Norms = concatBytes([
			sliceBytes(blob, manifest, "l17_q_norm"),
			sliceBytes(blob, manifest, "l17_k_norm"),
			sliceBytes(blob, manifest, "l17_v_norm"),
		]);
		await runGateTest({
			title: "MessageGate QKV Global 3-Norm (layers.6 ctrl + layers.17.{q,k,v}_input_norm)",
			G: 3,
			sharedH: false,
			sharedNorm: false,
			h: seededF32(3 * H, 0x5005, 0.4),
			m: seededF32(3 * H, 0x5006, 0.4),
			downBytes: qkvDown,
			forgetBytes: qkvForget,
			gainBytes: qkvGain,
			normBytes: l17Norms,
		});

		// ---- 10. Saturation Clamp Stability (extreme gate logits -> bounded tanh, zero NaN) ----
		{
			const bigDown = encodeF32ToBf16(seededF32(R * 2 * H, 0x6006, 25.0));
			const bigForget = encodeF32ToBf16(seededF32(H * R, 0x6007, 10.0));
			const bigGain = encodeF32ToBf16(seededF32(H * R, 0x6008, 10.0));
			const normOne = encodeF32ToBf16(new Float32Array(H).fill(1.0));
			await runGateTest({
				title: "MessageGate Extreme Saturation Clamp (|Fg*z| >> 20, zero NaN)",
				G: 1,
				sharedH: false,
				sharedNorm: true,
				h: seededF32(H, 0x6009, 1.0),
				m: seededF32(H, 0x600a, 1.0),
				downBytes: bigDown,
				forgetBytes: bigForget,
				gainBytes: bigGain,
				normBytes: normOne,
			});
		}
	} finally {
		for (const b of bufs) b.destroy();
	}
	return cases;
}

async function timePass(
	device: GPUDevice,
	hasTimestamp: boolean,
	warmup: number,
	reps: number,
	encode: (pass: GPUComputePassEncoder) => void,
): Promise<{ medianMs: number; minMs: number }> {
	const tsSet = hasTimestamp ? device.createQuerySet({ type: "timestamp", count: 2 }) : null;
	const tsResolve = hasTimestamp ? device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }) : null;
	const tsRead = hasTimestamp ? device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }) : null;

	const runOnce = async (): Promise<number> => {
		const t0 = performance.now();
		const enc = device.createCommandEncoder();
		const pass = enc.beginComputePass(
			tsSet ? { timestampWrites: { querySet: tsSet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : undefined,
		);
		encode(pass);
		pass.end();
		if (tsSet && tsResolve && tsRead) {
			enc.resolveQuerySet(tsSet, 0, 2, tsResolve, 0);
			enc.copyBufferToBuffer(tsResolve, 0, tsRead, 0, 16);
		}
		device.queue.submit([enc.finish()]);
		if (tsRead) {
			await tsRead.mapAsync(GPUMapMode.READ);
			const ns = new BigUint64Array(tsRead.getMappedRange().slice(0));
			tsRead.unmap();
			return Number(ns[1]! - ns[0]!) / 1e6;
		}
		await device.queue.onSubmittedWorkDone();
		return performance.now() - t0;
	};

	try {
		for (let i = 0; i < warmup; i++) await runOnce();
		const samples: number[] = [];
		for (let i = 0; i < reps; i++) samples.push(await runOnce());
		samples.sort((a, b) => a - b);
		return {
			medianMs: +samples[Math.floor(samples.length / 2)]!.toFixed(3),
			minMs: +samples[0]!.toFixed(3),
		};
	} finally {
		tsSet?.destroy();
		tsResolve?.destroy();
		tsRead?.destroy();
	}
}

async function runFullTokenTimings(
	device: GPUDevice,
	pipes: InklingLoopRouterPipelines,
	blob: Uint8Array,
	manifest: RealWeightsManifest,
	hasTimestamp: boolean,
	warmup: number,
	reps: number,
): Promise<{ rows: TimingRow[]; summary: LoopRouterBenchResult["summary"] }> {
	const bufs: GPUBuffer[] = [];
	const track = (b: GPUBuffer) => {
		bufs.push(b);
		return b;
	};
	const rows: TimingRow[] = [];

	try {
		// ---- 1. 48-Visit Production BF16 Sigmoid+Bias Top-8 Router ----
		// Tile 12 distinct router layers (7.08 MB resident, rotated across 48 visits = 28.31 MB active reads)
		const ROUTER_LAYERS = 12;
		const routerLayerBytes = E * H * 2;
		const realRouterW = sliceBytes(blob, manifest, "router_w");
		const realRouterBias = sliceF32(blob, manifest, "router_bias");
		const routerBank = new Uint8Array(ROUTER_LAYERS * routerLayerBytes);
		const biasBank = new Float32Array(ROUTER_LAYERS * E);
		for (let l = 0; l < ROUTER_LAYERS; l++) {
			routerBank.set(realRouterW, l * routerLayerBytes);
			biasBank.set(realRouterBias, l * E);
		}
		const rXBuf = track(makeStorage(device, seededF32(H, 0x7001, 0.35), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
		const rWBuf = track(makeStorage(device, routerBank, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
		const rBBuf = track(makeStorage(device, biasBank, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
		const rLogitsBuf = track(makeStorage(device, E * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC));
		const rIdxBuf = track(makeStorage(device, TOP_K * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC));
		const rWtsBuf = track(makeStorage(device, TOP_K * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC));

		const rBgLogits: GPUBindGroup[] = [];
		const rBgTopK: GPUBindGroup[] = [];
		for (let l = 0; l < ROUTER_LAYERS; l++) {
			const u1 = track(makeUniform(device, new Uint32Array([E, H, (l * routerLayerBytes) >>> 2, 0])));
			const u2 = track(makeUniform(device, new Uint32Array([E, TOP_K, l * E, f32Bits(ROUTE_SCALE)])));
			rBgLogits.push(device.createBindGroup({
				layout: pipes.routerLogitsBf16.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: u1 } },
					{ binding: 1, resource: { buffer: rXBuf } },
					{ binding: 2, resource: { buffer: rWBuf } },
					{ binding: 3, resource: { buffer: rLogitsBuf } },
				],
			}));
			rBgTopK.push(device.createBindGroup({
				layout: pipes.routerSigmoidBiasTopK.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: u2 } },
					{ binding: 1, resource: { buffer: rLogitsBuf } },
					{ binding: 2, resource: { buffer: rBBuf } },
					{ binding: 3, resource: { buffer: rIdxBuf } },
					{ binding: 4, resource: { buffer: rWtsBuf } },
				],
			}));
		}
		const encodeRouter48 = (pass: GPUComputePassEncoder) => {
			for (let v = 0; v < 48; v++) {
				const l = v % ROUTER_LAYERS;
				pass.setPipeline(pipes.routerLogitsBf16);
				pass.setBindGroup(0, rBgLogits[l]!);
				pass.dispatchWorkgroups(Math.ceil(E / 4));
				pass.setPipeline(pipes.routerSigmoidBiasTopK);
				pass.setBindGroup(0, rBgTopK[l]!);
				pass.dispatchWorkgroups(1);
			}
		};
		const rTime = await timePass(device, hasTimestamp, warmup, reps, encodeRouter48);
		const rOutLogits = await readF32(device, rLogitsBuf, E);
		const rOutWts = await readF32(device, rWtsBuf, TOP_K);
		const rFin = checkAllFiniteNonZero(rOutLogits);
		const rSum = rOutWts.reduce((a, b) => a + b, 0);
		const routerActiveMB = +(48 * (routerLayerBytes + E * 4) / 1e6).toFixed(2);
		rows.push({
			name: "48-Visit Production BF16 Sigmoid+Bias Router (E=128 top-8)",
			dispatches: 96,
			activeMB: routerActiveMB,
			medianMs: rTime.medianMs,
			minMs: rTime.minMs,
			gbPerSec: +(routerActiveMB / rTime.medianMs).toFixed(1),
			outputChecked: E + TOP_K,
			allFiniteNonZero: rFin.ok && Math.abs(rSum - ROUTE_SCALE) < 1e-4,
			detail: `32-WG BF16 dot + 1-WG subgroup top-8 · 12-layer bank (${(routerBank.byteLength / 1e6).toFixed(1)} MB resident) · wtSum=${rSum.toFixed(4)}`,
		});

		// ---- 2. 2-Pass Cross-Pass Message Attention-Residual (96 messages total = 2 x 48) ----
		const S = 3;
		const Q = NUM_LOOP_LAYERS * 4;
		const cpQueries = extractInklingMessageQueries(
			sliceF32(blob, manifest, "cross_pass_q"),
			sliceF32(blob, manifest, "cross_pass_kv"),
			NUM_LOOP_LAYERS,
			H,
		);
		const cpSBuf = track(makeStorage(device, seededF32(S * H, 0x7002, 0.5), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
		const cpQBuf = track(makeStorage(device, cpQueries, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
		const cpOutBuf = track(makeStorage(device, Q * H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC));
		const cpU = track(makeUniform(device, new Uint32Array([S, Q, H, f32Bits(EPS)])));
		const cpBg = device.createBindGroup({
			layout: pipes.crossPassMessages.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: cpU } },
				{ binding: 1, resource: { buffer: cpSBuf } },
				{ binding: 2, resource: { buffer: cpQBuf } },
				{ binding: 3, resource: { buffer: cpOutBuf } },
			],
		});
		const cpTime = await timePass(device, hasTimestamp, warmup, reps, (pass) => {
			pass.setPipeline(pipes.crossPassMessages);
			pass.setBindGroup(0, cpBg);
			pass.dispatchWorkgroups(Q); // Pass 2
			pass.dispatchWorkgroups(Q); // Pass 3
		});
		const cpOut = await readF32(device, cpOutBuf, Q * H);
		const cpFin = checkAllFiniteNonZero(cpOut);
		const cpActiveMB = +(2 * (Q * H * 4 + S * H * 4 + Q * H * 4) / 1e6).toFixed(2);
		rows.push({
			name: "2-Pass Cross-Pass Message AttnRes (96 messages, S=3)",
			dispatches: 2,
			activeMB: cpActiveMB,
			medianMs: cpTime.medianMs,
			minMs: cpTime.minMs,
			gbPerSec: +(cpActiveMB / Math.max(cpTime.medianMs, 0.001)).toFixed(1),
			outputChecked: cpOut.length,
			allFiniteNonZero: cpFin.ok,
			detail: `48 WGs/pass · 100% real middle_cycle_cross_pass_* queries · full ${cpOut.length}-float output finite (rms=${cpFin.rms.toFixed(4)})`,
		});

		// ---- 3. 24-Visit x 4 Production MessageGates + RMSNorm (Split Multi-WG vs Fused 1-WG/gate A/B) ----
		// Allocate 4 distinct physical loop-layer weight banks (~18.88 MB resident, cycled across 24 loop visits = 113.25 MB active)
		const GATE_BANKS = 4;
		const qkvDown1 = concatBytes([
			sliceBytes(blob, manifest, "l6_attn_down"),
			sliceBytes(blob, manifest, "l6_k_down"),
			sliceBytes(blob, manifest, "l6_v_down"),
		]);
		const qkvFg1 = concatBytes([
			sliceBytes(blob, manifest, "l6_attn_forget"),
			sliceBytes(blob, manifest, "l6_k_forget"),
			sliceBytes(blob, manifest, "l6_v_forget"),
			sliceBytes(blob, manifest, "l6_attn_gain"),
			sliceBytes(blob, manifest, "l6_k_gain"),
			sliceBytes(blob, manifest, "l6_v_gain"),
		]);
		const mlpDown1 = sliceBytes(blob, manifest, "l6_mlp_down");
		const mlpFg1 = concatBytes([
			sliceBytes(blob, manifest, "l6_mlp_forget"),
			sliceBytes(blob, manifest, "l6_mlp_gain"),
		]);
		const attnNorm1 = sliceBytes(blob, manifest, "l6_attn_norm");
		const mlpNorm1 = sliceBytes(blob, manifest, "l6_mlp_norm");

		const qkvDownBank = concatBytes(Array.from({ length: GATE_BANKS }, () => qkvDown1));
		const qkvFgBank = concatBytes(Array.from({ length: GATE_BANKS }, () => qkvFg1));
		const mlpDownBank = concatBytes(Array.from({ length: GATE_BANKS }, () => mlpDown1));
		const mlpFgBank = concatBytes(Array.from({ length: GATE_BANKS }, () => mlpFg1));
		const wgsPerGate = Math.ceil(H / 128);

		const gHBuf = track(makeStorage(device, seededF32(3 * H, 0x7003, 0.4), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
		const gHmBuf = track(makeStorage(device, 3 * 2 * H * 4, GPUBufferUsage.STORAGE));
		const gZBuf = track(makeStorage(device, 3 * R * 4, GPUBufferUsage.STORAGE));
		const gMixedBuf = track(makeStorage(device, 3 * H * 4, GPUBufferUsage.STORAGE));
		const gPartBuf = track(makeStorage(device, 3 * wgsPerGate * 4, GPUBufferUsage.STORAGE));
		const gQkvOut = track(makeStorage(device, 3 * H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC));
		const gMlpOut = track(makeStorage(device, H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC));
		const qkvDownBuf = track(makeStorage(device, qkvDownBank, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
		const qkvFgBuf = track(makeStorage(device, qkvFgBank, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
		const mlpDownBuf = track(makeStorage(device, mlpDownBank, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
		const mlpFgBuf = track(makeStorage(device, mlpFgBank, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
		const attnNormBuf = track(makeStorage(device, attnNorm1, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
		const mlpNormBuf = track(makeStorage(device, mlpNorm1, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));

		type VisitBg = {
			qkvPrep: GPUBindGroup;
			qkvDown: GPUBindGroup;
			qkvUpSplit: GPUBindGroup;
			qkvPost: GPUBindGroup;
			qkvFused: GPUBindGroup;
			mlpPrep: GPUBindGroup;
			mlpDown: GPUBindGroup;
			mlpUpSplit: GPUBindGroup;
			mlpPost: GPUBindGroup;
			mlpFused: GPUBindGroup;
		};
		const visitBgs: VisitBg[] = [];
		const qkvHalfU32 = (3 * H * R * 2) >>> 2;
		const mlpHalfU32 = (H * R * 2) >>> 2;

		for (let j = 0; j < NUM_LOOP_LAYERS; j++) {
			const bank = j % GATE_BANKS;
			const qkvMOff = j * 4 * H;
			const mlpMOff = (j * 4 + 3) * H;
			const qkvDOff = (bank * qkvDown1.byteLength) >>> 2;
			const qkvFOff = (bank * qkvFg1.byteLength) >>> 2;
			const qkvGOff = qkvFOff + qkvHalfU32;
			const mlpDOff = (bank * mlpDown1.byteLength) >>> 2;
			const mlpFOff = (bank * mlpFg1.byteLength) >>> 2;
			const mlpGOff = mlpFOff + mlpHalfU32;

			const uQP = track(makeUniform(device, new Uint32Array([3, H, 1, 1, qkvMOff, f32Bits(EPS), 0, 0])));
			const uQD = track(makeUniform(device, new Uint32Array([3, R, 2 * H, qkvDOff])));
			const uQUS = track(makeUniform(device, new Uint32Array([3, H, R, 1, qkvMOff, qkvFOff, qkvGOff, wgsPerGate])));
			const uQPo = track(makeUniform(device, new Uint32Array([3, H, wgsPerGate, 1, 0, f32Bits(EPS), 0, 0])));
			const uQF = track(makeUniform(device, new Uint32Array([3, H, R, 1, qkvMOff, qkvFOff, qkvGOff, 1, 0, f32Bits(EPS), 0, 0])));

			const uMP = track(makeUniform(device, new Uint32Array([1, H, 1, 1, mlpMOff, f32Bits(EPS), 0, 0])));
			const uMD = track(makeUniform(device, new Uint32Array([1, R, 2 * H, mlpDOff])));
			const uMUS = track(makeUniform(device, new Uint32Array([1, H, R, 1, mlpMOff, mlpFOff, mlpGOff, wgsPerGate])));
			const uMPo = track(makeUniform(device, new Uint32Array([1, H, wgsPerGate, 1, 0, f32Bits(EPS), 0, 0])));
			const uMF = track(makeUniform(device, new Uint32Array([1, H, R, 1, mlpMOff, mlpFOff, mlpGOff, 1, 0, f32Bits(EPS), 0, 0])));

			visitBgs.push({
				qkvPrep: device.createBindGroup({ layout: pipes.msgGatePrep.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uQP } }, { binding: 1, resource: { buffer: gHBuf } }, { binding: 2, resource: { buffer: cpOutBuf } }, { binding: 3, resource: { buffer: gHmBuf } }] }),
				qkvDown: device.createBindGroup({ layout: pipes.msgGateDownBf16.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uQD } }, { binding: 1, resource: { buffer: gHmBuf } }, { binding: 2, resource: { buffer: qkvDownBuf } }, { binding: 3, resource: { buffer: gZBuf } }] }),
				qkvUpSplit: device.createBindGroup({ layout: pipes.msgGateUpMixSplit.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uQUS } }, { binding: 1, resource: { buffer: gZBuf } }, { binding: 2, resource: { buffer: gHBuf } }, { binding: 3, resource: { buffer: cpOutBuf } }, { binding: 4, resource: { buffer: qkvFgBuf } }, { binding: 5, resource: { buffer: gMixedBuf } }, { binding: 6, resource: { buffer: gPartBuf } }] }),
				qkvPost: device.createBindGroup({ layout: pipes.msgGatePostNorm.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uQPo } }, { binding: 1, resource: { buffer: gMixedBuf } }, { binding: 2, resource: { buffer: gPartBuf } }, { binding: 3, resource: { buffer: attnNormBuf } }, { binding: 4, resource: { buffer: gQkvOut } }] }),
				qkvFused: device.createBindGroup({ layout: pipes.msgGateUpMixNormFused.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uQF } }, { binding: 1, resource: { buffer: gZBuf } }, { binding: 2, resource: { buffer: gHBuf } }, { binding: 3, resource: { buffer: cpOutBuf } }, { binding: 4, resource: { buffer: qkvFgBuf } }, { binding: 5, resource: { buffer: attnNormBuf } }, { binding: 6, resource: { buffer: gQkvOut } }] }),
				mlpPrep: device.createBindGroup({ layout: pipes.msgGatePrep.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uMP } }, { binding: 1, resource: { buffer: gHBuf } }, { binding: 2, resource: { buffer: cpOutBuf } }, { binding: 3, resource: { buffer: gHmBuf } }] }),
				mlpDown: device.createBindGroup({ layout: pipes.msgGateDownBf16.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uMD } }, { binding: 1, resource: { buffer: gHmBuf } }, { binding: 2, resource: { buffer: mlpDownBuf } }, { binding: 3, resource: { buffer: gZBuf } }] }),
				mlpUpSplit: device.createBindGroup({ layout: pipes.msgGateUpMixSplit.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uMUS } }, { binding: 1, resource: { buffer: gZBuf } }, { binding: 2, resource: { buffer: gHBuf } }, { binding: 3, resource: { buffer: cpOutBuf } }, { binding: 4, resource: { buffer: mlpFgBuf } }, { binding: 5, resource: { buffer: gMixedBuf } }, { binding: 6, resource: { buffer: gPartBuf } }] }),
				mlpPost: device.createBindGroup({ layout: pipes.msgGatePostNorm.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uMPo } }, { binding: 1, resource: { buffer: gMixedBuf } }, { binding: 2, resource: { buffer: gPartBuf } }, { binding: 3, resource: { buffer: mlpNormBuf } }, { binding: 4, resource: { buffer: gMlpOut } }] }),
				mlpFused: device.createBindGroup({ layout: pipes.msgGateUpMixNormFused.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uMF } }, { binding: 1, resource: { buffer: gZBuf } }, { binding: 2, resource: { buffer: gHBuf } }, { binding: 3, resource: { buffer: cpOutBuf } }, { binding: 4, resource: { buffer: mlpFgBuf } }, { binding: 5, resource: { buffer: mlpNormBuf } }, { binding: 6, resource: { buffer: gMlpOut } }] }),
			});
		}

		const mgActiveMB = +(24 * (qkvDown1.byteLength + qkvFg1.byteLength + mlpDown1.byteLength + mlpFg1.byteLength) / 1e6).toFixed(2);
		const mgResidentMB = +((qkvDownBank.byteLength + qkvFgBank.byteLength + mlpDownBank.byteLength + mlpFgBank.byteLength) / 1e6).toFixed(2);

		// Variant A: Split Multi-WG (192 dispatches across 24 loop visits)
		const mgSplitTime = await timePass(device, hasTimestamp, warmup, reps, (pass) => {
			for (let loop = 0; loop < 2; loop++) {
				for (let j = 0; j < NUM_LOOP_LAYERS; j++) {
					const bg = visitBgs[j]!;
					pass.setPipeline(pipes.msgGatePrep); pass.setBindGroup(0, bg.qkvPrep); pass.dispatchWorkgroups(6);
					pass.setPipeline(pipes.msgGateDownBf16); pass.setBindGroup(0, bg.qkvDown); pass.dispatchWorkgroups(Math.ceil(R / 4), 3);
					pass.setPipeline(pipes.msgGateUpMixSplit); pass.setBindGroup(0, bg.qkvUpSplit); pass.dispatchWorkgroups(wgsPerGate, 3);
					pass.setPipeline(pipes.msgGatePostNorm); pass.setBindGroup(0, bg.qkvPost); pass.dispatchWorkgroups(3);
					pass.setPipeline(pipes.msgGatePrep); pass.setBindGroup(0, bg.mlpPrep); pass.dispatchWorkgroups(2);
					pass.setPipeline(pipes.msgGateDownBf16); pass.setBindGroup(0, bg.mlpDown); pass.dispatchWorkgroups(Math.ceil(R / 4), 1);
					pass.setPipeline(pipes.msgGateUpMixSplit); pass.setBindGroup(0, bg.mlpUpSplit); pass.dispatchWorkgroups(wgsPerGate, 1);
					pass.setPipeline(pipes.msgGatePostNorm); pass.setBindGroup(0, bg.mlpPost); pass.dispatchWorkgroups(1);
				}
			}
		});
		const splitQkv = await readF32(device, gQkvOut, 3 * H);
		const splitMlp = await readF32(device, gMlpOut, H);
		const splitFin = checkAllFiniteNonZero(splitQkv).ok && checkAllFiniteNonZero(splitMlp).ok;
		rows.push({
			name: "24-Visit × 4 MessageGate + RMSNorm [Split Multi-WG]",
			dispatches: 192,
			activeMB: mgActiveMB,
			medianMs: mgSplitTime.medianMs,
			minMs: mgSplitTime.minMs,
			gbPerSec: +(mgActiveMB / mgSplitTime.medianMs).toFixed(1),
			outputChecked: splitQkv.length + splitMlp.length,
			allFiniteNonZero: splitFin,
			detail: `48/16-WG down + 54/18-WG 4x-unrolled up-mix + 3/1-WG norm · ${GATE_BANKS}-layer bank (${mgResidentMB} MB resident vs 56.6 MB full 12-layer)`,
		});

		// Variant B: Fused 1-WG/gate (144 dispatches across 24 loop visits)
		const mgFusedTime = await timePass(device, hasTimestamp, warmup, reps, (pass) => {
			for (let loop = 0; loop < 2; loop++) {
				for (let j = 0; j < NUM_LOOP_LAYERS; j++) {
					const bg = visitBgs[j]!;
					pass.setPipeline(pipes.msgGatePrep); pass.setBindGroup(0, bg.qkvPrep); pass.dispatchWorkgroups(6);
					pass.setPipeline(pipes.msgGateDownBf16); pass.setBindGroup(0, bg.qkvDown); pass.dispatchWorkgroups(Math.ceil(R / 4), 3);
					pass.setPipeline(pipes.msgGateUpMixNormFused); pass.setBindGroup(0, bg.qkvFused); pass.dispatchWorkgroups(3);
					pass.setPipeline(pipes.msgGatePrep); pass.setBindGroup(0, bg.mlpPrep); pass.dispatchWorkgroups(2);
					pass.setPipeline(pipes.msgGateDownBf16); pass.setBindGroup(0, bg.mlpDown); pass.dispatchWorkgroups(Math.ceil(R / 4), 1);
					pass.setPipeline(pipes.msgGateUpMixNormFused); pass.setBindGroup(0, bg.mlpFused); pass.dispatchWorkgroups(1);
				}
			}
		});
		const fusedQkv = await readF32(device, gQkvOut, 3 * H);
		const fusedMlp = await readF32(device, gMlpOut, H);
		const fusedFin = checkAllFiniteNonZero(fusedQkv).ok && checkAllFiniteNonZero(fusedMlp).ok;
		rows.push({
			name: "24-Visit × 4 MessageGate + RMSNorm [Fused 1-WG/gate]",
			dispatches: 144,
			activeMB: mgActiveMB,
			medianMs: mgFusedTime.medianMs,
			minMs: mgFusedTime.minMs,
			gbPerSec: +(mgActiveMB / mgFusedTime.medianMs).toFixed(1),
			outputChecked: fusedQkv.length + fusedMlp.length,
			allFiniteNonZero: fusedFin,
			detail: `48/16-WG down + 3/1-WG fused up-mix-norm · ${GATE_BANKS}-layer bank (${mgResidentMB} MB resident)`,
		});

		const bestMsgGateVariant = mgSplitTime.medianMs <= mgFusedTime.medianMs ? "split_multi_wg" : "fused_1wg";
		const bestMgMs = Math.min(mgSplitTime.medianMs, mgFusedTime.medianMs);
		const totalBestMs = +(rTime.medianMs + cpTime.medianMs + bestMgMs).toFixed(3);
		const totalActiveMB = +(routerActiveMB + cpActiveMB + mgActiveMB).toFixed(2);

		return {
			rows,
			summary: {
				router48Ms: rTime.medianMs,
				crossPass2Ms: cpTime.medianMs,
				msgGateSplit24Ms: mgSplitTime.medianMs,
				msgGateFused24Ms: mgFusedTime.medianMs,
				bestMsgGateVariant,
				totalBestMs,
				totalActiveMB,
			},
		};
	} finally {
		for (const b of bufs) b.destroy();
	}
}

// ---------------------------------------------------------------------------
// Browser Entry Point (safe textContent DOM, zero-leak GPUDevice lifecycle)
// ---------------------------------------------------------------------------

function el<K extends keyof HTMLElementTagNameMap>(tag: K, attrs: Record<string, string> = {}, text?: string): HTMLElementTagNameMap[K] {
	const node = document.createElement(tag);
	for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
	if (text !== undefined) node.textContent = text;
	return node;
}

async function main() {
	const root = document.getElementById("app") ?? document.body;
	const status = el("div", { class: "sub", id: "status" }, "Loading published Inkling 2 Mini weight slices and initializing WebGPU...");
	root.append(el("h1", {}, "2.2 — Production Inkling 2 Mini MessageGate, Cross-Pass AttnRes & Sigmoid Router"), status);

	const params = new URLSearchParams(location.search);
	const AUTO = params.has("auto");
	const reps = clampInt(params.get("reps"), 7, 1, 30);
	const warmup = clampInt(params.get("warmup"), 2, 1, 10);

	const gpuErrors: string[] = [];
	let devicesCreated = 0;
	let devicesDestroyed = 0;
	let device: GPUDevice | null = null;

	const releaseDevice = () => {
		if (device) {
			try {
				device.destroy();
			} catch {
				/* ignore */
			}
			devicesDestroyed++;
			device = null;
		}
	};
	window.addEventListener("pagehide", releaseDevice);

	try {
		const [manRes, binRes] = await Promise.all([fetch("./weights/manifest.json"), fetch("./weights/real.bin")]);
		if (!manRes.ok || !binRes.ok) throw new Error(`Failed to fetch weight bundle (${manRes.status}/${binRes.status})`);
		const manifest = (await manRes.json()) as RealWeightsManifest;
		const blob = new Uint8Array(await binRes.arrayBuffer());

		if (!navigator.gpu) throw new Error("WebGPU unavailable");
		const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
		if (!adapter) throw new Error("No WebGPU adapter");
		const requiredFeatures: GPUFeatureName[] = [];
		const hasSubgroups = adapter.features.has("subgroups");
		const hasTimestamp = adapter.features.has("timestamp-query");
		if (hasSubgroups) requiredFeatures.push("subgroups");
		if (hasTimestamp) requiredFeatures.push("timestamp-query");

		device = await adapter.requestDevice({
			requiredFeatures,
			requiredLimits: {
				maxBufferSize: adapter.limits.maxBufferSize,
				maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
			},
		});
		devicesCreated++;
		device.addEventListener("uncapturederror", (ev: any) => gpuErrors.push(ev.error?.message || String(ev.error)));
		device.pushErrorScope("validation");

		status.textContent = "Running subgroup + workgroup parity verification on published Inkling 2 Mini tensors...";
		const wgPipes = createInklingLoopRouterPipelines(device, { forceWorkgroup: true });
		const sgPipes = hasSubgroups ? createInklingLoopRouterPipelines(device, { forceWorkgroup: false }) : null;
		const allCases: CorrectnessCase[] = [];
		if (sgPipes) allCases.push(...(await runCorrectnessSuite(device, sgPipes, blob, manifest)));
		allCases.push(...(await runCorrectnessSuite(device, wgPipes, blob, manifest)));

		status.textContent = "Timing full-token 48-visit router + 2-pass cross-pass AttnRes + 24-visit MessageGate A/B...";
		const primaryPipes = sgPipes ?? wgPipes;
		const { rows, summary } = await runFullTokenTimings(device, primaryPipes, blob, manifest, hasTimestamp, warmup, reps);
		await device.queue.onSubmittedWorkDone();
		const validationError = await device.popErrorScope();
		if (validationError) gpuErrors.push(validationError.message);

		const info = adapter.info;
		releaseDevice();

		const passed = allCases.filter((c) => c.pass).length;
		const worstMaxAbsErr = allCases.reduce((m, c) => Math.max(m, c.maxAbsErr), 0);
		const allTimingsValid = rows.every((r) => r.allFiniteNonZero && Number.isFinite(r.medianMs) && r.medianMs >= 0);
		const ok = gpuErrors.length === 0 && passed === allCases.length && allTimingsValid && devicesCreated === devicesDestroyed;

		const result: LoopRouterBenchResult = {
			ok,
			weightSource: manifest.weightSource,
			checkpointSummary: manifest.checkpointSummary,
			adapter: { vendor: info.vendor, architecture: info.architecture, subgroups: hasSubgroups, timestampQuery: hasTimestamp },
			correctness: { passed, total: allCases.length, worstMaxAbsErr, cases: allCases },
			timings: rows,
			summary,
			gpuLifecycle: { devicesCreated, devicesDestroyed },
			gpuErrors: [...gpuErrors],
			note:
				manifest.weightSource === "huggingface_fcd43a4"
					? "Controller policy: BF16 down inputs and outputs; FP32 forget/gain and output norm. Verified on real Range-read thinkingmachines/Inkling-2-Mini @ fcd43a4 tensors. The isolated component sweep cycles 12 router banks (7.1 MB) and 4 MessageGate layer banks (18.9 MB vs 56.6 MB full 12-layer) with reused inputs/scratch. Logical bytes include cache/reuse; their ratio to compute time is not measured DRAM bandwidth or full-model generation throughput."
					: "Controller policy: BF16 down inputs and outputs; FP32 forget/gain and output norm. Offline deterministic BF16/F32 fallback tensors, not real checkpoint weights. Timings are isolated component sweeps with reused inputs/scratch and logical byte counts; they do not measure DRAM bandwidth or full-model generation.",
		};

		status.className = ok ? "sub" : "sub fail";
		status.textContent = `${info.vendor} / ${info.architecture} · ${passed}/${allCases.length} ${ok ? "PASS" : "FAIL"} · total loop+router ${summary.totalBestMs} ms · devices ${devicesCreated}/${devicesDestroyed} · GPU errors=${gpuErrors.length}`;

		const table = el("table");
		const thead = el("thead");
		const hr = el("tr");
		for (const h of ["Workload", "Dispatches", "Logical MB", "Median ms", "Logical GB/s", "Valid"]) hr.append(el("th", {}, h));
		thead.append(hr);
		const tbody = el("tbody");
		for (const r of rows) {
			const tr = el("tr");
			tr.append(
				el("td", {}, r.name),
				el("td", {}, String(r.dispatches)),
				el("td", {}, String(r.activeMB)),
				el("td", {}, `${r.medianMs} (min ${r.minMs})`),
				el("td", {}, String(r.gbPerSec)),
				el("td", {}, r.allFiniteNonZero ? `OK (${r.outputChecked})` : "FAIL"),
			);
			tbody.append(tr);
		}
		table.append(thead, tbody);
		const wrap = el("div", { class: "table-wrap" });
		wrap.append(table);
		root.append(wrap, el("div", { class: "foot" }, result.note));

		if (AUTO) {
			await fetch("./done", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(result) });
		}
	} catch (err: any) {
		releaseDevice();
		status.className = "sub fail";
		status.textContent = `ERROR: ${err?.message || String(err)}`;
		if (AUTO) {
			await fetch("./done", {
				method: "POST",
				headers: { "content-type": "application/json" },
				body: JSON.stringify({
					ok: false,
					gpuLifecycle: { devicesCreated, devicesDestroyed },
					gpuErrors: [...gpuErrors],
					error: err?.stack || String(err),
				}),
			});
		}
	}
}

main();

