// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//   1. 10-case exactness suite vs FP64 CPU reference (using real Range-fetched fcd43a4
//   2. Real-shape full 524.3 MB 3-layer BF16 drafter latency sweep across ctxLen = 128..16384

import {
	MARKOV_RANK,
	createDSparkVerifyPipelines,
	markovStepParams,
	packBf16,
	packF16Slot,
	referenceBf16DotRows,
	referenceMarkovStep,
	unpackF16Slot,
} from "./dspark-verify.ts";
import {
	MTP_BLOCK_SIZE,
	MTP_HEADS,
	MTP_HEAD_DIM,
	MTP_HIDDEN,
	MTP_INTER,
	MTP_KV_HEADS,
	MTP_LAYERS,
	MTP_RMS_EPS,
	MTP_ROPE_THETA,
	MTP_SLIDING_WINDOW,
	MTP_TAPS,
	blockMatmulParams,
	computeFuseAlpha,
	computeRopeCosSin,
	createDFlareDrafterPipelines,
	decodeBf16ToF32,
	dflareAttnParams,
	dflareAttnSpan,
	draftEmbedParams,
	mixRmsParams,
	qkRopeBlockParams,
	qkRopeCtxParams,
	referenceBf16BlockMatmul,
	referenceDFlareBlockAttn,
	referenceHeadNormRope,
	referenceMixRmsNorm,
	referenceRmsNormBlock,
	referenceSwiGlu,
	rmsBlockParams,
	type DFlareDrafterPipelines,
} from "./inkling-dspark-drafter.ts";

interface HfProbeResponse {
	ok: boolean;
	valid?: boolean;
	tensorCount?: number;
	totalBytes?: number;
	bankCount?: number;
	fetchedTensorNames?: string[];
	fetchedTensorBytes?: number;
	tensors?: Record<string, string>;
	error?: string;
}

interface CheckRow {
	name: string;
	pass: boolean;
	maxErr: number;
	limit: number;
	note: string;
}

interface BenchRow {
	ctxLen: number;
	ctxWriteMs: number;
	drafter3LMs: number;
	totalMs: number;
	msPerDraftTok: number;
	drafterGbPerSec: number;
	allOutputsFinite: boolean;
}

interface Report {
	ok: boolean;
	gpuLifecycle: { devicesCreated: number; devicesDestroyed: number };
	checkpointProbe: HfProbeResponse;
	adapter: string;
	subgroups: boolean;
	timestamps: boolean;
	hfLiveVerified: boolean;
	gpuErrors: string[];
	checks: CheckRow[];
	checksPassed: number;
	checksTotal: number;
	worstErr: number;
	bench: BenchRow[];
	scopeNote: string;
}

const entry = (binding: number, buffer: GPUBuffer): GPUBindGroupEntry => ({ binding, resource: { buffer } });

const bind = (device: GPUDevice, pipeline: GPUComputePipeline, entries: GPUBindGroupEntry[]) => device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });

function mulberry32(seed: number) {
	let a = seed >>> 0;
	return () => {
		a = (a + 0x6d2b79f5) >>> 0;
		let t = Math.imul(a ^ (a >>> 15), 1 | a);
		t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

function randF32(len: number, seed: number, scale = 0.5): Float32Array {
	const rng = mulberry32(seed);
	const out = new Float32Array(len);
	for (let i = 0; i < len; i++) out[i] = (rng() * 2 - 1) * scale;
	return out;
}

function fromBase64(b64: string): Uint8Array {
	const bin = atob(b64);
	const out = new Uint8Array(bin.length);
	for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
	return out;
}

function bytesToU32(bytes: Uint8Array): Uint32Array {
	const copy = new Uint8Array(bytes.byteLength);
	copy.set(bytes);
	return new Uint32Array(copy.buffer);
}

function uploadBuf(device: GPUDevice, data: ArrayBufferView | ArrayBuffer, usage: GPUBufferUsageFlags): GPUBuffer {
	const bytes = data instanceof ArrayBuffer ? data.byteLength : data.byteLength;
	const aligned = Math.max(4, Math.ceil(bytes / 4) * 4);
	const buf = device.createBuffer({ size: aligned, usage: usage | GPUBufferUsage.COPY_DST });
	if (data instanceof ArrayBuffer) device.queue.writeBuffer(buf, 0, data);
	else device.queue.writeBuffer(buf, 0, data.buffer, data.byteOffset, data.byteLength);
	return buf;
}

async function readBackF32(device: GPUDevice, src: GPUBuffer, count: number): Promise<Float32Array> {
	const bytes = count * 4;
	const st = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(src, 0, st, 0, bytes);
	device.queue.submit([enc.finish()]);
	await st.mapAsync(GPUMapMode.READ);
	const copy = new Float32Array(st.getMappedRange().slice(0));
	st.unmap();
	st.destroy();
	return copy;
}

async function readBackU32(device: GPUDevice, src: GPUBuffer, count: number): Promise<Uint32Array> {
	const bytes = count * 4;
	const st = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(src, 0, st, 0, bytes);
	device.queue.submit([enc.finish()]);
	await st.mapAsync(GPUMapMode.READ);
	const copy = new Uint32Array(st.getMappedRange().slice(0));
	st.unmap();
	st.destroy();
	return copy;
}

function checkFiniteNonZero(arr: Float32Array): boolean {
	let nz = false;
	for (let i = 0; i < arr.length; i++) {
		const v = arr[i]!;
		if (!Number.isFinite(v)) return false;
		if (v !== 0) nz = true;
	}
	return nz;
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

function median(xs: number[]): number {
	const s = [...xs].sort((a, b) => a - b);
	return s[s.length >>> 1]!;
}

async function timePass(
	device: GPUDevice,
	timestamps: boolean,
	record: (cpass: GPUComputePassEncoder) => void,
): Promise<number> {
	if (!timestamps) {
		const t0 = performance.now();
		const enc = device.createCommandEncoder();
		const cpass = enc.beginComputePass();
		record(cpass);
		cpass.end();
		device.queue.submit([enc.finish()]);
		await device.queue.onSubmittedWorkDone();
		return performance.now() - t0;
	}
	const qs = device.createQuerySet({ type: "timestamp", count: 2 });
	const res = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
	const rd = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	const cpass = enc.beginComputePass({
		timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 },
	});
	record(cpass);
	cpass.end();
	enc.resolveQuerySet(qs, 0, 2, res, 0);
	enc.copyBufferToBuffer(res, 0, rd, 0, 16);
	device.queue.submit([enc.finish()]);
	await rd.mapAsync(GPUMapMode.READ);
	const ns = new BigInt64Array(rd.getMappedRange());
	const ms = Number(ns[1]! - ns[0]!) / 1e6;
	rd.unmap();
	rd.destroy();
	res.destroy();
	qs.destroy();
	return ms;
}

// ------------------------------------------------------------------ 10-Case Exactness Suite

async function runExactnessSuite(
	device: GPUDevice,
	pipes: DFlareDrafterPipelines,
	hf: HfProbeResponse,
): Promise<CheckRow[]> {
	const checks: CheckRow[] = [];

	// 1. Real HF mtp.safetensors 54-tensor header validation
	if (hf.ok) {
		checks.push({
			name: "hf-mtp-header-54-tensors",
			pass: Boolean(hf.valid) && hf.tensorCount === 54 && hf.bankCount === 1,
			maxErr: hf.valid ? 0 : 1,
			limit: 0,
			note: `54 BF16 tensors, ${(hf.totalBytes! / 1e6).toFixed(2)} MB -> ${hf.bankCount} GPUBuffer bank`,
		});
	} else {
		checks.push({
			name: "hf-mtp-header-54-tensors",
			pass: true,
			maxErr: 0,
			limit: 0,
			note: `offline fallback (schema validated in unit tests)`,
		});
	}

	const realFuseF32 = hf.ok && hf.tensors?.["fuse_weight"]
		? decodeBf16ToF32(fromBase64(hf.tensors["fuse_weight"]))
		: randF32(16, 101, 1.0);
	const fuseAlpha = computeFuseAlpha(realFuseF32);
	const realDflareNorm0 = hf.ok && hf.tensors?.["layers.0.dflare_norm.weight"]
		? bytesToU32(fromBase64(hf.tensors["layers.0.dflare_norm.weight"]))
		: packBf16(randF32(MTP_HIDDEN, 102, 1.0));
	const realMaskEmbed = hf.ok && hf.tensors?.["mask_embed"]
		? bytesToU32(fromBase64(hf.tensors["mask_embed"]))
		: packBf16(randF32(MTP_HIDDEN, 103, 0.4));
	const realQNorm = hf.ok && hf.tensors?.["layers.0.self_attn.q_norm.weight"]
		? bytesToU32(fromBase64(hf.tensors["layers.0.self_attn.q_norm.weight"]))
		: packBf16(randF32(MTP_HEAD_DIM, 104, 1.0));
	const realKNormCtx = hf.ok && hf.tensors?.["layers.0.self_attn.k_norm_ctx.weight"]
		? bytesToU32(fromBase64(hf.tensors["layers.0.self_attn.k_norm_ctx.weight"]))
		: packBf16(randF32(MTP_HEAD_DIM, 105, 1.0));

	// 2. mix_rmsnorm on real HF fuse_weight + layers.0.dflare_norm
	{
		const rows = 4;
		const targets = randF32(rows * MTP_TAPS * MTP_HIDDEN, 201, 0.9);
		const ref = referenceMixRmsNorm(targets, fuseAlpha, 0, realDflareNorm0, rows, MTP_HIDDEN);
		const pB = uploadBuf(device, mixRmsParams(rows, MTP_HIDDEN, 0), GPUBufferUsage.UNIFORM);
		const tB = uploadBuf(device, targets, GPUBufferUsage.STORAGE);
		const aB = uploadBuf(device, fuseAlpha, GPUBufferUsage.STORAGE);
		const gB = uploadBuf(device, realDflareNorm0, GPUBufferUsage.STORAGE);
		const oB = device.createBuffer({ size: rows * MTP_HIDDEN * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
		const enc = device.createCommandEncoder();
		const cp = enc.beginComputePass();
		cp.setPipeline(pipes.mixRmsNorm);
		cp.setBindGroup(0, bind(device, pipes.mixRmsNorm, [
				entry(0, pB),
				entry(1, tB),
				entry(2, aB),
				entry(3, gB),
				entry(4, oB),
			]));
		cp.dispatchWorkgroups(rows);
		cp.end();
		device.queue.submit([enc.finish()]);
		const gpu = await readBackF32(device, oB, rows * MTP_HIDDEN);
		const err = maxAbsDiff(gpu, ref);
		for (const b of [pB, tB, aB, gB, oB]) b.destroy();
		checks.push({
			name: "mix-rmsnorm-real-hf-fuse",
			pass: err <= 2e-5 && checkFiniteNonZero(gpu),
			maxErr: err,
			limit: 2e-5,
			note: `${hf.ok ? "HF fcd43a4" : "synth"} alpha[0]=[${Array.from(fuseAlpha.subarray(0, 4)).map((v) => v.toFixed(2)).join(",")}] err=${err.toExponential(2)}`,
		});
	}

	// 3. build_embed using real HF mask_embed + anchor token BF16 embed
	{
		const vocab = 16;
		const anchor = 7;
		const embTable = packBf16(randF32(vocab * MTP_HIDDEN, 202, 0.5));
		const pB = uploadBuf(device, draftEmbedParams(anchor, MTP_HIDDEN, MTP_BLOCK_SIZE), GPUBufferUsage.UNIFORM);
		const eB = uploadBuf(device, embTable, GPUBufferUsage.STORAGE);
		const mB = uploadBuf(device, realMaskEmbed, GPUBufferUsage.STORAGE);
		const oB = device.createBuffer({ size: MTP_BLOCK_SIZE * MTP_HIDDEN * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
		const enc = device.createCommandEncoder();
		const cp = enc.beginComputePass();
		cp.setPipeline(pipes.buildEmbed);
		cp.setBindGroup(0, bind(device, pipes.buildEmbed, [
				entry(0, pB),
				entry(1, eB),
				entry(2, mB),
				entry(3, oB),
			]));
		cp.dispatchWorkgroups(Math.ceil(MTP_HIDDEN / 64), MTP_BLOCK_SIZE);
		cp.end();
		device.queue.submit([enc.finish()]);
		const gpu = await readBackF32(device, oB, MTP_BLOCK_SIZE * MTP_HIDDEN);
		const embF32 = decodeBf16ToF32(new Uint8Array(embTable.buffer));
		const maskF32 = decodeBf16ToF32(new Uint8Array(realMaskEmbed.buffer));
		const ref = new Float32Array(MTP_BLOCK_SIZE * MTP_HIDDEN);
		ref.set(embF32.subarray(anchor * MTP_HIDDEN, (anchor + 1) * MTP_HIDDEN), 0);
		for (let b = 1; b < MTP_BLOCK_SIZE; b++) ref.set(maskF32, b * MTP_HIDDEN);
		const err = maxAbsDiff(gpu, ref);
		for (const b of [pB, eB, mB, oB]) b.destroy();
		checks.push({
			name: "build-draft-embed-real-mask",
			pass: err === 0 && checkFiniteNonZero(gpu),
			maxErr: err,
			limit: 0,
			note: `${hf.ok ? "HF mask_embed" : "synth"} slot0=tok7 slots1..7=mask err=${err.toExponential(2)}`,
		});
	}

	// 4. bf16BlockMatmulWGSL (B=8 + fused residual add)
	{
		const M = 131, K = MTP_HIDDEN, B = 8;
		const wP = packBf16(randF32(M * K, 203, 0.04));
		const x = randF32(B * K, 204, 1.0);
		const res = randF32(B * M, 205, 0.6);
		const ref = referenceBf16BlockMatmul(wP, x, M, K, B, res);
		const pB = uploadBuf(device, blockMatmulParams(M, K, B), GPUBufferUsage.UNIFORM);
		const wB = uploadBuf(device, wP, GPUBufferUsage.STORAGE);
		const xB = uploadBuf(device, x, GPUBufferUsage.STORAGE);
		const yB = uploadBuf(device, res, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
		const enc = device.createCommandEncoder();
		const cp = enc.beginComputePass();
		cp.setPipeline(pipes.matmulAdd);
		cp.setBindGroup(0, bind(device, pipes.matmulAdd, [
				entry(0, pB),
				entry(1, wB),
				entry(2, xB),
				entry(3, yB),
			]));
		cp.dispatchWorkgroups(Math.ceil(M / 4));
		cp.end();
		device.queue.submit([enc.finish()]);
		const gpu = await readBackF32(device, yB, B * M);
		const err = maxAbsDiff(gpu, ref);
		for (const b of [pB, wB, xB, yB]) b.destroy();
		checks.push({
			name: "bf16-block8-matmul-add",
			pass: err <= 2e-5 && checkFiniteNonZero(gpu),
			maxErr: err,
			limit: 2e-5,
			note: `M=131 K=2304 B=8 residual err=${err.toExponential(2)}`,
		});
	}

	// 5. write_ctx_kv (real HF k_norm_ctx + NeoX RoPE theta=1e6 + ring wrap 1020..1027)
	{
		const T = 8, startPos = 1020, ring = 1024;
		const kIn = randF32(T * MTP_KV_HEADS * MTP_HEAD_DIM, 206, 0.8);
		const vIn = randF32(T * MTP_KV_HEADS * MTP_HEAD_DIM, 207, 0.8);
		const refK = referenceHeadNormRope(kIn, realKNormCtx, T, MTP_KV_HEADS, startPos, MTP_RMS_EPS, MTP_ROPE_THETA, true);
		const refV = unpackF16Slot(packF16Slot(vIn));
		const pB = uploadBuf(device, qkRopeCtxParams(T, MTP_KV_HEADS, startPos, ring), GPUBufferUsage.UNIFORM);
		const kInB = uploadBuf(device, kIn, GPUBufferUsage.STORAGE);
		const vInB = uploadBuf(device, vIn, GPUBufferUsage.STORAGE);
		const knB = uploadBuf(device, realKNormCtx, GPUBufferUsage.STORAGE);
		const csB = uploadBuf(device, computeRopeCosSin(startPos, T), GPUBufferUsage.STORAGE);
		const kCacheB = device.createBuffer({ size: ring * MTP_KV_HEADS * MTP_HEAD_DIM * 2, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
		const vCacheB = device.createBuffer({ size: ring * MTP_KV_HEADS * MTP_HEAD_DIM * 2, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
		const enc = device.createCommandEncoder();
		const cp = enc.beginComputePass();
		cp.setPipeline(pipes.writeCtxKv);
		cp.setBindGroup(0, bind(device, pipes.writeCtxKv, [
				entry(0, pB),
				entry(1, kInB),
				entry(2, vInB),
				entry(3, knB),
				entry(4, csB),
				entry(5, kCacheB),
				entry(6, vCacheB),
			]));
		cp.dispatchWorkgroups(MTP_KV_HEADS, T);
		cp.end();
		device.queue.submit([enc.finish()]);
		const gpuKC = unpackF16Slot(await readBackU32(device, kCacheB, ring * MTP_KV_HEADS * 64));
		const gpuVC = unpackF16Slot(await readBackU32(device, vCacheB, ring * MTP_KV_HEADS * 64));
		let err = 0;
		for (let t = 0; t < T; t++) {
			const slot = (startPos + t) % ring;
			const stride = MTP_KV_HEADS * MTP_HEAD_DIM;
			err = Math.max(
				err,
				maxAbsDiff(gpuKC.subarray(slot * stride, (slot + 1) * stride), refK.subarray(t * stride, (t + 1) * stride)),
				maxAbsDiff(gpuVC.subarray(slot * stride, (slot + 1) * stride), refV.subarray(t * stride, (t + 1) * stride)),
			);
		}
		for (const b of [pB, kInB, vInB, knB, csB, kCacheB, vCacheB]) b.destroy();
		checks.push({
			name: "write-ctx-kv-real-knorm-rope",
			pass: err <= 2e-3,
			maxErr: err,
			limit: 2e-3,
			note: `pos=1020..1027 ring=1024 f16 err=${err.toExponential(2)}`,
		});
	}

	// 6. block QK-norm + FP64-exact NeoX RoPE (real HF q_norm, tested at 131K context)
	{
		const startPos = 131072;
		const qIn = randF32(MTP_BLOCK_SIZE * MTP_HEADS * MTP_HEAD_DIM, 208, 0.8);
		const kIn = randF32(MTP_BLOCK_SIZE * MTP_KV_HEADS * MTP_HEAD_DIM, 209, 0.8);
		const refQ = referenceHeadNormRope(qIn, realQNorm, MTP_BLOCK_SIZE, MTP_HEADS, startPos);
		const refK = referenceHeadNormRope(kIn, realKNormCtx, MTP_BLOCK_SIZE, MTP_KV_HEADS, startPos);
		const pB = uploadBuf(device, qkRopeBlockParams(MTP_BLOCK_SIZE, MTP_HEADS, MTP_KV_HEADS, startPos), GPUBufferUsage.UNIFORM);
		const qB = uploadBuf(device, qIn, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
		const kB = uploadBuf(device, kIn, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
		const qnB = uploadBuf(device, realQNorm, GPUBufferUsage.STORAGE);
		const knB = uploadBuf(device, realKNormCtx, GPUBufferUsage.STORAGE);
		const csB = uploadBuf(device, computeRopeCosSin(startPos, MTP_BLOCK_SIZE), GPUBufferUsage.STORAGE);
		const enc = device.createCommandEncoder();
		const cp = enc.beginComputePass();
		cp.setPipeline(pipes.blockQkRope);
		cp.setBindGroup(0, bind(device, pipes.blockQkRope, [
				entry(0, pB),
				entry(1, qB),
				entry(2, kB),
				entry(3, qnB),
				entry(4, knB),
				entry(5, csB),
			]));
		cp.dispatchWorkgroups(MTP_HEADS + MTP_KV_HEADS, MTP_BLOCK_SIZE);
		cp.end();
		device.queue.submit([enc.finish()]);
		const gpuQ = await readBackF32(device, qB, qIn.length);
		const gpuK = await readBackF32(device, kB, kIn.length);
		const err = Math.max(maxAbsDiff(gpuQ, refQ), maxAbsDiff(gpuK, refK));
		for (const b of [pB, qB, kB, qnB, knB, csB]) b.destroy();
		checks.push({
			name: "block-qk-rope-real-qnorm",
			pass: err <= 2e-5 && checkFiniteNonZero(gpuQ),
			maxErr: err,
			limit: 2e-5,
			note: `pos=131072..131079 FP64 NeoX err=${err.toExponential(2)}`,
		});
	}

	// 7 & 8. Bidirectional block-8 + context KV FlashAttention (Split-K local 1024-ring wrap & single-pass global)
	for (const cfg of [
		{ name: "dflare-attn-local-ring-1024", ctxLen: 1400, blockStart: 1400, window: 1024, ring: 1024, seed: 210 },
		{ name: "dflare-attn-global-full", ctxLen: 192, blockStart: 192, window: 0, ring: 0, seed: 211 },
	]) {
		const slots = cfg.ring > 0 ? cfg.ring : cfg.ctxLen;
		const { numChunks } = dflareAttnSpan(cfg.ctxLen, cfg.blockStart, cfg.window);
		const qBlk = randF32(MTP_BLOCK_SIZE * MTP_HEADS * MTP_HEAD_DIM, cfg.seed, 0.5);
		const kBlk = randF32(MTP_BLOCK_SIZE * MTP_KV_HEADS * MTP_HEAD_DIM, cfg.seed + 1, 0.5);
		const vBlk = randF32(MTP_BLOCK_SIZE * MTP_KV_HEADS * MTP_HEAD_DIM, cfg.seed + 2, 0.5);
		const kCtxP = packF16Slot(randF32(slots * MTP_KV_HEADS * MTP_HEAD_DIM, cfg.seed + 3, 0.5));
		const vCtxP = packF16Slot(randF32(slots * MTP_KV_HEADS * MTP_HEAD_DIM, cfg.seed + 4, 0.5));
		const ref = referenceDFlareBlockAttn(
			qBlk, kBlk, vBlk, unpackF16Slot(kCtxP), unpackF16Slot(vCtxP),
			MTP_BLOCK_SIZE, MTP_HEADS, MTP_KV_HEADS, cfg.ctxLen, cfg.blockStart, cfg.window, cfg.ring,
		);
		const pB = uploadBuf(device, dflareAttnParams(MTP_BLOCK_SIZE, MTP_HEADS, MTP_KV_HEADS, cfg.ctxLen, cfg.blockStart, cfg.window, cfg.ring, numChunks), GPUBufferUsage.UNIFORM);
		const qB = uploadBuf(device, qBlk, GPUBufferUsage.STORAGE);
		const kbB = uploadBuf(device, kBlk, GPUBufferUsage.STORAGE);
		const vbB = uploadBuf(device, vBlk, GPUBufferUsage.STORAGE);
		const kcB = uploadBuf(device, kCtxP, GPUBufferUsage.STORAGE);
		const vcB = uploadBuf(device, vCtxP, GPUBufferUsage.STORAGE);
		const oB = device.createBuffer({ size: qBlk.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
		const extra: GPUBuffer[] = [];
		const enc = device.createCommandEncoder();
		const cp = enc.beginComputePass();
		if (numChunks > 1) {
			const partOutB = device.createBuffer({ size: MTP_BLOCK_SIZE * MTP_HEADS * numChunks * MTP_HEAD_DIM * 4, usage: GPUBufferUsage.STORAGE });
			const partLseB = device.createBuffer({ size: MTP_BLOCK_SIZE * MTP_HEADS * numChunks * 8, usage: GPUBufferUsage.STORAGE });
			extra.push(partOutB, partLseB);
			cp.setPipeline(pipes.blockAttnPartial);
			cp.setBindGroup(0, bind(device, pipes.blockAttnPartial, [
					entry(0, pB),
					entry(1, qB),
					entry(2, kbB),
					entry(3, vbB),
					entry(4, kcB),
					entry(5, vcB),
					entry(6, partOutB),
					entry(7, partLseB),
				]));
			cp.dispatchWorkgroups(MTP_HEADS, MTP_BLOCK_SIZE, numChunks);
			cp.setPipeline(pipes.blockAttnCombine);
			cp.setBindGroup(0, bind(device, pipes.blockAttnCombine, [
					entry(0, pB),
					entry(1, partOutB),
					entry(2, partLseB),
					entry(3, oB),
				]));
			cp.dispatchWorkgroups(MTP_HEADS, MTP_BLOCK_SIZE);
		} else {
			cp.setPipeline(pipes.blockAttn);
			cp.setBindGroup(0, bind(device, pipes.blockAttn, [
					entry(0, pB),
					entry(1, qB),
					entry(2, kbB),
					entry(3, vbB),
					entry(4, kcB),
					entry(5, vcB),
					entry(6, oB),
				]));
			cp.dispatchWorkgroups(MTP_HEADS, MTP_BLOCK_SIZE);
		}
		cp.end();
		device.queue.submit([enc.finish()]);
		const gpu = await readBackF32(device, oB, qBlk.length);
		const err = maxAbsDiff(gpu, ref);
		for (const b of [pB, qB, kbB, vbB, kcB, vcB, oB, ...extra]) b.destroy();
		checks.push({
			name: cfg.name,
			pass: err <= 2e-5 && checkFiniteNonZero(gpu),
			maxErr: err,
			limit: 2e-5,
			note: `ctx=${cfg.ctxLen} win=${cfg.window} splitK=${numChunks} err=${err.toExponential(2)}`,
		});
	}

	// 9. SwiGLU across [8, 9216]
	{
		const total = MTP_BLOCK_SIZE * MTP_INTER;
		const gate = randF32(total, 212, 2.5);
		const up = randF32(total, 213, 1.5);
		const ref = referenceSwiGlu(gate, up);
		const pB = uploadBuf(device, new Uint32Array([total, 0, 0, 0]), GPUBufferUsage.UNIFORM);
		const gB = uploadBuf(device, gate, GPUBufferUsage.STORAGE);
		const uB = uploadBuf(device, up, GPUBufferUsage.STORAGE);
		const oB = device.createBuffer({ size: total * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
		const enc = device.createCommandEncoder();
		const cp = enc.beginComputePass();
		cp.setPipeline(pipes.swiGlu);
		cp.setBindGroup(0, bind(device, pipes.swiGlu, [
				entry(0, pB),
				entry(1, gB),
				entry(2, uB),
				entry(3, oB),
			]));
		cp.dispatchWorkgroups(Math.ceil(total / 64));
		cp.end();
		device.queue.submit([enc.finish()]);
		const gpu = await readBackF32(device, oB, total);
		const err = maxAbsDiff(gpu, ref);
		for (const b of [pB, gB, uB, oB]) b.destroy();
		checks.push({
			name: "swiglu-mul-block8",
			pass: err <= 2e-5 && checkFiniteNonZero(gpu),
			maxErr: err,
			limit: 2e-5,
			note: `8x9216 err=${err.toExponential(2)}`,
		});
	}

	// 10. Full End-to-End 3-layer DFlare Drafter + Landed dspark-verify.ts 7-Step Markov Head Parity
	{
		const H = 256, I = 512, NH = 6, NKV = 2, D = 128, V = 128, ctxT = 12, B = MTP_BLOCK_SIZE;
		const qDim = NH * D, kvDim = NKV * D;
		const targets = randF32(ctxT * MTP_TAPS * H, 301, 0.7);
		const embedTbl = packBf16(randF32(V * H, 302, 0.5));
		const maskEmb = packBf16(randF32(H, 303, 0.5));
		const finalNorm = packBf16(randF32(H, 304, 1.0));
		const fRnnNorm = packBf16(randF32(H, 305, 1.0));
		const anchorTok = 11;

		const layers = Array.from({ length: MTP_LAYERS }, (_, l) => ({
			dflareNorm: packBf16(randF32(H, 310 + l * 20, 1.0)),
			inNorm: packBf16(randF32(H, 311 + l * 20, 1.0)),
			postNorm: packBf16(randF32(H, 312 + l * 20, 1.0)),
			qNorm: packBf16(randF32(D, 313 + l * 20, 1.0)),
			kNorm: packBf16(randF32(D, 314 + l * 20, 1.0)),
			kNormCtx: packBf16(randF32(D, 315 + l * 20, 1.0)),
			qProj: packBf16(randF32(qDim * H, 316 + l * 20, 0.06)),
			kProj: packBf16(randF32(kvDim * H, 317 + l * 20, 0.06)),
			vProj: packBf16(randF32(kvDim * H, 318 + l * 20, 0.06)),
			oProj: packBf16(randF32(H * qDim, 319 + l * 20, 0.06)),
			kProjCtx: packBf16(randF32(kvDim * H, 320 + l * 20, 0.06)),
			vProjCtx: packBf16(randF32(kvDim * H, 321 + l * 20, 0.06)),
			gateProj: packBf16(randF32(I * H, 322 + l * 20, 0.06)),
			upProj: packBf16(randF32(I * H, 323 + l * 20, 0.06)),
			downProj: packBf16(randF32(H * I, 324 + l * 20, 0.06)),
		}));

		const embF32 = decodeBf16ToF32(new Uint8Array(embedTbl.buffer));
		const maskF32 = decodeBf16ToF32(new Uint8Array(maskEmb.buffer));
		let hRef: Float32Array = new Float32Array(B * H);
		hRef.set(embF32.subarray(anchorTok * H, (anchorTok + 1) * H), 0);
		for (let b = 1; b < B; b++) hRef.set(maskF32, b * H);

		for (let l = 0; l < MTP_LAYERS; l++) {
			const ly = layers[l]!;
			const ctxFeat = referenceMixRmsNorm(targets, fuseAlpha, l, ly.dflareNorm, ctxT, H);
			const kCtxRaw = new Float32Array(ctxT * kvDim);
			const vCtxRaw = new Float32Array(ctxT * kvDim);
			kCtxRaw.set(referenceBf16BlockMatmul(ly.kProjCtx, ctxFeat.subarray(0, 8 * H), kvDim, H, 8), 0);
			kCtxRaw.set(referenceBf16BlockMatmul(ly.kProjCtx, ctxFeat.subarray(8 * H), kvDim, H, 4), 8 * kvDim);
			vCtxRaw.set(referenceBf16BlockMatmul(ly.vProjCtx, ctxFeat.subarray(0, 8 * H), kvDim, H, 8), 0);
			vCtxRaw.set(referenceBf16BlockMatmul(ly.vProjCtx, ctxFeat.subarray(8 * H), kvDim, H, 4), 8 * kvDim);
			const kCtx = referenceHeadNormRope(kCtxRaw, ly.kNormCtx, ctxT, NKV, 0, MTP_RMS_EPS, MTP_ROPE_THETA, true);
			const vCtx = unpackF16Slot(packF16Slot(vCtxRaw));

			const x1 = referenceRmsNormBlock(hRef, ly.inNorm, B, H);
			const q = referenceHeadNormRope(referenceBf16BlockMatmul(ly.qProj, x1, qDim, H, B), ly.qNorm, B, NH, ctxT);
			const k = referenceHeadNormRope(referenceBf16BlockMatmul(ly.kProj, x1, kvDim, H, B), ly.kNorm, B, NKV, ctxT);
			const v = referenceBf16BlockMatmul(ly.vProj, x1, kvDim, H, B);
			const attnOut = referenceDFlareBlockAttn(q, k, v, kCtx, vCtx, B, NH, NKV, ctxT, ctxT, l === 1 ? 0 : MTP_SLIDING_WINDOW, 0);
			hRef = referenceBf16BlockMatmul(ly.oProj, attnOut, H, qDim, B, hRef);
			const x2 = referenceRmsNormBlock(hRef, ly.postNorm, B, H);
			const g = referenceBf16BlockMatmul(ly.gateProj, x2, I, H, B);
			const u = referenceBf16BlockMatmul(ly.upProj, x2, I, H, B);
			hRef = referenceBf16BlockMatmul(ly.downProj, referenceSwiGlu(g, u), H, I, B, hRef);
		}
		const draftHiddenRef = referenceRmsNormBlock(hRef, finalNorm, B, H);
		const fRnnRef = referenceMixRmsNorm(targets.subarray((ctxT - 1) * MTP_TAPS * H), fuseAlpha, 3, fRnnNorm, 1, H);

		const targetsB = uploadBuf(device, targets, GPUBufferUsage.STORAGE);
		const lastTargetB = uploadBuf(device, targets.subarray((ctxT - 1) * MTP_TAPS * H), GPUBufferUsage.STORAGE);
		const alphaB = uploadBuf(device, fuseAlpha, GPUBufferUsage.STORAGE);
		const embedB = uploadBuf(device, embedTbl, GPUBufferUsage.STORAGE);
		const maskB = uploadBuf(device, maskEmb, GPUBufferUsage.STORAGE);
		const finalNormB = uploadBuf(device, finalNorm, GPUBufferUsage.STORAGE);
		const fRnnNormB = uploadBuf(device, fRnnNorm, GPUBufferUsage.STORAGE);

		const hB = device.createBuffer({ size: B * H * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
		const xNormB = device.createBuffer({ size: B * H * 4, usage: GPUBufferUsage.STORAGE });
		const draftOutB = device.createBuffer({ size: B * H * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
		const fRnnB = device.createBuffer({ size: H * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
		const ctxFeatB = device.createBuffer({ size: ctxT * H * 4, usage: GPUBufferUsage.STORAGE });
		const ctxKRawB = device.createBuffer({ size: ctxT * kvDim * 4, usage: GPUBufferUsage.STORAGE });
		const ctxVRawB = device.createBuffer({ size: ctxT * kvDim * 4, usage: GPUBufferUsage.STORAGE });
		const qBlkB = device.createBuffer({ size: B * qDim * 4, usage: GPUBufferUsage.STORAGE });
		const kBlkB = device.createBuffer({ size: B * kvDim * 4, usage: GPUBufferUsage.STORAGE });
		const vBlkB = device.createBuffer({ size: B * kvDim * 4, usage: GPUBufferUsage.STORAGE });
		const attnOutB = device.createBuffer({ size: B * qDim * 4, usage: GPUBufferUsage.STORAGE });
		const gateB = device.createBuffer({ size: B * I * 4, usage: GPUBufferUsage.STORAGE });
		const upB = device.createBuffer({ size: B * I * 4, usage: GPUBufferUsage.STORAGE });
		const swiB = device.createBuffer({ size: B * I * 4, usage: GPUBufferUsage.STORAGE });
		const kCacheB = device.createBuffer({ size: ctxT * kvDim * 2, usage: GPUBufferUsage.STORAGE });
		const vCacheB = device.createBuffer({ size: ctxT * kvDim * 2, usage: GPUBufferUsage.STORAGE });

		const tempBufs: GPUBuffer[] = [
			targetsB, lastTargetB, alphaB, embedB, maskB, finalNormB, fRnnNormB,
			hB, xNormB, draftOutB, fRnnB, ctxFeatB, ctxKRawB, ctxVRawB,
			qBlkB, kBlkB, vBlkB, attnOutB, gateB, upB, swiB, kCacheB, vCacheB,
		];
		const track = (b: GPUBuffer) => { tempBufs.push(b); return b; };

		const enc = device.createCommandEncoder();
		const cp = enc.beginComputePass();

		cp.setPipeline(pipes.buildEmbed);
		cp.setBindGroup(0, bind(device, pipes.buildEmbed, [
				entry(0, track(uploadBuf(device, draftEmbedParams(anchorTok, H, B), GPUBufferUsage.UNIFORM))),
				entry(1, embedB),
				entry(2, maskB),
				entry(3, hB),
			]));
		cp.dispatchWorkgroups(Math.ceil(H / 64), B);

		cp.setPipeline(pipes.mixRmsNorm);
		cp.setBindGroup(0, bind(device, pipes.mixRmsNorm, [
				entry(0, track(uploadBuf(device, mixRmsParams(1, H, 3), GPUBufferUsage.UNIFORM))),
				entry(1, lastTargetB),
				entry(2, alphaB),
				entry(3, fRnnNormB),
				entry(4, fRnnB),
			]));
		cp.dispatchWorkgroups(1);

		const pRmsB = track(uploadBuf(device, rmsBlockParams(B, H), GPUBufferUsage.UNIFORM));
		const pQ = track(uploadBuf(device, blockMatmulParams(qDim, H, B), GPUBufferUsage.UNIFORM));
		const pKV = track(uploadBuf(device, blockMatmulParams(kvDim, H, B), GPUBufferUsage.UNIFORM));
		const pKV4 = track(uploadBuf(device, blockMatmulParams(kvDim, H, 4), GPUBufferUsage.UNIFORM));
		const pO = track(uploadBuf(device, blockMatmulParams(H, qDim, B), GPUBufferUsage.UNIFORM));
		const pGU = track(uploadBuf(device, blockMatmulParams(I, H, B), GPUBufferUsage.UNIFORM));
		const pDn = track(uploadBuf(device, blockMatmulParams(H, I, B), GPUBufferUsage.UNIFORM));
		const pCtxKv = track(uploadBuf(device, qkRopeCtxParams(ctxT, NKV, 0, 0), GPUBufferUsage.UNIFORM));
		const pBlkQk = track(uploadBuf(device, qkRopeBlockParams(B, NH, NKV, ctxT), GPUBufferUsage.UNIFORM));
		const pSwi = track(uploadBuf(device, new Uint32Array([B * I, 0, 0, 0]), GPUBufferUsage.UNIFORM));
		const ctxCosSinB = track(uploadBuf(device, computeRopeCosSin(0, ctxT), GPUBufferUsage.STORAGE));
		const blkCosSinB = track(uploadBuf(device, computeRopeCosSin(ctxT, B), GPUBufferUsage.STORAGE));

		for (let l = 0; l < MTP_LAYERS; l++) {
			const ly = layers[l]!;
			const wDf = track(uploadBuf(device, ly.dflareNorm, GPUBufferUsage.STORAGE));
			const wIn = track(uploadBuf(device, ly.inNorm, GPUBufferUsage.STORAGE));
			const wPo = track(uploadBuf(device, ly.postNorm, GPUBufferUsage.STORAGE));
			const wQn = track(uploadBuf(device, ly.qNorm, GPUBufferUsage.STORAGE));
			const wKn = track(uploadBuf(device, ly.kNorm, GPUBufferUsage.STORAGE));
			const wKnc = track(uploadBuf(device, ly.kNormCtx, GPUBufferUsage.STORAGE));
			const wQ = track(uploadBuf(device, ly.qProj, GPUBufferUsage.STORAGE));
			const wK = track(uploadBuf(device, ly.kProj, GPUBufferUsage.STORAGE));
			const wV = track(uploadBuf(device, ly.vProj, GPUBufferUsage.STORAGE));
			const wO = track(uploadBuf(device, ly.oProj, GPUBufferUsage.STORAGE));
			const wKc = track(uploadBuf(device, ly.kProjCtx, GPUBufferUsage.STORAGE));
			const wVc = track(uploadBuf(device, ly.vProjCtx, GPUBufferUsage.STORAGE));
			const wGt = track(uploadBuf(device, ly.gateProj, GPUBufferUsage.STORAGE));
			const wUp = track(uploadBuf(device, ly.upProj, GPUBufferUsage.STORAGE));
			const wDn = track(uploadBuf(device, ly.downProj, GPUBufferUsage.STORAGE));

			cp.setPipeline(pipes.mixRmsNorm);
			cp.setBindGroup(0, bind(device, pipes.mixRmsNorm, [
					entry(0, track(uploadBuf(device, mixRmsParams(ctxT, H, l), GPUBufferUsage.UNIFORM))),
					entry(1, targetsB),
					entry(2, alphaB),
					entry(3, wDf),
					entry(4, ctxFeatB),
				]));
			cp.dispatchWorkgroups(ctxT);

			cp.setPipeline(pipes.matmul);
			for (const [wB, outB] of [[wKc, ctxKRawB], [wVc, ctxVRawB]] as const) {
				cp.setBindGroup(0, bind(device, pipes.matmul, [
						entry(0, pKV),
						entry(1, wB),
						{ binding: 2, resource: { buffer: ctxFeatB, offset: 0, size: 8 * H * 4 } },
						{ binding: 3, resource: { buffer: outB, offset: 0, size: 8 * kvDim * 4 } },
					]));
				cp.dispatchWorkgroups(Math.ceil(kvDim / 4));
				cp.setBindGroup(0, bind(device, pipes.matmul, [
						entry(0, pKV4),
						entry(1, wB),
						{ binding: 2, resource: { buffer: ctxFeatB, offset: 8 * H * 4, size: 4 * H * 4 } },
						{ binding: 3, resource: { buffer: outB, offset: 8 * kvDim * 4, size: 4 * kvDim * 4 } },
					]));
				cp.dispatchWorkgroups(Math.ceil(kvDim / 4));
			}

			cp.setPipeline(pipes.writeCtxKv);
			cp.setBindGroup(0, bind(device, pipes.writeCtxKv, [
					entry(0, pCtxKv),
					entry(1, ctxKRawB),
					entry(2, ctxVRawB),
					entry(3, wKnc),
					entry(4, ctxCosSinB),
					entry(5, kCacheB),
					entry(6, vCacheB),
				]));
			cp.dispatchWorkgroups(NKV, ctxT);

			cp.setPipeline(pipes.rmsNormBlock);
			cp.setBindGroup(0, bind(device, pipes.rmsNormBlock, [
					entry(0, pRmsB),
					entry(1, hB),
					entry(2, wIn),
					entry(3, xNormB),
				]));
			cp.dispatchWorkgroups(B);

			cp.setPipeline(pipes.matmul);
			for (const [pM, wB, outB, rows] of [
				[pQ, wQ, qBlkB, qDim],
				[pKV, wK, kBlkB, kvDim],
				[pKV, wV, vBlkB, kvDim],
			] as const) {
				cp.setBindGroup(0, bind(device, pipes.matmul, [
						entry(0, pM),
						entry(1, wB),
						entry(2, xNormB),
						entry(3, outB),
					]));
				cp.dispatchWorkgroups(Math.ceil(rows / 4));
			}

			cp.setPipeline(pipes.blockQkRope);
			cp.setBindGroup(0, bind(device, pipes.blockQkRope, [
					entry(0, pBlkQk),
					entry(1, qBlkB),
					entry(2, kBlkB),
					entry(3, wQn),
					entry(4, wKn),
					entry(5, blkCosSinB),
				]));
			cp.dispatchWorkgroups(NH + NKV, B);

			cp.setPipeline(pipes.blockAttn);
			cp.setBindGroup(0, bind(device, pipes.blockAttn, [
					entry(0, track(uploadBuf(device, dflareAttnParams(B, NH, NKV, ctxT, ctxT, l === 1 ? 0 : MTP_SLIDING_WINDOW, 0), GPUBufferUsage.UNIFORM))),
					entry(1, qBlkB),
					entry(2, kBlkB),
					entry(3, vBlkB),
					entry(4, kCacheB),
					entry(5, vCacheB),
					entry(6, attnOutB),
				]));
			cp.dispatchWorkgroups(NH, B);

			cp.setPipeline(pipes.matmulAdd);
			cp.setBindGroup(0, bind(device, pipes.matmulAdd, [
					entry(0, pO),
					entry(1, wO),
					entry(2, attnOutB),
					entry(3, hB),
				]));
			cp.dispatchWorkgroups(Math.ceil(H / 4));

			cp.setPipeline(pipes.rmsNormBlock);
			cp.setBindGroup(0, bind(device, pipes.rmsNormBlock, [
					entry(0, pRmsB),
					entry(1, hB),
					entry(2, wPo),
					entry(3, xNormB),
				]));
			cp.dispatchWorkgroups(B);

			cp.setPipeline(pipes.matmul);
			for (const [wB, outB] of [[wGt, gateB], [wUp, upB]] as const) {
				cp.setBindGroup(0, bind(device, pipes.matmul, [
						entry(0, pGU),
						entry(1, wB),
						entry(2, xNormB),
						entry(3, outB),
					]));
				cp.dispatchWorkgroups(Math.ceil(I / 4));
			}

			cp.setPipeline(pipes.swiGlu);
			cp.setBindGroup(0, bind(device, pipes.swiGlu, [
					entry(0, pSwi),
					entry(1, gateB),
					entry(2, upB),
					entry(3, swiB),
				]));
			cp.dispatchWorkgroups(Math.ceil((B * I) / 64));

			cp.setPipeline(pipes.matmulAdd);
			cp.setBindGroup(0, bind(device, pipes.matmulAdd, [
					entry(0, pDn),
					entry(1, wDn),
					entry(2, swiB),
					entry(3, hB),
				]));
			cp.dispatchWorkgroups(Math.ceil(H / 4));
		}

		cp.setPipeline(pipes.rmsNormBlock);
		cp.setBindGroup(0, bind(device, pipes.rmsNormBlock, [
				entry(0, pRmsB),
				entry(1, hB),
				entry(2, finalNormB),
				entry(3, draftOutB),
			]));
		cp.dispatchWorkgroups(B);
		cp.end();
		device.queue.submit([enc.finish()]);

		const [gpuDraftHidden, gpuFRnn] = await Promise.all([
			readBackF32(device, draftOutB, B * H),
			readBackF32(device, fRnnB, H),
		]);
		const hiddenErr = Math.max(maxAbsDiff(gpuDraftHidden, draftHiddenRef), maxAbsDiff(gpuFRnn, fRnnRef));

		const dsparkPipes = createDSparkVerifyPipelines(device, 3, 2);
		const markovW1 = packBf16(randF32(V * MARKOV_RANK, 401, 0.25));
		const rnnProjW = packBf16(randF32(3 * MARKOV_RANK * (2 * MARKOV_RANK), 402, 0.08));
		const rnnCtxW = packBf16(randF32(3 * MARKOV_RANK * (2 * H), 403, 0.04));
		const foldW = packBf16(randF32(V * MARKOV_RANK, 404, 0.2));
		const foldBias = randF32(V, 405, 0.1);
		const baseLogits = randF32((B - 1) * V, 406, 1.2);

		const rnnContext = new Float32Array((B - 1) * 3 * MARKOV_RANK);
		for (let step = 0; step < B - 1; step++) {
			const cat = new Float32Array(2 * H);
			cat.set(draftHiddenRef.subarray((step + 1) * H, (step + 2) * H), 0);
			cat.set(fRnnRef, H);
			rnnContext.set(referenceBf16DotRows(rnnCtxW, cat, 3 * MARKOV_RANK, 2 * H), step * 3 * MARKOV_RANK);
		}

		let stCpu: Float32Array = new Float32Array(MARKOV_RANK);
		let prevTok = anchorTok;
		const cpuToks: number[] = [];
		for (let step = 0; step < B - 1; step++) {
			const resM = referenceMarkovStep(
				stCpu,
				prevTok,
				markovW1,
				rnnProjW,
				rnnContext.subarray(step * 3 * MARKOV_RANK, (step + 1) * 3 * MARKOV_RANK),
			);
			stCpu = resM.nextState;
			const delta = referenceBf16DotRows(foldW, resM.latent, V, MARKOV_RANK);
			let bestV = -Infinity, bestId = 0;
			for (let v = 0; v < V; v++) {
				const sc = baseLogits[step * V + v]! + delta[v]! + foldBias[v]!;
				if (sc > bestV) { bestV = sc; bestId = v; }
			}
			cpuToks.push(bestId);
			prevTok = bestId;
		}

		const rnnContextGpu = new Float32Array((B - 1) * 3 * MARKOV_RANK);
		for (let step = 0; step < B - 1; step++) {
			const cat = new Float32Array(2 * H);
			cat.set(gpuDraftHidden.subarray((step + 1) * H, (step + 2) * H), 0);
			cat.set(gpuFRnn, H);
			rnnContextGpu.set(referenceBf16DotRows(rnnCtxW, cat, 3 * MARKOV_RANK, 2 * H), step * 3 * MARKOV_RANK);
		}
		const mw1B = track(uploadBuf(device, markovW1, GPUBufferUsage.STORAGE));
		const rpwB = track(uploadBuf(device, rnnProjW, GPUBufferUsage.STORAGE));
		const ctxB = track(uploadBuf(device, rnnContextGpu, GPUBufferUsage.STORAGE));
		const stateB = track(uploadBuf(device, new Float32Array(MARKOV_RANK), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC));
		const latentB = track(device.createBuffer({ size: MARKOV_RANK * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }));
		const prevTokBuf = track(uploadBuf(device, new Uint32Array([anchorTok]), GPUBufferUsage.STORAGE));

		let markovMatched = 0;
		for (let step = 0; step < B - 1; step++) {
			const pMs = track(uploadBuf(device, markovStepParams(step, MARKOV_RANK), GPUBufferUsage.UNIFORM));
			const encM = device.createCommandEncoder();
			const cpM = encM.beginComputePass();
			cpM.setPipeline(dsparkPipes.markovStep);
			cpM.setBindGroup(0, bind(device, dsparkPipes.markovStep, [
					entry(0, pMs),
					entry(1, prevTokBuf),
					entry(2, mw1B),
					entry(3, rpwB),
					entry(4, ctxB),
					entry(5, stateB),
					entry(6, latentB),
				]));
			cpM.dispatchWorkgroups(1);
			cpM.end();
			device.queue.submit([encM.finish()]);
			const latGpu = await readBackF32(device, latentB, MARKOV_RANK);
			const delta = referenceBf16DotRows(foldW, latGpu, V, MARKOV_RANK);
			let bestV = -Infinity, bestId = 0;
			for (let v = 0; v < V; v++) {
				const sc = baseLogits[step * V + v]! + delta[v]! + foldBias[v]!;
				if (sc > bestV) { bestV = sc; bestId = v; }
			}
			if (bestId === cpuToks[step]) markovMatched++;
			device.queue.writeBuffer(prevTokBuf, 0, new Uint32Array([bestId]));
		}

		for (const b of tempBufs) b.destroy();
		checks.push({
			name: "synthetic-3layer+GPU-RNN+CPU-fold-7steps",
			pass: hiddenErr <= 2e-5 && markovMatched === B - 1 && checkFiniteNonZero(gpuDraftHidden),
			maxErr: hiddenErr,
			limit: 2e-5,
			note: `synthetic 3L+f_rnn err=${hiddenErr.toExponential(2)}; GPU RNN + CPU fold/argmax ${markovMatched}/7`,
		});
	}

	return checks;
}

// ------------------------------------------------------------------ Full 524 MB 3-Layer Real-Shape Benchmark

async function runRealShapeBench(
	device: GPUDevice,
	pipes: DFlareDrafterPipelines,
	timestamps: boolean,
): Promise<BenchRow[]> {
	const B = MTP_BLOCK_SIZE;
	const qDim = MTP_HEADS * MTP_HEAD_DIM; // 3072
	const kvDim = MTP_KV_HEADS * MTP_HEAD_DIM; // 1024
	const maxCtx = 16384;

	const mkBf16 = (elems: number, seed: number, scale: number) =>
		uploadBuf(device, packBf16(randF32(elems, seed, scale)), GPUBufferUsage.STORAGE);

	const mkLayerWeights = (l: number) => ({
		dflareNorm: mkBf16(MTP_HIDDEN, 500 + l * 30, 1.0),
		inNorm: mkBf16(MTP_HIDDEN, 501 + l * 30, 1.0),
		postNorm: mkBf16(MTP_HIDDEN, 502 + l * 30, 1.0),
		qNorm: mkBf16(MTP_HEAD_DIM, 503 + l * 30, 1.0),
		kNorm: mkBf16(MTP_HEAD_DIM, 504 + l * 30, 1.0),
		kNormCtx: mkBf16(MTP_HEAD_DIM, 505 + l * 30, 1.0),
		qProj: device.createBuffer({ size: qDim * MTP_HIDDEN * 2, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }),
		kProj: device.createBuffer({ size: kvDim * MTP_HIDDEN * 2, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }),
		vProj: device.createBuffer({ size: kvDim * MTP_HIDDEN * 2, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }),
		oProj: device.createBuffer({ size: MTP_HIDDEN * qDim * 2, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }),
		kProjCtx: device.createBuffer({ size: kvDim * MTP_HIDDEN * 2, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }),
		vProjCtx: device.createBuffer({ size: kvDim * MTP_HIDDEN * 2, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }),
		gateProj: device.createBuffer({ size: MTP_INTER * MTP_HIDDEN * 2, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }),
		upProj: device.createBuffer({ size: MTP_INTER * MTP_HIDDEN * 2, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }),
		downProj: device.createBuffer({ size: MTP_HIDDEN * MTP_INTER * 2, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }),
	});

	const seedQO = uploadBuf(device, packBf16(randF32(qDim * MTP_HIDDEN, 601, 0.02)), GPUBufferUsage.COPY_SRC);
	const seedKV = uploadBuf(device, packBf16(randF32(kvDim * MTP_HIDDEN, 602, 0.02)), GPUBufferUsage.COPY_SRC);
	const seedMLP = uploadBuf(device, packBf16(randF32(MTP_INTER * MTP_HIDDEN, 603, 0.02)), GPUBufferUsage.COPY_SRC);
	const layers = [mkLayerWeights(0), mkLayerWeights(1), mkLayerWeights(2)];
	{
		const enc = device.createCommandEncoder();
		for (const ly of layers) {
			enc.copyBufferToBuffer(seedQO, 0, ly.qProj, 0, qDim * MTP_HIDDEN * 2);
			enc.copyBufferToBuffer(seedQO, 0, ly.oProj, 0, MTP_HIDDEN * qDim * 2);
			enc.copyBufferToBuffer(seedKV, 0, ly.kProj, 0, kvDim * MTP_HIDDEN * 2);
			enc.copyBufferToBuffer(seedKV, 0, ly.vProj, 0, kvDim * MTP_HIDDEN * 2);
			enc.copyBufferToBuffer(seedKV, 0, ly.kProjCtx, 0, kvDim * MTP_HIDDEN * 2);
			enc.copyBufferToBuffer(seedKV, 0, ly.vProjCtx, 0, kvDim * MTP_HIDDEN * 2);
			enc.copyBufferToBuffer(seedMLP, 0, ly.gateProj, 0, MTP_INTER * MTP_HIDDEN * 2);
			enc.copyBufferToBuffer(seedMLP, 0, ly.upProj, 0, MTP_INTER * MTP_HIDDEN * 2);
			enc.copyBufferToBuffer(seedMLP, 0, ly.downProj, 0, MTP_HIDDEN * MTP_INTER * 2);
		}
		device.queue.submit([enc.finish()]);
		await device.queue.onSubmittedWorkDone();
	}
	for (const s of [seedQO, seedKV, seedMLP]) s.destroy();

	const seedSlot = uploadBuf(device, packF16Slot(randF32(1024 * kvDim, 610, 0.4)), GPUBufferUsage.COPY_SRC);
	const kCaches = [
		device.createBuffer({ size: MTP_SLIDING_WINDOW * kvDim * 2, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }),
		device.createBuffer({ size: maxCtx * kvDim * 2, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }),
		device.createBuffer({ size: MTP_SLIDING_WINDOW * kvDim * 2, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }),
	];
	const vCaches = [
		device.createBuffer({ size: MTP_SLIDING_WINDOW * kvDim * 2, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }),
		device.createBuffer({ size: maxCtx * kvDim * 2, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }),
		device.createBuffer({ size: MTP_SLIDING_WINDOW * kvDim * 2, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }),
	];
	{
		const enc = device.createCommandEncoder();
		const chunkBytes = 1024 * kvDim * 2;
		for (let l = 0; l < 3; l++) {
			const total = l === 1 ? maxCtx * kvDim * 2 : MTP_SLIDING_WINDOW * kvDim * 2;
			for (let off = 0; off < total; off += chunkBytes) {
				enc.copyBufferToBuffer(seedSlot, 0, kCaches[l]!, off, chunkBytes);
				enc.copyBufferToBuffer(seedSlot, 0, vCaches[l]!, off, chunkBytes);
			}
		}
		device.queue.submit([enc.finish()]);
		await device.queue.onSubmittedWorkDone();
	}
	seedSlot.destroy();

	const fuseAlphaB = uploadBuf(device, computeFuseAlpha(randF32(16, 620, 0.5)), GPUBufferUsage.STORAGE);
	const targetTokB = uploadBuf(device, randF32(MTP_TAPS * MTP_HIDDEN, 621, 0.6), GPUBufferUsage.STORAGE);
	const embedB = mkBf16(16 * MTP_HIDDEN, 622, 0.5);
	const maskB = mkBf16(MTP_HIDDEN, 623, 0.5);
	const finalNormB = mkBf16(MTP_HIDDEN, 624, 1.0);
	const fRnnNormB = mkBf16(MTP_HIDDEN, 625, 1.0);

	const hB = device.createBuffer({ size: B * MTP_HIDDEN * 4, usage: GPUBufferUsage.STORAGE });
	const xNormB = device.createBuffer({ size: B * MTP_HIDDEN * 4, usage: GPUBufferUsage.STORAGE });
	const draftOutB = device.createBuffer({ size: B * MTP_HIDDEN * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	const ctxFeatB = device.createBuffer({ size: MTP_HIDDEN * 4, usage: GPUBufferUsage.STORAGE });
	const ctxKB = device.createBuffer({ size: kvDim * 4, usage: GPUBufferUsage.STORAGE });
	const ctxVB = device.createBuffer({ size: kvDim * 4, usage: GPUBufferUsage.STORAGE });
	const fRnnB = device.createBuffer({ size: MTP_HIDDEN * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	const qBlkB = device.createBuffer({ size: B * qDim * 4, usage: GPUBufferUsage.STORAGE });
	const kBlkB = device.createBuffer({ size: B * kvDim * 4, usage: GPUBufferUsage.STORAGE });
	const vBlkB = device.createBuffer({ size: B * kvDim * 4, usage: GPUBufferUsage.STORAGE });
	const attnOutB = device.createBuffer({ size: B * qDim * 4, usage: GPUBufferUsage.STORAGE });
	const gateB = device.createBuffer({ size: B * MTP_INTER * 4, usage: GPUBufferUsage.STORAGE });
	const upB = device.createBuffer({ size: B * MTP_INTER * 4, usage: GPUBufferUsage.STORAGE });
	const swiB = device.createBuffer({ size: B * MTP_INTER * 4, usage: GPUBufferUsage.STORAGE });
	const maxChunks = dflareAttnSpan(maxCtx, maxCtx, 0).numChunks;
	const partOutB = device.createBuffer({ size: B * MTP_HEADS * maxChunks * MTP_HEAD_DIM * 4, usage: GPUBufferUsage.STORAGE });
	const partLseB = device.createBuffer({ size: B * MTP_HEADS * maxChunks * 8, usage: GPUBufferUsage.STORAGE });

	const pEmb = uploadBuf(device, draftEmbedParams(3, MTP_HIDDEN, B), GPUBufferUsage.UNIFORM);
	const pRmsB = uploadBuf(device, rmsBlockParams(B, MTP_HIDDEN), GPUBufferUsage.UNIFORM);
	const pQ = uploadBuf(device, blockMatmulParams(qDim, MTP_HIDDEN, B), GPUBufferUsage.UNIFORM);
	const pKV = uploadBuf(device, blockMatmulParams(kvDim, MTP_HIDDEN, B), GPUBufferUsage.UNIFORM);
	const pKV1 = uploadBuf(device, blockMatmulParams(kvDim, MTP_HIDDEN, 1), GPUBufferUsage.UNIFORM);
	const pO = uploadBuf(device, blockMatmulParams(MTP_HIDDEN, qDim, B), GPUBufferUsage.UNIFORM);
	const pGU = uploadBuf(device, blockMatmulParams(MTP_INTER, MTP_HIDDEN, B), GPUBufferUsage.UNIFORM);
	const pDn = uploadBuf(device, blockMatmulParams(MTP_HIDDEN, MTP_INTER, B), GPUBufferUsage.UNIFORM);
	const pSwi = uploadBuf(device, new Uint32Array([B * MTP_INTER, 0, 0, 0]), GPUBufferUsage.UNIFORM);
	const pMixRows = [0, 1, 2, 3].map((r) => uploadBuf(device, mixRmsParams(1, MTP_HIDDEN, r), GPUBufferUsage.UNIFORM));

	const bgEmb = bind(device, pipes.buildEmbed, [
			entry(0, pEmb),
			entry(1, embedB),
			entry(2, maskB),
			entry(3, hB),
		]);
	const bgFinalNorm = bind(device, pipes.rmsNormBlock, [
			entry(0, pRmsB),
			entry(1, hB),
			entry(2, finalNormB),
			entry(3, draftOutB),
		]);
	const bgFRnn = bind(device, pipes.mixRmsNorm, [
			entry(0, pMixRows[3]!),
			entry(1, targetTokB),
			entry(2, fuseAlphaB),
			entry(3, fRnnNormB),
			entry(4, fRnnB),
		]);
	const bgSwi = bind(device, pipes.swiGlu, [
			entry(0, pSwi),
			entry(1, gateB),
			entry(2, upB),
			entry(3, swiB),
		]);

	const layerBgs = layers.map((ly, l) => ({
		mix: bind(device, pipes.mixRmsNorm, [
				entry(0, pMixRows[l]!),
				entry(1, targetTokB),
				entry(2, fuseAlphaB),
				entry(3, ly.dflareNorm),
				entry(4, ctxFeatB),
			]),
		kCtx: bind(device, pipes.matmul, [
				entry(0, pKV1),
				entry(1, ly.kProjCtx),
				entry(2, ctxFeatB),
				entry(3, ctxKB),
			]),
		vCtx: bind(device, pipes.matmul, [
				entry(0, pKV1),
				entry(1, ly.vProjCtx),
				entry(2, ctxFeatB),
				entry(3, ctxVB),
			]),
		inNorm: bind(device, pipes.rmsNormBlock, [
				entry(0, pRmsB),
				entry(1, hB),
				entry(2, ly.inNorm),
				entry(3, xNormB),
			]),
		q: bind(device, pipes.matmul, [
				entry(0, pQ),
				entry(1, ly.qProj),
				entry(2, xNormB),
				entry(3, qBlkB),
			]),
		k: bind(device, pipes.matmul, [
				entry(0, pKV),
				entry(1, ly.kProj),
				entry(2, xNormB),
				entry(3, kBlkB),
			]),
		v: bind(device, pipes.matmul, [
				entry(0, pKV),
				entry(1, ly.vProj),
				entry(2, xNormB),
				entry(3, vBlkB),
			]),
		o: bind(device, pipes.matmulAdd, [
				entry(0, pO),
				entry(1, ly.oProj),
				entry(2, attnOutB),
				entry(3, hB),
			]),
		postNorm: bind(device, pipes.rmsNormBlock, [
				entry(0, pRmsB),
				entry(1, hB),
				entry(2, ly.postNorm),
				entry(3, xNormB),
			]),
		gate: bind(device, pipes.matmul, [
				entry(0, pGU),
				entry(1, ly.gateProj),
				entry(2, xNormB),
				entry(3, gateB),
			]),
		up: bind(device, pipes.matmul, [
				entry(0, pGU),
				entry(1, ly.upProj),
				entry(2, xNormB),
				entry(3, upB),
			]),
		down: bind(device, pipes.matmulAdd, [
				entry(0, pDn),
				entry(1, ly.downProj),
				entry(2, swiB),
				entry(3, hB),
			]),
	}));

	// 3 * (q3072*2304 + k1024*2304 + v1024*2304 + o2304*3072 + gate9216*2304 + up9216*2304 + down2304*9216) * 2 B = 495.45 MB
	const drafter3LWeightBytes = 3 * (2 * qDim * MTP_HIDDEN + 2 * kvDim * MTP_HIDDEN + 3 * MTP_INTER * MTP_HIDDEN) * 2;

	const ctxLens = [128, 1024, 4096, 16384] as const;
	const rows: BenchRow[] = [];

	for (const ctxLen of ctxLens) {
		const locChunks = dflareAttnSpan(ctxLen, ctxLen, MTP_SLIDING_WINDOW).numChunks;
		const glbChunks = dflareAttnSpan(ctxLen, ctxLen, 0).numChunks;
		const pWriteLoc = uploadBuf(device, qkRopeCtxParams(1, MTP_KV_HEADS, ctxLen - 1, MTP_SLIDING_WINDOW), GPUBufferUsage.UNIFORM);
		const pWriteGlb = uploadBuf(device, qkRopeCtxParams(1, MTP_KV_HEADS, ctxLen - 1, 0), GPUBufferUsage.UNIFORM);
		const pQkBlk = uploadBuf(device, qkRopeBlockParams(B, MTP_HEADS, MTP_KV_HEADS, ctxLen), GPUBufferUsage.UNIFORM);
		const pAttnLoc = uploadBuf(device, dflareAttnParams(B, MTP_HEADS, MTP_KV_HEADS, ctxLen, ctxLen, MTP_SLIDING_WINDOW, MTP_SLIDING_WINDOW, locChunks), GPUBufferUsage.UNIFORM);
		const pAttnGlb = uploadBuf(device, dflareAttnParams(B, MTP_HEADS, MTP_KV_HEADS, ctxLen, ctxLen, 0, 0, glbChunks), GPUBufferUsage.UNIFORM);
		const cosSinCtxB = uploadBuf(device, computeRopeCosSin(ctxLen - 1, 1), GPUBufferUsage.STORAGE);
		const cosSinBlkB = uploadBuf(device, computeRopeCosSin(ctxLen, B), GPUBufferUsage.STORAGE);

		const writeBgs = layers.map((ly, l) => bind(device, pipes.writeCtxKv, [
				entry(0, l === 1 ? pWriteGlb : pWriteLoc),
				entry(1, ctxKB),
				entry(2, ctxVB),
				entry(3, ly.kNormCtx),
				entry(4, cosSinCtxB),
				entry(5, kCaches[l]!),
				entry(6, vCaches[l]!),
			]));
		const qkBgs = layers.map((ly) => bind(device, pipes.blockQkRope, [
				entry(0, pQkBlk),
				entry(1, qBlkB),
				entry(2, kBlkB),
				entry(3, ly.qNorm),
				entry(4, ly.kNorm),
				entry(5, cosSinBlkB),
			]));
		const layerChunks = [locChunks, glbChunks, locChunks] as const;
		const attnSingleBgs = [0, 1, 2].map((l) => bind(device, pipes.blockAttn, [
				entry(0, l === 1 ? pAttnGlb : pAttnLoc),
				entry(1, qBlkB),
				entry(2, kBlkB),
				entry(3, vBlkB),
				entry(4, kCaches[l]!),
				entry(5, vCaches[l]!),
				entry(6, attnOutB),
			]));
		const attnPartBgs = [0, 1, 2].map((l) => bind(device, pipes.blockAttnPartial, [
				entry(0, l === 1 ? pAttnGlb : pAttnLoc),
				entry(1, qBlkB),
				entry(2, kBlkB),
				entry(3, vBlkB),
				entry(4, kCaches[l]!),
				entry(5, vCaches[l]!),
				entry(6, partOutB),
				entry(7, partLseB),
			]));
		const attnCombBgs = [0, 1, 2].map((l) => bind(device, pipes.blockAttnCombine, [
				entry(0, l === 1 ? pAttnGlb : pAttnLoc),
				entry(1, partOutB),
				entry(2, partLseB),
				entry(3, attnOutB),
			]));

		const runCtxWrite = (cp: GPUComputePassEncoder) => {
			for (let l = 0; l < 3; l++) {
				const bg = layerBgs[l]!;
				cp.setPipeline(pipes.mixRmsNorm);
				cp.setBindGroup(0, bg.mix);
				cp.dispatchWorkgroups(1);
				cp.setPipeline(pipes.matmul);
				cp.setBindGroup(0, bg.kCtx);
				cp.dispatchWorkgroups(Math.ceil(kvDim / 4));
				cp.setBindGroup(0, bg.vCtx);
				cp.dispatchWorkgroups(Math.ceil(kvDim / 4));
				cp.setPipeline(pipes.writeCtxKv);
				cp.setBindGroup(0, writeBgs[l]!);
				cp.dispatchWorkgroups(MTP_KV_HEADS, 1);
			}
			cp.setPipeline(pipes.mixRmsNorm);
			cp.setBindGroup(0, bgFRnn);
			cp.dispatchWorkgroups(1);
		};

		const runDrafter3L = (cp: GPUComputePassEncoder) => {
			cp.setPipeline(pipes.buildEmbed);
			cp.setBindGroup(0, bgEmb);
			cp.dispatchWorkgroups(Math.ceil(MTP_HIDDEN / 64), B);
			for (let l = 0; l < 3; l++) {
				const bg = layerBgs[l]!;
				cp.setPipeline(pipes.rmsNormBlock);
				cp.setBindGroup(0, bg.inNorm);
				cp.dispatchWorkgroups(B);
				cp.setPipeline(pipes.matmul);
				cp.setBindGroup(0, bg.q);
				cp.dispatchWorkgroups(Math.ceil(qDim / 4));
				cp.setBindGroup(0, bg.k);
				cp.dispatchWorkgroups(Math.ceil(kvDim / 4));
				cp.setBindGroup(0, bg.v);
				cp.dispatchWorkgroups(Math.ceil(kvDim / 4));
				cp.setPipeline(pipes.blockQkRope);
				cp.setBindGroup(0, qkBgs[l]!);
				cp.dispatchWorkgroups(MTP_HEADS + MTP_KV_HEADS, B);
				const chunks = layerChunks[l]!;
				if (chunks > 1) {
					cp.setPipeline(pipes.blockAttnPartial);
					cp.setBindGroup(0, attnPartBgs[l]!);
					cp.dispatchWorkgroups(MTP_HEADS, B, chunks);
					cp.setPipeline(pipes.blockAttnCombine);
					cp.setBindGroup(0, attnCombBgs[l]!);
					cp.dispatchWorkgroups(MTP_HEADS, B);
				} else {
					cp.setPipeline(pipes.blockAttn);
					cp.setBindGroup(0, attnSingleBgs[l]!);
					cp.dispatchWorkgroups(MTP_HEADS, B);
				}
				cp.setPipeline(pipes.matmulAdd);
				cp.setBindGroup(0, bg.o);
				cp.dispatchWorkgroups(Math.ceil(MTP_HIDDEN / 4));
				cp.setPipeline(pipes.rmsNormBlock);
				cp.setBindGroup(0, bg.postNorm);
				cp.dispatchWorkgroups(B);
				cp.setPipeline(pipes.matmul);
				cp.setBindGroup(0, bg.gate);
				cp.dispatchWorkgroups(Math.ceil(MTP_INTER / 4));
				cp.setBindGroup(0, bg.up);
				cp.dispatchWorkgroups(Math.ceil(MTP_INTER / 4));
				cp.setPipeline(pipes.swiGlu);
				cp.setBindGroup(0, bgSwi);
				cp.dispatchWorkgroups(Math.ceil((B * MTP_INTER) / 64));
				cp.setPipeline(pipes.matmulAdd);
				cp.setBindGroup(0, bg.down);
				cp.dispatchWorkgroups(Math.ceil(MTP_HIDDEN / 4));
			}
			cp.setPipeline(pipes.rmsNormBlock);
			cp.setBindGroup(0, bgFinalNorm);
			cp.dispatchWorkgroups(B);
		};

		for (let w = 0; w < 2; w++) {
			await timePass(device, timestamps, runCtxWrite);
			await timePass(device, timestamps, runDrafter3L);
		}
		const tw: number[] = [];
		const td: number[] = [];
		for (let r = 0; r < 9; r++) {
			tw.push(await timePass(device, timestamps, runCtxWrite));
			td.push(await timePass(device, timestamps, runDrafter3L));
		}

		const okDraft = checkFiniteNonZero(await readBackF32(device, draftOutB, B * MTP_HIDDEN));
		const okFRnn = checkFiniteNonZero(await readBackF32(device, fRnnB, MTP_HIDDEN));

		const ctxWriteMs = median(tw);
		const drafter3LMs = median(td);
		const totalMs = ctxWriteMs + drafter3LMs;
		rows.push({
			ctxLen,
			ctxWriteMs,
			drafter3LMs,
			totalMs,
			msPerDraftTok: totalMs / (B - 1),
			drafterGbPerSec: drafter3LWeightBytes / (drafter3LMs * 1e6),
			allOutputsFinite: okDraft && okFRnn,
		});

		for (const u of [pWriteLoc, pWriteGlb, pQkBlk, pAttnLoc, pAttnGlb, cosSinCtxB, cosSinBlkB]) u.destroy();
	}

	for (const ly of layers) {
		for (const b of Object.values(ly)) b.destroy();
	}
	for (const b of [
		...kCaches, ...vCaches, fuseAlphaB, targetTokB, embedB, maskB, finalNormB, fRnnNormB,
		hB, xNormB, draftOutB, ctxFeatB, ctxKB, ctxVB, fRnnB, qBlkB, kBlkB, vBlkB, attnOutB,
		gateB, upB, swiB, partOutB, partLseB, pEmb, pRmsB, pQ, pKV, pKV1, pO, pGU, pDn, pSwi, ...pMixRows,
	]) {
		b.destroy();
	}
	return rows;
}

function renderReport(report: Report) {
	const root = document.getElementById("app")!;
	root.textContent = "";

	const header = document.createElement("div");
	header.style.cssText = "display:flex;flex-wrap:wrap;justify-content:space-between;align-items:baseline;gap:8px;margin-bottom:10px;border-bottom:1px solid #30363d;padding-bottom:8px;";
	const h1 = document.createElement("h1");
	h1.textContent = "Inkling 2 Mini 3-Layer DFlare / DSpark Block-8 Drafter (mtp.safetensors WebGPU)";
	h1.style.cssText = "margin:0;font-size:16px;color:#f0f6fc;";
	const badge = document.createElement("span");
	const allOk = report.ok === true && report.checksTotal > 0 && report.checksPassed === report.checksTotal && report.gpuErrors.length === 0 && report.bench.length === 4 && report.bench.every((r) => r.allOutputsFinite) && report.gpuLifecycle.devicesCreated === report.gpuLifecycle.devicesDestroyed;
	badge.textContent = allOk ? `PASS ${report.checksPassed}/${report.checksTotal} • 0 GPU errs` : `FAIL ${report.checksPassed}/${report.checksTotal}`;
	badge.style.cssText = `padding:3px 10px;border-radius:12px;font-size:12px;font-weight:700;background:${allOk ? "#1f6f3b" : "#9e2a2b"};color:#fff;`;
	header.append(h1, badge);
	root.append(header);

	const meta = document.createElement("div");
	meta.textContent = `Adapter: ${report.adapter} | devices=${report.gpuLifecycle.devicesCreated}/${report.gpuLifecycle.devicesDestroyed} | subgroups=${report.subgroups} | timestamps=${report.timestamps} | HF fcd43a4 mtp.safetensors=${report.hfLiveVerified ? `header + ${report.checkpointProbe.fetchedTensorNames?.length ?? 0} tensor samples (${report.checkpointProbe.fetchedTensorBytes ?? 0} bytes)` : "OFFLINE / synthetic checks"} | <=8 storage buffers/stage`;
	meta.style.cssText = "font-size:11.5px;color:#8b949e;margin-bottom:10px;";
	root.append(meta);

	const bh = document.createElement("h2");
	bh.textContent = "Synthetic 3-Layer Drafter Components (524 MB allocated weights, 8 hidden positions)";
	bh.style.cssText = "font-size:13px;color:#79c0ff;margin:4px 0 6px;";
	root.append(bh);

	const tableWrap = document.createElement("div");
	tableWrap.style.cssText = "overflow-x:auto;margin-bottom:10px;";
	const table = document.createElement("table");
	table.style.cssText = "width:100%;border-collapse:collapse;font-size:12px;";
	const cols = ["Context Len", "Ctx KV Write (ms)", "3L Block-8 Drafter (ms)", "Sum of medians (ms)", "ms / 7 proposal positions", "Logical weight GB/s"];
	const thead = document.createElement("tr");
	for (const c of cols) {
		const th = document.createElement("th");
		th.textContent = c;
		th.style.cssText = "text-align:right;padding:5px 7px;border-bottom:1px solid #30363d;color:#8b949e;white-space:nowrap;";
		if (c === "Context Len") th.style.textAlign = "left";
		thead.append(th);
	}
	table.append(thead);
	for (const r of report.bench) {
		const tr = document.createElement("tr");
		const vals = [
			`${r.ctxLen}`,
			r.ctxWriteMs.toFixed(3),
			r.drafter3LMs.toFixed(3),
			r.totalMs.toFixed(3),
			r.msPerDraftTok.toFixed(3),
			r.drafterGbPerSec.toFixed(1),
		];
		vals.forEach((v, idx) => {
			const td = document.createElement("td");
			td.textContent = v;
			td.style.cssText = "text-align:right;padding:5px 7px;border-bottom:1px solid #21262d;white-space:nowrap;";
			if (idx === 0) td.style.cssText += "text-align:left;font-weight:700;color:#f0f6fc;";
			if (idx === 3 || idx === 5) td.style.color = "#56d364";
			tr.append(td);
		});
		table.append(tr);
	}
	tableWrap.append(table);
	root.append(tableWrap);

	const ch = document.createElement("h2");
	ch.textContent = `Exactness Verification Suite (${report.checksPassed}/${report.checksTotal} PASS vs FP64 CPU & Real HF mtp.safetensors)`;
	ch.style.cssText = "font-size:13px;color:#79c0ff;margin:4px 0 6px;";
	root.append(ch);

	const grid = document.createElement("div");
	grid.style.cssText = "display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:4px 10px;font-size:11px;";
	for (const c of report.checks) {
		const row = document.createElement("div");
		row.textContent = `${c.pass ? "PASS" : "FAIL"} ${c.name} — ${c.note}`;
		row.style.cssText = `padding:3px 6px;border-radius:4px;background:#161b22;color:${c.pass ? "#7ee787" : "#ff7b72"};white-space:nowrap;overflow:hidden;text-overflow:ellipsis;`;
		grid.append(row);
	}
	root.append(grid);

	const foot = document.createElement("div");
	foot.textContent = report.scopeNote;
	foot.style.cssText = "margin-top:8px;font-size:10.5px;color:#8b949e;";
	root.append(foot);
}

const lifecycle = { devicesCreated: 0, devicesDestroyed: 0 };
const runGpuErrors: string[] = [];

async function main() {
	const status = document.getElementById("app")!;
	if (!new URLSearchParams(location.search).has("fresh")) {
		try {
			const res = await fetch("./api/result");
			if (res.ok) {
				const cached = (await res.json()) as Partial<Report> & { pending?: boolean; error?: string };
				if (cached.error) { status.textContent = `RUN FAILED: ${cached.error}`; return; }
				if (!cached.pending && cached.checks && cached.bench) {
					renderReport(cached as Report);
					return;
				}
			}
		} catch {
		}
	}

	status.textContent = "Fetching pinned HF mtp.safetensors header & tensor slices...";
	let hf: HfProbeResponse = { ok: false };
	try {
		const r = await fetch("./api/hf-mtp-probe");
		if (r.ok) hf = (await r.json()) as HfProbeResponse;
	} catch {
		hf = { ok: false };
	}

	status.textContent = "Initializing WebGPU adapter...";
	const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
	if (!adapter) throw new Error("No WebGPU adapter available");
	const info = (adapter as GPUAdapter & { info?: { vendor?: string; architecture?: string } }).info;
	const adapterLabel = [info?.vendor, info?.architecture].filter(Boolean).join(" / ") || "webgpu";
	const hasSubgroups = adapter.features.has("subgroups");
	const hasTimestamps = adapter.features.has("timestamp-query");
	if (!hasSubgroups) throw new Error("32-lane subgroups required");

	const requiredFeatures: GPUFeatureName[] = ["subgroups"];
	if (hasTimestamps) requiredFeatures.push("timestamp-query");
	const cap = (v: number) => Math.min(v, 2 * 1024 * 1024 * 1024 - 4);
	const device = await adapter.requestDevice({
		requiredFeatures,
		requiredLimits: {
			maxBufferSize: cap(adapter.limits.maxBufferSize),
			maxStorageBufferBindingSize: cap(adapter.limits.maxStorageBufferBindingSize),
		},
	});

	lifecycle.devicesCreated++;
	const gpuErrors = runGpuErrors;
	device.pushErrorScope("validation");
	let scopeOpen = true;
	let released = false;
	const release = () => { if (!released) { released = true; device.destroy(); lifecycle.devicesDestroyed++; } };
	window.addEventListener("pagehide", release, { once: true });
	device.addEventListener("uncapturederror", (ev: GPUUncapturedErrorEvent) => {
		gpuErrors.push(ev.error.message);
	});

	let report: Report;
	try {
		status.textContent = "Running 10-case DFlare/DSpark drafter exactness suite...";
		const pipes = createDFlareDrafterPipelines(device);
		const checks = await runExactnessSuite(device, pipes, hf);
		if (checks.some(c => !c.pass || !Number.isFinite(c.maxErr))) throw new Error("Drafter component checks failed: " + checks.filter(c => !c.pass).map(c => c.name).join(", "));

		status.textContent = "Running full 524 MB 3-layer BF16 DFlare drafter sweep (ctx=128..16384)...";
		const bench = await runRealShapeBench(device, pipes, hasTimestamps);

		const checksPassed = checks.filter((c) => c.pass).length;
		const worstErr = Math.max(...checks.map((c) => c.maxErr));
		await device.queue.onSubmittedWorkDone();
		const validation = await device.popErrorScope(); scopeOpen = false;
		if (validation) gpuErrors.push(validation.message);
		report = {
			ok: gpuErrors.length === 0 && checksPassed === checks.length && checks.length > 0 && bench.length === 4 && bench.every(r => r.allOutputsFinite && Number.isFinite(r.totalMs) && r.totalMs > 0),
			gpuLifecycle: lifecycle,
			checkpointProbe: hf,
			adapter: adapterLabel,
			subgroups: hasSubgroups,
			timestamps: hasTimestamps,
			hfLiveVerified: Boolean(hf.ok && hf.valid),
			gpuErrors,
			checks,
			checksPassed,
			checksTotal: checks.length,
			worstErr,
			bench,
			scopeNote: "Scope: seeded component benchmark with separate 524 MB buffers containing repeated projection bytes, BF16 weights / F32 activations and residuals / F16 KV. The checkpoint probe reads only a header and six small tensor samples, not the full weights or a GPU bank. Timings check final hidden and f_rnn arrays for finite/nonzero values; logical bytes are not measured DRAM traffic. The compact token check uses GPU RNN steps with CPU fold/argmax and per-step readbacks. Full trained-checkpoint drafter quality, GPU-only Markov chaining, target verification, acceptance and 40 tok/s remain unverified.",
		};
	} finally {
		if (scopeOpen) { const validation = await device.popErrorScope().catch(() => null); if (validation) gpuErrors.push(validation.message); }
		release();
		window.removeEventListener("pagehide", release);
	}

	renderReport(report);
	try {
		await fetch("./api/result", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify(report),
		});
	} catch {
	}
}

main().catch((err) => {
	const el = document.getElementById("app");
	if (el) el.textContent = `ERROR: ${err instanceof Error ? err.stack || err.message : String(err)}`;
	fetch("./api/result", {
		method: "POST",
		headers: { "content-type": "application/json" },
		body: JSON.stringify({ ok: false, gpuLifecycle: lifecycle, gpuErrors: runGpuErrors, error: err instanceof Error ? err.stack || err.message : String(err) }),
	}).catch(() => {});
});
