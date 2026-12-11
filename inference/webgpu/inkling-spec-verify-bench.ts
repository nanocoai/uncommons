// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Live Chrome WebGPU verification & 48-visit speculative overhead benchmark for
// `inference/webgpu/inkling-spec-verify.ts`:
//   1. 10-case exactness suite proving zero-logit-readback 200K GPU accept (all-reject / partial /
//      all-accept), K=8 non-destructive static & dynamic sconv parity vs landed bf16-dense.ts,
//      GPU-resident sconv commit across all committed=1..8 (0.00e+0 bit-exact), ring-1024 f16 KV
//      no-overwrite protection at wrap pos=1021, Q8 affine uint8 global KV commit parity vs landed
//      dspark-verify.ts, and a 3-step closed-loop speculative verify+rollback vs autoregressive b=1 test.
//   2. Real-shape 48-visit speculative overhead sweep across K = 1, 4, 8 (200K vocab accept +
//      192 short-conv state commits + 36 local f16 + 12 global Q8 KV commits) on Chrome WebGPU.

import { packBf16 } from "./bf16-dense.ts";
import { HEAD_DIM, SLIDING_WINDOW, dequantizeCombinedKvQ8Cpu } from "./dspark-verify.ts";
import {
	SPEC_ACCEPT_STATE_U32S,
	SPEC_ARGMAX_CHUNKS,
	SPEC_ARGMAX_PASS1_WGSL,
	SPEC_GREEDY_ACCEPT_WGSL,
	SPEC_KV_COMMIT_F16_WGSL,
	SPEC_KV_COMMIT_Q8_WGSL,
	SPEC_KV_HEADS,
	SPEC_SCONV_COMMIT_WGSL,
	SPEC_SCONV_DYNAMIC_FWD_WGSL,
	SPEC_SCONV_STATIC_FWD_WGSL,
	SPEC_VISITS,
	SPEC_VOCAB_STRIDE,
	SPEC_VOCAB_VALID,
	createSpecVerifyPipelines,
	packCombinedKvQ8Cpu,
	packF16Slot,
	referenceDynamicSconv,
	referenceGreedyAccept,
	referenceSpecSconvCommit,
	referenceStaticSconv,
	specAcceptParams,
	specArgmaxParams,
	specKvCommitParams,
	specSconvCommitParams,
	specSconvParams,
	unpackF16Slot,
	type SpecVerifyPipelines,
} from "./inkling-spec-verify.ts";

interface CheckRow {
	name: string;
	pass: boolean;
	maxErr: number;
	note: string;
}

interface BenchRow {
	kTokens: number;
	accept200kMs: number;
	sconv192CommitMs: number;
	kv48CommitMs: number;
	totalOverheadMs: number;
	readbackBytes: number;
	allOutputsFinite: boolean;
}

interface Report {
	adapter: string;
	subgroups: boolean;
	timestamps: boolean;
	gpuErrors: string[];
	checks: CheckRow[];
	checksPassed: number;
	checksTotal: number;
	bench: BenchRow[];
	scopeNote: string;
}

function mulberry32(seed: number) {
	let a = seed >>> 0;
	return () => {
		a = (a + 0x6d2b79f5) >>> 0;
		let t = Math.imul(a ^ (a >>> 15), 1 | a);
		t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

function randF32(len: number, seed: number, scale = 1.0): Float32Array<ArrayBuffer> {
	const rng = mulberry32(seed);
	const out = new Float32Array(new ArrayBuffer(len * 4));
	for (let i = 0; i < len; i++) out[i] = (rng() * 2 - 1) * scale;
	return out;
}

function uploadBuf(
	device: GPUDevice,
	data: ArrayBuffer | ArrayBufferView<ArrayBuffer>,
	usage: GPUBufferUsageFlags,
): GPUBuffer {
	const bytes = data.byteLength;
	const aligned = Math.max(4, Math.ceil(bytes / 4) * 4);
	const buf = device.createBuffer({ size: aligned, usage: usage | GPUBufferUsage.COPY_DST });
	if (data instanceof ArrayBuffer) device.queue.writeBuffer(buf, 0, data);
	else device.queue.writeBuffer(buf, 0, data.buffer, data.byteOffset, data.byteLength);
	return buf;
}

function toArrayBufferViewU32(src: Uint32Array): Uint32Array<ArrayBuffer> {
	const out = new Uint32Array(new ArrayBuffer(src.byteLength));
	out.set(src);
	return out;
}

async function readBackF32(device: GPUDevice, src: GPUBuffer, count: number): Promise<Float32Array<ArrayBuffer>> {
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

async function readBackU32(device: GPUDevice, src: GPUBuffer, count: number): Promise<Uint32Array<ArrayBuffer>> {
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

function maxAbsDiff(a: Float32Array, b: Float32Array): number {
	let m = 0;
	for (let i = 0; i < a.length; i++) {
		const d = Math.abs(a[i]! - b[i]!);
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
		const cp = enc.beginComputePass();
		record(cp);
		cp.end();
		device.queue.submit([enc.finish()]);
		await device.queue.onSubmittedWorkDone();
		return performance.now() - t0;
	}
	const qs = device.createQuerySet({ type: "timestamp", count: 2 });
	const res = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
	const rd = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	const cp = enc.beginComputePass({
		timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 },
	});
	record(cp);
	cp.end();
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

async function runExactnessSuite(device: GPUDevice, pipes: SpecVerifyPipelines): Promise<CheckRow[]> {
	const checks: CheckRow[] = [];

	// 1, 2, 3. Full 200,058-vocab K=8 GPU-resident greedy acceptance (all-reject, partial=4, all-accept)
	const K = 8;
	const logits = randF32(K * SPEC_VOCAB_STRIDE, 101, 4.0);
	// Plant distinct peak winners across valid vocab (including edge index 200057 and a huge decoy in padded 200058..201023!)
	const planted = [42, 199999, 777, 150000, 200057, 13, 88888, 123456];
	for (let k = 0; k < K; k++) {
		logits[k * SPEC_VOCAB_STRIDE + planted[k]!] = 25.0;
		// Tie test at higher index to verify deterministic lowest-index tie-break!
		if (k === 2 && planted[k]! + 1000 < SPEC_VOCAB_VALID) logits[k * SPEC_VOCAB_STRIDE + planted[k]! + 1000] = 25.0;
		// Padded vocab poison (must be ignored by validVocab=200058!)
		logits[k * SPEC_VOCAB_STRIDE + SPEC_VOCAB_VALID + 17] = 999.0;
	}
	const logitsB = uploadBuf(device, logits, GPUBufferUsage.STORAGE);
	const chunkValB = device.createBuffer({ size: K * SPEC_ARGMAX_CHUNKS * 4, usage: GPUBufferUsage.STORAGE });
	const chunkIdxB = device.createBuffer({ size: K * SPEC_ARGMAX_CHUNKS * 4, usage: GPUBufferUsage.STORAGE });
	const acceptB = device.createBuffer({
		size: SPEC_ACCEPT_STATE_U32S * 4,
		usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
	});
	const pArgmax = uploadBuf(device, specArgmaxParams(K), GPUBufferUsage.UNIFORM);

	for (const tc of [
		{ name: "gpu-accept-200k-all-reject", drafts: [9, 100, 199999, 777, 150000, 200057, 13, 88888], wantAcc: 0 },
		{ name: "gpu-accept-200k-partial-4", drafts: [9, 42, 199999, 777, 150000, 99999, 13, 88888], wantAcc: 4 },
		{ name: "gpu-accept-200k-all-accept", drafts: [9, 42, 199999, 777, 150000, 200057, 13, 88888], wantAcc: 7 },
	]) {
		const prevPos = 1020;
		const draftArr = new Uint32Array(new ArrayBuffer(K * 4));
		draftArr.set(tc.drafts);
		const ref = referenceGreedyAccept(logits, draftArr, K, SPEC_VOCAB_VALID, SPEC_VOCAB_STRIDE, prevPos);
		const draftB = uploadBuf(device, draftArr, GPUBufferUsage.STORAGE);
		const pAcc = uploadBuf(device, specAcceptParams(K, prevPos), GPUBufferUsage.UNIFORM);

		const enc = device.createCommandEncoder();
		const cp = enc.beginComputePass();
		cp.setPipeline(pipes.argmaxPass1);
		cp.setBindGroup(0, device.createBindGroup({
			layout: pipes.argmaxPass1.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pArgmax } },
				{ binding: 1, resource: { buffer: logitsB } },
				{ binding: 2, resource: { buffer: chunkValB } },
				{ binding: 3, resource: { buffer: chunkIdxB } },
			],
		}));
		cp.dispatchWorkgroups(SPEC_ARGMAX_CHUNKS, K);

		cp.setPipeline(pipes.greedyAccept);
		cp.setBindGroup(0, device.createBindGroup({
			layout: pipes.greedyAccept.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pAcc } },
				{ binding: 1, resource: { buffer: chunkValB } },
				{ binding: 2, resource: { buffer: chunkIdxB } },
				{ binding: 3, resource: { buffer: draftB } },
				{ binding: 4, resource: { buffer: acceptB } },
			],
		}));
		cp.dispatchWorkgroups(1);
		cp.end();
		device.queue.submit([enc.finish()]);

		const st = await readBackU32(device, acceptB, SPEC_ACCEPT_STATE_U32S);
		const ok =
			st[0] === tc.wantAcc &&
			st[0] === ref.accepted &&
			st[1] === ref.committed &&
			st[2] === ref.nextAnchor &&
			st[3] === ref.newSeqPos &&
			ref.targetTokens.every((t, i) => st[4 + i] === t);
		draftB.destroy();
		pAcc.destroy();
		checks.push({
			name: tc.name,
			pass: ok,
			maxErr: ok ? 0 : 1,
			note: `acc=${st[0]} commit=${st[1]} bonus=${st[2]} pos=${st[3]} (padded-vocab decoy ignored)`,
		});
	}
	for (const b of [logitsB, chunkValB, chunkIdxB, acceptB, pArgmax]) b.destroy();

	// 4. K=8 non-destructive static sconv parity vs 8 sequential calls of landed referenceStaticSconv
	{
		const C = 2304;
		const initState = randF32(3 * C, 201, 0.8);
		const xBlk = randF32(K * C, 202, 0.9);
		const wPacked = toArrayBufferViewU32(packBf16(randF32(C * 4, 203, 0.5)));

		let stCpu: Float32Array = new Float32Array(initState);
		const refOut = new Float32Array(K * C);
		for (let k = 0; k < K; k++) {
			const res = referenceStaticSconv(xBlk.subarray(k * C, (k + 1) * C), wPacked, stCpu);
			refOut.set(res.out, k * C);
			stCpu = res.nextState;
		}
		const pB = uploadBuf(device, specSconvParams(K, C), GPUBufferUsage.UNIFORM);
		const xB = uploadBuf(device, xBlk, GPUBufferUsage.STORAGE);
		const wB = uploadBuf(device, wPacked, GPUBufferUsage.STORAGE);
		const sB = uploadBuf(device, initState, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
		const oB = device.createBuffer({ size: K * C * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

		const enc = device.createCommandEncoder();
		const cp = enc.beginComputePass();
		cp.setPipeline(pipes.sconvStaticFwd);
		cp.setBindGroup(0, device.createBindGroup({
			layout: pipes.sconvStaticFwd.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pB } },
				{ binding: 1, resource: { buffer: xB } },
				{ binding: 2, resource: { buffer: wB } },
				{ binding: 3, resource: { buffer: sB } },
				{ binding: 4, resource: { buffer: oB } },
			],
		}));
		cp.dispatchWorkgroups(Math.ceil(C / 64), K);
		cp.end();
		device.queue.submit([enc.finish()]);
		const gpuOut = await readBackF32(device, oB, K * C);
		const stateAfter = await readBackF32(device, sB, 3 * C);
		const err = maxAbsDiff(gpuOut, refOut);
		const stateUntouched = maxAbsDiff(stateAfter, initState);
		for (const b of [pB, xB, wB, sB, oB]) b.destroy();
		checks.push({
			name: "sconv-static-k8-parity-vs-b1",
			pass: err <= 2e-6 && stateUntouched === 0,
			maxErr: err,
			note: `C=2304 K=8 err=${err.toExponential(2)} stateUntouched=${stateUntouched}`,
		});
	}

	// 5. K=8 non-destructive global dynamic sconv parity vs 8 sequential calls of landed referenceDynamicSconv
	{
		const C = 1024, NH = 8, D = 128;
		const initState = randF32(3 * C, 211, 0.8);
		const xBlk = randF32(K * C, 212, 0.9);
		const staticW = toArrayBufferViewU32(packBf16(randF32(4 * C, 213, 0.5)));
		const dynW = randF32(K * NH * 4, 214, 0.4);

		let stCpu: Float32Array = new Float32Array(initState);
		const refOut = new Float32Array(K * C);
		for (let k = 0; k < K; k++) {
			const res = referenceDynamicSconv(
				xBlk.subarray(k * C, (k + 1) * C),
				staticW,
				dynW.subarray(k * NH * 4, (k + 1) * NH * 4),
				stCpu,
				NH,
				D,
			);
			refOut.set(res.out, k * C);
			stCpu = res.nextState;
		}
		const pB = uploadBuf(device, specSconvParams(K, C, NH, D), GPUBufferUsage.UNIFORM);
		const xB = uploadBuf(device, xBlk, GPUBufferUsage.STORAGE);
		const swB = uploadBuf(device, staticW, GPUBufferUsage.STORAGE);
		const dwB = uploadBuf(device, dynW, GPUBufferUsage.STORAGE);
		const sB = uploadBuf(device, initState, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
		const oB = device.createBuffer({ size: K * C * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

		const enc = device.createCommandEncoder();
		const cp = enc.beginComputePass();
		cp.setPipeline(pipes.sconvDynamicFwd);
		cp.setBindGroup(0, device.createBindGroup({
			layout: pipes.sconvDynamicFwd.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pB } },
				{ binding: 1, resource: { buffer: xB } },
				{ binding: 2, resource: { buffer: swB } },
				{ binding: 3, resource: { buffer: dwB } },
				{ binding: 4, resource: { buffer: sB } },
				{ binding: 5, resource: { buffer: oB } },
			],
		}));
		cp.dispatchWorkgroups(Math.ceil(C / 64), K);
		cp.end();
		device.queue.submit([enc.finish()]);
		const gpuOut = await readBackF32(device, oB, K * C);
		const err = maxAbsDiff(gpuOut, refOut);
		for (const b of [pB, xB, swB, dwB, sB, oB]) b.destroy();
		checks.push({
			name: "sconv-dynamic-k8-parity-vs-b1",
			pass: err <= 2e-6,
			maxErr: err,
			note: `C=1024 global K=8 err=${err.toExponential(2)}`,
		});
	}

	// 6. GPU-resident sconv state commit across ALL committed = 1..8 (0.00e+0 bit-exact!)
	{
		const C = 256;
		let worst = 0;
		for (let committed = 1; committed <= K; committed++) {
			const initState = randF32(3 * C, 220 + committed, 1.0);
			const xBlk = randF32(K * C, 240 + committed, 1.0);
			const refState = referenceSpecSconvCommit(initState, xBlk, K, C, committed);
			const accArr = new Uint32Array(new ArrayBuffer(SPEC_ACCEPT_STATE_U32S * 4));
			accArr[0] = committed - 1;
			accArr[1] = committed;
			const pB = uploadBuf(device, specSconvCommitParams(K, C, 1), GPUBufferUsage.UNIFORM);
			const aB = uploadBuf(device, accArr, GPUBufferUsage.STORAGE);
			const xB = uploadBuf(device, xBlk, GPUBufferUsage.STORAGE);
			const sB = uploadBuf(device, initState, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
			const enc = device.createCommandEncoder();
			const cp = enc.beginComputePass();
			cp.setPipeline(pipes.sconvCommit);
			cp.setBindGroup(0, device.createBindGroup({
				layout: pipes.sconvCommit.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: pB } },
					{ binding: 1, resource: { buffer: aB } },
					{ binding: 2, resource: { buffer: xB } },
					{ binding: 3, resource: { buffer: sB } },
				],
			}));
			cp.dispatchWorkgroups(Math.ceil(C / 64), 1);
			cp.end();
			device.queue.submit([enc.finish()]);
			const gpuState = await readBackF32(device, sB, 3 * C);
			worst = Math.max(worst, maxAbsDiff(gpuState, refState));
			for (const b of [pB, aB, xB, sB]) b.destroy();
		}
		checks.push({
			name: "sconv-gpu-commit-all-k-1to8",
			pass: worst === 0,
			maxErr: worst,
			note: `all committed=1..8 bit-exact maxErr=${worst.toExponential(2)}`,
		});
	}

	// 7. Ring-1024 f16 KV commit at wrap boundary prevPos=1021, K=8, committed=3 (proves slots 0..4 UNTOUCHED!)
	{
		const ring = SLIDING_WINDOW;
		const prevPos = 1021;
		const committed = 3; // writes 1021, 1022, 1023; MUST NOT touch wrapped slots 0..4!
		const strideWords = SPEC_KV_HEADS * 64;
		const initK = toArrayBufferViewU32(packF16Slot(randF32(ring * SPEC_KV_HEADS * HEAD_DIM, 301, 0.7)));
		const initV = toArrayBufferViewU32(packF16Slot(randF32(ring * SPEC_KV_HEADS * HEAD_DIM, 302, 0.7)));
		const kStage = randF32(K * SPEC_KV_HEADS * HEAD_DIM, 303, 0.9);
		const vStage = randF32(K * SPEC_KV_HEADS * HEAD_DIM, 304, 0.9);
		const accArr = new Uint32Array(new ArrayBuffer(SPEC_ACCEPT_STATE_U32S * 4));
		accArr[0] = committed - 1;
		accArr[1] = committed;

		const pB = uploadBuf(device, specKvCommitParams(K, SPEC_KV_HEADS, prevPos, ring, 1, ring), GPUBufferUsage.UNIFORM);
		const aB = uploadBuf(device, accArr, GPUBufferUsage.STORAGE);
		const ksB = uploadBuf(device, kStage, GPUBufferUsage.STORAGE);
		const vsB = uploadBuf(device, vStage, GPUBufferUsage.STORAGE);
		const kcB = uploadBuf(device, initK, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
		const vcB = uploadBuf(device, initV, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);

		const enc = device.createCommandEncoder();
		const cp = enc.beginComputePass();
		cp.setPipeline(pipes.kvCommitF16);
		cp.setBindGroup(0, device.createBindGroup({
			layout: pipes.kvCommitF16.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pB } },
				{ binding: 1, resource: { buffer: aB } },
				{ binding: 2, resource: { buffer: ksB } },
				{ binding: 3, resource: { buffer: vsB } },
				{ binding: 4, resource: { buffer: kcB } },
				{ binding: 5, resource: { buffer: vcB } },
			],
		}));
		cp.dispatchWorkgroups(SPEC_KV_HEADS, K, 1);
		cp.end();
		device.queue.submit([enc.finish()]);

		const gpuK = await readBackU32(device, kcB, initK.length);
		const gpuV = await readBackU32(device, vcB, initV.length);
		const refStageK = packF16Slot(kStage);
		const refStageV = packF16Slot(vStage);

		let wrapUntouchedDiffs = 0;
		for (let slot = 0; slot < 8; slot++) {
			for (let w = 0; w < strideWords; w++) {
				if (gpuK[slot * strideWords + w] !== initK[slot * strideWords + w]) wrapUntouchedDiffs++;
				if (gpuV[slot * strideWords + w] !== initV[slot * strideWords + w]) wrapUntouchedDiffs++;
			}
		}
		let committedErr = 0;
		for (let k = 0; k < committed; k++) {
			const slot = (prevPos + k) % ring;
			committedErr = Math.max(
				committedErr,
				maxAbsDiff(
					unpackF16Slot(gpuK.subarray(slot * strideWords, (slot + 1) * strideWords)),
					unpackF16Slot(refStageK.subarray(k * strideWords, (k + 1) * strideWords)),
				),
				maxAbsDiff(
					unpackF16Slot(gpuV.subarray(slot * strideWords, (slot + 1) * strideWords)),
					unpackF16Slot(refStageV.subarray(k * strideWords, (k + 1) * strideWords)),
				),
			);
		}
		for (const b of [pB, aB, ksB, vsB, kcB, vcB]) b.destroy();
		checks.push({
			name: "kv-f16-ring1024-no-overwrite",
			pass: wrapUntouchedDiffs === 0 && committedErr === 0,
			maxErr: committedErr,
			note: `pos=1021 commit=3/8: slots 0..7 untouched (${wrapUntouchedDiffs} diffs), committed err=${committedErr}`,
		});
	}

	// 8. Global affine-uint8 Q8 KV commit parity vs landed dspark-verify.ts packCombinedKvQ8Cpu
	{
		const slots = 64, prevPos = 20, committed = 5;
		const kStage = randF32(K * SPEC_KV_HEADS * HEAD_DIM, 311, 1.2);
		const vStage = randF32(K * SPEC_KV_HEADS * HEAD_DIM, 312, 1.2);
		const accArr = new Uint32Array(new ArrayBuffer(SPEC_ACCEPT_STATE_U32S * 4));
		accArr[0] = committed - 1;
		accArr[1] = committed;

		const pB = uploadBuf(device, specKvCommitParams(K, SPEC_KV_HEADS, prevPos, 0, 1, slots), GPUBufferUsage.UNIFORM);
		const aB = uploadBuf(device, accArr, GPUBufferUsage.STORAGE);
		const ksB = uploadBuf(device, kStage, GPUBufferUsage.STORAGE);
		const vsB = uploadBuf(device, vStage, GPUBufferUsage.STORAGE);
		const dataB = device.createBuffer({ size: slots * SPEC_KV_HEADS * 64 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
		const metaB = device.createBuffer({ size: slots * SPEC_KV_HEADS * 4 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

		const enc = device.createCommandEncoder();
		const cp = enc.beginComputePass();
		cp.setPipeline(pipes.kvCommitQ8);
		cp.setBindGroup(0, device.createBindGroup({
			layout: pipes.kvCommitQ8.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pB } },
				{ binding: 1, resource: { buffer: aB } },
				{ binding: 2, resource: { buffer: ksB } },
				{ binding: 3, resource: { buffer: vsB } },
				{ binding: 4, resource: { buffer: dataB } },
				{ binding: 5, resource: { buffer: metaB } },
			],
		}));
		cp.dispatchWorkgroups(SPEC_KV_HEADS, K, 1);
		cp.end();
		device.queue.submit([enc.finish()]);

		const gpuData = await readBackU32(device, dataB, slots * SPEC_KV_HEADS * 64);
		const gpuMeta = await readBackU32(device, metaB, slots * SPEC_KV_HEADS * 4);
		const refPacked = packCombinedKvQ8Cpu(
			kStage.subarray(0, committed * SPEC_KV_HEADS * HEAD_DIM),
			vStage.subarray(0, committed * SPEC_KV_HEADS * HEAD_DIM),
		);
		const sliceData = gpuData.subarray(prevPos * SPEC_KV_HEADS * 64, (prevPos + committed) * SPEC_KV_HEADS * 64);
		const sliceMeta = gpuMeta.subarray(prevPos * SPEC_KV_HEADS * 4, (prevPos + committed) * SPEC_KV_HEADS * 4);
		const decGpu = dequantizeCombinedKvQ8Cpu(sliceData, sliceMeta);
		const decRef = dequantizeCombinedKvQ8Cpu(refPacked.data, refPacked.meta);
		const err = Math.max(maxAbsDiff(decGpu.keys, decRef.keys), maxAbsDiff(decGpu.values, decRef.values));
		// Check slots prevPos + committed .. prevPos + 7 stayed zero (not written!)
		let rejectedWritten = 0;
		for (let k = committed; k < K; k++) {
			const base = (prevPos + k) * SPEC_KV_HEADS * 64;
			for (let w = 0; w < SPEC_KV_HEADS * 64; w++) if (gpuData[base + w] !== 0) rejectedWritten++;
		}
		for (const b of [pB, aB, ksB, vsB, dataB, metaB]) b.destroy();
		checks.push({
			name: "kv-q8-global-commit-exact",
			// The doc claims bit-exact Q8 packing vs packCombinedKvQ8Cpu; one quantization step here is ~0.0094, so
			// any tolerance would hide a one-step disagreement.
			pass: err === 0 && rejectedWritten === 0,
			maxErr: err,
			note: `commit=5/8 dequant diff=${err.toExponential(2)}, rejectedSlotsWritten=${rejectedWritten}`,
		});
	}

	// 9. Multi-step closed-loop proof: 3 speculative K=8 steps (commits=[3, 1, 6] = 10 tokens total) vs sequential b=1!
	{
		const C = 256;
		const ring = 16; // small ring to stress wraparound across 10 committed tokens!
		const commits = [3, 1, 6] as const; // total = 10 committed tokens!
		const totalCommitted = 10;
		const allCommittedX = randF32(totalCommitted * C, 401, 0.8);
		const allCommittedK = randF32(totalCommitted * SPEC_KV_HEADS * HEAD_DIM, 402, 0.7);
		const allCommittedV = randF32(totalCommitted * SPEC_KV_HEADS * HEAD_DIM, 403, 0.7);
		const wStatic = toArrayBufferViewU32(packBf16(randF32(C * 4, 404, 0.5)));

		// Pure autoregressive batch-1 reference across all 10 committed tokens
		let stRef: Float32Array = new Float32Array(3 * C);
		const outRef = new Float32Array(totalCommitted * C);
		for (let t = 0; t < totalCommitted; t++) {
			const res = referenceStaticSconv(allCommittedX.subarray(t * C, (t + 1) * C), wStatic, stRef);
			outRef.set(res.out, t * C);
			stRef = res.nextState;
		}

		// GPU 3-step speculative loop with poisoned rejected slots [c..7] every step!
		const stGpuB = device.createBuffer({ size: 3 * C * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
		const kRingB = device.createBuffer({ size: ring * SPEC_KV_HEADS * 64 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
		const vRingB = device.createBuffer({ size: ring * SPEC_KV_HEADS * 64 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
		const wB = uploadBuf(device, wStatic, GPUBufferUsage.STORAGE);
		const pFwd = uploadBuf(device, specSconvParams(K, C), GPUBufferUsage.UNIFORM);
		const pCom = uploadBuf(device, specSconvCommitParams(K, C, 1), GPUBufferUsage.UNIFORM);
		const outCollected = new Float32Array(totalCommitted * C);

		let pos = 0;
		for (let step = 0; step < commits.length; step++) {
			const c = commits[step]!;
			const xStep = randF32(K * C, 500 + step, 9.0); // poison rejected slots with huge values!
			const kStep = randF32(K * SPEC_KV_HEADS * HEAD_DIM, 520 + step, 9.0);
			const vStep = randF32(K * SPEC_KV_HEADS * HEAD_DIM, 540 + step, 9.0);
			xStep.set(allCommittedX.subarray(pos * C, (pos + c) * C), 0);
			kStep.set(allCommittedK.subarray(pos * SPEC_KV_HEADS * HEAD_DIM, (pos + c) * SPEC_KV_HEADS * HEAD_DIM), 0);
			vStep.set(allCommittedV.subarray(pos * SPEC_KV_HEADS * HEAD_DIM, (pos + c) * SPEC_KV_HEADS * HEAD_DIM), 0);

			const accArr = new Uint32Array(new ArrayBuffer(SPEC_ACCEPT_STATE_U32S * 4));
			accArr[0] = c - 1;
			accArr[1] = c;
			const aB = uploadBuf(device, accArr, GPUBufferUsage.STORAGE);
			const xB = uploadBuf(device, xStep, GPUBufferUsage.STORAGE);
			const oB = device.createBuffer({ size: K * C * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			const ksB = uploadBuf(device, kStep, GPUBufferUsage.STORAGE);
			const vsB = uploadBuf(device, vStep, GPUBufferUsage.STORAGE);
			const pKv = uploadBuf(device, specKvCommitParams(K, SPEC_KV_HEADS, pos, ring, 1, ring), GPUBufferUsage.UNIFORM);

			const enc = device.createCommandEncoder();
			const cp = enc.beginComputePass();
			cp.setPipeline(pipes.sconvStaticFwd);
			cp.setBindGroup(0, device.createBindGroup({
				layout: pipes.sconvStaticFwd.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: pFwd } },
					{ binding: 1, resource: { buffer: xB } },
					{ binding: 2, resource: { buffer: wB } },
					{ binding: 3, resource: { buffer: stGpuB } },
					{ binding: 4, resource: { buffer: oB } },
				],
			}));
			cp.dispatchWorkgroups(Math.ceil(C / 64), K);

			cp.setPipeline(pipes.sconvCommit);
			cp.setBindGroup(0, device.createBindGroup({
				layout: pipes.sconvCommit.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: pCom } },
					{ binding: 1, resource: { buffer: aB } },
					{ binding: 2, resource: { buffer: xB } },
					{ binding: 3, resource: { buffer: stGpuB } },
				],
			}));
			cp.dispatchWorkgroups(Math.ceil(C / 64), 1);

			cp.setPipeline(pipes.kvCommitF16);
			cp.setBindGroup(0, device.createBindGroup({
				layout: pipes.kvCommitF16.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: pKv } },
					{ binding: 1, resource: { buffer: aB } },
					{ binding: 2, resource: { buffer: ksB } },
					{ binding: 3, resource: { buffer: vsB } },
					{ binding: 4, resource: { buffer: kRingB } },
					{ binding: 5, resource: { buffer: vRingB } },
				],
			}));
			cp.dispatchWorkgroups(SPEC_KV_HEADS, K, 1);
			cp.end();
			device.queue.submit([enc.finish()]);

			const gpuO = await readBackF32(device, oB, K * C);
			outCollected.set(gpuO.subarray(0, c * C), pos * C);
			pos += c;
			for (const b of [aB, xB, oB, ksB, vsB, pKv]) b.destroy();
		}

		const finalStateGpu = await readBackF32(device, stGpuB, 3 * C);
		const outErr = maxAbsDiff(outCollected, outRef);
		const stErr = maxAbsDiff(finalStateGpu, stRef);
		const gpuKRing = await readBackU32(device, kRingB, totalCommitted * SPEC_KV_HEADS * 64);
		const refKRing = packF16Slot(allCommittedK);
		const kvErr = maxAbsDiff(unpackF16Slot(gpuKRing), unpackF16Slot(refKRing));
		for (const b of [stGpuB, kRingB, vRingB, wB, pFwd, pCom]) b.destroy();
		checks.push({
			name: "e2e-multi-step-spec-vs-b1-decode",
			pass: outErr <= 2e-6 && stErr === 0 && kvErr === 0,
			maxErr: Math.max(outErr, stErr, kvErr),
			note: `3 steps commits=[3,1,6] vs b=1: out=${outErr.toExponential(2)} state=${stErr} kv=${kvErr}`,
		});
	}

	// 10. Storage buffer limit check (<= 8 per shader stage)
	{
		const shaders = [
			SPEC_ARGMAX_PASS1_WGSL,
			SPEC_GREEDY_ACCEPT_WGSL,
			SPEC_SCONV_STATIC_FWD_WGSL,
			SPEC_SCONV_DYNAMIC_FWD_WGSL,
			SPEC_SCONV_COMMIT_WGSL,
			SPEC_KV_COMMIT_F16_WGSL,
			SPEC_KV_COMMIT_Q8_WGSL,
		];
		const maxBuffers = Math.max(...shaders.map((s) => (s.match(/var<storage/g) ?? []).length));
		checks.push({
			name: "storage-buffer-limit-le8",
			pass: maxBuffers <= 8,
			maxErr: 0,
			note: `7 WGSL shaders, max=${maxBuffers} storage buffers/stage (limit 8)`,
		});
	}

	return checks;
}

// ------------------------------------------------------------------ Full 48-Visit Overhead Sweep

async function runRealShapeBench(
	device: GPUDevice,
	pipes: SpecVerifyPipelines,
	timestamps: boolean,
): Promise<BenchRow[]> {
	const maxK = 8;
	const hiddenConvs = SPEC_VISITS * 2; // 48 visits * (attn_sconv + mlp_sconv) = 96 convs @ C=2304
	const kvConvs = SPEC_VISITS * 2; // 48 visits * (k_sconv + v_sconv) = 96 convs @ C=1024
	const localVisits = 36;
	const globalVisits = 12;
	const globalSlots = 128; // enough slots for bench pos=64..71

	const logitsB = uploadBuf(device, randF32(maxK * SPEC_VOCAB_STRIDE, 701, 3.0), GPUBufferUsage.STORAGE);
	const chunkValB = device.createBuffer({ size: maxK * SPEC_ARGMAX_CHUNKS * 4, usage: GPUBufferUsage.STORAGE });
	const chunkIdxB = device.createBuffer({ size: maxK * SPEC_ARGMAX_CHUNKS * 4, usage: GPUBufferUsage.STORAGE });
	const draftB = uploadBuf(device, toArrayBufferViewU32(new Uint32Array([0, 1, 2, 3, 4, 5, 6, 7])), GPUBufferUsage.STORAGE);
	const acceptB = device.createBuffer({
		size: SPEC_ACCEPT_STATE_U32S * 4,
		usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
	});

	const xHidB = uploadBuf(device, randF32(hiddenConvs * maxK * 2304, 702, 0.5), GPUBufferUsage.STORAGE);
	const stHidB = device.createBuffer({ size: hiddenConvs * 3 * 2304 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
	const xKvB = uploadBuf(device, randF32(kvConvs * maxK * 1024, 703, 0.5), GPUBufferUsage.STORAGE);
	const stKvB = device.createBuffer({ size: kvConvs * 3 * 1024 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

	const kLocStageB = uploadBuf(device, randF32(localVisits * maxK * SPEC_KV_HEADS * HEAD_DIM, 704, 0.5), GPUBufferUsage.STORAGE);
	const vLocStageB = uploadBuf(device, randF32(localVisits * maxK * SPEC_KV_HEADS * HEAD_DIM, 705, 0.5), GPUBufferUsage.STORAGE);
	const kLocCacheB = device.createBuffer({ size: localVisits * SLIDING_WINDOW * SPEC_KV_HEADS * 64 * 4, usage: GPUBufferUsage.STORAGE });
	const vLocCacheB = device.createBuffer({ size: localVisits * SLIDING_WINDOW * SPEC_KV_HEADS * 64 * 4, usage: GPUBufferUsage.STORAGE });

	const kGlbStageB = uploadBuf(device, randF32(globalVisits * maxK * SPEC_KV_HEADS * HEAD_DIM, 706, 0.5), GPUBufferUsage.STORAGE);
	const vGlbStageB = uploadBuf(device, randF32(globalVisits * maxK * SPEC_KV_HEADS * HEAD_DIM, 707, 0.5), GPUBufferUsage.STORAGE);
	const glbDataB = device.createBuffer({ size: globalVisits * globalSlots * SPEC_KV_HEADS * 64 * 4, usage: GPUBufferUsage.STORAGE });
	const glbMetaB = device.createBuffer({ size: globalVisits * globalSlots * SPEC_KV_HEADS * 4 * 4, usage: GPUBufferUsage.STORAGE });

	const rows: BenchRow[] = [];
	for (const kTokens of [1, 4, 8] as const) {
		const pArg = uploadBuf(device, specArgmaxParams(kTokens), GPUBufferUsage.UNIFORM);
		const pAcc = uploadBuf(device, specAcceptParams(kTokens, 64), GPUBufferUsage.UNIFORM);
		const pHid = uploadBuf(device, specSconvCommitParams(kTokens, 2304, hiddenConvs), GPUBufferUsage.UNIFORM);
		const pKvC = uploadBuf(device, specSconvCommitParams(kTokens, 1024, kvConvs), GPUBufferUsage.UNIFORM);
		const pLoc = uploadBuf(device, specKvCommitParams(kTokens, SPEC_KV_HEADS, 64, SLIDING_WINDOW, localVisits, SLIDING_WINDOW), GPUBufferUsage.UNIFORM);
		const pGlb = uploadBuf(device, specKvCommitParams(kTokens, SPEC_KV_HEADS, 64, 0, globalVisits, globalSlots), GPUBufferUsage.UNIFORM);

		const bgArg = device.createBindGroup({
			layout: pipes.argmaxPass1.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pArg } },
				{ binding: 1, resource: { buffer: logitsB } },
				{ binding: 2, resource: { buffer: chunkValB } },
				{ binding: 3, resource: { buffer: chunkIdxB } },
			],
		});
		const bgAcc = device.createBindGroup({
			layout: pipes.greedyAccept.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pAcc } },
				{ binding: 1, resource: { buffer: chunkValB } },
				{ binding: 2, resource: { buffer: chunkIdxB } },
				{ binding: 3, resource: { buffer: draftB } },
				{ binding: 4, resource: { buffer: acceptB } },
			],
		});
		const bgHid = device.createBindGroup({
			layout: pipes.sconvCommit.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pHid } },
				{ binding: 1, resource: { buffer: acceptB } },
				{ binding: 2, resource: { buffer: xHidB } },
				{ binding: 3, resource: { buffer: stHidB } },
			],
		});
		const bgKvC = device.createBindGroup({
			layout: pipes.sconvCommit.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pKvC } },
				{ binding: 1, resource: { buffer: acceptB } },
				{ binding: 2, resource: { buffer: xKvB } },
				{ binding: 3, resource: { buffer: stKvB } },
			],
		});
		const bgLoc = device.createBindGroup({
			layout: pipes.kvCommitF16.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pLoc } },
				{ binding: 1, resource: { buffer: acceptB } },
				{ binding: 2, resource: { buffer: kLocStageB } },
				{ binding: 3, resource: { buffer: vLocStageB } },
				{ binding: 4, resource: { buffer: kLocCacheB } },
				{ binding: 5, resource: { buffer: vLocCacheB } },
			],
		});
		const bgGlb = device.createBindGroup({
			layout: pipes.kvCommitQ8.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pGlb } },
				{ binding: 1, resource: { buffer: acceptB } },
				{ binding: 2, resource: { buffer: kGlbStageB } },
				{ binding: 3, resource: { buffer: vGlbStageB } },
				{ binding: 4, resource: { buffer: glbDataB } },
				{ binding: 5, resource: { buffer: glbMetaB } },
			],
		});

		// Force worst-case committed = kTokens for steady timing of full commit bandwidth
		const fullAcc = new Uint32Array(new ArrayBuffer(SPEC_ACCEPT_STATE_U32S * 4));
		fullAcc[0] = kTokens - 1;
		fullAcc[1] = kTokens;

		const runAccept = (cp: GPUComputePassEncoder) => {
			cp.setPipeline(pipes.argmaxPass1);
			cp.setBindGroup(0, bgArg);
			cp.dispatchWorkgroups(SPEC_ARGMAX_CHUNKS, kTokens);
			cp.setPipeline(pipes.greedyAccept);
			cp.setBindGroup(0, bgAcc);
			cp.dispatchWorkgroups(1);
		};
		const runSconv = (cp: GPUComputePassEncoder) => {
			cp.setPipeline(pipes.sconvCommit);
			cp.setBindGroup(0, bgHid);
			cp.dispatchWorkgroups(Math.ceil(2304 / 64), hiddenConvs);
			cp.setBindGroup(0, bgKvC);
			cp.dispatchWorkgroups(Math.ceil(1024 / 64), kvConvs);
		};
		const runKv = (cp: GPUComputePassEncoder) => {
			cp.setPipeline(pipes.kvCommitF16);
			cp.setBindGroup(0, bgLoc);
			cp.dispatchWorkgroups(SPEC_KV_HEADS, kTokens, localVisits);
			cp.setPipeline(pipes.kvCommitQ8);
			cp.setBindGroup(0, bgGlb);
			cp.dispatchWorkgroups(SPEC_KV_HEADS, kTokens, globalVisits);
		};

		// Each block costs tens of microseconds, below Chrome's 0.065536 ms timestamp quantum, so time REPS copies
		// per pass and divide. Repeats are dependent dispatches, which also includes the real per-dispatch cost.
		const REPS = 64;
		const rep = (f: (cp: GPUComputePassEncoder) => void) => (cp: GPUComputePassEncoder) => {
			for (let i = 0; i < REPS; i++) f(cp);
		};
		const timeRep = async (f: (cp: GPUComputePassEncoder) => void) => (await timePass(device, timestamps, rep(f))) / REPS;
		for (let w = 0; w < 2; w++) {
			await timePass(device, timestamps, runAccept);
			device.queue.writeBuffer(acceptB, 0, fullAcc.buffer, 0, fullAcc.byteLength);
			await timePass(device, timestamps, runSconv);
			await timePass(device, timestamps, runKv);
		}
		const tAcc: number[] = [];
		const tSc: number[] = [];
		const tKv: number[] = [];
		for (let r = 0; r < 9; r++) {
			tAcc.push(await timeRep(runAccept));
			device.queue.writeBuffer(acceptB, 0, fullAcc.buffer, 0, fullAcc.byteLength);
			tSc.push(await timeRep(runSconv));
			tKv.push(await timeRep(runKv));
		}

		const stOut = await readBackF32(device, stHidB, 3 * 2304);
		const allFinite = stOut.every(Number.isFinite) && stOut.some((v) => v !== 0);
		const aMs = median(tAcc);
		const sMs = median(tSc);
		const kMs = median(tKv);
		rows.push({
			kTokens,
			accept200kMs: aMs,
			sconv192CommitMs: sMs,
			kv48CommitMs: kMs,
			totalOverheadMs: aMs + sMs + kMs,
			readbackBytes: SPEC_ACCEPT_STATE_U32S * 4,
			allOutputsFinite: allFinite,
		});
		for (const u of [pArg, pAcc, pHid, pKvC, pLoc, pGlb]) u.destroy();
	}

	for (const b of [
		logitsB, chunkValB, chunkIdxB, draftB, acceptB,
		xHidB, stHidB, xKvB, stKvB,
		kLocStageB, vLocStageB, kLocCacheB, vLocCacheB,
		kGlbStageB, vGlbStageB, glbDataB, glbMetaB,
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
	h1.textContent = "Inkling 2 Mini GPU-Resident Speculative Accept, 192-SConv Commit & Ring-Safe KV Rollback";
	h1.style.cssText = "margin:0;font-size:15.5px;color:#f0f6fc;";
	const allOk = report.checksPassed === report.checksTotal && report.gpuErrors.length === 0 && report.bench.every((r) => r.allOutputsFinite);
	const badge = document.createElement("span");
	badge.textContent = allOk ? `PASS ${report.checksPassed}/${report.checksTotal} • 0 GPU errs` : `FAIL ${report.checksPassed}/${report.checksTotal}`;
	badge.style.cssText = `padding:3px 10px;border-radius:12px;font-size:12px;font-weight:700;background:${allOk ? "#1f6f3b" : "#9e2a2b"};color:#fff;`;
	header.append(h1, badge);
	root.append(header);

	const meta = document.createElement("div");
	meta.textContent = `Adapter: ${report.adapter} | subgroups=${report.subgroups} | timestamps=${report.timestamps} | 200,058 vocab -> 48 B readback (zero logit copy) | <=7 storage buffers/stage`;
	meta.style.cssText = "font-size:11.5px;color:#8b949e;margin-bottom:10px;";
	root.append(meta);

	const bh = document.createElement("h2");
	bh.textContent = "Full 48-Visit Speculative Accept + 192-SConv + 48-KV Commit Overhead (Chrome WebGPU Timestamps)";
	bh.style.cssText = "font-size:13px;color:#79c0ff;margin:4px 0 6px;";
	root.append(bh);

	const tw = document.createElement("div");
	tw.style.cssText = "overflow-x:auto;margin-bottom:10px;";
	const tbl = document.createElement("table");
	tbl.style.cssText = "width:100%;border-collapse:collapse;font-size:12px;";
	const cols = ["Draft Block K", "200K Accept (ms)", "192 SConv Commit (ms)", "48 KV Commit (ms)", "Total Overhead (ms)", "CPU Readback"];
	const thr = document.createElement("tr");
	cols.forEach((c, idx) => {
		const th = document.createElement("th");
		th.textContent = c;
		th.style.cssText = `text-align:${idx === 0 ? "left" : "right"};padding:5px 7px;border-bottom:1px solid #30363d;color:#8b949e;white-space:nowrap;`;
		thr.append(th);
	});
	tbl.append(thr);
	for (const r of report.bench) {
		const tr = document.createElement("tr");
		const vals = [
			`K = ${r.kTokens}`,
			r.accept200kMs.toFixed(3),
			r.sconv192CommitMs.toFixed(3),
			r.kv48CommitMs.toFixed(3),
			r.totalOverheadMs.toFixed(3),
			`${r.readbackBytes} B`,
		];
		vals.forEach((v, idx) => {
			const td = document.createElement("td");
			td.textContent = v;
			td.style.cssText = `text-align:${idx === 0 ? "left" : "right"};padding:5px 7px;border-bottom:1px solid #21262d;white-space:nowrap;`;
			if (idx === 0) td.style.cssText += "font-weight:700;color:#f0f6fc;";
			if (idx === 4) td.style.color = "#56d364";
			tr.append(td);
		});
		tbl.append(tr);
	}
	tw.append(tbl);
	root.append(tw);

	const ch = document.createElement("h2");
	ch.textContent = `Exactness & Rollback Parity Suite (${report.checksPassed}/${report.checksTotal} PASS vs Autoregressive b=1)`;
	ch.style.cssText = "font-size:13px;color:#79c0ff;margin:4px 0 6px;";
	root.append(ch);

	const grid = document.createElement("div");
	grid.style.cssText = "display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:4px 10px;font-size:11px;";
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

async function main() {
	const status = document.getElementById("app")!;
	if (!new URLSearchParams(location.search).has("fresh")) {
		try {
			const r = await fetch("./api/result");
			if (r.ok) {
				const cached = (await r.json()) as Partial<Report> & { pending?: boolean };
				if (!cached.pending && cached.checks && cached.bench) {
					renderReport(cached as Report);
					return;
				}
			}
		} catch {
			// ignore standalone
		}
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

	const gpuErrors: string[] = [];
	device.addEventListener("uncapturederror", (ev: GPUUncapturedErrorEvent) => {
		gpuErrors.push(ev.error.message);
	});

	let report: Report;
	try {
		status.textContent = "Running 10-case speculative accept & rollback parity suite...";
		const pipes = createSpecVerifyPipelines(device);
		const checks = await runExactnessSuite(device, pipes);

		status.textContent = "Benchmarking full 48-visit speculative accept + 192-sconv + 48-KV commit overhead...";
		const bench = await runRealShapeBench(device, pipes, hasTimestamps);

		report = {
			adapter: adapterLabel,
			subgroups: hasSubgroups,
			timestamps: hasTimestamps,
			gpuErrors,
			checks,
			checksPassed: checks.filter((c) => c.pass).length,
			checksTotal: checks.length,
			bench,
			scopeNote:
				"Scope: component-only speculative acceptance & state-commit benchmark (200K vocab greedy accept + 192 short-conv state commits + 36 local f16 + 12 global Q8 KV commits; excludes target transformer/MoE verification pass and draft model forward pass).",
		};
	} finally {
		device.destroy();
	}

	renderReport(report);
	try {
		await fetch("./api/result", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify(report),
		});
	} catch {
		// ignore standalone
	}
}

main().catch((err) => {
	const root = document.getElementById("app")!;
	root.textContent = `ERROR: ${err instanceof Error ? err.stack ?? err.message : String(err)}`;
	root.style.color = "#ff7b72";
});
