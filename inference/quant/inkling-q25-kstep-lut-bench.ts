// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/quant/inkling-q25-kstep-lut-bench.ts
//
// Track B (`2b.12`) direct production verifier & paired Chrome 158 (`host_powermode=0`) ABBA
// benchmark comparing `createQ25KStepPipelines(..., { decodeMode: "lut_f32" })` (default) vs
// `createQ25KStepPipelines(..., { decodeMode: "poly" })` (retained control) from
// `inference/quant/inkling-mixed-moe-quant.ts`.

import {
	createQ25KStepPipelines,
	dequantizeQ25Cpu,
	q25KStepDims,
	quantizeQ25Cpu,
	type Q25KStepDecodeMode,
	type Q25PackedTensor,
} from "./inkling-mixed-moe-quant.ts";
import { reduceTokensUniform } from "../webgpu/nvfp4-grouped-moe.ts";
import {
	buildKStepMoePlan,
	KSTEP_EXPERT_TILE_BYTES,
	kstepDownWorkgroupsX,
	kstepGateUpWorkgroupsX,
	kstepPlanUniform,
	maxKStepTiles,
} from "../webgpu/nvfp4-kstep-moe.ts";
import { toF16Bits } from "../webgpu/q4.ts";

function makeRng(seed: number): () => number {
	let s = seed >>> 0 || 1;
	return () => {
		s ^= s << 13;
		s ^= s >>> 17;
		s ^= s << 5;
		return (s >>> 0) / 4294967296;
	};
}

function makeRngU32(seed: number): () => number {
	let s = seed >>> 0 || 1;
	return () => {
		s ^= s << 13;
		s ^= s >>> 17;
		s ^= s << 5;
		return s >>> 0;
	};
}

function ownedBuffer(view: ArrayBufferView): ArrayBuffer {
	const ab = new ArrayBuffer(view.byteLength);
	new Uint8Array(ab).set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
	return ab;
}

function uploadStorage(device: GPUDevice, view: ArrayBufferView, label: string): GPUBuffer {
	const buf = device.createBuffer({
		label,
		size: Math.max(16, (view.byteLength + 3) & ~3),
		usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
	});
	device.queue.writeBuffer(buf, 0, ownedBuffer(view));
	return buf;
}

function uploadUniform(device: GPUDevice, ab: ArrayBuffer, label: string): GPUBuffer {
	const buf = device.createBuffer({
		label,
		size: Math.max(16, (ab.byteLength + 15) & ~15),
		usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
	});
	device.queue.writeBuffer(buf, 0, ab);
	return buf;
}

async function readbackF32(device: GPUDevice, src: GPUBuffer, byteLength: number): Promise<Float32Array> {
	const stg = device.createBuffer({
		size: byteLength,
		usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
	});
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(src, 0, stg, 0, byteLength);
	device.queue.submit([enc.finish()]);
	const res = await Promise.allSettled([stg.mapAsync(GPUMapMode.READ)]);
	if (res[0]!.status === "rejected") {
		stg.destroy();
		throw res[0]!.reason;
	}
	try {
		return new Float32Array(stg.getMappedRange().slice(0));
	} finally {
		stg.unmap();
		stg.destroy();
	}
}

async function readbackU64(device: GPUDevice, src: GPUBuffer, count: number): Promise<BigUint64Array> {
	const stg = device.createBuffer({
		size: count * 8,
		usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
	});
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(src, 0, stg, 0, count * 8);
	device.queue.submit([enc.finish()]);
	const res = await Promise.allSettled([stg.mapAsync(GPUMapMode.READ)]);
	if (res[0]!.status === "rejected") {
		stg.destroy();
		throw res[0]!.reason;
	}
	try {
		return new BigUint64Array(stg.getMappedRange().slice(0));
	} finally {
		stg.unmap();
		stg.destroy();
	}
}

function referenceQ25KStepFfnCpu(
	x: Float32Array,
	w13: Q25PackedTensor,
	w2: Q25PackedTensor,
	routeIds: Uint32Array,
	routeWeights: Float32Array,
	numTokens: number,
	topK: number,
	gateCap = 4.0,
	upCap = 25.0,
): Float32Array {
	const dw13 = dequantizeQ25Cpu(w13);
	const dw2 = dequantizeQ25Cpu(w2);
	const hidden = w13.cols;
	const inter = w2.cols;
	const out = new Float32Array(numTokens * hidden);
	const mid = new Float64Array(inter);
	const softcap = (v: number, cap: number) =>
		cap > 0 ? cap * Math.tanh(Math.max(-20, Math.min(20, v / cap))) : v;

	for (let t = 0; t < numTokens; t++) {
		const xOff = t * hidden;
		const acc = new Float64Array(hidden);
		for (let s = 0; s < topK; s++) {
			const pair = t * topK + s;
			const e = routeIds[pair]!;
			const rw = routeWeights[pair]!;
			const w13Base = e * 2 * inter * hidden;
			for (let i = 0; i < inter; i++) {
				const gRow = w13Base + 2 * i * hidden;
				const uRow = gRow + hidden;
				let gs = 0;
				let us = 0;
				for (let h = 0; h < hidden; h++) {
					const xv = x[xOff + h]!;
					gs += dw13[gRow + h]! * xv;
					us += dw13[uRow + h]! * xv;
				}
				const sig = 1.0 / (1.0 + Math.exp(-gs));
				mid[i] = softcap(gs, gateCap) * sig * softcap(us, upCap);
			}
			const w2Base = e * hidden * inter;
			for (let h = 0; h < hidden; h++) {
				const dRow = w2Base + h * inter;
				let ds = 0;
				for (let i = 0; i < inter; i++) ds += dw2[dRow + i]! * mid[i]!;
				acc[h] = acc[h]! + ds * rw;
			}
		}
		for (let h = 0; h < hidden; h++) out[t * hidden + h] = acc[h]!;
	}
	return out;
}

function compareExact(a: Float32Array, b: Float32Array): {
	maxAbs: number;
	u32BitMismatches: number;
	allFinite: boolean;
	l2A: number;
} {
	const ua = new Uint32Array(a.buffer, a.byteOffset, a.length);
	const ub = new Uint32Array(b.buffer, b.byteOffset, b.length);
	let maxAbs = 0;
	let u32BitMismatches = 0;
	let allFinite = true;
	let normA = 0;
	for (let i = 0; i < a.length; i++) {
		const va = a[i]!;
		const vb = b[i]!;
		if (!Number.isFinite(va) || !Number.isFinite(vb)) allFinite = false;
		const d = Math.abs(va - vb);
		if (d > maxAbs) maxAbs = d;
		if (ua[i] !== ub[i]) u32BitMismatches++;
		normA += va * va;
	}
	return { maxAbs, u32BitMismatches, allFinite, l2A: Math.sqrt(normA) };
}

function median(xs: number[]): number {
	const s = [...xs].sort((a, b) => a - b);
	const mid = s.length >> 1;
	return s.length % 2 === 1 ? s[mid]! : 0.5 * (s[mid - 1]! + s[mid]!);
}

function gcdBigInt(a: bigint, b: bigint): bigint {
	let x = a < 0n ? -a : a;
	let y = b < 0n ? -b : b;
	while (y !== 0n) {
		const t = x % y;
		x = y;
		y = t;
	}
	return x;
}

interface RouteCase {
	id: string;
	numTokens: number;
	topK: number;
	slices: Uint32Array[];
	tileHistogram: Record<string, number>;
	numTiles: number;
}

function buildHistogramRouteCase(
	id: string,
	numTokens: number,
	topK: number,
	histogram: Array<[number, number]>,
	numExperts: number,
	numSlices: number,
): RouteCase {
	const totalPairs = numTokens * topK;
	const tokenUsed: number[][] = Array.from({ length: numTokens }, () => []);
	let curExp = 0;
	for (const [cnt, numExp] of histogram) {
		for (let j = 0; j < numExp; j++) {
			const order = Array.from({ length: numTokens }, (_, t) => t).sort(
				(a, b) => tokenUsed[a]!.length - tokenUsed[b]!.length || a - b,
			);
			for (let m = 0; m < cnt; m++) tokenUsed[order[m]!]!.push(curExp);
			curExp++;
		}
	}
	const baseRoutes = new Uint32Array(totalPairs);
	for (let t = 0; t < numTokens; t++) {
		for (let s = 0; s < topK; s++) baseRoutes[t * topK + s] = tokenUsed[t]![s]!;
	}
	const slices: Uint32Array[] = [];
	const stride = Math.max(1, Math.floor(numExperts / numSlices));
	for (let sl = 0; sl < numSlices; sl++) {
		const offset = (sl * stride) % numExperts;
		const r = new Uint32Array(totalPairs);
		for (let i = 0; i < totalPairs; i++) r[i] = (baseRoutes[i]! + offset) % numExperts;
		slices.push(r);
	}
	const plan = buildKStepMoePlan(slices[0]!, numTokens, topK, numExperts);
	const tileHistogram: Record<string, number> = {};
	for (let t = 0; t < plan.numTiles; t++) {
		const key = `cnt${plan.tileData[t * 12 + 1]!}`;
		tileHistogram[key] = (tileHistogram[key] ?? 0) + 1;
	}
	return { id, numTokens, topK, slices, tileHistogram, numTiles: plan.numTiles };
}

function generateColdQ25Buffers(experts: number, rowsPerExpert: number, cols: number, seed: number) {
	const rngU32 = makeRngU32(seed);
	const totalRows = experts * rowsPerExpert;
	const groupsPerRow = cols / 64;
	const wordsPerRow = groupsPerRow * 5;
	const scWordsPerRow = cols / 128;

	const tplGroups = 1024;
	const tpl = new Uint32Array(tplGroups * 5);
	for (let g = 0; g < tplGroups; g++) {
		const q15 = rngU32() % 625;
		for (let w = 0; w < 5; w++) {
			const c0 = rngU32() % 625;
			const c1 = rngU32() % 625;
			const c2 = rngU32() % 625;
			const hi2 = (q15 >>> (w * 2)) & 3;
			tpl[g * 5 + w] = (c0 | (c1 << 10) | (c2 << 20) | (hi2 << 30)) >>> 0;
		}
	}
	const packed = new Uint32Array(totalRows * wordsPerRow);
	for (let r = 0; r < totalRows; r++) {
		const startGroup = (r * 37 + (seed & 255)) % (tplGroups - groupsPerRow);
		packed.set(tpl.subarray(startGroup * 5, (startGroup + groupsPerRow) * 5), r * wordsPerRow);
	}

	const scTplLen = 2048;
	const scTpl = new Uint32Array(scTplLen);
	for (let i = 0; i < scTplLen; i++) {
		const s0 = 0.015 + ((rngU32() & 0xffff) / 65535) * 0.05;
		const s1 = 0.015 + ((rngU32() & 0xffff) / 65535) * 0.05;
		scTpl[i] = (toF16Bits(s0) | (toF16Bits(s1) << 16)) >>> 0;
	}
	const scales = new Uint32Array(totalRows * scWordsPerRow);
	for (let r = 0; r < totalRows; r++) {
		const off = (r * 13) % (scTplLen - scWordsPerRow);
		scales.set(scTpl.subarray(off, off + scWordsPerRow), r * scWordsPerRow);
	}
	return { packed, scales };
}

async function runParitySuite(device: GPUDevice) {
	const E = 16;
	const H = 256;
	const I = 128;
	const topK = 8;
	const rng = makeRng(20260405);

	const w13Raw = new Float32Array(E * 2 * I * H);
	const w2Raw = new Float32Array(E * H * I);
	for (let i = 0; i < w13Raw.length; i++) w13Raw[i] = (rng() * 2 - 1) * 0.25;
	for (let i = 0; i < w2Raw.length; i++) w2Raw[i] = (rng() * 2 - 1) * 0.25;
	const q25W13 = quantizeQ25Cpu(w13Raw, E, 2 * I, H);
	const q25W2 = quantizeQ25Cpu(w2Raw, E, H, I);

	const bW13P = uploadStorage(device, q25W13.packed, "p_w13_p");
	const bW13S = uploadStorage(device, q25W13.scales, "p_w13_s");
	const bW2P = uploadStorage(device, q25W2.packed, "p_w2_p");
	const bW2S = uploadStorage(device, q25W2.scales, "p_w2_s");
	const guWgX = kstepGateUpWorkgroupsX(I);
	const dnWgX = kstepDownWorkgroupsX(H);
	const cases: Array<Record<string, unknown>> = [];

	try {
		for (const fallback of [false, true]) {
			const pLut = createQ25KStepPipelines(device, { forceWorkgroupFallback: fallback, decodeMode: "lut_f32" });
			const pPoly = createQ25KStepPipelines(device, { forceWorkgroupFallback: fallback, decodeMode: "poly" });

			for (const K of [1, 2, 4, 8]) {
				const xCpu = new Float32Array(K * H);
				for (let i = 0; i < xCpu.length; i++) xCpu[i] = (rng() * 2 - 1) * 0.7;
				const routeIds = new Uint32Array(K * topK);
				const routeW = new Float32Array(K * topK);
				for (let t = 0; t < K; t++) {
					let wSum = 0;
					for (let s = 0; s < topK; s++) {
						routeIds[t * topK + s] = s < 4 ? s : 4 + ((t * 3 + s) % (E - 4));
						const w = 0.05 + rng() * 0.25;
						routeW[t * topK + s] = w;
						wSum += w;
					}
					for (let s = 0; s < topK; s++) routeW[t * topK + s] = routeW[t * topK + s]! / wSum;
				}
				const refCpu = referenceQ25KStepFfnCpu(xCpu, q25W13, q25W2, routeIds, routeW, K, topK);
				const plan = buildKStepMoePlan(routeIds, K, topK, E);

				const bX = uploadStorage(device, xCpu, "p_x");
				const bRIds = uploadStorage(device, routeIds, "p_rids");
				const bRW = uploadStorage(device, routeW, "p_rw");
				const bTiles = device.createBuffer({
					size: Math.max(48, maxKStepTiles(K, topK, E) * KSTEP_EXPERT_TILE_BYTES),
					usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
				});
				const bIndGu = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT });
				const bIndDn = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT });
				const bMid = device.createBuffer({ size: K * topK * I * 4, usage: GPUBufferUsage.STORAGE });
				const bPair = device.createBuffer({ size: K * topK * H * 4, usage: GPUBufferUsage.STORAGE });
				const bOut = device.createBuffer({
					size: K * H * 4,
					usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
				});
				const bPlanU = uploadUniform(device, kstepPlanUniform(K, topK, E, guWgX, dnWgX), "p_planU");
				const bRedU = uploadUniform(device, reduceTokensUniform(K, H, topK), "p_redU");
				const bGuU = uploadUniform(device, q25KStepDims(I, H, topK, plan.numTiles), "p_guU");
				const bDnU = uploadUniform(device, q25KStepDims(H, I, topK, plan.numTiles), "p_dnU");

				const runPipe = async (p: typeof pLut, omitDown = false): Promise<Float32Array> => {
					device.queue.writeBuffer(bOut, 0, new ArrayBuffer(K * H * 4));
					const enc = device.createCommandEncoder();
					const pass = enc.beginComputePass();
					pass.setPipeline(p.buildTiles);
					pass.setBindGroup(
						0,
						device.createBindGroup({
							layout: p.buildTiles.getBindGroupLayout(0),
							entries: [
								{ binding: 0, resource: { buffer: bPlanU } },
								{ binding: 1, resource: { buffer: bRIds } },
								{ binding: 2, resource: { buffer: bTiles } },
								{ binding: 3, resource: { buffer: bIndGu } },
								{ binding: 4, resource: { buffer: bIndDn } },
							],
						}),
					);
					pass.dispatchWorkgroups(1);

					pass.setPipeline(p.gateUp);
					pass.setBindGroup(
						0,
						device.createBindGroup({
							layout: p.gateUp.getBindGroupLayout(0),
							entries: [
								{ binding: 0, resource: { buffer: bW13P } },
								{ binding: 1, resource: { buffer: bW13S } },
								{ binding: 2, resource: { buffer: bX } },
								{ binding: 3, resource: { buffer: bMid } },
								{ binding: 4, resource: { buffer: bGuU } },
								{ binding: 5, resource: { buffer: bTiles } },
							],
						}),
					);
					pass.dispatchWorkgroupsIndirect(bIndGu, 0);

					if (!omitDown) {
						pass.setPipeline(p.down);
						pass.setBindGroup(
							0,
							device.createBindGroup({
								layout: p.down.getBindGroupLayout(0),
								entries: [
									{ binding: 0, resource: { buffer: bW2P } },
									{ binding: 1, resource: { buffer: bW2S } },
									{ binding: 2, resource: { buffer: bMid } },
									{ binding: 3, resource: { buffer: bPair } },
									{ binding: 4, resource: { buffer: bDnU } },
									{ binding: 5, resource: { buffer: bTiles } },
									{ binding: 6, resource: { buffer: bRW } },
								],
							}),
						);
						pass.dispatchWorkgroupsIndirect(bIndDn, 0);

						pass.setPipeline(p.reduceTokens);
						pass.setBindGroup(
							0,
							device.createBindGroup({
								layout: p.reduceTokens.getBindGroupLayout(0),
								entries: [
									{ binding: 0, resource: { buffer: bRedU } },
									{ binding: 1, resource: { buffer: bPair } },
									{ binding: 2, resource: { buffer: bOut } },
								],
							}),
						);
						pass.dispatchWorkgroups(Math.ceil(H / 64), K);
					}
					pass.end();
					device.queue.submit([enc.finish()]);
					return readbackF32(device, bOut, K * H * 4);
				};

				const outLut = await runPipe(pLut);
				const outPoly = await runPipe(pPoly);
				const cLutPoly = compareExact(outLut, outPoly);
				const cLutRef = compareExact(outLut, refCpu);

				let negPass = true;
				let negMaxAbs = 0;
				if (!fallback && K === 4) {
					const outNeg = await runPipe(pLut, true);
					const cNeg = compareExact(outNeg, refCpu);
					negMaxAbs = cNeg.maxAbs;
					negPass = cNeg.maxAbs > 0.05 && cNeg.l2A === 0;
				}

				const pass =
					cLutPoly.allFinite &&
					cLutPoly.maxAbs === 0 &&
					cLutPoly.u32BitMismatches === 0 &&
					cLutRef.maxAbs <= 1e-5 &&
					negPass;

				cases.push({
					mode: fallback ? "wg8_fallback" : "sg8_subgroup",
					K,
					numTiles: plan.numTiles,
					pass,
					lutVsPolyMaxAbs: cLutPoly.maxAbs,
					lutVsPolyBitMismatches: cLutPoly.u32BitMismatches,
					lutVsCpuRefMaxAbs: cLutRef.maxAbs,
					...(K === 4 && !fallback ? { omittedDownNegPass: negPass, omittedDownNegMaxAbs: negMaxAbs } : {}),
				});

				for (const b of [bX, bRIds, bRW, bTiles, bIndGu, bIndDn, bMid, bPair, bOut, bPlanU, bRedU, bGuU, bDnU]) {
					b.destroy();
				}
			}
		}
	} finally {
		bW13P.destroy();
		bW13S.destroy();
		bW2P.destroy();
		bW2S.destroy();
	}
	return { allPass: cases.every((c) => Boolean(c.pass)), cases };
}

async function runPairedColdBench(device: GPUDevice, hasTimestamps: boolean) {
	const E = 64;
	const H = 2304;
	const I = 1152;
	const topK = 8;
	const numSlices = 4;
	const numAbbaBlocks = 6; // 6 ABBA cycles = 12 paired replicates per arm

	const q25W13 = generateColdQ25Buffers(E, 2 * I, H, 101);
	const q25W2 = generateColdQ25Buffers(E, H, I, 202);
	const bufs: GPUBuffer[] = [];
	const track = (b: GPUBuffer) => {
		bufs.push(b);
		return b;
	};

	const bW13P = track(uploadStorage(device, q25W13.packed, "c_w13_p"));
	const bW13S = track(uploadStorage(device, q25W13.scales, "c_w13_s"));
	const bW2P = track(uploadStorage(device, q25W2.packed, "c_w2_p"));
	const bW2S = track(uploadStorage(device, q25W2.scales, "c_w2_s"));

	const maxK = 8;
	const rng = makeRng(90909);
	const xCpu = new Float32Array(maxK * H);
	for (let i = 0; i < xCpu.length; i++) xCpu[i] = (rng() * 2 - 1) * 0.5;
	const rwCpu = new Float32Array(maxK * topK);
	for (let i = 0; i < rwCpu.length; i++) rwCpu[i] = 1.0 / topK;

	const bX = track(uploadStorage(device, xCpu, "c_x"));
	const bRW = track(uploadStorage(device, rwCpu, "c_rw"));
	const bMid = track(device.createBuffer({ size: maxK * topK * I * 4, usage: GPUBufferUsage.STORAGE }));
	const bPair = track(device.createBuffer({ size: maxK * topK * H * 4, usage: GPUBufferUsage.STORAGE }));
	const bOut = track(
		device.createBuffer({
			size: maxK * H * 4,
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
		}),
	);

	const pipes = {
		lut_f32: createQ25KStepPipelines(device, { decodeMode: "lut_f32" }),
		poly: createQ25KStepPipelines(device, { decodeMode: "poly" }),
	};
	const guWgX = kstepGateUpWorkgroupsX(I);
	const dnWgX = kstepDownWorkgroupsX(H);
	const querySet = hasTimestamps ? device.createQuerySet({ type: "timestamp", count: 2 }) : null;
	const bQRes = hasTimestamps
		? track(device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }))
		: null;

	const routeCases: RouteCase[] = [
		buildHistogramRouteCase("K1_serial", 1, topK, [[1, 8]], E, numSlices),
		buildHistogramRouteCase("K2_zipf", 2, topK, [[2, 4], [1, 8]], E, numSlices),
		buildHistogramRouteCase("K4_shared", 4, topK, [[4, 8]], E, numSlices),
		buildHistogramRouteCase("K4_zipf", 4, topK, [[4, 2], [3, 2], [2, 4], [1, 10]], E, numSlices),
		buildHistogramRouteCase("K4_disjoint", 4, topK, [[1, 32]], E, numSlices),
		buildHistogramRouteCase("K8_zipf", 8, topK, [[8, 2], [5, 2], [3, 4], [2, 6], [1, 14]], E, numSlices),
		buildHistogramRouteCase("K8_half", 8, topK, [[2, 32]], E, numSlices),
	];

	const results: Array<Record<string, unknown>> = [];
	const allDeltasNs: bigint[] = [];

	try {
		for (const rc of routeCases) {
			const K = rc.numTokens;
			const sliceTiles = rc.slices.map((r, sl) =>
				uploadStorage(device, buildKStepMoePlan(r, K, topK, E).tileData, `tiles_${rc.id}_${sl}`),
			);
			const bRedU = uploadUniform(device, reduceTokensUniform(K, H, topK), `redU_${rc.id}`);
			const bGuU = uploadUniform(device, q25KStepDims(I, H, topK, rc.numTiles), `guU_${rc.id}`);
			const bDnU = uploadUniform(device, q25KStepDims(H, I, topK, rc.numTiles), `dnU_${rc.id}`);

type BenchQ25Mode = "lut_f32" | "poly";

			const bgs = {} as Record<BenchQ25Mode, { gu: GPUBindGroup[]; dn: GPUBindGroup[]; red: GPUBindGroup }>;
			for (const mode of ["lut_f32", "poly"] as const) {
				const p = pipes[mode];
				bgs[mode] = {
					gu: sliceTiles.map((bT) =>
						device.createBindGroup({
							layout: p.gateUp.getBindGroupLayout(0),
							entries: [
								{ binding: 0, resource: { buffer: bW13P } },
								{ binding: 1, resource: { buffer: bW13S } },
								{ binding: 2, resource: { buffer: bX } },
								{ binding: 3, resource: { buffer: bMid } },
								{ binding: 4, resource: { buffer: bGuU } },
								{ binding: 5, resource: { buffer: bT } },
							],
						}),
					),
					dn: sliceTiles.map((bT) =>
						device.createBindGroup({
							layout: p.down.getBindGroupLayout(0),
							entries: [
								{ binding: 0, resource: { buffer: bW2P } },
								{ binding: 1, resource: { buffer: bW2S } },
								{ binding: 2, resource: { buffer: bMid } },
								{ binding: 3, resource: { buffer: bPair } },
								{ binding: 4, resource: { buffer: bDnU } },
								{ binding: 5, resource: { buffer: bT } },
								{ binding: 6, resource: { buffer: bRW } },
							],
						}),
					),
					red: device.createBindGroup({
						layout: p.reduceTokens.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: bRedU } },
							{ binding: 1, resource: { buffer: bPair } },
							{ binding: 2, resource: { buffer: bOut } },
						],
					}),
				};
			}

			const runSubmit = async (mode: BenchQ25Mode) => {
				const p = pipes[mode];
				const bg = bgs[mode];
				const enc = device.createCommandEncoder();
				const pass = enc.beginComputePass(
					querySet ? { timestampWrites: { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {},
				);
				for (let sl = 0; sl < numSlices; sl++) {
					pass.setPipeline(p.gateUp);
					pass.setBindGroup(0, bg.gu[sl]!);
					pass.dispatchWorkgroups(guWgX, rc.numTiles);
					pass.setPipeline(p.down);
					pass.setBindGroup(0, bg.dn[sl]!);
					pass.dispatchWorkgroups(dnWgX, rc.numTiles);
					pass.setPipeline(p.reduceTokens);
					pass.setBindGroup(0, bg.red);
					pass.dispatchWorkgroups(Math.ceil(H / 64), K);
				}
				pass.end();
				if (querySet && bQRes) enc.resolveQuerySet(querySet, 0, 2, bQRes, 0);
				const t0 = performance.now();
				device.queue.submit([enc.finish()]);
				await device.queue.onSubmittedWorkDone();
				const wallMs = (performance.now() - t0) / numSlices;

				let gpuMs: number | null = null;
				let startNs: string | null = null;
				let endNs: string | null = null;
				if (querySet && bQRes) {
					const ts = await readbackU64(device, bQRes, 2);
					if (ts[1]! >= ts[0]!) {
						const d = ts[1]! - ts[0]!;
						allDeltasNs.push(d);
						gpuMs = Number(d) / 1e6 / numSlices;
						startNs = ts[0]!.toString();
						endNs = ts[1]!.toString();
					}
				}
				return { gpuMs, wallMs, startNs, endNs };
			};

			// Warmup + bit-exact live check on published cold geometry
			await runSubmit("poly");
			const outPoly = await readbackF32(device, bOut, K * H * 4);
			await runSubmit("lut_f32");
			const outLut = await readbackF32(device, bOut, K * H * 4);
			const coldCmp = compareExact(outLut, outPoly);

			const gpuSamples: Record<BenchQ25Mode, number[]> = { lut_f32: [], poly: [] };
			const wallSamples: Record<BenchQ25Mode, number[]> = { lut_f32: [], poly: [] };
			const lastEndpoints: Record<string, { startNs: string | null; endNs: string | null }> = {};

			const abba: readonly BenchQ25Mode[] = ["poly", "lut_f32", "lut_f32", "poly"];
			for (let cyc = 0; cyc < numAbbaBlocks; cyc++) {
				for (const m of abba) {
					const r = await runSubmit(m);
					if (r.gpuMs !== null) gpuSamples[m].push(r.gpuMs);
					wallSamples[m].push(r.wallMs);
					lastEndpoints[m] = { startNs: r.startNs, endNs: r.endNs };
				}
			}

			const polyGpu = gpuSamples.poly.length > 0 ? median(gpuSamples.poly) : null;
			const lutGpu = gpuSamples.lut_f32.length > 0 ? median(gpuSamples.lut_f32) : null;
			const polyWall = median(wallSamples.poly);
			const lutWall = median(wallSamples.lut_f32);

			results.push({
				id: rc.id,
				K,
				numTiles: rc.numTiles,
				tileHistogram: rc.tileHistogram,
				replicatesPerArm: numAbbaBlocks * 2,
				slicesPerSubmit: numSlices,
				publishedShapeBitExact: coldCmp.allFinite && coldCmp.maxAbs === 0 && coldCmp.u32BitMismatches === 0 && coldCmp.l2A > 0,
				publishedOutputL2: coldCmp.l2A,
				poly: { gpuMsPerVisit: polyGpu, gpu48vMs: polyGpu !== null ? polyGpu * 48 : null, wallMsPerVisit: polyWall, wall48vMs: polyWall * 48, lastEndpoints: lastEndpoints.poly },
				lut_f32: { gpuMsPerVisit: lutGpu, gpu48vMs: lutGpu !== null ? lutGpu * 48 : null, wallMsPerVisit: lutWall, wall48vMs: lutWall * 48, lastEndpoints: lastEndpoints.lut_f32 },
				speedupGpu: polyGpu !== null && lutGpu !== null && lutGpu > 0 ? polyGpu / lutGpu : null,
				speedupWall: lutWall > 0 ? polyWall / lutWall : null,
			});

			for (const b of [...sliceTiles, bRedU, bGuU, bDnU]) b.destroy();
		}
	} finally {
		querySet?.destroy();
		for (const b of bufs) b.destroy();
	}

	let gcdNs = 0n;
	for (const d of allDeltasNs) gcdNs = gcdBigInt(gcdNs, d);
	return {
		geometry: { E, H, I, topK },
		vramMiB: (q25W13.packed.byteLength + q25W13.scales.byteLength + q25W2.packed.byteLength + q25W2.scales.byteLength) / (1024 * 1024),
		hasTimestamps,
		timestampDeltaGcdNs: gcdNs.toString(),
		cases: results,
	};
}

async function main() {
	const outEl = document.getElementById("out");
	const setStatus = (s: string) => {
		if (outEl) outEl.textContent = s;
	};
	const gpuErrors: string[] = [];
	let device: GPUDevice | null = null;
	try {
		if (!navigator.gpu) throw new Error("navigator.gpu unavailable");
		const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
		if (!adapter) throw new Error("No WebGPU adapter");
		const requiredFeatures: GPUFeatureName[] = [];
		const hasSubgroups = adapter.features.has("subgroups");
		const hasTimestamps = adapter.features.has("timestamp-query");
		if (hasSubgroups) requiredFeatures.push("subgroups");
		if (hasTimestamps) requiredFeatures.push("timestamp-query");

		const wantBuf = Math.min(512 * 1024 * 1024, adapter.limits.maxBufferSize);
		const wantBind = Math.min(512 * 1024 * 1024, adapter.limits.maxStorageBufferBindingSize);
		device = await adapter.requestDevice({
			requiredFeatures,
			requiredLimits: { maxBufferSize: wantBuf, maxStorageBufferBindingSize: wantBind },
		});
		device.addEventListener("uncapturederror", (ev) => {
			gpuErrors.push((ev as GPUUncapturedErrorEvent).error.message);
		});

		const t0 = performance.now();
		setStatus("Running 2b.12 parity suite...");
		const parity = await runParitySuite(device);
		setStatus("Running 2b.12 paired ABBA cold-DRAM benchmark...");
		const bench = await runPairedColdBench(device, hasTimestamps);
		const k1 = bench.cases.find((c) => c.id === "K1_serial") as { speedupGpu?: number | null; speedupWall?: number } | undefined;
		const k2 = bench.cases.find((c) => c.id === "K2_zipf") as { speedupGpu?: number | null; speedupWall?: number } | undefined;
		const k4 = bench.cases.find((c) => c.id === "K4_zipf") as { speedupGpu?: number | null; speedupWall?: number } | undefined;
		// Stabilized 2b.13 gate: gate ok on deterministic parity + bit-exactness + non-regression across all cases,
		// reporting exact measured speedups separately so 65.5 us timestamp quantization cannot cause false failures.
		const allPublishedBitExact = bench.cases.every((c) => Boolean(c.publishedShapeBitExact));
		const allNotSlower = bench.cases.every((c) => {
			const row = c as { speedupGpu?: number | null; speedupWall?: number };
			const gpuOk = !hasTimestamps || row.speedupGpu == null || row.speedupGpu >= 1.0;
			const wallOk = (row.speedupWall ?? 0) >= 1.0;
			return gpuOk && wallOk;
		});
		const gatesPass = parity.allPass && allPublishedBitExact && allNotSlower;

		const report = {
			ok: gatesPass && gpuErrors.length === 0,
			hostPowerMode: "0 (Automatic)",
			gateSummary: {
				parityAllPass: parity.allPass,
				allPublishedBitExact,
				allNotSlower,
				k1SpeedupGpu: k1?.speedupGpu ?? null,
				k1SpeedupWall: k1?.speedupWall ?? null,
				k2SpeedupGpu: k2?.speedupGpu ?? null,
				k2SpeedupWall: k2?.speedupWall ?? null,
				k4SpeedupGpu: k4?.speedupGpu ?? null,
				k4SpeedupWall: k4?.speedupWall ?? null,
			},
			adapter: {
				vendor: adapter.info.vendor,
				architecture: adapter.info.architecture,
				subgroupMinSize: adapter.info.subgroupMinSize,
				hasSubgroups,
				hasTimestamps,
			},
			gpuErrors,
			totalMs: performance.now() - t0,
			parity,
			bench,
		};
		setStatus(JSON.stringify(report, null, 2));
		await fetch("./done", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify(report),
		});
	} catch (err) {
		const report = {
			ok: false,
			error: err instanceof Error ? err.stack ?? err.message : String(err),
			gpuErrors,
		};
		setStatus(JSON.stringify(report, null, 2));
		await fetch("./done", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify(report),
		});
	} finally {
		device?.destroy();
	}
}

main();
