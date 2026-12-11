// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Live Chrome WebGPU verification & same-round paired interleaved A/B benchmark
// for `nvfp4-kstep-moe.ts` (8-lane TILE_M=8) vs landed `nvfp4-grouped-moe.ts` (32-lane TILE_M=4)
// across speculative decode widths K = 1, 4, 8 (uniform & Zipf).
//
// Scope: Synthetic incompressible-entropy full-128-expert published Inkling 2 Mini MoE geometry
// (hidden=2304, inter=1152, E=128, topK=8; 3 distinct NVFP4 + 2 distinct MXFP8 layers = 3.82 GB
// resident, >35x SLC) & strict CPU/GPU parity. Scaled 48-visit totals (44 NVFP4 + 4 MXFP8)
// report routed MoE decode/verify component time only and do not represent full 18.89 GB
// end-to-end tok/s or perplexity.

import {
	MXFP8_GROUP,
	NVFP4_GROUP,
	mxfp8ByteLength,
	nvfp4ByteLength,
	quantizeMXFP8,
	quantizeNVFP4,
	type MXFP8Tensor,
	type NVFP4Tensor,
} from "./fp-formats.ts";
import {
	EXPERT_TILE_BYTES,
	createGroupedMoePipelines,
	groupedDownWorkgroupsX,
	groupedGateUpWorkgroupsX,
	groupedMoeDims,
	groupedPlanUniform,
	maxGroupedTiles,
	reduceTokensUniform,
} from "./nvfp4-grouped-moe.ts";
import type { FpFormat } from "./nvfp4-kernels.ts";
import {
	KSTEP_EXPERT_TILE_BYTES,
	KSTEP_EXPERT_TILE_U32S,
	buildKStepMoePlan,
	createKStepMoePipelines,
	kstepDownWorkgroupsX,
	kstepGateUpWorkgroupsX,
	kstepMoeDims,
	kstepPlanUniform,
	maxKStepTiles,
	referenceKStepMoe,
	type KStepMoePipelines,
} from "./nvfp4-kstep-moe.ts";

const INKLING_HIDDEN = 2304;
const INKLING_INTER = 1152;
const INKLING_EXPERTS = 128;
const INKLING_TOPK = 8;
const NVFP4_VISITS = 44;
const MXFP8_VISITS = 4;
const RESIDENT_NVFP4_LAYERS = 3; // 3 x 573.3 MB = 1.72 GB distinct cold resident layers
const RESIDENT_MXFP8_LAYERS = 2; // 2 x 1051.0 MB = 2.10 GB distinct cold resident layers
const BYTES_PER_NVFP4_EXPERT = (2 * INKLING_INTER * INKLING_HIDDEN + INKLING_HIDDEN * INKLING_INTER) * (0.5 + 1 / 16);
const BYTES_PER_MXFP8_EXPERT = (2 * INKLING_INTER * INKLING_HIDDEN + INKLING_HIDDEN * INKLING_INTER) * (1 + 1 / 32);

const FILL_ENTROPY_WGSL = /* wgsl */ `
struct FillParams { count: u32, seed: u32, mode: u32, _p: u32 }
@group(0) @binding(0) var<uniform> p: FillParams;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
fn hash(v: u32) -> u32 {
	var x = v;
	x = (x ^ (x >> 16u)) * 0x7feb352du;
	x = (x ^ (x >> 15u)) * 0x846ca68bu;
	return x ^ (x >> 16u);
}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let i = gid.y * 16777216u + gid.x;
	if (i >= p.count) { return; }
	let h = hash(i ^ p.seed);
	if (p.mode == 0u) {
		let b0 = h & 0xffu;
		let b1 = (h >> 8u) & 0xffu;
		let b2 = (h >> 16u) & 0xffu;
		let b3 = (h >> 24u) & 0xffu;
		let c0 = select(b0, b0 & 0xbfu, (b0 & 0x78u) == 0x78u);
		let c1 = select(b1, b1 & 0xbfu, (b1 & 0x78u) == 0x78u);
		let c2 = select(b2, b2 & 0xbfu, (b2 & 0x78u) == 0x78u);
		let c3 = select(b3, b3 & 0xbfu, (b3 & 0x78u) == 0x78u);
		dst[i] = c0 | (c1 << 8u) | (c2 << 16u) | (c3 << 24u);
	} else if (p.mode == 1u) {
		let s0 = 0x1cu + (h & 0x17u);
		let s1 = 0x1cu + ((h >> 8u) & 0x17u);
		let s2 = 0x1cu + ((h >> 16u) & 0x17u);
		let s3 = 0x1cu + ((h >> 24u) & 0x17u);
		dst[i] = s0 | (s1 << 8u) | (s2 << 16u) | (s3 << 24u);
	} else if (p.mode == 2u) {
		let s0 = 112u + (h & 7u);
		let s1 = 112u + ((h >> 8u) & 7u);
		let s2 = 112u + ((h >> 16u) & 7u);
		let s3 = 112u + ((h >> 24u) & 7u);
		dst[i] = s0 | (s1 << 8u) | (s2 << 16u) | (s3 << 24u);
	} else if (p.mode == 3u) {
		let val = (f32(h & 0xffffu) / 32767.5 - 1.0) * 0.4;
		dst[i] = bitcast<u32>(val);
	} else {
		let val = 0.05 + f32(h & 0xffffu) * (0.2 / 65535.0);
		dst[i] = bitcast<u32>(val);
	}
}`;

const STREAM_COPY_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> src: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> sink: array<vec4<u32>>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let n = arrayLength(&src);
	var acc = vec4<u32>(0u);
	for (var i = gid.x; i < n; i += 65536u) { acc ^= src[i]; }
	if (gid.x < arrayLength(&sink)) { sink[gid.x] = acc; }
}`;

function mulberry32(seedInit: number): () => number {
	let s = seedInit >>> 0;
	return () => {
		s = (s + 0x6d2b79f5) >>> 0;
		let t = Math.imul(s ^ (s >>> 15), 1 | s);
		t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
		return ((t ^ (t >>> 14)) >>> 0) / 0xffffffff;
	};
}

function makeRoutes(
	numTokens: number,
	topK: number,
	numExperts: number,
	zipfS: number,
	seed: number,
): { ids: Uint32Array; weights: Float32Array; activeExperts: number } {
	const rng = mulberry32(seed);
	const ids = new Uint32Array(numTokens * topK);
	const weights = new Float32Array(numTokens * topK);
	const allUsed = new Set<number>();
	// Build exact discrete Zipf CDF P(e) proportional to 1 / (e + 1)^zipfS (matches nvfp4-grouped-moe-bench.ts)
	const cdf = new Float64Array(numExperts);
	if (zipfS > 0) {
		let sum = 0;
		for (let e = 0; e < numExperts; e++) {
			sum += 1 / Math.pow(e + 1, zipfS);
			cdf[e] = sum;
		}
		for (let e = 0; e < numExperts; e++) cdf[e] = cdf[e]! / sum;
	}
	const sampleExpert = (): number => {
		if (zipfS <= 0) return Math.floor(rng() * numExperts);
		const u = rng();
		let lo = 0;
		let hi = numExperts - 1;
		while (lo < hi) {
			const mid = (lo + hi) >> 1;
			if (cdf[mid]! < u) lo = mid + 1;
			else hi = mid;
		}
		return lo;
	};
	for (let t = 0; t < numTokens; t++) {
		const used = new Set<number>();
		let wSum = 0;
		for (let s = 0; s < topK; s++) {
			let e: number;
			do {
				e = sampleExpert();
			} while (used.has(e));
			used.add(e);
			allUsed.add(e);
			ids[t * topK + s] = e;
			const w = 0.2 + rng();
			weights[t * topK + s] = w;
			wSum += w;
		}
		for (let s = 0; s < topK; s++) weights[t * topK + s] = weights[t * topK + s]! / wSum;
	}
	return { ids, weights, activeExperts: allUsed.size };
}

function makeBuf(device: GPUDevice, size: number, usage: GPUBufferUsageFlags, label: string): GPUBuffer {
	return device.createBuffer({ label, size: Math.max(16, (size + 15) & ~15), usage });
}

function uploadBytes(device: GPUDevice, bytes: Uint8Array, usage: GPUBufferUsageFlags, label: string): GPUBuffer {
	const aligned = Math.max(16, (bytes.byteLength + 15) & ~15);
	const buf = device.createBuffer({ label, size: aligned, usage: usage | GPUBufferUsage.COPY_DST });
	const ab = new ArrayBuffer(aligned);
	new Uint8Array(ab).set(bytes);
	device.queue.writeBuffer(buf, 0, ab);
	return buf;
}

function uploadU32(device: GPUDevice, data: Uint32Array, usage: GPUBufferUsageFlags, label: string): GPUBuffer {
	const buf = makeBuf(device, data.byteLength, usage | GPUBufferUsage.COPY_DST, label);
	const ab = data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) as ArrayBuffer;
	device.queue.writeBuffer(buf, 0, ab);
	return buf;
}

function uploadF32(device: GPUDevice, data: Float32Array, usage: GPUBufferUsageFlags, label: string): GPUBuffer {
	const buf = makeBuf(device, data.byteLength, usage | GPUBufferUsage.COPY_DST, label);
	const ab = data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) as ArrayBuffer;
	device.queue.writeBuffer(buf, 0, ab);
	return buf;
}

function uploadUniform(device: GPUDevice, ab: ArrayBuffer, label: string): GPUBuffer {
	const buf = makeBuf(device, ab.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label);
	device.queue.writeBuffer(buf, 0, ab);
	return buf;
}

async function readU32(device: GPUDevice, buf: GPUBuffer, byteLen: number): Promise<Uint32Array> {
	const st = makeBuf(device, byteLen, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, "rd_u32");
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(buf, 0, st, 0, byteLen);
	device.queue.submit([enc.finish()]);
	await st.mapAsync(GPUMapMode.READ);
	const out = new Uint32Array(st.getMappedRange(0, byteLen).slice(0));
	st.unmap();
	st.destroy();
	return out;
}

async function readF32(device: GPUDevice, buf: GPUBuffer, byteLen: number): Promise<Float32Array> {
	const st = makeBuf(device, byteLen, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, "rd_f32");
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(buf, 0, st, 0, byteLen);
	device.queue.submit([enc.finish()]);
	await st.mapAsync(GPUMapMode.READ);
	const out = new Float32Array(st.getMappedRange(0, byteLen).slice(0));
	st.unmap();
	st.destroy();
	return out;
}

function fillEntropy(
	device: GPUDevice,
	fillPipe: GPUComputePipeline,
	dst: GPUBuffer,
	u32Count: number,
	seed: number,
	mode: number,
): void {
	const u = new ArrayBuffer(16);
	new Uint32Array(u).set([u32Count, seed >>> 0, mode >>> 0, 0]);
	const uBuf = uploadUniform(device, u, "fill_u");
	const bg = device.createBindGroup({
		layout: fillPipe.getBindGroupLayout(0),
		entries: [
			{ binding: 0, resource: { buffer: uBuf } },
			{ binding: 1, resource: { buffer: dst } },
		],
	});
	const totalWg = Math.ceil(u32Count / 256);
	const wgX = Math.min(totalWg, 65535);
	const wgY = Math.ceil(totalWg / wgX);
	const enc = device.createCommandEncoder();
	const pass = enc.beginComputePass();
	pass.setPipeline(fillPipe);
	pass.setBindGroup(0, bg);
	pass.dispatchWorkgroups(wgX, wgY, 1);
	pass.end();
	device.queue.submit([enc.finish()]);
	uBuf.destroy();
}

async function measureStreamingCeilingGBs(device: GPUDevice, fillPipe: GPUComputePipeline): Promise<number> {
	const bytes = 128 * 1024 * 1024;
	const src = makeBuf(device, bytes, GPUBufferUsage.STORAGE, "stream_src");
	const sink = makeBuf(device, 65536 * 16, GPUBufferUsage.STORAGE, "stream_sink");
	fillEntropy(device, fillPipe, src, bytes / 4, 7771, 0);
	const pipe = device.createComputePipeline({
		layout: "auto",
		compute: { module: device.createShaderModule({ code: STREAM_COPY_WGSL }), entryPoint: "main" },
	});
	const bg = device.createBindGroup({
		layout: pipe.getBindGroupLayout(0),
		entries: [
			{ binding: 0, resource: { buffer: src } },
			{ binding: 1, resource: { buffer: sink } },
		],
	});
	const qs = device.createQuerySet({ type: "timestamp", count: 2 });
	const res = makeBuf(device, 16, GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC, "st_res");
	const map = makeBuf(device, 16, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, "st_map");
	const times: number[] = [];
	for (let r = 0; r < 5; r++) {
		const enc = device.createCommandEncoder();
		const pass = enc.beginComputePass({
			timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 },
		});
		pass.setPipeline(pipe);
		pass.setBindGroup(0, bg);
		pass.dispatchWorkgroups(256);
		pass.end();
		enc.resolveQuerySet(qs, 0, 2, res, 0);
		enc.copyBufferToBuffer(res, 0, map, 0, 16);
		device.queue.submit([enc.finish()]);
		await map.mapAsync(GPUMapMode.READ);
		const q = new BigUint64Array(map.getMappedRange(0, 16).slice(0));
		map.unmap();
		if (r >= 1 && q[1]! > q[0]!) times.push(Number(q[1]! - q[0]!) / 1e9);
	}
	qs.destroy();
	res.destroy();
	map.destroy();
	src.destroy();
	sink.destroy();
	const best = Math.min(...times);
	return best > 0 ? bytes / 1e9 / best : 0;
}

interface ParityCaseResult {
	name: string;
	detail: string;
	maxAbsErr: number;
	pass: boolean;
}

interface BenchRowResult {
	label: string;
	format: FpFormat | "combined48";
	routing: string;
	tokens: number;
	visitsPerStep: number;
	timedSteps: number;
	activeExperts: number;
	tile4Tiles: number;
	tile8Tiles: number;
	tile4P10Ms: number;
	tile4MedianMs: number;
	tile8P10Ms: number;
	tile8MedianMs: number;
	pairedMedianSpeedup: number;
	speedupP10: number;
	effGBs: number;
	msPerTok: number;
	outputMaxDiff: number;
	outputVerified: boolean;
}

interface BenchSummary {
	ok: boolean;
	adapter: { vendor: string; architecture: string; subgroups: boolean; timestampQuery: boolean };
	streamingCeilingGBs: number;
	residentLayers: { nvfp4: number; mxfp8: number; residentGB: number };
	parity: ParityCaseResult[];
	parityPassed: number;
	parityTotal: number;
	benchmarks: BenchRowResult[];
	gpuLifecycle: { devicesCreated: number; devicesDestroyed: number };
	gpuErrors: string[];
	note: string;
}

// ------------------------------------------------------------------ 10 Strict GPU Parity Tests

async function runParitySuite(device: GPUDevice, hasSubgroups: boolean): Promise<ParityCaseResult[]> {
	const sgPipes = createKStepMoePipelines(device);
	const wgPipes = createKStepMoePipelines(device, { forceWorkgroupFallback: true });
	const results: ParityCaseResult[] = [];

	// Tests 1 & 2: GPU TILE_M=8 planner bit-exact vs CPU buildKStepMoePlan (K=8 zero-split + T=300 global)
	for (const tc of [
		{ name: "1_planner_gpu_vs_cpu_K8_zipf", T: 8, topK: 8, E: 128, zipf: 2.2, seed: 301 },
		{ name: "2_planner_gpu_vs_cpu_T300_global", T: 300, topK: 8, E: 128, zipf: 0, seed: 302 },
	]) {
		const { ids } = makeRoutes(tc.T, tc.topK, tc.E, tc.zipf, tc.seed);
		const cpuPlan = buildKStepMoePlan(ids, tc.T, tc.topK, tc.E);
		const maxT = maxKStepTiles(tc.T, tc.topK, tc.E);
		const uBuf = uploadUniform(
			device,
			kstepPlanUniform(tc.T, tc.topK, tc.E, kstepGateUpWorkgroupsX(INKLING_INTER), kstepDownWorkgroupsX(INKLING_HIDDEN)),
			"pl_u",
		);
		const idBuf = uploadU32(device, ids, GPUBufferUsage.STORAGE, "pl_ids");
		const tileBuf = makeBuf(device, maxT * KSTEP_EXPERT_TILE_BYTES, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "pl_t");
		const indGU = makeBuf(device, 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.INDIRECT, "pl_gu");
		const indDN = makeBuf(device, 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.INDIRECT, "pl_dn");
		const enc = device.createCommandEncoder();
		const pass = enc.beginComputePass();
		pass.setPipeline(sgPipes.buildTiles);
		pass.setBindGroup(
			0,
			device.createBindGroup({
				layout: sgPipes.buildTiles.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uBuf } },
					{ binding: 1, resource: { buffer: idBuf } },
					{ binding: 2, resource: { buffer: tileBuf } },
					{ binding: 3, resource: { buffer: indGU } },
					{ binding: 4, resource: { buffer: indDN } },
				],
			}),
		);
		pass.dispatchWorkgroups(1);
		pass.end();
		device.queue.submit([enc.finish()]);
		const [gotTiles, gotGU, gotDN] = await Promise.all([
			readU32(device, tileBuf, cpuPlan.numTiles * KSTEP_EXPERT_TILE_BYTES),
			readU32(device, indGU, 12),
			readU32(device, indDN, 12),
		]);
		let diffs = 0;
		for (let i = 0; i < cpuPlan.numTiles * KSTEP_EXPERT_TILE_U32S; i++) {
			if (gotTiles[i] !== cpuPlan.tileData[i]) diffs++;
		}
		const zeroSplitOk = tc.T > 8 || cpuPlan.numTiles === cpuPlan.activeExperts;
		const expGuWgX = kstepGateUpWorkgroupsX(INKLING_INTER);
		const expDnWgX = kstepDownWorkgroupsX(INKLING_HIDDEN);
		const indOk =
			gotGU[0] === expGuWgX && gotGU[1] === cpuPlan.numTiles && gotGU[2] === 1 &&
			gotDN[0] === expDnWgX && gotDN[1] === cpuPlan.numTiles && gotDN[2] === 1;
		for (const b of [uBuf, idBuf, tileBuf, indGU, indDN]) b.destroy();
		results.push({
			name: tc.name,
			detail: `T=${tc.T} tiles=${cpuPlan.numTiles} active=${cpuPlan.activeExperts} diffs=${diffs} ind=${indOk}`,
			maxAbsErr: diffs,
			pass: diffs === 0 && indOk && zeroSplitOk,
		});
	}

	async function runE2eParity(
		pipes: KStepMoePipelines,
		cfg: {
			format: FpFormat;
			T: number;
			E: number;
			topK: number;
			hidden: number;
			inter: number;
			zipf: number;
			addResidual: boolean;
			seed: number;
		},
	): Promise<{ maxActErr: number; maxOutErr: number; allFinite: boolean }> {
		const rng = mulberry32(cfg.seed);
		const w13F32 = Float32Array.from({ length: cfg.E * 2 * cfg.inter * cfg.hidden }, () => (rng() * 2 - 1) * 0.25);
		const w2F32 = Float32Array.from({ length: cfg.E * cfg.hidden * cfg.inter }, () => (rng() * 2 - 1) * 0.25);
		const w13 =
			cfg.format === "nvfp4"
				? quantizeNVFP4(w13F32, cfg.E, 2 * cfg.inter, cfg.hidden)
				: quantizeMXFP8(w13F32, cfg.E, 2 * cfg.inter, cfg.hidden);
		const w2 =
			cfg.format === "nvfp4"
				? quantizeNVFP4(w2F32, cfg.E, cfg.hidden, cfg.inter)
				: quantizeMXFP8(w2F32, cfg.E, cfg.hidden, cfg.inter);
		const x = Float32Array.from({ length: cfg.T * cfg.hidden }, () => (rng() * 2 - 1) * 0.5);
		const residual = Float32Array.from({ length: cfg.T * cfg.hidden }, () => (rng() * 2 - 1) * 0.4);
		const { ids, weights } = makeRoutes(cfg.T, cfg.topK, cfg.E, cfg.zipf, cfg.seed + 19);
		const ref = referenceKStepMoe(
			cfg.format,
			w13,
			w2,
			x,
			ids,
			weights,
			cfg.T,
			cfg.topK,
			cfg.addResidual ? residual : undefined,
		);

		const maxT = maxKStepTiles(cfg.T, cfg.topK, cfg.E);
		const w13D = uploadBytes(device, w13.weight, GPUBufferUsage.STORAGE, "w13d");
		const w13S = uploadBytes(device, w13.scales, GPUBufferUsage.STORAGE, "w13s");
		const w2D = uploadBytes(device, w2.weight, GPUBufferUsage.STORAGE, "w2d");
		const w2S = uploadBytes(device, w2.scales, GPUBufferUsage.STORAGE, "w2s");
		const w13E = cfg.format === "nvfp4" ? uploadF32(device, (w13 as NVFP4Tensor).expertScales, GPUBufferUsage.STORAGE, "w13e") : null;
		const w2E = cfg.format === "nvfp4" ? uploadF32(device, (w2 as NVFP4Tensor).expertScales, GPUBufferUsage.STORAGE, "w2e") : null;
		const xBuf = uploadF32(device, x, GPUBufferUsage.STORAGE, "x");
		const idBuf = uploadU32(device, ids, GPUBufferUsage.STORAGE, "ids");
		const wtBuf = uploadF32(device, weights, GPUBufferUsage.STORAGE, "wts");
		const actBuf = makeBuf(device, cfg.T * cfg.topK * cfg.inter * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "act");
		const pairBuf = makeBuf(device, cfg.T * cfg.topK * cfg.hidden * 4, GPUBufferUsage.STORAGE, "pair");
		const outBuf = uploadF32(device, residual, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "out");
		const tileBuf = makeBuf(device, maxT * KSTEP_EXPERT_TILE_BYTES, GPUBufferUsage.STORAGE, "tiles");
		const indGU = makeBuf(device, 16, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT, "igu");
		const indDN = makeBuf(device, 16, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT, "idn");

		const uPlan = uploadUniform(
			device,
			kstepPlanUniform(cfg.T, cfg.topK, cfg.E, kstepGateUpWorkgroupsX(cfg.inter), kstepDownWorkgroupsX(cfg.hidden)),
			"u_pl",
		);
		const uGU = uploadUniform(device, kstepMoeDims(cfg.format, cfg.inter, cfg.hidden, cfg.topK, maxT), "u_gu");
		const uDN = uploadUniform(device, kstepMoeDims(cfg.format, cfg.hidden, cfg.inter, cfg.topK, maxT), "u_dn");
		const uRed = uploadU32(device, reduceTokensUniform(cfg.T, cfg.hidden, cfg.topK, cfg.addResidual), GPUBufferUsage.UNIFORM, "u_red");

		const guPipe = cfg.format === "nvfp4" ? pipes.nvfp4GateUp : pipes.mxfp8GateUp;
		const dnPipe = cfg.format === "nvfp4" ? pipes.nvfp4Down : pipes.mxfp8Down;
		const guEntries: GPUBindGroupEntry[] = [
			{ binding: 0, resource: { buffer: w13D } },
			{ binding: 1, resource: { buffer: w13S } },
			{ binding: 2, resource: { buffer: xBuf } },
			{ binding: 3, resource: { buffer: actBuf } },
			{ binding: 4, resource: { buffer: uGU } },
			{ binding: 5, resource: { buffer: tileBuf } },
		];
		if (w13E) guEntries.push({ binding: 6, resource: { buffer: w13E } });
		const dnEntries: GPUBindGroupEntry[] = [
			{ binding: 0, resource: { buffer: w2D } },
			{ binding: 1, resource: { buffer: w2S } },
			{ binding: 2, resource: { buffer: actBuf } },
			{ binding: 3, resource: { buffer: pairBuf } },
			{ binding: 4, resource: { buffer: uDN } },
			{ binding: 5, resource: { buffer: tileBuf } },
			{ binding: 6, resource: { buffer: wtBuf } },
		];
		if (w2E) dnEntries.push({ binding: 7, resource: { buffer: w2E } });

		const enc = device.createCommandEncoder();
		const pass = enc.beginComputePass();
		pass.setPipeline(pipes.buildTiles);
		pass.setBindGroup(
			0,
			device.createBindGroup({
				layout: pipes.buildTiles.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uPlan } },
					{ binding: 1, resource: { buffer: idBuf } },
					{ binding: 2, resource: { buffer: tileBuf } },
					{ binding: 3, resource: { buffer: indGU } },
					{ binding: 4, resource: { buffer: indDN } },
				],
			}),
		);
		pass.dispatchWorkgroups(1);
		pass.setPipeline(guPipe);
		pass.setBindGroup(0, device.createBindGroup({ layout: guPipe.getBindGroupLayout(0), entries: guEntries }));
		pass.dispatchWorkgroupsIndirect(indGU, 0);
		pass.setPipeline(dnPipe);
		pass.setBindGroup(0, device.createBindGroup({ layout: dnPipe.getBindGroupLayout(0), entries: dnEntries }));
		pass.dispatchWorkgroupsIndirect(indDN, 0);
		pass.setPipeline(pipes.reduceTokens);
		pass.setBindGroup(
			0,
			device.createBindGroup({
				layout: pipes.reduceTokens.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uRed } },
					{ binding: 1, resource: { buffer: pairBuf } },
					{ binding: 2, resource: { buffer: outBuf } },
				],
			}),
		);
		pass.dispatchWorkgroups(Math.ceil(cfg.hidden / 64), cfg.T, 1);
		pass.end();
		device.queue.submit([enc.finish()]);

		const [gotAct, gotOut] = await Promise.all([
			readF32(device, actBuf, ref.act.byteLength),
			readF32(device, outBuf, ref.out.byteLength),
		]);
		let maxActErr = 0;
		let maxOutErr = 0;
		let allFinite = true;
		for (let i = 0; i < ref.act.length; i++) {
			if (!Number.isFinite(gotAct[i]!)) allFinite = false;
			const d = Math.abs(gotAct[i]! - ref.act[i]!);
			if (d > maxActErr) maxActErr = d;
		}
		for (let i = 0; i < ref.out.length; i++) {
			if (!Number.isFinite(gotOut[i]!)) allFinite = false;
			const d = Math.abs(gotOut[i]! - ref.out[i]!);
			if (d > maxOutErr) maxOutErr = d;
		}
		for (const b of [w13D, w13S, w2D, w2S, xBuf, idBuf, wtBuf, actBuf, pairBuf, outBuf, tileBuf, indGU, indDN, uPlan, uGU, uDN, uRed]) {
			b.destroy();
		}
		w13E?.destroy();
		w2E?.destroy();
		return { maxActErr, maxOutErr, allFinite };
	}

	// Tests 3 & 4: K=8 Zipf hot experts (cnt=1..8) with residual add vs CPU reference
	for (const [name, format, seed] of [
		["3_nvfp4_e2e_K8_zipf", "nvfp4", 311],
		["4_mxfp8_e2e_K8_zipf", "mxfp8", 312],
	] as const) {
		const r = await runE2eParity(sgPipes, { format, T: 8, E: 8, topK: 4, hidden: 128, inter: 128, zipf: 2.5, addResidual: true, seed });
		const maxErr = Math.max(r.maxActErr, r.maxOutErr);
		results.push({
			name,
			detail: `${format} K=8 E=8 zipf+res actΔ=${r.maxActErr.toExponential(1)} outΔ=${r.maxOutErr.toExponential(1)}`,
			maxAbsErr: maxErr,
			pass: r.allFinite && maxErr <= 1e-4,
		});
	}

	// Tests 5 & 6: K=1 dedicated branch-free cnt==1 fast path vs CPU reference
	for (const [name, format, seed] of [
		["5_nvfp4_K1_fastpath", "nvfp4", 321],
		["6_mxfp8_K1_fastpath", "mxfp8", 322],
	] as const) {
		const r = await runE2eParity(sgPipes, { format, T: 1, E: 16, topK: 8, hidden: 128, inter: 128, zipf: 0, addResidual: false, seed });
		const maxErr = Math.max(r.maxActErr, r.maxOutErr);
		results.push({
			name,
			detail: `${format} K=1 cnt==1 fastpath actΔ=${r.maxActErr.toExponential(1)} outΔ=${r.maxOutErr.toExponential(1)}`,
			maxAbsErr: maxErr,
			pass: r.allFinite && maxErr <= 1e-4,
		});
	}

	// Test 7: Portable workgroup-reduction fallback (forceWorkgroupFallback=true) across BOTH NVFP4 & MXFP8
	{
		const nv = await runE2eParity(wgPipes, { format: "nvfp4", T: 6, E: 8, topK: 4, hidden: 128, inter: 128, zipf: 2.0, addResidual: true, seed: 331 });
		const mx = await runE2eParity(wgPipes, { format: "mxfp8", T: 6, E: 8, topK: 4, hidden: 128, inter: 128, zipf: 2.0, addResidual: true, seed: 332 });
		const maxErr = Math.max(nv.maxActErr, nv.maxOutErr, mx.maxActErr, mx.maxOutErr);
		results.push({
			name: "7_workgroup_fallback_nvfp4_mxfp8",
			detail: `wg8 fallback K=6 nvΔ=${Math.max(nv.maxActErr, nv.maxOutErr).toExponential(1)} mxΔ=${Math.max(mx.maxActErr, mx.maxOutErr).toExponential(1)}`,
			maxAbsErr: maxErr,
			pass: nv.allFinite && mx.allFinite && maxErr <= 1e-4,
		});
	}

	// Test 8: Non-multiple tail rows (inter=77, hidden=137) across BOTH NVFP4 & MXFP8
	{
		let maxErr = 0;
		let okAll = true;
		for (const [fmt, seed] of [["nvfp4", 341], ["mxfp8", 342]] as const) {
			const rng = mulberry32(seed);
			const T = 7;
			const E = 4;
			const topK = 2;
			const inter = 77;
			const hid = 137;
			const cols = 128;
			const { ids, weights } = makeRoutes(T, topK, E, 1.8, seed + 5);
			const plan = buildKStepMoePlan(ids, T, topK, E);
			const tileBuf = uploadU32(device, plan.tileData, GPUBufferUsage.STORAGE, "t_tail");

			const w13F = Float32Array.from({ length: E * 2 * inter * cols }, () => (rng() * 2 - 1) * 0.25);
			const w13 = fmt === "nvfp4" ? quantizeNVFP4(w13F, E, 2 * inter, cols) : quantizeMXFP8(w13F, E, 2 * inter, cols);
			const xGu = Float32Array.from({ length: T * cols }, () => (rng() * 2 - 1) * 0.5);
			const w13D = uploadBytes(device, w13.weight, GPUBufferUsage.STORAGE, "t_w13d");
			const w13S = uploadBytes(device, w13.scales, GPUBufferUsage.STORAGE, "t_w13s");
			const w13E = fmt === "nvfp4" ? uploadF32(device, (w13 as NVFP4Tensor).expertScales, GPUBufferUsage.STORAGE, "t_w13e") : null;
			const xGuB = uploadF32(device, xGu, GPUBufferUsage.STORAGE, "t_xgu");
			const actB = makeBuf(device, T * topK * inter * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "t_act");
			const uGU = uploadUniform(device, kstepMoeDims(fmt, inter, cols, topK, plan.numTiles), "t_ugu");
			const guPipe = fmt === "nvfp4" ? sgPipes.nvfp4GateUp : sgPipes.mxfp8GateUp;
			const guE: GPUBindGroupEntry[] = [
				{ binding: 0, resource: { buffer: w13D } },
				{ binding: 1, resource: { buffer: w13S } },
				{ binding: 2, resource: { buffer: xGuB } },
				{ binding: 3, resource: { buffer: actB } },
				{ binding: 4, resource: { buffer: uGU } },
				{ binding: 5, resource: { buffer: tileBuf } },
			];
			if (w13E) guE.push({ binding: 6, resource: { buffer: w13E } });

			const w2F = Float32Array.from({ length: E * hid * cols }, () => (rng() * 2 - 1) * 0.25);
			const w2 = fmt === "nvfp4" ? quantizeNVFP4(w2F, E, hid, cols) : quantizeMXFP8(w2F, E, hid, cols);
			const xDn = Float32Array.from({ length: T * topK * cols }, () => (rng() * 2 - 1) * 0.5);
			const w2D = uploadBytes(device, w2.weight, GPUBufferUsage.STORAGE, "t_w2d");
			const w2S = uploadBytes(device, w2.scales, GPUBufferUsage.STORAGE, "t_w2s");
			const w2E = fmt === "nvfp4" ? uploadF32(device, (w2 as NVFP4Tensor).expertScales, GPUBufferUsage.STORAGE, "t_w2e") : null;
			const xDnB = uploadF32(device, xDn, GPUBufferUsage.STORAGE, "t_xdn");
			const wtB = uploadF32(device, weights, GPUBufferUsage.STORAGE, "t_wt");
			const pairB = makeBuf(device, T * topK * hid * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "t_pair");
			const uDN = uploadUniform(device, kstepMoeDims(fmt, hid, cols, topK, plan.numTiles), "t_udn");
			const dnPipe = fmt === "nvfp4" ? sgPipes.nvfp4Down : sgPipes.mxfp8Down;
			const dnE: GPUBindGroupEntry[] = [
				{ binding: 0, resource: { buffer: w2D } },
				{ binding: 1, resource: { buffer: w2S } },
				{ binding: 2, resource: { buffer: xDnB } },
				{ binding: 3, resource: { buffer: pairB } },
				{ binding: 4, resource: { buffer: uDN } },
				{ binding: 5, resource: { buffer: tileBuf } },
				{ binding: 6, resource: { buffer: wtB } },
			];
			if (w2E) dnE.push({ binding: 7, resource: { buffer: w2E } });

			const enc = device.createCommandEncoder();
			const pass = enc.beginComputePass();
			pass.setPipeline(guPipe);
			pass.setBindGroup(0, device.createBindGroup({ layout: guPipe.getBindGroupLayout(0), entries: guE }));
			pass.dispatchWorkgroups(kstepGateUpWorkgroupsX(inter), plan.numTiles, 1);
			pass.setPipeline(dnPipe);
			pass.setBindGroup(0, device.createBindGroup({ layout: dnPipe.getBindGroupLayout(0), entries: dnE }));
			pass.dispatchWorkgroups(kstepDownWorkgroupsX(hid), plan.numTiles, 1);
			pass.end();
			device.queue.submit([enc.finish()]);

			const [gotAct, gotPair] = await Promise.all([
				readF32(device, actB, T * topK * inter * 4),
				readF32(device, pairB, T * topK * hid * 4),
			]);
			const fp4Lut = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6];
			const decF8 = (b: number) => {
				const s = b & 0x80 ? -1 : 1;
				const e = (b >> 3) & 0xf;
				const m = b & 7;
				return e === 0 ? s * m * 0.001953125 : s * (1 + m / 8) * Math.pow(2, e - 7);
			};
			const decW = (tensor: NVFP4Tensor | MXFP8Tensor, gRow: number, c: number) => {
				if (fmt === "nvfp4") {
					const byte = tensor.weight[gRow * (cols / 2) + (c >> 1)]!;
					const nib = c & 1 ? byte >> 4 : byte & 0xf;
					const sc = decF8(tensor.scales[gRow * (cols / 16) + (c >> 4)]!);
					return fp4Lut[nib]! * sc;
				}
				const byte = tensor.weight[gRow * cols + c]!;
				const sb = tensor.scales[gRow * (cols / 32) + (c >> 5)]!;
				const sc = sb === 0 ? 5.877471754e-39 : Math.pow(2, sb - 127);
				return decF8(byte) * sc;
			};
			for (let t = 0; t < T; t++) {
				for (let s = 0; s < topK; s++) {
					const pair = t * topK + s;
					const e = ids[pair]!;
					const gScale = fmt === "nvfp4" ? (w13 as NVFP4Tensor).expertScales[e]! : 1;
					for (let r = 0; r < inter; r++) {
						let g = 0;
						let u = 0;
						const rowG = e * 2 * inter + 2 * r;
						const rowU = rowG + 1;
						for (let c = 0; c < cols; c++) {
							const xv = xGu[t * cols + c]!;
							g += decW(w13, rowG, c) * xv;
							u += decW(w13, rowU, c) * xv;
						}
						g *= gScale;
						u *= gScale;
						const sig = 1 / (1 + Math.exp(-g));
						const want = 4 * Math.tanh(Math.max(-20, Math.min(20, g / 4))) * sig * (25 * Math.tanh(Math.max(-20, Math.min(20, u / 25))));
						const got = gotAct[pair * inter + r]!;
						if (!Number.isFinite(got)) okAll = false;
						const d = Math.abs(got - want);
						if (d > maxErr) maxErr = d;
					}
					const wt = weights[pair]! * (fmt === "nvfp4" ? (w2 as NVFP4Tensor).expertScales[e]! : 1);
					for (let r = 0; r < hid; r++) {
						let acc = 0;
						const gRow = e * hid + r;
						for (let c = 0; c < cols; c++) {
							acc += decW(w2, gRow, c) * xDn[pair * cols + c]!;
						}
						const want = acc * wt;
						const got = gotPair[pair * hid + r]!;
						if (!Number.isFinite(got)) okAll = false;
						const d = Math.abs(got - want);
						if (d > maxErr) maxErr = d;
					}
				}
			}
			for (const b of [tileBuf, w13D, w13S, xGuB, actB, uGU, w2D, w2S, xDnB, wtB, pairB, uDN]) b.destroy();
			w13E?.destroy();
			w2E?.destroy();
		}
		results.push({
			name: "8_nonmult_tail_rows_77_137",
			detail: `NVFP4+MXFP8 inter=77 hid=137 maxΔ=${maxErr.toExponential(1)}`,
			maxAbsErr: maxErr,
			pass: okAll && maxErr <= 1e-4,
		});
	}

	// Tests 9 & 10: Direct GPU-to-GPU parity vs landed TILE_M=4 nvfp4-grouped-moe.ts at real Inkling dims (2304/512, K=8 Zipf)
	if (hasSubgroups) {
		const tile4Pipes = createGroupedMoePipelines(device);
		const fillPipe = device.createComputePipeline({
			layout: "auto",
			compute: { module: device.createShaderModule({ code: FILL_ENTROPY_WGSL }), entryPoint: "main" },
		});
		for (const fmt of ["nvfp4", "mxfp8"] as const) {
			const T = 8;
			const E = 16;
			const topK = 8;
			const hidden = INKLING_HIDDEN;
			const inter = INKLING_INTER;
			const isNV = fmt === "nvfp4";
			const w13Bytes = isNV ? nvfp4ByteLength(E, 2 * inter, hidden) : mxfp8ByteLength(E, 2 * inter, hidden);
			const w2Bytes = isNV ? nvfp4ByteLength(E, hidden, inter) : mxfp8ByteLength(E, hidden, inter);
			const s13Bytes = E * 2 * inter * (hidden / (isNV ? NVFP4_GROUP : MXFP8_GROUP));
			const s2Bytes = E * hidden * (inter / (isNV ? NVFP4_GROUP : MXFP8_GROUP));
			const w13D = makeBuf(device, w13Bytes, GPUBufferUsage.STORAGE, "c_w13d");
			const w13S = makeBuf(device, s13Bytes, GPUBufferUsage.STORAGE, "c_w13s");
			const w2D = makeBuf(device, w2Bytes, GPUBufferUsage.STORAGE, "c_w2d");
			const w2S = makeBuf(device, s2Bytes, GPUBufferUsage.STORAGE, "c_w2s");
			const w13E = isNV ? makeBuf(device, E * 4, GPUBufferUsage.STORAGE, "c_w13e") : null;
			const w2E = isNV ? makeBuf(device, E * 4, GPUBufferUsage.STORAGE, "c_w2e") : null;
			fillEntropy(device, fillPipe, w13D, w13Bytes / 4, isNV ? 601 : 701, 0);
			fillEntropy(device, fillPipe, w13S, s13Bytes / 4, isNV ? 602 : 702, isNV ? 1 : 2);
			fillEntropy(device, fillPipe, w2D, w2Bytes / 4, isNV ? 603 : 703, 0);
			fillEntropy(device, fillPipe, w2S, s2Bytes / 4, isNV ? 604 : 704, isNV ? 1 : 2);
			if (w13E) fillEntropy(device, fillPipe, w13E, E, 605, 4);
			if (w2E) fillEntropy(device, fillPipe, w2E, E, 606, 4);

			const xBuf = makeBuf(device, T * hidden * 4, GPUBufferUsage.STORAGE, "c_x");
			fillEntropy(device, fillPipe, xBuf, T * hidden, isNV ? 607 : 707, 3);
			const { ids, weights } = makeRoutes(T, topK, E, 2.2, isNV ? 608 : 708);
			const idBuf = uploadU32(device, ids, GPUBufferUsage.STORAGE, "c_ids");
			const wtBuf = uploadF32(device, weights, GPUBufferUsage.STORAGE, "c_wts");

			const act8 = makeBuf(device, T * topK * inter * 4, GPUBufferUsage.STORAGE, "c_act8");
			const pair8 = makeBuf(device, T * topK * hidden * 4, GPUBufferUsage.STORAGE, "c_p8");
			const out8 = makeBuf(device, T * hidden * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "c_o8");
			const act4 = makeBuf(device, T * topK * inter * 4, GPUBufferUsage.STORAGE, "c_act4");
			const pair4 = makeBuf(device, T * topK * hidden * 4, GPUBufferUsage.STORAGE, "c_p4");
			const out4 = makeBuf(device, T * hidden * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "c_o4");

			const maxT8 = maxKStepTiles(T, topK, E);
			const maxT4 = maxGroupedTiles(T, topK, E);
			const t8Buf = makeBuf(device, maxT8 * KSTEP_EXPERT_TILE_BYTES, GPUBufferUsage.STORAGE, "c_t8");
			const t4Buf = makeBuf(device, maxT4 * EXPERT_TILE_BYTES, GPUBufferUsage.STORAGE, "c_t4");
			const i8GU = makeBuf(device, 16, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT, "i8gu");
			const i8DN = makeBuf(device, 16, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT, "i8dn");
			const i4GU = makeBuf(device, 16, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT, "i4gu");
			const i4DN = makeBuf(device, 16, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT, "i4dn");

			const uP8 = uploadUniform(device, kstepPlanUniform(T, topK, E, kstepGateUpWorkgroupsX(inter), kstepDownWorkgroupsX(hidden)), "up8");
			const uGU8 = uploadUniform(device, kstepMoeDims(fmt, inter, hidden, topK, maxT8), "ugu8");
			const uDN8 = uploadUniform(device, kstepMoeDims(fmt, hidden, inter, topK, maxT8), "udn8");
			const uP4 = uploadU32(device, groupedPlanUniform(T, topK, E, groupedGateUpWorkgroupsX(inter), groupedDownWorkgroupsX(hidden)), GPUBufferUsage.UNIFORM, "up4");
			const uGU4 = uploadU32(device, groupedMoeDims(fmt, inter, hidden, topK, maxT4), GPUBufferUsage.UNIFORM, "ugu4");
			const uDN4 = uploadU32(device, groupedMoeDims(fmt, hidden, inter, topK, maxT4), GPUBufferUsage.UNIFORM, "udn4");
			const uRed = uploadU32(device, reduceTokensUniform(T, hidden, topK, false), GPUBufferUsage.UNIFORM, "ured");

			const enc = device.createCommandEncoder();
			const pass = enc.beginComputePass();
			// 8-lane TILE_M=8
			pass.setPipeline(sgPipes.buildTiles);
			pass.setBindGroup(0, device.createBindGroup({
				layout: sgPipes.buildTiles.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uP8 } },
					{ binding: 1, resource: { buffer: idBuf } },
					{ binding: 2, resource: { buffer: t8Buf } },
					{ binding: 3, resource: { buffer: i8GU } },
					{ binding: 4, resource: { buffer: i8DN } },
				],
			}));
			pass.dispatchWorkgroups(1);
			const gu8 = isNV ? sgPipes.nvfp4GateUp : sgPipes.mxfp8GateUp;
			const dn8 = isNV ? sgPipes.nvfp4Down : sgPipes.mxfp8Down;
			const gu8E: GPUBindGroupEntry[] = [
				{ binding: 0, resource: { buffer: w13D } },
				{ binding: 1, resource: { buffer: w13S } },
				{ binding: 2, resource: { buffer: xBuf } },
				{ binding: 3, resource: { buffer: act8 } },
				{ binding: 4, resource: { buffer: uGU8 } },
				{ binding: 5, resource: { buffer: t8Buf } },
			];
			if (w13E) gu8E.push({ binding: 6, resource: { buffer: w13E } });
			pass.setPipeline(gu8);
			pass.setBindGroup(0, device.createBindGroup({ layout: gu8.getBindGroupLayout(0), entries: gu8E }));
			pass.dispatchWorkgroupsIndirect(i8GU, 0);
			const dn8E: GPUBindGroupEntry[] = [
				{ binding: 0, resource: { buffer: w2D } },
				{ binding: 1, resource: { buffer: w2S } },
				{ binding: 2, resource: { buffer: act8 } },
				{ binding: 3, resource: { buffer: pair8 } },
				{ binding: 4, resource: { buffer: uDN8 } },
				{ binding: 5, resource: { buffer: t8Buf } },
				{ binding: 6, resource: { buffer: wtBuf } },
			];
			if (w2E) dn8E.push({ binding: 7, resource: { buffer: w2E } });
			pass.setPipeline(dn8);
			pass.setBindGroup(0, device.createBindGroup({ layout: dn8.getBindGroupLayout(0), entries: dn8E }));
			pass.dispatchWorkgroupsIndirect(i8DN, 0);
			pass.setPipeline(sgPipes.reduceTokens);
			pass.setBindGroup(0, device.createBindGroup({
				layout: sgPipes.reduceTokens.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uRed } },
					{ binding: 1, resource: { buffer: pair8 } },
					{ binding: 2, resource: { buffer: out8 } },
				],
			}));
			pass.dispatchWorkgroups(Math.ceil(hidden / 64), T, 1);

			// Landed 32-lane TILE_M=4
			pass.setPipeline(tile4Pipes.buildTiles);
			pass.setBindGroup(0, device.createBindGroup({
				layout: tile4Pipes.buildTiles.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uP4 } },
					{ binding: 1, resource: { buffer: idBuf } },
					{ binding: 2, resource: { buffer: t4Buf } },
					{ binding: 3, resource: { buffer: i4GU } },
					{ binding: 4, resource: { buffer: i4DN } },
				],
			}));
			pass.dispatchWorkgroups(1);
			const gu4 = isNV ? tile4Pipes.nvfp4GateUp : tile4Pipes.mxfp8GateUp;
			const dn4 = isNV ? tile4Pipes.nvfp4Down : tile4Pipes.mxfp8Down;
			const gu4E: GPUBindGroupEntry[] = [
				{ binding: 0, resource: { buffer: w13D } },
				{ binding: 1, resource: { buffer: w13S } },
				{ binding: 2, resource: { buffer: xBuf } },
				{ binding: 3, resource: { buffer: act4 } },
				{ binding: 4, resource: { buffer: uGU4 } },
				{ binding: 5, resource: { buffer: t4Buf } },
			];
			if (w13E) gu4E.push({ binding: 6, resource: { buffer: w13E } });
			pass.setPipeline(gu4);
			pass.setBindGroup(0, device.createBindGroup({ layout: gu4.getBindGroupLayout(0), entries: gu4E }));
			pass.dispatchWorkgroupsIndirect(i4GU, 0);
			const dn4E: GPUBindGroupEntry[] = [
				{ binding: 0, resource: { buffer: w2D } },
				{ binding: 1, resource: { buffer: w2S } },
				{ binding: 2, resource: { buffer: act4 } },
				{ binding: 3, resource: { buffer: pair4 } },
				{ binding: 4, resource: { buffer: uDN4 } },
				{ binding: 5, resource: { buffer: t4Buf } },
				{ binding: 6, resource: { buffer: wtBuf } },
			];
			if (w2E) dn4E.push({ binding: 7, resource: { buffer: w2E } });
			pass.setPipeline(dn4);
			pass.setBindGroup(0, device.createBindGroup({ layout: dn4.getBindGroupLayout(0), entries: dn4E }));
			pass.dispatchWorkgroupsIndirect(i4DN, 0);
			pass.setPipeline(tile4Pipes.reduceTokens);
			pass.setBindGroup(0, device.createBindGroup({
				layout: tile4Pipes.reduceTokens.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uRed } },
					{ binding: 1, resource: { buffer: pair4 } },
					{ binding: 2, resource: { buffer: out4 } },
				],
			}));
			pass.dispatchWorkgroups(Math.ceil(hidden / 64), T, 1);
			pass.end();
			device.queue.submit([enc.finish()]);

			const [g8, g4] = await Promise.all([readF32(device, out8, T * hidden * 4), readF32(device, out4, T * hidden * 4)]);
			let maxErr = 0;
			let maxRel = 0;
			let allFinite = true;
			for (let i = 0; i < g8.length; i++) {
				const a = g8[i]!;
				const b = g4[i]!;
				if (!Number.isFinite(a) || !Number.isFinite(b)) allFinite = false;
				const d = Math.abs(a - b);
				if (d > maxErr) maxErr = d;
				const rel = d / Math.max(1.0, Math.abs(b));
				if (rel > maxRel) maxRel = rel;
			}
			for (const b of [w13D, w13S, w2D, w2S, xBuf, idBuf, wtBuf, act8, pair8, out8, act4, pair4, out4, t8Buf, t4Buf, i8GU, i8DN, i4GU, i4DN, uP8, uGU8, uDN8, uP4, uGU4, uDN4, uRed]) {
				b.destroy();
			}
			w13E?.destroy();
			w2E?.destroy();
			results.push({
				name: isNV ? "9_nvfp4_gpu_vs_tile4_full_K8" : "10_mxfp8_gpu_vs_tile4_full_K8",
				detail: `2304/1152 K=8 Zipf maxΔ=${maxErr.toExponential(1)} rel=${maxRel.toExponential(1)}`,
				maxAbsErr: maxErr,
				pass: allFinite && maxErr <= 1e-4 && maxRel <= 5e-5,
			});
		}
	}

	return results;
}

// ------------------------------------------------------------------ Paired Interleaved K=1..8 Benchmark

function p10AndMedian(samples: number[]): { p10: number; median: number } {
	const s = [...samples].sort((a, b) => a - b);
	const p10 = s[Math.floor((s.length - 1) * 0.1)] ?? s[0] ?? 0;
	const mid = s.length >> 1;
	const median = s.length % 2 === 1 ? s[mid]! : 0.5 * (s[mid - 1]! + s[mid]!);
	return { p10, median };
}

interface ResidentMoeLayer {
	w13D: GPUBuffer;
	w13S: GPUBuffer;
	w2D: GPUBuffer;
	w2S: GPUBuffer;
	w13E?: GPUBuffer;
	w2E?: GPUBuffer;
}

function createResidentLayers(
	device: GPUDevice,
	fillPipe: GPUComputePipeline,
	format: FpFormat,
	count: number,
	seedBase: number,
): ResidentMoeLayer[] {
	const isNV = format === "nvfp4";
	const w13Bytes = isNV ? nvfp4ByteLength(INKLING_EXPERTS, 2 * INKLING_INTER, INKLING_HIDDEN) : mxfp8ByteLength(INKLING_EXPERTS, 2 * INKLING_INTER, INKLING_HIDDEN);
	const w2Bytes = isNV ? nvfp4ByteLength(INKLING_EXPERTS, INKLING_HIDDEN, INKLING_INTER) : mxfp8ByteLength(INKLING_EXPERTS, INKLING_HIDDEN, INKLING_INTER);
	const s13Bytes = INKLING_EXPERTS * 2 * INKLING_INTER * (INKLING_HIDDEN / (isNV ? NVFP4_GROUP : MXFP8_GROUP));
	const s2Bytes = INKLING_EXPERTS * INKLING_HIDDEN * (INKLING_INTER / (isNV ? NVFP4_GROUP : MXFP8_GROUP));
	const layers: ResidentMoeLayer[] = [];
	for (let l = 0; l < count; l++) {
		const w13D = makeBuf(device, w13Bytes, GPUBufferUsage.STORAGE, `r_${format}_w13d_${l}`);
		const w13S = makeBuf(device, s13Bytes, GPUBufferUsage.STORAGE, `r_${format}_w13s_${l}`);
		const w2D = makeBuf(device, w2Bytes, GPUBufferUsage.STORAGE, `r_${format}_w2d_${l}`);
		const w2S = makeBuf(device, s2Bytes, GPUBufferUsage.STORAGE, `r_${format}_w2s_${l}`);
		fillEntropy(device, fillPipe, w13D, w13Bytes / 4, seedBase + l * 10 + 1, 0);
		fillEntropy(device, fillPipe, w13S, s13Bytes / 4, seedBase + l * 10 + 2, isNV ? 1 : 2);
		fillEntropy(device, fillPipe, w2D, w2Bytes / 4, seedBase + l * 10 + 3, 0);
		fillEntropy(device, fillPipe, w2S, s2Bytes / 4, seedBase + l * 10 + 4, isNV ? 1 : 2);
		let w13E: GPUBuffer | undefined;
		let w2E: GPUBuffer | undefined;
		if (isNV) {
			w13E = makeBuf(device, INKLING_EXPERTS * 4, GPUBufferUsage.STORAGE, `r_nv_e13_${l}`);
			w2E = makeBuf(device, INKLING_EXPERTS * 4, GPUBufferUsage.STORAGE, `r_nv_e2_${l}`);
			fillEntropy(device, fillPipe, w13E, INKLING_EXPERTS, seedBase + l * 10 + 5, 4);
			fillEntropy(device, fillPipe, w2E, INKLING_EXPERTS, seedBase + l * 10 + 6, 4);
		}
		layers.push({ w13D, w13S, w2D, w2S, w13E, w2E });
	}
	return layers;
}

function destroyResidentLayers(layers: ResidentMoeLayer[]): void {
	for (const l of layers) {
		l.w13D.destroy();
		l.w13S.destroy();
		l.w2D.destroy();
		l.w2S.destroy();
		l.w13E?.destroy();
		l.w2E?.destroy();
	}
}

async function runSustained48VisitBench(
	device: GPUDevice,
	fillPipe: GPUComputePipeline,
	hasSubgroups: boolean,
): Promise<BenchRowResult[]> {
	const kstepPipes = createKStepMoePipelines(device);
	const tile4Pipes = hasSubgroups ? createGroupedMoePipelines(device) : null;
	const nvLayers = createResidentLayers(device, fillPipe, "nvfp4", RESIDENT_NVFP4_LAYERS, 4100);
	const mxLayers = createResidentLayers(device, fillPipe, "mxfp8", RESIDENT_MXFP8_LAYERS, 5100);

	const maxT = 8;
	const xBuf = makeBuf(device, maxT * INKLING_HIDDEN * 4, GPUBufferUsage.STORAGE, "b_x");
	fillEntropy(device, fillPipe, xBuf, maxT * INKLING_HIDDEN, 4901, 3);
	const actBuf = makeBuf(device, maxT * INKLING_TOPK * INKLING_INTER * 4, GPUBufferUsage.STORAGE, "b_act");
	const pairBuf = makeBuf(device, maxT * INKLING_TOPK * INKLING_HIDDEN * 4, GPUBufferUsage.STORAGE, "b_pair");
	const out8Buf = makeBuf(device, maxT * INKLING_HIDDEN * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "b_out8");
	const out4Buf = makeBuf(device, maxT * INKLING_HIDDEN * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "b_out4");
	const t8Buf = makeBuf(device, maxKStepTiles(maxT, INKLING_TOPK, INKLING_EXPERTS) * KSTEP_EXPERT_TILE_BYTES, GPUBufferUsage.STORAGE, "b_t8");
	const t4Buf = makeBuf(device, maxGroupedTiles(maxT, INKLING_TOPK, INKLING_EXPERTS) * EXPERT_TILE_BYTES, GPUBufferUsage.STORAGE, "b_t4");
	const i8GU = makeBuf(device, 16, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT, "b_i8gu");
	const i8DN = makeBuf(device, 16, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT, "b_i8dn");
	const i4GU = makeBuf(device, 16, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT, "b_i4gu");
	const i4DN = makeBuf(device, 16, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT, "b_i4dn");
	const owned: GPUBuffer[] = [xBuf, actBuf, pairBuf, out8Buf, out4Buf, t8Buf, t4Buf, i8GU, i8DN, i4GU, i4DN];

	const qs = device.createQuerySet({ type: "timestamp", count: 4 });
	const resBuf = makeBuf(device, 32, GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC, "q_res");
	const mapBuf = makeBuf(device, 32, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, "q_map");

	const workloads: Array<{
		label: string;
		format: FpFormat | "combined48";
		nvVisits: number;
		mxVisits: number;
		T: number;
		routing: "uniform" | "zipf";
		zipfExp: number;
		seed: number;
		timedSteps: number;
	}> = [
		{ label: "Sustained 48v (44 NV4+4 MX8, K=1)", format: "combined48", nvVisits: NVFP4_VISITS, mxVisits: MXFP8_VISITS, T: 1, routing: "uniform", zipfExp: 0, seed: 8101, timedSteps: 32 },
		{ label: "Sustained 48v (44 NV4+4 MX8, Zipf, K=4)", format: "combined48", nvVisits: NVFP4_VISITS, mxVisits: MXFP8_VISITS, T: 4, routing: "zipf", zipfExp: 1.1, seed: 8103, timedSteps: 32 },
		{ label: "Sustained 48v (44 NV4+4 MX8, Unif, K=4)", format: "combined48", nvVisits: NVFP4_VISITS, mxVisits: MXFP8_VISITS, T: 4, routing: "uniform", zipfExp: 0, seed: 8102, timedSteps: 32 },
		{ label: "Sustained 48v (44 NV4+4 MX8, Zipf, K=8)", format: "combined48", nvVisits: NVFP4_VISITS, mxVisits: MXFP8_VISITS, T: 8, routing: "zipf", zipfExp: 1.1, seed: 8105, timedSteps: 32 },
		{ label: "Sustained 48v (44 NV4+4 MX8, Unif, K=8)", format: "combined48", nvVisits: NVFP4_VISITS, mxVisits: MXFP8_VISITS, T: 8, routing: "uniform", zipfExp: 0, seed: 8104, timedSteps: 32 },
		{ label: "Sustained 44v NVFP4-only (Zipf, K=8)", format: "nvfp4", nvVisits: NVFP4_VISITS, mxVisits: 0, T: 8, routing: "zipf", zipfExp: 1.1, seed: 8205, timedSteps: 16 },
		{ label: "Sustained 48v MXFP8-only (Zipf, K=8)", format: "mxfp8", nvVisits: 0, mxVisits: 48, T: 8, routing: "zipf", zipfExp: 1.1, seed: 8305, timedSteps: 16 },
	];

	const rows: BenchRowResult[] = [];
	const ROUTE_SETS = 8;
	const WARMUP_STEPS = 4;
	const redWgX = Math.ceil(INKLING_HIDDEN / 64);

	for (const wl of workloads) {
		const routePool = Array.from({ length: ROUTE_SETS }, (_, rIdx) => {
			const r = makeRoutes(wl.T, INKLING_TOPK, INKLING_EXPERTS, wl.zipfExp, wl.seed + rIdx * 97);
			const plan8 = buildKStepMoePlan(r.ids, wl.T, INKLING_TOPK, INKLING_EXPERTS);
			const counts = new Uint32Array(INKLING_EXPERTS);
			for (let i = 0; i < r.ids.length; i++) counts[r.ids[i]!] = (counts[r.ids[i]!] ?? 0) + 1;
			let t4Tiles = 0;
			for (let e = 0; e < INKLING_EXPERTS; e++) if (counts[e]! > 0) t4Tiles += Math.ceil(counts[e]! / 4);
			return {
				...r,
				t8Tiles: plan8.numTiles,
				t4Tiles,
				idBuf: uploadU32(device, r.ids, GPUBufferUsage.STORAGE, `id_${rIdx}`),
				wtBuf: uploadF32(device, r.weights, GPUBufferUsage.STORAGE, `wt_${rIdx}`),
			};
		});

		const maxT8 = maxKStepTiles(wl.T, INKLING_TOPK, INKLING_EXPERTS);
		const maxT4 = maxGroupedTiles(wl.T, INKLING_TOPK, INKLING_EXPERTS);
		const uP8 = uploadUniform(device, kstepPlanUniform(wl.T, INKLING_TOPK, INKLING_EXPERTS, kstepGateUpWorkgroupsX(INKLING_INTER), kstepDownWorkgroupsX(INKLING_HIDDEN)), "up8");
		const uGU8Nv = uploadUniform(device, kstepMoeDims("nvfp4", INKLING_INTER, INKLING_HIDDEN, INKLING_TOPK, maxT8), "ugu8_nv");
		const uDN8Nv = uploadUniform(device, kstepMoeDims("nvfp4", INKLING_HIDDEN, INKLING_INTER, INKLING_TOPK, maxT8), "udn8_nv");
		const uGU8Mx = uploadUniform(device, kstepMoeDims("mxfp8", INKLING_INTER, INKLING_HIDDEN, INKLING_TOPK, maxT8), "ugu8_mx");
		const uDN8Mx = uploadUniform(device, kstepMoeDims("mxfp8", INKLING_HIDDEN, INKLING_INTER, INKLING_TOPK, maxT8), "udn8_mx");
		const uP4 = uploadU32(device, groupedPlanUniform(wl.T, INKLING_TOPK, INKLING_EXPERTS, groupedGateUpWorkgroupsX(INKLING_INTER), groupedDownWorkgroupsX(INKLING_HIDDEN)), GPUBufferUsage.UNIFORM, "up4");
		const uGU4Nv = uploadU32(device, groupedMoeDims("nvfp4", INKLING_INTER, INKLING_HIDDEN, INKLING_TOPK, maxT4), GPUBufferUsage.UNIFORM, "ugu4_nv");
		const uDN4Nv = uploadU32(device, groupedMoeDims("nvfp4", INKLING_HIDDEN, INKLING_INTER, INKLING_TOPK, maxT4), GPUBufferUsage.UNIFORM, "udn4_nv");
		const uGU4Mx = uploadU32(device, groupedMoeDims("mxfp8", INKLING_INTER, INKLING_HIDDEN, INKLING_TOPK, maxT4), GPUBufferUsage.UNIFORM, "ugu4_mx");
		const uDN4Mx = uploadU32(device, groupedMoeDims("mxfp8", INKLING_HIDDEN, INKLING_INTER, INKLING_TOPK, maxT4), GPUBufferUsage.UNIFORM, "udn4_mx");
		const uRed = uploadU32(device, reduceTokensUniform(wl.T, INKLING_HIDDEN, INKLING_TOPK, false), GPUBufferUsage.UNIFORM, "ured");
		const tempUniforms = [uP8, uGU8Nv, uDN8Nv, uGU8Mx, uDN8Mx, uP4, uGU4Nv, uDN4Nv, uGU4Mx, uDN4Mx, uRed];

		const bgPlan8 = routePool.map((rp) =>
			device.createBindGroup({
				layout: kstepPipes.buildTiles.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uP8 } },
					{ binding: 1, resource: { buffer: rp.idBuf } },
					{ binding: 2, resource: { buffer: t8Buf } },
					{ binding: 3, resource: { buffer: i8GU } },
					{ binding: 4, resource: { buffer: i8DN } },
				],
			}),
		);
		const bgPlan4 = tile4Pipes
			? routePool.map((rp) =>
					device.createBindGroup({
						layout: tile4Pipes.buildTiles.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: uP4 } },
							{ binding: 1, resource: { buffer: rp.idBuf } },
							{ binding: 2, resource: { buffer: t4Buf } },
							{ binding: 3, resource: { buffer: i4GU } },
							{ binding: 4, resource: { buffer: i4DN } },
						],
					}),
				)
			: [];
		const bgRed8 = device.createBindGroup({
			layout: kstepPipes.reduceTokens.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: uRed } },
				{ binding: 1, resource: { buffer: pairBuf } },
				{ binding: 2, resource: { buffer: out8Buf } },
			],
		});
		const bgRed4 = tile4Pipes
			? device.createBindGroup({
					layout: tile4Pipes.reduceTokens.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: uRed } },
						{ binding: 1, resource: { buffer: pairBuf } },
						{ binding: 2, resource: { buffer: out4Buf } },
					],
				})
			: null;

		const buildLayerBgs = (
			pipes: typeof kstepPipes | NonNullable<typeof tile4Pipes>,
			layers: ResidentMoeLayer[],
			isNV: boolean,
			uGU: GPUBuffer,
			uDN: GPUBuffer,
			tBuf: GPUBuffer,
		) => {
			const guPipe = isNV ? pipes.nvfp4GateUp : pipes.mxfp8GateUp;
			const dnPipe = isNV ? pipes.nvfp4Down : pipes.mxfp8Down;
			return layers.map((l) => {
				const guE: GPUBindGroupEntry[] = [
					{ binding: 0, resource: { buffer: l.w13D } },
					{ binding: 1, resource: { buffer: l.w13S } },
					{ binding: 2, resource: { buffer: xBuf } },
					{ binding: 3, resource: { buffer: actBuf } },
					{ binding: 4, resource: { buffer: uGU } },
					{ binding: 5, resource: { buffer: tBuf } },
				];
				if (l.w13E) guE.push({ binding: 6, resource: { buffer: l.w13E } });
				const gu = device.createBindGroup({ layout: guPipe.getBindGroupLayout(0), entries: guE });
				const dnByRoute = routePool.map((rp) => {
					const dnE: GPUBindGroupEntry[] = [
						{ binding: 0, resource: { buffer: l.w2D } },
						{ binding: 1, resource: { buffer: l.w2S } },
						{ binding: 2, resource: { buffer: actBuf } },
						{ binding: 3, resource: { buffer: pairBuf } },
						{ binding: 4, resource: { buffer: uDN } },
						{ binding: 5, resource: { buffer: tBuf } },
						{ binding: 6, resource: { buffer: rp.wtBuf } },
					];
					if (l.w2E) dnE.push({ binding: 7, resource: { buffer: l.w2E } });
					return device.createBindGroup({ layout: dnPipe.getBindGroupLayout(0), entries: dnE });
				});
				return { gu, dnByRoute };
			});
		};

		const nvBg8 = buildLayerBgs(kstepPipes, nvLayers, true, uGU8Nv, uDN8Nv, t8Buf);
		const mxBg8 = buildLayerBgs(kstepPipes, mxLayers, false, uGU8Mx, uDN8Mx, t8Buf);
		const nvBg4 = tile4Pipes ? buildLayerBgs(tile4Pipes, nvLayers, true, uGU4Nv, uDN4Nv, t4Buf) : [];
		const mxBg4 = tile4Pipes ? buildLayerBgs(tile4Pipes, mxLayers, false, uGU4Mx, uDN4Mx, t4Buf) : [];

		const encodeStep = (enc: GPUCommandEncoder, useKStep: boolean, qStart: number, stepIdx: number) => {
			if (!useKStep && (!tile4Pipes || !bgRed4)) return;
			const p = enc.beginComputePass({
				timestampWrites: { querySet: qs, beginningOfPassWriteIndex: qStart, endOfPassWriteIndex: qStart + 1 },
			});
			const pipes = useKStep ? kstepPipes : tile4Pipes!;
			const plans = useKStep ? bgPlan8 : bgPlan4;
			const indGU = useKStep ? i8GU : i4GU;
			const indDN = useKStep ? i8DN : i4DN;
			const bgRed = useKStep ? bgRed8 : bgRed4!;
			const nvBgs = useKStep ? nvBg8 : nvBg4;
			const mxBgs = useKStep ? mxBg8 : mxBg4;

			for (let v = 0; v < wl.nvVisits; v++) {
				const rIdx = (stepIdx + v) % ROUTE_SETS;
				const lIdx = (stepIdx + v) % nvLayers.length;
				p.setPipeline(pipes.buildTiles);
				p.setBindGroup(0, plans[rIdx]!);
				p.dispatchWorkgroups(1);
				p.setPipeline(pipes.nvfp4GateUp);
				p.setBindGroup(0, nvBgs[lIdx]!.gu);
				p.dispatchWorkgroupsIndirect(indGU, 0);
				p.setPipeline(pipes.nvfp4Down);
				p.setBindGroup(0, nvBgs[lIdx]!.dnByRoute[rIdx]!);
				p.dispatchWorkgroupsIndirect(indDN, 0);
				p.setPipeline(pipes.reduceTokens);
				p.setBindGroup(0, bgRed);
				p.dispatchWorkgroups(redWgX, wl.T, 1);
			}
			for (let v = 0; v < wl.mxVisits; v++) {
				const rIdx = (stepIdx + wl.nvVisits + v) % ROUTE_SETS;
				const lIdx = (stepIdx + v) % mxLayers.length;
				p.setPipeline(pipes.buildTiles);
				p.setBindGroup(0, plans[rIdx]!);
				p.dispatchWorkgroups(1);
				p.setPipeline(pipes.mxfp8GateUp);
				p.setBindGroup(0, mxBgs[lIdx]!.gu);
				p.dispatchWorkgroupsIndirect(indGU, 0);
				p.setPipeline(pipes.mxfp8Down);
				p.setBindGroup(0, mxBgs[lIdx]!.dnByRoute[rIdx]!);
				p.dispatchWorkgroupsIndirect(indDN, 0);
				p.setPipeline(pipes.reduceTokens);
				p.setBindGroup(0, bgRed);
				p.dispatchWorkgroups(redWgX, wl.T, 1);
			}
			p.end();
		};

		const t4Samples: number[] = [];
		const t8Samples: number[] = [];
		const ratioSamples: number[] = [];

		for (let step = -WARMUP_STEPS; step < wl.timedSteps; step++) {
			const enc = device.createCommandEncoder();
			const runKStepFirst = (step & 1) === 1;
			const sIdx = Math.max(0, step);
			if (runKStepFirst) {
				encodeStep(enc, true, 0, sIdx);
				encodeStep(enc, false, 2, sIdx);
			} else {
				encodeStep(enc, false, 0, sIdx);
				encodeStep(enc, true, 2, sIdx);
			}
			enc.resolveQuerySet(qs, 0, tile4Pipes ? 4 : 2, resBuf, 0);
			enc.copyBufferToBuffer(resBuf, 0, mapBuf, 0, tile4Pipes ? 32 : 16);
			device.queue.submit([enc.finish()]);
			await mapBuf.mapAsync(GPUMapMode.READ);
			const q = new BigUint64Array(mapBuf.getMappedRange(0, tile4Pipes ? 32 : 16).slice(0));
			mapBuf.unmap();
			if (step >= 0) {
				const d0 = Number(q[1]! - q[0]!) / 1e6;
				const d1 = tile4Pipes ? Number(q[3]! - q[2]!) / 1e6 : 0;
				const ms8 = runKStepFirst ? d0 : d1;
				const ms4 = runKStepFirst ? d1 : d0;
				if (ms8 > 0) t8Samples.push(ms8);
				if (ms4 > 0) t4Samples.push(ms4);
				if (ms8 > 0 && ms4 > 0) ratioSamples.push(ms4 / ms8);
			}
		}

		// Verify final-visit output equality & non-zero finiteness between M8 and M4
		let outputMaxDiff = 0;
		let outputVerified = false;
		if (tile4Pipes) {
			const [y8, y4] = await Promise.all([
				readF32(device, out8Buf, wl.T * INKLING_HIDDEN * 4),
				readF32(device, out4Buf, wl.T * INKLING_HIDDEN * 4),
			]);
			let finite = true;
			let nonZero = false;
			for (let i = 0; i < y8.length; i++) {
				const a = y8[i]!;
				const b = y4[i]!;
				if (!Number.isFinite(a) || !Number.isFinite(b)) finite = false;
				if (Math.abs(a) > 1e-6) nonZero = true;
				const d = Math.abs(a - b);
				if (d > outputMaxDiff) outputMaxDiff = d;
			}
			outputVerified = finite && nonZero && outputMaxDiff <= 2e-4;
		}

		const s8 = p10AndMedian(t8Samples);
		const s4 = p10AndMedian(t4Samples);
		const sr = p10AndMedian(ratioSamples);
		const avgActive = Math.round(routePool.reduce((a, r) => a + r.activeExperts, 0) / ROUTE_SETS);
		const avgT4 = Math.round(routePool.reduce((a, r) => a + r.t4Tiles, 0) / ROUTE_SETS);
		const avgT8 = Math.round(routePool.reduce((a, r) => a + r.t8Tiles, 0) / ROUTE_SETS);
		const totalBytes = avgActive * (wl.nvVisits * BYTES_PER_NVFP4_EXPERT + wl.mxVisits * BYTES_PER_MXFP8_EXPERT);

		rows.push({
			label: wl.label,
			format: wl.format,
			routing: wl.routing,
			tokens: wl.T,
			visitsPerStep: wl.nvVisits + wl.mxVisits,
			timedSteps: wl.timedSteps,
			activeExperts: avgActive,
			tile4Tiles: avgT4,
			tile8Tiles: avgT8,
			tile4P10Ms: s4.p10,
			tile4MedianMs: s4.median,
			tile8P10Ms: s8.p10,
			tile8MedianMs: s8.median,
			pairedMedianSpeedup: sr.median,
			speedupP10: s8.p10 > 0 ? s4.p10 / s8.p10 : 0,
			effGBs: s8.median > 0 ? totalBytes / 1e9 / (s8.median / 1e3) : 0,
			msPerTok: s8.median / wl.T,
			outputMaxDiff,
			outputVerified,
		});

		for (const rp of routePool) {
			rp.idBuf.destroy();
			rp.wtBuf.destroy();
		}
		for (const b of tempUniforms) b.destroy();
	}

	destroyResidentLayers(nvLayers);
	destroyResidentLayers(mxLayers);
	qs.destroy();
	resBuf.destroy();
	mapBuf.destroy();
	for (const b of owned) b.destroy();
	return rows;
}

// ------------------------------------------------------------------ Safe DOM Dashboard

function el<K extends keyof HTMLElementTagNameMap>(
	tag: K,
	attrs: Record<string, string> = {},
	text?: string,
): HTMLElementTagNameMap[K] {
	const node = document.createElement(tag);
	for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
	if (text !== undefined) node.textContent = text;
	return node;
}

function renderSummary(root: HTMLElement, status: HTMLElement, summary: BenchSummary): void {
	const { adapter, streamingCeilingGBs, residentLayers, parity, parityPassed, benchmarks, gpuLifecycle, gpuErrors, ok } = summary;
	const c1 = benchmarks.find((r) => r.format === "combined48" && r.tokens === 1);
	const c4Z = benchmarks.find((r) => r.format === "combined48" && r.tokens === 4 && r.routing === "zipf");
	const c8Z = benchmarks.find((r) => r.format === "combined48" && r.tokens === 8 && r.routing === "zipf");

	status.className = ok ? "sub" : "sub fail";
	status.textContent = `${adapter.vendor} / ${adapter.architecture} · ${parityPassed}/${parity.length} Parity ${ok ? "PASS" : "FAIL"} · Stream ${streamingCeilingGBs.toFixed(0)} GB/s · Resident ${residentLayers.nvfp4} NVFP4 + ${residentLayers.mxfp8} MXFP8 (${residentLayers.residentGB.toFixed(2)} GB) · Devices ${gpuLifecycle.devicesCreated}/${gpuLifecycle.devicesDestroyed} · GPU errs=${gpuErrors.length}`;

	const cards = el("div", { class: "cards" });
	const addCard = (label: string, val: string, detail: string, cls: string) => {
		const c = el("div", { class: "card" });
		c.append(el("div", { class: "label" }, label), el("div", { class: `val ${cls}` }, val), el("div", { class: "detail" }, detail));
		cards.append(c);
	};
	addCard("GPU Parity (SG8 + WG8)", `${parityPassed}/${parity.length} ${ok ? "PASS" : "FAIL"}`, "K=1/8 + fallback + tails + hoisted M4", ok ? "ok" : "fail");
	if (c1) {
		addCard(
			"Sustained 48v (K=1)",
			`${c1.tile8MedianMs.toFixed(2)} ms`,
			`${c1.tile4MedianMs.toFixed(2)} ms M4 → ${c1.pairedMedianSpeedup.toFixed(2)}x · ${c1.effGBs.toFixed(0)} GB/s`,
			c1.pairedMedianSpeedup >= 1.0 ? "ok" : "fail",
		);
	}
	if (c4Z) {
		addCard(
			"Sustained 48v (K=4 Zipf)",
			`${c4Z.tile8MedianMs.toFixed(2)} ms`,
			`${c4Z.tile4MedianMs.toFixed(2)} ms M4 → ${c4Z.pairedMedianSpeedup.toFixed(2)}x (${c4Z.msPerTok.toFixed(2)} ms/tok)`,
			c4Z.pairedMedianSpeedup >= 1.0 ? "ok" : "fail",
		);
	}
	if (c8Z) {
		addCard(
			"Sustained 48v (K=8 Zipf)",
			`${c8Z.tile8MedianMs.toFixed(2)} ms`,
			`${c8Z.tile4MedianMs.toFixed(2)} ms M4 → ${c8Z.pairedMedianSpeedup.toFixed(2)}x (${c8Z.msPerTok.toFixed(2)} ms/tok)`,
			c8Z.pairedMedianSpeedup >= 1.0 ? "ok" : "fail",
		);
	}
	root.append(cards);

	const bTable = el("table");
	const bHead = el("thead");
	const bHr = el("tr");
	for (const h of ["Sustained 48v MoE Workload (32 tokens, 1 ts/tok)", "Tiles (M4→M8)", "Hoisted M4 (med)", "8L M8 (med)", "Paired Med ×", "Active GB/s", "ms/tok", "Out Δ"]) {
		bHr.append(el("th", {}, h));
	}
	bHead.append(bHr);
	const bBody = el("tbody");
	for (const r of benchmarks) {
		const tr = el("tr");
		tr.append(
			el("td", {}, r.label),
			el("td", {}, `${r.tile4Tiles} → ${r.tile8Tiles}`),
			el("td", {}, `${r.tile4MedianMs.toFixed(2)} ms`),
			el("td", { class: "ok" }, `${r.tile8MedianMs.toFixed(2)} ms`),
			el("td", { class: r.pairedMedianSpeedup >= 1.0 ? "ok" : "fail" }, `${r.pairedMedianSpeedup.toFixed(2)}x`),
			el("td", {}, `${r.effGBs.toFixed(0)}`),
			el("td", {}, `${r.msPerTok.toFixed(2)}`),
			el("td", { class: r.outputVerified ? "ok" : "fail" }, r.outputVerified ? `${r.outputMaxDiff.toExponential(1)}` : "FAIL"),
		);
		bBody.append(tr);
	}
	bTable.append(bHead, bBody);
	const wrap = el("div", { class: "table-wrap" });
	wrap.append(bTable);

	const pGrid = el("div", { class: "parity-grid" });
	for (const p of parity) {
		const item = el("div", { class: "parity-item" });
		item.append(
			el("span", { class: "parity-name" }, p.name),
			el("span", { class: "parity-detail" }, p.detail),
			el("span", { class: p.pass ? "ok" : "fail" }, p.pass ? "PASS" : "FAIL"),
		);
		pGrid.append(item);
	}

	root.append(wrap, pGrid, el("div", { class: "foot" }, summary.note));
}

async function main(): Promise<void> {
	const root = document.getElementById("app")!;
	const status = el("div", { class: "sub" }, "Initializing Chrome WebGPU adapter...");
	root.replaceChildren(
		el("h1", {}, "Inkling 2 Mini — 8-Lane TILE_M=8 Native NVFP4 & MXFP8 Speculative MoE (K=1..8)"),
		status,
	);

	if (
		new URLSearchParams(window.location.search).get("view") === "result" ||
		window.location.pathname.endsWith("/saved")
	) {
		status.textContent = "Loading saved WebGPU verification result...";
		try {
			const res = await fetch("./result", { cache: "no-store" });
			const saved = (await res.json()) as BenchSummary | null;
			if (!saved || !Array.isArray(saved.benchmarks) || !Array.isArray(saved.parity)) {
				status.textContent = "No completed WebGPU run cached yet — open / to execute live verification.";
				return;
			}
			renderSummary(root, status, saved);
		} catch (err: unknown) {
			status.className = "sub fail";
			status.textContent = `Failed to load saved result: ${err instanceof Error ? err.message : String(err)}`;
		}
		return;
	}

	let devicesCreated = 0;
	let devicesDestroyed = 0;
	const gpuErrors: string[] = [];

	const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
	if (!adapter) {
		status.className = "sub fail";
		status.textContent = "FAIL: No WebGPU adapter available.";
		return;
	}
	const info = adapter.info;
	const hasSubgroups = adapter.features.has("subgroups");
	const hasTimestamp = adapter.features.has("timestamp-query");
	if (!hasTimestamp) {
		status.className = "sub fail";
		status.textContent = "FAIL: WebGPU timestamp-query feature required for real GPU timing.";
		return;
	}

	const requiredFeatures: GPUFeatureName[] = ["timestamp-query"];
	if (hasSubgroups) requiredFeatures.push("subgroups");
	const device = await adapter.requestDevice({
		requiredFeatures,
		requiredLimits: {
			maxBufferSize: adapter.limits.maxBufferSize,
			maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
		},
	});
	devicesCreated++;
	device.addEventListener("uncapturederror", (ev: Event) => {
		const e = ev as GPUUncapturedErrorEvent;
		gpuErrors.push(e.error?.message || String(e.error));
	});

	const releaseDevice = () => {
		if (devicesDestroyed < devicesCreated) {
			device.destroy();
			devicesDestroyed++;
		}
	};

	try {
		status.textContent = "Step 1/2: Measuring streaming ceiling & running 10 strict NVFP4/MXFP8 K=1..8 parity tests...";
		const fillPipe = device.createComputePipeline({
			layout: "auto",
			compute: { module: device.createShaderModule({ code: FILL_ENTROPY_WGSL }), entryPoint: "main" },
		});
		const streamingCeilingGBs = await measureStreamingCeilingGBs(device, fillPipe);
		const parity = await runParitySuite(device, hasSubgroups);

		status.textContent = "Step 2/2: Sustained 48-visit x 32-token cold-residency A/B (3.82 GB: 3 NVFP4 + 2 MXFP8) vs landed hoisted TILE_M=4...";
		const benchmarks = await runSustained48VisitBench(device, fillPipe, hasSubgroups);

		releaseDevice();

		const parityPassed = parity.filter((p) => p.pass).length;
		const allOutOk = !hasSubgroups || benchmarks.every((b) => b.outputVerified);
		const ok = parityPassed === parity.length && allOutOk && gpuErrors.length === 0 && devicesCreated === devicesDestroyed;
		const residentGB =
			(RESIDENT_NVFP4_LAYERS * INKLING_EXPERTS * BYTES_PER_NVFP4_EXPERT +
				RESIDENT_MXFP8_LAYERS * INKLING_EXPERTS * BYTES_PER_MXFP8_EXPERT) / 1e9;

		const summary: BenchSummary = {
			ok,
			adapter: { vendor: info.vendor, architecture: info.architecture, subgroups: hasSubgroups, timestampQuery: hasTimestamp },
			streamingCeilingGBs,
			residentLayers: { nvfp4: RESIDENT_NVFP4_LAYERS, mxfp8: RESIDENT_MXFP8_LAYERS, residentGB },
			parity,
			parityPassed,
			parityTotal: parity.length,
			benchmarks,
			gpuLifecycle: { devicesCreated, devicesDestroyed },
			gpuErrors,
			note: "Sustained 48-visit (44 NVFP4 + 4 MXFP8) x 32 back-to-back tokens, 1 timestamp pair per full 48v token (eliminating 65.5 us tick quantization), cycling 3 distinct NVFP4 + 2 distinct MXFP8 128-expert published Inkling 2304/1152 layers (3.82 GB resident, >35x SLC) vs landed hoisted TILE_M=4 (nvfp4-grouped-moe.ts). MoE component only; excludes dense/attn/sconv and full 18.89 GB end-to-end tok/s.",
		};

		renderSummary(root, status, summary);

		await fetch("./done", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify(summary),
		});
	} catch (err: unknown) {
		releaseDevice();
		const msg = err instanceof Error ? err.stack || err.message : String(err);
		status.className = "sub fail";
		status.textContent = `RUN FAILED: ${err instanceof Error ? err.message : String(err)}`;
		await fetch("./done", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify({ ok: false, error: msg, gpuLifecycle: { devicesCreated, devicesDestroyed }, gpuErrors }),
		});
	}
}

void main();
