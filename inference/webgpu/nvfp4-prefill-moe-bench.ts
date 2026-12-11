// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Live Chrome WebGPU verification & same-round paired interleaved A/B benchmark
// for `nvfp4-prefill-moe.ts` (2D tiled TILE_M=16) vs landed `nvfp4-grouped-moe.ts` (TILE_M=4).
//
// Scope: Synthetic incompressible-entropy full-128-expert Inkling 2 Mini MoE geometry
// (hidden=2304, inter=1152, E=128, topK=8; 6 distinct NVFP4 + 2 distinct MXFP8 layers = 5.54 GB
// resident, >25x SLC) & strict CPU/GPU parity. Scaled 48-visit totals (44 NVFP4 + 4 MXFP8)
// report MoE component time only and do not represent full 18.89 GB end-to-end TTFT or perplexity.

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
	PREFILL_EXPERT_TILE_BYTES,
	PREFILL_EXPERT_TILE_U32S,
	buildPrefillMoePlan,
	createPrefillMoePipelines,
	maxPrefillTiles,
	prefillDownWorkgroupsX,
	prefillGateUpWorkgroupsX,
	prefillMoeDims,
	prefillPlanUniform,
	referencePrefillMoe,
} from "./nvfp4-prefill-moe.ts";

const INKLING_HIDDEN = 2304;
const INKLING_INTER = 1152; // published fcd43a4 intermediateSize (w13 [128, 2304, 1152 B], w2 [128, 2304, 576 B])
const INKLING_EXPERTS = 128;
const INKLING_TOPK = 8;
const NVFP4_VISITS = 44;
const MXFP8_VISITS = 4;
const RESIDENT_NVFP4_LAYERS = 6; // 6 x 573.3 MB = 3.44 GB distinct resident cold layers
const RESIDENT_MXFP8_LAYERS = 2; // 2 x 1051.1 MB = 2.10 GB distinct resident cold layers

// GPU PRNG entropy filler:
// mode 0: raw u32 bits (NVFP4 nibbles / MXFP8 bytes with bounded exponents)
// mode 1: valid finite F8E4M3 scale bytes (0x1c..0x33 -> 0.0117..0.34375, realistic Inkling magnitude, zero NaN/Inf)
// mode 2: valid finite UE8M0 scale bytes (112..119 -> 2^-15..2^-8, realistic Inkling magnitude)
// mode 3: bounded f32 activations (-0.4..0.4)
// mode 4: positive f32 expertScales (0.05..0.25)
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
		// Mask byte bit 6 off when exponent is 0xf (avoid MXFP8 NaN 0x7f/0xff) while keeping full entropy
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
	zipf: boolean,
	seed: number,
): { ids: Uint32Array; weights: Float32Array } {
	const rng = mulberry32(seed);
	const ids = new Uint32Array(numTokens * topK);
	const weights = new Float32Array(numTokens * topK);
	for (let t = 0; t < numTokens; t++) {
		const used = new Set<number>();
		let wSum = 0;
		for (let s = 0; s < topK; s++) {
			let e: number;
			do {
				e = zipf
					? Math.min(numExperts - 1, Math.floor(Math.pow(rng(), 2.2) * numExperts))
					: Math.floor(rng() * numExperts);
			} while (used.has(e));
			used.add(e);
			ids[t * topK + s] = e;
			const w = 0.2 + rng();
			weights[t * topK + s] = w;
			wSum += w;
		}
		for (let s = 0; s < topK; s++) weights[t * topK + s] = weights[t * topK + s]! / wSum;
	}
	return { ids, weights };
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
	buf: GPUBuffer,
	wordCount: number,
	seed: number,
	mode: 0 | 1 | 2 | 3 | 4,
): void {
	const ab = new ArrayBuffer(16);
	new Uint32Array(ab).set([wordCount, seed >>> 0, mode, 0]);
	const uBuf = uploadUniform(device, ab, "fill_u");
	const bg = device.createBindGroup({
		layout: fillPipe.getBindGroupLayout(0),
		entries: [
			{ binding: 0, resource: { buffer: uBuf } },
			{ binding: 1, resource: { buffer: buf } },
		],
	});
	const totalWg = Math.ceil(wordCount / 256);
	const wgX = Math.min(totalWg, 65535);
	const wgY = Math.ceil(totalWg / 65535);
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
	const bytes = 256 * 1024 * 1024;
	const src = makeBuf(device, bytes, GPUBufferUsage.STORAGE, "st_src");
	const sink = makeBuf(device, 65536 * 16, GPUBufferUsage.STORAGE, "st_sink");
	fillEntropy(device, fillPipe, src, bytes / 4, 0x24681357, 0);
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
	const resBuf = makeBuf(device, 16, GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC, "st_res");
	const mapBuf = makeBuf(device, 16, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, "st_map");
	const times: number[] = [];
	for (let r = 0; r < 6; r++) {
		const enc = device.createCommandEncoder();
		const pass = enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } });
		pass.setPipeline(pipe);
		pass.setBindGroup(0, bg);
		pass.dispatchWorkgroups(256);
		pass.end();
		enc.resolveQuerySet(qs, 0, 2, resBuf, 0);
		enc.copyBufferToBuffer(resBuf, 0, mapBuf, 0, 16);
		device.queue.submit([enc.finish()]);
		await mapBuf.mapAsync(GPUMapMode.READ);
		const arr = new BigUint64Array(mapBuf.getMappedRange(0, 16).slice(0));
		mapBuf.unmap();
		const ms = Number(arr[1]! - arr[0]!) / 1e6;
		if (r >= 2 && ms > 0) times.push(ms);
	}
	src.destroy();
	sink.destroy();
	qs.destroy();
	resBuf.destroy();
	mapBuf.destroy();
	times.sort((a, b) => a - b);
	return bytes / 1e9 / ((times[0] ?? 1) / 1e3);
}

// ------------------------------------------------------------------ Types

interface ParityCaseResult {
	name: string;
	detail: string;
	maxAbsErr: number;
	pass: boolean;
}

interface BenchRowResult {
	label: string;
	format: FpFormat | "combined48";
	routing: "uniform" | "zipf";
	tokens: number;
	tile4Tiles: number;
	tile16Tiles: number;
	tile4P10Ms: number;
	tile4MedianMs: number;
	tile16P10Ms: number;
	tile16MedianMs: number;
	pairedMedianSpeedup: number;
	speedupP10: number;
	tflops: number;
	tokPerSec: number;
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
	const prefillPipes = createPrefillMoePipelines(device);
	const results: ParityCaseResult[] = [];

	// Tests 1 & 2: GPU TILE_M=16 planner bit-exact vs CPU buildPrefillMoePlan (shared-mem <=2048 & global >2048)
	for (const tc of [
		{ name: "1_planner_gpu_vs_cpu_T64_zipf", T: 64, topK: 8, E: 128, zipf: true, seed: 201 },
		{ name: "2_planner_gpu_vs_cpu_T300_global", T: 300, topK: 8, E: 128, zipf: false, seed: 202 },
	]) {
		const { ids } = makeRoutes(tc.T, tc.topK, tc.E, tc.zipf, tc.seed);
		const cpuPlan = buildPrefillMoePlan(ids, tc.T, tc.topK, tc.E);
		const maxT = maxPrefillTiles(tc.T, tc.topK, tc.E);
		const uBuf = uploadUniform(
			device,
			prefillPlanUniform(tc.T, tc.topK, tc.E, prefillGateUpWorkgroupsX(INKLING_INTER), prefillDownWorkgroupsX(INKLING_HIDDEN)),
			"pl_u",
		);
		const idBuf = uploadU32(device, ids, GPUBufferUsage.STORAGE, "pl_ids");
		const tileBuf = makeBuf(device, maxT * PREFILL_EXPERT_TILE_BYTES, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "pl_t");
		const indGU = makeBuf(device, 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.INDIRECT, "pl_gu");
		const indDN = makeBuf(device, 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.INDIRECT, "pl_dn");
		const enc = device.createCommandEncoder();
		const pass = enc.beginComputePass();
		pass.setPipeline(prefillPipes.buildTiles);
		pass.setBindGroup(
			0,
			device.createBindGroup({
				layout: prefillPipes.buildTiles.getBindGroupLayout(0),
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
			readU32(device, tileBuf, cpuPlan.numTiles * PREFILL_EXPERT_TILE_BYTES),
			readU32(device, indGU, 12),
			readU32(device, indDN, 12),
		]);
		let diffs = 0;
		for (let i = 0; i < cpuPlan.numTiles * PREFILL_EXPERT_TILE_U32S; i++) {
			if (gotTiles[i] !== cpuPlan.tileData[i]) diffs++;
		}
		const indOk =
			gotGU[0] === prefillGateUpWorkgroupsX(INKLING_INTER) && gotGU[1] === cpuPlan.numTiles && gotGU[2] === 1 &&
			gotDN[0] === prefillDownWorkgroupsX(INKLING_HIDDEN) && gotDN[1] === cpuPlan.numTiles && gotDN[2] === 1;
		uBuf.destroy();
		idBuf.destroy();
		tileBuf.destroy();
		indGU.destroy();
		indDN.destroy();
		results.push({
			name: tc.name,
			detail: `T=${tc.T} pairs=${tc.T * tc.topK} tiles=${cpuPlan.numTiles} wordDiffs=${diffs} indirect=${indOk}`,
			maxAbsErr: diffs,
			pass: diffs === 0 && indOk,
		});
	}

	// Helper: full GPU e2e (planner -> prefillGateUp -> prefillDown -> reduceTokens) vs referencePrefillMoe
	async function runE2eParity(cfg: {
		name: string;
		format: FpFormat;
		T: number;
		E: number;
		topK: number;
		hidden: number;
		inter: number;
		zipf: boolean;
		addResidual: boolean;
		seed: number;
	}): Promise<ParityCaseResult> {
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
		const { ids, weights } = makeRoutes(cfg.T, cfg.topK, cfg.E, cfg.zipf, cfg.seed + 17);

		const ref = referencePrefillMoe(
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

		const maxT = maxPrefillTiles(cfg.T, cfg.topK, cfg.E);
		const w13DataBuf = uploadBytes(device, w13.weight, GPUBufferUsage.STORAGE, "w13d");
		const w13ScaleBuf = uploadBytes(device, w13.scales, GPUBufferUsage.STORAGE, "w13s");
		const w2DataBuf = uploadBytes(device, w2.weight, GPUBufferUsage.STORAGE, "w2d");
		const w2ScaleBuf = uploadBytes(device, w2.scales, GPUBufferUsage.STORAGE, "w2s");
		const w13ExpBuf =
			cfg.format === "nvfp4" ? uploadF32(device, (w13 as NVFP4Tensor).expertScales, GPUBufferUsage.STORAGE, "w13e") : null;
		const w2ExpBuf =
			cfg.format === "nvfp4" ? uploadF32(device, (w2 as NVFP4Tensor).expertScales, GPUBufferUsage.STORAGE, "w2e") : null;

		const xBuf = uploadF32(device, x, GPUBufferUsage.STORAGE, "x");
		const idBuf = uploadU32(device, ids, GPUBufferUsage.STORAGE, "ids");
		const wtBuf = uploadF32(device, weights, GPUBufferUsage.STORAGE, "wts");
		const actBuf = makeBuf(device, cfg.T * cfg.topK * cfg.inter * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "act");
		const pairBuf = makeBuf(device, cfg.T * cfg.topK * cfg.hidden * 4, GPUBufferUsage.STORAGE, "pair");
		const outBuf = uploadF32(device, residual, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "out");
		const tileBuf = makeBuf(device, maxT * PREFILL_EXPERT_TILE_BYTES, GPUBufferUsage.STORAGE, "tiles");
		const indGU = makeBuf(device, 16, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT, "igu");
		const indDN = makeBuf(device, 16, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT, "idn");

		const uPlan = uploadUniform(
			device,
			prefillPlanUniform(cfg.T, cfg.topK, cfg.E, prefillGateUpWorkgroupsX(cfg.inter), prefillDownWorkgroupsX(cfg.hidden)),
			"u_pl",
		);
		const uGU = uploadUniform(device, prefillMoeDims(cfg.format, cfg.inter, cfg.hidden, cfg.topK, maxT), "u_gu");
		const uDN = uploadUniform(device, prefillMoeDims(cfg.format, cfg.hidden, cfg.inter, cfg.topK, maxT), "u_dn");
		const uRed = uploadU32(device, reduceTokensUniform(cfg.T, cfg.hidden, cfg.topK, cfg.addResidual), GPUBufferUsage.UNIFORM, "u_red");

		const guPipe = cfg.format === "nvfp4" ? prefillPipes.nvfp4GateUp : prefillPipes.mxfp8GateUp;
		const dnPipe = cfg.format === "nvfp4" ? prefillPipes.nvfp4Down : prefillPipes.mxfp8Down;

		const guEntries: GPUBindGroupEntry[] = [
			{ binding: 0, resource: { buffer: w13DataBuf } },
			{ binding: 1, resource: { buffer: w13ScaleBuf } },
			{ binding: 2, resource: { buffer: xBuf } },
			{ binding: 3, resource: { buffer: actBuf } },
			{ binding: 4, resource: { buffer: uGU } },
			{ binding: 5, resource: { buffer: tileBuf } },
		];
		if (w13ExpBuf) guEntries.push({ binding: 6, resource: { buffer: w13ExpBuf } });

		const dnEntries: GPUBindGroupEntry[] = [
			{ binding: 0, resource: { buffer: w2DataBuf } },
			{ binding: 1, resource: { buffer: w2ScaleBuf } },
			{ binding: 2, resource: { buffer: actBuf } },
			{ binding: 3, resource: { buffer: pairBuf } },
			{ binding: 4, resource: { buffer: uDN } },
			{ binding: 5, resource: { buffer: tileBuf } },
			{ binding: 6, resource: { buffer: wtBuf } },
		];
		if (w2ExpBuf) dnEntries.push({ binding: 7, resource: { buffer: w2ExpBuf } });

		const enc = device.createCommandEncoder();
		const pass = enc.beginComputePass();
		pass.setPipeline(prefillPipes.buildTiles);
		pass.setBindGroup(
			0,
			device.createBindGroup({
				layout: prefillPipes.buildTiles.getBindGroupLayout(0),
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
		pass.setPipeline(prefillPipes.reduceTokens);
		pass.setBindGroup(
			0,
			device.createBindGroup({
				layout: prefillPipes.reduceTokens.getBindGroupLayout(0),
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
		const maxErr = Math.max(maxActErr, maxOutErr);

		for (const b of [w13DataBuf, w13ScaleBuf, w2DataBuf, w2ScaleBuf, xBuf, idBuf, wtBuf, actBuf, pairBuf, outBuf, tileBuf, indGU, indDN, uPlan, uGU, uDN, uRed]) {
			b.destroy();
		}
		w13ExpBuf?.destroy();
		w2ExpBuf?.destroy();

		return {
			name: cfg.name,
			detail: `${cfg.format} T=${cfg.T} E=${cfg.E} ${cfg.zipf ? "zipf" : "unif"} actΔ=${maxActErr.toExponential(1)} outΔ=${maxOutErr.toExponential(1)}`,
			maxAbsErr: maxErr,
			pass: allFinite && maxErr <= 1e-4,
		};
	}

	results.push(await runE2eParity({ name: "3_nvfp4_e2e_T24_uniform", format: "nvfp4", T: 24, E: 8, topK: 4, hidden: 256, inter: 128, zipf: false, addResidual: true, seed: 203 }));
	results.push(await runE2eParity({ name: "4_mxfp8_e2e_T24_uniform", format: "mxfp8", T: 24, E: 8, topK: 4, hidden: 256, inter: 128, zipf: false, addResidual: true, seed: 204 }));
	results.push(await runE2eParity({ name: "5_nvfp4_zipf_multi_tile_T48", format: "nvfp4", T: 48, E: 16, topK: 4, hidden: 256, inter: 128, zipf: true, addResidual: false, seed: 205 }));
	results.push(await runE2eParity({ name: "6_mxfp8_zipf_multi_tile_T48", format: "mxfp8", T: 48, E: 16, topK: 4, hidden: 256, inter: 128, zipf: true, addResidual: false, seed: 206 }));

	// Tests 7 & 8: Non-64-aligned output row tails (gateUp inter=77 -> 154 raw rows; down hidden=137)
	for (const fmt of ["nvfp4", "mxfp8"] as const) {
		const rng = mulberry32(fmt === "nvfp4" ? 207 : 208);
		const T = 20;
		const E = 4;
		const topK = 2;
		const guIn = 128;
		const guOut = 77; // non-mult of 32 (raw 154 non-mult of 64!)
		const dnIn = 128;
		const dnOut = 137; // non-mult of 64!
		const { ids, weights } = makeRoutes(T, topK, E, true, fmt === "nvfp4" ? 307 : 308);
		const plan = buildPrefillMoePlan(ids, T, topK, E);
		const tileBuf = uploadU32(device, plan.tileData, GPUBufferUsage.STORAGE, "tail_t");

		// GateUp tail check (77 inter rows)
		const w13F32 = Float32Array.from({ length: E * 2 * guOut * guIn }, () => (rng() * 2 - 1) * 0.25);
		const w2DummyF32 = Float32Array.from({ length: E * guIn * guOut }, () => 0);
		const w13 = fmt === "nvfp4" ? quantizeNVFP4(w13F32, E, 2 * guOut, guIn) : quantizeMXFP8(w13F32, E, 2 * guOut, guIn);
		// Build CPU reference for GateUp alone (pass dummy w2 -> we check ref.act)
		const xGu = Float32Array.from({ length: T * guIn }, () => (rng() * 2 - 1) * 0.5);
		const refGu = referencePrefillMoe(
			fmt,
			w13,
			fmt === "nvfp4" ? quantizeNVFP4(new Float32Array(E * 128 * 128), E, 128, 128) : quantizeMXFP8(new Float32Array(E * 128 * 128), E, 128, 128),
			xGu,
			ids,
			weights,
			T,
			topK,
		).act;
		void w2DummyF32;

		const w13D = uploadBytes(device, w13.weight, GPUBufferUsage.STORAGE, "t_w13d");
		const w13S = uploadBytes(device, w13.scales, GPUBufferUsage.STORAGE, "t_w13s");
		const w13E = fmt === "nvfp4" ? uploadF32(device, (w13 as NVFP4Tensor).expertScales, GPUBufferUsage.STORAGE, "t_w13e") : null;
		const xGuB = uploadF32(device, xGu, GPUBufferUsage.STORAGE, "t_xgu");
		const actB = makeBuf(device, T * topK * guOut * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "t_act");
		const uGU = uploadUniform(device, prefillMoeDims(fmt, guOut, guIn, topK, plan.numTiles), "t_ugu");
		const guPipe = fmt === "nvfp4" ? prefillPipes.nvfp4GateUp : prefillPipes.mxfp8GateUp;
		const guEntries: GPUBindGroupEntry[] = [
			{ binding: 0, resource: { buffer: w13D } },
			{ binding: 1, resource: { buffer: w13S } },
			{ binding: 2, resource: { buffer: xGuB } },
			{ binding: 3, resource: { buffer: actB } },
			{ binding: 4, resource: { buffer: uGU } },
			{ binding: 5, resource: { buffer: tileBuf } },
		];
		if (w13E) guEntries.push({ binding: 6, resource: { buffer: w13E } });

		// Down tail check (137 hidden rows)
		const w2F32 = Float32Array.from({ length: E * dnOut * dnIn }, () => (rng() * 2 - 1) * 0.25);
		const w2 = fmt === "nvfp4" ? quantizeNVFP4(w2F32, E, dnOut, dnIn) : quantizeMXFP8(w2F32, E, dnOut, dnIn);
		const xDn = Float32Array.from({ length: T * topK * dnIn }, () => (rng() * 2 - 1) * 0.4);
		const w2D = uploadBytes(device, w2.weight, GPUBufferUsage.STORAGE, "t_w2d");
		const w2S = uploadBytes(device, w2.scales, GPUBufferUsage.STORAGE, "t_w2s");
		const w2E = fmt === "nvfp4" ? uploadF32(device, (w2 as NVFP4Tensor).expertScales, GPUBufferUsage.STORAGE, "t_w2e") : null;
		const xDnB = uploadF32(device, xDn, GPUBufferUsage.STORAGE, "t_xdn");
		const wtB = uploadF32(device, weights, GPUBufferUsage.STORAGE, "t_wt");
		const pairB = makeBuf(device, T * topK * dnOut * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "t_pair");
		const uDN = uploadUniform(device, prefillMoeDims(fmt, dnOut, dnIn, topK, plan.numTiles), "t_udn");
		const dnPipe = fmt === "nvfp4" ? prefillPipes.nvfp4Down : prefillPipes.mxfp8Down;
		const dnEntries: GPUBindGroupEntry[] = [
			{ binding: 0, resource: { buffer: w2D } },
			{ binding: 1, resource: { buffer: w2S } },
			{ binding: 2, resource: { buffer: xDnB } },
			{ binding: 3, resource: { buffer: pairB } },
			{ binding: 4, resource: { buffer: uDN } },
			{ binding: 5, resource: { buffer: tileBuf } },
			{ binding: 6, resource: { buffer: wtB } },
		];
		if (w2E) dnEntries.push({ binding: 7, resource: { buffer: w2E } });

		const enc = device.createCommandEncoder();
		const pass = enc.beginComputePass();
		pass.setPipeline(guPipe);
		pass.setBindGroup(0, device.createBindGroup({ layout: guPipe.getBindGroupLayout(0), entries: guEntries }));
		pass.dispatchWorkgroups(prefillGateUpWorkgroupsX(guOut), plan.numTiles, 1);
		pass.setPipeline(dnPipe);
		pass.setBindGroup(0, device.createBindGroup({ layout: dnPipe.getBindGroupLayout(0), entries: dnEntries }));
		pass.dispatchWorkgroups(prefillDownWorkgroupsX(dnOut), plan.numTiles, 1);
		pass.end();
		device.queue.submit([enc.finish()]);

		const [gotAct, gotPair] = await Promise.all([
			readF32(device, actB, T * topK * guOut * 4),
			readF32(device, pairB, T * topK * dnOut * 4),
		]);
		let maxGuErr = 0;
		for (let i = 0; i < refGu.length; i++) {
			const d = Math.abs(gotAct[i]! - refGu[i]!);
			if (d > maxGuErr) maxGuErr = d;
		}
		// Dequantize w2 on CPU via quantize+dequantize to check PairOut exactness for dnOut=137
		const w2Deq =
			fmt === "nvfp4"
				? (await import("./fp-formats.ts")).dequantizeNVFP4(w2 as NVFP4Tensor)
				: (await import("./fp-formats.ts")).dequantizeMXFP8(w2 as MXFP8Tensor);
		let maxDnErr = 0;
		for (let p = 0; p < T * topK; p++) {
			const e = ids[p]!;
			const rw = weights[p]!;
			for (let r = 0; r < dnOut; r++) {
				let acc = 0;
				const wb = (e * dnOut + r) * dnIn;
				const xb = p * dnIn;
				for (let c = 0; c < dnIn; c++) acc += w2Deq[wb + c]! * xDn[xb + c]!;
				const d = Math.abs(gotPair[p * dnOut + r]! - acc * rw);
				if (d > maxDnErr) maxDnErr = d;
			}
		}
		const maxErr = Math.max(maxGuErr, maxDnErr);
		for (const b of [tileBuf, w13D, w13S, xGuB, actB, uGU, w2D, w2S, xDnB, wtB, pairB, uDN]) b.destroy();
		w13E?.destroy();
		w2E?.destroy();
		results.push({
			name: fmt === "nvfp4" ? "7_nvfp4_nonmult_rows_gu77_dn137" : "8_mxfp8_nonmult_rows_gu77_dn137",
			detail: `${fmt} tail rows inter=77 hid=137 guΔ=${maxGuErr.toExponential(1)} dnΔ=${maxDnErr.toExponential(1)}`,
			maxAbsErr: maxErr,
			pass: maxErr <= 1e-4,
		});
	}

	// Tests 9 & 10: Direct GPU-to-GPU parity vs landed TILE_M=4 nvfp4-grouped-moe.ts at real Inkling dims (2304/1152)
	if (hasSubgroups) {
		const tile4Pipes = createGroupedMoePipelines(device);
		const fillPipe = device.createComputePipeline({
			layout: "auto",
			compute: { module: device.createShaderModule({ code: FILL_ENTROPY_WGSL }), entryPoint: "main" },
		});
		for (const fmt of ["nvfp4", "mxfp8"] as const) {
			const T = 64;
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
			fillEntropy(device, fillPipe, w13D, w13Bytes / 4, isNV ? 401 : 501, 0);
			fillEntropy(device, fillPipe, w13S, s13Bytes / 4, isNV ? 402 : 502, isNV ? 1 : 2);
			fillEntropy(device, fillPipe, w2D, w2Bytes / 4, isNV ? 403 : 503, 0);
			fillEntropy(device, fillPipe, w2S, s2Bytes / 4, isNV ? 404 : 504, isNV ? 1 : 2);
			if (w13E) fillEntropy(device, fillPipe, w13E, E, 405, 4);
			if (w2E) fillEntropy(device, fillPipe, w2E, E, 406, 4);

			const xBuf = makeBuf(device, T * hidden * 4, GPUBufferUsage.STORAGE, "c_x");
			fillEntropy(device, fillPipe, xBuf, T * hidden, isNV ? 407 : 507, 3);
			const { ids, weights } = makeRoutes(T, topK, E, true, isNV ? 408 : 508);
			const idBuf = uploadU32(device, ids, GPUBufferUsage.STORAGE, "c_ids");
			const wtBuf = uploadF32(device, weights, GPUBufferUsage.STORAGE, "c_wts");

			const act16 = makeBuf(device, T * topK * inter * 4, GPUBufferUsage.STORAGE, "c_act16");
			const pair16 = makeBuf(device, T * topK * hidden * 4, GPUBufferUsage.STORAGE, "c_p16");
			const out16 = makeBuf(device, T * hidden * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "c_o16");
			const act4 = makeBuf(device, T * topK * inter * 4, GPUBufferUsage.STORAGE, "c_act4");
			const pair4 = makeBuf(device, T * topK * hidden * 4, GPUBufferUsage.STORAGE, "c_p4");
			const out4 = makeBuf(device, T * hidden * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "c_o4");

			const maxT16 = maxPrefillTiles(T, topK, E);
			const maxT4 = maxGroupedTiles(T, topK, E);
			const t16Buf = makeBuf(device, maxT16 * PREFILL_EXPERT_TILE_BYTES, GPUBufferUsage.STORAGE, "c_t16");
			const t4Buf = makeBuf(device, maxT4 * EXPERT_TILE_BYTES, GPUBufferUsage.STORAGE, "c_t4");
			const i16GU = makeBuf(device, 16, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT, "i16gu");
			const i16DN = makeBuf(device, 16, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT, "i16dn");
			const i4GU = makeBuf(device, 16, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT, "i4gu");
			const i4DN = makeBuf(device, 16, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT, "i4dn");

			const uP16 = uploadUniform(device, prefillPlanUniform(T, topK, E, prefillGateUpWorkgroupsX(inter), prefillDownWorkgroupsX(hidden)), "up16");
			const uGU16 = uploadUniform(device, prefillMoeDims(fmt, inter, hidden, topK, maxT16), "ugu16");
			const uDN16 = uploadUniform(device, prefillMoeDims(fmt, hidden, inter, topK, maxT16), "udn16");
			const uP4 = uploadU32(device, groupedPlanUniform(T, topK, E, groupedGateUpWorkgroupsX(inter), groupedDownWorkgroupsX(hidden)), GPUBufferUsage.UNIFORM, "up4");
			const uGU4 = uploadU32(device, groupedMoeDims(fmt, inter, hidden, topK, maxT4), GPUBufferUsage.UNIFORM, "ugu4");
			const uDN4 = uploadU32(device, groupedMoeDims(fmt, hidden, inter, topK, maxT4), GPUBufferUsage.UNIFORM, "udn4");
			const uRed = uploadU32(device, reduceTokensUniform(T, hidden, topK, false), GPUBufferUsage.UNIFORM, "ured");

			const enc = device.createCommandEncoder();
			const pass = enc.beginComputePass();
			// TILE_M=16
			pass.setPipeline(prefillPipes.buildTiles);
			pass.setBindGroup(0, device.createBindGroup({
				layout: prefillPipes.buildTiles.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uP16 } },
					{ binding: 1, resource: { buffer: idBuf } },
					{ binding: 2, resource: { buffer: t16Buf } },
					{ binding: 3, resource: { buffer: i16GU } },
					{ binding: 4, resource: { buffer: i16DN } },
				],
			}));
			pass.dispatchWorkgroups(1);
			const gu16 = isNV ? prefillPipes.nvfp4GateUp : prefillPipes.mxfp8GateUp;
			const dn16 = isNV ? prefillPipes.nvfp4Down : prefillPipes.mxfp8Down;
			const gu16E: GPUBindGroupEntry[] = [
				{ binding: 0, resource: { buffer: w13D } },
				{ binding: 1, resource: { buffer: w13S } },
				{ binding: 2, resource: { buffer: xBuf } },
				{ binding: 3, resource: { buffer: act16 } },
				{ binding: 4, resource: { buffer: uGU16 } },
				{ binding: 5, resource: { buffer: t16Buf } },
			];
			if (w13E) gu16E.push({ binding: 6, resource: { buffer: w13E } });
			pass.setPipeline(gu16);
			pass.setBindGroup(0, device.createBindGroup({ layout: gu16.getBindGroupLayout(0), entries: gu16E }));
			pass.dispatchWorkgroupsIndirect(i16GU, 0);
			const dn16E: GPUBindGroupEntry[] = [
				{ binding: 0, resource: { buffer: w2D } },
				{ binding: 1, resource: { buffer: w2S } },
				{ binding: 2, resource: { buffer: act16 } },
				{ binding: 3, resource: { buffer: pair16 } },
				{ binding: 4, resource: { buffer: uDN16 } },
				{ binding: 5, resource: { buffer: t16Buf } },
				{ binding: 6, resource: { buffer: wtBuf } },
			];
			if (w2E) dn16E.push({ binding: 7, resource: { buffer: w2E } });
			pass.setPipeline(dn16);
			pass.setBindGroup(0, device.createBindGroup({ layout: dn16.getBindGroupLayout(0), entries: dn16E }));
			pass.dispatchWorkgroupsIndirect(i16DN, 0);
			pass.setPipeline(prefillPipes.reduceTokens);
			pass.setBindGroup(0, device.createBindGroup({
				layout: prefillPipes.reduceTokens.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uRed } },
					{ binding: 1, resource: { buffer: pair16 } },
					{ binding: 2, resource: { buffer: out16 } },
				],
			}));
			pass.dispatchWorkgroups(Math.ceil(hidden / 64), T, 1);

			// TILE_M=4 (landed nvfp4-grouped-moe.ts)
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

			const [g16, g4] = await Promise.all([readF32(device, out16, T * hidden * 4), readF32(device, out4, T * hidden * 4)]);
			let maxErr = 0;
			let maxRel = 0;
			let allFinite = true;
			for (let i = 0; i < g16.length; i++) {
				const a = g16[i]!;
				const b = g4[i]!;
				if (!Number.isFinite(a) || !Number.isFinite(b)) allFinite = false;
				const d = Math.abs(a - b);
				if (d > maxErr) maxErr = d;
				const rel = d / Math.max(1.0, Math.abs(b));
				if (rel > maxRel) maxRel = rel;
			}
			for (const b of [w13D, w13S, w2D, w2S, xBuf, idBuf, wtBuf, act16, pair16, out16, act4, pair4, out4, t16Buf, t4Buf, i16GU, i16DN, i4GU, i4DN, uP16, uGU16, uDN16, uP4, uGU4, uDN4, uRed]) {
				b.destroy();
			}
			w13E?.destroy();
			w2E?.destroy();
			results.push({
				name: isNV ? "9_nvfp4_gpu_vs_tile4_fullshape_T64" : "10_mxfp8_gpu_vs_tile4_fullshape_T64",
				detail: `Inkling ${INKLING_HIDDEN}/${INKLING_INTER} T=64 TILE_M=16 vs TILE_M=4 maxΔ=${maxErr.toExponential(1)} rel=${maxRel.toExponential(1)}`,
				maxAbsErr: maxErr,
				pass: allFinite && maxErr <= 1e-4 && maxRel <= 5e-5,
			});
		}
	}

	return results;
}

// ------------------------------------------------------------------ Paired Interleaved Benchmark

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

async function runFormatBench(
	device: GPUDevice,
	fillPipe: GPUComputePipeline,
	format: FpFormat,
	numLayers: number,
	hasSubgroups: boolean,
): Promise<BenchRowResult[]> {
	const isNV = format === "nvfp4";
	const prefillPipes = createPrefillMoePipelines(device);
	const tile4Pipes = hasSubgroups ? createGroupedMoePipelines(device) : null;

	const owned: GPUBuffer[] = [];
	const alloc = (sz: number, lbl: string, usage = GPUBufferUsage.STORAGE) => {
		const b = makeBuf(device, sz, usage, lbl);
		owned.push(b);
		return b;
	};

	const w13Bytes = isNV
		? nvfp4ByteLength(INKLING_EXPERTS, 2 * INKLING_INTER, INKLING_HIDDEN)
		: mxfp8ByteLength(INKLING_EXPERTS, 2 * INKLING_INTER, INKLING_HIDDEN);
	const w2Bytes = isNV
		? nvfp4ByteLength(INKLING_EXPERTS, INKLING_HIDDEN, INKLING_INTER)
		: mxfp8ByteLength(INKLING_EXPERTS, INKLING_HIDDEN, INKLING_INTER);
	const s13Bytes = INKLING_EXPERTS * 2 * INKLING_INTER * (INKLING_HIDDEN / (isNV ? NVFP4_GROUP : MXFP8_GROUP));
	const s2Bytes = INKLING_EXPERTS * INKLING_HIDDEN * (INKLING_INTER / (isNV ? NVFP4_GROUP : MXFP8_GROUP));

	const layers: ResidentMoeLayer[] = [];
	for (let l = 0; l < numLayers; l++) {
		const sb = (isNV ? 0x10000 : 0x20000) + l * 19;
		const w13D = alloc(w13Bytes, `w13d_${l}`);
		const w13S = alloc(s13Bytes, `w13s_${l}`);
		const w2D = alloc(w2Bytes, `w2d_${l}`);
		const w2S = alloc(s2Bytes, `w2s_${l}`);
		fillEntropy(device, fillPipe, w13D, w13Bytes / 4, sb + 1, 0);
		fillEntropy(device, fillPipe, w13S, s13Bytes / 4, sb + 2, isNV ? 1 : 2);
		fillEntropy(device, fillPipe, w2D, w2Bytes / 4, sb + 3, 0);
		fillEntropy(device, fillPipe, w2S, s2Bytes / 4, sb + 4, isNV ? 1 : 2);
		let w13E: GPUBuffer | undefined;
		let w2E: GPUBuffer | undefined;
		if (isNV) {
			w13E = alloc(INKLING_EXPERTS * 4, `w13e_${l}`);
			w2E = alloc(INKLING_EXPERTS * 4, `w2e_${l}`);
			fillEntropy(device, fillPipe, w13E, INKLING_EXPERTS, sb + 5, 4);
			fillEntropy(device, fillPipe, w2E, INKLING_EXPERTS, sb + 6, 4);
		}
		layers.push({ w13D, w13S, w2D, w2S, w13E, w2E });
	}

	const maxT = 256;
	const xBuf = alloc(maxT * INKLING_HIDDEN * 4, "b_x");
	const actBuf = alloc(maxT * INKLING_TOPK * INKLING_INTER * 4, "b_act");
	const pairBuf = alloc(maxT * INKLING_TOPK * INKLING_HIDDEN * 4, "b_pair");
	const outBuf = alloc(maxT * INKLING_HIDDEN * 4, "b_out");
	fillEntropy(device, fillPipe, xBuf, maxT * INKLING_HIDDEN, 0x33001, 3);

	const maxT16 = maxPrefillTiles(maxT, INKLING_TOPK, INKLING_EXPERTS);
	const maxT4 = maxGroupedTiles(maxT, INKLING_TOPK, INKLING_EXPERTS);
	const t16Buf = alloc(maxT16 * PREFILL_EXPERT_TILE_BYTES, "b_t16");
	const t4Buf = alloc(maxT4 * EXPERT_TILE_BYTES, "b_t4");
	const i16GU = alloc(16, "b_i16gu", GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT);
	const i16DN = alloc(16, "b_i16dn", GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT);
	const i4GU = alloc(16, "b_i4gu", GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT);
	const i4DN = alloc(16, "b_i4dn", GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT);
	await device.queue.onSubmittedWorkDone();

	const qs = device.createQuerySet({ type: "timestamp", count: 2 });
	const resBuf = makeBuf(device, 16, GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC, "b_ts_res");
	const mapBuf = makeBuf(device, 16, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, "b_ts_map");
	async function timePass(encode: (pass: GPUComputePassEncoder) => void): Promise<number> {
		const enc = device.createCommandEncoder();
		const pass = enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } });
		encode(pass);
		pass.end();
		enc.resolveQuerySet(qs, 0, 2, resBuf, 0);
		enc.copyBufferToBuffer(resBuf, 0, mapBuf, 0, 16);
		device.queue.submit([enc.finish()]);
		await mapBuf.mapAsync(GPUMapMode.READ);
		const arr = new BigUint64Array(mapBuf.getMappedRange(0, 16).slice(0));
		mapBuf.unmap();
		return Number(arr[1]! - arr[0]!) / 1e6;
	}

	const rows: BenchRowResult[] = [];
	const gu16Pipe = isNV ? prefillPipes.nvfp4GateUp : prefillPipes.mxfp8GateUp;
	const dn16Pipe = isNV ? prefillPipes.nvfp4Down : prefillPipes.mxfp8Down;
	const gu4Pipe = tile4Pipes ? (isNV ? tile4Pipes.nvfp4GateUp : tile4Pipes.mxfp8GateUp) : null;
	const dn4Pipe = tile4Pipes ? (isNV ? tile4Pipes.nvfp4Down : tile4Pipes.mxfp8Down) : null;

	const configs: Array<{ T: number; routing: "uniform" | "zipf" }> = [
		{ T: 64, routing: "uniform" },
		{ T: 128, routing: "uniform" },
		{ T: 256, routing: "uniform" },
		{ T: 256, routing: "zipf" },
	];

	for (const cfg of configs) {
		const T = cfg.T;
		const zipf = cfg.routing === "zipf";
		const { ids, weights } = makeRoutes(T, INKLING_TOPK, INKLING_EXPERTS, zipf, (isNV ? 700 : 800) + T + (zipf ? 1 : 0));
		const plan16 = buildPrefillMoePlan(ids, T, INKLING_TOPK, INKLING_EXPERTS);
		const idBuf = uploadU32(device, ids, GPUBufferUsage.STORAGE, "r_ids");
		const wtBuf = uploadF32(device, weights, GPUBufferUsage.STORAGE, "r_wts");
		const uP16 = uploadUniform(
			device,
			prefillPlanUniform(T, INKLING_TOPK, INKLING_EXPERTS, prefillGateUpWorkgroupsX(INKLING_INTER), prefillDownWorkgroupsX(INKLING_HIDDEN)),
			"r_up16",
		);
		const uGU16 = uploadUniform(device, prefillMoeDims(format, INKLING_INTER, INKLING_HIDDEN, INKLING_TOPK, maxT16), "r_ugu16");
		const uDN16 = uploadUniform(device, prefillMoeDims(format, INKLING_HIDDEN, INKLING_INTER, INKLING_TOPK, maxT16), "r_udn16");
		const uP4 = uploadU32(
			device,
			groupedPlanUniform(T, INKLING_TOPK, INKLING_EXPERTS, groupedGateUpWorkgroupsX(INKLING_INTER), groupedDownWorkgroupsX(INKLING_HIDDEN)),
			GPUBufferUsage.UNIFORM,
			"r_up4",
		);
		const uGU4 = uploadU32(device, groupedMoeDims(format, INKLING_INTER, INKLING_HIDDEN, INKLING_TOPK, maxT4), GPUBufferUsage.UNIFORM, "r_ugu4");
		const uDN4 = uploadU32(device, groupedMoeDims(format, INKLING_HIDDEN, INKLING_INTER, INKLING_TOPK, maxT4), GPUBufferUsage.UNIFORM, "r_udn4");
		const uRed = uploadU32(device, reduceTokensUniform(T, INKLING_HIDDEN, INKLING_TOPK, true), GPUBufferUsage.UNIFORM, "r_ured");

		const bgPlan16 = device.createBindGroup({
			layout: prefillPipes.buildTiles.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: uP16 } },
				{ binding: 1, resource: { buffer: idBuf } },
				{ binding: 2, resource: { buffer: t16Buf } },
				{ binding: 3, resource: { buffer: i16GU } },
				{ binding: 4, resource: { buffer: i16DN } },
			],
		});
		const bgRed = device.createBindGroup({
			layout: prefillPipes.reduceTokens.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: uRed } },
				{ binding: 1, resource: { buffer: pairBuf } },
				{ binding: 2, resource: { buffer: outBuf } },
			],
		});
		const gu16Bgs = layers.map((L) => {
			const e: GPUBindGroupEntry[] = [
				{ binding: 0, resource: { buffer: L.w13D } },
				{ binding: 1, resource: { buffer: L.w13S } },
				{ binding: 2, resource: { buffer: xBuf } },
				{ binding: 3, resource: { buffer: actBuf } },
				{ binding: 4, resource: { buffer: uGU16 } },
				{ binding: 5, resource: { buffer: t16Buf } },
			];
			if (L.w13E) e.push({ binding: 6, resource: { buffer: L.w13E } });
			return device.createBindGroup({ layout: gu16Pipe.getBindGroupLayout(0), entries: e });
		});
		const dn16Bgs = layers.map((L) => {
			const e: GPUBindGroupEntry[] = [
				{ binding: 0, resource: { buffer: L.w2D } },
				{ binding: 1, resource: { buffer: L.w2S } },
				{ binding: 2, resource: { buffer: actBuf } },
				{ binding: 3, resource: { buffer: pairBuf } },
				{ binding: 4, resource: { buffer: uDN16 } },
				{ binding: 5, resource: { buffer: t16Buf } },
				{ binding: 6, resource: { buffer: wtBuf } },
			];
			if (L.w2E) e.push({ binding: 7, resource: { buffer: L.w2E } });
			return device.createBindGroup({ layout: dn16Pipe.getBindGroupLayout(0), entries: e });
		});

		const redWgX = Math.ceil(INKLING_HIDDEN / 64);
		const runTile16 = (pass: GPUComputePassEncoder) => {
			for (let l = 0; l < numLayers; l++) {
				pass.setPipeline(prefillPipes.buildTiles);
				pass.setBindGroup(0, bgPlan16);
				pass.dispatchWorkgroups(1);
				pass.setPipeline(gu16Pipe);
				pass.setBindGroup(0, gu16Bgs[l]!);
				pass.dispatchWorkgroupsIndirect(i16GU, 0);
				pass.setPipeline(dn16Pipe);
				pass.setBindGroup(0, dn16Bgs[l]!);
				pass.dispatchWorkgroupsIndirect(i16DN, 0);
				pass.setPipeline(prefillPipes.reduceTokens);
				pass.setBindGroup(0, bgRed);
				pass.dispatchWorkgroups(redWgX, T, 1);
			}
		};

		let runTile4: ((pass: GPUComputePassEncoder) => void) | null = null;
		let tile4Tiles = 0;
		if (tile4Pipes && gu4Pipe && dn4Pipe) {
			// Count exact TILE_M=4 tiles for reporting
			const counts = new Uint32Array(INKLING_EXPERTS);
			for (let i = 0; i < ids.length; i++) counts[ids[i]!]!++;
			for (let e = 0; e < INKLING_EXPERTS; e++) tile4Tiles += Math.ceil(counts[e]! / 4);
			const bgPlan4 = device.createBindGroup({
				layout: tile4Pipes.buildTiles.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uP4 } },
					{ binding: 1, resource: { buffer: idBuf } },
					{ binding: 2, resource: { buffer: t4Buf } },
					{ binding: 3, resource: { buffer: i4GU } },
					{ binding: 4, resource: { buffer: i4DN } },
				],
			});
			const bgRed4 = device.createBindGroup({
				layout: tile4Pipes.reduceTokens.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uRed } },
					{ binding: 1, resource: { buffer: pairBuf } },
					{ binding: 2, resource: { buffer: outBuf } },
				],
			});
			const gu4Bgs = layers.map((L) => {
				const e: GPUBindGroupEntry[] = [
					{ binding: 0, resource: { buffer: L.w13D } },
					{ binding: 1, resource: { buffer: L.w13S } },
					{ binding: 2, resource: { buffer: xBuf } },
					{ binding: 3, resource: { buffer: actBuf } },
					{ binding: 4, resource: { buffer: uGU4 } },
					{ binding: 5, resource: { buffer: t4Buf } },
				];
				if (L.w13E) e.push({ binding: 6, resource: { buffer: L.w13E } });
				return device.createBindGroup({ layout: gu4Pipe.getBindGroupLayout(0), entries: e });
			});
			const dn4Bgs = layers.map((L) => {
				const e: GPUBindGroupEntry[] = [
					{ binding: 0, resource: { buffer: L.w2D } },
					{ binding: 1, resource: { buffer: L.w2S } },
					{ binding: 2, resource: { buffer: actBuf } },
					{ binding: 3, resource: { buffer: pairBuf } },
					{ binding: 4, resource: { buffer: uDN4 } },
					{ binding: 5, resource: { buffer: t4Buf } },
					{ binding: 6, resource: { buffer: wtBuf } },
				];
				if (L.w2E) e.push({ binding: 7, resource: { buffer: L.w2E } });
				return device.createBindGroup({ layout: dn4Pipe.getBindGroupLayout(0), entries: e });
			});
			runTile4 = (pass: GPUComputePassEncoder) => {
				for (let l = 0; l < numLayers; l++) {
					pass.setPipeline(tile4Pipes.buildTiles);
					pass.setBindGroup(0, bgPlan4);
					pass.dispatchWorkgroups(1);
					pass.setPipeline(gu4Pipe);
					pass.setBindGroup(0, gu4Bgs[l]!);
					pass.dispatchWorkgroupsIndirect(i4GU, 0);
					pass.setPipeline(dn4Pipe);
					pass.setBindGroup(0, dn4Bgs[l]!);
					pass.dispatchWorkgroupsIndirect(i4DN, 0);
					pass.setPipeline(tile4Pipes.reduceTokens);
					pass.setBindGroup(0, bgRed4);
					pass.dispatchWorkgroups(redWgX, T, 1);
				}
			};
		}

		// Warmup + 5-round same-round paired interleaved timing
		await timePass(runTile16);
		if (runTile4) await timePass(runTile4);
		const s16: number[] = [];
		const s4: number[] = [];
		const ratios: number[] = [];
		for (let r = 0; r < 5; r++) {
			if (r % 2 === 0) {
				const t16 = (await timePass(runTile16)) / numLayers;
				s16.push(t16);
				if (runTile4) {
					const t4 = (await timePass(runTile4)) / numLayers;
					s4.push(t4);
					ratios.push(t4 / t16);
				}
			} else {
				let t4 = 0;
				if (runTile4) {
					t4 = (await timePass(runTile4)) / numLayers;
					s4.push(t4);
				}
				const t16 = (await timePass(runTile16)) / numLayers;
				s16.push(t16);
				if (runTile4) ratios.push(t4 / t16);
			}
		}
		const st16 = p10AndMedian(s16);
		const st4 = s4.length ? p10AndMedian(s4) : { p10: 0, median: 0 };
		const pairedMedianSpeedup = ratios.length ? p10AndMedian(ratios).median : 0;
		// Exact FLOPs per visit: 6 * T * topK * hidden * inter
		const visitFlops = 6 * T * INKLING_TOPK * INKLING_HIDDEN * INKLING_INTER;
		rows.push({
			label: `${format.toUpperCase()} 1-visit (${cfg.routing}, T=${T})`,
			format,
			routing: cfg.routing,
			tokens: T,
			tile4Tiles,
			tile16Tiles: plan16.numTiles,
			tile4P10Ms: st4.p10,
			tile4MedianMs: st4.median,
			tile16P10Ms: st16.p10,
			tile16MedianMs: st16.median,
			pairedMedianSpeedup,
			speedupP10: st4.p10 > 0 ? st4.p10 / st16.p10 : 0,
			tflops: visitFlops / 1e12 / (st16.median / 1e3),
			tokPerSec: T / (st16.median / 1e3),
		});

		for (const b of [idBuf, wtBuf, uP16, uGU16, uDN16, uP4, uGU4, uDN4, uRed]) b.destroy();
	}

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
	const c256U = benchmarks.find((r) => r.format === "combined48" && r.tokens === 256 && r.routing === "uniform");
	const c256Z = benchmarks.find((r) => r.format === "combined48" && r.tokens === 256 && r.routing === "zipf");
	const nv256 = benchmarks.find((r) => r.format === "nvfp4" && r.tokens === 256 && r.routing === "uniform");

	status.className = ok ? "sub" : "sub fail";
	status.textContent = `${adapter.vendor} / ${adapter.architecture} · ${parityPassed}/${parity.length} Parity ${ok ? "PASS" : "FAIL"} · Stream ${streamingCeilingGBs.toFixed(0)} GB/s · Resident ${residentLayers.nvfp4} NVFP4 + ${residentLayers.mxfp8} MXFP8 (${residentLayers.residentGB.toFixed(2)} GB) · Devices ${gpuLifecycle.devicesCreated}/${gpuLifecycle.devicesDestroyed} · GPU errs=${gpuErrors.length}`;

	const cards = el("div", { class: "cards" });
	const addCard = (label: string, val: string, detail: string, cls: string) => {
		const c = el("div", { class: "card" });
		c.append(el("div", { class: "label" }, label), el("div", { class: `val ${cls}` }, val), el("div", { class: "detail" }, detail));
		cards.append(c);
	};
	addCard("GPU Parity (NVFP4+MXFP8)", `${parityPassed}/${parity.length} ${ok ? "PASS" : "FAIL"}`, "Planner + ref + tails + TILE_M=4", ok ? "ok" : "fail");
	if (nv256) {
		addCard(
			"NVFP4 1-Visit (T=256 med)",
			`${nv256.tile16MedianMs.toFixed(2)} ms`,
			`${nv256.tile4MedianMs.toFixed(2)} ms TILE_M=4 → ${nv256.pairedMedianSpeedup.toFixed(2)}x · ${nv256.tflops.toFixed(2)} TFLOP/s`,
			"ok",
		);
	}
	if (c256U) {
		addCard(
			"48v Scaled MoE (T=256 U)",
			`${c256U.tile16MedianMs.toFixed(1)} ms`,
			`${c256U.tile4MedianMs.toFixed(1)} ms TILE_M=4 → ${c256U.pairedMedianSpeedup.toFixed(2)}x (${c256U.tokPerSec.toFixed(0)} tok/s)`,
			"ok",
		);
	}
	if (c256Z) {
		addCard(
			"48v Scaled MoE (T=256 Zipf)",
			`${c256Z.tile16MedianMs.toFixed(1)} ms`,
			`${c256Z.tile4MedianMs.toFixed(1)} ms TILE_M=4 → ${c256Z.pairedMedianSpeedup.toFixed(2)}x (${c256Z.tokPerSec.toFixed(0)} tok/s)`,
			"ok",
		);
	}
	root.append(cards);

	const bTable = el("table");
	const bHead = el("thead");
	const bHr = el("tr");
	for (const h of ["Prefill MoE Workload (E=128, top-8)", "Tiles (M4→M16)", "TILE_M=4 (med)", "TILE_M=16 (med)", "Paired Med ×", "TFLOP/s", "MoE tok/s"]) {
		bHr.append(el("th", {}, h));
	}
	bHead.append(bHr);
	const bBody = el("tbody");
	for (const r of benchmarks) {
		const tr = el("tr");
		tr.append(
			el("td", {}, r.label),
			el("td", {}, `${r.tile4Tiles} → ${r.tile16Tiles}`),
			el("td", {}, `${r.tile4MedianMs.toFixed(2)} ms`),
			el("td", { class: "ok" }, `${r.tile16MedianMs.toFixed(2)} ms`),
			el("td", { class: "ok" }, `${r.pairedMedianSpeedup.toFixed(2)}x`),
			el("td", {}, `${r.tflops.toFixed(2)}`),
			el("td", {}, `${r.tokPerSec.toFixed(0)}`),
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
		el("h1", {}, "Inkling 2 Mini — 2D Tiled TILE_M=16 Native NVFP4 & MXFP8 MoE Prefill GEMM"),
		status,
	);

	if (new URLSearchParams(window.location.search).get("view") === "result") {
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
		status.textContent = "Step 1/3: Measuring streaming ceiling & running 10 strict NVFP4/MXFP8 GPU parity tests...";
		const fillPipe = device.createComputePipeline({
			layout: "auto",
			compute: { module: device.createShaderModule({ code: FILL_ENTROPY_WGSL }), entryPoint: "main" },
		});
		const streamingCeilingGBs = await measureStreamingCeilingGBs(device, fillPipe);
		const parity = await runParitySuite(device, hasSubgroups);

		status.textContent = "Step 2/3: Paired interleaved NVFP4 MoE prefill A/B across 6 distinct 128-expert layers (3.44 GB)...";
		const nvRows = await runFormatBench(device, fillPipe, "nvfp4", RESIDENT_NVFP4_LAYERS, hasSubgroups);

		status.textContent = "Step 3/3: Paired interleaved MXFP8 MoE prefill A/B across 2 distinct 128-expert layers (2.10 GB)...";
		const mxRows = await runFormatBench(device, fillPipe, "mxfp8", RESIDENT_MXFP8_LAYERS, hasSubgroups);

		releaseDevice();

		// Compute transparent scaled 48-visit totals (44 x NVFP4 + 4 x MXFP8) from paired per-visit medians
		const combined: BenchRowResult[] = [];
		for (let i = 0; i < nvRows.length; i++) {
			const nv = nvRows[i]!;
			const mx = mxRows[i]!;
			const t4 = nv.tile4P10Ms * NVFP4_VISITS + mx.tile4P10Ms * MXFP8_VISITS;
			const t4Med = nv.tile4MedianMs * NVFP4_VISITS + mx.tile4MedianMs * MXFP8_VISITS;
			const t16 = nv.tile16P10Ms * NVFP4_VISITS + mx.tile16P10Ms * MXFP8_VISITS;
			const t16Med = nv.tile16MedianMs * NVFP4_VISITS + mx.tile16MedianMs * MXFP8_VISITS;
			const totalFlops = 48 * 6 * nv.tokens * INKLING_TOPK * INKLING_HIDDEN * INKLING_INTER;
			combined.push({
				label: `Scaled 48v (44 NV4+4 MX8, ${nv.routing}, T=${nv.tokens})`,
				format: "combined48",
				routing: nv.routing,
				tokens: nv.tokens,
				tile4Tiles: nv.tile4Tiles,
				tile16Tiles: nv.tile16Tiles,
				tile4P10Ms: t4,
				tile4MedianMs: t4Med,
				tile16P10Ms: t16,
				tile16MedianMs: t16Med,
				pairedMedianSpeedup: t16Med > 0 ? t4Med / t16Med : 0,
				speedupP10: t16 > 0 ? t4 / t16 : 0,
				tflops: totalFlops / 1e12 / (t16Med / 1e3),
				tokPerSec: nv.tokens / (t16Med / 1e3),
			});
		}

		const benchmarks = [...nvRows, ...mxRows, ...combined];
		const parityPassed = parity.filter((p) => p.pass).length;
		const ok = parityPassed === parity.length && gpuErrors.length === 0 && devicesCreated === devicesDestroyed;
		// Per-layer bytes from the real dims: weights + per-group scales for w13 [E, 2I, H] and w2 [E, H, I].
		const layerBytes = (group: number, bytesPerWeight: number) =>
			INKLING_EXPERTS * (2 * INKLING_INTER * INKLING_HIDDEN + INKLING_HIDDEN * INKLING_INTER) * bytesPerWeight +
			INKLING_EXPERTS * (2 * INKLING_INTER * (INKLING_HIDDEN / group) + INKLING_HIDDEN * (INKLING_INTER / group));
		const residentGB =
			(RESIDENT_NVFP4_LAYERS * layerBytes(NVFP4_GROUP, 0.5) + RESIDENT_MXFP8_LAYERS * layerBytes(MXFP8_GROUP, 1)) / 1e9;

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
			note: "Synthetic incompressible-entropy 128-expert Inkling 2 Mini MoE prefill component timing (6 distinct NVFP4 + 2 distinct MXFP8 layers = 5.54 GB resident, >25× SLC; 48v rows scale 44×NVFP4 + 4×MXFP8). Excludes dense/attn/sconv and does not represent full 18.89 GB end-to-end TTFT or perplexity.",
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

main();
