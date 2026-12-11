// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Live Chrome WebGPU verification & paired interleaved 48-visit + 200,058 lm_head
// A/B benchmark for `inkling-kstep-dense-quant.ts`.
//
// Scope: Synthetic incompressible-entropy 24-unique-layer (48-visit schedule) +
// 200,058x2304 lm_head dense component timing & strict CPU/GPU parity. Does NOT
// represent full 18.89 GB real-checkpoint end-to-end throughput or perplexity.

import { LOGIT_SOFTCAP, packBf16 } from "./bf16-dense.ts";
import {
	INKLING_FUSED_QKV_SLICES,
	QUANTIZE_BF16_TO_Q6_G64_WGSL,
	QUANTIZE_BF16_TO_Q8_G64_WGSL,
	createInklingDenseQuantPipelines,
	denseQuantBufferSizes,
	denseQuantMatvecParams,
	denseQuantMatvecWorkgroups,
	denseQuantizeDispatch,
	denseQuantizeParams,
	quantizeBf16ToQ6G64Cpu,
	quantizeBf16ToQ8G64Cpu,
	type DenseQuantFormat,
} from "./inkling-dense-quant.ts";
import {
	createInklingKStepDenseQuantPipelines,
	kstepDenseQuantDispatch,
	kstepDenseQuantParams,
	q6KStepGemmWGSL,
	q8KStepGemmWGSL,
	referenceKStepQ6G64Gemm,
	referenceKStepQ8G64Gemm,
	selectKStepDenseQuantPipeline,
	type KStepDenseQuantRowsPerGroup,
	type KStepDenseQuantTileK,
} from "./inkling-kstep-dense-quant.ts";

// Inkling 2 Mini (fcd43a4) exact dense layer shapes & 24 -> 48 visit schedule
// Preamble 0..5 (6) + looped core 6..17 x 3 passes (36) + tail 18..23 (6) = 48 visits
const UNIQUE_LAYERS = 24;
const VISIT_SCHEDULE: readonly number[] = [
	0, 1, 2, 3, 4, 5,
	6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
	6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
	6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
	18, 19, 20, 21, 22, 23,
];
const D_MODEL = 2304;
const QKV_ROWS = INKLING_FUSED_QKV_SLICES.all.rows; // 8600
const OPROJ_COLS = 3072;
const ROUTER_ROWS = 128;
const VOCAB_VALID = 200058;
const VOCAB_STRIDE = 201024;

// Same-page BF16 batched K-step GEMM baseline (R=2, tileK=4|8) for apples-to-apples paired A/B
function makeBf16KStepBaselineWGSL(tileK: 4 | 8, useSubgroups: boolean): string {
	const sgHeader = useSubgroups ? "enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n" : "";
	const kIdxs = Array.from({ length: tileK }, (_, k) => k);
	const txDecls = kIdxs.map((k) => `	let tx${k} = min(tBase + ${k}u, maxTok) * xVec4Stride;`).join("\n");
	const accDecls = [0, 1].flatMap((r) => kIdxs.map((k) => `	var acc_${r}_${k} = 0.0;`)).join("\n");
	const dots = kIdxs
		.map(
			(k) => `		{
			let x0 = X[tx${k} + xb];
			let x1 = X[tx${k} + xb + 1u];
			acc_0_${k} += dot(w0a, x0) + dot(w0b, x1);
			acc_1_${k} += dot(w1a, x0) + dot(w1b, x1);
		}`,
		)
		.join("\n");
	const red = useSubgroups
		? [0, 1]
				.flatMap((r) =>
					kIdxs.map(
						(k) => `	let s_${r}_${k} = subgroupAdd(acc_${r}_${k});
	if (lane == 0u && r${r} < p.rows && (tBase + ${k}u) < p.numTokens) {
		Y[(tBase + ${k}u) * p.outStride + p.outOffset + r${r}] = s_${r}_${k};
	}`,
					),
				)
				.join("\n")
		: `	let sb = sg * 32u;\n` +
			[0, 1]
				.flatMap((r) =>
					kIdxs.map(
						(k) => `	wgRed[sb + lane] = acc_${r}_${k}; workgroupBarrier();
	if (lane < 16u) { wgRed[sb + lane] += wgRed[sb + lane + 16u]; } workgroupBarrier();
	if (lane < 8u) { wgRed[sb + lane] += wgRed[sb + lane + 8u]; } workgroupBarrier();
	if (lane < 4u) { wgRed[sb + lane] += wgRed[sb + lane + 4u]; } workgroupBarrier();
	if (lane < 2u) { wgRed[sb + lane] += wgRed[sb + lane + 2u]; } workgroupBarrier();
	if (lane == 0u && r${r} < p.rows && (tBase + ${k}u) < p.numTokens) {
		Y[(tBase + ${k}u) * p.outStride + p.outOffset + r${r}] = wgRed[sb] + wgRed[sb + 1u];
	}
	workgroupBarrier();`,
					),
				)
				.join("\n");
	const wgDecl = useSubgroups ? "" : "var<workgroup> wgRed: array<f32, 128>;\n";
	return /* wgsl */ `${sgHeader}struct Params {
	rows: u32, cols: u32, numTokens: u32, rowOffset: u32,
	outOffset: u32, outStride: u32, xStride: u32, softcap: f32,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> W: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
${wgDecl}fn unpack2Bf16(u: u32) -> vec2<f32> {
	return vec2<f32>(bitcast<f32>(u << 16u), bitcast<f32>(u & 0xffff0000u));
}
@compute @workgroup_size(32, 4, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lane = lid.x;
	let sg = lid.y;
	let wgRow = wg.z * 65535u + wg.x;
	if (wgRow * 8u >= p.rows) { return; }
	let rowBase = wgRow * 8u + sg * 2u;
	let tBase = wg.y * ${tileK}u;
	let r0 = rowBase;
	let r1 = rowBase + 1u;
	let maxLocal = p.rows - 1u;
	let maxTok = p.numTokens - 1u;
	let wr0 = p.rowOffset + min(r0, maxLocal);
	let wr1 = p.rowOffset + min(r1, maxLocal);
	let chunksPerRow = p.cols >> 3u;
	let xVec4Stride = p.xStride >> 2u;
	let b0 = wr0 * chunksPerRow;
	let b1 = wr1 * chunksPerRow;
${txDecls}
${accDecls}
	for (var idx = lane; idx < chunksPerRow; idx += 32u) {
		let xb = idx << 1u;
		let pk0 = W[b0 + idx];
		let w0a = vec4<f32>(unpack2Bf16(pk0.x), unpack2Bf16(pk0.y));
		let w0b = vec4<f32>(unpack2Bf16(pk0.z), unpack2Bf16(pk0.w));
		let pk1 = W[b1 + idx];
		let w1a = vec4<f32>(unpack2Bf16(pk1.x), unpack2Bf16(pk1.y));
		let w1b = vec4<f32>(unpack2Bf16(pk1.z), unpack2Bf16(pk1.w));
${dots}
	}
${red}
}`;
}

// GPU incompressible PRNG entropy filler (mode 0: raw u32 words, mode 1: finite f16 span/lo meta, mode 2: bounded f32 X, mode 3: bounded BF16 pairs)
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
		dst[i] = h;
	} else if (p.mode == 1u) {
		let span = 0.05 + f32(h & 0xffffu) * (0.35 / 65535.0);
		let lo = -0.2 + f32(h >> 16u) * (0.2 / 65535.0);
		dst[i] = pack2x16float(vec2<f32>(span, lo));
	} else if (p.mode == 2u) {
		let val = (f32(h & 0xffffu) / 32767.5 - 1.0) * 0.5;
		dst[i] = bitcast<u32>(val);
	} else {
		let a = (f32(h & 0xffffu) / 32767.5 - 1.0) * 0.35;
		let b = (f32(h >> 16u) / 32767.5 - 1.0) * 0.35;
		dst[i] = (bitcast<u32>(a) >> 16u) | (bitcast<u32>(b) & 0xffff0000u);
	}
}`;

const STREAM_COPY_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> src: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> sink: array<vec4<u32>>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let n = arrayLength(&src);
	let stride = 65536u;
	var acc = vec4<u32>(0u);
	for (var i = gid.x; i < n; i += stride) {
		acc ^= src[i];
	}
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

function makeBuf(device: GPUDevice, size: number, usage: GPUBufferUsageFlags, label: string): GPUBuffer {
	return device.createBuffer({ label, size: Math.max(16, (size + 15) & ~15), usage });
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

async function readF32(device: GPUDevice, buf: GPUBuffer, byteLen: number): Promise<Float32Array> {
	const st = makeBuf(device, byteLen, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, "readback");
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
	mode: 0 | 1 | 2 | 3,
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
	const src = makeBuf(device, bytes, GPUBufferUsage.STORAGE, "stream_src");
	const sink = makeBuf(device, 65536 * 16, GPUBufferUsage.STORAGE, "stream_sink");
	fillEntropy(device, fillPipe, src, bytes / 4, 0x13572468, 0);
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
	const resBuf = makeBuf(device, 16, GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC, "ts_res");
	const mapBuf = makeBuf(device, 16, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, "ts_map");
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
	format: "q8" | "q6";
	scope: "48v" | "lm_head" | "total" | "prefill32";
	k: number;
	serialP10Ms: number;
	bf16KStepP10Ms: number;
	batchedR1P10Ms: number;
	batchedR2P10Ms: number;
	bestP10Ms: number;
	bestMedianMs: number;
	bestVariant: string;
	speedupVsSerial: number;
	speedupVsBf16: number;
	msPerTokP10: number;
	effGBs: number;
	/** Shipped default kernel (rowsPerGroup=1, tileK=4) that a runtime would actually use. */
	defaultVariant: string;
	/** Median over the 5 same-round pairs of BF16_r / default_r: no best-of-variants selection. */
	pairedVsBf16Median: number;
}

interface BenchSummary {
	ok: boolean;
	adapter: { vendor: string; architecture: string; subgroups: boolean; timestampQuery: boolean };
	streamingCeilingGBs: number;
	vramSavings: { bf16GB: number; q8GB: number; q6GB: number };
	parity: ParityCaseResult[];
	parityPassed: number;
	parityTotal: number;
	benchmarks: BenchRowResult[];
	gpuLifecycle: { devicesCreated: number; devicesDestroyed: number };
	gpuErrors: string[];
	note: string;
}

// ------------------------------------------------------------------ 12 Strict GPU Parity Tests

async function runParitySuite(device: GPUDevice, hasSubgroups: boolean): Promise<ParityCaseResult[]> {
	const results: ParityCaseResult[] = [];
	const q8QuantPipe = device.createComputePipeline({
		layout: "auto",
		compute: { module: device.createShaderModule({ code: QUANTIZE_BF16_TO_Q8_G64_WGSL }), entryPoint: "main" },
	});
	const q6QuantPipe = device.createComputePipeline({
		layout: "auto",
		compute: { module: device.createShaderModule({ code: QUANTIZE_BF16_TO_Q6_G64_WGSL }), entryPoint: "main" },
	});
	const sgR2 = createInklingKStepDenseQuantPipelines(device, { q8RowsPerGroup: 2, q6RowsPerGroup: 2 });
	const sgR1 = createInklingKStepDenseQuantPipelines(device, { q8RowsPerGroup: 1, q6RowsPerGroup: 1 });
	const wgR2 = createInklingKStepDenseQuantPipelines(device, { forceWorkgroup: true, q8RowsPerGroup: 2, q6RowsPerGroup: 2 });
	const wgR1 = createInklingKStepDenseQuantPipelines(device, { forceWorkgroup: true, q8RowsPerGroup: 1, q6RowsPerGroup: 1 });
	const serialPipes = createInklingDenseQuantPipelines(device);

	// Helper A: upload CPU-quantized Q8/Q6 tensor directly (isolates exact GEMM math vs referenceKStepQ8/Q6Gemm)
	function uploadCpuQuantized(format: DenseQuantFormat, wBf16: Uint32Array, rows: number, cols: number) {
		if (format === "q8") {
			const cpu = quantizeBf16ToQ8G64Cpu(wBf16, rows, cols);
			const dataBuf = uploadU32(device, cpu.data, GPUBufferUsage.STORAGE, "q_cpu_data");
			const metaBuf = uploadU32(device, cpu.meta, GPUBufferUsage.STORAGE, "q_cpu_meta");
			return { format: "q8" as const, dataBuf, metaBuf, cpu };
		}
		const cpu = quantizeBf16ToQ6G64Cpu(wBf16, rows, cols);
		const lo4Buf = uploadU32(device, cpu.lo4, GPUBufferUsage.STORAGE, "q_cpu_lo4");
		const hi2Buf = uploadU32(device, cpu.hi2, GPUBufferUsage.STORAGE, "q_cpu_hi2");
		const metaBuf = uploadU32(device, cpu.meta, GPUBufferUsage.STORAGE, "q_cpu_meta");
		return { format: "q6" as const, lo4Buf, hi2Buf, metaBuf, cpu };
	}

	// Helper B: quantize BF16 on GPU -> verifies end-to-end GPU quantizer -> batched GEMM vs serial GPU MatVec
	async function gpuQuantizeFromBf16(
		format: DenseQuantFormat,
		wBf16: Uint32Array,
		rows: number,
		cols: number,
	) {
		const sizes = denseQuantBufferSizes(format, rows, cols);
		const srcBuf = uploadU32(device, wBf16, GPUBufferUsage.STORAGE, "q_src");
		const uBuf = uploadUniform(device, denseQuantizeParams(rows, cols, 0, 0), "q_u");
		const metaBuf = makeBuf(device, sizes.metaBytes, GPUBufferUsage.STORAGE, "q_meta");
		const [dx, dy, dz] = denseQuantizeDispatch(rows, cols);
		const enc = device.createCommandEncoder();
		const pass = enc.beginComputePass();
		if (format === "q8") {
			const dataBuf = makeBuf(device, sizes.dataBytes, GPUBufferUsage.STORAGE, "q_data");
			const bg = device.createBindGroup({
				layout: q8QuantPipe.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uBuf } },
					{ binding: 1, resource: { buffer: srcBuf } },
					{ binding: 2, resource: { buffer: dataBuf } },
					{ binding: 3, resource: { buffer: metaBuf } },
				],
			});
			pass.setPipeline(q8QuantPipe);
			pass.setBindGroup(0, bg);
			pass.dispatchWorkgroups(dx, dy, dz);
			pass.end();
			device.queue.submit([enc.finish()]);
			await device.queue.onSubmittedWorkDone();
			srcBuf.destroy();
			uBuf.destroy();
			return { format: "q8" as const, dataBuf, metaBuf, cpu: quantizeBf16ToQ8G64Cpu(wBf16, rows, cols) };
		}
		const lo4Buf = makeBuf(device, sizes.lo4Bytes, GPUBufferUsage.STORAGE, "q_lo4");
		const hi2Buf = makeBuf(device, sizes.hi2Bytes, GPUBufferUsage.STORAGE, "q_hi2");
		const bg = device.createBindGroup({
			layout: q6QuantPipe.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: uBuf } },
				{ binding: 1, resource: { buffer: srcBuf } },
				{ binding: 2, resource: { buffer: lo4Buf } },
				{ binding: 3, resource: { buffer: hi2Buf } },
				{ binding: 4, resource: { buffer: metaBuf } },
			],
		});
		pass.setPipeline(q6QuantPipe);
		pass.setBindGroup(0, bg);
		pass.dispatchWorkgroups(dx, dy, dz);
		pass.end();
		device.queue.submit([enc.finish()]);
		await device.queue.onSubmittedWorkDone();
		srcBuf.destroy();
		uBuf.destroy();
		return { format: "q6" as const, lo4Buf, hi2Buf, metaBuf, cpu: quantizeBf16ToQ6G64Cpu(wBf16, rows, cols) };
	}

	// Test 1 & 2: Exact split INKLING_FUSED_QKV_SLICES (qGroup=6552 + kv=2048) into shared outStride=8600 at K=8
	for (const fmt of ["q8", "q6"] as const) {
		const rng = mulberry32(fmt === "q8" ? 101 : 102);
		const rows = QKV_ROWS;
		const cols = 256; // fast exact shape check across all 8600 rows (qGroup=6552 + kv=2048)
		const numTokens = 8;
		const wF32 = Float32Array.from({ length: rows * cols }, () => (rng() * 2 - 1) * 0.35);
		const wBf16 = packBf16(wF32);
		const q = uploadCpuQuantized(fmt, wBf16, rows, cols);
		const x = Float32Array.from({ length: numTokens * cols }, () => (rng() * 2 - 1) * 0.6);
		const xBuf = uploadF32(device, x, GPUBufferUsage.STORAGE, "x_qkv");
		const yBuf = makeBuf(device, numTokens * rows * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "y_qkv");

		const sel = selectKStepDenseQuantPipeline(sgR2, fmt, numTokens, "none", 8);
		const u1 = uploadUniform(
			device,
			kstepDenseQuantParams({
				rows: INKLING_FUSED_QKV_SLICES.qGroup.rows,
				cols,
				numTokens,
				rowOffset: INKLING_FUSED_QKV_SLICES.qGroup.offset,
				outOffset: INKLING_FUSED_QKV_SLICES.qGroup.offset,
				outStride: rows,
			}),
			"u_qg",
		);
		const u2 = uploadUniform(
			device,
			kstepDenseQuantParams({
				rows: INKLING_FUSED_QKV_SLICES.kv.rows,
				cols,
				numTokens,
				rowOffset: INKLING_FUSED_QKV_SLICES.kv.offset,
				outOffset: INKLING_FUSED_QKV_SLICES.kv.offset,
				outStride: rows,
			}),
			"u_kv",
		);
		const enc = device.createCommandEncoder();
		const pass = enc.beginComputePass();
		pass.setPipeline(sel.pipeline);
		for (const [uBuf, sliceRows] of [
			[u1, INKLING_FUSED_QKV_SLICES.qGroup.rows],
			[u2, INKLING_FUSED_QKV_SLICES.kv.rows],
		] as const) {
			const entries: GPUBindGroupEntry[] =
				q.format === "q8"
					? [
							{ binding: 0, resource: { buffer: uBuf } },
							{ binding: 1, resource: { buffer: q.dataBuf } },
							{ binding: 2, resource: { buffer: q.metaBuf } },
							{ binding: 3, resource: { buffer: xBuf } },
							{ binding: 4, resource: { buffer: yBuf } },
						]
					: [
							{ binding: 0, resource: { buffer: uBuf } },
							{ binding: 1, resource: { buffer: q.lo4Buf } },
							{ binding: 2, resource: { buffer: q.hi2Buf } },
							{ binding: 3, resource: { buffer: q.metaBuf } },
							{ binding: 4, resource: { buffer: xBuf } },
							{ binding: 5, resource: { buffer: yBuf } },
						];
			pass.setBindGroup(0, device.createBindGroup({ layout: sel.pipeline.getBindGroupLayout(0), entries }));
			const [dx, dy, dz] = kstepDenseQuantDispatch(sliceRows, numTokens, sel.tileK, sel.rowsPerGroup);
			pass.dispatchWorkgroups(dx, dy, dz);
		}
		pass.end();
		device.queue.submit([enc.finish()]);
		const got = await readF32(device, yBuf, numTokens * rows * 4);
		const ref =
			q.format === "q8"
				? referenceKStepQ8G64Gemm(q.cpu, x, numTokens, { rows, outStride: rows })
				: referenceKStepQ6G64Gemm(q.cpu, x, numTokens, { rows, outStride: rows });
		let maxErr = 0;
		let allFinite = true;
		for (let i = 0; i < ref.length; i++) {
			if (!Number.isFinite(got[i]!)) allFinite = false;
			const d = Math.abs(got[i]! - ref[i]!);
			if (d > maxErr) maxErr = d;
		}
		if (q.format === "q8") q.dataBuf.destroy();
		else {
			q.lo4Buf.destroy();
			q.hi2Buf.destroy();
		}
		q.metaBuf.destroy();
		xBuf.destroy();
		yBuf.destroy();
		u1.destroy();
		u2.destroy();
		results.push({
			name: fmt === "q8" ? "1_q8_qkv_slice_K8_sg_R2" : "2_q6_qkv_slice_K8_sg_R2",
			detail: `${fmt} split qGroup(6552)+kv(2048) K=8 maxΔ=${maxErr.toExponential(2)}`,
			maxAbsErr: maxErr,
			pass: allFinite && maxErr <= 1e-4,
		});
	}

	// Generic single-dispatch parity helper
	async function runSingleCase(cfg: {
		name: string;
		format: DenseQuantFormat;
		rows: number;
		cols: number;
		numTokens: number;
		rowOffset: number;
		sliceRows: number;
		outOffset: number;
		outStride: number;
		xStride: number;
		epilogue: "none" | "add" | "softcap";
		softcap?: number;
		tileK: KStepDenseQuantTileK;
		rowsPerGroup: KStepDenseQuantRowsPerGroup;
		useWorkgroup?: boolean;
		seed: number;
	}): Promise<ParityCaseResult> {
		const rng = mulberry32(cfg.seed);
		const wF32 = Float32Array.from({ length: cfg.rows * cfg.cols }, () => (rng() * 2 - 1) * 0.35);
		const wBf16 = packBf16(wF32);
		const q = uploadCpuQuantized(cfg.format, wBf16, cfg.rows, cfg.cols);
		const x = Float32Array.from({ length: cfg.numTokens * cfg.xStride }, () => (rng() * 2 - 1) * 0.6);
		const initY = Float32Array.from({ length: cfg.numTokens * cfg.outStride }, () => (rng() * 2 - 1) * 0.8);
		const xBuf = uploadF32(device, x, GPUBufferUsage.STORAGE, "x_case");
		const yBuf = uploadF32(device, initY, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "y_case");
		const uBuf = uploadUniform(
			device,
			kstepDenseQuantParams({
				rows: cfg.sliceRows,
				cols: cfg.cols,
				numTokens: cfg.numTokens,
				rowOffset: cfg.rowOffset,
				outOffset: cfg.outOffset,
				outStride: cfg.outStride,
				xStride: cfg.xStride,
				softcap: cfg.softcap ?? 0,
			}),
			"u_case",
		);
		const pipes = cfg.useWorkgroup
			? cfg.rowsPerGroup === 1
				? wgR1
				: wgR2
			: cfg.rowsPerGroup === 1
				? sgR1
				: sgR2;
		const sel = selectKStepDenseQuantPipeline(pipes, cfg.format, cfg.numTokens, cfg.epilogue, cfg.tileK);
		const entries: GPUBindGroupEntry[] =
			q.format === "q8"
				? [
						{ binding: 0, resource: { buffer: uBuf } },
						{ binding: 1, resource: { buffer: q.dataBuf } },
						{ binding: 2, resource: { buffer: q.metaBuf } },
						{ binding: 3, resource: { buffer: xBuf } },
						{ binding: 4, resource: { buffer: yBuf } },
					]
				: [
						{ binding: 0, resource: { buffer: uBuf } },
						{ binding: 1, resource: { buffer: q.lo4Buf } },
						{ binding: 2, resource: { buffer: q.hi2Buf } },
						{ binding: 3, resource: { buffer: q.metaBuf } },
						{ binding: 4, resource: { buffer: xBuf } },
						{ binding: 5, resource: { buffer: yBuf } },
					];
		const enc = device.createCommandEncoder();
		const pass = enc.beginComputePass();
		pass.setPipeline(sel.pipeline);
		pass.setBindGroup(0, device.createBindGroup({ layout: sel.pipeline.getBindGroupLayout(0), entries }));
		const [dx, dy, dz] = kstepDenseQuantDispatch(cfg.sliceRows, cfg.numTokens, sel.tileK, sel.rowsPerGroup);
		pass.dispatchWorkgroups(dx, dy, dz);
		pass.end();
		device.queue.submit([enc.finish()]);
		const got = await readF32(device, yBuf, initY.byteLength);
		const ref =
			q.format === "q8"
				? referenceKStepQ8G64Gemm(q.cpu, x, cfg.numTokens, {
						rowOffset: cfg.rowOffset,
						rows: cfg.sliceRows,
						outOffset: cfg.outOffset,
						outStride: cfg.outStride,
						xStride: cfg.xStride,
						epilogue: cfg.epilogue,
						initialOut: initY,
						softcap: cfg.softcap ?? 0,
					})
				: referenceKStepQ6G64Gemm(q.cpu, x, cfg.numTokens, {
						rowOffset: cfg.rowOffset,
						rows: cfg.sliceRows,
						outOffset: cfg.outOffset,
						outStride: cfg.outStride,
						xStride: cfg.xStride,
						epilogue: cfg.epilogue,
						initialOut: initY,
						softcap: cfg.softcap ?? 0,
					});
		let maxErr = 0;
		let padDiffs = 0;
		let allFinite = true;
		for (let k = 0; k < cfg.numTokens; k++) {
			const base = k * cfg.outStride;
			for (let i = 0; i < cfg.outStride; i++) {
				const a = got[base + i]!;
				const b = ref[base + i]!;
				if (!Number.isFinite(a)) allFinite = false;
				const inSlice = i >= cfg.outOffset && i < cfg.outOffset + cfg.sliceRows;
				if (!inSlice) {
					if (a !== b) padDiffs++;
				} else {
					const d = Math.abs(a - b);
					if (d > maxErr) maxErr = d;
				}
			}
		}
		if (q.format === "q8") q.dataBuf.destroy();
		else {
			q.lo4Buf.destroy();
			q.hi2Buf.destroy();
		}
		q.metaBuf.destroy();
		xBuf.destroy();
		yBuf.destroy();
		uBuf.destroy();
		return {
			name: cfg.name,
			detail: `${cfg.format} ${cfg.epilogue} K=${cfg.numTokens} t${cfg.tileK} R${cfg.rowsPerGroup} ${cfg.useWorkgroup ? "wg" : "sg"} maxΔ=${maxErr.toExponential(2)} pad=${padDiffs}`,
			maxAbsErr: maxErr,
			pass: allFinite && padDiffs === 0 && maxErr <= 1e-4,
		};
	}

	results.push(
		await runSingleCase({
			name: "3_q8_oproj_add_partial_K5_sg_R1",
			format: "q8",
			rows: 2304,
			cols: 3072,
			numTokens: 5,
			rowOffset: 0,
			sliceRows: 2304,
			outOffset: 8,
			outStride: 2320,
			xStride: 3084,
			epilogue: "add",
			tileK: 8,
			rowsPerGroup: 1,
			seed: 103,
		}),
	);
	results.push(
		await runSingleCase({
			name: "4_q6_oproj_add_partial_K7_sg_R2",
			format: "q6",
			rows: 2304,
			cols: 3072,
			numTokens: 7,
			rowOffset: 0,
			sliceRows: 2304,
			outOffset: 4,
			outStride: 2316,
			xStride: 3072,
			epilogue: "add",
			tileK: 4,
			rowsPerGroup: 2,
			seed: 104,
		}),
	);

	// Tests 5 & 6: Full-scale 200,058-row lm_head softcap=30.0 with outStride=201,024 (boundary + tail + padding verified)
	for (const fmt of ["q8", "q6"] as const) {
		const rng = mulberry32(fmt === "q8" ? 105 : 106);
		const cols = 64; // tests full 200,058-row 2D dispatch + cols<BK tail + 201,024 padding cleanly in <30 MB
		const numTokens = 8;
		const wF32 = Float32Array.from({ length: VOCAB_VALID * cols }, () => (rng() * 2 - 1) * 0.4);
		const wBf16 = packBf16(wF32);
		const q = uploadCpuQuantized(fmt, wBf16, VOCAB_VALID, cols);
		const x = Float32Array.from({ length: numTokens * cols }, () => (rng() * 2 - 1) * 0.8);
		const xBuf = uploadF32(device, x, GPUBufferUsage.STORAGE, "x_lm");
		const initY = new Float32Array(numTokens * VOCAB_STRIDE);
		initY.fill(-7.5);
		const yBuf = uploadF32(device, initY, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "y_lm");
		const uBuf = uploadUniform(
			device,
			kstepDenseQuantParams({
				rows: VOCAB_VALID,
				cols,
				numTokens,
				outStride: VOCAB_STRIDE,
				softcap: LOGIT_SOFTCAP,
			}),
			"u_lm",
		);
		const sel = selectKStepDenseQuantPipeline(sgR2, fmt, numTokens, "softcap", 8);
		const entries: GPUBindGroupEntry[] =
			q.format === "q8"
				? [
						{ binding: 0, resource: { buffer: uBuf } },
						{ binding: 1, resource: { buffer: q.dataBuf } },
						{ binding: 2, resource: { buffer: q.metaBuf } },
						{ binding: 3, resource: { buffer: xBuf } },
						{ binding: 4, resource: { buffer: yBuf } },
					]
				: [
						{ binding: 0, resource: { buffer: uBuf } },
						{ binding: 1, resource: { buffer: q.lo4Buf } },
						{ binding: 2, resource: { buffer: q.hi2Buf } },
						{ binding: 3, resource: { buffer: q.metaBuf } },
						{ binding: 4, resource: { buffer: xBuf } },
						{ binding: 5, resource: { buffer: yBuf } },
					];
		const enc = device.createCommandEncoder();
		const pass = enc.beginComputePass();
		pass.setPipeline(sel.pipeline);
		pass.setBindGroup(0, device.createBindGroup({ layout: sel.pipeline.getBindGroupLayout(0), entries }));
		const [dx, dy, dz] = kstepDenseQuantDispatch(VOCAB_VALID, numTokens, sel.tileK, sel.rowsPerGroup);
		pass.dispatchWorkgroups(dx, dy, dz);
		pass.end();
		device.queue.submit([enc.finish()]);
		const got = await readF32(device, yBuf, initY.byteLength);
		// Verify critical boundary rows + tail + all padding untouched across all 8 tokens
		const sampleRows = [0, 1, 7, 8, 65534, 65535, 65536, 131071, 131072, 200050, 200055, 200056, 200057];
		let maxErr = 0;
		let padDiffs = 0;
		let allFinite = true;
		for (const r of sampleRows) {
			const refRow =
				q.format === "q8"
					? referenceKStepQ8G64Gemm(q.cpu, x, numTokens, {
							rowOffset: r,
							rows: 1,
							epilogue: "softcap",
							softcap: LOGIT_SOFTCAP,
						})
					: referenceKStepQ6G64Gemm(q.cpu, x, numTokens, {
							rowOffset: r,
							rows: 1,
							epilogue: "softcap",
							softcap: LOGIT_SOFTCAP,
						});
			for (let k = 0; k < numTokens; k++) {
				const a = got[k * VOCAB_STRIDE + r]!;
				const b = refRow[k]!;
				if (!Number.isFinite(a)) allFinite = false;
				const d = Math.abs(a - b);
				if (d > maxErr) maxErr = d;
			}
		}
		for (let k = 0; k < numTokens; k++) {
			for (let p = VOCAB_VALID; p < VOCAB_STRIDE; p++) {
				if (got[k * VOCAB_STRIDE + p] !== -7.5) padDiffs++;
			}
		}
		if (q.format === "q8") q.dataBuf.destroy();
		else {
			q.lo4Buf.destroy();
			q.hi2Buf.destroy();
		}
		q.metaBuf.destroy();
		xBuf.destroy();
		yBuf.destroy();
		uBuf.destroy();
		results.push({
			name: fmt === "q8" ? "5_q8_lmhead_200058_softcap_K8_sg" : "6_q6_lmhead_200058_softcap_K8_sg",
			detail: `200,058 rows (outStride=201024) softcap=30 K=8 maxΔ=${maxErr.toExponential(2)} pad=${padDiffs}`,
			maxAbsErr: maxErr,
			pass: allFinite && padDiffs === 0 && maxErr <= 1e-4,
		});
	}

	// Tests 7-10: Multi-tile prefill (non-256-multiple cols=320!) + workgroup fallback
	results.push(
		await runSingleCase({
			name: "7_q8_prefill_T17_multitile_sg",
			format: "q8",
			rows: 185,
			cols: 320,
			numTokens: 17,
			rowOffset: 11,
			sliceRows: 163,
			outOffset: 7,
			outStride: 180,
			xStride: 324,
			epilogue: "none",
			tileK: 8,
			rowsPerGroup: 2,
			seed: 107,
		}),
	);
	results.push(
		await runSingleCase({
			name: "8_q6_prefill_T13_multitile_sg",
			format: "q6",
			rows: 173,
			cols: 192,
			numTokens: 13,
			rowOffset: 5,
			sliceRows: 151,
			outOffset: 3,
			outStride: 164,
			xStride: 192,
			epilogue: "add",
			tileK: 4,
			rowsPerGroup: 2,
			seed: 108,
		}),
	);
	results.push(
		await runSingleCase({
			name: "9_q8_workgroup_fallback_K5_R2",
			format: "q8",
			rows: 137,
			cols: 320,
			numTokens: 5,
			rowOffset: 13,
			sliceRows: 115,
			outOffset: 5,
			outStride: 128,
			xStride: 324,
			epilogue: "add",
			tileK: 8,
			rowsPerGroup: 2,
			useWorkgroup: true,
			seed: 109,
		}),
	);
	results.push(
		await runSingleCase({
			name: "10_q6_workgroup_fallback_K3_R1",
			format: "q6",
			rows: 99,
			cols: 256,
			numTokens: 3,
			rowOffset: 7,
			sliceRows: 83,
			outOffset: 2,
			outStride: 92,
			xStride: 256,
			epilogue: "softcap",
			softcap: LOGIT_SOFTCAP,
			tileK: 4,
			rowsPerGroup: 1,
			useWorkgroup: true,
			seed: 110,
		}),
	);

	// Tests 11 & 12: Direct GPU-to-GPU parity vs 8 serial b=1 inkling-dense-quant.ts MatVec dispatches
	for (const fmt of ["q8", "q6"] as const) {
		const rng = mulberry32(fmt === "q8" ? 111 : 112);
		const rows = 512;
		const cols = D_MODEL;
		const numTokens = 8;
		const wF32 = Float32Array.from({ length: rows * cols }, () => (rng() * 2 - 1) * 0.25);
		const wBf16 = packBf16(wF32);
		const q = await gpuQuantizeFromBf16(fmt, wBf16, rows, cols);
		const x = Float32Array.from({ length: numTokens * cols }, () => (rng() * 2 - 1) * 0.5);
		const xBuf = uploadF32(device, x, GPUBufferUsage.STORAGE, "x_gpu_cmp");
		const yBatchBuf = makeBuf(device, numTokens * rows * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "y_batch");
		const ySerBuf = makeBuf(device, numTokens * rows * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "y_ser");
		const uBatch = uploadUniform(device, kstepDenseQuantParams({ rows, cols, numTokens }), "u_batch");
		const sel = selectKStepDenseQuantPipeline(sgR2, fmt, numTokens, "none", 8);

		const enc = device.createCommandEncoder();
		const pass = enc.beginComputePass();
		pass.setPipeline(sel.pipeline);
		pass.setBindGroup(
			0,
			device.createBindGroup({
				layout: sel.pipeline.getBindGroupLayout(0),
				entries:
					q.format === "q8"
						? [
								{ binding: 0, resource: { buffer: uBatch } },
								{ binding: 1, resource: { buffer: q.dataBuf } },
								{ binding: 2, resource: { buffer: q.metaBuf } },
								{ binding: 3, resource: { buffer: xBuf } },
								{ binding: 4, resource: { buffer: yBatchBuf } },
							]
						: [
								{ binding: 0, resource: { buffer: uBatch } },
								{ binding: 1, resource: { buffer: q.lo4Buf } },
								{ binding: 2, resource: { buffer: q.hi2Buf } },
								{ binding: 3, resource: { buffer: q.metaBuf } },
								{ binding: 4, resource: { buffer: xBuf } },
								{ binding: 5, resource: { buffer: yBatchBuf } },
							],
			}),
		);
		const [dx, dy, dz] = kstepDenseQuantDispatch(rows, numTokens, sel.tileK, sel.rowsPerGroup);
		pass.dispatchWorkgroups(dx, dy, dz);

		// Serial K x b=1 inkling-dense-quant.ts MatVec dispatches
		const serPipe = fmt === "q8" ? serialPipes.q8Matvec : serialPipes.q6Matvec;
		const serRps = fmt === "q8" ? serialPipes.q8RowsPerSubgroup : serialPipes.q6RowsPerSubgroup;
		const serWgs = denseQuantMatvecWorkgroups(rows, serRps);
		const serUniforms: GPUBuffer[] = [];
		const serXToks: GPUBuffer[] = [];
		pass.setPipeline(serPipe);
		for (let k = 0; k < numTokens; k++) {
			const uS = uploadUniform(device, denseQuantMatvecParams(rows, cols, { outOffset: k * rows }), `u_ser_${k}`);
			const xTok = uploadF32(device, x.subarray(k * cols, (k + 1) * cols), GPUBufferUsage.STORAGE, `x_ser_${k}`);
			serUniforms.push(uS);
			serXToks.push(xTok);
			pass.setBindGroup(
				0,
				device.createBindGroup({
					layout: serPipe.getBindGroupLayout(0),
					entries:
						q.format === "q8"
							? [
									{ binding: 0, resource: { buffer: uS } },
									{ binding: 1, resource: { buffer: q.dataBuf } },
									{ binding: 2, resource: { buffer: q.metaBuf } },
									{ binding: 3, resource: { buffer: xTok } },
									{ binding: 4, resource: { buffer: ySerBuf } },
								]
							: [
									{ binding: 0, resource: { buffer: uS } },
									{ binding: 1, resource: { buffer: q.lo4Buf } },
									{ binding: 2, resource: { buffer: q.hi2Buf } },
									{ binding: 3, resource: { buffer: q.metaBuf } },
									{ binding: 4, resource: { buffer: xTok } },
									{ binding: 5, resource: { buffer: ySerBuf } },
								],
				}),
			);
			pass.dispatchWorkgroups(serWgs);
		}
		pass.end();
		device.queue.submit([enc.finish()]);
		const [gotB, gotS] = await Promise.all([
			readF32(device, yBatchBuf, numTokens * rows * 4),
			readF32(device, ySerBuf, numTokens * rows * 4),
		]);
		let maxErr = 0;
		for (let i = 0; i < gotB.length; i++) {
			const d = Math.abs(gotB[i]! - gotS[i]!);
			if (d > maxErr) maxErr = d;
		}
		if (q.format === "q8") q.dataBuf.destroy();
		else {
			q.lo4Buf.destroy();
			q.hi2Buf.destroy();
		}
		q.metaBuf.destroy();
		xBuf.destroy();
		yBatchBuf.destroy();
		ySerBuf.destroy();
		uBatch.destroy();
		for (const b of serUniforms) b.destroy();
		for (const b of serXToks) b.destroy();
		results.push({
			name: fmt === "q8" ? "11_q8_vs_serial_gpu_matvec_K8" : "12_q6_vs_serial_gpu_matvec_K8",
			detail: `GPU batched vs 8×b1 inkling-dense-quant (512×2304, sg=${hasSubgroups}) maxΔ=${maxErr.toExponential(2)}`,
			maxAbsErr: maxErr,
			pass: maxErr <= 1e-4,
		});
	}

	return results;
}

// ------------------------------------------------------------------ 48-Visit + 200K lm_head Paired Interleaved A/B

interface LayerQuantSet {
	qkvA: GPUBuffer;
	qkvB?: GPUBuffer;
	qkvMeta: GPUBuffer;
	opA: GPUBuffer;
	opB?: GPUBuffer;
	opMeta: GPUBuffer;
	rtA: GPUBuffer;
	rtB?: GPUBuffer;
	rtMeta: GPUBuffer;
}

/** Median of per-round ratios num[r] / den[r] (same-round pairs; immune to cross-round host load). */
function pairedMedianRatio(num: number[], den: number[]): number {
	const n = Math.min(num.length, den.length);
	const ratios: number[] = [];
	for (let i = 0; i < n; i++) if (den[i]! > 0) ratios.push(num[i]! / den[i]!);
	if (ratios.length === 0) return 0;
	ratios.sort((a, b) => a - b);
	return ratios[Math.floor(ratios.length / 2)]!;
}

function p10AndMedian(samples: number[]): { p10: number; median: number } {
	const s = [...samples].sort((a, b) => a - b);
	const p10 = s[Math.floor((s.length - 1) * 0.1)] ?? s[0] ?? 0;
	const mid = s.length >> 1;
	const median = s.length % 2 === 1 ? s[mid]! : 0.5 * (s[mid - 1]! + s[mid]!);
	return { p10, median };
}

interface Bf16BenchResident {
	run48(k: 4 | 8 | 32, pass: GPUComputePassEncoder): void;
	runLm(k: 4 | 8, pass: GPUComputePassEncoder): void;
	destroy(): void;
}

async function createBf16BenchResident(
	device: GPUDevice,
	fillPipe: GPUComputePipeline,
	hasSubgroups: boolean,
): Promise<Bf16BenchResident> {
	const p4 = device.createComputePipeline({
		layout: "auto",
		compute: { module: device.createShaderModule({ code: makeBf16KStepBaselineWGSL(4, hasSubgroups) }), entryPoint: "main" },
	});
	const p8 = device.createComputePipeline({
		layout: "auto",
		compute: { module: device.createShaderModule({ code: makeBf16KStepBaselineWGSL(8, hasSubgroups) }), entryPoint: "main" },
	});
	const owned: GPUBuffer[] = [];
	const alloc = (sz: number, lbl: string) => {
		const b = makeBuf(device, sz, GPUBufferUsage.STORAGE, lbl);
		owned.push(b);
		return b;
	};
	const layers: Array<{ qkv: GPUBuffer; op: GPUBuffer; rt: GPUBuffer }> = [];
	for (let l = 0; l < UNIQUE_LAYERS; l++) {
		const qkv = alloc(QKV_ROWS * D_MODEL * 2, `bf_qkv_${l}`);
		const op = alloc(D_MODEL * OPROJ_COLS * 2, `bf_op_${l}`);
		const rt = alloc(ROUTER_ROWS * D_MODEL * 2, `bf_rt_${l}`);
		fillEntropy(device, fillPipe, qkv, (QKV_ROWS * D_MODEL) / 2, 0xd000 + l * 7 + 1, 3);
		fillEntropy(device, fillPipe, op, (D_MODEL * OPROJ_COLS) / 2, 0xd000 + l * 7 + 2, 3);
		fillEntropy(device, fillPipe, rt, (ROUTER_ROWS * D_MODEL) / 2, 0xd000 + l * 7 + 3, 3);
		layers.push({ qkv, op, rt });
	}
	const lm = alloc(VOCAB_VALID * D_MODEL * 2, "bf_lm");
	fillEntropy(device, fillPipe, lm, (VOCAB_VALID * D_MODEL) / 2, 0xe101, 3);
	const xD = alloc(32 * D_MODEL * 4, "bf_xd");
	const xOp = alloc(32 * OPROJ_COLS * 4, "bf_xop");
	const yQkv = alloc(32 * QKV_ROWS * 4, "bf_yqkv");
	const yOp = alloc(32 * D_MODEL * 4, "bf_yop");
	const yRt = alloc(32 * ROUTER_ROWS * 4, "bf_yrt");
	const yLm = alloc(8 * VOCAB_STRIDE * 4, "bf_ylm");
	fillEntropy(device, fillPipe, xD, 32 * D_MODEL, 0xe201, 2);
	fillEntropy(device, fillPipe, xOp, 32 * OPROJ_COLS, 0xe202, 2);
	await device.queue.onSubmittedWorkDone();

	// Exact 8-rows/WG dispatch matching makeBf16KStepBaselineWGSL
	const bfDispatch = (rows: number, numTokens: number, tileK: 4 | 8): [number, number, number] => [
		Math.ceil(rows / 8),
		Math.ceil(numTokens / tileK),
		1,
	];

	const runners48: Record<number, (pass: GPUComputePassEncoder) => void> = {};
	const runnersLm: Record<number, (pass: GPUComputePassEncoder) => void> = {};
	for (const [numTokens, tileK] of [
		[4, 4],
		[8, 8],
		[32, 8],
	] as const) {
		const pipe = tileK === 4 ? p4 : p8;
		const uQ = uploadUniform(device, kstepDenseQuantParams({ rows: QKV_ROWS, cols: D_MODEL, numTokens }), "bf_uq");
		const uO = uploadUniform(device, kstepDenseQuantParams({ rows: D_MODEL, cols: OPROJ_COLS, numTokens }), "bf_uo");
		const uR = uploadUniform(device, kstepDenseQuantParams({ rows: ROUTER_ROWS, cols: D_MODEL, numTokens }), "bf_ur");
		owned.push(uQ, uO, uR);
		const qBgs = layers.map((L) =>
			device.createBindGroup({
				layout: pipe.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uQ } },
					{ binding: 1, resource: { buffer: L.qkv } },
					{ binding: 2, resource: { buffer: xD } },
					{ binding: 3, resource: { buffer: yQkv } },
				],
			}),
		);
		const oBgs = layers.map((L) =>
			device.createBindGroup({
				layout: pipe.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uO } },
					{ binding: 1, resource: { buffer: L.op } },
					{ binding: 2, resource: { buffer: xOp } },
					{ binding: 3, resource: { buffer: yOp } },
				],
			}),
		);
		const rBgs = layers.map((L) =>
			device.createBindGroup({
				layout: pipe.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uR } },
					{ binding: 1, resource: { buffer: L.rt } },
					{ binding: 2, resource: { buffer: xD } },
					{ binding: 3, resource: { buffer: yRt } },
				],
			}),
		);
		const dQ = bfDispatch(QKV_ROWS, numTokens, tileK);
		const dO = bfDispatch(D_MODEL, numTokens, tileK);
		const dR = bfDispatch(ROUTER_ROWS, numTokens, tileK);
		runners48[numTokens] = (pass: GPUComputePassEncoder) => {
			pass.setPipeline(pipe);
			for (const l of VISIT_SCHEDULE) {
				pass.setBindGroup(0, qBgs[l]!);
				pass.dispatchWorkgroups(dQ[0], dQ[1], dQ[2]);
				pass.setBindGroup(0, oBgs[l]!);
				pass.dispatchWorkgroups(dO[0], dO[1], dO[2]);
				pass.setBindGroup(0, rBgs[l]!);
				pass.dispatchWorkgroups(dR[0], dR[1], dR[2]);
			}
		};
		if (numTokens <= 8) {
			const uL = uploadUniform(
				device,
				kstepDenseQuantParams({ rows: VOCAB_VALID, cols: D_MODEL, numTokens, outStride: VOCAB_STRIDE }),
				"bf_ul",
			);
			owned.push(uL);
			const lBg = device.createBindGroup({
				layout: pipe.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uL } },
					{ binding: 1, resource: { buffer: lm } },
					{ binding: 2, resource: { buffer: xD } },
					{ binding: 3, resource: { buffer: yLm } },
				],
			});
			const dL = bfDispatch(VOCAB_VALID, numTokens, tileK);
			runnersLm[numTokens] = (pass: GPUComputePassEncoder) => {
				pass.setPipeline(pipe);
				pass.setBindGroup(0, lBg);
				pass.dispatchWorkgroups(dL[0], dL[1], dL[2]);
			};
		}
	}

	return {
		run48(k, pass) {
			runners48[k]!(pass);
		},
		runLm(k, pass) {
			runnersLm[k]!(pass);
		},
		destroy() {
			for (const b of owned) b.destroy();
		},
	};
}

async function runFormatBenchmark(
	device: GPUDevice,
	fillPipe: GPUComputePipeline,
	format: DenseQuantFormat,
	hasSubgroups: boolean,
	bf16: Bf16BenchResident,
): Promise<BenchRowResult[]> {
	const serialPipes = createInklingDenseQuantPipelines(device);
	const kstepR1 = createInklingKStepDenseQuantPipelines(device, { q8RowsPerGroup: 1, q6RowsPerGroup: 1 });
	const kstepR2 = createInklingKStepDenseQuantPipelines(device, { q8RowsPerGroup: 2, q6RowsPerGroup: 2 });

	const qkvSz = denseQuantBufferSizes(format, QKV_ROWS, D_MODEL);
	const opSz = denseQuantBufferSizes(format, D_MODEL, OPROJ_COLS);
	const rtSz = denseQuantBufferSizes(format, ROUTER_ROWS, D_MODEL);
	const lmSz = denseQuantBufferSizes(format, VOCAB_VALID, D_MODEL);

	// Allocate 24 DISTINCT resident layer weight banks + 200,058x2304 lm_head filled with incompressible entropy
	const layers: LayerQuantSet[] = [];
	const allOwned: GPUBuffer[] = [];
	const alloc = (sz: number, lbl: string) => {
		const b = makeBuf(device, sz, GPUBufferUsage.STORAGE, lbl);
		allOwned.push(b);
		return b;
	};
	for (let l = 0; l < UNIQUE_LAYERS; l++) {
		const seedBase = (format === "q8" ? 0x2000 : 0x6000) + l * 31;
		if (format === "q8") {
			const qkvA = alloc(qkvSz.dataBytes, `qkv_d_${l}`);
			const qkvMeta = alloc(qkvSz.metaBytes, `qkv_m_${l}`);
			const opA = alloc(opSz.dataBytes, `op_d_${l}`);
			const opMeta = alloc(opSz.metaBytes, `op_m_${l}`);
			const rtA = alloc(rtSz.dataBytes, `rt_d_${l}`);
			const rtMeta = alloc(rtSz.metaBytes, `rt_m_${l}`);
			fillEntropy(device, fillPipe, qkvA, qkvSz.dataBytes / 4, seedBase + 1, 0);
			fillEntropy(device, fillPipe, qkvMeta, qkvSz.metaBytes / 4, seedBase + 2, 1);
			fillEntropy(device, fillPipe, opA, opSz.dataBytes / 4, seedBase + 3, 0);
			fillEntropy(device, fillPipe, opMeta, opSz.metaBytes / 4, seedBase + 4, 1);
			fillEntropy(device, fillPipe, rtA, rtSz.dataBytes / 4, seedBase + 5, 0);
			fillEntropy(device, fillPipe, rtMeta, rtSz.metaBytes / 4, seedBase + 6, 1);
			layers.push({ qkvA, qkvMeta, opA, opMeta, rtA, rtMeta });
		} else {
			const qkvA = alloc(qkvSz.lo4Bytes, `qkv_lo_${l}`);
			const qkvB = alloc(qkvSz.hi2Bytes, `qkv_hi_${l}`);
			const qkvMeta = alloc(qkvSz.metaBytes, `qkv_m_${l}`);
			const opA = alloc(opSz.lo4Bytes, `op_lo_${l}`);
			const opB = alloc(opSz.hi2Bytes, `op_hi_${l}`);
			const opMeta = alloc(opSz.metaBytes, `op_m_${l}`);
			const rtA = alloc(rtSz.lo4Bytes, `rt_lo_${l}`);
			const rtB = alloc(rtSz.hi2Bytes, `rt_hi_${l}`);
			const rtMeta = alloc(rtSz.metaBytes, `rt_m_${l}`);
			fillEntropy(device, fillPipe, qkvA, qkvSz.lo4Bytes / 4, seedBase + 1, 0);
			fillEntropy(device, fillPipe, qkvB, qkvSz.hi2Bytes / 4, seedBase + 2, 0);
			fillEntropy(device, fillPipe, qkvMeta, qkvSz.metaBytes / 4, seedBase + 3, 1);
			fillEntropy(device, fillPipe, opA, opSz.lo4Bytes / 4, seedBase + 4, 0);
			fillEntropy(device, fillPipe, opB, opSz.hi2Bytes / 4, seedBase + 5, 0);
			fillEntropy(device, fillPipe, opMeta, opSz.metaBytes / 4, seedBase + 6, 1);
			fillEntropy(device, fillPipe, rtA, rtSz.lo4Bytes / 4, seedBase + 7, 0);
			fillEntropy(device, fillPipe, rtB, rtSz.hi2Bytes / 4, seedBase + 8, 0);
			fillEntropy(device, fillPipe, rtMeta, rtSz.metaBytes / 4, seedBase + 9, 1);
			layers.push({ qkvA, qkvB, qkvMeta, opA, opB, opMeta, rtA, rtB, rtMeta });
		}
	}
	// Resident 200,058 x 2304 lm_head
	const lmA = alloc(format === "q8" ? lmSz.dataBytes : lmSz.lo4Bytes, "lm_a");
	const lmB = format === "q6" ? alloc(lmSz.hi2Bytes, "lm_b") : undefined;
	const lmMeta = alloc(lmSz.metaBytes, "lm_m");
	fillEntropy(device, fillPipe, lmA, (format === "q8" ? lmSz.dataBytes : lmSz.lo4Bytes) / 4, 0x9101, 0);
	if (lmB) fillEntropy(device, fillPipe, lmB, lmSz.hi2Bytes / 4, 0x9102, 0);
	fillEntropy(device, fillPipe, lmMeta, lmSz.metaBytes / 4, 0x9103, 1);

	const maxK = 32;
	const xD = alloc(maxK * D_MODEL * 4, "x_d");
	const xOp = alloc(maxK * OPROJ_COLS * 4, "x_op");
	const yQkv = alloc(maxK * QKV_ROWS * 4, "y_qkv");
	const yOp = alloc(maxK * D_MODEL * 4, "y_op");
	const yRt = alloc(maxK * ROUTER_ROWS * 4, "y_rt");
	const yLm = alloc(8 * VOCAB_STRIDE * 4, "y_lm");
	fillEntropy(device, fillPipe, xD, maxK * D_MODEL, 0xa101, 2);
	fillEntropy(device, fillPipe, xOp, maxK * OPROJ_COLS, 0xa102, 2);
	await device.queue.onSubmittedWorkDone();

	const qs = device.createQuerySet({ type: "timestamp", count: 2 });
	const resBuf = makeBuf(device, 16, GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC, "b_ts_res");
	const mapBuf = makeBuf(device, 16, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, "b_ts_map");

	async function timePass(encode: (pass: GPUComputePassEncoder) => void): Promise<number> {
		const enc = device.createCommandEncoder();
		const pass = enc.beginComputePass({
			timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 },
		});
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

	function makeEntries(
		uBuf: GPUBuffer,
		a: GPUBuffer,
		b: GPUBuffer | undefined,
		m: GPUBuffer,
		xBuf: GPUBuffer,
		yBuf: GPUBuffer,
		xOffset = 0,
		xSize?: number,
	): GPUBindGroupEntry[] {
		const xRes = xSize !== undefined ? { buffer: xBuf, offset: xOffset, size: xSize } : { buffer: xBuf };
		return format === "q8"
			? [
					{ binding: 0, resource: { buffer: uBuf } },
					{ binding: 1, resource: { buffer: a } },
					{ binding: 2, resource: { buffer: m } },
					{ binding: 3, resource: xRes },
					{ binding: 4, resource: { buffer: yBuf } },
				]
			: [
					{ binding: 0, resource: { buffer: uBuf } },
					{ binding: 1, resource: { buffer: a } },
					{ binding: 2, resource: { buffer: b! } },
					{ binding: 3, resource: { buffer: m } },
					{ binding: 4, resource: xRes },
					{ binding: 5, resource: { buffer: yBuf } },
				];
	}

	const rows: BenchRowResult[] = [];
	const visitBytes = VISIT_SCHEDULE.length * (qkvSz.totalBytes + opSz.totalBytes + rtSz.totalBytes);
	const lmBytes = lmSz.totalBytes;

	// Build reusable pre-created bind-groups for zero-CPU-overhead pure GPU timing
	for (const k of [4, 8] as const) {
		const serPipe = format === "q8" ? serialPipes.q8Matvec : serialPipes.q6Matvec;
		const serAddPipe = format === "q8" ? serialPipes.q8MatvecAdd : serialPipes.q6MatvecAdd;
		const serSoftPipe = format === "q8" ? serialPipes.q8MatvecSoftcap : serialPipes.q6MatvecSoftcap;
		const serRps = format === "q8" ? serialPipes.q8RowsPerSubgroup : serialPipes.q6RowsPerSubgroup;
		const serQkvWgs = denseQuantMatvecWorkgroups(QKV_ROWS, serRps);
		const serOpWgs = denseQuantMatvecWorkgroups(D_MODEL, serRps);
		const serRtWgs = denseQuantMatvecWorkgroups(ROUTER_ROWS, serRps);
		const serLmWgs = denseQuantMatvecWorkgroups(VOCAB_VALID, serRps);

		const tmpUniforms: GPUBuffer[] = [];
		const mkU = (ab: ArrayBuffer) => {
			const b = uploadUniform(device, ab, "tu");
			tmpUniforms.push(b);
			return b;
		};

		// Serial K x b=1 bind groups
		const serQkvBgs: GPUBindGroup[][] = [];
		const serOpBgs: GPUBindGroup[][] = [];
		const serRtBgs: GPUBindGroup[][] = [];
		const serLmBgs: GPUBindGroup[] = [];
		for (let t = 0; t < k; t++) {
			const uQ = mkU(denseQuantMatvecParams(QKV_ROWS, D_MODEL, { outOffset: t * QKV_ROWS }));
			const uO = mkU(denseQuantMatvecParams(D_MODEL, OPROJ_COLS, { outOffset: t * D_MODEL }));
			const uR = mkU(denseQuantMatvecParams(ROUTER_ROWS, D_MODEL, { outOffset: t * ROUTER_ROWS }));
			const uL = mkU(denseQuantMatvecParams(VOCAB_VALID, D_MODEL, { outOffset: t * VOCAB_STRIDE, softcap: LOGIT_SOFTCAP }));
			serQkvBgs.push(
				layers.map((L) =>
					device.createBindGroup({
						layout: serPipe.getBindGroupLayout(0),
						entries: makeEntries(uQ, L.qkvA, L.qkvB, L.qkvMeta, xD, yQkv, t * D_MODEL * 4, D_MODEL * 4),
					}),
				),
			);
			serOpBgs.push(
				layers.map((L) =>
					device.createBindGroup({
						layout: serAddPipe.getBindGroupLayout(0),
						entries: makeEntries(uO, L.opA, L.opB, L.opMeta, xOp, yOp, t * OPROJ_COLS * 4, OPROJ_COLS * 4),
					}),
				),
			);
			serRtBgs.push(
				layers.map((L) =>
					device.createBindGroup({
						layout: serPipe.getBindGroupLayout(0),
						entries: makeEntries(uR, L.rtA, L.rtB, L.rtMeta, xD, yRt, t * D_MODEL * 4, D_MODEL * 4),
					}),
				),
			);
			serLmBgs.push(
				device.createBindGroup({
					layout: serSoftPipe.getBindGroupLayout(0),
					entries: makeEntries(uL, lmA, lmB, lmMeta, xD, yLm, t * D_MODEL * 4, D_MODEL * 4),
				}),
			);
		}

		// Batched R1 and R2 bind groups (tileK = k)
		const uBQ = mkU(kstepDenseQuantParams({ rows: QKV_ROWS, cols: D_MODEL, numTokens: k }));
		const uBO = mkU(kstepDenseQuantParams({ rows: D_MODEL, cols: OPROJ_COLS, numTokens: k }));
		const uBR = mkU(kstepDenseQuantParams({ rows: ROUTER_ROWS, cols: D_MODEL, numTokens: k }));
		const uBL = mkU(
			kstepDenseQuantParams({ rows: VOCAB_VALID, cols: D_MODEL, numTokens: k, outStride: VOCAB_STRIDE, softcap: LOGIT_SOFTCAP }),
		);

		const buildBatched = (pipes: typeof kstepR1, tileK: KStepDenseQuantTileK) => {
			const sQ = selectKStepDenseQuantPipeline(pipes, format, k, "none", tileK);
			const sO = selectKStepDenseQuantPipeline(pipes, format, k, "add", tileK);
			const sL = selectKStepDenseQuantPipeline(pipes, format, k, "softcap", tileK);
			const qBgs = layers.map((L) =>
				device.createBindGroup({
					layout: sQ.pipeline.getBindGroupLayout(0),
					entries: makeEntries(uBQ, L.qkvA, L.qkvB, L.qkvMeta, xD, yQkv),
				}),
			);
			const oBgs = layers.map((L) =>
				device.createBindGroup({
					layout: sO.pipeline.getBindGroupLayout(0),
					entries: makeEntries(uBO, L.opA, L.opB, L.opMeta, xOp, yOp),
				}),
			);
			const rBgs = layers.map((L) =>
				device.createBindGroup({
					layout: sQ.pipeline.getBindGroupLayout(0),
					entries: makeEntries(uBR, L.rtA, L.rtB, L.rtMeta, xD, yRt),
				}),
			);
			const lBg = device.createBindGroup({
				layout: sL.pipeline.getBindGroupLayout(0),
				entries: makeEntries(uBL, lmA, lmB, lmMeta, xD, yLm),
			});
			const dQ = kstepDenseQuantDispatch(QKV_ROWS, k, sQ.tileK, sQ.rowsPerGroup);
			const dO = kstepDenseQuantDispatch(D_MODEL, k, sO.tileK, sO.rowsPerGroup);
			const dR = kstepDenseQuantDispatch(ROUTER_ROWS, k, sQ.tileK, sQ.rowsPerGroup);
			const dL = kstepDenseQuantDispatch(VOCAB_VALID, k, sL.tileK, sL.rowsPerGroup);
			return {
				run48: (pass: GPUComputePassEncoder) => {
					for (const l of VISIT_SCHEDULE) {
						pass.setPipeline(sQ.pipeline);
						pass.setBindGroup(0, qBgs[l]!);
						pass.dispatchWorkgroups(dQ[0], dQ[1], dQ[2]);
						pass.setPipeline(sO.pipeline);
						pass.setBindGroup(0, oBgs[l]!);
						pass.dispatchWorkgroups(dO[0], dO[1], dO[2]);
						pass.setPipeline(sQ.pipeline);
						pass.setBindGroup(0, rBgs[l]!);
						pass.dispatchWorkgroups(dR[0], dR[1], dR[2]);
					}
				},
				runLm: (pass: GPUComputePassEncoder) => {
					pass.setPipeline(sL.pipeline);
					pass.setBindGroup(0, lBg);
					pass.dispatchWorkgroups(dL[0], dL[1], dL[2]);
				},
			};
		};

		const runSer48 = (pass: GPUComputePassEncoder) => {
			for (let t = 0; t < k; t++) {
				for (const l of VISIT_SCHEDULE) {
					pass.setPipeline(serPipe);
					pass.setBindGroup(0, serQkvBgs[t]![l]!);
					pass.dispatchWorkgroups(serQkvWgs);
					pass.setPipeline(serAddPipe);
					pass.setBindGroup(0, serOpBgs[t]![l]!);
					pass.dispatchWorkgroups(serOpWgs);
					pass.setPipeline(serPipe);
					pass.setBindGroup(0, serRtBgs[t]![l]!);
					pass.dispatchWorkgroups(serRtWgs);
				}
			}
		};
		const runSerLm = (pass: GPUComputePassEncoder) => {
			pass.setPipeline(serSoftPipe);
			for (let t = 0; t < k; t++) {
				pass.setBindGroup(0, serLmBgs[t]!);
				pass.dispatchWorkgroups(serLmWgs);
			}
		};

		const bR1 = buildBatched(kstepR1, k);
		const bR2 = buildBatched(kstepR2, k);
		const bR1T4 = k === 8 ? buildBatched(kstepR1, 4) : null;
		const bR2T4 = k === 8 ? buildBatched(kstepR2, 4) : null;
		const runBf48 = (pass: GPUComputePassEncoder) => bf16.run48(k, pass);
		const runBfLm = (pass: GPUComputePassEncoder) => bf16.runLm(k, pass);

		// Warmup
		await timePass(runSer48);
		await timePass(runBf48);
		await timePass(bR1.run48);
		await timePass(bR2.run48);
		if (bR1T4) await timePass(bR1T4.run48);
		if (bR2T4) await timePass(bR2T4.run48);
		await timePass(runSerLm);
		await timePass(runBfLm);
		await timePass(bR1.runLm);
		await timePass(bR2.runLm);
		if (bR1T4) await timePass(bR1T4.runLm);
		if (bR2T4) await timePass(bR2T4.runLm);

		// 5-round TRUE SAME-ROUND PAIRED INTERLEAVED timing (Serial, BF16, R1, R2, R1/t4, R2/t4)
		const s48Ser: number[] = [];
		const s48Bf: number[] = [];
		const s48R1: number[] = [];
		const s48R2: number[] = [];
		const s48R1T4: number[] = [];
		const s48R2T4: number[] = [];
		const sLmSer: number[] = [];
		const sLmBf: number[] = [];
		const sLmR1: number[] = [];
		const sLmR2: number[] = [];
		const sLmR1T4: number[] = [];
		const sLmR2T4: number[] = [];
		for (let r = 0; r < 5; r++) {
			if (r % 2 === 0) {
				s48Ser.push(await timePass(runSer48));
				s48Bf.push(await timePass(runBf48));
				s48R1.push(await timePass(bR1.run48));
				s48R2.push(await timePass(bR2.run48));
				if (bR1T4) s48R1T4.push(await timePass(bR1T4.run48));
				if (bR2T4) s48R2T4.push(await timePass(bR2T4.run48));
				sLmSer.push(await timePass(runSerLm));
				sLmBf.push(await timePass(runBfLm));
				sLmR1.push(await timePass(bR1.runLm));
				sLmR2.push(await timePass(bR2.runLm));
				if (bR1T4) sLmR1T4.push(await timePass(bR1T4.runLm));
				if (bR2T4) sLmR2T4.push(await timePass(bR2T4.runLm));
			} else {
				if (bR2T4) sLmR2T4.push(await timePass(bR2T4.runLm));
				if (bR1T4) sLmR1T4.push(await timePass(bR1T4.runLm));
				sLmR2.push(await timePass(bR2.runLm));
				sLmR1.push(await timePass(bR1.runLm));
				sLmBf.push(await timePass(runBfLm));
				sLmSer.push(await timePass(runSerLm));
				if (bR2T4) s48R2T4.push(await timePass(bR2T4.run48));
				if (bR1T4) s48R1T4.push(await timePass(bR1T4.run48));
				s48R2.push(await timePass(bR2.run48));
				s48R1.push(await timePass(bR1.run48));
				s48Bf.push(await timePass(runBf48));
				s48Ser.push(await timePass(runSer48));
			}
		}

		const stSer48 = p10AndMedian(s48Ser);
		const stBf48 = p10AndMedian(s48Bf);
		const stR1_48 = p10AndMedian(s48R1);
		const stR2_48 = p10AndMedian(s48R2);
		const stR1T4_48 = s48R1T4.length ? p10AndMedian(s48R1T4) : null;
		const stR2T4_48 = s48R2T4.length ? p10AndMedian(s48R2T4) : null;
		let best48 = stR2_48.p10 <= stR1_48.p10 ? { ...stR2_48, v: `R2/t${k}` } : { ...stR1_48, v: `R1/t${k}` };
		if (stR1T4_48 && stR1T4_48.p10 < best48.p10) best48 = { ...stR1T4_48, v: "R1/t4" };
		if (stR2T4_48 && stR2T4_48.p10 < best48.p10) best48 = { ...stR2T4_48, v: "R2/t4" };

		const stSerLm = p10AndMedian(sLmSer);
		const stBfLm = p10AndMedian(sLmBf);
		const stR1Lm = p10AndMedian(sLmR1);
		const stR2Lm = p10AndMedian(sLmR2);
		const stR1T4Lm = sLmR1T4.length ? p10AndMedian(sLmR1T4) : null;
		const stR2T4Lm = sLmR2T4.length ? p10AndMedian(sLmR2T4) : null;
		let bestLm = stR2Lm.p10 <= stR1Lm.p10 ? { ...stR2Lm, v: `R2/t${k}` } : { ...stR1Lm, v: `R1/t${k}` };
		if (stR1T4Lm && stR1T4Lm.p10 < bestLm.p10) bestLm = { ...stR1T4Lm, v: "R1/t4" };
		if (stR2T4Lm && stR2T4Lm.p10 < bestLm.p10) bestLm = { ...stR2T4Lm, v: "R2/t4" };

		const bf = { visit48P10: stBf48.p10, lmP10: stBfLm.p10 };
		const tag = format.toUpperCase();
		// Shipped default is rowsPerGroup=1, tileK=4: bR1 at K=4, bR1T4 at K=8.
		const d48 = k === 8 ? s48R1T4 : s48R1;
		const dLm = k === 8 ? sLmR1T4 : sLmR1;
		const pairedTot = pairedMedianRatio(
			s48Bf.map((v, i) => v + (sLmBf[i] ?? 0)),
			d48.map((v, i) => v + (dLm[i] ?? 0)),
		);
		rows.push({
			label: `${tag} 48-visit dense (K=${k})`,
			format,
			scope: "48v",
			k,
			serialP10Ms: stSer48.p10,
			bf16KStepP10Ms: bf.visit48P10,
			batchedR1P10Ms: stR1_48.p10,
			batchedR2P10Ms: stR2_48.p10,
			bestP10Ms: best48.p10,
			bestMedianMs: best48.median,
			bestVariant: best48.v,
			speedupVsSerial: stSer48.p10 / best48.p10,
			speedupVsBf16: bf.visit48P10 > 0 ? bf.visit48P10 / best48.p10 : 0,
			msPerTokP10: best48.p10 / k,
			effGBs: visitBytes / 1e9 / (best48.p10 / 1e3),
			defaultVariant: "R1/t4",
			pairedVsBf16Median: pairedMedianRatio(s48Bf, d48),
		});
		rows.push({
			label: `${tag} 200K lm_head (K=${k})`,
			format,
			scope: "lm_head",
			k,
			serialP10Ms: stSerLm.p10,
			bf16KStepP10Ms: bf.lmP10,
			batchedR1P10Ms: stR1Lm.p10,
			batchedR2P10Ms: stR2Lm.p10,
			bestP10Ms: bestLm.p10,
			bestMedianMs: bestLm.median,
			bestVariant: bestLm.v,
			speedupVsSerial: stSerLm.p10 / bestLm.p10,
			speedupVsBf16: bf.lmP10 > 0 ? bf.lmP10 / bestLm.p10 : 0,
			msPerTokP10: bestLm.p10 / k,
			effGBs: lmBytes / 1e9 / (bestLm.p10 / 1e3),
			defaultVariant: "R1/t4",
			pairedVsBf16Median: pairedMedianRatio(sLmBf, dLm),
		});
		const totSer = stSer48.p10 + stSerLm.p10;
		const totBf = bf.visit48P10 + bf.lmP10;
		const totBest = best48.p10 + bestLm.p10;
		rows.push({
			label: `${tag} Total 48v+200K (K=${k})`,
			format,
			scope: "total",
			k,
			serialP10Ms: totSer,
			bf16KStepP10Ms: totBf,
			batchedR1P10Ms: stR1_48.p10 + stR1Lm.p10,
			batchedR2P10Ms: stR2_48.p10 + stR2Lm.p10,
			bestP10Ms: totBest,
			bestMedianMs: best48.median + bestLm.median,
			bestVariant: best48.v,
			speedupVsSerial: totSer / totBest,
			speedupVsBf16: totBf > 0 ? totBf / totBest : 0,
			msPerTokP10: totBest / k,
			effGBs: (visitBytes + lmBytes) / 1e9 / (totBest / 1e3),
			defaultVariant: "R1/t4",
			pairedVsBf16Median: pairedTot,
		});

		for (const b of tmpUniforms) b.destroy();
	}

	// Chunked T=32 prefill (48 visits, comparing R1/t4 vs R2/t8 vs BF16 paired)
	{
		const T = 32;
		const uPQ = uploadUniform(device, kstepDenseQuantParams({ rows: QKV_ROWS, cols: D_MODEL, numTokens: T }), "upq");
		const uPO = uploadUniform(device, kstepDenseQuantParams({ rows: D_MODEL, cols: OPROJ_COLS, numTokens: T }), "upo");
		const uPR = uploadUniform(device, kstepDenseQuantParams({ rows: ROUTER_ROWS, cols: D_MODEL, numTokens: T }), "upr");
		const mkPre = (pipes: typeof kstepR1, tileK: KStepDenseQuantTileK) => {
			const sQ = selectKStepDenseQuantPipeline(pipes, format, T, "none", tileK);
			const sO = selectKStepDenseQuantPipeline(pipes, format, T, "add", tileK);
			const qBgs = layers.map((L) =>
				device.createBindGroup({
					layout: sQ.pipeline.getBindGroupLayout(0),
					entries: makeEntries(uPQ, L.qkvA, L.qkvB, L.qkvMeta, xD, yQkv),
				}),
			);
			const oBgs = layers.map((L) =>
				device.createBindGroup({
					layout: sO.pipeline.getBindGroupLayout(0),
					entries: makeEntries(uPO, L.opA, L.opB, L.opMeta, xOp, yOp),
				}),
			);
			const rBgs = layers.map((L) =>
				device.createBindGroup({
					layout: sQ.pipeline.getBindGroupLayout(0),
					entries: makeEntries(uPR, L.rtA, L.rtB, L.rtMeta, xD, yRt),
				}),
			);
			const dQ = kstepDenseQuantDispatch(QKV_ROWS, T, tileK, sQ.rowsPerGroup);
			const dO = kstepDenseQuantDispatch(D_MODEL, T, tileK, sO.rowsPerGroup);
			const dR = kstepDenseQuantDispatch(ROUTER_ROWS, T, tileK, sQ.rowsPerGroup);
			return (pass: GPUComputePassEncoder) => {
				for (const l of VISIT_SCHEDULE) {
					pass.setPipeline(sQ.pipeline);
					pass.setBindGroup(0, qBgs[l]!);
					pass.dispatchWorkgroups(dQ[0], dQ[1], dQ[2]);
					pass.setPipeline(sO.pipeline);
					pass.setBindGroup(0, oBgs[l]!);
					pass.dispatchWorkgroups(dO[0], dO[1], dO[2]);
					pass.setPipeline(sQ.pipeline);
					pass.setBindGroup(0, rBgs[l]!);
					pass.dispatchWorkgroups(dR[0], dR[1], dR[2]);
				}
			};
		};
		const runPreT4 = mkPre(kstepR1, 4);
		const runPreT8 = mkPre(kstepR2, 8);
		const runBfPre = (pass: GPUComputePassEncoder) => bf16.run48(32, pass);
		await timePass(runBfPre);
		await timePass(runPreT4);
		await timePass(runPreT8);
		const sT4: number[] = [];
		const sT8: number[] = [];
		const bfSamples: number[] = [];
		for (let r = 0; r < 4; r++) {
			if (r % 2 === 0) {
				bfSamples.push(await timePass(runBfPre));
				sT4.push(await timePass(runPreT4));
				sT8.push(await timePass(runPreT8));
			} else {
				sT8.push(await timePass(runPreT8));
				sT4.push(await timePass(runPreT4));
				bfSamples.push(await timePass(runBfPre));
			}
		}
		const st4 = p10AndMedian(sT4);
		const st8 = p10AndMedian(sT8);
		const stBf32 = p10AndMedian(bfSamples);
		const bestPre = st4.p10 <= st8.p10 ? { ...st4, v: "R1/t4", tiles: 8 } : { ...st8, v: "R2/t8", tiles: 4 };
		// Compare against 4x the measured K=8 serial time (=32 serial b=1 tokens)
		const k8Row = rows.find((x) => x.scope === "48v" && x.k === 8)!;
		const estSer32 = k8Row.serialP10Ms * 4;
		const bf32 = stBf32.p10;
		rows.push({
			label: `${format.toUpperCase()} 48-visit prefill (T=32)`,
			format,
			scope: "prefill32",
			k: T,
			serialP10Ms: estSer32,
			bf16KStepP10Ms: bf32,
			batchedR1P10Ms: st4.p10,
			batchedR2P10Ms: st8.p10,
			bestP10Ms: bestPre.p10,
			bestMedianMs: bestPre.median,
			bestVariant: `${bestPre.v}(${hasSubgroups ? "sg" : "wg"})`,
			speedupVsSerial: estSer32 / bestPre.p10,
			speedupVsBf16: bf32 > 0 ? bf32 / bestPre.p10 : 0,
			msPerTokP10: bestPre.p10 / T,
			effGBs: (visitBytes * bestPre.tiles) / 1e9 / (bestPre.p10 / 1e3),
			defaultVariant: "R1/t4",
			pairedVsBf16Median: pairedMedianRatio(bfSamples, sT4),
		});
		uPQ.destroy();
		uPO.destroy();
		uPR.destroy();
	}

	qs.destroy();
	resBuf.destroy();
	mapBuf.destroy();
	for (const b of allOwned) b.destroy();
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
	const { adapter, streamingCeilingGBs, vramSavings, parity, parityPassed, benchmarks, gpuLifecycle, gpuErrors, ok } = summary;
	const q8Tot8 = benchmarks.find((r) => r.format === "q8" && r.scope === "total" && r.k === 8);
	const q6Tot8 = benchmarks.find((r) => r.format === "q6" && r.scope === "total" && r.k === 8);
	const q6Pre = benchmarks.find((r) => r.format === "q6" && r.scope === "prefill32");

	status.className = ok ? "sub" : "sub fail";
	status.textContent = `${adapter.vendor} / ${adapter.architecture} · ${parityPassed}/${parity.length} Parity ${ok ? "PASS" : "FAIL"} · Stream ${streamingCeilingGBs.toFixed(0)} GB/s · Dense VRAM ${vramSavings.bf16GB.toFixed(2)}→${vramSavings.q8GB.toFixed(2)}/${vramSavings.q6GB.toFixed(2)} GB · Devices ${gpuLifecycle.devicesCreated}/${gpuLifecycle.devicesDestroyed} · GPU errs=${gpuErrors.length}`;

	const cards = el("div", { class: "cards" });
	const addCard = (label: string, val: string, detail: string, cls: string) => {
		const c = el("div", { class: "card" });
		c.append(el("div", { class: "label" }, label), el("div", { class: `val ${cls}` }, val), el("div", { class: "detail" }, detail));
		cards.append(c);
	};
	addCard("GPU Parity (Q8+Q6+200K)", `${parityPassed}/${parity.length} ${ok ? "PASS" : "FAIL"}`, "GPU quantizer + serial + wg fallback", ok ? "ok" : "fail");
	if (q8Tot8) {
		addCard(
			"Q8 48v+200K (K=8)",
			`${q8Tot8.bestP10Ms.toFixed(2)} ms`,
			`${q8Tot8.speedupVsSerial.toFixed(2)}x vs serial · best ${q8Tot8.speedupVsBf16.toFixed(2)}x / default paired ${q8Tot8.pairedVsBf16Median.toFixed(2)}x vs BF16 (${q8Tot8.msPerTokP10.toFixed(2)} ms/tok)`,
			"ok",
		);
	}
	if (q6Tot8) {
		addCard(
			"Q6 48v+200K (K=8)",
			`${q6Tot8.bestP10Ms.toFixed(2)} ms`,
			`${q6Tot8.speedupVsSerial.toFixed(2)}x vs serial · best ${q6Tot8.speedupVsBf16.toFixed(2)}x / default paired ${q6Tot8.pairedVsBf16Median.toFixed(2)}x vs BF16 (${q6Tot8.msPerTokP10.toFixed(2)} ms/tok)`,
			"ok",
		);
	}
	if (q6Pre) {
		addCard(
			"Q6 48v Prefill (T=32)",
			`${q6Pre.bestP10Ms.toFixed(2)} ms`,
			`${q6Pre.speedupVsSerial.toFixed(2)}x vs serial · best ${q6Pre.speedupVsBf16.toFixed(2)}x / default paired ${q6Pre.pairedVsBf16Median.toFixed(2)}x vs BF16 (${q6Pre.msPerTokP10.toFixed(2)} ms/tok)`,
			"ok",
		);
	}
	root.append(cards);

	const bTable = el("table");
	const bHead = el("thead");
	const bHr = el("tr");
	for (const h of ["Workload (24u→48v + 200K)", "Serial K×b1 (min of 5)", "Batched BF16 (min of 5)", "Best of 4 variants (min of 20)", "vs Serial", "Best vs BF16", "Default R1/t4 vs BF16 (paired median)", "ms/tok", "Logical GB/s"]) {
		bHr.append(el("th", {}, h));
	}
	bHead.append(bHr);
	const bBody = el("tbody");
	// Show the 10 headline rows cleanly (K=4 total, K=8 48v/lm/total, T=32 prefill for both Q8 and Q6)
	const displayRows = benchmarks.filter(
		(r) => (r.k === 4 && r.scope === "total") || r.k === 8 || r.scope === "prefill32",
	);
	for (const r of displayRows) {
		const tr = el("tr");
		tr.append(
			el("td", {}, `${r.label} [${r.bestVariant}]`),
			el("td", {}, `${r.serialP10Ms.toFixed(2)} ms${r.scope === "prefill32" ? " (est. 4x K=8)" : ""}`),
			el("td", {}, `${r.bf16KStepP10Ms.toFixed(2)} ms`),
			el("td", { class: "ok" }, `${r.bestP10Ms.toFixed(2)} ms`),
			el("td", { class: "ok" }, `${r.speedupVsSerial.toFixed(2)}x`),
			el("td", { class: "ok" }, `${r.speedupVsBf16.toFixed(2)}x`),
			el("td", { class: r.pairedVsBf16Median >= 1 ? "ok" : "fail" }, `${r.pairedVsBf16Median.toFixed(2)}x`),
			el("td", {}, `${r.msPerTokP10.toFixed(2)} ms`),
			el("td", {}, `${r.effGBs.toFixed(0)} GB/s`),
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
		el("h1", {}, "Inkling 2 Mini — Batched K=1..8 Q8_G64 / Q6_G64 Dense & 200K LM-Head GEMM"),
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
		status.textContent = "Step 1/4: Measuring streaming ceiling & running 12 strict Q8/Q6 GPU parity tests (incl. 200,058 lm_head)...";
		const fillPipe = device.createComputePipeline({
			layout: "auto",
			compute: { module: device.createShaderModule({ code: FILL_ENTROPY_WGSL }), entryPoint: "main" },
		});
		const streamingCeilingGBs = await measureStreamingCeilingGBs(device, fillPipe);
		const parity = await runParitySuite(device, hasSubgroups);

		status.textContent = "Step 2/4: Allocating resident 24-unique-layer + 200K lm_head BF16 paired reference...";
		const bf16 = await createBf16BenchResident(device, fillPipe, hasSubgroups);

		status.textContent = "Step 3/4: Running same-round paired interleaved Q8_G64 vs BF16 vs Serial (K=4, K=8, T=32)...";
		const q8Rows = await runFormatBenchmark(device, fillPipe, "q8", hasSubgroups, bf16);

		status.textContent = "Step 4/4: Running same-round paired interleaved Q6_G64 vs BF16 vs Serial (K=4, K=8, T=32)...";
		const q6Rows = await runFormatBenchmark(device, fillPipe, "q6", hasSubgroups, bf16);

		bf16.destroy();
		releaseDevice();

		const benchmarks = [...q8Rows, ...q6Rows];
		const parityPassed = parity.filter((p) => p.pass).length;
		const ok = parityPassed === parity.length && gpuErrors.length === 0 && devicesCreated === devicesDestroyed;

		const layerBf16Bytes = (QKV_ROWS * D_MODEL + D_MODEL * OPROJ_COLS + ROUTER_ROWS * D_MODEL) * 2;
		const lmBf16Bytes = VOCAB_VALID * D_MODEL * 2;
		const q8LayerBytes =
			denseQuantBufferSizes("q8", QKV_ROWS, D_MODEL).totalBytes +
			denseQuantBufferSizes("q8", D_MODEL, OPROJ_COLS).totalBytes +
			denseQuantBufferSizes("q8", ROUTER_ROWS, D_MODEL).totalBytes;
		const q6LayerBytes =
			denseQuantBufferSizes("q6", QKV_ROWS, D_MODEL).totalBytes +
			denseQuantBufferSizes("q6", D_MODEL, OPROJ_COLS).totalBytes +
			denseQuantBufferSizes("q6", ROUTER_ROWS, D_MODEL).totalBytes;

		const summary: BenchSummary = {
			ok,
			adapter: { vendor: info.vendor, architecture: info.architecture, subgroups: hasSubgroups, timestampQuery: hasTimestamp },
			streamingCeilingGBs,
			vramSavings: {
				bf16GB: (UNIQUE_LAYERS * layerBf16Bytes + lmBf16Bytes) / 1e9,
				q8GB: (UNIQUE_LAYERS * q8LayerBytes + denseQuantBufferSizes("q8", VOCAB_VALID, D_MODEL).totalBytes) / 1e9,
				q6GB: (UNIQUE_LAYERS * q6LayerBytes + denseQuantBufferSizes("q6", VOCAB_VALID, D_MODEL).totalBytes) / 1e9,
			},
			parity,
			parityPassed,
			parityTotal: parity.length,
			benchmarks,
			gpuLifecycle: { devicesCreated, devicesDestroyed },
			gpuErrors,
			note: "Synthetic incompressible-entropy 24-unique-layer (48-visit schedule) + 200,058×2304 lm_head dense component timing & GPU parity. Does not represent full 18.89 GB real-checkpoint end-to-end throughput or perplexity.",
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
