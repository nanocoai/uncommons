// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Full-residency MoE decode benchmark for Inkling 2 Mini in Chrome WebGPU.
//
// Earlier MoE sweeps reuse 1-2 expert banks (1.15-2.2 GB). The real model keeps every layer's experts
// resident: 20 NVFP4 layers (11.5 GB) + 4 MXFP8 layers (4.2 GB) = 15.7 GB, plus ~3.8 GB of BF16 dense
// weights. This page allocates real-shape banks for all 24 physical layers, runs the real 48-visit
// schedule (layers 0..5, then 6..17 three times, then 18..23) with fresh top-8 routing on every visit,
// submits one command buffer per token like real decode, and reports MoE ms/token and GB/s for:
//   - residency sweeps (2 banks reused -> all 24 distinct layers),
//   - landed kernel variants (rows per lane, load width) at full residency,
//   - a gate/up vs down stage split.
// It also checks one routed visit against an FP64 CPU reference at the top of the allocation.

import {
	dequantizeMXFP8,
	dequantizeNVFP4,
	quantizeMXFP8,
	quantizeNVFP4,
	referenceInklingMoEFfn,
	type MXFP8Tensor,
	type NVFP4Tensor,
} from "./fp-formats.ts";
import { createFpDecodePipelineAsync, fpDims, fpWorkgroupsFor, type FpFormat, type FpVariant } from "./nvfp4-kernels.ts";
import {
	EXPERT_TILE_BYTES,
	buildGroupedMoePlan,
	createGroupedMoePipelines,
	groupedDownWorkgroupsX,
	groupedGateUpWorkgroupsX,
	groupedMoeDims,
	groupedPlanUniform,
	maxGroupedTiles,
	reduceTokensUniform,
	type GroupedMoePipelines,
} from "./nvfp4-grouped-moe.ts";

export const HIDDEN = 2304;
export const INTER = 1152;
export const EXPERTS = 128;
export const TOPK = 8;
export const NV_LAYERS = 20;
export const MX_LAYERS = 4;
const SEED_EXPERTS = 3;
const ROUTE_SETS = 8;
const GATE_CAP = 4.0;
const UP_CAP = 25.0;

/** Physical layer for each of Inkling 2 Mini's 48 logical visits: 0..5, (6..17) x3, 18..23. */
export function inklingVisitSchedule(): number[] {
	const visits: number[] = [];
	for (let l = 0; l < 6; l++) visits.push(l);
	for (let loop = 0; loop < 3; loop++) for (let l = 6; l < 18; l++) visits.push(l);
	for (let l = 18; l < 24; l++) visits.push(l);
	return visits;
}

/** Bytes of one expert's w13 + w2 (weights + block scales) in each format. */
export function expertBytes(format: FpFormat): number {
	const rows13 = 2 * INTER;
	const rows2 = HIDDEN;
	if (format === "nvfp4") return (rows13 * HIDDEN) / 2 + (rows13 * HIDDEN) / 16 + (rows2 * INTER) / 2 + (rows2 * INTER) / 16;
	return rows13 * HIDDEN + (rows13 * HIDDEN) / 32 + rows2 * INTER + (rows2 * INTER) / 32;
}

interface Bank {
	format: FpFormat;
	w13: GPUBuffer;
	s13: GPUBuffer;
	w2: GPUBuffer;
	s2: GPUBuffer;
	es13: GPUBuffer | null;
	es2: GPUBuffer | null;
	bytes: number;
}

interface Seeds {
	nv13: NVFP4Tensor;
	nv2: NVFP4Tensor;
	mx13: MXFP8Tensor;
	mx2: MXFP8Tensor;
}

interface Config {
	id: string;
	label: string;
	/** Which logical visits run: all 48, only NVFP4 layers (44), or only MXFP8 layers (4). */
	visits: "all" | "nv" | "mx";
	/** Distinct NVFP4 / MXFP8 banks used; physical layer l maps to bank l % n. */
	nvBanks: number;
	mxBanks: number;
	stage: "both" | "gateUp" | "down";
}

interface VariantPair {
	id: string;
	nv: FpVariant;
	mx: FpVariant;
}

export interface ResultRow {
	config: string;
	label: string;
	variant: string;
	stage: string;
	visits: number;
	touchedGB: number;
	activeMBPerToken: number;
	gpuMsMedian: number;
	gpuMsP10: number;
	gpuMsP90: number;
	gbPerSec: number;
	/** GB/s at the best-decile (p10) time: least affected by other processes sharing the GPU and memory. */
	gbPerSecP10: number;
	/** Best-decile GB/s as a fraction of the same page's best-decile streaming-read GB/s. */
	vsStreamP10: number | null;
	/** Median GPU microseconds per dispatch in one token (fixed dispatch cost for the probe rows). */
	usPerDispatchMedian: number;
	wallMsPerToken: number;
	samples: number;
	finite: boolean;
}

export interface CheckRow {
	name: string;
	pass: boolean;
	maxErr: number;
	limit: number;
	note: string;
}

export interface Report {
	adapter: string;
	residentGB: number;
	ballastGB: number;
	rounds: number;
	tokensPerBurst: number;
	checks: CheckRow[];
	rows: ResultRow[];
	singleTokenLatencyMs: number[];
	gpuErrors: string[];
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

function randF32(len: number, seed: number, scale: number): Float32Array {
	const rng = mulberry32(seed);
	const out = new Float32Array(len);
	for (let i = 0; i < len; i++) out[i] = (rng() * 2 - 1) * scale;
	return out;
}

function quantile(xs: number[], q: number): number {
	const s = [...xs].sort((a, b) => a - b);
	return s[Math.min(s.length - 1, Math.max(0, Math.round(q * (s.length - 1))))]!;
}

const tick = () => new Promise<void>((r) => setTimeout(r, 0));

function upload(device: GPUDevice, data: ArrayBufferView, usage: GPUBufferUsageFlags): GPUBuffer {
	const size = Math.max(4, Math.ceil(data.byteLength / 4) * 4);
	const buf = device.createBuffer({ size, usage: usage | GPUBufferUsage.COPY_DST });
	device.queue.writeBuffer(buf, 0, data.buffer, data.byteOffset, data.byteLength);
	return buf;
}

async function readF32(device: GPUDevice, src: GPUBuffer, count: number): Promise<Float32Array> {
	const st = device.createBuffer({ size: count * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(src, 0, st, 0, count * 4);
	device.queue.submit([enc.finish()]);
	await st.mapAsync(GPUMapMode.READ);
	const out = new Float32Array(st.getMappedRange().slice(0));
	st.unmap();
	st.destroy();
	return out;
}

/** Allocate `experts * oneBytes` and fill it on the GPU by repeating a SEED_EXPERTS-expert seed (expert e = seed[e % 3]). */
function tiledBank(device: GPUDevice, seed: GPUBuffer, oneBytes: number): GPUBuffer {
	const total = EXPERTS * oneBytes;
	const seedBytes = SEED_EXPERTS * oneBytes;
	const buf = device.createBuffer({ size: total, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
	const enc = device.createCommandEncoder();
	for (let off = 0; off < total; off += seedBytes) enc.copyBufferToBuffer(seed, 0, buf, off, Math.min(seedBytes, total - off));
	device.queue.submit([enc.finish()]);
	return buf;
}

function tiledScales(src: Float32Array): Float32Array {
	return Float32Array.from({ length: EXPERTS }, (_, e) => src[e % SEED_EXPERTS]!);
}

function makeSeeds(): Seeds {
	return {
		nv13: quantizeNVFP4(randF32(SEED_EXPERTS * 2 * INTER * HIDDEN, 11, 0.05), SEED_EXPERTS, 2 * INTER, HIDDEN),
		nv2: quantizeNVFP4(randF32(SEED_EXPERTS * HIDDEN * INTER, 12, 0.05), SEED_EXPERTS, HIDDEN, INTER),
		mx13: quantizeMXFP8(randF32(SEED_EXPERTS * 2 * INTER * HIDDEN, 13, 0.05), SEED_EXPERTS, 2 * INTER, HIDDEN),
		mx2: quantizeMXFP8(randF32(SEED_EXPERTS * HIDDEN * INTER, 14, 0.05), SEED_EXPERTS, HIDDEN, INTER),
	};
}

async function allocateBanks(
	device: GPUDevice,
	seeds: Seeds,
	onProgress: (msg: string) => void,
): Promise<{ nv: Bank[]; mx: Bank[] }> {
	const seedBuf = (t: { weight: Uint8Array; scales: Uint8Array }) => ({
		w: upload(device, t.weight, GPUBufferUsage.COPY_SRC),
		s: upload(device, t.scales, GPUBufferUsage.COPY_SRC),
	});
	const nv13 = seedBuf(seeds.nv13);
	const nv2 = seedBuf(seeds.nv2);
	const mx13 = seedBuf(seeds.mx13);
	const mx2 = seedBuf(seeds.mx2);
	const per = (t: { weight: Uint8Array; scales: Uint8Array }) => ({ w: t.weight.byteLength / SEED_EXPERTS, s: t.scales.byteLength / SEED_EXPERTS });
	const nv13Per = per(seeds.nv13);
	const nv2Per = per(seeds.nv2);
	const mx13Per = per(seeds.mx13);
	const mx2Per = per(seeds.mx2);
	const es13 = tiledScales(seeds.nv13.expertScales);
	const es2 = tiledScales(seeds.nv2.expertScales);

	const nv: Bank[] = [];
	const mx: Bank[] = [];
	for (let l = 0; l < NV_LAYERS; l++) {
		device.pushErrorScope("out-of-memory");
		nv.push({
			format: "nvfp4",
			w13: tiledBank(device, nv13.w, nv13Per.w),
			s13: tiledBank(device, nv13.s, nv13Per.s),
			w2: tiledBank(device, nv2.w, nv2Per.w),
			s2: tiledBank(device, nv2.s, nv2Per.s),
			es13: upload(device, es13, GPUBufferUsage.STORAGE),
			es2: upload(device, es2, GPUBufferUsage.STORAGE),
			bytes: EXPERTS * expertBytes("nvfp4"),
		});
		const err = await device.popErrorScope();
		if (err) throw new Error(`Out of GPU memory allocating NVFP4 layer ${l}: ${err.message}`);
		await device.queue.onSubmittedWorkDone();
		onProgress(`Allocated NVFP4 layer ${l + 1}/${NV_LAYERS}`);
	}
	for (let l = 0; l < MX_LAYERS; l++) {
		device.pushErrorScope("out-of-memory");
		mx.push({
			format: "mxfp8",
			w13: tiledBank(device, mx13.w, mx13Per.w),
			s13: tiledBank(device, mx13.s, mx13Per.s),
			w2: tiledBank(device, mx2.w, mx2Per.w),
			s2: tiledBank(device, mx2.s, mx2Per.s),
			es13: null,
			es2: null,
			bytes: EXPERTS * expertBytes("mxfp8"),
		});
		const err = await device.popErrorScope();
		if (err) throw new Error(`Out of GPU memory allocating MXFP8 layer ${20 + l}: ${err.message}`);
		await device.queue.onSubmittedWorkDone();
		onProgress(`Allocated MXFP8 layer ${20 + l}/${20 + MX_LAYERS - 1}`);
	}
	for (const b of [nv13, nv2, mx13, mx2]) {
		b.w.destroy();
		b.s.destroy();
	}
	return { nv, mx };
}

/** Untouched filler that brings total residency to the real model's ~19.5 GB (BF16 dense weights live here). */
async function allocateBallast(device: GPUDevice, gb: number): Promise<GPUBuffer[]> {
	const out: GPUBuffer[] = [];
	const chunk = 512 * 1024 * 1024;
	let left = Math.round(gb * 1e9);
	while (left > 0) {
		const size = Math.min(chunk, Math.ceil(left / 4) * 4);
		device.pushErrorScope("out-of-memory");
		const b = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		const enc = device.createCommandEncoder();
		enc.clearBuffer(b);
		device.queue.submit([enc.finish()]);
		const err = await device.popErrorScope();
		if (err) throw new Error(`Out of GPU memory allocating ballast: ${err.message}`);
		out.push(b);
		left -= size;
	}
	await device.queue.onSubmittedWorkDone();
	return out;
}

/** Route ids/gates for ROUTE_SETS tokens x 48 visits, each slot padded to the storage offset alignment. */
function makeRoutes(device: GPUDevice, align: number, seed: number): { ids: GPUBuffer; gates: GPUBuffer } {
	const visits = 48;
	const slotU32 = align / 4;
	const ids = new Uint32Array(ROUTE_SETS * visits * slotU32);
	const gates = new Float32Array(ROUTE_SETS * visits * slotU32);
	const rng = mulberry32(seed);
	for (let t = 0; t < ROUTE_SETS; t++) {
		for (let v = 0; v < visits; v++) {
			const base = (t * visits + v) * slotU32;
			const picked = new Set<number>();
			while (picked.size < TOPK) picked.add(Math.floor(rng() * EXPERTS));
			let k = 0;
			let sum = 0;
			for (const e of picked) {
				ids[base + k] = e;
				const g = 0.2 + rng();
				gates[base + k] = g;
				sum += g;
				k++;
			}
			for (let j = 0; j < TOPK; j++) gates[base + j] = gates[base + j]! / sum;
		}
	}
	return { ids: upload(device, ids, GPUBufferUsage.STORAGE), gates: upload(device, gates, GPUBufferUsage.STORAGE) };
}

interface Pipes {
	gu: GPUComputePipeline;
	dn: GPUComputePipeline;
	dGu: GPUBuffer;
	dDn: GPUBuffer;
	v: FpVariant;
}

async function makePipes(device: GPUDevice, v: FpVariant): Promise<Pipes> {
	const [gu, dn] = await Promise.all([
		createFpDecodePipelineAsync(device, v, "expertGateUp", { gateCap: GATE_CAP, upCap: UP_CAP }),
		createFpDecodePipelineAsync(device, v, "expertDown"),
	]);
	return {
		gu,
		dn,
		dGu: upload(device, fpDims(v.format, v.load, INTER, HIDDEN, TOPK), GPUBufferUsage.UNIFORM),
		dDn: upload(device, fpDims(v.format, v.load, HIDDEN, INTER, TOPK), GPUBufferUsage.UNIFORM),
		v,
	};
}

interface Shared {
	x: GPUBuffer;
	act: GPUBuffer;
	y: GPUBuffer;
	routes: { ids: GPUBuffer; gates: GPUBuffer };
	align: number;
}

function visitBindGroups(device: GPUDevice, p: Pipes, bank: Bank, sh: Shared, routeSlot: number) {
	const idsRes = { buffer: sh.routes.ids, offset: routeSlot * sh.align, size: TOPK * 4 };
	const gatesRes = { buffer: sh.routes.gates, offset: routeSlot * sh.align, size: TOPK * 4 };
	const gu: GPUBindGroupEntry[] = [
		{ binding: 0, resource: { buffer: bank.w13 } },
		{ binding: 1, resource: { buffer: bank.s13 } },
		{ binding: 2, resource: { buffer: sh.x } },
		{ binding: 3, resource: { buffer: sh.act } },
		{ binding: 4, resource: { buffer: p.dGu } },
		{ binding: 6, resource: idsRes },
	];
	const dn: GPUBindGroupEntry[] = [
		{ binding: 0, resource: { buffer: bank.w2 } },
		{ binding: 1, resource: { buffer: bank.s2 } },
		{ binding: 2, resource: { buffer: sh.act } },
		{ binding: 3, resource: { buffer: sh.y } },
		{ binding: 4, resource: { buffer: p.dDn } },
		{ binding: 6, resource: idsRes },
		{ binding: 7, resource: gatesRes },
	];
	if (bank.es13 && bank.es2) {
		gu.push({ binding: 5, resource: { buffer: bank.es13 } });
		dn.push({ binding: 5, resource: { buffer: bank.es2 } });
	}
	return {
		gu: device.createBindGroup({ layout: p.gu.getBindGroupLayout(0), entries: gu }),
		dn: device.createBindGroup({ layout: p.dn.getBindGroupLayout(0), entries: dn }),
	};
}

interface TokenPlan {
	groupedOutput?: { buffer: GPUBuffer; tokens: number };
	/** Per route set, the ordered dispatches of one token. */
	tokens: { pipe: GPUComputePipeline; bg: GPUBindGroup; x: number; y: number; indirect?: GPUBuffer }[][];
	visits: number;
	activeBytes: number;
	touchedBytes: number;
}

function buildPlan(
	device: GPUDevice,
	cfg: Config,
	pair: { nv: Pipes; mx: Pipes },
	banks: { nv: Bank[]; mx: Bank[] },
	sh: Shared,
): TokenPlan {
	const schedule = inklingVisitSchedule();
	const tokens: TokenPlan["tokens"] = [];
	let visits = 0;
	let activeBytes = 0;
	const touched = new Set<Bank>();
	for (let t = 0; t < ROUTE_SETS; t++) {
		const ops: TokenPlan["tokens"][number] = [];
		schedule.forEach((layer, v) => {
			const isNV = layer < NV_LAYERS;
			if ((cfg.visits === "nv" && !isNV) || (cfg.visits === "mx" && isNV)) return;
			const bank = isNV ? banks.nv[layer % cfg.nvBanks]! : banks.mx[(layer - NV_LAYERS) % cfg.mxBanks]!;
			const p = isNV ? pair.nv : pair.mx;
			const bg = visitBindGroups(device, p, bank, sh, t * 48 + v);
			if (cfg.stage !== "down") ops.push({ pipe: p.gu, bg: bg.gu, x: fpWorkgroupsFor(INTER, p.v), y: TOPK });
			if (cfg.stage !== "gateUp") ops.push({ pipe: p.dn, bg: bg.dn, x: fpWorkgroupsFor(HIDDEN, p.v), y: 1 });
			if (t === 0) {
				visits++;
				touched.add(bank);
				const per = expertBytes(bank.format);
				const frac13 = bank.format === "nvfp4" ? (2 * INTER * HIDDEN * 9) / 16 / per : (2 * INTER * HIDDEN * 33) / 32 / per;
				activeBytes += TOPK * per * (cfg.stage === "both" ? 1 : cfg.stage === "gateUp" ? frac13 : 1 - frac13);
			}
		});
		tokens.push(ops);
	}
	const touchedBytes = [...touched].reduce((s, b) => s + b.bytes, 0);
	return { tokens, visits, activeBytes, touchedBytes };
}

/** Pure streaming-read kernel: the same page's achievable DRAM bandwidth right now, used as a contention-robust reference. */
const STREAM_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> A: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> sink: array<u32>;
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let total = arrayLength(&A);
	let stride = nwg.x * 256u;
	var acc = vec4<u32>(0u);
	for (var i = gid.x; i < total; i += stride) { acc = acc ^ A[i]; }
	if (all(acc == vec4<u32>(0x9e3779b9u))) { sink[0] = acc.x; }
}`;
const STREAM_CHUNK = 512 * 1024 * 1024;
const STREAM_CHUNKS = 3;

/** A "token" that streams 3 x 512 MiB of resident ballast (about one MoE token's 1.6-1.8 GB of expert bytes). */
async function buildStreamPlan(device: GPUDevice, ballast: GPUBuffer[]): Promise<{ plan: TokenPlan; sink: GPUBuffer } | null> {
	const full = ballast.filter((b) => b.size === STREAM_CHUNK);
	if (full.length < STREAM_CHUNKS) return null;
	const pipe = await device.createComputePipelineAsync({
		label: "stream_read_reference",
		layout: "auto",
		compute: { module: device.createShaderModule({ code: STREAM_WGSL }), entryPoint: "main" },
	});
	const sink = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });
	const ops = full.slice(0, STREAM_CHUNKS).map((b) => ({
		pipe,
		bg: device.createBindGroup({
			layout: pipe.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: b } },
				{ binding: 1, resource: { buffer: sink } },
			],
		}),
		x: 4096,
		y: 1,
	}));
	return { plan: { tokens: [ops], visits: 0, activeBytes: STREAM_CHUNKS * STREAM_CHUNK, touchedBytes: STREAM_CHUNKS * STREAM_CHUNK }, sink };
}

/** Near-empty kernel; every dispatch reads and writes the same buffer, so each one must wait for the previous one. */
const CHAIN_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> B: array<u32>;
@compute @workgroup_size(128, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let i = gid.x % arrayLength(&B);
	B[i] = B[i] + 1u;
}`;

/**
 * Dependent-dispatch overhead probe: `count` back-to-back dispatches of a near-empty kernel with `workgroups`
 * workgroups each. GPU ms / count is the fixed cost every dependent dispatch adds to a decode token.
 */
async function buildChainPlan(device: GPUDevice, count: number, workgroups: number): Promise<{ plan: TokenPlan; buf: GPUBuffer }> {
	const pipe = await device.createComputePipelineAsync({
		label: "dependent_dispatch_probe",
		layout: "auto",
		compute: { module: device.createShaderModule({ code: CHAIN_WGSL }), entryPoint: "main" },
	});
	const buf = device.createBuffer({ size: 4096 * 4, usage: GPUBufferUsage.STORAGE });
	const bg = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: buf } }] });
	const ops = Array.from({ length: count }, () => ({ pipe, bg, x: workgroups, y: 1 }));
	return { plan: { tokens: [ops], visits: 0, activeBytes: 0, touchedBytes: 0 }, buf };
}

/**
 * Same NVFP4 decode math as the MoE kernels, but as one large matvec per bank (every expert's w13 rows at once):
 * separates the cost of FP4 decode arithmetic from the cost of the MoE kernels' many small per-expert dispatches.
 */
async function buildBigMatvecPlan(
	device: GPUDevice,
	banks: Bank[],
	x: GPUBuffer,
	decode: "f16bits" | "alu",
): Promise<{ plan: TokenPlan; y: GPUBuffer; dims: GPUBuffer }> {
	const v: FpVariant = { format: "nvfp4", load: "vec4", rowsPerLane: 2, reduce: "subgroup", decode };
	const pipe = await createFpDecodePipelineAsync(device, v, "matvec");
	const rows = EXPERTS * 2 * INTER;
	const dims = upload(device, fpDims("nvfp4", "vec4", rows, HIDDEN, 0), GPUBufferUsage.UNIFORM);
	const y = device.createBuffer({ size: rows * 4, usage: GPUBufferUsage.STORAGE });
	const use = banks.slice(0, 4);
	const ops = use.map((b) => ({
		pipe,
		bg: device.createBindGroup({
			layout: pipe.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: b.w13 } },
				{ binding: 1, resource: { buffer: b.s13 } },
				{ binding: 2, resource: { buffer: x } },
				{ binding: 3, resource: { buffer: y } },
				{ binding: 4, resource: { buffer: dims } },
				{ binding: 5, resource: { buffer: b.es13! } },
			],
		}),
		x: fpWorkgroupsFor(rows, v),
		y: 1,
	}));
	const bytes = use.length * (rows * HIDDEN * 9) / 16;
	return { plan: { tokens: [ops], visits: 0, activeBytes: bytes, touchedBytes: bytes }, y, dims };
}

/**
 * The big matvec split into MoE-visit-sized dispatches (18,432 rows = 21 MB each, like one gate/up visit):
 * separates the cost of small dispatches from the cost of MoE routing.
 */
async function buildSplitMatvecPlan(device: GPUDevice, banks: Bank[], x: GPUBuffer): Promise<{ plan: TokenPlan; y: GPUBuffer; dims: GPUBuffer }> {
	const v: FpVariant = { format: "nvfp4", load: "vec4", rowsPerLane: 2, reduce: "subgroup" };
	const pipe = await createFpDecodePipelineAsync(device, v, "matvec");
	const bankRows = EXPERTS * 2 * INTER;
	const chunkRows = 8 * 2 * INTER; // the w13 rows of 8 experts
	const rowBytes = HIDDEN / 2;
	const scaleRowBytes = HIDDEN / 16;
	const dims = upload(device, fpDims("nvfp4", "vec4", chunkRows, HIDDEN, 0), GPUBufferUsage.UNIFORM);
	const y = device.createBuffer({ size: bankRows * 4, usage: GPUBufferUsage.STORAGE });
	const ops: TokenPlan["tokens"][number] = [];
	for (const b of banks.slice(0, 4)) {
		for (let c = 0; c < bankRows / chunkRows; c++) {
			ops.push({
				pipe,
				bg: device.createBindGroup({
					layout: pipe.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: b.w13, offset: c * chunkRows * rowBytes, size: chunkRows * rowBytes } },
						{ binding: 1, resource: { buffer: b.s13, offset: c * chunkRows * scaleRowBytes, size: chunkRows * scaleRowBytes } },
						{ binding: 2, resource: { buffer: x } },
						{ binding: 3, resource: { buffer: y, offset: c * chunkRows * 4, size: chunkRows * 4 } },
						{ binding: 4, resource: { buffer: dims } },
						{ binding: 5, resource: { buffer: b.es13! } },
					],
				}),
				x: fpWorkgroupsFor(chunkRows, v),
				y: 1,
			});
		}
	}
	const bytes = 4 * (bankRows * HIDDEN * 9) / 16;
	return { plan: { tokens: [ops], visits: 0, activeBytes: bytes, touchedBytes: bytes }, y, dims };
}

/**
 * K-token speculative-verify MoE step through the grouped kernels (nvfp4-grouped-moe.ts): for each of the 48 visits,
 * GPU tile planner -> grouped gate/up (indirect) -> grouped down (indirect) -> token reduce. Routing is Zipf(alpha)
 * over a fresh random expert permutation per visit, so each layer has its own hot experts; alpha = 0 is uniform.
 * activeBytes counts each distinct routed expert once per visit (the bytes a perfect K-token kernel must read).
 */
function buildGroupedPlan(
	device: GPUDevice,
	pipes: GroupedMoePipelines,
	banks: { nv: Bank[]; mx: Bank[] },
	K: number,
	alpha: number,
	seed: number,
	wg: { gateUpX: number; downX: number } = { gateUpX: groupedGateUpWorkgroupsX(INTER), downX: groupedDownWorkgroupsX(HIDDEN) },
): { plan: TokenPlan; bufs: GPUBuffer[]; avgActiveExperts: number; avgTiles: number } {
	const schedule = inklingVisitSchedule();
	const align = device.limits.minStorageBufferOffsetAlignment;
	const routeBytes = K * TOPK * 4;
	const slot = Math.ceil(routeBytes / align) * align;
	const slots = ROUTE_SETS * schedule.length;
	const ids = new Uint32Array((slots * slot) / 4);
	const gates = new Float32Array((slots * slot) / 4);
	const rng = mulberry32(seed);
	const cdf = new Float64Array(EXPERTS);
	let acc = 0;
	for (let e = 0; e < EXPERTS; e++) {
		acc += 1 / Math.pow(e + 1, alpha);
		cdf[e] = acc;
	}
	let activeExperts = 0;
	let tiles = 0;
	let activeBytes = 0;
	for (let t = 0; t < ROUTE_SETS; t++) {
		schedule.forEach((layer, v) => {
			const perm = Array.from({ length: EXPERTS }, (_, i) => i);
			for (let i = EXPERTS - 1; i > 0; i--) {
				const j = Math.floor(rng() * (i + 1));
				[perm[i], perm[j]] = [perm[j]!, perm[i]!];
			}
			const base = ((t * schedule.length + v) * slot) / 4;
			const visitIds = new Uint32Array(K * TOPK);
			for (let tok = 0; tok < K; tok++) {
				const picked = new Set<number>();
				while (picked.size < TOPK) {
					const u = rng() * acc;
					let lo = 0;
					let hi = EXPERTS - 1;
					while (lo < hi) {
						const mid = (lo + hi) >> 1;
						if (cdf[mid]! < u) lo = mid + 1;
						else hi = mid;
					}
					picked.add(perm[lo]!);
				}
				let k = 0;
				let sum = 0;
				for (const e of picked) {
					ids[base + tok * TOPK + k] = e;
					visitIds[tok * TOPK + k] = e;
					const g = 0.2 + rng();
					gates[base + tok * TOPK + k] = g;
					sum += g;
					k++;
				}
				for (let j = 0; j < TOPK; j++) gates[base + tok * TOPK + j] = (8 * gates[base + tok * TOPK + j]!) / sum;
			}
			const plan = buildGroupedMoePlan(visitIds, K, TOPK, EXPERTS);
			activeExperts += plan.activeExperts;
			tiles += plan.numTiles;
			activeBytes += plan.activeExperts * expertBytes(layer < NV_LAYERS ? "nvfp4" : "mxfp8");
		});
	}
	const idsB = upload(device, ids, GPUBufferUsage.STORAGE);
	const gatesB = upload(device, gates, GPUBufferUsage.STORAGE);
	const capTiles = maxGroupedTiles(K, TOPK, EXPERTS);
	const tileB = device.createBuffer({ size: capTiles * EXPERT_TILE_BYTES, usage: GPUBufferUsage.STORAGE });
	const indGu = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT });
	const indDn = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT });
	const xB = upload(device, randF32(K * HIDDEN, 51, 1.0), GPUBufferUsage.STORAGE);
	const actB = device.createBuffer({ size: K * TOPK * INTER * 4, usage: GPUBufferUsage.STORAGE });
	const pairB = device.createBuffer({ size: K * TOPK * HIDDEN * 4, usage: GPUBufferUsage.STORAGE });
	const yB = device.createBuffer({
		size: K * HIDDEN * 4,
		usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
	});
	// Indirect workgroup counts come from the kernel module that owns the pipelines (rows per workgroup differ).
	const pPlan = upload(device, groupedPlanUniform(K, TOPK, EXPERTS, wg.gateUpX, wg.downX), GPUBufferUsage.UNIFORM);
	const dims = {
		nvGu: upload(device, groupedMoeDims("nvfp4", INTER, HIDDEN, TOPK, capTiles), GPUBufferUsage.UNIFORM),
		nvDn: upload(device, groupedMoeDims("nvfp4", HIDDEN, INTER, TOPK, capTiles), GPUBufferUsage.UNIFORM),
		mxGu: upload(device, groupedMoeDims("mxfp8", INTER, HIDDEN, TOPK, capTiles), GPUBufferUsage.UNIFORM),
		mxDn: upload(device, groupedMoeDims("mxfp8", HIDDEN, INTER, TOPK, capTiles), GPUBufferUsage.UNIFORM),
	};
	const pRed = upload(device, reduceTokensUniform(K, HIDDEN, TOPK, false), GPUBufferUsage.UNIFORM);
	const tokens: TokenPlan["tokens"] = [];
	for (let t = 0; t < ROUTE_SETS; t++) {
		const ops: TokenPlan["tokens"][number] = [];
		schedule.forEach((layer, v) => {
			const isNV = layer < NV_LAYERS;
			const bank = isNV ? banks.nv[layer]! : banks.mx[layer - NV_LAYERS]!;
			const off = (t * schedule.length + v) * slot;
			const idsRes = { buffer: idsB, offset: off, size: routeBytes };
			const gatesRes = { buffer: gatesB, offset: off, size: routeBytes };
			ops.push({
				pipe: pipes.buildTiles,
				bg: device.createBindGroup({
					layout: pipes.buildTiles.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: pPlan } },
						{ binding: 1, resource: idsRes },
						{ binding: 2, resource: { buffer: tileB } },
						{ binding: 3, resource: { buffer: indGu } },
						{ binding: 4, resource: { buffer: indDn } },
					],
				}),
				x: 1,
				y: 1,
			});
			const gu = isNV ? pipes.nvfp4GateUp : pipes.mxfp8GateUp;
			const guEntries: GPUBindGroupEntry[] = [
				{ binding: 0, resource: { buffer: bank.w13 } },
				{ binding: 1, resource: { buffer: bank.s13 } },
				{ binding: 2, resource: { buffer: xB } },
				{ binding: 3, resource: { buffer: actB } },
				{ binding: 4, resource: { buffer: isNV ? dims.nvGu : dims.mxGu } },
				{ binding: 5, resource: { buffer: tileB } },
			];
			if (isNV) guEntries.push({ binding: 6, resource: { buffer: bank.es13! } });
			ops.push({ pipe: gu, bg: device.createBindGroup({ layout: gu.getBindGroupLayout(0), entries: guEntries }), x: 0, y: 0, indirect: indGu });
			const dn = isNV ? pipes.nvfp4Down : pipes.mxfp8Down;
			const dnEntries: GPUBindGroupEntry[] = [
				{ binding: 0, resource: { buffer: bank.w2 } },
				{ binding: 1, resource: { buffer: bank.s2 } },
				{ binding: 2, resource: { buffer: actB } },
				{ binding: 3, resource: { buffer: pairB } },
				{ binding: 4, resource: { buffer: isNV ? dims.nvDn : dims.mxDn } },
				{ binding: 5, resource: { buffer: tileB } },
				{ binding: 6, resource: gatesRes },
			];
			if (isNV) dnEntries.push({ binding: 7, resource: { buffer: bank.es2! } });
			ops.push({ pipe: dn, bg: device.createBindGroup({ layout: dn.getBindGroupLayout(0), entries: dnEntries }), x: 0, y: 0, indirect: indDn });
			ops.push({
				pipe: pipes.reduceTokens,
				bg: device.createBindGroup({
					layout: pipes.reduceTokens.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: pRed } },
						{ binding: 1, resource: { buffer: pairB } },
						{ binding: 2, resource: { buffer: yB } },
					],
				}),
				x: Math.ceil(HIDDEN / 64),
				y: K,
			});
		});
		tokens.push(ops);
	}
	const touched = banks.nv.reduce((sum, b) => sum + b.bytes, 0) + banks.mx.reduce((sum, b) => sum + b.bytes, 0);
	return {
		plan: {
			tokens, visits: schedule.length, activeBytes: activeBytes / ROUTE_SETS, touchedBytes: touched,
			groupedOutput: { buffer: yB, tokens: K },
		},
		bufs: [idsB, gatesB, tileB, indGu, indDn, xB, actB, pairB, yB, pPlan, dims.nvGu, dims.nvDn, dims.mxGu, dims.mxDn, pRed],
		avgActiveExperts: activeExperts / slots,
		avgTiles: tiles / slots,
	};
}

/** Submit `count` tokens back to back (one command buffer each, like real decode); return per-token GPU ms and wall ms/token. */
async function runBurst(
	device: GPUDevice,
	plan: TokenPlan,
	sh: Shared,
	count: number,
	startSet: number,
	timestamps: boolean,
): Promise<{ gpuMs: number[]; wallMsPerToken: number }> {
	const qs = timestamps ? device.createQuerySet({ type: "timestamp", count: 2 * count }) : null;
	const t0 = performance.now();
	for (let i = 0; i < count; i++) {
		const ops = plan.tokens[(startSet + i) % plan.tokens.length]!;
		const enc = device.createCommandEncoder();
		enc.clearBuffer(plan.groupedOutput?.buffer ?? sh.y);
		const pass = enc.beginComputePass(
			qs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 } } : undefined,
		);
		for (const op of ops) {
			pass.setPipeline(op.pipe);
			pass.setBindGroup(0, op.bg);
			if (op.indirect) pass.dispatchWorkgroupsIndirect(op.indirect, 0);
			else pass.dispatchWorkgroups(op.x, op.y);
		}
		pass.end();
		device.queue.submit([enc.finish()]);
	}
	await device.queue.onSubmittedWorkDone();
	const wallMsPerToken = (performance.now() - t0) / count;
	const gpuMs: number[] = [];
	if (qs) {
		const res = device.createBuffer({ size: 16 * count, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
		const rd = device.createBuffer({ size: 16 * count, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
		const enc = device.createCommandEncoder();
		enc.resolveQuerySet(qs, 0, 2 * count, res, 0);
		enc.copyBufferToBuffer(res, 0, rd, 0, 16 * count);
		device.queue.submit([enc.finish()]);
		await rd.mapAsync(GPUMapMode.READ);
		const ns = new BigInt64Array(rd.getMappedRange());
		for (let i = 0; i < count; i++) gpuMs.push(Number(ns[2 * i + 1]! - ns[2 * i]!) / 1e6);
		rd.unmap();
		rd.destroy();
		res.destroy();
		qs.destroy();
	} else {
		for (let i = 0; i < count; i++) gpuMs.push(wallMsPerToken);
	}
	return { gpuMs, wallMsPerToken };
}

/** One routed visit at the top of the allocation (last NVFP4 / MXFP8 layer, experts 0..2 and 125..127) vs FP64 CPU. */
async function checkVisit(
	device: GPUDevice,
	format: FpFormat,
	p: Pipes,
	bank: Bank,
	deq: { w13: Float32Array; w2: Float32Array },
): Promise<CheckRow> {
	const align = device.limits.minStorageBufferOffsetAlignment;
	const ids = new Uint32Array([127, 0, 64, 1, 126, 2, 125, 97]);
	const gates = new Float32Array([0.21, 0.09, 0.14, 0.11, 0.17, 0.08, 0.12, 0.08]);
	const x = randF32(HIDDEN, 31, 1.0);
	const residual = randF32(HIDDEN, 32, 0.5);
	const idBuf = upload(device, ids, GPUBufferUsage.STORAGE);
	const gBuf = upload(device, gates, GPUBufferUsage.STORAGE);
	const sh: Shared = {
		x: upload(device, x, GPUBufferUsage.STORAGE),
		act: device.createBuffer({ size: TOPK * INTER * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }),
		y: upload(device, residual, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC),
		routes: { ids: idBuf, gates: gBuf },
		align,
	};
	const bg = visitBindGroups(device, p, bank, sh, 0);
	const enc = device.createCommandEncoder();
	const pass = enc.beginComputePass();
	pass.setPipeline(p.gu);
	pass.setBindGroup(0, bg.gu);
	pass.dispatchWorkgroups(fpWorkgroupsFor(INTER, p.v), TOPK);
	pass.setPipeline(p.dn);
	pass.setBindGroup(0, bg.dn);
	pass.dispatchWorkgroups(fpWorkgroupsFor(HIDDEN, p.v));
	pass.end();
	device.queue.submit([enc.finish()]);
	const got = await readF32(device, sh.y, HIDDEN);
	for (const b of [idBuf, gBuf, sh.x, sh.act, sh.y]) b.destroy();

	// Expert e in every bank is seed expert e % 3, so the CPU reference runs on the 3 seed experts.
	const seedIds = Uint32Array.from(ids, (e) => e % SEED_EXPERTS);
	const ref = referenceInklingMoEFfn(deq.w13, deq.w2, x, residual, seedIds, gates, HIDDEN, INTER, GATE_CAP, UP_CAP);
	let maxErr = 0;
	let maxRef = 0;
	let finite = true;
	for (let i = 0; i < HIDDEN; i++) {
		const g = got[i]!;
		if (!Number.isFinite(g)) finite = false;
		maxErr = Math.max(maxErr, Math.abs(g - ref.out[i]!));
		maxRef = Math.max(maxRef, Math.abs(ref.out[i]! - residual[i]!));
	}
	const limit = 1e-4;
	return {
		name: `${format}-${p.v.load}-R${p.v.rowsPerLane}-${p.v.decode ?? "f16bits"}-top-of-allocation`,
		pass: finite && maxErr <= limit && maxRef > 1e-3,
		maxErr,
		limit,
		note: `experts {127,0,64,1,126,2,125,97}; |moe out| max ${maxRef.toExponential(2)}`,
	};
}

const vp = (id: string, load: "vec2" | "vec4", rowsPerLane: 1 | 2 | 4, decode: "f16bits" | "alu"): VariantPair => ({
	id,
	nv: { format: "nvfp4", load, rowsPerLane, reduce: "subgroup", decode },
	mx: { format: "mxfp8", load, rowsPerLane, reduce: "subgroup", decode },
});

const VARIANTS: VariantPair[] = [
	vp("R1/vec4 f16bits (new default)", "vec4", 1, "f16bits"),
	vp("R1/vec4 alu (old default)", "vec4", 1, "alu"),
	vp("R2/vec2 f16bits", "vec2", 2, "f16bits"),
	vp("R2/vec2 alu", "vec2", 2, "alu"),
	vp("R2/vec4 f16bits", "vec4", 2, "f16bits"),
];

const CONFIGS: Config[] = [
	{ id: "nv-2", label: "NVFP4 44 visits, 2 banks reused", visits: "nv", nvBanks: 2, mxBanks: 1, stage: "both" },
	{ id: "nv-5", label: "NVFP4 44 visits, 5 banks", visits: "nv", nvBanks: 5, mxBanks: 1, stage: "both" },
	{ id: "nv-20", label: "NVFP4 44 visits, all 20 layers", visits: "nv", nvBanks: 20, mxBanks: 1, stage: "both" },
	{ id: "mx-4", label: "MXFP8 4 visits, all 4 layers", visits: "mx", nvBanks: 1, mxBanks: 4, stage: "both" },
	{ id: "all-2+1", label: "48 visits, 2+1 banks reused", visits: "all", nvBanks: 2, mxBanks: 1, stage: "both" },
	{ id: "all-full", label: "48 visits, all 24 layers (real)", visits: "all", nvBanks: 20, mxBanks: 4, stage: "both" },
	{ id: "full-gateUp", label: "48 visits, all 24 layers, gate/up only", visits: "all", nvBanks: 20, mxBanks: 4, stage: "gateUp" },
	{ id: "full-down", label: "48 visits, all 24 layers, down only", visits: "all", nvBanks: 20, mxBanks: 4, stage: "down" },
];

export interface RunOptions {
	rounds: number;
	tokensPerBurst: number;
	ballastGB: number;
	variants: "all" | "default";
	onProgress: (msg: string) => void;
}

export async function runResidencyBench(device: GPUDevice, adapterLabel: string, timestamps: boolean, opts: RunOptions): Promise<Report> {
	const gpuErrors: string[] = [];
	device.addEventListener("uncapturederror", (ev: GPUUncapturedErrorEvent) => {
		gpuErrors.push(ev.error.message);
	});
	const align = device.limits.minStorageBufferOffsetAlignment;

	opts.onProgress("Quantizing 3 seed experts per format (real shapes)...");
	await tick();
	const seeds = makeSeeds();
	const banks = await allocateBanks(device, seeds, opts.onProgress);
	opts.onProgress(`Allocating ${opts.ballastGB} GB of untouched ballast (stands in for BF16 dense weights)...`);
	const ballast = await allocateBallast(device, opts.ballastGB);
	const residentGB = (banks.nv.reduce((s, b) => s + b.bytes, 0) + banks.mx.reduce((s, b) => s + b.bytes, 0)) / 1e9;

	const sh: Shared = {
		x: upload(device, randF32(HIDDEN, 41, 1.0), GPUBufferUsage.STORAGE),
		act: device.createBuffer({ size: TOPK * INTER * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }),
		y: device.createBuffer({ size: HIDDEN * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST }),
		routes: makeRoutes(device, align, 777),
		align,
	};

	const variants = opts.variants === "all" ? VARIANTS : VARIANTS.slice(0, 1);
	opts.onProgress("Compiling kernel variants...");
	const pipes = await Promise.all(variants.map(async (vp) => ({ vp, nv: await makePipes(device, vp.nv), mx: await makePipes(device, vp.mx) })));

	// Exactness at the top of the allocation for every variant.
	opts.onProgress("Checking one routed visit per format against an FP64 CPU reference...");
	await tick();
	const deqNv = { w13: dequantizeNVFP4(seeds.nv13), w2: dequantizeNVFP4(seeds.nv2) };
	const deqMx = { w13: dequantizeMXFP8(seeds.mx13), w2: dequantizeMXFP8(seeds.mx2) };
	const checks: CheckRow[] = [];
	for (const p of pipes) {
		checks.push(await checkVisit(device, "nvfp4", p.nv, banks.nv[NV_LAYERS - 1]!, deqNv));
		checks.push(await checkVisit(device, "mxfp8", p.mx, banks.mx[MX_LAYERS - 1]!, deqMx));
	}

	// Plans: every config with the default variant; the real full-residency config with every variant.
	interface Job { cfg: Config; variant: string; plan: TokenPlan; gpu: number[]; wall: number[]; finite: boolean }
	const jobs: Job[] = [];
	for (const cfg of CONFIGS) {
		const list = cfg.id === "all-full" ? pipes : pipes.slice(0, 1);
		for (const p of list) jobs.push({ cfg, variant: p.vp.id, plan: buildPlan(device, cfg, p, banks, sh), gpu: [], wall: [], finite: true });
	}

	const stream = await buildStreamPlan(device, ballast);
	if (stream) {
		jobs.unshift({
			cfg: { id: "stream", label: "Streaming read reference (3 × 512 MiB)", visits: "all", nvBanks: 1, mxBanks: 1, stage: "both" },
			variant: "pure read",
			plan: stream.plan,
			gpu: [],
			wall: [],
			finite: true,
		});
	}

	const bigMvs = await Promise.all((["f16bits", "alu"] as const).map((d) => buildBigMatvecPlan(device, banks.nv, sh.x, d)));
	jobs.splice(
		stream ? 1 : 0,
		0,
		...bigMvs.map((b, i) => ({
			cfg: { id: "big-matvec", label: "NVFP4 matvec, 4 whole w13 banks (4 dispatches)", visits: "nv" as const, nvBanks: 4, mxBanks: 1, stage: "both" as const },
			variant: i === 0 ? "R2/vec4 f16bits" : "R2/vec4 alu",
			plan: b.plan,
			gpu: [] as number[],
			wall: [] as number[],
			finite: true,
		})),
	);

	const splitMv = await buildSplitMatvecPlan(device, banks.nv, sh.x);
	jobs.splice(stream ? 3 : 2, 0, {
		cfg: { id: "split-matvec", label: "Same matvec in 64 visit-sized dispatches (21 MB)", visits: "nv", nvBanks: 4, mxBanks: 1, stage: "both" },
		variant: "R2/vec4 f16bits",
		plan: splitMv.plan,
		gpu: [],
		wall: [],
		finite: true,
	});
	const chains = await Promise.all(
		[
			{ count: 96, wg: 1 },
			{ count: 480, wg: 1 },
			{ count: 96, wg: 1152 },
		].map(async (c) => ({ ...c, ...(await buildChainPlan(device, c.count, c.wg)) })),
	);
	for (const c of chains) {
		jobs.push({
			cfg: { id: `chain-${c.count}x${c.wg}`, label: `${c.count} dependent near-empty dispatches (${c.wg} WG each)`, visits: "all", nvBanks: 1, mxBanks: 1, stage: "both" },
			variant: "dispatch probe",
			plan: c.plan,
			gpu: [],
			wall: [],
			finite: true,
		});
	}

	// Speculative-verify K-token MoE steps through the grouped kernels (same resident banks, real visit order).
	const groupedPipes = createGroupedMoePipelines(device);
	const groupedPlans = [
		{ K: 4, alpha: 1.1, label: "Grouped verify K=4, Zipf 1.1 routing" },
		{ K: 8, alpha: 1.1, label: "Grouped verify K=8, Zipf 1.1 routing" },
		{ K: 8, alpha: 0, label: "Grouped verify K=8, uniform routing" },
	].map((g) => ({ ...g, ...buildGroupedPlan(device, groupedPipes, banks, g.K, g.alpha, 900 + g.K * 10 + Math.round(g.alpha * 10)) }));
	for (const g of groupedPlans) {
		jobs.push({
			cfg: { id: `grouped-k${g.K}-a${g.alpha}`, label: `${g.label} (${g.avgActiveExperts.toFixed(1)} experts, ${g.avgTiles.toFixed(1)} tiles/visit)`, visits: "all", nvBanks: NV_LAYERS, mxBanks: MX_LAYERS, stage: "both" },
			variant: `grouped, ${g.K} tokens/step`,
			plan: g.plan,
			gpu: [],
			wall: [],
			finite: true,
		});
	}

	// DVFS warmup: ~1.5 s of real-config tokens before measuring.
	opts.onProgress("Warming up GPU clocks...");
	const headline = jobs.find((j) => j.cfg.id === "all-full")!;
	const warmEnd = performance.now() + 1500;
	while (performance.now() < warmEnd) await runBurst(device, headline.plan, sh, opts.tokensPerBurst, 0, false);

	const singleTokenLatencyMs: number[] = [];
	for (let r = 0; r < opts.rounds; r++) {
		for (let j = 0; j < jobs.length; j++) {
			const job = jobs[j]!;
			opts.onProgress(`Round ${r + 1}/${opts.rounds}: ${job.cfg.label} [${job.variant}]`);
			const res = await runBurst(device, job.plan, sh, opts.tokensPerBurst, r * opts.tokensPerBurst, timestamps);
			job.gpu.push(...res.gpuMs);
			job.wall.push(res.wallMsPerToken);
			if (r === opts.rounds - 1) {
				const groupedOutput = job.plan.groupedOutput;
				if (groupedOutput) {
					const out = await readF32(device, groupedOutput.buffer, groupedOutput.tokens * HIDDEN);
					job.finite = out.every(Number.isFinite);
					for (let t = 0; t < groupedOutput.tokens; t++) {
						const token = out.subarray(t * HIDDEN, (t + 1) * HIDDEN);
						job.finite &&= token.some((value) => value !== 0);
					}
				} else if (job.cfg.id !== "stream" && !job.cfg.id.endsWith("matvec") && !job.cfg.id.startsWith("chain-")) {
					// gate/up-only tokens never write y, so validate the activations they produce instead.
					const out = job.cfg.stage === "gateUp" ? await readF32(device, sh.act, TOPK * INTER) : await readF32(device, sh.y, HIDDEN);
					job.finite = out.every((v) => Number.isFinite(v)) && out.some((v) => v !== 0);
				}
			}
		}
		// Isolated single-token latency (submit -> done) on the real config, as interactive decode sees it.
		const t0 = performance.now();
		await runBurst(device, headline.plan, sh, 1, r, false);
		singleTokenLatencyMs.push(performance.now() - t0);
	}

	const streamJob = jobs.find((j) => j.cfg.id === "stream");
	const streamP10GBs = streamJob ? streamJob.plan.activeBytes / (quantile(streamJob.gpu, 0.1) * 1e6) : null;
	const rows: ResultRow[] = jobs.map((job) => {
		const med = quantile(job.gpu, 0.5);
		const p10GBs = job.plan.activeBytes / (quantile(job.gpu, 0.1) * 1e6);
		return {
			config: job.cfg.id,
			label: job.cfg.label,
			variant: job.variant,
			stage: job.cfg.stage,
			visits: job.plan.visits,
			touchedGB: job.plan.touchedBytes / 1e9,
			activeMBPerToken: job.plan.activeBytes / 1e6,
			gpuMsMedian: med,
			gpuMsP10: quantile(job.gpu, 0.1),
			gpuMsP90: quantile(job.gpu, 0.9),
			gbPerSec: job.plan.activeBytes / (med * 1e6),
			gbPerSecP10: p10GBs,
			usPerDispatchMedian: (1000 * med) / Math.max(1, job.plan.tokens[0]!.length),
			vsStreamP10: streamP10GBs ? p10GBs / streamP10GBs : null,
			wallMsPerToken: quantile(job.wall, 0.5),
			samples: job.gpu.length,
			finite: job.finite,
		};
	});

	for (const b of [...banks.nv, ...banks.mx]) for (const buf of [b.w13, b.s13, b.w2, b.s2, b.es13, b.es2]) buf?.destroy();
	for (const b of ballast) b.destroy();
	stream?.sink.destroy();
	for (const c of chains) c.buf.destroy();
	for (const g of groupedPlans) for (const b of g.bufs) b.destroy();
	splitMv.y.destroy();
	splitMv.dims.destroy();
	for (const b of bigMvs) {
		b.y.destroy();
		b.dims.destroy();
	}
	for (const b of [sh.x, sh.act, sh.y, sh.routes.ids, sh.routes.gates]) b.destroy();
	for (const p of pipes) for (const b of [p.nv.dGu, p.nv.dDn, p.mx.dGu, p.mx.dDn]) b.destroy();

	return {
		adapter: adapterLabel,
		residentGB,
		ballastGB: opts.ballastGB,
		rounds: opts.rounds,
		tokensPerBurst: opts.tokensPerBurst,
		checks,
		rows,
		singleTokenLatencyMs,
		gpuErrors,
		scopeNote:
			"MoE expert FFN only (gate/up + SiTU + down, top-8 of 128, real 2304/1152 shapes and the real 48-visit schedule). Weights are synthetic: every expert is one of 3 random seed experts, which does not change memory traffic. A grouped step processes all K tokens together. Excludes attention, BF16 dense projections, router, norms and lm_head.",
	};
}

export interface SoakPoint {
	tSec: number;
	gpuMs: number;
	phase: string;
}

/**
 * Sustained-decode soak: run one config continuously and record GPU ms per token over time, with an idle gap,
 * to separate clock/power throttling from kernel cost. Phases: run `runSec`, idle `idleSec`, run `runSec` again.
 */
export async function runSoak(
	device: GPUDevice,
	timestamps: boolean,
	cfgId: string,
	runSec: number,
	idleSec: number,
	ballastGB: number,
	onProgress: (msg: string) => void,
): Promise<{ points: SoakPoint[]; config: string; activeMBPerToken: number }> {
	const align = device.limits.minStorageBufferOffsetAlignment;
	onProgress("Quantizing seed experts...");
	await tick();
	const seeds = makeSeeds();
	const banks = await allocateBanks(device, seeds, onProgress);
	const ballast = await allocateBallast(device, ballastGB);
	const sh: Shared = {
		x: upload(device, randF32(HIDDEN, 41, 1.0), GPUBufferUsage.STORAGE),
		act: device.createBuffer({ size: TOPK * INTER * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }),
		y: device.createBuffer({ size: HIDDEN * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST }),
		routes: makeRoutes(device, align, 777),
		align,
	};
	const vp = VARIANTS[0]!;
	const pair = { nv: await makePipes(device, vp.nv), mx: await makePipes(device, vp.mx) };
	const cfg = CONFIGS.find((c) => c.id === cfgId) ?? CONFIGS[0]!;
	const plan = buildPlan(device, cfg, pair, banks, sh);
	// Let the GPU idle so the soak starts from a rested state.
	onProgress("Resting 5 s before the soak...");
	await new Promise((r) => setTimeout(r, 5000));
	const points: SoakPoint[] = [];
	const t0 = performance.now();
	const runPhase = async (phase: string, sec: number) => {
		const end = performance.now() + sec * 1000;
		let set = 0;
		while (performance.now() < end) {
			const res = await runBurst(device, plan, sh, 4, set, timestamps);
			set += 4;
			const tSec = (performance.now() - t0) / 1000;
			for (const g of res.gpuMs) points.push({ tSec, gpuMs: g, phase });
			onProgress(`Soak ${phase}: t=${tSec.toFixed(1)} s, last ${res.gpuMs[res.gpuMs.length - 1]!.toFixed(2)} ms/token`);
		}
	};
	await runPhase("run-1", runSec);
	onProgress(`Idle ${idleSec} s...`);
	await new Promise((r) => setTimeout(r, idleSec * 1000));
	await runPhase("run-2", runSec);

	for (const b of [...banks.nv, ...banks.mx]) for (const buf of [b.w13, b.s13, b.w2, b.s2, b.es13, b.es2]) buf?.destroy();
	for (const b of ballast) b.destroy();
	for (const b of [sh.x, sh.act, sh.y, sh.routes.ids, sh.routes.gates, pair.nv.dGu, pair.nv.dDn, pair.mx.dGu, pair.mx.dDn]) b.destroy();
	return { points, config: cfg.label, activeMBPerToken: plan.activeBytes / 1e6 };
}

export interface GapRow {
	gapMs: number;
	mode: string;
	gpuMsMedian: number;
	gpuMsP10: number;
	gpuMsP90: number;
	gbPerSec: number;
	samples: number;
}

/**
 * Pacing sweep: the same token run one at a time with an idle gap after each (0..gaps ms), versus 8 tokens queued
 * back to back. Rounds interleave every pacing so slow clock drift cannot favor one of them.
 */
export async function runGapSweep(
	device: GPUDevice,
	timestamps: boolean,
	cfgId: string,
	gaps: number[],
	tokensPerRound: number,
	rounds: number,
	ballastGB: number,
	onProgress: (msg: string) => void,
): Promise<{ rows: GapRow[]; config: string; activeMBPerToken: number }> {
	const align = device.limits.minStorageBufferOffsetAlignment;
	onProgress("Quantizing seed experts...");
	await tick();
	const seeds = makeSeeds();
	const banks = await allocateBanks(device, seeds, onProgress);
	const ballast = await allocateBallast(device, ballastGB);
	const sh: Shared = {
		x: upload(device, randF32(HIDDEN, 41, 1.0), GPUBufferUsage.STORAGE),
		act: device.createBuffer({ size: TOPK * INTER * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }),
		y: device.createBuffer({ size: HIDDEN * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST }),
		routes: makeRoutes(device, align, 777),
		align,
	};
	const vp = VARIANTS[0]!;
	const pair = { nv: await makePipes(device, vp.nv), mx: await makePipes(device, vp.mx) };
	const cfg = CONFIGS.find((c) => c.id === cfgId) ?? CONFIGS[0]!;
	const plan = buildPlan(device, cfg, pair, banks, sh);
	const samples = new Map<string, number[]>();
	const key = (mode: string, gapMs: number) => `${mode}:${gapMs}`;
	let set = 0;
	for (let r = 0; r < rounds; r++) {
		for (const g of gaps) {
			onProgress(`Round ${r + 1}/${rounds}: one token at a time, ${g} ms idle after each`);
			const xs = samples.get(key("paced", g)) ?? [];
			for (let i = 0; i < tokensPerRound; i++) {
				const res = await runBurst(device, plan, sh, 1, set++, timestamps);
				xs.push(res.gpuMs[0]!);
				if (g > 0) await new Promise((res2) => setTimeout(res2, g));
			}
			samples.set(key("paced", g), xs);
		}
		onProgress(`Round ${r + 1}/${rounds}: ${tokensPerRound} tokens queued back to back`);
		const res = await runBurst(device, plan, sh, tokensPerRound, set, timestamps);
		set += tokensPerRound;
		samples.set(key("queued", 0), [...(samples.get(key("queued", 0)) ?? []), ...res.gpuMs]);
	}
	const rows: GapRow[] = [...samples.entries()].map(([k, xs]) => {
		const [mode, g] = k.split(":");
		const med = quantile(xs, 0.5);
		return {
			gapMs: Number(g),
			mode: mode!,
			gpuMsMedian: med,
			gpuMsP10: quantile(xs, 0.1),
			gpuMsP90: quantile(xs, 0.9),
			gbPerSec: plan.activeBytes / (med * 1e6),
			samples: xs.length,
		};
	});
	for (const b of [...banks.nv, ...banks.mx]) for (const buf of [b.w13, b.s13, b.w2, b.s2, b.es13, b.es2]) buf?.destroy();
	for (const b of ballast) b.destroy();
	for (const b of [sh.x, sh.act, sh.y, sh.routes.ids, sh.routes.gates, pair.nv.dGu, pair.nv.dDn, pair.mx.dGu, pair.mx.dDn]) b.destroy();
	return { rows, config: cfg.label, activeMBPerToken: plan.activeBytes / 1e6 };
}

// ------------------------------------------------------------------ Page

function el<K extends keyof HTMLElementTagNameMap>(tag: K, text?: string, css?: string): HTMLElementTagNameMap[K] {
	const e = document.createElement(tag);
	if (text !== undefined) e.textContent = text;
	if (css) e.style.cssText = css;
	return e;
}

function renderReport(report: Report) {
	const root = document.getElementById("app")!;
	root.textContent = "";
	const allPass = report.checks.every((c) => c.pass) && report.gpuErrors.length === 0 && report.rows.every((r) => r.finite);
	const head = el("div", undefined, "display:flex;flex-wrap:wrap;gap:8px;justify-content:space-between;align-items:baseline;border-bottom:1px solid #30363d;padding-bottom:8px;margin-bottom:10px");
	head.append(el("h1", "Inkling 2 Mini MoE decode with every layer's experts resident", "font-size:15px;margin:0"));
	head.append(
		el(
			"span",
			`${allPass ? "PASS" : "FAIL"} ${report.checks.filter((c) => c.pass).length}/${report.checks.length} checks · ${report.gpuErrors.length} GPU errors`,
			`padding:2px 10px;border-radius:10px;font-weight:600;background:${allPass ? "#1f6f3a" : "#8b1d1d"};color:#fff`,
		),
	);
	root.append(head);
	const lat = report.singleTokenLatencyMs;
	root.append(
		el(
			"div",
			`Adapter ${report.adapter} · ${report.residentGB.toFixed(2)} GB experts + ${report.ballastGB} GB ballast resident · ${report.rounds} rounds × ${report.tokensPerBurst} steps, configs interleaved · single-token MoE latency (submit→done) median ${quantile(lat, 0.5).toFixed(2)} ms`,
			"color:#8b949e;font-size:12px;margin-bottom:10px",
		),
	);

	const wrap = el("div", undefined, "overflow-x:auto");
	const table = el("table", undefined, "border-collapse:collapse;font-size:12px;min-width:1040px;width:100%");
	const cols = ["Config", "Kernel", "Visits", "Touched GB", "MB/step", "GPU ms/step median (p10–p90)", "GB/s median", "GB/s p10", "vs stream", "µs/dispatch", "Wall ms/step", "Finite"];
	const tr = el("tr");
	for (const c of cols) tr.append(el("th", c, "text-align:left;padding:4px 8px;color:#8b949e;border-bottom:1px solid #30363d;white-space:nowrap"));
	table.append(tr);
	for (const r of report.rows) {
		const row = el("tr");
		const cells = [
			r.label,
			r.variant,
			String(r.visits),
			r.touchedGB.toFixed(2),
			r.activeMBPerToken.toFixed(0),
			`${r.gpuMsMedian.toFixed(2)} (${r.gpuMsP10.toFixed(2)}–${r.gpuMsP90.toFixed(2)})`,
			r.activeMBPerToken > 0 ? r.gbPerSec.toFixed(0) : "—",
			r.activeMBPerToken > 0 ? r.gbPerSecP10.toFixed(0) : "—",
			r.vsStreamP10 === null || !Number.isFinite(r.vsStreamP10) ? "—" : `${(100 * r.vsStreamP10).toFixed(0)}%`,
			r.usPerDispatchMedian.toFixed(1),
			r.wallMsPerToken.toFixed(2),
			r.finite ? "yes" : "NO",
		];
		cells.forEach((c, i) => row.append(el("td", c, `padding:4px 8px;border-bottom:1px solid #21262d;white-space:nowrap${i === 7 ? ";color:#7ee787;font-weight:600" : ""}`)));
		table.append(row);
	}
	wrap.append(table);
	root.append(wrap);

	root.append(el("h2", "Exactness at the top of the 15.7 GB allocation (FP64 CPU reference)", "font-size:13px;margin:14px 0 6px;color:#79c0ff"));
	for (const c of report.checks) {
		root.append(
			el(
				"div",
				`${c.pass ? "PASS" : "FAIL"} ${c.name}: max|gpu−ref| ${c.maxErr.toExponential(2)} (limit ${c.limit.toExponential(0)}) · ${c.note}`,
				`color:${c.pass ? "#7ee787" : "#ff7b72"};font-size:12px;padding:2px 0`,
			),
		);
	}
	for (const e of report.gpuErrors) root.append(el("div", `GPU error: ${e}`, "color:#ff7b72;font-size:12px"));
	root.append(el("div", report.scopeNote, "margin-top:10px;font-size:11px;color:#8b949e"));
}

async function main() {
	const app = document.getElementById("app")!;
	const params = new URLSearchParams(location.search);
	if (!params.has("fresh")) {
		try {
			const res = await fetch("./api/result");
			if (res.ok) {
				const cached = (await res.json()) as Partial<Report> & { pending?: boolean };
				if (!cached.pending && cached.rows && cached.checks) {
					renderReport(cached as Report);
					return;
				}
			}
		} catch {
			// standalone
		}
	}
	const num = (k: string, d: number, lo: number, hi: number) => {
		const v = Number(params.get(k) ?? d);
		return Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : d;
	};
	const opts: RunOptions = {
		rounds: Math.round(num("rounds", 6, 1, 20)),
		tokensPerBurst: Math.round(num("tokens", 8, 1, 32)),
		ballastGB: num("ballast", 3.8, 0, 8),
		variants: params.get("variants") === "default" ? "default" : "all",
		onProgress: (msg) => {
			app.textContent = msg;
		},
	};

	const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
	if (!adapter) throw new Error("No WebGPU adapter available");
	if (!adapter.features.has("subgroups")) throw new Error("This benchmark needs the subgroups feature");
	const info = (adapter as GPUAdapter & { info?: { vendor?: string; architecture?: string } }).info;
	const adapterLabel = [info?.vendor, info?.architecture].filter(Boolean).join(" / ") || "webgpu";
	const timestamps = adapter.features.has("timestamp-query");
	const features: GPUFeatureName[] = ["subgroups"];
	if (timestamps) features.push("timestamp-query");
	const device = await adapter.requestDevice({
		requiredFeatures: features,
		requiredLimits: {
			maxBufferSize: adapter.limits.maxBufferSize,
			maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
		},
	});
	if (params.get("mode") === "gap") {
		try {
			const gaps = (params.get("gaps") ?? "0,1,4,16,64").split(",").map(Number).filter((g) => Number.isFinite(g) && g >= 0 && g <= 500);
			const res = await runGapSweep(
				device,
				timestamps,
				params.get("config") ?? "nv-2",
				gaps,
				Math.round(num("tokens", 8, 1, 32)),
				Math.round(num("rounds", 5, 1, 20)),
				opts.ballastGB,
				opts.onProgress,
			);
			app.textContent = res.rows.map((r) => `${r.mode} gap=${r.gapMs}ms: ${r.gpuMsMedian.toFixed(2)} ms (${r.gbPerSec.toFixed(0)} GB/s)`).join(" | ");
			await fetch("./api/result", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ gap: res }) });
		} finally {
			device.destroy();
		}
		return;
	}
	if (params.get("mode") === "soak") {
		try {
			const soak = await runSoak(
				device,
				timestamps,
				params.get("config") ?? "all-full",
				num("runSec", 30, 5, 120),
				num("idleSec", 10, 0, 60),
				opts.ballastGB,
				opts.onProgress,
			);
			const byPhase = (ph: string, from: number, to: number) => {
				const xs = soak.points.filter((p) => p.phase === ph);
				const n = xs.length;
				return quantile(xs.slice(Math.floor(n * from), Math.max(Math.floor(n * from) + 1, Math.floor(n * to))).map((p) => p.gpuMs), 0.5);
			};
			app.textContent = `Soak ${soak.config}: run-1 first 10% ${byPhase("run-1", 0, 0.1).toFixed(2)} ms, last 50% ${byPhase("run-1", 0.5, 1).toFixed(2)} ms; after idle first 10% ${byPhase("run-2", 0, 0.1).toFixed(2)} ms, last 50% ${byPhase("run-2", 0.5, 1).toFixed(2)} ms`;
			await fetch("./api/result", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ soak }) });
		} finally {
			device.destroy();
		}
		return;
	}
	let report: Report;
	try {
		report = await runResidencyBench(device, adapterLabel, timestamps, opts);
	} finally {
		device.destroy();
	}
	renderReport(report);
	try {
		await fetch("./api/result", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(report) });
	} catch {
		// standalone
	}
}

if (typeof document !== "undefined") {
	main().catch((err) => {
		const msg = err instanceof Error ? err.stack || err.message : String(err);
		const app = document.getElementById("app");
		if (app) app.textContent = `ERROR: ${msg}`;
		fetch("./api/result", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ error: msg }) }).catch(() => {});
	});
}
