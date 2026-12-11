// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Live Chrome 158 WebGPU + OPFS micro-benchmark harness for R.6 Qwen4-35B-A3B Feasibility:
//   1. Same-page 512 MiB WebGPU streaming-read ceiling (GB/s).
//   2. Gated DeltaNet recurrent step exactness (3-step f32 & f16 state vs FP64 CPU reference).
//   3. Full 30-layer resident Gated DeltaNet sustained benchmark (62.91 MB f32 & 31.46 MB f16 state, O(1) at 1M ctx).
//   4. Real Chrome OPFS random-row Engram lookup benchmark (64 MiB sharded table, 4 KiB-strided distinct OS pages,
//      Worker FileSystemSyncAccessHandle vs Main-Thread File.slice + GPUQueue.writeBuffer upload, 100% integrity check).
//   5. Matched resident-GPU gather vs CPU-hash + SyncAccessHandle + writeBuffer at K=1/4/8 and 8K/55K contexts,
//      including decode-only-baselined arms that share one decode-style command submission with the gather.
//   6. Exact published 33-shard Qwen4-35B-A3B VRAM/bandwidth profiles vs Inkling 2 Mini.

import {
	buildStandardQwen4Profiles,
	chooseQwen4EngramResidency,
	createGdnPipelines,
	createQwen4EngramPipeline,
	engramSlotStamp,
	gdnStepParams,
	qwen4EngramDispatchPlan,
	qwen4EngramParamBuffer,
	QWEN4_CONFIG,
	QWEN4_ENGRAM_MLX_SERVE_COMMIT,
	QWEN4_ENGRAM_ROW_BYTES,
	referenceGatedDeltaNetStep,
	referenceQwen4EngramRowIds,
	type GdnStepConfig,
	type Qwen4BudgetProfile,
	type Qwen4EngramHash,
	type Qwen4EngramResidencyDecision,
	type Qwen4EngramTable,
} from "./qwen4-feasibility.ts";

export interface GdnParityResult {
	name: string;
	passed: boolean;
	maxOutErr: number;
	maxStateErr: number;
	tolerance: number;
	allFiniteNonZero: boolean;
}

export interface GdnBenchResult {
	format: "f32" | "f16";
	layers: number;
	stateBytesMB: number;
	dramReadWriteMB: number;
	p10Ms: number;
	medianMs: number;
	effectiveGBs: number;
	pctOfCeiling: number;
	allFiniteNonZero: boolean;
}

export interface OpfsEngramBenchRow {
	mode: string;
	rowFormat: "q4_g64" | "q8_g64" | "bf16";
	rowBytes: number;
	specK: number;
	lookupsPerStep: number;
	stepsMeasured: number;
	totalLookups: number;
	integrityErrors: number;
	fetchP50Ms: number;
	fetchP95Ms: number;
	fetchP99Ms: number;
	uploadP50Ms: number;
	totalPerTokP50Ms: number;
	totalPerTokP95Ms: number;
	passed: boolean;
}

export interface MatchedEngramBenchRow {
	// Selects the token schedule. The gather workload at a given K is independent of context length.
	contextLength: number;
	opfsCache: "warm";
	specK: 1 | 4 | 8;
	stepsMeasured: number;
	residentBytes: number;
	outputBytes: number;
	order: Array<"resident-first" | "opfs-first">;
	residentMs: number[];
	opfsMs: number[];
	opfsFetchMs: number[];
	opfsUploadMs: number[];
	residentPerTokP50Ms: number;
	opfsPerTokP50Ms: number;
	decodeStateBytes: number;
	fusedOrder: string[];
	decodeOnlyMs: number[];
	fusedResidentMs: number[];
	fusedOpfsMs: number[];
	fusedOpfsFetchMs: number[];
	fusedResidentIncrementalMs: number[];
	fusedOpfsIncrementalMs: number[];
	fusedResidentIncrementalPerTokP50Ms: number;
	fusedOpfsIncrementalPerTokP50Ms: number;
	integrityErrors: number;
	passed: boolean;
}

export interface EngramResidencyControl {
	name: string;
	expected: Qwen4EngramResidencyDecision["arm"];
	actual: Qwen4EngramResidencyDecision["arm"];
	reason: Qwen4EngramResidencyDecision["reason"];
	requiredBytes: number;
	passed: boolean;
}

export interface Qwen4FeasibilityReport {
	ok: boolean;
	timestamp: string;
	adapter: { vendor: string; architecture: string; device: string; description: string };
	features: { timestampQuery: boolean; subgroups: boolean; opfsAvailable: boolean; syncAccessHandle: boolean };
	devicesCreated: number;
	devicesDestroyed: number;
	gpuErrors: string[];
	streamingCeilingGBs: number;
	gdnParity: GdnParityResult[];
	gdnBench: GdnBenchResult[];
	opfsTableMB: number;
	/** Distinct 4 KiB rows touched by the OPFS probe (all reads are warm OS page cache: the table was just written). */
	opfsDistinctRows: number;
	opfsShards: number;
	opfsInitMs: number;
	opfsBench: OpfsEngramBenchRow[];
	engramMatchedBench: MatchedEngramBenchRow[];
	engramResidencyControls: EngramResidencyControl[];
	engramSourceCommit: string;
	adapterLimits: { maxBufferSize: number; maxStorageBufferBindingSize: number; maxComputeWorkgroupsPerDimension: number };
	visibilityState: string;
	powerPreference: string;
	powerSource: "not_observed";
	budgetProfiles: Qwen4BudgetProfile[];
	error?: string;
}

const STREAM_READ_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> Data: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> Out: array<u32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
	let n = arrayLength(&Data);
	let stride = nwg.x * 256u;
	var a0 = vec4<u32>(0u);
	var a1 = vec4<u32>(0u);
	var i = gid.x;
	let step2 = stride * 2u;
	for (; i + stride < n; i += step2) {
		a0 ^= Data[i];
		a1 ^= Data[i + stride];
	}
	if (i < n) { a0 ^= Data[i]; }
	let acc = a0 ^ a1;
	let v = acc.x ^ acc.y ^ acc.z ^ acc.w;
	if (gid.x < arrayLength(&Out)) { Out[gid.x] = v; }
}`;

const DECODE_STATE_BYTES = 64 * 1024 * 1024;
const DECODE_WORKGROUPS = 64;
const DECODE_THREADS = DECODE_WORKGROUPS * 256;

function decodeStepWGSL(withEngram: boolean): string {
	return /* wgsl */ `
@group(0) @binding(0) var<storage, read> Data: array<u32>;
${withEngram ? "@group(0) @binding(1) var<storage, read> Engram: array<u32>;" : ""}
@group(0) @binding(${withEngram ? 2 : 1}) var<storage, read_write> Out: array<u32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let n = arrayLength(&Data);
	let stride = ${DECODE_THREADS}u;
	var acc = 0u;
	for (var i = gid.x; i < n; i += stride) { acc ^= Data[i]; }
	if (gid.x < arrayLength(&Out)) {
		${withEngram ? "if (gid.x < arrayLength(&Engram)) { acc ^= Engram[gid.x]; }" : ""}
		Out[gid.x] = acc;
	}
}`;
}

export function qwen4FusedArmOrder(step: number, configIndex: number): readonly string[] {
	const orders = [
		["decode", "resident", "opfs"],
		["decode", "opfs", "resident"],
		["resident", "decode", "opfs"],
		["opfs", "decode", "resident"],
		["resident", "opfs", "decode"],
		["opfs", "resident", "decode"],
	];
	if (!Number.isInteger(step) || step < 0 || !Number.isInteger(configIndex) || configIndex < 0) {
		throw new RangeError("step and configIndex must be non-negative integers");
	}
	return orders[(step + configIndex) % orders.length]!;
}

function makeRng(seed0: number): () => number {
	let s = seed0 >>> 0;
	return () => {
		s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
		return (s / 4294967296) * 2 - 1;
	};
}

function toArrayBuffer(view: ArrayBufferView): ArrayBuffer {
	const copy = new Uint8Array(view.byteLength);
	copy.set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
	return copy.buffer;
}

function f32ToF16Bits(val: number): number {
	const f = new Float32Array([val]);
	const u = new Uint32Array(f.buffer)[0]!;
	const sign = (u >>> 16) & 0x8000;
	const exp = (u >>> 23) & 0xff;
	const mant = u & 0x7fffff;
	if (exp === 0xff) return sign | 0x7c00 | (mant ? 0x0200 : 0);
	const hExp = exp - 127 + 15;
	if (hExp >= 31) return sign | 0x7c00;
	if (hExp <= 0) {
		if (hExp < -10) return sign;
		const full = mant | 0x800000;
		const shift = 14 - hExp;
		return sign | (full >>> shift);
	}
	return sign | (hExp << 10) | (mant >>> 13);
}

function packF16(src: Float32Array): Uint32Array {
	const out = new Uint32Array(src.length / 2);
	for (let i = 0; i < out.length; i++) {
		out[i] = (f32ToF16Bits(src[i * 2]!) | (f32ToF16Bits(src[i * 2 + 1]!) << 16)) >>> 0;
	}
	return out;
}

function maxAbsDiff(a: Float32Array, b: Float32Array): number {
	let m = 0;
	for (let i = 0; i < a.length; i++) {
		const d = Math.abs(a[i]! - b[i]!);
		if (!Number.isFinite(d)) return Infinity;
		if (d > m) m = d;
	}
	return m;
}

function isAllFiniteNonZero(a: Float32Array): boolean {
	let anyNz = false;
	for (let i = 0; i < a.length; i++) {
		const v = a[i]!;
		if (!Number.isFinite(v)) return false;
		if (v !== 0) anyNz = true;
	}
	return anyNz;
}

function percentile(sorted: number[], p: number): number {
	if (sorted.length === 0) return 0;
	const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor((sorted.length - 1) * p)));
	return sorted[idx]!;
}

async function readBackF32(device: GPUDevice, buf: GPUBuffer): Promise<Float32Array> {
	const stage = device.createBuffer({ size: buf.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(buf, 0, stage, 0, buf.size);
	device.queue.submit([enc.finish()]);
	await stage.mapAsync(GPUMapMode.READ);
	const out = new Float32Array(stage.getMappedRange().slice(0));
	stage.unmap();
	stage.destroy();
	return out;
}

async function readBackBytes(device: GPUDevice, buf: GPUBuffer): Promise<Uint8Array> {
	const stage = device.createBuffer({ size: buf.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(buf, 0, stage, 0, buf.size);
	device.queue.submit([enc.finish()]);
	await stage.mapAsync(GPUMapMode.READ);
	const out = new Uint8Array(stage.getMappedRange().slice(0));
	stage.unmap();
	stage.destroy();
	return out;
}

async function readTimestampsMs(device: GPUDevice, qs: GPUQuerySet, count: number): Promise<number[]> {
	const resolve = device.createBuffer({ size: count * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
	const stage = device.createBuffer({ size: count * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	enc.resolveQuerySet(qs, 0, count, resolve, 0);
	enc.copyBufferToBuffer(resolve, 0, stage, 0, count * 8);
	device.queue.submit([enc.finish()]);
	await stage.mapAsync(GPUMapMode.READ);
	const ns = new BigUint64Array(stage.getMappedRange().slice(0));
	stage.unmap();
	stage.destroy();
	resolve.destroy();
	const out: number[] = [];
	for (let i = 0; i + 1 < count; i += 2) out.push(Number(ns[i + 1]! - ns[i]!) / 1e6);
	return out;
}

function setStatus(text: string): void {
	const el = document.getElementById("status");
	if (el) el.textContent = text;
}

// Inline Web Worker script for real OPFS FileSystemSyncAccessHandle random-row reads
const OPFS_WORKER_SRC = `
const DIR_NAME = "qwen4_r6_engram_probe_tmp";
const PAGE_STRIDE = 4096;
let handles = [];
let matchedHandle = null;
let dirHandle = null;
let numShards = 0;
let slotsPerShard = 0;

function slotStamp(shardIdx, slotIdx) {
	let h = ((Math.imul(shardIdx, 0x9e3779b1) ^ Math.imul(slotIdx, 0x85ebca6b) ^ 0x517cc1b7) >>> 0);
	h = Math.imul(h ^ (h >>> 16), 0x7feb352d) >>> 0;
	return (h ^ (h >>> 15)) >>> 0;
}

async function closeAll() {
	for (const h of handles) {
		try { h.close(); } catch {}
	}
	handles = [];
	if (matchedHandle) {
		try { matchedHandle.close(); } catch {}
		matchedHandle = null;
	}
}

self.onmessage = async (ev) => {
	const msg = ev.data;
	try {
		if (msg.cmd === "init") {
			numShards = msg.numShards;
			const shardBytes = msg.shardBytes;
			slotsPerShard = shardBytes / PAGE_STRIDE;
			const root = await navigator.storage.getDirectory();
			try { await root.removeEntry(DIR_NAME, { recursive: true }); } catch {}
			dirHandle = await root.getDirectoryHandle(DIR_NAME, { create: true });
			const t0 = performance.now();
			const buf = new Uint8Array(shardBytes);
			const dv = new DataView(buf.buffer);
			for (let s = 0; s < numShards; s++) {
				for (let slot = 0; slot < slotsPerShard; slot++) {
					const off = slot * PAGE_STRIDE;
					const stamp = slotStamp(s, slot);
					dv.setUint32(off, stamp, true);
					dv.setUint32(off + 4, (s << 16) | slot, true);
				}
				const fh = await dirHandle.getFileHandle("shard_" + s + ".bin", { create: true });
				if (typeof fh.createSyncAccessHandle !== "function") {
					throw new Error("createSyncAccessHandle unavailable");
				}
				const sh = await fh.createSyncAccessHandle();
				sh.truncate(0);
				sh.write(buf, { at: 0 });
				sh.flush();
				handles.push(sh);
			}
			self.postMessage({ id: msg.id, ok: true, initMs: performance.now() - t0 });
		} else if (msg.cmd === "readBatch") {
			const { rowBytes, shards, slots } = msg;
			const count = shards.length;
			const out = new Uint8Array(count * rowBytes);
			const tmp = new Uint8Array(rowBytes);
			const tmpDv = new DataView(tmp.buffer);
			let integrityErrors = 0;
			const t0 = performance.now();
			for (let i = 0; i < count; i++) {
				const s = shards[i];
				const slot = slots[i];
				const n = handles[s].read(tmp, { at: slot * PAGE_STRIDE });
				if (n !== rowBytes || tmpDv.getUint32(0, true) !== slotStamp(s, slot)) {
					integrityErrors++;
				}
				out.set(tmp, i * rowBytes);
			}
			const fetchMs = performance.now() - t0;
			self.postMessage({ id: msg.id, ok: true, fetchMs, integrityErrors, payload: out.buffer }, [out.buffer]);
		} else if (msg.cmd === "initMatched") {
			const fh = await dirHandle.getFileHandle("matched_bf16.bin", { create: true });
			matchedHandle = await fh.createSyncAccessHandle();
			matchedHandle.truncate(0);
			const bytes = new Uint8Array(msg.payload);
			if (matchedHandle.write(bytes, { at: 0 }) !== bytes.byteLength) throw new Error("short matched OPFS write");
			matchedHandle.flush();
			self.postMessage({ id: msg.id, ok: true });
		} else if (msg.cmd === "readMatched") {
			const { rowIds, rowBytes } = msg;
			const out = new Uint8Array(rowIds.length * rowBytes);
			const tmp = new Uint8Array(rowBytes);
			const t0 = performance.now();
			for (let i = 0; i < rowIds.length; i++) {
				const n = matchedHandle.read(tmp, { at: rowIds[i] * rowBytes });
				if (n !== rowBytes) throw new Error("short matched OPFS read");
				out.set(tmp, i * rowBytes);
			}
			const fetchMs = performance.now() - t0;
			self.postMessage({ id: msg.id, ok: true, fetchMs, payload: out.buffer }, [out.buffer]);
		} else if (msg.cmd === "closeHandles") {
			await closeAll();
			self.postMessage({ id: msg.id, ok: true });
		} else if (msg.cmd === "cleanup") {
			await closeAll();
			const root = await navigator.storage.getDirectory();
			try { await root.removeEntry(DIR_NAME, { recursive: true }); } catch {}
			self.postMessage({ id: msg.id, ok: true });
		}
	} catch (err) {
		self.postMessage({ id: msg.id, ok: false, error: err instanceof Error ? err.message : String(err) });
	}
};
`;

const MATCHED_ROWS_PER_HEAD = 16_384;

const MATCHED_ENGRAM_HASH: Qwen4EngramHash = {
	numHeads: 16,
	headsPerNgram: 8,
	ngramSize: 3,
	eos: 0xffffffff,
	multipliers: [0x6a09e667f3bcc909n, 0x3b67ae8584caa73bn, 0x3c6ef372fe94f82bn],
	vocab: Array(16).fill(MATCHED_ROWS_PER_HEAD),
	offsets: Array.from({ length: 16 }, (_, h) => h * MATCHED_ROWS_PER_HEAD),
};

export function makeQwen4MatchedRequest(
	hash: Qwen4EngramHash,
	contextLength: number,
	specK: 1 | 4 | 8,
	step = 0,
): { prev: Uint32Array; ids: Uint32Array } {
	if (!Number.isSafeInteger(contextLength) || contextLength < hash.ngramSize - 1 + specK) {
		throw new RangeError("contextLength must contain the n-gram history and requested step");
	}
	const token = (position: number) => (Math.imul(position + 1 + step * specK, 2654435761) >>> 0) % 65_521 + 1;
	return {
		prev: Uint32Array.from({ length: hash.ngramSize - 1 }, (_, i) => token(contextLength - specK - hash.ngramSize + 1 + i)),
		ids: Uint32Array.from({ length: specK }, (_, i) => token(contextLength - specK + i)),
	};
}

function makeMatchedEngramTable(): Qwen4EngramTable {
	const rows = MATCHED_ENGRAM_HASH.numHeads * MATCHED_ROWS_PER_HEAD;
	const dim = 128;
	const data = new Uint8Array(rows * dim * 2);
	for (let row = 0; row < rows; row++) {
		for (let i = 0; i < dim; i++) {
			const bits = (row * 97 + i * 13 + 1) % 0x7f00;
			data[(row * dim + i) * 2] = bits & 0xff;
			data[(row * dim + i) * 2 + 1] = bits >>> 8;
		}
	}
	return {
		data,
		rows,
		dim,
		bits: 16,
		groupSize: 64,
		weightCols: 0,
		scaleCols: 0,
		weightOffset: 0,
		scaleOffset: 0,
		biasOffset: 0,
	};
}

type EngramWorkerCaller = <T>(payload: Record<string, unknown>) => Promise<T>;

async function runMatchedEngramSuite(
	device: GPUDevice,
	tracked: GPUBuffer[],
	callWorker: EngramWorkerCaller,
): Promise<{ rows: MatchedEngramBenchRow[]; controls: EngramResidencyControl[] }> {
	const hash = MATCHED_ENGRAM_HASH;
	const table = makeMatchedEngramTable();
	await callWorker({ cmd: "initMatched", payload: toArrayBuffer(table.data) });
	const pipeline = createQwen4EngramPipeline(device);
	const tableBuf = device.createBuffer({
		label: "qwen4_matched_resident_table",
		size: table.data.byteLength,
		usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
	});
	tracked.push(tableBuf);
	device.queue.writeBuffer(tableBuf, 0, toArrayBuffer(table.data));
	const decodeBasePipeline = device.createComputePipeline({
		label: "qwen4_decode_only_research_baseline",
		layout: "auto",
		compute: { module: device.createShaderModule({ code: decodeStepWGSL(false) }), entryPoint: "main" },
	});
	const decodeFusedPipeline = device.createComputePipeline({
		label: "qwen4_decode_with_engram_research",
		layout: "auto",
		compute: { module: device.createShaderModule({ code: decodeStepWGSL(true) }), entryPoint: "main" },
	});
	const decodeStateBuf = device.createBuffer({
		label: "qwen4_decode_style_64mib_state",
		size: DECODE_STATE_BYTES,
		usage: GPUBufferUsage.STORAGE,
	});
	const decodeOutBuf = device.createBuffer({
		label: "qwen4_decode_style_output",
		size: DECODE_THREADS * 4,
		usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
	});
	tracked.push(decodeStateBuf, decodeOutBuf);
	const decodeBaseBindGroup = device.createBindGroup({
		layout: decodeBasePipeline.getBindGroupLayout(0),
		entries: [
			{ binding: 0, resource: { buffer: decodeStateBuf } },
			{ binding: 1, resource: { buffer: decodeOutBuf } },
		],
	});
	const rows: MatchedEngramBenchRow[] = [];
	const configs: Array<{ contextLength: number; specK: 1 | 4 | 8 }> = [];
	for (const contextLength of [8192, 55_296]) {
		for (const specK of [1, 4, 8] as const) configs.push({ contextLength, specK });
	}

	for (let configIndex = 0; configIndex < configs.length; configIndex++) {
		const { contextLength, specK } = configs[configIndex]!;
		let { prev, ids } = makeQwen4MatchedRequest(hash, contextLength, specK);
		const plan = qwen4EngramDispatchPlan(hash, table, 1, specK);
		const rowBytes = table.dim * 2;
		const idsBuf = device.createBuffer({ size: ids.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		const prevBuf = device.createBuffer({ size: prev.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		const paramBuf = device.createBuffer({ size: 96 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		const outBuf = device.createBuffer({ size: plan.outputBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
		const opfsBuf = device.createBuffer({ size: plan.outputBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
		tracked.push(idsBuf, prevBuf, paramBuf, outBuf, opfsBuf);
		device.queue.writeBuffer(paramBuf, 0, qwen4EngramParamBuffer(hash, table, plan));
		const bindGroup = device.createBindGroup({
			layout: pipeline.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: tableBuf } },
				{ binding: 1, resource: { buffer: idsBuf, size: ids.byteLength } },
				{ binding: 2, resource: { buffer: prevBuf, size: prev.byteLength } },
				{ binding: 3, resource: { buffer: paramBuf, size: 96 * 4 } },
				{ binding: 4, resource: { buffer: outBuf, size: plan.outputBytes } },
			],
		});

		const decodeResidentBindGroup = device.createBindGroup({
			layout: decodeFusedPipeline.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: decodeStateBuf } },
				{ binding: 1, resource: { buffer: outBuf, size: plan.outputBytes } },
				{ binding: 2, resource: { buffer: decodeOutBuf } },
			],
		});
		const decodeOpfsBindGroup = device.createBindGroup({
			layout: decodeFusedPipeline.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: decodeStateBuf } },
				{ binding: 1, resource: { buffer: opfsBuf, size: plan.outputBytes } },
				{ binding: 2, resource: { buffer: decodeOutBuf } },
			],
		});

		const encodeGather = (enc: GPUCommandEncoder): void => {
			const pass = enc.beginComputePass();
			pass.setPipeline(pipeline);
			pass.setBindGroup(0, bindGroup);
			pass.dispatchWorkgroups(plan.workgroups);
			pass.end();
		};
		const encodeDecode = (enc: GPUCommandEncoder, fused: boolean, opfs: boolean): void => {
			const pass = enc.beginComputePass();
			pass.setPipeline(fused ? decodeFusedPipeline : decodeBasePipeline);
			pass.setBindGroup(0, fused ? (opfs ? decodeOpfsBindGroup : decodeResidentBindGroup) : decodeBaseBindGroup);
			pass.dispatchWorkgroups(DECODE_WORKGROUPS);
			pass.end();
		};
		const runDecodeOnly = async (): Promise<number> => {
			const t0 = performance.now();
			const enc = device.createCommandEncoder();
			encodeDecode(enc, false, false);
			device.queue.submit([enc.finish()]);
			await device.queue.onSubmittedWorkDone();
			return performance.now() - t0;
		};
		const runResident = async (fused = false): Promise<number> => {
			const t0 = performance.now();
			device.queue.writeBuffer(idsBuf, 0, toArrayBuffer(ids));
			device.queue.writeBuffer(prevBuf, 0, toArrayBuffer(prev));
			const enc = device.createCommandEncoder();
			encodeGather(enc);
			if (fused) encodeDecode(enc, true, false);
			device.queue.submit([enc.finish()]);
			await device.queue.onSubmittedWorkDone();
			return performance.now() - t0;
		};
		const runOpfs = async (): Promise<{ totalMs: number; fetchMs: number; uploadMs: number; payload: Uint8Array }> => {
			const t0 = performance.now();
			const rowIds = referenceQwen4EngramRowIds(hash, prev, ids, 1, specK);
			const res = await callWorker<{ fetchMs: number; payload: ArrayBuffer }>({ cmd: "readMatched", rowIds, rowBytes });
			const tUp0 = performance.now();
			device.queue.writeBuffer(opfsBuf, 0, res.payload);
			await device.queue.onSubmittedWorkDone();
			const uploadMs = performance.now() - tUp0;
			return { totalMs: performance.now() - t0, fetchMs: res.fetchMs, uploadMs, payload: new Uint8Array(res.payload) };
		};
		const runFusedOpfs = async (): Promise<{ totalMs: number; fetchMs: number; payload: Uint8Array }> => {
			const t0 = performance.now();
			const rowIds = referenceQwen4EngramRowIds(hash, prev, ids, 1, specK);
			const res = await callWorker<{ fetchMs: number; payload: ArrayBuffer }>({ cmd: "readMatched", rowIds, rowBytes });
			device.queue.writeBuffer(opfsBuf, 0, res.payload);
			const enc = device.createCommandEncoder();
			encodeDecode(enc, true, true);
			device.queue.submit([enc.finish()]);
			await device.queue.onSubmittedWorkDone();
			return { totalMs: performance.now() - t0, fetchMs: res.fetchMs, payload: new Uint8Array(res.payload) };
		};
		const checkOpfs = (payload: Uint8Array): number => {
			if (payload.byteLength !== plan.outputBytes) return 1;
			const rowIds = referenceQwen4EngramRowIds(hash, prev, ids, 1, specK);
			let errors = 0;
			for (let r = 0; r < rowIds.length; r++) {
				const expected = table.data.subarray(rowIds[r]! * rowBytes, (rowIds[r]! + 1) * rowBytes);
				for (let i = 0; i < rowBytes; i++) {
					if (payload[r * rowBytes + i] !== expected[i]) errors++;
				}
			}
			return errors;
		};

		const residentMs: number[] = [];
		const opfsMs: number[] = [];
		const opfsFetchMs: number[] = [];
		const opfsUploadMs: number[] = [];
		const order: MatchedEngramBenchRow["order"] = [];
		const decodeOnlyMs: number[] = [];
		const fusedResidentMs: number[] = [];
		const fusedOpfsMs: number[] = [];
		const fusedOpfsFetchMs: number[] = [];
		const fusedResidentIncrementalMs: number[] = [];
		const fusedOpfsIncrementalMs: number[] = [];
		const fusedOrder: string[] = [];
		let integrityErrors = 0;
		const warmup = 5;
		const measured = 20;
		for (let step = 0; step < warmup + measured; step++) {
			({ prev, ids } = makeQwen4MatchedRequest(hash, contextLength, specK, step));
			const residentFirst = (step + configIndex) % 2 === 0;
			let resident: number;
			let opfs: Awaited<ReturnType<typeof runOpfs>>;
			if (residentFirst) {
				resident = await runResident();
				opfs = await runOpfs();
			} else {
				opfs = await runOpfs();
				resident = await runResident();
			}
			integrityErrors += checkOpfs(opfs.payload);

			let decodeOnly: number | undefined;
			let fusedResident: number | undefined;
			let fusedOpfs: Awaited<ReturnType<typeof runFusedOpfs>> | undefined;
			const fusedArms = qwen4FusedArmOrder(step, configIndex);
			const runFusedArm: Record<string, () => Promise<void>> = {
				decode: async () => {
					decodeOnly = await runDecodeOnly();
				},
				resident: async () => {
					fusedResident = await runResident(true);
				},
				opfs: async () => {
					fusedOpfs = await runFusedOpfs();
				},
			};
			for (const arm of fusedArms) await runFusedArm[arm]!();
			if (decodeOnly === undefined || fusedResident === undefined || !fusedOpfs) throw new Error("incomplete fused arm");
			integrityErrors += checkOpfs(fusedOpfs.payload);

			if (step >= warmup) {
				residentMs.push(resident);
				opfsMs.push(opfs.totalMs);
				opfsFetchMs.push(opfs.fetchMs);
				opfsUploadMs.push(opfs.uploadMs);
				order.push(residentFirst ? "resident-first" : "opfs-first");
				decodeOnlyMs.push(decodeOnly);
				fusedResidentMs.push(fusedResident);
				fusedOpfsMs.push(fusedOpfs.totalMs);
				fusedOpfsFetchMs.push(fusedOpfs.fetchMs);
				fusedResidentIncrementalMs.push(fusedResident - decodeOnly);
				fusedOpfsIncrementalMs.push(fusedOpfs.totalMs - decodeOnly);
				fusedOrder.push(fusedArms.join(","));
			}
		}

		({ prev, ids } = makeQwen4MatchedRequest(hash, contextLength, specK, warmup + measured));
		await runDecodeOnly();
		const decodeOnlyOutput = await readBackBytes(device, decodeOutBuf);
		await runResident(true);
		const residentOutput = await readBackBytes(device, outBuf);
		const residentDecodeOutput = await readBackBytes(device, decodeOutBuf);
		const finalOpfs = await runFusedOpfs();
		integrityErrors += checkOpfs(finalOpfs.payload);
		const opfsOutput = await readBackBytes(device, opfsBuf);
		const opfsDecodeOutput = await readBackBytes(device, decodeOutBuf);
		if (opfsOutput.length !== finalOpfs.payload.length || opfsOutput.some((v, i) => v !== finalOpfs.payload[i])) integrityErrors++;
		if (residentOutput.length !== opfsOutput.length || residentOutput.some((v, i) => v !== opfsOutput[i])) integrityErrors++;
		if (decodeOnlyOutput.some((v) => v !== 0)) integrityErrors++;
		for (let i = 0; i < residentDecodeOutput.length; i++) {
			const expected = i < residentOutput.length ? residentOutput[i]! : 0;
			if (residentDecodeOutput[i] !== expected || opfsDecodeOutput[i] !== expected) integrityErrors++;
		}
		const sortedResident = [...residentMs].sort((a, b) => a - b);
		const sortedOpfs = [...opfsMs].sort((a, b) => a - b);
		const sortedFusedResidentIncremental = [...fusedResidentIncrementalMs].sort((a, b) => a - b);
		const sortedFusedOpfsIncremental = [...fusedOpfsIncrementalMs].sort((a, b) => a - b);
		rows.push({
			contextLength,
			opfsCache: "warm",
			specK,
			stepsMeasured: measured,
			residentBytes: table.data.byteLength,
			outputBytes: plan.outputBytes,
			order,
			residentMs,
			opfsMs,
			opfsFetchMs,
			opfsUploadMs,
			residentPerTokP50Ms: percentile(sortedResident, 0.5) / specK,
			opfsPerTokP50Ms: percentile(sortedOpfs, 0.5) / specK,
			decodeStateBytes: DECODE_STATE_BYTES,
			fusedOrder,
			decodeOnlyMs,
			fusedResidentMs,
			fusedOpfsMs,
			fusedOpfsFetchMs,
			fusedResidentIncrementalMs,
			fusedOpfsIncrementalMs,
			fusedResidentIncrementalPerTokP50Ms: percentile(sortedFusedResidentIncremental, 0.5) / specK,
			fusedOpfsIncrementalPerTokP50Ms: percentile(sortedFusedOpfsIncremental, 0.5) / specK,
			integrityErrors,
			passed:
				integrityErrors === 0 &&
				residentMs.length === measured &&
				opfsMs.length === measured &&
				decodeOnlyMs.length === measured &&
				fusedResidentMs.length === measured &&
				fusedOpfsMs.length === measured &&
				fusedOrder.length === measured,
		});
	}

	const decodeFixtureBytes = DECODE_STATE_BYTES + DECODE_THREADS * 4;
	const baseFit = {
		mode: "auto" as const,
		bits: 16,
		modelBytes: decodeFixtureBytes,
		tableBytes: table.data.byteLength,
		kvBytes: 512,
		headroomBytes: 256,
		ramBytes: decodeFixtureBytes + 2 * table.data.byteLength,
		workingSetBytes: decodeFixtureBytes + 2 * table.data.byteLength,
		maxBufferSize: table.data.byteLength,
		maxStorageBufferBindingSize: table.data.byteLength,
	};
	const fit = chooseQwen4EngramResidency(baseFit);
	const decline = chooseQwen4EngramResidency({ ...baseFit, workingSetBytes: fit.requiredBytes - 1 });
	const controls = [
		{ name: "matched_fit", expected: "resident" as const, actual: fit.arm, reason: fit.reason, requiredBytes: fit.requiredBytes, passed: fit.arm === "resident" },
		{ name: "explicit_memory_decline", expected: "opfs" as const, actual: decline.arm, reason: decline.reason, requiredBytes: decline.requiredBytes, passed: decline.arm === "opfs" && decline.reason === "low_memory" },
	];
	return { rows, controls };
}

async function runOpfsEngramSuite(
	device: GPUDevice,
	tracked: GPUBuffer[],
): Promise<{
	opfsAvailable: boolean;
	syncAccessHandle: boolean;
	tableMB: number;
	/** Distinct (shard, 4 KiB page) rows read across the whole probe. */
	distinctRows: number;
	shards: number;
	initMs: number;
	rows: OpfsEngramBenchRow[];
	matchedRows: MatchedEngramBenchRow[];
	residencyControls: EngramResidencyControl[];
}> {
	const opfsAvailable = typeof navigator.storage?.getDirectory === "function";
	if (!opfsAvailable) {
		return { opfsAvailable: false, syncAccessHandle: false, tableMB: 0, distinctRows: 0, shards: 0, initMs: 0, rows: [], matchedRows: [], residencyControls: [] };
	}

	const NUM_SHARDS = 16;
	const SHARD_BYTES = 4 * 1024 * 1024; // 64 MiB total, 16,384 distinct 4 KiB OS pages
	const SLOTS_PER_SHARD = SHARD_BYTES / 4096;
	const tableMB = (NUM_SHARDS * SHARD_BYTES) / (1024 * 1024);
	const distinctRows = new Set<number>();

	const workerBlob = new Blob([OPFS_WORKER_SRC], { type: "application/javascript" });
	const workerUrl = URL.createObjectURL(workerBlob);
	const worker = new Worker(workerUrl);
	let reqId = 1;
	const callWorker = <T>(payload: Record<string, unknown>): Promise<T> =>
		new Promise((resolve, reject) => {
			const id = reqId++;
			const onMsg = (ev: MessageEvent) => {
				if (ev.data?.id !== id) return;
				worker.removeEventListener("message", onMsg);
				if (ev.data.ok) resolve(ev.data as T);
				else reject(new Error(String(ev.data.error ?? "worker error")));
			};
			worker.addEventListener("message", onMsg);
			worker.postMessage({ ...payload, id });
		});

	const rows: OpfsEngramBenchRow[] = [];
	let matchedRows: MatchedEngramBenchRow[] = [];
	let residencyControls: EngramResidencyControl[] = [];
	const uploadBuf = device.createBuffer({
		label: "engram_gpu_staging",
		size: 128 * 256,
		usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
	});
	tracked.push(uploadBuf);

	let syncAccessHandle = false;
	let initMs = 0;
	try {
		const initRes = await callWorker<{ initMs: number }>({ cmd: "init", numShards: NUM_SHARDS, shardBytes: SHARD_BYTES });
		syncAccessHandle = true;
		initMs = initRes.initMs;

		const configs: Array<{
			rowFormat: "q4_g64" | "q8_g64" | "bf16";
			rowBytes: number;
			specK: number;
			steps: number;
		}> = [
			{ rowFormat: "q4_g64", rowBytes: QWEN4_ENGRAM_ROW_BYTES.q4_g64, specK: 1, steps: 80 },
			{ rowFormat: "q8_g64", rowBytes: QWEN4_ENGRAM_ROW_BYTES.q8_g64, specK: 1, steps: 80 },
			{ rowFormat: "bf16", rowBytes: QWEN4_ENGRAM_ROW_BYTES.bf16, specK: 1, steps: 80 },
			{ rowFormat: "q4_g64", rowBytes: QWEN4_ENGRAM_ROW_BYTES.q4_g64, specK: 4, steps: 40 },
			{ rowFormat: "q4_g64", rowBytes: QWEN4_ENGRAM_ROW_BYTES.q4_g64, specK: 8, steps: 40 },
		];

		// Deterministic pseudo-random page-strided schedule
		// mulberry32: a full-period LCG's low bits cycle quickly, and taking two outputs per lookup locked
		// shard and slot together (only 512 distinct rows in 8 shards were ever read).
		let rngS = 0x91827364;
		const nextU32 = () => {
			rngS = (rngS + 0x6d2b79f5) >>> 0;
			let t = Math.imul(rngS ^ (rngS >>> 15), 1 | rngS);
			t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
			return (t ^ (t >>> 14)) >>> 0;
		};

		for (const cfg of configs) {
			const lookups = QWEN4_CONFIG.engramLookupsPerToken * cfg.specK;
			const fetchSamples: number[] = [];
			const uploadSamples: number[] = [];
			const totalPerTokSamples: number[] = [];
			let integrityErrors = 0;

			for (let step = 0; step < cfg.steps + 5; step++) {
				const shards = new Uint16Array(lookups);
				const slots = new Uint16Array(lookups);
				for (let i = 0; i < lookups; i++) {
					shards[i] = nextU32() % NUM_SHARDS;
					slots[i] = nextU32() % SLOTS_PER_SHARD;
					distinctRows.add(shards[i]! * SLOTS_PER_SHARD + slots[i]!);
				}
				const tWall0 = performance.now();
				const res = await callWorker<{ fetchMs: number; integrityErrors: number; payload: ArrayBuffer }>({
					cmd: "readBatch",
					rowBytes: cfg.rowBytes,
					shards,
					slots,
				});
				const tUp0 = performance.now();
				device.queue.writeBuffer(uploadBuf, 0, res.payload);
				const uploadMs = performance.now() - tUp0;
				const totalWallMs = performance.now() - tWall0;
				integrityErrors += res.integrityErrors;
				if (step >= 5) {
					fetchSamples.push(res.fetchMs);
					uploadSamples.push(uploadMs);
					totalPerTokSamples.push(totalWallMs / cfg.specK);
				}
			}
			fetchSamples.sort((a, b) => a - b);
			uploadSamples.sort((a, b) => a - b);
			totalPerTokSamples.sort((a, b) => a - b);
			rows.push({
				mode: "Worker SyncAccessHandle",
				rowFormat: cfg.rowFormat,
				rowBytes: cfg.rowBytes,
				specK: cfg.specK,
				lookupsPerStep: lookups,
				stepsMeasured: cfg.steps,
				totalLookups: lookups * (cfg.steps + 5),
				integrityErrors,
				fetchP50Ms: percentile(fetchSamples, 0.5),
				fetchP95Ms: percentile(fetchSamples, 0.95),
				fetchP99Ms: percentile(fetchSamples, 0.99),
				uploadP50Ms: percentile(uploadSamples, 0.5),
				totalPerTokP50Ms: percentile(totalPerTokSamples, 0.5),
				totalPerTokP95Ms: percentile(totalPerTokSamples, 0.95),
				passed: integrityErrors === 0 && fetchSamples.length === cfg.steps,
			});
		}

		// Close SyncAccessHandles before opening main-thread File.slice() handles on the same OPFS files
		await callWorker({ cmd: "closeHandles" });

		// Compare main-thread concurrent File.slice().arrayBuffer() on Q4_G64 b=1 (16 lookups/tok)
		const root = await navigator.storage.getDirectory();
		const dir = await root.getDirectoryHandle("qwen4_r6_engram_probe_tmp");
		const files: File[] = [];
		for (let s = 0; s < NUM_SHARDS; s++) {
			const fh = await dir.getFileHandle(`shard_${s}.bin`);
			files.push(await fh.getFile());
		}

		{
			const lookups = QWEN4_CONFIG.engramLookupsPerToken;
			const rowBytes = QWEN4_ENGRAM_ROW_BYTES.q4_g64;
			const steps = 40;
			const fetchSamples: number[] = [];
			const uploadSamples: number[] = [];
			const totalSamples: number[] = [];
			let integrityErrors = 0;
			const packed = new Uint8Array(lookups * rowBytes);
			for (let step = 0; step < steps + 4; step++) {
				const shards = new Uint16Array(lookups);
				const slots = new Uint16Array(lookups);
				for (let i = 0; i < lookups; i++) {
					shards[i] = nextU32() % NUM_SHARDS;
					slots[i] = nextU32() % SLOTS_PER_SHARD;
				}
				const t0 = performance.now();
				const bufs = await Promise.all(
					Array.from({ length: lookups }, (_, i) => {
						const off = slots[i]! * 4096;
						return files[shards[i]!]!.slice(off, off + rowBytes).arrayBuffer();
					}),
				);
				const fetchMs = performance.now() - t0;
				for (let i = 0; i < lookups; i++) {
					const ab = bufs[i]!;
					const dv = new DataView(ab);
					if (ab.byteLength !== rowBytes || dv.getUint32(0, true) !== engramSlotStamp(shards[i]!, slots[i]!)) {
						integrityErrors++;
					}
					packed.set(new Uint8Array(ab), i * rowBytes);
				}
				const tUp0 = performance.now();
				device.queue.writeBuffer(uploadBuf, 0, toArrayBuffer(packed));
				const uploadMs = performance.now() - tUp0;
				if (step >= 4) {
					fetchSamples.push(fetchMs);
					uploadSamples.push(uploadMs);
					totalSamples.push(fetchMs + uploadMs);
				}
			}
			fetchSamples.sort((a, b) => a - b);
			uploadSamples.sort((a, b) => a - b);
			totalSamples.sort((a, b) => a - b);
			rows.push({
				mode: "Main-Thread File.slice (16x parallel)",
				rowFormat: "q4_g64",
				rowBytes,
				specK: 1,
				lookupsPerStep: lookups,
				stepsMeasured: steps,
				totalLookups: lookups * (steps + 4),
				integrityErrors,
				fetchP50Ms: percentile(fetchSamples, 0.5),
				fetchP95Ms: percentile(fetchSamples, 0.95),
				fetchP99Ms: percentile(fetchSamples, 0.99),
				uploadP50Ms: percentile(uploadSamples, 0.5),
				totalPerTokP50Ms: percentile(totalSamples, 0.5),
				totalPerTokP95Ms: percentile(totalSamples, 0.95),
				passed: integrityErrors === 0 && fetchSamples.length === steps,
			});
		}

		const matched = await runMatchedEngramSuite(device, tracked, callWorker);
		matchedRows = matched.rows;
		residencyControls = matched.controls;
	} finally {
		try {
			await callWorker({ cmd: "cleanup" });
		} catch {
			// best-effort cleanup
		}
		worker.terminate();
		URL.revokeObjectURL(workerUrl);
	}

	return { opfsAvailable, syncAccessHandle, tableMB, distinctRows: distinctRows.size, shards: NUM_SHARDS, initMs, rows, matchedRows, residencyControls };
}

async function runFeasibilityProbe(): Promise<Qwen4FeasibilityReport> {
	const gpuErrors: string[] = [];
	let devicesCreated = 0;
	let devicesDestroyed = 0;
	let device: GPUDevice | null = null;
	const tracked: GPUBuffer[] = [];
	const budgetProfiles = buildStandardQwen4Profiles(32768);

	try {
		if (!navigator.gpu) throw new Error("navigator.gpu unavailable");
		const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
		if (!adapter) throw new Error("No WebGPU adapter");

		const info = adapter.info;
		const hasSubgroups = adapter.features.has("subgroups");
		const hasTimestamp = adapter.features.has("timestamp-query");
		const reqFeatures: GPUFeatureName[] = [];
		if (hasTimestamp) reqFeatures.push("timestamp-query");

		device = await adapter.requestDevice({
			requiredFeatures: reqFeatures,
			requiredLimits: {
				maxBufferSize: Math.min(adapter.limits.maxBufferSize, 1024 * 1024 * 1024),
				maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 1024 * 1024 * 1024),
			},
		});
		devicesCreated = 1;
		device.addEventListener("uncapturederror", (ev) => gpuErrors.push(ev.error.message));

		const gdnPipes = createGdnPipelines(device);
		const streamPipe = device.createComputePipeline({
			label: "stream_read_ceiling",
			layout: "auto",
			compute: { module: device.createShaderModule({ code: STREAM_READ_WGSL }), entryPoint: "main" },
		});

		// 1. Same-page 512 MiB streaming-read ceiling
		setStatus("Measuring same-page 512 MiB WebGPU streaming ceiling...");
		let streamingCeilingGBs = 0;
		{
			const streamBytes = 512 * 1024 * 1024;
			const sBuf = device.createBuffer({ size: streamBytes, usage: GPUBufferUsage.STORAGE });
			const sOut = device.createBuffer({ size: 4096 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			const sBg = device.createBindGroup({
				layout: streamPipe.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: sBuf } },
					{ binding: 1, resource: { buffer: sOut } },
				],
			});
			const qs = hasTimestamp ? device.createQuerySet({ type: "timestamp", count: 2 }) : null;
			const times: number[] = [];
			for (let it = 0; it < 8; it++) {
				const t0 = performance.now();
				const enc = device.createCommandEncoder();
				const pass = enc.beginComputePass(
					qs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {},
				);
				pass.setPipeline(streamPipe);
				pass.setBindGroup(0, sBg);
				pass.dispatchWorkgroups(2048);
				pass.end();
				device.queue.submit([enc.finish()]);
				const ms = qs ? (await readTimestampsMs(device, qs, 2))[0]! : (await device.queue.onSubmittedWorkDone(), performance.now() - t0);
				if (it >= 2) times.push(ms);
			}
			qs?.destroy();
			times.sort((a, b) => a - b);
			const p10 = percentile(times, 0.1);
			streamingCeilingGBs = p10 > 0 ? streamBytes / 1e9 / (p10 / 1e3) : 0;
			sBuf.destroy();
			sOut.destroy();
		}

		// 2. Gated DeltaNet 3-step exactness parity (full Qwen4 head geometry: 16 QK heads, 32 V heads, d=128)
		setStatus("Verifying Gated DeltaNet WGSL 3-step recurrence parity (f32 & packed-f16 state)...");
		const gdnCfg: GdnStepConfig = {
			numKeyHeads: QWEN4_CONFIG.gdnNumKeyHeads,
			numValueHeads: QWEN4_CONFIG.gdnNumValueHeads,
			headDim: QWEN4_CONFIG.gdnKeyHeadDim,
			eps: 1e-6,
		};
		const gdnParity: GdnParityResult[] = [];
		{
			const rng = makeRng(0x20260435);
			const stateElems = gdnCfg.numValueHeads * gdnCfg.headDim * gdnCfg.headDim;
			const initState = new Float32Array(stateElems);
			for (let i = 0; i < stateElems; i++) initState[i] = rng() * 0.15;

			const steps = 3;
			const qsArr: Float32Array[] = [];
			const ksArr: Float32Array[] = [];
			const vsArr: Float32Array[] = [];
			const gsArr: Float32Array[] = [];
			const cpuState = initState.slice();
			let cpuOut: Float32Array = new Float32Array(gdnCfg.numValueHeads * gdnCfg.headDim);

			for (let s = 0; s < steps; s++) {
				const q = new Float32Array(gdnCfg.numKeyHeads * gdnCfg.headDim);
				const k = new Float32Array(gdnCfg.numKeyHeads * gdnCfg.headDim);
				const v = new Float32Array(gdnCfg.numValueHeads * gdnCfg.headDim);
				const g = new Float32Array(gdnCfg.numValueHeads * 4);
				for (let i = 0; i < q.length; i++) {
					q[i] = rng();
					k[i] = rng();
				}
				for (let i = 0; i < v.length; i++) v[i] = rng() * 0.8;
				for (let vh = 0; vh < gdnCfg.numValueHeads; vh++) {
					g[vh * 4] = rng() * 0.5; // a
					g[vh * 4 + 1] = rng() * 1.2; // b
					g[vh * 4 + 2] = -1.5 + rng() * 0.5; // A_log
					g[vh * 4 + 3] = -0.3 + rng() * 0.4; // dt_bias
				}
				qsArr.push(q);
				ksArr.push(k);
				vsArr.push(v);
				gsArr.push(g);
				cpuOut = referenceGatedDeltaNetStep(gdnCfg, q, k, v, g, cpuState);
			}

			const pBuf = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
			device.queue.writeBuffer(pBuf, 0, gdnStepParams(gdnCfg, 0));
			const qBuf = device.createBuffer({ size: qsArr[0]!.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const kBuf = device.createBuffer({ size: ksArr[0]!.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const vBuf = device.createBuffer({ size: vsArr[0]!.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const gBuf = device.createBuffer({ size: gsArr[0]!.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const outF32 = device.createBuffer({ size: cpuOut.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			const outF16 = device.createBuffer({ size: cpuOut.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			const stF32 = device.createBuffer({
				size: initState.byteLength,
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
			});
			const stF16 = device.createBuffer({
				size: initState.byteLength / 2,
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
			});
			tracked.push(pBuf, qBuf, kBuf, vBuf, gBuf, outF32, outF16, stF32, stF16);
			device.queue.writeBuffer(stF32, 0, toArrayBuffer(initState));
			device.queue.writeBuffer(stF16, 0, toArrayBuffer(packF16(initState)));

			const bgF32 = device.createBindGroup({
				layout: gdnPipes.f32.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: pBuf } },
					{ binding: 1, resource: { buffer: qBuf } },
					{ binding: 2, resource: { buffer: kBuf } },
					{ binding: 3, resource: { buffer: vBuf } },
					{ binding: 4, resource: { buffer: gBuf } },
					{ binding: 5, resource: { buffer: stF32 } },
					{ binding: 6, resource: { buffer: outF32 } },
				],
			});
			const bgF16 = device.createBindGroup({
				layout: gdnPipes.f16.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: pBuf } },
					{ binding: 1, resource: { buffer: qBuf } },
					{ binding: 2, resource: { buffer: kBuf } },
					{ binding: 3, resource: { buffer: vBuf } },
					{ binding: 4, resource: { buffer: gBuf } },
					{ binding: 5, resource: { buffer: stF16 } },
					{ binding: 6, resource: { buffer: outF16 } },
				],
			});

			for (let s = 0; s < steps; s++) {
				device.queue.writeBuffer(qBuf, 0, toArrayBuffer(qsArr[s]!));
				device.queue.writeBuffer(kBuf, 0, toArrayBuffer(ksArr[s]!));
				device.queue.writeBuffer(vBuf, 0, toArrayBuffer(vsArr[s]!));
				device.queue.writeBuffer(gBuf, 0, toArrayBuffer(gsArr[s]!));
				const enc = device.createCommandEncoder();
				const pass = enc.beginComputePass();
				pass.setPipeline(gdnPipes.f32);
				pass.setBindGroup(0, bgF32);
				pass.dispatchWorkgroups(gdnCfg.numValueHeads);
				pass.setPipeline(gdnPipes.f16);
				pass.setBindGroup(0, bgF16);
				pass.dispatchWorkgroups(gdnCfg.numValueHeads);
				pass.end();
				device.queue.submit([enc.finish()]);
			}

			const gpuOutF32 = await readBackF32(device, outF32);
			const gpuStF32 = await readBackF32(device, stF32);
			const gpuOutF16 = await readBackF32(device, outF16);

			const errOutF32 = maxAbsDiff(gpuOutF32, cpuOut);
			const errStF32 = maxAbsDiff(gpuStF32, cpuState);
			const errOutF16 = maxAbsDiff(gpuOutF16, cpuOut);

			gdnParity.push({
				name: "gdn_f32_3step_vs_fp64_cpu",
				passed: errOutF32 <= 1e-5 && errStF32 <= 1e-5 && isAllFiniteNonZero(gpuOutF32),
				maxOutErr: errOutF32,
				maxStateErr: errStF32,
				tolerance: 1e-5,
				allFiniteNonZero: isAllFiniteNonZero(gpuOutF32),
			});
			gdnParity.push({
				name: "gdn_f16_3step_vs_fp64_cpu",
				passed: errOutF16 <= 5e-3 && isAllFiniteNonZero(gpuOutF16),
				maxOutErr: errOutF16,
				maxStateErr: -1, // f16 state is not read back or compared; -1 renders as "—"
				tolerance: 5e-3,
				allFiniteNonZero: isAllFiniteNonZero(gpuOutF16),
			});
		}

		// 3. Full 30-Layer Resident Gated DeltaNet Sustained Benchmark (62.91 MB f32 & 31.46 MB f16 state)
		setStatus("Benchmarking all 30 resident Gated DeltaNet layers (62.9 MB f32 & 31.5 MB f16 state)...");
		const gdnBench: GdnBenchResult[] = [];
		{
			const L = QWEN4_CONFIG.numLinearLayers; // 30
			const perLayerElemsF32 = gdnCfg.numValueHeads * gdnCfg.headDim * gdnCfg.headDim; // 524,288 floats = 2.097 MB
			const perLayerWordsF16 = perLayerElemsF32 / 2; // 262,144 u32 = 1.049 MB
			const stateF32All = device.createBuffer({
				label: "gdn_30L_state_f32",
				size: L * perLayerElemsF32 * 4,
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
			});
			const stateF16All = device.createBuffer({
				label: "gdn_30L_state_f16",
				size: L * perLayerWordsF16 * 4,
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
			});
			const rng = makeRng(0x55aa33cc);
			const qIn = new Float32Array(gdnCfg.numKeyHeads * gdnCfg.headDim);
			const kIn = new Float32Array(gdnCfg.numKeyHeads * gdnCfg.headDim);
			const vIn = new Float32Array(gdnCfg.numValueHeads * gdnCfg.headDim);
			const gIn = new Float32Array(gdnCfg.numValueHeads * 4);
			for (let i = 0; i < qIn.length; i++) {
				qIn[i] = rng();
				kIn[i] = rng();
			}
			for (let i = 0; i < vIn.length; i++) vIn[i] = rng() * 0.5;
			for (let vh = 0; vh < gdnCfg.numValueHeads; vh++) {
				gIn[vh * 4] = 0.1;
				gIn[vh * 4 + 1] = 0.2;
				gIn[vh * 4 + 2] = -1.2;
				gIn[vh * 4 + 3] = -0.2;
			}
			const qBuf = device.createBuffer({ size: qIn.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const kBuf = device.createBuffer({ size: kIn.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const vBuf = device.createBuffer({ size: vIn.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const gBuf = device.createBuffer({ size: gIn.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const outF32 = device.createBuffer({ size: vIn.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			const outF16 = device.createBuffer({ size: vIn.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			tracked.push(stateF32All, stateF16All, qBuf, kBuf, vBuf, gBuf, outF32, outF16);
			device.queue.writeBuffer(qBuf, 0, toArrayBuffer(qIn));
			device.queue.writeBuffer(kBuf, 0, toArrayBuffer(kIn));
			device.queue.writeBuffer(vBuf, 0, toArrayBuffer(vIn));
			device.queue.writeBuffer(gBuf, 0, toArrayBuffer(gIn));

			const bgsF32: GPUBindGroup[] = [];
			const bgsF16: GPUBindGroup[] = [];
			for (let l = 0; l < L; l++) {
				const p32 = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
				const p16 = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
				tracked.push(p32, p16);
				device.queue.writeBuffer(p32, 0, gdnStepParams(gdnCfg, l * perLayerElemsF32));
				device.queue.writeBuffer(p16, 0, gdnStepParams(gdnCfg, l * perLayerWordsF16));
				bgsF32.push(
					device.createBindGroup({
						layout: gdnPipes.f32.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: p32 } },
							{ binding: 1, resource: { buffer: qBuf } },
							{ binding: 2, resource: { buffer: kBuf } },
							{ binding: 3, resource: { buffer: vBuf } },
							{ binding: 4, resource: { buffer: gBuf } },
							{ binding: 5, resource: { buffer: stateF32All } },
							{ binding: 6, resource: { buffer: outF32 } },
						],
					}),
				);
				bgsF16.push(
					device.createBindGroup({
						layout: gdnPipes.f16.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: p16 } },
							{ binding: 1, resource: { buffer: qBuf } },
							{ binding: 2, resource: { buffer: kBuf } },
							{ binding: 3, resource: { buffer: vBuf } },
							{ binding: 4, resource: { buffer: gBuf } },
							{ binding: 5, resource: { buffer: stateF16All } },
							{ binding: 6, resource: { buffer: outF16 } },
						],
					}),
				);
			}

			const f32Times: number[] = [];
			const f16Times: number[] = [];
			const qs = hasTimestamp ? device.createQuerySet({ type: "timestamp", count: 4 }) : null;
			for (let round = 0; round < 14; round++) {
				const t0 = performance.now();
				const enc = device.createCommandEncoder();
				const p1 = enc.beginComputePass(
					qs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {},
				);
				p1.setPipeline(gdnPipes.f32);
				for (let l = 0; l < L; l++) {
					p1.setBindGroup(0, bgsF32[l]!);
					p1.dispatchWorkgroups(gdnCfg.numValueHeads);
				}
				p1.end();
				const p2 = enc.beginComputePass(
					qs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 2, endOfPassWriteIndex: 3 } } : {},
				);
				p2.setPipeline(gdnPipes.f16);
				for (let l = 0; l < L; l++) {
					p2.setBindGroup(0, bgsF16[l]!);
					p2.dispatchWorkgroups(gdnCfg.numValueHeads);
				}
				p2.end();
				device.queue.submit([enc.finish()]);
				if (qs) {
					const [m32, m16] = await readTimestampsMs(device, qs, 4);
					if (round >= 4) {
						f32Times.push(m32!);
						f16Times.push(m16!);
					}
				} else {
					await device.queue.onSubmittedWorkDone();
					const half = (performance.now() - t0) / 2;
					if (round >= 4) {
						f32Times.push(half);
						f16Times.push(half);
					}
				}
			}
			qs?.destroy();

			const fin32 = isAllFiniteNonZero(await readBackF32(device, outF32));
			const fin16 = isAllFiniteNonZero(await readBackF32(device, outF16));
			f32Times.sort((a, b) => a - b);
			f16Times.sort((a, b) => a - b);

			const pushGdn = (format: "f32" | "f16", stateBytes: number, times: number[], allFiniteNonZero: boolean) => {
				const p10 = percentile(times, 0.1);
				const med = percentile(times, 0.5);
				const rwBytes = stateBytes * 2; // read + write state per token
				const effGBs = p10 > 0 ? rwBytes / 1e9 / (p10 / 1e3) : 0;
				gdnBench.push({
					format,
					layers: L,
					stateBytesMB: stateBytes / 1e6,
					dramReadWriteMB: rwBytes / 1e6,
					p10Ms: p10,
					medianMs: med,
					effectiveGBs: effGBs,
					pctOfCeiling: streamingCeilingGBs > 0 ? (100 * effGBs) / streamingCeilingGBs : 0,
					allFiniteNonZero,
				});
			};
			pushGdn("f32", stateF32All.size, f32Times, fin32);
			pushGdn("f16", stateF16All.size, f16Times, fin16);
		}

		// 4. Real Chrome OPFS Random-Row Engram Lookup Benchmark (64 MiB sharded table, 4 KiB page-strided)
		setStatus("Benchmarking real Chrome OPFS random-row Engram fetches (SyncAccessHandle & File.slice)...");
		const opfsRes = await runOpfsEngramSuite(device, tracked);

		for (const b of tracked) {
			try {
				b.destroy();
			} catch {
				// already destroyed
			}
		}
		device.destroy();
		devicesDestroyed = 1;
		device = null;

		const ok =
			gdnParity.every((c) => c.passed) &&
			gdnBench.every((b) => b.allFiniteNonZero && b.p10Ms > 0) &&
			opfsRes.opfsAvailable &&
			opfsRes.rows.length > 0 &&
			opfsRes.rows.every((r) => r.passed) &&
			opfsRes.matchedRows.length === 6 &&
			opfsRes.matchedRows.every((r) => r.passed) &&
			opfsRes.residencyControls.every((r) => r.passed) &&
			gpuErrors.length === 0;

		return {
			ok,
			timestamp: new Date().toISOString(),
			adapter: {
				vendor: info.vendor || "unknown",
				architecture: info.architecture || "unknown",
				device: info.device || "unknown",
				description: info.description || "unknown",
			},
			features: {
				timestampQuery: hasTimestamp,
				subgroups: hasSubgroups,
				opfsAvailable: opfsRes.opfsAvailable,
				syncAccessHandle: opfsRes.syncAccessHandle,
			},
			devicesCreated,
			devicesDestroyed,
			gpuErrors,
			streamingCeilingGBs,
			gdnParity,
			gdnBench,
			opfsTableMB: opfsRes.tableMB,
			opfsDistinctRows: opfsRes.distinctRows,
			opfsShards: opfsRes.shards,
			opfsInitMs: opfsRes.initMs,
			opfsBench: opfsRes.rows,
			engramMatchedBench: opfsRes.matchedRows,
			engramResidencyControls: opfsRes.residencyControls,
			engramSourceCommit: QWEN4_ENGRAM_MLX_SERVE_COMMIT,
			adapterLimits: {
				maxBufferSize: adapter.limits.maxBufferSize,
				maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
				maxComputeWorkgroupsPerDimension: adapter.limits.maxComputeWorkgroupsPerDimension,
			},
			visibilityState: document.visibilityState,
			powerPreference: "high-performance",
			powerSource: "not_observed",
			budgetProfiles,
		};
	} catch (err) {
		for (const b of tracked) {
			try {
				b.destroy();
			} catch {
				// ignore
			}
		}
		if (device) {
			device.destroy();
			devicesDestroyed = 1;
		}
		return {
			ok: false,
			timestamp: new Date().toISOString(),
			adapter: { vendor: "unknown", architecture: "unknown", device: "unknown", description: "unknown" },
			features: { timestampQuery: false, subgroups: false, opfsAvailable: false, syncAccessHandle: false },
			devicesCreated,
			devicesDestroyed,
			gpuErrors,
			streamingCeilingGBs: 0,
			gdnParity: [],
			gdnBench: [],
			opfsTableMB: 0,
			opfsDistinctRows: 0,
			opfsShards: 0,
			opfsInitMs: 0,
			opfsBench: [],
			engramMatchedBench: [],
			engramResidencyControls: [],
			engramSourceCommit: QWEN4_ENGRAM_MLX_SERVE_COMMIT,
			adapterLimits: { maxBufferSize: 0, maxStorageBufferBindingSize: 0, maxComputeWorkgroupsPerDimension: 0 },
			visibilityState: document.visibilityState,
			powerPreference: "high-performance",
			powerSource: "not_observed",
			budgetProfiles,
			error: err instanceof Error ? err.message : String(err),
		};
	}
}

async function main(): Promise<void> {
	const report = await runFeasibilityProbe();
	setStatus(report.ok ? "ALL PASSED" : `RUN FAILED: ${report.error ?? "check details"}`);
	try {
		await fetch("./done", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify(report),
		});
	} catch (e) {
		console.error("Failed to post /done:", e);
	}
	window.location.replace("./report");
}

if (typeof document !== "undefined") void main();
