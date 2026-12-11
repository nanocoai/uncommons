// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Live Chrome WebGPU verification & benchmark for native Inkling 2 Mini NVFP4 + MXFP8 MoE decode kernels.
// Served by inference/webgpu/nvfp4-server.ts (supports both 127.0.0.1:<port> and /vm/<vmId>/<port>/ preview).
// Query params: ?reps=5&expertSets=2&checkOnly=1&tokenOnly=1
// Results print into <pre id="out"> and land on window.benchResult.

import {
	dequantizeMXFP8, dequantizeNVFP4, F8E4M3_LUT, fromUE8M0, inklingSiTU, mxfp8ByteLength, nvfp4ByteLength,
	quantizeMXFP8, quantizeNVFP4, referenceInklingMoEFfn, toF8E4M3, toUE8M0,
} from "./fp-formats.ts";
import {
	createDecodePipeline, createXSumPipeline, dims as q4Dims, subgroupsUsable, workgroupsFor as q4WorkgroupsFor,
	type MatVecVariant, type Reduction,
} from "./kernels.ts";
import {
	createFpDecodePipeline, fpDims, fpWorkgroupsFor, type FpFormat, type FpVariant,
} from "./nvfp4-kernels.ts";
import { q4ByteLength, quantizeQ4, referenceMatVec, seededRandom } from "./q4.ts";

// Real Inkling 2 Mini MoE dimensions (thinkingmachines/Inkling-2-Mini @ fcd43a4241eb71e9f56f5f4d4bb125438cc613d9)
const INKLING_MOE = {
	hidden: 2304,
	inter: 1152,
	experts: 128,
	topK: 8,
	nvfp4Visits: 44, // physical layers 0..19: 6 prelude + 3x12 middle + 2 postlude (18, 19)
	mxfp8Visits: 4,  // physical layers 20..23
	gateCap: 4.0,
	upCap: 25.0,
} as const;

const out = document.getElementById("out")!;
const runBtn = document.getElementById("rerun") as HTMLButtonElement | null;
const log = (line: string) => { out.textContent += `${line}\n`; };
const tick = () => new Promise<void>((r) => setTimeout(r, 0));

const params = new URLSearchParams(location.search);
const REPS = Math.max(1, Number(params.get("reps") ?? 5));
const EXPERT_SETS = Math.max(1, Number(params.get("expertSets") ?? 2));
const CHECK_ONLY = params.has("checkOnly");
const TOKEN_ONLY = params.has("tokenOnly");

interface Dev {
	device: GPUDevice;
	info: GPUAdapterInfo;
	timestamps: boolean;
	subgroups: boolean;
	errors: string[];
}

async function setup(): Promise<Dev> {
	if (!navigator.gpu) throw new Error("WebGPU is not available in this browser");
	const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
	if (!adapter) throw new Error("No WebGPU adapter");
	const features = (["subgroups", "timestamp-query"] as GPUFeatureName[]).filter((f) => adapter.features.has(f));
	const maxBuf = Math.min(adapter.limits.maxBufferSize, 2 * 1024 * 1024 * 1024);
	const maxBind = Math.min(adapter.limits.maxStorageBufferBindingSize, 2 * 1024 * 1024 * 1024);
	const device = await adapter.requestDevice({
		requiredFeatures: features,
		requiredLimits: {
			maxBufferSize: maxBuf,
			maxStorageBufferBindingSize: maxBind,
		},
	});
	const errors: string[] = [];
	device.addEventListener("uncapturederror", (e) => {
		const msg = (e as GPUUncapturedErrorEvent).error.message;
		errors.push(msg);
		log(`GPU ERROR: ${msg}`);
	});
	return {
		device,
		info: adapter.info,
		timestamps: device.features.has("timestamp-query"),
		subgroups: subgroupsUsable(device, adapter.info),
		errors,
	};
}

const WRITE_CHUNK = 2 * 1024 * 1024;

function writeChunked(device: GPUDevice, buf: GPUBuffer, data: ArrayBufferView): void {
	const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
	for (let off = 0; off < bytes.byteLength; off += WRITE_CHUNK) {
		const len = Math.min(WRITE_CHUNK, bytes.byteLength - off);
		const aligned = len & ~3;
		if (aligned > 0) device.queue.writeBuffer(buf, off, bytes, off, aligned);
		if (aligned < len) {
			const tail = new Uint8Array(4);
			tail.set(bytes.subarray(off + aligned, off + len));
			device.queue.writeBuffer(buf, off + aligned, tail);
		}
	}
}

function storage(device: GPUDevice, data: ArrayBufferView | number): GPUBuffer {
	const size = typeof data === "number" ? data : data.byteLength;
	const buf = device.createBuffer({
		size: Math.max(16, Math.ceil(size / 4) * 4),
		usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
	});
	if (typeof data !== "number") writeChunked(device, buf, data);
	return buf;
}

function uniform(device: GPUDevice, data: Uint32Array): GPUBuffer {
	const buf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
	device.queue.writeBuffer(buf, 0, data.buffer, data.byteOffset, data.byteLength);
	return buf;
}

/** Upload one valid quantized expert tile, then GPU-copy it across all `experts` slots (fast, zero IPC bloat). */
function tileOnGpu(device: GPUDevice, tile: ArrayBufferView, experts: number): GPUBuffer {
	const tileBytes = tile.byteLength;
	const totalBytes = experts * tileBytes;
	const dst = device.createBuffer({
		size: Math.max(16, Math.ceil(totalBytes / 4) * 4),
		usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
	});
	const src = device.createBuffer({
		size: Math.max(16, Math.ceil(tileBytes / 4) * 4),
		usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
	});
	writeChunked(device, src, tile);
	const enc = device.createCommandEncoder();
	for (let e = 0; e < experts; e++) {
		enc.copyBufferToBuffer(src, 0, dst, e * tileBytes, tileBytes);
	}
	device.queue.submit([enc.finish()]);
	src.destroy();
	return dst;
}

async function readFloats(device: GPUDevice, src: GPUBuffer, count: number): Promise<Float32Array> {
	const staging = device.createBuffer({ size: count * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(src, 0, staging, 0, count * 4);
	device.queue.submit([enc.finish()]);
	await staging.mapAsync(GPUMapMode.READ);
	const res = new Float32Array(staging.getMappedRange().slice(0));
	staging.destroy();
	return res;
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

function statsOf(a: Float32Array): { rms: number; finite: boolean; nonZero: boolean } {
	let sumSq = 0;
	let nonZero = false;
	for (let i = 0; i < a.length; i++) {
		const v = a[i]!;
		if (!Number.isFinite(v)) return { rms: NaN, finite: false, nonZero };
		if (v !== 0) nonZero = true;
		sumSq += v * v;
	}
	return { rms: Math.sqrt(sumSq / Math.max(1, a.length)), finite: true, nonZero };
}

function randomTensor(rand: () => number, n: number, scale: number): Float32Array {
	const t = new Float32Array(n);
	for (let i = 0; i < n; i++) t[i] = (rand() * 2 - 1) * scale;
	return t;
}

function median(xs: number[]): number {
	const s = [...xs].sort((a, b) => a - b);
	return s[s.length >> 1]!;
}

async function timePass(dev: Dev, encode: (pass: GPUComputePassEncoder) => void, reps: number): Promise<number[]> {
	const { device } = dev;
	{
		const enc = device.createCommandEncoder();
		const pass = enc.beginComputePass();
		encode(pass);
		pass.end();
		device.queue.submit([enc.finish()]);
		await device.queue.onSubmittedWorkDone();
	}
	const times: number[] = [];
	if (dev.timestamps) {
		const qset = device.createQuerySet({ type: "timestamp", count: 2 });
		const resolveBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
		const readBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
		try {
			for (let r = 0; r < reps; r++) {
				const enc = device.createCommandEncoder();
				const pass = enc.beginComputePass({
					timestampWrites: { querySet: qset, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 },
				});
				encode(pass);
				pass.end();
				enc.resolveQuerySet(qset, 0, 2, resolveBuf, 0);
				enc.copyBufferToBuffer(resolveBuf, 0, readBuf, 0, 16);
				device.queue.submit([enc.finish()]);
				await readBuf.mapAsync(GPUMapMode.READ);
				const ns = new BigUint64Array(readBuf.getMappedRange().slice(0));
				readBuf.unmap();
				times.push(Number(ns[1]! - ns[0]!) / 1e6);
			}
		} finally {
			qset.destroy();
			resolveBuf.destroy();
			readBuf.destroy();
		}
	} else {
		for (let r = 0; r < reps; r++) {
			const t0 = performance.now();
			const enc = device.createCommandEncoder();
			const pass = enc.beginComputePass();
			encode(pass);
			pass.end();
			device.queue.submit([enc.finish()]);
			await device.queue.onSubmittedWorkDone();
			times.push(performance.now() - t0);
		}
	}
	return times;
}

interface CheckRow {
	name: string;
	format: FpFormat;
	variant: string;
	maxAbsErr: number;
	outputRms: number;
	pass: boolean;
}

function vLabel(v: FpVariant): string {
	return `${v.format}/${v.load}/R${v.rowsPerLane}/${v.reduce}`;
}

function allFpVariants(dev: Dev, format: FpFormat): FpVariant[] {
	const reductions: Reduction[] = dev.subgroups ? ["subgroup", "workgroup"] : ["workgroup"];
	return reductions.flatMap((reduce) =>
		(["vec4", "vec2"] as const).flatMap((load) =>
			([1, 2, 4] as const).map((rowsPerLane) => ({ format, load, rowsPerLane, reduce })),
		),
	);
}

/** Verify matvec & matvecAdd across all variants for one format, quantizing the fixture once. */
async function checkMatVecSuite(
	dev: Dev,
	format: FpFormat,
	op: "matvec" | "matvecAdd",
	rows: number,
	cols: number,
): Promise<CheckRow[]> {
	const { device } = dev;
	const rand = seededRandom((format === "nvfp4" ? 13 : 29) * 1009 + rows * 37 + cols);
	const wFloat = randomTensor(rand, rows * cols, 0.08);
	// Subnormal-scale edge case on row 0 to exercise FP8 E4M3 subnormal decoding
	for (let k = 0; k < Math.min(32, cols); k++) wFloat[k] = (k % 2 ? 1 : -1) * 0.00015;
	const x = randomTensor(rand, cols, 1.0);
	const initY = op === "matvecAdd" ? randomTensor(rand, rows, 0.5) : new Float32Array(rows);

	const bufs: GPUBuffer[] = [];
	const track = (b: GPUBuffer) => { bufs.push(b); return b; };
	try {
		// Pre-compile all pipelines BEFORE uploading large weight buffers (avoids Dawn wire flush stalls)
		const variants = allFpVariants(dev, format);
		const pipes: GPUComputePipeline[] = [];
		for (const v of variants) pipes.push(createFpDecodePipeline(device, v, op));

		const xBuf = track(storage(device, x));
		let wBuf: GPUBuffer;
		let sBuf: GPUBuffer;
		let gBuf: GPUBuffer | null = null;
		let deq: Float32Array;
		if (format === "nvfp4") {
			const q = quantizeNVFP4(wFloat, 1, rows, cols);
			deq = dequantizeNVFP4(q);
			wBuf = track(storage(device, q.weight));
			sBuf = track(storage(device, q.scales));
			gBuf = track(storage(device, q.expertScales));
		} else {
			const q = quantizeMXFP8(wFloat, 1, rows, cols);
			deq = dequantizeMXFP8(q);
			wBuf = track(storage(device, q.weight));
			sBuf = track(storage(device, q.scales));
		}
		const ref = referenceMatVec(deq, rows, cols, x);
		if (op === "matvecAdd") for (let i = 0; i < rows; i++) ref[i] = ref[i]! + initY[i]!;

		const outRows: CheckRow[] = [];
		for (let vi = 0; vi < variants.length; vi++) {
			const v = variants[vi]!;
			const pipe = pipes[vi]!;
			const yBuf = track(storage(device, initY));
			const dBuf = track(uniform(device, fpDims(format, v.load, rows, cols, 0)));
			const entries: GPUBindGroupEntry[] = [
				{ binding: 0, resource: { buffer: wBuf } },
				{ binding: 1, resource: { buffer: sBuf } },
				{ binding: 2, resource: { buffer: xBuf } },
				{ binding: 3, resource: { buffer: yBuf } },
				{ binding: 4, resource: { buffer: dBuf } },
			];
			if (gBuf) entries.push({ binding: 5, resource: { buffer: gBuf } });

			const bg = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries });
			const enc = device.createCommandEncoder();
			const pass = enc.beginComputePass();
			pass.setPipeline(pipe);
			pass.setBindGroup(0, bg);
			pass.dispatchWorkgroups(fpWorkgroupsFor(rows, v));
			pass.end();
			device.queue.submit([enc.finish()]);

			const gpu = await readFloats(device, yBuf, rows);
			const err = maxAbsDiff(gpu, ref);
			const st = statsOf(gpu);
			outRows.push({
				name: `${op}(${rows}x${cols})`,
				format,
				variant: vLabel(v),
				maxAbsErr: err,
				outputRms: st.rms,
				pass: st.finite && st.nonZero && err < 1e-4,
			});
		}
		return outRows;
	} finally {
		for (const b of bufs) b.destroy();
	}
}

/** Verify full 2-dispatch routed MoE FFN (expertGateUp SiTU -> expertDown residual add), quantizing once across variants. */
async function checkExpertFfnSuite(
	dev: Dev,
	format: FpFormat,
	variants: FpVariant[],
	experts: number,
	topK: number,
	hidden: number,
	inter: number,
	gateCap: number,
	upCap: number,
): Promise<CheckRow[]> {
	const { device } = dev;
	const rand = seededRandom((format === "nvfp4" ? 101 : 211) + experts * 17 + inter + Math.round(gateCap));
	const w13Float = randomTensor(rand, experts * 2 * inter * hidden, 0.25);
	const w2Float = randomTensor(rand, experts * hidden * inter, 0.08);
	const x = randomTensor(rand, hidden, 1.0);
	const residual = randomTensor(rand, hidden, 0.4);

	const ids = new Uint32Array(topK);
	const used = new Set<number>();
	for (let k = 0; k < topK; k++) {
		let id = Math.floor(rand() * experts);
		while (used.has(id)) id = (id + 1) % experts;
		used.add(id);
		ids[k] = id;
	}
	const gates = new Float32Array(topK);
	let gSum = 0;
	for (let k = 0; k < topK; k++) { gates[k] = 0.2 + rand(); gSum += gates[k]!; }
	for (let k = 0; k < topK; k++) gates[k] = (gates[k]! / gSum) * 8.0; // Inkling route_scale = 8.0

	const bufs: GPUBuffer[] = [];
	const track = (b: GPUBuffer) => { bufs.push(b); return b; };
	try {
		const compiled: { pGu: GPUComputePipeline; pDn: GPUComputePipeline }[] = [];
		for (const v of variants) {
			const pGu = createFpDecodePipeline(device, v, "expertGateUp", { gateCap, upCap });
			const pDn = createFpDecodePipeline(device, v, "expertDown");
			compiled.push({ pGu, pDn });
		}

		const xBuf = track(storage(device, x));
		const actBuf = track(storage(device, topK * inter * 4));
		const idsBuf = track(storage(device, ids));
		const gatesBuf = track(storage(device, gates));

		let w13Buf: GPUBuffer; let s13Buf: GPUBuffer; let g13Buf: GPUBuffer | null = null;
		let w2Buf: GPUBuffer; let s2Buf: GPUBuffer; let g2Buf: GPUBuffer | null = null;
		let deq13: Float32Array; let deq2: Float32Array;

		if (format === "nvfp4") {
			const q13 = quantizeNVFP4(w13Float, experts, 2 * inter, hidden);
			const q2 = quantizeNVFP4(w2Float, experts, hidden, inter);
			deq13 = dequantizeNVFP4(q13);
			deq2 = dequantizeNVFP4(q2);
			w13Buf = track(storage(device, q13.weight));
			s13Buf = track(storage(device, q13.scales));
			g13Buf = track(storage(device, q13.expertScales));
			w2Buf = track(storage(device, q2.weight));
			s2Buf = track(storage(device, q2.scales));
			g2Buf = track(storage(device, q2.expertScales));
		} else {
			const q13 = quantizeMXFP8(w13Float, experts, 2 * inter, hidden);
			const q2 = quantizeMXFP8(w2Float, experts, hidden, inter);
			deq13 = dequantizeMXFP8(q13);
			deq2 = dequantizeMXFP8(q2);
			w13Buf = track(storage(device, q13.weight));
			s13Buf = track(storage(device, q13.scales));
			w2Buf = track(storage(device, q2.weight));
			s2Buf = track(storage(device, q2.scales));
		}
		const ref = referenceInklingMoEFfn(deq13, deq2, x, residual, ids, gates, hidden, inter, gateCap, upCap);
		const capTag = gateCap > 0 ? `SiTU(${gateCap}/${upCap})` : "SiLU";

		const rows: CheckRow[] = [];
		for (let vi = 0; vi < variants.length; vi++) {
			const v = variants[vi]!;
			const { pGu, pDn } = compiled[vi]!;
			const outBuf = track(storage(device, residual));
			const dGu = track(uniform(device, fpDims(format, v.load, inter, hidden, topK)));
			const dDn = track(uniform(device, fpDims(format, v.load, hidden, inter, topK)));

			const guEntries: GPUBindGroupEntry[] = [
				{ binding: 0, resource: { buffer: w13Buf } },
				{ binding: 1, resource: { buffer: s13Buf } },
				{ binding: 2, resource: { buffer: xBuf } },
				{ binding: 3, resource: { buffer: actBuf } },
				{ binding: 4, resource: { buffer: dGu } },
				{ binding: 6, resource: { buffer: idsBuf } },
			];
			const dnEntries: GPUBindGroupEntry[] = [
				{ binding: 0, resource: { buffer: w2Buf } },
				{ binding: 1, resource: { buffer: s2Buf } },
				{ binding: 2, resource: { buffer: actBuf } },
				{ binding: 3, resource: { buffer: outBuf } },
				{ binding: 4, resource: { buffer: dDn } },
				{ binding: 6, resource: { buffer: idsBuf } },
				{ binding: 7, resource: { buffer: gatesBuf } },
			];
			if (g13Buf) guEntries.push({ binding: 5, resource: { buffer: g13Buf } });
			if (g2Buf) dnEntries.push({ binding: 5, resource: { buffer: g2Buf } });

			const bgGu = device.createBindGroup({ layout: pGu.getBindGroupLayout(0), entries: guEntries });
			const bgDn = device.createBindGroup({ layout: pDn.getBindGroupLayout(0), entries: dnEntries });

			const enc = device.createCommandEncoder();
			const pass = enc.beginComputePass();
			pass.setPipeline(pGu);
			pass.setBindGroup(0, bgGu);
			pass.dispatchWorkgroups(fpWorkgroupsFor(inter, v), topK);
			pass.setPipeline(pDn);
			pass.setBindGroup(0, bgDn);
			pass.dispatchWorkgroups(fpWorkgroupsFor(hidden, v));
			pass.end();
			device.queue.submit([enc.finish()]);
			const gpuOut = await readFloats(device, outBuf, hidden);
			const err = maxAbsDiff(gpuOut, ref.out);
			const st = statsOf(gpuOut);
			rows.push({
				name: `expertFFN(E${experts}t${topK} ${hidden}x${inter} ${capTag})`,
				format,
				variant: vLabel(v),
				maxAbsErr: err,
				outputRms: st.rms,
				pass: st.finite && st.nonZero && err < 2e-3,
			});
		}
		return rows;
	} finally {
		for (const b of bufs) b.destroy();
	}
}

function makeValidNVFP4PoolBank(
	device: GPUDevice,
	experts: number,
	rowsPerExpert: number,
	cols: number,
	seed: number,
): { wBuf: GPUBuffer; sBuf: GPUBuffer; gBuf: GPUBuffer; totalBytes: number } {
	const rand = seededRandom(seed);
	const tile = quantizeNVFP4(randomTensor(rand, rowsPerExpert * cols, 0.12), 1, rowsPerExpert, cols);
	const wBuf = tileOnGpu(device, tile.weight, experts);
	const sBuf = tileOnGpu(device, tile.scales, experts);
	const gScales = new Float32Array(experts);
	for (let e = 0; e < experts; e++) gScales[e] = (0.11 + 0.09 * rand()) / 2688.0;
	const gBuf = storage(device, gScales);
	return {
		wBuf,
		sBuf,
		gBuf,
		totalBytes: experts * (tile.weight.byteLength + tile.scales.byteLength) + gScales.byteLength,
	};
}

function makeValidMXFP8PoolBank(
	device: GPUDevice,
	experts: number,
	rowsPerExpert: number,
	cols: number,
	seed: number,
): { wBuf: GPUBuffer; sBuf: GPUBuffer; totalBytes: number } {
	const rand = seededRandom(seed);
	const tile = quantizeMXFP8(randomTensor(rand, rowsPerExpert * cols, 0.08), 1, rowsPerExpert, cols);
	const wBuf = tileOnGpu(device, tile.weight, experts);
	const sBuf = tileOnGpu(device, tile.scales, experts);
	return {
		wBuf,
		sBuf,
		totalBytes: experts * (tile.weight.byteLength + tile.scales.byteLength),
	};
}

function makeValidQ4PoolBank(
	device: GPUDevice,
	experts: number,
	rowsPerExpert: number,
	cols: number,
	seed: number,
): { wBuf: GPUBuffer; sbBuf: GPUBuffer; totalBytes: number } {
	const rand = seededRandom(seed);
	const tile = quantizeQ4(randomTensor(rand, rowsPerExpert * cols, 0.12), rowsPerExpert, cols);
	const wBuf = tileOnGpu(device, tile.qweight, experts);
	const sbBuf = tileOnGpu(device, tile.scaleBias, experts);
	return {
		wBuf,
		sbBuf,
		totalBytes: experts * (tile.qweight.byteLength + tile.scaleBias.byteLength),
	};
}

interface MoeTokenBenchRow {
	label: string;
	format: string;
	dispatches: number;
	activeBytesMB: number;
	residentGB: number;
	medianMs: number;
	minMs: number;
	gbPerSec: number;
	outputRms: number;
	finiteNonZero: boolean;
}

async function benchInkling48VisitMoE(dev: Dev, expertSets: number, reps: number): Promise<MoeTokenBenchRow[]> {
	const { device } = dev;
	const { hidden, inter, experts, topK, nvfp4Visits, mxfp8Visits, gateCap, upCap } = INKLING_MOE;
	const reduce: Reduction = dev.subgroups ? "subgroup" : "workgroup";
	const rand = seededRandom(4242);

	const bufs: GPUBuffer[] = [];
	const track = (b: GPUBuffer) => { bufs.push(b); return b; };

	try {
		const nvBanks = Array.from({ length: expertSets }, (_, s) => {
			const gu = makeValidNVFP4PoolBank(device, experts, 2 * inter, hidden, 1000 + s * 31);
			const dn = makeValidNVFP4PoolBank(device, experts, hidden, inter, 2000 + s * 31);
			track(gu.wBuf); track(gu.sBuf); track(gu.gBuf);
			track(dn.wBuf); track(dn.sBuf); track(dn.gBuf);
			return { gu, dn, bytes: gu.totalBytes + dn.totalBytes };
		});
		await tick();
		const mxBank = (() => {
			const gu = makeValidMXFP8PoolBank(device, experts, 2 * inter, hidden, 3000);
			const dn = makeValidMXFP8PoolBank(device, experts, hidden, inter, 4000);
			track(gu.wBuf); track(gu.sBuf); track(dn.wBuf); track(dn.sBuf);
			return { gu, dn, bytes: gu.totalBytes + dn.totalBytes };
		})();
		await tick();
		const q4Banks = Array.from({ length: expertSets }, (_, s) => {
			const gu = makeValidQ4PoolBank(device, experts, 2 * inter, hidden, 5000 + s * 31);
			const dn = makeValidQ4PoolBank(device, experts, hidden, inter, 6000 + s * 31);
			track(gu.wBuf); track(gu.sbBuf); track(dn.wBuf); track(dn.sbBuf);
			return { gu, dn, bytes: gu.totalBytes + dn.totalBytes };
		});
		await device.queue.onSubmittedWorkDone();
		await tick();

		const nvResidentGB = nvBanks.reduce((s, b) => s + b.bytes, 0) / 1e9;
		const mxResidentGB = mxBank.bytes / 1e9;
		const q4ResidentGB = q4Banks.reduce((s, b) => s + b.bytes, 0) / 1e9;

		const routeBufs = Array.from({ length: nvfp4Visits + mxfp8Visits }, (_, vIdx) => {
			const ids = new Uint32Array(topK);
			const base = (vIdx * topK) % experts;
			for (let k = 0; k < topK; k++) ids[k] = (base + k * 7) % experts;
			const gates = new Float32Array(topK);
			for (let k = 0; k < topK; k++) gates[k] = 0.08 + 0.01 * k;
			return { ids: track(storage(device, ids)), gates: track(storage(device, gates)) };
		});

		const xInit = randomTensor(rand, hidden, 0.5);
		const xBuf = track(storage(device, xInit));
		const actBuf = track(storage(device, topK * inter * 4));
		const outBuf = track(storage(device, hidden * 4));
		const xSumHBuf = track(storage(device, (hidden / 32) * 4));
		const xSumInterBuf = track(storage(device, ((topK * inter) / 32) * 4));

		const nvActivePerVisit =
			(topK / experts) * (nvfp4ByteLength(experts, 2 * inter, hidden) + nvfp4ByteLength(experts, hidden, inter));
		const mxActivePerVisit =
			(topK / experts) * (mxfp8ByteLength(experts, 2 * inter, hidden) + mxfp8ByteLength(experts, hidden, inter));
		const q4ActivePerVisit =
			(topK / experts) * (q4ByteLength(experts * 2 * inter, hidden) + q4ByteLength(experts * hidden, inter));

		const results: MoeTokenBenchRow[] = [];

		// Sweep NVFP4 variants on 44 visits
		const nvVariants: FpVariant[] = [
			{ format: "nvfp4", load: "vec4", rowsPerLane: 1, reduce },
			{ format: "nvfp4", load: "vec4", rowsPerLane: 2, reduce },
			{ format: "nvfp4", load: "vec4", rowsPerLane: 4, reduce },
			{ format: "nvfp4", load: "vec2", rowsPerLane: 2, reduce },
		];
		let bestNvVariant = nvVariants[0]!;
		let bestNvMs = Infinity;

		for (const v of nvVariants) {
			const pGu = createFpDecodePipeline(device, v, "expertGateUp", { gateCap, upCap });
			const pDn = createFpDecodePipeline(device, v, "expertDown");
			const dGu = track(uniform(device, fpDims("nvfp4", v.load, inter, hidden, topK)));
			const dDn = track(uniform(device, fpDims("nvfp4", v.load, hidden, inter, topK)));
			const visits = Array.from({ length: nvfp4Visits }, (_, i) => {
				const bank = nvBanks[i % nvBanks.length]!;
				const rt = routeBufs[i]!;
				return {
					bgGu: device.createBindGroup({
						layout: pGu.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: bank.gu.wBuf } },
							{ binding: 1, resource: { buffer: bank.gu.sBuf } },
							{ binding: 2, resource: { buffer: xBuf } },
							{ binding: 3, resource: { buffer: actBuf } },
							{ binding: 4, resource: { buffer: dGu } },
							{ binding: 5, resource: { buffer: bank.gu.gBuf } },
							{ binding: 6, resource: { buffer: rt.ids } },
						],
					}),
					bgDn: device.createBindGroup({
						layout: pDn.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: bank.dn.wBuf } },
							{ binding: 1, resource: { buffer: bank.dn.sBuf } },
							{ binding: 2, resource: { buffer: actBuf } },
							{ binding: 3, resource: { buffer: outBuf } },
							{ binding: 4, resource: { buffer: dDn } },
							{ binding: 5, resource: { buffer: bank.dn.gBuf } },
							{ binding: 6, resource: { buffer: rt.ids } },
							{ binding: 7, resource: { buffer: rt.gates } },
						],
					}),
				};
			});

			device.queue.writeBuffer(outBuf, 0, new Float32Array(hidden));
			const times = await timePass(dev, (pass) => {
				for (const vis of visits) {
					pass.setPipeline(pGu);
					pass.setBindGroup(0, vis.bgGu);
					pass.dispatchWorkgroups(fpWorkgroupsFor(inter, v), topK);
					pass.setPipeline(pDn);
					pass.setBindGroup(0, vis.bgDn);
					pass.dispatchWorkgroups(fpWorkgroupsFor(hidden, v));
				}
			}, reps);
			const sample = await readFloats(device, outBuf, hidden);
			const st = statsOf(sample);
			const med = median(times);
			const activeBytes = nvfp4Visits * nvActivePerVisit;
			if (med < bestNvMs) { bestNvMs = med; bestNvVariant = v; }
			results.push({
				label: `NVFP4 44-visit (${v.load}/R${v.rowsPerLane})`,
				format: "nvfp4",
				dispatches: nvfp4Visits * 2,
				activeBytesMB: activeBytes / 1e6,
				residentGB: nvResidentGB,
				medianMs: med,
				minMs: Math.min(...times),
				gbPerSec: activeBytes / (med * 1e6),
				outputRms: st.rms,
				finiteNonZero: st.finite && st.nonZero,
			});
			await tick();
		}

		// Sweep MXFP8 variants on 4 visits
		const mxVariants: FpVariant[] = [
			{ format: "mxfp8", load: "vec4", rowsPerLane: 1, reduce },
			{ format: "mxfp8", load: "vec4", rowsPerLane: 2, reduce },
			{ format: "mxfp8", load: "vec4", rowsPerLane: 4, reduce },
		];
		let bestMxVariant = mxVariants[0]!;
		let bestMxMs = Infinity;

		for (const v of mxVariants) {
			const pGu = createFpDecodePipeline(device, v, "expertGateUp", { gateCap, upCap });
			const pDn = createFpDecodePipeline(device, v, "expertDown");
			const dGu = track(uniform(device, fpDims("mxfp8", v.load, inter, hidden, topK)));
			const dDn = track(uniform(device, fpDims("mxfp8", v.load, hidden, inter, topK)));
			const visits = Array.from({ length: mxfp8Visits }, (_, i) => {
				const rt = routeBufs[nvfp4Visits + i]!;
				return {
					bgGu: device.createBindGroup({
						layout: pGu.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: mxBank.gu.wBuf } },
							{ binding: 1, resource: { buffer: mxBank.gu.sBuf } },
							{ binding: 2, resource: { buffer: xBuf } },
							{ binding: 3, resource: { buffer: actBuf } },
							{ binding: 4, resource: { buffer: dGu } },
							{ binding: 6, resource: { buffer: rt.ids } },
						],
					}),
					bgDn: device.createBindGroup({
						layout: pDn.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: mxBank.dn.wBuf } },
							{ binding: 1, resource: { buffer: mxBank.dn.sBuf } },
							{ binding: 2, resource: { buffer: actBuf } },
							{ binding: 3, resource: { buffer: outBuf } },
							{ binding: 4, resource: { buffer: dDn } },
							{ binding: 6, resource: { buffer: rt.ids } },
							{ binding: 7, resource: { buffer: rt.gates } },
						],
					}),
				};
			});

			device.queue.writeBuffer(outBuf, 0, new Float32Array(hidden));
			const times = await timePass(dev, (pass) => {
				for (const vis of visits) {
					pass.setPipeline(pGu);
					pass.setBindGroup(0, vis.bgGu);
					pass.dispatchWorkgroups(fpWorkgroupsFor(inter, v), topK);
					pass.setPipeline(pDn);
					pass.setBindGroup(0, vis.bgDn);
					pass.dispatchWorkgroups(fpWorkgroupsFor(hidden, v));
				}
			}, reps);
			const sample = await readFloats(device, outBuf, hidden);
			const st = statsOf(sample);
			const med = median(times);
			const activeBytes = mxfp8Visits * mxActivePerVisit;
			if (med < bestMxMs) { bestMxMs = med; bestMxVariant = v; }
			results.push({
				label: `MXFP8 4-visit (${v.load}/R${v.rowsPerLane})`,
				format: "mxfp8",
				dispatches: mxfp8Visits * 2,
				activeBytesMB: activeBytes / 1e6,
				residentGB: mxResidentGB,
				medianMs: med,
				minMs: Math.min(...times),
				gbPerSec: activeBytes / (med * 1e6),
				outputRms: st.rms,
				finiteNonZero: st.finite && st.nonZero,
			});
			await tick();
		}

		// Combined full 48-visit native checkpoint MoE (44 NVFP4 + 4 MXFP8 in ONE compute pass, 96 dispatches, 0 XSum)
		{
			const pNvGu = createFpDecodePipeline(device, bestNvVariant, "expertGateUp", { gateCap, upCap });
			const pNvDn = createFpDecodePipeline(device, bestNvVariant, "expertDown");
			const pMxGu = createFpDecodePipeline(device, bestMxVariant, "expertGateUp", { gateCap, upCap });
			const pMxDn = createFpDecodePipeline(device, bestMxVariant, "expertDown");
			const dNvGu = track(uniform(device, fpDims("nvfp4", bestNvVariant.load, inter, hidden, topK)));
			const dNvDn = track(uniform(device, fpDims("nvfp4", bestNvVariant.load, hidden, inter, topK)));
			const dMxGu = track(uniform(device, fpDims("mxfp8", bestMxVariant.load, inter, hidden, topK)));
			const dMxDn = track(uniform(device, fpDims("mxfp8", bestMxVariant.load, hidden, inter, topK)));

			const nvVisits = Array.from({ length: nvfp4Visits }, (_, i) => {
				const bank = nvBanks[i % nvBanks.length]!;
				const rt = routeBufs[i]!;
				return {
					bgGu: device.createBindGroup({
						layout: pNvGu.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: bank.gu.wBuf } },
							{ binding: 1, resource: { buffer: bank.gu.sBuf } },
							{ binding: 2, resource: { buffer: xBuf } },
							{ binding: 3, resource: { buffer: actBuf } },
							{ binding: 4, resource: { buffer: dNvGu } },
							{ binding: 5, resource: { buffer: bank.gu.gBuf } },
							{ binding: 6, resource: { buffer: rt.ids } },
						],
					}),
					bgDn: device.createBindGroup({
						layout: pNvDn.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: bank.dn.wBuf } },
							{ binding: 1, resource: { buffer: bank.dn.sBuf } },
							{ binding: 2, resource: { buffer: actBuf } },
							{ binding: 3, resource: { buffer: outBuf } },
							{ binding: 4, resource: { buffer: dNvDn } },
							{ binding: 5, resource: { buffer: bank.dn.gBuf } },
							{ binding: 6, resource: { buffer: rt.ids } },
							{ binding: 7, resource: { buffer: rt.gates } },
						],
					}),
				};
			});
			const mxVisits = Array.from({ length: mxfp8Visits }, (_, i) => {
				const rt = routeBufs[nvfp4Visits + i]!;
				return {
					bgGu: device.createBindGroup({
						layout: pMxGu.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: mxBank.gu.wBuf } },
							{ binding: 1, resource: { buffer: mxBank.gu.sBuf } },
							{ binding: 2, resource: { buffer: xBuf } },
							{ binding: 3, resource: { buffer: actBuf } },
							{ binding: 4, resource: { buffer: dMxGu } },
							{ binding: 6, resource: { buffer: rt.ids } },
						],
					}),
					bgDn: device.createBindGroup({
						layout: pMxDn.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: mxBank.dn.wBuf } },
							{ binding: 1, resource: { buffer: mxBank.dn.sBuf } },
							{ binding: 2, resource: { buffer: actBuf } },
							{ binding: 3, resource: { buffer: outBuf } },
							{ binding: 4, resource: { buffer: dMxDn } },
							{ binding: 6, resource: { buffer: rt.ids } },
							{ binding: 7, resource: { buffer: rt.gates } },
						],
					}),
				};
			});

			const q4v: MatVecVariant = { load: "vec4", rowsPerLane: 1, reduce };
			const pXsum = createXSumPipeline(device);
			const pQ4Gu = createDecodePipeline(device, q4v, "expertGateUp", { layout: "interleaved", gateCap, upCap });
			const pQ4Dn = createDecodePipeline(device, q4v, "expertDown");
			const dQ4Gu = track(uniform(device, q4Dims(inter, hidden, topK)));
			const dQ4Dn = track(uniform(device, q4Dims(hidden, inter, topK)));
			const bgXsumH = device.createBindGroup({
				layout: pXsum.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: xBuf } },
					{ binding: 1, resource: { buffer: xSumHBuf } },
				],
			});
			const bgXsumInter = device.createBindGroup({
				layout: pXsum.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: actBuf } },
					{ binding: 1, resource: { buffer: xSumInterBuf } },
				],
			});
			const wgXsumH = Math.ceil(hidden / 32 / 64);
			const wgXsumInter = Math.ceil((topK * inter) / 32 / 64);
			const wgQ4Gu = q4WorkgroupsFor(topK * inter, q4v);
			const wgQ4Dn = q4WorkgroupsFor(hidden, q4v);

			const q4Visits = Array.from({ length: nvfp4Visits + mxfp8Visits }, (_, i) => {
				const bank = q4Banks[i % q4Banks.length]!;
				const rt = routeBufs[i]!;
				return {
					bgGu: device.createBindGroup({
						layout: pQ4Gu.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: bank.gu.wBuf } },
							{ binding: 1, resource: { buffer: bank.gu.sbBuf } },
							{ binding: 2, resource: { buffer: xBuf } },
							{ binding: 3, resource: { buffer: xSumHBuf } },
							{ binding: 4, resource: { buffer: actBuf } },
							{ binding: 5, resource: { buffer: dQ4Gu } },
							{ binding: 6, resource: { buffer: rt.ids } },
							{ binding: 8, resource: { buffer: bank.gu.wBuf } },
							{ binding: 9, resource: { buffer: bank.gu.sbBuf } },
						],
					}),
					bgDn: device.createBindGroup({
						layout: pQ4Dn.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: bank.dn.wBuf } },
							{ binding: 1, resource: { buffer: bank.dn.sbBuf } },
							{ binding: 2, resource: { buffer: actBuf } },
							{ binding: 3, resource: { buffer: xSumInterBuf } },
							{ binding: 4, resource: { buffer: outBuf } },
							{ binding: 5, resource: { buffer: dQ4Dn } },
							{ binding: 6, resource: { buffer: rt.ids } },
							{ binding: 7, resource: { buffer: rt.gates } },
						],
					}),
				};
			});

			const encodeNative = (pass: GPUComputePassEncoder) => {
				for (const vis of nvVisits) {
					pass.setPipeline(pNvGu);
					pass.setBindGroup(0, vis.bgGu);
					pass.dispatchWorkgroups(fpWorkgroupsFor(inter, bestNvVariant), topK);
					pass.setPipeline(pNvDn);
					pass.setBindGroup(0, vis.bgDn);
					pass.dispatchWorkgroups(fpWorkgroupsFor(hidden, bestNvVariant));
				}
				for (const vis of mxVisits) {
					pass.setPipeline(pMxGu);
					pass.setBindGroup(0, vis.bgGu);
					pass.dispatchWorkgroups(fpWorkgroupsFor(inter, bestMxVariant), topK);
					pass.setPipeline(pMxDn);
					pass.setBindGroup(0, vis.bgDn);
					pass.dispatchWorkgroups(fpWorkgroupsFor(hidden, bestMxVariant));
				}
			};
			const encodeQ4 = (pass: GPUComputePassEncoder) => {
				for (const vis of q4Visits) {
					pass.setPipeline(pXsum);
					pass.setBindGroup(0, bgXsumH);
					pass.dispatchWorkgroups(wgXsumH);
					pass.setPipeline(pQ4Gu);
					pass.setBindGroup(0, vis.bgGu);
					pass.dispatchWorkgroups(wgQ4Gu);
					pass.setPipeline(pXsum);
					pass.setBindGroup(0, bgXsumInter);
					pass.dispatchWorkgroups(wgXsumInter);
					pass.setPipeline(pQ4Dn);
					pass.setBindGroup(0, vis.bgDn);
					pass.dispatchWorkgroups(wgQ4Dn);
				}
			};

			// Interleaved A/B timing so shared-GPU load hits all paths identically:
			// compare 1-pass combined vs 2-pass (NVFP4 pass + MXFP8 pass in 1 command encoder) vs Q4G64.
			const encodeNvOnly = (pass: GPUComputePassEncoder) => {
				for (const vis of nvVisits) {
					pass.setPipeline(pNvGu);
					pass.setBindGroup(0, vis.bgGu);
					pass.dispatchWorkgroups(fpWorkgroupsFor(inter, bestNvVariant), topK);
					pass.setPipeline(pNvDn);
					pass.setBindGroup(0, vis.bgDn);
					pass.dispatchWorkgroups(fpWorkgroupsFor(hidden, bestNvVariant));
				}
			};
			const encodeMxOnly = (pass: GPUComputePassEncoder) => {
				for (const vis of mxVisits) {
					pass.setPipeline(pMxGu);
					pass.setBindGroup(0, vis.bgGu);
					pass.dispatchWorkgroups(fpWorkgroupsFor(inter, bestMxVariant), topK);
					pass.setPipeline(pMxDn);
					pass.setBindGroup(0, vis.bgDn);
					pass.dispatchWorkgroups(fpWorkgroupsFor(hidden, bestMxVariant));
				}
			};
			const timeTwoPasses = async (): Promise<{ total: number; nv: number; mx: number }> => {
				if (!dev.timestamps) {
					const t0 = performance.now();
					const enc = device.createCommandEncoder();
					const p1 = enc.beginComputePass(); encodeNvOnly(p1); p1.end();
					const p2 = enc.beginComputePass(); encodeMxOnly(p2); p2.end();
					device.queue.submit([enc.finish()]);
					await device.queue.onSubmittedWorkDone();
					const tot = performance.now() - t0;
					return { total: tot, nv: tot, mx: 0 };
				}
				const qset = device.createQuerySet({ type: "timestamp", count: 4 });
				const res = device.createBuffer({ size: 32, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
				const rd = device.createBuffer({ size: 32, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
				try {
					const enc = device.createCommandEncoder();
					const p1 = enc.beginComputePass({ timestampWrites: { querySet: qset, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } });
					encodeNvOnly(p1); p1.end();
					const p2 = enc.beginComputePass({ timestampWrites: { querySet: qset, beginningOfPassWriteIndex: 2, endOfPassWriteIndex: 3 } });
					encodeMxOnly(p2); p2.end();
					enc.resolveQuerySet(qset, 0, 4, res, 0);
					enc.copyBufferToBuffer(res, 0, rd, 0, 32);
					device.queue.submit([enc.finish()]);
					await rd.mapAsync(GPUMapMode.READ);
					const ns = new BigUint64Array(rd.getMappedRange().slice(0));
					rd.unmap();
					return {
						total: Number(ns[3]! - ns[0]!) / 1e6,
						nv: Number(ns[1]! - ns[0]!) / 1e6,
						mx: Number(ns[3]! - ns[2]!) / 1e6,
					};
				} finally { qset.destroy(); res.destroy(); rd.destroy(); }
			};

			// Warmup all paths once
			await timePass(dev, encodeNative, 1);
			await timeTwoPasses();
			await timePass(dev, encodeQ4, 1);

			const nativeTimes: number[] = [];
			const native2PassTimes: number[] = [];
			const native2NvTimes: number[] = [];
			const native2MxTimes: number[] = [];
			const q4Times: number[] = [];
			for (let r = 0; r < reps; r++) {
				if ((r & 1) === 0) {
					nativeTimes.push((await timePass(dev, encodeNative, 1))[0]!);
					const t2 = await timeTwoPasses();
					native2PassTimes.push(t2.total); native2NvTimes.push(t2.nv); native2MxTimes.push(t2.mx);
					q4Times.push((await timePass(dev, encodeQ4, 1))[0]!);
				} else {
					q4Times.push((await timePass(dev, encodeQ4, 1))[0]!);
					const t2 = await timeTwoPasses();
					native2PassTimes.push(t2.total); native2NvTimes.push(t2.nv); native2MxTimes.push(t2.mx);
					nativeTimes.push((await timePass(dev, encodeNative, 1))[0]!);
				}
			}
			log(`  (2-pass breakdown median: 44-NVFP4=${median(native2NvTimes).toFixed(3)} ms + 4-MXFP8=${median(native2MxTimes).toFixed(3)} ms, gap=${(median(native2PassTimes) - median(native2NvTimes) - median(native2MxTimes)).toFixed(3)} ms)`);

			// Untimed output validity checks for both paths
			device.queue.writeBuffer(outBuf, 0, new Float32Array(hidden));
			{
				const enc = device.createCommandEncoder();
				const pass = enc.beginComputePass();
				encodeNative(pass);
				pass.end();
				device.queue.submit([enc.finish()]);
			}
			const nativeSt = statsOf(await readFloats(device, outBuf, hidden));

			device.queue.writeBuffer(outBuf, 0, new Float32Array(hidden));
			{
				const enc = device.createCommandEncoder();
				const pass = enc.beginComputePass();
				encodeQ4(pass);
				pass.end();
				device.queue.submit([enc.finish()]);
			}
			const q4St = statsOf(await readFloats(device, outBuf, hidden));

			const nativeMed = median(nativeTimes);
			const native2Med = median(native2PassTimes);
			const q4Med = median(q4Times);
			const nativeActiveBytes = nvfp4Visits * nvActivePerVisit + mxfp8Visits * mxActivePerVisit;
			const q4ActiveBytes = (nvfp4Visits + mxfp8Visits) * q4ActivePerVisit;

			results.push({
				label: `Native 48-visit Inkling MoE (1-pass, 44 NVFP4 + 4 MXFP8)`,
				format: "nvfp4+mxfp8",
				dispatches: (nvfp4Visits + mxfp8Visits) * 2,
				activeBytesMB: nativeActiveBytes / 1e6,
				residentGB: nvResidentGB + mxResidentGB,
				medianMs: nativeMed,
				minMs: Math.min(...nativeTimes),
				gbPerSec: nativeActiveBytes / (nativeMed * 1e6),
				outputRms: nativeSt.rms,
				finiteNonZero: nativeSt.finite && nativeSt.nonZero,
			});
			results.push({
				label: `Native 48-visit Inkling MoE (2-pass, 1 submit, 0 XSum)`,
				format: "nvfp4+mxfp8",
				dispatches: (nvfp4Visits + mxfp8Visits) * 2,
				activeBytesMB: nativeActiveBytes / 1e6,
				residentGB: nvResidentGB + mxResidentGB,
				medianMs: native2Med,
				minMs: Math.min(...native2PassTimes),
				gbPerSec: nativeActiveBytes / (native2Med * 1e6),
				outputRms: nativeSt.rms,
				finiteNonZero: nativeSt.finite && nativeSt.nonZero,
			});
			results.push({
				label: `Q4G64 48-visit paired A/B (vec4/R1, w/ XSum)`,
				format: "q4g64",
				dispatches: (nvfp4Visits + mxfp8Visits) * 4,
				activeBytesMB: q4ActiveBytes / 1e6,
				residentGB: q4ResidentGB,
				medianMs: q4Med,
				minMs: Math.min(...q4Times),
				gbPerSec: q4ActiveBytes / (q4Med * 1e6),
				outputRms: q4St.rms,
				finiteNonZero: q4St.finite && q4St.nonZero,
			});
		}

		return results;
	} finally {
		for (const b of bufs) b.destroy();
	}
}

function checkCodecInvariants(): { pass: boolean; details: string } {
	for (let b = 0; b < 256; b++) {
		if (b === 0x7f || b === 0xff) {
			if (!Number.isNaN(F8E4M3_LUT[b]!)) return { pass: false, details: `FP8 NaN mismatch at 0x${b.toString(16)}` };
			continue;
		}
		const v = F8E4M3_LUT[b]!;
		const rt = toF8E4M3(v);
		if (F8E4M3_LUT[rt]! !== v) {
			return { pass: false, details: `FP8 roundtrip fail at 0x${b.toString(16)}: ${v} -> 0x${rt.toString(16)}` };
		}
	}
	for (let b = 0; b < 255; b++) {
		const v = fromUE8M0(b);
		if (toUE8M0(v) !== b) return { pass: false, details: `UE8M0 roundtrip fail at ${b}` };
	}
	const situVal = inklingSiTU(-6.0, 2.0, 4.0, 25.0);
	const cappedGate = 4.0 * Math.tanh(-6.0 / 4.0);
	const scaffoldVal = (cappedGate / (1 + Math.exp(-cappedGate))) * (25.0 * Math.tanh(2.0 / 25.0));
	if (Math.abs(situVal - scaffoldVal) < 0.1) {
		return { pass: false, details: "SiTU vs scaffold check did not separate raw vs capped sigmoid" };
	}
	return { pass: true, details: `254 FP8 E4M3fn + 255 UE8M0 roundtrips exact; SiTU(-6,2)=${situVal.toFixed(5)} vs scaffold=${scaffoldVal.toFixed(5)}` };
}

let running = false;

async function main(): Promise<void> {
	if (running) return;
	running = true;
	if (runBtn) runBtn.disabled = true;
	out.textContent = "";

	let dev: Dev | null = null;
	try {
		dev = await setup();
		log(`Adapter: ${dev.info.vendor || "unknown"} / ${dev.info.architecture || "unknown"} | subgroups=${dev.subgroups} | timestamps=${dev.timestamps}`);
		log(`Limits: maxBufferSize=${(dev.device.limits.maxBufferSize / 1e9).toFixed(2)} GB | maxBinding=${(dev.device.limits.maxStorageBufferBindingSize / 1e9).toFixed(2)} GB`);

		const codec = checkCodecInvariants();
		log(`\n[1] Codec & SiTU Invariants: ${codec.pass ? "PASS" : "FAIL"} — ${codec.details}`);
		await tick();

		const checks: CheckRow[] = [];
		if (!TOKEN_ONLY) {
			log("\n[2] GPU Correctness vs FP64-accumulated Reference (NVFP4 + MXFP8):");
			for (const fmt of ["nvfp4", "mxfp8"] as const) {
				checks.push(...(await checkMatVecSuite(dev, fmt, "matvec", 67, fmt === "nvfp4" ? 576 : 512)));
				await tick();
				checks.push(...(await checkMatVecSuite(dev, fmt, "matvecAdd", 131, INKLING_MOE.hidden)));
				await tick();

				const ffnVariants: FpVariant[] = dev.subgroups
					? [
						{ format: fmt, load: "vec4", rowsPerLane: 1, reduce: "subgroup" },
						{ format: fmt, load: "vec4", rowsPerLane: 2, reduce: "subgroup" },
						{ format: fmt, load: "vec2", rowsPerLane: 2, reduce: "subgroup" },
						{ format: fmt, load: "vec4", rowsPerLane: 2, reduce: "workgroup" },
					]
					: [{ format: fmt, load: "vec4", rowsPerLane: 2, reduce: "workgroup" }];

				checks.push(...(await checkExpertFfnSuite(dev, fmt, ffnVariants, 4, 2, 1152, 640, 4.0, 25.0)));
				await tick();
				checks.push(...(await checkExpertFfnSuite(dev, fmt, ffnVariants, 12, 8, 512, 256, 4.0, 25.0)));
				await tick();
				checks.push(...(await checkExpertFfnSuite(dev, fmt, ffnVariants, 10, 4, 512, 256, 0, 0)));
				await tick();
			}
			const passed = checks.filter((c) => c.pass).length;
			const worstErr = Math.max(0, ...checks.map((c) => c.maxAbsErr));
			log(`  ${passed}/${checks.length} GPU checks PASS | worst max|gpu-ref| = ${worstErr.toExponential(2)}`);
			for (const c of checks) {
				if (!c.pass || c.name.includes("1152x640") || c.name.includes("E12t8")) {
					log(`  ${c.pass ? "PASS" : "FAIL"} ${c.variant.padEnd(28)} ${c.name.padEnd(36)} err=${c.maxAbsErr.toExponential(2)} rms=${c.outputRms.toFixed(3)}`);
				}
			}
		}

		let tokenBench: MoeTokenBenchRow[] = [];
		if (!CHECK_ONLY) {
			log(`\n[3] Real-Shape 48-Visit Inkling 2 Mini MoE Benchmark (E=128 top-8, H=2304, inter=1152, expertSets=${EXPERT_SETS}, reps=${REPS}):`);
			tokenBench = await benchInkling48VisitMoE(dev, EXPERT_SETS, REPS);
			for (const r of tokenBench) {
				const tag = r.finiteNonZero ? "OK" : "INVALID";
				log(
					`  [${tag}] ${r.label.padEnd(56)} ${r.medianMs.toFixed(3).padStart(7)} ms (min ${r.minMs.toFixed(3)}) | ` +
					`${r.gbPerSec.toFixed(1).padStart(6)} GB/s | ${r.activeBytesMB.toFixed(0).padStart(4)} MB active | ` +
					`${r.dispatches.toString().padStart(3)} disp | rms=${r.outputRms.toFixed(3)}`,
				);
			}
		}

		const allPass = codec.pass && checks.every((c) => c.pass) && tokenBench.every((r) => r.finiteNonZero) && dev.errors.length === 0;
		log(`\nOVERALL: ${allPass ? "PASS" : "FAIL"} (gpuErrors=${dev.errors.length})`);

		const result = {
			ok: allPass,
			adapter: { vendor: dev.info.vendor, architecture: dev.info.architecture },
			subgroups: dev.subgroups,
			timestamps: dev.timestamps,
			gpuErrors: dev.errors,
			codec,
			checksPassed: checks.filter((c) => c.pass).length,
			checksTotal: checks.length,
			worstAbsErr: checks.length ? Math.max(...checks.map((c) => c.maxAbsErr)) : 0,
			checks,
			tokenBench,
		};
		(window as unknown as { benchResult: unknown }).benchResult = result;
		await fetch("./api/result", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify(result),
		}).catch(() => {});
	} catch (err) {
		const msg = err instanceof Error ? err.stack || err.message : String(err);
		log(`FATAL: ${msg}`);
		const result = { ok: false, error: msg };
		(window as unknown as { benchResult: unknown }).benchResult = result;
		await fetch("./api/result", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify(result),
		}).catch(() => {});
	} finally {
		dev?.device.destroy();
		running = false;
		if (runBtn) runBtn.disabled = false;
	}
}

runBtn?.addEventListener("click", () => { void main(); });
void main();
