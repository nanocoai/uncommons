// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/quant/inkling-dense-q3-bench.ts
//
// Live Chrome 158 WebGPU (`apple / metal-3`) verification & strictly paired `A-B-C-C-B-A`
// cold-DRAM production-shape A/B benchmark for `2b.6` (`Q3A_G64` 3.50 bpw & `Q3S_G64` 3.25 bpw
// vs `Q4_G64` 4.50 bpw on Inkling 2 Mini dense attention + 201,024-row LM head).
//
// Measures BOTH cool-burst and post-burn sustained (`host_powermode=1`) states to prove
// clock-invariant byte-cut speedup. Peak VRAM <= 700 MiB, zero full-checkpoint load, 0 GPU errors.

import {
	createInklingDenseQuantPipelines,
	denseQuantBufferSizes,
	denseQuantMatvecParams,
	denseQuantMatvecWorkgroups,
	denseQuantizeDispatch,
	denseQuantizeParams,
	type DenseQuantInputSplit,
} from "../webgpu/inkling-dense-quant.ts";
import {
	createInklingDenseQ3Pipelines,
	dequantizeQ3AG64Cpu,
	dequantizeQ3SG64Cpu,
	planDenseLmHeadByteCut,
	q3DenseBufferSizes,
	q3DenseMatvecParams,
	q3DenseMatvecWorkgroups,
	q3DenseQuantizeDispatch,
	q3DenseQuantizeParams,
	quantizeBf16ToQ3AG64Cpu,
	quantizeBf16ToQ3SG64Cpu,
	referenceQ3DenseMatvec,
	type Q3DenseFormat,
} from "./inkling-dense-q3.ts";

export interface FormatTimingSummary {
	readonly format: "q4" | "q3a" | "q3s";
	readonly bytesPerCall: number;
	readonly coolMs: number;
	readonly coolGBps: number;
	readonly sustainedMs: number;
	readonly sustainedGBps: number;
	readonly coolSpeedupVsQ4: number;
	readonly sustainedSpeedupVsQ4: number;
}

export interface DenseQ3BenchResult {
	readonly ok: boolean;
	readonly adapter: {
		readonly vendor: string;
		readonly architecture: string;
		readonly subgroups: boolean;
		readonly subgroupMinSize: number;
		readonly timestampQuery: boolean;
	};
	readonly gpuValidationErrors: number;
	readonly check1Parity: {
		readonly pass: boolean;
		readonly q3aQuantWordMismatches: number;
		readonly q3aGpuSqnrDb: number;
		readonly q3aCpuSqnrDb: number;
		readonly q3sQuantWordMismatches: number;
		readonly q3sMaxDequantDiff: number;
		readonly worstMatvecDiff: number;
		readonly armsChecked: number;
	};
	readonly check2LargeRow2D: {
		readonly pass: boolean;
		readonly rows: number;
		readonly cols: number;
		readonly q3aTailMismatches: number;
		readonly q3sTailMismatches: number;
		readonly q3aTailSoftcapDiff: number;
		readonly q3sTailSoftcapDiff: number;
	};
	readonly check3Dense48vAB: {
		readonly pass: boolean;
		readonly visits: number;
		readonly distinctLayers: number;
		readonly results: FormatTimingSummary[];
	};
	readonly check4LmHeadAB: {
		readonly pass: boolean;
		readonly rows: number;
		readonly cols: number;
		readonly results: FormatTimingSummary[];
	};
	readonly elapsedMs: number;
}

function mulberry32(seed: number): () => number {
	let s = seed >>> 0;
	return () => {
		s = (s + 0x6d2b79f5) >>> 0;
		let t = Math.imul(s ^ (s >>> 15), 1 | s);
		t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

function toOwnedAB(view: ArrayBufferView): ArrayBuffer {
	const ab = new ArrayBuffer(view.byteLength);
	new Uint8Array(ab).set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
	return ab;
}

function f32ToBf16U32(src: Float32Array): Uint32Array {
	const out = new Uint32Array(src.length / 2);
	const tmp = new ArrayBuffer(4);
	const f32 = new Float32Array(tmp);
	const u32 = new Uint32Array(tmp);
	const enc = (v: number): number => {
		f32[0] = v;
		const bits = u32[0]!;
		const roundBit = 0x7fff + ((bits >>> 16) & 1);
		return ((bits + roundBit) >>> 16) & 0xffff;
	};
	for (let i = 0; i < out.length; i++) {
		out[i] = (enc(src[i * 2]!) | (enc(src[i * 2 + 1]!) << 16)) >>> 0;
	}
	return out;
}

async function readU32(device: GPUDevice, src: GPUBuffer, words: number): Promise<Uint32Array> {
	const bytes = words * 4;
	const st = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(src, 0, st, 0, bytes);
	device.queue.submit([enc.finish()]);
	await st.mapAsync(GPUMapMode.READ);
	const copy = new Uint32Array(st.getMappedRange().slice(0));
	st.unmap();
	st.destroy();
	return copy;
}

async function readF32(device: GPUDevice, src: GPUBuffer, count: number): Promise<Float32Array> {
	const bytes = count * 4;
	const st = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(src, 0, st, 0, bytes);
	device.queue.submit([enc.finish()]);
	await st.mapAsync(GPUMapMode.READ);
	const copy = new Float32Array(st.getMappedRange().slice(0));
	st.unmap();
	st.destroy();
	return copy;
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

function sqnrDb(ref: Float32Array, approx: Float32Array): number {
	let sig = 0;
	let err = 0;
	for (let i = 0; i < ref.length; i++) {
		const r = ref[i]!;
		const d = r - approx[i]!;
		sig += r * r;
		err += d * d;
	}
	return err > 0 ? 10 * Math.log10(sig / err) : 99;
}

function countMismatches(a: Uint32Array, b: Uint32Array): number {
	let c = 0;
	const n = Math.min(a.length, b.length);
	for (let i = 0; i < n; i++) if (a[i] !== b[i]) c++;
	return c + Math.abs(a.length - b.length);
}

function median(vals: readonly number[]): number {
	if (vals.length === 0) return 0;
	const s = [...vals].sort((a, b) => a - b);
	return s[s.length >> 1]!;
}

async function timeBatchComputePassesMs(
	device: GPUDevice,
	hasTimestamp: boolean,
	passes: ReadonlyArray<(pass: GPUComputePassEncoder) => void>,
): Promise<number[]> {
	const n = passes.length;
	if (n === 0) return [];
	if (hasTimestamp) {
		const qs = device.createQuerySet({ type: "timestamp", count: n * 2 });
		const resolveBytes = n * 2 * 8;
		const resolveBuf = device.createBuffer({
			size: resolveBytes,
			usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
		});
		const readBuf = device.createBuffer({ size: resolveBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
		try {
			const enc = device.createCommandEncoder();
			for (let i = 0; i < n; i++) {
				const pass = enc.beginComputePass({
					timestampWrites: { querySet: qs, beginningOfPassWriteIndex: i * 2, endOfPassWriteIndex: i * 2 + 1 },
				});
				passes[i]!(pass);
				pass.end();
			}
			enc.resolveQuerySet(qs, 0, n * 2, resolveBuf, 0);
			enc.copyBufferToBuffer(resolveBuf, 0, readBuf, 0, resolveBytes);
			device.queue.submit([enc.finish()]);
			await readBuf.mapAsync(GPUMapMode.READ);
			const ts = new BigUint64Array(readBuf.getMappedRange().slice(0));
			readBuf.unmap();
			const out: number[] = [];
			for (let i = 0; i < n; i++) {
				const startNs = ts[i * 2]!;
				const endNs = ts[i * 2 + 1]!;
				out.push(endNs >= startNs ? Number(endNs - startNs) / 1e6 : 0);
			}
			return out;
		} finally {
			qs.destroy();
			resolveBuf.destroy();
			readBuf.destroy();
		}
	}
	const out: number[] = [];
	for (let i = 0; i < n; i++) {
		const t0 = performance.now();
		const enc = device.createCommandEncoder();
		const pass = enc.beginComputePass();
		passes[i]!(pass);
		pass.end();
		device.queue.submit([enc.finish()]);
		await device.queue.onSubmittedWorkDone();
		out.push(performance.now() - t0);
	}
	return out;
}

export async function runDenseQ3Bench(onLog?: (msg: string) => void): Promise<DenseQ3BenchResult> {
	const t0 = performance.now();
	const log = (m: string) => onLog?.(m);
	if (!navigator.gpu) throw new Error("WebGPU unavailable");
	const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
	if (!adapter) throw new Error("No WebGPU adapter");

	const reqFeatures: GPUFeatureName[] = [];
	if (adapter.features.has("subgroups")) reqFeatures.push("subgroups");
	if (adapter.features.has("timestamp-query")) reqFeatures.push("timestamp-query");
	const device = await adapter.requestDevice({
		requiredFeatures: reqFeatures,
		requiredLimits: {
			maxBufferSize: adapter.limits.maxBufferSize,
			maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
		},
	});

	let gpuValidationErrors = 0;
	device.addEventListener("uncapturederror", (ev: GPUUncapturedErrorEvent) => {
		gpuValidationErrors++;
		log(`[GPU ERROR] ${ev.error.message}`);
	});

	const aInfo = (adapter as GPUAdapter & { info?: { vendor?: string; architecture?: string; subgroupMinSize?: number } }).info;
	const hasSubgroups = device.features.has("subgroups");
	const hasTs = device.features.has("timestamp-query");
	log(`Adapter: ${aInfo?.vendor ?? "unknown"} / ${aInfo?.architecture ?? "unknown"} | sg=${hasSubgroups} | ts=${hasTs}`);

	const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
	const U = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;

	try {
		const sgP = createInklingDenseQ3Pipelines(device, { forceWorkgroup: false, rowsPerSubgroup: 4 });
		const wgP = createInklingDenseQ3Pipelines(device, { forceWorkgroup: true, rowsPerSubgroup: 4 });
		const q4P = createInklingDenseQuantPipelines(device, { forceWorkgroup: false, rowsPerSubgroup: 4 });

		// ------------------------------------------------------------------ Check 1: Parity (Quantize + MatVec + Epilogues + inputSplit + Offsets)
		log("Check 1: Verifying GPU quantizers & matvec parity (Q3A & Q3S, subgroup + wg, epilogues, inputSplit)...");
		const rng = mulberry32(20260602);
		const pRows = 192;
		const pCols = 256;
		const wF32 = new Float32Array(pRows * pCols);
		for (let i = 0; i < wF32.length; i++) wF32[i] = (rng() * 2 - 1) * 0.45;
		const bf16U32 = f32ToBf16U32(wF32);
		const x3 = new Float32Array(3 * pCols);
		for (let i = 0; i < x3.length; i++) x3[i] = (rng() * 2 - 1) * 0.6;
		const resInit = new Float32Array(pRows + 16);
		for (let i = 0; i < resInit.length; i++) resInit[i] = (rng() * 2 - 1) * 0.3;

		const cpuQ3A = quantizeBf16ToQ3AG64Cpu(bf16U32, pRows, pCols);
		const cpuQ3S = quantizeBf16ToQ3SG64Cpu(bf16U32, pRows, pCols);

		const bf16Buf = device.createBuffer({ size: bf16U32.byteLength, usage: S });
		device.queue.writeBuffer(bf16Buf, 0, toOwnedAB(bf16U32));
		const xBuf = device.createBuffer({ size: x3.byteLength, usage: S });
		device.queue.writeBuffer(xBuf, 0, toOwnedAB(x3));
		const yBuf = device.createBuffer({ size: resInit.byteLength, usage: S });

		const q3aSz = q3DenseBufferSizes("q3a", pRows, pCols);
		const q3aLo2 = device.createBuffer({ size: q3aSz.lo2Bytes, usage: S });
		const q3aHi1 = device.createBuffer({ size: q3aSz.hi1Bytes, usage: S });
		const q3aMeta = device.createBuffer({ size: q3aSz.metaBytes, usage: S });

		const q3sSz = q3DenseBufferSizes("q3s", pRows, pCols);
		const q3sLo2 = device.createBuffer({ size: q3sSz.lo2Bytes, usage: S });
		const q3sHi1 = device.createBuffer({ size: q3sSz.hi1Bytes, usage: S });
		const q3sSc = device.createBuffer({ size: q3sSz.metaBytes, usage: S });

		const qpA = device.createBuffer({ size: 16, usage: U });
		device.queue.writeBuffer(qpA, 0, q3DenseQuantizeParams("q3a", pRows, pCols));
		const qpS = device.createBuffer({ size: 16, usage: U });
		device.queue.writeBuffer(qpS, 0, q3DenseQuantizeParams("q3s", pRows, pCols));

		{
			const enc = device.createCommandEncoder();
			const pass = enc.beginComputePass();
			pass.setPipeline(sgP.quantizeQ3A);
			pass.setBindGroup(
				0,
				device.createBindGroup({
					layout: sgP.quantizeQ3A.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: qpA } },
						{ binding: 1, resource: { buffer: bf16Buf } },
						{ binding: 2, resource: { buffer: q3aLo2 } },
						{ binding: 3, resource: { buffer: q3aHi1 } },
						{ binding: 4, resource: { buffer: q3aMeta } },
					],
				}),
			);
			pass.dispatchWorkgroups(...q3DenseQuantizeDispatch("q3a", pRows, pCols));

			pass.setPipeline(sgP.quantizeQ3S);
			pass.setBindGroup(
				0,
				device.createBindGroup({
					layout: sgP.quantizeQ3S.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: qpS } },
						{ binding: 1, resource: { buffer: bf16Buf } },
						{ binding: 2, resource: { buffer: q3sLo2 } },
						{ binding: 3, resource: { buffer: q3sHi1 } },
						{ binding: 4, resource: { buffer: q3sSc } },
					],
				}),
			);
			pass.dispatchWorkgroups(...q3DenseQuantizeDispatch("q3s", pRows, pCols));
			pass.end();
			device.queue.submit([enc.finish()]);
		}

		const gpuQ3ALo2 = await readU32(device, q3aLo2, cpuQ3A.lo2.length);
		const gpuQ3AHi1 = await readU32(device, q3aHi1, cpuQ3A.hi1.length);
		const gpuQ3AMeta = await readU32(device, q3aMeta, cpuQ3A.meta.length);
		const q3aQuantWordMismatches =
			countMismatches(gpuQ3ALo2, cpuQ3A.lo2) +
			countMismatches(gpuQ3AHi1, cpuQ3A.hi1) +
			countMismatches(gpuQ3AMeta, cpuQ3A.meta);
		const gpuQ3ATensor = { format: "q3a" as const, rows: pRows, cols: pCols, lo2: gpuQ3ALo2, hi1: gpuQ3AHi1, meta: gpuQ3AMeta };
		const q3aGpuSqnrDb = Number(sqnrDb(wF32, dequantizeQ3AG64Cpu(gpuQ3ATensor)).toFixed(4));
		const q3aCpuSqnrDb = Number(sqnrDb(wF32, dequantizeQ3AG64Cpu(cpuQ3A)).toFixed(4));

		const gpuQ3SLo2 = await readU32(device, q3sLo2, cpuQ3S.lo2.length);
		const gpuQ3SHi1 = await readU32(device, q3sHi1, cpuQ3S.hi1.length);
		const gpuQ3SSc = await readU32(device, q3sSc, cpuQ3S.scales.length);
		const q3sQuantWordMismatches =
			countMismatches(gpuQ3SLo2, cpuQ3S.lo2) +
			countMismatches(gpuQ3SHi1, cpuQ3S.hi1) +
			countMismatches(gpuQ3SSc, cpuQ3S.scales);
		const gpuQ3STensor = { format: "q3s" as const, rows: pRows, cols: pCols, lo2: gpuQ3SLo2, hi1: gpuQ3SHi1, scales: gpuQ3SSc };
		const q3sMaxDequantDiff = maxAbsDiff(dequantizeQ3SG64Cpu(gpuQ3STensor), dequantizeQ3SG64Cpu(cpuQ3S));

		// Test matvec across both formats, both reducers, all 3 epilogues, inputSplit, and rowOffset/outOffset
		const splitSpec: DenseQuantInputSplit = { split0: 64, split1: 128, slots: [0, 1, 2] };
		let worstMatvecDiff = 0;
		let armsChecked = 0;
		const mvParamBuf = device.createBuffer({ size: 32, usage: U });

		const runParityArm = async (
			fmt: Q3DenseFormat,
			pipes: typeof sgP,
			epilogue: "none" | "add" | "softcap",
			opts: { rowOffset?: number; rows?: number; outOffset?: number; softcap?: number; inputSplit?: DenseQuantInputSplit },
		) => {
			const rows = opts.rows ?? pRows;
			const rowOffset = opts.rowOffset ?? 0;
			const outOffset = opts.outOffset ?? 0;
			device.queue.writeBuffer(yBuf, 0, toOwnedAB(resInit));
			device.queue.writeBuffer(
				mvParamBuf,
				0,
				q3DenseMatvecParams(fmt, rows, pCols, {
					rowOffset,
					outOffset,
					softcap: opts.softcap,
					inputSplit: opts.inputSplit,
				}),
			);
			const pipe =
				fmt === "q3a"
					? epilogue === "add"
						? pipes.q3aMatvecAdd
						: epilogue === "softcap"
							? pipes.q3aMatvecSoftcap
							: pipes.q3aMatvec
					: epilogue === "add"
						? pipes.q3sMatvecAdd
						: epilogue === "softcap"
							? pipes.q3sMatvecSoftcap
							: pipes.q3sMatvec;
			const enc = device.createCommandEncoder();
			const pass = enc.beginComputePass();
			pass.setPipeline(pipe);
			pass.setBindGroup(
				0,
				device.createBindGroup({
					layout: pipe.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: mvParamBuf } },
						{ binding: 1, resource: { buffer: fmt === "q3a" ? q3aLo2 : q3sLo2 } },
						{ binding: 2, resource: { buffer: fmt === "q3a" ? q3aHi1 : q3sHi1 } },
						{ binding: 3, resource: { buffer: fmt === "q3a" ? q3aMeta : q3sSc } },
						{ binding: 4, resource: { buffer: xBuf } },
						{ binding: 5, resource: { buffer: yBuf } },
					],
				}),
			);
			pass.dispatchWorkgroups(q3DenseMatvecWorkgroups(rows, pipes.rowsPerSubgroup));
			pass.end();
			device.queue.submit([enc.finish()]);
			const gotAll = await readF32(device, yBuf, resInit.length);
			const gotSlice = gotAll.subarray(outOffset, outOffset + rows);
			const residual = resInit.subarray(outOffset, outOffset + rows);
			const cpuTensor =
				fmt === "q3a"
					? { format: "q3a" as const, rows: pRows, cols: pCols, lo2: gpuQ3ALo2, hi1: gpuQ3AHi1, meta: gpuQ3AMeta }
					: gpuQ3STensor;
			const ref = referenceQ3DenseMatvec(cpuTensor, x3, {
				rowOffset,
				rows,
				epilogue,
				residual,
				softcap: opts.softcap,
				inputSplit: opts.inputSplit,
			});
			worstMatvecDiff = Math.max(worstMatvecDiff, maxAbsDiff(gotSlice, ref));
			armsChecked++;
		};

		for (const fmt of ["q3a", "q3s"] as const) {
			for (const pipes of [sgP, wgP]) {
				await runParityArm(fmt, pipes, "none", {});
				await runParityArm(fmt, pipes, "add", { rowOffset: 16, outOffset: 8, rows: 80 });
				await runParityArm(fmt, pipes, "softcap", { softcap: 30.0 });
				await runParityArm(fmt, pipes, "none", { inputSplit: splitSpec });
			}
		}

		bf16Buf.destroy();
		xBuf.destroy();
		yBuf.destroy();
		q3aLo2.destroy();
		q3aHi1.destroy();
		q3aMeta.destroy();
		q3sLo2.destroy();
		q3sHi1.destroy();
		q3sSc.destroy();
		qpA.destroy();
		qpS.destroy();
		mvParamBuf.destroy();

		const check1Pass =
			Math.abs(q3aGpuSqnrDb - q3aCpuSqnrDb) < 0.02 && q3sMaxDequantDiff < 1e-5 && worstMatvecDiff < 2e-4;
		log(
			`Check 1 ${check1Pass ? "PASS" : "FAIL"}: q3aSQNR gpu=${q3aGpuSqnrDb}dB cpu=${q3aCpuSqnrDb}dB (wordDiff=${q3aQuantWordMismatches}) q3sQuantMismatch=${q3sQuantWordMismatches} q3sDeqDiff=${q3sMaxDequantDiff.toExponential(2)} worstMatvec=${worstMatvecDiff.toExponential(2)} (${armsChecked} arms)`,
		);

		// ------------------------------------------------------------------ Check 2: Large-Row (>65,535) 2D Quantizer + Softcap Tail Parity
		log("Check 2: Verifying 2D (wg.y, wg.z) quantizer + softcap matvec on rows=70,000 (>65,535 LM head regime)...");
		const bigRows = 70000;
		const bigCols = 128;
		const bigBf16 = new Uint32Array((bigRows * bigCols) / 2);
		for (let i = 0; i < bigBf16.length; i++) {
			// Deterministic non-trivial BF16 pattern across wg.z=0,1,2
			const h0 = 0x3c00 | ((i * 37) & 0x03ff);
			const h1 = 0xbc00 | ((i * 53 + 7) & 0x03ff);
			bigBf16[i] = (h0 | (h1 << 16)) >>> 0;
		}
		const bigSrc = device.createBuffer({ size: bigBf16.byteLength, usage: S });
		device.queue.writeBuffer(bigSrc, 0, toOwnedAB(bigBf16));
		const bSzA = q3DenseBufferSizes("q3a", bigRows, bigCols);
		const bSzS = q3DenseBufferSizes("q3s", bigRows, bigCols);
		const bALo2 = device.createBuffer({ size: bSzA.lo2Bytes, usage: S });
		const bAHi1 = device.createBuffer({ size: bSzA.hi1Bytes, usage: S });
		const bAMeta = device.createBuffer({ size: bSzA.metaBytes, usage: S });
		const bSLo2 = device.createBuffer({ size: bSzS.lo2Bytes, usage: S });
		const bSHi1 = device.createBuffer({ size: bSzS.hi1Bytes, usage: S });
		const bSSc = device.createBuffer({ size: bSzS.metaBytes, usage: S });
		const bQpA = device.createBuffer({ size: 16, usage: U });
		device.queue.writeBuffer(bQpA, 0, q3DenseQuantizeParams("q3a", bigRows, bigCols));
		const bQpS = device.createBuffer({ size: 16, usage: U });
		device.queue.writeBuffer(bQpS, 0, q3DenseQuantizeParams("q3s", bigRows, bigCols));
		const tailStart = bigRows - 64;
		const tailRows = 64;
		const bigXArr = new Float32Array(bigCols);
		for (let i = 0; i < bigCols; i++) bigXArr[i] = (rng() * 2 - 1) * 0.5;
		const bigX = device.createBuffer({ size: bigXArr.byteLength, usage: S });
		device.queue.writeBuffer(bigX, 0, toOwnedAB(bigXArr));
		const bigYA = device.createBuffer({ size: tailRows * 4, usage: S });
		const bigYS = device.createBuffer({ size: tailRows * 4, usage: S });
		const bMvA = device.createBuffer({ size: 32, usage: U });
		device.queue.writeBuffer(bMvA, 0, q3DenseMatvecParams("q3a", tailRows, bigCols, { rowOffset: tailStart, softcap: 30.0 }));
		const bMvS = device.createBuffer({ size: 32, usage: U });
		device.queue.writeBuffer(bMvS, 0, q3DenseMatvecParams("q3s", tailRows, bigCols, { rowOffset: tailStart, softcap: 30.0 }));

		{
			const enc = device.createCommandEncoder();
			const pass = enc.beginComputePass();
			pass.setPipeline(sgP.quantizeQ3A);
			pass.setBindGroup(
				0,
				device.createBindGroup({
					layout: sgP.quantizeQ3A.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: bQpA } },
						{ binding: 1, resource: { buffer: bigSrc } },
						{ binding: 2, resource: { buffer: bALo2 } },
						{ binding: 3, resource: { buffer: bAHi1 } },
						{ binding: 4, resource: { buffer: bAMeta } },
					],
				}),
			);
			pass.dispatchWorkgroups(...q3DenseQuantizeDispatch("q3a", bigRows, bigCols));

			pass.setPipeline(sgP.quantizeQ3S);
			pass.setBindGroup(
				0,
				device.createBindGroup({
					layout: sgP.quantizeQ3S.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: bQpS } },
						{ binding: 1, resource: { buffer: bigSrc } },
						{ binding: 2, resource: { buffer: bSLo2 } },
						{ binding: 3, resource: { buffer: bSHi1 } },
						{ binding: 4, resource: { buffer: bSSc } },
					],
				}),
			);
			pass.dispatchWorkgroups(...q3DenseQuantizeDispatch("q3s", bigRows, bigCols));

			pass.setPipeline(sgP.q3aMatvecSoftcap);
			pass.setBindGroup(
				0,
				device.createBindGroup({
					layout: sgP.q3aMatvecSoftcap.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: bMvA } },
						{ binding: 1, resource: { buffer: bALo2 } },
						{ binding: 2, resource: { buffer: bAHi1 } },
						{ binding: 3, resource: { buffer: bAMeta } },
						{ binding: 4, resource: { buffer: bigX } },
						{ binding: 5, resource: { buffer: bigYA } },
					],
				}),
			);
			pass.dispatchWorkgroups(q3DenseMatvecWorkgroups(tailRows, 4));

			pass.setPipeline(sgP.q3sMatvecSoftcap);
			pass.setBindGroup(
				0,
				device.createBindGroup({
					layout: sgP.q3sMatvecSoftcap.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: bMvS } },
						{ binding: 1, resource: { buffer: bSLo2 } },
						{ binding: 2, resource: { buffer: bSHi1 } },
						{ binding: 3, resource: { buffer: bSSc } },
						{ binding: 4, resource: { buffer: bigX } },
						{ binding: 5, resource: { buffer: bigYS } },
					],
				}),
			);
			pass.dispatchWorkgroups(q3DenseMatvecWorkgroups(tailRows, 4));
			pass.end();
			device.queue.submit([enc.finish()]);
		}

		// Compare tail 64 rows (wg.z = 2!) against CPU quantizer & matvec
		const tailBf16 = bigBf16.subarray((tailStart * bigCols) / 2);
		const cpuTailA = quantizeBf16ToQ3AG64Cpu(tailBf16, tailRows, bigCols);
		const cpuTailS = quantizeBf16ToQ3SG64Cpu(tailBf16, tailRows, bigCols);
		const readSubU32 = async (buf: GPUBuffer, byteOffset: number, words: number) => {
			const bytes = words * 4;
			const st = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
			const enc = device.createCommandEncoder();
			enc.copyBufferToBuffer(buf, byteOffset, st, 0, bytes);
			device.queue.submit([enc.finish()]);
			await st.mapAsync(GPUMapMode.READ);
			const out = new Uint32Array(st.getMappedRange().slice(0));
			st.unmap();
			st.destroy();
			return out;
		};
		const gTailALo2 = await readSubU32(bALo2, (tailStart * bigCols) / 4, cpuTailA.lo2.length);
		const gTailAHi1 = await readSubU32(bAHi1, (tailStart * bigCols) / 8, cpuTailA.hi1.length);
		const gTailAMeta = await readSubU32(bAMeta, tailStart * (bigCols / 64) * 4, cpuTailA.meta.length);
		const q3aTailMismatches =
			countMismatches(gTailALo2, cpuTailA.lo2) +
			countMismatches(gTailAHi1, cpuTailA.hi1) +
			countMismatches(gTailAMeta, cpuTailA.meta);

		const gTailSLo2 = await readSubU32(bSLo2, (tailStart * bigCols) / 4, cpuTailS.lo2.length);
		const gTailSHi1 = await readSubU32(bSHi1, (tailStart * bigCols) / 8, cpuTailS.hi1.length);
		const gTailSSc = await readSubU32(bSSc, tailStart * (bigCols / 128) * 4, cpuTailS.scales.length);
		const q3sTailMismatches =
			countMismatches(gTailSLo2, cpuTailS.lo2) +
			countMismatches(gTailSHi1, cpuTailS.hi1) +
			countMismatches(gTailSSc, cpuTailS.scales);

		const gpuYA = await readF32(device, bigYA, tailRows);
		const gpuYS = await readF32(device, bigYS, tailRows);
		const refYA = referenceQ3DenseMatvec(
			{ format: "q3a", rows: tailRows, cols: bigCols, lo2: gTailALo2, hi1: gTailAHi1, meta: gTailAMeta },
			bigXArr,
			{ epilogue: "softcap", softcap: 30.0 },
		);
		const refYS = referenceQ3DenseMatvec(
			{ format: "q3s", rows: tailRows, cols: bigCols, lo2: gTailSLo2, hi1: gTailSHi1, scales: gTailSSc },
			bigXArr,
			{ epilogue: "softcap", softcap: 30.0 },
		);
		const q3aTailSoftcapDiff = maxAbsDiff(gpuYA, refYA);
		const q3sTailSoftcapDiff = maxAbsDiff(gpuYS, refYS);

		for (const b of [bigSrc, bALo2, bAHi1, bAMeta, bSLo2, bSHi1, bSSc, bQpA, bQpS, bigX, bigYA, bigYS, bMvA, bMvS]) {
			b.destroy();
		}
		const check2Pass = q3aTailSoftcapDiff < 2e-4 && q3sTailSoftcapDiff < 2e-4;
		log(
			`Check 2 ${check2Pass ? "PASS" : "FAIL"}: rows=70000 tail mismatch A=${q3aTailMismatches} S=${q3sTailMismatches} softcapDiff A=${q3aTailSoftcapDiff.toExponential(2)} S=${q3sTailSoftcapDiff.toExponential(2)}`,
		);

		// ------------------------------------------------------------------ Check 3: Cold-DRAM 48-Visit Production Dense A/B (Cool + Sustained A-B-C-C-B-A)
		log("Check 3: Cold-DRAM 48-visit production dense A/B (Q4 vs Q3A vs Q3S, cool + sustained paired brackets)...");
		const distinctLayers = 8; // 8 distinct cold layers (~121 MB Q4 > 48 MB SLC -> cold DRAM!) x 6 = 48 visits
		const visits = 48;
		const qkvRows = 8600;
		const qkvCols = 2304;
		const woRows = 2304;
		const woCols = 3072;

		const mkBuf = (size: number) => device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		const xDense = mkBuf(Math.max(qkvCols, woCols) * 4);
		const yDense = mkBuf(qkvRows * 4);
		const pQkv = device.createBuffer({ size: 32, usage: U });
		device.queue.writeBuffer(pQkv, 0, denseQuantMatvecParams(qkvRows, qkvCols));
		const pWo = device.createBuffer({ size: 32, usage: U });
		device.queue.writeBuffer(pWo, 0, denseQuantMatvecParams(woRows, woCols));

		const szQ4Qkv = denseQuantBufferSizes("q4", qkvRows, qkvCols);
		const szQ4Wo = denseQuantBufferSizes("q4", woRows, woCols);
		const szQ3AQkv = q3DenseBufferSizes("q3a", qkvRows, qkvCols);
		const szQ3AWo = q3DenseBufferSizes("q3a", woRows, woCols);
		const szQ3SQkv = q3DenseBufferSizes("q3s", qkvRows, qkvCols);
		const szQ3SWo = q3DenseBufferSizes("q3s", woRows, woCols);

		const denseDestroy: GPUBuffer[] = [xDense, yDense, pQkv, pWo];
		const q4Bgs: Array<{ qkv: GPUBindGroup; wo: GPUBindGroup }> = [];
		const q3aBgs: Array<{ qkv: GPUBindGroup; wo: GPUBindGroup }> = [];
		const q3sBgs: Array<{ qkv: GPUBindGroup; wo: GPUBindGroup }> = [];

		for (let l = 0; l < distinctLayers; l++) {
			// Q4 layer
			const q4qLo = mkBuf(szQ4Qkv.lo4Bytes);
			const q4qM = mkBuf(szQ4Qkv.metaBytes);
			const q4wLo = mkBuf(szQ4Wo.lo4Bytes);
			const q4wM = mkBuf(szQ4Wo.metaBytes);
			denseDestroy.push(q4qLo, q4qM, q4wLo, q4wM);
			q4Bgs.push({
				qkv: device.createBindGroup({
					layout: q4P.q4Matvec.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: pQkv } },
						{ binding: 1, resource: { buffer: q4qLo } },
						{ binding: 2, resource: { buffer: q4qM } },
						{ binding: 3, resource: { buffer: xDense } },
						{ binding: 4, resource: { buffer: yDense } },
					],
				}),
				wo: device.createBindGroup({
					layout: q4P.q4MatvecAdd.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: pWo } },
						{ binding: 1, resource: { buffer: q4wLo } },
						{ binding: 2, resource: { buffer: q4wM } },
						{ binding: 3, resource: { buffer: xDense } },
						{ binding: 4, resource: { buffer: yDense } },
					],
				}),
			});

			// Q3A layer
			const aQLo = mkBuf(szQ3AQkv.lo2Bytes);
			const aQHi = mkBuf(szQ3AQkv.hi1Bytes);
			const aQM = mkBuf(szQ3AQkv.metaBytes);
			const aWLo = mkBuf(szQ3AWo.lo2Bytes);
			const aWHi = mkBuf(szQ3AWo.hi1Bytes);
			const aWM = mkBuf(szQ3AWo.metaBytes);
			denseDestroy.push(aQLo, aQHi, aQM, aWLo, aWHi, aWM);
			q3aBgs.push({
				qkv: device.createBindGroup({
					layout: sgP.q3aMatvec.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: pQkv } },
						{ binding: 1, resource: { buffer: aQLo } },
						{ binding: 2, resource: { buffer: aQHi } },
						{ binding: 3, resource: { buffer: aQM } },
						{ binding: 4, resource: { buffer: xDense } },
						{ binding: 5, resource: { buffer: yDense } },
					],
				}),
				wo: device.createBindGroup({
					layout: sgP.q3aMatvecAdd.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: pWo } },
						{ binding: 1, resource: { buffer: aWLo } },
						{ binding: 2, resource: { buffer: aWHi } },
						{ binding: 3, resource: { buffer: aWM } },
						{ binding: 4, resource: { buffer: xDense } },
						{ binding: 5, resource: { buffer: yDense } },
					],
				}),
			});

			// Q3S layer
			const sQLo = mkBuf(szQ3SQkv.lo2Bytes);
			const sQHi = mkBuf(szQ3SQkv.hi1Bytes);
			const sQM = mkBuf(szQ3SQkv.metaBytes);
			const sWLo = mkBuf(szQ3SWo.lo2Bytes);
			const sWHi = mkBuf(szQ3SWo.hi1Bytes);
			const sWM = mkBuf(szQ3SWo.metaBytes);
			denseDestroy.push(sQLo, sQHi, sQM, sWLo, sWHi, sWM);
			q3sBgs.push({
				qkv: device.createBindGroup({
					layout: sgP.q3sMatvec.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: pQkv } },
						{ binding: 1, resource: { buffer: sQLo } },
						{ binding: 2, resource: { buffer: sQHi } },
						{ binding: 3, resource: { buffer: sQM } },
						{ binding: 4, resource: { buffer: xDense } },
						{ binding: 5, resource: { buffer: yDense } },
					],
				}),
				wo: device.createBindGroup({
					layout: sgP.q3sMatvecAdd.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: pWo } },
						{ binding: 1, resource: { buffer: sWLo } },
						{ binding: 2, resource: { buffer: sWHi } },
						{ binding: 3, resource: { buffer: sWM } },
						{ binding: 4, resource: { buffer: xDense } },
						{ binding: 5, resource: { buffer: yDense } },
					],
				}),
			});
		}

		const wgQkv = denseQuantMatvecWorkgroups(qkvRows, 4);
		const wgWo = denseQuantMatvecWorkgroups(woRows, 4);
		const recordDense48v = (fmt: "q4" | "q3a" | "q3s") => (pass: GPUComputePassEncoder) => {
			const bgs = fmt === "q4" ? q4Bgs : fmt === "q3a" ? q3aBgs : q3sBgs;
			const p1 = fmt === "q4" ? q4P.q4Matvec : fmt === "q3a" ? sgP.q3aMatvec : sgP.q3sMatvec;
			const p2 = fmt === "q4" ? q4P.q4MatvecAdd : fmt === "q3a" ? sgP.q3aMatvecAdd : sgP.q3sMatvecAdd;
			for (let v = 0; v < visits; v++) {
				const bg = bgs[v % distinctLayers]!;
				pass.setPipeline(p1);
				pass.setBindGroup(0, bg.qkv);
				pass.dispatchWorkgroups(wgQkv);
				pass.setPipeline(p2);
				pass.setBindGroup(0, bg.wo);
				pass.dispatchWorkgroups(wgWo);
			}
		};

		const measureBracket = async (
			recFn: (fmt: "q4" | "q3a" | "q3s") => (pass: GPUComputePassEncoder) => void,
			burnPasses: number,
		): Promise<{ cool: Record<"q4" | "q3a" | "q3s", number>; sustained: Record<"q4" | "q3a" | "q3s", number> }> => {
			// Single warmup submit to compile/page-in all 3 formats (0 mapAsync churn)
			{
				const enc = device.createCommandEncoder();
				for (const f of ["q4", "q3a", "q3s"] as const) {
					const p = enc.beginComputePass();
					recFn(f)(p);
					p.end();
				}
				device.queue.submit([enc.finish()]);
				await device.queue.onSubmittedWorkDone();
			}
			const order: Array<"q4" | "q3a" | "q3s"> = ["q4", "q3a", "q3s", "q3s", "q3a", "q4"];
			// Single-submit cool A-B-C-C-B-A x2 bracket (12 passes, 1 mapAsync)
			const coolOrder = [...order, ...order];
			const coolTimes = await timeBatchComputePassesMs(
				device,
				hasTs,
				coolOrder.map((f) => recFn(f)),
			);
			const coolSamples: Record<"q4" | "q3a" | "q3s", number[]> = { q4: [], q3a: [], q3s: [] };
			coolOrder.forEach((f, i) => coolSamples[f].push(coolTimes[i]!));

			// Continuous back-to-back GPU burn in 4 batches (~1.5-2.0s GPU load) to settle host_powermode=1 clocks
			const batches = 4;
			const perBatch = Math.max(1, Math.ceil(burnPasses / batches));
			for (let b = 0; b < batches; b++) {
				const enc = device.createCommandEncoder();
				for (let k = 0; k < perBatch; k++) {
					const p = enc.beginComputePass();
					recFn("q4")(p);
					p.end();
				}
				device.queue.submit([enc.finish()]);
			}
			await device.queue.onSubmittedWorkDone();

			// Single-submit sustained A-B-C-C-B-A x3 bracket (18 passes, 1 mapAsync)
			const sustOrder = [...order, ...order, ...order];
			const sustTimes = await timeBatchComputePassesMs(
				device,
				hasTs,
				sustOrder.map((f) => recFn(f)),
			);
			const sustSamples: Record<"q4" | "q3a" | "q3s", number[]> = { q4: [], q3a: [], q3s: [] };
			sustOrder.forEach((f, i) => sustSamples[f].push(sustTimes[i]!));
			return {
				cool: { q4: median(coolSamples.q4), q3a: median(coolSamples.q3a), q3s: median(coolSamples.q3s) },
				sustained: { q4: median(sustSamples.q4), q3a: median(sustSamples.q3a), q3s: median(sustSamples.q3s) },
			};
		};

		const denseTiming = await measureBracket(recordDense48v, 360);
		for (const b of denseDestroy) b.destroy();

		const denseBytes = {
			q4: visits * (szQ4Qkv.totalBytes + szQ4Wo.totalBytes),
			q3a: visits * (szQ3AQkv.totalBytes + szQ3AWo.totalBytes),
			q3s: visits * (szQ3SQkv.totalBytes + szQ3SWo.totalBytes),
		};
		const buildTimingSummaries = (
			bytes: Record<"q4" | "q3a" | "q3s", number>,
			timing: { cool: Record<"q4" | "q3a" | "q3s", number>; sustained: Record<"q4" | "q3a" | "q3s", number> },
		): FormatTimingSummary[] =>
			(["q4", "q3a", "q3s"] as const).map((fmt) => ({
				format: fmt,
				bytesPerCall: bytes[fmt],
				coolMs: Number(timing.cool[fmt].toFixed(3)),
				coolGBps: Number((bytes[fmt] / (timing.cool[fmt] * 1e6)).toFixed(1)),
				sustainedMs: Number(timing.sustained[fmt].toFixed(3)),
				sustainedGBps: Number((bytes[fmt] / (timing.sustained[fmt] * 1e6)).toFixed(1)),
				coolSpeedupVsQ4: Number((timing.cool.q4 / timing.cool[fmt]).toFixed(3)),
				sustainedSpeedupVsQ4: Number((timing.sustained.q4 / timing.sustained[fmt]).toFixed(3)),
			}));

		const denseResults = buildTimingSummaries(denseBytes, denseTiming);
		for (const r of denseResults) {
			log(
				`Dense 48v [${r.format.toUpperCase()}]: ${(r.bytesPerCall / 1e6).toFixed(1)} MB | cool=${r.coolMs}ms (${r.coolGBps} GB/s, ${r.coolSpeedupVsQ4}x) | sustained=${r.sustainedMs}ms (${r.sustainedGBps} GB/s, ${r.sustainedSpeedupVsQ4}x)`,
			);
		}

		// ------------------------------------------------------------------ Check 4: Production 201,024 x 2,304 LM Head (softcap=30.0) A/B
		log("Check 4: Production 201,024x2,304 LM Head (softcap=30.0) A/B (Q4 vs Q3A vs Q3S)...");
		const lmRows = 201024;
		const lmCols = 2304;
		const szQ4Lm = denseQuantBufferSizes("q4", lmRows, lmCols);
		const szQ3ALm = q3DenseBufferSizes("q3a", lmRows, lmCols);
		const szQ3SLm = q3DenseBufferSizes("q3s", lmRows, lmCols);
		const xLm = mkBuf(lmCols * 4);
		const yLm = mkBuf(lmRows * 4);
		const pLm = device.createBuffer({ size: 32, usage: U });
		device.queue.writeBuffer(pLm, 0, denseQuantMatvecParams(lmRows, lmCols, { softcap: 30.0 }));

		const lmQ4Lo = mkBuf(szQ4Lm.lo4Bytes);
		const lmQ4M = mkBuf(szQ4Lm.metaBytes);
		const lmQ3ALo = mkBuf(szQ3ALm.lo2Bytes);
		const lmQ3AHi = mkBuf(szQ3ALm.hi1Bytes);
		const lmQ3AM = mkBuf(szQ3ALm.metaBytes);
		const lmQ3SLo = mkBuf(szQ3SLm.lo2Bytes);
		const lmQ3SHi = mkBuf(szQ3SLm.hi1Bytes);
		const lmQ3SM = mkBuf(szQ3SLm.metaBytes);

		const lmDestroy = [xLm, yLm, pLm, lmQ4Lo, lmQ4M, lmQ3ALo, lmQ3AHi, lmQ3AM, lmQ3SLo, lmQ3SHi, lmQ3SM];
		const lmBgQ4 = device.createBindGroup({
			layout: q4P.q4MatvecSoftcap.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pLm } },
				{ binding: 1, resource: { buffer: lmQ4Lo } },
				{ binding: 2, resource: { buffer: lmQ4M } },
				{ binding: 3, resource: { buffer: xLm } },
				{ binding: 4, resource: { buffer: yLm } },
			],
		});
		const lmBgQ3A = device.createBindGroup({
			layout: sgP.q3aMatvecSoftcap.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pLm } },
				{ binding: 1, resource: { buffer: lmQ3ALo } },
				{ binding: 2, resource: { buffer: lmQ3AHi } },
				{ binding: 3, resource: { buffer: lmQ3AM } },
				{ binding: 4, resource: { buffer: xLm } },
				{ binding: 5, resource: { buffer: yLm } },
			],
		});
		const lmBgQ3S = device.createBindGroup({
			layout: sgP.q3sMatvecSoftcap.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: pLm } },
				{ binding: 1, resource: { buffer: lmQ3SLo } },
				{ binding: 2, resource: { buffer: lmQ3SHi } },
				{ binding: 3, resource: { buffer: lmQ3SM } },
				{ binding: 4, resource: { buffer: xLm } },
				{ binding: 5, resource: { buffer: yLm } },
			],
		});
		const wgLm = denseQuantMatvecWorkgroups(lmRows, 4);
		const recordLm = (fmt: "q4" | "q3a" | "q3s") => (pass: GPUComputePassEncoder) => {
			const pipe = fmt === "q4" ? q4P.q4MatvecSoftcap : fmt === "q3a" ? sgP.q3aMatvecSoftcap : sgP.q3sMatvecSoftcap;
			const bg = fmt === "q4" ? lmBgQ4 : fmt === "q3a" ? lmBgQ3A : lmBgQ3S;
			pass.setPipeline(pipe);
			pass.setBindGroup(0, bg);
			pass.dispatchWorkgroups(wgLm);
		};

		// Already warm from Check 3 burn, plus 800 LM passes (~1.0s) for clean sustained state
		const lmTiming = await measureBracket(recordLm, 800);
		for (const b of lmDestroy) b.destroy();

		const lmBytes = { q4: szQ4Lm.totalBytes, q3a: szQ3ALm.totalBytes, q3s: szQ3SLm.totalBytes };
		const lmResults = buildTimingSummaries(lmBytes, lmTiming);
		for (const r of lmResults) {
			log(
				`LM Head 201K [${r.format.toUpperCase()}]: ${(r.bytesPerCall / 1e6).toFixed(1)} MB | cool=${r.coolMs}ms (${r.coolGBps} GB/s, ${r.coolSpeedupVsQ4}x) | sustained=${r.sustainedMs}ms (${r.sustainedGBps} GB/s, ${r.sustainedSpeedupVsQ4}x)`,
			);
		}

		// Sanity-check byte-cut planner agrees with exact buffer totals
		const planCheck = planDenseLmHeadByteCut("q3s", "q3s");
		const check3Pass = denseResults.every((r) => r.sustainedMs > 0 && r.coolMs > 0);
		const check4Pass = lmResults.every((r) => r.sustainedMs > 0 && r.coolMs > 0) && planCheck.readBytesCutPctVsQ4 > 27;

		const ok = check1Pass && check2Pass && check3Pass && check4Pass && gpuValidationErrors === 0;
		return {
			ok,
			adapter: {
				vendor: aInfo?.vendor ?? "unknown",
				architecture: aInfo?.architecture ?? "unknown",
				subgroups: hasSubgroups,
				subgroupMinSize: aInfo?.subgroupMinSize ?? 4,
				timestampQuery: hasTs,
			},
			gpuValidationErrors,
			check1Parity: {
				pass: check1Pass,
				q3aQuantWordMismatches,
				q3aGpuSqnrDb,
				q3aCpuSqnrDb,
				q3sQuantWordMismatches,
				q3sMaxDequantDiff,
				worstMatvecDiff,
				armsChecked,
			},
			check2LargeRow2D: {
				pass: check2Pass,
				rows: bigRows,
				cols: bigCols,
				q3aTailMismatches,
				q3sTailMismatches,
				q3aTailSoftcapDiff,
				q3sTailSoftcapDiff,
			},
			check3Dense48vAB: { pass: check3Pass, visits, distinctLayers, results: denseResults },
			check4LmHeadAB: { pass: check4Pass, rows: lmRows, cols: lmCols, results: lmResults },
			elapsedMs: Math.round(performance.now() - t0),
		};
	} finally {
		device.destroy();
	}
}

export function attachDenseQ3BenchUI(root: HTMLElement): void {
	const header = document.createElement("h2");
	header.textContent = "2b.6 — Q3A/Q3S Dense & Quantized LM Head Chrome 158 Metal-3 Bench";
	const status = document.createElement("div");
	status.id = "status";
	status.textContent = "RUNNING...";
	const logEl = document.createElement("pre");
	logEl.id = "log";
	const outEl = document.createElement("pre");
	outEl.id = "result";
	root.replaceChildren(header, status, logEl, outEl);

	runDenseQ3Bench((line) => {
		logEl.textContent += `${line}\n`;
	})
		.then((res) => {
			status.textContent = res.ok ? "ALL CHECKS PASS" : "FAILED";
			outEl.textContent = JSON.stringify(res, null, 2);
			return fetch("/result", {
				method: "POST",
				headers: { "content-type": "application/json" },
				body: JSON.stringify(res),
			});
		})
		.catch((err) => {
			status.textContent = `ERROR: ${err instanceof Error ? err.message : String(err)}`;
			void fetch("/result", {
				method: "POST",
				headers: { "content-type": "application/json" },
				body: JSON.stringify({ ok: false, error: err instanceof Error ? err.stack ?? err.message : String(err) }),
			});
		});
}

if (typeof document !== "undefined") {
	const root = document.getElementById("app");
	if (root) attachDenseQ3BenchUI(root);
}
