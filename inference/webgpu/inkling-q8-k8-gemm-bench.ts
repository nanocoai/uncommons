// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Live Chrome WebGPU verification & paired 5-round interleaved A/B benchmark for
// `inkling-q8-k8-gemm.ts` (single-read vec2, zero-shared-memory Q8_G64 GEMM for K=1..8).
//
// Compares Q8_G64 single-read (R=2 & R=1) vs paired BF16 single-read (R=2) and split dispatches of this new Q8_G64 K=4 kernel
// across 48 Inkling 2 Mini dense visits + full 200,058 x 2304 lm_head (softcap=30.0) at K=4 & K=8.

import { bf16MatvecParams, bf16MatvecWorkgroups, createBf16DensePipelines } from "./bf16-dense.ts";
import { packBf16 } from "./dspark-verify.ts";
import {
	INKLING_FUSED_QKV_SLICES,
	createInklingDenseQuantPipelines,
	denseQuantBufferSizes,
	denseQuantMatvecParams,
	denseQuantMatvecWorkgroups,
	denseQuantizeDispatch,
	denseQuantizeParams,
	quantizeBf16ToQ8G64Cpu,
} from "./inkling-dense-quant.ts";
import {
	createQ8K8PipelineCache,
	q8K8GemmParams,
	q8K8Workgroups,
	referenceQ8K8Gemm,
	type Q8K8Epilogue,
	type Q8K8ScheduleMode,
} from "./inkling-q8-k8-gemm.ts";

interface CheckResult {
	name: string;
	pass: boolean;
	maxErr: number;
	limit: number;
	detail: string;
}

interface PairedAbRow {
	workload: string;
	K: number;
	bf16MedMs: number;
	tileK4MedMs: number;
	q8R2MedMs: number;
	q8R1MedMs: number;
	q8KSplitMedMs: number;
	r2VsBf16Ratio: number;
	r1VsBf16Ratio: number;
	ksplitVsBf16Ratio: number;
	r2VsTileK4Ratio: number;
	diagnosticBestOf3VsBf16Ratio: number;
	diagnosticBestOf3VsTileK4Ratio: number;
	rounds: Record<string, number>[];
}

function el(tag: string, text?: string, cls?: string): HTMLElement {
	const e = document.createElement(tag);
	if (text !== undefined) e.textContent = text;
	if (cls) e.className = cls;
	return e;
}

function median(xs: number[]): number {
	const s = [...xs].sort((a, b) => a - b);
	return s[Math.floor(s.length / 2)]!;
}

function maxAbsDiff(a: Float32Array, b: Float32Array): number {
	if (a.length !== b.length) return Number.POSITIVE_INFINITY;
	let w = 0;
	for (let i = 0; i < a.length; i++) {
		const av = a[i]!;
		const bv = b[i]!;
		if (!Number.isFinite(av) || !Number.isFinite(bv)) return Number.POSITIVE_INFINITY;
		const d = Math.abs(av - bv);
		if (d > w) w = d;
	}
	return w;
}

function makeRandF32(n: number, seed: number, scale = 0.25): Float32Array<ArrayBuffer> {
	let s = seed >>> 0;
	const out = new Float32Array(new ArrayBuffer(n * 4));
	for (let i = 0; i < n; i++) {
		s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
		out[i] = ((s / 0xffffffff) * 2 - 1) * scale;
	}
	return out;
}

function toOwnedAb(v: ArrayBufferView): ArrayBuffer {
	const ab = new ArrayBuffer((v.byteLength + 3) & ~3);
	new Uint8Array(ab).set(new Uint8Array(v.buffer, v.byteOffset, v.byteLength));
	return ab;
}

function postProgress(msg: string): void {
	const s = document.getElementById("status");
	if (s) s.textContent = msg;
	void fetch("./api/progress", {
		method: "POST",
		headers: { "content-type": "text/plain" },
		body: msg,
	}).catch(() => {});
}

/** Reference single-read BF16 R=2 GEMM for paired A/B comparison on the same GPUDevice. */
function bf16RefGemmWGSL(K: number, softcap: boolean): string {
	const ks = Array.from({ length: K }, (_, i) => i);
	const decls = ks.map((k) => `\tvar a0_${k} = 0.0; var a1_${k} = 0.0;`).join("\n");
	const body = ks
		.map((k) => `\t\t{ let xv = X[${k}u * cols4 + c]; a0_${k} += dot(w0, xv); a1_${k} += dot(w1, xv); }`)
		.join("\n");
	const capExpr = (v: string) =>
		softcap ? `select(${v}, p.softcap * tanh(clamp(${v} / p.softcap, -20.0, 20.0)), p.softcap > 0.0)` : v;
	const stores = ks
		.map(
			(k) => `\t{
		let s0 = subgroupAdd(a0_${k});
		let s1 = subgroupAdd(a1_${k});
		if (lane == 0u) {
			if (v0) { Y[${k}u * p.outStride + r0] = ${capExpr("s0")}; }
			if (v1) { Y[${k}u * p.outStride + r1] = ${capExpr("s1")}; }
		}
	}`,
		)
		.join("\n");
	return /* wgsl */ `enable subgroups;
struct Bf16Params { rows: u32, cols: u32, outStride: u32, softcap: f32 }
@group(0) @binding(0) var<uniform> p: Bf16Params;
@group(0) @binding(1) var<storage, read> W: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;

fn unpack4_bf16(w: vec2<u32>) -> vec4<f32> {
	return vec4<f32>(
		bitcast<f32>(w.x << 16u), bitcast<f32>(w.x & 0xffff0000u),
		bitcast<f32>(w.y << 16u), bitcast<f32>(w.y & 0xffff0000u),
	);
}

@compute @workgroup_size(32, 4, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lane = lid.x;
	let sg = lid.y;
	let r0 = wg.x * 8u + sg * 2u;
	let r1 = r0 + 1u;
	let v0 = r0 < p.rows;
	let v1 = r1 < p.rows;
	let rc0 = min(r0, p.rows - 1u);
	let rc1 = min(r1, p.rows - 1u);
	let cols4 = p.cols >> 2u;
	let wb0 = rc0 * cols4;
	let wb1 = rc1 * cols4;
${decls}
	for (var c = lane; c < cols4; c += 32u) {
		let w0 = unpack4_bf16(W[wb0 + c]);
		let w1 = unpack4_bf16(W[wb1 + c]);
${body}
	}
${stores}
}`;
}

async function main(): Promise<void> {
	const root = document.getElementById("root")!;
	const checks: CheckResult[] = [];
	const abRows: PairedAbRow[] = [];
	const gpuErrors: string[] = [];
	let devicesCreated = 0;
	let devicesDestroyed = 0;
	let device: GPUDevice | null = null;
	let adapterLabel = "unknown";

	let scopesOpen = false;
	const releaseDevice = async () => {
		if (device) {
			if (scopesOpen) {
				scopesOpen = false;
				for (let i = 0; i < 3; i++) {
					const error = await device.popErrorScope();
					if (error) gpuErrors.push(error.message);
				}
			}
			device.destroy();
			device = null;
			devicesDestroyed++;
		}
	};

	try {
		const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
		if (!adapter) throw new Error("WebGPU adapter unavailable");
		if (!adapter.features.has("subgroups")) throw new Error("WebGPU subgroups feature required");
		adapterLabel = `${adapter.info.vendor || "gpu"} / ${adapter.info.architecture || "webgpu"}`;
		const features: GPUFeatureName[] = ["subgroups"];
		const hasTs = adapter.features.has("timestamp-query");
		if (hasTs) features.push("timestamp-query");

		device = await adapter.requestDevice({
			requiredFeatures: features,
			requiredLimits: {
				maxBufferSize: Math.min(adapter.limits.maxBufferSize, 2 * 1024 * 1024 * 1024),
				maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 1024 * 1024 * 1024),
			},
		});
		devicesCreated++;
		device.addEventListener("uncapturederror", (ev) => gpuErrors.push(ev.error.message));
		device.pushErrorScope("validation");
		device.pushErrorScope("out-of-memory");
		device.pushErrorScope("internal");
		scopesOpen = true;

		const q8Pipes = createQ8K8PipelineCache(device);
		const dqPipes = createInklingDenseQuantPipelines(device);

		const runParityCase = async (
			name: string,
			rows: number,
			cols: number,
			K: number,
			epilogue: Q8K8Epilogue,
			mode: Q8K8ScheduleMode,
			opts: { totalRows?: number; rowOffset?: number; outOffset?: number; outStride?: number; softcap?: number } = {},
		): Promise<CheckResult> => {
			const totalRows = opts.totalRows ?? rows;
			const outStride = opts.outStride ?? (opts.outOffset ?? 0) + rows;
			const wF32 = makeRandF32(totalRows * cols, 101 + rows + K * 17, 0.2);
			const wBf16 = packBf16(wF32);
			const q8 = quantizeBf16ToQ8G64Cpu(wBf16, totalRows, cols);
			const xF32 = makeRandF32(K * cols, 202 + cols + K * 13, 0.4);
			const initY = epilogue === "add" ? makeRandF32(K * outStride, 303 + K, 0.5) : new Float32Array(new ArrayBuffer(K * outStride * 4));
			const expected = referenceQ8K8Gemm(q8.data, q8.meta, xF32, rows, cols, K, epilogue, opts, initY);

			const dBuf = device!.createBuffer({ size: q8.data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const mBuf = device!.createBuffer({ size: q8.meta.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const xBuf = device!.createBuffer({ size: xF32.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const yBuf = device!.createBuffer({
				size: initY.byteLength,
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
			});
			const uBuf = device!.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
			const rBuf = device!.createBuffer({ size: initY.byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
			try {
				device!.queue.writeBuffer(dBuf, 0, toOwnedAb(q8.data));
				device!.queue.writeBuffer(mBuf, 0, toOwnedAb(q8.meta));
				device!.queue.writeBuffer(xBuf, 0, xF32);
				device!.queue.writeBuffer(yBuf, 0, initY);
				device!.queue.writeBuffer(uBuf, 0, q8K8GemmParams(rows, cols, K, opts));

				const pipe = q8Pipes.get(K, epilogue, mode);
				const bg = device!.createBindGroup({
					layout: pipe.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: uBuf } },
						{ binding: 1, resource: { buffer: dBuf } },
						{ binding: 2, resource: { buffer: mBuf } },
						{ binding: 3, resource: { buffer: xBuf } },
						{ binding: 4, resource: { buffer: yBuf } },
					],
				});
				const enc = device!.createCommandEncoder();
				const pass = enc.beginComputePass();
				pass.setPipeline(pipe);
				pass.setBindGroup(0, bg);
				pass.dispatchWorkgroups(q8K8Workgroups(rows));
				pass.end();
				enc.copyBufferToBuffer(yBuf, 0, rBuf, 0, initY.byteLength);
				device!.queue.submit([enc.finish()]);

				await rBuf.mapAsync(GPUMapMode.READ);
				const got = new Float32Array(rBuf.getMappedRange()).slice();
				rBuf.unmap();
				const err = maxAbsDiff(got, expected);
				const limit = 2e-5;
				return {
					name,
					pass: err <= limit,
					maxErr: err,
					limit,
					detail: `rows=${rows}/${totalRows} cols=${cols} K=${K} mode=${mode} ${epilogue} maxΔ=${err.toExponential(2)}`,
				};
			} finally {
				dBuf.destroy();
				mBuf.destroy();
				xBuf.destroy();
				yBuf.destroy();
				uBuf.destroy();
				rBuf.destroy();
			}
		};

		// --- Part 1: 10 Exact GPU Parity Checks ---
		postProgress("1/3 Running parity checks (K=1..8, r2/r1/ksplit, slices, add, 200K softcap, quantizer interop)...");
		checks.push(await runParityCase("q8-k1-store-r2", 256, 2304, 1, "store", "r2"));
		checks.push(await runParityCase("q8-k4-store-r2", 384, 2304, 4, "store", "r2"));
		checks.push(await runParityCase("q8-k8-store-r2", 512, 2304, 8, "store", "r2"));
		checks.push(await runParityCase("q8-k8-store-r1", 512, 2304, 8, "store", "r1"));
		checks.push(await runParityCase("q8-k8-store-ksplit", 512, 2304, 8, "store", "ksplit"));
		checks.push(
			await runParityCase("q8-k8-fused-qkv-slice", 173, 2304, 8, "store", "r1", {
				totalRows: 400,
				rowOffset: 113,
				outOffset: 29,
				outStride: 256,
			}),
		);
		checks.push(await runParityCase("q8-k5-add-wo-3072", 259, 3072, 5, "add", "r1"));
		checks.push(await runParityCase("q8-k7-add-ksplit-tail", 197, 3072, 7, "add", "ksplit"));

		// Check 7: Full 200,058-row lm_head with outStride=201,024 & softcap=30.0 (tiled pattern for fast CPU ref check)
		{
			const rows = 200_058;
			const outStride = 201_024;
			const cols = 2304;
			const K = 8;
			const tileRows = 256;
			const wTileF32 = makeRandF32(tileRows * cols, 777, 0.35);
			const wTileBf16 = packBf16(wTileF32);
			const q8Tile = quantizeBf16ToQ8G64Cpu(wTileBf16, tileRows, cols);
			const xF32 = makeRandF32(K * cols, 888, 0.6);
			const refTile = referenceQ8K8Gemm(q8Tile.data, q8Tile.meta, xF32, tileRows, cols, K, "softcap", { softcap: 30.0 });

			const sizes = denseQuantBufferSizes("q8", rows, cols);
			const dBuf = device.createBuffer({ size: sizes.dataBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const mBuf = device.createBuffer({ size: sizes.metaBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const dSrc = device.createBuffer({ size: q8Tile.data.byteLength, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
			const mSrc = device.createBuffer({ size: q8Tile.meta.byteLength, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
			device.queue.writeBuffer(dSrc, 0, toOwnedAb(q8Tile.data));
			device.queue.writeBuffer(mSrc, 0, toOwnedAb(q8Tile.meta));
			const encInit = device.createCommandEncoder();
			const dRowBytes = cols;
			const mRowBytes = (cols / 64) * 4;
			for (let r = 0; r < rows; r += tileRows) {
				const cnt = Math.min(tileRows, rows - r);
				encInit.copyBufferToBuffer(dSrc, 0, dBuf, r * dRowBytes, cnt * dRowBytes);
				encInit.copyBufferToBuffer(mSrc, 0, mBuf, r * mRowBytes, cnt * mRowBytes);
			}
			device.queue.submit([encInit.finish()]);
			dSrc.destroy();
			mSrc.destroy();

			const xBuf = device.createBuffer({ size: xF32.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const yBuf = device.createBuffer({
				size: K * outStride * 4,
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
			});
			const uBuf = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
			const rBuf = device.createBuffer({ size: K * outStride * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
			try {
				device.queue.writeBuffer(xBuf, 0, xF32);
				device.queue.writeBuffer(uBuf, 0, q8K8GemmParams(rows, cols, K, { outStride, softcap: 30.0 }));
				const pipe = q8Pipes.get(K, "softcap", "r1");
				const enc = device.createCommandEncoder();
				enc.clearBuffer(yBuf);
				const pass = enc.beginComputePass();
				pass.setPipeline(pipe);
				pass.setBindGroup(
					0,
					device.createBindGroup({
						layout: pipe.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: uBuf } },
							{ binding: 1, resource: { buffer: dBuf } },
							{ binding: 2, resource: { buffer: mBuf } },
							{ binding: 3, resource: { buffer: xBuf } },
							{ binding: 4, resource: { buffer: yBuf } },
						],
					}),
				);
				pass.dispatchWorkgroups(q8K8Workgroups(rows));
				pass.end();
				enc.copyBufferToBuffer(yBuf, 0, rBuf, 0, K * outStride * 4);
				device.queue.submit([enc.finish()]);
				await rBuf.mapAsync(GPUMapMode.READ);
				const got = new Float32Array(rBuf.getMappedRange());
				let worst = 0;
				let padNonZero = 0;
				for (let k = 0; k < K; k++) {
					const base = k * outStride;
					for (let r=0;r<rows;r++) {
						const exp = refTile[k * tileRows + (r % tileRows)]!;
						const d = Math.abs(got[base + r]! - exp);
						if (!Number.isFinite(d)) worst=Number.POSITIVE_INFINITY;
						else if (d > worst) worst = d;
					}
					for (let r = rows; r < outStride; r++) {
						if (got[base + r] !== 0) padNonZero++;
					}
				}
				rBuf.unmap();
				checks.push({
					name: "q8-k8-200k-lm-head-softcap-parity",
					pass: worst <= 2e-5 && padNonZero === 0,
					maxErr: worst,
					limit: 2e-5,
					detail: `rows=200058 outStride=201024 K=8 softcap=30 maxΔ=${worst.toExponential(2)} padDiffs=${padNonZero}`,
				});
			} finally {
				dBuf.destroy();
				mBuf.destroy();
				xBuf.destroy();
				yBuf.destroy();
				uBuf.destroy();
				rBuf.destroy();
			}
		}

		// Check 8: GPU Quantizer -> q8K8Gemm(8) vs 8x serial inkling-dense-quant.ts q8Matvec interop parity
		{
			const rows = 512;
			const cols = 2304;
			const K = 8;
			const wBf16 = packBf16(makeRandF32(rows * cols, 999, 0.25));
			const xF32 = makeRandF32(K * cols, 1001, 0.35);
			const sizes = denseQuantBufferSizes("q8", rows, cols);
			const srcBuf = device.createBuffer({ size: wBf16.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const dBuf = device.createBuffer({ size: sizes.dataBytes, usage: GPUBufferUsage.STORAGE });
			const mBuf = device.createBuffer({ size: sizes.metaBytes, usage: GPUBufferUsage.STORAGE });
			const xBuf = device.createBuffer({ size: xF32.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const yBatBuf = device.createBuffer({ size: K * rows * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			const ySerBuf = device.createBuffer({ size: K * rows * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			const qU = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
			const bU = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
			const sU = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
			const rBat = device.createBuffer({ size: K * rows * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
			const rSer = device.createBuffer({ size: K * rows * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
			try {
				device.queue.writeBuffer(srcBuf, 0, toOwnedAb(wBf16));
				device.queue.writeBuffer(xBuf, 0, xF32);
				device.queue.writeBuffer(qU, 0, denseQuantizeParams(rows, cols));
				device.queue.writeBuffer(bU, 0, q8K8GemmParams(rows, cols, K));
				device.queue.writeBuffer(sU, 0, denseQuantMatvecParams(rows, cols));

				const enc = device.createCommandEncoder();
				const pass = enc.beginComputePass();
				pass.setPipeline(dqPipes.quantizeQ8);
				pass.setBindGroup(
					0,
					device.createBindGroup({
						layout: dqPipes.quantizeQ8.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: qU } },
							{ binding: 1, resource: { buffer: srcBuf } },
							{ binding: 2, resource: { buffer: dBuf } },
							{ binding: 3, resource: { buffer: mBuf } },
						],
					}),
				);
				pass.dispatchWorkgroups(...denseQuantizeDispatch(rows, cols));

				const batPipe = q8Pipes.get(K, "store", "r1");
				pass.setPipeline(batPipe);
				pass.setBindGroup(
					0,
					device.createBindGroup({
						layout: batPipe.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: bU } },
							{ binding: 1, resource: { buffer: dBuf } },
							{ binding: 2, resource: { buffer: mBuf } },
							{ binding: 3, resource: { buffer: xBuf } },
							{ binding: 4, resource: { buffer: yBatBuf } },
						],
					}),
				);
				pass.dispatchWorkgroups(q8K8Workgroups(rows));

				pass.setPipeline(dqPipes.q8Matvec);
				const serWg = denseQuantMatvecWorkgroups(rows, dqPipes.q8RowsPerSubgroup);
				for (let k = 0; k < K; k++) {
					pass.setBindGroup(
						0,
						device.createBindGroup({
							layout: dqPipes.q8Matvec.getBindGroupLayout(0),
							entries: [
								{ binding: 0, resource: { buffer: sU } },
								{ binding: 1, resource: { buffer: dBuf } },
								{ binding: 2, resource: { buffer: mBuf } },
								{ binding: 3, resource: { buffer: xBuf, offset: k * cols * 4, size: cols * 4 } },
								{ binding: 4, resource: { buffer: ySerBuf, offset: k * rows * 4, size: rows * 4 } },
							],
						}),
					);
					pass.dispatchWorkgroups(serWg);
				}
				pass.end();
				enc.copyBufferToBuffer(yBatBuf, 0, rBat, 0, K * rows * 4);
				enc.copyBufferToBuffer(ySerBuf, 0, rSer, 0, K * rows * 4);
				device.queue.submit([enc.finish()]);
				await Promise.all([rBat.mapAsync(GPUMapMode.READ), rSer.mapAsync(GPUMapMode.READ)]);
				const gBat = new Float32Array(rBat.getMappedRange()).slice();
				const gSer = new Float32Array(rSer.getMappedRange()).slice();
				rBat.unmap();
				rSer.unmap();
				const err = maxAbsDiff(gBat, gSer);
				checks.push({
					name: "q8-gpu-quantizer-vs-serial-matvec",
					pass: err <= 1e-5,
					maxErr: err,
					limit: 1e-5,
					detail: `GPU QUANTIZE_BF16_TO_Q8_G64 -> q8K8(8) vs 8x q8Matvec maxΔ=${err.toExponential(2)}`,
				});
			} finally {
				srcBuf.destroy();
				dBuf.destroy();
				mBuf.destroy();
				xBuf.destroy();
				yBatBuf.destroy();
				ySerBuf.destroy();
				qU.destroy();
				bU.destroy();
				sU.destroy();
				rBat.destroy();
				rSer.destroy();
			}
		}

		// --- Part 2: Paired 5-Round Interleaved A/B (48v Dense + 200,058-row LM-Head at K=4 & K=8) ---
		postProgress("2/3 Allocating four physical weight banks reused over48 visits + 200K lm_head banks for paired A/B...");
		const H = 2304;
		const QKV_ROWS = INKLING_FUSED_QKV_SLICES.all.rows; // 8600
		const WO_ROWS = H;
		const WO_COLS = 3072;
		const LM_ROWS = 200_058;
		const LM_STRIDE = 201_024;
		const NUM_LAYERS = 24;

		const benchBufs: GPUBuffer[] = [];
		const mkB = (size: number, usage: GPUBufferUsageFlags) => {
			const b = device!.createBuffer({ size: Math.max(4, (size + 3) & ~3), usage });
			benchBufs.push(b);
			return b;
		};
		const fillBytes = (dst: GPUBuffer, byteLen: number, seed: number, kind: "u8" | "bf16" | "q8meta") => {
			const chunk = Math.min(byteLen, 1024 * 1024);
			const pat = new Uint8Array(chunk);
			let s = seed >>> 0;
			if (kind === "u8") {
				for (let i = 0; i < chunk; i++) {
					s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
					pat[i] = (s >>> 24) & 0xff;
				}
			} else if (kind === "bf16") {
				// Finite bounded BF16 values in [-0.5, 0.5] (zero NaN/Inf/subnormal)
				const u16 = new Uint16Array(pat.buffer);
				const f = new Float32Array(1);
				const fu = new Uint32Array(f.buffer);
				for (let i = 0; i < u16.length; i++) {
					s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
					f[0] = ((s / 0xffffffff) * 2 - 1) * 0.25;
					u16[i] = fu[0]! >>> 16;
				}
			} else {
				// Valid FP16 (scale, bias) pairs in Q8Meta: scale in [0.02, 0.25], bias in [-0.15, 0.15]
				// IEEE 754 FP16 exponent 10..12 (bias 15 -> 2^-5..2^-3) guarantees 100% finite nonzero values.
				const u16 = new Uint16Array(pat.buffer);
				for (let i = 0; i < u16.length; i += 2) {
					s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
					const expS = 10 + ((s >>> 24) % 3); // 2^-5 .. 2^-3
					const manS = (s >>> 14) & 0x3ff;
					u16[i] = (expS << 10) | manS;
					s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
					const signB = (s >>> 31) & 1;
					const expB = 10 + ((s >>> 24) % 3);
					const manB = (s >>> 14) & 0x3ff;
					u16[i + 1] = (signB << 15) | (expB << 10) | manB;
				}
			}
			const sb = device!.createBuffer({ size: chunk, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
			device!.queue.writeBuffer(sb, 0, pat);
			const enc = device!.createCommandEncoder();
			for (let off = 0; off < byteLen; off += chunk) {
				enc.copyBufferToBuffer(sb, 0, dst, off, Math.min(chunk, byteLen - off));
			}
			device!.queue.submit([enc.finish()]);
			sb.destroy();
		};

		// Four synthetic physical weight banks rotated across 48 logical visits, plus full LM head.
		// Both BF16 and Q8 are retained for paired timing; this run does not measure model VRAM savings.
		const PHYS = 4;
		const qkvQ8Sz = denseQuantBufferSizes("q8", QKV_ROWS, H);
		const woQ8Sz = denseQuantBufferSizes("q8", WO_ROWS, WO_COLS);
		const lmQ8Sz = denseQuantBufferSizes("q8", LM_ROWS, H);

		const layersBf16 = Array.from({ length: PHYS }, (_, i) => {
			const qkv = mkB(QKV_ROWS * H * 2, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
			const wo = mkB(WO_ROWS * WO_COLS * 2, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
			fillBytes(qkv, QKV_ROWS * H * 2, 11 + i * 37, "bf16");
			fillBytes(wo, WO_ROWS * WO_COLS * 2, 23 + i * 53, "bf16");
			return { qkv, wo };
		});
		const layersQ8 = Array.from({ length: PHYS }, (_, i) => {
			const qkvD = mkB(qkvQ8Sz.dataBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
			const qkvM = mkB(qkvQ8Sz.metaBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
			const woD = mkB(woQ8Sz.dataBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
			const woM = mkB(woQ8Sz.metaBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
			fillBytes(qkvD, qkvQ8Sz.dataBytes, 101 + i * 37, "u8");
			fillBytes(qkvM, qkvQ8Sz.metaBytes, 113 + i * 37, "q8meta");
			fillBytes(woD, woQ8Sz.dataBytes, 127 + i * 53, "u8");
			fillBytes(woM, woQ8Sz.metaBytes, 139 + i * 53, "q8meta");
			return { qkvD, qkvM, woD, woM };
		});
		const lmBf16 = mkB(LM_ROWS * H * 2, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
		const lmQ8D = mkB(lmQ8Sz.dataBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
		const lmQ8M = mkB(lmQ8Sz.metaBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
		fillBytes(lmBf16, LM_ROWS * H * 2, 501, "bf16");
		fillBytes(lmQ8D, lmQ8Sz.dataBytes, 601, "u8");
		fillBytes(lmQ8M, lmQ8Sz.metaBytes, 701, "q8meta");

		// Distinct inputs and outputs per logical visit expose omitted work and avoid WAW reuse.
		const visits = 48, slots = 8;
		const qCount = visits * slots * QKV_ROWS, wCount = visits * slots * WO_ROWS;
		const denseCount = qCount + wCount, lmCount = slots * LM_STRIDE;
		const xH = mkB(visits * slots * H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
		const xQ = mkB(visits * slots * WO_COLS * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
		const yQkv = mkB(qCount * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
		const yWo = mkB(wCount * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
		const yLm = mkB(lmCount * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
		const proofRead = mkB((denseCount + lmCount) * 4, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
		device.queue.writeBuffer(xH, 0, makeRandF32(visits * slots * H, 41, 0.2));
		device.queue.writeBuffer(xQ, 0, makeRandF32(visits * slots * WO_COLS, 43, 0.2));
		let validatedValues = 0, maxTimedOutputErr = 0;
		const bfReference = createBf16DensePipelines(device);
		const scratchQ = mkB(QKV_ROWS * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
		const scratchW = mkB(WO_ROWS * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
		const scratchLm = mkB(LM_STRIDE * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);

		const tsQuery = hasTs ? device.createQuerySet({ type: "timestamp", count: 2 }) : null;
		const tsRes = hasTs ? mkB(16, GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC) : null;
		const tsRead = hasTs ? mkB(16, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ) : null;

		const mkU = (ab: ArrayBuffer) => {
			const b = mkB(ab.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
			device!.queue.writeBuffer(b, 0, ab);
			return b;
		};

		const slice = (buffer: GPUBuffer, offset: number, size: number): GPUBufferBinding => ({buffer,offset,size});
		const bind = (pipe: GPUComputePipeline, resources: (GPUBuffer | GPUBufferBinding)[]) => device!.createBindGroup({
			layout:pipe.getBindGroupLayout(0), entries:resources.map((r,binding)=>({binding,resource:"buffer" in r?r:{buffer:r}})),
		});
		const copyOutputs = (enc: GPUCommandEncoder, onlyLm: boolean) => {
			if (!onlyLm) {
				enc.copyBufferToBuffer(yQkv,0,proofRead,0,qCount*4);
				enc.copyBufferToBuffer(yWo,0,proofRead,qCount*4,wCount*4);
			}
			enc.copyBufferToBuffer(yLm,0,proofRead,onlyLm?0:denseCount*4,lmCount*4);
		};
		const clearOutputs = (enc: GPUCommandEncoder) => { enc.clearBuffer(yQkv); enc.clearBuffer(yWo); enc.clearBuffer(yLm); };
		// Independent landed serial MatVecs establish every expected value before any timing.
		const makeReference = async (K: number, quantized: boolean): Promise<Float32Array> => {
			const enc=device!.createCommandEncoder(); clearOutputs(enc);
			enc.clearBuffer(scratchQ); enc.clearBuffer(scratchW); enc.clearBuffer(scratchLm);
			const append=(rows:number,cols:number,x:GPUBufferBinding,y:GPUBuffer,outOffset:number,w:GPUBuffer,m:GPUBuffer|undefined,cap:number,scratch:GPUBuffer)=>{
				const pipe=quantized?(cap?dqPipes.q8MatvecSoftcap:dqPipes.q8Matvec):(cap?bfReference.matvecSoftcap:bfReference.matvec);
				const u=mkU(quantized?denseQuantMatvecParams(rows,cols,{outOffset,softcap:cap}):bf16MatvecParams(rows,cols,cap));
				const pass=enc.beginComputePass(); pass.setPipeline(pipe);
				pass.setBindGroup(0,bind(pipe,quantized?[u,w,m!,x,y]:[u,w,x,scratch]));
				pass.dispatchWorkgroups(quantized?denseQuantMatvecWorkgroups(rows,dqPipes.q8RowsPerSubgroup):bf16MatvecWorkgroups(rows)); pass.end();
				if(!quantized) enc.copyBufferToBuffer(scratch,0,y,outOffset*4,rows*4);
			};
			for(let v=0;v<visits;v++) for(let k=0;k<K;k++) {
				const b=layersBf16[v%PHYS]!, q=layersQ8[v%PHYS]!, token=v*slots+k;
				append(QKV_ROWS,H,slice(xH,token*H*4,H*4),yQkv,token*QKV_ROWS,quantized?q.qkvD:b.qkv,q.qkvM,0,scratchQ);
				append(WO_ROWS,WO_COLS,slice(xQ,token*WO_COLS*4,WO_COLS*4),yWo,token*WO_ROWS,quantized?q.woD:b.wo,q.woM,0,scratchW);
			}
			for(let k=0;k<K;k++) append(LM_ROWS,H,slice(xH,((visits-1)*slots+k)*H*4,H*4),yLm,k*LM_STRIDE,quantized?lmQ8D:lmBf16,lmQ8M,30,scratchLm);
			copyOutputs(enc,false); device!.queue.submit([enc.finish()]); await proofRead.mapAsync(GPUMapMode.READ);
			const ref=new Float32Array(proofRead.getMappedRange()).slice(); proofRead.unmap();
			if(!ref.every(Number.isFinite)) throw new Error("Nonfinite serial reference output");
			for(let v=0;v<visits;v++) for(let k=0;k<K;k++) {
				if(!ref.subarray((v*slots+k)*QKV_ROWS,(v*slots+k+1)*QKV_ROWS).some(x=>x!==0) ||
					!ref.subarray(qCount+(v*slots+k)*WO_ROWS,qCount+(v*slots+k+1)*WO_ROWS).some(x=>x!==0)) throw new Error("Missing serial reference visit");
			}
			for(let k=0;k<K;k++) if(!ref.subarray(denseCount+k*LM_STRIDE,denseCount+k*LM_STRIDE+LM_ROWS).some(x=>x!==0)) throw new Error("Missing serial reference LM output");
			return ref;
		};
		type Workload={encode:(pass:GPUComputePassEncoder)=>void; expected:Float32Array; mask:Uint8Array; onlyLm:boolean; label:string};
		const measureWorkload = async (work:Workload): Promise<number> => {
			const t0=performance.now(), enc=device!.createCommandEncoder(); clearOutputs(enc);
			const pass=enc.beginComputePass(tsQuery?{timestampWrites:{querySet:tsQuery,beginningOfPassWriteIndex:0,endOfPassWriteIndex:1}}:{});
			work.encode(pass); pass.end();
			if(tsQuery&&tsRes&&tsRead){ enc.resolveQuerySet(tsQuery,0,2,tsRes,0); enc.copyBufferToBuffer(tsRes,0,tsRead,0,16); }
			copyOutputs(enc,work.onlyLm); device!.queue.submit([enc.finish()]);
			await proofRead.mapAsync(GPUMapMode.READ,0,work.expected.byteLength); const fallbackMs=performance.now()-t0;
			try {
				const actual=new Float32Array(proofRead.getMappedRange(0,work.expected.byteLength));
				for(let i=0;i<actual.length;i++) {
					const a=actual[i]!,e=work.expected[i]!,err=Math.abs(a-e);
					if(!Number.isFinite(a)||!Number.isFinite(e)||(!work.mask[i]&&a!==0)||err>1e-4) throw new Error(`Timed output mismatch ${work.label} at${i}: ${a} vs${e}`);
					maxTimedOutputErr=Math.max(maxTimedOutputErr,err);
				}
				validatedValues+=actual.length;
			} finally { proofRead.unmap(); }
			if(tsRead){ await tsRead.mapAsync(GPUMapMode.READ); const ns=new BigInt64Array(tsRead.getMappedRange()); const ms=Number(ns[1]!-ns[0]!)/1e6; tsRead.unmap(); if(!Number.isFinite(ms)||ms<=0) throw new Error("Invalid GPU timing"); return ms; }
			return fallbackMs;
		};

		const mkBf16Params = (rows: number, cols: number, outStride: number, softcap: number) => {
			const ab = new ArrayBuffer(16);
			new Uint32Array(ab, 0, 3).set([rows, cols, outStride]);
			new Float32Array(ab, 12, 1)[0] = softcap;
			return mkU(ab);
		};

		postProgress("3/3 Running paired 5-round interleaved A/B at K=4 & K=8 (48v dense + 200K lm_head)...");
		try {
			for (const K of [4, 8] as const) {
				const bfPipe = device.createComputePipeline({
					layout: "auto",
					compute: { module: device.createShaderModule({ code: bf16RefGemmWGSL(K, false) }), entryPoint: "main" },
				});
				const bfLmPipe = device.createComputePipeline({
					layout: "auto",
					compute: { module: device.createShaderModule({ code: bf16RefGemmWGSL(K, true) }), entryPoint: "main" },
				});
				const q8R2 = q8Pipes.get(K, "store", "r2");
				const q8R2Lm = q8Pipes.get(K, "softcap", "r2");
				const q8R1 = q8Pipes.get(K, "store", "r1");
				const q8R1Lm = q8Pipes.get(K, "softcap", "r1");
				const q8KS = q8Pipes.get(K, "store", "ksplit");
				const q8KSLm = q8Pipes.get(K, "softcap", "ksplit");
				const q8T4 = q8Pipes.get(4, "store", "r2");
				const q8T4Lm = q8Pipes.get(4, "softcap", "r2");

				const bfQkvU = mkBf16Params(QKV_ROWS, H, QKV_ROWS, 0);
				const bfWoU = mkBf16Params(WO_ROWS, WO_COLS, WO_ROWS, 0);
				const bfLmU = mkBf16Params(LM_ROWS, H, LM_STRIDE, 30.0);
				const q8QkvU = mkU(q8K8GemmParams(QKV_ROWS, H, K));
				const q8WoU = mkU(q8K8GemmParams(WO_ROWS, WO_COLS, K));
				const q8LmU = mkU(q8K8GemmParams(LM_ROWS, H, K, { outStride: LM_STRIDE, softcap: 30.0 }));
				const t4QkvUs = [0, 4].map((off) => mkU(q8K8GemmParams(QKV_ROWS, H, 4, { xTokenOffset: off, yTokenOffset: off })));
				const t4WoUs = [0, 4].map((off) => mkU(q8K8GemmParams(WO_ROWS, WO_COLS, 4, { xTokenOffset: off, yTokenOffset: off })));
				const t4LmUs = [0, 4].map((off) =>
					mkU(q8K8GemmParams(LM_ROWS, H, 4, { outStride: LM_STRIDE, softcap: 30.0, xTokenOffset: off, yTokenOffset: off })),
				);

				const refs={bf:await makeReference(K,false),q8:await makeReference(K,true)};
				const active=new Uint8Array(denseCount+lmCount);
				for(let v=0;v<visits;v++) for(let k=0;k<K;k++) {
					active.fill(1,(v*slots+k)*QKV_ROWS,(v*slots+k+1)*QKV_ROWS);
					active.fill(1,qCount+(v*slots+k)*WO_ROWS,qCount+(v*slots+k+1)*WO_ROWS);
				}
				for(let k=0;k<K;k++) active.fill(1,denseCount+k*LM_STRIDE,denseCount+k*LM_STRIDE+LM_ROWS);
				const makeDenseEncoder = (mode: "bf16" | "t4" | "r2" | "r1" | "ksplit", includeLm: boolean, onlyLm: boolean):Workload => {
					const bgs:{pipe:GPUComputePipeline;bg:GPUBindGroup;wg:number}[]=[];
					const add=(pipe:GPUComputePipeline,u:GPUBuffer,res:(GPUBuffer|GPUBufferBinding)[],rows:number)=>bgs.push({pipe,bg:bind(pipe,[u,...res]),wg:Math.ceil(rows/8)});
					if(!onlyLm) for(let v=0;v<visits;v++) {
						const b=layersBf16[v%PHYS]!,q=layersQ8[v%PHYS]!;
						const xh=slice(xH,v*slots*H*4,slots*H*4),xq=slice(xQ,v*slots*WO_COLS*4,slots*WO_COLS*4);
						const yq=slice(yQkv,v*slots*QKV_ROWS*4,slots*QKV_ROWS*4),yw=slice(yWo,v*slots*WO_ROWS*4,slots*WO_ROWS*4);
						if(mode==="bf16"){add(bfPipe,bfQkvU,[b.qkv,xh,yq],QKV_ROWS);add(bfPipe,bfWoU,[b.wo,xq,yw],WO_ROWS);}
						else if(mode==="t4") for(let t=0;t<K/4;t++){add(q8T4,t4QkvUs[t]!,[q.qkvD,q.qkvM,xh,yq],QKV_ROWS);add(q8T4,t4WoUs[t]!,[q.woD,q.woM,xq,yw],WO_ROWS);}
						else {const p=mode==="r2"?q8R2:mode==="r1"?q8R1:q8KS;add(p,q8QkvU,[q.qkvD,q.qkvM,xh,yq],QKV_ROWS);add(p,q8WoU,[q.woD,q.woM,xq,yw],WO_ROWS);}
					}
					if(includeLm||onlyLm){
						const x=slice(xH,(visits-1)*slots*H*4,slots*H*4);
						if(mode==="bf16") add(bfLmPipe,bfLmU,[lmBf16,x,yLm],LM_ROWS);
						else if(mode==="t4") for(let t=0;t<K/4;t++) add(q8T4Lm,t4LmUs[t]!,[lmQ8D,lmQ8M,x,yLm],LM_ROWS);
						else add(mode==="r2"?q8R2Lm:mode==="r1"?q8R1Lm:q8KSLm,q8LmU,[lmQ8D,lmQ8M,x,yLm],LM_ROWS);
					}
					const reference=mode==="bf16"?refs.bf:refs.q8;
					return {label:`${mode} K${K} ${onlyLm?"LM":"48v+LM"}`,onlyLm,
						expected:onlyLm?reference.subarray(denseCount):reference,mask:onlyLm?active.subarray(denseCount):active,
						encode(pass){for (const item of bgs) {pass.setPipeline(item.pipe);pass.setBindGroup(0,item.bg);pass.dispatchWorkgroups(item.wg);}},
					};
				};

				for (const [label, includeLm, onlyLm] of [
					["200K lm_head only", false, true],
					["48v (4-layer ring) Dense + 200K lm_head", true, false],
				] as const) {
					const fnBf = makeDenseEncoder("bf16", includeLm, onlyLm);
					const fnT4 = makeDenseEncoder("t4", includeLm, onlyLm);
					const fnR2 = makeDenseEncoder("r2", includeLm, onlyLm);
					const fnR1 = makeDenseEncoder("r1", includeLm, onlyLm);
					const fnKS = makeDenseEncoder("ksplit", includeLm, onlyLm);
					// Warmup
					await measureWorkload(fnBf);
					await measureWorkload(fnT4);
					await measureWorkload(fnR2);
					await measureWorkload(fnR1);
					await measureWorkload(fnKS);

					const sBf: number[] = [];
					const sT4: number[] = [];
					const sR2: number[] = [];
					const sR1: number[] = [];
					const sKS: number[] = [];
					const r2Bf: number[] = [];
					const r1Bf: number[] = [];
					const ksBf: number[] = [];
					const bestBf: number[] = [];
					const bestT4: number[] = [];
					const r2T4: number[] = [];
					const rounds: Record<string,number>[] = [];

					for (let r = 0; r < 5; r++) {
						const order =
							r % 2 === 0 ? (["bf", "t4", "r2", "r1", "ks"] as const) : (["ks", "r1", "r2", "t4", "bf"] as const);
						const vals: Record<string, number> = {};
						for (const key of order) {
							vals[key] = await measureWorkload(
								key === "bf" ? fnBf : key === "t4" ? fnT4 : key === "r2" ? fnR2 : key === "r1" ? fnR1 : fnKS,
							);
						}
						rounds.push({...vals});
						r2T4.push(vals.t4!/vals.r2!);
						sBf.push(vals.bf!);
						sT4.push(vals.t4!);
						sR2.push(vals.r2!);
						sR1.push(vals.r1!);
						sKS.push(vals.ks!);
						r2Bf.push(vals.bf! / vals.r2!);
						r1Bf.push(vals.bf! / vals.r1!);
						ksBf.push(vals.bf! / vals.ks!);
						const best = Math.min(vals.r2!, vals.r1!, vals.ks!);
						bestBf.push(vals.bf! / best);
						bestT4.push(vals.t4! / best);
					}
					abRows.push({
						workload: label,
						K,
						bf16MedMs: Number(median(sBf).toFixed(2)),
						tileK4MedMs: Number(median(sT4).toFixed(2)),
						q8R2MedMs: Number(median(sR2).toFixed(2)),
						q8R1MedMs: Number(median(sR1).toFixed(2)),
						q8KSplitMedMs: Number(median(sKS).toFixed(2)),
						r2VsBf16Ratio: Number(median(r2Bf).toFixed(2)),
						r1VsBf16Ratio: Number(median(r1Bf).toFixed(2)),
						ksplitVsBf16Ratio: Number(median(ksBf).toFixed(2)),
						r2VsTileK4Ratio: Number(median(r2T4).toFixed(2)),
						diagnosticBestOf3VsBf16Ratio: Number(median(bestBf).toFixed(2)),
						diagnosticBestOf3VsTileK4Ratio: Number(median(bestT4).toFixed(2)),
						rounds,
					});
				}
			}

			checks.push({name:"all-timed-output-values",pass:validatedValues>0&&Number.isFinite(maxTimedOutputErr),maxErr:maxTimedOutputErr,limit:1e-4,
				detail:`${validatedValues} values match independent landed serial MatVecs; all48 visits/alltokens/padding, maxErr=${maxTimedOutputErr}`});

		} finally {
			tsQuery?.destroy();
			for (const b of benchBufs) b.destroy();
		}

		await releaseDevice();
		const passed = checks.filter((c) => c.pass).length;
		const ok = passed === checks.length && gpuErrors.length === 0 && devicesCreated === 1 && devicesDestroyed === 1;
		const k8Total = abRows.find((r) => r.workload === "48v (4-layer ring) Dense + 200K lm_head" && r.K === 8);
		const k8Lm = abRows.find((r) => r.workload === "200K lm_head only" && r.K === 8);

		const statusEl = document.getElementById("status")!;
		statusEl.textContent = `${adapterLabel} · ${passed}/${checks.length} ${ok ? "PASS" : "FAIL"} · K=8 48v+lm_head: R2=${k8Total?.q8R2MedMs}ms R1=${k8Total?.q8R1MedMs}ms KS=${k8Total?.q8KSplitMedMs}ms vs BF16=${k8Total?.bf16MedMs}ms (${k8Total?.r2VsBf16Ratio}x vs BF16, ${k8Total?.r2VsTileK4Ratio}x vs 2x new K4) · lm_head: ${k8Lm?.q8R2MedMs}/${k8Lm?.q8R1MedMs}/${k8Lm?.q8KSplitMedMs}ms vs BF16=${k8Lm?.bf16MedMs}ms · GPU errs=${gpuErrors.length}`;
		statusEl.className = ok ? "sub ok" : "sub fail";

		const mkTable = (headers: string[], dataRows: string[][]) => {
			const tbl = el("table");
			const thead = el("thead");
			const hr = el("tr");
			for (const h of headers) hr.append(el("th", h));
			thead.append(hr);
			const tbody = el("tbody");
			for (const row of dataRows) {
				const tr = el("tr");
				for (const cell of row) tr.append(el("td", cell, cell === "PASS" ? "ok" : cell === "FAIL" ? "fail" : undefined));
				tbody.append(tr);
			}
			tbl.append(thead, tbody);
			const scroll = el("div", undefined, "table-scroll");
			scroll.append(tbl);
			return scroll;
		};

		root.append(
			el("h2", `Parity Checks (${passed}/${checks.length})`),
			mkTable(
				["Check", "Status", "Detail"],
				checks.map((c) => [c.name, c.pass ? "PASS" : "FAIL", c.detail]),
			),
			el("h2", "Paired 5-Round Interleaved A/B (Median of Same-Round Ratios)"),
			mkTable(
				[
					"Workload",
					"K",
					"BF16 R2 (ms)",
					"Q8 split K4 ablation (ms)",
					"Q8 R2 (ms)",
					"Q8 R1 (ms)",
					"Q8 K-Split (ms)",
					"Default R2 vs BF16",
					"R2 vs split K4",
				],
				abRows.map((r) => [
					r.workload,
					String(r.K),
					String(r.bf16MedMs),
					String(r.tileK4MedMs),
					String(r.q8R2MedMs),
					String(r.q8R1MedMs),
					String(r.q8KSplitMedMs),
					`${r.r2VsBf16Ratio}x`,
					`${r.r2VsTileK4Ratio}x`,
				]),
			),
		);

		await fetch("./api/result", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify({
				ok,
				adapter: adapterLabel,
				checksPassed: passed,
				checksTotal: checks.length,
				gpuLifecycle: { devicesCreated, devicesDestroyed },
				gpuErrors,
				checks,
				abRows,
			validatedValues, maxTimedOutputErr, timingSource:hasTs?"GPU timestamps (clear and validation copies excluded)":"wall including validation copy",
			}),
		});
	} catch (err: unknown) {
		await releaseDevice();
		const msg = err instanceof Error ? err.stack || err.message : String(err);
		const statusEl = document.getElementById("status");
		if (statusEl) {
			statusEl.textContent = `ERROR: ${err instanceof Error ? err.message : String(err)}`;
			statusEl.className = "sub fail";
		}
		await fetch("./api/result", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify({
				ok: false,
				error: msg,
				gpuLifecycle: { devicesCreated, devicesDestroyed },
				gpuErrors,
				checks,
			}),
		}).catch(() => {});
	}
}

void main();
