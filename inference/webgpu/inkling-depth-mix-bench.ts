// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Live Chrome WebGPU verification & paired A/B GPU-timestamp benchmark comparing:
//   - Deployed `bf16-dense.ts` (`staticSconv` + `attnRes`)
//   - Fused `inkling-depth-mix.ts` (`depthMixStep` + `depthMixConvTail`)
//
// Validates every single element of every output, residual, conv-state, and pushed norm-block
// across both `subgroup` and `workgroup` fallback paths with matched-state resets and clean
// GPUDevice destruction.

import {
	createBf16DensePipelines,
	packBf16,
	referenceAttnRes,
	RMS_NORM_EPS,
} from "./bf16-dense.ts";
import {
	cpuDepthMixConvTail,
	cpuUnweightedRmsNorm,
	createInklingDepthMixPipelines,
	type InklingDepthMixPipelines,
} from "./inkling-depth-mix.ts";

export interface DepthMixCase {
	name: string;
	reduce: "subgroup" | "workgroup";
	pass: boolean;
	maxAbsErr: number;
	detail: string;
}

export interface DepthMixABRow {
	name: string;
	baselineDispatches: number;
	fusedDispatches: number;
	baselineMedianMs: number;
	baselineMinMs: number;
	fusedMedianMs: number;
	fusedMinMs: number;
	speedup: number;
	msSaved: number;
	outputChecked: number;
	allFiniteNonZero: boolean;
	pass: boolean;
	maxAbsErr: number;
	detail: string;
}

export interface DepthMixBenchResult {
	ok: boolean;
	adapter: { vendor: string; architecture: string; subgroups: boolean; timestampQuery: boolean };
	correctness: {
		passed: number;
		total: number;
		worstMaxAbsErr: number;
		cases: DepthMixCase[];
	};
	benchmarks: DepthMixABRow[];
	summary: {
		attnRes120BaseMs: number;
		attnRes120FusedMs: number;
		attnRes120Speedup: number;
		full48BaseMs: number;
		full48FusedMs: number;
		full48Speedup: number;
		full48MsSaved: number;
	};
	gpuLifecycle: { devicesCreated: number; devicesDestroyed: number };
	gpuErrors: string[];
	note: string;
	error?: string;
}

const H = 2304;

function clampInt(raw: string | null, fallback: number, min: number, max: number): number {
	if (raw === null || raw === "") return fallback;
	const n = Number(raw);
	if (!Number.isFinite(n)) return fallback;
	return Math.max(min, Math.min(max, Math.floor(n)));
}

function seededF32(len: number, seed: number, scale = 0.5): Float32Array {
	const out = new Float32Array(len);
	let s = seed >>> 0;
	for (let i = 0; i < len; i++) {
		s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
		out[i] = ((s / 0xffffffff) * 2 - 1) * scale;
	}
	return out;
}

function f32Bits(v: number): number {
	const f = new Float32Array([v]);
	return new Uint32Array(f.buffer)[0]!;
}

function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
	let m = 0;
	for (let i = 0; i < a.length; i++) {
		const d = Math.abs(a[i]! - b[i]!);
		if (!Number.isFinite(d)) return Infinity;
		if (d > m) m = d;
	}
	return m;
}

function checkAllFiniteNonZero(arr: Float32Array): { ok: boolean; rms: number } {
	let ss = 0;
	for (let i = 0; i < arr.length; i++) {
		const v = arr[i]!;
		if (!Number.isFinite(v)) return { ok: false, rms: NaN };
		ss += v * v;
	}
	const rms = Math.sqrt(ss / Math.max(1, arr.length));
	return { ok: rms > 1e-7 && Number.isFinite(rms), rms };
}

function makeStorage(device: GPUDevice, data: ArrayBufferView | number, usage: GPUBufferUsageFlags): GPUBuffer {
	const size = typeof data === "number" ? Math.max(4, Math.ceil(data / 4) * 4) : Math.max(4, Math.ceil(data.byteLength / 4) * 4);
	const buf = device.createBuffer({ size, usage });
	if (typeof data !== "number") {
		const ab = new ArrayBuffer(data.byteLength);
		new Uint8Array(ab).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
		device.queue.writeBuffer(buf, 0, ab);
	}
	return buf;
}

function makeUniform(device: GPUDevice, data: Uint32Array): GPUBuffer {
	const buf = device.createBuffer({ size: Math.max(16, data.byteLength), usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
	const ab = new ArrayBuffer(data.byteLength);
	new Uint8Array(ab).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
	device.queue.writeBuffer(buf, 0, ab);
	return buf;
}

async function readF32(device: GPUDevice, src: GPUBuffer, count: number): Promise<Float32Array> {
	const byteLen = count * 4;
	const staging = device.createBuffer({ size: byteLen, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(src, 0, staging, 0, byteLen);
	device.queue.submit([enc.finish()]);
	await staging.mapAsync(GPUMapMode.READ);
	const copy = new Float32Array(staging.getMappedRange().slice(0));
	staging.unmap();
	staging.destroy();
	return copy;
}

async function runCorrectnessSuite(device: GPUDevice, pipes: InklingDepthMixPipelines): Promise<DepthMixCase[]> {
	const cases: DepthMixCase[] = [];
	const reduce = pipes.reduce;
	const bufs: GPUBuffer[] = [];
	const track = (b: GPUBuffer) => {
		bufs.push(b);
		return b;
	};

	try {
		// 1-4: depthMixStep across (S=1 raw, S=8 Q=1 F32 norm + block append, S=8 Q=3 BF16 norm, S=4 Q=3 shared BF16 norm)
		const stepSpecs = [
			{ title: "depthMixStep (NB=0/S=1, Q=1, raw)", nb: 0, q: 1, applyNorm: false, sharedNorm: false, writeBlock: true, bf16Norm: false },
			{ title: "depthMixStep (NB=7/S=8, Q=1, F32 norm + block push)", nb: 7, q: 1, applyNorm: true, sharedNorm: false, writeBlock: true, bf16Norm: false },
			{ title: "depthMixStep (NB=7/S=8, Q=3 global, BF16 per-row norm)", nb: 7, q: 3, applyNorm: true, sharedNorm: false, writeBlock: false, bf16Norm: true },
			{ title: "depthMixStep (NB=3/S=4, Q=4, BF16 shared norm)", nb: 3, q: 4, applyNorm: true, sharedNorm: true, writeBlock: false, bf16Norm: true },
		];
		for (let idx = 0; idx < stepSpecs.length; idx++) {
			const sp = stepSpecs[idx]!;
			const S = sp.nb + 1;
			const rawStates = seededF32(S * H, 0x100 + idx * 17, 0.7);
			const normBlocks = new Float32Array((sp.nb + 1) * H);
			for (let b = 0; b < sp.nb; b++) {
				normBlocks.set(cpuUnweightedRmsNorm(rawStates.subarray(b * H, (b + 1) * H)), b * H);
			}
			const lastState = rawStates.subarray(sp.nb * H, (sp.nb + 1) * H);
			const queries = seededF32(sp.q * H, 0x200 + idx * 19, 0.5);

			const normRows = sp.sharedNorm ? 1 : sp.q;
			const normF32Raw = seededF32(normRows * H, 0x300 + idx * 23, 0.2);
			for (let i = 0; i < normF32Raw.length; i++) normF32Raw[i] = 1.0 + normF32Raw[i]!;
			const normPackedBf16 = packBf16(normF32Raw);
			// Exact BF16-rounded norm values for reference comparison when bf16Norm=true
			const normEffective = new Float32Array(normF32Raw.length);
			if (sp.bf16Norm) {
				const u32Out = new Uint32Array(normEffective.buffer);
				for (let i = 0; i < normPackedBf16.length; i++) {
					const pk = normPackedBf16[i]!;
					u32Out[i * 2] = (pk & 0xffff) << 16;
					u32Out[i * 2 + 1] = pk & 0xffff0000;
				}
			} else {
				normEffective.set(normF32Raw);
			}
			let expandedNorm: Float32Array | undefined;
			if (sp.applyNorm) {
				expandedNorm = new Float32Array(sp.q * H);
				for (let q = 0; q < sp.q; q++) {
					expandedNorm.set(normEffective.subarray(sp.sharedNorm ? 0 : q * H, (sp.sharedNorm ? 1 : q + 1) * H), q * H);
				}
			}
			const cpuOut = referenceAttnRes(rawStates, queries, S, sp.q, H, expandedNorm);
			const cpuPushed = cpuUnweightedRmsNorm(lastState);

			const nbBuf = track(makeStorage(device, normBlocks, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC));
			const lastBuf = track(makeStorage(device, lastState, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
			const qBuf = track(makeStorage(device, queries, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
			const nwBuf = track(
				makeStorage(
					device,
					sp.bf16Norm ? normPackedBf16 : new Uint32Array(normF32Raw.buffer),
					GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
				),
			);
			const outBuf = track(makeStorage(device, sp.q * H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC));
			const flags = (sp.applyNorm ? 1 : 0) | (sp.sharedNorm ? 2 : 0) | (sp.writeBlock ? 4 : 0) | (sp.bf16Norm ? 8 : 0);
			const u = track(makeUniform(device, new Uint32Array([sp.nb, sp.q, H, flags, sp.nb, 0, 0, f32Bits(RMS_NORM_EPS)])));

			const bg = device.createBindGroup({
				layout: pipes.depthMixStep.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: u } },
					{ binding: 1, resource: { buffer: nbBuf } },
					{ binding: 2, resource: { buffer: lastBuf } },
					{ binding: 3, resource: { buffer: qBuf } },
					{ binding: 4, resource: { buffer: nwBuf } },
					{ binding: 5, resource: { buffer: outBuf } },
				],
			});
			const enc = device.createCommandEncoder();
			const pass = enc.beginComputePass();
			pass.setPipeline(pipes.depthMixStep);
			pass.setBindGroup(0, bg);
			pass.dispatchWorkgroups(sp.q);
			pass.end();
			device.queue.submit([enc.finish()]);

			const gpuOut = await readF32(device, outBuf, sp.q * H);
			const err = maxAbsDiff(gpuOut, cpuOut);
			let pushErr = 0;
			if (sp.writeBlock) {
				const gpuBlocks = await readF32(device, nbBuf, (sp.nb + 1) * H);
				pushErr = maxAbsDiff(gpuBlocks.subarray(sp.nb * H, (sp.nb + 1) * H), cpuPushed);
			}
			const fin = checkAllFiniteNonZero(gpuOut);
			cases.push({
				name: sp.title,
				reduce,
				pass: fin.ok && err < 2e-6 && pushErr < 2e-6,
				maxAbsErr: Math.max(err, pushErr),
				detail: `checked=${gpuOut.length} · outΔ=${err.toExponential(2)}${sp.writeBlock ? ` · pushΔ=${pushErr.toExponential(2)}` : ""}`,
			});
		}

		// 5-8: depthMixConvTail (Q=1 non-boundary BF16 norm, block-boundary push, raw without norm, 3-step recurrent chain!)
		const convSpecs = [
			{ title: "depthMixConvTail (non-boundary, NB=5, Q=1, BF16 norm)", nb: 5, boundary: false, applyNorm: true, steps: 1 },
			{ title: "depthMixConvTail (block boundary push, NB=5->6, Q=1, BF16 norm)", nb: 5, boundary: true, applyNorm: true, steps: 1 },
			{ title: "depthMixConvTail (non-boundary, NB=6, Q=1, raw no-norm)", nb: 6, boundary: false, applyNorm: false, steps: 1 },
			{ title: "depthMixConvTail (3-token recurrent chain, NB=4, Q=1)", nb: 4, boundary: false, applyNorm: true, steps: 3 },
		];
		for (let idx = 0; idx < convSpecs.length; idx++) {
			const sp = convSpecs[idx]!;
			const rawBlocks: Float32Array[] = [];
			const normBlocks = new Float32Array((sp.nb + 1) * H);
			for (let b = 0; b < sp.nb; b++) {
				const blk = seededF32(H, 0x500 + idx * 31 + b * 7, 0.7);
				rawBlocks.push(blk);
				normBlocks.set(cpuUnweightedRmsNorm(blk), b * H);
			}
			const convW = packBf16(seededF32(H * 4, 0x600 + idx * 29, 0.4));
			let convState = seededF32(3 * H, 0x700 + idx * 37, 0.3);
			let residual = seededF32(H, 0x800 + idx * 41, 0.5);
			const query = seededF32(H, 0x900 + idx * 43, 0.5);
			const normF32Raw = seededF32(H, 0xa00 + idx * 47, 0.2);
			for (let i = 0; i < normF32Raw.length; i++) normF32Raw[i] = 1.0 + normF32Raw[i]!;
			const normBf16 = packBf16(normF32Raw);
			const normEff = new Float32Array(normF32Raw.length);
			const u32Eff = new Uint32Array(normEff.buffer);
			for (let i = 0; i < normBf16.length; i++) {
				const pk = normBf16[i]!;
				u32Eff[i * 2] = (pk & 0xffff) << 16;
				u32Eff[i * 2 + 1] = pk & 0xffff0000;
			}

			const nbBuf = track(makeStorage(device, normBlocks, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC));
			const cwBuf = track(makeStorage(device, convW, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
			const stBuf = track(makeStorage(device, convState, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC));
			const resBuf = track(makeStorage(device, residual, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC));
			const qBuf = track(makeStorage(device, query, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
			const nwBuf = track(makeStorage(device, normBf16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
			const outBuf = track(makeStorage(device, H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC));
			const flags = (sp.applyNorm ? 1 : 0) | (sp.boundary ? 4 : 0) | 8;
			const u = track(makeUniform(device, new Uint32Array([sp.nb, H, flags, 0, 0, 0, 0, 0])));

			let worstOut = 0;
			let worstRes = 0;
			let worstState = 0;
			let worstPush = 0;
			for (let st = 0; st < sp.steps; st++) {
				const convIn = seededF32(H, 0xb00 + idx * 53 + st * 13, 0.45);
				const ciBuf = track(makeStorage(device, convIn, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
				const bg = device.createBindGroup({
					layout: pipes.depthMixConvTail.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: u } },
						{ binding: 1, resource: { buffer: nbBuf } },
						{ binding: 2, resource: { buffer: ciBuf } },
						{ binding: 3, resource: { buffer: cwBuf } },
						{ binding: 4, resource: { buffer: stBuf } },
						{ binding: 5, resource: { buffer: resBuf } },
						{ binding: 6, resource: { buffer: qBuf } },
						{ binding: 7, resource: { buffer: nwBuf } },
						{ binding: 8, resource: { buffer: outBuf } },
					],
				});
				const enc = device.createCommandEncoder();
				const pass = enc.beginComputePass();
				pass.setPipeline(pipes.depthMixConvTail);
				pass.setBindGroup(0, bg);
				pass.dispatchWorkgroups(1);
				pass.end();
				device.queue.submit([enc.finish()]);

				const cpu = cpuDepthMixConvTail({
					rawBlocks,
					convIn,
					convWPacked: convW,
					convState,
					residualIn: residual,
					isBlockBoundary: sp.boundary,
					query,
					outNormW: sp.applyNorm ? normEff : undefined,
				});
				convState = cpu.nextConvState;
				residual = cpu.residualOut;

				const gpuOut = await readF32(device, outBuf, H);
				const gpuRes = await readF32(device, resBuf, H);
				const gpuSt = await readF32(device, stBuf, 3 * H);
				worstOut = Math.max(worstOut, maxAbsDiff(gpuOut, cpu.out));
				worstRes = Math.max(worstRes, maxAbsDiff(gpuRes, cpu.residualOut));
				worstState = Math.max(worstState, maxAbsDiff(gpuSt, cpu.nextConvState));
				if (cpu.pushedNormBlock) {
					const gpuNb = await readF32(device, nbBuf, (sp.nb + 1) * H);
					worstPush = Math.max(worstPush, maxAbsDiff(gpuNb.subarray(sp.nb * H, (sp.nb + 1) * H), cpu.pushedNormBlock));
				}
			}
			const worst = Math.max(worstOut, worstRes, worstState, worstPush);
			cases.push({
				name: sp.title,
				reduce,
				pass: worst < 2e-6,
				maxAbsErr: worst,
				detail: `outΔ=${worstOut.toExponential(2)} · resΔ=${worstRes.toExponential(2)} · stateΔ=${worstState.toExponential(2)}${sp.boundary ? ` · pushΔ=${worstPush.toExponential(2)}` : ""}`,
			});
		}
	} finally {
		for (const b of bufs) b.destroy();
	}
	return cases;
}

async function timeInterleavedAB(
	device: GPUDevice,
	hasTimestamp: boolean,
	warmup: number,
	reps: number,
	prepBase: (enc: GPUCommandEncoder) => void,
	encodeBase: (pass: GPUComputePassEncoder) => void,
	prepFused: (enc: GPUCommandEncoder) => void,
	encodeFused: (pass: GPUComputePassEncoder) => void,
): Promise<{ baseMed: number; baseMin: number; fusedMed: number; fusedMin: number }> {
	const tsSet = hasTimestamp ? device.createQuerySet({ type: "timestamp", count: 2 }) : null;
	const tsResolve = hasTimestamp ? device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }) : null;
	const tsRead = hasTimestamp ? device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }) : null;

	const runOne = async (prep: (enc: GPUCommandEncoder) => void, encode: (pass: GPUComputePassEncoder) => void): Promise<number> => {
		const t0 = performance.now();
		const enc = device.createCommandEncoder();
		prep(enc);
		const pass = enc.beginComputePass(
			tsSet ? { timestampWrites: { querySet: tsSet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : undefined,
		);
		encode(pass);
		pass.end();
		if (tsSet && tsResolve && tsRead) {
			enc.resolveQuerySet(tsSet, 0, 2, tsResolve, 0);
			enc.copyBufferToBuffer(tsResolve, 0, tsRead, 0, 16);
		}
		device.queue.submit([enc.finish()]);
		if (tsRead) {
			await tsRead.mapAsync(GPUMapMode.READ);
			const ns = new BigUint64Array(tsRead.getMappedRange().slice(0));
			tsRead.unmap();
			return Number(ns[1]! - ns[0]!) / 1e6;
		}
		await device.queue.onSubmittedWorkDone();
		return performance.now() - t0;
	};

	try {
		for (let i = 0; i < warmup; i++) {
			await runOne(prepBase, encodeBase);
			await runOne(prepFused, encodeFused);
		}
		const baseSamples: number[] = [];
		const fusedSamples: number[] = [];
		for (let i = 0; i < reps; i++) {
			if (i % 2 === 0) {
				baseSamples.push(await runOne(prepBase, encodeBase));
				fusedSamples.push(await runOne(prepFused, encodeFused));
			} else {
				fusedSamples.push(await runOne(prepFused, encodeFused));
				baseSamples.push(await runOne(prepBase, encodeBase));
			}
		}
		baseSamples.sort((a, b) => a - b);
		fusedSamples.sort((a, b) => a - b);
		return {
			baseMed: +baseSamples[Math.floor(baseSamples.length / 2)]!.toFixed(3),
			baseMin: +baseSamples[0]!.toFixed(3),
			fusedMed: +fusedSamples[Math.floor(fusedSamples.length / 2)]!.toFixed(3),
			fusedMin: +fusedSamples[0]!.toFixed(3),
		};
	} finally {
		tsSet?.destroy();
		tsResolve?.destroy();
		tsRead?.destroy();
	}
}

async function runPairedABBenchmarks(
	device: GPUDevice,
	hasSubgroups: boolean,
	hasTimestamp: boolean,
	warmup: number,
	reps: number,
): Promise<{ rows: DepthMixABRow[]; summary: DepthMixBenchResult["summary"] }> {
	const basePipes = createBf16DensePipelines(device, hasSubgroups);
	const fusedPipes = createInklingDepthMixPipelines(device, { forceWorkgroup: !hasSubgroups });
	const bufs: GPUBuffer[] = [];
	const track = (b: GPUBuffer) => {
		bufs.push(b);
		return b;
	};
	const rows: DepthMixABRow[] = [];

	try {
		// ---- Benchmark 1: Exact bf16-dense-bench.ts AttnRes Sweep (120 dispatches: 96 x Q=1 + 24 x Q=4, S=8) ----
		{
			const S = 8;
			const NB = 7;
			const rawStates = seededF32(S * H, 0x2001, 0.5);
			const normBlocks = new Float32Array(S * H);
			for (let b = 0; b < NB; b++) normBlocks.set(cpuUnweightedRmsNorm(rawStates.subarray(b * H, (b + 1) * H)), b * H);
			const lastState = rawStates.subarray(NB * H, S * H);
			const queries = seededF32(4 * H, 0x2002, 0.5);
			const normW = seededF32(4 * H, 0x2003, 0.2);
			for (let i = 0; i < normW.length; i++) normW[i] = 1.0 + normW[i]!;

			const rawBuf = track(makeStorage(device, rawStates, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
			const nbBuf = track(makeStorage(device, normBlocks, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
			const lastBuf = track(makeStorage(device, lastState, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
			const qBuf = track(makeStorage(device, queries, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
			const nwF32Buf = track(makeStorage(device, normW, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
			const baseOutBuf = track(makeStorage(device, 4 * H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC));
			const fusedOutBuf = track(makeStorage(device, 4 * H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC));

			const uBaseQ1 = track(makeUniform(device, new Uint32Array([S, 1, H, 1])));
			const uBaseQ4 = track(makeUniform(device, new Uint32Array([S, 4, H, 1])));
			const bgBaseQ1 = device.createBindGroup({
				layout: basePipes.attnRes.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uBaseQ1 } },
					{ binding: 1, resource: { buffer: rawBuf } },
					{ binding: 2, resource: { buffer: qBuf } },
					{ binding: 3, resource: { buffer: nwF32Buf } },
					{ binding: 4, resource: { buffer: baseOutBuf } },
				],
			});
			const bgBaseQ4 = device.createBindGroup({
				layout: basePipes.attnRes.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uBaseQ4 } },
					{ binding: 1, resource: { buffer: rawBuf } },
					{ binding: 2, resource: { buffer: qBuf } },
					{ binding: 3, resource: { buffer: nwF32Buf } },
					{ binding: 4, resource: { buffer: baseOutBuf } },
				],
			});

			const uFusedQ1 = track(makeUniform(device, new Uint32Array([NB, 1, H, 1, NB, 0, 0, f32Bits(RMS_NORM_EPS)])));
			const uFusedQ4 = track(makeUniform(device, new Uint32Array([NB, 4, H, 1, NB, 0, 0, f32Bits(RMS_NORM_EPS)])));
			const bgFusedQ1 = device.createBindGroup({
				layout: fusedPipes.depthMixStep.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uFusedQ1 } },
					{ binding: 1, resource: { buffer: nbBuf } },
					{ binding: 2, resource: { buffer: lastBuf } },
					{ binding: 3, resource: { buffer: qBuf } },
					{ binding: 4, resource: { buffer: nwF32Buf } },
					{ binding: 5, resource: { buffer: fusedOutBuf } },
				],
			});
			const bgFusedQ4 = device.createBindGroup({
				layout: fusedPipes.depthMixStep.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uFusedQ4 } },
					{ binding: 1, resource: { buffer: nbBuf } },
					{ binding: 2, resource: { buffer: lastBuf } },
					{ binding: 3, resource: { buffer: qBuf } },
					{ binding: 4, resource: { buffer: nwF32Buf } },
					{ binding: 5, resource: { buffer: fusedOutBuf } },
				],
			});

			const t = await timeInterleavedAB(
				device,
				hasTimestamp,
				warmup,
				reps,
				() => {},
				(pass) => {
					pass.setPipeline(basePipes.attnRes);
					pass.setBindGroup(0, bgBaseQ1);
					for (let i = 0; i < 96; i++) pass.dispatchWorkgroups(1);
					pass.setBindGroup(0, bgBaseQ4);
					for (let i = 0; i < 24; i++) pass.dispatchWorkgroups(4);
				},
				() => {},
				(pass) => {
					pass.setPipeline(fusedPipes.depthMixStep);
					pass.setBindGroup(0, bgFusedQ1);
					for (let i = 0; i < 96; i++) pass.dispatchWorkgroups(1);
					pass.setBindGroup(0, bgFusedQ4);
					for (let i = 0; i < 24; i++) pass.dispatchWorkgroups(4);
				},
			);

			const bOut = await readF32(device, baseOutBuf, 4 * H);
			const fOut = await readF32(device, fusedOutBuf, 4 * H);
			const diff = maxAbsDiff(bOut, fOut);
			const okFin = checkAllFiniteNonZero(bOut).ok && checkAllFiniteNonZero(fOut).ok && diff < 2e-6;
			rows.push({
				name: "48-Visit Block AttnRes Sweep (96×Q1 + 24×Q4, S=8)",
				baselineDispatches: 120,
				fusedDispatches: 120,
				baselineMedianMs: t.baseMed,
				baselineMinMs: t.baseMin,
				fusedMedianMs: t.fusedMed,
				fusedMinMs: t.fusedMin,
				speedup: +(t.baseMed / Math.max(t.fusedMed, 0.001)).toFixed(2),
				msSaved: +(t.baseMed - t.fusedMed).toFixed(3),
				outputChecked: fOut.length,
				allFiniteNonZero: checkAllFiniteNonZero(bOut).ok && checkAllFiniteNonZero(fOut).ok,
				pass: okFin,
				maxAbsErr: diff,
				detail: `Direct A/B vs bf16-dense.ts attnRes · GPU-to-GPU maxΔ=${diff.toExponential(2)} · matched F32 output norm`,
			});
		}

		// ---- Benchmark 2: Full 48-Visit Static SConv + Block AttnRes Schedule (96 sconv + 97 AttnRes = 193 vs 97 fused) ----
		{
			const MAX_NB = 8;
			const rawStates = seededF32(MAX_NB * H, 0x3001, 0.5);
			const normBlocksInit = new Float32Array((MAX_NB + 1) * H);
			for (let b = 0; b < MAX_NB; b++) normBlocksInit.set(cpuUnweightedRmsNorm(rawStates.subarray(b * H, (b + 1) * H)), b * H);
			const convIn = seededF32(H, 0x3002, 0.4);
			const convW = packBf16(seededF32(H * 4, 0x3003, 0.3));
			const convStateInit = seededF32(3 * H, 0x3004, 0.3);
			const resInit = seededF32(H, 0x3005, 0.5);
			const queries = seededF32(3 * H, 0x3006, 0.5);
			const normW = seededF32(3 * H, 0x3007, 0.2);
			for (let i = 0; i < normW.length; i++) normW[i] = 1.0 + normW[i]!;
			const normBf16 = packBf16(normW);
			// Match the exact BF16 norm values on both sides of the paired benchmark.
			const normBits = new Uint32Array(normW.buffer);
			for (let i = 0; i < normBf16.length; i++) {
				normBits[2 * i] = (normBf16[i]! & 0xffff) << 16;
				normBits[2 * i + 1] = normBf16[i]! & 0xffff0000;
			}

			// Baseline buffers
			const bConvIn = track(makeStorage(device, convIn, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
			const bConvW = track(makeStorage(device, convW, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
			const bConvStInit = track(makeStorage(device, convStateInit, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST));
			const bConvSt = track(makeStorage(device, convStateInit, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC));
			const bConvOut = track(makeStorage(device, H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC));
			const bRawStates = track(makeStorage(device, rawStates, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC));
			const bQ = track(makeStorage(device, queries, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
			const bNW = track(makeStorage(device, normW, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
			const bOut = track(makeStorage(device, 3 * H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC));

			const uSconv = track(makeUniform(device, new Uint32Array([H, 0, 0, 0])));
			const bgSconv = device.createBindGroup({
				layout: basePipes.staticSconv.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uSconv } },
					{ binding: 1, resource: { buffer: bConvIn } },
					{ binding: 2, resource: { buffer: bConvW } },
					{ binding: 3, resource: { buffer: bConvSt } },
					{ binding: 4, resource: { buffer: bConvOut } },
				],
			});

			// Fused buffers
			const fNbInit = track(makeStorage(device, normBlocksInit, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST));
			const fNb = track(makeStorage(device, normBlocksInit, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC));
			const fSt = track(makeStorage(device, convStateInit, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC));
			const fResInit = track(makeStorage(device, resInit, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST));
			const fRes = track(makeStorage(device, resInit, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC));
			const fNwBf16 = track(makeStorage(device, normBf16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
			const fOut = track(makeStorage(device, 3 * H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC));

			// Minimal residual-add + state-slot copy shader so baseline executes the exact same residual work!
			const resAddPipe = device.createComputePipeline({
				layout: "auto",
				compute: {
					module: device.createShaderModule({
						code: /* wgsl */ `
struct P { n: u32, dst_off: u32, is_boundary: u32, push_off: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> conv_out: array<f32>;
@group(0) @binding(2) var<storage, read_write> res_io: array<f32>;
@group(0) @binding(3) var<storage, read_write> states: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.n) { return; }
  let prev = res_io[i];
  if (p.is_boundary != 0u) { states[p.push_off + i] = prev; }
  let r = select(conv_out[i] + prev, conv_out[i], p.is_boundary != 0u);
  res_io[i] = r;
  states[p.dst_off + i] = r;
}`,
					}),
					entryPoint: "main",
				},
			});

			const bResInit = track(makeStorage(device, resInit, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST));
			const bRes = track(makeStorage(device, resInit, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC));
			const bRawInit = track(makeStorage(device, rawStates, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST));

			// Build exact 48-visit Inkling 2 Mini schedule (88 Q=1 fused tails + 8 global Q=3 staticSconv+resAdd+depthMixStep + 1 final)
			const baseSteps: { resBg: GPUBindGroup; attnBg: GPUBindGroup; q: number }[] = [];
			const fusedSteps: (
				| { kind: "tail"; bg: GPUBindGroup }
				| { kind: "global3"; resBg: GPUBindGroup; stepBg: GPUBindGroup }
			)[] = [];
			const baseQCache = new Map<string, GPUBindGroup>();
			const baseResCache = new Map<string, GPUBindGroup>();
			const getBaseAttnBg = (S: number, Q: number) => {
				const key = `${S}_${Q}`;
				let bg = baseQCache.get(key);
				if (!bg) {
					const u = track(makeUniform(device, new Uint32Array([S, Q, H, 1])));
					bg = device.createBindGroup({
						layout: basePipes.attnRes.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: u } },
							{ binding: 1, resource: { buffer: bRawStates } },
							{ binding: 2, resource: { buffer: bQ } },
							{ binding: 3, resource: { buffer: bNW } },
							{ binding: 4, resource: { buffer: bOut } },
						],
					});
					baseQCache.set(key, bg);
				}
				return bg;
			};
			const getBaseResBg = (dstSlot: number, boundary: boolean, pushSlot: number) => {
				const key = `${dstSlot}_${boundary ? 1 : 0}_${pushSlot}`;
				let bg = baseResCache.get(key);
				if (!bg) {
					const u = track(makeUniform(device, new Uint32Array([H, dstSlot * H, boundary ? 1 : 0, pushSlot * H])));
					bg = device.createBindGroup({
						layout: resAddPipe.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: u } },
							{ binding: 1, resource: { buffer: bConvOut } },
							{ binding: 2, resource: { buffer: bRes } },
							{ binding: 3, resource: { buffer: bRawStates } },
						],
					});
					baseResCache.set(key, bg);
				}
				return bg;
			};

			const fusedTailCache = new Map<string, GPUBindGroup>();
			const getFusedTailBg = (nb: number, boundary: boolean) => {
				const key = `${nb}_${boundary ? 1 : 0}`;
				let bg = fusedTailCache.get(key);
				if (!bg) {
					const flags = 1 | (boundary ? 4 : 0) | 8;
					const u = track(makeUniform(device, new Uint32Array([nb, H, flags, 0, 0, 0, 0, 0])));
					bg = device.createBindGroup({
						layout: fusedPipes.depthMixConvTail.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: u } },
							{ binding: 1, resource: { buffer: fNb } },
							{ binding: 2, resource: { buffer: bConvIn } },
							{ binding: 3, resource: { buffer: bConvW } },
							{ binding: 4, resource: { buffer: fSt } },
							{ binding: 5, resource: { buffer: fRes } },
							{ binding: 6, resource: { buffer: bQ } },
							{ binding: 7, resource: { buffer: fNwBf16 } },
							{ binding: 8, resource: { buffer: fOut } },
						],
					});
					fusedTailCache.set(key, bg);
				}
				return bg;
			};
			const fResScratch = track(makeStorage(device, H * 4, GPUBufferUsage.STORAGE));
			const fusedQ3Cache = new Map<number, { resBg: GPUBindGroup; stepBg: GPUBindGroup }>();
			const getFusedQ3 = (nb: number) => {
				let entry = fusedQ3Cache.get(nb);
				if (!entry) {
					const uRes = track(makeUniform(device, new Uint32Array([H, 0, 0, 0])));
					const resBg = device.createBindGroup({
						layout: resAddPipe.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: uRes } },
							{ binding: 1, resource: { buffer: bConvOut } },
							{ binding: 2, resource: { buffer: fRes } },
							{ binding: 3, resource: { buffer: fResScratch } },
						],
					});
					const uStep = track(makeUniform(device, new Uint32Array([nb, 3, H, 1 | 8, nb, 0, 0, f32Bits(RMS_NORM_EPS)])));
					const stepBg = device.createBindGroup({
						layout: fusedPipes.depthMixStep.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: uStep } },
							{ binding: 1, resource: { buffer: fNb } },
							{ binding: 2, resource: { buffer: fRes } },
							{ binding: 3, resource: { buffer: bQ } },
							{ binding: 4, resource: { buffer: fNwBf16 } },
							{ binding: 5, resource: { buffer: fOut } },
						],
					});
					entry = { resBg, stepBg };
					fusedQ3Cache.set(nb, entry);
				}
				return entry;
			};

			// Schedule: 6 prelude (0..5) + 3x12 middle (6..17) + 6 postlude (18..23) = 48 visits
			const visitLayers = [
				0, 1, 2, 3, 4, 5,
				6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
				6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
				6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
				18, 19, 20, 21, 22, 23,
			];
			let nb = 0;
			for (let v = 0; v < 48; v++) {
				const layer = visitLayers[v]!;
				if (v === 18 || v === 30) nb = 1;
				const isBoundary = layer > 0 && layer % 6 === 0;
				const effNb = Math.min(nb, MAX_NB - 2);
				// Post-attention tail -> mlp_input (ALWAYS Q=1)
				baseSteps.push({
					resBg: getBaseResBg(isBoundary ? effNb + 1 : effNb, isBoundary, effNb),
					attnBg: getBaseAttnBg(effNb + (isBoundary ? 2 : 1), 1),
					q: 1,
				});
				fusedSteps.push({ kind: "tail", bg: getFusedTailBg(effNb, isBoundary) });
				if (isBoundary) nb = Math.min(nb + 1, MAX_NB - 2);

				// Post-MLP tail -> next visit's attention_input (Q=3 if next layer is global 5/11/17/23, else Q=1)
				const nextLayer = v + 1 < 48 ? visitLayers[v + 1]! : 23;
				const nextQ = nextLayer % 6 === 5 ? 3 : 1;
				const curNb = Math.min(nb, MAX_NB - 2);
				baseSteps.push({
					resBg: getBaseResBg(curNb, false, curNb),
					attnBg: getBaseAttnBg(curNb + 1, nextQ),
					q: nextQ,
				});
				if (nextQ === 1) {
					fusedSteps.push({ kind: "tail", bg: getFusedTailBg(curNb, false) });
				} else {
					const g3 = getFusedQ3(curNb);
					fusedSteps.push({ kind: "global3", resBg: g3.resBg, stepBg: g3.stepBg });
				}
			}
			// Final output_query step
			const finalNb = Math.min(nb, MAX_NB - 2);
			const uFinalBase = track(makeUniform(device, new Uint32Array([finalNb + 1, 1, H, 1])));
			const bgFinalBase = device.createBindGroup({
				layout: basePipes.attnRes.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uFinalBase } },
					{ binding: 1, resource: { buffer: bRawStates } },
					{ binding: 2, resource: { buffer: bQ } },
					{ binding: 3, resource: { buffer: bNW } },
					{ binding: 4, resource: { buffer: bOut } },
				],
			});
			const uFinalFused = track(makeUniform(device, new Uint32Array([finalNb, 1, H, 1 | 8, finalNb, 0, 0, f32Bits(RMS_NORM_EPS)])));
			const bgFinalFused = device.createBindGroup({
				layout: fusedPipes.depthMixStep.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uFinalFused } },
					{ binding: 1, resource: { buffer: fNb } },
					{ binding: 2, resource: { buffer: fRes } },
					{ binding: 3, resource: { buffer: bQ } },
					{ binding: 4, resource: { buffer: fNwBf16 } },
					{ binding: 5, resource: { buffer: fOut } },
				],
			});

			const fSconvBg = device.createBindGroup({
				layout: basePipes.staticSconv.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uSconv } },
					{ binding: 1, resource: { buffer: bConvIn } },
					{ binding: 2, resource: { buffer: bConvW } },
					{ binding: 3, resource: { buffer: fSt } },
					{ binding: 4, resource: { buffer: bConvOut } },
				],
			});
			const sconvWgs = Math.ceil(H / 64); // bf16-dense.ts staticSconv uses @workgroup_size(64)
			const resWgs = Math.ceil(H / 256); // resAddPipe uses @workgroup_size(256)
			const fusedDispCount = fusedSteps.reduce((acc, s) => acc + (s.kind === "tail" ? 1 : 3), 1);
			const baseDispCount = baseSteps.length * 3 + 1;

			const t = await timeInterleavedAB(
				device,
				hasTimestamp,
				warmup,
				reps,
				(enc) => {
					enc.copyBufferToBuffer(bConvStInit, 0, bConvSt, 0, convStateInit.byteLength);
					enc.copyBufferToBuffer(bResInit, 0, bRes, 0, resInit.byteLength);
					enc.copyBufferToBuffer(bRawInit, 0, bRawStates, 0, rawStates.byteLength);
				},
				(pass) => {
					for (let i = 0; i < baseSteps.length; i++) {
						const st = baseSteps[i]!;
						pass.setPipeline(basePipes.staticSconv);
						pass.setBindGroup(0, bgSconv);
						pass.dispatchWorkgroups(sconvWgs);
						pass.setPipeline(resAddPipe);
						pass.setBindGroup(0, st.resBg);
						pass.dispatchWorkgroups(resWgs);
						pass.setPipeline(basePipes.attnRes);
						pass.setBindGroup(0, st.attnBg);
						pass.dispatchWorkgroups(st.q);
					}
					pass.setPipeline(basePipes.attnRes);
					pass.setBindGroup(0, bgFinalBase);
					pass.dispatchWorkgroups(1);
				},
				(enc) => {
					enc.copyBufferToBuffer(bConvStInit, 0, fSt, 0, convStateInit.byteLength);
					enc.copyBufferToBuffer(fResInit, 0, fRes, 0, resInit.byteLength);
					enc.copyBufferToBuffer(fNbInit, 0, fNb, 0, normBlocksInit.byteLength);
				},
				(pass) => {
					for (let i = 0; i < fusedSteps.length; i++) {
						const st = fusedSteps[i]!;
						if (st.kind === "tail") {
							pass.setPipeline(fusedPipes.depthMixConvTail);
							pass.setBindGroup(0, st.bg);
							pass.dispatchWorkgroups(1);
						} else {
							pass.setPipeline(basePipes.staticSconv);
							pass.setBindGroup(0, fSconvBg);
							pass.dispatchWorkgroups(sconvWgs);
							pass.setPipeline(resAddPipe);
							pass.setBindGroup(0, st.resBg);
							pass.dispatchWorkgroups(resWgs);
							pass.setPipeline(fusedPipes.depthMixStep);
							pass.setBindGroup(0, st.stepBg);
							pass.dispatchWorkgroups(3);
						}
					}
					pass.setPipeline(fusedPipes.depthMixStep);
					pass.setBindGroup(0, bgFinalFused);
					pass.dispatchWorkgroups(1);
				},
			);

			const bOutF = await readF32(device, bOut, 3 * H);
			const fOutF = await readF32(device, fOut, 3 * H);
			const bResF = await readF32(device, bRes, H);
			const fResF = await readF32(device, fRes, H);
			const resDiff = maxAbsDiff(bResF, fResF);
			const outDiff = maxAbsDiff(bOutF, fOutF);
			const bState = await readF32(device, bConvSt, 3 * H);
			const fState = await readF32(device, fSt, 3 * H);
			const bBlocks = await readF32(device, bRawStates, finalNb * H);
			const fBlocks = await readF32(device, fNb, finalNb * H);
			const normalized = new Float32Array(finalNb * H);
			for (let b = 0; b < finalNb; b++) normalized.set(cpuUnweightedRmsNorm(bBlocks.subarray(b * H, (b + 1) * H)), b * H);
			const stateDiff = maxAbsDiff(bState, fState);
			const blockDiff = maxAbsDiff(normalized, fBlocks);
			const maxErr = Math.max(outDiff, resDiff, stateDiff, blockDiff);
			const bFin = checkAllFiniteNonZero(bOutF);
			const fFin = checkAllFiniteNonZero(fOutF);
			const fResFin = checkAllFiniteNonZero(fResF);
			rows.push({
				name: "48-Visit Component SConv + Residual + Block AttnRes (96 tails + final)",
				baselineDispatches: baseDispCount,
				fusedDispatches: fusedDispCount,
				baselineMedianMs: t.baseMed,
				baselineMinMs: t.baseMin,
				fusedMedianMs: t.fusedMed,
				fusedMinMs: t.fusedMin,
				speedup: +(t.baseMed / Math.max(t.fusedMed, 0.001)).toFixed(2),
				msSaved: +(t.baseMed - t.fusedMed).toFixed(3),
				outputChecked: (7 + finalNb) * H,
				allFiniteNonZero: bFin.ok && fFin.ok && fResFin.ok,
				pass: bFin.ok && fFin.ok && fResFin.ok && maxErr < 2e-6,
				maxAbsErr: maxErr,
				detail: `${baseDispCount} -> ${fusedDispCount} dispatches (${(baseDispCount / fusedDispCount).toFixed(1)}x fewer) · final output GPU-to-GPU Δ=${outDiff.toExponential(2)} · residual Δ=${resDiff.toExponential(2)} · conv state Δ=${stateDiff.toExponential(2)} · cached blocks Δ=${blockDiff.toExponential(2)}`,
			});
		}

		const r0 = rows[0]!;
		const r1 = rows[1]!;
		return {
			rows,
			summary: {
				attnRes120BaseMs: r0.baselineMedianMs,
				attnRes120FusedMs: r0.fusedMedianMs,
				attnRes120Speedup: r0.speedup,
				full48BaseMs: r1.baselineMedianMs,
				full48FusedMs: r1.fusedMedianMs,
				full48Speedup: r1.speedup,
				full48MsSaved: r1.msSaved,
			},
		};
	} finally {
		for (const b of bufs) b.destroy();
	}
}

function el<K extends keyof HTMLElementTagNameMap>(tag: K, attrs: Record<string, string> = {}, text?: string): HTMLElementTagNameMap[K] {
	const node = document.createElement(tag);
	for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
	if (text !== undefined) node.textContent = text;
	return node;
}

async function main() {
	const root = document.getElementById("app") ?? document.body;
	const status = el("div", { class: "sub", id: "status" }, "Initializing WebGPU and verifying fused depth-mix kernels...");
	root.append(el("h1", {}, "2.2 — Fused Single-Pass Inkling 2 Mini Depth-Mix (Cached AttnRes + SConv + RMSNorm)"), status);

	const params = new URLSearchParams(location.search);
	const AUTO = params.has("auto");
	const reps = clampInt(params.get("reps"), 9, 1, 30);
	const warmup = clampInt(params.get("warmup"), 2, 1, 10);

	const gpuErrors: string[] = [];
	let devicesCreated = 0;
	let devicesDestroyed = 0;
	let device: GPUDevice | null = null;
	const releaseDevice = () => {
		if (device) {
			try {
				device.destroy();
			} catch {
				/* ignore */
			}
			devicesDestroyed++;
			device = null;
		}
	};
	window.addEventListener("pagehide", releaseDevice);

	try {
		if (!navigator.gpu) throw new Error("WebGPU unavailable");
		const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
		if (!adapter) throw new Error("No WebGPU adapter");
		const hasSubgroups = adapter.features.has("subgroups");
		const hasTimestamp = adapter.features.has("timestamp-query");
		const requiredFeatures: GPUFeatureName[] = [];
		if (hasSubgroups) requiredFeatures.push("subgroups");
		if (hasTimestamp) requiredFeatures.push("timestamp-query");
		device = await adapter.requestDevice({
			requiredFeatures,
			requiredLimits: {
				maxBufferSize: adapter.limits.maxBufferSize,
				maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
			},
		});
		devicesCreated++;
		device.addEventListener("uncapturederror", (ev: any) => gpuErrors.push(ev.error?.message || String(ev.error)));
		device.pushErrorScope("validation");

		const wgPipes = createInklingDepthMixPipelines(device, { forceWorkgroup: true });
		const sgPipes = hasSubgroups ? createInklingDepthMixPipelines(device, { forceWorkgroup: false }) : null;
		const allCases: DepthMixCase[] = [];
		if (sgPipes) allCases.push(...(await runCorrectnessSuite(device, sgPipes)));
		allCases.push(...(await runCorrectnessSuite(device, wgPipes)));

		status.textContent = "Running interleaved paired A/B GPU-timestamp benchmark vs deployed bf16-dense.ts...";
		const { rows, summary } = await runPairedABBenchmarks(device, hasSubgroups, hasTimestamp, warmup, reps);
		await device.queue.onSubmittedWorkDone();

		const validationError = await device.popErrorScope();
		if (validationError) gpuErrors.push(validationError.message);
		const info = adapter.info;
		releaseDevice();

		const passed = allCases.filter((c) => c.pass).length;
		const worstMaxAbsErr = allCases.reduce((m, c) => Math.max(m, c.maxAbsErr), 0);
		const allValid = rows.length === 2 && rows.every((r) => r.pass && r.allFiniteNonZero && Number.isFinite(r.baselineMedianMs) && r.baselineMedianMs > 0 && Number.isFinite(r.fusedMedianMs) && r.fusedMedianMs > 0);
		const ok = gpuErrors.length === 0 && passed === allCases.length && allValid && devicesCreated === devicesDestroyed;

		const result: DepthMixBenchResult = {
			ok,
			adapter: { vendor: info.vendor, architecture: info.architecture, subgroups: hasSubgroups, timestampQuery: hasTimestamp },
			correctness: { passed, total: allCases.length, worstMaxAbsErr, cases: allCases },
			benchmarks: rows,
			summary,
			gpuLifecycle: { devicesCreated, devicesDestroyed },
			gpuErrors: [...gpuErrors],
			note: "Paired interleaved GPU-timestamp A/B against deployed bf16-dense.ts using seeded H=2304 weights & matched-state resets; measures isolated depth-mix + static sconv speedup (not full 18.89 GB end-to-end model generation).",
		};

		status.className = ok ? "sub" : "sub fail";
		status.textContent = `${info.vendor} / ${info.architecture} · ${passed}/${allCases.length} ${ok ? "PASS" : "FAIL"} · 48-visit schedule ${summary.full48BaseMs} -> ${summary.full48FusedMs} ms (${summary.full48Speedup}x, -${summary.full48MsSaved} ms/tok) · devices ${devicesCreated}/${devicesDestroyed} · GPU errors=${gpuErrors.length}`;

		const table = el("table");
		const thead = el("thead");
		const hr = el("tr");
		for (const h of ["Paired A/B Workload", "Dispatches", "bf16-dense.ts", "Fused depth-mix", "Speedup", "Valid"]) hr.append(el("th", {}, h));
		thead.append(hr);
		const tbody = el("tbody");
		for (const r of rows) {
			const tr = el("tr");
			tr.append(
				el("td", {}, r.name),
				el("td", {}, `${r.baselineDispatches} → ${r.fusedDispatches}`),
				el("td", {}, `${r.baselineMedianMs} ms`),
				el("td", {}, `${r.fusedMedianMs} ms`),
				el("td", {}, `${r.speedup}x (-${r.msSaved} ms)`),
				el("td", {}, r.pass ? `PASS (${r.outputChecked}, Δ=${r.maxAbsErr.toExponential(2)})` : "FAIL"),
			);
			tbody.append(tr);
		}
		table.append(thead, tbody);
		const wrap = el("div", { class: "table-wrap" });
		wrap.append(table);
		root.append(wrap, el("div", { class: "foot" }, result.note));

		if (AUTO) {
			await fetch("./done", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(result) });
		}
	} catch (err: any) {
		if (device) {
			const validationError = await device.popErrorScope().catch(() => null);
			if (validationError) gpuErrors.push(validationError.message);
		}
		releaseDevice();
		status.className = "sub fail";
		status.textContent = `ERROR: ${err?.message || String(err)}`;
		if (AUTO) {
			await fetch("./done", {
				method: "POST",
				headers: { "content-type": "application/json" },
				body: JSON.stringify({ ok: false, gpuLifecycle: { devicesCreated, devicesDestroyed }, gpuErrors: [...gpuErrors], error: err?.stack || String(err) }),
			});
		}
	}
}

main();
