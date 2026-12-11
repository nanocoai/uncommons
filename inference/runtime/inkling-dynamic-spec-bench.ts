// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Live Chrome WebGPU verification & real NVFP4/MXFP8 MoE K=1..8 bandwidth sweep for
// `InklingDynamicKController` (`inference/runtime/inkling-dynamic-spec.ts`).
//
// Measures REAL Apple Metal-3 / WebGPU grouped NVFP4 + MXFP8 MoE latency (H=2304, I=1152, E=128, topK=8)
// across K = 1..8 under BOTH Uniform (zipf=0) and Zipf (zipf=1.05) routing, then evaluates
// Static K=1 / K=4 / K=8 vs Routing-Aware Dynamic-K on a 200-step multi-regime workload.

import { INKLING_2_MINI_PUBLISHED_CONFIG, buildVisitSchedule } from "./inkling-real-types.ts";
import { NVFP4_OUTER_DENOM } from "../webgpu/fp-formats.ts";
import {
	EXPERT_TILE_BYTES,
	createGroupedMoePipelines,
	groupedDownWorkgroupsX,
	groupedGateUpWorkgroupsX,
	groupedMoeDims,
	groupedPlanUniform,
	maxGroupedTiles,
	reduceTokensUniform,
} from "../webgpu/nvfp4-grouped-moe.ts";
import {
	INKLING_MAX_SPEC_K,
	INKLING_MOE_EXPERTS,
	INKLING_MOE_TOPK,
	InklingDynamicKController,
	expectedCommittedTokens,
	expectedUniqueExpertsPerLayer,
	sampleRoutedExpertIds,
} from "./inkling-dynamic-spec.ts";

// Published layers0..19 use NVFP4; layers20..23 use MXFP8. The loop repeats layers6..17.
const visitSchedule = buildVisitSchedule(INKLING_2_MINI_PUBLISHED_CONFIG);
const nvVisits = visitSchedule.filter(v => v.layerIdx < 20).length;
const mxVisits = visitSchedule.length - nvVisits;

interface CheckResult {
	name: string;
	pass: boolean;
	detail: string;
}

interface MoeSweepRow {
	K: number;
	routing: "uniform" | "zipf";
	uniqueExperts: number;
	moe48Ms: number;
	estVerifyMs: number;
}

interface PolicyRow {
	policy: string;
	committedTokens: number;
	meanK: number;
	uniqueExpertsPerCommittedTok: number;
	totalStepMs: number;
	tokPerSec: number;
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

function postProgress(msg: string): void {
	const s = document.getElementById("status");
	if (s) s.textContent = msg;
	void fetch("./api/progress", {
		method: "POST",
		headers: { "content-type": "text/plain" },
		body: msg,
	}).catch(() => {});
}

function toOwnedAb(view: ArrayBufferView): ArrayBuffer {
	const ab = new ArrayBuffer((view.byteLength + 3) & ~3);
	new Uint8Array(ab).set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
	return ab;
}

/**
 * Measure REAL WebGPU NVFP4 + MXFP8 grouped MoE GPU latency (H=2304, I=1152, E=128, topK=8)
 * across K=1..8 for Uniform (zipf=0.0) and Zipf (zipf=1.05) routing.
 * Projects 48-visit MoE cost by scaling two separately timed single-layer kernels by44/4.
 */
async function measureRealMoeSweep(
	device: GPUDevice,
	hasTimestamp: boolean,
): Promise<{ rows: MoeSweepRow[]; nvfp4ByK: Record<string, number>; mxfp8ByK: Record<string, number>; verifiedValues: number; maxAbsOutput: number }> {
	const H = 2304;
	const I = 1152;
	const E = INKLING_MOE_EXPERTS;
	const topK = INKLING_MOE_TOPK;
	const maxK = INKLING_MAX_SPEC_K;

	const pipes = createGroupedMoePipelines(device, { gateCap: INKLING_2_MINI_PUBLISHED_CONFIG.mlpGateSoftcap, upCap: INKLING_2_MINI_PUBLISHED_CONFIG.mlpUpSoftcap });
	const owned: GPUBuffer[] = [];
	const mk = (size: number, usage: GPUBufferUsageFlags) => {
		const b = device.createBuffer({ size: Math.max(4, (size + 3) & ~3), usage });
		owned.push(b);
		return b;
	};

	const tileBytes = (patternBytes: number, count: number, format: "raw" | "fp8" | "nvscale" | "mxscale" = "raw"): GPUBuffer => {
		const pat = new Uint8Array(patternBytes);
		let s = 0x9e3779b9;
		for (let i = 0; i < patternBytes; i++) {
			s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
			let value = (s >>> 24) & 0xff;
			if (format === "fp8" && (value & 0x7f) === 0x7f) value &= 0xfe;
			if (format === "nvscale") value = 0x70 + (value & 7); // Positive FP8 scales 128..240.
			if (format === "mxscale") value = 122; // E8M0 2^-5; avoids NaN and overflow.
			pat[i] = value;
		}
		const sb = device.createBuffer({ size: patternBytes, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
		device.queue.writeBuffer(sb, 0, pat);
		const dst = mk(patternBytes * count, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
		const enc = device.createCommandEncoder();
		for (let i = 0; i < count; i++) enc.copyBufferToBuffer(sb, 0, dst, i * patternBytes, patternBytes);
		device.queue.submit([enc.finish()]);
		sb.destroy();
		return dst;
	};

	// Allocate 1 full-shape NVFP4 layer (~574 MB) + 1 full-shape MXFP8 layer (~1.05 GB) — distinct experts per layer
	const nvW13Bytes = (2 * I * H) / 2;
	const nvS13Bytes = (2 * I * H) / 16;
	const nvW2Bytes = (H * I) / 2;
	const nvS2Bytes = (H * I) / 16;
	const mxW13Bytes = 2 * I * H;
	const mxS13Bytes = (2 * I * H) / 32;
	const mxW2Bytes = H * I;
	const mxS2Bytes = (H * I) / 32;

	const nvW13 = tileBytes(nvW13Bytes, E);
	const nvS13 = tileBytes(nvS13Bytes, E, "nvscale");
	const nvW2 = tileBytes(nvW2Bytes, E);
	const nvS2 = tileBytes(nvS2Bytes, E, "nvscale");
	const nvExpScale = mk(E * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
	device.queue.writeBuffer(nvExpScale, 0, new Float32Array(E).fill(1 / NVFP4_OUTER_DENOM));

	const mxW13 = tileBytes(mxW13Bytes, E, "fp8");
	const mxS13 = tileBytes(mxS13Bytes, E, "mxscale");
	const mxW2 = tileBytes(mxW2Bytes, E, "fp8");
	const mxS2 = tileBytes(mxS2Bytes, E, "mxscale");

	const xBuf = mk(maxK * H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
	device.queue.writeBuffer(xBuf, 0, new Float32Array(maxK * H).fill(0.05));
	const midBuf = mk(maxK * topK * I * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
	const pairBuf = mk(maxK * topK * H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
	const outBuf = mk(maxK * H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
	const outRead = mk(maxK * H * 4, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
	let verifiedValues = 0;
	let maxAbsOutput = 0;
	const routeIdsBuf = mk(maxK * topK * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
	const routeWBuf = mk(maxK * topK * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
	device.queue.writeBuffer(routeWBuf, 0, new Float32Array(maxK * topK).fill(1 / topK));

	const maxT = maxGroupedTiles(maxK, topK, E);
	const tilesBuf = mk(maxT * EXPERT_TILE_BYTES, GPUBufferUsage.STORAGE);
	const indGu = mk(12, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT);
	const indDn = mk(12, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT);
	const planU = mk(32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
	const nvGuU = mk(32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
	const nvDnU = mk(32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
	const mxGuU = mk(32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
	const mxDnU = mk(32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
	const redU = mk(16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);

	const tsQuery = hasTimestamp ? device.createQuerySet({ type: "timestamp", count: 2 }) : null;
	const tsRes = hasTimestamp ? mk(16, GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC) : null;
	const tsRead = hasTimestamp ? mk(16, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ) : null;

	const guWgX = groupedGateUpWorkgroupsX(I);
	const dnWgX = groupedDownWorkgroupsX(H);

	const runOne = async (mode: "nvfp4" | "mxfp8", K: number, routeIds: Uint32Array): Promise<number> => {
		const mT = maxGroupedTiles(K, topK, E);
		device.queue.writeBuffer(routeIdsBuf, 0, toOwnedAb(routeIds));
		device.queue.writeBuffer(planU, 0, toOwnedAb(groupedPlanUniform(K, topK, E, guWgX, dnWgX)));
		device.queue.writeBuffer(nvGuU, 0, toOwnedAb(groupedMoeDims("nvfp4", I, H, topK, mT)));
		device.queue.writeBuffer(nvDnU, 0, toOwnedAb(groupedMoeDims("nvfp4", H, I, topK, mT)));
		device.queue.writeBuffer(mxGuU, 0, toOwnedAb(groupedMoeDims("mxfp8", I, H, topK, mT)));
		device.queue.writeBuffer(mxDnU, 0, toOwnedAb(groupedMoeDims("mxfp8", H, I, topK, mT)));
		device.queue.writeBuffer(redU, 0, toOwnedAb(reduceTokensUniform(K, H, topK, false)));

		const t0 = performance.now();
		const enc = device.createCommandEncoder();
		enc.clearBuffer(midBuf);
		enc.clearBuffer(pairBuf);
		enc.clearBuffer(outBuf);
		const p1 = enc.beginComputePass(tsQuery ? { timestampWrites: { querySet: tsQuery, beginningOfPassWriteIndex: 0 } } : {});
		p1.setPipeline(pipes.buildTiles);
		p1.setBindGroup(
			0,
			device.createBindGroup({
				layout: pipes.buildTiles.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: planU } },
					{ binding: 1, resource: { buffer: routeIdsBuf } },
					{ binding: 2, resource: { buffer: tilesBuf } },
					{ binding: 3, resource: { buffer: indGu } },
					{ binding: 4, resource: { buffer: indDn } },
				],
			}),
		);
		p1.dispatchWorkgroups(1);
		p1.end();

		const p2 = enc.beginComputePass(tsQuery ? { timestampWrites: { querySet: tsQuery, endOfPassWriteIndex: 1 } } : {});
		if (mode === "nvfp4") {
			p2.setPipeline(pipes.nvfp4GateUp);
			p2.setBindGroup(
				0,
				device.createBindGroup({
					layout: pipes.nvfp4GateUp.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: nvW13 } },
						{ binding: 1, resource: { buffer: nvS13 } },
						{ binding: 2, resource: { buffer: xBuf } },
						{ binding: 3, resource: { buffer: midBuf } },
						{ binding: 4, resource: { buffer: nvGuU } },
						{ binding: 5, resource: { buffer: tilesBuf } },
						{ binding: 6, resource: { buffer: nvExpScale } },
					],
				}),
			);
			p2.dispatchWorkgroupsIndirect(indGu, 0);

			p2.setPipeline(pipes.nvfp4Down);
			p2.setBindGroup(
				0,
				device.createBindGroup({
					layout: pipes.nvfp4Down.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: nvW2 } },
						{ binding: 1, resource: { buffer: nvS2 } },
						{ binding: 2, resource: { buffer: midBuf } },
						{ binding: 3, resource: { buffer: pairBuf } },
						{ binding: 4, resource: { buffer: nvDnU } },
						{ binding: 5, resource: { buffer: tilesBuf } },
						{ binding: 6, resource: { buffer: routeWBuf } },
						{ binding: 7, resource: { buffer: nvExpScale } },
					],
				}),
			);
			p2.dispatchWorkgroupsIndirect(indDn, 0);
		} else {
			p2.setPipeline(pipes.mxfp8GateUp);
			p2.setBindGroup(
				0,
				device.createBindGroup({
					layout: pipes.mxfp8GateUp.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: mxW13 } },
						{ binding: 1, resource: { buffer: mxS13 } },
						{ binding: 2, resource: { buffer: xBuf } },
						{ binding: 3, resource: { buffer: midBuf } },
						{ binding: 4, resource: { buffer: mxGuU } },
						{ binding: 5, resource: { buffer: tilesBuf } },
					],
				}),
			);
			p2.dispatchWorkgroupsIndirect(indGu, 0);

			p2.setPipeline(pipes.mxfp8Down);
			p2.setBindGroup(
				0,
				device.createBindGroup({
					layout: pipes.mxfp8Down.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: mxW2 } },
						{ binding: 1, resource: { buffer: mxS2 } },
						{ binding: 2, resource: { buffer: midBuf } },
						{ binding: 3, resource: { buffer: pairBuf } },
						{ binding: 4, resource: { buffer: mxDnU } },
						{ binding: 5, resource: { buffer: tilesBuf } },
						{ binding: 6, resource: { buffer: routeWBuf } },
					],
				}),
			);
			p2.dispatchWorkgroupsIndirect(indDn, 0);
		}
		p2.setPipeline(pipes.reduceTokens);
		p2.setBindGroup(
			0,
			device.createBindGroup({
				layout: pipes.reduceTokens.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: redU } },
					{ binding: 1, resource: { buffer: pairBuf } },
					{ binding: 2, resource: { buffer: outBuf } },
				],
			}),
		);
		p2.dispatchWorkgroups(Math.ceil(H / 64), K);
		p2.end();
		// Validation readback is outside the timed GPU interval.
		enc.copyBufferToBuffer(outBuf, 0, outRead, 0, K * H * 4);

		if (tsQuery && tsRes && tsRead) {
			enc.resolveQuerySet(tsQuery, 0, 2, tsRes, 0);
			enc.copyBufferToBuffer(tsRes, 0, tsRead, 0, 16);
		}
		device.queue.submit([enc.finish()]);
		await outRead.mapAsync(GPUMapMode.READ);
		try {
			const values = new Float32Array(outRead.getMappedRange(), 0, K * H);
			for (let token = 0; token < K; token++) {
				let nonzero = false;
				for (let h = 0; h < H; h++) {
					const value = values[token * H + h]!;
					if (!Number.isFinite(value)) throw new Error(`Nonfinite ${mode} K=${K} output`);
					nonzero ||= value !== 0;
					maxAbsOutput = Math.max(maxAbsOutput, Math.abs(value));
				}
				if (!nonzero) throw new Error(`Missing ${mode} K=${K} output row`);
			}
			verifiedValues += values.length;
		} finally { outRead.unmap(); }
		if (tsRead) {
			await tsRead.mapAsync(GPUMapMode.READ);
			const ns = new BigInt64Array(tsRead.getMappedRange());
			const ms = Number(ns[1]! - ns[0]!) / 1e6;
			tsRead.unmap();
			return ms;
		}
		await device.queue.onSubmittedWorkDone();
		return performance.now() - t0;
	};

	const rows: MoeSweepRow[] = [];
	const nvfp4ByK: Record<string, number> = {};
	const mxfp8ByK: Record<string, number> = {};
	// Hypothetical non-MoE floor, not a measured full-model verify trace.
	const nonMoeFloor = (K: number) => 14.5 + 2.2 * K;

	try {
		for (const routing of ["uniform", "zipf"] as const) {
			const zipfExp = routing === "uniform" ? 0.0 : 1.05;
			for (let K = 1; K <= maxK; K++) {
				const nvSamples: number[] = [];
				const mxSamples: number[] = [];
				let uSum = 0;
				// Warmup
				const warm = sampleRoutedExpertIds(K, topK, E, zipfExp, 100 + K);
				await runOne("nvfp4", K, warm.routeIds);
				await runOne("mxfp8", K, warm.routeIds);
				for (let r = 0; r < 5; r++) {
					const samp = sampleRoutedExpertIds(K, topK, E, zipfExp, 1000 * (routing === "zipf" ? 2 : 1) + K * 31 + r);
					uSum += samp.uniqueExperts;
					nvSamples.push(await runOne("nvfp4", K, samp.routeIds));
					mxSamples.push(await runOne("mxfp8", K, samp.routeIds));
				}
				const nvMed = median(nvSamples);
				const mxMed = median(mxSamples);
				const moe48Ms = nvVisits * nvMed + mxVisits * mxMed;
				nvfp4ByK[`${routing}_k${K}`] = Number(nvMed.toFixed(3));
				mxfp8ByK[`${routing}_k${K}`] = Number(mxMed.toFixed(3));
				rows.push({
					K,
					routing,
					uniqueExperts: Number((uSum / 5).toFixed(1)),
					moe48Ms: Number(moe48Ms.toFixed(2)),
					estVerifyMs: Number((nonMoeFloor(K) + moe48Ms).toFixed(2)),
				});
			}
		}
	} finally {
		tsQuery?.destroy();
		for (const b of owned) b.destroy();
	}
	return { rows, nvfp4ByK, mxfp8ByK, verifiedValues, maxAbsOutput };
}

async function main(): Promise<void> {
	const root = document.getElementById("root")!;
	const checks: CheckResult[] = [];
	const gpuErrors: string[] = [];
	let devicesCreated = 0;
	let devicesDestroyed = 0;
	let device: GPUDevice | null = null;
	let scopesOpen = false;
	const collectGpuErrors = async () => {
		if (!device || !scopesOpen) return;
		const errors = await Promise.all([device.popErrorScope(), device.popErrorScope()]);
		scopesOpen = false;
		for (const e of errors) if (e) gpuErrors.push(e.message);
	};
	let adapterLabel = "unknown";

	const releaseDevice = () => {
		if (device) {
			device.destroy();
			device = null;
			devicesDestroyed++;
		}
	};

	try {
		// 1. Exact expectedCommittedTokens identity
		postProgress("1/4 Verifying Dynamic-K math, optimality & online calibration...");
		{
			const eZero = expectedCommittedTokens([0, 0, 0, 0, 0, 0, 0], 8);
			const eOne = expectedCommittedTokens([1, 1, 1, 1, 1, 1, 1], 8);
			const eHalf = expectedCommittedTokens([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], 4); // 1 + 0.5 + 0.25 + 0.125 = 1.875
			const pass = Math.abs(eZero - 1) < 1e-9 && Math.abs(eOne - 8) < 1e-9 && Math.abs(eHalf - 1.875) < 1e-9;
			checks.push({
				name: "expected-committed-closed-form",
				pass,
				detail: `p=0:${eZero.toFixed(3)} p=1:${eOne.toFixed(3)} p=0.5@K4:${eHalf.toFixed(4)}`,
			});
		}

		// 2. Monotonicity & optimality across confidence regimes
		{
			const ctrl = new InklingDynamicKController();
			const hi = ctrl.chooseOptimalK({ probs: [0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95] });
			const mid = ctrl.chooseOptimalK({ probs: [0.85, 0.8, 0.7, 0.35, 0.2, 0.1, 0.1] });
			const lo = ctrl.chooseOptimalK({ probs: [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1] });
			const earlyStop = ctrl.shouldStopDrafting([0.1, 0.1]);
			const keepGoing = !ctrl.shouldStopDrafting([0.96, 0.96]);
			const pass = hi.chosenK >= 7 && mid.chosenK >= 3 && mid.chosenK <= 5 && lo.chosenK === 1 && earlyStop && keepGoing;
			checks.push({
				name: "regime-optimality-and-early-stop",
				pass,
				detail: `hiK=${hi.chosenK} midK=${mid.chosenK} loK=${lo.chosenK} earlyStop=${earlyStop} keepGoing=${keepGoing}`,
			});
		}

		// 3. Online margin calibration & EMA latency convergence under regime shift
		{
			const ctrl = new InklingDynamicKController({ latencyEmaAlpha: 0.3, calibrationLr: 0.15 });
			// Feed shifted observations: margin=0.0 actually gets rejected (y=0), margin=+3.0 gets accepted (y=1)
			for (let i = 0; i < 20; i++) {
				ctrl.observe({ K: 4, accepted: 0, verifyMs: 42.0, margins: [-0.5, -0.5, -0.5] });
				ctrl.observe({ K: 4, accepted: 3, verifyMs: 42.0, margins: [3.0, 3.0, 3.0] });
			}
			const cal = ctrl.calibrateMargins([-0.5, 3.0]);
			const stats = ctrl.getStats();
			const pass = cal[0]! < 0.35 && cal[1]! > 0.9 && Math.abs(stats.emaVerifyMs[4]! - 42.0) < 0.5 && stats.steps === 40;
			checks.push({
				name: "online-calibration-and-ema-convergence",
				pass,
				detail: `p(-0.5)=${cal[0]!.toFixed(3)} p(+3.0)=${cal[1]!.toFixed(3)} emaK4=${stats.emaVerifyMs[4]!.toFixed(2)}ms`,
			});
		}

		// 4. Coupon occupancy vs empirical Uniform & Zipf unique-expert scaling
		{
			let uniSum = 0;
			let zipfSum = 0;
			for (let r = 0; r < 20; r++) {
				uniSum += sampleRoutedExpertIds(8, 8, 128, 0.0, 500 + r).uniqueExperts;
				zipfSum += sampleRoutedExpertIds(8, 8, 128, 1.05, 600 + r).uniqueExperts;
			}
			const uniEmp = uniSum / 20;
			const zipfEmp = zipfSum / 20;
			const uniPred = expectedUniqueExpertsPerLayer(8, 128, 8, 1.0);
			const pass = Math.abs(uniEmp - uniPred) < 3.0 && zipfEmp < uniEmp * 0.85;
			checks.push({
				name: "unique-expert-occupancy-uniform-vs-zipf",
				pass,
				detail: `K=8 uniform emp=${uniEmp.toFixed(1)} vs pred=${uniPred.toFixed(1)}; zipf(1.05)=${zipfEmp.toFixed(1)} (-${((1 - zipfEmp / uniEmp) * 100).toFixed(0)}% experts)`,
			});
		}

		// 5. Real Chrome WebGPU full-shape NVFP4 + MXFP8 grouped MoE sweep (K=1..8, Uniform vs Zipf)
		postProgress("2/4 Measuring REAL Chrome WebGPU NVFP4+MXFP8 MoE latency across K=1..8 (Uniform vs Zipf)...");
		const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
		if (!adapter) throw new Error("WebGPU adapter unavailable");
		adapterLabel = `${adapter.info.vendor || "gpu"} / ${adapter.info.architecture || "webgpu"}`;
		const features: GPUFeatureName[] = [];
		if (adapter.features.has("subgroups")) features.push("subgroups");
		if (adapter.features.has("timestamp-query")) features.push("timestamp-query");
		device = await adapter.requestDevice({
			requiredFeatures: features,
			requiredLimits: {
				maxBufferSize: Math.min(adapter.limits.maxBufferSize, 2 * 1024 * 1024 * 1024),
				maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 1024 * 1024 * 1024),
			},
		});
		devicesCreated++;
		device.addEventListener("uncapturederror", (ev) => gpuErrors.push(ev.error.message));
		device.pushErrorScope("out-of-memory");
		device.pushErrorScope("validation");
		scopesOpen = true;

		const sweep = await measureRealMoeSweep(device, adapter.features.has("timestamp-query"));
		await collectGpuErrors();
		if (gpuErrors.length) throw new Error(gpuErrors.join("; "));
		releaseDevice();

		const zipfRows = sweep.rows.filter((r) => r.routing === "zipf");
		const uniRows = sweep.rows.filter((r) => r.routing === "uniform");
		const zipfK8 = zipfRows.find((r) => r.K === 8)!;
		const uniK8 = uniRows.find((r) => r.K === 8)!;
		const zipfK1 = zipfRows.find((r) => r.K === 1)!;
		checks.push({
			name: "live-gpu-moe-k1-to-k8-sweep",
			pass: zipfK1.moe48Ms > 0 && zipfK8.moe48Ms > zipfK1.moe48Ms && zipfK8.uniqueExperts < uniK8.uniqueExperts,
			detail: `Zipf 48v MoE: K=1 ${zipfK1.moe48Ms}ms (8 exp) -> K=8 ${zipfK8.moe48Ms}ms (${zipfK8.uniqueExperts} exp) vs Uniform K=8 ${uniK8.moe48Ms}ms (${uniK8.uniqueExperts} exp)`,
		});

		// 6. 200-step simulation using projected MoE costs and a hypothetical non-MoE floor
		postProgress("3/4 Benchmarking Static K=1/K=4/K=8 vs Dynamic-K on 200-step multi-regime workload...");
		const zipfCurve: Record<number, number> = {};
		const zipfUnique: Record<number, number> = {};
		for (const r of zipfRows) {
			zipfCurve[r.K] = r.estVerifyMs;
			zipfUnique[r.K] = r.uniqueExperts;
		}
		const draftBodyMs = 2.5;
		const draftPerTokMs = 0.9; // hypothetical cost assumption, not a fit to measured drafter latency

		// Deterministic 200-step multi-regime trace: 40% high-conf syntax (p=0.93), 35% mid-conf reasoning (p=0.68), 25% hard branch (p=0.22)
		let rs = 20260425;
		const rand = () => {
			rs = (Math.imul(rs, 1664525) + 1013904223) >>> 0;
			return rs / 0x100000000;
		};
		const trace: { probs: number[]; actualAcceptAtK: number[] }[] = [];
		for (let step = 0; step < 200; step++) {
			const bucket = step % 20;
			const baseP = bucket < 8 ? 0.93 : bucket < 15 ? 0.68 : 0.22;
			const probs: number[] = [];
			for (let j = 0; j < 7; j++) probs.push(Math.max(0.05, Math.min(0.98, baseP * Math.pow(0.97, j))));
			// Draw a single coupled acceptance streak so all policies face identical ground-truth drafts
			let streak = 0;
			for (let j = 0; j < 7; j++) {
				if (rand() < probs[j]!) streak++;
				else break;
			}
			const actualAcceptAtK: number[] = [0];
			for (let k = 1; k <= 8; k++) actualAcceptAtK[k] = Math.min(streak, k - 1);
			trace.push({ probs, actualAcceptAtK });
		}

		const evalPolicy = (label: string, chooseK: (probs: number[]) => number): PolicyRow => {
			let committed = 0;
			let totalMs = 0;
			let totalK = 0;
			let totalUniqueExp = 0;
			for (const item of trace) {
				const k = chooseK(item.probs);
				const acc = item.actualAcceptAtK[k]!;
				committed += acc + 1;
				totalK += k;
				totalUniqueExp += zipfUnique[k]!;
				const dMs = k > 1 ? draftBodyMs + draftPerTokMs * (k - 1) : 0;
				totalMs += dMs + zipfCurve[k]!;
			}
			return {
				policy: label,
				committedTokens: committed,
				meanK: Number((totalK / trace.length).toFixed(2)),
				uniqueExpertsPerCommittedTok: Number((totalUniqueExp / committed).toFixed(2)),
				totalStepMs: Number(totalMs.toFixed(1)),
				tokPerSec: Number(((committed * 1000) / totalMs).toFixed(2)),
			};
		};

		const ctrl = new InklingDynamicKController({ draftBodyMs, draftPerTokMs, routingOverlapScale: 0.72 });
		ctrl.seedVerifyCurve(zipfCurve);

		const statics = Array.from({ length: INKLING_MAX_SPEC_K }, (_,i) => evalPolicy(`Static K=${i+1}`, () => i+1));
		const polDyn = evalPolicy("Dynamic-K (routing-aware)", (probs) => ctrl.chooseOptimalK({ probs }).chosenK);
		const policies = [...statics, polDyn];
		const bestStaticTps = Math.max(...statics.map(p => p.tokPerSec));
		// Validate the decision against the same measured Zipf cost curve used by the simulation.
		const optimal = trace.every(({probs}) => {
			const decision = ctrl.chooseOptimalK({probs});
			const best = Math.max(...Array.from({length:8}, (_,i) => expectedCommittedTokens(probs,i+1)*1000/(ctrl.estimateDraftMs(i)+zipfCurve[i+1]!)));
			return Math.abs(decision.expectedTokPerSec-best) < 1e-9;
		});
		checks.push({ name:"policy-selection-matches-cost-curve", pass:optimal,
			detail:`200 decisions checked against all8 widths; modelled Dynamic-K ${polDyn.tokPerSec} vs best static ${bestStaticTps} tok/s` });
		checks.push({ name:"timed-gpu-output-values", pass:sweep.verifiedValues===1_990_656 && Number.isFinite(sweep.maxAbsOutput) && sweep.maxAbsOutput>0,
			detail:`${sweep.verifiedValues} finite values; every token row nonzero; maxAbs=${sweep.maxAbsOutput}` });

		// 7. GPU lifecycle & zero errors
		checks.push({
			name: "gpu-lifecycle-zero-errors",
			pass: devicesCreated === 1 && devicesDestroyed === 1 && gpuErrors.length === 0,
			detail: `devices=${devicesCreated}/${devicesDestroyed} gpuErrors=${gpuErrors.length}`,
		});

		const passed = checks.filter((c) => c.pass).length;
		const ok = passed === checks.length && gpuErrors.length === 0;
		const payload = {
			ok,
			adapter: adapterLabel,
			checksPassed: passed,
			checksTotal: checks.length,
			gpuLifecycle: { devicesCreated, devicesDestroyed },
			gpuErrors,
			checks,
			moeSweep: sweep.rows,
			verifiedValues: sweep.verifiedValues,
			maxAbsOutput: sweep.maxAbsOutput,
			visitWeights: { nvfp4:nvVisits, mxfp8:mxVisits },
			singleLayerMs: { nvfp4: sweep.nvfp4ByK, mxfp8: sweep.mxfp8ByK },
			policies,
			note: "MoE48 costs project separately timed single-layer NVFP4 x44 + MXFP8 x4 full-shape (H=2304, I=1152, E=128, topK=8) dispatches; non-MoE verify floor (14.5 + 2.2*K ms) and multi-regime acceptance traces are synthetic analytical compositions, not trained-weight end-to-end text.",
		};

		const statusEl = document.getElementById("status")!;
		statusEl.textContent = `${adapterLabel} · ${passed}/${checks.length} ${ok ? "PASS" : "FAIL"} · Modelled Dynamic-K ${polDyn.tokPerSec} est. tok/s (+${(((polDyn.tokPerSec / bestStaticTps) - 1) * 100).toFixed(1)}% vs best static) · devices ${devicesCreated}/${devicesDestroyed} · GPU errs=${gpuErrors.length}`;
		statusEl.className = ok ? "sub ok" : "sub fail";

		// Render Checks + Policy comparison tables (DOM only, zero innerHTML)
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
			return tbl;
		};

		root.append(
			el("h2", "Verification Checks"),
			mkTable(
				["Check", "Status", "Detail"],
				checks.map((c) => [c.name, c.pass ? "PASS" : "FAIL", c.detail]),
			),
			el("h2", "200-Step Multi-Regime Speculative Policy Comparison (Projected Zipf MoE Costs)"),
			mkTable(
				["Policy", "Mean K", "Committed", "Unique Experts / Tok", "Est. tok/s"],
				policies.map((p) => [p.policy, String(p.meanK), String(p.committedTokens), String(p.uniqueExpertsPerCommittedTok), String(p.tokPerSec)]),
			),
		);

		await fetch("./api/result", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify(payload),
		});
	} catch (err: unknown) {
		await collectGpuErrors();
		releaseDevice();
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
