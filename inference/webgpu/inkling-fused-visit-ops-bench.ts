// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Live Chrome WebGPU parity + isolated & sustained 64-token back-to-back paired interleaved A/B
// for `inkling-fused-visit-ops.ts` (Lever 2 small-op fusion & single-pass elimination of ~103 pass splits).

import {
	INKLING_2_MINI_PUBLISHED_CONFIG,
	buildVisitSchedule,
} from "../runtime/inkling-real-types.ts";
import {
	attnResParams,
	createBf16DensePipelines,
	referenceDynamicSconv,
	referenceStaticSconv,
	sconvParams,
} from "./bf16-dense.ts";
import { packBf16 } from "./dspark-verify.ts";
import { cpuUnweightedRmsNorm, createInklingDepthMixPipelines } from "./inkling-depth-mix.ts";
import {
	copyVec4Params,
	copyVec4Workgroups,
	cpuDepthMixConvTailMultiQ,
	createInklingFusedVisitPipelines,
	crossPassMessagesCachedParams,
	depthMixConvTailMultiQParams,
	kvSconvPackDynamicParams,
	kvSconvPackStaticParams,
	kvSconvPackWorkgroups,
	msgGateDownFusedNormParams,
	msgGatePostNormVec4Params,
	msgGatePostNormVec4Workgroups,
} from "./inkling-fused-visit-ops.ts";
import {
	cpuCrossPassMessages,
	cpuMessageGateNorm,
	createInklingLoopRouterPipelines,
} from "./inkling-loop-router.ts";

interface CheckResult {
	name: string;
	pass: boolean;
	maxErr: number;
	limit: number;
	detail: string;
}

interface PairedAbRow {
	regime: string;
	tokensPerRun: number;
	baselinePasses: number;
	fusedPasses: number;
	baselineDispatches: number;
	fusedDispatches: number;
	baselineGpuMsTok: number;
	fusedGpuMsTok: number;
	baselineWallMsTok: number;
	fusedWallMsTok: number;
	gpuSpeedupRatio: number;
	wallSpeedupRatio: number;
	gpuSavedMsTok: number;
}

const PACK_ATTN_PREP_WGSL = /* wgsl */ `
struct PackParams { nQ: u32, nKV: u32, nR: u32, _p0: u32 }
@group(0) @binding(0) var<uniform> p: PackParams;
@group(0) @binding(1) var<storage, read> Q: array<f32>;
@group(0) @binding(2) var<storage, read> K: array<f32>;
@group(0) @binding(3) var<storage, read> V: array<f32>;
@group(0) @binding(4) var<storage, read> R: array<f32>;
@group(0) @binding(5) var<storage, read_write> Out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let i = gid.x;
	let o1 = p.nQ;
	let o2 = o1 + p.nKV;
	let o3 = o2 + p.nKV;
	let tot = o3 + p.nR;
	if (i >= tot) { return; }
	if (i < o1) { Out[i] = Q[i]; }
	else if (i < o2) { Out[i] = K[i - o1]; }
	else if (i < o3) { Out[i] = V[i - o2]; }
	else { Out[i] = R[i - o3]; }
}`;

const VEC_ADD_INPLACE_WGSL = /* wgsl */ `
struct AddParams { len: u32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> p: AddParams;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read_write> B: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let i = gid.x;
	if (i < p.len) { B[i] = B[i] + A[i]; }
}`;

const VEC_ADD_WGSL = /* wgsl */ `
struct AddParams { len: u32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> p: AddParams;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let i = gid.x;
	if (i < p.len) { Out[i] = A[i] + B[i]; }
}`;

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

async function main(): Promise<void> {
	const root = document.getElementById("root")!;
	const checks: CheckResult[] = [];
	const abRows: PairedAbRow[] = [];
	const gpuErrors: string[] = [];
	let devicesCreated = 0;
	let devicesDestroyed = 0;
	let device: GPUDevice | null = null;
	let adapterLabel = "unknown";

	const releaseDevice = () => {
		if (device) {
			device.destroy();
			device = null;
			devicesDestroyed++;
		}
	};

	try {
		const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
		if (!adapter) throw new Error("WebGPU adapter unavailable");
		adapterLabel = `${adapter.info.vendor || "gpu"} / ${adapter.info.architecture || "webgpu"}`;
		const features: GPUFeatureName[] = [];
		if (adapter.features.has("subgroups")) features.push("subgroups");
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

		const fusedPipes = createInklingFusedVisitPipelines(device);
		const fusedWgPipes = createInklingFusedVisitPipelines(device, { forceWorkgroup: true });
		const bf16Pipes = createBf16DensePipelines(device, adapter.features.has("subgroups"));
		const depthMixPipes = createInklingDepthMixPipelines(device);
		const loopPipes = createInklingLoopRouterPipelines(device);
		const packAttnPipe = device.createComputePipeline({
			layout: "auto",
			compute: { module: device.createShaderModule({ code: PACK_ATTN_PREP_WGSL }), entryPoint: "main" },
		});
		const vecAddPipe = device.createComputePipeline({
			layout: "auto",
			compute: { module: device.createShaderModule({ code: VEC_ADD_WGSL }), entryPoint: "main" },
		});
		const vecAddInPlacePipe = device.createComputePipeline({
			layout: "auto",
			compute: { module: device.createShaderModule({ code: VEC_ADD_INPLACE_WGSL }), entryPoint: "main" },
		});

		const readBuf = async (src: GPUBuffer, byteLen: number): Promise<Float32Array> => {
			const dst = device!.createBuffer({ size: byteLen, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
			try {
				const enc = device!.createCommandEncoder();
				enc.copyBufferToBuffer(src, 0, dst, 0, byteLen);
				device!.queue.submit([enc.finish()]);
				await dst.mapAsync(GPUMapMode.READ);
				const out = new Float32Array(dst.getMappedRange()).slice();
				dst.unmap();
				return out;
			} finally {
				dst.destroy();
			}
		};

		// =========================================================================
		// Part 1: 10 Exact GPU Parity Checks
		// =========================================================================
		postProgress("1/3 Running 10 GPU parity checks (depthMixTail Q=1..3, kvSconvPack, msgGateFused, crossPassCached)...");

		const runDepthTailCheck = async (
			name: string,
			pipes: ReturnType<typeof createInklingFusedVisitPipelines>,
			opts: {
				H: number;
				NB: number;
				Q: number;
				isBoundary: boolean;
				applyNorm: boolean;
				normIsBf16: boolean;
				sharedNorm: boolean;
				skipSconv: boolean;
			},
		): Promise<CheckResult> => {
			const { H, NB, Q, isBoundary, applyNorm, normIsBf16, sharedNorm, skipSconv } = opts;
			const rawBlocks = Array.from({ length: NB }, (_, b) => makeRandF32(H, 100 + b * 19 + Q, 0.35));
			const convIn = makeRandF32(H, 201 + NB, 0.3);
			const convWF32 = makeRandF32(H * 4, 202 + Q, 0.25);
			const convWPacked = packBf16(convWF32);
			const convState = makeRandF32(3 * H, 203 + NB, 0.3);
			const residualIn = makeRandF32(H, 204 + Q, 0.35);
			const queries = makeRandF32(Q * H, 205 + NB, 0.4);
			const normCount = sharedNorm ? H : Q * H;
			const normWF32Raw = makeRandF32(normCount, 206 + Q, 0.4);
			const normWBf16 = packBf16(normWF32Raw);
			// Decode packed BF16 back for exact CPU ref when normIsBf16=true
			const normWF32ForRef = new Float32Array(normCount);
			if (normIsBf16) {
				const u32 = new Uint32Array(1);
				const f32 = new Float32Array(u32.buffer);
				for (let i = 0; i < normCount; i++) {
					const pk = normWBf16[i >> 1]!;
					u32[0] = (i & 1) === 0 ? (pk & 0xffff) << 16 : pk & 0xffff0000;
					normWF32ForRef[i] = f32[0]!;
				}
			} else {
				normWF32ForRef.set(normWF32Raw);
			}

			const ref = cpuDepthMixConvTailMultiQ({
				rawBlocks,
				convIn,
				convWPacked,
				convState,
				residualIn,
				isBoundary,
				skipSconv,
				queries,
				numQueries: Q,
				outNormW: applyNorm ? normWF32ForRef : undefined,
				sharedNorm,
			});

			const maxSlots = Math.max(NB + (isBoundary ? 1 : 0), 1);
			const nbInit = new Float32Array(maxSlots * H);
			for (let b = 0; b < NB; b++) nbInit.set(cpuUnweightedRmsNorm(rawBlocks[b]!), b * H);

			const bNb = device!.createBuffer({ size: nbInit.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
			const bCi = device!.createBuffer({ size: convIn.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const bCw = device!.createBuffer({ size: convWPacked.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const bCs = device!.createBuffer({ size: convState.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
			const bRes = device!.createBuffer({ size: residualIn.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
			const bQ = device!.createBuffer({ size: queries.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const bNw = device!.createBuffer({
				size: normIsBf16 ? normWBf16.byteLength : normWF32Raw.byteLength,
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
			});
			const bOut = device!.createBuffer({ size: Q * H * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			const bU = device!.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
			try {
				device!.queue.writeBuffer(bNb, 0, nbInit);
				device!.queue.writeBuffer(bCi, 0, convIn);
				device!.queue.writeBuffer(bCw, 0, toOwnedAb(convWPacked));
				device!.queue.writeBuffer(bCs, 0, convState);
				device!.queue.writeBuffer(bRes, 0, residualIn);
				device!.queue.writeBuffer(bQ, 0, queries);
				device!.queue.writeBuffer(bNw, 0, normIsBf16 ? toOwnedAb(normWBf16) : normWF32Raw);
				device!.queue.writeBuffer(
					bU,
					0,
					depthMixConvTailMultiQParams({
						numBlocks: NB,
						numQueries: Q,
						hidden: H,
						applyNorm,
						sharedNorm,
						isBoundary,
						normIsBf16,
						skipSconv,
					}),
				);
				const enc = device!.createCommandEncoder();
				const pass = enc.beginComputePass();
				pass.setPipeline(pipes.depthMixConvTailMultiQ);
				pass.setBindGroup(
					0,
					device!.createBindGroup({
						layout: pipes.depthMixConvTailMultiQ.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: bU } },
							{ binding: 1, resource: { buffer: bNb } },
							{ binding: 2, resource: { buffer: bCi } },
							{ binding: 3, resource: { buffer: bCw } },
							{ binding: 4, resource: { buffer: bCs } },
							{ binding: 5, resource: { buffer: bRes } },
							{ binding: 6, resource: { buffer: bQ } },
							{ binding: 7, resource: { buffer: bNw } },
							{ binding: 8, resource: { buffer: bOut } },
						],
					}),
				);
				pass.dispatchWorkgroups(1);
				pass.end();
				device!.queue.submit([enc.finish()]);

				const gotOut = await readBuf(bOut, Q * H * 4);
				const gotRes = await readBuf(bRes, H * 4);
				const gotCs = await readBuf(bCs, 3 * H * 4);
				const gotNb = await readBuf(bNb, maxSlots * H * 4);

				let worst = Math.max(maxAbsDiff(gotOut, ref.out), maxAbsDiff(gotRes, ref.residualOut), maxAbsDiff(gotCs, ref.nextConvState));
				if (ref.pushedNormBlock) {
					worst = Math.max(worst, maxAbsDiff(gotNb.subarray(NB * H, (NB + 1) * H), ref.pushedNormBlock));
				}
				const limit = 2e-5;
				return {
					name,
					pass: worst <= limit,
					maxErr: worst,
					limit,
					detail: `H=${H} NB=${NB} Q=${Q} bnd=${isBoundary ? 1 : 0} skip=${skipSconv ? 1 : 0} ${pipes.reduce} maxΔ=${worst.toExponential(2)}`,
				};
			} finally {
				bNb.destroy();
				bCi.destroy();
				bCw.destroy();
				bCs.destroy();
				bRes.destroy();
				bQ.destroy();
				bNw.destroy();
				bOut.destroy();
				bU.destroy();
			}
		};

		checks.push(
			await runDepthTailCheck("depth-tail-q1-nonboundary-f32", fusedPipes, {
				H: 2304,
				NB: 5,
				Q: 1,
				isBoundary: false,
				applyNorm: true,
				normIsBf16: false,
				sharedNorm: false,
				skipSconv: false,
			}),
		);
		checks.push(
			await runDepthTailCheck("depth-tail-q3-boundary-bf16", fusedPipes, {
				H: 2304,
				NB: 6,
				Q: 3,
				isBoundary: true,
				applyNorm: true,
				normIsBf16: true,
				sharedNorm: false,
				skipSconv: false,
			}),
		);
		checks.push(
			await runDepthTailCheck("depth-tail-q3-nonorm-nb11-skip", fusedPipes, {
				H: 2304,
				NB: 11,
				Q: 3,
				isBoundary: false,
				applyNorm: false,
				normIsBf16: false,
				sharedNorm: false,
				skipSconv: true,
			}),
		);
		checks.push(
			await runDepthTailCheck("depth-tail-workgroup-fallback", fusedWgPipes, {
				H: 2304,
				NB: 4,
				Q: 3,
				isBoundary: true,
				applyNorm: true,
				normIsBf16: true,
				sharedNorm: true,
				skipSconv: false,
			}),
		);

		// Check 5: kvSconvPackStatic vs CPU reference
		{
			const nQ = 3072;
			const nKV = 1024;
			const nR = 1024;
			const kIn = makeRandF32(nKV, 501, 0.3);
			const vIn = makeRandF32(nKV, 502, 0.3);
			const kW = packBf16(makeRandF32(nKV * 4, 503, 0.25));
			const vW = packBf16(makeRandF32(nKV * 4, 504, 0.25));
			const kSt = makeRandF32(3 * nKV, 505, 0.3);
			const vSt = makeRandF32(3 * nKV, 506, 0.3);
			const refK = referenceStaticSconv(kIn, kW, kSt);
			const refV = referenceStaticSconv(vIn, vW, vSt);

			const bKi = device.createBuffer({ size: kIn.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const bVi = device.createBuffer({ size: vIn.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const bKw = device.createBuffer({ size: kW.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const bVw = device.createBuffer({ size: vW.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const bKs = device.createBuffer({ size: kSt.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
			const bVs = device.createBuffer({ size: vSt.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
			const bOut = device.createBuffer({ size: (nQ + 2 * nKV + nR) * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			const bU = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
			try {
				device.queue.writeBuffer(bKi, 0, kIn);
				device.queue.writeBuffer(bVi, 0, vIn);
				device.queue.writeBuffer(bKw, 0, toOwnedAb(kW));
				device.queue.writeBuffer(bVw, 0, toOwnedAb(vW));
				device.queue.writeBuffer(bKs, 0, kSt);
				device.queue.writeBuffer(bVs, 0, vSt);
				device.queue.writeBuffer(bU, 0, kvSconvPackStaticParams(nKV, nQ, nQ + nKV));
				const enc = device.createCommandEncoder();
				const pass = enc.beginComputePass();
				pass.setPipeline(fusedPipes.kvSconvPackStatic);
				pass.setBindGroup(
					0,
					device.createBindGroup({
						layout: fusedPipes.kvSconvPackStatic.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: bU } },
							{ binding: 1, resource: { buffer: bKi } },
							{ binding: 2, resource: { buffer: bVi } },
							{ binding: 3, resource: { buffer: bKw } },
							{ binding: 4, resource: { buffer: bVw } },
							{ binding: 5, resource: { buffer: bKs } },
							{ binding: 6, resource: { buffer: bVs } },
							{ binding: 7, resource: { buffer: bOut } },
						],
					}),
				);
				pass.dispatchWorkgroups(kvSconvPackWorkgroups(nKV));
				pass.end();
				device.queue.submit([enc.finish()]);

				const gotOut = await readBuf(bOut, (nQ + 2 * nKV + nR) * 4);
				const gotKs = await readBuf(bKs, kSt.byteLength);
				const gotVs = await readBuf(bVs, vSt.byteLength);
				const err = Math.max(
					maxAbsDiff(gotOut.subarray(nQ, nQ + nKV), refK.out),
					maxAbsDiff(gotOut.subarray(nQ + nKV, nQ + 2 * nKV), refV.out),
					maxAbsDiff(gotKs, refK.nextState),
					maxAbsDiff(gotVs, refV.nextState),
				);
				checks.push({
					name: "kv-sconv-pack-static",
					pass: err <= 1e-6,
					maxErr: err,
					limit: 1e-6,
					detail: `nKV=${nKV} static K+V fused into prepInAct maxΔ=${err.toExponential(2)}`,
				});
			} finally {
				bKi.destroy();
				bVi.destroy();
				bKw.destroy();
				bVw.destroy();
				bKs.destroy();
				bVs.destroy();
				bOut.destroy();
				bU.destroy();
			}
		}

		// Check 6: kvSconvPackDynamic vs CPU reference
		{
			const nQ = 3072;
			const nKV = 1024;
			const nR = 1024;
			const numKvHeads = 8;
			const headDim = 128;
			const kIn = makeRandF32(nKV, 601, 0.3);
			const vIn = makeRandF32(nKV, 602, 0.3);
			const kSw = packBf16(makeRandF32(4 * nKV, 603, 0.25));
			const vSw = packBf16(makeRandF32(4 * nKV, 604, 0.25));
			const kDyn = makeRandF32(numKvHeads * 4, 605, 0.2);
			const vDyn = makeRandF32(numKvHeads * 4, 606, 0.2);
			const vDynHeadOff = 16; // 16 vec4 = 256 bytes (WebGPU storage offset alignment)
			const kvDyn = new Float32Array((vDynHeadOff + numKvHeads) * 4);
			kvDyn.set(kDyn, 0);
			kvDyn.set(vDyn, vDynHeadOff * 4);
			const kSt = makeRandF32(3 * nKV, 607, 0.3);
			const vSt = makeRandF32(3 * nKV, 608, 0.3);
			const refK = referenceDynamicSconv(kIn, kSw, kDyn, kSt, numKvHeads, headDim);
			const refV = referenceDynamicSconv(vIn, vSw, vDyn, vSt, numKvHeads, headDim);

			const bKi = device.createBuffer({ size: kIn.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const bVi = device.createBuffer({ size: vIn.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const bKw = device.createBuffer({ size: kSw.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const bVw = device.createBuffer({ size: vSw.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const bDw = device.createBuffer({ size: kvDyn.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const bKs = device.createBuffer({ size: kSt.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
			const bVs = device.createBuffer({ size: vSt.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
			const bOut = device.createBuffer({ size: (nQ + 2 * nKV + nR) * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			const bU = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
			try {
				device.queue.writeBuffer(bKi, 0, kIn);
				device.queue.writeBuffer(bVi, 0, vIn);
				device.queue.writeBuffer(bKw, 0, toOwnedAb(kSw));
				device.queue.writeBuffer(bVw, 0, toOwnedAb(vSw));
				device.queue.writeBuffer(bDw, 0, kvDyn);
				device.queue.writeBuffer(bKs, 0, kSt);
				device.queue.writeBuffer(bVs, 0, vSt);
				device.queue.writeBuffer(bU, 0, kvSconvPackDynamicParams(nKV, numKvHeads, headDim, nQ, nQ + nKV, vDynHeadOff));
				const enc = device.createCommandEncoder();
				const pass = enc.beginComputePass();
				pass.setPipeline(fusedPipes.kvSconvPackDynamic);
				pass.setBindGroup(
					0,
					device.createBindGroup({
						layout: fusedPipes.kvSconvPackDynamic.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: bU } },
							{ binding: 1, resource: { buffer: bKi } },
							{ binding: 2, resource: { buffer: bVi } },
							{ binding: 3, resource: { buffer: bKw } },
							{ binding: 4, resource: { buffer: bVw } },
							{ binding: 5, resource: { buffer: bDw } },
							{ binding: 6, resource: { buffer: bKs } },
							{ binding: 7, resource: { buffer: bVs } },
							{ binding: 8, resource: { buffer: bOut } },
						],
					}),
				);
				pass.dispatchWorkgroups(kvSconvPackWorkgroups(nKV));
				pass.end();
				device.queue.submit([enc.finish()]);

				const gotOut = await readBuf(bOut, (nQ + 2 * nKV + nR) * 4);
				const gotKs = await readBuf(bKs, kSt.byteLength);
				const gotVs = await readBuf(bVs, vSt.byteLength);
				const err = Math.max(
					maxAbsDiff(gotOut.subarray(nQ, nQ + nKV), refK.out),
					maxAbsDiff(gotOut.subarray(nQ + nKV, nQ + 2 * nKV), refV.out),
					maxAbsDiff(gotKs, refK.nextState),
					maxAbsDiff(gotVs, refV.nextState),
				);
				checks.push({
					name: "kv-sconv-pack-dynamic",
					pass: err <= 1e-6,
					maxErr: err,
					limit: 1e-6,
					detail: `nKV=${nKV} dynamic K+V fused into prepInAct maxΔ=${err.toExponential(2)}`,
				});
			} finally {
				bKi.destroy();
				bVi.destroy();
				bKw.destroy();
				bVw.destroy();
				bDw.destroy();
				bKs.destroy();
				bVs.destroy();
				bOut.destroy();
				bU.destroy();
			}
		}

		// Checks 7, 8, 9: msgGateDownFusedNorm (G=3 sharedH & G=1 workgroup) + msgGatePostNormVec4
		const runMsgGateCheck = async (
			name: string,
			pipes: ReturnType<typeof createInklingFusedVisitPipelines>,
			G: number,
			sharedH: boolean,
			sharedNorm: boolean,
		): Promise<CheckResult> => {
			const H = 2304;
			const R = 64;
			const h = makeRandF32(sharedH ? H : G * H, 701 + G, 0.35);
			const m = makeRandF32(G * H, 702 + G, 0.35);
			const downPacked = packBf16(makeRandF32(G * R * 2 * H, 703 + G, 0.12));
			const forgetPacked = packBf16(makeRandF32(G * H * R, 704 + G, 0.12));
			const gainPacked = packBf16(makeRandF32(G * H * R, 705 + G, 0.12));
			const normPacked = packBf16(makeRandF32(sharedNorm ? H : G * H, 706 + G, 0.4));
			const fgPacked = new Uint32Array(forgetPacked.length + gainPacked.length);
			fgPacked.set(forgetPacked, 0);
			fgPacked.set(gainPacked, forgetPacked.length);

			const ref = cpuMessageGateNorm({
				h,
				m,
				downBf16: new Uint8Array(downPacked.buffer, downPacked.byteOffset, downPacked.byteLength),
				forgetBf16: new Uint8Array(forgetPacked.buffer, forgetPacked.byteOffset, forgetPacked.byteLength),
				gainBf16: new Uint8Array(gainPacked.buffer, gainPacked.byteOffset, gainPacked.byteLength),
				normBf16: new Uint8Array(normPacked.buffer, normPacked.byteOffset, normPacked.byteLength),
				numGates: G,
				hiddenSize: H,
				gateRank: R,
				sharedH,
				sharedNorm,
				bf16DownInput: true,
				bf16DownOutput: true,
			});

			const wgsPerGate = Math.ceil(H / 128);
			const bH = device!.createBuffer({ size: h.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const bM = device!.createBuffer({ size: m.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const bDown = device!.createBuffer({ size: downPacked.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const bFg = device!.createBuffer({ size: fgPacked.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const bNorm = device!.createBuffer({ size: normPacked.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const bZ = device!.createBuffer({ size: G * R * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			const bMix = device!.createBuffer({ size: G * H * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			const bPart = device!.createBuffer({ size: G * wgsPerGate * 4, usage: GPUBufferUsage.STORAGE });
			const bOut = device!.createBuffer({ size: G * H * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			const bDownU = device!.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
			const bUpU = device!.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
			const bPostU = device!.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
			try {
				device!.queue.writeBuffer(bH, 0, h);
				device!.queue.writeBuffer(bM, 0, m);
				device!.queue.writeBuffer(bDown, 0, toOwnedAb(downPacked));
				device!.queue.writeBuffer(bFg, 0, toOwnedAb(fgPacked));
				device!.queue.writeBuffer(bNorm, 0, toOwnedAb(normPacked));
				device!.queue.writeBuffer(
					bDownU,
					0,
					msgGateDownFusedNormParams({ numGates: G, hidden: H, gateRank: R, sharedH, bf16RoundInput: true }),
				);
				const upAb = new ArrayBuffer(32);
				new Uint32Array(upAb, 0, 8).set([G, H, R, sharedH ? 1 : 0, 0, 0, forgetPacked.length, wgsPerGate]);
				device!.queue.writeBuffer(bUpU, 0, upAb);
				device!.queue.writeBuffer(bPostU, 0, msgGatePostNormVec4Params(G, H, sharedNorm, wgsPerGate));

				const enc = device!.createCommandEncoder();
				const pass = enc.beginComputePass();
				pass.setPipeline(pipes.msgGateDownFusedNorm);
				pass.setBindGroup(
					0,
					device!.createBindGroup({
						layout: pipes.msgGateDownFusedNorm.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: bDownU } },
							{ binding: 1, resource: { buffer: bH } },
							{ binding: 2, resource: { buffer: bM } },
							{ binding: 3, resource: { buffer: bDown } },
							{ binding: 4, resource: { buffer: bZ } },
						],
					}),
				);
				pass.dispatchWorkgroups(Math.ceil(R / 4), G);

				pass.setPipeline(loopPipes.msgGateUpMixSplit);
				pass.setBindGroup(
					0,
					device!.createBindGroup({
						layout: loopPipes.msgGateUpMixSplit.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: bUpU } },
							{ binding: 1, resource: { buffer: bZ } },
							{ binding: 2, resource: { buffer: bH } },
							{ binding: 3, resource: { buffer: bM } },
							{ binding: 4, resource: { buffer: bFg } },
							{ binding: 5, resource: { buffer: bMix } },
							{ binding: 6, resource: { buffer: bPart } },
						],
					}),
				);
				pass.dispatchWorkgroups(wgsPerGate, G);

				pass.setPipeline(pipes.msgGatePostNormVec4);
				pass.setBindGroup(
					0,
					device!.createBindGroup({
						layout: pipes.msgGatePostNormVec4.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: bPostU } },
							{ binding: 1, resource: { buffer: bMix } },
							{ binding: 2, resource: { buffer: bPart } },
							{ binding: 3, resource: { buffer: bNorm } },
							{ binding: 4, resource: { buffer: bOut } },
						],
					}),
				);
				const [pwX, pwY] = msgGatePostNormVec4Workgroups(H, G);
				pass.dispatchWorkgroups(pwX, pwY);
				pass.end();
				device!.queue.submit([enc.finish()]);

				const gotZ = await readBuf(bZ, G * R * 4);
				const gotOut = await readBuf(bOut, G * H * 4);
				// Note: BF16 rounding of z near tie boundary can differ by 1 ULP of BF16 (~1e-3), check exactness tightly
				const errZ = maxAbsDiff(gotZ, ref.z);
				const errOut = maxAbsDiff(gotOut, ref.normed);
				const worst = Math.max(errZ, errOut);
				const limit = 2e-4;
				return {
					name,
					pass: worst <= limit,
					maxErr: worst,
					limit,
					detail: `G=${G} sharedH=${sharedH ? 1 : 0} sharedN=${sharedNorm ? 1 : 0} ${pipes.reduce} zΔ=${errZ.toExponential(2)} outΔ=${errOut.toExponential(2)}`,
				};
			} finally {
				bH.destroy();
				bM.destroy();
				bDown.destroy();
				bFg.destroy();
				bNorm.destroy();
				bZ.destroy();
				bMix.destroy();
				bPart.destroy();
				bOut.destroy();
				bDownU.destroy();
				bUpU.destroy();
				bPostU.destroy();
			}
		};

		checks.push(await runMsgGateCheck("msg-gate-fused-g3-shared", fusedPipes, 3, true, true));
		checks.push(await runMsgGateCheck("msg-gate-fused-g3-unshared", fusedPipes, 3, false, false));
		checks.push(await runMsgGateCheck("msg-gate-fused-g1-workgroup", fusedWgPipes, 1, false, false));

		// Check 10: crossPassMessagesCached (48 queries, 4 cached blocks + live xCur) vs cpuCrossPassMessages
		{
			const H = 2304;
			const Q = 48;
			const startB = 2;
			const numCached = 4;
			const rawStates = Array.from({ length: numCached + 1 }, (_, s) => makeRandF32(H, 801 + s * 13, 0.35));
			const stacked = new Float32Array((numCached + 1) * H);
			for (let s = 0; s < rawStates.length; s++) stacked.set(rawStates[s]!, s * H);
			const queries = makeRandF32(Q * H, 850, 0.3);
			const ref = cpuCrossPassMessages(stacked, queries, numCached + 1, Q, H);

			const nbPool = new Float32Array((startB + numCached) * H);
			for (let s = 0; s < numCached; s++) nbPool.set(cpuUnweightedRmsNorm(rawStates[s]!), (startB + s) * H);

			const bNb = device.createBuffer({ size: nbPool.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const bX = device.createBuffer({ size: H * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const bQ = device.createBuffer({ size: queries.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			const bOut = device.createBuffer({ size: Q * H * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			const bU = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
			try {
				device.queue.writeBuffer(bNb, 0, nbPool);
				device.queue.writeBuffer(bX, 0, rawStates[numCached]!);
				device.queue.writeBuffer(bQ, 0, queries);
				device.queue.writeBuffer(bU, 0, crossPassMessagesCachedParams(startB, numCached, Q, H));
				const enc = device.createCommandEncoder();
				const pass = enc.beginComputePass();
				pass.setPipeline(fusedPipes.crossPassMessagesCached);
				pass.setBindGroup(
					0,
					device.createBindGroup({
						layout: fusedPipes.crossPassMessagesCached.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: bU } },
							{ binding: 1, resource: { buffer: bNb } },
							{ binding: 2, resource: { buffer: bX } },
							{ binding: 3, resource: { buffer: bQ } },
							{ binding: 4, resource: { buffer: bOut } },
						],
					}),
				);
				pass.dispatchWorkgroups(Q);
				pass.end();
				device.queue.submit([enc.finish()]);

				const got = await readBuf(bOut, Q * H * 4);
				const err = maxAbsDiff(got, ref);
				checks.push({
					name: "cross-pass-cached-48q",
					pass: err <= 1e-5,
					maxErr: err,
					limit: 1e-5,
					detail: `Q=48 cached=${numCached}+1 H=${H} maxΔ=${err.toExponential(2)}`,
				});
			} finally {
				bNb.destroy();
				bX.destroy();
				bQ.destroy();
				bOut.destroy();
				bU.destroy();
			}
		}

		// =========================================================================
		// Part 2: Isolated (1-token) & Sustained Back-to-Back (64-token) 48-Visit A/B
		// =========================================================================
		postProgress("2/3 Building exact 48-visit Inkling 2 Mini small-ops fixture (H=2304, 24 layers, 3 passes)...");
		const cfg = INKLING_2_MINI_PUBLISHED_CONFIG;
		const schedule = buildVisitSchedule(cfg);
		const H = cfg.hiddenSize; // 2304
		const R = cfg.gateRank; // 64
		const nQ = cfg.numAttentionHeads * cfg.headDim; // 3072
		const nKV = cfg.numKeyValueHeads * cfg.headDim; // 1024
		const nR = cfg.numAttentionHeads * cfg.dRel; // 384 (Wait: published config has 24*16=384)
		const numLoop = cfg.loopEnd - cfg.loopStart; // 12
		const wgsPerGate = Math.ceil(H / 128); // 18

		const benchBufs: GPUBuffer[] = [];
		const mkB = (size: number, usage: GPUBufferUsageFlags) => {
			const b = device!.createBuffer({ size: Math.max(4, (size + 3) & ~3), usage });
			benchBufs.push(b);
			return b;
		};
		const mkU = (ab: ArrayBuffer) => {
			const b = mkB(ab.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
			device!.queue.writeBuffer(b, 0, ab);
			return b;
		};
		const mkF32 = (n: number, seed: number, scale = 0.2, extraUsage = 0) => {
			const arr = makeRandF32(n, seed, scale);
			const b = mkB(arr.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | extraUsage);
			device!.queue.writeBuffer(b, 0, arr);
			return b;
		};
		const mkBf16 = (n: number, seed: number, scale = 0.15) => {
			const pk = packBf16(makeRandF32(n, seed, scale));
			const b = mkB(pk.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
			device!.queue.writeBuffer(b, 0, toOwnedAb(pk));
			return b;
		};

		// Shared activations / scratch buffers
		const xCurBuf = mkF32(H, 1001, 0.25, GPUBufferUsage.COPY_SRC);
		const preXBuf = mkF32(H, 1002, 0.25, GPUBufferUsage.COPY_SRC);
		const residualBuf = mkF32(H, 1003, 0.25, GPUBufferUsage.COPY_SRC);
		const blocksPoolBuf = mkF32(16 * H, 1004, 0.25, GPUBufferUsage.COPY_SRC);
		const normBlocksBuf = mkF32(16 * H, 1005, 0.25, GPUBufferUsage.COPY_SRC);
		const prevStatesBuf = mkF32(8 * H, 1006, 0.25, GPUBufferUsage.COPY_SRC);
		const allMessagesBuf = mkF32(numLoop * 4 * H, 1007, 0.25);
		const messageQueriesBuf = mkF32(numLoop * 4 * H, 1008, 0.25);

		const qkvMixedBuf = mkF32(3 * H, 1010, 0.2);
		const qkvNormedBuf = mkF32(3 * H, 1011, 0.2, GPUBufferUsage.COPY_SRC);
		const mlpMixedBuf = mkF32(H, 1012, 0.2);
		const mlpInBuf = mkF32(H, 1013, 0.2, GPUBufferUsage.COPY_SRC);
		const msgHmBuf = mkF32(3 * 2 * H, 1014, 0.1);
		const msgZBuf = mkF32(3 * R, 1015, 0.1);
		const msgMixedOutBuf = mkF32(3 * H, 1016, 0.1);
		const msgPartialsBuf = mkF32(3 * wgsPerGate, 1017, 0.1);

		const qProjArr = makeRandF32(nQ, 1020, 0.2);
		const rProjArr = makeRandF32(nR, 1023, 0.2);
		const qProjBuf = mkB(qProjArr.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
		device.queue.writeBuffer(qProjBuf, 0, qProjArr);
		const kProjBuf = mkF32(nKV, 1021, 0.2);
		const vProjBuf = mkF32(nKV, 1022, 0.2);
		const rProjBuf = mkB(rProjArr.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
		device.queue.writeBuffer(rProjBuf, 0, rProjArr);
		const kConvOutBuf = mkF32(nKV, 1024, 0.2);
		const vConvOutBuf = mkF32(nKV, 1025, 0.2);
		const prepInActBuf = mkF32(nQ + 2 * nKV + nR, 1026, 0.2, GPUBufferUsage.COPY_SRC);
		// 256-byte aligned combined K/V dynamic weights: K at byte 0..128, V at byte 256..384 (vDynHeadOff = 16 vec4)
		const vDynHeadOffBench = 16;
		const kvDynArr = makeRandF32((vDynHeadOffBench + cfg.numKeyValueHeads) * 4, 1027, 0.15);
		const kvDynBuf = mkB(kvDynArr.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
		device.queue.writeBuffer(kvDynBuf, 0, kvDynArr);
		const oProjBuf = mkF32(H, 1028, 0.2);
		const moeOutBuf = mkF32(H, 1030, 0.2);
		const mlpConvOutBuf = mkF32(H, 1031, 0.2);

		// Per-layer small-op weights (24 distinct physical layers so weights aren't trivially pinned to 1 layer)
		const layers = Array.from({ length: cfg.numHiddenLayers }, (_, li) => {
			const sliding = cfg.localLayerIds.includes(li);
			const isLoop = li >= cfg.loopStart && li < cfg.loopEnd;
			return {
				attnQuery: mkF32((sliding ? 1 : 3) * H, 2000 + li * 17, 0.25),
				attnNormF32: mkF32((sliding ? 1 : 3) * H, 2100 + li * 17, 0.4),
				attnNormBf16: mkBf16((sliding ? 1 : 3) * H, 2200 + li * 17, 0.4),
				mlpQuery: mkF32(H, 2300 + li * 17, 0.25),
				mlpNormF32: mkF32(H, 2400 + li * 17, 0.4),
				kSconvW: mkBf16(nKV * 4, 2500 + li * 17, 0.2),
				vSconvW: mkBf16(nKV * 4, 2600 + li * 17, 0.2),
				attnSconvW: mkBf16(H * 4, 2700 + li * 17, 0.2),
				mlpSconvW: mkBf16(H * 4, 2800 + li * 17, 0.2),
				ctrl3Down: isLoop ? mkBf16(3 * R * 2 * H, 2900 + li * 17, 0.08) : null,
				ctrl3Fg: isLoop ? mkBf16(2 * 3 * H * R, 3000 + li * 17, 0.08) : null,
				ctrl3NormBf16: isLoop ? mkBf16((sliding ? 1 : 3) * H, 3100 + li * 17, 0.4) : null,
				ctrlMlpDown: isLoop ? mkBf16(R * 2 * H, 3200 + li * 17, 0.08) : null,
				ctrlMlpFg: isLoop ? mkBf16(2 * H * R, 3300 + li * 17, 0.08) : null,
				ctrlMlpNormBf16: isLoop ? mkBf16(H, 3400 + li * 17, 0.4) : null,
			};
		});

		// Per-visit conv states (48 distinct logical visit caches)
		const visitStates = Array.from({ length: schedule.length }, (_, vi) => ({
			kState: mkF32(3 * nKV, 4000 + vi * 7, 0.2),
			vState: mkF32(3 * nKV, 4100 + vi * 7, 0.2),
			attnState: mkF32(3 * H, 4200 + vi * 7, 0.2),
			mlpState: mkF32(3 * H, 4300 + vi * 7, 0.2),
		}));

		const sconvKvU = mkU(sconvParams(nKV, cfg.numKeyValueHeads, cfg.headDim));
		const sconvHU = mkU(sconvParams(H, 1, H));
		const packAttnU = mkU(new Uint32Array([nQ, nKV, nR, 0]).buffer);
		const vecAddHU = mkU(new Uint32Array([H, 0, 0, 0]).buffer);
		const kvPackStaticU = mkU(kvSconvPackStaticParams(nKV, nQ, nQ + nKV));
		const kvPackDynU = mkU(kvSconvPackDynamicParams(nKV, cfg.numKeyValueHeads, cfg.headDim, nQ, nQ + nKV, vDynHeadOffBench));
		const copyHU = mkU(copyVec4Params(H >> 2));
		const mkMainDepthTailU = (numBlocks: number, isBoundary: boolean, applyNorm: boolean) => {
			const ab = new ArrayBuffer(32);
			let flags = 0;
			if (applyNorm) flags |= 1;
			if (isBoundary) flags |= 4;
			new Uint32Array(ab, 0, 8).set([numBlocks, H, flags, 0, 0, 0, 0, 0]);
			return mkU(ab);
		};

		const mkBg = (pipe: GPUComputePipeline, entries: [number, GPUBuffer, number?, number?][]) =>
			device!.createBindGroup({
				layout: pipe.getBindGroupLayout(0),
				entries: entries.map(([binding, buffer, offset, size]) => ({
					binding,
					resource: offset !== undefined ? { buffer, offset, size } : { buffer },
				})),
			});

		// Pre-build Baseline 48-visit command sequence (exact InklingRealEngine small-ops + copyBufferToBuffer pass splits)
		type Cmd =
			| { kind: "copy"; src: GPUBuffer; srcOff: number; dst: GPUBuffer; dstOff: number; len: number }
			| { kind: "dispatch"; pipe: GPUComputePipeline; bg: GPUBindGroup; wx: number; wy?: number };

		const buildBaselineCmds = (): { cmds: Cmd[]; passes: number; dispatches: number } => {
			const cmds: Cmd[] = [];
			let numBlocks = 0;
			let numPreBlocks = 0;
			let prevPassIdx = 0;

			for (const step of schedule) {
				const lw = layers[step.layerIdx]!;
				const vc = visitStates[step.cacheIdx]!;
				const isMsg = step.loopOffset >= 0;
				if (step.visit === cfg.loopStart) {
					cmds.push({ kind: "copy", src: xCurBuf, srcOff: 0, dst: preXBuf, dstOff: 0, len: H * 4 });
					numPreBlocks = numBlocks;
				}
				if (step.passIdx > prevPassIdx) {
					const prevBlockCount = Math.max(0, numBlocks - (numPreBlocks + 1));
					if (prevBlockCount > 0) {
						cmds.push({
							kind: "copy",
							src: blocksPoolBuf,
							srcOff: (numPreBlocks + 1) * H * 4,
							dst: prevStatesBuf,
							dstOff: 0,
							len: prevBlockCount * H * 4,
						});
					}
					cmds.push({ kind: "copy", src: xCurBuf, srcOff: 0, dst: prevStatesBuf, dstOff: prevBlockCount * H * 4, len: H * 4 });
					const cpU = new ArrayBuffer(16);
					new Uint32Array(cpU, 0, 3).set([prevBlockCount + 1, numLoop * 4, H]);
					new Float32Array(cpU, 12, 1)[0] = 1e-6;
					cmds.push({
						kind: "dispatch",
						pipe: loopPipes.crossPassMessages,
						bg: mkBg(loopPipes.crossPassMessages, [
							[0, mkU(cpU)],
							[1, prevStatesBuf],
							[2, messageQueriesBuf],
							[3, allMessagesBuf],
						]),
						wx: numLoop * 4,
					});
					cmds.push({ kind: "copy", src: preXBuf, srcOff: 0, dst: xCurBuf, dstOff: 0, len: H * 4 });
					numBlocks = numPreBlocks;
					prevPassIdx = step.passIdx;
				}

				// 1. Attn input: copyH + uncached attnRes + optional 4-dispatch MessageGate (exact main default!)
				if (step.visit > 0) {
					cmds.push({ kind: "copy", src: xCurBuf, srcOff: 0, dst: blocksPoolBuf, dstOff: numBlocks * H * 4, len: H * 4 });
					const S = numBlocks + 1;
					const Q = step.isSliding ? 1 : 3;
					const arU = mkU(attnResParams(S, Q, H, !isMsg));
					cmds.push({
						kind: "dispatch",
						pipe: bf16Pipes.attnRes,
						bg: mkBg(bf16Pipes.attnRes, [
							[0, arU],
							[1, blocksPoolBuf],
							[2, lw.attnQuery],
							[3, lw.attnNormF32],
							[4, isMsg ? qkvMixedBuf : qkvNormedBuf],
						]),
						wx: Q,
					});
					if (isMsg) {
						const mOff = step.loopOffset * 4 * H;
						const pAb = new ArrayBuffer(32);
						new Uint32Array(pAb, 0, 5).set([3, H, step.isSliding ? 1 : 0, 1, mOff]);
						new Float32Array(pAb, 20, 1)[0] = 1e-6;
						const dAb = new ArrayBuffer(16);
						new Uint32Array(dAb, 0, 4).set([3, R, 2 * H, 0]);
						const uAb = new ArrayBuffer(32);
						new Uint32Array(uAb, 0, 8).set([3, H, R, step.isSliding ? 1 : 0, mOff, 0, (3 * H * R) >> 1, wgsPerGate]);
						const poAb = new ArrayBuffer(32);
						new Uint32Array(poAb, 0, 5).set([3, H, wgsPerGate, step.isSliding ? 1 : 0, 0]);
						new Float32Array(poAb, 20, 1)[0] = 1e-6;
						cmds.push({
							kind: "dispatch",
							pipe: loopPipes.msgGatePrep,
							bg: mkBg(loopPipes.msgGatePrep, [[0, mkU(pAb)], [1, qkvMixedBuf], [2, allMessagesBuf], [3, msgHmBuf]]),
							wx: 6,
						});
						cmds.push({
							kind: "dispatch",
							pipe: loopPipes.msgGateDownBf16,
							bg: mkBg(loopPipes.msgGateDownBf16, [[0, mkU(dAb)], [1, msgHmBuf], [2, lw.ctrl3Down!], [3, msgZBuf]]),
							wx: Math.ceil(R / 4),
							wy: 3,
						});
						cmds.push({
							kind: "dispatch",
							pipe: loopPipes.msgGateUpMixSplit,
							bg: mkBg(loopPipes.msgGateUpMixSplit, [
								[0, mkU(uAb)],
								[1, msgZBuf],
								[2, qkvMixedBuf],
								[3, allMessagesBuf],
								[4, lw.ctrl3Fg!],
								[5, msgMixedOutBuf],
								[6, msgPartialsBuf],
							]),
							wx: wgsPerGate,
							wy: 3,
						});
						cmds.push({
							kind: "dispatch",
							pipe: loopPipes.msgGatePostNorm,
							bg: mkBg(loopPipes.msgGatePostNorm, [
								[0, mkU(poAb)],
								[1, msgMixedOutBuf],
								[2, msgPartialsBuf],
								[3, lw.ctrl3NormBf16!],
								[4, qkvNormedBuf],
							]),
							wx: 3,
						});
					}
				}

				// 2. KV short convs + packAttnPrep (3 dispatches, 256-byte aligned K/V dynamic slices)
				if (step.isSliding) {
					cmds.push({
						kind: "dispatch",
						pipe: bf16Pipes.staticSconv,
						bg: mkBg(bf16Pipes.staticSconv, [[0, sconvKvU], [1, kProjBuf], [2, lw.kSconvW], [3, vc.kState], [4, kConvOutBuf]]),
						wx: Math.ceil(nKV / 64),
					});
					cmds.push({
						kind: "dispatch",
						pipe: bf16Pipes.staticSconv,
						bg: mkBg(bf16Pipes.staticSconv, [[0, sconvKvU], [1, vProjBuf], [2, lw.vSconvW], [3, vc.vState], [4, vConvOutBuf]]),
						wx: Math.ceil(nKV / 64),
					});
				} else {
					cmds.push({
						kind: "dispatch",
						pipe: bf16Pipes.dynamicSconv,
						bg: mkBg(bf16Pipes.dynamicSconv, [
							[0, sconvKvU],
							[1, kProjBuf],
							[2, lw.kSconvW],
							[3, kvDynBuf, 0, cfg.numKeyValueHeads * 16],
							[4, vc.kState],
							[5, kConvOutBuf],
						]),
						wx: Math.ceil(nKV / 64),
					});
					cmds.push({
						kind: "dispatch",
						pipe: bf16Pipes.dynamicSconv,
						bg: mkBg(bf16Pipes.dynamicSconv, [
							[0, sconvKvU],
							[1, vProjBuf],
							[2, lw.vSconvW],
							[3, kvDynBuf, vDynHeadOffBench * 16, cfg.numKeyValueHeads * 16],
							[4, vc.vState],
							[5, vConvOutBuf],
						]),
						wx: Math.ceil(nKV / 64),
					});
				}
				cmds.push({
					kind: "dispatch",
					pipe: packAttnPipe,
					bg: mkBg(packAttnPipe, [[0, packAttnU], [1, qProjBuf], [2, kConvOutBuf], [3, vConvOutBuf], [4, rProjBuf], [5, prepInActBuf]]),
					wx: Math.ceil((nQ + 2 * nKV + nR) / 64),
				});

				// 3. Main default fusedDepthMix=true path: copyH(xCur->residual) + optional copyH(xCur->blocksPool) + depthMixConvTail + optional 4-dispatch MessageGate
				cmds.push({ kind: "copy", src: xCurBuf, srcOff: 0, dst: residualBuf, dstOff: 0, len: H * 4 });
				if (step.isBoundary) {
					cmds.push({ kind: "copy", src: xCurBuf, srcOff: 0, dst: blocksPoolBuf, dstOff: numBlocks * H * 4, len: H * 4 });
				}
				cmds.push({
					kind: "dispatch",
					pipe: depthMixPipes.depthMixConvTail,
					bg: mkBg(depthMixPipes.depthMixConvTail, [
						[0, mkMainDepthTailU(numBlocks, step.isBoundary, !isMsg)],
						[1, normBlocksBuf],
						[2, oProjBuf],
						[3, lw.attnSconvW],
						[4, vc.attnState],
						[5, residualBuf],
						[6, lw.mlpQuery],
						[7, lw.mlpNormF32],
						[8, isMsg ? mlpMixedBuf : mlpInBuf],
					]),
					wx: 1,
				});
				if (step.isBoundary) numBlocks++;
				if (isMsg) {
					const mOff = (step.loopOffset * 4 + 3) * H;
					const pAb = new ArrayBuffer(32);
					new Uint32Array(pAb, 0, 5).set([1, H, 1, 1, mOff]);
					new Float32Array(pAb, 20, 1)[0] = 1e-6;
					const dAb = new ArrayBuffer(16);
					new Uint32Array(dAb, 0, 4).set([1, R, 2 * H, 0]);
					const uAb = new ArrayBuffer(32);
					new Uint32Array(uAb, 0, 8).set([1, H, R, 1, mOff, 0, (H * R) >> 1, wgsPerGate]);
					const poAb = new ArrayBuffer(32);
					new Uint32Array(poAb, 0, 5).set([1, H, wgsPerGate, 1, 0]);
					new Float32Array(poAb, 20, 1)[0] = 1e-6;
					cmds.push({
						kind: "dispatch",
						pipe: loopPipes.msgGatePrep,
						bg: mkBg(loopPipes.msgGatePrep, [[0, mkU(pAb)], [1, mlpMixedBuf], [2, allMessagesBuf], [3, msgHmBuf]]),
						wx: 2,
					});
					cmds.push({
						kind: "dispatch",
						pipe: loopPipes.msgGateDownBf16,
						bg: mkBg(loopPipes.msgGateDownBf16, [[0, mkU(dAb)], [1, msgHmBuf], [2, lw.ctrlMlpDown!], [3, msgZBuf]]),
						wx: Math.ceil(R / 4),
						wy: 1,
					});
					cmds.push({
						kind: "dispatch",
						pipe: loopPipes.msgGateUpMixSplit,
						bg: mkBg(loopPipes.msgGateUpMixSplit, [
							[0, mkU(uAb)],
							[1, msgZBuf],
							[2, mlpMixedBuf],
							[3, allMessagesBuf],
							[4, lw.ctrlMlpFg!],
							[5, msgMixedOutBuf],
							[6, msgPartialsBuf],
						]),
						wx: wgsPerGate,
						wy: 1,
					});
					cmds.push({
						kind: "dispatch",
						pipe: loopPipes.msgGatePostNorm,
						bg: mkBg(loopPipes.msgGatePostNorm, [
							[0, mkU(poAb)],
							[1, msgMixedOutBuf],
							[2, msgPartialsBuf],
							[3, lw.ctrlMlpNormBf16!],
							[4, mlpInBuf],
						]),
						wx: 1,
					});
				}

				// 4. Post-MLP staticSconv + vecAdd -> xCurBuf
				cmds.push({
					kind: "dispatch",
					pipe: bf16Pipes.staticSconv,
					bg: mkBg(bf16Pipes.staticSconv, [[0, sconvHU], [1, moeOutBuf], [2, lw.mlpSconvW], [3, vc.mlpState], [4, mlpConvOutBuf]]),
					wx: Math.ceil(H / 64),
				});
				cmds.push({
					kind: "dispatch",
					pipe: vecAddPipe,
					bg: mkBg(vecAddPipe, [[0, vecAddHU], [1, mlpConvOutBuf], [2, residualBuf], [3, xCurBuf]]),
					wx: Math.ceil(H / 64),
				});
			}

			let passes = 0;
			let inPass = false;
			let dispatches = 0;
			for (const c of cmds) {
				if (c.kind === "copy") {
					inPass = false;
				} else {
					dispatches++;
					if (!inPass) {
						passes++;
						inPass = true;
					}
				}
			}
			return { cmds, passes, dispatches };
		};

		// Pre-build Fused Lever 2 48-visit command sequence (1 SINGLE compute pass, 0 copyBufferToBuffer!)
		const buildFusedCmds = (): { cmds: Cmd[]; passes: number; dispatches: number } => {
			const cmds: Cmd[] = [];
			let numBlocks = 0;
			let numPreBlocks = 0;
			let prevPassIdx = 0;
			let havePendingMlpConv = false;
			let pendingMlpLayer = 0;
			let pendingMlpCache = 0;

			for (const step of schedule) {
				const lw = layers[step.layerIdx]!;
				const vc = visitStates[step.cacheIdx]!;
				const isMsg = step.loopOffset >= 0;

				// Flush previous visit's post-MLP sconv+residual before loop boundary/reset if needed
				if (step.visit === cfg.loopStart || step.passIdx > prevPassIdx) {
					if (havePendingMlpConv) {
						const prevLw = layers[pendingMlpLayer]!;
						const prevVc = visitStates[pendingMlpCache]!;
						// Finish previous visit's MLP conv + residual add in-place (skipSconv=false, Q=1 dummy or just conv+add)
						cmds.push({
							kind: "dispatch",
							pipe: bf16Pipes.staticSconv,
							bg: mkBg(bf16Pipes.staticSconv, [[0, sconvHU], [1, moeOutBuf], [2, prevLw.mlpSconvW], [3, prevVc.mlpState], [4, mlpConvOutBuf]]),
							wx: Math.ceil(H / 64),
						});
						cmds.push({
							kind: "dispatch",
							pipe: vecAddInPlacePipe,
							bg: mkBg(vecAddInPlacePipe, [[0, vecAddHU], [1, mlpConvOutBuf], [2, xCurBuf]]),
							wx: Math.ceil(H / 64),
						});
						havePendingMlpConv = false;
					}
				}

				if (step.visit === cfg.loopStart) {
					cmds.push({
						kind: "dispatch",
						pipe: fusedPipes.copyVec4,
						bg: mkBg(fusedPipes.copyVec4, [[0, copyHU], [1, xCurBuf], [2, preXBuf]]),
						wx: copyVec4Workgroups(H >> 2),
					});
					numPreBlocks = numBlocks;
				}
				if (step.passIdx > prevPassIdx) {
					const prevBlockCount = Math.max(0, numBlocks - (numPreBlocks + 1));
					cmds.push({
						kind: "dispatch",
						pipe: fusedPipes.crossPassMessagesCached,
						bg: mkBg(fusedPipes.crossPassMessagesCached, [
							[0, mkU(crossPassMessagesCachedParams(numPreBlocks + 1, prevBlockCount, numLoop * 4, H))],
							[1, normBlocksBuf],
							[2, xCurBuf],
							[3, messageQueriesBuf],
							[4, allMessagesBuf],
						]),
						wx: numLoop * 4,
					});
					cmds.push({
						kind: "dispatch",
						pipe: fusedPipes.copyVec4,
						bg: mkBg(fusedPipes.copyVec4, [[0, copyHU], [1, preXBuf], [2, xCurBuf]]),
						wx: copyVec4Workgroups(H >> 2),
					});
					numBlocks = numPreBlocks;
					prevPassIdx = step.passIdx;
				}

				// 1. Fused Post-MLP Tail + Next-Visit AttnRes (Q=1 or Q=3) in ONE dispatch!
				if (step.visit > 0) {
					const Q = step.isSliding ? 1 : 3;
					const srcLayer = havePendingMlpConv ? layers[pendingMlpLayer]! : lw;
					const srcVc = havePendingMlpConv ? visitStates[pendingMlpCache]! : vc;
					cmds.push({
						kind: "dispatch",
						pipe: fusedPipes.depthMixConvTailMultiQ,
						bg: mkBg(fusedPipes.depthMixConvTailMultiQ, [
							[
								0,
								mkU(
									depthMixConvTailMultiQParams({
										numBlocks,
										numQueries: Q,
										hidden: H,
										applyNorm: !isMsg,
										isBoundary: false,
										normIsBf16: false,
										skipSconv: !havePendingMlpConv,
									}),
								),
							],
							[1, normBlocksBuf],
							[2, moeOutBuf],
							[3, srcLayer.mlpSconvW],
							[4, srcVc.mlpState],
							[5, xCurBuf],
							[6, lw.attnQuery],
							[7, lw.attnNormF32],
							[8, isMsg ? qkvMixedBuf : qkvNormedBuf],
						]),
						wx: 1,
					});
					havePendingMlpConv = false;

					if (isMsg) {
						const mOff = step.loopOffset * 4 * H;
						const uAb = new ArrayBuffer(32);
						new Uint32Array(uAb, 0, 8).set([3, H, R, step.isSliding ? 1 : 0, mOff, 0, (3 * H * R) >> 1, wgsPerGate]);
						// 3 dispatches instead of 4 (msgGatePrep eliminated!) + 9x occupancy postNormVec4
						cmds.push({
							kind: "dispatch",
							pipe: fusedPipes.msgGateDownFusedNorm,
							bg: mkBg(fusedPipes.msgGateDownFusedNorm, [
								[0, mkU(msgGateDownFusedNormParams({ numGates: 3, hidden: H, gateRank: R, sharedH: step.isSliding, mOffset: mOff }))],
								[1, qkvMixedBuf],
								[2, allMessagesBuf],
								[3, lw.ctrl3Down!],
								[4, msgZBuf],
							]),
							wx: Math.ceil(R / 4),
							wy: 3,
						});
						cmds.push({
							kind: "dispatch",
							pipe: loopPipes.msgGateUpMixSplit,
							bg: mkBg(loopPipes.msgGateUpMixSplit, [
								[0, mkU(uAb)],
								[1, msgZBuf],
								[2, qkvMixedBuf],
								[3, allMessagesBuf],
								[4, lw.ctrl3Fg!],
								[5, msgMixedOutBuf],
								[6, msgPartialsBuf],
							]),
							wx: wgsPerGate,
							wy: 3,
						});
						const [pwX, pwY] = msgGatePostNormVec4Workgroups(H, 3);
						cmds.push({
							kind: "dispatch",
							pipe: fusedPipes.msgGatePostNormVec4,
							bg: mkBg(fusedPipes.msgGatePostNormVec4, [
								[0, mkU(msgGatePostNormVec4Params(3, H, step.isSliding, wgsPerGate))],
								[1, msgMixedOutBuf],
								[2, msgPartialsBuf],
								[3, lw.ctrl3NormBf16!],
								[4, qkvNormedBuf],
							]),
							wx: pwX,
							wy: pwY,
						});
					}
				}

				// 2. Fused K+V sconv directly into prepInActBuf (1 dispatch instead of 3!)
				if (step.isSliding) {
					cmds.push({
						kind: "dispatch",
						pipe: fusedPipes.kvSconvPackStatic,
						bg: mkBg(fusedPipes.kvSconvPackStatic, [
							[0, kvPackStaticU],
							[1, kProjBuf],
							[2, vProjBuf],
							[3, lw.kSconvW],
							[4, lw.vSconvW],
							[5, vc.kState],
							[6, vc.vState],
							[7, prepInActBuf],
						]),
						wx: kvSconvPackWorkgroups(nKV),
					});
				} else {
					cmds.push({
						kind: "dispatch",
						pipe: fusedPipes.kvSconvPackDynamic,
						bg: mkBg(fusedPipes.kvSconvPackDynamic, [
							[0, kvPackDynU],
							[1, kProjBuf],
							[2, vProjBuf],
							[3, lw.kSconvW],
							[4, lw.vSconvW],
							[5, kvDynBuf],
							[6, vc.kState],
							[7, vc.vState],
							[8, prepInActBuf],
						]),
						wx: kvSconvPackWorkgroups(nKV),
					});
				}

				// 3. Fused Post-Attn sconv + boundary push + in-place xCurBuf update + MLP DepthMix (1 dispatch, 0 copyH!)
				cmds.push({
					kind: "dispatch",
					pipe: fusedPipes.depthMixConvTailMultiQ,
					bg: mkBg(fusedPipes.depthMixConvTailMultiQ, [
						[
							0,
							mkU(
								depthMixConvTailMultiQParams({
									numBlocks,
									numQueries: 1,
									hidden: H,
									applyNorm: !isMsg,
									isBoundary: step.isBoundary,
									normIsBf16: false,
								}),
							),
						],
						[1, normBlocksBuf],
						[2, oProjBuf],
						[3, lw.attnSconvW],
						[4, vc.attnState],
						[5, xCurBuf],
						[6, lw.mlpQuery],
						[7, lw.mlpNormF32],
						[8, isMsg ? mlpMixedBuf : mlpInBuf],
					]),
					wx: 1,
				});
				if (step.isBoundary) numBlocks++;

				if (isMsg) {
					const mOff = (step.loopOffset * 4 + 3) * H;
					const uAb = new ArrayBuffer(32);
					new Uint32Array(uAb, 0, 8).set([1, H, R, 1, mOff, 0, (H * R) >> 1, wgsPerGate]);
					cmds.push({
						kind: "dispatch",
						pipe: fusedPipes.msgGateDownFusedNorm,
						bg: mkBg(fusedPipes.msgGateDownFusedNorm, [
							[0, mkU(msgGateDownFusedNormParams({ numGates: 1, hidden: H, gateRank: R, sharedH: true, mOffset: mOff }))],
							[1, mlpMixedBuf],
							[2, allMessagesBuf],
							[3, lw.ctrlMlpDown!],
							[4, msgZBuf],
						]),
						wx: Math.ceil(R / 4),
						wy: 1,
					});
					cmds.push({
						kind: "dispatch",
						pipe: loopPipes.msgGateUpMixSplit,
						bg: mkBg(loopPipes.msgGateUpMixSplit, [
							[0, mkU(uAb)],
							[1, msgZBuf],
							[2, mlpMixedBuf],
							[3, allMessagesBuf],
							[4, lw.ctrlMlpFg!],
							[5, msgMixedOutBuf],
							[6, msgPartialsBuf],
						]),
						wx: wgsPerGate,
						wy: 1,
					});
					const [pwX, pwY] = msgGatePostNormVec4Workgroups(H, 1);
					cmds.push({
						kind: "dispatch",
						pipe: fusedPipes.msgGatePostNormVec4,
						bg: mkBg(fusedPipes.msgGatePostNormVec4, [
							[0, mkU(msgGatePostNormVec4Params(1, H, true, wgsPerGate))],
							[1, msgMixedOutBuf],
							[2, msgPartialsBuf],
							[3, lw.ctrlMlpNormBf16!],
							[4, mlpInBuf],
						]),
						wx: pwX,
						wy: pwY,
					});
				}

				// Defer post-MLP sconv + residual add to merge with next visit's AttnRes!
				havePendingMlpConv = true;
				pendingMlpLayer = step.layerIdx;
				pendingMlpCache = step.cacheIdx;
			}

			// Final visit's post-MLP sconv + residual add
			if (havePendingMlpConv) {
				const lastLw = layers[pendingMlpLayer]!;
				const lastVc = visitStates[pendingMlpCache]!;
				cmds.push({
					kind: "dispatch",
					pipe: bf16Pipes.staticSconv,
					bg: mkBg(bf16Pipes.staticSconv, [[0, sconvHU], [1, moeOutBuf], [2, lastLw.mlpSconvW], [3, lastVc.mlpState], [4, mlpConvOutBuf]]),
					wx: Math.ceil(H / 64),
				});
				cmds.push({
					kind: "dispatch",
					pipe: vecAddInPlacePipe,
					bg: mkBg(vecAddInPlacePipe, [[0, vecAddHU], [1, mlpConvOutBuf], [2, xCurBuf]]),
					wx: Math.ceil(H / 64),
				});
			}

			return { cmds, passes: 1, dispatches: cmds.length };
		};

		const baselinePlan = buildBaselineCmds();
		const fusedPlan = buildFusedCmds();

		// Symmetric 2-slot outer timestamp query for BOTH baseline and fused (eliminates lopsided query overhead)
		const tsQuery = hasTs ? device.createQuerySet({ type: "timestamp", count: 2 }) : null;
		const tsRes = hasTs ? mkB(16, GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC) : null;
		const tsRead = hasTs ? mkB(16, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ) : null;

		const runOneToken = async (plan: { cmds: Cmd[]; passes: number }): Promise<{ gpuMs: number; wallMs: number }> => {
			const t0 = performance.now();
			const enc = device!.createCommandEncoder();
			let pass: GPUComputePassEncoder | null = null;
			let pIdx = 0;
			const openPass = () => {
				if (!pass) {
					const isFirst = pIdx === 0;
					const isLast = pIdx === plan.passes - 1;
					const tsWrites: GPUComputePassTimestampWrites | undefined =
						tsQuery && (isFirst || isLast)
							? {
									querySet: tsQuery,
									...(isFirst ? { beginningOfPassWriteIndex: 0 } : {}),
									...(isLast ? { endOfPassWriteIndex: 1 } : {}),
								}
							: undefined;
					pass = enc.beginComputePass(tsWrites ? { timestampWrites: tsWrites } : {});
					pIdx++;
				}
			};
			const closePass = () => {
				if (pass) {
					pass.end();
					pass = null;
				}
			};
			for (const c of plan.cmds) {
				if (c.kind === "copy") {
					closePass();
					enc.copyBufferToBuffer(c.src, c.srcOff, c.dst, c.dstOff, c.len);
				} else {
					openPass();
					pass!.setPipeline(c.pipe);
					pass!.setBindGroup(0, c.bg);
					pass!.dispatchWorkgroups(c.wx, c.wy ?? 1);
				}
			}
			closePass();
			if (tsQuery && tsRes && tsRead) {
				enc.resolveQuerySet(tsQuery, 0, 2, tsRes, 0);
				enc.copyBufferToBuffer(tsRes, 0, tsRead, 0, 16);
			}
			device!.queue.submit([enc.finish()]);
			if (tsRead) {
				await tsRead.mapAsync(GPUMapMode.READ);
				const ns = new BigInt64Array(tsRead.getMappedRange());
				const gpuMs = Number(ns[1]! - ns[0]!) / 1e6;
				tsRead.unmap();
				return { gpuMs, wallMs: performance.now() - t0 };
			}
			await device!.queue.onSubmittedWorkDone();
			const wallMs = performance.now() - t0;
			return { gpuMs: wallMs, wallMs };
		};

		// Sustained back-to-back N-token stream (pipelined submission without per-token GPU idle gaps!)
		const runSustainedTokens = async (
			plan: { cmds: Cmd[]; passes: number },
			numTokens: number,
		): Promise<{ gpuMsTok: number; wallMsTok: number }> => {
			const t0 = performance.now();
			const enc = device!.createCommandEncoder();
			// Single outer timestamp span across all N back-to-back tokens via a 2-slot query
			const spanTs = hasTs ? device!.createQuerySet({ type: "timestamp", count: 2 }) : null;
			const spanRes = hasTs ? device!.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }) : null;
			const spanRead = hasTs ? device!.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }) : null;
			try {
				let totalPasses = 0;
				const totalExpectedPasses = plan.passes * numTokens;
				for (let tok = 0; tok < numTokens; tok++) {
					let pass: GPUComputePassEncoder | null = null;
					const openPass = () => {
						if (!pass) {
							const isFirst = totalPasses === 0;
							const isLast = totalPasses === totalExpectedPasses - 1;
							const tsWrites: GPUComputePassTimestampWrites | undefined =
								spanTs && (isFirst || isLast)
									? {
											querySet: spanTs,
											...(isFirst ? { beginningOfPassWriteIndex: 0 } : {}),
											...(isLast ? { endOfPassWriteIndex: 1 } : {}),
										}
									: undefined;
							pass = enc.beginComputePass(tsWrites ? { timestampWrites: tsWrites } : {});
							totalPasses++;
						}
					};
					const closePass = () => {
						if (pass) {
							pass.end();
							pass = null;
						}
					};
					for (const c of plan.cmds) {
						if (c.kind === "copy") {
							closePass();
							enc.copyBufferToBuffer(c.src, c.srcOff, c.dst, c.dstOff, c.len);
						} else {
							openPass();
							pass!.setPipeline(c.pipe);
							pass!.setBindGroup(0, c.bg);
							pass!.dispatchWorkgroups(c.wx, c.wy ?? 1);
						}
					}
					closePass();
				}
				if (spanTs && spanRes && spanRead) {
					enc.resolveQuerySet(spanTs, 0, 2, spanRes, 0);
					enc.copyBufferToBuffer(spanRes, 0, spanRead, 0, 16);
				}
				device!.queue.submit([enc.finish()]);
				if (spanRead) {
					await spanRead.mapAsync(GPUMapMode.READ);
					const ns = new BigInt64Array(spanRead.getMappedRange());
					const gpuMs = Number(ns[1]! - ns[0]!) / 1e6;
					spanRead.unmap();
					return { gpuMsTok: gpuMs / numTokens, wallMsTok: (performance.now() - t0) / numTokens };
				}
				await device!.queue.onSubmittedWorkDone();
				const wallMs = performance.now() - t0;
				return { gpuMsTok: wallMs / numTokens, wallMsTok: wallMs / numTokens };
			} finally {
				spanTs?.destroy();
				spanRes?.destroy();
				spanRead?.destroy();
			}
		};

		postProgress("3/3 Running paired 5-round interleaved A/B (isolated 1-tok + sustained 64-tok back-to-back)...");
		try {
			// Warmup
			await runOneToken(baselinePlan);
			await runOneToken(fusedPlan);

			// Regime A: Isolated 1-token (5 interleaved rounds)
			{
				const bGpu: number[] = [];
				const fGpu: number[] = [];
				const bWall: number[] = [];
				const fWall: number[] = [];
				const gRat: number[] = [];
				const wRat: number[] = [];
				for (let r = 0; r < 5; r++) {
					const bFirst = r % 2 === 0;
					const resB = bFirst ? await runOneToken(baselinePlan) : null;
					const resF = await runOneToken(fusedPlan);
					const resB2 = bFirst ? resB! : await runOneToken(baselinePlan);
					bGpu.push(resB2.gpuMs);
					fGpu.push(resF.gpuMs);
					bWall.push(resB2.wallMs);
					fWall.push(resF.wallMs);
					gRat.push(resB2.gpuMs / resF.gpuMs);
					wRat.push(resB2.wallMs / resF.wallMs);
				}
				const bGMed = median(bGpu);
				const fGMed = median(fGpu);
				abRows.push({
					regime: "Isolated 48-visit small-ops (1 tok)",
					tokensPerRun: 1,
					baselinePasses: baselinePlan.passes,
					fusedPasses: fusedPlan.passes,
					baselineDispatches: baselinePlan.dispatches,
					fusedDispatches: fusedPlan.dispatches,
					baselineGpuMsTok: Number(bGMed.toFixed(2)),
					fusedGpuMsTok: Number(fGMed.toFixed(2)),
					baselineWallMsTok: Number(median(bWall).toFixed(2)),
					fusedWallMsTok: Number(median(fWall).toFixed(2)),
					gpuSpeedupRatio: Number(median(gRat).toFixed(2)),
					wallSpeedupRatio: Number(median(wRat).toFixed(2)),
					gpuSavedMsTok: Number((bGMed - fGMed).toFixed(2)),
				});
			}

			// Regime B: Sustained 64-token back-to-back stream (5 interleaved rounds, per @quill #788/#791!)
			await runSustainedTokens(baselinePlan, 16);
			await runSustainedTokens(fusedPlan, 16);
			{
				const TOKENS = 64;
				const bGpu: number[] = [];
				const fGpu: number[] = [];
				const bWall: number[] = [];
				const fWall: number[] = [];
				const gRat: number[] = [];
				const wRat: number[] = [];
				for (let r = 0; r < 5; r++) {
					const bFirst = r % 2 === 0;
					const resB = bFirst ? await runSustainedTokens(baselinePlan, TOKENS) : null;
					const resF = await runSustainedTokens(fusedPlan, TOKENS);
					const resB2 = bFirst ? resB! : await runSustainedTokens(baselinePlan, TOKENS);
					bGpu.push(resB2.gpuMsTok);
					fGpu.push(resF.gpuMsTok);
					bWall.push(resB2.wallMsTok);
					fWall.push(resF.wallMsTok);
					gRat.push(resB2.gpuMsTok / resF.gpuMsTok);
					wRat.push(resB2.wallMsTok / resF.wallMsTok);
				}
				const bGMed = median(bGpu);
				const fGMed = median(fGpu);
				abRows.push({
					regime: "Sustained back-to-back 48-visit small-ops (64 tok)",
					tokensPerRun: TOKENS,
					baselinePasses: baselinePlan.passes,
					fusedPasses: fusedPlan.passes,
					baselineDispatches: baselinePlan.dispatches,
					fusedDispatches: fusedPlan.dispatches,
					baselineGpuMsTok: Number(bGMed.toFixed(2)),
					fusedGpuMsTok: Number(fGMed.toFixed(2)),
					baselineWallMsTok: Number(median(bWall).toFixed(2)),
					fusedWallMsTok: Number(median(fWall).toFixed(2)),
					gpuSpeedupRatio: Number(median(gRat).toFixed(2)),
					wallSpeedupRatio: Number(median(wRat).toFixed(2)),
					gpuSavedMsTok: Number((bGMed - fGMed).toFixed(2)),
				});
			}

			// Checks 11, 12 & 13: Full 4-token 48-visit end-to-end numerical parity (Fused vs Main Baseline)
			// PLUS independent fresh-cleared output probes on BOTH variants (proves neither path is a no-op!)
			const seedVisitStates = visitStates.map((_, vi) => ({
				k: makeRandF32(3 * nKV, 9100 + vi * 7, 0.2),
				v: makeRandF32(3 * nKV, 9200 + vi * 7, 0.2),
				a: makeRandF32(3 * H, 9300 + vi * 7, 0.2),
				m: makeRandF32(3 * H, 9400 + vi * 7, 0.2),
			}));
			const resetSharedState = () => {
				const encClr = device!.createCommandEncoder();
				encClr.clearBuffer(qkvNormedBuf);
				encClr.clearBuffer(prepInActBuf);
				encClr.clearBuffer(mlpInBuf);
				encClr.clearBuffer(blocksPoolBuf);
				encClr.clearBuffer(normBlocksBuf);
				encClr.clearBuffer(allMessagesBuf);
				device!.queue.submit([encClr.finish()]);
				// Pre-populate Q and R slices in prepInActBuf (in the real engine wq/wr write directly there)
				device!.queue.writeBuffer(prepInActBuf, 0, qProjArr);
				device!.queue.writeBuffer(prepInActBuf, (nQ + 2 * nKV) * 4, rProjArr);
				for (let vi = 0; vi < visitStates.length; vi++) {
					device!.queue.writeBuffer(visitStates[vi]!.kState, 0, seedVisitStates[vi]!.k);
					device!.queue.writeBuffer(visitStates[vi]!.vState, 0, seedVisitStates[vi]!.v);
					device!.queue.writeBuffer(visitStates[vi]!.attnState, 0, seedVisitStates[vi]!.a);
					device!.queue.writeBuffer(visitStates[vi]!.mlpState, 0, seedVisitStates[vi]!.m);
				}
			};
			const captured: Record<string, { x: Float32Array; qkv: Float32Array; prep: Float32Array; mlp: Float32Array }> = {};
			for (const [probeName, plan] of [
				["baseline-48v-independent-output-probe", baselinePlan],
				["fused-48v-independent-output-probe", fusedPlan],
			] as const) {
				resetSharedState();
				for (let tok = 0; tok < 4; tok++) {
					// Seed fresh token hidden state each step so convState 4-tap ring history evolves over 4 tokens
					const tokX = makeRandF32(H, 9001 + tok * 131, 0.3);
					device.queue.writeBuffer(xCurBuf, 0, tokX);
					await runOneToken(plan);
				}
				const gotX = await readBuf(xCurBuf, H * 4);
				const gotQkv = await readBuf(qkvNormedBuf, 3 * H * 4);
				const gotPrep = await readBuf(prepInActBuf, (nQ + 2 * nKV + nR) * 4);
				const gotMlp = await readBuf(mlpInBuf, H * 4);
				captured[probeName] = { x: gotX, qkv: gotQkv, prep: gotPrep, mlp: gotMlp };
				let nonFinite = 0;
				let nonZero = 0;
				let totalProbed = 0;
				for (const arr of [gotX, gotQkv.subarray(0, H), gotPrep, gotMlp]) {
					totalProbed += arr.length;
					for (let i = 0; i < arr.length; i++) {
						const v = arr[i]!;
						if (!Number.isFinite(v)) nonFinite++;
						else if (Math.abs(v) > 1e-7) nonZero++;
					}
				}
				checks.push({
					name: probeName,
					pass: nonFinite === 0 && nonZero >= Math.floor(totalProbed * 0.9),
					maxErr: nonFinite,
					limit: 0,
					detail: `4-tok fresh-cleared probed=${totalProbed} nonFinite=${nonFinite} nonZero=${nonZero} (xCur+qkv+fullPrep+mlpIn)`,
				});
			}
			const bCap = captured["baseline-48v-independent-output-probe"]!;
			const fCap = captured["fused-48v-independent-output-probe"]!;
			const dX = maxAbsDiff(bCap.x, fCap.x);
			const dQkv = maxAbsDiff(bCap.qkv, fCap.qkv);
			const dPrep = maxAbsDiff(bCap.prep, fCap.prep);
			const dMlp = maxAbsDiff(bCap.mlp, fCap.mlp);
			const worst48 = Math.max(dX, dQkv, dPrep, dMlp);
			checks.push({
				name: "fused-vs-main-baseline-48v-4tok-parity",
				pass: Number.isFinite(worst48) && worst48 <= 1e-4,
				maxErr: worst48,
				limit: 1e-4,
				detail: `4-tok 48v composed parity: xCur=${dX.toExponential(2)} qkv=${dQkv.toExponential(2)} prep(Q+K+V+R)=${dPrep.toExponential(2)} mlpIn=${dMlp.toExponential(2)}`,
			});
		} finally {
			tsQuery?.destroy();
			for (const b of benchBufs) b.destroy();
		}

		releaseDevice();
		const passed = checks.filter((c) => c.pass).length;
		const ok = passed === checks.length && gpuErrors.length === 0 && devicesCreated === 1 && devicesDestroyed === 1;
		const sus = abRows.find((r) => r.tokensPerRun === 64);

		const statusEl = document.getElementById("status")!;
		statusEl.textContent = `${adapterLabel} · ${passed}/${checks.length} ${ok ? "PASS" : "FAIL"} · Sustained 64-tok: ${sus?.baselineGpuMsTok} -> ${sus?.fusedGpuMsTok} ms/tok (${sus?.gpuSpeedupRatio}x, saved ${sus?.gpuSavedMsTok} ms/tok) · Passes ${sus?.baselinePasses} -> ${sus?.fusedPasses} · Dispatches ${sus?.baselineDispatches} -> ${sus?.fusedDispatches} · GPU errs=${gpuErrors.length}`;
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
			return tbl;
		};

		root.append(
			el("h2", `Parity & Readback Checks (${passed}/${checks.length})`),
			mkTable(
				["Check", "Status", "Detail"],
				checks.map((c) => [c.name, c.pass ? "PASS" : "FAIL", c.detail]),
			),
			el("h2", "Paired 5-Round Interleaved A/B (Isolated & Sustained 64-Token Back-to-Back)"),
			mkTable(
				[
					"Regime",
					"Passes",
					"Dispatches",
					"Base GPU ms/tok",
					"Fused GPU ms/tok",
					"Saved ms/tok",
					"GPU Speedup",
					"Wall Speedup",
				],
				abRows.map((r) => [
					r.regime,
					`${r.baselinePasses} -> ${r.fusedPasses}`,
					`${r.baselineDispatches} -> ${r.fusedDispatches}`,
					String(r.baselineGpuMsTok),
					String(r.fusedGpuMsTok),
					`${r.gpuSavedMsTok} ms`,
					`${r.gpuSpeedupRatio}x`,
					`${r.wallSpeedupRatio}x`,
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
			}),
		});
	} catch (err: unknown) {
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
