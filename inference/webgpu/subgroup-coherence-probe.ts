// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/webgpu/subgroup-coherence-probe.ts

/**
 * Lightweight startup WebGPU subgroup coherence self-test (`< 5 ms` cold / `~1 ms` warm, `0 B` retained VRAM).
 *
 * Some browser/driver backends (notably Windows D3D12/DXC on NVIDIA in Edge/Chrome) advertise
 * `subgroups` with `subgroupMinSize = subgroupMaxSize = 32` yet silently miscompile or misroute
 * subgroup shuffles / `subgroup_id` reductions (especially in 2D workgroups or with `f16` +
 * `workgroupBarrier()`), causing corrupted model logits while workgroup fallback runs cleanly.
 *
 * This probe runs four single-workgroup verification dispatches in one command buffer:
 *   1. 1D `@workgroup_size(256, 1, 1)`: `subgroup_size`, `num_subgroups`, bijective
 *      `(subgroup_id, subgroup_invocation_id)`, `subgroupAdd(f32)`, `subgroupMax(f32)`,
 *      `subgroupMin(f32)`, `subgroupOr(u32)`, `subgroupShuffleXor(u32/f32, 1..16)`,
 *      `subgroupShuffle(u32/f32)`, `subgroupElect()`, `subgroupInclusiveAdd(u32)`, and `subgroupAny()`.
 *   2. 2D `@workgroup_size(8, 16, 1)`: CPTC streaming layout (`L=8, G=16`) with shared-memory
 *      load + `workgroupBarrier()` + `u32` lookahead `subgroupShuffleXor(w, 1u)` + 8-lane
 *      `subgroupShuffleXor(f32, 4/2/1)` reduction.
 *   3. 2D `@workgroup_size(4, 32, 1)` (when `shader-f16` is present): Q4/Q3A `F16ShX` layout
 *      with `shX` `vec4<f16>` load, 16-lane `subgroupShuffleXor` `shXSum`, barrier, `f16` dot,
 *      and 4-lane `subgroupShuffleXor(f32, 2/1)` reduction.
 *   4. 2D `@workgroup_size(32, 4, 1)`: dense Q3A/Q4 layout, where each `subgroupAdd` follows an
 *      `if (lane == 0u)` storage write. NVIDIA on D3D12 (RTX 4090, Edge 159) sums lane 0 alone
 *      from the second row on, which passes checks 1-3 and still corrupts every dense projection.
 *
 * Results are cached per `GPUDevice` via `WeakMap` and never throw on GPU validation/driver
 * failures — failing closed to `{ coherent: false, coherent32: false, recommendedForceWorkgroup: true }`.
 */

export interface SubgroupWidthAdapterInfo {
	readonly subgroupMinSize?: number;
	readonly subgroupMaxSize?: number;
}

export interface SubgroupCoherenceProbeResult {
	/** True when all executed subgroup primitives (1D, 2D, and f16 if supported) matched exact references. */
	readonly coherent: boolean;
	/** True when `coherent` AND observed `sgSize === 32` with explicit `subgroupMinSize === 32 && subgroupMaxSize === 32` adapter bounds (required by 32-lane `InklingRealEngine` & `InklingDFlash2Drafter` paths). */
	readonly coherent32: boolean;
	/** True when `coherent` AND `f16` 2D shared-X subgroup path passed (or `shader-f16` is not enabled). */
	readonly f16Coherent: boolean;
	/** Recommended `forceWorkgroup` flag for `InklingRealEngine` (`!coherent32`). */
	readonly recommendedForceWorkgroup: boolean;
	/** Runtime observed `@builtin(subgroup_size)` from the 1D `WG=256` probe (`0` if probe did not run). */
	readonly observedSubgroupSize: number;
	/** Runtime observed `@builtin(num_subgroups)` from the 1D `WG=256` probe (`0` if probe did not run). */
	readonly observedNumSubgroups: number;
	/** Concise diagnostic reason (`"ok"` when passing). */
	readonly reason: string;
	/** Total probe wall time in milliseconds. */
	readonly elapsedMs: number;
}

export interface SubgroupCoherenceProbeOptions {
	/** Bypass the per-`GPUDevice` cache and re-execute the GPU probe (default `false`). */
	forceRefresh?: boolean;
	/** Optional `GPUAdapterInfo` subgroup bounds for browsers where `device.adapterInfo` is unavailable. */
	adapterInfo?: SubgroupWidthAdapterInfo;
}

export const SUBGROUP_PROBE_1D_WGSL = /* wgsl */ `enable subgroups;
requires subgroup_id;
diagnostic(off, subgroup_uniformity);

@group(0) @binding(0) var<storage, read_write> outU32: array<u32>;
@group(0) @binding(1) var<storage, read_write> seen: array<atomic<u32>>;

// outU32[0] = sgSize, outU32[1] = numSg
// seen[0..255] = per-linear-index invocation count (must all be 1)
// seen[256] = combined error bitmask across all 256 invocations (must be 0)
// seen[257] = total subgroupElect() count across workgroup (must equal numSg)
//   bit 0 (0x001): invalid sgSize or sgSize * numSg != 256
//   bit 1 (0x002): lin out of bounds
//   bit 2 (0x004): subgroupAdd(f32) mismatch
//   bit 3 (0x008): subgroupMax(f32) mismatch
//   bit 4 (0x010): subgroupMin(f32) mismatch
//   bit 5 (0x020): subgroupOr(u32) mismatch
//   bit 6 (0x040): subgroupShuffleXor(u32) mismatch
//   bit 7 (0x080): subgroupShuffleXor(f32) butterfly reduction mismatch
//   bit 8 (0x100): subgroupShuffle(u32/f32) reverse-lane mismatch
//   bit 9 (0x200): subgroupInclusiveAdd(u32) mismatch
//   bit 10 (0x400): subgroupAny(bool) mismatch
@compute @workgroup_size(256, 1, 1)
fn main(
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_invocation_id) sgLane: u32,
	@builtin(subgroup_id) sgId: u32,
	@builtin(subgroup_size) sgSize: u32,
	@builtin(num_subgroups) numSg: u32,
) {
	if (lid.x == 0u) {
		outU32[0] = sgSize;
		outU32[1] = numSg;
	}
	var err = 0u;
	let validShape = sgSize >= 4u && sgSize <= 128u && (sgSize & (sgSize - 1u)) == 0u && sgSize * numSg == 256u;
	if (!validShape) {
		err |= 1u;
	}
	let lin = sgId * sgSize + sgLane;
	if (lin < 256u) {
		atomicAdd(&seen[lin], 1u);
	} else {
		err |= 2u;
	}
	if (validShape) {
		if (subgroupElect()) {
			atomicAdd(&seen[257], 1u);
		}

		// Exact integer values in f32 (<= 4096, zero rounding error; !(a == b) catches NaN)
		let vAdd = f32((sgId + 1u) * 3u + sgLane);
		let gotAdd = subgroupAdd(vAdd);
		let expAdd = f32(sgSize * ((sgId + 1u) * 3u) + (sgSize * (sgSize - 1u)) / 2u);
		if (!(gotAdd == expAdd)) { err |= 4u; }

		// Non-monotonic lane permutation for min/max
		let perm = (sgLane ^ 3u) + sgId * 2u;
		let gotMax = subgroupMax(f32(perm));
		let expMax = f32((sgSize - 1u) + sgId * 2u);
		if (!(gotMax == expMax)) { err |= 8u; }

		let gotMin = subgroupMin(f32(perm));
		let expMin = f32(sgId * 2u);
		if (!(gotMin == expMin)) { err |= 16u; }

		// Bitwise OR across all lanes in subgroup (capped to 32-bit mask; shift strictly < 32)
		let bitVal = 1u << (sgLane & 31u);
		let gotOr = subgroupOr(bitVal);
		let expOr = select((1u << min(sgSize, 31u)) - 1u, 0xffffffffu, sgSize >= 32u);
		if (gotOr != expOr) { err |= 32u; }

		// u32 subgroupShuffleXor across masks 1, 2, 4, 8, 16 (bounded by sgSize)
		let uVal = ((sgId + 1u) << 16u) | (sgLane * 13u + 5u);
		if (subgroupShuffleXor(uVal, 1u) != (((sgId + 1u) << 16u) | ((sgLane ^ 1u) * 13u + 5u))) { err |= 64u; }
		if (subgroupShuffleXor(uVal, 2u) != (((sgId + 1u) << 16u) | ((sgLane ^ 2u) * 13u + 5u))) { err |= 64u; }
		if (sgSize >= 8u) {
			if (subgroupShuffleXor(uVal, 4u) != (((sgId + 1u) << 16u) | ((sgLane ^ 4u) * 13u + 5u))) { err |= 64u; }
		}
		if (sgSize >= 16u) {
			if (subgroupShuffleXor(uVal, 8u) != (((sgId + 1u) << 16u) | ((sgLane ^ 8u) * 13u + 5u))) { err |= 64u; }
		}
		if (sgSize >= 32u) {
			if (subgroupShuffleXor(uVal, 16u) != (((sgId + 1u) << 16u) | ((sgLane ^ 16u) * 13u + 5u))) { err |= 64u; }
			if (!(subgroupShuffleXor(vAdd, 16u) == f32((sgId + 1u) * 3u + (sgLane ^ 16u)))) { err |= 128u; }
		}

		// f32 butterfly reduction across 4-lane and 16-lane tiles
		let tileBase = sgLane & ~3u;
		var s4 = f32((sgId + 1u) * 11u + sgLane);
		s4 += subgroupShuffleXor(s4, 2u);
		s4 += subgroupShuffleXor(s4, 1u);
		let expS4 = f32(4u * ((sgId + 1u) * 11u) + 4u * tileBase + 6u);
		if (!(s4 == expS4)) { err |= 128u; }

		if (sgSize >= 16u) {
			let tile16 = sgLane & ~15u;
			var s16 = f32(sgId + sgLane + 1u);
			s16 += subgroupShuffleXor(s16, 8u);
			s16 += subgroupShuffleXor(s16, 4u);
			s16 += subgroupShuffleXor(s16, 2u);
			s16 += subgroupShuffleXor(s16, 1u);
			let expS16 = f32(16u * (sgId + 1u) + 16u * tile16 + 120u);
			if (!(s16 == expS16)) { err |= 128u; }
		}

		// subgroupShuffle (arbitrary lane indexing: reverse order within subgroup)
		let revLane = (sgSize - 1u) - sgLane;
		let gotShufU = subgroupShuffle(uVal, revLane);
		let expShufU = ((sgId + 1u) << 16u) | (revLane * 13u + 5u);
		let gotShufF = subgroupShuffle(vAdd, revLane);
		let expShufF = f32((sgId + 1u) * 3u + revLane);
		if (gotShufU != expShufU || !(gotShufF == expShufF)) { err |= 256u; }

		// subgroupInclusiveAdd(u32)
		let gotInc = subgroupInclusiveAdd(1u);
		if (gotInc != sgLane + 1u) { err |= 512u; }

		// subgroupAny(bool)
		if (!subgroupAny(sgLane == sgSize - 1u) || subgroupAny(sgLane >= sgSize)) { err |= 1024u; }
	}
	if (err != 0u) {
		atomicOr(&seen[256], err);
	}
}`;

export const SUBGROUP_PROBE_2D_CPTC_WGSL = /* wgsl */ `enable subgroups;
requires subgroup_id;
diagnostic(off, subgroup_uniformity);

@group(0) @binding(0) var<storage, read_write> outF32: array<f32>;
var<workgroup> shData: array<f32, 128>;

// Mimics emitCptcStreamingShader / SeqHM3 2D @workgroup_size(8, 16, 1):
// shared-memory fill + barrier + u32 lookahead subgroupShuffleXor(w, 1u) + 8-lane f32 shuffleXor reduction.
// Writes 16 exact group sums into outF32[0..15] and status flag into outF32[16].
@compute @workgroup_size(8, 16, 1)
fn main(
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_invocation_id) sgLane: u32,
	@builtin(subgroup_id) sgId: u32,
	@builtin(subgroup_size) sgSize: u32,
	@builtin(num_subgroups) sgCount: u32,
) {
	let fullSg = sgSize >= 8u && (sgSize & (sgSize - 1u)) == 0u && sgSize * sgCount == 128u;
	let tid = select(lid.y * 8u + lid.x, sgId * sgSize + sgLane, fullSg);
	let kLane = select(lid.x, sgLane & 7u, fullSg);
	let grp = select(lid.y, sgId * (sgSize >> 3u) + (sgLane >> 3u), fullSg);
	var acc = 0.0;
	for (var it = 0u; it < 2u; it++) {
		shData[tid] = f32(grp * 17u + kLane + 1u + it * 3u);
		workgroupBarrier();
		let cur = shData[grp * 8u + kLane];
		if (fullSg) {
			let wCur = grp * 8u + kLane + it;
			let wNbr = subgroupShuffleXor(wCur, 1u);
			let expNbr = grp * 8u + (kLane ^ 1u) + it;
			acc += select(-99999.0, cur, wNbr == expNbr);
		} else {
			acc += cur;
		}
		workgroupBarrier();
	}
	if (fullSg) {
		acc += subgroupShuffleXor(acc, 4u);
		acc += subgroupShuffleXor(acc, 2u);
		acc += subgroupShuffleXor(acc, 1u);
		if (kLane == 0u) {
			outF32[grp] = acc;
		}
		if (tid == 0u) {
			outF32[16] = 1.0;
		}
	} else if (tid == 0u) {
		outF32[16] = -1.0;
	}
}`;

export const SUBGROUP_PROBE_2D_F16_SHX_WGSL = /* wgsl */ `enable f16;
enable subgroups;
requires subgroup_id;
diagnostic(off, subgroup_uniformity);

@group(0) @binding(0) var<storage, read_write> outF32: array<f32>;
var<workgroup> shX: array<vec4<f16>, 128>;
var<workgroup> shXSum: array<f32, 8>;

// Mimics emitQ4F16ShXFixedBWGSL / q3a small-T 2D @workgroup_size(4, 32, 1):
// 16-lane subgroupShuffleXor xSum + shX vec4<f16> dot + 4-lane subgroupShuffleXor row sum.
// Writes 32 row outputs into outF32[0..31] and status into outF32[32].
@compute @workgroup_size(4, 32, 1)
fn main(
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_invocation_id) sgLane: u32,
	@builtin(subgroup_id) sgId: u32,
	@builtin(subgroup_size) sgSize: u32,
	@builtin(num_subgroups) sgCount: u32,
) {
	let fullSg = sgSize >= 16u && (sgSize & (sgSize - 1u)) == 0u && sgSize * sgCount == 128u;
	if (!fullSg) {
		if (lid.x == 0u && lid.y == 0u) { outF32[32] = -1.0; }
		return;
	}
	let linIdx = sgId * sgSize + sgLane;
	let lane = linIdx & 3u;
	let row = linIdx >> 2u;
	let loadB = linIdx >> 4u;
	let loadK = linIdx & 15u;
	let xv = vec4<f32>(f32(loadB + 1u), f32(loadK + 1u), 1.0, 2.0);
	shX[linIdx] = vec4<f16>(xv);
	var xSumPart = (xv.x + xv.y) + (xv.z + xv.w);
	xSumPart += subgroupShuffleXor(xSumPart, 8u);
	xSumPart += subgroupShuffleXor(xSumPart, 4u);
	xSumPart += subgroupShuffleXor(xSumPart, 2u);
	xSumPart += subgroupShuffleXor(xSumPart, 1u);
	if (loadK == 0u) {
		shXSum[loadB] = xSumPart;
	}
	workgroupBarrier();
	let w = vec4<f16>(1.0h, 1.0h, 1.0h, 1.0h);
	let xb = lane * 4u;
	let d0 = dot(w, shX[xb]) + dot(w, shX[xb + 1u]);
	let d1 = dot(w, shX[xb + 2u]) + dot(w, shX[xb + 3u]);
	var acc = f32(d0 + d1);
	if (lane == 0u) {
		acc += f32(row + 1u) * shXSum[0];
	}
	acc += subgroupShuffleXor(acc, 2u);
	acc += subgroupShuffleXor(acc, 1u);
	if (lane == 0u) {
		outF32[row] = acc;
	}
	if (linIdx == 0u) {
		outF32[32] = 1.0;
	}
}`;

export const SUBGROUP_PROBE_BRANCH_WGSL = /* wgsl */ `enable subgroups;
requires subgroup_id;
diagnostic(off, subgroup_uniformity);

@group(0) @binding(0) var<storage, read_write> outF32: array<f32>;

// Keep each write between two sums: moving the sums together hides the fault this checks for.
// Writes 3 exact row sums per subgroup into outF32[sgId * 3 + row].
@compute @workgroup_size(32, 4, 1)
fn main(
	@builtin(subgroup_invocation_id) sgLane: u32,
	@builtin(subgroup_id) sgId: u32,
	@builtin(subgroup_size) sgSize: u32,
) {
	let v = f32(sgId * sgSize + sgLane + 1u);
	let s0 = subgroupAdd(v);
	if (sgLane == 0u) { outF32[sgId * 3u] = s0; }
	let s1 = subgroupAdd(v + 1.0);
	if (sgLane == 0u) { outF32[sgId * 3u + 1u] = s1; }
	let s2 = subgroupAdd(v + 2.0);
	if (sgLane == 0u) { outF32[sgId * 3u + 2u] = s2; }
}`;

const probeCache = new WeakMap<GPUDevice, Promise<SubgroupCoherenceProbeResult>>();

function applyAdapterBounds(
	raw: SubgroupCoherenceProbeResult,
	device: GPUDevice,
	explicitInfo?: SubgroupWidthAdapterInfo,
): SubgroupCoherenceProbeResult {
	if (!raw.coherent) {
		return raw;
	}
	const info =
		explicitInfo ??
		(device as GPUDevice & { adapterInfo?: SubgroupWidthAdapterInfo }).adapterInfo;
	const minSg = info?.subgroupMinSize;
	const maxSg = info?.subgroupMaxSize;
	const hasBothBounds = minSg !== undefined && maxSg !== undefined;
	const boundsFixed32 = minSg === 32 && maxSg === 32;
	const fixed32 = raw.observedSubgroupSize === 32 && boundsFixed32;
	let reason = "ok";
	if (raw.observedSubgroupSize !== 32) {
		reason = `observed_subgroup_size_${raw.observedSubgroupSize}`;
	} else if (!hasBothBounds) {
		reason =
			minSg === undefined && maxSg === undefined
				? "missing_subgroup_size_bounds"
				: `incomplete_subgroup_size_bounds_${String(minSg)}_${String(maxSg)}`;
	} else if (!boundsFixed32) {
		reason = `non_fixed32_subgroup_bounds_${minSg}_${maxSg}`;
	}
	return {
		coherent: true,
		coherent32: fixed32,
		f16Coherent: raw.f16Coherent,
		recommendedForceWorkgroup: !fixed32,
		observedSubgroupSize: raw.observedSubgroupSize,
		observedNumSubgroups: raw.observedNumSubgroups,
		reason,
		elapsedMs: raw.elapsedMs,
	};
}

function failResult(
	reason: string,
	t0: number,
	observedSubgroupSize = 0,
	observedNumSubgroups = 0,
): SubgroupCoherenceProbeResult {
	return {
		coherent: false,
		coherent32: false,
		f16Coherent: false,
		recommendedForceWorkgroup: true,
		observedSubgroupSize,
		observedNumSubgroups,
		reason,
		elapsedMs: Math.max(0, performance.now() - t0),
	};
}

async function runSubgroupCoherenceProbe(
	device: GPUDevice,
): Promise<SubgroupCoherenceProbeResult> {
	const t0 = performance.now();
	if (!device.features.has("subgroups")) {
		return failResult("missing_subgroups_feature", t0);
	}
	const wgslFeats = globalThis.navigator?.gpu?.wgslLanguageFeatures;
	if (wgslFeats && !wgslFeats.has("subgroup_id")) {
		return failResult("missing_subgroup_id_language_feature", t0);
	}

	const hasF16 = device.features.has("shader-f16");
	const owned: GPUBuffer[] = [];
	const mkBuf = (size: number, usage: number, label: string) => {
		const b = device.createBuffer({ size, usage, label });
		owned.push(b);
		return b;
	};

	let scopesPushed = 0;
	try {
		device.pushErrorScope("validation");
		scopesPushed++;
		device.pushErrorScope("internal");
		scopesPushed++;

		const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
		const out1d = mkBuf(4 * 4, S, "sg_probe_1d_out");
		const seen1d = mkBuf(258 * 4, S, "sg_probe_1d_seen");
		const out2d = mkBuf(32 * 4, S, "sg_probe_2d_out");
		const outF16 = hasF16 ? mkBuf(64 * 4, S, "sg_probe_f16_out") : null;

		const outBranch = mkBuf(96 * 4, S, "sg_probe_branch_out");

		const totalReadBytes = (4 + 258 + 32 + 96 + (hasF16 ? 64 : 0)) * 4;
		const readBuf = mkBuf(totalReadBytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, "sg_probe_read");

		const mkPipe = (label: string, code: string) =>
			device.createComputePipeline({
				label,
				layout: "auto",
				compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
			});

		const pipe1d = mkPipe("sg_probe_1d", SUBGROUP_PROBE_1D_WGSL);
		const pipe2d = mkPipe("sg_probe_2d_cptc", SUBGROUP_PROBE_2D_CPTC_WGSL);
		const pipeF16 = hasF16 ? mkPipe("sg_probe_2d_f16_shx", SUBGROUP_PROBE_2D_F16_SHX_WGSL) : null;

		const pipeBranch = mkPipe("sg_probe_branch", SUBGROUP_PROBE_BRANCH_WGSL);

		const bg1d = device.createBindGroup({
			layout: pipe1d.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: out1d } },
				{ binding: 1, resource: { buffer: seen1d } },
			],
		});
		const bg2d = device.createBindGroup({
			layout: pipe2d.getBindGroupLayout(0),
			entries: [{ binding: 0, resource: { buffer: out2d } }],
		});
		const bgBranch = device.createBindGroup({
			layout: pipeBranch.getBindGroupLayout(0),
			entries: [{ binding: 0, resource: { buffer: outBranch } }],
		});
		const bgF16 =
			pipeF16 && outF16
				? device.createBindGroup({
						layout: pipeF16.getBindGroupLayout(0),
						entries: [{ binding: 0, resource: { buffer: outF16 } }],
					})
				: null;

		const enc = device.createCommandEncoder({ label: "sg_coherence_probe" });
		enc.clearBuffer(out1d);
		enc.clearBuffer(seen1d);
		enc.clearBuffer(out2d);
		enc.clearBuffer(outBranch);
		if (outF16) enc.clearBuffer(outF16);

		const pass = enc.beginComputePass({ label: "sg_coherence_probe_pass" });
		pass.setPipeline(pipe1d);
		pass.setBindGroup(0, bg1d);
		pass.dispatchWorkgroups(1, 1, 1);

		pass.setPipeline(pipe2d);
		pass.setBindGroup(0, bg2d);
		pass.dispatchWorkgroups(1, 1, 1);

		pass.setPipeline(pipeBranch);
		pass.setBindGroup(0, bgBranch);
		pass.dispatchWorkgroups(1, 1, 1);

		if (pipeF16 && bgF16) {
			pass.setPipeline(pipeF16);
			pass.setBindGroup(0, bgF16);
			pass.dispatchWorkgroups(1, 1, 1);
		}
		pass.end();

		let off = 0;
		enc.copyBufferToBuffer(out1d, 0, readBuf, off, 4 * 4);
		off += 4 * 4;
		enc.copyBufferToBuffer(seen1d, 0, readBuf, off, 258 * 4);
		off += 258 * 4;
		enc.copyBufferToBuffer(out2d, 0, readBuf, off, 32 * 4);
		off += 32 * 4;
		enc.copyBufferToBuffer(outBranch, 0, readBuf, off, 96 * 4);
		off += 96 * 4;
		if (outF16) {
			enc.copyBufferToBuffer(outF16, 0, readBuf, off, 64 * 4);
		}
		device.queue.submit([enc.finish()]);

		// Request both pops synchronously (LIFO) before the first await so no concurrent
		// caller can push/pop a scope in between or steal our validation error.
		let internalPop: Promise<GPUError | null> | null = null;
		let validationPop: Promise<GPUError | null> | null = null;
		if (scopesPushed >= 2) {
			scopesPushed--;
			internalPop = device.popErrorScope();
		}
		if (scopesPushed >= 1) {
			scopesPushed--;
			validationPop = device.popErrorScope();
		}
		const [internalSettled, validationSettled] = await Promise.allSettled([
			internalPop ?? Promise.resolve(null),
			validationPop ?? Promise.resolve(null),
		]);
		if (validationSettled.status === "rejected") {
			return failResult(`validation_pop_rejected: ${String(validationSettled.reason)}`, t0);
		}
		if (internalSettled.status === "rejected") {
			return failResult(`internal_pop_rejected: ${String(internalSettled.reason)}`, t0);
		}
		const validationErr = validationSettled.value;
		const internalErr = internalSettled.value;
		if (validationErr) return failResult(`validation_error: ${validationErr.message}`, t0);
		if (internalErr) return failResult(`internal_error: ${internalErr.message}`, t0);

		await readBuf.mapAsync(GPUMapMode.READ);
		const copy = readBuf.getMappedRange().slice(0);
		readBuf.unmap();

		const u32 = new Uint32Array(copy);
		const f32 = new Float32Array(copy);

		// 1. Validate 1D probe (out1d[0..3], seen1d[0..257] at u32[4..261])
		const sgSize = u32[0]!;
		const numSg = u32[1]!;
		const errMask = u32[4 + 256]!;
		const electCount = u32[4 + 257]!;
		if (errMask !== 0) {
			return failResult(`probe_1d_err_mask_0x${errMask.toString(16)}`, t0, sgSize, numSg);
		}
		if (sgSize < 4 || sgSize > 128 || (sgSize & (sgSize - 1)) !== 0 || sgSize * numSg !== 256) {
			return failResult(`probe_1d_invalid_shape_${sgSize}x${numSg}`, t0, sgSize, numSg);
		}
		if (electCount !== numSg) {
			return failResult(`probe_1d_elect_mismatch_${electCount}_vs_${numSg}`, t0, sgSize, numSg);
		}
		for (let i = 0; i < 256; i++) {
			if (u32[4 + i] !== 1) {
				return failResult(`probe_1d_non_bijective_seen[${i}]=${u32[4 + i]}`, t0, sgSize, numSg);
			}
		}

		// 2. Validate 2D CPTC probe (out2d starts at u32 index 262)
		const base2d = 4 + 258;
		if (sgSize >= 8) {
			const status2d = f32[base2d + 16]!;
			if (!Number.isFinite(status2d) || status2d !== 1.0) {
				return failResult(`probe_2d_cptc_non_uniform_status=${status2d}`, t0, sgSize, numSg);
			}
			for (let grp = 0; grp < 16; grp++) {
				// 2 iterations: sum_{it=0..1} sum_{k=0..7} (grp * 17 + k + 1 + it * 3)
				// = 2 * (8 * grp * 17 + 36) + 8 * 3 = 272 * grp + 96
				const exp = 272 * grp + 96;
				const got = f32[base2d + grp]!;
				if (!Number.isFinite(got) || got !== exp) {
					return failResult(`probe_2d_cptc_mismatch_grp${grp}: got=${got} exp=${exp}`, t0, sgSize, numSg);
				}
			}
		}

		// 3. Validate sums that follow a lane-0 branch (starts at index 294)
		const baseBranch = base2d + 32;
		for (let i = 0; i < (128 / sgSize) * 3; i++) {
			const exp = sgSize * (Math.floor(i / 3) * sgSize + 1 + (i % 3)) + (sgSize * (sgSize - 1)) / 2;
			const got = f32[baseBranch + i]!;
			if (got !== exp) {
				return failResult(`probe_branch_sum_mismatch_row${i % 3}: got=${got} exp=${exp}`, t0, sgSize, numSg);
			}
		}

		// 4. Validate 2D f16 ShX probe (starts at index 390)
		let f16Coherent = !hasF16;
		if (hasF16 && sgSize >= 16) {
			const baseF16 = baseBranch + 96;
			const statusF16 = f32[baseF16 + 32]!;
			if (!Number.isFinite(statusF16) || statusF16 !== 1.0) {
				return failResult(`probe_2d_f16_non_uniform_status=${statusF16}`, t0, sgSize, numSg);
			}
			// For loadB=0, loadK=0..15: xv = (1, loadK+1, 1, 2) -> sum(xv) = loadK + 5.
			// shXSum[0] = sum_{k=0..15} (k + 5) = 200.
			// Each row computes dot(ones, shX[0..15]) + (row + 1) * shXSum[0] = (row + 2) * 200.
			for (let row = 0; row < 32; row++) {
				const exp = (row + 2) * 200;
				const got = f32[baseF16 + row]!;
				if (!Number.isFinite(got) || got !== exp) {
					return failResult(`probe_2d_f16_mismatch_row${row}: got=${got} exp=${exp}`, t0, sgSize, numSg);
				}
			}
			f16Coherent = true;
		}

		return {
			coherent: true,
			coherent32: false,
			f16Coherent,
			recommendedForceWorkgroup: true,
			observedSubgroupSize: sgSize,
			observedNumSubgroups: numSg,
			reason: "ok",
			elapsedMs: Math.max(0, performance.now() - t0),
		};
	} catch (err) {
		const cleanupPops: Promise<GPUError | null>[] = [];
		while (scopesPushed > 0) {
			scopesPushed--;
			try {
				cleanupPops.push(device.popErrorScope());
			} catch {
				// ignore
			}
		}
		if (cleanupPops.length > 0) {
			await Promise.allSettled(cleanupPops);
		}
		const msg = err instanceof Error ? err.message : String(err);
		return failResult(`probe_exception: ${msg}`, t0);
	} finally {
		for (const b of owned) {
			try {
				b.destroy();
			} catch {
				// ignore
			}
		}
	}
}

/**
 * Run (or return cached) startup WebGPU subgroup coherence self-test for `device`.
 * Hardware GPU checks are cached per `GPUDevice`; explicit `adapterInfo` subgroup bounds
 * are evaluated per call and must strictly satisfy `subgroupMinSize === 32 && subgroupMaxSize === 32`
 * for `coherent32 === true`.
 * Never throws; fails closed to `{ coherent: false, coherent32: false, recommendedForceWorkgroup: true }`.
 */
export function probeWebGpuSubgroupCoherence(
	device: GPUDevice,
	opts: SubgroupCoherenceProbeOptions = {},
): Promise<SubgroupCoherenceProbeResult> {
	let rawPromise = opts.forceRefresh ? undefined : probeCache.get(device);
	if (!rawPromise) {
		rawPromise = runSubgroupCoherenceProbe(device);
		probeCache.set(device, rawPromise);
	}
	return rawPromise.then((raw) => applyAdapterBounds(raw, device, opts.adapterInfo));
}
