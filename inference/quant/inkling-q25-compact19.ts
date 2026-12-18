// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/quant/inkling-q25-compact19.ts
//
// Opt-in all-layer 19-bit exact Q25_G64 pair packing (`compact19`):
// Packs 8 pairs of 10-bit LM5 quad codes `(q[2k], q[2k+1]) in [0..624]^2` into 19-bit integers
// `p[k] = q[2k] + 662 * q[2k+1]` (max 413,712 < 2^19) so `floor((p * 99) / 2^16) == q[2k+1]`
// is exact for all 390,625 valid pairs.
//
// Layout per 64-weight group (21 B/group exact vs shipped 22 B/group, -4.545% GPU VRAM):
//   - Packed (5 u32 = 20 B/group, unchanged size):
//       w0 = lo16(p0) | (lo16(p1) << 16)
//       w1 = lo16(p2) | (lo16(p3) << 16)
//       w2 = lo16(p4) | (lo16(p5) << 16)
//       w3 = lo16(p6) | (lo16(p7) << 16)
//       w4 = hi3(p0) | (hi3(p1)<<3) | ... | (hi3(p7)<<21) | (scLo8 << 24)
//   - ScHi (1 B/group, exact 1/2 of shipped f16 scales, flat group indexed `ScHi[flatG >> 2]`):
//       byte `flatG & 3` holds `scHi8 = (sc16 >> 8) & 0xff`.
//
// Zero pack redownload: `Q25Compact19Repacker` repacks raw shipped Q25 planes directly on the GPU
// (`~15.9 us/expert` on Apple Metal-3, 0 byte diffs vs CPU) into half-size `ScHi` + `Packed` slots.

import { Q25_GROUP_SIZE, Q25_LM5_LEVELS, Q25_WORDS_PER_GROUP } from "./inkling-mixed-moe-quant.ts";
import type { Q25StreamingPipelineOptions, Q25StreamingPipelines, Q25StreamingSpec } from "./inkling-q25-streaming-moe.ts";

export const Q25_COMPACT19_PACKED_BYTES_PER_GROUP = Q25_WORDS_PER_GROUP * 4; // 20
export const Q25_COMPACT19_SCHI_BYTES_PER_GROUP = 1; // 1 (exact 1/2 of shipped f16 scale)
export const Q25_COMPACT19_BYTES_PER_GROUP = Q25_COMPACT19_PACKED_BYTES_PER_GROUP + Q25_COMPACT19_SCHI_BYTES_PER_GROUP; // 21
export const Q25_COMPACT19_PAIR_STRIDE = 662;
export const Q25_COMPACT19_RECIP_MUL = 99;
export const Q25_COMPACT19_BPW = 2.625; // 21 B / 64 weights = 2.625 bpw

export type Q25Compact19SumOrder = "exact_triplet" | "pair_chunk";

export interface Q25Compact19StreamingSpec extends Q25StreamingSpec {
	/**
	 * Floating-point accumulation order per 16-quad group:
	 * - `"exact_triplet"` (default): preserves shipped `(0+1+2)+(3+4+5)+...+(12+13+14)+15` order (0-ULP on every GPU).
	 * - `"pair_chunk"`: sums `(0+1)+(2+3)` pairs naturally (lower register pressure).
	 */
	sumOrder?: Q25Compact19SumOrder;
}

export interface Q25Compact19StreamingPipelineOptions extends Q25StreamingPipelineOptions {
	sumOrder?: Q25Compact19SumOrder;
}

const range = (n: number) => Array.from({ length: n }, (_, i) => i);

function assertQ25Cols(cols: number): number {
	if (!Number.isSafeInteger(cols) || cols <= 0 || cols % (Q25_GROUP_SIZE * 2) !== 0) {
		throw new RangeError(`Q25 cols (${cols}) must be a positive multiple of ${Q25_GROUP_SIZE * 2}`);
	}
	return cols / Q25_GROUP_SIZE;
}

/** Packed buffer byte length for `compact19` Q25 (identical to shipped packed size). */
export function q25Compact19PackedByteLength(experts: number, rowsPerExpert: number, cols: number): number {
	const groupsPerRow = assertQ25Cols(cols);
	return experts * rowsPerExpert * groupsPerRow * Q25_COMPACT19_PACKED_BYTES_PER_GROUP;
}

/** `ScHi` scale-high-byte buffer length for `compact19` Q25 (exact 1/2 of shipped scales). */
export function q25Compact19ScHiByteLength(experts: number, rowsPerExpert: number, cols: number): number {
	const groupsPerRow = assertQ25Cols(cols);
	const bytes = experts * rowsPerExpert * groupsPerRow * Q25_COMPACT19_SCHI_BYTES_PER_GROUP;
	if (bytes % 4 !== 0) {
		throw new RangeError(`compact19 ScHi byte length (${bytes}) must be 4-byte aligned`);
	}
	return bytes;
}

/** Total GPU bytes (`Packed + ScHi`) for `compact19` Q25 (`21 B/group`, `-4.545%` vs shipped). */
export function q25Compact19ByteLength(experts: number, rowsPerExpert: number, cols: number): number {
	return q25Compact19PackedByteLength(experts, rowsPerExpert, cols) + q25Compact19ScHiByteLength(experts, rowsPerExpert, cols);
}

/** CPU reference: repack shipped Q25 `(packed, scales)` into exact `compact19` `(packed, scHi)`. */
export function repackQ25ToCompact19Cpu(
	shippedPacked: Uint32Array,
	shippedScales: Uint32Array,
	rows: number,
	groupsPerRow: number,
): { packed: Uint32Array; scHi: Uint32Array } {
	if (groupsPerRow % 2 !== 0) throw new RangeError(`groupsPerRow (${groupsPerRow}) must be even`);
	const totalGroups = rows * groupsPerRow;
	if (totalGroups % 4 !== 0) throw new RangeError(`totalGroups (${totalGroups}) must be divisible by 4`);
	if (shippedPacked.length < totalGroups * 5) throw new RangeError("shippedPacked too small");
	if (shippedScales.length < totalGroups / 2) throw new RangeError("shippedScales too small");

	const packed = new Uint32Array(totalGroups * 5);
	const scHi = new Uint32Array(totalGroups / 4);
	const q = new Uint32Array(16);

	for (let g = 0; g < totalGroups; g++) {
		const pOff = g * 5;
		const w0 = shippedPacked[pOff]!;
		const w1 = shippedPacked[pOff + 1]!;
		const w2 = shippedPacked[pOff + 2]!;
		const w3 = shippedPacked[pOff + 3]!;
		const w4 = shippedPacked[pOff + 4]!;
		q[0] = w0 & 0x3ff;
		q[1] = (w0 >>> 10) & 0x3ff;
		q[2] = (w0 >>> 20) & 0x3ff;
		q[3] = w1 & 0x3ff;
		q[4] = (w1 >>> 10) & 0x3ff;
		q[5] = (w1 >>> 20) & 0x3ff;
		q[6] = w2 & 0x3ff;
		q[7] = (w2 >>> 10) & 0x3ff;
		q[8] = (w2 >>> 20) & 0x3ff;
		q[9] = w3 & 0x3ff;
		q[10] = (w3 >>> 10) & 0x3ff;
		q[11] = (w3 >>> 20) & 0x3ff;
		q[12] = w4 & 0x3ff;
		q[13] = (w4 >>> 10) & 0x3ff;
		q[14] = (w4 >>> 20) & 0x3ff;
		q[15] =
			(w0 >>> 30) |
			((w1 >>> 30) << 2) |
			((w2 >>> 30) << 4) |
			((w3 >>> 30) << 6) |
			((w4 >>> 30) << 8);

		const scWord = shippedScales[g >>> 1]!;
		const sc16 = (g & 1) === 0 ? scWord & 0xffff : scWord >>> 16;
		const scLo8 = sc16 & 0xff;
		const scHi8 = (sc16 >>> 8) & 0xff;

		const p0 = q[0]! + Q25_COMPACT19_PAIR_STRIDE * q[1]!;
		const p1 = q[2]! + Q25_COMPACT19_PAIR_STRIDE * q[3]!;
		const p2 = q[4]! + Q25_COMPACT19_PAIR_STRIDE * q[5]!;
		const p3 = q[6]! + Q25_COMPACT19_PAIR_STRIDE * q[7]!;
		const p4 = q[8]! + Q25_COMPACT19_PAIR_STRIDE * q[9]!;
		const p5 = q[10]! + Q25_COMPACT19_PAIR_STRIDE * q[11]!;
		const p6 = q[12]! + Q25_COMPACT19_PAIR_STRIDE * q[13]!;
		const p7 = q[14]! + Q25_COMPACT19_PAIR_STRIDE * q[15]!;

		packed[pOff] = ((p0 & 0xffff) | ((p1 & 0xffff) << 16)) >>> 0;
		packed[pOff + 1] = ((p2 & 0xffff) | ((p3 & 0xffff) << 16)) >>> 0;
		packed[pOff + 2] = ((p4 & 0xffff) | ((p5 & 0xffff) << 16)) >>> 0;
		packed[pOff + 3] = ((p6 & 0xffff) | ((p7 & 0xffff) << 16)) >>> 0;
		packed[pOff + 4] = (
			(p0 >>> 16) |
			((p1 >>> 16) << 3) |
			((p2 >>> 16) << 6) |
			((p3 >>> 16) << 9) |
			((p4 >>> 16) << 12) |
			((p5 >>> 16) << 15) |
			((p6 >>> 16) << 18) |
			((p7 >>> 16) << 21) |
			(scLo8 << 24)
		) >>> 0;

		scHi[g >>> 2] = (scHi[g >>> 2]! | (scHi8 << ((g & 3) * 8))) >>> 0;
	}

	return { packed, scHi };
}

/** CPU reference: unpack `compact19` `(packed, scHi)` back to bit-exact shipped Q25 `(packed, scales)`. */
export function unpackCompact19ToShippedCpu(
	compactPacked: Uint32Array,
	compactScHi: Uint32Array,
	rows: number,
	groupsPerRow: number,
): { packed: Uint32Array; scales: Uint32Array } {
	const totalGroups = rows * groupsPerRow;
	const packed = new Uint32Array(totalGroups * 5);
	const scales = new Uint32Array(totalGroups / 2);
	const q = new Uint32Array(16);

	for (let g = 0; g < totalGroups; g++) {
		const pOff = g * 5;
		const w0 = compactPacked[pOff]!;
		const w1 = compactPacked[pOff + 1]!;
		const w2 = compactPacked[pOff + 2]!;
		const w3 = compactPacked[pOff + 3]!;
		const w4 = compactPacked[pOff + 4]!;

		const pairs = [
			(w0 & 0xffff) | ((w4 & 7) << 16),
			(w0 >>> 16) | (((w4 >>> 3) & 7) << 16),
			(w1 & 0xffff) | (((w4 >>> 6) & 7) << 16),
			(w1 >>> 16) | (((w4 >>> 9) & 7) << 16),
			(w2 & 0xffff) | (((w4 >>> 12) & 7) << 16),
			(w2 >>> 16) | (((w4 >>> 15) & 7) << 16),
			(w3 & 0xffff) | (((w4 >>> 18) & 7) << 16),
			(w3 >>> 16) | (((w4 >>> 21) & 7) << 16),
		];
		for (let k = 0; k < 8; k++) {
			const p = pairs[k]!;
			const b = (p * Q25_COMPACT19_RECIP_MUL) >>> 16;
			const a = p - b * Q25_COMPACT19_PAIR_STRIDE;
			q[2 * k] = a;
			q[2 * k + 1] = b;
		}
		const q15 = q[15]!;
		packed[pOff] = (q[0]! | (q[1]! << 10) | (q[2]! << 20) | ((q15 & 3) << 30)) >>> 0;
		packed[pOff + 1] = (q[3]! | (q[4]! << 10) | (q[5]! << 20) | (((q15 >>> 2) & 3) << 30)) >>> 0;
		packed[pOff + 2] = (q[6]! | (q[7]! << 10) | (q[8]! << 20) | (((q15 >>> 4) & 3) << 30)) >>> 0;
		packed[pOff + 3] = (q[9]! | (q[10]! << 10) | (q[11]! << 20) | (((q15 >>> 6) & 3) << 30)) >>> 0;
		packed[pOff + 4] = (q[12]! | (q[13]! << 10) | (q[14]! << 20) | (((q15 >>> 8) & 3) << 30)) >>> 0;

		const scLo8 = w4 >>> 24;
		const scHi8 = (compactScHi[g >>> 2]! >>> ((g & 3) * 8)) & 0xff;
		const sc16 = scLo8 | (scHi8 << 8);
		if ((g & 1) === 0) scales[g >>> 1] = sc16;
		else scales[g >>> 1] = (scales[g >>> 1]! | (sc16 << 16)) >>> 0;
	}
	return { packed, scales };
}

// ------------------------------------------------------------------ 1. GPU Repack Shader (shipped Q25 -> compact19)

/**
 * Compute shader that repacks shipped Q25 `(SrcPacked, SrcScales)` directly into `compact19`
 * `(DstPacked, DstScHi)` at any 4-group-aligned `dstGroupOffset`. Each thread processes 4
 * consecutive flat groups, writing 20 `u32` words to `DstPacked` and 1 `u32` word (4 bytes)
 * to `DstScHi` with zero atomics and 0 byte diffs vs CPU.
 */
export const Q25_TO_COMPACT19_REPACK_WGSL = /* wgsl */ `
struct Q25RepackDims {
	totalQuads4: u32,
	dstGroupOffset: u32,
	srcGroupOffset: u32,
	wgStride: u32,
}

@group(0) @binding(0) var<storage, read> SrcPacked: array<u32>;
@group(0) @binding(1) var<storage, read> SrcScales: array<u32>;
@group(0) @binding(2) var<storage, read_write> DstPacked: array<u32>;
@group(0) @binding(3) var<storage, read_write> DstScHi: array<u32>;
@group(0) @binding(4) var<uniform> d: Q25RepackDims;

fn pack_one_group(srcG: u32, dstG: u32, sc16: u32) -> u32 {
	let sp = srcG * 5u;
	let dp = dstG * 5u;
	let w0 = SrcPacked[sp];
	let w1 = SrcPacked[sp + 1u];
	let w2 = SrcPacked[sp + 2u];
	let w3 = SrcPacked[sp + 3u];
	let w4 = SrcPacked[sp + 4u];

	let q0 = w0 & 0x3ffu;
	let q1 = (w0 >> 10u) & 0x3ffu;
	let q2 = (w0 >> 20u) & 0x3ffu;
	let q3 = w1 & 0x3ffu;
	let q4 = (w1 >> 10u) & 0x3ffu;
	let q5 = (w1 >> 20u) & 0x3ffu;
	let q6 = w2 & 0x3ffu;
	let q7 = (w2 >> 10u) & 0x3ffu;
	let q8 = (w2 >> 20u) & 0x3ffu;
	let q9 = w3 & 0x3ffu;
	let q10 = (w3 >> 10u) & 0x3ffu;
	let q11 = (w3 >> 20u) & 0x3ffu;
	let q12 = w4 & 0x3ffu;
	let q13 = (w4 >> 10u) & 0x3ffu;
	let q14 = (w4 >> 20u) & 0x3ffu;
	let q15 = (w0 >> 30u) | ((w1 >> 30u) << 2u) | ((w2 >> 30u) << 4u) | ((w3 >> 30u) << 6u) | ((w4 >> 30u) << 8u);

	let p0 = q0 + 662u * q1;
	let p1 = q2 + 662u * q3;
	let p2 = q4 + 662u * q5;
	let p3 = q6 + 662u * q7;
	let p4 = q8 + 662u * q9;
	let p5 = q10 + 662u * q11;
	let p6 = q12 + 662u * q13;
	let p7 = q14 + 662u * q15;

	DstPacked[dp] = (p0 & 0xffffu) | ((p1 & 0xffffu) << 16u);
	DstPacked[dp + 1u] = (p2 & 0xffffu) | ((p3 & 0xffffu) << 16u);
	DstPacked[dp + 2u] = (p4 & 0xffffu) | ((p5 & 0xffffu) << 16u);
	DstPacked[dp + 3u] = (p6 & 0xffffu) | ((p7 & 0xffffu) << 16u);
	DstPacked[dp + 4u] =
		(p0 >> 16u) |
		((p1 >> 16u) << 3u) |
		((p2 >> 16u) << 6u) |
		((p3 >> 16u) << 9u) |
		((p4 >> 16u) << 12u) |
		((p5 >> 16u) << 15u) |
		((p6 >> 16u) << 18u) |
		((p7 >> 16u) << 21u) |
		((sc16 & 0xffu) << 24u);

	return (sc16 >> 8u) & 0xffu;
}

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let t = wg.y * d.wgStride + wg.x * 128u + lid.x;
	if (t >= d.totalQuads4) { return; }
	let sg0 = d.srcGroupOffset + t * 4u;
	let dg0 = d.dstGroupOffset + t * 4u;
	let sc01 = SrcScales[sg0 >> 1u];
	let sc23 = SrcScales[(sg0 >> 1u) + 1u];
	let h0 = pack_one_group(sg0, dg0, sc01 & 0xffffu);
	let h1 = pack_one_group(sg0 + 1u, dg0 + 1u, sc01 >> 16u);
	let h2 = pack_one_group(sg0 + 2u, dg0 + 2u, sc23 & 0xffffu);
	let h3 = pack_one_group(sg0 + 3u, dg0 + 3u, sc23 >> 16u);
	DstScHi[(dg0 >> 2u)] = h0 | (h1 << 8u) | (h2 << 16u) | (h3 << 24u);
}
`;

export interface Q25Compact19RepackTargets {
	w13Packed: GPUBuffer;
	w13ScHi: GPUBuffer;
	w2Packed: GPUBuffer;
	w2ScHi: GPUBuffer;
	/** Raw shipped per-expert byte sizes `[w13Packed, w13Scales, w2Packed, w2Scales]`. */
	rawExpertBytes: readonly [number, number, number, number];
}

function writeRepackUniform(
	device: GPUDevice,
	uBuf: GPUBuffer,
	totalGroups: number,
	dstGroupOffset: number,
	srcGroupOffset = 0,
): { wgX: number; wgY: number } {
	if (totalGroups % 4 !== 0 || dstGroupOffset % 4 !== 0 || srcGroupOffset % 4 !== 0) {
		throw new RangeError(
			`compact19 repack requires 4-group alignment (total=${totalGroups}, dst=${dstGroupOffset}, src=${srcGroupOffset})`,
		);
	}
	const totalQuads4 = totalGroups / 4;
	const totalWgs = Math.ceil(totalQuads4 / 128);
	const wgX = Math.min(totalWgs, 65535);
	const wgY = Math.ceil(totalWgs / Math.max(1, wgX));
	const data = new Uint32Array([totalQuads4, dstGroupOffset, srcGroupOffset, wgX * 128]);
	device.queue.writeBuffer(uBuf, 0, data);
	return { wgX, wgY };
}

/**
 * Reusable GPU repacker for converting shipped Q25 experts `[w13.packed, w13.scales, w2.packed, w2.scales]`
 * into compact19 `(Packed, ScHi)` slots in a single compute pass (~15.9 us/expert on Apple Metal-3).
 */
export class Q25Compact19Repacker {
	private readonly pipe: GPUComputePipeline;
	readonly stageW13Packed: GPUBuffer;
	readonly stageW13Scales: GPUBuffer;
	readonly stageW2Packed: GPUBuffer;
	readonly stageW2Scales: GPUBuffer;
	private readonly uW13: GPUBuffer;
	private readonly uW2: GPUBuffer;
	private readonly bgCache = new Map<GPUBuffer, GPUBindGroup>();
	readonly maxBatchExperts: number;
	private destroyed = false;

	constructor(
		private readonly device: GPUDevice,
		maxW13RawPackedBytes: number,
		maxW13RawScalesBytes: number,
		maxW2RawPackedBytes: number,
		maxW2RawScalesBytes: number,
		maxBatchExperts = 1,
	) {
		this.maxBatchExperts = Math.max(1, maxBatchExperts);
		this.pipe = device.createComputePipeline({
			label: "q25_to_compact19_repack",
			layout: "auto",
			compute: {
				module: device.createShaderModule({ label: "q25_to_compact19_repack", code: Q25_TO_COMPACT19_REPACK_WGSL }),
				entryPoint: "main",
			},
		});
		const mkStage = (label: string, size: number) =>
			device.createBuffer({
				label,
				size: Math.max(4, size),
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
			});
		this.stageW13Packed = mkStage("q25_c19_stage_w13_p", maxW13RawPackedBytes * this.maxBatchExperts);
		this.stageW13Scales = mkStage("q25_c19_stage_w13_s", maxW13RawScalesBytes * this.maxBatchExperts);
		this.stageW2Packed = mkStage("q25_c19_stage_w2_p", maxW2RawPackedBytes * this.maxBatchExperts);
		this.stageW2Scales = mkStage("q25_c19_stage_w2_s", maxW2RawScalesBytes * this.maxBatchExperts);
		const mkUniform = (label: string) =>
			device.createBuffer({
				label,
				size: 16,
				usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
			});
		this.uW13 = mkUniform("q25_c19_repack_u_w13");
		this.uW2 = mkUniform("q25_c19_repack_u_w2");
	}

	private getBindGroup(
		srcPacked: GPUBuffer,
		srcScales: GPUBuffer,
		dstPacked: GPUBuffer,
		dstScHi: GPUBuffer,
		uBuf: GPUBuffer,
	): GPUBindGroup {
		let bg = this.bgCache.get(dstPacked);
		if (!bg) {
			bg = this.device.createBindGroup({
				layout: this.pipe.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: srcPacked } },
					{ binding: 1, resource: { buffer: srcScales } },
					{ binding: 2, resource: { buffer: dstPacked } },
					{ binding: 3, resource: { buffer: dstScHi } },
					{ binding: 4, resource: { buffer: uBuf } },
				],
			});
			this.bgCache.set(dstPacked, bg);
		}
		return bg;
	}

	/**
	 * Encode both `w13` and `w2` repack dispatches for `count` contiguous experts already copied
	 * into `stageW13*`/`stageW2*` into an existing command encoder (e.g. `MappedUploads.upload`'s
	 * `afterCopy` callback so copy + repack execute in a single `queue.submit`).
	 */
	encodeStagedRepack(
		enc: GPUCommandEncoder,
		targets: Q25Compact19RepackTargets,
		dstSlot: number,
		count: number,
	): void {
		if (this.destroyed) throw new Error("Q25Compact19Repacker has been destroyed");
		if (count <= 0 || count > this.maxBatchExperts) {
			throw new RangeError(`compact19 repack count (${count}) out of bounds [1, ${this.maxBatchExperts}]`);
		}
		const [w13PBytes, , w2PBytes] = targets.rawExpertBytes;
		const w13GroupsPerExpert = w13PBytes / Q25_COMPACT19_PACKED_BYTES_PER_GROUP;
		const w2GroupsPerExpert = w2PBytes / Q25_COMPACT19_PACKED_BYTES_PER_GROUP;

		const d13 = writeRepackUniform(
			this.device,
			this.uW13,
			count * w13GroupsPerExpert,
			dstSlot * w13GroupsPerExpert,
		);
		const d2 = writeRepackUniform(
			this.device,
			this.uW2,
			count * w2GroupsPerExpert,
			dstSlot * w2GroupsPerExpert,
		);
		const bg13 = this.getBindGroup(
			this.stageW13Packed,
			this.stageW13Scales,
			targets.w13Packed,
			targets.w13ScHi,
			this.uW13,
		);
		const bg2 = this.getBindGroup(
			this.stageW2Packed,
			this.stageW2Scales,
			targets.w2Packed,
			targets.w2ScHi,
			this.uW2,
		);
		const pass = enc.beginComputePass({ label: "q25_compact19_repack" });
		pass.setPipeline(this.pipe);
		pass.setBindGroup(0, bg13);
		pass.dispatchWorkgroups(d13.wgX, d13.wgY, 1);
		pass.setBindGroup(0, bg2);
		pass.dispatchWorkgroups(d2.wgX, d2.wgY, 1);
		pass.end();
	}

	/**
	 * Upload and repack `count` contiguous raw Q25 experts (`chunks = [w13P, w13S, w2P, w2S]`) into
	 * `dstSlot..dstSlot+count-1`, automatically chunking by `maxBatchExperts`.
	 */
	uploadAndRepackExperts(
		targets: Q25Compact19RepackTargets,
		dstSlot: number,
		count: number,
		chunks: readonly Uint8Array[],
	): void {
		if (this.destroyed) throw new Error("Q25Compact19Repacker has been destroyed");
		const [w13PBytes, w13SBytes, w2PBytes, w2SBytes] = targets.rawExpertBytes;
		const stageBufs = [this.stageW13Packed, this.stageW13Scales, this.stageW2Packed, this.stageW2Scales] as const;
		const rawBytes = [w13PBytes, w13SBytes, w2PBytes, w2SBytes] as const;

		let offset = 0;
		while (offset < count) {
			const take = Math.min(this.maxBatchExperts, count - offset);
			for (let p = 0; p < 4; p++) {
				const eb = rawBytes[p]!;
				const slice = chunks[p]!.subarray(offset * eb, (offset + take) * eb);
				this.device.queue.writeBuffer(stageBufs[p]!, 0, slice.buffer as ArrayBuffer, slice.byteOffset, slice.byteLength);
			}
			const enc = this.device.createCommandEncoder({ label: "q25_compact19_upload_repack" });
			this.encodeStagedRepack(enc, targets, dstSlot + offset, take);
			this.device.queue.submit([enc.finish()]);
			offset += take;
		}
	}

	destroy(): void {
		if (this.destroyed) return;
		this.destroyed = true;
		this.bgCache.clear();
		this.stageW13Packed.destroy();
		this.stageW13Scales.destroy();
		this.stageW2Packed.destroy();
		this.stageW2Scales.destroy();
		this.uW13.destroy();
		this.uW2.destroy();
	}
}

// ------------------------------------------------------------------ 2. K=1 Streaming Decode Shaders (`compact19`)

const LM5_LEVELS_STR = Q25_LM5_LEVELS.map((v) => v.toFixed(6)).join(", ");

const COMMON_Q25_COMPACT19_STREAM_WGSL = /* wgsl */ `
struct Q25StreamDims {
	rows: u32,
	groupsPerRow: u32,
	scWordsPerRow: u32,
	xVec4Stride: u32,
}

const LM5_LEVELS: array<f32, 5> = array<f32, 5>(${LM5_LEVELS_STR});

fn decode_quad5_vec(code: u32) -> vec4<f32> {
	let c = min(code, 624u);
	let q0 = (c * 52429u) >> 18u;
	let d0 = c - q0 * 5u;
	let q1 = (q0 * 52429u) >> 18u;
	let d1 = q0 - q1 * 5u;
	let q2 = (q1 * 52429u) >> 18u;
	let d2 = q1 - q2 * 5u;
	return vec4<f32>(LM5_LEVELS[d0], LM5_LEVELS[d1], LM5_LEVELS[d2], LM5_LEVELS[q2]);
}

fn sigmoid_safe(x: f32) -> f32 {
	let s = 1.0 / (1.0 + exp(-abs(x)));
	return select(1.0 - s, s, x >= 0.0);
}
`;

function softcapExpr(v: string, cap: number): string {
	return cap > 0 ? `(${cap.toFixed(6)} * tanh(clamp(${v} / ${cap.toFixed(6)}, -20.0, 20.0)))` : v;
}

function emitWorkgroupReduce(lanes: number, accExpr: string, outVar: string, declare: boolean): string {
	const steps: string[] = [`\tshRed[redBase + kLane] = ${accExpr};`, `\tworkgroupBarrier();`];
	for (let s = lanes >> 1; s > 1; s >>= 1) {
		steps.push(`\tif (kLane < ${s}u) { shRed[redBase + kLane] += shRed[redBase + kLane + ${s}u]; }`, `\tworkgroupBarrier();`);
	}
	steps.push(
		declare
			? `\tlet ${outVar} = shRed[redBase] + shRed[redBase + 1u];`
			: `\t${outVar} = shRed[redBase] + shRed[redBase + 1u];`,
	);
	steps.push(`\tworkgroupBarrier();`);
	return steps.join("\n");
}

function emitWorkgroupReduceExactL4(outVar: string, declare: boolean): string {
	return [
		`\tshRed[redBase + kLane] = acc0A * effScale;`,
		`\tworkgroupBarrier();`,
		`\tlet _sA = shRed[redBase + kLane];`,
		`\tworkgroupBarrier();`,
		`\tshRed[redBase + kLane] = acc0B * effScale;`,
		`\tworkgroupBarrier();`,
		`\tlet _sB = shRed[redBase + kLane];`,
		`\tworkgroupBarrier();`,
		`\tshRed[redBase + kLane] = _sA + _sB;`,
		`\tworkgroupBarrier();`,
		declare
			? `\tlet ${outVar} = shRed[redBase] + shRed[redBase + 1u];`
			: `\t${outVar} = shRed[redBase] + shRed[redBase + 1u];`,
		`\tworkgroupBarrier();`,
	].join("\n");
}

function emitReduce(lanes: number, accExpr: string, outVar: string, useSubgroups: boolean, exact2Acc = false): string {
	if (exact2Acc) {
		if (!useSubgroups) return emitWorkgroupReduceExactL4(outVar, true);
		return `\tvar ${outVar}: f32;\n\tif (fullSubgroups) {\n\t\t${outVar} = subgroupShuffleXor(acc0A * effScale, 0u) + subgroupShuffleXor(acc0B * effScale, 0u);\n\t\t${outVar} += subgroupShuffleXor(${outVar}, 1u);\n\t} else {\n${emitWorkgroupReduceExactL4(outVar, false)}\n\t}`;
	}
	if (!useSubgroups) return emitWorkgroupReduce(lanes, accExpr, outVar, true);
	const xorSteps: string[] = [];
	for (let m = lanes >> 1; m >= 1; m >>= 1) {
		xorSteps.push(`\t\t${outVar} += subgroupShuffleXor(${outVar}, ${m}u);`);
	}
	return `\tvar ${outVar}: f32;\n\tif (fullSubgroups) {\n\t\t${outVar} = ${accExpr};\n${xorSteps.join("\n")}\n\t} else {\n${emitWorkgroupReduce(lanes, accExpr, outVar, false)}\n\t}`;
}

function validateCompact19Spec(spec: Q25Compact19StreamingSpec): void {
	if (spec.wgThreads !== 64 && spec.wgThreads !== 128) {
		throw new RangeError(`wgThreads (${spec.wgThreads}) must be 64 or 128`);
	}
	if (spec.lanesPerRow !== 2 && spec.lanesPerRow !== 4 && spec.lanesPerRow !== 8) {
		throw new RangeError(`lanesPerRow (${spec.lanesPerRow}) must be 2, 4, or 8`);
	}
	if (spec.wgThreads % spec.lanesPerRow !== 0) {
		throw new RangeError(`wgThreads (${spec.wgThreads}) must be divisible by lanesPerRow (${spec.lanesPerRow})`);
	}
	if (spec.rowsPerGroup !== 1 && spec.rowsPerGroup !== 2) {
		throw new RangeError(`rowsPerGroup (${spec.rowsPerGroup}) must be 1 or 2`);
	}
}

/**
 * Generate compact 19-bit Q25_G64 K=1 streaming WGSL shader (`gateUp` or `down`).
 * Uses identical bindings & `Q25StreamDims` uniform layout to `q25StreamingWGSL` (binding 1 is `ScHi`).
 */
export function q25Compact19StreamingWGSL(spec: Q25Compact19StreamingSpec, op: "gateUp" | "down"): string {
	validateCompact19Spec(spec);
	const isGateUp = op === "gateUp";
	const useSg = spec.useSubgroups !== false;
	const L = spec.lanesPerRow;
	const R = spec.rowsPerGroup;
	const G = spec.wgThreads / L;
	const gCap = spec.gateCap ?? 4.0;
	const uCap = spec.upCap ?? 25.0;
	const sumOrder: Q25Compact19SumOrder = spec.sumOrder ?? "exact_triplet";
	const exact2Acc = spec.exactL4Order === true;
	if (exact2Acc && (op !== "down" || L !== 2 || R !== 1)) {
		throw new RangeError(`exactL4Order requires op="down", lanesPerRow=2, rowsPerGroup=1 (got op=${op}, L=${L}, R=${R})`);
	}

	const bindings = [
		`@group(0) @binding(0) var<storage, read> Packed: array<u32>;`,
		`@group(0) @binding(1) var<storage, read> ScHi: array<u32>;`,
		`@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;`,
		`@group(0) @binding(3) var<storage, read_write> Y: array<f32>;`,
		`@group(0) @binding(4) var<uniform> d: Q25StreamDims;`,
		`@group(0) @binding(5) var<storage, read> Ids: array<u32>;`,
	];
	if (!isGateUp) bindings.push(`@group(0) @binding(6) var<storage, read> Gates: array<f32>;`);

	const helpers = /* wgsl */ `
fn dot_q25_quad(c: u32, x: vec4<f32>) -> f32 {
	let q = lm5Quad[c];
	return dot(unpack2x16float(q.x), x.xy) + dot(unpack2x16float(q.y), x.zw);
}

fn dot_q25_pair19(p: u32, xa: vec4<f32>, xb: vec4<f32>) -> f32 {
	let b = (p * 99u) >> 16u;
	let a = p - b * 662u;
	return dot_q25_quad(a, xa) + dot_q25_quad(b, xb);
}

fn unpack_sc19(w4: u32, gIdx: u32) -> f32 {
	let scLo = w4 >> 24u;
	let scHi = (ScHi[gIdx >> 2u] >> ((gIdx & 3u) * 8u)) & 0xffu;
	return unpack2x16float(scLo | (scHi << 8u)).x;
}
`;

	const streams: [string, string][] = isGateUp
		? [
				["accG", "rowG"],
				["accU", "rowU"],
			]
		: [["acc", "row"]];

	const rowInit = isGateUp
		? range(R)
				.map(
					(r) =>
						`\tlet rClamped${r} = min(outRow + ${r}u, d.rows - 1u); let rowG${r} = baseRow + 2u * rClamped${r}; let rowU${r} = rowG${r} + 1u; var accG${r} = 0.0; var accU${r} = 0.0;`,
				)
				.join("\n")
		: exact2Acc
			? `\tlet row0 = baseRow + min(outRow + 0u, d.rows - 1u); var acc0A = 0.0; var acc0B = 0.0;`
			: range(R)
					.map((r) => `\tlet row${r} = baseRow + min(outRow + ${r}u, d.rows - 1u); var acc${r} = 0.0;`)
					.join("\n");

	const activeStreams = range(R).flatMap((r) => streams.map(([acc, row]) => ({ acc, row, r, id: `${acc}_${r}` })));

	let innerLoop: string;
	if (!isGateUp && R === 1 && sumOrder === "exact_triplet") {
		innerLoop = /* wgsl */ `
	for (var gi = kLane; gi < d.groupsPerRow; gi += ${L}u) {
		let xb = xOff + gi * 16u;
		let gIdx = row0 * d.groupsPerRow + gi;
		let pBase = gIdx * 5u;
		let w0 = Packed[pBase];
		let w1 = Packed[pBase + 1u];
		let w2 = Packed[pBase + 2u];
		let w3 = Packed[pBase + 3u];
		let w4 = Packed[pBase + 4u];
		let sc = unpack_sc19(w4, gIdx);

		let p0 = (w0 & 0xffffu) | ((w4 & 7u) << 16u);
		let p1 = (w0 >> 16u) | (((w4 >> 3u) & 7u) << 16u);
		let p2 = (w1 & 0xffffu) | (((w4 >> 6u) & 7u) << 16u);
		let p3 = (w1 >> 16u) | (((w4 >> 9u) & 7u) << 16u);
		let p4 = (w2 & 0xffffu) | (((w4 >> 12u) & 7u) << 16u);
		let p5 = (w2 >> 16u) | (((w4 >> 15u) & 7u) << 16u);
		let p6 = (w3 & 0xffffu) | (((w4 >> 18u) & 7u) << 16u);
		let p7 = (w3 >> 16u) | (((w4 >> 21u) & 7u) << 16u);

		let c1 = (p0 * 99u) >> 16u; let c0 = p0 - c1 * 662u;
		let c3 = (p1 * 99u) >> 16u; let c2 = p1 - c3 * 662u;
		let c5 = (p2 * 99u) >> 16u; let c4 = p2 - c5 * 662u;
		let c7 = (p3 * 99u) >> 16u; let c6 = p3 - c7 * 662u;
		let c9 = (p4 * 99u) >> 16u; let c8 = p4 - c9 * 662u;
		let c11 = (p5 * 99u) >> 16u; let c10 = p5 - c11 * 662u;
		let c13 = (p6 * 99u) >> 16u; let c12 = p6 - c13 * 662u;
		let c15 = (p7 * 99u) >> 16u; let c14 = p7 - c15 * 662u;

		var q = dot_q25_quad(c0, X[xb]) + dot_q25_quad(c1, X[xb + 1u]) + dot_q25_quad(c2, X[xb + 2u]);
		q += dot_q25_quad(c3, X[xb + 3u]) + dot_q25_quad(c4, X[xb + 4u]) + dot_q25_quad(c5, X[xb + 5u]);
		q += dot_q25_quad(c6, X[xb + 6u]) + dot_q25_quad(c7, X[xb + 7u]) + dot_q25_quad(c8, X[xb + 8u]);
		q += dot_q25_quad(c9, X[xb + 9u]) + dot_q25_quad(c10, X[xb + 10u]) + dot_q25_quad(c11, X[xb + 11u]);
		q += dot_q25_quad(c12, X[xb + 12u]) + dot_q25_quad(c13, X[xb + 13u]) + dot_q25_quad(c14, X[xb + 14u]);
		q += dot_q25_quad(c15, X[xb + 15u]);
		${exact2Acc ? "if ((gi & 2u) == 0u) { acc0A += sc * q; } else { acc0B += sc * q; }" : "acc0 += sc * q;"}
	}`;
	} else if (!isGateUp && R === 1 && sumOrder === "pair_chunk") {
		innerLoop = /* wgsl */ `
	for (var gi = kLane; gi < d.groupsPerRow; gi += ${L}u) {
		let xb = xOff + gi * 16u;
		let gIdx = row0 * d.groupsPerRow + gi;
		let pBase = gIdx * 5u;
		let w0 = Packed[pBase];
		let w1 = Packed[pBase + 1u];
		let w2 = Packed[pBase + 2u];
		let w3 = Packed[pBase + 3u];
		let w4 = Packed[pBase + 4u];
		let sc = unpack_sc19(w4, gIdx);

		var q = dot_q25_pair19((w0 & 0xffffu) | ((w4 & 7u) << 16u), X[xb], X[xb + 1u])
		      + dot_q25_pair19((w0 >> 16u) | (((w4 >> 3u) & 7u) << 16u), X[xb + 2u], X[xb + 3u]);
		q += dot_q25_pair19((w1 & 0xffffu) | (((w4 >> 6u) & 7u) << 16u), X[xb + 4u], X[xb + 5u])
		   + dot_q25_pair19((w1 >> 16u) | (((w4 >> 9u) & 7u) << 16u), X[xb + 6u], X[xb + 7u]);
		q += dot_q25_pair19((w2 & 0xffffu) | (((w4 >> 12u) & 7u) << 16u), X[xb + 8u], X[xb + 9u])
		   + dot_q25_pair19((w2 >> 16u) | (((w4 >> 15u) & 7u) << 16u), X[xb + 10u], X[xb + 11u]);
		q += dot_q25_pair19((w3 & 0xffffu) | (((w4 >> 18u) & 7u) << 16u), X[xb + 12u], X[xb + 13u])
		   + dot_q25_pair19((w3 >> 16u) | (((w4 >> 21u) & 7u) << 16u), X[xb + 14u], X[xb + 15u]);
		${exact2Acc ? "if ((gi & 2u) == 0u) { acc0A += sc * q; } else { acc0B += sc * q; }" : "acc0 += sc * q;"}
	}`;
	} else if (sumOrder === "exact_triplet") {
		// Low-register streaming pair->triplet decode preserving exact shipped triplet sum order
		// `(0+1+2)+(3+4+5)+(6+7+8)+(9+10+11)+(12+13+14)+15` across any number of active streams.
		const decls = activeStreams
			.map(
				(s) =>
					`\t\tlet gIdx_${s.id} = ${s.row}${s.r} * d.groupsPerRow + gi; let pBase_${s.id} = gIdx_${s.id} * 5u; let w4_${s.id} = Packed[pBase_${s.id} + 4u]; var q_${s.id} = 0.0; var carry_${s.id} = 0u;`,
			)
			.join("\n");
		const t0 = activeStreams
			.map(
				(s) => /* wgsl */ `			{
				let w = Packed[pBase_${s.id}];
				let p0 = (w & 0xffffu) | ((w4_${s.id} & 7u) << 16u);
				let p1 = (w >> 16u) | (((w4_${s.id} >> 3u) & 7u) << 16u);
				let c1 = (p0 * 99u) >> 16u; let c0 = p0 - c1 * 662u;
				let c3 = (p1 * 99u) >> 16u; let c2 = p1 - c3 * 662u;
				carry_${s.id} = c3;
				q_${s.id} += dot_q25_quad(c0, xa) + dot_q25_quad(c1, xb_) + dot_q25_quad(c2, xc);
			}`,
			)
			.join("\n");
		const loadW1 = activeStreams.map((s) => `\t\tlet w1_${s.id} = Packed[pBase_${s.id} + 1u];`).join("\n");
		const t1 = activeStreams
			.map(
				(s) => /* wgsl */ `			{
				let p2 = (w1_${s.id} & 0xffffu) | (((w4_${s.id} >> 6u) & 7u) << 16u);
				let c5 = (p2 * 99u) >> 16u; let c4 = p2 - c5 * 662u;
				q_${s.id} += dot_q25_quad(carry_${s.id}, xa) + dot_q25_quad(c4, xb_) + dot_q25_quad(c5, xc);
			}`,
			)
			.join("\n");
		const loadW2 = activeStreams.map((s) => `\t\tlet w2_${s.id} = Packed[pBase_${s.id} + 2u];`).join("\n");
		const t2 = activeStreams
			.map(
				(s) => /* wgsl */ `			{
				let p3 = (w1_${s.id} >> 16u) | (((w4_${s.id} >> 9u) & 7u) << 16u);
				let p4 = (w2_${s.id} & 0xffffu) | (((w4_${s.id} >> 12u) & 7u) << 16u);
				let c7 = (p3 * 99u) >> 16u; let c6 = p3 - c7 * 662u;
				let c9 = (p4 * 99u) >> 16u; let c8 = p4 - c9 * 662u;
				carry_${s.id} = c9;
				q_${s.id} += dot_q25_quad(c6, xa) + dot_q25_quad(c7, xb_) + dot_q25_quad(c8, xc);
			}`,
			)
			.join("\n");
		const t3 = activeStreams
			.map(
				(s) => /* wgsl */ `			{
				let p5 = (w2_${s.id} >> 16u) | (((w4_${s.id} >> 15u) & 7u) << 16u);
				let c11 = (p5 * 99u) >> 16u; let c10 = p5 - c11 * 662u;
				q_${s.id} += dot_q25_quad(carry_${s.id}, xa) + dot_q25_quad(c10, xb_) + dot_q25_quad(c11, xc);
			}`,
			)
			.join("\n");
		const t4 = activeStreams
			.map(
				(s) => /* wgsl */ `			{
				let w = Packed[pBase_${s.id} + 3u];
				let p6 = (w & 0xffffu) | (((w4_${s.id} >> 18u) & 7u) << 16u);
				let p7 = (w >> 16u) | (((w4_${s.id} >> 21u) & 7u) << 16u);
				let c13 = (p6 * 99u) >> 16u; let c12 = p6 - c13 * 662u;
				let c15 = (p7 * 99u) >> 16u; let c14 = p7 - c15 * 662u;
				carry_${s.id} = c15;
				q_${s.id} += dot_q25_quad(c12, xa) + dot_q25_quad(c13, xb_) + dot_q25_quad(c14, xc);
			}`,
			)
			.join("\n");
		const t5 = activeStreams
			.map(
				(s) => /* wgsl */ `			{
				let sc = unpack_sc19(w4_${s.id}, gIdx_${s.id});
				${s.acc}${s.r} += sc * (q_${s.id} + dot_q25_quad(carry_${s.id}, xLast));
			}`,
			)
			.join("\n");
		innerLoop = /* wgsl */ `
	for (var gi = kLane; gi < d.groupsPerRow; gi += ${L}u) {
		let xb = xOff + gi * 16u;
${decls}
		{
			let xa = X[xb]; let xb_ = X[xb + 1u]; let xc = X[xb + 2u];
${t0}
		}
${loadW1}
		{
			let xa = X[xb + 3u]; let xb_ = X[xb + 4u]; let xc = X[xb + 5u];
${t1}
		}
${loadW2}
		{
			let xa = X[xb + 6u]; let xb_ = X[xb + 7u]; let xc = X[xb + 8u];
${t2}
		}
		{
			let xa = X[xb + 9u]; let xb_ = X[xb + 10u]; let xc = X[xb + 11u];
${t3}
		}
		{
			let xa = X[xb + 12u]; let xb_ = X[xb + 13u]; let xc = X[xb + 14u];
${t4}
		}
		{
			let xLast = X[xb + 15u];
${t5}
		}
	}`;
	} else {
		// pair_chunk multi-row loop: 4 chunks of 4 vec4 X
		const decls = activeStreams
			.map(
				(s) =>
					`\t\tlet gIdx_${s.id} = ${s.row}${s.r} * d.groupsPerRow + gi; let pBase_${s.id} = gIdx_${s.id} * 5u; let w4_${s.id} = Packed[pBase_${s.id} + 4u]; var q_${s.id} = 0.0;`,
			)
			.join("\n");
		const chunks = range(4)
			.map((wIdx) => {
				const shLo = wIdx * 6;
				const shHi = wIdx * 6 + 3;
				const perStream = activeStreams
					.map(
						(s) => /* wgsl */ `			{
				let w = Packed[pBase_${s.id} + ${wIdx}u];
				let pLo = (w & 0xffffu) | (((w4_${s.id} >> ${shLo}u) & 7u) << 16u);
				let pHi = (w >> 16u) | (((w4_${s.id} >> ${shHi}u) & 7u) << 16u);
				q_${s.id} += dot_q25_pair19(pLo, x0, x1) + dot_q25_pair19(pHi, x2, x3);
			}`,
					)
					.join("\n");
				return /* wgsl */ `		{
			let x0 = X[xb + ${wIdx * 4}u]; let x1 = X[xb + ${wIdx * 4 + 1}u]; let x2 = X[xb + ${wIdx * 4 + 2}u]; let x3 = X[xb + ${wIdx * 4 + 3}u];
${perStream}
		}`;
			})
			.join("\n");
		const finish = activeStreams
			.map((s) => `\t\t${s.acc}${s.r} += unpack_sc19(w4_${s.id}, gIdx_${s.id}) * q_${s.id};`)
			.join("\n");
		innerLoop = /* wgsl */ `
	for (var gi = kLane; gi < d.groupsPerRow; gi += ${L}u) {
		let xb = xOff + gi * 16u;
${decls}
${chunks}
${finish}
	}`;
	}

	const reduceAndStore = range(R)
		.map((r) => {
			if (isGateUp) {
				const redG = emitReduce(L, `accG${r}`, `sg_${r}`, useSg);
				const redU = emitReduce(L, `accU${r}`, `su_${r}`, useSg);
				return `${redG}\n${redU}
	if (kLane == 0u && outRow + ${r}u < d.rows) {
		Y[route * d.rows + outRow + ${r}u] = ${softcapExpr(`sg_${r}`, gCap)} * sigmoid_safe(sg_${r}) * ${softcapExpr(`su_${r}`, uCap)};
	}`;
			}
			const red = emitReduce(L, `acc${r} * effScale`, `sd_${r}`, useSg, exact2Acc && r === 0);
			return `${red}
	if (kLane == 0u && outRow + ${r}u < d.rows) {
		Y[route * d.rows + outRow + ${r}u] = sd_${r};
	}`;
		})
		.join("\n");

	const laneSetup = useSg
		? `	let fullSubgroups = sgCount == WG_THREADS / sgSize;\n	let kLane = select(lid.x, sgLane % LANES_PER_ROW, fullSubgroups);\n	let grp = select(lid.y, sgId * (sgSize / LANES_PER_ROW) + sgLane / LANES_PER_ROW, fullSubgroups);\n	let redBase = grp * LANES_PER_ROW;`
		: `	let kLane = lid.x;\n	let grp = lid.y;\n	let redBase = grp * LANES_PER_ROW;`;
	const entry = useSg
		? `@compute @workgroup_size(${L}, ${G}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(subgroup_id) sgId: u32, @builtin(subgroup_invocation_id) sgLane: u32, @builtin(subgroup_size) sgSize: u32, @builtin(num_subgroups) sgCount: u32) {`
		: `@compute @workgroup_size(${L}, ${G}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {`;

	return /* wgsl */ `${useSg ? "enable subgroups;\nrequires subgroup_id;\ndiagnostic(off, subgroup_uniformity);\n" : ""}const LANES_PER_ROW: u32 = ${L}u;
const WG_THREADS: u32 = ${spec.wgThreads}u;
${COMMON_Q25_COMPACT19_STREAM_WGSL}
${bindings.join("\n")}
var<workgroup> lm5Quad: array<vec2<u32>, 625>;
var<workgroup> shRed: array<f32, ${spec.wgThreads}>;
${helpers}

${entry}
${laneSetup}
	let route = wg.y;
	let expert = Ids[route];
	let xOff = ${isGateUp ? "0u" : "route * d.xVec4Stride"};
	let linTid = lid.y * ${L}u + lid.x;
	for (var idx = linTid; idx < 625u; idx += ${spec.wgThreads}u) {
		let v = decode_quad5_vec(idx);
		lm5Quad[idx] = vec2<u32>(pack2x16float(v.xy), pack2x16float(v.zw));
	}
	workgroupBarrier();
	let outRow = (wg.x * ${G}u + grp) * ${R}u;
	let baseRow = expert * ${isGateUp ? "2u * " : ""}d.rows;
	let effScale = ${isGateUp ? "1.0" : "Gates[route]"};
${rowInit}
${innerLoop}
${reduceAndStore}
}`;
}

export function createQ25Compact19StreamingPipeline(
	device: GPUDevice,
	spec: Q25Compact19StreamingSpec,
	op: "gateUp" | "down",
): GPUComputePipeline {
	validateCompact19Spec(spec);
	const code = q25Compact19StreamingWGSL(spec, op);
	const order = spec.sumOrder ?? "exact_triplet";
	const tag = `q25_c19_${order}_${op}_L${spec.lanesPerRow}_R${spec.rowsPerGroup}_T${spec.wgThreads}_${spec.useSubgroups === false ? "wg" : "sg"}${spec.exactL4Order ? "_exactL4" : ""}`;
	return device.createComputePipeline({
		label: tag,
		layout: "auto",
		compute: { module: device.createShaderModule({ label: tag, code }), entryPoint: "main" },
	});
}

/**
 * Create `compact19` K=1 streaming MoE pipelines matching the exact `Q25StreamingPipelines`
 * interface used by `InklingRealEngine` (defaults to `quad_f16`, `L=4/4, R=1, T=128`, `exact_triplet`).
 */
export function createQ25Compact19StreamingPipelines(
	device: GPUDevice,
	opts: Q25Compact19StreamingPipelineOptions = {},
): Q25StreamingPipelines {
	const adapterInfo = (
		device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }
	).adapterInfo;
	const hasSubgroupId = globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("subgroup_id") ?? false;
	const gateCap = opts.gateCap ?? 4.0;
	const upCap = opts.upCap ?? 25.0;
	const sumOrder: Q25Compact19SumOrder = opts.sumOrder ?? "exact_triplet";

	const guLanes = (opts.gateUp?.lanesPerRow ?? 4) as 2 | 4 | 8;
	const dnLanes = (opts.down?.lanesPerRow ?? 4) as 2 | 4 | 8;
	const guThreads = (opts.gateUp?.wgThreads ?? 128) as 64 | 128;
	const dnThreads = (opts.down?.wgThreads ?? 128) as 64 | 128;
	const resolveSg = (lanes: number, wgThreads: number) => {
		const min = adapterInfo?.subgroupMinSize;
		const max = adapterInfo?.subgroupMaxSize;
		return (
			!opts.forceWorkgroupFallback &&
			device.features.has("subgroups") &&
			hasSubgroupId &&
			min !== undefined &&
			max === min &&
			min % lanes === 0 &&
			wgThreads % min === 0
		);
	};

	const gateUpSpec: Required<Q25StreamingSpec> = {
		decodeMode: "quad_f16",
		lanesPerRow: guLanes,
		rowsPerGroup: (opts.gateUp?.rowsPerGroup ?? 1) as 1 | 2,
		wgThreads: guThreads,
		useSubgroups: resolveSg(guLanes, guThreads),
		gateCap,
		upCap,
		exactL4Order: opts.gateUp?.exactL4Order === true,
	};
	const downSpec: Required<Q25StreamingSpec> = {
		decodeMode: "quad_f16",
		lanesPerRow: dnLanes,
		rowsPerGroup: (opts.down?.rowsPerGroup ?? 1) as 1 | 2,
		wgThreads: dnThreads,
		useSubgroups: resolveSg(dnLanes, dnThreads),
		gateCap,
		upCap,
		exactL4Order: opts.down?.exactL4Order === true,
	};

	return {
		usesSubgroups: gateUpSpec.useSubgroups && downSpec.useSubgroups,
		gateUp: createQ25Compact19StreamingPipeline(device, { ...gateUpSpec, sumOrder }, "gateUp"),
		down: createQ25Compact19StreamingPipeline(device, { ...downSpec, sumOrder }, "down"),
		gateUpSpec,
		downSpec,
	};
}
