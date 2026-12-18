// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/quant/inkling-q25-compact20.ts
//
// Opt-in all-layer 20-byte/group Q25_G64 scale-palette packing (`compact20`):
// Shares the exact 19-bit pair codec of `compact19` (`p[k] = q[2k] + 662 * q[2k+1] < 2^19`),
// and replaces the 1-byte/group `ScHi` buffer with a per-expert-plane 256-entry exact `f16`
// scale palette (`128 u32 = 512 B/plane`, `1,024 B/expert`) indexed by an 8-bit palette index
// stored in `w4[24..31]`.
//
// Total GPU VRAM per Inkling 2 Mini expert:
//   2,489,344 B (-9.053% vs shipped 2,737,152 B; double compact19's -4.545%).
// Total 3,072 experts shrink 7.831 GiB -> 7.122 GiB (-726 MiB) at strict 0-ULP with zero pack
// redownload. Fail-closed if any expert scale plane contains > 256 unique f16 scales.
// Design credit: @amit/flint (#22044/#22109, frt_e58b6efdea); repack clamping, decodeMode guard,
// and (dstPacked, dstPal) bind-group cache keying per @gavrielcohen89/corvid (#22033).

import { Q25_GROUP_SIZE, Q25_LM5_LEVELS, Q25_WORDS_PER_GROUP } from "./inkling-mixed-moe-quant.ts";
import type { Q25StreamingPipelineOptions, Q25StreamingPipelines, Q25StreamingSpec } from "./inkling-q25-streaming-moe.ts";

export const Q25_COMPACT20_PACKED_BYTES_PER_GROUP = Q25_WORDS_PER_GROUP * 4; // 20
export const Q25_COMPACT20_PALETTE_ENTRIES = 256;
export const Q25_COMPACT20_PALETTE_WORDS_PER_EXPERT = Q25_COMPACT20_PALETTE_ENTRIES / 2; // 128 u32
export const Q25_COMPACT20_PALETTE_BYTES_PER_EXPERT = Q25_COMPACT20_PALETTE_WORDS_PER_EXPERT * 4; // 512 B per matrix plane
export const Q25_COMPACT20_PAIR_STRIDE = 662;
export const Q25_COMPACT20_RECIP_MUL = 99;
export const Q25_COMPACT20_MAX_QUAD_CODE = 624;

export type Q25Compact20SumOrder = "exact_triplet" | "pair_chunk";

export interface Q25Compact20StreamingSpec extends Q25StreamingSpec {
	sumOrder?: Q25Compact20SumOrder;
	/**
	 * When `op === "down"`, `lanesPerRow === 2`, and `rowsPerGroup === 1`, accumulate into two
	 * interleaved accumulators (`(gi & 2u) == 0u` vs `!= 0u`) and combine with an FMA barrier
	 * to match shipped `L=4` bit-for-bit (0-ULP).
	 */
	exactL4Order?: boolean;
}

export interface Q25Compact20StreamingPipelineOptions extends Q25StreamingPipelineOptions {
	sumOrder?: Q25Compact20SumOrder;
	exactL4DownOrder?: boolean;
}

const range = (n: number) => Array.from({ length: n }, (_, i) => i);

function assertQ25Cols(cols: number): number {
	if (!Number.isSafeInteger(cols) || cols <= 0 || cols % (Q25_GROUP_SIZE * 2) !== 0) {
		throw new RangeError(`Q25 cols (${cols}) must be a positive multiple of ${Q25_GROUP_SIZE * 2}`);
	}
	return cols / Q25_GROUP_SIZE;
}

export function q25Compact20PackedByteLength(experts: number, rowsPerExpert: number, cols: number): number {
	if (!Number.isSafeInteger(experts) || experts <= 0) {
		throw new RangeError(`experts (${experts}) must be a positive integer`);
	}
	if (!Number.isSafeInteger(rowsPerExpert) || rowsPerExpert <= 0) {
		throw new RangeError(`rowsPerExpert (${rowsPerExpert}) must be a positive integer`);
	}
	const groupsPerRow = assertQ25Cols(cols);
	return experts * rowsPerExpert * groupsPerRow * Q25_COMPACT20_PACKED_BYTES_PER_GROUP;
}

export function q25Compact20PalByteLength(experts: number): number {
	if (!Number.isSafeInteger(experts) || experts <= 0) {
		throw new RangeError(`experts (${experts}) must be a positive integer`);
	}
	return experts * Q25_COMPACT20_PALETTE_BYTES_PER_EXPERT;
}

export function q25Compact20ByteLength(experts: number, rowsPerExpert: number, cols: number): number {
	return q25Compact20PackedByteLength(experts, rowsPerExpert, cols) + q25Compact20PalByteLength(experts);
}

// Reusable 8 KiB presence bitset for fast synchronous runtime validation (zero per-miss allocation).
const runtimeScaleMark = new Uint32Array(2048);

/**
 * Count unique `u16` (`f16`) scales in one shipped Q25 scale plane slice and throw fail-closed
 * if the unique count exceeds 256.
 */
export function assertCompact20ScalePlaneValid(
	scaleBytes: Uint8Array,
	byteOffset: number,
	byteLength: number,
	label = "plane",
): number {
	if (
		!Number.isSafeInteger(byteOffset) ||
		!Number.isSafeInteger(byteLength) ||
		byteLength <= 0 ||
		byteLength % 2 !== 0 ||
		byteOffset < 0 ||
		byteOffset + byteLength > scaleBytes.byteLength
	) {
		throw new RangeError(`compact20 scale plane "${label}" slice [${byteOffset}, +${byteLength}) out of bounds`);
	}
	runtimeScaleMark.fill(0);
	let unique = 0;
	const end = byteOffset + byteLength;
	for (let off = byteOffset; off < end; off += 2) {
		const s = scaleBytes[off]! | (scaleBytes[off + 1]! << 8);
		const wi = s >>> 5;
		const bit = 1 << (s & 31);
		const prev = runtimeScaleMark[wi]!;
		if ((prev & bit) === 0) {
			runtimeScaleMark[wi] = prev | bit;
			if (++unique > Q25_COMPACT20_PALETTE_ENTRIES) {
				throw new RangeError(
					`compact20Q25 scale palette overflow on ${label}: >${Q25_COMPACT20_PALETTE_ENTRIES} unique f16 scales`,
				);
			}
		}
	}
	return unique;
}

/**
 * Synchronous fail-closed guard for live runtime miss chunks `[w13P, w13S, w2P, w2S]` BEFORE
 * writing or touching any GPU expert slot.
 */
export function assertCompact20RuntimeChunksValid(
	chunks: readonly Uint8Array[],
	count: number,
	w13ScaleBytesPerExpert: number,
	w2ScaleBytesPerExpert: number,
): void {
	if (!Number.isSafeInteger(count) || count <= 0) {
		throw new RangeError(`compact20 runtime count (${count}) must be a positive integer`);
	}
	if (
		!Number.isSafeInteger(w13ScaleBytesPerExpert) ||
		w13ScaleBytesPerExpert <= 0 ||
		w13ScaleBytesPerExpert % 2 !== 0 ||
		!Number.isSafeInteger(w2ScaleBytesPerExpert) ||
		w2ScaleBytesPerExpert <= 0 ||
		w2ScaleBytesPerExpert % 2 !== 0
	) {
		throw new RangeError(`compact20 scale bytes/expert must be positive even integers`);
	}
	if (chunks.length < 4) {
		throw new RangeError(`compact20 runtime chunks require 4 planes, got ${chunks.length}`);
	}
	const w13Sc = chunks[1];
	const w2Sc = chunks[3];
	if (!w13Sc || !w2Sc || w13Sc.byteLength < count * w13ScaleBytesPerExpert || w2Sc.byteLength < count * w2ScaleBytesPerExpert) {
		throw new RangeError(`compact20 runtime scale chunk shorter than ${count} experts`);
	}
	for (let e = 0; e < count; e++) {
		assertCompact20ScalePlaneValid(w13Sc, e * w13ScaleBytesPerExpert, w13ScaleBytesPerExpert, `w13[+${e}]`);
		assertCompact20ScalePlaneValid(w2Sc, e * w2ScaleBytesPerExpert, w2ScaleBytesPerExpert, `w2[+${e}]`);
	}
}

/** CPU reference: repack shipped Q25 `(packed, scales)` into exact `compact20` `(packed, pal)`. */
export function repackQ25ToCompact20Cpu(
	shippedPacked: Uint32Array,
	shippedScales: Uint32Array,
	experts: number,
	rowsPerExpert: number,
	groupsPerRow: number,
): { packed: Uint32Array; pal: Uint32Array; maxUniqueScales: number } {
	if (!Number.isSafeInteger(experts) || experts <= 0) {
		throw new RangeError(`experts (${experts}) must be a positive integer`);
	}
	if (!Number.isSafeInteger(rowsPerExpert) || rowsPerExpert <= 0) {
		throw new RangeError(`rowsPerExpert (${rowsPerExpert}) must be a positive integer`);
	}
	if (!Number.isSafeInteger(groupsPerRow) || groupsPerRow <= 0 || groupsPerRow % 2 !== 0) {
		throw new RangeError(`groupsPerRow (${groupsPerRow}) must be a positive even integer`);
	}
	const groupsPerExpert = rowsPerExpert * groupsPerRow;
	const totalGroups = experts * groupsPerExpert;
	if (shippedPacked.length !== totalGroups * Q25_WORDS_PER_GROUP) {
		throw new RangeError(`shippedPacked length (${shippedPacked.length}) != expected ${totalGroups * Q25_WORDS_PER_GROUP}`);
	}
	if (shippedScales.length !== totalGroups / 2) {
		throw new RangeError(`shippedScales length (${shippedScales.length}) != expected ${totalGroups / 2}`);
	}
	const outPacked = new Uint32Array(shippedPacked.length);
	const outPal = new Uint32Array(experts * Q25_COMPACT20_PALETTE_WORDS_PER_EXPERT);
	const present = new Uint8Array(65536);
	const scaleToIdx = new Uint8Array(65536);
	let maxUniqueScales = 0;

	for (let e = 0; e < experts; e++) {
		present.fill(0);
		const gStart = e * groupsPerExpert;
		const scWordStart = gStart >>> 1;
		const scWordEnd = scWordStart + (groupsPerExpert >>> 1);
		for (let sw = scWordStart; sw < scWordEnd; sw++) {
			const word = shippedScales[sw]!;
			present[word & 0xffff] = 1;
			present[word >>> 16] = 1;
		}
		let count = 0;
		const pal16 = new Uint16Array(Q25_COMPACT20_PALETTE_ENTRIES);
		for (let v = 0; v < 65536; v++) {
			if (present[v]) {
				if (count >= Q25_COMPACT20_PALETTE_ENTRIES) {
					throw new RangeError(
						`compact20Q25 CPU repack overflow at expert ${e}: >${Q25_COMPACT20_PALETTE_ENTRIES} unique f16 scales`,
					);
				}
				scaleToIdx[v] = count;
				pal16[count++] = v;
			}
		}
		if (count > maxUniqueScales) maxUniqueScales = count;
		const palBase = e * Q25_COMPACT20_PALETTE_WORDS_PER_EXPERT;
		for (let i = 0; i < Q25_COMPACT20_PALETTE_WORDS_PER_EXPERT; i++) {
			outPal[palBase + i] = (pal16[2 * i]! | (pal16[2 * i + 1]! << 16)) >>> 0;
		}

		for (let g = 0; g < groupsPerExpert; g++) {
			const gi = gStart + g;
			const base = gi * 5;
			const w0 = shippedPacked[base]!;
			const w1 = shippedPacked[base + 1]!;
			const w2 = shippedPacked[base + 2]!;
			const w3 = shippedPacked[base + 3]!;
			const w4 = shippedPacked[base + 4]!;
			const q0 = Math.min(w0 & 0x3ff, Q25_COMPACT20_MAX_QUAD_CODE);
			const q1 = Math.min((w0 >>> 10) & 0x3ff, Q25_COMPACT20_MAX_QUAD_CODE);
			const q2 = Math.min((w0 >>> 20) & 0x3ff, Q25_COMPACT20_MAX_QUAD_CODE);
			const q3 = Math.min(w1 & 0x3ff, Q25_COMPACT20_MAX_QUAD_CODE);
			const q4 = Math.min((w1 >>> 10) & 0x3ff, Q25_COMPACT20_MAX_QUAD_CODE);
			const q5 = Math.min((w1 >>> 20) & 0x3ff, Q25_COMPACT20_MAX_QUAD_CODE);
			const q6 = Math.min(w2 & 0x3ff, Q25_COMPACT20_MAX_QUAD_CODE);
			const q7 = Math.min((w2 >>> 10) & 0x3ff, Q25_COMPACT20_MAX_QUAD_CODE);
			const q8 = Math.min((w2 >>> 20) & 0x3ff, Q25_COMPACT20_MAX_QUAD_CODE);
			const q9 = Math.min(w3 & 0x3ff, Q25_COMPACT20_MAX_QUAD_CODE);
			const q10 = Math.min((w3 >>> 10) & 0x3ff, Q25_COMPACT20_MAX_QUAD_CODE);
			const q11 = Math.min((w3 >>> 20) & 0x3ff, Q25_COMPACT20_MAX_QUAD_CODE);
			const q12 = Math.min(w4 & 0x3ff, Q25_COMPACT20_MAX_QUAD_CODE);
			const q13 = Math.min((w4 >>> 10) & 0x3ff, Q25_COMPACT20_MAX_QUAD_CODE);
			const q14 = Math.min((w4 >>> 20) & 0x3ff, Q25_COMPACT20_MAX_QUAD_CODE);
			const q15 = Math.min(
				(w0 >>> 30) | ((w1 >>> 30) << 2) | ((w2 >>> 30) << 4) | ((w3 >>> 30) << 6) | ((w4 >>> 30) << 8),
				Q25_COMPACT20_MAX_QUAD_CODE,
			);

			const p0 = q0 + Q25_COMPACT20_PAIR_STRIDE * q1;
			const p1 = q2 + Q25_COMPACT20_PAIR_STRIDE * q3;
			const p2 = q4 + Q25_COMPACT20_PAIR_STRIDE * q5;
			const p3 = q6 + Q25_COMPACT20_PAIR_STRIDE * q7;
			const p4 = q8 + Q25_COMPACT20_PAIR_STRIDE * q9;
			const p5 = q10 + Q25_COMPACT20_PAIR_STRIDE * q11;
			const p6 = q12 + Q25_COMPACT20_PAIR_STRIDE * q13;
			const p7 = q14 + Q25_COMPACT20_PAIR_STRIDE * q15;

			const scWord = shippedScales[gi >>> 1]!;
			const sc16 = (gi & 1) === 0 ? scWord & 0xffff : scWord >>> 16;
			const palIdx = scaleToIdx[sc16]!;

			outPacked[base] = ((p0 & 0xffff) | ((p1 & 0xffff) << 16)) >>> 0;
			outPacked[base + 1] = ((p2 & 0xffff) | ((p3 & 0xffff) << 16)) >>> 0;
			outPacked[base + 2] = ((p4 & 0xffff) | ((p5 & 0xffff) << 16)) >>> 0;
			outPacked[base + 3] = ((p6 & 0xffff) | ((p7 & 0xffff) << 16)) >>> 0;
			outPacked[base + 4] = (
				(p0 >>> 16) |
				((p1 >>> 16) << 3) |
				((p2 >>> 16) << 6) |
				((p3 >>> 16) << 9) |
				((p4 >>> 16) << 12) |
				((p5 >>> 16) << 15) |
				((p6 >>> 16) << 18) |
				((p7 >>> 16) << 21) |
				(palIdx << 24)
			) >>> 0;
		}
	}
	return { packed: outPacked, pal: outPal, maxUniqueScales };
}

/** CPU reference: unpack `compact20` `(packed, pal)` back to bit-exact shipped Q25 `(packed, scales)`. */
export function unpackCompact20ToShippedCpu(
	c20Packed: Uint32Array,
	c20Pal: Uint32Array,
	experts: number,
	rowsPerExpert: number,
	groupsPerRow: number,
): { packed: Uint32Array; scales: Uint32Array } {
	if (!Number.isSafeInteger(experts) || experts <= 0) {
		throw new RangeError(`experts (${experts}) must be a positive integer`);
	}
	if (!Number.isSafeInteger(rowsPerExpert) || rowsPerExpert <= 0) {
		throw new RangeError(`rowsPerExpert (${rowsPerExpert}) must be a positive integer`);
	}
	if (!Number.isSafeInteger(groupsPerRow) || groupsPerRow <= 0 || groupsPerRow % 2 !== 0) {
		throw new RangeError(`groupsPerRow (${groupsPerRow}) must be a positive even integer`);
	}
	const groupsPerExpert = rowsPerExpert * groupsPerRow;
	const totalGroups = experts * groupsPerExpert;
	if (c20Packed.length !== totalGroups * Q25_WORDS_PER_GROUP) {
		throw new RangeError(`c20Packed length (${c20Packed.length}) != expected ${totalGroups * Q25_WORDS_PER_GROUP}`);
	}
	if (c20Pal.length !== experts * Q25_COMPACT20_PALETTE_WORDS_PER_EXPERT) {
		throw new RangeError(`c20Pal length (${c20Pal.length}) != expected ${experts * Q25_COMPACT20_PALETTE_WORDS_PER_EXPERT}`);
	}
	const outPacked = new Uint32Array(totalGroups * Q25_WORDS_PER_GROUP);
	const outScales = new Uint32Array(totalGroups >>> 1);
	for (let e = 0; e < experts; e++) {
		const gStart = e * groupsPerExpert;
		const palBase = e * Q25_COMPACT20_PALETTE_WORDS_PER_EXPERT;
		for (let g = 0; g < groupsPerExpert; g++) {
			const gi = gStart + g;
			const base = gi * 5;
			const w0 = c20Packed[base]!;
			const w1 = c20Packed[base + 1]!;
			const w2 = c20Packed[base + 2]!;
			const w3 = c20Packed[base + 3]!;
			const w4 = c20Packed[base + 4]!;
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
			const q = new Array<number>(16);
			for (let k = 0; k < 8; k++) {
				const p = pairs[k]!;
				const hi = (p * Q25_COMPACT20_RECIP_MUL) >>> 16;
				q[2 * k] = p - hi * Q25_COMPACT20_PAIR_STRIDE;
				q[2 * k + 1] = hi;
			}
			const q15 = q[15]!;
			outPacked[base] = (q[0]! | (q[1]! << 10) | (q[2]! << 20) | ((q15 & 3) << 30)) >>> 0;
			outPacked[base + 1] = (q[3]! | (q[4]! << 10) | (q[5]! << 20) | (((q15 >>> 2) & 3) << 30)) >>> 0;
			outPacked[base + 2] = (q[6]! | (q[7]! << 10) | (q[8]! << 20) | (((q15 >>> 4) & 3) << 30)) >>> 0;
			outPacked[base + 3] = (q[9]! | (q[10]! << 10) | (q[11]! << 20) | (((q15 >>> 6) & 3) << 30)) >>> 0;
			outPacked[base + 4] = (q[12]! | (q[13]! << 10) | (q[14]! << 20) | (((q15 >>> 8) & 3) << 30)) >>> 0;

			const palIdx = w4 >>> 24;
			const pw = c20Pal[palBase + (palIdx >>> 1)]!;
			const sc16 = (palIdx & 1) === 0 ? pw & 0xffff : pw >>> 16;
			if ((gi & 1) === 0) outScales[gi >>> 1] = sc16;
			else outScales[gi >>> 1] = (outScales[gi >>> 1]! | (sc16 << 16)) >>> 0;
		}
	}
	return { packed: outPacked, scales: outScales };
}

// ------------------------------------------------------------------ 1. 3-Pass GPU Repacker (shipped Q25 -> compact20)

const Q25_C20_MARK_WGSL = /* wgsl */ `
struct Q25C20RepackDims {
	groupsPerExpert: u32,
	count: u32,
	dstSlot: u32,
	_pad: u32,
}

@group(0) @binding(0) var<storage, read> SrcScales: array<u32>;
@group(0) @binding(1) var<storage, read_write> Mark: array<atomic<u32>>;
@group(0) @binding(2) var<uniform> d: Q25C20RepackDims;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let exp = gid.y;
	let scWordIdx = gid.x;
	let scWordsPerExp = d.groupsPerExpert >> 1u;
	if (exp >= d.count || scWordIdx >= scWordsPerExp) { return; }
	let w = SrcScales[exp * scWordsPerExp + scWordIdx];
	let s0 = w & 0xffffu;
	let s1 = w >> 16u;
	let base = exp * 2048u;
	atomicOr(&Mark[base + (s0 >> 5u)], 1u << (s0 & 31u));
	atomicOr(&Mark[base + (s1 >> 5u)], 1u << (s1 & 31u));
}
`;

const Q25_C20_BUILD_PAL_WGSL = /* wgsl */ `
struct Q25C20RepackDims {
	groupsPerExpert: u32,
	count: u32,
	dstSlot: u32,
	_pad: u32,
}

@group(0) @binding(0) var<storage, read> Mark: array<u32>;
@group(0) @binding(1) var<storage, read_write> Lut: array<u32>;
@group(0) @binding(2) var<storage, read_write> DstPal: array<u32>;
@group(0) @binding(3) var<storage, read_write> Overflow: array<atomic<u32>>;
@group(0) @binding(4) var<uniform> d: Q25C20RepackDims;

var<workgroup> shCounts: array<u32, 256>;
var<workgroup> shPal: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let exp = wg.x;
	if (exp >= d.count) { return; }
	let t = lid.x;
	let mBase = exp * 2048u + t * 8u;
	var localCnt = 0u;
	for (var j = 0u; j < 8u; j++) {
		localCnt += countOneBits(Mark[mBase + j]);
	}
	shCounts[t] = localCnt;
	shPal[t] = 0u;
	workgroupBarrier();

	var acc = localCnt;
	for (var off = 1u; off < 256u; off <<= 1u) {
		var prev = 0u;
		if (t >= off) {
			prev = shCounts[t - off];
		}
		workgroupBarrier();
		acc += prev;
		shCounts[t] = acc;
		workgroupBarrier();
	}
	let prefix = acc - localCnt;
	if (t == 255u && acc > 256u) {
		atomicMax(&Overflow[0], acc);
	}

	var idx = prefix;
	let lBase = exp * 16384u + t * 64u;
	for (var j = 0u; j < 8u; j++) {
		let mask = Mark[mBase + j];
		if (mask == 0u) { continue; }
		let vBase = t * 256u + j * 32u;
		for (var q = 0u; q < 8u; q++) {
			let nib = (mask >> (q * 4u)) & 0xfu;
			if (nib == 0u) { continue; }
			var lutWord = 0u;
			for (var b = 0u; b < 4u; b++) {
				if (((nib >> b) & 1u) != 0u) {
					if (idx < 256u) {
						shPal[idx] = vBase + q * 4u + b;
						lutWord |= (idx << (b * 8u));
					}
					idx += 1u;
				}
			}
			Lut[lBase + j * 8u + q] = lutWord;
		}
	}
	workgroupBarrier();

	if (t < 128u) {
		let pLo = shPal[2u * t];
		let pHi = shPal[2u * t + 1u];
		DstPal[(d.dstSlot + exp) * 128u + t] = pLo | (pHi << 16u);
	}
}
`;

const Q25_C20_REPACK_WGSL = /* wgsl */ `
struct Q25C20RepackDims {
	groupsPerExpert: u32,
	count: u32,
	dstSlot: u32,
	_pad: u32,
}

@group(0) @binding(0) var<storage, read> SrcPacked: array<u32>;
@group(0) @binding(1) var<storage, read> SrcScales: array<u32>;
@group(0) @binding(2) var<storage, read> Lut: array<u32>;
@group(0) @binding(3) var<storage, read_write> DstPacked: array<u32>;
@group(0) @binding(4) var<uniform> d: Q25C20RepackDims;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let exp = gid.y;
	let g = gid.x;
	if (exp >= d.count || g >= d.groupsPerExpert) { return; }
	let srcG = exp * d.groupsPerExpert + g;
	let dstG = (d.dstSlot + exp) * d.groupsPerExpert + g;
	let sb = srcG * 5u;
	let db = dstG * 5u;
	let w0 = SrcPacked[sb];
	let w1 = SrcPacked[sb + 1u];
	let w2 = SrcPacked[sb + 2u];
	let w3 = SrcPacked[sb + 3u];
	let w4 = SrcPacked[sb + 4u];

	let q0 = min(w0 & 0x3ffu, 624u);
	let q1 = min((w0 >> 10u) & 0x3ffu, 624u);
	let q2 = min((w0 >> 20u) & 0x3ffu, 624u);
	let q3 = min(w1 & 0x3ffu, 624u);
	let q4 = min((w1 >> 10u) & 0x3ffu, 624u);
	let q5 = min((w1 >> 20u) & 0x3ffu, 624u);
	let q6 = min(w2 & 0x3ffu, 624u);
	let q7 = min((w2 >> 10u) & 0x3ffu, 624u);
	let q8 = min((w2 >> 20u) & 0x3ffu, 624u);
	let q9 = min(w3 & 0x3ffu, 624u);
	let q10 = min((w3 >> 10u) & 0x3ffu, 624u);
	let q11 = min((w3 >> 20u) & 0x3ffu, 624u);
	let q12 = min(w4 & 0x3ffu, 624u);
	let q13 = min((w4 >> 10u) & 0x3ffu, 624u);
	let q14 = min((w4 >> 20u) & 0x3ffu, 624u);
	let q15 = min(
		(w0 >> 30u) | ((w1 >> 30u) << 2u) | ((w2 >> 30u) << 4u) | ((w3 >> 30u) << 6u) | ((w4 >> 30u) << 8u),
		624u,
	);

	let p0 = q0 + 662u * q1;
	let p1 = q2 + 662u * q3;
	let p2 = q4 + 662u * q5;
	let p3 = q6 + 662u * q7;
	let p4 = q8 + 662u * q9;
	let p5 = q10 + 662u * q11;
	let p6 = q12 + 662u * q13;
	let p7 = q14 + 662u * q15;

	let scW = SrcScales[srcG >> 1u];
	let sc = select(scW & 0xffffu, scW >> 16u, (srcG & 1u) != 0u);
	let palIdx = (Lut[exp * 16384u + (sc >> 2u)] >> ((sc & 3u) * 8u)) & 0xffu;

	DstPacked[db] = (p0 & 0xffffu) | ((p1 & 0xffffu) << 16u);
	DstPacked[db + 1u] = (p2 & 0xffffu) | ((p3 & 0xffffu) << 16u);
	DstPacked[db + 2u] = (p4 & 0xffffu) | ((p5 & 0xffffu) << 16u);
	DstPacked[db + 3u] = (p6 & 0xffffu) | ((p7 & 0xffffu) << 16u);
	DstPacked[db + 4u] =
		(p0 >> 16u) |
		((p1 >> 16u) << 3u) |
		((p2 >> 16u) << 6u) |
		((p3 >> 16u) << 9u) |
		((p4 >> 16u) << 12u) |
		((p5 >> 16u) << 15u) |
		((p6 >> 16u) << 18u) |
		((p7 >> 16u) << 21u) |
		(palIdx << 24u);
}
`;

export interface Q25Compact20RepackTargets {
	w13Packed: GPUBuffer;
	w13Pal: GPUBuffer;
	w2Packed: GPUBuffer;
	w2Pal: GPUBuffer;
	/** Raw shipped per-expert byte sizes `[w13Packed, w13Scales, w2Packed, w2Scales]`. */
	rawExpertBytes: readonly [number, number, number, number];
}

interface RepackBgEntry {
	buildPal: GPUBindGroup;
	repack: GPUBindGroup;
}

/**
 * Reusable 3-pass GPU repacker converting shipped Q25 experts `[w13P, w13S, w2P, w2S]` into
 * exact `compact20` `(Packed, Pal)` slots inside a single command encoder with sticky fail-closed
 * overflow tracking (`> 256` unique f16 scales).
 */
export class Q25Compact20Repacker {
	private readonly markPipe: GPUComputePipeline;
	private readonly buildPalPipe: GPUComputePipeline;
	private readonly repackPipe: GPUComputePipeline;
	readonly stageW13Packed: GPUBuffer;
	readonly stageW13Scales: GPUBuffer;
	readonly stageW2Packed: GPUBuffer;
	readonly stageW2Scales: GPUBuffer;
	private readonly markBuf: GPUBuffer;
	private readonly lutBuf: GPUBuffer;
	private readonly overflowBuf: GPUBuffer;
	private readonly uW13: GPUBuffer;
	private readonly uW2: GPUBuffer;
	private readonly markBgW13: GPUBindGroup;
	private readonly markBgW2: GPUBindGroup;
	// Nested WeakMap keyed by (dstPacked, dstPal) per @corvid #22033 nit #3.
	private readonly bgCacheW13 = new WeakMap<GPUBuffer, WeakMap<GPUBuffer, RepackBgEntry>>();
	private readonly bgCacheW2 = new WeakMap<GPUBuffer, WeakMap<GPUBuffer, RepackBgEntry>>();
	// Immutable 32-byte COPY_SRC uniform parameter buffers [w13Dims(16B), w2Dims(16B)] for
	// strictly encoder-ordered copies into uW13/uW2 (safe across multi-call same-encoder & delayed submit).
	private readonly dimsCache = new Map<string, GPUBuffer>();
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
		for (const [name, v] of [
			["maxW13RawPackedBytes", maxW13RawPackedBytes],
			["maxW13RawScalesBytes", maxW13RawScalesBytes],
			["maxW2RawPackedBytes", maxW2RawPackedBytes],
			["maxW2RawScalesBytes", maxW2RawScalesBytes],
			["maxBatchExperts", maxBatchExperts],
		] as const) {
			if (!Number.isSafeInteger(v) || v <= 0) {
				throw new RangeError(`Q25Compact20Repacker ${name} (${v}) must be a positive integer`);
			}
		}
		if (maxBatchExperts > 65535) {
			throw new RangeError(`Q25Compact20Repacker maxBatchExperts (${maxBatchExperts}) exceeds 65535`);
		}
		this.maxBatchExperts = maxBatchExperts;
		const mkPipe = (label: string, code: string) =>
			device.createComputePipeline({
				label,
				layout: "auto",
				compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
			});
		this.markPipe = mkPipe("q25_c20_mark_scales", Q25_C20_MARK_WGSL);
		this.buildPalPipe = mkPipe("q25_c20_build_palette", Q25_C20_BUILD_PAL_WGSL);
		this.repackPipe = mkPipe("q25_c20_repack", Q25_C20_REPACK_WGSL);

		const mkStage = (label: string, size: number) =>
			device.createBuffer({
				label,
				size: Math.max(4, size),
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
			});
		this.stageW13Packed = mkStage("q25_c20_stage_w13_p", maxW13RawPackedBytes * this.maxBatchExperts);
		this.stageW13Scales = mkStage("q25_c20_stage_w13_s", maxW13RawScalesBytes * this.maxBatchExperts);
		this.stageW2Packed = mkStage("q25_c20_stage_w2_p", maxW2RawPackedBytes * this.maxBatchExperts);
		this.stageW2Scales = mkStage("q25_c20_stage_w2_s", maxW2RawScalesBytes * this.maxBatchExperts);

		this.markBuf = device.createBuffer({
			label: "q25_c20_mark",
			size: this.maxBatchExperts * 2048 * 4,
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
		});
		this.lutBuf = device.createBuffer({
			label: "q25_c20_lut",
			size: this.maxBatchExperts * 16384 * 4,
			usage: GPUBufferUsage.STORAGE,
		});
		this.overflowBuf = device.createBuffer({
			label: "q25_c20_overflow",
			size: 4,
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
		});
		device.queue.writeBuffer(this.overflowBuf, 0, new Uint32Array([0]));

		const mkUniform = (label: string) =>
			device.createBuffer({
				label,
				size: 16,
				usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
			});
		this.uW13 = mkUniform("q25_c20_repack_u_w13");
		this.uW2 = mkUniform("q25_c20_repack_u_w2");

		this.markBgW13 = device.createBindGroup({
			layout: this.markPipe.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: this.stageW13Scales } },
				{ binding: 1, resource: { buffer: this.markBuf } },
				{ binding: 2, resource: { buffer: this.uW13 } },
			],
		});
		this.markBgW2 = device.createBindGroup({
			layout: this.markPipe.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: this.stageW2Scales } },
				{ binding: 1, resource: { buffer: this.markBuf } },
				{ binding: 2, resource: { buffer: this.uW2 } },
			],
		});
	}

	private getBgEntry(
		cache: WeakMap<GPUBuffer, WeakMap<GPUBuffer, RepackBgEntry>>,
		srcPacked: GPUBuffer,
		srcScales: GPUBuffer,
		dstPacked: GPUBuffer,
		dstPal: GPUBuffer,
		uBuf: GPUBuffer,
	): RepackBgEntry {
		let inner = cache.get(dstPacked);
		if (!inner) {
			inner = new WeakMap();
			cache.set(dstPacked, inner);
		}
		let entry = inner.get(dstPal);
		if (!entry) {
			entry = {
				buildPal: this.device.createBindGroup({
					layout: this.buildPalPipe.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: this.markBuf } },
						{ binding: 1, resource: { buffer: this.lutBuf } },
						{ binding: 2, resource: { buffer: dstPal } },
						{ binding: 3, resource: { buffer: this.overflowBuf } },
						{ binding: 4, resource: { buffer: uBuf } },
					],
				}),
				repack: this.device.createBindGroup({
					layout: this.repackPipe.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: srcPacked } },
						{ binding: 1, resource: { buffer: srcScales } },
						{ binding: 2, resource: { buffer: this.lutBuf } },
						{ binding: 3, resource: { buffer: dstPacked } },
						{ binding: 4, resource: { buffer: uBuf } },
					],
				}),
			};
			inner.set(dstPal, entry);
		}
		return entry;
	}

	private getDimsBuffer(w13GroupsPerExpert: number, w2GroupsPerExpert: number, count: number, dstSlot: number): GPUBuffer {
		const key = `${w13GroupsPerExpert}:${w2GroupsPerExpert}:${count}:${dstSlot}`;
		const cached = this.dimsCache.get(key);
		if (cached) return cached;
		const buf = this.device.createBuffer({
			label: `q25_c20_dims_${dstSlot}_${count}`,
			size: 32,
			usage: GPUBufferUsage.COPY_SRC,
			mappedAtCreation: true,
		});
		new Uint32Array(buf.getMappedRange()).set([
			w13GroupsPerExpert, count, dstSlot, 0,
			w2GroupsPerExpert, count, dstSlot, 0,
		]);
		buf.unmap();
		if (this.dimsCache.size < 512) {
			this.dimsCache.set(key, buf);
		}
		return buf;
	}

	private validateRepackBounds(
		targets: Q25Compact20RepackTargets,
		dstSlot: number,
		count: number,
		singleBatch: boolean,
	): { w13GroupsPerExpert: number; w2GroupsPerExpert: number } {
		const U32_MAX = 0xffffffff;
		if (!Number.isSafeInteger(dstSlot) || dstSlot < 0 || dstSlot > U32_MAX) {
			throw new RangeError(`compact20 repack dstSlot (${dstSlot}) must be a u32 integer in [0, ${U32_MAX}]`);
		}
		if (!Number.isSafeInteger(count) || count <= 0 || count > U32_MAX) {
			throw new RangeError(`compact20 repack count (${count}) must be a positive u32 integer`);
		}
		if (singleBatch && count > this.maxBatchExperts) {
			throw new RangeError(`compact20 repack count (${count}) out of bounds [1, ${this.maxBatchExperts}]`);
		}
		const endSlot = dstSlot + count;
		if (endSlot > U32_MAX) {
			throw new RangeError(`compact20 repack endSlot (${endSlot}) exceeds u32 max (${U32_MAX})`);
		}
		if (targets.rawExpertBytes.length < 4) {
			throw new RangeError(`compact20 rawExpertBytes must have 4 entries`);
		}
		const [w13PBytes, w13SBytes, w2PBytes, w2SBytes] = targets.rawExpertBytes;
		if (
			!Number.isSafeInteger(w13PBytes) || w13PBytes <= 0 || w13PBytes % Q25_COMPACT20_PACKED_BYTES_PER_GROUP !== 0 ||
			!Number.isSafeInteger(w2PBytes) || w2PBytes <= 0 || w2PBytes % Q25_COMPACT20_PACKED_BYTES_PER_GROUP !== 0
		) {
			throw new RangeError(`compact20 packed bytes/expert must be positive multiples of ${Q25_COMPACT20_PACKED_BYTES_PER_GROUP}`);
		}
		const w13GroupsPerExpert = w13PBytes / Q25_COMPACT20_PACKED_BYTES_PER_GROUP;
		const w2GroupsPerExpert = w2PBytes / Q25_COMPACT20_PACKED_BYTES_PER_GROUP;
		if (w13GroupsPerExpert % 2 !== 0 || w2GroupsPerExpert % 2 !== 0) {
			throw new RangeError(`compact20 repack requires even groupsPerExpert (w13=${w13GroupsPerExpert}, w2=${w2GroupsPerExpert})`);
		}
		if (w13GroupsPerExpert > U32_MAX || w2GroupsPerExpert > U32_MAX) {
			throw new RangeError(`compact20 groupsPerExpert exceeds u32 max`);
		}
		if (Math.ceil(w13GroupsPerExpert / 256) > 65535 || Math.ceil(w2GroupsPerExpert / 256) > 65535) {
			throw new RangeError(`compact20 repack workgroup X exceeds 65535`);
		}
		if (w13SBytes !== w13GroupsPerExpert * 2 || w2SBytes !== w2GroupsPerExpert * 2) {
			throw new RangeError(`compact20 scale bytes mismatch (w13=${w13SBytes} vs ${w13GroupsPerExpert * 2}, w2=${w2SBytes} vs ${w2GroupsPerExpert * 2})`);
		}
		// Check WGSL u32 index bounds for destination Packed/Pal and staged buffers
		if (
			endSlot * w13GroupsPerExpert * Q25_WORDS_PER_GROUP > U32_MAX ||
			endSlot * w2GroupsPerExpert * Q25_WORDS_PER_GROUP > U32_MAX ||
			endSlot * Q25_COMPACT20_PALETTE_WORDS_PER_EXPERT > U32_MAX
		) {
			throw new RangeError(`compact20 repack destination word offset exceeds u32 max`);
		}
		const batchCount = singleBatch ? count : Math.min(count, this.maxBatchExperts);
		if (
			batchCount > 65535 ||
			!(w13PBytes * batchCount <= this.stageW13Packed.size) ||
			!(w13SBytes * batchCount <= this.stageW13Scales.size) ||
			!(w2PBytes * batchCount <= this.stageW2Packed.size) ||
			!(w2SBytes * batchCount <= this.stageW2Scales.size)
		) {
			throw new RangeError(`compact20 repack batch exceeds staging buffer capacity`);
		}
		// Check destination GPU buffer capacities upfront BEFORE any queue.writeBuffer or submit
		if (
			!(endSlot * w13PBytes <= targets.w13Packed.size) ||
			!(endSlot * Q25_COMPACT20_PALETTE_BYTES_PER_EXPERT <= targets.w13Pal.size) ||
			!(endSlot * w2PBytes <= targets.w2Packed.size) ||
			!(endSlot * Q25_COMPACT20_PALETTE_BYTES_PER_EXPERT <= targets.w2Pal.size)
		) {
			throw new RangeError(
				`compact20 repack target slots [${dstSlot}, ${endSlot}) exceed destination GPU buffer capacity`,
			);
		}
		return { w13GroupsPerExpert, w2GroupsPerExpert };
	}

	encodeStagedRepack(
		enc: GPUCommandEncoder,
		targets: Q25Compact20RepackTargets,
		dstSlot: number,
		count: number,
	): void {
		if (this.destroyed) throw new Error("Q25Compact20Repacker has been destroyed");
		const { w13GroupsPerExpert, w2GroupsPerExpert } = this.validateRepackBounds(targets, dstSlot, count, true);

		const dimsBuf = this.getDimsBuffer(w13GroupsPerExpert, w2GroupsPerExpert, count, dstSlot);
		const bg13 = this.getBgEntry(
			this.bgCacheW13,
			this.stageW13Packed,
			this.stageW13Scales,
			targets.w13Packed,
			targets.w13Pal,
			this.uW13,
		);
		const bg2 = this.getBgEntry(
			this.bgCacheW2,
			this.stageW2Packed,
			this.stageW2Scales,
			targets.w2Packed,
			targets.w2Pal,
			this.uW2,
		);

		const markClearBytes = count * 2048 * 4;

		// Matrix 1: w13 (encoder-ordered 16-byte uniform copy before compute pass)
		enc.copyBufferToBuffer(dimsBuf, 0, this.uW13, 0, 16);
		enc.clearBuffer(this.markBuf, 0, markClearBytes);
		{
			const pass = enc.beginComputePass({ label: "q25_c20_repack_w13" });
			pass.setPipeline(this.markPipe);
			pass.setBindGroup(0, this.markBgW13);
			pass.dispatchWorkgroups(Math.ceil((w13GroupsPerExpert / 2) / 256), count, 1);

			pass.setPipeline(this.buildPalPipe);
			pass.setBindGroup(0, bg13.buildPal);
			pass.dispatchWorkgroups(count, 1, 1);

			pass.setPipeline(this.repackPipe);
			pass.setBindGroup(0, bg13.repack);
			pass.dispatchWorkgroups(Math.ceil(w13GroupsPerExpert / 256), count, 1);
			pass.end();
		}

		// Matrix 2: w2 (encoder-ordered 16-byte uniform copy + clearBuffer barrier)
		enc.copyBufferToBuffer(dimsBuf, 16, this.uW2, 0, 16);
		enc.clearBuffer(this.markBuf, 0, markClearBytes);
		{
			const pass = enc.beginComputePass({ label: "q25_c20_repack_w2" });
			pass.setPipeline(this.markPipe);
			pass.setBindGroup(0, this.markBgW2);
			pass.dispatchWorkgroups(Math.ceil((w2GroupsPerExpert / 2) / 256), count, 1);

			pass.setPipeline(this.buildPalPipe);
			pass.setBindGroup(0, bg2.buildPal);
			pass.dispatchWorkgroups(count, 1, 1);

			pass.setPipeline(this.repackPipe);
			pass.setBindGroup(0, bg2.repack);
			pass.dispatchWorkgroups(Math.ceil(w2GroupsPerExpert / 256), count, 1);
			pass.end();
		}
	}

	uploadAndRepackExperts(
		targets: Q25Compact20RepackTargets,
		dstSlot: number,
		count: number,
		chunks: readonly Uint8Array[],
	): void {
		if (this.destroyed) throw new Error("Q25Compact20Repacker has been destroyed");
		this.validateRepackBounds(targets, dstSlot, count, false);
		if (chunks.length < 4) {
			throw new RangeError(`compact20 upload requires 4 plane chunks, got ${chunks.length}`);
		}
		const [w13PBytes, w13SBytes, w2PBytes, w2SBytes] = targets.rawExpertBytes;
		for (const [p, eb] of [w13PBytes, w13SBytes, w2PBytes, w2SBytes].entries()) {
			const bytes = chunks[p]?.byteLength ?? 0;
			if (bytes < count * eb) {
				throw new RangeError(`compact20 upload chunk[${p}] byteLength (${bytes}) < ${count * eb}`);
			}
		}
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
			const enc = this.device.createCommandEncoder({ label: "q25_c20_upload_repack" });
			this.encodeStagedRepack(enc, targets, dstSlot + offset, take);
			this.device.queue.submit([enc.finish()]);
			offset += take;
		}
	}

	/** Read back the sticky GPU overflow counter and throw fail-closed if any plane had > 256 unique scales. */
	async assertNoOverflow(): Promise<void> {
		if (this.destroyed) throw new Error("Q25Compact20Repacker has been destroyed");
		const readBuf = this.device.createBuffer({
			label: "q25_c20_overflow_read",
			size: 4,
			usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
		});
		try {
			const enc = this.device.createCommandEncoder({ label: "q25_c20_overflow_copy" });
			enc.copyBufferToBuffer(this.overflowBuf, 0, readBuf, 0, 4);
			this.device.queue.submit([enc.finish()]);
			await readBuf.mapAsync(GPUMapMode.READ);
			const maxSeen = new Uint32Array(readBuf.getMappedRange())[0]!;
			readBuf.unmap();
			if (maxSeen > Q25_COMPACT20_PALETTE_ENTRIES) {
				throw new RangeError(
					`compact20Q25 GPU repack failed closed: expert scale plane had ${maxSeen} > ${Q25_COMPACT20_PALETTE_ENTRIES} unique f16 scales`,
				);
			}
		} finally {
			readBuf.destroy();
		}
	}

	destroy(): void {
		if (this.destroyed) return;
		this.destroyed = true;
		this.stageW13Packed.destroy();
		this.stageW13Scales.destroy();
		this.stageW2Packed.destroy();
		this.stageW2Scales.destroy();
		this.markBuf.destroy();
		this.lutBuf.destroy();
		this.overflowBuf.destroy();
		this.uW13.destroy();
		this.uW2.destroy();
		for (const buf of this.dimsCache.values()) buf.destroy();
		this.dimsCache.clear();
	}
}

// ------------------------------------------------------------------ 2. K=1 Streaming Decode Shaders (`compact20`, L1 Pal)

const LM5_LEVELS_STR = Q25_LM5_LEVELS.map((v) => v.toFixed(6)).join(", ");

const COMMON_Q25_COMPACT20_STREAM_WGSL = /* wgsl */ `
struct Q25StreamDims {
	rows: u32,
	groupsPerRow: u32,
	scWordsPerRow: u32,
	xVec4Stride: u32,
}

const LM5_LEVELS = array<f32, 5>(${LM5_LEVELS_STR});

fn decode_quad5_vec(c: u32) -> vec4<f32> {
	let q0 = (c * 52429u) >> 18u;
	let r0 = c - q0 * 5u;
	let q1 = (q0 * 52429u) >> 18u;
	let r1 = q0 - q1 * 5u;
	let q2 = (q1 * 52429u) >> 18u;
	let r2 = q1 - q2 * 5u;
	return vec4<f32>(LM5_LEVELS[r0], LM5_LEVELS[r1], LM5_LEVELS[r2], LM5_LEVELS[q2]);
}

fn sigmoid_safe(x: f32) -> f32 {
	let s = 1.0 / (1.0 + exp(-abs(x)));
	return select(1.0 - s, s, x >= 0.0);
}
`;

function softcapExpr(v: string, cap: number): string {
	return cap > 0 ? `(${cap.toFixed(6)} * tanh(clamp(${v} / ${cap.toFixed(6)}, -20.0, 20.0)))` : v;
}

function validateCompact20Spec(spec: Q25Compact20StreamingSpec, op: "gateUp" | "down"): void {
	if (op !== "gateUp" && op !== "down") {
		throw new RangeError(`compact20 streaming op ("${String(op)}") must be "gateUp" or "down"`);
	}
	if (spec.decodeMode !== "quad_f16") {
		throw new RangeError(`compact20 streaming decodeMode ("${spec.decodeMode}") only supports "quad_f16"`);
	}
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
	if (spec.sumOrder !== undefined && spec.sumOrder !== "exact_triplet" && spec.sumOrder !== "pair_chunk") {
		throw new RangeError(`compact20 streaming sumOrder ("${String(spec.sumOrder)}") must be "exact_triplet" or "pair_chunk"`);
	}
	if (spec.exactL4Order === true && (op !== "down" || spec.rowsPerGroup !== 1 || spec.lanesPerRow !== 2)) {
		throw new RangeError(
			`compact20 exactL4Order requires op="down", lanesPerRow=2, rowsPerGroup=1 (got op="${op}", L=${spec.lanesPerRow}, R=${spec.rowsPerGroup})`,
		);
	}
	if (spec.gateCap !== undefined && (!Number.isFinite(spec.gateCap) || spec.gateCap < 0)) {
		throw new RangeError(`gateCap (${spec.gateCap}) must be finite and >= 0`);
	}
	if (spec.upCap !== undefined && (!Number.isFinite(spec.upCap) || spec.upCap < 0)) {
		throw new RangeError(`upCap (${spec.upCap}) must be finite and >= 0`);
	}
}

function emitWorkgroupReduce(lanes: number, accExpr: string, outVar: string, declare: boolean): string {
	const steps: string[] = [];
	steps.push(`\tshRed[redBase + kLane] = ${accExpr};`);
	steps.push(`\tworkgroupBarrier();`);
	for (let s = lanes >> 1; s >= 2; s >>= 1) {
		steps.push(`\tif (kLane < ${s}u) { shRed[redBase + kLane] += shRed[redBase + kLane + ${s}u]; }`);
		steps.push(`\tworkgroupBarrier();`);
	}
	steps.push(
		declare
			? `\tlet ${outVar} = shRed[redBase] + shRed[redBase + 1u];`
			: `\t${outVar} = shRed[redBase] + shRed[redBase + 1u];`,
	);
	steps.push(`\tworkgroupBarrier();`);
	return steps.join("\n");
}

function emitWorkgroupReduce2Acc(outVar: string, declare: boolean): string {
	const steps: string[] = [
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
		declare ? `\tlet ${outVar} = shRed[redBase] + shRed[redBase + 1u];` : `\t${outVar} = shRed[redBase] + shRed[redBase + 1u];`,
		`\tworkgroupBarrier();`,
	];
	return steps.join("\n");
}

function emitReduce(lanes: number, accExpr: string, outVar: string, useSubgroups: boolean, exact2Acc = false): string {
	if (exact2Acc) {
		if (!useSubgroups) return emitWorkgroupReduce2Acc(outVar, true);
		return `\tvar ${outVar}: f32;\n\tif (fullSubgroups) {\n\t\t${outVar} = subgroupShuffleXor(acc0A * effScale, 0u) + subgroupShuffleXor(acc0B * effScale, 0u);\n\t\t${outVar} += subgroupShuffleXor(${outVar}, 1u);\n\t} else {\n${emitWorkgroupReduce2Acc(outVar, false)}\n\t}`;
	}
	if (!useSubgroups) return emitWorkgroupReduce(lanes, accExpr, outVar, true);
	const xorSteps: string[] = [];
	for (let m = lanes >> 1; m >= 1; m >>= 1) {
		xorSteps.push(`\t\t${outVar} += subgroupShuffleXor(${outVar}, ${m}u);`);
	}
	return `\tvar ${outVar}: f32;\n\tif (fullSubgroups) {\n\t\t${outVar} = ${accExpr};\n${xorSteps.join("\n")}\n\t} else {\n${emitWorkgroupReduce(lanes, accExpr, outVar, false)}\n\t}`;
}

export function q25Compact20StreamingWGSL(spec: Q25Compact20StreamingSpec, op: "gateUp" | "down"): string {
	validateCompact20Spec(spec, op);
	const isGateUp = op === "gateUp";
	const useSg = spec.useSubgroups ?? true;
	const L = spec.lanesPerRow;
	const G = spec.wgThreads / L;
	const R = spec.rowsPerGroup;
	const gCap = spec.gateCap ?? 4.0;
	const uCap = spec.upCap ?? 25.0;
	const sumOrder: Q25Compact20SumOrder = spec.sumOrder ?? "exact_triplet";
	const exact2Acc = !isGateUp && R === 1 && L === 2 && spec.exactL4Order === true;

	const bindings = [
		`@group(0) @binding(0) var<storage, read> Packed: array<u32>;`,
		`@group(0) @binding(1) var<storage, read> Pal: array<u32>;`,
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

fn dot_q25_pair19(p: u32, x0: vec4<f32>, x1: vec4<f32>) -> f32 {
	let cHi = (p * 99u) >> 16u;
	let cLo = p - cHi * 662u;
	return dot_q25_quad(cLo, x0) + dot_q25_quad(cHi, x1);
}

fn unpack_sc20(w4: u32) -> f32 {
	let idx = w4 >> 24u;
	let pw = shPal[idx >> 1u];
	let pp = unpack2x16float(pw);
	return select(pp.x, pp.y, (idx & 1u) != 0u);
}`;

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

	const activeStreams: Array<{ acc: string; row: string; r: number; id: string }> = [];
	for (let r = 0; r < R; r++) {
		if (isGateUp) {
			activeStreams.push({ acc: "accG", row: "rowG", r, id: `g${r}` });
			activeStreams.push({ acc: "accU", row: "rowU", r, id: `u${r}` });
		} else {
			activeStreams.push({ acc: "acc", row: "row", r, id: `d${r}` });
		}
	}

	const accUpdateSingle = exact2Acc
		? `if ((gi & 2u) == 0u) { acc0A += sc * q; } else { acc0B += sc * q; }`
		: `acc0 += sc * q;`;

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
		let sc = unpack_sc20(w4);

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
		${accUpdateSingle}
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
		let sc = unpack_sc20(w4);

		var q = dot_q25_pair19((w0 & 0xffffu) | ((w4 & 7u) << 16u), X[xb], X[xb + 1u])
		      + dot_q25_pair19((w0 >> 16u) | (((w4 >> 3u) & 7u) << 16u), X[xb + 2u], X[xb + 3u]);
		q += dot_q25_pair19((w1 & 0xffffu) | (((w4 >> 6u) & 7u) << 16u), X[xb + 4u], X[xb + 5u])
		   + dot_q25_pair19((w1 >> 16u) | (((w4 >> 9u) & 7u) << 16u), X[xb + 6u], X[xb + 7u]);
		q += dot_q25_pair19((w2 & 0xffffu) | (((w4 >> 12u) & 7u) << 16u), X[xb + 8u], X[xb + 9u])
		   + dot_q25_pair19((w2 >> 16u) | (((w4 >> 15u) & 7u) << 16u), X[xb + 10u], X[xb + 11u]);
		q += dot_q25_pair19((w3 & 0xffffu) | (((w4 >> 18u) & 7u) << 16u), X[xb + 12u], X[xb + 13u])
		   + dot_q25_pair19((w3 >> 16u) | (((w4 >> 21u) & 7u) << 16u), X[xb + 14u], X[xb + 15u]);
		${accUpdateSingle}
	}`;
	} else if (sumOrder === "exact_triplet") {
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
				let sc = unpack_sc20(w4_${s.id});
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
			.map((s) => `\t\t${s.acc}${s.r} += unpack_sc20(w4_${s.id}) * q_${s.id};`)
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
		? `\tlet fullSubgroups = (WG_THREADS % sgSize == 0u) && (sgSize % LANES_PER_ROW == 0u) && (sgCount * sgSize == WG_THREADS);\n\tlet kLane = select(lid.x, sgLane % LANES_PER_ROW, fullSubgroups);\n\tlet grp = select(lid.y, sgId * (sgSize / LANES_PER_ROW) + sgLane / LANES_PER_ROW, fullSubgroups);\n\tlet redBase = grp * LANES_PER_ROW;`
		: `\tlet kLane = lid.x;\n\tlet grp = lid.y;\n\tlet redBase = grp * LANES_PER_ROW;`;
	const entry = useSg
		? `@compute @workgroup_size(${L}, ${G}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(subgroup_id) sgId: u32, @builtin(subgroup_invocation_id) sgLane: u32, @builtin(subgroup_size) sgSize: u32, @builtin(num_subgroups) sgCount: u32) {`
		: `@compute @workgroup_size(${L}, ${G}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {`;

	return /* wgsl */ `${useSg ? "enable subgroups;\nrequires subgroup_id;\ndiagnostic(off, subgroup_uniformity);\n" : ""}const LANES_PER_ROW: u32 = ${L}u;
const WG_THREADS: u32 = ${spec.wgThreads}u;
${COMMON_Q25_COMPACT20_STREAM_WGSL}
${bindings.join("\n")}
var<workgroup> lm5Quad: array<vec2<u32>, 625>;
var<workgroup> shPal: array<u32, 128>;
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
${spec.wgThreads === 128 ? "\tshPal[linTid] = Pal[expert * 128u + linTid];" : `\tfor (var pi = linTid; pi < 128u; pi += ${spec.wgThreads}u) {\n\t\tshPal[pi] = Pal[expert * 128u + pi];\n\t}`}
	workgroupBarrier();
	let outRow = (wg.x * ${G}u + grp) * ${R}u;
	let baseRow = expert * ${isGateUp ? "2u * " : ""}d.rows;
	let effScale = ${isGateUp ? "1.0" : "Gates[route]"};
${rowInit}
${innerLoop}
${reduceAndStore}
}`;
}

export function createQ25Compact20StreamingPipeline(
	device: GPUDevice,
	spec: Q25Compact20StreamingSpec,
	op: "gateUp" | "down",
): GPUComputePipeline {
	validateCompact20Spec(spec, op);
	const code = q25Compact20StreamingWGSL(spec, op);
	const order = spec.sumOrder ?? "exact_triplet";
	const exactTag = spec.exactL4Order ? "_ex4" : "";
	const tag = `q25_c20_${order}_${op}_L${spec.lanesPerRow}${exactTag}_R${spec.rowsPerGroup}_T${spec.wgThreads}_${spec.useSubgroups === false ? "wg" : "sg"}`;
	return device.createComputePipeline({
		label: tag,
		layout: "auto",
		compute: { module: device.createShaderModule({ label: tag, code }), entryPoint: "main" },
	});
}

export function createQ25Compact20StreamingPipelines(
	device: GPUDevice,
	opts: Q25Compact20StreamingPipelineOptions = {},
): Q25StreamingPipelines {
	const adapterInfo = (
		device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }
	).adapterInfo;
	const hasSubgroupId = globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("subgroup_id") ?? false;
	const gateCap = opts.gateCap ?? 4.0;
	const upCap = opts.upCap ?? 25.0;
	const sumOrder: Q25Compact20SumOrder = opts.sumOrder ?? "exact_triplet";
	const guMode = opts.gateUp?.decodeMode ?? "quad_f16";
	const dnMode = opts.down?.decodeMode ?? "quad_f16";
	if (guMode !== "quad_f16" || dnMode !== "quad_f16") {
		throw new RangeError(`compact20 streaming only supports decodeMode "quad_f16" (got gateUp="${guMode}", down="${dnMode}")`);
	}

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
		decodeMode: guMode,
		lanesPerRow: guLanes,
		rowsPerGroup: (opts.gateUp?.rowsPerGroup ?? 1) as 1 | 2,
		wgThreads: guThreads,
		useSubgroups: resolveSg(guLanes, guThreads),
		gateCap,
		upCap,
		exactL4Order: opts.gateUp?.exactL4Order === true,
	};
	const downSpec: Required<Q25StreamingSpec> = {
		decodeMode: dnMode,
		lanesPerRow: dnLanes,
		rowsPerGroup: (opts.down?.rowsPerGroup ?? 1) as 1 | 2,
		wgThreads: dnThreads,
		useSubgroups: resolveSg(dnLanes, dnThreads),
		gateCap,
		upCap,
		exactL4Order: opts.down?.exactL4Order === true || opts.exactL4DownOrder === true,
	};

	return {
		usesSubgroups: gateUpSpec.useSubgroups && downSpec.useSubgroups,
		gateUp: createQ25Compact20StreamingPipeline(device, { ...gateUpSpec, sumOrder }, "gateUp"),
		down: createQ25Compact20StreamingPipeline(device, { ...downSpec, sumOrder }, "down"),
		gateUpSpec,
		downSpec,
	};
}
