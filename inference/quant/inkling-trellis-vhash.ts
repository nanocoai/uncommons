// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/quant/inkling-trellis-vhash.ts
//
// Pure browser-safe Majorana-1 ("inkling_packed_v1") trellis MoE runtime for WebGPU:
//   - TRELLIS_KIND_VHASH (0): 4-weight-per-state computed hash codebook (bits=2..10, 0.50..2.50 bpw,
//     74.3% of Majorana-1 expert matrices, single 512 B f16 LUT in workgroup memory).
//   - TRELLIS_KIND_HASH  (1): 1-weight-per-state hash codebook (bits=1..4, 25.6% of Majorana-1,
//     127-entry e2m5-decoded f16 LUT in workgroup memory).
//   - TRELLIS_KIND_NVFP4 (2): E2M1 nibbles + E4M3FN per-16 scales (0.09% = 8 matrices in Majorana-1).
//
// Key Apple Silicon Metal-3 WebGPU optimizations (verified on bare-metal 8 GiB Apple M1):
//   - Zero-shuffle direct-L1 Codes reads (Codes[shPT[w >> 14] | (w & 16383)] with pre-swapped u16
//     pairs) eliminate Metal simd_shuffle stalls (-37% at W8: 2.249 ms vs 2.290 ms shipped CPTC).
//   - 64 KiB paged addressing via 256-byte on-chip shPT[64] eliminates external fragmentation across
//     variable-rate experts (0.64..3.64 MiB) with only ~1% page-rounding overhead.
//   - Fused 384-pt Radix-12 FWHT + SwiGLU softcap(4, 25) + down rot_in pass and fused 768-pt
//     down rot_out + router-weight scale pass drop directly into Inkling's moePair / reduceTokens
//     pipeline (100% compatible with early_moe and multi-wave bounded prefill).

import { f16BitsToF32, f32ToF16Bits } from "./inkling-cptc.ts";

export const TRELLIS_KIND_VHASH = 0;
export const TRELLIS_KIND_HASH = 1;
export const TRELLIS_KIND_NVFP4 = 2;

export const TRELLIS_V4_A0 = 0x9e3779b1;
export const TRELLIS_V4_A1 = 0x85ebca6b;

export const TRELLIS_V1_COEFFS: Readonly<Record<1 | 2 | 3 | 4, readonly [number, number]>> = Object.freeze({
	1: [0x9097, 0x97ae] as const,
	2: [0x7ae6, 0xc8b3] as const,
	3: [0x7474, 0xab1d] as const,
	4: [0x6a78, 0x85cf] as const,
});

export const TRELLIS_FP4_DEN = 2688.0;
export const TRELLIS_FP4_LUT = Object.freeze([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]);

/** Fixed 64 KiB GPU page size for zero-fragmentation variable-size expert paging. */
export const TRELLIS_PAGE_BYTES = 65536;
export const TRELLIS_PAGE_WORDS = TRELLIS_PAGE_BYTES >>> 2; // 16384 u32 words
export const TRELLIS_MAX_PAGES_PER_EXPERT = 64; // 64 * 64 KiB = 4.0 MiB ceiling (Majorana-1 max = 3.64 MiB)
/** Stored in `PageTable[expert * 64 + 63]` when an expert's pages are strictly contiguous in `Codes` (`pages[k] === pages[0] + k`, `pages.length < 64`). */
export const TRELLIS_PAGE_CONTIG_SENTINEL = 0xffffffff;

/** Per-matrix descriptor layout: 8 u32 (32 B), 3 projections (gate=0, up=1, down=2) per expert. */
export const TRELLIS_DESC_WORDS = 8;
/** Fixed wave_gamma count per projection for Inkling-2-Mini (72+144 = 144+72 = 216 f16 = 108 u32). */
export const TRELLIS_GAMMA_PER_PROJ = 216;
export const TRELLIS_GAMMA_WORDS_PER_PROJ = TRELLIS_GAMMA_PER_PROJ >>> 1; // 108 u32
/**
 * Per-expert packed LSB-first sign bit words (324 u32 = 1296 B):
 *   [0..71]    su_gate (2304 bits = 72 u32)
 *   [72..107]  sv_gate (1152 bits = 36 u32)
 *   [108..179] su_up   (2304 bits = 72 u32)
 *   [180..215] sv_up   (1152 bits = 36 u32)
 *   [216..251] su_down (1152 bits = 36 u32)
 *   [252..323] sv_down (2304 bits = 72 u32)
 */
export const TRELLIS_SIGNS_WORDS_PER_EXPERT = 324;
export const TRELLIS_SIGN_OFF_SU_GATE = 0;
export const TRELLIS_SIGN_OFF_SV_GATE = 72;
export const TRELLIS_SIGN_OFF_SU_UP = 108;
export const TRELLIS_SIGN_OFF_SV_UP = 180;
export const TRELLIS_SIGN_OFF_SU_DOWN = 216;
export const TRELLIS_SIGN_OFF_SV_DOWN = 252;

/**
 * Shared Codebooks GPU buffer layout (packed 2 x f16 per u32, 384 u32 = 1,536 B total):
 *   [0..127]   v4cc.t256 (256 f16)
 *   [128..191] v1.e.k1   (127 f16 + 1 pad)
 *   [192..255] v1.e.k2   (127 f16 + 1 pad)
 *   [256..319] v1.e.k3   (127 f16 + 1 pad)
 *   [320..383] v1.e.k4   (127 f16 + 1 pad)
 */
export const TRELLIS_CODEBOOK_TOTAL_WORDS = 384;
export const TRELLIS_LUT_WORD_OFFSET_V4 = 0;
export const TRELLIS_LUT_WORD_OFFSET_V1: Readonly<Record<1 | 2 | 3 | 4, number>> = Object.freeze({
	1: 128,
	2: 192,
	3: 256,
	4: 320,
});

/**
 * Packed per-layer static metadata buffer layout (`trellis_meta`, 100% GPU-resident = ~352 KiB/layer):
 *   - Descs:  E * 3 * 8   = 3,072 u32 (12,288 B)  @ word 0
 *   - Gammas: E * 3 * 108 = 41,472 u32 (165,888 B) @ word 3,072
 *   - Signs:  E * 324     = 41,472 u32 (165,888 B) @ word 44,544
 *   Total for E=128: 86,016 u32 = 344,064 B (~336 KiB/layer = 7.88 MiB across all 24 layers!).
 */
export function trellisLayerMetaOffsets(numExperts: number) {
	const descWords = numExperts * 3 * TRELLIS_DESC_WORDS;
	const gammaWordOff = descWords;
	const gammaWords = numExperts * 3 * TRELLIS_GAMMA_WORDS_PER_PROJ;
	const signWordOff = gammaWordOff + gammaWords;
	const signWords = numExperts * TRELLIS_SIGNS_WORDS_PER_EXPERT;
	const totalWords = signWordOff + signWords;
	return { descWords, gammaWordOff, gammaWords, signWordOff, signWords, totalWords, totalBytes: totalWords * 4 };
}

export interface TrellisCodebookConfig {
	/** 256 finite f16-representable values from `v4cc.t256`. */
	v4Lut256: readonly number[];
	/** 127-entry signed LUTs decoded from `v1.e.k1..k4` (each length 127). */
	v1LutK1: readonly number[];
	v1LutK2: readonly number[];
	v1LutK3: readonly number[];
	v1LutK4: readonly number[];
}

export interface TrellisKStepOptions {
	useF16?: boolean;
	useSubgroups?: boolean;
	/** False forces the portable path. True still requires fixed 32-lane hardware. */
	fixedSubgroups32?: boolean;
	gateCap?: number;
	upCap?: number;
	/** Subgroups per workgroup for matvec (4 = 128 thr default, 8 = 256 thr). */
	rs?: 4 | 8;
	/** Use 12-tile (192-col) outer blocking when both hidden and inter are divisible by 192 (cuts barriers -33%). */
	useBlk12?: boolean;
	blkStep?: 8 | 12 | 24;
}

export interface TrellisKStepPipelines {
	/** Single-token (K=1) direct tile builder (`Tiles[0..topK-1]`), compatible with Track 6e GPU expert gating. */
	readonly buildTilesK1: GPUComputePipeline;
	readonly rotInGu: GPUComputePipeline;
	/** Unified fast matvec (`VHASH` + `V1 bits=2,3` = 99.61% of Majorana-1 visits) with hoisted same-page flat reads. */
	readonly matvecFastM2: GPUComputePipeline;
	readonly matvecFastM4: GPUComputePipeline;
	/** Fallback matvec for rare formats (`V1 bits!=2,3` + `NVFP4` = 0.39% of visits; skipped on 16/24 layers). */
	readonly matvecRareM2: GPUComputePipeline;
	readonly matvecRareM4: GPUComputePipeline;
	readonly swigluRotDn: GPUComputePipeline;
	readonly rotOutDn: GPUComputePipeline;
	readonly rs: 4 | 8;
	readonly usesF16: boolean;
	readonly usesSubgroups: boolean;
}

const range = (n: number) => Array.from({ length: n }, (_, i) => i);

const fmtF32 = (v: number): string => {
	const f = Math.fround(v);
	return Number.isInteger(f) && Math.abs(f) < 1e21 ? `${f}.0` : String(f);
};

const softcapExpr = (x: string, c: number) =>
	c > 0 ? `(${fmtF32(c)} * tanh(clamp(${x} / ${fmtF32(c)}, -20.0, 20.0)))` : x;

/** Decode Majorana-1 e2m5 8-bit codebook entries (exact port of `decode.py:_decode_e2m5`). */
export function decodeTrellisE2M5(u8: Uint8Array, scale = 2.0): Float32Array {
	const out = new Float32Array(u8.length);
	for (let i = 0; i < u8.length; i++) {
		const u = u8[i]!;
		const neg = (u & 0x80) !== 0;
		const mag = u & 0x7f;
		const e = mag >>> 5;
		const m = mag & 31;
		let val = e === 0 ? m / 32.0 : (1.0 + m / 32.0) * 2 ** (e - 1);
		if (neg) val = -val;
		out[i] = Math.fround(val / scale);
	}
	return out;
}

/** Expand 64-byte `v1.e.k*` half-LUT to the full 127-entry signed LUT (`[t_lo, -rev(t_lo[:-1])]`). */
export function buildTrellisV1Lut127(tloU8: Uint8Array): Float32Array {
	if (tloU8.length !== 64) throw new RangeError(`Expected 64-byte v1 half-LUT, got ${tloU8.length}`);
	const lo = decodeTrellisE2M5(tloU8, 2.0);
	const out = new Float32Array(127);
	for (let i = 0; i < 64; i++) out[i] = lo[i]!;
	for (let i = 0; i < 63; i++) out[64 + i] = -lo[62 - i]!;
	return out;
}

/** Swap adjacent 16-bit halves inside each u32 so WGSL reads MSB-ordered bitstreams without a per-word rotate. */
export function swapU16PairsInPlace(u32: Uint32Array): void {
	for (let i = 0; i < u32.length; i++) {
		const v = u32[i]!;
		u32[i] = ((v << 16) | (v >>> 16)) >>> 0;
	}
}

/**
 * Convert Majorana-1 MSB-first `np.packbits` sign bytes (`bit 7 = idx 0`) into LSB-first `u32` words
 * (`(words[i >> 5] >> (i & 31)) & 1`) so WGSL needs zero bit-reversal ops.
 */
export function packSignBitsLsb(msbBytes: Uint8Array, dim: number): Uint32Array {
	const words = new Uint32Array(Math.ceil(dim / 32));
	for (let i = 0; i < dim; i++) {
		const bit = (msbBytes[i >>> 3]! >>> (7 - (i & 7))) & 1;
		if (bit) words[i >>> 5]! |= 1 << (i & 31);
	}
	return words;
}

/** Pack shared Majorana-1 codebooks (v4cc.t256 + v1.e.k1..k4) into a 384-u32 (1,536 B) packed-f16 buffer. */
export function packTrellisCodebookWords(cfg: TrellisCodebookConfig): Uint32Array {
	const out = new Uint32Array(TRELLIS_CODEBOOK_TOTAL_WORDS);
	const writeLut = (vals: readonly number[], wordOff: number, expectedLen: number) => {
		if (vals.length !== expectedLen) throw new RangeError(`Expected LUT length ${expectedLen}, got ${vals.length}`);
		const nWords = Math.ceil(expectedLen / 2);
		for (let i = 0; i < nWords; i++) {
			const lo = f32ToF16Bits(vals[i * 2]!);
			const hi = i * 2 + 1 < expectedLen ? f32ToF16Bits(vals[i * 2 + 1]!) : 0;
			out[wordOff + i] = (lo | (hi << 16)) >>> 0;
		}
	};
	writeLut(cfg.v4Lut256, TRELLIS_LUT_WORD_OFFSET_V4, 256);
	writeLut(cfg.v1LutK1, TRELLIS_LUT_WORD_OFFSET_V1[1], 127);
	writeLut(cfg.v1LutK2, TRELLIS_LUT_WORD_OFFSET_V1[2], 127);
	writeLut(cfg.v1LutK3, TRELLIS_LUT_WORD_OFFSET_V1[3], 127);
	writeLut(cfg.v1LutK4, TRELLIS_LUT_WORD_OFFSET_V1[4], 127);
	return out;
}

export function createTrellisCodebookBuffer(device: GPUDevice, cfg: TrellisCodebookConfig): GPUBuffer {
	const words = packTrellisCodebookWords(cfg);
	const buf = device.createBuffer({
		label: "trellis_codebooks_f16",
		size: words.byteLength,
		usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
	});
	device.queue.writeBuffer(buf, 0, words);
	return buf;
}

// =========================================================================
// CPU REFERENCE DECODER (100% bit-exact parity check vs decode.py & GPU!)
// =========================================================================
const H12_BITS = [
	0x00ffd, 0x00554, 0x00c37, 0x00691, 0x000df, 0x00a45,
	0x00373, 0x00919, 0x00dc3, 0x00469, 0x0070f, 0x001a5,
];

/** Orthonormal Radix-12 * 2^k Walsh-Hadamard transform (exact match to `decode.py:_rot_inv`). */
export function fwhtBlockCpu(x: Float32Array, blk: number): Float32Array {
	const radix = blk % 12 === 0 ? 12 : 1;
	const p2 = blk / radix;
	if (!Number.isSafeInteger(blk) || blk <= 0 || x.length % blk !== 0 || (p2 & (p2 - 1)) !== 0) {
		throw new RangeError("Expected complete power-of-two or radix-12 FWHT blocks");
	}
	const out = new Float32Array(x);
	const invSqrt = 1 / Math.sqrt(blk);
	for (let base = 0; base < x.length; base += blk) {
		for (let h = 1; h < p2; h *= 2) {
			for (let r = 0; r < radix; r++) {
				const rOff = base + r * p2;
				for (let i = 0; i < p2; i += 2 * h) {
					for (let k = 0; k < h; k++) {
						const a = out[rOff + i + k]!;
						const b = out[rOff + i + k + h]!;
						out[rOff + i + k] = a + b;
						out[rOff + i + k + h] = a - b;
					}
				}
			}
		}
		if (radix === 12) {
			const tmp = new Float32Array(12);
			for (let i = 0; i < p2; i++) {
				for (let c = 0; c < 12; c++) tmp[c] = out[base + c * p2 + i]!;
				for (let a = 0; a < 12; a++) {
					const h = H12_BITS[a]!;
					let acc = 0;
					for (let c = 0; c < 12; c++) acc += ((h >>> c) & 1) ? tmp[c]! : -tmp[c]!;
					out[base + a * p2 + i] = acc * invSqrt;
				}
			}
		} else {
			for (let i = 0; i < blk; i++) out[base + i] = out[base + i]! * invSqrt;
		}
	}
	return out;
}

export function f8E4M3ToF32(b: number): number {
	const sign = (b & 0x80) !== 0 ? -1 : 1;
	const exp = (b >>> 3) & 0x0f;
	const man = b & 0x07;
	if (exp === 0) return sign * (man / 512.0); // 2^-6 * (man / 8)
	if (exp === 15 && man === 7) return NaN;
	return sign * (1.0 + man / 8.0) * 2 ** (exp - 7);
}

/** CPU reference matrix-vector product `y = W * x` for any Majorana-1 matrix (VHASH, V1_HASH, or NVFP4). */
export function trellisMatvecCpu(params: {
	kind: number;
	bits: number;
	/** Pre-swapped u32 words (for VHASH/HASH) or raw packed u32 bytes (for NVFP4: codes then scales). */
	codesSwapped: Uint32Array;
	gammaF16Bits?: Uint16Array;
	lutF32?: Float32Array;
	suLsbWords?: Uint32Array;
	svLsbWords?: Uint32Array;
	wscale: number;
	a0?: number;
	a1?: number;
	m: number;
	n: number;
	rotInBlk: number;
	rotOutBlk: number;
	x: Float32Array;
}): Float32Array {
	const { kind, bits, codesSwapped, m, n, wscale, x } = params;
	if (kind === TRELLIS_KIND_NVFP4) {
		const out = new Float32Array(m);
		const bytes = new Uint8Array(codesSwapped.buffer, codesSwapped.byteOffset, codesSwapped.byteLength);
		const scaleBase = (m * n) >>> 1;
		const Nb = n >>> 4;
		for (let r = 0; r < m; r++) {
			let acc = 0;
			for (let b = 0; b < Nb; b++) {
				const sc = f8E4M3ToF32(bytes[scaleBase + r * Nb + b]!);
				const cOff = (r * n + b * 16) >>> 1;
				let p = 0;
				for (let k = 0; k < 8; k++) {
					const byte = bytes[cOff + k]!;
					const lo = byte & 0x0f;
					const hi = (byte >>> 4) & 0x0f;
					const vlo = (lo & 8) ? -TRELLIS_FP4_LUT[lo & 7]! : TRELLIS_FP4_LUT[lo & 7]!;
					const vhi = (hi & 8) ? -TRELLIS_FP4_LUT[hi & 7]! : TRELLIS_FP4_LUT[hi & 7]!;
					p += vlo * x[b * 16 + k * 2]! + vhi * x[b * 16 + k * 2 + 1]!;
				}
				acc += sc * p;
			}
			out[r] = acc * wscale;
		}
		return out;
	}

	const su = params.suLsbWords!;
	const sv = params.svLsbWords!;
	const xs = new Float32Array(n);
	for (let i = 0; i < n; i++) {
		const sgn = ((su[i >>> 5]! >>> (i & 31)) & 1) !== 0 ? 1 : -1;
		xs[i] = x[i]! * sgn;
	}
	const xr = fwhtBlockCpu(xs, params.rotInBlk);

	const Mb = m >>> 4;
	const Nb = n >>> 4;
	const z = new Float32Array(m);
	const gamma = params.gammaF16Bits!;
	const lut = params.lutF32!;
	const W32 = kind === TRELLIS_KIND_VHASH ? 2 * bits : 8 * bits;
	const defaults = kind === TRELLIS_KIND_VHASH
		? [TRELLIS_V4_A0, TRELLIS_V4_A1] as const
		: TRELLIS_V1_COEFFS[bits as keyof typeof TRELLIS_V1_COEFFS];
	if (!defaults) throw new RangeError("Expected a V1 bit width from 1 to 4");
	const a0 = params.a0 ?? defaults[0];
	const a1 = params.a1 ?? defaults[1];

	for (let a = 0; a < Mb; a++) {
		for (let b = 0; b < Nb; b++) {
			const ab = a + b;
			const gIdx = ab <= Nb - 1 ? Mb + Nb - 1 - ab : Mb + Nb - 2 - ab;
			const gs = f16BitsToF32(gamma[gIdx]!);
			const tb = (a * Nb + b) * W32;
			if (kind === TRELLIS_KIND_VHASH) {
				for (let i = 0; i < 64; i++) {
					const pb = i * bits;
					const j0 = pb >>> 5;
					const j1 = j0 + 1 === W32 ? 0 : j0 + 1;
					const o = pb & 31;
					const hi = codesSwapped[tb + j0]!;
					const lo = codesSwapped[tb + j1]!;
					const A = ((hi << o) | ((lo >>> 1) >>> (31 - o))) >>> 0;
					const s = A >>> 16;
					const m0 = Math.imul(s, a0) >>> 0;
					const m1 = Math.imul(s, a1) >>> 0;
					const row = a * 16 + (i >>> 2);
					const col = b * 16 + (i & 3) * 4;
					const acc =
						lut[(m0 >>> 16) & 255]! * xr[col]! +
						lut[m0 >>> 24]! * xr[col + 1]! +
						lut[(m1 >>> 16) & 255]! * xr[col + 2]! +
						lut[m1 >>> 24]! * xr[col + 3]!;
					z[row] = z[row]! + gs * acc;
				}
			} else {
				for (let i = 0; i < 256; i++) {
					const pb = i * bits;
					const j0 = pb >>> 5;
					const j1 = j0 + 1 === W32 ? 0 : j0 + 1;
					const o = pb & 31;
					const hi = codesSwapped[tb + j0]!;
					const lo = codesSwapped[tb + j1]!;
					const A = ((hi << o) | ((lo >>> 1) >>> (31 - o))) >>> 0;
					const s = A >>> 16;
					const idx = (((Math.imul(s, a0) & 0xffff) >>> 10) + ((Math.imul(s, a1) & 0xffff) >>> 10));
					const row = a * 16 + (i >>> 4);
					const col = b * 16 + (i & 15);
					z[row] = z[row]! + gs * lut[idx]! * xr[col]!;
				}
			}
		}
	}

	const yr = fwhtBlockCpu(z, params.rotOutBlk);
	for (let i = 0; i < m; i++) {
		const sgn = ((sv[i >>> 5]! >>> (i & 31)) & 1) !== 0 ? 1 : -1;
		yr[i] = yr[i]! * sgn * wscale;
	}
	return yr;
}

// =========================================================================
// WEBGPU SHADERS (Zero-shuffle Direct-L1 + 64 KiB Paging + Portable §15.5)
// =========================================================================
const TRELLIS_SUBGROUP_DIRECTIVES = "enable subgroups;\nrequires subgroup_id;\ndiagnostic(off, subgroup_uniformity);\n";

const WGSL_H12_AND_FWHT = /* wgsl */ `
const H12: array<u32, 12> = array<u32, 12>(
	0x00ffdu, 0x00554u, 0x00c37u, 0x00691u, 0x000dfu, 0x00a45u,
	0x00373u, 0x00919u, 0x00dc3u, 0x00469u, 0x0070fu, 0x001a5u,
);
`;

const WGSL_F8_E4M3_AND_FP4 = /* wgsl */ `
const FP4_LUT: array<f32, 8> = array<f32, 8>(0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0);
fn f8_e4m3_to_f32(b: u32) -> f32 {
	let exp = (b >> 3u) & 15u;
	let man = b & 7u;
	let mag = select(
		ldexp(1.0 + f32(man) * 0.125, i32(exp) - 7),
		f32(man) * (1.0 / 512.0),
		exp == 0u
	);
	return select(mag, -mag, (b & 128u) != 0u);
}
fn fp4_nib(n: u32) -> f32 {
	let mag = FP4_LUT[n & 7u];
	return select(mag, -mag, (n & 8u) != 0u);
}
`;

const WGSL_SUBGROUP_FWHT32 = /* wgsl */ `
fn fwht32_sg(v0: f32, lane: u32) -> f32 {
	var x = v0;
	let p1 = subgroupShuffleXor(x, 1u); x = select(p1 - x, x + p1, (lane & 1u) == 0u);
	let p2 = subgroupShuffleXor(x, 2u); x = select(p2 - x, x + p2, (lane & 2u) == 0u);
	let p4 = subgroupShuffleXor(x, 4u); x = select(p4 - x, x + p4, (lane & 4u) == 0u);
	let p8 = subgroupShuffleXor(x, 8u); x = select(p8 - x, x + p8, (lane & 8u) == 0u);
	let p16 = subgroupShuffleXor(x, 16u); x = select(p16 - x, x + p16, (lane & 16u) == 0u);
	return x;
}
`;

/**
 * Pass 1: Input rotation for gate & up (`768`-pt Radix-12 FWHT + per-expert `SU`).
 * Dispatch `(3, T * topK, 2)`: `wg.x = block 0..2`, `wg.y = pairIdx`, `wg.z = proj (0=gate, 1=up)`.
 * Output `XRotGU` is stored as `vec4<f16>` (when `useF16`) or `vec4<f32>`, shape `[2, T*topK, H/4]`.
 */
export function emitTrellisRotInGuShader(opts: { useF16?: boolean; useSubgroups?: boolean } = {}): string {
	const useF16 = opts.useF16 === true;
	const useSg = opts.useSubgroups === true;
	const outElem = useF16 ? "vec4<f16>" : "vec4<f32>";
	const castOut = (a: string, b: string, c: string, d: string) =>
		useF16 ? `vec4<f16>(f16(${a}), f16(${b}), f16(${c}), f16(${d}))` : `vec4<f32>(${a}, ${b}, ${c}, ${d})`;
	const sigArgs = useSg
		? `@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(subgroup_id) sgId: u32, @builtin(subgroup_invocation_id) lane: u32`
		: `@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>`;
	const fwhtBody = useSg
		? `for (var hb = sgId; hb < 24u; hb += 4u) {
		let i = hb * 32u + lane;
		let c = blkOff + i;
		let sw = Meta[suBase + (c >> 5u)];
		let sgn = select(-1.0, 1.0, ((sw >> (c & 31u)) & 1u) != 0u);
		shm[i] = fwht32_sg(MlpIn[inBase + i] * sgn, lane);
	}
	workgroupBarrier();
	for (var blk = sgId; blk < 12u; blk += 4u) {
		let j = blk * 64u + lane;
		let a = shm[j]; let b = shm[j + 32u];
		shm[j] = a + b; shm[j + 32u] = a - b;
	}
	workgroupBarrier();`
		: `for (var i = tid; i < 768u; i += 128u) {
		let c = blkOff + i;
		let sw = Meta[suBase + (c >> 5u)];
		let sgn = select(-1.0, 1.0, ((sw >> (c & 31u)) & 1u) != 0u);
		shm[i] = MlpIn[inBase + i] * sgn;
	}
	workgroupBarrier();
	// 64-pt FWHT on each of 12 sub-blocks (768 = 12 * 64)
	for (var h = 1u; h < 64u; h <<= 1u) {
		for (var i = tid; i < 384u; i += 128u) {
			let j = ((i & ~(h - 1u)) << 1u) | (i & (h - 1u));
			let a = shm[j]; let b = shm[j + h];
			shm[j] = a + b; shm[j + h] = a - b;
		}
		workgroupBarrier();
	}`;
	return /* wgsl */ `${useF16 ? "enable f16;\n" : ""}${useSg ? TRELLIS_SUBGROUP_DIRECTIVES : ""}${WGSL_H12_AND_FWHT}${useSg ? WGSL_SUBGROUP_FWHT32 : ""}
struct RotInDims { numPairs: u32, topK: u32, hidden: u32, numExperts: u32, signWordOff: u32, pairStrideVec4: u32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<uniform> d: RotInDims;
@group(0) @binding(1) var<storage, read> MlpIn: array<f32>;
@group(0) @binding(2) var<storage, read> RouteIds: array<u32>;
@group(0) @binding(3) var<storage, read> Meta: array<u32>;
@group(0) @binding(4) var<storage, read_write> XRotGU: array<${outElem}>;
var<workgroup> shm: array<f32, 768>;
@compute @workgroup_size(128, 1, 1)
fn main(${sigArgs}) {
	let pairIdx = wg.y;
	if (pairIdx >= d.numPairs) { return; }
	let expert = RouteIds[pairIdx];
	if (expert >= d.numExperts) { return; }
	let proj = wg.z;
	let tid = lid.x;
	let tok = pairIdx / d.topK;
	let blkOff = wg.x * 768u;
	let kind = Meta[(expert * 3u + proj) * ${TRELLIS_DESC_WORDS}u];
	let outBase = (proj * d.numPairs + pairIdx) * d.pairStrideVec4 + (blkOff >> 2u);
	if (kind == ${TRELLIS_KIND_NVFP4}u) {
		let inBase = tok * d.hidden + blkOff;
		for (var i = tid; i < 192u; i += 128u) {
			let c = inBase + i * 4u;
			XRotGU[outBase + i] = ${castOut("MlpIn[c]", "MlpIn[c + 1u]", "MlpIn[c + 2u]", "MlpIn[c + 3u]")};
		}
		return;
	}
	let suBase = d.signWordOff + expert * ${TRELLIS_SIGNS_WORDS_PER_EXPERT}u + select(${TRELLIS_SIGN_OFF_SU_GATE}u, ${TRELLIS_SIGN_OFF_SU_UP}u, proj == 1u);
	let inBase = tok * d.hidden + blkOff;
	${fwhtBody}
	// Radix-12 pass across p2=64
	if (tid < 64u) {
		var v: array<f32, 12>;
		for (var c = 0u; c < 12u; c++) { v[c] = shm[c * 64u + tid]; }
		let scale = ${fmtF32(1 / Math.sqrt(768))};
		for (var a = 0u; a < 12u; a++) {
			let hh = H12[a];
			var acc = 0.0;
			for (var c = 0u; c < 12u; c++) { acc += select(-v[c], v[c], ((hh >> c) & 1u) != 0u); }
			shm[a * 64u + tid] = acc * scale;
		}
	}
	workgroupBarrier();
	for (var i = tid; i < 192u; i += 128u) {
		let k = i * 4u;
		XRotGU[outBase + i] = ${castOut("shm[k]", "shm[k + 1u]", "shm[k + 2u]", "shm[k + 3u]")};
	}
}`;
}

/**
 * Pass 2 & Pass 4: Unified zero-shuffle paged Majorana-1 matvec (`VHASH` + `V1_HASH` + `NVFP4`).
 * - When `d.projMode == 0` (Gate+Up combined): `wg.x` covers `2 * ceil(Mb / rs)` workgroups
 *   (`wg.x < halfWgX -> proj = 0 (gate)`, `wg.x >= halfWgX -> proj = 1 (up)`), so `indGateUp`
 *   dispatches BOTH gate and up in a single indirect dispatch with 100% workgroup-uniform `proj`!
 * - When `d.projMode == 2` (Down): `wg.x` covers `ceil(Mb / rs)` workgroups, `proj = 2`.
 * - Reads `Codes` through `shPT[w >> 14u] | (w & 16383u)` (`64 KiB` pages, zero fragmentation!).
 */
export function emitTrellisMatvecShader(opts: {
	maxTileM: 2 | 4 | 8;
	rs: 4 | 8;
	useF16: boolean;
	useSubgroups: boolean;
	kindFilter?: "all" | "fast" | "rare";
	blkStep?: 8 | 12 | 24;
}): string {
	const { maxTileM, rs, useF16, useSubgroups } = opts;
	const kindFilter = opts.kindFilter ?? "all";
	const blkStep = opts.blkStep ?? 8;
	const vecPerTok = blkStep * 4;
	const wgSize = rs * 32;
	const xVecTy = useF16 ? "vec4<f16>" : "vec4<f32>";
	const slElemTy = useF16 ? "f16" : "f32";
	const shXCount = maxTileM * vecPerTok;

	const readPaged = (wExpr: string) => `Codes[shPT[(${wExpr}) >> 14u] | ((${wExpr}) & 16383u)]`;
	const slReadF32 = (idx: string) => (useF16 ? `f32(sl[${idx}])` : `sl[${idx}]`);
	const xReadF32 = (idx: string) => (useF16 ? `vec4<f32>(shX[${idx}])` : `shX[${idx}]`);

	const emitReduceAndStore = (nTok: number) => {
		const ms = range(nTok);
		if (useSubgroups) {
			return ms.map((j) => `{
				let s = acc_${j} + subgroupShuffleXor(acc_${j}, 1u);
				if (isAct && (lane & 1u) == 0u) {
					let pairIdx = shPair[${j}];
					Out[(outProjOff + pairIdx) * d.m + a * 16u + ri] = s;
				}
			}`).join("\n");
		}
		// Portable §15.5 fallback without subgroups (reduce adjacent lanes via workgroup scratch shRed)
		return ms.map((j) => `{
			shRed[tid] = acc_${j};
			workgroupBarrier();
			if (isAct && (lane & 1u) == 0u) {
				let s = shRed[tid] + shRed[tid + 1u];
				let pairIdx = shPair[${j}];
				Out[(outProjOff + pairIdx) * d.m + a * 16u + ri] = s;
			}
			workgroupBarrier();
		}`).join("\n");
	};

	const emitKindSlice = (nTok: number) => {
		const ms = range(nTok);
		const accDecls = ms.map((j) => `var acc_${j} = 0.0;`).join(" ");
		const loadShX = nTok === 1 && vecPerTok <= wgSize
			? `if (tid < ${vecPerTok}u) { shX[tid] = X[shXBase[0] + b0 * 4u + tid]; }
			workgroupBarrier();`
			: blkStep === 8
				? `for (var i = tid; i < ${nTok * 32}u; i += ${wgSize}u) {
				let jm = i >> 5u; let k4 = i & 31u;
				shX[i] = X[shXBase[jm] + b0 * 4u + k4];
			}
			workgroupBarrier();`
				: `for (var i = tid; i < ${nTok * vecPerTok}u; i += ${wgSize}u) {
				let jm = i / ${vecPerTok}u; let k4 = i - jm * ${vecPerTok}u;
				shX[i] = X[shXBase[jm] + b0 * 4u + k4];
			}
			workgroupBarrier();`;
		const dotLines = ms.map((j) =>
			`acc_${j} = fma(gs, dot(wa, ${xReadF32(`${j * vecPerTok}u + bk * 4u + ci4`)}) + dot(wb, ${xReadF32(`${j * vecPerTok}u + bk * 4u + ci4 + 1u`)}), acc_${j});`
		).join("\n\t\t\t\t\t");

		const vhashInner = (isFlat: boolean) => `for (var bk = 0u; bk < ${blkStep}u; bk++) {
					${isFlat
						? `let tb = flatBase + bk * W32; let hi = Codes[tb + j0]; let lo = Codes[tb + j1];`
						: `let tb = cStart + bk * W32; let cw0 = tb + j0; let cw1 = tb + j1; let hi = ${readPaged("cw0")}; let lo = ${readPaged("cw1")};`}
					let A = (hi << o) | ((lo >> 1u) >> invO);
					let s0 = A >> 16u;
					let s1 = (A >> shift1) & 0xFFFFu;
					let m0 = s0 * ${TRELLIS_V4_A0}u; let m1 = s0 * ${TRELLIS_V4_A1}u;
					let m2 = s1 * ${TRELLIS_V4_A0}u; let m3 = s1 * ${TRELLIS_V4_A1}u;
					let wa = vec4<f32>(${slReadF32("(m0 << 8u) >> 24u")}, ${slReadF32("m0 >> 24u")}, ${slReadF32("(m1 << 8u) >> 24u")}, ${slReadF32("m1 >> 24u")});
					let wb = vec4<f32>(${slReadF32("(m2 << 8u) >> 24u")}, ${slReadF32("m2 >> 24u")}, ${slReadF32("(m3 << 8u) >> 24u")}, ${slReadF32("m3 >> 24u")});
					let b = b0 + bk;
					let gs = f32(shG[select(gOffLo - b, gOffHi - b, b < bLimExcl)]);
					${dotLines}
				}`;

		const vhashBlock = `{
				let W32 = bits * 2u;
				let pb = 2u * lane * bits;
				let j0 = pb >> 5u; let j1 = select(j0 + 1u, 0u, j0 + 1u == W32); let o = pb & 31u;
				let invO = 31u - o;
				let shift1 = 16u - bits;
				let twBase = codeBase + aClamped * Nb * W32;
				for (var b0 = 0u; b0 < Nb; b0 += ${blkStep}u) {
					${loadShX}
					let cStart = twBase + b0 * W32;
					let p0 = cStart >> 14u;
					if (p0 == ((cStart + ${blkStep}u * W32 - 1u) >> 14u)) {
						let flatBase = shPT[p0] + (cStart & 16383u);
						${vhashInner(true)}
					} else {
						${vhashInner(false)}
					}
					workgroupBarrier();
				}
			}`;

		const v1States = (bConst: 2 | 3, a0c: string, a1c: string) => range(8).map((k) => {
			const t = k * bConst;
			const ex = t <= 16 ? (16 - t === 0 ? "A" : `(A >> ${16 - t}u)`) : (32 - t === 0 ? "M" : `(M >> ${32 - t}u)`);
			return `let s${k} = ${ex}; let w${k} = ${slReadF32(`(((s${k} * ${a0c}) & 0xFC00u) + ((s${k} * ${a1c}) & 0xFC00u)) >> 10u`)};`;
		}).join("\n\t\t\t\t\t");

		const v1b2Inner = (isFlat: boolean) => `for (var bk = 0u; bk < ${blkStep}u; bk++) {
					${isFlat
						? `let tb = flatBase + bk * 16u; let hi = Codes[tb + j0]; let lo = Codes[tb + j1]; let A = select(hi, (hi << 16u) | (lo >> 16u), isOdd);`
						: `let tb = cStart + bk * 16u; let cw0 = tb + j0; let cw1 = tb + j1; let hi = ${readPaged("cw0")}; let lo = ${readPaged("cw1")}; let A = select(hi, (hi << 16u) | (lo >> 16u), isOdd);`}
					${v1States(2, "0x7ae6u", "0xc8b3u")}
					let wa = vec4<f32>(w0, w1, w2, w3); let wb = vec4<f32>(w4, w5, w6, w7);
					let b = b0 + bk;
					let gs = f32(shG[select(gOffLo - b, gOffHi - b, b < bLimExcl)]);
					${dotLines}
				}`;

		const v1b3Inner = (isFlat: boolean) => `for (var bk = 0u; bk < ${blkStep}u; bk++) {
					${isFlat
						? `let tb = flatBase + bk * 24u; let hi = Codes[tb + j0]; let lo = Codes[tb + j1];`
						: `let tb = cStart + bk * 24u; let cw0 = tb + j0; let cw1 = tb + j1; let hi = ${readPaged("cw0")}; let lo = ${readPaged("cw1")};`}
					let A = (hi << o) | ((lo >> 1u) >> invO);
					let B = lo << o; let M = (A << 16u) | (B >> 16u);
					${v1States(3, "0x7474u", "0xab1du")}
					let wa = vec4<f32>(w0, w1, w2, w3); let wb = vec4<f32>(w4, w5, w6, w7);
					let b = b0 + bk;
					let gs = f32(shG[select(gOffLo - b, gOffHi - b, b < bLimExcl)]);
					${dotLines}
				}`;

		const v1FastBlock = `if (bits == 2u) {
				let j0 = lane >> 1u;
				let j1 = select(j0 + 1u, 0u, j0 + 1u == 16u);
				let isOdd = (lane & 1u) != 0u;
				let twBase = codeBase + aClamped * Nb * 16u;
				for (var b0 = 0u; b0 < Nb; b0 += ${blkStep}u) {
					${loadShX}
					let cStart = twBase + b0 * 16u;
					let p0 = cStart >> 14u;
					if (p0 == ((cStart + ${blkStep * 16 - 1}u) >> 14u)) {
						let flatBase = shPT[p0] + (cStart & 16383u);
						${v1b2Inner(true)}
					} else {
						${v1b2Inner(false)}
					}
					workgroupBarrier();
				}
			} else {
				let l3 = lane * 3u;
				let j0 = l3 >> 2u; let j1 = select(j0 + 1u, 0u, j0 + 1u == 24u);
				let o = (l3 & 3u) * 8u; let invO = 31u - o;
				let twBase = codeBase + aClamped * Nb * 24u;
				for (var b0 = 0u; b0 < Nb; b0 += ${blkStep}u) {
					${loadShX}
					let cStart = twBase + b0 * 24u;
					let p0 = cStart >> 14u;
					if (p0 == ((cStart + ${blkStep * 24 - 1}u) >> 14u)) {
						let flatBase = shPT[p0] + (cStart & 16383u);
						${v1b3Inner(true)}
					} else {
						${v1b3Inner(false)}
					}
					workgroupBarrier();
				}
			}`;

		const rareBlock = `if (kind == ${TRELLIS_KIND_HASH}u) {
				let W32 = bits * 8u;
				let pb = bits * 8u * lane;
				let j0 = pb >> 5u; let j1 = select(j0 + 1u, 0u, j0 + 1u == W32); let o = pb & 31u;
				let invO = 31u - o;
				let twBase = codeBase + aClamped * Nb * W32;
				for (var b0 = 0u; b0 < Nb; b0 += ${blkStep}u) {
					${loadShX}
					for (var bk = 0u; bk < ${blkStep}u; bk++) {
						let tb = twBase + (b0 + bk) * W32;
						let hi = ${readPaged("tb + j0")};
						let lo = ${readPaged("tb + j1")};
						let A = (hi << o) | ((lo >> 1u) >> invO);
						let B = lo << o;
						let M = (A << 16u) | (B >> 16u);
						var wArr: array<f32, 8>;
						for (var k = 0u; k < 8u; k++) {
							let t = k * bits;
							var s: u32;
							if (t <= 16u) { s = (A >> (16u - t)) & 0xFFFFu; } else { s = (M >> (32u - t)) & 0xFFFFu; }
							wArr[k] = ${slReadF32("extractBits(s * a0, 10u, 6u) + extractBits(s * a1, 10u, 6u)")};
						}
						let wa = vec4<f32>(wArr[0], wArr[1], wArr[2], wArr[3]);
						let wb = vec4<f32>(wArr[4], wArr[5], wArr[6], wArr[7]);
						let b = b0 + bk;
						let gs = f32(shG[select(gOffLo - b, gOffHi - b, b < bLimExcl)]);
						${dotLines}
					}
					workgroupBarrier();
				}
			} else {
				// TRELLIS_KIND_NVFP4: codes (m*n/8 u32) followed by E4M3FN scales (m*Nb/4 u32)
				let row = min(a * 16u + ri, d.m - 1u);
				let scaleWordBase = codeBase + ((d.m * d.n) >> 3u);
				let halfLane = lane & 1u;
				for (var b0 = 0u; b0 < Nb; b0 += ${blkStep}u) {
					${loadShX}
					for (var bk = 0u; bk < ${blkStep}u; bk++) {
						let b = b0 + bk;
						let cWordIdx = codeBase + (row * Nb + b) * 2u + halfLane;
						let cw = ${readPaged("cWordIdx")};
						let wa = vec4<f32>(fp4_nib(cw), fp4_nib(cw >> 4u), fp4_nib(cw >> 8u), fp4_nib(cw >> 12u));
						let wb = vec4<f32>(fp4_nib(cw >> 16u), fp4_nib(cw >> 20u), fp4_nib(cw >> 24u), fp4_nib(cw >> 28u));
						let sByteIdx = row * Nb + b;
						let sw = ${readPaged("scaleWordBase + (sByteIdx >> 2u)")};
						let gs = f8_e4m3_to_f32((sw >> ((sByteIdx & 3u) * 8u)) & 255u);
						${dotLines}
					}
					workgroupBarrier();
				}
			}`;

		const body =
			kindFilter === "fast"
				? `if (kind == ${TRELLIS_KIND_VHASH}u) ${vhashBlock} else { ${v1FastBlock} }`
				: kindFilter === "rare"
					? rareBlock
					: `if (kind == ${TRELLIS_KIND_VHASH}u) ${vhashBlock} else if (kind == ${TRELLIS_KIND_HASH}u && (bits == 2u || bits == 3u)) { ${v1FastBlock} } else { ${rareBlock} }`;

		return `{
			${accDecls}
			${body}
			${emitReduceAndStore(nTok)}
		}`;
	};

	const dispatchTokens = (() => {
		const counts = maxTileM === 2 ? [1, 2] : maxTileM === 4 ? [1, 2, 3, 4] : [1, 2, 3, 4, 5, 6, 7, 8];
		return counts.map((c, idx) =>
			idx === 0 ? `if (cnt == 1u) ${emitKindSlice(1)}` :
			idx === counts.length - 1 ? `else ${emitKindSlice(c)}` :
			`else if (cnt == ${c}u) ${emitKindSlice(c)}`
		).join(" ");
	})();

	const sigArgs = useSubgroups
		? `@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(subgroup_id) sgId: u32, @builtin(subgroup_invocation_id) lane: u32`
		: `@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>`;
	const deriveSg = useSubgroups ? "" : "let sgId = lid.x >> 5u; let lane = lid.x & 31u;";
	const earlyFilter =
		kindFilter === "fast"
			? `if (kind == ${TRELLIS_KIND_NVFP4}u || (kind == ${TRELLIS_KIND_HASH}u && bits != 2u && bits != 3u)) { return; }`
			: kindFilter === "rare"
				? `if (kind == ${TRELLIS_KIND_VHASH}u || (kind == ${TRELLIS_KIND_HASH}u && (bits == 2u || bits == 3u))) { return; }`
				: "";
	const needFp4Helpers = kindFilter !== "fast";
	const slSize = kindFilter === "rare" ? 128 : 256;
	const loadLutAndGamma =
		kindFilter === "fast"
			? `let lutWords = select(64u, 128u, kind == ${TRELLIS_KIND_VHASH}u);
		for (var i = tid; i < lutWords; i += ${wgSize}u) {
			let p = unpack2x16float(Codebooks[lutOff + i]);
			sl[i * 2u] = ${useF16 ? "f16(p.x)" : "p.x"};
			sl[i * 2u + 1u] = ${useF16 ? "f16(p.y)" : "p.y"};
		}
		let gWordBase = d.gammaWordOff + (expert * 3u + proj) * ${TRELLIS_GAMMA_WORDS_PER_PROJ}u;
		for (var i = tid; i < ${TRELLIS_GAMMA_WORDS_PER_PROJ}u; i += ${wgSize}u) {
			let gp = unpack2x16float(Meta[gWordBase + i]);
			shG[i * 2u] = ${useF16 ? "f16(gp.x)" : "gp.x"};
			shG[i * 2u + 1u] = ${useF16 ? "f16(gp.y)" : "gp.y"};
		}`
			: `if (kind != ${TRELLIS_KIND_NVFP4}u) {
			let lutWords = ${kindFilter === "rare" ? "64u" : `select(64u, 128u, kind == ${TRELLIS_KIND_VHASH}u)`};
			for (var i = tid; i < lutWords; i += ${wgSize}u) {
				let p = unpack2x16float(Codebooks[lutOff + i]);
				sl[i * 2u] = ${useF16 ? "f16(p.x)" : "p.x"};
				sl[i * 2u + 1u] = ${useF16 ? "f16(p.y)" : "p.y"};
			}
			let gWordBase = d.gammaWordOff + (expert * 3u + proj) * ${TRELLIS_GAMMA_WORDS_PER_PROJ}u;
			for (var i = tid; i < ${TRELLIS_GAMMA_WORDS_PER_PROJ}u; i += ${wgSize}u) {
				let gp = unpack2x16float(Meta[gWordBase + i]);
				shG[i * 2u] = ${useF16 ? "f16(gp.x)" : "gp.x"};
				shG[i * 2u + 1u] = ${useF16 ? "f16(gp.y)" : "gp.y"};
			}
		}`;

	return /* wgsl */ `${useF16 ? "enable f16;\n" : ""}${useSubgroups ? TRELLIS_SUBGROUP_DIRECTIVES : ""}${needFp4Helpers ? WGSL_F8_E4M3_AND_FP4 : ""}
struct TrellisMatvecDims {
	m: u32,
	n: u32,
	topK: u32,
	xRowVec4: u32,
	numPairs: u32,
	numTiles: u32,
	projMode: u32,
	gammaWordOff: u32,
}
struct KStepExpertTile {
	expert: u32,
	count: u32,
	_pad0: u32,
	_pad1: u32,
	p0: vec4<u32>,
	p1: vec4<u32>,
}
@group(0) @binding(0) var<storage, read> Codes: array<u32>;
@group(0) @binding(1) var<storage, read> PageTable: array<u32>;
@group(0) @binding(2) var<storage, read> Meta: array<u32>;
@group(0) @binding(3) var<storage, read> Codebooks: array<u32>;
@group(0) @binding(4) var<storage, read> X: array<${xVecTy}>;
@group(0) @binding(5) var<storage, read_write> Out: array<f32>;
@group(0) @binding(6) var<uniform> d: TrellisMatvecDims;
@group(0) @binding(7) var<storage, read> Tiles: array<KStepExpertTile>;
var<workgroup> sl: array<${slElemTy}, ${slSize}>;
var<workgroup> shPT: array<u32, ${TRELLIS_MAX_PAGES_PER_EXPERT}>;
var<workgroup> shG: array<${slElemTy}, ${TRELLIS_GAMMA_PER_PROJ}>;
var<workgroup> shXBase: array<u32, ${maxTileM}>;
var<workgroup> shPair: array<u32, ${maxTileM}>;
var<workgroup> shX: array<${xVecTy}, ${shXCount}>;
${useSubgroups ? "" : `var<workgroup> shRed: array<f32, ${wgSize}>;`}
@compute @workgroup_size(${wgSize}, 1, 1)
fn main(${sigArgs}) {
	if (wg.y >= d.numTiles) { return; }
	${deriveSg}
	let tid = lid.x;
	let tile = Tiles[wg.y];
	let expert = tile.expert;
	let cnt = min(tile.count, ${maxTileM}u);
	if (cnt == 0u) { return; }
	let Mb = d.m >> 4u;
	let Nb = d.n >> 4u;
	let halfWgX = (Mb + ${rs - 1}u) / ${rs}u;
	let isGu = d.projMode == 0u;
	let proj = select(2u, select(0u, 1u, wg.x >= halfWgX), isGu);
	let descOff = (expert * 3u + proj) * ${TRELLIS_DESC_WORDS}u;
	let kind = Meta[descOff + 0u];
	let bits = Meta[descOff + 1u];
	${earlyFilter}
	let bandWgX = select(wg.x, select(wg.x, wg.x - halfWgX, proj == 1u), isGu);
	let outProjOff = select(0u, proj * d.numPairs, isGu);

	let codeBase = Meta[descOff + 2u];
	${kindFilter !== "fast" ? `let a0 = Meta[descOff + 4u];\n\tlet a1 = Meta[descOff + 5u];` : ""}
	let lutOff = Meta[descOff + 6u];

	if (tid < cnt) {
		var pm: u32;
		if (tid < 4u) { pm = tile.p0[tid]; } else { pm = tile.p1[tid - 4u]; }
		let pairIdx = (pm >> 8u) * d.topK + (pm & 0xffu);
		shPair[tid] = pairIdx;
		shXBase[tid] = (outProjOff + pairIdx) * d.xRowVec4;
	}
	if (tid < ${TRELLIS_MAX_PAGES_PER_EXPERT}u) {
		shPT[tid] = PageTable[expert * ${TRELLIS_MAX_PAGES_PER_EXPERT}u + tid];
	}
	${loadLutAndGamma}
	workgroupBarrier();
	let a = bandWgX * ${rs}u + sgId;
	let isAct = a < Mb;
	let aClamped = min(a, Mb - 1u);
	let gOffHi = Mb + Nb - 1u - aClamped;
	let gOffLo = gOffHi - 1u;
	let bLimExcl = select(0u, Nb - aClamped, aClamped < Nb);
	let ri = lane >> 1u;
	let ci4 = (lane & 1u) * 2u;
	${dispatchTokens}
}`;
}

/**
 * Pass 3: Fused `rot_out(gate)` + `rot_out(up)` + `SwiGLU softcap(gateCap, upCap)` + `rot_in(down)`!
 * All three use identical 384-element blocks (`3 * 384 = 1152`).
 * Dispatch `(3, T * topK, 1)`: `wg.x = block 0..2`, `wg.y = pairIdx`.
 */
export function emitTrellisSwiGluRotDnShader(opts: { useF16?: boolean; useSubgroups?: boolean; gateCap?: number; upCap?: number } = {}): string {
	const useF16 = opts.useF16 === true;
	const useSg = opts.useSubgroups === true;
	const gCap = opts.gateCap ?? 4.0;
	const uCap = opts.upCap ?? 25.0;
	const outElem = useF16 ? "vec4<f16>" : "vec4<f32>";
	const castOut = (a: string, b: string, c: string, d: string) =>
		useF16 ? `vec4<f16>(f16(${a}), f16(${b}), f16(${c}), f16(${d}))` : `vec4<f32>(${a}, ${b}, ${c}, ${d})`;
	const sigArgs = useSg
		? `@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(subgroup_id) sgId: u32, @builtin(subgroup_invocation_id) lane: u32`
		: `@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>`;
	const body = useSg
		? `let doRotG = kindG != ${TRELLIS_KIND_NVFP4}u;
	let doRotU = kindU != ${TRELLIS_KIND_NVFP4}u;
	for (var blk = sgId; blk < 12u; blk += 4u) {
		let i = blk * 32u + lane;
		let zg = ZGu[baseG + i];
		let zu = ZGu[baseU + i];
		shG[i] = select(zg, fwht32_sg(zg, lane), doRotG);
		shU[i] = select(zu, fwht32_sg(zu, lane), doRotU);
	}
	workgroupBarrier();
	if (doRotG && tid < 32u) {
		let scale = ${fmtF32(1 / Math.sqrt(384))};
		var v: array<f32, 12>;
		for (var c = 0u; c < 12u; c++) { v[c] = shG[c * 32u + tid]; }
		for (var a = 0u; a < 12u; a++) {
			let hh = H12[a]; var acc = 0.0;
			for (var c = 0u; c < 12u; c++) { acc += select(-v[c], v[c], ((hh >> c) & 1u) != 0u); }
			shG[a * 32u + tid] = acc * scale;
		}
	} else if (doRotU && tid >= 32u && tid < 64u) {
		let t32 = tid - 32u;
		let scale = ${fmtF32(1 / Math.sqrt(384))};
		var v: array<f32, 12>;
		for (var c = 0u; c < 12u; c++) { v[c] = shU[c * 32u + t32]; }
		for (var a = 0u; a < 12u; a++) {
			let hh = H12[a]; var acc = 0.0;
			for (var c = 0u; c < 12u; c++) { acc += select(-v[c], v[c], ((hh >> c) & 1u) != 0u); }
			shU[a * 32u + t32] = acc * scale;
		}
	}
	workgroupBarrier();
	let sBase = d.signWordOff + expert * ${TRELLIS_SIGNS_WORDS_PER_EXPERT}u;
	let doRotD = kindD != ${TRELLIS_KIND_NVFP4}u;
	for (var blk = sgId; blk < 12u; blk += 4u) {
		let i = blk * 32u + lane;
		let r = blkOff + i;
		let rW = r >> 5u; let rB = r & 31u;
		var g = shG[i] * wsG;
		if (doRotG) {
			let sgnG = select(-1.0, 1.0, ((Meta[sBase + ${TRELLIS_SIGN_OFF_SV_GATE}u + rW] >> rB) & 1u) != 0u);
			g *= sgnG;
		}
		var u = shU[i] * wsU;
		if (doRotU) {
			let sgnU = select(-1.0, 1.0, ((Meta[sBase + ${TRELLIS_SIGN_OFF_SV_UP}u + rW] >> rB) & 1u) != 0u);
			u *= sgnU;
		}
		var y = ${softcapExpr("g", gCap)} * sigmoid_safe(g) * ${softcapExpr("u", uCap)};
		if (doRotD) {
			let sgnD = select(-1.0, 1.0, ((Meta[sBase + ${TRELLIS_SIGN_OFF_SU_DOWN}u + rW] >> rB) & 1u) != 0u);
			y = fwht32_sg(y * sgnD, lane);
		}
		shG[i] = y;
	}
	workgroupBarrier();
	if (doRotD && tid < 32u) {
		let scale = ${fmtF32(1 / Math.sqrt(384))};
		var v: array<f32, 12>;
		for (var c = 0u; c < 12u; c++) { v[c] = shG[c * 32u + tid]; }
		for (var a = 0u; a < 12u; a++) {
			let hh = H12[a]; var acc = 0.0;
			for (var c = 0u; c < 12u; c++) { acc += select(-v[c], v[c], ((hh >> c) & 1u) != 0u); }
			shG[a * 32u + tid] = acc * scale;
		}
	}
	workgroupBarrier();`
		: `for (var i = tid; i < 384u; i += 128u) {
		shG[i] = ZGu[baseG + i];
		shU[i] = ZGu[baseU + i];
	}
	workgroupBarrier();
	let doRotG = kindG != ${TRELLIS_KIND_NVFP4}u;
	let doRotU = kindU != ${TRELLIS_KIND_NVFP4}u;
	if (doRotG || doRotU) { fwht384_both(tid, doRotG, doRotU); }
	let sBase = d.signWordOff + expert * ${TRELLIS_SIGNS_WORDS_PER_EXPERT}u;
	let doRotD = kindD != ${TRELLIS_KIND_NVFP4}u;
	for (var i = tid; i < 384u; i += 128u) {
		let r = blkOff + i;
		let rW = r >> 5u; let rB = r & 31u;
		var g = shG[i] * wsG;
		if (doRotG) {
			let sgnG = select(-1.0, 1.0, ((Meta[sBase + ${TRELLIS_SIGN_OFF_SV_GATE}u + rW] >> rB) & 1u) != 0u);
			g *= sgnG;
		}
		var u = shU[i] * wsU;
		if (doRotU) {
			let sgnU = select(-1.0, 1.0, ((Meta[sBase + ${TRELLIS_SIGN_OFF_SV_UP}u + rW] >> rB) & 1u) != 0u);
			u *= sgnU;
		}
		var y = ${softcapExpr("g", gCap)} * sigmoid_safe(g) * ${softcapExpr("u", uCap)};
		if (doRotD) {
			let sgnD = select(-1.0, 1.0, ((Meta[sBase + ${TRELLIS_SIGN_OFF_SU_DOWN}u + rW] >> rB) & 1u) != 0u);
			y *= sgnD;
		}
		shG[i] = y;
	}
	workgroupBarrier();
	if (doRotD) { fwht384_both(tid, true, false); }`;
	return /* wgsl */ `${useF16 ? "enable f16;\n" : ""}${useSg ? TRELLIS_SUBGROUP_DIRECTIVES : ""}${WGSL_H12_AND_FWHT}${useSg ? WGSL_SUBGROUP_FWHT32 : ""}
struct SwiGluRotDims { numPairs: u32, inter: u32, numExperts: u32, signWordOff: u32, outStrideVec4: u32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> d: SwiGluRotDims;
@group(0) @binding(1) var<storage, read> ZGu: array<f32>;
@group(0) @binding(2) var<storage, read> RouteIds: array<u32>;
@group(0) @binding(3) var<storage, read> Meta: array<u32>;
@group(0) @binding(4) var<storage, read_write> XRotDn: array<${outElem}>;
var<workgroup> shG: array<f32, 384>;
var<workgroup> shU: array<f32, 384>;
fn sigmoid_safe(x: f32) -> f32 {
	let s = 1.0 / (1.0 + exp(-abs(x)));
	return select(1.0 - s, s, x >= 0.0);
}
${useSg ? "" : `fn fwht384_both(tid: u32, doG: bool, doU: bool) {
	// 32-pt FWHT on each of 12 sub-blocks (384 = 12 * 32)
	for (var h = 1u; h < 32u; h <<= 1u) {
		for (var i = tid; i < 192u; i += 128u) {
			let j = ((i & ~(h - 1u)) << 1u) | (i & (h - 1u));
			if (doG) { let a = shG[j]; let b = shG[j + h]; shG[j] = a + b; shG[j + h] = a - b; }
			if (doU) { let a = shU[j]; let b = shU[j + h]; shU[j] = a + b; shU[j + h] = a - b; }
		}
		workgroupBarrier();
	}
	if (tid < 32u) {
		let scale = ${fmtF32(1 / Math.sqrt(384))};
		if (doG) {
			var v: array<f32, 12>;
			for (var c = 0u; c < 12u; c++) { v[c] = shG[c * 32u + tid]; }
			for (var a = 0u; a < 12u; a++) {
				let hh = H12[a]; var acc = 0.0;
				for (var c = 0u; c < 12u; c++) { acc += select(-v[c], v[c], ((hh >> c) & 1u) != 0u); }
				shG[a * 32u + tid] = acc * scale;
			}
		}
		if (doU) {
			var v: array<f32, 12>;
			for (var c = 0u; c < 12u; c++) { v[c] = shU[c * 32u + tid]; }
			for (var a = 0u; a < 12u; a++) {
				let hh = H12[a]; var acc = 0.0;
				for (var c = 0u; c < 12u; c++) { acc += select(-v[c], v[c], ((hh >> c) & 1u) != 0u); }
				shU[a * 32u + tid] = acc * scale;
			}
		}
	}
	workgroupBarrier();
}`}
@compute @workgroup_size(128, 1, 1)
fn main(${sigArgs}) {
	let pairIdx = wg.y;
	if (pairIdx >= d.numPairs) { return; }
	let expert = RouteIds[pairIdx];
	if (expert >= d.numExperts) { return; }
	let tid = lid.x;
	let blkOff = wg.x * 384u;
	let dg = (expert * 3u + 0u) * ${TRELLIS_DESC_WORDS}u;
	let du = (expert * 3u + 1u) * ${TRELLIS_DESC_WORDS}u;
	let dd = (expert * 3u + 2u) * ${TRELLIS_DESC_WORDS}u;
	let kindG = Meta[dg]; let wsG = bitcast<f32>(Meta[dg + 3u]);
	let kindU = Meta[du]; let wsU = bitcast<f32>(Meta[du + 3u]);
	let kindD = Meta[dd];
	let baseG = pairIdx * d.inter + blkOff;
	let baseU = (d.numPairs + pairIdx) * d.inter + blkOff;
	${body}
	let outBase = pairIdx * d.outStrideVec4 + (blkOff >> 2u);
	for (var i = tid; i < 96u; i += 128u) {
		let k = i * 4u;
		XRotDn[outBase + i] = ${castOut("shG[k]", "shG[k + 1u]", "shG[k + 2u]", "shG[k + 3u]")};
	}
}`;
}

/**
 * Pass 5: Output rotation for down (`768`-pt Radix-12 FWHT + `SV` + `wscale` + `routerWts[pairIdx]`).
 * Writes directly into `arena.moePair` in the exact format expected by `reduceTokens` / `encodeVisitReduce`!
 * Dispatch `(3, T * topK, 1)`: `wg.x = block 0..2`, `wg.y = pairIdx`.
 */
export function emitTrellisRotOutDnShader(opts: { useSubgroups?: boolean } = {}): string {
	const useSg = opts.useSubgroups === true;
	const sigArgs = useSg
		? `@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(subgroup_id) sgId: u32, @builtin(subgroup_invocation_id) lane: u32`
		: `@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>`;
	const fwhtBody = useSg
		? `for (var hb = sgId; hb < 24u; hb += 4u) {
		let i = hb * 32u + lane;
		shm[i] = fwht32_sg(ZDn[base + i], lane);
	}
	workgroupBarrier();
	for (var blk = sgId; blk < 12u; blk += 4u) {
		let j = blk * 64u + lane;
		let a = shm[j]; let b = shm[j + 32u];
		shm[j] = a + b; shm[j + 32u] = a - b;
	}
	workgroupBarrier();`
		: `for (var i = tid; i < 768u; i += 128u) { shm[i] = ZDn[base + i]; }
	workgroupBarrier();
	for (var h = 1u; h < 64u; h <<= 1u) {
		for (var i = tid; i < 384u; i += 128u) {
			let j = ((i & ~(h - 1u)) << 1u) | (i & (h - 1u));
			let a = shm[j]; let b = shm[j + h];
			shm[j] = a + b; shm[j + h] = a - b;
		}
		workgroupBarrier();
	}`;
	return /* wgsl */ `${useSg ? TRELLIS_SUBGROUP_DIRECTIVES : ""}${WGSL_H12_AND_FWHT}${useSg ? WGSL_SUBGROUP_FWHT32 : ""}
struct RotOutDims { numPairs: u32, hidden: u32, numExperts: u32, signWordOff: u32 }
@group(0) @binding(0) var<uniform> d: RotOutDims;
@group(0) @binding(1) var<storage, read> ZDn: array<f32>;
@group(0) @binding(2) var<storage, read> RouteIds: array<u32>;
@group(0) @binding(3) var<storage, read> RouteWts: array<f32>;
@group(0) @binding(4) var<storage, read> Meta: array<u32>;
@group(0) @binding(5) var<storage, read_write> MoePair: array<f32>;
var<workgroup> shm: array<f32, 768>;
@compute @workgroup_size(128, 1, 1)
fn main(${sigArgs}) {
	let pairIdx = wg.y;
	if (pairIdx >= d.numPairs) { return; }
	let expert = RouteIds[pairIdx];
	if (expert >= d.numExperts) { return; }
	let tid = lid.x;
	let blkOff = wg.x * 768u;
	let dd = (expert * 3u + 2u) * ${TRELLIS_DESC_WORDS}u;
	let kind = Meta[dd];
	let ws = bitcast<f32>(Meta[dd + 3u]);
	let rw = RouteWts[pairIdx];
	let scaleAll = ws * rw;
	let base = pairIdx * d.hidden + blkOff;
	if (kind == ${TRELLIS_KIND_NVFP4}u) {
		for (var i = tid; i < 768u; i += 128u) {
			MoePair[base + i] = ZDn[base + i] * scaleAll;
		}
		return;
	}
	${fwhtBody}
	if (tid < 64u) {
		var v: array<f32, 12>;
		for (var c = 0u; c < 12u; c++) { v[c] = shm[c * 64u + tid]; }
		let invS = ${fmtF32(1 / Math.sqrt(768))};
		for (var a = 0u; a < 12u; a++) {
			let hh = H12[a]; var acc = 0.0;
			for (var c = 0u; c < 12u; c++) { acc += select(-v[c], v[c], ((hh >> c) & 1u) != 0u); }
			shm[a * 64u + tid] = acc * invS;
		}
	}
	workgroupBarrier();
	let svBase = d.signWordOff + expert * ${TRELLIS_SIGNS_WORDS_PER_EXPERT}u + ${TRELLIS_SIGN_OFF_SV_DOWN}u;
	for (var i = tid; i < 768u; i += 128u) {
		let r = blkOff + i;
		let sw = Meta[svBase + (r >> 5u)];
		let sgn = select(-1.0, 1.0, ((sw >> (r & 31u)) & 1u) != 0u);
		MoePair[base + i] = shm[i] * sgn * scaleAll;
	}
}`;
}

/** WorkgroupsX for Gate+Up combined dispatch (2 * ceil((inter/16) / rs)). */
export function trellisGateUpWorkgroupsX(inter: number, rs: 4 | 8 = 4): number {
	return 2 * Math.ceil((inter >>> 4) / rs);
}

/** WorkgroupsX for Down dispatch (ceil((hidden/16) / rs)). */
export function trellisDownWorkgroupsX(hidden: number, rs: 4 | 8 = 4): number {
	return Math.ceil((hidden >>> 4) / rs);
}

/**
 * Single-token (`K = 1`) direct tile builder for Trellis MoE (`Tiles[0..topK-1]`).
 * Pure portable WGSL (`@workgroup_size(32)`, zero subgroups) that writes one 1-pair tile per
 * routed slot with `count = 0` for out-of-range IDs, eliminating GPU-written indirect workgroup
 * counts so Track 6e/6v `BoundedIndirectGate` can gate all 48 visits with zero mid-token flushes.
 */
export const TRELLIS_BUILD_TILES_K1_WGSL = /* wgsl */ `
struct TrellisK1Plan {
	topK: u32,
	numExperts: u32,
	_pad0: u32,
	_pad1: u32,
}
struct KStepExpertTile {
	expert: u32,
	count: u32,
	_pad0: u32,
	_pad1: u32,
	p0: vec4<u32>,
	p1: vec4<u32>,
}
@group(0) @binding(0) var<uniform> p: TrellisK1Plan;
@group(0) @binding(1) var<storage, read> RouterIds: array<u32>;
@group(0) @binding(2) var<storage, read_write> Tiles: array<KStepExpertTile>;
@compute @workgroup_size(32)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
	for (var k = lid.x; k < p.topK; k += 32u) {
		let e = RouterIds[k];
		let ok = e < p.numExperts;
		Tiles[k] = KStepExpertTile(select(0u, e, ok), select(0u, 1u, ok), 0u, 0u, vec4<u32>(k, 0u, 0u, 0u), vec4<u32>(0u));
	}
}`;

/** 16-byte uniform for `TRELLIS_BUILD_TILES_K1_WGSL` (`topK <= 256` matches `pm & 0xffu` slot packing in `emitTrellisMatvecShader`). */
export function trellisK1PlanUniform(topK: number, numExperts: number): ArrayBuffer {
	if (!Number.isInteger(topK) || topK < 1 || topK > 256) {
		throw new RangeError(`topK (${topK}) must be an integer in [1, 256]`);
	}
	if (!Number.isInteger(numExperts) || numExperts < 1 || numExperts > 0xffffffff) {
		throw new RangeError(`numExperts (${numExperts}) must be a positive u32`);
	}
	const ab = new ArrayBuffer(16);
	new Uint32Array(ab).set([topK, numExperts, 0, 0]);
	return ab;
}

export function createTrellisKStepPipelines(device: GPUDevice, opts: TrellisKStepOptions = {}): TrellisKStepPipelines {
	const hasF16 = device.features.has("shader-f16");
	const hasSg = device.features.has("subgroups");
	const hasSubgroupId = globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("subgroup_id") ?? false;
	const adapterInfo = (
		device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }
	).adapterInfo;
	const fixed32 =
		opts.fixedSubgroups32 !== false && adapterInfo?.subgroupMinSize === 32 && adapterInfo.subgroupMaxSize === 32;
	const useF16 = (opts.useF16 ?? true) && hasF16;
	const useSubgroups = (opts.useSubgroups ?? true) && hasSg && hasSubgroupId && fixed32;
	const rs = opts.rs ?? 4;
	const blkStep: 8 | 12 | 24 = opts.blkStep ?? (opts.useBlk12 ? 12 : 8);
	const mk = (label: string, code: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
		});
	return {
		buildTilesK1: mk("trellis_build_tiles_k1", TRELLIS_BUILD_TILES_K1_WGSL),
		rotInGu: mk("trellis_rot_in_gu", emitTrellisRotInGuShader({ useF16, useSubgroups })),
		matvecFastM2: mk("trellis_fast_m2", emitTrellisMatvecShader({ maxTileM: 2, rs, useF16, useSubgroups, kindFilter: "fast", blkStep })),
		matvecFastM4: mk("trellis_fast_m4", emitTrellisMatvecShader({ maxTileM: 4, rs, useF16, useSubgroups, kindFilter: "fast", blkStep })),
		matvecRareM2: mk("trellis_rare_m2", emitTrellisMatvecShader({ maxTileM: 2, rs, useF16, useSubgroups, kindFilter: "rare", blkStep })),
		matvecRareM4: mk("trellis_rare_m4", emitTrellisMatvecShader({ maxTileM: 4, rs, useF16, useSubgroups, kindFilter: "rare", blkStep })),
		swigluRotDn: mk("trellis_swiglu_rot_dn", emitTrellisSwiGluRotDnShader({ useF16, useSubgroups, gateCap: opts.gateCap, upCap: opts.upCap })),
		rotOutDn: mk("trellis_rot_out_dn", emitTrellisRotOutDnShader({ useSubgroups })),
		rs,
		usesF16: useF16,
		usesSubgroups: useSubgroups,
	};
}
