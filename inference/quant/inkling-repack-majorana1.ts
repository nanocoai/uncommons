// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/quant/inkling-repack-majorana1.ts
//
// Zero-cloud-GPU CPU packer converting a local SyzygyResearch/Majorana-1 directory
// (packed/experts/L00..L23.safetensors, codebook.safetensors, packed/ne/*, packed/head/*, extras.safetensors)
// into a content-addressed InklingWeightPack (`moeFormat: "trellis"`, `denseFormat: "q3a" | "q4"`, `lmHeadFormat: "q4"`):
//   - All 3,072 experts are copied ZERO-LOSS (pre-swapped u16 pairs + LSB-first signs + static 336 KiB/layer meta).
//   - All 646 non-expert tensors (attn, spine, embed, unembed, extras) are decoded directly from Majorana-1
//     (preserving 100% of Syzygy's QAT/KD norm, scale, attention, and head recovery) and encoded into
//     Inkling's existing Q3A_G64 / Q4_G64 / raw_bf16 / raw_f32 formats.
//   - Optional `--denseFormat q4` upgrades all non-head dense matrices from Q3A_G64 to Q4_G64 (matching
//     `8gb-majorana1s-v2`), and optional `--baseEmbed <pack_dir>` streams the exact base BF16
//     `model.llm.embed.weight` from an existing InklingWeightPack directory with fail-closed SHA-256 checks.
//
// Usage:
//   bun inference/quant/inkling-repack-majorana1.ts \
//     --majorana ~/packs/majorana1s \
//     --template ~/packs/pack_aff94306fce1 \
//     --out ~/packs/pack_majorana1s_v2 \
//     --revision 1.5bpw \
//     --profile 8gb-majorana1s-v2 \
//     --denseFormat q4 \
//     --baseEmbed ~/packs/pack_aff94306fce1

import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, readSync, renameSync, writeFileSync, copyFileSync, openSync, writeSync, closeSync, unlinkSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { f16BitsToF32, f32ToF16Bits as f32ToF16BitsF16 } from "./inkling-cptc.ts";
import { quantizeBf16ToQ3AG64Cpu } from "./inkling-dense-q3.ts";
import { quantizeBf16ToQ4G64Cpu } from "../webgpu/inkling-dense-quant.ts";
import {
	buildTrellisV1Lut127,
	f8E4M3ToF32,
	fwhtBlockCpu,
	packSignBitsLsb,
	swapU16PairsInPlace,
	trellisLayerMetaOffsets,
	TRELLIS_DESC_WORDS,
	TRELLIS_FP4_DEN,
	TRELLIS_GAMMA_WORDS_PER_PROJ,
	TRELLIS_KIND_HASH,
	TRELLIS_KIND_NVFP4,
	TRELLIS_KIND_VHASH,
	TRELLIS_LUT_WORD_OFFSET_V1,
	TRELLIS_LUT_WORD_OFFSET_V4,
	TRELLIS_MAX_PAGES_PER_EXPERT,
	TRELLIS_PAGE_BYTES,
	TRELLIS_SIGNS_WORDS_PER_EXPERT,
	TRELLIS_SIGN_OFF_SU_DOWN,
	TRELLIS_SIGN_OFF_SU_GATE,
	TRELLIS_SIGN_OFF_SU_UP,
	TRELLIS_SIGN_OFF_SV_DOWN,
	TRELLIS_SIGN_OFF_SV_GATE,
	TRELLIS_SIGN_OFF_SV_UP,
	TRELLIS_V1_COEFFS,
	TRELLIS_V4_A0,
	TRELLIS_V4_A1,
	type TrellisCodebookConfig,
} from "./inkling-trellis-vhash.ts";

const ALIGN = 256;
const SHARD_BYTES = 64 * 1024 * 1024;
const HASH_CHUNK_BYTES = 4 * 1024 * 1024;
const H = 2304, I = 1152, E = 128, NLAYERS = 24, VOCAB = 201024, CHAT_START = 200000;

const f32ViewBuf = new ArrayBuffer(4);
const f32View = new Float32Array(f32ViewBuf);
const u32View = new Uint32Array(f32ViewBuf);

function f32ToBf16Bits(v: number): number {
	f32View[0] = v;
	const u = u32View[0]!;
	if ((u & 0x7fffffff) > 0x7f800000) return ((u >>> 16) | 0x0040) & 0xffff;
	const lsb = (u >>> 16) & 1;
	return ((u + 0x7fff + lsb) >>> 16) & 0xffff;
}

function f32ArrToBf16U32(arr: Float32Array): Uint32Array {
	const out = new Uint32Array(arr.length >>> 1);
	for (let i = 0; i < out.length; i++) {
		out[i] = (f32ToBf16Bits(arr[i * 2]!) | (f32ToBf16Bits(arr[i * 2 + 1]!) << 16)) >>> 0;
	}
	return out;
}

function bf16BytesToU32(bytes: Uint8Array): Uint32Array {
	const copy = new Uint8Array(bytes.byteLength);
	copy.set(bytes);
	return new Uint32Array(copy.buffer);
}

interface SafetensorsFile {
	hdr: Record<string, any>;
	body: Uint8Array;
}

function loadSafetensors(path: string): SafetensorsFile {
	const raw = readFileSync(path);
	const buf = new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
	if (buf.byteLength < 8) throw new Error(`Truncated safetensors file: ${path}`);
	const hlenBig = new DataView(buf.buffer, buf.byteOffset, 8).getBigUint64(0, true);
	if (hlenBig > BigInt(buf.byteLength - 8)) throw new Error(`Invalid safetensors header length (${hlenBig}) in ${path}`);
	const hlen = Number(hlenBig);
	const hdr = JSON.parse(new TextDecoder().decode(buf.subarray(8, 8 + hlen)));
	return { hdr, body: buf.subarray(8 + hlen) };
}

function stBytes(st: SafetensorsFile, key: string): Uint8Array {
	const info = st.hdr[key];
	if (!info || !Array.isArray(info.data_offsets) || info.data_offsets.length !== 2) {
		throw new Error(`Missing or malformed tensor ${key}`);
	}
	const [start, end] = info.data_offsets as [number, number];
	if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end < start || end > st.body.byteLength) {
		throw new RangeError(`Out-of-bounds safetensors slice for ${key}: [${start}, ${end}] vs ${st.body.byteLength}`);
	}
	return st.body.subarray(start, end);
}

function stCopyU16(st: SafetensorsFile, key: string): Uint16Array {
	const b = stBytes(st, key);
	const c = new Uint8Array(b.byteLength);
	c.set(b);
	return new Uint16Array(c.buffer);
}

function stCopyF32(st: SafetensorsFile, key: string): Float32Array {
	const b = stBytes(st, key);
	const c = new Uint8Array(b.byteLength);
	c.set(b);
	return new Float32Array(c.buffer);
}

function stCopyI32(st: SafetensorsFile, key: string): Int32Array {
	const b = stBytes(st, key);
	const c = new Uint8Array(b.byteLength);
	c.set(b);
	return new Int32Array(c.buffer);
}

/** Build full 65536-entry FP32 LUT for V1 hash codebooks (`K = 1..4`). */
function buildV1Full65kLut(lut127: Float32Array, K: 1 | 2 | 3 | 4): Float32Array {
	const [a0, a1] = TRELLIS_V1_COEFFS[K];
	const out = new Float32Array(65536);
	for (let s = 0; s < 65536; s++) {
		const idx = (((Math.imul(s, a0) & 0xffff) >>> 10) + ((Math.imul(s, a1) & 0xffff) >>> 10));
		out[s] = lut127[idx]!;
	}
	return out;
}

/** Decode one V1 matrix (bits=4, non-expert) matching `decode.py:_decode_batch(..., output_scale_fp16=True)`. */
function decodeNeV1MatrixF32(
	trellisU16: Uint16Array,
	waveGammaU16: Uint16Array,
	wscale: number,
	suMsb: Uint8Array,
	svMsb: Uint8Array,
	lut65k: Float32Array,
	m: number,
	n: number,
	rotInBlk: number,
	rotOutBlk: number,
): Float32Array {
	const Mb = m >>> 4, Nb = n >>> 4;
	const W16 = 16 * 4; // bits=4, vector_size=1 -> 64 u16 per 16x16 tile
	const hat = new Float32Array(m * n);
	for (let a = 0; a < Mb; a++) {
		for (let b = 0; b < Nb; b++) {
			const ab = a + b;
			const gIdx = ab <= Nb - 1 ? Mb + Nb - 1 - ab : Mb + Nb - 2 - ab;
			const gs = f16BitsToF32(waveGammaU16[gIdx]!);
			const tBase = (a * Nb + b) * W16;
			for (let r = 0; r < 16; r++) {
				const rowOff = (a * 16 + r) * n + b * 16;
				for (let c = 0; c < 16; c++) {
					const i = r * 16 + c;
					const p = i * 4;
					const q = p >>> 4;
					const q1 = q + 1 === W16 ? 0 : q + 1;
					const win = ((trellisU16[tBase + q]! << 16) | trellisU16[tBase + q1]!) >>> 0;
					const s = (win >>> (16 - (p & 15))) & 0xffff;
					hat[rowOff + c] = lut65k[s]! * gs;
				}
			}
		}
	}
	const su = new Float32Array(n);
	for (let i = 0; i < n; i++) su[i] = ((suMsb[i >>> 3]! >>> (7 - (i & 7))) & 1) ? 1.0 : -1.0;
	const sv = new Float32Array(m);
	for (let i = 0; i < m; i++) {
		const sgn = ((svMsb[i >>> 3]! >>> (7 - (i & 7))) & 1) ? 1.0 : -1.0;
		sv[i] = f16BitsToF32(f32ToF16BitsF16(sgn * wscale));
	}
	const rIn = rotInBlk > 0 ? rotInBlk : n;
	const rOut = rotOutBlk > 0 ? rotOutBlk : m;
	// Row-wise _rot_inv(hat, rIn) * su
	const h1 = new Float32Array(m * n);
	const rowTmp = new Float32Array(n);
	for (let r = 0; r < m; r++) {
		rowTmp.set(hat.subarray(r * n, (r + 1) * n));
		const rot = fwhtBlockCpu(rowTmp, rIn);
		const dst = r * n;
		for (let c = 0; c < n; c++) h1[dst + c] = rot[c]! * su[c]!;
	}
	// Column-wise _rot_inv(h1^T, rOut) * sv
	const colTmp = new Float32Array(m);
	for (let c = 0; c < n; c++) {
		for (let r = 0; r < m; r++) colTmp[r] = h1[r * n + c]!;
		const rot = fwhtBlockCpu(colTmp, rOut);
		for (let r = 0; r < m; r++) h1[r * n + c] = rot[r]! * sv[r]!;
	}
	return h1;
}

/** Supported non-head dense quantization formats for `inkling-repack-majorana1.ts`. */
export type MajoranaDenseFormat = "q3a" | "q4";

/** Validate and resolve `--denseFormat` (`"q3a"` default for backward compatibility, or `"q4"`). */
export function resolveMajoranaDenseFormat(raw: string | undefined): MajoranaDenseFormat {
	if (raw === undefined) return "q3a";
	if (raw === "q3a" || raw === "q4") return raw;
	throw new RangeError(`Unsupported --denseFormat "${raw}" (expected "q3a" or "q4")`);
}

export interface BasePackEmbedMetadata {
	readonly profile: string;
	readonly manifestSha256: string;
	readonly tensorSha256: string;
	readonly bytes: number;
	readonly shardFiles: readonly { readonly path: string; readonly offset: number; readonly length: number }[];
}

/**
 * Inspect an existing InklingWeightPack directory for a `raw_bf16` `model.llm.embed.weight`
 * tensor of exact shape `[expectedVocab, expectedHidden]` and resolve its shard slices.
 */
export function resolveBasePackEmbed(
	packDir: string,
	expectedVocab = VOCAB,
	expectedHidden = H,
): BasePackEmbedMetadata {
	const nestedPath = join(packDir, "inkling/manifest.json");
	const rootPath = join(packDir, "manifest.json");
	const manifestPath = existsSync(nestedPath) ? nestedPath : rootPath;
	if (!existsSync(manifestPath)) {
		throw new Error(`--baseEmbed manifest not found in ${packDir} (checked inkling/manifest.json and manifest.json)`);
	}
	const manText = readFileSync(manifestPath, "utf8");
	const manifestSha256 = createHash("sha256").update(manText).digest("hex");
	const man = JSON.parse(manText);
	if (!Array.isArray(man?.tensors) || !Array.isArray(man?.shards)) {
		throw new Error(`Invalid --baseEmbed manifest in ${manifestPath}`);
	}
	const emb = man.tensors.find((t: any) => t?.name === "model.llm.embed.weight");
	if (!emb) throw new Error(`--baseEmbed pack ${packDir} is missing model.llm.embed.weight`);
	const expectedBytes = expectedVocab * expectedHidden * 2;
	if (
		emb.encoding !== "raw_bf16" ||
		!Array.isArray(emb.shape) ||
		emb.shape.length !== 2 ||
		emb.shape[0] !== expectedVocab ||
		emb.shape[1] !== expectedHidden ||
		emb.bytes !== expectedBytes ||
		typeof emb.sha256 !== "string" ||
		!/^[0-9a-f]{64}$/.test(emb.sha256)
	) {
		throw new RangeError(
			`--baseEmbed model.llm.embed.weight mismatch: got encoding=${emb.encoding}, shape=${JSON.stringify(emb.shape)}, bytes=${emb.bytes} (expected raw_bf16 [${expectedVocab}, ${expectedHidden}], ${expectedBytes} B)`,
		);
	}
	if (!Number.isInteger(emb.shardIndex) || emb.shardIndex < 0 || !Number.isInteger(emb.shardOffset) || emb.shardOffset < 0) {
		throw new RangeError(`--baseEmbed invalid shard placement for model.llm.embed.weight`);
	}
	const resolvedPack = resolve(packDir);
	const shardFiles: Array<{ path: string; offset: number; length: number }> = [];
	let remaining = expectedBytes;
	let sIdx = emb.shardIndex as number;
	let sOff = emb.shardOffset as number;
	while (remaining > 0) {
		const shard = man.shards[sIdx];
		if (!shard || typeof shard.file !== "string" || !Number.isInteger(shard.bytes) || shard.bytes < 0 || sOff > shard.bytes) {
			throw new RangeError(`--baseEmbed shard ${sIdx} missing or out of bounds while slicing model.llm.embed.weight`);
		}
		const avail = shard.bytes - sOff;
		if (avail <= 0) {
			sIdx++;
			sOff = 0;
			continue;
		}
		const take = Math.min(remaining, avail);
		const filePath = resolve(resolvedPack, shard.file);
		if (!filePath.startsWith(`${resolvedPack}/`) && !filePath.startsWith(`${resolvedPack}\\`)) {
			throw new RangeError(`--baseEmbed shard path escapes pack directory: ${shard.file}`);
		}
		if (!existsSync(filePath)) {
			throw new Error(`--baseEmbed shard file missing: ${filePath}`);
		}
		shardFiles.push({ path: filePath, offset: sOff, length: take });
		remaining -= take;
		sIdx++;
		sOff = 0;
	}
	return {
		profile: typeof man.profile === "string" ? man.profile : "unknown",
		manifestSha256,
		tensorSha256: emb.sha256,
		bytes: expectedBytes,
		shardFiles,
	};
}

/** Stream a validated base-pack tensor in bounded chunks (`<= chunkBytes`) without holding the full tensor in RAM. */
export function streamBasePackEmbed(
	meta: BasePackEmbedMetadata,
	onChunk: (chunk: Uint8Array) => void,
	chunkBytes = HASH_CHUNK_BYTES,
): void {
	if (!Number.isSafeInteger(chunkBytes) || chunkBytes < 1) throw new RangeError("Invalid embed chunk size");
	const buf = new Uint8Array(chunkBytes);
	for (const slice of meta.shardFiles) {
		const fd = openSync(slice.path, "r");
		try {
			let pos = slice.offset;
			let rem = slice.length;
			while (rem > 0) {
				const want = Math.min(rem, buf.byteLength);
				const got = readSync(fd, buf, 0, want, pos);
				if (got <= 0) {
					throw new Error(`Short read in --baseEmbed shard ${slice.path} at offset ${pos} (remaining ${rem} B)`);
				}
				onChunk(buf.subarray(0, got));
				pos += got;
				rem -= got;
			}
		} finally {
			closeSync(fd);
		}
	}
}

/** Streaming content-addressed shard writer matching `inkling-compose-mixed-pack.ts`. */
export class ShardWriter {
	private chunksDir: string;
	private curPath: string;
	private curFd: number;
	private curHasher = createHash("sha256");
	private curBytes = 0;
	private globalOff = 0;
	readonly shards: Array<{ index: number; file: string; bytes: number; sha256: string }> = [];
	readonly tensors: Array<Record<string, any>> = [];

	constructor(outDir: string) {
		this.chunksDir = join(outDir, "chunks");
		mkdirSync(this.chunksDir, { recursive: true });
		this.curPath = join(this.chunksDir, "shard.tmp");
		this.curFd = openSync(this.curPath, "w");
	}

	private flushShard() {
		closeSync(this.curFd);
		const sha = this.curHasher.digest("hex");
		const finalName = `chunks/${sha}`;
		renameSync(this.curPath, join(this.chunksDir, sha));
		this.shards.push({ index: this.shards.length, file: finalName, bytes: this.curBytes, sha256: sha });
		this.curHasher = createHash("sha256");
		this.curBytes = 0;
		this.curFd = openSync(this.curPath, "w");
	}

	private writeAll(bytes: Uint8Array) {
		let off = 0;
		while (off < bytes.byteLength) {
			const n = writeSync(this.curFd, bytes, off, bytes.byteLength - off);
			if (n <= 0) throw new Error(`Short write to ${this.curPath}`);
			off += n;
		}
	}

	private writeRaw(bytes: Uint8Array) {
		let pos = 0;
		while (pos < bytes.byteLength) {
			const take = Math.min(bytes.byteLength - pos, SHARD_BYTES - this.curBytes);
			const slice = bytes.subarray(pos, pos + take);
			this.writeAll(slice);
			this.curHasher.update(slice);
			this.curBytes += take;
			this.globalOff += take;
			pos += take;
			if (this.curBytes === SHARD_BYTES) this.flushShard();
		}
	}

	writeTensorStream(meta: {
		name: string;
		sourceName: string;
		encoding: string;
		shape: number[];
		placement: "gpu" | "cpu";
	}, streamFn: (emit: (chunk: Uint8Array) => void) => void): { sha256: string; bytes: number } {
		const pad = (ALIGN - (this.globalOff % ALIGN)) % ALIGN;
		if (pad > 0) this.writeRaw(new Uint8Array(pad));
		const startOff = this.globalOff;
		const shardIndex = Math.floor(startOff / SHARD_BYTES);
		const shardOffset = startOff - shardIndex * SHARD_BYTES;
		const hasher = createHash("sha256");
		const chunkSha256: string[] = [];
		let chunkHasher = createHash("sha256");
		let chunkPos = 0;
		let totalBytes = 0;
		streamFn((c) => {
			if (c.byteLength === 0) return;
			hasher.update(c);
			this.writeRaw(c);
			let off = 0;
			while (off < c.byteLength) {
				const take = Math.min(c.byteLength - off, HASH_CHUNK_BYTES - chunkPos);
				chunkHasher.update(c.subarray(off, off + take));
				chunkPos += take;
				off += take;
				if (chunkPos === HASH_CHUNK_BYTES) {
					chunkSha256.push(chunkHasher.digest("hex"));
					chunkHasher = createHash("sha256");
					chunkPos = 0;
				}
			}
			totalBytes += c.byteLength;
		});
		if (chunkPos > 0) chunkSha256.push(chunkHasher.digest("hex"));
		const shardSpan = totalBytes === 0 ? 1 : Math.floor((startOff + totalBytes - 1) / SHARD_BYTES) - shardIndex + 1;
		const sha256 = hasher.digest("hex");
		this.tensors.push({
			...meta,
			bytes: totalBytes,
			globalOffset: startOff,
			shardIndex,
			shardOffset,
			shardSpan,
			sha256,
			...(totalBytes > HASH_CHUNK_BYTES ? { chunkBytes: HASH_CHUNK_BYTES, chunkSha256 } : {}),
		});
		return { sha256, bytes: totalBytes };
	}

	writeTensor(meta: {
		name: string;
		sourceName: string;
		encoding: string;
		shape: number[];
		placement: "gpu" | "cpu";
	}, chunks: readonly Uint8Array[]): void {
		this.writeTensorStream(meta, (emit) => {
			for (const c of chunks) emit(c);
		});
	}

	private closed = false;

	finish(): { totalBytes: number } {
		if (this.closed) return { totalBytes: this.globalOff };
		this.closed = true;
		if (this.curBytes > 0) {
			closeSync(this.curFd);
			const sha = this.curHasher.digest("hex");
			renameSync(this.curPath, join(this.chunksDir, sha));
			this.shards.push({ index: this.shards.length, file: `chunks/${sha}`, bytes: this.curBytes, sha256: sha });
		} else {
			closeSync(this.curFd);
			unlinkSync(this.curPath);
		}
		return { totalBytes: this.globalOff };
	}

	abort(): void {
		if (this.closed) return;
		this.closed = true;
		try { closeSync(this.curFd); } catch {}
		try { unlinkSync(this.curPath); } catch {}
	}
}

async function main() {
	const t0 = performance.now();
	const arg = (k: string) => {
		const idx = process.argv.indexOf(`--${k}`);
		if (idx < 0) return undefined;
		const val = process.argv[idx + 1];
		if (!val || val.startsWith("--")) {
			throw new RangeError(`Missing value for --${k}`);
		}
		return val;
	};
	const majDir = arg("majorana")!;
	const tplDir = arg("template")!;
	const outDir = arg("out")!;
	const denseFormat = resolveMajoranaDenseFormat(arg("denseFormat"));
	const baseEmbedDir = arg("baseEmbed");
	const profile = arg("profile") ?? (denseFormat === "q4" && baseEmbedDir ? "8gb-majorana1s-v2" : "8gb-majorana1-v1");
	const revision = arg("revision") ?? "main";
	if (!majDir || !tplDir || !outDir) {
		throw new Error("Usage: --majorana <dir> --template <pack_dir> --out <dir> [--profile 8gb-majorana1-v1] [--revision main] [--denseFormat q3a|q4] [--baseEmbed <pack_dir>]");
	}
	const baseEmbedMeta = baseEmbedDir ? resolveBasePackEmbed(baseEmbedDir) : null;
	// pack_a2e541b6f640 wrote both vocabulary tables before any quantized attention
	// matrices. Preserve the existing order for unrelated packs and the Q3A default.
	const v2Layout = profile === "8gb-majorana1s-v2" && denseFormat === "q4" && baseEmbedMeta !== null;
	mkdirSync(join(outDir, "inkling"), { recursive: true });
	mkdirSync(join(outDir, "chunks"), { recursive: true });

	const tplMan = JSON.parse(readFileSync(join(tplDir, "inkling/manifest.json"), "utf8"));
	const tplBySource = new Map<string, any[]>();
	for (const t of tplMan.tensors) {
		const arr = tplBySource.get(t.sourceName) ?? [];
		arr.push(t);
		tplBySource.set(t.sourceName, arr);
	}

	// Copy static files (config, tokenizer, quantizationConfig)
	const outFiles: Record<string, any> = {};
	for (const [k, info] of Object.entries<any>(tplMan.files)) {
		const src = join(tplDir, info.file);
		const dst = join(outDir, info.file);
		mkdirSync(dirname(dst), { recursive: true });
		if (resolve(src) !== resolve(dst)) copyFileSync(src, dst);
		outFiles[k] = info;
	}

	// Load codebooks
	const cbSt = loadSafetensors(join(majDir, "packed/experts/codebook.safetensors"));
	const v4U16 = stCopyU16(cbSt, "v4cc.t256");
	const v4Lut256 = Array.from(v4U16, (b) => f16BitsToF32(b));
	const v1LutK1 = buildTrellisV1Lut127(stBytes(cbSt, "v1.e.k1"));
	const v1LutK2 = buildTrellisV1Lut127(stBytes(cbSt, "v1.e.k2"));
	const v1LutK3 = buildTrellisV1Lut127(stBytes(cbSt, "v1.e.k3"));
	const v1LutK4 = buildTrellisV1Lut127(stBytes(cbSt, "v1.e.k4"));
	const neLut65k: Record<1 | 2 | 3 | 4, Float32Array> = {
		1: buildV1Full65kLut(buildTrellisV1Lut127(stBytes(cbSt, "v1.s.k1")), 1),
		2: buildV1Full65kLut(buildTrellisV1Lut127(stBytes(cbSt, "v1.s.k2")), 2),
		3: buildV1Full65kLut(buildTrellisV1Lut127(stBytes(cbSt, "v1.s.k3")), 3),
		4: buildV1Full65kLut(buildTrellisV1Lut127(stBytes(cbSt, "v1.s.k4")), 4),
	};
	const trellisConfig: TrellisCodebookConfig & { pageBytes: number; maxPagesPerExpert: number } = {
		v4Lut256,
		v1LutK1: Array.from(v1LutK1),
		v1LutK2: Array.from(v1LutK2),
		v1LutK3: Array.from(v1LutK3),
		v1LutK4: Array.from(v1LutK4),
		pageBytes: TRELLIS_PAGE_BYTES,
		maxPagesPerExpert: TRELLIS_MAX_PAGES_PER_EXPERT,
	};

	const writer = new ShardWriter(outDir);
	try {

	const isQuantizedDense = (tplTensors: any[]) =>
		tplTensors.some((t) => t.encoding === "q3a_g64_lo2" || t.encoding === "q4_g64_lo4");

	const writeDenseMatrix = (sourceName: string, bf16U32: Uint32Array, rows: number, cols: number) => {
		const tplTensors = tplBySource.get(sourceName);
		if (!tplTensors) throw new Error(`Template missing ${sourceName}`);
		if (isQuantizedDense(tplTensors)) {
			const fmt: MajoranaDenseFormat = sourceName === "model.llm.unembed.weight" ? "q4" : denseFormat;
			if (fmt === "q3a") {
				const q = quantizeBf16ToQ3AG64Cpu(bf16U32, rows, cols);
				writer.writeTensor({ name: `${sourceName}.q3a_lo2`, sourceName, encoding: "q3a_g64_lo2", shape: [rows, cols / 16], placement: "gpu" }, [new Uint8Array(q.lo2.buffer)]);
				writer.writeTensor({ name: `${sourceName}.q3a_hi1`, sourceName, encoding: "q3a_g64_hi1", shape: [rows, cols / 32], placement: "gpu" }, [new Uint8Array(q.hi1.buffer)]);
				writer.writeTensor({ name: `${sourceName}.q3a_meta`, sourceName, encoding: "q3a_g64_meta", shape: [rows, cols / 64], placement: "gpu" }, [new Uint8Array(q.meta.buffer)]);
			} else {
				const q = quantizeBf16ToQ4G64Cpu(bf16U32, rows, cols);
				writer.writeTensor({ name: `${sourceName}.q4_lo4`, sourceName, encoding: "q4_g64_lo4", shape: [rows, cols / 8], placement: "gpu" }, [new Uint8Array(q.lo4.buffer)]);
				writer.writeTensor({ name: `${sourceName}.q4_meta`, sourceName, encoding: "q4_g64_meta", shape: [rows, cols / 64], placement: "gpu" }, [new Uint8Array(q.meta.buffer)]);
			}
		} else {
			const t0Info = tplTensors[0]!;
			writer.writeTensor({ name: sourceName, sourceName, encoding: t0Info.encoding, shape: t0Info.shape, placement: t0Info.placement }, [new Uint8Array(bf16U32.buffer)]);
		}
	};

	// 1. Extras (norms, routers, attn_res, l2_clip, attn_sink_proj, etc.)
	console.log("[1/6] Packing extras.safetensors...");
	const exSt = loadSafetensors(join(majDir, "extras.safetensors"));
	const deferredExtras: string[] = [];
	const writeDenseExtra = (key: string) => {
		const [rows, cols] = exSt.hdr[key].shape as [number, number];
		writeDenseMatrix(key, bf16BytesToU32(stBytes(exSt, key)), rows, cols);
	};
	for (const k of Object.keys(exSt.hdr).sort()) {
		if (k === "__metadata__") continue;
		const tplTensors = tplBySource.get(k);
		if (!tplTensors) continue;
		if (isQuantizedDense(tplTensors)) {
			if (v2Layout) deferredExtras.push(k);
			else writeDenseExtra(k);
		} else {
			const info = exSt.hdr[k];
			const raw = stBytes(exSt, k);
			const enc = info.dtype === "F32" ? "raw_f32" : "raw_bf16";
			writer.writeTensor({ name: k, sourceName: k, encoding: enc, shape: info.shape, placement: tplTensors[0]!.placement }, [raw]);
		}
	}
	console.log(`  extras done (${((performance.now() - t0) / 1000).toFixed(1)}s)`);

	// 2. Spine (144 mxfp8 controllers + 8 trellis sconv weight_proj)
	console.log("[2/6] Decoding & packing spine.safetensors...");
	const spSt = loadSafetensors(join(majDir, "packed/ne/spine.safetensors"));
	for (const spec of JSON.parse(spSt.hdr.__metadata__.mxfp8)) {
		const v = stBytes(spSt, `${spec.pfx}.v`);
		const s = stBytes(spSt, `${spec.pfx}.s`);
		const shape = spSt.hdr[`${spec.pfx}.v`].shape as number[];
		const f32 = new Float32Array(v.byteLength);
		for (let i = 0; i < v.byteLength; i++) {
			const sc = 2 ** (s[i >>> 5]! - 127);
			f32[i] = f8E4M3ToF32(v[i]!) * sc;
		}
		const bf16 = f32ArrToBf16U32(f32);
		writer.writeTensor({ name: spec.key, sourceName: spec.key, encoding: "raw_bf16", shape, placement: "gpu" }, [new Uint8Array(bf16.buffer)]);
	}
	// Defer by key only. Decode and emit one dense matrix at a time.
	const writeAttention = () => {
		for (const key of deferredExtras) writeDenseExtra(key);
		for (const spec of JSON.parse(spSt.hdr.__metadata__.trellis)) {
			const m = Number(spec.m), n = Number(spec.n);
			const f32 = decodeNeV1MatrixF32(
				stCopyU16(spSt, `${spec.pfx}.trellis`),
				stCopyU16(spSt, `${spec.pfx}.wave_gamma`),
				stCopyF32(spSt, `${spec.pfx}.wscale`)[0]!,
				stBytes(spSt, `${spec.pfx}.su_bits`),
				stBytes(spSt, `${spec.pfx}.sv_bits`),
				neLut65k[4],
				m, n, Number(spec.rot_in), Number(spec.rot_out),
			);
			writeDenseMatrix(spec.key, f32ArrToBf16U32(f32), m, n);
		}
		console.log(`  spine done (${((performance.now() - t0) / 1000).toFixed(1)}s)`);

		// Attention (144 trellis matrices -> Q3A_G64 or Q4_G64)
		console.log(`[${v2Layout ? 5 : 3}/6] Decoding & ${denseFormat.toUpperCase()}-encoding attn.safetensors (144 matrices)...`);
		const atSt = loadSafetensors(join(majDir, "packed/ne/attn.safetensors"));
		const atEntries = JSON.parse(atSt.hdr.__metadata__.entries) as any[];
		for (let idx = 0; idx < atEntries.length; idx++) {
			const spec = atEntries[idx]!;
			const m = Number(spec.m), n = Number(spec.n);
			const f32 = decodeNeV1MatrixF32(
				stCopyU16(atSt, `${spec.pfx}.trellis`),
				stCopyU16(atSt, `${spec.pfx}.wave_gamma`),
				stCopyF32(atSt, `${spec.pfx}.wscale`)[0]!,
				stBytes(atSt, `${spec.pfx}.su_bits`),
				stBytes(atSt, `${spec.pfx}.sv_bits`),
				neLut65k[4],
				m, n, Number(spec.rot_in), Number(spec.rot_out),
			);
			if (spec.has_rc) {
				const rLo = f16BitsToF32(stCopyU16(atSt, `${spec.pfx}.r_lo`)[0]!);
				const rHi = f16BitsToF32(stCopyU16(atSt, `${spec.pfx}.r_hi`)[0]!);
				const rSpan = rHi - rLo;
				const rU8 = stBytes(atSt, `${spec.pfx}.r_u8`);
				const cLo = f16BitsToF32(stCopyU16(atSt, `${spec.pfx}.c_lo`)[0]!);
				const cHi = f16BitsToF32(stCopyU16(atSt, `${spec.pfx}.c_hi`)[0]!);
				const cSpan = cHi - cLo;
				const cU8 = stBytes(atSt, `${spec.pfx}.c_u8`);
				const cScale = new Float32Array(n);
				for (let c = 0; c < n; c++) {
					cScale[c] = cSpan < 1e-12 ? cLo : cLo + (cU8[c >>> 4]! / 255.0) * cSpan;
				}
				for (let r = 0; r < m; r++) {
					const rs = rSpan < 1e-12 ? rLo : rLo + (rU8[r]! / 255.0) * rSpan;
					const base = r * n;
					for (let c = 0; c < n; c++) f32[base + c] = f32[base + c]! * rs * cScale[c]!;
				}
			}
			writeDenseMatrix(spec.key, f32ArrToBf16U32(f32), m, n);
			if ((idx + 1) % 36 === 0) console.log(`  attn ${idx + 1}/${atEntries.length} (${((performance.now() - t0) / 1000).toFixed(1)}s)`);
		}
	};
	if (!v2Layout) writeAttention();

	// Embed (201024 x 2304 -> raw_bf16 CPU; optional lossless base-pack embed via --baseEmbed)
	if (baseEmbedMeta) {
		console.log(`[${v2Layout ? 3 : 4}/6] Streaming base BF16 embed from ${baseEmbedDir} (profile=${baseEmbedMeta.profile})...`);
		const res = writer.writeTensorStream(
			{ name: "model.llm.embed.weight", sourceName: "model.llm.embed.weight", encoding: "raw_bf16", shape: [VOCAB, H], placement: "cpu" },
			(emit) => streamBasePackEmbed(baseEmbedMeta, emit),
		);
		if (res.bytes !== baseEmbedMeta.bytes || res.sha256 !== baseEmbedMeta.tensorSha256) {
			throw new Error(
				`--baseEmbed SHA-256 verification failed: got ${res.sha256} (${res.bytes} B), expected ${baseEmbedMeta.tensorSha256} (${baseEmbedMeta.bytes} B)`,
			);
		}
		console.log(`  verified embed ${res.sha256} from manifest ${baseEmbedMeta.manifestSha256} (${((performance.now() - t0) / 1000).toFixed(1)}s)`);
	} else {
		console.log("[4/6] Decoding embed.safetensors (201024 x 2304 -> raw_bf16)...");
		const emSt = loadSafetensors(join(majDir, "packed/ne/embed.safetensors"));
		const signsMsb = stBytes(emSt, "signs_bits");
		const signs = new Float32Array(H);
		for (let i = 0; i < H; i++) signs[i] = ((signsMsb[i >>> 3]! >>> (7 - (i & 7))) & 1) ? 1.0 : -1.0;
		const rowFmt = stBytes(emSt, "row_format");
		const rowSc = stCopyU16(emSt, "row_scale");
		// Precompute DCT-9 matrix [9][9]
		const dct9 = new Float32Array(81);
		for (let k = 0; k < 9; k++) {
			const alpha = k === 0 ? Math.sqrt(1 / 9) : Math.sqrt(2 / 9);
			for (let nn = 0; nn < 9; nn++) dct9[k * 9 + nn] = Math.cos((Math.PI * k * (nn + 0.5)) / 9) * alpha;
		}
		const pkByK: Partial<Record<number, Uint16Array>> = {};
		const cursorByK: Record<number, number> = { 1: 0, 2: 0, 3: 0, 4: 0 };
		for (const K of [1, 2, 3, 4] as const) {
			if (emSt.hdr[`pk.k${K}`]) pkByK[K] = stCopyU16(emSt, `pk.k${K}`);
		}
		const embBf16 = new Uint16Array(VOCAB * H);
		const hatRot = new Float32Array(H);
		const yRow = new Float32Array(H);
		const invSqrt256 = 1 / 16;
		for (let r = 0; r < VOCAB; r++) {
			const K = rowFmt[r]! as 1 | 2 | 3 | 4;
			const pk = pkByK[K]!;
			const lut = neLut65k[K];
			const sc = f16BitsToF32(rowSc[r]!);
			const rIdx = cursorByK[K]!++;
			const W16 = 16 * K;
			for (let ch = 0; ch < 9; ch++) {
				const tBase = (rIdx * 9 + ch) * W16;
				const dst = ch * 256;
				for (let i = 0; i < 256; i++) {
					const p = i * K;
					const q = p >>> 4;
					const q1 = q + 1 === W16 ? 0 : q + 1;
					const win = ((pk[tBase + q]! << 16) | pk[tBase + q1]!) >>> 0;
					const s = (win >>> (16 - (p & 15))) & 0xffff;
					hatRot[dst + i] = lut[s]! * sc;
				}
			}
			// DCT-9 across 9 chunks: y[j, d] = sum_i dct9[i, j] * hatRot[i, d]
			for (let j = 0; j < 9; j++) {
				const yOff = j * 256;
				for (let d = 0; d < 256; d++) {
					let acc = 0;
					for (let i = 0; i < 9; i++) acc += dct9[i * 9 + j]! * hatRot[i * 256 + d]!;
					yRow[yOff + d] = acc;
				}
				// In-place 256-pt FWHT on yRow[yOff..yOff+256]
				for (let h = 1; h < 256; h <<= 1) {
					for (let i = 0; i < 256; i += 2 * h) {
						for (let k = 0; k < h; k++) {
							const a = yRow[yOff + i + k]!;
							const b = yRow[yOff + i + k + h]!;
							yRow[yOff + i + k] = a + b;
							yRow[yOff + i + k + h] = a - b;
						}
					}
				}
				const outOff = r * H + yOff;
				for (let d = 0; d < 256; d++) {
					embBf16[outOff + d] = f32ToBf16Bits(yRow[yOff + d]! * invSqrt256 * signs[yOff + d]!);
				}
			}
		}
		writer.writeTensor(
			{ name: "model.llm.embed.weight", sourceName: "model.llm.embed.weight", encoding: "raw_bf16", shape: [VOCAB, H], placement: "cpu" },
			[new Uint8Array(embBf16.buffer)],
		);
		console.log(`  embed done (${((performance.now() - t0) / 1000).toFixed(1)}s)`);
	}

	// Unembed (201024 x 2304 -> Q4_G64 GPU)
	console.log(`[${v2Layout ? 4 : 5}/6] Decoding & Q4_G64-encoding unembed.safetensors...`);
	{
		const unSt = loadSafetensors(join(majDir, "packed/head/unembed.safetensors"));
		const hmeta = unSt.hdr.__metadata__;
		const rotBlk = Number(hmeta.rot_blk);
		if (!Number.isInteger(rotBlk) || rotBlk <= 0 || (rotBlk & (rotBlk - 1)) !== 0 || H % rotBlk !== 0) {
			throw new RangeError(`Unsupported unembed rot_blk=${rotBlk} (must be power-of-2 divisor of ${H})`);
		}
		const nRows = Number(hmeta.n_rows);
		const signsMsb = stBytes(unSt, "signs_bits");
		const signs = new Float32Array(H);
		for (let i = 0; i < H; i++) signs[i] = ((signsMsb[i >>> 3]! >>> (7 - (i & 7))) & 1) ? 1.0 : -1.0;
		const activeOrder = stCopyI32(unSt, "active_order");
		const kGrp = stBytes(unSt, "k_grp");
		const svF16 = stCopyU16(unSt, "sv_f16");
		const nb = H >>> 4; // 144

		const pkByK: Partial<Record<number, Uint16Array>> = {};
		const gamByK: Partial<Record<number, Float32Array>> = {};
		const cursorByK: Record<number, number> = { 2: 0, 3: 0, 4: 0 };
		for (const K of [2, 3, 4] as const) {
			if (unSt.hdr[`pk.k${K}`]) {
				pkByK[K] = stCopyU16(unSt, `pk.k${K}`);
				const gU16 = stCopyU16(unSt, `col_gammas.k${K}`);
				gamByK[K] = Float32Array.from(gU16, (b) => Math.max(1e-7, f16BitsToF32(b)));
			}
		}

		// Decode directly into W_head BF16 [VOCAB, H] (zeros outside active_order + chat_bf16!)
		const headBf16 = new Uint16Array(VOCAB * H);
		const tileRow = new Float32Array(16 * H);
		const invSqrtRot = 1 / Math.sqrt(rotBlk);
		for (let g = 0; g < kGrp.length; g++) {
			const K = kGrp[g]! as 2 | 3 | 4;
			const pk = pkByK[K]!;
			const gam = gamByK[K]!;
			const lut = neLut65k[K];
			const gIdx = cursorByK[K]!++;
			const W16 = 16 * K;
			for (let b = 0; b < nb; b++) {
				const gs = gam[b]!;
				const tBase = (gIdx * nb + b) * W16;
				for (let r = 0; r < 16; r++) {
					const rowOff = r * H + b * 16;
					for (let c = 0; c < 16; c++) {
						const i = r * 16 + c;
						const p = i * K;
						const q = p >>> 4;
						const q1 = q + 1 === W16 ? 0 : q + 1;
						const win = ((pk[tBase + q]! << 16) | pk[tBase + q1]!) >>> 0;
						const s = (win >>> (16 - (p & 15))) & 0xffff;
						tileRow[rowOff + c] = lut[s]! * gs;
					}
				}
			}
			for (let r = 0; r < 16; r++) {
				const sortRow = g * 16 + r;
				if (sortRow >= nRows) continue;
				const dstRow = activeOrder[sortRow]!;
				const sc = f16BitsToF32(svF16[sortRow]!);
				const rOff = r * H;
				// Fast in-place 256-pt FWHT across 9 blocks of 256 (rotBlk === 256!)
				for (let blk = 0; blk < H; blk += rotBlk) {
					for (let h = 1; h < rotBlk; h <<= 1) {
						for (let i = 0; i < rotBlk; i += 2 * h) {
							for (let k = 0; k < h; k++) {
								const a = tileRow[rOff + blk + i + k]!;
								const b = tileRow[rOff + blk + i + k + h]!;
								tileRow[rOff + blk + i + k] = a + b;
								tileRow[rOff + blk + i + k + h] = a - b;
							}
						}
					}
				}
				const outOff = dstRow * H;
				for (let c = 0; c < H; c++) {
					headBf16[outOff + c] = f32ToBf16Bits(tileRow[rOff + c]! * invSqrtRot * signs[c]! * sc);
				}
			}
		}
		if (unSt.hdr["hgs_u8"]) {
			const grp = Number(hmeta.hgs_group);
			const nv = Number(hmeta.hgs_rows);
			const hU8 = stBytes(unSt, "hgs_u8");
			const hLo = stCopyU16(unSt, "hgs_lo");
			const hHi = stCopyU16(unSt, "hgs_hi");
			const nGrp = H / grp;
			for (let r = 0; r < nv; r++) {
				const lo = f16BitsToF32(hLo[r]!);
				const hi = f16BitsToF32(hHi[r]!);
				const span = hi - lo;
				const rBase = r * H;
				for (let gg = 0; gg < nGrp; gg++) {
					const mul = span < 1e-12 ? lo : lo + (hU8[r * nGrp + gg]! / 255.0) * span;
					const c0 = rBase + gg * grp;
					for (let c = 0; c < grp; c++) {
						u32View[0] = headBf16[c0 + c]! << 16;
						headBf16[c0 + c] = f32ToBf16Bits(f32View[0]! * mul);
					}
				}
			}
		}
		const chatBf16 = stCopyU16(unSt, "chat_bf16");
		headBf16.set(chatBf16, CHAT_START * H);

		const headU32 = new Uint32Array(headBf16.buffer);
		writeDenseMatrix("model.llm.unembed.weight", headU32, VOCAB, H);
		console.log(`  unembed done (${((performance.now() - t0) / 1000).toFixed(1)}s)`);
	}

	if (v2Layout) writeAttention();

	// 6. All 24 Expert Layers (ZERO-LOSS native Majorana-1 trellis!)
	console.log("[6/6] Packing 24 Majorana-1 expert layers ZERO-LOSS (trellis_meta + trellis_index + trellis_blob)...");
	const V4_BITS: Record<string, number> = { v4_050: 2, v4_075: 3, v4_100: 4, v4_125: 5, v4_150: 6, v4_175: 7, v4_200: 8, v4_225: 9, v4_250: 10 };
	const V1_BITS: Record<string, 1 | 2 | 3 | 4> = { v1_100: 1, v1_200: 2, v1_300: 3, v1_400: 4 };
	const PROJ_IDX: Record<string, number> = { gate: 0, up: 1, down: 2 };
	const metaOff = trellisLayerMetaOffsets(E);
	const layerTotalPages: number[] = [];

	for (let L = 0; L < NLAYERS; L++) {
		const st = loadSafetensors(join(majDir, `packed/experts/L${String(L).padStart(2, "0")}.safetensors`));
		const lmeta = st.hdr.__metadata__;
		const groups: Array<{ proj: string; code: string }> = JSON.parse(lmeta.groups);
		const fp4s: Array<{ proj: string; e: number }> = JSON.parse(lmeta.fp4 || "[]");

		type MRec = {
			kind: number; bits: number; codes: Uint32Array; gammaU16: Uint16Array;
			suLsb: Uint32Array; svLsb: Uint32Array; wscale: number; a0: number; a1: number; lutOff: number;
		};
		const mats: MRec[][] = Array.from({ length: E }, () => new Array(3));

		for (const g of groups) {
			const pfx = `${g.proj}.${g.code}`;
			const pIdx = PROJ_IDX[g.proj];
			if (!Number.isInteger(pIdx)) throw new RangeError(`L${L}: unknown expert projection "${g.proj}"`);
			const eInfo = st.hdr[`${pfx}.e_ids`];
			const eb = stBytes(st, `${pfx}.e_ids`);
			const cnt = eInfo.shape[0] as number;
			const idBytes = ({ I64: 8, I32: 4, U16: 2, U8: 1 } as Record<string, number>)[eInfo.dtype];
			if (!Number.isInteger(cnt) || cnt <= 0 || cnt > E || !idBytes || eb.byteLength !== cnt * idBytes) {
				throw new RangeError(`L${L} ${pfx}: invalid e_ids count or encoding`);
			}
			const dv = new DataView(eb.buffer, eb.byteOffset, eb.byteLength);
			const eids: number[] = [];
			for (let i = 0; i < cnt; i++) {
				if (eInfo.dtype === "I64") eids.push(Number(dv.getBigInt64(i * 8, true)));
				else if (eInfo.dtype === "I32") eids.push(dv.getInt32(i * 4, true));
				else if (eInfo.dtype === "U16") eids.push(dv.getUint16(i * 2, true));
				else eids.push(dv.getUint8(i));
			}
			const isV4 = g.code in V4_BITS;
			const isV1 = g.code in V1_BITS;
			if (!isV4 && !isV1) throw new RangeError(`L${L} ${pfx}: unknown trellis code "${g.code}"`);
			const kind = isV4 ? TRELLIS_KIND_VHASH : TRELLIS_KIND_HASH;
			const bits = isV4 ? V4_BITS[g.code]! : V1_BITS[g.code]!;
			const [a0, a1] = isV4 ? [TRELLIS_V4_A0, TRELLIS_V4_A1] : TRELLIS_V1_COEFFS[bits as 1 | 2 | 3 | 4];
			const lutOff = isV4 ? TRELLIS_LUT_WORD_OFFSET_V4 : TRELLIS_LUT_WORD_OFFSET_V1[bits as 1 | 2 | 3 | 4];
			const trAll = stBytes(st, `${pfx}.trellis`);
			const gmAll = stBytes(st, `${pfx}.wave_gamma`);
			const wsAll = stCopyF32(st, `${pfx}.wscale`);
			const suAll = stBytes(st, `${pfx}.su_bits`);
			const svAll = stBytes(st, `${pfx}.sv_bits`);
			// Each VHASH state represents four weights, each V1 state one. Aligned but
			// short slices would shift the next projection inside the same expert.
			const inDim = g.proj === "down" ? I : H;
			const outDim = g.proj === "down" ? H : I;
			const trPer = H * I * bits / (isV4 ? 32 : 8);
			const gmPer = TRELLIS_GAMMA_WORDS_PER_PROJ * 4;
			const suPer = inDim / 8, svPer = outDim / 8;
			if (trAll.byteLength !== cnt * trPer || gmAll.byteLength !== cnt * gmPer ||
				suAll.byteLength !== cnt * suPer || svAll.byteLength !== cnt * svPer ||
				wsAll.length !== cnt || !wsAll.every(Number.isFinite)) {
				throw new RangeError(`L${L} ${pfx}: inconsistent trellis, gamma, signs or scales for ${cnt} experts`);
			}

			for (let i = 0; i < cnt; i++) {
				const e = eids[i]!;
				if (!Number.isInteger(e) || e < 0 || e >= E) throw new RangeError(`L${L} ${pfx}: out-of-range expert id ${e}`);
				if (mats[e]![pIdx]) throw new RangeError(`L${L} ${pfx}: duplicate projection for expert ${e}`);
				const cBuf = new Uint8Array(trPer); cBuf.set(trAll.subarray(i * trPer, (i + 1) * trPer));
				const codes = new Uint32Array(cBuf.buffer);
				swapU16PairsInPlace(codes);
				const gBuf = new Uint8Array(gmPer); gBuf.set(gmAll.subarray(i * gmPer, (i + 1) * gmPer));
				const gammaU16 = new Uint16Array(gBuf.buffer);
				const suLsb = packSignBitsLsb(suAll.subarray(i * suPer, (i + 1) * suPer), inDim);
				const svLsb = packSignBitsLsb(svAll.subarray(i * svPer, (i + 1) * svPer), outDim);
				mats[e]![pIdx] = { kind, bits, codes, gammaU16, suLsb, svLsb, wscale: wsAll[i]!, a0, a1, lutOff };
			}
		}
		for (const fp of fp4s) {
			const pfx = `fp4.${fp.proj}.${fp.e}`;
			const pIdx = PROJ_IDX[fp.proj];
			if (!Number.isInteger(pIdx) || !Number.isInteger(fp.e) || fp.e < 0 || fp.e >= E) {
				throw new RangeError(`L${L}: invalid fp4 entry ${fp.proj}.${fp.e}`);
			}
			if (mats[fp.e]![pIdx]) throw new RangeError(`L${L} ${pfx}: duplicate projection`);
			const cRaw = stBytes(st, `${pfx}.codes`);
			const sRaw = stBytes(st, `${pfx}.scales`);
			const amax = stCopyF32(st, `${pfx}.amax`);
			const mult = st.hdr[`${pfx}.mult`] ? stCopyF32(st, `${pfx}.mult`) : undefined;
			const wscale = (amax[0]! / TRELLIS_FP4_DEN) * (mult ? mult[0]! : 1);
			if (cRaw.byteLength !== H * I / 2 || sRaw.byteLength !== H * I / 16 ||
				amax.length !== 1 || (mult && mult.length !== 1) || !Number.isFinite(Math.fround(wscale))) {
				throw new RangeError(`L${L} ${pfx}: invalid NVFP4 codes, scales or multiplier`);
			}
			const joined = new Uint8Array(cRaw.byteLength + sRaw.byteLength);
			joined.set(cRaw, 0); joined.set(sRaw, cRaw.byteLength);
			const inWords = (fp.proj === "down" ? I : H) >>> 5;
			const outWords = (fp.proj === "down" ? H : I) >>> 5;
			mats[fp.e]![pIdx] = {
				kind: TRELLIS_KIND_NVFP4, bits: 4, codes: new Uint32Array(joined.buffer),
				gammaU16: new Uint16Array(TRELLIS_GAMMA_WORDS_PER_PROJ * 2), suLsb: new Uint32Array(inWords), svLsb: new Uint32Array(outWords),
				wscale, a0: 0, a1: 0, lutOff: 0,
			};
		}

		const metaWords = new Uint32Array(metaOff.totalWords);
		const metaF32 = new Float32Array(metaWords.buffer);
		const indexWords = new Uint32Array(E * 4);
		const blobChunks: Uint8Array[] = [];
		let blobOff = 0;
		let totPagesL = 0;

		for (let e = 0; e < E; e++) {
			const [mg, mu, md] = mats[e]!;
			if (!mg || !mu || !md) throw new Error(`L${L} e=${e}: missing projection (gate=${!!mg}, up=${!!mu}, down=${!!md})`);
			const offG = 0, offU = mg.codes.length, offD = offU + mu.codes.length;
			const codeWords = offD + md.codes.length;
			const codeBytes = codeWords * 4;
			const nPages = Math.ceil(codeBytes / TRELLIS_PAGE_BYTES);
			if (nPages > TRELLIS_MAX_PAGES_PER_EXPERT) throw new Error(`L${L} e=${e} needs ${nPages} > ${TRELLIS_MAX_PAGES_PER_EXPERT} pages`);
			totPagesL += nPages;

			const paddedBytes = Math.ceil(codeBytes / ALIGN) * ALIGN;
			indexWords[e * 4 + 0] = blobOff;
			indexWords[e * 4 + 1] = codeBytes;
			indexWords[e * 4 + 2] = nPages;
			indexWords[e * 4 + 3] = 0;

			blobChunks.push(new Uint8Array(mg!.codes.buffer), new Uint8Array(mu!.codes.buffer), new Uint8Array(md!.codes.buffer));
			if (paddedBytes > codeBytes) blobChunks.push(new Uint8Array(paddedBytes - codeBytes));
			blobOff += paddedBytes;

			const projs = [[mg!, offG], [mu!, offU], [md!, offD]] as const;
			for (let p = 0; p < 3; p++) {
				const [m, cwOff] = projs[p]!;
				const dOff = (e * 3 + p) * TRELLIS_DESC_WORDS;
				metaWords[dOff + 0] = m.kind;
				metaWords[dOff + 1] = m.bits;
				metaWords[dOff + 2] = cwOff;
				metaF32[dOff + 3] = m.wscale;
				metaWords[dOff + 4] = m.a0;
				metaWords[dOff + 5] = m.a1;
				metaWords[dOff + 6] = m.lutOff;
				metaWords[dOff + 7] = 0;
				const gOff = metaOff.gammaWordOff + (e * 3 + p) * TRELLIS_GAMMA_WORDS_PER_PROJ;
				for (let i = 0; i < TRELLIS_GAMMA_WORDS_PER_PROJ; i++) {
					metaWords[gOff + i] = ((m.gammaU16[i * 2] ?? 0) | ((m.gammaU16[i * 2 + 1] ?? 0) << 16)) >>> 0;
				}
			}
			const sOff = metaOff.signWordOff + e * TRELLIS_SIGNS_WORDS_PER_EXPERT;
			metaWords.set(mg!.suLsb, sOff + TRELLIS_SIGN_OFF_SU_GATE);
			metaWords.set(mg!.svLsb, sOff + TRELLIS_SIGN_OFF_SV_GATE);
			metaWords.set(mu!.suLsb, sOff + TRELLIS_SIGN_OFF_SU_UP);
			metaWords.set(mu!.svLsb, sOff + TRELLIS_SIGN_OFF_SV_UP);
			metaWords.set(md!.suLsb, sOff + TRELLIS_SIGN_OFF_SU_DOWN);
			metaWords.set(md!.svLsb, sOff + TRELLIS_SIGN_OFF_SV_DOWN);
		}
		layerTotalPages.push(totPagesL);

		const srcName = `model.llm.layers.${L}.mlp.experts`;
		writer.writeTensor({ name: `${srcName}.trellis_meta`, sourceName: srcName, encoding: "trellis_meta", shape: [metaOff.totalWords], placement: "gpu" }, [new Uint8Array(metaWords.buffer)]);
		writer.writeTensor({ name: `${srcName}.trellis_index`, sourceName: srcName, encoding: "trellis_index", shape: [E, 4], placement: "cpu" }, [new Uint8Array(indexWords.buffer)]);
		writer.writeTensor({ name: `${srcName}.trellis_blob`, sourceName: srcName, encoding: "trellis_blob", shape: [blobOff >>> 2], placement: "gpu" }, blobChunks);
		if ((L + 1) % 6 === 0) console.log(`  experts L00..L${String(L).padStart(2, "0")} done (${((performance.now() - t0) / 1000).toFixed(1)}s)`);
	}

	const { totalBytes: totalStreamBytes } = writer.finish();
	const totalShardBytes = writer.shards.reduce((a, s) => a + s.bytes, 0);
	const sideBytes = Object.values(outFiles).reduce((a, f) => a + f.bytes, 0);
	const totalBytes = Math.max(totalShardBytes, totalStreamBytes) + sideBytes;
	const manifest = {
		schemaVersion: 1,
		modelId: "inkling-2-mini",
		profile,
		source: {
			repo: "SyzygyResearch/Majorana-1",
			revision,
			baseModel: "thinkingmachines/Inkling-2-Mini@ed40e7da625f594fc9c4990f5f66be24873c22d7",
			// The released v2 manifest has three source fields. Keep its extra hashes in the build log.
			...(baseEmbedMeta && !v2Layout ? {
				embedSource: {
					profile: baseEmbedMeta.profile,
					manifestSha256: baseEmbedMeta.manifestSha256,
					tensorSha256: baseEmbedMeta.tensorSha256,
				},
			} : {}),
		},
		runtimeConfig: {
			engine: "real",
			denseFormat,
			lmHeadFormat: "q4",
			moeFormat: "trellis",
			kvFormat: "kv35_hadamard",
			embedPlacement: "cpu",
			drafterFormat: null,
			maxGlobalPositionsRecommended: 32768,
			trellisConfig: { ...trellisConfig, layerTotalPages },
		},
		shardBytes: SHARD_BYTES,
		totalShardBytes,
		totalBytes,
		files: outFiles,
		shards: writer.shards,
		tensors: writer.tensors,
	};
	const manText = JSON.stringify(manifest, null, 2) + "\n";
	const manSha = createHash("sha256").update(manText).digest("hex");
	writeFileSync(join(outDir, "manifest.json"), manText);
	writeFileSync(join(outDir, "inkling/manifest.json"), manText);
	writeFileSync(join(outDir, `chunks/${manSha}`), manText);
	console.log(`DONE! profile=${profile} total=${(totalBytes / 1073741824).toFixed(3)} GiB shards=${writer.shards.length} tensors=${writer.tensors.length} manifestSha=${manSha} in ${((performance.now() - t0) / 1000).toFixed(1)}s`);
	} catch (err) {
		writer.abort();
		throw err;
	}
}

if (import.meta.main) {
	main().catch((e) => { console.error(e); process.exit(1); });
}
