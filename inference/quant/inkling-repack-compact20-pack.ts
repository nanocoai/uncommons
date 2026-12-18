// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/quant/inkling-repack-compact20-pack.ts
//
// Offline 0-ULP pack repacker: converts an existing shipped `q25` or `mixed` Inkling pack into a native
// pre-packed `compact20` Q25 pack (`runtimeConfig.q25Compact20: true`, tensors `q25_c20_g64_packed` +
// `q25_c20_g64_pal`). Saves 726 MiB on 16gb-q25-v1 (9.05% of Q25 expert bytes, 7.63% of the pack) and skips
// runtime GPU repacking completely while remaining 0-ULP bit-exact.
//
// Every source tensor and side file is SHA-256 verified against the source manifest while streaming.
// Every repacked Q25 bank gets both whole-tensor `sha256` and per-expert `expertSha256` digests so
// progressive Range-read verification works on individual experts. Optional `--verify-roundtrip` unpacks
// every repacked bank via `unpackCompact20ToShippedCpu` and proves bit-for-bit equality against the
// source `q25_packed` and `q25_scales` tensors before writing.
//
//   bun inference/quant/inkling-repack-compact20-pack.ts \
//     --base https://models.uncommons-sandbox.dev/models/inkling-2-mini/16gb-q25-v1/ \
//     --profile 8gb-q25-c20-v1 --out ./8gb-q25-c20-v1 [--verify-roundtrip] [--plan-only] [--write-root-manifest]
//
// --base accepts an http(s) base URL or a local pack directory. Manifests of profiles listed in
// TRUSTED_INKLING_MANIFEST_PINS must match their pinned SHA-256.

import { mkdir, rename } from "node:fs/promises";
import { join, resolve } from "node:path";
import { parsePreQuantizedPackPlan } from "../loader/inkling-pack-loader.ts";
import { TRUSTED_INKLING_MANIFEST_PINS } from "../loader/local-file-chunk-storage.ts";
import { parseInklingRealConfig } from "../runtime/inkling-real-types.ts";
import {
	Q25_COMPACT20_PALETTE_BYTES_PER_EXPERT,
	Q25_COMPACT20_PALETTE_WORDS_PER_EXPERT,
	q25Compact20ByteLength,
	q25Compact20PackedByteLength,
	q25Compact20PalByteLength,
	repackQ25ToCompact20Cpu,
	unpackCompact20ToShippedCpu,
} from "./inkling-q25-compact20.ts";

const ALIGN = 256; // PACK_TENSOR_ALIGN_BYTES in inference/loader/inkling-pack-loader.ts
const READ_CHUNK = 16 * 1024 * 1024;
const PROFILE_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;
const SHA256_RE = /^[0-9a-f]{64}$/;
const Q25_EXPERT_TENSOR_RE = /^model\.llm\.layers\.(\d+)\.mlp\.experts\.(w13|w2)_weight\.q25_(packed|scales)$/;

export interface RepackPackObj {
	file: string;
	bytes: number;
	sha256: string;
}

export interface RepackPackTensor {
	name: string;
	sourceName: string;
	encoding: string;
	shape: number[];
	bytes: number;
	globalOffset: number;
	shardIndex: number;
	shardOffset: number;
	shardSpan: number;
	sha256: string;
	placement?: string;
	expertSha256?: string[];
	chunkBytes?: number;
	chunkSha256?: string[];
	[k: string]: unknown;
}

export interface RepackPackManifest {
	schemaVersion: 1;
	modelId: string;
	profile: string;
	shardBytes: number;
	totalShardBytes?: number;
	totalBytes?: number;
	files: Record<string, RepackPackObj>;
	shards: (RepackPackObj & { index: number })[];
	tensors: RepackPackTensor[];
	runtimeConfig: Record<string, unknown>;
	source?: Record<string, unknown>;
	[k: string]: unknown;
}

export interface OpenedPack {
	base: string;
	manifest: RepackPackManifest;
	manifestSha256: string;
}

export interface RepackCompact20Args {
	base: string;
	profile: string;
	outDir: string;
	shardBytes?: number;
	planOnly: boolean;
	verifyRoundtrip: boolean;
	writeRootManifest: boolean;
}

export type Compact20RepackEntry =
	| {
			kind: "copy";
			source: RepackPackTensor;
			planned: RepackPackTensor;
	  }
	| {
			kind: "repack_q25";
			layerIdx: number;
			matrix: "w13" | "w2";
			sourceName: string;
			experts: number;
			rowsPerExpert: number;
			groupsPerRow: number;
			cols: number;
			packedSource: RepackPackTensor;
			scalesSource: RepackPackTensor;
			plannedPacked: RepackPackTensor;
			plannedPal: RepackPackTensor;
	  };

export interface Compact20RepackPlan {
	moeFormat: "q25" | "mixed";
	mixedQ3Layers?: number[];
	shardBytes: number;
	shardCount: number;
	streamBytes: number;
	sourceStreamBytes: number;
	savedBytes: number;
	repackedBankCount: number;
	entries: Compact20RepackEntry[];
	tensors: RepackPackTensor[];
}

export interface RepackCompact20Result {
	profile: string;
	planOnly: boolean;
	verifyRoundtrip: boolean;
	writeRootManifest: boolean;
	moeFormat: "q25" | "mixed";
	repackedBanks: number;
	maxUniqueScales: number | null;
	tensors: number;
	shards: number;
	streamBytes: number;
	savedBytes: number;
	totalBytes: number;
	checkpointFiles: number;
	manifestSha256: string | null;
	baseManifestSha256: string;
}

const sha256Hex = (b: Uint8Array): string => new Bun.CryptoHasher("sha256").update(b).digest("hex");
const isUrl = (s: string): boolean => /^https?:\/\//.test(s);

function assertSha256(label: string, val: unknown): string {
	if (typeof val !== "string" || !SHA256_RE.test(val)) {
		throw new RangeError(`${label} must be a 64-char lowercase hex sha256 (got ${JSON.stringify(val)})`);
	}
	return val;
}

function assertPositiveInt(label: string, val: unknown): number {
	if (typeof val !== "number" || !Number.isSafeInteger(val) || val <= 0) {
		throw new RangeError(`${label} must be a positive safe integer (got ${String(val)})`);
	}
	return val;
}

function assertNonNegativeInt(label: string, val: unknown): number {
	if (typeof val !== "number" || !Number.isSafeInteger(val) || val < 0) {
		throw new RangeError(`${label} must be a non-negative safe integer (got ${String(val)})`);
	}
	return val;
}

function assertSafePackRelPath(label: string, val: unknown): string {
	if (typeof val !== "string" || val.length === 0 || val.startsWith("/") || val.startsWith("\\")) {
		throw new RangeError(`${label} must be a non-empty relative path (got ${JSON.stringify(val)})`);
	}
	if (/[?#:]/.test(val)) {
		throw new RangeError(`${label} contains forbidden URI/scheme character (${JSON.stringify(val)})`);
	}
	const parts = val.split(/[\\/]/);
	if (parts.some((p) => p === "" || p === "." || p === "..")) {
		throw new RangeError(`${label} contains unsafe path segment (${JSON.stringify(val)})`);
	}
	return val;
}

function toAlignedU32(bytes: Uint8Array, label: string): Uint32Array {
	if (bytes.byteLength % 4 !== 0) {
		throw new RangeError(`${label} byte length (${bytes.byteLength}) must be a multiple of 4`);
	}
	if (bytes.byteOffset % 4 === 0) {
		return new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
	}
	const copy = new Uint8Array(bytes.byteLength);
	copy.set(bytes);
	return new Uint32Array(copy.buffer, 0, copy.byteLength / 4);
}

function computeExpertSha256(bytes: Uint8Array, experts: number, label: string): string[] {
	if (bytes.byteLength % experts !== 0) {
		throw new RangeError(`${label} byte length (${bytes.byteLength}) is not divisible by experts (${experts})`);
	}
	const perExpertBytes = bytes.byteLength / experts;
	const hashes: string[] = new Array(experts);
	for (let e = 0; e < experts; e++) {
		const start = e * perExpertBytes;
		hashes[e] = sha256Hex(bytes.subarray(start, start + perExpertBytes));
	}
	return hashes;
}

function checkpointSideFileName(key: string, file: string): string {
	if (!file.startsWith("chunks/")) return file;
	if (key === "config") return "config.json";
	if (key === "tokenizer") return "tokenizer.json";
	if (key === "quantizationConfig") return "hf_quant_config.json";
	return `${key}.json`;
}

function checkpointSideFileRole(key: string): string {
	if (key === "config") return "config";
	if (key === "tokenizer") return "tokenizer";
	return "quant_config";
}

// Planning never reads the weights. Neither entry point may certify it or publish its placeholders.
function validateRepackOptions(args: RepackCompact20Args): void {
	const { base, profile, outDir, planOnly, writeRootManifest, verifyRoundtrip, shardBytes } = args;
	if (!base || !outDir) throw new Error("Missing base or output directory");
	if (!profile || !PROFILE_RE.test(profile)) {
		throw new Error(`Invalid --profile ${JSON.stringify(profile)} (expected ${PROFILE_RE})`);
	}
	if (planOnly && writeRootManifest) {
		throw new Error("--write-root-manifest cannot be combined with --plan-only");
	}
	if (planOnly && verifyRoundtrip) {
		throw new Error("--verify-roundtrip cannot be combined with --plan-only");
	}
	if (shardBytes !== undefined) validateShardBytes(shardBytes);
}

function validateShardBytes(shardBytes: number): void {
	if (!Number.isSafeInteger(shardBytes) || shardBytes < ALIGN || shardBytes % ALIGN !== 0) {
		throw new RangeError(`--shard-bytes (${shardBytes}) must be a safe integer >= ${ALIGN} divisible by ${ALIGN}`);
	}
}

/** Strict CLI parser (same rules as inkling-compose-mixed-pack.ts: no unknown/repeated/--flag=value args). */
export function parseRepackCompact20Args(argv: readonly string[]): RepackCompact20Args {
	const VALUE_FLAGS = new Set(["base", "profile", "out", "shard-bytes"]);
	const BOOL_FLAGS = new Set(["plan-only", "verify-roundtrip", "write-root-manifest"]);
	const seen = new Set<string>();
	const values = new Map<string, string>();

	for (let i = 0; i < argv.length; i++) {
		const tok = argv[i]!;
		const name = tok.startsWith("--") ? tok.slice(2) : null;
		if (name === null || (!VALUE_FLAGS.has(name) && !BOOL_FLAGS.has(name))) {
			throw new Error(`Unexpected argument ${JSON.stringify(tok)} (use "--flag value"; "--flag=value" is not supported)`);
		}
		if (seen.has(name)) throw new Error(`--${name} given more than once`);
		seen.add(name);
		if (VALUE_FLAGS.has(name)) {
			const value = argv[++i];
			if (!value || value.startsWith("-")) {
				throw new Error(`--${name} requires a value (prefix dash-leading paths with ./)`);
			}
			values.set(name, value);
		}
	}

	const base = values.get("base");
	const profile = values.get("profile");
	const outDir = values.get("out");
	if (!base || !profile || !outDir) {
		throw new Error(
			"Usage: --base <pack> --profile <id> --out <dir> [--shard-bytes <n>] [--verify-roundtrip] [--plan-only] [--write-root-manifest]",
		);
	}
	const planOnly = seen.has("plan-only");
	const verifyRoundtrip = seen.has("verify-roundtrip");
	const writeRootManifest = seen.has("write-root-manifest");
	let shardBytes: number | undefined;
	const rawShardBytes = values.get("shard-bytes");
	if (rawShardBytes !== undefined) {
		if (!/^\d+$/.test(rawShardBytes)) {
			throw new RangeError(`--shard-bytes must be a positive integer multiple of ${ALIGN} (got ${JSON.stringify(rawShardBytes)})`);
		}
		shardBytes = Number(rawShardBytes);
	}

	const args = { base, profile, outDir, shardBytes, planOnly, verifyRoundtrip, writeRootManifest };
	validateRepackOptions(args);
	return args;
}

async function readRange(base: string, file: string, start: number, end: number): Promise<Uint8Array> {
	if (!isUrl(base)) {
		const b = new Uint8Array(await Bun.file(join(base, file)).slice(start, end).arrayBuffer());
		if (b.byteLength !== end - start) {
			throw new Error(`Short local read for ${file}: ${b.byteLength} of ${end - start}`);
		}
		return b;
	}
	for (let attempt = 0; ; attempt++) {
		try {
			const r = await fetch(base + file, { headers: { Range: `bytes=${start}-${end - 1}` } });
			if (r.status !== 206) throw new Error(`HTTP ${r.status} for ${file} [${start}, ${end})`);
			const b = new Uint8Array(await r.arrayBuffer());
			if (b.byteLength !== end - start) throw new Error(`Short read for ${file}: ${b.byteLength} of ${end - start}`);
			return b;
		} catch (err) {
			if (attempt >= 4) throw err;
			await Bun.sleep(1000 * 4 ** attempt);
		}
	}
}

async function readWhole(base: string, file: string): Promise<Uint8Array> {
	if (!isUrl(base)) return new Uint8Array(await Bun.file(join(base, file)).arrayBuffer());
	for (let attempt = 0; ; attempt++) {
		try {
			const r = await fetch(base + file);
			if (!r.ok) throw new Error(`HTTP ${r.status} for ${base + file}`);
			return new Uint8Array(await r.arrayBuffer());
		} catch (err) {
			if (attempt >= 4) throw err;
			await Bun.sleep(1000 * 4 ** attempt);
		}
	}
}

async function writeFileAtomic(path: string, data: Uint8Array): Promise<void> {
	const tmp = `${path}.part`;
	await Bun.write(tmp, data);
	await rename(tmp, path);
}

export async function openPack(base: string): Promise<OpenedPack> {
	const b = isUrl(base) ? base.replace(/\/*$/, "/") : base;
	const bytes = await readWhole(b, "manifest.json");
	const manifest = JSON.parse(new TextDecoder().decode(bytes)) as RepackPackManifest;
	const manifestSha256 = sha256Hex(bytes);
	const pin = TRUSTED_INKLING_MANIFEST_PINS[manifest.profile];
	if (pin && pin.manifestSha256 !== manifestSha256) {
		throw new Error(`${manifest.profile} manifest sha ${manifestSha256} does not match the trusted pin ${pin.manifestSha256}`);
	}
	return { base: b, manifest, manifestSha256 };
}

/** Stream one tensor's bytes out of its source pack while verifying the tensor SHA-256. */
export async function* tensorBytes(pack: OpenedPack, t: RepackPackTensor): AsyncGenerator<Uint8Array> {
	const { shardBytes, shards } = pack.manifest;
	const streamLimit = shards.length === 0 ? 0 : (shards.length - 1) * shardBytes + shards[shards.length - 1]!.bytes;
	if (t.globalOffset < 0 || t.bytes < 0 || t.globalOffset + t.bytes > streamLimit) {
		throw new RangeError(`Tensor ${t.name} [${t.globalOffset}, ${t.globalOffset + t.bytes}) exceeds pack stream (${streamLimit})`);
	}
	const hasher = new Bun.CryptoHasher("sha256");
	for (let off = t.globalOffset, end = t.globalOffset + t.bytes; off < end; ) {
		const shardIdx = Math.floor(off / shardBytes);
		const shard = shards[shardIdx];
		if (!shard) throw new RangeError(`Tensor ${t.name} references missing shard ${shardIdx}`);
		const inShard = off - shardIdx * shardBytes;
		const n = Math.min(READ_CHUNK, end - off, shard.bytes - inShard);
		if (n <= 0) throw new RangeError(`Tensor ${t.name} exceeds shard ${shardIdx} length (${shard.bytes})`);
		const b = await readRange(pack.base, shard.file, inShard, inShard + n);
		hasher.update(b);
		yield b;
		off += n;
	}
	const got = hasher.digest("hex");
	if (got !== t.sha256) throw new Error(`${t.name}: sha256 ${got} != manifest ${t.sha256}`);
}

async function readVerifiedTensor(pack: OpenedPack, t: RepackPackTensor): Promise<Uint8Array> {
	const out = new Uint8Array(t.bytes);
	let pos = 0;
	for await (const chunk of tensorBytes(pack, t)) {
		out.set(chunk, pos);
		pos += chunk.byteLength;
	}
	if (pos !== t.bytes) {
		throw new Error(`${t.name}: read ${pos} bytes, expected ${t.bytes}`);
	}
	return out;
}

/**
 * Validate a source pack manifest and build the deterministic 256-byte-aligned tensor layout for
 * repacking every Q25 expert bank (`q25_g64_packed` + `q25_g64_scales`) into native pre-packed
 * `compact20` (`q25_c20_g64_packed` + `q25_c20_g64_pal`).
 */
export function planCompact20RepackTensors(
	manifest: RepackPackManifest,
	shardBytesOverride?: number,
): Compact20RepackPlan {
	if (!manifest || typeof manifest !== "object" || manifest.schemaVersion !== 1) {
		throw new RangeError(`Unsupported manifest schemaVersion (${String(manifest?.schemaVersion)})`);
	}
	if (!Array.isArray(manifest.shards) || manifest.shards.length === 0) {
		throw new RangeError("Source pack manifest must contain at least one shard");
	}
	if (!Array.isArray(manifest.tensors) || manifest.tensors.length === 0) {
		throw new RangeError("Source pack manifest must contain at least one tensor");
	}
	const srcShardBytes = assertPositiveInt("manifest.shardBytes", manifest.shardBytes);
	for (let i = 0; i < manifest.shards.length; i++) {
		const s = manifest.shards[i]!;
		if (!s || typeof s !== "object") throw new RangeError(`manifest.shards[${i}] must be an object`);
		if (s.index !== i) throw new RangeError(`manifest.shards[${i}].index (${String(s.index)}) != ${i}`);
		assertSafePackRelPath(`manifest.shards[${i}].file`, s.file);
		assertSha256(`manifest.shards[${i}].sha256`, s.sha256);
		const sb = assertPositiveInt(`manifest.shards[${i}].bytes`, s.bytes);
		const isLast = i === manifest.shards.length - 1;
		if ((!isLast && sb !== srcShardBytes) || (isLast && sb > srcShardBytes)) {
			throw new RangeError(`manifest.shards[${i}].bytes (${sb}) invalid for shardBytes (${srcShardBytes})`);
		}
	}
	if (!manifest.files || typeof manifest.files !== "object" || Array.isArray(manifest.files)) {
		throw new RangeError("Source pack manifest is missing files map");
	}
	if (!manifest.files.config) {
		throw new RangeError("Source pack manifest is missing files.config");
	}
	for (const [k, o] of Object.entries(manifest.files)) {
		if (!o || typeof o !== "object") throw new RangeError(`manifest.files.${k} must be an object`);
		assertSafePackRelPath(`manifest.files.${k}.file`, o.file);
		assertNonNegativeInt(`manifest.files.${k}.bytes`, o.bytes);
		assertSha256(`manifest.files.${k}.sha256`, o.sha256);
	}
	const sourceStreamBytes =
		(manifest.shards.length - 1) * srcShardBytes + manifest.shards[manifest.shards.length - 1]!.bytes;
	const shardBytes = shardBytesOverride ?? srcShardBytes;
	validateShardBytes(shardBytes);
	const rc = manifest.runtimeConfig;
	if (!rc || typeof rc !== "object" || Array.isArray(rc)) {
		throw new RangeError("Source pack manifest is missing runtimeConfig");
	}
	if (rc.moeFormat !== "q25" && rc.moeFormat !== "mixed") {
		throw new RangeError(`Source pack moeFormat must be "q25" or "mixed" (got ${JSON.stringify(rc.moeFormat)})`);
	}
	if (rc.q25Compact20 !== undefined && typeof rc.q25Compact20 !== "boolean") {
		throw new RangeError(`Invalid source runtimeConfig.q25Compact20 (${String(rc.q25Compact20)})`);
	}
	if (rc.q25Compact20 === true) {
		throw new RangeError("Source pack is already pre-packed with runtimeConfig.q25Compact20=true");
	}
	let mixedQ3Layers: number[] | undefined;
	const mixedQ3Set = new Set<number>();
	if (rc.moeFormat === "mixed") {
		if (!Array.isArray(rc.mixedQ3Layers) || rc.mixedQ3Layers.length === 0) {
			throw new RangeError('Mixed source pack requires a non-empty runtimeConfig.mixedQ3Layers array');
		}
		mixedQ3Layers = [];
		for (const l of rc.mixedQ3Layers) {
			const prev = mixedQ3Layers.length > 0 ? mixedQ3Layers[mixedQ3Layers.length - 1]! : -1;
			if (typeof l !== "number" || !Number.isSafeInteger(l) || l <= prev) {
				throw new RangeError("Source runtimeConfig.mixedQ3Layers must be strictly ascending non-negative integers");
			}
			mixedQ3Layers.push(l);
			mixedQ3Set.add(l);
		}
	}

	const seenNames = new Set<string>();
	const q25Banks = new Map<
		string,
		{
			layerIdx: number;
			matrix: "w13" | "w2";
			packed?: RepackPackTensor;
			scales?: RepackPackTensor;
		}
	>();

	for (const t of manifest.tensors) {
		if (!t || typeof t !== "object" || typeof t.name !== "string" || t.name.length === 0) {
			throw new RangeError("Source manifest contains a tensor with missing name");
		}
		if (seenNames.has(t.name)) {
			throw new RangeError(`Duplicate tensor name "${t.name}" in source manifest`);
		}
		seenNames.add(t.name);
		assertNonNegativeInt(`${t.name}.bytes`, t.bytes);
		assertNonNegativeInt(`${t.name}.globalOffset`, t.globalOffset);
		if (t.globalOffset + t.bytes > sourceStreamBytes) {
			throw new RangeError(
				`Tensor "${t.name}" [${t.globalOffset}, ${t.globalOffset + t.bytes}) exceeds source pack stream (${sourceStreamBytes})`,
			);
		}
		assertSha256(`${t.name}.sha256`, t.sha256);

		if (t.encoding === "q25_c20_g64_packed" || t.encoding === "q25_c20_g64_pal") {
			throw new RangeError(`Source manifest already contains compact20 tensor "${t.name}" (${t.encoding})`);
		}

		const m = Q25_EXPERT_TENSOR_RE.exec(t.name);
		const isQ25Enc = t.encoding === "q25_g64_packed" || t.encoding === "q25_g64_scales";
		if (Boolean(m) !== isQ25Enc) {
			throw new RangeError(
				`Tensor "${t.name}" encoding (${t.encoding}) does not match Q25 expert tensor naming contract`,
			);
		}
		if (!m) continue;

		const layerIdx = Number(m[1]);
		const matrix = m[2] as "w13" | "w2";
		const role = m[3] as "packed" | "scales";
		const expectedEnc = role === "packed" ? "q25_g64_packed" : "q25_g64_scales";
		if (t.encoding !== expectedEnc) {
			throw new RangeError(`Tensor "${t.name}" has encoding "${t.encoding}", expected "${expectedEnc}"`);
		}
		const expectedSourceName = `model.llm.layers.${layerIdx}.mlp.experts.${matrix}_weight`;
		if (t.sourceName !== expectedSourceName) {
			throw new RangeError(`Tensor "${t.name}" sourceName "${t.sourceName}" != "${expectedSourceName}"`);
		}
		if (mixedQ3Set.has(layerIdx)) {
			throw new RangeError(`Q25 expert tensor "${t.name}" conflicts with mixedQ3Layers (${layerIdx})`);
		}
		let bank = q25Banks.get(expectedSourceName);
		if (!bank) {
			bank = { layerIdx, matrix };
			q25Banks.set(expectedSourceName, bank);
		}
		if (role === "packed") {
			if (bank.packed) throw new RangeError(`Duplicate Q25 packed tensor for "${expectedSourceName}"`);
			bank.packed = t;
		} else {
			if (bank.scales) throw new RangeError(`Duplicate Q25 scales tensor for "${expectedSourceName}"`);
			bank.scales = t;
		}
	}

	if (q25Banks.size === 0) {
		throw new RangeError("Source pack contains zero Q25 expert banks to repack");
	}

	// Validate every paired Q25 bank's shape and byte lengths up front.
	const validatedBanks = new Map<
		string,
		{
			layerIdx: number;
			matrix: "w13" | "w2";
			packed: RepackPackTensor;
			scales: RepackPackTensor;
			experts: number;
			rowsPerExpert: number;
			groupsPerRow: number;
			cols: number;
			packedWords: number;
			c20PackedBytes: number;
			c20PalBytes: number;
		}
	>();

	for (const [sourceName, bank] of q25Banks) {
		if (!bank.packed || !bank.scales) {
			throw new RangeError(
				`Incomplete Q25 expert bank "${sourceName}": missing ${bank.packed ? "q25_scales" : "q25_packed"}`,
			);
		}
		if (!Array.isArray(bank.packed.shape) || bank.packed.shape.length !== 3) {
			throw new RangeError(`${bank.packed.name} shape must be [experts, rowsPerExpert, packedWords]`);
		}
		const experts = assertPositiveInt(`${bank.packed.name}.shape[0]`, bank.packed.shape[0]);
		const rowsPerExpert = assertPositiveInt(`${bank.packed.name}.shape[1]`, bank.packed.shape[1]);
		const packedWords = assertPositiveInt(`${bank.packed.name}.shape[2]`, bank.packed.shape[2]);
		if (packedWords % 5 !== 0) {
			throw new RangeError(`${bank.packed.name} packedWords (${packedWords}) must be divisible by 5`);
		}
		const groupsPerRow = packedWords / 5;
		if (groupsPerRow % 2 !== 0) {
			throw new RangeError(`${bank.packed.name} groupsPerRow (${groupsPerRow}) must be even (cols divisible by 128)`);
		}
		const cols = groupsPerRow * 64;
		const expectedPackedBytes = experts * rowsPerExpert * packedWords * 4;
		if (bank.packed.bytes !== expectedPackedBytes) {
			throw new RangeError(`${bank.packed.name} bytes (${bank.packed.bytes}) != expected ${expectedPackedBytes}`);
		}
		const expectedScaleWords = groupsPerRow / 2;
		if (
			!Array.isArray(bank.scales.shape) ||
			bank.scales.shape.length !== 3 ||
			bank.scales.shape[0] !== experts ||
			bank.scales.shape[1] !== rowsPerExpert ||
			bank.scales.shape[2] !== expectedScaleWords
		) {
			throw new RangeError(
				`${bank.scales.name} shape (${JSON.stringify(bank.scales.shape)}) != expected [${experts},${rowsPerExpert},${expectedScaleWords}]`,
			);
		}
		const expectedScaleBytes = experts * rowsPerExpert * expectedScaleWords * 4;
		if (bank.scales.bytes !== expectedScaleBytes) {
			throw new RangeError(`${bank.scales.name} bytes (${bank.scales.bytes}) != expected ${expectedScaleBytes}`);
		}
		const c20PackedBytes = q25Compact20PackedByteLength(experts, rowsPerExpert, cols);
		const c20PalBytes = q25Compact20PalByteLength(experts);
		if (c20PackedBytes !== expectedPackedBytes || c20PackedBytes + c20PalBytes !== q25Compact20ByteLength(experts, rowsPerExpert, cols)) {
			throw new RangeError(`compact20 byte length accounting mismatch for "${sourceName}"`);
		}
		validatedBanks.set(sourceName, {
			layerIdx: bank.layerIdx,
			matrix: bank.matrix,
			packed: bank.packed,
			scales: bank.scales,
			experts,
			rowsPerExpert,
			groupsPerRow,
			cols,
			packedWords,
			c20PackedBytes,
			c20PalBytes,
		});
	}

	let offset = 0;
	const place = (bytes: number): { globalOffset: number; shardIndex: number; shardOffset: number; shardSpan: number } => {
		offset = Math.ceil(offset / ALIGN) * ALIGN;
		const globalOffset = offset;
		const shardIndex = Math.floor(globalOffset / shardBytes);
		const shardOffset = globalOffset - shardIndex * shardBytes;
		const shardSpan = bytes === 0 ? 1 : Math.floor((globalOffset + bytes - 1) / shardBytes) - shardIndex + 1;
		offset += bytes;
		return { globalOffset, shardIndex, shardOffset, shardSpan };
	};

	const entries: Compact20RepackEntry[] = [];
	const tensors: RepackPackTensor[] = [];
	const emittedBanks = new Set<string>();

	for (const t of manifest.tensors) {
		const bank = validatedBanks.get(t.sourceName);
		if (!bank || (t.encoding !== "q25_g64_packed" && t.encoding !== "q25_g64_scales")) {
			const loc = place(t.bytes);
			const planned: RepackPackTensor = { ...t, ...loc };
			entries.push({ kind: "copy", source: t, planned });
			tensors.push(planned);
			continue;
		}
		if (emittedBanks.has(t.sourceName)) continue;
		emittedBanks.add(t.sourceName);

		const packedName = `${t.sourceName}.q25_c20_packed`;
		const palName = `${t.sourceName}.q25_c20_pal`;
		const placement = bank.packed.placement ?? "gpu";
		const packedLoc = place(bank.c20PackedBytes);
		const plannedPacked: RepackPackTensor = {
			name: packedName,
			sourceName: t.sourceName,
			encoding: "q25_c20_g64_packed",
			shape: [bank.experts, bank.rowsPerExpert, bank.packedWords],
			bytes: bank.c20PackedBytes,
			...packedLoc,
			sha256: sha256Hex(new TextEncoder().encode(`plan-only:${packedName}`)),
			placement,
		};
		const palLoc = place(bank.c20PalBytes);
		const plannedPal: RepackPackTensor = {
			name: palName,
			sourceName: t.sourceName,
			encoding: "q25_c20_g64_pal",
			shape: [bank.experts, Q25_COMPACT20_PALETTE_WORDS_PER_EXPERT],
			bytes: bank.c20PalBytes,
			...palLoc,
			sha256: sha256Hex(new TextEncoder().encode(`plan-only:${palName}`)),
			placement,
		};
		entries.push({
			kind: "repack_q25",
			layerIdx: bank.layerIdx,
			matrix: bank.matrix,
			sourceName: t.sourceName,
			experts: bank.experts,
			rowsPerExpert: bank.rowsPerExpert,
			groupsPerRow: bank.groupsPerRow,
			cols: bank.cols,
			packedSource: bank.packed,
			scalesSource: bank.scales,
			plannedPacked,
			plannedPal,
		});
		tensors.push(plannedPacked, plannedPal);
	}

	const streamBytes = offset;
	const shardCount = Math.ceil(streamBytes / shardBytes);

	return {
		moeFormat: rc.moeFormat,
		...(mixedQ3Layers ? { mixedQ3Layers } : {}),
		shardBytes,
		shardCount,
		streamBytes,
		sourceStreamBytes,
		savedBytes: sourceStreamBytes - streamBytes,
		repackedBankCount: validatedBanks.size,
		entries,
		tensors,
	};
}

/** Verify `repackQ25ToCompact20Cpu` round-trips bit-for-bit to shipped `q25_packed` + `q25_scales`. */
export function verifyCompact20RoundTripCpu(
	sourceName: string,
	shippedPacked: Uint32Array,
	shippedScales: Uint32Array,
	c20Packed: Uint32Array,
	c20Pal: Uint32Array,
	experts: number,
	rowsPerExpert: number,
	groupsPerRow: number,
): void {
	const unpacked = unpackCompact20ToShippedCpu(c20Packed, c20Pal, experts, rowsPerExpert, groupsPerRow);
	if (unpacked.packed.length !== shippedPacked.length) {
		throw new Error(`${sourceName}: round-trip packed length ${unpacked.packed.length} != ${shippedPacked.length}`);
	}
	for (let i = 0; i < shippedPacked.length; i++) {
		if (unpacked.packed[i] !== shippedPacked[i]) {
			throw new Error(
				`${sourceName}: round-trip packed mismatch at u32[${i}] (got 0x${unpacked.packed[i]!.toString(16)}, expected 0x${shippedPacked[i]!.toString(16)})`,
			);
		}
	}
	if (unpacked.scales.length !== shippedScales.length) {
		throw new Error(`${sourceName}: round-trip scales length ${unpacked.scales.length} != ${shippedScales.length}`);
	}
	for (let i = 0; i < shippedScales.length; i++) {
		if (unpacked.scales[i] !== shippedScales[i]) {
			throw new Error(
				`${sourceName}: round-trip scales mismatch at u32[${i}] (got 0x${unpacked.scales[i]!.toString(16)}, expected 0x${shippedScales[i]!.toString(16)})`,
			);
		}
	}
}

export async function repackCompact20Pack(options: RepackCompact20Args): Promise<RepackCompact20Result> {
	const args = { ...options };
	validateRepackOptions(args);
	if (!isUrl(args.base) && resolve(args.outDir) === resolve(args.base)) {
		throw new Error("--out must not be the same directory as --base");
	}
	const base = await openPack(args.base);
	const bm = base.manifest;
	const plan = planCompact20RepackTensors(bm, args.shardBytes);

	// Verify config.json up front (fail-closed before spending time streaming gigabytes of shards).
	const cfgObj = bm.files.config!;
	const configBytes = await readWhole(base.base, cfgObj.file);
	if (configBytes.byteLength !== cfgObj.bytes) {
		throw new Error(`files.config: byte length ${configBytes.byteLength} != manifest ${cfgObj.bytes}`);
	}
	const cfgSha = sha256Hex(configBytes);
	if (cfgSha !== cfgObj.sha256) throw new Error(`files.config: sha256 ${cfgSha} != manifest ${cfgObj.sha256}`);
	const cfg = parseInklingRealConfig(JSON.parse(new TextDecoder().decode(configBytes)));

	await mkdir(join(args.outDir, "chunks"), { recursive: true });
	const shards: (RepackPackObj & { index: number })[] = [];
	const outTensors: RepackPackTensor[] = [];
	let globalMaxUniqueScales: number | null = null;

	if (args.planOnly) {
		for (let i = 0; i < plan.shardCount; i++) {
			const bytes = Math.min(plan.shardBytes, plan.streamBytes - i * plan.shardBytes);
			shards.push({
				index: i,
				file: `chunks/plan-only-${i}`,
				bytes,
				sha256: sha256Hex(new TextEncoder().encode(`plan-only-${i}`)),
			});
		}
		outTensors.push(...plan.tensors);
	} else {
		const shardBytes = plan.shardBytes;
		let buf = new Uint8Array(shardBytes);
		let fill = 0;
		let written = 0;

		const flush = async (n: number): Promise<void> => {
			const slice = buf.subarray(0, n);
			const digest = sha256Hex(slice);
			const file = `chunks/${digest}`;
			if (shards.some((s) => s.file === file)) {
				throw new Error(`Two shards share sha ${digest}; the manifest needs unique paths`);
			}
			await writeFileAtomic(join(args.outDir, file), slice);
			shards.push({ index: shards.length, file, bytes: n, sha256: digest });
			buf = new Uint8Array(shardBytes);
			fill = 0;
		};

		const put = async (b: Uint8Array): Promise<void> => {
			for (let i = 0; i < b.byteLength; ) {
				const n = Math.min(b.byteLength - i, shardBytes - fill);
				buf.set(b.subarray(i, i + n), fill);
				fill += n;
				i += n;
				written += n;
				if (fill === shardBytes) await flush(fill);
			}
		};

		const padTo = async (targetOffset: number): Promise<void> => {
			if (written > targetOffset) {
				throw new Error(`Shard cursor (${written}) overran planned tensor offset (${targetOffset})`);
			}
			if (written < targetOffset) {
				await put(new Uint8Array(targetOffset - written));
			}
		};

		let maxUnique = 0;
		let repackedCount = 0;

		for (let i = 0; i < plan.entries.length; i++) {
			const entry = plan.entries[i]!;
			if (entry.kind === "copy") {
				await padTo(entry.planned.globalOffset);
				for await (const chunk of tensorBytes(base, entry.source)) {
					await put(chunk);
				}
				outTensors.push(entry.planned);
			} else {
				const [packedBytes, scalesBytes] = await Promise.all([
					readVerifiedTensor(base, entry.packedSource),
					readVerifiedTensor(base, entry.scalesSource),
				]);
				const packedU32 = toAlignedU32(packedBytes, entry.packedSource.name);
				const scalesU32 = toAlignedU32(scalesBytes, entry.scalesSource.name);
				const repacked = repackQ25ToCompact20Cpu(
					packedU32,
					scalesU32,
					entry.experts,
					entry.rowsPerExpert,
					entry.groupsPerRow,
				);
				if (repacked.maxUniqueScales > maxUnique) maxUnique = repacked.maxUniqueScales;

				if (args.verifyRoundtrip) {
					verifyCompact20RoundTripCpu(
						entry.sourceName,
						packedU32,
						scalesU32,
						repacked.packed,
						repacked.pal,
						entry.experts,
						entry.rowsPerExpert,
						entry.groupsPerRow,
					);
				}

				const outPackedBytes = new Uint8Array(
					repacked.packed.buffer,
					repacked.packed.byteOffset,
					repacked.packed.byteLength,
				);
				const outPalBytes = new Uint8Array(repacked.pal.buffer, repacked.pal.byteOffset, repacked.pal.byteLength);
				if (outPackedBytes.byteLength !== entry.plannedPacked.bytes) {
					throw new Error(`${entry.plannedPacked.name}: repacked bytes ${outPackedBytes.byteLength} != ${entry.plannedPacked.bytes}`);
				}
				if (outPalBytes.byteLength !== entry.plannedPal.bytes) {
					throw new Error(`${entry.plannedPal.name}: repacked bytes ${outPalBytes.byteLength} != ${entry.plannedPal.bytes}`);
				}
				if (outPalBytes.byteLength !== entry.experts * Q25_COMPACT20_PALETTE_BYTES_PER_EXPERT) {
					throw new Error(`${entry.plannedPal.name}: palette byte size mismatch`);
				}

				await padTo(entry.plannedPacked.globalOffset);
				await put(outPackedBytes);
				outTensors.push({
					...entry.plannedPacked,
					sha256: sha256Hex(outPackedBytes),
					expertSha256: computeExpertSha256(outPackedBytes, entry.experts, entry.plannedPacked.name),
				});

				await padTo(entry.plannedPal.globalOffset);
				await put(outPalBytes);
				outTensors.push({
					...entry.plannedPal,
					sha256: sha256Hex(outPalBytes),
					expertSha256: computeExpertSha256(outPalBytes, entry.experts, entry.plannedPal.name),
				});

				repackedCount++;
				if (repackedCount % 12 === 0 || repackedCount === plan.repackedBankCount) {
					console.error(
						`[repack-c20] ${repackedCount}/${plan.repackedBankCount} Q25 banks (maxUniqueScales=${maxUnique}), ${(written / 2 ** 30).toFixed(2)} GiB`,
					);
				}
			}
		}

		if (fill > 0) await flush(fill);
		if (written !== plan.streamBytes) {
			throw new Error(`Wrote ${written} stream bytes, planned ${plan.streamBytes}`);
		}
		if (shards.length !== plan.shardCount) {
			throw new Error(`Wrote ${shards.length} shards, planned ${plan.shardCount}`);
		}
		globalMaxUniqueScales = maxUnique;
	}

	// Copy side files (config, tokenizer, quantizationConfig) verbatim with SHA-256 verification.
	const files: Record<string, RepackPackObj> = {};
	for (const [k, o] of Object.entries(bm.files)) {
		assertSha256(`files.${k}.sha256`, o.sha256);
		const file = `chunks/${o.sha256}`;
		if (!args.planOnly) {
			const b = k === "config" ? configBytes : await readWhole(base.base, o.file);
			if (b.byteLength !== o.bytes) {
				throw new Error(`files.${k}: byte length ${b.byteLength} != manifest ${o.bytes}`);
			}
			const got = sha256Hex(b);
			if (got !== o.sha256) throw new Error(`files.${k}: sha256 ${got} != manifest ${o.sha256}`);
			await writeFileAtomic(join(args.outDir, file), b);
		}
		files[k] = { file, bytes: o.bytes, sha256: o.sha256 };
	}

	const sideBytes = Object.values(files).reduce((a, o) => a + o.bytes, 0);
	const manifest: RepackPackManifest = {
		...bm,
		profile: args.profile,
		shardBytes: plan.shardBytes,
		source: {
			...bm.source,
			repackedCompact20From: {
				profile: bm.profile,
				manifestSha256: base.manifestSha256,
				repackedBanks: plan.repackedBankCount,
				...(globalMaxUniqueScales !== null ? { maxUniqueScales: globalMaxUniqueScales } : {}),
				...(args.verifyRoundtrip ? { roundTripVerified: true } : {}),
			},
		},
		runtimeConfig: { ...bm.runtimeConfig, q25Compact20: true },
		totalShardBytes: plan.streamBytes,
		totalBytes: plan.streamBytes + sideBytes,
		files,
		shards,
		tensors: outTensors,
	};

	// Fail-closed validation against the real browser loader's manifest planner before publishing.
	parsePreQuantizedPackPlan(manifest as unknown as Parameters<typeof parsePreQuantizedPackPlan>[0], cfg);

	const manifestBytes = new TextEncoder().encode(JSON.stringify(manifest));
	const manifestSha256 = sha256Hex(manifestBytes);
	await writeFileAtomic(
		join(args.outDir, args.planOnly ? "manifest.plan.json" : `chunks/${manifestSha256}`),
		manifestBytes,
	);
	if (args.writeRootManifest) {
		await writeFileAtomic(join(args.outDir, "manifest.json"), manifestBytes);
	}

	const cpFiles = [
		{ path: "inkling/manifest.json", role: "manifest", bytes: manifestBytes.byteLength, sha256: manifestSha256 },
		...Object.entries(bm.files).map(([k, o]) => ({
			path: `inkling/${checkpointSideFileName(k, o.file)}`,
			role: checkpointSideFileRole(k),
			bytes: o.bytes,
			sha256: o.sha256,
		})),
		...shards.map((s) => ({
			path: `inkling/shards/shard-${String(s.index).padStart(4, "0")}.bin`,
			role: "weights_shard",
			bytes: s.bytes,
			sha256: s.sha256,
			chunk_index: s.index,
			total_chunks: shards.length,
		})),
	];
	await writeFileAtomic(
		join(args.outDir, args.planOnly ? "checkpoint-files.plan.json" : "checkpoint-files.json"),
		new TextEncoder().encode(JSON.stringify(cpFiles, null, 1)),
	);

	return {
		profile: args.profile,
		planOnly: args.planOnly,
		verifyRoundtrip: args.verifyRoundtrip,
		writeRootManifest: args.writeRootManifest,
		moeFormat: plan.moeFormat,
		repackedBanks: plan.repackedBankCount,
		maxUniqueScales: globalMaxUniqueScales,
		tensors: outTensors.length,
		shards: shards.length,
		streamBytes: plan.streamBytes,
		savedBytes: plan.savedBytes,
		totalBytes: manifest.totalBytes ?? plan.streamBytes + sideBytes,
		checkpointFiles: cpFiles.length,
		manifestSha256: args.planOnly ? null : manifestSha256,
		baseManifestSha256: base.manifestSha256,
	};
}

async function main(argv: string[]): Promise<void> {
	const args = parseRepackCompact20Args(argv);
	const result = await repackCompact20Pack(args);
	console.log(JSON.stringify(result));
}

if (import.meta.main) await main(process.argv.slice(2));
