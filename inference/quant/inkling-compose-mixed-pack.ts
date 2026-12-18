// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/quant/inkling-compose-mixed-pack.ts
//
// Compose a mixed Q3/Q25 expert pack from two published packs of the same checkpoint, with zero re-quantization:
// every tensor comes from `--base` (e.g. 16gb-q25-v1) except the expert banks of `--q3-layers`, which are copied from
// `--q3-from` (e.g. m5-spec-v1). Every copied tensor is SHA-256 checked against its source manifest while streaming.
// The output is content-addressed for checkpoint_pack (`chunks/<sha256>`), so the existing loader opens it with
// `{ base: "<cdn>/packs/<pack_id>/", manifestUrl: "<cdn>/packs/<pack_id>/chunks/<manifest sha>" }`.
//
//   bun inference/quant/inkling-compose-mixed-pack.ts \
//     --base https://models.uncommons-sandbox.dev/models/inkling-2-mini/16gb-q25-v1/ \
//     --q3-from https://models.uncommons-sandbox.dev/models/inkling-2-mini/m5-spec-v1/ \
//     --profile 16gb-mixed8-v1 --out ./16gb-mixed8-v1 [--q3-layers 0,5,11,17,20,21,22,23] [--plan-only]
//
// --base/--q3-from accept an https base URL or a local pack directory. Manifests of profiles listed in
// TRUSTED_INKLING_MANIFEST_PINS must match their pinned SHA-256.

import { mkdir, rename } from "node:fs/promises";
import { join } from "node:path";
import { TRUSTED_INKLING_MANIFEST_PINS } from "../loader/local-file-chunk-storage.ts";
import { planInklingMixedQuantization } from "./inkling-mixed-moe-quant.ts";

const ALIGN = 256; // PACK_TENSOR_ALIGN_BYTES in inference/loader/inkling-pack-loader.ts
const READ_CHUNK = 16 * 1024 * 1024;

interface Obj { file: string; bytes: number; sha256: string }
interface Tensor { name: string; sourceName: string; bytes: number; globalOffset: number; shardIndex: number; shardOffset: number; shardSpan: number; sha256: string; [k: string]: unknown }
interface Manifest { schemaVersion: 1; modelId: string; profile: string; shardBytes: number; files: Record<string, Obj>; shards: (Obj & { index: number })[]; tensors: Tensor[]; runtimeConfig: Record<string, unknown>; source?: Record<string, unknown>; [k: string]: unknown }
interface Pack { base: string; manifest: Manifest; manifestSha256: string }

const hex = (b: ArrayBuffer | Uint8Array) => Buffer.from(b instanceof Uint8Array ? b : new Uint8Array(b)).toString("hex");
const sha256 = (b: Uint8Array) => new Bun.CryptoHasher("sha256").update(b).digest("hex");
const isUrl = (s: string) => /^https?:\/\//.test(s);

async function readRange(base: string, file: string, start: number, end: number): Promise<Uint8Array> {
	if (!isUrl(base)) return new Uint8Array(await Bun.file(join(base, file)).slice(start, end).arrayBuffer());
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
	const r = await fetch(base + file);
	if (!r.ok) throw new Error(`HTTP ${r.status} for ${base + file}`);
	return new Uint8Array(await r.arrayBuffer());
}

export async function openPack(base: string): Promise<Pack> {
	const b = isUrl(base) ? base.replace(/\/*$/, "/") : base;
	const bytes = await readWhole(b, "manifest.json");
	const manifest = JSON.parse(new TextDecoder().decode(bytes)) as Manifest;
	const manifestSha256 = sha256(bytes);
	const pin = TRUSTED_INKLING_MANIFEST_PINS[manifest.profile];
	if (pin && pin.manifestSha256 !== manifestSha256) {
		throw new Error(`${manifest.profile} manifest sha ${manifestSha256} does not match the trusted pin ${pin.manifestSha256}`);
	}
	return { base: b, manifest, manifestSha256 };
}

/** Stream one tensor's bytes out of its source pack, verifying the tensor SHA-256. */
export async function* tensorBytes(pack: Pack, t: Tensor): AsyncGenerator<Uint8Array> {
	const { shardBytes, shards } = pack.manifest;
	const hasher = new Bun.CryptoHasher("sha256");
	for (let off = t.globalOffset, end = t.globalOffset + t.bytes; off < end; ) {
		const shard = Math.floor(off / shardBytes);
		const inShard = off - shard * shardBytes;
		const n = Math.min(READ_CHUNK, end - off, shardBytes - inShard);
		const b = await readRange(pack.base, shards[shard]!.file, inShard, inShard + n);
		hasher.update(b);
		yield b;
		off += n;
	}
	const got = hasher.digest("hex");
	if (got !== t.sha256) throw new Error(`${t.name}: sha256 ${got} != manifest ${t.sha256}`);
}

/** Tensor order and source for the composed pack: base order, with the Q3 layers' expert banks swapped in place. */
export function planComposedTensors(base: Manifest, q3From: Manifest, q3Layers: readonly number[]): { tensor: Tensor; from: "base" | "q3" }[] {
	const q3Set = new Set(q3Layers);
	const q3BySource = new Map<string, Tensor[]>();
	for (const t of q3From.tensors) {
		if (/\.q3_(lo|hi|scales)$/.test(t.name)) q3BySource.set(t.sourceName, [...(q3BySource.get(t.sourceName) ?? []), t]);
	}
	const out: { tensor: Tensor; from: "base" | "q3" }[] = [];
	const swapped = new Set<string>();
	for (const t of base.tensors) {
		const m = /^model\.llm\.layers\.(\d+)\.mlp\.experts\.w(13|2)_weight\.q25_(packed|scales)$/.exec(t.name);
		if (!m || !q3Set.has(Number(m[1]))) {
			out.push({ tensor: t, from: "base" });
			continue;
		}
		if (swapped.has(t.sourceName)) continue;
		const planes = q3BySource.get(t.sourceName) ?? [];
		const order = ["q3_lo", "q3_hi", "q3_scales"];
		const sorted = order.map((s) => planes.find((p) => p.name === `${t.sourceName}.${s}`));
		if (sorted.some((p) => !p)) throw new Error(`--q3-from is missing Q3 planes for ${t.sourceName}`);
		for (const p of sorted) out.push({ tensor: p!, from: "q3" });
		swapped.add(t.sourceName);
	}
	if (swapped.size !== q3Layers.length * 2) throw new Error(`Swapped ${swapped.size} expert banks, expected ${q3Layers.length * 2}`);
	return out;
}

async function main(argv: string[]) {
	// Strict argv: every token is a known flag or the value after a value flag, so typos, repeats and
	// `--flag=value` forms stop the run instead of silently falling back to a default (lumen, #23686).
	const VALUE_FLAGS = new Set(["base", "q3-from", "profile", "out", "q3-layers"]);
	const seen = new Set<string>();
	for (let i = 0; i < argv.length; i++) {
		const name = argv[i]!.startsWith("--") ? argv[i]!.slice(2) : null;
		if (name === null || (!VALUE_FLAGS.has(name) && name !== "plan-only")) {
			throw new Error(`Unexpected argument ${JSON.stringify(argv[i])} (use "--flag value"; "--flag=value" is not supported)`);
		}
		if (seen.has(name)) throw new Error(`--${name} given more than once`);
		seen.add(name);
		if (VALUE_FLAGS.has(name)) {
			const value = argv[++i];
			if (!value || value.startsWith("-")) throw new Error(`--${name} requires a value (prefix dash-leading paths with ./)`);
		}
	}
	const arg = (k: string) => {
		const i = argv.indexOf(`--${k}`);
		return i >= 0 ? argv[i + 1] : undefined;
	};
	const baseArg = arg("base"), q3Arg = arg("q3-from"), profile = arg("profile"), outDir = arg("out");
	if (!baseArg || !q3Arg || !profile || !outDir) throw new Error("Usage: --base <pack> --q3-from <pack> --profile <id> --out <dir> [--q3-layers a,b,...] [--plan-only]");
	if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/.test(profile)) throw new Error(`Invalid --profile ${profile}`);
	const planOnly = argv.includes("--plan-only");
	// The default applies only when the flag is absent; a present flag must be a plain list (no blank entries).
	const rawLayers = arg("q3-layers");
	if (argv.includes("--q3-layers") && !/^\d+(,\d+)*$/.test(rawLayers ?? "")) {
		throw new Error(`--q3-layers must be a comma-separated list of layer indices, got ${JSON.stringify(rawLayers ?? null)}`);
	}
	const q3Layers = rawLayers !== undefined
		? rawLayers.split(",").map(Number)
		: planInklingMixedQuantization("balanced-9.3gib").layers.filter((l) => l.w13Precision === "q3").map((l) => l.layerIdx);
	q3Layers.forEach((l, i) => {
		if (!Number.isSafeInteger(l) || l < 0 || (i > 0 && l <= q3Layers[i - 1]!)) throw new Error("--q3-layers must be strictly ascending integers");
	});

	const [base, q3] = await Promise.all([openPack(baseArg), openPack(q3Arg)]);
	const bm = base.manifest, qm = q3.manifest;
	if (bm.modelId !== qm.modelId || JSON.stringify(bm.source?.repo) !== JSON.stringify(qm.source?.repo) || bm.source?.revision !== qm.source?.revision) {
		throw new Error("--base and --q3-from must come from the same checkpoint (modelId, source.repo, source.revision)");
	}
	for (const k of ["config", "tokenizer"]) {
		if (bm.files[k]?.sha256 !== qm.files[k]?.sha256) throw new Error(`files.${k} differs between the two packs`);
	}
	const qByName = new Map(qm.tensors.map((t) => [t.name, t]));
	for (const t of bm.tensors) {
		const o = qByName.get(t.name);
		if (o && o.sha256 !== t.sha256) throw new Error(`Shared tensor ${t.name} differs between the packs: not the same checkpoint`);
	}
	if (bm.runtimeConfig.moeFormat !== "q25" || qm.runtimeConfig.moeFormat !== "q3") throw new Error("--base must be a q25 pack and --q3-from a q3 pack");

	const plan = planComposedTensors(bm, qm, q3Layers);
	const shardBytes = bm.shardBytes;
	let offset = 0;
	const tensors: Tensor[] = plan.map(({ tensor }) => {
		offset = Math.ceil(offset / ALIGN) * ALIGN;
		const shardIndex = Math.floor(offset / shardBytes);
		const shardOffset = offset - shardIndex * shardBytes;
		const shardSpan = tensor.bytes === 0 ? 1 : Math.floor((offset + tensor.bytes - 1) / shardBytes) - shardIndex + 1;
		const t = { ...tensor, globalOffset: offset, shardIndex, shardOffset, shardSpan };
		offset += tensor.bytes;
		return t;
	});
	const streamBytes = offset;
	const shardCount = Math.ceil(streamBytes / shardBytes);

	await mkdir(join(outDir, "chunks"), { recursive: true });
	const shards: (Obj & { index: number })[] = [];
	if (planOnly) {
		for (let i = 0; i < shardCount; i++) {
			shards.push({ index: i, file: `chunks/plan-only-${i}`, bytes: Math.min(shardBytes, streamBytes - i * shardBytes), sha256: sha256(new TextEncoder().encode(`plan-only-${i}`)) });
		}
	} else {
		// Stream every tensor into 64 MiB shards; alignment padding is zero.
		let buf = new Uint8Array(shardBytes), fill = 0, written = 0;
		const flush = async (n: number) => {
			const bytes = buf.subarray(0, n);
			const digest = sha256(bytes);
			const file = `chunks/${digest}`;
			if (shards.some((s) => s.file === file)) throw new Error(`Two shards share sha ${digest}; the manifest needs unique paths`);
			await Bun.write(join(outDir, `${file}.part`), bytes);
			await rename(join(outDir, `${file}.part`), join(outDir, file));
			shards.push({ index: shards.length, file, bytes: n, sha256: digest });
			buf = new Uint8Array(shardBytes);
			fill = 0;
		};
		const put = async (b: Uint8Array) => {
			for (let i = 0; i < b.byteLength; ) {
				const n = Math.min(b.byteLength - i, shardBytes - fill);
				buf.set(b.subarray(i, i + n), fill);
				fill += n;
				i += n;
				written += n;
				if (fill === shardBytes) await flush(fill);
			}
		};
		for (let i = 0; i < tensors.length; i++) {
			const t = tensors[i]!;
			if (written < t.globalOffset) await put(new Uint8Array(t.globalOffset - written));
			for await (const b of tensorBytes(plan[i]!.from === "base" ? base : q3, plan[i]!.tensor)) await put(b);
			if ((i + 1) % 50 === 0 || i === tensors.length - 1) console.error(`[compose] ${i + 1}/${tensors.length} tensors, ${(written / 2 ** 30).toFixed(2)} GiB`);
		}
		if (fill > 0) await flush(fill);
		if (shards.length !== shardCount) throw new Error(`Wrote ${shards.length} shards, planned ${shardCount}`);
	}

	// Side files (config, tokenizer, quantizationConfig) are copied verbatim from the base pack.
	const files: Record<string, Obj> = {};
	for (const [k, o] of Object.entries(bm.files)) {
		const file = `chunks/${o.sha256}`;
		if (!planOnly) {
			const b = await readWhole(base.base, o.file);
			if (sha256(b) !== o.sha256) throw new Error(`files.${k}: sha mismatch`);
			await Bun.write(join(outDir, file), b);
		}
		files[k] = { file, bytes: o.bytes, sha256: o.sha256 };
	}

	const manifest: Manifest = {
		...bm,
		profile,
		source: {
			...bm.source,
			composedFrom: [
				{ profile: bm.profile, manifestSha256: base.manifestSha256, role: "everything except the Q3 expert layers" },
				{ profile: qm.profile, manifestSha256: q3.manifestSha256, role: "Q3_G64 expert banks of mixedQ3Layers" },
			],
		},
		runtimeConfig: { ...bm.runtimeConfig, moeFormat: "mixed", mixedQ3Layers: [...q3Layers] },
		totalShardBytes: streamBytes,
		totalBytes: streamBytes + Object.values(files).reduce((a, o) => a + o.bytes, 0),
		files,
		shards,
		tensors,
	};
	const manifestBytes = new TextEncoder().encode(JSON.stringify(manifest));
	const manifestSha256 = sha256(manifestBytes);
	await Bun.write(join(outDir, planOnly ? "manifest.plan.json" : `chunks/${manifestSha256}`), manifestBytes);

	// CheckpointPackManifestV1 file list (inference/checkpoint-pack.ts); every object is served at chunks/<sha256>.
	const cpFiles = [
		{ path: "inkling/manifest.json", role: "manifest", bytes: manifestBytes.byteLength, sha256: manifestSha256 },
		...Object.entries(bm.files).map(([k, o]) => ({ path: `inkling/${o.file}`, role: k === "config" ? "config" : k === "tokenizer" ? "tokenizer" : "quant_config", bytes: o.bytes, sha256: o.sha256 })),
		...shards.map((s) => ({ path: `inkling/shards/shard-${String(s.index).padStart(4, "0")}.bin`, role: "weights_shard", bytes: s.bytes, sha256: s.sha256, chunk_index: s.index, total_chunks: shards.length })),
	];
	await Bun.write(join(outDir, planOnly ? "checkpoint-files.plan.json" : "checkpoint-files.json"), JSON.stringify(cpFiles, null, 1));
	console.log(JSON.stringify({ profile, planOnly, q3Layers, tensors: tensors.length, shards: shards.length, streamBytes, totalBytes: manifest.totalBytes, checkpointFiles: cpFiles.length, manifestSha256: planOnly ? null : manifestSha256, base: base.manifestSha256, q3From: q3.manifestSha256 }));
}

if (import.meta.main) await main(process.argv.slice(2));
