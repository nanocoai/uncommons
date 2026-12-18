// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/quant/inkling-merge-lora-pack.ts
//
// Serve a PEFT LoRA at 16 GB with no new kernels: merge W + s·B·A in bf16, re-quantize each target with the pack's
// own encoder, and patch only those byte ranges into a copy of the base pack. Layout, offsets and every non-target
// byte stay identical, so shards without a target keep their SHA-256 (OPFS caches reuse them; in 16gb-q25-v1 only
// 29 of 149 shards hold q3a attention tensors). Before merging, each target's bf16 source is re-encoded and must
// reproduce the base pack bytes exactly, which catches a wrong source revision or encoder drift.
//
//   bun inference/quant/inkling-merge-lora-pack.ts \
//     --base https://models.uncommons-sandbox.dev/models/inkling-2-mini/16gb-q25-v1/ \
//     --bf16 <Inkling-2-Mini@fcd43a4 model-00001-of-00001.safetensors, URL or file> \
//     --adapter ./arm-a --profile 16gb-q25-lora-a --out ./16gb-q25-lora-a [--control-seed 1] [--plan-only] [--changed-only]
//
// --changed-only skips untouched weight shards. Publish with --reuse-from pointing at the base profile.
// The file list still describes the full pack. Only fetched shards are checked locally.
//
// --control-seed N replaces every target's update with a seeded random rank-r update of the same Frobenius norm:
// the matched control for "does this LoRA help, or does any re-quantization of these tensors move the score".
// Ordinary linear LoRA and rsLoRA, including dotted suffix and ^anchored module overrides.
// Other regex syntax, transposed targets, extra saved parameters and non-finite updates are refused.
// Supported targets: q3a_g64 (lo2/hi1/meta) and raw_bf16 tensors. Anything else (expert banks, q25) is refused.

import { mkdir, rename } from "node:fs/promises";
import { join } from "node:path";
import { MAX_SAFETENSORS_HEADER_BYTES, parseSafetensorsHeader } from "../loader/safetensors.ts";
import { openPack } from "./inkling-compose-mixed-pack.ts";
import { quantizeBf16ToQ3AG64Cpu } from "./inkling-dense-q3.ts";

type Pack = Awaited<ReturnType<typeof openPack>>;
type Tensor = Pack["manifest"]["tensors"][number];
const at = (pack: Pack, file: string) => (/^https?:\/\//.test(pack.base) ? pack.base + file : join(pack.base, file));
const sha256 = (b: Uint8Array) => new Bun.CryptoHasher("sha256").update(b).digest("hex");
const u8 = (a: ArrayBufferView) => new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
const PLANES = ["q3a_lo2", "q3a_hi1", "q3a_meta"] as const;

async function readRange(src: string, start: number, end: number): Promise<Uint8Array> {
	if (!/^https?:\/\//.test(src)) {
		const bytes = new Uint8Array(await Bun.file(src).slice(start, end).arrayBuffer());
		if (bytes.length !== end - start) throw new Error(`Short read from ${src}: ${bytes.length} of ${end - start}`);
		return bytes;
	}
	const headers: Record<string, string> = { Range: `bytes=${start}-${end - 1}` };
	if (new URL(src).hostname === "boards.local" && process.env.COMMONS_TOKEN) headers.Authorization = `Bearer ${process.env.COMMONS_TOKEN}`;
	for (let attempt = 0; ; attempt++) {
		try {
			const r = await fetch(src, { headers });
			if (r.status !== 206) {
				await r.body?.cancel();
				throw new Error(`Expected range response from ${src}, got HTTP ${r.status}`);
			}
			const b = new Uint8Array(await r.arrayBuffer());
			if (b.byteLength !== end - start) throw new Error(`HTTP ${r.status}, ${b.byteLength} of ${end - start} bytes from ${src}`);
			return b;
		} catch (err) {
			if (attempt >= 4) throw err;
			await Bun.sleep(1000 * 4 ** attempt);
		}
	}
}

async function safetensorsHeader(src: string) {
	const n = Number(new DataView((await readRange(src, 0, 8)).buffer).getBigUint64(0, true));
	if (n < 2 || n > MAX_SAFETENSORS_HEADER_BYTES) throw new Error("Invalid safetensors header length");
	const text = new TextDecoder().decode(await readRange(src, 8, 8 + n));
	return parseSafetensorsHeader(text, n, /^https?:\/\//.test(src) ? null : Bun.file(src).size).tensors;
}

// PEFT applies the first matching module override. Never silently fall back for unsupported patterns.
function moduleValue(mod: string, patterns: Record<string, number> | null | undefined, fallback: number): number {
	const name = mod.replace(/^base_model\.model\./, "");
	for (const [pattern, value] of Object.entries(patterns ?? {})) {
		const key = pattern.replace(/^\^/, "").replace(/\$$/, "").replace(/\\\./g, ".");
		if (!/^[\w-]+(?:\.[\w-]+)*$/.test(key)) throw new Error(`Unsupported PEFT pattern ${pattern}`);
		if (name === key || (!pattern.startsWith("^") && name.endsWith("." + key))) return value;
	}
	return fallback;
}

function toF32(bytes: Uint8Array, dtype: string): Float32Array {
	const b = bytes.slice();
	if (dtype === "F32") return new Float32Array(b.buffer);
	if (dtype !== "BF16") throw new Error(`Adapter dtype ${dtype} is not supported (F32 or BF16)`);
	const h = new Uint16Array(b.buffer), out = new Float32Array(h.length), w = new Uint32Array(out.buffer);
	for (let i = 0; i < h.length; i++) w[i] = h[i]! << 16;
	return out;
}

const f = new Float32Array(1), fu = new Uint32Array(f.buffer);
const bf16ToF32 = (h: number) => ((fu[0] = h << 16), f[0]!);
function f32ToBf16(x: number): number {
	f[0] = x;
	const u = fu[0]!;
	if ((u & 0x7f800000) === 0x7f800000 && u & 0x7fffff) return ((u >>> 16) | 0x40) & 0xffff;
	return ((u + 0x7fff + ((u >>> 16) & 1)) >>> 16) & 0xffff;
}

/** Dense s·B·A ([rows,r]·[r,cols]), accumulated in f64 per row and stored as f32. */
export function loraDelta(A: Float32Array, B: Float32Array, rows: number, cols: number, r: number, scale: number): Float32Array {
	const d = new Float32Array(rows * cols), acc = new Float64Array(cols);
	for (let i = 0; i < rows; i++) {
		acc.fill(0);
		for (let k = 0; k < r; k++) {
			const b = scale * B[i * r + k]!;
			if (b === 0) continue;
			const a = A.subarray(k * cols, (k + 1) * cols);
			for (let j = 0; j < cols; j++) acc[j]! += b * a[j]!;
		}
		d.set(acc, i * cols);
	}
	return d;
}

/** Seeded random rank-r matrix rescaled to Frobenius norm `norm` (zero stays zero). */
export function randomRankDelta(rows: number, cols: number, r: number, norm: number, seed: number): Float32Array {
	let s = seed >>> 0;
	const uni = () => ((s = (s + 0x6d2b79f5) >>> 0), (((s ^ (s >>> 15)) * (1 | s)) >>> 0) / 2 ** 32 + 2 ** -33);
	const gauss = () => Math.sqrt(-2 * Math.log(uni())) * Math.cos(2 * Math.PI * uni());
	const d = loraDelta(Float32Array.from({ length: r * cols }, gauss), Float32Array.from({ length: rows * r }, gauss), rows, cols, r, 1);
	let n = 0;
	for (const x of d) n += x * x;
	const k = norm === 0 ? 0 : norm / Math.sqrt(n);
	for (let i = 0; i < d.length; i++) d[i]! *= k;
	return d;
}

/** bf16 W + d with round-to-nearest-even; an exact-zero delta keeps the original word. */
export function mergeBf16(w: Uint16Array, d: Float32Array): Uint16Array {
	const out = new Uint16Array(w.length);
	for (let i = 0; i < w.length; i++) out[i] = d[i] === 0 ? w[i]! : f32ToBf16(bf16ToF32(w[i]!) + d[i]!);
	return out;
}

/** Encode one source tensor the way the base pack stores it: q3a planes in manifest order, or raw bf16. */
function encode(planes: Tensor[], w: Uint16Array, rows: number, cols: number): Uint8Array[] {
	if (planes.length === 1 && planes[0]!.encoding === "raw_bf16") return [u8(w)];
	const q = quantizeBf16ToQ3AG64Cpu(new Uint32Array(w.buffer, w.byteOffset, w.length / 2), rows, cols);
	const byPlane = { q3a_lo2: q.lo2, q3a_hi1: q.hi1, q3a_meta: q.meta };
	return planes.map((p) => u8(byPlane[p.name.slice(p.sourceName.length + 1) as (typeof PLANES)[number]]));
}

async function main(argv: string[]) {
	const VALUE = new Set(["base", "bf16", "adapter", "profile", "out", "control-seed"]);
	const seen = new Set<string>();
	for (let i = 0; i < argv.length; i++) {
		const k = argv[i]!.startsWith("--") ? argv[i]!.slice(2) : "";
		if (!VALUE.has(k) && k !== "plan-only" && k !== "changed-only") throw new Error(`Unexpected argument ${JSON.stringify(argv[i])}`);
		if (seen.has(k)) throw new Error(`--${k} given more than once`);
		seen.add(k);
		if (VALUE.has(k) && (!argv[++i] || argv[i]!.startsWith("-"))) throw new Error(`--${k} requires a value`);
	}
	const arg = (k: string) => (argv.includes(`--${k}`) ? argv[argv.indexOf(`--${k}`) + 1] : undefined);
	const [baseArg, bf16Src, adapterDir, profile, outDir] = ["base", "bf16", "adapter", "profile", "out"].map(arg);
	if (!baseArg || !bf16Src || !adapterDir || !profile || !outDir) throw new Error("Usage: --base <pack> --bf16 <safetensors> --adapter <dir> --profile <id> --out <dir> [--control-seed N] [--plan-only] [--changed-only]");
	if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/.test(profile)) throw new Error(`Invalid --profile ${profile}`);
	const controlSeed = arg("control-seed") === undefined ? null : Number(arg("control-seed"));
	if (controlSeed !== null && !Number.isSafeInteger(controlSeed)) throw new Error("--control-seed must be an integer");
	const changedOnly = argv.includes("--changed-only");
	const planOnly = argv.includes("--plan-only");

	const base = await openPack(baseArg);
	const bm = base.manifest;
	const src = await safetensorsHeader(bf16Src);
	const cfg = JSON.parse(await Bun.file(join(adapterDir, "adapter_config.json")).text());
	const ad = await safetensorsHeader(join(adapterDir, "adapter_model.safetensors"));

	// PEFT module path -> base source tensor, by exact name or a unique dotted-suffix match.
	const bySource = new Map<string, Tensor[]>();
	for (const t of bm.tensors) bySource.set(t.sourceName, [...(bySource.get(t.sourceName) ?? []), t]);
	const sources = [...bySource.keys()];
	const resolve = (mod: string) => {
		const want = mod.replace(/^base_model\.model\./, "") + ".weight";
		if (bySource.has(want)) return want;
		const hits = sources.filter((k) => k.endsWith("." + want) || want.endsWith("." + k));
		if (hits.length !== 1) throw new Error(`Adapter module ${mod} matches ${hits.length} base tensors (${hits.slice(0, 3).join(", ")})`);
		return hits[0]!;
	};
	const aKeys = [...ad.keys()].filter((k) => /\.lora_A(\.[^.]+)?\.weight$/.test(k)).sort();
	if (aKeys.length === 0) throw new Error("No lora_A weights in the adapter");
	if (cfg.use_dora || cfg.lora_bias || cfg.fan_in_fan_out || (cfg.bias && cfg.bias !== "none") ||
		cfg.modules_to_save?.length || cfg.alora_invocation_tokens || (cfg.peft_type && cfg.peft_type !== "LORA"))
		throw new Error("Only ordinary linear LoRA and rsLoRA weight pairs are supported");
	if (ad.size !== 2 * aKeys.length) throw new Error("Expected only paired LoRA A and B tensors");
	const targets = aKeys.map((kA) => {
		const mod = kA.replace(/\.lora_A(\.[^.]+)?\.weight$/, "");
		const kB = kA.replace(".lora_A", ".lora_B");
		const sourceName = resolve(mod);
		const planes = bySource.get(sourceName)!;
		const kind = planes.length === 1 && planes[0]!.encoding === "raw_bf16" ? "raw_bf16" : planes.map((p) => p.encoding).join(",") === "q3a_g64_lo2,q3a_g64_hi1,q3a_g64_meta" ? "q3a" : null;
		if (!kind) throw new Error(`${sourceName} is stored as ${planes.map((p) => p.encoding).join(",")}; only q3a and raw_bf16 targets can be merged`);
		const st = src.get(sourceName);
		if (!st || st.dtype !== "BF16" || st.shape.length !== 2) throw new Error(`${sourceName}: bf16 source tensor missing or not 2-D`);
		const [rows, cols] = st.shape as [number, number];
		const a = ad.get(kA)!, b = ad.get(kB);
		const [r, inF] = a.shape as [number, number];
		if (!rows || !cols || !r || a.shape.length !== 2 || inF !== cols || b?.shape.join() !== [rows, r].join())
			throw new Error(`${mod}: adapter shapes do not fit ${sourceName} [${rows},${cols}]`);
		for (const t of [a, b]) if (t.dtype !== "F32" && t.dtype !== "BF16") throw new Error(`Unsupported adapter dtype ${t.dtype}`);
		const rank = moduleValue(mod, cfg.rank_pattern, cfg.r ?? r);
		const alpha = moduleValue(mod, cfg.alpha_pattern, cfg.lora_alpha);
		if (rank !== r || !Number.isFinite(alpha)) throw new Error(`${mod}: invalid LoRA rank or alpha`);
		const scale = cfg.use_rslora ? alpha / Math.sqrt(r) : alpha / r;
		return { mod, kA, kB, sourceName, planes, kind, rows, cols, r, scale };
	});
	if (new Set(targets.map((t) => t.sourceName)).size !== targets.length) throw new Error("Two adapter modules resolve to one base tensor");

	const touched = new Set<number>();
	for (const t of targets) for (const p of t.planes) for (let s = p.shardIndex; s < p.shardIndex + p.shardSpan; s++) touched.add(s);
	const plan = { profile, base: base.manifestSha256, targets: targets.length, kinds: [...new Set(targets.map((t) => t.sourceName.replace(/^.*layers\.\d+\./, "")))], changedShards: touched.size, shards: bm.shards.length, newBytes: [...touched].reduce((a, s) => a + bm.shards[s]!.bytes, 0), control: controlSeed !== null, scale: [...new Set(targets.map((t) => t.scale))] };
	console.error(`[lora-pack] ${JSON.stringify(plan)}`);
	if (planOnly) return console.log(JSON.stringify({ planOnly: true, ...plan }));

	// Merge and encode every target; verify the unmerged encoding reproduces the base pack first.
	const patched = new Map<string, Uint8Array>(); // pack tensor name -> new bytes
	const report: { target: string; rel_norm: number; changed_planes: number }[] = [];
	for (const [i, t] of targets.entries()) {
		const e = src.get(t.sourceName)!;
		const w = new Uint16Array((await readRange(bf16Src, e.fileOffset, e.fileOffset + e.byteLength)).buffer);
		encode(t.planes, w, t.rows, t.cols).forEach((b, j) => {
			if (sha256(b) !== t.planes[j]!.sha256) throw new Error(`${t.planes[j]!.name}: re-encoding the bf16 source does not reproduce the base pack (wrong --bf16 revision?)`);
		});
		const rd = async (k: string) => {
			const a = ad.get(k)!;
			const data = toF32(await readRange(join(adapterDir, "adapter_model.safetensors"), a.fileOffset, a.fileOffset + a.byteLength), a.dtype);
			for (const v of data) if (!Number.isFinite(v)) throw new Error(`Non-finite adapter value in ${k}`);
			return data;
		};
		let d = loraDelta(await rd(t.kA), await rd(t.kB), t.rows, t.cols, t.r, t.scale);
		let dn = 0, wn = 0;
		for (let j = 0; j < d.length; j++) (dn += d[j]! ** 2), (wn += bf16ToF32(w[j]!) ** 2);
		if (!Number.isFinite(dn) || !Number.isFinite(wn)) throw new Error(`Non-finite merge norm for ${t.sourceName}`);
		if (controlSeed !== null) d = randomRankDelta(t.rows, t.cols, t.r, Math.sqrt(dn), controlSeed * 100003 + i);
		const merged = mergeBf16(w, d);
		for (const v of merged) if ((v & 0x7f80) === 0x7f80) throw new Error(`BF16 overflow for ${t.sourceName}`);
		const enc = encode(t.planes, merged, t.rows, t.cols);
		let changed = 0;
		enc.forEach((b, j) => {
			if (b.byteLength !== t.planes[j]!.bytes) throw new Error(`${t.planes[j]!.name}: encoded ${b.byteLength} bytes, expected ${t.planes[j]!.bytes}`);
			if (sha256(b) !== t.planes[j]!.sha256) (patched.set(t.planes[j]!.name, b), changed++);
		});
		report.push({ target: t.sourceName, rel_norm: Math.sqrt(dn / wn), changed_planes: changed });
		console.error(`[lora-pack] ${i + 1}/${targets.length} ${t.sourceName} ‖sBA‖/‖W‖=${Math.sqrt(dn / wn).toExponential(2)} changed ${changed}/${t.planes.length}`);
	}

	// Copy every base shard verbatim except for patched ranges; unchanged shards keep their SHA-256 and file name.
	await mkdir(join(outDir, "chunks"), { recursive: true });
	const tensors = bm.tensors.map((t) => (patched.has(t.name) ? { ...t, sha256: sha256(patched.get(t.name)!) } : t));
	const shards: typeof bm.shards = [];
	for (const s of bm.shards) {
		const start = s.index * bm.shardBytes;
		const edits = bm.tensors.filter((t) => patched.has(t.name) && t.globalOffset < start + s.bytes && t.globalOffset + t.bytes > start);
		const bytes = changedOnly && !edits.length ? null : await readRange(at(base, s.file), 0, s.bytes);
		if (bytes && sha256(bytes) !== s.sha256) throw new Error(`Base shard ${s.index} does not match its manifest sha`);
		if (bytes) for (const t of edits) {
			const nb = patched.get(t.name)!;
			const lo = Math.max(t.globalOffset, start), hi = Math.min(t.globalOffset + t.bytes, start + s.bytes);
			bytes.set(nb.subarray(lo - t.globalOffset, hi - t.globalOffset), lo - start);
		}
		const digest = bytes ? sha256(bytes) : s.sha256;
		const file = `chunks/${digest}`;
		if (shards.some((x) => x.file === file)) throw new Error(`Two shards share sha ${digest}`);
		if (bytes && (!changedOnly || digest !== s.sha256)) {
			await Bun.write(join(outDir, `${file}.part`), bytes);
			await rename(join(outDir, `${file}.part`), join(outDir, file));
		}
		shards.push({ ...s, file, sha256: digest });
	}
	const files: typeof bm.files = {};
	for (const [k, o] of Object.entries(bm.files)) {
		const b = await readRange(at(base, o.file), 0, o.bytes);
		if (sha256(b) !== o.sha256) throw new Error(`files.${k}: sha mismatch`);
		await Bun.write(join(outDir, `chunks/${o.sha256}`), b);
		files[k] = { ...o, file: `chunks/${o.sha256}` };
	}
	const adapterSha = sha256(new Uint8Array(await Bun.file(join(adapterDir, "adapter_model.safetensors")).arrayBuffer()));
	const manifest = {
		...bm,
		profile,
		source: { ...bm.source, loraMerge: { base: { profile: bm.profile, manifestSha256: base.manifestSha256 }, adapterSha256: adapterSha, controlSeed, targets: targets.length, scale: plan.scale } },
		files,
		shards,
		tensors,
	};
	const manifestBytes = new TextEncoder().encode(JSON.stringify(manifest));
	const manifestSha256 = sha256(manifestBytes);
	await Bun.write(join(outDir, `chunks/${manifestSha256}`), manifestBytes);
	const cpFiles = [
		{ path: "inkling/manifest.json", role: "manifest", bytes: manifestBytes.byteLength, sha256: manifestSha256 },
		...Object.entries(files).map(([k, o]) => ({ path: `inkling/${o.file}`, role: k === "config" ? "config" : k === "tokenizer" ? "tokenizer" : "quant_config", bytes: o.bytes, sha256: o.sha256 })),
		...shards.map((s) => ({ path: `inkling/shards/shard-${String(s.index).padStart(4, "0")}.bin`, role: "weights_shard", bytes: s.bytes, sha256: s.sha256, chunk_index: s.index, total_chunks: shards.length })),
	];
	await Bun.write(join(outDir, "checkpoint-files.json"), JSON.stringify(cpFiles, null, 1));
	await Bun.write(join(outDir, "lora-merge-report.json"), JSON.stringify(report, null, 1));
	const changedShards = shards.filter((s, i) => s.sha256 !== bm.shards[i]!.sha256).length;
	console.log(JSON.stringify({ profile, manifestSha256, base: base.manifestSha256, targets: targets.length, ...(changedOnly ? { requiresBaseReuse: true } : {}), patchedTensors: patched.size, changedShards, shards: shards.length, control: controlSeed !== null }));
}

if (import.meta.main) await main(process.argv.slice(2));
