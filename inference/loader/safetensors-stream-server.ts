// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Standalone Bun HTTP 206 Range server for verifying and benchmarking the coalesced OPFS +
// multi-bank GPUBuffer safetensors streaming loader in real Chrome WebGPU:
//   - /api/hf-inkling-probe : live pinned fcd43a4 19.53 GB model header + hf_quant_config.json validation
//   - /api/hf-model-range   : bounded (<= 2 MiB) HTTP 206 proxy to pinned fcd43a4 model.safetensors
//   - /api/fixture.safetensors : deterministic multi-gap / odd-tail / multi-bank test safetensors
//   - /api/bench-256m.safetensors : zero-RAM deterministic 256 MiB HTTP 206 benchmark safetensors

import { join } from "node:path";
import {
	fetchSafetensorsHeader,
	fetchSafetensorsTensor,
	parseInklingQuantConfig,
	type ParsedSafetensorsHeader,
} from "./safetensors.ts";
import { INKLING_FCD43A4_REV, validateInklingLlmHeader } from "./safetensors-stream.ts";

const PORT = Number(process.env.PORT ?? 4265);
if (!Number.isInteger(PORT) || PORT < 0 || PORT > 65535) throw new RangeError("Invalid PORT");
const DIR = import.meta.dir;
const ENTRY = join(DIR, "safetensors-stream-bench.ts");
const HF_BASE = `https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/${INKLING_FCD43A4_REV}`;
const HF_MODEL_URL = `${HF_BASE}/model-00001-of-00001.safetensors`;
const HF_QUANT_URL = `${HF_BASE}/hf_quant_config.json`;

let cachedBundle: string | null = null;
let cachedHfProbe: unknown = null;
let cachedHfHeader: ParsedSafetensorsHeader | null = null;
let proxyTotal: number | null = null;
let lastResult: unknown = null;

async function buildBundle(): Promise<string> {
	if (cachedBundle) return cachedBundle;
	const res = await Bun.build({ entrypoints: [ENTRY], target: "browser", format: "esm", minify: false });
	if (!res.success) {
		throw new Error(`Bundle build failed:\n${res.logs.map((l) => l.message).join("\n")}`);
	}
	cachedBundle = await res.outputs[0]!.text();
	return cachedBundle;
}

function toBase64(bytes: Uint8Array): string {
	return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString("base64");
}

function fillDeterministic(out: Uint8Array, fileOffset: number): void {
	// Fast, reproducible byte pattern indexed purely by absolute file byte offset.
	for (let i = 0; i < out.length; i++) {
		const pos = fileOffset + i;
		out[i] = ((Math.imul(pos ^ (pos >>> 13), 2654435761) >>> 24) ^ (pos & 0xff)) & 0xff;
	}
}

interface SyntheticSafetensors {
	headerBytes: Uint8Array;
	totalBytes: number;
	dataBase: number;
	readRange(start: number, end: number): Uint8Array;
}

function makeSyntheticSafetensors(
	entries: readonly { name: string; dtype: string; shape: number[]; byteLength: number }[],
): SyntheticSafetensors {
	const meta: Record<string, { dtype: string; shape: number[]; data_offsets: [number, number] }> = {};
	let off = 0;
	for (const e of entries) {
		meta[e.name] = { dtype: e.dtype, shape: e.shape, data_offsets: [off, off + e.byteLength] };
		off += e.byteLength;
	}
	const jsonBytes = new TextEncoder().encode(JSON.stringify(meta));
	const headerBytes = new Uint8Array(8 + jsonBytes.byteLength);
	new DataView(headerBytes.buffer).setBigUint64(0, BigInt(jsonBytes.byteLength), true);
	headerBytes.set(jsonBytes, 8);
	const dataBase = headerBytes.byteLength;
	const totalBytes = dataBase + off;

	return {
		headerBytes,
		totalBytes,
		dataBase,
		readRange(start: number, end: number): Uint8Array {
			const len = end - start + 1;
			const out = new Uint8Array(len);
			let cursor = 0;
			let pos = start;
			if (pos < dataBase) {
				const take = Math.min(len, dataBase - pos);
				out.set(headerBytes.subarray(pos, pos + take), 0);
				cursor += take;
				pos += take;
			}
			if (cursor < len) {
				fillDeterministic(out.subarray(cursor), pos);
			}
			return out;
		},
	};
}

// 1. Multi-gap, odd-tail, multi-chunk, multi-bank verification fixture (~3.6 MiB)
const FIXTURE_FILE = makeSyntheticSafetensors([
	{ name: "model.llm.odd_a", dtype: "U8", shape: [5], byteLength: 5 },
	{ name: "model.llm.odd_b", dtype: "U8", shape: [13], byteLength: 13 },
	{ name: "model.llm.span_big_0", dtype: "BF16", shape: [262144], byteLength: 524288 },
	{ name: "model.visual.skip_0", dtype: "BF16", shape: [393216], byteLength: 786432 },
	{ name: "model.llm.odd_c", dtype: "U8", shape: [257], byteLength: 257 },
	{ name: "model.llm.span_big_1", dtype: "BF16", shape: [393216], byteLength: 786432 },
	{ name: "model.llm.odd_d", dtype: "U8", shape: [1025], byteLength: 1025 },
	{ name: "model.visual.skip_1", dtype: "BF16", shape: [262144], byteLength: 524288 },
	{ name: "model.llm.bank_tail", dtype: "BF16", shape: [524288], byteLength: 1048576 },
]);

// 2. Zero-RAM deterministic 256 MiB benchmark file (8 x 32 MiB model.llm.* BF16 tensors)
const BENCH_256M_FILE = makeSyntheticSafetensors(
	Array.from({ length: 8 }, (_, i) => ({
		name: `model.llm.bench.bank_tensor_${i}`,
		dtype: "BF16",
		shape: [4096, 4096],
		byteLength: 32 * 1024 * 1024,
	})),
);

function serveSyntheticRange(req: Request, file: SyntheticSafetensors): Response {
	const range = req.headers.get("range");
	if (!range) {
		return new Response("Range header required", { status: 416 });
	}
	const m = /^bytes=(\d+)-(\d+)$/.exec(range.trim());
	if (!m) return new Response("Invalid Range", { status: 416 });
	const start = Number(m[1]);
	const end = Number(m[2]);
	if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end < start || end >= file.totalBytes) {
		return new Response("Range Not Satisfiable", {
			status: 416,
			headers: { "content-range": `bytes */${file.totalBytes}` },
		});
	}
	if (end - start + 1 > 32 * 1024 * 1024) {
		return new Response("Range exceeds 32 MiB cap", { status: 413 });
	}
	const bytes = file.readRange(start, end);
	return new Response(bytes as unknown as BodyInit, {
		status: 206,
		headers: {
			"content-type": "application/octet-stream",
			"content-range": `bytes ${start}-${end}/${file.totalBytes}`,
			"content-length": String(bytes.byteLength),
			"accept-ranges": "bytes",
			"cache-control": "no-store",
		},
	});
}

async function fetchHfInklingProbe(): Promise<unknown> {
	if (cachedHfProbe) return cachedHfProbe;
	try {
		const [header, qRes] = await Promise.all([
			fetchSafetensorsHeader(HF_MODEL_URL),
			fetch(HF_QUANT_URL),
		]);
		if (!qRes.ok) throw new Error(`Failed to fetch hf_quant_config.json (HTTP ${qRes.status})`);
		const quantModes = parseInklingQuantConfig(await qRes.json());
		const val = validateInklingLlmHeader(header, quantModes);
		cachedHfHeader = header;

		// Pick 4 real contiguous/nearby small model.llm.* tensors to cross-check GPU streaming parity!
		const sampleNames = [
			"model.llm.embed_norm.weight",
			"model.llm.norm.weight",
			"model.llm.attn_res.output_query",
			"model.llm.layers.0.attn_norm.weight",
		] as const;
		const sampleRefs: Record<string, string> = {};
		for (const name of sampleNames) {
			const { bytes } = await fetchSafetensorsTensor(HF_MODEL_URL, header, name);
			sampleRefs[name] = toBase64(bytes);
		}

		cachedHfProbe = {
			ok: true,
			rev: INKLING_FCD43A4_REV,
			valid: val.valid,
			expectedCount: val.expectedCount,
			llmTensorCount: val.llmTensorCount,
			skippedVisualCount: val.skippedVisualCount,
			llmBytes: val.llmBytes,
			skippedVisualBytes: val.skippedVisualBytes,
			totalFileBytes: header.totalFileBytes,
			headerByteLength: header.headerByteLength,
			banks2GiB: val.bankPlan2GiB.banks.length,
			banks4GiB: val.bankPlan4GiB.banks.length,
			coalescedSpans32MiB: val.coalescedSpans32MiB,
			missing: val.missing,
			unexpected: val.unexpected,
			mismatches: val.mismatches,
			sampleNames,
			sampleRefs,
		};
		return cachedHfProbe;
	} catch (err) {
		return {
			ok: false,
			error: err instanceof Error ? err.message : String(err),
		};
	}
}

async function proxyHfModelRange(req: Request): Promise<Response> {
	const range = req.headers.get("range");
	const m = range ? /^bytes=(\d+)-(\d+)$/.exec(range.trim()) : null;
	if (!m) return new Response("Invalid Range", { status: 416 });
	const start = Number(m[1]);
	const end = Number(m[2]);
	if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || end < start || end - start + 1 > 2 * 1024 * 1024) {
		return new Response("Range exceeds 2 MiB live proxy limit", { status: 413 });
	}
	const upstream = await fetch(HF_MODEL_URL, { headers: { Range: `bytes=${start}-${end}` }, signal: req.signal });
	let reader: ReadableStreamDefaultReader<Uint8Array> | undefined;
	try {
		const cr = upstream.headers.get("content-range") ?? "", match = /^bytes (\d+)-(\d+)\/(\d+)$/.exec(cr);
		const total = Number(match?.[3]), n = end - start + 1, length = upstream.headers.get("content-length");
		if (upstream.status !== 206 || !match || Number(match[1]) !== start || Number(match[2]) !== end || !Number.isSafeInteger(total) || total <= end || (cachedHfHeader?.totalFileBytes != null && cachedHfHeader.totalFileBytes !== total) || (proxyTotal !== null && proxyTotal !== total) || (length !== null && (!/^\d+$/.test(length) || Number(length) !== n)) || !upstream.body) throw new Error("Invalid upstream range");
		proxyTotal ??= total;
		const body = new Uint8Array(n); reader = upstream.body.getReader(); let received = 0;
		while (true) { const next = await reader.read(); if (next.done) break; if (next.value.byteLength > n - received) throw new Error("Upstream range too large"); body.set(next.value, received); received += next.value.byteLength; }
		if (received !== n) throw new Error("Truncated upstream range");
		return new Response(body, { status: 206, headers: { "content-type": "application/octet-stream", "content-range": cr, "content-length": String(n), "cache-control": "no-store" } });
	} catch {
		if (reader) await reader.cancel().catch(() => {}); else await upstream.body?.cancel().catch(() => {});
		return new Response("Invalid upstream range", { status: 502 });
	} finally { reader?.releaseLock(); }

}

const HTML = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <link rel="icon" href="data:," />
  <title>Inkling 2 Mini Safetensors OPFS + Multi-Bank WebGPU Loader Bench</title>
  <style>
    body { margin: 0; padding: 14px 18px; background: #0d1117; color: #c9d1d9; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  </style>
</head>
<body>
  <div id="app">Loading Inkling 2 Mini safetensors OPFS streaming benchmark...</div>
  <script type="module" src="./bench.js"></script>
</body>
</html>`;

const server = Bun.serve({
	port: PORT,
	maxRequestBodySize: 1024 * 1024,
	hostname: "127.0.0.1",
	async fetch(req) {
		const url = new URL(req.url);
		if (url.pathname === "/" || url.pathname === "/index.html") {
			return new Response(HTML, { headers: { "content-type": "text/html; charset=utf-8" } });
		}
		if (url.pathname === "/favicon.ico") {
			return new Response(null, { status: 204 });
		}
		if (url.pathname === "/bench.js") {
			return new Response(await buildBundle(), { headers: { "content-type": "application/javascript; charset=utf-8" } });
		}
		if (url.pathname === "/api/hf-inkling-probe") {
			return Response.json(await fetchHfInklingProbe());
		}
		if (url.pathname === "/api/hf-model-range") {
			return proxyHfModelRange(req);
		}
		if (url.pathname === "/api/fixture.safetensors") {
			return serveSyntheticRange(req, FIXTURE_FILE);
		}
		if (url.pathname === "/api/bench-256m.safetensors") {
			return serveSyntheticRange(req, BENCH_256M_FILE);
		}
		if (url.pathname === "/api/result") {
			if (req.method === "POST") {
				const bytes = new Uint8Array(await req.arrayBuffer());
				if (bytes.byteLength > 1024 * 1024) return new Response("Payload too large", { status: 413 });
				let result: any;
				try { result = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes)); } catch { return new Response("Invalid JSON", { status: 400 }); }
				const finite = (n: unknown) => typeof n === "number" && Number.isFinite(n) && n >= 0;
				if (!result || Array.isArray(result) || typeof result.ok !== "boolean" || typeof result.adapter !== "string" || typeof result.hfLiveVerified !== "boolean" || !Array.isArray(result.gpuErrors) || !result.gpuErrors.every((e: unknown) => typeof e === "string") || !Array.isArray(result.checks) || result.checks.some((c: any) => !c || typeof c.name !== "string" || typeof c.pass !== "boolean" || typeof c.note !== "string" || (c.skipped !== undefined && typeof c.skipped !== "boolean")) || !finite(result.checksTotal) || !finite(result.checksPassed) || result.checksTotal !== result.checks.filter((c: any) => !c.skipped).length || result.checksPassed !== result.checks.filter((c: any) => c.pass && !c.skipped).length || !Array.isArray(result.bench) || result.bench.some((r: any) => !r || typeof r.mode !== "string" || typeof r.gpuChecksumExact !== "boolean" || [r.bytesMiB,r.banks,r.spansCached,r.spansDownloaded,r.elapsedMs,r.throughputMBps,r.extrap18_89GBSec].some(n => !finite(n))) || result.gpuLifecycle?.devicesCreated !== 1 || result.gpuLifecycle?.devicesDestroyed !== 1 || (result.error !== undefined && typeof result.error !== "string") || (result.ok && (result.error || result.gpuErrors.length || result.checksPassed !== result.checksTotal || result.checks.length !== 10 || result.bench.length !== 3 || result.bench.some((r: any) => !r.gpuChecksumExact)))) return new Response("Invalid result", { status: 400 });
				lastResult = result;
				return Response.json({ ok: true });
			}
			return Response.json(lastResult ?? { pending: true });
		}
		return new Response("Not Found", { status: 404 });
	},
});

console.log(`SAFETENSORS_STREAM_READY:${server.port}`);
export { cachedHfHeader };
