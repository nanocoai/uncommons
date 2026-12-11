// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Standalone Bun HTTP server for the Inkling 2 Mini 2.2g Runnable DFlare Drafter verification suite.

import { join } from "node:path";
import { parseSafetensorsBuffer } from "../loader/safetensors.ts";
import { buildSyntheticInklingCheckpoint } from "./inkling-real-reference.ts";
import { INKLING_PARITY_48_CONFIG } from "./inkling-real-types.ts";
import { INKLING_MTP_PARITY_CONFIG, buildSyntheticMtpCheckpoint } from "./inkling-dspark-drafter-runtime.ts";

const PORT = Number(process.env.PORT ?? 4293);
if (!Number.isInteger(PORT) || PORT < 0 || PORT > 65535) throw new RangeError("PORT must be in 0..65535");
const DIR = import.meta.dir;
const ENTRY = join(DIR, "inkling-dspark-drafter-runtime-bench.ts");
const MAX_RESULT_BYTES = 1024 * 1024;

let cachedBundle: string | null = null;
let lastResult: unknown = null;
let lastProgress = "init";
let cachedMtpBytes: Uint8Array | null = null;

function getMtpBytes(): Uint8Array {
	if (!cachedMtpBytes) {
		const target = buildSyntheticInklingCheckpoint(INKLING_PARITY_48_CONFIG, 20260420);
		const hdr = parseSafetensorsBuffer(target.safetensorsBytes);
		const ee = hdr.tensors.get("model.llm.embed.weight")!;
		const ue = hdr.tensors.get("model.llm.unembed.weight")!;
		const emb = target.safetensorsBytes.subarray(ee.fileOffset, ee.fileOffset + ee.byteLength);
		const unemb = target.safetensorsBytes.subarray(ue.fileOffset, ue.fileOffset + ue.byteLength);
		cachedMtpBytes = buildSyntheticMtpCheckpoint(INKLING_MTP_PARITY_CONFIG, 20260421, emb, unemb).safetensorsBytes;
	}
	return cachedMtpBytes;
}

async function buildBundle(): Promise<string> {
	if (cachedBundle) return cachedBundle;
	const res = await Bun.build({ entrypoints: [ENTRY], target: "browser", format: "esm", minify: false });
	if (!res.success) throw new Error(`Bundle failed:\n${res.logs.map((l) => l.message).join("\n")}`);
	cachedBundle = await res.outputs[0]!.text();
	return cachedBundle;
}

const HTML = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <link rel="icon" href="data:," />
  <title>Inkling 2 Mini 2.2g Runnable DFlare Drafter Bench</title>
  <style>
    *, *::before, *::after { box-sizing: border-box; }
    body { margin: 0; padding: 14px 18px; background: #0d1117; color: #c9d1d9; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px; }
    h2 { margin: 0 0 6px; font-size: 15px; color: #f0f6fc; }
    h3 { margin: 12px 0 6px; font-size: 13px; color: #79c0ff; }
    .badge-pass { display: inline-block; padding: 3px 8px; border-radius: 4px; background: #143321; color: #3fb950; font-weight: 700; }
    .badge-fail { display: inline-block; padding: 3px 8px; border-radius: 4px; background: #3b171b; color: #f85149; font-weight: 700; }
    table { width: 100%; border-collapse: collapse; margin: 6px 0; }
    th, td { border: 1px solid #30363d; padding: 4px 7px; text-align: right; }
    th:first-child, td:first-child { text-align: left; }
    th { background: #161b22; color: #8b949e; }
    ul { margin: 4px 0; padding-left: 18px; line-height: 1.45; }
    .ok { color: #3fb950; }
    .bad { color: #f85149; }
    .table-scroll { overflow-x: auto; }
    li, .scope { overflow-wrap: anywhere; }
    .scope { margin-top: 8px; color: #8b949e; font-size: 11px; line-height: 1.4; }
  </style>
</head>
<body>
  <div id="app">Loading Inkling 2 Mini 2.2g Runnable DFlare Drafter benchmark...</div>
  <script type="module" src="./bench.js"></script>
</body>
</html>`;

function serveRange(bytes: Uint8Array, rangeHeader: string | null): Response {
	const total = bytes.byteLength;
	if (!rangeHeader) {
		return new Response(new Uint8Array(bytes).buffer, {
			status: 200,
			headers: { "content-type": "application/octet-stream", "accept-ranges": "bytes", "content-length": String(total) },
		});
	}
	const m = rangeHeader.match(/^bytes=(\d+)-(\d*)$/i);
	if (!m) return new Response("Invalid Range", { status: 416 });
	const start = Number(m[1]);
	const end = m[2] ? Math.min(total - 1, Number(m[2])) : total - 1;
	if (start > end || start >= total) {
		return new Response("Range Not Satisfiable", { status: 416, headers: { "content-range": `bytes */${total}` } });
	}
	const slice = bytes.subarray(start, end + 1);
	return new Response(new Uint8Array(slice).buffer, {
		status: 206,
		headers: {
			"content-type": "application/octet-stream",
			"accept-ranges": "bytes",
			"content-range": `bytes ${start}-${end}/${total}`,
			"content-length": String(slice.byteLength),
			etag: '"inkling-mtp-parity-v1"',
		},
	});
}

const server = Bun.serve({
	hostname: "127.0.0.1",
	port: PORT,
	maxRequestBodySize: MAX_RESULT_BYTES,
	async fetch(req) {
		const url = new URL(req.url);
		if (url.pathname === "/" || url.pathname === "/index.html") {
			return new Response(HTML, { headers: { "content-type": "text/html; charset=utf-8" } });
		}
		if (url.pathname === "/bench.js") {
			return new Response(await buildBundle(), { headers: { "content-type": "application/javascript; charset=utf-8" } });
		}
		if (url.pathname === "/fixture/mtp.safetensors") {
			return serveRange(getMtpBytes(), req.headers.get("range"));
		}
		if (url.pathname === "/api/progress") {
			if (req.method === "POST") {
				const text = await req.text();
				if (new TextEncoder().encode(text).byteLength > MAX_RESULT_BYTES) return new Response("Payload too large", { status: 413 });
				lastProgress = text;
				return Response.json({ ok: true });
			}
			return new Response(lastProgress, { headers: { "content-type": "text/plain" } });
		}
		if (url.pathname === "/api/result") {
			if (req.method === "POST") {
				try {
					const raw = await req.text();
					if (new TextEncoder().encode(raw).byteLength > MAX_RESULT_BYTES) return new Response("Payload too large", { status: 413 });
					const result = JSON.parse(raw);
					if (!result || typeof result !== "object" || Array.isArray(result) || typeof result.ok !== "boolean") throw new Error("Invalid result");
					lastResult = result;
				} catch { return Response.json({ error: "Invalid result JSON" }, { status: 400 }); }
				return Response.json({ ok: true });
			}
			return Response.json(lastResult ?? { pending: true });
		}
		return new Response("Not Found", { status: 404 });
	},
});

console.log(`DFLARE_RUNTIME_SERVER_READY:${server.port}`);
