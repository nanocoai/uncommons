// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Standalone Bun HTTP server for Inkling 2 Mini 2.2g Speculative Engine verification & timing.
// Serves the bundled browser benchmark AND a real HTTP 206 Partial Content endpoint for the
// 822-tensor published-format parity fixture so OPFS cold/warm streaming is verified end-to-end.

import { join } from "node:path";
import { buildSyntheticInklingCheckpoint } from "./inkling-real-reference.ts";
import { INKLING_PARITY_48_CONFIG } from "./inkling-real-types.ts";

const PORT = Number(process.env.PORT ?? 4291);
if (!Number.isInteger(PORT) || PORT < 0 || PORT > 65535) throw new RangeError("PORT must be in 0..65535");
const DIR = import.meta.dir;
const ENTRY = join(DIR, "inkling-spec-bench.ts");
const MAX_RESULT_BYTES = 1024 * 1024;
const MAX_PROGRESS_BYTES = 4096;
const ALLOWED_ORIGINS = new Set([`http://127.0.0.1:${PORT}`, `http://localhost:${PORT}`]);

/** Read a POST body with a byte cap. Returns null when the declared or actual size exceeds it. */
async function readCappedText(req: Request, maxBytes: number): Promise<string | null> {
	const declared = Number(req.headers.get("content-length") ?? "0");
	if (!Number.isFinite(declared) || declared > maxBytes) return null;
	const buf = new Uint8Array(await req.arrayBuffer());
	if (buf.byteLength > maxBytes) return null;
	return new TextDecoder().decode(buf);
}

/** Only the bench page itself may POST progress/results (blocks other sites in the same browser). */
function isForeignOrigin(req: Request): boolean {
	const origin = req.headers.get("origin");
	return origin !== null && !ALLOWED_ORIGINS.has(origin);
}

let cachedBundle: string | null = null;
let lastResult: unknown = null;
let lastProgress = "init";
let cachedFixture: ReturnType<typeof buildSyntheticInklingCheckpoint> | null = null;

function getFixture() {
	if (!cachedFixture) {
		cachedFixture = buildSyntheticInklingCheckpoint(INKLING_PARITY_48_CONFIG, 20260420);
	}
	return cachedFixture;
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
  <title>Inkling 2 Mini 2.2g Speculative Engine Bench</title>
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
    .scope { margin-top: 8px; color: #8b949e; font-size: 11px; line-height: 1.4; }
  </style>
</head>
<body>
  <div id="app">Loading Inkling 2 Mini 2.2g Speculative Engine benchmark...</div>
  <script type="module" src="./bench.js"></script>
</body>
</html>`;

function serveRange(bytes: Uint8Array, rangeHeader: string | null): Response {
	const total = bytes.byteLength;
	if (!rangeHeader) {
		return new Response(bytes as Uint8Array<ArrayBuffer>, {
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
	return new Response(slice as Uint8Array<ArrayBuffer>, {
		status: 206,
		headers: {
			"content-type": "application/octet-stream",
			"accept-ranges": "bytes",
			"content-range": `bytes ${start}-${end}/${total}`,
			"content-length": String(slice.byteLength),
			etag: '"inkling-spec-parity-48-v1"',
		},
	});
}

const server = Bun.serve({
	hostname: "127.0.0.1",
	port: PORT,
	async fetch(req) {
		const url = new URL(req.url);
		if (url.pathname === "/" || url.pathname === "/index.html") {
			return new Response(HTML, { headers: { "content-type": "text/html; charset=utf-8" } });
		}
		if (url.pathname === "/bench.js") {
			return new Response(await buildBundle(), { headers: { "content-type": "application/javascript; charset=utf-8" } });
		}
		if (url.pathname === "/fixture/model.safetensors") {
			return serveRange(getFixture().safetensorsBytes, req.headers.get("range"));
		}
		if (url.pathname === "/fixture/config.json") {
			return Response.json(getFixture().configJson);
		}
		if (url.pathname === "/fixture/hf_quant_config.json") {
			return Response.json(getFixture().hfQuantConfigJson);
		}
		if (url.pathname === "/api/progress") {
			if (req.method === "POST") {
				if (isForeignOrigin(req)) return new Response("Forbidden", { status: 403 });
				const text = await readCappedText(req, MAX_PROGRESS_BYTES);
				if (text === null) return new Response("Payload too large", { status: 413 });
				lastProgress = text;
				return Response.json({ ok: true });
			}
			return new Response(lastProgress, { headers: { "content-type": "text/plain" } });
		}
		if (url.pathname === "/api/result") {
			if (req.method === "POST") {
				if (isForeignOrigin(req)) return new Response("Forbidden", { status: 403 });
				const raw = await readCappedText(req, MAX_RESULT_BYTES);
				if (raw === null) return new Response("Payload too large", { status: 413 });
				try {
					lastResult = JSON.parse(raw);
				} catch {
					return new Response("Invalid JSON", { status: 400 });
				}
				return Response.json({ ok: true });
			}
			return Response.json(lastResult ?? { pending: true });
		}
		return new Response("Not Found", { status: 404 });
	},
});

console.log(`SPEC_ENGINE_SERVER_READY:${server.port}`);
