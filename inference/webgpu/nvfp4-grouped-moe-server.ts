// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Standalone Bun HTTP server for the Inkling 2 Mini Grouped Multi-Token NVFP4 & MXFP8 MoE benchmark.

import { join } from "node:path";

const PORT = Number(process.env.PORT ?? 4250);
if (!Number.isInteger(PORT) || PORT < 0 || PORT > 65535) throw new RangeError("PORT must be an integer in 0..65535");
const MAX_RESULT_BYTES = 1024 * 1024;
const DIR = import.meta.dir;
const ENTRY = join(DIR, "nvfp4-grouped-moe-bench.ts");

let cachedBundle: string | null = null;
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

const HTML = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <link rel="icon" href="data:," />
  <title>Inkling 2 Mini Grouped NVFP4 &amp; MXFP8 MoE WebGPU Bench</title>
  <style>
    *, *::before, *::after { box-sizing: border-box; }
    body { margin: 0; padding: 14px 18px; background: #0d1117; color: #c9d1d9; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
    #app { min-width: 0; overflow-wrap: anywhere; }
    @media(max-width:560px) { body { padding: 12px; } }
  </style>
</head>
<body>
  <div id="app">Loading grouped NVFP4 &amp; MXFP8 MoE benchmark...</div>
  <script type="module" src="./bench.js"></script>
</body>
</html>`;

const server = Bun.serve({
	port: PORT,
	hostname: "127.0.0.1",
	maxRequestBodySize: MAX_RESULT_BYTES,
	async fetch(req) {
		const url = new URL(req.url);
		if (url.pathname === "/" || url.pathname === "/index.html") {
			return new Response(HTML, { headers: { "content-type": "text/html; charset=utf-8" } });
		}
		if (url.pathname === "/favicon.ico") {
			return new Response(null, { status: 204 });
		}
		if (url.pathname === "/bench.js") {
			const js = await buildBundle();
			return new Response(js, { headers: { "content-type": "application/javascript; charset=utf-8" } });
		}
		if (url.pathname === "/api/result") {
			if (req.method === "POST") {
				try {
					const text = await req.text();
					if (new TextEncoder().encode(text).byteLength > MAX_RESULT_BYTES) return Response.json({ error: "Result too large" }, { status: 413 });
					const r = JSON.parse(text);
					const finite = (x: unknown) => typeof x === "number" && Number.isFinite(x);
					if (!r || typeof r !== "object" || Array.isArray(r) || typeof r.ok !== "boolean" ||
						!r.gpuLifecycle || !Number.isInteger(r.gpuLifecycle.devicesCreated) || !Number.isInteger(r.gpuLifecycle.devicesDestroyed) ||
						!Array.isArray(r.gpuErrors) || r.gpuErrors.some((e: unknown) => typeof e !== "string")) throw new Error("Invalid result");
					if (r.error !== undefined) {
						if (r.ok !== false || typeof r.error !== "string") throw new Error("Invalid error result");
					} else if (typeof r.adapter !== "string" || typeof r.scopeNote !== "string" ||
						![r.worstErr, r.k1SingleBaselineMs, r.checksPassed, r.checksTotal].every(finite) ||
						!Array.isArray(r.checks) || r.checks.some((c: any) => !c || typeof c.name !== "string" || typeof c.note !== "string" || typeof c.pass !== "boolean" || !finite(c.maxErr)) ||
						!Array.isArray(r.bench) || r.bench.some((b: any) => !b || typeof b.label !== "string" || typeof b.pass !== "boolean" ||
							![b.tokens, b.avgActiveExperts, b.avgTiles, b.total48Ms, b.msPerTok, b.tokPerSec, b.effGbPerSec, b.maxAbsErr, b.outputChecked].every(finite) ||
							!(b.ungrouped48Ms === null || finite(b.ungrouped48Ms)) || !(b.speedupVsUngrouped === null || finite(b.speedupVsUngrouped)))) throw new Error("Invalid benchmark result");
					lastResult = r;
				} catch {
					return Response.json({ error: "Invalid result JSON" }, { status: 400 });
				}
				return Response.json({ ok: true });
			}
			return Response.json(lastResult ?? { pending: true });
		}
		return new Response("Not Found", { status: 404 });
	},
});

console.log(`GROUPED_MOE_SERVER_READY:${server.port}`);
