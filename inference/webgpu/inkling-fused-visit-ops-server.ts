// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Localhost-only hardened Bun verification server for `inkling-fused-visit-ops-bench.ts` (PORT=4298).

import { join } from "node:path";

const DIR = import.meta.dir;
const PORT = Number(process.env.PORT ?? "4298");
const MAX_POST_BYTES = 262_144;
const ALLOWED_ORIGINS = new Set([
	`http://127.0.0.1:${PORT}`,
	`http://localhost:${PORT}`,
	"https://uncommons.dev",
]);

const built = await Bun.build({
	entrypoints: [join(DIR, "inkling-fused-visit-ops-bench.ts")],
	target: "browser",
	format: "esm",
});
if (!built.success) {
	console.error(built.logs);
	process.exit(1);
}
const benchJs = await built.outputs[0]!.text();

const HTML = `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Inkling 2 Mini Lever 2 Fused Visit Small-Ops</title>
<style>
body { font-family: ui-sans-serif, system-ui, sans-serif; background: #0d1117; color: #e6edf3; margin: 18px; }
h1 { font-size: 17px; margin: 0 0 6px; }
h2 { font-size: 14px; margin: 14px 0 6px; color: #c9d1d9; }
.sub { font-size: 13px; color: #8b949e; margin-bottom: 10px; }
.ok { color: #3fb950; font-weight: 600; }
.fail { color: #f85149; font-weight: 600; }
table { border-collapse: collapse; width: 100%; font-size: 12px; margin-bottom: 10px; }
th, td { border: 1px solid #30363d; padding: 5px 8px; text-align: left; }
th { background: #161b22; }
</style></head><body>
<h1>Inkling 2 Mini Lever 2 Fused High-Occupancy Visit Small-Ops (48-Visit Sustained A/B)</h1>
<div id="status" class="sub">Booting Chrome WebGPU parity &amp; sustained 64-token A/B...</div>
<div id="root"></div>
<script type="module" src="./bench.js"></script>
</body></html>`;

let latestProgress = "booting";
let latestResult: string | null = null;

function sameOriginAllowed(req: Request, url: URL): boolean {
	const origin = req.headers.get("origin");
	if (!origin) return true;
	if (ALLOWED_ORIGINS.has(origin) || origin === url.origin) return true;
	const host = req.headers.get("host");
	if (host && (origin === `http://${host}` || origin === `https://${host}`)) return true;
	return false;
}

Bun.serve({
	hostname: "127.0.0.1",
	port: PORT,
	maxRequestBodySize: MAX_POST_BYTES,
	async fetch(req: Request) {
		const url = new URL(req.url);
		const p = url.pathname.replace(/\/+$/, "") || "/";
		if (req.method === "GET" && p === "/favicon.ico") {
			return new Response(null, { status: 204 });
		}
		if (req.method === "GET" && (p === "/" || p === "/index.html")) {
			return new Response(HTML, { headers: { "content-type": "text/html; charset=utf-8" } });
		}
		if (req.method === "GET" && p === "/bench.js") {
			return new Response(benchJs, { headers: { "content-type": "application/javascript; charset=utf-8" } });
		}
		if (p === "/api/progress") {
			if (req.method === "POST") {
				if (!sameOriginAllowed(req, url)) return new Response("Forbidden origin", { status: 403 });
				if (Number(req.headers.get("content-length")) > 4096) return new Response("Too large", { status: 413 });
				latestProgress = (await req.text()).slice(0, 500);
				return new Response("ok");
			}
			return new Response(latestProgress, { headers: { "content-type": "text/plain; charset=utf-8" } });
		}
		if (p === "/api/result") {
			if (req.method === "POST") {
				if (!sameOriginAllowed(req, url)) return new Response("Forbidden origin", { status: 403 });
				if (Number(req.headers.get("content-length")) > MAX_POST_BYTES) return new Response("Too large", { status: 413 });
				const raw = await req.text();
				if (raw.length > MAX_POST_BYTES) return new Response("Too large", { status: 413 });
				try {
					JSON.parse(raw);
				} catch {
					return new Response("Invalid JSON", { status: 400 });
				}
				latestResult = raw;
				return new Response("ok");
			}
			return new Response(latestResult ?? JSON.stringify({ pending: true, progress: latestProgress }), {
				headers: { "content-type": "application/json; charset=utf-8" },
			});
		}
		return new Response("Not found", { status: 404 });
	},
});

console.log(`FUSED_VISIT_OPS_SERVER_READY:${PORT}`);
