// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/loader/inkling-16gb-profile-server.ts
//
// Hardened 127.0.0.1 HTTP server for live Chrome 158 WebGPU + OPFS SyncAccessHandle
// verification of Track B Capstone `2b.9` (`inkling-16gb-profile-bench.ts`).
//
// Usage:
//   bun run inference/loader/inkling-16gb-profile-server.ts [--port 4384] [--out <result.json>]

import fs from "node:fs";
import { dirname, join } from "node:path";

const args = process.argv.slice(2);
const argVal = (flag: string, def: string): string => {
	const i = args.indexOf(flag);
	return i >= 0 && args[i + 1] ? args[i + 1]! : def;
};

const PORT = Number(argVal("--port", "4384"));
if (!Number.isInteger(PORT) || PORT < 1024 || PORT > 65535) {
	throw new RangeError(`Invalid --port ${PORT}; expected integer in 1024..65535`);
}
const OUT_PATH = argVal("--out", "");
const DIR = dirname(import.meta.path);
const MAX_DONE_BYTES = 512 * 1024;

const built = await Bun.build({
	entrypoints: [join(DIR, "inkling-16gb-profile-bench.ts")],
	target: "browser",
	format: "esm",
});
if (!built.success) {
	console.error("inkling-16gb-profile-bench.ts build failed:", built.logs);
	process.exit(1);
}
const appJs = await built.outputs[0]!.text();

const HTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>2b.9 — Unified 16 GB Profile Component Benchmark</title>
<style>
  *, *::before, *::after { box-sizing: border-box; }
  body { margin: 0 auto; max-width: 1120px; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: #0a0f1d; color: #e2e8f0; padding: 14px 18px; }
  h1 { margin: 0 0 3px; font-size: 17px; }
  h2 { margin: 12px 0 5px; font-size: 12.5px; color: #93c5fd; text-transform: uppercase; letter-spacing: 0.05em; }
  .sub { color: #94a3b8; font-size: 11.5px; margin-bottom: 8px; }
  .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 8px; margin-bottom: 10px; }
  .card { background: #111827; border: 1px solid #1f2937; border-radius: 8px; padding: 8px 10px; }
  .label { font-size: 9.5px; text-transform: uppercase; letter-spacing: 0.06em; color: #94a3b8; }
  .val { font-size: 14.5px; font-weight: 700; margin-top: 3px; color: #f8fafc; }
  .val.ok { color: #34d399; }
  .val.fail { color: #f87171; }
  table { width: 100%; border-collapse: collapse; font-size: 11.5px; background: #111827; border: 1px solid #1f2937; border-radius: 8px; overflow: hidden; margin-bottom: 8px; }
  th, td { text-align: left; padding: 5px 7px; border-bottom: 1px solid #1f2937; }
  th { background: #162033; color: #cbd5e1; font-weight: 600; }
  .status { font-family: ui-monospace, monospace; font-size: 11.5px; color: #7dd3fc; margin-bottom: 8px; }
</style>
</head>
<body>
  <h1>2b.9 — Unified &lt;= 9.5 GiB 16 GB Profile (Q25/Balanced + Hybrid Q3A/Q4LM &amp; Q3S + KV35_H128 + OPFS)</h1>
  <div id="meta-line" class="sub">Initializing Chrome WebGPU + OPFS SyncAccessHandle unified 16 GB profile verification...</div>
  <div id="status" class="status">Booting...</div>
  <div class="cards">
    <div class="card"><div class="label">Verdict</div><div id="verdict" class="val">Running...</div></div>
    <div class="card"><div class="label">Hybrid K=1 (Cool / Sust)</div><div id="card-hybrid" class="val">—</div></div>
    <div class="card"><div class="label">Q3S K=1 (Cool / Sust)</div><div id="card-q3s" class="val">—</div></div>
    <div class="card"><div class="label">Real OPFS Q25 Read</div><div id="card-opfs" class="val">—</div></div>
    <div class="card"><div class="label">Chained Hybrid Parity</div><div id="card-parity" class="val">—</div></div>
    <div class="card"><div class="label">GPU / Console Errors</div><div id="card-errors" class="val">—</div></div>
  </div>
  <h2>1. Four Unified &lt;= 9.50 / &lt;= 8.50 GiB 16 GB Profiles (32K Context, Component-Composed K=1 &amp; K=4)</h2>
  <table>
    <thead><tr><th>Profile ID</th><th>32K Modeled Budget (BF16 GPU Embed)</th><th>32K Modeled Budget (CPU-Indexed Embed)</th><th>Cool K=1</th><th>Tight-Loop Projection K=1</th><th>Proj. Spec K=4 (Cool / Sust)</th></tr></thead>
    <tbody id="tbl-profiles"></tbody>
  </table>
  <h2>2. Live Chrome 158 Published-Geometry Single-Submit Component Breakdown</h2>
  <table>
    <thead><tr><th>Subsystem</th><th>Cool (Median)</th><th>Post-warmup (measured or scaled)</th><th>Geometry &amp; Scope</th></tr></thead>
    <tbody id="tbl-components"></tbody>
  </table>
  <script type="module" src="./app.js"></script>
</body>
</html>`;

const SEC_HEADERS: Record<string, string> = {
	"Content-Security-Policy":
		"default-src 'self'; script-src 'self' blob:; worker-src 'self' blob:; style-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; object-src 'none'; frame-ancestors 'self'",
	"X-Content-Type-Options": "nosniff",
	"X-Frame-Options": "SAMEORIGIN",
	"Referrer-Policy": "no-referrer",
	"Cache-Control": "no-store",
};

function respond(body: string | Uint8Array, status: number, contentType: string): Response {
	return new Response(body, { status, headers: { ...SEC_HEADERS, "Content-Type": contentType } });
}

Bun.serve({
	hostname: "127.0.0.1",
	port: PORT,
	async fetch(req: Request): Promise<Response> {
		if (req.url.length > 2048) return respond("URI Too Long", 414, "text/plain; charset=utf-8");
		if (req.url.includes("..") || req.url.includes("\\") || /%2e/i.test(req.url) || /%5c/i.test(req.url)) {
			return respond("Bad Request", 400, "text/plain; charset=utf-8");
		}
		let url: URL;
		try {
			url = new URL(req.url);
		} catch {
			return respond("Bad Request", 400, "text/plain; charset=utf-8");
		}
		const path = url.pathname;

		if (req.method === "POST" && path === "/done") {
			const cl = Number(req.headers.get("content-length") ?? "0");
			if (cl > MAX_DONE_BYTES) return respond("Payload Too Large", 413, "text/plain; charset=utf-8");
			const text = await req.text();
			if (text.length > MAX_DONE_BYTES) return respond("Payload Too Large", 413, "text/plain; charset=utf-8");
			try {
				const parsed = JSON.parse(text);
				if (OUT_PATH) fs.writeFileSync(OUT_PATH, JSON.stringify(parsed, null, 2));
				console.log("[2b.9 DONE]", JSON.stringify(parsed));
				return respond('{"ok":true}', 200, "application/json");
			} catch {
				return respond("Invalid JSON", 400, "text/plain; charset=utf-8");
			}
		}

		if (req.method !== "GET" && req.method !== "HEAD") {
			return respond("Method Not Allowed", 405, "text/plain; charset=utf-8");
		}
		if (path === "/" || path === "/index.html") {
			return respond(HTML, 200, "text/html; charset=utf-8");
		}
		if (path === "/app.js") {
			return respond(appJs, 200, "application/javascript; charset=utf-8");
		}
		return respond("Not Found", 404, "text/plain; charset=utf-8");
	},
});

console.log(`2b.9 unified 16 GB profile bench server listening on http://127.0.0.1:${PORT}/`);
