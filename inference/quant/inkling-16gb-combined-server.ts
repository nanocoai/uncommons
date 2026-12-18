// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/quant/inkling-16gb-combined-server.ts
//
// Hardened 127.0.0.1 HTTP server for live Chrome 158 WebGPU 3-axis co-execution verification
// of Track B `2b.7` (`inkling-16gb-combined-bench.ts`).
//
// Usage:
//   bun run inference/quant/inkling-16gb-combined-server.ts \
//     [--port 4376] [--summary <eval-summary.json>] [--out <result.json>]

import fs from "node:fs";
import { dirname, join, resolve } from "node:path";

const args = process.argv.slice(2);
const argVal = (flag: string, def: string): string => {
	const i = args.indexOf(flag);
	return i >= 0 && args[i + 1] ? args[i + 1]! : def;
};

const PORT = Number(argVal("--port", "4376"));
if (!Number.isInteger(PORT) || PORT < 1024 || PORT > 65535) {
	throw new RangeError(`Invalid --port ${PORT}; expected integer in 1024..65535`);
}
const SUMMARY_PATH = argVal("--summary", "");
const OUT_PATH = argVal("--out", "");
const DIR = dirname(import.meta.path);
const MAX_DONE_BYTES = 512 * 1024;

let evalSummaryText = "{}";
if (SUMMARY_PATH) {
	const resolved = resolve(SUMMARY_PATH);
	if (fs.existsSync(resolved)) {
		evalSummaryText = fs.readFileSync(resolved, "utf8");
	}
}

const built = await Bun.build({
	entrypoints: [join(DIR, "inkling-16gb-combined-bench.ts")],
	target: "browser",
	format: "esm",
});
if (!built.success) {
	console.error("inkling-16gb-combined-bench.ts build failed:", built.logs);
	process.exit(1);
}
const appJs = await built.outputs[0]!.text();

const HTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>2b.7 — Combined 16 GB 3-Axis Quality Gate &amp; WebGPU Co-Execution Proof</title>
<style>
  *, *::before, *::after { box-sizing: border-box; }
  body { margin: 0 auto; max-width: 1160px; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: #0a0f1d; color: #e2e8f0; padding: 16px 20px; }
  h1 { margin: 0 0 4px; font-size: 18px; }
  h2 { margin: 14px 0 6px; font-size: 13px; color: #93c5fd; text-transform: uppercase; letter-spacing: 0.05em; }
  .sub { color: #94a3b8; font-size: 12px; margin-bottom: 10px; }
  .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 8px; margin-bottom: 12px; }
  .card { background: #111827; border: 1px solid #1f2937; border-radius: 9px; padding: 8px 10px; }
  .label { font-size: 10px; text-transform: uppercase; letter-spacing: 0.06em; color: #94a3b8; }
  .val { font-size: 15px; font-weight: 700; margin-top: 3px; color: #f8fafc; }
  .val.ok { color: #34d399; }
  .val.fail { color: #f87171; }
  table { width: 100%; border-collapse: collapse; font-size: 11.5px; background: #111827; border: 1px solid #1f2937; border-radius: 8px; overflow: hidden; margin-bottom: 10px; }
  th, td { text-align: left; padding: 5px 7px; border-bottom: 1px solid #1f2937; }
  th { background: #162033; color: #cbd5e1; font-weight: 600; }
  .status { font-family: ui-monospace, monospace; font-size: 11.5px; color: #7dd3fc; margin-bottom: 8px; }
</style>
</head>
<body>
  <h1>2b.7 — Combined 16 GB 3-Axis Quality Gate (Q25/Mixed Experts + Q3A/Q3S Dense + KV35_H128)</h1>
  <div id="meta-line" class="sub">Initializing Chrome WebGPU single-device 3-axis co-execution verification...</div>
  <div id="status" class="status">Booting...</div>
  <div class="cards">
    <div class="card"><div class="label">Verdict</div><div id="verdict" class="val">Running...</div></div>
    <div class="card"><div class="label">3-Axis GPU Co-Exec</div><div id="card-gpu" class="val">—</div></div>
    <div class="card"><div class="label">GPU / Console Errors</div><div id="card-errors" class="val">—</div></div>
    <div class="card"><div class="label">Chained LM Parity</div><div id="card-lm" class="val">—</div></div>
    <div class="card"><div class="label">48v Ref Parity</div><div id="card-base" class="val">—</div></div>
    <div class="card"><div class="label">Best 32K &lt;= 9.5 GiB</div><div id="card-budget" class="val">—</div></div>
    <div class="card"><div class="label">10-Case (codex-1 #1696)</div><div id="card-ten" class="val">—</div></div>
  </div>
  <h2>1. Live Chrome 158 WebGPU Single-Device Chained 3-Axis Co-Execution (Q25/Q3 + Q3A/Q3S + KV35_H128)</h2>
  <table>
    <thead><tr><th>Arm</th><th>3-Axis Pipeline</th><th>QKV MaxAbs</th><th>KV35 Attn MaxAbs</th><th>Slab MoE MaxAbs</th><th>Softcap LM Head Parity</th><th>GPU Pass</th><th>Status</th></tr></thead>
    <tbody id="tbl-gpu"></tbody>
  </table>
  <h2>2. Real Published fcd43a4 Layer 0 + L0/L12 MoE + Unembed 3-Axis Decomposition (84.4% Q3A KL = LM Head!)</h2>
  <table>
    <thead><tr><th>Real fcd43a4 Arm</th><th>Attn Cos</th><th>MoE Cos</th><th>Combined Logit Cos (SQNR)</th><th>KL (nats)</th></tr></thead>
    <tbody id="tbl-real"></tbody>
  </table>
  <h2>3. Full 48-Visit 3-Axis Interaction &amp; 32K Resident Budget Matrix</h2>
  <table>
    <thead><tr><th>Arm</th><th>32K Resident</th><th>9.5 GiB Fit</th><th>Mean KL</th><th>Top-1</th><th>DFlare Draft Agree</th><th>Compounding</th></tr></thead>
    <tbody id="tbl-arms"></tbody>
  </table>
  <script type="module" src="/app.js"></script>
</body>
</html>`;

const SEC_HEADERS: Record<string, string> = {
	"Content-Security-Policy":
		"default-src 'self'; script-src 'self'; style-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; object-src 'none'; frame-ancestors 'self'",
	"X-Content-Type-Options": "nosniff",
	"Referrer-Policy": "no-referrer",
	"Cross-Origin-Opener-Policy": "same-origin",
	"Cross-Origin-Embedder-Policy": "require-corp",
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
				console.log("[2b.7 DONE]", JSON.stringify(parsed));
				return respond('{"ok":true}', 200, "application/json");
			} catch {
				return respond("Invalid JSON", 400, "text/plain; charset=utf-8");
			}
		}

		if (req.method !== "GET" && req.method !== "HEAD") {
			return respond("Method Not Allowed", 405, "text/plain; charset=utf-8");
		}
		if (path === "/" || path === "/index.html") {
			return respond(HTML.replace('src="/app.js"', 'src="app.js"'), 200, "text/html; charset=utf-8");
		}
		if (path === "/app.js") {
			return respond(appJs, 200, "application/javascript; charset=utf-8");
		}
		if (path === "/eval-summary.json") {
			return respond(evalSummaryText, 200, "application/json; charset=utf-8");
		}
		return respond("Not Found", 404, "text/plain; charset=utf-8");
	},
});

console.log(`2b.7 combined 3-axis bench server listening on http://127.0.0.1:${PORT}/`);
