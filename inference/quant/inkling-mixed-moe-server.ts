// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Hardened 127.0.0.1 verification server for Track B 2b.1 (`inference/quant/inkling-mixed-moe-bench.ts`).

import path from "node:path";

const PORT = Number(process.env.PORT ?? "4321");
const MAX_BODY_BYTES = 2 * 1024 * 1024;
const BENCH_ENTRY = path.resolve(import.meta.dir, "inkling-mixed-moe-bench.ts");

let bundleJs = "";
async function buildBundle(): Promise<string> {
	const res = await Bun.build({
		entrypoints: [BENCH_ENTRY],
		target: "browser",
		minify: false,
	});
	if (!res.success) {
		throw new Error(res.logs.map((l) => l.message).join("\n"));
	}
	return await res.outputs[0]!.text();
}

bundleJs = await buildBundle();

let lastResult: unknown = null;
let lastProgress = "booting";

const HTML = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Inkling 2 Mini 2b.1 — Sub-9.5 GiB Mixed Q25/Q3 MoE Quantizer &amp; DSpark Eval</title>
  <style>
    body { margin: 16px; background: #0d1117; color: #e6edf3; font: 13px/1.45 ui-monospace, SFMono-Regular, Menlo, monospace; }
    h2 { margin: 0 0 8px; font-size: 16px; }
    h3 { margin: 14px 0 6px; font-size: 13px; color: #9ecbff; }
    .badge-pass { display: inline-block; padding: 4px 10px; border-radius: 6px; background: #123b22; color: #3fb950; font-weight: 700; }
    .badge-fail { display: inline-block; padding: 4px 10px; border-radius: 6px; background: #3b1212; color: #f85149; font-weight: 700; }
    .table-scroll { overflow-x: auto; }
    table { border-collapse: collapse; width: 100%; font-size: 12px; margin-bottom: 10px; }
    th, td { border: 1px solid #30363d; padding: 4px 8px; text-align: right; white-space: nowrap; }
    th:first-child, td:first-child { text-align: left; }
    th { background: #161b22; color: #8b949e; }
    ul { margin: 4px 0; padding-left: 18px; line-height: 1.45; }
    li, .scope { overflow-wrap: anywhere; }
    .ok { color: #3fb950; }
    .bad { color: #f85149; }
    .scope { margin-top: 8px; color: #8b949e; font-size: 11px; line-height: 1.4; }
  </style>
</head>
<body>
  <div id="app">Starting 2b.1 sub-9.5 GiB mixed Q25/Q3 MoE verification...</div>
  <script type="module" src="./bench.js"></script>
</body>
</html>`;

const server = Bun.serve({
	hostname: "127.0.0.1",
	port: PORT,
	maxRequestBodySize: MAX_BODY_BYTES,
	async fetch(req) {
		const url = new URL(req.url);
		if (req.method === "GET" && (url.pathname === "/" || url.pathname === "/index.html")) {
			return new Response(HTML, {
				headers: {
					"content-type": "text/html; charset=utf-8",
					"x-content-type-options": "nosniff",
					"cache-control": "no-store",
				},
			});
		}
		if (req.method === "GET" && url.pathname === "/bench.js") {
			return new Response(bundleJs, {
				headers: {
					"content-type": "application/javascript; charset=utf-8",
					"x-content-type-options": "nosniff",
					"cache-control": "no-store",
				},
			});
		}
		if (url.pathname === "/api/progress") {
			if (req.method === "POST") {
				const text = await req.text();
				if (text.length > 4096) return new Response("Payload Too Large", { status: 413 });
				lastProgress = text;
				return new Response("ok");
			}
			if (req.method === "GET") {
				return Response.json({ progress: lastProgress });
			}
			return new Response("Method Not Allowed", { status: 405 });
		}
		if (url.pathname === "/api/result") {
			if (req.method === "POST") {
				const raw = await req.text();
				if (raw.length > MAX_BODY_BYTES) return new Response("Payload Too Large", { status: 413 });
				try {
					lastResult = JSON.parse(raw);
				} catch {
					return new Response("Invalid JSON", { status: 400 });
				}
				return new Response("ok");
			}
			if (req.method === "GET") {
				if (lastResult === null) return new Response("Pending", { status: 202 });
				return Response.json(lastResult);
			}
			return new Response("Method Not Allowed", { status: 405 });
		}
		return new Response("Not Found", { status: 404 });
	},
});

console.log(`MIXED_MOE_QUANT_SERVER_READY:${server.port}`);
