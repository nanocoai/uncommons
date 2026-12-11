// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Standalone Bun server for the live Chrome Inkling 2 Mini prompt prefill
// (banded Flash-Prefill attention, 2D BF16 GEMM, and batched static/dynamic SConv) benchmark.

import { join } from "node:path";

const PORT = Number(process.env.PORT || 4240);
const DIR = import.meta.dir;

const built = await Bun.build({
	entrypoints: [join(DIR, "inkling-prefill-bench.ts")],
	target: "browser",
	format: "esm",
	minify: false,
});
if (!built.success) {
	console.error("Build failed:", built.logs);
	process.exit(1);
}
const bundleJs = await built.outputs[0]!.text();

const HTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<link rel="icon" href="data:," />
<title>Inkling 2 Mini Prompt Prefill WebGPU Bench</title>
<style>
  body { margin: 0; padding: 16px 20px; background: #0d1117; color: #c9d1d9; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
</style>
</head>
<body>
<div id="app">Loading...</div>
<script type="module" src="./inkling-prefill-bench.js"></script>
</body>
</html>`;

let latestResult: string | null = null;

const server = Bun.serve({
	port: PORT,
	hostname: "127.0.0.1",
	async fetch(req) {
		const url = new URL(req.url);
		if (url.pathname === "/" || url.pathname === "/index.html") {
			return new Response(HTML, { headers: { "content-type": "text/html; charset=utf-8" } });
		}
		if (url.pathname === "/favicon.ico") {
			return new Response(null, { status: 204 });
		}
		if (url.pathname === "/inkling-prefill-bench.js") {
			return new Response(bundleJs, { headers: { "content-type": "application/javascript; charset=utf-8" } });
		}
		if (url.pathname === "/api/result" && req.method === "POST") {
			latestResult = await req.text();
			return Response.json({ ok: true });
		}
		if (url.pathname === "/api/result" && req.method === "GET") {
			if (!latestResult) return new Response(JSON.stringify({ pending: true }), { status: 202, headers: { "content-type": "application/json" } });
			return new Response(latestResult, { headers: { "content-type": "application/json" } });
		}
		return new Response("Not found", { status: 404 });
	},
});

console.log(`Inkling prefill bench server listening at http://127.0.0.1:${server.port}/`);
