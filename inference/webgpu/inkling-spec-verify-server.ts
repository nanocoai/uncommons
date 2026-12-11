// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Standalone Bun HTTP server for the Inkling 2 Mini GPU-resident speculative acceptance,
// 48-visit short-conv history commit, and ring-safe KV rollback benchmark.

import { join } from "node:path";

const PORT = Number(process.env.PORT ?? 4268);
const DIR = import.meta.dir;
const ENTRY = join(DIR, "inkling-spec-verify-bench.ts");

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
  <title>Inkling 2 Mini GPU-Resident Speculative Accept &amp; 48-Visit Rollback Bench</title>
  <style>
    body { margin: 0; padding: 14px 18px; background: #0d1117; color: #c9d1d9; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  </style>
</head>
<body>
  <div id="app">Loading Inkling 2 Mini speculative accept &amp; rollback benchmark...</div>
  <script type="module" src="./bench.js"></script>
</body>
</html>`;

Bun.serve({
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
		if (url.pathname === "/bench.js") {
			return new Response(await buildBundle(), { headers: { "content-type": "application/javascript; charset=utf-8" } });
		}
		if (url.pathname === "/api/result") {
			if (req.method === "POST") {
				const text = await req.text();
				if (text.length > 1024 * 1024) return new Response("Payload too large", { status: 413 });
				lastResult = JSON.parse(text);
				return Response.json({ ok: true });
			}
			return Response.json(lastResult ?? { pending: true });
		}
		return new Response("Not Found", { status: 404 });
	},
});

console.log(`Inkling spec-verify bench server listening at http://127.0.0.1:${PORT}/`);
