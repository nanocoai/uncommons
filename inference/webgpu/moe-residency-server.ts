// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Serves the full-residency Inkling 2 Mini MoE decode benchmark:
//   PORT=4263 bun inference/webgpu/moe-residency-server.ts
// Open http://127.0.0.1:4263/?fresh=1 in Chrome. Query options: rounds (1-20), tokens (1-32),
// ballast (GB, 0-8), variants=default (landed kernel only).

import { join } from "node:path";

const PORT = Number(process.env.PORT ?? 4263);
const ENTRY = join(import.meta.dir, "moe-residency-bench.ts");
const MAX_RESULT_BYTES = 1024 * 1024;

let cachedBundle: string | null = null;
let lastResult: unknown = null;

async function bundle(): Promise<string> {
	if (cachedBundle) return cachedBundle;
	const res = await Bun.build({ entrypoints: [ENTRY], target: "browser", format: "esm", minify: false });
	if (!res.success) throw new Error(`Bundle build failed:\n${res.logs.map((l) => l.message).join("\n")}`);
	cachedBundle = await res.outputs[0]!.text();
	return cachedBundle;
}

const HTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,">
<title>Inkling 2 Mini full-residency MoE decode bench</title>
<style>body{margin:0;padding:14px 18px;background:#0d1117;color:#c9d1d9;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}</style>
</head>
<body>
<div id="app">Loading full-residency MoE benchmark...</div>
<script type="module" src="./bench.js"></script>
</body>
</html>`;

Bun.serve({
	port: PORT,
	hostname: "127.0.0.1",
	async fetch(req) {
		const { pathname } = new URL(req.url);
		if (pathname === "/" || pathname === "/index.html") {
			return new Response(HTML, { headers: { "content-type": "text/html; charset=utf-8" } });
		}
		if (pathname === "/favicon.ico") return new Response(null, { status: 204 });
		if (pathname === "/bench.js") {
			return new Response(await bundle(), { headers: { "content-type": "application/javascript; charset=utf-8" } });
		}
		if (pathname === "/api/result") {
			if (req.method === "POST") {
				const text = await req.text();
				if (text.length > MAX_RESULT_BYTES) return Response.json({ error: "result too large" }, { status: 413 });
				try {
					lastResult = JSON.parse(text);
				} catch {
					return Response.json({ error: "invalid JSON" }, { status: 400 });
				}
				return Response.json({ ok: true });
			}
			return Response.json(lastResult ?? { pending: true });
		}
		return new Response("Not Found", { status: 404 });
	},
});

console.log(`Full-residency MoE bench at http://127.0.0.1:${PORT}/`);
