// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Self-contained Bun HTTP server for the Inkling 2 Mini K=1..8 target-verify dense benchmark.

import { join } from "node:path";

const PORT = Number(process.env.PORT ?? "4282");
const DIR = import.meta.dir;
const MAX_RESULT_BYTES = 1024 * 1024;

let latestResult: string | null = null;
let cachedJs: string | null = null;

async function buildBundle(): Promise<string> {
	const out = await Bun.build({
		entrypoints: [join(DIR, "inkling-kstep-dense-bench.ts")],
		target: "browser",
		minify: false,
	});
	if (!out.success) {
		throw new Error(out.logs.map((l) => l.message).join("\n"));
	}
	return await out.outputs[0]!.text();
}

const HTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<link rel="icon" href="data:," />
<title>Inkling 2 Mini K=1..8 Target-Verify Dense + Attention + Grouped MoE Bench</title>
<style>
body{margin:0;padding:16px 20px;background:#0d1117;color:#c9d1d9;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
</style>
</head>
<body>
<div id="root">Loading benchmark bundle...</div>
<script type="module" src="./bench.js"></script>
</body>
</html>`;

cachedJs = await buildBundle();

const server = Bun.serve({
	port: PORT,
	hostname: "127.0.0.1",
	async fetch(req) {
		const url = new URL(req.url);
		if (url.pathname === "/" || url.pathname === "/index.html") {
			return new Response(HTML, { headers: { "content-type": "text/html; charset=utf-8", "cache-control": "no-store" } });
		}
		if (url.pathname === "/favicon.ico") return new Response(null, { status: 204 });
		if (url.pathname === "/bench.js") {
			if (url.searchParams.has("fresh")) cachedJs = await buildBundle();
			return new Response(cachedJs ?? (await buildBundle()), {
				headers: { "content-type": "application/javascript; charset=utf-8", "cache-control": "no-store" },
			});
		}
		if (url.pathname === "/api/result") {
			if (req.method === "POST") {
				const text = await req.text();
				if (text.length > MAX_RESULT_BYTES) {
					return new Response(JSON.stringify({ error: "payload too large" }), { status: 413 });
				}
				try {
					JSON.parse(text);
				} catch {
					return new Response(JSON.stringify({ error: "invalid JSON" }), { status: 400 });
				}
				latestResult = text;
				console.log(`[result POST] ${text.length} bytes`);
				return new Response(JSON.stringify({ ok: true }), { headers: { "content-type": "application/json" } });
			}
			return new Response(latestResult ?? JSON.stringify({ pending: true }), {
				headers: { "content-type": "application/json", "cache-control": "no-store" },
			});
		}
		return new Response("Not found", { status: 404 });
	},
});

console.log(`Inkling K-Step Target-Verify Dense bench listening at http://127.0.0.1:${server.port}/`);
