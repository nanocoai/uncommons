// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Serves the native NVFP4 + MXFP8 Inkling 2 Mini WebGPU kernel benchmark:
//   bun inference/webgpu/nvfp4-server.ts [port]
// Works both directly at http://127.0.0.1:<port>/ and under /vm/<vmId>/<port>/ preview.

import path from "node:path";

const dir = import.meta.dir;
const port = Number(process.argv[2] ?? 4184);

const HTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Inkling 2 Mini Native NVFP4 + MXFP8 WebGPU Kernels</title>
<style>
*{box-sizing:border-box}
body{font:13px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace;margin:16px;background:#0e1014;color:#e2e6ee;max-width:100%}
header{display:flex;flex-wrap:wrap;gap:8px 12px;align-items:center;margin-bottom:12px}
h1{font-size:15px;margin:0}
button{font:inherit;padding:5px 10px;border-radius:6px;border:1px solid #353b48;background:#1c212b;color:#e2e6ee;cursor:pointer}
button:disabled{opacity:.5;cursor:default}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#141820;border:1px solid #252b36;border-radius:8px;padding:12px;margin:0}
</style>
</head>
<body>
<header>
  <h1>Inkling 2 Mini Native NVFP4 + MXFP8 WebGPU Kernels</h1>
  <button id="rerun" type="button">Re-run benchmark</button>
</header>
<pre id="out">Starting WebGPU benchmark...</pre>
<script type="module" src="./nvfp4-bench.js"></script>
</body>
</html>`;

let latestResult: string | null = null;

Bun.serve({
	port,
	hostname: "127.0.0.1",
	async fetch(req) {
		const { pathname } = new URL(req.url);
		if (pathname === "/favicon.ico") return new Response(null, { status: 204 });
		if (pathname === "/api/result" && req.method === "POST") {
			latestResult = await req.text();
			return new Response("ok", { status: 200 });
		}
		if (pathname === "/api/result" && req.method === "GET") {
			if (!latestResult) return new Response(null, { status: 204 });
			return new Response(latestResult, { headers: { "content-type": "application/json", "cache-control": "no-store" } });
		}
		if (pathname === "/" || pathname === "/index.html") {
			return new Response(HTML, { headers: { "content-type": "text/html; charset=utf-8", "cache-control": "no-store" } });
		}
		if (pathname === "/nvfp4-bench.js") {
			const built = await Bun.build({
				entrypoints: [path.join(dir, "nvfp4-bench.ts")],
				target: "browser",
				format: "esm",
			});
			if (!built.success) return new Response(built.logs.map(String).join("\n"), { status: 500 });
			return new Response(await built.outputs[0]!.text(), {
				headers: { "content-type": "text/javascript; charset=utf-8", "cache-control": "no-store" },
			});
		}
		return new Response("Not found", { status: 404 });
	},
});

console.log(`NVFP4/MXFP8 benchmark: http://127.0.0.1:${port}/`);
