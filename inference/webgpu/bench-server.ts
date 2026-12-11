// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Serves the kernel benchmark pages: `bun inference/webgpu/bench-server.ts [port]`, then open in Chrome (WebGPU)
//   http://127.0.0.1:4178/?poolMiB=768&reps=5   Q4G64 matvec and MoE kernels (bench.ts)
//   http://127.0.0.1:4178/attention             decode attention over a KV cache (attention-bench.ts)
// Results print on the page and land in window.benchResult.
import path from "node:path";

const dir = import.meta.dir;
const port = Number(process.argv[2] ?? 4178);
const page = (title: string, script: string) => `<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>${title}</title>
<style>body{font:13px ui-monospace,monospace;margin:16px;background:#111;color:#ddd}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>
<h1 style="font-size:15px">${title}</h1><pre id="out"></pre><script type="module" src="/${script}.js"></script>`;
const pages: Record<string, string> = { "/": page("Q4G64 matvec &amp; MoE kernels", "bench"), "/attention": page("Decode attention kernels", "attention-bench") };
const scripts = new Set(["/bench.js", "/attention-bench.js"]);

Bun.serve({
	port,
	hostname: "127.0.0.1",
	async fetch(req) {
		const { pathname } = new URL(req.url);
		if (pathname === "/favicon.ico") return new Response(null, { status: 204 });
		if (pages[pathname]) return new Response(pages[pathname], { headers: { "content-type": "text/html; charset=utf-8" } });
		if (scripts.has(pathname)) {
			const built = await Bun.build({ entrypoints: [path.join(dir, pathname.slice(1).replace(/\.js$/, ".ts"))], target: "browser", format: "esm" });
			if (!built.success) return new Response(built.logs.map(String).join("\n"), { status: 500 });
			return new Response(await built.outputs[0]!.text(), { headers: { "content-type": "text/javascript", "cache-control": "no-store" } });
		}
		return new Response("Not found", { status: 404 });
	},
});
console.log(`Q4G64 benchmark: http://127.0.0.1:${port}/`);
