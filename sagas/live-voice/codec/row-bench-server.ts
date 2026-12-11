// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Serves the 80 ms row bench (index.html + row-bench.ts bundled on request): `bun row-bench-server.ts [port]`, then open in Chrome (WebGPU)
//   http://127.0.0.1:4197/?rows=120&parts=all    (parts: all | backbone | depth | mimi; ctx=4750 KV positions)
// The result prints on the page and lands in window.benchResult.
import path from "node:path";

const port = Number(process.argv[2] ?? 4197);
const html = Bun.file(path.join(import.meta.dir, "index.html"));

Bun.serve({
	port,
	hostname: "127.0.0.1",
	async fetch(req) {
		const { pathname } = new URL(req.url);
		if (pathname === "/") return new Response(html, { headers: { "content-type": "text/html; charset=utf-8" } });
		if (pathname === "/src/row-bench.ts") { // served as the built browser bundle
			const built = await Bun.build({ entrypoints: [path.join(import.meta.dir, "row-bench.ts")], target: "browser", format: "esm" });
			if (!built.success) return new Response(built.logs.map(String).join("\n"), { status: 500 });
			return new Response(await built.outputs[0]!.text(), { headers: { "content-type": "text/javascript", "cache-control": "no-store" } });
		}
		return new Response(null, { status: 404 });
	},
});
console.log(`row bench: http://127.0.0.1:${port}/`);
