// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/loader/inkling-cpu-embed-server.ts
//
// Hardened 127.0.0.1 loopback server for the Track B (`2b.10`) CPU-indexed `embed.weight`
// bit-exact parity & Chrome 158 (`host_powermode=0`) overhead verification harness.

import fs from "fs";
import path from "path";

const PORT = Number(process.env.PORT ?? "4402");
const OUT_FILE = process.env.OUT_FILE ?? "";
const MAX_BODY_BYTES = 512 * 1024;

if (!Number.isInteger(PORT) || PORT < 1024 || PORT > 65535) {
	throw new RangeError(`PORT (${process.env.PORT}) must be an integer in [1024, 65535]`);
}

const build = await Bun.build({
	entrypoints: [path.join(import.meta.dir, "inkling-cpu-embed-bench.ts")],
	target: "browser",
	format: "esm",
	minify: false,
});
if (!build.success) {
	console.error("2b.10 browser bundle failed:", build.logs);
	process.exit(1);
}
const appJs = await build.outputs[0]!.text();

const HTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>2b.10 CPU-Indexed embed.weight Lookup (-883.4 MiB VRAM)</title>
<style>
body { background: #0d1117; color: #e6edf3; font-family: ui-monospace, monospace; margin: 16px; }
pre { white-space: pre-wrap; font-size: 12px; line-height: 1.4; }
</style>
</head>
<body>
<h3>Track B 2b.10 — CPU-Indexed embed.weight Lookup (-883.4 MiB VRAM)</h3>
<pre id="out">Starting...</pre>
<script type="module" src="./app.js"></script>
</body>
</html>`;

const SEC_HEADERS: Record<string, string> = {
	"Content-Security-Policy":
		"default-src 'self'; script-src 'self'; style-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data:",
	"X-Frame-Options": "SAMEORIGIN",
	"X-Content-Type-Options": "nosniff",
	"Referrer-Policy": "no-referrer",
	"Cache-Control": "no-store",
};

const server = Bun.serve({
	hostname: "127.0.0.1",
	port: PORT,
	async fetch(req) {
		const url = new URL(req.url);
		if (req.method === "GET" && (url.pathname === "/" || url.pathname === "/index.html")) {
			return new Response(HTML, {
				headers: { ...SEC_HEADERS, "Content-Type": "text/html; charset=utf-8" },
			});
		}
		if (req.method === "GET" && url.pathname === "/app.js") {
			return new Response(appJs, {
				headers: { ...SEC_HEADERS, "Content-Type": "application/javascript; charset=utf-8" },
			});
		}
		if (req.method === "POST" && url.pathname === "/done") {
			const cl = Number(req.headers.get("content-length") ?? "0");
			if (cl > MAX_BODY_BYTES) {
				return new Response("Payload too large", { status: 413, headers: SEC_HEADERS });
			}
			const text = await req.text();
			if (Buffer.byteLength(text, "utf8") > MAX_BODY_BYTES) {
				return new Response("Payload too large", { status: 413, headers: SEC_HEADERS });
			}
			let parsed: unknown;
			try {
				parsed = JSON.parse(text);
			} catch {
				return new Response("Invalid JSON", { status: 400, headers: SEC_HEADERS });
			}
			if (OUT_FILE) {
				fs.writeFileSync(OUT_FILE, JSON.stringify(parsed, null, 2), "utf8");
			}
			console.log("CPU_EMBED_2B10_DONE", { bytes: text.length, ok: (parsed as { ok?: boolean })?.ok ?? false });
			return new Response(JSON.stringify({ ok: true }), {
				headers: { ...SEC_HEADERS, "Content-Type": "application/json" },
			});
		}
		return new Response("Not Found", { status: 404, headers: SEC_HEADERS });
	},
});

console.log(`CPU_EMBED_2B10_READY http://127.0.0.1:${server.port}/`);
