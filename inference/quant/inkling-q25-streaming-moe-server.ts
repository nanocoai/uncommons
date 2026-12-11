// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/quant/inkling-q25-streaming-moe-server.ts
//
// Hardened 127.0.0.1 verification server for `inkling-q25-streaming-moe-bench.ts`.

import * as path from "node:path";

const PORT = Number(process.env.PORT ?? 4330);
if (!Number.isInteger(PORT) || PORT < 1024 || PORT > 65535) {
	throw new RangeError(`Invalid PORT: ${process.env.PORT}`);
}

const MAX_BODY_BYTES = 1024 * 1024;
const ENTRY_PATH = path.resolve(import.meta.dir, "inkling-q25-streaming-moe-bench.ts");

const build = await Bun.build({
	entrypoints: [ENTRY_PATH],
	target: "browser",
	format: "esm",
	minify: false,
});
if (!build.success || build.outputs.length === 0) {
	const logs = build.logs.map((l) => l.message).join("\n");
	throw new Error(`Bun.build failed:\n${logs}`);
}
const bundleJs = await build.outputs[0]!.text();

const HTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Inkling Q25_G64 Streaming K=1 MoE Bench</title>
<style>
  body { background:#0b0f17; color:#e5e7eb; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; padding:18px; }
  h1,h2 { margin:12px 0 6px; }
  ul { padding-left:18px; line-height:1.5; }
</style>
</head>
<body>
<div id="app">Running live WebGPU Q25_G64 streaming K=1 MoE verification + cold-DRAM A/B benchmark...</div>
<script type="module" src="./bench.js"></script>
</body>
</html>`;

const SEC_HEADERS: Record<string, string> = {
	"cross-origin-opener-policy": "same-origin",
	"cross-origin-embedder-policy": "require-corp",
	"x-content-type-options": "nosniff",
	"cache-control": "no-store",
	"content-security-policy": "default-src 'self'; style-src 'unsafe-inline'; script-src 'self'; connect-src 'self'",
};

let latestResult: unknown = null;

function isValidResultPayload(v: unknown): v is Record<string, unknown> {
	return typeof v === "object" && v !== null && !Array.isArray(v) && typeof (v as Record<string, unknown>).ok === "boolean";
}

const server = Bun.serve({
	hostname: "127.0.0.1",
	port: PORT,
	async fetch(req) {
		const url = new URL(req.url);
		if (url.pathname.includes("..") || url.pathname.includes("\\") || url.pathname.includes("\0")) {
			return new Response("Bad Request", { status: 400, headers: SEC_HEADERS });
		}

		if (req.method === "GET") {
			if (url.pathname === "/" || url.pathname === "/index.html") {
				return new Response(HTML, {
					status: 200,
					headers: { ...SEC_HEADERS, "content-type": "text/html; charset=utf-8" },
				});
			}
			if (url.pathname === "/bench.js") {
				return new Response(bundleJs, {
					status: 200,
					headers: { ...SEC_HEADERS, "content-type": "application/javascript; charset=utf-8" },
				});
			}
			if (url.pathname === "/api/health") {
				return new Response(JSON.stringify({ ok: true, hasResult: latestResult !== null }), {
					status: 200,
					headers: { ...SEC_HEADERS, "content-type": "application/json; charset=utf-8" },
				});
			}
			if (url.pathname === "/api/result") {
				if (latestResult === null) {
					return new Response(JSON.stringify({ pending: true }), {
						status: 202,
						headers: { ...SEC_HEADERS, "content-type": "application/json; charset=utf-8" },
					});
				}
				return new Response(JSON.stringify(latestResult), {
					status: 200,
					headers: { ...SEC_HEADERS, "content-type": "application/json; charset=utf-8" },
				});
			}
			return new Response("Not Found", { status: 404, headers: SEC_HEADERS });
		}

		if (req.method === "POST" && url.pathname === "/api/result") {
			const origin = req.headers.get("origin");
			if (
				origin &&
				!/^https?:\/\/(127\.0\.0\.1|localhost)(:\d+)?$|^https:\/\/([a-z0-9-]+\.)?uncommons\.dev$/i.test(origin)
			) {
				return new Response("Forbidden", { status: 403, headers: SEC_HEADERS });
			}
			const ctype = req.headers.get("content-type") ?? "";
			if (!ctype.toLowerCase().includes("application/json")) {
				return new Response("Unsupported Media Type", { status: 415, headers: SEC_HEADERS });
			}
			const clen = Number(req.headers.get("content-length") ?? "0");
			if (Number.isFinite(clen) && clen > MAX_BODY_BYTES) {
				return new Response("Payload Too Large", { status: 413, headers: SEC_HEADERS });
			}
			const buf = new Uint8Array(await req.arrayBuffer());
			if (buf.byteLength > MAX_BODY_BYTES) {
				return new Response("Payload Too Large", { status: 413, headers: SEC_HEADERS });
			}
			let parsed: unknown;
			try {
				parsed = JSON.parse(new TextDecoder().decode(buf));
			} catch {
				return new Response("Invalid JSON", { status: 400, headers: SEC_HEADERS });
			}
			if (!isValidResultPayload(parsed)) {
				return new Response("Invalid result schema", { status: 400, headers: SEC_HEADERS });
			}
			latestResult = parsed;
			return new Response(JSON.stringify({ ok: true }), {
				status: 200,
				headers: { ...SEC_HEADERS, "content-type": "application/json; charset=utf-8" },
			});
		}

		if (req.method !== "GET" && req.method !== "POST") {
			return new Response("Method Not Allowed", { status: 405, headers: SEC_HEADERS });
		}
		return new Response("Not Found", { status: 404, headers: SEC_HEADERS });
	},
});

console.log(`Q25 streaming K=1 MoE bench server listening on http://127.0.0.1:${server.port}`);
