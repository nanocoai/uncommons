// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/quant/inkling-dense-q3-server.ts
//
// Hardened 127.0.0.1 Chrome 158 harness for `2b.6` Q3A/Q3S Dense & Quantized LM Head bench.

import { fileURLToPath } from "node:url";

const DEFAULT_PORT = 4356;
const MAX_RESULT_BYTES = 1024 * 1024;
const ALLOWED_METHODS = new Set(["GET", "POST"]);

function parsePort(raw: string | undefined): number {
	const n = Number(raw ?? DEFAULT_PORT);
	if (!Number.isInteger(n) || n < 1024 || n > 65535) {
		throw new RangeError(`Invalid port (${raw}); expected integer in [1024, 65535]`);
	}
	return n;
}

function isAllowedOrigin(origin: string | null, port: number): boolean {
	if (!origin) return true;
	try {
		const u = new URL(origin);
		if (u.protocol !== "http:" && u.protocol !== "https:") return false;
		if (u.hostname === "127.0.0.1" || u.hostname === "localhost") {
			return u.port === "" || Number(u.port) === port;
		}
		return u.hostname === "uncommons.dev" || u.hostname.endsWith(".uncommons.dev");
	} catch {
		return false;
	}
}

async function bundleClient(): Promise<string> {
	const entry = fileURLToPath(new URL("./inkling-dense-q3-bench.ts", import.meta.url));
	const built = await Bun.build({
		entrypoints: [entry],
		target: "browser",
		format: "esm",
		minify: false,
	});
	if (!built.success || built.outputs.length === 0) {
		const msgs = built.logs.map((l) => l.message).join("; ");
		throw new Error(`Bun.build failed: ${msgs}`);
	}
	return await built.outputs[0]!.text();
}

const INDEX_HTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>2b.6 Q3A/Q3S Dense &amp; LM Head Metal-3 Bench</title>
<style>
  body { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background: #0d1117; color: #e6edf3; padding: 18px; line-height: 1.45; }
  h2 { margin: 0 0 8px 0; color: #79c0ff; font-size: 16px; }
  #status { font-weight: 700; padding: 6px 10px; border-radius: 6px; display: inline-block; margin-bottom: 10px; background: #161b22; border: 1px solid #30363d; }
  pre { background: #161b22; border: 1px solid #30363d; border-radius: 6px; padding: 12px; font-size: 12px; white-space: pre-wrap; max-height: 360px; overflow: auto; }
</style>
</head>
<body>
<div id="app"></div>
<script type="module" src="./bench.js"></script>
</body>
</html>`;

export async function startDenseQ3BenchServer(port = parsePort(process.env.PORT)): Promise<void> {
	const bundleJs = await bundleClient();
	let latestResult: unknown = null;

	const secHeaders: Record<string, string> = {
		"x-content-type-options": "nosniff",
		"cache-control": "no-store",
		"x-frame-options": "SAMEORIGIN",
	};

	Bun.serve({
		hostname: "127.0.0.1",
		port,
		async fetch(req) {
			if (!ALLOWED_METHODS.has(req.method)) {
				return new Response("Method Not Allowed", { status: 405, headers: secHeaders });
			}
			const url = new URL(req.url);
			const path = url.pathname;
			if (req.method === "GET") {
				if (path === "/" || path === "/index.html") {
					return new Response(INDEX_HTML, {
						status: 200,
						headers: { ...secHeaders, "content-type": "text/html; charset=utf-8" },
					});
				}
				if (path === "/bench.js") {
					return new Response(bundleJs, {
						status: 200,
						headers: { ...secHeaders, "content-type": "application/javascript; charset=utf-8" },
					});
				}
				if (path === "/result") {
					if (latestResult === null) {
						return Response.json({ ready: false }, { status: 202, headers: secHeaders });
					}
					return Response.json(latestResult, { status: 200, headers: secHeaders });
				}
				return new Response("Not Found", { status: 404, headers: secHeaders });
			}
			if (req.method === "POST" && path === "/result") {
				if (!isAllowedOrigin(req.headers.get("origin"), port)) {
					return new Response("Forbidden Origin", { status: 403, headers: secHeaders });
				}
				const ct = req.headers.get("content-type") ?? "";
				if (!ct.toLowerCase().startsWith("application/json")) {
					return new Response("Unsupported Media Type", { status: 415, headers: secHeaders });
				}
				const cl = req.headers.get("content-length");
				if (cl !== null && Number(cl) > MAX_RESULT_BYTES) {
					return new Response("Payload Too Large", { status: 413, headers: secHeaders });
				}
				const raw = await req.arrayBuffer();
				if (raw.byteLength > MAX_RESULT_BYTES) {
					return new Response("Payload Too Large", { status: 413, headers: secHeaders });
				}
				try {
					const parsed = JSON.parse(new TextDecoder().decode(raw));
					if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
						return new Response("Bad Request", { status: 400, headers: secHeaders });
					}
					latestResult = parsed;
					return Response.json({ ok: true }, { status: 200, headers: secHeaders });
				} catch {
					return new Response("Bad Request", { status: 400, headers: secHeaders });
				}
			}
			return new Response("Not Found", { status: 404, headers: secHeaders });
		},
	});
	console.log(`2b.6 Q3A/Q3S Dense & LM Head bench server listening on http://127.0.0.1:${port}/`);
}

if (import.meta.main) {
	void startDenseQ3BenchServer();
}
