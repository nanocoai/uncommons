// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Hardened local HTTP server for the 1-cacheline Q4_G64 KV decode attention
// verification & 4K/16K/32K 3-way Chrome benchmark (port 4307, 127.0.0.1 only).

import { resolve } from "node:path";

const PORT = Number(process.env.PORT ?? 4307);
const HOST = "127.0.0.1";
const MAX_RESULT_BYTES = 512 * 1024;
const ALLOWED_HOSTS = new Set(["127.0.0.1", "localhost", "::1", "uncommons.dev"]);

class PayloadTooLargeError extends Error {
	constructor(message: string) {
		super(message);
		this.name = "PayloadTooLargeError";
	}
}

function isAllowedOrigin(headerVal: string | null): boolean {
	if (!headerVal) return true;
	let parsed: URL;
	try {
		parsed = new URL(headerVal);
	} catch {
		return false;
	}
	if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return false;
	const host = parsed.hostname.toLowerCase();
	if (ALLOWED_HOSTS.has(host)) return true;
	return host.endsWith(".uncommons.dev");
}

function isPlainObject(v: unknown): v is Record<string, unknown> {
	return typeof v === "object" && v !== null && !Array.isArray(v);
}

async function readBoundedText(req: Request, maxBytes: number): Promise<string> {
	const cl = req.headers.get("content-length");
	if (cl !== null) {
		const n = Number(cl);
		if (!Number.isFinite(n) || n < 0) throw new Error("Invalid Content-Length");
		if (n > maxBytes) throw new PayloadTooLargeError(`Payload exceeds ${maxBytes} bytes`);
	}
	if (!req.body) return "";
	const reader = req.body.getReader();
	const chunks: Uint8Array[] = [];
	let total = 0;
	while (true) {
		const { done, value } = await reader.read();
		if (done) break;
		if (value) {
			total += value.byteLength;
			if (total > maxBytes) {
				try {
					await reader.cancel();
				} catch {
					// Ignore cancel errors
				}
				throw new PayloadTooLargeError(`Payload exceeds ${maxBytes} bytes`);
			}
			chunks.push(value);
		}
	}
	const merged = new Uint8Array(total);
	let off = 0;
	for (const c of chunks) {
		merged.set(c, off);
		off += c.byteLength;
	}
	return new TextDecoder().decode(merged);
}

const benchEntry = resolve(import.meta.dir, "inkling-q4-kv-attention-bench.ts");
const built = await Bun.build({
	entrypoints: [benchEntry],
	target: "browser",
	format: "esm",
	minify: false,
});
if (!built.success) {
	console.error("Failed to bundle inkling-q4-kv-attention-bench.ts:", built.logs);
	process.exit(1);
}
const benchJs = await built.outputs[0]!.text();

const HTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Inkling 2 Mini — 1-Cacheline Q4_G64 KV Attention</title>
<style>
body { font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; margin: 20px 28px; color: #0f172a; background: #ffffff; max-width: 1120px; }
h1 { font-size: 20px; margin-bottom: 6px; }
h2 { font-size: 16px; margin-top: 20px; margin-bottom: 8px; }
table { font-size: 13px; }
li { font-size: 13px; margin-bottom: 4px; font-family: ui-monospace, SFMono-Regular, monospace; }
</style>
</head>
<body>
<div id="app"></div>
<script type="module" src="./bench.js"></script>
</body>
</html>`;

let latestResult: Record<string, unknown> | null = null;

const server = Bun.serve({
	hostname: HOST,
	port: PORT,
	async fetch(req) {
		const url = new URL(req.url);
		if (req.method === "GET" && (url.pathname === "/" || url.pathname === "/index.html")) {
			return new Response(HTML, { headers: { "content-type": "text/html; charset=utf-8", "cache-control": "no-store" } });
		}
		if (req.method === "GET" && url.pathname === "/bench.js") {
			return new Response(benchJs, {
				headers: { "content-type": "application/javascript; charset=utf-8", "cache-control": "no-store" },
			});
		}
		if (req.method === "GET" && url.pathname === "/api/result") {
			return Response.json(latestResult ?? { pending: true }, { headers: { "cache-control": "no-store" } });
		}
		if (req.method === "POST" && url.pathname === "/api/result") {
			if (!isAllowedOrigin(req.headers.get("origin"))) {
				return Response.json({ error: "Forbidden origin" }, { status: 403 });
			}
			const ct = req.headers.get("content-type") ?? "";
			if (!ct.toLowerCase().includes("application/json")) {
				return Response.json({ error: "Expected application/json" }, { status: 415 });
			}
			try {
				const raw = await readBoundedText(req, MAX_RESULT_BYTES);
				const parsed: unknown = JSON.parse(raw);
				if (!isPlainObject(parsed)) {
					return Response.json({ error: "Expected JSON object" }, { status: 400 });
				}
				latestResult = parsed;
				return Response.json({ ok: true });
			} catch (err) {
				if (err instanceof PayloadTooLargeError) {
					return Response.json({ error: err.message }, { status: 413 });
				}
				return Response.json({ error: "Invalid JSON payload" }, { status: 400 });
			}
		}
		return Response.json({ error: "Not found" }, { status: 404 });
	},
});

console.log(`inkling-q4-kv-attention server listening on http://${HOST}:${server.port}`);
