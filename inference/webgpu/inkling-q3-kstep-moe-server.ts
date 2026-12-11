// inference/webgpu/inkling-q3-kstep-moe-server.ts
//
// Hardened local 127.0.0.1 server for the Q3_G64 GPU streaming re-quantizer & TILE_M=8 K-step MoE benchmark.

import { join } from "node:path";

function parsePort(): number {
	const idx = process.argv.indexOf("--port");
	const raw = idx >= 0 ? process.argv[idx + 1] : process.env.PORT;
	const p = Number(raw || 4305);
	if (!Number.isInteger(p) || p < 1 || p > 65535) throw new RangeError(`Invalid port: ${raw}`);
	return p;
}

const PORT = parsePort();
const BENCH_ENTRY = join(import.meta.dir, "inkling-q3-kstep-moe-bench.ts");
const MAX_POST_BYTES = 512 * 1024;

let latestProgress = "Waiting for browser...";
let latestResult: Record<string, unknown> | null = null;
let cachedBundle: string | null = null;

async function getBundle(): Promise<string> {
	if (cachedBundle !== null) return cachedBundle;
	const built = await Bun.build({
		entrypoints: [BENCH_ENTRY],
		target: "browser",
		minify: false,
	});
	if (!built.success) {
		throw new Error(built.logs.map((l) => l.message).join("\n") || "Bundle build failed");
	}
	const js = await built.outputs[0]!.text();
	cachedBundle = js;
	return js;
}

const HTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Inkling 2 Mini — Q3_G64 (3.25 bpw) GPU Re-Quantizer & TILE_M=8 K-Step MoE</title>
</head>
<body style="margin:0;background:#0f172a;color:#e5e7eb;">
<div id="app">Loading Q3_G64 re-quantizer &amp; K-step MoE benchmark...</div>
<script type="module" src="./bench.js"></script>
</body>
</html>`;

function isSameOriginPost(req: Request): boolean {
	const sfs = req.headers.get("sec-fetch-site");
	if (sfs && sfs !== "same-origin" && sfs !== "none") return false;
	const origin = req.headers.get("origin");
	if (origin) {
		try {
			const reqUrl = new URL(req.url);
			const origUrl = new URL(origin);
			const h = origUrl.hostname;
			const allowed =
				h === reqUrl.hostname ||
				h === "uncommons.dev" ||
				h.endsWith(".uncommons.dev") ||
				h === "127.0.0.1" ||
				h === "localhost";
			if (!allowed) return false;
		} catch {
			return false;
		}
	}
	return true;
}

class PayloadTooLargeError extends Error {}

async function readBoundedJson(req: Request): Promise<Record<string, unknown>> {
	const cl = req.headers.get("content-length");
	if (cl !== null && Number(cl) > MAX_POST_BYTES) {
		throw new PayloadTooLargeError(`Payload exceeds ${MAX_POST_BYTES} bytes`);
	}
	const reader = req.body?.getReader();
	if (!reader) throw new SyntaxError("Empty request body");
	const chunks: Uint8Array[] = [];
	let total = 0;
	while (true) {
		const { done, value } = await reader.read();
		if (done) break;
		total += value.byteLength;
		if (total > MAX_POST_BYTES) {
			await reader.cancel();
			throw new PayloadTooLargeError(`Payload exceeds ${MAX_POST_BYTES} bytes`);
		}
		chunks.push(value);
	}
	const merged = new Uint8Array(total);
	let off = 0;
	for (const c of chunks) {
		merged.set(c, off);
		off += c.byteLength;
	}
	const parsed: unknown = JSON.parse(new TextDecoder().decode(merged));
	if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
		throw new SyntaxError("JSON body must be an object");
	}
	return parsed as Record<string, unknown>;
}

Bun.serve({
	hostname: "127.0.0.1",
	port: PORT,
	async fetch(req) {
		const url = new URL(req.url);
		const p = url.pathname;

		if (req.method === "GET" && (p === "/" || p === "/index.html")) {
			return new Response(HTML, {
				headers: { "content-type": "text/html; charset=utf-8", "cache-control": "no-store" },
			});
		}
		if (req.method === "GET" && p === "/favicon.ico") {
			return new Response(null, { status: 204 });
		}
		if (req.method === "GET" && p === "/bench.js") {
			try {
				const js = await getBundle();
				return new Response(js, {
					headers: { "content-type": "application/javascript; charset=utf-8", "cache-control": "no-store" },
				});
			} catch (err) {
				return new Response(String(err), { status: 500 });
			}
		}
		if (req.method === "GET" && p === "/api/progress") {
			return new Response(latestProgress, {
				headers: { "content-type": "text/plain; charset=utf-8", "cache-control": "no-store" },
			});
		}
		if (req.method === "GET" && p === "/api/result") {
			return new Response(latestResult === null ? "" : JSON.stringify(latestResult), {
				headers: { "content-type": "application/json; charset=utf-8", "cache-control": "no-store" },
			});
		}
		if (req.method === "POST" && p === "/api/progress") {
			if (!isSameOriginPost(req)) return new Response("Forbidden", { status: 403 });
			try {
				const body = await readBoundedJson(req);
				if (typeof body.message === "string") latestProgress = body.message.slice(0, 500);
				return new Response("ok");
			} catch (err) {
				const status = err instanceof PayloadTooLargeError ? 413 : 400;
				return new Response(String(err), { status });
			}
		}
		if (req.method === "POST" && p === "/api/result") {
			if (!isSameOriginPost(req)) return new Response("Forbidden", { status: 403 });
			try {
				latestResult = await readBoundedJson(req);
				latestProgress = "DONE";
				return new Response("ok");
			} catch (err) {
				const status = err instanceof PayloadTooLargeError ? 413 : 400;
				return new Response(String(err), { status });
			}
		}
		return new Response("Not Found", { status: 404 });
	},
});

console.log(`Q3_KSTEP_MOE_SERVER_READY:${PORT}`);
