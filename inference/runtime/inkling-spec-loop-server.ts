// inference/runtime/inkling-spec-loop-server.ts
//
// Hardened local 127.0.0.1 server for the InklingSpecLoop Chrome WebGPU verification & timing bench.

import { join } from "node:path";

const PORT = Number(process.env.PORT ?? 4299);
if (!Number.isInteger(PORT) || PORT < 0 || PORT > 65535) throw new RangeError("PORT must be in 0..65535");
const BENCH_ENTRY = join(import.meta.dir, "inkling-spec-loop-bench.ts");
const MAX_POST_BYTES = 512 * 1024;

let latestProgress = "Waiting for browser...";
let latestResult: unknown = null;
let cachedBundle: string | null = null;

async function getBundle(): Promise<string> {
	if (cachedBundle) return cachedBundle;
	const built = await Bun.build({
		entrypoints: [BENCH_ENTRY],
		target: "browser",
		minify: false,
	});
	if (!built.success) {
		throw new Error(built.logs.map((l) => l.message).join("\n") || "Bundle build failed");
	}
	cachedBundle = await built.outputs[0]!.text();
	return cachedBundle;
}

const HTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Inkling 2 Mini — End-to-End Speculative Decoding Loop</title>
</head>
<body style="margin:0;background:#0f172a;color:#e5e7eb;">
<div id="app">Loading InklingSpecLoop benchmark...</div>
<script type="module" src="./bench.js"></script>
</body>
</html>`;

function isSameOriginPost(req: Request): boolean {
	const site = req.headers.get("sec-fetch-site");
	if (site && site !== "same-origin" && site !== "none") return false;
	const origin = req.headers.get("origin");
	return origin === null || origin === new URL(req.url).origin;
}

async function readBoundedJson(req: Request): Promise<unknown> {
	const reader = req.body?.getReader();
	if (!reader) throw new SyntaxError("Missing JSON body");
	const chunks: Uint8Array[] = [];
	let length = 0;
	for (;;) {
		const { done, value } = await reader.read();
		if (done) break;
		length += value.byteLength;
		if (length > MAX_POST_BYTES) {
			await reader.cancel();
			throw new RangeError(`Payload exceeds ${MAX_POST_BYTES} bytes`);
		}
		chunks.push(value);
	}
	const raw = new Uint8Array(length);
	let offset = 0;
	for (const chunk of chunks) { raw.set(chunk, offset); offset += chunk.length; }
	return JSON.parse(new TextDecoder().decode(raw));
}

const server = Bun.serve({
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
				const body = (await readBoundedJson(req)) as { message?: unknown };
				if (typeof body?.message === "string") latestProgress = body.message.slice(0, 500);
				return new Response("ok");
			} catch (err) {
				return new Response(String(err), { status: err instanceof RangeError ? 413 : 400 });
			}
		}
		if (req.method === "POST" && p === "/api/result") {
			if (!isSameOriginPost(req)) return new Response("Forbidden", { status: 403 });
			try {
				const result = await readBoundedJson(req);
				if (result === null || typeof result !== "object" || Array.isArray(result) ||
					typeof (result as { ok?: unknown }).ok !== "boolean") throw new TypeError("Invalid result object");
				latestResult = result;
				latestProgress = "DONE";
				return new Response("ok");
			} catch (err) {
				return new Response(String(err), { status: err instanceof RangeError ? 413 : 400 });
			}
		}
		return new Response("Not Found", { status: 404 });
	},
});

console.log(`SPEC_LOOP_SERVER_READY:${server.port}`);
