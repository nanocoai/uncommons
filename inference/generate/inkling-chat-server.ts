// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Bun verification server for `inkling-chat-bench.ts` (PORT=4295).
// Serves the browser bundle, a 48-visit compact Inkling checkpoint over HTTP 206,
// and the real 25 MB published `thinkingmachines/Inkling-2-Mini@fcd43a4` `tokenizer.json`.

import { join } from "node:path";
import { buildSyntheticInklingCheckpoint } from "../runtime/inkling-real-reference.ts";
import { INKLING_PARITY_48_CONFIG } from "../runtime/inkling-real-types.ts";

const DIR = import.meta.dir;
const PORT = Number(process.env.PORT ?? "4295");
const PUBLISHED_TOKENIZER_URL =
	"https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9/tokenizer.json";
const LOCAL_TOKENIZER_PATH = process.env.INKLING_TOKENIZER_PATH ?? "/tmp/inkling_tokenizer.json";

const built = await Bun.build({
	entrypoints: [join(DIR, "inkling-chat-bench.ts")],
	target: "browser",
	format: "esm",
});
if (!built.success) {
	console.error(built.logs);
	process.exit(1);
}
const benchJs = await built.outputs[0]!.text();

// Build a 48-visit compact checkpoint whose vocab matches buildInklingParityTokenizerJson(320)
const chatParityCfg = {
	...INKLING_PARITY_48_CONFIG,
	vocabSize: 320,
	unpaddedVocabSize: 320,
};
const ckpt = buildSyntheticInklingCheckpoint(chatParityCfg, 20260423);

let cachedPubTokenizer: Uint8Array<ArrayBuffer> | null = null;
async function getPublishedTokenizerBytes(): Promise<Uint8Array<ArrayBuffer>> {
	if (cachedPubTokenizer) return cachedPubTokenizer;
	const localFile = Bun.file(LOCAL_TOKENIZER_PATH);
	if (await localFile.exists()) {
		const bytes = new Uint8Array(await localFile.arrayBuffer());
		if (bytes.byteLength > 1_000_000) {
			cachedPubTokenizer = bytes;
			return bytes;
		}
	}
	const res = await fetch(PUBLISHED_TOKENIZER_URL);
	if (!res.ok) throw new Error(`Failed to download published tokenizer.json: HTTP ${res.status}`);
	cachedPubTokenizer = new Uint8Array(await res.arrayBuffer());
	return cachedPubTokenizer;
}

function serveRange(req: Request, bytes: Uint8Array): Response {
	const range = req.headers.get("range");
	const total = bytes.byteLength;
	if (!range) {
		const copy = new Uint8Array(total);
		copy.set(bytes);
		return new Response(copy, {
			status: 200,
			headers: { "content-type": "application/octet-stream", "accept-ranges": "bytes", "content-length": String(total) },
		});
	}
	const m = /^bytes=(\d+)-(\d*)$/.exec(range);
	if (!m) return new Response("Invalid Range", { status: 416 });
	const start = Number(m[1]);
	const end = m[2] ? Math.min(Number(m[2]), total - 1) : total - 1;
	if (start > end || start >= total) return new Response("Range Not Satisfiable", { status: 416 });
	const slice = new Uint8Array(end - start + 1);
	slice.set(bytes.subarray(start, end + 1));
	return new Response(slice, {
		status: 206,
		headers: {
			"content-type": "application/octet-stream",
			"accept-ranges": "bytes",
			"content-range": `bytes ${start}-${end}/${total}`,
			"content-length": String(slice.byteLength),
		},
	});
}

const HTML = `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Inkling 2 Mini Chat Protocol & Multi-Turn KV Reuse</title>
<style>
body { font-family: ui-sans-serif, system-ui, sans-serif; background: #0d1117; color: #e6edf3; margin: 20px; }
h1 { font-size: 18px; margin: 0 0 6px; }
.sub { font-size: 13px; color: #8b949e; margin-bottom: 14px; }
.ok { color: #3fb950; font-weight: 600; }
.fail { color: #f85149; font-weight: 600; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { border: 1px solid #30363d; padding: 6px 10px; text-align: left; }
th { background: #161b22; }
</style></head><body>
<h1>Inkling 2 Mini Published Chat Protocol &amp; Multi-Turn WebGPU Session</h1>
<div id="status" class="sub">Booting verification suite...</div>
<div id="root"></div>
<script type="module" src="./bench.js"></script>
</body></html>`;

let latestProgress = "booting";
let latestResult: string | null = null;

const MAX_PROGRESS_BYTES = 4096;
const MAX_RESULT_BYTES = 1024 * 1024;
const ALLOWED_ORIGINS = new Set([`http://127.0.0.1:${PORT}`, `http://localhost:${PORT}`]);

/** Only the bench page itself may POST (blocks other sites open in the same browser). */
function isForeignOrigin(req: Request): boolean {
	const origin = req.headers.get("origin");
	return origin !== null && !ALLOWED_ORIGINS.has(origin);
}

/** Read a POST body with a byte cap; null when the declared or actual size exceeds it. */
async function readCappedText(req: Request, maxBytes: number): Promise<string | null> {
	const declared = Number(req.headers.get("content-length") ?? "0");
	if (!Number.isFinite(declared) || declared > maxBytes) return null;
	const buf = new Uint8Array(await req.arrayBuffer());
	if (buf.byteLength > maxBytes) return null;
	return new TextDecoder().decode(buf);
}

Bun.serve({
	hostname: "127.0.0.1",
	port: PORT,
	async fetch(req: Request) {
		const url = new URL(req.url);
		const p = url.pathname.replace(/\/+$/, "") || "/";
		if (req.method === "GET" && (p === "/" || p === "/index.html")) {
			return new Response(HTML, { headers: { "content-type": "text/html; charset=utf-8" } });
		}
		if (p === "/favicon.ico") return new Response(null, { status: 204 });
		if (req.method === "GET" && p === "/bench.js") {
			return new Response(benchJs, { headers: { "content-type": "application/javascript; charset=utf-8" } });
		}
		if (p === "/api/progress") {
			if (req.method === "POST") {
				if (isForeignOrigin(req)) return new Response("Forbidden", { status: 403 });
				const text = await readCappedText(req, MAX_PROGRESS_BYTES);
				if (text === null) return new Response("Payload too large", { status: 413 });
				latestProgress = text.slice(0, 500);
				return new Response("ok");
			}
			return new Response(latestProgress, { headers: { "content-type": "text/plain; charset=utf-8" } });
		}
		if (p === "/api/result") {
			if (req.method === "POST") {
				if (isForeignOrigin(req)) return new Response("Forbidden", { status: 403 });
				const text = await readCappedText(req, MAX_RESULT_BYTES);
				if (text === null) return new Response("Payload too large", { status: 413 });
				try {
					JSON.parse(text);
				} catch {
					return new Response("Invalid JSON", { status: 400 });
				}
				latestResult = text;
				return new Response("ok");
			}
			if (!latestResult) return Response.json({ pending: true }, { status: 202 });
			return new Response(latestResult, { headers: { "content-type": "application/json; charset=utf-8" } });
		}
		if (req.method === "GET" && p === "/fixture/published-tokenizer.json") {
			const bytes = await getPublishedTokenizerBytes();
			return new Response(bytes, { headers: { "content-type": "application/json; charset=utf-8" } });
		}
		if (req.method === "GET" && p === "/fixture/model.safetensors") {
			return serveRange(req, ckpt.safetensorsBytes);
		}
		if (req.method === "GET" && p === "/fixture/config.json") {
			return Response.json(ckpt.configJson);
		}
		if (req.method === "GET" && p === "/fixture/hf_quant_config.json") {
			return Response.json(ckpt.hfQuantConfigJson);
		}
		return new Response("Not found", { status: 404 });
	},
});

console.log(`INKLING_CHAT_SERVER_READY:${PORT} (http://127.0.0.1:${PORT}/)`);
